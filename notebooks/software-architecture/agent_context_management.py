# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "altair",
#     "anywidget",
#     "marimo",
#     "marimo-learn",
#     "pandas",
#     "traitlets",
#     "wigglystuff",
# ]
#
# [tool.curriculum]
# title = "How AI agents manage their context"
# summary = "Run out of room, write a summary that doesn't forget, let the model edit its own context (CLM), keep huge inputs outside (RLM), and find out which methods to stack, and in what order."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="How AI agents manage their context")

with app.setup:
    import functools
    import random
    import re
    import sys
    import types
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: pink = the user's words, blue = the agent's words,
    # grey = raw tool results, amber = shortened text, violet = kept outside,
    # green = still known, red = trouble (lost, or read again at full price).
    BASE = r"""
    const C = { user: "#cf4fa0", agent: "#2f7fe0", tool: "#8a8f98", short: "#b57a00", out: "#8a5cc2", good: "#1f9d6b", bad: "#d64545" };
    const el_ = (tag, cls = "", html = "") => { const d = document.createElement(tag); d.className = cls; d.innerHTML = html; return d; };
    const div = (cls, html) => el_("div", cls, html);
    const button = (text, act) => { const b = el_("button", "", text); b.addEventListener("click", act); return b; };
    const listen = (model, names, draw) => { names.forEach(n => model.on(`change:${n}`, draw)); draw(); return () => names.forEach(n => model.off(`change:${n}`, draw)); };
    const save = (model, values) => { Object.entries(values).forEach(([k, v]) => model.set(k, v)); model.save_changes(); };
    const choice = (list, act) => { const all = list.map(([v, t]) => [v, button(t, () => act(v))]); return [all.map(a => a[1]), now => all.forEach(([v, b]) => b.setAttribute("aria-pressed", v === now))]; };
    const slider = (label, min, max, step, act) => { const l = el_("label"), i = el_("input"), b = el_("b"); Object.assign(i, { type: "range", min, max, step }); i.setAttribute("aria-label", label); i.addEventListener("input", () => act(+i.value)); l.append(label, i, b); return [l, (v, text) => { i.value = v; b.textContent = text; }]; };
    const num = v => Math.round(v).toLocaleString("en-US");
    const svg = (w, h, inner) => `<svg viewBox="0 0 ${w} ${h}" style="width:100%;max-width:${w}px;display:block">${inner}</svg>`;
    """

    BASE_CSS = """
    .cx { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); max-width: 760px; }
    .cx button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .cx button[aria-pressed=true] { background: #8a8f9840; border-color: currentColor; }
    .cx button:disabled { opacity: .35; cursor: default; }
    .cx .bar { display: flex; flex-wrap: wrap; gap: 7px; margin: 5px 0; align-items: center; }
    .cx .bar > span.name { min-width: 92px; opacity: .75; }
    .cx label { display: inline-flex; align-items: center; gap: 7px; margin-right: 14px; } .cx label b { min-width: 3.2em; font-variant-numeric: tabular-nums; }
    .cx input[type=range] { accent-color: #6b7280; width: 130px; }
    .cx .say { min-height: 2.9em; line-height: 1.45; margin: 8px 0; }
    .cx svg text { font: 12px system-ui, sans-serif; fill: currentColor; } .cx svg .dim { opacity: .7; }
    .cx .key { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; margin: 2px 0 6px; } .cx .key i { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }
    .cx .asks { display: grid; grid-template-columns: repeat(auto-fit, minmax(225px, 1fr)); gap: 6px; margin: 8px 0; }
    .cx .ask { border: 1px solid #8a8f9866; border-left-width: 5px; border-radius: 6px; padding: 5px 9px; line-height: 1.35; } .cx .ask small { display: block; opacity: .8; }
    """

    STACK = r'''
    """Keep an agent's context small. Works with any model: pass ask(text) -> text."""

    import contextlib
    import io
    import re

    CAREFUL = """Your context is almost full. Write the notes you need to carry on without it.
    Copy word for word: the user's rules, exact values, names, paths and error messages.
    List: decisions with their reasons, attempts that failed, what is done, what is open.
    Mark anything you did not see in a tool result as a GUESS.
    Carry over every line of an earlier summary that still holds, unchanged."""


    def size(text):
        return len(text) // 4 + 1  # about 4 characters per token


    class Context:
        def __init__(self, window, ask=None, store=None, soft=0.5, hard=0.75, recent=0.25):
            self.window, self.ask, self.store = window, ask, store
            self.soft, self.hard, self.recent = soft * window, hard * window, recent * window
            self.messages = []  # what the model reads; `store` keeps every original
            self.made = 0

        def add(self, role, text):
            self.made += 1
            name = f"m{self.made}"
            if self.store is not None:
                self.store[name] = text
            self.messages.append({"name": name, "role": role, "text": text})

        def total(self):
            return sum(size(m["text"]) for m in self.messages)

        def old(self):
            """How many messages, from the start, are not recent. Recent ones stay untouched."""
            room, n = self.recent, len(self.messages)
            while n > 0 and room > size(self.messages[n - 1]["text"]):
                n -= 1
                room -= size(self.messages[n]["text"])
            return max(0, min(n, len(self.messages) - 1))

        def clear(self):
            """Replace old tool results by a stub. Needs no model."""
            for m in self.messages[: self.old()]:
                if m["role"] == "tool" and size(m["text"]) > 60:
                    where = f", original: {m['name']}" if self.store is not None else ""
                    m.update(role="stub", text=f"[old result removed{where}]")

        def edit(self, rewrite):
            """The model shortens results it has read. rewrite(text) -> shorter text."""
            for m in self.messages[:-1]:
                if m["role"] == "tool" and size(m["text"]) > 60:
                    where = f" [original: {m['name']}]" if self.store is not None else ""
                    m.update(role="note", text=rewrite(m["text"]) + where)

        def compact(self, prompt=CAREFUL, pin=True):
            """The last resort: one summary replaces everything old, except the user's words."""
            n = self.old()
            pinned = [m for m in self.messages[:n] if pin and m["role"] == "user"]
            rest = [m for m in self.messages[:n] if m not in pinned]
            if not rest:
                return
            text = self.ask(prompt + "\n\n" + "\n".join(m["text"] for m in rest))
            if self.store is not None:
                names = re.findall(r"\bm\d+\b", " ".join(m["name"] + " " + m["text"] for m in rest))
                text += f"\n[originals: {' '.join(dict.fromkeys(names))}]"
            self.messages[:n] = [*pinned, {"name": "summary", "role": "summary", "text": text}]

        def fit(self):
            """Call this before every model call: cheap and reversible first, a summary last."""
            if self.total() > self.soft:
                self.clear()
            if self.total() > self.hard:
                self.compact()


    def clm_turn(context, ask, run, path, window):
        """One turn of a context language model: its context is a file that it may edit."""
        path.write_text(context)
        reply = ask(context)
        seen = run(reply)  # the model's commands; they may rewrite the file at `path`
        edited = path.read_text()
        context = edited if edited != context else context + "\n" + reply
        context += "\n" + seen
        return context + f"\n[context: {size(context)} of {window} tokens]"


    def rlm(question, text, ask, tries=8):
        """A recursive language model: the long text stays in a variable and never enters the context."""
        scope = {"text": text, "ask": ask}
        seen = f"""Question: {question}
    The variable `text` holds {len(text)} characters. Reply with Python code only.
    Look at pieces of it, call ask(prompt) on pieces, print little, and set `final` to the answer."""
        for _ in range(tries):
            code, said = ask(seen), io.StringIO()
            try:
                with contextlib.redirect_stdout(said):
                    exec(code, scope)  # model-written code: run it in a sandbox
            except Exception as error:
                said.write(f"{type(error).__name__}: {error}")
            if "final" in scope:
                return scope["final"]
            seen += f"\n\n{code}\n# printed: {said.getvalue()[:500]}"
        return None
    '''
    STACK = dedent(STACK).strip() + "\n"
    stack = types.ModuleType("context_stack")
    exec(compile(STACK, "context_stack.py", "exec"), stack.__dict__)  # noqa: S102

    # The example run. Everything below is invented for the lesson; the context code is STACK above.
    PLAIN = "Summarize the conversation so far."
    USEFUL = re.compile(
        r"never|decision|did not help|timeout_ms =|paying twice:|not better", re.IGNORECASE
    )
    QUESTIONS = [
        ("rule", "May I write to the live database?", "never write to the live database"),
        ("value", "What exactly is the lock timeout?", "lock_timeout_ms = 4750"),
        ("why", "Why are amounts stored in cents?", "cents, because floats broke test 12"),
        ("tried", "Is a larger connection pool worth a try?", "Raising the pool size did not help"),
        ("late", "Which server's clock is wrong?", "node-7 clock is 90 s behind"),
        ("count", "How many of 3,000 mails are about paying twice?", "paying twice: 412"),
    ]
    ROLES = {"user": "user", "agent": "agent", "tool": "tool", "stub": "out", "note": "short", "summary": "short"}
    MAILS = 60_000  # tokens

    # Success in %, averaged over 4 models, from Tables 3 and 4 of arXiv:2609.20804.
    WINDOWS = [
        ("Fixing code (SWE-Bench)", [9.95, 34.25, 45.2, 48.05], [45.62, 50.17, 50.65, 50.77]),
        ("Terminal tasks (Terminal-Bench)", [18.82, 23.04, 24.72, 26.68], [28.32, 30.55, 29.56, 29.49]),
    ]


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def run_reader_code(source, name, calls, limit=20000):
    """Run the reader's function on each set of arguments; stops endless loops."""
    scope, steps = {"re": re}, 0

    def tracer(frame, event, arg):
        nonlocal steps
        if frame.f_code.co_filename != "your code":
            return None
        steps += 1
        if steps > limit:
            raise RuntimeError("stopped: endless loop?")
        return tracer

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        exec(compile(source, "your code", "exec"), scope)  # noqa: S102
        if name not in scope:
            raise NameError(f"please define a function called {name}")
        return [scope[name](*args) for args in calls]
    finally:
        sys.settrace(previous)


@app.function(hide_code=True)
def part(start, end):
    """The lines of context_stack.py from one definition to another."""
    return STACK[STACK.index(start) : STACK.index(end) if end else None].strip()


@app.function(hide_code=True)
@functools.lru_cache(maxsize=512)
def log_text(tokens, seed, secret):
    """A boring tool result, with one line that matters if `secret` is given."""
    rng = random.Random(seed)
    lines = [
        f"{rng.randint(10, 23)}:{rng.randint(10, 59)}:{rng.randint(10, 59)} node-{rng.randint(1, 9)} "
        f"served /{rng.choice(['cart', 'pay', 'items', 'login'])} in {rng.randint(20, 900)} ms"
        for _ in range(tokens * 4 // 46)
    ]
    if secret:
        lines[len(lines) * 2 // 3] = secret
    return "\n".join(lines)


@app.function(hide_code=True)
def script(length):
    """The agent's turns: (who, what it says, size of the tool result, the line that matters, kind)."""
    first = [
        ("user", "Some customers are charged twice at checkout. Find out why and fix it.", 0, None, ""),
        ("agent", "I will read the payment code first.", 3200, None, ""),
        ("agent", "Now the settings.", 1400, "> payment.lock_timeout_ms = 4750", ""),
        ("user", "Good start. The shop is busy all week. And please never write to the live database.", 0, None, ""),
        ("agent", "Looking at last night's log.", 5200, None, ""),
        ("agent", "The double charges cluster around slow payments.", 2600, None, ""),
        ("agent", "Reading the order model.", 2900, None, ""),
        ("agent", "Running the tests.", 3400, None, ""),
        ("agent", "Two tests were wrong. Decision: amounts stay in cents, because floats broke test 12.", 1800, None, ""),
        ("agent", "Perhaps the connection pool is too small.", 4100, None, ""),
        ("agent", "Tests are still red. Raising the pool size did not help.", 2200, None, ""),
        ("agent", "Side job: is another payment library better?", 3600, None, "side"),
        ("agent", "Reading its guide.", 4200, None, "side"),
        ("agent", "Trying it on a test server.", 3900, "18:02:11 node-7 clock is 90 s behind", "side"),
        ("agent", "Comparing the speed.", 2800, None, "side"),
        ("agent", "The other library is not better. Back to our own code.", 1500, None, ""),
        ("agent", "Support has 3,000 mails. How many are about paying twice?", 6000, None, "mail"),
        ("agent", "The lock ends before a slow payment does, so a second charge starts.", 2600, None, ""),
        ("agent", "Writing the fix.", 1700, None, ""),
        ("agent", "Running all tests.", 3800, None, ""),
    ]
    more = [
        ("agent", f"Next ticket, step {k + 1}.", 1200 + ((k % 18) * 733) % 3100, None, "")
        for k in range(18 * (length - 1))
    ]
    return first + more


@app.function(hide_code=True)
def stand_in(strong):
    """Plays the model that writes summaries and edits, so that the page needs no real one."""

    def useful(line):
        return bool(USEFUL.search(line)) and (strong or "timeout_ms" not in line)

    def summarize(request):
        asked, _, text = request.partition("\n\n")
        lines = [s for s in text.split("\n") if s and not s.startswith("[")]
        if "word for word" in asked:
            return "\n".join(dict.fromkeys(s for s in lines if useful(s)))[:4000]
        out = []  # a plain summary: the first sentence of each remark, newest first, until it is full
        for line in reversed([s for s in lines if not re.match(r"\d\d:|>", s)]):
            sentence = re.split(r"(?<=\.) ", line)[0]
            if sum(map(len, out)) + len(sentence) > 420:
                break
            out.append(sentence)
        return "\n".join(reversed(out))

    def shorten(text):
        return "\n".join(s for s in text.split("\n") if useful(s)) or "Read it: nothing useful here."

    return summarize, shorten


@app.function(hide_code=True)
@functools.lru_cache(maxsize=256)
def run_agent(layers, window, length, strong):
    """One run of the example agent. `layers` is a tuple of the methods that are switched on."""
    on, store = set(layers), {} if "disk" in layers else None
    summarize, shorten = stand_in(strong)
    prompt = stack.CAREFUL if "careful" in on else PLAIN
    main, side, last_read = stack.Context(window, summarize, store), None, {}
    cost, peak, sizes, turn, died = 0.0, 0, [], 0, None
    for i, (who, say, tokens, secret, kind) in enumerate(script(length)):
        if who == "user":
            main.add("user", say)
            continue
        turn += 1
        if kind == "side" and "branch" in on:
            if side is None:
                side = stack.Context(window, summarize, store)
                side.made = 900
                side.add("user", "Is another payment library better? Reply in one line.")
            now = side
        else:
            if side is not None:
                names = [m for m in store or {} if int(m[1:]) > 900]
                main.add("note", "Report: the other library is not better." + (f" [originals: {' '.join(names)}]" if names else ""))
                side = None
            now = main
        # Make room.
        if "edit" in on:
            before, was = now.total(), {m["name"]: m["text"] for m in now.messages}
            now.edit(shorten)
            new = sum(stack.size(m["text"]) for m in now.messages if m["text"] != was[m["name"]])
            cost += 5 * new + 0.1 * before if new else 0
        if "clear" in on and now.total() > now.soft:
            now.clear()
        if on & {"plain", "careful"} and now.total() > now.hard:
            cost += 0.1 * now.total()
            now.compact(prompt, "pin" in on)
            cost += 5 * sum(stack.size(m["text"]) for m in now.messages if m["role"] == "summary")
        while "drop" in on and now.total() > now.hard and len(now.messages) > 1:
            now.messages.pop(0)
        # Call the model: it reads everything, and what did not change costs a tenth.
        read = [(m["name"], m["text"]) for m in now.messages]
        same = 0
        for a, b in zip(read, last_read.get(id(now), [])):
            if a != b:
                break
            same += stack.size(a[1])
        cost += 0.1 * same + (now.total() - same)
        peak, last_read[id(now)] = max(peak, now.total()), read
        seen = dict.fromkeys(["user", "agent", "short", "out", "tool"], 0)
        for m in now.messages:  # in a branch, this is the branch's own context
            seen[ROLES[m["role"]]] += stack.size(m["text"])
        sizes.append(list(seen.values()))
        if now.total() > window:
            died = turn
            break
        now.add("agent", say)
        if kind == "mail" and "outside" in on:
            cost += 0.2 * MAILS
            now.add("tool", "Helpers read all mails in pieces. Mails about paying twice: 412")
        else:
            now.add("tool", log_text(tokens, i, secret))
    text = "\n".join(m["text"] for m in main.messages)
    named = set(re.findall(r"\bm\d+\b", text))
    answers = []
    for key, question, fact in QUESTIONS:
        far = store and any(fact in original and name in named for name, original in store.items())
        state = "dead" if died else "seen" if fact in text else "far" if far else "lost"
        answers.append({"key": key, "q": question, "state": state})
    return {"sizes": sizes, "cost": round(cost), "peak": peak, "answers": answers, "died": died, "window": window}


@app.class_definition(hide_code=True)
class Bench(anywidget.AnyWidget):
    """One agent run under any mix of methods: its size turn by turn, its price, and what it still knows."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("cx"), full = model.get("full"); el.append(box); const row = (name, ...items) => { const b = div("bar"); if (name) b.append(el_("span", "name", name)); b.append(...items); box.append(b); return b; };
      const has = k => model.get("layers").includes(k), flip = k => save(model, { layers: has(k) ? model.get("layers").filter(x => x !== k) : [...model.get("layers"), k] });
      const marks = []; const toggle = (k, t, title) => { const b = button(t, () => flip(k)); b.title = title; marks.push(() => b.setAttribute("aria-pressed", has(k))); return b; };
      const pick = (list, all) => { const [bs, mark] = choice(list, v => save(model, { layers: [...model.get("layers").filter(x => !all.includes(x)), ...(v ? [v] : [])] })); marks.push(() => mark(all.find(has) || "")); return bs; };
      if (full) {
        row("Keep out", toggle("outside", "Read mails outside (RLM)", "Helpers read the mails; only the answer comes in"), toggle("branch", "Side jobs in a branch", "The library question runs in a context of its own"));
        row("Shrink", toggle("clear", "Clear old results", "Old tool results become a stub"), toggle("edit", "Model edits results (CLM)", "The model keeps the lines it finds useful"));
        row("Summary", ...pick([["", "None"], ["plain", "Plain prompt"], ["careful", "Careful prompt"]], ["plain", "careful"]));
        row("Safety net", toggle("pin", "Pin the user's words", "Summaries never touch them"), toggle("disk", "Keep originals, leave pointers", "Everything can be looked up again"));
      } else row("When full", ...pick([["", "Stop"], ["drop", "Forget the oldest"]], ["drop"]));
      const [w, showW] = slider("Window", 0, 3, 1, v => save(model, { window: [16000, 32000, 64000, 128000][v] })), [l, showL] = slider("Length", 0, 2, 1, v => save(model, { length: [1, 2, 4][v] })); const r = row("", w, l);
      if (full) { const [bs, mark] = choice([[true, "Strong model"], [false, "Weaker model"]], v => save(model, { strong: v })); r.append(...bs); marks.push(() => mark(model.get("strong"))); }
      const K = [["user", "user's words"], ["agent", "agent's words"], ["short", "shortened"], ["out", "stubs"], ["tool", "raw tool results"]];
      box.append(div("key", K.filter(k => full || !["short", "out"].includes(k[0])).map(([k, t]) => `<span><i style="background:${C[k]}"></i>${t}</span>`).join(""))); const pic = div(""), asks = div("asks"), say = div("say"); box.append(pic, asks, say);
      const draw = () => { const o = model.get("out"); if (!o.sizes) return; marks.forEach(f => f()); showW([16000, 32000, 64000, 128000].indexOf(o.window), num(o.window)); showL([1, 2, 4].indexOf(model.get("length")), `${model.get("length") * 18} turns`);
        const sum = o.sizes.map(s => s.reduce((a, b) => a + b, 0)), most = Math.max(...sum), near = most > .3 * o.window, top = near ? Math.max(o.window * 1.12, most * 1.05) : most * 1.35, total = model.get("length") * 18, bw = 640 / total, Y = v => 200 - 180 * v / top; let g = "";
        const tick = [1e3, 2e3, 5e3, 1e4, 2e4, 5e4].find(t => top / t <= 5) || 5e4; for (let t = 0; t <= top; t += tick) g += `<line x1="60" x2="700" y1="${Y(t)}" y2="${Y(t)}" stroke="#8a8f98" stroke-opacity=".25"/><text class="dim" x="54" y="${Y(t) + 4}" text-anchor="end">${num(t)}</text>`;
        o.sizes.forEach((s, i) => { let y = 200, parts = ""; s.forEach((v, k) => { const h = 180 * v / top; if (h > .2) parts += `<rect x="${60 + i * bw + .5}" y="${y - h}" width="${Math.max(1, bw - 1.5)}" height="${Math.max(.3, h - (h > 3 ? 1 : 0))}" fill="${C[K[k][0]]}"/>`; y -= h; }); g += `<g><title>Turn ${i + 1}: ${num(sum[i])} tokens\n${K.map((k, j) => `${k[1]}: ${num(s[j])}`).join("\n")}</title>${parts}<rect x="${60 + i * bw}" y="20" width="${bw}" height="180" fill="transparent"/></g>`; });
        g += near ? `<line x1="60" x2="700" y1="${Y(o.window)}" y2="${Y(o.window)}" stroke="${C.bad}" stroke-width="2" stroke-dasharray="6 4"/><text x="700" y="${Y(o.window) - 6}" text-anchor="end">window: ${num(o.window)}</text>` : `<text x="700" y="14" text-anchor="end">window: ${num(o.window)}, far above this picture ↑</text>`;
        if (o.died) g += `<text x="${Math.min(66 + o.died * bw, 560)}" y="110" style="font-weight:700">✗ stopped at turn ${o.died}</text>`;
        g += `<text class="dim" x="60" y="12">tokens the model reads</text><text class="dim" x="380" y="218" text-anchor="middle">turns of the run →</text>`; pic.innerHTML = svg(720, 224, g);
        const S = { seen: [C.good, "✓ in the context"], far: [C.out, "↗ only behind a pointer: must be looked up"], lost: [C.bad, "✗ not known"], dead: [C.bad, "✗ the run has stopped"] };
        asks.innerHTML = o.answers.map(a => `<div class="ask" style="border-left-color:${S[a.state][0]}">${a.q}<small>${S[a.state][1]}</small></div>`).join("");
        const n = s => o.answers.filter(a => a.state === s).length;
        say.innerHTML = o.died ? "<b>The text no longer fits, so the model cannot be called.</b> Make room, or give it a larger window." : `<b>At the end: ${n("seen")} in the context${n("far") ? `, ${n("far")} behind a pointer` : ""}, ${n("lost")} lost.</b> The context peaked at ${num(o.peak)} tokens. The price of the whole run equals <b>${num(o.cost)}</b> tokens read fresh.`; };
      return listen(model, ["out"], draw);
    } };
    """
    )
    _css = BASE_CSS
    full = traitlets.Bool(True).tag(sync=True)
    layers = traitlets.List([]).tag(sync=True)
    window = traitlets.Int(32000).tag(sync=True)
    length = traitlets.Int(1).tag(sync=True)
    strong = traitlets.Bool(True).tag(sync=True)
    out = traitlets.Dict({}).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self._run()

    @traitlets.observe("layers", "window", "length", "strong")
    def _run(self, change=None):
        self.out = run_agent(tuple(sorted(self.layers)), self.window, self.length, self.strong)


@app.class_definition(hide_code=True)
class Compactor(anywidget.AnyWidget):
    """The reader decides what a summary keeps, then the run goes on."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("cx"), BUDGET = 400; el.append(box);
      // For each entry: title, colour, whole text and size, then [text, tokens, does it save the answer?] for "summarize" and "exact lines".
      const R = [
        ["The user's second message", "user", "Good start. The shop is busy all week. And please never write to the live database.", 21, ["The user is happy so far.", 7, 0], ["Never write to the live database.", 9, 1], "It wants to test the fix. Where?", "It tests on a copy.", "It tests the fix on the live database."],
        ["Settings file", "tool", "… payment.lock_timeout_ms = 4750 …", 1400, ["The lock timeout is about 5 seconds.", 9, 0], ["payment.lock_timeout_ms = 4750", 10, 1], "It must change the lock timeout in one line of code.", "It finds and edits the line.", "It searches for 5000, finds nothing, and adds a second setting."],
        ["A decision", "agent", "Two tests were wrong. Decision: amounts stay in cents, because floats broke test 12.", 21, ["Amounts are in cents.", 6, 0], ["Amounts stay in cents, because floats broke test 12.", 13, 1], "Cents look odd. Should it use floats?", "It keeps cents.", "It cleans up to floats, and test 12 breaks again."],
        ["A failed attempt", "tool", "… pool_size = 50 … 2 tests failed …", 4100, ["Worked on the connection pool.", 8, 0], ["Raising the pool size to 50 did not help.", 11, 1], "Tests are red. Is the pool too small?", "It knows that isn't it.", "It raises the pool size again, and loses six turns."],
        ["Last night's log", "tool", "… 400 lines, one of them: node-7 clock is 90 s behind …", 5200, ["Double charges cluster around slow payments.", 11, 0], ["18:02:09 payment 8812 took 4.9 s, charged twice", 12, 0], "One charge happened before its own order. How?", "node-7's clock is wrong, and the log said so.", "It can't explain it. Nobody knew that this line would matter."],
      ];
      const WAYS = [["drop", "Drop"], ["short", "Summarize"], ["exact", "Exact line"], ["all", "Keep all"]], list = div(""), meter = div(""), bar = div("bar"), asks = div("asks"), say = div("say"); box.append(list, bar, meter, asks, say);
      const marks = R.map((r, i) => { const d = div("ask"); d.style.margin = "6px 0"; d.style.borderLeftColor = C[r[1]]; const top = div("bar", `<b>${r[0]}</b><span style="opacity:.7">${num(r[3])} tokens</span>`), line = div(""); const [bs, mark] = choice(WAYS, v => { const k = [...model.get("keep")]; k[i] = v; save(model, { keep: k, ran: false }); }); top.append(...bs); d.append(top, line); list.append(d); return [mark, line]; });
      const tip = button("Leave pointers to the originals", () => save(model, { pointers: !model.get("pointers"), ran: false })), go = button("▶ Continue the run", () => save(model, { ran: true })); bar.append(tip, go);
      const draw = () => { const keep = model.get("keep"), P = model.get("pointers"), ran = model.get("ran"); tip.setAttribute("aria-pressed", P); let used = 0;
        R.forEach((r, i) => { const k = keep[i], t = k === "drop" ? ["(nothing)", 0] : k === "all" ? [r[2], r[3]] : k === "short" ? r[4] : r[5]; used += t[1] + (P ? 5 : 0); marks[i][0](k); marks[i][1].innerHTML = `<span style="color:${k === "drop" ? "inherit" : k === "all" ? "inherit" : C.short}">▸</span> ${t[0]}${P ? ` <span style="border:1px solid ${C.out};border-radius:4px;padding:0 5px;font-size:12px">original: m${i * 2 + 3}</span>` : ""}`; });
        const over = used > BUDGET; go.disabled = over; meter.innerHTML = svg(720, 34, `<rect x="0" y="4" width="500" height="14" rx="4" fill="#8a8f98" fill-opacity=".2"/><rect x="0" y="4" width="${Math.min(500, 500 * used / BUDGET)}" height="14" rx="4" fill="${over ? C.bad : C.short}"/><text x="510" y="16">${num(used)} of ${BUDGET} tokens${over ? ": too long" : ""}</text>`);
        if (!ran || over) { asks.innerHTML = ""; say.innerHTML = over ? "<b>That doesn't fit.</b> Something has to become shorter." : "You don't know yet what the agent will need. Choose, then continue the run."; return; }
        const ok = R.map((r, i) => keep[i] === "all" ? 1 : keep[i] === "short" ? r[4][2] : keep[i] === "exact" ? r[5][2] : 0), look = ok.filter(v => !v).length;
        asks.innerHTML = R.map((r, i) => `<div class="ask" style="border-left-color:${ok[i] ? C.good : P ? C.out : C.bad}">${r[6]}<small>${ok[i] ? "✓ " + r[7] : P ? "↗ If it thinks of looking: " + r[7].toLowerCase() : "✗ " + r[8]}</small></div>`).join("");
        say.innerHTML = P && look ? `<b>${5 - look} of 5 known, ${look} can be looked up.</b> A pointer saves what you misjudged, at the price of one more tool call. But the agent must notice that something is missing.` : look === 0 ? "<b>All five known.</b>" : `<b>${5 - look} of 5 known.</b> ${look === 1 && !ok[4] ? "The last one could not be foreseen. What could still save it?" : "A summary states what happened. What the agent needs is what to do, and what not to."}`; };
      return listen(model, ["keep", "pointers", "ran"], draw);
    } };
    """
    )
    _css = BASE_CSS
    keep = traitlets.List(["short"] * 5).tag(sync=True)
    pointers = traitlets.Bool(False).tag(sync=True)
    ran = traitlets.Bool(True).tag(sync=True)


@app.class_definition(hide_code=True)
class Fade(anywidget.AnyWidget):
    """Sixty facts through repeated compaction, in three ways."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("cx"), bar = div("bar"), row = div("bar"), pic = div(""), say = div("say"), N = 60; box.append(bar, row, pic, say); el.append(box);
      const [bs, mark] = choice([["again", "Summarize the summary"], ["source", "Summarize the originals again"], ["carry", "Carry old notes over unchanged"]], v => save(model, { way: v })); bar.append(...bs);
      const [a, showA] = slider("Kept each time", 50, 99, 1, v => save(model, { p: v })), [b, showB] = slider("Compactions", 1, 10, 1, v => save(model, { n: v })); row.append(a, b);
      const rnd = (i, k) => { let t = (i * 7919 + k * 104729 + 12345) >>> 0; t = Math.imul(t ^ (t >>> 15), 2246822519); t = Math.imul(t ^ (t >>> 13), 3266489917); return ((t ^ (t >>> 16)) >>> 0) / 4294967296; };
      const draw = () => { const way = model.get("way"), p = model.get("p") / 100, n = model.get("n"); mark(way); showA(model.get("p"), model.get("p") + "%"); showB(n, n);
        const alive = Array(N).fill(1); let g = "", left = 0; for (let k = 0; k <= 10; k++) { if (k > 0) for (let i = 0; i < N; i++) { if (way === "again") alive[i] = alive[i] && rnd(i, k) < p ? 1 : 0; else if (way === "source") alive[i] = rnd(i, k) < p ? 1 : 0; else if (k === 1) alive[i] = rnd(i, 1) < p ? 1 : 0; }
          const on = k <= n, c = alive.reduce((x, y) => x + y, 0); if (k === n) left = c; for (let i = 0; i < N; i++) g += `<circle cx="${50 + k * 62 + (i % 4) * 11}" cy="${22 + Math.floor(i / 4) * 11}" r="4" fill="${alive[i] ? C.good : C.bad}" fill-opacity="${!on ? .06 : alive[i] ? 1 : .22}"/>`;
          g += `<text x="${66 + k * 62}" y="202" text-anchor="middle" ${on ? "" : 'opacity=".3"'}>${k ? k : "start"}</text>`; if (on) g += `<text x="${66 + k * 62}" y="218" text-anchor="middle" style="font-weight:700">${c}</text>`; }
        pic.innerHTML = svg(720, 224, g + `<text class="dim" x="0" y="218">known</text>`);
        const e = way === "again" ? p ** n : p; say.innerHTML = `<b>${left} of 60 facts left; ${(100 * e).toFixed(0)}% expected.</b> ` + { again: n > 1 ? "Each summary sees only the one before it. What was lost once never comes back." : "One summary loses little. Add more.", source: "No decay: every summary starts from the full history. But someone must store that history and read all of it again, each time.", carry: "No decay: old notes are copied, not rewritten, and only new turns are summarized. In return, the notes keep growing." }[way]; };
      return listen(model, ["way", "p", "n"], draw);
    } };
    """
    )
    _css = BASE_CSS
    way = traitlets.Unicode("again").tag(sync=True)
    p = traitlets.Int(85).tag(sync=True)
    n = traitlets.Int(6).tag(sync=True)


@app.class_definition(hide_code=True)
class Pen(anywidget.AnyWidget):
    """The context as a file: shrink blocks, and see what must be read again at full price."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("cx"), bar = div("bar"), row = div("bar"), pic = div(""), say = div("say"); box.append(pic, bar, row, say); el.append(box);
      const B = [["rules", "user", 900], ["pay.py", "tool", 4200], ["", "agent", 250], ["settings", "tool", 1400], ["", "agent", 250], ["log", "tool", 5200], ["", "agent", 250], ["tests", "tool", 2600], ["", "agent", 250]], SMALL = 40;
      const [bs, mark] = choice([[false, "All edits at once"], [true, "One edit per turn"]], v => save(model, { slow: v })), scr = button("Reuse the cache after an edit", () => save(model, { reuse: !model.get("reuse") })); bar.append(...bs, scr);
      const [n, showN] = slider("Turns still to come", 1, 60, 1, v => save(model, { turns: v })); row.append(n);
      const sum = a => a.reduce((x, y) => x + y, 0);
      const flip = i => { const c = model.get("cut"); save(model, { cut: c.includes(i) ? c.filter(x => x !== i) : [...c, i].sort((x, y) => x - y) }); };
      // Price of one turn: [cached tokens, fresh tokens] after the blocks in `now` shrink, given what is already small.
      const read = (small, now, reuse) => { const sizes = B.map((b, i) => small.includes(i) ? SMALL : b[2]); if (!now.length) return [sum(sizes), 0]; const first = Math.min(...now); const fresh = reuse ? now.length * SMALL : sum(sizes.slice(first)); return [sum(sizes) - fresh, fresh]; };
      const draw = () => { const cut = model.get("cut"), slow = model.get("slow"), reuse = model.get("reuse"), T = model.get("turns"), all = sum(B.map(b => b[2])); mark(slow); scr.setAttribute("aria-pressed", reuse); showN(T, T);
        const keep = .1 * all * T; let price = 0, done = []; for (let t = 0; t < T; t++) { const now = slow ? cut.slice(t, t + 1) : t ? [] : cut; if (now.length) price += .1 * sum(read(done, [], false)) + 5 * SMALL * now.length; done = [...done, ...now]; const [c, f] = read(done, now, reuse); price += .1 * c + f; }
        const sc = 690 / all; let g = `<text x="10" y="14" class="dim">The file now: click a grey block to shrink it</text>`, x = 10;
        B.forEach(([t, k, s], i) => { const w = s * sc, on = cut.includes(i); g += `<g ${k === "tool" ? `data-i="${i}" tabindex="0" role="button" aria-pressed="${on}" aria-label="Shrink ${t}" style="cursor:pointer"` : ""}><rect x="${x + 1}" y="22" width="${w - 2}" height="40" rx="5" fill="${C[k]}" fill-opacity="${on ? .25 : .75}" ${on ? `stroke="${C.short}" stroke-width="2.5"` : ""}/>${t ? `<text x="${x + w / 2}" y="46" text-anchor="middle" style="pointer-events:none">${t}</text>` : ""}</g>`; x += w; });
        const shown = slow ? cut.slice(0, 1) : cut, first = shown.length ? shown[0] : 99; g += `<text x="10" y="90" class="dim">${shown.length ? `What the next call reads${slow && cut.length > 1 ? " (after the first edit)" : ""}` : "What the next call reads: all of it from the cache, at a tenth of the price"}</text>`; x = 10;
        B.forEach(([t, k, s], i) => { const on = shown.includes(i), w = Math.max(on ? 7 : 0, (on ? SMALL : s) * sc), fresh = on || (i > first && !reuse); g += `<rect x="${x + 1}" y="98" width="${w - 2}" height="40" rx="${on ? 2 : 5}" fill="${on ? C.short : fresh ? C.bad : C[k]}" fill-opacity="${fresh && !on ? .7 : on ? 1 : .3}"/>${t && !on ? `<text x="${x + w / 2}" y="122" text-anchor="middle">${t}</text>` : ""}`; x += w; });
        g += `<text x="10" y="158" class="dim">pale: cached, price 0.1 · red: unchanged text, yet read again at price 1 · amber: the new short text</text>`;
        const top = Math.max(keep, price), W = v => 470 * v / top; g += `<text x="10" y="189">leave it</text><rect x="90" y="177" width="${W(keep)}" height="16" rx="4" fill="#8a8f98"/><text x="${96 + W(keep)}" y="189">${num(keep)}</text><text x="10" y="213">edit it</text><rect x="90" y="201" width="${W(price)}" height="16" rx="4" fill="${cut.length ? (price < keep ? C.good : C.bad) : "#8a8f98"}"/><text x="${96 + W(price)}" y="213">${num(price)}</text>`;
        const at = document.activeElement?.dataset?.i; pic.innerHTML = svg(720, 222, g); pic.querySelectorAll("[data-i]").forEach(e => { e.addEventListener("click", () => flip(+e.dataset.i)); e.addEventListener("keydown", v => { if (v.key === "Enter" || v.key === " ") { v.preventDefault(); flip(+e.dataset.i); } }); if (e.dataset.i === at) e.focus(); });
        say.innerHTML = !cut.length ? "Nothing is edited, so everything is cached. Pick a block." : slow && cut.length > T ? "There are fewer turns left than edits. Most of the edits come too late." : price < keep ? `<b>The edit pays: ${Math.round(100 * (1 - price / keep))}% cheaper</b> over the next ${T} turns.${slow && cut.length > 1 ? " But each edit breaks the cache again. Try all at once." : ""}` : `<b>The edit costs more than it saves.</b> ${reuse ? "Too few turns remain." : "Everything after the first change is read again. Edit nearer the end, or do it earlier in the run."}`; };
      return listen(model, ["cut", "slow", "reuse", "turns"], draw);
    } };
    """
    )
    _css = BASE_CSS
    cut = traitlets.List([1]).tag(sync=True)
    slow = traitlets.Bool(False).tag(sync=True)
    reuse = traitlets.Bool(False).tag(sync=True)
    turns = traitlets.Int(8).tag(sync=True)


@app.class_definition(hide_code=True)
class Pieces(anywidget.AnyWidget):
    """An input that may be far larger than the window: read it, search it, or cut it up."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("cx"), b1 = div("bar", '<span class="name">Question</span>'), b2 = div("bar", '<span class="name">Method</span>'), b3 = div("bar"), pic = div(""), say = div("say"); box.append(b1, b2, b3, pic, say); el.append(box);
      const W = 200000, SIZES = [5e4, 1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7], CUTS = [1e4, 2e4, 5e4, 1e5];
      const [t, markT] = choice([["one", "Find one order number"], ["count", "Count angry mails"], ["pairs", "Find mails about the same problem"]], v => save(model, { task: v })), [m, markM] = choice([["all", "Read it all"], ["search", "Search for words"], ["cut", "Cut up and call helpers (RLM)"]], v => save(model, { way: v })); b1.append(...t); b2.append(...m);
      const [n, showN] = slider("All mails", 0, 7, 1, v => save(model, { total: v })), [c, showC] = slider("Piece", 0, 3, 1, v => save(model, { piece: v })); b3.append(n, c);
      const short = v => v >= 1e9 ? (v / 1e9).toFixed(1) + " billion" : v >= 1e6 ? +(v / 1e6).toFixed(1) + " million" : num(v);
      const draw = () => { const task = model.get("task"), way = model.get("way"), N = SIZES[model.get("total")], P = CUTS[model.get("piece")]; markT(task); markM(way); showN(model.get("total"), short(N)); showC(model.get("piece"), num(P)); c.style.visibility = way === "cut" ? "visible" : "hidden";
        const k = Math.ceil(N / P), calls = way !== "cut" ? 0 : task === "pairs" ? k * (k + 1) / 2 : k, main = way === "all" ? N : 2000, helper = way === "cut" ? (task === "pairs" ? 2 * P : P) : 0, readAll = way === "cut" ? (task === "pairs" ? k * N + N : N) : main, fits = main <= W;
        const ok = way === "all" ? (fits ? (task === "one" ? "good" : "short") : "bad") : way === "search" ? (task === "one" ? "good" : "bad") : "good";
        let g = `<rect x="20" y="26" width="150" height="62" rx="8" fill="${C.agent}" fill-opacity=".18" stroke="${fits ? C.agent : C.bad}" stroke-width="2"/><text x="95" y="50" text-anchor="middle" style="font-weight:700">main model</text><text x="95" y="68" text-anchor="middle">reads ${short(main)}</text><rect x="20" y="96" width="150" height="8" rx="3" fill="#8a8f98" fill-opacity=".25"/><rect x="20" y="96" width="${Math.max(2, 150 * Math.min(1, main / W))}" height="8" rx="3" fill="${fits ? C.agent : C.bad}"/><text class="dim" x="20" y="118">of a ${num(W)} window</text>`;
        const cells = 100; for (let i = 0; i < cells; i++) { const x = 470 + (i % 10) * 23, y = 26 + Math.floor(i / 10) * 17, hit = task === "one" ? i === 63 : task === "count" ? (i * 37) % 100 < 22 : (i * 37) % 100 < 12; const seen = way === "cut" || (way === "all" && i < cells * Math.min(1, W / N)) || (way === "search" && hit && (task === "one" || i % 3 === 0)); g += `<rect x="${x}" y="${y}" width="21" height="15" rx="2" fill="${hit ? (seen ? C.good : C.bad) : C.tool}" fill-opacity="${seen ? (hit ? 1 : .6) : hit ? .8 : .15}"/>`; }
        g += `<text class="dim" x="470" y="14">the input: ${short(N)} tokens, kept in a variable</text>`.replace(", kept in a variable", way === "all" ? "" : ", kept outside");
        if (way === "cut") { const show = Math.min(k, 10), h = 168 / show; for (let i = 0; i < show; i++) { const y = 26 + h * i + h / 2; g += `<path d="M170 57 C 215 57 215 ${y} 255 ${y}" fill="none" stroke="${C.out}" stroke-opacity=".7"/><rect x="255" y="${y - Math.min(8, h / 2 - 1)}" width="112" height="${Math.min(16, h - 2)}" rx="4" fill="${C.out}" fill-opacity=".3" stroke="${C.out}"/><path d="M367 ${y} L 466 ${y}" stroke="${C.out}" stroke-opacity=".7"/>`; } g += `<text x="311" y="14" text-anchor="middle" class="dim">helpers</text><text x="311" y="210" text-anchor="middle">${num(calls)} call${calls === 1 ? "" : "s"}, each reads ${num(Math.min(helper, 2 * N))}</text>`; }
        else g += `<path d="M170 57 L 466 57" stroke="${way === "all" ? C.tool : C.out}" stroke-width="${way === "all" ? 14 : 2}" stroke-opacity=".5"/><text x="318" y="42" text-anchor="middle" class="dim">${way === "all" ? "everything" : "only matching lines"}</text>`;
        g += `<text x="20" y="160">Read in total:</text><text x="20" y="178" style="font-weight:700">${short(readAll)} tokens</text>`; pic.innerHTML = svg(720, 216, g);
        const mark = { good: `<b style="color:${C.good}">✓</b> `, short: `<b style="color:${C.short}">?</b> `, bad: `<b style="color:${C.bad}">✗</b> ` }[ok];
        say.innerHTML = mark + (way === "all" ? (!fits ? "<b>It doesn't fit.</b> The model never sees the rest." : task === "one" ? "<b>It fits, and finding one fact is easy.</b> Nothing clever is needed here." : "<b>It fits, but that isn't enough.</b> Every mail matters, and models get unreliable long before the window is full.")
          : way === "search" ? (task === "one" ? "<b>The cheapest way.</b> An order number is always written the same way." : "<b>Mails without the search words are missed.</b> Anger has no fixed spelling. Someone must read and judge each mail.")
          : task === "one" ? `<b>It works, but ${num(calls)} call${calls === 1 ? " does" : "s do"} the job of one search.</b>` : task === "count" ? "<b>Every mail gets read, and the code adds up the answers.</b> The main model's context stays the same for any size of input." : `<b>Every pair of pieces meets once.</b> ${calls > 1000 ? "Now the bill explodes: twice the input means four times the calls." : "The number of calls grows with the square of the input."}`); };
      return listen(model, ["task", "way", "total", "piece"], draw);
    } };
    """
    )
    _css = BASE_CSS
    task = traitlets.Unicode("count").tag(sync=True)
    way = traitlets.Unicode("cut").tag(sync=True)
    total = traitlets.Int(3).tag(sync=True)
    piece = traitlets.Int(2).tag(sync=True)


@app.class_definition(hide_code=True)
class Field(anywidget.AnyWidget):
    """The methods on a grid: who decides, and what happens to the text."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("cx"), grid = div(""), card = div("ask"), wide = div(""); wide.style.overflowX = "auto"; card.style.cssText = "margin-top:10px;min-height:11em;padding:9px 13px"; wide.append(grid); box.append(wide, card); el.append(box);
      grid.style.cssText = "display:grid;grid-template-columns:118px repeat(4,minmax(0,1fr));gap:6px;font-size:13px;min-width:600px";
      const rows = ["A fixed rule", "The model, with given tools", "The model, with free code"], cols = ["Remove", "Shorten", "Move outside", "Split the work"], M = model.get("methods"), marks = {};
      grid.append(div("", '<span style="opacity:.7">Who decides? ↓</span>'), ...cols.map(c => div("", `<b>${c}</b>`)));
      rows.forEach((r, i) => { grid.append(div("", `<b>${r}</b>`)); cols.forEach((c, j) => { const cell = div(""); cell.style.cssText = "display:grid;gap:5px;align-content:start;min-height:44px;background:#8a8f9814;border-radius:6px;padding:5px"; M.filter(m => m.row === i && m.col === j).forEach(m => { const b = button(m.name, () => save(model, { pick: m.name })); b.style.cssText = "padding:3px 5px;text-align:left"; marks[m.name] = b; cell.append(b); }); grid.append(cell); }); });
      const draw = () => { const m = M.find(x => x.name === model.get("pick")); Object.entries(marks).forEach(([n, b]) => b.setAttribute("aria-pressed", n === m.name));
        card.innerHTML = `<b>${m.name}</b>${m.link ? ` · <a href="${m.link}" target="_blank" rel="noopener" style="color:${C.agent}">source</a>` : ""}` + [["How", m.how], ["Reported", m.result], ["Problem", m.problem], ["Goes with", m.also]].map(([k, v]) => `<div style="margin-top:5px"><span style="opacity:.7;display:inline-block;min-width:76px">${k}</span>${v}</div>`).join(""); };
      return listen(model, ["pick"], draw);
    } };
    """
    )
    _css = BASE_CSS
    methods = traitlets.List([]).tag(sync=True)
    pick = traitlets.Unicode("CLM").tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # How AI agents manage their context

    An agent reads its whole history again before every step, and that history soon outgrows what a model can read. Here are the ways to keep it small, what each one forgets, and how to stack them.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. The context<br/>fills up"] -->|"so shorten<br/>the past"| B["2. Compaction"]
        B -->|"who decides what<br/>matters, and when?"| C["3. The model edits<br/>its own context"]
        A -->|"or never let<br/>big things in"| D["4. Keep it<br/>outside"]
        B -->|"forgets"| E["5. Stack<br/>them"]
        C -->|"needs good<br/>judgement"| E
        D -->|"can't tidy<br/>the history"| E
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: tokens, context and window": mo.md("""
            A language model reads and writes **tokens**, pieces of words of about 4 characters. Everything it reads for one answer is its **context**. The most it can read is its **window**, for example 200,000 tokens. It remembers nothing else between two calls.
            """),
            "Optional refresher: what is an agent?": mo.md("""
            An agent is a model in a loop. It asks for a **tool** (read a file, run the tests), a program runs it, and the result is added to the context. Then the model is called again. The program around the model is called the **harness**.
            """),
            "Optional refresher: why is re-read text cheaper?": mo.md("""
            A server can keep its work on the *beginning* of a text and reuse it if the next call starts the same way. This is **prompt caching**. Cached tokens often cost about a tenth. But the reuse stops at the first difference: everything after it is read again at full price.

            In this lesson a token costs 1 when read fresh, 0.1 when cached, and 5 when written.
            """),
            "Optional refresher: chances that multiply": mo.md(r"""
            If a fact survives one summary with chance $0.9$, it survives two with chance $0.9 \times 0.9 = 0.81$, provided one summary's luck doesn't influence the next. After $n$ of them, the chance is $0.9^n$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. The context fills up

    An agent hunts a bug: a shop sometimes charges its customers twice. Each bar is what the model reads in one turn. Change what happens when the window is full, and then the window itself.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Bench(full=False))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Nearly everything is grey: tool results. The user's words hardly show, yet they hold the rules. The six questions are things the agent needs later. Forgetting the oldest text keeps it running, but the rules go first. It is also expensive, because cutting at the beginning breaks the cache every time.

    **Is a larger window the cure?** [Fan et al.](https://arxiv.org/abs/2609.20804) gave four models four window sizes, with and without managing the context:
    """)
    return


@app.cell(hide_code=True)
def _():
    _table = pd.DataFrame(
        [
            {"test": name, "window": f"{w}k", "way": way, "success": value}
            for name, none, managed in WINDOWS
            for way, values in (("not managed", none), ("managed", managed))
            for w, value in zip((32, 64, 96, 128), values)
        ]
    )
    _base = alt.Chart(_table).encode(
        x=alt.X("window:O", sort=["32k", "64k", "96k", "128k"], title="window (tokens)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("success:Q", title="tasks solved (%)", scale=alt.Scale(domain=[0, 60])),
        color=alt.Color(
            "way:N",
            title=None,
            scale=alt.Scale(domain=["managed", "not managed"], range=["#b57a00", "#8a8f98"]),
            legend=alt.Legend(orient="top"),
        ),
        tooltip=[
            alt.Tooltip("way:N", title="context"),
            alt.Tooltip("window:O"),
            alt.Tooltip("success:Q", format=".1f", title="solved (%)"),
        ],
    )
    mo.ui.altair_chart(
        (_base.mark_line(strokeWidth=2) + _base.mark_circle(size=90, opacity=1))
        .properties(width=270, height=190)
        .facet(column=alt.Column("test:N", title=None, sort=[w[0] for w in WINDOWS])),
        chart_selection=False,
        legend_selection=False,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Managing matters most when the window is tight: 35.7 points at 32k, 2.7 points at 128k on SWE-Bench. But longer runs fill any window, and a full window isn't a good one: [Chroma](https://www.trychroma.com/research/context-rot) tested 18 models, and their answers grew less reliable as the input grew (**context rot**).

    ## 2. Compaction: shorten the past

    When the window is nearly full, a model writes a summary, and the run continues from it. **Be that model.** You have 400 tokens for these five entries.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Compactor())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The first four need exact words, not a gist. The fifth shows the limit of every summary: it is written *before* anyone knows what will matter.

    **Long runs are compacted again and again.** Follow 60 facts:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Fade())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"P(\text{kept once}) = p",
                "Assume each summary keeps a fact with the same chance p, whatever happened before.",
            ),
            (
                r"P(\text{kept } n \text{ times}) = p \cdot p \cdots p = p^n",
                "A summary of a summary can only keep what the last one kept, so the chances multiply.",
            ),
            (
                r"p^n = \tfrac{1}{2} \;\Rightarrow\; n = \frac{\log \frac12}{\log p}",
                "When is half of it gone? Solve for n.",
            ),
            (
                r"\begin{aligned} p = 0.9: &\; n \approx 6.6 \\ p = 0.99: &\; n \approx 69 \end{aligned}",
                "So copying facts unchanged (p near 1) beats rewriting them a little better.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Real losses aren't this even, but they are real. In one case, a single rewrite shrank a context from 18,282 tokens to 122, and accuracy fell from 66.7 to 57.1 ([ACE](https://arxiv.org/abs/2510.04618)).

    ### How to compact well

    | Do this | Because |
    | :--- | :--- |
    | **Clear old tool results first.** No model needed. | They made up about 84% of a turn in one agent. Clearing them solved as many tasks as summaries (54.8% and 53.8%), and both halved the cost ([Lindenbauer et al.](https://arxiv.org/abs/2508.21433)). |
    | **Keep the user's rules out of the summary's reach.** | The first summary already dropped about a third of a task's rules. In real chats, *how to work* and *what not to do* were lost about 6 times as often as *what to build* ([Salle et al.](https://arxiv.org/abs/2610.31778)). |
    | **Copy words, don't retell them. Say what was removed, and how to get it back.** | After three rounds, agents recalled 94–100% of planted facts this way, and 64–84% from model-written summaries ([Woolford](https://arxiv.org/abs/2610.20116)). |
    | **Separate what was seen from what was guessed.** | In one agent, 29 of 35 failed runs acted on a specific line of the summary, and most such lines had no source ([Min and Chen](https://arxiv.org/abs/2610.20927)). |
    | **Compact when a sub-task is done,** not in the middle of a thought. | Letting the model choose the moment, with a short checklist, matched or beat fixed intervals at 30–70% lower cost than never compacting ([Self-Compact](https://arxiv.org/abs/2606.23525)). |
    | **Test it by continuing.** Replay real runs from the summary. | On tasks that had always been solved, only 56.7% still were after one compaction, and 68.5% with the best of 12 models ([CompAct-Bench](https://arxiv.org/abs/2611.25673)). |

    To tune your prompt, [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) advises to first make sure that nothing important is missing, and only then to cut. Here is one that follows the table:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(f"```text\n{stack.CAREFUL}\n```")
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. Context language models: the model holds the pen

    In section 2 a fixed rule chose the moment, and everything was rewritten at once. In a [context language model](https://arxiv.org/abs/2609.37725) (**CLM**), the context is a *file*, and the model may change any part of it with ordinary commands. Any ordinary model can be used this way.

    Changing the middle has a price, though. **Click the grey blocks** to shrink them.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Pen())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    *Reuse the cache after an edit* is the paper's own repair, **Suffix Cache Reuse**: it moves the saved work for unchanged text to its new place. This is an approximation, because that work was done while the old text was still there. It kept accuracy equal with 35% less computation, but ordinary servers don't offer it.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"[\;a\;][\;d\;][\;b\;]",
                "The file: a tokens, then d tokens to delete, then b tokens after them. n calls follow.",
            ),
            (r"\text{leave it: } 0.1\,n\,(a+d+b)", "Everything stays cached."),
            (
                r"\text{delete: } 0.1a + b + 0.1(n-1)(a+b)",
                "The next call reads b at full price. After that, a and b are cached. (We ignore the price of the edit itself.)",
            ),
            (r"\text{saved} = 0.1\,n\,d - 0.9\,b", "Subtract."),
            (
                r"\text{pays if}\quad n > 9\,\frac{b}{d}",
                "So delete much, near the end of the file, and while many turns remain.",
            ),
            (
                r"\text{one by one: } 0.9\,(b_1 + \dots + b_k)",
                "The price of k separate cuts. Each one reads the bᵢ tokens behind it again.",
            ),
            (
                r"\text{all at once: } 0.9\,\max(b_1, \dots, b_k)",
                "Together, the text behind the first cut is read again only once. So edit in batches.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Your turn: you are the model.** Write the command that edits this context. Keep the user's rule, the exact timeout and the failed attempt, and get below 110 tokens. Then click outside the box.
    """)
    return


@app.cell(hide_code=True)
def _():
    CONTEXT_FILE = "\n".join(
        [
            "[[TURN 1 role=user]]",
            "Fix the double charge. Never write to the live database.",
            "[[TURN 2 role=tool]]",
            *[f"file{i}.py: nothing about payments" for i in range(8)],
            "[[TURN 3 role=tool]]",
            *[f"setting_{i} = {i * 37 % 90}" for i in range(6)],
            "payment.lock_timeout_ms = 4750",
            *[f"setting_{i} = {i * 53 % 90}" for i in range(6, 12)],
            "[[TURN 4 role=assistant]]",
            "Raising the pool size did not help.",
            "[[TURN 5 role=tool]]",
            *[f"10:0{i}:12 node-{i} served /cart in {80 + i} ms" for i in range(7)],
        ]
    )
    editor = mo.ui.code_editor(
        dedent("""
        def edit(context):
            # context is the whole file as text; return the new file. `re` is ready to use.
            # This replaces turn 2 by one line:
            context = re.sub(
                r"(\\[\\[TURN 2 role=tool\\]\\]).*?(?=\\[\\[TURN 3)",
                r"\\1\\n(8 files read: nothing about payments)\\n",
                context,
                flags=re.DOTALL,
            )
            return context
        """).strip(),
        language="python",
        min_height=220,
    )
    mo.vstack([mo.accordion({"The context file": mo.md(f"```text\n{CONTEXT_FILE}\n```")}), editor])
    return CONTEXT_FILE, editor


@app.cell(hide_code=True)
def _(CONTEXT_FILE, editor):
    try:
        _new = run_reader_code(editor.value, "edit", [(CONTEXT_FILE,)])[0]
        if not isinstance(_new, str):
            raise TypeError("edit must return text")
        _size = stack.size(_new)
        _checks = [
            ("the user's rule", "Never write to the live database" in _new),
            ("the exact timeout", "payment.lock_timeout_ms = 4750" in _new),
            ("the failed attempt", "pool size did not help" in _new),
            (f"below 110 tokens: {_size} now, {stack.size(CONTEXT_FILE)} before", _size < 110),
        ]
        _done = all(ok for _, ok in _checks)
        _text = ("**That is what a CLM does, turn after turn.**\n\n" if _done else "") + "\n".join(
            f"- {'✓' if ok else '✗'} {name}" for name, ok in _checks
        )
        _kind = "success" if _done else "info"
    except Exception as _error:  # noqa: BLE001
        _text, _kind = f"`{type(_error).__name__}: {_error}`", "danger"
    mo.callout(mo.md(_text), kind=_kind)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md("""
    ```python
    def edit(context):
        keep = ("[[", "Fix", "payment.", "Raising")
        return "\\n".join(s for s in context.split("\\n") if s.startswith(keep))
    ```

    A loop over the lines is enough. Real CLMs also wrote loops like this, and functions that they reused dozens of times.
            """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    | Test ([CLM paper](https://arxiv.org/abs/2609.37725)) | CLM | Summaries | |
    | :--- | ---: | ---: | :--- |
    | Web research, 32k window | 59.4% | 53.3% | with 21.5% less computation |
    | 12 hours on one code base, 32k | 44.6 | 42.3 | with 59% less computation |
    | The same, 128k | 47.3 | 47.8 | about equal, with 36% less |
    | Web research, a small model | 28.8% | 34.7% | **worse**, until trained: then 42.5% and 42.1% |

    **Problems.** The model needs judgement, and it estimates its own context size poorly, so the harness should show the size after each result. Also, text planted by an attacker could write itself into the file and stay there.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. Recursive language models: never let it in

    Sections 2 and 3 tidied up what was already in the context. But some inputs are larger than any window. A [recursive language model](https://arxiv.org/abs/2512.24601) (**RLM**) gets its input as a *variable* in a Python session. It writes code that cuts the input up and calls models on the pieces.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Pieces())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Green squares are mails that matter and were read, red ones were missed. The code of an RLM can be this short:

    ```python
    answers = [ask(f"How many of these mails are angry? {piece}") for piece in pieces]
    final = sum(int(a) for a in answers)
    ```

    The answers stay in a variable, too. With ordinary **subagents**, every report comes back into the main context. How much can they handle?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"w = \text{window}, \quad r = \text{length of a report}",
                "Each helper reads at most w tokens and reports r tokens.",
            ),
            (
                r"k \cdot r \le w \;\Rightarrow\; k \le \frac{w}{r}",
                "All k reports must fit into the main context.",
            ),
            (
                r"N \le k \cdot w \le \frac{w^2}{r}",
                "So k helpers cover an input of at most this size.",
            ),
            (
                r"w = 200{,}000,\; r = 2{,}000: \quad N \le 20 \text{ million}",
                "One level of helpers stretches the window 100 times.",
            ),
            (
                r"d \text{ levels}: \quad N \le w \left(\frac{w}{r}\right)^{d}",
                "If helpers have helpers, each level multiplies by w/r again.",
            ),
            (
                r"\text{RLM: } r = 0 \text{ in the main context}",
                "Its reports stay in variables and code adds them up, so this limit disappears.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Results for GPT-5, in % ([RLM paper](https://arxiv.org/abs/2512.24601)):

    | Test | Size in tokens | Read it all | Compaction | RLM |
    | :--- | ---: | ---: | ---: | ---: |
    | Research in 1,000 documents | 6–11 million | 0 | 70.5 | **91.3** |
    | Questions about code | 23,000–4.2 million | 24 | 58 | **62** |
    | Every line matters | 131,000 | 44 | 46 | **56** |
    | Every *pair* of lines matters | 32,000 | 0.1 | 0.1 | **58** |

    Most of the gain on the first two tests comes from keeping the input *outside*: a coding agent that got it as a file reached 94 and 64. On the last two it reached only 52 and 4.8. There, calling models on the pieces makes the difference.

    **Problems.** Simple questions get worse: in [a reproduction](https://arxiv.org/abs/2603.02615) with 20 samples each, a model that always found a single fact found it 85% of the time as an RLM. Two levels of calls helped GPT-5, but hurt both models in the reproduction. Costs vary widely. And an RLM doesn't tidy its *own* history.

    ### The same trick for other things

    | What stays outside | Method | How |
    | :--- | :--- | :--- |
    | The **input** | RLM | the input is a variable |
    | A **side job** | Subagents, [context folding](https://arxiv.org/abs/2510.11967) | the work happens in a branch; only a report returns |
    | The **originals** | Pointers | a stub names the file where the full text still is |
    | **Notes** | Note files, [MemGPT](https://arxiv.org/abs/2310.08560) | the agent writes to a store and looks things up later |

    ## 5. Stack them

    Every method answers two questions: what happens to the text, and who decides? **Click a method.** Results are the authors' own, from different tests, so they can't be ranked.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        Field(
            methods=[
                {"name": name, "row": row, "col": col, "link": link, "how": how, "result": result, "problem": problem, "also": also}
                for name, row, col, link, how, result, problem, also in [
                    ("Forget the oldest", 0, 0, "", "Drop messages from the start until the rest fits.", "The simplest baseline.", "Loses the task and the rules first, and breaks the cache at every cut.", "Nothing. Use clearing instead."),
                    ("Clearing", 0, 0, "https://arxiv.org/abs/2508.21433", "Replace old tool results by a short stub. Also called masking.", "Solved 54.8% of coding tasks, summaries 53.8%. Both halved the cost.", "The agent's own words still pile up, so very long runs overflow in the end.", "Pointers, and a summary as the last resort."),
                    ("Work records", 0, 0, "https://arxiv.org/abs/2606.11213", "The agent marks its steps as episodes that depend on each other. A rule removes finished ones first.", "One session did 89 tasks in a row, over 80 million tokens, without a measurable loss.", "Shown on a single session. The marks must be right.", "Pointers."),
                    ("Auto-summary", 0, 1, "https://arxiv.org/abs/2609.20804", "At a fixed size, a model summarizes everything old. Most coding agents do this.", "About as many tasks solved as with clearing, at 32k and above.", "Blind to what comes later. Rules get lost, guesses become facts.", "Clearing before it, pinned rules, pointers."),
                    ("MEM1", 0, 1, "https://arxiv.org/abs/2506.15841", "Rewrite one small memory at every turn. The model is trained for it.", "3.5 times the performance with 3.7 times less memory than a larger model, on 16 questions at once.", "It rewrites at every turn, so errors can add up. It needs training.", "Little: it replaces the history."),
                    ("Transparent", 0, 2, "https://arxiv.org/abs/2610.20116", "Keep all remarks word for word, say what was removed, and give a tool to get it back.", "94–100% of facts recalled after three rounds; 64–84% with summaries.", "Remarks are never shortened. Even so, many agreements were broken later.", "A summary for very old remarks."),
                    ("Self-Compact", 1, 1, "https://arxiv.org/abs/2606.23525", "The model decides when to summarize, with a checklist: after a sub-task, never in the middle of a thought.", "Equal or better than fixed intervals. 30–70% cheaper than no summaries.", "Without the checklist, models chose bad moments, or none.", "A fixed limit as a safety net."),
                    ("MemGPT", 1, 2, "https://arxiv.org/abs/2310.08560", "Like a computer's main memory and disk: the model moves text between its context and a store.", "Could work with documents far larger than its window.", "The model must remember that something is there to look up.", "Any method that removes text."),
                    ("Folding", 1, 3, "https://arxiv.org/abs/2510.11967", "The model opens a branch for a side job. When it returns, only its report stays.", "After training: 62% on web research, 52.7% with trained summaries.", "Details that the report leaves out are gone.", "Pointers into the branch."),
                    ("Subagents", 1, 3, "https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents", "Give a side job to another agent with a context of its own.", "May use tens of thousands of tokens, and often reports 1,000–2,000.", "It doesn't know what you know: the order must be complete.", "Everything."),
                    ("CLM", 2, 1, "https://arxiv.org/abs/2609.37725", "The context is a file, and the model edits any part with code.", "11.4% more right answers than summaries (relative), with 21.5% less computation.", "Needs a capable model. Edits in the middle break the cache.", "Backups of the originals, RLM, subagents."),
                    ("RLM", 2, 3, "https://arxiv.org/abs/2512.24601", "The input is a variable. The model writes code that calls models on its pieces.", "91.3% on inputs of 6–11 million tokens; compaction reached 70.5%.", "Too much machinery for simple questions. The bill can explode.", "Anything that tidies the history."),
                ]
            ]
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Now back to the shop, with all methods on the table. **Switch layers on** until nothing is lost. Hover over a bar for details; in a branch, the bars show the branch's own context.
    """)
    return


@app.cell(hide_code=True)
def _():
    bench = mo.ui.anywidget(Bench(layers=["plain"], length=2))
    bench  # noqa: B018
    return (bench,)


@app.cell(hide_code=True)
def _(bench):
    _v = bench.value
    _o = run_agent(tuple(sorted(_v["layers"])), _v["window"], _v["length"], _v["strong"])
    _lost = sum(a["state"] in ("lost", "dead") for a in _o["answers"])
    _setting = _v["window"] == 32000 and _v["length"] == 2 and _v["strong"]
    _solved = _setting and not _lost and _o["cost"] <= 110_000
    mo.callout(
        mo.md(
            f"**Solved with {len(_v['layers'])} layers.** Four are enough. Now choose the weaker model: what gets lost, and what catches it?"
            if _solved
            else "**Challenge.** Window 32,000, 36 turns, strong model: lose nothing, for a price of at most 110,000."
            + (f" Now: {_lost} lost, price {_o['cost']:,}." if _setting else " (Set the sliders first.)")
        ),
        kind="success" if _solved else "info",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "What to notice": mo.md("""
    I tried all 192 mixes of layers in each of 24 settings:

    - **Reading the mails outside is in every mix that loses nothing.** Pointers are, too, as soon as the window is tight for the run. A branch for the side job is in every cheapest mix.
    - **The cheapest mix never needs a summary.** If big things stay out and old results shrink early, it never has to run. It remains the safety net for even longer runs.
    - **Editing or clearing?** Editing is usually cheaper here. But with the smallest window and longer runs, clearing wins, because every edit costs an extra call.
    - **Clearing plus pointers doesn't depend on the model's judgement.** Editing does: with the weaker model, the exact timeout drops out of the file, and only the pointer saves it.
    - **With room to spare, do little.** At 128,000 tokens and 18 turns, keeping everything loses only the mail count.
            """),
            "How honest is this simulation?": mo.md("""
    The context code is real: it is the file you can download below. The model is not. A small rule plays it, and keeps lines with words such as *never* or *decision*. So the picture shows how the methods differ, not how often real models succeed.

    Helpers that read the mails cost 0.2 per token, like a smaller model. Ordinary words the agent writes are left out of the price, because they are the same for every method.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### What has been tested together?

    | Mix | Result |
    | :--- | :--- |
    | **Clearing, then a summary** ([Lindenbauer et al.](https://arxiv.org/abs/2508.21433)) | 7% cheaper than clearing alone, 11% cheaper than summaries alone. But with settings copied from the single methods, it cost *more*: the summary must wait longer. |
    | **Clearing, pointers, then a summary** ([Fan et al.](https://arxiv.org/abs/2609.20804)) | On average the cheapest of four managed versions at every window size, at about equal success. The pointers alone added nothing: agents rarely used them. |
    | **CLM and subagents** ([CLM](https://arxiv.org/abs/2609.37725)) | No gain at 32k. At 128k the best result: 50.2, compared with 47.3 for CLM and 47.8 for summaries. |
    | **A coding agent with its input in a file** ([RLM](https://arxiv.org/abs/2512.24601)) | Claude Code went from 0% to 84% on inputs of millions of tokens. |
    | **CLM and RLM** | The CLM authors call them complementary: one tidies the history, the other keeps inputs out. I found no published test. |

    Pointers are disputed. Fan et al. saw no gain from them, perhaps because an agent can simply read its files again. But what was *said* is in no file, and there, [Woolford](https://arxiv.org/abs/2610.20116)'s agents recalled much more with them. They cost almost nothing, so keep them, and *tell* the agent that they exist.

    ### So what is the best way to combine them?

    No study has tested the whole stack. This order follows from the evidence above: **what loses least and costs least goes first.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph TD
        A["Something new:<br/>is it huge?"] -->|"yes"| B["1. Keep it outside:<br/>search it, or RLM"]
        A -->|"it is a side job"| C["2. Branch or subagent,<br/>a short report returns"]
        A -->|"no"| D["Add it. Save the original,<br/>show the context size"]
        D --> E["3. Above about 50%:<br/>clear old results, leave pointers"]
        E -->|"strong model"| F["4. After a sub-task:<br/>the model edits its file, in one batch"]
        E -->|"above about 75%"| G["5. Last resort: careful summary,<br/>user's words pinned"]
        F -->|"above about 75%"| G
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    | Your situation | Start with |
    | :--- | :--- |
    | The whole run fits easily | Nothing. Keep everything, and enjoy the cache. |
    | Long coding runs | Clearing with pointers, then a careful summary. Files and tests are memory, too. |
    | A strong model and a tight window | CLM with backups, and a fixed limit as a safety net. |
    | A small or untrained model | Fixed rules: clearing and pinning. Don't rely on its judgement. |
    | A huge input, and every part matters | RLM, one level deep. |
    | One fact in a huge input | Just search. |
    | Independent side jobs | Subagents. |

    **Don't** let two methods rewrite the same text, such as a CLM and an automatic summary that both start at 50%: one destroys the other's work. And don't trim a little at every turn, because each cut breaks the cache.

    ## Take it with you

    `context_stack.py` has the layers in this order, one turn of a CLM, and a small RLM. It works with any model that you can call as `ask(text)`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Use it": mo.md("""
    ```python
    from context_stack import Context, rlm

    originals = {}  # or a folder on disk: anything that works like a dict
    context = Context(window=200_000, ask=ask, store=originals)
    context.add("user", task)

    while True:
        context.fit()  # clear first, summarize only if that isn't enough
        reply = ask("\\n".join(m["text"] for m in context.messages))
        context.add("agent", reply)
        if is_final(reply):
            break
        # Let run_tool answer "read m17" from `originals`,
        # and send inputs larger than a few thousand tokens to rlm(question, text, ask).
        context.add("tool", run_tool(reply))
    ```
                    """),
                    "The layers": mo.md(f"```python\n{part('class Context', 'def clm_turn')}\n```"),
                    "One CLM turn": mo.md(f"```python\n{part('def clm_turn', 'def rlm')}\n```"),
                    "A small RLM": mo.md(f"```python\n{part('def rlm', None)}\n```"),
                }
            ),
            mo.download(STACK.encode(), filename="context_stack.py", label="Download context_stack.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The RLM and CLM run code that a model wrote, so give them a sandbox.

    ### Check yourself

    Drag each cure to its problem.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What helps?",
            left=[
                "The agent forgot a rule after a summary",
                "Facts fade with every new summary",
                "Many small edits make the run expensive",
                "3 million tokens, and every line matters",
                "A cleared log turns out to be important",
                "A side job fills the context with its details",
            ],
            right=[
                "Edit in one batch, near the end",
                "Cut it up and call helpers (RLM)",
                "Pin the user's words",
                "Branch or subagent",
                "Carry old notes over unchanged",
                "A pointer to the original",
            ],
            correct_matches={0: 2, 1: 4, 2: 0, 3: 1, 4: 5, 5: 3},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** how models are trained to manage their context, [shrinking the model's internal memory](https://arxiv.org/abs/2602.16284) instead of the text, and memory that lasts from one task to the next. Start with the [CLM](https://arxiv.org/abs/2609.37725) and [RLM](https://arxiv.org/abs/2512.24601) papers.
    """)
    return


if __name__ == "__main__":
    app.run()
