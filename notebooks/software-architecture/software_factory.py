# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "anywidget",
#     "marimo",
#     "marimo-learn",
#     "traitlets",
#     "wigglystuff",
# ]
#
# [tool.curriculum]
# title = "Software factories: one for everything, or one per product?"
# summary = "Design a factory in which AI agents write and ship software: take parts out of the line, drag the checker, find the best crew, and work out what should be generic and what specialized."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Software factories")

with app.setup:
    import ast
    import math
    import random
    import sys
    import types
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    BASE = r"""
    // One meaning per colour, everywhere: blue = agents, green = works, red = broken, orange = people's time, violet = knowledge about one kind of product.
    const C = { agent: "#3b82c4", good: "#1f9d6b", bad: "#d64545", person: "#d98a1f", know: "#8a5cc2", idle: "#8a8f98" };
    const el_ = (tag, cls = "", html = "") => { const d = document.createElement(tag); d.className = cls; d.innerHTML = html; return d; };
    const div = (cls, html) => el_("div", cls, html);
    const button = (text, act) => { const b = el_("button", "", text); b.addEventListener("click", act); return b; };
    const listen = (model, names, draw) => { names.forEach(n => model.on(`change:${n}`, draw)); draw(); return () => names.forEach(n => model.off(`change:${n}`, draw)); };
    const save = (model, values) => { Object.entries(values).forEach(([k, v]) => model.set(k, v)); model.save_changes(); };
    // Buttons of which one is on: [value, text] pairs. Returns the buttons and a function that marks the current one.
    const choice = (list, act) => { const all = list.map(([v, t]) => [v, button(t, () => act(v))]); return [all.map(a => a[1]), now => all.forEach(([v, b]) => b.setAttribute("aria-pressed", v === now))]; };
    const slider = (label, min, max, step, act) => { const l = el_("label"), i = el_("input"), b = el_("b"); Object.assign(i, { type: "range", min, max, step }); i.setAttribute("aria-label", label); l.append(label, i, b); i.addEventListener("input", () => act(+i.value)); return [l, i, b]; };
    const svg = (w, h, inner, wide = w) => `<svg viewBox="0 0 ${w} ${h}" style="width:${wide}px;max-width:100%;display:block">${inner}</svg>`;
    const pct = v => `${Math.round(100 * v)}%`;
    """

    BASE_CSS = """
    .fa { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); }
    .fa button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .fa button[aria-pressed=true] { background: #8a8f9840; border-color: currentColor; } .fa button:disabled { opacity: .35; cursor: default; }
    .fa .bar { display: flex; flex-wrap: wrap; gap: 7px; margin: 4px 0 8px; align-items: center; } .fa .gap { width: 10px; }
    .fa label { display: inline-flex; align-items: center; gap: 7px; } .fa label b { min-width: 2.6em; font-variant-numeric: tabular-nums; }
    .fa input[type=range] { accent-color: #6b7280; width: 120px; }
    .fa .say { min-height: 2.9em; line-height: 1.45; margin: 8px 0; }
    .fa .cols { display: flex; flex-wrap: wrap; gap: 18px; align-items: flex-start; }
    .fa h5 { margin: 0 0 4px; font: 600 12px system-ui, sans-serif; color: light-dark(#59606b, #a9b0ba); }
    .fa svg text { font: 12px system-ui, sans-serif; fill: currentColor; } .fa svg .dim { opacity: .65; }
    .fa .line { display: flex; flex-wrap: wrap; gap: 6px; } .fa .line button { border-width: 2px; padding: 6px 9px; text-align: left; line-height: 1.25; }
    .fa .line button small { display: block; opacity: .7; } .fa .line button[aria-pressed=true] { background: #3b82c426; border-color: #3b82c4; } .fa .line button[aria-pressed=false] { border-style: dashed; opacity: .55; }
    .fa .bins { display: grid; grid-template-columns: repeat(auto-fit, minmax(96px, 1fr)); gap: 8px; } .fa .bin { border: 1px solid #8a8f9855; border-radius: 8px; padding: 6px; min-height: 118px; } .fa .bin h5 { min-height: 2.6em; }
    .fa .dots { display: flex; flex-wrap: wrap; gap: 4px; align-content: flex-start; } .fa .dot { width: 13px; height: 13px; border-radius: 50%; padding: 0; border: 2px solid transparent; } .fa button.dot[aria-pressed=true] { border-color: currentColor; }
    .fa table { border-collapse: collapse; } .fa th, .fa td { padding: 4px 7px; text-align: center; font-weight: 400; border: 0; } .fa td:first-child, .fa th:first-child { text-align: left; } .fa .scroll { overflow-x: auto; }
    .fa .mark { display: inline-block; min-width: 26px; padding: 2px 5px; border-radius: 5px; } .fa .mark.ok { background: #1f9d6b2e; } .fa .mark.no { background: #d64545; color: #fff; font-weight: 700; } .fa .mark.na { opacity: .35; }
    .fa .pack[aria-pressed=true] { background: #8a5cc233; border-color: #8a5cc2; }
    .fa .goals { display: grid; gap: 5px; margin: 8px 0; } .fa .goal { padding: 5px 10px; border-radius: 6px; border: 1px solid #8a8f9866; } .fa .goal.ok { border-color: #1f9d6b; background: #1f9d6b26; font-weight: 600; }
    """

    TINY = r'''
    """A tiny software factory: an order goes in, checked code comes out, or a person is asked."""

    import random

    # The job: round tenths of a cent to whole cents, so 18 becomes 2.
    EXAMPLES = {12: 1, 18: 2}  # the agent may see these
    HOLDOUT = {0: 0, 31: 3, 47: 5, 99: 10}  # the agent never sees these
    PACKS = {  # what only an expert knows: where does exactly half a cent go?
        "shop": {25: 3, 45: 5},  # up
        "bank": {25: 2, 45: 4},  # to the even neighbour, so errors cancel out
    }

    # Stands in for a coding agent, which writes good and bad drafts. Put a real one here.
    DRAFTS = {
        "half goes up": "def cents(t):\n    return (t + 5) // 10",
        "half goes to even": "def cents(t):\n    low, rest = divmod(t, 10)\n    return low + (rest > 5 or (rest == 5 and low % 2 == 1))",
        "cuts off": "def cents(t):\n    return t // 10",
        "learned the examples": "def cents(t):\n    return {12: 1, 18: 2}.get(t, 0)",
        "crashes": "def cents(t):\n    return t.rounded()",
    }


    def build(rng, failed):
        """Write a draft. The memory of failed drafts keeps the agent from repeating them."""
        return rng.choice([name for name in DRAFTS if name not in failed])


    def check(code, scenarios):
        """Run the code on every scenario. Returns the first problem, or None."""
        space = {}
        try:
            exec(code, space)  # a real factory does this in a sandbox
            for given, wanted in scenarios.items():
                got = space["cents"](given)
                if got != wanted:
                    return f"cents({given}) is {got}, not {wanted}"
        except Exception as error:
            return f"{type(error).__name__}: {error}"
        return None


    def run_line(scenarios, tries=4, seed=0):
        """Build and check until a draft passes. Returns its name, or None: ask a person."""
        rng, log = random.Random(seed), {}
        for _ in range(tries):
            draft = build(rng, log)
            log[draft] = check(DRAFTS[draft], scenarios)
            if log[draft] is None:
                return draft, log
        return None, log


    def order(customer, holdout=True, pack=True, tries=4, seed=0):
        """One order through the factory, with or without the hidden checks and the domain pack."""
        scenarios = EXAMPLES | (HOLDOUT if holdout else {}) | (PACKS[customer] if pack else {})
        return run_line(scenarios, tries, seed)


    def works(draft, customer):
        """The truth, which the customer finds out later."""
        return check(DRAFTS[draft], EXAMPLES | HOLDOUT | PACKS[customer]) is None
    '''
    TINY = dedent(TINY).strip() + "\n"
    factory = types.ModuleType("tinyfactory")
    exec(compile(TINY, "tinyfactory.py", "exec"), factory.__dict__)  # noqa: S102

    # Everything below is invented for the lesson.
    CLASH = {"flat": 0.05, "planner": 0.01}  # chance that a change clashes with one other agent's
    READS = {"all": 2, "risky": 10, "none": math.inf}  # changes per hour that get past the person
    # Days per order without and with a pack, days to build the pack, changes per order, wrong verdicts without a pack.
    FAMILIES = {
        "shop": {"without": 4, "with": 2, "pack": 15, "changes": 6, "misjudged": 0.04},
        "bank": {"without": 12, "with": 5, "pack": 30, "changes": 30, "misjudged": 0.35},
        "game": {"without": 6, "with": 4, "pack": 20, "changes": 30, "misjudged": 0.12},
        "pump": {"without": 30, "with": 12, "pack": 30, "changes": 60, "misjudged": 0.45},
    }
    # Orders, largest share of faults, budget in days.
    CASES = {
        "100 shops": ({"shop": 100}, 0.04, 375),
        "Three pumps": ({"pump": 3}, 0.03, 205),
        "A mixed studio": ({"shop": 40, "bank": 6, "game": 3, "pump": 2}, 0.04, 410),
    }


@app.function(hide_code=True)
def proof(steps, height=190):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def one_order(number, parts):
    """The fate of one order. Its luck is fixed, so that only the parts make the difference."""
    luck = random.Random(f"order {number}")
    misread, spoiled, clash = luck.random(), luck.random(), luck.random()
    drafts = [(luck.random(), luck.random()) for _ in range(3)]
    story = []
    if "sandbox" not in parts and spoiled < 0.2:
        return (
            "stuck",
            "Another agent overwrote its files halfway. Nobody noticed that work had stopped.",
        )
    wrong = "spec" not in parts and misread < 0.35
    for k in range(3 if "loop" in parts else 1):
        good = drafts[k][0] < 0.5 + (0.12 * k if "memory" in parts else 0)
        story.append(f"Draft {k + 1} is {'good' if good else 'broken'}.")
        if "checker" not in parts:
            story.append("Nobody checks it: the agent says it is done.")
            break
        if drafts[k][1] < (0.95 if good else 0.1):
            story.append("It passes the check.")
            break
        story.append("The check rejects it.")
    else:
        return (
            ("asked", " ".join([*story, "The factory asks a person."]))
            if "person" in parts
            else ("stuck", " ".join([*story, "Nobody is told."]))
        )
    if wrong:
        return "wrong", " ".join(
            [*story, "But the customer meant something else: there was no written spec."]
        )
    if good and "merge" not in parts and clash < 0.2:
        good = False
        story.append("Alone it works, but not together with another new change.")
    if good:
        return "works", " ".join(story)
    if "watch" in parts:
        return "caught", " ".join(
            [*story, "It breaks after release; the alarm goes off and the old version returns."]
        )
    return "broken", " ".join([*story, "It breaks at the customer."])


@app.class_definition(hide_code=True)
class Line(anywidget.AnyWidget):
    """The factory line. Take parts out, and see where 60 orders end up."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const root = div("fa"), bar = div("bar"), line = div("line"), say = div("say"), bins = div("bins"); let open = -1;
      const parts = model.get("parts"), btn = parts.map(([k, name, job]) => { const b = button(`${name}<small>${job}</small>`, () => { const on = model.get("on"); open = -1; save(model, { on: on.includes(k) ? on.filter(x => x !== k) : [...on, k] }); }); return [k, b]; });
      line.append(...btn.map(b => b[1])); bar.append(button("All parts", () => { open = -1; save(model, { on: parts.map(p => p[0]) }); }), button("Only an agent", () => { open = -1; save(model, { on: [] }); }));
      root.append(bar, line, say, bins); el.append(root);
      const kinds = [["works", "Works", C.good], ["asked", "A person is asked", C.person], ["caught", "Caught after release", "#e39a9a"], ["broken", "Broken at the customer", C.bad], ["wrong", "Not what was wanted", "#9c2f2f"], ["stuck", "Stuck, and nobody knows", C.idle]];
      const draw = () => { const on = model.get("on"), fate = model.get("fate"); btn.forEach(([k, b]) => b.setAttribute("aria-pressed", on.includes(k)));
        const n = k => fate.filter(f => f[0] === k).length; say.innerHTML = open < 0 ? `<b>${n("works")} of ${fate.length} orders work.</b> ${n("broken") + n("wrong")} hurt a customer, and ${n("stuck")} vanish. Click a dot for its story.` : `<b>Order ${open + 1}.</b> ${fate[open][1]}`;
        bins.replaceChildren(...kinds.map(([k, name, color]) => { const b = div("bin"), d = div("dots"); fate.forEach((f, i) => { if (f[0] !== k) return; const o = button("", () => { open = open === i ? -1 : i; draw(); }); o.className = "dot"; o.style.background = color; o.title = `Order ${i + 1}`; o.setAttribute("aria-label", `Order ${i + 1}: ${name}`); o.setAttribute("aria-pressed", open === i); d.append(o); }); b.append(el_("h5", "", `${name}: ${n(k)}`), d); return b; })); };
      return listen(model, ["fate"], draw);
    } };
    """
    )
    _css = BASE_CSS
    parts = traitlets.List(
        [
            ["spec", "Spec", "what counts as done"],
            ["sandbox", "Sandbox", "a separate room per agent"],
            ["checker", "Checker", "not the agent itself"],
            ["loop", "Loop", "try again, up to 3 times"],
            ["memory", "Memory", "learn from failed tries"],
            ["merge", "Merge queue", "test changes together"],
            ["watch", "Watch and undo", "after the release"],
            ["person", "Way out", "ask a person"],
        ]
    ).tag(sync=True)
    on = traitlets.List(["checker", "loop"]).tag(sync=True)
    fate = traitlets.List().tag(sync=True)

    def __init__(self):
        super().__init__()
        self.refresh()

    @traitlets.observe("on")
    def refresh(self, _change=None):
        self.fate = [list(one_order(i, set(self.on))) for i in range(60)]


@app.class_definition(hide_code=True)
class Gate(anywidget.AnyWidget):
    """A square of drafts: width = how many are good, height = how many pass. Drag its edges."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const S = { q: .5, a: .95, b: .2, tries: 1, peek: false }, root = div("fa"), bar = div("bar"), bar2 = div("bar"), say = div("say"), cols = div("cols"), L = div(), R = div(); let drag = null;
      const sq = document.createElementNS("http://www.w3.org/2000/svg", "svg"); sq.setAttribute("viewBox", "0 0 300 324"); sq.style.cssText = "width:300px;max-width:100%;touch-action:none;display:block;cursor:grab"; sq.setAttribute("role", "img");
      const knob = (key, text, lo, hi) => { const [l, i, b] = slider(text, lo, hi, 1, v => { S[key] = v / 100; draw(); }); return [l, () => { i.value = Math.round(100 * S[key]); b.textContent = pct(S[key]); }]; };
      const ks = [knob("q", "Good drafts", 5, 95), knob("a", "Good drafts that pass", 5, 100), knob("b", "Broken drafts that pass", 0, 100)];
      const [tl, ti, tb] = slider("Tries", 1, 10, 1, v => { S.tries = v; draw(); }), [pk, mark] = choice([[false, "Hidden checks"], [true, "The agent sees the checks"]], v => { S.peek = v; draw(); });
      bar.append(...ks.map(k => k[0])); bar2.append(tl, div("gap"), ...pk); L.append(el_("h5", "", "All first drafts: drag the edges"), sq); cols.append(L, R); root.append(bar, bar2, say, cols); el.append(root);
      const run = T => { let left = 1, good = 0, bad = 0, b = S.b; for (let k = 0; k < T; k++) { good += left * S.q * S.a; bad += left * (1 - S.q) * b; left *= 1 - S.q * S.a - (1 - S.q) * b; if (S.peek) b = 1 - (1 - b) * .75; } return [good, bad, left]; };
      const place = e => { const r = sq.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, ((e.clientY - r.top) / r.height * 324 - 4) / 300]; };
      sq.addEventListener("pointerdown", e => { const [x, y] = place(e), near = [["q", Math.abs(x - S.q)], [x < S.q ? "a" : "b", Math.abs(1 - y - (x < S.q ? S.a : S.b))]].sort((p, q) => p[1] - q[1])[0]; drag = near[0]; sq.setPointerCapture(e.pointerId); move(e); });
      const move = e => { if (!drag) return; const [x, y] = place(e); S[drag] = drag === "q" ? Math.min(.95, Math.max(.05, x)) : Math.min(1, Math.max(drag === "a" ? .05 : 0, 1 - y)); draw(); };
      sq.addEventListener("pointermove", move); ["pointerup", "pointercancel"].forEach(n => sq.addEventListener(n, () => { drag = null; }));
      const draw = () => { ks.forEach(k => k[1]()); ti.value = S.tries; tb.textContent = S.tries; mark(S.peek);
        const q = 300 * S.q, a = 300 * S.a, b = 300 * S.b, box = (x, y, w, h, c, o) => `<rect x="${x}" y="${y + 4}" width="${Math.max(0, w)}" height="${Math.max(0, h)}" fill="${c}" opacity="${o}"/>`, edge = (x1, y1, x2, y2) => `<line x1="${x1}" y1="${y1 + 4}" x2="${x2}" y2="${y2 + 4}" stroke="currentColor" stroke-width="4" stroke-linecap="round"/>`;
        sq.innerHTML = box(0, 0, q, 300 - a, C.good, .2) + box(0, 300 - a, q, a, C.good, .9) + box(q, 0, 300 - q, 300 - b, C.bad, .2) + box(q, 300 - b, 300 - q, b, C.bad, .9) + edge(0, 300 - a, q, 300 - a) + edge(q, 300 - b, 300, 300 - b) + edge(q, 0, q, 300) + `<text x="${Math.max(17, q / 2)}" y="320" text-anchor="middle">good</text><text x="${Math.min(278, q + (300 - q) / 2)}" y="320" text-anchor="middle">broken</text>`;
        const [g, w, n] = run(S.tries), share = g + w > 0 ? g / (g + w) : 0; root.dataset.share = share.toFixed(4);
        say.innerHTML = `<b>${pct(g + w)} of the orders are shipped, and ${pct(share)} of those work.</b> ${S.peek ? "An agent that sees the checks learns to please them, so every new try is less honest." : S.tries > 1 ? "More tries ship more orders. The share that works stays the same." : "Dark areas pass the check. Now raise the number of tries."}`;
        const rows = [1, 2, 3, 5, 10].map((T, i) => { const [g, w, n] = run(T), y = 20 + i * 38, on = T === S.tries; return `<text x="0" y="${y + 16}" ${on ? 'font-weight="700"' : ""}>${T} ${T > 1 ? "tries" : "try"}</text><rect x="54" y="${y}" width="${220 * g}" height="22" fill="${C.good}"/><rect x="${54 + 220 * g}" y="${y}" width="${220 * w}" height="22" fill="${C.bad}"/><rect x="${54 + 220 * (g + w)}" y="${y}" width="${220 * n}" height="22" fill="${C.person}" opacity=".45"/><text x="282" y="${y + 16}">${g + w > 0 ? pct(g / (g + w)) : "–"}</text>`; }).join("");
        R.innerHTML = `<h5>What happens to the orders, and the share of shipped ones that works</h5>` + svg(320, 236, rows + `<rect x="54" y="216" width="10" height="10" fill="${C.good}"/><text x="68" y="226">works</text><rect x="118" y="216" width="10" height="10" fill="${C.bad}"/><text x="132" y="226">broken</text><rect x="186" y="216" width="10" height="10" fill="${C.person}" opacity=".45"/><text x="200" y="226">ask a person</text>`, 340); };
      draw();
    } };
    """
    )
    _css = BASE_CSS


@app.function(hide_code=True)
def output_per_hour(agents, clash, capacity):
    """Finished changes per hour: what the crew delivers, or what the reviewers can read."""
    return min(agents / 4 * (1 - clash) ** (agents - 1), capacity)


@app.function(hide_code=True)
def shift(agents, clash, capacity, seed=0, hours=80):
    """Plays 80 hours by chance. Each frame: [building, starting again, waiting for review, done]."""
    rng, waiting, done, frames = random.Random(seed), 0, 0, [[agents, 0, 0, 0]]
    ready = 0.0
    for _ in range(hours):
        finished = sum(rng.random() < 1 / 4 for _ in range(agents))
        again = sum(rng.random() > (1 - clash) ** (agents - 1) for _ in range(finished))
        waiting += finished - again
        ready = min(ready + capacity, waiting)
        read = int(ready)
        ready -= read
        waiting, done = waiting - read, done + read
        frames.append([agents - again, again, waiting, done])
    return frames


@app.class_definition(hide_code=True)
class Floor(anywidget.AnyWidget):
    """80 hours on the factory floor, and the output for every crew size."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const root = div("fa"), bar = div("bar"), bar2 = div("bar"), bar3 = div("bar"), say = div("say"), cols = div("cols"), L = div(), R = div(); let t = 80, timer = 0;
      const [al, ai, ab] = slider("Agents", 1, 60, 1, v => { ab.textContent = v; clearTimeout(ai.t); ai.t = setTimeout(() => { stop(); t = 80; save(model, { agents: v }); }, 120); }), play = button("▶ Play 80 hours", () => { if (timer) return stop(); t = 0; play.textContent = "❚❚ Pause"; timer = setInterval(() => { t++; floor(); if (t >= 80) stop(); }, 70); });
      const stop = () => { clearInterval(timer); timer = 0; play.textContent = "▶ Play 80 hours"; };
      const [split, m1] = choice([["flat", "Agents pick their own work"], ["planner", "A planner splits the work"]], v => { stop(); t = 80; save(model, { split: v }); }), [review, m2] = choice([["all", "reads every change"], ["risky", "reads 1 in 5"], ["none", "reads nothing"]], v => { stop(); t = 80; save(model, { review: v }); });
      bar.append(al, play); bar2.append(...split); bar3.append("A person", ...review); cols.append(L, R); root.append(bar, bar2, bar3, say, cols); el.append(root);
      const pile = (n, x, y, color, most = 100) => { let s = ""; for (let i = 0; i < Math.min(n, most); i++) s += `<rect x="${x + i % 10 * 9}" y="${y - Math.floor(i / 10) * 9}" width="7" height="7" rx="1.5" fill="${color}"/>`; return s + `<text x="${x}" y="${y + 24}" font-weight="700">${n}</text>`; };
      const floor = () => { const [b, r, w, d] = model.get("frames")[t], crew = []; for (let i = 0; i < b + r; i++) crew.push(`<circle cx="${8 + i % 6 * 15}" cy="${166 - Math.floor(i / 6) * 15}" r="5.5" fill="${i < b ? C.agent : C.bad}"/>`);
        L.innerHTML = `<h5>Hour ${t}</h5>` + svg(330, 214, crew.join("") + `<text x="2" y="190" font-weight="700">${b + r}</text><text x="2" y="207">agents</text>` + pile(w, 112, 160, C.person, 160) + `<text x="112" y="201">wait for a person</text>` + pile(d, 224, 160, C.good, 160) + `<text x="224" y="201">done</text>`, 340); };
      const draw = () => { const n = model.get("agents"), D = model.get("data"); ai.value = n; ab.textContent = n; m1(model.get("split")); m2(model.get("review")); floor();
        const top = Math.max(4, Math.ceil(Math.max(...D.curve) * 1.15)), X = v => 34 + (v - 1) / 59 * 270, Y = v => 180 - Math.min(v, top) / top * 160, path = v => v.map((y, i) => `${i ? "L" : "M"}${X(i + 1)},${Y(y)}`).join("");
        const ticks = [0, .5, 1].map(f => { const v = Math.round(top * f * 10) / 10; return `<text class="dim" x="28" y="${Y(v) + 4}" text-anchor="end">${v}</text>`; }).join("");
        R.innerHTML = `<h5>Changes done per hour, by number of agents</h5>` + svg(320, 214, ticks + `<line x1="34" y1="180" x2="304" y2="180" stroke="#8a8f98"/><path d="${path(D.crew)}" fill="none" stroke="${C.agent}" stroke-width="2" stroke-dasharray="4 4"/>` + (D.capacity <= top ? `<line x1="34" x2="304" y1="${Y(D.capacity)}" y2="${Y(D.capacity)}" stroke="${C.person}" stroke-width="2" stroke-dasharray="4 4"/><text x="304" y="${Y(D.capacity) - 5}" text-anchor="end" style="fill:${C.person}">the person's limit</text>` : "") + `<path d="${path(D.curve)}" fill="none" stroke="${C.good}" stroke-width="3"/><circle cx="${X(n)}" cy="${Y(D.curve[n - 1])}" r="6" fill="${C.good}" stroke="#fff" stroke-width="2"/>` + [1, 20, 40, 60].map(v => `<text class="dim" x="${X(v)}" y="196" text-anchor="middle">${v}</text>`).join(""), 330); say.innerHTML = D.say; };
      const off = listen(model, ["data"], draw); return () => { stop(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    agents = traitlets.Int(12).tag(sync=True)
    split = traitlets.Unicode("flat").tag(sync=True)
    review = traitlets.Unicode("all").tag(sync=True)
    frames = traitlets.List().tag(sync=True)
    data = traitlets.Dict().tag(sync=True)

    def __init__(self):
        super().__init__()
        self.refresh()

    @traitlets.observe("agents", "split", "review")
    def refresh(self, _change=None):
        clash, capacity = CLASH[self.split], READS[self.review]
        self.frames = shift(self.agents, clash, capacity)
        curve = [output_per_hour(n, clash, capacity) for n in range(1, 61)]
        crew = [output_per_hour(n, clash, math.inf) for n in range(1, 61)]
        now, one_more = curve[self.agents - 1], output_per_hour(self.agents + 1, clash, capacity)
        if crew[self.agents - 1] > capacity:
            why = "The person is the slowest station: more agents only make the pile longer."
        elif one_more < now:
            why = "Too crowded: every extra agent destroys more work than it adds."
        else:
            why = "The agents are the slowest station, so one more still helps."
        if self.review == "none" and crew[self.agents - 1] <= capacity:
            why += " But now quality rests on the checker alone."
        self.data = {
            "curve": curve,
            "crew": crew,
            "capacity": min(capacity, 1e6),
            "say": f"<b>{now:.1f} changes per hour with {self.agents} agent{'s' if self.agents > 1 else ''}.</b> {why}",
        }


@app.class_definition(hide_code=True)
class Judge(anywidget.AnyWidget):
    """One verdict per row for all products, or a pack of its own for a product."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const rows = model.get("rows"), who = model.get("who"), root = div("fa"), bar = div("bar"), say = div("say"), wrap = div("scroll"), rule = rows.map(() => true), packs = new Set();
      const buttons = who.map((w, i) => { const b = button(`+ ${w} pack`, () => { packs.has(i) ? packs.delete(i) : packs.add(i); draw(); }); b.className = "pack"; return b; }); bar.append(...buttons); root.append(bar, say, wrap); el.append(root);
      const least = rows.reduce((s, r) => s + Math.min(r[1].filter(v => v === 1).length, r[1].filter(v => v === 0).length), 0);
      const draw = () => { let wrong = 0; buttons.forEach((b, i) => b.setAttribute("aria-pressed", packs.has(i))); const table = el_("table"), head = el_("tr", "", `<th>What the checker sees</th><th>Its verdict</th>` + who.map(w => `<th>${w}</th>`).join("")); table.append(head);
        rows.forEach(([text, wants], i) => { const tr = el_("tr", "", `<td>${text}</td>`), td = el_("td"), b = button(rule[i] ? "accept" : "reject", () => { rule[i] = !rule[i]; draw(); }); td.append(b); tr.append(td);
          wants.forEach((v, j) => { const bad = v !== null && !packs.has(j) && (v === 1) !== rule[i]; wrong += bad; tr.append(el_("td", "", `<span class="mark ${v === null ? "na" : bad ? "no" : "ok"}">${v === null ? "–" : v ? "wants it" : "forbids it"}</span>`)); }); table.append(tr); });
        wrap.replaceChildren(table); root.dataset.wrong = wrong; say.innerHTML = `<b>${wrong} wrong verdict${wrong === 1 ? "" : "s"}.</b> ` + (packs.size === who.length ? "Every product has its own rules now. Only the last two rows were the same for all." : packs.size ? "A pack brings the verdicts of one kind of product. The others still share one rule." : wrong > least ? "Click the verdicts, and get this as low as you can." : `This is the best that one rule for everybody can do: ${least} are left.`); };
      draw();
    } };
    """
    )
    _css = BASE_CSS
    who = traitlets.List(["shop", "bank", "game", "pump"]).tag(sync=True)
    rows = traitlets.List(
        [
            ["It rounds 2.5 cents up to 3", [1, 0, None, None]],
            ["A reading is missing: it guesses and goes on", [1, 0, 1, 0]],
            ["Too busy: it skips a step to stay on time", [None, 0, 1, 0]],
            ["An update reaches every user at once", [1, 0, 1, 0]],
            ["Pressing a button twice counts twice", [0, 0, 1, 0]],
            ["It crashes on an empty input", [0, 0, 0, 0]],
            ["It stores passwords in plain text", [0, 0, 0, 0]],
        ]
    ).tag(sync=True)


@app.function(hide_code=True)
def bill(orders, packs, core=100):
    """Cost in days: the shared core, the packs, and the orders."""
    pack = sum(FAMILIES[f]["pack"] for f in packs)
    work = sum(n * FAMILIES[f]["with" if f in packs else "without"] for f, n in orders.items())
    return core, pack, work


@app.class_definition(hide_code=True)
class Bills(anywidget.AnyWidget):
    """Four kinds of product. Drag how many are ordered, and decide which packs to build."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const F = model.get("families"), names = Object.keys(F), start = model.get("start"), S = { n: { ...start }, packs: new Set(["bank"]), help: 0 }, root = div("fa"), bar = div("bar"), say = div("say"), grid = div("cols"), total = div(); grid.style.gap = "12px";
      const [hl, hi, hb] = slider("Better models close the gap by", 0, 90, 10, v => { S.help = v / 100; draw(); }); bar.append(hl, div("gap"), button("Start again", () => { S.n = { ...start }; S.packs = new Set(["bank"]); S.help = 0; draw(); }));
      root.append(bar, say, grid, total); el.append(root); const M = { shop: 60, bank: 20, game: 20, pump: 10 };
      const without = f => F[f].with + (F[f].without - F[f].with) * (1 - S.help), cost = (f, pack) => pack ? F[f].pack + S.n[f] * F[f].with : S.n[f] * without(f);
      const cards = names.map(f => { const card = div(), s = document.createElementNS("http://www.w3.org/2000/svg", "svg"), [l, i, b] = slider("orders", 0, M[f], 1, v => { S.n[f] = v; draw(); }), p = button("", () => { S.packs.has(f) ? S.packs.delete(f) : S.packs.add(f); draw(); }); p.className = "pack"; i.style.width = "80px"; i.setAttribute("aria-label", `Orders: ${f}`); s.setAttribute("viewBox", "0 0 165 120"); s.style.cssText = "width:165px;display:block;touch-action:none;cursor:ew-resize"; let on = false;
        const at = e => { const r = s.getBoundingClientRect(); S.n[f] = Math.max(0, Math.min(M[f], Math.round(((e.clientX - r.left) / r.width * 165 - 8) / 149 * M[f]))); draw(); }; s.addEventListener("pointerdown", e => { on = true; s.setPointerCapture(e.pointerId); at(e); }); s.addEventListener("pointermove", e => { if (on) at(e); }); ["pointerup", "pointercancel"].forEach(n => s.addEventListener(n, () => { on = false; })); card.append(el_("h5", "", f), s, l, p); p.style.marginTop = "5px"; l.style.display = "flex"; grid.append(card); return [f, s, i, b, p]; });
      const draw = () => { hi.value = 100 * S.help; hb.textContent = pct(S.help); let missed = "";
        cards.forEach(([f, s, i, b, p]) => { const top = Math.max(F[f].pack + M[f] * F[f].with, M[f] * F[f].without), X = v => 8 + v / M[f] * 149, Y = v => 108 - v / top * 98, even = F[f].pack / (without(f) - F[f].with), n = S.n[f], has = S.packs.has(f); i.value = n; b.textContent = n; p.textContent = has ? "pack built" : "no pack"; p.setAttribute("aria-pressed", has);
          s.innerHTML = `<line x1="8" y1="108" x2="157" y2="108" stroke="#8a8f98"/><line x1="8" y1="108" x2="${X(M[f])}" y2="${Y(M[f] * without(f))}" stroke="${C.agent}" stroke-width="${has ? 1.5 : 3.5}"/><line x1="8" y1="${Y(F[f].pack)}" x2="${X(M[f])}" y2="${Y(F[f].pack + M[f] * F[f].with)}" stroke="${C.know}" stroke-width="${has ? 3.5 : 1.5}"/>` + (even <= M[f] ? `<line x1="${X(even)}" x2="${X(even)}" y1="${Y(even * without(f))}" y2="108" stroke="#8a8f98" stroke-dasharray="3 3"/><text class="dim" x="${X(even)}" y="119" text-anchor="middle">${even.toFixed(1)}</text>` : "") + `<circle cx="${X(n)}" cy="${Y(cost(f, has))}" r="6" fill="${has ? C.know : C.agent}" stroke="#fff" stroke-width="2"/>`;
          if ((cost(f, true) < cost(f, false)) !== has && cost(f, true) !== cost(f, false)) missed += `${missed ? ", " : ""}${f}`; });
        const sum = v => names.reduce((s, f) => s + v(f), 0), active = names.filter(f => S.n[f] > 0), best = f => cost(f, true) < cost(f, false), bars = [["One generic factory", 100, 0, sum(f => cost(f, false))], ["A factory per product", 100 * active.length, active.reduce((s, f) => s + F[f].pack, 0), active.reduce((s, f) => s + S.n[f] * F[f].with, 0)], ["Your core and packs", 100, sum(f => S.packs.has(f) ? F[f].pack : 0), sum(f => S.packs.has(f) ? S.n[f] * F[f].with : cost(f, false))]], big = Math.max(...bars.map(b => b[1] + b[2] + b[3]));
        total.innerHTML = `<h5 style="margin-top:12px">The whole bill, in days of work</h5>` + svg(560, 122, bars.map(([t, a, b, c], i) => { const y = i * 32, w = v => v / big * 330; return `<text x="0" y="${y + 17}">${t}</text><rect x="150" y="${y}" width="${w(a)}" height="24" fill="${C.idle}"/><rect x="${150 + w(a)}" y="${y}" width="${w(b)}" height="24" fill="${C.know}"/><rect x="${150 + w(a + b)}" y="${y}" width="${w(c)}" height="24" fill="${C.agent}"/><text x="${158 + w(a + b + c)}" y="${y + 17}" font-weight="700">${Math.round(a + b + c)}</text>`; }).join("") + `<rect x="150" y="104" width="10" height="10" fill="${C.idle}"/><text x="164" y="114">core</text><rect x="205" y="104" width="10" height="10" fill="${C.know}"/><text x="219" y="114">packs</text><rect x="268" y="104" width="10" height="10" fill="${C.agent}"/><text x="282" y="114">orders</text>`, 600);
        root.dataset.total = Math.round(bars[2][1] + bars[2][2] + bars[2][3]); say.innerHTML = missed ? `<b>Your choice isn't the cheapest yet.</b> Look again at: ${missed}.` : `<b>This is the cheapest choice.</b> ${names.filter(best).length ? "The packs that pay for themselves: " + names.filter(best).join(", ") + "." : "No pack pays for itself here, so generic wins."}`; };
      draw();
    } };
    """
    )
    _css = BASE_CSS
    families = traitlets.Dict().tag(sync=True)
    start = traitlets.Dict({"shop": 40, "bank": 6, "game": 3, "pump": 2}).tag(sync=True)

    def __init__(self):
        super().__init__(families=FAMILIES)


@app.function(hide_code=True)
def design(orders, agents, split, review, hidden, packs):
    """All five sections in one: share finished in 60 working days, faults per product, and cost in days."""
    good, passes_bad = 0.6, 0.1 if hidden else 0.4
    passed = good * 0.95 + (1 - good) * passes_bad
    faulty = (1 - good) * passes_bad / passed
    per_hour = min(agents / 4 * (1 - CLASH[split]) ** (agents - 1) * passed, READS[review])
    need = sum(n * FAMILIES[f]["changes"] for f, n in orders.items())
    done = min(1, per_hour * 480 / need)
    faults = {}
    for f in orders:
        misjudged = FAMILIES[f]["misjudged"] * (0.1 if f in packs else 1)
        faults[f] = (1 - (1 - faulty) * (1 - misjudged)) * (
            1 - {"all": 0.8, "risky": 0.5, "none": 0}[review]
        )
    core, pack, work = bill(orders, packs)
    extra = (20 if hidden else 0) + (10 if split == "planner" else 0) + agents / 2
    reading = need * done * {"all": 1, "risky": 0.2, "none": 0}[review] / 16
    return (
        done,
        faults,
        {"core": core + extra, "packs": pack, "orders": work * done, "people": reading},
    )


@app.class_definition(hide_code=True)
class Studio(anywidget.AnyWidget):
    """Design a whole factory for one of three lists of orders."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const root = div("fa"), say = div("say"), cols = div("cols"), L = div(), R = div(), G = div("goals"), bars = [0, 1, 2, 3].map(() => div("bar")), set = k => v => save(model, { [k]: v });
      const [cs, m0] = choice(model.get("cases").map(c => [c, c]), set("case")), [al, ai, ab] = slider("Agents", 1, 60, 1, v => { ab.textContent = v; clearTimeout(ai.t); ai.t = setTimeout(() => save(model, { agents: v }), 120); }), [sp, m1] = choice([["flat", "Agents pick their work"], ["planner", "A planner splits it"]], set("split")), [rv, m2] = choice([["all", "reads every change"], ["risky", "reads 1 in 5"], ["none", "reads nothing"]], set("review")), [ck, m3] = choice([[false, "The agent sees the checks"], [true, "Hidden checks"]], set("hidden"));
      const pk = ["shop", "bank", "game", "pump"].map(f => { const b = button(`${f} pack`, () => { const p = model.get("packs"); save(model, { packs: p.includes(f) ? p.filter(x => x !== f) : [...p, f] }); }); b.className = "pack"; return [f, b]; });
      bars[0].append("Orders:", ...cs); bars[1].append(al, div("gap"), ...sp); bars[2].append("A person", ...rv, div("gap"), ...ck); bars[3].append("Knowledge:", ...pk.map(p => p[1])); cols.append(L, R); root.append(...bars, say, cols, G); el.append(root);
      const draw = () => { const D = model.get("data"); m0(model.get("case")); m1(model.get("split")); m2(model.get("review")); m3(model.get("hidden")); ai.value = model.get("agents"); ab.textContent = model.get("agents"); pk.forEach(([f, b]) => { b.setAttribute("aria-pressed", model.get("packs").includes(f)); b.style.display = f in D.orders ? "" : "none"; });
        L.replaceChildren(el_("h5", "", "Faults per product, and the limit")); const keys = Object.keys(D.orders), top = Math.max(.12, ...Object.values(D.faults)) * 1.1; L.append(div("", svg(300, keys.length * 34 + 8, keys.map((f, i) => { const v = D.faults[f], ok = v <= D.limit, w = x => x / top * 150; return `<text x="0" y="${i * 34 + 18}">${D.orders[f]} × ${f}</text><rect x="75" y="${i * 34 + 2}" width="${w(v)}" height="22" fill="${ok ? C.good : C.bad}"/><line x1="${75 + w(D.limit)}" x2="${75 + w(D.limit)}" y1="${i * 34 - 2}" y2="${i * 34 + 28}" stroke="currentColor" stroke-width="2"/><text x="${82 + Math.max(w(v), w(D.limit))}" y="${i * 34 + 18}" font-weight="700">${(100 * v).toFixed(1)}%</text>`; }).join(""), 320)));
        const c = D.cost, all = c.core + c.packs + c.orders + c.people, big = Math.max(all, D.budget) * 1.05, W = v => v / big * 280; let x = 0; const part = (v, col) => { const s = `<rect x="${x}" y="14" width="${W(v)}" height="30" fill="${col}"/>`; x += W(v); return s; };
        R.innerHTML = `<h5>Cost in days, and the budget</h5>` + svg(300, 92, part(c.core, C.idle) + part(c.packs, C.know) + part(c.orders, C.agent) + part(c.people, C.person) + `<line x1="${W(D.budget)}" x2="${W(D.budget)}" y1="6" y2="52" stroke="currentColor" stroke-width="2"/>` + [["core", C.idle], ["packs", C.know], ["orders", C.agent], ["reading", C.person]].map(([t, col], i) => `<rect x="${i * 66}" y="66" width="10" height="10" fill="${col}"/><text x="${i * 66 + 14}" y="76">${t}</text>`).join(""), 320);
        say.innerHTML = D.say; G.replaceChildren(...D.goals.map(([t, ok]) => el_("div", "goal" + (ok ? " ok" : ""), (ok ? "✓ " : "○ ") + t))); };
      return listen(model, ["data"], draw);
    } };
    """
    )
    _css = BASE_CSS
    cases = traitlets.List(list(CASES)).tag(sync=True)
    case = traitlets.Unicode("100 shops").tag(sync=True)
    agents = traitlets.Int(30).tag(sync=True)
    split = traitlets.Unicode("flat").tag(sync=True)
    review = traitlets.Unicode("none").tag(sync=True)
    hidden = traitlets.Bool(False).tag(sync=True)
    packs = traitlets.List().tag(sync=True)
    data = traitlets.Dict().tag(sync=True)

    def __init__(self):
        super().__init__()
        self.refresh()

    @traitlets.observe("case", "agents", "split", "review", "hidden", "packs")
    def refresh(self, _change=None):
        orders, limit, budget = CASES[self.case]
        done, faults, cost = design(
            orders, self.agents, self.split, self.review, self.hidden, set(self.packs) & set(orders)
        )
        total = sum(cost.values())
        goals = [
            [f"All orders done in 60 days (now {math.floor(100 * done)}%)", done >= 1],
            [
                f"At most {100 * limit:.0f}% of each product has a fault",
                max(faults.values()) <= limit,
            ],
            [f"At most {budget} days of work (now {total:.0f})", total <= budget and done >= 1],
        ]
        met = sum(ok for _, ok in goals)
        say = (
            "<b>This factory fits its orders.</b> Try the next list: the same design won't do."
            if met == 3
            else f"<b>{met} of 3 goals reached.</b> Every choice helps one goal, and often costs another."
        )
        self.data = {
            "orders": orders,
            "faults": faults,
            "cost": cost,
            "limit": limit,
            "budget": budget,
            "goals": goals,
            "say": say,
        }


@app.function(hide_code=True)
def run_reader_code(source, name, calls, limit=20000):
    """Run the reader's function on each set of arguments; stops endless loops."""
    scope, steps = {}, 0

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
        answers = []
        for args in calls:
            steps = 0
            answers.append(scope[name](*args))
        return answers
    finally:
        sys.settrace(previous)


@app.function(hide_code=True)
def part(*names):
    """The source of some functions of tinyfactory.py."""
    lines = TINY.split("\n")
    found = {n.name: n for n in ast.parse(TINY).body if isinstance(n, ast.FunctionDef)}
    return "\n\n".join("\n".join(lines[found[n].lineno - 1 : found[n].end_lineno]) for n in names)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Software factories: one for everything, or one per product?

    In a **software factory**, people write down what they want, and AI agents write, check and ship the code. This lesson designs one, and finds out how much of it should be specialized.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. The parts<br/>of the line"] -->|"one part decides<br/>the quality"| B["2. The<br/>checker"]
        B -->|"but checking<br/>takes time"| C["3. The slowest<br/>station"]
        C -->|"fast, but right<br/>for whom?"| D["4. What a generic<br/>factory can't know"]
        D -->|"that knowledge<br/>has a price"| E["5. Pay every time,<br/>or once"]
    """)
    return


@app.cell(hide_code=True)
def _():
    chance = mo.ui.slider(
        5, 95, 5, value=50, label="chance that one try works (%)", show_value=True
    )
    return (chance,)


@app.cell(hide_code=True)
def _(chance):
    _p = chance.value / 100
    _cells = "".join(
        f'<div style="text-align:center;font-size:12px"><div style="height:80px;width:34px;display:flex;align-items:flex-end;background:#8a8f9822;border-radius:4px;overflow:hidden"><div style="width:100%;height:{100 * (1 - (1 - _p) ** k):.0f}%;background:#1f9d6b"></div></div>{k}</div>'
        for k in range(1, 9)
    )
    mo.accordion(
        {
            "Optional refresher: chances of repeated tries": mo.vstack(
                [
                    mo.md(
                        r"Independent chances multiply. If one try works with chance $p$, then $k$ tries all fail with chance $(1-p)^k$, so at least one works with chance $1-(1-p)^k$."
                    ),
                    chance,
                    mo.Html(f'<div style="display:flex;gap:8px">{_cells}</div>'),
                    mo.md("Green: chance that at least one of 1, 2, 3, … tries works."),
                ]
            ),
            "Optional refresher: coding agents": mo.vstack(
                [
                    mo.md(
                        "A **coding agent** is a language model in a loop: it reads files, edits them, runs commands and looks at the results. It is fast and never tired, but its drafts are sometimes wrong, and it may say “done” when they are."
                    ),
                    mo.mermaid("""
                    graph LR
                        T["task"] --> M["model decides"] --> A["edit or run"] --> R["see result"] --> M
                    """),
                    mo.md(
                        "[Build a coding agent](coding_agent_architecture.html) shows its inside. Here, one agent is just one worker."
                    ),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. The parts of the line

    Our studio gets 60 orders. It has agents, a checker and a loop, and that isn't enough. **Add the missing parts one by one**, and click dots to see what each part prevents.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Line())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The chances are invented, but the parts aren't. Four teams that published their designs arrived at much the same list:

    | Part | [StrongDM](https://factory.strongdm.ai/) | [Stripe](https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents-part-2) | [OpenAI](https://openai.com/index/harness-engineering/) | [Cursor](https://cursor.com/blog/scaling-agents) |
    | :--- | :--- | :--- | :--- | :--- |
    | **Spec** | specs and user stories | a chat thread, with its links | plans stored with the code | planner agents write tasks |
    | **Sandbox** | copies of outside services | a fresh machine in 10 s | a private app per change | – |
    | **Checker** | hidden scenarios, judged by a model | linters, 3 million tests | linters, tests, agent reviewers | a judge agent |
    | **Loop** | until the scenarios pass | at most 2 rounds on the test servers | until the reviewers agree | until the judge stops it |
    | **Person** | writes specs, reads no code | reviews every change | may review, needn't | – |

    A dash means that the article doesn't say.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. The checker sets the quality

    When a draft fails, the factory just tries again: agents are cheap. **Raise the tries from 1 to 10. What changes, and what doesn't?** Then drag the edges of the square.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Gate())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: more tries never improve what you ship.** A draft is good with chance $q$. Good drafts pass with chance $a$, broken ones with chance $b$, and tries are independent."
            ),
            proof(
                [
                    (r"r = 1 - qa - (1-q)b", "The chance that one try is rejected."),
                    (
                        r"P(\text{good, at try } k) = r^{k-1} \, q a",
                        "k − 1 rejections, then a good draft that passes.",
                    ),
                    (
                        r"P(\text{broken, at try } k) = r^{k-1} \, (1-q) b",
                        "The same, with a broken draft.",
                    ),
                    (
                        r"\text{share} = \frac{(1 + r + \dots + r^{T-1}) \, qa}{(1 + r + \dots + r^{T-1}) \, (qa + (1-q)b)}",
                        "Good ones among all that are shipped, added up over T tries.",
                    ),
                    (
                        r"\text{share} = \frac{qa}{qa + (1-q)b}",
                        "The bracket cancels, and T is gone.",
                    ),
                ],
                height=210,
            ),
            mo.md("""
    So money buys *more*, and only a better checker or better agents buy *better*. StrongDM saw the other danger too: agents wrote `return true` to pass narrow tests. **Switch to “The agent sees the checks”**, and more tries make things worse.

    That is why its scenarios are often kept outside the code, where the agents can't see them.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Your turn: close the loop

    `run_line` builds and checks until a draft passes. When the tries run out, it should return `None`, so that a person is asked. This version does something dangerous instead. **Repair it.**
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
            def run_line(build, passes, tries):
                # build() writes a new draft, passes(draft) checks it
                draft = None
                for _ in range(tries):
                    draft = build()
                    if passes(draft):
                        break
                return draft
        """).strip(),
        language="python",
        debounce=True,
    )
    mo.vstack([editor])
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    # Each case: which drafts pass, and the number of tries. Counts how often the reader's code calls build.
    _cases = [([0, 0, 1], 5), ([1], 3), ([0, 0, 0, 0], 3), ([0, 0, 0, 1], 3), ([], 0)]
    _built = []

    def _case(results):
        _made = []
        _built.append(_made)

        def build():
            _made.append(len(_made) + 1)
            return _made[-1]

        return build, lambda draft: draft <= len(results) and results[draft - 1] == 1

    try:
        _answers = run_reader_code(editor.value, "run_line", [(*_case(r), t) for r, t in _cases])
        _text, _kind = (
            "**All 5 cases are right.** Only checked drafts leave the factory, and a person hears about the rest.",
            "success",
        )
        for (_r, _t), _got, _made in zip(_cases, _answers, _built, strict=True):
            _want = _r.index(1) + 1 if 1 in _r[:_t] else None
            if _got != _want:
                _what = f"Draft {_want} passes" if _want else "No draft passes"
                _text = f"**Not yet.** {_what} within {_t} tries, so the answer is `{_want}`. Yours is `{_got}`{', a draft that failed the check' if _want is None and _got else ''}."
                _kind = "warn"
                break
            if len(_made) > (_want or _t):
                _text, _kind = (
                    "**Not yet.** The answers are right, but you build more drafts than needed.",
                    "warn",
                )
                break
    except Exception as _error:  # noqa: BLE001, the reader's code can fail in any way
        _text, _kind = f"`{type(_error).__name__}: {_error}`", "danger"
    mo.callout(mo.md(_text), kind=_kind)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md("""
    Return the draft only where it passed. After the loop, there is nothing to ship:

    ```python
    def run_line(build, passes, tries):
        for _ in range(tries):
            draft = build()
            if passes(draft):
                return draft
        return None
    ```
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. The slowest station sets the speed

    If quality comes from the checker, speed should come from more agents. **Find the best number.** Then let a planner split the work, and see who holds up the line next.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Floor())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: past about $1/c$ agents, more agents finish less.** Each agent finishes $v$ changes per hour. A change must be redone if it clashes with the work of any other agent, each with chance $c$."
            ),
            proof(
                [
                    (
                        r"P(\text{no clash}) = (1-c)^{n-1}",
                        "It must avoid each of the n − 1 others.",
                    ),
                    (r"W(n) = n \, v \, (1-c)^{n-1}", "Useful changes per hour from n agents."),
                    (
                        r"\frac{W(n+1)}{W(n)} = \frac{n+1}{n} (1-c)",
                        "What one more agent does to the output.",
                    ),
                    (
                        r"\frac{n+1}{n}(1-c) > 1 \iff (n+1)(1-c) > n",
                        "It helps only if this is above 1.",
                    ),
                    (r"\iff n + 1 < \frac{1}{c}", "Expand the left side, and subtract n."),
                ],
                height=200,
            ),
            mo.md("""
    With $c$ = 5%, the best crew is about 20 agents; a planner that lowers it to 1% allows 100. In a study of 107,000 changes by coding agents on GitHub, [28% had merge conflicts](https://arxiv.org/abs/2604.03551), and larger changes had more.

    Cursor saw this in practice: with shared locks, twenty agents were as fast as two or three. Planners and workers with separate roles fixed most of it.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Every design decision moves one of these limits, and pays for it somewhere else:

    | Decision | One way | The other way | Choose by |
    | :--- | :--- | :--- | :--- |
    | **Who steers?** | fixed steps: predictable, cheap | free agents: handle surprises | how alike the orders are |
    | **Who splits the work?** | one agent: no clashes, slow | planner and workers: fast, can disagree | can parts be tested alone? |
    | **Who approves?** | a person: careful, the slowest station | machines: fast, only as good as the checks | what a mistake costs |
    | **When to merge?** | block until all is green: safe, queues | merge now, repair later: fast, briefly broken | can you undo? |
    | **What do agents know?** | everything at once: crowds out the task | a short map with links: must look things up | size of the code |

    Real factories mix them. Stripe's runs fixed steps for tests and free agents in between; OpenAI merges with few blocks, because repairs are cheap there.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. What a generic factory can't know

    Now the studio is fast, and gets four customers: a web shop, a bank, a game and an infusion pump that doses medicine. **Click the verdicts to find one set of rules for all of them.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Judge())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: no cleverness helps.** Two products $A$ and $B$ want opposite things in the same situation $e$, and the checker sees only $e$."
            ),
            proof(
                [
                    (
                        r"\text{verdict} = f(e)",
                        "Any checker, however smart: the same input gives the same answer.",
                    ),
                    (
                        r"\text{right}_A(e) = \text{yes}, \quad \text{right}_B(e) = \text{no}",
                        "The two customers disagree.",
                    ),
                    (
                        r"f(e) = \text{yes} \;\Rightarrow\; \text{wrong for } B",
                        "First possibility.",
                    ),
                    (
                        r"f(e) = \text{no} \;\Rightarrow\; \text{wrong for } A",
                        "The only other one.",
                    ),
                    (
                        r"\text{verdict} = f(e, \text{product})",
                        "The way out: the checker must be told about the product.",
                    ),
                ]
            ),
            mo.md("""
    So a generic factory can build anything, *if every order brings its domain knowledge along*. **Specialization can't be avoided; you only choose where it lives:** in each spec, or in a **domain pack** (rules, tests, tools and examples) that the factory keeps.

    A smarter model helps when the knowledge is public, such as how to store passwords. It can't guess what only this customer knows.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Here is that argument as running code. The order is to round fractions of a cent, and the two customers disagree about exactly half a cent. **Find settings that ship only code that works for the bank.**
    """)
    return


@app.cell(hide_code=True)
def _():
    customer = mo.ui.radio(["shop", "bank"], value="bank", label="customer", inline=True)
    hidden_checks = mo.ui.switch(value=False, label="hidden checks")
    domain_pack = mo.ui.switch(value=False, label="domain pack")
    return customer, domain_pack, hidden_checks


@app.cell(hide_code=True)
def _(customer, domain_pack, hidden_checks):
    _runs = [
        factory.order(customer.value, hidden_checks.value, domain_pack.value, seed=s)
        for s in range(200)
    ]
    _names = [*factory.DRAFTS, None]
    _count = {n: sum(d == n for d, _ in _runs) for n in _names}
    _shipped = 200 - _count[None]
    _right = sum(c for n, c in _count.items() if n and factory.works(n, customer.value))

    def _row(name):
        _ok = name and factory.works(name, customer.value)
        _color = "#1f9d6b" if _ok else "#d98a1f" if name is None else "#d64545"
        return f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0"><span style="width:150px">{name or "asks a person"}</span><span style="background:{_color};height:18px;width:{_count[name] * 1.3:.0f}px;max-width:45%;border-radius:3px"></span>{_count[name]}</div>'

    mo.vstack(
        [
            mo.hstack([customer, hidden_checks, domain_pack], justify="start", gap=2, wrap=True),
            mo.Html(
                f'<div style="font:14px system-ui;margin-top:6px"><b>200 orders: {_shipped} shipped, {100 * _right / _shipped:.0f}% of them work for the {customer.value}.</b>{"".join(_row(n) for n in _names)}</div>'
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. Pay every time, or once

    Knowledge has a price either way. Without a pack, every order explains it again (blue line). A pack costs a lot once, and then each order is cheaper (violet line).

    **Drag the dots to change the number of orders, and find the cheapest set of packs.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Bills())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: a shared core with the right packs is never beaten.** The core costs $C$. For product $i$ there are $n_i$ orders, at $g_i$ each without a pack, or $s_i$ each after paying $P_i$ for one."
            ),
            proof(
                [
                    (
                        r"\text{cost}_i = \min(n_i g_i, \; P_i + n_i s_i)",
                        "Each product can choose for itself, because the core is shared.",
                    ),
                    (
                        r"\text{layers} = C + \sum_i \text{cost}_i",
                        "The core once, and the better choice for each product.",
                    ),
                    (
                        r"\text{one generic} = C + \sum_i n_i g_i \;\ge\; \text{layers}",
                        "A minimum is never larger than one of its members.",
                    ),
                    (
                        r"mC + \sum_i (P_i + n_i s_i) \;\ge\; \text{layers} + (m-1)C",
                        "Left: one factory for each of m products. They pay for m cores.",
                    ),
                    (
                        r"\text{build pack } i \iff n_i > \frac{P_i}{g_i - s_i}",
                        "Compare the two members of the minimum. This is the break-even point.",
                    ),
                ],
                height=200,
            ),
            mo.md("""
    The assumption that matters: **one core fits all**. A product that needs a different core, such as a chip instead of an app, needs its own factory.

    Such break-evens can come early. In a [2005 example](https://www.sei.cmu.edu/library/the-structured-intuitive-model-for-product-line-economics-simple/) for product families, building shared parts costs 3 person-years and saves 1.275 per product, so it pays from the third product.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    _parts = [
        ("generic better", 5, "#3b82c4"),
        ("no clear difference", 12, "#8a8f98"),
        ("specialist better", 3, "#8a5cc2"),
    ]
    _bars = "".join(
        f'<div style="flex:{n};background:{c};color:#fff;padding:8px 6px;min-width:0"><b>{n}</b></div>'
        for _, n, c in _parts
    )
    _key = "".join(
        f'<span><span style="display:inline-block;width:10px;height:10px;background:{c};margin-right:5px"></span>{t}</span>'
        for t, _, c in _parts
    )
    mo.vstack(
        [
            mo.md("""
    ### What experiments say

    A [December 2026 preprint](https://arxiv.org/abs/2612.33016) compared a general coding agent with the best published specialist on 20 benchmarks, using the same model for both:
    """),
            mo.Html(
                f'<div style="font:14px system-ui;max-width:600px"><div style="display:flex;gap:2px;border-radius:6px;overflow:hidden">{_bars}</div><div style="display:flex;flex-wrap:wrap;gap:4px 16px;margin-top:6px">{_key}</div></div>'
            ),
            mo.md("""
    The specialists won through special tools and explicit steps, and much of that still worked when it was handed to the general agent. **In other words: a generic core, plus packs.** The benchmarks were not about coding, so this is a hint for factories, not a proof.

    Knowledge that isn't public matters more. For AL, a language for business software, [gains on general benchmarks didn't reliably carry over](https://arxiv.org/abs/2608.20851). Stripe adapted its own agent because its libraries are “natively unfamiliar” to language models.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## So: generic or specialized?

    **Neither alone.** A generic factory can't satisfy every product by itself, because it can't know what “right” means for each one. A separate factory per product pays for the same core again and again.

    | Keep generic | Put into a pack | Build a separate factory |
    | :--- | :--- | :--- |
    | sandboxes, queue, loop, records | what counts as right: rules and hidden checks | when the core itself doesn't fit |
    | agents and their models | special tools, simulators, templates | when rules demand separation |
    | generic checks: crashes, passwords | how strictly a person must review | – |

    The word has moved, too. In [2004](https://learn.microsoft.com/en-us/previous-versions/aa480032(v=msdn.10)), a software factory was by definition set up for “a specific type of application”; today's agents make the core generic, and the specialized part smaller.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Putting it together: design a factory

    All five ideas in one place, with invented prices. **Reach the three goals for each list of orders.** No design is best for all three.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Studio())
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Hints": mo.md("""
    1. **100 shops:** many orders, so the pack pays. A crew that clashes can't deliver, and reading everything costs too much.
    2. **Three pumps:** few orders, but mistakes are serious. You need every kind of check, and only a few agents.
    3. **A mixed studio:** look at section 5 again. One of the four packs doesn't pay for itself.
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Read the code

    The rounding factory above runs `tinyfactory.py`, 61 lines of plain Python. A list of ready-made drafts stands in for the agent; put a real one into `build`, and run its code in a sandbox.
    """)
    return


@app.cell(hide_code=True)
def _():
    _code = lambda text: mo.md(f"```python\n{text}\n```")
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Use it": _code(
                        dedent("""
                            from tinyfactory import order, works

                            draft, log = order("bank", holdout=True, pack=True, seed=5)
                            for name, problem in log.items():
                                print(name, "->", problem or "passes")
                            print("shipped:", draft)

                            # Without the pack, this one passes every check, and is wrong for the bank.
                            draft, log = order("bank", holdout=True, pack=False, seed=0)
                            print(draft, works(draft, "bank"))
                        """).strip()
                    ),
                    "The line": _code(part("run_line", "build")),
                    "The checker": _code(part("check")),
                    "The knowledge": _code(
                        TINY[TINY.index("# The job") : TINY.index("# Stands in")].strip()
                    ),
                }
            ),
            mo.download(TINY.encode(), filename="tinyfactory.py", label="tinyfactory.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("""
    ## Check yourself

    Drag each problem to what solves it.
    """),
            mo.ui.anywidget(
                MatchingWidget(
                    question="What helps?",
                    left=[
                        "shipped code is often broken",
                        "twenty agents undo each other's work",
                        "finished changes wait for days",
                        "the bank rejects what the shop loves",
                        "the agent writes code that only pleases the tests",
                    ],
                    right=[
                        "a planner that splits the work",
                        "checks that the agent can't see",
                        "a stricter checker, not more tries",
                        "a domain pack",
                        "a person reads only the risky ones",
                    ],
                    correct_matches={0: 2, 1: 0, 2: 4, 3: 3, 4: 1},
                )
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** how an agent works inside, attacks on factories, who is liable for their mistakes, and what they do to teams.

    **Sources:** besides those linked above, Stripe's [first article](https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents) and Anthropic's [compiler built by 16 agents](https://www.anthropic.com/engineering/building-c-compiler). Most of what is known about factories comes from the companies that build them, so expect more successes than failures.
    """)
    return


if __name__ == "__main__":
    app.run()
