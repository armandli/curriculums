# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "anywidget",
#     "marimo",
#     "marimo-learn",
#     "numpy",
#     "traitlets",
#     "wigglystuff",
# ]
#
# [tool.curriculum]
# title = "Linear attention and test-time training"
# summary = "See attention as a small model trained on the text it reads, teach a tiny language model facts through its weights, and find out what that improves."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Linear attention and test-time training")

with app.setup:
    import sys
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: gold = every note is kept, blue = adding or an ordinary start,
    # purple = learning from mistakes, green = the truth, grey = no learning.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { pile: "#c79200", add: "#2f7fe0", fix: "#a44bb3", none: "#8a8f98", good: "#15a88a", bad: "#e0442e" };
    const make = (tag, attrs = {}, text) => {
      const node = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    const div = cls => { const d = document.createElement("div"); d.className = cls; return d; };
    const button = (text, act) => { const b = document.createElement("button"); b.textContent = text; b.addEventListener("click", act); return b; };
    // Range inputs, one per [trait, label, min, max, step, text of the value].
    const knobs = (model, list) => {
      const box = div("knobs");
      const shown = list.map(([key, label, min, max, step, say]) => {
        const row = document.createElement("label"), input = document.createElement("input"), out = document.createElement("b");
        Object.assign(input, { type: "range", min, max, step });
        input.addEventListener("input", () => { model.set(key, +input.value); model.save_changes(); });
        row.append(label, input, out); box.append(row);
        return () => { input.value = model.get(key); out.textContent = say(model.get(key)); };
      });
      return [box, () => shown.forEach(f => f())];
    };
    // Follow a drag: calls move(x, y) in the drawing's own units.
    const follow = (svg, target, move) => {
      let on = false;
      const at = e => { const b = svg.getBoundingClientRect(), v = svg.viewBox.baseVal;
        move((e.clientX - b.left) / b.width * v.width, (e.clientY - b.top) / b.height * v.height); };
      target.addEventListener("pointerdown", e => { on = true; target.setPointerCapture(e.pointerId); at(e); });
      target.addEventListener("pointermove", e => { if (on) at(e); });
      ["pointerup", "pointercancel"].forEach(n => target.addEventListener(n, () => { on = false; }));
    };
    const arrows = (target, step) => target.addEventListener("keydown", e => {
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowDown: [0, -1], ArrowUp: [0, 1] }[e.key];
      if (d) { e.preventDefault(); step(...d); }
    });
    const listen = (model, names, draw) => {
      names.forEach(n => model.on(`change:${n}`, draw)); draw();
      return () => names.forEach(n => model.off(`change:${n}`, draw));
    };
    const path = pts => pts.map(p => p.map(v => v.toFixed(1)).join(",")).join(" ");
    const arrow = (g, x1, y1, x2, y2, color, w = 2) => {
      g.append(make("line", { x1, y1, x2, y2, stroke: color, "stroke-width": w }));
      const a = Math.atan2(y2 - y1, x2 - x1), h = 3 + 2 * w; if (Math.hypot(x2 - x1, y2 - y1) < 2) return;
      g.append(make("polygon", { fill: color, points: path([[x2, y2], [x2 - h * Math.cos(a - .5), y2 - h * Math.sin(a - .5)], [x2 - h * Math.cos(a + .5), y2 - h * Math.sin(a + .5)]]) }));
    };
    const rng = seed => { let s = (seed * 2654435761) >>> 0; const u = () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
      return { u, n: () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(6.283185307 * u()) }; };
    // Run `tick` on a timer until it returns false. Returns a stop function.
    const loop = (tick, ms) => { let id = setInterval(() => { if (tick() === false) stop(); }, ms); const stop = () => { clearInterval(id); id = 0; }; return stop; };
    """

    BASE_CSS = """
    .pg { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); max-width: 760px; }
    .pg svg { width: 100%; max-width: 740px; display: block; touch-action: pan-y; }
    .pg svg text { font-size: 12px; fill: light-dark(#59606b, #a9b0ba); }
    .pg svg text.big { font-size: 14px; font-weight: 700; fill: light-dark(#1f2328, #e6e6e6); }
    .pg .ink { stroke: light-dark(#1f2328, #e6e6e6); fill: none; stroke-width: 2; }
    .pg .axis { stroke: #8a8f98; } .pg .grid { stroke: #8a8f98; stroke-opacity: .25; }
    .pg .halo { paint-order: stroke; stroke: light-dark(#fff, #181c1a); stroke-width: 4px; }
    .pg .handle { cursor: grab; touch-action: none; stroke: light-dark(#fff, #181c1a); stroke-width: 2; }
    .pg .handle:focus { outline: 2px solid #2f7fe0; outline-offset: 2px; }
    .pg .knobs { display: flex; flex-wrap: wrap; gap: 6px 22px; margin: 4px 0 8px; }
    .pg .knobs label { display: flex; align-items: center; gap: 7px; }
    .pg .knobs input { width: 120px; accent-color: #2f7fe0; }
    .pg .knobs b { min-width: 44px; font-variant-numeric: tabular-nums; }
    .pg button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .pg button[aria-pressed=true] { background: #2f7fe033; border-color: #2f7fe0; }
    .pg button:disabled { opacity: .35; cursor: default; }
    .pg .bar { display: flex; flex-wrap: wrap; gap: 7px; margin: 4px 0 8px; align-items: center; }
    .pg .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; }
    """

    # Two trained next-word models (975 weights each, stored as 16-bit numbers) and how they read.
    VILLAGE = r"""
    const WEIGHTS = {
      plain: { eta: 0.1, w: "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" },
      ttt: { eta: 0.2901, w: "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" },
    };
    // The tiny next-word model. Its last table W changes while it reads; everything else stays fixed.
    const ANIMALS = "cat dog hen pig cow fox owl bee ant bat elk yak".split(" "), NUMBERS = "one two three four five six seven eight".split(" ");
    const V = 23, D = 8, H = 16, FIRST_ANIMAL = 3, FIRST_NUMBER = 15;
    const unpack = m => { const raw = Uint8Array.from(atob(m.w), c => c.charCodeAt(0)), v = Float64Array.from(new Int16Array(raw.buffer), x => x / 2000); let at = 0;
      const take = n => v.slice(at, at += n); return { eta: m.eta, E: take(V * D), W1: take(H * 3 * D), b1: take(H), W: take(V * H), b: take(V) }; };
    const MODEL = Object.fromEntries(Object.entries(WEIGHTS).map(([k, m]) => [k, unpack(m)]));
    const keyOf = (m, words) => Float64Array.from({ length: H }, (_, i) => { let s = m.b1[i]; for (let w = 0; w < 3; w++) for (let j = 0; j < D; j++) s += m.W1[i * 3 * D + w * D + j] * m.E[words[w] * D + j]; return Math.tanh(s); });
    const guess = (m, W, h) => { const z = new Float64Array(V); let top = -1e9, sum = 0; for (let i = 0; i < V; i++) { let s = m.b[i]; for (let j = 0; j < H; j++) s += W[i * H + j] * h[j]; z[i] = s; top = Math.max(top, s); }
      for (let i = 0; i < V; i++) { z[i] = Math.exp(z[i] - top); sum += z[i]; } return z.map(v => v / sum); };
    const learn = (m, W, h, p, word) => { for (let i = 0; i < V; i++) { const miss = p[i] - (i === word ? 1 : 0); for (let j = 0; j < H; j++) W[i * H + j] -= m.eta * miss * h[j]; } };
    const animalKey = (m, a) => keyOf(m, [0, FIRST_ANIMAL + a, 1]);
    // Read a story of [animal, number] pairs. Returns the table afterwards and the chance given to each number just before it was read.
    const readStory = (m, story, learning) => { const W = m.W.slice(), before = [], cache = {}; let a = 2, b = 2, c = -1;
      for (const [animal, number] of story) for (const [i, word] of [0, FIRST_ANIMAL + animal, 1, FIRST_NUMBER + number, 2].entries()) {
        if (c >= 0) { const id = a * 529 + b * 23 + c, h = cache[id] ??= keyOf(m, [a, b, c]), p = guess(m, W, h); if (i === 3) before.push(p[word]); if (learning) learn(m, W, h, p, word); a = b; b = c; } c = word; }
      return { W, before }; };
    const invent = (r, n, animals, change) => { const plate = ANIMALS.map(() => Math.floor(r.u() * 8)), pick = ANIMALS.map((_, i) => i); for (let i = 11; i > 0; i--) { const j = Math.floor(r.u() * (i + 1)); [pick[i], pick[j]] = [pick[j], pick[i]]; }
      const seen = new Set(); return Array.from({ length: n }, () => { const a = pick[Math.floor(r.u() * animals)], swap = r.u() < change; if (swap) plate[a] = Math.floor(r.u() * 8); const known = seen.has(a) && !swap; seen.add(a); return [a, plate[a], known]; }); };
    """

    TTT = r'''
    """Attention layers as learners, and a model that keeps learning while it reads.

    python ttt.py trains a next-word model without attention twice: the usual way,
    and so that it learns well while reading. About a minute on a CPU.
    """

    import torch
    import torch.nn.functional as F
    from torch import nn


    class TTTLayer(nn.Module):
        """Reads (batch, words, width). Its memory W is trained on every word it reads.

        correct=False: step on the first table's mistakes only. This is linear attention.
        correct=True: step on the current mistake. This is the delta rule (DeltaNet).
        """

        def __init__(self, width, size, correct=True):
            super().__init__()
            self.query = nn.Linear(width, size, bias=False)
            self.key = nn.Linear(width, size, bias=False)
            self.value = nn.Linear(width, size, bias=False)
            self.out = nn.Linear(size, width, bias=False)
            self.correct = correct

        def forward(self, x):
            q, k, v = self.query(x), self.key(x), self.value(x)
            if self.correct:
                k = F.normalize(k, dim=-1)  # length 1, so a full step fixes the mistake
            W = x.new_zeros(x.shape[0], v.shape[-1], k.shape[-1])
            answers = []
            for t in range(x.shape[1]):
                guess = torch.einsum("bij,bj->bi", W, k[:, t]) if self.correct else 0
                W = W - torch.einsum("bi,bj->bij", guess - v[:, t], k[:, t])
                answers.append(torch.einsum("bij,bj->bi", W, q[:, t]))
            return self.out(torch.stack(answers, 1))


    WORDS = "the ate .".split() + "cat dog hen pig cow fox owl bee ant bat elk yak".split()
    WORDS += "one two three four five six seven eight".split()


    def stories(count, sentences, animals=6, change=0.1):
        """Invented stories: "the cat ate three ." Each story has its own numbers."""
        rows = torch.arange(count)
        plates = torch.randint(8, (count, 12))
        cast = torch.rand(count, 12).argsort(1)[:, :animals]
        seen = torch.zeros(count, 12, dtype=torch.bool)
        words, known = [], []
        for _ in range(sentences):
            who = cast[rows, torch.randint(animals, (count,))]
            new = torch.rand(count) < change
            plates[rows[new], who[new]] = torch.randint(8, (int(new.sum()),))
            known.append(seen[rows, who] & ~new)
            seen[rows, who] = True
            the, ate, stop = torch.zeros_like(who), torch.ones_like(who), torch.full_like(who, 2)
            words.append(torch.stack([the, 3 + who, ate, 15 + plates[rows, who], stop], 1))
        return torch.cat(words, 1), torch.stack(known, 1)


    class Reader(nn.Module):
        """Guesses the next word from the last three. No attention, no other memory."""

        def __init__(self, hidden=16, width=8):
            super().__init__()
            self.words = nn.Embedding(len(WORDS), width)
            self.body = nn.Linear(3 * width, hidden)
            self.last = nn.Linear(hidden, len(WORDS))
            self.raw_step = nn.Parameter(torch.tensor(-1.5))

        def keys(self, text):
            padded = F.pad(text, (2, 0), value=2)
            last_three = padded.unfold(1, 3, 1)[:, :-1]
            return torch.tanh(self.body(self.words(last_three).flatten(2)))

        def forward(self, text, learn, step=None):
            """The loss of every next word. With learn, W takes a step after each one."""
            h, target = self.keys(text), text[:, 1:]
            if not learn:
                return F.cross_entropy(self.last(h).transpose(1, 2), target, reduction="none")
            step = F.softplus(self.raw_step) if step is None else step
            W, truth = self.last.weight.expand(len(text), -1, -1), F.one_hot(target, len(WORDS))
            losses = []
            for t in range(target.shape[1]):
                scores = torch.einsum("bij,bj->bi", W, h[:, t]) + self.last.bias
                losses.append(F.cross_entropy(scores, target[:, t], reduction="none"))
                mistake = scores.softmax(-1) - truth[:, t]
                W = W - step * torch.einsum("bi,bj->bij", mistake, h[:, t])  # learn while reading
            return torch.stack(losses, 1)


    def train(learn, steps=600):
        """learn=False: ordinary training. learn=True: training for what happens at test time."""
        model = Reader()
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
        for _ in range(steps):
            text, _ = stories(32, 16, animals=int(torch.randint(2, 13, ())))
            loss = model(text, learn).mean()
            optimizer.zero_grad()
            loss.backward()  # with learn, this goes back through every step taken while reading
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        return model


    @torch.no_grad()
    def recall(model, learn, step=None):
        """Average chance given to the right number, once the story has told it."""
        text, known = stories(300, 40)
        number_loss = model(text, learn, step)[:, 2::5]
        return torch.exp(-number_loss)[known].mean().item()


    if __name__ == "__main__":
        torch.manual_seed(0)
        torch.set_num_threads(1)
        ordinary, learner = train(learn=False), train(learn=True)
        print(f"ordinary, not learning while reading   {recall(ordinary, False):.0%}")
        print(f"ordinary, learning while reading       {recall(ordinary, True, step=0.1):.0%}")
        print(f"trained to learn while reading         {recall(learner, True):.0%}")
    '''
    TTT = dedent(TTT).strip() + "\n"


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def run_reader_code(source, name, calls, limit=20000):
    """Run the reader's function on each set of arguments; stops endless loops."""
    scope, steps = {"np": np}, 0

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
    """The lines of ttt.py from one definition to another."""
    return TTT[TTT.index(start) : TTT.index(end)].strip()


@app.class_definition(hide_code=True)
class Pile(anywidget.AnyWidget):
    """The same question answered from a pile of notes and from one small table."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), bar2 = div("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say");
      const NOTES = [["cat", .9, .4, 3], ["dog", .7, -.7, 5], ["fox", -.3, .9, 2], ["owl", -.8, -.5, 1], ["cow", .2, -1, 7], ["cat", .9, .4, 4], ["bee", -1, .3, 1], ["elk", .5, .8, 6]], Q = [0, 1, 2, 4];
      const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const next = button("Read the next note", () => set("n", model.get("n") >= 8 ? 1 : model.get("n") + 1));
      const modes = [["linear", "Raw scores (linear attention)"], ["soft", "Softmax scores"]].map(([v, t]) => { const b = button(t, () => set("mode", v)); return [v, b]; });
      const asks = Q.map(i => [i, button("Ask about the " + NOTES[i][0], () => set("ask", i))]); bar.append(next, ...modes.map(m => m[1])); bar2.append(...asks.map(a => a[1]));
      box.append(bar, bar2, svg, say); el.append(box); const f = v => (v < 0 ? "−" : "") + Math.abs(v).toFixed(2);
      const draw = () => { const n = model.get("n"), soft = model.get("mode") === "soft", q = NOTES[model.get("ask")]; next.textContent = n >= 8 ? "Start again" : "Read the next note"; modes.forEach(([v, b]) => b.setAttribute("aria-pressed", (v === "soft") === soft)); asks.forEach(([i, b]) => b.setAttribute("aria-pressed", i === model.get("ask")));
        svg.replaceChildren(); const T = (x, y, t, a = {}) => svg.append(make("text", { x, y, ...a }, t));
        T(20, 20, "The pile: every note is kept", { class: "big" }); ["note", "key", "fish", soft ? "share" : "score", "share × fish"].forEach((t, i) => T([20, 80, 180, 235, 310][i], 46, i === 4 && !soft ? "score × fish" : t));
        const s = NOTES.slice(0, n).map(k => k[1] * q[1] + k[2] * q[2]), e = s.map(v => Math.exp(3 * v)), sum = e.reduce((a, b) => a + b, 0), w = soft ? e.map(v => v / sum) : s; let total = 0;
        NOTES.forEach((k, i) => { const y = 68 + i * 26, on = i < n; svg.append(make("rect", { x: 14, y: y - 17, width: 400, height: 24, rx: 4, fill: C.pile, "fill-opacity": on ? .16 : .03 })); if (!on) return; total += w[i] * k[3];
          T(20, y, k[0]); T(80, y, `${f(k[1])}, ${f(k[2])}`); T(190, y, k[3]); T(235, y, soft ? (100 * w[i]).toFixed(0) + "%" : f(w[i])); T(320, y, f(w[i] * k[3])); });
        T(20, 300, "Answer: " + total.toFixed(2), { class: "big" }); T(180, 300, `${3 * n} numbers kept, ${n} notes to visit`);
        const W = [0, 1].map(j => NOTES.slice(0, n).reduce((a, k) => a + k[3] * k[1 + j], 0)), last = NOTES[n - 1];
        T(450, 20, "The table: notes are added up", { class: "big" }); W.forEach((v, j) => { svg.append(make("rect", { x: 450 + j * 100, y: 40, width: 94, height: 50, rx: 6, fill: C.add, "fill-opacity": soft ? .08 : .25, stroke: C.add })); T(497 + j * 100, 71, f(v), { "text-anchor": "middle", class: "big" }); });
        T(450, 116, `Reading "${last[0]}" added ${last[3]} × (${f(last[1])}, ${f(last[2])}).`);
        T(450, 150, `Ask with the key of ${q[0]}:`); if (soft) { T(450, 176, "Softmax compares all scores with each other,"); T(450, 194, "so the notes can't be added up in advance."); T(450, 300, "No answer", { class: "big" }); }
        else { T(450, 176, `${f(W[0])} × ${f(q[1])}  +  ${f(W[1])} × ${f(q[2])}`); T(450, 300, "Answer: " + (W[0] * q[1] + W[1] * q[2]).toFixed(2), { class: "big" }); T(570, 300, "2 numbers kept, always"); }
        say.innerHTML = soft ? `<b>Softmax needs the pile.</b> It turns scores into shares of 100%, and one new note changes every share. In return the answer is sharp: matching notes dominate.` : `<b>Same answer, from 2 numbers instead of ${3 * n}.</b> The pile grows with every note, the table never does. The answer isn't a number of fish yet: raw scores only add up matches. Section 2 repairs that.`; };
      return listen(model, ["n", "mode", "ask"], draw);
    } };
    """
    )
    _css = BASE_CSS
    n = traitlets.Int(4).tag(sync=True)
    ask = traitlets.Int(0).tag(sync=True)
    mode = traitlets.Unicode("linear").tag(sync=True)


@app.class_definition(hide_code=True)
class Plane(anywidget.AnyWidget):
    """Every point is a possible table; every note is a line of tables that answer it correctly."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 320" }), say = div("say"), NAME = ["cat", "hen", "fox"], EATS = [3, 4, 5], DASH = ["none", "9 5", "2 4"];
      const modes = [["add", "Add (linear attention)"], ["fix", "Correct the mistake (delta rule)"]].map(([v, t]) => { const b = button(t, () => { model.set("rule", v); model.save_changes(); }); bar.append(b); return [v, b]; });
      const [kn, show] = knobs(model, [["notes", "Different notes", 1, 3, 1, v => v], ["rounds", "Times the story is read", 0, 8, 1, v => v], ["step", "Step size η", .1, 2.2, .1, v => v.toFixed(1)]]);
      box.append(bar, svg, kn, say); el.append(box); const O = [110, 165], R = 78, U = 28, P = [345, 235], still = make("g"), live = make("g"), hands = make("g"); svg.append(still, live, hands);
      const clip = make("clipPath", { id: "pl" + Math.random().toString(36).slice(2) }); clip.append(make("rect", { x: 262, y: 30, width: 262, height: 262 })); svg.append(clip);
      still.append(make("text", { x: O[0], y: 20, "text-anchor": "middle", class: "big" }, "Keys: drag the arrows"), make("circle", { cx: O[0], cy: O[1], r: R, fill: "none", stroke: "#8a8f98", "stroke-dasharray": "3 4" }), make("text", { x: 393, y: 20, "text-anchor": "middle", class: "big" }, "All possible tables (W₁, W₂)"), make("rect", { x: 262, y: 30, width: 262, height: 262, fill: "none", class: "grid" }), make("line", { x1: 262, x2: 524, y1: P[1], y2: P[1], class: "grid" }), make("line", { x1: P[0], x2: P[0], y1: 30, y2: 292, class: "grid" }), make("text", { x: 640, y: 20, "text-anchor": "middle", class: "big" }, "Fish: table's answer"));
      const turn = (i, a) => { const l = [...model.get("angles")]; l[i] = Math.round((a % 360 + 360) % 360); model.set("angles", l); model.save_changes(); };
      const dots = NAME.map((n, i) => { const c = make("circle", { r: 9, fill: C.pile, class: "handle", tabindex: 0, role: "slider", "aria-label": `Key of ${n}` }); hands.append(c); follow(svg, c, (x, y) => turn(i, Math.atan2(O[1] - y, x - O[0]) * 180 / Math.PI)); arrows(c, (dx, dy) => turn(i, model.get("angles")[i] + 3 * (dx || dy))); return c; });
      const draw = () => { show(); const rule = model.get("rule"), n = model.get("notes"), eta = model.get("step"), color = rule === "add" ? C.add : C.fix; modes.forEach(([v, b]) => b.setAttribute("aria-pressed", v === rule)); live.replaceChildren();
        const K = model.get("angles").map(a => [Math.cos(a * Math.PI / 180), Math.sin(a * Math.PI / 180)]); let W = [0, 0]; const way = [W];
        for (let r = 0; r < model.get("rounds"); r++) for (let i = 0; i < n; i++) { const g = rule === "add" ? 0 : W[0] * K[i][0] + W[1] * K[i][1], m = eta * (EATS[i] - g); W = [W[0] + m * K[i][0], W[1] + m * K[i][1]]; way.push(W); }
        const at = w => [P[0] + clamp(w[0], -60, 60) * U, P[1] - clamp(w[1], -60, 60) * U], inner = make("g", { "clip-path": `url(#${clip.id})` }); live.append(inner);
        NAME.forEach((name, i) => { const off = i >= n; dots[i].setAttribute("visibility", off ? "hidden" : "visible"); if (off) return; const k = K[i], x = O[0] + R * k[0], y = O[1] - R * k[1]; arrow(live, ...O, x, y, C.pile, 2.5); dots[i].setAttribute("cx", x); dots[i].setAttribute("cy", y);
          live.append(make("text", { x: O[0] + (R + 32) * k[0], y: O[1] - (R + 20) * k[1] + 4, "text-anchor": "middle" }, `${name}: ${EATS[i]}`));
          const c = [EATS[i] * k[0], EATS[i] * k[1]]; inner.append(make("polyline", { points: path([at([c[0] - 30 * k[1], c[1] + 30 * k[0]]), at([c[0] + 30 * k[1], c[1] - 30 * k[0]])]), stroke: C.good, "stroke-width": 2, "stroke-dasharray": DASH[i], fill: "none" }));
          const got = W[0] * k[0] + W[1] * k[1], yy = 62 + i * 78, bw = v => clamp(v, 0, 10) * 14; live.append(make("text", { x: 556, y: yy }, name), make("line", { x1: 590, x2: 610, y1: yy - 4, y2: yy - 4, stroke: C.good, "stroke-width": 2, "stroke-dasharray": DASH[i] }), make("rect", { x: 556, y: yy + 8, width: Math.max(1, bw(got)), height: 13, rx: 3, fill: color }), make("line", { x1: 556 + bw(EATS[i]), x2: 556 + bw(EATS[i]), y1: yy + 4, y2: yy + 25, stroke: C.good, "stroke-width": 3 }), make("text", { x: 556, y: yy + 40 }, `says ${Math.abs(got) > 99 ? "far off" : got.toFixed(1)}, truth ${EATS[i]}`)); });
        inner.append(make("polyline", { points: path(way.map(at)), fill: "none", stroke: color, "stroke-width": 2.5 })); way.forEach((w, i) => inner.append(make("circle", { cx: at(w)[0], cy: at(w)[1], r: i === way.length - 1 ? 7 : 3, fill: color })));
        const miss = Math.max(...K.slice(0, n).map((k, i) => Math.abs(W[0] * k[0] + W[1] * k[1] - EATS[i])));
        say.innerHTML = way.length === 1 ? "<b>Nothing read yet:</b> the table is all zeros, and every answer is 0." : miss < .15 ? "<b>The table sits on every green line,</b> so it answers every note correctly." : rule === "add" ? "<b>Adding never looks at the result.</b> It only works for keys at right angles, read once with step 1. Otherwise notes leak into each other, and reading again makes it worse."
          : eta >= 2 ? "<b>The step is too long.</b> Each correction overshoots the line by at least as much as it was off." : n === 3 ? "<b>Three notes, two numbers:</b> the lines don't meet in one point, so no table fits all three. The newest note wins." : `<b>Each step moves the table ${eta === 1 ? "exactly onto the note's green line" : "towards the note's green line"}.</b> That can push it off the other line. Read the story more often, or turn the keys to a right angle.`; };
      return listen(model, ["angles", "notes", "rounds", "step", "rule"], draw);
    } };
    """
    )
    _css = BASE_CSS
    angles = traitlets.List([15, 65, 130]).tag(sync=True)
    notes = traitlets.Int(2).tag(sync=True)
    rounds = traitlets.Int(1).tag(sync=True)
    step = traitlets.Float(1.0).tag(sync=True)
    rule = traitlets.Unicode("add").tag(sync=True)


@app.class_definition(hide_code=True)
class Learners(anywidget.AnyWidget):
    """The same notes given to four attention layers, each drawn as the curve it learns."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 320" }), say = div("say"), SIZE = [1, 2, 3.4, 5, 6.4, 7.8, 9.2];
      const KIND = [["soft", "Softmax attention", C.pile], ["add", "Linear attention", C.add], ["fix", "Delta rule: a line", C.fix], ["net", "TTT: a small network", C.fix]];
      const tabs = KIND.map(([v, t]) => { const b = button(t, () => { model.set("kind", v); model.save_changes(); }); bar.append(b); return [v, b]; });
      const [kn, show] = knobs(model, [["focus", "Sharpness (softmax)", 0, 6, .5, v => v.toFixed(1)], ["passes", "Times the notes are read (delta, TTT)", 1, 300, 1, v => v]]); box.append(bar, svg, kn, say); el.append(box);
      const X = s => 50 + s * 46, Y = f => 275 - f * 25, still = make("g"), live = make("g"), hands = make("g"); svg.append(still, live, hands);
      [0, 2, 4, 6, 8, 10].forEach(v => still.append(make("line", { x1: 50, x2: 510, y1: Y(v), y2: Y(v), class: "grid" }), make("text", { x: 40, y: Y(v) + 4, "text-anchor": "end" }, v))); still.append(make("text", { x: 280, y: 312, "text-anchor": "middle" }, "size of the animal (the key)"), make("text", { x: 50, y: 14 }, "fish eaten (the value)"));
      const lift = (i, y) => { const d = [...model.get("fish")]; d[i] = Math.round(10 * clamp((275 - y) / 25, 0, 10)) / 10; model.set("fish", d); model.save_changes(); };
      const dots = SIZE.map((s, i) => { const c = make("circle", { r: 8, cx: X(s), fill: C.good, class: "handle", tabindex: 0, role: "slider", "aria-label": `Fish of animal ${i + 1}` }); hands.append(c); follow(svg, c, (x, y) => lift(i, y)); arrows(c, (dx, dy) => lift(i, Y(model.get("fish")[i]) - 5 * (dx || dy))); return c; });
      const move = x => { model.set("ask", Math.round(10 * clamp((x - 50) / 46, 0, 10)) / 10); model.save_changes(); }, grip = make("circle", { r: 9, cy: 275, fill: C.pile, class: "handle", tabindex: 0, role: "slider", "aria-label": "Size to ask about" }); hands.append(grip); follow(svg, grip, move); arrows(grip, dx => move(X(model.get("ask") + dx * .1)));
      const u = s => (s - 5) / 5;
      const LEARN = { soft: F => { const f = model.get("focus"); return s => { let a = 0, b = 0; SIZE.forEach((k, i) => { const w = Math.exp(-f * (u(s) - u(k)) ** 2 * 4); a += w * F[i]; b += w; }); return a / b; }; },
        add: F => { const W = [0, 0], Z = [0, 0]; SIZE.forEach((k, i) => { [1, u(k)].forEach((x, j) => { W[j] += F[i] * x; Z[j] += x; }); }); return s => (W[0] + W[1] * u(s)) / (Z[0] + Z[1] * u(s)); },
        fix: F => { let W = [0, 0]; for (let p = 0; p < model.get("passes"); p++) SIZE.forEach((k, i) => { const m = .2 * (W[0] + W[1] * u(k) - F[i]); W = [W[0] - m, W[1] - m * u(k)]; }); return s => W[0] + W[1] * u(s); },
        net: F => { const r = rng(4), N = 12, a = Array.from({ length: N }, () => 3 * r.n()), b = a.map(() => 2 * r.n()), c = a.map(() => 0); let d = 0; for (let p = 0; p < model.get("passes"); p++) SIZE.forEach((k, i) => { const x = u(k), h = a.map((v, j) => Math.tanh(v * x + b[j])), e = .03 * (h.reduce((t, v, j) => t + v * c[j], d) - F[i]); h.forEach((v, j) => { const back = e * c[j] * (1 - v * v) * .2; c[j] -= e * v; a[j] -= back * x; b[j] -= back; }); d -= e; }); return s => a.reduce((t, v, j) => t + Math.tanh(v * u(s) + b[j]) * c[j], d); } };
      const draw = () => { show(); const kind = model.get("kind"), F = model.get("fish"), g = LEARN[kind](F), color = KIND.find(k => k[0] === kind)[2], q = model.get("ask"); tabs.forEach(([v, b]) => b.setAttribute("aria-pressed", v === kind)); live.replaceChildren();
        live.append(make("polyline", { points: path(Array.from({ length: 101 }, (_, i) => [X(i / 10), clamp(Y(g(i / 10)), 20, 292)])), fill: "none", stroke: color, "stroke-width": 3 }), make("line", { x1: X(q), x2: X(q), y1: 275, y2: clamp(Y(g(q)), 20, 292), stroke: C.pile, "stroke-dasharray": "3 4" }), make("circle", { cx: X(q), cy: clamp(Y(g(q)), 20, 292), r: 5, fill: color })); grip.setAttribute("cx", X(q)); dots.forEach((c, i) => c.setAttribute("cy", Y(F[i])));
        const err = SIZE.reduce((t, s, i) => t + Math.abs(g(s) - F[i]), 0) / 7, keep = { soft: "14: all 7 notes", add: "4: two running sums", fix: "2: one line", net: "37: a small network" }[kind], grows = kind === "soft";
        [["Asked for size " + q.toFixed(1), g(q).toFixed(1) + " fish"], ["Average miss on the notes", err.toFixed(1) + " fish"], ["Numbers kept", keep], ["Grows with more notes?", grows ? "yes" : "no"]].forEach(([a, b], i) => live.append(make("text", { x: 540, y: 60 + i * 56 }, a), make("text", { x: 540, y: 82 + i * 56, class: "big" }, b)));
        say.innerHTML = { soft: model.get("focus") < 1 ? "<b>Hardly any sharpness:</b> all notes count nearly alike, so every question gets about the same average." : "<b>A smoother.</b> Its answer is a mix of the notes, mostly nearby ones. It learns nothing in advance: it keeps the notes and does the work when asked.", add: "<b>A very blurry smoother.</b> With a key this simple, every note gets a similar say, so the curve is nearly flat. Real layers use wider keys, which helps.", fix: "<b>A line, trained on the notes.</b> It corrects its mistakes but can't bend. With one pass, it isn't even finished.", net: "<b>A network, trained on the notes while they are read.</b> It can bend, and still keeps a fixed number of numbers. The price: more training work per note." }[kind]; };
      return listen(model, ["fish", "ask", "kind", "focus", "passes"], draw);
    } };
    """
    )
    _css = BASE_CSS
    fish = traitlets.List([1.0, 1.4, 3.2, 6.8, 8.0, 7.2, 4.6]).tag(sync=True)
    ask = traitlets.Float(4.2).tag(sync=True)
    kind = traitlets.Unicode("soft").tag(sync=True)
    focus = traitlets.Float(4.0).tag(sync=True)
    passes = traitlets.Int(150).tag(sync=True)


@app.class_definition(hide_code=True)
class Village(anywidget.AnyWidget):
    """A trained next-word model reads the reader's story and learns, or doesn't."""

    _esm = (
        BASE
        + VILLAGE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), bar2 = div("bar"), svg = make("svg", { viewBox: "0 0 740 345" }), say = div("say");
      const MODES = [["frozen", "Frozen", "plain", false, C.none], ["plain", "Learns while reading, ordinary start", "plain", true, C.add], ["ttt", "Learns while reading, trained for it", "ttt", true, C.fix]];
      const tabs = MODES.map(([v, t]) => { const b = button(t, () => { model.set("mode", v); model.save_changes(); }); bar.append(b); return [v, b]; }), put = s => { model.set("story", s); model.save_changes(); };
      let seed = 11; bar2.append(button("Read 10 more sentences", () => { const old = model.get("story"), last = new Map(old.map(([a, n]) => [a, n])), more = invent(rng(seed++), 10, 6, 0).map(([a, n]) => { if (!last.has(a)) last.set(a, n); return [a, last.get(a)]; }); put([...old, ...more].slice(-60)); }), button("Forget everything", () => put([])));
      box.append(bar, bar2, svg, say); el.append(box); const X = 62, Y = 44, w = 38, h = 23;
      const draw = () => { const mode = MODES.find(m => m[0] === model.get("mode")), m = MODEL[mode[2]], story = model.get("story"), focus = el.getRootNode().activeElement?.dataset?.cell; tabs.forEach(([v, b]) => b.setAttribute("aria-pressed", v === mode[0])); svg.replaceChildren();
        const { W, before } = readStory(m, story, mode[3]), truth = new Map(story.map(([a, n]) => [a, n])), T = (x, y, t, a = {}) => svg.append(make("text", { x, y, ...a }, t));
        T(X, 14, "Expected number (click to add)", { class: "big" }); NUMBERS.forEach((n, j) => T(X + w * j + w / 2, 36, n, { "text-anchor": "middle" })); let right = 0;
        ANIMALS.forEach((name, a) => { T(X - 8, Y + h * a + 16, name, { "text-anchor": "end" }); const p = guess(m, W, animalKey(m, a)); if (truth.has(a)) right += p[FIRST_NUMBER + truth.get(a)];
          NUMBERS.forEach((n, j) => { const c = p[FIRST_NUMBER + j], told = truth.get(a) === j, id = `${a}-${j}`, r = make("rect", { x: X + w * j + 1, y: Y + h * a + 1, width: w - 3, height: h - 3, rx: 3, fill: mode[4], "fill-opacity": .04 + .96 * c, stroke: told ? C.good : "#8a8f98", "stroke-opacity": told ? 1 : .25, "stroke-width": told ? 3 : 1, tabindex: 0, role: "button", "aria-label": `the ${name} ate ${n}`, style: "cursor:pointer", "data-cell": id });
            r.append(make("title", {}, `the ${name} ate ${n}: ${(100 * c).toFixed(0)}%`)); const act = () => put([...model.get("story"), [a, j]].slice(-60)); r.addEventListener("click", act); r.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); } }); svg.append(r); if (id === focus) r.focus({ preventScroll: true }); }); });
        T(X, 338, "green frame: what the story said last"); T(410, 14, "The story so far", { class: "big" }); T(600, 36, "chance it gave", { "text-anchor": "start" });
        const from = Math.max(0, story.length - 12); story.slice(from).forEach(([a, n], i) => { const p = before[from + i], y = Y + 16 + i * h; T(410, y, `the ${ANIMALS[a]} ate ${NUMBERS[n]}.`); svg.append(make("rect", { x: 600, y: y - 11, width: 90 * p, height: 13, rx: 3, fill: mode[4] })); T(604 + 90 * p, y, (100 * p).toFixed(0) + "%"); });
        if (!story.length) T(410, Y + 16, "(nothing read yet)"); const avg = truth.size ? 100 * right / truth.size : 0;
        say.innerHTML = !truth.size ? "<b>An empty head.</b> All eight numbers look equally likely, because every story has its own numbers. Click a square." : `<b>For the ${truth.size} animals in the story, the right number now gets ${avg.toFixed(0)}% on average</b> (guessing gives 13%). ` + { frozen: "The weights never change, and the model sees only three words at a time. The story leaves no trace.", plain: "It learns from every sentence, but look at the rows: a fact about one animal spreads to all of them.", ttt: "One reading is enough, and a fact stays in its own row. Now give the same animal another number." }[mode[0]]; };
      return listen(model, ["story", "mode"], draw);
    } };
    """
    )
    _css = BASE_CSS
    story = traitlets.List([[0, 2], [4, 6], [6, 0], [0, 2], [2, 4]]).tag(sync=True)
    mode = traitlets.Unicode("frozen").tag(sync=True)


@app.class_definition(hide_code=True)
class Keys(anywidget.AnyWidget):
    """How alike the two models' keys are for each pair of animals."""

    _esm = (
        BASE
        + VILLAGE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 270" }), say = div("say"); box.append(svg, say); el.append(box);
      const rest = "<b>Dark means the two animals look alike to the memory.</b> Point at a square to compare a pair."; say.innerHTML = rest;
      [["plain", "Ordinary training", C.add, 60], ["ttt", "Trained to learn while reading", C.fix, 430]].forEach(([k, title, color, x0]) => { const K = ANIMALS.map((_, a) => animalKey(MODEL[k], a)), dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0); let sum = 0;
        svg.append(make("text", { x: x0, y: 14, class: "big" }, title)); ANIMALS.forEach((n, i) => svg.append(make("text", { x: x0 - 6, y: 40 + i * 18, "text-anchor": "end" }, n)));
        K.forEach((a, i) => K.forEach((b, j) => { const c = dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b)); if (i !== j) sum += Math.abs(c); const r = make("rect", { x: x0 + j * 18, y: 27 + i * 18, width: 17, height: 17, rx: 2, fill: color, "fill-opacity": .04 + .96 * Math.abs(c) }); r.addEventListener("pointerenter", () => { say.innerHTML = `<b>${ANIMALS[i]} and ${ANIMALS[j]}: ${(100 * Math.abs(c)).toFixed(0)}% overlap.</b> ` + (i === j ? "An animal always matches itself." : Math.abs(c) > .5 ? "A fact about one is written over the other." : "Facts about one hardly touch the other."); }); r.addEventListener("pointerleave", () => { say.innerHTML = rest; }); svg.append(r); }));
        svg.append(make("text", { x: x0, y: 262 }, `average overlap of two animals: ${(100 * sum / 132).toFixed(sum / 132 > .99 ? 1 : 0)}%`)); });
    } };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Full(anywidget.AnyWidget):
    """Fill a fixed table with more notes than it can hold."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 290" }), say = div("say"), [kn, show] = knobs(model, [["n", "Notes read", 8, 160, 8, v => v], ["d", "Key width", 8, 64, 8, v => v]]); box.append(kn, svg, say); el.append(box);
      const X = b => 60 + b * 58, Y = v => 235 - v * 190;
      const run = (n, d, fix) => { const r = rng(n * 100 + d), hit = new Float64Array(8), RUNS = 24; for (let t = 0; t < RUNS; t++) { const K = Array.from({ length: n }, () => { const k = Float64Array.from({ length: d }, () => r.n()), l = Math.sqrt(k.reduce((s, v) => s + v * v, 0)); return k.map(v => v / l); }), val = K.map(() => Math.floor(r.u() * 8)), W = new Float64Array(8 * d);
          const ask = k => { const o = new Float64Array(8); for (let i = 0; i < 8; i++) for (let j = 0; j < d; j++) o[i] += W[i * d + j] * k[j]; return o; };
          K.forEach((k, s) => { const o = fix ? ask(k) : null; for (let i = 0; i < 8; i++) { const m = (i === val[s] ? 1 : 0) - (fix ? o[i] : 0); for (let j = 0; j < d; j++) W[i * d + j] += m * k[j]; } });
          K.forEach((k, s) => { const o = ask(k); let b = 0; for (let i = 1; i < 8; i++) if (o[i] > o[b]) b = i; if (b === val[s]) hit[Math.floor(s * 8 / n)] += 8 / n / RUNS; }); } return hit; };
      const draw = () => { show(); const n = model.get("n"), d = model.get("d"), A = run(n, d, false), B = run(n, d, true); svg.replaceChildren(); const T = (x, y, t, a = {}) => svg.append(make("text", { x, y, ...a }, t));
        T(60, 14, "Notes recalled correctly", { class: "big" }); [0, .5, 1].forEach(v => { svg.append(make("line", { x1: 60, x2: 466, y1: Y(v), y2: Y(v), class: "grid" })); T(52, Y(v) + 4, 100 * v + "%", { "text-anchor": "end" }); }); svg.append(make("line", { x1: 60, x2: 466, y1: Y(.125), y2: Y(.125), stroke: "#8a8f98", "stroke-dasharray": "3 4" })); T(470, Y(.125) + 4, "guessing"); T(60, 256, "oldest notes"); T(466, 256, "newest notes", { "text-anchor": "end" });
        [[Array(8).fill(1), C.pile], [A, C.add], [B, C.fix]].forEach(([v, c]) => { svg.append(make("polyline", { points: path([...v].map((p, i) => [X(i), Y(p)])), fill: "none", stroke: c, "stroke-width": 2.5 })); [...v].forEach((p, i) => svg.append(make("circle", { cx: X(i), cy: Y(p), r: 4, fill: c }))); });
        const pile = n * (d + 1), table = 8 * d, big = Math.max(160 * 65, 1), avg = v => (100 * [...v].reduce((a, b) => a + b) / 8).toFixed(0) + "%"; T(550, 14, "Numbers kept", { class: "big" });
        [["Keep every note", pile, C.pile, "100%"], ["Add", table, C.add, avg(A)], ["Correct mistakes", table, C.fix, avg(B)]].forEach(([t, v, c, r], i) => { const y = 44 + i * 62; T(550, y, `${t}: ${r}`); svg.append(make("rect", { x: 550, y: y + 7, width: Math.max(2, 120 * v / big), height: 13, rx: 3, fill: c })); T(556 + Math.max(2, 120 * v / big), y + 18, v.toLocaleString("en")); });
        const a = [...B], old = a[0], fresh = a[7]; say.innerHTML = n <= d / 2 ? "<b>Plenty of room.</b> Keys drawn at random are nearly at right angles in a wide table, so notes hardly disturb each other." : old < .5 ? `<b>The table is full.</b> Correcting keeps the newest notes (${(100 * fresh).toFixed(0)}%) and overwrites the oldest (${(100 * old).toFixed(0)}%). Adding blurs all notes alike${avg(A) !== avg(B) && parseInt(avg(A)) > parseInt(avg(B)) ? `, and here it even recalls more on average: ${avg(A)} against ${avg(B)}. Correcting pays off when facts change or keys overlap` : ""}. Only the pile keeps everything.` : "<b>It starts to leak.</b> Older notes fade first when mistakes are corrected. Add notes, or give the table wider keys."; };
      return listen(model, ["n", "d"], draw);
    } };
    """
    )
    _css = BASE_CSS
    n = traitlets.Int(96).tag(sync=True)
    d = traitlets.Int(32).tag(sync=True)


@app.class_definition(hide_code=True)
class Whole(anywidget.AnyWidget):
    """Sixty invented stories read by three models: how recall grows with reading."""

    _esm = (
        BASE
        + VILLAGE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 290" }), say = div("say"), [kn, show] = knobs(model, [["animals", "Animals in the story", 2, 12, 1, v => v], ["change", "Facts that change", 0, .5, .05, v => (100 * v).toFixed(0) + "% of sentences"]]); box.append(kn, svg, say); el.append(box);
      const N = 40, B = 8, X = i => 60 + (i + .5) * 52, Y = v => 240 - v * 200;
      const draw = () => { show(); const r = rng(3), S = Array.from({ length: 60 }, () => invent(r, N, model.get("animals"), model.get("change"))); svg.replaceChildren(); const T = (x, y, t, a = {}) => svg.append(make("text", { x, y, ...a }, t));
        T(60, 16, "Chance given to the right number", { class: "big" }); [0, .5, 1].forEach(v => { svg.append(make("line", { x1: 60, x2: 476, y1: Y(v), y2: Y(v), class: "grid" })); T(52, Y(v) + 4, 100 * v + "%", { "text-anchor": "end" }); }); T(268, 280, "sentences read", { "text-anchor": "middle" }); [5, 10, 15, 20, 25, 30, 35, 40].forEach((v, i) => T(X(i), 260, v, { "text-anchor": "middle" }));
        const end = {}; [["keep", "Keeps every sentence", C.pile, "none"], ["ttt", "Learns, trained for it", C.fix, "none"], ["plain", "Learns, ordinary start", C.add, "none"], ["frozen", "Frozen", C.none, "4 4"]].forEach(([k, name, color, dash], row) => { const sum = Array(B).fill(0), cnt = Array(B).fill(0);
          S.forEach(s => { const p = k === "keep" ? s.map(() => 1) : readStory(MODEL[k === "ttt" ? "ttt" : "plain"], s, k !== "frozen").before; s.forEach(([, , known], i) => { if (known) { const b = Math.floor(i * B / N); sum[b] += p[i]; cnt[b]++; } }); });
          const pts = sum.map((v, i) => cnt[i] ? [X(i), Y(v / cnt[i])] : null).filter(Boolean); end[k] = sum.reduce((a, b) => a + b) / Math.max(1, cnt.reduce((a, b) => a + b)); svg.append(make("polyline", { points: path(pts), fill: "none", stroke: color, "stroke-width": 2.5, "stroke-dasharray": dash })); pts.forEach(([x, y]) => svg.append(make("circle", { cx: x, cy: y, r: 4, fill: color })));
          svg.append(make("line", { x1: 500, x2: 530, y1: 50 + row * 44, y2: 50 + row * 44, stroke: color, "stroke-width": 2.5, "stroke-dasharray": dash })); T(538, 54 + row * 44, name); T(538, 72 + row * 44, (100 * end[k]).toFixed(0) + "% on average", { class: "big" }); });
        say.innerHTML = `<b>Learning while reading: ${(100 * end.ttt).toFixed(0)}%. The same rule without the right training: ${(100 * end.plain).toFixed(0)}%.</b> ` + (model.get("animals") > 8 ? "Many animals must share one small table, so facts start to rub against each other." : model.get("change") > .25 ? "Even when facts keep changing, one sentence is enough to replace the old one." : "Add animals to fill the table, or let facts change.") + " Only sentences whose answer the story had already given are counted."; };
      return listen(model, ["animals", "change"], draw);
    } };
    """
    )
    _css = BASE_CSS
    animals = traitlets.Int(6).tag(sync=True)
    change = traitlets.Float(0.1).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Linear attention and test-time training

    Attention is a memory of the text so far. **Linear attention** shrinks that memory to a fixed table, and **test-time training** (TTT) explains what the table really is: a tiny model that is being trained while the text is read.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. A pile becomes<br/>one table"] -->|"what does filling<br/>the table achieve?"| B["2. The table is<br/>being trained"]
        B -->|"swap<br/>the learner"| C["3. Every attention<br/>is a learner"]
        C -->|"train the model<br/>itself, not one layer"| D["4. A model that learns<br/>while it reads"]
        D -->|"fill it until<br/>it forgets"| E["5. What improves,<br/>what doesn't"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: arrows and the dot product": mo.md(r"""
            An arrow is a list of numbers. The **dot product** multiplies matching entries and adds: $(1, 2) \cdot (3, 4) = 1 \cdot 3 + 2 \cdot 4 = 11$.

            For arrows of length 1 it measures agreement: 1 for the same direction, 0 at a right angle, −1 for opposite directions.
            """),
            "Optional refresher: tables times arrows": mo.md(r"""
            A table (**matrix**) times an arrow takes one dot product per row. Multiplying a column by a row makes a table:

            $$\begin{pmatrix} 2 \\ 5 \end{pmatrix} \begin{pmatrix} 1 & 3 \end{pmatrix} = \begin{pmatrix} 2 & 6 \\ 5 & 15 \end{pmatrix}$$

            $k^\top$ is the arrow $k$ written as a row. Brackets may be moved: $(v\,k^\top)\,q = v\,(k^\top q) = v\,(k \cdot q)$.
            """),
            "Optional refresher: attention and softmax": mo.md(r"""
            In a language model, each word leaves a note with a label (**key** $k$) and a content (**value** $v$), and asks a question (**query** $q$). Three trained tables make them from the word: $\theta_K$, $\theta_V$ and $\theta_Q$.

            Each earlier note gets a score $q \cdot k$. **Softmax** raises $e$ to each score and divides by the total, which gives shares that add up to 100%. The answer is that mix of values.
            """),
            "Optional refresher: loss and gradient descent": mo.md(r"""
            A model has adjustable numbers $W$. The **loss** measures its mistakes, and the **gradient** $\nabla$ says how fast the loss grows when each number grows.

            Training repeats one move: $W \leftarrow W - \eta \nabla(\text{loss})$. The **step size** $\eta$ sets how far to go.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. From a growing pile to one table

    A story tells how many fish each animal eats. Read notes, ask a question, then switch to softmax.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Pile())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The shortcut is only a matter of brackets. Here $v_s$ and $k_s$ are the value and key of note $s$.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\text{answer} = \sum_s v_s \,(k_s \cdot q)",
                "The pile: visit every note, multiply its value by its score.",
            ),
            (r"= \sum_s v_s \,(k_s^\top q)", "The dot product, written as a row times a column."),
            (
                r"= \Big(\sum_s v_s\, k_s^\top\Big)\, q",
                "Move the brackets: q is the same in every term, so take it out.",
            ),
            (
                r"= W q, \qquad W \leftarrow W + v_t\, k_t^\top",
                "The sum is a table of fixed size. Each new note is simply added to it.",
            ),
            (
                r"\text{softmax: } \sum_s v_s\, \frac{e^{k_s \cdot q}}{\sum_r e^{k_r \cdot q}}",
                "With softmax, q is locked inside the exponent, so this move is impossible.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [Katharopoulos et al.](https://arxiv.org/abs/2006.16236) (2020) used this to turn a transformer into a network that reads word by word with constant memory. They also pass keys and queries through a simple function that makes them positive, and divide by the sum of the scores.

    | | Softmax attention | Linear attention |
    | :--- | :--- | :--- |
    | Memory after $n$ words | $n$ notes | one table |
    | Work for the next word | visit $n$ notes | the same, always |
    | Work for a whole text | grows like $n^2$ | grows like $n$ |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. The table is being trained

    Section 1's table adds up matches, but is it any *good* at recalling the fish? Now look at it as a small model that should answer $W k = v$ for every note. Drag the keys, then switch the rule.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Plane())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Both rules are **gradient descent**, the method that trains neural networks. They differ only in where they look at the mistake.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\ell(W) = \tfrac{1}{2}\,\lvert W k - v \rvert^2",
                "The loss of one note: how far the table's answer is from the value.",
            ),
            (r"\nabla \ell(W) = (W k - v)\, k^\top", "Its gradient: the mistake times the key."),
            (
                r"W \leftarrow W - \eta\,(W k - v)\, k^\top",
                "One training step per note, using the current table. This is the delta rule.",
            ),
            (
                r"W = 0: \quad \nabla \ell(0) = -v\, k^\top",
                "Now always measure the mistake of the empty table instead, whose answer is 0.",
            ),
            (
                r"\eta = 1: \quad W = \sum_s v_s\, k_s^\top",
                "Adding these steps gives exactly linear attention.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So linear attention *is* a learner, but one that never checks its own work. [Schlag et al.](https://arxiv.org/abs/2102.11174) (2021) proposed the correcting rule, and [DeltaNet](https://arxiv.org/abs/2406.06484) made it fast on graphics cards. Why does correcting help?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"W' = W - \eta\,(W k - v)\, k^\top", "The table after one step."),
            (r"W' k = W k - \eta\,(W k - v)\,(k \cdot k)", "Ask it the same question again."),
            (
                r"k \cdot k = 1: \quad W' k - v = (1 - \eta)\,(W k - v)",
                "For a key of length 1, the mistake shrinks by the factor 1 − η.",
            ),
            (r"\eta = 1: \quad W' k = v", "A full step repairs this note completely."),
            (
                r"p \cdot k = 0: \quad W' p = W p",
                "And a note whose key p is at a right angle isn't touched at all.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. What this reveals about attention

    Training a model on the text it is reading, at the moment of use, is called **test-time training**. [Sun et al.](https://arxiv.org/abs/2407.04620) (2024) turned the idea around: *choose any small model as the memory*, and you get a new attention layer.

    Below, notes are animals: size is the key, fish is the value. Drag the green dots, then swap the learner. The gold handle on the axis asks about a size nobody mentioned.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Learners())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The small network needs many readings here because it starts from random weights. Real TTT layers take one step per group of words, from starting weights and with keys that were trained for it. Section 4 shows how much that matters.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Even softmax attention is a learner. It fits the simplest model there is, a single number $c$, but fits it anew for each question and lets similar notes count more.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"L(c) = \sum_s a_s\,(c - v_s)^2, \quad a_s = e^{q \cdot k_s}",
                "Fit one number c to all values. Each note's weight a is large if its key matches the question.",
            ),
            (r"L'(c) = 2 \sum_s a_s\,(c - v_s) = 0", "At the best c, the slope is zero."),
            (r"c \sum_s a_s = \sum_s a_s\, v_s", "Separate the two sums."),
            (
                r"c = \sum_s \frac{e^{q \cdot k_s}}{\sum_r e^{q \cdot k_r}}\, v_s",
                "Divide. This is exactly the softmax attention formula.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **The revelation:** attention layers form one family. Reading the context is learning from it, and each design picks a model, a loss and a training rule.

    | Layer | The small model | How it learns from each note |
    | :--- | :--- | :--- |
    | Softmax attention | one number per question | stores everything, fits when asked |
    | Linear attention | a table | adds, never checks |
    | [Mamba-2](https://arxiv.org/abs/2412.06464) | a table | shrinks the table a little, then adds |
    | [DeltaNet](https://arxiv.org/abs/2406.06484) | a table | corrects its mistake |
    | [Gated DeltaNet](https://arxiv.org/abs/2412.06464), [Kimi Delta Attention](https://arxiv.org/abs/2510.26692) | a table | shrinks (forgets), then corrects |
    | [TTT-Linear, TTT-MLP](https://arxiv.org/abs/2407.04620) | a table with extras, or a small network | gradient step on a few words at once |
    | [Titans](https://arxiv.org/abs/2501.00663) | a deeper network | gradient step with momentum and forgetting |

    [Test-time regression](https://arxiv.org/abs/2501.12352) and [Miras](https://arxiv.org/abs/2504.13173) develop this map further. It also offers one explanation of **in-context learning**, a model picking up a task from examples in its prompt: small transformers trained on simple curve-fitting tasks [behave like gradient descent](https://arxiv.org/abs/2212.07677). For large language models, that is still debated.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. A language model that learns while it reads

    If a layer can be trained while reading, why not the model itself? This real, tiny next-word model has **no attention**: it sees only the last three words. All it can do is change its own weights.

    Click squares to write a story, then compare the three versions.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Village())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Its last table $W$ turns a key $h$, made from the three words, into a score for each next word. The text itself supplies the right answer: the word that really comes next. No teacher is needed.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"p = \text{softmax}(W h), \qquad \ell = -\log p_{\text{next}}",
                "The loss is small if the word that really came next had a high chance.",
            ),
            (
                r"\ell = -(W h)_{\text{next}} + \log \sum_i e^{(W h)_i}",
                "Write out softmax and the logarithm.",
            ),
            (
                r"\frac{\partial \ell}{\partial (W h)_i} = p_i - y_i",
                "Slope for the score of word i. Here y is 1 for the word that came and 0 for the others.",
            ),
            (
                r"\nabla \ell(W) = (p - y)\, h^\top",
                "Each score is a row of W times h. So the gradient is again: mistake times key.",
            ),
            (
                r"W \leftarrow W - \eta\,(p - y)\, h^\top",
                "Section 2's correcting rule returns, now inside a whole language model.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Same rule, very different result. Why?

    Both learning versions follow this rule. What differs is the *key* each animal gets.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Keys())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Ordinary training never needed to tell these animals apart, since the numbers can't be guessed in advance. The other model was trained **on its loss while learning**, so it found keys that keep facts separate, and a good step size:

    $$\text{ordinary: } \sum_t \ell_t(W_0) \qquad\qquad \text{trained to learn: } \sum_t \ell_t(W_{t-1})$$

    $W_0$ are the starting weights, and $W_{t-1}$ are the weights after reading up to word $t-1$. Training backwards through all those steps is **learning to learn**. [TTT-E2E](https://arxiv.org/abs/2512.23675) (end-to-end, 2025) does this with real language models. This toy is an extreme case: it only knows facts that change with every story.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. What improves in large language models, and what doesn't

    A fixed memory must fill up. Read more notes than the table can hold, and see which ones survive.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Full())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    A table with key width $d$ has room for at most $d$ keys at right angles. That predicts where these methods help real models, and where they don't. These results are the authors' own:

    | Aspect | Better? | Evidence |
    | :--- | :--- | :--- |
    | **Speed on long texts** | yes | TTT-E2E reads 128,000 tokens [2.7 times faster](https://arxiv.org/abs/2512.23675) than full attention; its cost per token stays constant |
    | **Predicting long texts** | yes | with 3 billion weights, its loss keeps pace with full attention as texts grow, while Mamba-2 and Gated DeltaNet fall behind |
    | **Unfamiliar tasks** | yes | [training briefly on a task's own examples](https://arxiv.org/abs/2411.07279) gave up to 6 times the accuracy on ARC puzzles, compared with fine-tuned models |
    | **Memory use** | yes | [Kimi Linear](https://arxiv.org/abs/2510.26692) keeps up to 75% less, using full attention in only one of four layers |
    | **Finding one exact detail** | **no** | a pass-key hidden in 128,000 tokens: full attention finds it 99% of the time, TTT-E2E 6% |
    | **Cost of training** | **no** | TTT-E2E trains 3.4 times slower on short texts (8,000 tokens), because it needs gradients of gradients |

    **So combine them:** precise attention for a short window or a few layers, and learning for the long past.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Open questions

    - **Existing models:** [In-Place TTT](https://arxiv.org/abs/2604.06169) (2026) adds learning to ready-made models. A [later study](https://arxiv.org/abs/2612.20740) found that such models can improve without relying much on the learning itself, and that strengthening the updates can damage what they already knew.
    - **What to store:** newer work learns from the [next word's inner state](https://arxiv.org/abs/2606.21803), or from a [teacher with a longer window](https://arxiv.org/abs/2608.01672).
    - **Speed:** one step per word is slow on graphics cards. [LaCT](https://arxiv.org/abs/2505.23884) updates once per 2,000 or more tokens, so a window of ordinary attention must cover the words in between.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Putting it together

    Sixty invented stories, read by all versions. *Animals* fill the table (section 5), *changing facts* test correcting (section 2), and the gap between the two learners comes from their keys (section 4).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Whole())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Your turn: write the learning step

    This version only adds. Make it correct its mistake, so that all three tests pass.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def learn(W, key, value, step):
            # W is a NumPy table; W @ key is its answer
            # np.outer(a, b) is the column a times the row b
            return W + step * np.outer(value, key)
        """).strip(),
        language="python",
        min_height=120,
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _k, _p, _v = np.array([0.6, 0.8]), np.array([-0.8, 0.6]), np.array([3.0, 1.0])
    _W = np.array([[1.0, 2.0], [0.5, -1.0]])
    _calls = [(_W.copy(), _k, _v, 1.0), (_W.copy(), _k, _v, 0.5), (_W.copy(), _k, _v, 1.0)]
    try:
        _out = [np.asarray(o, dtype=float) for o in run_reader_code(editor.value, "learn", _calls)]
        if any(o.shape != (2, 2) for o in _out):
            raise ValueError("learn should return a table of the same shape as W")
        _tests = [
            ("a full step repairs the note", _out[0] @ _k, _v),
            ("half a step repairs half the mistake", _out[1] @ _k, (_W @ _k + _v) / 2),
            ("a note at a right angle is untouched", _out[2] @ _p, _W @ _p),
        ]
        _good = [np.allclose(a, b) for _, a, b in _tests]
        _view = mo.callout(
            mo.md(
                "\n".join(
                    f"- {'✅' if ok else '❌'} {name}: got {np.round(a, 2).tolist()}, expected {np.round(b, 2).tolist()}"
                    for ok, (name, a, b) in zip(_good, _tests)
                )
                + (
                    "\n\n**That is DeltaNet's rule.**"
                    if all(_good)
                    else "\n\nHint: what does the table already answer for this key?"
                )
            ),
            kind="success" if all(_good) else "warn",
        )
    except Exception as _error:  # noqa: BLE001
        _view = mo.callout(mo.md(f"**{type(_error).__name__}:** {_error}"), kind="danger")
    _view  # noqa: B018
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Take it with you

    `ttt.py` holds an attention layer that is linear attention or the delta rule, depending on one switch, and trains section 4's model both ways. On a laptop processor that takes about a minute.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "The layer": mo.md(f"```python\n{part('class TTTLayer', 'WORDS =')}\n```"),
                    "The model that learns": mo.md(
                        f"```python\n{part('class Reader', 'def train')}\n```"
                    ),
                    "Learning to learn": mo.md(
                        f"```python\n{part('def train', 'if __name__')}\n```"
                    ),
                }
            ),
            mo.download(TTT.encode(), filename="ttt.py", label="Download ttt.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Check yourself

    Drag each reason to what it explains.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Why does this happen?",
            left=[
                "Linear attention's memory never grows",
                "Softmax attention must keep every note",
                "Reading twice makes the adding rule worse",
                "Ordinary training makes a poor learner",
                "A hidden pass-key gets lost in a long text",
            ],
            right=[
                "Its keys look almost the same",
                "The question is locked inside the exponent",
                "The table has fixed room, so old facts are overwritten",
                "The question can be taken out of the sum",
                "It never looks at its own mistake",
            ],
            correct_matches={0: 3, 1: 1, 2: 4, 3: 0, 4: 2},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** how these rules run in parallel on graphics cards, positions of words, and test-time training for [pictures](https://arxiv.org/abs/1909.13231), where the name began in 2019.
    """)
    return


if __name__ == "__main__":
    app.run()
