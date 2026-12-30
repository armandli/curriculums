# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "altair",
#     "anywidget",
#     "marimo",
#     "marimo-learn",
#     "numpy",
#     "pandas",
#     "traitlets",
#     "wigglystuff",
# ]
#
# [tool.curriculum]
# title = "The Muon optimizer, and how it differs from Adam"
# summary = "Turn a lopsided gradient into an even step, race Muon against Adam, and see which layers of a transformer get which optimizer."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="The Muon optimizer")

with app.setup:
    import sys
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: grey = plain gradient, gold = Adam and AdamW, blue = Muon,
    # purple = what you drag, green = good, red = broken.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { plain: "#8a8f98", adam: "#c79200", muon: "#2f7fe0", now: "#a44bb3", good: "#15a88a", bad: "#e0442e" };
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

    # Small matrices in JavaScript.
    LIN = r"""
    // Small matrices as arrays of rows.
    const mat = (m, n, f = () => 0) => Array.from({ length: m }, (_, i) => Float64Array.from({ length: n }, (_, j) => f(i, j)));
    const flip = A => mat(A[0].length, A.length, (i, j) => A[j][i]);
    const mul = (A, B) => { const O = mat(A.length, B[0].length); for (let i = 0; i < A.length; i++) for (let k = 0; k < B.length; k++) { const a = A[i][k]; if (a) for (let j = 0; j < B[0].length; j++) O[i][j] += a * B[k][j]; } return O; };
    const mix = (a, A, b, B) => mat(A.length, A[0].length, (i, j) => a * A[i][j] + b * B[i][j]);
    const size = A => Math.sqrt(A.reduce((s, r) => s + r.reduce((t, v) => t + v * v, 0), 0));
    const dot = (A, B) => A.reduce((s, r, i) => s + r.reduce((t, v, j) => t + v * B[i][j], 0), 0);
    // The stretches (singular values), largest first: Jacobi turns on the smaller of A'A and AA'.
    const stretches = A => { const S = A.length < A[0].length ? mul(A, flip(A)) : mul(flip(A), A), n = S.length;
      for (let sweep = 0; sweep < 12; sweep++) for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) { if (Math.abs(S[p][q]) < 1e-15) continue;
        const t0 = (S[q][q] - S[p][p]) / (2 * S[p][q]), t = (t0 < 0 ? -1 : 1) / (Math.abs(t0) + Math.sqrt(t0 * t0 + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const a = S[k][p], b = S[k][q]; S[k][p] = c * a - s * b; S[k][q] = s * a + c * b; }
        for (let k = 0; k < n; k++) { const a = S[p][k], b = S[q][k]; S[p][k] = c * a - s * b; S[q][k] = s * a + c * b; } }
      return S.map((r, i) => Math.sqrt(Math.max(0, r[i]))).sort((a, b) => b - a); };
    const TUNED = [3.4445, -4.775, 2.0315];
    const round = (X, [a, b, c]) => { const A = mul(X, flip(X)), A2 = mul(A, A); return mul(mat(A.length, A.length, (i, j) => (i === j ? a : 0) + b * A[i][j] + c * A2[i][j]), X); };
    const level = (M, rounds = 5, co = TUNED) => { const tall = M.length > M[0].length; let X = tall ? flip(M) : M; const s = size(X) || 1; X = mix(1 / s, X, 0, X);
      for (let k = 0; k < rounds; k++) X = round(X, co);
      return tall ? flip(X) : X; };
    const exact = M => level(M, 60, [1.5, -.5, 0]);
    const heat = (A, w, h, max) => { const c = document.createElement("canvas"), m = A.length, n = A[0].length; c.width = n * 12; c.height = m * 12; c.style.cssText = `width:${w}px;height:${h}px;image-rendering:pixelated;border-radius:4px;max-width:100%`;
      const g = c.getContext("2d"), top = max || Math.max(...A.map(r => Math.max(...r.map(Math.abs)))) || 1;
      A.forEach((r, i) => r.forEach((v, j) => { const a = Math.min(1, Math.abs(v) / top); g.fillStyle = v > 0 ? `rgba(21,168,138,${a})` : `rgba(164,75,179,${a})`; g.fillRect(j * 12, i * 12, 11, 11); })); return c; };
    """

    # Final loss of a tiny language model: mean, lowest and highest of 3 runs, measured with PyTorch.
    TINY = [
        ("nothing (AdamW everywhere)", 2.04, 2.012, 2.081, "AdamW"),
        ("Query, Key", 2.013, 1.976, 2.042, "Muon"),
        ("Value, Output", 1.959, 1.954, 1.963, "Muon"),
        ("MLP", 1.922, 1.905, 1.933, "Muon"),
        ("Value, Output, MLP", 1.84, 1.838, 1.842, "Muon"),
        ("all hidden tables", 1.806, 1.795, 1.819, "Muon"),
        ("all hidden, heads split", 1.808, 1.794, 1.822, "Muon"),
        ("every table, words too", 1.818, 1.806, 1.833, "Muon"),
    ]

    MUON = r'''
    """Muon for hidden tables, AdamW for the rest. Needs PyTorch."""

    import math

    import torch


    def level(x, rounds=5):
        """Push all stretches (singular values) of a table, or a stack of tables, to about 1."""
        a, b, c = 3.4445, -4.7750, 2.0315
        tall = x.shape[-2] > x.shape[-1]
        x = x.mT if tall else x
        x = x / x.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7)
        eye = torch.eye(x.shape[-2], dtype=x.dtype, device=x.device)
        for _ in range(rounds):
            xx = x @ x.mT
            x = (a * eye + b * xx + c * xx @ xx) @ x
        return x.mT if tall else x


    class Muon(torch.optim.Optimizer):
        """Set heads=... in a parameter group to level each attention head alone."""

        def __init__(self, params, lr=1e-3, momentum=0.95, weight_decay=0.1, heads=1):
            super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, heads=heads))

        @torch.no_grad()
        def step(self):
            for group in self.param_groups:
                lr, mu, heads = group["lr"], group["momentum"], group["heads"]
                for w in group["params"]:
                    if w.grad is None:
                        continue
                    g = w.grad
                    m = self.state[w].setdefault("m", torch.zeros_like(w))
                    m.mul_(mu).add_(g)
                    x = (g + mu * m).flatten(1)  # image filters become a table, too
                    x = x.unflatten(0, (heads, -1))  # one table per head
                    x = level(x) * 0.2 * math.sqrt(max(x.shape[-2:]))
                    w.mul_(1 - lr * group["weight_decay"])
                    w.sub_(lr * x.reshape(w.shape))


    def split_parameters(model, not_muon=("embed", "head")):
        """Hidden tables go to Muon; lists of numbers, word tables and the output go to AdamW."""
        muon, adamw = [], []
        for name, w in model.named_parameters():
            hidden_table = w.ndim >= 2 and not any(word in name for word in not_muon)
            (muon if hidden_table else adamw).append(w)
        return muon, adamw


    @torch.no_grad()
    def qk_clip(query, key, largest, limit=100.0):
        """After a step: query and key are (heads, size, width), largest is each head's top score."""
        shrink = (limit / largest).clamp(max=1).sqrt()[:, None, None]
        query.mul_(shrink)
        key.mul_(shrink)
    '''
    MUON = dedent(MUON).strip() + "\n"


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
    """The lines of muon.py from one definition to another."""
    return MUON[MUON.index(start) : MUON.index(end) if end else None].strip()


@app.class_definition(hide_code=True)
class Decay(anywidget.AnyWidget):
    """Three weights with loud and quiet gradients, under four rules."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), bar2 = div("bar"), say = div("say"), svg = make("svg", { viewBox: "0 0 740 250" }); box.append(bar, bar2, svg, say); el.append(box);
      const RULES = [["plain", "Plain gradient"], ["adam", "Adam"], ["l2", "Adam, decay in the gradient"], ["w", "AdamW"]], T = 200, lr = .01;
      const jobs = [["learn", "Learn: every weight should reach 1"], ["rest", "Rest: only noise is left, starting at 1"]];
      const tabs = (into, key, list) => list.map(([v, t]) => { const b = button(t, () => { model.set(key, v); model.save_changes(); }); into.append(b); return [v, b]; });
      const B1 = tabs(bar, "job", jobs), B2 = tabs(bar2, "rule", RULES);
      const [kn, show] = knobs(model, [["a", "Loud weight", -3, 2, 1, v => `× ${10 ** v}`], ["b", "Middle weight", -3, 2, 1, v => `× ${10 ** v}`], ["c", "Quiet weight", -3, 2, 1, v => `× ${10 ** v}`]]); box.insertBefore(kn, svg);
      const X = t => 40 + t * 2.7, Y = w => 215 - w * 150;
      const walk = (loud, rule, job, seed) => { const r = rng(seed); let w = job === "learn" ? 0 : 1, m = 0, v = 0; const out = [w], lam = 1;
        for (let t = 1; t <= T; t++) { let g = loud * ((job === "learn" ? w - 1 : 0) + .3 * r.n()); if (rule === "l2") g += lam * w;
          if (rule === "plain") w -= lr * (g + lam * 0); else { m = .9 * m + .1 * g; v = .999 * v + .001 * g * g; const step = m / (1 - .9 ** t) / (Math.sqrt(v / (1 - .999 ** t)) + 1e-8); w -= lr * step + (rule === "w" ? lr * lam * w : 0); }
          out.push(w); }
        return out; };
      const draw = () => { show(); const rule = model.get("rule"), job = model.get("job"); B1.forEach(([v, b]) => b.setAttribute("aria-pressed", v === job)); B2.forEach(([v, b]) => b.setAttribute("aria-pressed", v === rule));
        svg.replaceChildren(); [0, 1].forEach(w => { svg.append(make("line", { x1: 40, x2: 580, y1: Y(w), y2: Y(w), class: "grid" }), make("text", { x: 30, y: Y(w) + 4, "text-anchor": "end" }, w)); });
        svg.append(make("text", { x: 310, y: 244, "text-anchor": "middle" }, "200 steps"), make("text", { x: 40, y: 22 }, "value of the weight"));
        const ends = ["a", "b", "c"].map((k, i) => { const p = walk(10 ** model.get(k), rule, job, i + 3), color = rule === "plain" ? C.plain : C.adam, dash = ["none", "9 5", "2 4"][i];
          svg.append(make("polyline", { points: path(p.map((w, t) => [X(t), Math.max(4, Math.min(232, Y(w)))])), fill: "none", stroke: color, "stroke-width": 2.5, "stroke-dasharray": dash }));
          svg.append(make("line", { x1: 600, x2: 634, y1: 60 + i * 34, y2: 60 + i * 34, stroke: color, "stroke-width": 2.5, "stroke-dasharray": dash }), make("text", { x: 642, y: 64 + i * 34 }, `${["loud", "middle", "quiet"][i]}: ${p[T].toFixed(2)}`)); return p[T]; });
        const gap = Math.max(...ends) - Math.min(...ends);
        say.innerHTML = `<b>${gap < .25 ? "All three end close together." : `They end ${gap.toFixed(2)} apart.`}</b> ` + (job === "learn"
          ? { plain: "The step is as large as the gradient, so a loud gradient races and a quiet one never starts.", adam: "Adam divides each gradient by its own usual size. Loudness cancels, and every weight moves about 0.01 per step.", l2: "Decay pulls every weight back to 0. Written into the gradient, it stops quiet weights but hardly touches loud ones.", w: "Decay pulls every weight back by the same share, so all settle between 0 and 1." }[rule]
          : { plain: "No decay here: the weights only shake.", adam: "No decay here: the weights only shake.", l2: "Decay should shrink all three alike. But Adam divides it by the gradient's loudness too, so the loud weight barely shrinks.", w: "Decay is applied after Adam's division, directly to the weight. Loudness no longer matters." }[rule]); };
      return listen(model, ["a", "b", "c", "rule", "job"], draw);
    } };
    """
    )
    _css = BASE_CSS
    a = traitlets.Int(1).tag(sync=True)
    b = traitlets.Int(0).tag(sync=True)
    c = traitlets.Int(-2).tag(sync=True)
    rule = traitlets.Unicode("plain").tag(sync=True)
    job = traitlets.Unicode("learn").tag(sync=True)


@app.class_definition(hide_code=True)
class Shape(anywidget.AnyWidget):
    """One gradient table of 2 x 2, and what three rules do to a circle of inputs."""

    _esm = (
        BASE
        + LIN
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 290" }), say = div("say"); box.append(svg);
      const [kn, show] = knobs(model, [["turn", "Turn the input", 0, 90, 1, v => v + "°"]]); box.append(kn, say); el.append(box);
      const O = [105, 135], U = 42, still = make("g"), live = make("g"), hands = make("g"); svg.append(still, live, hands);
      const rot = () => { const t = model.get("turn") * Math.PI / 180, c = Math.cos(t), s = Math.sin(t); return [[c, -s], [s, c]].map(r => Float64Array.from(r)); };
      const G0 = () => { const g = model.get("g"); return [Float64Array.of(g[0], g[2]), Float64Array.of(g[1], g[3])]; };
      const put = (k, x, y) => { const G = mul(G0(), rot()); G[0][k] = clamp(x, -2, 2); G[1][k] = clamp(y, -2, 2); const H = mul(G, flip(rot())); model.set("g", [H[0][0], H[1][0], H[0][1], H[1][1]]); model.save_changes(); };
      const knob = [0, 1].map(k => { const c = make("circle", { r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": `Gradient arrow ${k + 1}` }); hands.append(c);
        follow(svg, c, (x, y) => put(k, (x - O[0]) / U, (O[1] - y) / U)); arrows(c, (dx, dy) => { const G = mul(G0(), rot()); put(k, G[0][k] + dx * .1, G[1][k] + dy * .1); }); return c; });
      const P = [["plain", "Plain gradient", 300], ["adam", "Adam (first step)", 465], ["muon", "Muon", 630]], R = 58;
      still.append(make("text", { x: O[0], y: 18, "text-anchor": "middle", class: "big" }, "The gradient"), make("line", { x1: 15, x2: 195, y1: O[1], y2: O[1], class: "grid" }), make("line", { x1: O[0], x2: O[0], y1: 45, y2: 225, class: "grid" }), make("text", { x: O[0], y: 248, "text-anchor": "middle" }, "drag either arrow"));
      P.forEach(([k, t, x]) => still.append(make("text", { x, y: 18, "text-anchor": "middle", class: "big" }, t), make("circle", { cx: x, cy: 135, r: R, fill: "none", stroke: "#8a8f98", "stroke-dasharray": "3 4" })));
      const draw = () => { show(); live.replaceChildren(); const G = mul(G0(), rot());
        [0, 1].forEach(k => { const x = O[0] + G[0][k] * U, y = O[1] - G[1][k] * U; arrow(live, O[0], O[1], x, y, C.now, 2.5); knob[k].setAttribute("cx", x); knob[k].setAttribute("cy", y); });
        const s = stretches(G), best = s[0] + s[1]; if (best < 1e-6) { say.textContent = "No gradient, no step. Drag an arrow away from the centre."; return; }
        const steps = { plain: G, adam: mat(2, 2, (i, j) => Math.abs(G[i][j]) < 1e-9 ? 0 : Math.sign(G[i][j])), muon: exact(G) }, res = {};
        P.forEach(([k, , x]) => { const S = steps[k], z = stretches(S), A = mix(1 / (z[0] || 1), S, 0, S), gain = dot(G, A) / best; res[k] = [z[1] / (z[0] || 1), gain];
          const pts = Array.from({ length: 73 }, (_, i) => { const a = i * Math.PI / 36, c = Math.cos(a), d = Math.sin(a); return [x + R * (A[0][0] * c + A[0][1] * d), 135 - R * (A[1][0] * c + A[1][1] * d)]; });
          live.append(make("polygon", { points: path(pts), fill: C[k], "fill-opacity": .22, stroke: C[k], "stroke-width": 2.5 }));
          live.append(make("text", { x, y: 218, "text-anchor": "middle" }, `narrowest: ${(100 * res[k][0]).toFixed(0)}%`), make("rect", { x: x - 60, y: 246, width: 120, height: 11, rx: 3, fill: "#8a8f98", "fill-opacity": .2 }), make("rect", { x: x - 60, y: 246, width: 120 * Math.max(0, gain), height: 11, rx: 3, fill: C[k] }), make("text", { x, y: 276, "text-anchor": "middle" }, `progress: ${(100 * gain).toFixed(0)}%`)); });
        say.innerHTML = s[1] / s[0] < .01 ? "<b>The arrows line up,</b> so the gradient only knows one direction. Exact Muon then steps in one direction too: it never invents a missing one."
          : `<b>All three may stretch an input equally far</b> (dashed circle), and the narrowest direction is given as a share of that. Only Muon uses the full allowance in every direction. Now turn the input: the task stays the same, yet Adam's step ${res.adam[0] > .97 ? "changes, and is a perfect circle just here" : "changes its shape"}.`; };
      return listen(model, ["g", "turn"], draw);
    } };
    """
    )
    _css = BASE_CSS
    g = traitlets.List([1.7, 1.0, 1.1, 1.3]).tag(sync=True)
    turn = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Levels(anywidget.AnyWidget):
    """Newton-Schulz on single stretches: drag the dots, add rounds."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"); box.append(bar);
      const SETS = { tuned: [[3.4445, -4.775, 2.0315], "Muon's tuned curve"], plain: [[1.5, -.5, 0], "Textbook curve"] };
      const btn = Object.entries(SETS).map(([k, v]) => { const b = button(v[1], () => { model.set("curve", k); model.save_changes(); }); bar.append(b); return [k, b]; });
      const [kn, show] = knobs(model, [["rounds", "Rounds", 0, 16, 1, v => v]]); box.append(kn, svg, say); el.append(box);
      const X = s => 50 + s * 430, Y = v => 290 - v * 170, still = make("g"), live = make("g"), hands = make("g"); svg.append(still, live, hands);
      still.append(make("rect", { x: 50, y: Y(1.3), width: 645, height: Y(.7) - Y(1.3), fill: C.good, "fill-opacity": .12 }), make("text", { x: 690, y: Y(1.3) + 15, "text-anchor": "end" }, "good enough: about 0.7 to 1.3"));
      [0, .5, 1, 1.5].forEach(v => still.append(make("line", { x1: 50, x2: 695, y1: Y(v), y2: Y(v), class: "grid" }), make("text", { x: 42, y: Y(v) + 4, "text-anchor": "end" }, v)));
      [0, .25, .5, .75, 1, 1.25, 1.5].forEach(v => still.append(make("text", { x: X(v), y: 308, "text-anchor": "middle" }, v))); still.append(make("text", { x: 372, y: 326, "text-anchor": "middle" }, "stretch before (drag the dots)"), make("text", { x: 50, y: 14 }, "stretch after"), make("line", { x1: X(1), x2: X(1), y1: 20, y2: 290, stroke: "#8a8f98", "stroke-dasharray": "3 4" }));
      const move = (i, v) => { const d = [...model.get("dots")]; d[i] = clamp(v, 0, 1.5); model.set("dots", d); model.save_changes(); };
      const dots = model.get("dots").map((_, i) => { const c = make("circle", { r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": `Stretch ${i + 1}` }); hands.append(c); follow(svg, c, x => move(i, (x - 50) / 430)); arrows(c, dx => move(i, model.get("dots")[i] + dx * .01)); return c; });
      const draw = () => { show(); live.replaceChildren(); const key = model.get("curve"), [a, b, c] = SETS[key][0], n = model.get("rounds"); btn.forEach(([k, e]) => e.setAttribute("aria-pressed", k === key));
        const f = x => { for (let i = 0; i < n; i++) { x = a * x + b * x ** 3 + c * x ** 5; if (Math.abs(x) > 50) return Math.sign(x) * 50; } return x; };
        let run = []; const flush = () => { if (run.length > 1) live.append(make("polyline", { points: path(run), fill: "none", stroke: C.muon, "stroke-width": 2 })); run = []; };
        for (let i = 0; i <= 1500; i++) { const s = i / 1000, v = f(s); if (v > 1.62 || v < -.02) flush(); else run.push([X(s), Y(v)]); } flush();
        const D = model.get("dots"), out = D.map(f); D.forEach((s, i) => { const v = clamp(out[i], 0, 1.6); dots[i].setAttribute("cx", X(s)); dots[i].setAttribute("cy", Y(v)); live.append(make("line", { x1: X(s), x2: X(s), y1: 290, y2: Y(v), stroke: C.now, "stroke-opacity": .5 })); });
        const bad = out.some(v => v > 1.6 || v < 0), low = out.filter(v => v < .67).length;
        say.innerHTML = `<b>${D.map((s, i) => `${s.toFixed(s < .1 ? 3 : 2)} → ${bad && (out[i] > 1.6 || out[i] < 0) ? "lost" : out[i].toFixed(2)}`).join(", ")}.</b> ` + (bad ? "A stretch well above 1 explodes. That is why Muon first divides the table by its size, which makes every stretch at most 1."
          : n === 0 ? "No rounds yet: nothing has changed." : low ? `${low} of 4 still too low. ${key === "tuned" ? "Small stretches grow about 3.4 times per round." : "Small stretches grow only 1.5 times per round."}` : key === "tuned" ? "Everything is near 1. The tuned curve never settles exactly, but it arrives early." : "Everything is close to 1, but look how many rounds it took."); };
      return listen(model, ["dots", "rounds", "curve"], draw);
    } };
    """
    )
    _css = BASE_CSS
    dots = traitlets.List([0.01, 0.06, 0.3, 0.9]).tag(sync=True)
    rounds = traitlets.Int(1).tag(sync=True)
    curve = traitlets.Unicode("tuned").tag(sync=True)


@app.class_definition(hide_code=True)
class Race(anywidget.AnyWidget):
    """Three optimizers teach one layer twelve facts, common and rare."""

    _esm = (
        BASE
        + LIN
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), bar2 = div("bar"), svg = make("svg", { viewBox: "0 0 740 235" }), say = div("say"), N = 12, T = 60;
      const go = button("▶ Train", () => { if (stop) { halt(); draw(); return; } if (at >= T) at = 0; stop = loop(() => { at++; draw(); if (at >= T) { halt(); draw(); return false; } }, 90); draw(); }), again = button("Start again", () => { halt(); at = 0; draw(); });
      const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const fair = [[true, "Same stretch per step"], [false, "Each its own best step size"]].map(([v, t]) => [v, button(t, () => set("same", v))]);
      const [kn, show] = knobs(model, [["skew", "Some facts are rarer", 0, 1.5, .25, v => v ? (N ** v).toFixed(0) + " times" : "no"]]);
      bar.append(go, again); bar2.append(...fair.map(f => f[1])); box.append(bar, bar2, kn, svg, say); el.append(box); let at = 20, stop = null, H; const halt = () => { if (stop) stop(); stop = null; };
      const P = [["plain", "Plain gradient", 20], ["adam", "Adam", 265], ["muon", "Muon", 510]];
      const train = opt => { const r = rng(5), skew = model.get("skew"), same = model.get("same"), p = Array.from({ length: N }, (_, i) => (i + 1) ** -skew), sum = p.reduce((a, b) => a + b);
        let E = mat(N, N, () => r.n()); E = exact(E); const order = [...Array(N).keys()].sort((a, b) => ((a * 7 + 3) % N) - ((b * 7 + 3) % N)), goal = mat(N, N, (i, j) => order[i] === j ? 1 : 0);
        let W = mat(N, N), m = mat(N, N), v = mat(N, N); const learned = () => { const Y = mul(E, flip(W)); return Y.map((y, i) => y[order[i]]); }, out = [learned()];
        for (let t = 1; t <= T; t++) { const cnt = new Float64Array(N); for (let k = 0; k < 64; k++) { let u = r.u() * sum, i = 0; while (i < N - 1 && (u -= p[i]) > 0) i++; cnt[i] += 1 / 64; }
          const Y = mul(E, flip(W)), G = mul(flip(mat(N, N, (i, j) => (Y[i][j] - goal[i][j]) * cnt[i])), E), fade = 1 - (t - 1) / T; let S, lr;
          if (opt === "plain") { m = mix(.9, m, 1, G); S = m; lr = 3; } else if (opt === "adam") { m = mix(.9, m, .1, G); v = mat(N, N, (i, j) => .999 * v[i][j] + .001 * G[i][j] ** 2); S = mat(N, N, (i, j) => m[i][j] / (1 - .9 ** t) / (Math.sqrt(v[i][j] / (1 - .999 ** t)) + 1e-8)); lr = .1; } else { m = mix(.95, m, 1, G); S = level(mix(.95, m, 1, G)); lr = .3; }
          if (same) lr = .05 / (stretches(S)[0] || 1); W = mix(1, W, -lr * fade, S); out.push(learned()); }
        return out; };
      const redo = () => { H = Object.fromEntries(P.map(([k]) => [k, train(k)])); draw(); };
      const draw = () => { show(); const same = model.get("same"); fair.forEach(([v, b]) => b.setAttribute("aria-pressed", v === same)); go.textContent = stop ? "❚❚ Pause" : at >= T ? "▶ Train again" : "▶ Train"; svg.replaceChildren(); const Y = v => 180 - v * 105, res = {};
        P.forEach(([k, t, x]) => { const L = H[k][at]; svg.append(make("text", { x, y: 18, class: "big" }, t)); [0, 1].forEach(v => svg.append(make("line", { x1: x, x2: x + 212, y1: Y(v), y2: Y(v), class: "grid" })));
          L.forEach((v, i) => { const h = clamp(v, 0, 1.45); svg.append(make("rect", { x: x + i * 17.8, y: Y(h), width: 14, height: Math.max(1, Y(0) - Y(h)), rx: 3, fill: C[k] })); }); svg.append(make("text", { x, y: 198 }, "common"), make("text", { x: x + 212, y: 198, "text-anchor": "end" }, model.get("skew") ? "rare" : "equally common"));
          const err = a => a.reduce((s, v) => s + Math.abs(1 - v), 0) / a.length; res[k] = err(L.slice(-4)); svg.append(make("text", { x, y: 220 }, `rarest four: ${(100 * res[k]).toFixed(0)}% off`)); });
        svg.append(make("text", { x: 740, y: 12, "text-anchor": "end" }, `step ${at} of ${T}`));
        say.innerHTML = same ? `<b>The line on top means: fact learned.</b> Muon raises all facts at one pace, because the gradient's loud and quiet directions get the same step. Bars above the line overshoot, as momentum carries on. ${model.get("skew") ? "The plain gradient serves the common facts first." : "With equally common facts, it has little to repair."}`
          : "<b>Now nobody has a stretch limit,</b> and each uses the step size that worked best in my tests. The other two now learn the rare facts as well, and Muon settles last, because its steps don't shrink near the goal. In a layer this simple, it has no advantage."; };
      const offs = ["skew", "same"]; const change = () => { halt(); at = Math.max(at, 20) >= T ? 20 : Math.max(at, 20); redo(); }; offs.forEach(n => model.on(`change:${n}`, change)); redo();
      return () => { halt(); offs.forEach(n => model.off(`change:${n}`, change)); };
    } };
    """
    )
    _css = BASE_CSS
    skew = traitlets.Float(1.5).tag(sync=True)
    same = traitlets.Bool(True).tag(sync=True)


@app.class_definition(hide_code=True)
class Layers(anywidget.AnyWidget):
    """A transformer's parameters: click one to see who updates it, and why."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 262" }), say = div("say"); say.style.minHeight = "6.2em"; box.append(svg, say); el.append(box);
      const d = 1024, I = {
        emb: ["Word table", [50000, d], "adam", "One row per word. A word picks its row, so nothing is being stretched: this is a list, not a machine.", 10, 105, 92],
        norm: ["Norm gains", [d], "adam", "A plain list of numbers. It has no directions to level.", 128, 105, 92],
        q: ["Query", [d, d], "muon", "Turns each word into a question. Growing Query and Key tables can make attention scores explode (see below).", 252, 40, 78],
        k: ["Key", [d, d], "muon", "Turns each word into a label to be found by. Clipped together with Query.", 252, 85, 78],
        v: ["Value", [d, d], "muon", "Turns each word into the message it passes on. With Output, it stores facts, where one study finds much of Muon's gain.", 252, 130, 78],
        o: ["Output", [d, d], "muon", "Mixes the heads' messages together.", 340, 85, 78],
        up: ["MLP in", [4 * d, d], "muon", "The largest tables of the model, and a place where facts are stored.", 460, 62, 92],
        down: ["MLP out", [d, 4 * d], "muon", "The way back. Its step gets the same extra factor as MLP in, because only the longer side counts.", 460, 107, 92],
        bias: ["Biases", [d], "adam", "A plain list of numbers, if the model has them at all.", 460, 152, 92],
        head: ["Word scores", [50000, d], "adam", "One row per word again. AdamW works better here in practice, though it is a table.", 612, 105, 105] };
      const B = {}; [["Attention", 240, 14, 190, 160], ["MLP", 448, 48, 116, 150]].forEach(([t, x, y, w, h]) => svg.append(make("rect", { x, y, width: w, height: h, rx: 10, fill: "none", stroke: "#8a8f98", "stroke-dasharray": "4 4" }), make("text", { x: x + w / 2, y: y + h + 16, "text-anchor": "middle" }, t)));
      [[102, 128], [220, 240], [430, 448], [564, 612]].forEach(([a, b]) => arrow(svg, a, 122, b, 122, "#8a8f98", 1.5));
      Object.entries(I).forEach(([k, [t, , who, , x, y, w]]) => { const g = make("g", { tabindex: 0, role: "button", style: "cursor:pointer" }), r = make("rect", { x, y, width: w, height: 34, rx: 7, fill: C[who], "fill-opacity": .22, stroke: C[who], "stroke-width": 1.5 }); g.append(r, make("text", { x: x + w / 2, y: y + 21, "text-anchor": "middle" }, t)); const pick = () => { model.set("pick", k); model.save_changes(); }; g.addEventListener("click", pick); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } }); B[k] = r; svg.append(g); });
      svg.append(make("rect", { x: 250, y: 232, width: 14, height: 14, rx: 3, fill: C.muon }), make("text", { x: 270, y: 244 }, "Muon"), make("rect", { x: 330, y: 232, width: 14, height: 14, rx: 3, fill: C.adam }), make("text", { x: 350, y: 244 }, "AdamW"), make("text", { x: 420, y: 244 }, "The two boxes repeat many times."));
      const draw = () => { const k = model.get("pick"), [t, s, who, why] = I[k]; Object.entries(B).forEach(([n, r]) => { r.setAttribute("stroke-width", n === k ? 4 : 1.5); r.setAttribute("fill-opacity", n === k ? .5 : .22); }); const m = Math.max(...s);
        say.innerHTML = `<b>${t}: ${s.map(v => v.toLocaleString("en")).join(" × ")}, updated by ${who === "muon" ? "Muon" : "AdamW"}.</b> ${why}` + (who === "muon" ? `<br>A levelled step changes each number by about 1/√${m} = ${(1 / Math.sqrt(m)).toFixed(3)}. Multiplied by 0.2 × √${m} = ${(.2 * Math.sqrt(m)).toFixed(1)}, that becomes 0.2 for every shape.` : ""); };
      return listen(model, ["pick"], draw);
    } };
    """
    )
    _css = BASE_CSS
    pick = traitlets.Unicode("v").tag(sync=True)


@app.class_definition(hide_code=True)
class Heads(anywidget.AnyWidget):
    """Four attention heads in one table: level it whole, or head by head."""

    _esm = (
        BASE
        + LIN
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), bar2 = div("bar"), row = div("bar"), say = div("say"); row.style.alignItems = "flex-start"; row.style.gap = "26px"; const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const A = [["square", "Square table (usual attention)"], ["tall", "Tall table (compressed attention)"]].map(([v, t]) => [v, button(t, () => set("shape", v))]), S = [[false, "Level the whole table"], [true, "Level each head alone"]].map(([v, t]) => [v, button(t, () => set("split", v))]);
      bar.append(...A.map(a => a[1])); bar2.append(...S.map(a => a[1])); const say10 = v => "× " + (10 ** v).toPrecision(1);
      const [kn, show] = knobs(model, [1, 2, 3, 4].map(i => [`h${i}`, `Head ${i}`, -2, 0, .25, say10])); box.append(bar, bar2, kn, row, say); el.append(box);
      const draw = () => { show(); const tall = model.get("shape") === "tall", split = model.get("split"); A.forEach(([v, b]) => b.setAttribute("aria-pressed", (v === "tall") === tall)); S.forEach(([v, b]) => b.setAttribute("aria-pressed", v === split));
        const dh = tall ? 6 : 4, n = tall ? 9 : 16, r = rng(4), loud = [1, 2, 3, 4].map(i => 10 ** model.get(`h${i}`)), M = mat(4 * dh, n, i => loud[Math.floor(i / dh)] * r.n());
        const U = split ? [0, 1, 2, 3].flatMap(h => exact(M.slice(h * dh, (h + 1) * dh))) : exact(M), part = h => size(U.slice(h * dh, (h + 1) * dh)) / Math.sqrt(dh), big = [0, 1, 2, 3].map(part);
        row.replaceChildren(); const pic = (t, X, k) => { const b = div(""), c = document.createElement("div"); c.innerHTML = `<b>${t}</b>`; b.append(c); const f = div(""); f.style.cssText = "display:grid;gap:5px;margin-top:4px"; for (let h = 0; h < 4; h++) f.append(heat(X.slice(h * dh, (h + 1) * dh), n * 11, dh * 9, k)); b.append(f); return b; };
        row.append(pic("Momentum", M, 2 * Math.max(...loud)), pic("Step", U, .7)); const svg = make("svg", { viewBox: `0 0 270 ${4 * (dh * 9 + 5) + 24}` }); svg.style.width = "270px"; svg.append(make("text", { x: 0, y: 14, class: "big" }, "Size of each head's step"));
        big.forEach((v, h) => { const y = 24 + h * (dh * 9 + 5) + dh * 4.5 - 7; svg.append(make("rect", { x: 0, y, width: Math.max(2, 180 * v), height: 14, rx: 3, fill: C.muon }), make("text", { x: 188 * Math.max(v, 0) + 8, y: y + 12 }, `head ${h + 1}: ${v.toFixed(2)}`)); }); row.append(svg);
        say.innerHTML = split ? "<b>Every head gets a full step,</b> however quiet its gradient was. This is per-head Muon, also called Muon Split." : tall ? `<b>${Math.min(...big) < .5 ? "Quiet heads starve." : "The heads are about equal."}</b> A table of ${4 * dh} rows and ${n} columns has only ${n} directions to hand out, and loud heads take most of them. GLM-5 met this and split the heads.` : "<b>All heads already get a full step,</b> even quiet ones: a square levelled table has rows of length 1. Splitting still changes the directions, because heads no longer have to differ from each other."; };
      return listen(model, ["h1", "h2", "h3", "h4", "shape", "split"], draw);
    } };
    """
    )
    _css = BASE_CSS
    h1 = traitlets.Float(0.0).tag(sync=True)
    h2 = traitlets.Float(-0.5).tag(sync=True)
    h3 = traitlets.Float(-1.0).tag(sync=True)
    h4 = traitlets.Float(-1.5).tag(sync=True)
    shape = traitlets.Unicode("tall").tag(sync=True)
    split = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Clip(anywidget.AnyWidget):
    """Attention scores grow with the Query and Key tables; QK-Clip shrinks both."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 190" }), say = div("say"), LIMIT = 6, base = [1, .7, .35, .1, -.4], words = ["the", "cat", "sat", "on", "mats"];
      const [kn, show] = knobs(model, [["q", "Query table", .5, 8, .1, v => "× " + v.toFixed(1)], ["k", "Key table", .5, 8, .1, v => "× " + v.toFixed(1)]]);
      const clip = button("Clip both", () => { const s = model.get("q") * model.get("k"); if (s <= LIMIT) return; const f = Math.sqrt(LIMIT / s); note = [s, f]; model.set("q", model.get("q") * f); model.set("k", model.get("k") * f); model.save_changes(); }); let note = null; bar.append(clip); box.append(kn, bar, svg, say); el.append(box);
      const draw = () => { show(); const s = model.get("q") * model.get("k"), e = base.map(b => Math.exp(b * s)), t = e.reduce((a, b) => a + b), over = s > LIMIT + 1e-6; clip.disabled = !over; svg.replaceChildren(); if (over) note = null;
        svg.append(make("text", { x: 20, y: 16, class: "big" }, "Attention scores"), make("text", { x: 400, y: 16, class: "big" }, "Share of attention"), make("line", { x1: 90 + LIMIT * 14, x2: 90 + LIMIT * 14, y1: 26, y2: 180, stroke: C.bad, "stroke-dasharray": "4 4" }), make("text", { x: 96 + LIMIT * 14, y: 184 }, `limit ${LIMIT}`));
        base.forEach((b, i) => { const y = 30 + i * 28, v = b * s, w = Math.min(270, Math.abs(v) * 14); svg.append(make("text", { x: 50, y: y + 14, "text-anchor": "end" }, words[i]), make("rect", { x: v < 0 ? 90 - Math.min(w, 34) : 90, y, width: v < 0 ? Math.min(w, 34) : w, height: 18, rx: 3, fill: v > LIMIT + 1e-6 ? C.bad : C.muon }), make("text", { x: 96 + (v > 0 ? w : 0), y: y + 14 }, v.toFixed(1)), make("rect", { x: 400, y, width: Math.max(1, 270 * e[i] / t), height: 18, rx: 3, fill: C.muon }), make("text", { x: 406 + 270 * e[i] / t, y: y + 14 }, (100 * e[i] / t).toFixed(0) + "%")); });
        say.innerHTML = over ? `<b>The largest score is ${s.toFixed(1)}, above the limit.</b> One word takes nearly all attention, so the head gets almost no gradient to change its mind.` : note ? `<b>Both tables were multiplied by √(${LIMIT} / ${note[0].toFixed(1)}) = ${note[1].toFixed(2)}.</b> The score is their product, so it falls exactly to the limit.` : `<b>The largest score is ${s.toFixed(1)}, within the limit.</b> Nothing to clip. Let the tables grow.`; };
      return listen(model, ["q", "k"], draw);
    } };
    """
    )
    _css = BASE_CSS
    q = traitlets.Float(3.6).tag(sync=True)
    k = traitlets.Float(3.6).tag(sync=True)


@app.class_definition(hide_code=True)
class OneStep(anywidget.AnyWidget):
    """One Muon step, line by line, with the table it works on."""

    _esm = (
        BASE
        + LIN
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), pre = document.createElement("div"), row = div("bar"), say = div("say"); row.style.alignItems = "flex-start"; row.style.gap = "26px"; pre.style.cssText = "font:13px/1.65 ui-monospace,monospace;white-space:pre;overflow-x:auto;margin-bottom:8px";
      const n = 8, r = rng(11), go = d => { model.set("at", clamp(model.get("at") + d, 0, 7)); model.save_changes(); }, back = button("◀ Back", () => go(-1)), next = button("Next ▶", () => go(1)); bar.append(back, next); box.append(bar, pre, row, say); el.append(box);
      const grad = () => { let G = mat(n, n); for (let k = 0; k < n; k++) { const a = mat(n, 1, () => r.n()), b = mat(1, n, () => r.n()); G = mix(1, G, 3 ** -k, mul(a, b)); } return G; }, big = mat(n, n, (i, j) => .9 * r.n()), old = grad(), g = mix(.7, old, .5, grad()), W = big, M = mix(.95, old, 1, g), look = mix(.95, M, 1, g), X0 = mix(1 / size(look), look, 0, look), X1 = round(X0, TUNED); let X5 = X1; for (let k = 0; k < 4; k++) X5 = round(X5, TUNED);
      const step = mix(.2 * Math.sqrt(n), X5, 0, X5), lr = .3, wd = .1, W1 = mix(1 - lr * wd, W, 0, W), W2 = mix(1, W1, -lr, step);
      const L = [["m = 0.95 * m + g", M, "Momentum: a running sum of gradients, so noise partly cancels."], ["x = g + 0.95 * m", look, "Look a little ahead by counting today's gradient once more (Nesterov). A few directions dominate."], ["x = x / x.norm()", X0, "Divide by the table's size. Now no stretch is above 1, which section 3 needs."], ["x = one_round(x)", X1, "One round of Newton–Schulz: the small stretches catch up."], ["x = four_more_rounds(x)", X5, "After five rounds all stretches are near 1. Up to here, no weight has moved."], ["x = 0.2 * sqrt(max(rows, cols)) * x", step, "Give the step the size AdamW's steps usually have, whatever the table's shape."], ["w = w - lr * decay * w", W1, "Decay like AdamW: shrink the weight itself, not the gradient."], ["w = w - lr * x", W2, "Take the step. Only the momentum m is kept for next time; Adam must keep two tables."]];
      const draw = () => { const at = model.get("at"), [, A, why] = L[at]; back.disabled = at === 0; next.disabled = at === 7; pre.replaceChildren(...L.map(([c], i) => { const d = document.createElement("div"); d.textContent = c; d.style.cssText = `padding:0 8px;border-radius:5px;cursor:pointer;${i === at ? "background:#2f7fe033;font-weight:700" : ""}`; d.addEventListener("click", () => go(i - at)); return d; }));
        const s = stretches(A), top = s[0], svg = make("svg", { viewBox: "0 0 400 190" }); svg.style.width = "400px"; svg.append(make("text", { x: 0, y: 14, class: "big" }, "Its 8 stretches")); s.forEach((v, i) => { const h = 120 * v / top; svg.append(make("rect", { x: i * 48, y: 160 - h, width: 38, height: Math.max(1, h), rx: 4, fill: C.muon }), make("text", { x: i * 48 + 19, y: 178, "text-anchor": "middle" }, v < .01 ? v.toExponential(0) : v.toFixed(2))); });
        const b = div(""), t = document.createElement("b"); t.textContent = at < 6 ? (at ? "Table x" : "Table m") : "Table w"; const h = heat(A, 168, 168); h.style.display = "block"; h.style.marginTop = "6px"; b.append(t, h); row.replaceChildren(b, svg); say.innerHTML = `<b>Line ${at + 1}.</b> ${why}`; };
      return listen(model, ["at"], draw);
    } };
    """
    )
    _css = BASE_CSS
    at = traitlets.Int(1).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # The Muon optimizer, and how it differs from Adam

    An optimizer turns gradients into steps. Adam sizes the step of every number alone; **Muon** looks at a whole table of numbers and gives every direction the same step.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Adam and AdamW<br/>size each number"] -->|"but the numbers<br/>form a table"| B["2. Muon levels<br/>the whole table"]
        B -->|"every step needs it,<br/>so make it cheap"| C["3. Newton–<br/>Schulz"]
        B -->|"does it<br/>help?"| D["4. Common and<br/>rare facts"]
        C -->|"use it where a table<br/>is a machine"| E["5. Attention and<br/>other layers"]
        D -->|"mostly in tables<br/>that store facts"| E
        E -->|"what is still<br/>open?"| F["6. Newest<br/>research"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: gradients, momentum and learning rate": mo.md(r"""
            The **loss** measures how wrong a network is. The **gradient** $g$ says, for each weight, how fast the loss grows when that weight grows, so training steps the other way: $w \leftarrow w - \eta\, g$. The **learning rate** $\eta$ sets the step's length.

            Each gradient comes from a few examples, so it is noisy. **Momentum** $m$ is a running average or sum of past gradients: noise partly cancels, and the steady part remains.
            """),
            "Optional refresher: a table of weights is a machine": mo.md(r"""
            A layer multiplies its input by a table (a **matrix**): $y = Wx$. Every output is a weighted sum of all inputs:

            $$\begin{pmatrix} 2 & 0 \\ 1 & 1 \end{pmatrix} \begin{pmatrix} 3 \\ 4 \end{pmatrix} = \begin{pmatrix} 2 \cdot 3 + 0 \cdot 4 \\ 1 \cdot 3 + 1 \cdot 4 \end{pmatrix} = \begin{pmatrix} 6 \\ 7 \end{pmatrix}$$

            $W^\top$ is the table with rows and columns swapped. Multiplying two tables means running one machine after the other.
            """),
            "Optional refresher: stretches (singular values)": mo.md(r"""
            Feed a machine all inputs of length 1, which form a circle. The outputs form an ellipse, and its half-widths are the machine's **stretches** $\sigma_1 \ge \sigma_2 \ge \dots$ (their proper name is *singular values*).

            Every table can be written as $W = U \Sigma V^\top$: turn the input ($V^\top$), stretch along the axes ($\Sigma$ holds the $\sigma_i$), turn again ($U$). The columns $u_i$ of $U$ and $v_i$ of $V$ have length 1 and are at right angles, so $U^\top U = I$ and $V^\top V = I$, where $I$ changes nothing.
            """),
            "Optional refresher: attention": mo.md(r"""
            In a language model, each word makes a question (**query**), a label (**key**) and a message (**value**), each with its own table. A word compares its query with all keys. The scores become shares that add up to 100% (**softmax**), and it receives that mix of messages.

            This happens several times side by side, in **heads**. Each head owns some rows of the Query, Key and Value tables.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. Adam and AdamW: every number for itself

    Some weights get loud gradients, others quiet ones. Switch between the rules below, then choose *Rest* and compare the last two.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Decay())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    [Adam](https://arxiv.org/abs/1412.6980) keeps two running averages per weight: $m$ of the gradient and $v$ of its square. [AdamW](https://arxiv.org/abs/1711.05101) changes one thing: where **weight decay**, a steady pull towards 0, goes.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\text{step} = \eta\,\frac{m}{\sqrt{v}}",
                "Adam's step (leaving out two small corrections).",
            ),
            (
                r"g \to c\,g: \quad \frac{c\,m}{\sqrt{c^2 v}} = \frac{m}{\sqrt{v}}",
                "A gradient c times louder (c > 0) gives the same step.",
            ),
            (
                r"g \to g + \lambda w: \quad \text{step} = \eta\,\frac{m_g + \lambda m_w}{\sqrt{v}}",
                "Now put decay in the gradient. m splits into a gradient part and a weight part.",
            ),
            (
                r"\text{decay} = \eta\,\lambda\,\frac{m_w}{\sqrt{v}}",
                "The decay is divided by the loudness as well: loud weights hardly shrink.",
            ),
            (
                r"\text{AdamW: } w \leftarrow (1 - \eta\lambda)\,w - \eta\,\frac{m}{\sqrt{v}}",
                "Applied outside the division, every weight shrinks by the same share. Muon does this too.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. Muon: one step for the whole table

    Section 1 treated weights as a list. But a layer's weights form a table that turns inputs into outputs, and a step changes that machine. Here are three steps for the same gradient, drawn by what they do to a circle of inputs.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Shape())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    *Progress* is how much the loss falls, for a very small step, compared with the best possible one. Why is the circle best? Write the gradient as $G = U \Sigma V^\top$.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\text{loss falls by } \eta \sum_{ij} G_{ij} S_{ij}",
                "For a small step W → W − ηS. We want this sum large.",
            ),
            (
                r"|S x| \le |x| \text{ for every input } x",
                "The rule of the game: S may not stretch any input.",
            ),
            (
                r"G = \sum_k \sigma_k\, u_k v_k^\top",
                "Split the gradient into its directions, each with its stretch.",
            ),
            (
                r"\sum_{ij} G_{ij} S_{ij} = \sum_k \sigma_k \,(u_k \cdot S v_k)",
                "Put that into the sum. The dot multiplies matching entries and adds.",
            ),
            (
                r"u_k \cdot S v_k \le |u_k|\,|S v_k| \le 1",
                "Both have length at most 1, because S stretches nothing.",
            ),
            (
                r"\sum_{ij} G_{ij} S_{ij} \le \sigma_1 + \sigma_2 + \dots",
                "So no allowed step can do better than this.",
            ),
            (
                r"S = U V^\top \;\Rightarrow\; S v_k = u_k",
                "This step reaches it: every term is exactly 1. It is G with all stretches set to 1.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Adam wins a different game: its first step is the best one if no single *number* may change by more than a limit. [Bernstein and Newhouse](https://arxiv.org/abs/2409.20325) describe both this way.

    | | Plain gradient | Adam, AdamW | Muon |
    | :--- | :--- | :--- | :--- |
    | Sees the weights as | a list | a list | a table |
    | Makes equal | nothing | the step of each number | the step in each direction |
    | Remembers per weight | 1 number (momentum) | 2 numbers | 1 number (momentum) |
    | Extra work | none | very little | matrix multiplications |
    | Weight decay | either way | AdamW: outside the step | outside the step |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. Newton–Schulz: levelling without looking inside

    Finding $U$, $\\Sigma$ and $V$ at every step would be far too slow. Muon uses a short formula instead, repeated five times, that pushes every stretch towards 1.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Levels())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    With the tuned curve, five rounds lift every stretch above 0.002 to between 0.68 and 1.21. The textbook curve needs 15 rounds for that. But how can a formula reach the stretches without knowing them?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"X = U \Sigma V^\top", "The table. We never compute the right side."),
            (
                r"X X^\top = U \Sigma V^\top V \Sigma U^\top = U \Sigma^2 U^\top",
                "Multiply X by its flipped self: the two V's cancel.",
            ),
            (
                r"X X^\top X = U \Sigma^2 U^\top U \Sigma V^\top = U \Sigma^3 V^\top",
                "Once more: the U's cancel. Only the stretches were cubed.",
            ),
            (r"(X X^\top)^2 X = U \Sigma^5 V^\top", "The same again gives fifth powers."),
            (
                r"\begin{aligned} & aX + b\,XX^\top X + c\,(XX^\top)^2 X \\ & = U\,(a\Sigma + b\Sigma^3 + c\Sigma^5)\,V^\top \end{aligned}",
                "So this mix applies one curve to every stretch, and leaves the directions alone.",
            ),
            (
                r"\sigma \to 3.4445\,\sigma - 4.775\,\sigma^3 + 2.0315\,\sigma^5",
                "Muon's curve. For a small σ, only the first term counts: 3.4 times larger per round.",
            ),
        ],
        height=190,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    These are only matrix multiplications, which graphics cards do best. [Jordan](https://kellerjordan.github.io/posts/muon/) estimates under 1% extra arithmetic in typical language model training.

    **Your turn.** This version forgets something, so large tables explode. Repair it, then click outside the box to test it.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def level(x):
            # x is a NumPy table; @ multiplies tables, x.T flips one
            for _ in range(5):
                xx = x @ x.T
                x = 3.4445 * x - 4.775 * xx @ x + 2.0315 * xx @ xx @ x
            return x
        """).strip(),
        language="python",
        min_height=150,
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _rng = np.random.default_rng(1)
    _cases = [
        ("a small table keeps working", 0.1 * np.eye(3)),
        ("a large table is levelled", 50 * _rng.normal(size=(3, 5))),
        ("a table of zeros stays zero", np.zeros((2, 2))),
    ]
    try:
        with np.errstate(all="ignore"):
            _out = [
                np.asarray(o, dtype=float)
                for o in run_reader_code(editor.value, "level", [(x.copy(),) for _, x in _cases])
            ]
        _lines, _good = [], True
        for (_name, _x), _y in zip(_cases, _out):
            if _y.shape != _x.shape or not np.isfinite(_y).all():
                _ok, _seen = (
                    False,
                    "numbers that are not finite"
                    if _y.shape == _x.shape
                    else "a table of another shape",
                )
            else:
                _s = np.linalg.svd(_y, compute_uv=False)
                _ok = (
                    bool(abs(_y).max() < 1e-6)
                    if not _x.any()
                    else bool(_s.min() > 0.6 and _s.max() < 1.3)
                )
                _seen = "stretches " + ", ".join(f"{v:.2f}" for v in _s)
            _good &= _ok
            _lines.append(f"- {'✓' if _ok else '✗'} {_name}: {_seen}")
        _text = ("**All right: this is the heart of Muon.**\n\n" if _good else "") + "\n".join(
            _lines
        )
        _kind = "success" if _good else "warn"
    except Exception as _error:  # noqa: BLE001
        _text, _kind = f"`{type(_error).__name__}: {_error}`", "danger"
    mo.callout(mo.md(_text), kind=_kind)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Hint": mo.md(
                "Drag a dot in the picture above past 1. What does Muon do first? Mind the table of zeros."
            ),
            "Solution": mo.md(
                "Add `x = x / (np.linalg.norm(x) + 1e-7)` before the loop. This size (the root of the sum of squares) is never smaller than the largest stretch, so all stretches start at 1 or below."
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. What levelling buys: rare facts

    One small layer must learn 12 facts, such as *country → capital*. Bar height shows how well each fact is known.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Race())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So Muon isn't magic: it helps when steps must stay small and the gradient is lopsided. Large networks seem to be such a case. [Wang et al.](https://arxiv.org/abs/2509.26030) also find that Muon learns rare items better than Adam, mostly in the tables that store facts.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. Each layer gets its own treatment

    Levelling makes sense where a table acts as a machine, so real recipes combine Muon with AdamW. Click the parts of a transformer.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Layers())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Why does a levelled step need a size that depends on the shape? The factor comes from [Moonlight](https://arxiv.org/abs/2502.16982), which lets Muon and AdamW share one learning rate.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"S = U V^\top, \quad A \text{ rows}, \; B \text{ columns}",
                "A levelled step with every stretch equal to 1.",
            ),
            (
                r"\sum_{ij} S_{ij}^2 = \sigma_1^2 + \sigma_2^2 + \dots",
                "Turning changes no lengths, so the squares add up to those of the stretches.",
            ),
            (r"\dots = \min(A, B)", "There are min(A, B) stretches, and each is 1."),
            (
                r"\text{typical } S_{ij} = \sqrt{\frac{\min(A,B)}{A\,B}} = \frac{1}{\sqrt{\max(A,B)}}",
                "Divide by the number of entries, then take the root.",
            ),
            (
                r"0.2\,\sqrt{\max(A,B)}\; S",
                "This makes the typical change 0.2 for every shape, about what AdamW's steps show in practice.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Attention, problem 1: loud and quiet heads

    Query, Key and Value tables hold several heads on top of each other. Should Muon level them together, or one by one?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Heads())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [GLM-5](https://arxiv.org/abs/2602.15763) calls this **Muon Split**. For its compressed attention, it raised the score on a coding test from 33.5 to 36.7, and kept attention scores stable without clipping.

    ### Attention, problem 2: exploding scores

    A score is a query times a key, so when both tables double, it grows fourfold. The makers of [Kimi K2](https://arxiv.org/abs/2507.20534) saw this more often with Muon than with AdamW, and added **QK-Clip**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Clip())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Why the square root? $\left(\sqrt{\gamma}\,q\right) \cdot \left(\sqrt{\gamma}\,k\right) = \gamma\,(q \cdot k)$, so with $\gamma = \text{limit} / \text{largest score}$ the largest score lands on the limit. Kimi K2 used a limit of 100 and clipped each head alone.

    | Other layers | What people do |
    | :--- | :--- |
    | Image filters (convolutions) | flatten each filter into one row, then use Muon |
    | Expert layers (MoE) | each expert's tables are levelled alone |
    | Norms, biases, single numbers | AdamW: there is no table |
    | Word table and output | AdamW; [PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html) recommends this too |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Which layers profit? A small test

    I trained a tiny language model (2 layers, 4 heads) on Shakespeare for 400 steps, giving Muon only to some tables. Lower is better.
    """)
    return


@app.cell(hide_code=True)
def _():
    _table = pd.DataFrame(TINY, columns=["who", "loss", "low", "high", "kind"])
    _base = alt.Chart(_table).encode(
        y=alt.Y("who:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelFontSize=12))
    )
    _x = alt.X(
        "loss:Q", title="error on unseen text (loss)", scale=alt.Scale(zero=False, nice=True)
    )
    _color = alt.Color(
        "kind:N",
        scale=alt.Scale(domain=["AdamW", "Muon"], range=["#c79200", "#2f7fe0"]),
        legend=None,
    )
    mo.ui.altair_chart(
        (
            _base.mark_rule(strokeWidth=2).encode(
                x=alt.X("low:Q", scale=alt.Scale(zero=False)), x2="high:Q", color=_color
            )
            + _base.mark_circle(size=130, opacity=1).encode(
                x=_x,
                color=_color,
                tooltip=[
                    alt.Tooltip("who:N", title="Muon for"),
                    alt.Tooltip("loss:Q", format=".3f"),
                    alt.Tooltip("low:Q", format=".3f"),
                    alt.Tooltip("high:Q", format=".3f"),
                ],
            )
            + _base.mark_text(align="left", dx=12, dy=-9, fontSize=12, color="#8a8f98").encode(
                x=_x, text=alt.Text("loss:Q", format=".2f")
            )
        ).properties(width=430, height=270),
        chart_selection=False,
        legend_selection=False,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Dots are averages of 3 runs, lines show the lowest and highest. AdamW and Muon each got the best of 4 learning rates; the partial versions reuse those.

    - **The MLP gains most,** then Value and Output, and the gains add up. For Query and Key alone, the gain is too small to be sure.
    - **Splitting heads changed nothing here.** These tables are square, so all heads already got full steps.
    - **Levelling the word tables too** made no clear difference in this tiny model. Don't read much into one small test.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Putting it together: one Muon step

    Walk through the code line by line. The table is coloured by value (green is positive, purple negative), and the bars show its stretches.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(OneStep())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 6. The newest research

    Moonlight's test is the best-known one: Muon reached AdamW's quality with about **52% of the computing work**. Results below are the authors' own, and their tests differ, so they can't be ranked.

    | Question | Idea | Reported result |
    | :--- | :--- | :--- |
    | Are all rows equal afterwards? | [NorMuon](https://arxiv.org/abs/2510.05491) (2025) scales each row by its history; [Muon+](https://arxiv.org/abs/2602.21545) (2026) adds one normalization | NorMuon: 11% more efficient than Muon |
    | Can Adam help Muon? | [Muon²](https://arxiv.org/abs/2604.09967) (2026) applies Adam's division before levelling | 40% fewer Newton–Schulz rounds |
    | Is there a better curve? | [Polar Express](https://arxiv.org/abs/2505.16932) (2025) uses a new best curve in each round | slightly lower loss than fixed curves |
    | Tables spread over many computers? | [MuonBP](https://arxiv.org/abs/2510.16981) (2025) mostly levels the parts, sometimes the whole | 8% more throughput |
    | What about uneven inputs? | [Newton-Muon](https://arxiv.org/abs/2604.01472) (2026) also corrects for the layer's inputs | 6% fewer steps |
    | Do steps shrink as weights grow? | [Angle-Scheduled Muon](https://arxiv.org/abs/2612.34357) (2026) sets the step as a share of the weights' size | better than Muon on text and images |
    | Large batches? | [Essential AI](https://arxiv.org/abs/2505.02222) (2025) | wastes less data than AdamW |
    | Beyond pretraining? | [Muon in reinforcement learning](https://arxiv.org/abs/2607.16169) (2026) | the gain in late success vanished once step sizes matched AdamW's |

    **So should you replace AdamW?** For the hidden tables of a network trained from scratch, Muon is worth testing. For small fine-tuning jobs the evidence is thin, and AdamW is simpler. Tune both, or the comparison means little.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Take it with you

    `muon.py` holds the optimizer with per-head levelling, the split into Muon and AdamW, and QK-Clip. On random tables its steps match PyTorch's own `torch.optim.Muon`, apart from rounding.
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
    import torch
    from muon import Muon, split_parameters

    # Checks names for "embed" and "head": adapt this to your model.
    hidden, rest = split_parameters(model)
    optimizers = [
        Muon(hidden, lr=1e-3, weight_decay=0.1),
        torch.optim.AdamW(rest, lr=1e-3, weight_decay=0.1),
    ]

    loss = model(inputs, targets)
    loss.backward()
    for optimizer in optimizers:
        optimizer.step()
        optimizer.zero_grad()
    ```
                    """),
                    "The optimizer": mo.md(
                        f"```python\n{part('def level', 'def split_parameters')}\n```"
                    ),
                    "Splitting and clipping": mo.md(
                        f"```python\n{part('def split_parameters', None)}\n```"
                    ),
                    "PyTorch's own": mo.md("""
    ```python
    # In PyTorch since version 2.9. It takes tables only, so split the parameters first.
    optimizer = torch.optim.Muon(
        hidden,
        lr=1e-3,
        weight_decay=0.1,
        momentum=0.95,
        adjust_lr_fn="match_rms_adamw",  # the 0.2 * sqrt(max(rows, columns)) factor
    )
    ```
                    """),
                }
            ),
            mo.download(MUON.encode(), filename="muon.py", label="Download muon.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Check yourself

    Drag each cure to its problem.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What repairs it?",
            left=[
                "Loud weights hardly shrink under decay",
                "Finding U and V at every step is too slow",
                "The curve explodes for large tables",
                "Large tables get tiny changes",
                "Quiet heads starve in a tall table",
                "Attention scores keep growing",
            ],
            right=[
                "Five rounds of Newton–Schulz",
                "QK-Clip",
                "Decay outside the step, as in AdamW",
                "Level each head alone",
                "Multiply by √max(rows, columns)",
                "Divide by the table's size first",
            ],
            correct_matches={0: 2, 1: 0, 2: 5, 3: 4, 4: 3, 5: 1},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** how Muon is spread over many computers, its ancestor Shampoo, and proofs that training converges. Start with [Keller Jordan's post](https://kellerjordan.github.io/posts/muon/), which introduced Muon.
    """)
    return


if __name__ == "__main__":
    app.run()
