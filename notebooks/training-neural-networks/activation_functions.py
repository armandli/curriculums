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
# title = "Activation functions, from ReLU to SwiGLU"
# summary = "Bend a line with ReLU, send learning through 30 layers, revive a dead neuron, turn a switch into a gate, and explore the shape of every common activation function."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Activation functions")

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

    # One meaning per colour, everywhere: blue = an activation's output, gold = its slope and the
    # learning signal, pink = a gate, grey = the target or plain ReLU for comparison, purple = what
    # you drag, orange = output below 0 (maps only), green = good, red = broken.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { act: "#2f7fe0", slope: "#c79200", gate: "#d6478f", minus: "#d9730d", old: "#8a8f98", now: "#a44bb3", good: "#15a88a", bad: "#e0442e" };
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
    // Draw y = f(x) from lo to hi.
    const curve = (g, f, X, Y, lo, hi, color, w = 3, more = {}, n = 240) => g.append(make("polyline", { points: path(Array.from({ length: n + 1 }, (_, i) => { const x = lo + (hi - lo) * i / n; return [X(x), Y(f(x))]; })), fill: "none", stroke: color, "stroke-width": w, ...more }));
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

    ACTS = r"""
    // Every activation as [f, slope]. Slopes are written out, not estimated.
    const sig = x => x < -700 ? 0 : 1 / (1 + Math.exp(-x)), sech2 = x => 1 - Math.tanh(x) ** 2, soft = x => Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)));
    const bell = x => Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI);
    const Phi = x => { if (x < 0) return 1 - Phi(-x); const t = 1 / (1 + .2316419 * x); return 1 - bell(x) * t * (.31938153 + t * (-.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); };
    const AL = 1.6732632, LA = 1.0507010;
    const ACT = {
      line: [x => x, () => 1], step: [x => +(x > 0), () => 0], relu: [x => Math.max(0, x), x => +(x > 0)],
      sigmoid: [sig, x => sig(x) * (1 - sig(x))], tanh: [Math.tanh, sech2], softsign: [x => x / (1 + Math.abs(x)), x => 1 / (1 + Math.abs(x)) ** 2],
      hardsigmoid: [x => clamp(x / 6 + .5, 0, 1), x => Math.abs(x) < 3 ? 1 / 6 : 0], hardtanh: [x => clamp(x, -1, 1), x => +(Math.abs(x) < 1)], logsigmoid: [x => -soft(-x), x => sig(-x)],
      relu6: [x => clamp(x, 0, 6), x => +(x > 0 && x < 6)], leaky: [x => x > 0 ? x : .01 * x, x => x > 0 ? 1 : .01], prelu: [x => x > 0 ? x : .25 * x, x => x > 0 ? 1 : .25], rrelu: [x => x > 0 ? x : 11 / 48 * x, x => x > 0 ? 1 : 11 / 48],
      threshold: [x => x > 1 ? x : 0, x => +(x > 1)], elu: [x => x > 0 ? x : Math.expm1(x), x => x > 0 ? 1 : Math.exp(x)], celu: [x => x > 0 ? x : 2 * Math.expm1(x / 2), x => x > 0 ? 1 : Math.exp(x / 2)], selu: [x => LA * (x > 0 ? x : AL * Math.expm1(x)), x => LA * (x > 0 ? 1 : AL * Math.exp(x))],
      softplus: [soft, sig], gelu: [x => x * Phi(x), x => Phi(x) + x * bell(x)], silu: [x => x * sig(x), x => sig(x) * (1 + x * (1 - sig(x)))], mish: [x => x * Math.tanh(soft(x)), x => Math.tanh(soft(x)) + x * sech2(soft(x)) * sig(x)],
      hardswish: [x => x * clamp(x / 6 + .5, 0, 1), x => x <= -3 ? 0 : x >= 3 ? 1 : x / 3 + .5], relu2: [x => Math.max(0, x) ** 2, x => 2 * Math.max(0, x)], starrelu: [x => .8944 * Math.max(0, x) ** 2 - .4472, x => 1.7888 * Math.max(0, x)],
      hardshrink: [x => Math.abs(x) > .5 ? x : 0, x => +(Math.abs(x) > .5)], softshrink: [x => Math.sign(x) * Math.max(0, Math.abs(x) - .5), x => +(Math.abs(x) > .5)], tanhshrink: [x => x - Math.tanh(x), x => Math.tanh(x) ** 2],
      sine: [Math.sin, Math.cos], snake: [x => x + Math.sin(x) ** 2, x => 1 + Math.sin(2 * x)], gauss: [x => Math.exp(-x * x), x => -2 * x * Math.exp(-x * x)],
    };
    """

    NET = r"""
    // A small network from position to height, trained with Adam on 48 points. Weights: spread gain/sqrt(inputs).
    const HILL = x => .55 * Math.sin(3.1 * x) + .35 * Math.sin(7.3 * x + .8), STEP = x => x < -.35 ? -.5 : x < .3 ? .6 : -.1;
    const XS = Array.from({ length: 48 }, (_, i) => -1 + 2 * i / 47);
    const grow = (act, depth, seed, W = 16) => { const r = rng(seed), S = [1, ...Array(depth).fill(W), 1], L = [];
      for (let l = 0; l < S.length - 1; l++) { const n = S[l], m = S[l + 1], g = l === S.length - 2 ? 1 : Math.SQRT2; L.push({ n, m, w: Float64Array.from({ length: n * m }, () => g * r.n() / Math.sqrt(n)), b: Float64Array.from({ length: m }, () => l === 0 ? 1.4 * (2 * r.u() - 1) : 0) }); }
      return { act, L, t: 0, mo: L.map(l => [l.w, l.b].map(p => [new Float64Array(p.length), new Float64Array(p.length)])) }; };
    const pass = (net, x) => { const [f] = ACT[net.act], Z = [], A = [[x]]; net.L.forEach((l, k) => { const a = A[k], z = new Float64Array(l.m); for (let i = 0; i < l.m; i++) { let s = l.b[i]; for (let j = 0; j < l.n; j++) s += l.w[i * l.n + j] * a[j]; z[i] = s; } Z.push(z); A.push(k < net.L.length - 1 ? z.map(f) : z); }); return [Z, A]; };
    const teach = (net, goal, lr = .01) => { const d = ACT[net.act][1], G = net.L.map(l => [new Float64Array(l.w.length), new Float64Array(l.m)]); let loss = 0;
      for (const x of XS) { const [Z, A] = pass(net, x), e = A[A.length - 1][0] - goal(x); loss += e * e / XS.length; let back = [2 * e / XS.length];
        for (let k = net.L.length - 1; k >= 0; k--) { const l = net.L[k], a = A[k], next = new Float64Array(l.n); for (let i = 0; i < l.m; i++) { const g = back[i] * (k < net.L.length - 1 ? d(Z[k][i]) : 1); G[k][1][i] += g; for (let j = 0; j < l.n; j++) { G[k][0][i * l.n + j] += g * a[j]; next[j] += g * l.w[i * l.n + j]; } } back = next; } }
      net.t++; net.L.forEach((l, k) => [l.w, l.b].forEach((p, q) => { const [m, v] = net.mo[k][q], g = G[k][q]; for (let i = 0; i < p.length; i++) { m[i] = .9 * m[i] + .1 * g[i]; v[i] = .999 * v[i] + .001 * g[i] * g[i]; p[i] -= lr * m[i] / (1 - .9 ** net.t) / (Math.sqrt(v[i] / (1 - .999 ** net.t)) + 1e-8); } })); return loss; };
    """

    # Error on unseen text of equally large language models (Shazeer 2020, table 1, 524,288 steps).
    GLU_SCORES = [
        ("ReLU", 1.677, "one mix of inputs"),
        ("GELU", 1.679, "one mix of inputs"),
        ("Swish (SiLU)", 1.683, "one mix of inputs"),
        ("GLU", 1.663, "separate gate"),
        ("Bilinear", 1.648, "separate gate"),
        ("ReGLU", 1.645, "separate gate"),
        ("SwiGLU", 1.636, "separate gate"),
        ("GEGLU", 1.633, "separate gate"),
    ]

    # The race below, run with seeds 1 to 5: hidden layers, middle, best and worst miss.
    RACES = [
        ("Sigmoid", 2, 0.077, 0.037, 0.0991),
        ("Tanh", 2, 0.025, 0.0106, 0.0345),
        ("ReLU", 2, 0.0325, 0.0201, 0.0345),
        ("Leaky ReLU", 2, 0.0325, 0.0178, 0.034),
        ("ELU", 2, 0.0399, 0.0383, 0.0724),
        ("GELU", 2, 0.0236, 0.0156, 0.0283),
        ("SiLU", 2, 0.0275, 0.0205, 0.0325),
        ("Sigmoid", 12, 0.2428, 0.2322, 0.2621),
        ("Tanh", 12, 0.0044, 0.0013, 0.0115),
        ("ReLU", 12, 0.0088, 0.003, 0.0162),
        ("Leaky ReLU", 12, 0.0028, 0.0008, 0.0047),
        ("ELU", 12, 0.0035, 0.0013, 0.0037),
        ("GELU", 12, 0.0026, 0.0013, 0.0077),
        ("SiLU", 12, 0.0043, 0.0016, 0.0124),
    ]

    CODE = r'''
    """The activation functions that matter most, and a gated layer. Needs PyTorch."""

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    ACTIVATIONS = {
        "relu": lambda x: x.clamp(min=0),
        "leaky_relu": lambda x: torch.where(x > 0, x, 0.01 * x),
        "elu": lambda x: torch.where(x >= 0, x, torch.expm1(x.clamp(max=0))),
        "gelu": lambda x: x * torch.special.ndtr(x),  # ndtr: the bell curve's share below x
        "silu": lambda x: x * torch.sigmoid(x),
        "relu2": lambda x: x.clamp(min=0).square(),
        "softplus": lambda x: torch.logaddexp(x, torch.zeros_like(x)),
    }


    class FeedForward(nn.Module):
        """The usual two-table layer. hidden is often 4 * width."""

        def __init__(self, width, hidden, act=F.gelu):
            super().__init__()
            self.up = nn.Linear(width, hidden, bias=False)
            self.down = nn.Linear(hidden, width, bias=False)
            self.act = act

        def forward(self, x):
            return self.down(self.act(self.up(x)))


    class GatedFeedForward(nn.Module):
        """SwiGLU with act=F.silu, GEGLU with F.gelu, ReGLU with F.relu, GLU with torch.sigmoid."""

        def __init__(self, width, hidden, act=F.silu):
            super().__init__()
            hidden = round(hidden * 2 / 3)  # three tables instead of two: keep the size equal
            self.content = nn.Linear(width, hidden, bias=False)
            self.gate = nn.Linear(width, hidden, bias=False)
            self.down = nn.Linear(hidden, width, bias=False)
            self.act = act

        def forward(self, x):
            return self.down(self.content(x) * self.act(self.gate(x)))


    def start_for_relu(layer):
        """Starting weights of size sqrt(2 / inputs), so that signals keep their size through ReLU."""
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


    @torch.no_grad()
    def dead_share(activations):
        """Share of ReLU neurons (last dimension) that are 0 for every example in this batch."""
        return (activations.flatten(0, -2) <= 0).all(0).float().mean().item()
    '''
    CODE = dedent(CODE).strip() + "\n"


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
    """The lines of activations.py from one definition to another."""
    return CODE[CODE.index(start) : CODE.index(end) if end else None].strip()


@app.class_definition(hide_code=True)
class Bends(anywidget.AnyWidget):
    """Drag the corners of a track; every corner is one ReLU neuron."""

    _esm = (
        BASE
        + ACTS
        + NET
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 372" }), say = div("say"), set = (k, v) => { model.set(k, v); model.save_changes(); };
      const modes = [[true, "With ReLU"], [false, "Without: layers only"]].map(([v, t]) => { const b = button(t, () => set("relu", v)); bar.append(b); return [v, b]; }); box.append(bar, svg, say); el.append(box);
      const X = x => 370 + x * 330, Y = y => 125 - y * 95, still = make("g"), live = make("g"), hands = make("g"), lower = make("text", { x: 40, y: 262, class: "big" }); svg.append(still, live, hands);
      still.append(make("text", { x: 40, y: 14, class: "big" }, "The track to copy (grey) and the network's drawing (blue)"), make("line", { x1: 40, x2: 700, y1: Y(0), y2: Y(0), class: "grid" }), lower, make("line", { x1: 40, x2: 700, y1: 316, y2: 316, class: "grid" })); curve(still, HILL, X, Y, -1, 1, C.old, 7, { "stroke-opacity": .45 });
      const move = (i, x, y) => { const p = model.get("corners").map(q => [...q]), n = p.length; p[i][1] = clamp(y, -1.1, 1.1); if (i && i < n - 1) p[i][0] = clamp(x, p[i - 1][0] + .06, p[i + 1][0] - .06); set("corners", p); };
      const dots = model.get("corners").map((_, i) => { const c = make("circle", { r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": `Corner ${i + 1}` }); hands.append(c); follow(svg, c, (x, y) => move(i, (x - 370) / 330, (125 - y) / 95)); arrows(c, (dx, dy) => { const p = model.get("corners")[i]; move(i, p[0] + dx * .02, p[1] + dy * .02); }); return c; });
      const draw = () => { const P = model.get("corners"), on = model.get("relu"), S = P.slice(1).map((p, i) => (p[1] - P[i][1]) / (p[0] - P[i][0])), J = S.slice(1).map((s, i) => [P[i + 1][0], s - S[i]]), bend = x => on ? Math.max(0, x) : x, f = x => P[0][1] + S[0] * (x + 1) + J.reduce((s, [k, j]) => s + j * bend(x - k), 0);
        modes.forEach(([v, b]) => b.setAttribute("aria-pressed", v === on)); lower.textContent = on ? "What each neuron adds: nothing, then a slope" : "What each neuron adds: a straight line"; live.replaceChildren(); const cut = y => clamp(Y(y), 22, 236); live.append(make("polyline", { points: path(Array.from({ length: 401 }, (_, i) => { const x = -1 + i / 200; return [X(x), cut(f(x))]; })), fill: "none", stroke: C.act, "stroke-width": 3 })); dots.forEach((c, i) => { c.setAttribute("cx", X(P[i][0])); c.setAttribute("cy", Y(P[i][1])); });
        const top = Math.max(1, ...J.map(([k, j]) => Math.abs(j * (1 - k)))); J.forEach(([k, j]) => { live.append(make("polyline", { points: path([-1, k, 1].map(x => [X(x), 316 - 42 * j * bend(x - k) / top].map(v => clamp(v, -20, 760)))), fill: "none", stroke: C.act, "stroke-width": 2, "stroke-opacity": .75 }), make("line", { x1: X(k), x2: X(k), y1: Y(P.find(p => p[0] === k)[1]) + 12, y2: 316, stroke: C.now, "stroke-opacity": .35, "stroke-dasharray": "3 4" })); });
        const miss = Math.sqrt(XS.reduce((s, x) => s + (f(x) - HILL(x)) ** 2, 0) / XS.length); if (Math.abs(model.get("miss") - miss) > 1e-6) set("miss", miss);
        say.innerHTML = on ? `<b>${J.length} ReLU neurons, ${J.length} corners. Typical miss: ${miss.toFixed(3)}.</b> Each neuron is flat until its corner and then adds or removes slope. More neurons would mean more corners and a closer fit.` : "<b>Without ReLU, every neuron adds a straight line, and lines add up to a line.</b> Drag what you like: the drawing never bends."; };
      return listen(model, ["corners", "relu"], draw);
    } };
    """
    )
    _css = BASE_CSS
    corners = traitlets.List(
        [[-1, -0.1], [-0.6, -0.4], [-0.15, -0.1], [0.3, 0.3], [0.7, 0.2], [1, 0.4]]
    ).tag(sync=True)
    relu = traitlets.Bool(True).tag(sync=True)
    miss = traitlets.Float(-1.0).tag(sync=True)


@app.class_definition(hide_code=True)
class Relay(anywidget.AnyWidget):
    """The learning signal is multiplied by a slope at every layer."""

    _esm = (
        BASE
        + ACTS
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 250" }), say = div("say"), set = (k, v) => { model.set(k, v); model.save_changes(); };
      const btn = [["sigmoid", "Sigmoid"], ["tanh", "Tanh"], ["relu", "ReLU"]].map(([k, t]) => { const b = button(t, () => set("act", k)); bar.append(b); return [k, b]; }), [kn, show] = knobs(model, [["layers", "Layers", 1, 20, 1, v => v]]); box.append(bar, kn, svg, say); el.append(box);
      const X = x => 140 + x * 28, Y = y => 150 - y * 60, live = make("g"), dot = make("circle", { r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "input of the neuron" }); svg.append(make("text", { x: 20, y: 16, class: "big" }, "Drag the input"), make("line", { x1: 20, x2: 260, y1: Y(0), y2: Y(0), class: "axis" }), make("line", { x1: X(0), x2: X(0), y1: 30, y2: 215, class: "grid" }), make("text", { x: 300, y: 16, class: "big" }, "Learning signal left on the way back"), live, dot);
      const go = x => set("x", Math.round(clamp(x, -4, 4) * 20) / 20); follow(svg, dot, x => go((x - 140) / 28)); arrows(dot, dx => go(model.get("x") + dx * .1));
      const draw = () => { show(); const k = model.get("act"), [f, d] = ACT[k], x = model.get("x"), L = model.get("layers"), s = d(x); btn.forEach(([v, b]) => b.setAttribute("aria-pressed", v === k)); live.replaceChildren(); const clip = y => clamp(y, 26, 216); live.append(make("polyline", { points: path(Array.from({ length: 161 }, (_, i) => { const u = -4 + i / 20; return [X(u), Y(f(u))]; }).filter(p => p[1] > 26)), fill: "none", stroke: C.act, "stroke-width": 3 }));
        const y = f(x), h = 1.1; live.append(make("line", { x1: X(x - h), y1: clip(Y(y - h * s)), x2: X(x + h), y2: clip(Y(y + h * s)), stroke: C.slope, "stroke-width": 3 }), make("text", { x: 140, y: 238, "text-anchor": "middle", style: `fill:${C.slope};font-weight:700` }, `slope here: ${s.toFixed(3)}`)); dot.setAttribute("cx", X(x)); dot.setAttribute("cy", clip(Y(y)));
        const w = 420 / L; for (let i = 0; i < L; i++) { const v = s ** (i + 1), H = 165 * v; live.append(make("rect", { x: 300 + i * w, y: 200 - H, width: Math.min(60, w - 3), height: Math.max(1, H), rx: Math.min(4, w / 5), fill: C.slope })); } live.append(make("line", { x1: 300, x2: 720, y1: 200, y2: 200, class: "axis" }), make("text", { x: 300, y: 218 }, "last layer"), make("text", { x: 720, y: 218, "text-anchor": "end" }, L > 1 ? "first layer" : ""));
        const left = s ** L, n = left === 0 ? "nothing" : left > .001 ? (100 * left).toFixed(left > .1 ? 0 : 2) + "%" : `1 part in ${Math.round(1 / left).toLocaleString("en")}`; say.innerHTML = `<b>After ${L} layer${L > 1 ? "s" : ""}, ${left === 1 ? "all of the signal is" : n === "nothing" ? "nothing is" : n + " is"} left.</b> ` + (k === "relu" ? x > 0 ? "On the positive side ReLU's slope is exactly 1, so the signal passes untouched." : "On the flat side the slope is 0, and the signal stops at once. Section 3 is about this." : k === "sigmoid" ? "Even at its steepest point, in the middle, sigmoid passes only a quarter." : "Tanh passes everything in the middle but, like sigmoid, almost nothing at the ends."); };
      return listen(model, ["act", "x", "layers"], draw);
    } };
    """
    )
    _css = BASE_CSS
    act = traitlets.Unicode("sigmoid").tag(sync=True)
    x = traitlets.Float(1.0).tag(sync=True)
    layers = traitlets.Int(8).tag(sync=True)


@app.class_definition(hide_code=True)
class Deep(anywidget.AnyWidget):
    """Signal forwards and learning signal backwards through 30 random layers."""

    _esm = (
        BASE
        + ACTS
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), b2 = div("bar"), svg = make("svg", { viewBox: "0 0 740 270" }), say = div("say"), set = (k, v) => { model.set(k, v); model.save_changes(); };
      const names = [["sigmoid", "Sigmoid"], ["tanh", "Tanh"], ["relu", "ReLU"], ["selu", "SELU"], ["gelu", "GELU"], ["silu", "SiLU"], ["relu2", "ReLU²"]], btn = names.map(([k, t]) => { const b = button(t, () => set("act", k)); bar.append(b); return [k, b]; }), nb = button("Normalize every layer", () => set("norm", !model.get("norm"))), root = button("Set size to √2", () => set("gain", 1.41)); b2.append(nb, root);
      const [kn, show] = knobs(model, [["gain", "Size of the weights", .5, 3, .01, v => v.toFixed(2)]]); box.append(bar, b2, kn, svg, say); el.append(box);
      const W = 32, B = 16, D = 30, X = l => 70 + l * 20.5, Y = v => 128 - clamp(Math.log10(Math.max(v, 1e-30)), -9, 9) * 11.5, rms = H => Math.sqrt(H.reduce((s, h) => s + h.reduce((t, v) => t + v * v, 0), 0) / W / B);
      const run = () => { const r = rng(2), [f, d] = ACT[model.get("act")], g = model.get("gain"), nm = model.get("norm"); let H = Array.from({ length: B }, () => Float64Array.from({ length: W }, () => r.n())); const fw = [rms(H)], M = [];
        for (let l = 0; l < D; l++) { const w = Float64Array.from({ length: W * W }, () => g * r.n() / Math.sqrt(W)), size = H.map(h => nm ? Math.sqrt(h.reduce((s, v) => s + v * v, 0) / W) + 1e-12 : 1), U = H.map((h, b) => h.map(v => v / size[b])), Z = U.map(h => { const z = new Float64Array(W); for (let i = 0; i < W; i++) for (let j = 0; j < W; j++) z[i] += w[i * W + j] * h[j]; return z; }); M.push([w, size, U, Z]); H = Z.map(z => z.map(f)); fw.push(rms(H)); if (!(fw[l + 1] < 1e60)) return [fw, null]; }
        let G = H.map(h => h.map(() => r.n())); const bw = Array(D + 1); bw[D] = rms(G); for (let l = D - 1; l >= 0; l--) { const [w, size, U, Z] = M[l]; G = G.map((q, b) => { const o = new Float64Array(W); for (let i = 0; i < W; i++) { const e = q[i] * d(Z[b][i]); for (let j = 0; j < W; j++) o[j] += e * w[i * W + j]; } if (!nm) return o; const along = o.reduce((s, v, j) => s + v * U[b][j], 0) / W; return o.map((v, j) => (v - along * U[b][j]) / size[b]); }); bw[l] = rms(G); } return [fw, bw]; };
      const draw = () => { show(); const k = model.get("act"), nm = model.get("norm"); btn.forEach(([v, b]) => b.setAttribute("aria-pressed", v === k)); nb.setAttribute("aria-pressed", nm); const [fw, bw] = run(); svg.replaceChildren(make("rect", { x: 70, y: Y(10), width: 615, height: Y(.1) - Y(10), fill: C.good, "fill-opacity": .13 }), make("text", { x: 682, y: Y(10) - 5, "text-anchor": "end" }, "healthy: between 0.1 and 10"));
        [[1e8, "× 100 million"], [1e4, "× 10,000"], [1, "× 1"], [1e-4, "÷ 10,000"], [1e-8, "÷ 100 million"]].forEach(([v, t]) => svg.append(make("line", { x1: 70, x2: 685, y1: Y(v), y2: Y(v), class: "grid" }), make("text", { x: 72, y: Y(v) - 3 }, t))); [0, 10, 20, 30].forEach(l => svg.append(make("text", { x: X(l), y: 250, "text-anchor": "middle" }, l))); svg.append(make("text", { x: 377, y: 266, "text-anchor": "middle" }, "layer"));
        const put = (V, c, dash) => svg.append(make("polyline", { points: path(V.map((v, l) => [X(l), Y(v)]).filter(p => isFinite(p[1]))), fill: "none", stroke: c, "stroke-width": 3.5, "stroke-dasharray": dash })); if (bw) put(bw, C.slope, "8 5"); put(fw.filter(v => v < 1e60), C.act, "none"); svg.append(make("line", { x1: 70, x2: 96, y1: 10, y2: 10, stroke: C.act, "stroke-width": 3.5 }), make("text", { x: 102, y: 14 }, "signal, going forwards"), make("line", { x1: 280, x2: 306, y1: 10, y2: 10, stroke: C.slope, "stroke-width": 3.5, "stroke-dasharray": "8 5" }), make("text", { x: 312, y: 14 }, "learning signal, going backwards"));
        const a = fw[D], b = bw ? bw[0] : NaN, ok = v => v > .1 && v < 10, tell = v => !(v < 1e30) ? "blown up" : v >= 100 ? `about ${Number(v.toPrecision(1)).toLocaleString("en")} times too large` : v < .01 ? (v < 1e-9 ? "all but gone" : `about ${Number((1 / v).toPrecision(1)).toLocaleString("en")} times too small`) : ok(v) ? "healthy" : "drifting";
        say.innerHTML = `<b>After 30 layers the signal is ${bw ? tell(a) : "blown up"}; the learning signal that reaches layer 1 is ${bw ? tell(b) : "lost with it"}.</b> ` + (nm ? "Normalizing resets the size before every layer, so the forward signal can no longer run away." : k === "relu" ? ok(a) && ok(b) ? "This weight size keeps both lines level. The proof below shows why." : "Find the weight size that keeps both lines level. The proof below predicts it." : k === "selu" ? "SELU's two odd constants are chosen so that size 1 stays level by itself." : k === "relu2" ? "Squaring makes large values larger, layer after layer. Switch normalization on." : k === "sigmoid" ? "Sigmoid's signal looks fine, but its slope of at most ¼ starves the early layers." : k === "tanh" ? "Tanh squashes the forward signal, yet large weights still upset the learning signal." : "Small signals land where this curve's slope is only about ½, so they fade. Normalization cures that."); };
      return listen(model, ["act", "gain", "norm"], draw);
    } };
    """
    )
    _css = BASE_CSS
    act = traitlets.Unicode("relu").tag(sync=True)
    gain = traitlets.Float(1.0).tag(sync=True)
    norm = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Dead(anywidget.AnyWidget):
    """One neuron, twelve inputs. Push it off the data and try to train it back."""

    _esm = (
        BASE
        + ACTS
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), b2 = div("bar"), svg = make("svg", { viewBox: "0 0 740 304" }), say = div("say"), set = (k, v) => { model.set(k, v); model.save_changes(); }; let stop = null, steps = 0; const halt = () => { if (stop) stop(); stop = null; };
      const btn = [["relu", "ReLU"], ["leaky", "Leaky ReLU"], ["prelu", "PReLU, a = 0.25"], ["elu", "ELU"], ["softplus", "Softplus"], ["gelu", "GELU"]].map(([k, t]) => { const b = button(t, () => { halt(); steps = 0; set("act", k); draw(); }); bar.append(b); return [k, b]; });
      const XS = Array.from({ length: 12 }, (_, i) => -.92 + i * .168), goal = x => Math.max(0, 1.1 * x + .35); let w = 1.1;
      const learn = () => { const [f, d] = ACT[model.get("act")]; let b = model.get("shift"); for (let r = 0; r < 5; r++) { let gw = 0, gb = 0; XS.forEach(x => { const z = w * x + b, e = 2 * (f(z) - goal(x)) * d(z) / 12; gw += e * x; gb += e; }); w -= .15 * gw; b -= .15 * gb; steps++; } set("shift", b); };
      const go = button("▶ Train", () => { if (stop) { halt(); draw(); return; } steps = 0; stop = loop(() => { learn(); if (steps >= 1000) { halt(); draw(); return false; } }, 25); draw(); }), kick = button("Knock it off the data", () => { halt(); w = 1.1; steps = 0; set("shift", -1.6); draw(); }); b2.append(go, kick); box.append(bar, b2, svg, say); el.append(box);
      const X = x => 370 + x * 330, Y = y => 220 - y * 112, live = make("g"), dot = make("circle", { r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "shift of the neuron" }); svg.append(make("text", { x: 40, y: 16, class: "big" }, "Grey rings: what the neuron should say. Drag its purple corner."), make("line", { x1: 40, x2: 700, y1: Y(0), y2: Y(0), class: "axis" }), live, dot);
      const shift = c => { halt(); steps = 0; set("shift", Math.round(-w * clamp(c, -1.05, 1.6) * 100) / 100); }, corner = () => Math.abs(w) < .05 ? 1 : -model.get("shift") / w; follow(svg, dot, x => shift((x - 370) / 330)); arrows(dot, dx => shift(corner() + dx * .03));
      const draw = () => { const k = model.get("act"), [f, d] = ACT[k], b = model.get("shift"); btn.forEach(([v, e]) => e.setAttribute("aria-pressed", v === k)); go.textContent = stop ? "❚❚ Pause" : "▶ Train"; live.replaceChildren(); live.append(make("polyline", { points: path(Array.from({ length: 141 }, (_, i) => { const x = -1 + i / 70; return [X(x), clamp(Y(f(w * x + b)), 26, 285)]; })), fill: "none", stroke: C.act, "stroke-width": 3 }));
        let total = 0, miss = 0; XS.forEach(x => { const z = w * x + b, s = Math.abs(d(z)); total += s / 12; miss += (f(z) - goal(x)) ** 2 / 12; live.append(make("circle", { cx: X(x), cy: Y(goal(x)), r: 7, fill: "none", stroke: C.old, "stroke-width": 2 }), make("circle", { cx: X(x), cy: clamp(Y(f(z)), 26, 285), r: 5, fill: s === 0 ? C.bad : C.act }), make("rect", { x: X(x) - 9, y: 258, width: 18, height: Math.max(1.5, 26 * Math.min(1, s)), fill: s === 0 ? C.bad : C.slope })); }); live.append(make("text", { x: 40, y: 300 }, "slope at each input"));
        const c = clamp(corner(), -1.05, 1.08); dot.setAttribute("cx", X(c)); dot.setAttribute("cy", clamp(Y(f(0)), 26, 285)); miss = Math.sqrt(miss);
        say.innerHTML = `<b>${steps ? `Step ${steps}. ` : ""}Typical miss: ${miss.toFixed(2)}.</b> ` + (total === 0 ? "<b>Dead.</b> Every input lands on the flat side, so every slope is 0 and training changes nothing, ever." : miss < .06 ? "The neuron does its job." : steps >= 1000 ? (k === "leaky" ? "It moved, but a slope of 0.01 makes the way back slow." : k === "gelu" ? "It didn't come back. Far to the left GELU is almost flat too, and even slopes slightly the wrong way." : "This is as close as it gets with this shape.") : steps ? "Every input has some slope, so the neuron can feel which way to go." : "Press Train, then try another activation from the same place."); };
      const off = listen(model, ["shift", "act"], draw); return () => { halt(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    act = traitlets.Unicode("relu").tag(sync=True)
    shift = traitlets.Float(-1.6).tag(sync=True)


@app.class_definition(hide_code=True)
class Gate(anywidget.AnyWidget):
    """Input times gate gives the activation."""

    _esm = (
        BASE
        + ACTS
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 258" }), say = div("say"), set = (k, v) => { model.set(k, v); model.save_changes(); };
      const G = { relu: ["Switch: ReLU", x => +(x > 0), "A hard switch: closed below 0, open above. It ignores how close to 0 the input was."], silu: ["Sigmoid: SiLU", x => sig(model.get("beta") * x), "A soft switch. Inputs just below 0 still get through a little, with a slope that training can use."], gelu: ["Bell curve share: GELU", Phi, "The gate is the share of a bell curve that lies below x: how large is this input compared with the usual ones?"], mish: ["tanh(softplus): Mish", x => Math.tanh(soft(x)), "Nearly the same shape again. The dip below 0 is a bit deeper."], relu2: ["The input itself: ReLU²", x => Math.max(0, x), "The gate opens wider for larger inputs, without a limit. Strong signals are amplified, and inputs below 0 still give exactly 0."] };
      const btn = Object.entries(G).map(([k, v]) => { const b = button(v[0], () => set("kind", k)); bar.append(b); return [k, b]; }), [kn, show] = knobs(model, [["beta", "Sharpness β (SiLU)", 0, 10, .1, v => v.toFixed(1)]]); box.append(bar, kn, svg, say); el.append(box);
      const O = [115, 365, 615], X = x => x * 27, Y = y => 160 - y * 27, still = make("g"), live = make("g"), dot = make("circle", { r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "input x" }); svg.append(still, live, dot);
      ["the input x", "the gate", "the output"].forEach((t, i) => still.append(make("text", { x: O[i], y: 18, "text-anchor": "middle", class: "big" }, t), make("line", { x1: O[i] - 108, x2: O[i] + 108, y1: Y(0), y2: Y(0), class: "axis" }), make("line", { x1: O[i], x2: O[i], y1: 40, y2: 225, class: "grid" }), make("line", { x1: O[i] - 108, x2: O[i] + 108, y1: Y(1), y2: Y(1), class: "grid" }))); ["×", "="].forEach((t, i) => still.append(make("text", { x: 240 + 250 * i, y: 166, "text-anchor": "middle", style: "font-size:26px;font-weight:700" }, t)));
      const go = x => set("x", Math.round(clamp(x, -4, 4) * 20) / 20); follow(svg, dot, x => go((x - O[0]) / 27)); arrows(dot, dx => go(model.get("x") + dx * .1));
      const draw = () => { show(); const k = model.get("kind"), g = G[k][1], x = model.get("x"), F = [u => u, g, u => u * g(u)], colors = [C.old, C.gate, C.act]; btn.forEach(([v, b]) => b.setAttribute("aria-pressed", v === k)); live.replaceChildren();
        F.forEach((f, i) => { live.append(make("polyline", { points: path(Array.from({ length: 401 }, (_, n) => -4 + n / 50).filter(u => Math.abs(f(u)) <= 4.2).map(u => [O[i] + X(u), Y(f(u))])), fill: "none", stroke: colors[i], "stroke-width": 3 })); const y = clamp(f(x), -4, 4.4); live.append(make("line", { x1: O[i] + X(x), x2: O[i] + X(x), y1: Y(0), y2: Y(y), stroke: C.now, "stroke-width": 2 }), make("circle", { cx: O[i] + X(x), cy: Y(y), r: 5, fill: C.now }), make("text", { x: O[i], y: 250, "text-anchor": "middle", class: "big" }, f(x).toFixed(2).replace("-", "−"))); });
        curve(live, u => clamp(Math.max(0, u), -4, 4.4), u => O[2] + X(u), Y, -4, 4, C.old, 1.5, { "stroke-dasharray": "4 4" }); dot.setAttribute("cx", O[0] + X(x)); dot.setAttribute("cy", Y(x)); const B = model.get("beta");
        say.innerHTML = `<b>${G[k][2]}</b> ` + (k === "silu" ? B === 0 ? "At β = 0 the gate is stuck at ½, and the output is the straight line x/2." : B > 6 ? "At this sharpness it is practically ReLU (dashed)." : "The standard SiLU has β = 1. Slide β to travel from a line to ReLU." : "Dashed: ReLU."); };
      return listen(model, ["kind", "beta", "x"], draw);
    } };
    """
    )
    _css = BASE_CSS
    kind = traitlets.Unicode("silu").tag(sync=True)
    beta = traitlets.Float(1.0).tag(sync=True)
    x = traitlets.Float(-1.0).tag(sync=True)


@app.class_definition(hide_code=True)
class Glu(anywidget.AnyWidget):
    """A neuron with its own gate direction, seen from above."""

    _esm = (
        BASE
        + ACTS
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"), set = (k, v) => { model.set(k, v); model.save_changes(); };
      const K = { plain: ["Ordinary neuron (SiLU)"], bilinear: ["Bilinear", x => x], glu: ["GLU", sig], reglu: ["ReGLU", x => Math.max(0, x)], geglu: ["GEGLU", ACT.gelu[0]], swiglu: ["SwiGLU", ACT.silu[0]] }, btn = Object.entries(K).map(([k, v]) => { const b = button(v[0], () => set("kind", k)); bar.append(b); return [k, b]; }); box.append(bar, svg, say); el.append(box);
      const N = 40, S = 7, X0 = 30, Y0 = 34, U = 50, O = [X0 + N * S / 2, Y0 + N * S / 2], cells = make("g"), hands = make("g"), side = make("g"); svg.append(make("text", { x: X0, y: 20, class: "big" }, "Output for every pair of inputs"), cells, hands, side); const R = Array.from({ length: N * N }, (_, i) => { const r = make("rect", { x: X0 + i % N * S, y: Y0 + Math.floor(i / N) * S, width: S + .3, height: S + .3 }); cells.append(r); return r; });
      const A = make("g"), knob = ["content", "gate"].map(k => { const c = make("circle", { r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": `${k} direction` }), put = (x, y) => set(k, [clamp(x, -2.2, 2.2), clamp(y, -2.2, 2.2)].map(v => Math.round(v * 50) / 50)); follow(svg, c, (x, y) => put((x - O[0]) / U, (O[1] - y) / U)); arrows(c, (dx, dy) => { const v = model.get(k); put(v[0] + dx * .1, v[1] + dy * .1); }); return c; }); hands.append(A, ...knob);
      const draw = () => { const k = model.get("kind"), c = model.get("content"), g = model.get("gate"), plain = k === "plain", f = (x, y) => { const a = c[0] * x + c[1] * y; return plain ? ACT.silu[0](a) : a * K[k][1](g[0] * x + g[1] * y); }; btn.forEach(([v, b]) => b.setAttribute("aria-pressed", v === k));
        const V = R.map((_, i) => f(((i % N) - N / 2 + .5) * S / U, (N / 2 - .5 - Math.floor(i / N)) * S / U)), top = Math.max(1e-9, ...V.map(Math.abs)); R.forEach((r, i) => { r.setAttribute("fill", V[i] >= 0 ? C.act : C.minus); r.setAttribute("fill-opacity", Math.min(1, Math.sqrt(Math.abs(V[i]) / top)).toFixed(2)); });
        A.replaceChildren(); [[c, "content"], [g, "gate"]].forEach(([v, t], i) => { const off = i && plain, x = O[0] + v[0] * U, y = O[1] - v[1] * U; knob[i].style.display = off ? "none" : ""; if (off) return; arrow(A, O[0], O[1], x, y, C.now, 3); A.append(make("text", { x: clamp(x + (v[0] >= 0 ? 13 : -13), 60, 265), y: y + (Math.abs(v[0]) < .4 ? (v[1] > 0 ? -14 : 24) : 4), "text-anchor": v[0] >= 0 ? "start" : "end", class: "big halo" }, t)); knob[i].setAttribute("cx", x); knob[i].setAttribute("cy", y); });
        side.replaceChildren(); const T = 390; side.append(make("rect", { x: T, y: 34, width: 14, height: 14, rx: 3, fill: C.act }), make("text", { x: T + 20, y: 46 }, "output above 0"), make("rect", { x: T + 130, y: 34, width: 14, height: 14, rx: 3, fill: C.minus }), make("text", { x: T + 150, y: 46 }, "below 0"), make("text", { x: T, y: 86, class: "big" }, plain ? "output = SiLU(content)" : `output = content × ${{ bilinear: "gate", glu: "sigmoid(gate)", reglu: "ReLU(gate)", geglu: "GELU(gate)", swiglu: "SiLU(gate)" }[k]}`), make("text", { x: T, y: 118 }, "Along the dashed line, halfway between the arrows:")); const unit = v => v.map(p => p / (Math.hypot(...v) || 1)), half = unit(c).map((v, i) => v + unit(g)[i]), u = unit(plain || Math.hypot(...half) < .05 ? c : half), reach = 2.8 / Math.max(Math.abs(u[0]), Math.abs(u[1]), .01), line = t => f(u[0] * t, u[1] * t), m = Math.max(1e-9, ...Array.from({ length: 81 }, (_, i) => Math.abs(line(-2.8 + i * .07)))); if (plain) side.lastChild.textContent = "Along the content's direction:"; side.append(make("line", { x1: T, x2: T + 300, y1: 225, y2: 225, class: "axis" }), make("line", { x1: O[0] - u[0] * reach * U, y1: O[1] + u[1] * reach * U, x2: O[0] + u[0] * reach * U, y2: O[1] - u[1] * reach * U, class: "ink", "stroke-dasharray": "4 5", "stroke-opacity": .8, "pointer-events": "none" })); curve(side, t => line(t) / m, t => T + 150 + t * 53, y => 225 - y * 85, -2.8, 2.8, C.act, 3);
        const cos = Math.abs(c[0] * g[0] + c[1] * g[1]) / ((Math.hypot(...c) * Math.hypot(...g)) || 1); say.innerHTML = plain ? "<b>Straight stripes.</b> However you turn the arrow, an ordinary neuron only looks in one direction." : k === "bilinear" ? "<b>Four corners: a true multiplication.</b> No curve was applied anywhere, yet the product bends like x²." : `<b>One question decides what to say, another whether to say it.</b> ${cos > .97 ? k === "glu" ? "Now both arrows line up, and GLU turns into x · sigmoid(x), the SiLU shape: its gate never opens beyond 1." : "Now both arrows line up, so the output grows like x². That is ReLU²'s idea, and also the reason for occasional outbursts." : "The output now depends on two directions at once. Line up the arrows to see its strongest reaction."}`; };
      return listen(model, ["kind", "content", "gate"], draw);
    } };
    """
    )
    _css = BASE_CSS
    kind = traitlets.Unicode("plain").tag(sync=True)
    content = traitlets.List([1.2, 0.3]).tag(sync=True)
    gate = traitlets.List([-0.3, 1.2]).tag(sync=True)


@app.class_definition(hide_code=True)
class Atlas(anywidget.AnyWidget):
    """Every common activation function: shape, slope, strength, weakness and use."""

    _esm = (
        BASE
        + ACTS
        + r"""
    // [family, key, name, formula, why it works, weakness, where it is used]
    const BOOK = [
      ["ReLU family", "relu", "ReLU", "max(0, x)", "Slope exactly 1 when on, exact zeros when off, and one comparison to compute.", "Neurons can die; the output is never negative.", "the default in image networks since about 2011; the OPT language models"],
      ["ReLU family", "leaky", "Leaky ReLU", "x if x > 0, else 0.01·x", "The off side keeps a small slope, so no neuron is stuck forever.", "One more number to choose; no exact zeros.", "image generators (GANs), object detectors"],
      ["ReLU family", "prelu", "PReLU", "x if x > 0, else a·x, with a learned", "The network finds the best left slope itself. It starts at 0.25.", "Extra weights; can overfit on small data.", "image networks (He et al., 2015)"],
      ["ReLU family", "rrelu", "RReLU", "x if x > 0, else a·x, with a random", "A random left slope (⅛ to ⅓) during training works against overfitting. Drawn: the average used afterwards.", "Randomness makes runs noisier.", "small image data sets; rare"],
      ["ReLU family", "relu6", "ReLU6", "min(max(0, x), 6)", "A known largest value suits phones that calculate with 8-bit numbers.", "No slope above 6.", "MobileNet V2"],
      ["ReLU family", "threshold", "Threshold", "x if x > 1, else 0 (both numbers are yours)", "Lets only clear signals through, exactly as they are.", "It jumps, and off means no slope.", "rare; ReLU is the version with threshold 0"],
      ["ReLU family", "relu2", "Squared ReLU", "max(0, x)²", "Amplifies strong signals and keeps ReLU's exact zeros. It has no corner.", "Grows fast: needs normalization.", "Primer, Nvidia's Minitron, nanochat"],
      ["ReLU family", "starrelu", "StarReLU", "0.8944·max(0, x)² − 0.4472", "Squared ReLU, shifted and scaled to average 0 and spread 1 for bell-shaped inputs.", "Same growth as squared ReLU.", "MetaFormer image networks"],
      ["Exponential left side", "elu", "ELU", "x if x > 0, else eˣ − 1", "Negative outputs pull the average towards 0, and inputs a little below 0 still get a slope.", "Needs an exponential; almost flat far to the left.", "image networks without normalization"],
      ["Exponential left side", "celu", "CELU", "x if x > 0, else a·(e^(x/a) − 1)", "ELU, rewritten to have no corner for any a. Drawn with a = 2.", "One more number to choose.", "rare"],
      ["Exponential left side", "selu", "SELU", "1.0507·x if x > 0, else 1.7581·(eˣ − 1)", "Its constants pull each layer back to average 0 and spread 1, without normalization.", "The proof needs plain layers and special starting weights.", "deep plain networks on tables of data"],
      ["Exponential left side", "softplus", "Softplus", "ln(1 + eˣ)", "A rounded ReLU that is always positive.", "Never exactly 0, and slower to compute.", "outputs that must be positive, such as a spread"],
      ["Soft gates", "gelu", "GELU", "x · Φ(x), with Φ the bell curve's share below x", "Smooth, and inputs a little below 0 still get a slope.", "Costlier than ReLU; slope near 0 is only ½.", "BERT, GPT-2, image transformers, Whisper"],
      ["Soft gates", "silu", "SiLU (Swish)", "x · sigmoid(x)", "Smooth like GELU, from simpler pieces.", "Same as GELU.", "inside SwiGLU, so in most open language models"],
      ["Soft gates", "mish", "Mish", "x · tanh(softplus(x))", "Smooth, with a slightly deeper dip.", "The costliest of the three.", "object detectors such as YOLOv4"],
      ["Soft gates", "hardswish", "Hard Swish", "x · min(max(x + 3, 0), 6) / 6", "SiLU built from straight pieces: cheap on phones.", "No slope below −3.", "MobileNet V3"],
      ["S curves", "sigmoid", "Sigmoid", "1 / (1 + e⁻ˣ)", "Turns any number into a share between 0 and 1.", "Slope at most ¼, and always positive: poor between layers.", "yes/no outputs, gates in LSTMs and GLU"],
      ["S curves", "tanh", "Tanh", "(eˣ − e⁻ˣ) / (eˣ + e⁻ˣ)", "Balanced around 0, with slope 1 in the middle.", "Flat at both ends.", "LSTM memories, outputs between −1 and 1"],
      ["S curves", "softsign", "Softsign", "x / (1 + |x|)", "Like tanh, but it flattens far more slowly.", "Its slope shrinks as soon as x leaves 0.", "rare"],
      ["S curves", "hardsigmoid", "Hard sigmoid", "min(max(x/6 + ½, 0), 1)", "A sigmoid from straight pieces.", "No slope beyond ±3.", "MobileNet V3's gates"],
      ["S curves", "hardtanh", "Hard tanh", "min(max(x, −1), 1)", "The cheapest way to keep values within limits.", "No slope beyond ±1.", "networks with 1-bit weights"],
      ["S curves", "logsigmoid", "Log-sigmoid", "−ln(1 + e⁻ˣ)", "The logarithm of a sigmoid, without rounding trouble.", "Not meant between layers.", "loss functions"],
      ["S curves", "step", "Step", "1 if x > 0, else 0", "A pure yes or no: the first artificial neuron (1958).", "Slope 0 everywhere, so gradients can't train it.", "history"],
      ["Waves and bumps", "sine", "Sine", "sin(x)", "Fine detail is easy, and its slope is another wave.", "Many dead ends in training; needs careful starting weights.", "images and 3D shapes stored in a network (SIREN)"],
      ["Waves and bumps", "snake", "Snake", "x + sin²(x)", "Rises like a line and repeats like a wave, so it can continue a rhythm.", "Only helps if the data repeats.", "sound generators"],
      ["Waves and bumps", "gauss", "Gaussian", "e^(−x²)", "Answers one question: is the input close to this spot?", "No slope far away.", "radial basis networks"],
      ["Shrinkers", "softshrink", "Softshrink", "pull x towards 0 by ½; stop at 0", "Sets small values to 0 and so removes noise.", "Shrinks large values too.", "cleaning signals, sparse codes"],
      ["Shrinkers", "hardshrink", "Hardshrink", "x if |x| > ½, else 0", "Removes small values and leaves large ones alone.", "It jumps.", "cleaning signals"],
      ["Shrinkers", "tanhshrink", "Tanhshrink", "x − tanh(x)", "Quiet near 0, almost a line far away.", "No slope at 0, where most inputs are.", "rare"],
    ];
    const MANY = { "GLU family": ["GLU, ReGLU, GEGLU, SwiGLU", "content × act(gate), two separate mixes of the inputs", "Section 4: it can multiply two signals.", "Needs a third table of weights; can produce outbursts.", "most large language models (SwiGLU), Gemma (GEGLU)"], "Maxout": ["Maxout", "the largest of several mixes of the inputs", "Learns its own bent shape. ReLU is one special case.", "Several times as many weights.", "rare"], "Softmax": ["Softmax", "e^(xᵢ) divided by the sum of all e^(xⱼ)", "Turns a list of scores into shares that add up to 100%. Softmin and log-softmax are variants.", "One huge score silences all others.", "the last layer of classifiers and language models, attention"] };
    export default { render({ model, el }) {
      const box = div("pg"), bars = div(""), svg = make("svg", { viewBox: "0 0 740 270" }), say = div("say"), set = (k, v) => { model.set(k, v); model.save_changes(); }; say.style.minHeight = "7.5em"; const btn = [], row = t => { const b = div("bar"), s = document.createElement("span"); s.textContent = t; s.style.cssText = "min-width:142px;font-size:12.5px;opacity:.8"; b.style.margin = "2px 0"; b.append(s); bars.append(b); return b; };
      [...new Set(BOOK.map(b => b[0]))].forEach(f => { const r = row(f); BOOK.filter(b => b[0] === f).forEach(b => { const e = button(b[2], () => set("pick", b[1])); e.style.padding = "1px 7px"; e.style.fontSize = "13px"; r.append(e); btn.push([b[1], e]); }); }); const r = row("Several inputs at once"); Object.keys(MANY).forEach(k => { const e = button(k, () => set("pick", k)); e.style.padding = "1px 7px"; e.style.fontSize = "13px"; r.append(e); btn.push([k, e]); });
      box.append(bars, svg, say); el.append(box); const X = x => 370 + x * 62, Y = y => 172 - y * 38, still = make("g"), live = make("g"), dot = make("circle", { r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "input x" }); svg.append(still, live, dot);
      [-1, 0, 1, 2, 3].forEach(v => still.append(make("line", { x1: 60, x2: 680, y1: Y(v), y2: Y(v), class: v ? "grid" : "axis" }), make("text", { x: 52, y: Y(v) + 4, "text-anchor": "end" }, String(v).replace("-", "−")))); [-4, -2, 0, 2, 4].forEach(v => still.append(make("line", { x1: X(v), x2: X(v), y1: 20, y2: 240, class: "grid" }), make("text", { x: X(v), y: 258, "text-anchor": "middle" }, String(v).replace("-", "−"))));
      const go = x => set("x", Math.round(clamp(x, -5, 5) * 20) / 20); follow(svg, dot, x => go((x - 370) / 62)); arrows(dot, dx => go(model.get("x") + dx * .1));
      const jump = { step: [0], threshold: [1], hardshrink: [-.5, .5] }, draw = () => { const k = model.get("pick"), x = model.get("x"); btn.forEach(([v, b]) => b.setAttribute("aria-pressed", v === k)); live.replaceChildren(); const many = MANY[k], show = (f, c, w, dash, cuts = []) => { const edge = [-5, ...cuts, 5]; edge.slice(1).forEach((hi, i) => { const lo = edge[i], pts = []; for (let n = 0; n <= 300; n++) { const u = lo + 1e-9 + (hi - lo - 2e-9) * n / 300, y = Y(f(u)); if (y >= 14 && y <= 246) pts.push([X(u), y]); } live.append(make("polyline", { points: path(pts), fill: "none", stroke: c, "stroke-width": w, "stroke-dasharray": dash })); }); };
        dot.style.display = many ? "none" : ""; if (many) { live.append(make("rect", { x: 28, y: 12, width: 670, height: 250, fill: "light-dark(#fff, #181c1a)", "fill-opacity": .9 }));
          if (k === "Softmax") [[2, .59], [1, .22], [.6, .14], [-.5, .05]].forEach(([s, p], i) => { live.append(make("text", { x: 140, y: 70 + i * 44, "text-anchor": "end", class: "big" }, `score ${String(s).replace("-", "−")}`)); arrow(live, 155, 65 + i * 44, 215, 65 + i * 44, C.old); live.append(make("rect", { x: 230, y: 52 + i * 44, width: 380 * p, height: 26, rx: 4, fill: C.act }), make("text", { x: 240 + 380 * p, y: 70 + i * 44, class: "big" }, `${Math.round(100 * p)}%`)); });
          else if (k === "Maxout") { [[-.9, -1.2], [-.2, 0], [.5, -.3], [1.1, -2]].forEach(([a, b]) => show(u => a * u + b, C.old, 1.5, "5 4")); show(u => Math.max(-.9 * u - 1.2, -.2 * u, .5 * u - .3, 1.1 * u - 2), C.act, 4, "none"); live.append(make("text", { x: 370, y: 34, "text-anchor": "middle" }, "dashed: four lines; blue: the largest of them")); }
          else { [["inputs", 110, 135, C.old], ["content", 280, 75, C.act], ["gate", 280, 195, C.gate], ["act( )", 420, 195, C.gate], ["×", 530, 135, C.act], ["output", 640, 135, C.act]].forEach(([t, u, v, c]) => live.append(make("rect", { x: u - 44, y: v - 18, width: 88, height: 36, rx: 8, fill: c, "fill-opacity": .2, stroke: c }), make("text", { x: u, y: v + 5, "text-anchor": "middle", class: "big" }, t))); [[154, 125, 234, 80], [154, 145, 234, 190], [324, 195, 374, 195], [324, 80, 484, 125], [464, 190, 500, 156], [574, 135, 594, 135]].forEach(a => arrow(live, ...a, C.old)); }
          say.innerHTML = `<b>${many[0]}</b> = ${many[1]}<br><b>Why it works:</b> ${many[2]}<br><b>Weak spot:</b> ${many[3]}<br><b>Seen in:</b> ${many[4]}`; return; }
        const [f, d] = ACT[k], b = BOOK.find(q => q[1] === k); if (k !== "relu") show(ACT.relu[0], C.old, 1.5, "3 5"); show(d, C.slope, 2.5, "8 5", { ...jump, relu: [0], leaky: [0], prelu: [0], rrelu: [0], relu6: [0], selu: [0], hardsigmoid: [-3, 3], hardtanh: [-1, 1], softshrink: [-.5, .5] }[k]); show(f, C.act, 4, "none", jump[k]);
        const y = f(x), n = v => (Math.abs(v) < .005 ? 0 : v).toFixed(2).replace("-", "−"); dot.setAttribute("cx", X(x)); dot.setAttribute("cy", clamp(Y(y), 16, 246)); live.append(make("text", { x: 70, y: 30, class: "big halo", style: `fill:${C.act}` }, `output ${n(y)}`), make("text", { x: 190, y: 30, class: "big halo", style: `fill:${C.slope}` }, `slope ${n(d(x))}`)); if (k !== "relu") live.append(make("text", { x: 300, y: 30, class: "halo" }, "dotted: ReLU"));
        say.innerHTML = `<b>${b[2]}</b> = ${b[3]}<br><b>Why it works:</b> ${b[4]}<br><b>Weak spot:</b> ${b[5]}<br><b>Seen in:</b> ${b[6]}`; };
      return listen(model, ["pick", "x"], draw);
    } };
    """
    )
    _css = BASE_CSS
    pick = traitlets.Unicode("elu").tag(sync=True)
    x = traitlets.Float(-1.0).tag(sync=True)


@app.class_definition(hide_code=True)
class Race(anywidget.AnyWidget):
    """Two small networks learn the track, live."""

    _esm = (
        BASE
        + ACTS
        + NET
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"), T = 600, set = (k, v) => { model.set(k, v); model.save_changes(); }; const names = { line: "None", sigmoid: "Sigmoid", tanh: "Tanh", relu: "ReLU", leaky: "Leaky ReLU", elu: "ELU", gelu: "GELU", silu: "SiLU", relu2: "ReLU²", sine: "Sine" };
      const menu = key => { const l = document.createElement("label"), s = document.createElement("select"); s.style.cssText = "font:inherit;color:inherit;background:light-dark(#fff,#23282a);border:1px solid #8a8f9888;border-radius:6px;padding:3px"; Object.entries(names).forEach(([k, t]) => { const o = document.createElement("option"); o.value = k; o.textContent = t; s.append(o); }); s.addEventListener("change", () => set(key, s.value)); l.append(key === "a" ? "Left: " : "Right: ", s); bar.append(l); return s; }; const sa = menu("a"), sb = menu("b");
      const goals = [["hill", "Smooth track"], ["step", "Track with steps"]].map(([k, t]) => { const b = button(t, () => set("goal", k)); bar.append(b); return [k, b]; }); const [kn, show] = knobs(model, [["layers", "Hidden layers", 1, 12, 1, v => v]]), b2 = div("bar"), go = button("▶ Train", () => { if (stop) { halt(); draw(); return; } if (at >= T) fresh(); stop = loop(() => { const t0 = performance.now(); do { N.forEach((n, i) => { const l = teach(n, goal()); H[i].push(Math.sqrt(l)); }); at++; } while (at < T && performance.now() - t0 < 24); draw(); if (at >= T) { halt(); draw(); return false; } }, 40); draw(); }), again = button("Other starting weights", () => { set("seed", model.get("seed") + 1); }); b2.append(go, again); box.append(bar, kn, b2, svg, say); el.append(box);
      let N, H, at = 0, stop = null; const halt = () => { if (stop) stop(); stop = null; }, goal = () => model.get("goal") === "hill" ? HILL : STEP, fresh = () => { at = 0; H = [[], []]; N = ["a", "b"].map(k => grow(model.get(k), model.get("layers"), model.get("seed"))); };
      const draw = () => { show(); sa.value = model.get("a"); sb.value = model.get("b"); goals.forEach(([k, b]) => b.setAttribute("aria-pressed", k === model.get("goal"))); go.textContent = stop ? "❚❚ Pause" : at >= T ? "▶ Train again" : "▶ Train"; svg.replaceChildren(); const g = goal(), end = [];
        ["a", "b"].forEach((k, i) => { const O = i * 380, X = x => O + 175 + x * 165, Y = y => 110 - y * 75, act = model.get(k); svg.append(make("text", { x: O + 10, y: 16, class: "big" }, names[act]), make("line", { x1: O + 10, x2: O + 340, y1: Y(0), y2: Y(0), class: "grid" })); curve(svg, g, X, Y, -1, 1, C.old, 7, { "stroke-opacity": .45 }); curve(svg, x => { const v = pass(N[i], x)[1].at(-1)[0]; return isFinite(v) ? clamp(v, -1.15, 1.15) : 1.15; }, X, Y, -1, 1, C.act, 3, {}, 140);
          const y = v => 300 - clamp((Math.log10(Math.max(v || 1e-9, 1e-9)) + 3) / 3.3, 0, 1) * 85; [.001, .01, .1, 1].forEach(v => svg.append(make("line", { x1: O + 45, x2: O + 340, y1: y(v), y2: y(v), class: "grid" }), make("text", { x: O + 40, y: y(v) + 4, "text-anchor": "end" }, v))); const h = H[i]; if (h.length > 1) svg.append(make("polyline", { points: path(h.map((v, t) => [O + 45 + 295 * t / T, isFinite(v) ? y(v) : 215])), fill: "none", stroke: C.act, "stroke-width": 2 })); end.push(h.at(-1)); }); svg.append(make("text", { x: 192, y: 322, "text-anchor": "middle" }, `typical miss, over ${T} steps`), make("text", { x: 572, y: 322, "text-anchor": "middle" }, `typical miss, over ${T} steps`));
        const tell = (v, k) => `${names[model.get(k)]}: ${!isFinite(v) || v > 100 ? "blew up" : v.toFixed(3)}`; say.innerHTML = at ? `<b>Step ${at} of ${T}. Typical miss: ${tell(end[0], "a")}; ${tell(end[1], "b")}.</b> ` + (["a", "b"].some(k => model.get(k) === "relu2") && end.some(v => !isFinite(v) || v > 100) ? "Squares of squares grow without limit. In real networks, normalization prevents this." : ["a", "b"].some(k => model.get(k) === "line") ? "Without an activation, any depth still gives one straight line." : at >= T ? "One run is luck as much as skill: try other starting weights before you believe a small difference." : "") : "Both networks have 16 neurons per layer and the same starting weights. Press Train."; };
      const change = () => { halt(); fresh(); draw(); }, keys = ["a", "b", "goal", "layers", "seed"]; keys.forEach(k => model.on(`change:${k}`, change)); fresh(); for (let i = 0; i < 40; i++, at++) N.forEach((n, j) => H[j].push(Math.sqrt(teach(n, goal())))); draw();
      return () => { halt(); keys.forEach(k => model.off(`change:${k}`, change)); };
    } };
    """
    )
    _css = BASE_CSS
    a = traitlets.Unicode("sigmoid").tag(sync=True)
    b = traitlets.Unicode("relu").tag(sync=True)
    goal = traitlets.Unicode("hill").tag(sync=True)
    layers = traitlets.Int(10).tag(sync=True)
    seed = traitlets.Int(1).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Activation functions, from ReLU to SwiGLU

    Between its layers, a neural network bends every number with a small fixed curve: the **activation function**. This lesson shows what each curve looks like, why it works, and where it fails.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. ReLU<br/>is a bend"] -->|"stack many<br/>of them"| B["2. Slope 1 carries<br/>learning deep"]
        B -->|"but half of<br/>it is flat"| C["3. Neurons<br/>can die"]
        C -->|"soften the switch,<br/>then learn it"| D["4. Gates: GELU,<br/>SiLU, SwiGLU"]
        D -->|"every shape mixes<br/>these choices"| E["5. The atlas<br/>of all shapes"]
    """)
    return


@app.cell(hide_code=True)
def _():
    slope_at = mo.ui.slider(-2, 2, 0.25, value=1, label="x", show_value=True)
    return (slope_at,)


@app.cell(hide_code=True)
def _(slope_at):
    _x = np.linspace(-2.5, 2.5, 101)
    _a = slope_at.value
    _curve = pd.DataFrame({"x": _x, "y": _x**2})
    _line = pd.DataFrame({"x": _x, "y": _a**2 + 2 * _a * (_x - _a)})
    _slope_chart = (
        alt.Chart(_curve).mark_line(color="#2f7fe0", strokeWidth=3).encode(x="x:Q", y="y:Q")
        + alt.Chart(_line[_line.y.between(-1, 6.3)])
        .mark_line(color="#c79200", strokeWidth=2.5)
        .encode(x="x:Q", y=alt.Y("y:Q", title="x²"))
    ).properties(width=300, height=170)
    _z = np.linspace(-3.5, 3.5, 141)
    _bell = pd.DataFrame({"x": _z, "density": np.exp(-(_z**2) / 2) / np.sqrt(2 * np.pi)})
    _axes = {"x": alt.X("x:Q"), "y": alt.Y("density:Q", title=None, axis=None)}
    _bell_chart = (
        alt.Chart(_bell[_bell.x <= 1.0001]).mark_area(color="#2f7fe0", opacity=0.5).encode(**_axes)
        + alt.Chart(_bell).mark_line(color="#8a8f98", strokeWidth=3).encode(**_axes)
    ).properties(width=300, height=120)
    mo.accordion(
        {
            "Optional refresher: neurons, layers and networks": mo.vstack(
                [
                    mo.md(r"""
            A **neuron** multiplies each input by a **weight**, adds them up, adds a shift, and sends the result $z$ through an activation $f$. A **layer** is many neurons side by side; a network is layers in a row.
            """),
                    mo.mermaid("""
            graph LR
                x1["input x₁"] -->|"× w₁"| s["z = w₁x₁ + w₂x₂ + b"]
                x2["input x₂"] -->|"× w₂"| s
                s --> f["f(z)"]
                f --> o["output"]
            """),
                ]
            ),
            "Optional refresher: slope, and how networks learn": mo.vstack(
                [
                    mo.md(rf"""
            The **slope** (derivative) $f'(x)$ says how fast $f$ changes when $x$ moves a little. For $f(x) = x^2$ it is $2x$, so here it is **{2 * _a:g}**.
            """),
                    slope_at,
                    mo.ui.altair_chart(_slope_chart, chart_selection=False, legend_selection=False),
                    mo.md("""
            For functions in a row, slopes multiply (the **chain rule**). A network learns by sending its error backwards through all these slopes. What arrives at a weight, its **gradient**, says which way to change it.
            """),
                ]
            ),
            "Optional refresher: averages and the bell curve": mo.vstack(
                [
                    mo.md(r"""
            $\mathbb{E}[z]$ is the average of a random number $z$. If the average is 0, then $\mathbb{E}[z^2]$ measures its size, and its root is the typical distance from 0 (the **spread**). For independent numbers with average 0, the $\mathbb{E}[\cdot^2]$ of a sum is the sum of the $\mathbb{E}[\cdot^2]$.

            Sums of many small random numbers follow a **bell curve**. $\Phi(x)$ is the share of the curve below $x$: $\Phi(-2) \approx 2\%$, $\Phi(0) = 50\%$, $\Phi(2) \approx 98\%$. The blue area below is $\Phi(1) \approx 84\%$.
            """),
                    mo.ui.altair_chart(_bell_chart, chart_selection=False, legend_selection=False),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. ReLU: one neuron, one bend

    $\text{ReLU}(x) = \max(0, x)$: negative numbers become 0, positive ones pass. Copy the grey track by dragging the purple corners, then take ReLU away.
    """)
    return


@app.cell(hide_code=True)
def _():
    track = mo.ui.anywidget(Bends())
    track  # noqa: B018
    return (track,)


@app.cell(hide_code=True)
def _(track):
    _miss, _on = track.value["miss"], track.value["relu"]
    _done = _on and 0 <= _miss < 0.12
    mo.callout(
        mo.md(
            f"**Solved, with a typical miss of {_miss:.3f}.** Four corners can't do much better than 0.08; a real network simply uses more neurons."
            if _done
            else "**Challenge:** with ReLU on, bring the typical miss below 0.12."
        ),
        kind="success" if _done else "info",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Why does the drawing go straight without ReLU, and why can ReLU draw *every* track made of straight pieces?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"y = a x + b, \quad z = c\,y + d",
                "Two layers without activation, one input each.",
            ),
            (
                r"z = c\,(a x + b) + d = (ca)\,x + (cb + d)",
                "Put one into the other: a line again. So any number of layers is worth one.",
            ),
            (
                r"\begin{aligned} g(x) = {} & y_0 + s_0\,(x - x_0) \\ & + \sum_i (s_i - s_{i-1})\,\text{ReLU}(x - k_i) \end{aligned}",
                "Now take a track with slopes s₀, s₁, … and corners k₁ < k₂ < …, and build this from ReLUs.",
            ),
            (
                r"g(x_0) = y_0",
                "At the start, every ReLU is still 0: g begins at the right height.",
            ),
            (
                r"s_0 + (s_1 - s_0) + \dots + (s_j - s_{j-1}) = s_j",
                "The slope of g after corner kⱼ: each corner passed switches on one ReLU, and all middle terms cancel.",
            ),
            (
                r"g = \text{the track}",
                "Same start and same slope everywhere. And short straight pieces can follow any smooth curve as closely as we like.",
            ),
        ],
        height=215,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. A slope of 1 carries learning deep

    Section 1 used one layer of bends. Stack many, and the error has to travel back through every one of them, multiplied by a slope each time.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Relay())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This picture leaves out the weights and gives each layer the same input. The sigmoid's limit, however, holds for any input:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\sigma(x) = \frac{1}{1 + e^{-x}}",
                "The sigmoid. Call its output s, between 0 and 1.",
            ),
            (
                r"\sigma'(x) = \frac{e^{-x}}{(1 + e^{-x})^2} = s\,(1 - s)",
                "Its slope, from the chain rule.",
            ),
            (
                r"s\,(1 - s) = \frac{1}{4} - \left(s - \frac{1}{2}\right)^2 \le \frac{1}{4}",
                "Multiply out to check. A square is never negative.",
            ),
            (
                r"\text{10 layers: at most } \left(\frac{1}{4}\right)^{10} = \frac{1}{1\,048\,576}",
                "At best, a millionth of the signal is left, unless large weights make up for it.",
            ),
            (
                r"\text{ReLU}'(x) = 1 \;\text{ for } x > 0, \qquad 1^{10} = 1",
                "ReLU neurons that are on pass the signal on unchanged.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Now with weights

    Here are 30 layers with random weights, before any training. Too small, and everything fades; too large, and it explodes.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Deep())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    For ReLU the right size can be calculated ([He et al., 2015](https://arxiv.org/abs/1502.01852)). Each weight is random with average 0 and spread $g/\sqrt{n}$, where $n$ is the number of inputs and $g$ is the slider.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\text{ReLU}(z)^2 + \text{ReLU}(-z)^2 = z^2",
                "One of the two is always 0, and the other is |z|.",
            ),
            (
                r"\mathbb{E}\big[\text{ReLU}(z)^2\big] = \frac{1}{2}\,\mathbb{E}[z^2]",
                "z and −z are equally likely, as the weights are symmetric around 0. So both parts are equal.",
            ),
            (
                r"z' = \sum_{j=1}^{n} w_j\,\text{ReLU}(z_j)",
                "The next layer mixes n such outputs.",
            ),
            (
                r"\mathbb{E}[z'^2] = n \cdot \frac{g^2}{n} \cdot \frac{1}{2}\,\mathbb{E}[z^2] = \frac{g^2}{2}\,\mathbb{E}[z^2]",
                "Independent weights with average 0: the squares simply add up.",
            ),
            (
                r"g = \sqrt{2} \approx 1.41",
                "Only this keeps the size level. ReLU throws half away, and the weights put it back.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ReLU's zeros help too: work on them can be skipped, and in an early study its networks matched or beat those with tanh ([Glorot et al., 2011](https://proceedings.mlr.press/v15/glorot11a.html)).

    ## 3. The flat side can kill a neuron

    Section 2 praised the side with slope 1. This neuron was knocked to the other side by one step that was too large: press **Train**, then compare activations.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Dead())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"z = w x + b < 0 \text{ for every input } x",
                "Dead: all inputs land on the flat side.",
            ),
            (
                r"\text{change of } w \;\propto\; \sum_x \text{error}(x) \cdot \text{ReLU}'(z) \cdot x",
                "Chain rule: the neuron's slope is a factor in every term.",
            ),
            (
                r"\text{ReLU}'(z) = 0 \;\Rightarrow\; \text{change} = 0",
                "However large the error is. The same holds for b.",
            ),
            (
                r"w, b \text{ unchanged} \;\Rightarrow\; z < 0 \text{ again}",
                "So the next step starts from the same place, and the one after it.",
            ),
            (
                r"\text{Leaky ReLU}'(z) = 0.01 > 0",
                "Any slope on the left breaks this chain.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The proof assumes plain gradient steps and inputs that stay the same. Deep inside a network, earlier layers can shift the inputs and wake a neuron up.

    | Repair | Left side | What it adds |
    | :--- | :--- | :--- |
    | [Leaky ReLU](https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf) | a line with slope 0.01 | a slow way back |
    | [PReLU](https://arxiv.org/abs/1502.01852) | a line with a learned slope | the best slope for each place |
    | [ELU](https://arxiv.org/abs/1511.07289) | bends towards −1 | outputs that average nearer to 0 |
    | [SELU](https://arxiv.org/abs/1706.02515) | ELU, scaled | layers that keep their own size level |

    ## 4. Activations are gates

    Those repairs changed the left side. The next idea changes the question: ReLU multiplies its input by a **switch**, 0 or 1. What if the switch were soft?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Gate())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    [SiLU](https://arxiv.org/abs/1702.03118), or [Swish](https://arxiv.org/abs/1710.05941), is $x \cdot \sigma(\beta x)$. [GELU](https://arxiv.org/abs/1606.08415) comes from a different thought: drop inputs at random, but keep large ones more often.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\beta = 0: \quad x \cdot \sigma(0) = \frac{x}{2}",
                "SiLU with no sharpness is a line.",
            ),
            (
                r"\beta \to \infty: \quad \sigma(\beta x) \to \begin{cases} 1 & x > 0 \\ 0 & x < 0 \end{cases}",
                "With endless sharpness the gate is a switch,",
            ),
            (
                r"x \cdot \sigma(\beta x) \to \max(0, x) = \text{ReLU}(x)",
                "so ReLU and a plain line are the two ends of one family.",
            ),
            (
                r"\text{GELU: keep } x \text{ with chance } \Phi(x), \text{ else } 0",
                "Φ(x) is the chance that a bell-curve number is below x.",
            ),
            (
                r"\text{average} = x \cdot \Phi(x) + 0 = x\,\Phi(x)",
                "Chance times value, added up. The average is GELU: random dropping, without the randomness.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Let the network learn the gate

    So far, $x$ opens its own gate. A **gated linear unit** ([GLU](https://arxiv.org/abs/1612.08083)) computes the gate from a second mix of the inputs, with its own weights. Drag the arrows, and compare the ordinary neuron with the others.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Glu())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Can't enough ordinary ReLU neurons do the same? Only roughly:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\text{output} = \text{content} \cdot \text{gate} = x_1 x_2",
                "Let the content be x₁ and the gate x₂: one bilinear unit multiplies them exactly.",
            ),
            (
                r"x_1 = x_2 = t: \quad x_1 x_2 = t^2",
                "Look at that product along one line.",
            ),
            (
                r"\text{ReLU network: finitely many straight pieces}",
                "Along the same line. Section 1: layers keep lines straight, and each ReLU adds only finitely many corners.",
            ),
            (
                r"\text{On one piece: } t^2 = \alpha t + \beta",
                "If the network were exact, this would hold for every t on that piece.",
            ),
            (
                r"t^2 - \alpha t - \beta = 0 \text{ has at most 2 solutions}",
                "But a piece has endlessly many points. So no ReLU network multiplies exactly, however large.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ReLU networks can come as close as you like, but they pay with many neurons. Does this matter in practice? [Shazeer (2020)](https://arxiv.org/abs/2002.05202) compared equally large language models:
    """)
    return


@app.cell(hide_code=True)
def _():
    _table = pd.DataFrame(GLU_SCORES, columns=["name", "loss", "kind"])
    _base = alt.Chart(_table).encode(
        y=alt.Y("name:N", sort=None, title=None, axis=alt.Axis(labelFontSize=12)),
        x=alt.X(
            "loss:Q",
            title="error on unseen text (log-perplexity, lower is better)",
            scale=alt.Scale(domain=[1.62, 1.69]),
        ),
    )
    mo.ui.altair_chart(
        (
            _base.mark_circle(size=140, opacity=1).encode(
                color=alt.Color(
                    "kind:N",
                    title=None,
                    scale=alt.Scale(
                        domain=["one mix of inputs", "separate gate"], range=["#8a8f98", "#d6478f"]
                    ),
                    legend=alt.Legend(orient="top"),
                ),
                tooltip=["name:N", alt.Tooltip("loss:Q", format=".3f")],
            )
            + _base.mark_text(align="left", dx=11, color="#8a8f98", fontSize=12).encode(
                text=alt.Text("loss:Q", format=".3f")
            )
        ).properties(width=430, height=230),
        chart_selection=False,
        legend_selection=False,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    All gated layers beat all ordinary ones, though by small steps, and each long run was done once. As for the reason, the paper credits "divine benevolence": multiplication is a plausible explanation, not a proven one.

    | Model | Activation | | Model | Activation |
    | :--- | :--- | :--- | :--- | :--- |
    | OPT | ReLU | | Qwen3, OLMo 2, Mistral | SwiGLU |
    | GPT-2, BERT | GELU | | DeepSeek-V3, GLM-5.4, gpt-oss | SwiGLU |
    | Vision transformer, Whisper | GELU | | Gemma 3 | GEGLU |
    | | | | Minitron, nanochat | squared ReLU |

    ## 5. The atlas

    Every shape mixes the choices you have met: a slope on the left or not, a limit or not, a hard or soft switch. This covers all activations in PyTorch, plus some well-known others.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Atlas())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Which one should you take?**

    | You are building | Start with | Because |
    | :--- | :--- | :--- |
    | a small or first network | ReLU, with √2 starting weights | simple, fast, hard to beat |
    | the same, but many neurons die | Leaky ReLU or ELU | the left side can still learn |
    | a transformer | SwiGLU, or GELU for the simplest code | tested most at this size |
    | a model that must run fast | squared ReLU or ReLU | exact zeros can be skipped |
    | something for a phone | ReLU6 or Hard Swish | cheap, straight pieces |
    | a last layer | sigmoid (yes/no), softmax (one of many), none (any number) | the output must have the right range |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Putting it together: the race

    Two real networks now learn the track from section 1, live in your browser. Change the activation and the depth: 2 layers forgive almost anything, 12 don't.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Race())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    I ran this race with 5 different starting weights on the smooth track. Dots show the middle result, lines the best and worst.
    """)
    return


@app.cell(hide_code=True)
def _():
    _table = pd.DataFrame(RACES, columns=["name", "layers", "miss", "low", "high"])
    _table["depth"] = _table.layers.map({2: "2 hidden layers", 12: "12 hidden layers"})
    _scale = alt.Scale(type="log", domain=[0.0007, 0.5])
    _y = alt.Y("name:N", sort=None, title=None, axis=alt.Axis(labelFontSize=12))
    _axis = alt.Axis(values=[0.001, 0.01, 0.1], format="~g")
    _panels = [
        (
            alt.Chart(_table[_table.layers == _d])
            .mark_rule(strokeWidth=2, color="#2f7fe0")
            .encode(y=_y, x=alt.X("low:Q", scale=_scale), x2="high:Q")
            + alt.Chart(_table[_table.layers == _d])
            .mark_circle(size=120, opacity=1, color="#2f7fe0")
            .encode(
                y=_y,
                x=alt.X("miss:Q", scale=_scale, axis=_axis, title="typical miss (lower is better)"),
                tooltip=["name:N", "miss:Q", "low:Q", "high:Q"],
            )
        ).properties(width=235, height=190, title=_t)
        for _d, _t in ((2, "2 hidden layers"), (12, "12 hidden layers"))
    ]
    mo.ui.altair_chart(alt.hconcat(*_panels), chart_selection=False, legend_selection=False)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    - **Sigmoid falls far behind with 12 layers,** as section 2 predicted.
    - **The others overlap.** With good starting weights and the Adam optimizer, even tanh does well here. Don't rank them from this toy.
    - **At larger scale, the reported gains are small too:** on CIFAR-10 images, GELU made 7.89% errors against ReLU's 8.16%.

    ## Take it with you

    `activations.py` holds the main curves, an ordinary and a gated layer of equal size, the √2 start, and a test for dead neurons.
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
    from activations import GatedFeedForward, dead_share

    layer = GatedFeedForward(width=512, hidden=2048)  # SwiGLU
    y = layer(torch.randn(8, 100, 512))  # 8 texts, 100 words, 512 numbers per word

    # In a ReLU network, watch for neurons that never fire on a whole batch.
    hidden = torch.relu(torch.randn(256, 64) - 3)
    print(f"{dead_share(hidden):.0%} silent in this batch")
    ```
                    """),
                    "The curves": mo.md(
                        f"```python\n{part('ACTIVATIONS', 'class FeedForward')}\n```"
                    ),
                    "The layers": mo.md(
                        f"```python\n{part('class FeedForward', 'def start_for_relu')}\n```"
                    ),
                    "Start and check": mo.md(f"```python\n{part('def start_for_relu', None)}\n```"),
                }
            ),
            mo.download(CODE.encode(), filename="activations.py", label="Download activations.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Your turn.** Softplus is $\ln(1 + e^x)$, but this version fails for large $x$, because $e^{1000}$ is too big for a computer. Repair it, then click outside the box to test it.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def softplus(x):
            # x is a NumPy array
            return np.log(1 + np.exp(x))
        """).strip(),
        language="python",
        min_height=90,
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _cases = [
        ("ordinary inputs", np.array([-2.0, 0.0, 3.0])),
        ("a huge input", np.array([1000.0])),
        ("a very negative input", np.array([-1000.0])),
        ("no inputs at all", np.array([])),
    ]
    try:
        with np.errstate(all="ignore"):
            _out = run_reader_code(editor.value, "softplus", [(x.copy(),) for _, x in _cases])
        _lines, _good = [], True
        for (_name, _x), _y in zip(_cases, _out):
            _y, _want = np.asarray(_y, dtype=float), np.logaddexp(0, _x)
            _ok = _y.shape == _want.shape and bool(np.allclose(_y, _want, atol=1e-9))
            _good &= _ok
            _lines.append(
                f"- {'✓' if _ok else '✗'} {_name}: got {np.round(_y, 3).tolist()}"
                + ("" if _ok else f", expected {np.round(_want, 3).tolist()}")
            )
        _text = ("**All right.**\n\n" if _good else "") + "\n".join(_lines)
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
                r"For large $x$, take $e^x$ out of the bracket: $\ln(1 + e^x) = x + \ln(1 + e^{-x})$. For negative $x$, the original is fine."
            ),
            "Solution": mo.md(
                "`return np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))`. It uses whichever form keeps the exponent negative. NumPy also has it ready-made: `np.logaddexp(0, x)`."
            ),
        }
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
                "Many layers are worth only one",
                "Learning fades on its way through sigmoids",
                "ReLU halves the signal at each layer",
                "A neuron is stuck on the flat side",
                "GELU's signal fades in a deep network",
                "A neuron only looks in one direction",
            ],
            right=[
                "Weights scaled by √2",
                "A separate gate, as in SwiGLU",
                "Any activation that bends",
                "Normalization",
                "A slope of exactly 1",
                "A small slope on the left",
            ],
            correct_matches={0: 2, 1: 4, 2: 0, 3: 5, 4: 3, 5: 1},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### What is new in 2026

    Results are the authors' own. SwiGLU remains the common choice.

    | Idea | What it changes |
    | :--- | :--- |
    | [PowLU](https://arxiv.org/abs/2605.25704) | grows more slowly than SwiGLU's x² for large inputs, to avoid sudden jumps in the error |
    | [Mixture of Activations](https://arxiv.org/abs/2605.26647) | each word gets its own blend of several activations |
    | [PolyGLU](https://arxiv.org/abs/2603.13347) | each neuron learns to choose among several gates |

    **Left out:** curves that are learned entirely, as in Kolmogorov–Arnold networks, spiking neurons, and the full proof that networks can approximate any function.
    """)
    return


if __name__ == "__main__":
    app.run()
