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
# title = "Flow matching and reflow"
# summary = "Steer noise into a face, see why flow matching is diffusion on another clock, and re-pair the points until one step is enough."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Flow matching and reflow")

with app.setup:
    import math
    import sys
    from itertools import pairwise
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = data, orange = the starting point (noise), green = the wind
    # (or the network's guess), violet = time, red = wrong, grey = in between.
    GREY, BLUE, ORANGE, VIOLET, GREEN, RED = (
        "#8a8f98", "#257de0", "#e8650a", "#8b5cf6", "#0f9d76", "#e5383b",
    )  # fmt: skip

    # Shared by the custom widgets.
    BASE = """
    const NS = "http://www.w3.org/2000/svg";
    const make = (tag, attrs = {}, text) => {
      const node = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    // Follow a drag: calls move(x, y) in the drawing's own units.
    const follow = (svg, target, move) => {
      let on = false;
      const at = e => {
        const b = svg.getBoundingClientRect(), v = svg.viewBox.baseVal;
        move((e.clientX - b.left) / b.width * v.width, (e.clientY - b.top) / b.height * v.height);
      };
      target.addEventListener("pointerdown", e => {
        on = true; target.setPointerCapture(e.pointerId); at(e);
      });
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
    const C = { grey: "#8a8f98", data: "#257de0", noise: "#e8650a", time: "#8b5cf6", wind: "#0f9d76", bad: "#e5383b" };
    const button = (text, act) => { const b = document.createElement("button"); b.textContent = text; b.addEventListener("click", act); return b; };
    const range = (label, min, max, step, value, act) => {
      const row = document.createElement("label"), input = document.createElement("input"), out = document.createElement("b");
      Object.assign(input, { type: "range", min, max, step, value }); input.setAttribute("aria-label", label);
      row.append(label, input, out); input.addEventListener("input", () => act(+input.value));
      return { row, input, out };
    };
    const shell = (el, view, name) => {
      const root = document.createElement("div"), bar = document.createElement("div"), say = document.createElement("div");
      root.className = "bd"; bar.className = "bar"; say.className = "say";
      const svg = make("svg", { viewBox: view, class: name }), art = make("g"); svg.append(art);
      root.append(bar, svg, say); el.append(root);
      return { bar, say, svg, art };
    };
    // One standard Gaussian number.
    const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
    // The face: 15 blobs [x, y, weight, island].
    const FACE = [[-1.4198, 1.1523, 0.050000, 0], [-1.2130, 1.1523, 0.050000, 0], [-1.0063, 1.1523, 0.050000, 0], [0.9925, 1.1523, 0.250000, 1], [-1.5572, -0.2660, 0.054545, 2],
      [-1.3715, -0.5516, 0.054545, 2], [-1.1193, -0.7910, 0.054545, 2], [-0.8140, -0.9717, 0.054545, 2], [-0.4717, -1.0840, 0.054545, 2], [-0.1103, -1.1221, 0.054545, 2],
      [0.2511, -1.0840, 0.054545, 2], [0.5935, -0.9717, 0.054545, 2], [0.8988, -0.7910, 0.054545, 2], [1.1509, -0.5516, 0.054545, 2], [1.3367, -0.2660, 0.054545, 2]];
    const SPREAD = 0.09;
    // Everyone who passes x at time t: how likely each blob is as the destination, the average data point,
    // the average noise, the average velocity (wind) and the score.
    const crowd = (x, t) => {
      const v = (1 - t) ** 2 + (t * SPREAD) ** 2, l = FACE.map(b => Math.log(b[2]) - ((x[0] - t * b[0]) ** 2 + (x[1] - t * b[1]) ** 2) / 2 / v);
      const top = Math.max(...l), e = l.map(q => Math.exp(q - top)), s = e.reduce((p, q) => p + q), share = e.map(q => q / s), d = [0, 0], n = [0, 0];
      FACE.forEach((b, i) => [0, 1].forEach(k => { const gap = x[k] - t * b[k]; d[k] += share[i] * (b[k] + t * SPREAD ** 2 / v * gap); n[k] += share[i] * (1 - t) / v * gap; }));
      return { share, data: d, noise: n, wind: d.map((q, k) => q - n[k]), score: n.map(q => -q / (1 - t)) };
    };
    const trip = (x, N) => { const way = [x]; for (let i = 0; i < N; i++) { const w = crowd(x, i / N).wind; x = x.map((v, k) => v + w[k] / N); way.push(x); } return way; };
    // The picture: 400 units wide, from -3 to 3.
    const X = v => 200 + v * 66, Y = v => 200 - v * 66;
    const dot = (p, r, fill, more = {}) => make("circle", { cx: X(p[0]).toFixed(1), cy: Y(p[1]).toFixed(1), r, fill, ...more });
    const line = (p, q, stroke, more = {}) => make("line", { x1: X(p[0]), y1: Y(p[1]), x2: X(q[0]), y2: Y(q[1]), stroke, "stroke-width": 2, ...more });
    const arrowTo = (p, q, stroke, width = 2.5) => {
      const g = make("g"), a = [X(p[0]), Y(p[1])], b = [X(q[0]), Y(q[1])], n = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, u = [(b[0] - a[0]) / n, (b[1] - a[1]) / n];
      const h = Math.min(8, n / 2), m = [b[0] - u[0] * h, b[1] - u[1] * h];
      g.append(make("line", { x1: a[0], y1: a[1], x2: m[0], y2: m[1], stroke, "stroke-width": width }),
        make("path", { d: `M${b[0]} ${b[1]} L${m[0] - u[1] * h / 2} ${m[1] + u[0] * h / 2} L${m[0] + u[1] * h / 2} ${m[1] - u[0] * h / 2} z`, fill: stroke }));
      return g;
    };
    const frame = () => make("rect", { x: 1, y: 1, width: 398, height: 398, rx: 6, fill: "none", stroke: C.grey, "stroke-opacity": .4 });
    const blobs = (strength = .16) => FACE.map(b => dot(b, 2 * 66 * SPREAD, C.data, { "fill-opacity": strength }));
    const wrap = (x, y, text, chars, more = {}) => {
      const g = make("text", { x, y, ...more }); let row = "", n = 0;
      const put = () => { g.append(make("tspan", { x, dy: n++ ? 15 : 0 }, row)); row = ""; };
      text.split(" ").forEach(w => { if ((row + " " + w).length > chars) put(); row = row ? row + " " + w : w; }); put(); g.rows = n; return g;
    };
    """

    BASE_CSS = """
    .bd { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); }
    .bd svg { width: 100%; max-width: 740px; display: block; touch-action: pan-y; }
    .bd svg text { font-size: 12px; fill: light-dark(#59606b, #a9b0ba); }
    .bd svg text.big { font-size: 15px; font-weight: 700; fill: light-dark(#1f2328, #e6e6e6); }
    .bd .handle { cursor: grab; touch-action: none; stroke: light-dark(#fff, #181c1a); stroke-width: 2; }
    .bd .handle:focus { outline: 2px solid #8b5cf6; outline-offset: 2px; }
    .bd button { font: inherit; color: inherit; background: none; cursor: pointer;
      border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .bd button[aria-pressed=true] { background: #8b5cf633; border-color: #8b5cf6; }
    .bd button:disabled { opacity: .35; cursor: default; }
    .bd .bar { display: flex; flex-wrap: wrap; gap: 8px 14px; margin: 4px 0 8px; align-items: center; }
    .bd .bar label { display: flex; align-items: center; gap: 7px; }
    .bd .bar input { width: 120px; accent-color: #8b5cf6; }
    .bd .bar b { min-width: 34px; font-variant-numeric: tabular-nums; }
    .bd .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; max-width: 740px; }
    """


@app.function(hide_code=True)
def face():
    """The data: 15 small round blobs that form a winking face. Returns centres, weights, spread, island of each blob."""
    wink = [(-0.95 + 0.15 * i, 0.75) for i in range(3)]
    mouth = [(1.15 * math.sin(a), 0.15 - 1.05 * math.cos(a)) for a in np.linspace(-1.15, 1.15, 11)]
    centres = np.array([*wink, (0.8, 0.75), *mouth])
    weights = np.array([0.05] * 3 + [0.25] + [0.6 / 11] * 11)
    centres = centres - weights @ centres
    size = math.sqrt((weights @ centres**2).mean())
    return centres / size, weights, 0.09, np.array([0] * 3 + [1] + [2] * 11)


@app.function(hide_code=True)
def draw_data(n, rng):
    """n points of the face."""
    centres, weights, spread, _ = face()
    return centres[rng.choice(len(weights), n, p=weights)] + spread * rng.normal(size=(n, 2))


@app.function(hide_code=True)
def exact_velocity(x, t):
    """The average of (data - noise) over all straight walkers that pass x at time t, with random pairs."""
    centres, weights, spread, _ = face()
    var = (1 - t) ** 2 + (t * spread) ** 2
    gap = x[:, None] - t * centres[None]
    logs = np.log(weights) - (gap**2).sum(-1) / (2 * var)
    share = np.exp(logs - logs.max(1, keepdims=True))
    share /= share.sum(1, keepdims=True)
    pull = (t * spread**2 - (1 - t)) / var
    return (share[..., None] * (centres[None] + pull * gap)).sum(1)


@app.function(hide_code=True)
def flow(velocity, start, steps, record=False):
    """Follow the wind from t = 0 (noise) to t = 1 (data) in equal Euler steps."""
    x, path = start.copy(), [start.copy()]
    for k in range(steps):
        x = x + velocity(x, k / steps) / steps
        path.append(x)
    return np.array(path) if record else x


@app.function(hide_code=True)
def island_shares(x):
    """Share of points near the wink, the eye, the mouth, and elsewhere."""
    centres, _, spread, island = face()
    d = ((x[:, None] - centres[None]) ** 2).sum(-1)
    near = d.min(1) < (4 * spread) ** 2
    kind = island[d.argmin(1)]
    return [float(((kind == k) & near).mean()) for k in range(3)] + [float((~near).mean())]


@app.function(hide_code=True)
def network(params, x, t):
    """Point and time in, a guess out. Returns every layer's output."""
    waves = np.asarray(t, dtype=np.float32)[:, None] * np.pi * np.array([0.5, 1, 2, 4], dtype=np.float32)
    outs = [np.concatenate([x, np.sin(waves), np.cos(waves)], axis=1).astype(np.float32)]
    for i in range(0, len(params), 2):
        h = outs[-1] @ params[i] + params[i + 1]
        outs.append(np.maximum(h, 0) if i < len(params) - 2 else h)
    return outs


@app.function(hide_code=True)
def as_velocity(guess, x, t, kind):
    """Turn a guess of the velocity, the data or the noise into a velocity."""
    if kind == "data":
        return (guess - x) / np.maximum(1 - t, 0.05)
    if kind == "noise":
        return (x - guess) / np.maximum(t, 0.05)
    return guess


@app.function(hide_code=True)
def train(pairs, dims=2, kind="velocity", steps=800, batch=128, width=64, seed=0, rate=4e-3, begin=None):
    """Flow matching. pairs(n, rng) gives n (noise, data) pairs; the loss is always the miss in velocity."""
    rng = np.random.default_rng(seed)
    if begin is None:
        params = []
        for a, b in pairwise([dims + 8, width, width, width, dims]):
            params += [(rng.normal(size=(a, b)) * math.sqrt(2 / a)).astype(np.float32), np.zeros(b, np.float32)]
        params[-2] *= 0.1
    else:
        params = [p.copy() for p in begin]
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    slow, losses = [p.copy() for p in params], []
    for k in range(1, steps + 1):
        noise, data = pairs(batch, rng)
        t = rng.random((batch, 1))
        x = (1 - t) * noise + t * data
        outs = network(params, x, t[:, 0])
        miss = as_velocity(outs[-1], x, t, kind) - (data - noise)
        losses.append(float((miss**2).sum(1).mean()))
        slope = {"velocity": 1, "data": 1 / np.maximum(1 - t, 0.05), "noise": -1 / np.maximum(t, 0.05)}[kind]
        back = (2 * miss * slope / batch).astype(np.float32)
        for i in range(len(params) - 2, -1, -2):
            grads = [outs[i // 2].T @ back, back.sum(0)]
            back = (back @ params[i].T) * (outs[i // 2] > 0)
            for j, g in zip((i, i + 1), grads, strict=True):
                m[j] += 0.1 * (g - m[j])
                v[j] += 0.01 * (g * g - v[j])
                fix = math.sqrt(1 - 0.99**k) / (1 - 0.9**k)
                params[j] = params[j] - rate * (1 - (k - 1) / steps) * fix * m[j] / (np.sqrt(v[j]) + 1e-8)
        fade = min(0.99, k / (k + 10))
        slow = [fade * s + (1 - fade) * p for s, p in zip(slow, params, strict=True)]
    return slow, losses


@app.function(hide_code=True)
def wind(params, kind="velocity"):
    """A trained network as a velocity function."""
    return lambda x, t: as_velocity(network(params, x, np.full(len(x), t))[-1], x, t, kind)


@app.function(hide_code=True)
def random_pairs(n, rng):
    """Noise and data that know nothing of each other."""
    return rng.normal(size=(n, 2)), draw_data(n, rng)


@app.function(hide_code=True)
def fixed_pairs(noise, data):
    """Draw from a stored set of partners."""

    def pick(n, rng):
        k = rng.integers(0, len(noise), n)
        return noise[k], data[k]

    return pick


@app.class_definition(hide_code=True)
class PassingCrowd(anywidget.AnyWidget):
    """Who walks through this spot at this time? Their average heading is the wind; their average noise gives the score."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, svg, art } = shell(el, "0 0 740 402", "fm-crowd");
      const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const knob = range("time t", 0, .95, .01, model.get("t"), v => set("t", v));
      const looks = [["wind", "Average heading (wind)"], ["score", "Average noise (score)"]].map(([k, n]) => { const b = button(n, () => set("look", k)); b.k = k; return b; });
      bar.append(knob.row, ...looks);
      const grip = make("circle", { r: 9, class: "handle", fill: C.grey, tabindex: 0, role: "slider", "aria-label": "the spot" }); svg.append(grip);
      const put = p => set("dot", p.map(v => +clamp(v, -2.6, 2.6).toFixed(3)));
      follow(svg, grip, (x, y) => put([(x - 200) / 66, (200 - y) / 66])); arrows(grip, (a, b) => put([model.get("dot")[0] + a / 10, model.get("dot")[1] + b / 10]));
      const draw = () => {
        const t = model.get("t"), p = model.get("dot"), look = model.get("look"), q = crowd(p, t), out = [...blobs(), frame()];
        knob.input.value = t; knob.out.textContent = t.toFixed(2); looks.forEach(b => b.setAttribute("aria-pressed", b.k === look));
        const clip = make("clipPath", { id: "fm-clip" }), all = make("g", { "clip-path": "url(#fm-clip)" }); clip.append(make("rect", { x: 1, y: 1, width: 398, height: 398 })); out.push(clip, all);
        FACE.forEach((b, i) => {
          const v = (1 - t) ** 2 + (t * SPREAD) ** 2, gap = [0, 1].map(k => p[k] - t * b[k]), from = gap.map(g => (1 - t) / v * g), goal = gap.map((g, k) => b[k] + t * SPREAD ** 2 / v * g), o = Math.min(1, .06 + 1.6 * q.share[i]);
          if (q.share[i] < .004) return;
          all.append(line(from, p, C.noise, { "stroke-opacity": o, "stroke-width": 1.6 }), line(p, goal, C.data, { "stroke-opacity": o, "stroke-width": 1.6 }), dot(from, 4, C.noise, { "fill-opacity": o }), dot(goal, 4.5, C.data, { "fill-opacity": o }));
        });
        const v = look === "wind" ? q.wind : q.score, n = Math.hypot(...v), k = clamp((look === "wind" ? .5 : .3) * n, .4, 1.5) / (n || 1);
        all.append(arrowTo(p, p.map((z, i) => z + k * v[i]), C.wind, 4.5));
        grip.setAttribute("cx", X(p[0])); grip.setAttribute("cy", Y(p[1]));
        const isle = [0, 0, 0]; FACE.forEach((b, i) => isle[b[3]] += q.share[i]);
        out.push(make("text", { x: 424, y: 28, class: "big" }, "Where are the people here going?"));
        ["wink", "eye", "mouth"].forEach((name, i) => out.push(make("text", { x: 424, y: 58 + 24 * i }, name), make("rect", { x: 470, y: 46 + 24 * i, width: Math.max(1, 180 * isle[i]), height: 14, rx: 3, fill: C.data, "fill-opacity": .75 }), make("text", { x: 480 + 180 * isle[i], y: 58 + 24 * i }, `${(100 * isle[i]).toFixed(0)}%`)));
        const f = a => `(${a.map(z => z.toFixed(2)).join(", ")})`;
        out.push(make("text", { x: 424, y: 150 }, `average data: ${f(q.data)}`), make("text", { x: 424, y: 170 }, `average noise: ${f(q.noise)}`),
          make("text", { x: 424, y: 200, class: "big", style: `fill:${C.wind}` }, look === "wind" ? `wind = data − noise = ${f(q.wind)}` : `score = −noise/(1 − t) = ${f(q.score)}`),
          wrap(424, 232, look === "wind" ? "Every person walks straight from an orange noise point to a blue data point. The green arrow is their average heading." : "The same people, another average: only where they came from. The arrow points away from that noise, towards denser ground.", 46));
        art.replaceChildren(...out);
        const top = Math.max(...isle);
        say.textContent = t < .05 ? "At the start nobody's destination shows: everyone, everywhere, is mixed, and the wind just points at the centre of the face." : top > .97 ? "Nearly everyone here is going to the same part of the face, so the average is a clear direction." : "People with different goals meet here. The average heading may belong to none of them.";
      };
      return listen(model, ["t", "dot", "look"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    t = traitlets.Float(0.45).tag(sync=True)
    dot = traitlets.List([0.95, -0.15]).tag(sync=True)
    look = traitlets.Unicode("wind").tag(sync=True)


@app.class_definition(hide_code=True)
class TwoClocks(anywidget.AnyWidget):
    """The same journeys drawn by diffusion and by flow matching."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, svg, art } = shell(el, "0 0 740 402", "fm-clocks");
      const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const knob = range("flow time t", 0, 1, .01, model.get("t"), v => set("t", v));
      const who = [["crowd", "Learned wind"], ["one", "Single walkers, known goal"]].map(([k, n]) => { const b = button(n, () => set("who", k)); b.k = k; return b; });
      bar.append(knob.row, ...who, button("New starts", () => { roll(); draw(); }));
      // Each panel is 350 wide.
      const P = (p, side) => [175 + 390 * side + 58 * p[0], 185 - 58 * p[1]], size = t => Math.hypot(t, 1 - t), N = 80;
      let runs = [];
      const roll = () => { runs = Array.from({ length: 9 }, () => { const e = [gauss(), gauss()].map(v => clamp(v, -2.2, 2.2)); let u = Math.random(), goal = FACE[0]; for (const b of FACE) if ((u -= b[2]) <= 0) { goal = b; break; } return { crowd: trip(e, N), one: Array.from({ length: N + 1 }, (_, i) => [0, 1].map(k => (1 - i / N) * e[k] + i / N * goal[k])) }; }); };
      roll();
      // DDPM's schedule, to translate the time.
      const abar = [1]; for (let n = 1; n <= 1000; n++) abar.push(abar[n - 1] * (1 - 1e-4 - (.02 - 1e-4) * (n - 1) / 999));
      const draw = () => {
        const t = model.get("t"), mode = model.get("who"), i = Math.round(t * N), out = []; knob.input.value = t; knob.out.textContent = t.toFixed(2); who.forEach(b => b.setAttribute("aria-pressed", b.k === mode));
        [0, 1].forEach(side => {
          out.push(make("rect", { x: 1 + 390 * side, y: 26, width: 348, height: 318, rx: 6, fill: "none", stroke: C.grey, "stroke-opacity": .4 }), make("text", { x: 1 + 390 * side, y: 16, class: "big" }, side ? "Flow matching" : "Diffusion (DDIM's path)"));
          FACE.forEach(b => { const q = P(b, side); out.push(make("circle", { cx: q[0], cy: q[1], r: 10, fill: C.data, "fill-opacity": .16 })); });
          runs.forEach(r => {
            const at = j => { const k = side ? 1 : size(j / N); return P(r[mode][j].map(v => v / k), side); }, way = r[mode].map((_, j) => at(j)), a = at(0), b = at(i);
            out.push(make("polyline", { points: path(way), fill: "none", stroke: C.wind, "stroke-width": 1.6, "stroke-opacity": .7 }), make("circle", { cx: a[0], cy: a[1], r: 3.5, fill: C.noise }), make("circle", { cx: b[0], cy: b[1], r: 5.5, fill: i === N ? C.data : C.grey, stroke: "#fff", "stroke-width": 1 }));
          });
        });
        const keep = (t / size(t)) ** 2; let n = 0; while (n < 1000 && abar[n + 1] >= keep) n++;
        out.push(make("text", { x: 1, y: 366 }, `x = ${(t / size(t)).toFixed(2)} data + ${((1 - t) / size(t)).toFixed(2)} noise`), make("text", { x: 1, y: 386, style: `fill:${C.time}` }, t < .01 ? "DDPM's clock: beyond step 1000" : `DDPM's clock: about step ${n} of 1000`),
          make("text", { x: 391, y: 366 }, `x = ${t.toFixed(2)} data + ${(1 - t).toFixed(2)} noise`), make("text", { x: 391, y: 386, style: `fill:${C.time}` }, `flow clock: t = ${t.toFixed(2)}`));
        art.replaceChildren(...out);
        say.textContent = mode === "one" ? "Known goal: a straight line on the right, an arc on the left. This is the only straightness flow matching gives for free." : "Learned wind: both sides bend, and every start reaches the same place on the face. At each moment, the left picture is the right one times " + (1 / size(t)).toFixed(2) + ".";
      };
      return listen(model, ["t", "who"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    t = traitlets.Float(0.5).tag(sync=True)
    who = traitlets.Unicode("crowd").tag(sync=True)


@app.class_definition(hide_code=True)
class GuessLine(anywidget.AnyWidget):
    """Noise, the seen point and data lie on one line: a miss in one guess becomes a miss in the others."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, svg, art } = shell(el, "0 0 740 340", "fm-guess");
      const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const knob = range("time t", .05, .95, .01, model.get("t"), v => set("t", v));
      const kinds = ["noise", "data", "velocity"].map(k => { const b = button(`guess the ${k}`, () => set("guess", k)); b.k = k; return b; });
      bar.append(knob.row, ...kinds);
      const e = [90, 250], d = [370, 250], M = 34;
      const grip = make("circle", { r: 9, class: "handle", fill: C.time, tabindex: 0, role: "slider", "aria-label": "the seen point" }); svg.append(grip);
      const put = v => set("t", +clamp(v, .05, .95).toFixed(3));
      follow(svg, grip, x => put((x - e[0]) / (d[0] - e[0]))); arrows(grip, a => put(model.get("t") + a / 50));
      const draw = () => {
        const t = model.get("t"), g = model.get("guess"), x = [e[0] + t * (d[0] - e[0]), 250], out = [];
        knob.input.value = t; knob.out.textContent = t.toFixed(2); kinds.forEach(b => b.setAttribute("aria-pressed", b.k === g));
        // The seen point is known, so (1 - t) * noise miss = -t * data miss, and velocity miss = data miss - noise miss.
        const miss = { velocity: { velocity: 1, data: 1 - t, noise: -t }, data: { data: 1, noise: -t / (1 - t), velocity: 1 / (1 - t) }, noise: { noise: -1, data: (1 - t) / t, velocity: 1 / t } }[g];
        const e2 = [e[0], e[1] - M * miss.noise], d2 = [d[0], d[1] - M * miss.data], bad = v => Math.abs(v) > 1.005 ? C.bad : C.wind;
        const box = make("clipPath", { id: "fm-box" }), all = make("g", { "clip-path": "url(#fm-box)" }); box.append(make("rect", { x: 0, y: 0, width: 420, height: 340 })); out.push(box, all);
        all.append(make("line", { x1: e[0], y1: e[1], x2: d[0], y2: d[1], stroke: C.grey, "stroke-width": 2 }), make("line", { x1: e2[0], y1: e2[1], x2: d2[0], y2: d2[1], stroke: C.wind, "stroke-width": 2.5, "stroke-dasharray": "6 4" }));
        [[e, e2, miss.noise], [d, d2, miss.data]].forEach(([p, q, m]) => all.append(make("line", { x1: p[0], y1: p[1], x2: q[0], y2: q[1], stroke: bad(m), "stroke-width": 4 }), make("circle", { cx: q[0], cy: q[1], r: 6, fill: "none", stroke: C.wind, "stroke-width": 2 })));
        all.append(make("circle", { cx: e[0], cy: e[1], r: 7, fill: C.noise }), make("circle", { cx: d[0], cy: d[1], r: 7, fill: C.data }));
        out.push(make("text", { x: e[0], y: 306, "text-anchor": "middle" }, "noise"), make("text", { x: d[0], y: 306, "text-anchor": "middle" }, "data"), make("text", { x: x[0], y: 280, "text-anchor": "middle", style: `fill:${C.time}` }, "seen"));
        grip.setAttribute("cx", x[0]); grip.setAttribute("cy", x[1]);
        out.push(make("text", { x: 440, y: 28, class: "big" }, "The network's guess is off by 1."), make("text", { x: 440, y: 48 }, "How far off is each quantity then?"));
        ["noise", "data", "velocity"].forEach((k, i) => { const m = Math.abs(miss[k]), y = 86 + 46 * i; out.push(make("text", { x: 440, y, class: k === g ? "big" : "", style: "font-size:13px" }, k + (k === g ? " (guessed)" : " (computed)")), make("rect", { x: 440, y: y + 7, width: Math.max(2, Math.min(220, 40 * m)), height: 12, rx: 3, fill: bad(m), "fill-opacity": .85 }), make("text", { x: 448 + Math.max(2, Math.min(220, 40 * m)), y: y + 18 }, m.toFixed(2) + (40 * m > 220 ? " →" : ""))); });
        out.push(wrap(440, 250, "Grey: the truth. Dashed: what the guess implies. Both lines must pass through the violet point, because that point is seen, not guessed.", 44));
        art.replaceChildren(...out);
        say.textContent = g === "velocity" ? "Velocity: the two others are never further off than the guess itself, at any time. Drag the violet point to check." : g === "noise" ? (t < .3 ? "Near pure noise, a noise guess says almost nothing about the data: a small miss becomes a huge one. This is the first step of sampling!" : "In later stages a noise guess is fine. Now drag the violet point towards the noise.") : (t > .7 ? "Near the data, dividing by 1 − t magnifies a miss. Yet the remaining trip is short, so the picture itself is hardly harmed." : "A data guess is safest near pure noise. Now drag the violet point towards the data.");
      };
      return listen(model, ["t", "guess"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    t = traitlets.Float(0.2).tag(sync=True)
    guess = traitlets.Unicode("noise").tag(sync=True)


@app.class_definition(hide_code=True)
class Untangle(anywidget.AnyWidget):
    """Six strings between starts and goals: swap partners until nothing crosses."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, svg, art } = shell(el, "0 0 740 290", "fm-knot");
      const START = [3, 5, 1, 4, 0, 2], H = i => 30 + i * 46;
      let to = START.slice(), held = null, swaps = 0;
      bar.append(button("Swap one crossing", () => { for (let i = 0; i < 6; i++) for (let j = i + 1; j < 6; j++) if (to[i] > to[j]) { swap(i, j); return; } }), button("Tangle again", () => { to = START.slice(); held = null; swaps = 0; draw(); }));
      const swap = (i, j) => { [to[i], to[j]] = [to[j], to[i]]; held = null; swaps++; draw(); };
      const tap = i => { if (held === null) { held = i; draw(); } else if (held === i) { held = null; draw(); } else swap(held, i); };
      const draw = () => {
        const out = []; let cost = 0, cross = 0;
        for (let i = 0; i < 6; i++) { cost += (to[i] - i) ** 2; for (let j = i + 1; j < 6; j++) cross += to[i] > to[j]; }
        to.forEach((g, i) => out.push(make("line", { x1: 60, y1: H(i), x2: 400, y2: H(g), stroke: held === i ? C.time : C.wind, "stroke-width": held === i ? 4 : 2.5 })));
        for (let i = 0; i < 6; i++) {
          const peg = make("circle", { cx: 60, cy: H(i), r: 11, fill: C.noise, stroke: held === i ? C.time : "none", "stroke-width": 4, tabindex: 0, role: "button", "aria-label": `start ${i + 1}`, style: "cursor:pointer" });
          peg.addEventListener("click", () => tap(i)); peg.addEventListener("keydown", q => { if (q.key === "Enter" || q.key === " ") { q.preventDefault(); tap(i); svg.querySelectorAll("[role=button]")[i].focus(); } });
          out.push(peg, make("circle", { cx: 400, cy: H(i), r: 9, fill: C.data }));
        }
        out.push(make("text", { x: 440, y: 40, class: "big" }, `crossings: ${cross}`), make("text", { x: 440, y: 72, class: "big" }, `travel cost: ${cost}`), make("rect", { x: 440, y: 84, width: Math.max(1, cost * 5), height: 14, rx: 3, fill: cost ? C.bad : C.wind }),
          make("text", { x: 440, y: 126 }, `swaps: ${swaps}`), wrap(440, 160, "Cost: each string's height difference, squared, then added up. Click two orange starts to swap their goals.", 42));
        art.replaceChildren(...out);
        say.textContent = held !== null ? "Now click the start it should swap goals with." : cross ? "Every goal keeps exactly one visitor, whatever you swap: the crowd at the end never changes, only who goes where." : "Untangled: no crossings, lowest possible cost. One wind can now blow every walker straight home.";
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Straighten(anywidget.AnyWidget):
    """One coordinate against time: random pairs, the flow they teach, and the flow after reflow."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, svg, art } = shell(el, "0 0 740 340", "fm-straight");
      const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const M = [[-1.527, .3], [.655, .7]], W = .1, H = v => 150 - v * 50, Q = t => 60 + t * 460, n = 28;
      const wind = (x, t) => { const v = (1 - t) ** 2 + (t * W) ** 2, l = M.map(([m, w]) => Math.log(w) - (x - t * m) ** 2 / 2 / v), k = Math.max(...l), e = l.map(q => Math.exp(q - k)), s = e[0] + e[1]; return M.reduce((a, [m], i) => a + e[i] / s * (m + (t * W * W - (1 - t)) / v * (x - t * m)), 0); };
      const go = (x, N) => { const way = [x]; for (let i = 0; i < N; i++) { x += wind(x, i / N) / N; way.push(x); } return way; };
      let start, goal, partner;
      const roll = () => { start = Array.from({ length: n }, () => clamp(gauss(), -2.6, 2.6)); goal = start.map(() => M[Math.random() < .3 ? 0 : 1][0] + W * gauss()); partner = start.map(x => go(x, 300)[300]); };
      roll();
      const modes = [["pairs", "1. Random pairs"], ["flow", "2. Flow"], ["reflow", "3. Reflow"]].map(([k, t]) => { const b = button(t, () => set("mode", k)); b.k = k; return b; });
      const sizes = [1, 2, 4, 8, 16, 300], knob = range("steps", 0, 5, 1, 0, v => set("steps", sizes[v]));
      bar.append(...modes, knob.row, button("New crowd", () => { roll(); draw(); }));
      const draw = () => {
        const mode = model.get("mode"), N = model.get("steps"), out = []; knob.input.value = sizes.indexOf(N); knob.out.textContent = N; knob.input.disabled = mode === "pairs"; modes.forEach(b => b.setAttribute("aria-pressed", b.k === mode));
        M.forEach(([m, w]) => out.push(make("rect", { x: 526, y: H(m + 2 * W), width: 14, height: 200 * W, rx: 3, fill: C.data, "fill-opacity": .3 }), make("text", { x: 548, y: H(m) + 4 }, `${w * 100}% of the data`)));
        let lost = 0, cost = 0;
        start.forEach((x, i) => {
          // After reflow the pairs no longer cross, so the learned wind follows each pair's straight line at any step count.
          const way = mode === "pairs" ? [x, goal[i]] : mode === "flow" ? go(x, N) : Array.from({ length: N + 1 }, (_, j) => x + j / N * (partner[i] - x)), end = way[way.length - 1], bad = Math.min(...M.map(([m]) => Math.abs(end - m))) > 4 * W;
          lost += bad; cost += (end - x) ** 2 / n;
          out.push(make("polyline", { points: path(way.map((v, j) => [Q(j / (way.length - 1)), H(v)])), fill: "none", stroke: mode === "pairs" ? C.grey : C.wind, "stroke-width": 1.5, "stroke-opacity": .75 }), make("circle", { cx: Q(0), cy: H(x), r: 3.5, fill: C.noise }), make("circle", { cx: Q(1), cy: H(end), r: 4, fill: bad ? C.bad : C.data }));
        });
        out.push(make("text", { x: 60, y: 332 }, "t = 0: noise"), make("text", { x: 520, y: 332, "text-anchor": "end" }, "t = 1: data"), make("text", { x: 556, y: 24, class: "big" }, `lost: ${lost} of ${n}`), make("text", { x: 556, y: 44 }, `mean cost: ${cost.toFixed(2)}`));
        art.replaceChildren(...out);
        say.textContent = mode === "pairs" ? "Training trips: straight, but tangled. Where they cross, a wind can only blow one way: the average." : mode === "flow" ? (N < 4 ? "The wind at the start only knows the average of all goals, so with few steps everyone lands in between (red). Add steps." : lost ? "Some walkers noticed their goal too late (red). Add steps." : "With enough steps the walkers bend around each other, never cross, and arrive. Each start now has a fixed goal.") : "New training trips: each start goes straight to where the flow took it. Nothing crosses, so a perfect wind is straight and even one step lands right.";
      };
      return listen(model, ["mode", "steps"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    mode = traitlets.Unicode("flow").tag(sync=True)
    steps = traitlets.Int(300).tag(sync=True)


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height))


@app.function(hide_code=True)
def drawing(width, height, body):
    """An SVG picture that follows the page's text colour."""
    return mo.Html(
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;max-width:{width}px;display:block;'
        f'font:12px system-ui,sans-serif" fill="currentColor">{body}</svg>'
    )


@app.function(hide_code=True)
def scatter(x, title, color=None, size=215, start=None):
    """A crowd of points as SVG, over the pale blobs of the true face; start: draw some trips from there."""
    centres, _, spread, _ = face()
    put = lambda v: size / 2 + v * size / 6
    body = "".join(
        f'<circle cx="{put(a):.1f}" cy="{put(-b):.1f}" r="{2 * spread * size / 6:.1f}" fill="{BLUE}" fill-opacity=".16"/>'
        for a, b in centres
    )
    if start is not None:
        body += "".join(
            f'<line x1="{put(a):.1f}" y1="{put(-b):.1f}" x2="{put(c):.1f}" y2="{put(-d):.1f}" stroke="{GREEN}" stroke-opacity=".3"/>'
            for (a, b), (c, d) in zip(start[:60], x[:60], strict=True)
        )
    body += "".join(
        f'<circle cx="{put(a):.1f}" cy="{put(-b):.1f}" r="1.8" fill="{color or BLUE}" fill-opacity=".8"/>'
        for a, b in np.clip(np.nan_to_num(x), -2.95, 2.95)
    )
    return mo.Html(
        f'<div style="width:{size}px"><div style="font:600 13px system-ui,sans-serif;margin-bottom:6px">{title}</div>'
        f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}">'
        f'<rect x=".5" y=".5" width="{size - 1}" height="{size - 1}" rx="5" fill="none" stroke="{GREY}" stroke-opacity=".5"/>{body}</svg></div>'
    )


@app.function(hide_code=True)
def say_shares(x):
    """The shares of the islands as a short text."""
    wink, eye, mouth, lost = island_shares(x)
    return f"wink {wink:.0%}, eye {eye:.0%}, mouth {mouth:.0%}, lost {lost:.0%}"


@app.function(hide_code=True)
def shorter_pairs(noise, data, rng, rounds=1500):
    """Let random couples swap partners whenever that shortens their two trips."""
    data, n = data.copy(), len(noise) // 2
    for _ in range(rounds):
        order = rng.permutation(len(noise))
        i, j = order[:n], order[n : 2 * n]
        swap = ((noise[i] - noise[j]) * (data[j] - data[i])).sum(1) > 0
        i, j = i[swap], j[swap]
        data[i], data[j] = data[j], data[i]
    return data


@app.function(hide_code=True)
def start_points(shape, n, rng):
    """n points of a starting crowd: Gaussian noise, a ring or a chequerboard."""
    if shape == "noise":
        return rng.normal(size=(n, 2))
    if shape == "ring":
        angle = rng.random(n) * 2 * np.pi
        return 1.6 * np.stack([np.cos(angle), np.sin(angle)], 1) + 0.05 * rng.normal(size=(n, 2))
    row, column = rng.integers(0, 4, n), rng.integers(0, 2, n)
    return np.stack([2 * column + row % 2, row], 1) - 2 + rng.random((n, 2))


@app.function(hide_code=True)
def run_reader_code(source, name, calls, limit=20000):
    """Run the reader's function on each set of arguments; stops endless loops."""
    scope, steps = {"math": math}, 0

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


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Flow matching and reflow

    Diffusion models take many small steps from noise to data. **Flow matching** learns a wind that carries noise there, and
    **reflow** straightens that wind until one step is enough.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Average the crowd<br/>(score and flow matching)"] -->|"one average can be<br/>computed from the other"| B["2. Same river,<br/>another clock"]
        B -->|"so a network may<br/>guess any of them"| C["3. What should<br/>it guess?"]
        C -->|"even a perfect<br/>guess bends"| D["4. Re-pair<br/>(reflow)"]
        D -->|"pairs and starts were<br/>free all along"| E["5. New freedoms"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.hstack(
        [
            scatter(draw_data(400, np.random.default_rng(0)), "The data: 400 points"),
            mo.md("""
            **The running example.** The data are points that form a winking face: 15% in the wink, 25% in the eye, 60% in the
            mouth. The goal is to make *new* points of it, starting from noise.

            This page follows [Diffusion models: DDPM and DDIM](diffusion_ddpm_ddim.html), but can be read alone. Here time runs from
            **noise at t = 0 to data at t = 1**, the opposite of diffusion's habit.

            Colours: <b style="color:#257de0">data</b>, <b style="color:#e8650a">noise (the start)</b>,
            <b style="color:#0f9d76">the wind, or a guess of it</b>, <b style="color:#8b5cf6">time</b>, <b style="color:#e5383b">wrong</b>.
            """).style(max_width="430px"),
        ],
        justify="start",
        align="center",
        gap=1.5,
    )
    return


@app.cell(hide_code=True)
def _():
    mix = mo.ui.slider(0, 1, 0.05, value=0.3, label="time t", show_value=True)
    return (mix,)


@app.cell(hide_code=True)
def _(mix):
    _x = 60 + 280 * mix.value
    mo.accordion(
        {
            "Optional refresher: mixing two points": mo.vstack(
                [
                    mo.md(
                        "$x = (1-t)\\,\\text{noise} + t\\,\\text{data}$ is a walk along the straight line from noise to data. Its **velocity**, distance per time, is always $\\text{data} - \\text{noise}$."
                    ),
                    mix,
                    drawing(
                        400,
                        60,
                        f'<line x1="60" y1="24" x2="340" y2="24" stroke="{GREY}" stroke-width="2"/><circle cx="60" cy="24" r="7" fill="{ORANGE}"/>'
                        f'<circle cx="340" cy="24" r="7" fill="{BLUE}"/><circle cx="{_x:.0f}" cy="24" r="7" fill="{VIOLET}"/>'
                        f'<text x="60" y="50" text-anchor="middle">noise</text><text x="340" y="50" text-anchor="middle">data</text>',
                    ),
                    mo.md(f"x = {1 - mix.value:.2f} · noise + {mix.value:.2f} · data"),
                ]
            ),
            "Optional refresher: the average that is left when you can't know": mo.md(r"""
            Someone rolls a die and tells you only "it's even". The average of what remains is $(2 + 4 + 6)/3 = 4$. Such an average *given
            what you see* is written $E[\,\cdot \mid \text{seen}]$.
            """),
            "Optional refresher: slope, logarithm and density": mo.md(r"""
            The **density** $p(x)$ says how crowded a place is. The slope of its logarithm, $p'/p$, is the rise *relative* to the height.
            For a bell curve $p \propto e^{-x^2/2v}$ it is $-x/v$, an arrow back to the centre. In two dimensions there is one slope per direction; together they make an arrow.
            """),
            "Optional refresher: following a wind in steps (Euler's method)": mo.md(r"""
            To follow a wind, look at it, walk straight for a short time, and look again: $x \leftarrow x + \text{wind}(x, t)\,\Delta t$. Each look costs one
            network call. If the wind never changes along your path, a single step is exact.
            """),
            "Optional refresher: training a network": mo.md("""
            A network is a function with many adjustable numbers, its weights. Training shows it an example, measures the miss (the
            **loss**) and moves every weight a little in the direction that makes the loss smaller. Repeat many times.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Average the crowd: score matching and flow matching

    Give every noise point a random data point as its goal and let all of them walk straight there. **Drag the grey spot** and the
    time: who passes, and which way do they go on average?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(PassingCrowd()),
            mo.callout(
                mo.md(
                    "**Two averages of one crowd.** *Flow matching* learns the average heading, the **wind**. *Score matching*, the engine of diffusion, "
                    "learns the average noise, which gives the **score**: the arrow towards denser ground."
                ),
                kind="info",
            ),
            mo.md(
                "Nobody can compute these averages for real photos. The trick shared by both methods: **you don't have to.** Show the network "
                "single walkers, and squared error makes it learn the average by itself."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Why single walkers are enough": proof(
                [
                    (r"E\,(g - u)^2", "g: the network's guess at one spot; u: the walkers' headings there"),
                    (r"= E\,(g - m + m - u)^2", "m: their average heading, which we don't know"),
                    (r"= (g - m)^2 + E\,(m - u)^2", "the mixed term vanishes: m − u is 0 on average"),
                    (r"\text{smallest at } g = m", "the second part doesn't depend on g: call it the crossing"),
                ]
            ),
            "Why one wind can replace the crowd": proof(
                [
                    (r"\text{traffic} = \sum p_i\, u_i", "people per step past a spot: density times velocity, per goal i"),
                    (r"= p \cdot \frac{\sum p_i\, u_i}{p}", "p: everybody's density together"),
                    (r"= p \cdot \text{wind}", "the fraction is the average heading"),
                    (r"\text{same traffic} \Rightarrow \text{same crowd}", "a crowd changes only by who flows in and out"),
                ]
            ),
            "Why average noise gives the score": proof(
                [
                    (r"\frac{p'}{p} = \frac{\sum p_i'}{p}", "p is the sum of one bell per goal i"),
                    (r"= \sum \frac{p_i}{p} \cdot \frac{p_i'}{p_i}", "multiply and divide by the bell"),
                    (r"\frac{p_i'}{p_i} = -\frac{x - t\, d_i}{(1-t)^2}", "slope of a bell with centre t·d and spread 1 − t"),
                    (r"= -\frac{\text{noise}_i}{1-t}", "because x − t·d is (1 − t) times the noise"),
                    (r"\text{score} = -\frac{E[\text{noise} | x]}{1-t}", "the sum is an average over the people at x"),
                ],
                height=225,
            ),
            "The training code": mo.md("""
            ```python
            def flow_matching_loss(model, data):
                noise = torch.randn_like(data)
                t = torch.rand(len(data), *[1] * (data.dim() - 1))     # one time per example
                x = (1 - t) * noise + t * data                         # a spot on a straight walk
                return ((model(x, t.flatten()) - (data - noise)) ** 2).mean()

            @torch.no_grad()
            def sample(model, x, steps=20):                            # x: noise to start from
                for k in range(steps):
                    t = torch.full((len(x),), k / steps)
                    x = x + model(x, t) / steps                        # Euler: walk with the wind
                return x
            ```
            DDPM's loss has the same shape, but the answer is `noise` and the mixing uses its own schedule.
            """),
            "A short history": mo.md("""
            [Hyvärinen (2005)](https://jmlr.org/papers/v6/hyvarinen05a.html) learned scores without knowing the density.
            [Vincent (2011)](https://doi.org/10.1162/NECO_a_00142) found the shortcut above for noisy data: *denoising* score matching, which diffusion uses.
            [Flow matching](https://arxiv.org/abs/2210.02747) and [rectified flow](https://arxiv.org/abs/2209.03003) (2022) play the same trick with velocities.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. The same river, another clock

    Section 1 took two averages of one crowd. So how different are the two methods? Here both follow their own perfect arrows from the same
    starts. **Move the time**, then compare with *single walkers*.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(TwoClocks()),
            mo.callout(
                mo.md(
                    r"**With Gaussian noise and random pairs, flow matching *is* diffusion**, drawn at another scale and with another clock. "
                    "Both send each noise point to the same place.\n\n"
                    r"$$\text{wind} = \frac{x + (1-t)\,\text{score}}{t}$$"
                ),
                kind="success",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "From score to wind": proof(
                [
                    (r"x = (1-t)\, n + t\, d", "n, d: average noise and data at x. True for averages too"),
                    (r"d = \frac{x - (1-t)\, n}{t}", "solve for the data"),
                    (r"\text{wind} = d - n = \frac{x - n}{t}", "insert and simplify"),
                    (r"n = -(1-t)\, \text{score}", "section 1"),
                    (r"\text{wind} = \frac{x + (1-t)\, \text{score}}{t}", "know one, know the other (for t > 0)"),
                ]
            ),
            "Why the paths match": proof(
                [
                    (r"\text{flow: } \frac{x}{t} = d + \frac{1-t}{t}\, n", "divide by the share of data"),
                    (r"\text{diffusion: } \frac{y}{a} = d + \frac{b}{a}\, n", "y = a·d + b·n, with a² + b² = 1"),
                    (r"\frac{b}{a} = \frac{1-t}{t}", "choose the clock so that both are equally noisy"),
                    (r"\frac{y}{a} = \frac{x}{t}", "then one crowd is the other, resized"),
                    (r"y = \frac{x}{\sqrt{t^2 + (1-t)^2}}", "same people, same averages, same paths"),
                ],
                height=225,
            ),
            "Even the steps match": proof(
                [
                    (r"x_s = x_t + (s - t)(d - n)", "one Euler step of the flow, from t to s"),
                    (r"= (1-t)n + t\,d + (s-t)(d-n)", "write x with the guessed noise and data"),
                    (r"= (1-s)\, n + s\, d", "simplify"),
                    (r"y_s = a_s\, d + b_s\, n", "DDIM's step: the same guess, remixed"),
                ]
            ),
            "So what is different?": mo.md("""
            | | Diffusion (DDPM, DDIM) | Flow matching |
            | :--- | :--- | :--- |
            | mixing | an arc: a² + b² = 1 | a straight line |
            | clock | a schedule β to design | plain t from 0 to 1 |
            | theory needed | reversing a random process | "average the headings" |
            | dice while sampling | optional (DDPM yes, DDIM no) | none, but can be added |
            | fewer steps? | with a good clock: the same | with random pairs: the same |

            We checked it: with matched clocks, one, 4, 20 or 400 steps of both give the same points up to rounding. In practice the clock matters: 8 *equal*
            steps lose 1% of the points on the flow's clock, and 12% on DDPM's.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. What should the network guess?

    DDPM found that guessing the noise beats guessing the data, yet flow matching guesses neither. No contradiction: the seen point fixes a line, so
    **one guess gives all three**. What differs is how a *miss* spreads. **Drag the violet point.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(GuessLine()),
            mo.callout(
                mo.md(
                    "**Why the velocity is doable.** Velocity = data − noise. Near noise, learning it means learning the data; near data, learning the noise: "
                    "always the part that is *not* already visible in x. No time magnifies its misses."
                ),
                kind="success",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "How a miss spreads": proof(
                [
                    (r"x = (1-t)\, n + t\, d", "x is seen, so it has no miss"),
                    (r"0 = (1-t)\, \Delta n + t\, \Delta d", "Δ: the miss of each guess"),
                    (r"\Delta n = -\frac{t}{1-t}\, \Delta d", "noise and data miss in opposite directions"),
                    (r"\Delta v = \Delta d - \Delta n = \frac{\Delta d}{1-t}", "v: the velocity"),
                    (r"\Delta d = (1-t)\, \Delta v, \quad \Delta n = -t\, \Delta v", "both factors stay between −1 and 1"),
                ]
            ),
            "What DDPM really compared": mo.md(r"""
            Squared misses convert with the same factors, so *what you guess* also sets *which times count* in the loss:

            | Loss on the… | equals the data loss times | so it cares most about |
            | :--- | :---: | :--- |
            | data | $1$ | very noisy points |
            | noise | $t^2/(1-t)^2$ | nearly clean points: fine detail |
            | velocity | $1/(1-t)^2$ | detail, but never ignores the noisy end |

            DDPM's statement is an experiment with its own network, pictures and weights, not a theorem. It took 1,000 steps, so weak first steps could be repaired.
            [Salimans and Ho (2022)](https://arxiv.org/abs/2202.00512) needed *few* steps, saw noise guesses break down near pure noise, and used the velocity (or the data) instead.
            """),
            "Real pictures: the data strike back": mo.vstack(
                [
                    mo.md("""
                    FID on ImageNet, lower is better. Each range covers three losses (on data, noise and velocity)
                    ([Li and He, 2025, table 2](https://arxiv.org/abs/2511.13720)).

                    | Network guesses | 64 × 64, small patches (48 numbers) | 256 × 256, large patches (768 numbers) |
                    | :--- | :---: | :---: |
                    | data | 3.6 to 5.8 | **8.6 to 10.5** |
                    | noise | 3.6 to 6.2 | 372 to 395 |
                    | velocity | 3.5 to 6.1 | 97 to 127 |
                    """),
                    mo.md(
                        "With small patches the choice hardly matters. With large ones only the data guess survives: pictures fill a thin sheet of the space, noise fills all of "
                        "it, and a narrow network can't pass all that noise through. The lab below shows this effect."
                    ),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    hidden_dims = mo.ui.dropdown({"2 (just the face)": 2, "8": 8, "32": 32}, value="32", label="coordinates per point")
    train_three = mo.ui.run_button(label="Train three networks (about 30 seconds)")
    return hidden_dims, train_three


@app.cell(hide_code=True)
def _(guess_lab, hidden_dims, train_three):
    mo.vstack(
        [
            mo.md(
                "### Try it: the face as a thin sheet in a bigger space\nThe flat face is hidden, tilted, in a space with more coordinates. Three equal networks, all "
                "trained live with the velocity loss, differ only in what they guess."
            ),
            mo.hstack([hidden_dims, train_three], justify="start"),
            guess_lab,
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Crossings bend the wind; reflow re-pairs

    Section 3's best guess is still an *average*, so where walkers cross, the wind bends even if the network is perfect. The cure is to change who walks
    where. **Click two orange starts** to swap their goals.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(Untangle()),
            mo.md(
                "With a million coordinates nobody can sort goals by hand. But section 1's flow does it for free: winds never let paths cross. "
                "**Reflow** uses that: run the flow, note where each start ends, and train again on those pairs."
            ),
            mo.ui.anywidget(Straighten()),
            mo.md(
                "*One coordinate, the face's height, against time. Press 1, 2, 3, then set the steps to 1 and compare 2 with 3.*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "A swap at a crossing saves": proof(
                [
                    (r"a < b \text{ start}, \quad c < d \text{ goals}", "crossed: a goes to d, b goes to c"),
                    (r"(d-a)^2 + (c-b)^2", "cost with the crossing"),
                    (r"(c-a)^2 + (d-b)^2", "cost after the swap"),
                    (r"\text{saved} = 2\,(b-a)(d-c)", "multiply out and subtract"),
                    (r"> 0", "both brackets are positive: a crossing always costs extra"),
                ]
            ),
            "Reflow never costs more": proof(
                [
                    (r"\text{old} = E\,|\text{data} - \text{noise}|^2", "mean cost of the training pairs"),
                    (r"= E\,|\text{wind}|^2 + \text{crossing}", "section 1's split, at every spot and time"),
                    (
                        r"E\,|\text{wind}|^2 = \text{new} + \text{bend}",
                        "the same split along one path: its average velocity is its trip",
                    ),
                    (
                        r"\text{old} - \text{new} = \text{crossing} + \text{bend}",
                        "both are averages of squares, so never negative",
                    ),
                    (r"\text{the savings can't go on forever}", "the cost can't drop below 0: crossing and bend must fade"),
                ]
            ),
            "Check it with numbers": mo.md("""
            20,000 starts, 400 steps, exact wind, on the face:

            | old cost | new cost | saved | crossing | bend | crossing + bend |
            | :---: | :---: | :---: | :---: | :---: | :---: |
            | 4.02 | 0.47 | 3.55 | 2.55 | 1.00 | 3.55 |

            This is a numerical check, not a proof. The proof assumes a perfect wind; a trained network adds small errors.
            """),
            "Straight means one step": proof(
                [
                    (r"\text{end} = \text{start} + \text{average wind on the way}", "true for every path from t = 0 to 1"),
                    (
                        r"\text{no crossing} \Rightarrow \text{wind} = \text{end} - \text{start}",
                        "only one walker passes each spot, at constant velocity",
                    ),
                    (r"\text{end} = \text{start} + \text{wind}(\text{start}, 0)", "look once, walk once: exact"),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    flow_steps = mo.ui.slider(steps=[1, 2, 4, 8, 16, 100], value=1, label="sampling steps (network calls)", show_value=True)
    return (flow_steps,)


@app.cell(hide_code=True)
def _(flow_steps, trained):
    _from = np.random.default_rng(1).normal(size=(500, 2))
    _shots = [flow(wind(params), _from, flow_steps.value) for params in trained]
    _lost = [island_shares(x)[3] for x in _shots]
    mo.vstack(
        [
            mo.md(
                "### Two real networks\nThe left one learned from random pairs. The right one learned from 4,000 pairs that the left one made with 30 steps each. Both were trained live."
            ),
            flow_steps,
            mo.hstack(
                [
                    scatter(x, title, RED if lost > 0.25 else BLUE, start=_from)
                    for x, title, lost in zip(_shots, ["Flow, random pairs", "After one reflow"], _lost, strict=True)
                ],
                justify="start",
                gap=1.5,
            ),
            mo.callout(
                mo.md(
                    f"**{flow_steps.value} step{'s' if flow_steps.value > 1 else ''}:** {_lost[0]:.0%} of the points miss the face before reflow, {_lost[1]:.0%} after.\n\n"
                    + (
                        "At $t=0$ all goals are mixed, so the first network's only step goes to the centre of the face: the average of everything."
                        if flow_steps.value == 1
                        else "With many steps the first flow catches up. Reflow copies its teacher, so it can't be better than the teacher's 30 steps."
                        if flow_steps.value > 8
                        else "The bent flow needs more looks at the wind; the straight one hardly gains from them."
                    )
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "So why is reflow faster than diffusion?": mo.md("""
            | | Bends because of the mixing arc | Bends because walkers cross | One step |
            | :--- | :---: | :---: | :--- |
            | diffusion (DDIM) | yes, unless you fix the clock | yes | blurry average |
            | flow matching | no | **yes** | blurry average |
            | flow matching + reflow | no | hardly | close to the full flow |

            Section 2 showed that the straight line alone buys only a simpler clock. **The new pairs do the work.** Each step is one network call, so 1 step instead of
            50 is about 50 times less work.
            """),
            "On real pictures": mo.md("""
            CIFAR-10, FID, lower is better ([rectified flow paper, table 1](https://arxiv.org/abs/2209.03003)).

            | Model | 1 step | 1 step, after distillation | Full solver |
            | :--- | :---: | :---: | :---: |
            | diffusion ODE (VP) | 451 | 16.23 | 3.93 (140 calls) |
            | flow, random pairs | 378 | 6.18 | **2.58** (127 calls) |
            | after 1 reflow | 12.21 | **4.85** | 3.36 (110 calls) |
            | after 2 reflows | **8.15** | 5.21 | 3.96 (104 calls) |

            Read the last column downwards: every reflow trains on the previous model's output and copies its mistakes. **Distillation** is a last polish that keeps the pairs and trains
            only the one-step jump. [Better training](https://arxiv.org/abs/2405.20320) makes one reflow enough.
            """),
            "The reflow code": mo.md("""
            ```python
            noise = torch.randn(pairs, *shape)              # 1. new starts
            data = sample(model, noise, steps=100)          # 2. where the flow takes them: the new goals

            x = (1 - t) * noise + t * data                  # 3. train as before, on these pairs
            loss = ((student(x, t.flatten()) - (data - noise)) ** 2).mean()
            ```

            | Step | Purpose |
            | :--- | :--- |
            | train on random pairs | get any flow that ends in the data |
            | sample with *many* steps | the goals become the training data, so make them well |
            | keep each start with its own goal | the whole point: these pairs don't cross |
            | start the student from the model's weights | saves training time |
            | stop after one or two rounds | mistakes pile up |
            """),
            "Fine print": mo.md("""
            - **Reflow is not only for flow matching.** [Wang et al. (2024)](https://arxiv.org/abs/2410.07303) re-paired ordinary diffusion models and got the same benefit without
              straight lines or velocities. [InstaFlow](https://arxiv.org/abs/2309.06380) turned Stable Diffusion into a one-step model with reflow and distillation.
            - **It isn't free.** You pay for a set of generated pairs and a second training, once; sampling is cheaper ever after.
            - **Straight isn't shortest.** In several dimensions, uncrossed pairs can still be longer than the best possible pairing.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. New freedoms

    Section 4 changed the pairs and nothing broke, because section 1's averages never asked where the pairs came from, or that the start be Gaussian noise. **Diffusion's theory did.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    | Idea | What it means | In diffusion? |
    | :--- | :--- | :--- |
    | **Any start** | flow from a ring, a sketch or another kind of picture | the noise must be Gaussian: the score formula needs the bell |
    | **Coupling** | you choose who is paired with whom | always random: noise is added independently |
    | **Matched batches** | pair each batch by shortest trips ([OT-CFM](https://arxiv.org/abs/2302.00482)); cheaper than reflow | no |
    | **Reflow** | the model makes its own better pairs | came from flow matching, later carried over |
    | **Straightness** | the bend is a number you can measure and lower | not a goal |
    | **Any path** | lines, arcs or other curves; diffusion's arc is one choice | set by the noise process |
    | **Traffic instead of dice** | the proof counts flow in and out; no random process to reverse | built on an SDE |
    | **Favourite times** | train more at middle times, where crossing makes the guess hard ([SD3](https://arxiv.org/abs/2403.03206)) | a similar choice, made through the schedule |
    """)
    return


@app.cell(hide_code=True)
def _():
    shape = mo.ui.dropdown(
        {"a ring": "ring", "a chequerboard": "board", "Gaussian noise": "noise"}, value="a ring", label="start from"
    )
    pairing = mo.ui.dropdown(["random pairs", "shorter trips", "reflow"], value="random pairs", label="pairs")
    start_steps = mo.ui.slider(steps=[1, 2, 4, 8, 16, 100], value=2, label="steps", show_value=True)
    return pairing, shape, start_steps


@app.cell(hide_code=True)
def _(free_flow, pairing, shape, start_steps):
    _from = start_points(shape.value, 500, np.random.default_rng(1))
    _x = flow(wind(free_flow), _from, start_steps.value)
    _lost = island_shares(_x)[3]
    mo.vstack(
        [
            mo.md(
                "## Putting it together\nPick the starting crowd, the pairs and the number of steps. A new network trains live for each choice of start and pairs. **Goal: under 25% lost in one step.**"
            ),
            mo.hstack([shape, pairing, start_steps], justify="start"),
            mo.hstack(
                [
                    scatter(_from, "Start", ORANGE),
                    scatter(
                        _x,
                        f"After {start_steps.value} step{'s' if start_steps.value > 1 else ''}",
                        RED if _lost > 0.25 else BLUE,
                        start=_from,
                    ),
                ],
                justify="start",
                gap=1.5,
            ),
            mo.callout(
                mo.md(
                    f"{say_shares(_x)}. Mean travel cost {((_x - _from) ** 2).sum(1).mean():.2f}.\n\n"
                    + (
                        "**Goal reached.** One look at the wind is enough, because the pairs hardly cross."
                        if start_steps.value == 1 and _lost < 0.25
                        else "**A good face.** Now try fewer steps."
                        if _lost < 0.15
                        else "**Random pairs cross everywhere,** so few steps end near the average. Change the pairs or take more steps."
                        if pairing.value == "random pairs"
                        else "**Rough.** Take a few more steps."
                    )
                ),
                kind="success" if _lost < 0.25 else "warn",
            ),
            mo.md(
                "*Shorter trips: 2,000 starts and goals, where random couples swap goals whenever that shortens their trips. With few points this works well; in high dimensions it helps less.*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    reader_code = mo.ui.code_editor(
        value=dedent("""\
        def reflow_example(wind, noise, steps, t):
            # wind(x, time) gives the velocity; noise is the start (one coordinate)
            goal = noise                    # fix: follow the wind from time 0 to 1 in equal steps
            place = noise                   # fix: the spot at time t on the straight line to the goal
            velocity = 0.0                  # fix: what the new network should answer there
            return place, velocity
        """),
        language="python",
    )
    mo.vstack(
        [
            mo.md("## Your turn\n\nMake one training example for reflow, with one coordinate. Click outside the box to test it."),
            reader_code,
        ]
    )
    return (reader_code,)


@app.cell(hide_code=True)
def _(reader_code):
    _cases = [
        ("a steady wind of 2", (lambda x, t: 2.0, 1.0, 4, 0.5), (2.0, 2.0)),
        ("a wind that grows with x", (lambda x, t: x, 1.0, 2, 0.5), (1.625, 1.25)),
        ("a wind that grows with time", (lambda x, t: t, 0.0, 4, 1.0), (0.375, 0.375)),
        ("at t = 0 the place is the noise", (lambda x, t: -x, 0.8, 1, 0.0), (0.8, -0.8)),
    ]
    try:
        _got = run_reader_code(reader_code.value, "reflow_example", [args for _, args, _ in _cases])
        _ok = [
            isinstance(g, tuple)
            and len(g) == 2
            and all(isinstance(v, int | float) and math.isclose(v, w, abs_tol=1e-6) for v, w in zip(g, want, strict=True))
            for g, (_, _, want) in zip(_got, _cases, strict=True)
        ]
        _out = mo.callout(
            mo.md(
                (
                    "**All right.** Millions of such examples are the whole training set of a reflowed model.\n\n"
                    if all(_ok)
                    else "**Not yet.**\n\n"
                )
                + "\n".join(f"- {'✓' if o else '✗'} {name}" for o, (name, _, _) in zip(_ok, _cases, strict=True))
            ),
            kind="success" if all(_ok) else "warn",
        )
    except SyntaxError as _error:
        _out = mo.callout(mo.md(f"SyntaxError: {_error.msg} (your code, line {_error.lineno})"), kind="warn")
    except Exception as _error:  # noqa: BLE001 - reader's code can fail in any way
        _out = mo.callout(mo.md(f"{type(_error).__name__}: {_error}"), kind="warn")
    mo.vstack([_out])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Hint": mo.md("""
            In a loop over `k` in `range(steps)`, add `wind(goal, k / steps) / steps` to `goal`. The place mixes `noise` and `goal` as in
            the first refresher, and the velocity on a straight line is the whole trip.
            """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What does each idea do?",
            left=["the wind", "the score", "guessing the velocity", "a crossing", "reflow"],
            right=[
                "is the average heading of everyone at a spot",
                "points to denser ground",
                "never magnifies a miss",
                "bends the path of a perfect model",
                "trains again on the model's own pairs",
            ],
            correct_matches={0: 0, 1: 1, 2: 2, 3: 3, 4: 4},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Sources and limits": mo.md("""
            - Flow matching: [Lipman et al. (2022)](https://arxiv.org/abs/2210.02747). Rectified flow and reflow: [Liu et al. (2022)](https://arxiv.org/abs/2209.03003).
              A similar framework: [stochastic interpolants](https://arxiv.org/abs/2303.08797).
            - Score matching: [Hyvärinen (2005)](https://jmlr.org/papers/v6/hyvarinen05a.html), [Vincent (2011)](https://doi.org/10.1162/NECO_a_00142).
              Diffusion: [DDPM](https://arxiv.org/abs/2006.11239), [DDIM](https://arxiv.org/abs/2010.02502).
            - What to guess: [Salimans and Ho (2022)](https://arxiv.org/abs/2202.00512), [Li and He (2025)](https://arxiv.org/abs/2511.13720).
            - Pairs: [OT-CFM](https://arxiv.org/abs/2302.00482), [InstaFlow](https://arxiv.org/abs/2309.06380), [Lee et al. (2024)](https://arxiv.org/abs/2405.20320),
              [Rectified Diffusion](https://arxiv.org/abs/2410.07303). Favourite times: [Stable Diffusion 3](https://arxiv.org/abs/2403.03206).

            **Limits.** The data are made up; real models use large networks that see whole pictures. The first widgets use the exact wind, the labs use small networks trained in
            your browser. The proofs are written for one coordinate and assume a smooth wind. Not covered: text prompts and guidance, consistency models and other
            one-step methods, flows on curved spaces or for discrete data.
            """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    with mo.status.spinner("Training two networks…"):
        _first, _ = train(random_pairs)
        _noise = np.random.default_rng(5).normal(size=(4000, 2))
        _second, _ = train(fixed_pairs(_noise, flow(wind(_first), _noise, 30)), seed=3, begin=_first)
    trained = [_first, _second]
    return (trained,)


@app.cell(hide_code=True)
def _(pairing, shape, trained):
    with mo.status.spinner("Training on the chosen pairs…"):
        _rng = np.random.default_rng(7)
        _random = lambda n, rng: (start_points(shape.value, n, rng), draw_data(n, rng))
        if pairing.value == "shorter trips":
            _noise, _data = _random(2000, _rng)
            free_flow, _ = train(fixed_pairs(_noise, shorter_pairs(_noise, _data, _rng)))
        else:
            free_flow = trained[0] if shape.value == "noise" else train(_random)[0]
            if pairing.value == "reflow":
                _noise = start_points(shape.value, 4000, _rng)
                free_flow, _ = train(fixed_pairs(_noise, flow(wind(free_flow), _noise, 30)), seed=3, begin=free_flow)
    return (free_flow,)


@app.cell(hide_code=True)
def _(hidden_dims, train_three):
    _d, _shots = hidden_dims.value, []
    if train_three.value:
        with mo.status.spinner("Training three networks…"):
            _tilt = np.linalg.qr(np.random.default_rng(50).normal(size=(_d, _d)))[0][:, :2]
            for _kind in ("noise", "data", "velocity"):
                _net, _ = train(
                    lambda n, rng: (rng.normal(size=(n, _d)), draw_data(n, rng) @ _tilt.T), dims=_d, kind=_kind, steps=1000
                )
                _x = flow(wind(_net, _kind), np.random.default_rng(2).normal(size=(400, _d)), 50)
                _shots.append((_kind, _x @ _tilt, island_shares(_x @ _tilt)[3]))
    guess_lab = (
        mo.vstack(
            [
                mo.hstack(
                    [scatter(x, f"guesses the {k}", RED if lost > 0.25 else BLUE) for k, x, lost in _shots],
                    justify="start",
                    gap=1,
                ),
                mo.callout(
                    mo.md(
                        "Points that miss the face: "
                        + ", ".join(f"**{k}** {lost:.0%}" for k, _, lost in _shots)
                        + ".\n\n"
                        + (
                            "**With two coordinates all three work,** as the conversion formulas promise."
                            if _d == 2
                            else "**The data guess holds up best.** The answer is always on the thin sheet, so the network can forget the rest. Noise and velocity fill every coordinate, "
                            "and that is much harder to learn for a small network."
                        )
                    ),
                    kind="success" if _d == 2 else "info",
                ),
            ]
        )
        if _shots
        else mo.callout(
            mo.md("**Predict first:** which of the three guesses still makes a face? Then press the button."), kind="neutral"
        )
    )
    return (guess_lab,)


if __name__ == "__main__":
    app.run()
