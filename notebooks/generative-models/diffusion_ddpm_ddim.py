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
# title = "Diffusion models: DDPM and DDIM"
# summary = "Climb, shake, and turn noise into a face: from Langevin dynamics to DDPM, DDIM and the SDE behind them."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Diffusion models: DDPM and DDIM")

with app.setup:
    import math
    import sys
    from itertools import pairwise
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = clean data, orange = a fresh Gaussian draw,
    # green = arrows towards the data (or the network's guess), violet = time, red = wrong, grey = noisy.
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
    const C = { grey: "#8a8f98", data: "#257de0", dice: "#e8650a", time: "#8b5cf6", arrow: "#0f9d76", bad: "#e5383b" };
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
    // One standard Gaussian number, and a pair of them.
    const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
    const pair = () => [gauss(), gauss()];
    // DDPM's schedule: how much of the picture is left at time t (abar[0] = 1).
    const T = 1000, beta = [0], abar = [1];
    for (let t = 1; t <= T; t++) { beta.push(1e-4 + (.02 - 1e-4) * (t - 1) / (T - 1)); abar.push(abar[t - 1] * (1 - beta[t])); }
    // The face: 15 blobs [x, y, weight, island].
    const FACE = [[-1.4198, 1.1523, 0.050000, 0], [-1.2130, 1.1523, 0.050000, 0], [-1.0063, 1.1523, 0.050000, 0], [0.9925, 1.1523, 0.250000, 1], [-1.5572, -0.2660, 0.054545, 2],
      [-1.3715, -0.5516, 0.054545, 2], [-1.1193, -0.7910, 0.054545, 2], [-0.8140, -0.9717, 0.054545, 2], [-0.4717, -1.0840, 0.054545, 2], [-0.1103, -1.1221, 0.054545, 2],
      [0.2511, -1.0840, 0.054545, 2], [0.5935, -0.9717, 0.054545, 2], [0.8988, -0.7910, 0.054545, 2], [1.1509, -0.5516, 0.054545, 2], [1.3367, -0.2660, 0.054545, 2]];
    const SPREAD = 0.09;
    const pick = () => { let u = Math.random(); for (const b of FACE) if ((u -= b[2]) <= 0) return b; return FACE[0]; };
    const datum = () => { const b = pick(); return [b[0] + SPREAD * gauss(), b[1] + SPREAD * gauss()]; };
    // How likely each blob is, given a noisy point; and the slope of log density there.
    const shares = (x, a) => {
      const v = a * SPREAD ** 2 + 1 - a, r = Math.sqrt(a);
      const l = FACE.map(b => Math.log(b[2]) - ((x[0] - r * b[0]) ** 2 + (x[1] - r * b[1]) ** 2) / 2 / v), top = Math.max(...l);
      const e = l.map(q => Math.exp(q - top)), s = e.reduce((p, q) => p + q); return e.map(q => q / s);
    };
    const score = (x, a) => {
      const v = a * SPREAD ** 2 + 1 - a, r = Math.sqrt(a), p = shares(x, a); let gx = 0, gy = 0;
      FACE.forEach((b, i) => { gx += p[i] * (r * b[0] - x[0]); gy += p[i] * (r * b[1] - x[1]); });
      return [gx / v, gy / v];
    };
    const noiseIn = (x, a) => score(x, a).map(s => -Math.sqrt(1 - a) * s);
    // Going from noise level a to a cleaner level c: the three parts of DDIM's formula.
    const stepBack = (x, a, c, eta) => {
      const e = noiseIn(x, a), clean = x.map((v, i) => (v - Math.sqrt(1 - a) * e[i]) / Math.sqrt(a));
      const sigma = eta * Math.sqrt((1 - c) / (1 - a) * (1 - a / c)), keep = Math.sqrt(Math.max(0, 1 - c - sigma ** 2));
      return { e, clean, sigma, mean: clean.map((v, i) => Math.sqrt(c) * v + keep * e[i]) };
    };
    const ladder = S => Array.from({ length: S + 1 }, (_, i) => Math.round(T * (S - i) / S));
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
    const blobs = (a = 1, strength = .16) => FACE.map(b => dot([Math.sqrt(a) * b[0], Math.sqrt(a) * b[1]], 2 * 66 * Math.sqrt(a * SPREAD ** 2 + Math.min(1 - a, .01)), C.data, { "fill-opacity": strength }));
    const field = a => {
      const out = [];
      for (let i = 0; i < 13; i++) for (let j = 0; j < 13; j++) {
        const p = [-2.7 + i * .45, -2.7 + j * .45], s = score(p, a), n = Math.hypot(...s) || 1, k = Math.min(.3, .1 * Math.log1p(n)) / n;
        const g = arrowTo(p, [p[0] + s[0] * k, p[1] + s[1] * k], C.arrow, 1.3); g.setAttribute("opacity", .55); out.push(g);
      }
      return out;
    };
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
def schedule(steps=1000):
    """DDPM's beta_t, and abar_t with abar_0 = 1."""
    beta = np.concatenate([[0.0], np.linspace(1e-4, 0.02, steps)])
    return beta, np.cumprod(1 - beta)


@app.function(hide_code=True)
def exact_score(x, abar):
    """The arrow field of the noisy face: the slope of log density at noise level abar."""
    centres, weights, spread, _ = face()
    var = abar * spread**2 + 1 - abar
    gap = math.sqrt(abar) * centres[None] - x[:, None]
    logs = np.log(weights) - (gap**2).sum(-1) / (2 * var)
    share = np.exp(logs - logs.max(1, keepdims=True))
    share /= share.sum(1, keepdims=True)
    return (share[..., None] * gap).sum(1) / var


@app.function(hide_code=True)
def exact_noise(x, t):
    """What a perfect network answers: the average noise inside x."""
    abar = schedule()[1][t]
    return -math.sqrt(1 - abar) * exact_score(x, abar)


@app.function(hide_code=True)
def sample(noise_guess, steps, eta, start, rng, record=False):
    """DDIM's family of samplers: eta = 1 is DDPM, eta = 0 is DDIM. Uses `steps` of the 1000 times."""
    abar = schedule()[1]
    times = np.unique(np.linspace(0, 1000, steps + 1).round().astype(int))[::-1]
    x, path = start.copy(), [start.copy()]
    for t, s in pairwise(times.tolist()):
        guess = noise_guess(x, t)
        clean = (x - math.sqrt(1 - abar[t]) * guess) / math.sqrt(abar[t])
        sigma = eta * math.sqrt((1 - abar[s]) / (1 - abar[t]) * (1 - abar[t] / abar[s]))
        x = math.sqrt(abar[s]) * clean + math.sqrt(max(1 - abar[s] - sigma**2, 0)) * guess
        if sigma > 0:
            x = x + sigma * rng.normal(size=x.shape)
        if record:
            path.append(x.copy())
    return (x, np.array(path)) if record else x


@app.function(hide_code=True)
def island_shares(x):
    """Share of points near the wink, the eye, the mouth, and elsewhere."""
    centres, _, spread, island = face()
    d = ((x[:, None] - centres[None]) ** 2).sum(-1)
    near = d.min(1) < (4 * spread) ** 2
    kind = island[d.argmin(1)]
    return [float(((kind == k) & near).mean()) for k in range(3)] + [float((~near).mean())]


@app.function(hide_code=True)
def time_features(t):
    """A time between 0 and 1000 as 8 waves, so that the network can tell noise levels apart."""
    u = np.asarray(t, dtype=np.float32)[:, None] / 1000
    waves = u * np.pi * np.array([0.5, 1, 2, 4], dtype=np.float32)
    return np.concatenate([np.sin(waves), np.cos(waves)], axis=1)


@app.function(hide_code=True)
def network(params, x, t):
    """Point and time in, guessed noise out. Returns every layer's output."""
    outs = [np.concatenate([x, time_features(t)], axis=1).astype(np.float32)]
    for i in range(0, len(params), 2):
        h = outs[-1] @ params[i] + params[i + 1]
        outs.append(np.maximum(h, 0) if i < len(params) - 2 else h)
    return outs


@app.function(hide_code=True)
def train(steps=2000, batch=128, width=64, keep=(), seed=0, rate=4e-3):
    """DDPM's training loop. Returns the weights at the steps in `keep`, and the loss."""
    rng = np.random.default_rng(seed)
    abar = schedule()[1]
    sizes = [10, width, width, width, 2]
    params = []
    for a, b in pairwise(sizes):
        params += [(rng.normal(size=(a, b)) * math.sqrt(2 / a)).astype(np.float32), np.zeros(b, np.float32)]
    params[-2] *= 0.1
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    slow = [p.copy() for p in params]
    kept, losses = {}, []
    for k in range(1, steps + 1):
        if k - 1 in keep:
            kept[k - 1] = [p.copy() for p in slow]
        x0 = draw_data(batch, rng)
        t = rng.integers(1, 1001, batch)
        eps = rng.normal(size=(batch, 2))
        a = abar[t][:, None]
        xt = np.sqrt(a) * x0 + np.sqrt(1 - a) * eps
        outs = network(params, xt, t)
        back = 2 * (outs[-1] - eps).astype(np.float32) / batch
        losses.append(float(((outs[-1] - eps) ** 2).sum(1).mean()))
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
    kept[steps] = slow
    return kept, losses


@app.class_definition(hide_code=True)
class HillWalk(anywidget.AnyWidget):
    """Langevin dynamics on the face: climbing and shaking can be switched off."""

    _esm = (
        BASE
        + r"""
    function render({ el }) {
      const { bar, say, svg, art } = shell(el, "0 0 740 402", "df-walk");
      let climb = true, shake = true, size = .004, steps = 0, timer = 0, left = 0, x = [];
      const everywhere = () => { x = Array.from({ length: 260 }, pair); steps = 0; };
      const together = p => { x = Array.from({ length: 260 }, () => p.map(v => v + .05 * gauss())); steps = 0; };
      everywhere();
      const move = n => {
        for (let k = 0; k < n; k++) { steps++; x = x.map(p => {
          const s = climb ? score(p, 1) : [0, 0], r = shake ? Math.sqrt(size) : 0;
          return p.map((v, i) => clamp(v + size / 2 * s[i] + r * gauss(), -40, 40)); }); }
        draw();
      };
      const stop = () => { clearInterval(timer); timer = 0; play.textContent = "Play"; };
      const play = button("Play", () => { if (timer) return stop(); left = 100; play.textContent = "Pause"; timer = setInterval(() => { move(3); if (!--left) stop(); }, 40); });
      const flip = (name, get, set) => { const b = button(name, () => { set(!get()); b.setAttribute("aria-pressed", get()); draw(); }); b.setAttribute("aria-pressed", get()); return b; };
      const knob = range("step size ε", -3, -1, .1, Math.log10(size), v => { size = 10 ** v; draw(); });
      bar.append(play, button("1 step", () => move(1)), flip("climb", () => climb, v => climb = v), flip("shake", () => shake, v => shake = v), knob.row,
        button("Start anywhere", () => { everywhere(); draw(); }), button("Start in the mouth", () => { together([0, -1.1]); draw(); }));
      const still = make("g"); still.append(...blobs(), ...field(1), frame()); svg.insertBefore(still, art);
      const names = ["wink", "eye", "mouth"], goal = [.15, .25, .6];
      const draw = () => {
        knob.out.textContent = size.toFixed(3);
        const out = [], count = [0, 0, 0]; let lost = 0;
        x.forEach(p => {
          let best = 9, kind = 0; FACE.forEach(b => { const d = Math.hypot(p[0] - b[0], p[1] - b[1]); if (d < best) { best = d; kind = b[3]; } });
          const ok = best < 4 * SPREAD; if (ok) count[kind]++; else lost++;
          if (Math.abs(p[0]) < 3 && Math.abs(p[1]) < 3) out.push(dot(p, 2.6, ok ? C.data : C.grey, { "fill-opacity": .8 }));
        });
        out.push(make("text", { x: 430, y: 24, class: "big" }, `after ${steps} steps`));
        names.forEach((n, i) => {
          const y = 62 + i * 58, f = count[i] / x.length;
          out.push(make("text", { x: 430, y }, `${n}: ${Math.round(100 * f)}% of the walkers`), make("rect", { x: 430, y: y + 8, width: 290 * f, height: 14, rx: 3, fill: C.data, "fill-opacity": .7 }),
            make("line", { x1: 430 + 290 * goal[i], x2: 430 + 290 * goal[i], y1: y + 3, y2: y + 27, stroke: "currentColor", "stroke-width": 2 }));
        });
        out.push(make("text", { x: 430, y: 236 }, `elsewhere: ${Math.round(100 * lost / x.length)}%`), make("text", { x: 430, y: 262 }, "Black marks: the shares in the data."));
        art.replaceChildren(...out);
        say.textContent = lost > .5 * x.length && steps > 100 && climb ? "The steps are too long: walkers jump over the blobs instead of settling."
          : !climb && shake ? "Only shaking: the walkers drift apart and forget the face." : climb && !shake ? "Only climbing: every walker ends on the top of a hill. 15 points, no variety."
          : !climb ? "Neither: nothing moves." : "Green arrows point uphill, towards more data. Each step climbs a little and shakes a little.";
      };
      draw();
      return () => clearInterval(timer);
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class NoiseTime(anywidget.AnyWidget):
    """Drag time: the face dissolves. One dot can go step by step or jump."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, art } = shell(el, "0 0 740 402", "df-noise");
      const crowd = Array.from({ length: 320 }, () => [datum(), pair()]);
      let one, eps, way, slow = false;
      const roll = () => { eps = pair(); way = [one]; for (let t = 1; t <= T; t++) { const z = pair(), p = way[t - 1]; way.push(p.map((v, i) => Math.sqrt(1 - beta[t]) * v + Math.sqrt(beta[t]) * z[i])); } };
      one = [FACE[3][0], FACE[3][1]]; roll();
      const knob = range("time t", 0, T, 10, model.get("t"), v => { model.set("t", v); model.save_changes(); });
      const ways = [["one jump", false], ["step by step", true]].map(([n, v]) => button(n, () => { slow = v; draw(); }));
      bar.append(knob.row, ...ways, button("Draw again", () => { roll(); draw(); }));
      const draw = () => {
        const t = model.get("t"), a = abar[t], r = Math.sqrt(a), q = Math.sqrt(1 - a), out = [];
        knob.input.value = t; knob.out.textContent = t; ways.forEach((b, i) => b.setAttribute("aria-pressed", slow === !!i));
        out.push(...field(a), frame());
        crowd.forEach(([x0, e]) => { const p = x0.map((v, i) => r * v + q * e[i]); if (Math.abs(p[0]) < 2.95 && Math.abs(p[1]) < 2.95) out.push(dot(p, 2.4, t < 60 ? C.data : C.grey, { "fill-opacity": .65 })); });
        const base = one.map(v => r * v), end = slow ? way[t] : base.map((v, i) => v + q * eps[i]);
        out.push(dot(one, 6, "none", { stroke: C.data, "stroke-width": 2 }));
        if (slow) { if (t) out.push(make("polyline", { points: path(way.slice(0, t + 1).map(p => [X(p[0]), Y(p[1])])), fill: "none", stroke: C.dice, "stroke-width": 1 })); }
        else if (t) out.push(line([0, 0], base, C.data, { "stroke-width": 3 }), arrowTo(base, end, C.dice, 3));
        out.push(dot(end, 6, C.grey, { stroke: "currentColor", "stroke-width": 1.5 }));
        const meter = (y, name, v, color) => out.push(make("text", { x: 430, y }, `${name}: × ${v.toFixed(3)}`), make("rect", { x: 430, y: y + 8, width: 290 * v, height: 16, rx: 3, fill: color, "fill-opacity": .75 }));
        meter(28, "picture kept, √ᾱ", r, C.data); meter(84, "noise added, √(1 − ᾱ)", q, C.dice);
        out.push(make("text", { x: 430, y: 152, class: "big" }, t === 0 ? "no draws yet" : slow ? `${t} Gaussian draws` : "1 Gaussian draw"),
          wrap(430, 176, slow ? "Every small step shrinks the dot a little and adds one small draw." : "The blue line is the shrunken picture, the orange arrow one large draw. Same chances as step by step.", 44),
          wrap(430, 250, "Green: the arrows of this noisy face. Without noise they are useful only near the blobs; with noise they lead every dot towards the crowd.", 44));
        art.replaceChildren(...out);
        say.textContent = t === 0 ? "The data: a winking face. Drag the time to the right." : a > .5 ? "The islands begin to melt together." : a > .01 ? "No empty land is left between the islands." : "Pure noise: nothing of the face is left, and nothing needs to be known to draw such a dot.";
      };
      return listen(model, ["t"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    t = traitlets.Int(200).tag(sync=True)


@app.class_definition(hide_code=True)
class TrainStep(anywidget.AnyWidget):
    """DDPM's training loop for one example, line by line."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, art } = shell(el, "0 0 740 402", "df-train");
      let x0, t, eps;
      const fresh = () => { x0 = datum(); t = 40 + Math.floor(Math.random() * 560); eps = pair().map(v => clamp(v, -1.8, 1.8)); };
      x0 = [FACE[3][0], FACE[3][1]]; t = 330; eps = [1, -.6];
      const go = v => { model.set("stage", v); model.save_changes(); };
      const back = button("Back", () => go(model.get("stage") - 1)), next = button("Next", () => go(model.get("stage") + 1));
      bar.append(back, next, button("New example", () => { fresh(); draw(); }));
      const lines = [["1. pick a data point x₀", "Purpose: show the network what real data looks like."], ["2. pick a time t, evenly", "Purpose: one network has to serve every noise level."],
        ["3. draw noise ε from N(0, 1)", "Purpose: this is the answer sheet. The only Gaussian draw in training."], ["4. mix: x = √ᾱ x₀ + √(1−ᾱ) ε", "Purpose: jump straight to time t, without simulating t steps."],
        ["5. ask the network for ε", "Purpose: the guess is an arrow in disguise: its opposite points to the data."], ["6. nudge weights: less |ε − guess|²", "Purpose: learn. Over many examples the best answer is the average ε."]];
      const draw = () => {
        const k = model.get("stage"), a = abar[t], r = Math.sqrt(a), q = Math.sqrt(1 - a), out = [...blobs(1, .1), frame()];
        back.disabled = k === 0; next.disabled = k === 5;
        const base = x0.map(v => r * v), xt = base.map((v, i) => v + q * eps[i]), g = noiseIn(xt, a), p = shares(xt, a);
        if (k >= 4) FACE.forEach((b, i) => { if (p[i] > .01) out.push(line(xt, [r * b[0], r * b[1]], C.data, { "stroke-opacity": Math.min(1, .15 + p[i]), "stroke-width": 1.5, "stroke-dasharray": "4 3" })); });
        out.push(dot(x0, 7, k < 3 ? C.data : "none", { stroke: C.data, "stroke-width": 2 }));
        if (k === 2) out.push(arrowTo([0, 0], eps, C.dice, 3), make("text", { x: X(eps[0]) + 10, y: Y(eps[1]) + 4 }, "ε"));
        if (k >= 3) out.push(line([0, 0], base, C.data, { "stroke-width": 3 }), arrowTo(base, xt, C.dice, 3), dot(xt, 7, C.grey, { stroke: "currentColor", "stroke-width": 1.5 }));
        if (k >= 4) out.push(arrowTo(xt.map((v, i) => v - q * g[i]), xt, C.arrow, 3));
        if (k === 5) out.push(line(xt.map((v, i) => v - q * g[i]), base, C.bad, { "stroke-width": 3 }));
        let y = 26;
        lines.forEach(([code, why], i) => {
          const on = i === k; out.push(make("rect", { x: 418, y: y - 17, width: 320, height: on ? 62 : 26, rx: 5, fill: C.time, "fill-opacity": on ? .16 : 0 }), make("text", { x: 428, y, class: on ? "big" : "", style: on ? "font-size:14px" : "", opacity: i > k ? .45 : 1 }, code));
          if (on) { out.push(wrap(428, y + 19, why, 45)); y += 36; } y += 32;
        });
        const loss = eps.reduce((s, v, i) => s + (v - g[i]) ** 2, 0);
        if (k >= 1) out.push(make("text", { x: 428, y: y + 14, style: `fill:${C.time}` }, `t = ${t}: picture × ${r.toFixed(2)}, noise × ${q.toFixed(2)}`));
        if (k === 5) out.push(make("text", { x: 428, y: y + 36, style: `fill:${C.bad}` }, `loss here: ${loss.toFixed(2)}`));
        art.replaceChildren(...out);
        say.textContent = ["Blue: one point of the data.", "The later the time, the less picture and the more noise.", "Orange: two random numbers, one per coordinate. A photo needs one per pixel and colour.", "The grey dot is all the network will see, together with t.",
          "Green: the guess of a perfect network. It can't know where the dot came from (dashed: the likely sources), so it answers the average.", "Red: the miss. Even a perfect network misses, because it can only know the average."][k];
      };
      return listen(model, ["stage"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    stage = traitlets.Int(3).tag(sync=True)


@app.class_definition(hide_code=True)
class WalkBack(anywidget.AnyWidget):
    """DDPM sampling for one dot, one term at a time."""

    _esm = (
        BASE
        + r"""
    function render({ el }) {
      const { bar, say, art } = shell(el, "0 0 740 402", "df-back");
      let S = 12, x, i, part, z, trail, draws;
      const start = p => { x = p || pair().map(v => clamp(v, -2.4, 2.4)); i = 0; part = 0; trail = [x]; draws = 1; z = pair(); };
      start([1.5, -.4]); z = [-.5, .9];
      const now = () => { const ts = ladder(S), t = ts[i], s = ts[i + 1]; return { t, s, ...stepBack(x, abar[t], abar[s], 1) }; };
      const next = () => { if (i >= S) return; if (part < 3) { part++; if (part === 3 && now().s > 0) draws++; return; }
        const n = now(); x = n.mean.map((v, k) => v + n.sigma * z[k]); trail.push(x); i++; z = pair(); part = 0; };
      const whole = () => { if (i >= S) return; const from = i; while (i === from) next(); };
      const act = f => () => { f(); draw(); };
      const knob = range("steps", 4, 50, 1, S, v => { S = v; start(trail[0]); draw(); });
      const one = button("Next part", act(next)), all = button("Whole step", act(whole)), end = button("To the end", act(() => { while (i < S) next(); }));
      bar.append(one, all, end, button("New start", act(() => start())), knob.row);
      const parts = [["Guess the clean point", "The network's noise guess is taken out. Purpose: a target to aim for."], ["Go only part of the way", "Put most of the guessed noise back. Purpose: early guesses are blurry, so commit slowly."], ["Shake: add a fresh draw σz", "Purpose: replace noise that was removed by new noise, so that the crowd keeps the right spread."]];
      const draw = () => {
        const out = [...blobs(1, .14), frame()], done = i >= S;
        one.disabled = all.disabled = end.disabled = done; knob.out.textContent = S;
        out.push(make("polyline", { points: path(trail.map(p => [X(p[0]), Y(p[1])])), fill: "none", stroke: C.grey, "stroke-width": 1.5 }), ...trail.slice(0, -1).map(p => dot(p, 2.5, C.grey)));
        let n = null;
        if (!done) {
          n = now();
          if (part >= 1) out.push(line(x, n.clean, C.arrow, { "stroke-dasharray": "5 4" }), dot(n.clean, 7, "none", { stroke: C.data, "stroke-width": 2.5 }));
          if (part >= 2) out.push(arrowTo(x, n.mean, C.arrow, 3));
          if (part >= 3 && n.s > 0) { const to = n.mean.map((v, k) => v + n.sigma * z[k]); out.push(dot(n.mean, 66 * n.sigma, C.dice, { "fill-opacity": .1, stroke: C.dice, "stroke-opacity": .5 }), arrowTo(n.mean, to, C.dice, 3)); }
        }
        out.push(dot(x, 7, done ? C.data : C.grey, { stroke: "currentColor", "stroke-width": 1.5 }));
        out.push(make("text", { x: 428, y: 24, class: "big" }, done ? "t = 0: finished" : `from t = ${n.t} to t = ${n.s}`));
        let y = 58; parts.forEach(([name, why], k) => {
          const on = part === k + 1; out.push(make("rect", { x: 418, y: y - 17, width: 320, height: on ? 72 : 26, rx: 5, fill: [C.data, C.arrow, C.dice][k], "fill-opacity": on ? .16 : 0 }), make("text", { x: 428, y, class: on ? "big" : "", style: "font-size:14px", opacity: part > k ? 1 : .5 }, `${k + 1}. ${name}`));
          if (on) { out.push(wrap(428, y + 19, k === 2 && n && n.s === 0 ? "Not in the last step: noise added now would stay in the result." : why, 45)); y += 46; } y += 32;
        });
        out.push(make("text", { x: 428, y: y + 20, class: "big", style: `fill:${C.dice}` }, `Gaussian draws so far: ${draws}`), make("text", { x: 428, y: y + 40 }, `1 for the start${draws > 1 ? ` + ${draws - 1} for shaking` : ""}`));
        art.replaceChildren(...out);
        say.textContent = done ? "One new point of the face, made from noise. “New start” makes another one." : ["The grey dot is noise so far. Press “Next part”.", "Blue ring: the average of all clean points that could hide behind this dot.", "Green: the move the network decides. Nothing random yet.", n.s ? "Orange: the random part. The circle shows its typical size." : "Last step: no shaking."][part];
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Fan(anywidget.AnyWidget):
    """Many runs from one start: the dial eta sets how much they differ."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, svg, art } = shell(el, "0 0 740 402", "df-fan");
      const RUNS = 16; let dice; const roll = () => { dice = Array.from({ length: RUNS }, () => Array.from({ length: 101 }, pair)); }; roll();
      const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const eta = range("dice η", 0, 1, .05, model.get("eta"), v => set("eta", v)), steps = range("steps", 2, 100, 1, model.get("steps"), v => set("steps", v));
      bar.append(eta.row, steps.row, button("η = 1: DDPM", () => set("eta", 1)), button("η = 0: DDIM", () => set("eta", 0)), button("Roll again", () => { roll(); draw(); }));
      const grip = make("circle", { r: 10, class: "handle", fill: C.grey, tabindex: 0, role: "slider", "aria-label": "the start" }); svg.append(grip);
      const put = p => set("start", p.map(v => +clamp(v, -2.6, 2.6).toFixed(3)));
      follow(svg, grip, (x, y) => put([(x - 200) / 66, (200 - y) / 66])); arrows(grip, (a, b) => put([model.get("start")[0] + a / 10, model.get("start")[1] + b / 10]));
      const draw = () => {
        const S = model.get("steps"), h = model.get("eta"), from = model.get("start"), ts = ladder(S), out = [...blobs(), frame()], ends = [];
        eta.input.value = h; eta.out.textContent = h.toFixed(2); steps.input.value = S; steps.out.textContent = S;
        for (let r = 0; r < RUNS; r++) {
          let x = from; const way = [x];
          for (let i = 0; i < S; i++) { const n = stepBack(x, abar[ts[i]], abar[ts[i + 1]], h); x = n.mean.map((v, k) => v + n.sigma * dice[r][i][k]); way.push(x); }
          out.push(make("polyline", { points: path(way.map(p => [X(p[0]), Y(p[1])])), fill: "none", stroke: h ? C.dice : C.arrow, "stroke-width": h ? 1 : 2.5, "stroke-opacity": h ? .35 : 1 })); ends.push(x);
        }
        ends.forEach(p => out.push(dot(p, 5, C.data)));
        grip.setAttribute("cx", X(from[0])); grip.setAttribute("cy", Y(from[1]));
        const m = [0, 1].map(k => ends.reduce((s, p) => s + p[k], 0) / RUNS), far = Math.sqrt(ends.reduce((s, p) => s + (p[0] - m[0]) ** 2 + (p[1] - m[1]) ** 2, 0) / RUNS);
        out.push(make("text", { x: 430, y: 28, class: "big" }, `${RUNS} runs, one start`), make("text", { x: 430, y: 56 }, `typical distance between endings: ${far.toFixed(2)}`),
          make("rect", { x: 430, y: 66, width: 290 * Math.min(1, far / 1.6), height: 14, rx: 3, fill: C.dice, "fill-opacity": .7 }),
          make("text", { x: 430, y: 116, class: "big", style: `fill:${C.dice}` }, `${h ? S : 1} Gaussian draw${h ? "s" : ""} per picture`), make("text", { x: 430, y: 136 }, h ? `1 start + ${S - 1} shakes (none in the last step)` : "only the start"),
          wrap(430, 176, "Drag the grey start. With η = 0 the ending follows it smoothly: the start is a code for the picture.", 44));
        art.replaceChildren(...out);
        say.textContent = S < 6 ? "With very few steps the endings miss the face: each step trusts a blurry guess too much." : h === 0 ? "No dice: all 16 runs are the same run." : far < .5 ? "A little dice: the runs fray, but end close together." : h < 1 ? "Some dice: the start still matters, but different shakes already lead to different islands." : "Full dice: the start is soon forgotten, and the shakes decide the ending.";
      };
      return listen(model, ["eta", "steps", "start"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    eta = traitlets.Float(1.0).tag(sync=True)
    steps = traitlets.Int(50).tag(sync=True)
    start = traitlets.List([1.2, 1.6]).tag(sync=True)


@app.class_definition(hide_code=True)
class TimeRiver(anywidget.AnyWidget):
    """One number instead of two, so that time fits on the page: SDE and ODE paths over the density."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, svg, art } = shell(el, "0 0 740 340", "df-river");
      const M = [[-1.527, .3], [.655, .7]], W = .1, H = v => 150 - v * 46, Q = t => 60 + t * .52;
      const dens = (x, a) => { const v = a * W * W + 1 - a, r = Math.sqrt(a); return M.reduce((s, [m, w]) => s + w * Math.exp(-((x - r * m) ** 2) / 2 / v) / Math.sqrt(2 * Math.PI * v), 0); };
      const slope = (x, a) => { const v = a * W * W + 1 - a, r = Math.sqrt(a), l = M.map(([m, w]) => Math.log(w) - (x - r * m) ** 2 / 2 / v), k = Math.max(...l), e = l.map(q => Math.exp(q - k)); return M.reduce((s, [m], i) => s + e[i] * (r * m - x), 0) / (e[0] + e[1]) / v; };
      const back = make("g");
      for (let i = 0; i < 65; i++) for (let j = 0; j < 50; j++) { const d = dens(3 - j * .12 - .06, abar[Math.round((i + .5) / 65 * T)]); if (d > .02) back.append(make("rect", { x: 60 + i * 8, y: H(3 - j * .12), width: 8.3, height: 5.8, fill: C.data, "fill-opacity": Math.min(.55, .5 * d) })); }
      svg.insertBefore(back, art);
      let mode = "sde", seed = Array.from({ length: 300 }, gauss);
      const modes = [["fwd", "Forward: add noise"], ["sde", "Back with dice (SDE)"], ["ode", "Back without dice (ODE)"]].map(([k, n]) => { const b = button(n, () => { mode = k; draw(); }); b.k = k; return b; });
      const knob = range("steps", 0, 4, 1, 3, () => draw()), sizes = [10, 30, 100, 300, 1000];
      bar.append(...modes, knob.row, button("Roll again", () => { seed = seed.map(gauss); draw(); }));
      const draw = () => {
        const N = sizes[+knob.input.value], ts = ladder(N), out = [], first = []; knob.out.textContent = N; modes.forEach(b => b.setAttribute("aria-pressed", b.k === mode));
        for (let r = 0; r < 300; r++) {
          const way = []; let x;
          if (mode === "fwd") { x = M[Math.random() < .3 ? 0 : 1][0] + W * gauss(); way.push([Q(0), H(x)]); const up = ts.slice().reverse();
            for (let i = 0; i < N; i++) { const b = 1 - abar[up[i + 1]] / abar[up[i]]; x = Math.sqrt(1 - b) * x + Math.sqrt(b) * gauss(); way.push([Q(up[i + 1]), H(x)]); } }
          else { x = seed[r]; way.push([Q(T), H(x)]);
            for (let i = 0; i < N; i++) { const a = abar[ts[i]], c = abar[ts[i + 1]], e = -Math.sqrt(1 - a) * slope(x, a), g = mode === "sde" ? Math.sqrt((1 - c) / (1 - a) * (1 - a / c)) : 0;
              x = Math.sqrt(c) * (x - Math.sqrt(1 - a) * e) / Math.sqrt(a) + Math.sqrt(Math.max(0, 1 - c - g * g)) * e + g * gauss(); way.push([Q(ts[i + 1]), H(x)]); } }
          first.push(x); if (r < 12) out.push(make("polyline", { points: path(way), fill: "none", stroke: mode === "ode" ? C.arrow : C.dice, "stroke-width": mode === "ode" ? 1.8 : 1, "stroke-opacity": .85 }));
        }
        // Histogram of the 300 endings, on the side where the paths end.
        const x0 = mode === "fwd" ? 588 : 52, dir = mode === "fwd" ? 1 : -1, a = mode === "fwd" ? abar[T] : 1;
        for (let j = 0; j < 40; j++) { const lo = -3 + j * .15, n = first.filter(v => v >= lo && v < lo + .15).length / 300 / .15, w = Math.min(130, n * (mode === "fwd" ? 150 : 17)); if (n) out.push(make("rect", { x: dir > 0 ? x0 : x0 - w, y: H(lo + .15), width: w, height: 6, fill: C.data, "fill-opacity": .8 })); }
        out.push(make("text", { x: 60, y: 332 }, "t = 0: data"), make("text", { x: 580, y: 332, "text-anchor": "end" }, "t = 1000: noise"), make("text", { x: 320, y: 332, "text-anchor": "middle", style: `fill:${C.time}` }, mode === "fwd" ? "time runs →" : "← time runs back"));
        if (mode !== "fwd") { const up = first.filter(v => v > -.4).length / 3; out.push(make("text", { x: 596, y: 40, class: "big" }, "Endings"), make("text", { x: 596, y: 62 }, `upper: ${up.toFixed(0)}% (data 70%)`), make("text", { x: 596, y: 80 }, `lower: ${(100 - up).toFixed(0)}% (data 30%)`)); }
        art.replaceChildren(...out);
        say.textContent = { fwd: "Orange: 12 forward paths. Blue bars: where 300 of them end. More and smaller steps give a finer zigzag, but the same crowd at every time.", sde: "Same crowd, run backwards: the arrows pull, the dice shake.", ode: "Green: no dice. The paths are smooth and never cross, yet at every time the crowd has the same shape (blue shade)." }[mode] + (N === 10 && mode !== "fwd" ? " Ten steps are rough: the paths have corners." : "");
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class TwoHalves(anywidget.AnyWidget):
    """One DDPM step taken apart: a DDIM step plus a Langevin step."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, svg, art } = shell(el, "0 0 740 402", "df-half");
      const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const knob = range("time t", 50, 1000, 10, model.get("t"), v => set("t", v)); bar.append(knob.row);
      const grip = make("circle", { r: 9, class: "handle", fill: C.grey, tabindex: 0, role: "slider", "aria-label": "the dot" }); svg.append(grip);
      const put = p => set("dot", p.map(v => +clamp(v, -2.6, 2.6).toFixed(3)));
      follow(svg, grip, (x, y) => put([(x - 200) / 66, (200 - y) / 66])); arrows(grip, (a, b) => put([model.get("dot")[0] + a / 10, model.get("dot")[1] + b / 10]));
      const draw = () => {
        const t = model.get("t"), p = model.get("dot"), a = abar[t], b = beta[t], s = score(p, a), out = [...blobs(a, .1), frame()];
        knob.input.value = t; knob.out.textContent = t;
        const flow = p.map((v, i) => (v + s[i]) / 2), up = s.map(v => v / 2), big = Math.max(Math.hypot(...flow), Math.hypot(...up), .2), k = 1.1 / big;
        const mid = p.map((v, i) => v + k * flow[i]), end = mid.map((v, i) => v + k * up[i]);
        out.push(dot(end, 24, C.dice, { "fill-opacity": .16, stroke: C.dice, "stroke-dasharray": "4 3" }), arrowTo(p, mid, C.time, 3.5), arrowTo(mid, end, C.arrow, 3.5));
        grip.setAttribute("cx", X(p[0])); grip.setAttribute("cy", Y(p[1]));
        const z = v => (b * Math.hypot(...v)).toFixed(4), row = (y, color, name, text) => out.push(make("rect", { x: 424, y: y - 12, width: 14, height: 14, rx: 3, fill: color }), make("text", { x: 446, y, class: "big", style: "font-size:14px" }, name), make("text", { x: 446, y: y + 18 }, text));
        out.push(make("text", { x: 424, y: 26, class: "big" }, `DDPM step, t = ${t}, β = ${b.toFixed(4)}`));
        row(64, C.time, "DDIM step: ½β (x + arrow)", `length ${z(flow)}. Moves the crowd to less noise.`); row(120, C.arrow, "Langevin climb: ½β · arrow", `length ${z(up)}. Climbs…`); row(176, C.dice, "Langevin shake: √β z", `typical length ${(Math.sqrt(2 * b)).toFixed(4)}. …and shakes.`);
        out.push(wrap(424, 232, "Both arrows are enlarged by the same factor. The shake is not to scale: one shake is far longer than one climb, but shakes point everywhere and mostly cancel.", 48));
        art.replaceChildren(...out);
        say.textContent = Math.hypot(...flow) < .35 * Math.hypot(...up) ? "Here the DDIM part almost rests: the crowd's shape hardly changes at this time." : "Drag the dot, or change the time.";
      };
      return listen(model, ["t", "dot"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    t = traitlets.Int(250).tag(sync=True)
    dot = traitlets.List([0.3, 1.6]).tag(sync=True)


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
def scatter(x, title, color=None, size=215):
    """A crowd of points as SVG, over the pale blobs of the true face."""
    centres, _, spread, _ = face()
    put = lambda v: size / 2 + v * size / 6
    body = "".join(
        f'<circle cx="{put(a):.1f}" cy="{put(-b):.1f}" r="{2 * spread * size / 6:.1f}" fill="{BLUE}" fill-opacity=".16"/>'
        for a, b in centres
    ) + "".join(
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
def ddpm_with(start, shake, last_shake, rng):
    """DDPM's 1000 steps with perfect arrows. shake: "fresh", "same" or "none"."""
    beta, abar = schedule()
    x, once = start.copy(), rng.normal(size=start.shape)
    for t in range(1000, 0, -1):
        x = (x - beta[t] / math.sqrt(1 - abar[t]) * exact_noise(x, t)) / math.sqrt(1 - beta[t])
        sigma = math.sqrt(beta[t] * (1 - abar[t - 1]) / (1 - abar[t])) if t > 1 else 0.3 * last_shake
        if shake != "none":
            x = x + sigma * (once if shake == "same" else rng.normal(size=x.shape))
    return x


@app.function(hide_code=True)
def anneal(levels, rng, count=300, total=600):
    """Langevin dynamics from noisy to clean faces, `total` steps in all."""
    abar, spread = schedule()[1], face()[2]
    x = rng.normal(size=(count, 2))
    for t in np.linspace(1000 if levels > 1 else 1, 1, levels).astype(int):
        size = 0.4 * (abar[t] * spread**2 + 1 - abar[t])
        for _ in range(total // levels):
            x = x + size / 2 * exact_score(x, abar[t]) + math.sqrt(size) * rng.normal(size=x.shape)
    return x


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
    # Diffusion models: DDPM and DDIM

    A diffusion model turns noise into pictures by following arrows that point towards real data. **DDPM** rolls dice at
    every step on the way; **DDIM** rolls them once.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Climb and shake<br/>(Langevin)"] -->|"walkers can't cross<br/>empty land"| B["2. Add noise<br/>to the data"]
        B -->|"real data has no<br/>formula for the arrows"| C["3. Learn the arrows<br/>(training)"]
        C -->|"use them to<br/>undo one step"| D["4. Walk back<br/>(DDPM)"]
        D -->|"keep the crowd,<br/>drop the dice"| E["5. No dice<br/>(DDIM, SDE)"]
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

            A photo is also one point, with a coordinate for every pixel and colour. Everything below works the same with
            a million coordinates; with two you can see it.

            Colours: <b style="color:#257de0">clean data</b>, <b style="color:#e8650a">a fresh Gaussian draw</b>,
            <b style="color:#0f9d76">arrows towards the data</b>, <b style="color:#8b5cf6">time</b>.
            """).style(max_width="430px"),
        ],
        justify="start",
        align="center",
        gap=1.5,
    )
    return


@app.cell(hide_code=True)
def _():
    bell_a = mo.ui.slider(0.2, 2, 0.1, value=0.8, label="spread of the first draw", show_value=True)
    bell_b = mo.ui.slider(0.2, 2, 0.1, value=1.2, label="spread of the second draw", show_value=True)
    return bell_a, bell_b


@app.cell(hide_code=True)
def _(bell_a, bell_b):
    _bell = lambda s, color, dash="": (
        f'<polyline fill="none" stroke="{color}" stroke-width="2" {dash} points="'
        + " ".join(f"{200 + 40 * v / 10:.0f},{120 - 45 * math.exp(-((v / 10) ** 2) / 2 / s**2) / s:.1f}" for v in range(-48, 49))
        + '"/>'
    )
    _both = math.hypot(bell_a.value, bell_b.value)
    mo.accordion(
        {
            "Optional refresher: Gaussian draws, and adding two of them": mo.vstack(
                [
                    mo.md(
                        "A **Gaussian draw** $z \\sim N(0, 1)$ is a random number from a bell curve around 0 with spread 1. Its **variance** is "
                        "the spread squared. Add two independent draws and you get a bell again, whose variance is the *sum* of the two."
                    ),
                    mo.hstack([bell_a, bell_b], justify="start"),
                    drawing(400, 126, _bell(bell_a.value, GREY) + _bell(bell_b.value, GREY) + _bell(_both, ORANGE)),
                    mo.md(
                        f"Orange, the sum: variance {bell_a.value:.1f}² + {bell_b.value:.1f}² = {_both**2:.2f}, so its spread is {_both:.2f}."
                    ),
                ]
            ),
            "Optional refresher: slope, logarithm and density": mo.md(r"""
            The **density** $p(x)$ says how crowded the data are at $x$. A **slope** $p'(x)$ says how fast it rises. The slope of
            the logarithm is $(\log p)' = p'/p$: the rise *relative* to the height. For the bell $p \propto e^{-x^2/2v}$ it is $-x/v$,
            an arrow back to the centre. With several coordinates there is one slope for each, which together make an arrow, written $\nabla \log p$.
            """),
            "Optional refresher: the average that is left when you can't know": mo.md(r"""
            Someone rolls a die and tells you only "it's even". Your best guess, if a miss costs its *square*, is the average of what
            remains: $(2 + 4 + 6)/3 = 4$. Such an average *given what you see* is written $E[\,\cdot \mid \text{seen}]$. A network trained
            with squared errors learns exactly this.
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
    ## 1. Climb and shake: Langevin dynamics

    To make new points of the face, let walkers loose on its landscape: high ground is where data are dense. **Press Play**,
    then switch *climb* or *shake* off and start again.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(HillWalk()),
            mo.callout(
                mo.md(
                    r"**Langevin dynamics:** $x \leftarrow x + \tfrac{\varepsilon}{2}\,\text{arrow}(x) + \sqrt{\varepsilon}\,z$, with a fresh Gaussian draw $z$ in every "
                    r"step. The arrow is the **score** $\nabla \log p(x)$. Climbing finds the data, shaking keeps the variety."
                ),
                kind="info",
            ),
            mo.md(
                "**It fails in one way.** Start all walkers in the mouth: they never reach the eyes, because the land between is empty. "
                "Even from random starts the shares are off, since each walker keeps the island it met first."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Why this mix is right": proof(
                [
                    (
                        r"\text{climb: } \tfrac{\varepsilon}{2} (\log p)' \cdot p",
                        "people carried past a point per step: speed times density",
                    ),
                    (r"(\log p)' \cdot p = \frac{p'}{p}\, p = p'", "slope of a logarithm"),
                    (r"\text{climb} = +\tfrac{\varepsilon}{2}\, p'", "a flow uphill"),
                    (r"\text{shake} = -\tfrac{\varepsilon}{2}\, p'", "a flow downhill: see the next tab"),
                    (r"\text{climb} + \text{shake} = 0", "a crowd shaped like p stays shaped like p"),
                ]
            ),
            "Where the shake's flow comes from": proof(
                [
                    (r"\text{hop } h = \pm\sqrt{\varepsilon}", "a coin instead of a Gaussian: same variance"),
                    (r"\text{right} = \tfrac12 h\, p(x - \tfrac h2)", "half of those within h on the left cross x"),
                    (r"\text{left} = \tfrac12 h\, p(x + \tfrac h2)", "and half of those on the right come back"),
                    (r"\tfrac12 h \left[ p(x - \tfrac h2) - p(x + \tfrac h2) \right]", "the net flow to the right"),
                    (r"\approx -\tfrac12 h^2 p' = -\tfrac{\varepsilon}{2}\, p'", "slope times distance h: from crowded to empty"),
                ]
            ),
            "What is exact here": mo.md("""
            Both proofs drop terms that vanish faster than ε, so the balance is exact only for tiny steps; at ε = 0.03 the walkers
            overshoot a blob (try it). They also say only that the face, once reached, *stays*. Getting there can take forever, as the mouth shows.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Add noise: the forward process

    Section 1's walkers got stuck because the land between the islands is empty. Noise fills it. **Drag the time** and watch the
    green arrows: from about $t = 300$ on, no island is cut off any more.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(NoiseTime()),
            mo.callout(
                mo.md(
                    r"**Forward process.** One small step: $x_t = \sqrt{1-\beta_t}\,x_{t-1} + \sqrt{\beta_t}\,z_t$. All steps at once: "
                    r"$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon$, where $\bar\alpha_t$ is the product of all $1-\beta$ so far. "
                    r"**$t$ draws, or one draw: the same chances.**"
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    _t = np.arange(0, 1001, 10)
    _cos = lambda t: np.cos((t / 1000 + 0.008) / 1.008 * math.pi / 2) ** 2
    _plans = pd.concat(
        [
            pd.DataFrame({"time t": _t, "picture kept, ᾱ": schedule()[1][_t], "schedule": "linear (DDPM)"}),
            pd.DataFrame({"time t": _t, "picture kept, ᾱ": _cos(_t) / _cos(0), "schedule": "cosine (2021)"}),
        ]
    )
    mo.ui.tabs(
        {
            "Why one draw is enough": proof(
                [
                    (r"x_1 = \sqrt{a_1}\, x_0 + \sqrt{1-a_1}\, z_1", "step 1, with a = 1 − β"),
                    (r"x_2 = \sqrt{a_2}\, x_1 + \sqrt{1-a_2}\, z_2", "step 2"),
                    (r"\text{picture: } \sqrt{a_2 a_1}\, x_0", "insert step 1: the factors multiply"),
                    (r"\text{variance: } a_2 (1-a_1) + (1-a_2)", "independent draws: variances add"),
                    (r"= 1 - a_1 a_2", "multiply out"),
                    (
                        r"x_2 = \sqrt{\bar\alpha_2}\, x_0 + \sqrt{1-\bar\alpha_2}\, \varepsilon",
                        "the same form again; repeat for every step",
                    ),
                ]
            ),
            "Why shrink at all?": proof(
                [
                    (r"\text{variance of } x_{t-1} = 1", "the data are scaled to spread 1"),
                    (r"(1-\beta)\cdot 1 + \beta = 1", "shrinking makes room for the noise"),
                    (r"x_{1000} \approx N(0, 1)", "so the end is always the same, known bell"),
                ]
            ),
            "How fast?": mo.vstack(
                [
                    alt.Chart(_plans)
                    .mark_line(strokeWidth=2.5)
                    .encode(
                        x=alt.X("time t:Q"),
                        y=alt.Y("picture kept, ᾱ:Q"),
                        color=alt.Color("schedule:N", scale=alt.Scale(range=[GREY, VIOLET])),
                    )
                    .properties(width=420, height=200),
                    mo.md(
                        "DDPM lets β grow from 0.0001 to 0.02 in 1,000 steps. For small images this destroys the picture early and wastes "
                        "the last steps; [a later paper](https://arxiv.org/abs/2102.09672) uses a cosine instead."
                    ),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    levels = mo.ui.slider(steps=[1, 2, 3, 5, 10, 20, 30], value=1, label="noise levels", show_value=True)
    return (levels,)


@app.cell(hide_code=True)
def _(levels):
    _x = anneal(levels.value, np.random.default_rng(2), count=600)
    _far = sum(abs(a - b) for a, b in zip(island_shares(_x)[:3], (0.15, 0.25, 0.6), strict=True)) / 2
    mo.vstack(
        [
            mo.md(
                "### Langevin, repaired\nStart with the noisiest face, walk a little, switch to a less noisy one, and so on. The total "
                "stays 600 steps. This is *annealed Langevin dynamics*, the direct ancestor of DDPM's sampler."
            ),
            levels,
            mo.hstack(
                [
                    scatter(_x, f"{levels.value} noise level{'s' if levels.value > 1 else ''}"),
                    mo.callout(
                        mo.md(
                            f"{say_shares(_x)}.\n\nData: wink 15%, eye 25%, mouth 60%.\n\n**{_far:.0%} of the walkers are on the wrong island.** "
                            + (
                                "With one level, the first island is final."
                                if levels.value == 1
                                else "Still too few levels: the face changes too much from one to the next."
                                if _far > 0.045
                                else "Walkers choose their island while there is no empty land yet."
                            )
                        ),
                        kind="success" if _far <= 0.045 else "warn",
                    ).style(max_width="380px"),
                ],
                justify="start",
                align="center",
                gap=1.5,
            ),
            mo.md(
                "*The idea is from [Song and Ermon (2019)](https://arxiv.org/abs/1907.05600), who add noise without shrinking the picture. With 600 "
                "walkers, 2 to 3% can be luck.*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Learn the arrows: training

    So far the arrows came from a formula for our face. Photos have no such formula, but section 2 gives a way out: **we add the
    noise ourselves, so we know the answer**. Step through one round of training.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(TrainStep()),
            mo.callout(
                mo.md(
                    r"**Guessing the noise is learning the arrow:** $\text{arrow}(x_t) = -\,\varepsilon_{\text{guess}} / \sqrt{1-\bar\alpha_t}$. "
                    r"One Gaussian draw per example is enough for training, whatever $t$ is."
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
            "Noise = arrow": proof(
                [
                    (
                        r"\log q = -\frac{|x_t - \sqrt{\bar\alpha}\, x_0|^2}{2(1-\bar\alpha)}",
                        "the bell around one clean point (plus a constant)",
                    ),
                    (r"\text{slope} = -\frac{x_t - \sqrt{\bar\alpha}\, x_0}{1-\bar\alpha}", "slope of a square"),
                    (
                        r"x_t - \sqrt{\bar\alpha}\, x_0 = \sqrt{1-\bar\alpha}\; \varepsilon",
                        "that difference is the noise we added",
                    ),
                    (
                        r"\text{slope} = -\frac{\varepsilon}{\sqrt{1-\bar\alpha}}",
                        "the arrow is the noise, turned round and rescaled",
                    ),
                ],
                height=225,
            ),
            "But x₀ is unknown": proof(
                [
                    (r"q(x_t) = \text{avg}_{x_0}\; q(x_t | x_0)", "the crowd is a mix of bells, one per clean point"),
                    (
                        r"\frac{q'}{q} = \frac{\text{avg}\; q(x_t|x_0) \cdot \text{slope}}{q(x_t)}",
                        "slope of the log; each bell's slope is q times its log slope",
                    ),
                    (r"= E[\,\text{slope} \mid x_t\,]", "weights that say how likely each clean point is"),
                    (r"= -\frac{E[\,\varepsilon \mid x_t\,]}{\sqrt{1-\bar\alpha}}", "insert the first tab"),
                    (r"\text{best guess} = E[\,\varepsilon \mid x_t\,]", "and squared errors teach exactly this average"),
                ],
                height=225,
            ),
            "Where the loss comes from": proof(
                [
                    (r"-\log p(x_0) \le \sum_t KL_t + \text{rest}", "DDPM starts from a bound on how unlikely real data are"),
                    (
                        r"KL_t = \frac{|\mu_{\text{true}} - \mu_{\text{model}}|^2}{2\sigma^2}",
                        "two bells of equal width: compare the centres",
                    ),
                    (
                        r"\mu_{\text{true}} - \mu_{\text{model}} = c\, (\varepsilon_{\text{guess}} - \varepsilon)",
                        "section 4: both centres contain x, which cancels",
                    ),
                    (
                        r"KL_t = \frac{c^2}{2\sigma^2}\, |\varepsilon - \varepsilon_{\text{guess}}|^2",
                        "a weight for each time, times the miss",
                    ),
                    (r"L = |\varepsilon - \varepsilon_{\text{guess}}|^2", "DDPM drops the weight: better pictures, simpler code"),
                ],
                height=225,
            ),
            "The training code": mo.md("""
            ```python
            beta = torch.linspace(1e-4, 0.02, 1000)
            abar = torch.cumprod(1 - beta, dim=0)                # abar[t-1]: share of the picture left at time t

            def training_step(model, optimizer, x0):             # x0: a batch of clean data, shape (batch, ...)
                shape = (len(x0),) + (1,) * (x0.dim() - 1)
                t = torch.randint(1, 1001, (len(x0),))           # a random noise level for each example
                eps = torch.randn_like(x0)                       # the only Gaussian draw
                a = abar[t - 1].view(shape)
                xt = a.sqrt() * x0 + (1 - a).sqrt() * eps        # jump to time t
                loss = ((eps - model(xt, t)) ** 2).mean()        # guess the noise
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                return loss.item()
            ```
            PyTorch isn't available in this page; the network below runs the same loop written in NumPy.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    trained, losses = train(1500, keep=(0, 50, 200, 600))
    return losses, trained


@app.cell(hide_code=True)
def _(trained):
    stop_at = mo.ui.slider(steps=sorted(trained), value=200, label="training steps", show_value=True)
    return (stop_at,)


@app.cell(hide_code=True)
def _(losses, stop_at, trained):
    _weights = trained[stop_at.value]
    _start = np.random.default_rng(5).normal(size=(350, 2))
    _made = sample(lambda x, t: network(_weights, x, np.full(len(x), t))[-1], 100, 1.0, _start, np.random.default_rng(6))
    _smooth = pd.Series(losses).rolling(30, min_periods=1).mean()
    _curve = pd.DataFrame({"training step": np.arange(1, len(losses) + 1), "loss": _smooth})[::5]
    mo.vstack(
        [
            mo.md(
                "### A real network, trained on this page\nAbout 9,000 weights, 1,500 rounds with 128 examples each. **Move the slider** to see what the network "
                "makes of noise after that much training (section 4 explains how)."
            ),
            stop_at,
            mo.hstack(
                [
                    scatter(_made, f"Made after {stop_at.value} steps"),
                    alt.layer(
                        alt.Chart(_curve)
                        .mark_line(color=GREEN, strokeWidth=2)
                        .encode(
                            x=alt.X("training step:Q", title="training step"),
                            y=alt.Y("loss:Q", title="loss", scale=alt.Scale(domain=[0, 2])),
                        ),
                        alt.Chart(pd.DataFrame({"y": [0.4]}))
                        .mark_rule(color=RED, strokeDash=[5, 4])
                        .encode(y=alt.Y("y:Q", title="loss")),
                        alt.Chart(pd.DataFrame({"x": [stop_at.value]}))
                        .mark_rule(color=VIOLET, strokeWidth=2)
                        .encode(x=alt.X("x:Q", title="training step")),
                    ).properties(width=300, height=190),
                ],
                justify="start",
                align="center",
                gap=1.5,
            ),
            mo.md(
                "Red: 0.40, the loss of a *perfect* network. It isn't 0, because one noisy dot can come from many places. "
                "Always answering 0 would give 2."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Walk back: DDPM sampling

    Section 3 gave us arrows for every noise level. Now start with pure noise and use them to undo the forward steps, one by one.
    **Press "Next part"** to see the three parts of a step.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(WalkBack()),
            mo.callout(
                mo.md(
                    r"**One DDPM step:** $x_{t-1} = \frac{1}{\sqrt{1-\beta_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon_{\text{guess}}\Big) + \sigma_t z$. "
                    r"The bracket is parts 1 and 2 together; $\sigma_t z$ is part 3."
                ),
                kind="info",
            ),
            mo.md("*Perfect arrows, and larger steps than DDPM's 1,000, so that you can see them.*"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Why this formula": proof(
                [
                    (
                        r"q(x_{t-1} | x_t, x_0) \propto q(x_t | x_{t-1})\, q(x_{t-1} | x_0)",
                        "Bayes: where was the dot one step ago?",
                    ),
                    (
                        r"\frac{1}{\sigma^2} = \frac{1-\beta_t}{\beta_t} + \frac{1}{1-\bar\alpha_{t-1}}",
                        "two bells multiplied: their sharpness adds",
                    ),
                    (r"\sigma^2 = \beta_t \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}", "simplified: a bit less than β"),
                    (
                        r"\mu = \frac{\sqrt{1-\beta_t}\,(1-\bar\alpha_{t-1})\, x_t + \sqrt{\bar\alpha_{t-1}}\,\beta_t\, x_0}{1-\bar\alpha_t}",
                        "the centre: a weighted average of x_t and x_0",
                    ),
                    (
                        r"x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\varepsilon}{\sqrt{\bar\alpha_t}}",
                        "x_0 is unknown: write it with the noise",
                    ),
                    (
                        r"\mu = \frac{1}{\sqrt{1-\beta_t}} \left( x_t - \frac{\beta_t\, \varepsilon}{\sqrt{1-\bar\alpha_t}} \right)",
                        "insert, then let the network guess the noise",
                    ),
                ],
                height=225,
            ),
            "Why small steps?": mo.md(r"""
            Given $x_0$, the step back is exactly a bell. But we *don't* know $x_0$, and the true step back mixes the bells of all
            candidates: possibly two humps, one per island. If $\beta_t$ is small, all these bells nearly coincide and one bell is a good
            answer. That is why DDPM needs many small steps.
            """),
            "Every step and its purpose": mo.md(r"""
            | Sampling step | Purpose | Without it |
            | :--- | :--- | :--- |
            | start: draw $x_T \sim N(0,1)$ | enter where the crowd is known | no place to start |
            | for $t = T \dots 1$ | big shapes first, details last | one step gives a blurry average |
            | tell the network $t$ | each noise level has its own arrows | wrong arrows |
            | subtract a little of the guessed noise | climb towards the data | noise stays noise |
            | divide by $\sqrt{1-\beta_t}$ | undo the forward shrinking | a face that is too small |
            | add $\sigma_t z$ | keep the right spread | everything collapses |
            | no $z$ in the last step | don't leave dirt on the result | a slightly noisy picture |
            """),
            "The sampling code": mo.md("""
            ```python
            @torch.no_grad()
            def sample(model, shape, steps=1000, eta=1.0):       # eta=1: DDPM, eta=0: DDIM (section 5)
                alphas = torch.cat([torch.ones(1), abar])        # alphas[0] = 1: no noise
                times = torch.linspace(1000, 0, steps + 1).round().long().tolist()
                x = torch.randn(shape)                           # draw 1: the start
                for t, s in zip(times, times[1:]):
                    a, c = alphas[t], alphas[s]
                    eps = model(x, torch.full((shape[0],), t))
                    x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()   # part 1: guess the clean point
                    sigma = eta * ((1 - c) / (1 - a) * (1 - a / c)).sqrt()
                    x = c.sqrt() * x0 + (1 - c - sigma**2).clamp(min=0).sqrt() * eps   # part 2: go part of the way
                    if s > 0 and eta > 0:
                        x = x + sigma * torch.randn_like(x)      # part 3: one draw per step
                return x
            ```
            With `steps=1000, eta=1` this is the DDPM formula above, only written in three parts.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    without = mo.ui.dropdown(
        [
            "nothing changed",
            "start at 0 instead of a draw",
            "no shake at all",
            "the same shake every step",
            "also shake in the last step",
        ],
        value="no shake at all",
        label="change",
    )
    return (without,)


@app.cell(hide_code=True)
def _(without):
    _rng = np.random.default_rng(3)
    _draw = _rng.normal(size=(300, 2))
    _kind = without.value
    _x = ddpm_with(
        0 * _draw if _kind.startswith("start") else _draw,
        {"no shake at all": "none", "the same shake every step": "same"}.get(_kind, "fresh"),
        _kind.startswith("also"),
        _rng,
    )
    _why = {
        "nothing changed": "Two sources: one draw for the start, and a fresh one in each of the other steps but the last.",
        "start at 0 instead of a draw": "Surprise: **still a good face.** Of the start, almost nothing survives 1,000 shakes. In DDPM the shakes are the real source of variety.",
        "no shake at all": "**Everything collapses to one point.** DDPM's formula pulls hard, counting on the shake to push back.",
        "the same shake every step": "**Destroyed.** Fresh draws point everywhere and mostly cancel; a repeated one adds up. Each step needs a *new* draw.",
        "also shake in the last step": "**Dirty.** No later step can clean this noise up (exaggerated here to make it visible).",
    }[_kind]
    mo.vstack(
        [
            mo.md(
                "### What is each random draw for?\nThe full 1,000 steps for 300 points. **Take one source of randomness away:**"
            ),
            without,
            mo.hstack(
                [
                    scatter(_x, _kind.capitalize(), BLUE if _kind.startswith(("nothing", "start")) else RED),
                    mo.callout(
                        mo.md(f"{_why}\n\n{say_shares(_x)}."),
                        kind="success" if _kind.startswith(("nothing", "start")) else "warn",
                    ).style(max_width="400px"),
                ],
                justify="start",
                align="center",
                gap=1.5,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Turn the dice off: DDIM and the SDE

    Section 4's shakes are costly: they need many small steps. But training only ever used the crowd *at one time* $t$, never the
    path between times. So any walk that keeps the crowd right will do. **Turn η down to 0.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(Fan()),
            mo.callout(
                mo.md(
                    r"**DDIM's family:** $x_s = \sqrt{\bar\alpha_s}\,\hat x_0 + \sqrt{1-\bar\alpha_s-\sigma^2}\,\varepsilon_{\text{guess}} + \sigma z$, with $\sigma = \eta\,\sigma_{\text{DDPM}}$ "
                    r"and *any* earlier time $s$. Same network, no new training."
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
            "Why the crowd stays right": proof(
                [
                    (
                        r"x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\; \varepsilon",
                        "suppose the crowd is right at time t",
                    ),
                    (
                        r"x_s = \sqrt{\bar\alpha_s}\, x_0 + \sqrt{1-\bar\alpha_s-\sigma^2}\; \varepsilon + \sigma z",
                        "one step with the true x_0 and ε",
                    ),
                    (r"\text{variance} = (1-\bar\alpha_s-\sigma^2) + \sigma^2", "two independent bells"),
                    (r"= 1-\bar\alpha_s", "σ drops out: right at time s, for every σ"),
                    (r"\sigma = 0 \text{ is allowed}", "old noise is reused instead of drawing new noise"),
                ],
                height=225,
            ),
            "Why it can take big steps": proof(
                [
                    (
                        r"\frac{x_s}{\sqrt{\bar\alpha_s}} = \hat x_0 + \frac{\sqrt{1-\bar\alpha_s}}{\sqrt{\bar\alpha_s}}\; \varepsilon_{\text{guess}}",
                        "DDIM with σ = 0, divided by the shrinking factor",
                    ),
                    (
                        r"y = \frac{x}{\sqrt{\bar\alpha}}, \quad n = \frac{\sqrt{1-\bar\alpha}}{\sqrt{\bar\alpha}}",
                        "new names: picture at full size, noise level",
                    ),
                    (
                        r"y_s = \hat x_0 + n_s\, \varepsilon_{\text{guess}}, \quad y_t = \hat x_0 + n_t\, \varepsilon_{\text{guess}}",
                        "the same line for both times",
                    ),
                    (r"y_s - y_t = (n_s - n_t)\; \varepsilon_{\text{guess}}", "subtract"),
                    (r"\frac{dy}{dn} = \varepsilon_{\text{guess}}", "straight pieces along a smooth curve: Euler's method"),
                ],
                height=225,
            ),
            "On real pictures": mo.vstack(
                [
                    alt.Chart(
                        pd.DataFrame(
                            [
                                (s, e, v)
                                for e, row in {
                                    "DDIM (η = 0)": (13.36, 6.84, 4.67, 4.16, 4.04),
                                    "DDPM (η = 1)": (41.07, 18.36, 8.01, 5.78, 4.73),
                                }.items()
                                for s, v in zip((10, 20, 50, 100, 1000), row, strict=True)
                            ],
                            columns=["steps", "sampler", "FID"],
                        )
                    )
                    .mark_line(point=True, strokeWidth=2.5)
                    .encode(
                        x=alt.X("steps:Q", scale=alt.Scale(type="log"), axis=alt.Axis(values=[10, 20, 50, 100, 1000])),
                        y=alt.Y("FID:Q", title="FID (lower is better)"),
                        color=alt.Color("sampler:N", scale=alt.Scale(range=[GREEN, ORANGE])),
                    )
                    .properties(width=420, height=210),
                    mo.md(
                        "CIFAR-10, [table 1 of the DDIM paper](https://arxiv.org/abs/2010.02502). FID measures how far made pictures are from real ones. "
                        "With 1,000 steps DDPM's own, slightly larger shake is best (3.17). On our face, with two coordinates and perfect arrows, both do about equally well."
                    ),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(r"""
            ### The same story in continuous time: the SDE

            Make the steps ever smaller and the zigzag becomes a **stochastic differential equation**: a rule for a tiny move, with a pull
            and a shake. One coordinate is enough to see it; now time gets its own axis.
            """),
            mo.ui.anywidget(TimeRiver()),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "From steps to the SDE": proof(
                [
                    (r"x_{t} = \sqrt{1-\beta}\; x_{t-1} + \sqrt{\beta}\; z", "one forward step"),
                    (r"\sqrt{1-\beta} \approx 1 - \tfrac12 \beta", "for small β"),
                    (r"x_t - x_{t-1} \approx -\tfrac12 \beta\, x_{t-1} + \sqrt{\beta}\; z", "pull to 0, plus a shake"),
                    (
                        r"dx = -\tfrac12 \beta(t)\, x\, dt + \sqrt{\beta(t)}\; dw",
                        "tiny steps: dw stands for a draw with variance dt",
                    ),
                ]
            ),
            "Shake = pull": proof(
                [
                    (r"\text{flow of the shake} = -\tfrac12 \beta\, p'", "section 1, with β in the place of ε"),
                    (r"= \left( -\tfrac12 \beta\, \frac{p'}{p} \right) p", "written as speed times density"),
                    (
                        r"\text{speed} = -\tfrac12 \beta \cdot \text{arrow}",
                        "a pull that moves the crowd exactly as the shake does",
                    ),
                    (
                        r"dx = \left( -\tfrac12 \beta x - \tfrac12 \beta\, \text{arrow} \right) dt",
                        "swap the shake for it: no dice, same crowd (the ODE)",
                    ),
                ]
            ),
            "Run it backwards": proof(
                [
                    (r"\text{back: } +\tfrac12 \beta\, (x + \text{arrow})", "the ODE has no dice: just reverse the move"),
                    (
                        r"\tfrac12 \beta \cdot \text{arrow} + \sqrt{\beta}\; z",
                        "a Langevin step changes nothing for the crowd (section 1)",
                    ),
                    (
                        r"\text{sum: } \tfrac12 \beta x + \beta \cdot \text{arrow} + \sqrt{\beta}\; z",
                        "so add it: the reverse SDE",
                    ),
                    (
                        r"\frac{x + \beta \cdot \text{arrow}}{\sqrt{1-\beta}} + \sqrt{\beta}\; z",
                        "the same to first order in β: DDPM's step",
                    ),
                ]
            ),
            "Dictionary": mo.md(r"""
            | Continuous time | In steps | Dice |
            | :--- | :--- | :---: |
            | forward SDE: $dx = -\tfrac12\beta x\,dt + \sqrt\beta\,dw$ | adding noise (section 2) | yes |
            | reverse SDE: $dx = [-\tfrac12\beta x - \beta\,\text{arrow}]\,dt + \sqrt\beta\,d\bar w$ | **DDPM sampling** | yes |
            | probability flow ODE: $dx = [-\tfrac12\beta x - \tfrac12\beta\,\text{arrow}]\,dt$ | **DDIM sampling** (η = 0) | no |
            | Langevin SDE: $dx = \tfrac12\,\text{arrow}\,dt + dw$ | section 1 | yes |

            In the two backward rows, time runs down, so $dt$ is negative. The reversal is a theorem of Anderson (1982);
            [Song et al. (2021)](https://arxiv.org/abs/2011.13456) used it to unite these methods. DDIM and the plain ODE solver agree for small steps;
            DDIM's larger steps are cleverer, because they follow $dy/dn$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(r"""
            ### The punchline: DDPM = DDIM + Langevin

            A DDIM step moves the crowd to the next noise level. A Langevin step, from section 1, leaves the crowd as it is but shuffles
            everyone. **DDPM does both at once.** Drag the dot.
            """),
            mo.ui.anywidget(TwoHalves()),
            mo.callout(
                mo.md(
                    "**So why shuffle?** Section 1's walk heads for the right crowd, so it repairs small errors from earlier steps. The price: many small steps. "
                    "DDIM repairs nothing, but strides. η mixes the two. The last lab shows it with a learned network: compare η = 0 and η = 1 at 250 steps."
                ),
                kind="success",
            ),
            mo.md(
                "*Exact for tiny steps. In DDPM's 1,000 steps, the difference is below 4% of the Langevin part at the three times we tested.*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    picture_size = mo.ui.dropdown(
        {"our face: 2 numbers": 2, "CIFAR-10: 32 × 32 × 3": 3072, "photo: 512 × 512 × 3": 786432},
        value="CIFAR-10: 32 × 32 × 3",
        label="one picture",
    )
    n_steps = mo.ui.slider(steps=[10, 20, 50, 100, 250, 1000], value=1000, label="sampling steps", show_value=True)
    return n_steps, picture_size


@app.cell(hide_code=True)
def _(n_steps, picture_size):
    _d, _s = picture_size.value, n_steps.value
    _rows = [
        ("**Training**, one example", "ε, the noise to guess", 1),
        ("Training without the shortcut, t = 500", "one z per forward step", 500),
        (f"**DDPM sampling**, {_s} steps", f"start x_T, and {_s - 1:,} shakes z", _s),
        (f"**DDIM sampling**, {_s} steps", "start x_T only", 1),
        (f"Annealed Langevin, {_s} steps", f"start, and {_s:,} shakes", _s + 1),
    ]
    mo.vstack(
        [
            mo.md(
                "## How many Gaussian draws?\n**Three sources in all:** ε in training, the start $x_T$, and the shakes $z$. DDPM uses all three; DDIM drops the shakes. "
                "Each draw is a whole picture of independent random numbers."
            ),
            mo.hstack([picture_size, n_steps], justify="start"),
            mo.md(
                "| | Which draws | Draws | Random numbers |\n| :--- | :--- | ---: | ---: |\n"
                + "\n".join(f"| {a} | {b} | {n:,} | {n * _d:,} |" for a, b, n in _rows)
            ),
            mo.md(
                "Training also picks the data point and the time $t$ at random, but not from a Gaussian. The last sampling step never shakes."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Putting it together

    The network from section 3 now makes the face, with every choice in your hands.
    """)
    return


@app.cell(hide_code=True)
def _(trained):
    source = mo.ui.dropdown(
        {"perfect arrows": None} | {f"network, {k} training steps": k for k in sorted(trained)},
        value="network, 1500 training steps",
        label="arrows from",
    )
    dice = mo.ui.slider(0, 1, 0.25, value=0, label="dice η", show_value=True)
    how_many = mo.ui.slider(steps=[1, 2, 5, 10, 20, 50, 100, 250], value=50, label="sampling steps", show_value=True)
    seed = mo.ui.slider(1, 20, 1, value=1, label="start noise no.", show_value=True)
    mo.vstack([mo.hstack([source, dice], justify="start"), mo.hstack([how_many, seed], justify="start")])
    return dice, how_many, seed, source


@app.cell(hide_code=True)
def _(dice, how_many, seed, source, trained):
    _guess = exact_noise if source.value is None else lambda x, t: network(trained[source.value], x, np.full(len(x), t))[-1]
    _from = np.random.default_rng(seed.value).normal(size=(400, 2))
    _x = sample(_guess, how_many.value, dice.value, _from, np.random.default_rng(seed.value + 100))
    _lost = island_shares(_x)[3]
    _draws = how_many.value if dice.value else 1
    mo.vstack(
        [
            mo.hstack(
                [
                    scatter(_from, "Start: 400 Gaussian draws", GREY),
                    scatter(_x, f"After {how_many.value} step{'s' if how_many.value > 1 else ''}"),
                ],
                justify="start",
                gap=1.5,
            ),
            mo.callout(
                mo.md(
                    f"{say_shares(_x)}. {_draws} Gaussian draw{'s' if _draws > 1 else ''} and {how_many.value} network call{'s' if how_many.value > 1 else ''} per point.\n\n"
                    + (
                        "**Untrained:** the arrows are random."
                        if source.value == 0
                        else "**One step gives the average of all data:** the best guess of the clean point, made from pure noise."
                        if how_many.value == 1 and source.value is None
                        else "**One step is hopeless:** the guess is divided by √ᾱ = 0.006, which makes the network's small errors 160 times larger."
                        if how_many.value == 1
                        else "**A good face.**"
                        if _lost < 0.1
                        else "**Rough.** Take more steps, or a better trained network."
                    )
                ),
                kind="success" if _lost < 0.1 and how_many.value > 1 else "warn",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    reader_code = mo.ui.code_editor(
        value=dedent("""\
        def ddim_step(x, guess, a_now, a_next):
            # x: one coordinate now; guess: the network's noise guess
            # a_now, a_next: how much of the picture is left (ᾱ) now and after the step
            clean = x                       # fix: part 1, guess the clean point
            return clean                    # fix: part 2, go to the noise level a_next
        """),
        language="python",
    )
    mo.vstack(
        [
            mo.md(
                "## Your turn\n\nWrite one DDIM step (η = 0) for one coordinate. `math` is available. Click outside the box to test it."
            ),
            reader_code,
        ]
    )
    return (reader_code,)


@app.cell(hide_code=True)
def _(reader_code):
    _cases = [
        ("the last step returns the clean point", (0.98, 1.5, 0.64, 1.0), 0.1),
        ("a step to the same level changes nothing", (0.7, -0.4, 0.5, 0.5), 0.7),
        ("without noise, only the size changes", (0.6, 0.0, 0.36, 0.81), 0.9),
        ("a normal step", (1.2, 0.5, 0.25, 0.64), 0.8 * (1.2 - math.sqrt(0.75) * 0.5) / 0.5 + 0.6 * 0.5),
    ]
    try:
        _got = run_reader_code(reader_code.value, "ddim_step", [args for _, args, _ in _cases])
        _ok = [
            isinstance(g, int | float) and math.isclose(g, want, abs_tol=1e-6)
            for g, (_, _, want) in zip(_got, _cases, strict=True)
        ]
        _out = mo.callout(
            mo.md(
                ("**All right.** This line, 20 to 50 times, is the whole DDIM sampler.\n\n" if all(_ok) else "**Not yet.**\n\n")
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
            "Hint": mo.md(r"""
            Part 1 solves $x = \sqrt{a_{\text{now}}}\,\text{clean} + \sqrt{1-a_{\text{now}}}\,\text{guess}$ for *clean*. Part 2 uses the same
            formula with $a_{\text{next}}$.
            """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What does each part do?",
            left=["the arrow (score)", "the shake z", "the noise ε in training", "the start x_T", "η = 0"],
            right=[
                "points to denser data",
                "keeps the crowd spread out",
                "is the answer the network must guess",
                "is the only draw left in DDIM",
                "turns DDPM's sampler into DDIM",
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
            - Diffusion, first version: [Sohl-Dickstein et al. (2015)](https://arxiv.org/abs/1503.03585). Langevin with many noise levels:
              [Song and Ermon (2019)](https://arxiv.org/abs/1907.05600).
            - DDPM: [Ho, Jain and Abbeel (2020)](https://arxiv.org/abs/2006.11239). DDIM: [Song, Meng and Ermon (2020)](https://arxiv.org/abs/2010.02502).
            - The SDE view: [Song et al. (2021)](https://arxiv.org/abs/2011.13456). Cosine schedule: [Nichol and Dhariwal (2021)](https://arxiv.org/abs/2102.09672).

            **Limits.** The data are made up and have two coordinates; real models use large networks that see whole pictures. Except in the
            training demo and the last lab, the arrows are exact. The flow proofs are written for one coordinate and drop terms that vanish for tiny steps. DDIM's paper
            writes α where DDPM writes ᾱ; this page follows DDPM. Not covered: text prompts and guidance, latent diffusion, faster solvers, flow matching.
            """)
        }
    )
    return


if __name__ == "__main__":
    app.run()
