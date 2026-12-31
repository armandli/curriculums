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
# title = "Stochastic differential equations: push, shake, and an ODE for the crowd"
# summary = "Let a pollen grain dance in water, see why its path stays rough at every size and needs its own chain rule, prove that a solution exists, then turn off the dice and get an ODE that moves the whole crowd in the same way, in many dimensions, with sudden jumps, with noise that remembers, along rough paths, and even backwards from noise to data."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Stochastic differential equations")

with app.setup:
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour: blue = grains with dice, orange = the push, purple = the shake, green = no dice
    # (the ODE, or the law of the crowd), red = wrong.

    SDE = '''"""Simulate a stochastic differential equation, and its probability flow ODE."""

import numpy as np


def simulate(push, shake, x, times, rng):
    """dX = push(X, t) dt + shake(t) dW, by Euler-Maruyama. Returns all steps."""
    path = [x]
    for t, dt in zip(times, np.diff(times)):
        kick = rng.normal(size=x.shape) * np.sqrt(abs(dt))
        x = x + push(x, t) * dt + shake(t) * kick
        path.append(x)
    return np.array(path)


def flow_of(push, shake, slope):
    """The velocity of the ODE that moves the crowd in the same way."""
    return lambda x, t: push(x, t) - 0.5 * shake(t) ** 2 * slope(x, t)


def solve(velocity, x, times):
    """dx/dt = velocity(x, t), by Heun's method. Times may run backwards."""
    path = [x]
    for t, dt in zip(times, np.diff(times)):
        v = velocity(x, t)
        x = x + dt / 2 * (v + velocity(x + dt * v, t + dt))
        path.append(x)
    return np.array(path)


def improve(push, shake, path, kicks, times):
    """Put a guess into the right-hand side, with the same noise."""
    dt = np.diff(times)
    steps = push(path[:-1]) * dt + shake(path[:-1]) * kicks
    return path[0] + np.concatenate([[0.0], np.cumsum(steps)])


def simulate_many(push, G, x, times, rng):
    """dX = push(X, t) dt + G dW. x: grains by dimensions, G: dimensions by sources."""
    path = [x]
    for t, dt in zip(times, np.diff(times)):
        kicks = rng.normal(size=(len(x), G.shape[1])) * np.sqrt(dt)
        x = x + push(x, t) * dt + kicks @ G.T
        path.append(x)
    return np.array(path)


def flow_of_many(push, G, slope):
    """The ODE velocity in many dimensions. slope gives one row per grain."""
    D = G @ G.T
    return lambda x, t: push(x, t) - 0.5 * slope(x, t) @ D


def simulate_jumps(push, shake, rate, size, x, times, rng):
    """Like simulate, plus jumps of size(rng, n), on average `rate` per second."""
    path = [x]
    for t, dt in zip(times, np.diff(times)):
        x = x + push(x, t) * dt + shake(t) * np.sqrt(dt) * rng.normal(size=x.shape)
        hit = rng.random(x.shape) < 1 - np.exp(-rate * dt)
        x = x + hit * size(rng, len(x))
        path.append(x)
    return np.array(path)


def memory_kicks(H, times, grains, rng):
    """Steps of fractional Brownian motion on an even grid, one row per grain.

    H = 0.5 gives fresh kicks, H > 0.5 trends, H < 0.5 steps that turn back.
    """
    n, dt = len(times) - 1, times[1] - times[0]
    k = np.abs(np.arange(n)[:, None] - np.arange(n)).astype(float)
    ties = ((k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H)) / 2
    mix = np.linalg.cholesky(ties)  # turns fresh dice into tied ones
    return dt**H * rng.normal(size=(grains, n)) @ mix.T


def follow_rough(shake, slope, x, kicks, second=None):
    """Solve dX = shake(X) dB with two terms per step. slope is the slope of shake.

    second holds the second level of every step. By default it is kicks**2 / 2, the
    ordinary chain rule. Use (kicks**2 - dt) / 2 for Ito's rule with Brownian kicks.
    """
    second = kicks**2 / 2 if second is None else second
    path = [x]
    for kick, level in zip(kicks, second):
        x = x + shake(x) * kick + slope(x) * shake(x) * level
        path.append(x)
    return np.array(path)


if __name__ == "__main__":
    # A dish with one hollow: push = -x, shake = 1. All grains start near 2.
    middle = lambda t: 2 * np.exp(-t)
    variance = lambda t: 0.5 + (0.09 - 0.5) * np.exp(-2 * t)
    push = lambda x, t: -x
    shake = lambda t: 1.0
    slope = lambda x, t: -(x - middle(t)) / variance(t)

    rng = np.random.default_rng(0)
    start = rng.normal(2, 0.3, size=20_000)
    times = np.linspace(0, 1.5, 301)
    dice = simulate(push, shake, start, times, rng)
    flow = solve(flow_of(push, shake, slope), start, times)
    back = solve(flow_of(push, shake, slope), flow[-1], times[::-1])
    print("exact ", round(middle(1.5), 3), round(variance(1.5) ** 0.5, 3))
    print("SDE   ", dice[-1].mean().round(3), dice[-1].std().round(3))
    print("ODE   ", flow[-1].mean().round(3), flow[-1].std().round(3))
    print("back to the start, largest error", abs(back[-1] - start).max().round(6))
'''

    BASE = """
    const NS = "http://www.w3.org/2000/svg";
    const make = (tag, attrs = {}, text) => {
      const node = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    // Range inputs, one per [trait, label, min, max, step, text of the value].
    const knobs = (model, list) => {
      const box = document.createElement("div"); box.className = "knobs";
      const shown = list.map(([key, label, min, max, step, say]) => {
        const row = document.createElement("label"), input = document.createElement("input");
        const out = document.createElement("b");
        Object.assign(input, { type: "range", min, max, step });
        input.addEventListener("input", () => {
          model.set(key, +input.value); model.save_changes();
        });
        row.append(label, input, out); box.append(row);
        return () => { input.value = model.get(key); out.textContent = say(model.get(key)); };
      });
      return [box, () => shown.forEach(f => f())];
    };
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
    const button = (text, act) => {
      const b = document.createElement("button"); b.textContent = text;
      b.addEventListener("click", act); return b;
    };
    const press = (g, act) => {
      g.setAttribute("tabindex", 0); g.setAttribute("role", "button"); g.style.cursor = "pointer";
      g.addEventListener("click", act);
      g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); } });
    };
    """

    CORE = r"""
    const C = { ask: "#257de0", van: "#e8710a", luck: "#8b5cf6", good: "#0f9d76", bad: "#e5383b", grey: "#8a8f98" }, sum = a => a.reduce((x, y) => x + y, 0);
    const h = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };
    const pick = (names, act) => {
      const bar = h("div", "bar"), all = names.map(n => { const b = button(n, () => act(n)); bar.append(b); return [n, b]; });
      return [bar, now => all.forEach(([n, b]) => b.setAttribute("aria-pressed", n === now))];
    };
    const knob = (label, min, max, step, get, set, say = String) => {
      const row = h("label", "", label), i = document.createElement("input"), out = h("b");
      Object.assign(i, { type: "range", min, max, step }); i.addEventListener("input", () => set(+i.value));
      row.append(i, out); return [row, () => { i.value = get(); out.textContent = say(get()); }, i];
    };
    const box = (...rows) => { const b = h("div", "knobs"); b.append(...rows); return b; };
    const line = (pts, stroke, width, more = {}) => make("polyline", { points: path(pts), fill: "none", stroke, "stroke-width": width, "stroke-linejoin": "round", ...more });
    const pct = v => `${Math.round(100 * v)}%`;
    const mean = a => a.reduce((x, y) => x + y, 0) / (a.length || 1);
    const words = (x, y, t, more = {}) => make("text", { x, y, ...more }, t);
    const mid = { "text-anchor": "middle" };
    const many = (n, one, more = one + "s") => `${n} ${n === 1 ? one : more}`;

    const dice = seed => () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const bells = seed => { const r = dice(seed); let spare = null; return () => { if (spare !== null) { const v = spare; spare = null; return v; } const a = Math.sqrt(-2 * Math.log(1 - r())), b = 2 * Math.PI * r(); spare = a * Math.sin(b); return a * Math.cos(b); }; };
    const hill = (x, m, s) => Math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * Math.sqrt(2 * Math.PI));
    // The dish: its slope gives the push
    const DISH = { "one hollow": x => -x, "two hollows": x => 1.2 * (x - x ** 3 / 2.25), "flat": () => 0 }, FORM = { "one hollow": x => x * x / 2, "two hollows": x => -.6 * x * x + 1.2 * x ** 4 / 9, "flat": () => 0 };
    // One path, step by step: x += push * dt + shake * sqrt(dt) * bell
    const walk = (push, shake, x, dt, n, z) => { const P = [x]; for (let i = 0; i < n; i++) { x += push(x, i * dt) * dt; if (shake) x += shake * Math.sqrt(dt) * z(); P.push(x); } return P; };
    // The crowd's density on a grid (Fokker-Planck, flux form, so that nothing gets lost)
    const NX = 226, LOW = -4.5, DX = .04, SPAN = 4, SHOTS = 80, at = i => LOW + i * DX;
    const crowd = (push, shake, m0, s0) => {
      const D = shake * shake / 2, sub = Math.max(4, Math.ceil(SPAN / SHOTS / Math.min(.4 * DX * DX / D, .004))), dt = SPAN / SHOTS / sub; let p = Float64Array.from({ length: NX }, (_, i) => hill(at(i), m0, s0)); const film = [p.slice()], up = new Float64Array(NX), down = new Float64Array(NX), Q = v => Math.abs(v) < 1e-6 ? 1 : v / (Math.exp(v) - 1);
      for (let i = 0; i + 1 < NX; i++) { const v = clamp(push(at(i) + DX / 2) * DX / D, -200, 200); up[i] = D / DX * Q(-v); down[i] = D / DX * Q(v); }
      const J = new Float64Array(NX + 1); for (let s = 0; s < SHOTS; s++) { for (let k = 0; k < sub; k++) { for (let i = 0; i + 1 < NX; i++) J[i + 1] = up[i] * p[i] - down[i] * p[i + 1]; for (let i = 0; i < NX; i++) p[i] = Math.max(0, p[i] - dt / DX * (J[i + 1] - J[i])); } film.push(p.slice()); }
      return film;
    };
    // Slope of the log density, read from the film
    const scoreOf = film => { const S = film.map(p => Float64Array.from(p, (_, i) => { const a = Math.max(0, i - 1), b = Math.min(NX - 1, i + 1); return clamp((Math.log(p[b] + 1e-200) - Math.log(p[a] + 1e-200)) / ((b - a) * DX), -60, 60); })); return (x, t) => { const u = clamp((x - LOW) / DX, 0, NX - 1.001), v = clamp(t / SPAN * SHOTS, 0, SHOTS - .001), i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j; return (1 - b) * ((1 - a) * S[j][i] + a * S[j][i + 1]) + b * ((1 - a) * S[j + 1][i] + a * S[j + 1][i + 1]); }; };
    const right = p => sum([...p].map((v, i) => at(i) > 1e-9 ? v : Math.abs(at(i)) < 1e-9 ? v / 2 : 0)) * DX;
    const starts = (n, m, s, seed) => { const z = bells(seed); return Array.from({ length: n }, () => m + s * z()); };
    // Dial: 1 keeps all dice, 0 none; the crowd stays the same
    const dialled = (push, shake, slope, dial, x0, seed, n = 400) => { const c = (1 - dial * dial) * shake * shake / 2, z = bells(seed), f = c ? (x, t) => push(x) - c * slope(x, t) : push; return x0.map(x => walk(f, dial * shake, x, SPAN / n, n, z)); };
    const spread = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) ** 2))); };
    // A Brownian path that can be read at any time in [0, 1], as deep as you like (Lévy's construction)
    const noiseAt = (k, i) => bells((k * 7919 + i * 104729 + 31) | 0)();
    const brown = (t, depth = 24) => { let w = t * 1.1; for (let k = 0; k < depth; k++) { const u = t * 2 ** k, i = Math.min(Math.floor(u), 2 ** k - 1), f = u - i; w += noiseAt(k + 1, i) * 2 ** (-k / 2 - 1) * (1 - Math.abs(2 * f - 1)); } return w; };
    // Backwards: data = two piles, noise added by dx = -x dt + sqrt(2) dW
    const PILE = [[-1.5, .25, .35], [1.5, .25, .65]], blurred = t => { const a = Math.exp(-t); return PILE.map(([m, s, w]) => [m * a, Math.sqrt(s * s * a * a + 1 - a * a), w]); };
    const thick = (x, t) => sum(blurred(t).map(([m, s, w]) => w * hill(x, m, s))), uphill = (x, t) => { const B = blurred(t), l = B.map(([m, s, w]) => Math.log(w / s) - (x - m) ** 2 / (2 * s * s)), top = Math.max(...l), r = l.map(v => Math.exp(v - top)); return sum(B.map(([m, s], j) => -r[j] * (x - m) / (s * s))) / sum(r); };
    const TBACK = 3, clock = n => Array.from({ length: n + 1 }, (_, i) => TBACK * (1 - i / n) ** 2);
    const rewind = (how, n, x0, seed) => { const T = clock(n), z = bells(seed); return x0.map(x => { const P = [x]; for (let i = 0; i < n; i++) { const d = T[i] - T[i + 1]; if (how === "two") { const v = x + uphill(x, T[i]), y = x + d * v; x += d / 2 * (v + y + uphill(y, T[i + 1])); P.push(x); continue; } const g = how === "drop" ? 0 : uphill(x, T[i]); x += how === "ode" ? d * (x + g) : how === "sde" ? d * (x + 2 * g) + Math.sqrt(2 * d) * z() : d * x; P.push(x); } return P; }); };
    const pileCut = q => { let a = -6, b = 6; for (let i = 0; i < 40; i++) { const m = (a + b) / 2; let c = 0; for (const [u, s, w] of PILE) c += w * phi((m - u) / s); if (c < q) a = m; else b = m; } return (a + b) / 2; };
    const phi = v => { const t = 1 / (1 + .2316419 * Math.abs(v)), d = .3989423 * Math.exp(-v * v / 2) * t * (.3193815 + t * (-.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return v > 0 ? 1 - d : d; };
    const miss = a => { const s = [...a].sort((x, y) => x - y); return mean(s.map((v, i) => Math.abs(v - pileCut((i + .5) / s.length)))); };
    // Better and better guesses (Picard): put the last guess into the right-hand side
    const TAME = [x => 1 - x, x => .5 + .4 * Math.sin(2 * x)];
    const refine = (P, [f, g], W, dt) => { const Q = [P[0]]; for (let i = 0; i + 1 < P.length; i++) Q.push(Q[i] + f(P[i]) * dt + g(P[i]) * W[i]); return Q; };
    // Many dimensions: 2 x 2 matrices as [a, b, c, d]
    const mul = ([a, b, c, d], [e, f, g, h]) => [a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h], flip = ([a, b, c, d]) => [a, c, b, d], plus2 = (A, B) => A.map((v, i) => v + B[i]), inv2 = ([a, b, c, d]) => { const q = a * d - b * c; return [d / q, -b / q, -c / q, a / q]; }, hit = ([a, b, c, d], [x, y]) => [a * x + b * y, c * x + d * y];
    // Linear push A x and shake G: the crowd stays a bell with middle m and spread matrix S
    const bellFilm = (A, G, m, s, T, n) => { const Q = mul(G, flip(G)), d = T / n, film = [[m, Array.isArray(s) ? s : [s, 0, 0, s]]], rate = S => plus2(plus2(mul(A, S), mul(S, flip(A))), Q); for (let i = 0; i < n; i++) { const [u, S] = film[i], half = u.map((v, j) => v + d / 2 * hit(A, u)[j]), a = rate(S), b = rate(S.map((v, j) => v + d / 2 * a[j])), k = hit(A, half); film.push([u.map((v, j) => v + d * k[j]), S.map((v, j) => v + d * b[j])]); } return film; };
    const swim = (A, G, film, how, x0, T, seed) => { const z = bells(seed), n = film.length - 1, d = T / n, Q = mul(G, flip(G)), speed = (x, i) => { const v = hit(A, x); if (how !== "ode") return v; const [m, S] = film[i], c = hit(mul(Q, inv2(S)), [x[0] - m[0], x[1] - m[1]]); return [v[0] + c[0] / 2, v[1] + c[1] / 2]; }; return x0.map(x => { const P = [x]; for (let i = 0; i < n; i++) { const v = speed(x, i); if (how === "sde") { const k = hit(G, [z() * Math.sqrt(d), z() * Math.sqrt(d)]); x = [x[0] + d * v[0] + k[0], x[1] + d * v[1] + k[1]]; } else { const y = [x[0] + d * v[0], x[1] + d * v[1]], w = speed(y, i + 1); x = [x[0] + d / 2 * (v[0] + w[0]), x[1] + d / 2 * (v[1] + w[1])]; } P.push(x); } return P; }); };
    // Jumps: rate per second, sizes from a bell (size, wide). One hollow pulls back
    const JW = .25, hops = (pull, shake, rate, size, x0, seed, n = 400) => { const z = bells(seed), r = dice(seed + 77), d = SPAN / n, J = []; const P = x0.map((x, q) => { const p = [x], mine = []; for (let i = 0; i < n; i++) { x += -pull * x * d + shake * Math.sqrt(d) * z(); if (r() < 1 - Math.exp(-rate * d)) { x += size + JW * z(); mine.push(i + 1); } p.push(x); } if (q < 20) J.push(mine); return p; }); return [P, J]; };
    const JX = 401, JL = -12, JD = .06, jat = i => JL + i * JD;
    const hopFilm = (pull, shake, rate, size, m0, s0) => { const D = shake * shake / 2, sub = Math.ceil(SPAN / SHOTS / Math.min(.4 * JD * JD / D, .4 * JD / (12 * pull + D / JD))), dt = SPAN / SHOTS / sub; let p = Float64Array.from({ length: JX }, (_, i) => hill(jat(i), m0, s0)); const film = [p.slice()], R = Math.ceil((Math.abs(size) + 4 * JW) / JD), K = []; for (let k = -R; k <= R; k++) { const w = hill(k * JD, size, JW) * JD; if (w > 1e-9) K.push([k, w]); } const all = sum(K.map(k => k[1])), J = new Float64Array(JX + 1), B = v => Math.abs(v) < 1e-6 ? 1 : v / (Math.exp(v) - 1);
      for (let s = 0; s < SHOTS; s++) { for (let q = 0; q < sub; q++) { for (let i = 0; i + 1 < JX; i++) { const v = -pull * (jat(i) + JD / 2) * JD / D; J[i + 1] = D / JD * (B(-v) * p[i] - B(v) * p[i + 1]); } for (let i = 0; i < JX; i++) p[i] = Math.max(0, p[i] - dt / JD * (J[i + 1] - J[i])); } const jumpT = SPAN / SHOTS, a = new Float64Array(JX); for (let i = 0; i < JX; i++) { let c = 0; for (const [k, w] of K) if (i - k >= 0 && i - k < JX) c += w / all * p[i - k]; a[i] = c; } p = p.map((v, i) => v + (1 - Math.exp(-rate * jumpT)) * (a[i] - v)); film.push(p.slice()); }
      return film; };
    // In one dimension the ODE keeps every grain's rank, so its path can be read from the crowd
    const ranks = (film, U) => { const P = U.map(() => []); film.forEach(p => { let c = 0, j = 0; const t = sum([...p]); for (let i = 0; i < p.length && j < U.length; i++) { const e = p[i] / t; while (j < U.length && c + e >= U[j]) { P[j].push(jat(i) + JD * ((U[j] - c) / e - .5)); j++; } c += e; } while (j < U.length) P[j++].push(jat(p.length - 1)); }); return P; };
    // Noise with a long memory (fractional Brownian motion): steps on a grid with exactly the right correlations
    const tie = (H, k) => (Math.abs(k + 1) ** (2 * H) - 2 * Math.abs(k) ** (2 * H) + Math.abs(k - 1) ** (2 * H)) / 2;
    const loom = {}, weave = (H, n) => loom[H + "/" + n] ??= (() => { const L = []; for (let i = 0; i < n; i++) { const r = new Float64Array(i + 1); for (let j = 0; j <= i; j++) { let s = tie(H, i - j); for (let k = 0; k < j; k++) s -= r[k] * (j === i ? r : L[j])[k]; r[j] = j === i ? Math.sqrt(s) : s / L[j][j]; } L.push(r); } return L; })();
    const longSteps = (H, n, T, z) => { const L = weave(H, n), e = Array.from({ length: n }, () => z()), c = (T / n) ** H; return L.map((r, i) => { let s = 0; for (let j = 0; j <= i; j++) s += r[j] * e[j]; return c * s; }); };
    // Place on the standard bell with a share p to its left (Abramowitz and Stegun 26.2.23)
    const bellAt = p => { const q = Math.min(p, 1 - p), t = Math.sqrt(-2 * Math.log(q)), v = t - (2.515517 + .802853 * t + .010328 * t * t) / (1 + 1.432788 * t + .189269 * t * t + .001308 * t ** 3); return p < .5 ? -v : v; };
    // Long-memory noise on a very fine grid: circulant trick with a fast Fourier transform
    const fft = (a, b) => { const n = a.length; for (let i = 1, j = 0; i < n; i++) { let k = n >> 1; for (; j & k; k >>= 1) j ^= k; j ^= k; if (i < j) { [a[i], a[j]] = [a[j], a[i]]; [b[i], b[j]] = [b[j], b[i]]; } } for (let m = 2; m <= n; m *= 2) for (let q = 0; q < m / 2; q++) { const c = Math.cos(2 * Math.PI * q / m), s = -Math.sin(2 * Math.PI * q / m); for (let i = q; i < n; i += m) { const j = i + m / 2, x = c * a[j] - s * b[j], y = s * a[j] + c * b[j]; a[j] = a[i] - x; b[j] = b[i] - y; a[i] += x; b[i] += y; } } };
    const fineSteps = (H, n, T, seed) => { const M = 2 * n, a = Float64Array.from({ length: M }, (_, i) => tie(H, Math.min(i, M - i))), b = new Float64Array(M), z = bells(seed); fft(a, b); const u = new Float64Array(M), v = new Float64Array(M); for (let i = 0; i < M; i++) { const s = Math.sqrt(Math.max(0, a[i]) / M); u[i] = s * z(); v[i] = s * z(); } fft(u, v); return Array.from(u.subarray(0, n), x => x * (T / n) ** H); };
    // dX = X dB with 1, 2 or 3 terms per step, on every 2^j-th point of the same noise. The answer is exp(B)
    const grow = (dB, terms, n) => { const m = dB.length / n, P = [1]; for (let i = 0; i < n; i++) { let e = 0; for (let j = 0; j < m; j++) e += dB[i * m + j]; P.push(P[i] * (1 + e + (terms > 1 ? e * e / 2 : 0) + (terms > 2 ? e ** 3 / 6 : 0))); } return P; };
    const board = (el, H, ...top) => { const svg = make("svg", { viewBox: `0 0 740 ${H}` }), say = h("div", "say"); el.append(...top, svg, say); return [svg, say]; };
    const big = { class: "big" }, end = { "text-anchor": "end" }, axis = (x1, x2, y) => make("line", { x1, x2, y1: y, y2: y, class: "axis" });
    const arrow = (x1, x2, y, f) => { const d = Math.sign(x2 - x1) || 1, w = Math.min(8, Math.abs(x2 - x1)); return make("path", { d: `M${x1} ${y}H${x2 - d * w}M${x2} ${y}l${-d * w} -5v10z`, stroke: f, "stroke-width": 3, fill: f }); };
    const views = {};

    // 1a. How big is a kick?
    views.root = ({ el }) => {
      const RULE = { "always ½": () => .5, "2 × step": d => 2 * d, "√step": d => Math.sqrt(d) }; let rule = "always ½", k = 2; const memo = {};
      const [bar, set] = pick(Object.keys(RULE), v => { rule = v; draw(); }); bar.prepend(h("span", "", "size of a kick:")); const [r1, s1] = knob("kicks per second", 2, 9, 1, () => k, v => { k = v; draw(); }, v => String(2 ** v)), [svg, say] = board(el, 250, bar, box(r1));
      const X = t => 40 + 440 * t, Y = v => 116 - v * 26;
      function draw() {
        set(rule); s1(); svg.replaceChildren(); const n = 2 ** k, size = RULE[rule](1 / n), E = memo[k] ??= (() => { const r = dice(11); return Array.from({ length: 30 }, () => Array.from({ length: n }, () => r() < .5 ? -1 : 1)); })(), wide = size * Math.sqrt(n);
        svg.append(axis(40, 480, 232), words(40, 248, "0"), words(480, 248, "1 second", end), words(40, 12, "30 grains", big)); E.forEach((e, i) => { let x = 0; svg.append(line([[X(0), Y(0)], ...e.map((s, j) => { x += s * size; return [X((j + 1) / n), clamp(Y(x), 18, 228)]; })], C.ask, i ? 1 : 2.5, { "stroke-opacity": i ? .35 : 1 })); });
        svg.append(words(510, 12, "distance after 1 second", big)); [4, 32, 512].forEach((q, i) => { const v = RULE[rule](1 / q) * Math.sqrt(q), y = 40 + i * 48; svg.append(words(510, y, `${q} kicks per second`), make("rect", { x: 510, y: y + 6, width: Math.min(170, 26 * v), height: 16, rx: 4, fill: C.luck, "fill-opacity": q === n ? 1 : .6 }), words(518 + Math.min(170, 26 * v), y + 19, v.toFixed(2))); }); svg.append(words(510, 200, `now: ${size.toFixed(3)} × √${n} = ${wide.toFixed(2)}`, big));
        say.textContent = rule === "√step" ? "The distance no longer depends on how finely you cut time. Only this rule has a limit." : rule === "always ½" ? "Finer steps throw the grain further and further. The answer depends on your clock, not on the water." : "Finer steps freeze the grain. In the limit it would not move at all.";
      }
      draw();
    };

    // 1b. Push plus shake
    views.walk = ({ el }) => {
      let dish = "two hollows", shake = .8, x0 = -.4, seed = 5, n = 24, crowdOn = false; const N = 80, dt = .05;
      const [bar, set] = pick(Object.keys(DISH), v => { dish = v; draw(); }), step = button("one step", () => { n = Math.min(N, n + 1); draw(); }), run = button("run", () => { n = n < N ? N : 1; draw(); }), other = button("other luck", () => { seed++; draw(); }), all = button("40 grains", () => { crowdOn = !crowdOn; if (crowdOn) n = N; draw(); }); bar.append(step, run, other, all);
      const [r1, s1] = knob("shake", 0, 1.4, .1, () => shake, v => { shake = v; draw(); }), [r2, s2] = knob("start", -2.5, 2.5, .1, () => x0, v => { x0 = v; draw(); }), [svg, say] = board(el, 272, bar, box(r1, r2)), X = i => 30 + i * 4.9, Y = v => 126 - v * 38;
      function draw() {
        set(dish); s1(); s2(); all.setAttribute("aria-pressed", crowdOn); run.textContent = n < N ? "run" : "back to the start"; svg.replaceChildren(); const z = bells(seed), Z = Array.from({ length: N }, () => z()), f = DISH[dish]; let i = 0; const P = walk(f, shake, x0, dt, N, () => Z[i++]), Q = walk(f, 0, x0, dt, N);
        svg.append(axis(30, 424, 248), words(30, 264, "time 0"), words(424, 264, "4", end), words(30, 12, "place of the grain", big)); if (crowdOn) for (let q = 0; q < 40; q++) svg.append(line(walk(f, shake, x0, dt, N, bells(1000 + 40 * seed + q)).map((v, j) => [X(j), clamp(Y(v), 16, 246)]), C.ask, 1, { "stroke-opacity": .3 }));
        svg.append(line(Q.map((v, j) => [X(j), Y(v)]), C.van, 2, { "stroke-dasharray": "6 4" }), line(P.slice(0, n + 1).map((v, j) => [X(j), clamp(Y(v), 16, 246)]), C.ask, 2.5), make("circle", { cx: X(n), cy: clamp(Y(P[n]), 16, 246), r: 6, fill: C.ask, stroke: "#fff" }));
        const U = v => 590 + v * 44, F = FORM[dish], V = v => 104 - 26 * clamp(F(v), -1, 3); svg.append(words(450, 12, "the dish, from the side", big), line(Array.from({ length: 121 }, (_, j) => { const v = -3 + j / 20; return [U(v), V(v)]; }), C.grey, 2.5), make("circle", { cx: U(clamp(P[n], -3, 3)), cy: V(clamp(P[n], -3, 3)) - 8, r: 7, fill: C.ask }));
        const a = f(P[n - 1]) * dt, b = shake * Math.sqrt(dt) * Z[n - 1], big2 = 320, mid0 = 590; svg.append(words(450, 160, `step ${n}, enlarged`, big), words(450, 180, `push: ${a.toFixed(3)}`), words(450, 218, `shake: ${b.toFixed(3)}`), arrow(mid0, mid0 + clamp(a * big2, -130, 140), 190, C.van), arrow(mid0, mid0 + clamp(b * big2, -130, 140), 228, C.luck), words(450, 262, `new place: ${P[n - 1].toFixed(2)} ${a + b < 0 ? "−" : "+"} ${Math.abs(a + b).toFixed(3)} = ${P[n].toFixed(2)}`));
        say.textContent = shake === 0 ? "Without the shake, the grain follows the dashed line: an ordinary differential equation." : crowdOn ? "All 40 grains start at the same place and feel the same push. Only their luck differs." : n < N ? "The push follows the slope of the dish. The shake is a fresh roll of the dice in every step." : "The dashed line is the same grain in still water. The shake can even carry a grain over the hump.";
      }
      draw();
    };

    // 2. Rough at every size
    views.zoom = ({ el }) => {
      let z = 0, k = 4; const smooth = t => .55 + .5 * Math.sin(4.2 * t), c = .37, [r1, s1] = knob("zoom in", 0, 10, 1, () => z, v => { z = v; draw(); }, v => `${2 ** v}×`), [r2, s2] = knob("cut into steps", 1, 13, 1, () => k, v => { k = v; draw(); }, v => String(2 ** v)), [svg, say] = board(el, 268, box(r1, r2));
      function draw() {
        s1(); s2(); svg.replaceChildren(); const w = 2 ** -z, lo = clamp(c - w / 2, 0, 1 - w), T = Array.from({ length: 257 }, (_, i) => lo + w * i / 256);
        [["a grain in moving water", brown, C.ask, 0], ["a smooth curve", smooth, C.good, 1]].forEach(([t, f, colour, i]) => { const V = T.map(t => f(t)), a = Math.min(...V), b = Math.max(...V), y0 = 20 + i * 126; svg.append(words(20, y0 - 6, t, big), make("rect", { x: 20, y: y0, width: 330, height: 98, rx: 6, class: "slot" }), line(V.map((v, j) => [20 + 330 * j / 256, y0 + 92 - 86 * (v - a) / (b - a || 1)]), colour, 1.8), words(350, y0 - 6, `steepness ${((b - a) / w).toFixed(1)}`, end)); });
        svg.append(words(20, 264, `window: ${w >= .01 ? w.toFixed(3) : w.toExponential(1)} seconds`)); const n = 2 ** k, sums = f => { let q = 0, a = 0, u = f(0); const P = [[0, 0]]; for (let i = 1; i <= n; i++) { const v = f(i / n), d = v - u; q += d * d; a += Math.abs(d); u = v; if (n <= 256 || i % (n / 256) === 0) P.push([i / n, q]); } return [q, a, P]; }, A = sums(brown), B = sums(smooth), X = t => 400 + 320 * t, Y = v => 150 - 58 * v;
        svg.append(words(400, 14, "squared steps, added up so far", big), axis(400, 720, 150), line([[X(0), Y(0)], [X(1), Y(1)]], C.grey, 1.5, { "stroke-dasharray": "5 4" }), line(A[2].map(([t, v]) => [X(t), clamp(Y(v), 18, 150)]), C.ask, 2.5), line(B[2].map(([t, v]) => [X(t), clamp(Y(v), 18, 150)]), C.good, 2.5), words(420, 60, "dashed: elapsed time"), words(400, 166, "0"), words(720, 166, "1 second", end));
        [["", "squares", "length"], ["grain", A[0].toFixed(3), A[1].toFixed(1)], ["smooth", B[0].toFixed(3), B[1].toFixed(2)]].forEach((r, i) => r.forEach((t, j) => svg.append(words(400 + j * 100, 194 + i * 22, t, i && j ? big : {}))));
        say.textContent = (z > 4 ? "The smooth curve has become a straight line. The grain's path looks as wild as before, only steeper. " : "Zoom in and compare both windows. ") + (k > 8 ? "Its squared steps add up to the elapsed time, while its length grows without limit." : "Then cut the second into more steps.");
      }
      draw();
    };

    // 3. Noise that grows with size
    views.ito = ({ el }) => {
      let grow = .2, shake = .9, look = "start of the step"; const T = 5, n = 250, dt = T / n, Z = (() => { const z = bells(21); return Array.from({ length: 1000 }, () => Float64Array.from({ length: n }, () => z() * Math.sqrt(dt))); })();
      const [bar, set] = pick(["start of the step", "both ends"], v => { look = v; draw(); }); bar.prepend(h("span", "", "read the size at:")); const [r1, s1] = knob("shake", 0, 1.2, .1, () => shake, v => { shake = v; draw(); }), [r2, s2] = knob("growth", -.2, .5, .1, () => grow, v => { grow = v; draw(); }), [svg, say] = board(el, 268, bar, box(r1, r2)), X = t => 40 + 88 * t, Y = l => clamp(130 - 36 * l, 8, 246);
      function draw() {
        set(look); s1(); s2(); svg.replaceChildren(); const both = look === "both ends", add = both ? shake * shake / 2 : 0, P = Z.map(z => { let l = 0; const a = [0]; for (let i = 0; i < n; i++) { const e = z[i]; if (both) { const q = 1 + grow * dt + shake * e; l += Math.log(Math.max(1e-6, 1 + (grow * dt + shake * e) * (1 + q) / 2)); } else l += Math.log(Math.max(1e-6, 1 + grow * dt + shake * e)); a.push(l); } return a; });
        [.03, .1, .3, 1, 3, 10, 30].forEach(v => svg.append(make("line", { x1: 40, x2: 480, y1: Y(Math.log(v)), y2: Y(Math.log(v)), stroke: C.grey, "stroke-opacity": .25 }), words(34, Y(Math.log(v)) + 4, v, end))); P.slice(0, 50).forEach(p => svg.append(line(p.filter((_, i) => i % 5 === 0).map((l, i) => [X(i * 5 * dt), Y(l)]), C.ask, 1, { "stroke-opacity": .3 })));
        const top = grow + add, low = top - shake * shake / 2; svg.append(line([[X(0), Y(0)], [X(T), Y(top * T)]], C.good, 3), line([[X(0), Y(0)], [X(T), Y(low * T)]], C.ask, 3.5, { "stroke-dasharray": "7 4" }), words(40, 264, "week 0"), words(480, 264, "week 5", end));
        const last = P.map(p => p.at(-1)), S = [...last].sort((a, b) => a - b), rows = [["average patch", Math.exp(top * T), C.good, mean(last.map(Math.exp))], ["typical patch (half are smaller)", Math.exp(low * T), C.ask, (S[499] + S[500]) / 2]]; svg.append(words(510, 14, "size after 5 weeks", big)); rows.forEach(([t, v, f, seen], i) => svg.append(make("rect", { x: 510, y: 30 + i * 62, width: 10, height: 10, rx: 2, fill: f }), words(526, 40 + i * 62, t), words(526, 62 + i * 62, v.toFixed(2), big), words(580, 62 + i * 62, `1,000 patches: ${(i ? Math.exp(seen) : seen).toFixed(2)}`)));
        const small = last.filter(l => l < 0).length; svg.append(words(510, 176, "patches that shrank", big), make("rect", { x: 510, y: 186, width: 200, height: 14, rx: 4, class: "slot" }), make("rect", { x: 510, y: 186, width: .2 * small, height: 14, rx: 4, fill: C.bad }), words(510, 218, `${(small / 10).toFixed(0)}%`));
        say.textContent = both ? "Now each kick also uses the size at the end of the step, which favours lucky patches. Same symbols, other rule, other answer." : shake === 0 ? "Without noise, average and typical are the same." : low < 0 && top > 0 ? "The average grows while the typical patch shrinks: a few giants pull the average up." : "The gap between both lines is shake² ÷ 2. Turn the shake up.";
      }
      draw();
    };

    // 4. The crowd follows a smooth law
    const films = {}, film = (dish, shake) => films[dish + shake.toFixed(1)] ??= crowd(DISH[dish], shake, -.4, .3), HOLES = ["two hollows", "one hollow"];
    views.crowd = ({ el }) => {
      let dish = "two hollows", shake = .9, t = .5, n = 1000; const memo = {}, paths = () => memo[dish + shake] ??= dialled(DISH[dish], shake, null, 1, starts(4000, -.4, .3, 5), 9, 80 * 4);
      const [bar, set] = pick(HOLES, v => { dish = v; draw(); }), [r1, s1] = knob("time", 0, 4, .05, () => t, v => { t = v; draw(); }, v => v.toFixed(2)), [r2, s2] = knob("shake", .4, 1.4, .1, () => shake, v => { shake = v; draw(); }), [r3, s3] = knob("grains", 1, 4, 1, () => ({ 10: 1, 100: 2, 1000: 3, 4000: 4 })[n], v => { n = [0, 10, 100, 1000, 4000][v]; draw(); }, () => String(n)), [svg, say] = board(el, 292, bar, box(r1, r2, r3)), X = v => 370 + v * 104;
      function draw() {
        set(dish); s1(); s2(); s3(); svg.replaceChildren(); const F = film(dish, shake), p = F[Math.round(t * 20)], W = paths().slice(0, n).map(q => q[Math.round(t * 80)]), B = 36, w = 6.4 / B, H = Array(B).fill(0); W.forEach(v => { const i = Math.floor((v + 3.2) / w); if (i >= 0 && i < B) H[i]++; }); const Y = v => 166 - 96 * v;
        H.forEach((c, i) => { const v = Math.min(1.45, c / n / w); if (c) svg.append(make("rect", { x: X(-3.2 + i * w) + 1, y: Y(v), width: 104 * w - 2, height: 166 - Y(v), rx: 2, fill: C.ask, "fill-opacity": .45 })); }); const I = Array.from(p, (_, i) => i).filter(i => Math.abs(at(i)) <= 3.2), f = DISH[dish], D = shake * shake / 2, G = (g, i) => (g(i + 1) - g(i - 1)) / (2 * DX);
        svg.append(line(I.map(i => [X(at(i)), Y(p[i])]), C.good, 3), axis(36, 704, 166), words(36, 14, "blue: grains counted · green: the predicted density", big)); [-2, 0, 2].forEach(v => svg.append(words(X(v), 182, v, mid)));
        const push = I.map(i => -G(j => f(at(j)) * p[j], i)), shook = I.map(i => D * (p[i + 1] - 2 * p[i] + p[i - 1]) / DX / DX), top = Math.max(.6, ...push.map(Math.abs), ...shook.map(Math.abs)), V = v => 244 - 30 * v / top; svg.append(words(36, 204, "how the density is changing right now", big), axis(36, 704, 244), line(I.map((i, j) => [X(at(i)), V(push[j])]), C.van, 2), line(I.map((i, j) => [X(at(i)), V(shook[j])]), C.luck, 2), line(I.map((i, j) => [X(at(i)), V(push[j] + shook[j])]), C.good, 3), words(36, 290, "orange: the push gathers · purple: the shake spreads · green: both together"));
        const still = Math.max(...push.map((v, j) => Math.abs(v + shook[j]))) < .02; say.textContent = still ? "The green line below is flat: push and shake cancel. Every grain still dances, but the crowd has settled." : n <= 100 ? "A few grains look like chance. Add more." : "Nobody can say where one grain goes, but the crowd follows the green curve.";
      }
      draw();
    };

    // 5a. Turn the dice off, keep the crowd
    views.dial = ({ el }) => {
      let dish = "two hollows", dial = 1, drop = false; const shake = .9, memo = {}, slopes = {};
      const [bar, set] = pick(HOLES, v => { dish = v; draw(); }); const naive = button("just drop the shake", () => { drop = !drop; draw(); }); bar.append(naive); const [r1, s1, i1] = knob("dice", 0, 1.4, .1, () => dial, v => { dial = v; drop = false; draw(); }, v => `${Math.round(v * 100)}%`), [svg, say] = board(el, 282, bar, box(r1)), X = t => 40 + 112 * t, Y = v => 136 - v * 42;
      function draw() {
        set(dish); s1(); naive.setAttribute("aria-pressed", drop); i1.disabled = drop; svg.replaceChildren(); const F = film(dish, shake), S = slopes[dish] ??= scoreOf(F), P = memo[dish + (drop ? "drop" : dial)] ??= drop ? starts(1200, -.4, .3, 5).map(x => walk(DISH[dish], 0, x, .02, 200)) : dialled(DISH[dish], shake, S, dial, starts(1200, -.4, .3, 5), 9, 200), colour = drop ? C.bad : dial === 0 ? C.good : C.ask;
        for (let j = 0; j < 80; j += 2) for (let v = -2.6; v < 2.6; v += .13) { const q = F[j + 1][Math.round((v + .065 - LOW) / DX)]; if (q > .02) svg.append(make("rect", { x: X(j / 20), y: Y(v + .13), width: 11.6, height: 5.9, fill: C.grey, "fill-opacity": Math.min(.6, q * .55) })); }
        P.slice(0, 26).forEach(p => svg.append(line(p.filter((_, i) => i % 2 === 0).map((v, i) => [X(i * .04), clamp(Y(v), 16, 256)]), colour, 1.4, { "stroke-opacity": .75 }))); svg.append(axis(40, 488, 258), words(40, 276, "time 0"), words(488, 276, "4", end), words(40, 12, "grey: where the crowd is · lines: 26 grains", big));
        const last = P.map(p => p.at(-1)), B = 40, w = 5.2 / B, H = Array(B).fill(0), Q = v => 506 + 120 * Math.min(1, v); last.forEach(v => { const i = Math.floor((v + 2.6) / w); if (i >= 0 && i < B) H[i]++; }); H.forEach((c, i) => { if (c) svg.append(make("rect", { x: 506, y: Y(-2.6 + (i + 1) * w), width: Q(c / 1200 / w) - 506, height: 42 * w - 1, fill: colour, "fill-opacity": .55 })); }); const I = Array.from(F[80], (_, i) => i).filter(i => Math.abs(at(i)) < 2.6); svg.append(line(I.map(i => [Q(F[80][i]), Y(at(i))]), C.grey, 2.5), words(506, 12, "the crowd at time 4", big));
        const a = right(F[80]), b = last.filter(v => v > 0).length / 1200; svg.append(words(640, 34, "upper half,"), words(640, 48, "real crowd"), words(640, 68, pct(a), big), words(640, 94, "these grains"), words(640, 114, pct(b), big));
        say.textContent = drop ? "Wrong crowd: without the shake, nothing spreads grains out or carries them over the hump." : dial === 0 ? "No dice at all, yet the same crowd at every moment. The paths are smooth and never cross: this is the ODE." : dial === 1 ? "This is the SDE itself. Turn the dice down: the grains get calmer, and the grey crowd stays." : dial > 1 ? "Extra dice need an extra push uphill, towards the crowd. The crowd is still the same." : "Fewer dice, and a correction that pushes grains away from the crowd. The crowd is still the same.";
      }
      draw();
    };

    // 5b. One path, minus its own noise
    views.strip = ({ el }) => {
      let part = 0, seed = 3; const n = 400, dt = .01, shake = .9, f = DISH["two hollows"], [r1, s1] = knob("noise taken away", 0, 1, .05, () => part, v => { part = v; draw(); }, pct), bar = h("div", "bar"); bar.append(button("another grain", () => { seed++; draw(); })); const [svg, say] = board(el, 232, bar, box(r1)), X = i => 40 + i * 1.65, Y = v => 112 - v * 32;
      function draw() {
        s1(); svg.replaceChildren(); const z = bells(seed), W = [0]; let x = -.4; const P = [x]; for (let i = 0; i < n; i++) { const e = z() * Math.sqrt(dt); W.push(W[i] + e); x += f(x) * dt + shake * e; P.push(x); }
        svg.append(axis(40, 700, 212), words(40, 228, "time 0"), words(700, 228, "4", end), line(W.map((v, i) => [X(i), clamp(Y(shake * v), 8, 210)]), C.luck, 1.2, { "stroke-opacity": .5 }), line(P.map((v, i) => [X(i), clamp(Y(v), 8, 210)]), C.ask, 1.2, { "stroke-opacity": part ? .35 : 1 }), line(P.map((v, i) => [X(i), clamp(Y(v - part * shake * W[i]), 8, 210)]), part === 1 ? C.good : C.ask, 2.5));
        say.textContent = part === 1 ? "What is left is smooth: it solves an ordinary equation, with the known noise curve inside." : "Blue: the grain. Purple: its own noise. Take the noise away and see what is left.";
      }
      draw();
    };

    // 3b. Better guesses settle on a solution
    views.exist = ({ el }) => {
      let kind = "tame", k = 0, seed = 2; const n = 400, [bar, set] = pick(["tame", "explodes", "two answers"], v => { kind = v; k = Math.min(k, 14); draw(); }), other = button("other luck", () => { seed++; draw(); }); const next = button("next guess", () => { k = Math.min(14, k + 1); draw(); }); bar.append(next, other);
      const [r1, s1, i1] = knob("guess", 0, 14, 1, () => k, v => { k = v; draw(); }), [svg, say] = board(el, 262, bar, box(r1)), X = t => 40 + 420 * t;
      function draw() {
        set(kind); s1(); i1.disabled = kind === "two answers"; other.disabled = next.disabled = kind === "two answers"; svg.replaceChildren(); const T = kind === "tame" ? 4 : kind === "explodes" ? 2 : 2, dt = T / n, z = bells(seed), W = Array.from({ length: n }, () => z() * Math.sqrt(dt)), top = kind === "tame" ? 4 : 8, low = kind === "tame" ? -2 : -1, Y = v => 236 - 214 * (clamp(v, low, top) - low) / (top - low); svg.append(axis(40, 460, 240), words(40, 256, "time 0"), words(460, 256, T, end));
        if (kind === "two answers") {
          [0, .3, .6, .9, 1.2].forEach((w, i) => svg.append(line(Array.from({ length: 101 }, (_, j) => { const t = j / 100 * T; return [X(t / T), Y(Math.max(0, t - w) ** 3)]; }).filter(([, y]) => y > 22.5), C.good, 2.5))); svg.append(line([[X(0), Y(0)], [X(1), Y(0)]], C.good, 3), words(40, 12, "dx = 3 (∛x)² dt, start at 0", big), words(490, 40, "Every line is a solution:"), words(490, 60, "stay at 0 for as long as"), words(490, 80, "you like, then leave."), words(490, 116, "The push is 0 at x = 0, but"), words(490, 136, "infinitely steep there."));
          say.textContent = "One equation, one start, many answers, and that without any noise. The push has no steepness limit at 0."; return;
        }
        const wild = kind === "explodes", rule = wild ? [x => x * x, () => .3] : TAME, x0 = wild ? 1 : 2.5, true_ = [x0]; let boom = 1; for (let i = 0; i < n; i++) { const x = true_[i], q = x + rule[0](x) * dt + rule[1](x) * W[i]; if (Math.abs(q) > 1e3) { boom = i / n; break; } true_.push(q); }
        let P = Array(n + 1).fill(x0); const gaps = []; for (let j = 0; j <= 14; j++) { gaps.push(Math.max(...true_.map((v, i) => Math.abs(v - P[i])))); if (j === k) { const show = p => { const out = p.findIndex(v => v > top); return (out < 0 ? p : p.slice(0, out + 1)).map((v, i) => [X(i / n), Y(v)]); }; svg.append(line(show(true_), C.grey, 5, { "stroke-opacity": .4 }), line(show(P), C.ask, 2)); }; P = refine(P, rule, W, dt); if (wild) P = P.map(v => clamp(v, -1e6, 1e6)); }
        svg.append(words(40, 12, wild ? "dX = X² dt + 0.3 dW" : "dX = (1 − X) dt + (0.5 + 0.4 sin 2X) dW", big)); if (wild) { svg.append(line([[X(boom), 22], [X(boom), 240]], C.bad, 2, { "stroke-dasharray": "5 4" })); svg.append(words(490, 40, "the grain reaches infinity"), words(490, 62, `at time ${(boom * T).toFixed(2)}`, { class: "big", style: `fill:${C.bad}` }), words(490, 98, "After the dashed line there"), words(490, 118, "is no solution to find."), words(490, 154, "The push x² gets steeper"), words(490, 174, "without limit.")); }
        else { svg.append(words(490, 12, "largest gap to the solution", big), axis(490, 722, 212)); [1, .01, .0001].forEach(v => svg.append(words(490, 74 - 27 * Math.log10(v) - 4, v))); gaps.forEach((v, j) => { const y = 74 - 27 * Math.log10(Math.max(v, 1e-5)); svg.append(make("circle", { cx: 540 + j * 13, cy: y, r: j === k ? 6 : 3.5, fill: j === k ? C.ask : C.luck })); }); svg.append(words(540, 228, "guess 0"), words(722, 228, "14", end), words(490, 250, `now: ${gaps[k] < .001 ? gaps[k].toExponential(1) : gaps[k].toFixed(3)}`, big)); }
        say.textContent = wild ? "Before the dashed line, the guesses close in on the grey path. The path itself runs off to infinity in finite time." : k === 0 ? "Guess 0 is a flat line. Put it into the right-hand side, with the same noise, and you get guess 1." : gaps[k] < .02 ? "Blue lies on the grey path: putting it in again changes nothing any more. That is a solution." : "The guess is right near the start first, and that part grows. The gap may rise before it falls.";
      }
      draw();
    };

    // 7a. Two arrows make the shake in a plane
    const spot = (svg, p, f, more = {}) => svg.append(make("circle", { cx: p[0], cy: p[1], r: 2, fill: f, "fill-opacity": .55, ...more }));
    const ring = (m, [a, b, , d], X, Y, u, f, more = {}) => { const t = .5 * Math.atan2(2 * b, a - d), q = Math.hypot((a - d) / 2, b), l = (a + d) / 2; return make("ellipse", { cx: X(m[0]), cy: Y(m[1]), rx: 2 * u * Math.sqrt(Math.max(1e-6, l + q)), ry: 2 * u * Math.sqrt(Math.max(1e-6, l - q)), transform: `rotate(${(-t * 180 / Math.PI).toFixed(1)} ${X(m[0])} ${Y(m[1])})`, fill: "none", stroke: f, "stroke-width": 2.5, ...more }); };
    views.plane = ({ el }) => {
      let G = [1.1, .1, .5, .6], turn = 0; const z = bells(12), Z = Array.from({ length: 700 }, () => [z(), z()]), U = 46, X = v => 210 + U * v, Y = v => 138 - U * v, [r1, s1] = knob("turn the dice", 0, 180, 5, () => turn, v => { turn = v; draw(); }, v => `${v}°`), bar = h("div", "bar"); bar.append(button("same in all directions", () => { G = [.8, 0, 0, .8]; turn = 0; draw(); }), button("one source only", () => { G = [1.1, 0, .6, 0]; turn = 0; draw(); })); const [svg, say] = board(el, 280, bar, box(r1));
      function draw() {
        s1(); svg.replaceChildren(); const c = Math.cos(turn * Math.PI / 180), s = Math.sin(turn * Math.PI / 180), H = mul(G, [c, s, -s, c]), Q = mul(H, flip(H)); svg.append(make("rect", { x: 10, y: 6, width: 400, height: 264, rx: 8, class: "slot" })); Z.forEach(q => { const p = hit(H, q), x = X(p[0]), y = Y(p[1]); if (x > 12 && x < 408 && y > 8 && y < 268) spot(svg, [x, y], C.ask); }); svg.append(ring([0, 0], Q, X, Y, U, C.good));
        [0, 1].forEach(j => { const v = [H[j], H[2 + j]], x = X(1.6 * v[0]), y = Y(1.6 * v[1]); svg.append(line([[X(0), Y(0)], [x, y]], C.luck, 3)); const tip = make("circle", { cx: x, cy: y, r: 9, fill: C.luck, stroke: "#fff", "stroke-width": 2, tabindex: 0, role: "button", "aria-label": `shake arrow ${j + 1}` }); tip.style.cursor = "grab"; const put = (a, b) => { const K = [...H]; K[j] = clamp(a, -1.7, 1.7); K[2 + j] = clamp(b, -1.4, 1.4); G = K; turn = 0; draw(); };
          tip.addEventListener("pointerdown", e => { e.preventDefault(); const go = q => { const b = svg.getBoundingClientRect(), k = 740 / b.width; put(((q.clientX - b.left) * k - 210) / U / 1.6, (138 - (q.clientY - b.top) * k) / U / 1.6); }, up = () => { window.removeEventListener("pointermove", go); window.removeEventListener("pointerup", up); }; window.addEventListener("pointermove", go); window.addEventListener("pointerup", up); }); tip.addEventListener("keydown", e => { const d = { ArrowLeft: [-.1, 0], ArrowRight: [.1, 0], ArrowUp: [0, .1], ArrowDown: [0, -.1] }[e.key]; if (d) { e.preventDefault(); put(H[j] + d[0], H[2 + j] + d[1]); } }); svg.append(tip); });
        const grid = (x, y, t, M, f) => { svg.append(words(x, y, t, big)); M.forEach((v, i) => svg.append(words(x + 34 + (i % 2) * 62, y + 26 + (i > 1 ? 24 : 0), v.toFixed(2), { ...end, class: "big", style: `fill:${f}` }))); }; grid(446, 26, "G: the two arrows", H, C.luck); grid(446, 116, "D = G Gᵀ: the crowd", Q, C.good); svg.append(words(446, 206, "Each dice source pushes"), words(446, 224, "along its own arrow."));
        const flat = Math.abs(H[0] * H[3] - H[1] * H[2]) < .03; say.textContent = flat ? "Both arrows lie on one line, so the grains can only spread along it. A crowd without width has no density in the plane." : turn ? "The arrows turn, but the crowd and the matrix D stay the same. Only D matters for the crowd." : "Drag the purple tips. The green ellipse is what D predicts for the blue grains after one second.";
      }
      draw();
    };

    // 7b. A crowd that has settled can still flow
    views.swirl = ({ el }) => {
      let spin = 1.5, how = "SDE with dice", t = 60; const HOW = { "SDE with dice": "sde", "ODE": "ode", "just drop the shake": "drop" }, memo = {}, T = 6, N = 150, G = [.8, 0, 0, .8], z = bells(4), x0 = Array.from({ length: 260 }, () => [1.6 + .25 * z(), .25 * z()]);
      const get = () => memo[how + spin] ??= (() => { const A = [-1, -spin, spin, -1], F = bellFilm(A, G, [1.6, 0], .0625, T, N); return [F, swim(A, G, F, HOW[how], x0, T, 8)]; })(), [bar, set] = pick(Object.keys(HOW), v => { how = v; draw(); }), [r1, s1] = knob("time", 0, N, 1, () => t, v => { t = v; draw(); }, v => (v * T / N).toFixed(1)), [r2, s2] = knob("swirl", 0, 3, .5, () => spin, v => { spin = v; draw(); }), [svg, say] = board(el, 284, bar, box(r1, r2)), U = 62, X = v => 210 + U * v, Y = v => 140 - U * v;
      function draw() {
        set(how); s1(); s2(); svg.replaceChildren(); const [F, P] = get(), f = how === "ODE" ? C.good : how === "SDE with dice" ? C.ask : C.bad, [m, S] = F[t], inside = p => [clamp(X(p[0]), 12, 408), clamp(Y(p[1]), 8, 272)]; svg.append(make("rect", { x: 10, y: 6, width: 400, height: 268, rx: 8, class: "slot" })); P.forEach(p => spot(svg, inside(p[t]), f, { r: 2.6 })); [3, 40, 90, 170].forEach(i => { const trail = P[i].slice(Math.max(0, t - 45), t + 1).map(inside); if (trail.length > 1) svg.append(line(trail, f, 2)); svg.append(make("circle", { cx: trail.at(-1)[0], cy: trail.at(-1)[1], r: 5, fill: f, stroke: "#fff" })); }); svg.append(ring(m, S, X, Y, U, C.grey));
        const E = P.map(p => p[t]), wide = Math.sqrt((spread(E.map(p => p[0])) ** 2 + spread(E.map(p => p[1])) ** 2) / 2); svg.append(words(440, 24, "grey ring: the real crowd", big), words(440, 60, "typical spread, real crowd"), words(440, 80, Math.sqrt((S[0] + S[3]) / 2).toFixed(2), big), words(440, 108, "typical spread, these grains"), words(440, 128, wide.toFixed(2), big), words(440, 168, "push: to the middle, and around"), words(440, 188, "shake: the same in all directions"));
        say.textContent = how === "just drop the shake" ? "Without the shake, all grains spiral into the middle. That is not the crowd." : t < 100 ? "Four grains show their last steps. Move the time towards 6." : how === "ODE" ? (spin ? "The crowd has settled, but the ODE grains keep circling. A settled crowd can hide a steady flow." : "No swirl: the crowd has settled, and the ODE grains stand still.") : "The crowd has settled, while each grain keeps dancing. Now switch to the ODE.";
      }
      draw();
    };

    // 8. Sudden jumps
    views.jump = ({ el }) => {
      let rate = .6, size = 2, how = "SDE with dice", seed = 6; const pull = 1, shake = .4, memo = {}, [bar, set] = pick(["SDE with dice", "ODE"], v => { how = v; draw(); }); bar.append(button("other luck", () => { seed++; draw(); })); const [r1, s1] = knob("jumps per second", 0, 1.5, .1, () => rate, v => { rate = v; draw(); }), [r2, s2] = knob("size", -2, 2, .5, () => size, v => { size = v; draw(); }), [svg, say] = board(el, 286, bar, box(r1, r2)), X = t => 40 + 105 * t, PX = 214 / 8.4, Y = v => 236 - PX * (v - lo), LOW2 = -1.6; let lo = LOW2;
      function draw() {
        set(how); s1(); s2(); svg.replaceChildren(); lo = size < 0 ? -6.6 : LOW2; const F = memo[rate + "/" + size] ??= hopFilm(pull, shake, rate, size, -.3, .2), ode = how === "ODE", [P, J] = hops(pull, shake, rate, size, starts(1200, -.3, .2, 3), seed), R = ode ? ranks(F, Array.from({ length: 24 }, (_, i) => (i + .5) / 24)) : null, f = ode ? C.good : C.ask, cap = v => clamp(Y(v), 20, 244);
        for (let j = 0; j < 80; j += 2) for (let v = lo; v < lo + 8.4; v += .15) { const q = F[j + 1][Math.round((v + .075 - JL) / JD)]; if (q > .02) svg.append(make("rect", { x: X(j / 20), y: Y(v + .15), width: 10.9, height: 4.2, fill: C.grey, "fill-opacity": Math.min(.6, q * .55) })); }
        if (ode) R.forEach(p => svg.append(line(p.map((v, i) => [X(i / 20), cap(v)]), f, 1.5))); else P.slice(0, 14).forEach((p, q) => { let a = 0; [...J[q], p.length].forEach((b, k, all) => { svg.append(line(p.slice(a, b).filter((_, i) => i % 2 === 0 || i === b - a - 1).map((v, i, w) => [X(Math.min(a + (i === w.length - 1 ? b - a - 1 : 2 * i), 400) / 100), cap(v)]), f, q ? 1.1 : 2.6, { "stroke-opacity": q ? .45 : 1 })); if (k < all.length - 1) svg.append(line([[X(b / 100), cap(p[b - 1])], [X(b / 100), cap(p[b])]], C.luck, q ? 1.2 : 2.6, { "stroke-dasharray": "3 3" })); a = b; }); });
        svg.append(axis(40, 460, 248), words(40, 264, "time 0"), words(460, 264, "4", end), words(40, 12, ode ? "grey: the crowd · green: grains of the ODE" : "grey: the crowd · purple dashes: jumps", big), words(480, 12, "the crowd at time 4", big)); const last = P.map(p => p.at(-1)), B = 42, w = 8.4 / B, H = Array(B).fill(0), bar2 = v => 480 + 100 * Math.min(1, v); last.forEach(v => { const i = Math.floor((v - lo) / w); if (i >= 0 && i < B) H[i]++; }); H.forEach((c, i) => { if (c) svg.append(make("rect", { x: 480, y: Y(lo + (i + 1) * w), width: bar2(c / 1200 / w) - 480, height: PX * w - 1, fill: C.ask, "fill-opacity": .5 })); });
        svg.append(line(Array.from(F[80], (_, i) => i).filter(i => jat(i) > lo && jat(i) < lo + 8.4).map(i => [bar2(F[80][i]), Y(jat(i))]), C.grey, 2.5)); const calm = -.3 * Math.exp(-4), extra = rate * size * (1 - Math.exp(-4)); svg.append(words(600, 40, "average place"), words(600, 58, "without jumps"), words(600, 78, calm.toFixed(2), big), words(600, 108, "with jumps"), words(600, 128, (calm + extra).toFixed(2), big), words(600, 156, "1,200 grains"), words(600, 176, mean(last).toFixed(2), big));
        say.textContent = rate === 0 ? "Without jumps, this is the one-hollow dish from before." : size === 0 && !ode ? "Small jumps, as often up as down: the average stays, and the crowd gets a little wider." : ode ? "The ODE has no jumps and no dice. Its grains slide smoothly, and still make the same grey crowd." : "Between jumps, the grain dances and is pulled back. Each jump breaks the path.";
      }
      draw();
    };

    // 9a. Long memory: every step is tied to all steps before it
    views.recall = ({ el }) => {
      let H = .8, how = "SDE with dice", seed = 4; const n = 160, T = 4, s0 = .3, g = .7, memo = {}, [bar, set] = pick(["SDE with dice", "ODE"], v => { how = v; draw(); }), other = button("other luck", () => { seed++; draw(); }); bar.append(other); const [r1, s1] = knob("memory H", .1, .9, .1, () => H, v => { H = Math.round(v * 10) / 10; draw(); }, v => v.toFixed(1)), [svg, say] = board(el, 282, bar, box(r1)), X = i => 40 + 380 * i / n, Y = v => 130 - 20 * v;
      const wide = t => Math.sqrt(s0 * s0 + g * g * t ** (2 * H));
      function draw() {
        set(how); s1(); svg.replaceChildren(); const ode = how === "ODE"; other.disabled = ode; const P = memo[H + "/" + seed] ??= (() => { const z = bells(seed); return Array.from({ length: 400 }, () => { let x = s0 * z(); return [x, ...longSteps(H, n, T, z).map(s => x += g * s)]; }); })(), Q = P.slice(0, 26).map((p, i) => { const u = s0 * bellAt((i + .5) / 26); return p.map((_, j) => u * wide(j * T / n) / s0); }), f = ode ? C.good : C.ask, cap = v => clamp(Y(v), 16, 236);
        for (let j = 0; j < n; j += 4) { const s = wide((j + 2) * T / n); for (let v = -5; v < 5; v += .2) { const q = hill(v + .1, 0, s); if (q > .02) svg.append(make("rect", { x: X(j), y: Y(v + .2), width: 9.8, height: 4.3, fill: C.grey, "fill-opacity": Math.min(.5, q * .5) })); } }
        (ode ? Q : P.slice(0, 16)).forEach((p, q) => svg.append(line(p.map((v, i) => [X(i), cap(v)]), f, ode ? 1.5 : q ? 1 : 2.6, { "stroke-opacity": ode || !q ? 1 : .4 })));
        svg.append(words(40, 13, ode ? "grey: the crowd · green: grains of the ODE" : "grey: the crowd · blue: grains", big), axis(40, 420, 240), words(40, 256, "time 0"), words(420, 256, T, end), words(456, 13, "how a step is tied to later ones", big), axis(456, 716, 82)); for (let k = 1; k <= 8; k++) { const v = tie(H, k), x = 460 + (k - 1) * 32, y = 82 - 60 * v; svg.append(make("rect", { x, y: Math.min(82, y), width: 20, height: Math.max(1, Math.abs(y - 82)), fill: C.luck }), words(x + 10, 136, k, { "text-anchor": "middle" })); }
        svg.append(words(456, 152, "steps later (up: same direction)"), words(456, 182, "four times the time, spread times"), words(456, 202, (4 ** H).toFixed(2), big), words(456, 226, "squared steps add up to"), words(456, 246, `${(T ** (2 * H) * 160 ** (1 - 2 * H)).toFixed(2)} with 160 steps`, big), words(456, 266, `${(T ** (2 * H) * 16000 ** (1 - 2 * H)).toFixed(2)} with 16,000 steps`, big));
        say.textContent = ode ? "One smooth ODE per value of H makes the same crowd. The memory itself is lost." : H > .5 ? "A step up is likely followed by more steps up: long trends, smoother paths." : H < .5 ? "A step up is likely followed by steps down: the path keeps turning back and gets very rough." : "H = 0.5: no ties at all. This is the Brownian motion of section 1.";
      }
      draw();
    };

    // 9b. Short memory: carry the noise along as a second number
    views.pair = ({ el }) => {
      let tau = 1, how = "SDE with dice", t = 120; const HOW = { "SDE with dice": "sde", "ODE": "ode" }, memo = {}, T = 4, N = 400, z = bells(9), x0 = Array.from({ length: 500 }, () => [1.5 + .2 * z(), z()]), [bar, set] = pick(Object.keys(HOW), v => { how = v; draw(); }), [r1, s1] = knob("time", 0, N, 5, () => t, v => { t = v; draw(); }, v => (v * T / N).toFixed(1)), [r2, s2] = knob("memory lasts", .2, 2, .2, () => tau, v => { tau = Math.round(v * 10) / 10; draw(); }, v => v.toFixed(1) + " s"), [svg, say] = board(el, 292, bar, box(r1, r2)), U = 58, X = v => 200 + U * v, Y = v => 136 - 38 * v;
      const get = () => memo[how + tau] ??= (() => { const A = [-1, 1 / Math.sqrt(2 * tau), 0, -1 / tau], G = [0, 0, Math.sqrt(2 / tau), 0], F = bellFilm(A, G, [1.5, 0], [.04, 0, 0, 1], T, N); return [F, swim(A, G, F, HOW[how], x0, T, 8)]; })();
      function draw() {
        set(how); s1(); s2(); svg.replaceChildren(); const [F, P] = get(), f = how === "ODE" ? C.good : C.ask, [m, S] = F[t], at = p => [clamp(X(p[0]), 34, 398), clamp(Y(p[1]), 8, 252)]; svg.append(make("rect", { x: 30, y: 4, width: 372, height: 252, rx: 8, class: "slot" })); P.forEach(p => spot(svg, at(p[t]), f, { r: 2.4 }));
        [5, 60, 200].forEach(i => { const trail = P[i].slice(Math.max(0, t - 120), t + 1).filter((_, j, a) => j % 3 === 0 || j === a.length - 1).map(at); if (trail.length > 1) svg.append(line(trail, f, 2)); svg.append(make("circle", { cx: trail.at(-1)[0], cy: trail.at(-1)[1], r: 5, fill: f, stroke: "#fff" })); });
        const [l11, l21, l22] = [Math.sqrt(S[0]), S[1] / Math.sqrt(S[0]), Math.sqrt(Math.max(0, S[3] - S[1] ** 2 / S[0]))]; svg.append(line(Array.from({ length: 73 }, (_, i) => { const a = i * Math.PI / 36, c = 2 * Math.cos(a), s = 2 * Math.sin(a); return [X(m[0] + l11 * c), Y(m[1] + l21 * c + l22 * s)]; }), C.grey, 2.5)); svg.append(words(216, 274, "place of the grain", { "text-anchor": "middle" }), make("text", { x: 18, y: 130, transform: "rotate(-90 18 130)", "text-anchor": "middle" }, "present noise"));
        const s = spread(P.map(p => p[t][0])), fresh = Math.sqrt(.5 + (.04 - .5) * Math.exp(-2 * t * T / N)); svg.append(words(430, 24, "grey ring: the real crowd", big), words(430, 60, "spread of the place, real crowd"), words(430, 80, Math.sqrt(S[0]).toFixed(2), big), words(430, 108, "spread of the place, these grains"), words(430, 128, s.toFixed(2), big), words(430, 156, "if the noise had no memory"), words(430, 176, fresh.toFixed(2), { class: "big", style: `fill:${C.bad}` }), words(430, 212, "Dice shake only the noise. The noise"), words(430, 230, "then pushes the grain."));
        say.textContent = t < 200 ? "The ring starts to lean: grains on the right are those whose noise still pushes right. Move the time to 4." : how === "ODE" ? "No dice, same leaning crowd: this is the ODE of section 7, with the noise as second direction." : "The crowd leans, so the place alone doesn't tell where a grain goes next. Place and noise together do.";
      }
      draw();
    };

    // 10a. A path that shrinks to nothing, and still lifts the grain
    views.loops = ({ el }) => {
      let N = 3, how = "circles"; const [bar, set] = pick(["circles", "other way round", "back and forth"], v => { how = v; draw(); }), [r1, s1] = knob("rounds", 1, 60, 1, () => N, v => { N = v; draw(); }), [svg, say] = board(el, 262, bar, box(r1));
      function draw() {
        set(how); s1(); svg.replaceChildren(); const m = Math.max(400, N * 100), r = 1 / Math.sqrt(N), sign = how === "circles" ? 1 : -1, flat = how === "back and forth", at = i => { const a = 2 * Math.PI * N * i / m; return flat ? [r * (1 - Math.cos(a)), 0] : [r * (1 - Math.cos(a)), -sign * r * Math.sin(a)]; }; let area = 0, p = at(0), long = 0; const Z = [p], A = [0]; for (let i = 1; i <= m; i++) { const q = at(i); area += (p[0] * q[1] - p[1] * q[0]) / 2; long += Math.hypot(q[0] - p[0], q[1] - p[1]); Z.push(q); A.push(area); p = q; }
        const X = v => 60 + 95 * v, Y = v => 126 - 95 * v, HX = i => 400 + 300 * i / m, HY = v => 126 - 27 * v; svg.append(make("rect", { x: 20, y: 22, width: 270, height: 210, rx: 8, class: "slot" }), words(20, 13, "the noise, seen from above", big), line(Z.map(q => [X(q[0]), Y(q[1])]), C.luck, 2), make("circle", { cx: X(0), cy: Y(0), r: 5, fill: C.luck }), words(20, 250, `size ${(2 * r).toFixed(2)} · total length ${long.toFixed(1)}`));
        svg.append(words(400, 13, "height of the grain", big), axis(400, 700, 126), line([[400, 126], [700, 126]], C.bad, 2, { "stroke-dasharray": "5 4" }), line(A.map((v, i) => [HX(i), HY(v)]), C.ask, 2.5), make("circle", { cx: 700, cy: HY(area), r: 5, fill: C.ask }), words(400, 250, "time 0"), words(700, 250, "1", end), words(690, HY(area) + (area < -.5 ? 20 : -10), (Math.abs(area) < .005 ? 0 : area).toFixed(2), { ...end, class: "big" }));
        say.textContent = flat ? "Back and forth encloses no area, so the grain never rises. The noise has the same size as the circles." : N < 20 ? "Each round lifts the grain by the area it encloses. Add more rounds: they get smaller." : `The rounds have almost shrunk to a point, yet the grain still ${sign > 0 ? "climbs" : "sinks"} by 3.14. A point (red dashes) would not move it at all.`;
      }
      draw();
    };

    // 10b. How many terms does one step need?
    views.terms = ({ el }) => {
      let H = .4, terms = 1, k = 6, seed = 3; const n = 4096, memo = {}, [bar, set] = pick(["1 term", "2 terms", "3 terms"], v => { terms = +v[0]; draw(); }); bar.append(button("other luck", () => { seed++; draw(); })); const [r1, s1] = knob("memory H", .2, .7, .05, () => H, v => { H = Math.round(v * 20) / 20; draw(); }, v => v.toFixed(2)), [r2, s2] = knob("steps", 3, 12, 1, () => k, v => { k = v; draw(); }, v => (2 ** v).toLocaleString("en-US")), [svg, say] = board(el, 280, bar, box(r1, r2));
      const logs = p => p.map(v => Math.log(Math.max(1e-30, Math.abs(v))));
      const get = () => memo[H + "/" + seed] ??= (() => { const many = Array.from({ length: 12 }, (_, i) => fineSteps(H, n, 1, seed * 1009 + i * 97)); return [many[0], [1, 2, 3].map(q => Array.from({ length: 10 }, (_, j) => mean(many.map(d => Math.abs(logs(grow(d, q, 2 ** (j + 3))).at(-1) - sum(d))))))]; })();
      function draw() {
        set(terms + (terms > 1 ? " terms" : " term")); s1(); s2(); svg.replaceChildren(); const [d, E] = get(), B = [0]; d.forEach(v => B.push(B.at(-1) + v)); const P = logs(grow(d, terms, 2 ** k)), X = t => 40 + 340 * t, Y = v => clamp(112 - 32 * v, 18, 236);
        svg.append(words(40, 13, "log of the size X", big), axis(40, 380, 240), words(40, 256, "time 0"), words(380, 256, "1", end), line(B.filter((_, i) => i % 8 === 0).map((v, i) => [X(i * 8 / n), Y(v)]), C.grey, 4, { "stroke-opacity": .5 }), line(P.map((v, i) => [X(i / 2 ** k), Y(v)]), C.ask, 2));
        const EX = j => 474 + 25 * j, EY = v => clamp(98 - 30 * Math.log10(Math.max(v, 1e-9)), 26, 236); svg.append(words(430, 13, "average miss at time 1", big), axis(466, 712, 240)); [10, 1, .1, .01, .001].forEach(v => svg.append(words(456, EY(v) + 4, v, end), line([[466, EY(v)], [712, EY(v)]], C.grey, .6, { "stroke-opacity": .5 }))); E.forEach((e, q) => { svg.append(line(e.map((v, j) => [EX(j), EY(v)]), q + 1 === terms ? C.ask : C.luck, q + 1 === terms ? 3 : 1.5, { "stroke-opacity": q + 1 === terms ? 1 : .55 })); svg.append(words(716, EY(e[9]) + 4, q + 1)); }); svg.append(make("circle", { cx: EX(k - 3), cy: EY(E[terms - 1][k - 3]), r: 6, fill: C.ask }), words(474, 256, "8 steps"), words(712, 256, "4,096", end), words(430, 274, `now: ${E[terms - 1][k - 3].toPrecision(2)}`, big));
        const a = (terms + 1) * H; say.textContent = a > 1.001 ? `(${terms} + 1) × ${H.toFixed(2)} is more than 1: finer steps bring the blue line onto the grey answer.` : terms === 1 && H === .5 ? "On the edge: one term settles, but on another answer, Itô's. The grey line follows the ordinary chain rule." : `(${terms} + 1) × ${H.toFixed(2)} is not more than 1: finer steps are not sure to help, and often make it worse.${terms < 3 ? " Try more terms." : ""}`;
      }
      draw();
    };

    // 6. The same two terms everywhere
    views.uses = ({ el }) => {
      const FIELD = {
        "drifting grain": ["dv", "−2 v dt", "0.6 dW", "speed of a grain", "friction slows it", "hits by water molecules", 1.5, (x) => -2 * x, () => .6, [-1, 1.7], "Physics: Langevin's equation. The same maths measures forces in optical tweezers."],
        "interest rate": ["dr", "0.8 (3 − r) dt", "0.7 dW", "interest rate in %", "pulled back to 3%", "news", 6, x => .8 * (3 - x), () => .7, [0, 6.5], "Finance: Vasicek's model (1977), invented numbers. For education only, not investment advice."],
        "share price": ["dS", "0.05 S dt", "0.25 S dW", "price of an invented share", "average growth", "news, in proportion to the price", 100, x => .05 * x, x => .25 * x, [0, 280], "Finance: the model behind the Black-Scholes formula. Real prices also jump. For education only, not investment advice."],
        "nerve cell": ["dV", "(1.1 − V) dt", "0.35 dW", "voltage of a cell", "charges up", "signals from other cells", 0, x => 1.1 - x, () => .35, [-.6, 1.3], "Neuroscience: at the dashed line the cell fires and starts again. The noise makes the firing irregular."],
        "animals": ["dN", "N (1 − N ÷ 50) dt", "0.3 N dW", "animals on an island", "births, until food runs short", "good and bad years", 5, x => x * (1 - x / 50), x => .3 * x, [0, 110], "Ecology: the noise can keep the herd far below the 50 that the food allows."],
        "photo to noise": ["dx", "−x dt", "1.41 dW", "brightness of one pixel", "fades the photo", "adds grain", 2.5, x => -x, () => Math.SQRT2, [-3, 3.2], "Image generators are trained on this, then run it backwards. That is the finale."],
      }; let now = "drifting grain", seed = 1;
      const [bar, set] = pick(Object.keys(FIELD), v => { now = v; draw(); }), again = h("div", "bar"); again.append(button("other luck", () => { seed++; draw(); })); const [svg, say] = board(el, 262, bar, again);
      function draw() {
        set(now); svg.replaceChildren(); const [d, push, shake, what, why, noise, x0, f, g, [lo, hi], note] = FIELD[now], X = t => 50 + 84 * t, Y = v => 236 - 200 * (v - lo) / (hi - lo), n = 500, dt = .01, spike = now === "nerve cell", paths = Array.from({ length: spike ? 2 : 8 }, (_, q) => { const z = bells(seed * 100 + q); let x = x0; const P = [x]; for (let i = 0; i < n; i++) { x += f(x) * dt + g(x) * Math.sqrt(dt) * z(); if (spike && x > 1) x = 0; P.push(x); } return P; });
        svg.append(words(50, 14, what, big), axis(50, 470, 240), words(50, 256, "time 0"), words(470, 256, "5", end), words(44, Y(lo) + 2, lo, end), words(44, Y(hi) + 6, hi, end)); if (spike) svg.append(line([[50, Y(1)], [470, Y(1)]], C.bad, 1.5, { "stroke-dasharray": "5 4" })); paths.forEach((P, q) => svg.append(line(P.filter((_, i) => spike || i % 2 === 0).map((v, i) => [X(i * dt * (spike ? 1 : 2)), clamp(Y(v), 22, 238)]), C.ask, q ? 1.2 : 2.2, { "stroke-opacity": q ? .4 : 1 })));
        svg.append(words(500, 40, `${d} =`, { class: "eq" }), words(500, 84, push, { class: "eq", fill: C.van, style: `fill:${C.van}` }), words(500, 104, `push: ${why}`), words(500, 148, `+ ${shake}`, { class: "eq", style: `fill:${C.luck}` }), words(500, 168, `shake: ${noise}`)); say.textContent = note;
      }
      draw();
    };

    // 7. Run the crowd backwards
    views.back = ({ el }) => {
      const HOW = { "ODE": "ode", "ODE, two looks per step": "two", "SDE with dice": "sde", "push alone": "drop" }; let how = "ODE", n = 8; const memo = {}, z0 = starts(1000, 0, 1, 3), get = () => memo[how + n] ??= rewind(HOW[how], n, z0, 4);
      const [bar, set] = pick(Object.keys(HOW), v => { how = v; draw(); }), [r1, s1] = knob("steps", 2, 60, 1, () => n, v => { n = v; draw(); }), [svg, say] = board(el, 272, bar, box(r1)), Y = v => 134 - 42 * v, X = t => 90 + 128 * (TBACK - t);
      function draw() {
        set(how); s1(); svg.replaceChildren(); const P = get(), T = clock(n), colour = how === "push alone" ? C.bad : how === "SDE with dice" ? C.ask : C.good; for (let i = 0; i < 32; i++) for (let v = -2.6; v < 2.6; v += .13) { const q = thick(v + .065, TBACK - (i + .5) * TBACK / 32); if (q > .02) svg.append(make("rect", { x: X(TBACK - i * TBACK / 32), y: Y(v + .13), width: 12.4, height: 5.9, fill: C.grey, "fill-opacity": Math.min(.6, q * .6) })); }
        P.slice(0, 30).forEach(p => svg.append(line(p.map((v, i) => [X(T[i]), clamp(Y(v), 14, 254)]), colour, 1.3, { "stroke-opacity": .75 }))); svg.append(words(90, 12, "from pure noise …", big), words(474, 12, "… to two piles", { ...end, class: "big" }), axis(90, 474, 256));
        const last = P.map(p => p.at(-1)), B = 40, w = 5.2 / B, bars = (a, x, dir, f) => { const H = Array(B).fill(0); a.forEach(v => { const i = Math.floor((v + 2.6) / w); if (i >= 0 && i < B) H[i]++; }); H.forEach((c, i) => { const q = 90 * Math.min(1.3, c / a.length / w); if (c) svg.append(make("rect", { x: dir > 0 ? x : x - q * .8, y: Y(-2.6 + (i + 1) * w), width: dir > 0 ? q : q * .8, height: 42 * w - 1, fill: f, "fill-opacity": .55 })); }); }; bars(z0, 84, -1, C.grey); bars(last, 482, 1, colour); svg.append(line(Array.from({ length: 131 }, (_, i) => { const v = -2.6 + i * .04; return [482 + 90 * thick(v, 1e-6), Y(v)]; }), C.grey, 2.5));
        const e = miss(last), looks = n * (how === "ODE, two looks per step" ? 2 : 1); svg.append(words(616, 40, "average miss"), words(616, 60, e.toFixed(2), big), words(616, 92, "looks at the slope"), words(616, 112, how === "push alone" ? "0" : looks, big)); const win = e < .06; if (win) svg.append(words(616, 144, `✓ ${looks} looks`, { class: "big", style: `fill:${C.good}` }));
        say.textContent = how === "push alone" ? "Running only the push backwards throws the grains out of the dish. The slope of the crowd is what brings them home." : win ? "Both piles are back, with the right sizes. Can you do it with fewer looks?" : "Not close enough yet. Get the average miss below 0.06 with as few looks as you can.";
      }
      draw();
    };
    export default { render({ model, el }) { const root = h("div", "bd"); el.append(root); views[model.get("mode")]({ el: root, fixed: model.get("fixed") }); } };
    """

    CSS = """
    .bd { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); }
    .bd svg { width: 100%; max-width: 740px; display: block; touch-action: pan-y; }
    .bd svg text { font-size: 12px; fill: light-dark(#59606b, #a9b0ba); }
    .bd svg text.big { font-size: 15px; font-weight: 700; fill: light-dark(#1f2328, #e6e6e6); }
    .bd .axis { stroke: #8a8f98; }
    .bd .grid { stroke: #8a8f98; stroke-opacity: .2; }
    .bd .handle { cursor: grab; touch-action: none; stroke: light-dark(#fff, #181c1a); stroke-width: 2; }
    .bd .handle:focus { outline: 2px solid #8b5cf6; outline-offset: 2px; }
    .bd .knobs { display: flex; flex-wrap: wrap; gap: 6px 22px; margin: 4px 0 8px; }
    .bd .knobs label { display: flex; align-items: center; gap: 7px; }
    .bd .knobs input { width: 120px; accent-color: #257de0; }
    .bd .knobs b { min-width: 44px; font-variant-numeric: tabular-nums; }
    .bd button { font: inherit; color: inherit; background: none; cursor: pointer;
      border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .bd button[aria-pressed=true] { background: #8b5cf633; border-color: #8b5cf6; }
    .bd button:disabled { opacity: .35; cursor: default; }
    .bd .bar { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 8px; align-items: center; }
    .bd .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; max-width: 740px; }
    .bd .box { fill: light-dark(#fff, #181c1a); }
    .bd .face { fill: light-dark(#f5f6f8, #1d2125); stroke: #8a8f98; stroke-width: 1.3; }
    .bd .slot { fill: #8a8f98; fill-opacity: .14; }
    .bd .eq { font-size: 17px; font-weight: 600; }
    .bd .bar span { opacity: .75; } .bd .bar button { padding: 3px 8px; }
    .bd [role=button]:focus-visible { outline: 2px solid #8b5cf6; }
    """


@app.class_definition(hide_code=True)
class Lab(anywidget.AnyWidget):
    """The live pictures; `mode` says which one."""

    _esm = BASE + CORE
    _css = CSS
    mode = traitlets.Unicode("walk").tag(sync=True)
    fixed = traitlets.Dict().tag(sync=True)


@app.function(hide_code=True)
def lab(mode):
    return mo.ui.anywidget(Lab(mode=mode))


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def judge(source):
    """Run the reader's conversion on a few crowds."""
    try:
        scope = {}
        exec(source, scope)  # noqa: S102
        speed = scope["velocity"]

        def right(x, push, shake, middle, variance):
            want = push(x) + shake**2 * (x - middle) / (2 * variance)
            return abs(speed(x, push, shake, middle, variance) - want) < 1e-6

        tests = {
            "Without a shake, only the push is left": right(1.5, lambda x: -x, 0, 0.3, 0.2),
            "A settled crowd stands still": abs(speed(0.8, lambda x: -x, 1, 0, 0.5)) < 1e-6,
            "A flat dish: the crowd spreads out": right(2.0, lambda x: 0, 0.9, 0.5, 1.7),
            "A crowd that is still on its way": right(1.2, lambda x: -x, 1.3, 1.6, 0.4),
        }
    except Exception as problem:  # noqa: BLE001
        return f"✗ `{type(problem).__name__}: {problem}`"
    rows = "\n".join(f"- {'✓' if ok else '✗'} {name}" for name, ok in tests.items())
    if all(tests.values()):
        return rows + "\n\n**All right.** You turned an SDE into an ODE."
    if not tests["A settled crowd stands still"]:
        return (
            rows
            + "\n\n**Not yet.** Hint: subtract half of shake² times the slope of log p. For a bell that slope is `-(x - middle) / variance`."
        )
    return (
        rows + "\n\n**Nearly.** Check that the shake is squared, and that the middle is subtracted."
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Stochastic differential equations: push, shake, and an ODE for the crowd

    A pollen grain in water never sits still. You write an equation for its dance, see why it needs its own rules, and then swap it for a calm equation without any dice that moves the whole crowd in the same way.
    """)
    return


@app.cell(hide_code=True)
def _():
    _a = mo.mermaid("""
    graph LR
        A["1. Push<br/>plus shake"] -->|"look<br/>closer"| B["2. Rough<br/>forever"]
        B -->|"squares<br/>don't vanish"| C["3. A new<br/>chain rule"]
        C -->|"does the<br/>sum settle?"| D["4. Is there<br/>a solution?"]
    """)
    _b = mo.mermaid("""
    graph LR
        D["4. Is there<br/>a solution?"] -->|"average over<br/>all grains"| E["5. The crowd<br/>is predictable"]
        E -->|"same crowd,<br/>other paths"| F["6. From SDE<br/>to ODE"]
        F -->|"add<br/>directions"| G["7. Many<br/>dimensions"]
    """)
    _c = mo.mermaid("""
    graph LR
        G["7. Many<br/>dimensions"] -->|"break<br/>the path"| H["8. Sudden<br/>jumps"]
        H -->|"tie the<br/>kicks together"| I["9. Noise that<br/>remembers"]
        I -->|"repair the<br/>chain rule"| J["10. Rough<br/>paths"]
    """)
    _d = mo.mermaid("""
    graph LR
        J["10. Rough<br/>paths"] -->|"put it<br/>to work"| K["11. Where it<br/>is used"]
        K -->|"run it<br/>backwards"| L["Finale"]
    """)
    mo.vstack([_a, _b, _c, _d])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: slopes and differential equations": mo.md(r"""
    The **slope** (or derivative) $f'(x)$ says how fast $f$ rises at $x$. For $x^2$ it is $2x$, and for $\log x$ it is $1/x$.

    An **ordinary differential equation** (ODE) such as $dx = -x\,dt$ gives the change $dx$ during a tiny time $dt$. Start at $x = 1$ and take steps of $dt = 0.1$: 1, 0.9, 0.81, … Same start, same path, every time.
    """),
            "Optional refresher: average, variance and the bell curve": mo.md(r"""
    The **variance** is the average squared distance from the average, and its square root is the typical distance. Variances of *independent* random steps add up; typical distances don't.

    Sums of many small random steps follow the **bell curve** (or Gaussian). "A standard bell" below means average 0 and variance 1. $E[\ldots]$ stands for the average over all possible outcomes.
    """),
            "Optional refresher: logarithm and exponential": mo.md(r"""
    $e^{at}$ describes growth at rate $a$, and $\log$ undoes it: $\log e^{at} = at$. Near 1, $\log(1 + u) \approx u - \tfrac12 u^2$. For $u = 0.1$: $\log 1.1 = 0.0953$, and $0.1 - 0.005 = 0.095$.
    """),
            "Optional refresher: vectors and matrices (for section 7)": mo.md(r"""
    A **vector** lists several numbers, such as a place $x = (x_1, x_2)$ in the plane. A **matrix** $G$ turns one vector into another: $(Gz)_i = \sum_j G_{ij}\,z_j$. Its columns show where the arrows $(1, 0)$ and $(0, 1)$ end up.

    $G^T$ swaps rows and columns, and $G G^T$ multiplies both. $\nabla$ collects the slopes in all directions into one vector, which points uphill.
    """),
            "Optional refresher: density": mo.md(r"""
    A **density** $p(x)$ says how crowded a place is: the share of grains between $x$ and $x + dx$ is $p(x)\,dx$. The whole area below it is 1. $p(x, t)$ is the density at time $t$, and $\partial_t$, $\partial_x$ are slopes in time or in place, with the other one held still.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Push plus shake

    Water molecules kick the grain from all sides, millions of times. To put that on a computer you cut time into steps, so how big should one kick be?
    **Try the three rules, and cut time finer and finer.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("root")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a kick must be as big as the square root of the step**"),
            proof(
                [
                    (
                        r"X=k_1+k_2+\dots+k_n",
                        "n independent kicks in t seconds, each +k or −k with equal chance.",
                    ),
                    (
                        r"\text{variance}(X)=n\,k^2",
                        "Variances of independent kicks add up, and each one is k².",
                    ),
                    (r"n\,k^2=t", "We want a spread that depends on the time t only, not on n."),
                    (r"k=\sqrt{t/n}=\sqrt{\Delta t}", "One step lasts Δt = t/n."),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Infinitely many such kicks make **Brownian motion** $W$: over a time $t$ it changes by $\sqrt t$ times a standard bell. Now give the dish a slope, and you have a **stochastic differential equation** (SDE):

    $$dX = \underbrace{f(X, t)\,dt}_{\text{push (drift)}} + \underbrace{g(X, t)\,dW}_{\text{shake (diffusion)}}$$

    **Press "one step" a few times, then "run" and "40 grains".** The dashed line has the same push but no shake.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("walk")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Rough at every size

    Look closer at one path. An ordinary curve gets straight under a magnifying glass.
    **Zoom in, then cut the second into more steps.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("zoom")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The path is unbroken, but it has no slope anywhere: the closer you look, the steeper it gets. Yet one thing about it is not random at all.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the squared steps add up to the elapsed time**"),
            proof(
                [
                    (
                        r"Q=\sum_{i=1}^{n}(\Delta W_i)^2,\qquad \Delta W_i=\sqrt{\Delta t}\,z_i",
                        "Cut the time t into n steps. Each z is a standard bell.",
                    ),
                    (r"E[Q]=n\,\Delta t=t", "The average of z² is 1, and n steps of Δt make t."),
                    (
                        r"\text{variance}(Q)=n\cdot 2\,\Delta t^2=\frac{2t^2}{n}",
                        "The variance of z² is 2. Independent steps add up.",
                    ),
                    (
                        r"n\to\infty:\quad Q\to t",
                        "The variance goes to 0, so no luck is left. In short: (dW)² = dt.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | | ODE | SDE |
    | :-- | :-- | :-- |
    | Same start | same path | a new path every time |
    | Under a magnifying glass | becomes straight | stays rough |
    | Squared steps add up to | 0 | shake² × time |
    | What the next step needs | the present place | the present place and fresh luck, not the past |
    | What you can predict | the path | the crowd (section 5) |

    ## 3. A new chain rule

    Squared steps that don't vanish change the rules of calculus. You see it when the shake grows with size, as for a patch of algae on the pond: $dX = \mu X\,dt + \sigma X\,dW$, with growth $\mu$ and shake $\sigma$.
    **Turn the shake up and down.** The scale shows factors, so steady growth is a straight line.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("ito")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the typical patch grows at rate μ − σ²/2**"),
            proof(
                [
                    (
                        r"r=\Delta X/X=\mu\,\Delta t+\sigma\,\Delta W",
                        "The relative change in one small step, from the equation of the patch.",
                    ),
                    (
                        r"\Delta\log X=\log(1+r)\approx r-\tfrac12\,r^2",
                        "The logarithm bends, so keep its second term.",
                    ),
                    (
                        r"r^2\to\sigma^2\,\Delta t",
                        "Section 2: squared kicks add up to time. All other products are too small to matter.",
                    ),
                    (
                        r"d\log X=\left(\mu-\tfrac12\sigma^2\right)dt+\sigma\,dW",
                        "An ordinary chain rule would miss the term with σ².",
                    ),
                    (
                        r"\text{typical }X=X_0\,e^{(\mu-\sigma^2/2)\,t}",
                        "W is above or below 0 equally often. So half of the patches are smaller than this.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    In general this is **Itô's rule**: for any smooth function $\varphi$ and $dX = f\,dt + g\,dW$,

    $$d\varphi(X) = \left(\varphi'(X)\, f + \tfrac12\,\varphi''(X)\, g^2\right)dt + \varphi'(X)\, g\,dW$$

    **Press "both ends".** When the shake depends on the place, you must also say *where in the step* you read it. Itô reads it at the start; [Stratonovich](https://doi.org/10.1214/aoms/1177699916) uses both ends, which is right when real noise is very fast but smooth.

    ## 4. Is there a solution?

    So far we trusted that a path $X$ exists. To solve an SDE means that $X$ satisfies

    $$X(t) = X_0 + \int_0^t f(X)\,ds + \int_0^t g(X)\,dW$$

    But $X$ stands on both sides. The way out: guess a path, put it into the right-hand side, and take the result as the next guess.
    **Press "next guess" until nothing moves, then try the two troublemakers.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("exist")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The proof needs one limit on steepness. For some number $K$ and all places $x$ and $y$,

    $$|f(x) - f(y)| \le K\,|x - y| \qquad\text{and}\qquad |g(x) - g(y)| \le K\,|x - y|$$

    "Explodes" and "two answers" both break it. First, how big can a sum of random kicks get?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the average square of a sum of kicks (Itô isometry)**"),
            proof(
                [
                    (
                        r"N=\sum_i g_i\,\Delta W_i",
                        "Each g is chosen before its kick falls, so it can't know that kick.",
                    ),
                    (
                        r"E[N^2]=\sum_i\sum_j E[\,g_i\,g_j\,\Delta W_i\,\Delta W_j\,]",
                        "Multiply the sum by itself.",
                    ),
                    (
                        r"i<j:\quad E[\,g_i\,g_j\,\Delta W_i\,\Delta W_j\,]=0",
                        "The later kick is fresh, and its average is 0. The same holds for i > j.",
                    ),
                    (
                        r"i=j:\quad E[\,g_i^2\,\Delta W_i^2\,]=E[g_i^2]\,\Delta t",
                        "The average of a squared kick is Δt.",
                    ),
                    (
                        r"E\Big[\big(\textstyle\int g\,dW\big)^2\Big]=\int E[g^2]\,ds",
                        "Add up and let the steps shrink. This limit is also how the integral is defined.",
                    ),
                ],
                215,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a solution exists**"),
            proof(
                [
                    (
                        r"X_{k+1}=X_0+\int_0^t\! f(X_k)\,ds+\int_0^t\! g(X_k)\,dW",
                        "The next guess at time t, up to a last time T. Guess 0 stays at the start.",
                    ),
                    (
                        r"D_k(t)=E\big[(X_{k+1}(t)-X_k(t))^2\big]",
                        "How much one more round changes the guess, as an average square.",
                    ),
                    (
                        r"D_k\le 2E\Big[\big(\textstyle\int\!\Delta f\,ds\big)^2\Big]+2E\Big[\big(\int\!\Delta g\,dW\big)^2\Big]",
                        "(a + b)² ≤ 2a² + 2b². Δf and Δg are the changes of push and shake.",
                    ),
                    (
                        r"D_k(t)\le 2K^2(T+1)\int_0^t D_{k-1}(s)\,ds",
                        "The steepness limit, the isometry for the shake, and (∫a ds)² ≤ t ∫a² ds for the push.",
                    ),
                    (
                        r"D_k(t)\le C\,\frac{(L\,t)^k}{k!}",
                        "Use this k times, with L = 2K²(T + 1). C bounds the first change, from guess 0 to guess 1.",
                    ),
                    (
                        r"\sum_k\sqrt{D_k}<\infty\ \Rightarrow\ X_k\to X",
                        "k! beats every power, so all later changes together become tiny: the guesses settle.",
                    ),
                    (
                        r"X=X_0+\int f(X)\,ds+\int g(X)\,dW",
                        "Let k grow in the first line. By the same bounds, both integrals settle too. So X is a solution.",
                    ),
                ],
                225,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: there is only one**"),
            proof(
                [
                    (
                        r"D(t)=E\big[(X(t)-Y(t))^2\big]",
                        "Let X and Y both solve the equation, with the same start and noise, and let M bound D.",
                    ),
                    (
                        r"D(t)\le L\int_0^t D(s)\,ds",
                        "The same estimate as before, now for X and Y.",
                    ),
                    (
                        r"D(t)\le M\,\frac{(L\,t)^k}{k!}\quad\text{for every }k",
                        "Put the bound into itself, k times.",
                    ),
                    (
                        r"D(t)=0",
                        "Let k grow: the right side goes to 0. So X = Y at every time, with no luck left.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    This goes back to [Itô](https://doi.org/10.1090/memo/0004) (1951). The bound $(Lt)^k/k!$ also explains the picture: it may rise at first, but the factorial always wins.

    The limit is *enough*, not *necessary*. The two-hollow dish breaks it far outside, where its push grows like $x^3$; but there it points inwards, so nothing can explode.

    | Limit | What it prevents |
    | :-- | :-- |
    | push and shake have limited steepness nearby | two answers from one start |
    | the push doesn't drive grains outwards too fast | reaching infinity in finite time |

    ## 5. The crowd is predictable

    One grain is a matter of luck. Drop thousands of them at the same place, though, and their density follows an exact law.
    **Move the time, then the number of grains.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("crowd")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the law of the crowd (Fokker-Planck equation)**"),
            proof(
                [
                    (
                        r"\frac{d}{dt}E[\varphi(X)]=E\!\left[\varphi' f+\tfrac12\varphi'' g^2\right]",
                        "Average Itô's rule. Fresh kicks have average 0, so the dW term drops out.",
                    ),
                    (
                        r"\int\!\varphi\,\partial_t p\,dx=\int\!\left(\varphi' f\,p+\tfrac12\varphi'' g^2 p\right)dx",
                        "An average is a sum weighted with the density p.",
                    ),
                    (
                        r"=\int\!\varphi\left(-\partial_x(f p)+\tfrac12\partial_x^2(g^2 p)\right)dx",
                        "Integrate by parts, once and twice. Far away p is 0, so nothing is left at the edges.",
                    ),
                    (
                        r"\partial_t p=-\partial_x(f\,p)+\tfrac12\,\partial_x^2(g^2 p)",
                        "This holds for every smooth φ, so both sides are the same function.",
                    ),
                ],
                215,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    No dice are left in this equation. That raises a question: if the crowd moves without luck, could each grain do so too?

    ## 6. From SDE to ODE

    **Turn the dice down to 0%.** Then compare with the tempting shortcut, "just drop the shake".
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("dial")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a crowd without dice**"),
            proof(
                [
                    (
                        r"\partial_t p=-\partial_x\!\left(f\,p-\tfrac12 g^2\,\partial_x p\right)",
                        "The law of the crowd, when the shake g does not depend on the place.",
                    ),
                    (
                        r"\partial_x p=p\;\partial_x\log p",
                        "The slope of a logarithm is slope divided by height.",
                    ),
                    (
                        r"\partial_t p=-\partial_x\Big(\big[\,f-\tfrac12 g^2\,\partial_x\log p\,\big]\,p\Big)",
                        "Put it in and pull out p.",
                    ),
                    (
                        r"\partial_t p=-\partial_x(v\,p)",
                        "This is the law for grains that simply move with speed v: what flows in minus what flows out.",
                    ),
                    (
                        r"\frac{dx}{dt}=f-\tfrac12\,g^2\,\partial_x\log p",
                        "So this ODE carries the same crowd. It is the probability flow ODE.",
                    ),
                ],
                215,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The new term $\partial_x \log p$ is called the **score**: it points to where the crowd is denser. Shaking spreads a crowd out, and the ODE copies that by moving each grain *away* from the crowd.

    ### The recipe

    | Step | In general | One hollow: $dX = -X\,dt + dW$ |
    | :-- | :-- | :-- |
    | 1. Read off push and shake | $f$ and $g$ | $f = -x$, $\;g = 1$ |
    | 2. Find the density | solve, simulate, or learn it | a bell with middle $m(t)$ and variance $s^2(t)$ |
    | 3. Take the slope of its log | $\partial_x \log p$ | $-(x - m)/s^2$ |
    | 4. Put it together | $f - \tfrac12 g^2\,\partial_x \log p$ | $-x + (x - m)/(2 s^2)$ |

    **A nice check:** after a long time $m = 0$ and $s^2 = \tfrac12$, so the ODE says $-x + x = 0$. The grains of the SDE dance forever, while those of the ODE stand still, and both crowds look the same.

    If the shake depends on the place, subtract $\tfrac12\,\partial_x(g^2)$ as well. In between, a dial $\lambda$ keeps a part of the dice: push $f - \tfrac{1-\lambda^2}{2} g^2\,\partial_x \log p$ and shake $\lambda g$.

    ### What the swap keeps, and what it loses

    | Kept | Lost |
    | :-- | :-- |
    | the density at every single moment | how one grain moves from moment to moment |
    | so every average at one moment | how often a grain crosses the hump, or when it first does |
    | | the luck: in the ODE, the start decides the end |

    You also gain something: ODE paths never cross and can be run backwards exactly.

    ### Other things people call "the ODE of an SDE"

    Another way keeps the single path instead of the crowd. If the shake is constant, the roughness of $X$ is exactly that of $gW$, so take it away.
    **Pull the slider to 100%.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("strip")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    With $Y = X - gW$, the noise cancels: $dY = f(Y + gW)\,dt$. That is an ODE for each roll of the dice; [Sussmann](https://doi.org/10.1214/aop/1176995608) (1978) extended the idea to shakes that depend on the place.

    | You want | Use | Careful |
    | :-- | :-- | :-- |
    | the same crowd | probability flow ODE | needs the score |
    | the same single path | $Y = X - gW$ | still needs the noise as input |
    | the average only | $\dot m = f(m)$ | exact only if the push is a straight line in $x$ |
    | very weak noise | drop the shake | fails near a hump, or after a long time |

    ## 7. Many dimensions

    A real grain moves in a plane, and an image has a million numbers. The place $X$ becomes a vector, and the shake becomes a matrix $G$, with one column for each independent source of dice:

    $$dX = f(X, t)\,dt + G\,dW$$

    **Drag the two purple arrows, then turn the dice.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("plane")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Different matrices $G$ can make the same crowd. All that counts is $D = G G^T$: its diagonal says how fast the grains spread in each direction, the rest how the directions move together.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the law of the crowd and its ODE, in any number of dimensions**"),
            proof(
                [
                    (
                        r"dW_i\,dW_i=dt,\qquad dW_i\,dW_j=0",
                        "Section 2 for each source. Products of two different sources have average 0 and die out.",
                    ),
                    (
                        r"dX_i\,dX_j=\sum_k G_{ik}G_{jk}\,dt=D_{ij}\,dt",
                        "Multiply out dX = f dt + G dW. Terms with dt·dW or dt² are too small to matter.",
                    ),
                    (
                        r"\frac{d}{dt}E[\varphi]=E\Big[\sum_i f_i\,\partial_i\varphi+\tfrac12\sum_{i,j}D_{ij}\,\partial_i\partial_j\varphi\Big]",
                        "Itô's rule with one slope per direction, averaged.",
                    ),
                    (
                        r"\partial_t p=-\sum_i\partial_i(f_i\,p)+\tfrac12\sum_{i,j}\partial_i\partial_j(D_{ij}\,p)",
                        "Integrate by parts in every direction, as in section 5.",
                    ),
                    (
                        r"\partial_t p=-\sum_i\partial_i\Big(\big[f_i-\tfrac12\sum_j D_{ij}\,\partial_j\log p\big]\,p\Big)",
                        "For D independent of the place. The slope of p is p times the slope of log p.",
                    ),
                    (
                        r"\frac{dx}{dt}=f-\tfrac12\,D\,\nabla\log p",
                        "The bracket is a speed. This is the probability flow ODE.",
                    ),
                ],
                235,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | | One dimension | Many dimensions |
    | :-- | :-- | :-- |
    | Shake | number $g$ | matrix $G$ |
    | Spreading | $g^2$ | $D = G G^T$ |
    | Score | $\partial_x \log p$ | $\nabla \log p$, an arrow |
    | ODE | $f - \tfrac12 g^2\,\partial_x \log p$ | $f - \tfrac12 D\,\nabla \log p$ |
    | If the shake depends on the place | also $-\tfrac12\,\partial_x (g^2)$ | also $-\tfrac12 \sum_j \partial_j D_{ij}$ |
    | Straight push $f = Ax$, bell-shaped start | variance: $\dot S = 2aS + g^2$ | matrix: $\dot S = AS + SA^T + D$ |

    ### New in the plane: a settled crowd can flow

    Let the water swirl. The push now also carries grains around the middle.
    **Move the time to 6, then switch to the ODE.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("swirl")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    In one dimension, a settled crowd between walls or hills means that the ODE stands still. In a plane, grains can go round in circles without changing the density. So there are also many ODEs for the same crowd: add any flow that moves grains along without piling them up. The probability flow ODE is the natural choice, not the only one.

    **Why bother in high dimensions?** A grid with 100 cells per direction needs $100^2 = 10{,}000$ cells in a plane, but $100^{10} = 10^{20}$ in ten dimensions. Grains still work there, and so does an ODE whose score is learned by a neural network.

    ## 8. Sudden jumps

    Some shocks are not many tiny kicks but one big one: a crash, a lightning strike, a burst of rain. Add a counter $N$ that ticks at random moments, on average $\lambda$ times per second, and let each tick move the grain by a random amount $J$:

    $$dX = f\,dt + g\,dW + J\,dN$$

    **Change how often and how far the grain jumps. Then switch to the ODE.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("jump")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | | Shake $g\,dW$ | Jumps $J\,dN$ |
    | :-- | :-- | :-- |
    | Path | rough, but unbroken | broken |
    | In a tiny step $dt$ | always a tiny kick | almost always nothing, with chance $\lambda\,dt$ a big one |
    | Squared steps add up to | $g^2 t$, no luck | the sum of all $J^2$, which is luck |
    | Chain rule | $\tfrac12 \varphi'' g^2\,dt$ | $\varphi(X + J) - \varphi(X)$ at each tick |
    | Average place | unchanged | moves by $\lambda \cdot$ average $J$ per second |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: an ODE for a crowd with jumps, in one dimension**"),
            proof(
                [
                    (
                        r"\frac{d}{dt}E[\varphi]=E\big[\varphi' f+\tfrac12\varphi'' g^2+\lambda\,(\varphi_J-\varphi)\big]",
                        "φ_J is φ(X + J). A jump comes with chance λ dt. J and g don't depend on X.",
                    ),
                    (
                        r"\partial_t p=-\partial_x(f p)+\tfrac12 g^2\,\partial_x^2 p+\lambda\,(q-p)",
                        "q is the density if every grain jumped once. Grains leave p and arrive as q.",
                    ),
                    (
                        r"\lambda\,(q-p)=-\partial_x\big[\lambda\,(P-Q)\big]",
                        "P(x) and Q(x) are the shares to the left of x. Their slopes are p and q.",
                    ),
                    (
                        r"\partial_t p=-\partial_x\big[f p-\tfrac12 g^2\,\partial_x p+\lambda\,(P-Q)\big]",
                        "Everything is now minus the slope of one flow. A flow is speed times density.",
                    ),
                    (
                        r"\frac{dx}{dt}=f-\tfrac12 g^2\,\partial_x\log p+\lambda\,\frac{P-Q}{p}",
                        "Divide the flow by p to get the speed. That needs p > 0, which the shake ensures.",
                    ),
                ],
                235,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The new term counts traffic: $\lambda(P - Q)$ is the share of grains that jump past $x$ per second, minus those that jump back. Dividing by the density turns it into a speed.

    In one dimension, ODE grains never overtake each other, so each keeps its rank in the crowd; the picture uses that. In many dimensions you must also choose *how* the grains travel, because a jump says only where they land.

    **A limit to know.** A process can also make endlessly many tiny jumps, or jumps so wild that no variance exists. Such *Lévy processes* need more care than this section takes.

    ## 9. Noise that remembers

    So far every kick was fresh. Real noise often has a memory: a gust of wind lasts a while, and wet years tend to come in groups. How long the memory lasts makes all the difference.

    ### Short memory: carry the noise along

    Let a noise $Y$ push the grain, and let $Y$ itself forget its past in about $\tau$ seconds:

    $$dX = -X\,dt + Y\,dt, \qquad dY = -\tfrac{1}{\tau}\,Y\,dt + \tfrac{1}{\tau}\,dW$$

    $X$ alone is not an SDE of our kind any more. The pair $(X, Y)$ is one, in two dimensions.
    **Move the time to 4, change how long the memory lasts, then switch to the ODE.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("pair")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: how much a short memory narrows the settled crowd**"),
            proof(
                [
                    (
                        r"0=\frac{d}{dt}E[Y^2]=-\frac{2}{\tau}\,E[Y^2]+\frac{1}{\tau^2}",
                        "Itô's rule for Y². In a settled crowd, no average changes.",
                    ),
                    (r"E[Y^2]=\frac{1}{2\tau}", "Solve for E[Y²]."),
                    (
                        r"0=\frac{d}{dt}E[XY]=-\frac{1+\tau}{\tau}\,E[XY]+E[Y^2]",
                        "The product rule. X has no dice of its own, so no extra term appears.",
                    ),
                    (
                        r"E[XY]=\frac{1}{2(1+\tau)}",
                        "Solve for E[XY]. It is positive: this is the lean in the picture.",
                    ),
                    (r"0=\frac{d}{dt}E[X^2]=-2E[X^2]+2E[XY]", "The same for X²."),
                    (
                        r"E[X^2]=\frac{1}{2(1+\tau)}",
                        "With τ → 0 this is ½, the crowd with fresh noise. Any memory makes it narrower.",
                    ),
                ],
                215,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **The trick to remember:** if the present doesn't tell enough, add to it what is missing. Then everything from section 7 works again, including the ODE.

    ### Long memory: every kick is tied to all earlier ones

    *Fractional Brownian motion* $B^H$ keeps the bell curve, but its spread grows like $t^H$ instead of $\sqrt t$.
    **Slide $H$ from 0.9 down to 0.1, and watch the bars.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("recall")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the spread decides how steps are tied**"),
            proof(
                [
                    (
                        r"E\big[(B^H(t)-B^H(s))^2\big]=|t-s|^{2H}",
                        "The definition: a step's spread depends only on its length. The average is 0.",
                    ),
                    (
                        r"E[(a+b)^2]=E[a^2]+2E[ab]+E[b^2]",
                        "Let a and b be two neighbouring steps, each of length Δ. Together they are one step of length 2Δ.",
                    ),
                    (
                        r"(2\Delta)^{2H}=2\,\Delta^{2H}+2E[ab]",
                        "Put the definition in, three times.",
                    ),
                    (
                        r"E[ab]=\big(2^{2H-1}-1\big)\,\Delta^{2H}",
                        "Solve. H > ½: positive, the steps agree. H < ½: negative. H = ½: zero, no memory.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Now the tools of the earlier sections break, because they all used fresh kicks:

    | | $H < \tfrac12$ | $H = \tfrac12$ | $H > \tfrac12$ |
    | :-- | :-- | :-- | :-- |
    | Path | rougher | Brownian | smoother, but still no slope |
    | Next step | tends to turn back | fresh | tends to go on |
    | Squared steps add up to $t^{2H} n^{1-2H}$ | grows without limit | $t$ | 0 |
    | Chain rule | Itô's rule fails (section 10) | Itô's rule | the ordinary one |
    | Law of the crowd from the present density | no, in general | Fokker-Planck | no, in general |

    **Is there still an ODE for the crowd?** For bell-shaped crowds, yes, and it is easy.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: an ODE for any crowd that stays a bell**"),
            proof(
                [
                    (
                        r"X(t)=m(t)+s(t)\cdot\text{bell}",
                        "A bell with middle m and spread s. A straight-line push with bell-shaped noise gives this, memory or not.",
                    ),
                    (
                        r"x(t)=m(t)+\frac{s(t)}{s(0)}\,\big(x(0)-m(0)\big)",
                        "Move and stretch the first bell. It stays a bell, now with the right middle and spread.",
                    ),
                    (
                        r"\frac{dx}{dt}=\dot m+\frac{\dot s}{s}\,(x-m)",
                        "Take the slope in time. This is the ODE.",
                    ),
                    (
                        r"m=0,\qquad s^2=s(0)^2+g^2\,t^{2H}",
                        "The example in the picture: no push, and shake g.",
                    ),
                    (
                        r"\frac{\dot s}{s}=\frac{H\,g^2\,t^{2H-1}}{s^2}",
                        "Take the slope of s² in time: 2sṡ = 2H g² t^(2H−1). Then divide by 2s².",
                    ),
                    (
                        r"\frac{dx}{dt}=-H\,g^2\,t^{2H-1}\,\partial_x\log p",
                        "Because the slope of log p is −x/s². For H = ½ this is the ODE of section 6.",
                    ),
                ],
                215,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The ODE keeps the crowd at every single moment, but not the memory: ties between two moments are lost, as in section 6.

    **Can the trick for short memory help here?** Not exactly: a long memory would need endlessly many extra numbers. But a handful of them, with memories from short to long, comes close, and [some image generators](https://arxiv.org/abs/2310.17638) use just that.

    ## 10. Rough paths

    For $H < \tfrac12$ Itô's rule fails, and so does our way to solve equations step by step. What is missing? Start with a noise that has no dice at all.

    A grain is pushed around in the plane by a noise $(x, y)$, and its height changes by $dh = \tfrac12(x\,dy - y\,dx)$.
    **Add more rounds, then compare with "back and forth".**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("loops")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: tiny circles leave a trace**"),
            proof(
                [
                    (
                        r"dh=\tfrac12\,(x\,dy-y\,dx)",
                        "The area of the thin triangle between the start, the present point and the next point.",
                    ),
                    (
                        r"h=\pi r^2\quad\text{after one round}",
                        "Add up all triangles: one circle of radius r, seen from a point on it.",
                    ),
                    (
                        r"r=\frac{1}{\sqrt N}\ \Rightarrow\ h=N\cdot\frac{\pi}{N}=\pi",
                        "N rounds in one second. Their size shrinks like a Brownian kick, with the square root of the step.",
                    ),
                    (
                        r"N\to\infty:\quad (x,y)\to(0,0),\qquad h=\pi",
                        "The path shrinks to a point that never moves. The height does not follow.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    So **the path alone does not decide the answer**. Two noises can look the same and still move a grain differently, because they enclose different areas on the way.

    The idea of [Lyons](https://doi.org/10.4171/RMI/240) (1998): make the area part of the noise. A **rough path** is a pair,

    $$\Big(\ \underbrace{B(t) - B(s)}_{\text{step}},\quad \underbrace{\mathbb{B}(s,t) = \int_s^t \big(B(r) - B(s)\big)\,dB(r)}_{\text{second level, with the area inside}}\ \Big)$$

    ### Two terms per step

    Let a patch of algae grow with a rough noise: $dX = X\,dB$. Under the ordinary chain rule the answer is $X = e^{B}$. One step can use more or fewer terms of

    $$X_{\text{next}} = X\,\big(1 + \Delta B + \tfrac12 \Delta B^2 + \tfrac16 \Delta B^3\big)$$

    **Refine the steps with one term, then with two. Then lower $H$ until two fail as well.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("terms")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: how many terms a step needs (counting sizes)**"),
            proof(
                [
                    (
                        r"X(r)\approx X(s)+g(X(s))\,\big(B(r)-B(s)\big)",
                        "Follow the grain within one step from s to t, to first order.",
                    ),
                    (
                        r"g(X(r))\approx g+g'g\,\big(B(r)-B(s)\big)",
                        "So the shake itself changes during the step. g and g′ are taken at X(s).",
                    ),
                    (
                        r"\int_s^t g(X)\,dB\approx g\,\Delta B+g'g\,\mathbb B(s,t)",
                        "Integrate. The second level appears by itself.",
                    ),
                    (
                        r"\Delta B\sim\Delta^{H},\quad \mathbb B\sim\Delta^{2H},\quad\text{rest}\sim\Delta^{3H}",
                        "Sizes for a step of length Δ. Each factor of B adds one H.",
                    ),
                    (
                        r"\frac1\Delta\cdot\Delta^{3H}\to0\quad\text{if } H>\tfrac13",
                        "There are 1/Δ steps. With only one term the rest is Δ^(2H), and H must be above ½.",
                    ),
                ],
                215,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | Memory | Terms per step | What you must know about the noise |
    | :-- | :-- | :-- |
    | $H > \tfrac12$ | 1 | the path |
    | $\tfrac13 < H \le \tfrac12$ | 2 | the path and its second level |
    | $\tfrac14 < H \le \tfrac13$ | 3 | one more level |

    The count is the safe limit. In the picture, two terms still work a little below $H = \tfrac13$, because errors of size $\Delta B^3$ go up as often as down and mostly cancel.

    Counting sizes is not yet a proof that the sums settle. This is, and it needs no dice and no averages:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the sums settle (sewing lemma, for halved steps)**"),
            proof(
                [
                    (
                        r"S_k=\sum_{\text{steps}}\Xi(s,t)",
                        "Ξ(s, t) is the guess for one step, and S_k uses 2ᵏ equal steps between 0 and T.",
                    ),
                    (
                        r"\big|\Xi(s,t)-\Xi(s,u)-\Xi(u,t)\big|\le C\,|t-s|^{a}",
                        "Assume: cutting a step at its middle u changes the guess only a little, with a > 1.",
                    ),
                    (
                        r"|S_{k+1}-S_k|\le 2^k\cdot C\Big(\frac{T}{2^k}\Big)^{a}",
                        "Going from S_k to the next one cuts each of the 2ᵏ steps once.",
                    ),
                    (
                        r"=C\,T^a\,\big(2^{-(a-1)}\big)^k",
                        "Collect the powers of 2. Since a > 1, the bracket is below 1.",
                    ),
                    (
                        r"\sum_k|S_{k+1}-S_k|<\infty\ \Rightarrow\ S_k\to S",
                        "A geometric series: all later changes together are finite and shrink. The sums settle.",
                    ),
                    (
                        r"\Xi=f(B)\,\Delta B+f'(B)\,\mathbb B\ \Rightarrow\ a=3H",
                        "For ∫f(B)dB: the terms of size Δ^(2H) cancel, as 𝔹(s,t) = 𝔹(s,u) + 𝔹(u,t) + B(s,u)·B(u,t).",
                    ),
                ],
                215,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### You choose the second level

    In one dimension there is no area, but there is still a choice. For Brownian motion, both of these fit together correctly when steps are joined:

    | Second level $\mathbb{B}$ | Calculus | $dX = X\,dB$ gives |
    | :-- | :-- | :-- |
    | $\tfrac12 \Delta B^2$ | ordinary chain rule (Stratonovich) | $e^{B}$ |
    | $\tfrac12(\Delta B^2 - \Delta t)$ | Itô | $e^{B - t/2}$ |

    The old quarrel of section 3, "start of the step or both ends?", is a choice of the second level. The path can't make it for you.

    ### Another bridge from SDE to ODE

    Lyons proved that the solution depends *continuously* on the pair $(B, \mathbb{B})$. So take one roll of the dice, replace the noise by smooth curves whose steps **and** second levels come closer and closer to it, and solve an ordinary ODE for each. Their solutions close in on the rough one, path by path. The circles show what goes wrong if you forget the second level.

    | | Probability flow ODE (section 6) | Rough path |
    | :-- | :-- | :-- |
    | Follows | the crowd | each single path |
    | Noise | averaged away | kept, as a known curve with its second level |
    | Needs | the slope of $\log p$ | $\mathbb{B}$, smooth enough $f$ and $g$ |
    | Works for $H \ne \tfrac12$ | for bell-shaped crowds | yes; in several dimensions a natural $\mathbb{B}$ exists for [$H > \tfrac14$](https://doi.org/10.1007/s004400100158) |

    The same levels also describe long data in a few numbers, which [some neural networks](https://arxiv.org/abs/2009.08295) use for time series. To go deeper, read [Gubinelli](https://arxiv.org/abs/math/0306433) (2004) or the [textbook by Friz and Hairer](https://doi.org/10.1007/978-3-030-41556-3).

    ## 11. Where it is used

    Many fields write down the same two terms.
    **Pick a field.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("uses")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | Field | Classic work | Question |
    | :-- | :-- | :-- |
    | Physics | [Einstein](https://doi.org/10.1002/andp.19053220806) (1905), [Uhlenbeck and Ornstein](https://doi.org/10.1103/PhysRev.36.823) (1930) | how fast does a grain spread? |
    | Finance | [Black and Scholes](https://doi.org/10.1086/260062) (1973), [Vasicek](https://doi.org/10.1016/0304-405X(77)90016-2) (1977), with jumps [Merton](https://doi.org/10.1016/0304-405X(76)90022-2) (1976) | what is an option or a bond worth? |
    | Neuroscience | [Stein](https://doi.org/10.1016/S0006-3495(65)86709-1) (1965) | why do nerve cells fire irregularly? |
    | Rivers, markets | [Hurst](https://doi.org/10.1061/TACEAT.0006518) (1951), [Mandelbrot and Van Ness](https://doi.org/10.1137/1010093) (1968), [Gatheral and others](https://arxiv.org/abs/1410.3394) (2018) | does the noise remember? |
    | Engineering | [Kalman and Bucy](https://doi.org/10.1115/1.3658902) (1961) | where is the aircraft, given noisy signals? |
    | Image generators | [Song and others](https://arxiv.org/abs/2011.13456) (2021) | how do you turn noise into a picture? |

    <small>See also the lessons on the [Kalman filter](../finance/kalman_filter_and_lqr.html) and [diffusion models](../generative-models/diffusion_ddpm_ddim.html). Finance examples are for education only, not investment advice.</small>

    ## Putting it together

    An image generator learns from photos that slowly drown in noise, an SDE as in section 1. Here a "photo" is one number, and all photos form two piles. Can you get the piles back from pure noise?
    **Try each method, and find the fewest looks that win.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("back")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Backwards in time, the push alone fails, and the score saves it. The [version with dice](https://doi.org/10.1016/0304-4149(82)90051-5) (Anderson, 1982) uses the full $g^2$ times the score; the ODE uses half and rolls no dice.

    Plain ODE steps are not better here. But smooth paths allow smarter steps: looking twice per step wins with fewer looks in total, a trick that [image generators](https://arxiv.org/abs/2206.00364) use too.

    A real generator can't calculate the score, so a neural network learns it. The same idea can [solve the law of the crowd](https://arxiv.org/abs/2206.04642) in many dimensions, where a grid is hopeless.

    ## The code

    Everything needs only NumPy. The last tab checks both versions against the exact answer.
    """)
    return


@app.cell(hide_code=True)
def _():
    def _cut(start, stop):
        return mo.md("```python\n" + SDE[SDE.index(start) : SDE.index(stop)].strip() + "\n```")

    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Simulate the SDE": _cut("def simulate(", "def flow_of("),
                    "SDE to ODE": _cut("def flow_of(", "def solve"),
                    "Solve the ODE": _cut("def solve", "def improve"),
                    "Better guesses": _cut("def improve", "def simulate_many"),
                    "Many dimensions": _cut("def simulate_many", "def simulate_jumps"),
                    "Jumps": _cut("def simulate_jumps", "def memory_kicks"),
                    "Memory": _cut("def memory_kicks", "def follow_rough"),
                    "Rough paths": _cut("def follow_rough", "if __name__"),
                    "Try it": mo.md(
                        "```python\n" + SDE[SDE.index("if __name__") :].strip() + "\n```"
                    ),
                }
            ),
            mo.download(
                SDE.encode(), filename="sde.py", label="Download sde.py", mimetype="text/x-python"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Your turn: turn an SDE into an ODE

    The crowd is a bell with a known `middle` and `variance`, the push is `push(x)`, and the shake is a number. This function just drops the shake. **Repair it until all tests pass.** The recipe in section 6 has all you need.
    """)
    return


@app.cell(hide_code=True)
def _():
    attempt = mo.ui.code_editor(
        value=dedent("""
        def velocity(x, push, shake, middle, variance):
            return push(x)
        """).strip(),
        language="python",
        min_height=90,
    )
    return (attempt,)


@app.cell(hide_code=True)
def _(attempt):
    mo.vstack([attempt, mo.md(judge(attempt.value))])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Check yourself

    Drag each answer to its case.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What explains it?",
            left=[
                "Kicks shrink with √step, not with the step",
                "The typical patch grows more slowly than the average",
                "The ODE moves grains away from the crowd",
                "Dropping the shake gives a wrong crowd",
                "ODE grains can stand still while SDE grains dance",
                "Better and better guesses settle down",
                "Two different shake matrices, one crowd",
                "A jump adds a term with the shares P and Q",
                "A grain with short-memory noise needs a second number",
                "Tiny circles still lift the grain",
            ],
            right=[
                "squared kicks add up to time, and the logarithm bends",
                "nothing carries grains over the hump",
                "variances of independent kicks add up",
                "push and spreading cancel in a settled crowd",
                "it copies how shaking spreads things out",
                "only G times its transpose counts",
                "the bound has a factorial below it",
                "it counts the grains that hop past a place",
                "the place alone does not tell what comes next",
                "the enclosed area does not shrink",
            ],
            correct_matches={0: 2, 1: 0, 2: 4, 3: 1, 4: 3, 5: 6, 6: 5, 7: 7, 8: 8, 9: 9},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>All grains, patches, prices and rates are simulated. The proofs about crowds assume smooth push and shake and a density that fades far away. The existence proof needs a start with finite variance and compares paths at each single time; that the whole path is also unbroken takes one more step (Doob's inequality). Not covered: Lévy processes with endlessly many jumps, and the full proof that rough equations have one solution. To go further, try [Higham's introduction](https://doi.org/10.1137/S0036144500378302) with ten short programs, and [Maoutsa and others](https://arxiv.org/abs/2006.00702) (2020) on simulating the crowd without dice.</small>
    """)
    return


if __name__ == "__main__":
    app.run()
