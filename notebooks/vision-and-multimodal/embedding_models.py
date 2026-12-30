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
# title = "Embedding models for pictures and text"
# summary = "Train a small model that puts pictures and captions on one map, turn sound and video into tokens, cut vectors to any length with Matryoshka learning, walk through an HNSW search graph, also with filters and from disk, and find out what a single vector can't hold."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Embedding models for pictures and text")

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

    # One meaning per colour, everywhere: grey = ordinary training, gold = PCA, purple = Matryoshka, brown = one vector
    # per thing, blue = what is active or can be moved, green = right, red = wrong. Shapes have their own four colours.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { plain: "#8a8f98", pca: "#c79200", nest: "#a44bb3", now: "#2f7fe0", many: "#9a6a3a", good: "#15a88a", bad: "#e0442e", paper: "#fff" };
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
    .pg g.handle { stroke: none; }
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

    # A clean drawing for each caption.
    SKETCH = r"""
    // A clean drawing of a caption's picture, on a white tile.
    const sketch = (c, x, y, w) => { const g = make("g"), [s, t, z, f] = [c >> 4, (c >> 2) & 3, (c >> 1) & 1, c & 1], ink = ["#e8833a", "#3b82d6", "#e36bb0", "#28282c"][t], r = w * (z ? .22 : .36);
      g.append(make("rect", { x: x - w / 2, y: y - w / 2, width: w, height: w, rx: w * .14, fill: "#fff", stroke: "#8a8f98", "stroke-width": 1 }));
      const a = f ? { fill: "none", stroke: ink, "stroke-width": w * .07 } : { fill: ink }, k = r * .36;
      g.append(s === 0 ? make("circle", { cx: x, cy: y, r, ...a }) : s === 1 ? make("rect", { x: x - r * .9, y: y - r * .9, width: r * 1.8, height: r * 1.8, ...a }) : make("polygon", { points: path(s === 2 ? [[x, y - r], [x + r, y + r * .8], [x - r, y + r * .8]] : [[-k, -r], [k, -r], [k, -k], [r, -k], [r, k], [k, k], [k, r], [-k, r], [-k, k], [-r, k], [-r, -k], [-k, -k]].map(([u, v]) => [x + u, y + v])), ...a })); return g; };
    """

    # The picture library and the small networks trained on it.
    LAB = r"""
    // The picture library: 4 shapes x 4 colours x 2 sizes x 2 fillings = 64 captions. Pictures are 12 x 12 pixels.
    const SHAPES = ["circle", "square", "triangle", "cross"], TINTS = ["orange", "blue", "pink", "black"], INK = { orange: [232, 131, 58], blue: [59, 130, 214], pink: [227, 107, 176], black: [40, 40, 44] };
    const SIZES = ["large", "small"], FILLS = ["solid", "hollow"], PX = 12, IN = PX * PX * 3, FULL = 16;
    const parts = c => [c >> 4, (c >> 2) & 3, (c >> 1) & 1, c & 1];
    const caption = c => { const [s, t, z, f] = parts(c); return `${SIZES[z]} ${FILLS[f]} ${TINTS[t]} ${SHAPES[s]}`; };
    const inside = (s, x, y, r) => s === 0 ? x * x + y * y < r * r : s === 1 ? Math.max(Math.abs(x), Math.abs(y)) < r * .88 : s === 2 ? y < r * .8 && y > -r + Math.abs(x) * 1.75 : Math.max(Math.abs(x), Math.abs(y)) < r && Math.min(Math.abs(x), Math.abs(y)) < r * .36;
    const paint = (c, r) => { const [s, t, z, f] = parts(c), R = z ? 3.1 : 5, ink = INK[TINTS[t]], cx = 6 + (r.u() - .5) * (z ? 3 : 1), cy = 6 + (r.u() - .5) * (z ? 3 : 1), out = new Float32Array(IN);
      for (let y = 0; y < PX; y++) for (let x = 0; x < PX; x++) { let a = 0; for (let i = 0; i < 4; i++) { const u = x + .25 + (i & 1) * .5 - cx, v = y + .25 + (i >> 1) * .5 - cy; if (inside(s, u, v, R) && !(f && inside(s, u, v, R * (s === 3 ? .72 : .58)))) a += .25; }
        for (let k = 0; k < 3; k++) out[(y * PX + x) * 3 + k] = a * (1 - ink[k] / 255) + .1 * r.n(); }
      return out; };
    const words = c => { const [s, t, z, f] = parts(c), v = new Float32Array(12); v[s] = v[4 + t] = v[8 + z] = v[10 + f] = 1; return v; };
    // A small network with one hidden layer, trained with Adam.
    const HID = 40;
    const net = (n, r) => { const P = [new Float32Array(n * HID), new Float32Array(HID), new Float32Array(HID * FULL)]; P[0].forEach((_, i) => { P[0][i] = r.n() / Math.sqrt(n) * 1.4; }); P[2].forEach((_, i) => { P[2][i] = r.n() / Math.sqrt(HID); });
      return { n, P, G: P.map(p => new Float32Array(p.length)), M: P.map(p => new Float32Array(p.length)), V: P.map(p => new Float32Array(p.length)), t: 0 }; };
    const run = (N, X) => X.map(x => { const [A, b, B] = N.P, h = new Float32Array(HID), z = new Float32Array(FULL);
      for (let j = 0; j < HID; j++) h[j] = b[j]; for (let i = 0; i < N.n; i++) { const v = x[i]; if (v) for (let j = 0; j < HID; j++) h[j] += v * A[i * HID + j]; }
      for (let j = 0; j < HID; j++) if (h[j] > 0) for (let k = 0; k < FULL; k++) z[k] += h[j] * B[j * FULL + k]; else h[j] = 0; return { x, h, z }; });
    const back = (N, S, D, lr) => { N.G.forEach(g => g.fill(0)); const [A, b, B] = N.G, W = N.P[2], e = new Float32Array(HID);
      S.forEach(({ x, h }, s) => { const d = D[s]; for (let j = 0; j < HID; j++) { e[j] = 0; if (h[j] > 0) for (let k = 0; k < FULL; k++) { B[j * FULL + k] += h[j] * d[k]; e[j] += d[k] * W[j * FULL + k]; } b[j] += e[j]; } for (let i = 0; i < N.n; i++) { const v = x[i]; if (v) for (let j = 0; j < HID; j++) A[i * HID + j] += v * e[j]; } });
      N.t++; const c = lr * Math.sqrt(1 - .999 ** N.t) / (1 - .9 ** N.t); N.P.forEach((p, q) => { const g = N.G[q], m = N.M[q], v = N.V[q]; for (let i = 0; i < p.length; i++) { m[i] = .9 * m[i] + .1 * g[i]; v[i] = .999 * v[i] + .001 * g[i] * g[i]; p[i] -= c * m[i] / (Math.sqrt(v[i]) + 1e-8); } }); };
    const len = (z, m) => { let s = 0; for (let k = 0; k < m; k++) s += z[k] * z[k]; return Math.sqrt(s) || 1e-9; };
    // The contrastive loss on the first m numbers; adds its slopes to DP and DT.
    const contrast = (P, T, m, tau, rule, DP, DT) => { const n = P.length, a = P.map(p => len(p.z, m)), b = T.map(t => len(t.z, m)), S = P.map((p, i) => T.map((t, j) => { let s = 0; for (let k = 0; k < m; k++) s += p.z[k] * t.z[k]; return s / a[i] / b[j]; })), E = S.map(r => r.map(() => 0)); let loss = 0;
      if (rule === "sigmoid") S.forEach((r, i) => r.forEach((s, j) => { const y = i === j ? 1 : -1, q = 1 / (1 + Math.exp(y * (s - .5) / tau)); loss -= Math.log(1 - q + 1e-12) / n; E[i][j] = -y * q / tau / n; }));
      else [0, 1].forEach(way => { for (let i = 0; i < n; i++) { const w = []; let top = -1e9; for (let j = 0; j < n; j++) { w[j] = (way ? S[j][i] : S[i][j]) / tau; top = Math.max(top, w[j]); } let sum = 0; for (let j = 0; j < n; j++) { w[j] = Math.exp(w[j] - top); sum += w[j]; } loss -= Math.log(w[i] / sum + 1e-12) / n / 2; for (let j = 0; j < n; j++) { const g = (w[j] / sum - (i === j ? 1 : 0)) / tau / n / 2; if (way) E[j][i] += g; else E[i][j] += g; } } });
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const e = E[i][j]; if (Math.abs(e) < 1e-9) continue; const s = S[i][j], p = P[i].z, t = T[j].z, u = DP[i], v = DT[j]; for (let k = 0; k < m; k++) { const x = p[k] / a[i], y = t[k] / b[j]; u[k] += e * (y - s * x) / a[i]; v[k] += e * (x - s * y) / b[j]; } }
      return loss; };
    const trainer = ({ sizes = [FULL], tau = .1, rule = "softmax", batch = 32, seed = 1, lr = .004 } = {}) => { const r = rng(seed), eye = net(IN, r), read = net(12, r); let loss = 0;
      return { eye, read, step: (fade = 1) => { const deck = [...Array(64).keys()]; for (let i = 0; i < batch; i++) { const j = i + Math.floor(r.u() * (64 - i)); [deck[i], deck[j]] = [deck[j], deck[i]]; } const C = deck.slice(0, batch), P = run(eye, C.map(c => paint(c, r))), T = run(read, C.map(words)), DP = P.map(() => new Float32Array(FULL)), DT = T.map(() => new Float32Array(FULL));
        loss = 0; sizes.forEach(m => { loss += contrast(P, T, m, tau, rule, DP, DT) / sizes.length; }); back(eye, P, DP, lr * fade); back(read, T, DT, lr * fade); return loss; } }; };
    const tests = (n, seed) => { const r = rng(seed); return Array.from({ length: n }, (_, i) => ({ c: i % 64, x: paint(i % 64, r) })); };
    const near = (q, D, m) => { let best = -9, at = 0; D.forEach((d, j) => { let s = 0; for (let k = 0; k < m; k++) s += q[k] * d[k]; s /= len(d, m); if (s > best) { best = s; at = j; } }); return at; };
    const score = (P, T, C, m) => P.filter((p, i) => near(p, T, m) === C[i]).length / P.length;
    // Main directions of a set of vectors (PCA without centring), by Jacobi turns.
    const mainAxes = X => { const n = FULL, S = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => X.reduce((s, x) => { const l = len(x, n); return s + x[i] * x[j] / l / l; }, 0))), V = S.map((_, i) => S.map((_, j) => +(i === j)));
      for (let w = 0; w < 14; w++) for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) { if (Math.abs(S[p][q]) < 1e-12) continue; const h = (S[q][q] - S[p][p]) / (2 * S[p][q]), t = (h < 0 ? -1 : 1) / (Math.abs(h) + Math.sqrt(h * h + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const a = S[k][p], b = S[k][q]; S[k][p] = c * a - s * b; S[k][q] = s * a + c * b; } for (let k = 0; k < n; k++) { const a = S[p][k], b = S[q][k]; S[p][k] = c * a - s * b; S[q][k] = s * a + c * b; } for (let k = 0; k < n; k++) { const a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; } }
      const order = S.map((_, i) => i).sort((a, b) => S[b][b] - S[a][a]); return x => Float32Array.from(order, o => { let s = 0; for (let k = 0; k < n; k++) s += x[k] * V[k][o]; return s; }); };
    // Shorten a vector: keep m numbers, stored with 32, 8 or 1 bit each.
    const shrink = (z, m, bits) => { const v = z.slice(0, m), l = len(v, m); let t = 1e-9; for (const x of v) t = Math.max(t, Math.abs(x)); return Float32Array.from(v, x => bits === 1 ? (x > 0 ? 1 : -1) : bits === 8 ? Math.round(x / t * 127) / 127 : x / l); };
    const LIB = tests(640, 99), OWN = LIB.map(p => p.c), ALL = [...Array(64).keys()], NEST = [2, 4, 8, 16];
    const vectors = t => ({ P: run(t.eye, LIB.map(p => p.x)).map(o => o.z), T: run(t.read, ALL.map(words)).map(o => o.z) });
    // Train in short slices, so that the page stays responsive. Equal settings are trained once and shared between pictures.
    const lab = (options, steps, tell) => { const all = globalThis.__shapeLab ??= {}, key = JSON.stringify([options, steps]); let e = all[key];
      if (!e) { e = all[key] = { t: trainer(options), at: 0, steps, ears: new Set() }; const slice = () => { const start = performance.now(); while (e.at < steps && performance.now() - start < 14) { e.t.step(1 - e.at / steps * .9); e.at++; } if (e.at >= steps) e.out = vectors(e.t); [...e.ears].forEach(f => f(e)); if (e.at < steps) setTimeout(slice, 4); }; setTimeout(slice, 30); }
      e.ears.add(tell); tell(e); return () => e.ears.delete(tell); };
    const files = []; const photo = i => { if (!files[i]) { const c = document.createElement("canvas"); c.width = c.height = PX; const g = c.getContext("2d"), d = g.createImageData(PX, PX), x = LIB[i].x; for (let p = 0; p < PX * PX; p++) { for (let k = 0; k < 3; k++) d.data[p * 4 + k] = 255 * (1 - x[p * 3 + k]); d.data[p * 4 + 3] = 255; } g.putImageData(d, 0, 0); files[i] = [c, c.toDataURL()]; } return files[i]; };
    // Four buttons that spell a caption; each click changes one word.
    const phrase = (model, key) => { const box = div("bar"), lead = document.createElement("span"); lead.textContent = "Search for:"; box.append(lead); const L = [[2, 1, SIZES, 1], [1, 0, FILLS, 1], [4, 2, TINTS, 3], [16, 4, SHAPES, 3]];
      const B = L.map(([unit, shift, , mask]) => { const b = button("", () => { const c = model.get(key), v = (c >> shift) & mask; model.set(key, c - v * unit + ((v + 1) & mask) * unit); model.save_changes(); }); box.append(b); return b; });
      return [box, () => L.forEach(([, shift, names, mask], i) => { B[i].textContent = names[(model.get(key) >> shift) & mask] + " ↻"; })]; };
    """

    # A search graph.
    HNSW = r"""
    // HNSW, built point by point as in the paper. dist(a, b) compares two vectors.
    const hnsw = (X, dist, { M = 6, efc = 40, up = M, spread = true, seed = 1 } = {}) => { const r = rng(seed), top = X.map(() => Math.floor(-Math.log(1 - r.u()) / Math.log(up))), L = []; let door = -1;
      // Best-first walk on one layer: keep the ef best points seen, stop when no better one is left to open.
      const walk = (q, from, ef, l, log) => { const seen = new Set(from.map(e => e[1])), todo = [...from], best = [...from].sort((a, b) => a[0] - b[0]);
        while (todo.length) { let k = 0; for (let i = 1; i < todo.length; i++) if (todo[i][0] < todo[k][0]) k = i; const c = todo.splice(k, 1)[0]; if (best.length >= ef && c[0] > best[best.length - 1][0]) break; if (log) log.open.push([l, c[1]]);
          for (const j of L[l].get(c[1])) { if (seen.has(j)) continue; seen.add(j); const d = dist(q, X[j]); if (log) log.seen.push([l, j, c[1]]); if (best.length < ef || d < best[best.length - 1][0]) { const e = [d, j]; todo.push(e); let p = best.length; while (p && best[p - 1][0] > d) p--; best.splice(p, 0, e); if (best.length > ef) best.pop(); } } }
        return best; };
      // Choose links: the nearest ones, or skip those that a chosen link already covers.
      const choose = (list, m) => { if (!spread) return list.slice(0, m).map(e => e[1]); const out = []; for (const [d, j] of list) { if (out.length >= m) break; if (out.every(k => dist(X[j], X[k]) > d)) out.push(j); } return out; };
      X.forEach((x, i) => { const t = top[i]; if (door < 0) { for (let l = 0; l <= t; l++) L[l] = new Map([[i, []]]); door = i; return; } let from = [[dist(x, X[door]), door]]; for (let l = L.length - 1; l > t; l--) from = walk(x, from, 1, l).slice(0, 1);
        const high = L.length; for (let l = Math.min(t, high - 1); l >= 0; l--) { const W = walk(x, from, efc, l), mine = choose(W, M), cap = l ? M : 2 * M; L[l].set(i, mine); for (const j of mine) { const a = L[l].get(j); a.push(i); if (a.length > cap) L[l].set(j, choose(a.map(k => [dist(X[j], X[k]), k]).sort((u, v) => u[0] - v[0]), cap)); } from = W; }
        for (let l = high; l <= t; l++) { L[l] = new Map([[i, []]]); door = i; } });
      const find = (q, ef, k = 1, flat = false) => { const log = { open: [], seen: [] }, h = flat ? 0 : L.length - 1; let from = [[dist(q, X[door]), door]]; log.seen.push([h, door, door]); for (let l = h; l > 0; l--) from = walk(q, from, 1, l, log).slice(0, 1); const best = walk(q, from, Math.max(ef, k), 0, log); return { best: best.slice(0, k).map(e => e[1]), log }; };
      return { L, top, door, find }; };
    // The map of the search pictures: 400 points in loose groups, plus some strays, and 200 random searches.
    const WIDE = 540, TALL = 330, crowd = () => { const r = rng(3), mid = Array.from({ length: 11 }, () => [50 + r.u() * (WIDE - 100), 40 + r.u() * (TALL - 80)]); return Array.from({ length: 400 }, (_, i) => { if (i % 6 === 0) return [12 + r.u() * (WIDE - 24), 12 + r.u() * (TALL - 24)]; const k = mid[Math.floor(r.u() * 11)]; return [clamp(k[0] + r.n() * 27, 10, WIDE - 10), clamp(k[1] + r.n() * 27, 10, TALL - 10)]; }); };
    const asks = () => { const t = rng(77); return Array.from({ length: 200 }, () => [12 + t.u() * (WIDE - 24), 12 + t.u() * (TALL - 24)]); }, apart = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
    """

    EMBED = r'''
    """Embeddings of flexible size for pictures and text. Needs PyTorch."""

    import torch
    import torch.nn.functional as F
    from torch import nn


    def pool(hidden, mask, how="last"):
        """One vector per input from (batch, tokens, width). mask is 1 for real tokens, 0 for padding."""
        if how == "mean":  # for models in which every token sees every other
            weight = mask.unsqueeze(-1).to(hidden.dtype)
            return (hidden * weight).sum(1) / weight.sum(1).clamp(min=1)
        place = torch.arange(mask.shape[1], device=mask.device)
        last = (mask * place).argmax(1)  # for models that read left to right
        return hidden[torch.arange(len(hidden), device=hidden.device), last]


    class Embedder(nn.Module):
        """backbone(**inputs) must return (batch, tokens, width), for pictures, text or both."""

        def __init__(self, backbone, width, size, how="last"):
            super().__init__()
            self.backbone, self.how = backbone, how
            self.project = nn.Linear(width, size, bias=False)

        def forward(self, mask, **inputs):
            return self.project(pool(self.backbone(**inputs), mask, self.how))


    def cut(vectors, size):
        """Keep the first numbers, then make the length 1 again."""
        return F.normalize(vectors[..., :size], dim=-1)


    def contrastive(queries, targets, tau=0.05, hard=None, same=None):
        """Row i of queries belongs to row i of targets; all other rows are wrong answers.

        hard: extra wrong answers (count, size). same: True where a "wrong" answer is in fact right.
        """
        scores = queries @ targets.T / tau
        if same is not None:
            diagonal = torch.eye(len(scores), dtype=torch.bool, device=scores.device)
            scores = scores.masked_fill(same & ~diagonal, float("-inf"))
        labels = torch.arange(len(scores), device=scores.device)
        back = F.cross_entropy(scores.T, labels)
        if hard is not None:
            scores = torch.cat([scores, queries @ hard.T / tau], dim=1)
        return (F.cross_entropy(scores, labels) + back) / 2


    def nested(queries, targets, sizes=(64, 128, 256, 512, 1024), hard=None, **options):
        """Matryoshka: the same loss for every size, averaged."""
        losses = [
            contrastive(
                cut(queries, m), cut(targets, m), hard=None if hard is None else cut(hard, m), **options
            )
            for m in sizes
        ]
        return torch.stack(losses).mean()


    @torch.no_grad()
    def search(query, library, first=128, keep=200, top=10):
        """Shortlist with short vectors, then rank the shortlist with the full ones."""
        keep = min(keep, len(library))
        short = (cut(library, first) @ cut(query, first)).topk(keep).indices
        full = cut(library[short], library.shape[1]) @ cut(query, library.shape[1])
        return short[full.topk(min(top, keep)).indices]
    '''
    EMBED = dedent(EMBED).strip() + "\n"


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
    """The lines of embed.py from one definition to another."""
    return EMBED[EMBED.index(start) : EMBED.index(end) if end else None].strip()


@app.class_definition(hide_code=True)
class Circle(anywidget.AnyWidget):
    """Four pictures and four captions on a circle: drag them, or train them."""

    _esm = (
        BASE
        + SKETCH
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"), IT = [0, 20, 40, 60], NAME = ["orange circle", "blue square", "pink triangle", "black cross"], n = 4, O = [185, 165], R = 128, rad = Math.PI / 180;
      const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const rules = [["both", "Pull pairs, push the rest"], ["pull", "Only pull pairs together"]].map(([v, t]) => { const b = button(t, () => { halt(); ended = false; set("rule", v); }); return [v, b]; });
      const go = button("▶ Train", () => { if (stop) { halt(); draw(); return; } let ticks = 0; stop = loop(() => { const calm = step() || ++ticks > 250; if (calm) { halt(); ended = true; draw(); return false; } }, 40); draw(); }), mess = button("Start again", () => { halt(); ended = false; model.set("pics", [30, 75, 120, 160]); model.set("caps", [160, 120, 45, 10]); model.save_changes(); });
      let stop = null, ended = false; const halt = () => { if (stop) stop(); stop = null; }; bar.append(...rules.map(r => r[1]), go, mess);
      const [kn, show] = knobs(model, [["heat", "Temperature τ", .05, 1, .05, v => v.toFixed(2)]]); box.append(bar, kn, svg, say); el.append(box);
      const still = make("g"), live = make("g"), hands = make("g"); svg.append(still, live, hands);
      still.append(make("circle", { cx: O[0], cy: O[1], r: R, fill: "none", stroke: "#8a8f98", "stroke-dasharray": "3 4" }), make("text", { x: 432, y: 16, class: "big" }, "Each picture shares 100% among captions"));
      const wrap = v => ((v % 360) + 360) % 360, move = (key, i, v) => { const a = [...model.get(key)]; a[i] = wrap(v); set(key, a); };
      const grip = (key, i) => { const g = make("g", { class: "handle", tabindex: 0, role: "slider", "aria-label": `${key === "pics" ? "Picture" : "Caption"}: ${NAME[i]}` }); if (key === "pics") g.append(sketch(IT[i], 0, 0, 36)); else { g.append(make("rect", { x: -44, y: -11, width: 88, height: 22, rx: 11, fill: C.paper, stroke: "#8a8f98" }), make("text", { x: 0, y: 4, "text-anchor": "middle", style: "fill:#1f2328" }, NAME[i])); } hands.append(g);
        follow(svg, g, (x, y) => { halt(); ended = false; move(key, i, Math.atan2(O[1] - y, x - O[0]) / rad); }); arrows(g, (dx, dy) => move(key, i, model.get(key)[i] + (dx + dy) * 3)); return g; };
      const G = { pics: IT.map((_, i) => grip("pics", i)), caps: IT.map((_, i) => grip("caps", i)) };
      const look = () => { const a = model.get("pics").map(v => v * rad), b = model.get("caps").map(v => v * rad), tau = model.get("heat"), S = a.map(x => b.map(y => Math.cos(x - y))), P = S.map(r => { const e = r.map(s => Math.exp((s - 1) / tau)), t = e.reduce((x, y) => x + y); return e.map(v => v / t); }), Q = S.map((_, i) => { const e = S.map(r => Math.exp((r[i] - 1) / tau)), t = e.reduce((x, y) => x + y); return e.map(v => v / t); }); return { a, b, tau, S, P, Q, loss: P.reduce((s, r, i) => s - Math.log(r[i] + 1e-12) - Math.log(Q[i][i] + 1e-12), 0) / 2 / n }; };
      const step = () => { const { a, b, tau, P, Q, S } = look(), pull = model.get("rule") === "pull", E = S.map((r, i) => r.map((_, j) => pull ? (i === j ? -1 / n : 0) : (P[i][j] + Q[j][i] - (i === j ? 2 : 0)) / tau / 2 / n));
        const ga = a.map((x, i) => b.reduce((s, y, j) => s - E[i][j] * Math.sin(x - y), 0)), gb = b.map((y, j) => a.reduce((s, x, i) => s + E[i][j] * Math.sin(x - y), 0)), big = Math.max(...ga.map(Math.abs), ...gb.map(Math.abs)), k = Math.min(1.2 * tau, .06 / (big + 1e-9));
        model.set("pics", a.map((x, i) => wrap((x - k * ga[i]) / rad))); model.set("caps", b.map((y, i) => wrap((y - k * gb[i]) / rad))); model.save_changes(); return big < 3e-3; };
      const draw = () => { show(); live.replaceChildren(); const rule = model.get("rule"); rules.forEach(([v, b]) => b.setAttribute("aria-pressed", v === rule)); go.textContent = stop ? "❚❚ Pause" : "▶ Train"; const { a, b, S, P, loss } = look();
        a.forEach((t, i) => { const x = Math.cos(t), y = -Math.sin(t); arrow(live, O[0], O[1], O[0] + x * R, O[1] + y * R, "#8a8f98", 1.5); G.pics[i].setAttribute("transform", `translate(${O[0] + x * (R + 20)},${O[1] + y * (R + 20)})`); });
        b.forEach((t, i) => { const x = Math.cos(t), y = -Math.sin(t); arrow(live, O[0], O[1], O[0] + x * R, O[1] + y * R, "#8a8f98", 1.5); G.caps[i].setAttribute("transform", `translate(${O[0] + x * 82},${O[1] + y * 88})`); });
        const X = 482, Y = 62, W = 62, H = 48; IT.forEach((c, i) => { live.append(sketch(c, X - 28, Y + i * H + H / 2, 30)); NAME[i].split(" ").forEach((w, k) => live.append(make("text", { x: X + i * W + W / 2, y: Y - 22 + k * 14, "text-anchor": "middle" }, w))); });
        P.forEach((r, i) => r.forEach((p, j) => { live.append(make("rect", { x: X + j * W + 1, y: Y + i * H + 1, width: W - 2, height: H - 2, rx: 5, fill: i === j ? C.good : C.bad, "fill-opacity": .08 + .72 * p, stroke: i === j ? C.good : "none" }), make("text", { x: X + j * W + W / 2, y: Y + i * H + H / 2 + 4, "text-anchor": "middle", class: "big" }, (100 * p).toFixed(0) + "%")); }));
        live.append(make("text", { x: X, y: Y + 4 * H + 22 }, "green = its own caption, red = a wrong one"), make("text", { x: X, y: Y + 4 * H + 46, class: "big" }, `loss: ${loss.toFixed(2)}`));
        const paired = S.reduce((s, r, i) => s + r[i], 0) / n, spread = S.reduce((s, r, i) => s + r.reduce((t, v, j) => t + (i === j ? 0 : v), 0), 0) / 12;
        say.innerHTML = spread > .97 ? `<b>Collapse.</b> Every pair matches, but so does every wrong pair. The loss is close to ln 4 = 1.39, that of a blind guess. Pulling alone never keeps things apart.` : paired > .97 && spread < .1 ? `<b>Solved.</b> Each picture points where its caption points, and the pairs keep their distance. Now lower the temperature: the same arrows give a clearer answer, so the loss falls.` : ended && paired < .9 ? "<b>Stuck.</b> On a circle there is no way around a neighbour, so some pairs never meet. Real models have hundreds of directions to move in. Press Start again." : "<b>Only the direction of an arrow counts.</b> Drag the pictures and captions so that each picture gives its own caption the largest share, or press Train."; };
      const off = listen(model, ["pics", "caps", "heat", "rule"], draw); return () => { halt(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    pics = traitlets.List([30, 75, 120, 160]).tag(sync=True)
    caps = traitlets.List([160, 120, 45, 10]).tag(sync=True)
    heat = traitlets.Float(0.5).tag(sync=True)
    rule = traitlets.Unicode("both").tag(sync=True)


@app.class_definition(hide_code=True)
class Kinds(anywidget.AnyWidget):
    """Two towers, one model, or a reranker."""

    _esm = (
        BASE
        + SKETCH
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), bar2 = div("bar"), svg = make("svg", { viewBox: "0 0 740 250" }), say = div("say"); say.style.minHeight = "5.8em";
      const tabs = (into, key, list) => list.map(([v, t]) => { const b = button(t, () => { model.set(key, v); model.save_changes(); }); into.append(b); return [v, b]; }), K = tabs(bar, "kind", [["towers", "Two towers"], ["one", "One model"], ["pair", "Reranker"]]), Q = tabs(bar2, "ask", [["text", "Search with text"], ["picture", "with a picture"], ["both", "with both"]]); box.append(bar, bar2, svg, say); el.append(box);
      const part = (x, y, w, h, t, on = true, sub) => { svg.append(make("rect", { x, y, width: w, height: h, rx: 9, fill: C.now, "fill-opacity": on ? .16 : .03, stroke: on ? C.now : "#8a8f98", "stroke-width": on ? 2 : 1, "stroke-dasharray": on ? "none" : "4 4" }), make("text", { x: x + w / 2, y: y + h / 2 + (sub ? -4 : 5), "text-anchor": "middle", class: on ? "big" : "" }, t)); if (sub) svg.append(make("text", { x: x + w / 2, y: y + h / 2 + 14, "text-anchor": "middle" }, sub)); };
      const vec = (x, y, seed) => { const r = rng(seed); for (let i = 0; i < 8; i++) svg.append(make("rect", { x: x + i * 8, y, width: 7, height: 16, rx: 1, fill: C.now, "fill-opacity": .15 + .8 * r.u() })); };
      const draw = () => { const kind = model.get("kind"), ask = model.get("ask"); K.forEach(([v, b]) => b.setAttribute("aria-pressed", v === kind)); Q.forEach(([v, b]) => b.setAttribute("aria-pressed", v === ask)); svg.replaceChildren(); const pic = ask !== "text", txt = ask !== "picture";
        svg.append(make("text", { x: 70, y: 16, "text-anchor": "middle", class: "big" }, "The search"), make("text", { x: 668, y: 16, "text-anchor": "middle", class: "big" }, "The library"));
        if (pic) svg.append(sketch(0, 70, 70, 54)); if (txt) svg.append(make("text", { x: 70, y: pic ? 172 : 168, "text-anchor": "middle", class: "big" }, pic ? "“like this, but blue”" : "“a blue circle”")); const lib = [4, 0, 20, 41];
        if (kind === "pair") { lib.forEach((c, i) => svg.append(sketch(c, 668, 50 + i * 50, 40))); if (pic) arrow(svg, 104, 72, 270, 108, "#8a8f98"); if (txt) arrow(svg, 140, 166, 270, 138, "#8a8f98"); arrow(svg, 642, 100, 474, 120, "#8a8f98"); part(272, 84, 200, 80, "One multimodal model", true, "reads both together"); arrow(svg, 372, 166, 372, 200, "#8a8f98"); svg.append(make("text", { x: 372, y: 220, "text-anchor": "middle", class: "big" }, "“Do they match?” yes: 97%"), make("text", { x: 560, y: 86, "text-anchor": "middle" }, "one at a time")); }
        else { if (kind === "towers") { part(180, 42, 130, 56, "Picture tower", pic); part(180, 136, 130, 56, "Text tower", txt); if (pic) { arrow(svg, 104, 70, 178, 70, "#8a8f98"); arrow(svg, 312, 70, 350, 70, "#8a8f98"); vec(354, 62, 3); } if (txt) { arrow(svg, 142, 164, 178, 164, "#8a8f98"); arrow(svg, 312, 164, 350, 164, "#8a8f98"); vec(354, 156, 4); } if (pic && txt) svg.append(make("text", { x: 386, y: 122, "text-anchor": "middle", class: "big" }, "add?")); }
          else { part(180, 70, 130, 96, "One model", true, "pieces and words"); if (pic) arrow(svg, 104, 72, 178, 100, "#8a8f98"); if (txt) arrow(svg, 142, 164, 178, 138, "#8a8f98"); arrow(svg, 312, 118, 350, 118, "#8a8f98"); vec(354, 110, 5); }
          arrow(svg, 424, kind === "one" ? 118 : pic && txt ? 118 : pic ? 70 : 164, 490, 118, "#8a8f98"); svg.append(make("text", { x: 440, y: 232, "text-anchor": "middle" }, "compare directions")); lib.forEach((c, i) => { vec(498, 42 + i * 50, 20 + c); svg.append(make("line", { x1: 568, x2: 640, y1: 50 + i * 50, y2: 50 + i * 50, stroke: "#8a8f98", "stroke-dasharray": "3 4" }), sketch(c, 668, 50 + i * 50, 40)); }); svg.append(make("text", { x: 604, y: 244, "text-anchor": "middle" }, "computed once, in advance")); }
        const runs = { towers: pic && txt ? "2" : "1", one: "1", pair: "1,000,000" }[kind];
        say.innerHTML = { towers: `<b>One network per kind of input</b> (CLIP, SigLIP 2). Small and quick, but picture and text first meet when the finished vectors are compared.${pic && txt ? " <b>For a mixed search there is no tower:</b> people add the two vectors, and “but” is lost." : ""}`, one: `<b>A chat model that reads pictures, turned into an encoder</b> (Qwen3-VL-Embedding, Gemini Embedding 2). Picture pieces and words enter one list, so they can influence each other${pic && txt ? ", and “like this, but blue” becomes one vector" : ""}. The price is size: billions of weights.`, pair: "<b>Not an embedding model:</b> it reads the search and one library picture together and gives a score. This is the most careful way, but nothing can be computed in advance. So it only re-sorts the best hundred or so, and it makes a good teacher." }[kind] + `<br>Model runs per search in a library of 1,000,000 pictures: <b>${runs}</b>.`; };
      return listen(model, ["kind", "ask"], draw);
    } };
    """
    )
    _css = BASE_CSS
    kind = traitlets.Unicode("towers").tag(sync=True)
    ask = traitlets.Unicode("both").tag(sync=True)


@app.class_definition(hide_code=True)
class Mask(anywidget.AnyWidget):
    """Which inputs has the final vector read?"""

    _esm = (
        BASE
        + SKETCH
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), bar2 = div("bar"), svg = make("svg", { viewBox: "0 0 740 290" }), say = div("say"), T = ["Find", "a", 0, 1, 2, 3, "like", "it,", "but", "blue", "⟨end⟩"], n = T.length, W = 63, X = i => 24 + i * W + 27;
      const tabs = (into, key, list) => list.map(([v, t]) => { const b = button(t, () => { model.set(key, v); model.save_changes(); }); into.append(b); return [v, b]; }), S = tabs(bar, "sees", [["left", "Reads left to right"], ["all", "Sees both ways"]]), P = tabs(bar2, "pool", [["last", "Keep the last output"], ["mean", "Average all outputs"], ["first", "Keep the first output"]]); box.append(bar, bar2, svg, say); el.append(box);
      const draw = () => { const sees = model.get("sees"), pool = model.get("pool"), at = model.get("at"); S.forEach(([v, b]) => b.setAttribute("aria-pressed", v === sees)); P.forEach(([v, b]) => b.setAttribute("aria-pressed", v === pool)); svg.replaceChildren();
        const can = (o, i) => sees === "all" || i <= o, used = o => pool === "mean" || (pool === "last" ? o === n - 1 : o === 0), pooled = T.map((_, o) => o).filter(used), share = T.map((_, i) => pooled.filter(o => can(o, i)).length / pooled.length);
        svg.append(make("text", { x: 24, y: 14, class: "big" }, "Outputs (click one to see what it has read)"), make("text", { x: 24, y: 262 }, "How much of the final vector has read each input"));
        T.forEach((_, i) => { if (can(at, i)) svg.append(make("line", { x1: X(i), y1: 146, x2: X(at), y2: 64, stroke: C.now, "stroke-width": 1.6, "stroke-opacity": .75 })); });
        T.forEach((t, o) => { const g = make("g", { tabindex: 0, role: "button", style: "cursor:pointer", "aria-label": `Output ${o + 1}` }), go = () => { model.set("at", o); model.save_changes(); }; g.append(make("rect", { x: X(o) - 26, y: 26, width: 52, height: 36, rx: 7, fill: C.now, "fill-opacity": used(o) ? .5 : .06, stroke: o === at ? C.now : "#8a8f98", "stroke-width": o === at ? 3 : 1 }), make("text", { x: X(o), y: 49, "text-anchor": "middle" }, used(o) ? "used" : "")); g.addEventListener("click", go); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } }); svg.append(g);
          svg.append(make("rect", { x: X(o) - 26, y: 148, width: 52, height: 40, rx: 7, fill: typeof t === "number" ? "#fff" : "none", stroke: "#8a8f98" })); if (typeof t === "number") { const cx = X(o) + (t % 2 ? -26 : 26), cy = t > 1 ? 148 : 188, u = t % 2 ? 0 : 1; const id = `cut${t}`, k = make("clipPath", { id }); k.append(make("rect", { x: X(o) - 25, y: 149, width: 50, height: 38, rx: 6 })); svg.append(k, make("circle", { cx, cy, r: 27, fill: "#e8833a", "clip-path": `url(#${id})` })); } else svg.append(make("text", { x: X(o), y: 172, "text-anchor": "middle", class: "big" }, t));
          svg.append(make("rect", { x: X(o) - 26, y: 208, width: 52, height: 12, rx: 3, fill: "#8a8f98", "fill-opacity": .2 }), make("rect", { x: X(o) - 26, y: 208, width: 52 * share[o], height: 12, rx: 3, fill: share[o] < .35 ? C.bad : C.good }), make("text", { x: X(o), y: 238, "text-anchor": "middle" }, (100 * share[o]).toFixed(0) + "%")); });
        const low = Math.min(...share); svg.append(make("text", { x: X(3) + W / 2, y: 284, "text-anchor": "middle" }, "")); say.innerHTML = low === 1 ? `<b>Every input counts fully.</b> ${sees === "left" ? "In a chat model, only the last output has read everything, so Qwen3-VL-Embedding adds an end marker and keeps that one." : pool === "mean" ? "Gemini Embedding 2 lets every token see every other, then averages all outputs." : "When all tokens see each other, any output will do. BERT-style models often keep the first."}` : pool === "first" ? "<b>The vector has only read the first word.</b> The first output of a left-to-right model can't see what comes later." : "<b>The end of the input is underrated.</b> Most outputs were written before “but blue” was read, so averaging a left-to-right model waters down the most important words."; };
      return listen(model, ["sees", "pool", "at"], draw);
    } };
    """
    )
    _css = BASE_CSS
    sees = traitlets.Unicode("left").tag(sync=True)
    pool = traitlets.Unicode("mean").tag(sync=True)
    at = traitlets.Int(5).tag(sync=True)


@app.class_definition(hide_code=True)
class Sound(anywidget.AnyWidget):
    """Write a tune and see its spectrogram."""

    _esm = (
        BASE
        + SKETCH
        + r"""
    export default { render({ model, el }) {
      const ROWS = 8, COLS = 12, BEAT = .15, RATE = 4000, LEN = COLS * BEAT, W = 336, H = 176, TOP = 26, R0 = 396, pitch = r => 262 * 2 ** (r / 6), rowY = r => TOP + H - (r + .5) * H / ROWS;
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 284" }), say = div("say"); const [kn, show] = knobs(model, [["cut", "Length of a slice", 3, 8, 1, v => `${2 ** v} ms`]]);
      const set = v => { model.set("notes", v); model.save_changes(); }; let ctx = null; const play = button("▶ Listen", () => { ctx ??= new AudioContext(); const n = Math.floor(LEN * 44100), b = ctx.createBuffer(1, n, 44100), d = b.getChannelData(0), w = wave(44100); for (let i = 0; i < n; i++) d[i] = w[i] * .35; const s = ctx.createBufferSource(); s.buffer = b; s.connect(ctx.destination); s.start(); });
      bar.append(play, button("Clear", () => set([])), button("Two neighbours", () => set([...Array(12).keys()].flatMap(c => [c * ROWS + 2, c * ROWS + 3])))); box.append(bar, kn, svg, say); el.append(box);
      // The sound itself: one sine wave per note, faded in and out.
      const wave = rate => { const out = new Float32Array(Math.floor(LEN * rate)); for (const k of model.get("notes")) { const c = Math.floor(k / ROWS), f = pitch(k % ROWS), a = Math.floor(c * BEAT * rate), n = Math.floor(BEAT * rate), t0 = notes.has(k - ROWS), t1 = notes.has(k + ROWS); for (let i = 0; i < n && a + i < out.length; i++) { const u = i / n, e = Math.min(1, t0 ? 1 : u / .08, t1 ? 1 : (1 - u) / .08); out[a + i] += e * Math.sin(2 * Math.PI * f * (a + i) / rate) / 2; } } return out; };
      let notes = new Set();
      const draw = () => { show(); notes = new Set(model.get("notes")); const ms = 2 ** model.get("cut"), w = wave(RATE), n = Math.max(8, Math.round(ms / 1000 * RATE)); svg.replaceChildren();
        svg.append(make("text", { x: 20, y: 14, class: "big" }, "Your tune (click the squares)"), make("text", { x: R0, y: 14, class: "big" }, "What the model gets: a spectrogram"));
        const cw = W / COLS, ch = H / ROWS; for (let c = 0; c < COLS; c++) for (let r = 0; r < ROWS; r++) { const k = c * ROWS + r, on = notes.has(k), g = make("rect", { x: 20 + c * cw + 1, y: rowY(r) - ch / 2 + 1, width: cw - 2, height: ch - 2, rx: 3, fill: on ? C.now : "#8a8f98", "fill-opacity": on ? 1 : .13, style: "cursor:pointer", tabindex: 0, role: "button", "aria-pressed": on, "aria-label": `Note ${r + 1} at beat ${c + 1}` }), go = () => set(on ? [...notes].filter(v => v !== k) : [...notes, k]); g.addEventListener("click", go); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } }); svg.append(g); }
        // Strength of 40 pitches in each of 72 slices, measured from the wave alone.
        const T = 72, F = 40, S = []; let top = 1e-6; for (let j = 0; j < F; j++) { const f = pitch((j + .5) * ROWS / F - .5), cs = new Float32Array(n), sn = new Float32Array(n); for (let i = 0; i < n; i++) { const h = (.5 - .5 * Math.cos(2 * Math.PI * (i + .5) / n)) / n, a = 2 * Math.PI * f * i / RATE; cs[i] = h * Math.cos(a); sn[i] = h * Math.sin(a); } for (let t = 0; t < T; t++) { const at = Math.round((t + .5) / T * w.length - n / 2); let a = 0, b = 0; for (let i = 0; i < n; i++) { const v = w[at + i]; if (v) { a += v * cs[i]; b += v * sn[i]; } } const p = Math.hypot(a, b); S.push([t, j, p]); top = Math.max(top, p); } }
        const pic = make("g", { class: "tone" }); S.forEach(([t, j, p]) => { const v = p / top; if (v > .05 && notes.size) pic.append(make("rect", { x: R0 + t * W / T, y: TOP + H - (j + 1) * H / F, width: W / T + .3, height: H / F + .3, fill: "currentColor", "fill-opacity": Math.min(1, v).toFixed(2) })); }); svg.append(make("rect", { x: R0, y: TOP, width: W, height: H, fill: "#8a8f98", "fill-opacity": .1 }), pic);
        for (let i = 0; i <= 8; i++) svg.append(make("line", { x1: R0 + i * W / 8, x2: R0 + i * W / 8, y1: TOP, y2: TOP + H, stroke: "#8a8f98", "stroke-opacity": .55, "stroke-dasharray": "3 3" })); for (let i = 0; i <= 4; i++) svg.append(make("line", { x1: R0, x2: R0 + W, y1: TOP + i * H / 4, y2: TOP + i * H / 4, stroke: "#8a8f98", "stroke-opacity": .55, "stroke-dasharray": "3 3" }));
        svg.append(make("text", { x: R0, y: 219 }, "time →"), make("text", { x: R0 + W, y: 219, "text-anchor": "end" }, "dashed: pieces that become tokens"), make("text", { x: R0 - 8, y: TOP + 10, "text-anchor": "end" }, "high"), make("text", { x: R0 - 8, y: TOP + H, "text-anchor": "end" }, "low"));
        const pts = []; for (let x = 0; x <= W; x++) { let lo = 0, hi = 0; for (let i = Math.floor(x / W * w.length); i < (x + 1) / W * w.length && i < w.length; i++) { lo = Math.min(lo, w[i]); hi = Math.max(hi, w[i]); } svg.append(make("line", { x1: 20 + x, x2: 20 + x, y1: 243 - hi * 20, y2: 243.6 - lo * 20, stroke: "#8a8f98" })); } svg.append(make("text", { x: 20, y: 280 }, `The sound: ${(16000 * LEN).toLocaleString("en")} numbers for ${LEN.toFixed(1)} seconds, at 16,000 per second`));
        const sw = ms / 1000 / LEN * W; svg.append(make("rect", { x: R0, y: 238, width: sw, height: 10, fill: C.now, "fill-opacity": .7 }), make("text", { x: R0 + sw + 8, y: 248 }, `one slice of the sound: ${ms} ms`));
        say.innerHTML = !notes.size ? "<b>Silence.</b> Click some squares." : ms <= 16 ? "<b>Short slices: sharp in time, blurred in pitch.</b> A slice must hold several swings of the wave before two pitches look different." : ms >= 256 ? "<b>Long slices: sharp in pitch, blurred in time.</b> Notes shorter than a slice melt together." : "<b>A sound has become a picture of your tune.</b> For each slice, it shows how strong each pitch is. From here on, the encoder can treat it like any picture."; };
      const off = listen(model, ["notes", "cut"], draw); return () => { off(); if (ctx) ctx.close(); };
    } };
    """
    )
    _css = BASE_CSS
    notes = traitlets.List([2, 11, 20, 29, 36, 43, 50, 57, 59, 65, 67, 73, 75]).tag(sync=True)
    cut = traitlets.Int(6).tag(sync=True)


@app.class_definition(hide_code=True)
class Clip(anywidget.AnyWidget):
    """Which frames of a video does the model see?"""

    _esm = (
        BASE
        + SKETCH
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 306" }), say = div("say"), X0 = 24, W = 692, FLASH = 2, ZOOM = 12; const set = (k, v) => { model.set(k, v); model.save_changes(); }, clock = s => s < 60 ? `${s} s` : `${Math.floor(s / 60)} min${s % 60 ? ` ${s % 60} s` : ""}`;
      const M = [["whole", "One vector for the video"], ["clips", "One vector per clip of 30 s"]].map(([v, t]) => [v, button(t, () => set("way", v))]); bar.append(...M.map(m => m[1])); const [kn, show] = knobs(model, [["long", "Length of the video", 10, 1200, 10, clock], ["most", "Frames per vector, at most", 4, 64, 4, v => v]]); box.append(bar, kn, svg, say); el.append(box);
      const live = make("g"), hand = make("rect", { y: 24, height: 34, rx: 4, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "Moment of the flash" }); svg.append(live, hand); follow(svg, hand, x => set("at", clamp((x - X0) / W, 0, 1))); arrows(hand, (dx, dy) => set("at", clamp(model.get("at") + (dx + dy) * .004, 0, 1)));
      const frame = (x, y, w, h, t, seen) => { const u = (t % 9) / 9, g = make("g"); g.append(make("rect", { x, y, width: w, height: h, rx: 3, fill: "#fff", stroke: seen ? C.good : "#8a8f98", "stroke-width": seen ? 3 : 1 }), make("circle", { cx: x + w * (.16 + .68 * Math.abs(2 * u - 1)), cy: y + h * .68, r: h * .2, fill: "#e8833a" })); if (seen) g.append(make("rect", { x: x + w * .5 - h * .17, y: y + h * .1, width: h * .34, height: h * .34, fill: "#3b82d6" })); return g; };
      const draw = () => { show(); const T = model.get("long"), most = model.get("most"), way = model.get("way"), clips = way === "clips" ? Math.ceil(T / 30) : 1, per = Math.min(most, Math.floor(T / clips)), n = per * clips, gap = T / n, e = model.get("at") * (T - FLASH), times = Array.from({ length: n }, (_, i) => (i + .5) * gap), hits = times.filter(t => t >= e && t < e + FLASH), pieces = Math.min(220, Math.floor(4500 / per)); M.forEach(([v, b]) => b.setAttribute("aria-pressed", v === way)); live.replaceChildren(); const x = t => X0 + t / T * W;
        live.append(make("text", { x: X0, y: 14, class: "big" }, `The video, ${clock(T)}. Each line is a frame the model sees.`), make("rect", { x: X0, y: 28, width: W, height: 26, rx: 4, fill: "#8a8f98", "fill-opacity": .15 })); times.forEach(t => live.append(make("line", { x1: x(t), x2: x(t), y1: 30, y2: 52, stroke: "#8a8f98", "stroke-width": n > 300 ? .6 : 1.4 }))); if (clips > 1) for (let i = 1; i < clips; i++) live.append(make("line", { x1: x(i * T / clips), x2: x(i * T / clips), y1: 24, y2: 58, stroke: C.many, "stroke-width": 2 }));
        const fw = Math.max(9, FLASH / T * W); hand.setAttribute("x", clamp(x(e + FLASH / 2) - fw / 2, X0, X0 + W - fw)); hand.setAttribute("width", fw);
        const a = clamp(e + FLASH / 2 - ZOOM / 2, 0, Math.max(0, T - ZOOM)), z = t => X0 + (t - a) / ZOOM * W; live.append(make("path", { d: `M${x(a)},58 L${X0},84 M${Math.min(X0 + W, x(a + ZOOM))},58 L${X0 + W},84`, stroke: "#8a8f98", "stroke-dasharray": "3 3", fill: "none" }), make("rect", { x: z(e), y: 86, width: FLASH / ZOOM * W, height: 60, fill: C.now, "fill-opacity": .22 }), make("text", { x: z(e + 1), y: 162, "text-anchor": "middle" }, "blue square: 2 seconds"), make("line", { x1: X0, x2: X0 + W, y1: 146, y2: 146, class: "axis" }));
        times.filter(t => z(t) >= X0 + 20 && z(t) <= X0 + W - 20).forEach(t => live.append(frame(clamp(z(t) - 26, X0, X0 + W - 52), 98, 52, 38, t, t >= e && t < e + FLASH))); live.append(make("text", { x: X0 + W, y: 162, "text-anchor": "end" }, "zoom: 12 seconds"));
        const cols = Math.max(1, Math.round(Math.sqrt(pieces * 16 / 9))), rows = Math.max(1, Math.round(pieces / cols)), fx = X0, fy = 192, w = 176, h = 99; live.append(make("text", { x: fx, y: 184, class: "big" }, `One frame: about ${pieces} pieces`), frame(fx, fy, w, h, 2, hits.length > 0)); for (let i = 1; i < cols; i++) live.append(make("line", { x1: fx + i * w / cols, x2: fx + i * w / cols, y1: fy, y2: fy + h, stroke: "#8a8f98", "stroke-width": .7 })); for (let i = 1; i < rows; i++) live.append(make("line", { x1: fx, x2: fx + w, y1: fy + i * h / rows, y2: fy + i * h / rows, stroke: "#8a8f98", "stroke-width": .7 }));
        live.append(make("text", { x: 270, y: 184, class: "big" }, `Stored: ${clips} ${clips > 1 ? "vectors" : "vector"}`)); const now = Math.min(clips - 1, Math.floor((hits[0] ?? e) / (T / clips))); for (let c = 0; c < clips; c++) { const r = rng(c + 3), vx = 270 + Math.floor(c / 8) * 88, vy = 194 + (c % 8) * 12.4; for (let i = 0; i < 8; i++) live.append(make("rect", { x: vx + i * 9, y: vy, width: 8, height: 9, rx: 1, fill: clips > 1 && c === now && hits.length ? C.good : clips > 1 ? C.many : "#8a8f98", "fill-opacity": .25 + .75 * r.u() })); }
        const odds = Math.min(1, FLASH / gap); say.innerHTML = `<b>${hits.length ? `Seen in ${hits.length} ${hits.length > 1 ? "frames" : "frame"}.` : "Missed: the model never sees the blue square."}</b> There is one frame every ${gap < 1.05 ? "second" : +gap.toFixed(1) + " s"}, so 2 seconds at a random moment are seen ${odds >= 1 ? "for sure" : `with a chance of 2 / ${+gap.toFixed(1)} = ${(100 * odds).toFixed(0)}%`}. ` + (clips > 1 ? `${hits.length ? "The green vector also tells you where to look." : "Even clips need enough frames."} The price is ${clips} vectors and ${clips} runs of the model.` : hits.length ? `But one vector must sum up all ${n} frames.` : "Move the blue mark, or cut the video into clips."); };
      return listen(model, ["long", "most", "way", "at"], draw);
    } };
    """
    )
    _css = BASE_CSS
    long = traitlets.Int(300).tag(sync=True)
    most = traitlets.Int(64).tag(sync=True)
    way = traitlets.Unicode("whole").tag(sync=True)
    at = traitlets.Float(0.61).tag(sync=True)


@app.class_definition(hide_code=True)
class Nest(anywidget.AnyWidget):
    """Train an ordinary and a nested model, then cut their vectors."""

    _esm = (
        BASE
        + SKETCH
        + LAB
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 350" }), say = div("say"), [ask, spell] = phrase(model, "q"), spin = button("Turn all vectors", () => { model.set("turn", model.get("turn") + 1); model.save_changes(); }), undo = button("Turn back", () => { model.set("turn", 0); model.save_changes(); }); bar.append(spin, undo); box.append(ask, bar, svg, say); el.append(box);
      const X = m => 44 + (m - 1) * 21.5, Y = v => 300 - v * 255, still = make("g"), live = make("g"), top = make("g"); svg.append(still, live, top); const E = {}, off = []; let res = {}, seen = "";
      [0, .25, .5, .75, 1].forEach(v => still.append(make("line", { x1: 44, x2: 367, y1: Y(v), y2: Y(v), class: "grid" }), make("text", { x: 38, y: Y(v) + 4, "text-anchor": "end" }, v * 100 + "%"))); [1, 2, 4, 8, 12, 16].forEach(m => still.append(make("text", { x: X(m), y: 318, "text-anchor": "middle" }, m))); still.append(make("text", { x: 205, y: 338, "text-anchor": "middle" }, "numbers kept (drag the line)"), make("text", { x: 4, y: 16, class: "big" }, "Pictures given the right caption, of 64"));
      const line = make("line", { y1: 34, y2: 300, stroke: "#8a8f98", "stroke-width": 2 }), knob = make("circle", { cy: 34, r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "Numbers kept" }), go = m => { model.set("m", clamp(Math.round(m), 1, 16)); model.save_changes(); }; top.append(line, knob); follow(svg, knob, x => go((x - 44) / 21.5 + 1)); arrows(knob, d => go(model.get("m") + d));
      const turner = seed => { if (!seed) return z => z; const r = rng(seed + 70), Q = []; for (let i = 0; i < FULL; i++) { const v = Float64Array.from({ length: FULL }, () => r.n()); Q.forEach(q => { let s = 0; q.forEach((a, k) => { s += a * v[k]; }); q.forEach((a, k) => { v[k] -= s * a; }); }); const l = Math.sqrt(v.reduce((s, a) => s + a * a, 0)); Q.push(v.map(a => a / l)); } return z => Float32Array.from(Q, q => { let s = 0; for (let k = 0; k < FULL; k++) s += q[k] * z[k]; return s; }); };
      const measure = () => { const key = [E.plain.at, E.nest.at, model.get("turn")].join(); if (key === seen) return; seen = key; const f = turner(model.get("turn")), half = LIB.map((_, i) => i).filter(i => E.plain.out && E.nest.out ? true : i < 128), C2 = half.map(i => OWN[i]);
        ["plain", "nest"].forEach(k => { const v = E[k].out || vectors(E[k].t), P = v.P.map(f), T = v.T.map(f); res[k] = { P, T, acc: Array.from({ length: 16 }, (_, m) => score(half.map(i => P[i]), T, C2, m + 1)) }; if (k === "plain") { const a = mainAxes([...half.map(i => P[i]), ...T]), A = half.map(i => a(P[i])), B = T.map(a); res.pca = { acc: Array.from({ length: 16 }, (_, m) => score(A, B, C2, m + 1)) }; } }); };
      const draw = () => { if (!E.plain || !E.nest) return; measure(); spell(); live.replaceChildren(); const m = model.get("m"), q = model.get("q"), turned = model.get("turn") > 0; undo.disabled = !turned; line.setAttribute("x1", X(m)); line.setAttribute("x2", X(m)); knob.setAttribute("cx", X(m)); const D = [["pca", C.pca, "6 4"], ["plain", C.plain, "none"], ["nest", C.nest, "none"]];
        D.forEach(([k, color, dash]) => live.append(make("polyline", { points: path(res[k].acc.map((a, i) => [X(i + 1), Y(a)])), fill: "none", stroke: color, "stroke-width": 3, "stroke-dasharray": dash }), make("circle", { cx: X(m), cy: Y(res[k].acc[m - 1]), r: 5, fill: color })));
        [["plain", C.plain, "Ordinary training", 40], ["nest", C.nest, "Matryoshka training", 178]].forEach(([k, color, name, y]) => { const { P, T, acc } = res[k], z = T[q], l = len(z, m), big = Math.max(...z.map(Math.abs)), s = P.map((p, i) => { let t = 0; for (let j = 0; j < m; j++) t += p[j] * z[j]; return [t / len(p, m) / l, i]; }).sort((a, b) => b[0] - a[0]).slice(0, 6);
          live.append(make("rect", { x: 404, y: y - 12, width: 12, height: 12, rx: 3, fill: color }), make("text", { x: 422, y: y - 1, class: "big" }, name), make("text", { x: 736, y: y - 1, "text-anchor": "end" }, `${m} of 16 numbers: ${(100 * acc[m - 1]).toFixed(0)}% right`));
          z.forEach((v, i) => { const h = 20 * Math.abs(v) / big; live.append(make("rect", { x: 404 + i * 21, y: v > 0 ? y + 32 - h : y + 32, width: 17, height: Math.max(1, h), rx: 2, fill: i < m ? color : "#8a8f98", "fill-opacity": i < m ? 1 : .22 })); });
          s.forEach(([, i], r) => { const ok = OWN[i] === q, x = 404 + r * 56; live.append(make("image", { x, y: y + 60, width: 44, height: 44, href: photo(i)[1], style: "image-rendering:pixelated" }), make("rect", { x: x - 2, y: y + 58, width: 48, height: 48, rx: 4, fill: "none", stroke: ok ? C.good : C.bad, "stroke-width": 3 })); }); });
        live.append(make("line", { x1: 404, x2: 430, y1: 316, y2: 316, stroke: C.pca, "stroke-width": 3, "stroke-dasharray": "6 4" }), make("text", { x: 438, y: 320 }, "ordinary, turned afterwards by PCA (see below)"));
        const p = [E.plain, E.nest].reduce((s, e) => s + e.at / e.steps, 0) / 2, a = res.plain.acc[m - 1], b = res.nest.acc[m - 1]; say.innerHTML = p < 1 ? `<b>Training both models now, in your browser: ${(100 * p).toFixed(0)}%.</b> Both see the same drawings and captions.` : turned ? `<b>At 16 numbers, nothing changed:</b> turning keeps every angle. But Matryoshka's order is gone: ${m} numbers now give ${(100 * b).toFixed(0)}%. The loss of an ordinary model can't tell these versions apart.` : m < 16 && b > a + .05 ? `<b>Cut to ${m}, the Matryoshka model is right for ${(100 * b).toFixed(0)}% of 640 new drawings, the ordinary one for ${(100 * a).toFixed(0)}%.</b> On the right: the six best matches for your search, green if right.` : m > 11 ? "<b>At full length, both work.</b> The ordinary model is often slightly ahead, because it had only one goal. Now drag the line to the left." : `<b>With ${m} ${m === 1 ? "number" : "numbers"}, there is ${m === 1 ? "only “plus” or “minus” left, so nothing can work" : "little difference"}.</b> Drag the line and compare.`; };
      let last = 0; const tell = k => e => { E[k] = e; const now = performance.now(); if (e.out || now - last > 350 || !res.nest) { last = now; draw(); last = performance.now(); } }; off.push(lab({ sizes: [16] }, 600, tell("plain")), lab({ sizes: NEST }, 600, tell("nest"))); const end = listen(model, ["m", "q", "turn"], draw); return () => { end(); off.forEach(f => f()); };
    } };
    """
    )
    _css = BASE_CSS
    m = traitlets.Int(3).tag(sync=True)
    q = traitlets.Int(0).tag(sync=True)
    turn = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Funnel(anywidget.AnyWidget):
    """Shortlist with short vectors, decide with full ones."""

    _esm = (
        BASE
        + SKETCH
        + LAB
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), page = document.createElement("canvas"), svg = make("svg", { viewBox: "0 0 740 104" }), say = div("say"), [ask, spell] = phrase(model, "q"), dpr = 2; page.width = 740 * dpr; page.height = 296 * dpr; page.style.cssText = "width:100%;max-width:740px;display:block"; const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const B = [32, 8, 1].map(b => [b, button(`${b} ${b > 1 ? "bits" : "bit"} per number`, () => set("bits", b))]); bar.append(...B.map(b => b[1])); const [kn, show] = knobs(model, [["m", "First look: numbers", 1, 16, 1, v => v], ["keep", "Shortlist", 10, 640, 10, v => v]]); box.append(ask, kn, bar, page, svg, say); el.append(box);
      let D = null, memo = {}; const place = i => (i * 267) % 640;
      const rank = (q, m, bits) => { const k = [m, bits].join(); memo.k === k || (memo = { k, P: D.P.map(z => shrink(z, m, bits)) }); const t = shrink(D.T[q], m, bits), S = new Float32Array(640); memo.P.forEach((p, i) => { let s = 0; for (let j = 0; j < m; j++) s += p[j] * t[j]; S[i] = s / len(p, m); }); return [...S.keys()].sort((a, b) => S[b] - S[a]); };
      const draw = () => { show(); spell(); const m = model.get("m"), bits = model.get("bits"), keep = model.get("keep"), q = model.get("q"); B.forEach(([v, b]) => b.setAttribute("aria-pressed", v === bits)); if (!D) { say.textContent = "Waiting for the model of section 3 to finish training…"; return; }
        D.best ??= ALL.map(c => rank(c, 16, 32).slice(0, 10)); const lists = ALL.map(c => new Set(rank(c, m, bits).slice(0, keep))), hit = c => D.best[c].filter(i => lists[c].has(i)).length, mean = ALL.reduce((s, c) => s + hit(c), 0) / 64, g = page.getContext("2d"), best = new Set(D.best[q]); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, 740, 296); g.imageSmoothingEnabled = false;
        for (let i = 0; i < 640; i++) { const p = place(i), x = 2 + (p % 40) * 18.4, y = 2 + Math.floor(p / 40) * 18.4, on = lists[q].has(i); g.globalAlpha = on ? 1 : .22; g.drawImage(photo(i)[0], x, y, 15, 15); g.globalAlpha = 1; if (best.has(i)) { g.lineWidth = 2.5; g.strokeStyle = on ? C.good : C.bad; g.strokeRect(x - 1, y - 1, 17, 17); } else if (on) { g.lineWidth = 1; g.strokeStyle = C.nest; g.strokeRect(x - .5, y - .5, 16, 16); } }
        svg.replaceChildren(); const full = 640 * 16, a = 640 * m, b = keep * 16, w = v => 440 * v / full, bytes = m * bits / 8; svg.append(make("text", { x: 118, y: 20, "text-anchor": "end" }, "full search"), make("rect", { x: 126, y: 8, width: 440, height: 16, rx: 3, fill: "#8a8f98", "fill-opacity": .5 }), make("text", { x: 574, y: 20 }, "10,240 multiplications"), make("text", { x: 118, y: 50, "text-anchor": "end" }, "in two steps"), make("rect", { x: 126, y: 38, width: Math.min(610, w(a)), height: 16, fill: C.nest }), make("rect", { x: 126 + w(a), y: 38, width: Math.max(1, Math.min(w(b), 610 - w(a))), height: 16, fill: C.nest, "fill-opacity": .4 }), make("text", { x: 126, y: 74 }, `first look ${a.toLocaleString("en")} + shortlist ${b.toLocaleString("en")} = ${(a + b).toLocaleString("en")}, or ${(100 * (a + b) / full).toFixed(0)}%.`), make("text", { x: 126, y: 94 }, `memory for the first look: ${bytes < 1 ? bytes.toFixed(2) : bytes} ${bytes === 1 ? "byte" : "bytes"} per picture instead of 64`));
        say.innerHTML = `<b>${hit(q)} of the 10 best pictures made the shortlist</b> (green; missed ones are red). Over all 64 captions the average is ${mean.toFixed(1)}. ` + (a + b >= full ? "But this is more work than one full search." : mean > 9.5 ? "The short look loses almost nothing, because the full vectors make the final decision." : bits === 1 && m < 10 ? "One bit per number is too coarse for so few numbers. Keep more numbers, or a longer shortlist." : "What the first look misses, the second can't bring back. Try a longer shortlist or a few more numbers."); };
      const off = lab({ sizes: NEST }, 600, e => { if (e.out && !D) { D = { ...e.out }; draw(); } else if (!D) say.textContent = `Training the Matryoshka model: ${(100 * e.at / e.steps).toFixed(0)}%`; }), end = listen(model, ["m", "bits", "keep", "q"], draw); return () => { end(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    m = traitlets.Int(3).tag(sync=True)
    bits = traitlets.Int(32).tag(sync=True)
    keep = traitlets.Int(30).tag(sync=True)
    q = traitlets.Int(20).tag(sync=True)


@app.class_definition(hide_code=True)
class Walk(anywidget.AnyWidget):
    """Walk through a search graph with layers."""

    _esm = (
        BASE
        + SKETCH
        + HNSW
        + r"""
    export default { render({ model, el }) {
      const N = 400, W = WIDE, H = TALL, BX = 196, BY = 20, S = .326, box = div("pg"), bar = div("bar"), bar2 = div("bar"), svg = make("svg", { viewBox: "0 0 740 384" }), say = div("say"); say.style.minHeight = "4.4em"; const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const P = crowd(), dist = apart, closest = q => P.reduce((b, x, i) => dist(q, x) < dist(q, P[b]) ? i : b, 0), Q = asks(), A = Q.map(closest), memo = {};
      const choice = (into, key, list) => list.map(([v, text]) => { const b = button(text, () => set(key, v)); into.append(b); return [key, v, b]; }), B = [...choice(bar, "way", [["layers", "With express layers"], ["flat", "Bottom layer only"]]), ...choice(bar2, "links", [["spread", "Links in all directions"], ["near", "Links to the nearest only"]])]; let stop = null, upto = 1e9; const halt = () => { if (stop) stop(); stop = null; };
      bar.append(button("▶ Walk", () => { halt(); upto = 0; draw(); stop = loop(() => { upto++; draw(); if (upto >= steps) { stop = null; upto = 1e9; return false; } }, 320); })); let steps = 0; const [kn, show] = knobs(model, [["m", "Links M", 2, 8, 1, v => v], ["ef", "Candidates kept (ef)", 1, 12, 1, v => v]]); box.append(bar, bar2, kn, svg, say); el.append(box);
      const back = make("g"), live = make("g"), pad = make("rect", { x: BX, y: BY, width: W, height: H, fill: "transparent", style: "cursor:crosshair;touch-action:none" }), hand = make("circle", { r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "The search" }); svg.append(back, pad, live, hand); live.style.pointerEvents = "none"; const go = (x, y) => { halt(); upto = 1e9; model.set("spot", [Math.round(clamp(x - BX, 6, W - 6)), Math.round(clamp(y - BY, 6, H - 6))]); model.save_changes(); }; follow(svg, hand, go); follow(svg, pad, go); arrows(hand, (dx, dy) => { const [x, y] = model.get("spot"); go(BX + x + dx * 8, BY + y - dy * 8); });
      const graph = () => { const key = [model.get("m"), model.get("links")].join(); return memo[key] ??= { G: hnsw(P, dist, { M: model.get("m"), up: 7, spread: model.get("links") === "spread", seed: 2 }), mean: {} }; }; let drawn = "";
      // Where layer l is drawn: the bottom one large, the others small, the top one first.
      const place = (l, high) => l ? ([x, y]) => [x * S, BY + (high - l) * 126 + y * S] : ([x, y]) => [BX + x, BY + y];
      const draw = () => { show(); const g = graph(), { G } = g, flat = model.get("way") === "flat", ef = model.get("ef"), q = model.get("spot"), high = G.L.length - 1, sig = [model.get("m"), model.get("links"), flat].join(); B.forEach(([k, v, b]) => b.setAttribute("aria-pressed", model.get(k) === v));
        if (drawn !== sig) { drawn = sig; back.replaceChildren(); G.L.forEach((layer, l) => { const at = place(l, high), k = l ? S : 1, [x, y] = at([0, 0]), dim = flat && l; const h = make("g", { opacity: dim ? .25 : 1 }); h.append(make("rect", { x, y, width: W * k, height: H * k, rx: 5, fill: "#8a8f98", "fill-opacity": .07, stroke: "#8a8f98", "stroke-opacity": .5 }), make("text", { x, y: y - 6 }, l ? `Layer ${l}: ${layer.size} points` : `Bottom layer: all ${layer.size} points`)); let d = ""; layer.forEach((to, i) => to.forEach(j => { const [a, b] = at(P[i]), [c, e] = at(P[j]); d += `M${a.toFixed(1)},${b.toFixed(1)}L${c.toFixed(1)},${e.toFixed(1)}`; })); h.append(make("path", { d, stroke: "#8a8f98", "stroke-opacity": l ? .35 : .28, "stroke-width": l ? .8 : 1, fill: "none" })); layer.forEach((_, i) => { const [a, b] = at(P[i]); h.append(make("circle", { cx: a, cy: b, r: l ? 2 : 2.4, fill: "#8a8f98" })); }); back.append(h); }); }
        const f = G.find(q, ef, 1, flat), { open, seen } = f.log, right = closest(q), got = f.best[0]; steps = open.length; live.replaceChildren(); const cut = Math.min(upto, steps), from = new Map(seen.map(([l, j, p]) => [l + "," + j, p])), done = new Set(open.slice(0, cut).map(o => o.join())); if (!flat) for (let l = high; l > 0; l--) { const [a, b] = place(l, high)(q); live.append(make("circle", { cx: a, cy: b, r: 4, fill: C.now, stroke: "#fff", "stroke-width": 1 })); }
        let count = 1; seen.forEach(([l, j, p], i) => { if (i && !done.has(l + "," + p)) return; if (i) count++; const [a, b] = place(l, high)(P[j]); live.append(make("circle", { cx: a, cy: b, r: l ? 2.4 : 3.6, fill: C.now, "fill-opacity": .55 })); }); open.slice(0, cut).forEach(([l, j]) => { const p = from.get(l + "," + j), at = place(l, high), [a, b] = at(P[j]); if (p !== undefined && p !== j) { const [c, d] = at(P[p]); live.append(make("line", { x1: c, y1: d, x2: a, y2: b, stroke: C.now, "stroke-width": l ? 2 : 3, "stroke-linecap": "round" })); } live.append(make("circle", { cx: a, cy: b, r: l ? 3 : 4.5, fill: C.now })); });
        const all = cut >= steps, [a, b] = place(0, high)(P[right]); if (all) { live.append(make("circle", { cx: a, cy: b, r: 9, fill: "none", stroke: C.good, "stroke-width": 3 })); if (got !== right) { const [c, d] = place(0, high)(P[got]); live.append(make("circle", { cx: c, cy: d, r: 9, fill: "none", stroke: C.bad, "stroke-width": 3 })); } } hand.setAttribute("cx", BX + q[0]); hand.setAttribute("cy", BY + q[1]); svg.append(hand);
        if (!all) { say.innerHTML = `Compared so far: <b>${count}</b> of ${N} points.`; return; } const key = [flat, ef].join(), mean = g.mean[key] ??= Q.reduce((s, x, i) => { const o = G.find(x, ef, 1, flat); return [s[0] + (o.best[0] === A[i]) / 200, s[1] + o.log.seen.length / 200]; }, [0, 0]);
        say.innerHTML = `<b>${got === right ? "Found the nearest point" : "Stuck in a dead end"} after comparing ${count} of ${N} points</b>${got === right ? " (green)." : ": the walk ended at the red point, but the green one is nearest. " + (ef === 1 ? "No neighbour of the red point is closer to the search." : "No candidate it kept leads any closer.")} Over 200 random searches: right <b>${(100 * mean[0]).toFixed(0)}%</b> of the time, with ${mean[1].toFixed(0)} comparisons on average. ` + (mean[0] < .95 ? (model.get("links") === "near" && mean[0] < .8 ? "Links to the nearest only stay inside a group, so few paths lead from one group to the next." : "Keep more candidates, so that the walk can turn back.") : flat ? "Compare this with the express layers: they skip the long way in." : "Almost always right, for a small part of the work."); };
      const off = listen(model, ["m", "ef", "way", "links", "spot"], draw); return () => { halt(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    m = traitlets.Int(3).tag(sync=True)
    ef = traitlets.Int(1).tag(sync=True)
    way = traitlets.Unicode("layers").tag(sync=True)
    links = traitlets.Unicode("spread").tag(sync=True)
    spot = traitlets.List([460, 200]).tag(sync=True)


@app.class_definition(hide_code=True)
class Filter(anywidget.AnyWidget):
    """Search only among allowed points."""

    _esm = (
        BASE
        + SKETCH
        + HNSW
        + r"""
    export default { render({ model, el }) {
      const S = .8, BX = 1, BY = 22, K = 5, P = crowd(), Q = asks().slice(0, 100), G = hnsw(P, apart, { M: 6, up: 7, seed: 2 }), L = G.L[0], u = rng(5), lot = P.map(() => u.u()), east = P.map((_, i) => i).sort((a, b) => P[b][0] - P[a][0]), order = P.map(() => 0); east.forEach((i, k) => { order[i] = (k + .5) / 400; });
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 306" }), say = div("say"); say.style.minHeight = "4.4em"; const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const B = [["any", "Allowed points anywhere"], ["east", "Allowed points on the right"]].map(([v, t]) => { const b = button(t, () => set("where", v)); bar.append(b); return [v, b]; }), [kn, show] = knobs(model, [["share", "Allowed", 2, 100, 1, v => `${v}%`], ["ef", "Candidates kept (ef)", 5, 60, 5, v => v]]); box.append(bar, kn, svg, say); el.append(box);
      const WAYS = [["after", "Search, then filter"], ["before", "Filter, then compare all that is left"], ["only", "Walk on allowed points only"], ["hop", "Same, but step over blocked points"], ["through", "Walk on all, collect allowed ones"]];
      const search = (q, ok, way, ef) => { if (way === "before") { const c = P.map((_, i) => i).filter(ok); return { best: [...c].sort((a, b) => apart(q, P[a]) - apart(q, P[b])).slice(0, K), n: c.length, seen: c, trail: [] }; }
        let at = G.door, n = 1; for (let l = G.L.length - 1; l > 0; l--) for (let go = true; go;) { go = false; for (const j of G.L[l].get(at)) { n++; if (apart(q, P[j]) < apart(q, P[at])) { at = j; go = true; } } }
        const seen = new Set([at]), from = {}, trail = [], first = [apart(q, P[at]), at], todo = [first], put = (a, e) => { let i = a.length; while (i && a[i - 1][0] > e[0]) i--; a.splice(i, 0, e); }; const best = way === "after" || ok(at) ? [first] : [];
        while (todo.length) { const c = todo.shift(); if (best.length >= ef && c[0] > best[best.length - 1][0]) break; trail.push([from[c[1]] ?? c[1], c[1]]); let next = L.get(c[1]); if (way === "only") next = next.filter(ok); if (way === "hop") { const s = new Set(); for (const j of next) if (ok(j)) s.add(j); else for (const k of L.get(j)) if (ok(k)) s.add(k); next = [...s]; }
          for (const j of next) { if (seen.has(j)) continue; seen.add(j); n++; const e = [apart(q, P[j]), j]; if (best.length >= ef && e[0] >= best[best.length - 1][0]) continue; from[j] = c[1]; put(todo, e); if (way !== "through" || ok(j)) { put(best, e); if (best.length > ef) best.pop(); } } }
        return { best: best.map(e => e[1]).filter(ok).slice(0, K), n, seen: [...seen], trail }; };
      const back = make("g"), live = make("g"), rows = make("g"), pad = make("rect", { x: BX, y: BY, width: WIDE * S, height: TALL * S, fill: "transparent", style: "cursor:crosshair;touch-action:none" }), hand = make("circle", { r: 8, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "The search" }); svg.append(back, pad, live, rows, hand); live.style.pointerEvents = "none"; const at = ([x, y]) => [BX + x * S, BY + y * S], go = (x, y) => set("spot", [Math.round(clamp((x - BX) / S, 6, WIDE - 6)), Math.round(clamp((y - BY) / S, 6, TALL - 6))]); follow(svg, pad, go); follow(svg, hand, go); arrows(hand, (dx, dy) => { const [x, y] = model.get("spot"); set("spot", [clamp(x + dx * 8, 6, WIDE - 6), clamp(y - dy * 8, 6, TALL - 6)]); });
      let d = ""; L.forEach((to, i) => to.forEach(j => { if (i < j || !L.get(j).includes(i)) { const [a, b] = at(P[i]), [c, e] = at(P[j]); d += `M${a.toFixed(1)},${b.toFixed(1)}L${c.toFixed(1)},${e.toFixed(1)}`; } })); const memo = {};
      const draw = () => { show(); const share = model.get("share"), ef = model.get("ef"), where = model.get("where"), way = model.get("way"), q = model.get("spot"), rank = where === "east" ? order : lot, ok = i => share >= 100 || rank[i] < share / 100, count = P.filter((_, i) => ok(i)).length; B.forEach(([v, b]) => b.setAttribute("aria-pressed", v === where));
        back.replaceChildren(make("rect", { x: BX, y: BY, width: WIDE * S, height: TALL * S, rx: 5, fill: "#8a8f98", "fill-opacity": .07, stroke: "#8a8f98", "stroke-opacity": .5 }), make("path", { d, stroke: "#8a8f98", "stroke-opacity": .2, fill: "none" }), make("text", { x: BX, y: 14, class: "big" }, `${count} of 400 points are allowed (filled)`)); P.forEach((p, i) => { const [x, y] = at(p), yes = ok(i); back.append(make("circle", { cx: x, cy: y, r: yes ? 3 : 1.7, fill: yes ? "currentColor" : "none", stroke: "#8a8f98", "stroke-opacity": yes ? 0 : .7 })); });
        const key = [share, ef, where].join(), table = memo[key] ??= WAYS.map(([w]) => { let hit = 0, all = 0, n = 0; Q.forEach(x => { const t = search(x, ok, "before").best, o = search(x, ok, w, ef); hit += o.best.filter(i => t.includes(i)).length; all += t.length; n += o.n; }); return [hit / Math.max(1, all), n / Q.length]; });
        const f = search(q, ok, way, ef), truth = search(q, ok, "before").best, hits = f.best.filter(i => truth.includes(i)).length; live.replaceChildren(); f.seen.forEach(i => { const [x, y] = at(P[i]); live.append(make("circle", { cx: x, cy: y, r: 3, fill: C.now, "fill-opacity": .5 })); }); f.trail.forEach(([a, b]) => { const [x1, y1] = at(P[a]), [x2, y2] = at(P[b]); live.append(make("line", { x1, y1, x2, y2, stroke: C.now, "stroke-width": 2 })); }); truth.forEach(i => { const [x, y] = at(P[i]); live.append(make("circle", { cx: x, cy: y, r: 7, fill: "none", stroke: f.best.includes(i) ? C.good : C.bad, "stroke-width": 2.5 })); }); const [hx, hy] = at(q); hand.setAttribute("cx", hx); hand.setAttribute("cy", hy);
        rows.replaceChildren(make("text", { x: 456, y: 14, class: "big" }, "Pick a method (100 searches each)")); WAYS.forEach(([w, name], i) => { const y = 24 + i * 54, on = w === way, [r, n] = table[i], g = make("g", { tabindex: 0, role: "button", "aria-pressed": on, "aria-label": name, style: "cursor:pointer" }); g.append(make("rect", { x: 450, y, width: 288, height: 49, rx: 6, fill: C.now, "fill-opacity": on ? .2 : .03, stroke: on ? C.now : "#8a8f98", "stroke-opacity": on ? 1 : .5 }), make("text", { x: 459, y: y + 18, class: on ? "big" : "" }, name), make("rect", { x: 459, y: y + 28, width: 90, height: 10, rx: 3, fill: "#8a8f98", "fill-opacity": .2 }), make("rect", { x: 459, y: y + 28, width: 90 * r, height: 10, rx: 3, fill: r > .9 ? C.good : C.bad }), make("text", { x: 556, y: y + 38 }, `${(100 * r).toFixed(0)}% found`), make("text", { x: 730, y: y + 38, "text-anchor": "end" }, `${n.toFixed(0)} compared`)); g.addEventListener("click", () => set("way", w)); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); set("way", w); } }); rows.append(g); });
        const [r, n] = table[WAYS.findIndex(w => w[0] === way)]; say.innerHTML = `<b>This search found ${hits} of the ${truth.length} best allowed points</b> (green; missed ones are red). ` + { after: r > .9 ? "Most neighbours are allowed, so filtering the results does little harm." : "Most candidates are thrown away at the end, and too few remain. Keeping more candidates helps, but costs comparisons.", before: `Never wrong, and it needs ${count} comparisons. ` + (n < table[4][1] ? "With so few points left, no graph is needed." : "In a large library, a loose filter leaves far too many."), only: r > .9 ? "The allowed points still hang together." : "Without the blocked points, the graph falls apart into islands, and the walk can't leave its own.", hop: r > .9 ? "A blocked point still serves as a bridge to its neighbours." : "One step over is not enough here: the islands lie too far apart.", through: `Blocked points serve as bridges but are not kept. It finds nearly everything, ${n > count ? "but compares more points than the filter leaves" : "for a moderate price"}.` }[way]; };
      return listen(model, ["share", "ef", "where", "way", "spot"], draw);
    } };
    """
    )
    _css = BASE_CSS
    share = traitlets.Int(15).tag(sync=True)
    ef = traitlets.Int(10).tag(sync=True)
    where = traitlets.Unicode("any").tag(sync=True)
    way = traitlets.Unicode("after").tag(sync=True)
    spot = traitlets.List([300, 200]).tag(sync=True)


@app.class_definition(hide_code=True)
class Disk(anywidget.AnyWidget):
    """Walk through a graph that is stored on disk."""

    _esm = (
        BASE
        + SKETCH
        + HNSW
        + r"""
    export default { render({ model, el }) {
      const S = .8, BX = 1, BY = 22, K = 5, P = crowd(), Q = asks(), G = hnsw(P, apart, { M: 4, up: 7, seed: 2 }), L = G.L[0], TRIP = .2, box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 306" }), say = div("say"); say.style.minHeight = "4.4em"; const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const B = [["all", "Read every neighbour from disk"], ["rough", "Keep rough copies in memory"]].map(([v, t]) => { const b = button(t, () => set("way", v)); bar.append(b); return [v, b]; }), [kn, show] = knobs(model, [["bits", "Bits per number in a rough copy", 2, 8, 1, v => v], ["wide", "Blocks read at once", 1, 8, 1, v => v], ["ef", "Candidates kept (ef)", 5, 20, 1, v => v]]); box.append(bar, kn, svg, say); el.append(box);
      const blur = bits => { const n = 2 ** bits, r = (v, w) => (Math.min(n - 1, Math.floor(v / w * n)) + .5) * w / n; return P.map(([x, y]) => [r(x, WIDE), r(y, TALL)]); };
      // Upper layers stay in memory. Each opened point is one block, which also holds its exact vector.
      const search = (q, R, wide, ef, every) => { let at = G.door; for (let l = G.L.length - 1; l > 0; l--) for (let go = true; go;) { go = false; for (const j of G.L[l].get(at)) if (apart(q, R[j]) < apart(q, R[at])) { at = j; go = true; } }
        const seen = new Set([at]), trail = [], from = {}; let list = [[apart(q, R[at]), at, false]], trips = 0; const read = []; for (;;) { const f = list.filter(e => !e[2]).slice(0, wide); if (!f.length) break; trips++; for (const e of f) { e[2] = true; read.push([e[1], trips]); trail.push([from[e[1]] ?? e[1], e[1]]); for (const j of L.get(e[1])) if (!seen.has(j)) { seen.add(j); from[j] = e[1]; list.push([apart(q, R[j]), j, false]); if (every) read.push([j, trips]); } } list.sort((a, b) => a[0] - b[0]); list = list.slice(0, ef); }
        const blocks = new Map(); read.forEach(([i, t]) => { if (!blocks.has(i)) blocks.set(i, t); }); return { best: [...blocks.keys()].sort((a, b) => apart(q, P[a]) - apart(q, P[b])).slice(0, K), blocks, trips, trail }; };
      const truth = q => P.map((_, i) => i).sort((a, b) => apart(q, P[a]) - apart(q, P[b])).slice(0, K), A = Q.map(truth), memo = {};
      const back = make("g"), live = make("g"), pad = make("rect", { x: BX, y: BY, width: WIDE * S, height: TALL * S, fill: "transparent", style: "cursor:crosshair;touch-action:none" }), hand = make("circle", { r: 8, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "The search" }); svg.append(back, pad, live, hand); live.style.pointerEvents = "none"; const at = ([x, y]) => [BX + x * S, BY + y * S], go = (x, y) => set("spot", [Math.round(clamp((x - BX) / S, 6, WIDE - 6)), Math.round(clamp((y - BY) / S, 6, TALL - 6))]); follow(svg, pad, go); follow(svg, hand, go); arrows(hand, (dx, dy) => { const [x, y] = model.get("spot"); set("spot", [clamp(x + dx * 8, 6, WIDE - 6), clamp(y - dy * 8, 6, TALL - 6)]); });
      let d = ""; L.forEach((to, i) => to.forEach(j => { if (i < j || !L.get(j).includes(i)) { const [a, b] = at(P[i]), [c, e] = at(P[j]); d += `M${a.toFixed(1)},${b.toFixed(1)}L${c.toFixed(1)},${e.toFixed(1)}`; } }));
      const draw = () => { show(); const every = model.get("way") === "all", bits = model.get("bits"), wide = every ? 1 : model.get("wide"), ef = model.get("ef"), q = model.get("spot"), R = every ? P : blur(bits); B.forEach(([v, b]) => b.setAttribute("aria-pressed", v === (every ? "all" : "rough"))); kn.querySelectorAll("input").forEach((e, i) => { e.disabled = every && i < 2; e.parentNode.style.opacity = e.disabled ? .4 : 1; });
        back.replaceChildren(make("rect", { x: BX, y: BY, width: WIDE * S, height: TALL * S, rx: 5, fill: "#8a8f98", "fill-opacity": .07, stroke: "#8a8f98", "stroke-opacity": .5 }), make("path", { d, stroke: "#8a8f98", "stroke-opacity": .25, fill: "none" }), make("text", { x: BX, y: 14, class: "big" }, every ? "The walk" : `The walk${bits < 6 ? ": a rough copy only knows the point's box" : ""}`), make("text", { x: 456, y: 14, class: "big" }, "The disk: one block per point"));
        if (!every && bits < 6) for (let i = 1; i < 2 ** bits; i++) { const x = BX + i * WIDE * S / 2 ** bits, y = BY + i * TALL * S / 2 ** bits; back.append(make("line", { x1: x, x2: x, y1: BY, y2: BY + TALL * S, stroke: C.pca, "stroke-opacity": .45, "stroke-width": .8 }), make("line", { x1: BX, x2: BX + WIDE * S, y1: y, y2: y, stroke: C.pca, "stroke-opacity": .45, "stroke-width": .8 })); }
        P.forEach(p => { const [x, y] = at(p); back.append(make("circle", { cx: x, cy: y, r: 2, fill: "#8a8f98" })); });
        const f = search(q, R, wide, ef, every), want = truth(q); live.replaceChildren(); f.trail.forEach(([a, b]) => { const [x1, y1] = at(P[a]), [x2, y2] = at(P[b]); live.append(make("line", { x1, y1, x2, y2, stroke: C.now, "stroke-width": 2 })); }); f.blocks.forEach((_, i) => { const [x, y] = at(P[i]); live.append(make("circle", { cx: x, cy: y, r: 3.4, fill: C.now })); }); want.forEach(i => { const [x, y] = at(P[i]); live.append(make("circle", { cx: x, cy: y, r: 7, fill: "none", stroke: f.best.includes(i) ? C.good : C.bad, "stroke-width": 2.5 })); });
        for (let i = 0; i < 400; i++) { const x = 456 + (i % 20) * 13.9, y = BY + Math.floor(i / 20) * 9.6, t = f.blocks.get(i); live.append(make("rect", { x, y, width: 12.6, height: 8.4, rx: 1.5, fill: t ? C.now : "#8a8f98", "fill-opacity": t ? 1 : .18 })); } const [hx, hy] = at(q); hand.setAttribute("cx", hx); hand.setAttribute("cy", hy);
        const key = [every, bits, wide, ef].join(), m = memo[key] ??= Q.reduce((s, x, i) => { const o = search(x, R, wide, ef, every); return [s[0] + o.best.filter(j => A[i].includes(j)).length / K / 200, s[1] + o.blocks.size / 200, s[2] + o.trips / 200]; }, [0, 0, 0]);
        [["blocks read", f.blocks.size], ["trips to the disk", f.trips], [`waiting, at ${TRIP} ms per trip`, `${(f.trips * TRIP).toFixed(1)} ms`]].forEach(([t, v], i) => live.append(make("text", { x: 456, y: 238 + i * 22 }, t), make("text", { x: 732, y: 238 + i * 22, "text-anchor": "end", class: "big" }, v)));
        say.innerHTML = `<b>${f.blocks.size} blocks in ${f.trips} trips, ${f.best.filter(i => want.includes(i)).length} of the 5 best found.</b> Over 200 random searches: ${(100 * m[0]).toFixed(0)}% found, with ${m[1].toFixed(0)} blocks in ${m[2].toFixed(1)} trips. ` + (every ? "Just to compare a neighbour, its block must be read, and most of these blocks are never used again." : m[0] < .9 ? "The rough copies are too rough to show the way. Use more bits, or keep more candidates." : wide === 1 ? "Rough copies choose the next block, so only useful ones are read. Now read several at once." : wide > 5 ? "More blocks at once save few further trips, but many are read in vain." : "Several blocks per trip: a little more reading, but much less waiting."); };
      return listen(model, ["way", "bits", "wide", "ef", "spot"], draw);
    } };
    """
    )
    _css = BASE_CSS
    way = traitlets.Unicode("all").tag(sync=True)
    bits = traitlets.Int(5).tag(sync=True)
    wide = traitlets.Int(1).tag(sync=True)
    ef = traitlets.Int(10).tag(sync=True)
    spot = traitlets.List([400, 150]).tag(sync=True)


@app.class_definition(hide_code=True)
class Bind(anywidget.AnyWidget):
    """One vector for a scene, or one per thing."""

    _esm = (
        BASE
        + SKETCH
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 300" }), say = div("say"); box.append(svg, say); el.append(box); const CODE = [0, 16, 4, 20], NAME = ["orange circle", "orange square", "blue circle", "blue square"], ASK = [0, 3], one = v => [v < 2, v > 1, v % 2 === 0, v % 2 === 1].map(b => b ? Math.SQRT1_2 : 0), dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0), sum = vs => { const t = vs.reduce((a, b) => a.map((x, i) => x + b[i])), l = Math.sqrt(dot(t, t)); return t.map(x => x / l); };
      const draw = () => { svg.replaceChildren(); const S = model.get("scene"); svg.append(make("text", { x: 90, y: 18, "text-anchor": "middle", class: "big" }, "The search")); ASK.forEach((v, i) => svg.append(make("rect", { x: 28, y: 88 + i * 46, width: 124, height: 32, rx: 16, fill: "none", stroke: "#8a8f98" }), make("text", { x: 90, y: 109 + i * 46, "text-anchor": "middle", class: "big" }, NAME[v]))); svg.append(make("text", { x: 90, y: 131, "text-anchor": "middle" }, "and"));
        const out = [0, 1].map(k => { const own = [S[2 * k], S[2 * k + 1]], y = 34 + k * 136; svg.append(make("text", { x: 285, y: y - 10, "text-anchor": "middle", class: "big" }, `Picture ${"AB"[k]}`), make("rect", { x: 210, y, width: 150, height: 92, rx: 10, fill: "#fff", stroke: "#8a8f98" })); own.forEach((v, i) => { const g = make("g", { tabindex: 0, role: "button", style: "cursor:pointer", "aria-label": `${NAME[v]} in picture ${"AB"[k]}, click to change` }), go = () => { const c = [...S]; c[2 * k + i] = (v + 1) % 4; model.set("scene", c); model.save_changes(); }; g.append(sketch(CODE[v], 248 + i * 74, y + 46, 62)); g.addEventListener("click", go); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } }); svg.append(g); });
          const single = dot(sum(ASK.map(one)), sum(own.map(one))), many = ASK.reduce((s, q) => s + Math.max(...own.map(v => dot(one(q), one(v)))), 0) / 2; [["one vector for all", single, C.plain], ["one per thing", many, C.many]].forEach(([t, v, color], i) => svg.append(make("text", { x: 500, y: y + 32 + i * 36, "text-anchor": "end" }, t), make("rect", { x: 510, y: y + 19 + i * 36, width: 180, height: 18, rx: 3, fill: "#8a8f98", "fill-opacity": .18 }), make("rect", { x: 510, y: y + 19 + i * 36, width: 180 * v, height: 18, rx: 3, fill: color }), make("text", { x: 698, y: y + 33 + i * 36 }, v.toFixed(2)))); return [single, many]; });
        svg.append(make("text", { x: 285, y: 288, "text-anchor": "middle" }, "click a shape to change it")); const tie = Math.abs(out[0][0] - out[1][0]) < 1e-9, tie2 = Math.abs(out[0][1] - out[1][1]) < 1e-9;
        say.innerHTML = tie && !tie2 ? "<b>One vector can't tell A from B:</b> added together, both hold orange, blue, circle and square. With one vector per thing, each part of the search finds its own best match, and only one picture has both." : tie ? "<b>Both methods see a tie.</b> Change a shape, and look for a case where only the grey bars are equal." : "<b>The two pictures differ in their ingredients,</b> so even one vector can tell them apart. Swap only the colours between the two shapes to fool it."; };
      return listen(model, ["scene"], draw);
    } };
    """
    )
    _css = BASE_CSS
    scene = traitlets.List([0, 3, 2, 1]).tag(sync=True)


@app.class_definition(hide_code=True)
class Pairs(anywidget.AnyWidget):
    """Which pairs of pictures can be the top two?"""

    _esm = (
        BASE
        + SKETCH
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 320" }), say = div("say"), O = [180, 160], R = 118; const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const M = [[2, "2 numbers per picture"], [4, "4 numbers per picture"]].map(([v, t]) => [v, button(t, () => set("size", v))]), sweep = button("Try every direction", () => { if (stop) return; let k = 0; stop = loop(() => { set("ask", (model.get("ask") + 3) % 360); if (++k >= 120) { stop = null; draw(); return false; } }, 25); }); let stop = null, got = new Set(), was = 0; bar.append(...M.map(m => m[1]), sweep); const [kn, show] = knobs(model, [["n", "Pictures", 4, 16, 1, v => v]]); box.append(bar, kn, svg, say); el.append(box); const live = make("g"), hand = make("circle", { r: 10, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "Direction of the search" }); svg.append(live, hand);
      follow(svg, hand, (x, y) => set("ask", (Math.round(Math.atan2(O[1] - y, x - O[0]) * 180 / Math.PI) + 360) % 360)); arrows(hand, (dx, dy) => set("ask", (model.get("ask") + (dx + dy) * 3 + 360) % 360));
      const pick = i => { const p = model.get("pair"); if (p.includes(i)) return; set("pair", [p[1], i]); };
      const draw = () => { show(); live.replaceChildren(); const n = model.get("n"), four = model.get("size") === 4, t = Array.from({ length: n }, (_, i) => Math.PI / 2 - i * 2 * Math.PI / n), at = i => [O[0] + R * Math.cos(t[i]), O[1] - R * Math.sin(t[i])]; if (was !== n) { got = new Set(); was = n; } M.forEach(([v, b]) => b.setAttribute("aria-pressed", v === (four ? 4 : 2))); sweep.style.display = four ? "none" : ""; hand.style.display = four ? "none" : "";
        let S, [a, b] = model.get("pair").map(i => Math.min(i, n - 1)); if (a === b) a = (b + 1) % n; if (four) { const u = t[a], v = t[b], q = [Math.cos(u) + Math.cos(v), Math.sin(u) + Math.sin(v), -Math.cos(u + v) / 2, -Math.sin(u + v) / 2], l = Math.hypot(...q); S = t.map(x => (q[0] * Math.cos(x) + q[1] * Math.sin(x) + q[2] * Math.cos(2 * x) + q[3] * Math.sin(2 * x)) / l / Math.SQRT2); } else { const d = (model.get("ask") + .01) * Math.PI / 180; S = t.map(x => Math.cos(x - d)); }
        const rank = S.map((_, i) => i).sort((x, y) => S[y] - S[x]), win = rank.slice(0, 2).sort((x, y) => x - y); if (!four) got.add(win.join());
        for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const [x1, y1] = at(i), [x2, y2] = at(j), on = win[0] === i && win[1] === j, ok = four || got.has([i, j].join()); live.append(make("line", { x1, y1, x2, y2, stroke: ok ? C.good : "#8a8f98", "stroke-width": on ? 5 : ok && !four ? 3 : 1, "stroke-opacity": on ? 1 : ok ? (four ? .35 : .8) : .3 })); }
        if (!four) { const d = model.get("ask") * Math.PI / 180, x = O[0] + (R + 34) * Math.cos(d), y = O[1] - (R + 34) * Math.sin(d); arrow(live, O[0], O[1], O[0] + (R + 22) * Math.cos(d), O[1] - (R + 22) * Math.sin(d), C.now, 2.5); hand.setAttribute("cx", x); hand.setAttribute("cy", y); }
        t.forEach((_, i) => { const [x, y] = at(i), g = sketch((i % 4) * 16 + ((i + (i >> 2)) % 4) * 4, x, y, 30); if (win.includes(i)) g.append(make("rect", { x: x - 17, y: y - 17, width: 34, height: 34, rx: 6, fill: "none", stroke: C.good, "stroke-width": 3 })); if (four) { g.style.cursor = "pointer"; g.setAttribute("tabindex", 0); g.setAttribute("role", "button"); g.setAttribute("aria-label", `Picture ${i + 1}`); g.addEventListener("click", () => pick(i)); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(i); } }); } live.append(g); });
        live.append(make("text", { x: 400, y: 20, class: "big" }, "Score of each picture, best first")); const low = Math.min(...S), hgt = Math.min(24, 270 / n); rank.forEach((i, r) => { const y = 34 + r * hgt; live.append(sketch((i % 4) * 16 + ((i + (i >> 2)) % 4) * 4, 412, y + hgt / 2 - 1, hgt - 4), make("rect", { x: 432, y: y + 2, width: Math.max(1, 230 * (S[i] - low) / (S[rank[0]] - low)), height: hgt - 6, rx: 3, fill: r < 2 ? C.good : "#8a8f98", "fill-opacity": r < 2 ? 1 : .5 }), make("text", { x: 672, y: y + hgt / 2 + 3 }, S[i].toFixed(3))); });
        const all = n * (n - 1) / 2, lead = S[rank[1]] - S[rank[2]]; say.innerHTML = four ? `<b>Click any two pictures: some search returns exactly those two.</b> All ${all} pairs work. The winners lead by ${lead.toPrecision(2)}. The closest call is two pictures with one between them: among 16, they lead by only 0.002, so a little rounding would spoil the result.` : `<b>Found ${got.size} of ${all} possible pairs as top two.</b> ${got.size >= n ? `That is all there are: only the ${n} pairs of neighbours. No search can return two opposite pictures.` : "Drag the blue handle around the circle, or press the button."}`; };
      const off = listen(model, ["n", "size", "ask", "pair"], draw); return () => { if (stop) stop(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    size = traitlets.Int(2).tag(sync=True)
    n = traitlets.Int(7).tag(sync=True)
    ask = traitlets.Int(70).tag(sync=True)
    pair = traitlets.List([0, 3]).tag(sync=True)


@app.class_definition(hide_code=True)
class Whole(anywidget.AnyWidget):
    """Choose, train, cut and round your own model."""

    _esm = (
        BASE
        + SKETCH
        + LAB
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), bar2 = div("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"), set = (k, v) => { model.set(k, v); model.save_changes(); }, HEAT = [.02, .05, .1, .3, 1], SETS = { off: [16], doubling: NEST, all: ALL.slice(1, 17) };
      const tabs = (into, key, list) => list.map(([v, t]) => { const b = button(t, () => set(key, v)); into.append(b); return [v, b]; }), word = t => { const s = document.createElement("span"); s.textContent = t; return s; };
      bar.append(word("Sizes trained:")); const N = tabs(bar, "nest", [["off", "only 16"], ["doubling", "2, 4, 8, 16"], ["all", "every size"]]), [k1, s1] = knobs(model, [["pairs", "Pairs per batch", 2, 6, 1, v => 2 ** v], ["heat", "Temperature", 0, 4, 1, v => HEAT[v]], ["steps", "Steps", 200, 1200, 200, v => v]]), go = button("▶ Train this model", () => { if (busy) return; start(); }); bar2.append(word("Store with:")); const Bt = tabs(bar2, "bits", [[32, "32 bits"], [8, "8 bits"], [1, "1 bit"]]), [k2, s2] = knobs(model, [["m", "Numbers kept", 1, 16, 1, v => v]]);
      const goBar = div("bar"); goBar.append(go); box.append(k1, bar, goBar, bar2, k2, svg, say); el.append(box); let busy = null, off = () => {}, runs = [], won = false;
      const X = b => 60 + (Math.log2(b) + 3) * 70, Y = v => 285 - v * 250, start = () => { const o = { sizes: SETS[model.get("nest")], tau: HEAT[model.get("heat")], batch: 2 ** model.get("pairs") }, steps = model.get("steps"), name = `${o.batch} pairs, temperature ${o.tau}, ${steps} steps, ${{ off: "only size 16", doubling: "sizes 2, 4, 8, 16", all: "every size" }[model.get("nest")]}`; off(); busy = { at: 0, steps }; off = lab(o, steps, e => { busy = e; if (e.out) { const D = e.out, acc = {}; [32, 8, 1].forEach(b => { acc[b] = Array.from({ length: 16 }, (_, i) => score(D.P.map(z => shrink(z, i + 1, b)), D.T.map(z => shrink(z, i + 1, b)), OWN, i + 1)); }); runs = [...runs.filter(r => r.name !== name), { name, acc, nest: model.get("nest") !== "off" }].slice(-5); busy = null; } draw(); }); };
      const draw = () => { s1(); s2(); const m = model.get("m"), bits = model.get("bits"), nest = model.get("nest"); N.forEach(([v, b]) => b.setAttribute("aria-pressed", v === nest)); Bt.forEach(([v, b]) => b.setAttribute("aria-pressed", v === bits)); go.textContent = busy ? `Training… ${(100 * busy.at / busy.steps).toFixed(0)}%` : "▶ Train this model"; go.disabled = !!busy; svg.replaceChildren();
        svg.append(make("rect", { x: 60, y: Y(1), width: X(4) - 60 + 6, height: Y(.9) - Y(1), fill: C.good, "fill-opacity": .15 }), make("text", { x: 68, y: Y(.93) }, "goal: 90% right with 4 bytes or fewer")); [0, .25, .5, .75, 1].forEach(v => svg.append(make("line", { x1: 60, x2: 700, y1: Y(v), y2: Y(v), class: "grid" }), make("text", { x: 52, y: Y(v) + 4, "text-anchor": "end" }, v * 100 + "%"))); [.125, .5, 1, 2, 4, 8, 16, 32, 64].forEach(b => svg.append(make("text", { x: X(b), y: 303, "text-anchor": "middle" }, b === .125 ? "⅛" : b === .5 ? "½" : b))); svg.append(make("text", { x: 380, y: 324, "text-anchor": "middle" }, "bytes stored per picture"), make("text", { x: 60, y: 18, class: "big" }, "Pictures given the right caption"));
        runs.forEach((r, k) => { const now = k === runs.length - 1, color = r.nest ? C.nest : C.plain; [32, 8, 1].filter(b => now ? true : b === bits).forEach(b => svg.append(make("polyline", { points: path(r.acc[b].map((a, i) => [X((i + 1) * b / 8), Y(a)])), fill: "none", stroke: color, "stroke-width": now && b === bits ? 3.5 : 1.3, "stroke-opacity": now ? (b === bits ? 1 : .45) : .3 }))); if (now) [32, 8, 1].forEach(b => svg.append(make("text", { x: X(2 * b) + 6, y: Y(r.acc[b][15]) + (b === 1 ? -6 : 16), class: "halo", "text-anchor": b === 32 ? "end" : "start" }, `${b} bit${b > 1 ? "s" : ""}`))); });
        const r = runs[runs.length - 1]; if (!r) { say.textContent = "Training the first model…"; return; } const bytes = m * bits / 8, a = r.acc[bits][m - 1], ok = a >= .9 && bytes <= 4; svg.append(make("circle", { cx: X(bytes), cy: Y(a), r: 9, fill: C.now, stroke: "#fff", "stroke-width": 2 })); won ||= ok;
        say.innerHTML = `<b>${(100 * a).toFixed(0)}% right with ${bytes} ${bytes === 1 ? "byte" : "bytes"} per picture.</b> Last model trained: ${r.name}. ` + (ok ? "<b>Goal reached!</b> You combined training for short vectors with rounding." : won ? "" : a >= .9 ? "Good, but still too large. Keep fewer numbers, or fewer bits." : "Reach the green area: change the storage settings, or train a better model."); };
      start(); const end = listen(model, ["pairs", "heat", "steps", "nest", "m", "bits"], draw); return () => { off(); end(); };
    } };
    """
    )
    _css = BASE_CSS
    pairs = traitlets.Int(5).tag(sync=True)
    heat = traitlets.Int(2).tag(sync=True)
    steps = traitlets.Int(600).tag(sync=True)
    nest = traitlets.Unicode("off").tag(sync=True)
    m = traitlets.Int(4).tag(sync=True)
    bits = traitlets.Int(32).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Embedding models for pictures and text

    An **embedding** is a list of numbers that places a picture, a sentence, a sound or a video on a map, so that things with the same meaning lie close together. Here you train such a map, then make its vectors **flexible**: long when quality counts, short when speed does.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. One map,<br/>learned from pairs"] -->|"who draws<br/>the arrows?"| B["2. The<br/>encoder"]
        B -->|"how many numbers<br/>should it give?"| C["3. Matryoshka:<br/>sizes inside sizes"]
        C -->|"short ones search,<br/>long ones decide"| D["4. Cheap<br/>search"]
        C -->|"what does no<br/>size repair?"| E["5. Limits and<br/>newest ideas"]
        D --> F["Build<br/>your own"]
        E --> F
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: vectors, length and cosine": mo.md(r"""
            A **vector** is a list of numbers, or an arrow: $(3, 4)$ goes 3 right and 4 up. Its length is $|u| = \sqrt{3^2 + 4^2} = 5$. The **dot product** multiplies matching numbers and adds: $(3, 4) \cdot (1, 2) = 3 + 8 = 11$.

            The **cosine** $\frac{u \cdot v}{|u|\,|v|}$ measures only direction: 1 for the same direction, 0 for a right angle, $-1$ for opposite. If all lengths are 1, it is just the dot product.
            """),
            "Optional refresher: softmax and logarithm": mo.md(r"""
            **Softmax** turns scores into shares that add up to 100%: raise $e \approx 2.718$ to each score, then divide by the total. Scores 2 and 0 give $\frac{e^2}{e^2 + 1} = 88\%$ and 12%.

            The **natural logarithm** $\ln$ undoes $e^x$. The loss $-\ln(\text{share})$ is 0 for a share of 100% and grows as the share shrinks. Training lowers it by following its slope, the **gradient**, downhill.
            """),
            "Optional refresher: turning vectors": mo.md(r"""
            A table (matrix) $R$ can turn all vectors at once, like turning a sheet of paper with arrows on it. Every coordinate changes, but lengths and angles stay the same.

            $R^\top$ is the table with rows and columns swapped. For a turn (or a mirror image), it undoes $R$: $R^\top R = I$, where $I$ changes nothing. A dot product can be written $u \cdot v = u^\top v$.
            """),
            "Optional refresher: sound and pitch": mo.md("""
            Sound is air swinging back and forth. A microphone measures the pressure many thousand times per second, which gives a long list of numbers.

            The **pitch** is the number of swings per second, in hertz (Hz): 262 Hz is the C in the middle of a piano, and twice as many swings sound one octave higher.
            """),
            "Optional refresher: transformers and tokens": mo.md("""
            A **transformer** reads a list of **tokens**: pieces of words, or small squares cut from a picture. Each token becomes a vector, and in every layer **attention** lets tokens collect information from other tokens. Out comes one vector per token.

            A chat model writes from left to right, so each token may only look at earlier ones.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. One map, learned from pairs

    Our library holds simple pictures, each with a caption. The goal is to give every picture and its caption the same direction. First train with both rules, then try only pulling.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Circle())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    This is **contrastive learning**, the idea behind [CLIP](https://arxiv.org/abs/2103.00020): 400 million pictures with captions, 32,768 pairs at a time. In each batch, all the other captions serve as free wrong answers. Why does pushing prevent collapse, and what does it push hardest?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"p_{ij} = \frac{e^{s_{ij}/\tau}}{\sum_{k=1}^{N} e^{s_{ik}/\tau}}, \qquad L_i = -\ln p_{ii}",
                "Picture i shares 100% among N captions. s is the cosine, τ the temperature.",
            ),
            (
                r"\text{all } s \text{ equal} \;\Rightarrow\; p_{ii} = \frac{1}{N}, \quad L_i = \ln N",
                "Collapse: every caption gets the same share. That is the loss of a blind guess.",
            ),
            (
                r"L_i = -\frac{s_{ii}}{\tau} + \ln \sum_{k} e^{s_{ik}/\tau}",
                "To see the forces, write out the logarithm.",
            ),
            (
                r"\frac{\partial L_i}{\partial s_{ii}} = -\frac{1 - p_{ii}}{\tau}",
                "Slope for the right caption: negative, so training raises its score.",
            ),
            (
                r"\frac{\partial L_i}{\partial s_{ij}} = \frac{p_{ij}}{\tau} \quad (\text{wrong } j)",
                "Slope for a wrong caption: pushed down in proportion to its share.",
            ),
            (
                r"\sum_{\text{wrong } j} p_{ij} = 1 - p_{ii}",
                "All pushes together equal the pull. Look-alikes have large shares, so they are pushed hardest.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So the most useful wrong answers are the almost right ones, called **hard negatives**: a *small* orange circle next to a large one. Recipes search for them on purpose.

    [SigLIP](https://arxiv.org/abs/2303.15343) replaces the shares with a separate yes-or-no question for each cell of the grid. No cell needs the rest of its row, which makes training on many computers simpler.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. The encoder: who draws the arrows?

    In section 1 you moved the arrows by hand. A real model must compute them from pixels and words, and there are two main designs. Try the search *with both* on each.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Kinds())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    In CLIP's map, pictures and texts even fill two separate regions, a [modality gap](https://arxiv.org/abs/2203.02053), partly because the two towers start out in different places.

    ### From many outputs to one vector

    A transformer gives one output per token, but we want one vector in total. The right choice depends on what each token may see.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Mask())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Sound becomes a picture

    Pictures and words enter as a list of tokens. A sound is one long wave, so first cut it into short, overlapping slices and measure which pitches each one holds.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Sound())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [CLAP](https://arxiv.org/abs/2211.06687) is CLIP for sounds: two towers, trained on spectrograms with captions. It uses slices of 21 ms and 64 pitches, spaced roughly as we hear them.

    For speech, why not write down the words and embed the text? Because a misheard word can't be repaired later: on a spoken search test, [Gemini Embedding 2](https://arxiv.org/abs/2605.27295) scored 70.4 from transcripts and 74.0 from the sound itself.

    ### Video: which moments does the model see?

    A video is a row of pictures, far too many to read. This picture follows the rule of Qwen3-VL-Embedding: one frame per second, at most 64 frames, and at most 4,500 pieces in total.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Clip())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### What recent models chose

    | | [SigLIP 2](https://arxiv.org/abs/2502.14786) (2025) | [Qwen3-VL-Embedding](https://arxiv.org/abs/2601.04720) (Jan 2026) | [Gemini Embedding 2](https://arxiv.org/abs/2605.27295) (May 2026) | [OpenEmbed](https://arxiv.org/abs/2612.02432) (Dec 2026) |
    | :--- | :--- | :--- | :--- | :--- |
    | Design | two towers | one model, from Qwen3-VL | one model, from Gemini | one model, from Qwen3.5 |
    | Weights | 0.09 to 1 billion | 2 or 8 billion | not published | 0.8 to 9 billion |
    | Inputs | picture, text | + mixtures, video | + mixtures, video, audio | + mixtures |
    | One vector from | attention over the outputs | last output | average of outputs | a special last token |
    | Main loss | yes/no per cell | shares | shares | shares |
    | Size of the vector | fixed | up to 2048 or 4096 | up to 3072 | from 64 to full |

    ### The training recipe

    The one-model designs start from a finished chat model and train in stages. Scores are for Qwen3-VL-Embedding-2B on MMEB-V2, a test with 78 tasks.

    | Stage | Why | Score |
    | :--- | :--- | ---: |
    | 1. Contrastive training on huge, noisy data | learn the map roughly | 66.6 |
    | 2. Cleaner data with hard negatives | learn fine differences | 72.1 |
    | 3. Copy the scores of a reranker (*distillation*) | search improves, other tasks suffer | 71.5 |
    | 4. Mix the weights of stages 2 and 3 | keep both strengths | **73.2** |

    One trap: with large batches, a "wrong" caption may in fact be right. All three one-model recipes leave such cases out of the loss.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. Matryoshka: sizes inside sizes

    The encoder ends in a fixed number of outputs. Long vectors are precise, but a million vectors of 3,072 numbers fill 12 gigabytes. Can we simply cut off the end?

    Two small models now train in your browser, on drawings of 12 × 12 pixels. They differ only in the loss.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Nest())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Press *Turn all vectors* to see the reason: nothing in an ordinary loss says which numbers should come first.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"R^\top R = I",
                "R turns every vector, pictures and captions alike.",
            ),
            (
                r"(Ru) \cdot (Rv) = u^\top R^\top R\, v = u \cdot v",
                "All dot products stay the same.",
            ),
            (
                r"|Ru| = \sqrt{(Ru) \cdot (Ru)} = |u|",
                "Lengths too, so all cosines, and the whole loss of section 1, stay the same.",
            ),
            (
                r"(Ru)_1 = r_1 \cdot u, \quad r_1 = \text{any direction}",
                "But the first number becomes whatever the first row of R selects.",
            ),
            (
                r"L(\text{important first}) = L(\text{important last})",
                "The loss can't prefer an order. So an ordinary model has no reason to put meaning first.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **[Matryoshka representation learning](https://arxiv.org/abs/2205.13147)** (MRL), named after the nesting dolls, breaks the tie with one line: compute the same loss for several lengths, and add them up.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"L = \ell_2 + \ell_4 + \ell_8 + \ell_{16}",
                "ℓ₂ is the loss of section 1 on the first 2 numbers only, brought back to length 1. And so on.",
            ),
            (
                r"\begin{array}{l|cccc} \text{numbers} & 1\text{–}2 & 3\text{–}4 & 5\text{–}8 & 9\text{–}16 \\ \hline \text{appear in} & 4 \text{ losses} & 3 & 2 & 1 \end{array}",
                "The first two numbers must work alone, and also help every longer vector.",
            ),
            (
                r"R = \begin{pmatrix} R_1 & & \\ & R_2 & \\ & & \ddots \end{pmatrix} \;\Rightarrow\; L \text{ unchanged}",
                "Turns inside one block (1–2, 3–4, 5–8, 9–16) keep every short dot product, so they are still free.",
            ),
            (
                r"R \text{ mixes blocks} \;\Rightarrow\; L \text{ can change}",
                "The first 2 numbers, and so ℓ₂, become different: training now has a reason to order the blocks.",
            ),
        ],
        height=215,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The network runs only once per input, so the extra losses cost little. Lengths in between work as well, but the trained ones are the safest.

    ### Does it hold for real models?

    Each point asks: does the nearest picture in ImageNet, a collection of over a million photos, show the same kind of thing? The results are from the original paper, for a picture model with 2,048 outputs (ResNet50). *Ordinary, cut* keeps randomly chosen numbers.
    """)
    return


@app.cell(hide_code=True)
def _():
    _sizes = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]
    _names = ["Matryoshka", "own model per size", "ordinary + SVD", "ordinary, cut"]
    _rows = [
        (_names[0], [62.19, 67.91, 69.46, 70.17, 70.52, 70.62, 70.82, 70.89, 70.97]),
        (_names[1], [58.93, 66.77, 68.84, 69.41, 69.35, 69.72, 70.18, 70.34, 71.19]),
        (_names[2], [19.14, 46.02, 60.78, 67.04, 69.63, 70.67, 71.06, 71.22, 71.21]),
        (_names[3], [2.36, 12.06, 32.91, 49.91, 60.91, 65.75, 68.77, 70.41, 71.19]),
    ]
    _data = pd.DataFrame(
        [(n, s, v) for n, values in _rows for s, v in zip(_sizes, values)],
        columns=["model", "size", "right"],
    )
    _chart = (
        alt.Chart(_data)
        .mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=3)
        .encode(
            x=alt.X(
                "size:Q",
                title="numbers kept",
                scale=alt.Scale(type="log", base=2),
                axis=alt.Axis(values=_sizes, format="d"),
            ),
            y=alt.Y("right:Q", title="right answers (%)"),
            color=alt.Color(
                "model:N",
                title=None,
                sort=_names,
                scale=alt.Scale(domain=_names, range=["#a44bb3", "#8a8f98", "#c79200", "#8a8f98"]),
                legend=alt.Legend(
                    orient="bottom",
                    labelLimit=260,
                    symbolStrokeWidth=3,
                    symbolType="stroke",
                    symbolSize=500,
                ),
            ),
            strokeDash=alt.StrokeDash(
                "model:N",
                sort=_names,
                scale=alt.Scale(domain=_names, range=[[1, 0], [2, 3], [6, 4], [1, 0]]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=[
                alt.Tooltip("model:N"),
                alt.Tooltip("size:Q", title="numbers kept"),
                alt.Tooltip("right:Q", title="right (%)"),
            ],
        )
        .properties(width=560, height=280)
    )
    mo.ui.altair_chart(_chart, chart_selection=False, legend_selection=False)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    - **One nested model matches nine separate ones,** and beats them at the short end.
    - **Can't retrain?** Turn the vectors so that the directions with the most spread come first (**PCA**, or its close relative SVD). Down to medium sizes this works well; in the small models above, it even wins from 6 numbers on. Very short vectors need Matryoshka training.
    - **After cutting, make the length 1 again.** Forgetting this is a common mistake.

    **Your turn.** This function forgets it, too. Repair it, then click outside the box to test it.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def cut(vectors, m):
            # vectors is a NumPy table with one embedding per row
            short = vectors[:, :m]
            return short
        """).strip(),
        language="python",
        min_height=110,
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _table = np.random.default_rng(3).normal(size=(4, 8))
    _zero = np.vstack([_table[:1], np.zeros((1, 8))])
    _cases = [
        ("shape is right", _table),
        ("every length is 1", _table),
        ("zeros cause no error", _zero),
    ]
    try:
        with np.errstate(all="ignore"):
            _out = [
                np.asarray(o, dtype=float)
                for o in run_reader_code(editor.value, "cut", [(x.copy(), 3) for _, x in _cases])
            ]
        _lengths = [np.linalg.norm(o, axis=-1) for o in _out]
        _checks = [
            (_out[0].shape == (4, 3), f"{_out[0].shape}"),
            (
                _out[1].shape == (4, 3)
                and np.allclose(_lengths[1], 1, atol=1e-3)
                and np.allclose(
                    _out[1] * np.linalg.norm(_table[:, :3], axis=1)[:, None],
                    _table[:, :3],
                    atol=1e-2,
                ),
                "lengths " + ", ".join(f"{v:.2f}" for v in np.ravel(_lengths[1])),
            ),
            (
                bool(np.isfinite(_out[2]).all()),
                "finite" if np.isfinite(_out[2]).all() else "not finite",
            ),
        ]
        _good = all(ok for ok, _ in _checks)
        _text = (
            "**Correct: now short vectors can be compared fairly.**\n\n" if _good else ""
        ) + "\n".join(
            f"- {'✓' if ok else '✗'} {name}: {seen}"
            for (name, _), (ok, seen) in zip(_cases, _checks)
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
                "`np.linalg.norm(short, axis=1, keepdims=True)` gives the length of each row. What if a length is 0?"
            ),
            "Solution": mo.md(
                "Return `short / np.maximum(np.linalg.norm(short, axis=1, keepdims=True), 1e-9)`. Without it, a picture whose first numbers happen to be large wins too many searches."
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. Short vectors search, long ones decide

    Section 3 gave us a rough and a precise vector in one. So look at all pictures with the short one, then sort a **shortlist** with the full one. Here is the library of 640 drawings.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Funnel())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    How much work does this save? Count multiplications for $N$ pictures, full length $d$, short length $m$ and a shortlist of $K$.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{full search} = N \cdot d", "One dot product of d numbers for each picture."),
            (
                r"\text{two steps} = N \cdot m + K \cdot d",
                "Short vectors for all, full ones for the shortlist.",
            ),
            (r"\frac{N m + K d}{N d} = \frac{m}{d} + \frac{K}{N}", "Divide, and N and d cancel."),
            (
                r"\frac{16}{2048} + \frac{200}{1\,280\,000} \approx \frac{1}{125}",
                "The paper's example on ImageNet. On a real clock, with a search index, it was 14 times faster.",
            ),
        ],
        height=180,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Don't look at everything: HNSW

    The first look still touches every picture. For a billion of them, link each vector to a few neighbours instead, and *walk* towards the search. This map has 2 numbers per point, so that you can watch. The first walk ends in a dead end: repair it, or drag the blue search point.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Walk())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This is **HNSW** ([hierarchical navigable small world](https://arxiv.org/abs/1603.09320)), the most popular search graph. The few points of the upper layers work like express trains: large steps first, small ones at the end. Why does the work grow so slowly?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"P(\text{point reaches layer } l) = \frac{1}{M^{\,l}}",
                "Every point climbs one layer up with a chance of 1/M, then again, and so on.",
            ),
            (
                r"\frac{N}{M^{\,l}} = 1 \;\Rightarrow\; l = \log_M N",
                "Layers run out after about log N: how often N can be divided by M. A million and M = 16: 5 times.",
            ),
            (
                r"P(\text{more than } s \text{ steps}) \le \left(1 - \frac{1}{M}\right)^{s}",
                "We arrive at the best point of the layer above. So no step can meet another point of that layer.",
            ),
            (
                r"\text{average steps} \le \sum_{s=0}^{\infty} \left(1 - \frac{1}{M}\right)^{s} = M",
                "Each new point would be from above with chance 1/M. Such luck ends after M steps on average.",
            ),
            (
                r"\text{comparisons} \lesssim 2M \cdot M \cdot (1 + \log_M N)",
                "Links per point × steps × layers. A library M times larger costs only one more layer.",
            ),
        ],
        height=200,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The proof assumes that a walk never gets stuck. With many numbers per vector, a few links can't promise that, so HNSW is **approximate**. Here is the same code, measured on up to 64,000 random vectors in groups, with 16 numbers each.
    """)
    return


@app.cell(hide_code=True)
def _():
    _n = [1000, 4000, 16000, 64000]
    _rows = [("full search", n, n, 100.0) for n in _n]
    _rows += [
        ("HNSW", n, c, r) for n, c, r in zip(_n, [380, 483, 555, 655], [100.0, 99.9, 99.5, 98.5])
    ]
    _data = pd.DataFrame(_rows, columns=["way", "size", "compared", "found"])
    _base = alt.Chart(_data).encode(
        x=alt.X(
            "size:Q",
            title="vectors in the library",
            scale=alt.Scale(type="log", domain=[900, 140000]),
            axis=alt.Axis(values=_n, format=",d"),
        ),
        y=alt.Y(
            "compared:Q",
            title="vectors compared per search",
            scale=alt.Scale(type="log"),
            axis=alt.Axis(values=[300, 1000, 3000, 10000, 30000], format=",d"),
        ),
        color=alt.Color(
            "way:N",
            legend=None,
            scale=alt.Scale(domain=["full search", "HNSW"], range=["#8a8f98", "#2f7fe0"]),
        ),
        tooltip=[
            alt.Tooltip("way:N", title="search"),
            alt.Tooltip("size:Q", title="library", format=",d"),
            alt.Tooltip("compared:Q", format=",d"),
            alt.Tooltip("found:Q", title="of the true top 10 found (%)"),
        ],
    )
    _names = _base.transform_filter("datum.size == 64000").mark_text(
        align="left", dx=9, fontSize=13
    )
    mo.ui.altair_chart(
        (
            _base.mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=3)
            + _names.encode(text="way:N")
        ).properties(width=560, height=240),
        chart_selection=False,
        legend_selection=False,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    64 times more vectors cost only 1.7 times more comparisons, and at least 98% of the true ten best were found ($M = 16$, 40 candidates).

    | Index | Idea | Strength | Price |
    | :--- | :--- | :--- | :--- |
    | Full search | compare with everything | never wrong | work grows with the library |
    | Clusters ([IVF](https://arxiv.org/abs/2401.08281)) | sort vectors into groups, open the nearest few | hardly any extra memory | misses matches just across a border |
    | HNSW | walk a graph with layers | few comparisons | about 150 bytes of links per vector, for M = 16 |
    | [Flat graph](https://arxiv.org/abs/2412.01940) (2024) | keep only the bottom layer | as fast from 32 numbers on, and building took 38% less memory | express layers do help short vectors |
    | [DiskANN](https://proceedings.neurips.cc/paper/2019/hash/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Abstract.html) | keep a flat graph on disk | a billion vectors with 64 GB of memory | waits for the disk |

    **Both ideas combine:** let the graph find a shortlist with short vectors, then decide with the full ones. With 256 numbers of 8 bits, the links already take more than half as much memory as the vectors.

    ### Search with a filter

    *Red shoes like these, but only in size 38.* The filter knows nothing about the map, and the graph knows nothing about sizes. Compare five ways to combine them, then make the filter stricter.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Filter())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So the best method depends on how much the filter lets through. When is it better to filter first? Let a share $s$ of $N$ vectors be allowed, and ask for the best $k$.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"n \text{ candidates} \;\to\; s \cdot n \text{ allowed}",
                "On average, if the filter has nothing to do with the search.",
            ),
            (
                r"s \cdot n = k \;\Rightarrow\; n = \frac{k}{s}",
                "Filtering afterwards needs this many candidates.",
            ),
            (r"\text{filter first} = s \cdot N", "Filtering first compares every allowed vector."),
            (
                r"\frac{k}{s} = s N \;\Rightarrow\; s = \sqrt{\frac{k}{N}}",
                "Both cost the same here. For a stricter filter, filter first.",
            ),
            (
                r"\sqrt{\frac{10}{1\,000\,000}} \approx 0.3\%",
                "Ten results from a million. In practice the limit is higher: each candidate costs several comparisons.",
            ),
        ],
        height=190,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [ACORN](https://arxiv.org/abs/2403.04871) (2024) steps over blocked points in a graph with extra links, and filters first when the filter is very strict. A [study of three search systems](https://arxiv.org/abs/2602.11443) (Feb 2026) found that for strict filters, clusters beat HNSW, and that switching to a full comparison keeps results reliable.

    ### An index on disk

    A billion vectors of 1,024 numbers with 8 bits fill a terabyte: too much for memory, but not for a disk. One trip to a fast disk (SSD) takes a few hundred microseconds, thousands of times longer than one comparison, so now count **trips**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Disk())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This is the idea of [DiskANN](https://proceedings.neurips.cc/paper/2019/hash/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Abstract.html): each block holds a point's exact vector *and* its links. So the final decision with exact vectors needs no extra trip.

    | A billion vectors | Size |
    | :--- | ---: |
    | on disk: 1,024 numbers of 8 bits and 64 links each | 1,280 GB |
    | in memory: rough copies of 32 bytes each | 32 GB |

    The paper answered searches in under 5 milliseconds and found the nearest vector over 95% of the time. Waiting for the disk is still 70 to 90% of the time, says a [comparison of 2026](https://arxiv.org/abs/2602.21514); by combining newer tricks, such as storing neighbours in the same block, it handled 1.9 to 2.5 times as many searches as DiskANN.

    ### Fewer numbers, or fewer bits?

    Each number usually takes 32 bits. Rounding to 8 bits hardly hurts; one bit keeps only plus or minus. Models can train for this, too: Qwen3-VL-Embedding adds the loss of the rounded vectors.

    | A million pictures | Memory |
    | :--- | ---: |
    | 3,072 numbers of 32 bits | 12.3 GB |
    | 3,072 numbers of 8 bits | 3.1 GB |
    | 256 numbers of 8 bits | 0.26 GB |
    | 1,024 numbers of 1 bit | 0.13 GB |

    **Averages can hide damage.** In a [study of December 2026](https://arxiv.org/abs/2612.43014), one-bit vectors kept 97% of their benchmark score, yet reversed 30% of decisions that hinge on a negation, such as *with* or *without*. Sorting a shortlist again with 8-bit vectors repaired most of it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. What one vector can't hold

    Better training and more numbers help, but one vector must sum up everything. Suppose it simply adds up the things it sees:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Bind())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The tie is exact: $(\text{orange} + \text{circle}) + (\text{blue} + \text{square}) = (\text{blue} + \text{circle}) + (\text{orange} + \text{square})$. Real encoders do more than add, but models like CLIP often [ignore who has which property](https://arxiv.org/abs/2210.01936).

    Keeping one vector per token is called **late interaction** ([ColBERT](https://arxiv.org/abs/2004.12832) for text, [ColPali](https://arxiv.org/abs/2407.01449) for scanned pages). It is more precise, but needs about a thousand vectors per page.

    ### Is there a limit even for perfect training?

    Each search below should return two pictures. Can every pair be the answer to some search?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Pairs())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\text{2 numbers, length 1} \;\to\; \text{a circle}",
                "Each picture is a point. Its score, the cosine, falls as it lies further from the search direction.",
            ),
            (
                r"\text{the top two} = \text{the two nearest points}",
                "They fill an arc around the search direction with nobody else in it: they are neighbours.",
            ),
            (
                r"n \text{ pictures: only } n \text{ of } \frac{n(n-1)}{2} \text{ pairs}",
                "A circle of n points has n pairs of neighbours. For 16 pictures: 16 of 120.",
            ),
            (
                r"x(t) = \frac{1}{\sqrt 2}(\cos t, \sin t, \cos 2t, \sin 2t)",
                "Now 4 numbers. Put the picture at angle t here; the length is still 1.",
            ),
            (
                r"f(t) = -(1 - \cos(t - a))(1 - \cos(t - b))",
                "We want the pictures at a and b. This f is 0 there and negative everywhere else.",
            ),
            (
                r"\begin{aligned} f(t) = {} & \cos(t-a) + \cos(t-b) \\ & - \frac{\cos(2t-a-b)}{2} + \text{constant} \end{aligned}",
                "Multiply out. The constant, −1 − cos(a − b)/2, doesn't depend on t.",
            ),
            (
                r"f(t) = q \cdot x(t) + \text{constant}",
                "Each cosine splits: cos(t − a) = cos a cos t + sin a sin t. So f is a dot product with x(t).",
            ),
            (
                r"\text{searching with } q \text{ returns exactly } a \text{ and } b",
                "4 numbers are enough for every pair, on paper. But the lead shrinks fast as n grows.",
            ),
        ],
        height=230,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So the size sets a limit, but often not the one that bites first. On [LIMIT](https://arxiv.org/abs/2508.21038), a test built from all pairs of 46 texts, strong one-vector models found the right texts among their first 100 results less than 20% of the time. The authors blame the vector size. A [later paper](https://arxiv.org/abs/2603.29519) answers that 5 numbers would do in principle, and that the models were trained for another kind of similarity.

    ### The newest ideas

    Results are the authors' own, and their tests differ.

    | Question | Idea | Reported result |
    | :--- | :--- | :--- |
    | Should a model think before it embeds? | [Think-Then-Embed](https://arxiv.org/abs/2510.05014) (2025) writes down its reasoning first; [AntEmbed](https://arxiv.org/abs/2611.16405) (Nov 2026) can do both | AntEmbed-8B on MMEB-V2: 73.1 without, 81.5 with reasoning |
    | Isn't thinking slow? | [ReWAM](https://arxiv.org/abs/2609.15296) (Sep 2026) learns when to stop | up to 5 times the throughput |
    | Is cutting the best way to shrink? | [CSR](https://arxiv.org/abs/2503.01776) (2025) makes vectors longer but almost all zeros, on top of a finished model | on ImageNet with 16 numbers: 74.4% against 67.9% for MRL, from a stronger start model |
    | Better nesting? | [SMEC](https://arxiv.org/abs/2510.12474) (2025) shortens step by step; [MIPIC](https://arxiv.org/abs/2604.24374) (2026) lets the full vector teach the short ones | SMEC: +1.1 points over an earlier method at 256 numbers |
    | Does every search need the same numbers? | [Query-aware selection](https://arxiv.org/abs/2602.03306) (2026) predicts which numbers matter | better than using all of them |
    | Can anyone rebuild a top model? | [OpenEmbed](https://arxiv.org/abs/2612.02432) (Dec 2026) publishes data, code and weights | 81.1 on MMEB-V2's picture tasks |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Putting it together: build your own

    Every choice from this lesson is a control here. Training takes a few seconds. **Challenge:** find a model and a way to store it that is right for 90% of the drawings, with at most 4 bytes per picture.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Whole())
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Hint": mo.md(
                "4 bytes hold one number of 32 bits, or four of 8 bits. Which training makes the first four numbers good, and what do more wrong answers per batch do?"
            ),
            "Solution": mo.md(
                "Train sizes 2, 4, 8, 16 with 64 pairs per batch and 1,200 steps, then keep 4 numbers of 8 bits. Other settings work, too."
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Take it with you

    `embed.py` holds the parts for a real model: one vector from many outputs, the contrastive and the nested loss, cutting, and the two-step search.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Train": mo.md("""
    ```python
    import torch
    from embed import Embedder, nested

    # backbone(**inputs) returns one vector per token: any transformer you like.
    model = Embedder(backbone, width=2048, size=1024, how="last")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

    for texts, pictures in batches:  # row i of one belongs to row i of the other
        q = model(texts["mask"], **texts["inputs"])
        d = model(pictures["mask"], **pictures["inputs"])
        loss = nested(q, d, sizes=(64, 128, 256, 512, 1024), tau=0.05)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    ```
                    """),
                    "Losses": mo.md(f"```python\n{part('def cut', '@torch.no_grad')}\n```"),
                    "One vector": mo.md(f"```python\n{part('def pool', 'def cut')}\n```"),
                    "Search": mo.md(f"```python\n{part('@torch.no_grad', None)}\n```"),
                    "With an index": mo.md("""
    ```python
    import faiss  # the package is called faiss-cpu
    import numpy as np

    def cut(vectors, m):  # the exercise of section 3
        short = vectors[:, :m]
        return short / np.maximum(np.linalg.norm(short, axis=1, keepdims=True), 1e-9)

    # Build: a graph over short vectors. library is a float32 table, 16 = links M.
    index = faiss.IndexHNSWFlat(256, 16, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 100
    index.add(cut(library, 256))

    # Search: more candidates (ef) find more, but take longer. query has one row.
    index.hnsw.efSearch = 200
    found = index.search(cut(query, 256), 200)[1][0]
    found = found[found >= 0]

    # Decide with the full vectors.
    full = library.shape[1]
    scores = cut(library[found], full) @ cut(query, full)[0]
    best = found[np.argsort(-scores)[:10]]
    ```
                    """),
                    "Filter and disk": mo.md("""
    ```python
    import faiss
    import numpy as np

    # Filter: allowed holds the row numbers that pass. index is the graph of the last tab.
    def search_allowed(query, allowed, k=10):
        short = cut(query, 256)
        if len(allowed) < 0.1 * len(library):  # strict filter: compare all that is left
            scores = cut(library[allowed], 256) @ short[0]
            return allowed[np.argsort(-scores)[:k]]
        only = faiss.SearchParametersHNSW(sel=faiss.IDSelectorBatch(allowed), efSearch=200)
        return index.search(short, k, params=only)[1][0]

    # Disk: groups (IVF) lie in one piece, so few trips fetch them.
    groups = faiss.index_factory(256, "IVF128,Flat", faiss.METRIC_INNER_PRODUCT)
    groups.train(cut(library, 256))
    groups.add(cut(library, 256))
    faiss.write_index(groups, "library.faiss")

    on_disk = faiss.read_index("library.faiss", faiss.IO_FLAG_MMAP)  # loads only what it needs
    on_disk.nprobe = 16  # groups opened per search
    found = on_disk.search(cut(query, 256), 10)[1][0]
    ```
                    """),
                    "With a library": mo.md("""
    ```python
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer import losses

    # Train: wrap the usual contrastive loss.
    model = SentenceTransformer("your/model")
    base = losses.MultipleNegativesRankingLoss(model)
    loss = losses.MatryoshkaLoss(model, base, matryoshka_dims=[768, 256, 64])

    # Use: ask for short vectors of length 1.
    model = SentenceTransformer("your/matryoshka-model", truncate_dim=256)
    vectors = model.encode(["an orange circle"], normalize_embeddings=True)
    ```
                    """),
                }
            ),
            mo.download(EMBED.encode(), filename="embed.py", label="Download embed.py"),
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
                "All pictures and captions land on one point",
                "Search with a picture and a sentence at once",
                "Averaging a left-to-right model hides the last words",
                "Cutting the vector destroys its meaning",
                "Full vectors are too long to compare with every picture",
                "Even short vectors are too many to compare one by one",
                "Two important seconds of a long video are missed",
                "The vector mixes up which shape is blue",
                "A strict filter leaves the graph in pieces",
                "The index is larger than the memory",
            ],
            right=[
                "Shortlist with short vectors, then re-sort",
                "One vector per token",
                "Push wrong pairs apart",
                "Add up the loss for several lengths",
                "One model for all inputs",
                "One vector per clip",
                "Keep the last output",
                "Walk through a graph of neighbours",
                "Rough copies in memory, exact vectors on disk",
                "Compare only what the filter lets through",
            ],
            correct_matches={0: 2, 1: 4, 2: 6, 3: 3, 4: 0, 5: 7, 6: 5, 7: 1, 8: 9, 9: 8},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** how to change or delete vectors in an index, and how to collect billions of pairs. The small models here know only 64 captions and saw all of them in training, so their scores say nothing about large models. The [Matryoshka paper](https://arxiv.org/abs/2205.13147) and the [Qwen3-VL-Embedding report](https://arxiv.org/abs/2601.04720) are good next reads.
    """)
    return


if __name__ == "__main__":
    app.run()
