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
# title = "Making 3D models with AI: from score distillation to native 3D"
# summary = "Rebuild a toy bear from photos, grow one from an image model's guesses, watch it grow two faces, repair it, run a small trained 3D generator, then add words, paint, parts, movement and whole scenes."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(
    width="medium", app_title="Making 3D models with AI: from score distillation to native 3D"
)

with app.setup:
    import sys
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = what you set (cameras, handles), gold = the image model, green = learned from shapes, good;
    # red = trouble; grey = the rest.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { me: "#2f7fe0", gold: "#c79200", good: "#15a88a", old: "#8a8f98", bad: "#e0442e" };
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
    .pg svg text.ink2 { fill: light-dark(#1f2328, #e6e6e6); }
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
    .pg .shots { display: flex; flex-wrap: wrap; gap: 10px 12px; align-items: end; margin: 6px 0; } .pg .shots.tight { gap: 10px 8px; }
    .pg figure { margin: 0; } .pg figcaption { font-size: 12px; text-align: center; color: light-dark(#59606b, #a9b0ba); margin-top: 3px; }
    .pg canvas { border-radius: 8px; border: 1px solid #8a8f9844; background: #fff; display: block; }
    .pg canvas.turn { cursor: ew-resize; touch-action: pan-y; } .pg canvas.turn:focus { outline: 2px solid #2f7fe0; }
    .pg .pick { display: inline-flex; gap: 4px; }
    .pg .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; }
    """

    ENGINE = r"""
    // A tiny 3D lab. The world is the cube from -1 to 1, z up, and toys look along +x. Photos are S x S colours on white.
    const S = 26, N = 26, M = 30, PX = S * S * 3, TAU = 6.283185307;
    const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
    // A toy is a list of ellipsoids: centre, radii, colour.
    const bear = ({ fur = "#d99a4e", pack = "#d8433b", shape = 0, scarf = "#3f9c6d", ear = 1, head = 1, big = 1 } = {}) => { const h = head, e = [
      [[0, 0, -.38], [.36, .4, .42], fur], [[.02, 0, .3], [.34 * h, .38 * h, .34 * h], fur], [[0, .3 * h, .3 + .3 * h], [.1, .14 * ear, .14 * ear], fur], [[0, -.3 * h, .3 + .3 * h], [.1, .14 * ear, .14 * ear], fur],
      [[.31 * h, 0, .2], [.13, .17, .13], "#f6e3c3"], [[.31 * h + .11, 0, .24], [.06, .07, .05], "#2a2a2e"], [[.29 * h, .15, .4], [.07, .065, .07], "#2a2a2e"], [[.29 * h, -.15, .4], [.07, .065, .07], "#2a2a2e"],
      [[.17, 0, -.4], [.24, .27, .28], "#f6e3c3"], [[0, 0, -.02], [.34, .37, .09], scarf], [[.16, .24, -.76], [.2, .13, .13], fur], [[.16, -.24, -.76], [.2, .13, .13], fur]];
      if (shape === 0) e.push([[-.4 - .02 * big, 0, -.36], [.2 * big, .3 * big, .32 * big], pack], [[-.42 - .16 * big, 0, -.44], [.1 * big, .18 * big, .14 * big], "#f2c14e"]);
      if (shape === 1) e.push([[-.42, 0, -.62], [.14 * big, .14 * big, .14 * big], pack]);
      return e.map(([c, r, k]) => [c, r, typeof k === "string" ? hex(k) : k]); };
    // Any bear: random fur, scarf, ears, head, and something on its back that the front doesn't show.
    const hue = (h, s, v) => [0, 8, 4].map(n => { const k = (n + h * 12) % 12; return v - s * Math.min(v, 1 - v) * Math.max(-1, Math.min(k - 3, 9 - k, 1)); });
    const anyBear = R => ({ fur: hue(R.u(), .25 + .4 * R.u(), .5 + .25 * R.u()), scarf: hue(R.u(), .7, .5), pack: hue(R.u(), .75, .5), shape: R.u() < .65 ? 0 : 1, ear: .7 + .7 * R.u(), head: .85 + .3 * R.u(), big: .8 + .35 * R.u() });
    const axes = (az, el) => { const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el); return { f: [ca * ce, sa * ce, se], r: [-sa, ca, 0], u: [-ca * se, -sa * se, ce] }; }; // f points from the toy to the camera
    const LIGHT = [.25, .2, .95], shade = n => .8 + .2 * (n[0] * LIGHT[0] + n[1] * LIGHT[1] + n[2] * LIGHT[2]);
    // An exact photo of a toy, 4 rays per pixel. Light is fixed to the world, so all cameras see the same colours.
    const photo = (toy, az, el, size = S, sub = 2) => { const { f, r, u } = axes(az, el), out = new Float32Array(size * size * 3), h = 1.08;
      for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) for (let k = 0; k < sub * sub; k++) { const x = h * (2 * (i + (k % sub + .5) / sub) / size - 1), y = h * (1 - 2 * (j + (Math.floor(k / sub) + .5) / sub) / size); let best = -9, c = null, sh = 1;
        for (const [q, R, col] of toy) { let A = 0, B = 0, D = -1; const o = [0, 0, 0]; for (let a = 0; a < 3; a++) { o[a] = (r[a] * x + u[a] * y - q[a]) / R[a]; const d = f[a] / R[a]; A += d * d; B += o[a] * d; D += o[a] * o[a]; } const disc = B * B - A * D; if (disc < 0) continue; const s = (-B + Math.sqrt(disc)) / A; if (s > best) { best = s; c = col; const n = [0, 1, 2].map(a => (o[a] + s * f[a] / R[a]) / R[a]), l = Math.hypot(...n); sh = shade(n.map(v => v / l)); } }
        for (let a = 0; a < 3; a++) out[(j * size + i) * 3 + a] += (c ? c[a] * sh : 1) / (sub * sub); }
      return out; };
    // A trainable 3D grid: 4 numbers per corner (how solid, and red, green, blue).
    const sig = x => 1 / (1 + Math.exp(-x));
    const grid = (seed = 1) => { const g = new Float32Array(N * N * N * 4), R = rng(seed); for (let z = 0, p = 0; z < N; z++) for (let y = 0; y < N; y++) for (let x = 0; x < N; x++, p += 4) { const q = [x, y, z].map(v => 2 * v / (N - 1) - 1), d = Math.hypot(...q); g[p] = 2.2 - 5.5 * d + .3 * R.n(); for (let a = 1; a < 4; a++) g[p + a] = .3 * R.n(); } return { g, m: new Float32Array(g.length), v: new Float32Array(g.length), d: new Float32Array(g.length), t: 0 }; };
    const STEP = 2.7 / M, GAIN = 14, soft = x => x > 12 ? x : Math.log1p(Math.exp(x));
    // Volume rendering. Keeps what `pull` needs to send a colour change back into the grid.
    const tape = () => ({ idx: new Int32Array(S * S * M), w: new Float32Array(S * S * M * 3), a: new Float32Array(S * S * M), T: new Float32Array(S * S * M), c: new Float32Array(S * S * M * 3), s: new Float32Array(S * S * M) });
    const view = (vol, az, el, tp, size = S, out = new Float32Array(size * size * 3)) => { const { f, r, u } = axes(az, el), g = vol.g, h = 1.08, K = (N - 1) / 2, Nx = 4, Ny = 4 * N, Nz = 4 * N * N;
      for (let j = 0, px = 0; j < size; j++) for (let i = 0; i < size; i++, px++) { const x = h * (2 * (i + .5) / size - 1), y = h * (1 - 2 * (j + .5) / size); let T = 1, R = 0, G = 0, B = 0;
        for (let k = 0; k < M; k++) { const s = 1.35 - (k + .5) * STEP, X = (r[0] * x + u[0] * y + f[0] * s + 1) * K, Y = (r[1] * x + u[1] * y + f[1] * s + 1) * K, Z = (u[2] * y + f[2] * s + 1) * K, id = px * M + k; if (tp) tp.idx[id] = -1;
          if (T < .002 || X < 0 || Y < 0 || Z < 0 || X >= N - 1 || Y >= N - 1 || Z >= N - 1) { continue; } const ix = X | 0, iy = Y | 0, iz = Z | 0, a = X - ix, b = Y - iy, c = Z - iz, p = ix * Nx + iy * Ny + iz * Nz, w0 = (1 - a) * (1 - b) * (1 - c), w1 = a * (1 - b) * (1 - c), w2 = (1 - a) * b * (1 - c), w3 = a * b * (1 - c), w4 = (1 - a) * (1 - b) * c, w5 = a * (1 - b) * c, w6 = (1 - a) * b * c, w7 = a * b * c, q = Ny + Nz, at = o => g[p + o] * w0 + g[p + 4 + o] * w1 + g[p + Ny + o] * w2 + g[p + Ny + 4 + o] * w3 + g[p + Nz + o] * w4 + g[p + Nz + 4 + o] * w5 + g[p + q + o] * w6 + g[p + q + 4 + o] * w7;
          const raw = at(0); if (raw < -9) continue; const al = 1 - Math.exp(-soft(raw) * GAIN * STEP), cr = sig(at(1)), cg = sig(at(2)), cb = sig(at(3)), W = T * al; R += W * cr; G += W * cg; B += W * cb;
          if (tp) { tp.idx[id] = p; tp.w[id * 3] = a; tp.w[id * 3 + 1] = b; tp.w[id * 3 + 2] = c; tp.a[id] = al; tp.T[id] = T; tp.c[id * 3] = cr; tp.c[id * 3 + 1] = cg; tp.c[id * 3 + 2] = cb; tp.s[id] = raw; } T *= 1 - al; }
        out[px * 3] = R + T; out[px * 3 + 1] = G + T; out[px * 3 + 2] = B + T; if (tp) tp.end = 1; }
      return out; };
    // Send `e`, the wanted change per pixel colour (already a loss gradient), back to the corners.
    const pull = (vol, tp, e) => { const d = vol.d, Ny = 4 * N, Nz = 4 * N * N;
      for (let px = 0; px < S * S; px++) { const e0 = e[px * 3], e1 = e[px * 3 + 1], e2 = e[px * 3 + 2]; if (!e0 && !e1 && !e2) continue; let behind = e0 + e1 + e2; // colour of what lies behind, times e; white at the far end
        for (let k = M - 1; k >= 0; k--) { const id = px * M + k, p = tp.idx[id]; if (p < 0) continue; const al = tp.a[id], T = tp.T[id], r = tp.c[id * 3], g = tp.c[id * 3 + 1], b = tp.c[id * 3 + 2], here = e0 * r + e1 * g + e2 * b, W = T * al, gs = T * (here - behind) * (1 - al) * GAIN * STEP * sig(tp.s[id]); behind = al * here + (1 - al) * behind;
          const g1 = W * e0 * r * (1 - r), g2 = W * e1 * g * (1 - g), g3 = W * e2 * b * (1 - b), x = tp.w[id * 3], y = tp.w[id * 3 + 1], z = tp.w[id * 3 + 2];
          for (let c = 0; c < 8; c++) { let w = 1, q = p; if (c & 1) { w *= x; q += 4; } else w *= 1 - x; if (c & 2) { w *= y; q += Ny; } else w *= 1 - y; if (c & 4) { w *= z; q += Nz; } else w *= 1 - z; d[q] += w * gs; d[q + 1] += w * g1; d[q + 2] += w * g2; d[q + 3] += w * g3; } } } };
    const adam = (vol, lr = .12) => { const { g, m, v, d } = vol, t = ++vol.t, a = lr * Math.sqrt(1 - .99 ** t) / (1 - .9 ** t); for (let i = 0; i < g.length; i++) { if (!d[i] && !m[i]) continue; m[i] = .9 * m[i] + .1 * d[i]; v[i] = .99 * v[i] + .01 * d[i] * d[i]; g[i] -= a * m[i] / (Math.sqrt(v[i]) + 1e-8); } d.fill(0); };

    // The image model: an album of photos and the exact best denoiser for it. No network, so nothing is hidden.
    const DEG = Math.PI / 180, AZ = 24, ELS = [.12, .6];
    const album = toys => toys.map(t => ELS.map(e => Array.from({ length: AZ }, (_, i) => photo(t, i * TAU / AZ, e)))); // [toy][height][direction]
    const dist = (x, p, a) => { let s = 0; for (let i = 0; i < PX; i++) { const d = x[i] - a * p[i]; s += d * d; } return s; };
    const softmax = l => { const m = Math.max(...l), w = l.map(v => Math.exp(v - m)), t = w.reduce((a, b) => a + b, 0); return w.map(v => v / t); };
    let FRONT = 3.2; // how strongly the album prefers the front
    // Best guesses of the clean photos behind the noisy ones `xs`. cams: [direction, height] index pairs. told: the model knows the camera. joint: all views must show one toy.
    const clean = (alb, xs, cams, al, si, told, joint) => { const k = 1 / (2 * si * si), one = (x, [i, e], n) => alb[n][e].map((p, j) => told ? (j === i ? 0 : -1e9) : FRONT * Math.cos(j * TAU / AZ)).map((l, j) => l < -1e8 ? l : l - dist(x, alb[n][e][j], al) * k);
      const L = xs.map((x, v) => alb.map((_, n) => one(x, cams[v], n))); let votes = null; if (joint) votes = alb.map((_, n) => L.reduce((s, l) => s + Math.max(...l[n]), 0));
      return xs.map((x, v) => { const flat = (joint ? L[v].map((l, n) => l.map(q => q - Math.max(...l) + votes[n])) : L[v]).flat(), w = softmax(flat), o = new Float32Array(PX); w.forEach((q, j) => { if (q < 1e-5) return; const p = alb[Math.floor(j / AZ)][cams[v][1]][j % AZ]; for (let i = 0; i < PX; i++) o[i] += q * p[i]; }); return o; }); };
    const START = -Math.PI / 2;
    // One step of score distillation. Returns what it saw, for display.
    const distil = (vol, tp, R, alb, o) => { const f = Math.min(1, vol.t / o.steps), t = o.hi - (o.hi - o.lo) * f + .06 * (R.u() - .5), al = Math.cos(t * Math.PI / 2), si = Math.sin(t * Math.PI / 2), i0 = Math.floor(R.u() * AZ), e0 = R.u() < .6 ? 0 : 1, cams = Array.from({ length: o.views }, (_, v) => o.joint ? [(i0 + v * AZ / o.views) % AZ, e0] : [Math.floor(R.u() * AZ), R.u() < .6 ? 0 : 1]);
      const tps = cams.map((_, v) => tp[v]), xs = cams.map(([i, e], v) => view(vol, i * TAU / AZ, ELS[e], tps[v])), noise = xs.map(() => Float32Array.from({ length: PX }, () => R.n())), noisy = xs.map((x, v) => x.map((q, i) => al * q + si * noise[v][i]));
      let hat = clean(alb, noisy, cams, al, si, o.told, o.joint); if (o.other) { const u = clean(o.other, noisy, cams, al, si, o.told, false); hat = hat.map((h, v) => h.map((q, i) => u[v][i] + o.guide * (q - u[v][i]))); }
      const e = new Float32Array(PX); xs.forEach((x, v) => { for (let i = 0; i < PX; i++) e[i] = x[i] - hat[v][i]; pull(vol, tps[v], e); }); adam(vol, o.lr || .12); return { cams, xs, noisy, hat, t }; };

    // Draw the six views around the toy by denoising from pure noise, given a front photo. alone: each view chooses for itself.
    const SIDES = [0, 4, 8, 12, 16, 20];
    const drawViews = (alb, front, R, together, told = true, n = 24) => { let xs = SIDES.map(() => Float32Array.from({ length: PX }, () => R.n())), hat; const cams = SIDES.map(i => [i, 0]), film = [];
      for (let s = 0; s < n; s++) { const t = 1 - (s + .5) / n, u = Math.max(0, 1 - (s + 1.5) / n), al = Math.cos(t * TAU / 4), si = Math.sin(t * TAU / 4), a2 = Math.cos(u * TAU / 4), s2 = Math.sin(u * TAU / 4); if (told) xs[0] = front.map(p => al * p + si * R.n()); hat = clean(alb, xs, cams, al, si, told, together); film.push(hat); xs = xs.map((x, v) => x.map((q, i) => a2 * hat[v][i] + s2 * (q - al * hat[v][i]) / si)); }
      return film; };
    const build = (cams, imgs, R, steps, done) => { const vol = grid(4), tp = tape(), e = new Float32Array(PX); const go = k => { for (let q = 0; q < k && vol.t < steps; q++) { for (let j = 0; j < 2; j++) { const v = Math.floor(R.u() * cams.length), x = view(vol, ...cams[v], tp); for (let i = 0; i < PX; i++) e[i] = x[i] - imgs[v][i]; pull(vol, tp, e); } adam(vol); } return vol.t < steps; }; return { vol, go }; };

    const FOUR = [{}, { fur: "#8a6fd0", scarf: "#e0b13c", pack: "#4aa3df" }, { fur: "#c9c4ba", scarf: "#d8433b", pack: "#3f9c6d" }, { fur: "#6b8fb8", scarf: "#f0efe8", pack: "#e07b2f" }].map(bear); // four different bears
    const BACKS = [{ pack: "#d8433b" }, { pack: "#4aa3df" }, { pack: "#7d5bd0" }, { pack: "#3fae5a", shape: 1 }].map(bear); // same front, different backs
    const OTHER = [[[[0, 0, -.1], [.6, .6, .5], [.55, .55, .55]]], [[[0, 0, 0], [.35, .35, .8], [.75, .72, .7]]], [[[0, 0, -.4], [.7, .5, .3], [.45, .5, .5]], [[0, 0, .1], [.4, .4, .3], [.6, .6, .6]]]]; // photos that aren't bears
    """

    STAGE = r"""
    // Pictures on the page: small colour arrays stretched on a canvas.
    const paint = (cv, img) => { const n = Math.round(Math.sqrt(img.length / 3)); if (cv.width !== n) cv.width = cv.height = n; const d = new ImageData(n, n); for (let i = 0; i < n * n; i++) { for (let a = 0; a < 3; a++) d.data[i * 4 + a] = 255 * img[i * 3 + a]; d.data[i * 4 + 3] = 255; } cv.getContext("2d").putImageData(d, 0, 0); };
    const frame = (label, px, cls = "") => { const f = document.createElement("figure"), c = document.createElement("canvas"), t = document.createElement("figcaption"); c.style.width = c.style.height = px + "px"; if (cls) c.className = cls; c.width = c.height = 2; t.textContent = label; f.append(c, t); f.cv = c; f.cap = t; f.show = img => paint(c, img); return f; };
    // A canvas you can turn by dragging or with the arrow keys. shoot(direction, height) returns the picture.
    const turntable = (label, px, shoot, az = .6, moved = () => {}) => { const f = frame(label, px, "turn"), c = f.cv; let x0 = null; f.az = az; f.draw = () => f.show(shoot(f.az, .3)); c.tabIndex = 0; c.setAttribute("role", "img"); c.setAttribute("aria-label", label + ". Drag or use the arrow keys to turn it."); const by = d => { f.az += d; f.draw(); moved(f.az); };
      c.addEventListener("pointerdown", e => { x0 = e.clientX; c.setPointerCapture(e.pointerId); }); c.addEventListener("pointermove", e => { if (x0 === null) return; const d = e.clientX - x0; x0 = e.clientX; by(-d / 45); }); ["pointerup", "pointercancel"].forEach(n => c.addEventListener(n, () => { x0 = null; })); arrows(c, (dx, dy) => by(-.25 * (dx || dy))); return f; };
    // Do the first run only when the reader gets here.
    const onSee = (el, act) => { const o = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { o.disconnect(); act(); } }, { rootMargin: "0px" }); o.observe(el); return () => o.disconnect(); };
    const row = (...kids) => { const r = div("shots"); r.append(...kids); return r; };
    const toggle = (model, key, names) => { const g = document.createElement("span"); g.className = "pick"; const bs = names.map(([v, n]) => { const b = button(n, () => { model.set(key, v); model.save_changes(); }); g.append(b); return [v, b]; }); return [g, () => bs.forEach(([v, b]) => b.setAttribute("aria-pressed", model.get(key) === v))]; };
    """

    WORLD = r"""
    // Exact pictures of toys made of ellipsoids, with every hit along a ray. ray(x, y) gives start and direction; hit(k, p, n, d) gives a colour, or null to look through.
    const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], unit = a => { const l = Math.hypot(...a); return a.map(v => v / l); };
    const trace = (toy, ray, hit, miss, size, sub = 2) => { const out = new Float32Array(size * size * 3), hs = [];
      for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) for (let s = 0; s < sub * sub; s++) { const [o, d] = ray(2 * (i + (s % sub + .5) / sub) / size - 1, 1 - 2 * (j + (Math.floor(s / sub) + .5) / sub) / size); hs.length = 0;
        for (let k = 0; k < toy.length; k++) { const [q, R] = toy[k]; let A = 0, B = 0, D = -1; for (let a = 0; a < 3; a++) { const u = (o[a] - q[a]) / R[a], v = d[a] / R[a]; A += v * v; B += u * v; D += u * u; } const z = B * B - A * D; if (z <= 0) continue; const w = Math.sqrt(z); if (-B - w > 0) hs.push([(-B - w) / A, k]); if (-B + w > 0) hs.push([(-B + w) / A, k]); }
        hs.sort((a, b) => a[0] - b[0]); let c = null; for (const [t, k] of hs) { const p = [0, 1, 2].map(a => o[a] + t * d[a]), [q, R] = toy[k]; c = hit(k, p, unit([0, 1, 2].map(a => (p[a] - q[a]) / R[a] / R[a])), d); if (c) break; }
        c = c || miss(o, d); const at = (j * size + i) * 3; for (let a = 0; a < 3; a++) out[at + a] += c[a] / (sub * sub); }
      return out; };
    const WHITE = () => [1, 1, 1];
    const flat = (az, el, h = 1.08) => { const { f, r, u } = axes(az, el), d = f.map(v => -v); return (x, y) => [[0, 1, 2].map(a => 4 * f[a] + h * (x * r[a] + y * u[a])), d]; }; // far camera: parallel rays
    // Words: four colours, 16 bears.
    const HUES = [["red", "#d8433b"], ["blue", "#3f86d8"], ["green", "#3fae5a"], ["yellow", "#e6bd3a"]];
    const softly = (l, sharp) => { const m = Math.max(...l), w = l.map(v => Math.exp(sharp * (v - m))), t = w.reduce((a, b) => a + b, 0); return w.map(v => v / t); };
    // How well each bear (fur i, pack j) fits the prompt. As a heap, only the number of times each word occurs counts.
    const fits = (fur, pack, heap) => softly(Array.from({ length: 16 }, (_, k) => { const i = k >> 2, j = k & 3; if (!heap) return ((i === fur) + (j === pack)) / 2; const a = [0, 0, 0, 0], b = [0, 0, 0, 0]; a[fur]++; a[pack]++; b[i]++; b[j]++; let s = 0; a.forEach((v, n) => { s += v * b[n]; }); return s / Math.hypot(...a) / Math.hypot(...b); }), 14);
    // Materials: a simple surface model with paint, metal and roughness.
    const lampAt = a => unit([Math.cos(a), Math.sin(a), .75]);
    const surface = (base, metal, rough, n, eye, lamp) => { const nl = Math.max(0, dot3(n, lamp)), ne = 2 * dot3(n, eye), r = n.map((v, a) => ne * v - eye[a]), sky = .25 + .75 / (1 + Math.exp(-r[2] * (1.5 + 9 * (1 - rough)))), sharp = 2 / (rough ** 4 + .004), spot = Math.max(0, dot3(r, lamp)) ** sharp * (.15 + .9 * (1 - rough) ** 2) * (nl > 0 ? 1 : 0) * 1.6; return base.map(c => { const F = .04 * (1 - metal) + c * metal; return Math.min(1, c * (1 - metal) * (.3 + .75 * nl) + F * (sky * 1.05 + 5 * spot * (metal ? .35 : 1.6))); }); };
    // Parts: which group each ellipsoid of bear() belongs to: 0 head, 1 body, 2 scarf, 3 backpack.
    const GROUP = [1, 0, 0, 0, 0, 0, 0, 0, 1, 2, 1, 1, 3, 3], AWAY = [[0, 0, .5], [0, 0, -.42], [0, 0, 0], [-.75, 0, 0]], INNER = [.42, .4, .44];
    const within = (e, p, m = 1) => { let s = 0; for (let a = 0; a < 3; a++) s += ((p[a] - e[0][a]) / e[1][a]) ** 2; return s < m; };
    const apart = (toy, gap, whole, az, el, size) => { const moved = toy.map(([q, R, c], k) => [q.map((v, a) => v + gap * AWAY[GROUP[k]][a]), R, c]);
      return trace(moved, flat(az, el, 1.08 + .45 * gap), (k, p, n, d) => { const g = GROUP[k], home = p.map((v, a) => v - gap * AWAY[g][a]); for (let j = 0; j < toy.length; j++) if (j !== k && GROUP[j] === g && within(toy[j], home, .998)) return null; if (!whole) for (let j = 0; j < toy.length; j++) if (GROUP[j] !== g && within(toy[j], home, .998)) return null; const inside = dot3(n, d) > 0; return inside ? INNER : toy[k][2].map(v => v * shade(n)); }, WHITE, size); };
    // Scenes: a camera at height EYE above the floor looks at three bears. Growing a bear about the camera by k moves it k times as far and makes it k times as big.
    const EYE = 2.2, SPOTS = [[4.2, 1.15, .75], [5.6, -.5, 1], [8.2, 1.2, 1.35]], CREW = [{}, { fur: "#8a6fd0", scarf: "#e0b13c", pack: "#4aa3df" }, { fur: "#8d9aa6", scarf: "#d8433b", pack: "#3f9c6d" }];
    const placed = (i, k) => { const [x, y, s] = SPOTS[i], at = [k * x, k * y, EYE + k * (.89 * s - EYE)]; return { at, s: k * s, foot: EYE * (1 - k) }; };
    const crowd = ks => CREW.flatMap((o, i) => { const { at, s } = placed(i, ks[i]); return bear(o).map(([q, R, c]) => [[at[0] - s * q[0], at[1] - s * q[1], at[2] + s * q[2]], R.map(v => v * s), c]); });
    const lens = (o, to, zoom) => { const f = unit(to.map((v, a) => v - o[a])), r = unit([f[1], -f[0], 0]), u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]]; return (x, y) => [o, unit([0, 1, 2].map(a => f[a] + zoom * (x * r[a] + y * u[a])))]; };
    const floor = (o, d) => { if (d[2] >= -1e-6) return [.93, .96, 1]; const t = -o[2] / d[2], x = o[0] + t * d[0], y = o[1] + t * d[1], v = (Math.floor(x) + Math.floor(y)) & 1 ? .8 : .88, h = Math.min(1, t / 40); return [v * (1 - h) + .93 * h, (v - .02) * (1 - h) + .96 * h, (v - .06) * (1 - h) + h]; };
    const snap = (ks, ray, size, cut) => { const toy = crowd(ks); return trace(toy, ray, (k, p, n) => cut && p[2] < 0 ? null : toy[k][2].map(v => v * shade(n)), floor, size); }; // cut: the floor hides what is below it
    """

    SKIN = r"""
    // A bear's outline with one arm beside the belly. Every point follows two bones: the body, which stays, and the arm, which turns at the shoulder.
    const SHOULDER = [268, 104], ELBOW = [306, 214], line2 = (p, a, b) => { const d = [b[0] - a[0], b[1] - a[1]], t = clamp(((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / (d[0] ** 2 + d[1] ** 2), 0, 1); return Math.hypot(p[0] - a[0] - t * d[0], p[1] - a[1] - t * d[1]); };
    const OUTLINE = (() => { const arc = (cx, cy, rx, ry, a, b, n) => Array.from({ length: n + 1 }, (_, i) => { const t = (a + (b - a) * i / n) * Math.PI / 180; return [cx + rx * Math.cos(t), cy + ry * Math.sin(t)]; }), key = [...arc(200, 172, 82, 84, 200, 298, 8), [262, 92], ...arc(270, 102, 14, 14, -70, -18, 3), ...arc(307, 212, 14, 15, -18, 160, 8), [272, 138], ...arc(200, 172, 82, 84, -14, 200, 22)], out = []; key.forEach((p, i) => { const q = key[(i + 1) % key.length], n = Math.max(1, Math.round(Math.hypot(q[0] - p[0], q[1] - p[1]) / 4)); for (let k = 0; k < n; k++) out.push([p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n]); }); return out; })();
    // How much each point follows the arm. near: whichever bone is closer. Otherwise: how far along the arm you get by walking on the skin.
    const CUT = (() => { const near = q => OUTLINE.reduce((b, p, i) => Math.hypot(p[0] - q[0], p[1] - q[1]) < Math.hypot(OUTLINE[b][0] - q[0], OUTLINE[b][1] - q[1]) ? i : b, 0); return [near([262, 92]), near([272, 138])]; })();
    const follows = near => OUTLINE.map((p, i) => { if (near) { const a = line2(p, SHOULDER, ELBOW), b = Math.max(0, line2(p, [200, 120], [200, 225]) - 34); return 1 / (1 + (a / (b + .01)) ** 4); } const [a, b] = CUT; if (i <= a || i >= b) return 0; const walk = Math.min(i - a, b - i) * 4; return clamp(walk / 26, 0, 1); });
    const bend = (deg, w) => { const t = -deg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t); return OUTLINE.map((p, i) => { const x = p[0] - SHOULDER[0], y = p[1] - SHOULDER[1], q = [SHOULDER[0] + c * x - s * y, SHOULDER[1] + s * x + c * y]; return [0, 1].map(a => (1 - w[i]) * p[a] + w[i] * q[a]); }); };
    """

    COUNTS = r"""
    const COUNT = {8:106,12:228,16:422,24:1008,32:1786,48:4136,64:7318}; // cells of the bear that touch its surface
    """

    GENS = r"""
    // The timeline. y: when the paper appeared; lane: 0 learn whole shapes, 1 optimise one shape, 2 draw views first, 3 paint, parts, motion and scenes.
    const A = "https://arxiv.org/abs/", GENS = [
      { n: "3D-GAN", y: 2016.8, lane: 0, row: 0, url: A + "1610.07584", what: "One network turns 200 random numbers into a 64 × 64 × 64 block of cells; a second one judges them.", better: "Convincing new shapes from pure chance.", open: "Coarse, no colour, one kind of object at a time, and blocks grow with the cube of their size.", time: "one pass through a network" },
      { n: "NeRF", y: 2020.2, lane: 1, row: 0, url: A + "2003.08934", what: "Fits one scene to its photos by rendering it in a way that can be improved step by step (section 1).", better: "Real scenes from ordinary photos, with no 3D data.", open: "Not a generator: it needs many photos of the real thing.", time: "long fitting for every scene" },
      { n: "EG3D", y: 2021.95, lane: 0, row: 1, from: ["3D-GAN", "NeRF"], url: A + "2112.07945", what: "A generator that draws three crossed feature pictures, renders them, and learns from photos alone.", better: "No 3D data, sharp faces and cats.", open: "One category at a time.", time: "real time" },
      { n: "Dream Fields", y: 2021.9, lane: 1, row: 1, from: ["NeRF"], url: A + "2112.01455", what: "Fits a NeRF so that its pictures score well with CLIP, a network that rates how well a picture matches a text.", better: "Text to 3D without any 3D data.", open: "A score says “more like a chair”, not what the chair looks like, so details are odd.", time: "long fitting for every object" },
      { n: "DreamFusion", y: 2022.75, lane: 1, row: 0, from: ["NeRF", "Dream Fields"], url: A + "2209.14988", what: "Score distillation: an image model cleans up noisy pictures of the shape, and the shape follows (section 2).", better: "A whole picture as target instead of one score.", open: "Many faces, loud colours, little variety, coarse detail.", time: "about 1.5 hours (4 TPU chips)" },
      { n: "Magic3D", y: 2022.9, lane: 1, row: 2, from: ["DreamFusion"], url: A + "2211.10440", what: "First a coarse shape with a low-resolution image model, then a triangle mesh with a high-resolution one.", better: "Finer detail, twice as fast.", open: "Same habits as score distillation.", time: "40 minutes" },
      { n: "Point·E", y: 2022.97, lane: 0, row: 0, from: ["DreamFusion"], url: A + "2212.08751", what: "Text to one picture, then a diffusion model turns the picture into 4,096 coloured points.", better: "Minutes instead of hours, on one GPU.", open: "Its authors say quality falls short of the slow methods.", time: "1–2 minutes" },
      { n: "VecSet", y: 2023.08, lane: 0, row: 1, from: ["EG3D"], url: A + "2301.11445", what: "Squeezes any shape into a set of number lists, and runs diffusion on those lists.", better: "Smooth shapes without a grid. CLAY, TripoSG and Hunyuan3D build on it.", open: "Geometry only; needed far more data to shine.", time: "one sampling run" },
      { n: "Zero-1-to-3", y: 2023.22, lane: 2, row: 0, from: ["DreamFusion"], url: A + "2303.11328", what: "Retrains an image model on renders of 800,000 objects to answer: how does this look from over there?", better: "The model finally knows the camera, so fewer extra faces.", open: "Each new view is drawn alone, so views disagree.", time: "seconds per view" },
      { n: "ProlificDreamer", y: 2023.4, lane: 1, row: 1, from: ["DreamFusion"], url: A + "2305.16213", what: "Variational score distillation: subtract what your own renders already look like (section 3).", better: "Varied and detailed at normal guidance: 7.5, not 100.", open: "Even slower; the many-faces problem stays.", time: "several hours per shape" },
      { n: "MVDream", y: 2023.66, lane: 2, row: 1, from: ["Zero-1-to-3", "DreamFusion"], url: A + "2308.16512", what: "Draws four views at once, and each view can look at the others (section 4).", better: "Views agree on one object.", open: "Views are still pictures; something must build the shape.", time: "still fitted by score distillation" },
      { n: "DreamGaussian", y: 2023.74, lane: 1, row: 2, from: ["DreamFusion"], url: A + "2309.16653", what: "Score distillation on a cloud of soft blobs (Gaussian splats) instead of a NeRF, then a mesh.", better: "About ten times faster.", open: "Softer detail; same habits.", time: "2 minutes" },
      { n: "LRM", y: 2023.86, lane: 2, row: 2, from: ["EG3D"], url: A + "2311.04400", what: "One big network (500 million numbers) looks at a photo and outputs the 3D shape directly.", better: "No fitting at all.", open: "It must give one answer, so hidden sides come out blurry.", time: "5 seconds" },
      { n: "MeshGPT", y: 2023.9, lane: 0, row: 0, from: ["3D-GAN"], url: A + "2311.15475", what: "Writes a mesh triangle by triangle, as a language model writes words.", better: "Clean, compact triangles like an artist's.", open: "Slow, and early mistakes spread.", time: "grows with the number of triangles" },
      { n: "InstantMesh", y: 2024.28, lane: 2, row: 0, from: ["LRM", "MVDream"], url: A + "2404.07191", what: "Six views from an image model, then a network that turns them into a mesh.", better: "Imagination from one half, speed from the other.", open: "Small disagreements between views smear detail.", time: "10 seconds" },
      { n: "CLAY", y: 2024.47, lane: 0, row: 1, from: ["VecSet"], url: A + "2406.13897", what: "VecSet scaled up to 1.5 billion numbers and a large cleaned collection of 3D models.", better: "Crisp shapes; materials painted separately.", open: "Shape and colour are made by two separate systems.", time: "one sampling run" },
      { n: "TRELLIS", y: 2024.92, lane: 0, row: 0, from: ["CLAY"], url: A + "2412.01506", what: "First which cells the surface touches, then a small code for each of them (section 5).", better: "Shape and colour in one code; can become a mesh, blobs or a NeRF.", open: "Codes are learned from pictures, so insides are hard to capture.", time: "about 10 seconds" },
      { n: "Hunyuan3D", y: 2025.06, lane: 0, row: 1, from: ["CLAY"], url: A + "2501.12202", what: "A shape model in the VecSet line plus a separate painter that draws matching views.", better: "Open, strong and widely used.", open: "Paint has to be stuck on afterwards.", time: "one run per stage" },
      { n: "TRELLIS.2", y: 2025.96, lane: 0, row: 0, from: ["TRELLIS"], url: A + "2512.14692", what: "Stores where the surface crosses the grid, plus materials, learned directly from 3D files.", better: "Open sheets, insides, metal and glass; 1024³ in about 9,600 codes.", open: "Dense meshes that artists would still redraw.", time: "3 seconds at 512³, 60 at 1536³" },
      { n: "Meshy T2", y: 2026.57, lane: 0, row: 2, from: ["MeshGPT", "TRELLIS.2"], url: A + "2607.28675", what: "Flow matching with one code per mesh corner, then all edges and faces at once.", better: "Artist-like meshes without writing them one by one; you choose the size.", open: "Results are its makers' own; very new.", time: "about 6 seconds" },
      { n: "Direct3D-V3", y: 2026.9, lane: 0, row: 1, from: ["TRELLIS.2"], url: A + "2611.26511", what: "Drops the compressed codes and removes noise from the cells themselves.", better: "Nothing is lost in squeezing.", open: "Geometry only; very new.", time: "not compared here" },
      { n: "TEXTure", y: 2023.09, lane: 3, row: 0, from: ["DreamFusion"], url: A + "2302.01721", what: "Paints a finished shape with an image model, one view at a time (section 7).", better: "Any shape can be painted from a text.", open: "Light is painted in, and seams can show.", time: "minutes per shape" },
      { n: "MAV3D", y: 2023.07, lane: 3, row: 1, from: ["DreamFusion"], url: A + "2301.11280", what: "Score distillation with a video model, on a shape that may change over time (section 9).", better: "The first moving 3D scenes from text.", open: "Slow, and it has the habits of score distillation.", time: "long fitting for every scene" },
      { n: "Text2Room", y: 2023.22, lane: 3, row: 2, from: ["NeRF"], url: A + "2303.11989", what: "Draws a picture, guesses its depth, steps sideways, fills the gaps, repeats (section 10).", better: "Whole rooms from an image model alone.", open: "One big mesh, and small errors add up along the way.", time: "long: picture after picture" },
      { n: "CAT3D", y: 2024.37, lane: 3, row: 0, from: ["MVDream"], url: A + "2405.10314", what: "Draws many matching views of a whole scene, then fits a shape to them.", better: "Scenes, not just objects, as quickly as a minute.", open: "The result can be looked at, not taken apart.", time: "from 1 minute" },
      { n: "L4GM", y: 2024.45, lane: 3, row: 1, from: ["LRM"], url: A + "2406.10324", what: "A network looks at a video and outputs coloured blobs for every frame.", better: "No fitting: motion in one pass.", open: "Blobs per frame, not a skeleton you can pose.", time: "1 second" },
      { n: "MIDI", y: 2024.93, lane: 3, row: 0, from: ["CLAY"], url: A + "2412.03558", what: "Generates all objects of a photo at the same time, and lets them look at each other (section 10).", better: "Separate objects that fit together.", open: "Little scene data to learn from.", time: "one sampling run" },
      { n: "UniRig", y: 2025.29, lane: 3, row: 1, from: ["MeshGPT"], url: A + "2504.12451", what: "Writes a skeleton like a sentence, then says which point follows which bone (section 9).", better: "Animals and odd creatures, not only people.", open: "Needs a clean model to start from.", time: "1 to 5 seconds" },
      { n: "HunyuanWorld", y: 2025.57, lane: 3, row: 2, from: ["Hunyuan3D"], url: A + "2507.21809", what: "Draws a picture all around you, splits it into layers, and gives them depth.", better: "A world to look around in, with separate objects.", open: "Places far from the start need an extra video model.", time: "one run per stage" },
      { n: "SAM 3D", y: 2025.89, lane: 3, row: 0, from: ["TRELLIS"], url: A + "2511.16624", what: "Any object in an ordinary photo becomes a shape with its place in the room (section 10).", better: "Copes with clutter and half-hidden things; people taught it by picking the best of several tries.", open: "Objects are found one at a time.", time: "not compared here" },
      { n: "KaiNinja", y: 2026.7, lane: 3, row: 1, from: ["TRELLIS.2"], url: A + "2609.15659", what: "Gives a generator two grids, so that touching parts don't merge (section 8).", better: "Whole, separate parts at the speed of TRELLIS.2.", open: "Very new; results are its makers' own.", time: "about as TRELLIS.2" },
      { n: "Ani4D", y: 2026.94, lane: 3, row: 0, from: ["UniRig"], url: A + "2612.06393", what: "Reads the pose of a skeleton from every video frame, then moves one fixed model with it.", better: "Rigid parts stay rigid, and artists can edit the motion.", open: "Very new; needs a usable skeleton.", time: "not compared here" } ];
    """

    WEIGHTS = """
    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
    """
    NATIVE = r"""
    const NET = {"meta":[["shape",72,29,0.011956317350268364],["shape",72,72,0.013532968237996101],["shape",1,72,0.00424470379948616],["colour",80,41,0.01526686828583479],["colour",80,80,0.017720075324177742],["colour",3,80,0.005553670693188906],["look_s",32,508,0.006148406304419041],["flow_s",160,47,0.00862827803939581],["flow_s",160,160,0.009683871641755104],["flow_s",160,160,0.009461869485676289],["flow_s",8,160,0.0024078197311609983],["look_c",32,508,0.004730737768113613],["flow_c",160,59,0.005216204095631838],["flow_c",160,160,0.008440774865448475],["flow_c",160,160,0.011184889823198318],["flow_c",12,160,0.004461753647774458]],"m":[-0.467532753944397,-0.21661509573459625,2.8417422771453857,-1.5086032152175903,-1.312304139137268,1.7671012878417969,1.0463358163833618,-0.317462295293808,-0.9972009062767029,1.1677459478378296,-0.20457594096660614,-1.339102029800415,0.31423452496528625,-0.0621873214840889,-1.8973830938339233,-0.48161038756370544,-0.02769705280661583,-0.16169749200344086,-0.14068908989429474,-0.1613112837076187],"sd":[0.5324515104293823,0.8827188611030579,0.30502045154571533,0.5163400173187256,1.0249642133712769,0.6577862501144409,0.5646491646766663,1.3422120809555054,1.1242308616638184,0.8700805902481079,1.0244343280792236,1.033370852470398,1.1376144886016846,1.2513344287872314,1.0077564716339111,0.838498055934906,1.0559747219085693,0.9159225225448608,0.7544416189193726,0.7013272047042847], "blob": "WEIGHTS" };
    // The trained generator: two flow networks (shape codes, colour codes) and two decoders, about 0.2 million numbers.
    const NATIVE = (() => { const raw = Uint8Array.from(atob(NET.blob), c => c.charCodeAt(0)), nets = {}; let o = 0; for (const [name, r, c, s] of NET.meta) { const w = new Float32Array(r * c); for (let i = 0; i < r * c; i++) w[i] = (raw[o + i] << 24 >> 24) * s; o += r * c; const b = new Float32Array(raw.slice(o, o + 4 * r).buffer); o += 4 * r; (nets[name] ||= []).push([w, b, r, c]); }
      const run = (L, x) => { L.forEach(([w, b, r, c], k) => { const y = new Float32Array(r); for (let i = 0; i < r; i++) { let s = b[i]; for (let j = 0, p = i * c; j < c; j++) s += w[p + j] * x[j]; y[i] = k < L.length - 1 ? s / (1 + Math.exp(-s)) : s; } x = y; }); return x; };
      const pe = p => { const o = [...p]; for (const f of [Math.sin, Math.cos]) for (const v of p) for (const k of [1, 2, 4]) o.push(f(v * k * Math.PI)); return o; }, real = (z, k) => z.map((v, i) => v * NET.sd[k + i] + NET.m[k + i]), zs = 8, zc = 12, at = i => 2 * i / (N - 1) - 1;
      const speed = (k, z, photo, shape, t) => { const h = run(nets["look_" + k], photo ? [...Array.from(photo, v => 1 - v), 1] : new Float32Array(508)).map(Math.tanh), te = [t, ...[3, 6, 12].map(f => Math.sin(t * f)), ...[3, 6, 12].map(f => Math.cos(t * f))]; return run(nets["flow_" + k], [...z, ...te, ...h, ...(shape || [])]); };
      return { zs, zc, photos: 12, run, pe, speed, sdf: (p, z) => run(nets.shape, [...pe(p), ...z])[0], rgb: (p, z) => run(nets.colour, [...pe(p), ...z]), photo: i => { const R = rng(1234); let b; for (let k = 0; k <= i; k++) b = anyBear(R); return photo(bear(b), 0, .12, 13, 2); },
        flow: (k, z, photo, shape, t, dt) => { const v = speed(k, z, photo, shape, t); for (let i = 0; i < z.length; i++) z[i] += dt * v[i]; },
        // Coarse corners first; every corner only in cells near the surface.
        solid(z0, vol, grey) { const z = real(z0, 0), n = N, C = 13, id = (x, y, w) => x + n * (y + n * w), v = new Float32Array(n ** 3).fill(NaN), ask = (x, y, w) => { const i = id(x, y, w); if (isNaN(v[i])) { v[i] = 6 * this.sdf([at(x), at(y), at(w)], z); used++; } return v[i]; }, c = i => Math.min(n - 1, 2 * i); let used = 0;
          for (let w = 0; w <= C; w++) for (let y = 0; y <= C; y++) for (let x = 0; x <= C; x++) ask(c(x), c(y), c(w)); const near = []; for (let w = 0; w < C; w++) for (let y = 0; y < C; y++) for (let x = 0; x < C; x++) { let lo = 9, hi = -9; for (let k = 0; k < 8; k++) { const q = v[id(c(x + (k & 1)), c(y + (k >> 1 & 1)), c(w + (k >> 2)))]; lo = Math.min(lo, q); hi = Math.max(hi, q); } if (lo < 1.5 && hi > -1.5) near.push([x, y, w]); }
          near.forEach(([x, y, w]) => { for (let a = 0; a < 27; a++) ask(Math.min(n - 1, 2 * x + a % 3), Math.min(n - 1, 2 * y + Math.floor(a / 3) % 3), Math.min(n - 1, 2 * w + Math.floor(a / 9))); }); this.near = [];
          for (let w = 0; w < n; w++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const i = id(x, y, w); if (isNaN(v[i])) v[i] = v[id(x - x % 2, y - y % 2, w - w % 2)] > 0 ? 6 : -10; }
          for (let w = 0; w < n; w++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const i = id(x, y, w), q = clamp(1.4 * v[i], -10, 8), g = [x > 0 && x < n - 1 ? v[i - 1] - v[i + 1] : 0, y > 0 && y < n - 1 ? v[i - n] - v[i + n] : 0, w > 0 && w < n - 1 ? v[i - n * n] - v[i + n * n] : 0], l = Math.hypot(...g) || 1, s = .52 + .3 * (g[0] * LIGHT[0] + g[1] * LIGHT[1] + g[2] * LIGHT[2]) / l; vol.g[i * 4] = q; if (q > -5) this.near.push([i, x, y, w]); if (grey) { grey.g[i * 4] = q; for (let a = 1; a < 4; a++) grey.g[i * 4 + a] = Math.log(s / (1 - s)); } } return [used, n ** 3]; },
        colour(z0, z1, vol) { const z = [...real(z0, 0), ...real(z1, zs)]; for (const [i, x, y, w] of this.near) { const c = this.rgb([at(x), at(y), at(w)], z); for (let a = 0; a < 3; a++) vol.g[i * 4 + 1 + a] = c[a]; } } }; })();
    """.replace("WEIGHTS", "".join(WEIGHTS.split()))

    CODE = r'''
    """Grow small 3D bears with an image model: photo fitting, score distillation (SDS) and its variational form (VSD).

        python tiny3d.py fit      rebuild a bear from 8 photos
        python tiny3d.py sds      grow bears by score distillation, camera unknown and known
        python tiny3d.py vsd      grow four bears that keep apart

    Needs PyTorch. The "image model" is an album of photos with the exact best denoiser for it, so there is nothing to download.
    """

    import math
    import sys

    import torch
    import torch.nn.functional as F

    SIZE, GRID, SAMPLES = 26, 26, 30
    DIRECTIONS = torch.arange(24) * 2 * math.pi / 24
    HEIGHT = 0.12


    def camera(azimuth, height):
        """Three unit vectors: from the toy to the camera, to the right, and up."""
        a, h = float(azimuth), float(height)
        toward = torch.tensor([math.cos(a) * math.cos(h), math.sin(a) * math.cos(h), math.sin(h)])
        right = torch.tensor([-math.sin(a), math.cos(a), 0.0])
        up = torch.tensor([-math.cos(a) * math.sin(h), -math.sin(a) * math.sin(h), math.cos(h)])
        return toward, right, up


    def pixels(right, up, size=SIZE):
        line = 1.08 * (2 * (torch.arange(size) + 0.5) / size - 1)
        y, x = torch.meshgrid(-line, line, indexing="ij")
        return x[..., None] * right + y[..., None] * up


    # ---- the shape: a grid that can be rendered and improved


    def new_shape(seed):
        noise = torch.Generator().manual_seed(seed)
        line = torch.linspace(-1, 1, GRID)
        z, y, x = torch.meshgrid(line, line, line, indexing="ij")
        grid = 0.3 * torch.randn(4, GRID, GRID, GRID, generator=noise)
        grid[0] += 2.2 - 5.5 * torch.sqrt(x**2 + y**2 + z**2)  # a soft ball to start from
        return grid.requires_grad_()


    def render(shape, azimuth, height=HEIGHT):
        """Volume rendering: walk along each ray and let every sample take its share of the light."""
        toward, right, up = camera(azimuth, height)
        step = 2.7 / SAMPLES
        depth = 1.35 - (torch.arange(SAMPLES) + 0.5) * step
        points = pixels(right, up)[:, :, None] + depth[:, None] * toward
        values = F.grid_sample(shape[None], points[None], align_corners=True, padding_mode="border")[0]
        inside = (points.abs() < 1).all(-1)
        solid = inside * (1 - torch.exp(-F.softplus(values[0]) * 14 * step))
        left = torch.cumprod(torch.cat([torch.ones_like(solid[..., :1]), 1 - solid], -1), -1)
        share = left[..., :-1] * solid
        colour = torch.sigmoid(values[1:])
        return (share * colour).sum(-1) + left[..., -1]  # what is left hits a white wall


    # ---- the image model: an album and its best denoiser


    def bear(fur=(0.85, 0.6, 0.3), pack=(0.85, 0.26, 0.23), scarf=(0.25, 0.61, 0.43)):
        cream, dark = (0.96, 0.89, 0.76), (0.16, 0.16, 0.18)
        parts = [((0, 0, -0.38), (0.36, 0.4, 0.42), fur), ((0.02, 0, 0.3), (0.34, 0.38, 0.34), fur)]
        for side in (-1, 1):
            parts.append(((0, 0.3 * side, 0.6), (0.1, 0.14, 0.14), fur))
            parts.append(((0.29, 0.15 * side, 0.4), (0.07, 0.065, 0.07), dark))
            parts.append(((0.16, 0.24 * side, -0.76), (0.2, 0.13, 0.13), fur))
        parts += [((0.31, 0, 0.2), (0.13, 0.17, 0.13), cream), ((0.42, 0, 0.24), (0.06, 0.07, 0.05), dark)]
        parts += [((0.17, 0, -0.4), (0.24, 0.27, 0.28), cream), ((0, 0, -0.02), (0.34, 0.37, 0.09), scarf)]
        parts += [((-0.42, 0, -0.36), (0.2, 0.3, 0.32), pack)]
        return parts


    def photo(toy, azimuth, height=HEIGHT):
        toward, right, up = camera(azimuth, height)
        start = pixels(right, up, 2 * SIZE)
        image, nearest = torch.ones(2 * SIZE, 2 * SIZE, 3), torch.full((2 * SIZE, 2 * SIZE), -9.0)
        for centre, radii, colour in toy:
            origin, ray = (start - torch.tensor(centre)) / torch.tensor(radii), toward / torch.tensor(radii)
            a, b, c = ray @ ray, origin @ ray, (origin**2).sum(-1) - 1
            depth = (-b + torch.sqrt((b**2 - a * c).clamp_min(0))) / a
            hit = (b**2 > a * c) & (depth > nearest)
            image[hit], nearest[hit] = torch.tensor(colour), depth[hit]
        return F.avg_pool2d(image.permute(2, 0, 1), 2)


    def make_album(toys):
        return torch.stack([torch.stack([photo(toy, d) for d in DIRECTIONS]) for toy in toys])


    def clean_guess(album, noisy, alpha, sigma, direction=None, front=3.2):
        """The average of all album photos, weighted by how well each explains the noisy picture."""
        if direction is None:  # camera unknown: the album's taste for fronts decides
            photos, taste = album.flatten(0, 1), front * torch.cos(DIRECTIONS).repeat(len(album))
        else:
            photos, taste = album[:, direction], torch.zeros(len(album))
        fit = -((noisy - alpha * photos) ** 2).flatten(1).sum(1) / (2 * sigma**2)
        return torch.einsum("n,nchw->chw", torch.softmax(fit + taste, 0), photos)


    # ---- three ways to get a target


    def fit_photos(photos, directions, steps=120):
        shape = new_shape(0)
        adam = torch.optim.Adam([shape], 0.12, betas=(0.9, 0.99))
        for step in range(steps):
            k = step % len(photos)
            loss = 0.5 * ((render(shape, directions[k]) - photos[k]) ** 2).sum()
            adam.zero_grad()
            loss.backward()
            adam.step()
        return shape.detach()


    def distil(album, seeds=(0,), steps=200, camera_known=True, apart=False, falling=True):
        """SDS for each seed on its own, or VSD when `apart` is True. The noise falls over time, or is random."""
        torch.manual_seed(seeds[0])
        shapes = [new_shape(s) for s in seeds]
        adam = torch.optim.Adam(shapes, 0.12, betas=(0.9, 0.99))
        for step in range(steps):
            d = int(torch.randint(len(DIRECTIONS), ()))
            images = torch.stack([render(s, DIRECTIONS[d]) for s in shapes])
            with torch.no_grad():
                t = 0.95 - 0.7 * step / steps if falling else 0.38 + 0.6 * torch.rand(()).item()
                alpha, sigma = math.cos(t * math.pi / 2), math.sin(t * math.pi / 2)
                noisy = alpha * images + sigma * torch.randn_like(images)
                target = [clean_guess(album, x, alpha, sigma, d if camera_known else None) for x in noisy]
                pull = images - torch.stack(target)
                if apart:  # what would a model trained on our own renders guess? subtract that instead
                    own = [clean_guess(images[:, None], x, alpha, sigma, 0) for x in noisy]
                    pull = torch.stack(own) - torch.stack(target)
            adam.zero_grad()
            images.backward(pull)  # hand the wanted change straight to the renderer
            adam.step()
        return [s.detach() for s in shapes]


    def nearest_photo(shape, album, direction):
        """Which bear and which side of it does this view look like most?"""
        gap = ((render(shape, DIRECTIONS[direction]) - album) ** 2).flatten(2).mean(2)
        toy, side = divmod(int(gap.argmin()), len(DIRECTIONS))
        return toy, side * 15, gap.min().item() ** 0.5


    if __name__ == "__main__":
        what = sys.argv[1] if len(sys.argv) > 1 else "sds"
        colours = [
            {},
            {"fur": (0.54, 0.44, 0.82), "scarf": (0.88, 0.69, 0.24), "pack": (0.29, 0.64, 0.87)},
            {"fur": (0.79, 0.77, 0.73), "scarf": (0.85, 0.26, 0.23), "pack": (0.25, 0.61, 0.43)},
            {"fur": (0.42, 0.56, 0.72), "scarf": (0.94, 0.94, 0.91), "pack": (0.88, 0.48, 0.18)},
        ]
        album = make_album([bear(**c) for c in colours])
        if what == "fit":
            shape = fit_photos(album[0, ::3], DIRECTIONS[::3])
            error = torch.stack([(render(shape, d) - p) ** 2 for d, p in zip(DIRECTIONS, album[0], strict=True)])
            print(f"colour error from all around: {100 * error.mean().sqrt():.1f}%")
        elif what == "sds":
            for known in (False, True):
                (shape,) = distil(album[:1], camera_known=known)
                print("camera known:  " if known else "camera unknown:", end=" ")
                print(", ".join(f"at {a}° it shows {nearest_photo(shape, album[:1], a // 15)[1]}°" for a in (0, 90, 180, 270)))
        else:
            for apart in (False, True):
                shapes = distil(album, seeds=(0, 1, 2, 3), steps=160, apart=apart, falling=False)
                found = [nearest_photo(s, album, 12) for s in shapes]
                print("keeping apart:" if apart else "each alone:   ", end=" ")
                print(", ".join(f"bear {toy + 1} (error {100 * gap:.0f}%)" for toy, _, gap in found))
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
def part(start, end, code=None):
    """The lines of a program from one definition to another."""
    code = code or CODE
    return dedent(code[code.index(start) : code.index(end)]).strip()


@app.class_definition(hide_code=True)
class Ray(anywidget.AnyWidget):
    """One ray of light through six cells. Drag how solid each cell is and see which colours reach the camera."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 270" }), say = div("say"), COL = ["#d9d4c8", "#4aa3df", "#d99a4e", "#3f9c6d", "#d8433b", "#8a6fd0"]; const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); }; box.append(svg, say); el.append(box);
      const X = i => 120 + i * 82, Y = v => 150 - 96 * v, put = (i, v) => { const c = [...model.get("cells")]; c[i] = Math.round(clamp(v, 0, 1) * 100) / 100; set("cells", c); }, back = make("g"), grips = COL.map((_, i) => { const r = make("rect", { x: X(i) + 5, width: 56, height: 13, rx: 5, fill: C.me, class: "handle", tabindex: 0, role: "slider", "aria-label": `How solid cell ${i + 1} is` }); follow(svg, r, (_, y) => put(i, (150 - y) / 96)); arrows(r, (dx, dy) => put(i, model.get("cells")[i] + .05 * (dx + dy))); return r; }); svg.append(back, ...grips); const last = grips[5];
      const draw = () => { while (svg.lastChild !== last) svg.lastChild.remove(); back.replaceChildren(); const a = model.get("cells"); let left = 1; const w = a.map(v => { const q = left * v; left *= 1 - v; return q; }); T(16, 20, "How solid is each cell? Drag the blue handles", { class: "big" }); back.append(make("polygon", { points: "22,96 60,82 60,110", fill: C.old })); T(20, 128, "camera"); let l = 1; COL.forEach((c, i) => { back.append(make("rect", { x: X(i), y: 54, width: 66, height: 96, rx: 4, fill: C.old, "fill-opacity": .12 }), make("rect", { x: X(i), y: Y(a[i]), width: 66, height: 96 * a[i], rx: 3, fill: c })); grips[i].setAttribute("y", Y(a[i]) - 6); const x0 = i ? X(i - 1) + 66 : 62; back.append(make("line", { x1: x0, x2: X(i), y1: 96, y2: 96, stroke: "#e8a900", "stroke-width": .5 + 13 * l, "stroke-opacity": .85 })); l *= 1 - a[i]; T(X(i) + 33, 42, `${Math.round(100 * a[i])}%`, { "text-anchor": "middle", class: "ink2" }); }); back.append(make("line", { x1: X(5) + 66, x2: 640, y1: 96, y2: 96, stroke: "#e8a900", "stroke-width": .5 + 13 * l, "stroke-opacity": .85 })); T(646, 100, "white wall");
        T(16, 184, "The pixel mixes these shares", { class: "big" }); let x = 120; [...w, l].forEach((v, i) => { R(x, 196, 480 * v, 26, i < 6 ? COL[i] : "#ffffff", 1, { stroke: C.old, "stroke-opacity": .5 }); if (v > .055) T(x + 240 * v, 238, `${Math.round(100 * v)}%`, { "text-anchor": "middle", class: "ink2" }); x += 480 * v; }); const mix = [0, 1, 2].map(k => [...w, l].reduce((s, v, i) => s + v * (i < 6 ? parseInt(COL[i].slice(1 + 2 * k, 3 + 2 * k), 16) : 255), 0)); R(24, 190, 60, 60, `rgb(${mix.map(Math.round)})`, 1, { stroke: C.old }); T(610, 214, "always 100%", { class: "ink2" }); const top = w.indexOf(Math.max(...w)); say.innerHTML = l > .9 ? "<b>Nothing solid:</b> the camera sees the wall." : w[top] > .9 ? `<b>Cell ${top + 1} hides everything behind it.</b> Changing a hidden cell changes nothing, so a photo teaches nothing about it.` : "<b>Each cell takes its share of the light that is left.</b> Small changes give small changes in the pixel, so a wrong pixel can say which way to turn each handle."; };
      return listen(model, ["cells"], draw);
    } };
    """
    )
    _css = BASE_CSS
    cells = traitlets.List([0.0, 0.05, 0.5, 0.6, 0.9, 0.4]).tag(sync=True)


@app.class_definition(hide_code=True)
class Fit(anywidget.AnyWidget):
    """Place cameras around a toy and rebuild it in 3D from only those photos."""

    _esm = (
        BASE
        + STAGE
        + ENGINE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), wrap = div("shots"), ring = make("svg", { viewBox: "0 0 230 230", style: "width:230px" }), say = div("say"), toy = bear(), EL = .3, tp = tape(); let vol = grid(1), stop = () => {}, R = rng(5); const angle = i => i * TAU / 16, set = v => { model.set("cams", v); model.save_changes(); };
      const real = turntable("the real toy", 190, (a, e) => photo(toy, a, e, 48), 2.4, a => { made.az = a; made.draw(); }), made = turntable("rebuilt from the photos", 190, (a, e) => view(vol, a, e, null, 48), 2.4, a => { real.az = a; real.draw(); }); wrap.append(ring, real, made); bar.append(...[1, 2, 4, 8, 16].map(n => button(n === 1 ? "1 photo" : `${n} photos`, () => set(Array.from({ length: n }, (_, k) => k * 16 / n))))); box.append(bar, wrap, say); el.append(box);
      const score = () => { let s = 0; for (let k = 0; k < 8; k++) { const a = view(vol, k * TAU / 8 + .2, EL), b = photo(toy, k * TAU / 8 + .2, EL); a.forEach((v, i) => { s += (v - b[i]) ** 2; }); } return Math.sqrt(s / 8 / PX); };
      const run = () => { stop(); const cams = model.get("cams"); vol = grid(1); R = rng(5); if (!cams.length) { made.draw(); say.innerHTML = "<b>No cameras.</b> Click a dot on the ring to add one."; return; } const P = cams.map(i => photo(toy, angle(i), EL)), e = new Float32Array(PX); stop = loop(() => { for (let q = 0; q < 2; q++) { for (let v = 0; v < Math.min(2, cams.length); v++) { const k = cams.length > 1 ? Math.floor(R.u() * cams.length) : 0, x = view(vol, angle(cams[k]), EL, tp); for (let i = 0; i < PX; i++) e[i] = x[i] - P[k][i]; pull(vol, tp, e); } adam(vol); } if (vol.t % 6 === 0) { made.draw(); say.innerHTML = `Building: step ${vol.t} of 120.`; } if (vol.t >= 120) { made.draw(); const s = score(); say.innerHTML = `<b>${cams.length} photo${cams.length > 1 ? "s" : ""}: typical colour error from all around ${Math.round(100 * s)}%.</b> ${s > .1 ? "It looks right from the cameras and like junk from elsewhere. Drag a bear to turn both." : "Enough cameras agree, so only one shape is left that explains them all."}`; return false; } }, 4); };
      const draw = () => { ring.replaceChildren(); const cams = model.get("cams"); ring.append(make("text", { x: 115, y: 111, "text-anchor": "middle" }, "toy, from above"), make("text", { x: 115, y: 127, "text-anchor": "middle" }, "face →")); for (let i = 0; i < 16; i++) { const on = cams.includes(i), x = 115 + 92 * Math.cos(angle(i)), y = 115 - 92 * Math.sin(angle(i)), c = make("circle", { cx: x, cy: y, r: on ? 11 : 7, fill: on ? C.me : C.old, "fill-opacity": on ? 1 : .35, style: "cursor:pointer", tabindex: 0, role: "checkbox", "aria-checked": on, "aria-label": `Camera ${i + 1}` }), flip = () => set(on ? cams.filter(k => k !== i) : [...cams, i].sort((a, b) => a - b)); c.addEventListener("click", flip); c.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flip(); } }); if (on) ring.append(make("line", { x1: x, y1: y, x2: 115 + 60 * Math.cos(angle(i)), y2: 115 - 60 * Math.sin(angle(i)), stroke: C.me, "stroke-opacity": .5, "stroke-width": 2 })); ring.append(c); } };
      real.draw(); made.draw(); let seen = false; const off = listen(model, ["cams"], () => { draw(); if (seen) run(); }), un = onSee(box, () => { seen = true; run(); }); return () => { stop(); un(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    cams = traitlets.List([0, 3]).tag(sync=True)


@app.class_definition(hide_code=True)
class Distil(anywidget.AnyWidget):
    """Score distillation one step at a time: render, add noise, ask for the clean picture, pull the toy towards it."""

    _esm = (
        BASE
        + STAGE
        + ENGINE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), say = div("say"), alb = () => alb.a || (alb.a = album(FOUR)), tp = [tape(), tape()]; let vol, R, stop = null; const names = ["1. take a photo", "2. add noise", "3. clean guess", "4. wanted change"], four = names.map(n => frame(n, 106)), toy = turntable("the toy so far", 160, (a, e) => view(vol, a, e, null, 48), .5), [kb, ks] = knobs(model, [["noise", "noise added", 10, 95, 5, v => `${v}%`]]);
      const fresh = () => { vol = grid(2); R = rng(12); }, step = show => { const t = Math.asin(model.get("noise") / 100) / (TAU / 4), r = distil(vol, tp, R, alb(), { steps: 1e9, views: 2, hi: t, lo: t, told: true }); if (show) { four[0].show(r.xs[0]); four[1].show(r.noisy[0]); four[2].show(r.hat[0]); four[3].show(r.hat[0].map((h, i) => .5 + .5 * (h - r.xs[0][i]))); toy.draw(); say.innerHTML = `Step ${vol.t}. ` + (model.get("noise") >= 85 ? "<b>So much noise that the model can't tell which bear it is,</b> so its guess blends several. Good for finding a rough shape." : model.get("noise") >= 60 ? "<b>Some noise:</b> the model improves what it sees and starts to commit to one bear." : "<b>Little noise:</b> the guess stays close to the photo and only sharpens details."); } };
      const play = button("Play", () => { if (stop) { stop(); stop = null; play.textContent = "Play"; } else { play.textContent = "Pause"; stop = loop(() => { step(false); step(vol.t % 4 < 2); }, 4); } }); bar.append(button("One step", () => step(true)), play, button("Start over", () => { fresh(); step(true); }), kb); const top = row(toy, ...four); top.classList.add("tight"); box.append(bar, top, say); el.append(box); fresh(); const off = listen(model, ["noise"], ks), un = onSee(box, () => { for (let i = 0; i < 12; i++) step(false); step(true); }); return () => { if (stop) stop(); un(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    noise = traitlets.Int(95).tag(sync=True)


@app.class_definition(hide_code=True)
class Faces(anywidget.AnyWidget):
    """Grow a toy with an image model that has mostly seen fronts, with or without telling it where the camera is."""

    _esm = (
        BASE
        + STAGE
        + ENGINE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), say = div("say"), strip = Array.from({ length: 6 }, (_, i) => frame(["front", "60°", "120°", "back", "240°", "300°"][i], 90)), alb = () => alb.a || (alb.a = album([FOUR[0]])), tp = [tape(), tape()]; let vol = grid(1), stop = () => {}; const toy = turntable("drag to turn", 190, (a, e) => view(vol, a, e, null, 48), 3.1), mix = make("svg", { viewBox: "0 0 190 150", style: "width:190px" }), [kb, ks] = knobs(model, [["front", "front photos for each back photo", 0, 32, 2, v => Math.round(Math.exp(v / 5))]]), [tg, ts] = toggle(model, "told", [[false, "camera unknown"], [true, "tell it the camera"]]);
      bar.append(tg, kb, button("Grow again", () => { model.set("seed", model.get("seed") + 1); model.save_changes(); })); box.append(bar, row(mix, toy), row(...strip), say); el.append(box); const all = () => { toy.draw(); strip.forEach((f, i) => f.show(view(vol, i * TAU / 6, .3))); };
      const pie = () => { mix.replaceChildren(); const w = softmax(Array.from({ length: 12 }, (_, i) => model.get("front") / 10 * Math.cos(i * TAU / 12))); w.forEach((v, i) => { const a = -i * TAU / 12, r = 16 + 70 * Math.sqrt(v / Math.max(...w) ) * .75; mix.append(make("line", { x1: 90 + 12 * Math.cos(a), y1: 66 + 12 * Math.sin(a), x2: 90 + r * Math.cos(a), y2: 66 + r * Math.sin(a), stroke: C.gold, "stroke-width": 9 })); }); mix.append(make("text", { x: 92, y: 146, "text-anchor": "middle" }, "photos per direction (front →)")); };
      const run = () => { stop(); pie(); ks(); ts(); const s = model.get("seed"), told = model.get("told"); vol = grid(s); const R = rng(s + 10); FRONT = model.get("front") / 10; stop = loop(() => { FRONT = model.get("front") / 10; for (let q = 0; q < 2; q++) distil(vol, tp, R, alb(), { steps: 180, views: 2, hi: .95, lo: .25, told }); if (vol.t % 8 === 0) { all(); say.textContent = `Growing: step ${vol.t} of 180.`; } if (vol.t >= 180) { all(); say.innerHTML = told ? "<b>One face, one backpack.</b> Every photo is now compared with photos from the same direction, so the album's taste no longer matters." : model.get("front") >= 10 ? "<b>Faces all around.</b> From every side the model's best guess is a front, because fronts are most of what it has seen. Each single view looks fine." : "<b>A fair album is still no guarantee.</b> Without the camera, nothing says that two sides must differ, so one side may repeat all around. Press Grow again: luck decides."; return false; } }, 4); };
      let seen = false; const go = () => { if (seen) run(); }; ["told", "front", "seed"].forEach(k => model.on(`change:${k}`, go)); pie(); ks(); ts(); all(); const un = onSee(box, () => { seen = true; run(); }); return () => { stop(); un(); ["told", "front", "seed"].forEach(k => model.off(`change:${k}`, go)); };
    } };
    """
    )
    _css = BASE_CSS
    front = traitlets.Int(32).tag(sync=True)
    told = traitlets.Bool(False).tag(sync=True)
    seed = traitlets.Int(1).tag(sync=True)


@app.class_definition(hide_code=True)
class Crowd(anywidget.AnyWidget):
    """Grow four toys at once, each on its own (SDS) or aware of the others (VSD)."""

    _esm = (
        BASE
        + STAGE
        + ENGINE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), say = div("say"), K = 4, alb = () => alb.a || (alb.a = [album(FOUR), album(OTHER)]), tp = Array.from({ length: K }, tape); let vs = Array.from({ length: K }, (_, i) => grid(i + 1)), stop = () => {}, t = 0; const toys = vs.map((_, i) => turntable(`run ${i + 1}`, 150, (a, e) => view(vs[i], a, e, null, 40), 2.2, a => toys.forEach((f, j) => { if (j !== i) { f.az = a; f.draw(); } }))), album4 = FOUR.map((b, i) => { const f = frame(`album ${i + 1}`, 62); return f; }), [tg, ts] = toggle(model, "apart", [[false, "each alone (SDS)"], [true, "compare with each other (VSD)"]]), [kb, ks] = knobs(model, [["guide", "guidance", 10, 40, 5, v => (v / 10).toFixed(1)]]);
      bar.append(tg, kb); box.append(bar, row(...toys), row(...album4), say); el.append(box); const all = () => toys.forEach(f => f.draw());
      const run = () => { stop(); ks(); ts(); vs = vs.map((_, i) => grid(i + 1)); t = 0; const R = rng(77), apart = model.get("apart"), g = model.get("guide") / 10, STEPS = 150, e = new Float32Array(PX); stop = loop(() => { const i = Math.floor(R.u() * AZ), h = R.u() < .6 ? 0 : 1, xs = vs.map((v, k) => view(v, i * TAU / AZ, ELS[h], tp[k])), [A, O] = alb();
          vs.forEach((v, k) => { const s = .98 - .6 * R.u(), al = Math.cos(s * TAU / 4), si = Math.sin(s * TAU / 4), n = xs[k].map(x => al * x + si * R.n()); let hat = clean(A, [n], [[i, h]], al, si, true, false)[0]; if (g > 1) { const u = clean(O, [n], [[i, h]], al, si, true, false)[0]; hat = hat.map((q, z) => u[z] + g * (q - u[z])); } let own = xs[k]; if (apart) { own = new Float32Array(PX); softmax(xs.map(p => -dist(n, p, al) / (2 * si * si))).forEach((q, j) => { for (let z = 0; z < PX; z++) own[z] += q * xs[j][z]; }); } for (let z = 0; z < PX; z++) e[z] = own[z] - hat[z]; pull(v, tp[k], e); }); vs.forEach(v => adam(v)); t++; if (t % 6 === 0) { all(); say.textContent = `Growing four toys: step ${t} of ${STEPS}.`; }
          if (t >= STEPS) { all(); say.innerHTML = g >= 1.9 ? `<b>Guidance ${g.toFixed(1)}: colours burn out.</b> The guess is pushed past every real photo, away from "not a bear". DreamFusion used 100 to get sharp results, and paid with loud colours.` : apart ? "<b>Four different, clean bears.</b> Each run subtracts what the group already looks like, so they spread out over the album instead of piling up." : "<b>Four runs, nearly the same muddy bear.</b> Its colours are a blend that is in nobody's album. Drag to look at the backpacks."; return false; } }, 4); };
      let seen = false; const go = () => { if (seen) run(); }; ["apart", "guide"].forEach(k => model.on(`change:${k}`, go)); ks(); ts(); all(); const un = onSee(box, () => { seen = true; FOUR.forEach((b, i) => album4[i].show(photo(b, 2.2, .3, 40))); run(); }); return () => { stop(); un(); ["apart", "guide"].forEach(k => model.off(`change:${k}`, go)); };
    } };
    """
    )
    _css = BASE_CSS
    apart = traitlets.Bool(False).tag(sync=True)
    guide = traitlets.Int(10).tag(sync=True)


@app.class_definition(hide_code=True)
class BestGuess(anywidget.AnyWidget):
    """Drag how likely each hidden backpack is, and compare the best single guess with one drawn at random."""

    _esm = (
        BASE
        + STAGE
        + ENGINE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), say = div("say"), svg = make("svg", { viewBox: "0 0 360 190", style: "width:280px" }), names = ["red pack", "blue pack", "purple pack", "green tail"], cols = ["#d8433b", "#4aa3df", "#7d5bd0", "#3fae5a"], front = frame("your photo", 80), avg = frame("best single guess", 106), one = frame("one random draw", 106); const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); }; let pick = 0, dice = rng(3), back = null; const share = () => { const w = model.get("odds"), s = w.reduce((a, b) => a + b, 0) || 1; return w.map(v => v / s); };
      const g = make("g"), grips = names.map((n, i) => { const r = make("rect", { x: 42 + i * 80, width: 56, height: 13, rx: 5, fill: C.gold, class: "handle", tabindex: 0, role: "slider", "aria-label": `How likely: ${n}` }), put = v => { const w = [...model.get("odds")]; w[i] = Math.round(clamp(v, .02, 1) * 100) / 100; set("odds", w); }; follow(svg, r, (_, y) => put((150 - y) / 110)); arrows(r, (dx, dy) => put(model.get("odds")[i] + .05 * (dx + dy))); return r; }); svg.append(g, ...grips); const last = grips[3];
      const again = button("Draw another", () => { const w = share(); let u = dice.u(); pick = w.findIndex(v => (u -= v) < 0); if (pick < 0) pick = 0; draw(); }); box.append(row(front, svg, avg, one), row(again), say); el.append(box);
      const draw = () => { back = back || BACKS.map(b => photo(b, TAU / 2, .3, 44)); front.show(photo(BACKS[0], 0, .3, 44)); while (svg.lastChild !== last) svg.lastChild.remove(); g.replaceChildren(); const w = share(), raw = model.get("odds"), m = new Float32Array(back[0].length); w.forEach((v, k) => back[k].forEach((p, i) => { m[i] += v * p; })); avg.show(m); one.show(back[pick]); T(10, 16, "What is on its back? Drag how likely", { class: "big" }); names.forEach((n, i) => { const y = 150 - 110 * raw[i]; g.append(make("rect", { x: 42 + i * 80, y, width: 56, height: 150 - y, fill: cols[i], rx: 3 })); grips[i].setAttribute("y", y - 6); T(70 + i * 80, 167, n, { "text-anchor": "middle" }); T(70 + i * 80, 183, `${Math.round(100 * w[i])}%`, { "text-anchor": "middle", class: "ink2" }); }); const err = q => Math.sqrt(w.reduce((s, v, k) => s + v * back[k].reduce((a, p, i) => a + (p - q[i]) ** 2, 0), 0) / m.length); const top = Math.max(...w); say.innerHTML = `Expected colour error: <b>${(100 * err(m)).toFixed(1)}%</b> for the blend, <b>${(100 * err(back[pick])).toFixed(1)}%</b> for this draw. ` + (top > .9 ? "When one answer is nearly certain, the blend is that answer." : "The blend wins on error, yet no real bear looks like it."); };
      return listen(model, ["odds"], draw);
    } };
    """
    )
    _css = BASE_CSS
    odds = traitlets.List([0.6, 0.6, 0.6, 0.6]).tag(sync=True)


@app.class_definition(hide_code=True)
class Views(anywidget.AnyWidget):
    """Draw six views of a bear from one front photo, separately or together, then build the toy from them."""

    _esm = (
        BASE
        + STAGE
        + ENGINE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), say = div("say"), alb = () => alb.a || (alb.a = album(BACKS)), six = SIDES.map(i => frame(i ? `${i * 15}°` : "0° (given)", 112)), [ta, sa] = toggle(model, "told", [[true, "camera known"], [false, "unknown"]]), [tb, sb] = toggle(model, "together", [[false, "views drawn separately"], [true, "drawn together"]]); let vol = grid(4), stop = () => {}; const toy = turntable("built from the six views", 210, (a, e) => view(vol, a, e, null, 48), 3.5); bar.append(ta, tb, button("Draw again", () => { model.set("seed", model.get("seed") + 1); model.save_changes(); })); box.append(bar, row(...six, toy), say); el.append(box);
      const run = () => { stop(); sa(); sb(); FRONT = 3.2; const A = alb(), told = model.get("told"), tog = model.get("together") && told, film = drawViews(A, A[0][0][0], rng(model.get("seed")), tog, told); vol = grid(4); toy.draw(); six[0].cap.textContent = told ? "0° (given)" : "0°"; let k = 0; const b = build(SIDES.map(i => [i * TAU / AZ, ELS[0]]), film.at(-1), rng(9), 110); stop = loop(() => { if (k < film.length) { film[k].forEach((h, i) => six[i].show(h)); k++; say.textContent = "Drawing: from noise to pictures."; return; } vol = b.vol; const more = b.go(2); if (vol.t % 6 === 0 || !more) toy.draw(); if (!more) { say.innerHTML = !told ? "<b>The model draws bears from any side it likes,</b> mostly fronts. Views that don't belong to their cameras can't be built into one toy. (Drawing together needs known cameras.)" : tog ? "<b>All six views show the same bear,</b> so building it is easy. Draw again for a different back: the model still has a choice, but makes it once." : "<b>Each view is a fine picture, but they disagree about the back.</b> The built toy has to blend them. Turn it to see the damage."; return false; } }, 8); };
      let seen = false; const go = () => { if (seen) run(); }; ["told", "together", "seed"].forEach(k => model.on(`change:${k}`, go)); sa(); sb(); const un = onSee(box, () => { seen = true; run(); }); return () => { stop(); un(); ["told", "together", "seed"].forEach(k => model.off(`change:${k}`, go)); };
    } };
    """
    )
    _css = BASE_CSS
    told = traitlets.Bool(True).tag(sync=True)
    together = traitlets.Bool(False).tag(sync=True)
    seed = traitlets.Int(2).tag(sync=True)


@app.class_definition(hide_code=True)
class Cells(anywidget.AnyWidget):
    """The bear as a grid of cells: almost all are empty or hidden, only a thin shell holds the surface."""

    _esm = (
        BASE
        + STAGE
        + ENGINE
        + COUNTS
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), say = div("say"), cv = turntable("only the surface cells. Drag to turn", 250, a => { shot(a); return null; }, .7), svg = make("svg", { viewBox: "0 0 440 250", style: "width:440px" }), [kb, ks] = knobs(model, [["n", "cells per side", 8, 64, 4, v => v]]), toy = bear(), memo = {}; const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); }; const val = (x, y, z) => { let m = 9, c = null; for (const [q, r, k] of toy) { const d = Math.hypot((x - q[0]) / r[0], (y - q[1]) / r[1], (z - q[2]) / r[2]); if (d < m) { m = d; c = k; } } return [m, c]; };
      const cells = n => memo[n] || (memo[n] = (() => { const s = new Uint8Array((n + 1) ** 3), at = (x, y, z) => x + (n + 1) * (y + (n + 1) * z), P = v => 2 * v / n - 1, out = []; for (let z = 0; z <= n; z++) for (let y = 0; y <= n; y++) for (let x = 0; x <= n; x++) s[at(x, y, z)] = val(P(x), P(y), P(z))[0] < 1; for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { let k = 0; for (let c = 0; c < 8; c++) k += s[at(x + (c & 1), y + (c >> 1 & 1), z + (c >> 2))]; if (k > 0 && k < 8) { const p = [x, y, z].map(v => P(v + .5)); out.push([p, val(...p)[1]]); } } return out; })());
      cv.show = () => {}; const shot = az => { const n = model.get("n"), L = 250, q = cv.cv.getContext("2d"), { f, r, u } = axes(az, .35), z = 1.32 * L / 2.16 / n * 2 * .86; if (cv.cv.width !== L) cv.cv.width = cv.cv.height = L; q.fillStyle = "#fff"; q.fillRect(0, 0, L, L); cells(n).map(([p, c]) => [p[0] * f[0] + p[1] * f[1] + p[2] * f[2], p, c]).sort((a, b) => a[0] - b[0]).forEach(([d, p, c]) => { const x = L / 2 + (p[0] * r[0] + p[1] * r[1]) * L / 2.3, y = L / 2 - (p[0] * u[0] + p[1] * u[1] + p[2] * u[2]) * L / 2.3, s = .72 + .32 * (d + 1) / 2; q.fillStyle = `rgb(${c.map(v => Math.round(255 * Math.min(1, v * s)))})`; q.fillRect(x - z / 2, y - z / 2, z, z); q.strokeStyle = "#0002"; if (n < 40) q.strokeRect(x - z / 2, y - z / 2, z, z); }); };
      box.append(kb, row(cv, svg), say); el.append(box); const draw = () => { ks(); const n = model.get("n"), k = cells(n).length, all = n ** 3; cv.draw(); svg.replaceChildren(); const X = v => 60 + 350 * Math.log2(v / 8) / 3, Y = v => 200 - 165 * Math.log10(v / 100) / 3.5; T(10, 16, "How many cells to store", { class: "big" }); [100, 1e3, 1e4, 1e5].forEach(v => { svg.append(make("line", { x1: 60, x2: 410, y1: Y(v), y2: Y(v), class: "grid" })); T(54, Y(v) + 4, v.toLocaleString("en"), { "text-anchor": "end" }); }); [8, 16, 32, 64].forEach(v => T(X(v), 218, v, { "text-anchor": "middle" })); T(235, 238, "cells per side", { "text-anchor": "middle" }); const ns = [8, 12, 16, 24, 32, 48, 64]; svg.append(make("polyline", { points: path(ns.map(v => [X(v), Y(v ** 3)])), fill: "none", stroke: C.old, "stroke-width": 2.5 }), make("polyline", { points: path(ns.map(v => [X(v), Y(COUNT[v])])), fill: "none", stroke: C.good, "stroke-width": 2.5 }), make("circle", { cx: X(n), cy: Y(all), r: 6, fill: C.old }), make("circle", { cx: X(n), cy: Y(k), r: 6, fill: C.good })); T(286, 44, "all cells", { "text-anchor": "end", class: "ink2" }); T(300, 150, "surface cells", { class: "ink2" }); say.innerHTML = `<b>${k.toLocaleString("en")} of ${all.toLocaleString("en")} cells touch the surface: ${(100 * k / all).toFixed(k / all < .02 ? 1 : 0)}%.</b> Twice as many cells per side means 8 times as many cells, but only about 4 times as many on the surface.`; };
      return listen(model, ["n"], draw);
    } };
    """
    )
    _css = BASE_CSS
    n = traitlets.Int(20).tag(sync=True)


@app.class_definition(hide_code=True)
class Native(anywidget.AnyWidget):
    """A small trained 3D generator: it turns random numbers into a shape, then into colours, in a few steps."""

    _esm = (
        BASE
        + STAGE
        + ENGINE
        + NATIVE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), say = div("say"), pic = frame("the photo to follow", 110), stages = turntable("1. shape only", 170, (a, e) => view(grey, a, e, null, 44), 2.4, a => { toy.az = a; toy.draw(); }), toy = turntable("2. with colours", 230, (a, e) => view(vol, a, e, null, 52), 2.4, a => { stages.az = a; stages.draw(); }); let vol = grid(1), grey = grid(1), stop = () => {}; const [tg, ts] = toggle(model, "follow", [[true, "follow the photo"], [false, "surprise me"]]), [kb, ks] = knobs(model, [["steps", "steps", 1, 24, 1, v => v]]), bump = k => () => { model.set(k, model.get(k) + 1); model.save_changes(); };
      bar.append(tg, button("New shape and colours", bump("seed")), button("Same shape, new colours", bump("paint")), button("Next photo", bump("photo")), kb); box.append(bar, row(pic, stages, toy), say); el.append(box);
      const run = () => { stop(); ks(); ts(); const P = NATIVE.photo(model.get("photo") % NATIVE.photos), c = model.get("follow") ? P : null, n = model.get("steps"); pic.show(P); pic.style.opacity = c ? 1 : .3; const Rs = rng(100 + model.get("seed")), Rc = rng(900 + 31 * model.get("seed") + 7 * model.get("paint")), zs = Float32Array.from({ length: NATIVE.zs }, () => Rs.n()), zc = Float32Array.from({ length: NATIVE.zc }, () => Rc.n()); let k = 0, used = [0, 0]; stop = loop(() => { if (k < n) { NATIVE.flow("s", zs, c, null, k / n, 1 / n); k++; if (k === n || k % 3 === 0) { used = NATIVE.solid(zs, vol, grey); stages.draw(); say.textContent = `Shape: step ${k} of ${n}.`; } return; } if (k < 2 * n) { NATIVE.flow("c", zc, c, zs, (k - n) / n, 1 / n); k++; if (k === 2 * n || k % 3 === 0) { NATIVE.colour(zs, zc, vol); toy.draw(); say.textContent = `Colour: step ${k - n} of ${n}.`; } return; } say.innerHTML = `<b>${2 * n} steps, no photo fitting.</b> ` + (n < 3 ? "With so few steps every draw lands near the average code, so new draws look alike." : c ? "The front follows the photo; the back is the generator's own choice. Ask again and it changes." : "A new bear, made from random numbers alone.") + ` The shape net first tried a coarse grid, then only looked closely near the surface: ${used[0].toLocaleString("en")} points instead of ${used[1].toLocaleString("en")}.`; return false; }, 25); };
      let seen = false; const go = () => { if (seen) run(); }, K = ["follow", "seed", "paint", "photo", "steps"]; K.forEach(k => model.on(`change:${k}`, go)); ks(); ts(); const un = onSee(box, () => { seen = true; run(); }); return () => { stop(); un(); K.forEach(k => model.off(`change:${k}`, go)); };
    } };
    """
    )
    _css = BASE_CSS
    follow = traitlets.Bool(True).tag(sync=True)
    seed = traitlets.Int(1).tag(sync=True)
    paint = traitlets.Int(0).tag(sync=True)
    photo = traitlets.Int(0).tag(sync=True)
    steps = traitlets.Int(12).tag(sync=True)


@app.class_definition(hide_code=True)
class Outline(anywidget.AnyWidget):
    """The same outline stored as an inside/outside grid, as crossings on a grid, and as an artist would draw it."""

    _esm = (
        BASE
        + STAGE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 300" }), say = div("say"), [kb, ks] = knobs(model, [["n", "grid cells per side", 6, 40, 2, v => v]]), [tg, ts] = toggle(model, "cape", [[true, "with a cape"], [false, "no cape"]]); const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); }; const bar = div("bar"); bar.append(tg, kb); box.append(bar, svg, say); el.append(box);
      const BODY = [[-.3, .82], [-.1, .9], [.1, .82], [.38, .8], [.44, .56], [.62, .46], [.6, .3], [.36, .24], [.34, .08], [.46, -.14], [.44, -.5], [.62, -.7], [.6, -.88], [-.3, -.88], [-.42, -.5], [-.4, -.1], [-.26, .1], [-.34, .3], [-.36, .6]], CAPE = [[-.26, .1], [-.56, -.16], [-.68, -.5], [-.9, -.8]];
      const segs = (p, close) => p.slice(close ? 0 : 1).map((q, i) => close ? [q, p[(i + 1) % p.length]] : [p[i], q]), inside = (x, y) => { let k = false; segs(BODY, true).forEach(([a, b]) => { if ((a[1] > y) !== (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) k = !k; }); return k; }, hit = (a, b, c, d) => { const D = (b[0] - a[0]) * (d[1] - c[1]) - (b[1] - a[1]) * (d[0] - c[0]); if (Math.abs(D) < 1e-12) return null; const t = ((c[0] - a[0]) * (d[1] - c[1]) - (c[1] - a[1]) * (d[0] - c[0])) / D, u = ((c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])) / D; return t >= 0 && t < 1 && u >= 0 && u < 1 ? [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])] : null; };
      const draw = () => { ks(); ts(); svg.replaceChildren(); const n = model.get("n"), cape = model.get("cape"), all = [...segs(BODY, true), ...(cape ? segs(CAPE, false) : [])], P = i => 2 * i / n - 1, panel = (k, title, sub) => { const ox = 16 + k * 246; T(ox, 18, title, { class: "big" }); T(ox, 36, sub); const S2 = ([x, y]) => [ox + 108 + 104 * x, 160 - 104 * y]; if (k < 2) for (let i = 0; i <= n; i++) { const a = S2([P(i), -1]), b = S2([P(i), 1]), c = S2([-1, P(i)]), d = S2([1, P(i)]); svg.append(make("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: "grid" }), make("line", { x1: c[0], y1: c[1], x2: d[0], y2: d[1], class: "grid" })); } svg.append(make("path", { d: all.map(([a, b]) => { const p = S2(a), q = S2(b); return `M${p}L${q}`; }).join(""), stroke: C.old, "stroke-opacity": .5, "stroke-width": 5, fill: "none", "stroke-linecap": "round" })); return S2; }, line = (S2, L, c) => svg.append(make("path", { d: L.map(([a, b]) => `M${S2(a).map(v => v.toFixed(1))}L${S2(b).map(v => v.toFixed(1))}`).join(""), stroke: c, "stroke-width": 2, fill: "none", "stroke-linecap": "round" })), dots = (S2, D, c, r) => D.forEach(p => { const q = S2(p); svg.append(make("circle", { cx: q[0], cy: q[1], r, fill: c })); });
        const G = Array.from({ length: n + 1 }, (_, i) => Array.from({ length: n + 1 }, (_, j) => inside(P(i) + 1e-6, P(j) + 1e-6))), A = [], mid = (a, b, sa, sb) => { let lo = a, hi = b; for (let k = 0; k < 12; k++) { const m = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]; if (inside(...m) === sa) lo = m; else hi = m; } return lo; }; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const c = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]], s = c.map(([a, b]) => G[a][b]), x = []; for (let k = 0; k < 4; k++) if (s[k] !== s[(k + 1) % 4]) x.push(mid(c[k].map(P), c[(k + 1) % 4].map(P), s[k])); for (let k = 0; k + 1 < x.length; k += 2) A.push([x[k], x[k + 1]]); }
        const cell = {}, act = [], note = (i, j, p) => { if (i < 0 || j < 0 || i >= n || j >= n) return; (cell[i + "," + j] ||= []).push(p); }; for (let i = 0; i <= n; i++) for (let j = 0; j < n; j++) for (const [da, db, e1, e2] of [[[P(i), P(j)], [P(i), P(j + 1)], [i - 1, j], [i, j]], [[P(j), P(i)], [P(j + 1), P(i)], [j, i - 1], [j, i]]]) { const h = all.map(([a, b]) => hit(da, db, a, b)).filter(Boolean); if (h.length) { h.forEach(p => { note(...e1, p); note(...e2, p); }); act.push([e1, e2]); } } const V = {}; Object.entries(cell).forEach(([k, ps]) => { V[k] = [0, 1].map(a => ps.reduce((s, p) => s + p[a], 0) / ps.length); }); const B = act.map(([a, b]) => [V[a.join()], V[b.join()]]).filter(([a, b]) => a && b);
        let S2 = panel(0, "Inside or outside?", `${A.length} pieces`); line(S2, A, C.bad); S2 = panel(1, "Where is the grid crossed?", `${B.length} pieces`); line(S2, B, C.good); S2 = panel(2, "Drawn by an artist", `${all.length} pieces, any grid`); line(S2, all, C.me); dots(S2, [...BODY, ...(cape ? CAPE : [])], C.me, 3.4);
        say.innerHTML = (cape ? "<b>The cape vanishes on the left:</b> it has no inside, so no corner of the grid notices it. Marking where the grid lines are crossed keeps it. " : "<b>Without the cape both grids work.</b> ") + "Both still chop straight parts into many small pieces. An artist spends points only where the outline bends."; };
      return listen(model, ["n", "cape"], draw);
    } };
    """
    )
    _css = BASE_CSS
    n = traitlets.Int(16).tag(sync=True)
    cape = traitlets.Bool(True).tag(sync=True)


@app.class_definition(hide_code=True)
class Words(anywidget.AnyWidget):
    """Pick a prompt and see which of 16 bears fit it, when the words are read as a heap or tied together."""

    _esm = (
        BASE
        + STAGE
        + ENGINE
        + WORLD
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), bar2 = div("bar"), say = div("say"), pickers = ["fur", "pack"].map(k => toggle(model, k, HUES.map(([n], i) => [i, n]))), [tb, sb] = toggle(model, "heap", [[true, "a heap of words"], [false, "words tied to their thing"]]), cells = Array.from({ length: 16 }, () => frame("", 74)), six = Array.from({ length: 6 }, () => frame("", 74)); let shots = null, tries = 0;
      const word = t => { const s = document.createElement("span"); s.textContent = t; s.style.margin = "0 6px"; return s; }, grid4 = div("shots tight"); grid4.style.cssText = "display:grid;grid-template-columns:repeat(4,76px)"; grid4.append(...cells); const right = div(""), drawn = div("shots tight"); drawn.style.cssText = "display:grid;grid-template-columns:repeat(3,76px)"; drawn.append(...six); const cap = document.createElement("figcaption"); cap.textContent = "six bears drawn with these chances"; right.append(drawn, cap, button("Draw six more", () => { tries++; draw(); })); const both = row(grid4, right); both.style.gap = "28px";
      bar.append(word("a bear with"), pickers[0][0], word("fur and a"), pickers[1][0], word("backpack")); bar2.append(word("read as"), tb); box.append(bar, bar2, both, say); el.append(box);
      const draw = () => { [...pickers, [0, sb]].forEach(p => p[1]()); shots = shots || cells.map((_, k) => photo(bear({ fur: HUES[k >> 2][1], pack: HUES[k & 3][1], scarf: "#8a8f98" }), 2.25, .3, 40)); const f = model.get("fur"), p = model.get("pack"), heap = model.get("heap"), w = fits(f, p, heap); cells.forEach((c, k) => { c.show(shots[k]); c.cap.textContent = w[k] < .005 ? "0%" : `${Math.round(100 * w[k])}%`; c.cv.style.opacity = .25 + .75 * Math.min(1, w[k] * 2.5); c.cv.style.borderColor = w[k] > .2 ? C.good : ""; c.cv.style.borderWidth = w[k] > .2 ? "3px" : "1px"; }); const R = rng(5 + tries); six.forEach(c => { let u = R.u(), k = w.findIndex(v => (u -= v) < 0); if (k < 0) k = 0; c.show(shots[k]); const ok = k === f * 4 + p; c.cap.textContent = ok ? "✓ as asked" : "✗ wrong"; });
        const a = HUES[f][0], b = HUES[p][0], pc = v => `${Math.round(100 * v)}%`; say.innerHTML = f === p ? `<b>Both words are "${a}", so nothing can be swapped.</b> Even a heap gets this right. Pick two different colours.` : heap ? `<b>${pc(w[f * 4 + p])} for the bear you asked for, ${pc(w[p * 4 + f])} for its swapped twin.</b> The heap {${a}, bear, ${b}, backpack} is the same for both.` : `<b>${pc(w[f * 4 + p])} for the bear you asked for.</b> "${a} fur" and "${b} backpack" are now two separate facts, and the twin has neither.`; };
      return listen(model, ["fur", "pack", "heap"], draw);
    } };
    """
    )
    _css = BASE_CSS
    fur = traitlets.Int(0).tag(sync=True)
    pack = traitlets.Int(1).tag(sync=True)
    heap = traitlets.Bool(True).tag(sync=True)


@app.class_definition(hide_code=True)
class Paint(anywidget.AnyWidget):
    """Move the lamp around a bear whose colours came from a photo, and around one with separate materials."""

    _esm = (
        BASE
        + STAGE
        + ENGINE
        + WORLD
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), say = div("say"), ring = make("svg", { viewBox: "0 0 170 170", style: "width:150px" }), toy = bear(), AZ0 = .55, EYE0 = axes(AZ0, .3).f, OLD = -.35, [kb, ks] = knobs(model, [["metal", "metal", 0, 100, 10, v => v + "%"], ["rough", "roughness", 10, 100, 10, v => v + "%"]]), shots = ["colours copied from a photo", "separate materials"].map(t => frame(t, 190)), maps = ["paint", "metal", "roughness"].map(t => frame(t, 74));
      const sun = make("circle", { r: 11, fill: C.gold, class: "handle", tabindex: 0, role: "slider", "aria-label": "Lamp direction" }), old = make("circle", { r: 5, fill: "none", stroke: C.old, "stroke-width": 2 }), put = a => { model.set("lamp", Math.round((a % TAU + TAU) % TAU * 100) / 100); model.save_changes(); }, xy = a => [85 + 62 * Math.sin(a - AZ0), 85 + 62 * Math.cos(a - AZ0)]; const label = (x, y, t) => ring.append(make("text", { x, y, "text-anchor": "middle" }, t)); ring.append(make("circle", { cx: 85, cy: 85, r: 62, fill: "none", stroke: "#8a8f9866" })); label(85, 82, "bear"); label(85, 97, "from above"); label(85, 168, "camera"); ring.append(old, sun); follow(ring, sun, (x, y) => put(AZ0 + Math.atan2(x - 85, y - 85))); arrows(sun, (dx, dy) => put(model.get("lamp") + .15 * (dx + dy)));
      const figs = row(...shots); box.append(kb, row(ring, figs), row(...maps), say); el.append(box);
      const draw = () => { ks(); const lamp = model.get("lamp"), m = model.get("metal") / 100, ro = model.get("rough") / 100, l = lampAt(lamp), l0 = lampAt(OLD), of = k => k >= 5 && k <= 7 ? [0, .3] : [m, ro], ray = flat(AZ0, .3), dull = n => .3 + .75 * Math.max(0, dot3(n, l)); [[sun, lamp], [old, OLD]].forEach(([c, a]) => { const [x, y] = xy(a); c.setAttribute("cx", x); c.setAttribute("cy", y); });
        const full = (n, k, L) => surface(toy[k][2], ...of(k), n, EYE0, L); shots[0].show(trace(toy, ray, (k, p, n) => full(n, k, l0).map(v => Math.min(1, v * dull(n))), WHITE, 72)); shots[1].show(trace(toy, ray, (k, p, n) => full(n, k, l), WHITE, 72)); maps[0].show(trace(toy, ray, k => toy[k][2], WHITE, 40)); [0, 1].forEach(i => maps[i + 1].show(trace(toy, ray, k => { const v = of(k)[i]; return [v, v, v]; }, WHITE, 40)));
        const off = Math.abs(((lamp - OLD + Math.PI) % TAU + TAU) % TAU - Math.PI); say.innerHTML = off < .5 ? "<b>The lamp is near where the photo was taken (grey ring).</b> The copied colours look plausible here, only too dark and too contrasty, because the light counts twice." : "<b>The copied colours carry the old light with them.</b> Shadows and shine from the photo stay on the left bear wherever the lamp goes. On the right the light is worked out anew from three simple maps."; };
      return listen(model, ["lamp", "metal", "rough"], draw);
    } };
    """
    )
    _css = BASE_CSS
    lamp = traitlets.Float(2.1).tag(sync=True)
    metal = traitlets.Int(80).tag(sync=True)
    rough = traitlets.Int(30).tag(sync=True)


@app.class_definition(hide_code=True)
class Parts(anywidget.AnyWidget):
    """Pull a bear apart: once by cutting its surface, once by generating whole parts."""

    _esm = (
        BASE
        + STAGE
        + ENGINE
        + WORLD
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), say = div("say"), toy = bear(), [ta, sa] = toggle(model, "whole", [[false, "cut the surface"], [true, "generate whole parts"]]), [kb, ks] = knobs(model, [["gap", "pull apart", 0, 100, 10, v => v + "%"]]), cv = turntable("drag to turn", 300, a => apart(toy, model.get("gap") / 100, model.get("whole"), a, .55, 84), 2.2); bar.append(ta, kb); box.append(bar, row(cv), say); el.append(box);
      const draw = () => { sa(); ks(); cv.draw(); const g = model.get("gap"); say.innerHTML = g < 10 ? "<b>Together, nobody can see a difference.</b> That is why a picture, or one fused mesh, doesn't tell you what is inside." : model.get("whole") ? "<b>Four whole parts.</b> The generator made up the surfaces where they used to touch, so each can be moved, recoloured or thrown away." : "<b>Four empty shells.</b> A cut can only share out the surface that was visible. Where parts touched, there is a hole."; };
      return listen(model, ["gap", "whole"], draw);
    } };
    """
    )
    _css = BASE_CSS
    gap = traitlets.Int(80).tag(sync=True)
    whole = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Film(anywidget.AnyWidget):
    """A hopping bear, drawn frame by frame or as one toy that moves. Look at it from the front and from behind."""

    _esm = (
        BASE
        + STAGE
        + ENGINE
        + WORLD
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), say = div("say"), [ta, sa] = toggle(model, "one", [[false, "every frame on its own"], [true, "one toy that moves"]]), R = rng(8), F = 8; let t = 0, stop = null;
      const LOOK = [["#d8433b", 0], ["#4aa3df", 0], ["#7d5bd0", 0], ["#3fae5a", 1]], luck = Array.from({ length: F }, () => LOOK[Math.floor(R.u() * 4)]), film = [false, true].map(one => Array.from({ length: F }, (_, k) => { const [pack, shape] = one ? LOOK[0] : luck[k], hop = Math.max(0, Math.sin(k / F * TAU)) * .22 - .08, tip = .07 * Math.sin(k / F * TAU + 1); return bear({ pack, shape }).map(([q, r, c], i) => [[q[0], q[1] + (GROUP[i] ? 0 : tip), q[2] * .86 + hop], r.map(v => v * .86), c]); }));
      const now = () => film[model.get("one") ? 1 : 0][t % F], video = frame("the video (front)", 150), mine = turntable("your view: drag to turn", 210, (a, e) => photo(now(), a, e, 48), 2.6), strip = Array.from({ length: F }, (_, k) => frame(`${k + 1}`, 62)); const all = () => { video.show(photo(now(), 0, .15, 40)); mine.draw(); strip.forEach((f, k) => { f.cv.style.borderColor = k === t % F ? C.me : ""; }); };
      const play = button("Play", () => { if (stop) { stop(); stop = null; play.textContent = "Play"; return; } play.textContent = "Pause"; stop = loop(() => { t++; all(); }, 130); }); bar.append(ta, play); box.append(bar, row(video, mine), row(...strip), say); el.append(box);
      const draw = () => { sa(); const f = film[model.get("one") ? 1 : 0]; strip.forEach((c, k) => c.show(photo(f[k], 2.6, .3, 26))); all(); say.innerHTML = model.get("one") ? "<b>The same bear in every frame.</b> Only its pose changes, so what the camera can't see can't flicker either." : "<b>The video looks perfect, but the back flickers.</b> The front view doesn't show the backpack, so every frame invents its own. The strip shows each frame from behind."; };
      const off = listen(model, ["one"], draw); return () => { off && off(); if (stop) stop(); };
    } };
    """
    )
    _css = BASE_CSS
    one = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Skin(anywidget.AnyWidget):
    """Bend a bear's arm. Each point of the outline follows a mix of two bones."""

    _esm = (
        BASE
        + STAGE
        + SKIN
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "60 0 440 290", style: "width:460px" }), say = div("say"), [ta, sa] = toggle(model, "near", [[true, "follow the nearest bone"], [false, "follow the skin"]]); bar.append(ta); box.append(bar, svg, say); el.append(box);
      const put = d => { model.set("deg", Math.round(clamp(d, 0, 150))); model.save_changes(); }, g = make("g"), hand = make("circle", { r: 9, fill: C.me, class: "handle", tabindex: 0, role: "slider", "aria-label": "Bend the arm" }), base = Math.atan2(ELBOW[1] - SHOULDER[1], ELBOW[0] - SHOULDER[0]); svg.append(g, hand); follow(svg, hand, (x, y) => { let d = (base - Math.atan2(y - SHOULDER[1], x - SHOULDER[0])) * 180 / Math.PI; if (d < -100) d += 360; put(d); }); arrows(hand, (dx, dy) => put(model.get("deg") + 5 * (dx - dy)));
      const draw = () => { sa(); const d = model.get("deg"), near = model.get("near"), w = follows(near), p = bend(d, w), a = -d * Math.PI / 180, turn = q => { const x = q[0] - SHOULDER[0], y = q[1] - SHOULDER[1]; return [SHOULDER[0] + Math.cos(a) * x - Math.sin(a) * y, SHOULDER[1] + Math.sin(a) * x + Math.cos(a) * y]; }, h = turn(ELBOW); g.replaceChildren(); hand.setAttribute("cx", h[0]); hand.setAttribute("cy", h[1]);
        [[200, 62, 58, 52], [158, 22, 17, 17], [242, 22, 17, 17]].forEach(([cx, cy, rx, ry]) => g.append(make("ellipse", { cx, cy, rx, ry, fill: "#d99a4e" }))); [[182, 56], [218, 56]].forEach(([cx, cy]) => g.append(make("circle", { cx, cy, r: 5, fill: "#2a2a2e" }))); g.append(make("polygon", { points: path(p), fill: "#d99a4e", "fill-opacity": .8, "stroke-linejoin": "round" }));
        p.forEach((q, i) => { const n = p[(i + 1) % p.length]; g.append(make("line", { x1: q[0], y1: q[1], x2: n[0], y2: n[1], stroke: w[i] > .5 ? C.me : C.old, "stroke-width": 1.5 + 3 * Math.abs(w[i] - .5) * 2, "stroke-linecap": "round" })); }); g.append(make("line", { x1: 200, y1: 120, x2: 200, y2: 225, stroke: C.old, "stroke-width": 3, "stroke-dasharray": "5 5" }), make("line", { x1: SHOULDER[0], y1: SHOULDER[1], x2: h[0], y2: h[1], stroke: C.me, "stroke-width": 3, "stroke-dasharray": "5 5" })); [[360, 262, "blue: follows the arm", C.me], [360, 280, "grey: follows the body", C.old]].forEach(([x, y, t, c]) => { g.append(make("rect", { x: x - 14, y: y - 9, width: 9, height: 9, fill: c, rx: 2 }), make("text", { x, y }, t)); });
        say.innerHTML = d < 15 ? "<b>At rest both look the same.</b> Drag the hand up." : near ? "<b>The belly sticks to the arm.</b> It hung close to the arm bone, so nearness alone counts it as arm." : "<b>Only the arm moves.</b> From the hand to the belly it is a long walk over the skin, so the belly belongs to the body, however close it hangs."; };
      return listen(model, ["deg", "near"], draw);
    } };
    """
    )
    _css = BASE_CSS
    deg = traitlets.Int(85).tag(sync=True)
    near = traitlets.Bool(True).tag(sync=True)


@app.class_definition(hide_code=True)
class Scene(anywidget.AnyWidget):
    """Slide three toys along their lines of sight. The photo stays the same, the room doesn't."""

    _esm = (
        BASE
        + STAGE
        + ENGINE
        + WORLD
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 250" }), say = div("say"), EYES = [0, 0, EYE], own = lens(EYES, [6, .3, .75], .42), side = lens([5.6, -13, 3], [5.6, 0, 1.1], .36), a = frame("the only photo", 200), b = frame("the same room from the side", 260), put = (i, k) => { const v = [...model.get("far")]; v[i] = Math.round(clamp(k, .45, 1.35) * 100) / 100; model.set("far", v); model.save_changes(); }, X = x => 50 + 58 * x, Y = z => 170 - 58 * z; const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); }; const COL = ["#d99a4e", "#8a6fd0", "#8d9aa6"];
      bar.append(button("Set them on the floor", () => { model.set("far", [1, 1, 1]); model.save_changes(); }), button("Guess again", () => { const R = rng(model.get("far").reduce((s, v) => s * 7 + v * 100, 3) | 0); model.set("far", [0, 1, 2].map(() => Math.round((R.u() < .5 ? .5 + .3 * R.u() : 1.12 + .2 * R.u()) * 100) / 100)); model.save_changes(); })); box.append(bar, row(a, b), svg, say); el.append(box); let shown = false;
      const g = make("g"), grips = SPOTS.map(([x, y, s], i) => { const c = make("ellipse", { fill: COL[i], class: "handle", tabindex: 0, role: "slider", "aria-label": `Distance of toy ${i + 1}` }), z = .89 * s; follow(svg, c, (px, py) => { const u = (px - 50) / 58, v = (170 - py) / 58 - EYE, dz = z - EYE; put(i, (u * x + v * dz) / (x * x + dz * dz)); }); arrows(c, (dx, dy) => put(i, model.get("far")[i] + .05 * (dx - dy))); return c; }); svg.append(g, ...[...grips].reverse());
      const draw = () => { const ks = model.get("far"); if (!shown) { a.show(snap([1, 1, 1], own, 72, false)); shown = true; } b.show(snap(ks, side, 84, true)); g.replaceChildren(); const put2 = (n, at, t) => g.append(make(n, at, t)); put2("rect", { x: 0, y: Y(0), width: 740, height: 80, fill: "#8a8f98", "fill-opacity": .18 }); put2("text", { x: 12, y: Y(0) + 72 }, "below the floor"); put2("text", { x: 10, y: 16, class: "big" }, "Side view: drag a toy along its line of sight"); put2("path", { d: `M${X(0) - 26},${Y(EYE) - 9}v18l26,-9z`, fill: C.old }); let bad = 0;
        SPOTS.forEach(([x, y, s], i) => { const { at, s: q, foot } = placed(i, ks[i]), dx = x, dz = .89 * s - EYE, m = 1.4; put2("line", { x1: X(0), y1: Y(EYE), x2: X(dx * m), y2: Y(EYE + dz * m), stroke: COL[i], "stroke-width": 1.5, "stroke-dasharray": "4 5" }); grips[i].setAttribute("cx", X(at[0])); grips[i].setAttribute("cy", Y(at[2])); grips[i].setAttribute("rx", 58 * .42 * q); grips[i].setAttribute("ry", 58 * .89 * q); if (Math.abs(foot) > .08) bad++; });
        const how = ks.map((k, i) => { const f = placed(i, k).foot; return Math.abs(f) <= .08 ? "stands" : f > 0 ? "floats" : "sinks"; }); say.innerHTML = bad ? `<b>Toy by toy: ${how.join(", ")}.</b> Yet the photo would look exactly the same, because nearer also means smaller. One picture can't tell a small near toy from a big far one.` : "<b>All three stand on the floor.</b> For each line of sight only one distance does that, so the floor fixes the size as well."; };
      return listen(model, ["far"], draw);
    } };
    """
    )
    _css = BASE_CSS
    far = traitlets.List([0.62, 1.2, 0.7]).tag(sync=True)


@app.class_definition(hide_code=True)
class Family(anywidget.AnyWidget):
    """A timeline of 3D generators. Pick one to see what it borrowed, what it fixed and what it left open."""

    _esm = (
        BASE
        + GENS
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 426" }), say = div("say"); const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); }; box.append(svg, say); el.append(box); const LANE = ["Learn whole shapes", "Pull a shape with an image model", "Draw views, then build", "Beyond one still object"], CO = [C.good, C.gold, C.me, C.old], X = y => 52 + 640 * (y - 2016) / 11 * (y < 2022 ? .55 : 1) + (y < 2022 ? 0 : 0), pos = y => y < 2022 ? 40 + 26 * (y - 2016) : 196 + 104 * (y - 2022);
      const draw = () => { svg.replaceChildren(); const now = model.get("pick"); LANE.forEach((l, i) => { R(8, 28 + i * 96, 724, 84, CO[i], .08); T(16, 44 + i * 96, l, { class: "ink2", style: "font-weight:600" }); }); [[2016, "2016"], [2020, "2020"], [2022, "2022"], [2023, "2023"], [2024, "2024"], [2025, "2025"], [2026, "2026"], [2027, "2027"]].forEach(([y, s]) => { svg.append(make("line", { x1: pos(y), x2: pos(y), y1: 24, y2: 404, class: "grid" })); T(pos(y), 418, s, { "text-anchor": "middle" }); }); const at = i => [pos(GENS[i].y), 62 + GENS[i].lane * 96 + (GENS[i].row || 0) * 18]; GENS.forEach((g, i) => (g.from || []).forEach(n => { const j = GENS.findIndex(q => q.n === n); if (i !== now && j !== now) return; const [a, b] = at(j), [c, d] = at(i); svg.append(make("path", { d: `M${a},${b}C${(a + c) / 2},${b} ${(a + c) / 2},${d} ${c},${d}`, fill: "none", stroke: "#8a8f98", "stroke-width": 2 })); }));
        GENS.forEach((g, i) => { const [x, y] = at(i), on = i === now, k = make("g", { style: "cursor:pointer", tabindex: 0, role: "button", "aria-label": g.n, "aria-pressed": on }); k.append(make("circle", { cx: x, cy: y, r: on ? 8 : 5.5, fill: CO[g.lane] }), make("text", { x: g.y > 2026.4 ? x - 11 : x + 11, "text-anchor": g.y > 2026.4 ? "end" : "start", y: y + 4, class: on ? "ink2 halo" : "halo", style: on ? "font-weight:700" : "" }, g.n)); const go = () => set("pick", i); k.addEventListener("click", go); k.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } }); svg.append(k); });
        const g = GENS[now]; say.innerHTML = `<b><a href="${g.url}" target="_blank" rel="noopener">${g.n}</a>, ${Math.floor(g.y)}.</b> ${g.what}<br><b style="color:${C.good}">Better:</b> ${g.better}<br><b style="color:${C.bad}">Still open:</b> ${g.open}<br><b>Time:</b> ${g.time}`; };
      return listen(model, ["pick"], draw);
    } };
    """
    )
    _css = BASE_CSS
    pick = traitlets.Int(4).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Making 3D models with AI: from score distillation to native 3D

    Image generators learned from billions of pictures. There is no such pile of 3D models. This page follows the ways around that problem, from fitting one shape to photos up to today's generators, and shows **what each step fixed**.

    Everything runs live on a tiny world of toy bears, 26 pixels wide. Each bear carries something **on its back that you can't see from the front**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Fit a shape<br/>to photos"] -->|"swap the photo<br/>for a model's guess"| B["2. Score distillation<br/>(SDS)"]
        B -->|"the guesser<br/>has habits"| C["3. Two faces, mud,<br/>and the repairs"]
        C -->|"agree on the views<br/>before building"| D["4. Draw views,<br/>then build at once"]
        D -->|"skip the photos"| E["5. Learn shapes<br/>themselves"]
        E -->|"one toy is<br/>not a world"| F["6–10. Words, paint, parts,<br/>movement, scenes"]
        E -.->|"still checked<br/>by rendering"| A
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: improving something step by step": mo.md(r"""
            Say a number $\theta$ should make the error $E = \frac12 (\theta - 3)^2$ small. Its slope is $\theta - 3$, so step the other way: $\theta \leftarrow \theta - 0.1\,(\theta - 3)$. From 0 you get 0.3, 0.57, 0.81 … towards 3. This is **gradient descent**. It works the same with a million numbers, each with its own slope.
            """),
            "Optional refresher: noise, and models that remove it": mo.md(r"""
            Mix a picture $x$ with random dots $\varepsilon$: $x_t = \alpha x + \sigma \varepsilon$, where $\alpha^2 + \sigma^2 = 1$. A **diffusion model** is trained to look at $x_t$ and guess the noise, $\hat\varepsilon$. That is the same as guessing the clean picture: $\hat x = (x_t - \sigma \hat\varepsilon)/\alpha$.

            With much noise many pictures are possible, and the best guess is their blend. With little noise the guess is sharp. Removing noise bit by bit turns pure noise into a new picture.
            """),
            "Optional refresher: weighted averages": mo.md(r"""
            Values 10 and 20 with weights 0.7 and 0.3 average to $0.7 \cdot 10 + 0.3 \cdot 20 = 13$. If the weights add up to 1, the result always lies between the smallest and the largest value.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. A shape is whatever explains its photos

    Fill space with cells that are more or less solid, each with a colour. To take a photo, send a ray through each pixel and let every cell take its share of the light that is left.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Ray())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Let cell $i$ stop a fraction $a_i$ of the light that reaches it. How much does each cell add to the pixel?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"T_1 = 1, \quad T_{i+1} = T_i (1 - a_i)",
                "T is the light left. Each cell lets the rest through.",
            ),
            (
                r"w_i = T_i \, a_i = T_i - T_{i+1}",
                "The share cell i takes is what is missing after it.",
            ),
            (
                r"\sum_{i=1}^{n} w_i = T_1 - T_{n+1} = 1 - T_{n+1}",
                "Add them all: neighbours cancel, and only the ends stay.",
            ),
            (
                r"\sum_i w_i + T_{n+1} = 1",
                "Shares plus the light that reaches the wall are always 100%. The pixel is a weighted average of colours.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Nothing jumps here, so a wrong pixel tells every cell which way to change. Render, compare with the photo, nudge, repeat: that is [NeRF](https://arxiv.org/abs/2003.08934) (2020). Click the ring to add or remove cameras.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Fit())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **What stores the shape?** The fitting idea stays the same, but the choice decides speed and quality.

    | Form | Idea | Good at | Trouble |
    | :--- | :--- | :--- | :--- |
    | Cells (voxels) | a block of numbers | simple | grows with the cube of the size |
    | Neural field (NeRF) | a small network answers "what is at this point?" | smooth, compact | slow to render |
    | Splats ([2023](https://arxiv.org/abs/2308.04079)) | thousands of soft coloured blobs | very fast to render | no real surface |
    | Triangles (mesh) | corners and faces | what games and films use | hard to learn: how many corners, and which are joined? |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. No photos? Ask an image model

    Fitting needs photos of a thing that doesn't exist yet. [Dream Fields](https://arxiv.org/abs/2112.01455) (2021) asked a network "does this picture match the text?", but a score is a thin hint. [DreamFusion](https://arxiv.org/abs/2209.14988) (2022) had a better idea, **score distillation sampling (SDS)**: blur your render with noise, let an image model clean it up, and treat **the cleaned picture as the photo**.

    Our image model is an album of four bears plus the exact best noise remover for it. It is told where the camera is. *Play with 95% noise for a moment, then lower the slider while it runs.*
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Distil())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The paper writes the update with noise guesses, $\hat\varepsilon - \varepsilon$. Why is that a pull towards the clean guess?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"x_t = \alpha x + \sigma \varepsilon", "Add known noise ε to the render x."),
            (
                r"\hat x = \frac{x_t - \sigma \hat\varepsilon}{\alpha} \;\Rightarrow\; \hat\varepsilon = \frac{x_t - \alpha \hat x}{\sigma}",
                "The model's noise guess and its clean guess are the same information.",
            ),
            (
                r"\hat\varepsilon - \varepsilon = \frac{\alpha x + \sigma\varepsilon - \alpha\hat x}{\sigma} - \varepsilon",
                "Put in the first line.",
            ),
            (
                r"\hat\varepsilon - \varepsilon = \frac{\alpha}{\sigma}\,(x - \hat x)",
                "The noise cancels. This is the slope of ½|x − x̂|² with x̂ held still, times α/σ: exactly photo fitting.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    "Held still" hides a shortcut. The guess depends on the render, so the full slope would also pass through the image model. The authors found that part costly and unreliable, and **dropped it**. The model acts as a critic that is only asked, never trained.

    One render can be fooled, but the camera moves at every step. A shape that satisfies the critic from **every** side has to be a real shape. That is the whole trick: 3D knowledge out of a model that has only seen pictures.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("The same experiment in PyTorch. The key line is `images.backward(pull)`:"),
            mo.ui.tabs(
                {
                    "Distil": mo.md(f"```python\n{part('def distil', 'def nearest_photo')}\n```"),
                    "Clean guess": mo.md(
                        f"```python\n{part('def clean_guess', '# ---- three ways')}\n```"
                    ),
                    "Render": mo.md(
                        f"```python\n{part('def render', '# ---- the image model')}\n```"
                    ),
                    "Fit photos": mo.md(f"```python\n{part('def fit_photos', 'def distil')}\n```"),
                }
            ),
            mo.download(
                CODE.encode(), filename="tiny3d.py", label="Download tiny3d.py (needs PyTorch)"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Your turn.** This SDS update pulls the wrong way, and it forgets that the noise was ours. Fix it.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        value=dedent(
            """
            def sds_change(render, noise, guess_noise, alpha, sigma, rate):
                # render, noise: lists of numbers, one per pixel
                # guess_noise(noisy) returns the model's guess of the noise
                noisy = [alpha * x + sigma * e for x, e in zip(render, noise)]
                guess = guess_noise(noisy)
                return [x + rate * g for x, g in zip(render, guess)]
            """
        ).strip(),
        language="python",
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    def _model(target):  # an image model that knows a single picture
        return lambda noisy: [(n - 0.8 * t) / 0.6 for n, t in zip(noisy, target, strict=True)]

    _cases = [
        ("pulls towards the picture", [0.0, 1.0], [0.5, -0.5], [1.0, 1.0]),
        ("stays when it is already right", [0.3, 0.7], [1.0, -2.0], [0.3, 0.7]),
        ("the noise itself leaves no trace", [0.5], [3.0], [0.5]),
    ]
    _want = [
        [x - 0.3 * (0.8 / 0.6) * (x - t) for x, t in zip(r, to, strict=True)]
        for _, r, _, to in _cases
    ]
    try:
        _got = run_reader_code(
            editor.value,
            "sds_change",
            [(list(r), list(e), _model(to), 0.8, 0.6, 0.3) for _, r, e, to in _cases],
        )
        _right = [
            len(got) == len(want) and all(abs(g - x) < 1e-9 for g, x in zip(got, want, strict=True))
            for got, want in zip(_got, _want, strict=True)
        ]
        _text = "\n".join(
            f"- {'✅' if ok else '❌'} {name}: gives `{[round(g, 2) for g in got]}`, expected `{[round(x, 2) for x in want]}`"
            for (name, *_), got, want, ok in zip(_cases, _got, _want, _right, strict=True)
        ) + ("\n\n**All correct.** You wrote the heart of DreamFusion." if all(_right) else "")
    except Exception as error:  # noqa: BLE001
        _text = f"Your code stopped with: `{type(error).__name__}: {error}`"
    mo.md(_text)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. The guesser has habits

    ### Habit 1: it likes fronts

    People photograph faces, not backs of heads. Here the image model is **not told** where the camera is, and its album is mostly fronts.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Faces())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This is the **Janus problem**, named after the Roman god with two faces. DreamFusion added "front view" or "back view" to the text, which helps a little. Models retrained to take the camera as an input help much more: [Zero-1-to-3](https://arxiv.org/abs/2303.11328), [MVDream](https://arxiv.org/abs/2308.16512).

    ### Habit 2: it blends

    Now the camera is known, the album holds four different bears, and four runs start from different random shapes. You might expect four different results.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Crowd())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Why does every run end up in the same place? Take one pixel. Suppose the album's values form a bell curve with centre $\mu$ and spread $s$. The best clean guess is then $\hat x = \mu + k\,(x_t - \alpha\mu)$ with $k = \frac{\alpha s^2}{\alpha^2 s^2 + \sigma^2}$.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\hat x = \mu + k\,(\alpha x + \sigma\varepsilon - \alpha\mu)",
                "Put in the noisy render.",
            ),
            (r"\text{average of } \hat x = \mu + k\alpha\,(x - \mu)", "The noise averages to 0."),
            (
                r"x - \hat x \;\to\; (1 - k\alpha)(x - \mu)",
                "The average SDS pull. Since 0 < kα < 1, it always points at μ.",
            ),
            (r"\text{SDS: } x \to \mu", "Every run ends at the centre. The spread s is lost."),
            (
                r"\hat x_{own} = m + k'(x_t - \alpha m)",
                "VSD asks a second model that knows only your own renders, with centre m and spread s'.",
            ),
            (
                r"\hat x_{own} = \hat x \iff m = \mu,\; k' = k",
                "For every noisy picture at once. So the pull stops only when your group has the album's centre and spread: k' = k means s' = s.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This is **variational score distillation** ([ProlificDreamer](https://arxiv.org/abs/2305.16213), 2023). In practice the second model is a lightly retrained copy of the image model. With a single exact toy, "your own renders" are just the render itself, and VSD turns back into SDS.

    **Guidance** is the other lever: exaggerate the difference between "a bear" and "any picture". It sharpens the blend but pushes colours past anything real. Try the slider above.

    | Repair | Fixes | What it does |
    | :--- | :--- | :--- |
    | [Magic3D](https://arxiv.org/abs/2211.10440) | coarse detail | coarse shape first, then a mesh with a sharper image model |
    | Falling noise, as in ProlificDreamer | muddy detail | much noise early for the shape, little noise later for detail |
    | [SDS via DDIM](https://arxiv.org/abs/2405.15891) | over-smoothing | uses the noise the model itself would expect, not fresh random noise |
    | [Classifier score](https://arxiv.org/abs/2310.19415) | weak signal | keeps only the guidance part of the pull |
    | [DreamGaussian](https://arxiv.org/abs/2309.16653) | hours of waiting | splats instead of a NeRF: about 2 minutes |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. Agree on the views, then build once

    All of section 3 fights over one shape for thousands of steps. Why not settle what every side looks like **first**?

    Start with the fastest idea: a network that looks at one photo and outputs the shape directly, as [LRM](https://arxiv.org/abs/2311.04400) does in 5 seconds. What should it say about the side it can't see?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(BestGuess())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"E(g) = \sum_i p_i (y_i - g)^2",
                "One pixel. The truth is yᵢ with chance pᵢ, and the network must answer one number g.",
            ),
            (r"\frac{dE}{dg} = -2 \sum_i p_i (y_i - g) = 0", "At the best answer the slope is 0."),
            (
                r"g = \sum_i p_i \, y_i",
                "Because the chances add up to 1. The best single answer is the average.",
            ),
            (
                r"E(g) = E(\bar y) + (g - \bar y)^2",
                "Any other answer costs extra. So training on squared error teaches a network to blur what it can't know.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    LRM's authors saw exactly this: blurry textures on hidden sides, "likely producing averaged modes of the unseens". The cure is to **choose** before building: let an image generator draw the missing views, then build.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Views())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Drawing together is the idea of [MVDream](https://arxiv.org/abs/2308.16512): while noise is being removed, every view can look at the others. The builder no longer has to imagine anything, so one pass of a network is enough: [InstantMesh](https://arxiv.org/abs/2404.07191) goes from photo to mesh in about 10 seconds. (Our demo builds by photo fitting instead.)
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. Learn shapes themselves

    Pictures of a shape are a detour: they never show the inside, and small disagreements smear detail. By 2024 there were collections of hundreds of thousands of cleaned 3D models, enough to train on shapes directly. But in what form? A block of cells is mostly wasted.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Cells())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So modern generators work in **two stages**: first *which* cells the surface touches, then *what* is in each of them. [TRELLIS](https://arxiv.org/abs/2412.01506) does this with a 64³ grid, where about 20,000 of 262,144 cells are active. The other big family, from [VecSet](https://arxiv.org/abs/2301.11445) to [CLAY](https://arxiv.org/abs/2406.13897) and [Hunyuan3D 2](https://arxiv.org/abs/2501.12202), squeezes the whole shape into a set of number lists.

    Both then learn to turn noise into such codes, step by step. We trained a miniature on 2,800 random bears: one network makes the shape code, a second makes the colours.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Native())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Compare this with section 2. Score distillation pays for its thinking again for every toy. Here the thinking was paid **once, during training**, and a new toy costs a few steps. It also has no faces on the back, because it never saw a bear like that. (It is tiny, so the eyes are lost.)

    ### From blobs to real models

    A generated shape must end up as something artists can use. Two things went wrong for years. Change the grid and take the cape on and off.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Outline())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    - **Thin sheets.** "Inside or outside?" makes no sense for a cape or a leaf. [TRELLIS.2](https://arxiv.org/abs/2512.14692) stores where the surface *crosses* the grid (middle picture), together with materials such as metal and glass.
    - **Too many triangles.** [MeshGPT](https://arxiv.org/abs/2311.15475) writes triangles one by one like words. In 2026, [LATO](https://arxiv.org/abs/2603.06357) and [Meshy T2](https://arxiv.org/abs/2607.28675) began to produce corners and edges with flow matching, all at once.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## From one toy to a world

    Section 5 ends with one still toy. Games, films and robots need five more things.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        F["6. Words:<br/>what do you want?"] -->|"the right colour,<br/>as a real material"| G["7. Paint"]
        G -->|"one lump can't<br/>be opened"| H["8. Parts"]
        H -->|"parts<br/>can turn"| I["9. Movement"]
        I -->|"many things,<br/>one place"| J["10. Scenes"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 6. Say it in words

    A **text encoder** turns a prompt into numbers, and the generator looks at those numbers at every step. If the numbers lose something, no generator can bring it back. Here is the extreme case: a prompt read as a heap of words.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Words())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"e = r + f + b + p",
                "A heap: give each word (red, fur, blue, pack) a list of numbers and add them up.",
            ),
            (
                r"r + f + b + p = b + f + r + p",
                "Sums don't care about order, so the swapped prompt gives the same numbers.",
            ),
            (
                r"e = e_{twin} \;\Rightarrow\; \text{same chances}",
                "The generator sees only e. It can't know which of the two bears you meant.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Real encoders do keep word order, but some keep it badly. [CLIP](https://arxiv.org/abs/2103.00020) was trained only to tell which caption goes with which picture, and for that a heap of words often suffices. [Dream Fields](https://arxiv.org/abs/2112.01455) and [TRELLIS](https://arxiv.org/abs/2412.01506) use it; [DreamFusion](https://arxiv.org/abs/2209.14988)'s image model reads with a language model (T5) instead.

    [BLIP-3D](https://arxiv.org/abs/2612.04855) (2026) reads the prompt with a model trained on both language and pictures. Its authors report the right colour on the right part in 90% of such prompts, against 58% for TRELLIS.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 7. Paint that survives a new lamp

    Section 6 chose the colour, but a photo doesn't show colour alone. It shows colour **times light**. Drag the lamp: on the left, colours were copied from a photo; on the right, paint, metal and roughness are stored separately.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Paint())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Can a network at least work out the paint from one photo? Take a dull pixel of brightness $p$, with paint $c$ and light $L$.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"p = c \cdot L", "What the camera sees."),
            (
                r"p = \frac{c}{k} \cdot (k L)",
                "Holds for any k > 0: darker paint under a stronger lamp.",
            ),
            (
                r"\text{one photo: } (c, L) \text{ and } (c/k,\, kL) \text{ look the same}",
                "So one photo can never settle it. The network must have learned what is likely.",
            ),
            (
                r"c = p_1 / L_1 = p_2 / L_2",
                "In training we render the object ourselves under known lamps. Both pictures must give the same paint.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The last line is how [Hunyuan3D 2.1](https://arxiv.org/abs/2506.15442) learns: it sees one object under two lights and is punished if the paint differs.

    | Approach | How it paints | Weak spot |
    | :--- | :--- | :--- |
    | [TEXTure](https://arxiv.org/abs/2302.01721), [Text2Tex](https://arxiv.org/abs/2303.11396) (2023) | view by view with an image model; each area is kept, refined or newly painted | seams, and light painted in |
    | [Hunyuan3D 2.1](https://arxiv.org/abs/2506.15442) (2025) | all views at once, as paint, metal and roughness | hidden corners no view can see |
    | [TRELLIS.2](https://arxiv.org/abs/2512.14692) (2025) | materials, and even see-through glass, stored in the 3D cells | detail is limited by the cell size |
    | [Seed3D 2.0](https://arxiv.org/abs/2605.13862) (2026) | also asks a vision-language model what the thing is made of | closed; judged by its makers |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 8. Parts, not a lump

    A painted toy is still one closed skin. To swap the backpack or turn the head you need separate pieces. Pull the bear apart, then compare the two ways.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Parts())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    What lay hidden has to be **invented**, just like the back of the bear in section 4.

    | Approach | Order | Examples |
    | :--- | :--- | :--- |
    | Cut, then complete | make the whole, split it, fill in the hidden sides | [PartGen](https://arxiv.org/abs/2412.18608), [HoloPart](https://arxiv.org/abs/2504.07943) |
    | Plan, then fill | first a box for every part, then all parts at once | [OmniPart](https://arxiv.org/abs/2507.06165) |
    | All at once | every part has its own codes, and the parts look at each other | [PartCrafter](https://arxiv.org/abs/2506.05573) |

    Touching parts cause one more problem. A cell of TRELLIS.2 holds a single sheet of surface, but where two parts touch there are two. [KaiNinja](https://arxiv.org/abs/2609.15659) (2026) puts neighbouring parts into two separate grids.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 9. Movement

    Once there are parts, they can move. The obvious plan is to make a video and turn every frame into 3D. Press Play, then turn your view to the back.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Film())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So the better plan is **one shape plus a motion**. The question becomes: which point follows what? Animators put bones inside. Drag the bear's hand.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Skin())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Every point $p$ takes a weighted mix of where each bone would carry it. This is **skinning**, and it explains both a rule and a famous flaw.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"p' = \sum_i w_i \,(R_i\, p + t_i)",
                "Bone i turns by Rᵢ and shifts by tᵢ. The point follows it with weight wᵢ.",
            ),
            (
                r"R_i = 1,\; t_i = t \;\Rightarrow\; p' = \Big(\sum_i w_i\Big)(p + t)",
                "Carry the whole toy by t. Every point should land on p + t.",
            ),
            (
                r"\sum_i w_i = 1",
                "So the weights must add up to 1, or the toy grows or shrinks when it is only carried.",
            ),
            (
                r"\tfrac12 R_{\theta}\, p + \tfrac12 R_{-\theta}\, p = \cos\theta \; p",
                "The flaw: a point halfway between bones turned by +θ and −θ. The sideways parts cancel.",
            ),
            (
                r"\theta = 60^\circ \;\Rightarrow\; p' = \tfrac12 \, p",
                "It moves halfway to the joint. That is why simple characters get pinched elbows.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    | Approach | Idea | Trouble |
    | :--- | :--- | :--- |
    | [MAV3D](https://arxiv.org/abs/2301.11280), [4D-fy](https://arxiv.org/abs/2311.17984) (2023) | score distillation with image models for the shape and video models for the motion | slow; all habits of section 3 |
    | [DreamGaussian4D](https://arxiv.org/abs/2312.17142) (2023) | make a video, then bend one cloud of splats to follow it | one toy at a time, in minutes |
    | [L4GM](https://arxiv.org/abs/2406.10324) (2024) | a network goes from video to moving splats in a second | no skeleton to edit |
    | [MagicArticulate](https://arxiv.org/abs/2502.12135), [UniRig](https://arxiv.org/abs/2504.12451) (2025) | write a skeleton bone by bone, then the weights | needs a clean model |
    | [BLARM](https://arxiv.org/abs/2608.31113) (2026) | invents its own few moving pieces, without a skeleton | harder for an artist to edit |
    | [Ani4D](https://arxiv.org/abs/2612.06393) (2026) | reads a skeleton's pose from every frame of a video | needs a usable skeleton |

    The sticking belly is a current research problem: [TRoPE](https://arxiv.org/abs/2611.23933) (2026) tells the network how points are connected over the surface, not just how close they are.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 10. Whole scenes

    Now put several toys into one room, from one photo. Each toy can be generated on its own. But how big is it, and where does it stand?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Scene())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Place the camera at height $H$ above the floor. A point at distance $Z$, off to the side by $X$, appears at $x = X/Z$ in the photo (up to a constant).
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"x = \frac{X}{Z} = \frac{kX}{kZ}",
                "Move the toy k times as far and make it k times as big: the photo stays the same.",
            ),
            (
                r"\text{foot height} = H + k\,(0 - H) = H\,(1 - k)",
                "The right toy (k = 1) has its foot on the floor. Stretch its line of sight from the camera by k.",
            ),
            (
                r"H\,(1 - k) = 0 \iff k = 1",
                "Only one distance puts the foot on the floor. k < 1 floats, k > 1 sinks.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Real scenes need more such rules: things don't overlap, cups stand on tables, chairs face desks. Generators learn them by placing objects **together**.

    | Approach | How | Good for |
    | :--- | :--- | :--- |
    | [Text2Room](https://arxiv.org/abs/2303.11989) (2023) | draw a view, guess its depth, step sideways, fill the holes, repeat | rooms; but errors add up along the way |
    | [CAT3D](https://arxiv.org/abs/2405.10314) (2024) | draw many matching views, then fit a shape (sections 1 and 4) | any place you want to look at |
    | [HunyuanWorld](https://arxiv.org/abs/2507.21809) (2025) | draw the view all around you, split it into layers, give them depth | looking around; a video model extends it further out |
    | [FlashWorld](https://arxiv.org/abs/2510.13678) (2025) | make the splats themselves while the views are being drawn | seconds instead of minutes |
    | [MIDI](https://arxiv.org/abs/2412.03558) (2024) | generate all objects at once, each looking at the others | separate objects that fit together |
    | [SAM 3D](https://arxiv.org/abs/2511.16624) (2025) | shape, paint and place for any object you point at | cluttered real photos |
    | [GaussianGPT](https://arxiv.org/abs/2603.26661), [GaussianDiT](https://arxiv.org/abs/2612.02454) (2026) | generate a whole indoor scene of splats directly | rooms, without a detour through pictures |

    There are two camps. **Views and splats** give places to look at. **Separate objects** give things you can pick up. [Seed3D 2.0](https://arxiv.org/abs/2605.13862) aims at the second, for robots: a planned layout, parts, and joints that move.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## The whole story on one line

    Pick a method. The lines show what it builds on.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Family())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Times come from the papers and from different computers, so read them as "hours, minutes or seconds".

    **Where things stand (December 2026).** There is no neutral ranking. [TRELLIS.2](https://arxiv.org/abs/2512.14692) is a common open starting point: [BLIP-3D](https://arxiv.org/abs/2612.04855) builds on its codes and adds text and several photos as input. The strongest closed systems compare themselves in their own user studies, such as [Seed3D 2.0](https://arxiv.org/abs/2605.13862), covered in sections 7 and 10. [Direct3D-V3](https://arxiv.org/abs/2611.26511) asks whether the compressed codes are needed at all.

    | You have | Start with | Because |
    | :--- | :--- | :--- |
    | Many photos of a real thing | photo fitting (NeRF or splats) | nothing has to be invented |
    | One photo or a text, and want a usable model | a native generator such as TRELLIS.2 | seconds, a whole shape, materials |
    | An unusual style that only an image model knows | drawn views, then build | imagination comes from pictures |
    | An image model, no 3D data, and time | score distillation | needs nothing else, and can edit an existing shape |
    | A model that has to move | a native generator, then a skeleton (UniRig) | one shape, one motion, editable |
    | A place to walk through | drawn views and splats | looks matter more than separate objects |
    | A room a robot can use | objects placed together (MIDI, SAM 3D) | things can be picked up |
    | A game that needs few, clean triangles | a mesh generator | corners where an artist would put them |

    | What you see | Likely cause | Try |
    | :--- | :--- | :--- |
    | A second face at the back | the image model doesn't know the camera | a model that takes the camera as input |
    | Neon colours | guidance too strong | lower it, with VSD |
    | Every run looks alike and smooth | the pull goes to the average | VSD, falling noise |
    | Sharp front, blurry back | one answer for many possible backs | generate the views, then build |
    | Smeared or doubled detail | the views disagree | draw them together |
    | Thick leaves and capes | inside/outside grid | store surface crossings |
    | Colours land on the wrong part | the text encoder mixes up the words | a stronger language model, or a picture as input |
    | Looks wrong under a new lamp | light was painted into the colours | separate paint, metal and roughness |
    | Holes when taken apart | only the surface was cut | generate whole parts |
    | Skin sticks or stretches | weights follow nearness | weights that follow the surface |
    | Objects float or overlap | each was placed alone | use the floor; place them together |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Check yourself

    Drag each idea to the problem it solves.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Which problem does it solve?",
            left=[
                "Using a cleaned-up render as the target",
                "Telling the image model the camera",
                "Subtracting what your own renders look like",
                "Drawing all views together",
                "Choosing the active cells first",
            ],
            right=[
                "Most of a 3D grid is empty",
                "There are no photos of the object",
                "All runs give the same average",
                "Side and back views disagree",
                "A face on every side",
            ],
            correct_matches={0: 1, 1: 4, 2: 2, 3: 3, 4: 0},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="And beyond one still toy?",
            left=[
                "Tying each colour to its thing",
                "Training with two lamps",
                "Generating whole parts",
                "One shape plus a motion",
                "Setting toys on the floor",
            ],
            right=[
                "Near and small looks like far and big",
                "Shadows are painted into the colours",
                "Blue fur when you asked for a blue pack",
                "The hidden side flickers",
                "Holes where two pieces touched",
            ],
            correct_matches={0: 2, 1: 1, 2: 4, 3: 3, 4: 0},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** editing existing models, clothes and hair, and training a real generator of your own.

    **About the demos:** the bears are 26 pixels wide. In sections 2 to 4 the "image model" is an album with its exact best noise remover, not a trained network, so it can only repeat bears it has seen. Its problems are the known ones, but the strength at which they appear differs: our colours burn at guidance 2 to 4, while DreamFusion used 100. Only the generator in section 5 is trained. Sections 6 to 10 contain no network at all: they show the problem and the rule that solves it, computed exactly. The heap of words is an extreme case, and the shine in section 7 is a simplified formula. The spread proof assumes a bell curve. Papers' results are their authors' own.
    """)
    return


if __name__ == "__main__":
    app.run()
