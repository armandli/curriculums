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
# title = "Segment Anything: SAM 1 to SAM 3"
# summary = "Click a snail to cut it out, give the model a memory to follow it through a video, then find every snail by name."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Segment Anything: SAM 1 to SAM 3")

with app.setup:
    import sys
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: pink = what you ask (clicks, words), blue = the picture's map, violet = masks,
    # orange = memory, green = right, red = wrong.
    PINK, BLUE, VIOLET, ORANGE, GREY = "#d6409f", "#257de0", "#8b5cf6", "#e8650a", "#8a8f98"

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
    const C = { grey: "#8a8f98", prompt: "#d6409f", map: "#257de0", mask: "#8b5cf6", memory: "#e8650a", good: "#0f9d76", bad: "#e5383b" };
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

    BASE_CSS = """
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
    """

    SAM = r"""
    // The garden: same shapes as in the training program. Pictures are 64 x 64 x 3 numbers from 0 to 1.
    const S = 64, D = 40, G = 16, H = 4, RECENT = 4, PAINT = [[0.86, 0.22, 0.20], [0.95, 0.78, 0.18], [0.22, 0.42, 0.90]];
    const inside = (o, px, py) => {
      let u = (px - o.x) / o.s, v = (py - o.y) / o.s; const c = PAINT[o.c], q = (x, y, cx, cy, a, b) => ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 < 1;
      if (o.k === 0) { u *= o.f; if ((u + 0.1) ** 2 + (v + 0.05) ** 2 < 0.2) return [3, [0.98, 0.95, 0.86]]; if (u * u + v * v < 1) return [2, c];
        return q(u, v, 0.35, 0.85, 1.6, 0.38) || (u - 1.65) ** 2 + (v - 0.35) ** 2 < 0.2 ? [1, [0.80, 0.62, 0.45]] : null; }
      if (o.k === 1) return q(u, v, 0, -0.85, 0.65, 0.35) ? [2, [0.16, 0.36, 0.14]] : u * u + v * v < 1 ? [1, c] : null;
      const a = u * Math.cos(o.a) + v * Math.sin(o.a), b = v * Math.cos(o.a) - u * Math.sin(o.a);
      if (o.k === 2) return q(a, b, 0, 0, 1.9, 0.95) ? [1, c.map(x => x * (Math.abs(b) < 0.09 ? 0.55 : 0.85))] : null;
      return q(a, b, 0, 0, 1.3, 0.9) ? [1, [0.55, 0.55, 0.58]] : null;
    };
    // Returns the picture, and for every pixel which object is on top (index + 1) and which part of it.
    const paint = (objects, seed) => {
      const image = new Float32Array(S * S * 3), top = new Uint8Array(S * S), part = new Uint8Array(S * S);
      for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
        const i = y * S + x, X = x + 0.5, Y = y + 0.5, g = 0.05 * Math.sin(0.7 * X + 1.1 * Y + seed) + 0.04 * Math.sin(1.9 * X - 1.3 * Y + 2 * seed);
        let c = [0.40 + g, 0.55 + g, 0.32 + g];
        for (let j = objects.length - 1; j >= 0; j--) { const h = inside(objects[j], X, Y); if (h) { const l = 1 - 0.12 * (Y - objects[j].y) / objects[j].s; c = h[1].map(v => v * l); top[i] = j + 1; part[i] = h[0]; break; } }
        for (let k = 0; k < 3; k++) image[i * 3 + k] = Math.min(1, Math.max(0, c[k]));
      }
      return { image, top, part };
    };
    // The network. Every array is rows x columns, row by row.
    const unpack = text => {
      const out = {}; text.trim().split("\n").forEach(line => { const [name, shape, scale, data] = line.trim().split(" "), raw = atob(data), a = new Float32Array(raw.length);
        for (let i = 0; i < raw.length; i++) a[i] = (raw.charCodeAt(i) - 128) * scale; out[name] = a; out[name].shape = shape.split("x").map(Number); }); return out; };
    const sam = W => {
      const linear = (name, x, n) => { const w = W[name + ".weight"], b = W[name + ".bias"], [O, I] = w.shape, y = new Float32Array(n * O);
        for (let r = 0; r < n; r++) for (let o = 0; o < O; o++) { let s = b[o]; const p = r * I, q = o * I; for (let i = 0; i < I; i++) s += x[p + i] * w[q + i]; y[r * O + o] = s; } return y; };
      const norm = (name, x, n) => { const w = W[name + ".weight"], b = W[name + ".bias"], C = w.length, y = new Float32Array(n * C);
        for (let r = 0; r < n; r++) { let m = 0, v = 0; for (let i = 0; i < C; i++) m += x[r * C + i]; m /= C; for (let i = 0; i < C; i++) v += (x[r * C + i] - m) ** 2; v = 1 / Math.sqrt(v / C + 1e-5); for (let i = 0; i < C; i++) y[r * C + i] = (x[r * C + i] - m) * v * w[i] + b[i]; } return y; };
      const add = (a, b) => { const y = new Float32Array(a.length), n = b.length; for (let i = 0; i < y.length; i++) y[i] = a[i] + b[i % n]; return y; };
      const relu = x => { for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0; return x; }, sig = x => 1 / (1 + Math.exp(-x));
      const mlp = (name, x, n) => linear(name + ".2", relu(linear(name + ".0", x, n)), n);
      const attend = (name, q, k, v, n, m, see) => {
        const Q = linear(name + ".q", q, n), K = linear(name + ".k", k, m), V = linear(name + ".v", v, m), y = new Float32Array(n * D), d = D / H, row = new Float32Array(m), z = 1 / Math.sqrt(d);
        for (let h = 0; h < H; h++) for (let i = 0; i < n; i++) {
          let top = -1e9, sum = 0; const a = i * D + h * d;
          for (let j = 0; j < m; j++) { let s = 0; const b = j * D + h * d; for (let c = 0; c < d; c++) s += Q[a + c] * K[b + c]; row[j] = s * z; if (row[j] > top) top = row[j]; }
          for (let j = 0; j < m; j++) sum += row[j] = Math.exp(row[j] - top);
          for (let j = 0; j < m; j++) { const p = row[j] / sum; if (see) see(h, i, j, p); if (p > 1e-7) { const b = j * D + h * d; for (let c = 0; c < d; c++) y[a + c] += p * V[b + c]; } }
        }
        return linear(name + ".o", y, n); };
      const block = (name, x, n, pos, mem, m, where, see) => {
        let y = norm(name + ".n1", x, n), p = add(y, pos); x = add(x, attend(name + ".own", p, p, y, n, n));
        if (mem) x = add(x, attend(name + ".read", add(norm(name + ".n2", x, n), pos), where ? add(mem, where) : mem, mem, n, m, see));
        return add(x, mlp(name + ".think", norm(name + ".n3", x, n), n)); };
      const conv = (name, x, size, step) => { const w = W[name + ".weight"], b = W[name + ".bias"], [O, I] = w.shape, out = size / step, y = new Float32Array(out * out * O);
        for (let r = 0; r < out; r++) for (let c = 0; c < out; c++) for (let a = 0; a < 3; a++) { const yy = r * step + a - 1; if (yy < 0 || yy >= size) continue;
          for (let e = 0; e < 3; e++) { const xx = c * step + e - 1; if (xx < 0 || xx >= size) continue; const p = (yy * size + xx) * I; for (let o = 0; o < O; o++) { let s = 0; const q = o * I * 9 + a * 3 + e; for (let i = 0; i < I; i++) s += x[p + i] * w[q + i * 9]; y[(r * out + c) * O + o] += s; } } }
        for (let i = 0; i < y.length; i++) y[i] += b[i % O]; return y; };
      const grow = (x, size, C) => { const n = size * 2, y = new Float32Array(n * n * C); // bilinear, twice as large
        for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) { const v = Math.max(0, r / 2 - 0.25), u = Math.max(0, c / 2 - 0.25), a = Math.floor(v), b = Math.floor(u), a2 = Math.min(size - 1, a + 1), b2 = Math.min(size - 1, b + 1), f = v - a, g = u - b;
          for (let k = 0; k < C; k++) y[(r * n + c) * C + k] = (1 - f) * ((1 - g) * x[(a * size + b) * C + k] + g * x[(a * size + b2) * C + k]) + f * ((1 - g) * x[(a2 * size + b) * C + k] + g * x[(a2 * size + b2) * C + k]); } return y; };
      const place = (x, y) => { const w = W.waves, h = D / 2, out = new Float32Array(D); for (let i = 0; i < h; i++) { const a = 2 * Math.PI * ((2 * x - 1) * w[i] + (2 * y - 1) * w[h + i]); out[i] = Math.sin(a); out[h + i] = Math.cos(a); } return out; };
      const join = list => { const y = new Float32Array(list.reduce((s, a) => s + a.length, 0)); let i = 0; list.forEach(a => { y.set(a, i); i += a.length; }); return y; };
      const pos = join(Array.from({ length: G * G }, (_, i) => place((i % G + 0.5) / G, (Math.floor(i / G) + 0.5) / G))), none = new Float32Array(D), row = (name, i) => W[name + ".weight"].subarray(i * D, i * D + D);
      return {
        place, pos,
        encode(image) { // once per picture
          const fine = relu(norm("encoder.n1", conv("encoder.c1", image.map(v => v * 2 - 1), 64, 1), 4096)), middle = relu(norm("encoder.n2", conv("encoder.c2", fine, 64, 2), 1024));
          let x = conv("encoder.c3", middle, 32, 2); for (let b = 0; b < 3; b++) x = block("encoder.blocks." + b, x, 256, pos);
          return { map: norm("encoder.n3", x, 256), middle, fine, skip1: linear("decoder.skip1", middle, 1024), skip2: linear("decoder.skip2", fine, 4096) }; },
        recall(frame, bank, see) { // memory attention; bank: [{ map, pointer, slot }]
          if (!bank.length) return add(frame.map, W.no_memory);
          const mem = join(bank.map(b => add(join([b.map, b.pointer]), row("slot", b.slot)))), where = join(bank.map(() => join([pos, none])));
          let x = frame.map; for (let b = 0; b < 2; b++) x = block("recall." + b, x, 256, pos, mem, bank.length * 257, where, see && ((h, i, j, p) => see(b, h, i, j, p)));
          return norm("nm", x, 256); },
        decode(x, frame, clicks, see) { // clicks: [x, y, label], at most four; labels: 0 not this, 1 this, 2 and 3 box corners
          const P = Array.from({ length: 4 }, (_, i) => clicks[i] ? add(row("label", clicks[i][2]), place(clicks[i][0] / S, clicks[i][1] / S)) : row("label", 4)), first = join([W["decoder.out"], ...P]), n = 11;
          let t = first, pic = x;
          for (let l = 0; l < 2; l++) { const N = "decoder.layers." + l; t = block(N + ".block", t, n, first, norm(N + ".n6", pic, 256), 256, pos, see && ((h, i, j, p) => see(l, h, i, j, p)));
            const y = norm(N + ".n5", t, n); pic = add(pic, attend(N + ".back", add(norm(N + ".n4", pic, 256), pos), add(y, first), y, 256, n)); }
          t = norm("decoder.n", t, n);
          let u = add(grow(linear("decoder.up1", norm("decoder.np", pic, 256), 256), 16, 32), frame.skip1);
          u = linear("decoder.up2", relu(norm("decoder.u1", u, 1024)), 1024); u = linear("decoder.u2", relu(add(grow(u, 32, 8), frame.skip2)), 4096);
          const w = mlp("decoder.weights", t.subarray(2 * D, 7 * D), 5), masks = [0, 1, 2, 3, 4].map(m => { const y = new Float32Array(4096); for (let i = 0; i < 4096; i++) { let s = 0; for (let c = 0; c < 8; c++) s += w[m * 8 + c] * u[i * 8 + c]; y[i] = s; } return y; });
          return { masks, weights: w, features: u, score: Array.from(mlp("decoder.score", t.subarray(0, D), 1), sig), visible: mlp("decoder.visible", t.subarray(D, 2 * D), 1)[0], pointers: [0, 1, 2, 3].map(m => t.slice((2 + m) * D, (3 + m) * D)) }; },
        remember(frame, mask, visible) { // memory encoder: the picture's map, stamped with where the object was
          const p = new Float32Array(256 * 16); for (let y = 0; y < 64; y++) for (let x = 0; x < 64; x++) p[((y >> 2) * 16 + (x >> 2)) * 16 + (y & 3) * 4 + (x & 3)] = sig(mask[y * 64 + x]);
          const x = add(linear("mask_in", p, 256), linear("frame_in", frame.map, 256)), y = norm("nr", add(x, mlp("fuse", x, 256)), 256); return visible < 0 ? add(y, W.hidden) : y; },
        find(frame, words) { // concept head: is it there at all, and which cells hold a match
          const w = join(words.map(i => row("word", i))), n = words.length; let x = frame.map; for (let b = 0; b < 2; b++) x = block("fusion." + b, x, 256, pos, w, n);
          x = norm("nf", x, 256); const q = W.presence.slice(); for (let i = 0; i < n * D; i++) q[i % D] += w[i] / n;
          return { there: sig(mlp("is_there", attend("pool", q, x, x, 1, 256), 1)[0]), match: Array.from(mlp("match", x, 256), sig), box: mlp("box", x, 256).map(sig) }; },
      };
    };
    const box = (cls, ...kids) => { const d = document.createElement("div"); d.className = cls; d.append(...kids); return d; };
    const html = (cls, text) => { const d = box(cls); d.innerHTML = text; return d; };
    const pause = () => new Promise(r => setTimeout(r, 0)), pct = v => Math.round(100 * v) + "%", NOUN = ["snail", "berry", "leaf", "stone"], HUE = ["red", "yellow", "blue"];
    const small = document.createElement("canvas"); small.width = small.height = S;
    const canvas = (px, label) => { const c = document.createElement("canvas"); c.width = c.height = px; c.setAttribute("role", "img"); c.setAttribute("aria-label", label); return c; };
    const dots = (c, n, colour) => { // n x n little squares, coloured by colour(i) -> [r, g, b] from 0 to 1
      small.width = small.height = n; const k = small.getContext("2d"), im = k.createImageData(n, n); for (let i = 0; i < n * n; i++) { const v = colour(i); for (let j = 0; j < 3; j++) im.data[i * 4 + j] = 255 * v[j]; im.data[i * 4 + 3] = 255; }
      k.putImageData(im, 0, 0); const g = c.getContext("2d"); g.imageSmoothingEnabled = false; g.drawImage(small, 0, 0, c.width, c.height); return g; };
    const rim = (g, on, k, colour, width) => { g.beginPath(); for (let i = 0; i < S * S; i++) if (on(i)) { const x = i % S, y = i / S | 0;
        if (!x || !on(i - 1)) { g.moveTo(x * k, y * k); g.lineTo(x * k, y * k + k); } if (x === S - 1 || !on(i + 1)) { g.moveTo(x * k + k, y * k); g.lineTo(x * k + k, y * k + k); }
        if (!y || !on(i - S)) { g.moveTo(x * k, y * k); g.lineTo(x * k + k, y * k); } if (y === S - 1 || !on(i + S)) { g.moveTo(x * k, y * k + k); g.lineTo(x * k + k, y * k + k); } }
      g.lineCap = "round"; g.strokeStyle = "#fff"; g.lineWidth = width * 2; g.stroke(); g.strokeStyle = colour; g.lineWidth = width; g.stroke(); };
    // The picture with masks on top. masks: [{ on: i => bool, name, colour }]
    const show = (c, picture, masks = [], clicks = []) => {
      const k = c.width / S, any = i => masks.some(m => m.on(i)), g = dots(c, S, i => { const f = masks.length && !any(i) ? 0.62 : 1; return [0, 1, 2].map(j => picture.image[i * 3 + j] * f); });
      masks.forEach(m => rim(g, m.on, k, m.colour || C.mask, Math.max(1, k * 0.35)));
      masks.forEach(m => { if (!m.name) return; let n = 0, x = 0, y = 64; for (let i = 0; i < S * S; i++) if (m.on(i)) { n++; x += i % S; y = Math.min(y, i / S | 0); } if (!n) return;
        g.font = `700 ${Math.max(11, k * 2.6)}px system-ui`; const w = g.measureText(m.name).width + 10, X = clamp(x / n * k - w / 2, 1, c.width - w - 1), Y = Math.max(1, y * k - k * 4); g.fillStyle = m.colour || C.mask; g.fillRect(X, Y, w, k * 3.4); g.fillStyle = "#fff"; g.textBaseline = "middle"; g.fillText(m.name, X + 5, Y + k * 1.8); });
      const at = v => v * k, corners = clicks.filter(p => p[2] > 1);
      if (corners.length === 2) { const [a, b] = corners; g.setLineDash([k, k]); g.strokeStyle = C.prompt; g.lineWidth = k * 0.5; g.strokeRect(at(a[0]), at(a[1]), at(b[0] - a[0]), at(b[1] - a[1])); g.setLineDash([]); }
      clicks.filter(p => p[2] < 2).forEach(p => { g.beginPath(); g.arc(at(p[0]), at(p[1]), k * 1.7, 0, 7); g.fillStyle = C.prompt; g.fill(); g.strokeStyle = "#fff"; g.lineWidth = k * 0.35; g.stroke(); g.beginPath(); g.moveTo(at(p[0]) - k, at(p[1])); g.lineTo(at(p[0]) + k, at(p[1])); if (p[2]) { g.moveTo(at(p[0]), at(p[1]) - k); g.lineTo(at(p[0]), at(p[1]) + k); } g.stroke(); });
      return g; };
    const spot = (c, e) => { const b = c.getBoundingClientRect(); return [clamp((e.clientX - b.left) / b.width * S, 0.5, 63.5), clamp((e.clientY - b.top) / b.height * S, 0.5, 63.5)]; };
    const blend = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t), rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
    const heat = (c, n, value, colour, top) => { let hi = top; if (!hi) { hi = 1e-6; for (let i = 0; i < n * n; i++) hi = Math.max(hi, value(i)); } const to = rgb(colour); return dots(c, n, i => blend([0.97, 0.97, 0.98], to, clamp(value(i) / hi, 0, 1))); };
    const iou = (a, b) => { let n = 0, u = 0; for (let i = 0; i < S * S; i++) { const p = a(i), q = b(i); n += p && q; u += p || q; } return u ? n / u : 0; };
    const area = on => { let n = 0; for (let i = 0; i < S * S; i++) n += on(i); return n; };
    const middle = on => { let n = 0, x = 0, y = 0; for (let i = 0; i < S * S; i++) if (on(i)) { n++; x += i % S; y += i / S | 0; } if (!n) return null; x /= n; y /= n; let best = 1e9, at; for (let i = 0; i < S * S; i++) if (on(i)) { const d = (i % S - x) ** 2 + ((i / S | 0) - y) ** 2; if (d < best) { best = d; at = [i % S + 0.5, (i / S | 0) + 0.5]; } } return at; };
    const above = m => i => m[i] > 0, truth = (p, j, part = 1) => i => p.top[i] === j + 1 && p.part[i] >= part;
    const PARTS = [["whole snail", "shell", "spot"], ["whole berry", "cap"], ["leaf"], ["stone"]];
    // Which real thing does this mask match best?
    const nearest = (p, objects, on) => { let best = [0, "nothing"]; objects.forEach((o, j) => PARTS[o.k].forEach((n, h) => { const v = iou(on, truth(p, j, h + 1)); if (v > best[0]) best = [v, n]; })); return best; };
    const best3 = r => 1 + r.score.slice(1).reduce((b, v, i, a) => v > a[b] ? i : b, 0);
    const mark = (list, now) => list.forEach(([k, b]) => b.setAttribute("aria-pressed", k === now));
    const choices = (bar, names, act) => names.map(n => { const b = button(n, () => act(n)); bar.append(b); return [n, b]; });
    const boxIoU = (a, b) => { const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1])), n = w * h; return n / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - n); };
    // Find by phrase, then cut every box out with the mask decoder.
    const finder = net => (frame, words, presence = true) => { const r = net.find(frame, words), kept = []; r.scores = r.match.map(v => v * (presence ? r.there : 1));
      r.scores.map((v, i) => [v, i]).filter(p => p[0] > 0.35).sort((a, b) => b[0] - a[0]).forEach(([v, i]) => { const b = Array.from(r.box.slice(i * 4, i * 4 + 4), x => x * S); if (kept.every(k => boxIoU(k.box, b) < 0.3)) kept.push({ box: b, score: v }); });
      const map = add0(frame, net); kept.forEach(k => { const d = net.decode(map, frame, [[k.box[0], k.box[1], 2], [k.box[2], k.box[3], 3]]); k.mask = d.masks[0]; k.pointer = d.pointers[0]; }); r.kept = []; kept.forEach(k => { const on = above(k.mask), n = area(on); if (n > 5 && r.kept.every(q => { let both = 0; for (let i = 0; i < S * S; i++) both += on(i) && q.mask[i] > 0; return both < 0.6 * Math.min(n, area(above(q.mask))); })) r.kept.push(k); }); return r; };
    const add0 = (frame, net) => frame.alone || (frame.alone = net.recall(frame, []));
    """


@app.class_definition(hide_code=True)
class Sam(anywidget.AnyWidget):
    """A tiny Segment Anything, running in the browser. Five views: ask, inside, follow, name, watch."""

    _esm = (
        BASE
        + SAM
        + r"""
    const VIEWS = {
      // Section 1: ask with clicks and boxes.
      ask({ el, net, scenes }) {
        let n = 0, tool = "Click: this", clicks, picture, frame, r, pick, all = null, from = null;
        const bar = box("bar"), c = canvas(448, "the garden; click to ask for a mask"), cards = box("cards"), say = box("say"), main = box("stage", c, cards), bar2 = box("bar"); el.append(bar, main, bar2, say);
        const tools = choices(bar, ["Click: this", "Click: not this", "Draw a box"], t => { tool = t; draw(); }); bar.append(button("Start over", () => { clicks = []; ask(); }));
        bar2.append(button("Another garden", () => { n = (n + 1) % scenes.length; load(); }), button("Segment everything", everything));
        const load = () => { const s = scenes[n]; picture = paint(s.objects, s.seed); frame = net.encode(picture.image); clicks = [s.click]; ask(); };
        const ask = () => { all = null; r = clicks.length ? net.decode(add0(frame, net), frame, clicks) : null; pick = !r ? 0 : clicks.length === 1 ? best3(r) : 0; draw(); };
        async function everything() { const found = []; clicks = []; r = null; for (let y = 0; y < 16; y++) { for (let x = 0; x < 16; x++) { const q = net.decode(add0(frame, net), frame, [[x * 4 + 2, y * 4 + 2, 1]]);
              for (let m = 1; m < 4; m++) { const on = above(q.masks[m]), a = area(on), firm = iou(i => q.masks[m][i] > -1, i => q.masks[m][i] > 1); if (a > 8 && a < 2400 && q.score[m] > 0.8 && firm > 0.8) found.push({ on, score: q.score[m] }); } }
            say.textContent = `Clicking everywhere: ${(y + 1) * 16} of 256 clicks, ${found.length} masks so far`; await pause(); if (clicks.length) return; }
          found.sort((a, b) => b.score - a.score); all = []; found.forEach(f => { if (all.every(a => iou(a.on, f.on) < 0.7)) all.push(f); }); all.raw = found.length; draw(); }
        const draw = () => { mark(tools, tool);
          show(c, picture, all || (r ? [{ on: above(r.masks[pick]) }] : []), clicks); cards.replaceChildren();
          const card = (title, note, paintIt, on, act) => { const t = canvas(128, title), d = box("card", html("", title), t, html("note", note)); paintIt(t); if (act) { d.tabIndex = 0; d.setAttribute("role", "button"); d.addEventListener("click", act); d.addEventListener("keydown", e => { if (e.key === "Enter") act(); }); } if (on) d.classList.add("on"); cards.append(d); };
          if (all) { say.innerHTML = `256 clicks gave ${all.raw} confident masks. Dropping near-copies leaves <b>${all.length}</b>: whole things and their parts, with no human click. That is how 99% of SAM's training masks were made.`; return; }
          if (!r) { say.textContent = "Click on something in the garden."; return; }
          if (clicks.length === 1) { [1, 2, 3].forEach(m => { const [v, name] = nearest(picture, scenes[n].objects, above(r.masks[m])); card(`Answer ${m}`, `own score <b>${r.score[m].toFixed(2)}</b><br>${v > 0.5 ? name + ", IoU " + v.toFixed(2) : "no real part"}`, t => show(t, picture, [{ on: above(r.masks[m]) }]), m === pick, () => { pick = m; draw(); }); });
            card("One averaged answer", "how sure, per pixel", t => heat(t, S, i => 1 / (1 + Math.exp(-r.masks[4][i])), C.grey, 1)); }
          else { const [v, name] = nearest(picture, scenes[n].objects, above(r.masks[0])); card("The answer", `own score <b>${r.score[0].toFixed(2)}</b><br>${v > 0.5 ? name + ", IoU " + v.toFixed(2) : "no real part"}`, t => show(t, picture, [{ on: above(r.masks[0]) }]), true); }
          say.innerHTML = clicks.length === 1 ? "One click, three answers. The model scores its own answers and shows the best; choose another by clicking it." : clicks.length > 3 ? "Four clicks is this small model's limit. Start over to ask again." : "With more to go on, the question is clear, so there is one answer."; };
        c.addEventListener("pointerdown", e => { const p = spot(c, e); if (tool === "Draw a box") { from = p; c.setPointerCapture(e.pointerId); return; } if (clicks.length > 3) return; clicks = clicks.filter(q => q[2] < 2 || clicks.length < 4).concat([[...p, tool === "Click: this" ? 1 : 0]]); ask(); });
        c.addEventListener("pointermove", e => { if (from) { const p = spot(c, e); show(c, picture, [], [[Math.min(p[0], from[0]), Math.min(p[1], from[1]), 2], [Math.max(p[0], from[0]), Math.max(p[1], from[1]), 3]]); } });
        c.addEventListener("pointerup", e => { if (!from) return; const p = spot(c, e), a = from; from = null; if (Math.abs(p[0] - a[0]) < 2 || Math.abs(p[1] - a[1]) < 2) return draw(); clicks = [[Math.min(p[0], a[0]), Math.min(p[1], a[1]), 2], [Math.max(p[0], a[0]), Math.max(p[1], a[1]), 3]]; ask(); });
        load();
      },
      // Section 2: the same model with the lid off.
      inside({ el, net, scenes }) {
        const s = scenes[0], T = [0, 0]; let click = s.click.slice(), asked = 0, down = false; const picture = paint(s.objects, s.seed); let t0 = performance.now(); const frame = net.encode(picture.image); T[0] = performance.now() - t0;
        const mk = (n, px) => canvas(px || 176, n), pic = mk("the picture; drag the click", 352), map = mk("the picture's map"), bump = mk("the click as waves"), look = mk("where the answer looks"), out = mk("the mask", 176);
        const cell = (n, title, c, note) => box("cell", html("", `<b>${n}</b> ${title}`), c, html("note", note)), layers = box("layers"), clock = box("clock"), say = box("say");
        el.append(box("flow", cell("1.", "Picture", pic, "64 × 64 pixels. Drag the click."), cell("2.", "Map", map, "16 × 16 places, 40 numbers each, shown as colours"), cell("3.", "Click", bump, "which places resemble the click's place"), cell("4.", "Look", look, "where the answer token looks")),
          box("flow", box("cell wide", html("", "<b>5.</b> Mask = eight layers, each times its own weight, added up"), layers), cell("", "Mask", out, "sum above 0")), clock, say);
        // Three main directions of the map, as red, green and blue.
        { const m = frame.map.slice(), mean = new Float32Array(D); for (let i = 0; i < m.length; i++) mean[i % D] += m[i] / 256; for (let i = 0; i < m.length; i++) m[i] -= mean[i % D]; const got = [];
          for (let k = 0; k < 3; k++) { let v = Float32Array.from({ length: D }, (_, i) => Math.sin(i * (k + 1) + 1)); for (let q = 0; q < 40; q++) { const w = new Float32Array(D); for (let i = 0; i < 256; i++) { let a = 0; for (let d = 0; d < D; d++) a += m[i * D + d] * v[d]; for (let d = 0; d < D; d++) w[d] += a * m[i * D + d]; } const l = Math.hypot(...w); v = w.map(x => x / l); }
            const p = Array.from({ length: 256 }, (_, i) => { let a = 0; for (let d = 0; d < D; d++) a += m[i * D + d] * v[d]; for (let d = 0; d < D; d++) m[i * D + d] -= a * v[d]; return a; }), lo = Math.min(...p), hi = Math.max(...p); got.push(p.map(x => 0.1 + 0.8 * (x - lo) / (hi - lo))); }
          dots(map, 16, i => got.map(g => g[i])); }
        const draw = () => { const seen = Array.from({ length: 11 }, () => new Float32Array(256)); t0 = performance.now(); let r = net.decode(add0(frame, net), frame, [click]); T[1] = performance.now() - t0; asked++;
          const m = best3(r); net.decode(add0(frame, net), frame, [click], (l, h, i, j, p) => { if (l === 1) seen[i][j] += p / 4; });
          show(pic, picture, [{ on: above(r.masks[m]) }], [click]); show(out, picture, [{ on: above(r.masks[m]) }]);
          const q = net.place(click[0] / S, click[1] / S); heat(bump, 16, i => { let a = 0; for (let d = 0; d < D; d++) a += q[d] * net.pos[i * D + d]; return a / (D / 2); }, C.prompt, 1); heat(look, 16, i => seen[2 + m][i], C.mask);
          const w = Array.from(r.weights.slice(m * 8, m * 8 + 8)); let top = 0; r.features.forEach((v, i) => { top = Math.max(top, Math.abs(v * w[i % 8])); }); top *= 0.6;
          layers.replaceChildren(...w.map((v, k) => { const t = canvas(64, "layer " + (k + 1)); dots(t, S, i => { const x = clamp(r.features[i * 8 + k] * v / top, -1, 1); return blend([0.97, 0.97, 0.98], rgb(x > 0 ? C.mask : C.grey), Math.abs(x)); }); return box("layer", t, html("note", `× ${v.toFixed(1)}`)); }));
          const wide = v => Math.max(2, 420 * v / (T[0] + 3 * T[1])); clock.innerHTML = `<div class="row"><span>Read the picture, once</span><i style="width:${wide(T[0])}px;background:${C.map}"></i>${T[0].toFixed(0)} ms</div><div class="row"><span>Answer one click</span><i style="width:${wide(T[1])}px;background:${C.prompt}"></i>${T[1].toFixed(0)} ms</div>`;
          say.innerHTML = `Measured just now on your device. Boxes 1 and 2 didn't change while you asked <b>${asked}</b> question${asked > 1 ? "s" : ""}. Violet adds to the mask, grey takes away.`; };
        let busy = false; const move = e => { click = [...spot(pic, e), 1]; if (!busy) { busy = true; requestAnimationFrame(() => { busy = false; draw(); }); } };
        pic.addEventListener("pointerdown", e => { down = true; pic.setPointerCapture(e.pointerId); move(e); }); pic.addEventListener("pointermove", e => { if (down) move(e); }); pic.addEventListener("pointerup", () => { down = false; }); draw();
      },
      // Section 3: follow one object through a video.
      follow({ el, net, clips, alive }) {
        const WAY = ["Same click on every frame", "Click where it was last", "Memory"], LINE = { [WAY[0]]: C.grey, [WAY[1]]: C.map, [WAY[2]]: C.memory }, BANK = ["first frame + last 4", "only the last 4", "only the first frame"];
        let n = 0, way = WAY[1], bank = BANK[0], t = 0, job = 0, movie, asks, runs = {}, playing = null;
        const bar = box("bar"), bar1 = box("bar"), bar2 = box("bar"), c = canvas(448, "the video frame; click to ask or correct"), strip = box("strip"), side = box("side"), slots = box("slots"), chart = make("svg", { viewBox: "0 0 400 150", class: "lines" }), say = box("say");
        const slide = document.createElement("input"); Object.assign(slide, { type: "range", min: 0, max: 15, value: 0 }); slide.setAttribute("aria-label", "frame"); slide.addEventListener("input", () => { stop(); t = +slide.value; draw(); });
        const play = button("▶ Play", () => { if (playing) return stop(), draw(); if (t > 14) t = 0; playing = setInterval(() => { if (!alive()) return stop(); if (t > 14) { stop(); return draw(); } t++; draw(); }, 350); draw(); }), stop = () => { clearInterval(playing); playing = null; };
        el.append(bar, bar1, box("stage", box("film", c, box("bar", play, slide)), side), strip, say); side.append(chart, bar2, slots);
        const cs = choices(bar, clips.map(k => k.name), k => { n = clips.findIndex(q => q.name === k); load(); }), ws = choices(bar1, WAY, k => { way = k; run(); }), bs = choices(bar2, BANK, k => { bank = k; delete runs[WAY[2]]; run(); }); bar1.append(button("Clear corrections", () => { asks = { 0: [clips[n].click] }; runs = {}; run(); }));
        const load = () => { stop(); const k = clips[n]; t = 0; movie = Array.from({ length: 16 }, (_, f) => { const o = at(k, f); return { objects: o, ...paint(o, k.seed) }; }); asks = { 0: [k.click] }; runs = {}; run(); };
        let aim = [0, 1]; const target = f => truth(movie[f], ...aim);
        async function run() { const me = ++job, w = way; if (runs[w] && runs[w].length === 16) return draw(); const got = runs[w] = []; let last = null, first = [], recent = [];
          for (let f = 0; f < 16; f++) { const p = movie[f]; p.frame = p.frame || net.encode(p.image); let mask, seen = true, used = [], x;
            if (w === WAY[2]) { used = [...(bank === BANK[1] ? [] : first), ...(bank === BANK[2] ? [] : recent.map((q, i) => ({ ...q, slot: i + 1 })))]; if (f && !used.length) used = first; x = net.recall(p.frame, used); const ask = asks[f] || [], r = net.decode(x, p.frame, ask), m = f === 0 && ask.length === 1 ? best3(r) : 0; seen = r.visible > 0 || ask.length > 0;
              mask = seen ? r.masks[m] : new Float32Array(4096).fill(-10); const q = { map: net.remember(p.frame, mask, seen ? 1 : -1), pointer: r.pointers[m], f, mask, slot: 0 }; if (ask.length) first = [...first, q].slice(-2); else recent = [q, ...recent].slice(0, 4); }
            else { const ask = asks[f] || [w === WAY[0] || !last ? asks[0][0] : [...last, 1]], r = net.decode(add0(p.frame, net), p.frame, ask), m = ask.length === 1 ? best3(r) : 0; mask = r.masks[m]; last = middle(above(mask)) || last; if (!asks[f]) used = ask; }
            if (!f) { let v = -1; p.objects.forEach((o, j) => PARTS[o.k].forEach((_, h) => { const q = iou(above(mask), truth(p, j, h + 1)); if (q > v) { v = q; aim = [j, h + 1]; } })); }
            const real = target(f), there = area(real) > 5; got.push({ mask, seen, used, there, v: there ? (seen ? iou(above(mask), real) : 0) : seen && area(above(mask)) > 5 ? 0 : 1 }); if (f === t || f === 15 || f % 4 === 0) draw(); await pause(); if (me !== job || !alive()) return; }
          draw(); }
        const draw = () => { mark(cs, clips[n].name); mark(ws, way); mark(bs, bank); bar2.style.display = way === WAY[2] ? "" : "none"; play.textContent = playing ? "❚❚ Stop" : "▶ Play"; slide.value = t; const got = runs[way] || [], g = got[t], p = movie[t];
          show(c, p, g && g.seen ? [{ on: above(g.mask) }] : [], asks[t] || (g && way !== WAY[2] ? g.used : []));
          strip.replaceChildren(...movie.map((q, f) => { const h = got[f], u = canvas(64, "frame " + (f + 1)), d = box("frame" + (f === t ? " on" : ""), u, html("note", !h ? "…" : !h.there ? (h.v ? "hidden ✓" : "hidden ✗") : !h.seen ? "lost ✗" : h.v > 0.5 ? "✓" : "✗")); show(u, q, h && h.seen ? [{ on: above(h.mask) }] : []); if (h) d.lastChild.style.color = h.v > 0.5 ? C.good : C.bad; d.addEventListener("click", () => { stop(); t = f; draw(); }); return d; }));
          const X = f => 34 + f * 23.5, Y = v => 118 - v * 96; chart.replaceChildren(make("text", { x: 0, y: 12 }, "IoU with the true " + PARTS[movie[0].objects[aim[0]].k][aim[1] - 1]), ...[0, 1].flatMap(v => [make("line", { x1: 30, x2: 392, y1: Y(v), y2: Y(v), class: "axis" }), make("text", { x: 14, y: Y(v) + 4 }, v)]), ...movie.flatMap((_, f) => got[f] && !got[f].there ? [make("rect", { x: X(f) - 11.5, y: Y(1), width: 23, height: 96, fill: C.grey, "fill-opacity": 0.25 })] : []),
            ...WAY.filter(w => runs[w]).map(w => make("polyline", { points: path(runs[w].map((h, f) => [X(f), Y(h.v)])), fill: "none", stroke: LINE[w], "stroke-width": w === way ? 3 : 1.5, "stroke-opacity": w === way ? 1 : 0.55 })), make("line", { x1: X(t), x2: X(t), y1: Y(1) - 6, y2: Y(0) + 6, stroke: C.mask, "stroke-dasharray": "3 3" }), make("text", { x: 34, y: 142 }, "frame 1"), make("text", { x: 392, y: 142, "text-anchor": "end" }, "frame 16"), make("text", { x: 200, y: 142, "text-anchor": "middle" }, "grey: fully hidden"));
          slots.replaceChildren(); if (way === WAY[2] && g) { slots.append(html("note", t ? "<b>The memory bank</b> for this frame. Orange: where the object's place in this frame looks." : "<b>The memory bank</b> is empty: frame 1 only has your click.")); if (g.used.length && !playing) { const o = middle(above(g.mask)) || middle(target(t)) || [32, 32], me = (o[1] / 4 | 0) * 16 + (o[0] / 4 | 0), a = new Float32Array(g.used.length * 257); net.recall(p.frame, g.used, (b, h, i, j, v) => { if (b === 1 && i === me) a[j] += v / 4; }); let hi = 0; a.forEach((v, i) => { if (i % 257 < 256) hi = Math.max(hi, v); });
              slots.append(box("bank", ...g.used.map((q, s) => { const u = canvas(128, "memory of frame " + (q.f + 1)), k = show(u, movie[q.f], area(above(q.mask)) ? [{ on: above(q.mask) }] : []); let sum = 0; for (let i = 0; i < 257; i++) sum += a[s * 257 + i]; for (let i = 0; i < 256; i++) { k.fillStyle = C.memory; k.globalAlpha = 0.85 * a[s * 257 + i] / hi; k.fillRect(i % 16 * 8, (i / 16 | 0) * 8, 8, 8); } k.globalAlpha = 1; return box("slot", u, html("note", `frame ${q.f + 1}${q.slot ? "" : " (yours)"}<br><b>${pct(sum)}</b>`)); }))); } }
          const done = got.length === 16, mean = done ? got.reduce((s, h) => s + h.v, 0) / 16 : 0; say.innerHTML = !done ? `Working on frame ${got.length + 1} of 16…` : `<b>${way}</b>: right on ${got.filter(h => h.v > 0.5).length} of 16 frames. ${way === WAY[2] ? "Click the picture on any frame to correct it: that frame joins the memory for good." : way === WAY[0] ? "The question never moves, but the snail does." : clips[n].chain}`; };
        c.addEventListener("pointerdown", e => { stop(); const q = [...spot(c, e), 1]; if (t === 0) asks = { 0: [q] }; else { way = WAY[2]; asks[t] = [...(asks[t] || []), q].slice(-3); } runs = {}; run(); }); load();
      },
      // Section 4: ask with words.
      name({ el, net, scenes }) {
        let n = 0, colour = "red", noun = "snail", presence = true, picture, frame, hold = null, objects; const find = finder(net), bar = box("bar"), bar1 = box("bar"), bar2 = box("bar"), c = canvas(448, "the garden; drag things around"), side = box("side"), say = box("say"), h = canvas(192, "match per place"), meter = box("clock"); el.append(bar, bar1, box("stage", c, side), bar2, say);
        const cs = choices(bar, ["any", ...HUE], k => { colour = k; draw(); }), ns = choices(bar1, NOUN, k => { noun = k; draw(); }), ps = choices(bar2, ["Presence on", "Presence off"], k => { presence = k === "Presence on"; draw(); }); bar2.append(button("Another garden", () => { n = (n + 1) % scenes.length; load(); }));
        side.append(html("", "<b>Is it here at all?</b>"), meter, html("", "<b>If it is, where?</b>"), h, html("note", "chance per place that a match has its centre there"));
        const load = () => { objects = scenes[n].objects.map(o => ({ ...o })); look(); }, look = () => { picture = paint(objects, scenes[n].seed); frame = net.encode(picture.image); draw(); };
        const draw = () => { mark(cs, colour); mark(ns, noun); mark(ps, presence ? "Presence on" : "Presence off"); const tint = noun === "stone" ? "any" : colour, words = [HUE.indexOf(tint) + 1 ? HUE.indexOf(tint) : 7, 3 + NOUN.indexOf(noun)], r = find(frame, words, presence);
          show(c, picture, r.kept.map(k => ({ on: above(k.mask), name: pct(k.score) }))); heat(h, 16, i => r.match[i], C.prompt, 1); meter.innerHTML = `<div class="row"><i style="width:${200 * r.there}px;background:${C.prompt};opacity:${presence ? 1 : 0.35}"></i>${pct(r.there)}${presence ? "" : " (ignored)"}</div>`;
          const real = objects.filter((o, j) => o.k === NOUN.indexOf(noun) && (tint === "any" || HUE[o.c] === tint) && area(truth(picture, j)) > 19).length; say.innerHTML = `“${tint === "any" ? "" : tint + " "}${noun}”: found <b>${r.kept.length}</b>, really there: <b>${real}</b>.${noun === "stone" && colour !== "any" ? " (Stones are always grey.)" : ""}${tint === "yellow" && noun === "berry" ? " This phrase was never asked in training; the model combines two words it knows." : ""}${!presence && r.kept.length > real ? " Without the presence check, it answers “the closest thing I see”." : ""}`; };
        c.style.cursor = "grab"; c.addEventListener("pointerdown", e => { const p = spot(c, e), j = picture.top[(p[1] | 0) * S + (p[0] | 0)]; if (j) { hold = [objects[j - 1], p]; c.setPointerCapture(e.pointerId); } });
        let busy = false; c.addEventListener("pointermove", e => { if (!hold) return; const p = spot(c, e), [o, a] = hold; o.x += p[0] - a[0]; o.y += p[1] - a[1]; hold[1] = p; if (!busy) { busy = true; requestAnimationFrame(() => { busy = false; picture = paint(objects, scenes[n].seed); show(c, picture); }); } });
        c.addEventListener("pointerup", () => { if (hold) { hold = null; look(); } }); load();
      },
      // Section 5: find and follow.
      watch({ el, net, clips, alive }) {
        const N = 20, WAY = ["Finder only", "Follower only", "Both"]; let n = 0, colour = "any", noun = "snail", way = "Both", flaky = false, patience = true, t = 0, job = 0, movie, out = [], playing = null; const find = finder(net);
        const bar = box("bar"), bar1 = box("bar"), bar2 = box("bar"), c = canvas(448, "the video frame with numbered objects"), table = make("svg", { viewBox: "0 0 420 220", class: "lines" }), say = box("say"), side = box("side", table);
        const slide = document.createElement("input"); Object.assign(slide, { type: "range", min: 0, max: N - 1, value: 0 }); slide.setAttribute("aria-label", "frame"); slide.addEventListener("input", () => { stop(); t = +slide.value; draw(); });
        const stop = () => { clearInterval(playing); playing = null; }, play = button("▶ Play", () => { if (playing) return stop(), draw(); if (t > N - 2) t = 0; playing = setInterval(() => { if (!alive()) return stop(); if (t >= N - 1) { stop(); return draw(); } if (out[t + 1]) t++; draw(); }, 350); draw(); });
        el.append(bar, bar1, bar2, box("stage", box("film", c, box("bar", play, slide)), side), say);
        const cs = choices(bar, ["any", ...HUE], k => { colour = k; run(); }); bar.append(html("gap", "")); const ns = choices(bar, NOUN.slice(0, 2), k => { noun = k; run(); }), ws = choices(bar1, WAY, k => { way = k; run(); });
        const fs = choices(bar2, ["Good finder", "Sloppy finder"], k => { flaky = k !== "Good finder"; run(); }); bar2.append(html("gap", "")); const qs = choices(bar2, ["Drop doubtful tracks", "Keep every track"], k => { patience = k === "Drop doubtful tracks"; run(); });
        const load = () => { const k = clips[n]; movie = Array.from({ length: N }, (_, f) => { const o = at(k, f); return { objects: o, ...paint(o, k.seed) }; }); run(); };
        async function run() { const me = ++job; out = []; stop(); t = 0; draw(); let tracks = [], next = 1; const words = [HUE.indexOf(colour) + 1 ? HUE.indexOf(colour) : 7, 3 + NOUN.indexOf(noun)];
          for (let f = 0; f < N; f++) { const p = movie[f]; p.frame = p.frame || net.encode(p.image); let found = way === "Follower only" && f ? [] : find(p.frame, words).kept;
            if (flaky && way !== "Follower only") { found = found.filter((_, i) => f === 0 || (f * 7 + i * 5) % 4 !== 1); if (f === 3 || f === 11) { const [x, y] = f === 3 ? [12, 56] : [50, 8], d = net.decode(add0(p.frame, net), p.frame, [[x - 5, y - 4, 2], [x + 5, y + 4, 3]]), m = new Float32Array(4096).fill(-10); for (let i = 0; i < 4096; i++) if ((i % S - x) ** 2 / 25 + ((i / S | 0) - y) ** 2 / 14 < 1) m[i] = 5; found.push({ mask: m, pointer: d.pointers[0], score: 0.6 }); } }
            if (way === "Finder only") { found.sort((a, b) => middle(above(a.mask))[0] - middle(above(b.mask))[0]); out.push(found.map((k, i) => ({ id: i + 1, mask: k.mask, mark: 1 }))); }
            else { const taken = new Set();
              for (const k of tracks) { const r = net.decode(net.recall(p.frame, [k.first, ...k.recent.map((q, i) => ({ ...q, slot: i + 1 }))]), p.frame, []), seen = r.visible > 0 && area(above(r.masks[0])) > 5; k.mask = seen ? r.masks[0] : null; let near = -1, v = 0.15; if (seen) found.forEach((d, i) => { const q = iou(above(d.mask), above(k.mask)); if (q > v) { v = q; near = i; } }); const hit = v > 0.5 ? near : -1;
                k.mark = hit >= 0 ? 1 : -1; if (hit >= 0) taken.add(hit); if (way === "Both") k.sum += k.mark; const again = way === "Both" && near >= 0 && (v < 0.8 || f % 4 === 0), m = k.mask || new Float32Array(4096).fill(-10), q = { map: net.remember(p.frame, again ? found[near].mask : m, seen ? 1 : -1), pointer: again ? found[near].pointer : r.pointers[0], slot: 0 }; if (again) k.first = q; else k.recent = [q, ...k.recent].slice(0, 4); }
              found.forEach((d, i) => { if (!taken.has(i) && !tracks.some(k => k.mask && iou(above(k.mask), above(d.mask)) > 0.3)) tracks.push({ id: next++, sum: 1, mark: 1, mask: d.mask, recent: [], first: { map: net.remember(p.frame, d.mask, 1), pointer: d.pointer, slot: 0 } }); });
              out.push(tracks.map(k => ({ id: k.id, mask: k.mask, mark: way === "Both" ? k.mark : 0, sum: k.sum, off: patience && way === "Both" && k.sum < 0 }))); }
            if (f === t || f === N - 1 || f % 3 === 0) draw(); await pause(); if (me !== job || !alive()) return; }
          draw(); }
        const shown = o => o.filter(k => k.mask && !k.off);
        const draw = () => { mark(cs, colour); mark(ns, noun); mark(ws, way); mark(fs, flaky ? "Sloppy finder" : "Good finder"); mark(qs, patience ? "Drop doubtful tracks" : "Keep every track"); play.textContent = playing ? "❚❚ Stop" : "▶ Play"; slide.value = t;
          show(c, movie[t], out[t] ? shown(out[t]).map(k => ({ on: above(k.mask), name: "#" + k.id })) : []);
          const ids = [...new Set(out.flat().map(k => k.id))].sort((a, b) => a - b).slice(0, 9), X = f => 40 + f * 18.5; table.replaceChildren(make("text", { x: 0, y: 12 }, way === "Both" ? "+ finder agrees, − it doesn't, pale: not shown" : "which numbers are shown, frame by frame"), ...ids.flatMap((id, r) => [make("text", { x: 4, y: 37 + r * 20 }, "#" + id), ...out.flatMap((o, f) => { const k = o.find(q => q.id === id); if (!k) return []; const vis = k.mask && !k.off; return [make("rect", { x: X(f), y: 23 + r * 20, width: 16.5, height: 17, rx: 3, fill: k.mark < 0 ? C.bad : k.mark > 0 ? C.good : C.mask, "fill-opacity": vis ? 0.85 : 0.22 }), make("text", { x: X(f) + 8.2, y: 36 + r * 20, "text-anchor": "middle", style: vis ? "fill:#fff" : "" }, k.mark < 0 ? "−" : k.mark > 0 ? "+" : "")]; })]), make("rect", { x: X(t) - 1.5, y: 19, width: 19.5, height: ids.length * 20 + 6, fill: "none", stroke: C.mask, "stroke-width": 2 }));
          const k = NOUN.indexOf(noun), real = new Set(); movie.forEach(p => p.objects.forEach((o, j) => { if (o.k === k && (colour === "any" || HUE[o.c] === colour) && area(truth(p, j)) > 19) real.add(j); })); const count = way === "Finder only" ? null : new Set(out.flatMap(o => shown(o).map(q => q.id))).size;
          say.innerHTML = out.length < N ? `Watching frame ${out.length + 1} of ${N}…` : way === "Finder only" ? "The finder has no memory: its numbers just count from left to right in each frame, so they jump between animals." : `In the whole video there are <b>${real.size}</b> matching animals. This run showed <b>${count}</b> different number${count === 1 ? "" : "s"}.${way === "Follower only" ? " Without the finder, nobody notices newcomers." : ""}`; };
        load();
      },
    };
    const at = (clip, f) => clip.objects.map(o => ({ ...o, x: o.x + (o.vx || 0) * f, y: o.y + (o.vy || 0) * f + (o.vx ? 0.6 * Math.sin((o.w || 0) + 1.3 * f) : 0) }));
    function render({ model, el }) {
      let on = true; const root = document.createElement("div"); root.className = "bd sm"; el.append(root);
      VIEWS[model.get("mode")]({ el: root, net: sam(unpack(model.get("weights"))), scenes: model.get("scenes"), clips: model.get("scenes"), alive: () => on });
      return () => { on = false; };
    }
    export default { render };
    """
    )
    _css = (
        BASE_CSS
        + """
    .sm canvas { border-radius: 6px; max-width: 100%; touch-action: none; display: block; }
    .sm .bar { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0; align-items: center; }
    .sm .gap { width: 14px; }
    .sm .stage { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-start; }
    .sm .stage > canvas, .sm .film > canvas { width: 384px; cursor: crosshair; }
    .sm .film { width: 384px; max-width: 100%; }
    .sm .film input { flex: 1; accent-color: #8b5cf6; }
    .sm .side { flex: 1; min-width: 280px; font-size: 14px; }
    .sm .cards { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .sm .card { border: 2px solid transparent; border-radius: 9px; padding: 5px; font-size: 13px; }
    .sm .card[role] { cursor: pointer; }
    .sm .card.on { border-color: #8b5cf6; }
    .sm .note { font-size: 12.5px; opacity: .85; line-height: 1.3; margin-top: 3px; }
    .sm .flow { display: flex; flex-wrap: wrap; gap: 14px; margin: 4px 0 10px; font-size: 14px; align-items: flex-start; }
    .sm .cell { width: 160px; } .sm .cell canvas { width: 160px; margin-top: 4px; }
    .sm .cell.wide { width: auto; }
    .sm .layers { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 4px; max-width: 520px; } .sm .layer canvas { width: 56px; }
    .sm .layer { text-align: center; }
    .sm .clock .row { display: flex; align-items: center; gap: 8px; font-size: 14px; margin: 3px 0; } .sm .clock span { width: 160px; } .sm .clock i { height: 13px; border-radius: 3px; display: block; }
    .sm .strip { display: grid; grid-template-columns: repeat(16, 1fr); gap: 3px; margin-top: 8px; }
    .sm .frame { border: 2px solid transparent; border-radius: 6px; cursor: pointer; text-align: center; min-width: 0; } .sm .frame.on { border-color: #8b5cf6; } .sm .frame canvas { width: 100%; } .sm .frame .note { font-size: 11px; font-weight: 700; opacity: 1; overflow-wrap: anywhere; }
    .sm .bank { display: flex; gap: 6px; margin-top: 5px; } .sm .slot { flex: 1; max-width: 84px; text-align: center; } .sm .slot canvas { width: 100%; box-shadow: 0 0 0 2px #e8650a; }
    .sm .slot .note { margin-top: 5px; font-size: 11.5px; }
    .sm svg.lines { width: 100%; max-width: 460px; }
    @media (max-width: 700px) { .sm .strip { grid-template-columns: repeat(8, 1fr); } }
    """
    )
    mode = traitlets.Unicode("ask").tag(sync=True)
    weights = traitlets.Unicode().tag(sync=True)
    scenes = traitlets.List().tag(sync=True)


@app.function(hide_code=True)
def thing(kind, colour, x, y, s, f=1, a=0.0, **move):
    """One object in the garden. Things that move get vx and vy, in pixels per frame."""
    return {
        "k": ["snail", "berry", "leaf", "stone"].index(kind),
        "c": ["red", "yellow", "blue"].index(colour),
        "x": x, "y": y, "s": s, "f": f, "a": a, **move,
    }  # fmt: skip


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height))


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


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Segment Anything: SAM 1 to SAM 3

    To **segment** is to say which pixels belong to a thing. These three models from Meta do it on request:
    **SAM 1** (2023) answers a click, **SAM 2** (2024) follows the answer through a video, and **SAM 3** (2025) finds everything that fits a phrase.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. A click has<br/>several answers"] -->|"make asking<br/>cheap"| B["2. Read once,<br/>ask often"]
        B -->|"add the past<br/>to the map"| C["3. A memory:<br/>video"]
        C -->|"swap the click<br/>for words"| D["4. Name it"]
        D -->|"run both on<br/>every frame"| E["5. Find and<br/>follow"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **The example.** A garden of snails, berries, leaves and stones, 64 × 64 pixels small. A tiny network with the main parts of all three models, trained for this page
    on made-up gardens, runs live in your browser. SAM 1 to 3 do this on real photos, with thousands of times more numbers inside.
    """)
    return


@app.cell(hide_code=True)
def _():
    shift = mo.ui.slider(0, 10, 1, value=3, label="move the answer", show_value=True)
    return (shift,)


@app.cell(hide_code=True)
def _(shift):
    _d = shift.value
    _both, _all = (10 - _d) * 10, (10 + _d) * 10
    _svg = (
        f'<svg viewBox="0 0 330 130" style="max-width:330px"><rect x="10" y="10" width="100" height="100" fill="{GREY}" fill-opacity=".45"/>'
        f'<rect x="{10 + 10 * _d}" y="10" width="100" height="100" fill="{VIOLET}" fill-opacity=".45" stroke="{VIOLET}"/></svg>'
    )
    mo.accordion(
        {
            "Optional refresher: pictures, masks and IoU": mo.vstack(
                [
                    mo.md(r"""
                    A picture is a grid of numbers: red, green and blue for every pixel. A **mask** is a grid of yes and no.
                    To compare two masks, divide the pixels in **both** by the pixels in **at least one**: *intersection over union*, **IoU**. 1 is a perfect match, 0 means no overlap.
                    """),
                    shift,
                    mo.Html(_svg),
                    mo.md(rf"Grey is the truth, violet the answer. IoU $= {_both} / {_all} = {_both / _all:.2f}$."),
                ]
            ),
            "Optional refresher: scores and probabilities": mo.md(r"""
            A network ends in a score $z$ that can be any number. The **sigmoid** squeezes it into a probability: $p = 1 / (1 + e^{-z})$.
            A score of 0 means 50%, so “the mask is where the score is above 0” means “where yes is more likely than no”.
            """),
            "Optional refresher: vectors and dot products": mo.md(r"""
            A **vector** is a list of numbers. The **dot product** multiplies two lists entry by entry and adds up: $(1, 2) \cdot (3, 4) = 3 + 8 = 11$.
            It is large when the lists point the same way, so it measures how well two things match.
            """),
            "Optional refresher: attention": mo.md(r"""
            In an **attention** layer, each item asks a question (a vector), compares it with every other item by dot product, and turns the results into shares that add up to 100%.
            It then takes a mixture of the others' contents, using those shares. **Self**-attention looks within one group, **cross**-attention from one group into another.

            | A click on the shell looks at | shell | body | grass |
            | --- | --- | --- | --- |
            | share | 80% | 15% | 5% |
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    # The trained network: every line is a table's name, shape, scale and whole numbers from -127 to 127.
    WEIGHTS = """
no_memory 40 0.000811978 jX9pl4uBpClPnsS4glpzklfchly3mUWlvrsxo401FY//k6ZKzcZKUg==
hidden 40 0.00261182 um1iZY6fgEvTcahVrHmRnms2z1QzYke6Ggn/eKKw17FLklk+H4eOsQ==
presence 1x1x40 0.0179604 tSCUtJafcspYiRaiUJJHzNCz7gFUNkKZuQuSnnWBoaZMY7ZZRy6ZlQ==
waves 2x20 0.0166553 PDtxZrOqbQGTNJWTh8rDcS8aorCkI2zvc1OikHZXuJ3IhTiAYW4h5g==
encoder.c1.weight 8x3x3x3 0.00388685 i2dnSomQY46sjpmklr5icZernpuHW6BkVa2jY4dxf16KT4uGl4hbeqWLfH6olnF0VHhiXISEVIlMpqxMeXxrh5aJZINLWlJSdmNxgm98eWV6c3WPm965jXCgpXlgX05ueJ6naKFegF1ncU9PiYp9nVePtnuyj1eDb22PTH1zooWVll+EfZSsg1uEgCtri2Vld4pOd7ueXbaNgn1scER8gGtonGt7uLKGXY1ae3d0equgp52GpWx2mq2jdXyUZ6Zre0NVeIhyZGhheQFZV4qLoJNzb6mZiXt8
encoder.c1.bias 8 0.00199354 CtMGHv9SUos=
encoder.c2.weight 32x8x3x3 0.00242899 kWmDpoC3bZCahnSfhoiEXZ5ni21cdFlrbUppjpiAWXeQZZCiUoCic4ubZp69rqCCpG5aSpSGcaSzuLSmiHuclVKVmZZXjHGgi3Zcb25lRHc8P1WfiqmrOVp2UZRHhG1puLWip5xynKSPvJejfot8b0tSW3d/ZlWVi3hqjYZdhZpYdU1HdlQ4kISEtsmeobS7i1xLbnN3msrRYFZuXECINTlldZBipl+ZkEy4sMm7csGjl1lYbGZoa4B8fkxMbqKie3GOMGvCdqZgg4GmjMO0bGdpRFiAPY5fa15xtICOj42IYZGacpOEk3BwjZVnrLWDx6KQb3F8zY+clsrPbDtKaUVFNVVKd3ZqdaBih3i5TmJvd61lSW95gGx5V5xip5eMZ4aBjXeJT4V/WIqldExLdllSrcXSp41ofrKZiE2pr7N0fG7EQgtJXDY2aFeCjay9qI+jmXipvXGFqs2eeJKlqrynoZF5cXqjX1RBVDRmN2wiYZZhl2tTXZWuV25fgqZqe5lxpHC0V3iElJSvh5Crga5tioSgfl4/aV50I2+aZlOSP4d4VoRdpWyGk6tprINjDxx0Z2FwvdHEdX5acX6SgaJse6d9a1moTC9bZWCOonimjpJqbIl1cLe+dqKGjnZbhoESw59aVZZVYKhRkauNa6RpqkdVmHp7PVF8UJOlXHSzdU9XX0ZcgHtWwpWRoatFbWY/cItiiJV6r4irqmOec3GDkIqnsMyanaVljYdBZnN0m3KMhmuMyJ+BiKBKXW8pmorHbr7AaWSaY2thb4qDb1WKd4uYml1lTT9AnJWTkVaGq224jZlykkd/oIqxr7mUurKCY4cxp56ciaGFW0yFoqthcKihXY5VwZ+3ZFqXnYp8aZ9NnG5do4V/XGiEkYtvXWyMZ2VSZmJWXoQkXI2obZKvjIO0q3B2lZI5q41UhWaFcFFpfpmLrZWCm4WPdYyDUHU5UnOFYSlpbIyHk3SClLuGMmVsEwU+WRgulm6MmXVpWWR2fmRWrVeMgmp/g5yaX7KMcLqzRHqodaKTV4SJq4eaeEmZj3x5nozXYX+8wsrKeqOTnaqqpZ2jcoldn3JoZjlkh46GrK5io2hQkH1rYnSkR1GbYVFnbDhQj1F8d3KvcGufmKyEfpGZrWaSlm5mxIW2Z5xmmV5VfKNlZaWGeUVvaG6TYU5eaUlnjlFMW3NyZF1He4mlaYJvmcO/dIiepbSDY5JqsYCzt6dukI6NgzkrU0xbKhkYp6N3kqiPjKeLoG6ih1OmjmRxfjeGRFg9JlxZeHRBenWIj5malWigqbpbxbxhdpJjfoiUlp2vWIZEP2VqlpCViE1xgIagWWWfTDRgnYl1opu4Z51HhomEx6eRb4aWXqGAZmqdoWR0noSPamtnWI95XHFkO06ZnnV6lnGGl2B8jJpfjrFVpraGqLe4VpxzSoV7lYlihXFrf3pWuHivVXuLcoqJgY+tVG5fhYdpd2OWibGYwbF2bG+gZ31le5GIfqp/iXGOVY+hnJCUX36cq4BmZTdsqJd6KUuFr3d1lYVvkM+XhnBednhndVs2vbCXpKFrmn97X1ZhS0VYQIVwrGpzhKSXZFlOgqybw6+WaqmojGylh6yyoIOZqm5PuoKWbZVsjnSWoGyphXN3S29lZ4GVR6CRe2uvpFaJf3W5cp1xfGNrlpeKo3OSroano2lpoY2ZzcJ/kXE2iWeFm3RUrnNwNUuIYXG7anWdiopjlJKHa6SLd1aMqIWcpoSMr4d5jJ6Mj6y9eZGHg31lZWtuhXE+bHBLE0VDU1OssZqvzrfEkHuwlGhyiqatk6xrZ1ufh2yIKClrkmWDxsDAW3KKWUuTnm2Tl+vXtsGdc2d+b6RHP1s2lHlldFVZjFh5q4qNgr7Im7ZYgoM1poiRdKmWmqHJhGxVkoGeeIBEhEtpmoCE26CNd6fDqbWnan9pknUMypJpoKGxamhqbpiIboZ/NVVjlYiuapXCcnSsgUdkPkZzLnA3X3GKs4VzUIhafHBrp5msppN/aZR5e1Vgl3SRbpFWYlWDWZ65naG9yMTDYXiNiXRgdYytZ5ZlWl95l1+huIeiiYV9m3JogpSwZpFujWuLipiChq5txM3WprDawLPRzJaOg3hWakJRUYc7YUloZpxeZHiMrbSHW399e6aog4t6Z2xmc15PmWwxr3J5uYp8mK1wd5Cpm7CHooeEZWaFoaqHYKcgLGIuW0sOlZa1vnONscGJhGugk4iwt5VwuYqEb4JobGdtqV+CeJWrRkdMWmx2glKLa4PIQElrYEJmYFxQlJiMepancISfgItcaVJpc21Qq2pTcW5tdodklGV9pI62e62QlpB6nXyKiKzQh2+OZ0JaXGlhjIhMxLk8lY1icZuHlFRQR0ZaomeUsHmacp+DoajFsbnLR4WTZDonn0RWf3JtbZ9NqJp7w9apcJyOiWlwrYZ3VHq3aXaeVHt6jqels2+AinCFY63VSK+4U5NgVURDpnFAoL2mfltzX3pRiI2bhIeha2mTgoOiaWzMj3ngi4Cqh5Rsn2ldsolqpZ1xsJ5bpZhnWmB8eEe3mnb/WmlaVnxusYq/lKuFWVi5W199jE90QJM9TVlQd1KYtqOukoJZTk9njWp6g318sZ2meXOZcGSvgViekZZZlJluVZWBgoBvh2peen+Fb4FvfE8/mHKKl46nh5OOdpWGVViBip+YXqJoqZuTnlmNNCVaL0FSZJqmdkhgbIdwhIh+YC9alY6mg2Fyc4G3lbyRdaZbc4eyYYaBkXOBemiEdiI5WVl3eI9GXK53ja2SZqGJ06BluahvbmVuWnhgIWtrTqOKVUuXaV+Mb4Z1M2mKDq2SZZZkYIphnHZdQ42gZ0toSWqHe4SelqOxX3GAmXSZfECqfFdBSJG3UHTIQnWutn5pj3pDmHl/lGufsm5XjZtMtHpUrnViioU8PJWUL2txfqvko4GOu1h+pJc3p3Najq5kl3SOdFwvTk0jRwg5n2lUnnWaa6aCkXSQoKl5j5aTbXeEOVlYLF1+epSWq32nurp7c2xEZUZ6eYFnW4yna4+SjJ6jjVeVpWpKu3uB
encoder.c2.bias 32 0.00109171 XcT/3F/dqYQjXB3f65SWp9pXVxV9lZ8vfiEoih6cGlI=
encoder.c3.weight 40x32x3x3 0.00265487 gWWbkWN6j3eBeI9ngYV3jnWIhI92jHF7mn5seYScjI2in6S9jHGHhZaho7GdpJulj5eEgG5tn4aghWuNemFmvY2EgpNvfWF6iG6AfG98f3KTcYKJkYiHcXaTjZeRlXdZY3RFem9HfYRrZ2pbfmx3dX22oaPTiHdvcm2MmHRegWeXhW5xbHhrfXF8cJJ2l3Bng3SXZpGVj6Oii4GPeoBhq5GLjqBzl3RwY2lIl4Z+gYx4W26Rj6mvYGhqbW2GjpuHh4yEn4SdZFJma254dYCJkqGGgYKDXndvdo2ed3uUio2oTk1DYVtRkpKjmp1ikXlomGxFmoqcdouEbHxlmYxuf21rgWdhgod8hIKaZm6JS4NlVGJQbHsKtaCcn4yZpJ23hnd+eIF/hmaVX36IVYJjcYF6iI6Rgpa/QGlwbZJrXWaBc4ZvSW5aenpziIp8iHt+f2KEloCAh3R4d3VdnYaNYXp/gX1umI6KfmZtkI6AkHtxjpBoh52EbYJZl3GSc2llcXBqm457hnuQkoF1d3WGpZSRfX1vlYd6jXWJjIp7ioyHem2Mc1+DfGl4fWhzhYuPZ3F4eoiDbXdZkXx5oG6DlHOSmHWLgn+IiH9gT35odXWFi5WPmbC0fW2Kc4GbemR6anZufFxre4qGgoWWeIxfgXmAjnB6fI5voXRrZ4Rlfm+RdVCKmneQppSFfI6broeKjm1qmGtkeoBYe4R7ooZ7b4hyc3twlIhzcYlsfnZvf3LEo3ypgImHeYKYZIh3Y4RpiYeKiHGFfHx/d3VeeHhybX2AeHVjZXCIVGyGi3iZhHyCdomMpKeVhqB7jHpzd2ttgG+Hj4F3dIZ4iZB0fHd/nKuPfoR3d2tTlYlveniJc395eW52g4qAj42ZdoZrdYFvlHaXkHl7hYRrenGDjXJ0dIKmW3aelH+ChZOFd4aJgmiNcoaNkHmDfHpplotyamiAnn2dhpePfn2BgYRrhJJ9fXmFjI1+i5Sji3Z3hougkYSVfp+GZXlykW6QlJGGjpGCe4SIeYKOf3Nhho+EfIN7iIZtaW99kXWTcXB9h3uIa4WAU2J2bnZ9aIp4c4l3iGyFeH6Ff3ZgemmRl3t6g3mBeWiYdmV6gm+LenB2h252g3BdjndwdoaMeXNxcn6OgZe8l3WKXoBaXFZGgoqJj5iCgXyVc26GVGlVgZuBiIp+j5uLnKGtZn2QgYOVmJujf4eTjYN8aXh7lXF+hXJwU3ZSkHebkIuLdW9rf3tobollTkdbZXGPlpqLfIGBZnd+lHl/mnmhgVx+dHhpQmY8g2pncIN0k5iQfHBmZ21reIB0kndogXxthIF2dXaMh5l0b3tfmXuGdm6Al4uohHh9YnNabm9sZYCPcoh/gpuKhKKEdnaHa2pzhH98imyZdH1Sk6qXjp+AnqelhWh9aG9ugXqHi36PfnCVh4KvdHpqhJZ+hoSkfJaCYXlwlKGBeX5nfnKAfo6Cfnx0hJiKdo2HamtwfoGSkoWekY13hYeJgZV2kIlxgGdvgmdtbXKDg3V7fnN8kWxxdmVchm1idnNuZnt1mnF1Yl5+aYNpXlMdh4iGaYtufm5uT3pPhYeIhop5dY1yfGV8hYiPeoZnclxwcGtvcmJ/eFt0fmd4Yl1oiXp1eYJ8e3+AdYqGcIJ2oJGjg3aQfYyFkpiBko2TZ19ug1lwZHSDY09Pk5OLi5F4ioJ4gHl/iHx6f3mKkXF4hm1ti4N3Z2R7d1xpWnpmZ3hfinN6j2t9nICahH5zeIhjPE1tWGyFVEdyen2jb3OghnybiXJrdoyEj3yXbmlxfoNzXV1yiaOOkXuNj3mRZn5mZV1xfnWHd4J2lYB4hI2HjG6SlWZnn4xVdoWFdoeKk4h0k4uXgJKRaoqDg4+AenSeXIGTVWp1fXqHf3daeH13enB0fpR/coRtgHx/iJF1hXdqe29wdYVoUEpfT3Z6Yo2OgY+UmI9vdo10g4WQdIKAkaWSZXpZh4p9d2JganhqgYaCcIhvdXGQe4N0bVZsdnNzenVtfHlbjol6i4CFfYKefI+ob461hJ2phWqDfm5hjnaDmo5yi6KKkKG7kJOMiZOEe3+Mbol4bZB+mHqfdXmMaHtwaXxclISAiX6PmoOTim2Dc3Z7a2Zxk5CGk4iemqnClIGYe4anj3F0boyHcGyEiJR3gXyFd46AbWVbZn15aIl6Z3eLk3aVaoicjIqmhJhte3Nwg3FihXV7hWhwYmJnhmuQgXOVV4WQgIZlcHKDYm9ii3R9k4SXmaqti4KLd5KEh4eVpGuOaHGLanWNalx2eHKFkZuHcX6ObYx7hohvhY+GdIJyZ3pohGx6WXJwk5ybfoFsdm94mImIpIqXdXNPd3dpYHhrfYKTd3RmdHhwc4qBkZ95iIZklXpaaWtek598aXlwYmd0d3SKeX6MoJSNhHt+e5WfjpGcgpaDYIJthJWZjo6djpaSaZOYg5aJg5OPX5aaiHiQdo9xoIaJfo12dIWGdHtuk3eUi5WUi4mCkpKShIeRbI1kkIuWh5unoX+zlYupmoORkbKbh3p5o3SXfXFljXt+gn58bHtvdY1gcmtrdH6Qf3Z9f2x2m4qTcIGGc2t2d35rZYx5gnR/WHFLoIKdeXKHcYqnj2iIkXZ9cH99bHtuaZeEgIumknKYmHyHyZB+q5GIdY10ioKIfHF4iY+EoJmampB6f4iQg4OgfYmHdnaFfZWobH58fqSqL3V3knueWWV0XWhdZXlqX4VjSHl9koeVim2Eh32Xh5uFjoeSj3yHapV0cn+Ub6ufZ452f4+ReZemf5GDdph2fIBolnKIiHJXfHlZmHVipqiLrpJ9RDxicT1qTTJRkHGDmYNzm3aGmH+Akopze2CFs3GFjGmJpoaOaIuZYoN9bGpdc4dvdnp3j3l8k4BkfHxeh3BpVWOEW3KGUGWCwo2sfl9pf2F9op+ThZCfhnuDZoGAfpWxaneQpGhgd4ZggYRed26LjoWag3mDeFxKh5KZkIeGdY6Yj4Z6mYtljoZ6dYqBkIaNqphyhWt2ZWBOnHSUkW53e4FqbIR3cHaZh5NxhI6JbWNmYHl2eml/dohygGl9iYhsd3iFaHVqYXFaWodyVY2XboJteYd4iXtsgHqeiXyadHSodmp3eYOLbpRvf3Zrj2V/jJ1uhIFqeWR0YWVlh3h7dWhsc2V8f3WFf4B2fouWe4qChpWGj5+vdHR3emdhj4R0oqSKd4mVa4CUdX2Dd3iTe6B1gH9senmZonmUgoOOiIqTcXN6hniHgIpubY96jXuKgYyYYYx5gmh/bnGCqIydhJOMj5yCbn9kiHN9ln+Wl3aCkoBqdXN3Ym1xdIJhW4J/ZWh0gHeMlYagsKeakH+Ih3N9g3V8d5N9lHd5bntimnJ8g2yLfoOcjG5sgYyGZ313cYuEc4B4l6KcmoyAnn6PxaCki5KJdm+CknuPfHOQmJSij56YjHeIg3GVjXKCjnV0cIx/bmVpfZGic4SGcXqDkXuGhIaEbIuEg319YnadYZKPi4lscXxdgIJljINrg213e4SETGOphXC7foiwlKSZgISRqYCglKCPgJqdmXF+fIKOhIOBe5KCkobHiVmGeWF+nKemr5e5noJ9g3FseYBlkW9nfWqafXOBXnl9a3RoeX1kenyNhqWth5SejKGVZ3ZVn4yHmnKGf5WBdqSmhJqFbHeGeICFla2kUWo3aHlqen2MdHNhdWBmh2iAppjEpJmQqJWSemx2aJKKYHJseJGWiIZ+lnKZhouco4KKfISYgXxwaoBgcW08Z211iXJmb2SCiXZzfJRudIV6ho9+ZJCXZoV9a1FGi3JrfFdejJqObI5/ap2jkXiXgW2cpm5/o4iYfHh0knVxrYd7k15W0Yk+iZOJnYKIk3uPa2x/fIuwmoeWmqODkXqFd2Vacltvf2+ZlI2OVzROR2ygeGiNl4+egmWIhISEgIqgjHyUfYSWioZrgo9yf5OQXoPEeIqjbXSTtryisadroI2Bfo5zd5d6iniNmGqGfJyUYJCTjpSFg4h4koplem1obFN7loFodYSOeXSIlIGTeWdkj3p9ZW6IWkVWd2p+vWhiempboJuTk6CWgHRceX6AfWR4h6Sij2ZujWJrkXlmmYWMYox6k6eHc3GIfH16iZWgaHSHeGRyeGxZcYdxg6dvgZ2Vfo1/gJB3jpBnlYiFj3JrjpaFf6OEcZSFj2xbc4+Nl4pOcIyDi5iQaZiHgY6TeXp5iXhojHRtgIKWi4Z/gXKEpXGmqKukd3mTdmpaiYOBgoOOXkNocUVAiYOUiJZ5ho+MlZKLhXWMlHWHrKyvo3+NkYKdgY+VjIqMbImEjGxgcoaIfI6EeoqNdn+Vg4WGg3lmkHVic2Rqa41wfph8fJmMhIh2cIZrcHprbXqDX29teXqXnIyJjnp5dXZtkIuhgImThoWAhneFgYGObYJ8kYSocZF8kHyAnK+bk4KGdH6JeXp5coSQdGmAkZZ+eY2If36adXSKi3eHl4h+cIaKfGdvaX57jW9xioB/nZiDfG6AbYhvZ3mAi5R8aW9ke4KFhoN2hXVtiH+FlZyTkZV8hnyLh4iTiYNuhpWDmoBrgm95bXyWeH5ndYFsiZqUhmZ5hW+IcYqHiIlugICOkZOZZouHaWhra3hXk4KXf5uNhqSdbJOqboCSc46Aj3iQkX2Rj4+ch4qfjHR0emljr7irm5ySi5WBeIWCmIZ1YX5lfo1+p3qQtJGQcWOOdH9nimiAkVtLh3JTckofZ4lqhIqMWI6HfXRimIJ4gWxngXaTc2iQk4Bxenxwe4VqZG1kipqXj56dg5iRcIJ5lot8joaWh4NzmG1romiEtMKnhqeFcI91mIaGc2ppgYiHfH6pjI6lv6iyfHKBcnSZR3R4kIeIhYJ6fYl9inp9hJSVlaioap9nqJ6bwpuol5COmYB9iYiAdHZ0eXh7nHmVe4uCiYlmcW17j4R+gHeMinF7e5ZrimpvrXplj3Bzg3GRo5GbjY6PgHKLkX6Rj5R9g3SQmHF2rY2bpoanaG2Riom1e3KFdnFrosGcnq6Wd42BrJmmoHyMdpCYgnehe3tyeZ2Fk5utk5qggquglaaNjnqQZot1eoWCipFqdm+XeTtBeWdCfVpqkKybfoSFbnRgYXd2l4GYfXGDc2FLZG9tb3prZnx7anZ6bIiGaGlufYOJiYJum6CWi4KNc5ZwdIlMdpJrg4mec3dyeoONemNtqLR3nLOSjombSmQzdHBwdJqciH1veHqWfXWMo2aKkoR7dWmDYmOGdWhrdF9GiW6KkHl0hXF7VGdHhomIbXydonp1iJxak39lmn6Genh3h32OelxaZDZCZU1eeVaClG9viIhVZXQ0eGBRl3+Ct4awkZWoj56hioCpm3aYpKi7oqWEnoGBjmt4iW5Il3B8iJBek5+tdYyPgYB/g56egoqNhFeEiIByq4RjmGpeiFZxhV9qhm+IjW1YhE9SQTk/nYyYkJp/rIiVqYjIo3mTpZWabXp1hmJrc2Jjsq7UqJSrmcrgfFh6j4+En2RmlZySg4BurH5+f4qDeHqCVYRujYiOhIN+lIqLg5OgjoObmnKZfn1jcG1lknBdbouXYGyAWGpYY2V0gnpviIBdkHpyZndsfpuriZSWamRibVVspJSQtHJisX1xWn95aICJYGB9c3aAc1B0YmpYdEdHcVUzWVs/bpNchpZhdWA8gJ53jpOHd5CTe4eSXVlkdG1uZIWQZ3d+UIF4YYN9dYyha3NttLmxepapoKK2eIBrhXqBhYFwm32ElnaAin2GmWlwkH9svJF8dYdwhpF8q6B9jnNkfopsoY1ld3+IgYqIjYGHgn96e3iOa4x9kHVoeoF8fIx/gn2AkIFnj3htioWBlY2Mg4CKZ4+YX3Olc4eCY4Z5bGmRXn2Do4uQlYp6lnqaXYSLa3KUgn10f4V2fnZxYImGgISKhpR0h3xxnHtlkYCAloWDkHx8iIGHgG+HanJ3dWZ3bXOPjnFwpnONlHuNe4Cqc6SShJ2Id3aCeX1yk4SGi4paeHN8iYCEcpKLhIeTeZmfhnh1koV8i5N1jJ+FaYOKeXh+Z4OYZ4S7g4WhbmyGcI+DZn11anyUdoWTaYuJeI6BhHx9ZX+Cc3+USYa5ToKFiniJm5eLk4B6e2d0bYpgeHZqkZJ+iXmZoJakwaiMo3x0hV9NcZOUkaKes62kUmNveYmonpytiop9a21ukXFUi4ZncoyCYFlfjlg6dYZhjWtagFlljHZva4RlWWlocWiJbIZ0cJB/eYl5b3B/YnBIfYN1cWFca35OgV5plpmKcIuPlY6NcH6Hf3J3mXp4dWd8i3uFboVyiJyFV0ZKYGqEbGuOgpOBdGN/b15phGeEk4yKaHiJa25Lg4N7aHdfkY2FhJGelllObYx7bpCNg4uPc3N0bnxufnuClIV7fZ+KcaOAf4d8hH91hZOifHSUeGCIqY+To4qQc499kZJ/oJGagouEim9+kHxwmIySi4hxfZaBn56ScI6ajIiIYnmPQnVBhXl4Z2dUbkpIlYx8fql5h4N1eXV2i5mWgJCUhWqEYW1pnZ6ajo1xnXiQm3mJpIiLaGJniHN+cml5doKHgnp/dneBeoZ9ipeOkYp/hYhga35Qjpd3iIV+do1nfJiEhXacpaiEeISCfGtmgYGIjX+HepVjr62GfpZ2WXx7V11ngnuVa4h8Vn+EeJR4lXuKlHR1e4CNeoR7aX2PdnKLe5OKe5aOYnV9WJKWX22HjIJzcY9+nH+SfZ2Wh2uNdYOKoYqHi4KUdXRafXWJkImZfXSSeHZkd4WNdYGDjWNzb2x7oo5+b3h2eH6AhoF0eYtucY+RZ49UYHqAUoqFbHW0f4d/l4OWd3eUamyEc26Lh2+IjGyAdG57s4N6jnGReH55eXCPY1RylH+kj4SHoIJ+iX19tHGQtYh2nouPiopqg4RyqG+KpI1YpYKHeHGMg2qEb05DhXqTfW+LmaSRnY98dmVlX21biHaNfXN7WVtRi3KUYl2Of4Rxm3qHu4GFrJqndo2HZ26IhpGRf5t9ioSJkXvIl36tjYWwh2F9lll1i2VKlH15fJlxro58c4h7hISFSm6amXeTdYd1sJmFbXB2h1hwimp8iW93f1WOmG9jeYyLcoF/Vo2EXUFIYEpMd3Z/g4KIcGqAYYuhmXxoeGh3gI5+vYzIo2R5pnpya4OJbaR+Wo9tl5aoe4WQX1pypICzbmB4gm5xdH9OcIlufXw4gZSYbp19d4uZgIOch5uAe5KGc4WMcX+oMmWXOVeAkZmsc51mpqOmd4h5hotmh2+HlaasgqSJYXR6W2NvbYR9x9/B1LW4l4bDjnyMZ3KKWGRWeJWWmJucdmiFjnuoZHp4kX+RjZ2fopSyk6rFnXaKsp7C1uf/doKImpGXpKa/UmhCdmM4VVNLh2laampodIppk4ZnnJZ/lXxwX3uKhXeJfaiEZGxwhneIiIVzeIFxiZOEc2eUg22LjYCxlZnNapVpboKBdHlQj4ifioesuLDAgGtveXZiYoWBgZCYipqSuaeun2qFfHGclJCmg3xqcIV8e45lZYacjLGdl5mrc49zb3Fyfl5feoqacIqnn4Gfqn2Sta66scHIrJSRjqB6p5urkoSFdFpqh4yJkoN2bGRxenZra39wemhxiHFlcImObHSNgrSskI6JamNeVkRCaGxjZn6Ua2qNe11jjXV3iGySw7vDtYqupIChkX+OlZmVj4eUxczavLWrqpyBgoB9dYZ2XFuDf46adoCDkJqKgaqgaY52usK+k6GPk4R4aoOFXko+cllUTj8qeVltenR0hYCUZohvfYtfhIJ7jpZxaVxggXp7WnyGf254dGp5WJl5d4WHd6N6g3GFlouklpvAh3Vxk6hvhWlem4+Ti2aUdYmij5WifpXHpqXCqKqWmHx9vqiqXFhoZVl+jH2EY3ZThXp0bWVvfH2FknmOhZync3CSX3yWbGtxalZnfIeLj4iUqoVukYp8hn9+l3N/iZGDkoSbgIKLe3mAcIxpXn5pdXOGe36Walt1bm92Y29ig3NbYmdceoWZr311oYBka1JBjYSNkYpxc2GIcW96f351pHZ6nYuysKGYdU5ik5OZmouhjKOghY95gI96dXqEe2t3g2KDm5N1co11fHxqmWlLQGl6iZWMeH6IcW+Sh4OQjI+TZJWKbIqTZI1rj6SqfIKZhYuUg5CtgYqVdodpjni4kaOwmGSgeXB9apuKhWpzhnaGc4OBU19fnYlziIWLsZeLa4SQcGeSW2VgdVsxcJGGsZdgnKWOaG9pZYuEUVxuWmZqNz1chWF/f2yKY3qLcHRdh2dhgoeCnG2Qh5yLj5KPcnJ7gJGKZ4FsfZ6Qi4iZoJqdYlKJj3OZg4OsU21deoRUeFxDeGFaZIh+nYiLsn6rnaGqeHiAdYqNdYiMM2FrQkB9gXiGamk1iZN/gaiHjqqBioKBgoxoaFZ+XINyd4yUk5CVe5Z/l5TAQGtnkph3i350eo+dTYh4Y5J1f4SUZIV1fnNsiIKEg5Jsd350hGdfaJGDpYJ8d4Vwf3ptkH1xhoF3cXJpc31wgG5liYCPh2ddd2xll4iPj4+OfYt7e31qj4qIeWhblYF+lW6Bf2pleYqAhV50gWF9gmuQk36IfoGCZH12ZYmPgG6CanRKeXN4i4l1pIOadV6Ecl1TdJSbcJ51YHRvk4iTdm12c1p4cI2OiXRvfX2UdWxkhISVhZF8mXyGhnZmbHFla3Nsindzj6WdcFFdlXd0mpGDZYRteGRoclZucoFpfYhokIWHo52EmmFncWZupY6IfnxtiHRheYeYc1yFUHqMbW1xfnZacYB7WJCRiZmMhayTY4GNX2CAZFhrjIeUe4qJfoaic3FVd4dqcFpCnFJqm2xjl4RlanRscGlsXnp2YIZ7doiQgKWaWFhmXnOGeJqeZ5h8d396bIWTjGhzcGhkaXdYaZ2Hd6iYlpeZb32qYXuhfZaznZGeb46CiYSbVYapdnuqi6GvgXNYj5ykn62fZYVvXX1kW4h+c2NXflx1mm+Cn4yacXyQgIWWe3x2i4qYp6+hbUtbaFqWrY6pfHuDmKienox2dHZedXxkXXhjiI+VZXmWc3+MiXd8iZZvnpOUiHqAb2J3WGlOnrbQb42uZYN8eH6bfIWZaX3IjG1jaXmObnFaYYOOe5eUjKWii55+e5l6qqObnpucjLmciaOwXG1ocYaAR2tEm5ieobOdoKquWltdZHZ1gHCWR1haVn1xVpjDe3d9Znl8bnBNp7PBnItff4BXX1pKdV+BYW2Wg42KbnllcZSMbpKNbYpWdpqHjZd+lpeZhJmQkImPln2viI6hX4FZg21QbVtir6uik56Zy7HTZFhgU2Mxd0c7opWVpG2bcZ6Han+HeIiYq5Rzjod6loSCam93q5uQu6ebu7O0ZGlfhn2lQ4h4iH+Ngo+PiX18jaO9n5euo8aXj4eIh4mLgpJshX2mnaGuco65mYhtmKOHk6GZiYR9eF5hfmBkTWUzYm5rYlZZZXlMe5J2cIc/naCqlpeQbHWQc3B1hoF9gnp8eHpoYmdcZnphZnVjbXZ1sXtd0pCgrXR2nnKtfYt4i36MfXmohWt5k2aan361a4R1hm55eHuDcX6SlZjGg4qAeJyJfI1qTV5FgaGMbJKRWHpneZGJeIWHiHB6i3iLnJWggZqLZIOWXo66aqTOgpOhgnWEjYqVe4eKenaAfHiGlY6Eg3BlfH5/hGaPeYOVhYizYmRQfUtUn3VUhGN9lXB9iop/i2KLjG5ygHaZb2WFdHiLn5malJyTmomaoJSMbIZziXGVoY95oX+gkJh+YIdvgY2Cp6aAp5u+TXVtcnJtZHqFf4eTg5iIfouMqKqesJWjqZGVhXRzkop7aXNLfYuMd4F5gXJ1h1mJgoV9kIaTgn2NfoV0bIZTl3+AinVtj26GiHN2dm90jm10fYeAf3lsYZFuan15goGGkK97lZaTdpZgY3ZbfoaThWyBlmaGiYRre2t1fJF7aW1zkZKPV2F2eHKFgmxua4FVOGtjXn58U4KDj3SNl3RplnR2mYaDloyBjHdyiJmVd3GQXoKQhG1ne3eBioOQmYeTeYqJfpKeqIyLoHZ9c3Fgp3V+k3h5b2OEfUlgkmRvgWVXrW2OgIByq2dwcn+Xjn5/YnuCp4F9fmuHhWhigZCajZGYfoKDZ31hjXhykoJskoyRgnVyZ3pjcJGMgnxhZm6FnJWZb2V4WVl6jYeHiHB9h5WTgZF2ro+JoJJxlpZ4k5F/dHqBi5VignODd4eKZ19cg4SMmJaeg32ig4V8kFtUeYB6g4RshYCZkX2OgH6GbYB7m36Him6eXmV0hIGLlYSYeXxzkJGUbnVlbJGKoX+NnZyQXn9pUl+Kamt8iZGbV4l5hZiVDEhjgnOpcHaGW2p5kYqffnRZcm1QXVltbIKjmpqlkIxwi4RvmpuNdqmZoI8mrpqAiXVdpH+Li6CDYnpYX4JofHdscYqVj4Zjnn2QlpZVjXlTrGpvZE+SbnSBKWBpp5ODfmyFlniOcJCjfYx5l22FoH2hlIyQmnigaHt4dndvPF8+Z3Zbe5NzaXKEi4qZcY+KrWx2eYrNZJdtLXhe2aPNa22ShmGefHl4iohydHh2QUxFdoqjV1hsj4NzblxlqWyJaml1e4aLe3+dXFVGr5eXgG1bmoCjsmeEnoeFWVpcaV2RkqiWlYaJeW96iIN6eXSMW3eKonSAbYO5fYRuR4t9cW9gqHuWgYWmZX1+aX56XXJNnJCGj5eCo4SatpalcXtnb49xl5+woJufzarkuKaSiXSfmYGXlYmGl6KdkHdukJKHhZiKW4dtk46OiX9da11Den+GfXJ5UFtkbWlehYN6bIB0gGJmemB6gnqWa3xwVmpnZoBXoKKZkXuebIbOdmJoZoR5S3JljHWGfXtVhINpbZGXf4aAaH+Xf2SFcnGHUIKEjYCHe453SmJofId+gGd3kmtlpoKMm4l+YmxEb11lg4Vug39zf3lrg3pmcW15QUxgT3NzOGR/cW6Qj4aXpISjbYaanZaGjpOaj2pzdV1PgX5en3ppbG1uaX6Zn5aakHSggHWHgnt1h3R1jnpzlG6apoqGzHJmgHdVY1NnUVdIeHKLl4uWqIN9f5VhcnV7jGxoi5SHgm50fXZ5e3BRZm9RpodheWlYco+PfJmhflBZhW1/moSnjZKOdXtziGtpfo9vdZh6enuRj0hDamqLknN/eHduZ2N2dH5ifIZ2bIKJe36ShJWKh5R4fYeNXXJwgId3jo19pLekfoiNrbC0d4ynl4Obi4ymnXphe5lykIdpg5mFaXN0bnZlbXxsfWZmhYiAiKOnXo6Rb39+d1RccGJkbWOHc1dmgXZ0m5OEyZy3uaSJloVghoJwi4OEgnt9TX5hYFpTXn14mn50h4SBgZmkkXl4emSJb3VwpqCQbXxqc497h3qSe5elipymiYWGiYSUeGJwbZ+NaqCXb4SDg5OAe4h6l4iCmpeybpiQYn1eXHJZgIWHhHZkcYt8h5N+bIptjHWKhmh6enBYilqFWm9SeIl3e3pre41tjGxvpIOLjIRvgH9egYVWe3SCd3iUgJBrXIF9hIKBe4eUZGp+hVJjhH6LineSXGxphnSIhJCViamlfmV5fIeehqC6Z3h/VF1/k3tos6ayorWwbZKObneAgoCaenqHbJB5ZY5qmJiTb4x0e2RuanNakpNvim98do6PkHd7h5Z4X3pkb115Y3KFk3qcjoyIjXWFcX1SfGtpq5+epoOFgnVwgHV5bW5pYIthc3h4U4GBhoR6l4dypZKpmKF9hoF/XotngZCXgHl6U1ZwlnCYgGt+cYXIc4B6enJuepN5YndtZH+bj4SgdohtfGp5sJWEpWF3hnuUgGa/antigJqaf5O2gXN6k2+QnIyV1KaokJOJn3J82Jydxm9T5Ht6gI6UZoGGcH13lYF+eI+VVmt6toi+rpSzm3SCl3q9eXy/kYW1z3qFlI6hjnSosoSihnh4mniFfnG1lX6LiGmfgHtzdItrdX1sgn5df3tieHRHhYiIeZSPrraffm5kgm2Cd5GVg3R2mX2Cb4aIlHiCiHSVf3OGtYKAcoKGdmx/tZatgIZlspaseGtegXlvfoh/m5BjkZmEmIJ9ZGBKeHmHkZKjnpmQkYySgYVymXKbj1x7c1KDZXFojnRmjHh0pbDXcIGgc4KUtqrEYYB3i4aawpVjp65Ynrt0pqOVpZKaiY6XgWt4gW1id4tkcWJ/iHqahXqKYH02gaNYv7ZKpJfAl3Somp2IZoZ0lZh0kolwdZ6ecpOKboKBdG9slnp4n4KYhXxjaYhpWYFvW1lTXWReiYRni55nfWuUX3R1X4xce5GEhqGWZ3luXGt8bYCBdIx9aWSWcIeZg5imbG6FY3CMjZFueaGKdI6Nao6Ocmekb5/LfnuNflpqgWxyh5+meYx8bJl6nXFlg4+Ih6WYkouDdpJucXSQYVNcfWRweneThZufinaMc39dbn97kZpqn3SSYmFhenlolYOwfnWQjp6UoYGCimF3bWt8bpOBcYeUh3aLlIpsk3Nsg5aVmZZ+iJaHhYmOX3xgnrPihYOpb3R6goijf6mLhKmYcIBvkJqLapZ6eHiYkqV3faaTgHeOjp6CtJ2QtbSdprOHloR7aXVrcmhzdHlyeXd2fIFylXp/b3SUi4JhiWBwloSMcVprUUAxdnZgkW9EV0c/gGRem4qBjIdzkYGCZYt3iISFYHWCZXeOioGRbW9ggWGJjXyyb196h198npOSgoeCcYpseVhsbKiMj5CccZyaYmyBZXuHeHqdeoWNoI5qk4Vri3WNiqWkiZyjfH52bI+KY5KAZWh6Y2+DjpF1knmAj3JmcWVhmn2TjH2TkYeEhmJZcop4eo+KZlplYH5ld1eIeoF2dYN3f6Sjdod6mnWKg3Vnl7+3mpB4cXlpiZl+lJyGhqB7s7ePhXx/cGpptLXKoaatlaGjWJCCfp2Am5qNjW2CbW+DpJSJhWxle6WfZpKkgph7gKycX3yFfpWdurCJsKhpbHRmUGRfX1lDeV5xgFuJjZirio5rg3+HrYGDh2FzhGBstJZrl5R8kI2XhJdxX4OHd3eheH6Rknaii46Uhn2AiHKcdI2af32MiouRk4ulk4/Hj4N2lmxyp3Kgl5GKiqead4One3iNkH2IVH1PZ3J1dnqnYFVzj0pNrnhyq519m3xxl2t8lWpxa2KBhGZ0TGR3cH5YiW1vsoR8mYaTqXKRt42khY9ohmhryHNycHN7inF5VndwhX5je3R7kpWkbHaDeXdlY5WEoIiSi6aboLKwkoienXaFnH+MjYGMbXCETnNPbpOYbnt2f5ikeHB4ZU5siYmeh4xlgYVjlWwojJB7jZKAeWqNh4R3ipOKXm1mYoGDcH2cN398R3t0ZJGekoE/kaKoco2CjKGApWiTp4V1qYqEf4h2Z3aBk2p6ioiOm4y7ooByho1aeHxON1EpUHpwfViAY0dYb3+OZHyFiHeTcXSAmX50nnWAdoKJnIy0pLPTnnyjnZaet5qxfIt1dYiIXoVukX+MgX15e4F3eYR+f3+Nd62XfllCdE1gmF5OnYCeko2JpXaPhIuMkYF8dot9eVtsmIWAj4OGhIKihXSGhXRigGxqrHyEvnGVeHyDb3d2ZYyKXYFtf2x5jHmcdYh+cHWJY3mUh3SMlYugcYSer62xxKWNxcCfjGZyeISAZYFUlqR/hnp9do5zp3m6oZ2zi4+9a5SAa4+CcGhebHV1e3l/pn16iX6mlZ2TfXp6dnVjf3N4RXR3XXycsZWxoZyQeYt5a2JQXnRKhpCWa4uVdJR6hGt3dI2IZXGFaGZkV3Fgp6fJcoRye5WNcGprmYytflZ4c2hdfnpNlY6Nh41+bYpwhnWRfbCEiH95entwlJBpcoOPcIyHdJtsboKAf2l9i4uEWXB+kZKgprq6eYSPho93raaleJ2MXHpybmyHgYmAdnOQWYKYgoR/kK+PsI+UbqSQjJyEXZWJf2iLoG+NmYZ/fJCka5aXYnNwhG54iY2tv6TKdWiScn+YlICalImetsCPp5xhkn2HdI6VkHmOgY1/eoF5gIR+eIaRfZSTspaPb2qDhHFpXmNafLaYh4N2ZWdLb4SBeIqQeoW8k5aDj5OlaYt3WpCPf6ebqK2xho6SioOFyriltJ+PeoKMgXPLalxjj2aLgnNsgYJ8hHV1f39mWGR3bZKCfI5xW3dobX19dYqPh2JyepJviJVvc2l9hnNXpaV1X3FgW2hreHGMhZGFeHafj495fnR1kpKMlpK4UXJbdGhia4d6WXNAh2lndG1zi5Cge5epfo2aTlszZX1Ibl9ofnZaZW9Od5OMjoJ8hJGKfG9+kop/dn2HdJySf5OUb4d/V4Z4bX1tk3VVeH6Dgpe0gnmViIqBgJGCe3uRmpCvimyKh4R2gIWOk2bDkWmMgIZ7h39+ipWOm6V4XGlSdI+TfYR9h5CZkWt6d46qfmx1dZZ9hYSMdKKKj46ckKmOY4vKeYW3n3a6ZH92f3+Je3prkGl7kZ2pao2GiX52cX5/g3mDhLnXgaKnj6u7YlZefWpWWlxQeIJ5gHtmalhEnZ1/oqajlJJ5mnt/zJeVyqOfh4aeqnuOvrXUfYeWUlF5f31pboNkk6SAh2xvjHNZgnR0emhefYV+bGVWWEw6j4GCbnt1YGxYh41hk32BenhyYneNbI6Nh5asl3uWhoZpqH+viIJ+aVVCX0pGhW6FZ393VGlabIqTeX+Ag5CNnoWBhZuZj5GqcIR8aYCXcG6Kb2BQX3pQSW89e36jk5iXoIumhmB0cmJxaHtiYGFmX3hiWFM6indtgHGEZGlzcYqOa3iFm7CuVnmCWoGUgpuofGl3lJRrnp94kmRkeEozfmFLcVE9bXBkQmSFjXdneYyHenyIZ3KQfpyhj5GPiX99kZybsYiLm218dFVeQWCKZItcgYhYbEdAiXuXnH9+fGhghIGUk5iQoJCdo5WTo3Jqd1o3hYyDjIOAmIuHc32AWmiLclZ8lqK8fo+nmJ1+lXWIinWXjnGKeIqDamiigF2Sm4R2inFqgl53dmeOfXKDhndvj3tymWl8fWtam3mCipiAcXpNmnyOmpSRmZ5zgXN/eIV2i4Z5mZVyeWxyiHRuf3qGaHGRl2pihXtuW2R4iHJ9mHt7eXB6sIJ7b2hNbD06V11CeIVOgopcb1I4hYZ5d3+Oc5F/jYVxfHlxjICZi4uJgWp/dHpej3pnfn1njJdvnJyYcXd6k6eih4l/eIWHqYuag5p6hY12bZJsh6GJd6mOnpZ/kpVugnxahntodZRymI2BanNyS2RhmXeHkqM+wamwk313rKSM
encoder.c3.bias 40 0.000556893 LnjP/3fIuoBLKuuPM0B/ok/uFJ4+PIp0WXM91C5fdmNhjISl1dZSyg==
encoder.n1.weight 8 0.00872357 ++//5/X65us=
encoder.n1.bias 8 0.00135658 7XjQXXD/tKA=
encoder.n2.weight 32 0.00940818 5+j68fLl4/Pn5/fs8ejp3u3m9P/w5vDx5/ft4fHy8vI=
encoder.n2.bias 32 0.000998339 SXePiWiJMnlojJJTmT9AGWA/gmUBZGtzaFdRaWSAKq0=
encoder.n3.weight 40 0.00884693 8/Tk8vHx6vfm8//t8Pv64e3w+/r3++b7++rq9/L09vTs7fX88Pf39w==
encoder.n3.bias 40 0.000316756 TKdMaEJPlGW777eKQ1+IY52XT7+aaVjAwHWAUmseQ9J5V3ZRyv+pVQ==
encoder.blocks.0.n1.weight 40 0.00787262 9/fv+/bw8PHr9/v0/fD55O3w+/Dz+/T78/z5+PLz9/nz7//08vT27Q==
encoder.blocks.0.n1.bias 40 0.000576195 qbOCbIpfD7Z/fn9sjeO1O68Pan5NzXk0KqydYZ9rezB0e+F2BSBo/w==
encoder.blocks.0.own.q.weight 40x40 0.00296447 ZnyPbXOfoVaGtZV6qLSLkF55cqBph1eAR3ZzUGuIdU6taLilt5KXXrxzi6V6UIpmZqVvolB9sXCma6GXtF6HfIBLlYJ2f69vVGGtr2BsUWeZd6x+anKAl4Onb3Jkq3OtcbucWXS1cZl4eZpzlZ21n3exaa95YIeqgaV7VqR6p3ezeWFte4d3YX1eW22Hs9+cs2qbcM6bhGh2a514noGfhWWHSWSVVG+Xwah1el9YXlSReEuDyHvUV1pAiXqsiY+KOnCcaWqbdp1sppI6qlqFTkije1KvjnfHkKiVWJVbSG1xfkZBV25rpMOimnqyQmPBp3lriZppgYZmc4pVm2KHwWGZr3dSnQSHT4Vqhh2Ci1uVwXJrkkmDqoqdomG5SGxhRI96jl1DmbVmq2xpxIyAYZZ3pliPl55bhYOBm05vh3GqtYWVU7OGjH21pUNUX4eAZnB3dnNcpKWRcLCSk6tnoJB8lYaWiW1ehKZthURgb2ZuV6SNm4WyYI9acGGZjjV2ol9hWYy0mIGJXHmjYWNnzVule19+qWm4lXmKsVRIW1eEi5VeiFVPe1vAsE6TqX9TeEqWcLxxaLRjXFpijaRac7NboFd0d3NiWFdirYBmL1GAeWZvxV+Cn6Cgl2p1ZHGvlFpXg59zsGM7lqFdt62QxJqOjW1mbZS5WlVuk1NpmGajd4iBk2t/l26RuIx7jHNcfo2eiWfYiHeXp6ucc56bZ5J5qVaCcJVvkYuaZI2zgnlzR36chI9EoP+Xb5eCa1I3bUquXZCNK2qXbaKDhl6HXJxgr7OZVVutf6FvlF5rYIH1bIhZjKFmDJkyYHFztB+eZsCBe3KEdEGrpWuxhpN6XFpQr5xkW3Si9IiHjqx3kh50aqSkwYw3boypmWergmN3aJWVT7Fef4ayTFtlqH+AjXvJekxdY1mAdkybfHOWa4V2lrSXnJ15nYOTfpteiF5LlW95pZpym4ewlVyVj4qwkXmAX2qIipGbS2ozoJhvlKxvlE1bqENPT7VfjmChhnlpD6aFX3OeY9N+ca2Dk26acZGbg2OUglarhGduZIrEZYWallaaZUaOeZ9AiVqcX256W2FjcIGcgbl2dJZ3XGZddWOlNmWHUr6IfIeTh4SeaIdljLy7gY+PuamwV6eEkESIkUKJm1ZmLY+DKH6CsZSpsWigkZjLZHBYV3CRnrueet1pgF5fdYhngo9kUY1wgYtPf2F0SrRilouRcMGZmbxFeUKhcX5YiGu0qJiVk3uSWlKTmI6xMpqNOpeXWIZsf4Ceo1CfaaF8cGFwRnwwt4p33IqxQ3FpmTtveqRZil1tY46SaotFj3e5pXB3Q2SeqaJSqbKgnI1wi1SYgZF7aYmdhaNZd3dalqGjiZSLdV+BVp2EXZBfcYV6coN1fHxsprZQp3t4gnCTXGuriGmGn6tvdHmwk6FsiZ54pXA7bXl0fo+sdYSde4GxLn2EgoxVbnp6XJtzm8G2ucRqoGeVZ196bkuNbGBNX619dGSCTrphoEBuQXZXX2qCcJ9jXVB9r5efaqV4qXWCgp9snJ97hVyZjEJmmJeml2ThTnWLjGV6nJSLeIxWR0OtbZuSX3Cdoq2eT3KQUZirtaI0kmtga41pUUF3o5Sdy9ebR41Kn7yLgUaRw0CVp5e8VqNnPqGqgnpsXXEuttmqLFPAmDqHeGmmqIh0RZddg7yjY4qHnpSOa5CSlWiBjmXNjaCYg31fU0xEfa+SpnyAnsagWW14b6hfUWe7RHiOmnxwr6CMbHJaX1prhnRUYmJyOpyQrGi5ab9aYltqjsKuomdktT9hkGdzbm6LhIV5XTpia0B/TKFZknDEc6GVyYDGYhplg63qo0yAcKSdZptzgoOqdHiifYlSxIZwqW22yW6Bk5lmnJ2qTHV9bEKUvKGDr6GLh6eRW4iXSIfSdWK0ilOJmGOBblmqNIOEkGVqklpwtq1NXhOKqqWLZE5we1iCPoZ9sYJut0u7op14P7mUi0W6modSantcW4CEm4ZSrJaVbT+MrkGUb5ypj2iodpPChFBRfm+oMTSnc2agUI1bga2UWaeMklO8hkGvgj2LWltRhJ+hWImNI5NIJ7h4ZJjGznRXmnCxiZyWlVpEwaKcV0+/mCukl3iCdA==
encoder.blocks.0.own.q.bias 40 0.0016367 1UVgEyrslKmtr1t9xYNz6KsxeUKJwsR4cMxW9rU9K2tgXD/Rps8BaQ==
encoder.blocks.0.own.k.weight 40x40 0.00268765 WV20lF1ssbGspWp7TZyCV5Gsg4qEimJXx4d9lqONbaumt4bGkG2dem28j23DkqeYZlp9h5x5XbdOhrOIUK+ygI5O4EWOTq1qVn9IZF1ucZ1edZ6XX1efcKdUYkaFlpuGd4KYYld6sqRacZhsfKaFd5OKSUFUW4GcmbGlfWeHwVtbdJuaX4V7mmZivVWSa35uraNqw4F5h01jjUBHrGuoUE91dl62XoaLhzmAToxJaWqqjmx8TIV0glKSjq64m11WTYaGmWGKsZutcUZzhIZRZVuusERztLHFm2uloZtrcDutlqVmr5mob359upgtmH58hlN+nZtoMGc6bLlpnoiXYZCwSpZ8qX5Owa9VQp6gmqiLLqKManZcl52au6F2g1F8RbBpjkuXj61STaaZWZummGiDbqZqV35WaWuIf6xWqoRutapMs6Z8nJ6hYUJriE9ar0uItGVQc66bOT+jXYeBuVN5qLNHXpdxsoGqaJtTSl+sxKueQ7WzhWN9pG1dWFlmfpOERNaFhFyKildHkJJ4gWeDgY6NkohtvXx7eV9pbJHAYcSNYGRxe2WlqY2fgF2vvVxzrZKuqsJ9cGaNp3uWWaVHhaVvZnaDWbKLlDx4bGBloDxkTa/Im6SBdqW6sqSmoVFcjnBWjrdOYKhQdZpJoVmjTb+Fp4KRmWFdeKuCqrebQW9DTX+5qHlbc2aUimSbQrl0m06wemdpkHyYp5ikWmVGdJ8agIxmS8FzXn5NtYRLf42ctnbXgZSxY4B1WChtjQGyX4B+S9dBTSmc1p55WKNnY0HAtMRFeaJLzKJnVniC0FC2i0lkgHMnXFuuj3+dY4mxcKxoiT/CpohMhrSjPICoc7rDcpOHgV85uWJ4Ln5yi1tLfTlcqYSTVqOIYo2Psq84SK/bmjycaJZ8mJpciI3XRrpUeo1UYTq/pl6Jn05+hl5wr6Jwo6hgWaiDqIpmpEd5m1yobV2JUGuIwMaMsbBnhlhxrYJhY5ugZahZkIhmkVufa1ZTcoqWdGRrfp6FUG5lpWOZgcphhJKjUF23rrK5hq1nXEujecK6smZxpIe0p3eNfH+/VcW1rJGUemO/YpeFk2eNXLfEl6Kii0xgSGxMYlZCla21ma9GgraYjqdycs13fH+MfXaQfo6Ju5SPbE05oNrGSpVYQ7CKV5DBgoWQkoqTbZhOflWVu2NjZpyET1pvaMp2iXRznXqzmYmEqneFbqKWjWs2lqthromZiovCgZSWQHhQXTh5jIyAZ5lfhaKsg3BVVZB/VoTRjr9GpiWgglFfVmV3No9Smp9uy552jFhweFmRN1h1WulelU6asnRoequXdJ62UmCybGlljYS91nNlojujYq6gUGqPbn2DSnaOk3GytaRZnZlgUmK6i3maaG6EtYmSVk+Ifqt3vWpyemd8TIp+e5OVn2JnZVmZrp+wYnFtkElBfE9Fr099fWGXcZykTk2chbtlYGdOho+9h4yImMuJa5KeeDuijsaUh04+VqORhza3VcFjh5OBUtVeS11Ch7Opmm10gkGQdrWucWeVqG2mdmx/rFmfZGitc1uhl3WNZI6xnpCwlYhofKGfOEihcaajg4xni1phP6tfREaOq6x3kG9xZTafsaLDtoHGb6licXFYd2ZJXkW8tU2xnGJ5intzVNBQk2OedVYTv5ySQ2hUVn9DZGWsUj6rToYzhKeAZbR3e0jTWnVmtEKXlKKJXZuSTklifk5FWUt6aXeQXZ2Bs1rFPmFSdW6hNr1QnW0/bzWbsYBtmZCjYWgVVn5zP5taoL2LwliSYHByy9NovWyZcmV/QJqtf3lRh6ebcXWpVEGccJ2jMFCRrYOu3JCxgktAW2f9iWZlhURVS2qYxWKAfoubUH1EN4xcfWaUo4p/o10ss69BmH5LV3JTnoVTYoFlqqmEeIJ1lFLDiY5io7LApHlRZYm8QC1vunxkhWm+iomMcARNco6PX5+arFKqa7MgnaKRYHub0VdiQ5R8i1lOYpZemCWqdKpqmipzb4ixXnJ7f5+UaJakap7wwWq0ZU/HL5fPY5Srp3FYQCeabqF+SsCIeaOXSnF/aESrs4ZhTVlqOyZ/TZWIhNAzJLByzOPbc7iSu47EfbZeaqddpGSkdIOcgI2xrg==
encoder.blocks.0.own.k.bias 40 0.00118537 CnbM1RmBeWq4twuVO8N9l27oFbn/TKA/QDi/1W9wH8e6eS/DK9YarQ==
encoder.blocks.0.own.v.weight 40x40 0.00186174 LI3SsUR0mGZxuzNKPHVenFBdWZnKNKfWR0i4YamcSqSTW4NzWHY2K4FGjahwNTKmikBvoI6gx3BlNtGEZn1ZkLOHi16z2DlhxsyXxIOalNErrKdvdLBVramkKeCNKBiSuLa6onpyTKF7uoiRbjt6SKGXRHlv89IodZhfdDxymMdjY4mPqDrGgnVjMGwymVYYYaBaOWHKm6BWWqC3PcQqPUOQdZQ3QZe/OHuKaapDqW3DasFZPcdkb7DGji5ZqXvBUi+Cm7pCVM2qz6+MbztfPqunqWw1ypeMaUyLos+cm85mxXEwsEuVxIdij9GpxXZJbI2Yy3fgYEnAwE2cYItrIpg1Ry6em0j/T8WOfqPJ5RuMWqCdZJXRt30yXMeOtcFkqHJXVoSPrdtZdmmlvMW5vCRRL0pqsFa7yrGvvo1Y57iQQmesgYpdpppjplqPb1aCO8x3YJ6hutFonrixvowdjYKjldNlZOSBrpN6Jbzajlq4Pr7IZXmsjGyhfHhvrbqVhDOppES9uGWANYGST2uev6NcgGDalFVuh7JZnCtgoYfPsaxD1LZhbEtosF2mhol6uoo6Qs/VebegO249qpuif4dOOWKbdHNGVktvyWp2WkgrVmdtQnTFObFJk4c6VmdFmU7bik1Qt4WSw0vNYE65Ok8ulXjCcJOVaoxur61VaK4kkdBvkH6SbHd0qFKKnZFVYqVyz4OxaYOHLpd+QIGUv7pna3xeodawOjpPb2VLVERweccjjU/ISTlzxSx8R8JsS0eh4I+iwm2a0XYdhY2I2rpyvESGmo8/vnp+em5Y14teSd2/mbxqeZ6Ji4zMnpuZYC9qNkt7wUi6TiI3V86qwmVAcOHLQ2OAxkqWq0VJTqJLoMUqarp1nmpby4B3pU9TSFdNeDmEjHJrW9Ouw3ywiH9Opad0SU+waZaEyGqZUUq7SIolcm20r5ZesZOLfnLbqYs1hqCwOo+8mUxaeaI/slp9uD+2h2llu71zm4hIxSqtrG1iOrWFUECJwFCvVVA7z3BkmGeLQn7SLKxFvGOMY01APqHWbdtlUXqQLn72oZZyYU3XNV5AfmDFu5uOtUd00a9VY6iMyWogh3MulEOs06PLT1WYjNuxejSYzZVslzHMj6XCv1xPdtdxt1imQYbFPV5zNzl/ephzv7G2cZRVpbmAa9k8nsGks0Gft3nOYTrNqKmjnpSmLcWkqTNQRBvDhDxihsBh0q5sR7nNiCuQaVCUjjKgjlS9fMU0eVyfQ3BdxHB1PUK0saI5eLmKn8t4X4QuesCSblSImDuuPU89QINQXDZ9vZfHQ1+fb65QNzpzvFRPhrY0YntJXnw3uJCFfIrcgIqBUil5MqlUjK9YVzptwaHJThpkU6xgqDuKm8G0ML+k2KI6lHiMbm5KcFCmSoaRf8U5uDFcPk+NcXW0qZxmoVeXRjWsyKxdcD49dIGhv5dgt26XJmeHk7h7Wc5RmHa3oKx4EtuoqLumpFYgh0O8JmCRms7PgK1qaIyQgmtRlKK8YIeyVGe8S5dmZieqiTx5k5I7esY0Ra1BTUSTinuahjqPLkOkfkxYzU5SwD9mykeerXk6Ti+2gJBPN2OWnbRqKa5qmHZbXHpAT3GW0ZzMep9TKbPE6KxQNK9Xb1a3u2WNi220nGBYZ1LPaYygj7yJaViv2kBoR9W1vMlpqi5hOlpDo9dbMGCHl6dV5LCAvkyDjoi8opqkWMiEW4xehHqJsqfPP3lVQTa/j+fVq2vFsadtiDbHxWx6g5h0OX1UnTJIzEKliT08g4apfle5f6JlWUtHKraqoDeYM2WBrkaimpbOe5dbi4UDvq5NM1S0O1RI2JYsV1i9laqOPmuvYXuxfV51YCSegLFddEbLfCO+osTig5m5gGOJcb6tuoKWjXpuo0+81jQyulmRpYyNgUSk0n51VohiSGxieENrhUN+WKCiczxQOp9aN6RIir4zMUutwIVDXSg/qb/MRa10QKaWfmFEnWJ/yzfVqTpFcLR1YM5ss8NMdEsLwdX2pmFwKmVxdToxgDGIZKvAt1yFX5rRPMxXaieQSF17bK1MqIdG6LqLJ+pb/baI0US1dYBnvSqCy7NVlrZRX3t25p8thGqGd7ViUGgWxpgurr2CgQ==
encoder.blocks.0.own.v.bias 40 0.00140061 MdMP1qzWOmiGtKGb3ZNGW6jQGCkz0j6pXsd/ZNH/UtguKoHVgrvB0Q==
encoder.blocks.0.own.o.weight 40x40 0.00204394 iVQ1a6ySezuEYSWXfWqRoDZ6nrtnYUY+ccusY6JndrKtfUp4YIXGiodvhn50L81OwXeNuGF/VFK3rc7So72Kv3lutFVwcchak6ehR4qzYIZRlrOJkKN+cqVNqbaGTKCpfK+ShLtgsVislqtbvaKoXGJvoqaElnB0k52AUoa2NsOMopy3xnCHpD2tI09JUUOvPF0yeLSqY46wyHhTrWg3UnCWyKtkspeQY2qPaKGbS7mBenN3f1nCeIpkSfjif70/dGZ+lWdgXLSggphxX2zCXV1+iDOQhXCLdzyCnF+JlboriKDBn+SlX46+MqGSKZVJOtCjuMJzV3ybi2OjXJ20Wpe4Vkaxu4x/wJpvNEaBa59XWrRjlryKuHIvX1dMYa/KvZFthpqkOLLIZmzHoES1fESAo3s/V7OasYK0T5mjdq5tr3GmVql2ga55cXaroXp1tqbAW3ZSR3+LYWZ0WVDGbI2nO4hMsmm9hVnHIEpkzEamxYtqVGu4WM5Qwoh/Op9fAWS5gtfMsXhGppitvMKxYrFN52yBft6wr2Cp0blJgEPZXJvUglyqulpCdnTFalRgcsmqqa1FmNk+RmtCgLF7jqhERnm2Y9lSJpaNfrF7iIqPX4eOXtFlfDR2kZiyaI2RaTe+eFycsL2UtpxLsXWlSZ57nYqdRHs0c0o3Nn9tga9HmlJSgXWATq5khHuKnJC2fWg4S0JVn1U6Qy2Qe42ZuoPTkFY6gIWbPVCNI1CoL52ybntxU5BmVohzYpBttUSDk390pruBbJuDjZ+glHBnO5JMzYOUTFGsajxbRTGXvEKkiXuFarSVOZWWjpFznUqDuqhCrohXn7OvW1lqs2mpjmZkgcFcxVNBUsS9fZajn0RMT4pZljiEcaQxhV9gm7N6cHEovX5in3RfTlGxo6NNPnU+jJelPIerbcWvT4nKOpS5omUaY4FdiXhQd0isk5CYbmuQgBpcx0OYsqGvnFN6qFC0eIB4fJV3zlF3GkSwR6dkuY51ynS3po15SIRwQmaznIt8eaxAgEtbuLpeoqthlT5mrH9RTXJUN4OdUFRPWYMa40/UxzJtMk+uSbuWlnxtkp5YbGtfRzpuq7RmtEeEvoVyYVKKJ7lvfH5Fx7ees7+2lINJmZaThFLOWCCRyFd/dT+RTV5hpyeKqJdJmaHEloxPp4S0t7iPTbhLg2Kftk2XvT5jOXNauphgPHp+R4dAVjNXZsLYMmNJbI2zmpNnm3xAi6ewXmNodGhyrTp1t5dopW6Sv4M9X0R4g3yALoyZuJ2qMoSDjMPAicKuzpZrmFBxob+lnUOk83N5PnsxQYjblKCnxVZzkWm4I4lxgpFWv4lJWJSfVJixvnNknFVHaYedtXlXc5TRrDx8nWCgc1Zzn+Ciboe5wYhgXqtGklPHPl10d3NZZU1HOK+Fwp12g1GkwjeNzEkxPk2mrat3NLhEl0mNfDzcp4GpG4iWu2OTtD5LuG1STmuFp2qcr5xHo3VaYoB7hLecYau7XnVWS6XHjHxoTJg/xHqCXlWKdKGsR7uYQqddsGZjmcJHllnGdJ9bhpymnp1zQoNgQaqsmkt0sKZbiHCBTS6nbmrHTVi+snBHfsuyimWogoV/XVlXbYh8mL2XrpZUqtGXf19Gx7t2i5dkt0bfX1SQZ5ZWbo1seY99kq20hE9YSTGFVnems4pzb8F7yqVnWY1hsaRBytqcnKSKkI47aa2CCXKJsdWagKQnQ6ybT6eAXXihOX54bk2vpqq2Rqqggy26fLhshblyaGRTroeOpjxKMo1osrdbhFWqgpBuflRkikDPiW2PVZxlcbm2n0s9TIQusTygwLeTiIWqOoZGtrVYT4R1NHPAcpElWKOQTFQ0zA64wKJ4KjOiSFNUTKm/UHxqhZKDR4x/olVBUXnW02l7GG2HTUywPk6Z2ql/RoZ7YMNMNXyCu6p/d4tpvJaLP8JvvoHNaI5orzztxULR1689RDikbn6xpHKtX4xFPLJmv7qehM8+U6NAV2ygRHBcs0prybp2UU/IX9SzoDdVZiJAnF16lJCvSmRSjSGzfV3LZp+5R4+xM0hrsLSn0VB9c024P4SCXWh4iKVxVmaJqEmbwqDFZ7t+i6mJwnPTUlhYpHGurcdrig==
encoder.blocks.0.own.o.bias 40 0.00128423 ENSN1ZE5SF8/j3GldlmS7DbAGNerF+TQ+IESm7+v0WRTaQTb/6mfMQ==
encoder.blocks.0.n3.weight 40 0.00882011 9O378ezu+Ov36e//7u7w9u7t8Ony7u/47fTz9urv7+rq+vLf8uTs8g==
encoder.blocks.0.n3.bias 40 0.000693009 v3J9ncTEaVt1cWOLbIZuNuppqAGrf79AUHVntYuReT1hYFNWWp79ng==
encoder.blocks.0.think.0.weight 80x40 0.00277546 f6SWm6NrhlE5S3DJaGJZgJhQbHpXmHAvmZ6inlaakEtsWoKXUYKpqZuYsWF4Rop+kratlaptjE+7hXVtv41RfSxWUSJ3pJp8WoyumzqIXNdnqJ+yXWzLXsFfbGCTl1NhX40BcpxVo46yf1l8nJJ5bGVmJWuUb5pEvp2eX6Bafrh8LVQiYFCQyF1Xm5ZhmHC4ZZS2iZyqWZKAkV6fkLVyVl2KTqeTRKJnlYCCx4NYs7k5lpNtVztZpm13iY5YfGqhhtKScp+UcYDMn5i4p4+2SSi/hGyNmVmurnFbcMtStGWV2GSHm2pNUogyx2dQqZcQXq9PcIZ3Lcp2gX1IW6eLqWuHZEtiwKNRTbysbLBnfZJam89zZIaRl0WJoU+sbZduY3uniL2VOLVUnFKbcLrEj2SYfYBtL6xSfKelmmu/iLhAWU+bWrKBl5NpumdNqGNMaad4d6VOe7VzvoyUd5eDdHynm7y4iKF0XoKwiLGapHFflW1kdqV7imtbgVpPL5i2zrWKfHGteU1hsqSZrXx2YU12amJeZi+DzXxugK6urU2TbXZ9e2F7bYSTaqeCtZ2Qa3GJdKOHYXVeRFtUrrGep0prprF8pl6pZGVoomdCWZ2YjjmrmGl7jn7TZpK5pIO6Tqamf5R9Zp7EzmGuU21UYl4tZiybnqpoaYWwq2N8szGddka6O8vag0jVxZ1Yn7RNaIhuSzGBbZN+ZEChms1i2o2Xkk2CmJVNR8Krojm9QKO1UrlHaGNyrWihr3iNiH9ksGp9h5KtqVBcsJqSg3ZMZz1/1G5IWD9yi7dooEZ1R2nAgYGjZ6wuTIqdZJx5TLeBYoeziqdvjKtxYINtRHutjrNbtLWnw2lbpIFfTWxNW5KLl2dFdZpWWZJMQGeOpV1jfYd7h5RhYY2IomaTjJBfkJFSbVNNh6mmrH1SV12Wb2mPbH9+oUOYcH6ZX5ZGillJdmG+f6d+n3GocXRdl9V1SJF+cIfZdp5mpaaUrJ1Sb1OGN6VlZIWAKW2kqcmtck1SWqpVaJpfaZ6ghnc+lHVjsmZWxnJdj7hPlXN/qXu0hJWedUZ+m1t5t4BbtKxTcGeFlqevilBZmbJqmWCpikpsO4JWi259tU6LhHqsYZueXJCrTK5XmMGjUceCbZOalFd8W1uyXnF1x2laVWWQiZyKbGSdbeZ3mnKLrks+O6RzW1eymlpQQ0ZFgkA4iFu/zL2BQZiHXXuLsE1Sgp5oO0o6r1KdkWSRXXmgc1WmamqakZm7tkeSUm+ibXNnm6S0nImxeKF1j7SrepGivmyOcpJ8nKpVfVN/yGmsQ3LKgMGmhiNCgW+XoHqHoXlPbtyW02Zpg5BhZIuhiITfaWFbkZlVX2l9sYuZfbaJfsNwTZxaw0uco1KSm1RMiluAfnhmZpRJpm+Gkl+3ma50o1GHlmq8tTy2vEZcUUF4bG+hvmhzlkx2kVGGkU5WtZ7AfYDFVkO2XHqRaoiNj4WKdKJdgd+xgaNBW6CuP0mTRDSM1pNSn3qy0GxsXYqwHKgjgLnCT21gQkmCYKaev3m/sWmxj06XRa2lTa2vSGqpiY9urZNZZk1amJGNQnWigWqjrZBUgZWaglhAgHR9sJBej2OWcZlVcouxVXZ2XVpiioRtcUVfVaNhb1Fyu4yMep+XU4R0e4RUm5dUQ4yZaKeke19ZXXCcr2A+cSqTw2lLSn2uOHa0VFqYdWitc5NryMiDuJFhWINosJeJmFhTkGKvgMdnhL1SgZOAhqp9u6V8ao7QhlZCRGafeJR4UGybbqmbr160dcaAsXJ4bmCSoqeTh4p4r1eAfHpwk5Gvo6hymmdiYHe9eZV8OFSdl4iUfCVqmXhWcX9SWqSYeaOwjmGkb1aqT3etdYWhU3Z+sXVQS5xxpF2Jm36cS3WFwV6tiI5YU5Wgpp+RfFVll2S4lVuUsJhXiIl6hYdsblapZ712tkxMjbXRtWSEinhknqJXULyMeYx+YZWUnqucsLVrUGx6cEW+xGSvl1t4gkhSuI2vSG5tllKaTNBNa5mBjK18eX1sY1hKf5qqTzypildmftFtm5hEfT+zh5+YkHGso1ZuqqRbTKFNmJSjm4zEL2+olmBzhIpkxWpmRIWAjZm5lqJ+LUFeZUyieYuxhWShk1xfhl5HWo6Ao3OSdFZPe4errmFZaVbNnZp3uox2nmp5ZKehWEWJcKR1lYBYd2uVX7NjvLe0hYBugDKDSHSYqW9ZoVFBu25djqbAoKPAdb+os1bAmoVrc3SqiVRlXimUsU+egEdfjaOQs3dzS1JQTmJqXZm8zod6X1l6fo1LcmFomZeOaJh7mbSeYqWAYpWgokFpWqCMlKqIZX1sqVNqbW7Dp0qQi8mghK2EoYyFxKdTimydkDRMZYKQbsOZmmSXUV5Inm67VWiUh4WNn3KrULpZlLVIY4FtnoqhgEZieWdeZJhUwKFFN2KfT6xkToO2XrJpmonGr1VerHNuX1WGaauIZIlfqFO0kq6Cepp2O32YapuQjLmcu7KIUGHCNqZulUZGWH+QZG6CfX43dFWupnt7bo+9Wlloc4BiyY0/Tm9QUmyM44WUhIaknI2FuGOQe2d9OLNxJbSJf3dwrbalejpbsZd5VE9/SX+VZqq7hGxen7ifsMGnOZOQq2lhr7qURlychbiTi6yURXKjV6Vhc2FLr5eqg0WlUoa2dnagqlVPTYSApl69XXJdarGRTFurfIqXVlurtWeMaXOpa2yFYIxnqI1aZKqFk5CxsYaPe6dlYYm7mJRRmX5XU6BLZrCNpldIgJ1yQWd8xJiqfHm1lTGSemOQNTZ3qm+bMbmGlrh7i2dYU0WBhKeUq0p9bbZEdENOYGdxtIhshJ6cuHOwoHxrroGUfFKMmGVGonRul7KMXKSGTkaSYXuDb5tVJ3VIc7GaYqd7jIdFpW6vX2R8dpmRcrJ2iYh3cGJ4PZJPo2pedoFZebGieaWTn5mey0yQfoJdzYqav0R7XLc/vno2cXawVGDHen+NYj+qY3E4lmSyjcWud4KmpYjKNYqVpLpHfE1uYVquiLNSkYqfp3+cbZKIeIufhV2Zb6iuW42iilenWY51WZhxjIR1lLuRMmyuYICIp8+lsXygqUZycWGhtXFeV491fTKad4txhoSybIl9jXVpdGu4q5KfmsS0pkusTnJQw382e2mwbVpUrZK3wVe0fnWGYkNDeHOAkHiUyY6nd7itXlZabF5RpbCgdJFOmHqHR3NogY5ycayLnl2bUrucf3iGj4akTVBnWlKiiGMomlS9pVd8WnCFR0GDeU2KoZCbgW6sRLNft5OCU5Z7mKVlXz9fl4eUcYDEh6dwjUyHbk95gq1wWWiAtLBwjJ9siGNte5OieIJ/e5LGjFSvRGOWa1pRT7Krbo6oZHlrr81Qp51GW0yzpYh1mYmVlHG5p41zvGSXrSW7pFd6hl1Wg3pYoXs0pp6yfuyOn0NZPnR3m3p8vqiWenGzhJhYlGOrUWJ0U7eTrIxUkVqoSWdqdpNlmUlKMpiBpINipZx5QH1kxn9xWL6XNne9jVxvyHiWfZmgkp+CrW58dlNaWGJWc2C7rMq0S1ulW6CvWpaLk2NueGWERI6jcFSGf1nTbrFPt7KJarrKZ0S4XUQ3bzprj2F4jdJ5pmOGrFGrTUuEaXJ/QrVQc6x0XUrLVbLGgHfCSnNeXbhzuIDbUGa+bF2ggo9tcJxIgD6mm1S7YlKXXKNP25RpzHKVfpSwT5udcZt3dJFDdn3DeL9Xup6bhHSHZ0ybTmiSiZDHhbVqoDZPV5CeX6KNl22djVcye1mXq4WUontpoWudqYLXjL5ZaJpUlLmEkFyBb6YXh69nsV+5pZWomYuMm35ufKV2lIupPVt3l6NyjmtOgKakhIutg1psXFt3sYJiZLV/UUHEUGuUnqshl8G9a3g1O7DHgXIfhajOuHBumaWYV66baH5JmsR0eI7AcbmuWDhzppqaj5NthEe0ppVoS6hSiqfDNW+ipoZUcmiETFqRXHGAzptZXZ+5n6VahVerjaJxXkpJpqamR55YlaxYXUNyhJ12f1ZWgb6TVHSXjIByepS0jE5qaW2llWySmlRxl2Nup2GvklitcbOeYEqEwHum1YGuany7X8CDhD+Ac6ZXnYzKcm4moIPHZauPaad+kl2NqJt5029VdppJQWigacNycF+VqqR3oFiLc19NmnVkbW+der5+QYChYJuNy5t0vW9SonZpU4tQKIFHishmklp8qHJ2d4yzh7CQV1GjkmyGomKVr8Y=
encoder.blocks.0.think.0.bias 80 0.00154993 k5FJUz1Mq8Q5G8dWP4GgiOgCTUhmt22hS2w7noI71HKcZmgvjXVLmR/Uf42uItxaSHZze36gYF0fAcEmQqVHGGBx4RN4GeU7nii2Pmdjfa4=
encoder.blocks.0.think.2.weight 40x80 0.0033663 kpOrm3F3Y1JYoJZfpnSFVX2MeZihi5SEeZJkaX9+bVuxmmdYgKGCaoSln39xdYWbbmx7aY1ni2dqmHNRbHGWgnWSmpNqh6KRer52jHOSnptXXV2hoYB+dWB9dZ1bT2lYXIpXjZBhaGuIj5VrhZCBjoltdZiPgnljiFuApWtxdnFwd3aUinZ7iXKEd2SFjpZsi36GlHNmin+AfqGBo19sdZRwdo6PoYdanoh+klRrdHeCY413gpeHe3eZb56ceZWIilSBp5x4cHuXcZtbcI6LbXJgf315nIeYc2+UeHZjiI6Uj4OQmGZ3iG1fmJORiH5loo1tbXtNe6p5f5uQqp9wl6KVdotoc7WLro6TnYGNfmuJZpKKcaV3jnOTkmiSiGubmouAb1RfqJhhkpyDgIGMeWJbiGyCn4OjbqlloGSVnZx3kn6NbndwVHhiaY62f5lXmn6Ao3mMm6Gbh4mQS2KUeJJ2fJtlaG5XmlR1kGFsfI6AZGaiYFxTmIVpaYKFcIprWZJ5c4yghGRujIJ7iaiHdopka5Fgd2OAfo16a6t1Yn+JjoSRl3m2bIyZfJ9+b22VbpaHg3aRkY6RfZGQaZ2Rp4Bii51taXRohmV/koWRWXWli2mJb52QeIB9kGWWfWiWf3RXVohtjXyNhKSIipNbjImJk6hsgWmLk3Bdc5+Ugm+AnHKBlWJvbpadmpVqdlyrbIChgYZignqPaGJioo2RiH2RaWineHdqh5KNboqZjm5PbZuMaKOYVpqhgIFwXJuvi3KZY4uIf4htZ3yGYJ2UepVfSnyNcGlbhmdee5GJkIN6m5mGSJhohGlmg19ShneTVaiMr2FhgoVpXHWTb2Jukoh8b42In1+Clp1Qm4+JZW6EbFVzioijd4NxcJ+eYW2LXIh2gXpkjYh8dJVxa4Nwo2V9bn6GgoqQqHVWqXdtjGqMf494go9xXpiVcndajmhugbGUamJ/j5JVmXRsqVarsH6VhGV3i2lnf4yNWVFogHqUZJp8XqBthot8uXqRiqOmknWFX3CUk6pEjoJ+enKVX8SEYohyf3OcgWuGeXuFcXh2pVKCjUiDmnGtY39zmlVRhopPZXugn593mIGLXX+YbIhtclGHdneIiG2rlnKafY6Odp1clpmKiYR1kZGNanNiqJKhT6qVYImNjJd0k5CEm4prn6J+iqN6jJWHhntlop9ubXGUeW98npdohXaHb491lXWAoXSAfXZ9Wp15Z4Ndh2NqkZZzX3FxP5toZ3JzhZOGeIqChIFni4NRnmeWblqbpJJsh4KHiWl0r4GJmaGZhZCImn9vgIp2g3mPa6V6p5CQYXChkHaZgpePbYGQYoGMgXJ4jXptfpx6anh/pH2fdI2BXaBkX4F/f5Z3pJhwgoR/pJmle6JjTXiQeoVKfIeAW4aeg2R9R32AbptZgHaFbZKHdp15bHaXX3GUXpxsl1OMe4KFjnyRd2KSjGR2lIOaiISQpGVRhqVqTmmFbWyRbnZ3kIiAsYdKWaduanRhZ1lmnbN/VHxYlXJwZ3xvXnd6d5iOhptAj5iNj5mUp2x4bat5fHKTh3GEcHB1YW5vbnCXbrlXemNjaGJPpqVUlY6ffpCWWpV0fHSBnJuUjbJykJZpcm51g7prbJR9gYp4hGamgaF0g49lnHKZj4l2bJeQh2hraKdzm2d5eJ+abpFfanWPhXWKjJ58e5Zxk55ueW5uZH+Em0J8iZtxUouBmUt9iHJWmpCEmVqApoKSbo98eYFdhHFpi3mEf2dZkWh8ZpJgk2d8qY18g454dYRfb32AQJeXbYqcaHOfpkZ1g5ODbnBhlF6UooCJbaSme2eThY51Zq5xlIWIk2pwdoGlkICFgYmYmKSMoWqhfI+hhpiGX49ynIJoa5tmoH2Od4tzjYaVoqZrb4N4e5aVmKNrdJaCyr+Qg3NBs2t1d3p/qXmGWWmYPYqHinqBeKt/b3CPaXp9fo9AYIyOm2+DYYZmgKemkJpib5JYgKJij5uYiIGRaKFbrGtQlImVpJdfkHKZnXqGjquzb6+Mp5ljppqEoIqEUGmOX4J4RpFhW7Z9bZaZWqCibXuPuHuOcVN4qYN6e5Koe6KBfbeLeY1wa2Fdb2mfaYuEgmRsaadnjmyapGKKroVPj5xvunC2mkSaj4+ph3x9lX10d4GDgZF6ka1znJaDcG6Onm2iaVJ9hISGiWRVmGtwjHyntJ+MZ42hrZNXgLZfknyFl41gcmuBaXSRiXF4g6yPe01ncIxVcXldrG97kJd6bW2Lh5WDd4uTaoKOfXajk4WWdKRSh2iTsaKXm3mBf5RxT4iXmH11ZY+Fg2xecL50rYtZjK+RhpeKXWSkd52Lc52jaLKOZmhlgWlMhYOIf4uygX5phoyAVoOKepObeZp/YZh8cn+BaX2dgIxnlXWBV5OKaZuRgYGIYIxrnIF/rZBvgphnk5uEh3+AcmN0boxoR4Z/f1abnk6OkXGMc2dqn1dxhZuQnm+HnopqcJeYj4aVkoRylnGVlo5sqV15dnqlfYqzqIecsYpvr3CZjHZ6jGxmxW5vY1ygdo6QfppuiXueh5rXYn6IjpONUKWTaY5wlnR5eWCqeXVkonaQo5p5iE+inn6CfIWQVY2Yh3l5W5GUopGampKclm2gi5+wqlF7Y451UoZvd2Woo5BtcYGZp8CalridfYh6m2ZeaJKuimGAXKJoXWx0gnl/eHt8g4d2YJFujWBgnlqJX2V4bXGEcViEd294nkaJaWJgdGileIZ0YI+Zi42OWpBreWZsh4GIhIaYlZR+bo+Kl1dVb192cY5kb3+RjGSReptseXJ5cY+RYYx4YnFrZoqImJBWmGCDmoRvYI1wb3eHXZh/g2xrmYKMZW98nJWSgoFxX4GQcH+adWSac2h0R4OXaWSCbW+Fe3JHjqNbfn57pn6DiqRziJl+mFxhgnKKiYeHd5h8aX5dbY+DglxZioCUi3BUfoaOdneZeoRdlJOclnxuhHR6hYhxYopYs2VvbHxcyXyMl3CWd2Z7fWhiaFtqz4l6fmuQh6Fxlm+6nsCglpJfjImObWaUnIlrXJp6aFR4sHGQeJuog5B3rZt/e4mclGqglJmFUW2zQmSpbmxtiGOiZFKBc0RlmHx7dWF9XHGjZ41mcmuLfXVhpHNlrZKAmXyUdpWmk4yMfntrxpJbk6Ogooxhb6Nwi5V5Z23IlV2NbZODgmZziG+SgbKGgHSZgaJoe6dmiYtrd6RgcXVZlIaCkm6DdGyCnHCOlH6Wm5d9Z2WCYG6FfZpjkVmzgZCQk3t0hrKOemGnnIlxkY5/kIx8iaa2o4yBg2iHiKCKjKV7kneGbHWNcJejf36QnJBneZWNZmtobIpjn5iTjIxrjaJ4d2zRkoJpk5lznn5ktIaJkY5hfnWVg3qEcKyLVJapeGeohXCkbYWTSYptoolmkIFqeINuZ0+NYqOZgaF3nF9oZYlulZuKcWKGnJOQd4hfgpWCnnycZIeFjnB4rZtwgZyMl1t7XnlefHNgelmCeHKJbKZWfHR/jp1FYWhreYKVa3d9go6Vh36Qf7RQkZhgd1ZsgGWUeIiTjV11b1WGh1VtjKGgjWNtlnNvZGl/dl5qopWJfXt0dYyJjWxnjXh2knx+fWSypsGDfox0PoCOeGd1hYJoZoWUeH6NfXmPjWZ1d5eWf5xxi32AhVqdlmqFkHt8l46XYW9ofF+FhEl9cGqNjqNvlJungVaWoq2ylXWGaJp6l3JyjI1xmIiGj5ZgdGVOoZtulXKcqVddim1yqZEBk2l1aFuBanWYiUF+UGBtfJNtkJ5xcaSTipKNSIJ2XHFHhY6MaICChp1hr4hVZYJllmWFlHRKU4ZklJZ0mn+hhrWUgHZleZ+RelilmYBgXrOgnJhlgZV9ZYVzhnqNioqIZn9zjpxunY+bjWyNlXGCeGiFf3SAcYSNZ5JbY1ybipWYdZJ2bGWegl6Cs5J4jaOgbXt6p5x5gnhybIalnYS3a6JuoHCPnIKXdZZdjFZSiZRtW6JlZnGdq6pron+TWpKLcJWEYIJZvHOUX2yXaYqPkrJbqGBpcmR4mXxwdZxrbJydipmdc5uUl4driaCnYZuUY36Vh6G2f5hmdIpbnIODd3Vtp2RmXomPgKR/dXl9lItWXpt5X4l+Y5FSlpBkX4BVmmeTnY2mkpBJmIVgaZ+RQnFolk1zZ1aRe4F/a1WXU2mFbjakcmmAWXeKjm+FeG+Bcn5Pc52MkXB6gWSAfptdep2dlZKEf2SIaJ14a39hp55ViJQ=
encoder.blocks.0.think.2.bias 40 0.00101991 IMS3zVoBOdyDtcRHOUFApJYrrlROw7T88DR1IEK4cL8lO3lSuiDWfA==
encoder.blocks.1.n1.weight 40 0.00804019 8/TZ7fPx7u/16//k8/Ls8PLz+/j07O748/Ly+O/u9/X89/X46u729Q==
encoder.blocks.1.n1.bias 40 0.000997344 i4zFqIJfKLFednpooLOPna9iiIhoxINdcpx6f4+Fd3tiiopCAWWodg==
encoder.blocks.1.own.q.weight 40x40 0.00312656 mreTU2Jvnqt5oppDm6JyhF6zWVejeoSbiLGgnZ+OsVuyVKmFlYltf5ejTZSPqZqde6ZSlnCFjWxgYKSMZaZvY4OvaKBSl3J0qpZJq2mIraJLgdqJZHRsj7OoqGiqsaZLi4xkcGZQb2RxlTKbb5VHenlmao6EkXNmn2sea6+Z035Bb2C0N2J+g2mRb4dlnMO5kmnAgnZcgbWBg2x6qY1tlaFDI3dyoHpgU5xpc4F2WHuBobR1hJ2Lk19vqmd4rKaTeJVnhGKoUkpPsptunl/CgH9/dGuJc2WRo1aIuIZViqTIg5iOMY9meVaKmHNbjnRjYo2wNq1uWGmrd4ePe5+Pk4uGaZ6LgEGocmCQenBrY4GklIFoTF1xZ02fkXGlV0mUeHe0VrapfHpJV4J5dI49mrGTia2vmUuSSXVjamtqnoF+jVmyfnWOmpN4mmpygpJebqKhlZSSwYeVW4qCqnGGZ4CfmoWKpYxmXWzUdGBlLnSMYnRUunCLx511pJ9TkF6GmIZGd2CffJiMmXM9kEuland6N62veISX145XZJFSZVdljGVWnn9uaHaPWqNZWJBxnauMqY1oYnhcamK6fJqKZlGHrWN4p7Z8o26zVX+itH9oiqqNlFZ6YXuVl55zf3yCdYbYf4h9X1t7ioG6YGqqrnKBSqWxhjeOgrWtc41hoa6cXnSQi16OsZCOvo5mc2BxZ3nMY4vCb+xKfIlukpNxW5FurYdHn2OGsHWMrGavVL+BWamUtYmDcDd/h2Gdi459hXiBpHGYcJyLj4iRUkuQpnGdcZOCrVeMeapigJxWcny0okaZa5RKaXR9tVZxonRteqNJpGyYe3lZprWxk3qqcJ9/eoKnlWhaMaaSqVRtcY1VfFVzgFqaoFdwmoFlrZBrjZGSi32dprtQs2p4ql10oDJ1l0OQhHx7gGSYdl2OW4GJTlSjr4BXYYKNl4uAcYWBkX6tkqZzn4tNl8Jqbbht2omvgqavnlNiW7vISKaRhHRTaplZbnxerLZ8UIBTmnlJi563dpRJilyDeWdcmaFnkLNpdqOrg6xyikmidnl9U52jfvR6fYJxhX2Rdzi6pY3bb3CTnoWOhbXAeHlrZWtynXembF6CaGuDek4zq5h+r7+PqYe4g4yPd66QjWiGg4prZaRrg3VllYaGd2l3dIZqZmGN+YVrdV6XhHCVR4JjjMhqipZ7cI+8qb6XToqXUkqoflZbZlGUpIaSbZxVXrdQcGCTflSao26inJ6Bcp2JhrOad5CHZ2tjiW1ZO6ORaGJjjopPr4+Xj4eooUCRbIRsHXVwfXKtqUpOjWNcYKKngWatc4WrU2pkhG+RoZKjha1tZqGRX4psgGWyenaqY1GNa6FgdnxrZ2qWepuFc2VuaHeAijCQaJKhXJBrPJKXkXQ9foCverV2XIaXcGeiamhuh4NjhW9diXisRH//mV57ZGNTkcQ+sl+N25iHh5qNoF5jimVzdYmFg8CVnHpiiXNfr2RpqJ+gfDiHjI16SYuWftWSiY2DfWWVmZaSeoKUbHhshHZ8enlps39qkiZ3fYDUarW5bsF+hnUZgpJ9XW93Y4hgp5V6mZWIXXmDbqF1bqCWOqmwcFh8QH/UJV2QVX+eXIanioW+mX6Vd5uSi5x3WaPHmmy5qJmze4WhP5qle2SUPYppX4mBX2lQkV+CdmE0oIWaTnpRkoulYXZ+cpWOpqqkdtx1kV5pkp91klt6XId1oo97jnxbpZB+m515WF6YeZi4nmpmf2SEXFMen6RLhlgmhI2hdm6CzJF/gpxHi2W8pp5BQoWAkWhjXHN+pIWNUWZx3JOTmz5rhmaWpYp9V2WxgViOzGChaJmbfI+JkW6Nr4ZXd52kVZJWbahllIJFo85YfLGbsqByr2yedGx6xaFodZxrj4evk4vEdIRsi3t1W3RLZ5dvloZDoXNlVlBemnyLh4dylIuthFdvgIZMkI5UVVhzhoKQVYuEPKuAcbKtP5SBoW2GhcB/VrilZZ5+ia9USoSfmYmCQ0ljP2mLnJhscpFpYntFbuF/d4CZnplFr2JdcJ9avVd2gqemdJGGecK/jKWpUqhjjXDnWXp0V3qjbrBPXZXIY2pLgWtTccWVq3+LXG2emoNokpVlZZegiw==
encoder.blocks.1.own.q.bias 40 0.0014777 v2neUpeYXu8ixmlyh1u3GjEtx6OEzD+GockUc+8/F9qTwUKZSVM7AQ==
encoder.blocks.1.own.k.weight 40x40 0.00255141 haq1ZIdnkIrKanSNS3x9lJayTJNZTppNu0KNnpCOaGaQc2ihYn1dcFRhao5KY4FxZ52vh5VwoGx0T3dztHZgm1/Db4ZSOZ9uqVNvmMR0l6xYv7I9bGyBc5isTzrbkXUbHrKqfGd7x5hztylZIhx0o19s08Eha1GALctIvn1ntEXAt1PKYl5GRsRfXmCxeVykkWasjC6Lp3Z+eIJgVYvBP49Ni6XCfpWPkCVpgYM+Tq1wVJJnj5eTcFmYdlTBr6hPs2SQcYiKj4Zvs5iwe3C8wFmrgoS+dWd5YoSKqHxdoHVwxpuDGX0rT2G/iZp+gH2MU3KrUj5TZlVRML97b4qDuUiXdXyNobinmquyUqajakuor3C3onNfUpeCiZ5iiD3LXOa4yXlTuVeCqX+cRnqAjkWhcH2MlWOpXpmgWm1bWH9fkX1tY1teTYV5a3eJlHgtvWC9RpGYv6ebLq/WWJ9eqstijG6Jma6Ar72sYUOJN6M+WWs746/Lj6OBsY48oLdGdsVrSsJfO8hKT8ucYSSQk5p3gahvdpA+wog6Z4mDVh1vVTlOiDifijyAhIOTko8/s5Nro0mhdyqLiIalfmWqsJNPt1p9Sru/v36nOpOcrkiAncimcc1HrKdkSraAibKJknaHO1NUg6KLlXnVlYirZURba5eFo1Keu8GzfZBjsoXFxYl6U5dnl6ZnpE80lG1yN2G9mXipi6dho2aykB6Pin2ErmYzY0iooollf59UVYyUnUhhY3mPaY96jJl3sDWPe5o4uYs/tmpyfaOQToeWZVtvW2m1hnGShMTApaaxmZJ+mj6FYqc6cqekqlBqWVm9oW9Zq2mQVG5vlmiXmLegrF9zZ1J5c3JzuaGTa6tAi7d+jJ+kd6BaVj9tun02m1NNYom0Vzd/YX6VVa5rXGCNV1OOb30xjqZ812FYsceUm3hQbqefhMBdhVxYfk22qoarillOYXFAUlw1L8Fgkpiv5z+Am2k/mWZ3lV/LQpaaM35SPbiDdVFrmYhCXppafm5a17O0pKejXlGlmKpIeEBFXW+crHyWWaukbHp3rLlJh57GZu9gmoxvxnN/RIPTlWO6S5lE1mBqkGHEhV+eSoFOj2apy3JnSD3DiK9iX4hpr4ewMpiqlkpGV1KajZ92enZWU1KXgaBlWrqMmTRSvoFgXdKKsDhkGUibN3yyfI+PtJFfyHn/omB4S9l2jFGss1F+dDV2dH6QUL9vq4and4aMt2pumFFNY4SOUm10yIaFm6GRepOaaYB6fJvBt0ldnXugqYs+s6mSg4islZObj0d6a7xRuS7DX3e4aklZeUBWokmMcDKJlLy6jy9wWnK3apG5ko+Xd8S4qVKIprhPcqahkVOGdJRNn1dnk2SKjJxiRqlIlDW0psd/WNBQeLRfi15zfYuBnLBOXpQ/Z2OVbrNbT1SXTltozbSY2KZ/bXZbIYxkt2otmbqatkRobJuGi4MwtYmHVKaYdZ5rXW9veJZshI5Au3efn3KAZ2KbXZh1b4tQan1zmJWdRal2jp2uhlqYblOtgZarWnxCXDObd7KJMLyDclRYMohEizZgQ31KhrqbP0ywS66Ubbi6VXFqiJ6FopdLRZpWjlCRq5t9Yo5KaM2afrfhqpnBTa2tm8qGQlGEkmKvYZ+kUGxwUnp+fIemdH1gkKdqm0+GdFSWtIo1NIq1hlF9drSxVaZd0FGXYLx8mIJ+ao2PhFBhoWi8dJpSilu4nkaHY7l8a4yjOLCwgHqRa5aRoYFral0ri3IxZKs9boeXc8F47VbTv9hVi4QzpZhNlnlJMl6QTrKngWWSmJeChL2DdndQeUk+mYpqT7eBnIqu3INkdy1rYJ8pNXqhrpVphmDArnBTs1/FkM6MPoi+uaCwY542gJhdn7xZlo5FN6yDcMGUXYFeRHV8q1hRmbVbjG1ueXNLKEZEiV7ajW9zdKeitslKZKtpbHuLs1iZnrCSUKCIX611XLCfr0emNEBLS5GDcqG7jOG0MNOvVq1JfUauQbe5hVO6P4prfYtPtINrhn2rrelOlY5Ng01H0F5KW5ZRX8CiQVe0gXBIe3KKe5qMbMlAWHLApV2hi0mq+vV9PGmjhYG9xT4Rpm2NV6TjgC2Yh6qdbrWYUaS3qw==
encoder.blocks.1.own.k.bias 40 0.00121679 xIppf4mocS+3Nz48keMo73Uo3WXpmWXTmmktuXH/6hVcT24Y+/4+bA==
encoder.blocks.1.own.v.weight 40x40 0.0021962 PZJAqo2dbrNbWq9lTLt5SSlxgmVqcbpEZFtWqJ+3aLeRkY6nY5KrWpGOP2FYeppcKMdoaVxHo2uldYlUM6hPM9KIzVuvVpNnfZPDTaN+dp+EZl9GX3NvsZCCm6ZpQIJXbXGCLi6pp46aqKhdaXFpaKuSQoSHYqZSS3SWSsS7XJa4rLNSpVeLlu+HeWaBxLk9TmZPady+g42GqlF1kL+HX5Z1yUaaxLBmmrhFZ2dIb2OTa3FrgmqDpkieP1+FoIY0m12aRk6MQ5tYaKRAoW+dhFOarMVjVGmYmlFvn2qIlHmxo5I6Z5x6mUyjX5GWbByecbtFXENYm1RaRXQ6OLlbTFu7WYtS06Ooj1Z2VbSlitlHQNSzl35ksreBRwGWmT8+4cG3gqdolKmtRKGoa5qhnFdNvGuP1MynnlykdapTeIxeNKF3n1WArmFRVqlvpbrLmJpTsI5xmHt0eKKevX5wi2qhhlhBP0bBlXo6j5A9lqhtQnpxuaOgaJFV1kGTwVCJUHmLkILHnLKrlKJxf2a5bL2EP8JjpYlVebddu1CHXpuLrrSIeGeYs6DBT74/WqSJqoG+eoFCZW5WNIWZYblaZ3iWWqWMjrFJRlZwVklbZZ2VmFNaWrSpe48yh6FKhGhvWY+Ey0NGgZO0RyxakoJ4iapybH+2RWWzmV98tKdKYkBMmKh2YHyBjsdDP6N5gpu3W8NsUoezfGOtd8iRlIq8w0tBSy+Jr6mElFxHU4q0mXZNUJFtq8ddbqmbnktrlWdVZlRuTKWChqKhmnRZiEabQotagoCRWMNPPb5or7ttQTuDo7RTRWG+V12mYkocYJB4nlmWV1N5py+Sjn1MjbafkIhbZV1qbW7HqIxklqqMkZ13wbe/cp2hjdJCdVuOm0XgTqHCZ21eVYhOX3eHPLhna6dcS3qajVrSuHtVsL6tuFgxWlihTqFTcHRJxTtpYHl4p2qLwF5cmnmHfoFtUK9rwa12TV+fY6VRPECYUouqeECyiWFJTrxfX5umMmbAe6dmrVWnp0ldjadba7aArah2in/KV116Ukw+kLClvVaenEXForObwauEkU5bbYqpxYqGkXCtcl24OcC1T3CPiGCaeEKvgX5gQD5cd1p20qNjoI1aorO0z09uxbhmiXbBuVNmvKF1cG99dHU4PHqsO5lvciufoH29kF1qpHtAfX6tPlKHkIBKemZMtVw1KqlOV5Gn2sxEM7DIjivHr6K7n4agmGh1b4KvrXBefL7LhImuUmCuzYlAqph/v1aNpnZHfL6GhUpxjLyjtnS1q6t8c0tGco6LY5TKUHa0eVORqUQ2tDWtxruaco95PkBsnZKLUJuovHKCO3SRlJaRf3xZdZo7WW5kNFJkXb9wqcE6o32+jl1yYXDBu8ZZilCAxkZKipa9n4TRqEZPPXqOWLCEtXfApCdfoW9nq7lzs7imWpFOlpOxtp6SZU9WbjxtgEy4iMNEv1qbs7g7XGp/RbdafnU4h1JuO5d7c5Sjm5jDfa1gPYN0RmlsjIpqr4dhVoWhqauokG6fn6BVVqtTWNp0qq1NvLZHg5iYRFRgn1aZXGnGQZG/V0R7zImwYjqkoJ+rkp9dZsKBh1bBh4aDr9DCS21hqJ49Q25vooq5R7e/lnzJgHuKkpC2sqeHjrV8wENspVdmn5e2XTmIp41FUpN4hFyvepBWeXBQsrdHhmkyb3Cpcl9ujUN6OzFtvFZPXzyQRpc8QUVRrsZQrUdfkHleiXuns3RCbUx3Z2FRmZpoIW6Fkot/jZdeUbC7UWJb2phPVaZwobdoSIaLU8tPVmJ4g0cWeomDMUuwiKKCSTqna1g5rXZUjFh5a2x1S15GqWKqokiZe36cs37LbKusyI+ywlrIU81SfFOjYWBiMHNWMElhzZuJj52FRU1hg3JMs7CLtTdZob6AZHZ3VV12loqzW4euh0R4sE+ilE6KQbg+UZaPc4JSsL9TgT7DWFBIhrJGbLWIQXOijcSqNlLLdapVy3w+T1W/lKBSRqpQo4e3qYfQzGqyXzfOe4hTXHKJU4uMbU06a63Nj2ZvjEGbqo7La3WSYn21Ln6Vm22ivkNJgpaMgXOch11OPZubep6bmmiNiom7vX9NtUG5W42Ei1/DlqZRlA==
encoder.blocks.1.own.v.bias 40 0.0013942 OjxSheN+5TeQpEGzjXZPrSHI2la3WBi0T9K1gFFedYREaK91/1ShRA==
encoder.blocks.1.own.o.weight 40x40 0.0025087 ZExqk5mDn5qDhVx0cpKKT5GwvJiRPKVFR1yUhJGUh05ft15qXE5HpE6mTUuSkHxqW3d2ord2tYB7UYKCX4t0V3qBTmFgW9uXT0Bk2jXsQXqOb1ZAbK6Mcrhxh4GBf2KBk3OOuU5vV4WEh1p5YYiGYaibsFGAima5qVN7f67Ajah/qmh6loxbfp+UU2xJSXMsjbNweZlvgZq1n3ubrKl7iIBubZqjWLlLUbV9nnpQcGKDZq1LmVh2RHhxl3uNqpeHeFamZFqyV7x7oF06WHVgcXCFmGqZg0JhamtVfFBanXm4yjdbrVh0Gb6xjG1XqYKSXGpptkyyjq5LZmSQToaBrm+0fX9XuHu3YGmdu3+4QmWXjI9ew5mGRXSDXKCrlm65TK10WIRauLw3lo1bfmyPc1ymv0q4T56oM5pgt0aaLKqmmFqbeFeEjbWZRW9gklhJaqxgorqNVlaLR7Nzfm5wVZ+AoGZctG92qTlKcDZ2m1+jbYabaGaXgn/El12GfZJnnndnbX9/fU+cUWS5jt2reUCIeJOjSGZgh6CwWHZbubFXwbGWTnb/htvjtCBx5F1+t5Ndc2etX3OqXLyKem5oo2xNTpa4VqKqWoiCXFZ8pYbAXDV1UKNDeLB2kaRYQXmam46fw5ldlZtofrSvjoSkzqOLp5WTgmRunbp1m3V6yctBoapwrqZ0ipuQq+HXe15/YKeDTluEqHxBqY5jaaeiYFeGwXuadIV4jpuLPkdai4eRc6OdjYtipXJyfl2AZ5+NV4ywfIZ9YYB8sb97m6hTSZperbSmvp6yfmCImZE9XYymXGaCsmxvSZdmdLSnbaGHmnaMnE9PTGVqhJeyg7amVpqlgzddiauJSEzRnUY1rZChjYxgpjBem3mfXXy6i3amcslbvX5de7Oxo2mUmbmYfJijZWtpsbrCbkWOhLWjSXCLVrC0Va3BWoxmVYSYUJ13oGtMZIKwSraCRWehokRagJ6KWmhybXNlP3mpb7mUvp9pcHlljql3W2prhmenjJSfkqpDna98opdHjsyHaJugQm/RzHKGv0evUGSRm25whW6iy3NSlXeQ082LbHZypYikc4dqWZmBmMJqR42jbnaOrHeinJ+/jmyXb1GsqX2UUJ1yTJ5tnmJ+m6GEon57pZ+kUpZ8Znh8fD6ZeYePLJ5oZ2tVspDSpEKYkk5ZlGxwpZA7gH3Binplf3tuUot9tp66hlp/n56qoV+zioygf4GNX3SkWHuIWGNZzWGSZGpuTpdpaId4tGJJhHuWr2ZrcWSsTVd5hr5UcIeyoY2cN6BOSpN6h6V7e4xak6qekXRqcEGYX5Ges1VzdYqgTWtRUniXn4NJXqeCeZGXXI5XuGCfVbpbq3NzhndrrNafmpd8RFZuUHTZollVgEGOqVqSiotcQmeTXoBmuHugh0NQcMhjsl+sY590XHpjbp1poEx6gIhse36XV2mBkYKXhzyNtRunTTCifG+Cs4GBe0m4fWVfjpyPu0u3w1hVj4aJj42pVsNydH5fplmOioddcW1zb6BgZjeooIRuY7OnqGaSmJJiYV5DtH6cp7pvkpGShUWqnqegvGxWtK9dQWSsm6Zjemt6eJF8Vz1jUny3j6NJeb6El3uwiWlVujhtQnlwi5SVrExoOHCnoJWLsVJzp4CRU0xshqucYZiia5ClWXxxp6kulIaQXo1yZIR7fkuVjZSWgXl8k0yVsXBdn76rmmubp5iBja1rXJ2fH45onH5rokFsSqGesJCFbo9SULF9eKU/oYBHj11olI5VX8KsRVxck3OmX0Kx011OZmt8ZXbDiXR8eI5iV6ZWV1yhk19RjVOcSV2LalZGiqA/m0Blo5awqaWerVeojmhphHNgb4Owe6ZNZ7+TiXlZtU6sxYeJXmpNWX1aYoJfk5hpg5V2nH1xO3eysJljmEiixpqqi6eqimB+NY2Wjz2KX0C6dUl1RVRIeneGo2pQuGGGTFV9sT46eoqkmHVmjV6BmmI7h3F8iUeImJpdnKGtcm9dmLVim69qmnBgTMJ6tnh3XkkyiW+poFpLWXdCUqGASHimgHnTc1ibpVajieI4RVmfiKBQaKJ/UUm0eZ9hdZNikkM3f62GdKO1e5FrU45ftH5UP222lXtmZQ==
encoder.blocks.1.own.o.bias 40 0.00127887 fFyfjbPCGJJlgoXfYgWaUoQwPZP+B8WyNexHXqnEa/9cIjSJLdonjw==
encoder.blocks.1.n3.weight 40 0.00869491 9fX17PPv/e/08O7/9vLv9+/x8uPu8PHx7e3v6PPx5ev17vLr9+vs8A==
encoder.blocks.1.n3.bias 40 0.000812041 bYOema28gEmbpo6YbZZrn5ZWayx7rWhrUqqOmohhojtkrl6fQLr/Sg==
encoder.blocks.1.think.0.weight 80x40 0.00308971 msO3i4l0Yp9n2DN8eZl2c6VcYpx4pGWVn294oFqhmmHJS6RlmJtQWJSjgHpdiEWgd6tqNniwo3poda+Anad6XKqXaVeVdF6mh1pYsLefunNHmleAlXZobKe/gFpXaH9OwlZjRmiiZ3NzvJqzkVqCi4aRonWjpHOhroJdZqFVml52mrWsTKGbd7FevqFrmV1Vi2NJjHSWY22vu0V/lGtnmriGvVVjnil+akaFKrt3VXtrqbmZhXRykZyJnbRmdmJyfKiwaEyMob1ap1KBUWJTZFHIcYFYoJaGnm+Uh7WFlWqAi5uGr2mEdoGJaJF1mZ97zoSkeXuAq2VuWqe0gJR+WVp7nXChZWude3VitMV7nJ9oOHeRZ1Viq5Cxf6RZooh0Y25anom0aER9qGquo6C/SKtaWIuUWZ+TXY+ZTWNVuYV2iGJ3qY6Hg6+InJxblmREhUiLl52epIx/r3VphpenmUtjqmuNo7Vtl5VtaGCNU1qPkj1xR15elItke2jDeV98f16miF9jlWR8maSrlmSKZserVkaXWRjHim17jVBueZSYn4ataY1yYFuloWFOZ4Ood1LQjzaLkHF1nYB7gIJxt2qTtJx5bmiFeaShXYiTaHKnoWWDYIN4lq2ntKdamVS8YKGAvKeFjV+cvHizVIpJeHGglk+DZXByWleLXoyluz13oXqvgm2HnLJYX5eNmlBrS1WhmH1Dc6FMbo9tnbOKW4aSXoiqoYJ9bWytoa2knU2bdpKRWXVtpm1vrUh1j3uaUmFolVyWhE1cpEOIsFuGo3RJn6lRa513uo1vqH+tdmKJX6s6hVpGg6qJYDdonaqeZ2l1dmp7X0lzenRCfq6lWJSTe1ZyY1eLspF6eXSUe5OmmalccYueYkVelrV9YZJZjVVLY5Ojo2/LlJu1rra8a2RTP2+Ld5uFnoV1WIBbjEK6gsVVT2Vwc26kjJ9iV105ZFxtvo2ROn51k4FdZJCETpV5mmh8Wl5YM15te1tukFFzmXJgZ1Z+kcCdaKmtdpahfXCJd3h8dVadPGWlebNSX52glHVOiFVHgWdZlHh7aFCaiXBipWhDrKqVmF+FVW1XZo52i17EqXmAq4J2h5WMhJiYdntSV2i0WLV/p6NkdUSceZmskmNvVKdXml1+sWV/fm+AlIdhlkhqt4qebIqXhqpgT8Rwx65tgoKLYWCQVW5yYXWHfns/rWpSc4dtk42LdoCtZ3e/mll4aaN7q5KnSoyUXWBniUSMiJt5PaRpXoQygJxueZqlUbWxZH5YooN50Wt3mH7AYpRqhV52pYKRtK6CemppUHNiOWR5YMXHm1aUkmVJiJuQjadQtFRYT46Uq5tMQrtmaVCJbF2MSqZitnZzeYOOiVtxu156kYCYYH5qUWFoU6Q7Vb1vnHKuVoNNjXJOsGFodp9tsXqYllVpfnCLk3ihemCyY4e0WZSWToSddn5XxVJvr1Wkq5xeqLyjXUJ2cqdVm1c1kLKbXaySb4RufG6cqW9ueWGhnV+Tq6VdY5mjfmdIX1iOi4WHipuRzoZabpZcZGB2x4trrn5dXoOlZbFxkIdXiCRonVeYip9btspudlmIlkqQ7219cHVqj3Wtb3FSVrSniYZZrqdSp2Zgf3qab3RNpVxcZnGhp3OZhV1nYZF9dbWSgkmOpYWBXapofE6jpsmOimKHdL46pWZLSkx4t5eBgoRvfXNyd29XQFVtpmeSsqBdSYVRhoptbp+sa5peb6N2m1F5cKdxgKJ4iqC6VW+isMGFead2i2xZrZK1fVy1aaKcdaOxtWaInWRjiXCPgGFdS2+QeHmCjKpocaWBZlt9raKOpqxmm1xvY7BnYZOVXVqjgmV/UV6bqWN9rLJQoJ6EuFJ/b2lZhmhabbyghEOkkk5Xc6dcW6RpcY+gkWplgIZqfaJpjGBvWJCUo3OCW7KzZnKUm2pzL693VLa9pK6FZ6RXlGuecHaZhG6eaphsZYJvRGaPnpxPd49UkVlhdniPdYJvVIWJi2eVa1SEnYaOP41jdoJ+SVqJX3msu1pvZZCGisehsVharUaQY3aZrYmpiWLAdIpslnKcoLZPebJsnWhtjq9aYUx0g2lteLOfYaeUZ52UV6V8TaB+eHZxnlxWh4uSUIRhgp2MpppUoVh+v22eibuXuW+bl6SRlnKMfHnFVmyQX31mbpFjsIllVKRxi4lli117iXp4gbBXTDGtd1V9fZNuV7tFpYeajGV6po2NX4N3qIqLmJ5tkLBxm2lshZNjbJJZg7CrRU+laVmguGezrYpqhDFRYoenaKmJgl9JeX+klLWHe1lrWJ92RGFXtHyMhZWhxaZDcpNqv4hVsmicj5tVjpudYXpbpop1T6GVZKp/X6t+XZhmfJtXpIlaTladnIGfdYORWaJfommSo56HY7ldnox4fUifWl6QSGCltJNpcJC5W5RPXpxfja3TrIBefXlYcGtxoH5caIGYVVmaWFpfZZ1Vo3h9mY2+iH+bZHuPfnyIoYhWY4dyUYZ+fWiqemuLrZtvYW2XkD15d3WRon2DYEdSea9lmIF0e55rmHFym5OWYYexbYmNnbGLnDeewbKVclqyY3rLb5gmhWp/qbIBRV49g4mJgnOySqBSpV+qT0a4dVV8jm9LZ6d0jmJjmXy4ZFZcUY1sr4KQeFe1b4BZhHNpc2qSTZMxQpfDaHp5pltrV1NJbHeFkGlXdk47gG12cF6znIhwqF6Ii4VqX7JWe6NBh6R3aHOmsHxiqmVnroCaY16lrmWKcGxmh7aWlaWuhXNEnmFhoXp6kqWZjJlia7R7c4Gmf4FhgqZ2bZaRgGhlrZ6ao5SrqreUrbh9gbmMim1mRaKPiX2es2mIk4J6mldyh5CarnFmT5iebVM7V3FdU7lDrNCPjDers26Cq5N9wqiShI6ecYSGTHu6mmKQkjxZwXGndJq0lXx7d0RDcXqtsnOjR6yNbWaweYx4rjuee3aiiJx2hXizUGJpoWZ7hrZBmG9cbmmDTLVOc49DnqVcrlN6S45pmo1mZ3eHSZarmmWnaYehqoS4taaqYJKNZspba06yfWJhl5hjYV5VanSCfIGsf12mTqF2hINggrtysmzXuF6Xxppu14Z6uEqcaKJkZi1Jb7WlimZWgaKGWuWNgGNWW0x3hpmel61xnWujfbd8iHZgcG1otEZaZ292eEVNkYyKeYJejGpfdaJVUpePWJ5xU3hYe2mxWa0ypJJ6nIiIomdhY16Gd05tcKN5aJVHmHKOoZFaqLGWp4uKuFeKdrNlUI1ZY4CDiXY6xpStTnqVnZ2yplxkXn22P1yilzxWT2hoZUZLk3tZtm2HepDBoairm6qDgHy7WFVicnaBg4rCaqO9a2ZujmF0ommng2tOkW53Yqefg69NYXCtSGhXRZymp11jTI2rh7O4Z2akk1FzrlFepZlodmiVUpJMeohfoUxbpoC5a6qBmW+lq5OIUpxHkWyXXnyxk4KeZ4d6YaalcqRpdpdPo26ZbKRPT1pPcoV5q3Z/orOVfaFhUG2JvqCMnItQel6pmWZ8jnJxhZynTaZqbX94eHR8WMCRZ6thrXqVbXxYpGGdaWF4fl+yq1hlU6+Un0uWVqi/YVp4sHlgiYpPqH1unlirfshaVrStca5egKOwm3VxcmOWppiKiVhenoJaa0pyVqNQvG9cmo9MczKal42InY9tqEdacGasOWM8o19rg3Flb145jV5uZ4Bnb56bfmp4pW6Edq+knK+UdcpmqmZ0W3BXVWU/Qm6hjpN3RExoSGc+b3N5rbSMfWCEVGmaZ6CcvmmltK11tFtfi4pAZbcxpai1gHWLkJd9naurPGN1hIllnXxvnXSDfUY4W5Zrdp59iH+xuLege0JoinuISlFQV5hoSWdmcI/BbpiBZ51Du4d1kk6nYodank2Dj1GYmaF/XaFifG6dinCHsVxei3ZXorVksT+JeW6XT4eFWJJAlpaUT0GiTXRzUalJk4CsZFtnbWe5qJWMf3hWs5ypjaSdhUlTanawm2dxg5qGQkaIZFNOpGV9VqNiiHCJVLDHf7iGeH2JsmaTpZGEtE5/XXhSXHyKlYR8eapiRrKMgmqNVpqQmpV4pnhWqomRul5YbpqHllRTaFQ9lnpxT6BiPYVmuVyil1Rqa2dtwKeWQ2hjaaqYvZhGj6lolpGkfIqKn8HQVkt9O5iTi6WWU6mFXI6rYJpzaJmeo3elfoKch6Vgcq1VTGanpq+cWZ5ep5SpjKeiWmqfqny3ipRnxnhvWXynal6xp1mRW28=
encoder.blocks.1.think.0.bias 80 0.00157285 2IqawoefmRiFtI2dRrJCJIG2cgEPqZt/FoWyxXoWu9NThia+oDFgtJClm50zbClURUXNj8+ruNpdIm4Ym3VnhLhSs16syxMeNJPNcxvQN3g=
encoder.blocks.1.think.2.weight 40x80 0.00249534 n41+QY0+iZZogXONiJ5snHBom3FsZYZbcop2tWestLOqb4JvhHNseXV7fHZhk4h+V8p/jWqQW5A2yX6cbV6VgLOKo4GCmq1ZeG2faXhycYSKVoBkf0x4ZYB3q2iXkX6xaIFaeqBfmG+KfHiKm8STTLB/ZY1sXFWFYWJvmliSrVeWdm+knoiSf5yKj6Nnzpt9g4KTiH2UqXige2e6cl+Sp5F3jlpRZ6F8lYdxcXNwXIVckoOKXHCcpFFhglh+bV9leJapZFSoZ2iOa62HooNScKVEaF+VX6VVaW1wkH+YWI1ajFaCiEVdmLxQW6JXbY2ZXKCDUZ5gk4mnZ5CLaIqXl36aYDVlmneehX2PeGCYq41uXJJsoHmQapm5bo9bjJ+ifmmNsKxSgJlulkCZqW6gS09ojFSsjaNasm5thIB6SZqAlF98sZZWTqB1inZ7d2ucbIyAY6SipquYqIR7YGqgOlhuhoSUgl5gnn15faFud404i3GaeFW8rUSzPpuDaZVzXlGVmmqDarZ7hW+SiLFwSZ18lmqRe4h4mJdNcXaMZ5axYKJ1o5eDvHmNoH2SmIJ+SXN3cWqVbn1pcX9kaINYkb6kjG2QTcRpZWuGuniJcJGhgImEa4SJa1p/fIBgS01Tn4OTba9pi4Vll3lonottoJtreot/lJeErIKqt6WhqYp/WJyek6Bzl6B6mpKWkGKYjJN6aahy2GiChLKUpKtou4iQf619fo9ucXSypVOVfnOrlI5roVyLnmqQy45oQFNPUoeWta9cUFdNkIWVeoyrZYdjaY9ziIWNiU6fl2SfgWKwbWOrkG1fhGyFU5+Rq1aMsI2anKRzk7h9gJBpZKOzsY5YsY9NmWWAfINcX63CccRopF6zYnC5lr9USoaEfYinYmx8nIKgdFhhnI2Ea49ziYFocKaTZ55XaFyJbIuMUIaWcG8+ZYGkfVy2f5pkg0SbX62Mk4l7q2Z8jJqRgnC/lZGanF10a1iZfjB8XoiTmJlReXyQm19/rM2shkdjimurVYCaYXF4ll18lNaEcmxiR46Gg2SSnFqXfoZpYZ6ffLlhnJW1U6R5So5cb42GlmJSjYhzc39fcFauUolpqHBuv7Wwq2dEmYtsnptJemHEWodwWaiWh5hXf5GSfah7SYlqaHddfJ2CmbeGjFKpc7SAXLeWqkSAlYmqkoSkfZqCkaBfjGdwV3SZpzmrmbdIgY2Rd1ple4GSZpGonnh5iGeFXKpceGKkW6u1YYBtl4edZo2AhoJ5eWhZcGxhq1WKYHyAgWVRYZlkcamEp31mimyOlWp9kH5TbFVHql1ybmaXo5JRY5aAc3pkZVtYcXKMbouhgqCllnFYO2iMyVakflVvlYuclXhvbZuymntshGmChYNJcl5og6KjdFWLqEpNTJFHOX9acIJeZG9LcIWNgG+NcXdtXYuZgVt2XpGTW1KEoYeLXaFbXppGnU+TuY6CXodlfo56b650e3t6h4Z+prKgnk1/a36QtHlja6o5XViNh16MrqCLjW+WbWY4RoGcT29xhoG9RjpuVFqTWIJzY4SIf91aeLKHoluSqWmihIaYhZ22mY5Npn+cv26Yk62lh2CAh21QikR8iYmkjWJpc2NuSoeGonJsZ4lfq2OLhXmZeKWSlGt1rIdqYaNJZX+lnIZ8VZewXnWAbIynh4R7bWdVbYeji2Vyt2SdcIl6rX2eglCSfll0g3OpZKFkMICAiYB8oUCGeFxlbnm1hp2EeIdtq4dnh2ipn56Zd12Bi32okqMsopZocmt8jWOZM4eOWmqohH21YoKeuU1+gq6pZTVmcJySfIRhorWOfVmFdJZqtV1UumuQcVN5mVyGinOmgYWTb3inbUuYsm5gbnWxY2ePe5a3lKKCn0SP156JlKuph5Gwh3uJeoyMWWOtia6MN5aFVHxlpl+eVDalY5yknJBxfotijFuJnp59vFFxcIMpYKxzsGpLmZxqbpFtekV4WmGBAY+knKJTrlVflpqiflZbQXOMhm6YoLR5s1ZxfJ6XUo9ndH14v0drfHmV2KxYg6aIfWRfnqVjYn1/XppkYqGopa2uWbDQU292gLRdhpaMv5GTjWyPiq9Ut75+amCV4YKHuIqtiGJVTnWtZpmluGd0i4lzvKiQaWGmf56Zi2mwkb+8Sl9hbICTm4BzfaV8sXZwrnhcinGkVa6SjopmoaSBdrp1o46UnZ2CdDsvl56sraSlV2qLoGmoPqqZppN1WZCVkZKEfqmQk6GBl7N5qV2PiW28gIuJbGd7pE9zS3djkJp2nXqir3BZh36MqD+eT2u3eXOItGWHaImFlvmeRJFLgEKtb1pzb46yfWGRhWvAVafZl51rqGZXq1ueZnRSfY50mIWfZ1dae1itjHRtlI5ts6BvWpi7V1uypYyWnFqShm+ol36ceomHdE2ebHdQqW9doUtyUXyOmoFtmIJXZNVnW6aemnyGb2lQdFtOdGu5ZYpfV16Mg5SBeIzEp4ugbl2bu2+kdp6KqnyMfmhqna+FUn6kaVGZgaKkmFRhf66foIqMenyuUHunaLlMZoFzg5RjioiQl5xjaauhl0KfUrhfp4S3SmadSmZ3UaJyeWpkYV6ShXRRbop8Vpp0gpmYl7NpvYRDW3ehZnCOV0BmdMiwoptpcb6dZ1hQgbZtiqQunnZ5Z2mQfpyMoH90d4xdaJ9MXpinnH6GoYBcqpJ/m3Kef6VShXVxgZyAeaDEoaxZhI2ec6ZUj65djKNJj3WPdpiMf6WIcqQ5foqqhld+gnuna7OkcZaPUmZ8V5JtimN1gZqgiU+Fg2iJkEt5VmybdpxZm7OBk5t1epVxcFWCco6Bnm+jXqCOZE2Rb7dvXV6KnD2RR4KTW39dY4hcelyLf35go1t9oHSCi5S0i4B7lZ5Uok9VcppvnXZZd36BjYGEo3iLoXZle5yRbZBXeGxflFWId5I3moaAd22AkI6Cep6Do4xtjXewf3+hSGhhfY9qhWJfiF2hRqKjxFl6ml5Qb6JMbmajg2dmUGGDjlOMYliFoWe2Yr+ebquCo7FmkKBemoith5R0XWp0krNwZ4RfnnykXb2qTYN7lGBbeo6zRnxajYptZHdTLo9UnYY/hF9tg5SYO6I8plJmY3W7vJJ2t2ZmoGOHhVqTkaB7kUazhZuwdhBiYZ+MWU1Zj4xIi6NCpVupW5x+bYWZimJZlbRrK2d/g3KFY1OYkZJudGNrhq5fh5qFcXFCo7J1gG+LqJvGa56gU32ikaaZgJWphJuPV6aAu5R4YnyAi5CTa7V3g2tfjpaYiYtreYJEiZKGhWSCcXKYjbfYhZmXbmZqfpuogpRyc52aSGiboKp6i36MtYORoHtP0J1bVJiEqnqZnGWck5mJrKaUpIh6noBHUY+TUL51gOu3xHqak3LrsmNnyYJ/hjZefmyPZqGLvnqSh4NtapOAmYuQbHKDiYt2eadnW0hmoGWhYZ2UpKSmcVSefGKVdnSlmpJ4b3+9k3Nja6l8k4uTqHiBR7eLh3N5ZY9WYkabX1RsgEl6aGOpf0qcq6BgdbJymo2aZp2g0meZbpt6c7hVSGSETpeVkFOcTH6ZkGqiRVeebFlucFCrmHB1j1dZnVqhgqRnt8t/UIdWn2x9r4lVjW+Eo3Gcg2Cewk15ca1hmritqaFYZmKPf4tabnKDjHF4wXhsUYyUsWOUSl5XbqSAWXaQe1t2lE6ulFmScZhaf4GofMidsHOGiFNlhIKlc2pZjmilX0mQjLapvWJIT3tMf65uqnGclF9BqXlNYaJtbVaGoJ2cQHR+t6FnpX1Xlkx1smqxnnusmaFXQlaidkJ6aYJtSRVCuX6EY0N5xb+6cbKgrW+YeHx/amumYJCVmnajXq1jW2hubVmCo3R6nlqgbG2DTFyMlYyWebSaqYGKc310WW6ZomNpd4qTW3Fsq2l0dmxsbG+AnYWnkYJTf4aggbFppWlkhp6SmHiosnybtWSTiIawn69Bmp99mZh3OqBTSbC5koNvgMbFcGVWZWJ0k4Rwj2eYnaCMbr5qvZ57gE1aiWhjaGW3jJeon1OBhn+ummpA4FWWmp9Od5t2WWCYbpJ9lmZ3i1lOknphW3M4po+rcbFyg4NfiWilfGWRYXd1pnWYhIWEgz46Zl1Tpm5Lh1FfSU9jVmpnW1RoUIhlfJF+qI2ZkoVRWZRrVkeQRYZeXWJ8R1ZJnXODWYOQj6Jaf1Vjo5Ghj6dSQFlarpSKUYS0Zm6RY4x+d4eYqmOtclpphFWmUZusoFpqi3+PrXs=
encoder.blocks.1.think.2.bias 40 0.000863597 hRWCijw+fc4B7NFMKTjCxlFhDTyaafH0Mk4/A5tF3z8nSWLAhCd5nw==
encoder.blocks.2.n1.weight 40 0.00835178 5/Xg5+z15vPt9O7g7O/u0+vx6fLp8e7v8+rp5erz7fX/7+/s9fLz8w==
encoder.blocks.2.n1.bias 40 0.000524956 v3iMgolUeb6UlT5h16adP41GiIuvyq4Bfaejc6xuiIdaZMGnGmlv3g==
encoder.blocks.2.own.q.weight 40x40 0.00363085 fHmxmFd9R4KecIeKYJueR4WWdbOeW4OCWmV2c4aak2iNkqJ8cG5/aY54ZXl2XjNkvHVNhHl+njenjJGuk45fnm6gcpt/bIRmkqaJl5R0e4eVpXNZgZTIlVaQnaiEaWCPgYNyV6eCim5/lGaImKBsnnKahGV/jIRTwIVElYKiyHpabLG7jYaS0G2cmpt1an5+jpKAbXtrdKSQj36SoUu2az9XgHWLcVp+qJ5oda2Ua0WQkKBmbng+kKGAcW2Cj3OdqZ+1WH+vhm1vaJ+Gkn3QpimieZVNaKHceWuAmpqCrV6SWm58bZBkglKpiHZ9nWJ/l3+mZpNbyXM0iKSLTJd522KQcpidVoKbW2OIf5ZbmZx5k5GiW5h7lWB9mWNoa6WIaHGoa4CZXWOHdntcgZhvYp2OkX56oYVsiHaAfm6XcIiSbYmPbYpZdK+Fl5Sfm55Vho9ohmRvYZSIdGSsfGmxXWWgqaGVc21kXWRfmmOTPoitfYZyiY58FH1TU357nm9RgoeAcGWNj3OHXW2Cn4N4gGZqdZeZl6d/iY5WiHl2gz+NimWTiottbmx+uJd8YJ+ilW2PbaaEoZaJjJqRpG9leY5kh55JcmCXjGSBcICYh5eXWIKRgGF8pI6Ij4Gzd2yZaI2lilOLRH6reZdNjWixcpSDV5N9lo+Zg3BikHBZnYWIbnaulY2mVZJh1WZcZUCHl1VeRF+PqYeLiZiLg5eVVlijjop+npFbcrN/jlOQjoRxceNznnY1maSbf0Obgm2Iel5Qilhco2V8lJlpXoR3ZpeLamhtj1yAaHXqfFpaIoOQgo2BhWx0nsZrWFt1kWmCamxqZ12capV9cYJ9n2eAhatza5OvbraGhYyUmGGYg2d0tZxlhWjbapVoqX58maq9j51vfqCQi2mNkmOUYXzXcFt6mH+ec3FseoefdnejS211kGpzYodXY11jVHw/gYRyoGQnaI+Yp6plbbXFgG+Bj3Rrg2p8ild6W3eZl45lmp6IZlmCcV1wenRpzWVloUyPmmhQPm1BaZl/W3OCeYhkkXCgbbZscIqJjHt+V2tzg5N5e5+LbqFnVGKUmIFSlnGPkp5hhI2RiJRpe31lTYVqdpGHi6SPloGFf2xUaFGoeIOLcHZufalBM22af3ONmnp0l35afnBme5m0hop5e3OHbqhfpVl+f6uFTXGNpmJieNaSaWl0g5F7qHmdt2aWV4CneoedeaRnlVmTgISReleRjcBtgIKdtnUBbJF2gYyRnHRajFKCTnRyeHqbkGp+cmFrjViLga6KWWhYhI6qZJdw/V6AhH1lebGNamx9f5SYcJCBaIu1cYCJdZVuo6hsaG16aZdwkn2db+h+X2WNo3NoiKp0p4VtVVdheVKUcId7gnxWXr2ce5mLd36tpn1pjHXSd2dUg4+YkpiOlHZpYHCiXJltq2VurZd2f6tYkThhX460pIlqoZaKMWannmuZf1iIhoF8V0d0q4OJcFU6ZJOdY2VnfGxsYYayiVhrkZ14gxGKbGh2YYh8gIR+jmdSkX2Th7FUXIJvbnlTc1SdSIFfc4J5T1R7hXEImXJ6b2SVcHF5lXF0WYODiaaeiWV3goqoga52Xq52OYyhh2eqSZuermqSpnw7a6iam52czXyZcneBtXhMaKSJh7eAUpezXHNilXqfe6OPma9iiXGjYklsepduUbyBrGSAaY+JR1+RpWFWe52AfItMgH1iW1+woF17X6WQdnieZ6d7gXtgf4Chm5uKmI6TVpSZU4CViEubr5JolIxfjptagqV8lWu/j5mtdEaiMoaRdoFdaqmHkWtbd8SZaH/GeGiNa5tpn0SgX654pmebYVpkZG3DXYxCX057hKl5eWrAh3GunJmgcF15g12dY6pffIqofZOUZnOTlFJloIKWT2V1h5ZrcHGafZazhX6DnZ91g15/klpwaIyJmqWKkqh4kDp1olw9n4umhnCTjElrj3FqlH6Lsal1fpdguHSZQ4RwenmncXCbipx0daNGl0ybUm6VeIlxln1cYmSYl7plfnGNhKpzkV2Pg1+WYoVRgI3Ak4KTitSNXpKhg5yJnFiAdoCmppVGYLGKal9QgWOUoJSauqOkdV96jn1re6stpk2hV5iohVdNW42gTw==
encoder.blocks.2.own.q.bias 40 0.00140618 U6n5bZpmTXZmxzVIpHRyw1MukSxJSzbTiLMeo2JlP1Bn/6VfVFR1MA==
encoder.blocks.2.own.k.weight 40x40 0.00337446 UHFek4mJdYVsu3eRhmlHXIuIeoywY3JpinJfjYGPfFmorpdbj4adh3CPoYOrg7WImJtzY1GFdGmqgXc2lWphiXWTk35GgLKCo5eDbZe3xVadYW6UlFNpWIp0i2x6rpKtiK2oh3CjX2Jhgp5yYYZ2mmGXgV9tmWeji2uYcI5bZn9Spb9nim9ntZdzlnZnY2+VfIiJYJR/Z5RVe66LPk93uF1jlJN/mpqKapd7jVpcVz6+go+MsYdraI+HmnyAvpFUr42ZTo50vpC3hj9fjVNSukaemFSZl7+GUXuOnXWmukiOgn9Us3RciUxckaVFS1ObipVLb0Fpa3CCiHFfeYxwmpWfd6B+qsVOdbCJl1yHV75hc6yWTlaLj32WYFqldpuLgWCVelp3YY+QenVrjYKoprJpr4KZmoygj5eYpKVqaXGgdWNma12lkqCJhIiAd4p0klJiZ6eVZqJwiVqygGtjc4yEc3xfrKVcZrl0srCeqIZ7fq19VVdfY4pSiVCJfT6QhqpecVOfm4F9f4Neu7WRbF9enLKYU6F+oW6heYVjX3mYpXaxhpWUgJd4nlqoh3ljUn+YW3WJU394cK6CX3iEdptYgoJVbHKRa5SQmY1XjZ5ycVaHZ7Foj3WOfYylkIiTf63JepmtlJWLgJWBbURudm1cXFVuT6e2f3CCrmJ6jkaPdo6GiX6uiVGygbd6o8NQv2loczBzaFyCUXhBxYRSlFdyYZZbrIZPraB2QLSOpnVqvZmZg3+wP6x8Zpl+iJl3sEZ/gZtIlaNjhp1bbJqsRbK9PleliItyaa2ffNXZvk7WjJnNXTM/i9g2th64YGTZbxVA1zfS13PwwlI8spjBIJl9tFKJk2KulgGciIdin79fnh+hcV24rad7iXF6q55wa5KTSsNljFmBSaDBfHVniGenqn9+r6ZrjzuUYYDZREZQrZmEY1Noj1SJcq5paINgq4lESopZdI9jqJBtub3Jh4pzi51rfZeDa6eGbYh0KWl1bbGQYGpTfGF1uIC4vIlNrqF8aHZtQlauXZZPf3FurJJqbYB7ia16q5pDYn2rsUB4fJ6JmaSMcJJxi3hYgIx1rXywpXqScpOmnYRGaptkrJCLiXtekE5eWmGtk3lZp5KWW2eEqW6KiGOPY6iZu1+BXrSFeIxAcbKNlruhS3KEYkO2d5ectKlpn5ppqlFxd1ZwYoSHeqhgbot+qbeLTW12opVov3xzhIp+Pq5bN2JutXpMeGnBt4RrQ65lt1WVejrDu5OdbT9Ju4NcqExkPn2GnXOMooadg0GMU2zCdIA9h6JLsz62GmqWVFhciIq5o26KtICTyK65YXh4hpd9inNsk5RlgZWEYGCiVHVlslJ4W2OHkHB2cJ5ZZl5tfYBngalqZnODe6yfWW3Ap4+KYYeYj1K5dl20sGRTo2SDg49XpJ1blbyVbpqvaXxXXjlDOKqZf392p8GUiYm1i4N0z3xOs7d+cKyOlmZjW2OfUEBbrFSUiYJwVFJhsYNZsnWajIRflE6ZyHxbbqx/oYBAeJSVU42BWldbqW2KU1tqiz5amUzFo46fr6twZWSOrnCxbjGIq3ldlVB4rWyTo7GCgXCIfJ+EbLCPd5t6wyyQXYuQeEJimpVj46mEfYHjhkk/hZtYZZm3G5SVoYl0bp92YGuWZ6Nmi4CgnHRgno9zf52VYKKHQJqzeYiiYZ53UmxZjYyFmI+mmVtnZoqOckRQVm6lUpylgKKdho2JbU13SGp/d56ig2ZrW3KMlIeIolGOgm+aP5N8WVZgiricd2ZaInJ9kmMzgJ/JZoC7f3SA0aSHqoKjhh1aPjeia6RGcXjMhoxUbZ2Sj8GgiHrTp7MtZXpstF5vsEWTho2Nal1cp5qZbkS1d7SucbLFbHl9b5SPhnWnp1ejTpFOkZqTe6J2nWZmc3uIfW+Wn6NvdmgrjXahYFVlmZybk4COc1RqTLmphXKGdWFefmNfgo9Oj6WSlYZlsEWVSIBWcV6md3puYkSErHA8hamCfF+RaHqjen1bsXWLfqN9mYBedHmze19sqY6gT498aJiDnXGCa3W8bVhQXmu4Ycx5oLhc0ZRDSkk4V455eVxolZ+2fTijlbVUouFHwsmonG9bRH5yeKmnWHphow==
encoder.blocks.2.own.k.bias 40 0.00121524 Zxkl2GePHHdwLsnjKbDac0Nff//vS5meudJojDD45qnxP0xJdMmbYQ==
encoder.blocks.2.own.v.weight 40x40 0.00202135 TZvRfnHdqYp61kKbQTdEy81DVjZisUzDQLBcX4ujq2rIqV+JVn+Mp4qWl49zRI88zpvVZFhdhaqOU0vIfKw3d464c3KpZot4d3NKfUJqP3CRv2x/YaRSndiDrqxXY7sokkNLNsN1Y1FAal5GR4i1u7Hcj2tyq4o7P2R3x7Fwn0/MiUWtolejUa1lfXG7bap9P0pWlGRTUlCGtZwzeLCCPpJiKKglVI+lQLiElNWxhmN3mlF4ccNZUJTJz2xiYUqLUh15UGaKP9BqeINygXfMRGqRfoFJrYCVgnA7KI5HTmVsZpO7fpe7bL2kyKPAlY03S3q2bHmPgHWFd5qso7+oeItywI83dVxopo/DSaKWrEqmiFiWmb+GnMiuV7mMXZrATbBgZKqJ03xhhnlakpicYLeio2ihpW6ObSiTXmGQiGpNK2NWmFl6PKeCjt6rl1vam5lTQpOpc3KxyX5xdJymLuCkU8m3xrJSbrR7hlxfnZWGsBgtSaBFkX1yzJJLQaujO56AuoCpxJrF03SkoEdfald/OPnf/a5R/bJV6CgqaR6mYnVEi6kQWlh0Pbsfwrka07sHZrHc4FjLvJMzgblNrZxPdCc9qFCvt0yYOWOuQ6PMlUpTe567eLOkqHDRQnm7RIZQloRBa2BpMnx5SExCyYpWt2tgoWyji3LEWKrSRHo+jkdpSseWjqVtTkI6oE1Ul0KyM198edp0mZ9JkEpLf5B6tpJ5xkWTqIWbQqVVQ7rLm4i1W7Z8X5O4b4h3RVWONX2TpXNubF12mrcud6dmYam8ULlfcEc/wHN6a5hcOMgrUHU3zrPRrpJrSNm7vJSE5TxJrddLyX6YW8C7Uj2V2X+VmJiqQHZ4TqhjSJGTPpFnwGGib9NbOVo/gW2FY126iMWXq761eqx5uV4tbnVMTlx6Hpo2yHJTcsZBnLRokFh4vp2YR3uicILMX1zJi2dMS1I4YpxYwpWEvJaqRJG7TMV1OXGQtG6uu3+FYZVgnoB3Xol9N1R7QD3DZXpr1J9GajaQiYZVVUxBRZVhTTkFsaYZTq+jkGES2aI/M1TKwSlcksGTo6BEsV+aP1Zzk7lSp7WwfodshomucXm1OaVOL3HScL2zc6JsR8o9Xb++aZvHk7SBeVFnU4ZQU0eGPqNoE0qvWFFfYgRxj7SPVnp9lpLClcbtopeFgrdXk32kLVPdYr49RlV4ZXpgcGJUtaYyuJxQs0DUsqSJq0y1fm1BSqSWtISSdpLbd3jebJlZlXTIdUdUwoerfpjRfZ6Xor7AhpySn6jDg2pFTYy7f7eCjGrRc3Rkp7lJR8I2j3iocKDWinpCmqOcmGNoelhbOz+OcsG/fp9GY7luk4tmZMlymnRhfEFtU1JMSEppV2ZUZYM+s39ww9OFg5CQnrB9TjSCyrmgIHjFgbYdaqFylzuyTqXLezi8r5l4kU5rJlRUesGHsC+lxEiydFG6Z6+femGDuFOTmoqamvKZLm6uei8NiyxvuYpFRGKrZJA7TZZhr0bHly53q0FllmqfPZJniaeCu3mSjVXTe5KhljqWwW2dNsrFZo6IVDKIlW2kTT65fq0Xl8VickSUgldIkF2pTWtKaz2rjUxBaYxPZzWUgEtvq7fTXJBGVqthhLGXb3eYTMmfSK1hTKtzZ1VimwphIr2eU6idb5lyurwiZafpdJdeZbmNw3htljt1YCF9l2a3T0hynMK8freJVWpNWa5+v4ZdgXliFIhLeLovXaOOXMSBSGjIsz+GYrl2cGxgbMSOi2SUSmvM0FChqouMvlgxSaauN0+himuuYwGim0dcZZVYgp4yea29snViflpBXjlUYW53q6FVPIlBO6pjOqFmRV9wlFxumHNDSFdDzaSZdbVKnLSqakV7TW50XH+6qFiiYoNzW0uiWV1vFcS6iIQ4pMRRPGjMvYB2ZX9vwDNqhK+capFWN7jPzUSKosGsZkeYk8eEhZDStZ3GSYRUgICCmZyPaJmJn3h4XFCST4KNc5tlbos5o39Wbz2EckSkhIBlTXCEbmqSsIuOVIqISn+0vIaGnjjHX3dkfsW6pnx3YcRIip2zTobCd217Y5VJoWPZpmxpdEevVGtCZICze2Z2dYu/OUScWVx6mXXFm4RvhI1ayQ==
encoder.blocks.2.own.v.bias 40 0.00123549 uAsYB/gVATF07bfEag2xrZ+XWbTQHYredOmu8J1v/EcmtUYe4+YpZA==
encoder.blocks.2.own.o.weight 40x40 0.00212701 gMdjZySrvUDKiHubk6Ffj65AZ4y9dH+uUnOv0b1sxqNiP1mKvp1feKQ52q4rfzUtw2O/Q86Gmk9+qJHSQVwji4KYW9VNk5EuqZi+iYuowrt8k7BfdExXe2OygElKoj/Fbq+qPJ9QX09pW7qddVxhiEiYi56rqYJ6Wqpvep6yn3ujikBkxopLykzcSjZYcV2ur65FwW+Ae4o5RbqmaM1ieXRoxYZ/cZ1DSW+DwFPKqpJsdGFjnHd3kq5nVL3OiMXCQDxaK7xTXXjGnVyPYm19dmN9FjbCXkuff2xPGbcrFJiPhI2TazB3vUEtmYyfhYumMVyeZJyYNpt4m1+3jlaplK6nq6pOvFKIPm9KoHSNhaBJgnBXp22dwZK6fGAsnY5y0n95lYtWVrdNpbNlsTJNtlemaUqjNDhmwMNZc2BWaKyKXjhfS7JvmJWBuqLAU1GFYY2hqz6N0GVnXEl9XLpfnMO7jHxrkoCvUZKct5x3u0eaQulmZYG4oKpyVoRepH+NmGxLqWyLoByacIWyJlmqbvFSh4ooyaGGvr0fmWimkKOmr1IRo0s4dHSjOtnmHF5HfplpklVMh2rFUFI+dmyGdIe6QLo6RkFnrNiaPnUzRLWYkF1gbkZ8Yoo1mmPYeqBOpsSLhmFLucG5aKR0ZE+CRG+Kl4gxX02zqn5QcHqEPoCGR027bIZWUWdEYTlznbJGMmgtf8VzOqhwaIs3qWiNvYbCwlJe0mrEOFhljDWVga9UnZpAPHdkvY1pV9FytV/XzzFxhExocJjCXYWtfoNXkJw6almZnYyWepSlVrVhvkxCjHqUR002fm9dg16Xy9JmrEawYZl8hbFOYktrXXlccppxl1mAkZyYPMtDpmKencG9W7SPTDVPnnHMYn9Mt0ZIpo9RlWihp5Svc4lpnE15udY1x16fS2ZlY0NuW3pbb6WRyWHBulWItoN0PWh/xH5HiJCYXFOwxJrNXd6KdDGaPEikgIJjsIJjl7SMlGGAW19zU4a/e0KOk6NoipeHs521RrUxqWCdOdyPOFVYX4tebKSVJs/GZJPsNz07JHF4NDuSqYy4qm2FgryFip560FRBglNhqURit5u8n2p2i3KpW71njEmDa5u3WJJEhbZnw8U3x76+pkRnl76KosOCTdivsm6vL1hwzV2leV1NWUt6QpO7plCPZnhTjGVmoKizSI9vWlfEUFaemV2oQm2EVaGuWb6CkU1ihYtyYISJXUxCgrC0xUmEYoG2YKBeT0Zji6q8obA4orhLiGROfYh1snNogGNeXnuuq2y2uFB+dJyoYL6MaUWsomaVYWGChFG1TDqNtJ2udzRovatMP7ekZHdYbJMxt3+IRaiEeW+1YaRcYku7c2dSo92daHawD4uXdGlolilsmiehhXyMSFs7pTvj24mqP32tdq9kcMw8dpqeXNLGcah3QXGnkphIVOA7qbJxPHpzpEndNoGXNnOTlMZ0oIGSJH3FdUuMeLu/pGajw515w3CJlrl1rpPhbW1bmo6Rt3THg7ZPolSfcKOmvn6eg5U/eMOuR14miUljY2FGh5aHQ25/X3KXi2Bhg4BXoXB4oXiFkGR/qb1opW++WUWfl1d6r1jKiTBkedZa2W5nU00sirRKRZDFd6NuyMs7ssczgVlpZqSsd19wNE3BKKqWgnmLQIQfgkllpLY5kNaxb79hYh+tkllio6mxZoBCYr4xrmYZ/SZquSCOHmGFykVsgmOkpIHIpbBa0YVCpXVeiAGkMzFOPkV0PW0kX8NQV6+ITaRQnWWscXVRp4xlyUhgrYKfYGXSmbR/SmJ0cWtkZLh2osh7kV+hPnGjfZCglU95R0upvLvAozqcg658XUtZus5XYFaRsVdwc3KzSXm1cDh/27quO2cycauM1Ze3fq1NU0udeYWbindgRn5/tlKOsI91yi6ZQkVrpaNdW0pbYW5Ci41IVSy4llM3c2edu1ldqaVnuG9dsmaLqZBYfVODTI44kzlFfrZJR5BpeoKtrIWgvJ+Qxk9oitA7yblib7Zizapef2thS5Wnh2SUvqR1do2Iw1+CUqo2YlGHkbpYLo9maIKUT4vRVaay1pakV225rbNxoqpZYLBJfcR/SmiAh6FARDlim3l+f3lyalVQZQ==
encoder.blocks.2.own.o.bias 40 0.00127039 blgSXL1oqMNlgsNCpNjzukNcNOZZ0ud2KzFVyRqr3xDHi1ZBwdb/qA==
encoder.blocks.2.n3.weight 40 0.00816667 ++//8ffz8/T78u//8/Pr/vH29vH2/f778PT19fH28fr3++zr9vn78g==
encoder.blocks.2.n3.bias 40 0.000634521 maOIzb7/bCZ3l2yScIdkdatmqzplqHZgDmM7gZOgtlDr6V9oQFapmg==
encoder.blocks.2.think.0.weight 80x40 0.00246006 rWmEdV+YiWmanpCHZ1t9NLW/U1dRprheg0GKrJN8gLuRUEdRQS+ytlOhcM+ff2t/oLCJqb+hJzWOOHicl65NbjnAa7O7kqaSspR1mlvTW2paTbi5tnE0co9IjVKkTFu3YZFRvtm5r5qYfIqqd1lrSR1WXLU8tZJYe7yieG1Zu6ShuT1lh09skpiMhkivfsOtaL61WVFXnxliQUqkTVW3NVBkN3pob4payKltg6hxbk+HrKKGxpRkRJRSmbJFhZeJumGxZomBgZipla9Nj5p5ekqtZFeMc4CUcIi/Rlyjt1SmipPIg1R+ho2qX8aiaotDaWiNXZ6GWnyDthiLXnw6kGaWZqNDcKG1kES14F5dXTxlbUqjbn6zkaZkoJ1rZ0q5tmBJQ2SOZlecxEOWb46QymeMkZmtbZKxv0K8k2ZdYkuRb4xQuDWUfUtVUIqdx3vYd7JSW43GgGpMgMOMmkxvroeIe365Um2ToVV+sKtLOFF3fUQ5sk87hKyxQUeEy4BOth2yfqd7MFZffZyTYNV2GW5Uu7Flh2uhkpywm1qteYzEjIdNXFpNTTOhtZGWk5JVx72skleYXo1kgsbSfW9YoVZIe2SzXBvJlIaJmLRxnF9scHBUWHNxmDm1crR6y0xdY0J0ij2LrMFRUFeURkGkb2iAWVt1RnK/kmOEbdWVrJp5kT5kpnSAcX5qg1JSlIythZOnQzS5ik2KbnZ0WjdJ2GeSblCYeIC2eoSM0FNWs5G2cp1+XI5kU3QtfKZAjGeEZ1ZWl7QsXkmbz1eBT3/AV3Zpb1G7l6SeyqqNhHRYjH56Zl2zSa2qUKyGQZtad015rIyompKfaWGKcExrfch6lW99iGO6ZrKXl4Ksvampm389hatcrZFjPz5jd8VhNknNmq9fgrlpYYmDWdNiu3ewsLFyrr+JW6OrUXArtayBejFpY7e4qC6coCgzeo9ThcBjkIKkqVV9q5FuaY+ugF1GhIw8pp+OXoNonK6igZBupqU6Sqd2PKloe15NeTy0q5dXnLt3sWVgmkiXbpsxTpGnwYywaHCmfHx6vmSagKtMSnBAeOVqx5aEa8hHW6iBf2dTprZEvWlQi0eOfrddd7K6M25FkmytgJaNP5VNTLl7pEc6gFPQPp3NhlJ2vI1wtV4/xm1wWn9alkJydLaHPkd1Xn2RpLZnPpy8WX1nXpNlhbHfkmNGhM2MVVZBrzObz5+1q4yUSaePy3qxR1pZcbaPw6dPdmOtk62tVldZlnqtg5CbqGVXg5VtRFqWlWt4uGNMYTTNgKNdp7Gcgnh6gIJMc8SGU0RZm6CTrYR7d5RwZEdwv6Wkd1+olpiVmn+/y1GwdpxAU4V+irOViTqioVeRq2iGd4FllWadcFmZtZy+lW1TbTq+TUCOq3pOVbCkbX2ES39UtXxwUXnCsDm4V7xGcTK1bI/GYE51Yp2kZsCCc4zDcIFeoaNbr+V4ay3FWaypW5Jqk8Gkpjh0hr5EbnqOW810wElh1YqLca29pXGQYGWhamiKPbeusTa6w4p4skKFwUama6DFXHNZTY14fGZJltuZY1eKlGZgupKPUlWYa3A6fFKHaKd0OYh2scBVY5dhU1rKlVl8U5V3nkiwjZ5NdKlCh5nKao1rV2Cdf7V1ZmJaNF2YnZWmXndwdpjM16khpoI80mCElniXpJprq6E6kmG1fXqxV7COt4WaXn+qckGBXcl8Vck7oJGXdY6UXoNzvkmqgEtyc3dfk2Ruq2B2cJdfcrxFfKxqlGSLgsHArHx1pZh2l7ZNmaxurSGut5LDco1Se5xHayWS022Ug8Z9pZCDenhnVHk0qpVDcKu4xM6uo5yRVLJjhopwiIE4oJUyS2BSVGm1hGxnmolze4d0bo5nnY6Oup6wW4CajoZHV7NKt2pIUHygsWOdfJ1jc8Rrrl2Wg1W8r0Obp4y7N69ZOl2RM2JWSLpwcpqYc2Nyj6JiZHh7wIJ8dHped5K6tGODQ2SUbYB3Y7t6XJeKyVebjCdTnVxnnYN2j5GHdoZ5dmC+rq+WqmKaqG5es4WCelBOgVNAwlWRn3h9iqOMOJx7fGF7KWF5XYVDiVfBXW6ArDttVJx0WkSUoW1HM7y2UIGtN3paWYNoZ1RgtrTFYIF2eLJvm79mP0CssTE/drZXjVmqXUFtxsOea1x/p1lJv5CpU1trP5VxjbBObKiWZ2Uyo4e4VMCHUFaHgWUyY8tNtE2Ei3eEh6Jnok9IbZN+lo+ibnhTSq1ypVqfSZCLkmFzPZG0RTeqPihtbn9lw66zlFK3dltBnKRTZU55vmthp09uv1MzeYauq2/Tb0xjjIFgWHV7xatfkWhMwIeWqnS2ynlxXnyFZHJ0azZ9oFx8QFelmstkxWZNs5Jya2qeYLlnkaObbYeUfTCelqOcaFGXYZ/ChJecsni+jbthXT6gpIQ+So6Uf5JkVZRTWZ5zPZC/PUdQqXqIgYRqnINq1ZB7QYVUV7R+aoBYblhAZJixe2IwcsxtaUfBflO0U3afWpe2W490v22XdXuNY6GdrVJQopldzHg8ZzqydrRUO41xhrJwtoW8cqhPkZOUim9wtGu1qY6xeHSlf9I8gk6/cHR4iFdNQphLs4xzji+tWXKtX6yLV8OqQ6iNlLZeiFC1n1RWwYOBmaYrfYxfb9pepJhmV3O+OmBCpIRTasiJkbtFcZRcoH2Rr6W3wnOybm+GkmN+X7WarXGRsXe22V6FZY26doVqpKZuaylfxl6pmqiRZGlQY41Og2awZK+yTL1/wE2VjzmoSnlCP7VUdFFMkW43lkeSjYOPimuZdm+yRYdnsHFosoNjWGRlPEc/Q36PZU2cgbN1b0RqoHacjZJXVZ+/aZFhdqetkjqDdUB1xZKjbVfOwJOTdrdNQJayoYOUTFCBe75+dJFxmIRAtaLFW1h7lGiDVKaqOLRkfV6/XVqrVHdSkpisWwGgy0aAUa+xomfBl11ZTLIyq51TfXKKhTxtwUC0NlJbVkxenVKZt4V3i5q8dLF3W3qNuFs5raS4pLQ9fZaFSZBUkZk+oHfPqauYg1mhs4eFlVeZTZBHXmKPum6GQsFxVJqYgGKrTYNxTGm1pqegb6vJVl1YfJdFgkpqSZGOcHSkZ2FqQThdVDxhqGBpeWiLnEJvkGOEWkjIVpqiuJuNZtqbWGczTEKkYEpPcSynWadVxqM2jY9QZtWDoc+uTqyHYoFrkJezmDJ3XoSbnmZdclKXQbqzmMGrgb5xZr1wt3WNW2mjfoJq1KDfqW9vcKJ4v4lZh3l4PieBrntKjES272iZnI0zfVJ4oVJcva1lwFNDhVKkeWFXXsd0nl9knqeNpWdXUMmcxGq2f6t6bm7GfYyjZjiDZXBRvXWAUplSbnyZU1O6sdu3n1JzTqybTDyaebVZllFaU31vPoDaj9llel5vtLN4p4aEYGZ1gsBdpV+zQF6hjE545KJwgjNmrVR0nEzKVlWNp0eTkFurpVWWf6SwxopEvmVePU2jhm+SeECni0tyuFuIfrxSi4mzh5nGrZRScWmndnqcYYuRZpU0RZBVWEiNKFVeVzuJpEiNl5OdboirmW7Hzni+zFBidsZuvX5tM5xvWE9rRpF3clqpiHmajahEdKxDc29ZvkZleYBhVVVCe6iZrFfOfVyBdo1bjKdEeU16m0OTpG7NsoGIx7nEYVGmpqZzvoavunFWtcOOd6xoqpFthz+gtkuouMCajoE+aLiqhVxfilmTQcZvwYR/kjpU14ePO0vCeXiHILdLklk5Nlu7bEjFf3qRdL+/s4deYXs4d8iRflxaQXOttGqtaCy5olY4ilVUh4Z8dVWysNNUnIGroWhKa2+lKIC9ncamT0m4eJN5vUmhX3SDpGA5bzmlmbLjYHdfkzx4/FR5bZyNiUJhppSrYniHxq0+q5x0i59ltUSkorpXg6l5w1R/YqCXJ1VkrJxUxqDOuZ1gbbNFTUOqgtJfcKK0npoviV5ulIKJW5GPantdT0ozZWs9s4+XkJzOTpCiOn+AtrFWmEZZnp6Gc4soXdUoiUyycsahZJZQhFKZZpHXutqW32h1l4gtf7hXPoLOlYE2ZFa1X4Vexz9pg5h3Y+Rxh71HjHc0Vl1hZpdwuFSwlrVfqpaWqyWWzV9wJ1I8dHt+n7J+dWdZcFtzqGt1hIWwX7ZsU5nOiE6qdrBOaY6Qd1qKZ39xs1ZUdaeDqWeSomM7i1DKYY6YbUagc3yKqp12fZ3NI35ijpqDc5WkZFKEmKB1dViOzbZ6zYtjcYClSp0=
encoder.blocks.2.think.0.bias 80 0.00168838 e7d4bao/oaZ7JbidO0EeaGiPXpQkPlFcoo1+v3sUXxkBj3dMJrdTkKCWvrJ4jFiIZn2KR4BksKS9PLBhZE46KmKgPnl3u0BiRa+yma5Vfko=
encoder.blocks.2.think.2.weight 40x80 0.00217031 oZxRpJdwVnKiemustKZ6YHpRY4WnYXWOfG2zlYN0WFhwpHSEhFRqn3R8tLOxlFqJlWY5v3p0dQxRhq6Pl6KnoGlsbaOefXekd519unGDjJywSraAbGK4UoWleampg2t0pWWErEuei6yCqZVmqlWLVqFkflF7eIlgfYNamb91jGu2l4a0qJyqmGVjYldrRqCKtGN3Ul9PXaJTqJd6UH1ZuX1zaby4WF6eVF9hYZ5+YWCVrY97o4SKdFt1jaVmT2iJYIRBYrFeckejjXOHWZOIuGGTZWOkkaBnXm2kwKRPqkhOhnSumK2LaZ+sfTiTaZqGoJFrSlyCUIemZYeAhbF8dUx/kWp+T4xaaalFeaWVQat0dY6an398g62pjJuKUIp2ZpWKW4qIrWS2bKyzjpt6Z1iWZ6S5UL2EqZWYxKmWZD5KTJtWpFGymX1FfKSBeZOkWoOEZJ6DZlRbZa+nWKRyipa/am+ATYBRok+aiqozip1PeWR9k4eQg013k6dOSGddRY5/j16biXCIbomYTKeehKZ0g2aDlEiEm7uQiEp1b4VOvJijMoyoipp6XXNhv3OamZiVXX5znpmls2bFYGOqmqCcl4JVZZqIj5J5g4SEZ7h1mG64cFtmjZNic8i/mbZtaYNtebCvh6aW1HmVW5tVgJ+SbbB3hJiFpaZZW3CVX4mgnaOwYLdjYb9oRb15fd9diHh4p5a6X2xkon+cY99gzaeLo9dxklScklWQcMB6ppJgY36Ekp5brFxE10adXau6eJ2mWKZdU112kLFAa3Ooin9ZQUNydJmDbVpXj4KVI4iQlV2Enmp4johjqaWpk4tQlrBka2hCS4JMdotlAXtlqImFrmuopmNguraFea95VH+xom2cUI57c6JvnsR5am2/oYqaepK1VKellHSjW2FylIJ6U4mSZHtlr3h3XpOemYNyZ7F8a8dNvJFyl5CcXp+UZnmDhoelWIRuXqKTaoahY3anXl61iX+Vfl10lWWgeWLCX7hzf6qnX2KQk5qUsptxUIpYWkmutp1bZY2Ic751So3FdrulnKCbfJKwl9FkfHlSdpedPV1hP4uEU31nonaWqK5rr5CRc3aOfl1na46WaqSGn3GIp42SXnaGhIe0j5uOZHm3W22EgFNyu71mT12VmVdiqEe+nm61SJuQYo+Vt1aNvKBialmRstFjvWKAiHhayGZ3sYdjVHXMbpG3nLilb66Tib6Rs6xui5SRgZSenK9vknVPu21iUIVsa3tsRFXAbZiko1h/ksa/YG/Sh6uMYYJFc3BbV1FsUbaSgFZNo2yKXoCQqKxqnZmLeGeEVk1pe5xeWGGljndcg3FgLTtTWmxugYxKZo+YlJZyXWFYpKimfYSXr4yaWFR3i3udhWdxUKp8gGJOl52XrZJghLOqcqOjbGWWZp6ikGmCg6SeXm8jSF2JSJWVrmt0e12ANrOsQVl5gJZ6q5FMYqZuVoN2fXNOWWR3ip1SdYyBoG2Gca96v6CWrYd3WraHgYJ0lKWBi0mRenGOa5CEXndpsMttiW6AoI56q2VFmleLdqCManaSdkxxeVLQUqV1Ta5yUU5gSpasYLnHdluBx19wmbZ6p51/WpiAalY7f7OBbZ91lk2DhaVvZW6LrIpngXiZjKZFnrOCi2tjl6aWtoZJiaRjikOEV5l1irBfsY+PhrKMsWV8nlJDS2lhooKgb4dst65ijbN8dXh8s4iseHere46pRIu9VlZgc4Z2dbOCY15ad5GhSnJmbbahw6Kox4iUfHytX2OAoIV7u2CWOlac0ox0u2PAdbKFbqOeZqnAhoORh1d3WVFIZ1OMkG5XaJKJkYiQmnKQbK2OqmKLqVebkoqGb1a4p4lNq6GQTJyvVml6Y36la1WgmKZZVrGvsmPHa25impxZgV5iVUpzX6iTuo6ceKlypYSUhGSaPGxXNXSNWlohRniz5Z1YgmJUk55WZ7OFZJ19j3lyT2hAr3SYJW+Ohm20l26Jnr54bISDe5Z+h3Z6YZVzgJWOqo50amh0eTZgTnZugkuff3JoiYKCZq+vb4aQY12EUKZ4uqBlioB1draJYredlLyoo5mTfLCpbWtyt5pimmaHaZ+OnzSrfZyZkI+Pfl6HWjlTZqJyeX6NbTVDlKZ+Z4einc1QqmuHZFiIYotkgkSjVpSGur18nV+qeYWVqGWAWKauo3hkqItdcll8dJ1RY15RYqp+YZ2Zt5aDj4eys3R8bpVnen9DR127qYx6jWBginhUWISFQYe4Ym+ZalGJv0lCc3WRj6dzgpN3bnSenK6GjpOdYodsmXprRk+ujEtbedCYj36FXaY6Y6iPhLxNUdzBjVtbdo+Qk2KHkKm7cbuKh2yBfV1wS4OaQ3Rse5qYaHhhrWCpBbGKkaKeyFNtW1ibka66qXp0clKAo2xffF58jmt8V1xJbYmAikpuaS9pV6iIaIuNmHdpikCCiXm9YKmicGpqU1q3eKKNeJWYZnZgaJCMfHx+jlazj3pxpoBUqFNoZ12ZobJ7cW3FY8SZp2aqqL12c4aKq29dtaqSkHdVPn5rf0hrk3CSniB8cqevoLaEp3t0v4pipK63kpRLbaOxnH+tm49hUpVWd6tde5xla753kJ9/4I6uhqlxpLyAXSSTdqAzcaCUdqd7j3aHl0haiXmFVFZYPbBHr6GujJuUUZektk1agnZidqumXcBtf5e4en9cl7/IZp+GfXSAnWebeoBTj0SRXomNT2ZTeJuvmYGaZoONfW1tZqldiJ81jlx2nHxoWDNOlnWBP6hwi2d+d3Oia2lYu4OAQqqjmnpxboKump9sh2R0dpF1W5VtgG+nUaxnwzelm6i7pZiEao9xU3heRGtCsk9HWIqOcW1Ew2ZZWH+Ccl1juXFhmLVlk5iGu4NUnT57npxnVTemjY2ieKVXm6hzhmdqm21jtGenU5NyhihcWZpnsICWeI+ho6Wchkd+jsGSh4h2XoCaRn1zmYdqUouzWKDAitN9lnpcqrqIjalrqmJrobibmXtlp16Ah25ytGymdl9mVYqcZL5tnK5fOqCgOJfAWXaWo6Zqoq+sl5lyoW7ZZLGEZUqqqmptlq+51622l2k1VYt7XaCwh5J7TaqzaapqfFZ1WECXlVI/Z3mzl02OaoLBj3tpi1dzVnUkwopGpZCvm7qjg1RfaWGgZIQ4soV5XKByinRgmmgygbRua52QhEZkqlSDeVGIg3VenZJbQrlbYKhjh1GDh6uhUXecfWqffWB6kaGZs1O2n3luflyGbpCQbmudeEdLnLWhaGx5Z2yLbm9dvYppuaKZQ5yRdalQa0WvtouESMdOgalxXIFKtGx0qJqdkWXOPJRrOXBqmYBmhrtLoGFWa2Vup4CHeKMwbHx4b59yjKKWtWqHkG9rL52vVYWwsHWTcCYvpWGggqdyo4ZscmFookJuUYuVc5eEoW6Wt1GBmo46oFmYgXBhfHORRqiNbZCuh0NyjWanT3SZnmxnnqZ8pYKbaneSZnq9gJOdjI+ZxKuWuI2StIVtWEVZNJWSfoycXqhMbaBhoHZnUIF+qXdgVZ9Xk3OjQGCOW4NfW3KVaIKZxUqnXK9fZq6CfoSmVnFYn35KklOKl6FZU3NZYmqcQ2ZwOqpsmpKPhVqBmmxpYbRdno1McEe4Ro2bW7enmal7UU+QkpSLVpxhaKxhmZZVZ6JKdE1KarWtQFqEYJV3XrNoc6d9Y1CKaJ91iaSrnL5YeqN4x3pzg2OsZ4mhp2FvfCNuWTtcaZh0ipZXdKcirjieqIGGdnV8aHKWj4ZqpIwqY6FFXHmhWk+8b2GLiracUld3qXA7jiV0mYmHd4+Eu3qOpW5RRmxLpmphgpyLWG6ypmpncrGNUqKKqJdpbFxbaGKro2pceoJzaodnW0qSeYGNZLygo1Swio+Xnk+0mKNnmqF7aKBbn3GgXneQY2GBoamznICgsHxzYbGzoqKIuGmhSZ2yqLtRgH58iZZAZJxrk9WeX5uHw4TQkruCYZCWYMKJja+QrKqcfaKDs3yudG6FVHptgX58W6+ijcN6OGy0pHNmklewWTrin3muio6ngVhcpne4lXaVi2u0S4hHYZ99kp5DVr2cYLBRV05xW5ZMjWykc8fBiXNkjE6mrEevl6JsuImkk5E+ppOct6JzOHqSYoUxkKJxp1CIaUmYXl52haOLaa5pkHqgd5BLjGuJQouVRIaPi39dLTZfl19jlW5/rIdyPCx+TGGCV3ZEZoJXZnKfYRmCkHOOLj2oeYdwaFamWkZEaWw=
encoder.blocks.2.think.2.bias 40 0.000916289 ttTJQ6vPRcjYYU8VrzpR3piWc00oKRvXpTaT3ZpEu0lLlwgqfHz/SA==
decoder.out 7x40 0.0121869 spQ+Z34qaeidiYiErqmJeINjCY6KgcWZwZhOa1+OpX9YtmlKuLxc5q+c0n9owXZReJN4e5i0k6g20aqWn5aUW3SPR7BKdYVov78rRqdYUT41hoGLfj+VlLKWakqKlG2SL1dAmlGVOmBmw7hwfXOSrYK6YHyOyEOP7o9sKb5DhXeMwIKDk65dk65GfDaoWZuXXK+Jpm9EaYk8TGCIJatsPV4zoUU/vayMnm5nm4fZqVtYnGlo1XCMjF6WiHGMO3SBWmdqcYB2tG+DkVO7WG+QT355fGViX5qql0tnbIBWfYhYbcl6cmWhjmbFsptxWgFgNr57TThtiVtzebWhTl55apgun253QoSLv5lOm3+Ss3OWTGiHd16qog==
decoder.layers.0.block.n1.weight 40 0.00925422 3tfw1dnh5tPo2ev/1t3P+N7X2trY2vnL2trb3OjT6v3k4dbu19bN1Q==
decoder.layers.0.block.n1.bias 40 0.000848852 r2xRtIG/Z35GXoK7Cj1wYEfafYduoo2IolKji5P/Yl17RMmcOJD6PA==
decoder.layers.0.block.own.q.weight 40x40 0.00275677 p3eYY6xsZ2c1saFmaI2jZk+PlJGPmIVKclVemDlWVYKQopQ6uWl3m6SWnWKBQ7VaQmVsXmt7fspdw7KVeV+Cdn19r25KhM2feYBJkj2qgIOCWWellWaWf1NoZViphU+9bY6Nc2illnaGvGCcsLZmqpeYfqdOm4OFj8CYi46oR6lmo7eukIZofJl/zKCbcE58kVlQlLNxgHFyhZiUa451o424RHuuYtuOfJ5dbIdDVWuYbmVnpmPbnGdkh2gknHXih2qIuaVRaI2DrWyOr2+5enaPu65/ZISEy4iuT2iFlXNUYZWFVop+c4+McKulTp+bPaJsV3B8mmqtl1xYcWNye1lvnWFTZEqTalVkst57UyW5e0qYsouLkV1ndoaXmX+ZeUKavSl8eNeZqml2pV59eG9DxJpGdUSata+fdHNNs7JtbZyvV4yTjnW6wH9ceJpPdq5Lpoh3ZZGSlItBq28mI6hWfHG0eM9ZS4phZHSBWXmxrqFdh2q/WYWchphdnkB0kZZvjZF1cFNiQJBickyASV+Zpapyg22XlV5EN5pddZZvjbd+XK5cuJaHjrSmtpFpM2dQJalxl2hIhlGdZZTSUlCCm5l3bHmKb4dyoT1qTHyFjlplcpWXi1ZVg52enIqZoqa2vWNhZYaLhllqmnJhaJinbl2ua1WnvVJAmFVegGJQpnFZcJZxZ5RiOZGNqYytVYGnYGWLv6JdZnaGgIJ9SbdIkLGHnUuJkLlZZ5DLrpCdhSVSq5tvsHl0u6uJhp7Avm90kXK/aJtaoXiAT4F5p8agadZtd46to6H/bkxuQzjCPplVGV+den+6dVdZeoV2vmJkpZ63hXWMXoKEP1BpaYGMHq5ZXeF4eJJ+n5qjH0uZcoSKULFojZprkLC8c3ptuX9+t8qafIySbr9WZ5t8aaaSfEZ22V9Vl7p4tqCsqqhPW5d/rJBWqMSvVYK5dMCGT5FIYXKiuoarZaKrfHKxanWylZGonJd6Va+Ui5NjaGmtfllsklNpbkaObW5Oq351LYhI00NRjqyXkWmiX2g6jnN5ns9/VbVZW6WXR5BUaJZ7WDyxf2W/ZZG5cs+Jf3wfu65wcVect120aq88YG5PoMGRm5t+bIBohKmYgKNfj2GhoIbddXGDrayEdqljbLt5XYZhXW9bameMcqvYs1exkixxurxSa1tpxj9NNaZjjT2KfLVxY2pzkHVbPUFIb4JtlYFsTHUveoBzjqWAXYxWrZ+Ql66LolmvkHNcart7W36Ig3xJUWlncliyijluqFGFgJtjt1Wnfl+RX0ySeopwX5GWh2FzdWOBs2pGWEtoulZfiDttmJOpuEjMtG1+nnxETV+ZaGqdW3iwRZqCjERTlpJjZHFFTKKSdFBvg308g6mFTahyS28peGFKkVlphV3Vxkh2mzhykHaURpqKoXmf0Kw+f56jWzhkQpZtblOhjnuyeENwfM1MimVsiIR5h4k+X0xtl0tbijd7nHpTf1eYZJuJM2GYeNZv2qgvwbtoZEQ/iFmyaaqRdUKBwXO3mUKOmrple6WIl4NhSii4YJqmadqxNq5zsUwNoX2NenBfqlGNl31qkEBmc7WmVEiEb5BnQaVMnnFmQFZsZqiciZubZI6kRdNlkV1uTYFsiHmeg7JPi5tWdJlYmIycQmhtikmEnlq8s0ejpYq/pKeConfCZph4eGdmmFW5fluCv9qPuYmFWDCZZ5tMXFyarot1XYFcVFh6f2GAbZ1RgEFFfoeNaXFeuWeJdrBqX5q1v2+5oHdKm4F5f7OLdqRlvWSlRGx2oslvnVZxdbBncrqLgE7EZGyTO1GMjSp1mI1ZsZu0N3GOcJyVZ3qsgm4qalmGcXmmxnKtzneidpVbZJVzprKakWhCYZ+HhWJ3hYqmrGdCmGOCcIykfmmXdpOPtn+bhnpLOk90iJufm4V1j7+eYliw1LuoY6yHmclxWp9XiKJ1a3c8amKckKmDkLqXeKOrT3JbvKSdhmegWGZ/XZS0csWgrD2RgJaVWWJvRWl9dl2rZcZvTWdHh49Hd6Wqt11eol2alm154ifFe413S5o4g9JUh5mZoDqgcn9Cn6aLqYlmSnWNfG1SdG1iemqOboJqlGeHlHOomdOtPlNOpHyue2NUnw==
decoder.layers.0.block.own.q.bias 40 0.0021829 gU2iS25Lhj4zRcCCgnh/lX+WSb59ioJayf82vW2pJqtwbEOIgoqRiA==
decoder.layers.0.block.own.k.weight 40x40 0.00282887 lD+RjaqRSZmZoZRbVU6ayWx7VqdBhWaBonhhTKN4joZak1h8eoOEjV5XukakkJqsk5ipOk25UaF1fl1pbYJWdbqrvXiNdLN2a5Fygma/ppBem1RynZqmfI9o0Wejs5JWkV9hgH2pWJ90h2FbWbpldJ2QeFdJnWxxYoNXjnWsfVdqca6pbkqosFmvY4izs7CIsIaTT1GsoXh/aU/JmqeneJZWQ5KGgF5qoJhlf3GNipu2lLePnZptmXCPoK/EQErAYn+lyEdsdo5eY8iGomFTQkWNfraNYG7NcEOKwpNnw5ZaialtnpBcu7eClm9aVmSfflKHaFaZXnuFwYC8f5a3imqXg5KBebmDd7hWnkCqtX+tmGE0kJqfS2ypdG+gT1mDI6qw+V5gccFkXpFlYYixn0RhTl5mcnqnhnCZiG1UXnd7lcOwhpN+iZ+cRYdjP7GGa4ddo26JbWN0kExdiKV0NEh7g2lamGRwUYuUsZeDump5hYaBU5aqkkeyjmKoRWGZlL2IoLBnlnNcZ6ZMrGZapX9h2qOfcZJRdmuNvWOZlYJnb6qef5aHm4iZVVJiWY2bQIRdhnNsWodbSJmDlXZ+W2d2qoyqgbGYkGSIuXmbb39hlGCWrLs/kVmHeZxfeoeTfLOxTGOo3KJpi5ZV0alIZVW7iZtcdmI6ZZ6YnpiRiZlmZHx5hYaMToWDkHGnwpqblGZqpam8tmp2aZJIgZCArpaQeZpstJ2VpYOFk6m4jptXfAGmmYGIY0tKXXJWlpl6VI99d5h6jpOBWpJ5vJ0kt7e7haqbtKKaqZPYtUd7kT5rrqVFqYKc0012fZ2ujcuFpY5tliKxlIM8lnqPdY9Nja5hXmior111NWSme9RzWomgY4JwsKFqgWyFipZ2q0l0rIByxoBYjGJlXUx/Y5NwSZNKhcqSYmpLo2V+TNJmUmzQV47QcIOAhIyse4Esml1vUKTEeHqQf52AmIWkeHVEmotogGtrereMhVqeiKxmkGGJQ6eUZMBxn4mAjWSSdkyxqEl6s4p5aotxgpbCWI/wt012gmVnnC6RkV19lGJgfaygm0iVcma5RsKAof2Ah18rvXKEbYs/T3psm1lbN1u+coaLmWBYcZ2krHorr2BuZJuktVTLUoyPNqGhoU2jX4FosoY6pWZsNoi/gF98aWCNul5JaKAtqpWAU2VWiF1pVFN6cpGxcGZ6odRDl5Wip5lWyrtyp6hGkoiNk62HjZOXnFiPkqSbkJHVgam2ZX6Rh75YZb1wtqKUq2xsjWNuoZyflq+BgJ6IeGOLUYO4e2WZilOuY1OOrz5gf1OljaGxbkCXYaZTh3C1V4x7hlJuqWhjfHmbcm+bVzaHin1nbVkfr09iRK+PZ1BElcVEl2NrUY+DnkRmarc7X5V5XGdKqJ1aj2eLfGJJhousZrewjGRCpie4uVFkaHeecI9pqmiTiZUfWc1hUW2Wxq6faaNti3WCZ3mQZbqLYUdziGRgWFWKZ2SaanhfT5CItIHBxpwwqlfOWpSipNudW35eZz6okZVwYV+VcWKOtnNbjZucSzGgS5WXzqhycHywoYyIv1hbcJtVendxrYTQcU11jaBubcqvb1t6yKiWdWZmcpuEl42ge5OElGNFl7t0dMF/Wlydb11QiyrCc6lwf1pap1SKZFN/m5lvjYavXbqfWpV4p46chKl8fHW3sVtYk7imVYemVayWYGGAeH+Gb9GioYyZakgoP197ppVdhqJyrFRrZMRke3OGSoZ8SHSvZ69SWIWQWYOiW3EzbbtqWZSCWlzYUjOdkUN/n4RaVHpNcKCLh3OZWEZ2dNWCQGajb5o5ulSFiUyGtEV+aJafT561oEd2zJ+FZnabOo9zZqORbG5whWxxd8lSmYS5qKZChZBSaIFUWZjAVo9+gWych5tzlKFiaFVpTnSrvoGDJFfKhcKvWpSljphwXWZ1ZYaKSmGOUKt6XIhffm9+gE15doZrqW1xcpBsZ3m2UYNbd8uSh1GaNqmibT6ofHCihIJxiZw7bKVrZo89VV+mkWxvT61xosJRdNV1QKtrip6RqqRuoW40gou4S2lNUMGrmZtbgI63rphqhEKBhaJxgEWTpo6Ga1ZSoWxYsKGVeY+8fz9ljF5/UoGuUQ==
decoder.layers.0.block.own.k.bias 40 0.00115951 LSPEBlksTREHXs/TOQHi619pVEtFUKMwWHlgb8b3qgK0HRApMOaYKw==
decoder.layers.0.block.own.v.weight 40x40 0.00298664 e2xdd2VlX3NmnKo1QKFgiH+0nmpvNjZffW9zrIKtiaOiapGJtFaIn66fpYaoio2wXbWfMVV1ioPHeWnEc5Zkd05eWnOwf33OXm+TnlqcqJl4f3xgmmB3XnKlp4DWgqJLg4hiSIdLOItkjnmYNad6QpdnZ1NkuH5WobCHoJ2Oxm6dlDlFhVpTknNvezWiKJNocoFcnJ+BzFI7XmuNh3dvhk1VoZlinIN70prgn3iekpeUi1OUfYasnVpahS+UlJaXnphSi4iIjoKHZciRZnlTqpFjnEvDhIKdmURjxFKQjaoolJB1omu5XTBdbYtUcY13gmladpy7l19lkI9FkYaAirihcLCffViHZmV2n1d0eoGTZ6eEa6d2qZSBU5thcnCZtYJqo2KzjoeahpeApZ2Pc5tabcN1YYbGWGyigKVhXVhvj7uajmTOh1iEp3OukIBjr3x1NH1ySVyRhYO7VXe7ipGXsjpTiF5yg3CtfH15dG6Ii6uJhpRbZHe3b6JMereeP2aMNm18kW1ugXmVYHZdiI+CrmBiY4tYkIObaXabd5qFdW6JaYC/W6h9Z4SQab6RjjdWcHZwcmJibXOfu3LZdltfelVcipZ5XpWMcWR7eXKBd0h+SWamLldlno2GY22PkppvToRuWXR2dZPAmJxceZZ5iaydtDWOllRwiIGqOSqUcaeOeotRg5ZCbFmdUoJ0bcaHcZO3YKJ+fGa3fKWKf1qQgJ9ul6h/qU+2YFV1qZuTc1yuf4yYd6F9loeYhXKYq0eSj5yew6VtUlduuGN5gnFohJZ/bHZKt2igXmhmW356oHyVSXp1nX2VrYM8VlOgjWR9bYx0ZJiQW4uyXp5na69uflWtl66qjFi+lMNVdlVkSGxRjGKGWYiusKCZq0p5L5x+b5laoVteWo6aZltNjm5xQ1iAeIehlq+KjXegjaOaqVlkp1qfd4dQg05esF6XcZTdZ1V6fbOGcToViKVcsoJgpKePgZ2siktWcGRrYoRUjWFmdKysWEtGVmODfkaLh2CBRFx7oJWMSICho4bNW4xFyX9qk6rEdo1ou5+gplFafY5pnI1Si0y8p81hSoSnYGxTWmt7VWJOoVuLbobFXnNfkJmRaoaks3qnWpWPjKdtXEevcVy3jWaHZXyRgGlNr6hYnFuEeIdGf1Y3eIFwZYGrbH1khWChWoVMXFxolDaEUJZIY0euY6CXamWNqoa3m2qEdKZgZopwqDqOjH5mnqyGTLuKnLA8WVuLeWpzjIyleWCNkXpci2OOjZpdimFLiJZynUpFh32xdnx0oo90IoeVt26BXUSejHl3XLZMx3uUnmC8oF+ElI98fmF8hm98jolrZWhhXsRUkWRsXaY7R3OEo5FZkI0ofE5YjkZNXE9XtzyUq2h1kGiAbUqLsnh5r3OhlZdbTJl8S4+Jqblpf4+IbJ2TgaiptJJJpUdfeX+dil/AkZaulathVK50gFNXn52ET4yFT2JRnXlcSW6Xcpp7QaiYNnSgpHOdg6Zygaa2aJePo4WJg29SwV5/ond2gqtfbWNksnuZmG6dbVmbW8p1jqJjTqehq6ijyHuUhZybcW11d4GimnBYYlaRhY9jV5V4vIJ7S5tpkN2aonSFj52fgVyeb3tHWWWhu2x7g91vfo1TlIJ5YLaamYdJq4Gsb6mTe6ptk8B9bLOUaWIBsIZZsIh9j4kIe5aULXaUl3KrX6aCqBCocHV5nXKdfphidoZSppaTjll2eqNhS6SJhrCyUnBUl7lrh6iUp251hrBrapfOonufyJmJnq9mWy5yf2ZLf1uPay6BnGdFk2uWZFmkrVugoXeItHBiXYdbWbqjWKWVaHqhdW9oWXOQh31OrKCUUI9/V3yHiVRfZl58u1uolLddmZidkmaEWmKGtpyNXGSvsJN3l34od7KkbYRglax8nzpvhWiViHkVmISMTJ6afJB0b1eZfbiPkGZ+nhuQn2ebZVyGioKcQ1Z0nnWEiW8/zFWri3lQoIuOX0h0uG+wVahMmpyrbzGEopmHeohtY492oKatwGFZcudMlnGXcICPeIOPlFO+uJlVpXOwnqp7aphqaYpZkZc5iYKFrW5ZlG3fZlKLl1BNe1mKrHuDd6Ghdm6ycWBjcF+VYWiecA==
decoder.layers.0.block.own.v.bias 40 0.00133626 K3GATkxBdVVjtT3LtzN1vLOiJX2g/4aoI0w82WjszbpqyZ/gs1NYxw==
decoder.layers.0.block.own.o.weight 40x40 0.00241183 Z1CHaYY0aJmRhXCdkou9VzV4k3SuYzJORXvJXulPjoHiemSlrHFoX1JTr49Rr43LwkuM0WZoOj5zmmGkmcladkR0Ic5G3WpWkMGba3CKzYpNlKCMfcRneYWY318emqyXdqbD4GWKhMN2Z6hERmt/32VdX6XEollihYuOp4B0LpWgxoLFqJyxZaxdWnhbtX+LVcdYe1Q3eXGXRka6fONZtZOMcn1ofUu8hDhXaG2ZnbNT7l6zPEjCyFB7lnp4k3Nvp6x4pkJxoGlqeFpGWa1rca5Gz39rWXF8fNmfRa2KbmzIi4SAgKWCS6mRZpJGvo/WcX14npy6a5+alZyneb20emWZW5h+QIl6jICpkImGXJ6nf3lteYBzjLBZWKV2mk1tR4TYynl0p4RiaDswtYJlR41ZvElelkZNbW9RoqqYdXdfazuAfJZPnGNUh45rXnVygl50e6VmfUrSW5lrY5lAf0y3qY2ogX9vaTyjOMFrg6Qzkj6FnDFzb4txf1iVY2SplK6riHh6qFhsV7ejmaTJlXtvtlftoW5RR7ZkcJVfs7q1jeJiiYYzRx5/ibmRTpmFTWthxU+7m2KYaHuJkIuEh7FsSGDPeoypa22KZ9Wbn7KyoIZuSHmdOIJyTLl/1YagXU2ukEV/m3RljHE/UlKbPY62nI1wZnt3rJ2DeXppTG9xp3UyqH1lQWnNjz+eubFfRn6sVl2MlH2VnzFsmYjLrJBBW4mPVzS9wIqARbdXmHPQcLiTkqjRvLOKgp6MwK9Dfah+OlMQTXe+gLJTxFmFeWw9c3axLatbqa1oVIVyZY6abGBmU2N0bIGsw3R7pFN2Zo2Wa0JhlZtVu1NWlbxKacBLq6pOlLxMv2ZXg2qrRo9dNnV2g7G7ho+pcWtaOJOl96msbF9Tn3FpoI4s3r+xe6mzcmO2s6RgWId5xqIzWr6oUuvX6UyDcYiz4BhONHxlnYqkAbtc0ZMxQGlhrFhlWMZ71ERjdmWNR6Q7NkmJYFOpQZPWf4ezqnWTwKE4J6mHgVtR01+GYn6ltj9EynY8im+1TXCCip+IXV+5O5+Io3pTj0NrakxeoYt8bGpfj3lziJZ6b69okYFFeLFxVjh+V49ATnlpjZ2oojBip44yPqeGWoJi2pKOskJyXpWjSnl2tEWKpqCMqp3DfjSufVFbWa7blGOVZqCilXOFYISRmHhsYT2W0GoySmq8Smh6iaEmu0pWuYFwOyvCUX9SzHxDTn93qJcyu50wmIWaUapguaJPmrmptZeVRS5HgFhfZ4BVgDpnlL+TaV5BgKNFbYySdYeJx7x6tHiJdoRuW4l3Y8yDeqCDcTeWirCmnUe5poZSfplWapCCeFpwbtZ6mrl9jjqMkDRycMd7oJdgk0cydq2LWKXSlHM4kO+Ft6dUWmU+yEFHV3iZoKJ6dF9yf7SuiHaGZUG8d4xTdqJiZsrAgYIarpJuq0hculmWuaLCb6RDkmm0e76FwIxOv3yFYVSdTGNTpEtic3mAvYZmvmtndptwsKJbX5h1PGqOYbWqoYS5iL/Hsjdte5OELmVknl13nKPENXi4Vm2CZlBeoqJrOHtvlW1fdKhZ6LR8ooDERV5ekXyNnJDFYE3NlnRZ2XGcgcmCg06RsVOyqqFXjW1bbEtYTGR7W2iNcqfFZHaJp62XfmxIT0lan4WoZXenktJprUB3N6Zqq3RKkVGUdmFOg0zebrW4J2HCaMQ1qYlyXkZxtbk7slagl2qufE5jZ616ZrCMapZVTcaXqpGCg11kZkFdhMlgxWSlSC6VZ0+FYk53mbLAd3daabKtRzxWTGNjc8qhf43CgpiNWFOqNlvFXM1ThFzVpYKbZLkzi3Z3k7mVVXq7p02Qk2FuNaVrVFKEdHRffI6hnp9Xmp2cZJNKb3BThUhTa5+7sz5uq7eJx1mFl4V006FYP0eTk0x0elZUQKKOrFOJJ8CyaVGMgLlfqUluU6xTabBbXba5Uq91iJV6rUW2d49Ce2qRbVht3E/EWq2aUWtPyn6ihYKOqky4r4BsTVhQmYluc2V8fKGObNPAgV9FzoZios7cSZh6iZp+d5qVtllVIUEmE3WZpG7hYaRnmYlaIRKGfG6p01pZZoS8mVxllH6Kf4iXja1pyaJwfw==
decoder.layers.0.block.own.o.bias 40 0.00185543 Wv+nlGm+hlPHNIldao5MbE10qEE1UF9KdGaKp264WGmui8tpsWdYjA==
decoder.layers.0.block.n2.weight 40 0.00863785 1+//5ezh9eb48+zy4uvp8+rs1dXW6/Pr8vDn5e/d6fPr5en17Ojp3A==
decoder.layers.0.block.n2.bias 40 0.00070616 irbCO2haF47GYXSKW2pdg0Fx/2KhtzNvOExHq2bjbwI7L6IgYjlpeQ==
decoder.layers.0.block.read.q.weight 40x40 0.00279134 w3aOeFCUS3VWcZYlj52zmV9nkNydiVB9q5cOmZWCkmWtjJhre2yvrZCEaXRLecqclIyIXVCSeZaDpZeOaHZdl3WaoWSIXkKIhpd+WVuvh31Eo3+jTllaUm5wTpZbnlygcJakk6STt5JafWySOoqQU5yYwV2VTYqQQFa7hFtzVkeUUKY3km2YpZeEampiUGeCoXlRpc6Sao5wV42pYH4+SVuGZnS2VHBZdbejiciNoENggH9QcXhcVl67a4qFrEw+aJRqhLJ3wHGJesuHWmSBgoVsyQiQZ1KaaLhpd4l7UYmxVaRTsYVkaHZ2Q4mWpoSGdJWJY7Z7XI2Ei09dqX63Qodklo9VWXqbpaqGebZcc3xkcW6suW1Wj5CpfYVwop2PqkNob39/o5emV31oX6F5vWh3iGFlp3m4q3qbiUd8lGupiZRtQ5tqgYVIpjKkuIvRnzqqhaZpYq1lOS93nbFxj3B5sWZ1bFORcayQjKtPc3dPtoibmFVMOVuDgGdpposycOqHonZopUuhMDxdla1vqW4ruMKqmlpyjnLMRnR8XXp1r22onY7BgU6FvGqek42Cf4VSUqpPbaZ1hV+Bh4x5Xqw3pM6olqZzUXFllZNbXLnNfYuarI88TJM+iFyFdWCZTJZ6WHxbacZy1YRvUlaih5TEgo5KfshtMXianYFxZ/+MiJZqim6HP6GppbCpf0ighmGvVnR6g66+0mVyo4p4dWJ1jHqULJt1Wn5Tj8yGelOkfll9eK+Ym4CMz4KMUGVUoWRpX3hmpmBEf6NrV0WdbHTCQ6OWamLCbnZPllyLt061u1e0YVKciKBOiFObYUhmmLuRd3uMik1cRmp5jn9ljm97wqWXiWCBiUDFk6WUpZCSe2iiYo+HVVt3U5RveHJ9V8exiVyJfHNqjbN7hHVRk2a3lWBxTeB8xHllkb25r4FppqwlTH690WituZmRkr1aW1/EpIWuPJ5pW36Br7qAg4CBfWVTcZ9ZWYnBcnhxP6qFg45QrpNue49G2qKEZFxrqVa1Zr96VpJzh5eFlpGqekZhk1BcUqbIbqK1d4Clj0ybssWSb6MgjKg6iT17XnRlkpyWmHR3XqR0uJGlb4RmRqVaaqOosWOIaaFxZ3pioFNKnIFYrnR5vYeNY6uTcIh1l6evZyu/eblfqJbCXHWfh1JQgo9Tm393h7R7gHu3iFdql6+GjnCFj6Y9lXJWipWajV2jVnhUcrB8rt9OVWVwieM7d2tpf0qadIJNjZGiSHw8RmttWKWPMz9LiFCDVYB1a5xOgGOopUYpmbOLo2l41Z2xUJ+wtrScrJmllWSgTbCfT6rLcrCmippiz4yLcSu32JunOq+idVA7XHCcgqcrf0Nzf5S/gU1PgK2CaI9Uc1NhYM1jcH5Sg3qBh3WPlJ2Ig25kT7t+ULyHXD1xlaaEkz5uQ6R+WHGdb6CHcoVTQ3devXOTtEoq1WGugaZqRmd6mNiag69xnpmJcnNkWpmnn7JkZpKVbMl4gqNjtqYrj1i1k0p5e4isjKZ2ZJtsbsDQsZ2Ip2iOpFqiaxVuiorHnkSuknSneJ9zamufeXOD2GWhilKQPnWRj6igfrSghJZraGlDn6KSrYWMjnmohmB8cqqafm2MgJNNrX5kVrNhsphdhEtvWLucX3hkcml4n7OzNp6neIWRpV++YcJ5VnBnp3GOvWGUekypSGSXgFGVf4SmkKKcRpVdSk9frH+kVqDbXZVcWVVAcqGHgX90dJSOgIJ4aTFEoI+jhlxfpoCKdI3FmJiFZrRgTXuLjoi6qrlbe5CcdUA4moSohimyh4p2ooZGU72zpLrGZGxIjX9SkledxHJffL2+qIJjhoGZX1+6WW5goLVnX3eanKezuGnHejyRkUaGS2ClhIFyYpx7mZRzU6CYdZtLlX6mfZllYpdrULaPfWN8l4SShpaMuqpaz5SHeWuXZ3B3ZnS7hpdWrThAdINjPpcrX3NydINqgnx7YY+yq1hohWake5FRUWivSm5lgKYqfHNkxqc5ZadbWWlos2lbTIV1XrCRm2+JhH2CklWDX3yfXWy3paukQ7OoR1mpkCE6nJKVQ41cpF2iw4iPbVC1c5dmUHijWFhawXB5a3VSU6WqgqWuVZXisnTDhQ==
decoder.layers.0.block.read.q.bias 40 0.00174791 a5letmw8/7dIemw3k2Ds06FqV8TKMpHHndXL5ggyFwLZuahXpzf5Ug==
decoder.layers.0.block.read.k.weight 40x40 0.00212286 oKFxrk1wmEGZi6U4h4BK11d7uBwLiWKiUXI3Ua2hPn1WbYRJX1aDi7OvwLBFsqPRmVpqXl+EVytir6R9br/CVLuXizxyN5FjkZRXxZWmiL98ODKlhFFGvJ422VFBppFlsU6amGeXQMAhyGhQvl5k33TCZZl7u6ljdWhNgnMrOqlkdmo145Z/cqrDua6avkt4tV1ORNBiUp+aba2Vy1Z3bGaxRM2wYbVAt2Z+dE5NZV2PHoVTdEiyaFBouluATZRvwsaJg1qwnZeoydV8MZiqRHqXPhOPg0SDgZKyfU/tVo6aOFqwx2hXjXW6WnGjZHNulJZiTm1owGdivpdZuoOmpbV9b6+oomdepkpORkdQbjjGhb2FbqyNX36ImlNjN81YtpxrpqZkgZ95nljAi4+JgmjZpFeGllZwtpE3cnuFcaKPMF6dMkGBy61skGSIhYG4QJG0XRdxuIXly05+yqao50psZjladV6atVJkpJirWoLettGAOCJBpLMwUkViXGufHVanfqO0SR9HwU1SfJzEHF1Wj4qUkYO6o1ZMqLleb2N6fjVSpYFIej+zXrAeQKNQTa0yr4rQsIGOzKgek0BtYIfTu0CrvFCGRsSVPpG8nnqKu0o5Y45oWR1ta5qDPkZzZmB3smO1bcVXNIfDQ1Chz5u0ON1vQJXtUcB9nHZNgbWVuTnycMmWP6BbobOLtVgyYzNpZHWIb6xamKNtZjVevztIQDqti8Z4nYAyKdeizJC3a1XTekmgeXw4vWpSYMttNodle7PULZSf27tFxdt5p3SGXkOQr6SNilC7XGDNQbJKXU47qVCdc1s7fNdfN5FQfY/19P9wzqCNK8KViXAuWVWtuXtHObeEklYveF97c5d0ymx/VazEk342i1NraJJyr3OxNnbGiE9gI2einUStfY4HXZilgaTYnLkoZ1OtyG5RZYWTe6iMRnWQLFbJybyeLIVPurDMWKpSv5ZhlmWOaze7LGa5lUeEo1JnKETScZOmyL7AhKq4fRJvSGpiQ3lPuRXFj6cgWJpxviM8lbKj16SMitRUq1NY10U+ocGapCNW6c6OW0Vk02l0cZaTumVokIq2WHFkqHlgmLGxoonCe0NwoEuxbG+zfYazQpzDVoSwJkhafI9/ni9yh3ygYmVNOqSU1LY3w4OZk1xVc4RhtriCe2/LMXo/X7N8zl92sVFvsDteW0V+PmdXgy9DfVeYw2NocKqxWVPwfSBePjpKmJ2vUkTZpIgkLJB3vGaWkZOUpWGPjyIzojJqUKZYgEXsHCu/T1iggIidn09BkH9hxzFAojDsrL65a0lUzU+soVhjxznfx4ZoMtVnOEMmh6aVeb17S4L2xa56povVrIeoJVyEnwyaSk+7lRe0wzR7dXstZ4uNaV8xaWfDkZ07b4tTkVKRUp+gWpPgj12BiTligXCXhe1paqu2iXvXlUW9WKXPiqF4oImjxmIy0HyKgyCamaeKfc++vY5PdlJ04IpwpC1QMbTQd4ReWkm4jGNMXpt2LWNop1KTmEx0mKRqxaGBps1ZLGJVvipi2p/CaDuvPYGjm8KZMEFjoiC3HXNwbk9JUUOdhlZZfquxM4c0X96ElohMjZGGrziGMEyLhZFTrrZBtXJzuKh5o2irlJp7KYOnNDs/tWBkYZqEOnywY61qjqAlVj5zlVlnW3PLtG7ywarWj6xqSKSZjGmDoWTFtVmPvlWWPqGJtT4lWY9+kolzTZdwd3hLYHGSb6+g4525hKp6yod1rpPHgZ87bFy2u1dewdScZo1vQE6OmiGajEg4alJjPZTdZ7dhIWNRTUOsV0NXsWl90J8XZHo5kaFKmldwHxKLxCDRTVDFpWpDgFZ1aYxzcjWIso2QSGqnZo/EPSt/h41Eup50RJKRXnBfoa9svBXGT0woRldGifGUkL1UjJaIT0M4XYxC53ZDRIGeb59Md3RsTjvMUmXRXa2LVchLF7i9qZsdfmQ3gsA/X2PKYodYg2VyjHB3UYmRO6dWiIHBPZM4rG87u75UhHEoWYvBvoQ5fieBmpaH7XQ8k6S2j403tT98i1qIWMZC+L1kwqV0va+AaZqpoWmDk8tawnWiq6GysEWQo1RjtUybbEdZJq80U5J1eS3Bbz9Av8zPjQ==
decoder.layers.0.block.read.k.bias 40 0.00114766 53YhXX8E63QSplcNkZB+gDmeXrc8ehqNuHXADpGt7g81ETtMZGT/Jw==
decoder.layers.0.block.read.v.weight 40x40 0.00214108 sq+HaKiOLVo3X2MytIeP26x8fdGhfG+HaYNPZ6c9kWaaTLx5WsFTZK9uZmuef4CzgIlpT7ZYwYfXkbR7bH3Ia6JHusDImoOcV6rMwIGVkUmAf75hYK+uRJ1gaZWsbLqwoTXcn3VxiU6NfpyXZbW1tTA2YtKtsn+5UKPEmo2Wl0uXTVSid0dburSfbmKVYXZ8e2+IRltfhqGghFWbjGGdX5E/i5uKhcZmioGcXlNehcOJpKWrpHKrRXuzsYt4kr6mmaFHjnNQQcGuMIVqO82ZnFc7pFK7v12rO3JUdX9stTxPtmVBq22Xj7BorInIrrZhfZW8iUW2ind9fT5Vy1Zxe4SWi3WYlXuNe5FafHWVU25goVWso1xJfj55zbOAZm6tnbZxPM6wrZJmc5SobHtueE5IunvIWGd+mXhQgExrsb9lszVHP05sa154nDa9Sop8wXFpXUuCc1R7b8Z/jo2dTzl+sXJZilRNlomkqFlWRZBlaG1+uJF9ZoFKp1iJnb2alHpArIONkJON07PIabSNalNVfGpvrcZPbHDHrY+Mt14+m5J5xJVdX25qc0Gl1zxix6jHUphQpcCLYECBZ2hbSKtisL85k8ltqZp7RJNnvFp6gopQRnyXarhNRkaDVWWqe1CnhaWPaFZ+NXJuioB5joWelHJ6nqpXiohFT8a2NuC5lZ91tE9HYzXWmVWpm4FQaIifk1BUlI8/g3dISZWgjIxFpnWFhWaMmHqbUXpca6+MmqBYP3m8w5qtjq2hXVx9X7eLRFSMZnCIV095cqa1xYqTuGaVRUpscLU7h4eljbR0nnzRNnNoRE1YUGOiQsFzooh4hLCQbi5wfzRniKZnvbVvTqZpd0hWmKCrL15oetVXeWSBKUfPoIdesKmwTWK6e1aQiUGAmWRenm2nxY9bUGujlKx2m2M3l21gQVdclIZmMny3qLpokKprTEx5equ0Tf+Ji5S3f9PMhl/KuT+JoJl6vntsUFVfjH+DaVZ2QzePdrBohk+TrCddpWlueJOBZ8SChplMMTl4P2k4UonHqla1c699RUiPhq3BfKY+VWyGxq27iD6YpLeNUmZajE6dTL9aaZ+8V4FswX1PWCpyWZErRmhZiDuhi5KQd6Wvjl5maHfUZrpzh3Ezw55lmovYsE5cm4qMc0TGiJBIlqTQgZystIiUU5IxU8TmjKylZ31nTH1XeF6QZ1tmf0+PVJo+r2t0j7ydRFvFX4S1V2SDeY+xubR+ZZa+tpadRNBOdZREhadRht5ZpZdLj5lTUG9isJ+gL5KrrT9Mb3OhVK9VaKlqbXOBvoenipNQ0qA1Skp+bqayrmyaWT2SbkSQhaC3ZMR3jHa+fKSZr1OVcl3WmoKsSaVGaWB2j1uy0ZCjjz6KV2RPulKTgWpoXEhgblGJllu/tkpvbWasgUtZjzl8Q3xNo7VqXWE1folpQ7eYsqtez1akh4leeLuNRpCZspa0w2JirZLHmGN53Jh7Yl1wPZuwXyyLgV9fbIuEzitZeCGMalWAwFhpqqp8eWMxikU7oJNvdEtWO35gk3VkcImqjpNpbnSkdW6vXEuxQW6/fpF8nlSvnmGEer5Tx0VRm0lwZ1ZPb75zZGJ1cY5BuGESbJiEdJdsmLNugCi3YPJJR3GTc3laaFlwlMh7flGcZrdltp2YprRUkMgsu0HVZDhXWJlIN314o4ZVROJRT1l1eckzWUB7VjaFcUNyR5hJjaXIVsGbvEySV1qYbpiqS0VHXZpfmbKQsZhSml97enWyiFRsPVVVv7BKnGyyu0u1Tk1kqZlOY5XHjJZKqq2OqH7FojbCppizaWxYr8OfVj1UYIxWSYVqv7/LdMZsgrkwjn+JkF57ezeUw5ydT2JKPFVZ2218cGh8fYxhlTSLrTVpPY5YxMOaNae4JjeNf4RZkKJkWLKCcVRVy7J+fZl/dm99qnxfu3llccOan7eDU1u8eKw8nICUnJG/jlegakCSspB2fdDZap+VpJBzkJWHgIODp7WJUha6QF+KOE1YbVJFi6Eun6BXx1iBr56Ev3w4mn44r7co141PuIattsxOYLa6RIlifGhiuEt5tkyojqxlW46SrYxDK5e6aS9Wt2bTjjTDup6rXlZ0f3+pp3ibV3Gvew==
decoder.layers.0.block.read.v.bias 40 0.0013439 x5GvgX+TiY1akKmO1zE6U1COogHNMYrCz4SnjjM/s5hmPQ90Z9lF1Q==
decoder.layers.0.block.read.o.weight 40x40 0.00209275 lXaIg7CGinx5sKSYmqCCvHyngkyGRo2iiqN9QK1ZhWOpSnc+h4WGc8O8o8F8S6VGuEttebyAnEhvmIZVcJGchX1gSJsra5LDkX1OkdimX2C60HmAa26QZcGHS4UieWWBY4rXg59dREOmyG5tc7aljqGLzFaIgGiMsEmlTjqQf7yHeUReSpVylHRSmT93tH2q0JuvkoFxZpiDl3V91r62RovTgWBXpaF4VI1Sl12bP6xhZb6vYza1altynJOnNXt1Y2FEsY2Ub1aWb5eQl3KXSHCAuoN2g5FjSrqzs0yNvrKuQJVQTIG5RFN+hLOGflWAnqtST5Rkllp8fbq+f71Ld3mEhLt2q6xWuGBhlamjdGuMlYWKi5K3kZBYS1ukmZisj5pNZZ9DPTumR7fGVEmApZCbHFBui1ZNZmyQYi2CiF16Pm5nn2ZmOWqCW22ZbViOhbWNdV4ydKdPf4xDokBnqVVRT1qjuml5lnNuo02Uh6WonXukn6+iWV1qsZGzZWXcjWiRIE5+j6WtvC52mN53t3+OS1KT0aJiiEtDeZBgTy6JXa+cm6CDqq1wcJKQkZGvlpdClziojpWEdHeiZ3NYcbpKmZaWkZ5vpGKJUFmQtVtuzmVdvYiKhGQyn25JapiSpFp7Ymp+ooGXmXJyc7iau3PAUl5NUJVgumWlwayirkdQvZdKfIlhXZxun4+jcpVjlUpgR4SfdWt0fIJUWItgXi5spGVbYr28bKRp0n+J0IllU1xdeGydwYtyj0ctqzu2gIKuio2NcYGzbHSPzVFaf262ZKZXw6XEgFeesbCZfoeCZH+bXWVHP2xhWq5Pob98oHdrZqSuYpatfzuBaXIZzo66nJywZ5ZPlV+0ZZ27msJQXn25kWhdiJ2Zg32FTYZGSYqht3mO8WAyZXiduph0UqVGf7lyoktUq3qLs4yCeripaD94gKSJxKuEYVKl23C5eX9boXehpmVcd0OCk5JltWV3WlI2QDqdjl5OnXtPQKaKabyKZXaYc3SZgEWOg6VpN5l1c049slBzi1a3kGXHwpSISJikTYxEbVaGgIy6qoh3dpxnuISvaEuMa4OkYm5Ecq92sGe3moSGtIeLmoGqkZZpb2SQSmyon3pUW6JOQ7+Jq5uWpp2rWrjAmLZEws6AXGNYcU581EpNabh2kWpAJoqKa6plqK2TbGmqpnpkRZxNXmA9u5l+X8yPUr/Jqlemk7p9YGBdUq41p7pPiyHPr3XCXmtEpaDFicxzlC9kSoKpcGq+yoyDdF2Zw7xme5W1Y0t8aoNoLDqGZWdxc050wKB0YYDHLVo+d1KXdo9mXWq3Tsw2pEydbY5EtYdeZo2my29do5Ghfqa+UUxITYG6lGKJRWp6PIKgul3Bj8uOa16XtYXKRK98QbdMqIyEjL6FdYw0WahAjaiVcnZ/iMbMhHuYYmuVWnqOpbWkcHOEkjdVLXWGgGhY/y69MZyex2Gvd5uYo44tZqw4LHeMcZXhZ7+GdbZEYWM1jzuRZphDgnKOgoowgc5qkkRKgVZ9cYRwjJpBu6Cha321lWdiUVx0jFd9knaDVn5uU0BhdU+HcKpwOHinSGS8lXi5S7BUgjhueLGQuj+vdZFKTpR2YsKRlG6kk1yEq8Frk6VqZIHGm07IfaHFnbP165GNlKV8V0E7b2SWlppqf0+WoFtiQa67daVcZKc4jKSaW3OWlWdqkHG5pU8wpl9qYKlfqcm6V2ioZpU5YJ9goZZCnp6ALXqmZGa9pKBDtGFeuqaYKXCsLo5RQ7qmhqs+g1ihsZuRhTNYaTBqfIBcVKiqdWnmjX+URzVfTIWPWWBAoYOgrmCQfvAPx1KNj6uWe7u9qYqFWKa7NoWgqrpTgHqcvHRts5Kor7+mSI1VnbWPpEyzXl6QlptVq1WXuHLBu1mQLlqOmJSbprlaX7WIvbSx05yyt7BXl2ZTfXRquJGxolN7Smh+2BzKRDfAkWx0kE2LZNE8dWE/dTOhnlaAhlZEsFmenDUygHlgnE1gnmU9K5tRW6SghJxtza3BlY2Lom+Ah2KXp4csaFJIYJ/Ii5ui3KhXnayfpFBjqrRurlmzlaA0Wkm2cLRvr7ifhaE/XlSaRs1TXUm7ZjGeRVmiw22Jx3E4U3s5bA==
decoder.layers.0.block.read.o.bias 40 0.00169811 ev+TaSiCucVNfCtdLl22mHOmNIK5g4W4T2iE3M410kEWPiGygrRywg==
decoder.layers.0.block.n3.weight 40 0.00869577 5O374+Xq+OP66Ov/8OHl/tzb3OLj2/jq4uTq4PXv7f/k8PDq6+Tq4w==
decoder.layers.0.block.n3.bias 40 0.000863456 g59guAZjhnurY4HefFGbZI3mourRqfN3x7lM2nPAZFmJT29omQF8NQ==
decoder.layers.0.block.think.0.weight 80x40 0.00323445 XHcdeGaLn5w6fobJkHZrkXFuiVWMXVtnepaaoGhzSlemaH6ljXapkLOOUIWDV4WEer93YYdvn5WTeGZQt1PRsZWmmGRkg0WTfGyLmmOvfXmDfWG2ckWnmqt9WY1ce5eMl5uVcWJVdZ2OjYR4Xlejo3OqmFBusFhKq3lzRWq/Zo6YU6tkyphvRmKHnoeduk2PZFRuTYdmkjF4obWJm4VvVHBquYqafoiuaHuLhIiEjthjnKd5kZ5LqaaKPX5ydHc1bXujYqV1dm22eVpkmUFZaoObVGyud6ZBqm2cpX6mv5GjcaWBf2ZLoltnrZulgKOomVaRf1eLqslKrmUivqeyoZtXUWOpf3l0yV1ZmJ6CkECSdqF9aaqkZq+fWmteXoCkkYVWqqpsd4VSeF6cb16Md3t3coRsipdalJNqeFymVXiklmN1tm5iZWtgdHhnpGNta4V3k4uIgVCMhHaRn6yQh3yCX7CVk3idX3Obm5K0bZiKSKA6WopyeItqdmhembG1YWx7h6ewVZiPepqYg66XenM0RrF9ep2rZ6GdyZs5moyMk6NrjYZik3KPWHaTfjh4aaxhlH2QapGLXStrZ5pgmmPDjbmYpIKwiIFrXZ6DV25leSxRYVhIP3ymqJaDg2mgcV+Bg1iiyH5kUl6bcW6oVViLjld4fFyAmpiToZqZvn1ESWmRSGTLa46SeZprTrdLWHaktqCOmoltcJSrYJtouER9jVGll74trp2TlIxpgnZjsIxWtoqiiJRrW4uhQ2iIooR0T2+ohoiBamV7SmaO2JJxYWOYhLioq52VXItseIx1o5WlRn1af2tfno10tYColY2Ag6RsVXZqvqbKRX99YXGCvYOFuWRmh2xnSsdgnFaTbma0TWw/nmujeG2fUH9YVJmmopWKVHewfmKSa5iKemhyf1WZjl+umKxjdGesf5h4oYyak7hKh12dbWJqkHB0hzxoTpKch5VVmnBQV6Omir5no5FzmI5xsnKllLWvUXqQdomstXeEhJRRVpR3lF96XGeCf1yGd52UlXKnasCvYoA6OI1sVrBeWI+ZfqN7i7R2jcZQe12npUxjkyCHrrabal17nraDlG+QVFGKXKxHU62/gJSEc6+wkXJzho+MMZxlmHOEQJiZS5tXwHd+WVNSlYibnpeHiINOlXGcilmWmKR6c4xJbp1rWp14Z8R5lH99uZtkh2p+kF+Xmm1QzVicmq+Ga0uKdW92xYuoe3umgHiOd41HSW6NWWeLj5yCm2J+lqGtbbqBnYN2pYBWc4t8fYergJN4V2ybkWBnoLGJSGGVn4Zqhk9xlKF6fnJQnItwkZFjsValenJ9qHWfbrSbnZCUh3ZpZkJ5dZOHmr2NU4+IToR1pWp+go60llVnqpZdekuvn6t2hlBogrtoRrhpWWZ0oVyJtmOQcnmPjayghoJCi2daiJ9eXGlsaWKSpE5YfKeBel6cj4dun5JEWF+Fm6lzjphqrH5ra8htZ118aWxNs3V6baZxfJWONotZi4xyZmCZa3/tq4h5WD2Cq4Bag4hlnY9hd2VTXEWPfl1CdqazYa63hotnqF6pb5OR2o9MqSmgJWFHjZGReo+reHRqo2W7tXdgdlt4pZ2Ui3Zejl6fknZmXoB2pnFJbXh5eWlgoYZvSa6Jk5p/gat2Zo+dZnaOkH5pulF6ko1YiXNtmJuxinWIbatqZoiSj5FMXm+VVKNYYpTGhpuYb1GDhalIcZVqTp6DV4aNToSZsXGbZKplpWSohYyWWYRQoV1omIayn5+mZ8SliJVZpnttlkCXgWqHe4Khe5ePkj6Harh5XLRtjV2GmnhUcX5sT5p6WKNkcmtdf1uAiK+Sb46ThHKsmpOQYqqcjZNvX3GEhGuSU2JKv6SCs2tIYFByZE2Ara5WZJ1ccYpm12ehTLOfZ6hwilamjIOulLcgmFhieVtbsaVwl15bpVykhJCIlIrTYW2wYKBjpJZ/g6WYk6OPeXOVfpF/m5BaakqIop9zgqBmpnSykWpjrXaNe7y0WX1Sc254fnF3yqBjh1eelG1SeqV4iYWQZpKNmkxqx6qiX0iImXhIsmxip7ukh4KZopZ5rHaOR8Awh2SCZ0qUdpxyiqWzVJNaVlmtZ2pvVaRsTXO3Y5WNf1u1jHlgm0+Ef4Clnm5wUrq4jGeylm1ShI+JlWZwskpXc4p2i2teiGKus4amcU1pXa+Ta627gGOIunuFZHRjmoFjOn6AgmqYvIyHYj+VrJCblVWwwJdZgJJ1UXdpPoODTFxkpV5cd1dKl5pJmnhrebqIh6KxZ2dXmHd6q4GTpm1elbadska6ZoGEqJ6UsnV+npZUqnh6VpByY2iaeYOlQ0Zyj7NXlrGSVpm7Y1d3nWqCbliMYZRWWE2Pb7J8hV20plmzYnR7nXZglIGupJx0hpbJkIOGWnNof16JWm60t1WNcm2IcHVyoq52kJtxqaOLvltfcHltT5+yHneBiXV0dGV3bpiAk1NwkHB0pVt2UH6wflFSZmegmZK1hLq0pJFVg4phj8dwWY2Om4OUr5JnbaF2WnyqdpJ/mqFdm3t2WoRkeKeZQmGzpnJHk6KmiHewhaJ7jYRSpXGjboJ+e2BrdE18fJFeg04rPIGurYBugLFusKCOs1GBhY5om3BYln2mjlOZWINegEutel85YGGPPeiUrZOOrINlmpmBs4dlb4hrTX2AaJd3WGI8b4tZYGWJZ1xaMrCuc32kooBlsZdMdoODp5FuZU5VoaaldGdfjrBli42enEx3sXCWWYV1cKKBVmKbdWCCRJNukIN0n5qDialJvpZxh7l9lYqdgmQ5cZ9hg5tdYVVmTnGTgH6sb52mcpZ7m12gYZlyqWFdoWpfhmino2pZeFmmb35bWYFYgXNcZZiS0ouhXLmZXaV7WnZijKpfbE98TGh/d4hSYaVrWbJkcpuJkXBFVEih1ml/hpGTm0UxqIZVlGtdZ32GhaF6jJV7u4Csramul8qjgE9lflJuoXdqU86j5aSLqX01h4Ool6ebln5MZkSBSY2MoK6nd36ngHiSa0hrUoO5XX+JbntpYbmZo3U3gqx/loTifoZEZbCXZ4q7Rmucn1FDg65lroVphJqGopBQdpGRk3tvqYSnfn7Otod4blKbsIY1aIhkdHNxj1euZJtpjZ6iQSiFc2miYb3Bhpl9Y1lyTZVWYMJ9cXygmIvAhlE9XGZEiVCWXpluY4pTnF6LT0xsVIyDUX6AV4x2pE20Ynxni560b4a+mZq3gmZQfXaKRXFtWYVfdGtynnC0bm1qq16KWIJxRl0oRm71bmx5pKZyoqlYX6WAW66ScVaqT3lnlW07gFldZ1tmeUNkvJJMVGS2WJJjaKZ+pol+k5lhgXWQgUJweYN9aoVsbKJgpop5cIJxiKFNnV+WkFNwR6mHTFRkXIl6lY+egFVkUmODa2ygdrFXiIqWYWdZVliVRHBoendUdYReLlV9aJprabi8hqEznVuJXqhpfpCeYp5wjHKPR52agpB9V22USHWTXn+WdlmRdz+ne7WEol1JSrFNeX1sVo+QOo9imHiuYWWUjY15mIKVgVJ0fpxuaGGXiZmSk3GCkXp7p4WTqpJzi6iUb2imkJefe02XbHStqnpmaKNoe5K1aIOwV2aqozOgn1h+SLo9UHWUbHJteHOHwIRta3mbj41wbJRYg6VrjnG0Y5KcXF9CQo+VfaCHm46vqIBrpVyDWXuKfniDS1tbwWCLl7KKTHJTcnxkfKhSmXFQfJhuq0FrZJJyiXWhiFaom2R/WpJNd2mUW3hiknpjhZa6gHyBPXWqgLttlItrpo+CeXNrirdEdqJYmMWrgYKozE+fWmFikIiTumaXv4CefHyaXmlsnp50eFFuqKi+ZHFrn2iRfZWrvr9bdIZwjJtCp2SUjb6kg6KhN5SjpnVQanVdrI5kboNfeXyjlpGpk5Vpp16ZjH5ZkK97l4aOhV5LlGFnT4y6kWVobHJ/T8VfbUqqjYVyg2zGom+cbnBeqJhnPGJWXpFDfpSTU35ji16Pm5NjdaSIZUKRjXd9jbhkO5+HY3PEpIJsK2Gvh1+TZFydcaqKw21znZWErG9NiZJao3mWmIZSr55UoUavfEqjf2hwmVBrh5ORfHCscXifgJmGTFLAbJ6hcqNngJqfd0Ggd3dmgZOCgasBh4W2j6ghxFTne2h9q5KVfE+jk2F3jn6AkcKfRUCBjmnUX4i3l4JgrWamYU+MXHlmX2OAXcRgqp1keWlcgFdFVnhhgnNydniLYnyJgaY=
decoder.layers.0.block.think.0.bias 80 0.00178735 Xztnb8O5D16gL0YfRHxPWJIyb2IprnLKloN6LgFWbEZWZTlBdnAnd6O7TcONHoqIGlJ9Y6d4ZQd+kJG2fIpkaSx+JBdko11VGR5Au5OG1EA=
decoder.layers.0.block.think.2.weight 40x80 0.00247045 a4earY1yrV6Bc4WxYWSpepq0qr16ipKfcGJMZXeSgohWd6VRj5auZYdkaGpZgrl9hZ1IdG6bTi+jiH5LZ4ZcT1mymXlghYOJcJ99nal7c3JJfIB4n5K/o397v3iApXVulpiZizlpc6p4rZiaZl2kpM6DnZGEcY1YZ9Cvqp69dq90mcWcapClqk1pftJyZIyKcudxpHNnrLedvJR2TWxbZV5ljWyngnd5an1md6V2cI5klKt/xnVeYnCTfnJHTZNkjYGbXI6Xjmx5WZKjY3yKZIFOnGtATWqsgVNCiJChbG2vlXhjoaVpfJV8h6NsYVGs9DddpJdvkW2VZYGCi5fJX5JKs52YwWODiaeQbZlLZptMjKKMiY2doZa5Wl2cjIZ3cKefkGZWh325sIZurYGTV49ZipqLlVl4d39/napUlYeVpU+Df4SiZmClY65hWlGCbZKuaJGmaV6apYpojmqeaZWJbHylk5idwGdrbb5kf3GQq4KkYXJjl4XatUeYPHuZgKaJu6tUWmCWXH6Hgk59V1B2cKWJaLmLaXx0jrmQf1V2mk1OlE+noIagtn4Iy4idi2+Vd211aFFwnIBloEhZgpqbtZVhYVFwmzZafl+EpoyeiJBrpYyjcoicg51ymFupoJ9jlIdounBgn5mZYtGimXB/xmiMZoZsbXVxjpWHeoSqUapp052FVW9/n3pOb7GeUrFgWViHfYNxuW6EiZJgrng3kmM/ZX6sxo2uWnmN2GtqZ6WFQWJjiFyDdZrajZKBgYdVu0Yrb2Zyjn+IhK1upnt1dptNk29ydpu5q2yUdsGThIOfc19dqcaMr29QypmKSHRhfG2i27Z0Xm1ugD2LTEJToKxTgHKSdWdzXpGXlFN6WGx3d3hdXqGdblyglW93mqRtiDJoeHlYG6O/kWplioN+hZt/jJU6xY7DI2aVvUEsSlxXgXCmkEyGXzFwhiFknmictYFjW5N2l15TabpWbWWEV1O7cHpjcY6jWnFYjYGNooOmeXKer7lDOINeXk1Uj2OYhcyPdJdqwW+JXzt4Z92UmXhhvXmMYVqJa6eeTau1rnZyrKOiuJNcpcV8WFyUlqZ7UUq4r3iIb62PPJdomniocHGldY8xWnt0e5SrbkKbu2eXvmpWjox/K2VqrqVsjp9ZYpGmd1NlfXW1p3TXfYlLhIBORJ1BeGW8t4oeT69MbJ+YVpx1onaPtouFnn9zpoqAa4pvYZFzi9aosolEhXCGSX+7mm6TkpRlXHJReZ9sQlidjHp/gJWIf0qdeNtiSW2fTXWdXm6hvlx6L3ZheGmkpIqMo3Jhg5NMSbePfHpjhJWaP4BTp5RFjJxzrXxSeVpxRkKDq1t6mHskmpR/YoiaWZ+XSG5JZXJ/nH57ZVObbI5MmWibbXRfRTVuiLR6uF6ShbRDlJSaalR8lVyNnnxrUyeoinCUmMNjhmWgqmxXbYdVj5N3PYdlhJ5zlVV3lXSYT1uWbJtnbqBTYnpeRnKDkmGbrJhLe6pwknWWtqSPgYdzcnd1YGmRcJGzrKKvbEldj3qRZHc9ZLqSpWiCY2Fbd6RObH1ooKlchFGveH1vTKtdh4dbjqhyiXhAsHa1YbSlNbaCp5Z+ZWR0WHZ6mVpbo2uhmYiLeJWQsnWMiJdPcYWDwWSYkFJ3d3BqYXFnZV6Kj4d6SmhPhX94cVdTmKWji2BknWV7a4m/foh4fKZ6dlWNdlKBaI2qXjx1g6qcTH9zlU9aZ2NRnqFyqUljb3FahaJ4fWKglk9bZI2ScJRzYF1sXE+symyzb3R6aGtamJ55mHyCcF1DZFN8nWcppozBbJ6Cp4t0eKCcu1m3gbqhvp19cIOHj4tmQo+ViZhZf296rpSUlFGNnHayg6ikfYTHgltok66Mmcqnm1RaPZpQW39kVURipI9bfm5ceaBri1dgbptCoYl4pG3BfK9hhY90l7KGmpnIblawnVdtjJWRrpt+drhPpnu+o0xfZaVlbZlGp11/g4ahSkWEaGOEtIOdv5G3cDOvrZ2MTItEnWq5gnl0gE6joHJyi79Ng3l/T3Bob2lOlFp4XGuNq4F8bqaJl3VnlpZoSKO7joyZkWKHuLBRr4uSKEsjgKBHT4x/ejU1dTyBwpbZZ4ZPUbjBgoVnW3RcY3d2dMRVP7F7ZKBScNVliaKQY452aXKLoZlPppiFYeZrcHtvZKG5alSmhUiLp2VQhmGnb5WYbHdilWGNlLCGg4uEUIB6rE6dUHpZxTREnJlyZB6QccpsPKSMXUp3ZC9liXJBkYdalsyeZ0pgiX+qimGEiKKIaWZdqnt1U4yveZSdt5GgpaROsZhSO6NvgqhJiH6eZ1ObYI1KkY6ZeWRxjo4uVKZ5q4xxQa6mZXKBfIGnboCJgpGLqLlrl0prZqZpc/ttpHxVeXNxeYWSuJ5on36hes51g2mozo1x0Jh/im6HnVOHLWayjKynnlmGmKiQiWOkqolWZIpPY26FjT23uHN1o4BvrHRVtoOjdYiWM1p1kZKFgH1Cc3Rzcnx0asKioHmIkGNLs4SMrZxij0Bwna5aeXNuVnBek3pyU1d9W4J/fFh4WH9al2B5j7FeVHCSbLCuonmGelo3iJZ9WGmNfWZ+XZyqlY2HWk58nXenemGhiXI6R5qwl5adi8WsjHxrgqyfpLmFknF1Tn5Jp8qFibjMyJh4gIbNk0m9cWmIfsV7lslrjp2pXnOAjIugf0+TdYVYjGJ+c5V0hY1qeKici3GaZG1wiJdue63AVpGejsJtmn+Ljn2hVJiDk3F8Xotwil9ro6Z9O12nkXi9n6ZIQqhyk5BwWJSdV3l+rqWQrnqCdXGEg3ONYFqbW6ufe3yZmZBzTWGwfZVfTIhvnpagUrpsomWFZl+XophjX4uNl79md4tOioOakI1oZW9rNIqFeoaVyqTFi3GUiaNmdI6OeK5no46SbnpwR3aIkXreaWFiiVCTOa54aWGtiniucF2htLKGXnuEg0uYH3yAo7mHdXVavqqLnmNQk5LCcLppYGVmnrKJd4mIVHFyfImHrYJUo5FVpo6AYExwo6GYlIV+mY+bgVd5QYWJeXK5ZoOUjlJtWoBkk4WpfL1CbaeYjb6MeoeFToCEuXEdkqpzblJzyV5oqmWjfX6MyXCKgoaeW3KMoZiCTG+khIGfhZBDmLSLfl5taWeQpotngZ2CZJOavKRoOV1tepWAYNB9gWSniKFij4FnR2ybj5JXm5d7ap9vcZeBaWmtkGsBk4qCVXJugpuEm3hxyXGLnGq6mpWkerWafoJQQa68io56aqyRp16oe359k7qDo5VmmXWtr4NAToo3nI+Bn35MVsGYYIOviHiLZnula39UnYagZzx/ittrd9uziUyBXX66XWmxklaQcnejuZlkh2q77Y9zYE2jWZlwUWJlV0uzWXGzn4K1f1FvpYWrZ2l6ileKjGKBmV69d4SflntVdHahul5mglaoWoKfk2+pYoOdeYNjbH88Zmp8gmGZYJueb5OndmWqaWJcgqaWsZtEcXSoVZOZf05Mr3ibpZKelUigwDqGalhZuV9+hHhRrHypq2+TiG+kTGNFlGaEbKE6ca55mEpSWo9gnZ1Vm8mFoYZVfI+lqGaPQYO8bGVEbZSRj7CSdKCEjFNfbWGRoJSemJhHo6KDTHBnhmxznl9mYF5MXzmQcWZyfopVhk+Bk0B/TnabY4WSf5uYl5dGZpOqap9YUT9ivHizlIeygjyUmVl6gZWbrml9sXB5cq21lHdqY4R1f5R7rJSqr3SPvYOTd6xrW5aBd513gYGEWGxao3aFf3dlolg2dKVuiINkVFaGgINUj3SAiWyOn1KSnKx4ro+CWIZBSIuRpVdPrZ1+iludkW5xf7qRbHV+nXeFeXtSkrBwpcBrgmdJRW2NnpF2YolXkqm3bG8yW3V0bUMdmrWViIChpltxcU2+T7abspOWRpWGO1E8m6Sl0mx2lo9FfnuDfmSshJZvsLCaz8PCpqy8Yr+Zp2x7eExZuUSPraxlZ2tzaIpkXMSChZhGXGFDi+Vek2ykhKNtc22HjJlucHRxP3xwaK+EUI1vko9tr5uOm4eKcGeydZq1SYKMjHBslq+7rc+AeK2pibeVdmCIZpuftbJYVKCpY5B5u51qetZtbU6BeGDBnXF8lHuQTXRtbY6XYrt5YoZMcXt9iYWOopA3gZaOX5RQs0Z1ln18nmWNaoKhTpGCrY1swpGMrGWgq3q0XqOobKFfYGJkbMx+tYx+oYCeeluKgp4+W7aPhoN4iqGXimA=
decoder.layers.0.block.think.2.bias 40 0.000908549 gV5n4XFjQKuCB/8mSMyuDnOy1stfzaq8jZ57mUly8FBvhaxtuNjSgw==
decoder.layers.0.n4.weight 40 0.00891136 3uXU1dPdyvHV7ePM0uje/9HxyNzD58bS0sLN59fp2ODV3N/g5Ofc8g==
decoder.layers.0.n4.bias 40 0.000976769 lUQ+b//HSoGFkcPLk6RymH2alXVGo0tCP8tzv61FU5GGk+F8W6hkOg==
decoder.layers.0.n5.weight 40 0.0100645 5srozN7e/9P1zuDt2tjO9NzN0tng0vPT2+X32+jY5Pba3L/k0+HZ0w==
decoder.layers.0.n5.bias 40 0.000803665 fWAqZ3+fjKWC2l7nl07UXVyRZ5CzbpSalIkGmXSOKE9p7f9qUYJ1XQ==
decoder.layers.0.back.q.weight 40x40 0.00456122 cXqGgaiJTIl5X36NgJWU2HqMeop6juZQi1WAk2yYnK2QrHqYeYmLdllznI2Hd8hwEXhYZWhsftaXjZOBoIBPbYy+fIOLk3JsjI13jIpvZH9BY3d3qJPch5N4il2CooRDlI2Bh2p4w4NyaaiGi3d8mGlweXF8fHaBkptWiWmhk36cmnGde4N/NGt5fH2WhsZ2gI+eUF1/j6STbHVVbHGFc6iEfHaah6WJqIBjWGaApHt3jYKHnY+dbmCIq4V6f4h4Y555dHqQf49jiXd2uXRkk5effYuOdpOIdKeFiY6HJWV7ZG54m2ugcJ96bXhyjnuHeY/AXn2Yx4GrZI9epHFxbKxnlIdijKBrimFYa6l5doybeY23dnR1gZBwjm57Wpx9cpaLkX5yiY1/fJeMk3HejHx9M3NbdLKHbXCFXlN6nnpkiXtkeJIha0l5i79/j47/kY+FaYp1T49zkW2DkIRoYX+ig4Rpf4Z/jIFth1hjyJFXdoumgY6HaqtucolUfIB3aaFyhUhonWC2g5JwgoB8fkq0lHiPdZ6Kc2yAb6SGfHh7gH2JhnxChGGZQY50Y351mpWoZY16aW1rjLGOjGlIWqt6ljeVgWy7Wop+bpZ1roFxqsadlJBsj3ReeKZehH+IqGLKl2ZWQoixgYdRc1ydo7KEfneHkL+ffYCHeaJ3r7J6eoaxkZeBdWqbkJB1iNdxbXaBlXOWbraIYm+HrJyneqKSxlt/lo6hc6F+fmtxmYmMf4NwjatLfMuBiohyimpVk3eTiXhz03Z7jWNxYY+ToGB1dWdtfGaGfH9/b3tSdICEfH92epGJaql+rXeCg1BrnXfLiaZ6kXNLuniDmpRudJqSvGR7f1qNV4F1Z4SFedCGoX2SXo2vV1Z2onpNaJuXbI5nbYaQp3uai3OGg3SwhICpp3+Xk42kmY1oepdu0niXdzCPWX5wlIh6ZIl7jIORWYiAcIiInqBZeJbDmmyciKJ9gWduhdOKdJLFeoiOipZEe39mhniDhHx+gmWgi2iBcWt2r2KVZZ1hlJJ6l475kpqSOXlSXmaNX5yeZqV9d3t2hIl8co+JjYqRiINZXl9raIZ6flRvi4pVYk98gIdlnm9KjXGEZG6EdIqMjEaemlhceGmDmWyImoRibWeOm3yTdX+pclmYfV2UbJ6NnKSRirJ+b29idnOmsX2ijFhxcVdij3aJg3GMeX56e06mrFafaIaIasCFkmejdH5jjVt4i5SnjqRUmoZWm2S8gHJUiGxXh5+7TnN1gEJlemCZoIqPgoZMbZNhfJlzd46kfZyHeYVjoHhgh42jq3lmnYt9enzZZ4ZCjaN1hqaKlZKEkaVwdqGLZ46LcXd9yJeIh4VgdKnKhIyem1NujIlalZ6RaY2Nj2FamYRmUUOLjYGnaK6VoKBtolRmmWZLfHdgcneOgnNxf2Jzo4ychpKUe4JzqVeVeIKfqnydjYR0lpBki9KRlVyDcKWEZ7BbxW6cooednH58jneaZYyXr29scpWTf1ZzW46VVYNQel1bm2mMiIQ5hVtvcpJngpBilq5ekpqQdHKZVUV1rFCeaYSngHJxd3yElVRagHN0apR1lIOejatxhn2IcZVwao24dHxtdpBijYl1k3Whi5VkoodagmuCmK2hZGl/kXN5cJaWWJKBgoCFt4uLmoeYeEmDeX6GmH9fdolgUHB/iYNFjI56fIBkfIxsd0OEjHyccW9tp7KSdY6RnIp+kIt/onyNf2B5T5R0oZViknR2hIdue32DkF5kuGk7ZGugV3yJhI6LaWx0mKVxeWM3iU6mg5Rib3eGY5p4hHV6gXF3kFhxi3huoF6Ag26UiHt7fYhHiYNzK3BRdmVZg2mOgnqEbqF5doN2YG+/ghxycp6emorafXuOiXh+Nop6oHiAiZB1QYiEbJZrcXVdYJWViop0enW1gGlWk3aEUYugb4toboSGaIi0dYByhZ5WbIh0gGOSlH6PtoCEfIZ8OoRdQpJ+cK+RiIyAoHWScXuPNY1JkHhfkYePgXdvkI+HcG2CdnKOk8KSemCKfnUknmeEbYRwp36FoEicVnBzl3SPU2VncoSbXIiIe2+RmXh1hHlfl5t+Nod4gZpfi5KFd5JFh0uTaX+FrolHnoiSfw==
decoder.layers.0.back.q.bias 40 0.00151364 RWZoAduJiHJMqZ6UQoVMqjyQIlZbMokdfuK4nkcz6TlqvUSVLWeqKw==
decoder.layers.0.back.k.weight 40x40 0.00393757 aXG+jI99KnRMUXNriZKSpIF9hXOHVMJfpFh1kzeGlZuRuXKgnFt5aWBaj5qMfb1wE5NblWdXZ8CIc4JtlIVsbpalhmiQlGdIa2B4SnZqZpsUbox6uX/3nrpvXyhyknJRgZV+g32Vo4GBXbCBn3hXmWGWXY12l1KGipdYpHeNl2+3fFZYmo5/OGOai3KzZ75kaXGyYGRlbs6aaoh2k3+OiK2ZoGOga5h3qZJ7RFx7rnlrhmp+hoWCXISfo5JqenpvWaVvRo5Ygo1joV13mnhclZ51csR9V4qCiJ6OlKRuUXaaf1d1u3mqYZp/W3dSkGOBVJnSaH19vHOUiX1OlHZuapZllG5oeG1Kh2daWKpmhmiMVo64aZRjjHht01t3UrlyeJ6SaY+FkZFbZ7iamXOPgIF3XpAgcri0gG6CfkV3fXONlltQbsEBggJ7pOFnZJyrip2ZeoRro39rjHV4inaLV4+spHFhlZ1/j5lbe3BX3pVQjYCecJGLXGeScp1Wb5SabpeFakxbspetjZZZd3BlpES4hIOIjKGIhkeTN6GKbIuMa4lxjGpZfEuHLaBmcnVnhMGeVGucaGltjrmMpVA/YYmEoTmibn6ZZXtpl4BwnX11qdOSnoUyoYtBe35eeWl3hoGtsV9dJIaSgZlEhHWmqKyIgn1hm6WWm5mFa6Z2ftWaeIOHlY2cY2SfdnplVdh3Um2WjGSjXrWWZlp9pJ6Ih6mus1Ouh5S+fKVsUnWDdJyLdWKclrcyWpOBj5Vhj3RWqoS1enOcrIKMmlZ9YIaRtoZ4cGt1YWF+f3SNZG1ehJWunoWJc5mhjJqVtW6FZEdSoH7af8JgfIVXxm6UsJ5ribqhlEhvj0yRWJaPSYyZUtWBkXOdNJavam96o49GWJmogG1kbYC7dpGdlXBqj3GieG/Nt3qAf52OdYxCfaZkwYeYbBuVZ5xitY99YZFwioJsYYJogHqKk5RPfaG/hWCYaIuJkG+FkqqJV5e8foigi6tYi5B4cl2He3V4QXPFjFKfgVZ2qnuabat4loeBb37HlLecO3snd2e1gK6WbZGZfox4eWSXupOOi2a7cmmkprOSb4KJgpOAdZBudn2TlnGRbV9Se6SDc259XqGWZ56KYn+rsoCjXX9UVYydhoiTcpd4SpyRqVubsmBqYIV8fXydXoxcdnmMs4FRQpB6YZ5dkszDWntzbox8n1k/X1+pYHeViolyeJ12c5ptgFaXoX54x6uflnu4dmhAe5xqbniHolSUdFJpiF91jnO1ZKxrnlt/cpSwfo2KiqBPbYWIQ5qnuqKhjIynaqFUbW2gWY16ZL1Vu4l3goB5hoV5Z5R2fkCBM6rEm2hhZ8iBiV+fcnGCh5GNe4x4RIthko6Jej0/f3RAcJO5saFsgI9sUF50jHlYhp+Ag213gnatfmm4fJB7qq1CZXxKZYBud22PamKVeHhShXwpqzmDlLeJlW+pc2dmZ4yTt6OlgYSwimiebXo+mmuLXIylX3ZrWqWO111qcl6MempWZn+DXYqebXx9dYlmfZ+CmreIe5h/fWmEbm6aaaCmoaprgKRfjp6ribRvakymkaB8aIdvNWekaXtsmmaIn3FZY5GKSYqTem9bfrdsdm6NflrJjKF5mYxUeIpxn6Ojf3q3jGaZdaVghqGEg3WFxHqBf5Fmgjpsgp17hZlokZZzKH2JmIMoX7h8hm1bel18eyyGYJGeeWGRrLSknIiDeZiOlY6XmndomDdvZ4ODmppwjqF6Z5pzfJF9p2dcxXk0VF2ucHmMm4CJhWpgjpWBfFUQlk5ykLtdaX6rkYZscHd0o2dqqmZtpIKYglN8ippslnKIc4WDc29+KYFSgEE4kHlsgmF7bJR2hnmecFvSWA19jYqWdIbwYobArmyAUoyHmlqDlH1IOoB5Z4hnUWNZYH2ShoOLc3S9aF1PoHeUSZumdYl6dGSEi4KebJN4eaNybphdhlqTd3Vpxm1jhpJ4OmdNQneKg8ecZ5dgo2VwkZVoNY5Ek2VwlHCPfI2Fa3qRhZlmZ3WBrdmDlnWZh5dEjIFalqGSiH2Tk1qYOlJJuZKVUZNvbIeJa4J5gn+kuX/FcGdrrpl+ap5wiYZYeGugeYwymymfX5d4mYmQrImCdQ==
decoder.layers.0.back.k.bias 40 0.00118332 e0FGClyVbZI+YR02SNm9Qg6Snw4fCYjr/1dFNzsLHnlykOAxZiT7Wg==
decoder.layers.0.back.v.weight 40x40 0.00233387 eJrOlIlUhESrgcS3hbuUhXvLcG50rFtPWk5jjkxbtXCzPG+GoF1vRVCYX8zQrV18qbtcpyyUXt+/q6Gli3VIgjlwR62JaWeWpWddUXVNl3KXfsbNn3NLUG6Xtp1ujY9tr0pObnBshEFeNUp5fHdGlMiWQMNbZ6DCdF2FfmSqfoBwW5xvhaV8HFdScBt1M8KSuPRi2Lq8Ybw1b5yLnaF4XXmBqzkuma+bZ4mhZJqcs6CgU4tumVHEfIdshYJUcUGEb8aEu4hknmSTapFjYmeYtVmDwjt9eT5xT2C1HKhhbG9vkbifsEKCxEbQqq2ibZZQtXq4cmd5nmvDq4tQeIV2HC+BqINmaVKsoGueuXeyjNdQbanOkk0+n4/MmHtElIeFqkKiuieuRZcJZZu4jEyzf7O4hcijYLRxHFebbmDsdHhIXJqipm1UQWRtn0WNsFrBo2qDl4iklYZfW5BWh7heO6egrGo0m3V2e0GSjsh4SY5/Y1aHsIKW0HOEkYF6p49dij9gMmturCFwlJJmd1zLnJl/OoS4lWFNh2VRW5OoQsmOoIVRV69TdHsuhDxQg219SKtbx3UkbLUynT+EdK+4hbWgb8VQHGV7JIjReTmT8+qNmFBRvZKdwk+CZLxJcjIaqk5zX5uilaJiXXtTEWiZvWCWYI2MNcV6f110sWWZc1RfbaQ+VopLcVtBZp9aV4/enD6yWqh+sHbhcWpRW1aEUJh0aGVcaWlSZFSTvXNGoJm+trZWf0y9xGw4q129uU6co1GXXnk5InK1YYRZNbAze3V3Vl1jNNvimHfDX0OKMLyWRzSDplduN0ppkFtcSLph07x7t7Swmo+dtGk9fnY3gm+Pl9J4rIdfiK2wemxNlVlQpnOsTJjMK4GNWCJQl3ShxnJ4rne6dYZ/oXJnWHlUmsqyVrNUYr+rpELGsHKl03gyg02KgtWiXW6UQ1NxYrmTx1CwYaw4xqNNsIFoYLB3l5izoEWloE1XXh3IW2pVh66UXH5zmUbE5nRbquNtl6GBLHfRWU2ubNjJjoN1qb5vkG49rymMwoJinMivwKojanHwd2eojTpBhZB0jIV9e25iMSDBrVp+rZ9951xuSbjCt5oPZE24wkKVR5VLpJaCmVkxPjpRh7CVvGVnYWyWb0amgy5oVoAkY3Ve8XSIhnmuhm90IX2vz6pabICHfWx5lZ1Ql2c8u21brs6fhYe+iIpZeN2sfGxugFAlmHnAoDt7U6iSbrZmf+TUfGODoXSrPpyetXc0pTmkarGVtFZql4accmFCaIzbxos7nsKDhN9Hw11ZnAvafUR5pnZ0p2eCJntmmZl7f2fLioKlk7mQdniWxHqW2HZohLJSvK58QK+QlnpoQna2ychYWUldl31/XWpTV2qPjmy0XFt4jpFVx1JeNoFvP9F1fGi+UbjCUHhbZ5rFd46RoJuVKWCYap6YnVwzZ26wl3+NqGedlFJVb2Cgiboyk0J/RqFJRV6je4hdcn/Kqnii8rClOGmGtYVhfj9mtVUWjzZjt3VKqYdGLC81vKxuo0XTr69lYrhorrazhkqGW3WFpGSvVpSNb3e8lG1jf4Kfe3iDa2+7doF+jFG3wW6VVVleuZm3lK9Hd5KtXHBAbVRSVbaAs8uAibuPjpqay5KnbYaoltSwvUoialR9eV1mfkCrXUp0y22UX2xvlWybTItXqTx2bFlbQ7PFkJCTi1ycdX+2lJixl4KGna8BRc99t4ZaWMeEapulscd2JHShzWY9pWi70sKxgE2Gxmu9ezMseGCsVnSdj4GcVkKJrNq0ibl9x3U4n3SXpZVHaKGTnGE2gWqksWlVSJvMqNJnVGp1iUJkr73CgZ9+iXgleyOBY3OSJ69uX5hdqmSXXVRPhs60Oams2S2vTqa1Q0l7WpqVZlJif4F4RHeRIK2ERirNiWF/fFCdX16Vnnmxv4xdmHmjhy2Jf363hY8yh9aBbXKNZCGJeu1rZJIxvVeRY1CPeyuluFllZIZ9S0JXT5XZocWfsaF3VkGqgp9kNWY2eluPZ1qLlk5WqmmYKaR+XFGFT39vwWOcGZahpGM28Kxyg61PK2yDxoqjjVV/gnqCeWBfXnmacHnCaaWFl5eGn9+pl6HNvQxsW0qWaN51Tg==
decoder.layers.0.back.v.bias 40 0.00129284 08Y3Lvo0laYa299oyhCNd2+yQngZwZ3HurPsYkeSP7n/X82TxXZeJQ==
decoder.layers.0.back.o.weight 40x40 0.00259733 UrKBW0ZWXlawsZlhUoV9YF52pqWKbnioAa5bhjaAWYZXX21isS1vPj+ySj9obEJ0bL1LimOaVjKMTdewW4OKfVh/joZXcUKAX0SIuoRvizliiU93fHenvVibYrigR0aMenyDvaB32kZ4j7JDgVtReau2WJWXqlVhqJprm629Q5FYj2dVgXx4rkeAM3pTXnK2g4KFZq5ru2NqxIOGfqupbpl7X0Nvep6RcoGDi2GTq3+LmW99omKAQk+mZFOsSz97ZX94b2ZfWl2vcXKSg747kJeqcEWIbIKaZjFSdkXMfJZieFuKb52AV3GVoYqmiH9/lU+Yk4i5nTlLvqsxdq2gpYqRmJlMYZtguI5ndFVGR19pSWBSMYVSgW+En0aeWIs/l5qUgpdyq2FKlMLOhZBXlnRuNGw1b2hVO4B3lI6HflKyVWVzfIZMT5xfvm6UcbBfS5PlvpVVpIU3dk5hbXaAXlMpU59rZKCLgLXdppecSoh7rZBBLZPKUHp5g1WvdUtjXZioeVlhiyhkg12xcHanWlimuGGeh0djnoSxX4lQuLJ9TqBaY6F/ibKHt2ZuqISXGoSZXZs5bXVUn1izhHmGm4VcSnydZ57NWqxAfWezi2yjbniVbYmYrVrcsFpblFjGbqpkWp2xSX6ayXmhik+kaEpO3oyDi2qTXZk6hYY9iUCFjj2UeX9pTrR1wB6UUZE4U7eOZHy9pVCHsbuNu21pY0WpZYeHcYp5mpFJqJyBaEJoYG2Pc69TXsScloaVQUWUfJajco6wkZaoV3pneKioaoOxfG6hf1xzpZODgF8xqrV5ca1qeWKQrVeHj0pFiqC+QHt2cTl0mI2wfHFRaI+qTE8+cJJ+aJavLXlS0bteT8Weim1FRda9f7OugXarbpeznrvCXGe1SZ5kjJ9nZ2KmXK1vr6JIeYdLfYmnw4VJLpt7tHt3gpGOkERRcqG0hJ8/d5xhPW1FUKJnX1CKiV2YW4xYlpzQlqN2I8l4kIJ3p0RbiE+zaWKQe5N5nHxSZml6ypGtaEuAa6JkVr6WZTZ0a1F4cWZNiXBxg2SopYlmn3Ftb122nJayektSq62URyxGWquVdpuuopeWZnuopq2KkZihjpeJt6qeeqpXeluXe5pra5Cuea9ft1OAWXBda3pwvb2BmD2Nnm2QrV15gr+kmIJxpG5zfH82wbF7dpNsiFxep6u1kFRxul+tdnRRe6lstWRhrnCEma+lqrghJYdWYmWTYjailqCzUoWLhX53UXJGnYhNfUzBZqB7bn2mPblHl52G2cmsrXJNRIPGq5mTlYe3SptoZ5lTwXCTXdaNf7N+r8Ntfb9UyGxHW6h3nodDbXFsoZe3dL5bo4t/qp+eR81VaZeAarF6RKSgdmidf7erlcaOunRnNr67kGd5VYxWxpKpVIqFPWSwUVlPjWx9spuAiE6Cd3VNsGw32rGwrqRSaFPUj3s8vabmKWZGkaSAyUyeXeKde6bYxcFIRbkc1WXIuX1wPX+caK9sFXywnFGFcou80ZicY1etSZgjfIdbNyxetJNYnmJsoJ2Ca55tarx4Q3JoYoK+QCCfb4mWgJF6lFeZrXXQXIPKd6GIkYqIYb2CdrpkbX+Niracs7NnOlHApHeqaZBAbrxLgq9rV4ymkklmhXmwP2haYX6KkpdUa6qgp4GWn3RMy1yHd7h3nWdyWHJqaG1zuV5ZXjORRqaNjXrpfqLT13twdL5xX3u2ZZ9ZJ1S/kK+zj7ZndXlnutjiw2ZXn3aRW32Mi4hHdppyaXC0R3qJbL6AiEekaFassYGSo8BVd2u3l1uNW7Rrd6ZVfLh5iKXToCKTzIxwkY1xgFg6Sq19XdGMsq2fpIuzZWF9Q1zWY4w/WlvLOMCEwD0ZNZ9mR1udeHscRLGunnK7rp6VlpFodHR0jmNXwCzMVmab3HmBZphnnVDZUrk8W3ZwaMyQQLqgqZhklYxaoKKCZ2mFR3thoomge4uKknuBU4pyf57BaEd1vndVmYV2LGF7mISykkqOmH6aZYA5hImnqad/PF9jom6MvFptcpdRlaCdWqB4n4RKnnpydbQ3e4dAfqVSg05poGpwbGJnVYSQnIBZZY6yV2lDum6UczONjohmkTqbOXVpdE+Bb6enRg==
decoder.layers.0.back.o.bias 40 0.00120119 YlmUqNPfxzObQoyihbSWYb8pkE798bwdAaeRJEDh9Ds8D9ePLm2CIA==
decoder.layers.0.n6.weight 40 0.00771282 9/f08/To6ffm9vb0+Ozu/+378Ofx8fzt8vPx+Pb86fb89fHv6/Dx7g==
decoder.layers.0.n6.bias 40 0.00100241 vmGak6BqAZg2jU9/of/Bf1lWj4Vpv5skUM+NHZVVNW1+n7/YBEN0zg==
decoder.layers.1.block.n1.weight 40 0.00858113 79324+Lo8try3OX26N7m+OLk3+/w5v/t6eTl5Orw7/Ls6Nzx3uHo6A==
decoder.layers.1.block.n1.bias 40 0.0010028 lCsItrKAnlp5zl2skbevWaGbgoWrvmmLaEloXGiLIHC0/911MFCPUA==
decoder.layers.1.block.own.q.weight 40x40 0.00288913 K4pROHx/c268UkqsS3dym3AmcW9cazZSf5eOV8d0f7lRplCwWHVVpoGYRaF6e72fnZqTbXuRaEfGVZ1SqZWBelhwfkdyQU5glV14r3B0X5KnfmBpoGKBwm90NjU6oDpavIF+kJ2pWYN4oFG3XKc6Zo90i2Y5kpydZmyeW3p8QZZwnUJZpGeJo7d7rIlxaEanwqBBfVVws0VaonFYloisnnigD6idpYNxgGmFa61lllBsT5mQP0pck61ii7qIY3JijaKFqUeTeLmKaHt4TJDNW02AcneugrRwk1eOvT9Ve06Vcb9Xgric7W2Bmndwn6R8cFuGsodwIpzYgMKtdWBnxIKTS5ojZnB0Y8CVSGaedK83VW1HdaxXZWGMep1qWlZ3eaqUopdUfJqHiFuNh7h8f2hbemCZnJ9Iio5gfkK6oHh0bLJnjn6FXY5tckiCjZuXppWhgI+JiHV1op+he3Kdn6lOlkW+pK1/V2VVZXKnb4eRf5mdFYa/U4phW4SPaGejcJhzinXBnLt0qlF/Zol/dKs8lXmPdnmjWbRixkiZtqh0TanIgbfPcaGgj45maE6pcW2Ku0mLn6h3ukeQunpej1l1gIuiSKt4eqK8alZyL7Gvooxyfa58L253sFSRqXZ0vK6cTpZul7Rw2LFggWmQdn2kWZWZpKaacqeZWG+rktFiYWF5f4KsnSeZdaKAZItWp5Z1JGBkiY9xe3R5nniQbaJgtqfRjpuvcH+n2126VIZdXlxzepinpK+hQ2FAsJVvY3ZGdEtkSbEzU4Z1y6lumobidJVgoqOEjHBFczpvwG9ym2QBoZeQKziNh3qCTjyDXKiusW1juFVYi3SYipg7lpZhrK5lWnx/bJzMT8OSgXtnXpFkYJWAUcuXln1Gd7O3p5CAc2Gkn2qicyamb46NznyvoEmKXU+ImoJ/hq9bMGFmpm+DPlLPTmFyinSKiKamwKshm6GDqIGHaj+ClH9MkqyujkyRn1+WmFFudJqfkRxovrtVwZlOknySXGWEqrmsZXB+o6dVYF1nMXJTkYuZdXuyTXJ0YKtvuEd3bKWvi42JZ0lWbYXZO31ZZ5lbYYaKfpx4eU5VSY5zcmlWzouTRFqKiIBOiGFthF6Rl4NtOGxTUZtxnNW3osBxsj7EQKeLV1B8fYl2gW2Xv16nY2RlZpCBnrmkbHVbe0DNymVtko+wgG+DlqrTWpFzl5h8W5WomnJ9ba+ToIjNoGmTV3V6dD+RvlGCinx0rGmxg56Kx4TidJdigm2WepJgmGtQl5C1l3s1k2mIpKZPWYBjxGx0iY1jtEpWSmRh16U2sLfEf0leu3uHWb88ol6n12J1YWh7sZzAh1xPf7NZhl3Ghr1GgmSwVmitwHp2oLVqn2W/zLcrokGdXkCndIiRk2moMoV8Z190gT6tOJTYv35rjMOvcXhVbEGN0VavTnSTrWh4umqPbZ64iaOfRWtHdWVTa4N0V899sX9vV7yjdGaLd7xYiLiLaa2Tqq1BRHhxXGucmHOMvzptqVBgbD5FTn+Ud0lxmalkooGVcHpCQI2vmGVIUa+3QG5cen+JcJ1vWZizFGxKj6BWgnZ5i9mvUGtdeHVufFRpVlyZg7t/g02ihXGsUn2ESm5aea+In498lqR/rshCflGJeFSXn1iRUb1UqrnVd4B7iH1XYpCfWlGwo0qbh5Jfe2iXgVG5Vl+HkFeCT81vTSR0j16KjH1/j7mPUVqZi5p1XqhmnpiCmbFXc2lNn66mSrlsjKimQGdXh3FbpXpbZX61k0iflGagP51rkKqSmKx4ksSLj42QvVqtX4GQhK5rxJZhnhVtpZm4q4GDmHZfaWFWgoNnsZiTgaiCWFaFlBdTeUqOZ5xup79jg5hzf2FPnyp0sY2siX5noFKDVTqpbFuShYVuMISLYGWnZmpvZHTMlJuEY0tUQIiHgJCrcl9PoDySUlGkhrKZvH1OgGNvXFimnW+BMIh7dYmsrouDc5ePd22HOjZdn2JifKlxdo/CeKyggJrSoamSbICvxWJ6qzmqgoasv16/ycaslYdip32ZYHKcf16AZ4WnmWGLYri1pGi+po+JWzhEqaqPqIdbinG+RKVogV11XIKcQrHXorKrRpNQoZRDdM5sZVeKqg==
decoder.layers.1.block.own.q.bias 40 0.00142442 aqmvRfXxjoAdqCEvfvl+hJbjjslUw3oZzDKfQ3lgvwE97tiFor/wbQ==
decoder.layers.1.block.own.k.weight 40x40 0.00299618 mjpaknrUSqBwX2N8i5m+rKSYZo9gWLLBcmlvcH3DEoJPeq+1iYhIpqSfRXWEjo+C1qVIunRddHB3in6KcqifpaKXUaqxdGdDckJ7RoZvY7CBfU6feIyfl3+bmOSJZ251oXe8V2qTZnt/pFI+rnV+TFI7Ul5NZW6YkpVneoOBtKlGkFhNgW2egJJnhWdWm36Zjq5/kGpPiltDkpXOm2a1o1h0ZVWnuYKtmXQ6vaFqj591SKSylZRjr0ZwqoR+jBtlgpF2plJ4r5q7S5HDjbqHTVCiO5t5g2y4kZBYp4uRgWdYdbSSZkZCkITSkHN2n1xMmIxwTZyVIJUsd5NljKm0m1eMjmSqcqeSeWy0k3eGkNmKpm2OgYWIgHdfX5ymo3F5YltxoD6OhW1gVIuUpXynVIiIbKx8o3e/gk6moLmZjWxYjn2PooFsYkSZYiZOZI65lG1sonRwhWdxeIG2YmzfbYFPWFJpj2FziHZGTn3BV36eqIaMXZFlXqKhWY12eX5wXlWHUaWuf5NqZpCEpG1HqoNvlEWvX0xyaYOXT2ygg7CLT8GpmVoba8RskJ1Qp7NdqZF8X4F5aoekj55xSmJgYbiMR7ahVqAgjLJhsj+HmH+Fp1WheWmaiYRliJegX4xSkXByiz5+hpN2YlS6dlOQTIBhboV5Zi56SW2HkIhacWaiiaxzjYmOxX1MjZMlqYd1g2ZodZ2GgZJ8coKZo12t3luByIt+hlHdg9SDilteUpiIlrSFYKhDpVyFi1+RiZLbfX2WqsN815ahfYt5gZFO/6VmiMGcbGp7RWdJt32Ri3mxaD3AuFyULbRhoZuMzPiVXF50cqd4W+iGgkSZqHWXaop+JX2RZ2qWq6BWooh1TE58i6WVeoh3iJ5rg6a0u15KkZGZqGNRWatdu3FnV4xYj2erk7g3S4WChnxpvna1umWad2m1WHFEtj1XS1eDbYFkc5igg4R3gVCQfnZkcIyDwHd5kI6TmceBgbede0WYpp4fln5yoqd6SrGrRpZ8Xqecm0lzi3qGdJBYWIlkdn+ikHyWUnpsjYl6Xp2gZ08+opjAhHR+wbF+q7F0WFHjmJ+Xo5Bnx5W1nViGl7mFh1mMa2pub0ebWjuRbnO5WlqsXYx4TJapbFV0XJJddFJXXsyveWxiwsCsQZeugmSRdFCTOJeaZryHj1CHSoJ4pHhgiHOOa1WIUFTDinqJVHi5rmyGaFquy0aBnY2KYnWPi4KcT3dXgJhmbH/BZHuchZal33tRV2J+dKtuVF1aSKmNV0eAdJCCjq6iapqVqXw124jCf9KYnsVb26OjUICCDmlooV+WWEYzrHqMilpedlGsZXhjh2ZkjmGROnuKr042fGdHb2qDWZVOgs+/oE62VFSNpMKnl1xaj1GyVHGjqEzXhKtMmcpxp4V4Q2NUXVNAZGWysJSDd0+eiJKfSVlDYXFSpXKbdZMvypDCdKiLU4lmtlGOhYPEnZ+AkY5ohahboXKrnpCntzpNx42nc3JEgkZLaGdVsJGrsWXCiGh2fIVkmYdSSIhYhKOoUluiizptfKaGX4+cpFSVcEJwZre1UXZMPmOQfaLhTkeXdm1Cozani7uHn3FzZWu7uL5jWIJTopdvRJxmRnhpgXC5qadqmmd8c69lcWvMYK2gbYyIVmVrhYlroniEqJhCi0mBYFqTbY+tk8qnYZZ9a4BhY51/lFt7SnxFlKJgSVlSoMGKuk6ShaOKq0KZV7JvbbCgp4SIYnKraGWVoVqRg42HkIC5dZldoGxhQquqhFVAN3ldh4qdPk2MgoWrvp+bs3hio66mb6GkgbxqlmpQo5a9hJWuu8l7Y4ZeZl+AYKlSeUuaUnaZwHWBrIi6iJx5knZcSYqDvn6XXkufXL6DiX2UZa6ciFPHlllVlLpka5Z7lJp3TmCAY2l6sEhSm1VkgHWro0qFoZCKqpxbWqxdbJ2BWmWZcp57S16OpoRrrqpxu5aPb2+JT112s0+JjKe0nmutXktpolhIal2ReYOIcFyMX0tqa6tuk9AmkKFqeElWcnBdamZKc4t/gl2skXuceWdtnURMtnCaV2mXhL59WsSZZopYZVu+imV5mGdNS05/T4c+VG1VPo2CfbWkb62phqBOfLKAjq12jg==
decoder.layers.1.block.own.k.bias 40 0.0011971 Q1iOcM/E+awu8IoL2C7VkivTbCDPMqTGtKO9HELB35ePGmhA/f+Y5Q==
decoder.layers.1.block.own.v.weight 40x40 0.00252325 jW1KsYh9cbSHV8hSaoK5mppinZl9W6WKoX15sH2ESnNGrHaEaqZ8gmujhlyYmTx0U16s07t1s1NV1n6LV4qsZKdUVbdJQIOweGKecJOpupCNUy+cVlZybqZiWbBWm1agVlqr1TBlWK1Fh1lswZywUNKIdGeQp6BwtEpVbZmNhMUzVYhMe5SVp4RYmo3PdoybbY6Esmk+hKpuvoWgmo+ka5SkyZupxmGXcHadaUWNjOhKVFqTg0xWu4moRWmWj6JBqabNS5RCYJquTKicb4qNh2+hazmtcWqDn2S1S4VBrkRVmG2+TlqPyVFkk4t2pXFVeY9EYmNlWZ9fiptxW5B6+4lbfppevW99UZ2fcn5UcIx4m2F+lFQ8n6R9y2dqgp6QKnF+fKy1oc56o0FI0mdSo4Nna6agn1mQk22fi7GLerhdskXRUX2ejW2oUrXWpqE+eHCoj4hql1WnoGpjs66USK+ljEG8o4atgUaFYGiHSpFvbZl8hmCJi0Rhd0qCTUdjgmKJml89RcM8ncKZflS3v0qEfaCom6Kjy6hinHigaJ53iW9vjr3lkjaAnEN2hbGTiqeSm1S2mVRCibB/Tntoi1aJmV8sQHFrmZ5RboSClD9AUnuFr9WqZaS4bb2aT1iQeXSQiVGUobacWH9WW0VdhHx4Qat6c1KKZryRyVh1cq2kd6qgjMagOIlZgJKReXRP0qA/Q2dI0YWIflqETsv/c2LJeJmge4NdalyBUVVfMmK7kThsrpRUkkJps1N1rZVkioJpL7h8fYN3aGG7TYKuerWhskFVuWmKf3Rpho29Tpc5eViAPXpijIBWog25RT4/zi/CdahTVoB0y55dSZahe1ZfOad/h65jlHGjnldDWkRvloJmiVW0ZY+uaWWtc0u4p6lfXpigkqZ6TYO7YTaQrKlgoYVyVUxgqJx9rnSKfUp1TZ1ymax0Z6KEn3+DVXquY2uniFesUKSDnaCrrLltcCqmeaJNSp5wUYu+RnjUWVyhKISXh7R7YUhwm6ZBdphwi6NeuVSXZHBxkIbfHqOUn4ujKVmtRUlRgYh0u36EmUxar2qwYWlPlI+8SG+KdbHYWIhUwmaVkqxHqUtYZqlXWGLPSkVtP3Cekj+DhpFwilldgaN1g41vucSbjmGmfrZOjrGDfnN5qpGYbEbZi3mMXHJ6fuGOjEVzXIdZklZbmZl5gHmko62IcVuONn2NarmHmVdoclNignC1c02LVMJ7lppkjW96h2U4j0VmrtaKmX66brZKwWpPor5ku52YqDyvraOnm6Wmj5xeZ4iiXYdQh8SJZSS3dHU+dU1fwIIurH2Ikn19jmqomJ05mYZ/YlSarqFBYoqqWbVBeUuXWXWQjZCLXFezkpJ/dVCSWZ+MUnOTapxin2eUg4ByUEmIoZWocKOCn8OEkkKSVlRkQF5eUYV6hleqPXaaoZmdm1FWjnV7cLB1fZOjgju0QIV5OKCZlbE1o39onY8/ips1rYVmeXeiqT6fuGilubqKnF00krFcVW2IXY+BpGV9rKJ2pK5QUU5+iqKmhpXEeIx3lKOYZW06S5WdjVqaU6qTsYNajYxkWm+pooNlc5qYf4Z9qZepPHhscoljy2FUbLigpouNQbWqnVOAiZSenXtYoacrj1FUbZixi6PaYWKMSKJAam9iV3VKf22mTlaRULuiVqfcRqSMXFN7gFGxro1mM2B8bLVqT0Vmt4dbUViEZ7UvWz65oKZSTlGkeJeOssGTnDRGw5ClaGpaqdXI2niymZZpdYd3ZpN+mIdFQZldQVurTX5cfGJ2cWxSrEuTa5w6bKGqfzqNh7RYSZmQiaaeV8hJYqR6tF+zeHp9l6tXoFWEaIpQo0aZTqekQU6BaGZxU7I6QpeFkyhpdoR1qp2UfJOHUXCyXIp9pZaax6x6YnOotDRVL0eovH9XuIl/eVxicl3GlVmdqry/Xa/DfJJeuTxYeWhgkq25o5RumYONmLqql3xqqVKTm5y1mXB7Tkd/1HaZcjmErYCwa4OdtFyHdz16dnSVtlByg6lgU1dUPmNufGaNYT2TaX+VpG97g2h9ZU5bi0GCcqu4nVGXzEaZYly9cm6hfZJ6qrVoqJBDsbSHloN0gYuXzrjVd1Jao5l6o14gfQ==
decoder.layers.1.block.own.v.bias 40 0.00124297 RtCWh6EUUbJdkEdwOHTYju693FikkivTNQH6dbflCD+bf49Bi6Mk3g==
decoder.layers.1.block.own.o.weight 40x40 0.00212008 hcSwnVZZj0+1YrdYbmfjsS9hkEJWZXipgZ+iSl562EfdXVVMjFcpYixHwKNHb3G7sbOTlmGyU8XTiqZYQSlxzVlYebpdTCeYq1qKf3fnq32jcp58qYChlJ92Y4m1a3pVu5mGrGSHzFg7gCRsnWOOrW64u5OLY4RfXoNP00bajMJhX25CfBipcJuyknowz3AsmiYhZU5GYzmWkJWmWFeYtzGOXChfOYRwd3BGhqtPYns5Y8ay0Li7Z6tDxWi7h2i0oJq12Dp3bl2tnzqVQ8lazES2TU2Un156Y8ZWiNQ7kJ1ZoIhdRWJueHWUQHXGXaBczrVP+Guud7JT9LqWb6meKnrDKm+dpXlTg67SxmxvpUSyi59RtYuEX2lZhDjFd45nz1K9fX+lQam6qd6KtmKgPaSvg4vEtDJtiWC/bGuJv7tXiHyG43NFkTGxpsq22FN5iUFQ07kqVNpgVnSklaidSthKRH5Ug9p8SVrQWkSfnBGaXLtzrWRz2DpIJTdPk7hfzadWSl7Mtzd96MJvc6M9LlWTQYuZVhw7pJFJg5GybjvUhcezbzyIeGqhkT21gUGfYyiYTMs2p1SvPKRvw7+gg3WXplO2j44gOISgSZw/lmg9xpWWwk6iXniXbpWLbV1gjchjY57DpE5sYtjMuzmAnmt8gIyrfH0z00CWZFlmX3PAgWVqnopQLbubpICtyodYjKrYhqubXV6ff9BLTrCBOmpciqvKtn2G3Fmelj5xW2aSnaGqj1EtpUyMaF5Ki0h3c3OOk35BXm5Uw1GXzpzGcZ4zMaPEinTVk4ipi1qjThN2JFdbtES0noF/VU53jHZ0sF2slEqDYJGjaGl/WJarl5qKZztVrolbyY1idn7TQ5hZm9GHUTy8iqZCc6VETiV7trnGonOuZc7BbjGeS2WkuDt6gsdMvmhflGdWh15cdHOZb3a6gLDkrc2cY0uZiHIaboVja5VQY6uKe7V0Yrt5SYoqUIWse0J2gEzGvHFlwUBnnIM+oJhpYoJodHDMPILcTV+4TkGkkqdZbK7QUmw3j7t9vIpCa4GNaV1xwIpbeIBZ1Di0145Yq667VXM7gDw1m2SQmG6ObnFMuW6MeUtpoFJsk1ycmZaAtpBTgVqXL2CQpZxMcJLVZLt5m4XPRYN/bqGj/3iF1HttdUuvWUyfkVmI152sr6umsTVkgowGp/GmiGpYeLqhTn1NVHFiRXhTxK1PpXmedIaXoWydY6hiT6KJhqKwLnuVnY9nPF1sOK7BHKFNTVl1uVC7xsREv2iZaa5ui4q7L3Y+m3KEV1xkZULQV02ukpZabbpjdsSmXtCOo5OukZWVVLOGRFpStK9UvIs4bohurrmoPrCWUtW5eqRauqmfabJxRpBxibxjc75QUlTCopuajr1fi3iNdGJ9vXODlKCLfpIng161qV5nh6GSfYOlUqqbm7enqzFdULe0anuINruXUeKeb5TNpqB7tEXHkK5uwXfAbbR+TnRIZLaAjm41mGGHcI6GfX5/cJuVT1txxHBDlZazz0WUva9hhYyhhqBeiltwdDi5ZaRFn2Rfr3mGYHIwpqGTlkRcQ3Cdwn+Rl3ZFprV5ozxYqslje39BV2diDIC+Q1dVUIRgl3mDiJhxikiXkXyBlrZeZrNRyT9TvIvDl1+J8URRL3wuXnRCX5NG4NGsimc7rWVedWFpg4xwc1awXZVEcWdBt4qohtSyfWx+sXtQbm6v0WpRZS+X5tSNjCVhbLWnlF+aPV/DcWJSnUtpxDlo3ZSrs4Vh1rawo56xFj5VRpeirLPbgtZ5c6FM0Dm0s61rdIVbTFVlimRwXo2QjI43jWNNizY+XopokptgXPGIvTNKm8BrN5OTSJUan6W3mVuBXmyflp6AkoVyhU2frjG+i2+/VGygPndVkZVb7m1eallmlb91xcaqPl/QYT2YaW4KgDtGp2M0VkJUkknaoT83lI2vYklbo3CaQo60TreblUqQbHSSpKPKjcKATVYwS6Jmm7V6Z1tvlTdahV1lkGZdT7GFSGS6g1Nqg41hfoBNPr2YZrIgu19ji/HauKJGvN1qkGO9v41amZjysIOehCiBS+ibn3jAVbZAqX+SRLQ92l1iU1PajjtqVWxhPVxMdLGqbWRSng==
decoder.layers.1.block.own.o.bias 40 0.00159544 Zcd/V0PLAdhhOKoCJa9br4yLuHvCbR/jQLZAvrujp5KkQTmglEnkOw==
decoder.layers.1.block.n2.weight 40 0.0084022 2/fs6PDb8vvv/fDw8+zi3t7i597n8e7l9vbq8+zm/N3k8ur1//rv4w==
decoder.layers.1.block.n2.bias 40 0.00171884 QrvlP3A2QbOoLrtQV7HXuqyBgYqVREOwn7y0xm9VvLD1emOzf73F/w==
decoder.layers.1.block.read.q.weight 40x40 0.00278976 qSxXeq1vo5mOrpmskoGGc4tRQHFriX5ib3RgW6mxE1enYbaJAZqTfYiraaKHNH9VQ5GDk5dVfZxvmzujPqmMbjOXXoJrV2RUqpSGzLtxuraDjnaYfMFyjXyCSpOrnEJBg+J3gZCfTmGnUW3CYYKzc3RtaIyxhHSzLJvBc2M7cJq7T+BmnLi6c3p2Qr6gWqRlRaimaK930pFpcY2hkqqtwIqiT2J4mmqImY+TqLa4m3aYn1JSmWqRmWiwiYuNdYBeq6E+mqddnYGzmpaSoWa9W2SZLLFwuJaHiK/TkHVWiCC+VH2mkSnEOXpfd4OTP06ap7eRVEKhZ5mvhrhZk7B2v3WhcKhwWqibjGKzuWt5u7BlhKGxpo92bZWAWJXwoqQ0eWwWwsRXjmmPhLSUpo2EZZI3ckU1Zl1cYWqsUrxdf4ikZjiOhZh8lDbYd7SZa5FugIVcZZRsq3Sgg7t8wr0qpEulvhwwlW4uV4athiGXda6HbZNLSsF2jrt4lVWrYYPYc6qsl3V4t4ahnFOGbqSqhWyGS3k7hlCvjUFIRS9xa1lSX5Groip0kbS4ja19jWdsj4RzinCjc7B/RKJUqXiTj0JTPWSZSqJzhHK0kpeXwG+kfoGgQWZriy5dnD+OV35OjKqnZjtCR3J+h3+KP8VRT2FrmoN6PYG6eIB3b8R1kI50OXqEXcpTd27ATYmTm5xey2Wbmhy5YHB5r8K8nIhGQHRVlJS4YlJk35ZcpiGmcVl0QWOkwluSVVyQcXOuW8NbbeCRjoOzVUZFWoNyrJFJibispzmYT6+BXrb6elOKgtS3e1a3d5leLrSbWH6Re7BTf3dXoGBGOoCBRpQ/WqGHh6G8m6FahUWKjHFZOoeli5NOY3B8hVmDuNPTva5ciqjHjSeRmZyzXoHDjFOwiXk2jX2LXahIoGGthXODeaNss6Cpf1emPampQnonk13Ce1WDlmSDdXqdT5Wth2RfTXh2iF2Xv5CfhlU6ZnRvkIKLlYWAoV1pX6CQw3Fde4SFU1V7m6RyjFlesGpIjJKKtGNBazBYq1K7j3OQgrtOk0uUkmyHcbygR5w9R3esRmSjnS5oXqairEyHy3Nwtn6UkNBRP5moQSsNn6keXrZWZHhXd+eJUGloRbawp5KFdz7SaFhvrqDO1XRW2aB0k1GNaKqRwj6hM5aOebC7spCbonK0fl6eTzIb3qWQpWqtcIqUZ6KjuryTvoGMwHk0gcWXsnmRbLV7bX+Xd3F3upKPjnOZnldgXaNPakKFqFkfJ3qrWzFgULlhhKRcTdRySMtDP4S/ja8/anzZWVXFsqW0lI1ZplvQb4qfZYN/226Xc1yOnZDTmJbGRoituIh1oGoyiESAdWJlq56aVr51XHSZzJGcvJ9ceIWPlHWxZ6Y7rlUrW4Kws55Uf9lFPIa0oMeWtnaKU7uOoaSqvsK8n1GNoHalRaLIUKB8aWNpbUWTrcQvur18opVtd6erlZ9huIMyqXNdYZhMX6WKoLs7arNrxaMkbnxOoaPYKqL2V3lTVEsvmik/Z550Imwihqx9TbdSU6ZFqmjFaneiZ39zOomcm4+RxYyakFprnKafXXucXC+ZcnpTiVlYubFlt1BT4GW2t1KFKbSrcnqXjYJSU0ZmOTl6hE1umH9gaWWmdpmJt5KrbodKQVZWblyfjYO/rj9leWRbW7WfYFaYwGN6Z092jYhbmk15hcJIk6WNfYmjioyJaZSyW1pnpKSstaGNUkibk4Kdb1dMQj5/m5GPmYOfZaG0gaZxW32FbpSaV39MrISUfFFqTl9GjEiFY5NjhGohi6KmunVdcFDEm3VCaliZfIZROolbqUiCiIaPTaB7j396h4xHfJppfHeYeKtpkIliX2Zgb4xMjGTHb3aZl6ybTnZ7WbWcZaamVz1adl6LTZNtvZRrjGysgVh+xndlb3OVhJyjeWawlZvBfWKumaRkooyDPnuoeGd2a5eAj0lSiUufWoVsh3CHXp56sKWSn5CjUFVqgIlTtrSveVuofnOJc6duhKCHlFJ8hYiur2Gpck9Sv5BPsolVhqNXdZGijkSQq29dqa6FZWhvta59gqt6fK9hoFWVgaKim2GdsGCcd5akiMWHd4yqZG5ciLh+pGaCeKyPmQ==
decoder.layers.1.block.read.q.bias 40 0.00216102 DHMcxLWk1QEG7bZZcqwIZdLMjC+CvpZq7+HMLFh7OaFVYL2pVJXePg==
decoder.layers.1.block.read.k.weight 40x40 0.00279857 kTuucHjAZhmEfaeDcVWDfo6Hjn6uXgGWblllqmS+h6ayoa6UrUKBfF5xiIOEb1heUZWGZq+igk+pi2tdplh9VUZcXJ2qaGvFcqu3nMFwc3iWRnN9WLVRt3CFjZqKp1hFo2iKiaOGbUeEp7CvmDRUbodxdZ60sWKTYZCQcGNme46VlpYxkrGIoymwW9B1Uc3BaGJ3XZpVwZ9dUGJjjZN5oGGeG159gUN8l76UdbNuk0xhn6ZykJifpYKax1uAU4l+c19qekqne2eHUbSJd3IztzCGX5O1kpynlYakkVPIhY+BjnGpkHhRUbpiqsFBdZ1swJoeWXagkcSzfZtRQsVoiVWToLCJqI2wqJi1XKSubWl4XWM3ZGScVlZOosJfr0dILRdOunCZaJPoU2pwsYaTPG+7cbZUR2Wt0YGm5pFPiGlgYY+Kr4OpPstBh8k4XIO0u4GaGWiKFma5XGSHduN0l9anU3l6jU+JfJVAWWRdloi6iXlEa7FpcHq00KB2ec2dmnjjWl+nfj91gU0wUmliiL6Nb5+BoavCrZN6abytsaOCzpKrX4FrjVNmbpHPlqqlT0hMdXl5mXORjr+Un5mEilKpik61dGtjrYu0O3nii5t7kUdeeUpHc5RcvZdYNWZVpJReZqhihpOce4p+wKGIvXK4oXaPZnynf3HOW/aYlK18d5koU3+dYLCOdViWwqmS2EmSm42Na6t9bo2OjmNzrWSUwaSP2H4uaVJFOmx0c4CSaYawf21wh1tskawvNX9jzYN3iZ+AP4i6iGaqepp3h9KjcKyIs2lBg4B1immHjTFzzqhNjWmppVN1p31hm1aHe4mDZovKqoiLhpA0RjQ9hY6kWqxikJi/i9WTOq57aJZBnZN6RayYo2iad0etlnOcKWJRe1ljnrR0hn6FVVEvrmiHeYh9up9lH1FQmYHSYF/Zk2Y4mUVraYJhspaBckCUYc9Lg7PEc5Zpj4yUfZeLlqFypXJNhYifZU97RJKe0XSmklBzjmtirnt5g22enI59iimRhkVjoG+fljhUjy9lhcBUiKCRqa+jeYdZdmyrmpmHPo6nd250L65it19RZ2ivt6h/gM5XPKFuTE2bd9JyrtPAX3h7Tmavxr1QVV83Qrl+bJ9P2MVqsTKobp1IVtXFd2abXZtRp5wodGgsb3Giq6OlP4/HVquw5NGabJKXXZZJnXi+WYHicGBYlQ+NUH1rZ2VHjG2gdHc5crKoan+zhmNVSqiZjXhSdItbI5KpqGaTeHKsnnl5W3eMs2dndWmPedlHlaZCacGgsTp4kNaQei26gY5pUNJuaq2rYtlTnEAxdV9qgm2lsZCfXKKqlYO6g9CnNoaPiZg1ZHSkRXbseWSYglG6R6iGFJF4WHeLuoiplGRLmpuTfXhtK2C/mY1tNKSXo3M95HqHkJs33F2jLmVPkkpCo8BgXWhrqJVHTT9OVqd1VDl0T5awSWGQiV6Iu3F1oleYk6fYj4CxcNxla2VgsaOdcbNzWCx54TNoeJbAH24ruYcxi8LERLsHZWOY01+bvHZxrEAghYxsSKucdHFXjH0wZZBcgoN3XJt1MqiEgUK/dnxkwOV9gZGccFBChoKCb27DoIpkgGrFnnWHYbE+QX+XrstYf7SJwZh9q0O/yoO0TZurbY2mtIuSlXiNe3BBP1Z0eGSoxIB0dnCepLVmjrNozVGKfH6VfLpbjIxlqoNoYFOboH1heWKKU2mnsshBe2+7bXqmX1bGZq6bR0l7rnNpWKCNu7uneNeIYYiHf23IlpB3ZVuoeYJ3psZjf9d2ombXn2aijVuIRmKJnIqlpoSbVoW5kStim26It5dwpLNPX7nCfGeMepNVtnGJaqlfjIB0loBrnF9UZmtoZ56bj5BUqW9uVZxipIizObGus5VVhRxRekuVpmxtpYpwenHTYnJktHWdYliys5CIX2vDbmJ3mK5HdnA8fEF+o2BWt2NYXZlqkkmCZWy7blavioWGULuoeVKqcV5laJ7LhGO7ZHGLb4A9bZiAm5FSlFyltIiAeHWEcNKqlmKBqrKFZVuAuWRbfIN9WI83uEqWknCBfkFjh2yAaXaVk41jiLCElohTaVRYuoZ2d6ZtaGx3l16OoHw1oZ6MsEBOhGBrpA==
decoder.layers.1.block.read.k.bias 40 0.00121499 QPKIIeJrLZ9iAQRTbH/PxBk4+082Dw5J9hYFmDN9vSRjyWQYdIAHgQ==
decoder.layers.1.block.read.v.weight 40x40 0.00333138 sW2pe3WpgqilXWVydV1RXFV2UZJTTIWJhW6kY0t/eKJSaHVob6F4ipaCwDinfGC0wkKap4KkgIeZemqRRVmIoWqBi4mSxsNcmJGBM56QepZieMTHlZlnj5l8bZ+4b5Zqa40zbIh6lVaqw6hiZnxjToOjdJ1qkG8/WZ6WXoBolcWHb5puZqa2jGuZZLRaXWm3kVdVeHeXl0pvnz2PkKCFc5+5q11wTI5wa55eZlm+X2BycIS7gnrBd5GxtGJ6NDtPdImSeomfnFF9wWuHuZSo0o1oY2ZtrGw5X2thf5dop7yQnIEqXWFCVliOVpBKg7B0ZZ6edGBSjcHFaEp3ZpKifYiuaK2npLJpZZNMYWxOqqVckEGtaYayfmRmk197WFSAUKGCUG9de3yRhGqVjnWPiMJvg290e1WjoZC3r5myYnlmc5o5h5KRYGKNoTcqmsFnP3t3jXCqUa52dlRPRX+8t4edVY1xNTWA0b6HPpKJiZxwgWGImJ5aVmh0r2OFjrOOYpJ7W4Z1XlJeXJJ9n7FdiG1eOoiugm7BNYNvhnl4WYKxocu9sYGahFe1mTmdamOfn4l/l592jWRdiI1qcYiBYHKykWtUY1BfdG5HSY5paH14faiyU111e5qRnYqnooBTjYxMk4+Kc6PVhWOPZY1koYJwnadTTIlnWHVnVG+Pf4JvZ2KSg3GjjmSojqCFgqhss03DemOicolhnVl/Uod1iG2UeaGau61csYt1g36FJIJjjI9rdJeck7iDXnidiXGzNpt1dE51T5BOYKBrSIeicmewd5uNnkmBwnONenyUkHOgQYEwomJfo7Njg3CodllLa3B+jMGCoLaJt4Fjg4CbmEjGjVJrkZN2l3B9kWViUYVFiH+Ej4SfoDyHsVR5gJJmVWlJgl6Ixpt1kZiCeZF40X9NioGyrXlwUauci3SXoJtndYA7nnqYu49cXnh+bLuGOZ6eXYRKmah2jYWIh1eCVohmgmuigk+LiJKVdnhcvJR5opfPl4OQnJ+VcVioU5GOq1Vuh5VgZXZwlGCHmFJJjnGaoJlNqZGEe295j4hod5RGYU9RiVeFs1BxkoCNUHa9bGejkaOZmpGEmKaonLVYrKyqlsNzsqV0d1BdoW90UXVkSVVmf2pFpb6Qkk+hW6c9nmF+Z5KeQ3F9grRmk5qol39/t6pbX5GVSoE9kKGepW9zqzZ3oqZ8V8GXWqJndohsgE63faONcE6Gv9drpG6Kkam6oJW7okxuTn1Rb7KRkauOo4JKa1+sS35lqqGUqGtBRHiTq1tvlSWWaKOiT5RYtJ9bVTNLnXRgckxSvHKdx2+XarZWmUl8jiaBhTRxk4KQo3arhE5wZWaRm5OypXNKqbeOe4Y1z3hslrNnp55tXZzFrXOmpXWTqXdxQX+Rl1hZXLFtbZ5FdJGYoomugYxGfj5fZF50uHRka4Kqc4KIZX5I3HapscHIdm+OZKdespFsr82seJZCa3RYaHy5jUxLgpCAg3B6eLtGk56BYHFXhbzBi31Ff5ZXd31hgrFyhHOxjofNdoF1W6xbYGJXlJWWtm5TmHODj3xglWNmhMuUdK2qq2B2fW1XnWN1PZGHfJNfnMVcSIqRamfBc2ySboRpbmOil7GRg2uYZHxvVHBps2mZamCriaVzjZuIe4ahjIdosnafqpFkYqa1ZWV8oKaVW56PbV6ogXBupnGNY3SHuEy8XFGGiTeFkEKRl3aAm6ORSXDJurFnYHG0qY1reZtRwVhGc1p7TzSLeGGah32wVnJOtJqhgomWULZcpoahh19eja1YsZiEja+CcNGgpG1GqJeokVKzknupxFOAdGx7fKluemikVkCSx2hRhkVan8KZfmIljI7Fjaaqq3Fpl01fsn5dfaGBhlWQcJB+wKeTlXN6pZeNq4w0u3N/szpjqnyPamZta6Jje5mIaWmDYWV0n5GokX99WVCsXHR3eVSlejuFmETBinyhV2dYhI+5oJ5jmVtWrYGQUJ50WDB2p2mMaE6uX8NpioRqmsOaiHOteGiYqWiyaJBoaVh2Xoi2hnWtW5Bre4qar3ebmaePZnFmbZZJoHGmUmqBmcF4hr61t5H/Pn+SVWqVeGOkiVCkXG14RWZ0Y36xjUFkmRNyg7XITw==
decoder.layers.1.block.read.v.bias 40 0.0014471 0SHUHZjGkxQuwaQol2jRmGlkwS2xc2yIwR1QoK2p1kmQJ8/mARDBtg==
decoder.layers.1.block.read.o.weight 40x40 0.00290481 YKq2WqKxnrhcVZuYTV2PlYudbldko5R0fXmkvGNwd4mblX+HNmqNdIxjesRJeoamYEKdZnyeeslWkpJ0eo3HO6JfuDtyfEFEvnmVZ1OWloCvdnaXwcmut76AgJt8mXVdUFeRjpY7iqQ1vaNnUaGdYKNIucphTLdEdyN2jMx6xbg/vW1ZQm5StlyOl0RioOljoQGiulbNtHtMnWEGjnBBZnWlU5eCpYtGncularBaTn5lq119kWtsRaGeLXLPTnSYdJRirlmJiJCyr1GwlnmoruB5b4FmkYVDXouOjW5FopZG25nYSNKTe7B+fpFTq5RyYZ+WOlabRTszT413uGFbW7nBcHsaQy1pnTpol2ttwaFWO594Xpyaz3aexVx/kE6mhzeGpW55LKxAOoxdY8qUW1COgLpIblWsnr9ZSzxggWiIa1iUU62ESa6CpWxzSnl1YGleT4yleaBXXX+KV7Vvo2t9TJVQcIiGTjhPj25WOs3Aho9sXWuIjYKTXWKLs51vsYSJjqtfu2+9R5ygs1hDjFtLi3xxbIW+fltzUpWjpKWtlm64oa+hkYlVwVepRJl0q2lreaRXdjRUP69XsOyYl2CsqqGVppJErVygvmlnY7Fxs6aXZoWFqamIm0WeiKSqiGebfNOymDgz1J2tRXGnka9ahpBeR4LCdICajYN1a4ydclRcqJuZlESrW5RqK8xYR468jY+lR5a7n7CLnniJTnqvOVqIVFOQY5htWo66eYlZbSp5ijJ6ks1UVVeqoT/LjKxAZ1W1X1iiWqBEvIebTqCroLlcmIGuoMNMdpOSo5dcll11iFSimVqoWqtlllVyZoepSZuNZ3DZr1iDXjxvPl+xf1VOFIdmeLOkpZukoIG2b0ehWFx1Y7AvlrK5L6KBQU2SnWqwfMemiqKYhul4Yp2RoWZrgoJvj0KnubivW547g4N7SJdvTkuArnCIqJNrgMB1xXHFybhWhqZDb0Nkk7DYqrK4bnZ3MGS2lnCZeKRwSO5DpFSau0U8qGendmtQoGKDqotYWXSTkr5jomZ1m1dCfIUZjphZt6eqaVB4NmaJmqRpbpVtatq2RX5diZFqOo1RQS9JqZJ9aHu72md8Z7ecg5BkOZ09crNdqm1rtG23wZZZgY9Y9J5XLEJtV4ZDiYpxSJWNdpZzM3uYYXuszXJ9WXdClqqwsXJKokusgNGMPK+rXDtyvMHJbFNriHhxdI2Aeb+gnMGNN6tqWXKPjDSKgbZpV5NEh2d0T7KhhGJqqX6Sjm5WsjHGQlGphIdQcIpyXbVLgaBQjIafjl19lplmg4Okl4SwtWp5p25SpFtSj1pzyqNYumKPqI4iNDh1mkSrb25Io2ikmoFfibxder+cQFC3cE6nc4pzaGCtqliZgpSol4yrl3hSllSJSVZgkZmPl6GckmUbxZ6Bc3iPda5yh5FKV46oYrWFrI9xnB+ajqe7cVpGG6hmjmmDJWJZq9pegYe2eaiOlCt/mspxWn7TfmpibZZ/eHeZcnaptHptdKF6Q4R1lkphcqUrtWGRkpqCc4anfJh5tmmChjapQNB+Voxlk8FlsqKzwpEOW3GmuHikoIqbcn+VoFptaoR9Z6Jyem6Ha36khnRXundvnnq5faeMtzc0ZnaeNZN+qnbJmlGSZGOocHiGb2tuRKZiUkFulLeAsGGwkZVvVrh2akhEccF/jomvemG2iHpQZ4uCV4pIr0lsmTerWGGMdmRfl2lKHppVZ4WgX1PJX1muZUd7jVqCeoWRWIlzZYh/WYlgo2hChaLHW4iBOo4wa59dpURUmpOFfVmYg45vf1yYgL+h0qp3eouIi54dr0nIZpxuY62BGIeqsKpF2aNqfZxis59lkJx6h2LEhMStSqZXYEFecYx8qZ48lpyUuqGEnYZyooOxqkaJkGZcxoeNvlrdfZdMmluwXYRhqp1oyJ+9qXKTiF9ofnOksYZnQKg+boGzjH6jfYSHoVU7hUFzmZmYZ2iVgpa1QJtfVJk7gJeKhZOphoixp2Sfap0gmV6YwYN3R9R4sZl1rWmvsmxeTWarVrNLkk7HsoxpHIw7sa9gRJyHjcOWMqY+XMOor6bNTKGYf5yqV5JZxE1GM4qXXkiShIORuZV6fbCaiVClZpxLWA==
decoder.layers.1.block.read.o.bias 40 0.00128864 5uLYacHIic/kp4isuxPm2bB6/6NzdMmUsnpraldd3nTlP2Cb7KaQQg==
decoder.layers.1.block.n3.weight 40 0.00954619 4+fr4+/n+O/m5en/7N3t7Obv4+Pw6urm8eTc5OTn7ezi7uPo6+Xq6A==
decoder.layers.1.block.n3.bias 40 0.000740869 rr4mkwGLDI2VUIdhjqKqtImHKKmPeK2aYxAiqdGYwKJdQrNokiq89w==
decoder.layers.1.block.think.0.weight 80x40 0.00335575 hX6LdbR+bW50l5RST42OrsKAflWcvqp0mnGAlGKCfq6brVpTkW+SoH1+onSfmpOYZXdfe5WUr1N8Y11qXpKCmohafUOTa4KHrWRrkG2WqmGZW3iQ1WWng0vMtVdieoKhsVeiX7lyP6lykV50bY6Caa2aq3KaeZWMZElcjmKpT8WYkZvCWEqKWo2ldKOJuqFtN1Bgm2ufYp1fjK9xWUiJgYypm5yQYceubF1pjI9JbGWtYlxVxZSAi4aIVklzk4ueaZ6mVKCEhXCLZS1wyl6ewGpi4f9gVHiAjcKrqmvCh3wiTImcdJCNvm9+gINlQ8aNeF1nRLhmsEoon1l3fW6/Wpw5WlS0sJNMl7RngXLSd2p9ma2vlzpMY2RUMmCkZc6yT4V0yH93a3qlp1OhkNZOjl9iiG6CRj1Jj52xpWFBmrNlWDx02m2MakzGf4qCbro8zD6MYIOZiHG0qGWRRXilk7fMd6DAZz9rX2KSemx1erKhdJGfPJCtYmVasaCMm4KIRWuwd2BtRtdvxqq4gY9kk59bYmmhd526bmFsmktBj250XVuDfGN0iYubaYaQd6Zyn7x+gS6LzHyceHOVmoqEdVBhcpBznYiCtJRgdVu1WEpFTW9XGat3kZ9ucm6eWZC6WIyepYOmZXanimTOmVeLW1OrfpRyfmt/dphXWWyiYaKfeambK4nCeIVZQqZfnKNuT22IvY+hqVR8lYpnnqt8aHuJS4evVGNLsJ90ZVxecZSQSYpNm6OPwZ5Nd5CiZF9iSYefdkaHmKhghY5ydrxdbVhpb1WCdZBimF2yY8KKroaDiYiIaVG4nmeRnHasiXp+YXiEfHd/T6OVj4mAzI+5pYZQh71ygqajbKy4jEOThXiGOnaXfXhYcq2VjHBTXH6QeKl3vIaDaXt8aZldr62Dcmh1pJCQlJhmopmAmIaJVJuTro5ce31jeXF5sEZQj6mip518X75CvmyQqY5wgHV7XZGZg0tLlIVPZLRyiY5qtZGds5dUeb2vZ4VQqnJbk490sKBw159oaluPY4KuQHVd0aSfXnhke1CEt5aDtlCmgY2HXJS6bn60oZKcsWpgbJZ2fIhAbaB4ZpGZm55hm2Ryi5pwlF6QYHepaU2FYn+AqZdTlKZx0YNTOWalM6mHT1O5qF9sXmtpV3+9aW16dL13dmGDYlOTValuXJ6NrUFyyWGbSm1vUKlqqnaDTaJpmXKGkWO2q5GEkVJ+Z4a5eXGUiDyAyHuAn0F9Xms8YE1wZm1ZeUWMZU6GjmZ1j1lOX8Fum2N/jZhKe7Z3bJxqfXtSW5yRNKuYko9hYJ+BfHs+XpR5aIxsWGaaX4tJQYqkXbZbUpWKZmdumYO5KnZeobplTHpqdoVeq16n3bGGNZeKXJ+phKyRl4mGv6h6VjRvmGGCjEWIrGq2zaSpaqBolWyjg32KcXtQXaZ/d2DBXbBgY10ziK15uoWRUopqjW57YXuiUJ14r6WAiW55nVKLSJZ6WJOHqJKYd1eAi6KBmXh0hnVziVtmYKNQe19bl16ckGtCYWZqa6BgfaCfhIdvqFZieaOmg5+IhKG6voR5am91Smeqc09mgJddHL1mg0t4WlyVeW5Jh3k/vnJ1u3SCRW2ZeIdWsFw+X3qCaaBlbo1Ei2mEnJKkemqhY7uePsZhf69Rj5Zyeq6IdUymj4VbhI1nm5iWampfh4uosqy2nmVaYGSGmpBje81Gjn6iZ7lmYYGZfFWglWxaZWx/bGN4dp5mjJxbflCJbHDMnnmoMZdhdTaFXKW5mZFiaXhwlaNVVqhuoLp3uJOHl5Z/m05YX2p9bKR1rG+smLVmdZ57c3aIYXatnIlvXZCjoouHnKGTc0OUiZpniY57RoGVVVqJpaSYgad+cLLXjVRRZMFqjZqzi6ekclqIhmhdScCil5Rvd41fVHBpcmNxs522VWOFbGCCMVqGcIacq7Jzn2SvnXuOVbCZW5+PlFVai4M5mqVgY4KvsoxK5b5DWIJpe5KKSYeHjrSef5dnoE+Xq3trcWJOjmJyc3RatWuEZICaSlRrfqZ5foCgh46FoE1RjGlqlndblY9rkpSZcYOQs21tjIh2f5lmxJiKREqRjpBXdquNTWitgXmPSFeApZ6QvohggHSHfLWObmVmOrOgfZWUhnadf16bdohWXlqUcKafglygbKNdmcRfn3VvZVV6bphicV9nsJtdi2SIYWyRcXlzfHBvU4J9eJd2UFeEmaqal4Svna52rIJmubBIhHx4pn50ZVWHtbRyc19ztG6qnIyZdZJNq3Fsw4SUV36jW3Vlq5xiq7aKv3Aq6aR1mFx+tqCzUmaqoItUhWKLml9wm3aBbIiWYoGAl5qFqaWzSYx2kaKMfaKOgHR2YW6oiFKPoFlYZGV1W1d8sHyFmaRKdLSWma1Ag0J0oV54TnyxydzCamd5lq4/KI9rXl2FyGReQ1KOwTJObZ9nPnlybIqntYNTi5iscpCKcXLJx61XlotnZXhYVLhNks2HM3OUeU9od32gTX7DfFt3dplzdGdpr6LBY5CkR7mEP7Nrf2+ZQGZ5gHRrhFt1s2hfjq1im2eRjIWeZXNhYbSSsoS/foOeaZR3kqlcP216im9bRoRdbZWLmsDDNqdeZbC1gJSijX2ccpBZjH5easyhWWZXenyeknRzl36VnWuIWXyFeovEn2ePVM+xvTYxf8twpK58eYGLPHOFaJJ+NZp+jnFBpalxdYJchqlwsG2Xc4KBlXaJpnRIPIOIiH9WeK1jZUmAdlhrocBMeaOMnHimiYZvgo2RblJtW5x1h2JxcJ9xYbVJomBWm5J9RIJOaZ6FgYR6m5FNj15wgkTPX3d6lJJsjYuIeY+ghWuBiZJonp6HXZpggIy2iGp5imRddU6KcsOmWW9xi5NHbbd4halrXahXpXCOho2sfH2tdb2lbU+grXKWgWZky4aNZ4OoTraXo3atWZN7i4OZVne3gF1poFaIi12GVFBsjnxkkqeiib5bl4OSbkFupa10pVWXYJqkrmCzpUp8koe7YXuWgZxXtouAjHd2gn2hV55uT69ZqzJ+frChu4yDa1OdkLe7VUpvh5aZU4CYV4dWfnWBfn5Yr610T0uZgr1yuYxLWGZ0c8JkTHSrd5V6foKOa0yCkZ1Vw4WgpLV5Q6GAi3OsnW6TyXCkX4+AtG2cgZWUVXJxcHRDU5tbiqKQhZJwhYFxmX9juKh+vGRamoqNnZmZq8dDd5R7XYBsrK6UhGJWiJByxVGKj1yBa4xtfGBrX4uQjHNZm5OOj5VpeYuCe7eZqUx8fVt6WE+qb4eOdoc+rKuRhZ9kkF2NgVyYcGRbU7bAaGmGr5J8k40fl3Fcp6Bzim+KTnyGe1d3jmeog7RXYF5Vgpt2WZWtgn+meZt0UoOeb5l3oWBpgFKNc3Nwa3xnU65pUnFnaKdXgY9gg3KYWXWfmnaIeG17n5eNio1/VmFuaXZ7iEp6X1ybPJxtk4d+rHpSTvSTf3JfhcdvsMebknezUI+mW4FoMoKnp3ctmodqVZJdSryT0Uhqt3Z/eG+mduM9U5Tehp9ccK5SvD3kb2x/m5ykfHUogZttfpu5iEdhW3mUnJVpdlSyk1ZzdoSoPoA/qnsuhmismJZiRVKdlrKOWpWdd5ihlJSeWmuDmV1wU56dq3FdYmZ8mo6Ri4NVSk6nnnaZWI6TYYHBqpx0YEhploKNjmdRmbBue4NmnWJgrmGoRaNaUmNwrJxoZaWKgqmInZFiUkx8jJiYtImykqZzoZCcZ6VdTI5pklJ8bbVGjZVrSqdqi6d0RlaEfluAcVCczU/WmZxzu4iBm7uFTKqnUHBhanFrbqDAnIFva1Z3anC3kLKYfE2apqt8qpRzVm1udYpauZVYT0aZdkqWhZVfm4O7nYeDR59rlqVaOq53Uq+cjEG4pWOcWoiDonpbYazNW4xrnblKjqyBZaaujVqoR5+WgKp/tHd4YMyQjF9YU6ddvaOCnap2WH9rYV4vOmXAcDM3wpeGfoC0gKy3nndjaHLDTImoTISwjoK1c7JXeYaPdptui0ZOZXp+nlJsbWhMZmGfnM+Ia4WNvnZqg6uElpqLo2KsP4Z1TpBcQoS6cYVyeImfdpl7YKu+WZp7aLB+lHefVWB5lWh3wZ9jQ5GPXqF1ZX0xd3K1s1AzoLRZZoyYa1icZ59qpV64i3mSm2BzVqZ3lVplTnSlZ3CHV4dvc5Jcl0STpKyAlkyJZlZdZ5ORtWVoQnGblJdyQ2BZa26HmUicd0uUxVh2h5lnw6E=
decoder.layers.1.block.think.0.bias 80 0.00205822 f6GVsE94Um47O11zNZdYt0uLYIicfJSan3xQtWt+qnuDlJekYWpsnipvTClodipOOqdsAVmHiIw2YEikX0otaZIuMSmrrVJ6NlobhzdmpEc=
decoder.layers.1.block.think.2.weight 40x80 0.00314261 kGd0oJJ6ZrNmqnqXbJZef2iUd3VPlJqGcZViW3tujZSCa5CIlaSMgndRY5Z3hmd8hpKqaI+AkH5yY4uId3mRXnSgg2eEZmFwY2OSjGZbm3d/kpd/W3NBaFpxpYRsgVxltZd1b4eCimiVeIiAmGxwf4Z0cXZidId3X6WfaV2IgZuWbmh7iYOVWn97enViVMCllXA+b2eheFZhfV14e7Bkcqt6Z0WdVl5biFh3sqJ6eXZccXKTea9wlXGIeIabjE2aZXGNdnulhYdjhWZRfLSHd1ZyhpB6VWRxh2KLdXSuYIumZ2KXcXqhe6aPf5CDZ3eN2JV8lnXDbl6eX22prFl/j4KMvHRYbqGuwJF5YZy2m27AXW9YmZCuYY59lLBgvkm7Rs5mfnBxq3SNmrtsapd/dUhRUcdx1ntWekxbj6jTooiecnqfhIU/kyODfpOHlZWHc16RomZrWZZ+bpCFhLF5amCjfmqWeGaTYV+vgJxicmVydZ9ef5iTgpq0k4Bkj3+Qh5WZjJhmgG+XcG1/iGyNX45xci53VaSUpEZ2mneBooyRdKC0oK5hj42lT8F7c0x6g7mIhDiVkHdQgV5dkXdtpmV4WGCRg3eJqHOYlWx+mJeGPbNDcaRkpnxtaD1FilaQYWqWhIxqpqyKfpl1fbukSItvujyPb6DGvmWIa6WPxLtjqnR1gEtyq5iKoX9rZWyPrqG+kG5zWJWQWnWDuYBgUoaHn3aiiXVcesOvqIeMpEFQfFaVVV9Zs4ZvdF1tdlmKhImbiKSKXEuAkW+LXmeHpHJxjJJoaXhGW4pvmJC7g6tMebaEg46SP4hqgW5tUZWTlLuEf1tjebknP4Gja59Rc2aYkUq/Um6AhmG4d2d5imB9imRwo62GhnyJb3WBU3x4YX6hnlRCdZd+fL9HkFuzqoWQZZOXWmmIs016gZ5Qj2mXVXN1VXiAn4/HMqZqpl53g4lKpnuUwWx7kZWrjmaNn0ySma5aYJ12hoGapqXPeHGHf2+eiYJpepeIimdzaYNLc3tzRZWYc6hhg5p+dW1qpmyFzIxwpLaHoJ2YhoNtbKJbnlBtcFicXSyPeoilfHuNaYxSYmVSfYx5dX91d3tqX5GOTU+NtKNmbWNleGSXhJNjl2WDcZaNi42LvIJMSGWRclWFtWdfjnqMcE5GToFfgZ5+vrtye3t2hGi1dqRurnuXhqWcb5CTaGysbq9gLIqNeZaedaCYdZ6Rm5aJiaCVlIpzjrd/aIyPn5yBWahzkH96l5V+dXI3cJZSjI1iapKbk5OEkXJvbXmfkKRVY16cnnJ4l31jg2qJm5N9WZOZcJZTcINsk4KedImElZNtkVh0qHx2Xl6Be4hbX32Yi42fX4xtZ2mafp+HaYKIdHqVall8frdzYX+ZQ7lmWWmNWaaJfWJbZW+ai0loqJBTspdukoVwiYSjZFBqbGKSkYKdWYGHnY1sV2mVR4pRYZq3k1F5eayYkmh0f1h5VsubfKSFkVlhU2qQsoh1IFJdloCHR3RvisWGZHI0rpRooF50qFp9IGBegI2HY16mbpWqi5mfqJh+fYahhJCObVVznmuFdpWTkoqljbVrh5RbcKByoGaWm49ogJ1Xdnkzo5SKalqZoJp/uIV7UW5YYaB5aIfGfYl3aGyGin15l4WOf5WPVlCVqIxQeXB3gJx0p6OJiVl6f2tjfmOPp4J4fXo1Z3NomoWKaoqVV3+kYp59RJmOUJl6b46PNGNHoEhtbIpRqXeGjnRpkl29Z4Z1sG57nGplUILHdHSEcp+Tg4GWRHmJlF5Fl6K0cHuEjYCUbteQoWuRh5R/eaKJlVaDk6lXgSGDbayBZkVNgU15kHp3vJyPZGqnXqCipmplc4VfjYVaazJ2Q7V+dH19ZYpsmZNuhYyVfY6GqkR4hoVtmrJkZpR+YYSDioWnk4u8ZcWEgp2uqIamoK15im19c6pinW9OcpBfp6Cce2JYj1lWgquUnnp8YXCBl7ZPZpFhg6Jtj3Nej3Jwel+NPIdljGtuiphVg5d0eXqRc6+Fb4RKwX6FZ4h0coSbrGSxjZilmnZpulhpeXzLzW9hkpu4fGd/mHanjZCyLtFwdbuXY5k1W15qV5O7c1lfr9MTTpVBSHZ7W5bEgbqHVniIl4ilhv+kdkiInnVyiZZUaH+GnmiDXoJrh5aQhmhzd49pgHq5fH2Di254rXuGeIpdkqCElmt0hnmWb3ecenBpnd1jbISQbIBnipdob4y0SHenb1abo2ukSIBrbpN3bVVXu25ln5N5Z5Bhi4ypc5FtmIG+gXiKgIh8YsN0nniLXIbfWHBcXn6PX3CSjn+SkHGwsHqVaZGCVnDBpIiWX3iIiEmldbVufrSjkXyUVG+NjW1WlntNYYyaj7Jcpn1tb4VclV2jbZ6Clpl9i2bIWj94al1iVXB0n1i9uEJgvYZwVpp5lWuekSydj4xkfmN2lIZ8jF55Zi9XWZeIXWptaYCkZI6UfpFrVYWVmY+MhqGSoo+AR4iKm5ydXHOKlIyCjaGIPIJwgpWabnpqfJOSdlmARVqDd158QJlsVn1WWImVZ4ZiVnOmiI7ClFqYhXiJYHSVoYJwiGWtbYxvmn+Bl4V3ZoR/k2KOb4F7a4+Hs3iJZo+jg2eEh4t/ZGZlg2qIaJeCjpaCX2NbT4yLnoPJlYuCZaBgh3d8bVqUmXxknpBff299jGJ0aH6WeYKaeIlbXIWVdVaAinmjcJZ6e3CHrG6bc4yiXnVyi4+cgGp2nJOUcGdbUmdgbKaad4B1gpqYiIVkgWSahYuLkpegeGWQZ6CHh4FlfI6DbX2pfJqYg0qDg4p1aV5rarZTqZNioEixjYqQiaiQaIOjfUZ+epN/anhSZ3GKgJR3jI2CU4eehph9l4VwXX95d2acd4SkWZWck3WaXIeEnop2eMhshJ6pUYlcio+pVZBXb3mRQWtfnYJcb3eVhItkiJllbIG2eXmKlol6NpWAq6uZi1OLeHZgiZShZaRHm2dnlZKhq4aLk4Som59bdG6kdU1krE+OcG9ihGyOrU+GcHCXkJZxUltndoV4aVhzoJ+QZWt9THmWZk5NjTWcSZmTiZmUYWFfZnqDa5GdZH2RfJW9rYqdZYKLb198foWKfo6YwIaGpXd2Wn+DepqEfXaLmpiLjVFXlXPCjZxReYqXnHKQkWl/fo9rjX2Fkq+SWXGTk4hwqpyJbXuAeY9iZ5WhfJpMjWRWa61tUHihf3SVinKWlV9wcV5pZWuIfpZzV21kjG9XdHCGYqOTVm2GsHR1cay6aJOHVHqOiFllZ11bbm6lcXlOmFpvXnynZnKoddiFkoO0s7VBWpx4bZx5VZNosKSdaI9zhVuBeHSBjEJnXXuopWdUSohtdVp2WWBtXYOMo5eedpVTuWSOelKpuIxUgGG1vmRb0V+UkJCJloaDeJRNnX15k2VPaWdzc5uRlHiMgpiMgoqhqIB9mIaZa2Nrj32KmWePi7ijhX+pZZyCqXdeZKCMfreEhZOhgniPdG61ZYC6v3pjlodYhYOPYVWSu0WQeFuJpIpwm3JYeKV4kY1ocJaUooWVmVici3+sj6+PfGZkWIOYppOQf5eYmnCBbI5dhJ5dWGyCaXmy6qxSgWiCfIh9pYx+kK9+akOqhn9dqF1rgEJWTF+fVZ9hoVuFfV9wc2ZzepeDZ56Ql6BhlqZjhINzqXN+coyRV2p2fmR2XXB3bmFle4GPX4x7Z3pPTYKFOnmLj0xrb7GPn4SKO+Fh5Kp9OXGBhJZ+dlsSXWSzcluqfISJaqXCq2+iWLg8gLeIeIZ5kz1ynqqTSWmAqph8aYBQXYFWU36Vc7mAlImreXzEj3mRnptcaHV1eKJofUpHqptqooNeOah6jqOfRGKOpx6oin6UdW1dVHlqbqRTfKWIq61sTLdlloBNmXR8cI2GoKBoe2V6jmc4gYOCnnGTZJ5MipOeamqKX6ClY0tHSC94dpFvimZraHCNkqaNX3R4kHSdcoJzcWlnkXJbl4CpZopocYi4boyNX1V8a1xudmCWu5V7roCThXk2hpiFpm98V1ZxaVeOa1xqbJqCfI6hUZumc7COW0B2lZ+FbWWmfUlCS31fT8OAdZpaqnium26gXYyvq5RPm294vFlqizFWc16ScnRgkmxXsXdjeHJwsztciqing1ZbmmJxi4ejrEqLb2yDa0trsXdcnIxUeLJql4JtjFRjkoVteH6IkLZ4ZGZna4KToGJ6jF2Cn5OPXoZkpoWXfXNFmK6pfl6KX2CCe2RhppqFWmo=
decoder.layers.1.block.think.2.bias 40 0.00120345 kocyp9E+tCrFhdl4AaE3JaqHZT9IWVLFuiqgyZatmUyRhKfdraHNxA==
decoder.layers.1.n4.weight 40 0.00890347 3u7j6Ojn4/rz7fb319jn7vDh39/z/8vt6e7x8evj2erL+9vz5urh/A==
decoder.layers.1.n4.bias 40 0.000942934 eVeNfH+4PEqDJsB0fHl+s9gBYR99rJ9ue31jy6OBu752spZKGJinag==
decoder.layers.1.n5.weight 40 0.0092461 6ef15+Th9Ojq5+v17uvp9erk6eLy6v/r7/Hn6Ovl7PXs5+rt4+nl5Q==
decoder.layers.1.n5.bias 40 0.000652829 wkF8JKJn0KJoqnWskmj/gJR6dm+rxD9dUG1xdDF6K4vMq8BKimSoiw==
decoder.layers.1.back.q.weight 40x40 0.00432163 lH+0l3aIb4mPk1CUjY5MYaZ9j49ntKWaaKLAdXpng2SVjJOvdW5+WnmBfmtvfmKPqFagqYuYjpV1XHlxmat3d3VrYmlvg6iWW1h1ZndmnXGNhIt0e2CGhX58pI2DbmRrcJNVi1yeh5GDf41icVxsmGdelmRva3yEWGROk5J5kFN6jqyWcXSIfJB+g2hilmp9lZw6h4SDg3yagHQ8fW9fh3ZnjXKHhJJgmWuUlXhjdnCgZZyQlGyvqqJ9qmqYoYd9hJaDYY9ceHaEoaB1hHaFeJKJZi9RhHl6lJF9lHtnybqJW1yJkm6TtVhznm1enpxad6fTZZt5XH6Cn38/k3RproOEgmxbjGJVcYF2n5pWj4mkgYapi1+Mh4ic2Jere15Qr4pFbW1YbbVnkoxqiZpHpGxWTI98QIpUdJKWqINuaGqxl3OMq5aqfqKLlb6Up3ljf3V2Xnl1nnJmbIhxeKCkgnqKjnRbfJecgGFNmVKJkJWQg37YiU2QN6x2kJVOgWCTgYlVb3WBY4pubpZ+bmWieGGCzpGUf4SXkI4kT3yddIB3im6NW5Byf256a6Zqf3JcUrV7ep96pIt6dLOhhXuFY6ZzhlhzYH+bn2mlkXyKy4uFlo15a5VRg0dje4WkhFuEkohzcJCEh4SBeKKNuWmAiWB2oaNvi0mXp4Znkrxne02zwIh6f4qJj4eSn05mboJ9fHSIVJtEiLZnlolziWqCaE98eI+TfWuFh2Bri3BmZXV/jpKJk3lzqZJZmmR9pH1/fn67boaA+o+Ng4eOiV/Ly4qyi2mMkXJ8lYk8W6GGdmuCe1eeJZR2k199sF5xYmxoYo+hj2GBfX1olW5meY07Y4d3O4mtkqp4pYRv0FBfmkB1naCifWHBin2bq1hUcGmWKmt/S2txm5WldrJ3l3dHhIpkaGCcooO5Yn2lZ5B2GaNajoiDlp9fPYCIkbRxc3eLaYOIm294mYB6kDpKRXdvfHCMkYV+iy5mYn2BTo6dwU7hSJuTgX2JoXtvXXx6daaFUE91j0B/iaBga4l0WoO5gaSTkY2knpTKeoamgoiUlnicm3Nsjnpxqa6Mg614jWEvUpFop2R7iZuLWnR3pXB2bZZggIZ5bHeVfJuogXSHTXaRl5JXd5Zukl1udG2UZAGTVZiBbJtnnFKdqHqFmIGVpZNtjoKaeUqauYKml4OYdIlukHN0iJBvlIJ5I4yDml+NbIuEp3J4lIOUdVOMgpx+pT2DiL5eb39ckHhpdG16fpmjpqWMgYJ4VJBfjHV/bW9ojJVspnhhkZNpe5OAZ5Jcn5qCe5hyeEJkcnqMnamHZz2KnIakZIqFb5iLaoaqhJFuZKV4p1mRgXR4X1ymWqeUfIedWpdKcW5WuZ2RamWrgIGWfZhiiHWKkz2MS2GAeY+Cbal9qXaHip5XrHNiWY1vTnGWZ36DsZN1bKFreHN2Z2Nld4KGeHFxcJNzaJCEf95+ell7nIl2e811lHh0cIyTiXJoW2+eYpxsO5uAkHyEkopjdoV/gp+MfJOgh2CdlXpBeF2hYHaubHCBem6Nb6WbcsBjioahfXhXm1C6hVtspW92cE1xYJRrcH5Wn5V4eJGHWWtahIinjJRobXlqlJdzVoCha3O/cEpwma19i0+Rn5KXnHeEapaJiEh2hHOEfsKKmHqFaYtvZluOb4F3elhLgFBNn22flJZ8eaSUcFCulHekaHmMXauAcIxwjcaVe250VG5Pc6GTiIqXrXRwsp2AZEtvdVtjjKVqqZCSaJ13cY5tbWvIiH6KmZl5a3BUeLZtaJuBZUaOloScZ6ZhaYmBY4pqkXSao2dMn2yDpWeafXikd3Z6iWVooJxGjH9eda+asYmTXp2LgV2fgbx4XVquiKiNn1KolY5/a5SUh3+gbFhdX4dWo3S5f3eSfIqAh5KNmFmwnGGmuHJLi3ZalGqPkoKupnp/eWpgTYGhtI95da5xaHBjk3licFN2lomoc4OcaGita4W/kZqUfUl3bGF1pWRekl6XX3hzWWGHZ4N9qalygGKLfoqMjDOjW49/jWeik2l1hamit3aEhYhdPZ5uWm94YV5gipd4hF5ic3V1W6tWkZGRi5CjhG6kjXhxb7ONkKJ9dICFm5Fvd5dNfnqapg==
decoder.layers.1.back.q.bias 40 0.00189582 Xn/kb15xHFABgESiaGWZO1i9uO4uamiRWYaA55bAcKWAsa9teHGqmA==
decoder.layers.1.back.k.weight 40x40 0.00410239 kXGIm5iMim93gWnUZ2mNcYmmwZihemaIiYhEqEKPi06hVGyHfZJ0haODgnFskptHinWUgHd9aXJbYXKLc5pxlZyIxpqXZZySsYJzh2BjgX+AhGRycaBgn1+lZm+WpJ2GdI+CipCPonZ1knensmWueJ+DaI5Uf3d6eHGblXl7aKBpoX5ViGlhgoFMrIyAXUh5W122epdTa5ODaqShVqOCbpWGW2RzcmyNboNoYn9XYpBoRJVvhlZecGl9cHl8j3tveppzbWFnYYeEnmp1Uoibb5Fwe6SKc6agdndfkYOfxIykpIV7to+vkGpiXE6DmV91cIGhlppQpmuYl5/KX5t5hIGEgZ+EnYR3XZiAXkmxg05ZcVRwaF2gVUygnJuffchsnI+fwoBbYHx6o8mhdo20T4CalFpXkaKWlG9RjIFLdYxve5Vll5JZTXFoiqZfdmh3c4GHUFhgNWCYl6SfbGZka291coyKfHhRgoB9U7mkW69CdF9McXp9iLyDiYmodUN3jIe2b3RvaWuOmH94ZoJbg3eKcVpygpKEw3mdqI9fejiHppKRdIRvf5mRbl9gjGkdVXuFZnWVkoVnlKV2f5eCfI+ipWXJloOvfodFa4mVWJ59gnF5tVtqda12fpJ8kWeSl4NgjFp5aaF4e5P/PDJ0ZFuOqHyJnH5XcXSedXmbnJyaa4uAmohloYSIZZK0lIOVkoSOhV+sgo19U2eliJBdgDN9j3upe2dElFSSQZJ5XmyUf6xpjIR0b2t9TgGIR3rAh25OZnJxkneVTnFonY2OWI6ddYufcl+GdZOInqVdmYmQhm6OsnGIS2ucWGdcdpVWwJiWpnOYdbg7eXyMnpRxXYuFdVuNjXJss4icNdOPh1BSf32Kc47Rca95jo+Ag2bHblh4cZ5YaImDilFvh5NwgWmFp/1ye5VNfm1ujFSUS2CSv2SGc3p+Tom6lGaNhYNhppFecKFfmWePmTvuFpR2knKVfmqNdIafbo1vdoWQRkUhWGSAaItcgm1miIhqon6QeY98OpF9o8uojpWVd5VZfniGsnihnkujYZKHeIiUhnx7fqWNmHKZfkdUc6iHp2GtrYCGgnZkuYp8sl2WhHt7xnNgVlhZnHt6ZYBWZ2Ken1SGnoO4Z26LWliEqq1tn7B2oIJnhVB+qsFgbH+Hcl6XmX97kWhqethtW2l+hIt2d2OQkJmwd2RqdaJ8jaBvmL+erI9hY4l+nIpjiK+Ul1NLYI+Km4qhemi1h3x6kXNjjpZPe0VtWVhZu6Ofk7CDo3+VYlRuimCHXJerh7m7dXShU4qCZYd6pXyMWJ2fhFBzo6aTUXBkmpKCf0+Cm7R1anJpm4SXhJKKpKSKtp5mUnutdIppsWqCkqlxe5Jdp4V6fZt5gmeNq3FwaaSco6bChIJZmneZhGWKrnOwW6VyoJJ/c19PeK9taGlifWZ3YYSEio53mm9knpV7hnl6jH+MkUeUf5RwnZxSTVODZ4yuV414oGV1nIaXdxVxp398n3aKiE+XrmhxfW+wW2dfpKNdWGyxjGV3kn6IaIprW3KMgX61i091eJ9njra+ZnxbcoR+VmaFi6mRjnq0lXCok3uRemmVj312fYuPqptym2VRgpVqR4Rmb3nDlY1sraWIYX5XmY2fuXd+a2J+ejZxbmOBhdNRjX89l6lbjk1qYoSMfJmffYlthaGhlJhWk5GZe4amWoWlWH5cdJpZUGVtqcOpoXCRZmVgWqCep4GZqHmEn5ucb3luhHKek56IlY+chK+GcHtjg2unUKptq4OXiXlwZbafi3xkkGCBcrukXI1JamhnaXdgg3uGkj1Sb6c/XEyhZIVzfKR4PG1/lrhzZbCMXKCiq8ZrnYqAgXtwWKeSYFi/QoRvhKGteWpyb4dwbDmSVVtAVKJkfnXkSIt5d3uhnoSLbmase2WoypdddoRNoZymo4SgoHppl2liRYW7j3+zenx0VWdvXYZydiF8klmceq96pYOUdJmlro+Jhoxykn6NgH1phluTmqdJTqt+anFXjX60dX5qmIi4bTt+f42Ke4+4nl9zfdx4sJJzhl5ueWJSoHyHfmSWfW5ij3CQW415fomDc4Gid4+nkJ97nnV9loRXZp2GYWdmvcpQc6hmhH2Rng==
decoder.layers.1.back.k.bias 40 0.00120607 WchjEtshzdLmyQFbzH8LLaAa0OUK5TBDfUpmihGf3pGa1qfZgLVaRQ==
decoder.layers.1.back.v.weight 40x40 0.0025515 jGRMop5iZ0VmTSHFld0vTUQ0b3lVepO+a3PPvM9yl5jCQXZmVs8jXWeZSXl3Y1RgZcC9f2twr7V8hYU2hHu9yJKjd3hCNpZsjIyllpPfzCmCb13AvB5mhzLYl210d8SnZKZ8X3C7w1xCRohboW5quXtYaUlpQn+8kk23bnmUbWlwXlKhxF6KgG/Qln+DNZGkY4G1oaEkKOlxaEdUj8VFWZ6BmWZLvnRvcCCmnbF4iapat7ybSm1Wz1OZwdBpVMBRISIudjW7SHBeqVqFn1d7YqWerJdsdryrYmCejst6QDqff6SIXK19Pa18VzWDo697ZsdTcpO0qMOrd6hGuq9LTqNpSom6qjeCb1l1yYNgaRhke4p1Uayyi5dyUrqNOnNVNal+bZ6RXmTDcW1ifM7ns4BGnC5PfYTNoL6rtXumc3qilV9gZ3pGf1uot2CouXJIkFBMhbOSWajClaVnpHeeW0OauSuhj4d5a42FdXmkk1pEm5B4epBbdKs/lMNZXO18Sk9abXO5abWBS5Fyal5Vb7SvlkFEslvgtlWQeUtjtJyFbkxx2S2JjGjHjo6bYlx7m2bXtpCdj6lfdbJOkoxmkoJ8Z5p+bneBhzdM6IeRsaBH/5WLiY60YYKVtMLCn6ulVIB8YH12f4RTgIGgpJ2rjzdxw7BAZ2FkUXJJVz54oYlXb26fZIfDZppSS4yalEZnl86jYUSwn45Rub1gsm2NfXU2iYV6U4Oxj0F4LSLCooJJbFeQixthXmqLYUV9fqC5pXx4pS6ad6m38VFiWmCITWdGRkCwbKuJZF/Rl1FzZ1FsqFZnao2syF1DYnJBaeKUj9BilF+YUTaTj1ZIxn41QpWNsliax6KRkJuBv1d1U5lNjldOfbSKd1BRnsg+j3tZnEE6k0p7W4hVYKW0T11iNoW0XVi6srqorT1jZGDHaoZJplShk3uQpHNwhpqiZ1KRvk+Lk76ok65Na3FeiqCBcZhruzeUOx9Ne0Kqupt2TYd6rLyAa0OLgVGEo6WuGmhEpWugJF2Yr3CMXX5pWc7HNHm8aZ2Bss9AroSIeJJYWGmLXEyUhGZHr8IrYLlFS151XoRnaUVBWY5p0Gqef7m3tXZNfKV9m39QtGHRWFyMnoSAeo1/kBddw8B+sKK3oUI1WVVkip+boHKNqoyem3SYc2WJZVyPuaBftnOtX5ZYXDaWaFnefCQ3hZuXuaussM2vm3twoVFkYXgtW1NlVLGdmuGQJm4tP1IwSGSdv8FBWoJ5isXTfZyriEh0kbuhRVqxWcWkj661fVbSazCwrjV8PFWls9B2RFDcZYueg7him35KQKxeZId/s41lgJGLV7U8u6qjpkcpZIpZfa85toODP5Jot1hlV4N7ZGSXzLKB0WeeyiBjV42/sHVHgkyJPU5gOaB2ZJpXjrLI1oN4r6OlqCtksaiMho5bm5BzX5C4O6mGZa2Okm1ae1WYiomfX5zisYChfK+LpZ1tsrdGbMVbiEdirMG6SVWBaXeOXKtTdbFX0mhUnp11YkQro25FjVKkgYA+PcRLaaFZVr67m51wapqvm5+bl7e1qKJuRMKrZUVFV61xpaZoM4myY7KWRFu6W7Ba05KDYKNmjnpmqcqAWpQ9XotwhYKHaWxvW4CxaWecVZRkgbCNaYV/dYuarp2aT09Sm4NgprGJmJinZczJoD9+j4xhmmtCV0W7hnSAjcyNTXo7Y6a7mXCHT72FV0RnKmKfJl19jY9Yga9qmJV7VrNai2eujXJybo9dE72BY1RxbBtJTIxOpybmkkVg44lYdWCYyGa4VmNVWWrCaKRbU1lLbiq7kXlIsHlgVKCBfLFhhYVOu1pxlzxWqICbSKOuTXeno6lUikyjfdKVXLRyYJ6krrl9gm5oWb6bt1fPj2RFmpW+jW9ZcsGBbkamx2K3R4CSw4d3Sr+VNLFfjqLCVFtJP4OfY0y4Yp9OhElzMDjEgVg2oJBYhEeGrcCZvEaGjG6mh0uMinFtc5qhSKCxo3p+flWmtphft59cZJBhHnCsnalAnGe+fIxiZWV9Vn2ugmazTrNhVHpEicR5t5S0oF+oucK2isBCW3hyWFSr1l6meXR3sRiFvX2gRHWSJZV7R7JbYIFgY9ayfMHPp2DBog==
decoder.layers.1.back.v.bias 40 0.0013648 /zCjS5Rw8Ki7qscgx7dYg6O40ZiMHrx0MDMkk7NbU8/GckpGHZ2cDQ==
decoder.layers.1.back.o.weight 40x40 0.00249753 h1ikrqmfqnxWS5+RP3CRzK2eM6S4THNhgVHLs08uh7FUoGK2vJeEoG6ZsG2zvJtlxJ9fb7RksPKVj1SXuWWnV3CUkKdhXriMXXM/o8RkbGWfaHms1kKCYHSpj4qrWjl1hU+SP6ieruuHbp1uXHdNonvHeX2pU4GTrVaDOb2mRE5XwnWKpIO9mKmuZp1QRy5uYI6MWrKwZWWZnqVoMrbBeqFCf2tnjblmWV5SVqlJnbNua4Scr3yask7RuVqdfYKHpYpGsJCcdYBDWHE2qIGlcW2ha2Rtc8LAWoSEknaNqotovYtYm3dhfszYVrAdka5Iv6UutvxcUlqMfGkqS6KJcJW7f9LPo3/rwKOVZEyLV0tpgHKMgcubIGtDOG6ES610nsqwok25SZqIiKWRgJ10vGNt0K5KrXVaWo1Tl1+XkVhZgldShGu2V19PfZ1tc7vUa0s5x26kYmaScb2uNFBrhXx9ObKgiGBhlkqvhJpRTNNoxpBjSKM4WX9asi6jP1xsuhZ+lSZabF6LjzuCs0xgeXyPUZi3wxswYpQXO5x5xKeHrXXyfWqZl5qnvDnatrRtVVmAsW2LsixGmWmpn29huqBmLWOvqbJboIC/qkuRfWmaaT6xz1iZVGthaJdUVo167J55srM6f26L2ct5RKZQar2G6wHBn865y1WvgyRisWKiVkGPfpNLOZ2iqHFErpyn3ZyvsWh1mblho3OyobqRc3Wh2nChTZWSQzGHPoyljmMgj3FRcnuLjqA/gmSae7TcU6JaxT2WY142hIMtoZyvwj9ycTehWJiUmDt1p5Orui26wJ9vmLZU7zOkcbaUTpSvu7zOsoJWTHONpH+8h8qom5uAzlicX4+AWrSYY2KAsGeIlEVtQW9WaEB6LTfYiYRcdL6CuEeeu3WtMZyYtF2GQIqrGDyOgnXk3b2LpWhcrXHJy+KGWXOma4GnJ6Khm4lPk0ZNz29MfFtmOZdToTiRrXh8qKa0a1S0raDdQ5U2ZqVjO0yfiFSTZnbbbnikbJFvkYxXpZB1oLdkOUg2YGRWXMZwkayEZ6c+qCtae4mA0Zlfj4pUP41gsmd60MpXMpsqr4GipGbAfWCqoJ1rdo+Km2uBjUpcV8G4Wt3/pFhmueOZPfu/fYlJVEdRZ0tzvS90ZFq2oVdKYYdii2TGrjRZpHl8ylpqtZysVJBVo4B+wFxQXZpGXEhOUU0lO01lnWF0QWeZZ4NtTWyciUBUTs96T3+An6GWaJmRXpBdiICEvmOectJBgJ2SMYd6THrPg26jZ2aPWnuKR7BNvFmOi1NOQVRFq1xcor9yT3dEqYiYZYl1VIptij+4zbW+yptwjn29pa6IjlKsv1ZjjYZ8Oa9mKWdbZ4tlhlGIW4Kvnpg8v6iumTSHXa1Gf4M/hEw83mx1U4eukZlrqa+ARlKihkGJSj+lrWTfqZFqV2GWw4tbfqc6tYuXlTpNJa+Ir12Vr7CmsHShSW2AOYFkq42TO0jKeeZqQMCacDc9OJqI05bCU6zZNaBRt3WY1MNFbdGtbHHDu41u04qqZUhikZBrc5JCqFewfIqolV9RUDzzfIY6nq2BP19/cnt7Z1lcI7erZn1qjXLQwLl4rKhzYbpl5dbAaUVfjlKOOGdrzbaTgXMhYZDCvo1qVY6LciRMZTiTi2ibYzNX4HlkyY5eyhCYg7ddiLOnbVdKZTO3p4lcsHKJtpabhatml6lOTlPMYU+VsG9udmerl1KjfnZVaT5vbq6jVGfHdoqNvpltjKmwgWucW7iDcY9RV4lWJVw/e5JJX1hAsn4zaquroYeafHaqh66Fh0Jxmn9LnXtqfMOlxsNPgi6jQqGBcLZtV4O1NG62yYefgIbBwJhMo4SQeqiXVUxQdpi5Z2lXgl8qS4y7pGSZRINGqTtpaHRifUaUpV55jMnOsU51NGBksciDTtFudnKfL2hUtpCEhXa8epxpc32FZmSQh6tyUWmmn5wwZW2EfKKJQnlgsJtiVNQ+Zz6mdaO70zqjiKNQa3hrc8xKrLJRhTZorZSNa7+gubGL4Jc/dYNLa3iOMn5VsrJWlppmGY2cNaJ5gZeZh2OuUGWCeYV8gE2taYy5cy58d5StXLY+wDEkambSWWihg6ZlScc/d3iAuA==
decoder.layers.1.back.o.bias 40 0.00151452 VIdcffCqlRtshpthUTFGZDxgeTqEpWRPKX+9zdGKSQFi3FN4VN/qNA==
decoder.layers.1.n6.weight 40 0.00982127 9O/i593f4vjz6ufw9e3a6+/j8ujq6//q6ezi+Orz7ez05O7m2+Ts6A==
decoder.layers.1.n6.bias 40 0.000725319 h3uz69bIJHp42VTKs5+IRKgapElbs7tLXfOzkZVWVz52rp61ATZ60g==
decoder.n.weight 40 0.0101953 6Ofz7ejx8vPj8+vt7Orn/+f87Pfx5uHo6O3l5+jr8/fg4uj76+P36Q==
decoder.n.bias 40 0.00132364 Krd7klmn72mlRUDUZNBBO3Kpw3V/jpmDuVa3r7S9PXNpWRT/diFKVg==
decoder.np.weight 40 0.0091446 /+nk7erk3+3u6d3n4eDZ6+rm4+nu4+ro6+bo5uze8Onk6+bs6O714g==
decoder.np.bias 40 0.000577298 dE6Ns3RlK2ZHwBmSn5iSZKaUZm+k/6EFhsRIn20JHUSmYrOGdHBfyQ==
decoder.up1.weight 32x40 0.0033525 XW6wX19wSH1vrYd4fGpjUI53YHCZmndzaq2ei227eXSAqohte2iulrROpkN7gohroXpwXaGMYJ5rmq6mfIp1hXVfW5t4hJeeVY6NdJJ3aJ5oV5Rjk4t0k4h6UYd8gGBxamCgo8KOcY+fa1uchYJkeliVcpOqrL+ePFKqtIOZfltsjHaDd1B8mbxiZVWqnq1HkJ9QoqN2lG6crK6Jtp+TdK1omo5gjIGlkEuYfY2RbpR+cW6YWXhbfpNtnHmkX1m5bGVZXpaEbF2ma5CWosOCeclyqX9Zm6BbU3R9VqdekmZJYXGhYHiHbWCRXn9FkZiZhpmebVNne4aPlWF2ZWCTo2SghLJ9TGqZaHxegKRqkWGNeXVZarRJn1C+mE2SdFKOrMdqjH1lXG6YWWhjeoGGW3ifkFV5pnlJjYR3m3aAlINfbGBNkqJrbZuJe46ZY5NkT2qRkmeGY3xqi2xvaouucp2ffHZykZGZoYN4f1R5grSWu1yLrKySZWlvenN+pWB8a6uemo18nFVdrniol1RzYJOufJ2Zi2m6pnCFfEt4mop7epGfZ15yiYNyWYBnZ2Oil4WDgm7DZIBuf4JYrGuDhNCckXJep3xSnn2GZ3l6hZY6n7NjYKeIN36MS5aXgLOTj39manFtb6uJXZpNYZqwjZVubFyYeHRtonxnma6DWYikk5ikmGaEg4pps0NOa3WQb799qaN7eU9EaFJegYubtrl1qmWBhqBTVZFwd2mOvFZpla9+OXhxZm2qkMBBm7Sqam17qWuekMaqcW+ReD1FppNimqBZU0p+VmeQb0uLhWlVi6mdfFB7XnW9bo50YHFdmIh5c357TWSoVnuMc1dPY51YT5lTtV5hY2uKmmqLZ569bnM2Z1KLjp9iWm+OpkyqmZGBjWqqWZy/qYiJZGR6o3efbH94gGp6bpCBY01kcHN/kJhtjXRnbI1maFJugXFZdpuDZWGHh3Z5k1izl3yCRG09aKRUdsN6XqKtUpCjXkZPo32Idmqrd4Bzf4J1UHp8fWuHQ7FWnL1SiZt6lVJQhKFHYnKXdFGYsaBdoHazg3wBo359j5xfkpp+obBUjYVIWnZgzIukcamStnZvM3Kbg3x5ZcRjmatcK2/SZmWca3uAe3aZaoRMWlRKm5qkeo6JkmVr1IFTkW1zw6a7bI6QoVWBj5iSjnB3dZWVr3Jqi2ynfUN0iUWwspGbhjs5m1xambJmx21nbWhva56caIFwS454dZxTdmFUbHVdf1OIemWLXmKrooqKkm6opYyMdV5s2HNgvkiRsFluW3ubhGNnsKdycX13ipA4aneZj7iXj26BnLk0jWdop5ini05tZZm7ZaFjU6ScW3h2jXKXep1hfJlzknOEon5spGFlp55wj3G6plZWlKlWc6x3imFajK2HjIZreqaijZOAhI9YVI2hn311ToCBtoydomhexnx/pkRLnYhhj3CTfJuQpXlbhVRooVtOuX+dd62zh3lrvH4rfqBuVJijWJtRe2JrZ62IZnlujq2ic6COdnZTZmNpj3RWZFObVae5pUxngIxXkXKmUIBksYJhmmZgq3OmeVyThaNxaJCNjZBUqGlXfKOSeZuFTn2Si4iBkZhGYUeXgJ55h35ia5O7jKaqg2p3dUdaOpt0gpuqrp2mjXZ1qpyfx3l2rLF7gatld1dri3CMW1+3j4mli5tcjcQrlLtrtFSnfW8=
decoder.up1.bias 32 0.00131931 wXAsSIJqrQE3rehPbuatY0VOD5+Omr5vSGxS4TFZYBQ=
decoder.up2.weight 8x32 0.00538185 hXRvcp1+hYhlaG59npWSaZiCZnlRenp7lYOgm5SKaYmEnqK5bntqg6BdbH2SeIegiqNtgZqDlpiiZnKiZ2eJf7WXf0WNxZOPpoN6pG+CgJZ9l7GclGRJozMBaph2cGRYnWWbXoqpkYaAl6GmmZBndImKoJB6SGV2Vq2ijqmZj4XAgY9qYG9qe/2KnGR9Y3KObMJxdFaEgaKVIHNZf52AlT9Po6Rzi2yxsptkUH6pgqSbXWOcUn1xmLRZU46jmmdjUWJxRHF6cXlyoYhOXap2lGJoaYRuZLtSlK5/fJ2Zi3iYUVhYhVxwcpGTWoSOo3hhdIeelImCaEtYmE6BkldkjQ==
decoder.up2.bias 8 0.00159535 sqD/zRtrC1E=
decoder.skip1.weight 32x32 0.00379852 c0mpQ2B0brRrgeB5na2JaYBdkKIXT6ptdJ2LUa+SN5VweTxEjmyEkF+ekpWknod4SId8i5Q+MLNuGJd6b4qfYm2roqiekYZieWO1jW6nnJlRbHxpf1yOmpKRZqyJoo81WJzAlJh8dHN6vkxwpI9rZKdldmlClZN9wr57pBNObJKZna9mbK+mcp2MYpuXm22SaX9nqXqoc6p9a3h8dH5ul4k1gFZSrH1jYoCRgI6snXh1gpCqmnBLjGRopp9cgqiRoo9to5mIrXJ7nmd9V32WcKN1e2uclqmLZbyvk4SamY5ha7WLaGVsXmRUc9WGgETGY116a1pOt0GPSExuPEVoqEJLlRphazeJjHSmQpKAmGZvU617QhuPa4aMYDy7pVdmpk1+lHCIdYSVrIhIRZOinbaKbaK4YntxXrCUqI9xRXNOmHSoTKd5tYt5g1GKa4majIRqibN7fDeWw3FpnZykLpF4jn1fm1lwdrM/nG9onnp/ioe8lTVrlHN3emplnImjiaSKnnFSnX+kn3F4ql2Uc5V7hHuchp51XZZ9pk2BcY2IVYhiUjOOp5h4lHw9YLqmYqfPiJuogrtKfI+RonWQjaY3iXKqP6izcq2OoV6RkWF9e5iderB2TWJ8fz1vWY2FtaKIaImWrG5zhWWLdGiDm3mZbV2IrWVfT5OYm4SehaJni1ZrxUJdeH1cnr6NaG51nIipoJN2lqJvn5mHsoZQXps8a2Q/f4I9eo2dHIKSmXdMpI9QW5KOdaBBZrnKq5NSkVWlTK5ZRLifgXVcw5aKYr9yhoeUWY+Gg7JLmk+AOzK2YWFWiZaVe6Scmcxxp617dHuJUZG/jXZ2U8B/oqf0YHB2dG5zsLmJloZNvXu1nXyeXVWonX+AjG5dfXZ6r1uZe0+Op2SEqm13katubZA9oJ1Nca5pZJhPaYY8fV1WQpFnba6AdZKToH9qjHsJm5mnoF03tHammmiDiEdYW5pMS4xadERiqXxVhpSqZc1jko2fmnKgX22JmWo9hqeGc7qKS4mRw6aCQ0GCqoCGqU5fPLpWHJNpfZqFuJxdXnN+jMJCi1WrvzVJkoMrT1BcVWBSk7yz11R2SqZjT05MZ45koZeZXp6IlpBpmFZAiFOhYJ6gsq6ulrV0qFeOeYR1X3OFk3tGm5iVgotz0HaYiJemkKaAeKF3bomuQ4vCiXBfe7iFqY2Bp5pbinqaYaprYLGlkXh0X3SGsKh7gIKpj3N8Y5hmiJSDYFqZlWGKblpPa5OJenRhhbJqT6J8oKCjtYY8f4NuVaCXpI6xZWOZUKF4tn+hj4OUqqF9q52ArcFooCdqZ7WFNXZGbXB+XW+ZWVddgYBolEx+sZ9zh09KSkcBdA==
decoder.skip1.bias 32 0.0016286 zjWEv6o1Xre9co8BoCXcyo2tfE5ys7W6Pcgvb3jdazs=
decoder.skip2.weight 8x8 0.00684138 jqmTiqSleX2Wjql6q5ORZKFtiHl/AYNnkli1dn+Kk4WRsZo8q8xoWk5ujMOjRlO4lWmHrGolibuccY0unS1Upg==
decoder.skip2.bias 8 0.00263798 c9TJpvhaARM=
decoder.u1.weight 32 0.0113628 6N3a69XY09f/1dXY2s3a1tnm3tPl1+HY7ena5dbU28c=
decoder.u1.bias 32 0.000937796 rZW703yBhr7hT2eAzlRJt2fqO4ypTHmgtnSQ/5ZlkAw=
decoder.u2.weight 8x8 0.00697354 U2bDk4taVE1auE2BqXOke4ymplWfU4hUbLSmZtaHtHupcLKYQ3+DgpNqT43/XUCJgkqtnTRZfn9rpphm4aTihQ==
decoder.u2.bias 8 0.00181168 /+AV+DbdR9o=
decoder.weights.0.weight 40x40 0.0040624 oIZnja2Pf4RruqV/ZlKAmGR6WHqHqYlLO5JhgpOSeoqfiIo2aplsgGmecYiRaVqJbIKAhLttdpdebIiJTKOYpKhqbJFYZGWEd4yrk6SFX4N+cVxcnV62SYZqiqOcnHKkoZOecpuTcZqXjWKDfH1qmHuIZ6pqhm5zlW5DcWWK2HRoU1uHkIl/crDWo41Shou4jXirlLR/k5CaYJrgh0gidk+Zj3RgsYKfqjJ0s3SvX0x3o3aHWX6BdKuCm46comd4cVZkvYd1bKKJm46QT5FxdYN3cHVrnVlai4WjoklOhZWOW3COno2aWWxhdp2ObV9oeHxNblVxuKtobmWbgItwe2WCks9Tqlt1l1puRGJnWHWYpGWBq5GQfpxkkox3oXJ6eFxykJ1MemOYbaObbmdxg6VVZotUcW+Ki6JzaFtbrHWTqUa0Vka8dHyMc45/ZJmCj1OhqVN9YamHmX5sj3t9j4OJiWKGiKhMsXeSSG9mr12We2iHsahZX7itgVtsanJ+aXJhbIV+Ua6Ne4ioSHxSbGGdXpt0hm9Qklxpa2tuYqeJh6uSimqMdKNkp5WueoKsoGhbwIVdTVVyf1CNtkObXl2ecXNyg5a4jGKokEalb5xreVh/aGKHkJ1xbn92j6lraJB1jUpstXu0YmOKkZiQMFmHpIZggm1suk6BemJYczN7ZXONdWZ8hYKdklZkxVxptGhRrIyYh3mRiqpbmXyXba5okqmzr450bm95rnCERo1zlGS+c1mHkJ1cmaKPhK2QWZizqVRWb46PfpBrjVGUZ31SX4Fzp1SRZa6Vi2iBnHF9dopUjplbcm2Mn0aMilmmqZqljremga9zaV2rnndQXp+Th81zl52Sj1BejYNtq2mNj3jHWllfjIBFgnt/YJmZrG6eqHJnTWytnku9gD7WjpJzZH2QnKmekVGsyFttaHGCgXVumV9+m4xrXKRli6+Rcpprc2CUoYx8ZGWZdHqRQmuWqW9klWKSiJqwpLKwaoaIimerhY+DcnlzcWecado7boafy4O7Z2y6c3Rmhmy8pIC7cZi5ooLeZG1VvEV9YopveZGRS5SwhIxUiV9xg4hUf7mmiV9xZ6aBjbCbs58/nmxhm5GKjE6IcoelqE6anaagXFCEl49cUlZqi6Kop4ZhtUaNrGmOaCxwaouYbGuRe41xjpiAkaynrkVSk1V3f2x9ZZx6e5hjg7Z0jHZpd6lHY4hQp5d2fpljqoaPXKJyn4hlZn5toHOCWGqIiaB7qJuwj5aHn5+PfXFzZGt4gpJuqpVujp5KjGh/fZWHkn+hfMB9WVqYeaiSaqN4TXB4bpp4ZKJoXX6DXYtb15RgjG3pj3kl1s/aTSVwtkDpyJmta8tOiaZDXQEIZ5ubZTZ7t6Jhontxk4JkinGkl3eIbqTAqGJcgJ55iHRlpnZZZayIpFyVpHF0bYpWq1rJaXvBhMWOaC/4gb6WMW/PZb345HZCrjxYxISqJjZismd9bkLNn6CjXJBkSKyXYX+mh6Vmk4+plKSPa51vhouTZ011YHFxh1triJZmnWuep0SJqjGrZG95il9lkGuJoWqipm6Dd2mWb11ZjUeXjKRrjnqYir1cVLtnVZpviHS2olN3goVYoWhjnEhtX4xzbpKgfHKJkI5te0u6bZB6a3etmIlTs42xnyF0gmOsUik/cXyjeLCHTJ5Jq4aRo1c2coRWnFFsU4pklUudSF+2Z5w+o6FSm1FyjauwflNhgKNfjI1tl32SlIhej6yYYIZ9h5qLfYGxoGOWZpKPXHVcmWF6oG+idll6jo+NhWh5smFadFp1hn5oc31qgkuXpXRVSr+SY3pVjpy4XEBa15C1c0qfTZyry2a9qpCJrkuJSWyClqGSdHFablBnfHmYhp2wlGVkhmqcfFlTVmamg5C4cHmYnIFxb1yIanpPvW9fX4anVVJgosdhK5FPX4x+s4F4moqUrIB6XE2bllekdpFdkot7nW5/WpSwY42WdHVCp6R7mFqTlJGTcXeFnmt/XohQinN8Q5mKn4KzdG9+xYljW1OCg3mmeJWbeYSPW7VofYdhZl2LoZZ2epKblIxeem9+Y4JwenquglNSl5JGTaHKobdMU3+Fs5ZTYZ9kl5Cpa3+cjmmqsUxKsg==
decoder.weights.0.bias 40 0.0015879 pnY6as/ySUG8fO+Qkv5049G9WmHOiFVcJiXgUcWXf45mdKIBTK6Ohw==
decoder.weights.2.weight 8x40 0.00504624 VpNrp7SJhZlgkHxklKh7d4FZjoWgpH+JVOtqtkpQbqV1c2l4qZ1bYV5mSC9zXl2Vd0VWf4Vxj15hj41gZGCJjYmFlbKZgmp8XG9wSmWWem6OtWk7a2iXvHJdZEF3fF+PRVF7j2+MiJuDyISsbGyDZ2OF3ZuHXsXdc3aJU2toS5VZmGRpX4dbYGVlaYx2ZmpfdVJkSmdifGN+coidj4CXh6dvra1+cFldlayRf5J8cqB2oaG+n3R5e5OJkH1gaaWLgXBsgIelfaKEjnWBe2NsfH1LVqmOXmpfmHBkQoGKYG59wFaiY4VRiVBUdXqTaHWEdICMrZ6Wn112pYh6nqKfl6J0naafm66Kbf+H0pFpn76Ii4iemnxysXSLiIlzfnhdcomHc2ddg498VFlyinV5f4MOd0F9gnJ3aGxPmU6GdWI=
decoder.weights.2.bias 8 0.00140452 bTqjAXJmU8M=
decoder.score.0.weight 40x40 0.00405734 k5O3aI5Tjlx5kl6MoKuCk7WQmGmahViNknJkk3F3aFJrrZBmpKliaaVVgYXNV2KTYKZ5eGiCnpyYUERvta54XkuHo1tOoIaKsqJkc31Nh6kqaGFqwlKUVHOAtF44q65YuzijXzWfa0yp6opQj4N2tG2IE6ewQ2FAo6R2npuQVo911Yp5iq9xipKQhoumhJahj5h+hl9zXDFqgl5qhpB8fYZ4Y4mUMOWTamqQd2aAlW+XiceXa3Fhi1iydG5vYLbFko8+hZxwdDvQloycpVqko1GwqI5bnNi1vYNvrV16H3tYkX5dTxeHhMd6iUGvnb1VooSViG9xa2aYsWeHaIB7eWCOmHabbU10gnaSp62PUVVZWXWUjnhwi3BPZmmqkX+jW9Rna5Fzq4uaU2Nwy7+IdUWLi2BGcJBih99hdGx2XJB4jGBjdLihjlqAQmyJlFB9oFZafceUryuJXmWvurRQk6aPepFZb4emhU+bdapqgHWYl1xri6qchoyVcWuPcXxxf1lhgV5bd4KOl3uBbqB5lLZvgWFOrpV+mIqWmZiQbDFIdZRLmoCMipt4fGd7kAF4vKd5Mka85JBQcUZ9bGegj6hjiGmRkE1jU8fDXj1trYx9lZO3e6F/vZB7ZJqCknhMrkjBdk6JsHhdgWOug4xjM4TFtI5KSliSllike495W3BdaGfJjXZqanaCj3qmfXVNoXGDg2uXfXhpnbKCRZN6jl9lkoeroWt3f05x2aViZFh7hnCIjYNwuk5klHpUZp6rfjA5QaV7qnJjnl5bY2eSfaF/eYp2qKq8eFGxZmtkaWGTk2KTkJ9ea4tspYx+kVqZW4dbZ4eWW4NndntcooSYg42lck+KV6RJTbada1Wx0anXRleZc350pJOqYFFzf4mHX3dBoaYvboVepl2KZHSAc4VRenlzf19YW4ytmW9ziVyDc3KVmY9+uV6UgKl5dWR8o3dYbpFuuoBXX4uHl1ueXMyTup17aotlO4qOUIuWeJ6Vb6yzZT4eZqSJgaiaenJ2ZY9jU4WSsKShmnqQp1iAn3qZbHRfb36HjnCUYKBhbIJzmHyhi3teloeqYlyfgX6Ei5qXqJZYa5yaeqmVYJaijGFchKl9fGVddWS2g3OKmHqCeXSLjqVqhYF3kHGLg2VogYuIVKCSUlhsrodfkpJ1nFqLQUWZnciGcZVyW45/UTyPf6V5im99aqCpfIuCjoehiFpPupRqiDPDi6mSTo2CqJqgZ4qsnXBAZFh4pZx1lYx2YnNseK4tarG/ox9RtIZkql2eu2hqXGyCsV2jt3yGal1/W6lsXD+Uh1aRiGlqREd/dIl6b3BwqId3uNCIbGCTeoderJN2dGCDhk3LnaFxk7FSjYd+O0doeJyqd5B6kpGuioqLgIlmtaR/jZWbb3thS5yQaoZId2CddmCab5eNcHOAhlpqkliOeoWOk16Ge2+rloR0f2qnooZ2go1ea3ZoQZ9bhIyPpnmRdHGEn4BVXppzfYJvaodwnnVZZqxfh7uTpI6UdmeaqEdnkpWEhaBmgo2Mg551TXJsilZ0ZGFVkm9leEdEZdyBZkpbSsGqknOBe1yDfnOvbIqQqjqrx53eg5qhcXZ0ao56lW9LbG99g4FxYo92hYaHiadXhXBzi1ZhaICGhYeLan93p4aKi1RQfGqrjJOSatyMg6B0aZZ/mj5SrlGZZniOnG+XY6+MfNFAXnM+rW7kOmCYZnhmo3psjpCFRk3BXIG2ipaPY3RotGySRMdpYHdFn5OyiXlbhZZvjYxzY55Yh4VqXneFfKSmileeeFljnElaarBslnx5lJ9dr6SRqI55eXqCk2SMnkR5h1mMfWBnmW59Z4lqa0ZVjoFjWnqZpqStc5B1g3SThJC0YJSKlmyGhJVmo4mqfZGhgmV5jnKKTI+ApXqShHZ7d5dVq5diuWObj3lXT5B9oqGFjpFrj4SPWYeXMGNjgpmIfmeniXh3Wn5ZP4+IU7ptRpV1VntYzYO0MmWDwI6BV7SBa0tQmqOTiaVxrLlFeFBibJubX1qEd3K7Zk6PiYmJkohNmIl4cZaMh5l3hWOLgIVdqT60rXqfcXhjjopsnkeGdYtQdHxdqnjHoHBAS39yVa+vcXClf6NTRVfWqXMkOw==
decoder.score.0.bias 40 0.00173249 f8bepovGoaR5AXv+hYkwY4ObOdh5oPE+Yo9o5rKvuYZLakGNSHuBoQ==
decoder.score.2.weight 4x40 0.00318084 gqVqWtnTR8upavmnU6dwYMGvr25pUMS2aYGSuIc8YnW8ZKBvt8lSsnjbg1fY/3DMs4JgrUy9WmSZlcKGpqO1Pqy1VHdZR35X30ibiYbYZ8Z4Sfd2hWg9VpeS5JJeaURL1IslY0pXrb+ur2NeT05Vu/lSxlZ2k0NgdJOhZrLYcczFXdDFaHJmhai/fn59i7qlV2WaiKNEbJasdaBY0cFAjw==
decoder.score.2.bias 4 0.000990218 5QHyGg==
decoder.visible.0.weight 40x40 0.00460335 ZlpmfXSPhomDhJCBcZxnbm2IloWMZZJhkp+Sb5SPjJZkZIKOmomdhoZypXF8iY5fkGpggZaBboqZf355kXR2eJGOepCLfGxmdmRoknZlW2qTdIaPhm2iU2h0knR7gpiVnGyAYJKYjpCddXN0joSNgmSVWWd+i5hUnnaeboJ8h32FcYiHipdVo2poj5dzglxYnWN6d5aJj2J5i1xwb4lia3xjZnGRcpJrfoJ1kmV5nnGKY21mg49/l2tshoqhhJGeiXGimIOZoX97llqcb3mCfWxxrHVag5d1aGaBhWCElbB1qmGakp5bd62AanBtgVeYephpdoVwfo+Uh11pl6dwa4yGeqqZpGSDmleiraJpe1d5bn5/f2ZlUGirfHGMkICkfpSHVI+La3N5ZEpyc2y2nYR0cHeLd1dkjYFsgGmihoZ+wr5sXK1nfaJhb51/rEA2RaikgKu3g2bIdam3haOzLqRpUlJfTk9Qb32QgpCIbH6bfYaVpXtijWORep5krIKAamqkoJaPnF+jlmKNrZWGfqOZfmB8gXmJpGtkaniSfHt2qXOJjZaWVoSRnp+ben9cppl2Y3SdkVd1hnp9h2l3U6GSeGeXkGmmZ5ynhZakgHBzUZiEgo2danuGj3JrU3OOaI+QmF6GhpWkmVyFsZaHh12PkpJnglN/jXGhnHphhXdphmCceoyalGWMcpqYlpWWkotpk4qXkVqmfn2JhWugb2xtloJiZYiNkISZd5dtnnBxhaKOd5+WgpN+l5CZintgbYyAoYKOY2R+a2mLiIN3YaxZf4h4mVN2YWmKYZuOmoGegFqKsYiJk26Ei2uTeVtggH9zkYSYfV+Fgm6GrIBcU3Cwp3xdqoR7gXNXi4x2e0+IgpWQcpd2UnpTapiehmxVp4prf5eJcnqEh5mTb5KaepqfanKGgo2Gd5ejjHekW3qZcnOKmmePgZpna5ulknJok7GMSx/AclXCW2CXj5lXLkrAmpSgy5JWrT2e1pXAtDShVWgzbHtuZX1lnVx6XWpUnJCQdp2mYoKcopaZkZ+Hc4V9pX6Gn5lkm2Jog3FkYV1l26yFIrBkNq5dK55Txkc1Aaakin27fS7gb4/mSdCwK9mkBD6KWDMtkHaehZKXh4yUg31ygZNyfpSglZh+kmZ9d3Gnk4ZtqHSEYm2Hd4qLVqNsZZCNgpqEiH1gXaiGk3l3aImcb6eFW4h2mH6WlplrimVhXqBzYGOElI6Ek4hzUoOfY52OapJrX4CNm3B8jHp/aZhroqBnkYGFd5RyjlxwaoyVn3uGk257Y4edoGGEfnqJbZpci6GbZJpjj5N5kFuDeo2YZoybdY1+Y5tuZZOKiGNwXIWCkXRyZWWLhl6ThIiaZZFuk3t4nHhrkZWmjqahjIWQm6aHc32kfHCeiG2bZ6B2lmuChY6OYp2Hko6LdH5ybIiggJphf5+MWV+Zf358k42DdJKWipVsrolypnxleHd3bHiGpo+pc2hfcXxccYGefGhpfI9minKBh4Ggb3V7fbR1lJlabmaNgnWcoHJaoVyEj6tpbHV4ZnB7mWt2a3lthoiTc5hbd26Ue4yDYm6daWJvnJmUko9phoqAlJF8eGmhiXWbf2ijgV6Zb4V4b3VxeJ1+hpBunoRwl3edq1yNWmxsdWCRX4yzjV1frTaBl1M7iLeIfWw/tpjFU6hZRcFVr6q5o7Nwn21tS39QaERthKJdi32HkXCZaH99qm2Acad0apCoWFKSbn2LiI5+dpeQc2SPcoxcdZ2HpIqWcp96fYpvUoNqa5CDW3ZzZ5mciItnmV9wbHp3kXl/nZqJc2OSYIJ9iFR6gYWQd2N5haOJZXOGf2SYdXifW4R0e3aTgGFrio6ZYZuUl42PpXZ+X6ZkmnOWgaCHjYeJfmKJkoRniIBmcoFvj3+BeYiEfYaWWZZykZV/a55fdXyEaqRwa4puUGRnZZuacIKOomOKlWSliGybk3dkf4WcXXiQZWukkoulV4WjkZ56iYiEgo58nJqrUHpqa5Vmil2GbZt0l5aBgI6Va5xqdmmMd2aAaWOheXWwk2WGgmZVf5eNkI91aXeEm5OYe4JsdoSJfXmca4KejI2brn50Ynt4fnZ/pXBRdHGhj6KEdJx+eYF+iJNuWg==
decoder.visible.0.bias 40 0.00289011 TmBkaIeheJHZyLN9cp7MxKFw/3Lng3iddq6ucJtqkt65WXx2Xqxhag==
decoder.visible.2.weight 1x40 0.00640039 goyNsW50jm65lp2bmn6XmK+ZrJn/lZmPjW+Jn52AlrmgbXWKaXGNkw==
decoder.visible.2.bias 1 2.50047e-05 AQ==
label.weight 5x40 0.0249592 dZWYf4icn41mZWROZlqebHNjlWpPZ3N7kf6WqYhg2YdudlmzkoKkZmp+jIj/RI57f5y4kqy1gKDQpH1rh6guWllphmphVoxvt4Roh7d9zNFcUaqbX4NueqaUo4eNbZ3Mr1R9+F+3uppHdHknkomXoJOPW32SXkyMeE9VVIHCZ6trindKdqSFrLNPc2mha1aydiqZnJReXLGbkpyOgoyAlWrAvG2NmZJ5jzZ9iJNTgXGYYrmPY3d7Z6KvVGxHan18T3Rfdsdba7E=
mask_in.weight 40x16 0.00354179 tpfBwobHZKfinrCRr2bcw8SvsV7Qdn+RXrh7sGi3ULc0iDltWklFa09NnWBOVGJ3ZIKEXkKTOiY9oypUGTKXMJyTcnjBX1q7t7exoE7SzmMsdHmKRC49T0AuOmChQHZ5YaaciHG/hW21f5VdZHxgUKt/rNWcz4OSw9alzNeQZ5aNg69f0JHA1NuUWY3DponNNUxni1eSlZpCP093kzM9maO6VFi5Q62jq2+HrmxbjGR/TxxUKoYnIk+fQkZLZEZiqoZvqsG2u8CscKTfuF2kl5+u1Y+oxKe+jGph06NsnefF2r65Y81SyYN11pav2li7aKfFerTJxZ1TqLnKsl2ikkY4ZzeAWycpbUVTh10sYpJJYU93f1xPWXi7coC0Ro59x3BX5pvQroaJy5fGtNZ6pnp8lWVSvmbZz6PWecCeo9NzaUVmQjpVYoh7Kh1hNjdvX2iPvWHAZppaP4BbV7S2VnGViHCwgFREZD6/gJNQl3B8Xq/TY89VeJhvZcfClHBfIjlNdkmQWFFLbYNbXXltWDQllTVlTKs2OVo/ZGqPbTPc12nN8MrDY6hnscNtsWrBnB5lXJhpm5+QhU4loo+TjKhkvaCadKllXrO9VM/Fv6ipVoiUnoCSLbSljUJ8XpU3vo2lc7KbrqWSu36qvouZ1Ha6fJy5cqiOp3OPh5FbpV1RXGMdIIijZYelLDlFkGuim159dydfcjKdnzE0gC82nndFjj1CXWVvh2pwkUVcdTZgPJRlq7imXV1KuGA9W1BtdScihDhGepJ8SltJEWafOfJqqM6zlrGk682vcv/Ky53fsXTax1VfZ37B2YSJc8ned7qSiLeLkdLBVVWRVJiFpQ==
mask_in.bias 40 0.00217326 aT+ek2BSwH2+/0jp8ibRw5HhqGakjc2yV0BFoJDO0xJaZfJJkSxVgw==
frame_in.weight 40x40 0.00848962 +XqDgn+EhXWEg4SCgYGEg4R+gH2DhHl9foJ9fIOAgoCAgYJ+fn17fnz0gX9+fH19fIJ+goKAhH9+fIOBhH58f4B8gYB9gH+Gf4OCgYJ/gYOCiO58enmAgoGFeG+Dent4foSHfIp+e4aDeHWJh3eIh3t/h4GJgIKDgIJ89Hl6fod9gIF5gYJ9fH2JfYN/fH+DhIB9f4d9goR/eH1/hXyAhXh/h4L0hId8g4SFjISAf4J7f3uAeH18gX5/hXh4hIOAg4d5hH2DfXp+gnx+dfCGg36BgICCgH+CeId5hn5+gYaHfIF9goB/hoF4fX+GgXx8iHuEhISE+IB/g4OHh4aBfIV+eH92iIx5gYWJfn+Cd3qHfYR9dnx4e4h9ioGEhYHtg39/hISChoSCf4F5gH9+dn+Cf4OBgYJ9fYKIfH17foKBg4GDgoWFd/uIiIOFeHt/gn2Ge4GCen96eHp4hIGHgHyDgX6DgICAfoSEfHx/gIGA+H98f4GEfXqDf4GDe4CEhYOAgX16goB7eX+BhIGCfnJ7f4B6eISBgXTve3yBgod8h4F9enp7hIN9god6h4CHjIh8hYOChoR+eoSEf4OBgn+DgPl/hYCAfX59gnyCgn9/h4d8fnx8f4N/fIF8f4R7hX6JhYOChXmEfXiG9H12gYh9eHyFgYCAfYF6hYJ+hX6DhYOBgYZ/e4CBhn1/g3+AgH6Bg372hoGDgHyDhIKCeoCEgoN+gYB7e3yDgHuCfX+Ce4iAhIaGeoh/fYJ8gfaChXp8eoKFhH9+g4CDgICCfIWFgH58goB7gniBgoOEg3WBeoGDfIOF/Yl3gIGFhnp9fIOBgXyHe4GHhoN+eYF7eoGFeoF9f4CBfH+DgoF9f4DzgICGgn1/gIJ8gH+CgH6EfHl/fISEfn6EgXt9fntziHiAfnqBhoaCfvWDhIF9gH6FhIR/fn56gX16hoV9fH2Hfn2BhX+DhneGhIKFgHx4foJ+932AhXmCent5f4WBhoOBhn1+g4CDgH56goKDgnt/gH58fXyEg4KEgIP0hHx7gnyFf3t+gYJ+g4h9hnx+hoZ4fneAgHp8h3h7goGAgIGFgH6ChvF/gYKEfYuDeoR1hYZ+fH6AhYB/eXyCfn+AgYOAfIKDdoSDf3+BfIN8836FgoKGgXyGeoGHgnZ+gH6DgHiEf4CEfXaMfYB7gICFfHl9fH6Dfn/9gH9/hImBen2Af4F7g35+h4Z+gYGAgn98gX2Df4KFgIF+eoSEfn2AgfKAhH55fXyDfXyAgYiAfYGFg396gYB8eoV7gn94fYOCfX+BhYKAgYCA9IF/foJ+fYKBfoCBgXmEiIJ9gIB+fn+FfYGAgH2BgH1+g4GBeoGAgoL5g39/gHx/hXx+goF+g4B9g4V8goB/fISBeIJ+fnyAg319f4iBhIJ+ge+EgXyCfH6EgYV+hYN8gn1+hYeDfoGBfX96fIF8fol+hX2Cf39/e4OA84F/f36Ehn9/gH+FgoaGfXt7foF9hICCeX+Ag4Z/hIJ+fYKBgH96eoX7hoWAfoCFe4F7d4eHfHuDgIGFfX+Dh4OCgoCDfnx/gXeDf4B/foR6gPh/hIJ9gHt+fHeBhoOBg4SCgXiEg39/hHx8goN7h3qBg3t+eXx6gIJ/+oB+hoeBgH9+gYJ9f4B/f4KEgH6AgYSBgYh/gHt+d4GEf4V7iYt/hHv1goCAd4CBe36AgH2AfYJ+h3p+iIaBg4SDfYN5h3qAhn+Hg4l5foN7fPJzfHx/gn5+gYV2en5/hHyCgYOAgXh9hX58hYKDhIOGgXuBfYGDfICA835+g4mAd4R/gIGBgYODgnl/fH2AgIGDg32AhX6CgYJ+fomFf4F+fnrzd4OCgnx5hn94gHp6i3t+eX57e4J3e4yCg4F+hYKGhYCCenuAfH19fv+Eg4iAfYZ5fYB7d4t6f4B3gICFen6EhIOCfYWBhn+AgIJ8fX98e4CB9n6FhYJ+hYOGg4J8gYGBhIJ9fHyFfYB8foJ7f3yBfnx9g4KAg4mBg33zfn94f4R9gICBeoGGg4R7gIJ/enmEf3+DeIV9g4B8eX6Cg4OGf4h+gPZ9gIWBg4OBfYGDe4OCgn9+f4OEgX+Ee395e4B8gYaChXt4fn99gICB/Q==
frame_in.bias 40 0.00126215 xZL8P9j/npaGkubAp9clgEHPTb5cps9VOu2MywgjP2tpxvkpqs5AGQ==
fuse.0.weight 80x40 0.00212836 m5mkxIKRem1brpuhXtNLeXNxq6nJU7pSoNF+Sz9ka5tRh9GPXrudV7eCjn6J3EuhmphCjnmpmmFUVmkucphnpaJJaaZGZF5weLxgw0FCmasWb2Ks09eNs5/TbXJydj1a4rF1KKSxn9Bxo2RJX6wrdpWqLk/AY3pAO2g/RKl1g46EnabGr55YOUl1qn1LZ7S6dL12waGonqbeW1K3qJriinFId3+4W1J6uHaEtX2AT4tCmc5raVs/S41Md2tsc0iuuknRsashcL0rvlR/en1Wh0iBhq9AgmN4yaMwRaI/3kefRq1dUIoxLnVjh5rEfHN1S1x4YYKFV3ylXdydf32nXNw5ikjowa9mSFOGRReNNk5UtkiG4WC/eX81koSYotFcfZ+xl7DRmqddjHPKTIaUtaWUbmCQw15j1zZIoC9xriFwhaF8tsRnUVBslZF/1mZVzFSgWJJupm9berO+lFRPNYGhTpeCQH2uUbyB0MLCXEHD2qbHaXx0NY4e3IxOqHWhjr9/WrBDiKI6019/dGasWXl0XNmrgoByc2Zv3EdiRlxDiIdJyXJ4Pn9+VE4+H1ZtyGU/wqp5XruCnaFlV3BLkpuxcnurZYaNkqVvPbqquidG2HWvZzleeT1Y3LJSc8c7l15v1YZPe5NjXJ7IacaiYGOhnD+bmY6aY4d331lQfyJKdFCaXnPUTHJnfe+oyNo6ip5ftJwxe2mdWikqtohfXZZUPVCByrCpfomhVeF/PJCgfDgxWJ+SaJVHsJuudaV5Q2+Trj6rYZwfN65uiHdPi2WNK3lBe9ZMpqxvkkeYn7J0hF9naX6dbbS4w0M+tJLK16CUU4N4sIKvu318ZYJst1usuUmdUn1SsTIjVoDJvEqCx1FndJRANpDMaHJSUmFvlnSyfpKrajSRWL+vZZBwk7zWZ8piv3xjsNC5OJNhfoqm0xuPYquvoGmrZi5fJzCGeKVxiKBTr5pEuGSQIpO1hmOMS3OYS7Zgj81ovYNBmniyc0l1cmw60G5Rr0SJX5qIQaI+Tq1BQ4O3gq8hwr56N1Rsc7xxm4maeV/BkqWnc3mgU19ZfHw+f7CVtHCqfGVOX4WtSW/YiGlke2q9OWKDiT+ZqrUtYkfEUi97s465lGqbO2SEeUqFoKJTZEs0yY0/cHqZd9Kesre5gIWCyhtI2KOMt59v0duAkZ2rv6hLZ1rbnkJaaWI0RVppO5TNiLebwF1TgS4/M5VzXWBgxISMh2aSnopQTIxPk1dkZWvYS0+iXaGBVElsfmqFm4dnQ1DDgjWDv7ykmHJjk0B3cIZhoWSDrTmNenZMiEWibGVLsGzAxmtQsih8nEiWtoJ9i2w6O8Q1f3k8uydWXM6PUISzk5fRtaNfdsEnUo+XmYB/s0mwhGOmZox0YWR4NK5DRDN9wGqjrUVzjF5Js4O0iU5HtHQ8eZulXIlrx1Fv3b6XP22FgIhbU1qPmVNlPWtFv0SfcNyfoqdbgJenuKehlF6yk1rhqIdhWCqHWrqorKFwV1hXiU2nT1ibrYdJtKS+Q2lhTF1gxMZMw4LEp33aoG2ueZdatGlvaZ19dnVaTWy8wHE0qmZpgaW6k8OSwraqUX1Pm5JEXU+kYqyLw0rNQ4t/vdI+l6hdfU6aYLFlkEeMkmQ2gsBRQVBMjzZqpGg9kqJIoqalxlp9OBR7xZlf8WWtZIPeZkI0KZZ/qZ20hE5gj0iFv1V7qERMtHSsvMRAvoyPya6KZ32KqXoZlLzEY0lFhXRGXcZ9j4rDO61RjINbVXTFpmxNrXlJeKlmjLKUSHSbtaJqs6WUfIl6OM2eeHhXtE7YSq50sU47emu2pYOEKVWJo2Gkl2KYZJxkkoqBOX5cpGZfkKxrYL5mWqWzoHMwYzq5XqccgXyJl3TWmG5jdI9/nGqGkFCXN7i4eFpLV1Rdt3ixqG9Hi1k5kzRBYqB/TJ+ZX665fcVFY5ddfn2xrpV/bci0i5awejC7bJ6XRUC4dHS0eC9WREemoTCEvE9/dmvOlaR4sTeAvskjnog/PYCVPGuJm0SPVrOre8GASmyxOVq6X3HCnKRnM3A6VEKrsWO4haF7q6p6mFVhdfHAjpupk2hUiYcYrshnaWaAnkqSh6SuRaNsOiLcia2QOVR21rRslYlpeGRZvNCfv0S4U4hjmJO1T02rwbGvTjVpiLzAX5auso1lzttppH224HWMlXaBuIWJfzlRS4FLR6V+0op2t2jUQK+oUYx9j31ugkl/ZqeZ0Yo9lDhttKHPrT5FX9msjFCIs4iSj1qjcax9Kpq4f7x7Wp6ZtV6Go7TGe01CxKqxq2JsVGG0Cq8un6pXsYiCJrU/CW07XpNvu0WXX2pqjc66QKp9Dq+/T/B2ZElBn89omGBneYisejqYaKCFf9Gs2EeXcERUkGxQnbxqW1TErIC7a2qJnXeIgW6lXi9ltG5Sx36VoDK9s6dNgWBgtkFmzWaFw4Mus+SVnDKbQzVrpbdvzKxozlS4ZYNEKVuCdrF9cXNvcyxpfY63rGysgqtYZpyFln+Pa2Q5oWqkRFWFf5KLMT6buK5aknM1OoRUv2hOZ1Z7uD+5W6FwcFWQX19Ir4Y+5FKKtE1fjJ5ftFShynNLjbdIjtePnpKIxpYpwZSZd3yhcKZtdFFod897xaeeNNnRlrJwiVBttVFUL1zZP0B1fE29Wp2JSKSqanlNNb1tZH6RhqB6xnFYQqhZwZF8UDROS61Vg4B2TLhWqkuYs2ptk8BTjl9RPH96lVIoZtKpxWxEVXLZiJFLVlxSUoa/UYC/kI6edq+NTNJwocejHtyEs4GquIWnjJ9MTtJON3Isl5LL6XBRmXF8UGpdO1M+NZNsYXKvtmqGX2dfhTu2fF52U6tugs+ed0TKTWZZRFnQa2WGNF1cvFygcVM3hbpARYF6vKNBX5FNVC1ycHZtU5esrpuRZ3xmlYqknHK4s0WkqcK5VnqxQVJQaVKFn6a8Um6zeYRhdI9ngHGQYmNuTmxsdZtpTa+DGk5ab7E5Wauxh0hDvUCNtzuNWYaIpTbItI1XT0RodT+JnJurUkdukHGbc7iGmnGIeEa0Z0ZgRKNTmHptQXi1mVBfS7FPkCajYqZxrmKubYM6V0xWjlh0nYPAdymUrpCgnZppeFNjzXumr41KnZqNba+A2mZbh3NiWVtKTmWbkzeCp6ezYIlQVb0gpca8wDjIcYcowU2EMJLOxa1Dokp4v1Kbs6+BeJOwqBZth6F4dpg70nZ/1oNPwUpKckGfpmJsYohxv2ybms9mUUI8lZePwqSMaVDXpodqjV3BtFWEgXanR2IrpEZqfXPEtkqEoZS+S4d+cpWxkS92UbVibUNgrctywGMlerSiiWs7nkRoaVJlX183SnxjpKmMYF1SrWdlqrxXpbCoxkdpXVuKkZ2uSjuKwSqvloymp5FNpJg7T46hZJl2PVCBmlyTT7U9L61uhrTGlaVqlZzBtHFjXnKEyWmYkpdcpkGxdF9tk6NZnJm4glamv71YfKBtpTGai3VKYtWckt10N1BIi6KkT2rDtJJmlWMle547brhc2I1fVl1KjSw2iDZ8qb9onpBiZrw5e9THnnmeR3JwWKDIgZisYHCHPpNhjJHGo260nK2fWcqnVoRYt3VuajWBi56ofStwXslbdnbIiHecN1J/MHqGwJCOl7W3eWvHo3R9tY+pjHC1vneCZSR3bJSwY2qSyK1ygSyaS5ynU7A7rqLjmoKXcJg0byVOZaKZj0N8W0hKYbhKPXihas5Wq8p0zK08OGi0tI2CYIxdW0TVr32dqDJjeGueaJJ9n5B5d42LqX6odHOJmatTnllgl26Fm3otMLR44GGgQbKvmp+Wxm9rfESjf2eKKFiBPrxwM4VdkUZotLwshalDkLeswLBAbnCFnlSOboRvd61Ea1l+Rqy8bDWruH1olXE/Q4dohWqafaDTQ8LBlWe0eKJ7mXvGh76ekrWhoM2eSlqUnEZ7CqLBipaQjE+ro5C4OVG3ZbqLg8uqaaiLhI5zTLWBiURWPm0tvpCxj0+jsDqbrkhNoZNUvoGCw4c8XmtLVXVjVLPcnJZOfnKaS7mPtYt9d363h0y2fo+heUhHWKSkXK08qkKoqoTKRGTRm5tVUXvJt45kz2iQZMXRHJxNX0A1s0d8ZKl5oa5dUWK9I5CMfKmNm5mjeDt8Llq2AUE9eGGif6eaXL9whselfXtJjImm4oadoI5abIuz0XmokMJcY4q0ioTFfF6ssnRiNMa0YUHFZJqSx5lFTdHTUGFQNGM=
fuse.0.bias 80 0.00176692 LFCwXDe1fYhbfi1KjFdboXdSWjgt2MoGRZo7YnhqwG1rzooj1zVeAaeJRCbWd2KCcUFHsoeNnwnASNVgiasnhEeYRr6BOUC0q5pPn6tVZ54=
fuse.2.weight 40x80 0.00188776 KnGCmzRMs6BMTmZueolsbHy7hn5bqa+na5Q5kHZpki6NUl6rZzqgeYhQZ6FVln6DcLK4cp5oU2Fbo0OOWFp4PceVSqGH1z+XWXRukqtdOHRMpqVucZVNZnesnZuXs3FrRpV8fYmXgoPEnHJKUV9KOnybX4ZWep2Rr2hyYG9RjFqrkalyhJ5KcFZuTXqLVYdxQ7BVdK1UuYKEhkZevlI2X5K0eKuEZGRNWL6p7KWRM7dZomHGd8zKhcmfhJeda37Hc8Z2Wn5wlVvCZYpy0qbGP6N7eZDOl9CTyd2RV3WYd4HZspZegsS7YZPFtcRubZpx1nSW0oF7h56uV2KTVLV7i6yuv5t8vq9lppqwpebErL9SkLdQgJtzn7OG0Y26lo1qh1WEYrOa1HWOnMelcKCCm7BnhK+koqi6soSoj1zmda+4ppakW1GJxX+Pwa52bMpip7BJOlePboDJeaVilVSgbHt1eYpIrHQddIuceVRcmmavhHGYwlhks3audayGhaGuhrmdcI6TZWSHj7tUr4mHbJiRpW9zbVetkIK7abt4vM9+1XqNsZyTknDNp6SUb5S9na5zgbyzeLyrnYCdq4piso/Fmqh6x4CeoIO+lpqkf9h0h2jFn72K232IjqTCsmSIWpOJg1Z0Qc9EoWFcikC9d5GJV3OOZ7N9Ro53fzh5R6BuklBBLS1vrk1wVG9Ti2KWm8dqqp4xZqVnRI1jyGimQWKSQ0V9SoljNIh9UotoQI6LiEV/dUA7WHApQ4uUcWl3okw4d41kOYkiaFyXFW5DVyhqblCfaZRfea5eX4dbGIx4W41/IpxZpIBqXFQ5fB13cjaQRGJenZGWkl16UG5iPKKEhVOFoH5LfL2IbWqVuLpBYXG6Yb7Pj5+FUZu8joByhJPKtk09rGu8qZ1jrLaKhWXDbHufU3eRVLZor1exmmKFmp5ob5pMTXKfu52fjrmfnqq1VI+ZaZSCfl+jtH6drsSFlk+ATk+eX6t6eLyAmYthcKGTkdKeVpKUXk9YlFaLg2RyWq66RWNVq2elTHRMWUR9qLFphMG1UmtMcW2pno2fl0K7oX4+mrQxV4aIYmG+sXlrR4t9RIOVe5N+VFZ5cICIZ2perKyOfVpYNJxcc5uNmWs+koerjMVvmINxczG6jH9+mo6xjo6Co0WicIyUjrhnrYVvlYrRnHp2Y3fFwJO3kHK3cVtSfry5klJZdH2akFhkYY+Sxn5LioufrHlzs1tli5Z7q6J4eHxuRt5sXG2uSbmCkXSUiqQx04jJhcODclZ8Tm+DTYFeXbJ/dHqXWpxpnXtheFuJtD6lY3iQQ2Koei6Cu0akiW6tnmKxbUqSk5dvnH/BWmhaeVSZcHpdL1yskX6WmIN1gV+LjZJTxqhychV2V2ApZWB5cMRlVWlUiGmoiHxrk5BWZWOaQlWBUFuGUo5SQ4wveX+GPI2JJGF/bk6Fel2afaynnFNXYT47YkyQbFg7q3KnVlKeb1O7K359k3pOcGSrf6qFiKp2X3WPg5hxSmSBeHpmhGmacFOAM4FOtWFDRn1FnY+bVKqwVbxHTHh9cZSCcnNPloVejmmJirtaakF5aYB7u5NYZp5wO4iIn6ccladfb3RqgIaiULOaS5ChhKpOa2JfaW2XsEueZlZaVmNqbmB0P05yYEB1qrRmtKxXOZJwYm2YprHGW6hJeF5QwoBMcWc/X7KEeXSnSbSahpbQuZh72Z284oWBzqe5Z3eyhoqvoHyglNWS07u7gZ3SapyxeqC3e79rvK6UrYmgun9krmnDTnWljm5rt5SYlZFypY9vo3eoraF9ocV3OkfFmjw7hSBEhZUyP6KrHVlSn0REiotqeHataoqRamNvjJh0MGe4nHkBNS8vnF5OPaElNG6FZYKviUBosqOAdjeokWqggneKQmk8dGU8YZG7v2hTwYabcoo1g6SSbHyEhEp6yc2Pj1/GVpOAqolnWHyxnneyh2Shh86vjJ1UtZaLd4eld7Vih1CYvX46XGmgh8Nxx3uPz4FhX152hZAwgjiTSTqJbq2AZjddjWkuIV5RUElCjDC3qmiYW4iXflR6mYN6h5ZPnipWm4xni2RfhIFveFGrYEtsgai1QoOCWFdXkqSCXJooWpWgUYRrVYNLt4mvwLPDgXNetkRBWleVNWBtkYmUyE5SjmSXdmx+hqSjlbqKlWN/odx7nVm5j2BTX3+tut6sSHF/dlqFiIlOOVd2XElrhYCNnJ5hZpeHk4BVp3dsY6mkcE9Wg1pjZWqNrqx4bYR1i5COWZZWlXFvj2Wvd5VVgIFvlHV7bkd0XG+Up31bi2FVWGRgdolzp1KFYE1EcKKinGCGrYhTj4yRaIRnlrJ9O4d2UHO+opuUYNN/RnNYUnCKYWxLgFJdc4diuVxwuWZrT8JrpqZJUl9neUxSWkt9f290kqdgpnigzVikaV5oXXmclHleZGeEYE14co1Zi1t7u3ZojWiOeXJzaqt8bqWXcKWVdGe0rI6mkXqDWHJtYIpxt5JfjZiDoq+PjHKeT2BngY+BoJV2mnnCikVhWIVyrmZpm1uAhoJuTXqimK5RZnKLslhqm0pAdlB6lY+NmlRqX4BYe2ZGVz1zXFCBdqaya4VaZrImQmNvj059aXJzkGl/uKxoQo9uh2xlqJ9hWLtlJZKjnYZVoU3Mn26MxWWzpE20qlKSQmCmXWyYgHTFS4alnJbEboGtsVVde42SzGBswnxnUIReZVyCs8WWma3NUmWgxWZ+lpaBuYprfZSbPXppTV9vQ8PCcIBTR5UxVU+ocVtWc72YrGKnTYFjakN5ZnZTipFbOVWXiYNOlGh9WWhdS4KMV6Nca1Ruioi6YbFkm4t9haBrS1U8lpVGiqGvWZNphZdRXmiYk2iUlq9efKa/uoVya7NYTIhRSleVV0qggI+uoXClNYxpooOeTqBpWXSnwGt0hb9cljGJbZ2shJSHqJ50eleZdYy1TI2fnHusjmRtd464rWF/Ui+DdI5ChE4nYqKjsUiQUbt7f8CCgIy2RE6DWnRsfaWjaj5TMko2o1GkRo+CO3RyiHplU7ebqctVYkGPhmlBvbNRe4mLbFWFl5OvOrlO261ggLB5kYpvVZ1+to10WnFspLGxvGfGiFCXlLhvun6ZlnRjepkyjp1zZkfXgE+GYZiBclRLZW2Eb7FAdVuSVJpYfM+cqXRJsaBrxJVsnmF2iWeCcntwanBwPHZgWsA4dYR5W15wV6aXZ41vVaVvgmyrkYydXZiitKE9g1GWX09CYnxSdZBpe32vnYCijZBwbppgZoGhc8Sgb8J9r1tZi5VhWqmsTq5CRVF9gWeUb16wfUC7gi6AT4ZHi2GMfWyabp13T4ikV3lgkZZ8f6eGol+yg4ypRHVTcURjT0xuqG9jjlRxhbhtdqlTnJemjlupbpyRtmug2mrVpW2juLSSk3FUcFc6eGW2ZG9Rvnh8c4rHjWyFsFOMcsWspYGzo3q7f1WVeUpUc5ygSmVysFyOwFd5ioiUoUVaaDs4l0OrqnSGTVzFopZkz1pIqryTUu20lLTKZKu0sZZutn+4XG6mqdd7qWiTZbWaeo2IqZe4pKBZsKVqmtGWuGKMiKmeZISWhlOAwEansaB8pqqoZ5SsrKKllMJ0cKF4u0p8tJafsUt1nKZ9fmW0cojEZZNXYnaLXk+9drKnWJeqW1u9t3Wyu4FSZWlwiqFmo75nmop7pbyxl02pcG6khKWFVVWgi5ymX4Z9btJua4FQP5ayv39cp6WgV5R0kU4kboF/p2mrk1VkbrOCdqy+pKiCfoRZXWp6VYp1dmZ+UqSNn5GUZJyKUmtUr52belaMdz50SFuRiLxJjT+KWKG8kHWzWJ59mzqppo+WjliiPGN/gbSkXZ1Ep4Kmm5KUo39RaKmWj49VWKFOQGxKcW5ilqlafoKXsZGdgWWnmFdmT2B0holhb6OCroVxnW1cTCJ/i4KWRHV6Q3WEjEVPUrSQc4l8ZnRjiZ1RdZBbrIxwTXqfdlxUT4ynkq+Dha9iU2dtlZKSM4ZfTXNJSDSFh7h0RnlUaXNIlYdEkFxfsZuTl2GqnLpdkpt4Yn9UoKF8bmNWsYWZab5DlMd+Yq0/WUFsfWWfhaWImG27lJOUjl2QWqV5tYJmfaqMV6qqWMBCvJaeSaSQs3SAmIvCflRiQ3JhlqJBcK1skjR/L4damZxHfViLgYCXiYslXlCSl5Y9VpFdg5JleHKNhlw1TjdCdFtkqW1ffJyFm3KziWqQkks+iWCtZq1vmp1DX1A=
fuse.2.bias 40 0.00126339 Pr+Tky55sgt+ooysn0QLIIiGLQFOOKwvOKqegiVvKEO81nPOhDFoUg==
slot.weight 5x40 0.00406906 eohtWYuSSpVEbG5fjYhtYnF+hVx7iJ5ueHWFDH8ymISfb0msfHKaoZ5Oo6yer8FgYIRfoH9ab3d/SqlTb45lNXqibX6Km4dUo4GEYn1VY0OoVYGwUXdkQ31+h3REZVx6paQ9s3NehJu/hWLZdKk6n3RXl2iknWVSdI5pXkU3NKBIqYuEa4CTloWkVYqKV1i3olVIs4PBZt4/XMVGtWRhfm65O24+PwHni7jEeI6ZmaurqlR7hJ2Om4pxpa6AnYNVdFmGUnmlgZs=
recall.0.n1.weight 40 0.00875422 6u/06PHu7PPp8ezt6+nq/+vt+PPt8e/l7e7r9O7w6urr8urv7enz7A==
recall.0.n1.bias 40 0.000833163 sH5ueYpzUaNTsytcusWVcaVQlXVjwKYBPaSbcKA6Qm9onqqpREdiqQ==
recall.0.own.q.weight 40x40 0.00225906 z4J1oqJbflLDjs9vr5aNjkhhzUkmmSZ+GI83WHS3kTVUikqFCYVIc4dvqYCSdZk8VpeCY0KUeI+pddpKRsxfYFGPTEe3aMCQslR5ZTpDZnx/Y2VImq6Xd56sX4WeiYpmekLMWMBldk6lqmFGT6B8pYCYVImKk6ponYFNtaehgHKasal/dMhhljtxjso9c0xnZ6Z/n2mvybVpaKClaEVXfVPAw2R3q0FuinGzS0hVf48vduKpesYtsCV7s5c9vYqNW52NR2h8VmnPkW1rT4SecXtOinGBgWJKhZNvn0y7xnt+jkJJqpV9XYiYtok9kn1BilB8mzJXgFWpVXKNnnOwoJx2AXGVQrRVYIuStmSJdqeKeryDol92VEmPrbRZRqHaREyFgbLCxI+NTIiDVaaOPm1+i4DK2kGQcxZ7obB2nMNWhk2giVZYwJpKpr44yUo9SrTMRZlHnIlOXo6Ej0qxVWaKjEp2bmisXmOCkUGQZ41qfHN6YmiscF1ninSlTZZujUmlvH9ekil/nXzJ0m5F0HTUpYtUp5Ohu1uToLCUmitjoK+dfk10hEp6dounV31mml9OsEyCq3SbRU+KZmapoEBri0Nzci55Zn2ETsGCSGpMbmGBS39Cem12nGOlfzyySEyJvKnNZZEvuKGKM0yrZYynPHiuMY5ZgsYmQWOjhTptsYthjXphpTVArJc1rrSQL1Vrtz+WJYhvnqWLmGiHTGSyZ4WBsnCnQW2NmodXUkTChVeJvcx9WkWzqZhMuGZrvoOPp0COnFQ6amKanlGzPY1FRDeGZIxLxUOXpay3lTZYrHSxfagokoh1Yk2nqCeUtqo6cJJwNmyn3WixvpdshHl2WFZvbJRnLWBSgVemKtanVsgWSYtch36WoJjKc3NGjY/IP2gvhqKFj6CXU2t/26KceGjHQYdENW5MYGJTraCAWk6zwLTTf5hUgpiVj4J7c4x9prdnTrXJhqVpZ2jAp0u+UXg+QKmQzDlcfLiXaWCfKHW+T1yzo5xNgchWomGOg8lyT3rCfaW1fFhQn2Bxe5iTkYtymkWNkJfMdDs+uC/Ce56VoTGPY7ybb5bYNVe5V9u4eMeGqbRDPyNaQddPxFVRRcBsamtGpLqMrGpkur1DtldUMpi3dkBPan6PtX6Ju7WCfrSUXYdHWFdLRqyRfGhjoGqNpJ1oebItyXNNkGN0jp4ox7/Jc2CZUnOFXL1cVeDYW35OhJhHbBdLZ0o6YGCwXHOfZGBtbXEXZISNU4BykKlymjditpdPM7JCw1jClL9Cm12jW46uSrlgtk2tU6SEcJSOpzdryVbrUFpDRJ55JHC+pctlfDM6NLOFW1k8yl95mcN5qZfcsaaXjVp/XHYtZ5A7l2M2m36WXWt8o7PDnYKAmKihUtJXMriggUR+c6+4ZKSMsWuBi2eOPla5bbGyiFqof8ccQ6d6yElgRMPAdmRwuKKFnprKX4qPRkF5WX1Oi313u3hgT1OYT5xRWGmWd85ir2RuhK6AdItMp46mr3givpmMoV+uT1+Iu1STr65tiMiXbEOkqJbHaS1vTESPXXNEd5ZMfZs+V2qTT5Ntm4NQZ3t3bGRj1kiPa6VEtZVMf1OYooGfpbyKh9VoGFpwnl+Si3dttr+cYDaQuB5hbkZSvTu3fV+me407Rb6scqGFYXB3SuWdlbRWgYSXsFI0l8q+drDVwp9SgYdwObjEps1ttWqSeamBm4Vll40reIpFu2B4Qbd/Smp6iTWTuIFMsJA9RrhVd0au6qiNfXQsiVpRkWg9E8xtG0eVkIZMUK5VsoBFoHpzzMSTflaNuKInoMLaXLmHMlmVmlZyY5OpeziTWJGTNqLRhqCZo1aYS2x9Z51JX55EfapcsVqKOU4kjZRtwJbVX0G5qExDqo6xfWp/VaOTNKJip28jjKNYhbBeii1nfK2RQYhKbaB0moRaxnapi0GJXJBscrqOw8O0J0NdWbdnljxeRzesPFW2b6bGuaNrcKAsospvR7RkgHI1ZaxxRbiJb1FBZ3Zdlmtm5qRiWVVWcLGqRY+MhMCwb1+OZcSlxqy3hNWM10pZskFLST1ywUatakyRmBumWbV1jH9jnTmYebx1ladKdphGSZlKTCONUYRvcHyn3Um+eQ==
recall.0.own.q.bias 40 0.00134116 WAguD8L568E4JbT/30dqqHFMRbXrVYo6cUI9pJ7TllS6fASFWjGNnQ==
recall.0.own.k.weight 40x40 0.00204556 ubqIcuqkpzqlupGirJi63ZNskzCe0o+jRDuWi5ofX2nmrYallcHiFZqk12RNjGozgUuUX7ZyapWKdpRTV0bWsrlDaTRvFthT07tFUkzHfyumhYB1k5awbFqqj3uAfmFPfJ5dadfKpLZNwW2KOlhjtqiFYrurp4iya1iwp4SXXTFrNlFfhFhj3DqCYEFkumRlQltHZDl/XZJ+nTxpR2SntbZeqYWLysSrsCRfg7KesMaSUMpMhZt3Ynuel1VtqZFe7GJZFMd0xzWgvMB7TWguJ8jpinearUXQi3p6qV1to0hZy8tJbFpxOi2RSnxoppi0KFHKJ5s9l7U0c6mjh6FVLpBPcpVEmnZ8t1ymta2SP1YpgUK0j6tTzLuqjWR7S7RWODFThDufdJ+y4HxToqBlR6ZOLjdoWH2xtK2ZPlVUEqNZnZlbWrfLlmB9rZ9BaKFZl1RzVMGsboKLlUZKrV21Y5qCaFQ2flFjpGtmTKR+azOcX5XIqJWSjbEvgYVRNWNDuqNJRpPCrFdoq1tLXXVYXpJbWmGEV6+heOZiRGOkirpLW2hzNH1WV1aBuKZYuLd6csSTtoOjktVijIm4p79ms3WydmJJnlOlxX0yR0clJGVqu2SbmMh1OJKQrKmybJlDgFjkX2OXqluVyTlVUG9fbpZQskuad1iAMltMozkdinXI7r/apn59g6GNddS0hqevkLaGqD1PYoWzObdhVV6iG0xinH+9UL+YiW9tYsLGlZ0njINCyz9VvIeJP25SZ52LXx8ikbZPpWfFc551HYBHVLiCO66AZrmXEIFsYI1Og0Dpp4VPN3gXY6U6ebOvXn/teU1Ks1OG5k23oic9XZLLYmNeaWC6b7OFaoJ5wDS7WRuCenB7d5dvIprQuhJBaIszlmebSHq+3GUwNWd4PrCmTJOdrGK/lKbKqrGfvpavWJGLYIyF55SolnCzVnhWWWHKrcZzojMxu29PTqA8TKCbfL8+zFuOX4JSb4oR54qUTYnAerBYhVGIdIRmb5LWWbepZ12cqymroa5CZEpmroawRpexUUdfBHeoi7s8TpFW0kJHYMV9eVm/G1DeRTWUnUGufJ1TSWS6TXJyk5PfWyZec0CJJnFjv7MwU7FCjDGYSWktW1uEf2dUSoG6c6NubrVVkeNptlS9eHRgONCbTrsgilOqXW+oojGCenemt44/bUyDmGSUs4PA1SvB3HJPa8hKaqJNjJ9W41KLyy9hQ42LeFq1lHGbzuiVeG5Xtnqt0FvMIXFcTrNPb599scAwYnldwTdjbJ4/T6p7kDZOg3KK1YpbgZNMxqSoUZeH2siaVVhdR5UzqC4+qKWENqe6lpVHcVilwn5+qZ9qdqdQlK0yJWWq5p11VLI70MZDoGY9eoZCnYq+9nSIkoXMi3ptWDNeS1S2b5CJult1lpRCnYR4fa+SZMubbPRPwn2ZVUfDnSmRi4NBs06Nd0c9oY6vdpG7p71Lp2aZybujcjs7QWdTWZB8PsmNvGpYVmNdZYpkNYrYmrhiPTS+mLNpjJJKTq+Ff31SYbC4foKgqnPCcqKWeEV6fdWlgrczmKVCQGCUYKmqtGV0miqHgVo0mLbQwnhxTrKFhDyncV6wsTBHnkE9vbubqUHLuL6WnGprrahjvGhpcZu+oWGkgno1VnpzrMakLkGXv17uh1eKhkidJZqEK8PaUFupdlVdor20ZTZ7XpNofcQtsUpnXD6qYc15S3+LxIMqk69MxZi+Tapsi1tYlodtVLSNgVtglHWUPI/jgDJE2IxVICZtyrpTjWx+VGbXV4c/oZ5ydqJ4t5HVV6PQRK5VxoiNkJOXpG9/j4c2W2MWnKOnVpYgh0KrQllejXZgomu0o8eHdj22VHZDqEcxjr2v80FYNGeEiVOMpEF9M6s/3qMbP1qeizRmb8XFVFy3eKNhvVY6a5RESY17q3xMTq+RX48tvqeVc7ekU2DUUMKQcmCht4Jii5alWFGXYKRINDyrgFisqZtsvm20aHi+XHw/Yli2r8PPcm5Eo5U9pYR8ZzSJqJ5CpVp0qLWrvMx2xaUfxTyvMzJtOlVqkP9nmM9f0iZapnLLn0lnQUNpkE+aaC9TUIeyQlnawH+Ls8qfVYSckag+h2yykKVW3pGkYQ==
recall.0.own.k.bias 40 0.00121881 zjo0EMuOaaBfiZaVtvxpcNlI//eDBMgz60et42nMiTgQIxP6MXoLvQ==
recall.0.own.v.weight 40x40 0.00182227 pX6oMZk4j8GUoMCafVWrAXBLtrWXPjOOnMw0EDmCjo+WS8mtm0/AnkFkwOJ6cktUqkouuo2xx+a/ab2VrNS6jb5facfMkHW4lHpuRDKOcbWMjFTUdn1UYEu03M931cuqlTqmUmtJvcak2WYpS6NgRM87kSiyradcxol2onXHxzWZt3FMlnNj0Ko+aKkfXCR0YaZlcjxAO7U9L12uI2CQNkukJDFcHn5fkpu7YHNJZ8lVc7otXItXiT9Bx5dFc0N3ly03SFVoJbynYFxljsLjf1KFf39ZNlOJxmfXVUC+vspCYT5tdEmJKVzVtG6TQnG7ert4c0cmYdVjbIpIQki0h6lirmbMdpq9UseFo3FjzoI1PV7Wvq+esWKCPoHryoWVRYdrSms5anOJs3xee9NlY1qS0kydcKN5hKk+mlBzybmvnE2daZxHuZNX1s0wS9++X9UjOoxVKZO+srGAWmlae1pv0HqMh1Omaro6y6ylVTVy0bMipYq0grxxdhh/bJ2cu1ShQVMVeX00vaFInqHfxqdBEV6Ip2d+n1aWSUS3gsI1TymxmpJoYjyU1dBI2oeaa5qMHDjB0pBRkT9X1D5KPS6xj7PFO7puQcNUV0PBx4XMgelSv05OqmC32bF+cbJVbeB+OJ2Hu0FxSLBQo2c6Ok68U3FqoimMZFudzrUvo1lanLy6Y32Vts9ug0rUhjS3uIbnnKnRjIxCDzkdQXF7cpqwS41QfK1PkSipGyvDmWx6Ppmgrmu2eMKbe06eiZR093yhRnV8U0CENHZLSIonZIxdo510gIRwSI87XDknJXPDvHCg2WAyYmOPxdZiRzmWYbWWhrxV0kejtMzpxlG9QaFRgVaIkmg0dFhKczieWTzDj4lBxy8wz2VWWSxJMoSejClRNqaHtYBRJN+rmkiWgGtRpV64cY+gWKgu24G5clKorzWLpCnNO1k9ZUlJj5JpO09huoqaVieHhEw5uHg/w6FLpX5EOntWyJyMuTmbvuRiglGsV2JaXbGFu1GSXIl6eoK1pUqDIGSDf3Y6j7TNs1FdklpImaZvg+tbb0Goebe4Sqe3hr01PLjEZGZYf8TFWZllSYpKz0Q6qYiCZI6QusHGsjxamXmziriQt8ipPUmlS15Lzru6GbPeRVhUEcyfvMFHiGd3rUYTK2CGjHWfZ0tzg39gNsc9nsjXbzyCiaG6d8nGJpp/foK2gaO9sT1uqMSkejCrRDPEmd5UW7ujhCclazxyQ+BG0Ko1gU40UX1Zjtg5iVeivo3BNcxhuzhOvdVRTFo9XWzHxVNmabPTxs1YRq1JnSKmisFUScVRW41tQzm7eLg3P1KvhYd2lbxXey9Nm2mvY7eJv5i7X+SjrHQn7npbRHW2SPBUvFrFh5Z+id9ydYmKH0mHa+yDaW/gsXmAbHjrs02muMzWWJ9Hm31pcS2yn0aLR8rEpyFesmlds3CDdjhSzT+jU4l7jypHkFWUu+Oqz0HELzZmboCdJoqpoZm0Sc+mcsWMNKy5wYWho5Avd2d8izo0g7m8f5ShVotWj0ZIVWYzG/PGn8M6fNUtk85kv8aSonuRfky3VXtRUthrK1BR0/C/bXiTNX9Mw5mXvqa7xEy9KdF6RXidT3idJcOKs1ZVP46sjlyqbuZ9NZi8jDkut1t6lCQ4qcelxjWFsMjLjHw2elhann+ux8OQZ4iGr1NKX6dTUH9XSU96qcnAmHBhZLDgkM9xVmKVc+3PP39lYrWjWLgdopRysBmzdaHAu4yOS1bFuL2BxUg9l4rOYJ9qAoY5R4naH7jF0FWRahqguKpPNpe305WmbF4CN6RkW86MtYZZelh1eYCueBStwqWleLTBSySH8R1U8rmmMlKMmGqRs0OmNm65tWZxUb6ptGfOVxheV8JGUDpZZtd1XJGMJJ6Ci1qawUSku2Rz3pmzcUlRcaMN0nZvsH7KdtKtcTiNk9eSPIhJipJEVkN5pWRtgW7Lh0BJc9Ajp4SCfJXGeHSjNFmbpIx1Z55QtJamz0hAbeSCg7yxja5qZH2PjLs7jIl1uXLJlJOBP0pCOTNTR8J2Vq9GV9ZtRFtzX0OIglabZPZVzD6yY7m+SXPZYMck1UhZiz41vCpGWo63rFe2PbkwvlGYyTp0RQ==
recall.0.own.v.bias 40 0.00128092 nc+KyC7uFhYXFRrRF2H/JY1yT9qaFTqFtyOApeb3mhCtdnien2w/jw==
recall.0.own.o.weight 40x40 0.00214204 q2R0YoBvPbMgzWF5dptJlMO+ZJVStlOOk7CJSVk+fIaMoKuTl0O6xJjHg7CIRWh3qY5Ue6ifukzJkIy4qVpZpHST1GuupVuVR7mGi3F7s2mlpaJnnoqgaXaW3ZeLu2lCmJ+brmBsyYxcupNAgpW8QjBDip95UKuMfjJtyd13rLW/ezV4gYxNcMVkoEHDfI/DvzmstMG3OpJ9XMFBPa6TWVZQSlY8uJiieqCSjFZUr3q1xWObI7BTsX89l8OEjX9qeq2dhnpNbG41wUJ8hdO1QZi6cpM8kpd5jaVZX3RKf8eLLnm0TUWpxqVGdFOyYqKfvolYaG9w03Bug16tVWFvyTeNtKQ4VCVQiZUvTIIBSzKkL4N9faVnoYKQm4anZLJIuyerS2cRUGbRt6uHazhNs6M+UUNpgEROrrt2M3+glZUzi4afaWR4tIF0vXRYaayJr690R2G4a11qaX9sauY6XWaEumyfTpZ9QLHEX1yTYFFghs6ij1XHbKefgnWYkUtqjVXW4mqPdoa0Vd6CzXxvScG1RmtiiIJjbbt2aomrQmDZmI5iPH86j3iohrg9m5RynKHHi7IoibNX5Tsslb2XeVm2r4V9rFyql6VFR2u4NkF6mHZ/2j5Sa4V/ar+IRrJSqbaEZlVFl4WgVoWOTrE5p3RglbuFaX5fZnG+sVrB1JOqg6+zRXBLj/l12mKOIsecxoIqhk+IwDnHx5ueHIrCnE64xXhiqrG0n7CHb4NkmB6JTDltaU2+MmW9s2qcq4ikxKp2WbPOd2+kgktRax2lrIODd1Ovq1aDqlqVVZBQlaOWhEFyw7KIvMeHVmY9hJ5whI54nkuxpIujiFZhojyWgGZOnZJ7uEBCqapvdkVpvKuhvlixiHSvRjaeWbxYUZBQVJY/R6ybhpWpgZSdJcVnnzuokkJTe7aKo0qHyT9Hb6t2dao4W4SYjIpqQ0epR3CcSJBjz0xwwEJTe8FdRH1jhlWUcbhChYeRqoWGZEB6ddNUc7Go35VkU4hmcUluqoTOmdmfwKa9bpZmnkeIsb1vX2XBaEaEhoiFo5qAhJpEkJRTa8NjbqVFiox9Z0tstJqdiKWIbbFVjXDOjIFUlKx2vJaNZGWVUNPOh195jaOisCa4l0a4iI2Kc6VA4nNrwWTFunxnvJWJalzQtYapVY1cRWhmVmCmI89CaDiOe2SNc6lHtlJifrxUkK9adkmcMt5fXEOacoGuXqpBoUK2PKB+qYHOg8iWuKnnMXB3Zpx4QYN/okZmn75BQq0+ka5Bd2zETK+ealbBtNk3ipGe1HtUp35/sHjE2k1FW3JNNlhdUDoxNlCxcX0cR8uSfsGdR3i8UrWXd8lOs8GHek+0cVymeLGKul9JQ4RZjYZ3l6Nqqn6VP4NPfauVRUKpf1fAf2SvsW+MPoellGKGS12veyeeu0W/pJGimbZ0T81+rI6Aoo2LjbvTr9O5ep6IrMOWf2yrL0RVgMq/nWx5eH9Uu1mVYkpjxJGbS6GDjZmQlGVkYpqqppJHZXFEu7aCalBRs2d4REQ+fKaCxJ+/iYa+a6iwe1DaZ07PY4XXQn1ReG2Ld4CNZqpIvGWyu2OBaMuHroXIS0eOWVgyYpG1bcCfMap7j4p6h5c8XcCom4Z8m0BQvX96jWCRdJhpkrHNRVI3SYC1m6mpoL+hoWA7rbIhh46Kf5ukcmBjbJRdk6pzsaOkVIaOdGWnZH6zkG3LraOBPS/bUTCyoMmXc0GtT3yKno1TrMGWM1VCnnCrQKFpPYawc6xgYG+DcH6NT0dOpoS2WL5FULizo8J0blKFUrOvabK4TFNxkV6kwExRsVVrk1s3uUddbpGvjyuSYotpzGBLWIRqyWqamKSotr1tUnyDlVpIXbZIVaB/k4BkX0aEu7eWTFdrdJuthV9nfKxOYYyqcb68RbC1qoule3RQyeBnc8KRt2BDn0OMtptPhseZUnyKVmhVmj20ccB8mGtrnoBoUp1mWZSTdGFBi6ZKbFKGtGNkv5JhglJ0S6l6ZHCEV5mOVT9abz+OT3xZP76dgaSauFtuTqO0jpx6iKtpUMhxiHeOsoyFsWW4rX6NjHixVHN+TFqMWKvHQ81Zoby6tcqQnrB4bnunnGd7ZmhjSraIX6xygw==
recall.0.own.o.bias 40 0.00156954 dzopOnFUNbBv/7m7k2SZ1pM4UyI9WVmkVN/KymHMN0rNLVbCD4FthA==
recall.0.n2.weight 40 0.00875312 +/Lv8/Lw8//z9On29PT3/Pjz9+/57/Hq6e3x//X79+nn+fT28+/v9Q==
recall.0.n2.bias 40 0.000836113 g6k+i5F6RLV5vZNnf+CGiWGFiDxboXMWAWJ+W4NCrSNVeHdZN5GPqw==
recall.0.read.q.weight 40x40 0.0179124 6X2BhYSFgH1/hoCCgoB+gIN/f32Eg4F/goZ9f4F/f3+Bf4N+gXyDe3zpgH9/foOAeX1+gXyEf4B7f3mFgH9/goSAgoN6gHqBgX6BhoGCe36AhPB/f359gIiBfH6GfX2CgICKfYJ/fH14fX5+hHyFgXqDgX9/gYKEgYV97IN8fYOEgYB9gX6CfoGBhH+BgIGBfH59foJ/hYJ/fH9/fn+Bg4B/fYDpgISCfX6EgX2Agnx/foCCf31+hISDg358goF/hoF/gIJ/f3+FgH19get/gYB/gYOChIWDgYCGfn2BgYF8fH6BgH+Dg4J9gH1+fYSCf4GChYOH936AhYODf4KCe4F9gn1+g4J9gYyCe3x/fXt/goJ8e3uAe39+hICAgoTpfYJ+gICBgXt8gXiBgH5/f4iCgYF+fX59gH6ChIOBfn19foGBgIB/f++CgoCDfnt8fH2CfYCAf3+AgIB/gIB/gn9/h4CFfH+AhH+Bfn9+gYJ/7ICBf4KDgXmDfIB8f4GAhYGFgYF+gYCAfn6BgIF/fH9/hHx9eYiAfnjveoN+foR+goKAgYCAh4J9gIZ+goGDh4R/gYF/goKDf4GBhIKBgH99fe6DhIOFfX+Df4CAgX9+g4J+gX5/f4N/goB8g4V9fnuEhH6Cf39/hYKE/4N+g4R/fIGBf4J9gICAg4F9f4F/gIKCg4CAf31+gIF9gIOBfH9/foDogIOFh3x/g36Df4OCf4OAgX2FgnuAgoOCgX2DeIKBgIKBgHuBfoOBgumBhIR7f3+BgX6EhYCCgH19foWAg36BfIB/fH1+g3yDhHx7fIGFfnt+84WEe4CCgXyAgoF/fnqFe4CCgYGBgYF9fIZ/f4KAgIOAgXt/gIGFgYLqfYCBgX9+f3x+f4GCgoB+foF9fX+DgX6FfX+Af398gH2BgIKAhX2BfeSBf35+f36BgH2Agn99f3+BgICBf3+AfYN/gH1/gICChIODfoB8f4B/7IKBgX+BgX6BgICBgYF9gYCCg4J+gIKCg4GAg4B7foKAgH97eoGJf4DmfYaFgn6AfoN+gnt+hId/f356gYOAgIB/goB+gH58fH5+hXyCgX2Cg+mBf395eYWBhIGAg4CBfH56f36Efn58gH6BgoF9fIWDf4OEhX+CfoN/6n6Bfn6BfX2Df4J+gH5/goOAfnyFfYOEgXuDhoCFf4J+fnmAfoGBgH33fXx7gn6Cg4WIfX58fYSAgoWAgoKAg4J3fYCCgIGHgIB9g32HgIGCfOt6g4B/g3+DfX6EhH+BfoCFhIOGgoWDgXyGgYF+gX+Ge4F9int8hXl74357en99h3h/hIR8f32GgoOBgX6Eg4CAhX+Cf4J9f4KEgYV9en5/hHztgYOCgYJ7goB+fH2ChH5/foGDf3+Cf35+gIJ+gX+BgoF9gIV/hICBgPCAgX+AgYOBgn+CgoN6gIGBfoF/gH2Be318f39+iYKBhH+FfoCDfXyA6X2CgYR/hHyAfH+Bgn2DgYB/gnx+hIOBfYF9hYB8gIZ9gYJ/gX9/f33xfISBgIKAgYJ/hICAfX6AgoWDfoN/g4R9gYJ/gXuBgYGEf4B9fYF9gOt+f3+Ce3xyfH+BgYSDfn59fIGCg358hX18f36BgH+FfoCAgn5/goR+8IWBfoaDhIJ9gIB+gYKDhIF+goOBhoCBgoGGfIGAgIOJfYJ/in+BgIDvgIOBfXx/hHiCgHuEhYKBgYCAhISDhIN7fn5/hoCDgHx+gX95en+FffZ+gIB7hX+BgIOCfYR+gX6Hf397goB/hH+AhIKFgoOEfXyAgn+CgoF76n2BeoGAgH+Chn2CgIGAg3x6fIR+fYh/foN9goGFgn99hIaFfoSCgYHpgHyFgX5/hoJ7f4B7gIN+fn99eoCAgH6Cfn5+gIR/gH+CgYSEe4CBfO6EgIGBfIWCfIGAfYGFf4F+gn6AfH56hoCBgYCBfXt+goR8gH1+fnx/5n6DgoB8gIJ9foJ/eH+Ag32DfYCCgHmCgH57goKDf359gX2Ag4GCgYDkfoN+foKBfH+Cf3t/fn2BgoKDfoB/goR/f4KAgXuCfn98hX5/goOBfO6DgYJ+fn6Af4OBf4OAgX99fIKBfIGCfH9+fn19gYd/fn+BfX99hIKA6w==
recall.0.read.q.bias 40 0.00143883 baZUay0jvFftPyahSl5nsVgfcAE7iL5iiV3PwkKjjAFK1J1mR2ub7Q==
recall.0.read.k.weight 40x40 0.0175671 7HyCgn6FgH59hIGHfX5/e4J/fn6Cg31+goV9f318fHqFgYKBgX2BfnzthIV9gIF/fYB/gH59e3yCgXuAg4KEgoSCfYJ+hH+BgYSBgYeAe4CCgPR+fX2BgoJ/e3+Ff4GCfn2FfoCDf359fX+Ag3mDgX2DgoJ/goSAhH9/7oF9hYCBfX1/hX+CgX2Ch4F/gIB8fHyAfIF6gYCAfn2Aen+GfYN/f4PsgYOAgIB/g3t8gHx/f4F/gH+Cg4N/f3x9g35/hoR/gIF+gH2Efn58gO6HgoB+fIJ+goWCfoGGf32Ag4B/gIJ+gIB/gYCBf35+gIR7goN9fYR/+4OAgH9/gYN/gn+AgH9/gYF7gISEg3+Bfn6CfH97eoGAgH2AgIOBgX/sf4OEgIKBgH+Cg3l+gn6AgIWDgICAgoCAfnyDgIKAfIB+eIiEe4GCffCBfYN/eXx5g4SAfoOChX6EgXqBgn9+gYGFg3+GfH1+hn9/f39+hYOC7nx/hYGDgnl/g396goB+fnqAfoGAgoF7f4B/f4WAfX99f4GBgIqBgXvyfYKAf4J/gIJ/eoB+h4B+gX9/g4CCg4B/foCAgIGHf3x9h4KKg4R5eO6FgISFfX+FgXuAgH56e4J9gYF9fH1+enl5hIR8fnyGg3+BgIB+goKD/3+AfoKCfX+Bf4CCg4WBfX99gIGAg4WDg36Cfn2BgoB+hId+fIF/hILrgHyFhn96hYCDe4SBfX5/g3yAg4GBf4J9foB/fYKCfYOHfHqAfoN+f+x+goB7eoCBhoCHgX2CgIN8g4SChIGCfYJ+fH9/gXmDfXp2f4WFgYGA9IOCfYGGf398goeBgXp/eYODgYSCfH19foh+fX+Cf4OAhXl+fYWEhYXsfIKKf35+fXp+gn+DfX98fIB7eXqFgX2Dgnx8fXx+g4CGgX+AhoSEfeaBf3t9eYKCf4R8gnuGfn17g4V8g4OEe3uGiX+Efnt9gIKDe3t6e4KD7YCEgoB/goJ6hICCfYGDiYCDhnuAfH+CgX9+gX6Afn+Bf4F/gICBf4HqgIJ6h4GAgH+Cf4F9gn+BgoF9gYOCgoJ7hX2BgIV5fHyEgoCGf3yFf+x/gIF7eoWFg4KCg32CfX17hIF8fYKAgIaDgH2BfYSAfX2BhH99g4GA7XyBgX6AfoKFfX+AhH5/goGEfX+Ef4GDgX6ChYB+f3+BgoB9fIOCfn/5fHl+g4CAf4WGe3x9fH9/gYB+goSAgIF8fYKBg3+AgH+AgoKAf4CBfe59goCDgYCDfn6AgYGAf3uDiYR8eoR8goKGgn96hICHhn18hn53fnp75nqBfIB+iHd3fH97eYOFf4SAf3yGf4SBhH6BfoSAgIR9fYZ9en57hX3vgX2Afn55f4J8gX2Finx+e3+Cf3+Cf3qBhIR/f39/hIN5hYSBg4CAgvGBf4B7f4WBf3+BfIB+foKEfoOAfH6AfYJ+g4OEhoJ+goF/fX5/e4CC7H98g4F/gIGAfoGBfoCAgoB/gXyAgX9+gHqBgn6AgYB+g32Bg4CCgX30gIJ+gn+CgIOAgX5/fX+BgoWAe4GCh4R8f39+hH19gYGDgoCAgX+BfO5/f4SDfoF9fn6Ben2HgXyCfH5/g4GBgXt+fIOFfn+Ef4N/g4N/hoB+8YGFgoWFg3x7f4CAfoCAg36AgnyBgYeBhIOAgIGBf4CDgH98hIGDgYPzfYGBen6BhH+AgXh8iICFhIB/hIB+hYaDfn2Ah32CgYF+gIN9fIOBgPd6gH9+g3+BgYCCgISAgHuBgnyBf35+goJ8g39/hIF+fH+ChICAf4N+7IGBf4GAfYV+gH+CgIaAgoF8gYWAgYJ/fYZ9fYR+en5/gnyGfYeAf33tfH2Cg3+BgX98gXuAhICAgnuDf4KCfoWEhX5/fYSBfH9+fX6DfH+CgPF/gYN+g4l+eoF7eYSJf4J3hIKDgnqAhYR7fn+Fe3qFfYJ4hXp6e3uC6IGEhH1/g4J9gnuDen6BgYCDe4CAiXiCgn+CgoWFfn9/gn+AhYGFgIDme4F8foSFgIKAen2BgIF+fH9+hoR9foKAhH2BgH6IgYB8hYGAgoGDfvCAfoOCgX6CfX+DgIOAgX17foN+goKGe3eFfX99foKAgHeBgX6AgYKD7Q==
recall.0.read.k.bias 40 0.00124136 k0azzsbVxN+Jci8NWORa1QbrjuIa5NGES7BnEVSYDvP/FdaJyuIn3w==
recall.0.read.v.weight 40x40 0.0084313 +oR6fYJ8gYCGf4N5gISFin18hoB7gHuCfnyGfoSCgoJ5e3x/fYiBgYHwdnuBgH6DfISEg4OKi4R+fXyAfYN/f32EiHh7e32Bf3qAgnmFgYF+ffuEfYKDfXp9foF+dnt7gYN/goSBgH+HfnqAf4F7goiGg4CEd359fn+G+Hx/hYF9fH2AfHt9foCEfIGCf4CAiIF8iIKGe4KDg4R/hHl9fX2CfX/1gn1/gYSBf4CDgX59fIZ9fX98f3eBg3F+eYaAgIF8hn6BgISAfoWDffSBfnp8en6AeHl7gYOCgYOAgIGDfXp9gn9+hYaGg4KDeH6BfoCMhH2E83h+hH5/fnZ5eIKBiICHgoOBg3t5fH9+gH+Ch4OChniBf4GBenyBf3/1hIKDf4OChoSCfoB9gICBgnt/hHx/fYV+fX1+f4CGhIKEg3h/hICAgPmAhX+AiIOFf3uGfniBen94gYV7gIOCfn5+fYB5hYCDfXyEgn2AgYJ78X2Cfn9/gX+CeIOBgICBh4SBiICBeIGEgIF/g31/fIJ+gYB9d3+DgHrpfYN/eHuCh39/foSIg4SCfo+Fg36Bf4KHhIOBgn93f4aGfoB7gHWEf/l7fn12gIV8goh+hH+Gh3l/e3t6gYOBhIqHd4GDg4N8fISDgHuGgYZ97YGEh392hoB+g32DdXyEeYGAhX5/gHZ+e4SCgoeEfnqCfnt+i4KAeYL1goN9eYl/f313g3d5g3mEfIqAd397gHuJh4CMhHt7g3yAgIt9fHeEhfWIfXqHf3uDeoF1e4WCi4CKgHh/fXx4iYWAiIN5eoR9goGKfYN5goOF/X17h4B5gXqCeHqGgYeChoB6fXp5eoeDf3h9iYd8g4KAeoR+h318fHr5hnuAhH6Ef4mEdod7gXuBhYWFgoh5fX58fIGCe36BhHWBfoOBgX98gPx1g4Z+goCPg36Een94hIJ9hoSGfneBi4N5eoN+gICJfIJ5hYODinx6/IB2gn2BdnmIfYeBhoF7fXp5d4mCf4aBgnmAfYV+inx5fIiBg4R/gILue4N9gH57hImGgIl/eIGDf3uGg350e4aIeYR9gHaDgYh8f3V2hIdzf/iAhYCJiHyBfYN5hImCgYSHdnmEeoCHhnqFe4B9hoGCgnx7eYOFeICB7YOBhoB+eX19f4aCgIGBhn59fXR9h4N+hnp+d4B8hnx+dXWBgHl8hX/4gIOFfXp8eX+CiIR5iYR6goKDhHR/iX+BhH98f4aNhISBfH2Cg4OAhOl7f4l2fXqAdn57fYN6iIODdH2Ih3qAfYB0hH6HeYB4doOIdIOKgoV//4h6hnuAdoGEgYOHiXd9g3Z8ioh6hHt/doN/hnx9dHWFhXZ/g3+Dgoj5eX99gnqFiIOChYl2eYOHhn55hX+BfoqAfnuEf4eFe3mNfH1+e391evZ8g3uMfHiBfoB6h4eAen6Ch4B+g4F8gYWDeIB8fYaHdoWEf4KBhYV7/H6JeIGFhIF+hnt7gIaAgX1/f4aBg36Fe31/iIeBf4CBe39+hYN7gIT1hn6FgYCBeYCCenyCgX2DfnyDgX9+gYF+gX6ChoZ5hIGBhoKEgX6JhP16gH6AhnyDfHeCioB5fIR+fYCDe4F9g4V/hH56in53gXp/c36IfIWC+IOAgIF+d4KBg3+BfXuDfYKEf39+gX+ChoJ+gX+Cg4aDf4SBgoZ+e3vwfnyCgYCGhH10gomIe4l+fH6FgId8enp6hoh5fYd8in2FhHeAgYCCefWDgIKGe4GBdX+FinyDfnx7fYKFeH16fIeHen2Ef4Z+g4J4goGJfYGH+4CAhXd+hHR9iYd5g4N+eYKAhnh6fn2GiXCCi3+Gg5CEd4t7gXl+g4H2f4t9fHp2fIWEgYiAfH6EgIl+e3x8hX17f4mAinyBg3x7enp/eoSDevWBgId7dnyGh3yFg353g4CHfICAfYSHc4GGgoh9jYZ7hX2CeX2FgIGA+Xp+fomFenqHfX+CiX+BeoKFgoN7eo1/eYF4gHV9hX6EgIaAfH99f3v5g4WKgnt6hIF/f4eAhH2Eg4GFfHmLgHZ/eIByfYV6g4CGgn1/fn53hPKBind7gYWAhH+EeYGCiH6Ch4N6hn13gn1/fH+Gh4KFe3+Df4R4eoSC7Q==
recall.0.read.v.bias 40 0.00122828 /hISa2tMYpWh9C/Os02szR2yndlXoCZRuuo0ASxuIMrBwaTNDN1AeA==
recall.0.read.o.weight 40x40 0.00445383 +oN7eIV5i36LeX9ohISPl3d2lYJ0f26DfHOFgY+HiohudXp7eIyDhIDid3Z9f3uEdIl9e4uOkYdwe4CEdIR3fX14knWBeHyFdW9/hm+JgoGAgPKGfoOAe3p9g4t8cHJykIV2eo2Ah36MinR/fYt6iouLin6Qa3GIfoOG9Ht9h4Z8fYWFd3+AeoOOc4OLgYB/jZNvjYCKeX2GiYmDlHN7fXh+hITwjYR4fYWBgH97gH+Fao54e4KGgXR9i3d5fYJ6kZB4hnt/hHyFfn+Efuh9gnZ3got7dXV0jYZ7fI+CiYKLmGuEfIl6gJSViYKRbXt/f32Lh4OM53N7jnmDin15fod0kHOEjIuDiIWFbnp3d3+LhpGGg3N8e4KBeXiAgIHrh396co2Gi4x1fYl7cHx0f25pjnWKfI2DdHJ7d3WNg4SHh3aAh4GDf/Z+gnGMg4iSf2eZe218eINocZN6h4OMfnh7dnpti4SDgXh/hXp8g4l544KReX59c4eSZ4KDfIOAk4x9fHl6bnx/eoKFg4OAeH5+fIF0cnmIfXPhen98cXWCjXqDiICNj4iFf4lxfX6ChIaCjIWGin2Gd4aCgX+Oe3d5f+91hIF7fYCAgo6Mh32HnXOIgH11eo2MjIaHa355eHaCgYOEjnd9fop43ICKi313hYqJfICHhX92gYOEgX9/fnR7g398foqIcneIdW2Lg458d4TyhIN7d46Ac3pyenJwjnGIeIWEcnSBhHmMiYeLiHR9g3V3hoN/c3OHh+yKfHyJgnN8bnpobol/i4CKg3Z8fnx6joSAhY5ndIp2eY6IgYd3hIOL+Xl8iYlweXCIc2uTd316iIRzcG99dJaKg3p1mIl7iJB3gX98j3l4d3T5hXZ8koONf5CVa5F3f3t6kJWJg453gXSHdoB+gIGJgX99gXiIg4iKd+98h4SAdH6MhnaHgot9gHt9hX+EhnOAiZVsc39uZ5OGfYR4iYN+g3mD84dxfXyEdnCVdn15hIZwbXeCbpKGg4KAgneCf4d8h4J3d42AhYh9fYXlboF5f3hri32JgYqBcXd+gXWMhYB1d5CJcoiFeHyBhJSBfnR0ioxqfO5+iHyKiH5+gIR3g42Kk32Lb3N9iY97f3+AZ4qIi3yEjIaDgn1/hH984YF7fn2Ea4F0hod+eYd7doB/fHuAh3+EhX5/eol6ioOHe3Z4fnZ9hoTygn+Df3d9boKDgoNyjH6DioB9gXV7g3x7hHeCfoaGgnp1fYRziH19g+J0dpJvdnmAfX15dot9hYOIb3WQhneEiHtzhoKOa3l2a4ObZYSQhIt9/4t1ind+cn6Dg4aLnHV8gIBzjYWCjI51eoR/hoKCg3uBgnh2eIB3gYDqfXKEgHiDiIWPeoZvc4R8hIV8hoWDeISHgnhzhoJ+dXiMfYiAgX95g+GAg3mShXJ6c4h8fYOOf3mKjH2Dj3qFdoiDd3t/gYiEeoOHfIODgoR5/H2RfH+Jjod2jHl3fYOIeXZ8eH2JhHuBd4CDio18f4aDgX6Ci41/eYjthn2Hg3p7en2EfnqIg3WAf3yIhYdwinJ+g46Ne4eBh3x/g4eEfn6Piv6Ag3h+gXR/fnODho9xgId+a4aOgX94i4SCjIVrl3Z4fnl9bHqFf46I9YOBgYN6bYCFg3eAgnx8foGFfH+Ahnh/f32Ci3CIioWNf5CIfZF5hXfof3t/g4WGhnp0fY2Kd4yCf3eDg5N6fHNshpRtiJN7lHqNlXF/e4GEbu+EgoaKeoCDfH+EjX+CgXh+coWEf3dvf5OCfHeNf4qBf4Fwj3+bfYeK94N9hnd7iXN2lIpviIZ+eoaAi3J2eHeKlWmEjYB9gpyKbpGAhnB+hoX5gpx7cnV1eYyBgId+e3iHe5F7d3Rpg4R0f46GmXyHjXt/dXF+c4qJf/KEfIh5fnWKhXqFh350gYCRfnh0bIiWaYSNiJd+npJ4gnZ6cnyGeoOB8Hp9fXt/gYSJh412i4eDd36Ki494cJJ9c39yfWZvj3qDd4x9fIR0e3nwh4qKinZ3joJ7fIyEf3eLj5GUdV+bgG2AdoRicpF1hnSOgXt/enppheqFmY5qfIBxYpOHdoZ8hoV/f3+Ne4J4fnd2eYCGh42HeHiBeYdydISH5w==
recall.0.read.o.bias 40 0.00119159 tezYWbObcv+elY4Ks6SiOt7NJaVtE3q6T7Luax9zA5PA5L1ypr8B5Q==
recall.0.n3.weight 40 0.00836813 /PL3+u/z+//6++/28/Tz7/D19Pj17fj0+Pf48fT28u7t8O7+8fX27g==
recall.0.n3.bias 40 0.000503787 xGJ1f5e0lGRvn0nUa0Ikf+NfxkeAz18eGo9gamNTTDsv/3WZV42qgg==
recall.0.think.0.weight 80x40 0.00204906 hJGLXLmNc4Olh4S4Z8ckiniDlqLcUaxuPGx3QUV8QqacZbO/ZGZmjL+IhqufVmyvZaSlTEekKKxoKV+Jr3WDW1GDN7R4WlI4d2ikXrSirYCMTIBQXZGDoa6YcNU+w6pJvUW0j4mDl6Bvls98jze0bns+rWagXqmHrp+ggHd1YmaSqMPFuLenpGtXjYB4aFs4gWZYyMxNcptvXHWWvEgsjGWXp4mgfkd9c42baWy1Jh6nhDtp2ItImjmHm09fOMaSv7ZTop1NimSsTUO6i399Y8ZaRIM8uGCMZhXkm2NtuIaUQlNHY1qQiVOyWWZ2l8WizXBql1ODPaKvllFIi6V2pcm3R71yy8tumLc9QjxZwWuFonWlQcZ/0YfVxIuno4qjxKC41JDQzB9pL2nQmWGkb6mUNkqsVWxOqaqUUpPMYdGE1LVnOrcfroCaPZeBrpueTE0sf8BLkmSt0MK3youDrk01h5InnYh0wBvPZm7osIJlqIbPqr5bblilvGNxhVA9eGA3t4Rr2y7fargyjR94jpJgZIFm5bptd3RUj9NxTWawkOiTZsA0DChPI8DZuWd0bp6UW23AWcRWM6BLfGnLcrpUaltduJGJwodoOISvpHlvXs51ozJ2j71fS5upe5ezrzg8oo9Etl1RaZnMaphTjGSDs2NkNKlicHPPb0NyUZ1ZdNYzWG13ZX7KmySPTrXphGiObHrQf7KmVltkak+ovMGyw5GYSKpjkh3EctyvtUOGMolKe5eCbqmJTMeHvVyWp2+EcVxQxW14ZEFreXq1ZWlDlnWtrstheF6nWMhHmTWSv7atYcNhUz+rXX1Tb4wkflp9VFBIu660h6PTI3+OmkGbnNOguVE5OHWWYGDTTTl2M60XT1rcjrmfqWrMbpmrP4FreExYkE2+TbtNIrWUpik/Y0rY03w2fDuZUj6RlZ5+tK1NsI6qYH90ZoLDuDZ5oLgvYn4STd0rJL9PPlF+bWCEXHR/Ix6KVZhPjYCGnKSRhsGv1JtvdqstUzR2w3reOaRspINWdk1EWCWCdLdOQoK3qmPLQyORuZRCcDDLTB6FpNmAssRmU3jJM1AiXMNydFWPUnuVmFRjinJWyqN7gWZWtm5Hoq5fS1mYSsulMYhqlaVcxOS2Q2UoMrwwrWZhTrFKa6+kfaZ6oDekZa+80qmGZj19PV6HUlU/lqSiU5rGpzjFkWPVXVaUlGyjtYNpy7m3q197uhtNflfiWY7Reopcg4OgeYa/wEN9ZMaNmnYrbqWAxbiSNr5iTm7FQ3ZqyqqNqoORcZuJCU/CtLh/aJrjILtpqpFpompSmn2NVTh7otFekNNvoJ2ieLPNRJpRfEyInbbKnCtRk36tbMGwoJN6PntktrqCvXxKYYBs08nHeVGLZIbHfLyzmj5ha16x0klqI2tyeVUGfDlik9KKpW9rvxRIj51SXriSi3bBcZpGb5uFmXSCYY9OU3uZhqmkT+aCcbF5jyjExUGLOCo4bdFnmY1yYjJm0omwfJe0uWGSUeuOP2nWMWaFumxjRJJweL08ojmszXtHvJzESa9LxyuWaql0n51tWcRcoX0psLuvllBOOcd3eLPYYa15dMekX4+we5ZfiVanzDTAvNhXs3p6oLTEaD02ObNPVqi/opTKVb1mOr9vl2meb7ubuGM1PL6pSF/KlY5EYGpOl9mjrX9HNV1kJ1N8pkZVWZCWkk+lqKO0vGimL0wgrrWkwaN6nEuIYYdKq5tJZ25TV7ehsWzEnKUxtKZ5mpV3g7Bdc6hCnEm+iHmqaFxJk5etqo86pd83So9QmXu5aZR1t5CCOSG3S7y6jpyZi6t2Xi+ANoZNuanLn6ZmjC6yVK6bVFJTdLp8urgxXr6csrhwddOjPbrer4KqftPMdp3NUUGsdZvAdJinvHKbf7+7h1BbkSi5318oo7HSxkTDfVY92oBriZyYuRoqTqcll226n2Rt02vFtHQZfZ8ryaliQZ1inV+imUGHcJtWqz1sqmC5QWKOgHfGuE5xgZWQYVa/RqA3ck14rteURWehaXa4Ju2zkIGTPrdXfFZb5WSEy8ddRZN+PFylZOOYT2lxY7lIqGZW1CrId4lQjz+8pzuBf4nLm3yyr6dXd7h5rK+peFQmrpQgnFsublSnWI4h436XqY42hsNGPKaAa3FTroouiKu8sMm1QZ2kE7o1VkbDfnfCtnTSTKjUZWB8pYHK0i9RcG9AdrYwN1V1u3feSVucrAecflwn32EdwTS/eTljt2R3zHlqfZ2gjDVtgClAIxhAonpsrpVTrF4DaIB9Vu1MlNJOptc3fYOOLduieqtfkZl+fc+gl2FVKZdwuNFCaNCMSUA2ZLJUk787p6N3g4q2bpzLlcmXZXcwbYqeV2it4Yxm0VqHkUMnwn2cc51Ahm9BVUl2omKQWHuteJfHqVl6Yni01pt4IoWWo9aT0I+HSrR/pFWuXExGN6C1daTOXEhDf7jReZ6SxEilJEhGYZ9yfz0/ja6tVIV+5JFqPIW/eUeWQFxQNxh8dKeLnndpJJR2ckSSvqfTWVB2iy53U4BDUdJtOnqKaqRlTHFUg3liZqq3jkEvXUipS3+BWo23sHo+1Ld8UTJoZmNYQkFLfZpmWcJsT4ZYJnwqusjEm1BmZipsfsWnY5N/Rm+1l7auhUhnWje2jYI3jn14rj5iZ1UpO8ObhpNBYauvs0k4ebWPg22OcGXNp7o8Y5CdzHqEsInjWlzvgFqtonrNiZ13W3Bvgl6pkJqjQUFueLGHarOilOZTzBhmgo68WGCffY5eu4NfcVVLKZRqjlJ6aUiJV8TBVrBTYj1QWddpa0ZispSMQNOSqXduczKpeIGqdVdYy2eBtl2uUi1ab1Orem+lqMGshYtNaZFiRmSlu3Bba2KSlVHDo8V+Ls863FBVlGSCnr2dNouFfXN8qomPpmpdiseLkcqWtq2GhI1ShU9ujHhOUYRHlamuvI5eJCyxoJeuhqKS1V5bQnfLWKyBm59EujQqHXNncG+mgH91w21hcHnPSYh4RsCxb2GPeXOWhzVRVIOrf5m5Q4l2qUXQq0KnKnhosmy7YMyjsVKVYLuSZHOMyZRrsm6ZQ0tEjWiziVGdqCOIRn+dP5dWt4yJl2UmdFFZZ3jAhI+x0Gmqmk+iarmOeDastY+giLqOl1+OjLCTazNWjCSyqpWwg4lWaL+5fK18d1gvUUl7Z3adfjuGXnS6Vl5Da7ZrHnKTr0pio5lzpr89famX11VRprGAgHurrGdmL1E7nUXiO1gxsTVLqaeZYjO5kUxGdMpJlG4sToWatqXDu8fEV2uVjpmFkqyliUyZenLUw1xNnVxbhXZOo5y9fdqgZ583p04otsOAjJVRrc+ygTlLXNtyn3Vfyb2+THNQLESgao9kxas7eXuwSqyqdWR/jW1tOXyItahwecZ0fk+Qo6+PpbTdkVGfuJqviWq+x5mLLp5dQUSSxx9S0KLBy3nBqT1OU46RinChYkA8dsPPg3uFpMzCmXGajJfBSah/U1V6hkRbsrKNM4+enFV69YJUm4yZbyo5iDRLr1B/Sn6Llp2klnWSxqtFeV9SmGapJmJdm5BTckVkYz5PnnQ21lGvgbSfns9CW8V5yJZUizm0bmh8W4FaiZyjdVHWZbVrOGp9nshRrkSOhbZgmYxdyG6uo4hyZbVmrbZOPbuqQZVsMn5dIsknoY67i89XiXHigoqAbqqNkb5hcz1NmbA7opW/TnixgJ9GWd3SdWUur71mTr1zsFxIdGApbbFZJ4p0m5alsYVUhqxeiFglUbhJu06INDkNlqXBkLJFraktRYAqs1ZPpliWX1MfrUBtOaOfjnxu0XeXc6q4boTkZTGpeYgzhNa/n1BpYQ1ZcDKWIbnPOZCW02ldmqJRo2ErNJuDpVOegDWfaMUnWJRZLH2Xya2UZ0qas23fP25SjLiMPJ+rbazDt0fgM5NFh47kDNzegpBiSId6R5BKXA1oOM1EtJg6o/DAPW2LwHwsLHmhp5V+WktJL8NnYDg5cGt9bGmbPM6Buklji9afnbNqLmooSlGMr1honqFUXpaEdpYujM9kfa6PqcOdvKmRaz1jXyt+UGRv2eiRq5iGOWg6cFB5SbZvaNrAAWqNmYFQbeRxRE1xVEFwQb5GhLeVnaO6ZEyKl4FBh1axiGCP31R5W0RKa5yhbIWyRqQ5jUBZ4IIQJ4iUY7ivm5+zh8RWlFJVqmR4NLloUq+MgT9jWnGYaqCpfHEYalfeqXk2aaqzpIJgpoKwQZOSiKI=
recall.0.think.0.bias 80 0.00141118 1Se1sHxQIXbndF2pxMpK0L/M8i/Nis82SnU6Aw7KyWgBzbItM2u0JjNGnrxIFWwnBpplEruvqFRIMzYan56eVKMjhCgLmYy9C9ZcLJ7LR0c=
recall.0.think.2.weight 40x80 0.00193523 nz2sl1OUYU91caVtc098UIiMSnVYUD9DP3uzUpYroGRjiFavg2BdpZm4uZiWmYtjTF1OYltJV6WInIO4rX5/P1S4mYo+oWdW14PBk7KawIdxoH18LIhWYa5Rb6yfk3p1mY+mnWWqllG2tXBYeoh/qGi2f6Fpu1ZvVjlAUct7scyif3ZAhY6GqK2nYIhYjd2dinhqmHx6XoNlSXq9W3teg1WHomWoiIiOT5Knh72NdFKxf6hailBPaHFk25Wpf1l8k26Ay8ecRmzPdt9db4JSorGWrIuMtGuRl6iZvkFtlmhnlXFpfnazZ91ucEfHf7+Ji6+NnUlTPYGpVHWaln9wdqtYc5JTb2eghoF5nTqoZqLDp31sbkaBaXaIzaOdtjxbeomcv1qNRnRwfbBbfVNZpX10sotun5SPypzRQrlfeZyXUp1NxXeMqCkzU5NIcIuOi3Z9rVxhiFxsZFJ/mrtxrphnbVVdZp9PmaF4SmpDhZeNQ6JpqKqgOmCLNGhvl7FzMVuRgX1iTZKEZ5RFVUYXe6qFWLCju69DWrzbl5yPeqKWbWw4coiNh2+6y3+Hsm5yj0yEq8WInl2Fr++zMriznonEU3lUu2+ZRGpmnpiaeH6Tr5J8srVbTcp1y0SWv4efpYmqg590mUafhE6Ut5BLi8isOJJ8VoVeUYJfv3lrXoOOfnltmXCuU1d7r5ZxPIXLaHtHdrJ8v5uk53G9gpx8r4eTqnxrg4GRs5lxdotnkUuanWFgTYpre6Z6SqKJw5CKdqlVcHJkZ2fCtTZ/dk1IfJ3GUVIub3SUTnA3aI2xXIher5ZVgkpNnoJNuKmlkrGPpHtRrJpsKEpooTyVjp9xeaKSdX9/gmpJMm6Ph1eiXk9hpIl4hoA7Top2f058Yp6HYHeVXXKZP3NTS5tiN3RVfpKIUlWoU3mOfK5soouJVIpgua5HnkNFQTx/jEV9ajx8inZmfG9DnZSodbJUpLplc2ljhqRbYKKHdVqkjTPAX3tvcVNkeoiXbVGJlp1tkMTDp7fTZEtfo2+Dk3qrlYB2jpONVH9P0aC5bnJula+GmHi7s3AmmL1omoJ8irdfrGSUcE2WdGqNorKZkMNpT8iAmp1WuDm/TphKglmdl3CyvaOQWtZXunxpmK1ciouExGltg716TbF9Y3qPbLB4qHKAw3SdjmpJe6hmU2uhjVBIaZCMkVF8oZhQcUJvc6egMmNASKJNc4V+Vm2lZ8fbfJs8rXGJY2hdVIdlj3poj14ymFd+ds1lVmnGQJt3koN7npqib2R5hHtlP5a5fWV/Zm5xj25JWruEr62DbKiesIBYhaSNxLKdRHhgj724emNGoGFqvXCOf4qfTUORq2ORam1uR21okLJcr55slpWukVh5P4lmecKvd32noblIPk99slaVQ6XSt1egkHmkmzhWlG1jWDitY2Qth6BeL28eg9g3m8GPQYV5XpxQZr9aYEZXwI2/Z34/p0KOYWhOsUmyZzWfW5xikV5ig4WRy3ZjnWVmbJhTdn64vEljbtKUkMRZoHSNt49xO4q4YE9aOTaMuY1za7ysbWVzy0pAvIeLap/QmGadUi2+pGJCunKVFniLkW2UYYymbZ6epoqXW46bgtWbiZhZu52coohtd3dfZLtmWWWjcUyDg5mSZ1SDcD6Hg4SVbXfLbl1OdISwpbaqnKSMWrZLT4h6q4SteIBhtnShQItqt01Qr3VZrY+YzJ1KRLBJmHtGjKpDVMZ9UdFhd01OVIG1fLSwgXZzo7KQj26TSGSihZzQf6ZuZ2d0YHxqgHJxg2d5fYKjbEKigM6UV6xvbGpkjahBopScjZ5+gsSqi5RuX5i8gmZdhH2lkkx+mWycV3irYbGUXqqVlJGpX4G5nKm3po1piqxnqUWSnMt6VltzmF2+XEd5daV5d41aX2SfsItbqoSElbOXVVCWmmO1X19+saVkrGBDaI2LSYSrmqh0Um1qapOxQzxYXWWJZ6JrWHJjYFRpX2eYll1SWqaUZmR8W1+xmGDGTJ02pFNRj7Feanp0hZRshX96UWh2iZdMj4zJbKiJdFW8dXSGj040onOSajWSd5tisnF0Sp5c09SmeJZNgHuRbc6BqaXIfJmnX30BsqGOhDh2oiupelQb3KOZoU+rcG/Epmtoc2ZlXmVuZYmdT3u6iHGbeIyjiGyCjMKDro5hZmV1dHGFfVxfV4Rhan+HUMeTdJmYtlWla2ZRR71ld2uHgY9Xw6mvk1aNtXCwx15xy7TYZm6ogW6NxY+GSq5jjbFEppFXhqiZm4Z3Y33Hkp5eRG9YsZPiW7F3PnqwzEF4UYRnmaZ7ga+xz8Fwd2Re3omndmecvGpXnphWjXtwaYuufcOuc69gtnZ3onlqlla9rXxfolZyln6Ao5h9SFqRSp1eZkpskZV0g21iqIKpj4+TwU+0i4CSh3NWcj+SRmx4m1WPhoFSWkmOh6RgoGKSXm+zr2dDqGdweHOcUKyjR4Wbgn6eZaevukt4QqClOVKwvYR6YzckXIC/2Liju1NKTGxaeGt5XlmVg4uUgmF9XrpYdR+rFINvWy2PoJ5ZU5tNoX6am8p+f3iIiWRlr4eueJaEcqdXnC+hQ1yFbMd0u3Oqq2eJZ4xfhKqtfmlRRJioY2yFPpdeqayTX2hOZsSFaW5aQJ2dlplIiY12aXumYX9yqHqTT4lVXmlrZMF4V3qhNKSFYMVtQ0BejKtMjYe8uY6kuneme2JinqBiV0RnhohVwKFUn794eFZUnkGRXHBPY2nOd9hUr71foYFQSHJoiYqKZYCGYS9PWGSTcq1FlkRJnz6Blz9XrWKCqnu8eCyIjWVcfl+elmh/u4VfYJ+ZnJrGm1iaRLu2X5pjjJyrSKGVZEyFkY6ui4RRXKGmgYJdjFmFYKKejWx9YIBdm4BIZVd+aECKi4CRZI69Ro5blJRHrHTD28lSdF4jS098lqZ1dKqlkqdxdpyNaqCCgpNjqG06xmCCdoPMoG9VoFRsaKeWcLPOhrhrw4x6q6uJmZ9tb36GimJdWkp2i36CfpLBm1Wqq46in2dLTl6ytLKGo2eby2Znj7V8Vp+zbKVxjISVoKqEpKmbp6qJf1tff3FIl2OogqBlToR+VkI3S5yoVU6iV3lcmK1pfppjdCZW0k2uP9Fsc4S6aIRfjmNUcZJiX5TFwmFVmoyKUYNCaMfHglGmWb9NfFTiilh8WKNJk6CKSJhqjV56qklvUHpaUE5pQnyEdoxcRXqliH2ff5F9T1qYkoWBbXOXW1yhZUBkno+wllqmgXpMW0hZWYGOj0hPS4+VUnalekxai5pQwLltYkh1qmKXhY16i4B1QnSajVdmuZqvpqQ6XYJXfrquZnOoZIepf6G9YL50ZnlwgYBHrn1XUJWqW1yXlXRTaco+yG2gUGiNcX6nOqZ/koqEgISBhaauS22oRW1cjGumr1JBvmZejX2i1IWBXWt5uruBdXKgTGlL0oC2p7WTn1NjisA3U5+flINPg2NNnHJri3CBvqZNyaGAiqiPY5s/hnlpYFaGU0OFcHZ+mTRmgZY6pENKUJmoZZTXnYRQT1dSNkpvY4t5c62Ap+VrYI1KSFqp2EeRX5GYcmtUfV1FMDimWZGRP8VgbXd8bYG5a76ZqXBjfpFijomt3nxVsoGSc26jTGeddXNvXqSbeoOMsW9dbKq/o1qmwMvM1oVkRW6Ja4imfZetvGBmcGGGk05pvpPOcXia34C/kbauvn3zXWBVlVKjgXxfiJWBeUN8hpCYb0d1dEVlZE+baZ+dWXKoimtpTqqZs3GdeZWPuY1PbHWEpF+iZVFkorlYn5tRoGOvo2CodpebgXObU6CMUZN2no5so4JwXF9oenZYZaKQUJOyZo1vbJukpHN8pVBzuHaSaKt+fGSGmkeNfLGtYHpZin1WVaa8c5Q3sYxvZallRZG9kUlXqbKXj210RHp9moRHZoBPWLUusn+JPYl5WZBrZj2EaYGIPWB3lV2PrJ4za7BtRnI1ZoeYcWhCdpyJmHyEcl9MTXponEOEjo96YYRWnFxANmZbXklqTY1VaKs2TmKFspNpdqGjvLpvSEV6dVmrl1GSWKuOTk2KOJ2NNWZtPlyppFeMYKNrepyAsHSoolaQrIJumpNvb7R8pnVbcE5mZqSGQ4ptWbtDXJqDpKs5dVqVdnBUkoKgw4mHlq8/S2WCdKE6jmpX6FlEq2R6n2Z0e1qQeJFOTlNXoIVlY2eYw7Gfbk99k5N3cHGbZVxIXKK9YneHiqpwN6FVZGImlZ8=
recall.0.think.2.bias 40 0.000877528 f7pyCxR4k83D/xxsqji178B8Sizqjlx2l5ZbMLmyUismuWLZ8dAy5w==
recall.1.n1.weight 40 0.00835147 //Ty7fP28vf09PT37/L4+vHx8/P58fL39vTu9Pb89fX98e/3+fTy9A==
recall.1.n1.bias 40 0.000614655 aaaakI1Nm8YonDx+S/+ZslBtqaGKqd+scXpwTIRCP3VFWVmwbFbJow==
recall.1.own.q.weight 40x40 0.00239596 uHUyS26qmpxRblKLhFSabDSJYpljcMzWZs6LbJRMpE9mqD51bUNrQF5ril2OpLKDXWjYf39kvXpISWeHRLxYrmI9rqFqwqKMvXiVcoqaTmSIXFO1bGZailGxsYZ6amfGSl25VZ5CX153Wp41jJG2ZaQ+Vn6u45ilb5qWTlZGkJmmSXCBlWmbSHJRkla4YMJVnntbalheX3CKpmt4ez9owotOgH+lV293OW1qVsCFvW6gV5hMxJRIYJ6YoZqvUlqut4O/w3+grbp7bow8pmFyfb1Rj+wjf8SQgXdiqn2uf35RoGItaHc4iYahb0eAXL921pOwXXCwbaVvM1OMrVNMlIK4c3qTcm6xm4Wbt4mpu5y1qaljZIu4ZZx1voGbcV5SoUlrc9GgPa5bVJJAmaSJZDeSZb25h5+dtUiRVHO5sr5JeS2vSIeWha1Ct0tgnHxTiFiYsWpiVZNSkl94l1VOT1GvfVxRvsSlw6dbWt5Wc4V+Qnp3VH64VFqAW4xBbb9UqmB+koaJNT10kp6DPXFwloQwscZ+erQ3UIWid4RoRrvujmBNbq3AkJhGjbyUsKR3zZzHt63Ccxm2cUWmq4FJY88crJ2I2m9HPaiIuFOGmGCcXl6dvj3Zd7ioTnY+Z4t7Y2Kjj2qNzjGCjz6EsAEhVsZfTD6vaJ67m4OHgH2qq3rjt6ViW2mtPDl8nMBkirqLqm1fomA+P5aAcjc+VH2hWVxnhbd+lkhoh3edfJWZqnJNh7Bwc5+liZaoxnhvNkOs1rqNVaM0tt3WSpCoJYIeiIqLuWazbGqIIU22mat9bIipr3JMqXaRa9tGm0J0kXq8qbFkvaSKUa9ndsmAgZueIVyKfHOZtMZRanRkb0kBLJX1sWZ7pK9kiGw3b2qanTOYxp1zb2tTWS6dnrNPplxLWrV8Oz/HYrNheXhfon1Fg2eOb3+hc3FdO328R7U8aYrCVEq1e4ZMmEFAt1RKbpqFT7Sjd1K1XkikyIdFsjFjOZKNTbi6p0KjdGN7tKKcrExQcTBflZZZbGVYWaaQkaZzlH+3uVZ+V9NSaXiNQZF/lGUeicfAQ5hOrrDCYIY+YIh8or82k7Veq2KFPGe5VFK2naJTk9yWnlI1ms7cj7qtiktbk4o5eEWSrsCHrotYqV1kzHSErKOsf3ugfbWtssKFmny0rahzhmKyh3Z/V3ZGdZRgpbKYZcWdo6NXg1qNhsROrLyg2Il5n20jqG5Uek9SdERmdkOwQZvLSlEtqHi/vXybnVCrilCUh5ypdMldlbVhGzSN34mXjYKuyWR9TYCcwpAvZ6ynNnI9pLFcpVulVklUT71ikqFzXDd9k7hzXaapOrF7OXt9m1+mcTOWaqWOY75GUXlsnHBwSlapdWOdS0LflziVQReKiz23kW1qpsJQmnJp22uaZ3LAgJx/kYxxsECTpXekaLGjK6jDiKxRXJGYx4R2Z6angqyHV2qCgJaiXqlkdnE6dHNuro6dmFloqeSiZoGOP0a5tVBgoMSElmtsUnGEMGjBm0e2nVCvqHhOhJ6QcmlYU5gXg4q3REC6Zn+5i2peOZTCsLpZrbhRW69TnqB0jWFRpGaph3GGnad6mJZsjajNM7I7XmFamZJgwJtzg4jFQ19KNsm4TmKSQ2JKboqdaKRtqWZpQWhkgKC1Q7aPbFSltSSHZImptYAzSYGkmIq+NWqnvTakjqB8gcuCaYKOVZNGf1eIsYh7hEdHknU9fr+hRH5laXRphj82gqSEbka/iG9iiGWhs6itTYXdmausZZ1JdMKhgpxwmcSUkWOUv0DUqHU3W4p8kUOJS2vERIFRvat5rKJQoKygvmNEk2ZshJS3m5JfsbJ/3L1whVCTjGS6kbN1cKdmSLeEwSy7yU66e3J0RcdWkqttQl1qmT9Go2tRfE97iXm6SZeKgLafRj9qbnRIaGY/uG2kiliDO0ZdjHlMZVqFvZA5am5wW41acYCwNl2siEhpNJqrYaaCS8G9hL5kY7N9jpt2mqFUkzqKT1J6TV2UU7yxbFp8WVOxXD+DviOzPqW9r2GlbaZiwoiekqPshT1Fp1RmTMI5oLtgh59Ylo6zmVVXlECmo5JZYDdTZ51QkGajo0aShbpxx1iodTSzbYFOe2hTPg==
recall.1.own.q.bias 40 0.00163107 rWSMDq13LcuIN7Z38rnScvZT3n7wgVqzkvRmyG3LTqpbflu9z39uAQ==
recall.1.own.k.weight 40x40 0.0024595 hV+2RaOJp5hTi0NnckCgZkWPp5xbltFbjTs1LpR+vEpGP5+KsbPAo1q6q5I8TLBelb+koJmQcWRqj72eTcOWpqs/ml6nWW6+SpSasq1+oF5KaS8/ij531YKO4LVavlyFWGw0kndCiVdXVIyAW2S4tnCTS3ZwrmmHuEiQw6VJp6G3oLeyqatIU8eYSnnIilqXOl1icX+aioKVo5lxU3dFU7eJUHGDcmRRS2K5T2pbfGVqfFt2j0tFS7uCRdvIf7JGuGDAl2Q3o56InmVaYY+yrsK9S7dsNnTCd6LNVmWjkLmMXGaJqyPSlXVgVGJSsMujqaBJb7JvzU9IkVd5ZW3EvlJSQ2lMkZuaYH+GTjxkUIdhlbV3rqBTlXY6gXhRqVK7cl5tzWNYtqxjV15oSL16smOchpo7cjmbZFqLl0ByV0U7jVNLrJtZv5CarqatcUxUeHW9s4a3lE10alt7Zp+0qMpZScpMdFdgSn26nb23eXzBe6pPs5Zak4CNx51enKBaj02Nerhzc4Omf55xZ2TClGaufUWwcXnKno1ALr3Htdlre2VwOGW/R3ygTaPFS6F6Jj1RsCOrorp1Mn21triWlnaroJ3OT0RNgqiCi8WhMqBrOamPmkB7aZxkway/X6M5/62WhrJZWoWzKqhA0sbJvpaTj2tIcn2NX3WIR8djh40Tmm13OaO7q8+nZJ1vo3apn0aYhnCVdL6Dfnx2b1utNl5bYU9hQ7SYJkaJcoekU5KR3w+RXYdk4JJfXno/p9euY1iAvnu7nrNrhDme2bCBjWCCOIt2moKPr4g5q41ijqZ2mVZYfJZtw16evFhtjmdkYZ9WZ6d4hIGLV042lJtXa92yRxBNLjGcs41UkpTAZOODZ2ukZm3VUqh0eKa6TZ5dUSZ7ryGqt87ZlH2SoFu8SZd6VqXPS6dTbKCMenx8PaKjjnu023FyrqqTjYCedHBOj5tTk2o6ocdjmKpJo3zQl4DGnrJ7xGqttJe4N1dbp7htSI9TqkpnjXJqelyYuJiZukdiuuRWfX6iSJRinItbUpisWWisZl1aNHBWT7R7jWN5qoCWdD5fUY2DomiXe6xlgNSUpz2cRlKPvj+1xXhgsIGyl0xuSVPDyYZRgohZSGScbzd0f3y8cpvDeo5kSGWtoTo2b6mOsHCPvLqtvoh6fYaUyH48TVOHsMJ5jctfdn+EkMRfs3NFWqV1PX+6XW2eMnRgkbFEt15pW4BTYEiQmkd0WzqIsX5OPqqCYoOMgqKKVad7TKl7c4e/a3pSemSIwm1QhXm1qEY3XH+vUnuYdqm3V0hde1w8ps1lfkx1gYZ3bLwmsWw5mmxhhF9nnoGrMYeuSi/Ep8ymZkaoQ6RghsVWT6OjvU9xbmmlqFpUaHtQeI02UVlUn5q8oJhSk0i5h0xBhIRWnaa4eNGPLpR5lZpemMW1orxpdJZdXpBTUX1piaqxqHR2aXmnuVeaqEJ+eHl3mJJXc7xir5i0op97lm19dZ6nv5+bS2NuVruqaJd1lZZfUopEiKI7tn9rLElVR1h32z9vqT5bjFi+Xz6UdYhidH0toc5igpN7s7Bxq0Gsi1WEytdutGGjnoiMV1PCs3h1r5KMfW9+u3+CspmVPrVgj5uzgaxhe4mNY76si8uQa59Ip2yCVMa2m5hRXUaGJsh9nGW9R7dSb4VemsumoIdvTkK6xVLLYJmdf1aRgKO8rZmJrl+ymaSAm3GDk3OHP5mwt6KUfJ9GgsCaoVOjraGtJnJTZ36op6FtUrto2TBchKSgZ1Gp020enjTIVlKNh016a3CNjWWWpXGHps2JiXh6hpVTkVxpnrNOhoKgfpq6sLhGrrNtk014TLZNZU9edlitm5+1ZX2VkbCgh0CEgZtmM0ZhorGsdMJqu0ljmpnHXZVYdrSrynW2skaKQWaErayKd7JphtGboVKAeKKaWIeyPn0/Y8FmkcerVopodmmgXLpPxIJmhaO1OqZkL35sj3OUllLRiVyWi3t6a3POmajJkTOqflu+fXdfiZNlLKLA1FJYYFo7nYCPgkmdhXRnGKlXeJytr7rQVKItwKhzco91b2ljJWGLbWVPnaBptqy5M7eQmGW5n3YqnWCJfpdWjYKvkXd5tXuiniSPZ3+4Qw==
recall.1.own.k.bias 40 0.00121134 lPVOlbRYmevui0lt59n4ZoX/t7Wenmwpy72OZs2U1fAeZy1d1OJKgw==
recall.1.own.v.weight 40x40 0.00196317 Trqyv547SmCrRms4dqhDNKF9SLKmZ7yzWpZEWqq+xGtbxWwsrmqnMn2GwHKtzDNjSHU9h500WaOXNIiAYIzHQJxA4zmfm0KvP1+6W1VJSKmSdJ11rYumnIG1oUqmf6/TVL9Qsb6so+Scn+0uSbPbhWdVHGfUcGOhksihUrrNhnRgt8aYQUnRtKOeoWHQgZyEhmhLW3RBeFhYVL92Qc2UUStZvGWOz2ZgUpufYpnAskCZcDRXeZ+C08CbnD2sfcR97EtNUbehjaqpzFpUdb9GlzMon46hPdJ/unpgvEGt3IqXWtC9Qp+fcF1RgGunZMdVfNyavWKdZmhmH2RNskVZjbzMO31OsrQ8OU/CgEhWcH87lmNNebpKbVBvfqZdRYpSj4JkkGNtxpp3o0C9l1yYvGRPr1h4wrOMeeDZg2yHqFyCwaR9QJZiu3Jira9Ph0qkY59Wapsxfb16SSxZjzFtw7G/n1djcE5yd1l3YmRyWq/Bw4NPzEjRszmDYmhYvUiuP616X8tRS7xwhYaZgWRvj3epTLOKt1BIS5VgdGmRX61RpmmGn4RRRHK0PmxtLkSzg7yNbijIeaumlElovpaRPpIwcq2AUJhFhpmrODg8Q5tm02Kezo+ndW1WOnK7rMuPPnWZZb6sUlplPYecW63Xgjxfpz5TO3iopYbYdYAsvoNCSoy5jlCjQdOpZTAwp851QFVtHoPBX3CQn1U9gjZcZkaeNLGOLqzUXlJgXptZlFauVV6qNXSSobmXh76LuLmPw28sg7CRSISF01SOlXBYUsBuXJB8SKBIqtqpo7Nlm6hdTs9nPGPF0ly6iL6yVpPme4+fgU1ttqRrLmeeuqfCyK51zTOmqDmzM7gqbIawvj1OV0dzQY+5bpiqOEWhVZE7Ojg1d0F3YW2oZVKFwqOnpnor4H2WhVybpCelzbtWZrQjTV+jW5W8OHVjoJcrla5Cq1KSc2FkW53KkFl6o2SKs7d9wMNDccBDfXxfcn1aik+0t5JcH8DcRsGqcH+Db7rMgC1wVnOrsq1eglhKIEKZZUuEkWeDiFOP0XwpIkjObUdpuTBgQH2OwXKlXtK8ci+jN0BLzapjlKJRfkSOt1R7v8WtpzfHNp+RKHB0U0evlkdNoqdBS3t7uFpOl89ad12kY7U8e12fP6qhmUDOenKbpkuMvYW4t4yUQpldSnyWmbA4llJ8Q8JIV6i8TcRNh2RcRY6HlE/ElUBiipm5sYs+kmV4hdGNY6I/nrRfbnw+oFJVX7c+m6V3mphtpq17YEvDioOgWTRpzaA7bVu9iHQ8kXaNWkFbbaldhVqYg6GOPFuDZWbCU22sbm1pZl6pjauHRoSi2bU8LFp0v2Wxm9qXp4C0llEzi2Gdm86ATJC5h9RCUqCybYBhRWsza0cjeSyXaTlJd451e9OAR2shqVrJcNY+aLFn02mbNLiFhmeRl3icqbQ/uGahhqRcU2CVa6x/Uz5+SZ03qnouzmK9so2Bs2SBZMBIjlBdq3GHg5RZrzlhUqB5qzZmjKuBVz2Lc6K8U7SqRsaMYpzNToOdOlNTjJt+nU5qkb2Db8+IJ5+niiO6UHqWiFS8aHdXX3mCunnLyj96WlJWTEBwYFs8oMuJl0BzhcozipWXDKx7vYXMt7WoZmspLsvEROCjP6zEt9xDso9kKGTGnY6GgdJvH7WKtEGhWbrRiVemSK2bUWmlOHJvZz2PY1dBToZjVrmUmor5TciBWCuFHoxeI3yDuKdEaBbCfGCwybqIvIWznpZ+YNKXrXN1ZbpeuEFvkKY8QC3BRTSOpI5xOGsgXGGbT5eqNyKG0+9PwkhRbV2dkjfGQU6aclGBh1hz0YJpMnqPkq2+YbJHvWN9vWZzZGmJrlGbfXrDZJVDSI9KZJIxjfU6VZKJzqGFlYctY//RefHfs3A/rks+eU1TR1W+ckG910Wbok+4kzh4nzciJa5JorPB1s6Ah8hRPXk6gj+qrampkYzOR89lcXfBOqialZHRqrDHpFNEsqk5H5CUP4iCd7bfp47hxI+BTDFm06uToJ50jlFrf0RFhXC3W25SiVU8wl1FUGMrpzmvYF91kD93cWpgYbRQeqWqUziTEa2tlKqjW6trPtSKSVCWSzxf0Wc/REvKMw==
recall.1.own.v.bias 40 0.00117486 1r+SqBljYwFb26bhy0x+qp8i1F6cfwsN8Uz2Arnc1zSpolqNhNGWvw==
recall.1.own.o.weight 40x40 0.00176222 Y2txjKLBQS5Vk5dkQLVrKkxOizBKKnlqaK9FqaSxvWCqirnTelpVzoWePFiApC0wxqFHLZjVksuKIHnFXkt8iJ9mMTQ5v28mf4GaSz19XUA0W4ypi168gVRgqFGnKNlPcIqOYJlb2aG9wmaGK7OT07hEsyzfPSiyW0Qptz6PW8Jlv0/MbkRGLETDYsGbSk2denc1PESL3qRcxqCX2UAzmZbBNDBLQ7SK5Z9zf33bimFTXVbNXX6Orr2vS614aUll1W6IoUevYIWta8h5m1hrVlOkt8qmsaF5zLPC8ywxWTuKZc62NHCc5YeJe3zpZl29tKS5TNetfHvKZuhUSKd2krewrW50yJiwVje5tLLizcleapgiFF6Ui22yWppYWnDEvS5oj4l8Rc+5yENLNaK0NIJR4dBvUVuFsFx52kNOaEI6yWNSXnKcpHKcvkMujKrGh1RpSbHNh5hCkqM6psNOS2yRqOEpN5nMkUhGiHaP2auBSceuXDbjVB7gY4yDLGaIunvSN7p6OJRRp8KJcgvPL5BtLWxikV2Syk25NVpXTK+9TGpoj2itUrnKeHtvWlKzdaA/OX9JSKYrSnxzancqP03Vb2E2sI1UtiRTOkBYbJRSc0d1aK3UmVNQb7edJ65D22hUr9vNtE9ojWV+Xa6uvzB7NymIlWaTRqmaWZ84MaRrDtLLzbshg3Q/PtCvgI2NMF+dmYZfKI6olHdGea0bjWQ9qaPWrUCMMIaqXz7Y3Jt5cKk1m4hxiXVOVy0YiET8XJ2/qsJmInmTUXhU4F5TX8QojziVzHNAt5lv0DZIvIfFg0KdYjejl3GbibOhyHWpYpZtaWZbYSNtaa2QoIlRdaWxtV5zj4xbyodtoG6gYVvCa7V2hIlBUUQiRXe0mqZkgrFCLzWSqKV7a3zJH75JnErUY9CfkzzWcGXMO180d1AbY3xUW7lAwkgmQWmzgGsuWDXGjlpSPD2A0IyChluJijOFO1uQkH6BOrw9tUx2P5ZIy05DGuxyf8aBf8nBapSTV3iBPcWQlaJbemCyUpWigDa0R6DIa6u2TMu6wCFiMo6UeWY1LHXNbTdHo7WsP7g1T06TYqoz1rXCsSKkRzeprXzAmrHrbSGVSm+otbalvaDObTGJjFB0kbW9VrI6vWRYGJ/NJ7ZRUrBUXUjaXbt5UDFeta/lF39+tr98K3d/RYtCb7Zaa7JvfWjYjWHGzlu+QobPrqTfnK6LJ9SeWoe8WMq7O3SPJ6+uoFbblEyZm2KHRtKFlsKBXcDablihqaisWkfNrlZQtMTNl3tPUZKEt0tbedlt45uHkJCHN0xR+YrR2HJ3YoA4bHJ7ilp6uZWMdVI5PENOQ2eUlL9HXVU2xU0r0rsuVC+Kg5FjpVqWyEFnfESntT0tXtV40JGgla2OaT+sHt95lFZJfn6NkrhieWxpjKbC1YSsgrnBuWhWPZVqf5lIkzGCXI8tVz12cXCDoNZHpL9ehqWkMno2p0eIvn1BgN2UYMZXxzKCYTJfcsFJpbK7cT6ISZF3Yy5FhXstDcyZsT6mX3bdagyqJjmfbBZOTE6/dW9Cp7x9Vi1FkG2BQzCOa4pkdXVlrsFmVmOUXYjZL4KaT7PT1qV2Vka4v0KctNOjtZZxr72/jW9bhTctdqmaLmjRkpTYQK8dcbI/f6iQZ3Bib044yX2Fo6S6L7JUf3RHoLG94LNXhF05xJFAgrtCsNgxjD9ui4I3RKRgW3igNl2UZjxVKa66v5Gny+TCKxSLd7MhU6g8j2DAjqxFsy2+gXhZzrGdYox0c8RNhdCBSJRRvHOgbGSbEcpgU9fcf1RJPkHKObk20ySYyrCjxYeUq5x7WkJprKOmbpyKo9OLrqW7sS3Mqoi9T4ktOEqlepoag5rDxtKm0pxwaJJtyYCNR0jqtmONWizqpJjUMZ0rpCrDmcQ+PadswY2+j3LY77GQbt5uiaGFJGGMsdbVqDYxp9BaUTt9wK1ftHypSDxqKXtJlLm5OldQqW1XyIRfU0VWLEOJb8CPT7BTXV9EYW9CUKCRUjyU2WKTToVo3Wpv2EJRy4uJYnVKJlQpmxhc0rGegjRRyTJ9rTCVe8F0yHA2dpG4gl5Ub091OJWrSlhVAVO4x0Z9VmQ9RnOcWA==
recall.1.own.o.bias 40 0.00125573 fRfjoh4aymF+v62fNS55N0fj+P9UKdS6QCiDpEwZIMtLTJqIWq7XGQ==
recall.1.n2.weight 40 0.00880606 +u3q7vTp9vPu8PH49vD3+vfx9fL26fbn7u/q//T19+7r+fb29uP16g==
recall.1.n2.bias 40 0.00066768 pIBzeW7LK6Rjpc0Ltdna1D2wj5dnx306Ozoog8iUdop4Wtg/cQEnzQ==
recall.1.read.q.weight 40x40 0.0171077 8X+FhIODgH6BgHuAg31/hIKBfnyAhIJ/foOAgIJ/gn+Cf4J9gIGEfX7vgIOAgIN+eYGBgn2EgX9+fnqChYGBgH9/gIN9gHmAgX6Cg3+Bfn2Ahfh+f3t9god/e3yHgXqAfoGGf4B9f398f35+g3uHgnmBf4CBgYKDhoZ/8oJ7foOEgX9+gICBfoCAgn9/gH+BfIGBfoWAg4F9e35/f4CEhH18gILvgYJ/f4KDgnx9gXyDf36BgXyBgoaAgX58gH9/hoaCgoN/fnyGhHl8ge17hYF9gn+ChIWDeoOEgnt+gIV+fX1+g4GDhH99gH1/f4OEfYCBhIiG+32ChYCEf4CBe4N9g32AhIV8gYaCenh+fnuDgYKBf3+AfH58g4GAhYXsfIN9gYCAhH+BgHt9g4KAfoSCgoOAfn1+gH6FgX+Afnp8fYeHf4OCffaDgoGDf3p5gX2AfIGBgH1+hH99g3yCfn5+h4GDfICBg4GBgIB+f4OA8oKAgICBgX2DfH98fYGChX+Gf4N/gIB+f3yCg4N+fn1/gnx+eoaDe333eoKAg4aBhX+Bf4B+hoWBg4aAgH6EhoOCf4B6fX+DfoGAhoOFfn55ffSBhYCDfX2EfYCEgn19hYKFgH2AfYOCf356goR9fn6Fgn6AgX6Bh4OC/3x8f4Z/foGFe4J9g399foB8gYJ9f4ODhoJ+foB+f319fYR/fYN9f33vf4SHg35/fYCBgYN9goCCfn2Cf36BhIKFgXuCfYCAfH+CgnqDfH9/gfODg4V6gH2Bf36FgH9/gX99goN8hIGCfX16fX1+gX2Bgn+AgYKCf3yD9oSEe4CAfn6Dgn2AfX2EgYJ+gIB/goKAfoOCgICCgYGCgXuBgICEf4DufoKCg4GAgH2DgoSAgIB9goJ7fX+AgoGEe36Df4R+gICCgoOCgH5/fut/f398fX6Df4B+goV/gIGCgX6DgH19fId+gH98fYGAhYKAfYF+fYCD8oJ+foCCgYCBe3uAf4N+gYGEgn5+g359gn9+gYJ9foCAgYJ8fYOKgX3wfYJ/gIB+foR/hX2AgoWBgIJ8gH5+gn5+goF/g3x+fYGAhn6BgYF8g+6Bf399fISAhH6Af4F+fX59gH6CfoJ7gH99f4N+foSBfoGDhH2Ee4SA7oCDgX2BfICCfoN9gH6AhIN/fn2FfoKCgXuDg4CCgYF/f35/gXyBgYL/fXx8hIGDfoSJfH18f3+BgYOCgoB+goB9foKAgoKHgIWAgn+EfoCAfvF5gYB/gH2FfX+CgYB9gYSCf4WCfoSAfoCFgIN/f3+GfYB+hn97gnuA7H2AfX98h32CgoF/fX+CgYN+fX6Eg4GBg36DgoSAgoKBgIOAeX1/gXvzhYCCf4J9gn97enmDg3+Af4KDhH9/fIB/gIJ8f36Ag36DfIOAgn58f/aDfoGDgYWEgn9/f4R/fYCDfoCAhH+AeoJ/gYF9hIKBgICFe4GBf3+D7X2BgYKBh319fX5/fnyCg398gX1+hYGAfX16g3+AgICAhn+Bg4N+gID3foGBgICDgYOAgn19foB/gYOFgYGAg3+AgIKBgH9+gYGDhIODfIJ+gO9+goCBfH52fX5+gIOHgX+Aen6Gh358hHt9fYJ9hnyEf39/gYCBfoR9+YKEgImFgn2AgICCgICCgISAgH1+goCAg4ODgXx/gX+LgYF+iIN/goL4fX57fH2ChHmEgnZ/gYGAhHyAhIOAh4R/e4OAhn+Afn5/f316fIOEfvp5e357g3+FgYKEfYR+foCGfoF9iIF+gH99h4CEg4GCen+EgH+Dg4N774CCe36Bgn9/h3yAfYGCgHx8e4KAgYV+gH+AfYCAhIN9hoaGf36Bf4LvgYOEfICBhIN8f4B7gYR/fH6AfX+Afn6GgH5/hIB+foKAgX6Ff32AfvV+hYSAfYWDgIF/f4OFgYJ+h4B+en2Agn+DfoSCgX9+e4B4goB+e32D7H99gH18gYOBhYF7e4F+hHqBfHyBe4F+goJ7fn+Efn16f4F+h4SGgn7kgISAfYGBgIOCfXyBfIN+g4F/gXuEf4GDf3x/gn6AfH5/gISChIF8evSDgoGAf3x+gIKGf4J9gHd/foODe32BdIF/g3yAf4d/gICBgH1+hIR85Q==
recall.1.read.q.bias 40 0.00161149 Z36gZ7yxP4JK74svx+qH2QtMf7gxkHGqeZYW2XQrrJ0paO45xCtf/w==
recall.1.read.k.weight 40x40 0.0171962 8H6BhX2Efn59goOGfIB+en99foGDg358gYJ9f4B8fHyEgYGAgHyCf3zthYZ7hIN8e4N+hH18gnyEg3l7g4aFgomEfYJ+g36DhIaEgId+en+Ggfd+gHp/hIZ/fXmJfoKBfH6Ggn6Af4F/eoJ9hnmHgXmDf4GAhISChYR+8IN9goKHfn58hYGDg32BiIF9gH97enuDfIR8gn16fHp+e4OFf4F/gILvgIl/foB9hHp6f3yAgoKAf4CFf4SAf4B8hH2AhYZ/gYF+gXuEgXp6gu2EhoR9f39+gYSCfoCEgXx9g4J/f4N9goODg36Ae31+gYN/goR8fYR6+4WCfn58goJ9gXt/hoF/gYJ7fn+EfIJ9gIF+e35+eoKHgn19g4R+hX7rfYSCgoCBg3+Fgnp8hIF/foSFfYKAg3+Bf36HfoN9eX9/eoaDfoCDffSAfoJ/d3x4gYSDgYKBiX+Ef32AgX5/gYGEf4GEfoF+gYF+f4J+g4OD8X9+hYOCg3t+fYB8fn+BgH6Bfn+BgX16fH2AgYd+foB/fICCgIeGgnv2fYN+foKBgYF/e398hn+BhX1/g358gYN8fn6Cg4WCfIOAgoeCe4F9e/SCf3+CgIN/gYKCgn6Bf36CgIJ7f4KBgn5+f4B7foGCgHt7f4Z9f4KB/n9/f4CCf4KBf4WDgIWDfn9/goJ9foCEhYGAgH9/g4KAhYF8gYCBhH3ugn2EgoB8h319gYKBe4KAgn59goWCfYN+g36Bf35+goCGgn6Agn99gPODgH2AfX6BgYWDgYKAgH98fIGAfIF+god/foN5gIF9fYN8foaDf4SD9oB+f4KBfH1/gYKDf3+Ae4J/fYF+foF/hIJ9gYCAgH99gH+Af4SEgoPvf4CJgYGDe36BgIB/foCAf35/f32CfX2FhHh8gnmDhoSAg32Ag4WDfuqEf3l8eYR8foZ7gn+FfHt9fX58hoSDen2Jh3yEfXl7hYGDfXx6e4OC8H6Fg4SDhYN5hnuBfoKDiISGiHp/fICCfX6AfYKFgH2BfYGAgICCf4LvfX55iH5+gnyDgoF+goF9f4CAhYiDg4B9hH2AhIV5fn2HgYGGfnqEfu2BgoB7eYSFhoGBgXyBfXt8hIN9e4GAhIKCf399foOBfoB/f36AfYSC7YF+gn+AfH+Ge32Af36DhoF/fnyCgoJ+gX2Bf357gX6BfoB/fn2CgIH/fX2AgYGBhYGJfX2Af4J9fYGBgIF/fIB+fn6Ag4B/goCAgIN9g4CDffCAgn6CgoOAf4B+gn+AfXmFhYN+foCBfICFfoJ8gICDgX5/gn98gHt57Ht+foODhXt5fH16fX6AhoN+f4CIgIN/h4KDgIR9gYKBfIh9fH59g33xgX9/e396f4R+gHyEi3t8e4SEf4J/fHyCgYN8fX19hYR8goR/hIGDhvSDgIF9goWGg3+EeX5+gYB/fIOAgYN/fYJ/goSEhIJ+gYJ/fIF/foCF7oF+foKAfn5+fIGAf32AgoB5gHqAfoF/gHuDgHuAhH2BhICCgICCfn32gYB/fn2BgYV+fYSEfX5+hIGFfoOAg4KAgICCgXyBgH6Cfn19f4KBf+6CgIODfnx5gX9/f4OFgYSBe3+DgoB/hH1+fYB/fX+Df4d9gIF/hX18+IKDg36Fg4F/gH5/f4B5gH2BfoCFgYN+gX6AhH+DgH2AgoSAhIB/gID3foOCf4B9gICDhHh9h4CGgoN+gYGChISEfnqBhX1/f395e4J+gIOEffh6fX19h4SAgoV/fYV8gIGHf4B8gXx/hYB7g4B+gICCe36Gg4KBgX967n+Ae4WCgIGFgX+BgX6Ehn6Ce4Z+g4N/fIZ8fX18fX99hn+HfIl6e4Dtfn2Fg32DgoaAgH17h4J+gHiDf4KDfoSDfn19fYCCf3+EgH6FfX6CgPSCgoB/h4J+gn1/e4WEf4V9hoKAf4GEgIF/gHyAf36BfoR8g318fIJ+7X58hH19hIR7g3yAeYJ9hH2DfICBiXqAgoKAfoGGen1+fn2ChYCFhH/kfIR/hYJ/hoGEfYB/en59hIGGfHx/fX6Ag319f4GCfoCAhH+AfIN9gfN8gYCBgX+CgX6BfoF/gn1/fYJ+f3+DfX2DgX59fn5+gHqDgYB/gIGB6A==
recall.1.read.k.bias 40 0.00122069 FX9xIJtE+v/Xuk12w6ITg1rzS9avIt6GdLaBjiKPbId6JkyHNssOtA==
recall.1.read.v.weight 40x40 0.00832854 93+CgH+CgnqEg4R/eoGFhIF+hH+AgHuBgIB9g4OGg4J8gYF9f32AfoDwfICAgYB8foN/gYWEhYB/e4F+f4F/fnuCg3R9eYOCgIGBhHuBgYGFe/qCf4OFf3t+gIN+fH+AgIN/hICCe36Hfn2BgIV5gIeBgnyBeXt8gYCD94CAhYd9fn6De3+AgH2Dd4OCf3+Ah4SAiIGFeX6CfIF/gX58fX6AfoD5gX98goJ/gIWCgH5/fYZ+f4CAfHeAgXV/eIeAf4N9hX2Bg4KDfoKBf/aBgXx9e3+Bf3p+foKBgYGBfoCAfn18gX5+goOBgYOBfH+CgYOMfHuC9Hl/hnt5gHl8e36BiICDgnuDhHl3fIJ8hYR7hISEhnd8g4J/fX+AgYLwhH2AfIJ/g4OEfIV7gICBgXp9gHyCgIiAgIV/fn+ChIJ/gHuAgoGAfPiChIB/hIKCgX6EgH5/gIB5gIF8f4GDgH+Bf4B9goKBgH9/goF+gYV/9H+CfoKBg3+AeIN+gX6Bh4WFjH+Edn6BfIF9gIKAfIR/f4F8fHx/g33vgIOCfX+AhYV+f4F7f3x/fISJh4WDe4OGfX9/hIV6gIOCgn9/gHiFfvh+f4F8fYKBgoOBgoCEg319e3p9gIGBgIiEeYOAf4J7fISCg4CCfod/7oKFhYF7fYOBgYeEe32GfX5/f3yCfnZ+fYWBgIaEfXyAfXuCiYCAe4L2foF/fYJ/gHx/gHt9hX6DfYV+en1/gXyKg4CGhn6AgX15gYl9e3x/gu+Ag4CCf4N/g354f4GFiYCIfXp/gIB9iIWFiIR4eoZ7foSJe4N6gYKC+Hx+hYN6gIKCd3yGgYZ+hX57fHh+eoiGhHl9iIV/g4V+fIV/hn58gH34goF/gIF+gIeDdYd7gn2BhIaEgIZ4f3t/gH9/fn+AgXqEgYF8goaCfvh9hISBfIGMgYCBeoB7gn9+g4KDfnmCiIJ5fIB8fISHeYF7hYR/hH1/94J7gIJ/eH6HgYd/g4B8en18eoqDgoSBgHx/gIF+hIF+foKBhIOCgn/ygIJ/f4V/hIGAgYJ+e36GgH2Efn93fYCCgH+BgnmBgoN8gXp+foN4g/Z9f4OGg4J9eoF7hYiBeoWEfn2Cg3+GgnmCeoKBh36Bi3+AfoCEfn5884KAg36Ce4F3gYN8e4Z/gIGBend+hYCBg31/en9+gXyAenp+f3x8gX7ygoOCf3p7eoGFiYV5iIJ9goJ9hnN8iHx6hH58gIGLg4N/en+Dg4J+hfF9fYt2e3mAe397eYd9iYaFdX2GhH9+gYF2gn+EeH96e4CEdoWIgIGC/4Z8g3h/doSHgn+HiHx+f3p6iYd8hYB+eISAhXx+eXyEgnl+gH99gob6fH18gnuGiIODgoV4eYCHhoJ+foJ+fomBfX2HfYSAgX+JeH1+f357evN/h3+LfnaAhX1+gYCBe4B9goh6hYV+goaBeIB/gYKEeoqFfIGDgYOA+nqFeH6CgXyAhoWDfYSBhH96goF+g4GBfX9+hIGBgYN+fYODgoF9fYL6g4GBf4CEeoB9e36CfoGEf36FgIOAg4B7f36DhIN8gYB+gYSBgn2HhP5+f36Cg3yEfnuAi317f4OEgn2Ee4R/hYN+h4J6iH1zgn5+cn2HfoiH+oGDgH94dn5/f4GAgH6AfIGEf39/gH+AhX5/hH+BgoJ+gIeAfoh/gnz1fXyFf4OAgIBxhYeEgIJ5gH6GfIZ8e3l6hIV7gI17i4CDhHp7enaBe/WEfYmIgomBdYKAh4KCfYB9foCHfX53fYaBe3+Hfot9fYN+e3x/fXyH+3uDgoCDg3SAhYN9foGBeoR9hXh9gnyBhXOFjn6DhY2EeYh1e3l/gID3hYuDgnxzf4WAgoZ9f32Cfoh8e3x4gn96fouAi3+FiH91dnJ+e4aFev6Bgoh8c3+Cg4B/f4F5gX2HfIKAfYKEdYOMgIZ/i4Z+gnd8eX6DgX6G+oODf4KFfX6Df4SCh36FfH+AgYKAgYaBen5+fnt8gIeGioOAfn97eoD3gIGGgn15g4aBfIeFh3+Bg4OGfnmHf3KAfoJ1foV4goCGgH+Ae352gPN/lHV7hIGCh3yCdYCBioSFioN7h3xyh3h7eX+Hh4qKfYGCfop0dX988Q==
recall.1.read.v.bias 40 0.00117576 4BxXiHpXAetan7T2Mz6Ulr7wxiFPZ0i2LfayCzwKs1GrAzDsle7Z/g==
recall.1.read.o.weight 40x40 0.00452646 7nyHgn6Gj3SFh390e4CBh31+iYN8gnR6gIN3h5GKiIRzeoJzgIB8hILjfXyCgoV5e4J0eYyKg4N2f3+BdIp6dIOChm2QeYqIdnJ+e3F+fImQdO+IgYiJfHt8io94c316kH9xfoKAfHyIh3t+fI96f4eEgHiBeHmHf4WD7IKAhox9gIGJfoKEe4CCd4aKgH1/h5F1jHSGdHiJiIOKjH+Adnx+goL2h4l0f4J8gYJ7eHiJc4NyeH+AfXJ4kHt/gId6iIt1iHiFiICFgX2Cgel9hXp7fZGBenN0i3x9eox+hIODjX2Dc4J4epKQfpGGgYZ8hoeJeXx9332Bgnh/hnhzeIN5inODhX+CiYN/fYV9g4ODhYOQhIKGfoZ9e3yAgojfh3l8b4WFhY12gIZ/c4F4fHVzgnWXhZSJdneAa3l3dI+Cf3mDg4OCee6Eg3iFgX+Lgn2Jg3p9fYBvd4qBg4OIfoCCeHN1ioB9hH16hYR6gYl+5oGPd4SIe4aKbYWEfX57hYh/hnV9a4J+fo5/gXyDfHeFeoV0dGqKeYToeoeEfYB8iIiAiXyNj3t1jntxbn2EfYOIjIWHi3+OhoF6gXyHgoB2e+h9hIKAeICHhoSDeYCDi3h9g4CBe3yEhY+AdIGAdH58gIaFjHyAf4yB3IGOiYCAeoyNd4iCiYZwinuJeX6Fg4BxhHVyf3yCeX+HenV/gImBfX7rfH2BfYF/d4N4d3p4iXmKfIKJenyGenx9e4l3jHmHgnVuhIKDe3l6e96Ah4aEfoB8fXtncYGEhoCIhn6IhneGfnyHf4xreYt4co+JfYZ1hIWJ9HN7j4h4gn+GdHSNf392h394dHV4eI6FgH97loJ8h41+g4J6iYB6fnrxfIF7ioCFg4uNc4xzfXp1iop9lYqKi22KfX52e32Ihn94gHeCg4+Kdu+Ci4CDeYONhnd9hISKhXR4gnyAgnaGf4puen52aIt+h4R5iIaBhXSB84Z6hIV+dXeTeYRugYF1cXp8do6JgX1+hHeCgIt3g3x9eYV9gYSBg3/kdoSBf4R0hnWNfIyFdXmCeXqAfYaCgYh8fIGFfYN/gYWIfHl7gn17cuZ/goWFfYZ2gIGDgn+Df4Z/fYWEgI6Ag32CaoeIj3qIi4V/e4J+gndz7IF6eXyMcYhwgoJ8e4h+dX2Ee3+FfHWHfoeBgHxyhImIfH17eX59gobpgoeJenl9dn18ioB2nH6EiXtyf3eBfnxvf3WFiHyAf3h7gYV7fnyAhOt6dJNxfXeChoF9fIJ/gH6JdXiMgXZ+ioJ0gH+Jcnh8d4eKcoKNf4WE/4Z3iHOBcIaDgYqKlnx7fYl3jISAjJdzgH55hoOAgH2Dgnl3doJzeojwdnaEjX2Fg4KRg4Nud4WAgod9f4qLdIeDgXN4gIaFfYKHf4J7fH6Gg9mCioWPh255h3eBcXOJgnqJjHmAgYOAhomJeHl8eYyJeH2HeYeIfH2C9XeHdYCChYt6kH98en2CeXp9enqIe398eoeLiY1yf4mNhoOKhYqGdoTqgHmFh3t+fIKCfnqJgH+GeHx7hIl4hm6DhIyNdZOIiXd3e4d8e4CNjPuIhHB8hm2EfXSIgYN0hYOAc3+GgYN9h4eAhoF7h358fn14bn2Fg4mE84CEgn1wbYKEgXiDhXt6fnqJeYaIg3V4gXuDhnyFhoOHhYaEf4p0e3XsgH6IhIuBf3l8f5CFc4h8g32Df4d9ent0hoKDd4t7joWGhX58eXqAd+2GgJKNgIp+hHt/joeGfnl+coGFgXpxfY18fXiAfIOCdnl9f3+PfnmQ9n2Bf36FhH5+j4R5hIOGfIWCi3N4fneFiHWJkH6HipWMcYlxfG1+hoPzjZiEgXF9fIR/goOCgnt3eo98d3dxinxyd4qDjXqFiXp/enx/dY6KefZ+fId9gHuAfX6AgIV2e4KKh4SGgX+Ce4WIg46EkImEgXB6cX+MgX2L7oiCeXN+h4d/hpB3h42IeXl8hYWFf4R6d3l9gHJthYOIhImAfIB3cYDtfYOKinV0jYGAe5CAgHeJjYuMdnOMfm2BeIJqc414jXqWfHh8bnlmguqGjYBzhIF3bIV8fYSAiouFhXqIgIx6iXRxeYqIioqHeX93eYpvboWD6w==
recall.1.read.o.bias 40 0.00138485 a9lWTAGhHPbBWIuYpt7gj3C6ovVtuQ9XRbbz02k6qvZtvzJEa4Zpvw==
recall.1.n3.weight 40 0.00826384 /fLw9/n6//z4/fLy7/fw7ffu8ffy9vn4+ff58fHy+PLx9/X59vH1+A==
recall.1.n3.bias 40 0.000424086 jmQfKrF8SmuGakvAGHGYJaML7QuQf/WzUJK+tFlnbR6ooQGqapextQ==
recall.1.think.0.weight 80x40 0.00248383 iGlJj5Zfw5p4sk1xmbxIq1taU61eW2l0pp6hk1gruytwUZ21nHiITnKkk8CyX35qPIh7bo+Zi0yaRT5tpJO3cX98XauOdX9RxnNrxVs7oGiIpomybkxllIKyW5eR1b0/jHg9uYGWiMFXvH3JXqNMVZtjom07i4JJbW7QpG9xtThgpX2PYaxSc7NEcUaApFp2gcFcsFZmtW6EVo21gX9lnKq2Xp53sME1dZKPVWU8vl1MrISgo7CZno6WNmCQmrpXhpB9T1yRP2qnW312X7ZeUr+MwHl9TnvEiW+lLVdtbj99gM97ZGPDmoVOZXU+eJ2EhYR4r6HEsS5fVI5ihWRJWralgmF3aYoglJo/n5RYSoGgpItufiuqoGuHVWmekpZxvGuwSF2fvGBdbWJxY7KIoWyfgq67ocOQto18c2J3V9CYXX3GaICQNFVgj5l7XJJ4fW2PpFettnl8yHWJsnybcWCem5dyUaJ7UKiXbF2TSpm4iJtblFJfZaWfdofDlJBgaXpAQVqyYpNlh1eJmVKJnU56bYxWXpeeV6GlwKlsh52zlq2teICAUohuWVFEoFOmnp2Nt2JSsXJ2hHxQalBKq39oMJZcgaRufJxWqGbAYJPAWk9OjYKXa6ZcvrBXWGp0TnqNoJeRh7iZrlBObWqdbVldgF5odKhQhIKjjZ5F1HeUVG+Hpk+AzC1czJSWunp0XaaHg3OlWSyFc2OAVZ9Ve3+9n1KTktE1qIifsKCco3C0oUWomZQygqyNmG2Kt3tmSpHAdEZye5hlkniOdYusQ5BGUbg8aJOVT7qHZcF3iWmbMURWUuCTrEVV0aCGyFhQh19soHuHkl6UU2nEKnrZb5Sxa6uYfG9Ea6ll0pN+RkWtRVuBbGt7T5mdTmVbW5CJlZyFtD+EZVp+krqnhohluKdKcE6Fc3RIRHBNooiNKqF1t7+dronCrlWvg6FngEOqia+tuVeTmE2FfmnCwaVSm56HnCaGmGZCWJ6YgshSTYltybpvaEJIwKZgnGueyqw+TbVmuJyPxU2cdZthk1F4rGqXany2wXqoi2PAkZeClr6dZWGIQn5cn5u/cU+tcFhoUWqAnlKwc5i1x5Sxe3ByuHpNVX1Tppx1QqeWZnN3r6e+gpjLrF+hl1NOVUpywXJUaGSuuJ5zTE2Tem6kfp93iHJ/yYWJqbBXZbyP1JNri7WRq6iSWHdhmWa1VF23gl2D0nJsalB8lz6YgKtWc1iuQ09jb29mUWtPs5y3g3hmtGVWjGRKp3Rji3lZbahldbdiqVqZcVaerpWfiLlxuFR0eG1kiTCAu2xcV4haQGvJwVfDhKZZpIJnX3J3jWWQY3NvWZS2koK7X0uhm6anpb96gz+8cY52a3BZnGidW1OSX2eMkZ96rX9xPEaUlWStlZGRtpt+nmKsmZJvr2hDqXCSMqxjt0tppHS3UomOmz+jkCmd02GlS4JVsItTaommV2OrRqYlqMqIfZm5pKqtsYhkYs1/c9xAeoVRR7TGn3t/ZZaXQ3NXl7NZMlRQk5uVeZybmoOoZLNzlbamVGBlvWA/dcBWgkJ+i6pFW1ukkHpmlZGnWH83h2+ek7ehp72fU7mSl3Nls1Vw1jadi2ZNPahXqHdNY05TTWSze7Mza5WquGViXl5RcqdudWnFVnyOiz6OtWRzhYerT2JtiWmUcIyfUJeRfHFkgDqot5aIb3hmezNDdGO4R46SVLRxyKdalGSzksKTV8Vjv5BSkF+Ton6NjYWVZYyhbk2MXYeDgpCPwHuHalSZqLSqlGl7gJGVfYmEiUp1eLuDoHeiVlKWL4jGZWOOnrnJXlO8XERtjKGcoXV/T1WtWXSRlZhHSnGSUbmZSWhVclC80Z6hxpeXlEVHzJJDl5pbrGCQeoWViEyQRaa3gJCdgmJGtbKffqNfp3upQYO3v4Sbpzp4mEbJjGdtiZi0pIdJTZZhR8NsVFCDfqDOwGSuXbCGXYSceIKgvFKWpHCyon5beax9hXGEl7iqLEKgaKyOlp5rcld4tCpgx47ZXEp5jci4OahUTpiBbZ9feq58P1OhU584QnJwu7dvVaGdb0RSfnukUVVUppONmYmCNpuPVKxvsn6xYlGPX7VoeVFFXWFxqm1Lkqdhplt4iJxCso5uTkpvO5uSsZ1zeY2rgrKCaoNyq5yTckhHU3WCYEppYmGUXpdPqpulb35djZ2mWWWcjGZadlxbZb+Am5OkcDJujFhvqGNMXzZ/aNGCvpVhnrldvbaUaJKwSl6Uqk9ik6hmaMGFN65dT1h5mX6/f7GUO2meYshCpW1s0Mdk0X+eYos4RHTAq5RXS72WdwGkdpnDs3c6ZJBSVHN7fpy3t4lukrKqo5iUfKujcJaZvHl4nmhidKOUgrZgoklaa6EvgaKTaEfOMqavwLSSzXykpbGsXoKdPrZwdTiIWm5HhqGgtopJb4CMzHLBjHyQRZ+YpLujvKZekcGHX4JnNF2fi2d9rkKIUZhwaX2Yk0Kuc7G6WHBNnXhOXIBDiLKjrZakbq2TfnlZu6dOo0R+Q2+4cJ9Nq7LLU45vU2J8vIV4d35zYoCbi5GGbabUn7t6o3Y0bmJo0XaLjGI5RmKKQ4m8q6Ktq6VrUI1cTrRGwqO3o25rYXLKUXxHmIaIxJvCfIqIO0Zqdb5boWBqnlCid7dwU42frDpjtiOBbIqpW1pjp4pcrVxWmL+2n6ZnQJhBo5c2m2BpaJF3pmBpObxqlml/MbpOcG2SZ4h1Tq2hhLU+rL99bJdTeKO1QKNzRKCYe2I1d1OkkZyXiGWFj5yOr3NNcol3qtbIe3WgoWeIW6d+qmygrJRxU7PGqbmWXqSXQXOvOF950k1fYIWXa0NmoEFqY3Syj7aFZnqpSLWgPnhVgF9Wgo1eYk9caJfHrlyzjVqjnVnBqppbrmacc3KThVyjUGtGl5JThVi1b2ukiq9LmKWMl3VLapGxm7u0pn66jF9mdIWthZWtZYBaxWVwZlFndnx3s2OvqmiCqKakW0NXhKCep2qiXieXojqdSXOJmm2OuVyAZ4a8kV6xUq7DoZXEgFNrOHHGYqGrspmbeW2Qg3iJf4+vXrmrUFxaQXhwY7lXoVZPb3VZopFWeZiKnZp/UZJaW3K8fHVLzleqlF18bIqEhaN3iJ+JRHV3mkGZvpNPdISzsT6Ke7y5SnZQe6+hWI2or0eOfbtWg79GdmhQV5BjdsZRvYJmdkq/pmydtbGDubRRoZxvZrW3hlSuazeAmUeotIx4hXesTchiYLtytX9if217XY61m3pvs7NdKmaeczJwREeapae8OzlMkqepp6XSYoRxSlFWbXSabJ2Ej3OrYs5ho3Wth4l3kZ+GeIfGv2qLiWKu1GGn1JGWYmxhY45jr7Z8t8ybrE+DsEOUG5eUdpuIaI1Pc6hAm2O0SHdErY+Zw4pVd1durXhPaKGXVnFcdcPGNV1xllVguVulX72whJZKY6mxrHyUjqibY5VKVaB0Yr93t2BfxpteX6S7cKt1fYB5fFlNmDVfdj2msGuDYUxmv3qSJVNalmVal0yWV3evg7VJhmFvoaFdWIq5lZpaVrGWWUqxsFbTeMJeYlCUbHFQn5NncU+LrU6crWeLY5itdVFThVZPS7yvgaWOrs97elK3eIzFjVx9hnB/SYNipHmZt2KTtDRNdoRphTRRxaWRiqhBpG1vWcCwM7djVJhxcpCkYoBudWdTTJyccnJNqXN1V1RMXIaaS5uRxmJcjlpyva5EW2GjhTJgZz2re2Q9cVK9Tp5baJ05bo+kw5KSp2q2foepfGCifn62UGE9NnSUmmSzaLdVs2pVO3N3hmC1nFZSbZxvq06wonLAxmOVyWa8ZkawiIqcfkCZiXSroTp/dUacrKyspo9Uh4lgXp2dXJ5/dl9pnjxYVqx4WnGewzxiXaZLkGWLcY9aqJmTkVuGYnFQWq2vv5uMa5WlYkTFda+DvkK4fa54ZD95vFJ7Xpp9hyI9cnNWfsifSneatX6kQGPFdkmyi7GBXJehOkNncXVWUqeJopJzt4VVSFZ8am6EfZegdGCeplV3pmRws2+qnYR+TEyQr0d2ZotLhYCWlVaUdputgnBpiHqdYbpESZiEuM+eVYuZk3OUUNmtrZGFibVnoYF+mXe1OJp6iEmgbH54fzuRtGk+O0tkbZmpTrNZVr9TkVukVrmme2GqW2ubaEBJdJqph4K2lXRpx4d0cp52ja56jmjKY7qgj0Cfpn/BcLM9g2VOXKpzVIlFv4RqPqhfR3RZtUOSrIs=
recall.1.think.0.bias 80 0.00154679 KxvBQ2F0aiyUDJBaI4W1NyUzvNI7jayNaqC5T1bOh7HBrJfKfaO1sSbatVYXiIk0wHRfK7KwInwcwclNZsLCdMInk66Hs2m3xLKnrGkBQaY=
recall.1.think.2.weight 40x80 0.00184463 Ok+SeL5jmJJPXU6etoOWiJudkpmgbJKbfnNtr2NtqFJpqpx2r5l1SX1lhpWJt3+rgEGIjIV/l7JSuYNxl5VzUl67eLZhSKaTnKl2fIW8dXmzNKleR2ldYHZSdcxVaqGjapxSiZOEuYlkgKCDYZRPXU2Ua2OYmTFdyIx1OWY7eXSOoYqDjI16vXFgnGydqWdTeW1uT4qYRLKVmk9QmGN9g2lQUlN5yqior4uXpFdtPHeXoYLHjLWVbrmTw3SYZaKAoDdOU7uGrW2obZyGnb2kcV1WmKhrcb1UvKJ1bnigx3qGyVysVrdie81Zp62dqnVEncdVto5ii8BiUTmWa7pzgZSctXVIrrBka35bs5FEpFx2VHxeyIN2VGRTUr9Qi25HWbFMU7PBZpyXWUpOk6mmm71Jho97rqxyq4WHrqKxhYgzZ4XBmpF1mDVFm5VP1GVNilcwZqJ/dFVbg2ZybF6gm0lqXUvKcopimVmyiE/SqVuwX4KafDJ7m59MrITCiUqYnFSgX2VUs0irjW0/VXlrpXXDMNCHaeOVp4eqaTPIR46vlcemQXdvppNIt5yifqN1tZZHkXBUr1g3aKWHY6+3RE90YE9TWqdWhkOsYVtxnKpzZ1KCOlJncV5hhLY3UDOCiVJZaUPOf0pJW3GmgHmmdZWEunJqkK2kYUZDlFFWY492PKScgW5cWJ62Z2yolchxSnlrTGxraMZeVYefaJSVVUtWrYmts2qMcm1DnZSDcIxbgpNZfYwBoUxlVmJoY6CHZrVvj5xzXsN8a51XC1TAczbFkLVSYp2IgKZnQMZwOoJLf4u4qMnVemmauLK5jIBMi5G3lbCcbMV+bnhdaYeOnWZhlGfJtq9qtGVMQEuvddycfTWge1WNwr9Xf41Fm3VPlZhgbnBakqqcRJlZpomgnotQlkh3UGGuYWBoq8BcvoKDoHdNXl1rWnVwfKlfeoaks6C2dUJasH1wiJWDaGlhl5yfsnVplKO1YE1/Qrt7T55wSluXmYFliJl7MEKfe4dOoFubvowpbW5fllu3e8xObrOtfXlxgVORVJFrppxyfGWnbaOBXImkVFqdfb5dd09Sj1daQ3x+jbpEurFhpKhSnlppnr5ncp6puFVmfGZ0b3KHfb+fYZtnYL1HiNBYpFdnvpdyhrFTanG5sLCRhVGujKtaXpSEhlh6pj2Wk2aOr8R/ecZWnWUuS3GAoWPRa5FDbJaReKRLn5ihVKCBUaZgXJ5zSnaauEJVZJXDg1ZntMRalEtztktzVH1XzlmSbamBjYeXi7nCd5OLbGScWIeWUIytX1uJnsWEb16keVZWaG3AmUKeoIeGfZatcElghLeNtWmRcKhnj35VyHY/SDOcYnqRsc9dc8KopFl6mKti0H2pO51Fglw4YkeObsRkQJc4M69cSa5sTJAve3tNTpRklZdSWIBElxKJf2OGUrI0Ya9hV7+2VJZfdYSkaY19fo10oH2BhLhRiI6ChYSZxJTSep+gb4sgdT6gZ7pYZYidaFSVjWdthHhmU3CfWKolYX3Cr4hhpoGCL4xuTKU0ooU9TLVaoqy3dVpYk0NEWn9dWyqoPnK+lWJZmmabbZyjdHuwsL2hdlxCUrdom05bwZTlnrSoi6Znv5iBbojAPGubdKhjptrJw4JFWF6pl4SOt0O5UcScrZ1Wr36bgEu1xF8tIUiEk8V1ypJzSJBlgGFKxpWkjnORkbKmYqg+MD5seV+KY2pl1T+osazWVHS4dViscrWQZ066nr6RZ41v7mzpo7hJZjWxfMKLb5txYl1mk6FnnmxiqnxQv4jGlmpmh4h6kJY8ko+qkYTOVm1tdH0sZLJisFmbjH5SvmRenDegls5zQZJrvzJubFiYY2JuUm5BcqN+WKzKe4C2eb2Wg5jBZ6BhrpxnktFRpEpbm0KsmdfPpqhkp119RmNvV3iRwnXRwI1PgXfIxFZyMY+Ih05hPG2KhGOwgclVZ72RoDujXD1goruoqYZCdJWRUYNgf2epUkdQcpllpZhahpmplGZO1NGrS4+AaqxWrF90aoOTn2guXI91Npegh7QnR1maEKaNZXO9iqpyYYKzc4eMXY5ORaGwhGhstaNumlqOqXegNXxqabxbyqxahKirp0+mtkebhlOtbY95n2mHq4+RUJpqkzeKY6SBqbWzkn15lI+vcbZZjrazT7O43nVeXFi1iWGmrWZ1rVWFb16abGiceHCFnq5wVYBraZpRTXmli3OAtHVslFqdsGZsnI1PU1/BlUuKYWuOkKdmk7CKiK+0X3R7eHhxrpZhunNAbL59gkeRlrOtkLdmnmytU12yYp1jNa5IrXnBeknNTImvtl+buptVgXCzn7bCNoiQc1lBj7Gbf1q9sl6co1lcsa1CnmW3ZYSGp0yDvqZofUtjqoKRPYGXhWDPl3Booml1q4dfUb/An1UxnT5yrZeOoUqzjEOio3ynimSlvUJsh42XbF7KbLNtWmFRiBuZs05TdD6vmkONk3CAnbKhnF+Mk2Gli4mBuU+Oj5GHyJ/MTpqLx0eRfV2DeZlbdZ5jRLGpc1uCbrPBTlzPTCibXz+Hc6xqi3BpZKl3PHezV5BihqKrh4WUhLlkaLN4kIpoWouMwJSfQoqum1R9cmHKjFp9ZpRqb3teYpKHsJ51ipmonblehI6LjG9Mfmhig4W5wYR0qWpCW5yhaY1Fg3OMimdcRVPHVL2CdJWOeU5aUnlvZrZ/alyaeHOvZJ51U3ZUx3uBWoWdrLVfVmFtTaC5jkw2gVuWvm11WbSpP2d4erRrUze5iW62tcKkZmB5wpuliUNGaousTmF3eZpytG2WpVFgcnGEYHFPpnKHq3lqhZp9nHCIpoaDolNamUlfirGHs6hEnWmBR129raYio0l0b1lik2hrjIBNXJpqM6R2gbBESpuswIF4Ytxbg4yqpGhffpxev366ndVhiI9qnUhCPIaTd4qNUFw8oNPDyImrVGZdeomQqGjDU6DAnT1SnrOqXj6JmIWgyK5jXa6EjmNwf4eslK+PfLxehp+kpJyoY6e9bmxnW7bKYHGsVEa6i4WUTXBrkF+Tim+Sqb6Dq6ieUWdZT1eCgmmqlVtDiDx5UzasSjiNWoBNsaWSqU0zt5qlUpdJnWVacKOdnqSSXpujjotWZW9cgFhgS25lZ01NkIM2nUaioHNvsFlYpaZUYpJ7ap9Tr2tGvoChiLVaYXmasWVUmFaglEGSXzhud2yXvadcjqyYSaVcpLA7Z3essbKRPn9hW6GWsVmPpaNWfYF6fG6jsaC2nq2GeV+ucrZ7dbGWoo1TYX5xfX2afq98RKqGYqZXbaJojrdUTnNNqVaafmuriaLNoLdUol6Jn5hydY2Dp2aToKh0rZaOZ2WSkb2qdq6vg45VsIOzvDzChZqwlKBxkU1ktZluU61vjnRcasuMo7M5daxZfl+0bC6aRK6RjHpdhMs/jnp2ZaVA2penYMB3nXOil4aEVbtXhnmqjnNpXHKfRXyiYXOhV7SaPmmBsVaxU7GQvqaYY21llXxox6WriJ5Fp3Qvbpmzq79hsapIWmxwmWqUuL1PalqnTHRah25zsJE1j5ZWfXmIRIl8gy2WSWmpkZRVrY6cqb+6ipU7gWFZolHQUmGmd09HY3+H16eZWl+psKC7ZHWZeVy6wJaMiZ6Mp1uFinacSYKenJKYaaZdoJVa02+ShHKYrW9TZXw7vZyGq5SgvHHTp0xwsLBvgFC9oN9MpnlPX5aiV1J8joKbW5xYlFynTKSAqq+FdaKXTo6TdIl3aU2wnqFFlbG5nGFVnmh5lbFWuKmfq4qcbJZpU3uLb7Krp2mgtoCqZG27bH1zYFqVNltjXF5vs06PuEmFeKRRXFtjN7w/Z3xftrddeY6ORsFAR4+YqGOKTN7SsVtfend2naOOqZFml52noFhWepaJWYpXzJY5o2KbjmC2ibOss064Wl9jU267cWlSjGJqW0GUYHplvJkenHuBi4F2i2+qZletk7CrVoeYR36yrZa3kmGdSrKTk6ZcdIN3e0uBgT2VWkJESWBGvIigr0xmfnS4sq2qvIChnpNuo3nLP46em15645KkqTuYuKVQiKhZqKqZS4B8U8KkUFunRYVcjJcudI+VokinM0KHnE54dH6aVmp5eZFvjEmxoX+sYF6FITSNv4K8prF4RVQdZ2OeRk+6SnrBdY9mVGhtaFQ5UomgLmuvcrYrPZrFf0GZpVScP1h5Zng9iFhgi3qAk2iwWXOhmbRCi1VFlzSrrhmrdF+si1JziGQ=
recall.1.think.2.bias 40 0.000992957 fB1TaKcZgv/flt2rnrstLp6coOC8Sz2ulXvuTPA5IbbMj9BB0A26hQ==
nm.weight 40 0.00867615 8vT39/n96/vz9O716/Pw9/r49fbv+Pb39fTq8/T/8/P0+/j07vj1+A==
nm.bias 40 0.00052582 gYlaUUABYtGQYY1Bw5Ci00zKi8VaaIOMhmGjYbWXhLY0O4Vmb5GGdQ==
nr.weight 40 0.00817275 +fL79/n29vb7+/r6+ff8+/r7/Pj79Pzv+fj19/r6+vf5/vj/+fb48g==
nr.bias 40 0.000403776 eYmzvoboUmGWuz6VpKdvW45vsAFu/XwUc6SZZrVienJUY8HJXEmKrA==
word.weight 8x40 0.0235946 b3iBXaFPuE2YnGtRXodJZUZckV2ERHhetK2cUJCqrMdflnNmWm51oaKdbIHLsUqmdHx+iGF5opbN/74UeFBkdWWrazatgFGXl0t4UnCRYs2k0psya7Vbhk2xYamKwVxyhqOHXYBMhIaWOJlyZFanv3yETrSmXX9xnmpu/Hmsd49/f16zul9t3leIS4PFjW15anc6m1CIzlhpk1q2faOGoaJ2VC9VarWu50yHfhNmiNPvlVx/pF2mgLuTl295X21jS2apemSLTkInYTVaoyZfYWt/08ivgoyIhXaeeJZsYcCoYFKdtFVLbyp2SYu51Wuhe6NOsElhWUeoRjJHVJiPlY6JZ5ZvOUdDZ5ig1oJ1e3y5arQrWNVkgG4ySsGIkB9ahIN5gWJivbFXpK2Xs1CafY6sqMNca1C6mIaRoZNVfI8=
fusion.0.n1.weight 40 0.00773032 6/np8Pv67f7z+Pz27/ru2+z/+Pvx9Obu+Oru7Or++fzr8Pby9fL89g==
fusion.0.n1.bias 40 0.000634225 xT1vrnZSYH6lumSEwLmoZ8J0gWxBvKEBXf2dPZ11X2+cgLJyIi5xqQ==
fusion.0.own.q.weight 40x40 0.00347097 jnpncJBfj4qsclKIqXiNc3ONjItkWEtJosRPcVSScn/mf58olZyYfVB/XVFdmY1lbXNlnnNtQoKJoJqzSncteqXLVlhKjHJB/3p4U4mJjqhiaJplaGyCip5PrVmbwFlmaJeQgW2LbV15wXuPS6FZV5HBgHyIfFKgj2uXb5SqmnhWlqZ7kpaBfWt9XYKHmJCKVnHGfZyOgJRsSm1he4GogohpXlCrilqEWnyBfYahkl+UlY5vaIpogmt+kW9JlW5HNEyKh2ShZnyNb3dwf3WGb2FhlcVZN3u0aaqbbX1n24FNXsWVi3yGjCJlY6itgHRyaHZ6pIKprYJdbVpvYFdHn3y5X5ipcJ2kg0p1goqTi2R7V5OKe2CRlJqOnHlaeGJtlFyJeYqcX1mNVaieXH91XW+Wg5OKX2GBhKlUQV55YZ2OS3OZqpuKWl19eINadm6vWZanVoNn7Ht1is9wrJWInDqimcKhhmNvnFW6ZWGOUmF4nY15fnW1eV2RuIx6nNuPbIbEr5Fni8RNirqEZ2KOdpCAsWJWgVNrdoC5V8KmYqR8not3i26Dj4CUyJyUn3GYYUxtwlqSf358RkCUZK52gnWvb7l+ZJpyc294c5++fZxlhJGLUnGChKWffoJhfHd+eZMeeYGyxpKOd3aAaXhtT3qQmpp+oWdlgoBdqG5qjYi4anpoi2SLkmyb4HKMiWF5eluFZnZubbiSWlqbpHylgqB/s02SimpukY+tepNWl2K4j49xb3KZlX6WV1eXbHp8cGF/f4KGXGdoen57YYdsd4VQYHehoYVhllkTjJCDyVdmiEy+fltpTGFNeHuIbDKYjLEveT16ZFB+nnt4hmmBbKN1fnCsbYurZZRzf3uviHZ+gG+EXppij6DAn490nnc0z5CZYpaLibl7hGdxUqish2qqgGKIjXNNgJ9kmZKrMp5vxWV8XYuKcmeMgFGZonZkZokre6iFlKptk12oSWuDToWRf1hZiVieam8qiERah5Fhi4p5eGqxdYdRVJ5Ud8OOWq1MqnhgeoRndm5nk4k+ZV6GgWeOfmpSfYOASXOhgouPdL+IrYyOk0+FmIRMgFWriHmXqodfUVGSa1+dh3iPX2Vuj1qelaqAYKNCeGaLoZm3hmiCZnNwN2GwoGSsgK6MpWylhaqiXJRhiZdpmIVsm1hroGiPoltzNJKZj3BZhL5shnRmcYV3WXOsfIJ5gKKBfKtZYVRwd3KXh6yWW6JljT2KfYCJa3jAg4BpdqKPTp5mbVl+jI13R6uXhJaga32bmKhTgmxveGuNnJN6jZZtNGpzl3GSe6CIrYeBdHOVrZd+epegZnSEcotTnXGXg4tjPGy9Y4iVkJqIlnZmkHtYlIybZ19Td29pkHVpXmqXVZtjnMeXll6IjUdbbXuKjIrNY3iFnJJWg3tmbG+VZmWNRYqUlZWgcnaIcGw3lWZZqme/ZYV8uoFzOXeAcapxca9xdG+OoqZug3ZbhXqXYm5lgI6er56wd5pZOG+SeotlZrZ3kpSWem9XWZKBVnVefpNiloCGfWKnbIuoicRglYxQgHeArZqUbl2pYYOZhF6JY4RTeEKXgnVMfHt5eGhuZ5V1YZJWr5N8eYhjg3RmTH1Qh2iBd4SDX5u4v26+h6yPq7esiGWvo4N8XKNsS6yAWHpbkYWXZnpsaVeSgHx9Z5e6m4M2a021Yp6JWVh9V6LIfYV9V3hViquna4GuXoeHv7Firoynb1huaFZzwZPSRZ6EgGKlzXJ3i1ifXVOTqnxvlGdVUFuGgVx0w0anNl1XX5NonpCejlKtSnqfppivppeCqE23S2qMk3yRRY1Pd2ZkbVmIb3ybpqZYoX5PiWiSgpeBoIxqgZRlW2mfeGpdhaGMl4TAsdOcdsFQV5mXsE2Q2XOEv8Ztd4SRi1ybbJG/5ZRybZu/f29zP5e3dKKRi5dOR26BXG6IZlZlgrA9npd0fydNrH+4RKeNo359mXlsknmrWnkzMy5SdqCCWn9gdbBjpapld2+dn7lvn3xitIBliYiBijOGl5eIgqKEdaNudHFgU0pwgGpcgatrP4AwrKmdez9PjYDUvmRxn2myWYygiYOlgpyud7pmhp1+YrergJBLZ41elDupKovMiX2OaZSNkA==
fusion.0.own.q.bias 40 0.00176301 4o5bNGQ8Zc92OjamqXOXcEFAW4KxSohnbjk/S6Nr4o8BzWumdXBoaw==
fusion.0.own.k.weight 40x40 0.00253328 nJaQrU5nlGh8NVZtbrOxrFdnjMNJuIRej5JwUqeSOqt6jH1hDTyLzpSJhzlGalXNPJucpIetisGnrxGgeGlfcbfXPpCIcGukmHHAYGxeLHlOnUmnZU1jdGiP316hm347sHdznIlBrKVif3tXYJl2t8iBhzWtuWVumFmOw3+AsZqLkZpqZ2txYW9ETZ9XxrhGeobzPHGyd2o7gI5vLICVdW+FZ6lTVrqeRluZpZCyg4ZloURZHXWiWolsmodTYKxRpatek2yHcWp0rbFb1JNwNIXDgpNBRWu/ojushILUeNpYXbDAXHCfdq94OmmijlRxsnC1vF6OVTzAgYGJpqRbiV2Bnqd/ip6tU1a+3nFEUGVcXI+Mh4RuW2FJUmZ0r4mdjzCdVHaFnZehdGPBxMx4pjaFgD+foaemVGpZQp6JVcB6Zbybh6iQMaNzaX/KKm2dxUiYVK+/a7ZGE2HGPrNMf4bfVKm+yrBWSrBog2iRcDWUFZOYfCWEc6B4rYK8jIfFa650bnN0dKK0mjN1jYnJqZSbOZk7Z4PEJ3FZX8CLh45tjoiCUpp+a6+Yo7bAZHCoRl1gjGxgoMp4W11trZi4j01wn7WEpp9wsFRTnJqqO6Wyl4dymlHKmoejTlhsda6HZGKXe9GNol/AvZGcfHpIbIlriUzCk5KHTjBmcEZ3rnintD1ugZOrjWgwibZFXERyan2QeIt4aZ3BlGOhkKyGYKyZsmbDZ2Z6qaS9iB+Xhb+xnzBaWJKycYHNbVp4aVGNnKS4iZB7mruAqElUPFeYcoNVdWWTTmKJJdR/rM6ryx/ui8XULgE7Q5sdplzMeEvpgnFU20LB2GuftByPj5/kF4lphYiewW+eVuuInriSaZ9bNalMa+JOWri1wIt+cW2GzeenvIiSpYyicVNMgVh6Tq6ib3nBR5+4r41zmKuGhISAp4yfPGx8cqCBUIvNlr6Pd6plh2+Ssmmbx0x4NDGXXaCOqU2ZXTSxcWRidWWJlmuAoEF1uLZ2SoRQpLCpa7xGsno8mZucPW+VhSuVf5xLm2qjjceOc6B/f65UQcuIeGNmVGKb16h8j7Kmeo5+d1iinE99mJt+QmOCjEh3bpSKQo6bQlJvsLeSxXhFaUVXTomDXlNmjs2MMVh9oWhgiGc5zp9spKxqm39haYeVkVtKvTJyd4XRmpmFxqWVfk1mc3aWITUvsYdhuUCQrol4usuHxXQxUcRyjGCWb7yLsa6RlrJ+caFwY3J6dXileaB5nYJMgmqKkL+wY7+aLG+cwL5HlVt2VaVrUrlOnZl4h1vBYYnAV29cjVSAV4KcfrlgtpF2jVrHkkxum3tJb5hkqLxZf7fKhUl+hUekOppnYpxCe4tInnBReb94Z5hDdGyxrqKHyruQXaG3UMJrm55VLXuudDaXk7FrW7yUR3mzHV6XPbCZPneAjbAwwZVOfFRMQpdwUWpkdKy0kpbfOM+Ch7pinH2VeYmPdY5OX6BfbGo6o5adhpmIqLNScouBcVFDIrBph4pbd2ZQeKmPWIhoZqtrtWJtiZnCZ06XebFjrnhRd7d7p115VWmLYX1vV3q6prqSX4NiWLlOYH/Akq6njLV2h50ogkpkf8NDx1lpls1+VnycaplwrJVWqnjMzsF1XM++YLy5UKSQdHuKOICuejm9kXWbV4GVbju0jragnpmYB1lhPziBZNOag2CjPktHpI9eZMZivJuhlaRaXlVCiVKgQoqCRWOMb8xmmII6G1+BoKSLm08YZpA7YWmWgGC5lXswl3vEnqtXzbxeXjMzT3JZd+2DUhY9hZZUMo/BOVdjmcyIcV5dP11ucoCTeDidl2JtaMa2u0BGqHyCyHmKYoSam0OZx3XCXn9JxxNo0seLkbCrrIhJinEJC1gle1lO4VufrPEnbIFoqYMmkIQ2L2ONjIC/q364L66MiHyqfD5eSY+7bZrkWjZ2S71WWlCefUg3g3Do+aV8nK3PwVI3UXtef4hNolSMoJKB0bVotEiwwVfaYea3UaKps1uw1Xa0ckqcriVwdqc0t56SZ3GsV6g0tOtYkylPTFG1inBDZX+remLIeYYhQGp8nIloc3WYzpZPF4ykPJ12iNwFZIqiU8vpZl5uZS5yUJumgVEhD7+CQQ==
fusion.0.own.k.bias 40 0.00119658 W99fOMJq2IZITkJwYl7ogs2vmx7OlvU+VIE7++Ad6Lz/1lOaSmg/BQ==
fusion.0.own.v.weight 40x40 0.001992 eB98Ymo9SleFcHJ0P0ZZm4a1W3FrNJ/AXzm0PV17f5KnrVBXcLVRdThm0FvannyVwIm/fD3GbJ11iLyOmILLeSyWq3o/b6NaerdjsGqtbn7Dx6edbFDEmlFaOm6iR7C/konjnHdfhcF1nDdlejnFw2WOfmmFSE3HW28+HBcvaJshPLCBbE+81px9TMVNTodNr5OAiVBnXclcaFE2ZUOmxb+fz35yd407Z7yzhn6AvoeCZHCOQWZ/eXmgYMBES5JKw03Ahap1NC6kzWU7WbFkVYLIrY0oVJ0mgYzaitOIZ2tXxEyudKicXoKRj0tkd6uxnbqcZ6l8sIJtUXSPq51kaH1mkaRNvq3AhVyOwF6Fxi8+nmq7Y7RwmNqjxl48kpNQsmg/XWVXdJhRvaJ/Q4W2s0VSsZyvQUqjO5B1wlygOG6IimlQTXSswDttm29fw151eZ1+5MGKX36HcmmcgJK2TI11VneIWp5Pg8dibWaoOKm/ToGMeXU1mFPVIdc0vcs1YVR8SD54qm9CSVemfIdYX6RZinJTgzrwOm9DM17VmGatwmfjRUvMrd+0S56HX5Lockq5c6k3bK+sX5BfPcKRxWFNXrGrTXijh4FDyl6dZ5tta3qsUZkTR52PrU45fqibx3w+wG9xUlqFncmCnXBmm3F9x3qcjVPLoaJJY6WgqIm4tYOLvU0usoalqo+ipjykxTxoi407h2R1T01jbXtxkIO3T11pqKm7Pp9ObV2m3LVuaWaTxFBUYaClrK4wRalXlEykr0BNRXeZlkacWX2ygJFtq4hJU12djz+xgVHGqasSG7ZUp4tsT5rDUZCqrF+Oh8lzQnCCZ3dGZao8noQ2N1xO3VeWVcI3SLIvd1VJnNBJhmdglElOnUtYTHa2KUWJmJOMqkm1XJZ5f4LClY9kdYBhrGR8RWvRYC9sTVfIN2Onl6dqsYaTn2+oq5ywsNNWpJV0epZa0HVAV0ddo56TRmykmniOqKhNYW5yl6uHbMWWs7NCj0NINi+y6r9ToXo9dU1xbnyBhjd5dKRdqk1qo0c4ivFZh58zsnywZ4Siq3Smq02GWnx9ldsyeUdSj3tze5KaXXFPg0V4rn5zbpPBOJWYa36eipbMtaJDLFhivVJIRnokl7pni51X45NpPk0+vl8/baB0mdSQfrabUZ+Rq36MeYhikFHhMTVyf6+9xHha0pyps651fLKFtqTGMnKMiZ2LkoOPnJ2oi1SfQI1xZ2R1uDJ0Wq+UnnTsi56vc8RLXs0wXHJYeVJiWVBKYld0P4GJOrl+qGmonHWvdp8oWVi4pGKhRWtzV3yMfLNdm1OKlp1qx+TFkIuge3+GUks2eZNpc6av/7x9m59xXnmOM41wN4qcd8Z0aVBoZkCaR5iImKpac1xlf785hS2sWn1XgbU8gcB2y7uzWUKzhqNFo1C4iKaHnGbFmnZDjYxMyrGjuuCol2S3VmWhwkZsXK1VXnYwY4tnSFKULGI+cDRIRY+Pk6Sq0XGGzrB2nopDx7CDs5V0oVOIykxgOphvR2tMjbNoyl26W2rTralEMEySsGK2lntFnn3BdsC+w1e6ZHmW2YpTtmYqw3FKomu2kyqkTcmlY7JQdGw0fbHMMLp8i4V5ZX+QbcFVpEnDrF1YvHhq0FCRuMCEiGJtVUFhnb2Ytr+wYbuumFOPSoaUvImtzM6GWlYti02djY/TvjeGnk+ILZyUOmNywS3ElEFgi5+IcGt/U5qGZ6RueXGhyUI6w2FHkpO0iah1Uml7S11BZ5eosHyRRnqXiqHgGN+fEMVUy56HTZiJux1Wap1TcmqwTJucTK+oP22usLF7u7idjUlaiFaS0ElsWLVHrsCks7ZvcYMgrclqkZGtnkraQjtWmp+vQp+ITb/EoZm3mo1yeIpe0kl5ZSE8e1lflMR0vquoSpJrVrRXcXG9SVlToGVPZzFtYzBssEhYUke6hYJYwcG5TJ58ZWRSxWiVWs7EsJ9bQna1OjSCep5jhpOrYIkru1O2eCfCWl2UmJ+XVbKmXMSJdrqKhISQbHo8lHSSkqNkh06Sa5O1hbs8iM7GO3uaiXWuk1pxfc58hyh5rp10vFSzy2Y6SMPB3HqIsU3NfHdWXIiai39Dc8LFi+LgfcBWsA==
fusion.0.own.v.bias 40 0.00126817 y8f5/yInsRI8ixm9IHuuVYiMY2fH0tIIjI+pS8H3OTXja7HbvfHe4w==
fusion.0.own.o.weight 40x40 0.00209808 mHuenngsT42UU3dNlLCJMqO6Z1lCU2B8XWMvj5ubUV+SXGZ2sUSg8IKUmIy1l2JQspmbrLlkOcpua3CKOLykXZJAdmZusp+LUb18hz2AtXhCeG1xVUZTplechJC+oW9gh5PBiaGoepF7j5Olu56NjJ97UWSiacZEfb1NgmtvmkPGxWSpcZRNNn5XYqGebXORg0xsYW5HkbJUsoF/nVRgjcdtq1bAXWJJV4N1n7mtq0tUkkdbUs6NW42ot8BQpZu2sLaeSmB2XzO4Xzyww3nYaYFfPZtdYJiovLBenISqrKyZXuViP8JSnMGtyLdawGN/cXVfO6pQX6SHc56fSamNZERCzVdkT3q+25x2pog9l6WIqKB7iEetl1+DP2NSloaiTS/IdXQ8vI2urpNIQ8p7u4asmX9yyLnTU4KRebg/z2vDlYuOW3zOkn91toJsjUa8T6BxaVhlN099dICDX5Bkn6ijnY9SgJC9cobMWG5vVJyoW3qHgXp23Zw+25jDl5KbTrNdinR+Qny1W2JDqrpAa1hYWLa9Z5mab1x5SkCnkGOVf76lb7zbW2XOqq0/wZioY5eRsnyGYpycxK1TYFmAomebna9zqk+4l4qcKnY2cnOWmKRkP7CgrLrLjr19XH8jWZJnl7vHmpmGLr56iaPJW6I+pVZ4lmWeY2uRgHB4nlhRV4BiWH9etUZov8OUsHWdXGtEX5drPniKxYiVha1dRLpsim1yN32lcZmvlqR5pHysVL2D2HVxgGeUcWaepEWFjzhinM9hhs5rgUqqV0U3QsCnY6WEWK6EYG1hJora2lVdYteeomOTgz46n3tBbZ5Vfaazbl/QlEqKfGZ3ej5+Jz59uH5VO4SKqodSXDtQUYForoa2iKFpboySP8eW02iusZapqLZliZeKJdPk4n1VVp5WR19KkK5MQj86fJApXHN/f6Q8zjmauzY3VqKWfVWCQGTG11k8aJqur8G9b6WMZqGxqau2K3tr2X9vrMaRpFE+bXJygTy2Rkeiz1qbYBprMUVkpJ2Ncyqqbo7aYThDpqPJbYd/t5JZaWQrYs9ZZrtQlDpzr59zcK9LrWa0k4mRunyGa6t0bqRLeqzlnKkknKMLmGFxi8VtZbqBUn1UREy9cNl5amOatoBrlDXFRjmD0U5PiKhAbJ5hxd+BbZ+eXK5ivcBwlXOds0NWa2+AqLpSkGpSh2I7hsSwtUWZgGydPnJXS1WniF+YUkpfgmrgbpWSvE/Da5BGfVKML3mGlICCpn+HUcNRZIlnWsmpgZ7Piq+oin58T6KtM7/MjEWxULlgnmSrhWpzWZtqcbx6LKyvWjFhf5pd7HtbNGy1doSapHqAR3LRiZp9aG2KipcinKymmLhWW09ar3d6ZIXBS3S2kpFpZKS2dFiYZJmF3mmrpHpEfYe2f2pTpFZIgcuSO4ZSx14uoWNgr1h0T31rk4ZgaWRTnp+BkkGHkXC40oWzuH9RmGvAL4OKl5+bWbV5r1holZ6edZuAe6+IuXhVe4SjTmmYkzZSqpSub1eBNN6mOWF3XLhGe2mie3+Yp3RPs5KwL6agvru6n4luelhberuPsmVvTnRunJZHkmBvjXmZgEG7hIORLkK/eJKprpVDVplzuHCGq4JeyZesxHqPdmV/QXdkQ7WIcyVhhRHDrJmtiWLov6VseVlMYs9/YF9xo0SwJzBwVGGdhcSjrJsnrXxEe2pyqqPIdYOcfphr0X10cmBJrL84V4/KrLGYZkFsnIlLaWmBU0u1y648qLSfVcpgQdNc0YlhXnWsoTRzbDZztkmHkVttWcnHf3GHnoGLTEacZEt3fXNqaprbkOWlfnVhM5lVXa6vqny6qMtYZEY/s4ufZ7+dQU+3Q1ildWyTgWxhg5yFwoFVUEqZwExuToiZU31+rzt2aH+TuB5qZrB2RXVxoYpKP4Cni19FZnOxTo+OeoNbcVh1gn5UonKYb4N6gYKoZIiFu6+WpMGsoINpl0PRyplid4aEcbYwo6xjVWCqTpG8xHCIy2Bqy79Evavg/3gxb6jEqkF7+GiqKnuDmjdyDlZIxxSBhNFgfsGzw3zRiF41ezpSpK5MarNXf4tVmalC3aCZkmGXoD+cycCWGrufuCmgQFo+hH4ZW6uxkw==
fusion.0.own.o.bias 40 0.00123491 xnWm3LFxcxZWw7RsoQFrufO5hHDuIosxZ53M5VrnryYaYaIVwbDSrg==
fusion.0.n2.weight 40 0.0119902 5Njq5NjU4NXe2dXi69j/3evO8PDw2Nvk3trT3eru4tvW3t7e1+Lyzw==
fusion.0.n2.bias 40 0.000984403 QntyeEZlLG1rmUFknMZIYnsxPb2Ol3FIVZFoooSIhNoBHYaPzl/BdA==
fusion.0.read.q.weight 40x40 0.00297635 m5WhsF+ZZIOlYViPtH5KdbVoiZ+ckZ6QZ2hbVbqrcG+YaYAfkodqmmmDaYyXboehRWUvrZWtPGGWdWOZmX5MfoJyl2aZQUyJbz+RhqmzkY1YdVqejnOchZ96YWxddVjBh5F/jGqcrUSeiH2deGGJbV96mlCzZ5OIiJFYe3GdjpA2c5xNhUyVVqZIpptZk66Uq3OYcliFcliVepzyonS4cG6GonC6Y3uNkmRtmYJan1d1jHZwkoyaon1qnoo0aHZch4pt9IJ8Z4eeqU2nmn5Qekmuc4SeU05yWIySsqF4WXNrhrpTOX2lf4uqcfBsp1x7nqxlW5pwj36ZmrQ5RJG40ldxsJV+lU+ba45rlnKYh5GGf55NkGRmlGh6fWF3c2N5aWlh1HmfQDh5jGGPg1draV15op+CkKOcrpye812YX46gm6mkYaRWY2Nii65ZeY6XraV+jHFTv2uclHGs5j1xp3JibIt3eKeCsoRZnJ6mfIBxbnGVrUtSuLKhdJJqUVTZRmqFnXPPb8FqsZS5UoornZJmm65zqYeKkplJcaelM29ym2d6lEhdeahohYNpi6U+cnqIo4yKY1+SbqRUc6bFbH9rkK9upo5aS65doW9UjJRloF5GalHNKYmYoESmoXdyg22CgWpboZ6ihKiRVVNvSGuhXmxWjXxvkJWGWWSIe4alkpLEZn+OYo1okL58XbiPqE9igGN1iJWFh8xwcmRZbjWXMIKjfmmRmW9/LoVChG+wlqRbkXenjsF1bp6ujYt4k1Gup3lPvqCufaBsnZudr22sj6Rzm1t5V4NUi39HNoYmZ22YWHueZIyEeuDRaG95XGmAl7Nagnh5TViJdd6YanZxvU45h36RvmaxWWljhmx0iIe/gVnWemRgkV+BoUzBb1aYt8B1cXyiq7CIcHSYYYvJfmePdpFlXo22dkuksIhzkEZdQrCCaJ+kkilqbWmbpW+Kr4Z1gY6Le7Oab31npb2gm6qrro6PhTW8e6qvW69mhJlslGm/l3eSOYu6cLSWXEZ4mpVlN6a3fMKik2g4j15daoaId1eFvbKOTn9wUZerlKJonL3BZK3Ito9MpWDISYpTYVGJOrJhSFNngazKwoyHaX1yhiWpqmhjxrNVU2hRWXB3iHqdTLOooEtXYHqB10+0eRefbbhucLhjjmC1g5PFO4VKmZ6EiMSVjmCQbY5zY6HDrI17szBdlnvUrmCvgs+celJiioFTZWCNh007oEZPdHmMdpc/tEVnWH5fhj+AsKxYnzKjgpmEiWW7fa9QTqQBhWhKOoxMbnIbinhtnoJldKp5nWltkWRpl3pfSZKKi2hwdFqOg4ukcoOXj2FTiW9so0uFXlWXb1y/poJqmEZ9noDmXJZSppNvWEOmxE+Ai+ZfbZdqcpOdmYhYqblyaWSAa0eDqn2naommNZeYbqWLa19bgK1ugHjeh590p5Gvw6J9lEuzpTaeoE9IeVWHxppyXCCBhWCKln50pmZLgahsuIdzupOPj19UeOB4d4yMi304RmJkeqSOpIsweJRynXnDe3ZQXn96rA9fiFernYGBojSDj5hmoG+/p2eNXLaTl1iGc5pyU5JrcnNqipiIqYyJYY6baEmHsYphgEB1cluchGhIYkp7pHhidli1f4uOinltm406fY5irlc0e1BxXb59d6aepIlSdXudanNvVKCSjoFvY4PBO0eIkYubkXu8V4aUtYGlg8A/l4a7dW6QtoClYYqBXzuBZ4SbzaixfJmonTJQjGd7nGVet4t4k4DDR2RNe1BhpdNb4mpqhLGgO6hFXtSLYzqhzVsrMXybWXOgfnqflKxLu4zDbYOIt7Rxg32Kn4RsYWGDe3mhpqRiccGaVUeVhXWIZ4OGlFhPc3+IhLV8pmJggpSbh5lRmU5dr3Wd1kCDsXZRiTymcbWPjoWGsZq1kYrLZ25+c1xxspZZd1VnjrQ5aGRFmqSRWGGNW3g2qmCEeZ9bgXSXgZp7kntKl4iUVXK2l4mOlWKAYXiclWyucoFmio2MhHR9wadPsY54gD1KmY92lGZEtndenF91wJ1/rdCQW4mdgbBCdpieaPGRgoyZhZKhfYBpbVd+gWWEYI9fiZKTb7Z2iUOUi0GQcoJ5noqNoG+JfG5ArA==
fusion.0.read.q.bias 40 0.00147838 Q7zZdo9IbhlyZ5dLT3ztoldwfwG3b6Hrz+atKaXTQ5kod0h7LeISDA==
fusion.0.read.k.weight 40x40 0.002304 tHzNsH5wnI1j11dftUwxpjBEbK6VsKGok5eHh5KcbbivjGKocZ3BozuCE32HWZE3W31IWrisZWE1P0utuFGPkoRvwvKAJK5Dy2RjY46031aOgz6PV5NBiqeMToFYWoFWeItjdnC5YuCdl2ejsnWBd853XLTAvniLnrRrRE9FPZx3gFdeZX2wenhkZJA7hB3LYJ+VtZR6Lqy9Srw5XnY0U06XNmG1TYQzbHi2sG3Pl0Vvt2E3dGGfiWJHwXmTk2qskjm2U4qzSVGDpDUmRS6ZF8GdelQ5ppVghyCHe2WtWmOgXMnTqn07cV/LpHO5e3YhnmhWp6GsqIG4a5GnN3TCwL69d3WPPrB/qWV1UpTLXW2Tj1qrUYSbb3NfY5s2iLUgZaCXJmytLBR5JG2VmjxbodyYeb+yVpGigLZFgJQ4cJCIoW2vW3qKgoCgNsCMpr2CQZCRhIVHb41+h4eLd6dxTLWav6uthLqsq3/ZkU9OhZT5mXVAZoFgh30YctmSU6KM3XakYGmDmIF9wH+9Rjp6CqlmSJvGqFucgWZ/cJ1wnNCd33uzZrimSqbDpmZ9c2B7Wj+sf3dYsczga2aLbVVcuK1aGqWgasxnvHqopllBajIxq5mVUN6CqtKy2FYft5lFL1iSkYOJg4NTZFuAqzmunak7dV9cT05wR5x4gcJqupCXsUBal1pVoIaPM5Jok6pHkGCffZKLZzrbv8FRknVGlNBryMa2al27SCxbSYWXdYpZzk2rtnu2aWpQYYC1V5W7yGGTekime7RHSUNaUZGNTaBio7Cxp6OGYHO1rjjaunkv505ego2fgm2mSptaTMa9ziOZbVJot8WHciO5vHVrM57JWMI/pZmcgoyCmp6QTFNndDScY7NvXpVJTVBHhZI5aGNAd6SYiEI0hT55YGN5TWdoUadxVNGTf01cVldfZz60m71tf5RiX3d0vqNQoWuqXYhLfbB4vr+IwKmLm7aolKZfl7uBcIdZgj6be7Aon1ikQVaFwoOOO2JYpjNzfTNyCYSObp+R9VJip7RiOJOFoayPvuC7GIdfpn6dj+ikYJWSc9sywphI+m+hfdsvUom+qsNsT3vKza7elqdtWZdni5BUQdK8LGOHfN3pUmS5sXZvmIkRSseeeLhrZHAkZn4mY2/RTZy8huHhpUxjsKtzY2NmWmGMj9SwpJ7eZ4dWlLuMP6vC9/PGx766cKlLjr2iFmqYiKKwd61rxXySR2hHfUkkY3pfdlSuWUCDfmCpEChdiorZYLurnH+cnE49unvHh1ZVfoJD2DKENYJ3ZMhZrJpjXI9zOrMxm7zFm8d+sXI2pGGWcNFtL1J+BK/AkbezaXxYmXshe3xxVLmnwpxhllV9VbhxjXBSUnZTRXfGasxRpbVf3ZSnLEfDjaRtiw4yZoGwMn9fP2aYc688fqSQv4+1MI+jNbLNnW3sV37sgndPc3+TS8tUD6TDxjttHWujsX59CZiZo8ttZyS4yCC8h96ipiOP2j2hSYdmQn6UWaHB/LxBaIBUMHeCi2KvUKlhnV5ViY6ii6RKr21NRnWwU3Rosot1aD6WllgqcZG1y2nFnDtyld2zikCWO3dRjXllqXBJXIdIcnOaM3yTQiXKuHVqxULal5i9reGwPnJroWxIiHZLo3mntkS2jXCkUoNPdomNc7FLPnlKSI6jrqKXY6mKQG+fcIZyPLWieJ+SmKzvuoKdVW+RmMetQ05hbkCSsnYspI2a6GtxZHLAU5m6PKx30247Ymhhxr3qVjfbjbByPxwSY22PvqCUaV11P9YDMHWYey+hv5u4or5wL1hkI5Z7/6W6uni3paBWqrZhkF1znUlnk09IU22tjWub1WWJrYCrrk01ZVeZxouXM5dsipvOem2N4HOvZJZEt7/NO1u9NHu7eKWPgox7UFd20qVQ+aJblW+IxprXXoame5N0YrFlc3tfdZ15J9F4mxyM1V6JjV1iWmN7tLmkwoY/azlujmeXOLFYtlqAclGUWniQbXBdU7iSY5RgjKplLDmhfF0tdrQ3jFFgKXvFbalgfMFnhdzWT0pBpGTHfsylwE6Kq34sQaWEsVwlYUesUbB3X2VOYZnGQn6iiICtun2AdoWmUHGJhH1FbDt4lrR3elN3gg==
fusion.0.read.k.bias 40 0.00120918 pInOh2apJT7xWrfysfJ3f2oxs20wSgplxyWjClQE3G0LPVn/FmYzbg==
fusion.0.read.v.weight 40x40 0.00219675 eI6XWCVvTzqrdphPgldZYJqjMGJxRjKyb4i3w71NrV0nQY2Pou1Zf2eGrZKbeJh5YqywK5FEaT9HWcJtj42VfGXcVJi4aYqbm1OeZTGCRc5QiWZK7FuAMZS5W51/hKhneYXgc2FXlpA2y8BDWWVL0qW3gzlhTtuN5c1wonJvqaVeTqB5e0w44mtsR6S1mqfNijSirniVakJ9V16VYJ9sUdJvs9aS0ItmQ5O3i5FPR3WgpXQ/WHSkOpS2k5e46bzCqZXDpbQ5cH64TWCtmFGCc5ueXII9UkvZ2WMigsaMMlBDNVlIULBVZpxOR1WKpJhkZ6CCi1BLWa7QS1t/mTho3bdoMa1reIW4tHeEllybyngyyzRHccJuo6Kwdr2GrJqLenZrcXSIicSGkIWllVxvlYdqI8x9SJE5Wn91oY9fsqOwrTFrooGriFprsceHeKeXj5sysda0gq9hrjOEjLd4OEF1K5lq/XtUb6Zta5eeZpexWoVmspZeyJZXgrKbW26KuUtQWj9PfV8/bFBJn9OJVWVyp6cnjmeFlFCFeFSxRnrGcXVxh0VupKZTi55jS3mgu7SQbXOGvJKMPV9DU0pbe4O7eZ1Mf2+SW6WPUUWqX5K/npNOrJmsxplin6u7OF+ceJCwWoaOh5pNUmKPj6BegXhSH4yqc4KhVJWdfC2geTfEt1JfeU14u1BklEvBa3GchllUOMaLXICJb3LLdsx6sZzKc6JfqbYnX5xahmzMxoFBTFNN0p5Yp3mbl6J6dZbAcYCzVEtIpFuYg4WNfMbIgpnQlqCHZdKKSl+xVLFvtZ5hroNPhFu1X8FCu5atUVeFi22Df52GkLFsbKemb61dWJGyYYKQwax7VqmxhWBKRneTfLSJr2dwrVzQVatsnkS7y8NVuIIs0Ztxeok2WTkvcp9+i0yis6Q4nrrcXGw4adbHzpaZnCB4i5EmVVywomS53YGLT6Wqg8HhkC28rVaLZGBamJHEdF1fn7VEb3lfsltLYXLCO0ZwdYZrb4DLUTWTaohfXalWVGBjRWSem2VBrYdExJvLNiGvVVybimyTQIyXezF8d5Z3XKhKhrfCRZCOWYhh0VNZkOh3R4ZaXGg/ga8sbTe9xGIxOZtUXG60coKyakuPemBgimpfea29mapEfExqtraPtz+kSGxpXp9Bfag3hFeqhkWQR81oWLGrnKdWM3N4U27i6ZUvnqWfNUqqJ5xT5YwQa5N7kYm9uCCdAWu8hUBhzIuNYJCxfi9AciG+hVcsxetq5F2MeUpiW2DsaIlEqWN1jlmvWnhgfY6wsFVadW49NHE0ilJ/raO0V0rDbGckTLAdaWiLxE3ZUWaNPGaeYcOuk087uEtufJ93cbCzb0Fjuplfw1aVrYOCYrNzb056SYc9nWhtiKs/rMiIboWaxlN9oomRtpeGXVK3MEpvdlHQe0FvXbAvtIJnbW2+K1hPvISHaFlJYoxPa0iOP68lyNKfW59bUatKHZ4phY9Ba3STjZ83YrRKOnN/qpt8wIGRX3u4PWNbZVCZPIVVL2d5SWRAHbp0XHywZ3fNnDuEiZ5wbE9Ga6pxzajT4NtIfHePu1ybpnJTZ7+vU4VMxVO8specUIGyeLmCQl6spLJnRmJSvFKDanUzgYJelYFMhKpnKC2Sglxy0Xt6g3CurKRec1FEd4CEfMrAbKK7qp57Zl+PUVZo1Vq+h6sdUYGSlpWrwalua3o9zX91SLBmqYG7dLR7WlVctldbeKFiGEM5WneLz4VWknicezMuqaWjnIaFpsREkne4X1TLXKFzgXpat5aBT0MlOmrCcckteltdYUV6TqpBVam+Zc58gU1YnEuuZJyOe7WHppnFpFKwfYCDqbCYtL4ueZVTjpeCrWeJVEGIrIKtfKKPhLufhFRUdYq7vnCsMVqglq598W5i0qmwr17fk6nGk5l9VmNIl7BbU3VtoX+OcrClnm9MS6mRZHZldrqXhMysb6hnmK9dUltPsEpCgKiwmmlQQpm/u360y5FE1YJhSWjNtjx5yG0toW64dTlPoXl5XMdZz4xccHVvqVNrMo6QZ4lvajpwTjCpOY9/vVm3/mqAvcG9x8PHfppcuZOVil1ZpGu7p0xVPqujXaNsW6WDOrHEbnl0cA==
fusion.0.read.v.bias 40 0.00114635 xXa1hTD63t3C+ZLbz9NnrMfYzqStNzs5cPMTKlGdwsAB6ev/fufuXQ==
fusion.0.read.o.weight 40x40 0.00217504 lbooYUfqydX/ilqNoHetWsUxm2Jqcg6zpoxItnKEyBfMpJ+Ou0HqrsKGTkwxmKq4VauTdl2blG15nF6UwoeExIJqq5G+UFapr6RJc3E/zm9WNjeiYnStodlotWueWphrVrVOoYCahl3egXipXU5flVCsZ9GGW9hifH1QyICbU65GWKU/ul9pKL4XXwuxva4MZ4GvdHa5e2ezeDCoy3GBn0aPWErQbHWjflOUQ7FwlclIR3ZadaS3rHtESDmio7N+NTtfYo69OHLLTYB+cV5EfVpxPqWukHE9U11qhZZ5M05hqkbVPcFkQV16aquxiYGPeoQ5eX2bzHO7nXKgmEpqSFBLzKZ6XEdfqIpgnntLvDRzaXhjo1WkcnGMrnSFhX52lTNkRVqjhl5vfUiueDzXxS+PX4xYt2NdiDDOSK4xc5d+aMY8dFV0m4qwfTqcVcSenXjclHWmh3BdQrCGU1FYdkV8U1SIqmO7cIJSVbFNMldtl1WOSEdjuG/AaapotY6raKhzZKuZXYByb2i3VHOTS5anp2ael9CKm7Nan52kfGqwrc5eMZuxxaV4dYuohrxDk7eVbnxHiWjShDqYe7TKR76bY66CpmqRmqzArWuwXpe0eYuVlzVUP7V0fDvYoGOCQYqfQb5dV3+Ndm6dtcE7gHtta010osFQJI+Hi3WQuWWNN1OVr38oiGqfxVKfcjmOqLBCd7DLinlyfWqvMJx5jGu5s3daq36icHKBa56tl4+E1ph/llDFVJgxUUpQiayz1LJ8e32ztGtiYURcvIYDQymyqlGHbMo1brS9M4lLG0YXZY1gcqWIdEuHtWNlrNxeUYJrG32HqZxga3ZJj6xEs5SFtFSYmGx+lS/GOXo/jLCejKlrpaK1f2ZOWqZHsnlLiISHha6De3N+p5lFr4N7T1aKtoNZn1R0dmmKmStNtXJwn0phl2Cqb5Fzj3I0VS5YVT6WV3ZUvqwqWohLujuIhVN2f3xsgKYjnldgVWm2Tp4hkI+IZ5JhV1RVOMyFY4GnXqSpvIY/QM960Xx8olGnc4hFrjPBY3i0gVhUc4Bcj2SGMh/My7S5hsW7gze70FuWajG2flyif8G4vqSplVuBSjODYcNoepmvbHRPY5c+ccNta6XAsnx6esi/jF6yvtVPb3NZiHWKhlcnVGx4r1ygWG1yVm20rFxOLmiuVmKJRsE4klKRUFLXLiiFqWCgmqawo1WSf7RtSVB4T5yraEV5X4GxkcdSRJPNeKl/aliPmXWadsuxZ4FZQ4C9pJqdfrNPs4t9qpfD0XLCfmVkh12RVWe2UefDqmtrm5G5qIhkN2SVN15zho2VrUrxxVO1XpaYf3F6YbGsn5dyxlG7OW9o8kjDQ0thfpVbtjzUVk+PattVUJBwmIBIvUCrsK+ZZFuAqJRptcKDzFKAo66yS2Grsz9tbLR/Sotcp5ZTWqJor5CTWFc/w6ejfKVHx1FWapRyn0RiTW/Bm2R4sWloo6lppUi1bMFsZ2cuQ1B4TduvmEPHZ3MxL0pFvUbGU6KcMUudpn9duayWXH+pYCy6gmmxwOXBSHamrKmnwUhTcl25HqO/qIiZlHSWTKqNuoyqqHpZvNNAdZtigJjMw3mKoHqDs8tbZGdlvpOC0qBQ5n+LpkKBr4ClmZ+gi6lQmkR9f2B+ZoFln5hSYneOzXNsSmJKqmV0o1eKcqFyu76rqFI9YVO8qXiSj5XGWauqkH9tXY65aYtEZ6V1qb69fFGYxmpof4Nnw2SNQ8JfmJubcqq5g9OwckJnlLWCh28pmIS2UqagrmthT3CEvH61qEOxhIpRqEpyq43hXXGUcH1dPHymZZayRaeJWYGJcjy0ml2IoWpzwlhhT6pUYpm6c35ILo06bmZseYVKWn3Xl8Qw04lWsL9ix3yrXbxVcLdRqGyLe2GFP3p1aH5yQKs2QmXMiEeAkpewinC9Y5kwhZZ7S1K3hHphPcRkkpShSnyWq6Kcv32+vkHHgppVPGtlmbSKYa+UuJ+StES7mHmzYbt0QcWgeqyosohiNINnfZKgxa3alT0xbrVBhKNNqZ/AfodkUk2MjEFOyndLL5doMJ+8nNPPUpBvWI5bnrOol1NKeK6ZfYQ+lbFYNoaWsriTTmhcra+udA==
fusion.0.read.o.bias 40 0.00143432 e4SIR0bc9COoNnnfIJ5ertAVvcLsrn/NllrDV4jSlnKu4MzFLe7/3A==
fusion.0.n3.weight 40 0.00907499 +uLv9eDs8O7/5OPz6uj18PTr5e/r9PH46/rj4+7e5ujp6+Xx7ezu6A==
fusion.0.n3.bias 40 0.00093924 fa6fkNCHlGuLtG+XY3WDXFFolHeOcqGfQ2cBOG2xqGCkaTiUc4+5cg==
fusion.0.think.0.weight 80x40 0.00300063 fnK+h8XFqI17l3zWm4N+cYuHn199rI2DRK2niHits3+roX2QhYzAontCtm2Gq5WkVXiPeK1ibbWEf557VZhan6xuc4CZiE6SoFZlZIx0ZVJobrx1f9Jzc3WWbMqnX4+CfVc1aZBpc5mOmXp/lKCHiZOgS65Ud1pPiYa2SlmeTXScfYxQZodzUatgY2CKW2R/VLlyc4dmvpSwuKBdZ2qHqZSRsJl5sj5qd8Z7ZaOZupNej5Bhe4xJnWzAd21ZVqGTkYiNZXJynGKFdpWuhUt+fHahjqFbrKKEm2lVs2CGxUyiXaOXdnp3hrmJaJVhnIF4eq90VsesXX53nJ+NjLKdOaeHoJV7fY6Cg3GLpVqvlWSSsJ5aXFCGt2d6baSqiZ9bjqJqhI9rWG1mcniEZ2VwpVe4oYCej5hHb3R9wZhwpThupaa1ur6aUY1qXOuzVyNjWypWsbC2g5tibLSSYo+DcXKLRMZWlmppqpObnVBaeYUBkGhfa4mBvTtta3NzX3GQeLWVoXaDdrd4aZVgfZhTfVBwd25Roq2agESmdo2rjVtvlop2gGFlcWWLWpFpbqBksLiQdX9vrECOa2k4qKOedKyJcrVhS6WAS3eOV7tsUVOBm4OMhGaNQ3Byq25mZpdgx2aJMo1gjY1Vj0N+cJN3WYqET5iyNl2/eYGEaMuIi4iecWJiWZ2lhpVOmlJtaGtdnXpXhq1zkFq1vWNml1tivo+Bg5VejGNyaFmUNLu/mpJKq5aUlb2MUb5owaKln25Lup2Np3Fdj2h9o4+mZn14oHWDh2GQb4R3nF5Yg1piYYNpom6QqF19ga11xkOmxEaWjZ53onFwYa14tLdanVyJb9KZlqV8fEtwqYR0q2KMo2uLZU5KrJtGYnpof0iLjKKggJZxfzBIXZdeR2eXgVhwfnuecGvKhXmJpk+VaH9eY3s9tHiGt2llhlNbdGh3rLBScYfXrMedlmx9craYbmNudnKBeFpIh0hmUJ2Qj2WncGeSmE+4faCyVISRMpXHhUB8e4yke0NtZ0aOg5CStKhtk6C+THuHbF9mmIt5jUqXdpy+eY+zZHasj42UKmlcvXSWbmyhnGW8u3Rce5+Uv8Wck3mLk7dtVUpEuW+sW6Rpb52nhlFWh8GjM8S0YZFasaJdodaknql8dJGVm5uqazdDRpVvnoWDWXea/Z12d7lrjFR1iXpAeMxSg1unUUhdTLGaVFGXcJpdeolGkW+vppGpWUqWibewe4OtTX+vqahpip59aV+NlKeRSlSWVYN0oZ16a2inTnureMyYbGV5vE17mrZoRXldnoOaiIxmbmhxX3OgdZFyTlmxVpdxtXB+nGJoZoa+dWTFt3GUfXOYoahVOpyltEqLcVlYrWSCZaKRTndHU66iepZYaolmTK5TlqWeT3mRnXeCY12UZWeQYE9RjG+BhLhUgnuRomt5W5aTPpJepmWUiKJ1S6pVc6dt1H+zdZVxnKtZjIKeP2/ElIa6Ub6keWKdbLnLr3K7doeR3XU4m285o59sVG2TgraEiKJWqmGKeU9Wzj5VP09qYb5Vh2aSl4RtzX+oiUpdWkS6c0J7Xalnnmijq5eal4xaOpmevEKddX9ThkZHOVp5bZKNWqy1oHmmQ1KwcHRnjYqUo4N/clxvj6BfU09oXauOZ4F8foiizJmYaXC2pF9WmsNYgWG3imegcFuTcq9Orjyaq61DZ5GIjoRrdpSFfmt2jbaUbV2iU0+nY2NtXYBjdmWHV5FVsWeXOqBPd2rKgG5wTplLkIlsUpKQpJeNY7ecgmuCxHGSlFGBWoOZZaBCl4uGinVsjFyYcXt6nZNXg2pz9WmbdWgvmGV7S2S3cWuWZ5h3ZEB2cElSzjCrj156U5uBgweHn32RZYO/W7Wzda1vlE1hT6aPl35yfHaihKFjkoGAflx8qKpqdad2i1ttRbdRUIORpJVhuqe0gaR5QrR1pFO+oH6MpJGdTHtagruYkqVNcZ5kVYlQaZKJmXCakmxfkV6WpIeZl31kcluKWmVigXRyjGh/iUBFu4mSk5Vbh6RRfruEiG+Xd7ydzlM4U5FXqalHV72deqhqn7WYkJFNflKly2mvmWY7amxSVqdLmaqiiVq9bpiaoXKWhnqtTpQ7rJWIaW20cLpyo4WEf7WJiZOaqT0UIEZcQb+tcyphcIKPjrSJtY+ZYIOHZ2xhdaq9sEyOt4qne8CXpLGYUqaKdmmovXZvsFagfKlzeoV+cmRCdn+ulKSIVluQkldHe3DAXV6ZeWMwr4ubnE2hhzZGS2VcV52FtD+faGpWeHp8aXeb00aFYKJWgD2ij2+pg1lTwa6FlKKNbXWNflhoUai0apJYnV2AXIyzeVJnoYOEX5Ojn7yjb4ZqYLuYWX+tr1akmKeIY1FzqICiaFFeg5+XYl6ryqhdZGqAQ1B2rmmZprV7jrGaVWB9XW9sn5R0VlV8sb6dU3l1q2yLmolYjYqLgYWKcIt+YWG7eqF4lZvTjqeff2qMrHhwglViP3SzsIGKR3OWZHZovZWTMJFecp6nWo1Qs6cWemVvXJ+byX5aXqujeJVoz3WZt3Orbp6Uh3OMaWeKnFZ7nspqiXyQo32WjYKRTV5uQV5piW6US6ObooiNc3hVhZeFSH59tZKFR2LHOFaUkKTEQqh5kzhsrqios5CieVeAXqeNbGp6aWW3UI9Wjo5/cJO4i3SjRGKwxX9gjVyYXK2wm3pvaK5+qL+Yo2J1ZlLmXHpTMVtZX4Rgw1d0eluzmJCvgzCNZoSTeZmmiF9uWYOOZHl+0rRcgqGQmzMvZ5uopYRUtX9hgKKHqX1ZlXVfXaJ7abnAf2edX6dkeTCchMLNd0uBaJI/O39TbgKH3WeRqXOVYKSy2qksk2p7dMWjWWNFYrNpc6OLUZp1hF96slh8g3hvS25cY35gtE+7s6uRb3WIspauc3NMpJ+n33iKZp1kkqJPV3yQmaNYp5Clj32XrYBCY1yfdlSXmmCDmn5ranTEiomSbYl2WnRcc5C/V6l0tWVtT1dR2GCKcXaQtNK/aFOqh3+I0795l7Zyg5RueWyfkWihVj9CwZ8wUMBVl2BjbFall7Cdl3bCeFV/UXB7nW6qU5qYXlaajmo1ZXO1hVGgtbqhV0JxiIGsq5eBy5OVsnJOcLeZa4pujn6oZ3xYdLCZdliXKoNjaGxva5qBaWuTdWlObG2khIuaiGVVPl2gp4x/jXiBlKvWklSfnzegSnNQiKaLdKSPkVt+inOBWmJ8dH1pS151fEN7jZqUvF54TpOKanKbh82bNla9go7Lel9cd56HrHSKoatkaIBai6Fncq2EdZW4h0mRP8B5TId3aXtxgHOUb55YW2XfR1Sim2KTaXWdiVJ9dp2CiGx0fYyJm7JoVExWmW5taaKSQdmhg29faIpgc0mQmnNSSsCUlY5Je15pqZ91iGiSpJR1hKBnqB9bW6+6k3I9mZI+UpZ9c2WIQp61X3ZepUE2u1ekuK5koZ+XiHtBTZaee3mFh6iiaqZoV4mbjHaPelNy4ZvAb162f4Nhq3FheLqPpk2iuKOMeVNelaWyl1R8dKAzUauRfFeWoYd1pn+gk3Rmc7qOh1uPgaVyQ6Z4h3pqm1tYiL5pbHTJcm5zd04norFylmtoqHeXkERXRYtXomSauJ+Qo9G4jcdin2dMg7JUer2AZZ5x335jnFhrukxkco3a0nWCeTVRdmNZZF48Rm5MhmiVn5Blt6ZpN7NDooBgirNghGhHk5eyhWmMiIGwZVWlZokgYHnBlo9Wj2Zlual6iV9VW22j3XFDXFlYnXBjpHuTREBETXhvuKGIZ2SSzEelh2ScaKR5nHqAfYZsl12Cq0uboImmpZypOlCsSDuIcI1yk3pjb0l1n62SvlSBblKNf4uZZo+Ait17t484yIg2SHyTT1+0T6muuYh6UVUjnW2FmWSEPXCiVnTGZaK8YXPQda5SgHGJf4mhuoA1ibqMrDeJdGpOl4xkpY9FYLRoP3xwY1+Cg3Kzhl2UiWZeiJiusXy5Wlt9mz+NzJV+enywgJN8fmGKZHOgkopjYNJuvb9xjsGFfWt4h5ylRWSWYGFEeEZgL4eyYq2icY9meJbCsTRjhpCES3d3eIWLRlKUbWF0UVqeiF+AsXhyr1R9N4pjWZqeipWHb3Z9XURfkkmzx8aQak+TPZylbsupb2rCm7RaZa9+dpBpeKOcZHSFmWKXfIs5Ytx4wVyMklw2jNKKXmi0f6asKkBGoa4Zokekdyt0jLyjnp6Fc3BKd5w=
fusion.0.think.0.bias 80 0.00136871 blzPNEZaKRERtYZLuMSFLx4S1Ba2oGhNi9AQA/zG5BazfTGXNgwuqAwWRIufQIzdRzFXk/8CsNU7uCUQ3NqnMMBkwkhbMTpPqnNnurpKUG0=
fusion.0.think.2.weight 40x80 0.00323624 iIJ4fGZsRJejentgjZFzpr+mi0l4e3KXbX6BoIZXq2uGgLKElHChjn2qZIydSG9shZaRiZjAYIJ9jZCThUR7iG1ktXqt/0x5k9B5lt2NhG+NjHBbZWCbanhpjaVfo2Zyi3iYgYB2dnmFcWGbjIxmf2VtqadjlHV1lG9op4mYmkZkaXGEj4WdaYhQiYZpUb2WXYeWjbGTXZ10m1Nihp5bSIdfk35Cd1OplYaYi2d/dn52b4yHT5NjgFmNiZmUcJtmboVniIWJlm7ee12Uflt4VXxwg3FizHtVcXZmUXGZso+dlGGDhbRuj5+nUHO6n4BzeYJWknBojmZAamxWfll9mm6Ue3Oqj5NUhZ9phkJug6Obd06HlFdjWZpag25gkY6YbnN5RU2RaWR1n1iCYKZ6ZUdeVJJkr3pkXFd5dnp/bZtbg5uDnFhvhl6NX21kd5Vwb5VrZlhMZW92W5RUV4GTgHeebouRg0F/PnePX4poc26TmoWAU3VvbWSEUVxggHOpgXeNmmGXeIiUZYlkXnxsdJx/pm6MlqpkuXxrnYJ7rXtXl5GSh36Oq4mlfou9eoOFgH+GcH6TrKS6oGhhiYJbf4NxZLV0loeNY2xnj3h2aYWFnH90sJt9iJmehGl0brR6lIGcXU9lh5SWd6p/g6B6kniam2qSioVsa2JXj6NbjZGJg4Npg5OPrIWRYo2NboB+cWKUtoK8Zn6SgW10qYORjaBpumiviIOMeKBoYad+Y05/hFx7qoWbbEWMYFWTgYCJf39ahWx2dn9whHqBRYWMfmqRkYR0ZlqFUFKvaJ6cfF9wh3hzmDeNdaNyj3OTom+FbJNNg1FcdnliV2aScWyAVZ+Nj3eKZ1mqiZ+Rd4BrWHtRc3mNnJNkm4J4f3t6m5KNn3lrloV3Y3ePp5Jdd2KVk3R3hnxZqXxobWKdhZ+In4mNY49bh3JtboFoaKOPkm1udF1ur39ilJiDgm+AjZJmnFuQg5phSI95c4Z6apZ7eHOdfnied4J+fJlsbIZnWINmhICQgVeHcGmmm3eXi3Cjdm+McYVcbZWsmJWQf45Xfq56p4GCaKB7fqKWiH1+gnp+h4aBcGl8a398s3aThHCLdZ+oh3drmJKLgJSNdW1+gIugkWpxd5h9jmiinH6JiXOfh5CQjHWWnYGLmJWOm5+3mcKVbotqcYqQsZmgrVhcj5OIb9FrXZGOlHKclL+9mVNlhqCSYJeTl33ZmXJ0jnyReJhOb8SSqpN9co6VkIp9hoOkZqltlaKCWarXZHaigIVpQnmCdnyBn2xJhGFpanJ3eIaeXJBbWZV1V1aIWU9+a5+VcEJrVHdOZnBjipSVZllrf399XYtQWoWSdW+cSaqDh1V1SoFsooNgW2ZpUmZwf5JvioV6omt3X1l6d1x5dqGScqF+i1+RdF9vkoo/U3p3oJ6Zan6FX2Nrdliae113iXZsfItMY2N2g1F5WoJsn4WBZYRfenOJe3mIbJGRXYJ8o4uLXYCChGlibp6FfJZhlWeAj26ifWhKg317gHChZoecYpiZhploe7pgpDaZcaCFWI7AjneUbGF9YoqATX2So3Sbj4d6jYhTwHKfrGGInFd2o42FgoV5oIF9ZWuDb5KccYB9pYtyT6CTipZ6SWOVU32gi2N7oIlccmmImJNzqIx1mY1og4RKnpB4e3mAXLCUoY2bi55Wd4WsZ0eMjkxdn565faGAlIZqqK+iknuDfXRShn6CdqKbh6CmrZicmlJfW3mPU5eQg4B8hWWKkWaTn2eFcZusmrRkqIiKgHFtYaeHdnCToomBkZing5qUamqnc4BxYGNifZ1rfEddcXNsgXiGp6GEnX+htYyXhJBpkF2MY3iFXnRefZ1XbpOGYH6ccImAmnGnX5ifuIRjlH+8eHmZbWiIel1hn5N5ZYlNYXZ8eFVygn2hco6NYIxyfEp2l4WKdriPa4KTWmKfibWpbLGZUImmap2Eqqh4cV5goZawjaSum3s+mGOMn4lfrq9NgIxmmYhHXoSXh4WTgFRxdsd+V46Iw4l9jUx6gYyug3mKkWGMa2iAbnZ+hJBSgZiIfqB5mH9UlXNhXWShfGaMZKatXGWKkDtrbW6aaYx7blp/lZp0iHpNi4x4WpCQVGyYonp1j2J6hJWJUYeJlXuIY5GliXRLnIx+fm5kbIiUfZxxjH+dg6mGiYltf7Oan3a4qJR1i5GylnJ4lqB2aY5ninl5lKaMisuDj399aHeXcl6qoIqboo5qeIqSfpOEd1hkfZiMmIpvTZZmbZCOeIaDcIJyT3eKRmiMcKJjdW+CkH57kG9whnNpeW+ooHKXcmlncpNfZmZOaIWUpoKJaXuTjK9xb3KPiIyGjYBtbIWmeJWAXXtli1lxkKiKV4J2YJeHg6N+TIVelG1haHd5gpJwi3Fxi4Nil0aUkldgeJ1teIqMe2tXh3JumKuaR41jSWZ8aJZ8kpBjbnxdeGyUl2VpiohpVnd9dJKEm4+Kh5DDWW+YZ5TLjHCaoZ7AcVFna2loX4Nwl2abdpGtf4y6c6Vzk4Z6Y5Rin1+Pg4yyUH1lelponJGMWGqCUKFvn6+aqcl6jI2IbIKIuoaFtY6mt2JWxH9pkYdjs52QVVp3a8GeXJBUkGeEgJS2aLVpVM5iaZCLYJuLeoyZqJ+YcaeShp2CihuKlpCNh6CDaWOPpHx5jHlvhJOJfn1qi1uHnLFpp5eBhHh5fqBhZEiGVXB5V42JZpdpgWmFgTplb2CaYpCcsGNldGxtk25ufFOKW4Z9iKOZnmqAiX6EmY1egnSqjnh8nGZpY4OEbXVbk4KvZ3WlboiPaIGajXBtjGWMiHSDb4SOcZpaUm9ibomETXWGeYuEjIRwvWZpdXGIdpBrsmRuj91foZxzcYWPiINSmXp41HiKfHhwc3OGkp1YeG6Bf0l+jG5voVmGbaZ3UFtVgqWWb5aOaIJmgahgdpd1Y6p8gWh7lnera6qMo3efcW5mYJRzi019aopxmGakYmJ5kndfZYOKfmpje29ziV93b3B2g25eXaFNZlyDjpxRcniFa3B7daaCcV5fho6kTI+iY5WDVVpTUmxSm465ZV1kYmuDfnpvoWd/aFtiXnldblRvh2J1fV2EQ2tZYnZRapeTW8CnTX5JSJ+PfHScx4yRmUang3VhaV5cdWxujkuESFCJUIdDfFyao5lT2sxXVYSnZWOXhotbl6uyXzVdUoWrVoR+bZCea2t0mlNngnCsgHtxlXVvknxSS4tolnWjdqZqbYl/ZnKUkICihGmtfIaKf3l2Y3+CiJ9+p3Sbo4d2i7pnnJ91gXWTf5W1f7aGiYiRl5OWeVu7foGRi32FkIxwm8BkkbOgqJKEl1ePdaCWa4V5Y319fsCLUZ2Qooeth4GNgmCRfZx1oWOhd5yQoIJkdXN5hpecyo+EZ4KTlnxsanFkeld0aXJqiX2Yp66HdZ1tipetmnR5jnh5aXaFgoOrmaFdY5l0i5h7kJRpj3ptRY5za3B7eYZmlnx0jXuBP2WvnZOYfKaUqpOGcZJ4aJKGm2R0i5xfqIt9epSJn2xnmJOKb7CMfHufdaCIdIR/p2d3jpSDcpa4mJWMjJmJanhyaoaQhG6PjI6YpKWCjZpydpemb4qyjYFfk5u/kW1leHW2Yn7FdoWknKeCaHBlpI9tj3RLcIidt59vY5uLllN9e4aygZKjcmNyyZGDmGOZgrKVU516moWMZYScbGWUoYR6cL56cGNduoNvj46Pa3h0ckd8epVNUlteZVx0l6did1KNiI1+b3CJe2CAd29yaIZ8bZN6UYWanoykdllRMF1dZ3d8h4GwdpSMVlaYaEZiVY5cc4ZsZmaEuHynU2OMeoClj4V5dV53hXhet2Z0k5J2h1toi3xginNtfXqCrpCTalSDV2iRn55whIV3kmeLhGuPbp9vb5Z3ZKBwlIuKqE+Whnt1mqZrdHKOg4NUg4Z5d4ucho18c5aOV45/j3KmhWOwhYeKjJ5dUI2PgIaKeW94jYeNZqGjZ4hyWHJmfIdllnJ7i5WicI2wqJN2c59SY5eXj2eJZ4h0RoehbnaDaoR1rJSfrCpzjH9kWJh4k4qHcWGIdpq7el9XZod4jWR8l7bCpXhyjZdbZ2lWjKN0vmqEso5ne5Blc3VgdmtkqnhliI6AQ4qEjpp2co11iJBskF9rd4l3qIqApXSsUZlVh4uAbnqcXoOaZqGKp3eUiXRvWFKVjHCNmYJhfZqMfmEsind7oG5nWol5nlSKhphreY2MUG19XUVsV4k=
fusion.0.think.2.bias 40 0.00112955 3WOQNRyZUGqA0Xs2ECrDhLaLYRSWhb2ExYfG0qE5RFuykM0Bo95YfQ==
fusion.1.n1.weight 40 0.00883387 6Pzp7PTx8PXW5vny7vLv4+j29evo+Ob2/+Pu6OD19e7t4/Ls5+fs9Q==
fusion.1.n1.bias 40 0.000668874 g3s/iS+UPtV5gMkBNcm+qK7FmI9JebEbzJ2Xop1IUJJVR7RCayQh5w==
fusion.1.own.q.weight 40x40 0.00411071 k3psd6Nwu2Age5B3loOOuJeUpHKbZZuRZYS5WK1km6NUl42OaKJ4kbGCm5OIcD1g6YiQYpBkpEideI9qn4OEZ3uUS1qOjotqhnhcfXCMeqJ+am+YTKtEe85Vb3Ggg3g8n4RtlnJ7RWtfioJshaJ6VK12e2+IlYKCiZd7faShqJcjhJKTaoaWqV+id4F8o4yKjWZ+faOPX4B1doFih6eCe3J8eGOQl3Gb8GBpmqWVhDZ2dpSSdYdEom+BYJmAV2+fqIiKm15+nH6Ke4qMZqPFfB1rj4FyZ4mumXpxhYKEh2qqZ4qWp5B9dYWDkoezbot5gJKPjnWOg2fphoaOnWNsVKubnoBfW4mmgYJNbF5ijWhmk6SYpZeMY36OV3xcdp+PuXGLpmeFfkWVXoqag2KSe2xmNJYSUnGljWaIo4J6ZYOdi3WpdnOdlgGWdHthcFmcfY+mhn10kY+croGGlY2bmYaKdpxvcVN5YZOBkaikZ4g7moGbrY+Tl5h1fnaRYVWJiarFdbSNd3mNjX9yhZBepI6LqHhmdHOVl5uZPH2LaJKHhaNPkF6HooNea4Rxf4VbZ4afeqmfmopiX6FliU+ChXt4WquEe2WKhkBygXBtiI9YaZN5g5qAsG6Am5HOs4SIf4VulWmPeUQ7eYlXfXSZtpR3loJ8X26Wlq1rgz+UiHyDin5MblaCh7F1b1djgomKb3qrXWO8fZx0jnWNjZCEaKaLZYJGY2xgZVudZHlwXWlpiZ+Pk6acY61ZcohukXhHVFOfa3tvfHhfmmhkboiZl5GJnpxdpJ9htGV4gImFiYOjbWCXhIGyhWNckFh9hauicpCwa3yAUJ+SbHeCio97VIh+eFuot419QGiWWInBi4xZaVpSZXKEpZdwZ7NvqHJaf09kTIGPi3FvpE2uaZx/ljZfnneFqoh6c219fV5WhIB8iaVoYKWBg1SJh0V7nmZ5h2eZZ45Val5ETGRWXn+ErJyDo5mDa0uLqoSioll0i2ORYJ+FkIuNZmmPZZ6ZXHJxr5FRuqVMe0R4WmB2hoajc1mRhoKchWt4hZB/ml1UkmZzjVJng1Relrafml+UfmaNoI5LU5SIn5KqMZxtnqCWtlovi29jbIallKS2iGGGVYaAnWk+hnedckhYnYSHbk1/fIBgfH9bokmMp4ammJunfqNgkW+kXZ2WYbAwXZBBgZiueJRRhpSxf250LG2im3mwjpCUx62lmWZ7T4F4bXKSXVxSZGFPlI6rfKOckVuAp5KnY7lzcniPr4+YhpFtsXl6fqCLgnqGcI+7w42nmoSQfquzl4yYamttbIU1SVZseTt8Zmler3SGppaAaodfaDeurYh+Y5dQd2Z5ZaZVpmyTkZ9Kd3anT4yDPGuJWaGUZXRvlYd9lH6Ib1CFWIpObnGyYVZ0eKyJsKW5aJpxuVp8pkxlfGWPXoWgV3pOg3WpdlqFaJVXh3SNgJlZWpOAgJ6ZmWe6c3JzkoaTXZBstbWPm7JBanlpabM8Y3tikKuTmsZxRn6MZHBnfYSngXlUb2Nzjnydo4NghnBnZ2uFlm2dYpx3XG1zYX13h3h7Y2WQbXhhql21WlpiXZZ8gZJQY4aJhWp8b3RgZV2cj1dpfWV3YZdweG2Wc1mfiGdLh3dgrJGBh5V9dHJtaHBxd4eNZXFnLmdegKWUb6JIlJ2Db5aahV17U2KvpKpWgYKZgF91gn1IY3l7eIuVgpKvT5ugS26ftcJvf4mTX4+knod4fVlukMGSfaxjdU9/gJ9ja313kIF8Mn99YH2WWl5kbIeYYXN3snaSbJaVjZiegppWiFpubmxlYo5thI+JimWbR2qTZYGIsXJ4bppGb5l6jZ+nmn1eta1dkcqKeH6Ra5KSh4h+XlJ8jZ6NYJeIa4N/j4V8aWSAkYp5vJlqbJelhLBgb5ptm512Y19jhV3BipVXbJdoe5FjmmOEe2SLsIN5i35rbHdtnWtMvn1if4tsm4GLapSGKqFpf3GNqpyJmJ6No3eAhYKVd4N2kXaPVnlyuniIdptvjVKHfF1ybcmaiHdbV3g6p4qZc5V7k3S1cXWXamRjfW9yenp7j2ZufHR1fU55f5+zW4R7hpuTXV6agod8ZYt8mnVqqoKXhHtyapFronF2ig==
fusion.1.own.q.bias 40 0.00215837 oFN1wmG2ubCEhP9d+oE4PWmGuXmWaG3VlO2xe5YfqBrLn54R5irUwg==
fusion.1.own.k.weight 40x40 0.00408902 mbCSllpXdrZHknVNsY5OdFuJd6ufZXKod5CKtqmgboJ8brh3VFyHnG+gu4mguqBupXFriltkYWi4YnZxsX5YmVN+fJVddLVmq4hndX54gHKAU495dnmVerBwoa5QRZlswXtshGiEZKeFln5+aIdrPKtniIuZiGxNdZ97qH6AX41HkZuCbYOBgIWWmraCcs13lXyHkoxeUpNicXZbbmxmnG6aj4qYjp1/zl6blINPmIqKWIRqnothdnCHen1boIyGiIJhasPAnFaCT2yOfVR+iHeNYF5ywZSFZal0s5GWlVR5hZVcq36DYpOInZdtRninZouklZ2ioIWPaWOaaXZlkoqsg0+ElliidaKvco9qjouJlZ98goR2dmRdhp2xmGp8TI59oI+tZLqQgqaPeLKEmEujuUSDWZtkfYJ2epGLeGWibXyCUEKJizNmgXZwsWhgYpGdenKJhXWFdEdJa3NgbY6Zn5yVUGWJj5xsXqN9hYNtX6tffoGLbXNpZ6WEMXBpt391do28fIpyXGZITY6Aj3Whp5x6gDx3tH+QXMRjj5CChXaGgmeJin91XIqcZmJncXtrjX1QoISYhqRubX+ai3e9apG0fYCPsZJ+c7OYjKK5daaIkVKanm6xZpcIipCmTmZQm3FEb6s/kG9InIZ/sHB4oXKTwXVidpFyf3Z5dIqwp5tlhop6i0WJb5GDjFR3UpCAepNpkG+PhqJseGCAjk9xUoFvcmtnrpeTZa9uY6yTWHBhbZiwjayjgoB8fI5drLVZgWV+h5ieVnmSXpt9dnWabH9rZ1p0YWOCcaOnqo+kpXuiW4iIo7qcYWFWkIhzu1GIyHODZqOewYZzdXmbbF6KRnhNkJtxkLGwcGiIq3OemGGxgnS3fMh5pHhsg12DU42QcIx9YGl6hVGS0H6JbW+VjHqOjVF4u3KKqF1TZGqAqZdfcJRwnpJFjW5VeYePjnSKq3NXbZ5ReGtWjKaNq46vfZVohmJ4qHhza6V/ZYHDsHGLr46agLJhnmumeqNUt21uoEyKYE6ueHFqnpyDdoVMiIVtnKWNYZyLe2i6nIiZhkN+qHlSjqxxaW+yXYeCPFR8YGJbnoaoW6lupFJ2qV+kfYmOpWSLlaKikGyPf3iIxFdWok9hXZvQaW5zmE+DeqttcoxsnWKASpaZuG6WZZZznmRceYllelYBVJ1vbq9kklljqJCKoHdaH8WRXZWnTK53c0dRq3hVc4C/Y5ijdkyGiFZ7mmS7bGybk4eVmpWUjHCCuI5hjaxgp7BjWnptpJKGma6CVHeMWJB5kF+BIGZsnI90hHiFUV8urHpTZlJVjnhamm5vaG2ZcIqHXFWOo7d+YKx6j5FunqpQim6SkFJxgnHDlalsWWWUhn6FfKtagVmJWWdvomidbFFnbXDAXaqBfZWEm6eXjnezp4yIuleMg3mvwnyjkHVmpbpucKZ9epOImp+Sm62FgmtgarV8c3mudLSKpZeYYXuhXVSRnmVunqZshMGnTmufgJ6VXrK1tYpVWcF6kYWhi4WNdoije7dhhJKAcWOCnaxQdIWjnYJUZ6FzjXx4dmSbj7KbXn2Md3dTVJCLa4+znWmhlJR2gpicdoachqZzbVZqoZ9om2GSkV6QnzuTdpNdlZFvm5RtjYyftKGSlL2TrWZymp9wjaF4bkRQin6kmZOXjYyEhJGAXJJxlJx4e3OPmKCkolyGXqCjSXSNdnxVkW97tGV6QDp/dpJlel6Ljl6biol+faKVn6Kelp55YT1vd3prZXVvw2l2d5SclrKRjH1nhIefkKFynnSga4WKlnWEiKVskbFrf4BCdIZmWZOLYIKGxIybiZmKrXZydpirg0uMgHZQiS+blFNpX1aUfq9mlI6nlleGkHRTnmaOjJSUhIqYWZSkXouQeJdsXnhjY1B/j4J+bVNehHeHgaGgeztgiZ+DhHu0p3B0mnx9aIJbe49eXp9vc4mobFlshVeBcJFjjIxVelh4i2uDS5OFZZpnXq50kF6FSI+NfJF+bnyLm26Xm1Z4jm96f212iG5Re0iOpnyAgYmsrGxdondkpmiHr3hSYpR9s4OSlaCUQmxemFl3XJCPuJhqgJBybI1/lpuBlqdnkYBkRY1ge3B1bZC+fGyWhg==
fusion.1.own.k.bias 40 0.00121479 pSejCBV+wS6gSMO3C3oZbVCr6HSV83ymemsltRP/p5Ap9ZAo8o7ktA==
fusion.1.own.v.weight 40x40 0.00245389 r9GnoDpwk5NbMjuVrnagZIChikqmbmpttz2FqVSpaFlyVqGfbXZLnGCka4hGbm25vGGpdYG1azp2UJJlTXJNe7dSeXKpvlO+Wpx2RlVIUapLtWxlhJBSSoSFo6WacKy/m46Zla+ra39Ah6qbVI6OiouZYZ14Zm6FXqsymEpcP2yLo2WLp1x0UUnPbKqWe4dDmr+ShXVLWrqeU9CyST2dvbJRkKJOoy+GZ3ZZWbtnmpWSVbRmrYTcUaO5fVd8iDW7p5uqeUBuoJ+uvl2Uf31XpZueYIZrXUJbwIOmamuosEuDgrvMmU6PaFOzdZR1ZLeMpDbSn5yLV0KgVE+HSK96vrROZpdyVGhda3VbmGxBRaPZnq+4kF+TTpN9aaJsvp9ybpRYp3A9sm6EcJM/VbJxZYOeWFKwVlB/RlKKV6ZMW1/Ecah3m3ySO4+2fYWnonVbQ05qd62ehbh3mYx4gFlarXmDSno1gmJtejlleMqfuWRuaFXMpmIij1JFykyUX4infl5elVJZuze0sitpW72UX7CJu3yCaaCnmnR0mbZTJ0pkY52brYJU2r6EWoxSkbJWpoNGeqZSh2mbZllghZ5iZ2tZcaSYqbeWb16twmRWxl1ueqplu06JwLmKjmNwqTvVjqRkn6SDnzSnKEplkmcboYZHVVB+l0SkZ56deW5wVkdhvUe4T4GpRbG5fnGgkIZZT1mWqKN0mE5JUJlmvaVtmJNYQlONxJtzXZSKe2dklZ9mgoVqUV+FlplSom5gfJRpXLQbr3FPnLeEg4i6lrZWWJJojLadgJqQtDS6YJZSj6pefZSJXY67VJiFmXyQxVFfQ1lmcFe2j6pUVIWBblira6rUN4aSqcKsRzlNQKZNrUd0UjBJYlxux8tAg4qjl4+EjES0dnqjqItXOHe0Yk9/eFqjtYG6sLCWo7bIqlFqnS5PemCemmdjx31jrqRukWmHTYFQe1iEXUaFZGN1dI+exT58aqR8qIxBT3JlT18/RKC1fNCKtnOOVkfNn1Gop4KQZXDJZoKapKiLZ2VxqU56P2aRw15xnlx+L4yvekVhk06TmXNRmWmsinw6ToGTnrmqtrcCYFJu0ZqfW2F3tcK5Uo11c2dwVZWila1Jg3SC1Wx5l4uxqFVtU5qjMXaMnK/huXyuWWnXomqqmX2Xx8GSL6CxvlR9XXyOt42raUiDY1aSSC5llXM5qJujoGWV16Z4sax/frdRqKaGinuJT3ZhVVW3eaRoRaFYcy+oiHXFLKyaulUwdme3jItwf4abh3aOl9p7l3hUw6Rvaqlvfn+AfIGqZIa8LraXppurhn+oqVF7Xz9liYyie10/eaKfu1FcUIxb50JWL5SNLKtsTN+Dm5CUY2u9FGfGlK/AujBto1uXR0qSfy9Yh7eIn1+HWUugP1HUpIGTVYtFqGC2cTNfknamx8SrZJVdkQa0poexnWRYS7nMOH5oR51ri35vgldRRGOof5vHaIhkdINpXI9mblf/m3l5sm9ww4ZmfbJDVmthkUROZ32Ze8+oUdOJq8tNaqZDRJK9h0hggX52PtOJI76rZ8Zkh2eVlp5UbmV3jcWxVVyMbIm6JmpNTaDNVksjfoytuXeEfnhxrVahmVCGi31taZiQd6hRn8OAk1tTom1JSJeBc4xZa5J7eEqebWNQrbSGpoi6gkyzWlpGUFlyfLNaXoW3wbZnY3g1SbKvholme3One4aHrrFCqJxRgVI8cFsvdquZPYO1WoqjbXyfhs9yNVpPT59ZOXBds1VzlLbEW2RYdGpjYbFpdGSmkVmfV4OrpWG0jE58qSlNloZlYLdmr4iXVmBIbDJiVkFJrJZzSoFwXWyVsWiYvLqpwLRRZYB6UpVwf3o+iV9tzoR5U5WrrGmGgX+Fn4acIUynYaGEqkZZRoKrm4dmrU+dcKKmZVqTn1iOyXB1O0OdrZV9t6yufbmfsbRqV4S8X2+YfKlqlD67aMJWS6GsU6yBg6MzxnZdv6WVox1wf3yvYn9PbtFytJR0wbCkp2wvxKmnbkyuuUForJ1rjlZ+cYuVg7C0Y8e7cIWrgD5vimNPhEmjkG62gl12W2zQaoJoh56IoVKQdLWjpVhPVGVkuJu6h1aAdoVdaY/FqWq2pz6qja2qQA==
fusion.1.own.v.bias 40 0.00135908 WUUzUv6vulrgvhRdN2NQzRjytmh9AThcLsDLZjxWupiiZSI4W6b9vQ==
fusion.1.own.o.weight 40x40 0.00239487 Xm+KNHo+vYdJZmejuaa2oSZ2dnVSnXB0l3WElYt1aUaeeoasa5ybZT0pXJBBplvBaptAYZKWl4pMZMOXb5Bzz1nAZFVtcaRvilqTV41goHSriGhmcnhcXZp7K4hHk16UZ4RnyarEydp/fjS7u5yDhFCAXZmhYG+jt315gICCeI9QgVmbqXVsfr9mlE94qHRlrypJubpt08qSbXlqvZiCo5NMoCwwpFZ+RW60mlt9xqPISXhafJt8p+s6THvJmWGZemp4i7eMTHB/g7ejfbdxUYuCkGOVYXaPVGlaVmmvZ2y2j5xPolRzT5Gxgq1zq1Fc0bx1qLaVVD+JgIa6mHKJcHCrk3dkeo+zIqjJb0oprqd+VEW4SEWGeah8qHlYblyofarDadRKaX9pTnWZuJu8eY5FjHvRwY9nw59ckKCoQbiNOk2ZaZIrbJOgTXqjVZJSupBohEaiVWeT2G9Tk7GhNJ6ekHSheFd1fT9jPjJcpGFPaZR1wKVzeb5UcVt1rZc4q3opy1VaoK9dhZxHpa+aXY1mi2qvooF+RHtbe6yNUVVPg3eyxo5vao5ISXBvXa9VflihhpVpgmB1r53Lu42QsVeOjbJmT3BbgFJjfFZGY4FFgalfWoSQLp6CXHNmZd1CQ69aekVSfoC5x6+XhpahYnuKhD+Eq5+WvUijgYSkL2S3kJ2Zh9mXqoqZYI7DgT2JY1Zpn7qQuLirUJWpv3eycMqBelRinYHCvsRbmpCjLag0hkirqmlze2mtbKCEUodYNHJaRj1JmmNKtHzAUVBrTbCHUl6BT6VXiphrpG1grXlbVXBOWoaviKKeToa2S1Nic2R6TKhFWm+bo16og5qjllqFhMBonnSyOFeIlKB+nnVwdbVuRlxzb1KTol2Po20sgGdoeLeRpUU4bIpKg2CTk1OchY+XemJMs4iIlrZ3lE+BvrdqmpirYI+NiHxwVHqdmlmTpHqJNXhAnmZCmHS4YM5YmXWYw6xiykhKXryap5fNrG+HnGWDasLKbXBpfKSwtFipwVt9Uq6sfmigtIWepVQ/UUund5RyjliZ2GJmVGdwo6Y0kK+5dJG8Ko54TTtPZcNfyEiDUmVKdq2+NFFLXYuQpbOQYK1QT36QjFG1ZkpcPM5suJ2QR59VfZym4JV4r2V3VMymbX7GtlVjgr1Ad3W+uFpiTWKxhVLCSEqWeD+LYJhyt4tVsYKrNKbP3lFeyISRhr6yS5B4qXFxWk5qel1QbK6WYnyVk2VdVWQ4X4ZKZ4uNhHmfmkyzmZO+eMxqiG1hm39iek6mWoGLrXwWbiCs4ztSGXNKRKPAc3QBkWK0lHR5nDivVn5tRkmSUWVlWGgxZyqWcVmve418PHOzk76JX4CPoqSuk65Vyjpsv5i9oE9riqxQUEJ3mi3PaINkWXFoqj+TgVKYpbtISkyiZaqNmlpec47JsZRsr1SNYbFUeq5eq7I+bs2WS1/JdpZlyD5TROCEmIBytYp9jK1oxNmKcnNto1Crh496iolqT0nGUqdiYb95jL6KWJjD2H5Ll1FstavkWcRYPY5JlGG1ga2wSJFJY56ae7uWn1BVtZBowJnHkJRQaZ9lc5FEJ2pTW2G6LURgqciG2CbXckyeuqazlqNqiZKjcoxva3F0ijWSM0iysi1+nMvMa16apKuMcYCAS7p0foDLgUaFeIGAW8R2UmJ9Q520frySRKzAbmqrdrGZy256k5FMYnRPTG1eZJgzbkW9k4tuiWrFZ7F4UXh0mmqyxJ2ieJ1Rj6pltoRlVlWyL3uQjHtRW2eUdKRqQVZPjGtfx2OjpKm7Y2dAqom3jj5EpGtKSGycokyDa5eyRn6NbIphcsVXZTmxJLh5kF68dmePh12CmI1qhbmSYmW1XM44Z1akdcN7gInYioq6YWiXl+ttpqCTbMBGWF5BWWXNiZmqrYTbnhuZsXyhhTTZhL5SK2V6FdFrijg9j2k5TUOolEqPRV+bgXJndGO8nD2CgXt4RIlbz+KSgjVieozpZHCqX70tgl9eoa+ZqJaGaYN/b4+zoV5haUJLaXBXs5V/YZWkksN7j1JEWo6YuJy6WqWSZVCdWYOKPU+LZKXAg8Y3o4RfnnxnWkhhWayhdE9ri1OkxGGiUYFKQXNAUw==
fusion.1.own.o.bias 40 0.0013435 8HkhzdLMvStzZ2abx5RhmUMBU1lKwS0lKzRXHGD2jA6dntY2hOVPYw==
fusion.1.n2.weight 40 0.0107724 4dXm6tbYzeLK4erl793/w+bf/vf63+Hw5+jX2Ofj2+Pd7Nzh3ur54A==
fusion.1.n2.bias 40 0.000722095 lINt6q980ziXnZyHhm6haHBGoRw7pBWKAZZUFGOnvnzLoxtyWE56gw==
fusion.1.read.q.weight 40x40 0.00375137 ip+KbaKhdq6chIeOmqR1j3SiiZpAhmRcaJGpkUxKkJt+o6ukgYlnY454mIiRlJNdcHVlSpx0k1yuUqKFp3KNfUZhn4LFlG2dm1iJOm2MfXWPiVqTnmyMbE5rYIKEaH9UqGOIpKKUpYtwan6JjZl6flyOfFpJu2F5jal6cGWOeGlqoX53TpWgmpGIm5OBomWbjadik6WVlVNzfItQinKPgn9iuIaehXqdqoJbkLB6imSUbX52ZW+aSZOMoH5iY3+scmWEkmVjkGGtgG2rh2l0oXuHRaS2g02HjERPzqFlildZbZZupJB2bXOJeJheiWWSm5tijo9xl5Bqe5xUWYmsaI6UcZRqU5a8bGdpjWKHmY2YiohoonVTbXlebaifUHd2mqCCSpxYla9Zi59YTVZcW46RqVFNpZl/fqqhfmZYlIV4k2aSll2YopiIfJmTl16Oao2Lgk1DcKSvj3qIL2x6W4S0lJebX017WVRWdm6OjaFcjrZ9OUqsqU2avGJydLBzen1LjIR6YF93kV91nWmllXeUoYGWo5SLKIOyiY5jb5pLlnpre3OYmY1vgW9sXYJ4nVuKi5lGgHRqlWB8Smppbr99ZI53WGIrf2+VkX5zeWptkICJmJRteJaVelBxiahslH59a3ainWQzXp5miWZ6wXFamHOZq6J/fYWcYX+aplhwhJ16oHJscHaPjnaRmGpkJbaVc2tte9lzjHOfhqKeqpOElpJxYKhwhHB6r6VuYpd2k65ue4l2jEF8e3BweZiYWZGJjnyGi3F9h2N7hoNzdo6Tkp6PcYGJf3S+p2pmXmFEhLWNYXNylWGakWCXbmx4d2+wn6J8k59adWmcpJ6QmFV+VYKOf4lu13yBboeKiAGfgZuHZ3KlcJ6njWiGkFmEn2ydZ3V2iZBliYdvbop6jhifhG5agFb2mJx2lINqYoh1fZKcan2AVopjbnmDfnVmknS2il6eg2g4n7VWnZ1vzH1ljmRccXJnlXN8gHOPbH+Sa6xjiGGieGuNio5pV3WJObGsdImNkoNUdZpWWnJ8gXJlinh6aZhbnGqatJGRd5yTb41ag1JyhKRfj6FShrhvcG59dZ9kiIOYkoCNf3GDW3hSgIWAj69zdHyNbKhojbZYpqR4X2yYiG+JopteiI6kTn2SiHGMXJ5ziH2fYWadV5engaKXaJljgI6gc4R5g5JZo5VjPqeDvIqgp0NxnWysrLJ8r2iacH6WhVphiIJxd4+1YXeLjXWLgZ2Yj4+JhJh8nKNtRGl5YXSIhZedjZVdbWtSeaSajrpOl3l8aXCAhn6my4ZdpYpxe3qIX5mIlIqYloGPdpqVXWRgWLt4nHeCoZqPUr6eXnB1UJxDVFw/anZkbXVoXmWhkaCRaXR+fZN6bXard5KkY3aXmJOXYFOMm2Wkel+CYJh7ilV3no5XZHWHloOLhnehYYeVnqNUf46KZIpyjVimfaeNdq6FoZhth4t0npN3n4SPqmKba6h1lYCRO218eHaaX22fQ1tRb7pjcJaocWhXrWJ/XH5gh2aco45zl21cW6mPpYqohqWXcdR5kUvBgFOrcW5nipiPjIVQd45snY5Zep2Ai3d3X0VofphqiGdfbnp3e5p8hmJQhXxsV5RxZ2aVsU1aen6lnJiAkmWTi6iKiXeWqGpzf3OSdHxpuJ2ob2x0kV2Ibo+4fKGmnX58d4FQZXiAv32fsl6hfXdZjXl+c4BUiKlbko6blJh8eJCimHGEg3t7joBqW0+OiVJyrZd2b5ODgWR1nleNq9NTa591sEalnmxKYVuvj4GYkJl1io15do5ykYFEcGVdkXyJi1+kV2F2mpeEgZWFmlyRr2+MRYNqYp2uVYNUelxpmXJzr2J8q4Smr4eUjJaWUaaKf3h3cX2Jc2lYZGKWY5ubq69ok46CmIhmkJVchJ+IfK2WhYJXg1OdcItkW59cZHG3ZopQgmZ+l2SOfZN3Y2mQhqqtdImWu3+NdKSjobBZfX+IkZ1eg1WEh36Shm6tXWuJbV5Jk1OrjpCIYV+sX6mEiGRdb7GmdcN7p1dZnl5lV2qJZV2gY2OCZYuIkXxDsYO3lnBcpXtejYxhnXp2fZeSmJB5lm1Rf6d/dZqiTkV4bq+6dWpcoZRLgKR/hQ==
fusion.1.read.q.bias 40 0.00125781 KO59fQFYxlnZKL8v2RCsndlMl0GlvEerpkNz2LBxa8N7unEgLnm3oQ==
fusion.1.read.k.weight 40x40 0.00245858 nZNMhVtCraTAjHjKYIyvY6mWm6tmezyGUn5TxJCFm0R7NI5Yy+J1sqaBxpWddBJwCH6XuG+pcSuBooJta3FKqKJalo2HZD+qfLJ1hadOv6GfobiePL+Vezu9Wb2u2y2mqFu1TIt1ZJ2INKx+YFhZoIJ7br/de5qUfFqzin1LUWFw2mF/cHWXmUB0ZrJTI8VlgnKdl8Bttom947SMY2eFPWtqg01yUKW8lHBokmGE1o/TaXQ+bsGWiWfOSLKVqTKOVUesaoWMh3q4yUtPosEi1XedmY/XepOtwNo4noeHlaxiJWmlmWuFoHBRlXmjcXA5bUius5ukvYVijJiyx2WfbIczd1B8XIl5dkdbvq2uwKh/t5/BT1GYiUKNZ7zEfXg7j4aemoQ3wnxSfnt3UIpjoGDbgYCwuo1sUV19UiqreL16OXnBfnXJs+QZcrhIgUOBnICZWIy7XVU/ZTq6dsZTVmGYl6twoVSxbKmmnnkywiVTwGdJla2MhVMZR5JdoGNsoZG+ZJ2chaBI2KSTQ4PGelI1gmdJKGRMjlhlb6qHgGiUlk1fs6JOn1NTWHOsc5RKeYmbg2KxhG5fTXFxjpthf4GMZ2NAumtbYJzjUD5gd2Z2vHl4Wbxakbd7dZW0IpatoomNdH6ohWOIbWSAknGLy71Ses/Fn1xQZZRxUma1nFs2WJZ4iqQ5U2GhcG0kPcWkqE6Fwb+Qo5XHTx2+xnxR2ESmVI2ZZrATf4GfVG21X39OlLVoRnxon3Obi8SAaJl8j2yYkbS/qLyRcqVzsGHBQnu+pHROfqqeh5spWLhqt3B+bGlvvKZmuKahhKSAvH6KYFV3ubeGnow3lrdzsoSYUUNqumSUnSJoLcWHGY2qdThnuLd3ejt5il3ZxUuPalz/f8mzgbVwrJFrm0iwRYO+6r5ybbW1K1R2jomBz3ubfbOPQjZZopyKKmugVVI8eGFNm7ZQdaNTq1idN1XIi3mWxWOdRKNgmYqGw3ROZHBWqUxrqLyIvYg2Lj2qj4p1fHKeiy2GxcRWVmyGN2mBrbtBoHSffmaYjD5wkFJrXZGLhF+aUKFUcUu4jV9wu4+ge5K8w2BXJHx8kqahelV7s6OeUZdMqYCNR5t5lGiodqOommOukVWaiIiOmVNXSLCVfi1ANT5QtVzGkUqec6ZyZHZ8Xpqf466Ck1a4YZ8NR7OBbmiIW22EmZNoW2tOnrWk1Iqby8RLZjRLpsFPRUhpkbNpuItsS2FffKFsO06HvneDyIZngmyhaLyUZHhlfXBKRGaPn397o6VjU5WsvEG9XbU7mlJrbppexmlCaVqKi15wrmK9lGpjqoRiTjK4bHChkplUTn0+ZW+UZSYylZdxWY1BiiiRu6Zej0l+x0y0Lk5jg4pkv4akTUJnhZhDZ6SqwaueWXG8XRpftGRaU2OFfky9rYKDmXSubkyIcGZwuLSmjF5vWrGWq5OJo29HbZRgompIn19pTaR3gl+KTZuLjZxCd0Z9e9CCXY0+GsklvKe1bZoWlo9mcmwslZ1MRIAwmo+idNd0a65lcol0lEV+eGh3TnG0Om9rqrY9grS62XOYNFqhd5iUXmtCcr+Ff4hqxX6wUcOBbWKGsGafnkt9W2+cbspZXY+WrVG1ZajDrppkcoNsUZaTkodroJCQhmV0b5ZgN89NQL5rp4BIgJNrMnopeThZcVKTx8Nxk8F7kW29pa5asG1pTWeFWK6iO0uDkFKfhoiI0MGmc1qHoq64jKtat6KsaqGaUnhoWjxseG9WvJyfhM6xbqB4XFF3eFiGr7/NWcFEb3ZhQ4x7mU2XXVSCT0SEc6U7iWWMg8NcYbCCY6dhpnaAWV9mQC9Dnoa0cKjHjntZQ6GFrrSHqZu3soJqx7yAqVCeR3RXsplTVZNiRGt3jJeAWEK4p5lZq1RHknaPg2Vjp0RpUqVARyRWQr9ClWytuXVVglJ2NDixrJVsuVLOhpg+P7h0YFNwWbqiRlJ+P0qdpcaKdX2rP7WBTG89U4N8OkNpj8qCkL81oJlZrchgzbbBjI1QhUpqolqppKiVg3GmiY5lEjVPkCaQpl+VV2FvsTaXjUrArKZ/R6GMVWOuq4hqXG17abKqPqu/qtZfb3ijjEVOp5eRTnysd0hmXQ==
fusion.1.read.k.bias 40 0.00117085 aDNsvBkMsvf+oxOVkrP//5KTub5McGA/0oQm8uXQWYyTKhvzxvsmLg==
fusion.1.read.v.weight 40x40 0.00192665 vWc/kmWvRtBDRGSNY4jBQ3h0WJ+8xYaRenSdwLA1ccOFG0JyQ2ykj4OTemNuOn6mpXXLpVlEUay2LE6OdaKvvzTJVruD2HhSnU9zh6KEZHd8OnXHhznFhmZuZTlro5g0mWhcS7F1drpqhbmqSobBo3OZqbqvnX9tdoI5WrCpx2+PjUmVucJ1jVNxbD1URaNiosSecMJUsMZjbH2+iqA+Yc+PWUKYyZRFpM+NtD+0dm1XaNgBlndml056nZ08ktbOn4NQo1pNt2G6q3pJRpuSwXKZt7t9j0qmNqCu0kZcfbGkraNZS4iClI7aL6Q5wXFWoaWQv8FOlYw0fGZtmYdHd8DJkItSVKDFWmjNbYR6cM+VLoCrhDRFzF0/qldle2Unpt2dWVpGhnyBnVtCpcfNY61WXl9oynh3yWNXrGp7bUPIcno1kD52cm6ErW01i26YYU44Y1B3v4hnPLywe020dyRpQW3UiEyLYaPUuqo3cEm/VoN43C2lp8BqYreE35FzmHVNhbBfqWmD08y4RrvEuFdsuDlao0G8gIS+SjmehYKowWyWcotQbJpwqJ/RwmrNNYZZsjyblWswkjVAsI6gTW+FUZmgfLpGZpAzpbika5lxvE2UqGVkhn6aOUppSzJ2f8auT+ddY5RffbiUzUY+hEW5colzZk0srI9kaEVUNve8RLtmtRJYe5a8wISgcm+FTH9VSlJKhIdUT3+le8LMe866sW2NSq58Q0+N0ooqNr6ZjoaFTnIetZ2jWHKphUdJo4GKzE1UMZOyclVcpBafspV7XXmGXFDBX62NbmC+hSyYtcHJNLB3lkdoc3jFp1xBs7KiOVKhl3aqpj5QhVqfQaBWVV69lpZ4Us90NFK9t65KoECdRNm2VsimfJ1tqJBMan2hZHR3faSpSo5Pmbo+kGNMOEyRf5A3gDqFOok4YnptVWi4bHWxYl+GpnM/M2ywnbdOWEFBbYugF57KhjRZTsBjUIyheYeARlVC0peJlU2Zd1CcN+ONMqySc6kXccuzYDuxpkU1NHHIPYC/t1uSeGd0Lo1vN3xAWGd7oXjQZLSJ2VPBcE2beVuEmphUkUpfQDljnaZKj4JYuZA4jG+qo04xWqSdh1Gshn5Zz7/Hq6BqtmqYTraTLX1HTmyfZ6uHp5TJm5FKjkunglVG1MFnaEo2y6dMU2HY4XI/uWCyWX6UmXmtSZq6PLiUcFqloXdGk7FBsmc8cCh3b4GIiaafnYuRV3ZqeVmmYcTU1D+WWmh/QWK5y7iCc4pUT5O4M11GIHWwnXKxYnG5s0OGrXJ9v0vAgjRuMJd3Yy93aohTcnI9nJaek3xcdbebpjmCtraEvFs9rEE+yoiCl47Ej6CztWxqQ3u3wr5SwVOBOs7FY5CQxlKFV1ywQLqSa1tumsJrf7FI2l7dgah1XUK5oDM5dzxacJvgh6u7XX5PO0qgs2+gvprDc0LvTmNsz+Bhkttnq3hqjj4xhHN+h4XGdFdjjZAyoopsnshZsly0ZHemPI0zTw+4PFKSboNHWUWImEsOk2d3cH/cSrC2j6JBQ7DEk3czenmKQX+GOaZkvUOlgYJ+t1JLNm2Kalpbmr2NjbdsnTWfm6tslJhbp0Suq0y9wy1V14G/QZHEYnqNXpLiSzzLd7yaSzmuYza7THV7npZ8zyhzXofBdMRZarzsfWWEz86FSHletMZWsVuDsmB3MrpIQnqLvJxAPUZgr8tgh09GRUSOhHZfrOiYQlJ4gryWlls0ZUiHWJpgRlbArHB9yj5+TXJ4VlpywbWPxl+StZhjY8WDkmOmgmmTrZe/fkanP12kvFl/v7ZJUKm6VVE/imBIkXeGlo5jipB6Ssu2i2e9enNmuF1OclS0bJJVXJfIprFQgr0fObR5tr1ZJ6mOa5apXm6UiVSTWreRmaE0jTgxb0OmRpNigk0qyEO/0XJhYJ2XzHBmx5FudLvBo7yelbehN7628JhOTjdwxLyLTmFMYYBIusGxdjN4rUd9vZVmp5qQcoeymkJpqV6gdLl/v0ixX769YqJKR1jnv2l9nZyQNlDFJ0x3lz4qH56Sqm5NaarPK3GUi3u1X3Y2h456uIZyWJOwyHOEtHVB1sFt18ONoU5UY6Veb6nP0lu+lquvvA==
fusion.1.read.v.bias 40 0.00112208 F2wjrWNqjbN/gg1sU9Y8zeSFmBdHqDndgm2ZwruLJiIMI/8gf7pbOg==
fusion.1.read.o.weight 40x40 0.00214345 yyB/Q8M1pqQujVmJiG2vd4hrp51TmFhEipl3RnCYmnODl3d9dluQuoKSXqKcV5qOgzvIcGmfYzw2RK9pkZhmaWlOk4hxTUmSsJFwrWSqWWOZhY2sy5XPcUogZESBoH9GkYukV5CdwkhNhUVQW7JHakZgW7o5TkWBY3NbcruV04QfxXFKt6iBfFeHYzzDszpao1SUD65PuYk0Pj9YdJKbZbSyxI92dnJxzbqZYqFJUbFJZYtnYoa5l2hVZrepc6Oxe12vyL6JrX5ZGWCAp2Wsh1qlo7avkGajW69CPZOVZKOhVkymZltCTrRkeHG+TJSDXKl2SoZth36Dskt5XHhqTqJyeIC7kGHGjziEZJxbro9AVa+vjkp2jzJ9SWtAapZ1jXChe4xhnTJ5dqdBUZmGwq2qM49/P6g5QMGqjrhPzqdWqH9PWGykuUdFeY1y01DDuEBHoLemo3+fV6R1VEtBninUtpl3Jn2ynLexTtGitrCqa7WMv8pamnEpWHOIfItmvcy/clqnomwxdVOLt1Z9dWqftm5wh3iYoI6QfI3NO66Ogko5c3JxX1poaoahvMClOrq6pEBwOHpUa7aRwknFgVmBeyWvksigU4lWdmFPaJWjU6S0V1VXq16pScObgKdxsXReY3x3fk9WlzeDekVMU126OVWdYTxZUL91ece4cluukE6hLJw2uquillqySWp0WHWDi1hxiWJnMaHPf4apibaGa6l8NbBuUoyrtKpvb6wyU6Ccb6NZk3e3Vt05Y3NTviqYWWdPbmGRSVJ2kY+RptiPiV9436eJw2Z5cHCApoN/ej2XqzOooKx1X2V7kE1Vr6+6kpGSvap1nnRFdVVwrZG8p0IRc2pSUryJPXhWco+MkNczlDk7rW91WohUqFRQhM9mgk+gYqGabZS4WZpWL5R+p2B+czpUZLidYUOwSlQ2j2c/QDiZf5eWjVyQbpByi45zeMmzxXaxnKxnj6e/rIGLtGlEc853PFJOwpKIUXlsaWFJYL1Okjm/ZXaDrph+hKtTUrmMs0afeqteNnOZkDeidEyGTWxcZ1tJhJOJPYdnULFqkpMxk0TfGB+ds3a4eV6K1ofJWrJyeWqLVmC0pKOns5g+fY6kTJ6lxXugs6K2mbyVkqJHloRWYmRdYWaUtEhvwYBZSMbQpWR3WFB2fU6Qf8Wqh1mVjLRknVSDamSytG6pmGhrXmeZjo5BmI+7q6hA2XZ1MIaEWzWGtLZsc7hLiK1rjFyjqm3BamlgREiIUYrFLz5aS29HSoSabXqcwFaSQz1Rr0atvlRSnpBUnnOqrJejvINKgoKSrmpy0sRqrZ2HlKUym6mMSq7JSlqBXmafVTiaW21wkoKuim92iZxRnbJBl5ujgWWAU4OyhW5qiVysfZhpT6uzc5KynISWmV57eHzBM7B8hVqLnqCegr6kV6VTckJ5o0ubjumLbHlJeVc/ZbeBuqapn7xMR7+jfbNlqL3Pn6hQgFveln44OGtYe0ZcbKiGaLxTVcVgppuDYHBotq45kE2EWVO5rn2fcbdI1mZlj7GzwFWfkKq+g1uLV7GmSZljr3ZYbFxMc5ROV26mq1han1w+na6virKCaZV8ba6VwnRej7uQhV61oZ6TQFFLboGnypZbqnhqkZeAelWZkIhWT2pzkE88h2uFqIt1vYgNtzCVX27Alm84QqVFv7XFgpKBqlVmY4b3/8OWnIB2zKRzkaw/UX5EZjtwOGfavF+ylm9Wop9hWa5oUIBgkVlngVhTj1uztnBru61Bkm+pO6qGiz9m1YCcTWBqu51tZY6Ov2h3t2U8fpGijVJzrXjNg1N7KZlIsjRzNI+lWGJyn4CPiZdiM2TRqct7RWqKq1VlUZtOjnppVlZdkrpDh/CHRHh2i26LOmxcOIlyoczObGyLePaGw1jJmlXej3G3fz1hhp1fT1uYo49+WWWRWUxzWH11jk9+wKS0dmU+o0BlqZ1MsMe3dKEoT3ujcFJdjGReoHukT4uuQKmGpceVdFWkqES5SJeOjX90VX1LmLS+ZWSuZLlSiZGqScavMafWmoK2PWq4fmaOXzguP6aSpJdwjz9OjtRgp1VMrsZVYnF8YJCibIJHoFlrdISoUY2zbERFV4XGZoRMlp+jaw==
fusion.1.read.o.bias 40 0.00131094 +tdycdCmootuOrTix3iuZ5sBOlLS2Tdt78aFYXaqE9bmtZczVa3l2g==
fusion.1.n3.weight 40 0.00893289 8Ovx8+nw6+/18Ozw7+vy+O3y8vjt9eP3/PTs9vDw4ure6PT//fPy5g==
fusion.1.n3.bias 40 0.000468788 NnR93nvewg9Xu3zEqlhfc14dYVCen0uipIMUAamy33pOvT32do2WSA==
fusion.1.think.0.weight 80x40 0.00249597 w2a+671i1lOdq7d5vXp4s5RBfFyGmIg0WmxkzN6XqFmgq9kii1hVgpGsr4OCgGlEcmA4P31CeTG01XhwxWaOWVeqMXiFcp5GqpK0qsFhJcJYdm1bgJo+lLCgeVdYaY+dl2BeomiOZrs+jjZ0cHZ8tIRuNcp6hr9ORcCXiYaLOtJIxU25RVCSS5JyuoV5yqvXSq2ahowyWXyoXya1i8GOb05Otl9Yd5e+w09viUNlpWZddJZKS35aRJySLaWwXbOjjJ5lXIpTRDuaYMNzZkSSwomJkrJQlFZQXqKOOKGjV4ShoH582lpYpJ9XWdVTalhhZX7OTFNzSWt1zaS3THPDIEU7w6Kd54nrMUZRr2C1eZl3Z1t1DjTFV8W4lWSEMm9GdIFvZpdx0m6dobhQsHmtVVxrYGKZZ8hvqFJJn5RnSYWtyb1bVJhwnj3FVJBSaIQ2PldWcKK1j2lrarZOX4tyvJZVaMIkdLZ3cKmmelpYkqNKk4Y8ZK2PiW94kGGBXIV9e3WezVW2tWhTlmlsXo9eTXZ6kIlnanmSroCytJpCY5p7XF1gfZSjmY6wkL+Fa2mZaI1uSXeIsVg/bVitgJCMhpWfRVJXyXSQo2+Qf1xnWWw2PaxTcJxgnbx8eW+RY4mGa4ymtYiqX3KmaFOFhWKvYF2YQmQ+T3uepZmmVXK2wlJwmE9LpV2qfa5No9SugNItylGQYa1aS4O3x19Kq29VY4M9nr5xlJpydHK2R5yXbWK1iIRLdn+pKk+zh4aHl594XGZtgoFLj8NNa3Ubn6lwnXRjm726jqdjkbaJWauWkrOdTnRCi6Gep4iQoWEiZaSrJm6aUK7Lc8SDhShzaFvaimuWk36OIUCzaFdYgj9bp3Z5qWSdPVRXgbvahjekmV11o2Z/xl1HYJx6fG90y2NRjLVhX1FhdGU6hL3HdGWyVoiluBuuk8nBnpVDXsqWV32fU6xqlsXG0l7ho4jMUo6qSY6BmkGTgjp8GqqKYZBrimyipyZpuLDJQNK9m4VvOqWaD4RxjZOMjm0/dneDW6+maKqaQVZgUJdoUI19i6FUmZOvgm+cW4SOgkVeoW2/f52QgG5OpoaDhH+hkqCtuKKgQIi1OGFomY+EyXHs6HS+PHVJjVWC1JMtaHKAO1xeSzIqXoxdk8FzlZ+TiMdSN2imYMNracmjnpQ2tr+to7SYcreNmnQxqca0hU8ZVYaJloA6l5qvJ21ocluIWZGdfkVlnpOcGl2XZnNFeXGodnODp5d2Sa2o731fPc2BVfimPFBLzqrSgUhAos9x43uXgNpXjVBAYzRSi11YVpKOkXyYioJ5l5q2D1ldp66sVcBblIqaQpCmiquchVmQoqFmgriNgXlRgKSMmHxVb2BrkbBLWntaY7Jak3KdmaJ0SUFmpZGkTaN3XmRvXH0tjKqlfIirecJJNpUnk6+il4a6bGiEcGGHibi3tk1UXaWFvZcdzHZdkUhUpmiHpUxmPzxtHWNtn2KHRFtdSKVZVZWJc5FoUkbBhySyU6C4aY1XQ3fRpWRFj4tZhB5WqHuRqJxtc5CCcWl9u15ce8I+lrVHKVJBPEGpooZNv1qmS76DibGeqZ9zb0iTr1qPfWp5U45eVWSPbn3gfJCRTXMyW3NKWXGtlkZLfjtg0FUunG+XRriOqUhMeVWdaJlak86SnctmPcNWjX5uXzphRFWscspLpidcXniyip9UaapzpZFdS2V+aW+Vooe1cLehs1ZwNLdJgsB6gr5SakupaldOdGx3edF3turTq4F1hr5hjJW9rUUtv494ck5LVZlVb2KxdyJLkzJqshSnmLKdSkymuZuiToO1sIumavCumK2rREOKdzCRil2CiX+V5ZCBjauiSoxiaolqh4xYrk1yknlyjZSzrmGkiUhehGxAftNyQJiLgaRIVFBvqNucuezMZYpZ9YeHe5e5FY2Zb26aRzOAWzmajbColE6PcFlyizR1bMSBeELFMFQ2dZFJYmVxZDhXhKxlW197XlVRMl6ohJ5umWN/lKRzUVuWj1pR0IpjyWexQ4h/REmTqWhDZKnOcq1ZPHdhcldbT5NjsKmrtE9kKobHU6B/lVrKx2Kdj66lrJWhL6lcZpFqjqFTpqpBr11xdkpwiZKXZoljoIhQVmOUbX2nS3VYOoVCdzeOwEBXca2LgeVxucupnUV4S3xKlESrcmxIUH2lpoCYZo5YoZs7YayGSYGSnCR9wVlrZ76IrJp+TtLIZZBTgaewVJhZdZ2hU3fWj71kvn9TaIdlcrprZaeE0GosaFOYOamXisN4clpTacmjLVWPo113UbuYaWe3pIebT5qniXg8P3bQZZydVpVv3YZjWS+csLypq3BiCWaLqlpGT4DGybqsnqVoulx7b2BaRNGdjmRkPM63nIGMVG1M1K+LTECyaFJ+km2Zh1DJSm6ZP7JAlM2zdLB0wrcxmWWBhpKRSjFlwIKVYHGwta1xwaKxbHeHiT6XV1uAem2ksMCZZLxdohyZa5G4sYq1eGxOtqrGRsJj1nafRXxdWU+LCK18h0JLiZqew3BdhLKJmytRdpZZodHMy2CSZLN9VWngWVMBYbNMWMthPotlaGtRjaVgbs9nk0m6q21taSBysqXBomV2r2Q1cMjOkka1nZhvrplhooiQjZmInG1aUW9Qmo9VdpCGkWlkeFKcRnyXfYlRYZ5ng6lbdMBTjN51RmRXr5+nlmGNM6B+UXReo4uiUHRNSHubg2lgpU1vGWrDzY+qz8GhgVclYretwW2mgH/vy50WkYBjw1aSxKS3nml1lF+PSjWhdHpGfUR9Xaqvg11xfnCtlGZYeDZeqIe7tp19UH2ij3x+PohUdZKeqaWDoUXGr8eyS3V4gXdMQ1WXpDZbcU1ls3CK1E+fnZOHfJBur4GJXIFyhmWJaneZWzVA1meLbLCZeWRGuaxDVEJ/tG6wZriIeUyUmX1R019f2mcHoEZ9TFaLpop7sHudY6qcnjOb41dwcmFLUofUZZtfxZCAOZKjcmhvY49bQEF0c52Ad7CsP7eBo6BbVK2uZY3EXXZqdmbDoZdeb5WdqjOlrjdpoGaBOL5YoH2ieWK5na1IUJ4wpGKrcnxVomjGmnnCSGW0Ya1aY52JtWKzW6Zkb5Q8slGFm69SQa9fpVW4lWlccbOxjbRGWlVpQopQdlyRbFW7eliUaJOCp3Gtf7J4hct5qjhLqZJzsYR9abuHUri1ea1dYo+ko5qqgaZ0JKmNorSBtoujkIyOqqeFtpJRuaOQpzVgXCmjQISxkS+W3H6ypYCVeYinjiSQwqScsWA9pcxzOzixfl+IgmK6a3iaX5p9p1+inXV7sMKLdFdwv7SscL2yTUm1gqQoqI6UF+NoX69qhYyQmne3YH5CVEyV8sNJuLfqPZi5mjS2iGmuN0CQSXaBZHlRYGdrkXZ/R8W8WKaBdo1jq1FAZFBWVCWvdWqdcsxJVVNBaaJRiLFxg5mIt7J3aoueMF6b0YRlX56hXjZfh6pKlb6QiH+GS5GZrGynSqk/nlRvqYxO13OPQitRdZNbJGOunHyqUm2bkXGPYo2NkEjBkW3aYm+AT2CLy5p3ZWdlyYB3xE57uYyoaWWra456ZYeCUIt9VL9zjC+bioWvfWmDl5+co3LElLZjZF2urZ2BgX+XhKa9ziCwbA97r62iqolxkddylYQ+nsFlOGWCqLNJom+zM66kOjd7ioRfeXDDiLeblW/CRp+wLWjYZjWzxKd4W3Gxe37ta2KMbc9FZmJOe22NQWldh4JWlo9DOoGsuo9pOHnVeKKjnzmBoZ+FqNZyH4lriJJRq3eEUpHBhJ5yaZuUmXCCQ4CjMkFvfMIvUoprWrjLpDCOSY3DkX2ZMcx5hVZIQ42Ta7WiU3SanGGWkSd0XF2hEXQotpKJbYeKNjzgVIVypayDjk7HaoFxMmWzvJKvZDZhxYUromShN3dRvp41vkSmu05ujDenQGKvLqd2RKpfaYGdq5JLiJFxtmJfbKZCgIKpRJO3RaDNOICchYS/TV+yMjp9pJ2B0mrAWaBmqJyBbUiGjXOjBlTyPMItzblnjyKPooNOuEyhtFSLeZTFVpGuaU6wt5Fvt09irHlkto9RQIpThaiMl2h4dYyxldFbYSc/aUmpn3LBqu5NerwyWU5gQZWBMN9/w8eiGXendqPEYGqlkGZrpsFdU3OhsouIwZ8xN3yRtYNzlERMO6drZoVcgDKdK09XOJiBZWJ9cVNhc36TqjRmgEWQnpBXsm5PpGaFc0hawqqrLno=
fusion.1.think.0.bias 80 0.00162399 2CfLqCxftL3joLmsf5lsm3tlJC90HHoqXAFiHkCJxslvPJVeN6OsbC5SXWKUhxhiblKsg2TGgW8mlF9qui0tjymo3ETcTDRBM2mohI6xUTI=
fusion.1.think.2.weight 40x80 0.00342963 /3F+snqM37J+gmJqZIqvhodfm3B8tNOLyJB0hnKKdWOYk9qdbZBkhousbrB5mJuYeKutbYx/lYaXfX1laZ6cq2mWeXuNs3J0YVRyhGWYo6aRqpimdJ+/cKONbmGCrH1xfp2YgZmSp3+HWmuQcXyIXZR4kWiJo3pbgaaIbYqDebGRgnyhn2d9paSIa359XHaxZXCDiJCSV2WajpK1XsaSh69ioKNfXKhpc4dxgn+Ta318k2dZicKDa3x4UHtWdJCBdUx9pDtjjF+dfYCGcZZtgWtwkGyUh5Wab4GbTpq8nYRce2R0V5N/XXGRoaiXa3iaQl92dGSOTnd1gHqRdHGZe5NZb25bRmSXU56LhIqPgphrnW2Ton1qaFmljnaFWntXVmpoUlKAjF6EbH5teW1uUKeJeo5obE1Oa39ebI1ee11MgY1cZJZxcHeEepxofXeRnXgchZh5aZxldXtzmoiej2uZhJWgd36GonOtjH1pl2deh45vept+hpaIfnyGco1Hi3yYmIluekszkF17YT6WfqxYeX50h5tsd22VfopiYWiqZXqLd62dUKKhg4BupJ92mFeQj5xwdl57aGpzraOFf55heWeBk2OFappyX5OYZa6OclSCcpuOg3WOkY+Lknt1s5qCnZWmr4pvYJaVoHh3XYWZsI19jHCqmVp6nY2HllN5cZtmYJRsY5GUY52idGiUeJKYpHiDiZqQhJySbGeKmml+mGaZlmmps1xgtIHEdntwZ19+gW9ehWl4h593lnOzfXFijXJecE98ZZBqZmSCgZSyTYWejYJ2Zl+mdY+DZFtNgpB/mHF9aGeBl5RYW4tnk412bF1neXx9a5NpiDaFeoR/Y5WGg2eWkIOdnZBoaHuVhpqBeIZzflKCmHaTkXqEgXSTb5NrhXSMlIVwpJNtg5h4i5BwjGR+ZZh3kal5lmmqaqFqeHmVg46fpW+AeZB1R42DjI1+U6N1Y5JmfnWaX16Xh6GFZ1ZYbZNoV3B0Z5KGkmRgk2ujeICHfXuJhHdvV4STsY1oW4NdVYJ+jIOJO2lsbmZtcGtbVYFqg4RNk1uAcm6OkomLaH+TmYhlhYN0h36ob5RsZnNqiYWJhYOYd3eGh5qbjYSRdoeBiG9yd4B/k1Rgc4iPjHZ3pWqHlISai21oiXSCfIx4hXlxpI6ZgbFgjoelfrZso2eIeIegcnGjjZOWgK+zj5aTjphxoZyHjHB6hoVmYG52qU2DqXRyiJ6HhmqGhJRzc6qFnqWmYI2FfHZaZnR0rHiEmZuDxWZvSZKNXpZwQ6hqnIOAoISAklafYZ6BaIh4YX9dk4CCiomEj3Z8jaZafo2Qd2dneo1zVVuWjGhoomCBV3t5glhrTnB4lX6QbmdaY4OBgFpNdGlec3x1jlp+eHBvhI2Yn2yda1FpcWNjZ4N0nG2GhFdqe4BxmZFyV2dzbn2Vc3OOeHiClHg+mHl1aXVfcYCYi2tGbXJ+hW2GlHmSh4Vfmy58X1FulHdhi2thmH19XoeQgZSNcGhwjIdwpJqXeJyMYZ1QpWlzlXxjaHWPa2GOpHiVf4iCh32PcW1vdolymZtkholkf4xpcnVvlZiOapNig4GkHHleXn2TEEl5YnKEcUh6f1h1q6iOSmJrYW5UkahhYmdmYzh8nHyWhV5Zk2l0WI1bXG5Db4aPW2xqjot2dpqcQYRqipKMWpd6mqyWW6pthWOmf2p/iYB3fJt0lYyRe3t/fX9sm4J0jU6RaYWOfG5+lmqElX5kYJJ0lJ1gW36YZ6CCfWCWkGRiep+VinVtv3qAi46LaFdwnn+SmZifk6t/bWiFeVKfoGKUb6Sfb6lit2hplqaYZU1anHd8a3iRmneNf3mFcJi7i3Nyn4+oa3OhX510fqiBf3JsfHGOi3F0mnSJe7GNqU+MprJ5cVxlkpyENqaFUIeIQYV5YXV2h3J8bIh9gHCBY4yiOZ1impeGWXZtY2SEmoCepYNns4FWlaxhjoN7g49jZWGEeWJ4dGKVYpGPeaSQSHedgGFtUHNtrVSajJo9lY5mYJCpa4agkWSSj2mRZHV5aGa1ZYuGam6Xlmq5cpSXdFWKq5BnV19npX5KhGtvrGhrjneAm2dflINibJZ9hJWGe2qLfIZjUod0bYRtbWWOj168a59leWpgsn55oYB9iG+MtsBueKKfbHWxiciQiISxfmhuiHqUkJGQgFVybpeSi5KHmqaEmGpPaI+iuoBxr5KbiX1EmmCDk4OBPZeUX4mDMGuDjm6EY2aSg2OCZpeQa0BiaIOSaX6BfXx3jnmNfYWcp3tclFlNmalAmGmTk4ttUnJijXZvdYqYa3ehdZFmZ3NhfKJuLIxblGdBnHFYZW5Sg413hKGUXH6ZhXmMXXo/Xnlve5OFf4qWoI67cmixg2aVgm6mh312iVuNf392fXB2bnCZbH6QgIdqfJh7jXtTeoGKeIFHim5flrCokquKrbGUkXmDkIePYF6ddqaNeYehbLlda3eCcmqRYWFjenKSgWJycXGSfqOFrKCZeYaWf2+KmHVvg5OCcq+CYJeKoZ+klotyoLCKuZyKum93soKSwFqUaqihgnpXm26ByZaJrKZcimaHkmyDgX1tXaR/Y3StZ2ViVluNS4amhn6bc4eJjnKIn5xqe3dmqHiAk1pXdcafl6iDmnSwhnpmlphpcoZ6Zop8YnZ+j4+Yf4pXaZlIbYpddHVnuHWGl6CsnIafcZKjkoikjV2KhWxpiptrbp58hIF9eWWQhY16f5ibonBjVXVkjmw7iDSyUHBSfIGDiINrZ6Omga6dbpdvZpiGenGNgmBhmaSfeaOoe5p/kp1ls3qfbIBqkqd9fp1gmFOIjYmVhHiJf2qUoJagn3CPhn18rZHBinGkfoaWg5OAXYt2Y22RdH5pc2mQzIh2jXeFf1iRcoV+XI5weayLr2uPg4qhcZGNfHl6c2tRW118kXyYemVoe5eAblmQRmijaXaEhKt8TGOcQndhaY5wbaCZbFueZIBneYpki21ta2eIc3dmeLpkj3NwYIyLYXx8dk1ybnhvhIFqb6F2dWp+d6RmXlxciICGfKFja5GPeqyycHuDYml2QXp7foFXeLKmkpeegM15enWEXlqZjTiQaoV2YaqchppwWZZ3jJlWb16lYoGJelh1eFt5dZBgnp56eJRpdH1zk5FubY1eg5ZwZF17dYl0aWZpnZNprpuDon+XmmGZt3OoWox+aXOaUIFiaItfo5aIpJdicYyehoNma6mYkXl8WGptTpKoeFmYiG6ZcpVsgoWIY2GEbW2TnZB1nG91r4R9jUdrto6ikYtmqW9pbWxqY4pynYl7cIaQXYe8iX9WYJ+BgG6bf3Z6lpCLXIyzdKKTdVC2XVpmw55JoYGRl4eUVaV1noOHaWpxda2JlZGGgYptpnqNcXyxjGVmfZ5xkYlbjYlljHqZc32KXnNxeoGCmYaij1Z4f4aBZ4pvg1xUc22CkX+Ma45sln+dc4WJYXaNjWuGcnSLfJlMZo+SZIZvm1iMT3+ajqmPu5WFh3ydiGl3pKyXb5OdbWyXYmmKg56pi2uthIiHoFOVk2xjaYabhouag5lLi4WhdXR2aKWVlU2hb3N0fopriVtzfqOOdIaXaXiedoWLoJhXgYtdmYduc2l8nXZ/iHC1Z4t9k3xvfJ50pnBviWF8j3K/eJB9lHaUjXOvk39ppFl3WaGLgptpQZN0a4OVep5JiWZsnXxYi5pyaJdThVBmYFmCYUaQakmJU2Fce3Rtil1XVVhiYHB8jVGdfaW3hn1xl6aGfouAd4ZZcnqGiGFyaHSDh4BpcHuIaGxQi552V16YZ4WYhXM8bHs/YW5qRYhsoaVRWYeLn5lzaWyIcl1jkY+XilmSbHSNsnaNkX+TbpCSaHuUeq2CZY6SbXdsiZSVjGyRlHmBfoCMiWF5gmSGmZCCbICgkWGIg4Z1lm2mloWHhYufiHi5aZaEl5V2gliUkqKCbnWmpn+yhZVud39wcYtncZ9pe5ZZd6RqhWeCZrScoHaKhp2KppOhpHuEfmGOZZxok3GFeZ24dHW0b61jhqCWhoV5jrKMm4p9moeRektggJ2GbYacl5iTlWpmcmSGmU5ijmLAmG9dbVRznW1LlaOTWMCBjZGneaV5woxnfrKlg6WSnpeUeJ93ka6DlmGEgpaMiGBjhXJykYOWemaSi1h1jH99VJGDZJRweYqBaW9qgYVWppOMgI1kiHFwhKVre41+oXl0nXR3joSWeF9nXm6MYpuBYJ1phJaEWmNrZlk=
fusion.1.think.2.bias 40 0.0011797 Ti2PZkJqxMS8xFV5UqW7W4WoKXc4b0V4YFrdSQGII625iZAXM9bJvg==
pool.q.weight 40x40 0.00332105 O4mWkqyMdIWuSsFdnYV8X29OkHl/j69alJtNQZ1si4BkpXCMrptYWEmhvKlbb6WeppW/bXlVsGFgYWV/3Ji6okO+SmyBgIlfuZCKuJSeaaVAXmcwgIiEdkGmeXJqw4V0VnS1jUh+XLdhVa+OvlYymHagg2vCrJSSeaimV0rGV1WYmqBqmICip5pjTG95vq9dinqbglKAk4aqupGBrpu2cHxzv1+cZ4+Ok32wTV9KZI2jjluakmu5YGSSh3pkm2Zmm16mX66fdJZ4jGilj3F6hEiVeYJwu2pasa58eA8/ObW4cm+tsYpov4x8snKDbnymWba1mFKDnZ6ximdiV4llcHCIU36eqJhfYLN3PWmwgICJg3Bpka9WcG9NcXWIjFVaTHJmbI6YnmJ5mraYe0mScoNrt55+NUSeeHaZgWZ6Xo2QSqtmkqx1cHSTXoGMfI2Uj5eEiV5ll09+laWAd5bDnaSOv456O56XUJGSXow8em53p8WFlbV1XatHi2VklobOn2RVhtM8gad4j1SZk31WcIedpDtykoR7f6KjdlC8ZZO9dbKCYX5qmHeHmnR7SJNgmoiQS2iuSKaxbpOHh2G2kYmsor5Kg2Fzxm98XEqUTWuOS1BFdZmScoGJi06ToJGlcaeCWJmemHdyj1+bZqJum4RqnYZka0e/iluPZoZrqqeXhKxQYKSkd4iNg1eHgbt0baOLpWSNfVmeuGpQV3afaKSckketeGOBRWpqNnd6YHWdbIulYq9frV+ScGyKjXuAn3pgWYGDfm+yYICHYprBdqKikoiHjL2FWIFwbcWHfYyMt52ji4tNf5lbqEZHkoFraZR9R751h7CQSEt5oKldaH1OeJ9eZZGQenl5a4RAZYxWYJJlupBkqJVdbZIvWVquo4eyso9OjWVYml2ffoOGfndWroOmbcZYUnlap5Rit4ptoaa4hqFgVpm6oo1lk5dhcpucR5Jeq3leeoBZmrNZjnKSZqloV7SZjGe3nnR7jVZhsVidkLNsWWybporHf33Im5Z7gWV0f5HMxbdwh09brptFal6ZiW2qMYOXaU+cm79xa1RjP6ldm/ABfCpPStORcKSAmJhqqh9pd6VoJHxecoCa9qGEnW1Ac2RWZMWCUGdBvmfNpslNZo+AaohtW1bHsJNhpHeVj39oix58m6XxyFZvhquGnUuJIIFpj7GqcZVsjY9inV5EcWRiUeaIa2mVm2hmcnG3nLlBe1jOlJ4DZ1F1pbaBN5CXX3SrdY6BWmVToWe3lJZDeZ9nbVFtsJPLb522Vn5su7HjNqmXSI+lenBOTZ2hiqB9np2rUaSvcVZnrXd3o2YhNnNVKNizmkepTdRllnSHR2FsorBOjnMz3XN3QLa5hKCIPaJOdnOY3tI1rahwrIiCkouBsGavlqeYfUOebUanZaOCWYlrulObkoJsVVqRn4WMXXR3orIwVkNHf2dqea9nY3ZtjrFZdECil6CEi3tnV7KGZ1+NnYqVnWmBeqqTq0iRY8xanM2BmniIiq5fq6RTg5STTtNyo56unZ+QmGtnr51liVqNapp7iDyPkHaw3JhPW6WxXDKAT3CWdXV+sJeatI9mRW+qdoO+cUh/rXCbh5mRaJmNqjF8i4RpsVKjoWlipHdgqbO4ZZFwdJBkaJagd02Mr06cZHxlg3qCimxZYmlhfGJxmHCSl2uvemxXsnpjcXZncLy5eHihroaNnaSSm31oc1J6k2aAqHhNpqa8mG1ciWSDu29dY4GIjJxzdoVihY1Qdp0vSnlgbYKccNpucp2VaoM6bpOevEKbh7Nce3NCT549rqWDj2FmebNwpo5qUZ+TY1+Oo7JhhaNolGNvermoYbuAYndqWod1TpaNqHNeUXY0XTN/c5WSbWdGuEZwc2uvUDBSba6yWoFzmEtXdE9rUoKpq4ZdoptanaSAopSXdJmjkjSRlIx1kF6InXCGlYVXTYGfaUJrmpxYSIyEXWdvtU9klXxUn7mxVal4qXFrcVN7YnZreZ5zc0icZnJOf52BWpOUoGBtbm91fKhahUDTlYx/dmmgl1uDl5uFcovBSHvNRHDFsVJ/dY2McNJOgJKOqkl1ZYuod4OFQ5pTpoKXtFxslJd9uEHFi21apY1TksaddEpZkw==
pool.q.bias 40 0.00185408 WyBGUjldic3FZNmdv0qIqIkei4Bu2oZQnP+6kJvPfG9Y0MFqirnRtw==
pool.k.weight 40x40 0.00335063 wXNIllJnnkCrb5h5Ymo7qKNPmVmjlkRMU1hxiKhslm16b18dfYeNVLN/gmpwkYg/iU9wqlFyl3O2ioNBkkVslZlmflFuuKKjep+VTmWlb39zI3rWu3GTgp6Fap6xY7Jzn6d5VVRSXi9daWdhqoNyZH2DuVOJVDaSmbOxdXGkiXeqZpq9XlSrdI94ljV7Qnlnpl2tZYB1cKeqd5lVh3WRY3OJq3Z+mIGHi1RwgGl+maC1kmxvlGFGfkt9VGVlqqWQZV9NMI2RindHNXSpYoRRrWWbXmiCqprEcXlypZi4hIZutZmfh0dmdIxrgJR1dYlvfJefiIBhvkucjJqmXU+ha46NZ4ZdfHO+nnxzU1e4q4mSX4o6arK7intliZV2eoyBcop+aYmTjrptdcCiol+ZjlFwkptzbH19ekupuZhCZKpor49sZ1phspagjJSQo2mNUauVwl+QvcB8umKHZZ9dYn1ofbBtimlqkFVH4qCkdpWEYIKximE8Wrmhm1KwW3BLWnSxdNdoi61mgZF2fWNiZ6SbmWaEUmuhioSYnpeQ3qBny2aUc4CzUMjMYXhna1OMjGVut5tbolaWT4lXf1phd6W9ZG+Id8mLTZJlWG+BoKDVqJqxszeBi19XjrNRLay0XmdmY2NlP3+IhHh9UHigcy+vXKRbsZVl46lkqp99aa2Fa4hYU4CZeT9tfiE9gXZ+VLR8l5m7w7xum69eO4CZpMyagZCUO4psf12Ai4Rqbo2HvJc8a4lnnlJqYWB/ZW2NeXldg3CtOnzHmIGcxat8qmB5q1Byj6iif3F2jJZpXl1tjoiDe4+Cz2q5eklouJaRk4a3hpZKa6KTlKBoq3xwW46FhbeUaGSDe6VxS3F1a1hIX7ytvn+Jm6B4SYFPenmCh718m5BoYYB5b6q9m36eSap8ZpVlUTSAqGtumoZcaGYwOml5kXCVZnOhXlmGi4NZYZdEV1GWdZJ+jHxiOE59pnp6hLxdmY14kGS1q5RednxeWntQV5qHloNuo3hXjFitiqNgeGmx27gyi25RdbVWUuuTXn2ZeYLTXWOzs4RIooNnlIoqV1edbJZez3FjaMiLJ2ibp06bd7k/gGVhjomV1KOHgHGdWYuypY1234FOdYFuUV+VsF9vh9WGTIVbRKM3paqAaGpvlmdceqOteHN7W6Fed6hVX5Owj26OgM1rvrKWsmSNtWbUVcqviYKXWJB7Y4mnlXSeaoSmXXCWVlGPulxKeFiYhv+ymqxEdd1jy3CxeWyXk3Nrb1lxtV9bepdzTnJtgomGjzFsaprIQ4I4W6hXwY84kC+6YGBLYHG8daLMsnRkom14mbBTgpVJo22gRnM0lLWTipCa0CSK1IK1Wsy6eXhnX3dQS3rIjp2WXYnBWFupoaGDP2k6kIOKnmCTl3aITKGPj35iXHikb2p4Z0FpXF6kvqpmr2yBsYepkZeGgIlZjI6UtL6BRnJ3pHwuZ1eFn5c1kYaGerJ1wppmg5VwYU9/c4WMjnxjnrmtx7Z6nUCcq29/NNjBo2xGa4VMaoeFvGlvZnLFYJ+sl6KhpoSUKGqYpJ+aeohza2R2piK0lqVtnUp3W3BRgotxg2CCWkJDkXZ5lK52iZNplXZngYGWtKW5gqOdkJJWc5aJRpNZf2aSjKCUsa6AZ2hRnY2aW6FipGU9fF2TfFuYXqaDdW08pURpsIBlYXKDf6mynF+jjZAzLq17ZXt7m6qEg5tqaHOihmh4Z6CPmpCLrIqYn1F7hqy+oJuFdCyQir15nJ+KPW2JwpVowrSfpUuZX2x5OIKkrLiCe1lYnZhZi1dvl29HQ6SWgFawhXiWiWx0cpF4rm2oaKC6VGaybqBlU2+sT6N4kHZ/h3ejXIu/vJ5UR5FtRYLkimC/xnJdhKWnkWFkZ3iSn2htXWmdm2qujFZ1kWdvnGtYlJeGYoCsWWJ7hntfdnK4nnuHsbR6pqm1h5WKV21bQ6/AoIqUrHFhjJiDZ3BrgVF+WEmqgpllm2p1n2hOgVBpg3KTf55QoIKAxEiZn5m7e11kj4ZjUWR2iiVyfZJ4a1RdgWC7b5xCQbiPUG6PqpJSaE6UW1yqi5aCaICisVFFwIZbuYCWjoGIeIFGdpCQk3JIT1FWjXenmIBFkA==
pool.k.bias 40 0.00101351 CUwSqpWmF6zW/v5VDunfidav53hd5k1qvTH/l8NpZa/noRGEKL4bIg==
pool.v.weight 40x40 0.00289696 akI4aqJzf3CqkFwuYnmU5JmaiEGWgmktk85sZ1tfZY9/dKuivmVRpVt1qppabZZhhIyjoHODWXtac6p6gkt8uqyJc2qIv1mOY2hco5KSkFF7XqB8V6GCgHtSuFeiVjp0ZJ2WoZybdqhqllZzq2pgfJKTYVmObo95jk+PbluiWHOEqpGaomeQtLi0fjtgq4aKjLGpjagtboxrp8FubGtBnnbQXpiHqXStiHtNln1ueVJ6X0RwTrlhkaJyrWmVobFeh4s6oImpiZNXrm6efrmoonCTb5N3p3VEYIufuVdpWKK5bn5FtoqYV3qDh5ZgkcI8nYKLm2mllJCEbEoyWZe7pmuZgp1tYJaSS7Bvv2dfQ5KQlMB6jVZPt1yAbn1vbl+5hGykXGRZSG9bVkOFQH2IvU2iTYqrlZ11qIGac2W3q4NMhTSRWpZaa5Jph0iicW6LfYZ7SXzDeniApJhbUEY/v3aFzGNhSGljZX9dnUKcY6yesZ1Fb2+wrKu3mWeBZHSXU4ikalImgZKRkJWKaUlOoIBChbasi3VbfohxV6Fdc0V5MzetmntwVGuEh4Chq3PKZ1fAUqNaRdmNqlRyio1UkIBvXllTdqdcY5yMmJxCrql2iKqytHaxem6PVJ+AnF6EiY2LX6hgmXh2sJxShI6WjV59vltZamGYRFSti4J3YJhZs3ZpsYxwX4F4dWu2VGi3tImZQlKFhjdXZ31SZFexdoKbU42JoJCTkENfmzN1boCvb26bqWdajWdbSIFdnF1rsGqB3aSgcodVYbqThKZtsU9izIaGlER9d2XChYeNjXmeZ5eCoIOwkzu/ob9vk4t4o6equrebc1q2f4qCQ2OmVVFWZZywXalVdFJLjYB9mHmiQ3x2qo9uq2JUpodjSGF3hIuQa2Kei2+laaSrrWGxcaaDrI6elzFkljigsbp0Z1KncZSeXaqhZkClk5p5rz1sZI1lTEiodYS0nkq0m5nLeXWOg2QTanKGrGShUGhyinC7a1KSf0fhVaZUtJ6Za1FPnKpoiLNyd41glm6QSU1MsHJ+Ymq6gF9TZnd6eU1VsoOLtIC4p5tte5tZW3eIqpFnVphflXNyjoGNWpuixpt0cq9+lp8ud6h+QCgBgamOioRuWKoqUT+1qMyhyV54VqWHiZ9pYkHGVLFyycme041gv2aLrI6HeZ+HgZy4dnOfplZRK15fzpiLobmrabZijmiGtXltkYOMVZaQWm5PsjyhYVx0eWpWY3fHjnCfenprXHutrl97YGRMh3+OeISbdJWXfnLTqKtrgp+OfWedgqI6dVBZdMh2fXePU5cwjKJzdKJygnuwO5yDWHJyL4pkP7CxjUydT2lJzfjhvLCBbl+ipqGJlFmYbDutSsmXiPClnoBdvlebYHNnYp+NTrV4m5PYsMpyXoZXt1mPYG1KY1yHjTxwsVGUlZhKmW0bm5psdopjiXmJX5yYwcOPbH6NQ8aeqoWfW191mH13coCG36N0Z3l26Xdas4B9j41qkWeIaXkxY1tSrZpiVa2gXnunP7o1cmZelGl5t26jfaSARciiq7aYgae5noyRkGBBHWi6d6JUhnqLskjDkGVFXXZyrJVppoRZRltoeFaMWYxmbXLde6BikIG2W62oh3KBg45ecFhhlpGnp2d9e3iznHShbKmDRYJlkFVQX2VwT5NvPVVco48qVZu336mUo00/RY7DoZA4daOVtolJmVZfPVGQr1hlZrxMzn93s6BctnFbgUeXqn1rpK44T5XEiKHVpZOJkTx/XnXhcpY9P3M/i32JRRGPhFZRTpzlyU+4kz1epavLXZtBd6xnWahsR7F2kKGMNEV3oXXtoEd6h16Yl41wlH5+rkqstjt+lJV7XnyEdUY4Zql4YTizf428gcltiLKby0mvv8pCVhtFwpOGgoC2elB7hFDVfaRLb3l6rHCMc5dRfEt7VdqtnTl+h2NbqWymcWa+knNyknuPlJlrX6Gkd3C7g3ysb6Bh1+iTq122wI6xOInMeJmSYDCDN7HSqcaCa5e/lKufTLablZegXrWbiXgSaTp5Uz5QM8FyjYCqmap2YqacfU9fwHiIn9E9UYp9omyvlLe2g2J6k6SStlBtuZWSdnmIP55evYNUu0RojFl6Uw==
pool.v.bias 40 0.00142672 ZpFle8uuOAwugp9WXZiKTYXHXX65OUHHzqVh0z9DLwGrFsPBfzs9ww==
pool.o.weight 40x40 0.00286265 zm+ckXNAumhfrbNaoZ5qd5miR1i53lu2g59SnoeNR06lWVm2eqM/WnCLb62TWmJjY3uOiEyqrUBSiaBxXreLqZzEgG9FR1tFsVJwikN8nbFAbZ92o6ZxWEaEsFtNrJZbX3ONZKVJYUqbQnhQXL6GrIybgkFqNcl3u2hjkmFQflmimpBXoWunnHSshnSBsYZtrbRtij1li4WFCV/EU89WsW+EmqCGo3ByVn5gdlSYj3Ntc7dximh8j75MbFtwm1itrpR3XFc6j4CMcoyKnGSUrcmeTVxqlH18oX5RWVidnW+La3nHgWKxiVaCccCdaYDOf31UqYZSgVKyl5qAaGuUcY59WpBlxoi/eniaa11gsS6eKUrfnak6Yi9aUlKiq3KJX1pWgbCofIGBel2tXke7o8ZZZJJrWnx/pvK9UX1quFylp7ienXJfm8mOPbJxT3tybTLWX4poj5uffq+tTYxbcU1jZsaSc32ZplmnVYaBV79SXK+YPVmElWNhlaSeuql0mEyeip5uU4GHiNekZKxhW6FxcItvRniOX5RXcmV5p5eUq4ytToKRfWGPV6ifY5CKV2iPXLpsa4lzT1NfWWZdS5VvXphIa2SRTX1spYRMVHOMLlGWmY5mpobNXSukcqxacm1cZ5Raf2pfbntti1Y8aHdaf5aKZ3F8UkaZcJt1Xml77VVBQVp7sM+JsmtVXmVxhYdxqkdYf3+UjUKPlbxev4mabpdJWWiOnBGMe52QlYA9q3FglrVprltGioBJcpO9g0prroQuh4DMQmw5ZVNe3JOwbSSEVIOI2Fhya5RnfbG1lFpwY1x7Sqa1R2xd2KmzY5x0V5toT2y6FZnNZaaBd4BzV2qqZHh3ZHNyS4edtb17WaK+XmWSgWh+o0lWwmyoo29lTLxwcWJUm52MkbVEX1uje4NjWoCEWzm2anE8oViUb5OinMeBspafUolBOXWATWKCmNPlmbioS1iYQ5xln0tqo8HGOFxmnpl/Sp53XGy0yKB3bGNrcnhadbmbsnSOonxsclRToFaRJt6PfZ9QnYyrpph2iDR5gld8yDhaS8VJd2+Qp5B9kGB1YU5noXCooXecuIdMmUWwipVRfJ57qYiflY+IU31hkW1jbbmtnqaxaZZmk4FWaGBxh2+q1UtMeKPCe6B6RGh9fj3bPnlLw7GWnaN+elxHXmlthl9ick2Ctn2RRreytn+ul550m695XmFTzYuagau7fI2VVHJ/sp2bpYWEtbakblkrrY7UrX2bpI9zaGGGd7lEwpd7rZaKsV5vfEWcpWB9aa1PS3OhZ1l7Zbpl04psYWKegTs8ZXx/LraOjdVcOTKIpW9oso19aW2Cgo6ad3CXO4yPphyYpX2URJuze1vUgbOfh7RpwVmBV7iekFtsX2yuabOrU4uriH+EVbqyZl1Os6WRd3mkea8cT7SKglOGfYCdVJO1ZKxvbUx9hIJtfWpLcICLZbSdbWWdSaZ4tqJE9ZlllSvIVNFlfquojbiFiJpxmmWup46empdmZruNckuYlrY/ZmJWjy6bxHyAil+NS69asJNJS5izX2RRcEtyo4G4mFE5S4R9b6i9pY5kkqe+coh2NKBTpIydopxCt26CbmalkW96UmmkYWF0/6Fsds+tr49qlj5NKHa9XYVpZ7NUe12aVLdwp56wVp+nXHCuuY56iNqJs6SZmI1vhK15iTK+rpzBNkdtqVNyrWNgVE6ObHdwlH+GpYTKkqNisJhkWIVpg6mtuYLWhix/ZcCbw35+f12LVXCkmkh/TkN8kpCshVBef3txXZvMjKyvZomKYj5oTaVhiEebkE6HS6uxO6Nhg3iSt4BrzV1upXypp7gpcHq4WH7TlshzV66mtFXHgJCZgraSqLOQUZRZXpqdYFZ9XaDMRX1Iz3eseaFQbI0ziL9Imj3GLKqEVnRiSmFneqVml6J1nqdYda5TIaeZvWp7mn6dUM1W4oZXVGCumUtVpESDqZl/RmlxdrBJia2aZINgUjK6jLFGZlmchmmHfuKPTaNfu6t0XmWmtrxThLyscFeVg3p2qj7dTYB4ZIaLrpZ0gteqeneiNZpcZ3zGQn+TbKiXXzmrjlJ+d4xHaI9nzk5uMFOeUI6daYCwo1p0ujlJiaZ0qg==
pool.o.bias 40 0.00150307 uP5Vlz5gizKPGrqyVKwjmzS7Q4CK6mtINhFKLj5OjkTDzST/oI57Sg==
nf.weight 40 0.00890019 9/jy9vH8+PL68vz58fPs//H89ezu9Pn07fH3+Oz28vH29fPv8PL18Q==
nf.bias 40 0.00111405 x49NTlyQlGS9ao+QYFmEKI7/imascYeKe4y2VWB/kLNtlmtcmIyjWw==
is_there.0.weight 40x40 0.00236579 JKilPohsSVi/QVNOtzlvap+cRX2WuH9SV65ioIixnSHCv7agY6ZtuLFjlHx/eWhYXKJjfXBFWK6YRJS1t6o5rsdgsJPJTpmRuUe7Uo9mR5ZxgZRGjk9j0GeuQaylc3Zji8XVxZdgobmQz0aBQr2BjX1EcISjoJdWnVNhhZlflrdvhHNfmjd+W6W8rl2JcDKiQXimhFuNKZN/OpuWkFR2bn+TV6CdfEG3aZxGgmB2p1+grK+Vj4VJiJWSJ46ZpyWOyTqaT4F7iWCQeZ6Almk2glS4a6fAkM1qs350rH6odmg8daqvlst7XM1+bpKkYKh4JXqNpHW/iaagWXfKvU6GfFnDX6Vep7F1R7mMaIKyREesY6e2cmxZsmeVZ6TCR5dSao9TlH+eu6F3kGyLXUSkyH6NoL7JQ3lcvmxio22UcFp2oeI9mj5KqHJ3QX5mjdB/jnPblp+fO3GXynLNV2UpR4aIZG3Xk6+hL4OrbqyCYlVnVFuwrUBkUX6sopp7X7pOI6ZNrTtbqDzRqS+nisXMf4BfcZatd4ahk05dXsNsnouAiI88mpFCxHGCnmyBpbKsSHdjfHiEQzrXjXHhkJqvdbV4uURzjDZejWad+4SJUdxZD99mkbVkqjSVCsaBfapd065Z53ai1HyIf12Ffap791NcgZdrc7fTqCxtOLFeydNrZz/LUoFkc25+ln2dis4OcW9BOVJ6FGqLoaKxosycarlum2HWp4SjRnM22hsQz0SPXXc6q7RzZaaXSX5ti2lhQ6U8tXthXzJdeGPKQ05XYMGjXYlqwavLW1Gsdoe2a2LASbWKp4CngJqgT1m4jHo6S6BwgkTGg2rCya9QmlrQ3HSEoIDWQ1e4wLWvhLyM4DOLYu1vmUYhcH/EerRqqE9MaZCycM9ypXlKmaOBm624dXSBnEuyOGRnrJa5oGNZSpzGtn+Ljm2ofnlLlqtXXFI4cniuk6FTkWzAvaq1pE+me6G68FKUhEpvJY+MxZCXXZGbJblOt6Wvm4TcN/UvlshzVUzGPkHKLtuTgGDAPqV/fbg1oBSwSn2JL6FggTddxaHej2DaqJ3VS8i+XCF+j4LbnbJBk0m1yGtjcNMu2JO3lxLPWoiAVlxE2XZhrX+Gt1FtWGodLng51DhbRpZGka/CsU/XH9e31tY4zTfUTJSWfJTAs5VQM3KSer6ItV+LtdJ2aKYPX2pEu36oqL9qM7GCh0yfn6K9YEDCdzjNcVrjTYFoqTVGylmvjFJNV1x2yF6piduDbmnUemSYZXZeVYJdL4R/ZECIRIBsX6i9l0JRS1p7rKBMlU9ObFqcnFzJS0m5qUt/c4e5qihFUDCmXiZ1l1aomrKHslmko6ysO3agSXGItq6JZbpxkLZ7erCw3Wddkm3Id4HTqGO9d0Ewk0rpZY5th5pUsqqzsNU5jVGB0E+YsMuVXVuSoV1RQ5OMcadeZUSguIefm2Nvv6KRs4WtuU+oSlBxiGltslBNqJh6cnyeQMw0nNkcyXakTC/glq2pR6HQjbhdl9ZQnl3/PXKVdGSDritkZ27BZn50pZk8szqIYmosya2CfVaZU7FlXpdnvE2khhtmuD8rs2eQWkdgqWhfs6qlhs5Jhl+OWnm2TZq4m0q3U4y4WFS1d067kZNZrkqRkW+dSL/Lksluhdcnyk9MUGnHbrhPjWmPXL+XkIdSynjbPqywMqZPomgeq6jhi4DhgpTDaJmMfnCNf0jjX42owEzUdGTLjatCjKB+flSXS7RfM6OdOVBxYqG7Po22PndHTla2o3m8dsKCbGmdO2KZao6Zan59fajFsZbSyDE+zX6seCPgj21jmHqZtzd2z3GeslFqn1yDQlx0eVJkj4hfnFazf1keZ2ZGVqJRXVlMfmvOKlRJWsxVasOzUTk8kZZyjsltTppgXJu7gIfGrbA02DOx02C3hmZmlMd+tkRpes2ctZWGZHSAWKZOxe19k3TbSiKPwUNVk1ummLtaVpehcFp5cIi4Z6xETbBMe6uHeKlmTm+6W2lrmY6IqXOVxo8xOJ9gr7agx8JpTz07OcJds2VnYVyDmlq5dW5fR3N3Pl20isTeh0mjcJ6SS6Ww04phQrRnnqWhdsyGWZuBdMJHSmuEcnK4Uz6GcKmrTw==
is_there.0.bias 40 0.00116369 ubGdyv8iqpVYKJ4tnmBMgvVZTChX6lF/QYnRSrGh1Gw6kYUVmJxKDg==
is_there.2.weight 1x40 0.0017634 SntUaGJaXo8uJYz/xPNQJEeBNO7l1J3ENU6wcN/Gg++6U14m34NQeA==
is_there.2.bias 1 0.000848782 AQ==
match.0.weight 40x40 0.00398584 Z1tze11zdnOVXHKSjKValnd7kH1xoaFjV5mliJ9WfXZbdXObY4uNnI5mdpOLtK9ar1p3iF1WgJaIcXJ/mlNfYWZrg4tlY6VaXnGMS4qXnFSJsZ5QX2msXJpYlq2Gb4uLl46EkYOZbnOgU4VjZJ+lXWykb1p/lW1nZrF3hIa3n1SBiXyncn96dpJdrp+Fp5iueVGGkZB1oHeFXj5/f5OSXHlrc4VcqY2JiXVkqGdYWmWvp3RXn1xvnaJubZaZdoNSooRunXmkqmmIkY6oi16DaWOPbVqZqZODoXN0Ymmihn58cIlosZyQcWt+n46Sh6pwUHlmn4esSsa7roSQpGxkXX6hdHlngstWj2l2uYtBOXdbRpWPYZVVsXBvj6SaWEzHnIdoa6mcbKRio6h4brb/XZ1+kr5lc1utmWeJZmpliVyVqoiAjp9/YLxflrduhJJhan5hZnxac1xljHZlaWV7VXSQZIlkdJ5eo56FaFeQrWuSkGx8ZoJcY6R1aY1dVZ14kVyhclWTnoB1lmpkkIqTl6Bkg4WRwKlXqHxhxaFtdpKIU4R9fpWsbmxbaLCMkXtnbZmAZIiDmZ+XjaeDfp2ZaXGFZnqnqaOLhliOfXiMcXJ1npRonZlxopmYf4VxVIZdcW6Na3dniXuEYWZ3gWOYhIFbrGVmjqdUaJliWHCDm4xzj5qHhp6Okot1X1lYipCAtoqXwIZkl2qMo39toJikialds0pimaFue5BFcrN/pHSMs35naoZ9m3pnj6h5ZZlxrJ+QfH5OfqKWnJpsaX2UkGqmeYuYknRslVtsfWySY3R9m3ZkbWVbjINcgZRyandjc5l0Zp1xmVd6jHNrnF1tcKSZYVZosZ52bXhehmJPcFiWaEtjalCUeYaOc2FccnyNjoVUVIqxroeSbZWDY2uqY5Nne35ljp+jnZtle2d/aGCgX4h3kKWZZXuReYiUcYZmV3GTUFmsnV6dfHhnUkuam3+genN7hGawoFWTgneGgp6hYmpwnqdximRqYmqIfXCOjo5pc5SPf2yGmHGLpHWpl4Sre4CFaoZ0c5WXdl6fYHVWi1KncHx7ynePgWNsm3tvdJGVYmmjv0yBY4FsqYBrcHNhjnFseIarqY5vV1ighWWJh4OFVFemZJ18W5qignajsnitaZOlk5WabYR2sJ2lXZqGlXJVdZ1nk5Khpmd7hmBlr1ppkV92cZx5jntXp4ijXn1Ye4uqoWWsbZGYhYyjXJJXk4x9g3lxrZaQfmVQo5uqhXqQiJyXimRelGS0nYljWXZ7hWlcQ22rn1tfgneBpmqaoml2qLI7eHSnk507ZYBmWZR6eoKgo0N2hpCCdm1kpotsW4aiXo2HknuFlpeyYlaGcaqTP2GZjWmMdEqQglqZgZpVUpenV5Bfl5JueHZnjXZ+dHp3fqaJU6dxmaV9V2R6lICQrW9+dnmHb5+BZZCPX36ZnYFjr3aNdn+YoKSTXomNkZtXiZmZVnaCl3hqoFS3glqNcpdvn3mnqk9WZHRxh5JyY2h6sXhjr2tjd393iXhgiYyCj3ePXIpgXJJogZemilWEjZSFZXWtcJqgXmWXqKasa06XqZebilt9b3GbYZRRf4uISHGQn06htXd/m2CBll1ohHdQZ3pVe29CdoZ1XJmCh1WQkW15bKygdmGyloxWdW9/lHxcd4ZRVMOBS3iZhYWGeVNto5R2eGSBWXt9TVdmh5t0p5RvmWBna2FngJ6lhIl/rFSFa3uUX05WkZCilZxRa4SQe0xbeleFQXKdm49fbp5Qsn+tvmB/hbRMb5ubYYwzZpdXj4GTUGyeqGaepZNtuadQmoWMdmlQlIq0qYdjYWeRcpeofU2FgYt8ZX5whXGzbI1pkmGlm6FLtbengIRoll93cKawaVWqf16TiKSWZ3Nzj2tdf5SgWFx2cah8kXR4f5NpiIKaWoJqTGhdgYGCqJKhjlhni21ljYOJXT91apOidWdWjYqMYXyjoYKVY4KnaIKBhreeX7C9gpd9qoGANVyMhlSsbYaWYmhdtmBmdLCug7Rpm3N6X12phmtoWVx0h6CDiItmjXeAb4SUUWRstotXgohsZ2Zwn51+hm2wfWd/gZRwiHRqh3edk36RV1ybmoyNa29qfXyZXw==
match.0.bias 40 0.00133588 84TtkewDb4v6cgoFuEiFUJDmMN/hWGfAJMH2qby74S+ARZvmJ42Q/w==
match.2.weight 1x40 0.00197204 zT4rVz6z8KtESxKOil9DfzBVSZHaJz1fvt5piR3Att/E/0XUOeghUg==
match.2.bias 1 0.000665697 /w==
box.0.weight 40x40 0.00356734 kF2DaXVXt5upSjeFcmmETZutaZKWoI2Ue4tqqmtHTquutrRkb4CHcoF8vouvkotYikmUcaqAZYxSzoV1X3igWHVnoo25eGtNe5E/smaIdHbDPYuJZ65ZbYFUlWxTrLBQsXiluGWfnmBxwIs1nouhfXpncIqGZkAtYo1ZttO7XmV/rbG2fGjQPYJJc5GdWmdwUZmTH37Sz0dOS6KxnCp0pWFldINutGxvSaScg2twW4uSlo91dYwhkoiKR0h3oZR/aGWbebhZcZWpVnmifq6NgmFWtKx0lo6pYm1fa6ZukWaBqLaAV5VPn5ONln6HcZGNenqZc51ufYOTqaB0ckl9bIChWG6vWrRfil2HlXqmoYpkPqlYdHNpvXuogY2hk1dpTZ2iZ1mhi5SIkGuNckZ8bpWmYVCGlHVwRmR+g3mSZ4hnkI+QmpxmepaYWJmJnH2XcliJaaeZXJuNWkaAlZN3nZhsaLJmdnSblrhDg2k8c36Wk1F3jXVfSEy5jlqWbHmDkn6Ud6V8Zn5aro9+iaSYaI+HeoOHsEV0gVqEiYyWsG2hjmu7iYKySJqbhWJ4pYBndFV2lJhYSF93loR5rXDEPG17qH1taaNNmnhLv3+CpIqucWadrcCVP32dhXjpYUBmZKqgkoOFdXWlfHWogpBmep1dkFdqgY6JVZVhk3yagnGNopmod1tjerCMZnOaklOSgY/FgnBbeml8o36qbmF4fnJ0s3ByZ2SeUkxpT3CLWZR+i6pdp4+qJ2q/jneCbou2kodWjXCHU5FfqlQxVqWTnaePmYycd4CVm16uqZ2ZdjV2l3mcZKOsn4Zpk4VoiX9xlXhZTG+EaHOvknSIn317r5O+dWSEgoWAa55iWqxcWzlQgoSHm02NYUhqXoKPgZp5bWR4tqFLhaGLmGR8gGRoboxtlJidWY+DbJOXjqKLeZltZnxzalGnoVWDt1qXXYh9mWyIYYtFfpaNl1dfYk2GVWybxFuTcH9QcpZcgJd0tIFbdm2Sg4tmpKq2emN7RMl+sn1mVWOKW15qsb5jc5uRjYBpg6dykWivW4yvdWSGo499Z2CMR4WBgWieromLWot/d5t7m5J0UJR/nZFAW3Rjh1OKr2+NZsStnbWphICrf7FUiKd7lGeCWGZ0h224X3ZfW6mkaXuBk2hyU1xvgVFjuq1DgX57W6hpdz1acHyfmkF9uICwm4+uc5qgq3inf1+D1Zd/m2N0XG2ZsGaCXmWOSnGwYWmiTlhzg7K/UrKAlWuHjUNJgKGylXpxZ6zBkWCAsUlVbH6GX0eYf52tWcGJjIKUaaWecqhtcIajS5twnJ3BplOjcnCMTJScmb2iaZF/h3ODkp+fbGZ+jayaWKp1YlR9ZoqdubSJjINlqG6RqJqUXKJqnYNbfZl6wJR+wIB0sIVfs2eJpXyUo7FbZHlfo42nhlZzootXmElghkNdvVh6VEpilaFtfHJ6r2J8noiQmJReeXBmeLmumHNzoJl/WaKMXol7modNnWVhdlanlk5/q36bbpGnWnypuptvcWKiq5ZtY4GCVGarkohjXTlnh7uyaUi0aXEuc6iAT6OFsIprh0BghZWUjIhdhW6+aYt9hUVTto5X7z+FRDWVXY1rT0abpmuahG9tX2ltiZdgXpenuGLPjl2aOYqcdKOglmVaWpa4fXWPiWSZvIOFlVKJc2ucq0h4lp+XmXOAc3NcYZGaUVnETYx8fGF5qatyXV+eV5azasFlTaqMhIVfeoZieGmlj59pgYdyqaFebpqyTKJnhLpml0xzcmiMc6NrPaF3YWmtc3RzfoE9WYSTmkhncoxPmLN2o1dXrqeyi22StF6ClZqVoJSBpHF5jGGLpXFvY2ihW5GjYYKhpFVZiIN0W3yJS2R/XnZXV7iKc6Z/fXmNdF2PkVeer1CAoYaoY3aRhLqNc7mQh3ZqgHlWmUhlbGmggmGNh6lxgYJ4eXp8hWVLi7RbqoyWwK1WcL5fNP8cgnQ9iZCkn3VycIl9noxXrnaNWHK7gpWm3qxe3Z5bpTaVgLZrh4GNjFNtkZZZrJFpg2tQnWlrsVZllqlbZIhmmXaPZY1khXlty4+3n3+eTEhjW3xmV8GiPZ9rmH55cqWEgqCcV3x+kG2XglTAlWNNYw==
box.0.bias 40 0.00166205 zJKSmNzUpNij3dEhJcQBSIh6wkSuupGmhQx/m4aMRGLDT4SeibTwNQ==
box.2.weight 4x40 0.00621995 WIuFfnJ0lIV6bJiReZpogYV5em+EiFt6bYKBWmSRQJBqk3p6lh+OgnuSj4JtlHiNdG6ImHaGaHBPYExtZ4ORVoNpim2dU4N5hIWLY2d6f4tffnv/lZiRo4Z4i2xvmJmKiZSNdZ+0colybYBwZmV/lpWeknqNhX+CeYC6c4+Wdn+UapV9jIWTn3tqYnaYdoeBnoakjpZ1fZh+c4x1eISeyQ==
box.2.bias 4 0.000692362 O4L/5g==
    """
    return (WEIGHTS,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. A click has several right answers

    You click on the spot of a snail's shell. Do you mean the spot, the shell or the snail?
    """)
    return


@app.cell(hide_code=True)
def _():
    GARDENS = [
        {
            "seed": 1.0,
            "click": [21, 27, 1],
            "objects": [
                thing("snail", "red", 22, 27, 8),
                thing("snail", "blue", 47, 14, 5.5, -1),
                thing("berry", "yellow", 52, 37, 5),
                thing("leaf", "yellow", 14, 52, 6, a=0.4),
                thing("snail", "red", 42, 53, 6, -1),
                thing("stone", "red", 8, 9, 5, a=0.3),
            ],
        },
        {
            "seed": 3.0,
            "click": [44, 44, 1],
            "objects": [
                thing("berry", "red", 14, 14, 6),
                thing("berry", "blue", 28, 20, 5),
                thing("snail", "yellow", 45, 44, 7.5, -1),
                thing("leaf", "red", 47, 14, 6.5, a=2.5),
                thing("snail", "blue", 15, 44, 6.5),
                thing("berry", "red", 56, 27, 4.5),
            ],
        },
        {
            "seed": 5.0,
            "click": [31, 33, 1],
            "objects": [
                thing("snail", "blue", 30, 32, 7),
                thing("snail", "red", 13, 12, 6),
                thing("snail", "red", 46, 12, 6, -1),
                thing("snail", "yellow", 13, 52, 6),
                thing("snail", "red", 48, 53, 6.5, -1),
                thing("leaf", "blue", 56, 32, 5, a=1.4),
            ],
        },
    ]
    return (GARDENS,)


@app.cell(hide_code=True)
def _(GARDENS, WEIGHTS):
    mo.ui.anywidget(Sam(mode="ask", weights=WEIGHTS, scenes=GARDENS))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    A photo that shows spot, shell and snail gives **three different right answers to the same click**. The grey picture is what a model learns if it may answer only once.
    SAM answers three times, and in training **only the best of the three is corrected**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("### Why one answer must blur, and three needn't"),
            mo.ui.tabs(
                {
                    "One answer": proof(
                        [
                            (
                                r"q = \text{share of truths with this pixel}",
                                "the same click comes back in training with different right masks",
                            ),
                            (
                                r"L(p) = -q \ln p - (1 - q) \ln(1 - p)",
                                "average penalty (cross-entropy) for saying “yes with probability p”",
                            ),
                            (r"L'(p) = -\frac{q}{p} + \frac{1 - q}{1 - p}", "its slope"),
                            (
                                r"q(1 - p) = (1 - q)p \;\Rightarrow\; p = q",
                                "set the slope to 0 and multiply out. It goes from minus to plus there, so it is the lowest point",
                            ),
                            (
                                r"\text{shell, not spot: } p = \tfrac{2}{3}",
                                "if all three are equally common, 2 of 3 contain it: the best single answer is the average",
                            ),
                        ]
                    ),
                    "Best of three": proof(
                        [
                            (
                                r"L = \min_k\, \ell(M_k, T) \ge 0",
                                "T is the truth, M₁ to M₃ the answers. Only the best counts; ℓ is 0 for a perfect mask, else positive",
                            ),
                            (r"M = (\text{spot},\ \text{shell},\ \text{snail})", "try this list"),
                            (r"T = \text{any of these} \;\Rightarrow\; L = 0", "whichever comes up, one answer is perfect"),
                            (
                                r"M_1 \text{ is not spot, or not shell}",
                                "a single answer can't equal two different truths, so its average loss is positive",
                            ),
                        ]
                    ),
                }
            ),
            mo.md(
                "This shows the best possible result, not that training finds it. In practice it does so well enough, and SAM's authors found three answers cover most cases."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Which answer to show? The model marks its own work": mo.md(r"""
            An extra output guesses the **IoU** of each answer with the truth, before seeing any truth. In training, the real IoU is known, and the squared difference is the penalty.
            It ranks the three answers, and throws out bad masks when the computer clicks everywhere by itself.

            On the spot of a snail, our toy often puts the **shell** first, with a score of only about 0.6. That is sensible: it can't know which truth is meant, so the best guess is the average IoU,
            and the middle answer overlaps well with both others.
            """),
            "What loss do the masks get?": mo.md(r"""
            SAM adds two penalties, with weights 20 to 1.

            | Penalty | Formula | What it is for |
            | --- | --- | --- |
            | **Focal** | $-(1 - p_t)^2 \ln p_t$, per pixel | $p_t$ is the chance given to the right answer. Easy pixels, such as far-away grass, hardly count |
            | **Dice** | $1 - \dfrac{2 \sum p\,y}{\sum p + \sum y}$, per mask | $y$ is 1 inside the true mask. Judges overlap, so small things count as much as big ones |

            Focal loss blurs less neatly than the cross-entropy in the proof: it pulls the single answer towards 50%. Two different truths still can't both be met.
            """),
            "How does it learn to use a second click?": mo.md(r"""
            Training imitates a person: it answers a first click or box, then puts the next click **inside the current mistake**, “this” if a piece is missing, “not this” if there is too much.
            SAM practises 11 rounds per mask. That is affordable because only the light half of the model repeats, which is section 2.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Read once, ask often

    Refining an answer takes many clicks, so clicks must be cheap. SAM reads the picture **once** with a heavy network, and answers each click with a light one.
    """)
    return


@app.cell(hide_code=True)
def _(GARDENS, WEIGHTS):
    mo.ui.anywidget(Sam(mode="inside", weights=WEIGHTS, scenes=GARDENS))
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        I["picture"] --> E["image encoder<br/>(heavy, once)"] --> M["map"]
        P["clicks, boxes"] --> Q["prompt encoder"] --> T["tokens"]
        O["answer tokens"] --> T
        T <-->|"read each other,<br/>twice"| M
        T --> W["8 weights<br/>per answer"]
        M --> F["8 layers,<br/>enlarged"]
        W --> D["dot product<br/>= mask"]
        F --> D
        style E fill:#257de044,stroke:#257de0
        style M fill:#257de022,stroke:#257de0
        style P fill:#d6409f44,stroke:#d6409f
        style Q fill:#d6409f22,stroke:#d6409f
        style D fill:#8b5cf644,stroke:#8b5cf6
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("### Two short proofs"),
            mo.ui.tabs(
                {
                    "Asking gets cheap": proof(
                        [
                            (r"\text{cost}(n) = E + nD", "n clicks. E: read the picture. D: answer one click"),
                            (r"\frac{E + nD}{n} = \frac{E}{n} + D", "average cost per click"),
                            (r"n \to \infty:\quad \frac{E}{n} + D \to D", "the heavy part is shared by more and more clicks"),
                            (
                                r"E + 100 \cdot \tfrac{1}{100}E = 2E",
                                "in SAM, D is under 1% of E: a hundred clicks cost less than reading the picture twice",
                            ),
                        ],
                        height=225,
                    ),
                    "Why a click becomes waves": proof(
                        [
                            (
                                r"W(x) = (\sin w_1 x,\ \cos w_1 x,\ \dots)",
                                "a place x becomes waves with fixed random directions w",
                            ),
                            (
                                r"\sum_i (\sin a_i \sin b_i + \cos a_i \cos b_i)",
                                "the dot product W(x)·W(y), with aᵢ = wᵢx and bᵢ = wᵢy",
                            ),
                            (r"= \sum_i \cos\big(w_i (x - y)\big)", "the addition rule: cos a cos b + sin a sin b = cos(a − b)"),
                            (
                                r"x = y \;\Rightarrow\; \text{every term is } 1",
                                "so only the step from x to y matters, and the match peaks at the click: the pink bump",
                            ),
                        ],
                        height=225,
                    ),
                }
            ),
            mo.accordion(
                {
                    "What each part is for": mo.md(r"""
                    | Part of SAM 1 | Job | Why like this |
                    | --- | --- | --- |
                    | Image encoder, a large vision transformer | 1024 × 1024 pixels → 64 × 64 places, 256 numbers each | does the hard seeing. It never hears your question, so its work can be reused |
                    | Prompt encoder | clicks and box corners → waves plus a learned label (“this”, “not this”, “top left”) | a click must be a vector to take part in attention |
                    | Mask as a prompt | the previous answer is added onto the map | refines instead of starting over (left out in our toy) |
                    | Answer tokens | three for one click, one more for clear questions | section 1's several answers |
                    | Two-way attention, 2 layers | tokens read the map, **then the map reads the tokens** | every place must learn what was asked before it can say “me” |
                    | Weights from tokens | each answer becomes its own little classifier for pixels | one enlarged map serves all answers |

                    With the map ready, SAM 1 answers in about 50 ms, in a web browser, without a graphics card.
                    """),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. A memory turns pictures into video

    A video is just pictures, so why not ask section 2's model on every frame? Try the first two ways, then the third. The snail walks behind a leaf.
    """)
    return


@app.cell(hide_code=True)
def _():
    CLIPS = [
        {
            "name": "Behind a leaf",
            "seed": 1.0,
            "click": [15, 38, 1],
            "chain": "The click sits where the snail was last seen. Once the leaf covers that place, the click means the leaf.",
            "objects": [
                thing("snail", "red", 10, 33, 6, vx=2.9, vy=0.0, w=1.0),
                thing("snail", "blue", 54, 53, 5, -1, vx=-1.6, vy=0.0, w=2.0),
                thing("leaf", "yellow", 32, 34, 9.5, a=0.1),
                thing("stone", "red", 50, 10, 6),
            ],
        },
        {
            "name": "A twin walks by",
            "seed": 2.0,
            "click": [17, 33, 1],
            "chain": "When the twins overlap, the last mask can lead to either of them.",
            "objects": [
                thing("snail", "red", 12, 28, 6, vx=2.5, vy=0.2, w=1.0),
                thing("snail", "red", 53, 33, 6, -1, vx=-2.5, vy=0.0, w=3.0),
                thing("berry", "blue", 14, 54, 5),
                thing("leaf", "red", 50, 54, 5, a=2.9),
            ],
        },
        {
            "name": "A long way under",
            "seed": 4.0,
            "click": [12, 42, 1],
            "chain": "The last known place is somewhere under the leaf, and the snail is long gone.",
            "objects": [
                thing("snail", "yellow", 8, 38, 5, vx=3.0, vy=-0.1, w=0.5),
                thing("snail", "red", 12, 12, 5.5, vx=2.0, vy=0.0, w=2.0),
                thing("leaf", "blue", 25, 38, 9, a=0.05),
                thing("leaf", "red", 42, 37, 9, a=3.05),
            ],
        },
    ]
    return (CLIPS,)


@app.cell(hide_code=True)
def _(CLIPS, WEIGHTS):
    mo.ui.anywidget(Sam(mode="follow", weights=WEIGHTS, scenes=CLIPS))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **SAM 2's idea:** keep section 2's model, but before it decodes, let the new frame's map **look at remembered frames**, each stamped with its mask. The click isn't repeated, because the memory already says what you meant.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        F["frame t"] --> E["image<br/>encoder"] --> A["memory<br/>attention"] --> D["mask<br/>decoder"] --> M["mask t, and<br/>is it visible?"]
        C["click, if any"] --> D
        M --> R["memory<br/>encoder"]
        E --> R
        R --> B["memory bank:<br/>your frames + last 6"]
        B -->|"for frame t+1"| A
        style E fill:#257de044,stroke:#257de0
        style A fill:#e8650a44,stroke:#e8650a
        style R fill:#e8650a44,stroke:#e8650a
        style B fill:#e8650a44,stroke:#e8650a
        style C fill:#d6409f44,stroke:#d6409f
        style M fill:#8b5cf644,stroke:#8b5cf6
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("### Why looking back works, and stays affordable"),
            mo.ui.tabs(
                {
                    "Attention copies the label": proof(
                        [
                            (
                                r"r = \sum_j s_j\, m_j, \quad \sum_j s_j = 1",
                                "a place reads memory: shares s times labels m (1 = snail, 0 = not)",
                            ),
                            (r"s_\star = 1 - \varepsilon", "suppose nearly all attention goes to the one matching place ⋆"),
                            (r"r - m_\star = \sum_j s_j (m_j - m_\star)", "because the shares add up to 1"),
                            (
                                r"|r - m_\star| \le \sum_{\text{others}} s_j \cdot 1 = \varepsilon",
                                "the term for ⋆ is 0, and labels differ by at most 1",
                            ),
                            (
                                r"r \approx m_\star",
                                "so the place inherits the label of its look-alike, wherever that was in the old frame",
                            ),
                        ]
                    ),
                    "The work per frame stays the same": proof(
                        [
                            (
                                r"\sum_{t=1}^{T} (t-1) = \frac{T(T-1)}{2}",
                                "if each of T frames looks at all earlier ones: this many looks",
                            ),
                            (r"\text{with a bank of size } B: \;\le B\,T", "the oldest memory leaves when a new one arrives"),
                            (
                                r"4{,}498{,}500 \;\text{ against }\; 21{,}000",
                                "T = 3000 (100 seconds of video), B = 7 (one frame of yours, six recent)",
                            ),
                        ],
                        height=230,
                    ),
                }
            ),
            mo.md(
                "The first proof is a simplified picture: the real layers have several heads and learned mixtures. It explains why a **twin** is hard: two places match, and the shares split. On the twin clip our toy is no better than clicking the last place, and slips again soon after a correction."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(r"""
            ### From images to video: what to add, and why

            | Problem in video | What SAM 2 adds |
            | --- | --- |
            | The object moves and changes | **memory attention** to the last 6 frames, each marked with its age |
            | Small errors add up, and the last frames can all be wrong | your **own frames stay in the bank** for good |
            | The object vanishes behind something | an extra output: **is it visible?** SAM 1 always assumed yes |
            | A memory must hold *what* and *where* | **memory encoder**: the frame's map plus the mask, shrunk to 64 numbers per place |
            | Which object was it, in short? | an **object pointer**: the answer token itself is stored too |
            | Videos are long, and arrive live | **streaming**: one frame at a time, looking only at the bank |
            | 30 frames a second | a lighter encoder, **Hiera**: pictures take about a sixth of SAM 1's time |

            A single picture is a video with one frame and an empty bank, so one model learns from both.
            """),
            mo.accordion(
                {
                    "Other ways to go from images to video": mo.md(r"""
                    | Way | Good | Bad |
                    | --- | --- | --- |
                    | Segment each frame alone, match afterwards | simple; nothing drifts | needs a detector for your object; no help from the past |
                    | Pass on only the last mask | cheap | one bad frame and it is lost: the second button above |
                    | Look at all frames at once | sees everything | cost grows with the square of the length; not live |
                    | Squeeze the past into one running summary | tiny memory | forgets details. SAM 2's authors tried one and gained nothing on average |
                    | **A bank of a few frames** | survives gaps, fixed cost | forgets what left the bank |
                    """),
                    "How is it trained?": mo.md(r"""
                    On pictures **and** on 8-frame snippets. Up to 2 of the 8 frames get a prompt; when the model errs, corrective clicks may follow, as in section 1. The model uses its **own** earlier masks as memory, so it meets its own mistakes.

                    Did the parts help? In the authors' tests, removing object pointers cut the score on long videos from 71.6 to 67.0 (LVOSv2) and changed the average over nine other sets by just 0.2 points.

                    Our toy refused to learn from video at first: the decoder ignored the memory, so the memory got no useful correction. Two things helped. First, teach the decoder to read a mask stamped onto the map.
                    Second, start the memory attention as plain matching of look-alikes, the mechanism in the proof above.
                    """),
                    "When does it still fail?": mo.md(r"""
                    The authors list cuts between shots, crowds, long disappearances, thin fast things and **look-alikes nearby**. SAM 2 compares looks and has no explicit model of motion.
                    It also follows each object separately, so two tracks can end up on the same thing. The cure offered is another click.
                    """),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Name it instead of clicking

    SAM 2 follows one thing you point at. To get **every red snail**, SAM 3 swaps the click for a short phrase. Drag things around, and ask for something that isn't there.
    """)
    return


@app.cell(hide_code=True)
def _(GARDENS, WEIGHTS):
    mo.ui.anywidget(Sam(mode="name", weights=WEIGHTS, scenes=GARDENS))
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        I["picture"] --> E["image encoder"] --> F["map reads<br/>the phrase"]
        W["“red snail”,<br/>example boxes"] --> F
        F --> P["presence token:<br/>is it here at all?"] --> X["multiply"]
        F --> Q["many finders:<br/>if so, is it this one?"] --> X
        X --> O["boxes, masks,<br/>scores"]
        style E fill:#257de044,stroke:#257de0
        style W fill:#d6409f44,stroke:#d6409f
        style P fill:#d6409f22,stroke:#d6409f
        style O fill:#8b5cf644,stroke:#8b5cf6
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("### Two easier questions instead of one hard one"),
            proof(
                [
                    (r"M = \text{“this one matches”}", "what one finder should say"),
                    (r"H = \text{“something here matches”}", "a fact about the whole picture"),
                    (r"M \;\Rightarrow\; H", "if this one matches, something here does"),
                    (r"P(M) = P(M \text{ and } H)", "so asking for H as well changes nothing"),
                    (r"= P(M \mid H)\, P(H)", "definition of conditional probability"),
                    (
                        r"P(M) = \text{finder} \times \text{presence}",
                        "“which one?” needs a close look, “at all?” needs the whole picture: each gets its own specialist",
                    ),
                ],
                height=215,
            ),
            mo.md(r"""
            The finders are **only trained on pictures where the phrase fits**, so nobody taught them to stay silent. Ask our toy for something absent, and without the presence token it marks something in about 1 of 20 cases. With it, in none of 192 tests.
            In SAM 3's tests, the token raised the main score from 50.7 to 52.2. Practising with 30 tricky **absent** phrases per picture (“blue snail” next to a red one) raised it from 28.3 to 43.0.
            """),
            mo.accordion(
                {
                    "What each part is for": mo.md(r"""
                    | Part of SAM 3 | Job |
                    | --- | --- |
                    | Perception Encoder | one pair of networks for pictures and text, trained so that matching pictures and texts get similar vectors. New phrases work because words already have meaning |
                    | Example boxes | “like this one”, or “not like this one”: they join the phrase as extra tokens. Useful when words fail |
                    | Fusion encoder | the map reads the phrase, so each place knows what is wanted |
                    | Object queries (finders) | a fixed number of learned tokens. Each claims at most one object and predicts match and box, in the style of the detector DETR |
                    | Presence token | is the phrase there at all? |
                    | Mask head | cuts out each found object |

                    **Our toy differs:** its finders are the 256 places of the map, each asking “is a match's centre here?”, and the boxes go to section 2's mask decoder. It knows seven words and no example boxes.
                    """),
                    "Which phrases work?": mo.md(r"""
                    Short noun phrases such as “yellow school bus”. Not whole sentences (“the second snail from the left that looks hungry”): for those, the authors let a language model talk to SAM 3 and try several simple phrases.
                    Words can be ambiguous too (“large circular shape”), so it can learn two readings of a phrase, correcting only the better one, as in section 1.
                    """),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Putting it together: find and follow

    For **every red snail in a video**, section 4's finder runs on each frame, and section 3's follower carries each snail's number along. Compare them alone and together. A track the finder keeps disputing loses points and is hidden: that is why #1 vanishes for a while after the long leaf.
    """)
    return


@app.cell(hide_code=True)
def _():
    WALK = [
        {
            "seed": 1.0,
            "objects": [
                thing("snail", "red", 8, 20, 5.5, vx=2.4, vy=0.1, w=1.0),
                thing("snail", "yellow", 50, 40, 5.5, -1, vx=-1.5, vy=0.0, w=2.0),
                thing("snail", "red", 90, 53, 6, -1, vx=-3.0, vy=0.0, w=0.0),
                thing("berry", "blue", 20, 6, 4, vx=1.5, vy=0.0, w=4.0),
                thing("leaf", "yellow", 32, 21, 8.5, a=0.1),
                thing("berry", "red", 8, 52, 4.5),
            ],
        },
    ]
    return (WALK,)


@app.cell(hide_code=True)
def _(WALK, WEIGHTS):
    mo.ui.anywidget(Sam(mode="watch", weights=WEIGHTS, scenes=WALK))
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.mermaid("""
            graph LR
                V["frame t"] --> F["finder:<br/>what fits the phrase?"]
                V --> T["follower:<br/>where did #1, #2 … go?"]
                F --> M{"IoU above ½?"}
                T --> M
                M -->|"match"| K["same number"]
                M -->|"found, not followed"| N["new number"]
                M -->|"followed, not found"| L["one minus point;<br/>below 0: hide it"]
                K -->|"clear view: refresh"| B["memory bank"]
                N --> B
                B --> T
                style T fill:#e8650a44,stroke:#e8650a
                style B fill:#e8650a44,stroke:#e8650a
                style F fill:#d6409f44,stroke:#d6409f
            """),
            mo.md("**Proof: with a threshold of ½, no track can match two different objects**"),
            proof(
                [
                    (
                        r"A = \text{track}, \quad B_1, B_2 = \text{found}",
                        "B₁ and B₂ share no pixels. Suppose A has IoU above ½ with both",
                    ),
                    (r"|A \cap B_1| > \tfrac{1}{2}|A \cup B_1| \ge \tfrac{1}{2}|A|", "definition of IoU; the union contains A"),
                    (r"|A \cap B_2| > \tfrac{1}{2}|A|", "the same for B₂"),
                    (r"|A \cap B_1| + |A \cap B_2| > |A|", "add them up"),
                    (
                        r"|A \cap B_1| + |A \cap B_2| \le |A|",
                        "but B₁ and B₂ share no pixel, so these are separate pieces of A: a contradiction",
                    ),
                ],
                height=215,
            ),
            mo.accordion(
                {
                    "The rules SAM 3 uses to keep tracks clean": mo.md(r"""
                    | Rule | Why |
                    | --- | --- |
                    | Wait 15 frames before showing a new track, half a second at 30 frames per second | a false alarm rarely lasts that long |
                    | Drop a new track that the finder confirms in fewer than half of those frames | the same |
                    | If two tracks sit on one object, remove the younger | a track that blinked was found again under a new number |
                    | Hide a track whose points (+1 found, −1 not found) fall below zero | it may be the wrong kind of thing, seen better by now |
                    | Every 16th frame, renew the memory from a confident finding | stops small errors from piling up |

                    SAM 3 also refreshes a track's memory when finder and follower overlap only roughly, which means the track is drifting. Our toy uses the last two rules and this one, more simply: points start at 1, and it renews every 4th frame.
                    """),
                    "Why not one network for both jobs?": mo.md(r"""
                    The jobs pull in opposite directions. To the **finder**, all red snails should look the **same**; the **follower** must tell them **apart**.
                    So SAM 3 shares the image encoder, trains the finder first, then freezes the encoder and trains the follower.
                    """),
                    "What does it cost?": mo.md(r"""
                    The finder's work hardly depends on the number of objects: 30 ms for a picture with over 100 of them, on an H200 graphics card. The follower's work grows with each object, and near-live video works for about 5.
                    **SAM 3.1** (March 2026) follows several objects with one shared memory to speed this up.
                    """),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The three models side by side

    | | SAM 1 (2023) | SAM 2 (2024) | SAM 3 (2025) |
    | --- | --- | --- | --- |
    | You give | click, box, mask | the same, on any frame | also a phrase or example boxes |
    | You get | one thing in a picture | one thing through a video | **every** match, each with its number |
    | New idea | several answers, heavy and light half | memory bank, “is it visible?” | presence token, finder plus follower |
    | Image encoder | ViT-H | Hiera | Perception Encoder |
    | Training data | 1.1 billion masks, 11 million pictures | 35.5 million masks, 50.9 thousand videos | 4 million different phrases |
    | Who made the data | the model clicked by itself (99%) | people corrected the model: 37.8 → 4.5 seconds per frame | AI checkers accept or reject, people take the hard cases |
    | Still hard | names, fine detail | look-alikes, long gaps | long sentences, rare specialist terms |

    The last three rows hide a fourth idea all share, the **data engine**: the model helps to label data, the data improves the model, and round it goes.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The code

    The tiny model of this page in PyTorch, and how to call the real ones.
    """)
    return


@app.cell(hide_code=True)
def _():
    CODE = (
        r'''
"""A tiny Segment Anything: clicks and boxes (SAM 1), memory for video (SAM 2), phrases (SAM 3), in a drawn garden.

Needs only torch and numpy. Run: python tiny_sam.py 0.05   for a quick trial, without the number for the full training.
The network on the page had a similar recipe, but in several sittings and with more video steps.
"""

import math
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SIZE = 64
Y, X = np.mgrid[0:SIZE, 0:SIZE] + 0.5
KINDS = ["snail", "berry", "leaf", "stone"]
COLOURS = ["red", "yellow", "blue"]
PAINT = np.array([[0.86, 0.22, 0.20], [0.95, 0.78, 0.18], [0.22, 0.42, 0.90]])
D, GRID, HEADS, RECENT = 40, 16, 4, 4
WORDS = ["red", "yellow", "blue", "snail", "berry", "leaf", "stone"]


def shapes(o):
    """The parts of one object, painted in this order: (mask, colour). Coordinates are measured in the object's size."""
    u, v = (X - o["x"]) / o["s"], (Y - o["y"]) / o["s"]
    paint = PAINT[o["c"]]
    if o["k"] == 0:
        u = u * o["f"]
        body = ((u - 0.35) / 1.6) ** 2 + ((v - 0.85) / 0.38) ** 2 < 1
        body |= (u - 1.65) ** 2 + (v - 0.35) ** 2 < 0.2
        shell = u**2 + v**2 < 1
        spot = (u + 0.1) ** 2 + (v + 0.05) ** 2 < 0.2
        return [(body, [0.80, 0.62, 0.45]), (shell, paint), (spot, [0.98, 0.95, 0.86])]
    if o["k"] == 1:
        return [(u**2 + v**2 < 1, paint), ((u / 0.65) ** 2 + ((v + 0.85) / 0.35) ** 2 < 1, [0.16, 0.36, 0.14])]
    a, b = u * np.cos(o["a"]) + v * np.sin(o["a"]), v * np.cos(o["a"]) - u * np.sin(o["a"])
    if o["k"] == 2:
        leaf = (a / 1.9) ** 2 + (b / 0.95) ** 2 < 1
        return [(leaf, paint * 0.85), (leaf & (abs(b) < 0.09), paint * 0.55)]
    return [((a / 1.3) ** 2 + (b / 0.9) ** 2 < 1, [0.55, 0.55, 0.58])]


def render(objects, seed):
    """Paint the objects back to front. Returns the picture and, per object, the visible masks from whole to smallest part."""
    grass = 0.05 * np.sin(0.7 * X + 1.1 * Y + seed) + 0.04 * np.sin(1.9 * X - 1.3 * Y + 2 * seed)
    image = np.array([0.40, 0.55, 0.32]) + grass[..., None]
    masks = []
    for o in objects:
        parts = shapes(o)
        light = 1 - 0.12 * (Y - o["y"]) / o["s"]
        whole = np.zeros((SIZE, SIZE), bool)
        for m, colour in parts:
            image[m] = (np.array(colour) * light[..., None])[m]
            whole |= m
        for old in masks:
            for m in old:
                m &= ~whole
        mine = [whole]
        if o["k"] == 0:
            mine += [parts[1][0] | parts[2][0], parts[2][0].copy()]
        if o["k"] == 1:
            mine += [parts[1][0].copy()]
        masks.append(mine)
    return image.clip(0, 1).astype(np.float32), masks


def random_object(rng, kind=None, colour=None):
    k = int(rng.choice(4, p=[0.45, 0.2, 0.2, 0.15])) if kind is None else kind
    c = int(rng.integers(3)) if colour is None else colour
    s = rng.uniform(4.5, 8) if k == 0 else rng.uniform(3.5, 7)
    return dict(k=k, c=c, x=rng.uniform(4, 60), y=rng.uniform(5, 58), s=s, f=int(rng.choice([-1, 1])), a=rng.uniform(0, np.pi))


def random_scene(rng):
    out = []
    for _ in range(rng.integers(2, 7)):
        for _ in range(8):  # prefer places that don't bury the others completely
            o = random_object(rng)
            if all((o["x"] - p["x"]) ** 2 + (o["y"] - p["y"]) ** 2 > (rng.uniform(0.6, 1.5) * (o["s"] + p["s"])) ** 2 for p in out):
                out.append(o)
                break
    return out


def random_clip(rng, frames, hide=False):
    """Walkers cross the picture, partly behind big leaves and stones. One list of objects per frame. hide: cover the first."""
    movers = []
    for i in range(rng.integers(2, 5)):
        o = random_object(rng, kind=int(rng.choice([0, 0, 0, 1])))
        if i == 1 and rng.random() < 0.4:
            o["k"], o["c"], o["s"] = movers[0]["k"], movers[0]["c"], movers[0]["s"] * rng.uniform(0.9, 1.1)
        o["vx"] = o["f"] * rng.uniform(0.3, 4) if o["k"] == 0 else rng.uniform(-3, 3)
        o["vy"], o["w"] = rng.uniform(-0.6, 0.6), rng.uniform(0, 6)
        o["x"] = 32 - o["vx"] * frames / 2 + rng.uniform(-22, 22)
        movers.append(o)
    covers = []
    for _ in range(rng.integers(0, 3)):
        o = random_object(rng, kind=int(rng.choice([2, 3])))
        o["s"] = rng.uniform(6, 12)
        if rng.random() < 0.7:
            m = movers[0]
            t = rng.uniform(2, frames)
            o["x"], o["y"] = m["x"] + m["vx"] * t, m["y"] + m["vy"] * t + rng.uniform(-3, 3)
        covers.append(o)
    if hide:
        m, t = movers[0], rng.uniform(2, frames)
        size = m["s"] * rng.uniform(1.3, 2)
        x, y = m["x"] + m["vx"] * t, m["y"] + m["vy"] * t + 2
        covers.append(dict(k=int(rng.choice([2, 2, 3])), c=int(rng.integers(3)), x=x, y=y, s=size, f=1, a=rng.uniform(-0.3, 0.3)))
    clip = []
    for t in range(frames):
        now = [{**m, "x": m["x"] + m["vx"] * t, "y": m["y"] + m["vy"] * t + 0.6 * np.sin(m["w"] + 1.3 * t)} for m in movers]
        clip.append(now + covers)
    return clip


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(D, D) for _ in range(4))

    def forward(self, q, k, v):
        def cut(x):
            return x.unflatten(-1, (HEADS, -1)).transpose(1, 2)

        x = F.scaled_dot_product_attention(cut(self.q(q)), cut(self.k(k)), cut(self.v(v)))
        return self.o(x.transpose(1, 2).flatten(2))


def mlp(wide=2 * D, out=D):
    return nn.Sequential(nn.Linear(D, wide), nn.ReLU(), nn.Linear(wide, out))


class Norm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class Block(nn.Module):
    """Tokens talk to each other, then (optionally) read from somewhere else, then think."""

    def __init__(self, cross=True):
        super().__init__()
        self.n1, self.own = nn.LayerNorm(D), Attention()
        if cross:
            self.n2, self.read = nn.LayerNorm(D), Attention()
        self.n3, self.think = nn.LayerNorm(D), mlp()

    def forward(self, x, pos, memory=None, memory_pos=0):
        y = self.n1(x)
        x = x + self.own(y + pos, y + pos, y)
        if memory is not None:
            x = x + self.read(self.n2(x) + pos, memory + memory_pos, memory)
        return x + self.think(self.n3(x))


class Encoder(nn.Module):
    """The heavy half: runs once per picture. 64 x 64 pixels become a 16 x 16 map of D numbers."""

    def __init__(self):
        super().__init__()
        self.c1, self.c2, self.c3 = nn.Conv2d(3, 8, 3, 1, 1), nn.Conv2d(8, 32, 3, 2, 1), nn.Conv2d(32, D, 3, 2, 1)
        self.n1, self.n2, self.n3 = Norm2d(8), Norm2d(32), nn.LayerNorm(D)
        self.blocks = nn.ModuleList(Block(cross=False) for _ in range(3))

    def forward(self, image, pos):
        fine = F.relu(self.n1(self.c1(image)))
        middle = F.relu(self.n2(self.c2(fine)))
        x = self.c3(middle).flatten(2).transpose(1, 2)
        for block in self.blocks:
            x = block(x, pos)
        return self.n3(x), middle, fine


class TwoWay(nn.Module):
    """One decoder layer: tokens read the picture, then the picture reads the tokens."""

    def __init__(self):
        super().__init__()
        self.block = Block()
        self.n4, self.n5, self.back = nn.LayerNorm(D), nn.LayerNorm(D), Attention()
        self.n6 = nn.LayerNorm(D)

    def forward(self, tokens, first, picture, pos):
        tokens = self.block(tokens, first, self.n6(picture), pos)
        t = self.n5(tokens)
        return tokens, picture + self.back(self.n4(picture) + pos, t + first, t)


class Decoder(nn.Module):
    """The light half. Tokens: 0 score, 1 visible, 2 one answer, 3-5 three answers, 6 the average."""

    def __init__(self):
        super().__init__()
        self.out = nn.Parameter(torch.randn(7, D) * 0.5)
        self.layers = nn.ModuleList(TwoWay() for _ in range(2))
        self.n, self.np = nn.LayerNorm(D), nn.LayerNorm(D)
        self.up1, self.up2 = nn.Linear(D, 32), nn.Linear(32, 8)
        self.skip1, self.skip2 = nn.Linear(32, 32), nn.Linear(8, 8)
        self.u1, self.u2 = Norm2d(32), nn.Linear(8, 8)
        self.weights, self.score, self.visible = mlp(D, 8), mlp(D, 4), mlp(D, 1)

    def forward(self, picture, pos, prompts, middle, fine):
        tokens = first = torch.cat([self.out.expand(len(picture), -1, -1), prompts], 1)
        for layer in self.layers:
            tokens, picture = layer(tokens, first, picture, pos)
        tokens = self.n(tokens)
        x = self.up1(self.np(picture)).transpose(1, 2).unflatten(2, (GRID, GRID))
        x = F.interpolate(x, scale_factor=2, mode="bilinear") + lin(self.skip1, middle)
        x = lin(self.up2, F.relu(self.u1(x)))
        x = lin(self.u2, F.relu(F.interpolate(x, scale_factor=2, mode="bilinear") + lin(self.skip2, fine)))
        masks = torch.einsum("btc,bchw->bthw", self.weights(tokens[:, 2:7]), x)
        return masks, self.score(tokens[:, 0]).sigmoid(), self.visible(tokens[:, 1])[:, 0], tokens[:, 2:6]


def lin(layer, x):
    return layer(x.movedim(1, -1)).movedim(-1, 1)


class TinySAM(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("waves", torch.randn(2, D // 2))
        self.encoder, self.decoder = Encoder(), Decoder()
        self.label = nn.Embedding(5, D)  # 0 not this, 1 this, 2 top-left, 3 bottom-right, 4 empty
        # SAM 2: memory
        self.no_memory = nn.Parameter(torch.zeros(D))
        self.mask_in, self.frame_in, self.fuse = nn.Linear(16, D), nn.Linear(D, D), mlp()
        self.hidden = nn.Parameter(torch.zeros(D))
        self.slot = nn.Embedding(RECENT + 1, D)  # 0 the prompted frame, 1 the last frame, 2 the one before ...
        self.recall = nn.ModuleList(Block() for _ in range(2))
        self.nm, self.nr = nn.LayerNorm(D), nn.LayerNorm(D)
        nn.init.eye_(self.frame_in.weight)  # start by simply remembering the map
        nn.init.normal_(self.slot.weight, std=0.1)
        for block in self.recall:  # start by copying from places that look alike
            for layer, size in ((block.read.q, 2), (block.read.k, 2), (block.read.v, 1), (block.read.o, 0.5)):
                layer.weight.data = size * torch.eye(D)
        # SAM 3: concepts
        self.word = nn.Embedding(len(WORDS) + 1, D)
        self.fusion = nn.ModuleList(Block() for _ in range(2))
        self.presence, self.pool, self.nf = nn.Parameter(torch.randn(1, 1, D)), Attention(), nn.LayerNorm(D)
        self.is_there, self.match, self.box = mlp(D, 1), mlp(D, 1), mlp(D, 4)

    def place(self, xy):
        """Turn a place (0..1, 0..1) into D waves, so that nearby places get similar vectors."""
        a = 2 * math.pi * (2 * xy - 1) @ self.waves
        return torch.cat([a.sin(), a.cos()], -1)

    def grid(self):
        c = (torch.arange(GRID) + 0.5) / GRID
        return self.place(torch.stack(torch.meshgrid(c, c, indexing="xy"), -1).flatten(0, 1))[None]

    def encode(self, image):
        return self.encoder(image.movedim(-1, 1) * 2 - 1, self.grid())

    def prompt(self, xy, label):
        return self.label(label) + self.place(xy) * (label < 4)[..., None]

    def decode(self, picture, prompts, middle, fine):
        return self.decoder(picture, self.grid(), prompts, middle, fine)

    def remember(self, picture, mask, visible):
        """Memory encoder: the picture's own map, stamped with where the object was."""
        patches = F.pixel_unshuffle(mask.sigmoid()[:, None], 4).flatten(2).transpose(1, 2)
        x = self.mask_in(patches) + self.frame_in(picture)
        x = self.nr(x + self.fuse(x))
        return x + self.hidden * (visible < 0)[:, None, None]

    def attend(self, picture, bank):
        """Memory attention. bank: list of (map, pointer, slot number)."""
        if not bank:
            return picture + self.no_memory
        pos, zero = self.grid(), torch.zeros(1, 1, D)
        memory = torch.cat([torch.cat([m, p[:, None]], 1) + self.slot.weight[s] for m, p, s in bank], 1)
        where = torch.cat([torch.cat([pos, zero], 1) for _ in bank], 1)
        for block in self.recall:
            picture = block(picture, pos, memory, where)
        return self.nm(picture)

    def track(self, frames, clicks):
        """One frame at a time. clicks: {frame number: (places from 0 to 1, labels)}, batch of 1."""
        mine, recent, out = [], [], []
        for t, image in enumerate(frames):
            picture, middle, fine = self.encode(image[None])
            bank = mine + [(m, p, age + 1) for age, (m, p) in enumerate(recent)]
            empty = torch.zeros(1, 4, 2), torch.full((1, 4), 4)
            xy, label = clicks.get(t, empty)
            seen = self.attend(picture, bank)
            masks, score, visible, pointers = self.decode(seen, self.prompt(xy, label), middle, fine)
            single = t in clicks and (label < 4).sum() == 1 and not bank
            k = 1 + score[0, 1:].argmax() if single else 0
            mask = masks[:, k] if visible > 0 or t in clicks else torch.full_like(masks[:, 0], -10)
            memory = self.remember(picture, mask, visible), pointers[:, k]
            if t in clicks:
                mine.append((*memory, 0))  # your frames stay for good
            else:
                recent = [memory, *recent][:RECENT]  # the oldest one leaves
            out.append(mask[0] > 0)
        return out

    def find(self, picture, words):
        """Is the phrase here at all? Which places hold the centre of a match, and what is its box?"""
        w, pos = self.word(words), self.grid()
        x = picture
        for block in self.fusion:
            x = block(x, pos, w)
        x = self.nf(x)
        there = self.is_there(self.pool(self.presence.expand(len(x), -1, -1) + w.mean(1, True), x, x))[:, 0, 0]
        return there, self.match(x)[..., 0], self.box(x).sigmoid()


def overlap(a, b):
    return ((a & b).sum((-1, -2)) + 1e-6) / ((a | b).sum((-1, -2)) + 1e-6)


def mask_loss(scores, truth):
    """Focal and dice loss, 20 to 1."""
    p = scores.sigmoid()
    right = p * truth + (1 - p) * (1 - truth)
    focal = ((1 - right) ** 2 * F.binary_cross_entropy_with_logits(scores, truth, reduction="none")).mean((-1, -2))
    dice = 1 - (2 * (p * truth).sum((-1, -2)) + 1) / (p.sum((-1, -2)) + truth.sum((-1, -2)) + 1)
    return 20 * focal + dice


def answer_loss(masks, score, truth, single):
    """masks: 4 per question (0: clear question, 1-3: one click). single: was it just one click?"""
    each = mask_loss(masks[:, :4], truth[:, None].expand(-1, 4, -1, -1))
    loss = torch.where(single, each[:, 1:].min(1).values, each[:, 0])  # one click: only the best counts
    real = overlap(masks[:, :4] > 0, truth[:, None] > 0.5)
    return loss + ((score - real) ** 2).mean(1)  # the model learns to mark its own work


def phrase_loss(there, match, box, is_there, is_centre, true_box):
    loss = F.binary_cross_entropy_with_logits(there, is_there)
    on = is_there == 1  # the finders only learn from pictures where the phrase fits
    ce = F.binary_cross_entropy_with_logits(match[on], is_centre[on], reduction="none")
    loss = loss + 4 * ((1 - (-ce).exp()) ** 2 * ce).sum() / is_centre.sum().clamp(min=1)
    centre = is_centre == 1
    return loss + 5 * (box[centre] - true_box[centre]).abs().sum(-1).mean() if centre.any() else loss


def next_click(xy, label, scores, truth):
    """Put one more click inside the current mistake: 1 if something is missing, 0 if there is too much."""
    wrong = ((scores > 0) != (truth > 0.5)).flatten(1).float()
    where = torch.multinomial(wrong + 1e-9, 1)[:, 0]
    rows, used = torch.arange(len(xy)), (label < 4).sum(1)
    xy, label = xy.clone(), label.clone()
    xy[rows, used] = torch.stack([where % SIZE + 0.5, where // SIZE + 0.5], 1) / SIZE
    label[rows, used] = truth.flatten(1)[rows, where].long()
    return xy, label


def box_of(mask):
    y, x = np.nonzero(mask)
    return np.array([x.min(), y.min(), x.max() + 1, y.max() + 1], np.float32) / SIZE


def ask(rng, choices):
    """Pick a mask, then a click inside it or its box. A click may mean any part that contains it."""
    mask = choices[rng.integers(len(choices))]
    if rng.random() < 0.35:
        a, b, c, d = box_of(mask)
        return mask, [[a, b, 2], [c, d, 3], [0, 0, 4], [0, 0, 4]]
    y, x = (int(v[0]) for v in (rng.permutation(np.argwhere(mask))[:1]).T)
    meant = [m for m in choices if m[y, x]]
    return meant[rng.integers(len(meant))], [[(x + 0.5) / SIZE, (y + 0.5) / SIZE, 1]] + [[0, 0, 4]] * 3


def picture_batch(rng, n=20, questions=3):
    images, truths, prompts, phrases, there, centres, boxes = [], [], [], [], [], [], []
    while len(images) < n:
        objects = random_scene(rng)
        image, masks = render(objects, rng.uniform(0, 6))
        seen = [i for i, m in enumerate(masks) if m[0].sum() >= 20]
        if not seen:
            continue
        images.append(image)
        for _ in range(questions):
            truth, prompt = ask(rng, [m for m in masks[rng.choice(seen)] if m.sum() >= 6])
            truths.append(truth)
            prompts.append(prompt)
        kind, colour = int(rng.integers(4)), int(rng.integers(4))  # colour 3: any
        fits = [i for i, o in enumerate(objects) if o["k"] == kind and (colour == 3 or kind == 3 or o["c"] == colour) and i in seen]
        phrases.append([7 if colour == 3 or kind == 3 else colour, 3 + kind])
        there.append(float(len(fits) > 0))
        centre, box = np.zeros(GRID**2, np.float32), np.zeros((GRID**2, 4), np.float32)
        for i in fits:
            b = box_of(masks[i][0])
            cell = int((b[1] + b[3]) / 2 * GRID) * GRID + int((b[0] + b[2]) / 2 * GRID)
            centre[cell], box[cell] = 1, b
        centres.append(centre)
        boxes.append(box)
    out = [torch.tensor(np.array(v)) for v in (images, truths, prompts, phrases, there, centres, boxes)]
    return [v.float() if v.is_floating_point() or v.dtype == torch.bool else v for v in out]


def train_pictures(net, steps, rng):
    """Stage 1: clicks, boxes and phrases on single pictures."""
    adam = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(adam, 1.5e-3, total_steps=steps, pct_start=0.08)
    for step in range(steps):
        image, truth, prompt, words, there, centre, box = picture_batch(rng)
        n = len(truth) // len(image)
        picture, middle, fine = net.encode(image)  # once per picture ...
        many = [v.repeat_interleave(n, 0) for v in (net.attend(picture, []), middle, fine)]
        xy, label, loss = prompt[..., :2], prompt[..., 2].long(), 0
        for click in range(2):  # ... many questions, each with a correction
            masks, score, visible, _ = net.decode(many[0], net.prompt(xy, label), *many[1:])
            single = (label < 4).sum(1) == 1
            loss = loss + answer_loss(masks, score, truth, single).mean() + 0.2 * F.softplus(-visible).mean()
            if click == 0:
                loss = loss + 3 * F.binary_cross_entropy_with_logits(masks[single, 4], truth[single])  # the averaged answer
                best = torch.where(single, 1 + score[:, 1:].argmax(1), 0)
                xy, label = next_click(xy, label, masks[torch.arange(len(masks)), best].detach(), truth)
        loss = loss / 2 + 0.5 * phrase_loss(*net.find(picture, words), there, centre, box)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        adam.step()
        adam.zero_grad()
        plan.step()
        if step % 100 == 0:
            print(f"pictures {step}: loss {loss.item():.2f}, IoU {overlap(masks[:, 0] > 0, truth > 0.5).mean():.2f}", flush=True)


def train_stamp(net, steps, rng):
    """Stage 2: stamp the true mask onto the map and ask for it back. Memory needs a decoder that reads stamps."""
    adam = torch.optim.AdamW([{"params": net.mask_in.parameters(), "lr": 4e-3}, {"params": net.decoder.parameters(), "lr": 7e-4}])
    for step in range(steps):
        image, truth, *_ = picture_batch(rng, questions=1)
        with torch.no_grad():
            picture, middle, fine = net.encode(image)
        stamp = net.mask_in(F.pixel_unshuffle(truth[:, None], 4).flatten(2).transpose(1, 2))
        nothing = net.prompt(torch.zeros(len(truth), 4, 2), torch.full((len(truth), 4), 4))
        masks, *_ = net.decode(net.attend(picture, []) + stamp, nothing, middle, fine)
        mask_loss(masks[:, 0], truth).mean().backward()
        adam.step()
        adam.zero_grad()


def train_video(net, steps, rng, frames=8, n=8):
    """Stage 3: the encoder is frozen, memory and decoder learn from short clips, using the model's own masks as memory."""
    names = ("no_memory", "mask_in", "frame_in", "fuse", "hidden", "slot", "recall", "nm", "nr")
    memory = [p for k, p in net.named_parameters() if k.split(".")[0] in names]
    decoder = [*net.decoder.parameters(), *net.label.parameters()]
    adam = torch.optim.AdamW([{"params": memory}, {"params": decoder}], 1.5e-3, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(adam, [1.5e-3, 5e-4], total_steps=steps, pct_start=0.08)
    rows = torch.arange(n)
    for step in range(steps):
        clips, truths, prompts = [], [], []
        while len(clips) < n:
            seed, who = rng.uniform(0, 6), int(rng.integers(2))
            hide = len(clips) < n * 0.6  # show it many disappearances, or it never learns to say "hidden"
            shots = [render(objects, seed) for objects in random_clip(rng, frames, hide)]
            who = 0 if hide else who
            gone = any(s[1][who][0].sum() < 6 for s in shots)
            if shots[0][1][who][0].sum() >= 15 and (gone or not hide):
                clips.append(np.stack([s[0] for s in shots]))
                truths.append(np.stack([s[1][who][0] for s in shots]))
                prompts.append(ask(rng, [truths[-1][0]])[1])
        clip, truth, prompt = (torch.tensor(np.array(v)).float() for v in (clips, truths, prompts))
        mine, recent, loss, good = [], [], 0, []
        for t in range(frames):
            with torch.no_grad():
                picture, middle, fine = net.encode(clip[:, t])
            if t:
                prompt = torch.tensor([[[0.0, 0, 4]] * 4]).repeat(n, 1, 1)
            bank = mine + [(m, p, age + 1) for age, (m, p) in enumerate(recent)]
            xy, label = prompt[..., :2], prompt[..., 2].long()
            masks, score, visible, pointers = net.decode(net.attend(picture, bank), net.prompt(xy, label), middle, fine)
            there, single = truth[:, t].sum((1, 2)) >= 6, (label < 4).sum(1) == 1
            loss = loss + (answer_loss(masks, score, truth[:, t], single) * there).mean() + F.binary_cross_entropy_with_logits(visible, there.float())
            k = torch.where(single, 1 + mask_loss(masks[:, 1:4], truth[:, None, t].expand(-1, 3, -1, -1)).argmin(1), 0)
            mask = torch.where(visible[:, None, None] > 0, masks[rows, k], -10.0)
            new = net.remember(picture, mask, visible), pointers[rows, k]
            mine, recent = ([(*new, 0)], []) if t == 0 else (mine, [new, *recent][:RECENT])
            good.append(overlap(mask > 0, truth[:, t] > 0.5)[there].mean())
        (loss / frames).backward()
        nn.utils.clip_grad_norm_(memory + decoder, 1.0)
        adam.step()
        adam.zero_grad()
        plan.step()
        if step % 50 == 0:
            print(f"video {step}: loss {loss.item() / frames:.2f}, IoU on later frames {torch.stack(good[1:]).nanmean():.2f}", flush=True)


if __name__ == "__main__":
    long = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0  # try 0.05 first
    torch.manual_seed(0)
    model, numbers = TinySAM(), np.random.default_rng(0)
    train_pictures(model, int(3600 * long), numbers)
    train_stamp(model, 40, numbers)
    train_video(model, int(350 * long), numbers, frames=4)
    train_video(model, int(1900 * long), numbers)
    torch.save(model.state_dict(), "tiny_sam.pt")
'''.strip()
        + "\n"
    )
    return (CODE,)


@app.cell(hide_code=True)
def _(CODE):
    def _show(*starts):
        blocks = [b.strip("\n") for b in CODE.split("\n\n\n")]
        return "```python\n" + "\n\n\n".join(b for s in starts for b in blocks if b.startswith(s)) + "\n```"

    def _method(*names):
        body = next(b for b in CODE.split("\n\n\n") if b.strip("\n").startswith("class TinySAM"))
        parts = ["    def " + p.rstrip() for p in body.split("\n    def ")[1:]]
        return "```python\n" + "\n\n".join(dedent(p) for n in names for p in parts if p.startswith(f"    def {n}(")) + "\n```"

    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Clicks": mo.vstack(
                        [
                            mo.md("One click: only the best answer is corrected. The score learns the true IoU."),
                            mo.md(_show("def mask_loss", "def answer_loss")),
                        ]
                    ),
                    "Decoder": mo.vstack(
                        [
                            mo.md("Tokens read the map, the map reads the tokens, and a dot product makes the masks."),
                            mo.md(_show("class TwoWay", "class Decoder")),
                        ]
                    ),
                    "Memory": mo.vstack(
                        [
                            mo.md("Everything SAM 2 adds: write a memory, look back, and a loop over the frames."),
                            mo.md(_method("remember", "attend", "track")),
                        ]
                    ),
                    "Phrases": mo.vstack(
                        [
                            mo.md("The map reads the words. Then two questions: is it here, and which one?"),
                            mo.md(_method("find")),
                            mo.md(_show("def phrase_loss")),
                        ]
                    ),
                    "The real SAM 2": mo.md(r"""
                    From the [official repository](https://github.com/facebookresearch/sam2), shortened. Not run for this page: it needs a graphics card and downloaded weights.

                    ```python
                    import torch
                    from sam2.sam2_video_predictor import SAM2VideoPredictor

                    predictor = SAM2VideoPredictor.from_pretrained("facebook/sam2-hiera-large")

                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        state = predictor.init_state("my_video.mp4")
                        # one click on frame 0; label 1 means "this", 0 "not this"
                        predictor.add_new_points_or_box(state, frame_idx=0, obj_id=1, points=[[210, 350]], labels=[1])
                        for frame, ids, masks in predictor.propagate_in_video(state):
                            print(frame, (masks[0] > 0).sum())
                    ```
                    """),
                    "The real SAM 3": mo.md(r"""
                    From the [official repository](https://github.com/facebookresearch/sam3), shortened. Not run for this page: you must request access to the weights.

                    ```python
                    from PIL import Image
                    from sam3.model.sam3_image_processor import Sam3Processor
                    from sam3.model_builder import build_sam3_image_model

                    processor = Sam3Processor(build_sam3_image_model())
                    state = processor.set_image(Image.open("garden.jpg"))  # heavy, once
                    found = processor.set_text_prompt(state=state, prompt="red snail")  # light, per phrase
                    print(len(found["masks"]), found["boxes"], found["scores"])
                    ```
                    """),
                }
            ),
            mo.download(CODE.encode(), "tiny_sam.py", label="tiny_sam.py (garden, model and training)"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def match(tracks, found):
            # tracks: {number: mask}, found: [mask, ...]. A mask is a set of pixels.
            # Return {number: mask} for this frame: a found mask keeps the number of
            # the track it overlaps with IoU above 1/2, or else gets a new number.
            result = {}
            for i, mask in enumerate(found):
                result[i + 1] = mask
            return result
        """).strip(),
        language="python",
        debounce=True,
    )
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _a, _b, _c = set(range(10)), set(range(20, 30)), set(range(40, 50))
    _near = set(range(2, 12))  # IoU with _a: 8 / 12
    _half = set(range(5, 15))  # IoU with _a: 5 / 15
    _calls = [({1: _a, 2: _b}, [_b, _near]), ({1: _a}, [_a, _c]), ({1: _a}, [_half]), ({}, [_a, _b]), ({4: _a}, [])]
    try:
        _got = run_reader_code(editor.value, "match", _calls)
        _new = [k for k, v in _got[1].items() if v == _c]
        _good = [
            (_got[0] == {1: _near, 2: _b}, "numbers follow the snails, not the order in the list"),
            (_got[1].get(1) == _a and len(_got[1]) == 2 and _new != [1], "a newcomer gets a new number"),
            (len(_got[2]) == 1 and 1 not in _got[2], "an IoU of 1/3 is not enough to keep a number"),
            (len(_got[3]) == 2 and list(_got[3].values()) == [_a, _b], "it works on the first frame, without any tracks"),
            (_got[4] == {}, "nothing found, nothing returned"),
        ]
        _ok = all(g for g, _ in _good)
        _say = (
            ("**All right.** You wrote the heart of section 5." if _ok else "**Not yet.**")
            + "\n\n"
            + "\n".join(f"- {'✓' if g else '✗'} {t}" for g, t in _good)
        )
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        _ok, _say = False, f"{type(error).__name__}: {error}"
    mo.vstack(
        [
            mo.md(
                "## Your turn\nGive found snails the right numbers. For sets, `a & b` is the overlap and `a | b` the union. Click outside the box to test."
            ),
            editor,
            mo.callout(mo.md(_say), kind="success" if _ok else "warn"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Which part would you add to fix this?",
            left=[
                "One click gives a blurry mix of shell and snail",
                "Every extra click takes as long as the first",
                "The mask jumps to a leaf when the snail goes behind it",
                "“Blue snail” marks a red snail when there is no blue one",
                "Snail numbers change from frame to frame",
            ],
            right=[
                "a presence token",
                "a follower, matched to the finder by IoU",
                "three answers, correct only the best",
                "a memory bank and an “is it visible?” output",
                "keep the picture's map, repeat only the light half",
            ],
            correct_matches={0: 2, 1: 4, 2: 3, 3: 0, 4: 1},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Sources and limits": mo.md("""
            - SAM 1: [Segment Anything](https://arxiv.org/abs/2304.02643), [code](https://github.com/facebookresearch/segment-anything).
            - SAM 2: [Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714), [code](https://github.com/facebookresearch/sam2).
            - SAM 3: [Segment Anything with Concepts](https://arxiv.org/abs/2511.16719), [code, with SAM 3.1](https://github.com/facebookresearch/sam3).

            All quoted measurements are the authors' own.

            **Limits of the toy.** 217,000 numbers against 848 million in SAM 3, and it only ever saw drawn gardens. It takes at most four clicks, remembers 4 recent frames instead of 6, and doesn't take masks as prompts. It follows only moderately well: on 16-frame test clips its masks had an average IoU of 0.57 while the object was visible, against 0.46 for repeating the first click. It noticed 22 of 24 hidden frames.
            Its first layers are plain filters (convolutions). Like SAM 2, its decoder also gets fine detail straight from the encoder, which SAM 1 lacks.
            """)
        }
    )
    return


if __name__ == "__main__":
    app.run()
