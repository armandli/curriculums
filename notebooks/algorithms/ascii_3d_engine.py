# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "altair",
#     "anywidget",
#     "marimo",
#     "marimo-learn",
#     "pandas",
#     "traitlets",
#     "wigglystuff",
# ]
#
# [tool.curriculum]
# title = "Build a 3D engine that draws with letters"
# summary = "Turn triangles into a house made of letters: every step of a 3D engine and why it's needed, fast C++, then colour, shadows and ray tracing."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Build a 3D engine that draws with letters")

with app.setup:
    import math
    import sys
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget, OrderingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = the object, green = a second surface, orange = light,
    # violet = the eye and depth, red = wrong or wasted, grey = the rest.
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
    const C = { grey: "#8a8f98", object: "#257de0", other: "#0f9d76", light: "#e8650a", eye: "#8b5cf6", bad: "#e5383b" };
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
    const wrap = (x, y, text, chars, more = {}) => {
      const g = make("text", { x, y, ...more }); let row = "", n = 0;
      const put = () => { g.append(make("tspan", { x, dy: n++ ? 15 : 0 }, row)); row = ""; };
      text.split(" ").forEach(w => { if ((row + " " + w).length > chars) put(); row = row ? row + " " + w : w; }); put(); g.rows = n; return g;
    };
    // The engine of ascii3d.hpp, with switches to leave parts out. `log` counts the cells looked at.
    const HOUSE = { points: [
      [-1, -1, -0.8], [1, -1, -0.8], [1, 0.2, -0.8], [-1, 0.2, -0.8], [-1, -1, 0.8], [1, -1, 0.8],
      [1, 0.2, 0.8], [-1, 0.2, 0.8], [-1, 1, 0], [1, 1, 0], [0.4, 0.3, -0.55], [0.75, 0.3, -0.55],
      [0.75, 1.25, -0.55], [0.4, 1.25, -0.55], [0.4, 0.3, -0.2], [0.75, 0.3, -0.2], [0.75, 1.25, -0.2], [0.4, 1.25, -0.2]],
    triangles: [
      [0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [0, 4, 7], [0, 7, 3], [3, 7, 8],
      [1, 2, 6], [1, 6, 5], [2, 9, 6], [3, 8, 9], [3, 9, 2], [7, 6, 9], [7, 9, 8], [10, 13, 12], [10, 12, 11],
      [14, 15, 16], [14, 16, 17], [10, 14, 17], [10, 17, 13], [11, 12, 16], [11, 16, 15], [13, 17, 16], [13, 16, 12]] };
    const RAMP = ".-:*+=%#@";
    const minus = (a, b) => a.map((v, i) => v - b[i]), dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const unit = a => { const n = Math.sqrt(dot3(a, a)) || 1; return a.map(v => v / n); };
    const ALL = { divide: 1, shape: 1, clip: 1, cull: 1, depth: 1, light: 1, box: 1, solve: 1 };
    const place = (p, v) => {
      const c = Math.cos(v.yaw), s = Math.sin(v.yaw), C = Math.cos(v.pitch), S = Math.sin(v.pitch), z = c * p[2] - s * p[0];
      return [c * p[0] + s * p[2], C * p[1] - S * z, S * p[1] + C * z + v.distance];
    };
    const project = (p, v, W, H, on) => { const q = 1 / (on.divide ? p[2] : 4); return [W / 2 + v.zoom * p[0] * q * H / 2 * (on.shape ? 2 : 1), H / 2 - v.zoom * p[1] * q * H / 2, 1 / p[2]]; };
    const edge = (a, b, x, y) => (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
    const clipNear = t => {
      const out = [];
      t.forEach((p, i) => { const q = t[(i + 1) % 3]; if (p[2] >= .1) out.push(p); if ((p[2] >= .1) !== (q[2] >= .1)) { const k = (.1 - p[2]) / (q[2] - p[2]); out.push(p.map((c, j) => c + k * (q[j] - c))); } });
      return out;
    };
    const draw3d = (mesh, v, W, H, on = ALL, name = null, log = null) => {
      const depth = new Float64Array(W * H), out = new Array(W * H).fill(" "), seen = mesh.points.map(p => place(p, v)), sun = unit(v.sun);
      mesh.triangles.forEach((t, id) => {
        const [a, b, c] = t.map(i => seen[i]), n = cross(minus(b, a), minus(c, a)), back = dot3(n, a) >= 0;
        if (on.cull && back) return;
        const bright = .1 + .9 * Math.max(0, dot3(unit(n), sun) * (back ? -1 : 1)), letter = name ? name(id) : on.light ? RAMP[clamp(Math.floor(bright * 9), 0, 8)] : "#";
        const cut = on.clip ? clipNear([a, b, c]) : [a, b, c];
        for (let k = 2; k < cut.length; k++) {
          let [A, B, D] = [cut[0], cut[k - 1], cut[k]].map(p => project(p, v, W, H, on)), area = edge(A, B, D[0], D[1]);
          if (area < 0 && !(on.cull && on.clip)) { [B, D] = [D, B]; area = -area; }
          if (!(area > 0)) continue;
          const cell = (x, size) => Math.floor(clamp(x, 0, size)), xs = [A[0], B[0], D[0]], ys = [A[1], B[1], D[1]];
          const x0 = on.box ? cell(Math.min(...xs), W) : 0, x1 = on.box ? cell(Math.max(...xs) + 1, W) : W, y0 = on.box ? cell(Math.min(...ys), H) : 0, y1 = on.box ? cell(Math.max(...ys) + 1, H) : H;
          for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
            const wa = edge(B, D, x + .5, y + .5), wb = edge(D, A, x + .5, y + .5), wc = edge(A, B, x + .5, y + .5), hit = wa >= 0 && wb >= 0 && wc >= 0, i = y * W + x;
            if (log && (hit || !on.solve)) log[i]++;
            if (!hit) continue;
            const z = (wa * A[2] + wb * B[2] + wc * D[2]) / area;
            if (!on.depth || z > depth[i]) { depth[i] = z; out[i] = letter; }
          }
        }
      });
      return out;
    };
    const DONUT = (() => {
      const N = 30, M = 15, points = [], triangles = [];
      for (let i = 0; i < N; i++) for (let j = 0; j < M; j++) {
        const u = 2 * Math.PI * i / N, v = 2 * Math.PI * j / M, r = 1 + .45 * Math.cos(v), k = (i + 1) % N, l = (j + 1) % M;
        points.push([r * Math.cos(u), r * Math.sin(u), .45 * Math.sin(v)]);
        triangles.push([i * M + j, k * M + j, k * M + l], [i * M + j, k * M + l, i * M + l]);
      }
      return { points, triangles };
    })();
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
    .bd pre { font: 11px/1.2 "DejaVu Sans Mono", Menlo, Consolas, monospace; margin: 0; padding: 8px 10px; width: max-content; max-width: 100%;
      box-sizing: border-box; overflow: hidden; background: #14181d; color: #e8edf2; border-radius: 8px; cursor: grab; touch-action: pan-y; user-select: none; }
    """

    # The coloured engine, for the last three sections.
    STUDIO_JS = """
    // The engine of studio.hpp, with switches. `count` collects the triangle tests of the rays.
    const plus = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]];
    const COLORS = { wall: [.93, .8, .56], glass: [.36, .68, .95], door: [.72, .4, .22], roof: [.9, .36, .27], roof2: [.66, .22, .19], brick: [.72, .72, .76], grass: [.45, .8, .42], grass2: [.16, .5, .32], red: [.96, .32, .42], white: [.97, .97, .97] };
    const garden = (around = 16, down = 8) => {
      const K = COLORS, wall = [...("............".repeat(6) + ".ooo....ooo..ooo.##.ooo..ooo.##.ooo......##..........##..........##.....")].map(c => c === "o" ? K.glass : c === "#" ? K.door : K.wall);
      const paints = [{ w: 2, h: 2, c: [K.grass, K.grass2, K.grass2, K.grass], m: 0 }, { w: 12, h: 12, c: wall, m: 0 }, { w: 1, h: 2, c: [K.roof, K.roof2], m: 0 }, { w: 1, h: 1, c: [K.brick], m: 0 }, { w: 2, h: 1, c: [K.red, K.white], m: .7 }];
      const tris = [], g = 2.4, add = (at, u, v, paint, normal) => { const n = unit(cross(minus(at[1], at[0]), minus(at[2], at[0]))); tris.push({ at: at.map(p => [p[0], p[1] + .3, p[2]]), u, v, paint, face: n, normal: normal || [n, n, n] }); };
      [[[-g, -1, -g], [-g, -1, g], [g, -1, g]], [[-g, -1, -g], [g, -1, g], [g, -1, -g]]].forEach(t => add(t, t.map(p => (p[0] + g) / 1.2), t.map(p => (p[2] + g) / 1.2), 0));
      HOUSE.triangles.forEach(t => {
        const p = t.map(i => HOUSE.points[i]), n = unit(cross(minus(p[1], p[0]), minus(p[2], p[0]))), roof = t[0] < 10 && n[1] > .1;
        add(p.map(q => plus(q, [-.8, 0, .4])), p.map(q => Math.abs(n[0]) > .5 ? (q[2] + .8) / 1.6 : (q[0] + 1) / 2), p.map(q => roof ? 4 * q[1] : (q[1] + 1) / 2), t[0] >= 10 ? 3 : roof ? 2 : 1);
      });
      const corner = (i, j) => { const a = 2 * Math.PI * i / around, h = Math.PI * j / down, n = [Math.sin(h) * Math.cos(a), Math.cos(h), Math.sin(h) * Math.sin(a)]; return { n, p: plus([1.25, -.35, -1.05], n, .65), u: 4 * i / around }; };
      for (let i = 0; i < around; i++) for (let j = 0; j < down; j++) [[[i, j], [i + 1, j + 1], [i, j + 1]], [[i, j], [i + 1, j], [i + 1, j + 1]]].forEach((t, k) => {
        if (k ? j > 0 : j < down - 1) { const q = t.map(([a, b]) => corner(a, b)); add(q.map(c => c.p), q.map(c => c.u), [0, 0, 0], 4, q.map(c => c.n)); }
      });
      return { tris, paints };
    };
    const makeTree = tris => {
      const order = tris.map((_, i) => i), boxes = [], build = (first, last) => {
        const low = [1 / 0, 1 / 0, 1 / 0], high = [-1 / 0, -1 / 0, -1 / 0], me = boxes.length;
        for (let k = first; k < last; k++) for (const p of tris[order[k]].at) for (let q = 0; q < 3; q++) { low[q] = Math.min(low[q], p[q]); high[q] = Math.max(high[q], p[q]); }
        const box = { low, high, first: 0, last: 0, skip: 0 }; boxes.push(box);
        if (last - first <= 2) { box.first = first; box.last = last; } else {
          const s = minus(high, low), q = s[0] >= s[1] && s[0] >= s[2] ? 0 : s[1] >= s[2] ? 1 : 2, mid = i => tris[i].at[0][q] + tris[i].at[1][q] + tris[i].at[2][q], half = (first + last) >> 1;
          order.splice(first, last - first, ...order.slice(first, last).sort((a, b) => mid(a) - mid(b))); build(first, half); build(half, last);
        }
        boxes[me].skip = boxes.length;
      };
      build(0, tris.length); return { order, boxes };
    };
    const meet = (from, dir, t, id, best) => {
      const [A, B, D] = t.at, x1 = B[0] - A[0], y1 = B[1] - A[1], z1 = B[2] - A[2], x2 = D[0] - A[0], y2 = D[1] - A[1], z2 = D[2] - A[2];
      const nx = y1 * z2 - z1 * y2, ny = z1 * x2 - x1 * z2, nz = x1 * y2 - y1 * x2, slope = nx * dir[0] + ny * dir[1] + nz * dir[2];
      if (slope >= 0) return false;
      const sx = from[0] - A[0], sy = from[1] - A[1], sz = from[2] - A[2], z = -(nx * sx + ny * sy + nz * sz) / slope;
      if (z <= 0 || z >= best.z) return false;
      const qx = sy * dir[2] - sz * dir[1], qy = sz * dir[0] - sx * dir[2], qz = sx * dir[1] - sy * dir[0], b = -(x2 * qx + y2 * qy + z2 * qz) / slope, c = (x1 * qx + y1 * qy + z1 * qz) / slope;
      if (b < 0 || c < 0 || b + c > 1) return false;
      best.id = id; best.z = z; best.b = b; best.c = c; return true;
    };
    const makeStudio = scene => {
      const { tris, paints } = scene, { order, boxes } = makeTree(tris); let map = null, sun, side, up;
      const reach = Math.sqrt(Math.max(...tris.flatMap(t => t.at.map(p => dot3(p, p)))));
      const seen = p => [map.n / 2 * (1 + dot3(p, side) / reach), map.n / 2 * (1 + dot3(p, up) / reach), dot3(p, sun)];
      const light = (dir, n) => {  // the sun's own depth buffer
        const key = dir + "|" + n; if (map && map.key === key) return;
        sun = unit(dir); side = unit(cross(Math.abs(sun[1]) < .9 ? [0, 1, 0] : [1, 0, 0], sun)); up = cross(sun, side); map = { key, n, h: new Float64Array(n * n).fill(-1 / 0) };
        for (const t of tris) if (dot3(t.face, sun) > 0) {
          const [a, b, c] = t.at.map(seen), area = edge(a, b, c[0], c[1]), cell = v => Math.floor(clamp(v, 0, n)); if (!area) continue;
          for (let y = cell(Math.min(a[1], b[1], c[1])); y < cell(Math.max(a[1], b[1], c[1]) + 1); y++) for (let x = cell(Math.min(a[0], b[0], c[0])); x < cell(Math.max(a[0], b[0], c[0]) + 1); x++) {
            const wa = edge(b, c, x + .5, y + .5) / area, wb = edge(c, a, x + .5, y + .5) / area, wc = edge(a, b, x + .5, y + .5) / area;
            if (wa >= 0 && wb >= 0 && wc >= 0) map.h[y * n + x] = Math.max(map.h[y * n + x], wa * a[2] + wb * b[2] + wc * c[2]);
          }
        }
      };
      const trace = (from, dir, any, on, count) => {
        const best = { id: -1, z: 1 / 0, b: 0, c: 0 }; count.rays++;
        if (!on.tree) { for (let i = 0; i < tris.length; i++) { count.tests++; if (meet(from, dir, tris[i], i, best) && any) return best; } return best; }
        const inv = [1 / dir[0], 1 / dir[1], 1 / dir[2]];
        for (let i = 0; i < boxes.length;) {
          const box = boxes[i]; let near = 0, far = best.z; count.boxes++;
          for (let q = 0; q < 3; q++) { const a = (box.low[q] - from[q]) * inv[q], b = (box.high[q] - from[q]) * inv[q]; near = Math.max(near, Math.min(a, b)); far = Math.min(far, Math.max(a, b)); }
          if (!(near <= far)) { i = box.skip; continue; }
          for (let k = box.first; k < box.last; k++) { count.tests++; if (meet(from, dir, tris[order[k]], order[k], best) && any) return best; }
          i++;
        }
        return best;
      };
      const look = (hit, from, dir, on, bounces, count) => {
        const t = tris[hit.id], paint = paints[t.paint], w = [1 - hit.b - hit.c, hit.b, hit.c], mixed = k => w[0] * t[k][0] + w[1] * t[k][1] + w[2] * t[k][2];
        const normal = on.smooth ? unit([0, 1, 2].map(q => w[0] * t.normal[0][q] + w[1] * t.normal[1][q] + w[2] * t.normal[2][q])) : t.face, p = plus(plus(from, dir, hit.z), t.face, .001);
        let s = Math.max(0, dot3(normal, sun));
        if (s > 0 && on.shadows === "map") { const q = seen(p), x = clamp(Math.floor(q[0]), 0, map.n - 1), y = clamp(Math.floor(q[1]), 0, map.n - 1); if (map.h[y * map.n + x] > q[2] + on.margin) s = 0; }
        if (s > 0 && on.shadows === "rays" && trace(p, sun, true, on, count).id >= 0) s = 0;
        const u = mixed("u"), v = mixed("v"), x = Math.min(Math.floor((u - Math.floor(u)) * paint.w), paint.w - 1), y = Math.min(Math.floor((v - Math.floor(v)) * paint.h), paint.h - 1);
        const own = { color: on.picture ? paint.c[(paint.h - 1 - y) * paint.w + x] : paint.c[0], light: .1 + .9 * s, id: hit.id };
        if (!paint.m || bounces <= 0) return own;
        const away = plus(dir, normal, -2 * dot3(dir, normal)), next = trace(p, away, false, on, count), other = next.id < 0 ? { color: [.45, .62, .9], light: .3 } : look(next, p, away, on, bounces - 1, count);
        return { color: own.color.map((c, q) => c + paint.m * (other.color[q] - c)), light: own.light + paint.m * (other.light - own.light), id: hit.id };
      };
      const back = (p, v) => { const c = Math.cos(v.yaw), s = Math.sin(v.yaw), C = Math.cos(v.pitch), S = Math.sin(v.pitch), z = C * p[2] - S * p[1]; return [c * p[0] - s * z, C * p[1] + S * p[2], c * z + s * p[0]]; };
      const draw = (v, W, H, on) => {
        light(v.sun, on.map || 256); const count = { rays: 0, tests: 0, boxes: 0 }, hits = new Array(W * H).fill(null), eye = back([0, 0, -v.distance], v), ray = (x, y) => back([(x + .5 - W / 2) / (v.zoom * H), (H / 2 - y - .5) / (v.zoom * H / 2), 1], v);
        if (on.trace) { for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const h = trace(eye, ray(x, y), false, on, count); if (h.id >= 0) hits[y * W + x] = h; } }
        else tris.forEach((t, id) => {
          const p = t.at.map((q, k) => [...place(q, v), +(k === 1), +(k === 2)]); if (dot3(cross(minus(p[1], p[0]), minus(p[2], p[0])), p[0]) >= 0) return;
          const cut = clipNear(p).map(q => [W / 2 + v.zoom * q[0] / q[2] * H, H / 2 - v.zoom * q[1] / q[2] * H / 2, 1 / q[2], q[3], q[4]]);
          for (let k = 2; k < cut.length; k++) {
            const [a, b, c] = [cut[0], cut[k - 1], cut[k]], area = edge(a, b, c[0], c[1]), cell = (q, n) => Math.floor(clamp(q, 0, n)); if (!(area > 0)) continue;
            for (let y = cell(Math.min(a[1], b[1], c[1]), H); y < cell(Math.max(a[1], b[1], c[1]) + 1, H); y++) for (let x = cell(Math.min(a[0], b[0], c[0]), W); x < cell(Math.max(a[0], b[0], c[0]) + 1, W); x++) {
              const wa = edge(b, c, x + .5, y + .5) / area, wb = edge(c, a, x + .5, y + .5) / area, wc = edge(a, b, x + .5, y + .5) / area; if (wa < 0 || wb < 0 || wc < 0) continue;
              const q = wa * a[2] + wb * b[2] + wc * c[2], h = hits[y * W + x]; if (h && q * h.z <= 1) continue;
              // `correct` off: blend the weights straight on the screen, which is wrong.
              const m = k => on.correct ? (wa * a[k] * a[2] + wb * b[k] * b[2] + wc * c[k] * c[2]) / q : wa * a[k] + wb * b[k] + wc * c[k];
              hits[y * W + x] = { id, z: 1 / q, b: m(3), c: m(4) };
            }
          }
        });
        const looks = hits.map((h, i) => h && look(h, eye, ray(i % W, Math.floor(i / W)), on, on.bounces, count));
        return { looks, count };
      };
      return { draw, tris, trace };
    };
    const FULL = { trace: false, tree: true, smooth: true, picture: true, correct: true, shadows: "map", margin: .06, bounces: 0, map: 256 };
    """


@app.function(hide_code=True)
def place(p, yaw, pitch, distance):
    """Turn a point and push it away from the camera, as `place` does in the C++ engine."""
    x, y, z = p
    x, z = math.cos(yaw) * x + math.sin(yaw) * z, math.cos(yaw) * z - math.sin(yaw) * x
    return x, math.cos(pitch) * y - math.sin(pitch) * z, math.sin(pitch) * y + math.cos(pitch) * z + distance


@app.function(hide_code=True)
def project(p, zoom, width, height):
    """Divide by depth and stretch to the letter grid: column, row and 1/depth."""
    x, y, z = p
    return width / 2 + zoom * x / z * height / 2 * 2, height / 2 - zoom * y / z * height / 2, 1 / z


@app.function(hide_code=True)
def edge(a, b, x, y):
    """Twice the area of the triangle a, b, (x, y); its sign tells the side of the line a -> b."""
    return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])


@app.class_definition(hide_code=True)
class Engine(anywidget.AnyWidget):
    """The whole engine: stop it after any stage, or take a part out."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"), bar = document.createElement("div"), bar2 = document.createElement("div"), pre = document.createElement("pre"), say = document.createElement("div");
      root.className = "bd en-" + model.get("mode"); bar.className = bar2.className = "bar"; say.className = "say"; pre.setAttribute("role", "img"); pre.setAttribute("aria-label", "the picture made of letters");
      root.append(bar, pre, bar2, say); el.append(root);
      const remove = model.get("mode") === "remove", v = { yaw: remove ? 2.8 : .6, pitch: -.4, distance: 3.6, zoom: 1.8, sun: [-.5, .6, -.6] };
      let stage = 4, off = remove ? "depth" : null, W = 72, spin = false, dead = false, mesh = HOUSE;
      const STAGES = [["1 Points", "18 points, turned, pushed away from the eye and divided by their depth. This already looks 3D when it moves."], ["2 Edges", "The same points, joined: 26 triangles. You see through the house, because nothing is solid yet."],
        ["3 Fill", "Every triangle filled, each with its own letter, in the order of the list. Later ones cover earlier ones, wherever they are: a mess."], ["4 Depth", "Each cell keeps only the nearest triangle. The shape is right, but the letters mean nothing."], ["5 Light", "Now each triangle's letter tells how directly the sun hits it. Done: this is the finished engine."]];
      const PARTS = [[null, "nothing", "The complete engine. Take a part out to see what it is for."], ["divide", "divide by depth", "Far things are as large as near ones: the house looks like a technical drawing. Move closer and nothing grows."],
        ["shape", "cell shape", "Letters are twice as tall as wide. Ignore that and the house is squeezed to half its width."], ["depth", "depth buffer", "The last triangle in the list wins. The chimney, last in the list, shines through the roof. Turn the house: some views are right by luck."],
        ["light", "light", "Right outline, right depth, but every surface looks the same: a flat silhouette."], ["cull", "skip back faces", "No visible change! The depth buffer hides back faces anyway. Skipping them only saves time (section 5)."], ["clip", "near clipping", "The camera has moved to distance 1.1, so part of the house is behind the eye. Those points flip over and wreck the picture: compare with “nothing”. From afar, no harm is done."]];
      const choice = (remove ? PARTS.map(([k, n], i) => [k, n, i]) : STAGES.map(([n], i) => [i, n, i])).map(([k, n]) => { const b = button(n, () => { if (!remove) stage = k; else { if (k === "clip") Object.assign(v, { yaw: .6, pitch: -.4, distance: 1.1 }); else if (k && v.distance < 2) Object.assign(v, { yaw: 2.8, pitch: -.4, distance: 3.6 }); off = k; } draw(); }); b.k = k; return b; });
      if (remove) bar.append("Take out:");
      bar.append(...choice);
      const yaw = range("turn", 0, 6.28, .02, v.yaw, a => { v.yaw = a; draw(); }), far = range("distance", 1, 9, .1, v.distance, a => { v.distance = a; draw(); }), cols = range("columns", 24, 96, 4, W, a => { W = a; draw(); });
      const go = button("Spin", () => { spin = !spin; go.setAttribute("aria-pressed", spin); if (spin) tick(); }), swap = button("Donut", () => { mesh = mesh === HOUSE ? DONUT : HOUSE; swap.textContent = mesh === HOUSE ? "Donut" : "House"; draw(); });
      bar2.append(yaw.row, far.row, cols.row, go, ...(remove ? [swap] : []));
      const tick = () => { if (!spin || dead) return; v.yaw = (v.yaw + .03) % 6.283; draw(); setTimeout(() => requestAnimationFrame(tick), 30); };
      let grab = null;
      pre.addEventListener("pointerdown", e => { grab = [e.clientX, e.clientY, v.yaw, v.pitch]; pre.setPointerCapture(e.pointerId); });
      pre.addEventListener("pointermove", e => { if (!grab) return; v.yaw = ((grab[2] - (e.clientX - grab[0]) / 90) % 6.283 + 6.283) % 6.283; v.pitch = clamp(grab[3] - (e.clientY - grab[1]) / 90, -1.5, 1.5); draw(); });
      ["pointerup", "pointercancel"].forEach(n => pre.addEventListener(n, () => { grab = null; }));
      const draw = () => {
        const H = Math.round(W * .36), on = remove && off ? { ...ALL, [off]: 0 } : ALL; let out;
        if (remove || stage === 4) out = draw3d(mesh, v, W, H, on);
        else if (stage >= 2) out = draw3d(mesh, v, W, H, stage === 3 ? ALL : { ...ALL, depth: 0, cull: 0 }, i => String.fromCharCode(97 + i % 26));
        else {
          out = new Array(W * H).fill(" "); const put = (x, y, ch) => { x = Math.floor(x); y = Math.floor(y); if (x >= 0 && x < W && y >= 0 && y < H) out[y * W + x] = ch; };
          const seen = mesh.points.map(p => place(p, v));
          if (stage === 1) mesh.triangles.forEach(t => t.forEach((i, k) => { const a = seen[i], b = seen[t[(k + 1) % 3]]; for (let s = 0; s <= 1; s += 1 / 128) { const q = a.map((c, j) => c + s * (b[j] - c)); if (q[2] > .1) { const p = project(q, v, W, H, ALL); put(p[0], p[1], "."); } } }));
          seen.forEach(p => { if (p[2] > .1) { const q = project(p, v, W, H, ALL); put(q[0], q[1], "o"); } });
        }
        pre.style.fontSize = Math.min(15, 11 * 72 / W).toFixed(2) + "px"; pre.textContent = Array.from({ length: H }, (_, y) => out.slice(y * W, (y + 1) * W).join("")).join("\n");
        choice.forEach(b => b.setAttribute("aria-pressed", b.k === (remove ? off : stage)));
        yaw.input.value = v.yaw; far.input.value = v.distance; yaw.out.textContent = Math.round(v.yaw * 57.3) + "°"; far.out.textContent = v.distance.toFixed(1); cols.out.textContent = W;
        say.textContent = remove ? PARTS.find(p => p[0] === off)[2] : STAGES[stage][1];
      };
      draw(); return () => { dead = true; };
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    mode = traitlets.Unicode("stages").tag(sync=True)


@app.class_definition(hide_code=True)
class Pinhole(anywidget.AnyWidget):
    """Seen from the side: an eye, a screen, and a stick whose image shrinks with distance."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { say, svg, art } = shell(el, "0 0 740 300", "en-eye");
      const set = p => { model.set("tip", p); model.save_changes(); }, U = 70, X = z => 190 + z * U, Y = y => 150 - y * U;
      const grip = make("circle", { r: 9, class: "handle", fill: C.object, tabindex: 0, role: "slider", "aria-label": "top of the stick" }); svg.append(grip);
      const put = (z, y) => set([+clamp(z, -2, 7).toFixed(2), +clamp(y, -1.9, 1.9).toFixed(2)]);
      follow(svg, grip, (x, y) => put((x - 190) / U, (150 - y) / U)); arrows(grip, (a, b) => put(model.get("tip")[0] + a / 10, model.get("tip")[1] + b / 10));
      const draw = () => {
        const [z, y] = model.get("tip"), out = [], seg = (a, b, c, d, stroke, more = {}) => make("line", { x1: a, y1: b, x2: c, y2: d, stroke, "stroke-width": 2, ...more });
        out.push(seg(20, 150, 730, 150, C.grey, { "stroke-opacity": .5, "stroke-width": 1 }), seg(X(1), 12, X(1), 288, C.eye, { "stroke-width": 3 }), make("circle", { cx: X(0), cy: 150, r: 8, fill: C.eye }),
          make("text", { x: X(0), y: 180, "text-anchor": "middle" }, "eye"), make("text", { x: X(1) + 8, y: 24 }, "screen, at depth 1"), make("text", { x: 726, y: 166, "text-anchor": "end" }, "depth z →"));
        out.push(seg(X(z), 150, X(z), Y(y), C.object, { "stroke-width": 5 })); grip.setAttribute("cx", X(z)); grip.setAttribute("cy", Y(y));
        const ok = z >= .1, near0 = Math.abs(z) < .03, s = near0 ? 0 : y / z, color = ok ? C.object : C.bad;
        if (!near0) { const far = Math.max(1, z); out.push(seg(X(Math.min(0, z)), Y(z < 0 ? y : 0), X(far), Y(s * far), color, { "stroke-dasharray": "5 4" }), seg(X(1), 150, X(1), Y(clamp(s, -2, 2)), color, { "stroke-width": 7 })); }
        out.push(make("text", { x: 470, y: 24, class: "big" }, near0 ? "height on screen: y / 0 = ?" : `on screen: ${y.toFixed(2)} / ${z.toFixed(2)} = ${s.toFixed(2)}`));
        art.replaceChildren(...out);
        say.textContent = near0 ? "At the eye itself there is no image: we would divide by zero." : z < 0 ? "Behind the eye the formula still gives a number, but upside down: a ghost. The engine must cut such parts off before it divides (near clipping)." : z < 1 ? "Closer than the screen: the image is larger than the stick." : "Drag the stick away: twice the depth, half the image. Then drag it behind the eye.";
      };
      return listen(model, ["tip"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    tip = traitlets.List([4.0, 1.4]).tag(sync=True)


@app.class_definition(hide_code=True)
class Cells(anywidget.AnyWidget):
    """A triangle on the letter grid: three signs decide every cell."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, svg, art } = shell(el, "0 0 740 404", "en-cells");
      const set = (k, v) => { model.set(k, v); model.save_changes(); }, W = 22, H = 10, S = 20;  // cells are 20 wide and 40 tall
      bar.append(button("Flip the corner order", () => { const [a, b, c] = model.get("corners"); set("corners", [a, c, b]); }));
      const names = ["A", "B", "C"], grips = names.map((n, i) => {
        const g = make("circle", { r: 9, class: "handle", fill: C.object, tabindex: 0, role: "slider", "aria-label": `corner ${n}` }), put = (x, y) => { const q = model.get("corners").map(p => p.slice()); q[i] = [+clamp(x, .1, W - .1).toFixed(2), +clamp(y, .1, H - .1).toFixed(2)]; set("corners", q); };
        follow(svg, g, (x, y) => put(x / S, y / S / 2)); arrows(g, (a, b) => { const p = model.get("corners")[i]; put(p[0] + a / 4, p[1] - b / 8); }); return g;
      });
      const probe = make("rect", { width: S, height: 2 * S, fill: C.eye, "fill-opacity": .12, stroke: C.eye, "stroke-width": 3, class: "probe", style: "cursor:grab", tabindex: 0, role: "slider", "aria-label": "the cell under test" });
      const move = (x, y) => set("cell", [clamp(Math.floor(x), 0, W - 1), clamp(Math.floor(y), 0, H - 1)]);
      follow(svg, probe, (x, y) => move(x / S, y / S / 2)); arrows(probe, (a, b) => move(model.get("cell")[0] + a, model.get("cell")[1] - b)); svg.append(probe, ...grips);
      const draw = () => {
        const [a, b, c] = model.get("corners"), [cx, cy] = model.get("cell"), out = [], w = (x, y) => [edge(b, c, x, y), edge(c, a, x, y), edge(a, b, x, y)]; let n = 0;
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
          const k = w(x + .5, y + .5).filter(q => q >= 0).length; n += k === 3;
          out.push(make("rect", { x: x * S + .5, y: y * 2 * S + .5, width: S - 1, height: 2 * S - 1, fill: k === 3 ? C.object : C.grey, "fill-opacity": k === 3 ? .5 : [.02, .05, .16][k] }), make("circle", { cx: x * S + S / 2, cy: y * 2 * S + S, r: 1.3, fill: C.grey }));
        }
        const P = p => [p[0] * S, p[1] * 2 * S], at = [a, b, c].map(P);
        out.push(make("polygon", { points: path(at), fill: "none", stroke: C.object, "stroke-width": 2 }));
        at.forEach((p, i) => { grips[i].setAttribute("cx", p[0]); grips[i].setAttribute("cy", p[1]); const m = [0, 1].map(k => (at[0][k] + at[1][k] + at[2][k]) / 3), d = Math.hypot(p[0] - m[0], p[1] - m[1]) || 1; out.push(make("text", { x: clamp(p[0] + 18 * (p[0] - m[0]) / d, 8, 432), y: clamp(p[1] + 18 * (p[1] - m[1]) / d + 4, 12, 396), class: "big", "text-anchor": "middle" }, names[i])); });
        probe.setAttribute("x", cx * S); probe.setAttribute("y", cy * 2 * S);
        const v = w(cx + .5, cy + .5), area = edge(a, b, c[0], c[1]), all = v.every(q => q >= 0);
        out.push(make("text", { x: 462, y: 24, class: "big" }, "The violet cell"));
        [["edge B → C", "weight of A"], ["edge C → A", "weight of B"], ["edge A → B", "weight of C"]].forEach(([t, u], i) => { const y = 58 + 44 * i; out.push(make("text", { x: 462, y }, `${t}:`), make("text", { x: 540, y, class: "big", style: `font-size:13px;fill:${v[i] >= 0 ? C.object : C.bad}` }, `${v[i].toFixed(1)} ${v[i] >= 0 ? "✓" : "✗"}`), make("text", { x: 540, y: y + 17 }, all && area > 0 ? `${u}: ${(100 * v[i] / area).toFixed(0)}%` : "")); });
        out.push(make("text", { x: 462, y: 196 }, `sum: ${(v[0] + v[1] + v[2]).toFixed(1)}`), make("text", { x: 462, y: 214 }, `twice the area of ABC: ${area.toFixed(1)}`), make("text", { x: 462, y: 246, class: "big" }, `${n} of ${W * H} cells filled`));
        out.push(wrap(462, 274, "Each number says how far the cell's middle is on the inner side of one edge. Darker grey: two of three edges agree.", 42));
        art.replaceChildren(...out);
        say.textContent = area < 0 ? "The corners now run the other way round, so the area is negative and no cell passes. On a closed object this means: we see its back, skip it." : all ? "All three signs agree, so the cell is inside. The same three numbers say how much each corner counts here." : "At least one sign is wrong: outside. Drag the violet cell across an edge and watch one number change its sign.";
      };
      return listen(model, ["corners", "cell"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    corners = traitlets.List([[2.5, 8.6], [8.2, 0.9], [19.4, 6.7]]).tag(sync=True)
    cell = traitlets.List([10, 5]).tag(sync=True)


@app.class_definition(hide_code=True)
class DepthRow(anywidget.AnyWidget):
    """Two walls from above, the eye below, and one row of letters with its depth buffer."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, svg, art } = shell(el, "0 0 740 400", "en-depth");
      const N = 24, X = x => 175 + x * 55, Y = z => 300 - z * 50, tint = [C.object, C.other];
      const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const order = button("", () => set("first", 1 - model.get("first"))), buffer = button("Depth buffer", () => set("buffer", !model.get("buffer"))), plain = button("Plot z instead of 1/z", () => set("plain", !model.get("plain")));
      bar.append(order, buffer, plain);
      const grips = [0, 1, 2, 3].map(i => { const g = make("circle", { r: 8, class: "handle", fill: tint[i >> 1], tabindex: 0, role: "slider", "aria-label": `end of wall ${"AB"[i >> 1]}` }), put = (x, z) => { const w = model.get("walls").map(p => p.slice()); w[i] = [+clamp(x, -2.9, 2.9).toFixed(2), +clamp(z, .6, 5.6).toFixed(2)]; set("walls", w); };
        follow(svg, g, (x, y) => put((x - 175) / 55, (300 - y) / 50)); arrows(g, (a, b) => { const p = model.get("walls")[i]; put(p[0] + a / 10, p[1] + b / 10); }); svg.append(g); return g; });
      const draw = () => {
        const w = model.get("walls"), first = model.get("first"), buf = model.get("buffer"), plainZ = model.get("plain"), out = [];
        order.textContent = `Drawn first: ${"AB"[first]} (swap)`; buffer.setAttribute("aria-pressed", buf); plain.setAttribute("aria-pressed", plainZ);
        out.push(make("rect", { x: 1, y: 1, width: 348, height: 318, rx: 6, fill: "none", stroke: C.grey, "stroke-opacity": .4 }), make("circle", { cx: X(0), cy: Y(0), r: 7, fill: C.eye }), make("text", { x: X(0) + 12, y: Y(0) + 5 }, "eye"), make("text", { x: 10, y: 18 }, "From above"));
        [-1, 1].forEach(s => out.push(make("line", { x1: X(0), y1: Y(0), x2: X(s * .55 * 5.6), y2: Y(5.6), stroke: C.eye, "stroke-opacity": .5, "stroke-dasharray": "4 4" })));
        const hit = (k, i) => { const s = ((i + .5) / N * 2 - 1) * .55, [p, q] = [w[2 * k], w[2 * k + 1]], u = (s * p[1] - p[0]) / (q[0] - p[0] - s * (q[1] - p[1])), z = p[1] + u * (q[1] - p[1]); return u >= 0 && u <= 1 && z > 0 ? z : null; };
        const row = new Array(N).fill(" "), depth = new Array(N).fill(0); let wrong = 0;
        [first, 1 - first].forEach(k => { for (let i = 0; i < N; i++) { const z = hit(k, i); if (z !== null && (!buf || 1 / z > depth[i])) { depth[i] = 1 / z; row[i] = "AB"[k]; } } });
        [0, 1].forEach(k => { out.push(make("line", { x1: X(w[2 * k][0]), y1: Y(w[2 * k][1]), x2: X(w[2 * k + 1][0]), y2: Y(w[2 * k + 1][1]), stroke: tint[k], "stroke-width": 5 }), make("text", { x: X((w[2 * k][0] + w[2 * k + 1][0]) / 2) + 8, y: Y((w[2 * k][1] + w[2 * k + 1][1]) / 2) - 8, class: "big" }, "AB"[k])); });
        w.forEach((p, i) => { grips[i].setAttribute("cx", X(p[0])); grips[i].setAttribute("cy", Y(p[1])); });
        // Right: depth along the row.
        const x = i => 384 + i * 14.4, top = plainZ ? 6 : 1.7, y = v => 230 - Math.min(1, v / top) * 190;
        out.push(make("text", { x: 384, y: 18, class: "big" }, plainZ ? "z in each cell (up = far)" : "1/z in each cell (up = near)"), make("line", { x1: 384, x2: 730, y1: 230, y2: 230, stroke: C.grey }));
        [0, 1].forEach(k => { for (let i = 0; i < N; i++) { const z = hit(k, i); if (z === null) continue; const v = plainZ ? z : 1 / z; out.push(make("circle", { cx: x(i) + 7, cy: y(v), r: 4, fill: tint[k], "fill-opacity": row[i] === "AB"[k] ? 1 : .25 })); } });
        for (let i = 0; i < N; i++) {
          const z = [hit(0, i), hit(1, i)], best = z[0] === null ? (z[1] === null ? " " : "B") : z[1] === null || z[0] < z[1] ? "A" : "B", bad = best !== row[i]; wrong += bad;
          out.push(make("rect", { x: x(i), y: 250, width: 13.4, height: 28, fill: "#14181d", stroke: bad ? C.bad : "none", "stroke-width": 2 }), make("text", { x: x(i) + 6.7, y: 269, "text-anchor": "middle", style: `font-family:monospace;font-weight:700;fill:${row[i] === "A" ? "#6fb1ff" : "#48d3a8"}` }, row[i]));
        }
        out.push(make("text", { x: 384, y: 298 }, "The row of letters" + (wrong ? `: ${wrong} wrong, framed red` : "")), wrap(384, 326, buf ? "The buffer remembers 1/z of the nearest wall so far. A new wall wins a cell only if its 1/z is larger." : "Without a buffer, the wall drawn last wins every cell it covers.", 56));
        art.replaceChildren(...out);
        say.textContent = plainZ ? "z bends along a straight wall, so it can't be blended from the corners in equal steps. Switch back: 1/z always lies on a straight line." : buf ? "Swap the order or move the walls through each other: the letters stay right, even where the walls cross." : wrong ? "Swap the order: other cells are wrong now. If the walls cross, no order is right." : "Lucky order. Swap it.";
      };
      return listen(model, ["walls", "first", "buffer", "plain"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    walls = traitlets.List([[-2.0, 4.6], [1.5, 1.8], [-1.0, 2.2], [2.3, 4.8]]).tag(sync=True)
    first = traitlets.Int(0).tag(sync=True)
    buffer = traitlets.Bool(True).tag(sync=True)
    plain = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Sun(anywidget.AnyWidget):
    """One beam of light, one unit wide, on a surface: tilt spreads it out."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { say, svg, art } = shell(el, "0 0 740 300", "en-sun");
      const O = [230, 230], R = 175, set = a => { model.set("angle", +clamp(a, -120, 120).toFixed(1)); model.save_changes(); };
      const grip = make("circle", { r: 14, class: "handle", fill: C.light, tabindex: 0, role: "slider", "aria-label": "the sun" }); svg.append(grip);
      follow(svg, grip, (x, y) => set(Math.atan2(x - O[0], O[1] - y) * 180 / Math.PI)); arrows(grip, a => set(model.get("angle") + 3 * a));
      const draw = () => {
        const deg = model.get("angle"), a = deg * Math.PI / 180, cos = Math.cos(a), up = cos > .02, out = [], s = [Math.sin(a), -Math.cos(a)], side = [Math.cos(a), Math.sin(a)], half = 30;
        const at = (p, k, c) => [p[0] + k * c[0], p[1] + k * c[1]], sun = at(O, R, s); grip.setAttribute("cx", sun[0]); grip.setAttribute("cy", sun[1]);
        out.push(make("rect", { x: 20, y: 230, width: 420, height: 26, fill: C.object, "fill-opacity": .25 }), make("line", { x1: 20, x2: 440, y1: 230, y2: 230, stroke: C.object, "stroke-width": 3 }));
        if (up) {
          const reach = Math.min(205, half / cos), l = at(sun, -half, side), r = at(sun, half, side);
          out.push(make("polygon", { points: path([l, r, [O[0] + reach, 230], [O[0] - reach, 230]]), fill: C.light, "fill-opacity": .08 + .3 * cos }), make("line", { x1: O[0] - reach, x2: O[0] + reach, y1: 230, y2: 230, stroke: C.light, "stroke-width": 7 }), make("text", { x: O[0], y: 276, "text-anchor": "middle" }, `one beam lights ${(1 / cos).toFixed(2)} units of surface`));
        }
        out.push(make("line", { x1: O[0], y1: 230, x2: O[0], y2: 95, stroke: C.object, "stroke-width": 2.5 }), make("path", { d: "M230 86 l-6 12 h12 z", fill: C.object }), make("text", { x: O[0] - 10, y: 84, "text-anchor": "end" }, "normal n"));
        const bright = .1 + .9 * Math.max(0, cos), k = clamp(Math.floor(bright * 9), 0, 8);
        out.push(make("text", { x: 470, y: 40, class: "big" }, `angle ${Math.abs(deg).toFixed(0)}°, cosine ${cos.toFixed(2)}`), make("text", { x: 470, y: 64 }, `brightness = 0.1 + 0.9 × ${Math.max(0, cos).toFixed(2)} = ${bright.toFixed(2)}`));
        [...RAMP].forEach((ch, i) => out.push(make("rect", { x: 470 + 28 * i, y: 84, width: 26, height: 40, fill: "#14181d", stroke: i === k ? C.light : "none", "stroke-width": 3 }), make("text", { x: 483 + 28 * i, y: 110, "text-anchor": "middle", style: "font:700 18px monospace;fill:#e8edf2" }, ch)));
        out.push(make("text", { x: 470, y: 146 }, "little ink"), make("text", { x: 720, y: 146, "text-anchor": "end" }, "much ink"));
        const pre = make("g"); for (let r = 0; r < 5; r++) pre.append(make("text", { x: 470, y: 182 + 15 * r, style: "font:14px monospace", "xml:space": "preserve" }, RAMP[k].repeat(29))); out.push(pre);
        art.replaceChildren(...out);
        say.textContent = cos <= 0 ? "The sun is behind the surface: only the constant 0.1 is left, light that arrives from everywhere else." : Math.abs(deg) < 15 ? "Straight above: the beam is packed tightest. Drag the sun down." : "Tilted light: the same beam covers more surface, so each piece gets less.";
      };
      return listen(model, ["angle"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    angle = traitlets.Float(50.0).tag(sync=True)


@app.class_definition(hide_code=True)
class Waste(anywidget.AnyWidget):
    """How often the engine looks at each cell, with optimizations switched on one by one."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, svg, art } = shell(el, "0 0 740 326", "en-waste");
      const W = 64, H = 23, v = { yaw: .6, pitch: -.4, distance: 3.6, zoom: 1.8, sun: [-.5, .6, -.6] }, on = { cull: 0, box: 0, solve: 0 }; let mesh = HOUSE;
      const keys = [["cull", "Skip back faces"], ["box", "Only the triangle's box"], ["solve", "Solve each row"]].map(([k, n]) => { const b = button(n, () => { on[k] = 1 - on[k]; draw(); }); b.k = k; return b; });
      const swap = button("Donut", () => { mesh = mesh === HOUSE ? DONUT : HOUSE; swap.textContent = mesh === HOUSE ? "Donut" : "House"; draw(); }); bar.append("Switch on:", ...keys, swap);
      const draw = () => {
        keys.forEach(b => b.setAttribute("aria-pressed", !!on[b.k]));
        const log = new Array(W * H).fill(0), pic = draw3d(mesh, v, W, H, { ...ALL, ...on }, null, log), sum = log.reduce((a, b) => a + b, 0), full = mesh.triangles.length * W * H, out = [], top = Math.log(1 + mesh.triangles.length);
        const used = pic.filter(ch => ch !== " ").length;
        log.forEach((n, i) => { const x = i % W * 7, y = Math.floor(i / W) * 14; if (n) out.push(make("rect", { x, y, width: 7, height: 14, fill: C.bad, "fill-opacity": (.06 + .8 * Math.log(1 + n) / top).toFixed(2) })); if (pic[i] !== " ") out.push(make("text", { x: x + 3.5, y: y + 11, "text-anchor": "middle", style: "font:9px monospace" }, pic[i])); });
        out.push(make("rect", { x: 0, y: 0, width: W * 7, height: H * 14, fill: "none", stroke: C.grey, "stroke-opacity": .5 }));
        const say2 = n => n.toLocaleString("en-US");
        out.push(make("text", { x: 470, y: 24, class: "big" }, `${say2(sum)} looks at cells`), make("text", { x: 470, y: 46 }, `for ${say2(used)} letters in the picture`), make("rect", { x: 470, y: 62, width: 250, height: 14, rx: 3, fill: C.grey, "fill-opacity": .2 }), make("rect", { x: 470, y: 62, width: Math.max(2, 250 * sum / full), height: 14, rx: 3, fill: C.bad }),
          make("text", { x: 470, y: 96 }, `${(100 * sum / full).toFixed(sum / full < .001 ? 3 : 1)}% of the simplest version's ${say2(full)}`), make("text", { x: 470, y: 128, class: "big" }, `${(sum / used).toFixed(1)} looks per letter`), wrap(470, 160, "Red: how often a cell is looked at. The letters never change; only the work behind them does.", 40));
        art.replaceChildren(...out);
        const n = on.cull + on.box + on.solve;
        say.textContent = n === 0 ? "Simplest version: every triangle asks every cell on the screen. Almost all answers are no." : n === 3 ? "All on: the engine only visits cells that a visible triangle really covers. What is left is overlap." : !on.box && !on.solve ? "Half of the triangles face away. Skipping them halves the work, but the rest still scan the whole screen." : "Better. Switch on the others too.";
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Studio(anywidget.AnyWidget):
    """The coloured scene: paint it, cast shadows, or trace rays."""

    _esm = (
        BASE
        + STUDIO_JS
        + r"""
    function render({ model, el }) {
      const mode = model.get("mode"), root = document.createElement("div"), bar = document.createElement("div"), bar2 = document.createElement("div"), can = document.createElement("canvas"), say = document.createElement("div");
      root.className = "bd st-" + mode; bar.className = bar2.className = "bar"; say.className = "say"; can.setAttribute("role", "img"); can.setAttribute("aria-label", "a house and a ball on a lawn, drawn with coloured letters");
      root.append(bar, can, bar2, say); el.append(root);
      const W = 92, H = 33, cw = 7.2, ch = 14.4, dpr = 2; can.width = W * cw * dpr; can.height = H * ch * dpr; can.style.cssText = `width:${W * cw}px;max-width:100%;border-radius:8px;cursor:grab;touch-action:pan-y;display:block`;
      const g = can.getContext("2d"), studio = makeStudio(garden()), v = { yaw: .5, pitch: -.42, distance: 6.1, zoom: 1.8, sun: [-.5, .8, -.6] }, group = [];
      let dead = false, spin = false, step = mode === "paint" ? 3 : mode === "shadow" ? "map" : "rays", azimuth = -.69, margin = .06, size = 256, bounces = 1, tree = true, correct = true, waiting = false;
      const PAINT = [["1 Letters", "Section 4's engine: only the light. House, lawn and ball are hard to tell apart."], ["2 Colour", "One colour per surface. The letter still says how bright it is, the colour says what it is."],
        ["3 Pictures", "Each corner knows its place on a small picture; the weights find the place for every cell. Look at the ball: it is still made of flat pieces."], ["4 Smooth", "The weights now blend the corners' normals too, so light changes gradually. The ball looks round, though its triangles are the same (check its outline)."]];
      const pick = (k, name) => { const b = button(name, () => { step = k; draw(); }); b.k = k; group.push(b); return b; }, sunAt = a => { azimuth = a; v.sun = [Math.sin(a) * .78, .8, -Math.cos(a) * .78]; };
      const wrong = button("Forget depth when blending", () => { correct = !correct; draw(); }), boxes = button("Boxes in boxes", () => { tree = !tree; draw(); });
      const sunR = range("sun from", -3.1, 3.1, .05, azimuth, a => { sunAt(a); draw(); }), marginR = range("margin", 0, .4, .01, margin, a => { margin = a; draw(); }), sizeR = range("map size", 4, 8, 1, 8, a => { size = 2 ** a; draw(); }), mirror = button("Mirror ball", () => { bounces = 1 - bounces; draw(); });
      const yaw = range("turn", 0, 6.28, .02, v.yaw, a => { v.yaw = a; draw(); }), go = button("Spin", () => { spin = !spin; go.setAttribute("aria-pressed", spin); if (spin) tick(); });
      if (mode === "paint") bar.append(...PAINT.map(([n], i) => pick(i, n)), wrong);
      if (mode === "shadow") bar.append(pick("none", "No shadows"), pick("map", "Sun's map"), pick("rays", "Ask with a ray"));
      if (mode === "rays") bar.append(pick("fill", "Fill triangles"), pick("rays", "Trace rays"), boxes, mirror);
      bar2.append(yaw.row, ...(mode === "shadow" ? [sunR.row, marginR.row, sizeR.row] : mode === "rays" ? [sunR.row] : []), go);
      const tick = () => { if (!spin || dead) return; v.yaw = (v.yaw + .03) % 6.283; paint(); setTimeout(() => requestAnimationFrame(tick), 40); };
      let grab = null;
      can.addEventListener("pointerdown", e => { grab = [e.clientX, e.clientY, v.yaw, v.pitch]; can.setPointerCapture(e.pointerId); });
      can.addEventListener("pointermove", e => { if (!grab) return; v.yaw = ((grab[2] - (e.clientX - grab[0]) / 110) % 6.283 + 6.283) % 6.283; v.pitch = clamp(grab[3] - (e.clientY - grab[1]) / 110, -1.5, -.05); draw(); });
      ["pointerup", "pointercancel"].forEach(n => can.addEventListener(n, () => { grab = null; }));
      const draw = () => { if (waiting) return; waiting = true; requestAnimationFrame(() => { waiting = false; if (!dead) paint(); }); };
      const paint = () => {
        const on = mode === "paint" ? { shadows: "none", picture: step >= 2, smooth: step >= 3, correct } : mode === "shadow" ? { shadows: step, margin, map: size } : step === "fill" ? { shadows: "map" } : { trace: true, shadows: "rays", bounces, tree };
        const { looks, count } = studio.draw(v, W, H, { ...FULL, ...on });
        g.setTransform(dpr, 0, 0, dpr, 0, 0); g.fillStyle = "#14181d"; g.fillRect(0, 0, W * cw, H * ch); g.font = 'bold 12.5px "DejaVu Sans Mono", Menlo, Consolas, monospace'; g.textAlign = "center"; g.textBaseline = "middle";
        looks.forEach((l, i) => { if (!l) return; g.fillStyle = mode === "paint" && step === 0 ? "#e8edf2" : `rgb(${l.color.map(c => Math.round(255 * clamp(c, 0, 1)))})`; g.fillText(RAMP[clamp(Math.floor(l.light * 9), 0, 8)], (i % W + .5) * cw, (Math.floor(i / W) + .5) * ch); });
        group.forEach(b => b.setAttribute("aria-pressed", b.k === step)); wrong.setAttribute("aria-pressed", !correct); boxes.setAttribute("aria-pressed", tree); mirror.setAttribute("aria-pressed", !!bounces);
        yaw.input.value = v.yaw; yaw.out.textContent = Math.round(v.yaw * 57.3) + "°"; sunR.out.textContent = Math.round(azimuth * 57.3) + "°"; marginR.out.textContent = margin.toFixed(2); sizeR.out.textContent = `${size}²`;
        const n = x => x.toLocaleString("en-US");
        if (mode === "paint") say.textContent = !correct ? (step < 2 ? "Nothing to see yet: go to “3 Pictures”." : "Wrong on purpose: the weights are blended straight across the screen. The squares of the lawn bend along the seam between its two triangles. Turn it.") : PAINT[step][1];
        if (mode === "shadow") say.textContent = step === "none" ? "Every surface that faces the sun is bright, even behind the house. The ball seems to float." : step === "rays" ? "One ray from every visible point to the sun. Exact, but each ray has to search the scene." : margin < .02 ? "No margin: surfaces throw shadows on themselves, in stripes. This is called shadow acne." : margin > .2 ? "Too much margin: shadows start too far from the things that cast them, and thin ones disappear." : size < 64 ? "A coarse map: each of its cells covers many letters, so edges are blocky. And the ground shades itself again: larger cells need a larger margin." : "The sun's depth buffer decides. Pull the margin to 0, or make the map coarse, to see what can go wrong.";
        if (mode === "rays") say.textContent = step === "fill" ? "Filling triangles, with the sun's map for shadows. It looks almost the same, but the ball can't mirror anything: filling only knows what the eye sees." : `${n(count.rays)} rays, ${n(count.tests)} triangle tests: ${(count.tests / count.rays).toFixed(1)} per ray, of ${studio.tris.length} triangles.` + (!tree ? " Without the boxes every ray tries nearly every triangle. The picture is the same." : bounces ? " Look for the lawn, the house and the sky in the ball." : " No mirror: the ball is just painted.");
      };
      paint(); return () => { dead = true; };
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    mode = traitlets.Unicode("paint").tag(sync=True)


@app.class_definition(hide_code=True)
class SunMapSide(anywidget.AnyWidget):
    """From the side: the sun's depth buffer, and the shadows it decides."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, svg, art } = shell(el, "0 0 740 340", "en-map"), X = x => 370 + 72 * x, Y = y => 300 - 72 * y, N = 26, R = 4.4;
      const walls = [[-5, 0, 5, 0], [-1.7, 0, -1.7, 1.5], [-1.7, 1.5, -.6, 1.5], [-.6, 1.5, -.6, 0], [1.6, 0, 1.6, .7], [1.6, .7, 2.1, .7], [2.1, .7, 2.1, 0]];
      let angle = 38, margin = .3, spot = .55;
      const m = range("margin", 0, .8, .02, margin, v => { margin = v; draw(); }), grip = make("circle", { r: 13, class: "handle", fill: C.light, tabindex: 0, role: "slider", "aria-label": "the sun" }), dot = make("circle", { r: 8, class: "handle", fill: C.object, tabindex: 0, role: "slider", "aria-label": "the point on the ground" });
      bar.append(m.row); svg.append(grip, dot);
      const setSun = a => { angle = clamp(a, -65, 65); draw(); }, setSpot = x => { spot = clamp(x, -4.6, 4.6); if (spot > -1.75 && spot < -.55) spot = spot < -1.15 ? -1.75 : -.55; if (spot > 1.55 && spot < 2.15) spot = spot < 1.85 ? 1.55 : 2.15; draw(); };
      follow(svg, grip, (x, y) => setSun(Math.atan2(x - 370, 300 - y) * 57.2958)); arrows(grip, a => setSun(angle + 2 * a)); follow(svg, dot, x => setSpot((x - 370) / 72)); arrows(dot, a => setSpot(spot + a / 10));
      const draw = () => {
        const a = angle / 57.2958, sun = [Math.sin(a), Math.cos(a)], side = [Math.cos(a), -Math.sin(a)], out = [], line = (p, q, stroke, more = {}) => out.push(make("line", { x1: X(p[0]), y1: Y(p[1]), x2: X(q[0]), y2: Y(q[1]), stroke, "stroke-width": 2, ...more }));
        // Highest thing on the line s * side + h * sun.
        const top = s => { let best = -1 / 0; for (const [x1, y1, x2, y2] of walls) { const s1 = x1 * side[0] + y1 * side[1], s2 = x2 * side[0] + y2 * side[1]; if (Math.abs(s2 - s1) < 1e-9) continue; const t = (s - s1) / (s2 - s1); if (t >= 0 && t <= 1) best = Math.max(best, (x1 + t * (x2 - x1)) * sun[0] + (y1 + t * (y2 - y1)) * sun[1]); } return best; };
        const w = 2 * R / N, cells = Array.from({ length: N }, (_, i) => top(-R + (i + .5) * w)), index = s => clamp(Math.floor((s + R) / w), 0, N - 1), at = (s, h) => [s * side[0] + h * sun[0], s * side[1] + h * sun[1]];
        const test = (x, y) => { const s = x * side[0] + y * side[1], h = x * sun[0] + y * sun[1]; return [cells[index(s)] > h + margin, top(s) > h + 1e-6, s, h]; };
        out.push(make("rect", { x: 0, y: 300, width: 740, height: 40, fill: C.grey, "fill-opacity": .15 }));
        [[-1.7, 1.5, 1.1, 1.5], [1.6, .7, .5, .7]].forEach(([x, y, b, h]) => out.push(make("rect", { x: X(x), y: Y(y), width: 72 * b, height: 72 * h, fill: C.object, "fill-opacity": .25, stroke: C.object })));
        const far = 3.55; cells.forEach((h, i) => { const s = -R + (i + .5) * w, p = at(s - w / 2 + .02, far), q = at(s + w / 2 - .02, far), e = at(s, h); line(p, q, C.light, { "stroke-width": 7 }); if (h > -1 / 0) { line(at(s, far), e, C.light, { "stroke-width": 1, "stroke-opacity": .35 }); out.push(make("circle", { cx: X(e[0]), cy: Y(e[1]), r: 2.6, fill: C.light })); } });
        let wrong = 0, n = 0;
        for (let x = -4.95; x < 5; x += .1) { if ((x > -1.7 && x < -.6) || (x > 1.6 && x < 2.1)) continue; const [dark, truth] = test(x, 0); n++; wrong += dark !== truth; out.push(make("rect", { x: X(x - .05), y: 302, width: 7.4, height: 12, fill: dark ? "#14181d" : "#f6c667", stroke: C.grey, "stroke-width": .5 })); if (dark !== truth) out.push(make("rect", { x: X(x - .05), y: 318, width: 7.4, height: 5, fill: C.bad })); }
        const [dark, truth, s, h] = test(spot, 0), i = index(s), stored = cells[i], e = at(s, h), t = at(-R + (i + .5) * w, stored);
        line(e, at(s, far), dark ? C.bad : C.object, { "stroke-dasharray": "5 4" }); out.push(make("circle", { cx: X(t[0]), cy: Y(t[1]), r: 6, fill: "none", stroke: C.light, "stroke-width": 3 }));
        const g = at(0, 3.9); grip.setAttribute("cx", clamp(X(g[0]), 16, 724)); grip.setAttribute("cy", Math.max(16, Y(g[1]))); dot.setAttribute("cx", X(spot)); dot.setAttribute("cy", 300);
        art.replaceChildren(...out); m.out.textContent = margin.toFixed(2);
        say.textContent = `Height towards the sun: the map stores ${stored.toFixed(2)}, the blue point has ${h.toFixed(2)}. ` + (dark ? "Something is higher by more than the margin: shadow." : "Nothing is higher by more than the margin: light.") + (wrong ? ` The strip has ${wrong} wrong pieces, marked red.` : " The whole strip is right.") + (margin < .05 ? " Without a margin the ground shades itself." : "");
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class RayPath(anywidget.AnyWidget):
    """From the side: one ray per cell, its question to the sun, and its bounces."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, say, svg, art } = shell(el, "0 0 740 330", "en-path"), X = x => 60 + 72 * x, Y = y => 285 - 72 * y, eye = [0, 2], N = 12, ball = [3.7, .8, .8], sunAt = [2.3, 3.6];
      const boxes = [[6.7, 0, 8, 2.1]]; let cell = 5, bounces = 2;
      const b = range("mirror bounces", 0, 3, 1, bounces, v => { bounces = v; draw(); }); bar.append(b.row);
      const grip = make("rect", { width: 14, height: 15, class: "handle", fill: C.eye, tabindex: 0, role: "slider", "aria-label": "the cell to look through" }); svg.append(grip);
      const top = 3.05, tall = .2, set = c => { cell = clamp(c, 0, N - 1); draw(); };
      follow(svg, grip, (x, y) => set(Math.floor((top - (285 - y) / 72) / tall))); arrows(grip, (p, q) => set(cell - q));
      const lines = [[0, 0, 9.4, 0, [0, 1], "lawn"], [6.7, 0, 6.7, 2.1, [-1, 0], "wall"], [6.7, 2.1, 8, 2.1, [0, 1], "roof"]];
      const cast = (p, d) => {
        let best = { t: 1 / 0 };
        for (const [x1, y1, x2, y2, n, name] of lines) { const k = d[0] * n[0] + d[1] * n[1]; if (k >= 0) continue; const t = ((x1 - p[0]) * n[0] + (y1 - p[1]) * n[1]) / k, x = p[0] + t * d[0], y = p[1] + t * d[1]; if (t > 1e-6 && t < best.t && x >= x1 - 1e-9 && x <= x2 + 1e-9 && y >= y1 - 1e-9 && y <= y2 + 1e-9) best = { t, at: [x, y], n, name }; }
        const o = [p[0] - ball[0], p[1] - ball[1]], q = o[0] * d[0] + o[1] * d[1], r = q * q - (o[0] ** 2 + o[1] ** 2 - ball[2] ** 2), t = -q - Math.sqrt(r); if (r > 0 && t > 1e-6 && t < best.t) { const at = [p[0] + t * d[0], p[1] + t * d[1]]; best = { t, at, n: [(at[0] - ball[0]) / ball[2], (at[1] - ball[1]) / ball[2]], name: "ball" }; }
        return best;
      };
      const draw = () => {
        const out = [], line = (p, q, stroke, more = {}) => out.push(make("line", { x1: X(p[0]), y1: Y(p[1]), x2: X(q[0]), y2: Y(q[1]), stroke, "stroke-width": 2.5, ...more })), story = [];
        out.push(make("rect", { x: 0, y: 285, width: 740, height: 45, fill: C.other, "fill-opacity": .25 }), make("circle", { cx: X(ball[0]), cy: Y(ball[1]), r: 72 * ball[2], fill: C.object, "fill-opacity": .18, stroke: C.object, "stroke-width": 2 }), make("text", { x: X(3.7), y: Y(.75), "text-anchor": "middle" }, "mirror ball"));
        boxes.forEach(([x1, y1, x2, y2]) => out.push(make("rect", { x: X(x1), y: Y(y2), width: 72 * (x2 - x1), height: 72 * (y2 - y1), fill: C.object, "fill-opacity": .3, stroke: C.object, "stroke-width": 2 }), make("text", { x: X((x1 + x2) / 2), y: Y(1), "text-anchor": "middle" }, "mirror wall")));
        out.push(make("circle", { cx: X(sunAt[0]), cy: Y(sunAt[1]), r: 13, fill: C.light }), make("circle", { cx: X(0), cy: Y(2), r: 8, fill: C.eye }), make("text", { x: X(0), y: Y(2) + 24, "text-anchor": "middle" }, "eye"));
        for (let i = 0; i < N; i++) out.push(make("rect", { x: X(1) - 7, y: Y(top - i * tall), width: 14, height: 72 * tall, fill: C.grey, "fill-opacity": .15, stroke: C.grey, "stroke-width": .7 }));
        grip.setAttribute("x", X(1) - 7); grip.setAttribute("y", Y(top - cell * tall));
        let p = eye, d = [1, top - (cell + .5) * tall - eye[1]], len = Math.hypot(...d); d = d.map(q => q / len); let rays = 0;
        for (let k = 0; k <= bounces; k++) {
          const hit = cast(p, d); rays++; if (hit.t === 1 / 0) { line(p, [p[0] + 12 * d[0], p[1] + 12 * d[1]], C.eye, k ? { "stroke-dasharray": "7 4" } : {}); story.push("sky"); break; }
          line(p, hit.at, C.eye, k ? { "stroke-dasharray": "7 4" } : {}); out.push(make("circle", { cx: X(hit.at[0]), cy: Y(hit.at[1]), r: 5, fill: C.eye }));
          const from = [hit.at[0] + .001 * hit.n[0], hit.at[1] + .001 * hit.n[1]], to = [sunAt[0] - from[0], sunAt[1] - from[1]], far = Math.hypot(...to), s = to.map(q => q / far), facing = s[0] * hit.n[0] + s[1] * hit.n[1] > 0;
          let lit = false; if (facing) { const stop = cast(from, s); rays++; lit = stop.t > far; line(hit.at, lit ? sunAt : stop.at, lit ? C.light : C.bad, { "stroke-width": 1.8, "stroke-dasharray": "2 4" }); }
          story.push(`${hit.name} (${lit ? "in the light" : facing ? "in shadow" : "turned away from the sun"})`);
          if (hit.name === "lawn" || hit.name === "roof") break; const q = 2 * (d[0] * hit.n[0] + d[1] * hit.n[1]); p = from; d = [d[0] - q * hit.n[0], d[1] - q * hit.n[1]];
        }
        art.replaceChildren(...out); b.out.textContent = bounces;
        say.textContent = `This cell sees: ${story.join(" → ")}. That took ${rays} ray${rays > 1 ? "s" : ""}.`;
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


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


@app.function(hide_code=True)
def cpp_part(code, *names):
    """Whole functions of a C++ file, found by a piece of their first line, with their comments."""
    lines, parts = code.split("\n"), []
    for name in names:
        at = next(i for i, line in enumerate(lines) if name in line)
        indent = lines[at][: len(lines[at]) - len(lines[at].lstrip())]
        stop = next(
            i for i in range(at, len(lines)) if lines[i] in (indent + "}", indent + "};") or (i == at and lines[i].endswith("}"))
        )
        while lines[at - 1].strip().startswith("//"):
            at -= 1
        parts.append(dedent("\n".join(lines[at : stop + 1])))
    return "```cpp\n" + "\n\n".join(parts) + "\n```"


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Build a 3D engine that draws with letters

    A 3D engine turns a list of points into a picture, many times per second. This one draws with letters, which leaves out
    everything that is hard about *screens* and keeps everything that is interesting about *3D*.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.mermaid("""
    graph LR
        A["1. Flatten<br/>the world"] -->|"corners have landed,<br/>now the space between"| B["2. Fill<br/>triangles"]
        B -->|"two triangles<br/>want one cell"| C["3. Who is<br/>in front?"]
        C -->|"the winner<br/>needs a letter"| D["4. Light<br/>to letters"]
        D -->|"it works: now<br/>count the waste"| E["5. Make<br/>it fast"]
    """),
            mo.mermaid("""
    graph LR
        E["5. Make<br/>it fast"] -->|"time to spare:<br/>spend it on looks"| F["6. Paint it"]
        F -->|"bright, but nothing<br/>blocks the sun"| G["7. Shadows"]
        G -->|"a ray to the sun:<br/>why not from the eye?"| H["8. Trace<br/>rays"]
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Drag the picture to turn it**, then walk through the five stages. Each one repairs what the one before leaves open."
            ),
            mo.ui.anywidget(Engine(mode="stages")),
            mo.md("""
            **The running example** is a house with a chimney: 18 points, joined by 26 triangles. Why triangles? Three points always lie in one flat plane, so
            there is only one shape to fill, light and test.

            Colours below: <b style="color:#257de0">the object</b>, <b style="color:#0f9d76">a second surface</b>, <b style="color:#e8650a">light</b>,
            <b style="color:#8b5cf6">the eye and depth</b>, <b style="color:#e5383b">wrong or wasted</b>.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    turn = mo.ui.slider(0, 360, 5, value=35, label="turn by (degrees)", show_value=True)
    swing = mo.ui.slider(0, 180, 5, value=60, label="angle between the arrows", show_value=True)
    return swing, turn


@app.cell(hide_code=True)
def _(swing, turn):
    _a = math.radians(turn.value)
    _b = math.radians(swing.value)
    _ray = lambda x, y, color, name: (
        f'<line x1="110" y1="100" x2="{110 + 80 * x:.1f}" y2="{100 - 80 * y:.1f}" stroke="{color}" stroke-width="3"/>'
        f'<circle cx="{110 + 80 * x:.1f}" cy="{100 - 80 * y:.1f}" r="4" fill="{color}"/>'
        f'<text x="{110 + 95 * x:.1f}" y="{104 - 95 * y:.1f}" text-anchor="middle">{name}</text>'
    )
    mo.accordion(
        {
            "Optional refresher: points, arrows and turning": mo.vstack(
                [
                    mo.md(
                        "A point is three numbers: x (right), y (up), z (away from you). An **arrow** between two points is their difference. Turning uses cosine and sine: seen from above, the arrow (0, 1) becomes (sin θ, cos θ)."
                    ),
                    turn,
                    drawing(220, 200, _ray(0, 1, GREY, "before") + _ray(math.sin(_a), math.cos(_a), BLUE, "after")),
                    mo.md(f"(sin {turn.value}°, cos {turn.value}°) = ({math.sin(_a):.2f}, {math.cos(_a):.2f})"),
                ]
            ),
            "Optional refresher: the dot product": mo.vstack(
                [
                    mo.md(
                        "Multiply two arrows number by number and add: $a \\cdot b = a_x b_x + a_y b_y + a_z b_z$. For arrows of length 1 the result is the **cosine of the angle** between them: 1 for the same direction, 0 for a right angle, negative beyond."
                    ),
                    swing,
                    drawing(220, 125, _ray(1, 0, BLUE, "a") + _ray(math.cos(_b), math.sin(_b), ORANGE, "b")),
                    mo.md(f"a · b = {math.cos(_b):.2f}"),
                ]
            ),
            "Optional refresher: the cross product": mo.md(r"""
            From two arrows along a surface, the **cross product** makes a third one that stands straight up on it: the **normal**. Check it with dot products:
            $a \times b = (a_y b_z - a_z b_y,\; a_z b_x - a_x b_z,\; a_x b_y - a_y b_x)$ gives 0 against $a$ and against $b$. Its length is the area of the
            parallelogram between the two arrows, and swapping $a$ and $b$ flips it to the other side.
            """),
            "Optional refresher: reading the C++": mo.md("""
            `struct` groups values under one name. `std::vector<float>` is a growing list of numbers. `const` promises not to change something. `float` is a
            number with about 7 correct digits. `x < 0 ? a : b` means "a if x is negative, otherwise b".
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Flatten the world

    Our points live in space, the screen is flat. Look at the scene from the side: light travels straight from the stick to the eye and crosses the
    screen on the way. **Drag the top of the stick.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(Pinhole()),
            mo.callout(
                mo.md(
                    r"**Divide by depth:** $x_{\text{screen}} = x / z$ and $y_{\text{screen}} = y / z$. This one division is what makes a picture look 3D."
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
            "Why divide by depth": proof(
                [
                    (r"\frac{y_s}{1} = \frac{y}{z}", "two triangles with the same angle at the eye: same height per depth"),
                    (r"y_s = \frac{y}{z}", "the screen stands at depth 1; x works the same way"),
                    (r"y_s(2z) = \frac12\, y_s(z)", "twice as far, half as large"),
                    (r"z \to 0: \; y_s \to \infty", "at the eye it explodes: cut triangles off just before (near clipping)"),
                ]
            ),
            "Why turning uses sin and cos": proof(
                [
                    (r"x = r \sin a, \quad z = r \cos a", "a point seen from above, at angle a"),
                    (r"x' = r \sin(a + \theta)", "turning only adds θ to the angle"),
                    (r"= r \sin a \cos\theta + r \cos a \sin\theta", "the addition formula"),
                    (r"x' = x \cos\theta + z \sin\theta", "put x and z back"),
                    (r"z' = z \cos\theta - x \sin\theta", "the same with cos(a + θ)"),
                ]
            ),
            "From numbers to cells": mo.md(r"""
            $x/z$ is a number around 0; a cell is a column and a row. For a grid of $W \times H$ letters:

            $$\text{column} = \frac{W}{2} + \text{zoom} \cdot \frac{x}{z} \cdot \frac{H}{2} \cdot 2 \qquad \text{row} = \frac{H}{2} - \text{zoom} \cdot \frac{y}{z} \cdot \frac{H}{2}$$

            - The **minus** turns the picture upright: row 0 is at the top, but y grows upwards.
            - The last **2** is the shape of a letter: about twice as tall as wide. On a normal screen, with square pixels, it is 1.
            """),
            "Where are the matrices?": mo.md("""
            Large engines write *move*, *turn* and *project* as 4 × 4 tables of numbers (matrices), because then a whole chain of steps multiplies into one table and
            every point needs one product. The fourth number carries z along, and the graphics chip divides by it at the end. It is the same arithmetic as here; with one object and two angles,
            writing it out is shorter.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Fill triangles

    Section 1 gave three landing places per triangle. Which cells lie between them? **Drag the violet cell** over an edge, then the corners.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(Cells()),
            mo.callout(
                mo.md(
                    "**One test, three uses.** Three signs tell whether a cell is inside. The three values say how much each corner counts, which blends anything stored at the corners. "
                    "And the sign of the whole area tells whether we see the front or the back."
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
            "Why a sign tells the side": proof(
                [
                    (r"e = b - a, \quad d = p - a", "the edge from a to b, and the way from a to the cell p"),
                    (r"e_\perp = (-e_y,\; e_x)", "the edge turned by a right angle: it points inwards"),
                    (r"E = e_\perp \cdot d = e_x d_y - e_y d_x", "dot product: the cosine, times both lengths"),
                    (r"E > 0 \iff \text{angle} < 90^\circ", "so p lies on the inner side"),
                ]
            ),
            "Why the three values are weights": proof(
                [
                    (r"E = \text{base} \times \text{height}", "edge length times distance: twice the area of a, b, p"),
                    (r"E_{BC} + E_{CA} + E_{AB}", "p splits ABC into three small triangles"),
                    (r"= 2 \cdot \text{area}(ABC)", "together they are the whole"),
                    (r"w_A = \frac{E_{BC}}{2 \cdot \text{area}}", "shares that add up to 1"),
                    (r"p = A: \; w_A = 1, \; w_B = w_C = 0", "the corner itself counts fully"),
                ]
            ),
            "The code": mo.md("""
            ```cpp
            // Twice the area of a, b, p: positive on one side of a->b, negative on the other.
            static float edge(Corner a, Corner b, float x, float y) {
                return (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
            }

            // The simplest filler: ask every cell of the screen.
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x) {
                    const float px = x + 0.5f, py = y + 0.5f;     // the middle of the cell
                    const float wa = edge(b, c, px, py), wb = edge(c, a, px, py), wc = edge(a, b, px, py);
                    if (wa >= 0 && wb >= 0 && wc >= 0) letters[y * width + x] = letter;
                }
            ```
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Who is in front?

    Section 2 fills one triangle. Now two of them want the same cell. **Switch the depth buffer off and swap the order**, then drag the walls through each other.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(DepthRow()),
            mo.callout(
                mo.md(
                    "**The depth buffer** is a second grid that remembers how near the winner of each cell is. No sorting: triangles can come in any order. "
                    "We store 1/z, because that is what can be blended from the corners."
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
            "Why 1/z and not z": proof(
                [
                    (r"a\,x + b\,z = 1", "a straight wall from above (one that doesn't point at the eye)"),
                    (r"a\,\frac{x}{z} + b = \frac{1}{z}", "divide by z"),
                    (r"\frac{1}{z} = a\,x_s + b", "x/z is the place on the screen (section 1)"),
                    (
                        r"\frac{1}{z} = w_A \frac{1}{z_A} + w_B \frac{1}{z_B} + w_C \frac{1}{z_C}",
                        "a straight line on the screen: section 2's weights blend it",
                    ),
                ],
                height=225,
            ),
            "Three ways a triangle can vanish": mo.md("""
            | Test | When | Question | Needed for |
            | :--- | :--- | :--- | :--- |
            | near clipping | before dividing | is it behind the eye? | correctness: no ghosts |
            | back faces | before filling | do we see its back? | speed only, for closed objects |
            | depth buffer | in every cell | is something nearer already there? | correctness: the right order |
            """),
            "The code": mo.md("""
            ```cpp
            const float here = (wa * a.inv_z + wb * b.inv_z + wc * c.inv_z) / area;   // 1/z in this cell
            if (here > depth[i]) {      // nearer than what is there
                depth[i] = here;
                letters[i] = letter;
            }
            ```
            Before each picture the buffer is filled with 0: "infinitely far away".
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Light to letters

    Section 3 found the winner for every cell; now it needs a letter. A surface looks bright if it faces the sun. **Drag the sun.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(Sun()),
            mo.callout(
                mo.md(
                    r"**Brightness = cosine of the tilt** = $n \cdot s$, the dot product of the surface's normal $n$ and the direction to the sun $s$ (both of length 1)."
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    _ink = [(".", 2.6), ("-", 2.9), (":", 5.2), ("*", 9.4), ("+", 11.0), ("=", 11.7), ("%", 18.8), ("#", 24.7), ("@", 27.6)]
    mo.ui.tabs(
        {
            "Why the cosine": proof(
                [
                    (r"\text{beam width} = 1", "a fixed amount of light"),
                    (
                        r"\cos\theta = \frac{1}{\text{lit length}}",
                        "right triangle: the beam is the side next to θ, the surface the long side",
                    ),
                    (r"\text{lit length} = \frac{1}{\cos\theta}", "tilt spreads the light out"),
                    (r"\text{light per length} = \cos\theta = n \cdot s", "the same light on more surface"),
                ]
            ),
            "Which letters?": mo.vstack(
                [
                    mo.md(
                        "On a dark terminal, more ink means more light. We measured how much of its cell each letter covers in the font DejaVu Sans Mono:"
                    ),
                    alt.Chart(pd.DataFrame(_ink, columns=["letter", "ink"]))
                    .mark_bar(color=BLUE, cornerRadiusEnd=3)
                    .encode(
                        x=alt.X(
                            "letter:N",
                            sort=None,
                            title=None,
                            axis=alt.Axis(labelAngle=0, labelFontSize=16, labelFont="monospace"),
                        ),
                        y=alt.Y("ink:Q", title="ink, % of the cell"),
                        tooltip=["letter", "ink"],
                    )
                    .properties(width=420, height=170),
                    mo.md(
                        "The popular order `.:-=+*#%@` is **not** sorted in this font: `-` has less ink than `:`, and `%` less than `#`. The steps are uneven too, so letters show brightness only roughly. Another font can change the order."
                    ),
                ]
            ),
            "What is simplified": mo.md("""
            One sun, dull surfaces and one letter per triangle. The constant 0.1 stands for light that bounces around the scene. Shadows and mirrors need to know about *other* surfaces: sections 7 and 8 add them. Shiny spots are left out. The sun is fixed to the camera, so the house changes its letters as it turns.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    detail = mo.ui.dropdown(
        {
            "80 × 24 letters": (80, 24, 1),
            "240 × 67 letters": (240, 67, 1),
            "1920 × 1080 pixels": (1920, 1080, 4),
            "3840 × 2160 pixels": (3840, 2160, 4),
        },
        value="1920 × 1080 pixels",
        label="compare 80 × 24 letters with",
    )
    return (detail,)


@app.cell(hide_code=True)
def _(detail):
    _w, _h, _bytes = detail.value
    mo.vstack(
        [
            mo.md("### What do letters make simpler?\nOur engine so far, next to one that fills a screen."),
            detail,
            mo.hstack(
                [
                    mo.stat(
                        f"{_w * _h:,}",
                        label="places to fill",
                        caption=f"{_w * _h / 1920:,.0f} × as many as 1,920 letters",
                        bordered=True,
                    ),
                    mo.stat(
                        f"{_w * _h * _bytes / 1e6:,.2f} MB" if _w * _h * _bytes > 1e5 else f"{_w * _h * _bytes / 1e3:,.1f} kB",
                        label="one picture",
                        caption=f"{_bytes} byte{'s' if _bytes > 1 else ''} per place",
                        bordered=True,
                    ),
                    mo.stat(
                        f"{_w * _h * _bytes * 60 / 1e6:,.1f} MB/s",
                        label="at 60 pictures per second",
                        caption="colour only, without depth",
                        bordered=True,
                    ),
                ],
                justify="start",
                gap=1,
            ),
            mo.md("""
            | Stage | Standard engine | With letters |
            | :--- | :--- | :--- |
            | open a window, talk to the graphics chip | hundreds of lines (OpenGL, Vulkan, …) | **gone**: print text |
            | place, turn, clip, divide | the same | **the same** |
            | fill triangles | must give every pixel on a shared edge to exactly one triangle | **simpler**: drawing it twice does no harm, nothing is transparent |
            | depth buffer | the same | **the same** |
            | light | computed for every pixel | **simpler**: once per triangle, there are only 9 letters |
            | pictures on surfaces | blend, filter, correct for depth | **optional**: only large patterns survive (section 6) |
            | smooth edges | several samples per pixel | **gone** here |
            | shadows, reflections | extra passes over the scene, or rays | **the same**, for far fewer cells (sections 7 and 8) |
            | transparency | sort, then blend | **gone** here |
            | show the picture | swap buffers in step with the display | **simpler**: one string, one write |
            | *new:* cell shape | pixels are square | letters are twice as tall as wide |
            | *new:* choosing letters | a pixel just takes a number | a sorted list of letters |
            """),
            mo.md(
                "**What stays is the heart of 3D:** place, clip, divide, fill, compare depth, light. A graphics chip runs the same stages, for millions of pixels."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    stage = mo.ui.slider(0, 6, 1, value=1, label="stage", show_value=True, full_width=True)
    return (stage,)


@app.cell(hide_code=True)
def _():
    CPP = dedent(r"""
    // ascii3d.hpp: a small 3D engine that draws with characters (C++20, no dependencies)
    #pragma once

    #include <algorithm>
    #include <array>
    #include <cmath>
    #include <cstddef>
    #include <string>
    #include <string_view>
    #include <vector>

    namespace ascii3d {

    struct Vec3 { float x = 0, y = 0, z = 0; };

    inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
    inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
    inline Vec3 operator*(float s, Vec3 a) { return {s * a.x, s * a.y, s * a.z}; }
    inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    inline Vec3 cross(Vec3 a, Vec3 b) {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    }
    inline Vec3 normalize(Vec3 a) {
        const float length = std::sqrt(dot(a, a));
        return length > 0 ? (1 / length) * a : a;
    }

    // Corners are stored once; triangles name them by number.
    // Seen from outside, a triangle's corners run clockwise.
    struct Mesh {
        std::vector<Vec3> points;
        std::vector<std::array<int, 3>> triangles;
    };

    // The camera sits at (0, 0, 0) and looks along +z; the object turns in front of it.
    struct View {
        float yaw = 0, pitch = 0, distance = 5;
        float zoom = 1.8f;               // larger = narrower field of view
        Vec3 to_sun = {-0.5f, 0.6f, -0.6f};
    };

    struct Corner { float x = 0, y = 0, inv_z = 0; };  // a place on the screen, and 1/depth

    class Screen {
    public:
        static constexpr float kCellShape = 2;  // a character cell is twice as tall as wide
        static constexpr float kNear = 0.1f;
        static constexpr std::string_view kRamp = ".-:*+=%#@";  // sorted by measured ink

        Screen(int width, int height)
            : width_(std::max(width, 1)), height_(std::max(height, 1)),
              depth_(static_cast<std::size_t>(width_) * height_) { clear(); }

        void clear() {
            std::fill(depth_.begin(), depth_.end(), 0.0f);  // 1/z = 0: infinitely far
            letters_.assign(static_cast<std::size_t>(width_ + 1) * height_, ' ');
            for (int y = 0; y < height_; ++y) letters_[index(width_, y)] = '\n';
        }

        void draw(const Mesh& mesh, const View& view) {
            const Vec3 sun = normalize(view.to_sun);
            place(mesh.points, view);
            for (const auto& [i, j, k] : mesh.triangles) {
                const Vec3 a = seen_[i], b = seen_[j], c = seen_[k];
                const Vec3 normal = cross(b - a, c - a);
                if (dot(normal, a) >= 0) continue;  // we see its back
                const char letter = shade(normalize(normal), sun);
                Vec3 cut[4];
                const int corners = clip_near(a, b, c, cut);
                for (int n = 2; n < corners; ++n)
                    fill(project(cut[0], view.zoom), project(cut[n - 1], view.zoom),
                         project(cut[n], view.zoom), letter);
            }
        }

        // The whole picture, line breaks included: print it with a single write.
        const std::string& text() const { return letters_; }

    private:
        int width_, height_;
        std::vector<float> depth_;
        std::string letters_;
        std::vector<Vec3> seen_;  // the points as the camera sees them

        std::size_t index(int x, int y) const { return static_cast<std::size_t>(width_ + 1) * y + x; }

        // Turn every point and push it away from the camera, once.
        void place(const std::vector<Vec3>& points, const View& v) {
            const float cy = std::cos(v.yaw), sy = std::sin(v.yaw);
            const float cp = std::cos(v.pitch), sp = std::sin(v.pitch);
            seen_.resize(points.size());
            for (std::size_t i = 0; i < points.size(); ++i) {
                const Vec3 p = points[i];
                const Vec3 q = {cy * p.x + sy * p.z, p.y, cy * p.z - sy * p.x};
                seen_[i] = {q.x, cp * q.y - sp * q.z, sp * q.y + cp * q.z + v.distance};
            }
        }

        // Brightness is the cosine between the surface's direction and the sun's.
        static char shade(Vec3 normal, Vec3 sun) {
            const float light = 0.1f + 0.9f * std::max(0.0f, dot(normal, sun));
            const int last = static_cast<int>(kRamp.size()) - 1;
            return kRamp[std::clamp(static_cast<int>(light * kRamp.size()), 0, last)];
        }

        // Keep the part in front of the camera: 0, 3 or 4 corners.
        static int clip_near(Vec3 a, Vec3 b, Vec3 c, Vec3 (&out)[4]) {
            const Vec3 in[3] = {a, b, c};
            int n = 0;
            for (int i = 0; i < 3; ++i) {
                const Vec3 p = in[i], q = in[(i + 1) % 3];
                if (p.z >= kNear) out[n++] = p;
                if ((p.z >= kNear) != (q.z >= kNear))
                    out[n++] = p + ((kNear - p.z) / (q.z - p.z)) * (q - p);
            }
            return n;
        }

        // Divide by depth, then stretch to the grid. Row 0 is at the top.
        Corner project(Vec3 p, float zoom) const {
            const float half = 0.5f * height_, inv_z = 1 / p.z;
            return {0.5f * width_ + zoom * p.x * inv_z * half * kCellShape,
                    half - zoom * p.y * inv_z * half, inv_z};
        }

        // Twice the area of a, b, p: positive on one side of a->b, negative on the other.
        static float edge(Corner a, Corner b, float x, float y) {
            return (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
        }

        // The cells of one row, counted from the left, that are still in the race.
        struct Row {
            float from, to;
            // Keep the cells where w + cell * step >= 0: solve for the cell instead of testing each one.
            void keep(float w, float step) {
                if (step > 0) from = std::max(from, std::ceil(-w / step));
                else if (step < 0) to = std::min(to, std::floor(-w / step) + 1);
                else if (w < 0) to = 0;
            }
        };

        void fill(Corner a, Corner b, Corner c, char letter) {
            const float area = edge(a, b, c.x, c.y);
            if (!(area > 0)) return;
            // Only visit rows and columns inside the triangle's box.
            const auto cell = [](float v, int size) {
                return static_cast<int>(std::clamp(v, 0.0f, static_cast<float>(size)));
            };
            const int x0 = cell(std::min({a.x, b.x, c.x}), width_);
            const int x1 = cell(std::max({a.x, b.x, c.x}) + 1, width_);
            const int y0 = cell(std::min({a.y, b.y, c.y}), height_);
            const int y1 = cell(std::max({a.y, b.y, c.y}) + 1, height_);

            // One cell to the right changes each value by a constant.
            const float da = b.y - c.y, db = c.y - a.y, dc = a.y - b.y;
            const float dz = (da * a.inv_z + db * b.inv_z + dc * c.inv_z) / area;
            for (int y = y0; y < y1; ++y) {
                const float px = x0 + 0.5f, py = y + 0.5f;  // the middle of the row's first cell
                const float wa = edge(b, c, px, py), wb = edge(c, a, px, py), wc = edge(a, b, px, py);
                Row row{0, static_cast<float>(x1 - x0)};
                row.keep(wa, da);
                row.keep(wb, db);
                row.keep(wc, dc);
                if (!(row.from < row.to)) continue;

                const float z = (wa * a.inv_z + wb * b.inv_z + wc * c.inv_z) / area;
                float* depth = &depth_[static_cast<std::size_t>(width_) * y + x0];
                char* out = &letters_[index(x0, y)];
                for (int i = static_cast<int>(row.from); i < static_cast<int>(row.to); ++i) {
                    const float here = z + i * dz;
                    if (here > depth[i]) {  // nearer than what is there
                        depth[i] = here;
                        out[i] = letter;
                    }
                }
            }
        }
    };

    }  // namespace ascii3d
    """).strip()
    DEMO = dedent(r"""
    // demo.cpp    g++ -std=c++20 -O3 -march=native demo.cpp -o demo && ./demo        (Ctrl+C stops it)
    #include "ascii3d.hpp"

    #include <chrono>
    #include <cstdio>
    #include <cstring>
    #include <numbers>
    #include <thread>

    // Points 0 to 9: walls and roof. Points 10 to 17: the chimney.
    ascii3d::Mesh house() {
        return {{
            {-1, -1, -0.8f}, {1, -1, -0.8f}, {1, 0.2f, -0.8f}, {-1, 0.2f, -0.8f},
            {-1, -1, 0.8f}, {1, -1, 0.8f}, {1, 0.2f, 0.8f}, {-1, 0.2f, 0.8f},
            {-1, 1, 0}, {1, 1, 0}, {0.4f, 0.3f, -0.55f}, {0.75f, 0.3f, -0.55f},
            {0.75f, 1.25f, -0.55f}, {0.4f, 1.25f, -0.55f}, {0.4f, 0.3f, -0.2f}, {0.75f, 0.3f, -0.2f},
            {0.75f, 1.25f, -0.2f}, {0.4f, 1.25f, -0.2f}},
        {
            {0, 3, 2}, {0, 2, 1}, {4, 5, 6}, {4, 6, 7}, {0, 1, 5}, {0, 5, 4}, {0, 4, 7},
            {0, 7, 3}, {3, 7, 8}, {1, 2, 6}, {1, 6, 5}, {2, 9, 6}, {3, 8, 9}, {3, 9, 2},
            {7, 6, 9}, {7, 9, 8}, {10, 13, 12}, {10, 12, 11}, {14, 15, 16}, {14, 16, 17}, {10, 14, 17},
            {10, 17, 13}, {11, 12, 16}, {11, 16, 15}, {13, 17, 16}, {13, 16, 12}}};
    }

    ascii3d::Mesh donut(int around, int through) {
        ascii3d::Mesh m;
        const float turn = 2 * std::numbers::pi_v<float>;
        for (int i = 0; i < around; ++i)
            for (int j = 0; j < through; ++j) {
                const float u = turn * i / around, v = turn * j / through, r = 1 + 0.45f * std::cos(v);
                m.points.push_back({r * std::cos(u), r * std::sin(u), 0.45f * std::sin(v)});
                const int i2 = (i + 1) % around, j2 = (j + 1) % through;
                const int a = i * through + j, b = i2 * through + j, c = i2 * through + j2, d = i * through + j2;
                m.triangles.push_back({a, b, c});
                m.triangles.push_back({a, c, d});
            }
        return m;
    }

    int main(int argc, char** argv) {
        const ascii3d::Mesh mesh = argc > 1 && std::strcmp(argv[1], "donut") == 0 ? donut(60, 30) : house();
        ascii3d::Screen screen(80, 24);
        std::fputs("\x1b[2J", stdout);  // clear the terminal once
        for (int frame = 0;; ++frame) {
            screen.clear();
            screen.draw(mesh, {.yaw = 0.04f * frame, .pitch = -0.4f});
            std::fputs("\x1b[H", stdout);  // back to the top left corner
            std::fwrite(screen.text().data(), 1, screen.text().size(), stdout);
            std::fflush(stdout);
            std::this_thread::sleep_for(std::chrono::milliseconds(33));
        }
    }
    """).strip()
    STUDIO = dedent(r"""
    // studio.hpp: colour, pictures, smooth shading, shadows and ray tracing, on top of ascii3d.hpp
    #pragma once

    #include <cstdio>
    #include <limits>
    #include <numeric>

    #include "ascii3d.hpp"

    namespace ascii3d {

    struct Color {
        float r = 1, g = 1, b = 1;
    };  // each from 0 to 1

    inline Color mix(Color a, Color b, float t) {
        return {a.r + t * (b.r - a.r), a.g + t * (b.g - a.g), a.b + t * (b.b - a.b)};
    }

    // A small picture to put on surfaces. Outside 0..1 it repeats. v = 0 is the bottom row.
    struct Picture {
        int width = 1, height = 1;
        std::vector<Color> colors{Color{}};

        Color at(float u, float v) const {
            const int x = std::min(static_cast<int>((u - std::floor(u)) * width), width - 1);
            const int y = std::min(static_cast<int>((v - std::floor(v)) * height), height - 1);
            return colors[static_cast<std::size_t>(height - 1 - y) * width + x];
        }
    };

    struct Paint {
        Picture picture;
        float mirror = 0;
    };  // mirror: the share of light that bounces on

    struct Triangle {
        Vec3 at[3], normal[3];  // a normal per corner, for smooth shading
        float u[3], v[3];       // where each corner sits on the picture
        int paint = 0;
    };

    struct Scene {
        std::vector<Triangle> triangles;
        std::vector<Paint> paints;
        Vec3 to_sun = {-0.5f, 0.8f, -0.6f};
    };

    // What the eye sees in one cell. b and c are the weights of corners B and C; A has the rest.
    struct Hit {
        int triangle = -1;
        float z = 0, b = 0, c = 0;
    };

    inline Vec3 blend(const Vec3 (&v)[3], float b, float c) {
        return (1 - b - c) * v[0] + b * v[1] + c * v[2];
    }
    inline Vec3 face(const Triangle& t) {
        return normalize(cross(t.at[1] - t.at[0], t.at[2] - t.at[0]));
    }

    // Where does a ray meet a triangle? Keeps the hit if it is nearer than the best one so far.
    inline bool meet(Vec3 from, Vec3 dir, const Triangle& t, int id, Hit& best) {
        const Vec3 e1 = t.at[1] - t.at[0], e2 = t.at[2] - t.at[0], n = cross(e1, e2),
                   s = from - t.at[0];
        const float slope = dot(n, dir);
        if (slope >= 0) return false;  // we see its back, or fly along it
        const float z = -dot(n, s) / slope;
        if (z <= 0 || z >= best.z) return false;
        const Vec3 q = cross(s, dir);
        const float b = -dot(e2, q) / slope, c = dot(e1, q) / slope;
        if (b < 0 || c < 0 || b + c > 1) return false;
        best = {id, z, b, c};
        return true;
    }

    // Boxes in boxes: a ray that misses a box skips everything inside it.
    class Tree {
    public:
        explicit Tree(const std::vector<Triangle>& triangles)
            : triangles_(triangles), order_(triangles.size()) {
            std::iota(order_.begin(), order_.end(), 0);
            if (!order_.empty()) build(0, static_cast<int>(order_.size()));
        }

        // The nearest hit, or with `any` just the first one found (enough for a shadow).
        Hit trace(Vec3 from, Vec3 dir, bool any = false) const {
            Hit best{-1, std::numeric_limits<float>::infinity()};
            const Vec3 inv = {1 / dir.x, 1 / dir.y, 1 / dir.z};
            for (int i = 0; i < static_cast<int>(boxes_.size());) {
                const Box& box = boxes_[i];
                if (!crosses(box, from, inv, best.z)) {
                    i = box.skip;
                    continue;
                }
                for (int k = box.first; k < box.last; ++k)
                    if (meet(from, dir, triangles_[order_[k]], order_[k], best) && any) return best;
                ++i;
            }
            return best;
        }

    private:
        struct Box {
            Vec3 low, high;
            int first = 0, last = 0, skip = 0;
        };  // skip: the next box outside this one

        static bool crosses(const Box& box, Vec3 from, Vec3 inv, float far) {
            float near = 0;
            const auto clip = [&](float low, float high, float start, float inverse) {
                const float a = (low - start) * inverse, b = (high - start) * inverse;
                near = std::max(near, std::min(a, b));
                far = std::min(far, std::max(a, b));
            };
            clip(box.low.x, box.high.x, from.x, inv.x);
            clip(box.low.y, box.high.y, from.y, inv.y);
            clip(box.low.z, box.high.z, from.z, inv.z);
            return near <= far;
        }

        void build(int first, int last) {
            const float inf = std::numeric_limits<float>::infinity();
            Box box{{inf, inf, inf}, {-inf, -inf, -inf}};
            for (int k = first; k < last; ++k)
                for (const Vec3 p : triangles_[order_[k]].at) {
                    box.low = {std::min(box.low.x, p.x), std::min(box.low.y, p.y),
                               std::min(box.low.z, p.z)};
                    box.high = {std::max(box.high.x, p.x), std::max(box.high.y, p.y),
                                std::max(box.high.z, p.z)};
                }
            const std::size_t me = boxes_.size();
            boxes_.push_back(box);
            if (last - first <= 2) {
                boxes_[me].first = first;
                boxes_[me].last = last;
            } else {  // halve the triangles along the longest side
                const Vec3 size = box.high - box.low;
                const auto axis = size.x >= size.y && size.x >= size.z ? &Vec3::x
                                  : size.y >= size.z                   ? &Vec3::y
                                                                       : &Vec3::z;
                const auto middle = [&](int t) {
                    const auto& p = triangles_[t].at;
                    return p[0].*axis + p[1].*axis + p[2].*axis;
                };
                const int half = (first + last) / 2;
                std::nth_element(order_.begin() + first, order_.begin() + half, order_.begin() + last,
                                 [&](int s, int t) { return middle(s) < middle(t); });
                build(first, half);
                build(half, last);
            }
            boxes_[me].skip = static_cast<int>(boxes_.size());
        }

        const std::vector<Triangle>& triangles_;
        std::vector<int> order_;
        std::vector<Box> boxes_;
    };

    // The sun's own depth buffer: for each place it looks at, how high is the first thing it meets?
    class SunMap {
    public:
        SunMap(const Scene& scene, int size)
            : size_(size),
              sun_(normalize(scene.to_sun)),
              right_(normalize(cross(std::abs(sun_.y) < 0.9f ? Vec3{0, 1, 0} : Vec3{1, 0, 0}, sun_))),
              up_(cross(sun_, right_)),
              height_(static_cast<std::size_t>(size) * size, -std::numeric_limits<float>::infinity()) {
            for (const Triangle& t : scene.triangles)
                for (const Vec3 p : t.at) reach_ = std::max(reach_, std::sqrt(dot(p, p)));
            for (const Triangle& t : scene.triangles)
                if (dot(face(t), sun_) > 0) fill(look(t.at[0]), look(t.at[1]), look(t.at[2]));
        }

        // Is something else between p and the sun? The margin forgives the map's coarse cells.
        bool hides(Vec3 p, float margin) const {
            const Vec3 q = look(p);
            const int x = std::clamp(static_cast<int>(q.x), 0, size_ - 1),
                      y = std::clamp(static_cast<int>(q.y), 0, size_ - 1);
            return height_[static_cast<std::size_t>(y) * size_ + x] > q.z + margin;
        }

    private:
        // Seen from the sun: map column, map row, height. No dividing: the sun is far away.
        Vec3 look(Vec3 p) const {
            const float scale = 0.5f * size_ / reach_;
            return {0.5f * size_ + scale * dot(p, right_), 0.5f * size_ + scale * dot(p, up_),
                    dot(p, sun_)};
        }

        void fill(Vec3 a, Vec3 b, Vec3 c) {
            const auto edge = [](Vec3 p, Vec3 q, float x, float y) {
                return (q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x);
            };
            const float area = edge(a, b, c.x, c.y);
            if (area == 0) return;
            const auto cell = [&](float v) {
                return static_cast<int>(std::clamp(v, 0.0f, static_cast<float>(size_)));
            };
            for (int y = cell(std::min({a.y, b.y, c.y})); y < cell(std::max({a.y, b.y, c.y}) + 1); ++y)
                for (int x = cell(std::min({a.x, b.x, c.x})); x < cell(std::max({a.x, b.x, c.x}) + 1);
                     ++x) {
                    const float px = x + 0.5f, py = y + 0.5f;
                    const float wa = edge(b, c, px, py) / area, wb = edge(c, a, px, py) / area,
                                wc = edge(a, b, px, py) / area;
                    if (wa < 0 || wb < 0 || wc < 0) continue;
                    float& highest = height_[static_cast<std::size_t>(y) * size_ + x];
                    highest = std::max(highest, wa * a.z + wb * b.z + wc * c.z);
                }
        }

        int size_;
        Vec3 sun_, right_, up_;
        float reach_ = 1e-6f;
        std::vector<float> height_;
    };

    enum class Method { Fill, Trace };  // for each triangle its cells, or for each cell its triangle
    enum class Shadows { None, Map, Rays };

    struct Style {
        Method method = Method::Fill;
        Shadows shadows = Shadows::Map;
        bool smooth = true;
        int bounces = 0;       // how often light may bounce between mirrors
        float margin = 0.06f;  // for the sun's map
    };

    // Draws one scene from any side. The tree and the sun's map are built once.
    class Studio {
    public:
        Studio(Scene scene, int width, int height, int map_size = 256)
            : scene_(std::move(scene)),
              sun_(normalize(scene_.to_sun)),
              tree_(scene_.triangles),
              map_(scene_, map_size),
              width_(std::max(width, 1)),
              height_(std::max(height, 1)),
              hits_(static_cast<std::size_t>(width_) * height_),
              looks_(hits_.size()) {}
        Studio(const Studio&) = delete;  // the tree points into this scene
        Studio& operator=(const Studio&) = delete;

        void draw(const View& view, const Style& style) {
            if (style.method == Method::Fill)
                fill_all(view);
            else
                trace_all(view);
            const Vec3 eye = unturn({0, 0, -view.distance}, view);
            for (int y = 0; y < height_; ++y)
                for (int x = 0; x < width_; ++x) {
                    const std::size_t i = index(x, y);
                    looks_[i] = hits_[i].triangle < 0
                                    ? Look{}
                                    : look(hits_[i], eye, ray(x, y, view), style, style.bounces);
                }
        }

        // The picture with colour codes. A code is only written when the colour changes.
        std::string text() const {
            std::string out;
            char code[32], last[32] = "";
            for (int y = 0; y < height_; ++y, out += '\n')
                for (int x = 0; x < width_; ++x) {
                    const Look& l = looks_[index(x, y)];
                    if (l.light < 0) {
                        out += ' ';
                        continue;
                    }
                    const auto byte = [](float v) {
                        return static_cast<int>(std::clamp(v, 0.0f, 1.0f) * 255 + 0.5f);
                    };
                    std::snprintf(code, sizeof code, "\x1b[38;2;%d;%d;%dm", byte(l.color.r),
                                  byte(l.color.g), byte(l.color.b));
                    if (std::string_view(code) != last)
                        out += code, std::copy(code, code + sizeof code, last);
                    const int last_letter = static_cast<int>(Screen::kRamp.size()) - 1;
                    out += Screen::kRamp[std::clamp(static_cast<int>(l.light * Screen::kRamp.size()), 0,
                                                    last_letter)];
                }
            return out += "\x1b[0m";
        }

        struct Look {
            Color color;
            float light = -1;
        };  // light below 0: nothing here
        const std::vector<Look>& looks() const { return looks_; }
        const std::vector<Hit>& hits() const { return hits_; }

    private:
        struct Point {
            Vec3 at;
            float b, c;
        };  // a corner that remembers its weights
        struct Spot {
            float x, y, inv_z, b_z, c_z;
        };  // the same on the screen, divided by depth

        std::size_t index(int x, int y) const { return static_cast<std::size_t>(y) * width_ + x; }

        static Vec3 turn(Vec3 p, const View& v) {
            const float cy = std::cos(v.yaw), sy = std::sin(v.yaw), cp = std::cos(v.pitch),
                        sp = std::sin(v.pitch);
            const Vec3 q = {cy * p.x + sy * p.z, p.y, cy * p.z - sy * p.x};
            return {q.x, cp * q.y - sp * q.z, sp * q.y + cp * q.z};
        }
        static Vec3 unturn(Vec3 p, const View& v) {  // the same two turns, backwards
            const float cy = std::cos(v.yaw), sy = std::sin(v.yaw), cp = std::cos(v.pitch),
                        sp = std::sin(v.pitch);
            const Vec3 q = {p.x, cp * p.y + sp * p.z, cp * p.z - sp * p.y};
            return {cy * q.x - sy * q.z, q.y, cy * q.z + sy * q.x};
        }

        // The direction from the eye through the middle of a cell: section 1, backwards.
        Vec3 ray(int x, int y, const View& view) const {
            const float half = 0.5f * height_;
            return unturn({(x + 0.5f - 0.5f * width_) / (view.zoom * half * Screen::kCellShape),
                           (half - y - 0.5f) / (view.zoom * half), 1},
                          view);
        }

        // For each cell: which triangle does its ray meet first?
        void trace_all(const View& view) {
            const Vec3 eye = unturn({0, 0, -view.distance}, view);
            for (int y = 0; y < height_; ++y)
                for (int x = 0; x < width_; ++x) hits_[index(x, y)] = tree_.trace(eye, ray(x, y, view));
        }

        // For each triangle: which cells does it cover?
        void fill_all(const View& view) {
            std::fill(hits_.begin(), hits_.end(), Hit{});
            for (std::size_t id = 0; id < scene_.triangles.size(); ++id) {
                Point p[3], cut[4];
                for (int k = 0; k < 3; ++k)
                    p[k] = {turn(scene_.triangles[id].at[k], view) + Vec3{0, 0, view.distance},
                            k == 1 ? 1.0f : 0.0f, k == 2 ? 1.0f : 0.0f};
                if (dot(cross(p[1].at - p[0].at, p[2].at - p[0].at), p[0].at) >= 0) continue;
                int n = 0;
                for (int k = 0; k < 3;
                     ++k) {  // near clipping; the weights are cut along with the corners
                    const Point& a = p[k];
                    const Point& b = p[(k + 1) % 3];
                    if (a.at.z >= Screen::kNear) cut[n++] = a;
                    if ((a.at.z >= Screen::kNear) != (b.at.z >= Screen::kNear)) {
                        const float t = (Screen::kNear - a.at.z) / (b.at.z - a.at.z);
                        cut[n++] = {a.at + t * (b.at - a.at), a.b + t * (b.b - a.b),
                                    a.c + t * (b.c - a.c)};
                    }
                }
                for (int k = 2; k < n; ++k)
                    fill(project(cut[0], view.zoom), project(cut[k - 1], view.zoom),
                         project(cut[k], view.zoom), static_cast<int>(id));
            }
        }

        Spot project(const Point& p, float zoom) const {
            const float half = 0.5f * height_, inv_z = 1 / p.at.z;
            return {0.5f * width_ + zoom * p.at.x * inv_z * half * Screen::kCellShape,
                    half - zoom * p.at.y * inv_z * half, inv_z, p.b * inv_z, p.c * inv_z};
        }

        // Blend 1/z, b/z and c/z over the triangle; dividing by 1/z gives the true weights back.
        void fill(const Spot& a, const Spot& b, const Spot& c, int id) {
            const auto edge = [](const Spot& p, const Spot& q, float x, float y) {
                return (q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x);
            };
            const float area = edge(a, b, c.x, c.y);
            if (!(area > 0)) return;
            const auto cell = [](float v, int size) {
                return static_cast<int>(std::clamp(v, 0.0f, static_cast<float>(size)));
            };
            const int x0 = cell(std::min({a.x, b.x, c.x}), width_),
                      x1 = cell(std::max({a.x, b.x, c.x}) + 1, width_);
            const int y0 = cell(std::min({a.y, b.y, c.y}), height_),
                      y1 = cell(std::max({a.y, b.y, c.y}) + 1, height_);
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) {
                    const float px = x + 0.5f, py = y + 0.5f;
                    const float wa = edge(b, c, px, py), wb = edge(c, a, px, py),
                                wc = edge(a, b, px, py);
                    if (wa < 0 || wb < 0 || wc < 0) continue;
                    const float inv_z = (wa * a.inv_z + wb * b.inv_z + wc * c.inv_z) / area;
                    Hit& best = hits_[index(x, y)];
                    if (best.triangle >= 0 && inv_z * best.z <= 1)
                        continue;  // something nearer is there
                    const float z = 1 / inv_z;
                    best = {id, z, (wa * a.b_z + wb * b.b_z + wc * c.b_z) / area * z,
                            (wa * a.c_z + wb * b.c_z + wc * c.c_z) / area * z};
                }
        }

        // Colour and light of a hit. Both methods end here.
        Look look(const Hit& hit, Vec3 from, Vec3 dir, const Style& style, int bounces) const {
            const Triangle& t = scene_.triangles[hit.triangle];
            const Paint& paint = scene_.paints[t.paint];
            const float a = 1 - hit.b - hit.c;
            const Vec3 flat = face(t),
                       normal = style.smooth ? normalize(blend(t.normal, hit.b, hit.c)) : flat;
            const Vec3 p = from + hit.z * dir + 0.001f * flat;  // a hair above the surface

            float sun = std::max(0.0f, dot(normal, sun_));
            if (sun > 0 && style.shadows == Shadows::Map && map_.hides(p, style.margin)) sun = 0;
            if (sun > 0 && style.shadows == Shadows::Rays && tree_.trace(p, sun_, true).triangle >= 0)
                sun = 0;
            const Look own = {paint.picture.at(a * t.u[0] + hit.b * t.u[1] + hit.c * t.u[2],
                                               a * t.v[0] + hit.b * t.v[1] + hit.c * t.v[2]),
                              0.1f + 0.9f * sun};
            if (paint.mirror <= 0 || bounces <= 0) return own;

            const Vec3 away = dir - 2 * dot(dir, normal) * normal;  // the mirrored direction
            const Hit next = tree_.trace(p, away);
            const Look seen = next.triangle < 0 ? Look{{0.45f, 0.62f, 0.9f}, 0.3f}
                                                : look(next, p, away, style, bounces - 1);
            return {mix(own.color, seen.color, paint.mirror),
                    own.light + paint.mirror * (seen.light - own.light)};
        }

        Scene scene_;
        Vec3 sun_;
        Tree tree_;
        SunMap map_;
        int width_, height_;
        std::vector<Hit> hits_;
        std::vector<Look> looks_;
    };

    }  // namespace ascii3d
    """).strip()
    SCENE = dedent(r"""
    // studio.cpp    g++ -std=c++20 -O3 -march=native studio.cpp -o studio && ./studio trace (Ctrl+C
    // stops it)
    #include "studio.hpp"

    #include <chrono>
    #include <cstring>
    #include <numbers>
    #include <thread>

    using namespace ascii3d;

    constexpr Color kWall{0.93f, 0.80f, 0.56f}, kGlass{0.36f, 0.68f, 0.95f}, kDoor{0.72f, 0.40f, 0.22f};
    constexpr Color kRoof{0.90f, 0.36f, 0.27f}, kRoofDark{0.66f, 0.22f, 0.19f},
        kBrick{0.72f, 0.72f, 0.76f};
    constexpr Color kGrass{0.45f, 0.80f, 0.42f}, kGrassDark{0.16f, 0.50f, 0.32f},
        kRed{0.96f, 0.32f, 0.42f}, kWhite{0.97f, 0.97f, 0.97f};

    // One letter per colour: a picture you can edit.
    Picture wall_picture() {
        const std::vector<std::string> rows = {"............", "............", "............",
                                               "............", "............", "............",
                                               ".ooo....ooo.", ".ooo.##.ooo.", ".ooo.##.ooo.",
                                               ".....##.....", ".....##.....", ".....##....."};
        Picture p{12, 12, {}};
        for (const std::string& row : rows)
            for (const char c : row) p.colors.push_back(c == 'o' ? kGlass : c == '#' ? kDoor : kWall);
        return p;
    }

    void add(Scene& s, Vec3 a, Vec3 b, Vec3 c, int paint) {  // a flat triangle; the caller sets u and v
        Triangle t{{a, b, c}, {}, {0, 0, 0}, {0, 0, 0}, paint};
        for (Vec3& n : t.normal) n = normalize(cross(b - a, c - a));
        s.triangles.push_back(t);
    }

    // A house and a ball on a lawn.
    Scene garden() {
        Scene s;
        s.paints = {{{2, 2, {kGrass, kGrassDark, kGrassDark, kGrass}}},
                    {wall_picture()},
                    {{1, 2, {kRoof, kRoofDark}}},
                    {{1, 1, {kBrick}}},
                    {{2, 1, {kRed, kWhite}}, 0.7f}};
        const float g = 2.4f;  // the lawn: two large triangles
        add(s, {-g, -1, -g}, {-g, -1, g}, {g, -1, g}, 0);
        add(s, {-g, -1, -g}, {g, -1, g}, {g, -1, -g}, 0);
        for (Triangle& t : s.triangles)
            for (int k = 0; k < 3; ++k)
                t.u[k] = (t.at[k].x + g) / 1.2f, t.v[k] = (t.at[k].z + g) / 1.2f;

        const std::vector<Vec3> p = {{-1, -1, -0.8f},
                                     {1, -1, -0.8f},
                                     {1, 0.2f, -0.8f},
                                     {-1, 0.2f, -0.8f},
                                     {-1, -1, 0.8f},
                                     {1, -1, 0.8f},
                                     {1, 0.2f, 0.8f},
                                     {-1, 0.2f, 0.8f},
                                     {-1, 1, 0},
                                     {1, 1, 0},
                                     {0.4f, 0.3f, -0.55f},
                                     {0.75f, 0.3f, -0.55f},
                                     {0.75f, 1.25f, -0.55f},
                                     {0.4f, 1.25f, -0.55f},
                                     {0.4f, 0.3f, -0.2f},
                                     {0.75f, 0.3f, -0.2f},
                                     {0.75f, 1.25f, -0.2f},
                                     {0.4f, 1.25f, -0.2f}};
        const std::vector<std::array<int, 3>> house = {
            {0, 3, 2},    {0, 2, 1},    {4, 5, 6},    {4, 6, 7},    {0, 1, 5},    {0, 5, 4},
            {0, 4, 7},    {0, 7, 3},    {3, 7, 8},    {1, 2, 6},    {1, 6, 5},    {2, 9, 6},
            {3, 8, 9},    {3, 9, 2},    {7, 6, 9},    {7, 9, 8},    {10, 13, 12}, {10, 12, 11},
            {14, 15, 16}, {14, 16, 17}, {10, 14, 17}, {10, 17, 13}, {11, 12, 16}, {11, 16, 15},
            {13, 17, 16}, {13, 16, 12}};
        const Vec3 move = {-0.8f, 0, 0.4f};
        for (const auto& [i, j, k] : house) {
            const Vec3 n = normalize(cross(p[j] - p[i], p[k] - p[i]));
            const bool roof = i < 10 && n.y > 0.1f;
            add(s, p[i] + move, p[j] + move, p[k] + move, i >= 10 ? 3 : roof ? 2 : 1);
            for (int q = 0; q < 3; ++q) {
                const Vec3 at = p[std::array{i, j, k}[q]];
                s.triangles.back().u[q] = std::abs(n.x) > 0.5f ? (at.z + 0.8f) / 1.6f : (at.x + 1) / 2;
                s.triangles.back().v[q] = roof ? 4 * at.y : (at.y + 1) / 2;
            }
        }

        // The ball: flat triangles, but every corner keeps the round ball's normal.
        const int around = 16, down = 8;
        const float turn = 2 * std::numbers::pi_v<float>, radius = 0.65f;
        const Vec3 middle = {1.25f, -1 + radius, -1.05f};
        const auto corner = [&](Triangle& t, int k, int i, int j) {
            const float a = turn * i / around, h = turn / 2 * j / down;
            t.normal[k] = {std::sin(h) * std::cos(a), std::cos(h), std::sin(h) * std::sin(a)};
            t.at[k] = middle + radius * t.normal[k];
            t.u[k] = 4.0f * i / around;
            t.v[k] = 0;
        };
        for (int i = 0; i < around; ++i)
            for (int j = 0; j < down; ++j) {
                Triangle a, b;
                a.paint = b.paint = 4;
                corner(a, 0, i, j), corner(a, 1, i + 1, j + 1), corner(a, 2, i, j + 1);
                corner(b, 0, i, j), corner(b, 1, i + 1, j), corner(b, 2, i + 1, j + 1);
                if (j < down - 1) s.triangles.push_back(a);
                if (j > 0) s.triangles.push_back(b);
            }
        for (Triangle& t : s.triangles)
            for (Vec3& at : t.at) at.y += 0.3f;  // to the middle of the picture
        return s;
    }

    #ifndef STUDIO_NO_MAIN
    int main(int argc, char** argv) {
        Style style;
        if (argc > 1 && std::strcmp(argv[1], "trace") == 0)
            style = {.method = Method::Trace, .shadows = Shadows::Rays, .bounces = 2};
        Studio studio(garden(), 100, 36);
        std::fputs("\x1b[2J", stdout);
        for (int frame = 0;; ++frame) {
            studio.draw({.yaw = 0.5f + 0.03f * frame, .pitch = -0.45f, .distance = 5.4f}, style);
            const std::string picture = "\x1b[H" + studio.text();
            std::fwrite(picture.data(), 1, picture.size(), stdout);
            std::fflush(stdout);
            std::this_thread::sleep_for(std::chrono::milliseconds(33));
        }
    }
    #endif
    """).strip()
    return CPP, DEMO, STUDIO, SCENE


@app.cell(hide_code=True)
def _(CPP, stage):
    def _part(name):
        """One function of the C++ engine, with its comment."""
        lines = CPP.split("\n")
        at = next(i for i, line in enumerate(lines) if name in line)
        stop = next(i for i in range(at, len(lines)) if lines[i] in ("    }", "};"))
        while lines[at - 1].strip().startswith("//"):
            at -= 1
        return dedent("\n".join(lines[at : stop + 1]))

    _corners = [(-1, 0.2, -0.8), (-1, 1, 0), (1, 1, 0)]
    _seen = [place(p, 0.6, -0.4, 5) for p in _corners]
    _flat = [project(p, 1.8, 80, 24) for p in _seen]
    _u, _v = ([q - p for p, q in zip(_seen[0], _seen[k], strict=True)] for k in (1, 2))
    _n = (_u[1] * _v[2] - _u[2] * _v[1], _u[2] * _v[0] - _u[0] * _v[2], _u[0] * _v[1] - _u[1] * _v[0])
    _facing = sum(p * q for p, q in zip(_n, _seen[0], strict=True))
    _sun = (-0.5, 0.6, -0.6)
    _cos = sum(p * q for p, q in zip(_n, _sun, strict=True)) / math.hypot(*_n) / math.hypot(*_sun)
    _light = 0.1 + 0.9 * max(0, _cos)
    _letter = ".-:*+=%#@"[min(8, int(9 * _light))]
    _cells = [
        (x, y)
        for y in range(24)
        for x in range(80)
        if min(edge(_flat[i], _flat[(i + 1) % 3], x + 0.5, y + 0.5) for i in range(3)) >= 0
    ]
    _table = lambda names, rows: (
        "| corner | "
        + " | ".join(names)
        + " |\n| :--- | "
        + " | ".join("---:" for _ in names)
        + " |\n"
        + "\n".join(f"| {c} | " + " | ".join(f"{v:.2f}" for v in row) + " |" for c, row in zip("ABC", rows, strict=True))
    )
    _stages = [
        (
            "Mesh",
            "struct Mesh {",
            "**The input.** Corners are stored once and triangles name them by number, because neighbours share corners.",
            "Every corner would be stored, turned and moved several times: about 4 here, 6 in the donut.",
            _table("xyz", _corners),
        ),
        (
            "place",
            "void place(",
            "**Turn the object and push it away**, so that the eye is at zero and looks along z. All later steps can then assume that.",
            "The eye would sit inside the house.",
            _table("xyz", _seen),
        ),
        (
            "back?",
            "void draw(",
            "**Skip backs.** If the normal points away from the eye, the triangle is on the far side of a closed object.",
            "The same picture, for twice the work.",
            f"normal · corner A = **{_facing:.2f}**: negative, so it faces us and stays.",
        ),
        (
            "shade",
            "static char shade(",
            "**Pick the letter** from the cosine between normal and sun. Once per triangle is enough: it is flat.",
            "All surfaces would look the same.",
            f"cosine {_cos:.2f}, brightness {_light:.2f} → **`{_letter}`**",
        ),
        (
            "clip",
            "static int clip_near(",
            "**Cut off what is behind the eye**, before dividing. One corner lost leaves 4 corners: two triangles.",
            "Ghosts of things behind you.",
            "All depths are above 0.1, so the triangle stays whole: 3 corners.",
        ),
        (
            "project",
            "Corner project(",
            "**Divide by depth and stretch to the grid.** Keep 1/z for the depth test.",
            "No perspective, and no place in the grid.",
            _table(["column", "row", "1/z"], _flat),
        ),
        (
            "fill",
            "void fill(",
            "**Visit the cells inside**, and keep the letter where this triangle is nearest.",
            "Only corners, no surfaces.",
            f"{len(_cells)} cells pass the three edge tests, in rows {min(y for _, y in _cells)} to {max(y for _, y in _cells)}. Then each asks the depth buffer.",
        ),
    ]
    _name, _key, _why, _without, _values = _stages[stage.value]
    _strip = "".join(
        f'<span style="padding:2px 9px;border-radius:6px;font:12px monospace;{f"background:{VIOLET};color:#fff" if s[0] == _name else f"border:1px solid {GREY}66"}">{s[0]}</span>'
        for s in _stages
    )
    mo.vstack(
        [
            mo.md(
                "### Follow one triangle through the C++ engine\nHalf of the front roof, on its way to a grid of 80 × 24 letters. **Move the slider.**"
            ),
            stage,
            mo.Html(f'<div style="display:flex;flex-wrap:wrap;gap:5px">{_strip}</div>'),
            mo.hstack([mo.md(f"{_why}\n\n*Without it:* {_without}"), mo.md(_values)], widths=[1, 1], gap=2, align="start"),
            mo.md(f"```cpp\n{_part(_key)}\n```"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "### Take a part out\nThe best way to see what a stage is for. *Near clipping* moves the camera close, because only there it matters."
            ),
            mo.ui.anywidget(Engine(mode="remove")),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Make it fast

    The engine works, but section 2's simplest filler asks *every* cell about *every* triangle. **Switch the optimizations on** and watch the wasted work (red) disappear.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Waste())
    return


@app.cell(hide_code=True)
def _():
    _steps = [
        "simplest version",
        "+ skip back faces",
        "+ only the box",
        "+ step by adding",
        "+ turn shared points once",
        "+ solve each row",
    ]
    _times = pd.DataFrame(
        [
            {"version": s, "object": o, "µs": t, "text": f"{t:,.0f} µs" if t >= 10 else f"{t:.1f} µs"}
            for o, row in {
                "house, 26 triangles": (128.7, 63.1, 6.1, 5.0, 4.1, 2.7),
                "donut, 900 triangles": (3669.1, 1964.0, 70.6, 65.3, 37.3, 30.6),
            }.items()
            for s, t in zip(_steps, row, strict=True)
        ]
    )
    _base = alt.Chart(_times).encode(
        y=alt.Y("version:N", sort=_steps, title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X(
            "µs:Q",
            scale=alt.Scale(type="log", domain=[1, 20000]),
            title="time per picture (µs, each line is 10 × more)",
            axis=alt.Axis(values=[1, 10, 100, 1000, 10000]),
        ),
        tooltip=["object", "version", "µs"],
    )
    mo.vstack(
        [
            mo.md(
                "### Measured in C++\nOne picture of 80 × 24 letters. Each line keeps the improvements above it, and every version draws exactly the same picture."
            ),
            alt.layer(
                _base.mark_bar(color=BLUE, cornerRadiusEnd=3, height=14).encode(x2=alt.datum(1)),
                _base.mark_text(align="left", dx=5).encode(text="text:N"),
            )
            .properties(width=250, height=150)
            .facet(column=alt.Column("object:N", sort=["house, 26 triangles", "donut, 900 triangles"], title=None)),
            mo.md(
                "*GCC 15.2, `-O3 -march=native`, one thread of an AMD EPYC 7601; middle value of many runs, clearing the grid included. The finished `ascii3d.hpp`, timed separately, takes 2.9 µs and 40 µs. Your numbers will differ.*"
            ),
            mo.callout(
                mo.md(
                    "**48 times faster for the house, 120 times for the donut, and nearly all of it by not doing useless work.** That is the first rule: count the work before you polish the code."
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
            "Skip backs": mo.md("""
            On a closed object about half of the triangles face away. One dot product per triangle saves all of their cells.
            ```cpp
            const Vec3 normal = cross(b - a, c - a);
            if (dot(normal, a) >= 0) continue;      // a is also the way from the eye to the corner
            ```
            **Needs:** corners listed in the same direction on every triangle. A single one listed the other way round becomes a hole.
            """),
            "Only the box": mo.md("""
            No cell left of the leftmost corner can be inside. The largest gain here: 10 times for the house, 28 times for the donut.
            ```cpp
            // before: for (int x = 0; x < width; ++x)
            const int x0 = cell(std::min({a.x, b.x, c.x}), width);
            const int x1 = cell(std::max({a.x, b.x, c.x}) + 1, width);
            for (int x = x0; x < x1; ++x) ...
            ```
            **Mind:** clamp *before* turning the number into an `int`. A corner just in front of the eye can land millions of columns away.
            """),
            "Step by adding": mo.md("""
            Going one cell to the right changes each edge value by a constant, so an addition replaces the whole formula (proof in the next tab).
            ```cpp
            // before: wa = edge(b, c, x + 0.5f, y + 0.5f);  in every cell
            float wa = edge(b, c, x0 + 0.5f, y + 0.5f);      // once per row
            const float da = b.y - c.y;
            for (int x = x0; x < x1; ++x, wa += da) ...
            ```
            **Mind:** rounding errors add up along a row. On a wide screen, `wa + i * da` is safer.
            """),
            "Why it's one addition": proof(
                [
                    (r"E(x) = e_x (y - a_y) - e_y (x - a_x)", "section 2's edge test, along a row"),
                    (r"E(x + 1) - E(x) = -e_y", "everything else cancels"),
                    (r"E(x + i) = E(x) - i\, e_y", "so i cells further: a straight line in i"),
                    (r"w + i\, d \ge 0", "inside, with w = E(x) and d = −e_y"),
                    (
                        r"i \ge -\frac{w}{d} \quad (d > 0)",
                        "solve it: where the row enters the triangle. For d < 0: where it leaves",
                    ),
                ]
            ),
            "Solve each row": mo.md("""
            Even in the box, about half of the cells lie outside. Don't ask them: calculate where the row enters and leaves.
            ```cpp
            // Keep the cells where w + cell * step >= 0: solve for the cell instead of testing each one.
            void keep(float w, float step) {
                if (step > 0) from = std::max(from, std::ceil(-w / step));
                else if (step < 0) to = std::min(to, std::floor(-w / step) + 1);
                else if (w < 0) to = 0;
            }
            ```
            The inner loop now only compares depths. On a full screen this makes the house twice as fast again.
            """),
            "Shared points once": mo.md("""
            In the donut each point belongs to 6 triangles. Turn all points first, then look them up.
            ```cpp
            place(mesh.points, view);                       // 450 points, once
            for (const auto& [i, j, k] : mesh.triangles) {  // instead of 3 x 900 corners
                const Vec3 a = seen[i], b = seen[j], c = seen[k];
            ```
            It matters when triangles are small: then most of the time goes into corners, not cells.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "More ways to go faster, and when they don't help": mo.md("""
            | Technique | What we measured or why | Use it when |
            | :--- | :--- | :--- |
            | **Turn on the optimizer** (`-O3`) | house: 34 µs → 2.9 µs, without changing a line | always |
            | **Write the picture at once** | one `fwrite`: 0.5 µs. Letter by letter, flushing each: 670 µs, even with the output thrown away | always; it also stops flicker |
            | **Reuse memory** | the grids are created once and only cleared | always |
            | **Fewer triangles** | donut with 900 triangles: 4% of the letters are off by more than one step from one with 57,600. With 144: 30% | details are smaller than a letter |
            | **Threads** | 80 × 24: 3 µs become 65 µs with two threads, because *starting* them takes longer than drawing. At 1920 × 1080 they gained nothing for the house either: clearing the grid takes most of the time | many pixels, and threads that are kept waiting instead of started anew |
            | **Several cells at once** (SIMD) | removing the `if` so that the compiler can treat 8 cells together was no faster than solving each row | long rows, heavy work per cell |
            | **Near things first** | hidden cells fail the depth test before anything costly happens. Here a cell costs almost nothing | light is computed per cell |
            | **Skip whole objects** | test one ball or box around each object before its triangles | large worlds |
            | **A graphics chip** | the same stages, thousands of cells at a time | real pictures |

            Every version was checked against the simplest one, letter by letter. An optimization that changes the picture is a bug.
            """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Paint it

    Section 5 left us plenty of time per picture, so let's spend some on looks. Section 2's three weights blend *anything* stored at the corners: colours, places on a picture, normals. **Go through the four steps.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(Studio(mode="paint")),
            mo.callout(
                mo.md(
                    "**Letter = how much light, colour = what it is made of.** A normal screen has to multiply the two into one colour per pixel; a coloured letter can show both."
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(STUDIO):
    mo.ui.tabs(
        {
            "Why blending needs depth": proof(
                [
                    (r"u = p\,x + q\,z + r", "a place u on the picture grows evenly along a flat wall"),
                    (r"\frac{u}{z} = p\,\frac{x}{z} + q + r\,\frac{1}{z}", "divide by z"),
                    (r"\frac{u}{z} = p\,x_s + q + r\,\frac{1}{z}", "x/z is the place on the screen"),
                    (
                        r"\frac{1}{z}, \; \frac{u}{z} \; \text{are straight}",
                        "1/z by section 3, so u/z too: blend both with the weights",
                    ),
                    (r"u = \frac{u/z}{1/z}", "then divide: right again, in every cell"),
                ],
                height=225,
            ),
            "Pictures": mo.vstack(
                [
                    mo.md(
                        "A picture on a surface is called a **texture**. Each corner stores where it sits on the picture, as (u, v) from 0 to 1. The walls use this one, 12 × 12 squares, typed as text: `o` is glass, `#` is door."
                    ),
                    mo.hstack(
                        [
                            drawing(
                                168,
                                168,
                                "".join(
                                    f'<rect x="{14 * x}" y="{14 * y}" width="14" height="14" fill="{dict(o="#5cadf2", **{"#": "#b86638"}).get(c, "#edcc8f")}"/>'
                                    for y, row in enumerate(
                                        ["." * 12] * 6 + [".ooo....ooo."] + [".ooo.##.ooo."] * 2 + [".....##....."] * 3
                                    )
                                    for x, c in enumerate(row)
                                ),
                            ),
                            mo.md(cpp_part(STUDIO, "struct Picture {")),
                        ],
                        widths=[1, 3],
                        gap=2,
                        align="center",
                    ),
                    mo.md(
                        "A window is only a few letters wide, so finer details would flicker or vanish. Standard engines keep smaller, averaged copies of every picture for this (*mipmaps*)."
                    ),
                ]
            ),
            "Smooth shading": mo.md(r"""
            The ball has 224 flat triangles, yet each corner stores the normal of the *true* round ball. In every cell:

            $$n = w_A n_A + w_B n_B + w_C n_C, \quad \text{then stretch it back to length 1}$$

            Neighbours share the normals along their common edge, so the light has no jump there. House corners must *not* share: each wall stores its own normal, or the house would look inflated.
            """),
            "The C++": mo.md(
                "Corners carry their weights through clipping and projection. Here they are blended, in every cell:\n\n"
                + cpp_part(STUDIO, "void fill(const Spot& a")
            ),
            "Colour in a terminal": mo.md("""
            The text `ESC[38;2;255;80;0m` switches a terminal to red 255, green 80, blue 0, until the next such code.

            | One picture of 100 × 36 letters | Bytes |
            | :--- | ---: |
            | letters only | 3,636 |
            | a colour code before every letter | about 25,500 |
            | a code only when the colour changes | 7,705 |

            Colour makes the text longer, and the terminal has to read all of it: skipping repeated codes is the cheapest speed-up here.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. Shadows

    Section 4 only asks whether a surface *faces* the sun, not whether something stands in between. "Is something in front?" is section 3's question, so give the **sun its own depth buffer**. **Drag the sun and the blue point**, then set the margin to 0.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(SunMapSide()),
            mo.callout(
                mo.md(
                    "**In shadow = the sun can't see it.** Draw the scene once from the sun and keep only the heights. A point is dark if the map holds something higher. The strip under the ground shows light and shadow."
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("The same in the garden. **Turn the sun**, then spoil the margin and the map size."),
            mo.ui.anywidget(Studio(mode="shadow")),
        ]
    )
    return


@app.cell(hide_code=True)
def _(STUDIO):
    mo.ui.tabs(
        {
            "How much margin": proof(
                [
                    (r"\text{stored: height at the middle}", "but a point can lie anywhere in the map's cell, of width w"),
                    (r"\text{at most } \frac{w}{2} \text{ away}", "from the middle, sideways"),
                    (r"\text{height changes by } \frac{w}{2}\tan\theta", "on ground tilted by θ from the sun"),
                    (r"\text{margin} \ge \frac{w}{2}\tan\theta", "then no flat ground shades itself"),
                ]
            ),
            "Map or ray": mo.md("""
            | | The sun's map | A ray to the sun |
            | :--- | :--- | :--- |
            | question | is the stored height larger? | does the ray hit anything? |
            | cost | draw the scene once more, then one look-up per cell | one search per cell |
            | errors | blocky edges, stripes, gaps | none of these |
            | measured, 100 × 36 letters | no measurable extra time per picture, after 0.5 ms to make the map | 0.15 ms becomes 0.54 ms |

            The two disagree in 0.75% of the cells here (60 random views, a 512 × 512 map), at the edges of shadows. The map only has to be made again when the sun or an object moves.
            """),
            "The C++": mo.md(cpp_part(STUDIO, "bool hides(", "Vec3 look(Vec3 p) const")),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. Trace rays

    A ray to the sun answers "what is in the way?" exactly. Ask the same from the eye, and we don't need to fill triangles at all. **Drag the violet cell** and follow its ray.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(RayPath()),
            mo.callout(
                mo.md(
                    "**One tool for everything:** *what does this ray hit first?* From the eye it finds the surface, towards the sun it finds shadows, and bounced off a mirror it finds the reflection."
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "The garden again, now with one ray per letter. **Compare with filling**, take the mirror away, and switch the boxes off."
            ),
            mo.ui.anywidget(Studio(mode="rays")),
        ]
    )
    return


@app.cell(hide_code=True)
def _(STUDIO):
    mo.ui.tabs(
        {
            "The same loops, swapped": mo.md("""
            ```cpp
            // Filling: whose cells are these?            // Ray tracing: what does this cell see?
            for (triangle : triangles)                    for (cell : screen)
                for (cell : cells_inside(triangle))           for (triangle : triangles)
                    keep_if_nearer(cell, triangle);               keep_if_nearer(cell, triangle);
            ```

            Both end with the same three facts per cell: *which triangle, how far, which weights*. So one function computes colour and light for both, and they draw the same picture.

            **What becomes unnecessary:** near clipping (a ray only looks forward), the depth buffer (each ray keeps its own nearest hit) and the sun's map.
            """),
            "Where a ray hits": proof(
                [
                    (r"p = o + t\,d", "a ray: start at o, walk t steps along d"),
                    (r"n \cdot (p - A) = 0", "p lies in the triangle's plane: at a right angle to the normal"),
                    (r"n \cdot (o - A) + t\, n \cdot d = 0", "put the ray in"),
                    (r"t = -\frac{n \cdot (o - A)}{n \cdot d}", "solve for t. Then section 2's three weights: inside?"),
                ]
            ),
            "Mirrors": proof(
                [
                    (r"d = d_n + d_f", "split the ray: one part along the normal, one along the mirror's surface"),
                    (r"d_n = (d \cdot n)\, n", "the dot product measures the part along n"),
                    (r"r = -d_n + d_f", "a mirror turns only that part around"),
                    (r"r = d - 2 (d \cdot n)\, n", "put d_f = d − d_n in"),
                ]
            ),
            "Boxes in boxes": mo.md(
                "Trying all triangles for every ray is section 5's mistake again. Put the triangles in a box, halve them into two smaller boxes, and so on: a ray that misses a box skips all of its contents. This is called a *bounding volume hierarchy*.\n\n"
                + cpp_part(STUDIO, "Hit trace(")
            ),
            "Ray test": mo.md(cpp_part(STUDIO, "inline bool meet(")),
            "Colour and light": mo.md(
                "Filling and ray tracing both end here. A mirror calls the function again for what it sees.\n\n"
                + cpp_part(STUDIO, "Look look(")
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    _race = pd.DataFrame(
        [
            {"triangles": n, "method": m, "µs": t}
            for n, fill, rays in [
                (252, 116.8, 958.7),
                (1008, 202.7, 1290.3),
                (4032, 326.5, 1340.2),
                (16128, 958.4, 1449.6),
                (64512, 3888.3, 1714.9),
                (258048, 14688.6, 2291.5),
            ]
            for m, t in (("fill triangles", fill), ("trace rays", rays))
        ]
    )
    _lines = alt.Chart(_race).encode(
        x=alt.X(
            "triangles:Q",
            scale=alt.Scale(type="log", domain=[200, 1200000]),
            axis=alt.Axis(values=[1000, 10000, 100000], format=","),
            title="triangles in the scene",
        ),
        y=alt.Y(
            "µs:Q",
            scale=alt.Scale(type="log", domain=[100, 20000]),
            axis=alt.Axis(values=[100, 1000, 10000], format=","),
            title="time per picture (µs)",
        ),
        color=alt.Color(
            "method:N",
            scale=alt.Scale(domain=["fill triangles", "trace rays"], range=[BLUE, VIOLET]),
            legend=alt.Legend(title=None, orient="top"),
        ),
        tooltip=["method", alt.Tooltip("triangles:Q", format=","), alt.Tooltip("µs:Q", format=",.0f")],
    )
    mo.vstack(
        [
            mo.md(
                "### Which one is faster?\nThe same garden in 100 × 36 letters, its triangles split into more and more pieces. No shadows or mirrors."
            ),
            (_lines.mark_line(strokeWidth=2) + _lines.mark_point(filled=True, size=60, opacity=1)).properties(
                width=520, height=240
            ),
            mo.md("""
            **Filling** touches every triangle, so 1,000 times the triangles cost over 100 times as much. **Rays** only open a few more boxes: about twice as much. With 252 triangles filling is 8 times faster; with 258,048 it is 6 times slower.

            *Measured in C++ as in section 5, one thread. This filler looks at every triangle in every picture; large engines skip whole objects first. Making the tree is not included.*
            """),
            mo.callout(
                mo.md(
                    "**Letters favour rays:** 3,600 letters need 3,600 rays from the eye, a full HD screen 2 million. That is why games fill triangles first and add rays only for some shadows and mirrors, on special hardware."
                ),
                kind="success",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(CPP, DEMO, SCENE, STUDIO):
    mo.vstack(
        [
            mo.md(
                "### Take it home\n- `ascii3d.hpp` is sections 1 to 5 in one header, with no dependencies. `demo.cpp` spins the house, or a donut, in your terminal.\n- `studio.hpp` adds sections 6 to 8 on top. `studio.cpp` is the garden scene, in colour."
            ),
            mo.md(
                "```\ng++ -std=c++20 -O3 -march=native demo.cpp -o demo\n./demo            # the house\n./demo donut\n\ng++ -std=c++20 -O3 -march=native studio.cpp -o studio\n./studio          # fill triangles\n./studio trace    # trace rays\n```"
            ),
            mo.hstack(
                [
                    mo.download(CPP.encode(), filename="ascii3d.hpp", label="Download ascii3d.hpp"),
                    mo.download(DEMO.encode(), filename="demo.cpp", label="Download demo.cpp"),
                    mo.download(STUDIO.encode(), filename="studio.hpp", label="Download studio.hpp"),
                    mo.download(SCENE.encode(), filename="studio.cpp", label="Download studio.cpp"),
                ],
                justify="start",
            ),
            mo.accordion(
                {
                    "Read all of ascii3d.hpp": mo.md(f"```cpp\n{CPP}\n```"),
                    "Read demo.cpp": mo.md(f"```cpp\n{DEMO}\n```"),
                    "Read all of studio.hpp": mo.md(f"```cpp\n{STUDIO}\n```"),
                    "Read studio.cpp": mo.md(f"```cpp\n{SCENE}\n```"),
                }
            ),
            mo.md(
                "Keep the four files in one folder. The demos use control codes for the cursor and 24-bit colours, which most modern terminals understand."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    reader_code = mo.ui.code_editor(
        value=dedent("""\
        def edge(a, b, x, y):
            return (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])


        def depth_at(a, b, c, x, y):
            # a, b, c are corners: (column, row, 1/z)
            # Return 1/z at the point (x, y), or None if it is outside.
            area = edge(a, b, c[0], c[1])
            return None                     # fix: three edge values, then blend
        """),
        language="python",
    )
    mo.vstack(
        [
            mo.md(
                "## Your turn\n\nWrite the heart of the engine: is the cell inside, and how near is the triangle there? Click outside the box to test it."
            ),
            reader_code,
        ]
    )
    return (reader_code,)


@app.cell(hide_code=True)
def _(reader_code):
    _a, _b, _c = (0.0, 6.0, 0.5), (0.0, 0.0, 0.2), (6.0, 6.0, 0.8)
    _cases = [
        ("the corner A gives A's own value", (_a, _b, _c, 0.0, 6.0), 0.5),
        ("halfway between B and C: halfway between their values", (_a, _b, _c, 3.0, 3.0), 0.5),
        ("a cell in the middle", (_a, _b, _c, 1.0, 4.0), 0.45),
        ("a cell outside gives None", (_a, _b, _c, 5.0, 1.0), None),
    ]
    try:
        _got = run_reader_code(reader_code.value, "depth_at", [args for _, args, _ in _cases])
        _ok = [
            g is None if want is None else isinstance(g, int | float) and math.isclose(g, want, abs_tol=1e-6)
            for g, (_, _, want) in zip(_got, _cases, strict=True)
        ]
        _out = mo.callout(
            mo.md(
                (
                    "**All right.** Two loops around this, and you can draw any solid object.\n\n"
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
            "Hint": mo.md(
                "The weight of corner a is `edge(b, c, x, y) / area`: always the edge *opposite* the corner. If one of the three edge values is negative, the point is outside."
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(
                OrderingWidget(
                    question="Put the engine's work for one triangle in order",
                    items=[
                        "Turn its points and push them away from the eye",
                        "Skip it if we see its back",
                        "Cut off what is behind the eye",
                        "Divide by depth",
                        "Find the cells inside",
                        "Keep the nearest in each cell",
                    ],
                )
            ),
            mo.ui.anywidget(
                MatchingWidget(
                    question="Which part is missing?",
                    left=[
                        "Near and far things have the same size",
                        "The chimney shines through the roof",
                        "The house is squeezed to half its width",
                        "Ghosts appear when you walk into the house",
                        "Nothing changes, but it takes twice as long",
                    ],
                    right=[
                        "dividing by depth",
                        "the depth buffer",
                        "the shape of a letter",
                        "near clipping",
                        "skipping back faces",
                    ],
                    correct_matches={0: 0, 1: 1, 2: 2, 3: 3, 4: 4},
                )
            ),
            mo.ui.anywidget(
                MatchingWidget(
                    question="Which idea does the job in sections 6 to 8?",
                    left=[
                        "A ball of flat pieces looks round",
                        "Squares on the lawn stay square",
                        "Stripes on sunny ground disappear",
                        "The house shows up in the ball",
                        "250,000 triangles, but only a few tests per ray",
                    ],
                    right=[
                        "blending the normals",
                        "blending 1/z along with the weights",
                        "a margin for the sun's map",
                        "a ray that bounces on",
                        "boxes in boxes",
                    ],
                    correct_matches={0: 0, 1: 1, 2: 2, 3: 3, 4: 4},
                )
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Sources and limits": mo.md("""
            - The edge test: [Pineda (1988), *A parallel algorithm for polygon rasterization*](https://doi.org/10.1145/54852.378457).
            - Clipping: [Sutherland and Hodgman (1974)](https://doi.org/10.1145/360767.360802). The depth buffer goes back to Ed Catmull's thesis (1974).
            - Smooth shading: [Phong (1975)](https://doi.org/10.1145/360825.360839). The sun's map: [Williams (1978)](https://doi.org/10.1145/965139.807402).
            - Ray tracing with mirrors: [Whitted (1980)](https://doi.org/10.1145/358876.358882). The ray test: [Möller and Trumbore (1997)](https://doi.org/10.1080/10867651.1997.10487468).
            - To go on: [tinyrenderer](https://github.com/ssloy/tinyrenderer), a larger software engine in C++ that writes images.

            **Checks.** The C++ engine was compared with a separate program that shoots a ray through every cell: 400 random scenes, 787,000 cells, no difference. The pictures on this page come from
            a JavaScript copy, compared with the C++ engine on 300 scenes: no difference. In `studio.hpp`, filling and ray tracing check each other: over 60 views, 1 of 80,000 cells differs, at an edge. Its
            JavaScript copy matches on 40 views.

            **Limits.** Only the near side is clipped; what lies outside the picture is skipped cell by cell. Transparency, shiny spots, soft shadows and light that
            bounces between dull surfaces (path tracing) are left out. The lights and colours are chosen to look good, not measured. Letter shapes are ignored: some programs pick a letter that *looks* like the edge in its cell.
            """)
        }
    )
    return


if __name__ == "__main__":
    app.run()
