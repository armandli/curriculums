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
# summary = "Turn 26 triangles into a house made of characters: every step of a 3D engine, why it's needed, and a fast C++ version."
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
    mo.mermaid("""
    graph LR
        A["1. Flatten<br/>the world"] -->|"corners have landed,<br/>now the space between"| B["2. Fill<br/>triangles"]
        B -->|"two triangles<br/>want one cell"| C["3. Who is<br/>in front?"]
        C -->|"the winner<br/>needs a letter"| D["4. Light<br/>to letters"]
        D -->|"it works: now<br/>count the waste"| E["5. Make<br/>it fast"]
    """)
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
            One sun, dull surfaces and one letter per triangle. The constant 0.1 stands for light that bounces around the scene. Shadows, mirrors and shiny spots are missing: they need to know about *other*
            surfaces or the direction to the eye. The sun is fixed to the camera, so the house changes its letters as it turns.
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
            mo.md("### What do letters make simpler?"),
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
            | textures (pictures on surfaces) | blend, filter, correct for depth | **gone**: a cell is too coarse to show them |
            | smooth edges | several samples per pixel | **gone** here |
            | transparency, shadows, reflections | extra passes over the scene | **gone** here |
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
    return CPP, DEMO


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
def _(CPP, DEMO):
    mo.vstack(
        [
            mo.md(
                "### Take it home\n`ascii3d.hpp` is the whole engine in one header, with no dependencies. `demo.cpp` spins the house, or a donut, in your terminal."
            ),
            mo.md("```\ng++ -std=c++20 -O3 -march=native demo.cpp -o demo\n./demo            # the house\n./demo donut\n```"),
            mo.hstack(
                [
                    mo.download(CPP.encode(), filename="ascii3d.hpp", label="Download ascii3d.hpp"),
                    mo.download(DEMO.encode(), filename="demo.cpp", label="Download demo.cpp"),
                ],
                justify="start",
            ),
            mo.accordion(
                {"Read all of ascii3d.hpp": mo.md(f"```cpp\n{CPP}\n```"), "Read demo.cpp": mo.md(f"```cpp\n{DEMO}\n```")}
            ),
            mo.md("The demo moves the cursor with control codes that Linux, macOS and Windows Terminal understand."),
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
            - To go on: [tinyrenderer](https://github.com/ssloy/tinyrenderer), a larger software engine in C++ that writes images.

            **Checks.** The C++ engine was compared with a separate program that shoots a ray through every cell: 400 random scenes, 787,000 cells, no difference. The pictures on this page come from
            a JavaScript copy, compared with the C++ engine on 300 scenes: no difference.

            **Limits.** Only the near side is clipped; what lies outside the picture is skipped cell by cell. Colour, textures, shadows and smooth shading are left out, and so is ray tracing, which
            starts from the cells instead of the triangles. Letter shapes are ignored: some programs pick a letter that *looks* like the edge in its cell.
            """)
        }
    )
    return


if __name__ == "__main__":
    app.run()
