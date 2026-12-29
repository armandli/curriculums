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
# title = "Automatic differentiation, and a fast C++ library for it"
# summary = "Teach a robot arm to reach by following slopes, forward and backward, then make the machinery fast and hard to misuse."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Automatic differentiation, and a fast C++ library for it")

with app.setup:
    import math
    import sys
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = forward, orange = backward, violet = a route,
    # pink = the target, green = right slopes, red = wrong, grey = the plain program.
    BLUE, ORANGE, VIOLET, PINK, GREEN, RED, GREY = (
        "#257de0", "#e8650a", "#8b5cf6", "#d6409f", "#0f9d76", "#e5383b", "#8a8f98",
    )  # fmt: skip

    # Fastest of several runs, in nanoseconds, for one value and all slopes. AMD EPYC 7601, GCC 15.2, -O3.
    TIMES = {
        "arm2": {
            "value": 39.3,
            "hand": 68.1,
            "differ": 105.5,
            "dual1": 130.0,
            "dual8": 119.0,
            "naive": 7709.0,
            "flat": 561.1,
            "reuse": 422.8,
            "express": 226.7,
            "replay0": 598.9,
            "replay": 218.5,
            "replay8": 77.0,
            "compile": 267600000.0,
            "native": 45.0,
        },
        "arm10": {
            "value": 176.7,
            "hand": 228.1,
            "differ": 1973.0,
            "dual1": 1982.0,
            "dual8": 616.0,
            "naive": 32430.0,
            "flat": 1664.0,
            "reuse": 1518.0,
            "express": 900.8,
            "replay0": 1640.0,
            "replay": 677.9,
            "replay8": 326.9,
            "compile": 289800000.0,
            "native": 189.9,
        },
        "arm100": {
            "value": 1781.0,
            "hand": 2113.0,
            "differ": 180000.0,
            "dual1": 198300.0,
            "dual8": 33710.0,
            "naive": 267700.0,
            "flat": 13830.0,
            "reuse": 13350.0,
            "express": 8588.0,
            "replay0": 12840.0,
            "replay": 5792.0,
            "replay8": 3170.0,
            "compile": 492600000.0,
            "native": 2076.0,
        },
        "valley100": {
            "value": 107.7,
            "hand": 231.5,
            "differ": 10880.0,
            "dual1": 18620.0,
            "dual8": 12210.0,
            "naive": 429500.0,
            "flat": 16890.0,
            "reuse": 16050.0,
            "express": 3964.0,
            "replay0": 22590.0,
            "replay": 6738.0,
            "replay8": 1888.0,
            "compile": 1097000000.0,
            "native": 544.0,
        },
        "arm1000": {
            "value": 17730.0,
            "hand": 20650.0,
            "differ": 17880000.0,
            "dual1": 19480000.0,
            "dual8": 3229000.0,
            "naive": 2566000.0,
            "flat": 136200.0,
            "reuse": 130400.0,
            "express": 83880.0,
            "replay0": 127900.0,
            "replay": 63390.0,
            "replay8": 42410.0,
            "compile": 8036000000.0,
            "native": 21260.0,
        },
    }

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
    const C = { grey: "#8a8f98", ahead: "#257de0", back: "#e8650a", route: "#8b5cf6", goal: "#d6409f", good: "#0f9d76", bad: "#e5383b", ink: "#59606b" };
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

    CORE = r"""
    // The arm: two rods of length 1. `a` turns the first joint, `b` the second.
    const UP = 1, FLOOR = 10;
    // One run of the program: every step with its value and its slope to each input.
    const program = (a, b, tx, ty) => {
      const list = [], put = (id, text, col, row, value, from = []) => { list.push({ id, text, col, row, value, from }); return value; };
      put("a", "a", 0, 1, a); put("b", "b", 0, 4, b);
      const s = put("s", "a + b", 1, 4, a + b, [["a", 1], ["b", 1]]);
      const c1 = put("c1", "cos a", 2, 0, Math.cos(a), [["a", -Math.sin(a)]]);
      const c2 = put("c2", "cos(a+b)", 2, 2, Math.cos(s), [["s", -Math.sin(s)]]);
      const s1 = put("s1", "sin a", 2, 3, Math.sin(a), [["a", Math.cos(a)]]);
      const s2 = put("s2", "sin(a+b)", 2, 5, Math.sin(s), [["s", Math.cos(s)]]);
      const x = put("x", "x − target", 3, 1, c1 + c2 - tx, [["c1", 1], ["c2", 1]]);
      const y = put("y", "y − target", 3, 4, s1 + s2 - ty, [["s1", 1], ["s2", 1]]);
      const xx = put("xx", "square", 4, 1, x * x, [["x", 2 * x]]);
      const yy = put("yy", "square", 4, 4, y * y, [["y", 2 * y]]);
      put("miss", "miss", 5, 2.5, xx + yy, [["xx", 1], ["yy", 1]]);
      return list;
    };
    const forward = (list, seed) => {
      const dot = {}; list.forEach(n => { dot[n.id] = n.from.length ? n.from.reduce((t, [p, d]) => t + d * dot[p], 0) : +(n.id === seed); }); return dot;
    };
    const backward = list => {
      const bar = Object.fromEntries(list.map(n => [n.id, 0])); bar.miss = 1;
      [...list].reverse().forEach(n => n.from.forEach(([p, d]) => { bar[p] += bar[n.id] * d; })); return bar;
    };
    const routes = (list, start) => {
      const out = [], walk = (id, trail) => { if (id === "miss") return out.push(trail); list.forEach(n => n.from.forEach(([p, d]) => { if (p === id) walk(n.id, [...trail, [p, n.id, d]]); })); };
      walk(start, []); return out;
    };
    const num = (v, k = 2) => (Math.abs(v) < 0.5 * 10 ** -k ? 0 : v).toFixed(k).replace("-", "−");
    const box = (name, ...kids) => { const d = document.createElement("div"); d.className = name; d.append(...kids); return d; };
    const html = (name, text) => { const d = box(name); d.innerHTML = text; return d; };
    const choices = (bar, names, pick) => names.map(k => { const b = button(k, () => pick(k)); bar.append(b); return b; });
    const light = (list, on) => list.forEach(b => b.setAttribute("aria-pressed", b.textContent === on));
    // The picture of the arm. Drag either joint or the target; turns show which way a joint should move.
    const armView = (state, changed, { floor = false, height = 250 } = {}) => {
      const Z = 52, X0 = 118, Y0 = floor ? 128 : 150, svg = make("svg", { viewBox: `0 0 250 ${height}`, class: "arm" }), back = make("g"), front = make("g"); svg.append(back);
      const grip = (label, fill, r, move, keys) => { const c = make("circle", { r, class: "handle", fill, tabindex: 0, role: "slider", "aria-label": label }); follow(svg, c, (x, y) => { move((x - X0) / Z, (Y0 - y) / Z); changed(); }); arrows(c, (p, q) => { keys(p, q); changed(); }); front.append(c); return c; };
      const near = v => Math.atan2(Math.sin(v), Math.cos(v));
      const goal = grip("target", C.goal, 9, (x, y) => { state.tx = clamp(x, -2.1, 2.3); state.ty = clamp(y, floor ? -1.6 : -1.7, 2.1); }, (p, q) => { state.tx += p / 20; state.ty += q / 20; });
      const elbow = grip("joint 2: drag to turn joint 1", C.grey, 8, (x, y) => { state.a = near(Math.atan2(y, x)); }, (p, q) => { state.a = near(state.a + (p + q) / 20); });
      const hand = grip("hand: drag to turn joint 2", C.ink, 9, (x, y) => { state.b = near(Math.atan2(y - Math.sin(state.a), x - Math.cos(state.a)) - state.a); }, (p, q) => { state.b = near(state.b + (p + q) / 20); });
      svg.append(front);
      const turn = (x, y, v, color) => { // a curved arrow around a joint, longer for a bigger slope
        const t = clamp(Math.abs(v) * 0.5, 0, 2.6), g = make("g"); if (t < 0.06) return g; const r = 21, dir = v > 0 ? 1 : -1, p = k => [x + r * Math.cos(k), y - r * Math.sin(k)], e = 0.6 + dir * t, [ax, ay] = p(0.6), [bx, by] = p(e), h = e + dir * Math.PI / 2;
        g.append(make("path", { d: `M${ax} ${ay}A${r} ${r} 0 ${t > Math.PI ? 1 : 0} ${dir > 0 ? 0 : 1} ${bx} ${by}`, fill: "none", stroke: color, "stroke-width": 3 }), make("polygon", { points: [[bx + 8 * Math.cos(h), by - 8 * Math.sin(h)], [bx + 5 * Math.cos(h + 2.2), by - 5 * Math.sin(h + 2.2)], [bx + 5 * Math.cos(h - 2.2), by - 5 * Math.sin(h - 2.2)]].map(q => q.join()).join(" "), fill: color })); return g;
      };
      const draw = (slopes = [0, 0], color = C.good, ghost) => {
        const { a, b, tx, ty } = state, ex = Math.cos(a), ey = Math.sin(a), hx = ex + Math.cos(a + b), hy = ey + Math.sin(a + b), P = (x, y) => [X0 + Z * x, Y0 - Z * y], [e1, e2] = P(ex, ey), [h1, h2] = P(hx, hy), [g1, g2] = P(tx, ty);
        back.replaceChildren(); if (floor) back.append(make("rect", { x: 0, y: Y0, width: 250, height: height - Y0, fill: C.bad, "fill-opacity": 0.1 }), make("line", { x1: 0, x2: 250, y1: Y0, y2: Y0, stroke: C.bad, "stroke-opacity": 0.6 }), make("text", { x: 6, y: height - 8 }, "below the floor"));
        back.append(make("line", { x1: h1, y1: h2, x2: g1, y2: g2, stroke: C.goal, "stroke-width": 2, "stroke-dasharray": "4 4" }));
        [[X0, Y0, e1, e2], [e1, e2, h1, h2]].forEach(([p, q, r, s]) => back.append(make("line", { x1: p, y1: q, x2: r, y2: s, class: "rod" })));
        back.append(make("circle", { cx: X0, cy: Y0, r: 7, fill: C.grey }));
        if (ghost) back.append(turn(X0, Y0, -ghost[0], "#8a8f9877"), turn(e1, e2, -ghost[1], "#8a8f9877"));
        back.append(turn(X0, Y0, -slopes[0], color), turn(e1, e2, -slopes[1], color));
        back.append(make("text", { x: X0 - 12, y: Y0 + 20, "text-anchor": "end" }, "a"), make("text", { x: e1 - 11, y: e2 - 11, "text-anchor": "end" }, "b"));
        [[elbow, e1, e2], [hand, h1, h2], [goal, g1, g2]].forEach(([c, x, y]) => { c.setAttribute("cx", clamp(x, 6, 244)); c.setAttribute("cy", clamp(y, 6, height - 6)); });
        elbow.setAttribute("aria-valuenow", num(a)); hand.setAttribute("aria-valuenow", num(b)); goal.setAttribute("aria-valuetext", `${num(tx)}, ${num(ty)}`);
      };
      return { svg, draw };
    };
    // The graph of steps. mark(node) and wire(from, to) say how each part looks.
    const graphView = () => {
      const svg = make("svg", { viewBox: "-3 0 598 300", class: "steps" }), at = n => [36 + n.col * 104, 36 + n.row * 46];
      const draw = (list, mark, wire) => {
        svg.replaceChildren(); const labels = [], where = Object.fromEntries(list.map(n => [n.id, at(n)]));
        list.forEach(n => n.from.forEach(([p, d]) => { const [x1, y1] = where[p], [x2, y2] = where[n.id], w = wire(p, n.id, d), X1 = x1 + 36, X2 = x2 - 36; svg.append(make("path", { d: `M${X1} ${y1}C${X1 + 18} ${y1} ${X2 - 18} ${y2} ${X2} ${y2}`, fill: "none", stroke: w.color, "stroke-width": w.width, "stroke-opacity": w.fade ?? 1 }));
          if (w.text) labels.push(make("text", { x: (X1 + X2) / 2, y: (y1 + y2) / 2 - 5, "text-anchor": "middle", class: "slope", style: `fill:${w.color}` }, w.text)); }));
        list.forEach(n => { const [x, y] = where[n.id], m = mark(n); svg.append(make("rect", { x: x - 36, y: y - 18, width: 72, height: 36, rx: 7, class: "node", stroke: m.color, "stroke-width": m.width, "stroke-opacity": m.fade ?? 1 }), make("text", { x, y: y - 4, "text-anchor": "middle" }, n.text), make("text", { x, y: y + 12, "text-anchor": "middle", class: "val", style: m.ink ? `fill:${m.ink}` : "" }, m.text ?? num(n.value))); }); svg.append(...labels);
      };
      return { svg, draw };
    };
    const VIEWS = {
      // Section 1: every route from a joint to the miss.
      routes({ el, model }) {
        const S = { ...model.get("pose") }; let start = "a", pick = -1;
        const bar = box("bar"), bar2 = box("bar"), say = html("say", ""), arm = armView(S, () => { draw(); share(); }), graph = graphView();
        const share = () => { model.set("pose", { ...S }); model.save_changes(); };
        const from = choices(bar, ["Joint 1 (a)", "Joint 2 (b)"], k => { start = k[6] === "1" ? "a" : "b"; pick = -1; draw(); });
        el.append(bar, box("pair", arm.svg, graph.svg), bar2, say);
        const draw = () => {
          light(from, start === "a" ? "Joint 1 (a)" : "Joint 2 (b)"); const list = program(S.a, S.b, S.tx, S.ty), all = routes(list, start), bars = backward(list);
          bar2.replaceChildren(); const buttons = choices(bar2, ["All routes", ...all.map((_, i) => `Route ${i + 1}`)], k => { pick = k === "All routes" ? -1 : +k.slice(6) - 1; draw(); }); light(buttons, pick < 0 ? "All routes" : `Route ${pick + 1}`);
          const show = pick < 0 ? all : [all[pick]], on = new Set(show.flat().map(([p, q]) => p + ">" + q)), seen = new Set(show.flat().flatMap(([p, q]) => [p, q])), product = r => r.reduce((t, [, , d]) => t * d, 1);
          graph.draw(list, n => ({ color: seen.has(n.id) ? C.route : C.grey, width: seen.has(n.id) ? 2.5 : 1, fade: seen.has(n.id) ? 1 : 0.5 }), (p, q, d) => on.has(p + ">" + q) ? { color: C.route, width: 3, text: num(d) } : { color: C.grey, width: 1, fade: 0.5 });
          arm.draw([bars.a, bars.b]);
          say.innerHTML = pick < 0 ? `${all.map(r => num(product(r), 3)).join(" + ").replace(/\+ −/g, "− ")} = <b>${num(bars[start], 3)}</b>, the slope of the miss for joint ${start === "a" ? 1 : 2}. <span class="soft">Green: which way each joint should turn.</span>` : `Multiply along the route: ${all[pick].map(([, , d]) => num(d)).join(" × ")} = <b>${num(product(all[pick]), 3)}</b>`;
        };
        draw();
      },
      // Section 2: the same sum, one step at a time, in either direction.
      sweep({ el, model }) {
        const S = { ...model.get("pose") }, WAYS = ["Forward from a", "Forward from b", "Backward from the miss"]; let way = WAYS[0], t = 3; const done = {};
        const bar = box("bar"), bar2 = box("bar"), say = html("say", ""), tally = html("say soft", ""), arm = armView(S, () => { Object.keys(done).forEach(k => delete done[k]); draw(); }), graph = graphView();
        const ways = choices(bar, WAYS, k => { way = k; t = 0; draw(); });
        const move = d => { t = clamp(t + d, 0, 12); draw(); }; bar2.append(button("◀ Back", () => move(-1)), button("Step ▶", () => move(1)), button("Finish", () => { t = 12; draw(); }));
        el.append(bar, box("pair", arm.svg, graph.svg), bar2, say, tally);
        const draw = () => {
          light(ways, way); const list = program(S.a, S.b, S.tx, S.ty), back = way === WAYS[2], seed = way === WAYS[0] ? "a" : "b", tint = back ? C.back : C.ahead, order = back ? [...list].reverse() : list, reached = new Set(order.slice(0, t).map(n => n.id)), now = order[t - 1], full = back ? backward(list) : forward(list, seed);
          // Backward: a step's number keeps growing until every later step has reported.
          const part = {}; if (back) { list.forEach(n => { part[n.id] = 0; }); part.miss = 1; order.slice(0, t).forEach(n => n.from.forEach(([p, d]) => { part[p] += part[n.id] * d; })); }
          const text = n => back ? (reached.has(n.id) || part[n.id] ? num(part[n.id]) : "·") : reached.has(n.id) ? num(full[n.id]) : "·";
          graph.draw(list, n => ({ color: n === now ? tint : reached.has(n.id) ? tint : C.grey, width: n === now ? 3.5 : reached.has(n.id) ? 2 : 1, text: text(n), ink: text(n) !== "·" ? tint : "" }), (p, q, d) => { const hot = now && q === now.id, was = reached.has(q); return hot ? { color: tint, width: 3.5, text: num(d) } : { color: was ? tint : C.grey, width: was ? 2 : 1, fade: was ? 0.55 : 0.4 }; });
          if (t === 12) { done[way] = back ? [full.a, full.b] : full.miss; }
          const a = done[WAYS[2]]?.[0] ?? done[WAYS[0]], b = done[WAYS[2]]?.[1] ?? done[WAYS[1]]; arm.draw([a ?? 0, b ?? 0], C.good);
          say.innerHTML = t === 0 ? (back ? "Start at the end: the slope of the miss for itself is 1." : `Start with slope 1 for ${seed} and 0 for the other joint.`)
            : back ? (now.from.length ? `<b>${now.text}</b> has ${num(part[now.id])}. It passes that × its slope to each input, which <b>adds</b> it up.` : `Nothing left to pass on: ${num(part[now.id], 3)} is the slope for <b>${now.id}</b>.`)
            : now.from.length ? `<b>${now.text}</b>: ${now.from.map(([p, d]) => `${num(d)} × ${num(full[p])}`).join(" + ")} = ${num(full[now.id])}` : `<b>${now.id}</b> is an input.`;
          tally.textContent = `Slopes known so far: a ${a === undefined ? "?" : num(a, 3)}, b ${b === undefined ? "?" : num(b, 3)}. ` + (done[WAYS[2]] ? "One backward pass found both." : done[WAYS[0]] !== undefined && done[WAYS[1]] !== undefined ? "Forward needed two passes." : "");
        };
        draw();
      },
      // Section 3: what one run leaves in memory.
      memory({ el, model }) {
        const M = model.get("data"), KEYS = ["One flat list", "Keep the memory", "One entry per line"]; let level = 0, cheap = false;
        const bar = box("bar"), bar2 = box("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), say = html("say", "");
        const steps = choices(bar, ["Pointers", ...KEYS], k => { level = ["Pointers", ...KEYS].indexOf(k); draw(); }), kinds = choices(bar2, ["Arm: sines are slow", "Only cheap steps: + − ×"], k => { cheap = k[0] === "O"; draw(); });
        el.append(bar, svg, bar2, say);
        // One turn of the loop, as operations and as lines.
        const LINES = [["angle += turn", ["+"]], ["x += cos(angle)", ["cos", "+"]], ["y += sin(angle)", ["sin", "+"]]], OPS = [0, 1].flatMap(() => LINES.flatMap(([, o], l) => o.map(k => [k, l]))), HUE = ["#a3841a", "#0d9488", "#64748b"];
        const draw = () => {
          light(steps, ["Pointers", ...KEYS][level]); light(kinds, cheap ? "Only cheap steps: + − ×" : "Arm: sines are slow"); svg.replaceChildren(); const put = (...x) => svg.append(...x);
          LINES.forEach(([text], l) => put(make("rect", { x: 4, y: 26 + l * 26, width: 9, height: 17, rx: 2, fill: HUE[l] }), make("text", { x: 20, y: 39 + l * 26, class: "code" }, text))); put(make("text", { x: 4, y: 14 }, "in the loop, twice"));
          put(make("text", { x: 170, y: 14 }, level === 0 ? "memory: each operation is a node somewhere on the heap" : level < 3 ? "memory: each operation is the next entry in one list" : "memory: each line of code is one entry"));
          const spots = [[600, 40], [250, 110], [470, 60], [330, 34], [640, 118], [180, 48], [540, 112], [400, 122], [205, 128], [680, 66]];
          if (level === 0) { spots.forEach(([x, y], i) => { if (i) { const [p, q] = spots[i - 1]; put(make("line", { x1: x + 21, y1: y + 13, x2: p + 21, y2: q + 13, stroke: C.back, "stroke-width": 1.5, "stroke-dasharray": "5 3" })); } }); OPS.forEach(([k, l], i) => { const [x, y] = spots[i]; put(make("rect", { x, y, width: 44, height: 27, rx: 5, class: "node", stroke: HUE[l], "stroke-width": 2 }), make("text", { x: x + 22, y: y + 17, "text-anchor": "middle" }, k)); }); }
          else { let x = 172; const cell = level < 3 ? OPS.map(([k, l]) => [k, l, k === "+" ? 2 : 1]) : [0, 1].flatMap(() => LINES.map(([, o], l) => [o.join(" "), l, 2])); cell.forEach(([k, l, n]) => { const w = 12 + n * 18; put(make("rect", { x, y: 60, width: w - 3, height: 34, rx: 4, fill: HUE[l], "fill-opacity": 0.2, stroke: HUE[l] }), make("text", { x: x + w / 2 - 1.5, y: 81, "text-anchor": "middle" }, k)); x += w; });
            put(make("line", { x1: x - 4, x2: 180, y1: 112, y2: 112, stroke: C.back, "stroke-width": 2, "stroke-dasharray": "5 3" }), make("polygon", { points: "172,112 183,107 183,117", fill: C.back }), make("text", { x: 172, y: 130 }, "backward: read it in reverse, neighbours first")); if (level > 1) put(make("text", { x: x + 8, y: 81 }, "same place every call")); }
          // Measured times.
          const D = cheap ? M.valley : M.arm, now = [D.naive, D.flat, D.reuse, D.express][level], rows = [["Pointers", D.naive, 0], [KEYS[0], D.flat, 1], [KEYS[1], D.reuse, 2], [KEYS[2], D.express, 3], ["Slopes by hand", D.hand, -1], ["The program itself", D.value, -1]], top = D.naive, X = v => 170 + 470 * Math.log10(v / 0.05) / Math.log10(top / 0.05);
          put(make("text", { x: 4, y: 168 }, `time for one ${cheap ? "program with 100 inputs and only + − ×" : "arm with 100 joints"}, in microseconds (each grid line is 10 times more)`)); [0.1, 1, 10, 100].forEach(v => put(make("line", { x1: X(v), x2: X(v), y1: 176, y2: 326, class: "grid" })));
          rows.forEach(([k, v, l], i) => { const y = 180 + i * 24.5, on = l === level; put(make("text", { x: 162, y: y + 13, "text-anchor": "end", style: on ? "font-weight:700" : "" }, k), make("rect", { x: 170, y, width: Math.max(2, X(v) - 170), height: 17, rx: 3, fill: l < 0 ? C.grey : C.back, "fill-opacity": on ? 1 : l < 0 ? 0.45 : 0.35 }), make("text", { x: X(v) + 6, y: y + 13 }, v < 1 ? v.toFixed(2) : v < 20 ? v.toFixed(1) : v.toFixed(0))); });
          say.innerHTML = [`<b>${M.blocks} separate blocks, ${M.heap.toLocaleString("en")} bytes</b> for a two-joint arm. Nearly all the time goes into asking for memory, sorting the nodes and hopping around.`, `<b>${M.tape} bytes instead of ${M.heap.toLocaleString("en")}</b> for a two-joint arm. New entries go at the end, so no sorting is needed later.`, "The list is emptied after each call but never given back. The gain is small here, because growing lists double in size and so ask rarely.", `The compiler works out a whole line at once: only the slopes to its <b>inputs</b> are written, ${M.lines} bytes for the two-joint arm. ${cheap ? "Long, cheap lines gain most." : "The sines and cosines themselves can't be saved, so cheap programs gain more."}`][level];
        };
        draw();
      },
      // Section 4: when is a recording still valid?
      trace({ el, model }) {
        const M = model.get("data"), WAYS = ["Record every time", "Record once, trust it", "Record once, with a guard"], S = { a: 1.9, b: -1.0, tx: 1.35, ty: -0.45 }; let way = WAYS[1], first = null, kept = new Set(), calls = 0, made = 0, playing = null;
        const bar = box("bar"), bar2 = box("bar"), log = html("tape", ""), say = html("say", ""), bill = html("say soft", ""), arm = armView(S, () => { stop(); step(); }, { floor: true, height: 262 });
        const ways = choices(bar, WAYS, k => { way = k; reset(); }), stop = () => { clearInterval(playing); playing = null; go.textContent = "▶ Follow the slopes"; };
        const go = button("▶ Follow the slopes", () => { if (playing) return stop(); go.textContent = "❚❚ Stop"; let n = 0; playing = setInterval(() => { if (!el.isConnected || ++n > 130) return stop(); const g = step(); S.a -= 0.06 * g[0]; S.b -= 0.06 * g[1]; step(true); }, 60); });
        const reset = () => { stop(); Object.assign(S, { a: 1.9, b: -1.0 }); first = null; kept = new Set(); calls = made = 0; step(); };
        bar2.append(go, button("Start over", reset)); el.append(bar, box("pair", arm.svg, box("side", log, say)), bar2, bill);
        const slopes = under => { const list = program(S.a, S.b, S.tx, S.ty), bar = backward(list); if (under) { const y = Math.sin(S.a) + Math.sin(S.a + S.b), g = 2 * FLOOR * y; bar.a += g * (Math.cos(S.a) + Math.cos(S.a + S.b)); bar.b += g * Math.cos(S.a + S.b); } return [bar.a, bar.b]; };
        const step = quiet => {
          const under = Math.sin(S.a) + Math.sin(S.a + S.b) < 0, route = under ? "below" : "above", truth = slopes(under); let use = route, note; if (!quiet) calls++;
          if (way === WAYS[0]) { made = calls; note = "Recorded just now, so always right."; }
          else { const fresh = !kept.size; if (fresh) { first = route; } if (way === WAYS[1]) { kept.add(first); use = first; made = 1; note = use === route ? "The recording fits this pose." : "<b>Wrong slopes, and no warning.</b> The recording never saw this branch."; } else { const had = kept.has(route); kept.add(route); made = kept.size; note = had || fresh ? "Guard checked: this recording fits." : "<b>Guard failed</b>, so this branch was recorded too."; } }
          const g = slopes(use === "below"), bad = use !== route; light(ways, way); arm.draw(g, bad ? C.bad : C.good, bad ? truth : null);
          const card = (k, on) => `<div class="card ${on ? "on" : ""}">${way === WAYS[2] ? `<i>if ((y &lt; 0) != ${k === "below"}) refuse;</i><br>` : ""}miss = x² + y²${k === "below" ? " + 10·height²" : ""}<br>slopes = …</div>`;
          log.innerHTML = `<small>${way === WAYS[0] ? "recording for this pose, thrown away afterwards" : "compiled recordings"}</small>` + (way === WAYS[0] ? card(route, true) : [...kept].map(k => card(k, k === use)).join(""));
          say.innerHTML = `${note}<br><span class="soft">slopes used: ${num(g[0])}, ${num(g[1])}${bad ? ` · true: ${num(truth[0])}, ${num(truth[1])}` : ""}</span>`; say.classList.toggle("bad", bad);
          const each = way === WAYS[0] ? M.arm2.tape : M.arm2.native, start = way === WAYS[0] ? 0 : made * M.arm2.compile; bill.innerHTML = `${calls} call${calls === 1 ? "" : "s"} so far: ${start ? `${made} × ${(M.arm2.compile / 1e6).toFixed(0)} ms compiling + ` : ""}${calls} × ${each.toFixed(0)} ns = <b>${start ? (start / 1e6).toFixed(0) + " ms" : (calls * each / 1000).toFixed(1) + " µs"}</b>, at the speeds measured for the C++ code.`; return g;
        };
        step();
      },
    };
    function render({ model, el }) { const root = document.createElement("div"); root.className = "bd ad"; el.append(root); VIEWS[model.get("mode")]({ el: root, model }); }
    export default { render };
    """
    CSS = (
        BASE_CSS
        + """
    .ad .pair { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: flex-start; }
    .ad svg.arm { width: 250px; flex: none; }
    .ad svg.steps { flex: 1 1 420px; width: auto; min-width: 300px; }
    .ad .rod { stroke: light-dark(#59606b, #a9b0ba); stroke-width: 9; stroke-linecap: round; }
    .ad .node { fill: light-dark(#fff, #20242b); }
    .ad svg text.val { font-weight: 700; font-variant-numeric: tabular-nums; }
    .ad svg text.slope { font-size: 11px; font-weight: 700; paint-order: stroke; stroke: light-dark(#fff, #181c1a); stroke-width: 4px; }
    .ad svg text.code { font-family: ui-monospace, monospace; }
    .ad .say { min-height: 24px; margin: 6px 0; }
    .ad .say.bad { color: light-dark(#c4262a, #ff8a8c); }
    .ad .soft { color: light-dark(#59606b, #a9b0ba); }
    .ad .side { flex: 1 1 300px; }
    .ad .tape { display: flex; flex-direction: column; gap: 6px; }
    .ad .card { font: 12px ui-monospace, monospace; border: 1px solid #8a8f9866; border-radius: 6px; padding: 6px 9px; opacity: .5; }
    .ad .card.on { opacity: 1; border: 2px solid #e8650a; }
    .ad .card i { color: #0f9d76; font-style: normal; font-weight: 700; }
    """
    )


@app.class_definition(hide_code=True)
class Ad(anywidget.AnyWidget):
    """The pictures of this lesson; `mode` picks one."""

    _esm = BASE + CORE
    _css = CSS
    mode = traitlets.Unicode("routes").tag(sync=True)
    pose = traitlets.Dict({"a": 0.35, "b": 0.6, "tx": 0.4, "ty": 1.55}).tag(sync=True)
    data = traitlets.Dict().tag(sync=True)


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height))


@app.function(hide_code=True)
def run_reader_code(source, name, calls, limit=20000):
    """Run the reader's function on each set of arguments; stops endless loops."""
    scope, steps = {}, 0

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
def tidy_recording(a, b, fold, share, prune):
    """A copy of jit.hpp's recorder for the two-joint arm: returns the steps, guards and results."""
    steps, values, seen, guards = [], [], {}, []
    work = {"+": lambda p, q: p + q, "-": lambda p, q: p - q, "*": lambda p, q: p * q}
    work |= {"sin": lambda p, q: math.sin(p), "cos": lambda p, q: math.cos(p)}

    def add(step, value):
        if share and step in seen:
            return seen[step]
        seen[step] = len(steps)
        steps.append(step)
        values.append(value)
        return len(steps) - 1

    def number(c):
        return add(("number", float(c), 0), float(c))

    def known(i, c=None):
        return steps[i][0] == "number" and (c is None or steps[i][1] == c)

    def do(op, p, q=0):
        value = work[op](values[p], values[q])
        if fold:
            if known(p) and (op in ("sin", "cos") or known(q)):
                return number(value)
            if op == "+" and known(p, 0):
                return q
            if op in "+-" and known(q, 0):
                return p
            if op == "*" and known(p, 1):
                return q
            if op == "*" and known(q, 1):
                return p
            if op == "*" and (known(p, 0) or known(q, 0)):
                return number(0)
        if op in "+*" and q < p:
            p, q = q, p
        return add((op, p, q), value)

    # The program, run once on numbers that write down what happens to them.
    turns = [add(("input", 0, 0), a), add(("input", 1, 0), b)]
    angle, x, y = number(0), number(0), number(0)
    for turn in turns:
        angle = do("+", angle, turn)
        x = do("+", x, do("cos", angle))
        y = do("+", y, do("sin", angle))
    dx = do("-", x, number(1.2))
    dy = do("-", y, number(0.9))
    miss = do("+", do("*", dx, dx), do("*", dy, dy))
    zero, below = number(0), values[y] < 0
    guards.append((y, zero, below))
    if below:
        miss = do("+", miss, do("*", number(10), do("*", y, y)))

    # The backward sweep, written into the same recording.
    n = len(steps)
    nothing = number(0) if share else None
    bar = [number(0) if nothing is None else nothing] * n
    bar[miss] = number(1)
    for i in reversed(range(n)):
        op, p, q = steps[i]
        if op in ("number", "input") or known(bar[i], 0):
            continue
        if op == "+":
            bar[p] = do("+", bar[p], bar[i])
            bar[q] = do("+", bar[q], bar[i])
        elif op == "-":
            bar[p] = do("+", bar[p], bar[i])
            bar[q] = do("-", bar[q], bar[i])
        elif op == "*":
            bar[p] = do("+", bar[p], do("*", bar[i], q))
            bar[q] = do("+", bar[q], do("*", bar[i], p))
        elif op == "sin":
            bar[p] = do("+", bar[p], do("*", bar[i], do("cos", p)))
        else:
            bar[p] = do("-", bar[p], do("*", bar[i], do("sin", p)))
    results = [miss, bar[turns[0]], bar[turns[1]]]

    keep = set(range(len(steps)))
    if prune:
        keep = set(results) | {i for g in guards for i in g[:2]}
        for i in reversed(range(len(steps))):
            if i in keep and steps[i][0] not in ("number", "input"):
                keep |= set(steps[i][1:])
    name = {i: f"v{k}" for k, i in enumerate(sorted(keep))}
    lines = []
    for i in sorted(keep):
        op, p, q = steps[i]
        text = {"number": f"{p:g}", "input": f"x[{p}]"}.get(op) or (
            f"{op}({name[p]})" if op in ("sin", "cos") else f"{name[p]} {op} {name[q]}"
        )
        lines.append(f"{name[i]} = {text};")
    checks = [f"if (({name[p]} < {name[q]}) != {str(v).lower()}) return false;" for p, q, v in guards]
    return lines, checks, [f"out[{j}] = {name[i]};" for j, i in enumerate(results)], [values[i] for i in results]


@app.class_definition(hide_code=True)
class Checkpoints(anywidget.AnyWidget):
    """A long run, saved at a few places; the slider changes the size of a block."""

    _esm = (
        BASE
        + r"""
    function render({ el }) {
      const root = document.createElement("div"); root.className = "bd ad"; el.append(root); const N = 10000, SIZES = [10, 20, 50, 100, 200, 500, 1000, 5000, 10000]; let k = 7;
      const svg = make("svg", { viewBox: "0 0 740 118" }), row = document.createElement("label"), slide = document.createElement("input"), out = document.createElement("b"), say = document.createElement("div"); row.className = "bar"; say.className = "say";
      Object.assign(slide, { type: "range", min: 0, max: SIZES.length - 1, value: k }); slide.addEventListener("input", () => { k = +slide.value; draw(); }); row.append("steps per block", slide, out); root.append(row, svg, say);
      const draw = () => { const B = SIZES[k], many = N / B, X = v => 10 + 720 * v / N; out.textContent = B.toLocaleString("en"); svg.replaceChildren(make("text", { x: 10, y: 14 }, "10,000 steps, from left to right"), make("rect", { x: 10, y: 24, width: 720, height: 26, rx: 4, fill: C.grey, "fill-opacity": 0.15 }));
        svg.append(make("rect", { x: X(N - B), y: 24, width: Math.max(2, X(B) - 10), height: 26, rx: 3, fill: C.back })); const every = Math.ceil(many / 240); for (let i = 0; i < many; i += every) svg.append(make("line", { x1: X(i * B), x2: X(i * B), y1: 20, y2: 54, stroke: C.route, "stroke-width": many > 150 ? 1 : 2.5 }));
        const W = v => 720 * v / (N + 1); svg.append(make("text", { x: 10, y: 76 }, "held in memory at once"), make("rect", { x: 10, y: 84, width: W(many), height: 18, fill: C.route }), make("rect", { x: 10 + W(many), y: 84, width: W(B), height: 18, fill: C.back }));
        say.innerHTML = `<span style="color:${C.route}">■</span> ${many.toLocaleString("en")} saved state${many === 1 ? "" : "s"} + <span style="color:${C.back}">■</span> the tape of ${B.toLocaleString("en")} steps = <b>${(many + B).toLocaleString("en")}</b>${B === 100 ? ", the smallest possible" : B === N ? ": no saving at all" : ""}`; };
      draw();
    }
    export default { render };
    """
    )
    _css = CSS


@app.function(hide_code=True)
def cut(source, start, end):
    """The lines of `source` from the one containing `start` up to the one containing `end`."""
    i = source.rindex("\n", 0, source.index(start)) + 1
    j = source.rindex("\n", 0, source.index(end, source.index(start))) + 1
    return f"```cpp\n{dedent(source[i:j]).strip()}\n```"


@app.function(hide_code=True)
def between(table, joints, kind):
    """A time for any number of joints, read off the measured ones (straight lines on log scales)."""
    known = sorted(int(k[len(table) :]) for k in TIMES if k.startswith(table))
    low = max([k for k in known[:-1] if k <= joints], default=known[0])
    high = next(k for k in known if k > low)
    share = math.log(joints / low) / math.log(high / low)
    a, b = TIMES[f"{table}{low}"][kind], TIMES[f"{table}{high}"][kind]
    return a * (b / a) ** share


@app.function(hide_code=True)
def human(ns):
    """Nanoseconds in readable units."""
    for size, unit in ((1e9 * 86400, "days"), (1e9 * 3600, "h"), (1e9, "s"), (1e6, "ms"), (1e3, "µs")):
        if ns >= size:
            return f"{ns / size:,.3g} {unit}"
    return f"{ns:.3g} ns"


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Automatic differentiation, and a fast C++ library for it

    A robot arm should reach a target. Its program computes one number, the **miss**; we want to know how
    that number changes with *every* joint, exactly and fast, without doing the calculus ourselves.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. A program is<br/>small steps"] -->|"add routes without<br/>listing them"| B["2. Forward<br/>or backward"]
        B -->|"backward needs<br/>a memory"| C["3. A fast<br/>tape"]
        C -->|"why record the<br/>same run twice?"| D["4. Record or<br/>compile"]
        D -->|"hide it all<br/>behind one call"| E["5. The<br/>interface"]
    """)
    return


@app.cell(hide_code=True)
def _():
    turn_x = mo.ui.slider(-3, 3, 0.1, value=0.8, label="angle $a$ (radians)", show_value=True)
    return (turn_x,)


@app.cell(hide_code=True)
def _(turn_x):
    _a = turn_x.value
    _c, _s = math.cos(_a), math.sin(_a)
    _circle = mo.Html(
        '<svg viewBox="0 0 200 200" width="190" style="font:12px system-ui">'
        f'<circle cx="100" cy="100" r="75" fill="none" stroke="{GREY}" stroke-opacity=".6"/>'
        f'<line x1="100" y1="100" x2="{100 + 75 * _c:.1f}" y2="{100 - 75 * _s:.1f}" stroke="{GREY}" stroke-width="6" stroke-linecap="round"/>'
        f'<line x1="100" y1="100" x2="{100 + 75 * _c:.1f}" y2="100" stroke="{BLUE}" stroke-width="4"/>'
        f'<line x1="{100 + 75 * _c:.1f}" y1="100" x2="{100 + 75 * _c:.1f}" y2="{100 - 75 * _s:.1f}" stroke="{ORANGE}" stroke-width="4"/>'
        "</svg>"
    )
    mo.accordion(
        {
            "Optional refresher: slopes": mo.md(r"""
            The **slope** of $f$ at $x$, written $f'(x)$, says how much $f$ changes per tiny change of $x$: for
            $f(x) = x^2$ it is $2x$. With several inputs there is one slope for each, written
            $\frac{\partial f}{\partial a}$, with the others held still. All of them together are the **gradient**.

            To make $f$ smaller, change each input a little *against* its slope. That is how the arm learns.
            """),
            "Optional refresher: the chain rule": mo.md(r"""
            If $u$ changes 3 times as fast as $x$, and $y$ changes 2 times as fast as $u$, then $y$ changes
            $2 \times 3 = 6$ times as fast as $x$: **slopes along a chain multiply**. If $y$ depends on $x$ through two
            things at once, **the two effects add**.
            """),
            "Optional refresher: sine and cosine": mo.vstack(
                [
                    turn_x,
                    mo.hstack(
                        [
                            _circle,
                            mo.md(
                                rf"""
                                A rod of length 1, turned by $a$, ends
                                $\cos a = {_c:.2f}$ to the right (blue) and $\sin a = {_s:.2f}$ up (orange).

                                Slopes: $\sin' a = \cos a$ and $\cos' a = -\sin a$.
                                """
                            ),
                        ],
                        justify="start",
                        align="center",
                    ),
                ]
            ),
            "Optional refresher: memory and time": mo.md("""
            | A processor does this | in about |
            | :--- | :--- |
            | add or multiply two numbers | 1 ns, often less |
            | read a number it used just now, or its neighbour | 1 ns |
            | ask for a new block of memory | tens of ns |
            | read a number from somewhere far away | up to 100 ns |

            Neighbours are cheap because memory arrives in packets of usually 64 bytes: eight decimal numbers.
            """),
            "Optional refresher: the C++ used here": mo.md("""
            | C++ | Meaning |
            | :--- | :--- |
            | `template <class T>` | write it once; the compiler makes a version for each type `T` |
            | `[](const auto& x) { ... }` | a small function without a name |
            | `operator+` | what `a + b` should do for your own type |
            | `std::span<const T>` | a view of someone else's list: nothing is copied |
            | `std::vector<T>` | a list that owns its memory and can grow |
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. A program is a chain of small steps

    Every step (a sum, a product, a sine) has a slope we can look up. **Drag the arm**, then follow one route
    from a joint to the miss.
    """)
    return


@app.cell(hide_code=True)
def _():
    arm = mo.ui.anywidget(Ad(mode="routes"))
    mo.vstack([arm])
    return (arm,)


@app.cell(hide_code=True)
def _():
    nudge = mo.ui.slider(1, 16, 0.5, value=3, label="nudge: 10 to the power of minus", show_value=True)
    return (nudge,)


@app.cell(hide_code=True)
def _(arm, nudge):
    _p = arm.value["pose"]

    def _miss(a):
        x = math.cos(a) + math.cos(a + _p["b"]) - _p["tx"]
        y = math.sin(a) + math.sin(a + _p["b"]) - _p["ty"]
        return x * x + y * y

    _a = _p["a"]
    _x, _y = math.cos(_a) + math.cos(_a + _p["b"]), math.sin(_a) + math.sin(_a + _p["b"])
    _true = -2 * (_x - _p["tx"]) * _y + 2 * (_y - _p["ty"]) * _x

    def _guess(k):
        h = 10.0**-k
        return (_miss(_a + h) - _miss(_a)) / h

    _rows = [{"nudge": 10 ** -(k / 4), "error": max(abs(_guess(k / 4) - _true), 1e-17)} for k in range(4, 65)]
    _h = 10.0**-nudge.value
    _base = alt.Chart(pd.DataFrame(_rows)).encode(
        x=alt.X("nudge:Q", scale=alt.Scale(type="log"), title="size of the nudge", axis=alt.Axis(format=".0e", tickCount=8)),
        y=alt.Y("error:Q", scale=alt.Scale(type="log"), title="error of the slope", axis=alt.Axis(format=".0e", tickCount=6)),
    )
    _here = pd.DataFrame({"nudge": [_h], "error": [max(abs(_guess(nudge.value) - _true), 1e-17)]})
    _chart = _base.mark_line(color=GREY) + alt.Chart(_here).mark_point(filled=True, size=130, color=RED).encode(
        x="nudge:Q", y="error:Q"
    )
    mo.vstack(
        [
            mo.md(
                "**Why not just nudge a joint and look?** A big nudge misses the curve. A tiny one drowns in rounding: "
                "computers keep only about 16 digits."
            ),
            nudge,
            _chart.properties(height=210, width="container"),
            mo.md(f"Nudging joint 1 says **{_guess(nudge.value):.10f}**. The routes say **{_true:.10f}**."),
            mo.ui.tabs(
                {
                    "Why the routes add up": proof(
                        [
                            (r"R(v) = \sum_{\text{routes } a \to v}\ \prod_{\text{wires}} \text{slope}", "claim: this is the slope of v for a. True for v = a: one empty route, product 1"),
                            (r"w = \varphi(u, v)", "take any later step w, made from u and v, and suppose the claim holds for both"),
                            (r"\frac{\partial w}{\partial a} = \varphi_u \frac{\partial u}{\partial a} + \varphi_v \frac{\partial v}{\partial a}", "chain rule: effects along a chain multiply, two effects add"),
                            (r"= \varphi_u\, R(u) + \varphi_v\, R(v)", "the claim, for u and v"),
                            (r"= R(w)", "every route to w ends with a wire from u or from v. So the claim holds step by step, up to the miss"),
                        ],
                        height=225,
                    ),
                    "Why nudging loses digits": proof(
                        [
                            (r"f(x+h) = f(x) + h f'(x) + \tfrac{h^2}{2} f''(\xi)", "Taylor's rule, for some ξ between x and x + h"),
                            (r"\text{bend error} \le \tfrac{h}{2} M", "after subtracting f(x) and dividing by h. M is the largest |f″| nearby"),
                            (r"\text{rounding error} \le \tfrac{2 \varepsilon F}{h}", "each value of size F is stored with error at most εF, with ε ≈ 10⁻¹⁶"),
                            (r"E(h) = \tfrac{h}{2} M + \tfrac{2 \varepsilon F}{h}", "one part shrinks with h, the other grows: the V in the chart"),
                            (r"h^\star = 2 \sqrt{\varepsilon F / M}", "where E′(h) = 0"),
                            (r"E(h^\star) = 2 \sqrt{\varepsilon F M} \approx 10^{-8}", "for F and M near 1: even the best nudge loses half of the 16 digits"),
                        ],
                        height=225,
                    ),
                    "Isn't this just algebra?": mo.md(r"""
                    Algebra software writes one formula for the slope, and it can explode. Automatic differentiation never
                    writes a formula: it computes **numbers**, step by step, for the pose you are in. The result is exact
                    up to normal rounding.
                    """),
                }
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. The same sum, in two directions

    Listing routes is hopeless: after 30 steps of $y = y \cdot y$ there are $2^{30}$, a billion. But routes
    share their beginnings and their ends, so sum them **once per step**. **Step through** each direction.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Ad(mode="sweep"))
    return


@app.cell(hide_code=True)
def _(AD):
    mo.ui.tabs(
        {
            "Forward: dual numbers": mo.vstack(
                [
                    proof(
                        [
                            (r"x + \dot{x}\,\epsilon, \qquad \epsilon \cdot \epsilon = 0", "carry each number's slope along with it, marked by ε"),
                            (r"(a + \dot a \epsilon)(b + \dot b \epsilon)", "multiply two such numbers"),
                            (r"= ab + (\dot a b + a \dot b)\,\epsilon + \dot a \dot b\, \epsilon^2", "expand"),
                            (r"= ab + (\dot a b + a \dot b)\,\epsilon", "ε² = 0, and the product rule appears by itself"),
                            (r"f(a + \dot a \epsilon) = f(a) + f'(a)\, \dot a\, \epsilon", "for sin, exp and the others we define it this way: that is the chain rule"),
                        ]
                    ),
                    mo.md("In C++ that is a small type that carries `N` slopes at once:"),
                    mo.md(cut(AD, "template <class T, int N = 1>", "friend Dual operator/")),
                ]
            ),
            "Backward: why it is right": proof(
                [
                    (r"\bar v = \frac{\partial\, \text{miss}}{\partial v}", "backward asks one question of every step: how much do you matter?"),
                    (r"\bar v = 1 \quad \text{for } v = \text{miss}", "the start: the miss changes exactly as fast as itself"),
                    (r"\bar v = \sum_{w \text{ uses } v} \bar w \, \frac{\partial w}{\partial v}", "v acts on the miss only through the steps w that use it, and separate effects add"),
                    (r"\text{every } w \text{ comes after } v", "a program can only use what it already has"),
                    (r"\bar w \text{ is complete before } \bar v \text{ is read}", "so going through the program in reverse order gives every slope in one pass"),
                ]
            ),
            "Backward: why it is cheap": proof(
                [
                    (r"\text{one step} = 1 \text{ operation}", "count +, −, ×, ÷, sin, √ … as one each, all with at most 2 inputs"),
                    (r"\text{its slopes} \le 3 \text{ more}", "÷ is the worst: 1/b, and −q/b. For × they are there already"),
                    (r"\text{backward} \le 2 + 2", "for each input, one multiplication and one addition"),
                    (r"\text{total} \le 8 \times \text{the program}", "for ALL slopes, whether there are 2 inputs or a billion"),
                ]
            ),
            "Which one?": mo.md(r"""
            | | Forward | Backward |
            | :--- | :--- | :--- |
            | One pass gives | every output's slope for **one input** | one output's slope for **every input** |
            | Passes for $n$ inputs, $m$ outputs | $n$ (fewer if each pass carries several) | $m$ |
            | Memory | twice the program's | grows with the **length of the run** |
            | Good for | few inputs, or many outputs | many inputs and one result: all of machine learning |

            They combine, too: a dual number *inside* a backward pass gives slopes of slopes (`gradient_change` in the library).
            """),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    joints = mo.ui.slider(steps=[2, 5, 10, 20, 50, 100, 200, 500, 1000], value=20, label="joints", show_value=True)
    return (joints,)


@app.cell(hide_code=True)
def _(joints):
    _names = {"value": "the miss alone", "express": "backward", "dual8": "forward, 8 slopes per pass", "differ": "nudging"}
    _color = alt.Color(
        "method:N",
        scale=alt.Scale(domain=list(_names.values()), range=[GREY, ORANGE, BLUE, RED]),
        legend=alt.Legend(title=None, orient="top", labelLimit=240),
    )
    _data = pd.DataFrame(
        [
            {"joints": n, "microseconds": TIMES[f"arm{n}"][k] / 1000, "method": v}
            for k, v in _names.items()
            for n in (2, 10, 100, 1000)
        ]
    )
    _chart = (
        alt.Chart(_data)
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X("joints:Q", scale=alt.Scale(type="log")),
            y=alt.Y("microseconds:Q", scale=alt.Scale(type="log"), axis=alt.Axis(format="~g")),
            color=_color,
            tooltip=["method", "joints", alt.Tooltip("microseconds", format=".3g")],
        )
    )
    _line = alt.Chart(pd.DataFrame({"joints": [joints.value]})).mark_rule(strokeDash=[4, 4], color=GREY).encode(x="joints:Q")
    _t = {k: between("arm", joints.value, k) for k in _names}
    mo.vstack(
        [
            mo.md("**Give the arm more joints.** Forward needs more and more passes; backward always needs one."),
            joints,
            (_chart + _line).properties(height=230, width="container"),
            mo.md(
                f"{joints.value} joints: the miss alone takes {human(_t['value'])}. All slopes: backward **{human(_t['express'])}**, "
                f"forward {human(_t['dual8'])}, nudging {human(_t['differ'])}. *(Measured in C++ at 2, 10, 100 and 1,000 joints.)*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. A fast tape

    Backward has a price: it must **remember the run** to walk it in reverse. That memory is called a *tape*,
    and how you lay it out decides the speed. **Switch the improvements on** one by one.
    """)
    return


@app.cell(hide_code=True)
def _():
    _pick = {f: {k: v / 1000 for k, v in TIMES[f"{f}100"].items()} for f in ("arm", "valley")}
    mo.ui.anywidget(Ad(mode="memory", data=_pick | {"heap": 2176, "blocks": 35, "tape": 444, "lines": 252}))
    return


@app.cell(hide_code=True)
def _(AD):
    mo.ui.tabs(
        {
            "Pointers": mo.vstack(
                [
                    mo.md("The design most people write first, and a good way to learn. Each operation makes a node that knows its inputs."),
                    mo.md("""```cpp
struct Node {
    double value, bar = 0;
    std::vector<std::shared_ptr<Node>> from;
    std::function<void(Node&)> back;     // how to pass bar on
};
```"""),
                    mo.md("Going backward first has to sort the nodes. **But the program already ran in a valid order**, so write things down in that order and never sort."),
                ]
            ),
            "Write an entry": mo.vstack(
                [
                    mo.md("Three flat lists: the slopes, whose slopes they are, and where each entry ends. Room is checked **once per line of code**, not once per number."),
                    mo.md(cut(AD, "std::uint32_t record(const E& e) {", "std::uint32_t record(std::span")),
                ]
            ),
            "Go backward": mo.vstack(
                [
                    mo.md("Section 2's rule, as two loops. No function calls, no decisions about which operation it was: only slopes are left."),
                    mo.md(cut(AD, "void sweep() {", "private:")),
                ]
            ),
            "A whole line at once": mo.vstack(
                [
                    mo.md("`a * b` doesn't compute a tape entry. It returns a small **recipe** whose type describes the operation; the entry is made when the recipe is stored in a variable. The compiler unfolds it all, so nothing of it is left at run time. This is called an *expression template*."),
                    mo.md(cut(AD, "template <class L, class R>\nstruct Binary", "template <class S = double>")),
                    mo.md(cut(AD, "template <Expression A, Expression B>\nauto operator*(const A& a, const B& b)", "template <Expression A, Expression B> auto operator/")),
                ]
            ),
            "Forget on purpose": mo.vstack(
                [
                    mo.md("A run of 10,000 steps doesn't have to be remembered whole. Save a few **checkpoints**, then replay one block at a time."),
                    mo.ui.anywidget(Checkpoints()),
                    proof(
                        [
                            (r"\text{memory} = \frac{N}{B} + B", "N steps in blocks of B: one saved state per block, plus the tape of one block"),
                            (r"-\frac{N}{B^2} + 1 = 0", "the slope for B is 0 at the smallest value"),
                            (r"B = \sqrt N, \qquad \text{memory} = 2\sqrt N", "10,000 steps: 200 instead of 10,000"),
                            (r"\text{extra work} = N \text{ steps}", "every step runs once more: one extra run of the program"),
                        ]
                    ),
                ]
            ),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "More tricks, and what each one is for": mo.md("""
            | Trick | Why it helps |
            | :--- | :--- |
            | Constants get number 0 and are never recorded | no memory and no work for things without slopes |
            | 4-byte numbers instead of 8-byte pointers | more entries fit into each packet of memory |
            | Store slopes, not which operation it was | the backward loop never has to choose |
            | One tape per thread | threads never wait for each other |
            | One entry for a whole routine (`custom`) | a matrix product has a short backward rule; recording every multiplication inside would be huge |
            | Several slopes per forward pass | sines and cosines are worked out once for all of them, and the processor multiplies several at a time |

            **More isn't always better.** On this machine, 8 slopes per pass made the 100-joint arm 5.9 times faster, but a
            program with only cheap steps just 1.5 times.
            """),
            "What about machine learning libraries?": mo.md("""
            Their steps are whole arrays, not single numbers. One entry for a product of two 1,000 × 1,000 matrices stands for a
            billion multiplications, so the cost of making the entry hardly matters. A library for *small* steps, as here, lives
            or dies by it.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Record every time, or compile once?

    Each call records nearly the same tape. Why not record **once**, tidy it up, and turn it into machine
    code? Because of one `if`: a pose with the hand below the floor costs extra. **Press "Follow the slopes"** with each design.
    """)
    return


@app.cell(hide_code=True)
def _():
    _arm = TIMES["arm2"]
    mo.ui.anywidget(
        Ad(mode="trace", data={"arm2": {"tape": _arm["express"], "native": _arm["native"], "compile": _arm["compile"]}})
    )
    return


@app.cell(hide_code=True)
def _():
    fold = mo.ui.switch(label="Work out constants", value=False)
    share = mo.ui.switch(label="Do equal work once", value=False)
    prune = mo.ui.switch(label="Drop unused results", value=False)
    return fold, prune, share


@app.cell(hide_code=True)
def _(arm, fold, prune, share):
    _p = arm.value["pose"]
    _lines, _checks, _outs, _ = tidy_recording(_p["a"], _p["b"], fold.value, share.value, prune.value)
    _full = len(tidy_recording(_p["a"], _p["b"], False, False, False)[0])
    _cells = "".join(f"<div>{line}</div>" for line in _lines)
    _ends = "".join(f'<div style="color:{GREEN};font-weight:700">{line}</div>' for line in _checks) + "".join(
        f"<div>{line}</div>" for line in _outs
    )
    mo.vstack(
        [
            mo.md(
                "**What compiling buys.** A recording is a plain list of steps, with the backward pass written into it. "
                "Seeing all of it at once, we can tidy up. This is the two-joint arm in the pose of section 1:"
            ),
            mo.hstack([fold, share, prune], justify="start", gap=2),
            mo.md(f"**{len(_lines)} steps** of {_full}" + "."),
            mo.Html(
                f'<div style="columns:170px;column-gap:18px;font:11.5px/1.5 ui-monospace,monospace;border:1px solid {GREY}55;'
                f'border-radius:8px;padding:10px 12px">{_cells}{_ends}</div>'
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(JIT):
    mo.ui.tabs(
        {
            "When does compiling pay?": mo.vstack(
                [
                    proof(
                        [
                            (r"\text{tape:}\quad n \cdot t", "n calls, each taking t"),
                            (r"\text{compiled:}\quad C + n \cdot r", "compile once for C, then each call takes r"),
                            (r"C + n r < n t \;\Longleftrightarrow\; n > \frac{C}{t - r}", "if r < t. Otherwise it never pays"),
                        ]
                    ),
                    mo.md(
                        "\n".join(
                            ["| Arm with | tape, per call | compiled, per call | compiling | pays after |", "| :--- | ---: | ---: | ---: | ---: |"]
                            + [
                                f"| {n:,} joints | {human(t['express'])} | {human(t['native'])} | {human(t['compile'])} | "
                                f"{float(f'{t["compile"] / (t["express"] - t["native"]):.2g}'):,.0f} calls |"
                                for n in (2, 100, 1000)
                                for t in [TIMES[f"arm{n}"]]
                            ]
                        )
                    ),
                    mo.md("Long straight programs compile slowly: loops were unrolled into thousands of lines. Real compilers for this keep loops as loops."),
                ]
            ),
            "The guard": mo.vstack(
                [
                    mo.md("The recorder runs your function on numbers that only write down what happens. Comparing two of them must give a real yes or no, so that is the moment to note the **guard**."),
                    mo.md(cut(JIT, "bool less(std::uint32_t a, std::uint32_t b) {", "// Keeps only what")),
                ]
            ),
            "Between the two": mo.md(f"""
            You can also replay the tidy list without compiling: a loop with a `switch` over the operation. There is no wait at all, and
            replaying **8 poses at once** shares each `switch` between them.

            | 100 joints, per pose | Arm | Only cheap steps |
            | :--- | ---: | ---: |
            | tape, recorded every time | {human(TIMES["arm100"]["express"])} | {human(TIMES["valley100"]["express"])} |
            | replay, untidied | {human(TIMES["arm100"]["replay0"])} | {human(TIMES["valley100"]["replay0"])} |
            | replay, tidied | {human(TIMES["arm100"]["replay"])} | {human(TIMES["valley100"]["replay"])} |
            | replay, 8 poses at once | {human(TIMES["arm100"]["replay8"])} | {human(TIMES["valley100"]["replay8"])} |
            | compiled | {human(TIMES["arm100"]["native"])} | {human(TIMES["valley100"]["native"])} |
            """),
            "The trade-offs": mo.md("""
            | | Record every run | Record once, compile | Compile ahead of time |
            | :--- | :--- | :--- | :--- |
            | `if` and loops | anything goes | guards, or special loop functions | understood by the compiler |
            | First call | instant | slow | instant; your build is slower |
            | Later calls | pay for recording | fast | fast |
            | Sees the whole program | no | yes | yes |
            | Finding mistakes | step through your own code | you debug a copy of it | needs all source code |
            | Memory | whole run | can plan ahead what to keep | can recompute instead of storing |
            """),
            "Who chose what?": mo.md("""
            | Library | Design |
            | :--- | :--- |
            | [PyTorch](https://docs.pytorch.org/docs/stable/notes/autograd.html) | dynamic: "the graph is recreated from scratch at every iteration" |
            | [torch.compile](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_dynamo_overview.html) | records, checks guards, and compiles again when one fails |
            | [JAX's jit](https://docs.jax.dev/en/latest/jit-compilation.html) | records once per array shape; an `if` on a traced value is an error, with special functions instead |
            | [Enzyme](https://arxiv.org/abs/2010.01709) | works inside the compiler, *after* it has optimized: 4.5 times faster on average in its authors' tests than doing it before |
            | [Adept](https://doi.org/10.1145/2560359), [CoDiPack](https://arxiv.org/abs/1709.07229), [Stan Math](https://arxiv.org/abs/1509.07164) | C++ tapes, recorded every run |
            | CppAD, ADOL-C | C++ tapes that can be [replayed](https://arxiv.org/abs/1811.05031) at new points |
            """),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. An interface that is hard to misuse

    Users should meet none of this: a function goes in, slopes come out. A wrong slope looks just like a right
    one, so **the best design turns mistakes into compile errors**. Make four choices, and see what five common mistakes do.
    """)
    return


@app.cell(hide_code=True)
def _():
    owner = mo.ui.dropdown(["the user", "the library"], value="the user", label="Who holds the tape?")
    escape = mo.ui.dropdown(["yes", "no"], value="yes", label="May a taped number turn into a plain `double` by itself?")
    parts = mo.ui.dropdown(["by reference", "as copies"], value="by reference", label="How do recipes keep their inputs?")
    fixed = mo.ui.dropdown(["yes", "no"], value="yes", label="May a function change its inputs?")
    return escape, fixed, owner, parts


@app.cell(hide_code=True)
def _(escape, fixed, owner, parts):
    _silent, _build, _never = "✗ **wrong, silently**", "✓ **compile error**", "✓ **can't happen**"
    _rows = [
        (
            "Going backward twice without clearing",
            "backward(y); backward(y);",
            f"{_silent}: 12 instead of 6" if owner.value == "the user" else f"{_never}: every call starts clean, 6",
        ),
        (
            "Storing a sum in a plain number",
            "double s = 0; s += x*x;",
            f"{_silent}: 0 instead of 6" if escape.value == "yes" else f"{_build}: no match for operator+=",
        ),
        (
            "Keeping a recipe with auto",
            "auto p = sin(x*2.0)*2.0; T y = p*p;",
            "✗ **undefined**: points at things that are gone. It crashed in our test, but may also look fine"
            if parts.value == "by reference"
            else "✓ **right**, though `p` is worked into the tape twice",
        ),
        (
            "Changing an input, then asking for its slope",
            "x *= 2.0; return x*x;",
            f"{_silent}: 12 instead of 24" if fixed.value == "yes" else f"{_build}: x is const",
        ),
        ("Taking the plain value on purpose", "return x * x.v;", f"{_silent}: 3 instead of 6"),
    ]
    _bad = sum("✗" in r[2] for r in _rows)
    mo.vstack(
        [
            owner,
            escape,
            parts,
            fixed,
            mo.md(
                "| Mistake | Code, at x = 3 | What happens |\n| :--- | :--- | :--- |\n"
                + "\n".join(f"| {a} | `{b}` | {c} |" for a, b, c in _rows)
            ),
            mo.callout(
                mo.md(
                    f"**{_bad} of 5 mistakes give wrong slopes.**"
                    if _bad > 1
                    else "**Only one is left, and no design can catch it:** sometimes you *want* to ignore a slope. So make it "
                    "visible in the code, and easy to search for."
                ),
                kind="warn" if _bad > 1 else "success",
            ),
            mo.md("*All 80 combinations of design and mistake were compiled and run.*"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**The result.** One function, written once, works with every engine of this lesson:"),
            mo.ui.tabs(
                {
                    "Use it": mo.md("""```cpp
auto miss = []<class T>(std::span<const T> turns) {
    T angle = 0, x = 0, y = 0;
    for (const T& turn : turns) {
        angle += turn;
        x += cos(angle);
        y += sin(angle);
    }
    return square(x - 1.2) + square(y - 0.9);
};

auto [value, slopes] = ad::gradient(miss, {0.3, 0.5});          // backward
auto faster          = ad::Jit(miss);                           // recorded, guarded, compiled
auto bend            = ad::gradient_change(miss, {0.3, 0.5}, {1, 0});  // slopes of slopes
```"""),
                    "Add your own rule": mo.vstack(
                        [
                            mo.md(
                                "Users will know a better rule than yours: for a solver, a matrix product, a library without source code. Give them a door."
                            ),
                            mo.md("""```cpp
// One tape entry: the result, the inputs, and the slope for each input.
template <class T>
Var<T> custom(const T& value, std::span<const Var<T>> inputs, std::span<const T> slopes);
```"""),
                        ]
                    ),
                    "Design rules": mo.md("""
                    1. **Functions in, slopes out.** `gradient(f, x)` leaves nothing to seed, clear or free.
                    2. **Ordinary code.** `if`, loops and helper functions should just work. If something can't, say so when compiling.
                    3. **Never drop a slope quietly.** Leaving the tape must be written out.
                    4. **One function, every engine.** Then switching from tape to compiled is one word.
                    5. **Errors name the user's mistake**, not your templates. C++ concepts help.
                    6. **Fast by default, open underneath.** Pass a `Tape` yourself to reuse its memory; write a `custom` rule when you know better.
                    7. **Let users check.** Comparing with nudges is a poor way to get slopes, but a great test for them.
                    """),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Putting it together: choose an engine

    How many inputs, how many calls, how many different routes through the `if`s? **Move the sliders** until
    forward, the fast tape and the compiler have each won once.
    """)
    return


@app.cell(hide_code=True)
def _():
    size = mo.ui.slider(steps=[2, 3, 5, 10, 20, 50, 100, 200, 500, 1000], value=2, label="joints (inputs)", show_value=True)
    calls = mo.ui.slider(0, 9, 0.5, value=2, label="calls: 10 to the power of", show_value=True)
    ways = mo.ui.slider(1, 50, 1, value=1, label="routes through the branches", show_value=True)
    return calls, size, ways


@app.cell(hide_code=True)
def _(calls, size, ways):
    _n, _k = size.value, 10**calls.value
    _made = min(ways.value, _k)
    _total = {
        "nudging": _k * between("arm", _n, "differ"),
        "forward": _k * between("arm", _n, "dual8"),
        "backward, pointers": _k * between("arm", _n, "naive"),
        "backward, fast tape": _k * between("arm", _n, "express"),
        "recorded and compiled": _k * between("arm", _n, "native") + _made * between("arm", _n, "compile"),
    }
    _exact = {k: v for k, v in _total.items() if k != "nudging"}
    _best = min(_exact, key=_exact.get)
    _why = {
        "forward": "Few inputs: a few passes without any memory beat a tape.",
        "backward, fast tape": "Many inputs and not enough calls per route to repay a compiler.",
        "recorded and compiled": "So many calls of the same routes that compiling is long forgotten.",
        "backward, pointers": "",
    }[_best]
    _data = pd.DataFrame([{"engine": k, "seconds": v / 1e9, "label": human(v), "best": k == _best} for k, v in _total.items()])
    _low = 10 ** math.floor(math.log10(_data["seconds"].min()) - 0.5)
    _data["low"] = _low
    _bars = (
        alt.Chart(_data)
        .mark_bar(cornerRadiusEnd=4, height=20)
        .encode(
            y=alt.Y("engine:N", sort=list(_total), title=None, axis=alt.Axis(labelLimit=200)),
            x=alt.X("low:Q", scale=alt.Scale(type="log"), title="total time in seconds", axis=alt.Axis(format="~g", tickCount=6)),
            x2="seconds:Q",
            color=alt.condition("datum.best", alt.value(GREEN), alt.value(GREY)),
        )
    )
    _text = (
        alt.Chart(_data)
        .mark_text(align="left", dx=5, color=GREY)
        .encode(y=alt.Y("engine:N", sort=list(_total)), x="seconds:Q", text="label")
    )
    mo.vstack(
        [
            size,
            calls,
            ways,
            (_bars + _text).properties(height=170, width="container"),
            mo.callout(mo.md(f"**Best exact engine: {_best}.** {_why}"), kind="success"),
            mo.md(
                "*From the measurements for the arm, with the same compiler and machine as above. Other programs shift the borders.*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Your turn

    Write the backward pass. `tape[i]` lists the inputs of step `i` as pairs `(j, slope)`; an input of the
    whole program has an empty list. The last step is the result. Click outside the box to test.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def backward(tape):
            bar = [0.0] * len(tape)
            bar[-1] = 1.0
            for i in range(len(tape)):
                for j, slope in tape[i]:
                    bar[j] = bar[i] * slope
            return bar
        """).strip(),
        language="python",
        debounce=True,
    )
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _calls = [
        ([[], [(0, 3.0)], [(1, 2.0)]],),  # a chain
        ([[], [(0, 2.0)], [(0, 5.0)], [(1, 1.0), (2, 1.0)]],),  # used twice
        ([[], [(0, 6.0), (0, 6.0)]],),  # x * x, listed twice in one step
        ([[], [], [(0, 4.0)]],),  # an input nobody uses
        ([[]],),  # the result is the input itself
    ]
    _want = [[6, 2, 1], [7, 1, 1, 1], [12, 1], [4, 0, 1], [1]]
    _names = [
        "a chain: slopes multiply",
        "a step used by two others: their effects add",
        "a step used twice by one other",
        "an input that nobody uses has slope 0",
        "a program with a single step",
    ]
    try:
        _got = run_reader_code(editor.value, "backward", _calls)
        _good = [
            g is not None and len(g) == len(w) and all(abs(p - q) < 1e-9 for p, q in zip(g, w, strict=True))
            for g, w in zip(_got, _want, strict=True)
        ]
        _ok = all(_good)
        _say = (
            (
                "**All right.** This loop trains nearly every neural network."
                if _ok
                else "**Not yet.** Two things in the inner line and the loop need to change."
            )
            + "\n\n"
            + "\n".join(f"- {'✓' if g else '✗'} {t}" for g, t in zip(_good, _names, strict=True))
        )
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        _ok, _say = False, f"{type(error).__name__}: {error}"
    mo.vstack([editor, mo.callout(mo.md(_say), kind="success" if _ok else "warn")])
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Something is wrong with the library. Which idea fixes it?",
            left=[
                "One result, a million inputs, and it takes hours",
                "Most time goes into asking for memory",
                "A long simulation runs out of memory",
                "Slopes went wrong when the arm crossed the floor",
                "Slopes double when the function is called again",
            ],
            right=[
                "guards on the recording",
                "a flat tape that is reused",
                "go backward",
                "the library holds the tape",
                "checkpoints",
            ],
            correct_matches={0: 2, 1: 1, 2: 4, 3: 0, 4: 3},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    AD = r"""
// ad.hpp: a small, fast automatic differentiation library (C++20, no dependencies)
//
//   auto f = []<class T>(std::span<const T> x) { return x[0] * x[1] + sin(x[0]); };
//   auto [value, slopes] = ad::gradient(f, {1.0, 2.0});
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ad {

using std::cos, std::exp, std::log, std::sin, std::sqrt;

// ---------- 1. Forward: a number that carries its slopes in N directions ----------

template <class T, int N = 1>
struct Dual {
    T v{};
    std::array<T, N> d;

    Dual() : Dual(0.0) {}
    Dual(double value) : v(value) { d.fill(T(0)); }

    // Every rule below is "new value, slope to a, slope to b".
    Dual(const T& value, const Dual& a, const T& da) : v(value) {
        for (int i = 0; i < N; ++i) d[i] = da * a.d[i];
    }
    Dual(const T& value, const Dual& a, const T& da, const Dual& b, const T& db) : v(value) {
        for (int i = 0; i < N; ++i) d[i] = da * a.d[i] + db * b.d[i];
    }

    friend Dual operator+(const Dual& a, const Dual& b) { return Dual(a.v + b.v, a, T(1), b, T(1)); }
    friend Dual operator-(const Dual& a, const Dual& b) { return Dual(a.v - b.v, a, T(1), b, T(-1)); }
    friend Dual operator*(const Dual& a, const Dual& b) { return Dual(a.v * b.v, a, b.v, b, a.v); }
    friend Dual operator/(const Dual& a, const Dual& b) {
        const T q = a.v / b.v;
        return Dual(q, a, T(1) / b.v, b, -q / b.v);
    }
    friend Dual operator-(const Dual& a) { return Dual(-a.v, a, T(-1)); }
    friend Dual sin(const Dual& a) { return Dual(sin(a.v), a, cos(a.v)); }
    friend Dual cos(const Dual& a) { return Dual(cos(a.v), a, -sin(a.v)); }
    friend Dual exp(const Dual& a) { const T e = exp(a.v); return Dual(e, a, e); }
    friend Dual log(const Dual& a) { return Dual(log(a.v), a, T(1) / a.v); }
    friend Dual sqrt(const Dual& a) { const T r = sqrt(a.v); return Dual(r, a, T(0.5) / r); }

    Dual& operator+=(const Dual& o) { return *this = *this + o; }
    Dual& operator-=(const Dual& o) { return *this = *this - o; }
    Dual& operator*=(const Dual& o) { return *this = *this * o; }
    Dual& operator/=(const Dual& o) { return *this = *this / o; }
    friend bool operator<(const Dual& a, const Dual& b) { return a.v < b.v; }
    friend bool operator>(const Dual& a, const Dual& b) { return b < a; }
};

// ---------- 2. The tape: what a run leaves behind, in three flat lists ----------

// An array that only grows, and never spends time filling new memory with zeros.
template <class T>
class Buffer {
    std::unique_ptr<T[]> data_;
    std::size_t room_ = 0;

public:
    void reserve(std::size_t need, std::size_t used) {
        if (need <= room_) [[likely]] return;
        room_ = std::max<std::size_t>({need, 2 * room_, 1024});
        auto bigger = std::make_unique_for_overwrite<T[]>(room_);
        std::copy_n(data_.get(), used, bigger.get());
        data_ = std::move(bigger);
    }
    T* at(std::size_t i) { return data_.get() + i; }
    T& operator[](std::size_t i) { return data_[i]; }
};

template <class T>
class Tape {
    Buffer<T> slope_;             // one per input of a statement
    Buffer<std::uint32_t> from_;  // which variable that input was
    Buffer<std::uint32_t> end_;   // where each statement's inputs end
    std::vector<T> bar_;          // d(result)/d(variable), filled by the backward sweep
    std::uint32_t links_ = 0, count_ = 0;

public:
    static constexpr std::size_t link_bytes = sizeof(T) + 4, statement_bytes = 4;

    Tape() { rewind(); }
    // Forget the run, keep the memory. Variable 0 means "a constant".
    void rewind() { links_ = 0; count_ = 0; close(0); }
    std::size_t statements() const { return count_; }
    std::size_t links() const { return links_; }

    std::uint32_t input() { return close(links_); }

    // Room is checked once per statement: its size K is known when compiling.
    template <class E>
    std::uint32_t record(const E& e) {
        constexpr std::size_t K = E::leaves;
        slope_.reserve(links_ + K, links_);
        from_.reserve(links_ + K, links_);
        T* slope = slope_.at(links_);
        std::uint32_t* from = from_.at(links_);
        std::uint32_t n = 0;
        e.push(T(1), [&](std::uint32_t id, const T& s) {
            slope[n] = s;
            from[n] = id;
            n += id != 0;  // constants are overwritten by the next one
        });
        return n ? close(links_ + n) : 0;
    }
    std::uint32_t record(std::span<const std::uint32_t> ids, std::span<const T> slopes) {
        slope_.reserve(links_ + ids.size(), links_);
        from_.reserve(links_ + ids.size(), links_);
        std::copy(slopes.begin(), slopes.end(), slope_.at(links_));
        std::copy(ids.begin(), ids.end(), from_.at(links_));
        return close(links_ + static_cast<std::uint32_t>(ids.size()));
    }

    // The backward sweep. Statements were written in order, so reading them backwards is a valid order.
    void clear_bars() { bar_.assign(count_, T(0)); }
    T& bar(std::uint32_t id) { return bar_[id]; }
    void sweep() {
        T* bar = bar_.data();
        const T* slope = slope_.at(0);
        const std::uint32_t* from = from_.at(0);
        const std::uint32_t* end = end_.at(0);
        for (std::uint32_t i = count_; i-- > 1;) {
            const T b = bar[i];
            for (std::uint32_t k = end[i - 1]; k < end[i]; ++k) bar[from[k]] += b * slope[k];
        }
    }

private:
    std::uint32_t close(std::uint32_t end) {
        end_.reserve(count_ + 1, count_);
        end_[count_] = links_ = end;
        return count_++;
    }
};

template <class T>
inline constinit thread_local Tape<T>* active = nullptr;  // the tape that is recording now

// ---------- 3. Expressions: one statement of C++ becomes one entry on the tape ----------

template <class E>
concept Expression = requires { typename E::ad_scalar; };

// An operation holds its result and slopes. The compiler sees through all of it.
template <class E>
struct Unary {
    using ad_scalar = typename E::ad_scalar;
    using T = ad_scalar;
    static constexpr int leaves = E::leaves;
    E e;
    T v, d;
    template <class Out> void push(const T& m, Out&& out) const { e.push(m * d, out); }
};
template <class L, class R>
struct Binary {
    using ad_scalar = typename L::ad_scalar;
    using T = ad_scalar;
    static constexpr int leaves = L::leaves + R::leaves;
    L l;
    R r;
    T v, dl, dr;
    template <class Out> void push(const T& m, Out&& out) const { l.push(m * dl, out); r.push(m * dr, out); }
};

template <class S = double>
struct Var {
    using ad_scalar = S;
    static constexpr int leaves = 1;
    S v{};
    std::uint32_t id = 0;

    Var() = default;
    Var(double value) : v(value) {}
    Var(const S& value) requires(!std::same_as<S, double>) : v(value) {}
    template <Expression E> requires(!std::same_as<E, Var>)
    Var(const E& e) : v(e.v), id(active<S>->record(e)) {}

    template <class Out> void push(const S& m, Out&& out) const { out(id, m); }
    Var& operator+=(const auto& o) { return *this = Var(*this + o); }
    Var& operator-=(const auto& o) { return *this = Var(*this - o); }
    Var& operator*=(const auto& o) { return *this = Var(*this * o); }
    Var& operator/=(const auto& o) { return *this = Var(*this / o); }
};

template <Expression A, Expression B> auto operator+(const A& a, const B& b) { using T = typename A::ad_scalar; return Binary<A, B>{a, b, a.v + b.v, T(1), T(1)}; }
template <Expression A, Expression B> auto operator-(const A& a, const B& b) { using T = typename A::ad_scalar; return Binary<A, B>{a, b, a.v - b.v, T(1), T(-1)}; }
template <Expression A, Expression B>
auto operator*(const A& a, const B& b) {
    return Binary<A, B>{a, b, a.v * b.v, b.v, a.v};
}
template <Expression A, Expression B> auto operator/(const A& a, const B& b) { using T = typename A::ad_scalar; const T q = a.v / b.v; return Binary<A, B>{a, b, q, T(1) / b.v, -q / b.v}; }
template <Expression A> auto operator+(const A& a, double c) { using T = typename A::ad_scalar; return Unary<A>{a, a.v + T(c), T(1)}; }
template <Expression A> auto operator+(double c, const A& a) { return a + c; }
template <Expression A> auto operator-(const A& a, double c) { return a + -c; }
template <Expression A> auto operator-(double c, const A& a) { using T = typename A::ad_scalar; return Unary<A>{a, T(c) - a.v, T(-1)}; }
template <Expression A> auto operator*(const A& a, double c) { using T = typename A::ad_scalar; return Unary<A>{a, a.v * T(c), T(c)}; }
template <Expression A> auto operator*(double c, const A& a) { return a * c; }
template <Expression A> auto operator/(const A& a, double c) { return a * (1 / c); }
template <Expression A> auto operator/(double c, const A& a) { using T = typename A::ad_scalar; const T q = T(c) / a.v; return Unary<A>{a, q, -q / a.v}; }
template <Expression A> auto operator-(const A& a) { return a * -1.0; }
template <Expression A> auto sin(const A& a) { using T = typename A::ad_scalar; return Unary<A>{a, T(sin(a.v)), T(cos(a.v))}; }
template <Expression A> auto cos(const A& a) { using T = typename A::ad_scalar; return Unary<A>{a, T(cos(a.v)), T(-sin(a.v))}; }
template <Expression A> auto exp(const A& a) { using T = typename A::ad_scalar; const T e = exp(a.v); return Unary<A>{a, e, e}; }
template <Expression A> auto log(const A& a) { using T = typename A::ad_scalar; return Unary<A>{a, T(log(a.v)), T(1) / a.v}; }
template <Expression A> auto sqrt(const A& a) { using T = typename A::ad_scalar; const T r = sqrt(a.v); return Unary<A>{a, r, T(0.5) / r}; }

template <Expression A, Expression B> bool operator<(const A& a, const B& b) { return a.v < b.v; }
template <Expression A> bool operator<(const A& a, double c) { return a.v < typename A::ad_scalar(c); }
template <Expression A> bool operator<(double c, const A& a) { return typename A::ad_scalar(c) < a.v; }
template <Expression A> bool operator>(const A& a, const auto& b) { return b < a; }
template <Expression A> bool operator>(double c, const A& a) { return a < c; }

// x * x, with x worked out once. Works for double, Dual and Var.
template <class T> auto square(const T& x) {
    if constexpr (Expression<T>) { using S = typename T::ad_scalar; return Unary<T>{x, x.v * x.v, S(2) * x.v}; }
    else return x * x;
}

// Your own rule: one entry on the tape for a whole routine, given its result and slopes.
template <class T>
Var<T> custom(const T& value, std::span<const Var<T>> inputs, std::span<const T> slopes) {
    if (inputs.size() != slopes.size()) throw std::invalid_argument("custom: one slope per input");
    std::vector<std::uint32_t> ids;
    for (const auto& x : inputs) ids.push_back(x.id);
    Var<T> out(value);
    out.id = active<T>->record(ids, slopes);
    return out;
}

// ---------- 4. The interface: functions in, slopes out ----------

template <class T> struct Slopes { T value; std::vector<T> slopes; };

// Makes a tape the active one, and puts the old one back whatever happens.
template <class T>
class Recording {
    Tape<T>* before_ = active<T>;
public:
    explicit Recording(Tape<T>& tape) { active<T> = &tape; }
    ~Recording() { active<T> = before_; }
    Recording(const Recording&) = delete;
    Recording& operator=(const Recording&) = delete;
};

// Reverse: all slopes of one number. `tape` keeps its memory from call to call.
template <class T, class F>
Slopes<T> gradient(F&& f, std::span<const T> x, Tape<T>& tape) {
    tape.rewind();
    const Recording<T> on(tape);
    std::vector<Var<T>> in(x.begin(), x.end());
    for (auto& v : in) v.id = tape.input();
    const Var<T> y = f(std::span<const Var<T>>(in));
    tape.clear_bars();
    tape.bar(y.id) = T(1);
    if (y.id) tape.sweep();
    Slopes<T> out{y.v, std::vector<T>(x.size())};
    for (std::size_t i = 0; i < x.size(); ++i) out.slopes[i] = y.id ? tape.bar(in[i].id) : T(0);
    return out;
}
template <class F>
Slopes<double> gradient(F&& f, const std::vector<double>& x) {
    Tape<double> tape;
    return gradient<double>(f, std::span<const double>(x), tape);
}

// Forward: one slope of a function of one number.
template <class F>
Slopes<double> derivative(F&& f, double x) {
    Dual<double> in(x);
    in.d[0] = 1;
    const Dual<double> y = f(in);
    return {y.v, {y.d[0]}};
}

// Forward: all slopes of a list of results, N inputs per pass. result[row * inputs + column].
template <int N = 8, class F>
std::vector<double> jacobian(F&& f, const std::vector<double>& x) {
    using D = Dual<double, N>;
    std::vector<D> in(x.begin(), x.end());
    std::vector<double> out;
    for (std::size_t first = 0; first < x.size(); first += N) {
        const std::size_t many = std::min<std::size_t>(N, x.size() - first);
        for (std::size_t i = 0; i < many; ++i) in[first + i].d[i] = 1;
        const std::vector<D> y = f(std::span<const D>(in));
        out.resize(y.size() * x.size());
        for (std::size_t r = 0; r < y.size(); ++r)
            for (std::size_t i = 0; i < many; ++i) out[r * x.size() + first + i] = y[r].d[i];
        for (std::size_t i = 0; i < many; ++i) in[first + i].d[i] = 0;
    }
    return out;
}

// Forward over reverse: how the gradient changes when x moves along `step` (second derivatives).
template <class F>
std::vector<double> gradient_change(F&& f, const std::vector<double>& x, const std::vector<double>& step) {
    if (x.size() != step.size()) throw std::invalid_argument("gradient_change: x and step differ in length");
    using D = Dual<double>;
    std::vector<D> in(x.begin(), x.end());
    for (std::size_t i = 0; i < x.size(); ++i) in[i].d[0] = step[i];
    Tape<D> tape;
    const auto g = gradient<D>(f, std::span<const D>(in), tape);
    std::vector<double> out;
    for (const D& s : g.slopes) out.push_back(s.d[0]);
    return out;
}

}  // namespace ad
""".lstrip()
    return (AD,)


@app.cell(hide_code=True)
def _():
    JIT = r"""
// jit.hpp: record a function once, tidy the recording, then replay it or compile it (C++20)
//
//   ad::Jit fast(f);                    // f as for ad::gradient
//   auto [value, slopes] = fast({1.0, 2.0});
//
// Compiling runs the system's C++ compiler (set CXX to choose one) and needs Linux or macOS.
#pragma once

#include <dlfcn.h>
#include <stdlib.h>
#include <unistd.h>

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <tuple>
#include <utility>

#include "ad.hpp"

namespace ad {

enum class Op : std::uint8_t { number, input, add, sub, mul, div, sin, cos, exp, log, sqrt };

struct Step { Op op; std::uint32_t a = 0, b = 0; double c = 0; };
struct Guard { std::uint32_t a, b; bool less; };  // the recording holds only while (a < b) == less

inline double apply(Op op, double a, double b) {
    switch (op) {
        case Op::add: return a + b;
        case Op::sub: return a - b;
        case Op::mul: return a * b;
        case Op::div: return a / b;
        case Op::sin: return sin(a);
        case Op::cos: return cos(a);
        case Op::exp: return exp(a);
        case Op::log: return log(a);
        case Op::sqrt: return sqrt(a);
        default: return 0;
    }
}

struct Tidy { bool fold = true, share = true, prune = true; };

// A straight list of steps without loops, branches or C++ types: easy to optimize.
struct Program {
    std::size_t inputs = 0;
    std::vector<Step> steps;             // each step only uses earlier ones
    std::vector<Guard> guards;
    std::vector<std::uint32_t> results;  // the value, then the slopes

    // Replays W points at once, so each `switch` serves W numbers. x[input * W + lane].
    // Returns false if some point would have taken another branch.
    template <int W = 1>
    bool run(const double* x, double* out, std::vector<double>& r) const {
        r.resize(steps.size() * W);
        for (std::size_t i = 0; i < steps.size(); ++i) {
            const Step& s = steps[i];
            double* y = &r[i * W];
            const double *a = &r[s.a * W], *b = &r[s.b * W];
            auto each = [&](auto rule) { for (int k = 0; k < W; ++k) y[k] = rule(k); };
            switch (s.op) {
                case Op::number: each([&](int) { return s.c; }); break;
                case Op::input: each([&](int k) { return x[s.a * W + k]; }); break;
                case Op::add: each([&](int k) { return a[k] + b[k]; }); break;
                case Op::sub: each([&](int k) { return a[k] - b[k]; }); break;
                case Op::mul: each([&](int k) { return a[k] * b[k]; }); break;
                case Op::div: each([&](int k) { return a[k] / b[k]; }); break;
                default: each([&](int k) { return apply(s.op, a[k], 0); });
            }
        }
        for (const Guard& g : guards)
            for (int k = 0; k < W; ++k)
                if ((r[g.a * W + k] < r[g.b * W + k]) != g.less) return false;
        for (std::size_t j = 0; j < results.size(); ++j)
            for (int k = 0; k < W; ++k) out[j * W + k] = r[results[j] * W + k];
        return true;
    }

    // The same steps as C++ source.
    std::string source() const {
        std::string s = "#include <cmath>\nextern \"C\" bool run(const double* x, double* out) {\n";
        auto v = [](std::uint32_t i) { return "v" + std::to_string(i); };
        for (std::uint32_t i = 0; i < steps.size(); ++i) {
            const Step& p = steps[i];
            s += "    const double " + v(i) + " = ";
            static constexpr const char* sign[] = {" + ", " - ", " * ", " / "};
            static constexpr const char* name[] = {"sin", "cos", "exp", "log", "sqrt"};
            if (p.op == Op::number) {
                char text[48];
                std::snprintf(text, sizeof text, "%a", p.c);
                s += std::isfinite(p.c) ? text : std::isnan(p.c) ? "NAN" : p.c > 0 ? "INFINITY" : "-INFINITY";
            } else if (p.op == Op::input) {
                s += "x[" + std::to_string(p.a) + "]";
            } else if (p.op <= Op::div) {
                s += v(p.a) + sign[static_cast<int>(p.op) - static_cast<int>(Op::add)] + v(p.b);
            } else {
                s += std::string("std::") + name[static_cast<int>(p.op) - static_cast<int>(Op::sin)] + "(" + v(p.a) + ")";
            }
            s += ";\n";
        }
        for (const Guard& g : guards)
            s += "    if ((" + v(g.a) + " < " + v(g.b) + ") != " + (g.less ? "true" : "false") + ") return false;\n";
        for (std::size_t j = 0; j < results.size(); ++j)
            s += "    out[" + std::to_string(j) + "] = " + v(results[j]) + ";\n";
        return s + "    return true;\n}\n";
    }
};

// Collects steps while the function runs. Equal steps are written down once.
class Recorder {
    Tidy tidy_;
    std::vector<double> value_;  // at the point used for recording
    std::map<std::tuple<Op, std::uint32_t, std::uint32_t, std::uint64_t>, std::uint32_t> seen_;

public:
    Program program;
    explicit Recorder(Tidy tidy) : tidy_(tidy) {}

    double value(std::uint32_t i) const { return value_[i]; }
    bool is(std::uint32_t i, double c) const { return program.steps[i].op == Op::number && program.steps[i].c == c; }
    std::uint32_t number(double c) { return add({Op::number, 0, 0, c}, c); }
    std::uint32_t input(std::uint32_t i, double x) { return add({Op::input, i}, x); }

    std::uint32_t apply(Op op, std::uint32_t a, std::uint32_t b = 0) {
        const auto& s = program.steps;
        const double y = ad::apply(op, value_[a], value_[b]);
        if (tidy_.fold) {
            const bool one = op >= Op::sin;
            if (s[a].op == Op::number && (one || s[b].op == Op::number)) return number(y);
            if (op == Op::add && is(a, 0)) return b;
            if ((op == Op::add || op == Op::sub) && is(b, 0)) return a;
            if (op == Op::mul && is(a, 1)) return b;
            if ((op == Op::mul || op == Op::div) && is(b, 1)) return a;
            if (op == Op::mul && (is(a, 0) || is(b, 0))) return number(0);  // assumes finite numbers
        }
        if ((op == Op::add || op == Op::mul) && b < a) std::swap(a, b);  // a + b is b + a
        return add({op, a, b}, y);
    }
    bool less(std::uint32_t a, std::uint32_t b) {
        const bool yes = value_[a] < value_[b];
        if (program.steps[a].op != Op::number || program.steps[b].op != Op::number)
            program.guards.push_back({a, b, yes});
        return yes;
    }

    // Keeps only what the results and guards need.
    void prune() {
        if (!tidy_.prune) return;
        std::vector<char> need(program.steps.size(), 0);
        for (auto i : program.results) need[i] = 1;
        for (auto& g : program.guards) need[g.a] = need[g.b] = 1;
        for (std::size_t i = need.size(); i-- > 0;) {
            const Step& s = program.steps[i];
            if (need[i] && s.op >= Op::add) need[s.a] = need[s.b] = 1;
        }
        std::vector<std::uint32_t> now(need.size(), 0);
        std::vector<Step> kept;
        for (std::size_t i = 0; i < need.size(); ++i) {
            if (!need[i]) continue;
            Step s = program.steps[i];
            if (s.op >= Op::add) { s.a = now[s.a]; s.b = now[s.b]; }
            now[i] = static_cast<std::uint32_t>(kept.size());
            kept.push_back(s);
        }
        program.steps = std::move(kept);
        for (auto& i : program.results) i = now[i];
        for (auto& g : program.guards) { g.a = now[g.a]; g.b = now[g.b]; }
    }

private:
    std::uint32_t add(Step s, double y) {
        const auto next = static_cast<std::uint32_t>(program.steps.size());
        if (tidy_.share) {
            const auto [at, fresh] = seen_.try_emplace({s.op, s.a, s.b, std::bit_cast<std::uint64_t>(s.c)}, next);
            if (!fresh) return at->second;
        }
        program.steps.push_back(s);
        value_.push_back(y);
        return next;
    }
};

inline constinit thread_local Recorder* recorder = nullptr;

// A number that only knows which step made it.
struct Sym {
    std::uint32_t at;
    struct Step_ { std::uint32_t at; };

    Sym(double c = 0) : at(recorder->number(c)) {}
    Sym(Step_ s) : at(s.at) {}
    friend Sym make(Op op, Sym a, Sym b) { return Step_{recorder->apply(op, a.at, b.at)}; }
    friend Sym make(Op op, Sym a) { return Step_{recorder->apply(op, a.at)}; }
    friend Sym operator+(Sym a, Sym b) { return make(Op::add, a, b); }
    friend Sym operator-(Sym a, Sym b) { return make(Op::sub, a, b); }
    friend Sym operator*(Sym a, Sym b) { return make(Op::mul, a, b); }
    friend Sym operator/(Sym a, Sym b) { return make(Op::div, a, b); }
    friend Sym operator-(Sym a) { return a * Sym(-1.0); }
    friend Sym sin(Sym a) { return make(Op::sin, a); }
    friend Sym cos(Sym a) { return make(Op::cos, a); }
    friend Sym exp(Sym a) { return make(Op::exp, a); }
    friend Sym log(Sym a) { return make(Op::log, a); }
    friend Sym sqrt(Sym a) { return make(Op::sqrt, a); }
    friend bool operator<(Sym a, Sym b) { return recorder->less(a.at, b.at); }
    friend bool operator>(Sym a, Sym b) { return b < a; }
    Sym& operator+=(Sym o) { return *this = *this + o; }
    Sym& operator-=(Sym o) { return *this = *this - o; }
    Sym& operator*=(Sym o) { return *this = *this * o; }
    Sym& operator/=(Sym o) { return *this = *this / o; }
};

// Runs f once at x, then writes the backward sweep into the same recording.
template <class F>
Program record_gradient(F&& f, std::span<const double> x, Tidy tidy = {}) {
    Recorder now(tidy);
    struct Restore { Recorder* old; ~Restore() { recorder = old; } } restore{recorder};
    recorder = &now;
    std::vector<Sym> in;
    for (std::uint32_t i = 0; i < x.size(); ++i) in.push_back(Sym::Step_{now.input(i, x[i])});
    const Sym y = f(std::span<const Sym>(in));

    const std::size_t forward = now.program.steps.size();
    std::vector<Sym> bar(forward, Sym(0.0));
    bar[y.at] = Sym(1.0);
    for (std::size_t i = forward; i-- > 0;) {
        const Step s = now.program.steps[i];
        if (s.op < Op::add || now.is(bar[i].at, 0)) continue;
        const Sym b = bar[i], a1 = Sym::Step_{s.a}, a2 = Sym::Step_{s.b}, out = Sym::Step_{static_cast<std::uint32_t>(i)};
        switch (s.op) {
            case Op::add: bar[s.a] += b; bar[s.b] += b; break;
            case Op::sub: bar[s.a] += b; bar[s.b] -= b; break;
            case Op::mul: bar[s.a] += b * a2; bar[s.b] += b * a1; break;
            case Op::div: bar[s.a] += b / a2; bar[s.b] -= b * out / a2; break;
            case Op::sin: bar[s.a] += b * cos(a1); break;
            case Op::cos: bar[s.a] -= b * sin(a1); break;
            case Op::exp: bar[s.a] += b * out; break;
            case Op::log: bar[s.a] += b / a1; break;
            case Op::sqrt: bar[s.a] += b * 0.5 / out; break;
            default: break;
        }
    }
    now.program.inputs = x.size();
    now.program.results = {y.at};
    for (const Sym& v : in) now.program.results.push_back(bar[v.at].at);
    now.prune();
    return std::move(now.program);
}

// A program turned into machine code by the system's compiler.
class Native {
    using Run = bool (*)(const double*, double*);
    void* library_ = nullptr;
    Run run_ = nullptr;

public:
    explicit Native(const Program& p) {
        char folder[] = "/tmp/ad-jit-XXXXXX";
        if (!mkdtemp(folder)) throw std::runtime_error("ad: no temporary folder");
        const std::string base = std::string(folder) + "/run";
        std::ofstream(base + ".cpp") << p.source();
        const char* cxx = std::getenv("CXX");
        const std::string command = std::string(cxx ? cxx : "c++") + " -O2 -shared -fPIC -o " + base + ".so " + base + ".cpp";
        const bool ok = std::system(command.c_str()) == 0;
        if (ok) library_ = dlopen((base + ".so").c_str(), RTLD_NOW | RTLD_LOCAL);
        for (const char* end : {".cpp", ".so"}) unlink((base + end).c_str());
        rmdir(folder);
        if (!library_) throw std::runtime_error("ad: compiling the recording failed");
        run_ = reinterpret_cast<Run>(dlsym(library_, "run"));
    }
    Native(Native&& o) noexcept : library_(std::exchange(o.library_, nullptr)), run_(o.run_) {}
    Native& operator=(Native&&) = delete;
    ~Native() { if (library_) dlclose(library_); }
    bool operator()(const double* x, double* out) const { return run_(x, out); }
};

// Keeps one compiled program per route through the function's branches.
template <class F>
class Jit {
    F f_;
    std::vector<std::pair<std::size_t, Native>> ready_;
    std::size_t limit_;

public:
    explicit Jit(F f, std::size_t limit = 16) : f_(std::move(f)), limit_(limit) {}
    std::size_t compiled() const { return ready_.size(); }

    Slopes<double> operator()(const std::vector<double>& x) {
        std::vector<double> out(x.size() + 1);
        auto split = [&] { return Slopes<double>{out[0], {out.begin() + 1, out.end()}}; };
        for (const auto& [inputs, run] : ready_)
            if (inputs == x.size() && run(x.data(), out.data())) return split();
        if (ready_.size() >= limit_) return gradient(f_, x);  // too many routes: stop compiling
        ready_.emplace_back(x.size(), Native(record_gradient(f_, x)));
        if (ready_.back().second(x.data(), out.data())) return split();
        return gradient(f_, x);  // only for NaN
    }
};

}  // namespace ad
""".lstrip()
    return (JIT,)


@app.cell(hide_code=True)
def _():
    DEMO = r"""
// demo.cpp: a robot arm learns to reach.   c++ -std=c++20 -O3 demo.cpp -o demo && ./demo
#include <cstdio>

#include "ad.hpp"
#include "jit.hpp"  // Linux and macOS only

using std::cos, std::sin;
using ad::square;

// One function, written once. T can be a double, a dual number, a tape variable or a recording.
struct Miss {
    double target_x, target_y;

    template <class T>
    T operator()(std::span<const T> turns) const {
        T angle = 0, x = 0, y = 0;
        for (const T& turn : turns) {
            angle += turn;
            x += cos(angle);
            y += sin(angle);
        }
        T miss = square(x - target_x) + square(y - target_y);
        if (y < 0) miss += 10.0 * square(y);  // stay above the floor
        return miss;
    }
};

// Checkpoints: the slope of f applied `steps` times, remembering about 2 * sqrt(steps) states.
template <class F>
double long_chain(F f, double x, int steps) {
    const int block = std::max(1, static_cast<int>(std::sqrt(steps)));
    std::vector<double> saved;
    for (int i = 0; i < steps; ++i) {  // forward, without a tape
        if (i % block == 0) saved.push_back(x);
        x = f(x);
    }
    double bar = 1;
    for (int b = static_cast<int>(saved.size()); b-- > 0;) {  // backward, one taped block at a time
        const int many = std::min(block, steps - b * block);
        auto part = [&]<class T>(std::span<const T> in) {
            T z = in[0];
            for (int i = 0; i < many; ++i) z = f(z);
            return z;
        };
        bar *= ad::gradient(part, {saved[b]}).slopes[0];
    }
    return bar;
}

int main() {
    const Miss miss{1.2, 0.9};
    std::vector<double> turns(5, 0.5);

    ad::Jit fast(miss);  // the same answers, compiled after the first call
    for (int step = 0; step < 40; ++step) {
        const auto [value, slopes] = fast(turns);
        if (step % 10 == 0) std::printf("step %2d  miss %.2e\n", step, value);
        for (std::size_t i = 0; i < turns.size(); ++i) turns[i] -= 0.02 * slopes[i];
    }
    std::printf("compiled %zu recording(s); the tape agrees: miss %.2e\n", fast.compiled(), ad::gradient(miss, turns).value);

    auto step = [](const auto& z) { return z + 0.0001 * sin(z); };
    std::printf("10,000 steps, 100 at a time: slope %.6f\n", long_chain(step, 1.0, 10000));
}
""".lstrip()
    return (DEMO,)


@app.cell(hide_code=True)
def _(AD, DEMO, JIT):
    mo.vstack(
        [
            mo.md(
                f"### Take it home\n`ad.hpp` ({len(AD.splitlines())} lines) has the dual numbers, the tape and the interface. "
                f"`jit.hpp` ({len(JIT.splitlines())} lines) records and compiles. In `demo.cpp`, a five-joint arm learns to reach."
            ),
            mo.hstack(
                [
                    mo.download(AD.encode(), filename="ad.hpp", label="Download ad.hpp"),
                    mo.download(JIT.encode(), filename="jit.hpp", label="Download jit.hpp"),
                    mo.download(DEMO.encode(), filename="demo.cpp", label="Download demo.cpp"),
                ],
                justify="start",
                wrap=True,
            ),
            mo.accordion(
                {
                    "Read demo.cpp": mo.md(f"```cpp\n{DEMO}\n```"),
                    "Read ad.hpp": mo.md(f"```cpp\n{AD}\n```"),
                    "Read jit.hpp": mo.md(f"```cpp\n{JIT}\n```"),
                    "Sources and limits": mo.md("""
                    - Overviews: [Baydin et al.](https://arxiv.org/abs/1502.05767) and, on implementation, [Margossian](https://arxiv.org/abs/1811.05031).
                    - Tapes with one entry per line: [Hogan's Adept](https://doi.org/10.1145/2560359), [CoDiPack](https://arxiv.org/abs/1709.07229).
                    - Several slopes per forward pass: [ForwardDiff](https://arxiv.org/abs/1607.07892). Recording or rewriting programs: [van Merriënboer et al.](https://arxiv.org/abs/1810.11530), [Enzyme](https://arxiv.org/abs/2010.01709).

                    **How it was tested.** GCC 15 and Clang 21, against nudges, against each other, and with memory-error checks. The page itself
                    can't run C++: its pictures use small copies in JavaScript and Python.

                    **Speeds** are the fastest of several runs on one server processor. Expect other numbers, and other winners, on yours.

                    **Slopes of the program, not of the idea.** At a kink or a jump there is no slope, yet the library returns that of the branch it took:
                    `if (x == 1) return 1; else return x * x;` has slope 0 at 1.

                    **Left out:** arrays as single steps, graphics cards, compiling loops without unrolling them, and rewriting source code.
                    The recorder also assumes that nothing is infinite: it replaces `0 * x` by 0.
                    """),
                }
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
