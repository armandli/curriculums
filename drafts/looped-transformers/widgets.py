@app.class_definition(hide_code=True)
class Trails(anywidget.AnyWidget):
    """Sixteen boxes with notes, and a trained looped model that says where every trail ends."""

    _esm = (
        BASE
        + MODEL
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 372" }), say = div("say"), set = (k, v) => { model.set(k, v); model.save_changes(); };
      const kinds = [["reread", "Re-reads the notes on every pass"], ["once", "Reads the notes only once"]].map(([v, t]) => [v, button(t, () => set("kind", v))]);
      if (model.get("choose")) bar.append(...kinds.map(k => k[1]));
      bar.append(button("New puzzle", () => { set("notes", puzzle(Math.floor(Math.random() * 1e6))); }));
      const [kn, show] = knobs(model, [["passes", "Passes through the block", 1, model.get("most"), 1, v => v]]); box.append(bar, kn, svg, say); el.append(box);
      const O = [180, 188], R = 146, spot = i => { const a = i * Math.PI / 8 - Math.PI / 2; return [O[0] + R * Math.cos(a), O[1] + R * Math.sin(a)]; };
      const lines = make("g"), drag = make("g"), hands = make("g"), plot = make("g"); svg.append(lines, drag, hands, plot);
      const near = (x, y) => { for (let i = 0; i < 16; i++) { const p = spot(i); if (Math.hypot(p[0] - x, p[1] - y) < 24) return i; } return -1; };
      const note = (i, j) => { const n = [...model.get("notes")]; n[i] = j; set("notes", n); };
      const nodes = Array.from({ length: 16 }, (_, i) => { const [x, y] = spot(i), g = make("g", { tabindex: 0, role: "slider", class: "handle", "aria-label": `Box ${NAME[i]}` }), c = make("circle", { cx: x, cy: y, r: 15 }), t = make("text", { x, y: y + 5, "text-anchor": "middle", style: "fill:#fff;font-weight:700;stroke:none;pointer-events:none" }, NAME[i]); g.append(c, t); hands.append(g);
        let to = null; follow(svg, g, (mx, my) => { to = [mx, my]; drag.replaceChildren(); if (Math.hypot(mx - x, my - y) > 18) arrow(drag, x, y, mx, my, C.now, 3); });
        g.addEventListener("pointerdown", () => { if (model.get("pick") !== i) set("pick", i); });
        g.addEventListener("pointerup", () => { drag.replaceChildren(); if (!to) return; const [mx, my] = to; to = null; if (Math.hypot(mx - x, my - y) <= 18) return; const j = near(mx, my); if (j >= 0) note(i, j); else if (Math.hypot(mx - O[0], my - O[1]) < R - 20) note(i, i); });
        g.addEventListener("focus", () => { if (model.get("pick") !== i) set("pick", i); }); arrows(g, (dx, dy) => note(i, (model.get("notes")[i] + dx + dy + 16) % 16)); return c; });
      const draw = () => { show(); const notes = model.get("notes"), T = model.get("passes"), pick = model.get("pick"), kind = model.get("kind"), W = walk(notes), ans = answers(notes, T, kind)[T - 1]; kinds.forEach(([v, b]) => b.setAttribute("aria-pressed", v === kind));
        lines.replaceChildren(); plot.replaceChildren(); const on = new Set(); let at = pick; while (!on.has(at)) { on.add(at); at = notes[at]; }
        notes.forEach((j, i) => { const [x1, y1] = spot(i), [x2, y2] = spot(j), hot = on.has(i), color = hot ? C.now : "#8a8f98"; if (i === j) { lines.append(make("circle", { cx: x1, cy: y1, r: 20, fill: "none", stroke: hot ? C.now : "#8a8f98", "stroke-width": hot ? 4 : 2.5 })); return; }
          const d = Math.hypot(x2 - x1, y2 - y1), u = (x2 - x1) / d, v = (y2 - y1) / d, s = notes[j] === j ? 24 : 18; arrow(lines, x1 + u * 16, y1 + v * 16, x2 - u * s, y2 - v * s, color, hot ? 3 : 1.4); });
        let right = 0, ends = 0; const pile = {}; plot.append(make("text", { x: 392, y: 18, class: "big" }, "How far is each box from its end?"));
        const X = h => 402 + h * 21.5, far = 2 ** T; plot.append(make("rect", { x: X(0) - 10, y: 40, width: (Math.min(15, far) + .95) * 21.5 , height: 268, fill: C.loop, "fill-opacity": .13, rx: 5 }), make("text", { x: 402, y: 56, style: `fill:${C.loop}` }, far > 15 ? "within reach: everything" : `within reach: ${far} hops`));
        for (let h = 0; h <= 15; h++) plot.append(make("text", { x: X(h), y: 326, "text-anchor": "middle" }, h)); plot.append(make("text", { x: 563, y: 346, "text-anchor": "middle" }, "hops to the end of the trail"));
        W.forEach(([end, hops], i) => { const ok = ans[i] === end; nodes[i].setAttribute("fill", end < 0 ? C.plain : ok ? C.good : C.bad); if (end < 0) return; ends++; right += ok; const k = pile[hops] = (pile[hops] || 0) + 1, y = 312 - k * 21; plot.append(make("circle", { cx: X(hops), cy: y, r: 9.5, fill: ok ? C.good : C.bad }), make("text", { x: X(hops), y: y + 4, "text-anchor": "middle", style: "fill:#fff;font-size:11px;font-weight:700" }, NAME[i])); });
        const longest = Math.max(0, ...W.filter(w => w[0] >= 0).map(w => w[1])), roots = notes.filter((j, i) => i === j).length, [end, hops] = W[pick];
        if (model.get("right") !== right || model.get("longest") !== longest) { model.set("right", right); model.set("longest", longest); model.save_changes(); }
        say.innerHTML = `<b>${right} of ${ends} trails solved after ${T} pass${T > 1 ? "es" : ""}.</b> ` + (end < 0 ? `Box ${NAME[pick]} runs in a circle, so its trail has no end and no right answer.` : `Box ${NAME[pick]} ends at ${NAME[end]}, ${hops} hop${hops === 1 ? "" : "s"} away. The model says ${NAME[ans[pick]]}.`) + (ends < 16 && end >= 0 ? " Grey boxes run in a circle." : "") + (roots < 3 || roots > 5 ? ` This model only practised puzzles with 3 to 5 ends; yours has ${roots}.` : ""); };
      return listen(model, ["notes", "passes", "pick", "kind"], draw);
    } };
    """
    )
    _css = BASE_CSS
    notes = traitlets.List(LONG).tag(sync=True)
    passes = traitlets.Int(1).tag(sync=True)
    most = traitlets.Int(6).tag(sync=True)
    pick = traitlets.Int(0).tag(sync=True)
    kind = traitlets.Unicode("reread").tag(sync=True)
    choose = traitlets.Bool(False).tag(sync=True)
    right = traitlets.Int(-1).tag(sync=True)
    longest = traitlets.Int(-1).tag(sync=True)


@app.class_definition(hide_code=True)
class Budget(anywidget.AnyWidget):
    """What extra passes buy: published scores for a looped model and two ordinary ones."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 262" }), say = div("say"), [kn, show] = knobs(model, [["passes", "Passes of the looped model", 1, 4, 1, v => v]]); box.append(kn, svg, say); el.append(box);
      const D = [["Maths word problems (GSM8K)", 69.14, [60.65, 76.5, 81.58, 83.32], 82.79], ["School and exam facts (MMLU)", 46.52, [40.77, 52.61, 55.93, 56.84], 58.15]];
      const draw = () => { show(); svg.replaceChildren(); const k = model.get("passes");
        const group = (x, w, title, vals, top, fmt) => { svg.append(make("text", { x, y: 18, class: "big" }, title)); vals.forEach((v, i) => { const h = 150 * v / top, bw = (w - 20) / 3, bx = x + i * (bw + 10); svg.append(make("rect", { x: bx, y: 200 - h, width: bw, height: h, rx: 4, fill: i === 1 ? C.loop : C.once }), make("text", { x: bx + bw / 2, y: 194 - h, "text-anchor": "middle", class: "big" }, fmt(v))); ["small", "looped", "large"].forEach((t, j) => { if (j === i) svg.append(make("text", { x: bx + bw / 2, y: 217, "text-anchor": "middle" }, t)); }); }); svg.append(make("line", { x1: x, x2: x + w, y1: 200, y2: 200, class: "axis" })); };
        group(0, 215, "Maths problems, % right", [D[0][1], D[0][2][k - 1], D[0][3]], 100, v => v.toFixed(1)); group(250, 205, "School facts, % right", [D[1][1], D[1][2][k - 1], D[1][3]], 100, v => v.toFixed(1));
        group(495, 105, "Storage", [1, 1, 3], 4.4, v => v + "×"); group(632, 105, "Work", [1, k, 3], 4.4, v => v + "×");
        [["small, ordinary: 24 layers", C.once, 0], ["looped: the same 24 layers, several passes", C.loop, 190], ["large, ordinary: 72 layers", C.once, 470]].forEach(([t, c, x]) => svg.append(make("rect", { x, y: 238, width: 13, height: 13, rx: 3, fill: c }), make("text", { x: x + 19, y: 249 }, t)));
        say.innerHTML = [`<b>One pass is worse than an ordinary model of the same size.</b> The looped model learned to finish its thought later.`, `<b>Two passes already beat the small model on both tests.</b> The storage hasn't changed.`, `<b>Now looped and large do equal work.</b> The loop nearly ties on maths, with a third of the storage. On facts, a gap of about 2 points remains.`, `<b>The fourth pass adds little,</b> and now the looped model works harder than the large one.`][k - 1]; };
      return listen(model, ["passes"], draw);
    } };
    """
    )
    _css = BASE_CSS
    passes = traitlets.Int(1).tag(sync=True)


@app.class_definition(hide_code=True)
class Settle(anywidget.AnyWidget):
    """The smallest loop: h becomes a*h + b*x. Drag the dot over the map of a and b."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 300" }), say = div("say"); box.append(svg, say); el.append(box);
      const X = a => 46 + a * 170, Y = b => 240 - b * 200, still = make("g"), live = make("g"), knob = make("circle", { r: 10, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "keep and re-read" }); svg.append(still, live, knob);
      still.append(make("rect", { x: X(0), y: Y(1), width: 170, height: 200, fill: C.good, "fill-opacity": .16 }), make("rect", { x: X(1), y: Y(1), width: 51, height: 200, fill: C.bad, "fill-opacity": .2 }), make("rect", { x: X(0), y: Y(.06), width: 170, height: 12, fill: C.plain, "fill-opacity": .6 }));
      [[X(.5), Y(.9), "settles"], [X(1.15), Y(.9), "grows"], [X(.5), Y(.09), "forgets"]].forEach(([x, y, t]) => still.append(make("text", { x, y, "text-anchor": "middle" }, t))); still.append(make("text", { x: 46, y: 18, class: "big" }, "Drag the dot"), make("text", { x: 156, y: 276, "text-anchor": "middle" }, "a: how much of the state is kept"), make("text", { x: 14, y: 140, transform: "rotate(-90 14 140)", "text-anchor": "middle" }, "b: how much is re-read"));
      [0, .5, 1].forEach(v => still.append(make("text", { x: X(v), y: 257, "text-anchor": "middle" }, v))); [0, 1].forEach(v => still.append(make("text", { x: 38, y: Y(v) + 4, "text-anchor": "end" }, v)));
      const put = (a, b) => { model.set("a", Math.round(clamp(a, 0, 1.3) * 100) / 100); model.set("b", Math.round(clamp(b, 0, 1) * 100) / 100); model.save_changes(); };
      follow(svg, knob, (x, y) => put((x - 46) / 170, (240 - y) / 200)); arrows(knob, (dx, dy) => put(model.get("a") + dx * .02, model.get("b") + dy * .02));
      const PX = t => 350 + t * 22, PY = h => 140 - h * 28;
      still.append(make("text", { x: 350, y: 18, class: "big" }, "The state h after every pass"), make("line", { x1: 350, x2: 702, y1: PY(0), y2: PY(0), class: "axis" })); [0, 4, 8, 12, 16].forEach(t => still.append(make("text", { x: PX(t), y: 276, "text-anchor": "middle" }, t))); [-4, -2, 0, 2, 4].forEach(h => still.append(make("line", { x1: 350, x2: 702, y1: PY(h), y2: PY(h), class: "grid" }), make("text", { x: 342, y: PY(h) + 4, "text-anchor": "end" }, h)));
      const draw = () => { const a = model.get("a"), b = model.get("b"); knob.setAttribute("cx", X(a)); knob.setAttribute("cy", Y(b)); live.replaceChildren(); const last = [];
        [[1, "none", "input 1"], [-.6, "7 5", "input −0.6"]].forEach(([x, dash, name], n) => { let h = x; const pts = [[PX(0), PY(h)]]; let out = false; for (let t = 1; t <= 16; t++) { h = a * h + b * x; if (!out) pts.push([PX(t), clamp(PY(h), 30, 252)]); if (Math.abs(h) > 4) out = true; } last.push(h);
          live.append(make("polyline", { points: path(pts), fill: "none", stroke: C.loop, "stroke-width": 3, "stroke-dasharray": dash })); const e = pts[pts.length - 1]; live.append(make("text", { x: Math.min(e[0], 640), y: e[1] + (n ? 18 : -9), class: "halo" }, name)); if (a < 1) live.append(make("line", { x1: 350, x2: 702, y1: clamp(PY(b * x / (1 - a)), 30, 252), y2: clamp(PY(b * x / (1 - a)), 30, 252), stroke: C.good, "stroke-dasharray": "2 4", "stroke-width": 1.5 })); });
        const f = v => Math.abs(v) >= 1000 ? v.toExponential(0) : v.toFixed(2).replace("-", "−");
        say.innerHTML = a >= 1 ? (a === 1 && b === 0 ? "<b>Nothing happens at all:</b> the state is kept whole and nothing is added." : `<b>The state grows without limit:</b> it is ${f(last[0])} after 16 passes. With a ≥ 1, nothing holds it back.`) : b < .06 ? `<b>Both inputs fade towards ${b ? "nearly " : ""}the same state${b ? "" : ", 0"}.</b> After enough passes the loop can't tell which puzzle it was given.` : `<b>Both runs settle</b> at b·x / (1 − a), the dotted lines: ${f(b / (1 - a))} and ${f(-.6 * b / (1 - a))}. Different inputs keep different answers, however many passes you add.`; };
      return listen(model, ["a", "b"], draw);
    } };
    """
    )
    _css = BASE_CSS
    a = traitlets.Float(0.7).tag(sync=True)
    b = traitlets.Float(0.0).tag(sync=True)


@app.class_definition(hide_code=True)
class Credit(anywidget.AnyWidget):
    """How much each pass contributes to the gradient, and what cutting old passes loses."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 226" }), say = div("say"), [kn, show] = knobs(model, [["passes", "Passes", 1, 32, 1, v => v], ["a", "Kept per pass (a)", .3, 1.1, .05, v => v.toFixed(2)], ["last", "Learn from the last", 1, 32, 1, v => v]]); box.append(kn, svg, say); el.append(box);
      const draw = () => { show(); svg.replaceChildren(); const T = model.get("passes"), a = model.get("a"), k = Math.min(T, model.get("last")), V = Array.from({ length: T }, (_, i) => a ** (T - 1 - i)), top = Math.max(...V), w = 690 / T;
        svg.append(make("text", { x: 20, y: 16, class: "big" }, "Each pass's share of the learning signal")); V.forEach((v, i) => { const h = Math.max(1.5, 145 * v / top); svg.append(make("rect", { x: 20 + i * w, y: 185 - h, width: Math.min(70, w - 3), height: h, rx: Math.min(4, w / 4), fill: i >= T - k ? C.loop : C.plain, "fill-opacity": i >= T - k ? 1 : .45 })); if (T <= 16 || i % 4 === 3 || i === 0) svg.append(make("text", { x: 20 + i * w + Math.min(70, w - 3) / 2, y: 202, "text-anchor": "middle" }, i + 1)); });
        svg.append(make("text", { x: 365, y: 221, "text-anchor": "middle" }, "pass")); const all = V.reduce((x, y) => x + y), kept = V.slice(T - k).reduce((x, y) => x + y) / all;
        say.innerHTML = `<b>${(100 * kept).toFixed(kept > .99 && kept < 1 ? 1 : 0)}% of the signal, using ${k} of ${T} passes' memory.</b> ` + (k === T ? "Nothing is cut (blue). Lower the last slider to save memory." : a >= 1 ? "This loop doesn't settle, so early passes matter as much or more. Cutting them teaches the wrong lesson." : kept > .95 ? "The grey passes had almost nothing left to say." : "Too much is cut (grey): learn from more passes."); };
      return listen(model, ["passes", "a", "last"], draw);
    } };
    """
    )
    _css = BASE_CSS
    passes = traitlets.Int(16).tag(sync=True)
    a = traitlets.Float(0.7).tag(sync=True)
    last = traitlets.Int(4).tag(sync=True)


@app.class_definition(hide_code=True)
class Exit(anywidget.AnyWidget):
    """The best exit shares for four pass losses, with a reward for keeping options open."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 236" }), say = div("say"), set = l => { model.set("loss", l); model.save_changes(); };
      bar.append(button("Early in training", () => set([2.4, 2.45, 2.5, 2.55])), button("Late in training", () => set([2.3, 2.2, 2.16, 2.15]))); const [kn, show] = knobs(model, [["beta", "Openness β", .01, .4, .01, v => v.toFixed(2)]]); box.append(bar, kn, svg, say); el.append(box);
      const Y = l => 190 - (l - 2) * 200, live = make("g"), hands = make("g"); svg.append(make("text", { x: 20, y: 16, class: "big" }, "Error after each pass (drag)"), make("text", { x: 400, y: 16, class: "big" }, "Share of words that exit there"), live, hands);
      const move = (i, v) => { const l = [...model.get("loss")]; l[i] = Math.round(clamp(v, 2.05, 2.7) * 100) / 100; set(l); };
      const dots = [0, 1, 2, 3].map(i => { const c = make("circle", { r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": `Error after pass ${i + 1}` }); hands.append(c); follow(svg, c, (x, y) => move(i, 2 + (190 - y) / 200)); arrows(c, (dx, dy) => move(i, model.get("loss")[i] + .01 * (dx + dy))); return c; });
      const draw = () => { show(); live.replaceChildren(); const L = model.get("loss"), B = model.get("beta"), low = Math.min(...L), e = L.map(l => Math.exp((low - l) / B)), z = e.reduce((x, y) => x + y), p = e.map(v => v / z);
        L.forEach((l, i) => { const x = 20 + i * 82; live.append(make("rect", { x, y: Y(l), width: 62, height: 190 - Y(l), rx: 4, fill: C.plain, "fill-opacity": .5 }), make("text", { x: x + 31, y: 208, "text-anchor": "middle" }, `pass ${i + 1}`), make("text", { x: x + 31, y: 226, "text-anchor": "middle" }, l.toFixed(2))); dots[i].setAttribute("cx", x + 31); dots[i].setAttribute("cy", Y(l));
          const X = 400 + i * 82, h = 140 * p[i]; live.append(make("rect", { x: X, y: 190 - h, width: 62, height: Math.max(1, h), rx: 4, fill: C.loop }), make("text", { x: X + 31, y: 183 - h, "text-anchor": "middle" }, (100 * p[i]).toFixed(0) + "%"), make("text", { x: X + 31, y: 208, "text-anchor": "middle" }, `pass ${i + 1}`)); });
        const m = p.indexOf(Math.max(...p)); say.innerHTML = p[m] > .9 ? `<b>Collapse: nearly every word exits after pass ${m + 1}.</b> ${m < 3 ? "The later passes are hardly trained any more, so they never get the chance to become better." : "Every word now pays for all four passes, easy or not."}` : `<b>Every pass keeps a share,</b> so every pass keeps learning. ${Math.max(...p) - Math.min(...p) < .06 ? "With so much openness, though, the gate no longer listens to the errors." : "Lower β to see the gate slam shut."}`; };
      return listen(model, ["loss", "beta"], draw);
    } };
    """
    )
    _css = BASE_CSS
    loss = traitlets.List([2.4, 2.45, 2.5, 2.55]).tag(sync=True)
    beta = traitlets.Float(0.02).tag(sync=True)


@app.class_definition(hide_code=True)
class Surgery(anywidget.AnyWidget):
    """Choose which layers of a real, ordinary language model run twice."""

    _esm = (
        BASE
        + "const LOSS = ["
        + SPANS
        + "];"
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 372" }), say = div("say"); box.append(svg, say); el.append(box); const N = 30, W = 23.6, X = i => 16 + i * W, B0 = 3.327;
      const at = (a, b) => LOSS[a * N - a * (a - 1) / 2 + b - a], tint = v => { const t = clamp((v - B0) / 3, 0, 1), m = [[21, 168, 138], [224, 68, 46]]; return `rgb(${m[0].map((c, i) => Math.round(c + (m[1][i] - c) * t))})`; };
      const live = make("g"), map = make("g"), hands = make("g"); svg.append(make("text", { x: 16, y: 16, class: "big" }, "The model's 30 layers. Drag the two ends of the loop."), live, map, hands);
      const put = (a, b) => { a = clamp(Math.round(a), 0, N - 1); b = clamp(Math.round(b), 0, N - 1); if (a > b) return; model.set("first", a); model.set("last", b); model.save_changes(); };
      const ends = ["first", "last"].map(k => { const c = make("circle", { cy: 88, r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": `${k} looped layer` }), go = v => k === "first" ? put(Math.min(v, model.get("last")), model.get("last")) : put(model.get("first"), Math.max(v, model.get("first"))); hands.append(c); follow(svg, c, x => go((x - 16) / W - .5)); arrows(c, dx => go(model.get(k) + dx)); return c; });
      const S = 7.6, MX = 50, MY = 128; for (let a = 0; a < N; a++) for (let b = a; b < N; b++) map.append(make("rect", { x: MX + b * S, y: MY + a * S, width: S - .6, height: S - .6, fill: tint(at(a, b)) }));
      const hit = make("rect", { x: MX, y: MY, width: N * S, height: N * S, fill: "transparent", style: "cursor:crosshair;touch-action:none" }); map.append(hit); follow(svg, hit, (x, y) => { const a = Math.floor((y - MY) / S), b = Math.floor((x - MX) / S); if (a <= b) put(a, b); }); const ring = make("rect", { width: S + 3, height: S + 3, fill: "none", stroke: C.now, "stroke-width": 3, "pointer-events": "none" }); map.append(ring);
      svg.append(make("text", { x: MX + 114, y: 371, "text-anchor": "middle" }, "last looped layer, 1 to 30 →"), make("text", { x: 38, y: 242, transform: "rotate(-90 38 242)", "text-anchor": "middle" }, "← first looped layer"));
      const draw = () => { const a = model.get("first"), b = model.get("last"), v = at(a, b); live.replaceChildren(); for (let i = 0; i < N; i++) { const on = i >= a && i <= b; live.append(make("rect", { x: X(i), y: 44, width: W - 3, height: 30, rx: 4, fill: on ? C.loop : C.once, "fill-opacity": on ? .9 : .45 }), make("text", { x: X(i) + (W - 3) / 2, y: 63, "text-anchor": "middle" , style: "font-size:11px" }, i + 1)); }
        const l = X(a) + 10, r = X(b) + 10; live.append(make("path", { d: `M${r},42 C${r},22 ${l},22 ${l},42`, fill: "none", stroke: C.loop, "stroke-width": 2.5 }), make("polygon", { points: path([[l, 43], [l - 5, 34], [l + 5, 34]]), fill: C.loop })); ends[0].setAttribute("cx", l - (a === b ? 6 : 0)); ends[1].setAttribute("cx", r + (a === b ? 6 : 0)); ring.setAttribute("x", MX + b * S - 2); ring.setAttribute("y", MY + a * S - 2);
        const bar = (y, t, u, c) => live.append(make("text", { x: 330, y: y - 7 }, t), make("rect", { x: 330, y, width: 26 * u, height: 22, rx: 4, fill: c }), make("text", { x: 338 + 26 * u, y: y + 16, class: "big" }, u.toFixed(2))); live.append(make("text", { x: 330, y: 140, class: "big" }, "Error on unseen text (loss, lower is better)")); bar(172, "every layer once", B0, C.once); bar(228, `layers ${a + 1} to ${b + 1} twice`, v, tint(v));
        live.append(make("text", { x: 330, y: 282 }, `As unsure as guessing among ${Math.round(Math.exp(v)).toLocaleString("en")} equally likely tokens;`), make("text", { x: 330, y: 299 }, `the untouched model: ${Math.round(Math.exp(B0))}.`)); [["harmless", B0], ["broken", B0 + 3]].forEach(([t, u], i) => live.append(make("rect", { x: 330 + i * 100, y: 322, width: 13, height: 13, rx: 3, fill: tint(u) }), make("text", { x: 349 + i * 100, y: 333 }, t)));
        say.innerHTML = a === 0 ? "<b>The first layer can't go twice.</b> It expects raw words and is handed finished thoughts." : v < 3.7 ? `<b>Hardly any damage, but no gain either.</b> These layers can read their own output, which makes them a good place to start training a loop.` : v < 4.5 ? "<b>Some damage.</b> Training might repair it, but a shorter span in the middle starts from a better place." : `<b>Broken.</b> ${b > 25 ? "The last layers turn thoughts into words, and words aren't what this loop expects as input." : "This loop hands its first layer something too different from what that layer knows."}`; };
      return listen(model, ["first", "last"], draw);
    } };
    """
    )
    _css = BASE_CSS
    first = traitlets.Int(3).tag(sync=True)
    last = traitlets.Int(28).tag(sync=True)


@app.class_definition(hide_code=True)
class Shapes(anywidget.AnyWidget):
    """Prelude, loop, coda: width is storage, area is work."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 250" }), say = div("say"), P = { ordinary: ["Ordinary", 0, 24, 1, 0], huginn: ["Huginn 3.5B", 2, 4, 32, 2], ouro: ["Ouro 1.4B", 0, 24, 4, 0], dory: ["Dory2.0 4B", 14, 24, 4, 14], glm: ["GLM-5.4", 26, 28, 2, 24] }, K = ["pre", "core", "passes", "coda"];
      const btn = Object.values(P).map(p => { const b = button(p[0], () => { K.forEach((k, i) => model.set(k, p[i + 1])); model.save_changes(); }); bar.append(b); return [p, b]; });
      const [kn, show] = knobs(model, [["pre", "Prelude", 0, 40, 1, v => v], ["core", "Loop", 1, 48, 1, v => v], ["passes", "Passes", 1, 32, 1, v => v], ["coda", "Coda", 0, 40, 1, v => v]]); box.append(bar, kn, svg, say); el.append(box);
      const draw = () => { show(); svg.replaceChildren(); const [p, c, t, q] = K.map(k => model.get(k)), n = p + c + q, w = Math.min(26, 700 / n), h = Math.min(26, 185 / t), cell = (i, r, color) => svg.append(make("rect", { x: 20 + i * w, y: 36 + r * h, width: Math.max(1.5, w - 1.5), height: Math.max(1.5, h - 1.5), rx: Math.min(3, w / 5, h / 5), fill: color }));
        for (let i = 0; i < p; i++) cell(i, 0, C.once); for (let r = 0; r < t; r++) for (let i = 0; i < c; i++) cell(p + i, r, C.loop); for (let i = 0; i < q; i++) cell(p + c + i, t - 1, C.once);
        [["prelude", 0, p], ["loop", p, c], ["coda", p + c, q]].forEach(([s, a, l]) => { if (l * w > 40) svg.append(make("text", { x: 20 + (a + l / 2) * w, y: 26, "text-anchor": "middle" }, s)); }); svg.append(make("text", { x: 20, y: 244 }, "One column per stored layer, one row per pass."));
        const runs = p + c * t + q; btn.forEach(([u, b]) => b.setAttribute("aria-pressed", [p, c, t, q].every((v, i) => v === u[i + 1])));
        say.innerHTML = `<b>${n} layers stored, ${runs} layer runs per token: ${(runs / n).toFixed(1)} times the work of one pass.</b> Each run normally keeps its own keys and values, so the text memory (KV cache) also holds ${runs} sets, not ${n}.` + (t === 1 ? " With one pass, this is just an ordinary transformer." : ""); };
      return listen(model, K, draw);
    } };
    """
    )
    _css = BASE_CSS
    pre = traitlets.Int(14).tag(sync=True)
    core = traitlets.Int(24).tag(sync=True)
    passes = traitlets.Int(4).tag(sync=True)
    coda = traitlets.Int(14).tag(sync=True)


@app.class_definition(hide_code=True)
class Whole(anywidget.AnyWidget):
    """All ideas at once: every box's answer after every pass, and a rule for stopping."""

    _esm = (
        BASE
        + MODEL
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), b1 = div("bar"), b2 = div("bar"), b3 = div("bar"), svg = make("svg", { viewBox: "0 0 740 300" }), say = div("say"), set = (k, v) => { model.set(k, v); model.save_changes(); };
      const P = { short: SHORT, long: LONG }, group = (bar, title, key, list) => { const s = document.createElement("span"); s.textContent = title; s.style.minWidth = "72px"; bar.append(s); return list.map(([v, t]) => { const b = button(t, () => set(key, v)); bar.append(b); return [key, v, b]; }); };
      const all = [...group(b1, "Puzzle", "notes", [[SHORT, "Short trails"], [LONG, "Long trails"]]), ...group(b2, "Loop", "kind", [["reread", "Re-reads every pass"], ["once", "Reads once"]]), ...group(b3, "Stop", "stop", [[false, "After 12 passes"], [true, "When no answer changed"]])]; b1.append(button("New puzzle", () => set("notes", puzzle(Math.floor(Math.random() * 1e6))))); box.append(b1, b2, b3, svg, say); el.append(box);
      const draw = () => { const notes = model.get("notes"), kind = model.get("kind"), T = 12, A = answers(notes, T, kind), W = walk(notes), key = JSON.stringify; all.forEach(([k, v, b]) => b.setAttribute("aria-pressed", key(model.get(k)) === key(v)));
        let end = T; if (model.get("stop")) for (let t = 1; t < T; t++) if (key(A[t]) === key(A[t - 1])) { end = t + 1; break; }
        const order = [...Array(16).keys()].sort((a, b) => W[a][1] - W[b][1] || a - b), w = 39, h = 18; svg.replaceChildren(make("text", { x: 78 + 8 * w, y: 296, "text-anchor": "middle" }, "one column per box, ordered by hops to its end")); order.forEach((i, c) => { const x = 78 + c * w; svg.append(make("text", { x: x + 17, y: 14, "text-anchor": "middle", class: "big" }, NAME[i]), make("text", { x: x + 17, y: 30, "text-anchor": "middle" }, W[i][1]));
          for (let t = 0; t < T; t++) { const y = 40 + t * (h + 2), on = t < end; svg.append(make("rect", { x, y, width: w - 4, height: h, rx: 4, fill: on ? (A[t][i] === W[i][0] ? C.good : C.bad) : "none", stroke: on ? "none" : "#8a8f98", "stroke-opacity": .3 })); if (on) svg.append(make("text", { x: x + 17, y: y + 13, "text-anchor": "middle", style: "fill:#fff;font-size:11px;font-weight:700" }, NAME[A[t][i]])); } });
        svg.append(make("text", { x: 66, y: 14, "text-anchor": "end" }, "box"), make("text", { x: 66, y: 30, "text-anchor": "end" }, "hops")); for (let t = 0; t < T; t++) svg.append(make("text", { x: 66, y: 53 + t * (h + 2), "text-anchor": "end" }, `pass ${t + 1}`));
        const right = A[end - 1].filter((v, i) => v === W[i][0]).length, far = Math.max(...W.map(v => v[1])); say.innerHTML = `<b>${right} of 16 right after ${end} passes.</b> The longest trail has ${far} hops. ` + (model.get("stop") ? `Stopping as soon as two passes agree saved ${T - end} of ${T} passes${kind === "once" ? ", and hid the weakness of this loop: it is stopped before it drifts away" : ""}.` : kind === "once" ? "This loop finds the answers, then drifts away from them. Extra passes hurt." : "The answers settle early, and the remaining passes only confirm them."); };
      return listen(model, ["notes", "kind", "stop"], draw);
    } };
    """
    )
    _css = BASE_CSS
    notes = traitlets.List(LONG).tag(sync=True)
    kind = traitlets.Unicode("once").tag(sync=True)
    stop = traitlets.Bool(False).tag(sync=True)
