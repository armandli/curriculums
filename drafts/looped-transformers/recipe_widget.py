

@app.class_definition(hide_code=True)
class Recipe(anywidget.AnyWidget):
    """Measured results of ten ways to fine-tune an ordinary two-block model into a looped one."""

    _esm = (
        BASE
        + "const RUNS = "
        + RECIPES
        + ";"
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 272" }), say = div("say"), set = (k, v) => { model.set(k, v); model.save_changes(); };
      const G = [["Passes in training", "count", [["fixed4", "always 4"], ["random", "random, 1 to 8"]]], ["Score the answer", "score", [["every", "after every pass"], ["last", "after the last pass"]]], ["Gradient through", "cut", [["2", "last 2 passes"], ["4", "last 4"], ["None", "all"]]]];
      const btn = G.flatMap(([t, k, L]) => { const bar = div("bar"), s = document.createElement("span"); s.textContent = t; s.style.minWidth = "128px"; bar.append(s); box.append(bar); return L.map(([v, u]) => { const b = button(u, () => set(k, v)); bar.append(b); return [k, v, b]; }); });
      box.append(svg, say); el.append(box); const X = t => 50 + (t - 1) * 42, Y = v => 228 - (v - .4) * 330, get = () => { const c = model.get("cut"), n = model.get("count"); return `${n}|${model.get("score")}|${n === "fixed4" && c === "4" ? "None" : c}`; };
      const draw = () => { const now = get(), R = RUNS[now]; btn.forEach(([k, v, b]) => b.setAttribute("aria-pressed", model.get(k) === v)); svg.replaceChildren(); const top = model.get("count") === "fixed4" ? 4 : 8;
        svg.append(make("rect", { x: top === 4 ? X(4) - 5 : X(1) - 5, y: 26, width: top === 4 ? 10 : X(8) - X(1) + 10, height: 202, fill: C.loop, "fill-opacity": .13, rx: 5 }), make("text", { x: 50, y: 16, class: "big" }, "Trails solved after fine-tuning"), make("text", { x: 690, y: 16, "text-anchor": "end" }, "shaded: pass counts seen in training"));
        [.4, .6, .8, 1].forEach(v => svg.append(make("line", { x1: 45, x2: 690, y1: Y(v), y2: Y(v), class: "grid" }), make("text", { x: 38, y: Y(v) + 4, "text-anchor": "end" }, `${Math.round(100 * v)}%`))); for (let t = 1; t <= 16; t++) svg.append(make("text", { x: X(t), y: 246, "text-anchor": "middle" }, t)); svg.append(make("text", { x: 370, y: 266, "text-anchor": "middle" }, "passes when tested"));
        Object.entries(RUNS).forEach(([k, v]) => { if (k !== now) svg.append(make("polyline", { points: path(v.map((y, i) => [X(i + 1), Y(y)])), fill: "none", stroke: C.plain, "stroke-opacity": .35, "stroke-width": 1.5 })); });
        svg.append(make("polyline", { points: path(R.map((y, i) => [X(i + 1), Y(y)])), fill: "none", stroke: C.loop, "stroke-width": 3.5 })); R.forEach((y, i) => svg.append(make("circle", { cx: X(i + 1), cy: Y(y), r: 4, fill: C.loop }))); const f = v => (100 * v).toFixed(1).replace("100.0", "100") + "%"; [3, 15].forEach(i => svg.append(make("text", { x: X(i + 1), y: Y(R[i]) + (R[i] > .97 ? 20 : -11), "text-anchor": "middle", class: "big halo" }, f(R[i]))));
        const best = now === "random|last|None"; say.innerHTML = `<b>${f(R[3])} at 4 passes, ${f(R[15])} at 16.</b> ` + (best ? "The sturdiest of the ten recipes: it still works at twice the passes it ever saw." : model.get("count") === "fixed4" ? "A model that always trained with 4 passes has no reason to behave well at 16." : model.get("cut") !== "None" ? "Cutting the gradient saves memory. But this loop has to plan ahead: early passes prepare what later ones need, and now nobody tells them." : "Scoring every pass lifts pass 1, but it also asks for answers that are still out of reach, and that teaches guessing."); };
      return listen(model, ["count", "score", "cut"], draw);
    } };
    """
    )
    _css = BASE_CSS
    count = traitlets.Unicode("fixed4").tag(sync=True)
    score = traitlets.Unicode("every").tag(sync=True)
    cut = traitlets.Unicode("2").tag(sync=True)
