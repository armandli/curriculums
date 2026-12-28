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
# title = "The Fourier transform and the FFT"
# summary = "Find the waves in a sound, derive the fast algorithm by hand, and build it in C++."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="The Fourier transform and the FFT")

with app.setup:
    import cmath
    import math
    import sys
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from marimo_learn import OrderingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: grey = samples, blue = even samples, orange = odd samples,
    # violet = the extra turn, green = results (frequencies), red = wrong.
    GREY, BLUE, ORANGE, VIOLET, GREEN, RED = (
        "#8a8f98", "#257de0", "#e8650a", "#8b5cf6", "#0f9d76", "#e5383b",
    )  # fmt: skip

    # Shared by the custom widgets. An arrow (a, b) points a to the right and b up.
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
    const C = { grey: "#8a8f98", even: "#257de0", odd: "#e8650a", turn: "#8b5cf6", out: "#0f9d76" };
    const arrow = (x, y, a, b, color, width = 2) => {
      const g = make("g"), len = Math.hypot(a, b), X = x + a, Y = y - b;
      if (len < 0.5) { g.append(make("circle", { cx: x, cy: y, r: 1.8, fill: color })); return g; }
      const h = Math.min(7, len * 0.5), t = Math.atan2(-b, a);
      const tip = s => `${X - h * Math.cos(t + s * 0.5)},${Y - h * Math.sin(t + s * 0.5)}`;
      g.append(make("line", { x1: x, y1: y, x2: X, y2: Y, stroke: color, "stroke-width": width }),
        make("polygon", { points: `${X},${Y} ${tip(1)} ${tip(-1)}`, fill: color }));
      return g;
    };
    const button = (text, act) => {
      const b = document.createElement("button"); b.textContent = text;
      b.addEventListener("click", act); return b;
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
    .bd .bar { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 8px; align-items: center; }
    """


@app.function(hide_code=True)
def turn(j, n):
    """The arrow w^j: j steps clockwise on a clock with n steps."""
    return cmath.exp(-2j * cmath.pi * j / n)


@app.function(hide_code=True)
def slow_dft(x):
    """The definition: turn every sample, add. n * n multiplications."""
    n = len(x)
    return [sum(x[i] * turn(i * k % n, n) for i in range(n)) for k in range(n)]


@app.function(hide_code=True)
def reversed_order(n):
    """Where the samples end up after splitting into even and odd until nothing is left to split."""
    order = [0]
    while len(order) < n:
        order = [2 * i for i in order] + [2 * i + 1 for i in order]
    return order


@app.function(hide_code=True)
def fast_fft(x, back=False, skip="", log=None):
    """The same steps as fft.hpp. `skip` removes one part; `log` receives every step."""
    a, n = [complex(v) for v in x], len(x)
    if skip != "check" and (n < 1 or n & (n - 1)):
        raise ValueError("length must be a power of 2")
    log = log or (lambda *_: None)
    turns = {}
    half = 1
    while half < n:
        step, w = turn(1, 2 * half), 1
        for j in range(half):
            turns[half + j] = w if skip == "table" else turn(j, 2 * half)
            w *= step
        half *= 2
    if skip == "turns":
        turns = dict.fromkeys(turns, 1)
    if back and skip != "back":
        turns = {k: v.conjugate() for k, v in turns.items()}
    log("make_turns", "Prepare the turns once, before any signal arrives.", a, ())
    bits = max(n.bit_length() - 1, 0)
    pairs = []
    for i in range(n):
        r = int(format(i, f"0{bits}b")[::-1], 2) if bits else 0
        if i < r < n:
            pairs.append((i, r))
    listed = ", ".join(f"{i}↔{r}" for i, r in pairs[:4]) or "none"
    log("make_swaps", f"List the places to swap: {listed}.", a, ())
    if skip != "reorder":
        for i, r in pairs:
            a[i], a[r] = a[r], a[i]
            log("reorder", f"Swap places {i} and {r}.", a, (i, r))
    half = 1
    while half < n:
        quiet = half < 4 <= n  # fft.hpp does the first two stages together, in join_four
        for start in range(0, n, 2 * half):
            for j in range(half):
                p, q = start + j, start + j + half
                e, o = a[p], a[q] * turns[half + j]
                a[p], a[q] = e + o, e - o
                if not quiet:
                    log("join", f"Turn place {q} by {j} of {2 * half} steps, then add and subtract.", a, (p, q))
        half *= 2
        if half == 4 and quiet:
            for start in range(0, n, 4):
                log("join_four", f"Places {start} to {start + 3}: two stages, no multiplication.", a, range(start, start + 4))
    if back and skip != "scale":
        a = [v / n for v in a]
    return a


@app.function(hide_code=True)
def convolve(a, b):
    """Multiply two polynomials, given as lists of coefficients."""
    size = len(a) + len(b) - 1
    n = 1
    while n < size:
        n *= 2
    z = [complex(p, q) for p, q in zip(a + [0] * (n - len(a)), b + [0] * (n - len(b)), strict=True)]
    squares = [v * v for v in fast_fft(z)]
    return [v.imag / 2 for v in fast_fft(squares, back=True)[:size]]


@app.class_definition(hide_code=True)
class Winder(anywidget.AnyWidget):
    """Eight samples to drag, turned by the chosen frequency and added tip to tail."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const svg = make("svg", { viewBox: "0 0 740 400", class: "ft-wind" });
      const bar = document.createElement("div"); bar.className = "bar";
      const sets = { "Two waves": [2, 2.1, -1, -0.7, -2, -2.1, 1, 0.7], "One wave": [2, 1.4, 0, -1.4, -2, -1.4, 0, 1.4],
        "One click": [0, 0, 3, 0, 0, 0, 0, 0], "All equal": [2, 2, 2, 2, 2, 2, 2, 2] };
      Object.entries(sets).forEach(([name, x]) => bar.append(button(name, () => {
        model.set("x", x); model.save_changes(); })));
      const art = make("g"), spec = make("g"), dots = make("g"); svg.append(art, spec, dots);
      root.append(bar, svg); el.append(root);
      const px = n => 52 + n * 45, py = v => 95 - v * 24;
      const grips = model.get("x").map((_, n) => {
        const c = make("circle", { r: 8, class: "handle", fill: C.grey, tabindex: 0, role: "slider",
          "aria-label": `sample ${n}` });
        const set = v => {
          model.set("x", model.get("x").map((old, i) => i === n ? +clamp(v, -3, 3).toFixed(1) : old));
          model.save_changes();
        };
        follow(svg, c, (_, y) => set((95 - y) / 24));
        arrows(c, (a, b) => set(model.get("x")[n] + (a + b) / 5));
        dots.append(c); return c;
      });
      const bins = model.get("x").map((_, k) => {
        const g = make("g", { tabindex: 0, role: "button", "aria-label": `frequency ${k}`, style: "cursor:pointer" });
        const pick = () => { model.set("k", k); model.save_changes(); };
        g.addEventListener("click", pick);
        g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
        spec.append(g); return g;
      });
      const draw = () => {
        const x = model.get("x"), k = model.get("k"), view = model.get("view"); if (!view.size) return;
        art.replaceChildren(make("line", { x1: 36, x2: 385, y1: 95, y2: 95, class: "axis" }),
          make("text", { x: 36, y: 14 }, "8 samples of a sound (drag the dots)"),
          make("text", { x: 440, y: 14 }, `each arrow turned ${k} × 45° more than the last`));
        const wave = [];
        for (let t = 0; t <= 7.3; t += 0.05) wave.push([px(t), py(2 * Math.cos(2 * Math.PI * k * t / 8))]);
        art.append(make("polyline", { points: path(wave), fill: "none", stroke: C.out, "stroke-opacity": .45,
          "stroke-width": 1.5, "stroke-dasharray": "4 4" }));
        x.forEach((v, n) => {
          art.append(make("line", { x1: px(n), x2: px(n), y1: 95, y2: py(v), stroke: C.grey, "stroke-width": 5 }),
            make("text", { x: px(n), y: 188, "text-anchor": "middle" }, n));
          grips[n].setAttribute("cx", px(n)); grips[n].setAttribute("cy", py(v)); grips[n].setAttribute("aria-valuenow", v);
        });
        // Tip to tail, scaled to fit the box.
        const at = [[0, 0]];
        view.turned.forEach(([a, b]) => at.push([at.at(-1)[0] + a, at.at(-1)[1] + b]));
        const [xs, ys] = [0, 1].map(i => at.map(p => p[i]));
        const [lx, hx, ly, hy] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
        const s = Math.min(270 / Math.max(hx - lx, 1), 300 / Math.max(hy - ly, 1), 45);
        const ox = 580 - s * (lx + hx) / 2, oy = 200 + s * (ly + hy) / 2;
        at.slice(0, -1).forEach((p, n) => art.append(arrow(ox + s * p[0], oy - s * p[1],
          s * view.turned[n][0], s * view.turned[n][1], C.grey, 3)));
        art.append(arrow(ox, oy, s * at[8][0], s * at[8][1], C.out, 5),
          make("circle", { cx: ox, cy: oy, r: 4, fill: C.out }),
          make("text", { x: 580, y: 385, "text-anchor": "middle", class: "big" }, `total arrow: length ${view.size[k].toFixed(1)}`));
        const top = Math.max(8, ...view.size);
        bins.forEach((g, i) => {
          const h = 110 * view.size[i] / top;
          g.replaceChildren(make("rect", { x: px(i) - 20, y: 222, width: 40, height: 150, fill: i === k ? "#0f9d7622" : "transparent", rx: 5 }),
            make("rect", { x: px(i) - 13, y: 350 - h, width: 26, height: Math.max(h, 1.5), rx: 3, fill: C.out }),
            make("text", { x: px(i), y: 344 - h, "text-anchor": "middle" }, view.size[i].toFixed(1)),
            make("text", { x: px(i), y: 366, "text-anchor": "middle" }, i));
        });
        art.append(make("text", { x: 36, y: 212 }, "length of the total, for every frequency k (click one)"),
          make("text", { x: 210, y: 392, "text-anchor": "middle" }, "frequency k: full turns during the 8 samples"));
      };
      return listen(model, ["view", "x", "k"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    x = traitlets.List([2, 2.1, -1, -0.7, -2, -2.1, 1, 0.7]).tag(sync=True)
    k = traitlets.Int(1).tag(sync=True)
    view = traitlets.Dict().tag(sync=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._show()

    @traitlets.observe("x", "k")
    def _changed(self, _):
        self._show()

    def _show(self):
        turned = [v * turn(n * self.k, 8) for n, v in enumerate(self.x)]
        self.view = {
            "turned": [[v.real, v.imag] for v in turned],
            "size": [abs(v) for v in slow_dft(self.x)],
        }


@app.class_definition(hide_code=True)
class Clocks(anywidget.AnyWidget):
    """The 8 x 8 table of turns, regrouped until half of it is redundant."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd ck";
      const svg = make("svg", { viewBox: "0 0 470 415", class: "ft-clock" });
      const side = document.createElement("div"); side.className = "side"; root.append(svg, side); el.append(root);
      const steps = [
        ["The full table", "Row k, column n: turn sample n by k × n steps of 45°.", "8 × 8", 64],
        ["1. Even samples left, odd right", "Only the order of the columns changes.", "8 × 8", 64],
        ["2. The left half repeats", "4 rows further down, an even sample turns by whole circles more: nothing changes.", "16 + 32", 48],
        ["3. The right half is the left half, turned", "Take one turn (violet) out of each row. What stays is the blue table again, so its lower half is a copy too.", "16 + 16 + 8", 40],
        ["4. The lower turns are opposites", "Half a circle further: the same arrow with a minus sign.", "16 + 16 + 4", 36]];
      const nav = document.createElement("div"), text = document.createElement("div"); nav.className = "bar";
      const go = d => { model.set("stage", clamp(model.get("stage") + d, 0, 4)); model.save_changes(); };
      const back = button("← Back", () => go(-1)), next = button("Next →", () => go(1));
      nav.append(back, next); side.append(nav, text);
      const Y = k => 44 + k * 44, plain = n => 48 + n * 50;
      const sorted = n => n % 2 ? 276 + (n - 1) / 2 * 46 : 38 + n / 2 * 46;
      const put = (node, x, y) => { node.style.transform = `translate(${x}px, ${y}px)`; };
      const cells = [], heads = [], turns = [];
      let over = null;
      for (let n = 0; n < 8; n++) {
        const t = make("text", { class: "big mv", "text-anchor": "middle" }, n); svg.append(t); heads.push(t);
        for (let k = 0; k < 8; k++) {
          const g = make("g", { class: "mv" }), hand = make("g", { class: "mv" }), color = n % 2 ? C.odd : C.even;
          hand.append(arrow(0, 0, 15, 0, color, 2.5));
          g.append(make("circle", { r: 18, fill: color, "fill-opacity": .1, stroke: color, "stroke-opacity": .5 }), hand);
          g.addEventListener("pointerenter", () => { over = [k, n]; draw(); });
          svg.append(g); cells.push({ g, hand, k, n });
        }
      }
      for (let k = 0; k < 8; k++) {
        svg.append(make("text", { x: 8, y: Y(k) + 5 }, k));
        const g = make("g", { class: "mv" }), hand = make("g"); hand.append(arrow(0, 0, 15, 0, C.turn, 2.5));
        hand.setAttribute("transform", `rotate(${45 * k})`);
        g.append(make("circle", { r: 18, fill: C.turn, "fill-opacity": .12, stroke: C.turn }), hand);
        const minus = make("text", { class: "big", x: -28, y: 5 }, "−"); g.append(minus);
        svg.append(g); turns.push({ g, minus });
        put(g, 230, Y(k));
      }
      svg.append(make("text", { x: 230, y: 408, "text-anchor": "middle" }, "columns: sample n · rows: frequency k"));
      const draw = () => {
        const s = model.get("stage"), x = s ? sorted : plain;
        heads.forEach((h, n) => put(h, x(n), 16));
        cells.forEach(({ g, hand, k, n }) => {
          put(g, x(n), Y(k));
          hand.style.transform = `rotate(${45 * k * (s >= 3 && n % 2 ? n - 1 : n)}deg)`;
          g.style.opacity = k > 3 && (n % 2 ? s >= 3 : s >= 2) ? .16 : 1;
        });
        turns.forEach(({ g, minus }, k) => {
          g.style.opacity = s < 3 ? 0 : s === 4 && k > 3 ? .3 : 1;
          minus.style.display = s === 4 && k > 3 ? "" : "none";
        });
        back.disabled = s === 0; next.disabled = s === 4;
        const [title, why, sum, total] = steps[s];
        let hint = "Point at a clock to read it.";
        if (over && s < 3) {
          const [k, n] = over, t = k * n;
          hint = `Row ${k}, column ${n}: ${k} × ${n} = ${t} steps${t > 7 ? `, the same as ${t % 8}` : ""}.`;
        }
        text.innerHTML = `<b>${title}</b><p>${why}</p><p>Multiplications: ${sum} = <b>${total}</b></p><p class="dim">${s < 3 ? hint : "Pale clocks are never computed."}</p>`;
      };
      return listen(model, ["stage"], draw);
    }
    export default { render };
    """
    )
    _css = (
        BASE_CSS
        + """
    .ck { display: flex; flex-wrap: wrap; gap: 12px 26px; }
    .ck svg { flex: 0 1 470px; width: 470px; }
    .ck .side { flex: 1 1 220px; max-width: 300px; line-height: 1.5; }
    .ck .dim { opacity: .7; }
    .ck button:disabled { opacity: .35; }
    .mv { transition: transform .7s, opacity .7s; }
    @media (prefers-reduced-motion: reduce) { .mv { transition: none; } }
    """
    )
    stage = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Network(anywidget.AnyWidget):
    """The whole 8-sample FFT. Click a node to see everything that feeds it."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const svg = make("svg", { viewBox: "0 0 740 420", class: "ft-net" }); root.append(svg); el.append(root);
      const px = s => 70 + s * 200, py = p => 48 + p * 47;
      const draw = () => {
        const { vals, order } = model.get("view"), [S, P] = model.get("pick"); if (!vals) return;
        const lit = new Set([`${S},${P}`]);
        for (let s = S; s > 0; s--) for (let p = 0; p < 8; p++) if (lit.has(`${s},${p}`)) {
          lit.add(`${s - 1},${p}`); lit.add(`${s - 1},${p ^ (1 << (s - 1))}`);
        }
        svg.replaceChildren();
        ["samples, reordered", "size 2", "size 4", "size 8: the answer"].forEach((t, s) =>
          svg.append(make("text", { x: px(s), y: 16, "text-anchor": "middle" }, t)));
        for (let s = 1; s <= 3; s++) for (let p = 0; p < 8; p++) {
          const half = 1 << (s - 1), low = p & ~half, high = p | half;
          for (const from of [low, high]) {
            const on = lit.has(`${s},${p}`);
            svg.append(make("line", { x1: px(s - 1) + 18, y1: py(from), x2: px(s) - 18, y2: py(p),
              stroke: from === low ? C.even : C.odd, "stroke-width": on ? 2.5 : 1.2, "stroke-opacity": on ? .95 : .18 }));
          }
          const j = p & (half - 1);
          if (p & half && s > 1 && j) svg.append(make("text", { x: px(s - 1) + 24, y: py(p) + 17,
            style: `fill:${C.turn};font-weight:700`, opacity: lit.has(`${s - 1},${p}`) && S >= s ? 1 : .35 },
            `turn ${j}/${2 * half}`));
        }
        vals.forEach((column, s) => {
          const big = Math.max(...column.map(v => Math.hypot(...v)), 1e-9);
          column.forEach(([a, b], p) => {
            const on = lit.has(`${s},${p}`), me = s === S && p === P;
            const color = s === 3 ? C.out : s === 0 ? C.grey : C.even;
            const g = make("g", { opacity: on ? 1 : .35, tabindex: 0, role: "button", style: "cursor:pointer",
              "aria-label": `stage ${s}, place ${p}` });
            const pick = () => { model.set("pick", [s, p]); model.save_changes(); };
            g.addEventListener("click", pick);
            g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
            g.append(make("circle", { cx: px(s), cy: py(p), r: 17, class: "node", stroke: me ? "#8b5cf6" : color, "stroke-width": me ? 4 : 1.5 }),
              arrow(px(s), py(p), 14 * a / big, 14 * b / big, color, 2.5));
            if (s === 0) g.append(make("text", { x: 42, y: py(p) + 5, "text-anchor": "end", class: "big" }, `x${order[p]}`));
            if (s === 3) g.append(make("text", { x: 696, y: py(p) + 5, class: "big" }, `X${p}`));
            svg.append(g);
          });
        });
      };
      return listen(model, ["view", "pick"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS + ".bd .node { fill: light-dark(#fff, #181c1a); }"
    x = traitlets.List([0] * 8).tag(sync=True)
    pick = traitlets.List([2, 1]).tag(sync=True)
    view = traitlets.Dict().tag(sync=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        order = reversed_order(8)
        # Each group of places holds the transform of its samples, taken in their natural order.
        columns = [
            [
                v
                for i in range(0, 8, size)
                for v in slow_dft([self.x[n] for n in sorted(order[i : i + size])])
            ]
            for size in (1, 2, 4, 8)
        ]
        self.view = {
            "order": order,
            "vals": [[[complex(v).real, complex(v).imag] for v in col] for col in columns],
        }


@app.class_definition(hide_code=True)
class Splits(anywidget.AnyWidget):
    """Cards dealt into even and odd, again and again."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const bar = document.createElement("div"); bar.className = "bar";
      const svg = make("svg", { class: "ft-split" }); root.append(bar, svg); el.append(root);
      const save = (k, v) => { model.set(k, v); model.save_changes(); };
      const split = button("Split every group: even | odd", () => save("stage", model.get("stage") + 1));
      const again = button("Start again", () => save("stage", 0));
      const sizes = [8, 16].map(n => button(`${n} samples`, () => { model.set("stage", 0); save("n", n); }));
      bar.append(split, again, ...sizes);
      let cards = [], built = 0, foot;
      const build = n => {
        built = n; cards = []; svg.replaceChildren();
        const bits = Math.log2(n), H = 78, step = (n > 8 ? 700 : 710) / n;
        svg.setAttribute("viewBox", `0 0 740 ${(bits + 1) * H + 26}`);
        let rows = [[...Array(n).keys()]];
        for (let s = 0; s < bits; s++) {
          const size = n >> s, next = [];
          for (let i = 0; i < n; i += size) {
            const group = rows[s].slice(i, i + size);
            next.push(...group.filter((_, j) => j % 2 === 0), ...group.filter((_, j) => j % 2 === 1));
          }
          rows.push(next);
        }
        const X = (s, p) => 370 + step * (p + .5 - n / 2) + (Math.floor(p / (n >> s)) - ((1 << s) - 1) / 2) * (n > 8 ? 2 : 4);
        rows.forEach((row, s) => row.forEach((v, p) => {
          const g = make("g", { class: "mv" }), w = step - (n > 8 ? 9 : 26);
          const from = s ? rows[s - 1].indexOf(v) : p;
          const last = s ? (v >> (s - 1)) & 1 : null, color = last === null ? C.grey : last ? C.odd : C.even;
          if (s) svg.append(cards[cards.push({ line: make("line", { class: "mv", x1: X(s - 1, from), x2: X(s, p),
            y1: s * H - 20, y2: s * H + 8, stroke: color, "stroke-opacity": .5 }), s }) - 1].line);
          g.append(make("rect", { x: -w / 2, y: 0, width: w, height: 50, rx: 7, fill: color, "fill-opacity": .16, stroke: color }),
            make("text", { y: 21, "text-anchor": "middle", class: "big" }, v));
          const code = v.toString(2).padStart(bits, "0"), t = make("text", { y: 40, "text-anchor": "middle" });
          [...code].forEach((d, i) => {
            const used = bits - i <= s;
            const span = make("tspan", used ? { style: `fill:${d === "1" ? C.odd : C.even};font-weight:800` } : {}, d);
            t.append(span);
          });
          g.append(t); svg.append(g);
          cards.push({ g, s, to: [X(s, p), s * H + 8], from: [X(Math.max(s - 1, 0), from), Math.max(s - 1, 0) * H + 8] });
        }));
        foot = make("g", { class: "mv" });
        rows[bits].forEach((_, p) => foot.append(make("text", { x: X(bits, p), y: bits * H + 78, "text-anchor": "middle" },
          p.toString(2).padStart(bits, "0"))));
        svg.append(foot);
      };
      const draw = () => {
        const n = model.get("n"), stage = model.get("stage"), bits = Math.log2(n);
        if (n !== built) build(n);
        cards.forEach(c => {
          const on = c.s <= stage;
          if (c.line) { c.line.style.opacity = on ? 1 : 0; return; }
          const [x, y] = on ? c.to : c.from;
          c.g.style.transform = `translate(${x}px, ${y}px)`; c.g.style.opacity = on ? 1 : 0;
        });
        foot.style.opacity = stage === bits ? 1 : 0;
        split.disabled = stage >= bits; again.disabled = stage === 0;
        sizes.forEach((b, i) => b.setAttribute("aria-pressed", n === [8, 16][i]));
      };
      return listen(model, ["n", "stage"], draw);
    }
    export default { render };
    """
    )
    _css = (
        BASE_CSS
        + """
    .bd button:disabled { opacity: .35; }
    .mv { transition: transform .6s, opacity .6s; }
    @media (prefers-reduced-motion: reduce) { .mv { transition: none; } }
    """
    )
    n = traitlets.Int(8).tag(sync=True)
    stage = traitlets.Int(1).tag(sync=True)


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def show(v):
    """A complex number in short form."""
    a, b = round(v.real, 1) + 0.0, round(v.imag, 1) + 0.0
    if not b:
        text = f"{a:g}"
    elif not a:
        text = f"{b:g}i"
    else:
        text = f"{a:g} {'+' if b > 0 else '-'} {abs(b):g}i"
    return text.replace("-", "−")


@app.function(hide_code=True)
def draw_places(values, hot=(), color=GREEN):
    """The array as a row of boxes, each with its number drawn as an arrow."""
    big = max((abs(v) for v in values), default=1) or 1
    parts = []
    for i, v in enumerate(values):
        x, a, b = 46 + i * 92, 26 * v.real / big, 26 * v.imag / big
        on = i in hot
        parts.append(
            f'<rect x="{x - 42}" y="18" width="84" height="82" rx="8" fill="{VIOLET if on else GREY}" '
            f'fill-opacity="{0.16 if on else 0.06}" stroke="{VIOLET if on else GREY}" stroke-width="{2.5 if on else 1}"/>'
            f'<line x1="{x}" y1="52" x2="{x + a:.1f}" y2="{52 - b:.1f}" stroke="{color}" stroke-width="3.5"/>'
            f'<circle cx="{x}" cy="52" r="3" fill="{color}"/>'
            f'<text x="{x}" y="93" text-anchor="middle" font-size="12" fill="currentColor">{show(v)}</text>'
            f'<text x="{x}" y="12" text-anchor="middle" font-size="12" fill="{GREY}">{i}</text>'
        )
    return mo.Html(
        f'<svg viewBox="0 0 740 104" style="width:100%;max-width:740px;font-family:system-ui">{"".join(parts)}</svg>'
    )


@app.function(hide_code=True)
def run_reader_code(source, name, calls, limit=2000):
    """Run the reader's function on each set of arguments; stops endless loops."""
    scope, steps = {"turn": turn}, 0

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
        return [scope[name](*args) for args in calls]
    finally:
        sys.settrace(previous)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # The Fourier transform and the FFT

    The **Fourier transform** finds which waves are hidden in a signal. The **fast Fourier transform**
    (FFT) gets the same numbers, for long signals thousands of times sooner. We derive it, then build
    it in C++.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Turn<br/>and add"] -->|"put all turns<br/>in a table"| B["2. Half of it<br/>is a copy"]
        B -->|"the rest is a<br/>smaller table"| C["3. Split<br/>again"]
        C -->|"without<br/>recursion"| D["4. Unroll"]
        D -->|"each idea is<br/>one function"| E["5. C++"]
    """)
    return


@app.cell(hide_code=True)
def _():
    angle = mo.ui.slider(0, 360, 15, value=45, label="turn by (degrees, clockwise)", show_value=True)
    halvings = mo.ui.slider(0, 20, 1, value=3, label="number of halvings", show_value=True)
    return angle, halvings


@app.cell(hide_code=True)
def _(angle, halvings):
    _w = cmath.exp(-1j * math.radians(angle.value))
    _a, _b = 2 + 1j, (2 + 1j) * _w

    def _arrow(v, color):
        x, y = 110 + 40 * v.real, 110 - 40 * v.imag
        return (
            f'<line x1="110" y1="110" x2="{x:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="4"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"/>'
        )

    _plane = mo.Html(
        '<svg viewBox="0 0 220 220" width="220">'
        f'<path d="M10 110H210M110 10V210" stroke="{GREY}" stroke-opacity=".5"/>'
        f'<circle cx="110" cy="110" r="{40 * abs(_a):.1f}" fill="none" stroke="{GREY}" stroke-dasharray="3 5"/>'
        f"{_arrow(_a, GREY)}{_arrow(_b, VIOLET)}</svg>"
    )
    mo.accordion(
        {
            "Optional refresher: complex numbers are arrows": mo.vstack(
                [
                    mo.md(
                        r"$a + bi$ is an arrow: $a$ to the right, $b$ up, and $i \cdot i = -1$. Adding puts arrows tip to "
                        r"tail. Multiplying by an arrow of length 1 only **turns**."
                    ),
                    angle,
                    mo.hstack(
                        [
                            _plane,
                            mo.vstack(
                                [
                                    mo.md(f"grey: {show(_a)}"),
                                    mo.md(
                                        f"violet: ({show(_a)}) × ({_w.real:.2f} "
                                        f"{'+' if _w.imag >= 0 else '−'} {abs(_w.imag):.2f}i) = **{show(_b)}**"
                                    ),
                                    mo.md("The *mirror* of $a+bi$ is $a-bi$."),
                                ]
                            ),
                        ],
                        justify="start",
                        align="center",
                    ),
                ]
            ),
            "Optional refresher: the sum sign": mo.md(
                r"""
                $\displaystyle\sum_{n=0}^{3} x_n$ means $x_0 + x_1 + x_2 + x_3$: let $n$ run from the lower number to
                the upper one and add. We may add in any order, so also $(x_0 + x_2) + (x_1 + x_3)$.
                """
            ),
            "Optional refresher: logarithms count halvings": mo.vstack(
                [
                    halvings,
                    mo.md(
                        f"{2**halvings.value:,} halved {halvings.value} times gives 1, so "
                        rf"$\log_2 {2**halvings.value} = {halvings.value}$. Huge numbers have small logarithms."
                    ),
                ]
            ),
            "Optional refresher: binary numbers": mo.md(
                "In binary, places count 1, 2, 4, 8...: 6 = 4 + 2 is `110`. The **last digit** tells even (0) "
                "or odd (1). Dropping it halves the number: `110` → `11` is 6 → 3."
            ),
            "Optional refresher: the C++ used here": mo.md("""
            | C++ | Meaning |
            | :--- | :--- |
            | `std::complex<double>` | a complex number: two decimals |
            | `std::vector<T>` | a list that owns its memory |
            | `std::span<T>` | a view of someone else's list: nothing is copied |
            | `Complex* a`, `a + half` | the place of the first number, and `half` places later |
            | `template <bool Back>` | the compiler writes two versions, forward and back |
            | `const` after a function | calling it doesn't change the object |
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Turn and add

    Is there a wave of frequency $k$ in this sound? Treat each sample as an arrow, turn each one a bit
    more than the last, and add. **Click the frequencies**: matching ones line the arrows up.
    """)
    return


@app.cell(hide_code=True)
def _():
    winder = mo.ui.anywidget(Winder())
    return (winder,)


@app.cell(hide_code=True)
def _(winder):
    _k, _sizes = winder.value["k"], winder.value["view"]["size"]
    _x = slow_dft(winder.value["x"])[_k]
    _top = max(_sizes)
    _strong = [i for i, v in enumerate(_sizes) if v > 0.5 * _top and v > 0.5]
    if _top < 0.5:
        _say = "Silence: every total is zero."
    elif len(_strong) == 8 and max(_sizes) - min(_sizes) < 0.3:
        _say = "**All frequencies are equally strong.** A single click contains every wave."
    elif _strong == [0]:
        _say = "**Only frequency 0.** A constant sound doesn't wiggle at all."
    else:
        _say = "**Strongest: " + ", ".join(map(str, _strong)) + ".**"
    _twin = (
        f" Frequency {8 - _k} has the same length as {_k}: turning {8 - _k} × 45° one way is turning "
        f"{_k} × 45° the other way, so for ordinary sounds it adds nothing new."
        if _k and _top >= 0.5
        else ""
    )
    mo.vstack(
        [
            winder,
            mo.md(
                rf"""$$X_{{{_k}}} = \sum_{{n=0}}^{{7}} x_n\, w^{{{_k}n}} = {show(_x).replace("−", "-")}
                \qquad w = \text{{one clockwise step, }} \tfrac18 \text{{ of a circle}}$$"""
            ),
            mo.callout(mo.md(_say + _twin), kind="info"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                r"This is the **discrete Fourier transform** (DFT): $X_k = \sum_n x_n w^{kn}$, with $N$ samples and "
                r"$w$ a turn of $1/N$ circle, so $w^N = 1$."
            ),
            mo.ui.tabs(
                {
                    "Nothing is lost": proof(
                        [
                            (r"S = 1 + v + v^2 + \dots + v^{N-1}, \quad v = w^{d}", "add N evenly turned arrows"),
                            (r"v\,S = v + v^2 + \dots + v^{N} = S", "turn them all once: v^N = 1, so the same arrows"),
                            (r"S = 0 \;\text{ unless } v = 1, \;\text{ then } S = N", "only the zero arrow looks the same after a turn; N ones add to N"),
                            (r"\sum_k X_k\,w^{-km} = \sum_n x_n \sum_k w^{k(n-m)}", "turn the results backwards and add; swap the sums"),
                            (r"x_m = \frac{1}{N}\sum_k X_k\,w^{-km}", "only n = m survives, N times: the samples are back"),
                        ]
                    ),
                    "From a curve to samples": proof(
                        [
                            (r"X(f) = \int x(t)\,e^{-2\pi i f t}\,dt", "the Fourier transform of a curve: turn f times a second, add all"),
                            (r"\approx \sum_n x(n\Delta)\,e^{-2\pi i f n \Delta}\,\Delta", "a computer has samples, one every Δ seconds"),
                            (r"f = \frac{k}{N\Delta}", "ask for k full turns during the recording"),
                            (r"\approx \Delta \sum_n x_n\,e^{-2\pi i k n / N} = \Delta\,X_k", "Δ cancels in the exponent: our sum"),
                        ]
                    ),
                    "What is e to the i?": mo.md(
                        r"""
                        $e^{-2\pi i\,t}$ is short for the arrow of length 1 after $t$ clockwise circles:
                        $\cos(2\pi t) - i \sin(2\pi t)$. Our step is $w = e^{-2\pi i/N}$.
                        """
                    ),
                }
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Half of the table is a copy

    Section 1 needs one turn for each sample and frequency: $N \times N$ multiplications. Put all the turns
    in one table and **press Next** to see how much of it repeats.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Clocks())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                r"**The same in symbols.** $E$ is the transform of the even samples, $O$ of the odd ones, each half as long."
            ),
            proof(
                [
                    (r"X_k = \sum_n x_n\,w^{kn}", "the definition"),
                    (r"X_k = \sum_{\text{even } n} x_n\,w^{kn} + \sum_{\text{odd } n} x_n\,w^{kn}", "even columns left, odd columns right"),
                    (r"\text{even: } \sum_m x_{2m}\,(w^2)^{mk} = E_k", "n = 2m; w² is one step on a clock with N/2 steps, so this is a smaller transform"),
                    (r"\text{odd: } w^k \sum_m x_{2m+1}\,(w^2)^{mk} = w^k O_k", "n = 2m + 1: first take one turn out of the row"),
                    (r"X_k = E_k + w^k\,O_k", "two smaller transforms, joined by one turn"),
                    (r"E_{k+N/2} = E_k, \qquad O_{k+N/2} = O_k", "N/2 rows further: whole circles, a copy"),
                    (r"w^{k+N/2} = -w^k", "but the turn itself gains half a circle"),
                    (r"X_{k+N/2} = E_k - w^k\,O_k", "so the lower half costs no new multiplication"),
                ]
            ),
            mo.callout(
                mo.md(
                    r"**The butterfly.** One turn gives two results: $\;X_k = E_k + w^k O_k\;$ and "
                    r"$\;X_{k+N/2} = E_k - w^k O_k$."
                ),
                kind="success",
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Split again and again

    $E$ and $O$ are Fourier transforms too, so the same trick works on them, until one sample is left:
    its transform is itself. **Click any node** to see what feeds it.
    """)
    return


@app.cell(hide_code=True)
def _(winder):
    network = mo.ui.anywidget(Network(x=winder.value["x"]))
    return (network,)


@app.cell(hide_code=True)
def _(network):
    _s, _p = network.value["pick"]
    _vals = [[complex(*v) for v in col] for col in network.value["view"]["vals"]]
    _order = network.value["view"]["order"]
    _size = 2**_s
    _start = _p - _p % _size
    _group = ", ".join(str(n) for n in sorted(_order[_start : _start + _size]))
    if _s == 0:
        _say = f"This is just sample {_order[_p]}: **{show(_vals[0][_p])}**."
    else:
        _half = _size // 2
        _j = _p % _half
        _low, _high = _start + _j, _start + _j + _half
        _sign = "+" if _p == _low else "−"
        _turned = "" if _j == 0 else f" turned by {_j}/{_size} of a circle"
        _say = (
            f"**Frequency {_p % _size} of the {_size} samples {_group}** = {show(_vals[_s - 1][_low])} "
            f"{_sign} ({show(_vals[_s - 1][_high])}{_turned}) = **{show(_vals[_s][_p])}**."
        )
    mo.vstack(
        [
            network,
            mo.callout(mo.md(_say), kind="info"),
            mo.md(
                "*Arrows inside the nodes are the values for your sound from section 1. Blue lines bring $E$, orange "
                "lines bring $O$. Each crossing pair is one butterfly: 12 in total.*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    power = mo.ui.slider(3, 30, 1, value=20, label="number of samples: 2 to the power", show_value=True)
    return (power,)


@app.cell(hide_code=True)
def _(power):
    _n = 2**power.value
    _slow, _fast = _n * _n, _n // 2 * power.value

    def _time(count):
        t = count / 1e9
        for unit, size in (("years", 3.156e7), ("days", 86400), ("hours", 3600), ("minutes", 60), ("seconds", 1)):
            if t >= size:
                return f"{t / size:,.1f} {unit}"
        return f"{t * 1e3:.2g} ms" if t >= 1e-3 else f"{t * 1e6:.2g} µs"

    _data = pd.DataFrame(
        [
            {"samples": 2**p, "multiplications": float(v), "method": m}
            for p in range(3, 31)
            for m, v in (("table: N²", 4**p), ("FFT: N/2 · log₂N", 2 ** (p - 1) * p))
        ]
    )
    _axis = alt.Axis(tickCount=6, labelExpr="'10^' + round(log(datum.value) / LN10)")
    _log = alt.Scale(type="log")
    _base = alt.Chart(_data).encode(
        x=alt.X("samples:Q", scale=_log, axis=_axis),
        y=alt.Y("multiplications:Q", scale=_log, axis=_axis),
        color=alt.Color(
            "method:N",
            title=None,
            scale=alt.Scale(domain=["table: N²", "FFT: N/2 · log₂N"], range=[GREY, GREEN]),
            legend=alt.Legend(orient="top"),
        ),
    )
    _dots = _base.transform_filter(alt.datum.samples == _n).mark_circle(size=130, opacity=1)
    mo.vstack(
        [
            power,
            (_base.mark_line(strokeWidth=3) + _dots).properties(width=560, height=220),
            mo.md(
                f"""
                | For {_n:,} samples | Multiplications | At one billion a second |
                | :--- | :--- | :--- |
                | table | {_slow:,} | {_time(_slow)} |
                | FFT | {_fast:,} | **{_time(_fast)}** |
                """
            ),
            proof(
                [
                    (r"T(N) = 2\,T(N/2) + \frac N2", "two halves, plus one multiplication per butterfly"),
                    (r"\frac{T(N)}{N} = \frac{T(N/2)}{N/2} + \frac12", "divide by N: each halving adds ½"),
                    (r"\frac{T(N)}{N} = \frac12 \log_2 N", "log₂ N halvings until one sample is left, which costs 0"),
                    (r"T(N) = \frac N2 \log_2 N", "for 8 samples: 12 instead of 64"),
                ]
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    SIMPLE = dedent("""
    std::vector<Complex> simple_fft(const std::vector<Complex>& x) {
        const std::size_t n = x.size();  // must be 1, 2, 4, 8, ...
        if (n == 1) return x;            // one sample is its own transform

        std::vector<Complex> even, odd;  // split
        for (std::size_t i = 0; i < n; i += 2) {
            even.push_back(x[i]);
            odd.push_back(x[i + 1]);
        }
        const auto E = simple_fft(even), O = simple_fft(odd);

        std::vector<Complex> X(n);       // join
        for (std::size_t k = 0; k < n / 2; ++k) {
            const Complex t = std::polar(1.0, -2 * std::numbers::pi * k / n) * O[k];
            X[k] = E[k] + t;
            X[k + n / 2] = E[k] - t;
        }
        return X;
    }
    """).strip()
    mo.vstack(
        [
            mo.md("**The derivation is already a program.** Split, transform both halves, join."),
            mo.md(f"```cpp\n{SIMPLE}\n```"),
            mo.md(
                "It is correct, but slow: new lists at every level, and `polar` (a sine and a cosine) in every "
                "butterfly. Sections 4 and 5 remove both."
            ),
        ]
    )
    return (SIMPLE,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Unroll the recursion

    The recursion first only shuffles samples; the arithmetic starts at the bottom. So shuffle once, then
    run the network left to right. **Split until every group has one card.** What is the final order?
    """)
    return


@app.cell(hide_code=True)
def _():
    splits = mo.ui.anywidget(Splits())
    return (splits,)


@app.cell(hide_code=True)
def _(splits):
    _done = splits.value["stage"] == splits.value["n"].bit_length() - 1
    mo.vstack(
        [
            splits,
            mo.callout(
                mo.md(
                    "**Read the card's binary digits backwards: you get its place** (last line). So card and place swap in "
                    "pairs, and no second list is needed."
                    if _done
                    else "Coloured digits have been used: each split looks at the next digit from the right."
                ),
                kind="success" if _done else "info",
            ),
            mo.ui.tabs(
                {
                    "Why backwards?": proof(
                        [
                            (r"n = (b_2\,b_1\,b_0)_2", "the card's number in binary, for 8 cards"),
                            (r"\text{place} = (b_0\,?\,?)_2", "even cards (last digit 0) go to the front half: places 0??"),
                            (r"\text{place} = (b_0\,b_1\,?)_2", "inside each half, the next digit decides"),
                            (r"\text{place} = (b_0\,b_1\,b_2)_2", "each split fixes one more digit: n read backwards"),
                        ]
                    ),
                    "Why no extra memory?": mo.md(
                        "A butterfly reads two places and writes the same two, and nobody else needs the old "
                        "values. So one list is enough from start to finish."
                    ),
                    "Going back": mo.md(
                        r"""
                        Section 1 undid the transform with $w^{-1}$ instead of $w$, and a division by $N$. So the same
                        program goes back: turn the other way, then divide.
                        """
                    ),
                }
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. The FFT in C++

    Every idea becomes one small function. What depends only on the **length** goes into a `Plan`, made once
    and reused for every signal. **Step through** a run on your sound from section 1.
    """)
    return


@app.cell(hide_code=True)
def _():
    CPP = dedent(r"""
    // fft.hpp: a small, fast Fourier transform for lengths 1, 2, 4, 8, ... (C++20, no dependencies)
    #pragma once

    #include <algorithm>
    #include <bit>
    #include <cmath>
    #include <complex>
    #include <cstddef>
    #include <numbers>
    #include <span>
    #include <stdexcept>
    #include <utility>
    #include <vector>

    namespace fft {

    using Real = double;  // change to float for half the memory
    using Complex = std::complex<Real>;

    // Complex product. The built-in * also repairs infinities, and that check is slow.
    inline Complex times(Complex a, Complex b) {
        return {a.real() * b.real() - a.imag() * b.imag(),
                a.real() * b.imag() + a.imag() * b.real()};
    }

    // The turn w^j on a clock with n steps, from sin and cos directly so errors can't pile up.
    inline Complex turn(std::size_t j, std::size_t n) {
        const double angle = -2 * std::numbers::pi * static_cast<double>(j) / static_cast<double>(n);
        return {static_cast<Real>(std::cos(angle)), static_cast<Real>(std::sin(angle))};
    }

    // Everything that depends only on the length. Make it once, use it for many signals.
    class Plan {
    public:
        explicit Plan(std::size_t n) : n_(n), turns_(n) {
            if (!std::has_single_bit(n)) throw std::invalid_argument("length must be a power of 2");
            make_turns();
            make_swaps();
        }

        std::size_t size() const { return n_; }

        void forward(std::span<Complex> a) const { run<false>(a); }

        void inverse(std::span<Complex> a) const {
            run<true>(a);
            for (Complex& v : a) v /= static_cast<Real>(n_);
        }

    private:
        static constexpr std::size_t kBlock = 1024;  // 16 kB: fits in the fastest cache

        std::size_t n_;
        std::vector<Complex> turns_;  // turns_[half + j]: turn j of the stage that joins two halves
        std::vector<std::pair<std::size_t, std::size_t>> swaps_;

        void make_turns() {
            for (std::size_t half = 1; half < n_; half *= 2)
                for (std::size_t j = 0; j < half; ++j) turns_[half + j] = turn(j, 2 * half);
        }

        void make_swaps() {
            for (std::size_t i = 1, r = 0; i < n_; ++i) {
                std::size_t bit = n_ / 2;  // add 1 to r, but with the bits read backwards
                for (; r & bit; bit /= 2) r ^= bit;
                r ^= bit;
                if (i < r) swaps_.emplace_back(i, r);
            }
        }

        void reorder(Complex* a) const {
            for (auto [i, r] : swaps_) std::swap(a[i], a[r]);
        }

        // Join two finished halves: (E, O) -> (E + turn * O, E - turn * O).
        template <bool Back>
        void join(Complex* a, std::size_t half) const {
            const Complex* w = &turns_[half];
            Complex* b = a + half;
            for (std::size_t j = 0; j < half; ++j) {
                const Complex e = a[j];
                const Complex o = times(Back ? std::conj(w[j]) : w[j], b[j]);
                a[j] = e + o;
                b[j] = e - o;
            }
        }

        // The first two stages at once: their turns are 1 and -i, so nothing is multiplied.
        template <bool Back>
        static void join_four(Complex* a) {
            const Complex e0 = a[0] + a[1], e1 = a[0] - a[1];
            const Complex o0 = a[2] + a[3], d = a[2] - a[3];
            const Complex o1 = Back ? Complex{-d.imag(), d.real()} : Complex{d.imag(), -d.real()};
            a[0] = e0 + o0;
            a[1] = e1 + o1;
            a[2] = e0 - o0;
            a[3] = e1 - o1;
        }

        // Finish one block completely before touching the next, so data stays in the cache.
        template <bool Back>
        void stages(Complex* a, std::size_t n) const {
            if (n > kBlock) {
                stages<Back>(a, n / 2);
                stages<Back>(a + n / 2, n / 2);
                join<Back>(a, n / 2);
                return;
            }
            if (n == 2) {  // the only turn is 1
                const Complex e = a[0], o = a[1];
                a[0] = e + o;
                a[1] = e - o;
                return;
            }
            for (std::size_t i = 0; i + 4 <= n; i += 4) join_four<Back>(a + i);
            for (std::size_t half = 4; half < n; half *= 2)
                for (std::size_t i = 0; i < n; i += 2 * half) join<Back>(a + i, half);
        }

        template <bool Back>
        void run(std::span<Complex> a) const {
            if (a.size() != n_) throw std::invalid_argument("signal and plan differ in length");
            reorder(a.data());
            stages<Back>(a.data(), n_);
        }
    };

    // Real signals: half the work. Even samples ride as real parts, odd ones as imaginary parts.
    class RealPlan {
    public:
        explicit RealPlan(std::size_t n) : half_(n / 2), turns_(n / 2 + 1) {
            if (n < 2 || !std::has_single_bit(n))
                throw std::invalid_argument("length must be 2, 4, 8, ...");
            for (std::size_t k = 0; k < turns_.size(); ++k) turns_[k] = turn(k, n);
        }

        // Returns frequencies 0 to n/2. The rest are mirror images.
        std::vector<Complex> forward(std::span<const Real> x) const {
            const std::size_t m = half_.size();
            if (x.size() != 2 * m) throw std::invalid_argument("signal and plan differ in length");
            std::vector<Complex> z(m), out(m + 1);
            for (std::size_t i = 0; i < m; ++i) z[i] = {x[2 * i], x[2 * i + 1]};
            half_.forward(z);
            for (std::size_t k = 0; k <= m; ++k) {
                const Complex p = z[k % m], q = std::conj(z[(m - k) % m]);
                const Complex e = Real(0.5) * (p + q);
                const Complex o = times({0, Real(-0.5)}, p - q);
                out[k] = e + times(turns_[k], o);  // the same join as above
            }
            return out;
        }

    private:
        Plan half_;
        std::vector<Complex> turns_;
    };

    // Multiply two polynomials (or slide a filter over a signal) with two transforms.
    inline std::vector<Real> convolve(std::span<const Real> a, std::span<const Real> b) {
        if (a.empty() || b.empty()) return {};
        const std::size_t size = a.size() + b.size() - 1;
        const Plan plan(std::bit_ceil(size));
        std::vector<Complex> z(plan.size());  // the zeros at the end keep it from wrapping around
        for (std::size_t i = 0; i < a.size(); ++i) z[i].real(a[i]);
        for (std::size_t i = 0; i < b.size(); ++i) z[i].imag(b[i]);
        plan.forward(z);
        for (Complex& v : z) v = times(v, v);  // (a + ib)^2 has 2ab as its imaginary part
        plan.inverse(z);
        std::vector<Real> out(size);
        for (std::size_t i = 0; i < size; ++i) out[i] = z[i].imag() / 2;
        return out;
    }

    }  // namespace fft
    """).strip()
    DEMO = dedent(r"""
    // demo.cpp    g++ -std=c++20 -O2 demo.cpp -o demo && ./demo
    #include "fft.hpp"

    #include <iomanip>
    #include <iostream>

    int main() {
        std::vector<fft::Complex> x{2.0, 2.1, -1.0, -0.7, -2.0, -2.1, 1.0, 0.7};
        const fft::Plan plan(x.size());

        plan.forward(x);
        std::cout << std::fixed << std::setprecision(1);
        for (std::size_t k = 0; k < x.size(); ++k)
            std::cout << "frequency " << k << ": " << std::abs(x[k]) << '\n';

        plan.inverse(x);  // back to the samples
        std::cout << "first sample again: " << x[0].real() << '\n';

        // (1 + 2z)(3 + 4z) = 3 + 10z + 8z^2
        const std::vector<double> p{1, 2}, q{3, 4};
        for (double c : fft::convolve(p, q)) std::cout << c << ' ';
        std::cout << '\n';
    }
    """).strip()
    # Each function on its own, by name.
    PARTS = {}
    for _name in ("make_turns", "make_swaps", "reorder", "join_four", "join", "stages"):
        _lines = CPP.split("\n")
        _at = next(i for i, line in enumerate(_lines) if f"void {_name}(" in line)
        _stop = next(i for i in range(_at, len(_lines)) if _lines[i] == "    }")
        while _lines[_at - 1].strip().startswith(("//", "template")):
            _at -= 1
        PARTS[_name] = dedent("\n".join(_lines[_at : _stop + 1]))
    return CPP, DEMO, PARTS


@app.cell(hide_code=True)
def _(winder):
    events = []
    fast_fft(winder.value["x"], log=lambda part, note, a, hot: events.append((part, note, list(a), tuple(hot))))
    step = mo.ui.slider(0, len(events) - 1, 1, value=0, label="step", show_value=True, full_width=True)
    return events, step


@app.cell(hide_code=True)
def _(PARTS, events, step):
    _part, _note, _a, _hot = events[step.value]
    _why = {
        "make_turns": "**Section 2's violet turns**, stage after stage in one list, so the inner loop reads straight ahead.",
        "make_swaps": "**Section 4's order.** Adding 1 with the digits read backwards: carry to the right.",
        "reorder": "**Section 4's shuffle**, in place.",
        "join_four": "**Sections 2 and 3**, the first two stages. Turning by a quarter circle only swaps two numbers and flips a sign.",
        "join": "**Section 2's butterfly**: one multiplication, two results.",
    }
    _strip = "".join(
        f'<span style="padding:2px 8px;border-radius:6px;font:12px monospace;'
        f'{f"background:{VIOLET};color:#fff" if p == _part else f"border:1px solid {GREY}66"}">{p}</span>'
        for p in _why
    )
    _end = step.value == len(events) - 1
    mo.vstack(
        [
            step,
            mo.Html(f'<div style="display:flex;flex-wrap:wrap;gap:5px">{_strip}</div>'),
            mo.md(f"**{_note}**" + (" Done: these are the 8 frequencies." if _end else "")),
            draw_places(_a, _hot, GREEN if _end else GREY),
            mo.md(_why[_part]),
            mo.md(f"```cpp\n{PARTS[_part]}\n```"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    removed = mo.ui.dropdown(
        {
            "nothing": "",
            "the shuffle (reorder)": "reorder",
            "the turns (make_turns)": "turns",
            "turning the other way when going back": "back",
            "dividing by N when going back": "scale",
            "sin and cos for every turn: multiply step by step instead": "table",
            "the length check": "check",
        },
        value="the shuffle (reorder)",
        label="remove",
    )
    return (removed,)


@app.cell(hide_code=True)
def _(removed):
    _skip = removed.value or ""
    _rng = np.random.default_rng(3)

    def _error(got, want):
        want = np.asarray(want)
        return float(np.linalg.norm(np.asarray(got) - want) / np.linalg.norm(want))

    def _forward(n):
        x = _rng.normal(size=n)
        return _error(fast_fft(x, skip=_skip), np.fft.fft(x))

    def _round_trip(n):
        x = _rng.normal(size=n)
        return _error(fast_fft(fast_fft(x, skip=_skip), back=True, skip=_skip), x)

    def _refuses():
        try:
            fast_fft([1, 2, 3, 4, 5, 6], skip=_skip)
        except ValueError:
            return True
        except Exception:  # noqa: BLE001, without the check anything can go wrong
            return False
        return False

    _tests = [
        (f"{n} samples against the definition", e < 1e-10, f"error {e:.0e}")
        for n, e in ((n, _forward(n)) for n in (2, 8, 256))
    ]
    _e = _round_trip(64)
    _tests.append(("there and back, 64 samples", _e < 1e-10, f"error {_e:.0e}"))
    _e = _forward(4096)
    _tests.append(("4,096 samples, 15 correct digits", _e < 1e-15, f"error {_e:.0e}"))
    _ok = _refuses()
    _tests.append(("6 samples are refused", _ok, "refused" if _ok else "crash or nonsense"))
    _failed = sum(not ok for _, ok, _ in _tests)
    _table = "\n".join(f"| {name} | {got} | {'✓ pass' if ok else '**✗ fail**'} |" for name, ok, got in _tests)
    mo.vstack(
        [
            mo.md("### What is each part for? Remove one and rerun the tests"),
            removed,
            mo.md(f"| Test | Got | |\n| :--- | :--- | :--- |\n{_table}"),
            mo.callout(
                mo.md(f"{_failed} of {len(_tests)} tests fail." if _failed else "All tests pass."),
                kind="warn" if _failed else "success",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    _data = pd.DataFrame(
        [
            {"version": "the definition (section 1)", "µs": 29700.0, "time": "29,700 µs"},
            {"version": "simple_fft (section 3)", "µs": 270.0, "time": "270 µs"},
            {"version": "fft.hpp", "µs": 9.5, "time": "9.5 µs"},
        ]
    )
    _bars = (
        alt.Chart(_data)
        .mark_bar(color=GREEN, height=22)
        .encode(
            x=alt.X("µs:Q", scale=alt.Scale(type="log", domain=[1, 100000]), title="microseconds, each line is 10×", axis=alt.Axis(tickCount=5, format="~s")),
            x2=alt.datum(1),
            y=alt.Y("version:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
        )
    )
    _text = _bars.mark_text(align="left", dx=6, color=GREY).encode(text="time")
    mo.vstack(
        [
            mo.md("### Where the speed comes from\n1,024 samples, one core of a 2017 server, GCC 15 with `-O2`:"),
            (_bars + _text).properties(width=440, height=100),
            mo.md("""
            | Idea in `fft.hpp` | Without it | Why |
            | :--- | :--- | :--- |
            | turns in a table | 8 × slower | sine and cosine cost far more than a multiplication |
            | finish one block before the next | 1.6 × slower (1 million samples) | small blocks stay in the processor's fastest memory |
            | `join_four` | 1.4 × slower | the first two stages need no multiplication |
            | own `times` | 1.2 × slower | the built-in product also checks for infinities |
            | `RealPlan` for real signals | about 1.5 × slower (1 million samples) | two real samples travel as one complex number |
            """),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    first = mo.ui.text(value="31415926", label="multiply", max_length=60)
    second = mo.ui.text(value="27182818", label="by", max_length=60)
    return first, second


@app.cell(hide_code=True)
def _(first, second):
    _a, _b = first.value.strip(), second.value.strip()
    if not (_a.isascii() and _a.isdigit() and _b.isascii() and _b.isdigit()):
        _out = mo.callout("Please type digits only.", kind="warn")
    else:
        _columns = [round(v) for v in convolve([int(d) for d in _a[::-1]], [int(d) for d in _b[::-1]])]
        _digits, _carry = [], 0
        for _c in [*_columns, 0, 0]:
            _carry, _d = divmod(_c + _carry, 10)
            _digits.append(str(_d))
        _result = "".join(_digits[::-1]).lstrip("0") or "0"
        _shown = ", ".join(map(str, _columns[:12])) + (", ..." if len(_columns) > 12 else "")
        _grouped = f"{int(_result):,}".replace(",", " ")  # spaces let long numbers wrap
        _right = int(_result) == int(_a) * int(_b)
        _out = mo.vstack(
            [
                mo.md(f"Column sums, from the right: {_shown}"),
                mo.callout(
                    mo.md(f"After carrying: **{_grouped}** {'✓' if _right else '✗'}"),
                    kind="success" if _right else "danger",
                ),
            ]
        )
    mo.vstack(
        [
            mo.md(
                "### What else it is good for: multiplying\n"
                "Long multiplication is a **convolution**: every digit meets every other, summed by column. The FFT does "
                "it with $N \\log N$ work instead of $N^2$; echoes, blurs and filters work the same way."
            ),
            mo.hstack([first, second], justify="start", wrap=True),
            _out,
            proof(
                [
                    (r"A(z) = a_0 + a_1 z + a_2 z^2 + \dots", "digits as a polynomial; the number is A(10)"),
                    (r"A(w^k) = \sum_n a_n w^{kn}", "its values on the clock are the Fourier transform"),
                    (r"C(w^k) = A(w^k)\,B(w^k)", "for the product C = A · B, just multiply the values"),
                    (r"c = \text{back}\big(\text{fft}(a) \cdot \text{fft}(b)\big)", "go back to coefficients; pad with zeros so all of C fits"),
                ]
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    STARTER = dedent("""
        def butterfly(e, o, k, n):
            # e = E[k], o = O[k]; turn(k, n) is the arrow w^k
            first = e + o           # fix these lines
            second = e - o
            return first, second    # X[k], X[k + n/2]
    """).strip()
    editor = mo.ui.code_editor(STARTER, language="python", debounce=True)
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _calls = [(1, 1, 0, 2), (2, 2, 1, 4), (1 + 1j, 3, 1, 8), (0, 1, 3, 8)]
    try:
        _good = [
            abs(p - (e + turn(k, n) * o)) + abs(q - (e - turn(k, n) * o)) < 1e-9
            for (p, q), (e, o, k, n) in zip(run_reader_code(editor.value, "butterfly", _calls), _calls, strict=True)
        ]
        _ok = all(_good)
        _message = (
            "All 4 tests pass: this one step, repeated, is the whole FFT."
            if _ok
            else f"{sum(_good)} of 4 tests pass. For butterfly(2, 2, 1, 4) the answer is (2 - 2i, 2 + 2i)."
        )
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        _ok, _message = False, f"{type(error).__name__}: {error}"
    mo.vstack(
        [
            mo.md("### Your turn\nWrite the butterfly from section 2."),
            editor,
            mo.callout(_message, kind="success" if _ok else "warn"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        OrderingWidget(
            question="Put the derivation in order",
            items=[
                "Turn each sample and add: N × N multiplications",
                "Sort the samples into even and odd",
                "Take one turn out of each odd row: two half-size transforms",
                "Use the minus sign: one turn gives two results",
                "Do the same to the halves until one sample is left",
                "Replace the recursion by one shuffle and a loop",
            ],
        )
    )
    return


@app.cell(hide_code=True)
def _(CPP, DEMO):
    mo.vstack(
        [
            mo.md(
                "### Take it home\n`fft.hpp` is one header with three tools: `Plan`, `RealPlan` and `convolve`. "
                "Tested with GCC 15 and Clang 21; the page itself runs a Python copy."
            ),
            mo.md(f"```cpp\n{DEMO}\n```"),
            mo.hstack(
                [
                    mo.download(CPP.encode(), filename="fft.hpp", label="Download fft.hpp"),
                    mo.download(DEMO.encode(), filename="demo.cpp", label="Download demo.cpp"),
                ],
                justify="start",
            ),
            mo.accordion(
                {
                    "Read all of fft.hpp": mo.md(f"```cpp\n{CPP}\n```"),
                    "How RealPlan works": proof(
                        [
                            (r"z_m = x_{2m} + i\,x_{2m+1}", "two real samples in one complex number: half the length"),
                            (r"Z_k = E_k + i\,O_k", "adding and turning keep the two parts apart"),
                            (r"Y_k = E_k - i\,O_k", "Y_k is the mirror of Z_{N/2−k}; real samples have mirrored transforms (section 1)"),
                            (r"E_k = \frac{Z_k + Y_k}{2}, \qquad O_k = \frac{Z_k - Y_k}{2i}", "add and subtract the two lines"),
                            (r"X_k = E_k + w^k\,O_k", "one last butterfly finishes the job"),
                        ]
                    ),
                    "Limits, and where to go next": mo.md(
                        "- **Lengths** must be 1, 2, 4, 8, ... Splitting into 3, 5 or 7 groups works the same way, and "
                        "Bluestein's trick handles any length.\n"
                        "- **Test again when you change compiler options.** GCC 15.2 with `-march=native` turned an "
                        "earlier version of this file into wrong answers, but only for 2 samples. A test caught it.\n"
                        "- **For real work** use [FFTW](https://www.fftw.org) or your platform's library: more lengths, "
                        "more processor tricks.\n"
                        "- **The paper:** [Cooley and Tukey (1965)]"
                        "(https://doi.org/10.1090/S0025-5718-1965-0178586-1). Gauss knew the idea around 1805."
                    ),
                }
            ),
        ]
    )  # fmt: skip
    return


if __name__ == "__main__":
    app.run()
