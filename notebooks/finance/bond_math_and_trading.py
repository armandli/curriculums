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
# title = "Bond math and bond trading"
# summary = "Balance a bond on its duration, pull its spread apart, and quote prices on nine trading desks."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Bond math and bond trading")

with app.setup:
    import inspect
    import math

    import altair as alt
    import anywidget
    import marimo as mo
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = value today, grey = promised money,
    # orange = market rates, green = spread, violet = duration, red = loss.
    BLUE, GREY, ORANGE, GREEN, VIOLET, RED = (
        "#257de0", "#8a8f98", "#e8650a", "#0f9d76", "#8b5cf6", "#e5383b",
    )  # fmt: skip

    # The example market: par swap rates for 1, 5 and 10 years; governments pay 0.20% less.
    KNOTS = {1: 0.020, 5: 0.028, 10: 0.033}
    GOVT_GAP = 0.002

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
    const flows = (c, n) => Array.from({ length: n }, (_, i) => c + (i + 1 === n ? 100 : 0));
    const today = (c, n, y) => flows(c, n).map((a, i) => a / (1 + y / 100) ** (i + 1));
    const sum = xs => xs.reduce((a, b) => a + b, 0);
    // Range inputs that edit the bond, one per [trait, label, min, max, step, unit].
    const knobs = (model, list) => {
      const box = document.createElement("div"); box.className = "knobs";
      const shown = list.map(([key, label, min, max, step, unit]) => {
        const row = document.createElement("label"), input = document.createElement("input");
        const out = document.createElement("b");
        Object.assign(input, { type: "range", min, max, step });
        input.addEventListener("input", () => {
          model.set(key, +input.value); model.save_changes();
        });
        row.append(label, input, out); box.append(row);
        return () => { input.value = model.get(key); out.textContent = model.get(key) + unit; };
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
    """

    BASE_CSS = """
    .bd { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); }
    .bd svg { width: 100%; max-width: 740px; display: block; touch-action: pan-y; }
    .bd svg text { font-size: 12px; fill: light-dark(#59606b, #a9b0ba); }
    .bd svg text.big { font-size: 15px; font-weight: 700; fill: light-dark(#1f2328, #e6e6e6); }
    .bd .axis { stroke: #8a8f98; }
    .bd .grid { stroke: #8a8f98; stroke-opacity: .2; }
    .bd .promised { fill: #8a8f98; fill-opacity: .16; stroke: #8a8f98; stroke-dasharray: 3 3; }
    .bd .value { fill: #257de0; }
    .bd .handle { cursor: grab; touch-action: none; stroke: light-dark(#fff, #181c1a); stroke-width: 2; }
    .bd .handle:focus { outline: 2px solid #8b5cf6; outline-offset: 2px; }
    .bd .knobs { display: flex; flex-wrap: wrap; gap: 6px 22px; margin: 4px 0 8px; }
    .bd .knobs label { display: flex; align-items: center; gap: 7px; }
    .bd .knobs input { width: 120px; accent-color: #257de0; }
    .bd .knobs b { min-width: 44px; font-variant-numeric: tabular-nums; }
    .bd button { font: inherit; color: inherit; background: none; cursor: pointer;
      border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    """


@app.function(hide_code=True)
def discount(flows, rate):
    """Today's value of payments [(year, amount)] at one yearly rate."""
    return sum(amount / (1 + rate) ** year for year, amount in flows)


@app.function(hide_code=True)
def bullet(coupon, years):
    """A plain bond: a coupon every year, and 100 back at the end."""
    return [(t, coupon + (100 if t == years else 0)) for t in range(1, years + 1)]


@app.function(hide_code=True)
def solve(f, low, high):
    """Find where the falling function f crosses 0, by halving the interval."""
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if f(mid) > 0 else (low, mid)
    return (low + high) / 2


@app.function(hide_code=True)
def yield_of(flows, price):
    """The one rate that turns the payments into the price."""
    return solve(lambda y: discount(flows, y) - price, -0.5, 5)


@app.function(hide_code=True)
def duration(flows, rate):
    """Average time until payment, weighted by today's value (Macaulay)."""
    return sum(t * a / (1 + rate) ** t for t, a in flows) / discount(flows, rate)


@app.function(hide_code=True)
def convexity(flows, rate):
    """Second derivative of the price, divided by the price."""
    curve = sum(t * (t + 1) * a / (1 + rate) ** (t + 2) for t, a in flows)
    return curve / discount(flows, rate)


@app.function(hide_code=True)
def dv01(flows, rate):
    """Price lost, per 100 of face value, when the yield rises by 1 bp."""
    return duration(flows, rate) / (1 + rate) * discount(flows, rate) / 10_000


@app.function(hide_code=True)
def factors(par_rates):
    """Value today of 1 paid in year 1, 2, ..., from the par (swap) rates."""
    out = []
    for r in par_rates:
        out.append((1 - r * sum(out)) / (1 + r))
    return out


@app.function(hide_code=True)
def curve_points(knots, years):
    """Par rates for years 1..years, on straight lines through {year: rate}."""
    ends = sorted(knots)
    rates = []
    for t in range(1, years + 1):
        right = next((e for e in ends if e >= t), ends[-1])
        left = max((e for e in ends if e <= t), default=ends[0])
        share = 0 if right == left else (t - left) / (right - left)
        rates.append(knots[left] + share * (knots[right] - knots[left]))
    return rates


@app.function(hide_code=True)
def value_on_curve(flows, dfs, z=0.0):
    """Value payments off a curve, adding z to the yearly rate of every date."""
    return sum(a / (dfs[t - 1] ** (-1 / t) + z) ** t for t, a in flows)


@app.function(hide_code=True)
def spreads(coupon, years, price, swap, govt):
    """G, I, Z and par asset swap spread of a plain bond, as yearly rates."""
    flows, dfs = bullet(coupon, years), factors(swap)
    y = yield_of(flows, price)
    return {
        "yield": y,
        "G": y - govt[years - 1],
        "I": y - swap[years - 1],
        "Z": solve(lambda z: value_on_curve(flows, dfs, z) - price, -0.3, 5),
        "ASW": (value_on_curve(flows, dfs) - price) / 100 / sum(dfs[:years]),
    }


@app.function(hide_code=True)
def rate_tree(dfs, vol):
    """One-year rates that may go up or down each year, fitted to the curve."""
    tree, values = [], [1.0]  # values: today's value of 1 paid in each state
    for t, target in enumerate(dfs):
        shape = [math.exp(2 * vol * k) for k in range(t + 1)]
        base = solve(
            lambda b, s=shape, v=values, d=target: (
                sum(q / (1 + b * k) for q, k in zip(v, s, strict=True)) - d
            ),
            1e-9,
            2,
        )
        rates = [base * k for k in shape]
        paid = [q / (1 + r) / 2 for q, r in zip(values, rates, strict=True)]
        values = [a + b for a, b in zip([0, *paid], [*paid, 0], strict=True)]
        tree.append(rates)
    return tree


@app.function(hide_code=True)
def tree_price(tree, coupon, spread, first_call=None):
    """Value a bond on the tree; from first_call on, the issuer may repay at 100."""
    n = len(tree)
    values = [100.0] * (n + 1)
    for t in reversed(range(n)):
        values = [
            (coupon + (values[k] + values[k + 1]) / 2) / (1 + r + spread)
            for k, r in enumerate(tree[t])
        ]
        if first_call and t >= first_call:
            values = [min(v, 100.0) for v in values]
    return values[0]


@app.class_definition(hide_code=True)
class PriceBoard(anywidget.AnyWidget):
    """Promised payments shrinking to today's value, next to the price-yield curve."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const svg = make("svg", { viewBox: "0 0 740 270", class: "bd-price" });
      const [box, show] = knobs(model, [["coupon", "coupon", 0, 10, 0.5, "%"], ["years", "years", 1, 15, 1, ""]]);
      const art = make("g"), dot = make("circle", { r: 9, class: "handle", fill: "#257de0",
        tabindex: 0, role: "slider", "aria-label": "yield", "aria-valuemin": 0, "aria-valuemax": 12 });
      svg.append(art, dot); root.append(box, svg); el.append(root);
      const X0 = 452, X1 = 722, Y0 = 225, TOP = 20, px = y => X0 + y / 12 * (X1 - X0);
      const draw = () => {
        show();
        const c = model.get("coupon"), n = model.get("years"), y = model.get("rate");
        const f = flows(c, n), v = today(c, n, y), price = sum(v);
        art.replaceChildren();
        const w = 350 / n, h = 190 / Math.max(...f);
        art.append(make("line", { x1: 30, x2: 384, y1: Y0, y2: Y0, class: "axis" }));
        f.forEach((a, i) => {
          const x = 32 + i * w, W = Math.max(w - 4, 6);
          art.append(make("rect", { x, width: W, y: Y0 - a * h, height: a * h, class: "promised" }),
            make("rect", { x, width: W, y: Y0 - v[i] * h, height: v[i] * h, class: "value" }));
          if (n <= 10 || i % 2 === 0) art.append(
            make("text", { x: x + W / 2, y: Y0 + 15, "text-anchor": "middle" }, i + 1));
          if (n <= 6) art.append(make("text", { x: x + W / 2, y: Y0 - a * h - 5, "text-anchor": "middle" },
            `${+a.toFixed(1)} → ${v[i].toFixed(1)}`));
        });
        art.append(make("text", { x: 205, y: 258, "text-anchor": "middle" }, "year of payment"));
        const all = Array.from({ length: 61 }, (_, i) => [i / 5, sum(today(c, n, i / 5))]);
        const top = Math.max(120, all[0][1]) * 1.04, low = Math.min(all[60][1], 60) * 0.9;
        const py = p => Y0 - (p - low) / (top - low) * (Y0 - TOP);
        for (let k = 0; k <= 12; k += 2) art.append(
          make("line", { x1: px(k), x2: px(k), y1: TOP, y2: Y0, class: "grid" }),
          make("text", { x: px(k), y: Y0 + 15, "text-anchor": "middle" }, `${k}%`));
        art.append(make("line", { x1: X0, x2: X1, y1: py(100), y2: py(100), class: "axis",
            "stroke-dasharray": "4 4" }), make("text", { x: X0 - 6, y: py(100) + 4, "text-anchor": "end" }, "100"),
          make("text", { x: (X0 + X1) / 2, y: 258, "text-anchor": "middle" }, "yield (drag the dot)"),
          make("polyline", { points: all.map(p => `${px(p[0])},${py(p[1])}`).join(" "),
            fill: "none", stroke: "#257de0", "stroke-width": 3 }));
        const right = y > 7.5;
        art.append(make("text", { x: px(y) + (right ? -12 : 14), y: py(price) - 12, class: "big",
          "text-anchor": right ? "end" : "start" }, `price ${price.toFixed(2)}`));
        dot.setAttribute("cx", px(y)); dot.setAttribute("cy", py(price));
        dot.setAttribute("aria-valuenow", y);
      };
      const move = y => { model.set("rate", +clamp(y, 0, 12).toFixed(1)); model.save_changes(); };
      follow(svg, dot, x => move((x - X0) / (X1 - X0) * 12));
      arrows(dot, (a, b) => move(model.get("rate") + (a + b) / 10));
      return listen(model, ["coupon", "years", "rate"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    coupon = traitlets.Float(4).tag(sync=True)
    years = traitlets.Int(5).tag(sync=True)
    rate = traitlets.Float(5).tag(sync=True)


@app.class_definition(hide_code=True)
class Balance(anywidget.AnyWidget):
    """Payments as weights on a plank; the balance point is the duration."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const svg = make("svg", { viewBox: "0 0 740 270", class: "bd-balance" });
      const [box, show] = knobs(model, [["coupon", "coupon", 0, 10, 0.5, "%"],
        ["years", "years", 1, 15, 1, ""], ["rate", "yield", 0, 12, 0.5, "%"]]);
      const plank = make("g"), note = make("text", { x: 370, y: 22, "text-anchor": "middle", class: "big" });
      const foot = make("path", { class: "handle", fill: "#8b5cf6", tabindex: 0, role: "slider",
        "aria-label": "support position in years" });
      plank.style.transition = "transform .25s";
      const ground = make("line", { x1: 20, x2: 720, y1: 232, y2: 232, class: "axis" });
      const place = make("text", { y: 252, "text-anchor": "middle" });
      svg.append(note, ground, plank, foot, place); root.append(box, svg); el.append(root);
      const px = t => 50 + t / model.get("years") * 640;
      const draw = () => {
        show();
        const n = model.get("years"), v = today(model.get("coupon"), n, model.get("rate"));
        const p = Math.min(model.get("support"), n), price = sum(v);
        const pull = sum(v.map((a, i) => a / price * (i + 1 - p)));
        const near = Math.abs(pull) < 0.05;
        plank.replaceChildren(make("rect", { x: 40, y: 178, width: 660, height: 8, rx: 3, fill: "#8a8f98" }));
        const k = 120 / Math.max(...v), w = Math.min(44, 560 / n);
        v.forEach((a, i) => {
          const x = px(i + 1), h = Math.max(a * k, 1);
          plank.append(make("rect", { x: x - w / 2, y: 178 - h, width: w, height: h, class: "value" }),
            make("text", { x, y: 200, "text-anchor": "middle" }, i + 1));
          if (n <= 8 && a > 0) plank.append(
            make("text", { x, y: 172 - h, "text-anchor": "middle" }, a.toFixed(1)));
        });
        plank.setAttribute("transform", `rotate(${near ? 0 : clamp(pull / n * 40, -7, 7)} ${px(p)} 186)`);
        const x = px(p);
        foot.setAttribute("d", `M${x} 188 L${x + 20} 232 L${x - 20} 232 Z`);
        foot.setAttribute("aria-valuenow", p);
        place.setAttribute("x", x); place.textContent = `${p.toFixed(1)} years`;
        note.textContent = near ? `Balanced: the duration is ${sum(v.map((a, i) => a / price * (i + 1))).toFixed(2)} years`
          : pull > 0 ? "Tips to the right: later money weighs more" : "Tips to the left: earlier money weighs more";
      };
      const move = t => {
        model.set("support", +clamp(t, 0.2, model.get("years")).toFixed(1)); model.save_changes();
      };
      follow(svg, foot, x => move((x - 50) / 640 * model.get("years")));
      arrows(foot, (a, b) => move(Math.min(model.get("support"), model.get("years")) + (a + b) / 10));
      return listen(model, ["coupon", "years", "rate", "support"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    coupon = traitlets.Float(4).tag(sync=True)
    years = traitlets.Int(5).tag(sync=True)
    rate = traitlets.Float(5).tag(sync=True)
    support = traitlets.Float(3).tag(sync=True)


@app.class_definition(hide_code=True)
class SpreadBoard(anywidget.AnyWidget):
    """A bond above the market curves; drag either and compare four spreads."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd sb";
      const svg = make("svg", { viewBox: "0 0 470 330", class: "bd-spread" });
      const art = make("g"), side = document.createElement("div"), tools = document.createElement("div");
      side.className = "side"; tools.className = "tools";
      const pin = (fill, label) => make("circle", { r: 8, class: "handle", fill, tabindex: 0,
        role: "slider", "aria-label": label });
      const ends = [1, 5, 10], pins = ends.map(t => pin("#e8650a", `${t}-year swap rate`));
      const bond = pin("#257de0", "the bond: years and yield");
      svg.append(art, ...pins, bond); root.append(svg, side, tools); el.append(root);
      const px = t => 40 + (t - 0.5) / 10 * 425, py = r => 295 - r / 12 * 280;
      const line = (rates, attrs) => make("polyline", { fill: "none", "stroke-width": 3, ...attrs,
        points: rates.map((r, i) => `${px(i + 1)},${py(r)}`).join(" ") });
      const save = patch => {
        for (const [k, v] of Object.entries(patch)) model.set(k, v);
        model.save_changes();
      };
      const draw = () => {
        const v = model.get("view"), at = model.get("years"), y = model.get("rate"), pick = model.get("pick");
        if (!v.swap) return;
        art.replaceChildren();
        for (let r = 0; r <= 12; r += 2) art.append(
          make("line", { x1: 40, x2: 465, y1: py(r), y2: py(r), class: "grid" }),
          make("text", { x: 34, y: py(r) + 4, "text-anchor": "end" }, `${r}%`));
        for (let t = 1; t <= 10; t++) art.append(
          make("text", { x: px(t), y: 312, "text-anchor": "middle" }, t));
        art.append(make("text", { x: 250, y: 327, "text-anchor": "middle" }, "years"),
          line(v.govt, { stroke: "#8a8f98" }), line(v.swap, { stroke: "#e8650a" }));
        art.append(make("text", { x: px(10), y: py(v.swap[9]) - 13, "text-anchor": "end" }, "swaps"),
          make("text", { x: px(10), y: py(v.govt[9]) + 26, "text-anchor": "end" }, "government"));
        if (pick === "Z") art.append(line(v.shifted.slice(0, at), { stroke: "#0f9d76", "stroke-dasharray": "6 4" }));
        else {
          const from = (pick === "G" ? v.govt : v.swap)[at - 1];
          art.append(make("line", { x1: px(at), x2: px(at), y1: py(from), y2: py(y),
            stroke: "#0f9d76", "stroke-width": 5 }));
        }
        ends.forEach((t, i) => {
          pins[i].setAttribute("cx", px(t)); pins[i].setAttribute("cy", py(model.get("knots")[i]));
          pins[i].setAttribute("aria-valuenow", model.get("knots")[i]);
        });
        bond.setAttribute("cx", px(at)); bond.setAttribute("cy", py(y));
        bond.setAttribute("aria-valuetext", `${at} years, ${y}%`);
        art.append(make("text", { x: px(at) + (at > 6 ? -13 : 13), y: py(y) + (y < v.swap[at - 1] ? 22 : -10), class: "big",
          "text-anchor": at > 6 ? "end" : "start" }, `${y.toFixed(1)}%, price ${v.price.toFixed(2)}`));
        side.replaceChildren();
        const most = Math.max(...v.bars.map(b => Math.abs(b.bp)), 1);
        v.bars.forEach(b => {
          const row = document.createElement("button");
          row.className = b.name === pick ? "bar on" : "bar";
          row.innerHTML = `<span>${b.label}</span><b>${b.bp.toFixed(1)} bp</b>` +
            `<i style="width:${100 * Math.abs(b.bp) / most}%"></i>`;
          row.addEventListener("click", () => save({ pick: b.name })); side.append(row);
        });
        const say = document.createElement("div"); say.className = "say"; say.textContent = v.say;
        side.append(say);
      };
      [["Usual curve", [2, 2.8, 3.3], 4, 5], ["Flat curve", [3, 3, 3], 4, 5],
        ["Very steep curve, long bond", [0.5, 3, 7], 8, 10],
        ["Deep discount", [2, 2.8, 3.3], 11.5, 5]].forEach(([text, k, y, n]) => {
        const b = document.createElement("button"); b.textContent = text;
        b.addEventListener("click", () => save({ knots: k, rate: y, years: n })); tools.append(b);
      });
      const pull = (i, r) => save({ knots: model.get("knots").map((k, j) =>
        j === i ? +clamp(r, 0.2, 8).toFixed(1) : k) });
      const rateAt = y => (295 - y) / 280 * 12;
      pins.forEach((p, i) => {
        follow(svg, p, (_, y) => pull(i, rateAt(y)));
        arrows(p, (a, b) => pull(i, model.get("knots")[i] + (a + b) / 10));
      });
      const move = (t, r) => save({ years: clamp(Math.round(t), 1, 10), rate: +clamp(r, 0, 12).toFixed(1) });
      follow(svg, bond, (x, y) => move((x - 40) / 425 * 10 + 0.5, rateAt(y)));
      arrows(bond, (a, b) => move(model.get("years") + a, model.get("rate") + b / 10));
      return listen(model, ["view", "pick"], draw);
    }
    export default { render };
    """
    )
    _css = (
        BASE_CSS
        + """
    .sb { display: flex; flex-wrap: wrap; gap: 10px 18px; }
    .sb svg { flex: 1 1 400px; width: auto; max-width: 480px; }
    .sb .side { flex: 1 1 215px; display: flex; flex-direction: column; gap: 7px; }
    .sb .bar { display: grid; grid-template-columns: 1fr auto; text-align: left; padding: 5px 9px; }
    .sb .bar i { grid-column: 1 / 3; height: 5px; margin-top: 4px; background: #0f9d76; }
    .sb .bar.on { border: 2px solid #0f9d76; }
    .sb .say { min-height: 84px; }
    .sb .tools { flex-basis: 100%; display: flex; flex-wrap: wrap; gap: 8px; }
    """
    )
    knots = traitlets.List([2.0, 2.8, 3.3]).tag(sync=True)
    years = traitlets.Int(5).tag(sync=True)
    rate = traitlets.Float(4.0).tag(sync=True)
    coupon = traitlets.Float(4.0).tag(sync=True)
    pick = traitlets.Unicode("I").tag(sync=True)
    view = traitlets.Dict().tag(sync=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._show()

    @traitlets.observe("knots", "years", "rate", "pick")
    def _changed(self, _):
        self._show()

    def _show(self):
        self.view = spread_view(self.knots, self.years, self.rate, self.coupon, self.pick)


@app.function(hide_code=True)
def spread_view(knots, years, rate, coupon, pick):
    """What the spread picture shows; rates come and go in percent."""
    swap = curve_points({t: k / 100 for t, k in zip((1, 5, 10), knots, strict=True)}, 10)
    govt = [r - GOVT_GAP for r in swap]
    price = discount(bullet(coupon, years), rate / 100)
    s = spreads(coupon, years, price, swap, govt)
    zero = [d ** (-1 / t) - 1 for t, d in enumerate(factors(swap), 1)]
    say = {
        "G": "Bond yield minus the government yield for the same years. Simple, but it looks at "
        "one point of the curve.",
        "I": "Bond yield minus the swap rate for the same years, read off (interpolated on) the "
        "swap curve.",
        "Z": "Discount every payment at the rate for its own year, plus Z. The dashed line is that "
        "shifted curve: it gives exactly this price.",
        "ASW": "Pay 100 for the bond and swap its coupons for floating interest plus this spread. "
        "It is a trade, not only a formula.",
    }
    names = {"G": "G-spread", "I": "I-spread", "Z": "Z-spread", "ASW": "Asset swap spread"}
    return {
        "swap": [100 * r for r in swap],
        "govt": [100 * r for r in govt],
        "shifted": [100 * (r + s["Z"]) for r in zero],
        "price": price,
        "bars": [{"name": k, "label": v, "bp": s[k] * 1e4} for k, v in names.items()],
        "say": say[pick],
    }


@app.class_definition(hide_code=True)
class DeskMap(anywidget.AnyWidget):
    """Trading desks on a map; click one to open it."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const svg = make("svg", { viewBox: "0 0 740 300", class: "bd-desks" });
      root.append(svg); el.append(root);
      const draw = () => {
        const picked = model.get("desk");
        svg.replaceChildren(
          make("rect", { x: 40, y: 10, width: 690, height: 125, fill: "#e8650a", "fill-opacity": .07 }),
          make("rect", { x: 40, y: 135, width: 690, height: 125, fill: "#257de0", "fill-opacity": .08 }),
          make("text", { x: 48, y: 27 }, "people answer most requests"),
          make("text", { x: 48, y: 253 }, "machines answer most requests"),
          make("line", { x1: 40, x2: 730, y1: 260, y2: 260, class: "axis" }),
          make("text", { x: 385, y: 294, "text-anchor": "middle" }, "how many different bonds"),
          make("text", { x: 16, y: 135, "text-anchor": "middle", transform: "rotate(-90 16 135)" },
            "far from a live price"));
        [["dozens", 130], ["hundreds", 330], ["thousands", 560]].forEach(([t, x]) =>
          svg.append(make("text", { x, y: 276, "text-anchor": "middle" }, t)));
        model.get("spots").forEach(({ name, x, y }) => {
          const on = name === picked;
          const g = make("g", { class: on ? "desk on" : "desk", tabindex: 0, role: "button",
            "aria-pressed": on, transform: `translate(${x} ${y})` });
          const w = name.length * 7.2 + 20;
          g.append(make("rect", { x: -w / 2, y: -14, width: w, height: 28, rx: 14 }),
            make("text", { y: 4, "text-anchor": "middle" }, name));
          const go = () => { model.set("desk", name); model.save_changes(); };
          g.addEventListener("click", go);
          g.addEventListener("keydown", e => {
            if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); }
          });
          svg.append(g);
        });
      };
      return listen(model, ["desk"], draw);
    }
    export default { render };
    """
    )
    _css = (
        BASE_CSS
        + """
    .bd-desks .desk { cursor: pointer; }
    .bd-desks .desk rect { fill: light-dark(#fff, #181c1a); stroke: #8a8f98; stroke-width: 1.5; }
    .bd-desks .desk.on rect { fill: #257de0; stroke: #257de0; }
    .bd-desks .desk text { font-weight: 600; }
    .bd-desks .desk.on text { fill: #fff; }
    """
    )
    spots = traitlets.List().tag(sync=True)
    desk = traitlets.Unicode("").tag(sync=True)


@app.function(hide_code=True)
def proof(steps, height=210):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(
            steps=[{"tex": tex, "note": note} for tex, note in steps], height=height
        )
    )


@app.function(hide_code=True)
def mortgage(coupon, years, prepay):
    """Payments of a mortgage pool; each year a share `prepay` of borrowers repays early."""
    flows, balance, r = [], 100.0, coupon / 100
    for t in range(1, years + 1):
        interest, left = balance * r, years - t + 1
        level = balance * r / (1 - (1 + r) ** -left)
        principal = level - interest
        early = (balance - principal) * (prepay if t < years else 0)
        flows.append((t, interest + principal + early))
        balance -= principal + early
    return flows


@app.function(hide_code=True)
def payments(kind, rate, inflation):
    """What each kind of 10-year bond pays if rates and inflation stay at these levels."""
    if kind == "Zero-coupon":
        return [(10, 100.0)]
    if kind == "Floating rate":
        return bullet(100 * rate, 10)
    if kind == "Inflation-linked":
        return [(t, a * (1 + inflation) ** t) for t, a in bullet(1.5, 10)]
    if kind == "Callable":
        return min((bullet(4, n) for n in range(3, 11)), key=lambda f: discount(f, rate))
    if kind == "Mortgage pool":
        eager = 1 / (1 + math.exp((rate - 0.035) / 0.004))
        return mortgage(4, 10, 0.05 + 0.35 * eager)
    return bullet(4, 10)


@app.function(hide_code=True)
def chips(parts):
    """Show the pieces of a quote in a row; each is (label, value, colour)."""
    boxes = "".join(
        f'<span style="border:1px solid {c};border-radius:8px;padding:4px 10px;display:inline-block">'
        f'<span style="font-size:12px;color:{c};font-weight:600">{label}</span><br>'
        f'<b style="font-variant-numeric:tabular-nums">{value}</b></span>'
        for label, value, c in parts
    )
    return mo.Html(f'<div style="display:flex;flex-wrap:wrap;gap:8px">{boxes}</div>')


@app.function(hide_code=True)
def thirty_seconds(price):
    """US Treasury style: 99-16+ is 99 and 16.5 thirty-seconds."""
    halves = round(price * 64)
    whole, rest = divmod(halves, 64)
    return f"{whole}-{rest // 2:02d}{'+' if rest % 2 else ''}"


@app.function(hide_code=True)
def desk_quote(name, move=0.0, position=0, twist=True):
    """Bid for the example bond of a desk: anchor + spread + margin + skew, then a price.

    `move` is the market move in basis points; `position` runs from -3 (short) to 3 (long).
    `twist=False` leaves out the detail that this desk must get right.
    """
    # anchor in %, spread and half the bid-offer width in bp
    anchor, spread, half = {
        "US Treasuries": (4.10, 1, 0.3),
        "Australian govt": (4.40, 45, 1),
        "Euro inflation": (1.20, 3, 1.5),
        "Supranationals": (3.70, 32, 1),
        "US mortgages": (4.20, 130, 1.5),
        "Euro corporates": (2.80, 120, 3),
        "Bank senior": (2.80, 110, 3),
        "Emerging markets": (4.20, 250, 8),
        "US high yield": (4.00, 300, 15),
    }[name]
    if not twist:
        move = 0 if name == "US Treasuries" else move
        spread = {"Euro corporates": 105, "Supranationals": 20, "Australian govt": 0}.get(
            name, spread
        )
    skew = position * half / 2
    rate = anchor + (move + spread + half + skew) / 100
    y, unit = rate / 100, ""
    if name == "US Treasuries":
        price = discount(bullet(4, 7), y)
        unit = f" = {thirty_seconds(price)}"
    elif name == "Euro inflation":
        price = discount(bullet(1, 10), y) * (1.18 if twist else 1)
    elif name == "US mortgages":
        price = discount(mortgage(6, 30, 0.15 if twist else 0), y)
    elif name == "Bank senior":
        price = discount(bullet(5.5, 5 if twist else 6), y)
    elif name == "Emerging markets":
        price = 35 - 1.5 - 0.5 * position if twist else discount(bullet(6, 10), y)
    elif name == "US high yield":
        calls = {3: 104, 4: 102, 5: 100, 6: 100, 7: 100} if twist else {7: 100}
        price = min(
            discount([(t, 8 + (back if t == n else 0)) for t in range(1, n + 1)], y)
            for n, back in calls.items()
        )
    else:
        coupon, years = {
            "Australian govt": (4.5, 10),
            "Supranationals": (4, 5),
            "Euro corporates": (4, 5),
        }[name]
        price = discount(bullet(coupon, years), y)
    return {
        "anchor": anchor, "move": move, "spread": spread, "half": half, "skew": skew,
        "yield": rate, "price": price, "unit": unit,
    }  # fmt: skip


@app.cell(hide_code=True)
def _():
    # x, y: a judgement of size and of distance from a live price, not a measurement.
    DESKS = {
        "US Treasuries": {
            "x": 330, "y": 225, "bond": "US government, 4%, 7 years",
            "anchor": "Treasury futures and the newest issues",
            "sells": "One borrower, a few hundred near-identical bonds. The newest issue of each "
            "length (*on the run*) trades most.",
            "quote": "Price in 32nds, or yield. Older bonds sit close to a smooth fitted curve.",
            "hedge": "Futures, or the newest Treasury of similar length.",
            "reply": "Machines, in milliseconds. People handle very large and multi-bond trades.",
            "watch": "Speed, auctions, futures delivery, and which bonds are scarce to borrow.",
            "size": "[$1.06 trillion traded per day in 2025](https://www.sifma.org/wp-content/uploads/2025/10/SIFMA-Research-Quarterly-Fixed-Income-IT-4Q25.pdf) (SIFMA)",
            "twist": "Follow the futures, live",
            "without": "You quoted from the last trade, before the market moved. Faster clients pick off a stale price.",
        },
        "Australian govt": {
            "x": 150, "y": 200, "bond": "A state of Australia, 4.5%, 10 years",
            "anchor": "3- and 10-year bond futures (futures at 95.60 mean a yield of 4.40%)",
            "sells": "One federal government, plus the states' own bonds (*semis*).",
            "quote": "In yield, not price: futures yield + a gap for each bond; states add a spread on top.",
            "hedge": "The futures. They settle in cash against a basket's average yield, so nobody delivers a bond.",
            "reply": "Machines for federal bonds, a mix for the states.",
            "watch": "Quarterly futures rolls, and covering Sydney hours while other centres sleep.",
            "size": "[State bonds: a record A$550 billion in 2023](https://www.rba.gov.au/publications/bulletin/2024/jan/recent-developments-in-the-semi-government-bond-market.html) (RBA)",
            "twist": "Add the state's spread",
            "without": "You priced a state like the federal government. States trade at higher yields, mostly because they are harder to sell.",
        },
        "Euro inflation": {
            "x": 130, "y": 150, "bond": "A euro linker, 1% real coupon, 10 years",
            "anchor": "Real yields: the normal government yield minus expected inflation",
            "sells": "A few dozen government bonds whose payments grow with consumer prices.",
            "quote": "A *real* price from a *real* yield. The cash paid is real price × index ratio.",
            "hedge": "Normal bonds or futures for rates, inflation swaps for inflation.",
            "reply": "Machines for small sizes; people around inflation releases and for large trades.",
            "watch": "The index arrives late and is seasonal, and French and euro-area bonds follow different indices.",
            "size": "[37 bonds in one euro index, February 2026](https://live.euronext.com/sites/default/files/documentation/index-fact-sheets/Euronext_MTS_Euro_Government_Inflation-Linked_GR_Index_Factsheet.pdf) (Euronext)",
            "twist": "Multiply by the index ratio (1.18)",
            "without": "You paid the real price only. Prices rose 18% since issue, so the bond now owes 18% more.",
        },
        "Supranationals": {
            "x": 480, "y": 205, "bond": "A development bank, in US dollars, 4%, 5 years",
            "anchor": "The swap curve of the bond's own currency",
            "sells": "Very safe borrowers (*SSA*: sovereigns, supranationals, agencies) that issue in many currencies.",
            "quote": "Mid-swaps plus or minus a few bp (*MS + 32*), cross-checked against government bonds.",
            "hedge": "Swaps or government futures, in each currency.",
            "reply": "Machines for large, recent bonds; people for unusual currencies.",
            "watch": "The same name trades in five currencies. Turning one into another has a cost: the *cross-currency basis*.",
            "size": "",
            "twist": "Convert the euro spread to dollars (+12 bp)",
            "without": "You reused the issuer's euro spread for its dollar bond and ignored the cost of swapping currencies.",
        },
        "US mortgages": {
            "x": 650, "y": 170, "bond": "A government-backed pool of 6% home loans",
            "anchor": "Forward contracts on standard pools (*TBA*) and Treasuries",
            "sells": "Huge numbers of home-loan pools. Default is guaranteed away; early repayment isn't.",
            "quote": "Price of the TBA contract plus a *pay-up* for a better pool; compared by OAS.",
            "hedge": "TBAs, Treasury futures, swaps, options.",
            "reply": "Machines for TBAs, people for special pools and slices.",
            "watch": "When rates fall, borrowers refinance: the bond shortens just when you want it long.",
            "size": "[$356 billion of mortgage bonds traded per day in 2025](https://www.sifma.org/wp-content/uploads/2025/10/SIFMA-Research-Quarterly-Fixed-Income-IT-4Q25.pdf) (SIFMA, all types)",
            "twist": "Expect 15% a year to repay early",
            "without": "You assumed that nobody refinances. Above 100, each early repayment returns only 100, so you overpaid.",
        },
        "Euro corporates": {
            "x": 640, "y": 118, "bond": "Harbour Foods, 4%, 5 years",
            "anchor": "The euro swap curve",
            "sells": "Thousands of bonds from hundreds of solid (*investment grade*) companies.",
            "quote": "Mid-swaps + spread, as I-, Z- or asset swap spread, read off a curve fitted per company.",
            "hedge": "Government futures for rates; a credit index (iTraxx) for general spread moves.",
            "reply": "Machines for small sizes in active names, people for large blocks.",
            "watch": "Many bonds don't trade for weeks, so borrow information from the company's other bonds.",
            "size": "",
            "twist": "Read the spread off the company's curve (120 bp)",
            "without": "You used this bond's last trade, weeks old, at 105 bp. The company's other bonds have since moved to 120.",
        },
        "Bank senior": {
            "x": 440, "y": 105, "bond": "A bank, 5.5%, 6 years, callable after 5 (*6NC5*)",
            "anchor": "The euro swap curve",
            "sells": "Bank bonds at several ranks: who takes losses first is written in law.",
            "quote": "Mid-swaps + spread, with one curve per bank *and per rank*.",
            "hedge": "Government futures or swaps; the credit index for banks.",
            "reply": "Machines for the senior ranks, people for the riskier ones (Tier 2, AT1).",
            "watch": "Rank, call dates and rules. In 2023 Credit Suisse's AT1 bonds were written to zero.",
            "size": "",
            "twist": "Price to the call date, year 5",
            "without": "You priced to year 6. In its last year the bond stops counting for the bank's safety buffer, so it is usually repaid after year 5.",
        },
        "Emerging markets": {
            "x": 500, "y": 62, "bond": "A country that has just stopped paying, 6%, 10 years",
            "anchor": "US Treasuries, or the expected recovery once payments stop",
            "sells": "Dollar bonds of dozens of countries and their companies, from very safe to defaulted.",
            "quote": "Treasury + spread while a country pays; plain cash price once it may not.",
            "hedge": "Treasuries for rates, credit default swaps for some countries.",
            "reply": "Machines for safe, liquid countries. People for the rest.",
            "watch": "Elections, sanctions and debt talks. One headline can reprice a whole country.",
            "size": "[Over $1.4 trillion of countries' hard-currency bonds in 2025](https://www.imf.org/-/media/files/publications/gfsr/2025/october/english/ch3.pdf.md) (IMF)",
            "twist": "Price the recovery (about 35)",
            "without": "You discounted promises that won't be kept. In default, a bond is worth what holders expect to recover.",
        },
        "US high yield": {
            "x": 650, "y": 50, "bond": "A riskier company, 8%, 7 years, callable from year 3",
            "anchor": "US Treasuries",
            "sells": "Bonds of riskier companies. Each has its own story, contract and call dates.",
            "quote": "*Yield to worst*: the lowest yield over all call dates. Cash price if in trouble.",
            "hedge": "A credit index (CDX HY), sometimes the company's shares. Rates matter less.",
            "reply": "Mostly people; machines for small sizes and whole baskets.",
            "watch": "Earnings, refinancing, takeovers and the small print (*covenants*).",
            "size": "[1,851 bonds from 889 companies, November 2026](https://www.msci.com/indexes/index/730306/msci-usd-high-yield-corporate-bond-index) (MSCI index)",
            "twist": "Price to the worst call date",
            "without": "You priced to year 7. If the company can borrow more cheaply, it repays you early and you overpaid.",
        },
    }  # fmt: skip
    return (DESKS,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Bond math and bond trading

    A bond is a loan that you can sell. Price one, find what moves it, then sit at nine trading desks
    that each quote it their own way.

    *For education only, not investment advice. All bonds and rates are invented; market figures link
    to their source.*
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Price<br/>and yield"] -->|"how much does<br/>it move?"| B["2. Duration"]
        B -->|"whose yield<br/>moved?"| C["3. Spread"]
        C -->|"what if payments<br/>aren't fixed?"| D["4. Bond<br/>types"]
        D -->|"each type has<br/>a specialist"| E["5. Trading<br/>desks"]
    """)
    return


@app.cell(hide_code=True)
def _():
    later_rate = mo.ui.slider(0, 12, 1, value=5, label="yearly rate %", show_value=True)
    return (later_rate,)


@app.cell(hide_code=True)
def _(later_rate):
    _r = later_rate.value / 100
    _bars = (
        alt.Chart(pd.DataFrame({"year": range(11), "worth": [100 / (1 + _r) ** t for t in range(11)]}))
        .mark_bar(color=BLUE)
        .encode(
            x="year:O",
            y=alt.Y("worth:Q", title="worth today", scale=alt.Scale(domain=[0, 100])),
            tooltip=["year", alt.Tooltip("worth", format=".1f")],
        )
        .properties(width=360, height=170)
    )
    mo.accordion(
        {
            "Optional refresher: 100 later is worth less than 100 now": mo.vstack(
                [
                    mo.md(
                        "At rate $r$, 1 today grows to $(1+r)^t$ after $t$ years. So 100 paid in year "
                        r"$t$ is worth $\dfrac{100}{(1+r)^t}$ today."
                    ),
                    later_rate,
                    _bars,
                ]
            ),
            "Optional refresher: percent and basis points": mo.md(
                "Rates move in tiny steps, so traders count **basis points** (bp): "
                "1 bp = 0.01%, and 100 bp = 1%. From 4.00% to 4.25% is 25 bp."
            ),
            "Optional refresher: the slope of a curve": mo.md(
                r"""
                The slope $\frac{dP}{dy}$ says how much $P$ changes per tiny step of $y$.
                For $\frac{1}{(1+y)^t}$ it is $\frac{-t}{(1+y)^{t+1}}$: negative, and larger for later years.
                """
            ),
            "Optional refresher: what is an interest rate swap?": mo.vstack(
                [
                    mo.md(
                        "Two sides swap interest on the same amount: one pays a **fixed** rate, the "
                        "other the **floating** short-term rate. The fixed rate that makes it fair is "
                        "the **swap rate**."
                    ),
                    mo.mermaid("""
                    graph LR
                        A["You"] -->|"fixed 2.8%"| B["Swap dealer"]
                        B -->|"floating rate"| A
                    """),
                ]
            ),
            "Optional refresher: words of a dealer": mo.md("""
            | Word | Meaning |
            | :--- | :--- |
            | bid / offer | the price at which the dealer buys / sells |
            | long / short | owns the bond / has sold it without owning it |
            | request for quote (RFQ) | a client asks a few dealers for a price |
            | hedge | a second trade that cancels a risk |
            | liquid | easy to trade quickly near the last price |
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Price and yield

    Harbour Foods borrows 100 for 5 years and pays 4 a year (the **coupon**). Grey is what it promises,
    blue is what that is worth today. **Drag the dot** to change the yield.
    """)
    return


@app.cell(hide_code=True)
def _():
    price_board = mo.ui.anywidget(PriceBoard())
    return (price_board,)


@app.cell(hide_code=True)
def _(price_board):
    _v = price_board.value
    _c, _y = _v["coupon"], _v["rate"]
    _p = discount(bullet(_c, _v["years"]), _y / 100)
    if abs(_p - 100) < 0.005:
        _say = "**At par:** the coupon equals the yield, so the price is exactly 100."
    elif _p < 100:
        _say = (
            f"**Discount:** it pays {_c:g}% while the market asks {_y:g}%. Buyers want "
            f"{100 - _p:.2f} off to make up for it."
        )
    else:
        _say = (
            f"**Premium:** it pays {_c:g}% while the market asks only {_y:g}%. Buyers pay "
            f"{_p - 100:.2f} extra for that."
        )
    mo.vstack(
        [
            price_board,
            mo.callout(mo.md(_say), kind="info"),
            mo.md(
                r"$$P = \sum_{t=1}^{n} \frac{\text{payment}_t}{(1+y)^t}$$"
                "\n\nThe **yield** $y$ is the one rate that turns the payments into the price. "
                "Price up means yield down: every fraction shrinks as $y$ grows."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    _rows = []
    for _day in range(3 * 73 + 1):
        _t = _day / 73  # five-day steps
        _dirty = sum(
            a / 1.05 ** (year - _t) for year, a in bullet(4, 5) if year > _t
        )
        _rows += [
            {"year": _t, "price": _dirty, "kind": "dirty (cash paid)"},
            {"year": _t, "price": _dirty - 4 * (_t % 1), "kind": "clean (quoted)"},
        ]
    _saw = (
        alt.Chart(pd.DataFrame(_rows))
        .mark_line()
        .encode(
            x=alt.X("year:Q", title="years since issue", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("price:Q", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "kind:N", title=None, scale=alt.Scale(domain=["dirty (cash paid)", "clean (quoted)"], range=[BLUE, GREY]), legend=alt.Legend(orient="top")
            ),
            tooltip=[alt.Tooltip("year", format=".2f"), alt.Tooltip("price", format=".2f"), "kind"],
        )
        .properties(width=520, height=200)
    )
    mo.ui.tabs(
        {
            "Why is the price 100 when coupon = yield?": proof(
                [
                    (r"P = \frac{c + 100}{1+y} \quad (n = 1)", "one year left, coupon c = 100y"),
                    (r"P = \frac{100(1+y)}{1+y} = 100", "so with one year left it is worth 100"),
                    (r"P = \frac{c + P_{\text{next year}}}{1+y}", "with more years: a coupon, plus next year's price"),
                    (r"P = \frac{100y + 100}{1+y} = 100", "next year's price is 100, so today's is too"),
                    (r"\text{repeat backwards} \Rightarrow P = 100", "for any number of years"),
                ]
            ),
            "What if I buy between coupons?": mo.vstack(
                [
                    mo.md(
                        "The seller earned part of the next coupon, so the buyer pays it on top: "
                        "**dirty price = clean price + accrued interest**. Screens show the clean "
                        "price, because it doesn't jump on coupon days (yield fixed at 5% here)."
                    ),
                    _saw,
                ]
            ),
            "How is it done in real markets?": mo.md(
                "This lesson uses one coupon a year and whole years. Many real bonds, such as US "
                "Treasuries, pay twice a year, and each market counts days its own way. The idea is "
                "the same; the last decimals change."
            ),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Duration

    Section 1's price moved with the yield, but by how much? Put the payments on a plank, each as heavy
    as its value today, and **drag the support until it balances**.
    """)
    return


@app.cell(hide_code=True)
def _():
    balance = mo.ui.anywidget(Balance())
    jump = mo.ui.slider(-300, 300, 10, value=200, label="yield jumps by (bp)", show_value=True)
    return balance, jump


@app.cell(hide_code=True)
def _(balance):
    _v = balance.value
    _f, _y = bullet(_v["coupon"], _v["years"]), _v["rate"] / 100
    _d, _p = duration(_f, _y), discount(_f, _y)
    _found = abs(_d - min(_v["support"], _v["years"])) < 0.05
    mo.vstack(
        [
            balance,
            mo.callout(
                mo.md(
                    f"**{_d:.2f} years** is the average wait for your money: the **Macaulay "
                    f"duration**. Divide by $1+y$ and you get the **modified duration, "
                    f"{_d / (1 + _y):.2f}**: if the yield rises by 1%, the price falls by about "
                    f"{_d / (1 + _y):.2f}%. Now try a coupon of 0."
                    if _found
                    else "Find the balance point first. Its position will tell you how risky the bond is."
                ),
                kind="success" if _found else "info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Why is the balance point the sensitivity?": proof(
                [
                    (r"P = \sum_t \frac{a_t}{(1+y)^t}", "the price"),
                    (r"\frac{dP}{dy} = -\sum_t \frac{t\,a_t}{(1+y)^{t+1}}", "slope of each term"),
                    (r"-\frac{1}{P}\frac{dP}{dy} = \frac{1}{1+y} \sum_t t \cdot \frac{a_t/(1+y)^t}{P}", "divide by P: each year times its share of the value"),
                    (r"D = \sum_t t \, w_t, \qquad w_t = \frac{a_t/(1+y)^t}{P}", "that average is the balance point, since the weights add to 1"),
                    (r"\frac{\Delta P}{P} \approx -\frac{D}{1+y}\,\Delta y", "so the balance point gives the percentage loss"),
                ]
            ),
            "Why is the error always in your favour?": proof(
                [
                    (r"\frac{d^2P}{dy^2} = \sum_t \frac{t(t+1)\,a_t}{(1+y)^{t+2}}", "slope of the slope"),
                    (r"\frac{d^2P}{dy^2} > 0", "every payment is positive and fixed"),
                    (r"\Rightarrow \text{the curve lies above its tangent}", "it bends upwards everywhere: convexity"),
                    (r"\frac{\Delta P}{P} \approx -\frac{D}{1+y}\Delta y + \frac{C}{2}(\Delta y)^2", "C is the convexity: the second term adds back the bend"),
                ]
            ),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _(balance, jump):
    _v = balance.value
    _f, _y = bullet(_v["coupon"], _v["years"]), _v["rate"] / 100
    _p, _d, _c = discount(_f, _y), duration(_f, _y) / (1 + _y), convexity(_f, _y)
    _dy = max(jump.value / 1e4, -_y)
    _real = discount(_f, _y + _dy)
    _line, _bend = _p * (1 - _d * _dy), _p * (1 - _d * _dy + _c * _dy**2 / 2)
    _grid = [k / 1000 for k in range(0, 161, 2)]
    _curves = pd.DataFrame(
        [{"yield": 100 * g, "price": discount(_f, g), "line": "real price"} for g in _grid]
        + [
            {"yield": 100 * g, "price": _p * (1 - _d * (g - _y)), "line": "duration only"}
            for g in _grid
        ]
    )
    _chart = (
        alt.Chart(_curves)
        .mark_line(clip=True, strokeWidth=3)
        .encode(
            x=alt.X("yield:Q", title="yield %"),
            y=alt.Y("price:Q", title="price", scale=alt.Scale(zero=False, domainMin=min(_real, _line, 60) - 5)),
            color=alt.Color(
                "line:N",
                title=None,
                scale=alt.Scale(domain=["real price", "duration only"], range=[BLUE, VIOLET]),
                legend=alt.Legend(orient="top"),
            ),
        )
    )
    _gap = pd.DataFrame([{"yield": 100 * (_y + _dy), "low": _line, "high": _real}])
    _bar = (
        alt.Chart(_gap)
        .mark_rule(color=RED, strokeWidth=5)
        .encode(x="yield:Q", y=alt.Y("low:Q", title="price"), y2="high:Q")
    )
    _dots = (
        alt.Chart(pd.DataFrame({"yield": [100 * _y, 100 * (_y + _dy)], "price": [_p, _real]}))
        .mark_circle(size=110, color=BLUE, opacity=1)
        .encode(x="yield:Q", y="price:Q")
    )
    _loss = dv01(_f, _y) * 100_000
    mo.vstack(
        [
            mo.md("**How good is the estimate?** Jump the yield of the bond above."),
            jump,
            (_chart + _bar + _dots).properties(width=560, height=240),
            mo.md(
                f"| New price | | Error |\n| :--- | :--- | :--- |\n| real | {_real:.2f} | |\n"
                f"| duration only | {_line:.2f} | {_line - _real:+.2f} |\n"
                f"| duration + convexity | {_bend:.2f} | {_bend - _real:+.2f} |"
            ),
            mo.md(
                f"**What traders say instead:** *DV01*, the money lost when the yield rises by 1 bp. "
                f"On a face value of 10 million of this bond it is **{_loss:,.0f}**."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Spread

    Section 2 treated the yield as one number. It has two parts: what the **market** pays anyone safe,
    and the extra this **bond** pays, its **spread**. Drag the blue bond, or the orange market rates.
    """)
    return


@app.cell(hide_code=True)
def _():
    spread_board = mo.ui.anywidget(SpreadBoard())
    return (spread_board,)


@app.cell(hide_code=True)
def _(spread_board):
    _bars = {b["name"]: b["bp"] for b in spread_board.value["view"]["bars"]}
    _price, _k = spread_board.value["view"]["price"], spread_board.value["knots"]
    _iz, _za = abs(_bars["I"] - _bars["Z"]), abs(_bars["Z"] - _bars["ASW"])
    _why = []
    if len(set(_k)) == 1:
        _why.append("**Flat curve:** I and Z are the same, because every year has the same rate.")
    elif _iz >= 5:
        _why.append(
            f"**I and Z differ by {_iz:.0f} bp:** the curve isn't flat, so one point can't stand for "
            "every payment."
        )
    else:
        _why.append("On a curve like this, I and Z are nearly the same.")
    if abs(_price - 100) < 8:
        _why.append("**Near 100**, the asset swap spread is close to Z.")
    elif _za >= 5:
        _why.append(
            f"**Z and asset swap differ by {_za:.0f} bp:** the price is far from 100, but the swap is "
            "always on 100."
        )
    mo.vstack(
        [
            spread_board,
            mo.callout(
                mo.md(" ".join(_why) or "Four measures of the same extra pay. Try the buttons."),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(spread_board):
    _v = spread_board.value
    _a = next(b["bp"] for b in _v["view"]["bars"] if b["name"] == "ASW")
    mo.ui.tabs(
        {
            "What is an asset swap?": mo.vstack(
                [
                    mo.md(
                        f"You pay 100 for a bond worth {_v['view']['price']:.2f}, pass its fixed coupons "
                        "on, and receive floating interest plus the spread. You keep the risk that the "
                        "company fails, and lose most of the interest rate risk."
                    ),
                    mo.mermaid(f"""
                    graph LR
                        B["Bond"] -->|"coupon {_v["coupon"]:g}"| Y["You"]
                        Y -->|"coupon {_v["coupon"]:g}"| D["Swap dealer"]
                        D -->|"floating + {_a:.0f} bp"| Y
                    """),
                ]
            ),
            "Where does its formula come from?": proof(
                [
                    (r"\text{swap value to you} = 100 - P", "you paid 100 for a bond worth P, so the swap must repay the gap"),
                    (r"\text{floating leg} = 100 - 100\,d_n", "floating interest on 100; d is today's value of 1 paid in a year"),
                    (r"100 - 100\,d_n + A \sum_t 100\,d_t - \sum_t c\,d_t = 100 - P", "receive floating + spread A, pay coupons c"),
                    (r"A \sum_t 100\,d_t = \sum_t c\,d_t + 100\,d_n - P", "rearrange"),
                    (r"A = \frac{P_{\text{swap curve}} - P}{100 \sum_t d_t}", "value on the swap curve, minus price, spread over the years"),
                ],
                height=230,
            ),
            "Why is I = Z on a flat curve?": proof(
                [
                    (r"P = \sum_t \frac{a_t}{(1 + r_t + Z)^t}", "the Z-spread: year t has its own rate"),
                    (r"r_t = r \text{ for every } t", "flat curve"),
                    (r"P = \sum_t \frac{a_t}{(1 + (r + Z))^t}", "one rate for everything"),
                    (r"y = r + Z \;\Rightarrow\; Z = y - r = I", "but that one rate is the yield"),
                ]
            ),
            "Which one do people use?": mo.md("""
            | Spread | Measured against | Used for |
            | :--- | :--- | :--- |
            | G | one government yield | quick checks; dollar corporate bonds |
            | I | one swap rate | quick quotes, especially in euros |
            | Z | the whole swap (or government) curve | comparing bonds with fixed payments |
            | Asset swap | an actual trade | banks that borrow at floating rates |
            | OAS | the whole curve + a model of rate swings | bonds that can be repaid early |
            """),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    vol = mo.ui.slider(0, 40, 5, value=20, label="how much rates swing (% a year)", show_value=True)
    first_call = mo.ui.slider(1, 4, 1, value=2, label="may repay from year", show_value=True)
    return first_call, vol


@app.cell(hide_code=True)
def _(first_call, vol):
    _dfs = factors(curve_points(KNOTS, 5))
    _tree = rate_tree(_dfs, vol.value / 100)
    _oas = 0.012
    _plain = tree_price(_tree, 4, _oas)
    _call = tree_price(_tree, 4, _oas, first_call.value)
    _z = 1e4 * solve(lambda z: value_on_curve(bullet(4, 5), _dfs, z) - _call, -0.3, 5)
    _parts = pd.DataFrame(
        [
            {"part": "OAS: pay for risk", "bp": 120, "order": 0},
            {"part": "cost of the call option", "bp": _z - 120, "order": 1},
        ]
    )
    _bar = (
        alt.Chart(_parts)
        .mark_bar(height=34)
        .encode(
            x=alt.X("bp:Q", title="Z-spread (bp)", scale=alt.Scale(domain=[0, 200])),
            color=alt.Color(
                "part:N",
                title=None,
                sort=None,
                scale=alt.Scale(domain=list(_parts["part"]), range=[GREEN, RED]),
                legend=alt.Legend(orient="top", labelLimit=300),
            ),
            order="order:Q",
            tooltip=["part", alt.Tooltip("bp", format=".1f")],
        )
        .properties(width=520, height=60)
    )
    mo.vstack(
        [
            mo.md(
                "**OAS: when the borrower can repay early.** If rates fall, Harbour Foods would borrow "
                "more cheaply and repay you at 100. The **option-adjusted spread** is what remains of Z "
                "after paying for that right."
            ),
            mo.hstack([vol, first_call], justify="start", wrap=True),
            _bar,
            mo.md(
                f"Same company, same risk (OAS 120 bp): the normal bond is worth **{_plain:.2f}**, the "
                f"callable one **{_call:.2f}**. Its Z-spread of **{_z:.0f} bp** looks generous, but "
                f"{_z - 120:.0f} bp of it pays for the option."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Types of bonds

    So far every payment was fixed. Pick a type, **move rates and inflation**, and see what gives way:
    the payments or the price. All run for 10 years and start near 100, except the zero-coupon bond.
    """)
    return


@app.cell(hide_code=True)
def _():
    KINDS = {
        "Fixed rate": "Payments never change, so the price takes the whole hit. Most bonds.",
        "Zero-coupon": "One payment at the end: its duration is its full life, the most sensitive of all.",
        "Floating rate": "Payments follow the market, so the price hardly moves. Spread risk remains.",
        "Inflation-linked": "Payments grow with prices. Only the **real** yield (above inflation) moves the "
        "price: raise both sliders by the same amount.",
        "Callable": "The borrower repays when that is cheap for it (from year 3), so the price gets stuck near "
        "100 when rates fall. You keep the losses, but not the gains.",
        "Mortgage pool": "Homeowners repay a little every year, and refinance when rates fall. The bond "
        "shortens in good times and lengthens in bad times (a toy rule for behaviour).",
    }
    kind = mo.ui.radio(list(KINDS), value="Callable", inline=True)
    kind_rate = mo.ui.slider(1, 8, 0.25, value=2, label="market rate %", show_value=True)
    kind_infl = mo.ui.slider(0, 5, 0.25, value=2.5, label="inflation %", show_value=True)
    return KINDS, kind, kind_infl, kind_rate


@app.cell(hide_code=True)
def _(KINDS, kind, kind_infl, kind_rate):
    _r, _i = kind_rate.value / 100, kind_infl.value / 100
    _flows = payments(kind.value, _r, _i)
    _bars = (
        alt.Chart(
            pd.DataFrame(
                [{"year": t, "paid": a, "when": "at 4% and 2.5% inflation"} for t, a in payments(kind.value, 0.04, 0.025)]
                + [{"year": t, "paid": a, "when": "now"} for t, a in _flows]
            )
        )
        .mark_bar()
        .encode(
            x=alt.X("year:O", scale=alt.Scale(domain=list(range(1, 11)))),
            xOffset="when:N",
            y=alt.Y("paid:Q", title="payment"),
            color=alt.Color(
                "when:N",
                title=None,
                scale=alt.Scale(domain=["at 4% and 2.5% inflation", "now"], range=["#c3c8d0", BLUE]),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=["year", alt.Tooltip("paid", format=".1f"), "when"],
        )
        .properties(width=300, height=210)
    )  # fmt: skip
    _grid = [k / 400 for k in range(4, 33)]
    _lines = pd.DataFrame(
        [
            {"rate": 100 * g, "price": discount(payments(k, g, _i), g), "type": k}
            for k in KINDS
            for g in _grid
        ]
    )
    _price = discount(_flows, _r)
    _others = (
        alt.Chart(_lines)
        .mark_line(color=GREY, opacity=0.4)
        .encode(
            x=alt.X("rate:Q", title="market rate %"),
            y=alt.Y("price:Q", scale=alt.Scale(domain=[40, 140], clamp=True)),
            detail="type:N",
            tooltip=["type"],
        )
    )
    _this = (
        alt.Chart(_lines[_lines["type"] == kind.value])
        .mark_line(color=BLUE, strokeWidth=4)
        .encode(x="rate:Q", y="price:Q")
    )
    _dot = (
        alt.Chart(pd.DataFrame({"rate": [100 * _r], "price": [_price]}))
        .mark_circle(size=130, color=BLUE, opacity=1)
        .encode(x="rate:Q", y="price:Q", tooltip=[alt.Tooltip("price", format=".2f")])
    )
    _up, _down = (discount(payments(kind.value, _r + h, _i), _r + h) for h in (0.0025, -0.0025))
    _dur = (_down - _up) / 0.005 / _price
    mo.vstack(
        [
            kind,
            mo.hstack([kind_rate, kind_infl], justify="start", wrap=True),
            mo.hstack(
                [_bars, (_others + _this + _dot).properties(width=300, height=210)],
                justify="start",
                wrap=True,
            ),
            mo.md(
                f"**{kind.value}: price {_price:.2f}, falls about {abs(_dur):.1f}% if rates rise 1%.** "
                f"{KINDS[kind.value]}"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Why does a floating-rate bond stay at 100?** Assume the borrower is as safe as the market rate."),
            proof(
                [
                    (r"\text{last year: } \frac{100 + 100\,r}{1 + r} = 100", "pays the market rate r, discounted at r"),
                    (r"\text{year before: } \frac{100\,r' + 100}{1 + r'} = 100", "a coupon at that year's rate, plus a bond worth 100"),
                    (r"\text{and so on back to today}", "whatever the future rates turn out to be"),
                ],
                height=190,
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Trading desks

    Each type from section 4 attracts its own specialists. A client asks nine desks: *"Your bid,
    please?"* **Click a desk** and answer.
    """)
    return


@app.cell(hide_code=True)
def _(DESKS):
    desk_map = mo.ui.anywidget(
        DeskMap(
            spots=[{"name": n, "x": d["x"], "y": d["y"]} for n, d in DESKS.items()],
            desk="Euro corporates",
        )
    )
    market_move = mo.ui.slider(-50, 50, 5, value=10, label="market moves (bp)", show_value=True)
    held = mo.ui.slider(-3, 3, 1, value=0, label="our position: short ← → long", show_value=True)
    careful = mo.ui.switch(value=False, label="use the desk's special knowledge")
    return careful, desk_map, held, market_move


@app.cell(hide_code=True)
def _(DESKS, careful, desk_map, held, market_move):
    _name = desk_map.value["desk"]
    _d = DESKS[_name]
    _q = desk_quote(_name, market_move.value, held.value, careful.value)
    _good = desk_quote(_name, market_move.value, held.value)
    _cash = _name == "Emerging markets" and careful.value
    _spread_name = "real" if _name == "Euro inflation" else "spread"
    _chips = [
        ("live anchor", f"{_q['anchor'] + _q['move'] / 100:.2f}%", ORANGE),
        (_spread_name if _name != "Euro inflation" else "this bond", f"{_q['spread']:+g} bp", GREEN),
        ("dealer's margin", f"{_q['half']:+g} bp", GREY),
        ("skew for our position", f"{_q['skew']:+.2f} bp", GREY),
        ("yield", f"{_q['yield']:.3f}%", BLUE),
        ("our bid", f"{_q['price']:.2f}{_q['unit']}", BLUE),
    ]
    if _cash:
        _chips = [
            ("expected recovery", "35.00", ORANGE),
            ("dealer's margin", "−1.50", GREY),
            ("skew for our position", f"{0.0 - 0.5 * held.value:+.2f}", GREY),
            ("our bid", f"{_q['price']:.2f}", BLUE),
        ]
    _gap = _q["price"] - _good["price"]
    if careful.value:
        _say, _tone = f"**{_d['twist']}: done.** This is the desk's fair bid.", "success"
    elif abs(_gap) < 0.005:
        _say, _tone = "Right by luck: the market hasn't moved, so an old price still works.", "info"
    else:
        _worse = "too much" if _gap > 0 else "too little"
        _money = abs(_gap) * 1e4
        _result = f"so we overpay {_money:,.0f} per million" if _gap > 0 else "so the client sells elsewhere"
        _say = f"**{abs(_gap):.2f} {_worse}**, {_result}. {_d['without']}"
        _tone = "danger"
    _table = "\n".join(
        f"| {label} | {_d[key]} |"
        for label, key in [
            ("Trades", "sells"), ("Anchor", "anchor"), ("Quotes", "quote"), ("Hedges with", "hedge"),
            ("Who answers", "reply"), ("Watches", "watch"), ("Size", "size"),
        ]
        if _d[key]
    )  # fmt: skip
    mo.vstack(
        [
            desk_map,
            mo.md(f"### {_name}\nThe client wants to sell: **{_d['bond']}**"),
            mo.hstack([careful, market_move, held], justify="start", wrap=True),
            chips(_chips),
            mo.callout(mo.md(_say), kind=_tone),
            mo.md(f"| | |\n| :--- | :--- |\n{_table}"),
            mo.md("*Positions on the map are a rough judgement, not measurements.*"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                r"""
                **One machine, nine settings.** Every desk computes the same thing:

                $$\text{quoted yield} = \text{anchor} + \text{spread} \pm \text{margin} + \text{skew}$$

                Already long? The skew raises the yield you bid, which lowers your price, so fewer clients
                sell to you.
                """
            ),
            mo.ui.anywidget(
                MatchingWidget(
                    question="Whose quote is it?",
                    left=["99-16+", "MS + 120", "Real yield 1.25%", "Yield to worst 7.15%", "33.5, cash price"],
                    right=[
                        "Emerging markets, after a default",
                        "US high yield",
                        "US Treasuries",
                        "Euro inflation",
                        "Euro corporates",
                    ],
                    correct_matches={0: 2, 1: 4, 2: 3, 3: 1, 4: 0},
                )
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Putting it together: win the trade, survive the night

    The client sold you 10 million of Harbour Foods. You now own rate risk **and** spread risk. Short a
    government bond so that a rate move no longer hurts, then see what is left.
    """)
    return


@app.cell(hide_code=True)
def _():
    hedge_years = mo.ui.radio(
        {"5-year government": 5, "10-year government": 10},
        value="5-year government",
        inline=True,
        label="short a",
    )
    hedge_size = mo.ui.slider(0, 15, 0.1, value=0, label="amount (million)", show_value=True)
    rates_up = mo.ui.slider(-50, 50, 5, value=25, label="all rates move (bp)", show_value=True)
    steeper = mo.ui.slider(-30, 30, 5, value=0, label="10-year moves extra (bp)", show_value=True)
    wider = mo.ui.slider(-50, 50, 5, value=0, label="spread moves (bp)", show_value=True)
    return hedge_size, hedge_years, rates_up, steeper, wider


@app.cell(hide_code=True)
def _(hedge_size, hedge_years, rates_up, steeper, wider):
    _bond, _y = bullet(4, 5), 0.04
    _n = hedge_years.value
    _gy = curve_points(KNOTS, 10)[_n - 1] - GOVT_GAP
    _govt = bullet(100 * _gy, _n)
    _dr, _extra, _ds = rates_up.value / 1e4, steeper.value / 1e4, wider.value / 1e4
    _start = discount(_bond, _y)
    _after_rates = discount(_bond, _y + _dr)
    _after_all = discount(_bond, _y + _dr + _ds)
    _hedge_move = _dr + (_extra if _n == 10 else 0)
    _face, _short = 10e6 / 100, hedge_size.value * 1e6 / 100
    _parts = {
        "margin earned (3 bp)": 3 * dv01(_bond, _y) * _face,
        "bond: rates": (_after_rates - _start) * _face,
        "bond: spread": (_after_all - _after_rates) * _face,
        "hedge": -(discount(_govt, _gy + _hedge_move) - 100) * _short,
    }
    _total = sum(_parts.values())
    _table = pd.DataFrame(
        [{"part": k, "money": v, "sign": v >= 0} for k, v in {**_parts, "total": _total}.items()]
    )
    _chart = (
        alt.Chart(_table)
        .mark_bar(height=22)
        .encode(
            x=alt.X("money:Q", title="profit or loss", scale=alt.Scale(domain=[-500_000, 500_000])),
            y=alt.Y("part:N", sort=list(_table["part"]), title=None, axis=alt.Axis(labelLimit=200)),
            color=alt.Color(
                "sign:N", legend=None, scale=alt.Scale(domain=[True, False], range=[BLUE, RED])
            ),
            tooltip=["part", alt.Tooltip("money", format=",.0f")],
        )
        .properties(width=480, height=170)
    )
    _mine, _theirs = dv01(_bond, _y) * _face, dv01(_govt, _gy) * _short
    _off = abs(_mine - _theirs) / _mine
    if _off >= 0.02:
        _say = (
            f"Your bond loses **{_mine:,.0f}** per bp, your hedge gains **{_theirs:,.0f}**. "
            "Match them: that is a DV01 hedge."
        )
        _tone = "info"
    elif _n == 10 and steeper.value:
        _say = "DV01 matches, yet you are exposed: the 5- and 10-year rates **moved differently**."
        _tone = "warn"
    elif wider.value:
        _say = "Rates are hedged. What remains is **the spread**: the risk you are really paid to hold."
        _tone = "warn"
    else:
        _say = (
            f"**Hedged:** {_mine:,.0f} against {_theirs:,.0f} per bp. Rates barely matter now. "
            "Widen the spread, or try the 10-year with an extra move."
        )
        _tone = "success"
    mo.vstack(
        [
            mo.hstack([hedge_years, hedge_size], justify="start", wrap=True),
            mo.hstack([rates_up, steeper, wider], justify="start", wrap=True),
            _chart,
            mo.callout(mo.md(_say), kind=_tone),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Why does matching DV01 leave only the spread?**"),
            proof(
                [
                    (r"\Delta y_{\text{bond}} = \Delta r + \Delta s", "the bond's yield is market rate + spread"),
                    (r"\text{bond} \approx -\text{DV01}_b\,(\Delta r + \Delta s)", "from section 2, for small moves in bp"),
                    (r"\text{hedge} \approx +\text{DV01}_h\,\Delta r", "a short government bond has no company spread"),
                    (r"\text{DV01}_h = \text{DV01}_b \;\Rightarrow\; \text{total} \approx -\text{DV01}_b\,\Delta s", "the rate terms cancel, if both rates move alike"),
                ]
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    _code = "\n\n".join(
        inspect.getsource(f).rstrip()
        for f in (discount, bullet, solve, yield_of, duration, factors, value_on_curve, spreads)
    )
    mo.accordion(
        {
            "The maths as Python code": mo.md(f"```python\n{_code}\n```"),
            "Where to read more": mo.md(
                "- Treasury and mortgage trading volumes: [SIFMA](https://www.sifma.org/wp-content/uploads/2025/10/SIFMA-Research-Quarterly-Fixed-Income-IT-4Q25.pdf)\n"
                "- Australian states: [RBA Bulletin, January 2024](https://www.rba.gov.au/publications/bulletin/2024/jan/recent-developments-in-the-semi-government-bond-market.html)\n"
                "- How euro linkers follow inflation: [German Finance Agency](https://deutsche-finanzagentur.de/en/federal-securities/types-of-federal-securities/inflation-linked-federal-securities)\n\n"
                "Left out here: futures delivery, slices of mortgage pools, credit default swaps."
            ),
        }
    )
    return


if __name__ == "__main__":
    app.run()
