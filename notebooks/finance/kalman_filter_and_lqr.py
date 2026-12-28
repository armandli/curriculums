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
# title = "Kalman filters and LQR in finance"
# summary = "Guess a hidden price from noisy trades, then act on the guess at just the right speed."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Kalman filters and LQR in finance")

with app.setup:
    import inspect
    import math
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

    # One meaning per colour, everywhere: grey = what we see, green = the hidden truth,
    # orange = the guess before looking, blue = the estimate, violet = our action, red = cost.
    GREY, GREEN, ORANGE, BLUE, VIOLET, RED = (
        "#8a8f98", "#0f9d76", "#e8650a", "#257de0", "#8b5cf6", "#e5383b",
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
    const bell = (x, m, s) => Math.exp(-((x - m) ** 2) / (2 * s * s));
    const path = pts => pts.map(p => p.map(v => v.toFixed(1)).join(",")).join(" ");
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
    """


@app.function(hide_code=True)
def blend(guess, p, seen, r):
    """Combine a guess (variance p) with a measurement (variance r)."""
    gain = p / (p + r)
    return guess + gain * (seen - guess), (1 - gain) * p, gain


@app.function(hide_code=True)
def kalman(seen, q, r, start, p, phi=1.0, scale=None):
    """Track a hidden number x from noisy sightings.

    Each step x becomes phi * x + noise (variance q); we see scale * x + noise (variance r).
    Returns one row per step: guess before, guess after, variance after, gain, surprise, its variance.
    """
    guess, rows = start, []
    for t, z in enumerate(seen):
        h = 1.0 if scale is None else scale[t]
        before, p = phi * guess, phi * phi * p + q  # predict: time adds doubt
        surprise, s = z - h * before, h * h * p + r
        gain = p * h / s
        guess, p = before + gain * surprise, (1 - gain * h) * p  # update: data removes it
        rows.append((before, guess, p, gain, surprise, s))
    return np.array(rows)


@app.function(hide_code=True)
def extended_kalman(seen, see, slope, q, r, start, p, frozen=False):
    """Kalman filter for sightings see(x) + noise, using the tangent at the current guess."""
    guess, rows, fixed = start, [], slope(start)
    for z in seen:
        p += q
        h = fixed if frozen else slope(guess)
        expected = see(start) + fixed * (guess - start) if frozen else see(guess)
        gain = p * h / (h * h * p + r)
        guess, p = guess + gain * (z - expected), (1 - gain * h) * p
        rows.append((guess, p))
    return np.array(rows)


@app.function(hide_code=True)
def steady_gain(ratio):
    """The gain a filter settles at; also the LQR's trading speed. ratio = q / r, or 1 / cost."""
    return (-ratio + math.sqrt(ratio * ratio + 4 * ratio)) / 2


@app.function(hide_code=True)
def lqr_speeds(cost, days):
    """Fraction of the position to trade each day, to reach 0 on the last day.

    Minimizes the sum of position**2 + cost * trade**2, working backwards from the end.
    """
    speeds = [1.0]  # last day: sell everything
    for _ in range(days - 1):
        worth = cost * speeds[0]  # cost-to-go is worth * position**2
        speeds.insert(0, (1 + worth) / (1 + worth + cost))
    return speeds


@app.function(hide_code=True)
def follow(speeds, start):
    """Positions after each day's trade."""
    out = []
    for k in speeds:
        start *= 1 - k
        out.append(start)
    return out


@app.function(hide_code=True)
def plan_cost(held, start, cost):
    """(risk, impact) of holding `held` after each day's trade."""
    trades = np.diff([start, *held])
    return float(np.sum(np.square(held))), float(cost * np.sum(trades**2))


@app.function(hide_code=True)
def aim_factor(speed, phi):
    """Where to steer: this fraction of today's target, because the signal will fade."""
    return speed / (1 - (1 - speed) * phi)


@app.function(hide_code=True)
def loop_cost(filter_gain, speed, phi, r, cost):
    """Long-run average of (position - target)**2 + cost * trade**2, computed exactly.

    The target has variance 1 and fades by phi a day; we see it with noise variance r.
    Works on arrays of gains and speeds.
    """
    g, k = np.broadcast_arrays(np.asarray(filter_gain, float), np.asarray(speed, float))
    a = k * aim_factor(k, phi)
    n = np.zeros_like(g)
    one = np.ones_like(g)
    # (target, estimate, position) tomorrow = M @ today + G @ (target noise, sighting noise)
    m = np.stack(
        [
            np.stack([phi * one, n, n], -1),
            np.stack([g * phi, (1 - g) * phi, n], -1),
            np.stack([a * g * phi, a * (1 - g) * phi, 1 - k], -1),
        ],
        -2,
    )
    noise = np.stack([np.stack([one, n], -1), np.stack([g, g], -1), np.stack([a * g, a * g], -1)], -2)
    push = noise @ np.diag([1 - phi**2, r]) @ np.swapaxes(noise, -1, -2)
    spread = push
    for _ in range(12):  # doubling: sums 4096 steps of the past
        spread, m = spread + m @ spread @ np.swapaxes(m, -1, -2), m @ m
    move = np.stack([a * g * phi, a * (1 - g) * phi, -k], -1)
    late = np.einsum("...i,...ij,...j->...", move, spread, move)
    fresh = a * a * g * g * ((1 - phi**2) + r)
    miss = spread[..., 2, 2] - 2 * spread[..., 0, 2] + spread[..., 0, 0]
    return miss + cost * (late + fresh)


@app.function(hide_code=True)
def bond_price(rate):
    """Price of 100 paid in 30 years, at a yearly yield in percent."""
    return 100 / (1 + rate / 100) ** 30


@app.function(hide_code=True)
def price_slope(rate):
    """How much that price changes per 1% of yield."""
    return -0.3 * 100 / (1 + rate / 100) ** 31


@app.class_definition(hide_code=True)
class Fuse(anywidget.AnyWidget):
    """Two bell curves to drag; the third is their best blend."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const svg = make("svg", { viewBox: "0 0 740 280", class: "kf-fuse" });
      const art = make("g"), px = x => 30 + (x - 85) / 30 * 680, Y = 235;
      const pin = (fill, label, r) => make("circle", { r, class: "handle", fill, tabindex: 0,
        role: "slider", "aria-label": label });
      const side = m => m > 108 ? -1 : 1;  // keep the small dot in the picture
      const defs = [["guess", "guess_sd", "#e8650a", "our guess"], ["seen", "seen_sd", "#8a8f98", "today's trade"]];
      const pins = defs.map(([, , c, l]) => [pin(c, l, 9), pin(c, `${l}: doubt`, 6)]);
      svg.append(art, ...pins.flat()); root.append(svg); el.append(root);
      const curve = (m, s, fill) => {
        const h = 330 / (s * 2.5066), pts = [];
        for (let x = 85; x <= 115; x += 0.15) pts.push([px(x), Y - h * bell(x, m, s)]);
        art.append(make("polygon", { points: path([[px(85), Y], ...pts, [px(115), Y]]), fill,
          "fill-opacity": .22, stroke: fill, "stroke-width": 2.5 }));
        return Y - h;
      };
      const draw = () => {
        const g = k => model.get(k);
        art.replaceChildren(make("line", { x1: 30, x2: 710, y1: Y, y2: Y, class: "axis" }));
        for (let x = 85; x <= 115; x += 5) art.append(
          make("text", { x: px(x), y: Y + 40, "text-anchor": "middle" }, x));
        defs.forEach(([m, s, c, label], i) => {
          const top = curve(g(m), g(s), c);
          pins[i][0].setAttribute("cx", px(g(m))); pins[i][0].setAttribute("cy", Y);
          pins[i][1].setAttribute("cx", px(g(m) + side(g(m)) * g(s))); pins[i][1].setAttribute("cy", Y - (Y - top) * 0.607);
          pins[i][0].setAttribute("aria-valuenow", g(m)); pins[i][1].setAttribute("aria-valuenow", g(s));
          art.append(make("text", { x: px(g(m)), y: Y + 22, "text-anchor": "middle" }, label));
        });
        const w = g("guess_sd") ** 2 / (g("guess_sd") ** 2 + g("seen_sd") ** 2);
        const m = g("guess") + w * (g("seen") - g("guess")), s = Math.sqrt(1 - w) * g("guess_sd");
        const top = curve(m, s, "#257de0");
        art.append(make("text", { x: px(m), y: Math.max(top - 8, 14), class: "big", "text-anchor": "middle" },
          `blend ${m.toFixed(1)} ± ${s.toFixed(1)}`));
      };
      defs.forEach(([m, s], i) => {
        const at = x => 85 + (x - 30) / 680 * 30;
        const setM = v => { model.set(m, +clamp(v, 88, 112).toFixed(1)); model.save_changes(); };
        const setS = v => { model.set(s, +clamp(v, 0.8, 6).toFixed(1)); model.save_changes(); };
        follow(svg, pins[i][0], x => setM(at(x))); follow(svg, pins[i][1], x => setS((at(x) - model.get(m)) * side(model.get(m))));
        arrows(pins[i][0], (a, b) => setM(model.get(m) + (a + b) / 2));
        arrows(pins[i][1], (a, b) => setS(model.get(s) + (a + b) / 5));
      });
      return listen(model, ["guess", "guess_sd", "seen", "seen_sd"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    guess = traitlets.Float(97.0).tag(sync=True)
    guess_sd = traitlets.Float(3.0).tag(sync=True)
    seen = traitlets.Float(104.0).tag(sync=True)
    seen_sd = traitlets.Float(1.5).tag(sync=True)


@app.class_definition(hide_code=True)
class Track(anywidget.AnyWidget):
    """Noisy prices to drag, and the filter's estimate reacting."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const svg = make("svg", { viewBox: "0 0 740 300", class: "kf-track" });
      const [box, show] = knobs(model, [["restless", "how much the true price moves a day", -1.5, 1, 0.1,
        v => (10 ** v).toFixed(2)]]);
      const art = make("g"), dots = make("g"); svg.append(art, dots);
      const truth = document.createElement("label"), tick = document.createElement("input");
      tick.type = "checkbox"; truth.append(tick, "show the hidden truth");
      tick.addEventListener("change", () => { model.set("reveal", tick.checked); model.save_changes(); });
      box.append(truth); root.append(box, svg); el.append(root);
      const n = model.get("seen").length, px = t => 36 + t / (n - 1) * 690, py = v => 265 - (v - 86) / 28 * 250;
      const points = model.get("seen").map((_, i) => {
        const c = make("circle", { r: 5, class: "handle", fill: "#8a8f98", tabindex: i % 10 === 0 ? 0 : -1,
          role: "slider", "aria-label": `trade on day ${i + 1}` });
        const set = v => {
          model.set("seen", model.get("seen").map((old, j) => j === i ? +clamp(v, 87, 113).toFixed(1) : old));
          model.save_changes();
        };
        follow(svg, c, (_, y) => set(86 + (265 - y) / 250 * 28));
        arrows(c, (a, b) => set(model.get("seen")[i] + a + b));
        dots.append(c); return c;
      });
      const draw = () => {
        show(); tick.checked = model.get("reveal");
        const v = model.get("view"); if (!v.mid) return;
        art.replaceChildren();
        for (let p = 90; p <= 110; p += 5) art.append(
          make("line", { x1: 36, x2: 726, y1: py(p), y2: py(p), class: "grid" }),
          make("text", { x: 30, y: py(p) + 4, "text-anchor": "end" }, p));
        art.append(make("text", { x: 380, y: 292, "text-anchor": "middle" }, "day (drag any grey trade up or down)"));
        const up = v.mid.map((m, i) => [px(i), py(m + 2 * v.sd[i])]);
        const down = v.mid.map((m, i) => [px(i), py(m - 2 * v.sd[i])]).reverse();
        art.append(make("polygon", { points: path([...up, ...down]), fill: "#257de0", "fill-opacity": .15 }));
        if (model.get("reveal")) art.append(make("polyline", { points: path(model.get("truth").map((m, i) =>
          [px(i), py(m)])), fill: "none", stroke: "#0f9d76", "stroke-width": 2.5 }));
        art.append(make("polyline", { points: path(v.mid.map((m, i) => [px(i), py(m)])), fill: "none",
          stroke: "#257de0", "stroke-width": 3 }));
        model.get("seen").forEach((z, i) => {
          points[i].setAttribute("cx", px(i)); points[i].setAttribute("cy", py(z));
          points[i].setAttribute("aria-valuenow", z);
        });
      };
      return listen(model, ["view", "reveal"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    seen = traitlets.List().tag(sync=True)
    truth = traitlets.List().tag(sync=True)
    restless = traitlets.Float(0.7).tag(sync=True)
    reveal = traitlets.Bool(False).tag(sync=True)
    view = traitlets.Dict().tag(sync=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._show()

    @traitlets.observe("seen", "restless")
    def _changed(self, _):
        self._show()

    def _show(self):
        if self.seen:
            rows = kalman(self.seen, 10 ** (2 * self.restless), 4, 100, 9)
            self.view = {"mid": rows[:, 1].tolist(), "sd": np.sqrt(rows[:, 2]).tolist()}


@app.class_definition(hide_code=True)
class Bend(anywidget.AnyWidget):
    """A bell of yields pushed through the price curve, exactly and along the tangent."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const svg = make("svg", { viewBox: "0 0 740 330", class: "kf-bend" });
      const art = make("g"), pin = make("circle", { r: 9, class: "handle", fill: "#e8650a", tabindex: 0,
        role: "slider", "aria-label": "guessed yield" }), wide = make("circle", { r: 6, class: "handle",
        fill: "#e8650a", tabindex: 0, role: "slider", "aria-label": "doubt about the yield" });
      svg.append(art, pin, wide); root.append(svg); el.append(root);
      const price = y => 100 / (1 + y / 100) ** 30, slope = y => -30 / (1 + y / 100) ** 31;
      const px = y => 250 + y / 12 * 470, py = p => 250 - p / 100 * 235, B = 318;
      const side = m => m > 8 ? -1 : 1;  // keep the small dot in the picture
      const draw = () => {
        const m = model.get("rate"), s = model.get("doubt"), p = price(m), d = Math.abs(slope(m)) * s;
        art.replaceChildren(make("line", { x1: 250, x2: 720, y1: 250, y2: 250, class: "axis" }),
          make("line", { x1: 250, x2: 250, y1: 10, y2: 250, class: "axis" }),
          make("text", { x: 258, y: 20 }, "price"));
        for (let y = 0; y <= 12; y += 2) art.append(
          make("text", { x: px(y), y: 264, "text-anchor": "middle" }, y ? `${y}%` : "yield 0%"));
        const line = [], real = [], flat = [], below = [];
        for (let y = 0; y <= 12; y += 0.1) line.push([px(y), py(price(y))]);
        for (let y = Math.max(m - 4 * s, -2); y <= m + 4 * s; y += s / 12) {
          below.push([px(y), B - 46 * bell(y, m, s)]);
          const density = bell(y, m, s) / Math.abs(slope(y)) * Math.abs(slope(m));
          if (price(y) < 104) real.push([240 - 150 * density, py(price(y))]);
        }
        for (let q = p - 4 * d; q <= p + 4 * d; q += d / 12) if (q > -5 && q < 104) flat.push([240 - 150 * bell(q, p, d), py(q)]);
        const ends = [m - 3 * s, m + 3 * s].map(y => [px(y), py(p + slope(m) * (y - m))]);
        art.append(make("polyline", { points: path(line), fill: "none", stroke: "#0f9d76", "stroke-width": 3 }),
          make("line", { x1: ends[0][0], y1: ends[0][1], x2: ends[1][0], y2: ends[1][1], stroke: "#257de0",
            "stroke-width": 2.5, "stroke-dasharray": "7 4" }),
          make("polygon", { points: path([[240, real.length ? real[0][1] : 0], ...real, [240, real.length ? real.at(-1)[1] : 0]]),
            fill: "#0f9d76", "fill-opacity": .25, stroke: "#0f9d76", "stroke-width": 2 }),
          make("polyline", { points: path(flat), fill: "none", stroke: "#257de0", "stroke-width": 2.5,
            "stroke-dasharray": "7 4" }),
          make("polygon", { points: path([[below[0][0], B], ...below, [below.at(-1)[0], B]]), fill: "#e8650a",
            "fill-opacity": .25, stroke: "#e8650a", "stroke-width": 2 }),
          make("line", { x1: px(m), x2: px(m), y1: B, y2: py(p), class: "axis", "stroke-dasharray": "2 4" }),
          make("line", { x1: 240, x2: px(m), y1: py(p), y2: py(p), class: "axis", "stroke-dasharray": "2 4" }),
          make("text", { x: 440, y: 30 }, "green: what really comes out"),
          make("text", { x: 440, y: 48 }, "blue dashes: the filter's straight-line version"));
        pin.setAttribute("cx", px(m)); pin.setAttribute("cy", B);
        wide.setAttribute("cx", px(m + side(m) * s)); wide.setAttribute("cy", B - 28);
        pin.setAttribute("aria-valuenow", m); wide.setAttribute("aria-valuenow", s);
      };
      const at = x => (x - 250) / 470 * 12;
      const setM = v => { model.set("rate", +clamp(v, 1, 11).toFixed(1)); model.save_changes(); };
      const setS = v => { model.set("doubt", +clamp(v, 0.2, 2.5).toFixed(1)); model.save_changes(); };
      follow(svg, pin, x => setM(at(x))); follow(svg, wide, x => setS((at(x) - model.get("rate")) * side(model.get("rate"))));
      arrows(pin, (a, b) => setM(model.get("rate") + (a + b) / 5));
      arrows(wide, (a, b) => setS(model.get("doubt") + (a + b) / 10));
      return listen(model, ["rate", "doubt"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    rate = traitlets.Float(4.0).tag(sync=True)
    doubt = traitlets.Float(1.5).tag(sync=True)


@app.class_definition(hide_code=True)
class SellPlan(anywidget.AnyWidget):
    """Draw how many shares to keep each day; compare with the best plan."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const svg = make("svg", { viewBox: "0 0 740 270", class: "kf-sell" });
      const [box, show] = knobs(model, [["impact", "cost of rushing", -0.5, 2, 0.1, v => (10 ** v).toFixed(1)]]);
      const see = document.createElement("button");
      see.addEventListener("click", () => { model.set("best_shown", !model.get("best_shown")); model.save_changes(); });
      box.append(see); root.append(box, svg); el.append(root);
      const art = make("g"); svg.append(art);
      const W = 64, px = i => 44 + i * W, py = v => 225 - v * 2;
      const set = (i, v) => {
        const next = [...model.get("held")]; next[i] = clamp(Math.round(v), 0, 100);
        model.set("held", next); model.save_changes();
      };
      const grips = model.get("held").map((_, i) => {
        const g = make("circle", { r: 9, class: "handle", fill: "#8b5cf6", tabindex: 0, role: "slider",
          "aria-label": `shares kept after day ${i + 1}` });
        follow(svg, g, (_, y) => set(i, (225 - y) / 2));
        arrows(g, (a, b) => set(i, model.get("held")[i] + 2 * (a + b)));
        svg.append(g); return g;
      });
      const draw = () => {
        show(); const v = model.get("view"), all = [100, ...model.get("held"), 0];
        if (!v.best) return;
        see.textContent = model.get("best_shown") ? "Hide the best plan" : "Show the best plan";
        art.replaceChildren(make("line", { x1: 40, x2: 735, y1: 225, y2: 225, class: "axis" }));
        for (let k = 0; k <= 100; k += 25) art.append(
          make("line", { x1: 40, x2: 735, y1: py(k), y2: py(k), class: "grid" }),
          make("text", { x: 34, y: py(k) + 4, "text-anchor": "end" }, k));
        all.forEach((h, i) => {
          art.append(make("rect", { x: px(i), width: W - 14, y: py(h), height: 2 * h, fill: "#8b5cf6",
            "fill-opacity": i === 0 ? .25 : .6 }),
            make("text", { x: px(i) + 25, y: 242, "text-anchor": "middle" }, i === 0 ? "start" : `day ${i}`));
          if (i > 0 && all[i - 1] !== h) art.append(make("text", { x: px(i) + 25, y: py(h) - 14,
            "text-anchor": "middle" }, `${h < all[i - 1] ? "−" : "+"}${Math.abs(all[i - 1] - h)}`));
        });
        art.append(make("text", { x: 385, y: 263, "text-anchor": "middle" },
          "thousand shares still held (drag the dots; all must be gone on day 10)"));
        if (model.get("best_shown")) art.append(make("polyline", { fill: "none", stroke: "#257de0",
          "stroke-width": 3.5, points: path([100, ...v.best].map((h, i) => [px(i) + 25, py(h)])) }));
        grips.forEach((g, i) => {
          g.setAttribute("cx", px(i + 1) + 25); g.setAttribute("cy", py(model.get("held")[i]));
          g.setAttribute("aria-valuenow", model.get("held")[i]);
        });
      };
      return listen(model, ["view", "held", "best_shown"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    held = traitlets.List([90, 80, 70, 60, 50, 40, 30, 20, 10]).tag(sync=True)
    impact = traitlets.Float(0.7).tag(sync=True)
    best_shown = traitlets.Bool(False).tag(sync=True)
    view = traitlets.Dict().tag(sync=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._show()

    @traitlets.observe("impact")
    def _changed(self, _):
        self._show()

    def _show(self):
        self.view = {"best": follow(lqr_speeds(10**self.impact, 10), 100)}


@app.class_definition(hide_code=True)
class KnobMap(anywidget.AnyWidget):
    """Average cost for every pair (filter gain, trading speed), with a point to drag."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd km";
      const svg = make("svg", { viewBox: "0 0 390 370", class: "kf-map" });
      const [box, show] = knobs(model, [
        ["noise", "noise in what we see", -1, 1, 0.1, v => (10 ** v).toFixed(1)],
        ["price", "cost of trading", -0.5, 1.7, 0.1, v => (10 ** v).toFixed(1)],
        ["fade", "signal kept each day", 0.5, 0.98, 0.02, v => `${Math.round(100 * v)}%`]]);
      const see = document.createElement("button"), say = document.createElement("div");
      say.className = "say";
      see.addEventListener("click", () => { model.set("solved", !model.get("solved")); model.save_changes(); });
      const side = document.createElement("div"); side.className = "side"; side.append(box, see, say);
      const cells = make("g"), marks = make("g"), pin = make("circle", { r: 9, class: "handle", fill: "#8b5cf6",
        tabindex: 0, role: "slider", "aria-label": "filter gain and trading speed" });
      svg.append(cells, marks, pin); root.append(svg, side); el.append(root);
      const px = g => 45 + g * 330, py = k => 325 - k * 310;
      let last = null;
      const draw = () => {
        show(); const v = model.get("view"); if (!v.cells) return;
        const n = v.cells.length, g = model.get("gain"), k = model.get("speed");
        const key = [model.get("noise"), model.get("price"), model.get("fade")].join();
        if (key !== last) {
          last = key; cells.replaceChildren();
          v.cells.forEach((row, j) => row.forEach((c, i) => cells.append(make("rect", {
            x: px(i / n), y: py((j + 1) / n), width: 330 / n + .5, height: 310 / n + .5, fill: "#e5383b",
            "fill-opacity": (0.04 + 0.9 * c).toFixed(3) }))));
        }
        marks.replaceChildren(make("text", { x: 210, y: 362, "text-anchor": "middle" }, "filter gain: trust in what we see"),
          make("text", { x: 14, y: 170, "text-anchor": "middle", transform: "rotate(-90 14 170)" }, "trading speed"));
        [0, .5, 1].forEach(t => marks.append(make("text", { x: px(t), y: 341, "text-anchor": "middle" }, t),
          make("text", { x: 38, y: py(t) + 4, "text-anchor": "end" }, t)));
        if (model.get("solved")) marks.append(
          make("line", { x1: px(v.best[0]), x2: px(v.best[0]), y1: py(0), y2: py(1), stroke: "#257de0", "stroke-width": 2.5 }),
          make("line", { x1: px(0), x2: px(1), y1: py(v.best[1]), y2: py(v.best[1]), stroke: "#8b5cf6", "stroke-width": 2.5 }),
          make("text", { x: px(v.best[0]) + 5, y: 27, class: "big" }, "Kalman"),
          make("text", { x: 372, y: py(v.best[1]) - 6, class: "big", "text-anchor": "end" }, "LQR"));
        pin.setAttribute("cx", px(g)); pin.setAttribute("cy", py(k));
        pin.setAttribute("aria-valuetext", `gain ${g}, speed ${k}`);
        see.textContent = model.get("solved") ? "Hide the two formulas" : "Show the two formulas";
        say.innerHTML = `gain <b>${g.toFixed(2)}</b>, speed <b>${k.toFixed(2)}</b><br>average cost <b>${v.mine.toFixed(2)}</b>` +
          `<br>best possible <b>${v.least.toFixed(2)}</b>`;
      };
      const move = (g, k) => {
        model.set("gain", +clamp(g, 0.02, 1).toFixed(2)); model.set("speed", +clamp(k, 0.02, 1).toFixed(2));
        model.save_changes();
      };
      follow(svg, pin, (x, y) => move((x - 45) / 330, (325 - y) / 310));
      arrows(pin, (a, b) => move(model.get("gain") + a / 50, model.get("speed") + b / 50));
      return listen(model, ["view", "solved"], draw);
    }
    export default { render };
    """
    )
    _css = (
        BASE_CSS
        + """
    .km { display: flex; flex-wrap: wrap; gap: 14px 24px; }
    .km svg { flex: 0 1 390px; width: 390px; }
    .km .side { flex: 1 1 260px; display: flex; flex-direction: column; gap: 12px; align-items: flex-start; }
    .km .knobs { flex-direction: column; }
    .km .say { font-size: 16px; line-height: 1.7; }
    """
    )
    noise = traitlets.Float(0.0).tag(sync=True)
    price = traitlets.Float(0.7).tag(sync=True)
    fade = traitlets.Float(0.9).tag(sync=True)
    gain = traitlets.Float(0.85).tag(sync=True)
    speed = traitlets.Float(0.7).tag(sync=True)
    solved = traitlets.Bool(False).tag(sync=True)
    view = traitlets.Dict().tag(sync=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._show(None)

    @traitlets.observe("noise", "price", "fade", "gain", "speed")
    def _changed(self, change):
        self._show(change["name"])

    def _show(self, what):
        phi, r, cost = self.fade, 10**self.noise, 10**self.price
        old = dict(self.view)
        if what not in ("gain", "speed") or not old:
            side = (np.arange(22) + 0.5) / 22
            every = np.log(loop_cost(side[None, :], side[:, None], phi, r, cost))
            best = best_knobs(phi, r, cost)
            old = {
                "cells": ((every - every.min()) / np.ptp(every)).round(3).tolist(),
                "best": best,
                "least": float(loop_cost(*best, phi, r, cost)),
            }
        self.view = old | {"mine": float(loop_cost(self.gain, self.speed, phi, r, cost))}


@app.function(hide_code=True)
def best_knobs(phi, r, cost):
    """The Kalman gain and the LQR speed, each from its own formula."""
    p = 1.0
    for _ in range(400):
        before = phi * phi * p + 1 - phi * phi
        gain = before / (before + r)
        p = (1 - gain) * before
    return [gain, steady_gain(1 / cost)]


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(
            steps=[{"tex": tex, "note": note} for tex, note in steps], height=height
        )
    )


@app.function(hide_code=True)
def run_reader_code(source, calls, limit=2000):
    """Run the reader's `update` on each set of arguments; stops endless loops."""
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
        return [scope["update"](*args) for args in calls]
    finally:
        sys.settrace(previous)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Kalman filters and LQR in finance

    A trader never sees the true value of anything, only noisy prices, and every trade costs money.
    The **Kalman filter** makes the best guess; the **linear quadratic regulator** (LQR) acts on it.

    *For education only, not investment advice. All data here is simulated, so we can check the
    answers.*
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Blend<br/>two guesses"] -->|"repeat it<br/>every day"| B["2. Kalman<br/>filter"]
        B -->|"what if we see<br/>it bent?"| C["3. Extended<br/>filter"]
        C -->|"we know,<br/>now act"| D["4. LQR"]
        D -->|"act on<br/>a guess"| E["5. Both<br/>together"]
    """)
    return


@app.cell(hide_code=True)
def _():
    walk_sd = mo.ui.slider(0.1, 2, 0.1, value=0.5, label="size of a daily step", show_value=True)
    bell_sd = mo.ui.slider(0.5, 4, 0.5, value=2, label="standard deviation σ", show_value=True)
    return bell_sd, walk_sd


@app.cell(hide_code=True)
def _(bell_sd, walk_sd):
    _x = np.linspace(-10, 10, 161)
    _s = bell_sd.value
    _bell = pd.DataFrame({"error": _x, "how likely": np.exp(-(_x**2) / (2 * _s**2)) / _s})
    _area = alt.Chart(_bell).mark_area(color=GREY, opacity=0.5).encode(x="error", y="how likely")
    _mid = (
        alt.Chart(_bell[_bell["error"].abs() <= _s])
        .mark_area(color=BLUE, opacity=0.6)
        .encode(x="error", y="how likely")
    )
    _steps = np.random.default_rng(4).normal(size=(5, 60)) * walk_sd.value
    _walks = pd.DataFrame(
        [
            {"day": t, "price": 100 + p, "path": i}
            for i, path in enumerate(_steps.cumsum(axis=1))
            for t, p in enumerate(path)
        ]
    )
    _lines = (
        alt.Chart(_walks)
        .mark_line()
        .encode(
            x="day",
            y=alt.Y("price", scale=alt.Scale(domain=[70, 130], clamp=True)),
            detail="path:N",
            color=alt.value(GREEN),
        )
    )
    mo.accordion(
        {
            "Optional refresher: bell curves, σ and variance": mo.vstack(
                [
                    mo.md(
                        "Errors often follow a bell curve. About 68% fall within one **standard "
                        "deviation** σ (blue). The **variance** is σ². Independent errors add their "
                        "*variances*: errors of 3 and 4 combine to 5, not 7."
                    ),
                    bell_sd,
                    (_area + _mid).properties(width=380, height=150),
                ]
            ),
            "Optional refresher: random walks": mo.vstack(
                [
                    mo.md("Each day adds a random step to yesterday's value. Five possible paths:"),
                    walk_sd,
                    _lines.properties(width=380, height=170),
                ]
            ),
            "Optional refresher: slopes and lowest points": mo.md(
                r"""
                The slope of $x^2$ is $2x$, and of $(x-a)^2$ it is $2(x-a)$. At the lowest point of a
                bowl-shaped curve the slope is 0. The straight line with the same slope is the **tangent**.
                """
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Blend two guesses

    What is one share of Juniper worth? Yesterday's work says about 97; today someone paid 104. **Drag
    the big dots** to move each opinion, and the **small dots** to change how unsure it is.
    """)
    return


@app.cell(hide_code=True)
def _():
    fuse = mo.ui.anywidget(Fuse())
    return (fuse,)


@app.cell(hide_code=True)
def _(fuse):
    _v = fuse.value
    _m, _p, _k = blend(_v["guess"], _v["guess_sd"] ** 2, _v["seen"], _v["seen_sd"] ** 2)
    _surer = min(_v["guess_sd"], _v["seen_sd"])
    mo.vstack(
        [
            fuse,
            mo.md(
                rf"""
                $$K = \frac{{p}}{{p + r}} = \frac{{{_v["guess_sd"]:g}^2}}{{{_v["guess_sd"]:g}^2 + {_v["seen_sd"]:g}^2}} = {_k:.2f}
                \qquad \text{{blend}} = {_v["guess"]:g} + {_k:.2f}\,({_v["seen"]:g} - {_v["guess"]:g}) = {_m:.1f}$$
                """
            ),
            mo.callout(
                mo.md(
                    f"The **gain** $K$ is how far to move towards the new information. The blend's doubt, "
                    f"**{math.sqrt(_p):.2f}**, is smaller than either one's ({_surer:g} at best): "
                    "even a poor opinion helps."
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
                "**Why this gain?** The guess has error $e$ (variance $p$), the sighting has error $v$ "
                "(variance $r$), and they are independent."
            ),
            proof(
                [
                    (r"\text{blend} = \text{guess} + K(\text{seen} - \text{guess})", "move a fraction K towards the sighting"),
                    (r"\text{error} = (1-K)\,e + K\,v", "the true value cancels"),
                    (r"V(K) = (1-K)^2\,p + K^2\,r", "independent errors add their variances"),
                    (r"V'(K) = -2(1-K)\,p + 2K\,r = 0", "lowest point of a bowl"),
                    (r"K = \frac{p}{p+r}", "solve for K"),
                    (r"V = (1-K)\,p", "put it back in: always less than p"),
                ]
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. The Kalman filter

    Section 1 blended once. Now repeat it daily: overnight the true price may move, so doubt **grows**;
    then a trade arrives and doubt **shrinks**. **Drag a grey trade** far away and see who believes it.
    """)
    return


@app.cell(hide_code=True)
def _():
    _g = np.random.default_rng(11)
    _truth = 100 + np.cumsum(_g.normal(size=60) * 0.5)
    _seen = np.clip(_truth + _g.normal(size=60) * 2, 87, 113)
    track = mo.ui.anywidget(Track(seen=_seen.round(1).tolist(), truth=_truth.round(2).tolist()))
    # A longer history from the same rules, to judge the setting fairly.
    long_truth = 100 + np.cumsum(_g.normal(size=2000) * 0.5)
    long_seen = long_truth + _g.normal(size=2000) * 2
    return long_seen, long_truth, track


@app.cell(hide_code=True)
def _(long_seen, long_truth, track):
    _q = 10 ** (2 * track.value["restless"])
    _rows = kalman(long_seen, _q, 4, 100, 9)
    _late = _rows[50:]
    _odd = _late[:, 4] / np.sqrt(_late[:, 5])
    _link = float(np.corrcoef(_odd[1:], _odd[:-1])[0, 1])
    _miss = float(np.sqrt(np.mean((_late[:, 1] - long_truth[50:]) ** 2)))
    _gain = float(_rows[-1, 3])
    if abs(_link) < 0.05:
        _say = "**Well tuned:** each surprise tells nothing about the next. No information is left over."
        _tone = "success"
    elif _link > 0:
        _say = "**Too slow:** surprises come in runs on the same side. Let the true price move more."
        _tone = "warn"
    else:
        _say = "**Too nervous:** each surprise is undone by the next. Let the true price move less."
        _tone = "warn"
    mo.vstack(
        [
            track,
            mo.md(
                f"| Gain $K$ | Typical miss | Does one surprise predict the next? |\n| :--- | :--- | :--- |\n"
                f"| {_gain:.2f} | {_miss:.2f} (raw trades: 2.00) | correlation {_link:+.2f} |\n\n"
                "*Measured on 2,000 more simulated days. A **surprise** is the trade minus what the filter "
                "expected.*"
            ),
            mo.callout(mo.md(_say), kind=_tone),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.mermaid("""
            graph LR
                P["Predict<br/>doubt grows: p + q"] -->|"a trade arrives"| U["Update<br/>move by K × surprise"]
                U -->|"a night passes"| P
            """),
            mo.ui.tabs(
                {
                    "The steady gain": proof(
                        [
                            (r"K = \frac{p + q}{p + q + r}", "section 1, after a night added variance q"),
                            (r"p = K\,r", "doubt after the update: (1 − K)(p + q)"),
                            (r"K = \frac{K r + q}{K r + q + r}", "in a steady state p repeats, so put it in"),
                            (r"K^2 + \rho K - \rho = 0, \quad \rho = \frac{q}{r}", "tidy up: only the ratio matters"),
                        ]
                    ),
                    "It is a moving average": mo.md(
                        r"""
                        Once the gain is steady, $\;\text{new} = (1-K)\,\text{old} + K\,\text{seen}$.

                        That is the **exponential moving average** on every trading screen. For a random walk
                        seen through noise it isn't a rule of thumb: it is the best filter, and $\rho$
                        tells you its length.
                        """
                    ),
                    "Best in what sense?": mo.md(
                        "If the noise is bell-shaped, no method has a smaller average squared error. If not, "
                        "it is still the best among methods that only take weighted sums of the data. Both "
                        "need the right model: known $q$ and $r$, and noise that has no pattern."
                    ),
                }
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    beta_speed = mo.ui.slider(
        steps=[0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3],
        value=0.02,
        label="how much β may move a day",
        show_value=True,
    )
    link_breaks = mo.ui.switch(label="the link breaks on day 300")
    return beta_speed, link_breaks


@app.cell(hide_code=True)
def _(beta_speed, link_breaks):
    _g = np.random.default_rng(5)
    _days = 450
    _beta = 1.2 + np.cumsum(_g.normal(size=_days) * 0.02)
    if link_breaks.value:
        _beta[300:] = 0
    _market = _g.normal(size=_days) * np.where((np.arange(_days) > 140) & (np.arange(_days) < 200), 0.1, 1)
    _stock = _beta * _market + _g.normal(size=_days) * 0.8
    _rows = kalman(_stock, beta_speed.value**2, 0.64, 1, 0.25, scale=_market)
    _roll = [
        float(_market[t - 60 : t] @ _stock[t - 60 : t] / (_market[t - 60 : t] @ _market[t - 60 : t]))
        for t in range(60, _days)
    ]
    _miss = float(np.sqrt(np.mean((_rows[60:, 0] - _beta[60:]) ** 2)))
    _quiet_gain, _usual_gain = np.abs(_rows[145:200, 3]).mean(), np.abs(_rows[60:140, 3]).mean()
    _miss_roll = float(np.sqrt(np.mean((np.array(_roll) - _beta[60:]) ** 2)))
    _data = pd.DataFrame(
        [
            {"day": t, "β": float(v), "line": name}
            for name, start, values in (
                ("last 60 days, equal weight", 60, _roll),
                ("true β (hidden)", 0, _beta),
                ("Kalman filter", 0, _rows[:, 0]),
            )
            for t, v in enumerate(values, start)
        ]
    )
    _chart = (
        alt.Chart(_data)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("day:Q", title="day"),
            y=alt.Y("β:Q", scale=alt.Scale(domain=[-0.5, 2.5], clamp=True)),
            color=alt.Color(
                "line:N",
                title=None,
                scale=alt.Scale(
                    domain=["true β (hidden)", "Kalman filter", "last 60 days, equal weight"],
                    range=[GREEN, BLUE, GREY],
                ),
                legend=alt.Legend(orient="top", labelLimit=300),
            ),
        )
        .properties(width=600, height=230)
    )
    _quiet = (
        alt.Chart(pd.DataFrame({"a": [140], "b": [200]}))
        .mark_rect(color=ORANGE, opacity=0.12)
        .encode(x=alt.X("a:Q", title="day"), x2="b:Q")
    )
    mo.vstack(
        [
            mo.md(
                "### In finance: a hedge that drifts\n"
                "To cancel the market's effect on Juniper, short **β** of market index per unit of Juniper. "
                "But β is hidden and changes. Each day shows only: Juniper's move = β × market's move + noise."
            ),
            mo.hstack([beta_speed, link_breaks], justify="start", wrap=True),
            _quiet + _chart,
            mo.md(
                f"Typical miss: **Kalman {_miss:.2f}**, 60-day window {_miss_roll:.2f}. In the shaded days "
                "the market hardly moves, so there is little to learn: "
                + (
                    "the filter's gain drops by itself."
                    if _quiet_gain < 0.8 * _usual_gain
                    else "with β allowed to jump this much, the filter chases noise there."
                )
            ),
            mo.callout(
                mo.md(
                    "The link is gone, yet the filter calmly follows β down as if it were drifting. "
                    "**It never says that its model is wrong.** You must watch the surprises yourself."
                ),
                kind="danger",
            )
            if link_breaks.value
            else mo.md("*Now break the link.*"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. The extended Kalman filter

    Section 2 saw the hidden number directly, or multiplied. Often we see it through a **curve**: we want
    a yield, but the market shows a price. This bond pays 100 in 30 years, so
    $\text{price} = 100 / (1+y)^{30}$. **Drag the orange bell**, and widen it with the small dot.
    """)
    return


@app.cell(hide_code=True)
def _():
    bend = mo.ui.anywidget(Bend())
    return (bend,)


@app.cell(hide_code=True)
def _(bend):
    _m, _s = bend.value["rate"], bend.value["doubt"]
    _y = np.linspace(_m - 6 * _s, _m + 6 * _s, 2001)
    _w = np.exp(-((_y - _m) ** 2) / (2 * _s**2))
    _true = float(np.sum(_w * bond_price(_y)) / _w.sum())
    _flat = bond_price(_m)
    _off = 100 * (_true / _flat - 1)
    mo.vstack(
        [
            bend,
            mo.callout(
                mo.md(
                    f"Average price: really **{_true:.1f}**, on the straight line **{_flat:.1f}** "
                    f"({_off:.0f}% apart). "
                    + (
                        "With little doubt, the curve looks straight and the filter is fine."
                        if _off < 5
                        else "The bell is so wide that the bend matters: the straight line misleads."
                    )
                ),
                kind="success" if _off < 5 else "warn",
            ),
            mo.md(
                "**The trick:** a bell pushed through a straight line stays a bell; through a curve it "
                "doesn't. So replace the curve $h$ by its tangent **at the current guess**, every day anew."
            ),
            proof(
                [
                    (r"\text{seen} = h(x) + \text{noise}", "a bent sighting"),
                    (r"h(x) \approx h(\hat x) + H\,(x - \hat x), \quad H = h'(\hat x)", "the tangent at our guess"),
                    (r"\text{seen} - h(\hat x) \approx H\,(x - \hat x) + \text{noise}", "the surprise is now a straight-line sighting"),
                    (r"K = \frac{p\,H}{H^2 p + r}", "so section 1 applies, with H as the scale"),
                    (r"\hat x \leftarrow \hat x + K\,(\text{seen} - h(\hat x))", "use the real curve for the surprise, the slope for the gain"),
                ]
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    first_guess = mo.ui.slider(1, 12, 1, value=4, label="first guess of the yield %", show_value=True)
    first_doubt = mo.ui.slider(0.5, 5, 0.5, value=0.5, label="doubt about it (σ)", show_value=True)
    return first_doubt, first_guess


@app.cell(hide_code=True)
def _(first_doubt, first_guess):
    _g = np.random.default_rng(1)
    _truth = 4 + np.cumsum(_g.normal(size=250) * 0.12)
    _seen = bond_price(_truth) + _g.normal(size=250) * 1.5
    _args = (_seen, bond_price, price_slope, 0.12**2, 1.5**2, first_guess.value, first_doubt.value**2)
    _ekf = extended_kalman(*_args)[:, 0]
    _fixed = extended_kalman(*_args, frozen=True)[:, 0]
    _miss, _miss_fixed = (float(np.sqrt(np.mean((e - _truth) ** 2))) for e in (_ekf, _fixed))
    _worst = float(np.abs(_ekf[:20] - _truth[:20]).max())
    _names = ["true yield (hidden)", "extended filter", "tangent never updated"]
    _data = pd.DataFrame(
        [
            {"day": t + 1, "yield %": float(v), "line": n}
            for n, values in zip(_names, (_truth, _ekf, _fixed), strict=True)
            for t, v in enumerate(values)
        ]
    )
    _chart = (
        alt.Chart(_data)
        .mark_line(clip=True)
        .encode(
            x="day:Q",
            y=alt.Y("yield %:Q", scale=alt.Scale(domain=[-4, 12])),
            color=alt.Color(
                "line:N",
                title=None,
                sort=None,
                scale=alt.Scale(domain=_names, range=[GREEN, BLUE, ORANGE]),
                legend=alt.Legend(orient="top", labelLimit=300),
            ),
        )
        .properties(width=600, height=230)
    )
    mo.vstack(
        [
            mo.md("### In finance: read a yield from noisy bond prices"),
            mo.hstack([first_guess, first_doubt], justify="start", wrap=True),
            _chart,
            mo.md(
                f"Typical miss: extended filter **{_miss:.2f}%**, tangent never updated {_miss_fixed:.2f}%."
            ),
            mo.callout(
                mo.md(
                    f"**It was thrown off** by up to {_worst:.1f}% early on: the tangent at a bad first guess "
                    "points to the wrong place. Here it recovers; with a sharper curve it may not."
                    if _worst > 2
                    else "It follows well. Now start at 12% with a doubt of 2: a bad guess on a bent curve."
                ),
                kind="danger" if _worst > 2 else "success",
            ),
            mo.md("""
            | We want (hidden) | We see | The curve between them |
            | :--- | :--- | :--- |
            | a yield | a bond price | discounting |
            | volatility: how wildly a share moves | an option price | the option formula |
            | a company's chance of failing | its bond price | expected payments |

            Too bent for a tangent? The *unscented* filter tries a few test points, the *particle* filter
            thousands of guesses.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. The linear quadratic regulator

    Sections 1 to 3 only watched. Now act: sell 100 thousand shares within 10 days. Sell fast and you push
    the price down (**impact**); wait and the price may drop first (**risk**). **Drag your plan**, then
    show the best one.
    """)
    return


@app.cell(hide_code=True)
def _():
    sell = mo.ui.anywidget(SellPlan())
    return (sell,)


@app.cell(hide_code=True)
def _(sell):
    _cost = 10 ** sell.value["impact"]
    _mine = plan_cost([*sell.value["held"], 0], 100, _cost)
    _speeds = lqr_speeds(_cost, 10)
    _best = plan_cost(follow(_speeds, 100), 100, _cost)
    _shown = sell.value["best_shown"]
    _rows = [("your plan", _mine)] + ([("best plan", _best)] if _shown else [])
    _data = pd.DataFrame(
        [
            {"plan": name, "kind": kind, "cost": value / 1000, "order": i}
            for name, pair in _rows
            for i, (kind, value) in enumerate(zip(("risk of waiting", "impact of rushing"), pair, strict=True))
        ]
    )
    _bars = (
        alt.Chart(_data)
        .mark_bar(height=22)
        .encode(
            x=alt.X("cost:Q", title="cost (lower is better)"),
            y=alt.Y("plan:N", title=None, sort=["your plan", "best plan"]),
            color=alt.Color(
                "kind:N",
                title=None,
                sort=None,
                scale=alt.Scale(domain=["risk of waiting", "impact of rushing"], range=["#f2a3a4", RED]),
                legend=alt.Legend(orient="top"),
            ),
            order="order:Q",
            tooltip=["plan", "kind", alt.Tooltip("cost", format=".1f")],
        )
        .properties(width=560, height=70)
    )
    _over = 100 * (sum(_mine) / sum(_best) - 1)
    if _over < 3:
        _say, _tone = f"**Within {_over:.1f}% of the best plan.**", "success"
    else:
        _more = "risk" if _mine[0] / _best[0] > _mine[1] / _best[1] else "impact"
        _say, _tone = f"**{_over:.0f}% worse than the best plan.** You pay too much for {_more}.", "info"
    mo.vstack(
        [
            sell,
            _bars,
            mo.callout(mo.md(_say), kind=_tone),
            mo.md(
                "The best plan sells this share of **what is left** each day: "
                + ", ".join(f"{100 * k:.0f}%" for k in _speeds)
                + ". It starts steady, then hurries as the deadline nears."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                r"**Why always a fixed share?** Work backwards. Cost each day: $x^2$ for holding $x$, plus "
                r"$\lambda \cdot \text{trade}^2$. Suppose the days after today cost $w\,x^2$."
            ),
            mo.ui.tabs(
                {
                    "One day back": proof(
                        [
                            (r"x^2 + \lambda\,(h - x)^2 + w\,x^2", "hold h now, keep x: risk + impact + the rest"),
                            (r"2x - 2\lambda(h-x) + 2w\,x = 0", "lowest point: slope 0"),
                            (r"x = \frac{\lambda}{1 + \lambda + w}\,h", "keep a fixed share of h, whatever h is"),
                            (r"k = 1 - \frac{\lambda}{1+\lambda+w} = \frac{1 + w}{1+\lambda+w}", "so sell a fixed share k"),
                            (r"\text{total} = \lambda\,k\,h^2", "again a number × h²: repeat for the day before"),
                        ]
                    ),
                    "With no deadline": proof(
                        [
                            (r"k = \frac{1 + w}{1+\lambda+w}, \qquad w = \lambda\,k", "far from a deadline, every day looks the same"),
                            (r"\lambda k^2 + k - 1 = 0", "put w in and tidy up"),
                            (r"k^2 + \rho\,k - \rho = 0, \quad \rho = \frac{1}{\lambda}", "divide by λ"),
                            (r"K^2 + \rho\,K - \rho = 0", "the Kalman gain's equation from section 2!"),
                        ]
                    ),
                    "What the name means": mo.md("""
                    | Word | Meaning here |
                    | :--- | :--- |
                    | linear | position tomorrow = position today + trade |
                    | quadratic | costs are squares, so every step is a bowl with one lowest point |
                    | regulator | it steers something to where it should be |
                    """),
                }
            ),
            mo.callout(
                mo.md(
                    f"**Two problems, one equation.** Noise ratio 0.1 gives a filter gain of "
                    f"{steady_gain(0.1):.3f}; trading cost 10 (= 1/0.1) gives a selling speed of "
                    f"{steady_gain(0.1):.3f}. The filter works forwards from the past, the regulator "
                    "backwards from the future."
                ),
                kind="success",
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Both together: act on a guess

    A signal says how many shares we would like to hold, but it is noisy, it fades, and trading costs.
    There are two knobs: **how much to trust** each sighting, and **how fast to trade**. Darker red costs
    more: **drag the dot** to the palest spot.
    """)
    return


@app.cell(hide_code=True)
def _():
    knob_map = mo.ui.anywidget(KnobMap())
    return (knob_map,)


@app.cell(hide_code=True)
def _(knob_map):
    _v = knob_map.value
    _g, _k, _phi = _v["gain"], _v["speed"], _v["fade"]
    _r, _cost = 10 ** _v["noise"], 10 ** _v["price"]
    _rng = np.random.default_rng(8)
    _new, _err = _rng.normal(size=(2, 120))
    _x = _guess = _held = 0.0
    _rows = []
    for _t in range(120):
        _x = _phi * _x + math.sqrt(1 - _phi**2) * _new[_t]
        _seen = _x + math.sqrt(_r) * _err[_t]
        _guess = _phi * _guess + _g * (_seen - _phi * _guess)
        _held += _k * (aim_factor(_k, _phi) * _guess - _held)
        _rows.append({"day": _t + 1, "seen": _seen, "wanted": _x, "held": _held})
    _data = pd.DataFrame(_rows)
    _lines = _data.melt("day", ["wanted", "held"], var_name="line", value_name="shares")
    _y = alt.Y("shares:Q", title="shares (hundreds)", scale=alt.Scale(domain=[-4, 4], clamp=True))
    _chart = alt.Chart(_data).mark_circle(color=GREY, size=22, opacity=0.6).encode(
        x="day:Q", y=alt.Y("seen:Q", title="shares (hundreds)", scale=alt.Scale(domain=[-4, 4], clamp=True))
    ) + alt.Chart(_lines).mark_line(strokeWidth=2.5).encode(
        x="day:Q",
        y=_y,
        color=alt.Color(
            "line:N",
            title=None,
            scale=alt.Scale(domain=["wanted", "held"], range=[GREEN, VIOLET]),
            legend=alt.Legend(orient="top"),
        ),
    )
    _mine, _least = _v["view"]["mine"], _v["view"]["least"]
    if _mine < 1.02 * _least:
        _say = "**As good as it gets.** Show the two formulas: each finds its own knob without the other."
        _tone = "success"
    elif _mine < 1.15 * _least:
        _say, _tone = "Close. Try a lower or higher trust at the same speed.", "info"
    else:
        _say = f"**{_mine / _least:.1f} times the lowest cost.** The violet line shows why."
        _tone = "warn"
    mo.vstack(
        [
            knob_map,
            mo.callout(mo.md(_say), kind=_tone),
            _chart.properties(width=600, height=190),
            mo.md(
                "*Grey dots: the noisy signal. Green: what we would hold if we knew the truth and trading "
                "were free. Violet: what we hold.*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Separation.** With the formulas shown, change the *noise*: only the Kalman line moves. Change "
                "the *cost of trading*: only the LQR line moves. So one team can build the filter and "
                "another the trader. The map often has a second, shallower valley: trust everything, but trade "
                "so slowly that the trading does the smoothing."
            ),
            mo.ui.tabs(
                {
                    "Why is profit a tracking problem?": proof(
                        [
                            (r"\text{profit} - \text{risk} = f\,x - \tfrac{\gamma}{2}\,x^2", "expected gain f per share, dislike of risk γ"),
                            (r"= -\tfrac{\gamma}{2}\left(x - \tfrac{f}{\gamma}\right)^2 + \tfrac{f^2}{2\gamma}", "complete the square"),
                            (r"\text{best} \iff \text{stay close to } m = \tfrac{f}{\gamma}", "the last term doesn't depend on x"),
                            (r"\min\; (x - m)^2 + \lambda \cdot \text{trade}^2", "add trading costs: LQR with a moving target"),
                        ]
                    ),
                    "Why can we split the job?": proof(
                        [
                            (r"m = \hat m + e, \qquad d = x - \hat m", "truth = estimate + filter error e; d = our distance from the estimate"),
                            (r"E(x-m)^2 = E(d^2) - 2E(d\,e) + E(e^2)", "E means average; x − m = d − e, squared"),
                            (r"E(d\,e) = 0", "the best estimate's error is unrelated to anything we know, so to d"),
                            (r"E(x-m)^2 = E(d^2) + E(e^2)", "trading affects only the first part, filtering sets the second"),
                        ]
                    ),
                    "Aim ahead of the target": mo.md(
                        r"""
                        A fading signal isn't worth chasing fully. If the target keeps a share $\varphi$ each
                        day, the best rule steers to $\dfrac{k}{1-(1-k)\varphi}$ of it. For $k = 0.36$ and
                        $\varphi = 0.9$ that is 85%. A signal that never fades ($\varphi = 1$) gets 100%.
                        """
                    ),
                }
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("""
            ## Where it is used, and where it breaks

            | In finance | Hidden, or steered | Tool |
            | :--- | :--- | :--- |
            | fair price behind noisy trades | the price | Kalman |
            | hedge ratio, pairs of similar shares | β | Kalman |
            | the whole yield curve | its level, slope and bend | Kalman |
            | volatility from option prices | volatility | extended Kalman |
            | selling a large order | shares left | LQR |
            | a dealer's stock of bonds | inventory | LQR |
            | a portfolio with a fading signal | target, then position | both |

            | It assumes | In real markets | What people do |
            | :--- | :--- | :--- |
            | bell-shaped noise | crashes and jumps | cap the surprises, or use particle filters |
            | the model stays true | links break | watch the surprises, set a stop rule |
            | known noise and costs | they are estimated, and change | refit often, act more cautiously |
            | cost grows with trade² | often slower than that for large trades | solve numerically |
            | no limits | position and cash limits | replan each day with limits (*MPC*) |
            """),
            mo.ui.anywidget(
                MatchingWidget(
                    question="What happens if...",
                    left=[
                        "the filter gain is far too high",
                        "the filter gain is far too low",
                        "trading speed is far too high",
                        "the first guess is bad and the curve is bent",
                    ],
                    right=[
                        "the tangent points the wrong way",
                        "the estimate copies the noise",
                        "costs eat the profit",
                        "surprises come in runs on one side",
                    ],
                    correct_matches={0: 1, 1: 3, 2: 2, 3: 0},
                )
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    STARTER = dedent("""
        def update(guess, p, seen, r):
            # guess has variance p, the sighting has variance r
            gain = 0.5              # fix this line
            guess = guess + gain * (seen - guess)
            p = p                   # and this one
            return guess, p
    """).strip()
    editor = mo.ui.code_editor(STARTER, language="python", debounce=True)
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _calls = [(97, 9, 104, 2.25), (100, 1, 90, 1), (50, 4, 60, 100), (10, 0, 20, 1)]
    try:
        _got = run_reader_code(editor.value, _calls)
        _good = [
            all(abs(a - b) < 1e-6 for a, b in zip(mine, blend(*args)[:2], strict=True))
            for mine, args in zip(_got, _calls, strict=True)
        ]
        _ok = all(_good)
        _message = (
            "All 4 tests pass: that is a whole Kalman update."
            if _ok
            else f"{sum(_good)} of 4 tests pass. For update{_calls[0]} the answer is (102.6, 1.8)."
        )
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        _ok, _message = False, f"{type(error).__name__}: {error}"
    mo.vstack(
        [
            mo.md("**Your turn.** Write the update from section 1."),
            editor,
            mo.callout(_message, kind="success" if _ok else "warn"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    MATRIX = dedent("""
        import numpy as np

        def kalman_step(x, P, z, A, H, Q, R):
            x, P = A @ x, A @ P @ A.T + Q                    # predict
            S = H @ P @ H.T + R                              # variance of the surprise
            K = np.linalg.solve(S, H @ P).T                  # gain (S and P are symmetric)
            x = x + K @ (z - H @ x)                          # update
            keep = np.eye(len(x)) - K @ H
            return x, keep @ P @ keep.T + K @ R @ K.T        # stays symmetric despite rounding

        def lqr_gains(A, B, Q, R, last, steps):
            W, gains = last, []                              # W: cost of the days after
            for _ in range(steps):
                K = np.linalg.solve(R + B.T @ W @ B, B.T @ W @ A)
                W = Q + A.T @ W @ (A - B @ K)
                gains.insert(0, K)                           # act: u = -K @ x
            return gains
    """).strip()
    _plain = "\n\n".join(
        inspect.getsource(f).rstrip()
        for f in (blend, kalman, extended_kalman, lqr_speeds, aim_factor, loop_cost)
    )
    mo.accordion(
        {
            "Many numbers at once: the same with matrices": mo.md(f"```python\n{MATRIX}\n```"),
            "The code behind this page": mo.md(f"```python\n{_plain}\n```"),
            "Where to read more": mo.md(
                "- [Kalman (1960)](https://doi.org/10.1115/1.3662552), the original filter\n"
                "- [Almgren and Chriss (2001)](https://doi.org/10.21314/JOR.2001.041), selling a large order\n"
                "- [Gârleanu and Pedersen (2013)](https://doi.org/10.1111/jofi.12080), trading on fading "
                "signals with costs"
            ),
        }
    )
    return (MATRIX,)


if __name__ == "__main__":
    app.run()
