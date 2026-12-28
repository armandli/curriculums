# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "altair",
#     "anywidget",
#     "marimo",
#     "marimo-learn",
#     "numpy",
#     "pandas",
#     "scipy",
#     "traitlets",
#     "wigglystuff",
# ]
#
# [tool.curriculum]
# title = "Finding patterns with wavelets"
# summary = "Take one song apart as music, text, motion and a picture, using a single sliding stencil."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Finding patterns with wavelets")

with app.setup:
    import base64
    import inspect
    import re
    import struct
    import sys
    import zlib
    from collections import Counter
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from scipy.signal import fftconvolve
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = agrees / strength, red = disagrees,
    # orange = the stencil, grey = the data.
    BLUE, RED, ORANGE, GREY = "#257de0", "#ec4647", "#f47230", "#8a8f98"

    # Shared by the custom widgets.
    JS = """
    const NS = "http://www.w3.org/2000/svg";
    const make = (tag, attrs = {}, text) => {
      const node = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
    const isDark = el => {
      const c = getComputedStyle(el).color.match(/[\\d.]+/g).map(Number);
      return c[0] + c[1] + c[2] > 380;
    };
    // Paint strengths 0-255 as one blue ramp, transparent at zero.
    const heat = (values, nx, ny, dark, alpha = () => 1) => {
      const canvas = document.createElement("canvas");
      canvas.width = nx; canvas.height = ny;
      const ctx = canvas.getContext("2d"), image = ctx.createImageData(nx, ny);
      const [r, g, b] = dark ? [106, 171, 241] : [23, 87, 172];
      for (let i = 0; i < nx * ny; i++) {
        image.data.set([r, g, b, values[i] * alpha(i)], 4 * i);
      }
      ctx.putImageData(image, 0, 0);
      return canvas;
    };
    const point = (svg, e, W) => {
      const box = svg.getBoundingClientRect(), k = W / box.width;
      return [(e.clientX - box.left) * k, (e.clientY - box.top) * k];
    };
    """


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(r"""
            # Finding patterns with wavelets

            One song, *The Twelve Days of Christmas*, seen as four kinds of data: a tune, a text,
            dancers' motion sensors and a picture. One small tool reads them all.
            """),
            mo.mermaid("""
            graph LR
                A["1. Stencil"] -->|"every size,<br/>every place"| B["2. Music"]
                B -->|"sound becomes<br/>word positions"| C["3. Text"]
                C -->|"compare<br/>maps"| D["4. Sensors"]
                D -->|"slide in two<br/>directions"| E["5. Pictures"]
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    ref_period = mo.ui.slider(0.5, 4, 0.1, value=2, label="period (seconds)", show_value=True)
    ref_shift = mo.ui.slider(0, 2, 0.05, value=0.5, label="slide the second list", show_value=True)
    ref_angle = mo.ui.slider(0, 360, 5, value=60, label="moment in the cycle (°)", show_value=True)
    return ref_angle, ref_period, ref_shift


@app.cell(hide_code=True)
def _(ref_angle, ref_period, ref_shift):
    _t = np.linspace(0, 8, 300)
    _wave = (
        alt.Chart(pd.DataFrame({"seconds": _t, "height": np.sin(2 * np.pi * _t / ref_period.value)}))
        .mark_line(color=GREY)
        .encode(x="seconds", y="height")
        .properties(width=480, height=120)
    )
    _u = np.arange(0, 4, 0.1)
    _product = np.sin(np.pi * _u) * np.sin(np.pi * (_u - ref_shift.value))
    _bars = (
        alt.Chart(pd.DataFrame({"position": _u, "product": _product, "agrees": _product >= 0}))
        .mark_bar(size=8)
        .encode(
            x="position",
            y=alt.Y("product", scale=alt.Scale(domain=[-1, 1])),
            color=alt.Color(
                "agrees", scale=alt.Scale(domain=[True, False], range=[BLUE, RED]), legend=None
            ),
        )
        .properties(width=480, height=120)
    )
    _a = np.radians(ref_angle.value)
    _arrow = (
        alt.Chart(pd.DataFrame({"x": [0, np.cos(_a)], "y": [0, np.sin(_a)]}))
        .mark_line(color=ORANGE, strokeWidth=4, point=True)
        .encode(
            x=alt.X("x", title="cosine stencil's score", scale=alt.Scale(domain=[-1, 1])),
            y=alt.Y("y", title="sine stencil's score", scale=alt.Scale(domain=[-1, 1])),
        )
        .properties(width=180, height=180)
    )
    mo.accordion(
        {
            "Optional refresher: period and frequency": mo.vstack(
                [
                    mo.md("**Period**: how long one repeat lasts. **Frequency**: repeats per second."),
                    ref_period,
                    _wave,
                    mo.md(
                        rf"frequency $= 1 / {ref_period.value:.1f} = {1 / ref_period.value:.2f}$ "
                        "per second"
                    ),
                ]
            ),
            "Optional refresher: multiply and add (Σ)": mo.vstack(
                [
                    mo.md(
                        r"""
                        To compare two lists, multiply matching entries and add:
                        $\sum_t a_t b_t = a_1 b_1 + a_2 b_2 + \dots$
                        Same signs add up, opposite signs cancel.
                        """
                    ),
                    ref_shift,
                    _bars,
                    mo.md(f"total = **{_product.sum():.1f}** (two copies of a wave, one slid along)"),
                ]
            ),
            "Optional refresher: strength and timing as one arrow": mo.vstack(
                [
                    mo.md(
                        "A cosine and a sine stencil give two scores. Draw them as an arrow: its "
                        "**length** is the strength, its **angle** is where in the cycle we are."
                    ),
                    ref_angle,
                    _arrow,
                    mo.md(
                        r"An arrow with angle $\theta$ and length 1 is written $e^{i\theta}$. "
                        r"Multiplying arrows adds their angles: "
                        r"$e^{i\alpha}\, e^{i\beta} = e^{i(\alpha+\beta)}$."
                    ),
                ]
            ),
        }
    )
    return


@app.function(hide_code=True)
def stencil(period, cycles=1.0):
    """A wiggle with the given period, faded out by a bell `cycles` periods wide."""
    width = cycles * period
    t = np.arange(-int(3 * width) - 1, int(3 * width) + 2)
    bell = np.exp(-((t / width) ** 2) / 2)
    wave = bell * np.exp(2j * np.pi * t / period)  # cosine and sine, as one arrow
    wave -= bell * wave.sum() / bell.sum()  # adds up to 0: flat data scores 0
    return wave / np.sqrt((np.abs(wave) ** 2).sum())  # same energy at every size


@app.function(hide_code=True)
def wavelet_map(data, periods, cycles=1.0):
    """Score every size (rows) at every place (columns)."""
    data = np.asarray(data, dtype=float)
    data = data - data.mean()
    rows = []
    for period in periods:
        wave = stencil(period, cycles)
        scores = fftconvolve(data, wave.conj()[::-1], mode="full")
        start = len(wave) // 2
        rows.append(scores[start : start + len(data)])
    return np.array(rows)


@app.function(hide_code=True)
def pack(strength, top=None, columns=440):
    """Squeeze a map to at most `columns` columns of bytes for the browser."""
    strength = np.abs(strength)
    picks = np.linspace(0, strength.shape[1] - 1, min(columns, strength.shape[1])).astype(int)
    small = strength[:, picks]
    top = top or small.max() or 1.0
    levels = np.clip(255 * small / top, 0, 255).astype(np.uint8)
    return {"grid": base64.b64encode(levels.tobytes()).decode(), "nx": len(picks), "ny": len(levels)}


@app.function(hide_code=True)
def log_ticks(periods, wanted):
    """Place labels {period: text} on a log axis, as fractions from the top."""
    low, high = np.log(periods[0]), np.log(periods[-1])
    ticks = [[float((np.log(p) - low) / (high - low)), text] for p, text in wanted.items()]
    return [tick for tick in ticks if -1e-9 <= tick[0] <= 1 + 1e-9]


@app.class_definition(hide_code=True)
class StencilMatch(anywidget.AnyWidget):
    """Drag and stretch a wavelet over data, uncovering its map cell by cell."""

    _esm = (
        JS
        + """
    function render({ model, el }) {
      const W = 880, L = 70, R = 16, H = 470, plot = W - L - R;
      const data = model.get("data"), n = data.length, ms = model.get("ms");
      const pLo = model.get("p_lo"), pHi = model.get("p_hi"), cyc = model.get("cycles");
      const nx = model.get("nx"), ny = model.get("ny"), top = model.get("top");
      const sx = i => L + i / (n - 1) * plot;
      const svg = make("svg", { viewBox: `0 0 ${W} ${H}`, class: "wv wv-stencil" });
      const text = (x, y, s, cls = "wv-soft", anchor = "start") =>
        make("text", { x, y, class: cls, "text-anchor": anchor }, s);
      const Y1 = 75, Y2 = 200, M0 = 290, MH = 140;
      const line = make("polyline", { class: "wv-data" });
      const wave = make("polyline", { class: "wv-orange" });
      const pos = make("path", { class: "wv-pos" }), neg = make("path", { class: "wv-neg" });
      const score = text(W - R, 146, "", "wv-strong", "end");
      const grip = make("g", { class: "wv-grip", tabindex: 0, role: "slider",
        "aria-label": "stencil: left and right move it, up and down stretch it",
        "aria-valuemin": 0, "aria-valuemax": ms });
      const zone = make("rect", { y: 20, height: 225, class: "wv-zone", rx: 6 });
      grip.append(zone);
      const edge = make("rect", { width: 14, height: 40, y: Y1 - 20, rx: 7, class: "wv-edge" });
      const map = make("image", { x: L, y: M0, width: plot, height: MH,
        preserveAspectRatio: "none" });
      const cross = make("circle", { r: 7, class: "wv-cross" });
      const lift = make("rect", { x: 34, width: 26, height: 16, rx: 8, class: "wv-lift",
        tabindex: 0, role: "slider", "aria-label": "lift the whole sound",
        "aria-valuemin": -1, "aria-valuemax": 1 });
      svg.append(
        text(L, 14, "sound (grey) and stencil (orange): drag the stencil, stretch it by its edge"),
        make("line", { x1: L, x2: W - R, y1: Y1, y2: Y1, class: "wv-zero" }), line,
        text(L, 146, "sound × stencil: blue agrees, red disagrees"),
        make("line", { x1: L, x2: W - R, y1: Y2, y2: Y2, class: "wv-zero" }), pos, neg, score,
        text(L, 280, "strength at every place you have tried"),
        make("rect", { x: L, y: M0, width: plot, height: MH, class: "wv-frame" }), map,
        text(L - 8, M0 + 12, "short", "wv-soft", "end"),
        text(L - 8, M0 + MH - 2, "long", "wv-soft", "end"),
        text(4, Y1 - 44, "lift"), wave, grip, edge, lift, cross);
      for (let k = 0; k <= 6; k++) {
        svg.append(text(L + k / 6 * plot, H - 22, (k / 6 * ms).toFixed(0), "wv-soft", "middle"));
      }
      svg.append(text(L + plot / 2, H - 4, "time (thousandths of a second)", "wv-soft", "middle"));
      const button = document.createElement("button");
      button.className = "wv-button";
      button.textContent = "Uncover the whole map";
      el.append(svg, button);

      const values = bytes(model.get("grid")), seen = new Uint8Array(nx * ny);
      let place = model.get("place"), period = model.get("period"), level = model.get("level");
      const perMs = (n - 1) / ms;
      const reach = p => 2.5 * cyc * p;
      const uncover = () => {
        const cx = place / ms * (nx - 1);
        const cy = Math.log(period / pLo) / Math.log(pHi / pLo) * (ny - 1);
        for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
          if (((x - cx) / 11) ** 2 + ((y - cy) / 3.2) ** 2 <= 1) seen[y * nx + x] = 1;
        }
      };
      const draw = () => {
        const half = reach(period), s = cyc * period * perMs, c = place * perMs;
        const from = Math.max(0, Math.ceil(c - 3 * s)), to = Math.min(n - 1, Math.floor(c + 3 * s));
        const bell = [], co = [], si = [];
        for (let i = from; i <= to; i++) {
          const b = Math.exp(-(((i - c) / s) ** 2) / 2), a = 2 * Math.PI * (i - c) / perMs / period;
          bell.push(b); co.push(b * Math.cos(a)); si.push(b * Math.sin(a));
        }
        const sum = v => v.reduce((a, b) => a + b, 0), B = sum(bell);
        const kc = sum(co) / B, ks = sum(si) / B;
        let E = 0;
        bell.forEach((b, j) => { co[j] -= kc * b; si[j] -= ks * b; E += co[j] ** 2 + si[j] ** 2; });
        const peak = Math.max(...co.map(Math.abs));
        let total = 0, up = "", down = "", prod = [];
        for (let j = 0; j < co.length; j++) {
          const p = co[j] / peak * (data[from + j] + level);
          total += co[j] * (data[from + j] + level);
          prod.push(p);
        }
        const area = f => `M${sx(from)},${Y2}` +
          prod.map((p, j) => `L${sx(from + j).toFixed(1)},${(Y2 - 30 * f(p)).toFixed(1)}`).join("") +
          `L${sx(to)},${Y2}Z`;
        pos.setAttribute("d", area(p => Math.max(p, 0)));
        neg.setAttribute("d", area(p => Math.min(p, 0)));
        line.setAttribute("points", data.map((d, i) => `${sx(i)},${Y1 - 28 * (d + level * .8)}`).join(" "));
        wave.setAttribute("points", co.map((v, j) => `${sx(from + j)},${Y1 - 34 * v / peak}`).join(" "));
        const now = total / Math.sqrt(E) / top;
        model.set("score", now);
        score.textContent = `blue − red = ${now >= 0 ? "+" : "−"}${Math.abs(now).toFixed(2)}`;
        const x0 = sx((place - half) * perMs), x1 = sx((place + half) * perMs);
        zone.setAttribute("x", x0); zone.setAttribute("width", x1 - x0);
        edge.setAttribute("x", x1 - 7);
        lift.setAttribute("y", Y1 - 8 - 28 * level * .8);
        lift.setAttribute("aria-valuenow", level.toFixed(2));
        grip.setAttribute("aria-valuenow", place.toFixed(1));
        cross.setAttribute("cx", sx(place * perMs));
        cross.setAttribute("cy", M0 + Math.log(period / pLo) / Math.log(pHi / pLo) * MH);
        map.setAttribute("href",
          heat(values, nx, ny, isDark(el), i => seen[i]).toDataURL());
      };
      let timer;
      const change = () => {
        period = clamp(period, pLo, pHi);
        place = clamp(place, reach(period), ms - reach(period));
        uncover(); draw();
        clearTimeout(timer);
        timer = setTimeout(() => {
          model.set("place", place); model.set("period", period); model.set("level", level);
          model.save_changes();
        }, 120);
      };
      let mode = null, grab = 0;
      const start = (kind, node) => node.addEventListener("pointerdown", e => {
        mode = kind; grab = (point(svg, e, W)[0] - L) / plot * ms - place;
        svg.setPointerCapture(e.pointerId); node.focus(); e.preventDefault();
      });
      start("move", grip); start("stretch", edge); start("lift", lift);
      svg.addEventListener("pointermove", e => {
        if (!mode) return;
        const [x, y] = point(svg, e, W), t = (x - L) / plot * ms;
        if (mode === "move") place = t - grab;
        if (mode === "stretch") period = (t - place) / 2.5 / cyc;
        if (mode === "lift") level = clamp((Y1 - y) / 28 / .8, -1, 1);
        change();
      });
      const stop = () => { mode = null; };
      svg.addEventListener("pointerup", stop);
      svg.addEventListener("pointercancel", stop);
      svg.addEventListener("keydown", e => {
        const step = { ArrowLeft: [-.5, 1], ArrowRight: [.5, 1], ArrowUp: [0, 1.04],
          ArrowDown: [0, 1 / 1.04] }[e.key];
        if (!step) return;
        e.preventDefault();
        if (e.target === lift) level = clamp(level + (step[0] + Math.sign(step[1] - 1)) * .1, -1, 1);
        else { place += step[0]; period *= step[1]; }
        change();
      });
      button.addEventListener("click", () => { seen.fill(1); draw(); });
      uncover(); draw();
      return () => clearTimeout(timer);
    }
    export default { render };
    """
    )
    _css = """
    .wv { width: 100%; max-width: 880px; font: 13px system-ui, sans-serif; display: block; }
    .wv text { fill: currentColor; }
    .wv .wv-soft { opacity: .7; }
    .wv .wv-strong { font-weight: 600; font-size: 15px; }
    .wv .wv-data { fill: none; stroke: #8a8f98; stroke-width: 1.5; }
    .wv .wv-orange { fill: none; stroke: #f47230; stroke-width: 2.5; pointer-events: none; }
    .wv .wv-pos { fill: #257de0; } .wv .wv-neg { fill: #ec4647; }
    .wv .wv-zero { stroke: currentColor; opacity: .2; }
    .wv .wv-frame { fill: none; stroke: currentColor; opacity: .3; }
    .wv .wv-zone { fill: #f47230; fill-opacity: .08; }
    .wv .wv-edge, .wv .wv-lift { fill: #f47230; } .wv .wv-lift { fill: #8a8f98; }
    .wv .wv-edge { cursor: ew-resize; } .wv .wv-lift { cursor: ns-resize; }
    .wv .wv-grip { cursor: grab; }
    .wv .wv-cross { fill: none; stroke: #f47230; stroke-width: 3; pointer-events: none; }
    .wv-stencil { touch-action: none; }
    .wv-button { font: 13px system-ui, sans-serif; padding: 5px 12px; border-radius: 6px;
      border: 1px solid #8a8f98; background: transparent; color: inherit; cursor: pointer; }
    """
    data = traitlets.List([]).tag(sync=True)
    ms = traitlets.Float(60.0).tag(sync=True)
    p_lo = traitlets.Float(1.0).tag(sync=True)
    p_hi = traitlets.Float(6.0).tag(sync=True)
    cycles = traitlets.Float(0.7).tag(sync=True)
    grid = traitlets.Unicode("").tag(sync=True)
    nx = traitlets.Int(1).tag(sync=True)
    ny = traitlets.Int(1).tag(sync=True)
    top = traitlets.Float(1.0).tag(sync=True)
    place = traitlets.Float(15.0).tag(sync=True)
    period = traitlets.Float(2.8).tag(sync=True)
    level = traitlets.Float(0.0).tag(sync=True)
    score = traitlets.Float(0.0).tag(sync=True)


@app.class_definition(hide_code=True)
class MapView(anywidget.AnyWidget):
    """A wavelet map under the data it came from, with a readout and an optional crosshair."""

    _esm = (
        JS
        + """
    function render({ model, el }) {
      const g = k => model.get(k);
      const W = 880, L = 70, R = 16, plot = W - L - R, MH = g("height");
      const trace = g("trace"), TH = trace.length ? 60 : 0, M0 = 24 + TH + (TH ? 8 : 0);
      const H = M0 + MH + 40, nx = g("nx"), ny = g("ny"), words = g("words");
      const svg = make("svg", { viewBox: `0 0 ${W} ${H}`, class: "wv", role: "img",
        "aria-label": g("title") });
      const text = (x, y, s, anchor = "start") =>
        make("text", { x, y, class: "wv-soft", "text-anchor": anchor }, s);
      svg.append(text(L, 14, g("title")));
      const out = text(W - R, 14, "", "end");
      out.setAttribute("class", "wv-strong");
      svg.append(out);
      if (TH) {
        const lo = Math.min(...trace), hi = Math.max(...trace), y = v =>
          24 + TH - (v - lo) / (hi - lo || 1) * TH;
        svg.append(make("polyline", { class: "wv-data", points:
          trace.map((v, i) => `${L + i / (trace.length - 1) * plot},${y(v)}`).join(" ") }));
      }
      const values = bytes(g("grid")), edges = g("edges");
      const fade = i => {
        if (!edges.length) return 1;
        const x = (i % nx) / (nx - 1), e = edges[Math.floor(i / nx)];
        return Math.min(x, 1 - x) < e ? .35 : 1;
      };
      svg.append(make("rect", { x: L, y: M0, width: plot, height: MH, class: "wv-frame" }),
        make("image", { x: L, y: M0, width: plot, height: MH, preserveAspectRatio: "none",
          href: heat(values, nx, ny, isDark(el), fade).toDataURL() }));
      for (const [f, s] of g("y_ticks")) svg.append(text(L - 8, M0 + f * MH + 4, s, "end"));
      for (const [f, s] of g("x_ticks")) svg.append(text(L + f * plot, M0 + MH + 17, s, "middle"));
      svg.append(text(L + plot / 2, M0 + MH + 34, g("x_label"), "middle"));
      for (const [x, y, w, h] of g("boxes")) svg.append(make("rect", { x: L + (x - w / 2) * plot,
        y: M0 + (y - h / 2) * MH, width: w * plot, height: h * MH, class: "wv-box" }));
      const cross = make("path", { class: "wv-cross" });
      svg.append(cross);
      el.append(svg);

      let at = g("at");
      const read = (fx, fy) => {
        const ix = Math.round(fx * (nx - 1)), iy = Math.round(fy * (ny - 1));
        const x = g("x0") + fx * (g("x1") - g("x0"));
        const size = g("p0") * (g("p1") / g("p0")) ** fy;
        const place = words.length
          ? "“" + words.slice(Math.max(0, Math.round(x) - 2), Math.round(x) + 3).join(" ") + "”"
          : `${x.toFixed(1)} ${g("x_unit")}`;
        const shown = g("invert") ? `${(1 / size).toFixed(0)} per second`
          : `${size.toFixed(size < 10 ? 1 : 0)} ${g("p_unit")}`;
        out.textContent =
          `${place} · ${shown} · ${g("value_name")} ${Math.round(values[iy * nx + ix] / 2.55)}%`;
      };
      const draw = () => {
        if (!at.length) return;
        const x = L + at[0] * plot, y = M0 + at[1] * MH;
        cross.setAttribute("d", `M${x},${M0}V${M0 + MH}M${L},${y}H${W - R}`);
        read(at[0], at[1]);
      };
      const inside = e => {
        const [x, y] = point(svg, e, W);
        return [clamp((x - L) / plot, 0, 1), clamp((y - M0) / MH, 0, 1)];
      };
      let timer, held = false;
      const pick = p => {
        at = [clamp(p[0], 0, 1), clamp(p[1], 0, 1)]; draw();
        clearTimeout(timer);
        timer = setTimeout(() => { model.set("at", at); model.save_changes(); }, 80);
      };
      svg.addEventListener("pointermove", e => {
        if (held) pick(inside(e)); else read(...inside(e));
      });
      svg.addEventListener("pointerleave", () => { if (at.length) draw(); else out.textContent = ""; });
      if (at.length) {
        svg.classList.add("wv-pick");
        svg.setAttribute("tabindex", 0);
        svg.setAttribute("role", "application");
        svg.addEventListener("pointerdown", e => {
          held = true; svg.setPointerCapture(e.pointerId); pick(inside(e));
        });
        svg.addEventListener("pointerup", () => { held = false; });
        svg.addEventListener("pointercancel", () => { held = false; });
        svg.addEventListener("keydown", e => {
          const d = { ArrowLeft: [-.02, 0], ArrowRight: [.02, 0], ArrowUp: [0, -.03],
            ArrowDown: [0, .03] }[e.key];
          if (d) { e.preventDefault(); pick([at[0] + d[0], at[1] + d[1]]); }
        });
      }
      draw();
      return () => clearTimeout(timer);
    }
    export default { render };
    """
    )
    _css = (
        StencilMatch._css
        + """
    .wv .wv-box { fill: #f47230; fill-opacity: .15; stroke: #f47230; stroke-width: 2.5; }
    .wv-pick { cursor: crosshair; touch-action: none; }
    """
    )
    grid = traitlets.Unicode("").tag(sync=True)
    nx = traitlets.Int(1).tag(sync=True)
    ny = traitlets.Int(1).tag(sync=True)
    height = traitlets.Int(240).tag(sync=True)
    title = traitlets.Unicode("").tag(sync=True)
    trace = traitlets.List([]).tag(sync=True)
    words = traitlets.List([]).tag(sync=True)
    edges = traitlets.List([]).tag(sync=True)
    boxes = traitlets.List([]).tag(sync=True)
    x_ticks = traitlets.List([]).tag(sync=True)
    y_ticks = traitlets.List([]).tag(sync=True)
    x0 = traitlets.Float(0.0).tag(sync=True)
    x1 = traitlets.Float(1.0).tag(sync=True)
    p0 = traitlets.Float(1.0).tag(sync=True)
    p1 = traitlets.Float(2.0).tag(sync=True)
    x_label = traitlets.Unicode("").tag(sync=True)
    x_unit = traitlets.Unicode("").tag(sync=True)
    p_unit = traitlets.Unicode("").tag(sync=True)
    invert = traitlets.Bool(False).tag(sync=True)
    value_name = traitlets.Unicode("strength").tag(sync=True)
    at = traitlets.List([]).tag(sync=True)


@app.class_definition(hide_code=True)
class NoteRoll(anywidget.AnyWidget):
    """Notes that can be dragged up and down."""

    _esm = (
        JS
        + """
    function render({ model, el }) {
      const W = 880, L = 70, R = 16, plot = W - L - R, names = model.get("names");
      const step = 15, H = names.length * step + 22;
      const svg = make("svg", { viewBox: `0 0 ${W} ${H}`, class: "wv wv-stencil" });
      const y = k => 14 + (names.length - 1 - k) * step;
      names.forEach((name, k) => svg.append(
        make("line", { x1: L, x2: W - R, y1: y(k), y2: y(k), class: "wv-zero" }),
        make("text", { x: L - 8, y: y(k) + 4, class: "wv-soft", "text-anchor": "end" }, name)));
      el.append(svg);
      let notes = [...model.get("notes")];
      const w = plot / notes.length, words = model.get("words");
      const send = () => { model.set("notes", [...notes]); model.save_changes(); };
      const bars = notes.map((_, i) => {
        const bar = make("rect", { x: L + i * w + 2, width: w - 4, height: 12, rx: 6,
          class: "wv-note", tabindex: 0, role: "slider", "aria-label": `note ${i + 1}, ${words[i]}`,
          "aria-valuemin": 0, "aria-valuemax": names.length - 1 });
        const set = k => { notes[i] = clamp(k, 0, names.length - 1); place(); };
        bar.addEventListener("keydown", e => {
          const d = { ArrowUp: 1, ArrowDown: -1 }[e.key];
          if (d) { e.preventDefault(); set(notes[i] + d); send(); }
        });
        bar.addEventListener("pointerdown", e => { bar.setPointerCapture(e.pointerId); bar.focus(); });
        bar.addEventListener("pointermove", e => {
          if (bar.hasPointerCapture(e.pointerId)) {
            set(names.length - 1 - Math.round((point(svg, e, W)[1] - 14) / step));
          }
        });
        bar.addEventListener("pointerup", send);
        svg.append(bar);
        return bar;
      });
      const place = () => bars.forEach((bar, i) => {
        bar.setAttribute("y", y(notes[i]) - 6);
        bar.setAttribute("aria-valuenow", notes[i]);
        bar.setAttribute("aria-valuetext", names[notes[i]]);
      });
      const refresh = () => { notes = [...model.get("notes")]; place(); };
      model.on("change:notes", refresh);
      place();
      return () => model.off("change:notes", refresh);
    }
    export default { render };
    """
    )
    _css = StencilMatch._css + "\n.wv .wv-note { fill: #8a8f98; cursor: ns-resize; }"
    names = traitlets.List([]).tag(sync=True)
    words = traitlets.List([]).tag(sync=True)
    notes = traitlets.List([]).tag(sync=True)


@app.class_definition(hide_code=True)
class DetailTiles(anywidget.AnyWidget):
    """A picture split by size and direction. Click a tile to switch it off."""

    _esm = (
        JS
        + """
    function render({ model, el }) {
      const S = 420, n = model.get("n"), signed = bytes(model.get("tiles"));
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = n;
      const ctx = canvas.getContext("2d"), image = ctx.createImageData(n, n);
      const last = n >> model.get("levels");
      for (let i = 0; i < n * n; i++) {
        const v = signed[i] - 128, average = i % n < last && Math.floor(i / n) < last;
        const c = average ? [138, 143, 152] : v >= 0 ? [37, 125, 224] : [236, 70, 71];
        image.data.set([...c, Math.min(255, Math.abs(v) * 2)], 4 * i);
      }
      ctx.putImageData(image, 0, 0);
      const svg = make("svg", { viewBox: `0 0 ${S} ${S}`, class: "wv wv-tiles" });
      const pic = make("image", { width: S, height: S, href: canvas.toDataURL() });
      pic.style.imageRendering = "pixelated";
      svg.append(pic);
      const names = { h: "left–right changes", v: "up–down changes", d: "corners" };
      const tiles = [["a", model.get("levels"), 0, 0, "the blurred picture"]];
      for (let k = 1; k <= model.get("levels"); k++) {
        tiles.push(["h", k, 1, 0], ["v", k, 0, 1], ["d", k, 1, 1]);
      }
      const nodes = tiles.map(([kind, k, x, y]) => {
        const size = S / 2 ** k, id = kind + k;
        const node = make("rect", { x: x * size + 1, y: y * size + 1, width: size - 2,
          height: size - 2, class: "wv-tile", tabindex: 0, role: "switch",
          "aria-label": kind === "a" ? "blurred picture" : `${names[kind]}, ${2 ** k} pixels` });
        node.append(make("title", {}, node.getAttribute("aria-label")));
        const flip = () => {
          const off = model.get("off");
          model.set("off", off.includes(id) ? off.filter(o => o !== id) : [...off, id]);
          model.save_changes(); draw();
        };
        node.addEventListener("click", flip);
        node.addEventListener("keydown", e => {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flip(); }
        });
        svg.append(node);
        if (k === 1) svg.append(make("text", { x: x * size + 8, y: y * size + 18,
          class: "wv-soft wv-name" }, names[kind]));
        return [id, node];
      });
      const draw = () => nodes.forEach(([id, node]) => {
        const off = model.get("off").includes(id);
        node.classList.toggle("wv-off", off);
        node.setAttribute("aria-checked", !off);
      });
      model.on("change:off", draw);
      draw();
      el.append(svg);
      return () => model.off("change:off", draw);
    }
    export default { render };
    """
    )
    _css = (
        StencilMatch._css
        + """
    .wv-tiles { max-width: 420px; }
    .wv .wv-tile { fill: transparent; stroke: currentColor; stroke-opacity: .35; cursor: pointer; }
    .wv .wv-tile:hover, .wv .wv-tile:focus-visible { stroke: #f47230; stroke-opacity: 1;
      stroke-width: 3; outline: none; }
    .wv .wv-tile.wv-off { fill: #8a8f98; fill-opacity: .92; }
    .wv .wv-name { pointer-events: none; }
    """
    )
    n = traitlets.Int(1).tag(sync=True)
    levels = traitlets.Int(1).tag(sync=True)
    tiles = traitlets.Unicode("").tag(sync=True)
    off = traitlets.List([]).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. A stencil that finds one size of wiggle

    Two notes from the tune, 0.03 seconds each: a low C, then a high C. Drag the orange **wavelet**
    until everything turns blue, then hunt for the second note.
    """)
    return


@app.function(hide_code=True)
def two_notes():
    """60 ms of sound: low C, then high C an octave up. Returns samples and samples per ms."""
    rate = 320 / 60
    t = np.arange(320) / rate
    return np.where(t < 30, np.sin(2 * np.pi * 0.2616 * t), np.sin(2 * np.pi * 0.5233 * t)), rate


@app.cell(hide_code=True)
def _():
    _sound, _rate = two_notes()
    _periods = np.geomspace(1.2, 6, 48)
    _map = np.abs(wavelet_map(_sound, _periods * _rate, 0.7))
    _places = np.arange(320) / _rate
    for _row, _p in zip(_map, _periods):
        _row[(_places < 1.75 * _p) | (_places > 60 - 1.75 * _p)] = 0
    match = mo.ui.anywidget(
        StencilMatch(
            data=np.round(_sound, 4).tolist(),
            p_lo=1.2,
            p_hi=6.0,
            top=float(_map.max()),
            place=12.0,
            period=2.7,
            **pack(_map, columns=320),
        )
    )
    mo.vstack([match])
    return (match,)


@app.cell(hide_code=True)
def _(match):
    _place, _period = match.value["place"], match.value["period"]
    if _place < 27 and abs(_period / 3.82 - 1) < 0.12:
        _say, _kind = "Found the low C: one wiggle lasts 3.8 ms, so 262 per second.", "success"
    elif _place > 33 and abs(_period / 1.91 - 1) < 0.12:
        _say, _kind = "Found the high C: one wiggle lasts 1.9 ms, so 523 per second.", "success"
    else:
        _say, _kind = (
            "Blue and red mostly cancel here. Stretch the stencil, or move it to the other note.",
            "info",
        )
    mo.vstack(
        [
            mo.callout(_say, kind=_kind),
            mo.md(
                "Nudge a good match sideways: peaks meet valleys and it turns red. So the map uses "
                "two stencils, a cosine and a sine, and keeps the length of the arrow they make."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Why ignore the background?** Drag the grey *lift* handle: the sound moves up, "
                "blue − red stays put."
            ),
            mo.ui.anywidget(
                FormulaAnimation(
                    steps=[
                        {
                            "tex": r"\text{score} = \sum_t w_t\, x_t",
                            "note": "multiply sound x by stencil w, then add",
                        },
                        {
                            "tex": r"\sum_t w_t\,(x_t + c) = \sum_t w_t\, x_t + c \sum_t w_t",
                            "note": "lift the sound by c, and split the sum",
                        },
                        {
                            "tex": r"\sum_t w_t = 0",
                            "note": "a wavelet is built to go up exactly as much as down",
                        },
                        {
                            "tex": r"\sum_t w_t\,(x_t + c) = \sum_t w_t\, x_t \quad\blacksquare",
                            "note": "any constant background scores nothing",
                        },
                    ],
                    height=230,
                    spotlight=False,
                )
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Music: every size, every place

    Section 1 tried one spot at a time. Now try them all, for the whole first verse. Drag notes and
    listen.
    """)
    return


@app.cell(hide_code=True)
def _():
    NAMES = ["C4", "D4", "E4", "F4", "G4", "A4", "B♭4", "C5", "D5"]
    PITCH = np.array([261.63, 293.66, 329.63, 349.23, 392.0, 440.0, 466.16, 523.25, 587.33])
    _line = "On the first day of Christ- mas my true love gave to me a par- tridge in a pear (pear) tree"
    _syllables = _line.split()
    roll = mo.ui.anywidget(
        NoteRoll(
            names=NAMES,
            words=_syllables,
            notes=[0, 0, 0, 3, 3, 3, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8, 6, 5, 3, 4, 3],
        )
    )
    backwards = mo.ui.switch(label="play backwards")
    ring = mo.ui.slider(
        1, 40, 1, value=8, label="wiggles in the stencil", show_value=True, debounce=True
    )
    footprint = mo.ui.switch(label="show the stencil's footprint", value=True)
    return NAMES, PITCH, backwards, footprint, ring, roll


@app.function(hide_code=True)
def play(pitches, rate, seconds=0.25):
    """Turn a list of frequencies into sound, one soft-edged pure tone per note."""
    t = np.arange(int(rate * seconds)) / rate
    fade = np.minimum(1, np.minimum(t, seconds - t) / 0.02)
    return np.concatenate([fade * np.sin(2 * np.pi * p * t) for p in pitches])


@app.cell(hide_code=True)
def _(PITCH, backwards, roll):
    _notes = PITCH[roll.value["notes"]]
    _way = -1 if backwards.value else 1
    sound = play(_notes, 2000)[::_way]
    _speaker = mo.audio(play(_notes, 8000)[::_way], rate=8000)
    mo.vstack([roll, mo.hstack([_speaker, backwards], justify="start", gap=2)])
    return (sound,)


@app.function(hide_code=True)
def blur(frequency, cycles):
    """Spread (standard deviation) of a stencil's energy in seconds, and in repeats per second."""
    width = cycles / frequency
    return width / np.sqrt(2), 1 / (2 * np.sqrt(2) * np.pi * width)


@app.cell(hide_code=True)
def _(NAMES, PITCH, footprint, ring, sound):
    sound_periods = 1 / np.geomspace(700, 220, 72)
    _map = wavelet_map(sound, sound_periods * 2000, ring.value)
    _seconds = len(sound) / 2000
    _boxes = []
    for _f, _x in ((262, 0.2), (440, 0.5), (587, 0.8)):
        _dt, _df = blur(_f, ring.value)
        _low, _high = max(_f - 3 * _df, 220), min(_f + 3 * _df, 700)
        _tall = np.log(_high / _low) / np.log(700 / 220)
        _mid = np.log(700 / np.sqrt(_high * _low)) / np.log(700 / 220)
        _boxes.append([_x, float(_mid), float(6 * _dt / _seconds), float(_tall)])
    _shown = [0, 3, 5, 7, 8]
    _view = MapView(
        **pack(_map),
        title="Map of the tune: high notes at the top",
        x1=_seconds,
        p0=float(sound_periods[0]),
        p1=float(sound_periods[-1]),
        invert=True,
        x_unit="s",
        x_label="time (seconds)",
        x_ticks=[[k / _seconds, str(k)] for k in range(6)],
        y_ticks=log_ticks(sound_periods, {1 / PITCH[k]: NAMES[k] for k in _shown}),
        boxes=_boxes if footprint.value else [],
    )
    _numbers = " · ".join(
        f"{_name}: ±{1000 * _dt:.0f} ms × ±{_df:.1f} per second = {_dt * _df:.2f}"
        for _name, (_dt, _df) in {
            "C4": blur(262, ring.value),
            "A4": blur(440, ring.value),
            "D5": blur(587, ring.value),
        }.items()
    )
    mo.vstack(
        [
            mo.hstack([ring, footprint], justify="start", gap=2),
            mo.ui.anywidget(_view),
            mo.md(
                "Few wiggles: sharp timing, blurry pitch. Many: the reverse. Orange marks how far "
                f"each stencil reaches (3 blurs each way). One blur is\n\n{_numbers}"
            ),
        ]
    )
    return (sound_periods,)


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Can some size beat both blurs?** No: the products above are all the same. Here is why."),
            mo.ui.anywidget(
                FormulaAnimation(
                    steps=[
                        {
                            "tex": r"w(t)\;\to\; w(t/s)",
                            "note": "stretch the stencil to be s times longer",
                        },
                        {
                            "tex": r"\Delta t \;\to\; s\,\Delta t",
                            "note": "it covers s times more time",
                        },
                        {
                            "tex": r"\cos(2\pi f\, t/s) = \cos\!\big(2\pi \tfrac{f}{s}\, t\big)",
                            "note": "each pure wave inside it slows down from f to f/s",
                        },
                        {
                            "tex": r"\Delta f \;\to\; \Delta f / s",
                            "note": "so its spread of frequencies shrinks by s",
                        },
                        {
                            "tex": r"s\,\Delta t \cdot \frac{\Delta f}{s} = \Delta t\,\Delta f"
                            r"\quad\blacksquare",
                            "note": "s cancels: only the number of wiggles moves the trade-off, never the product",
                        },
                    ],
                    height=230,
                    spotlight=False,
                )
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(NAMES, PITCH, sound):
    _strength = np.abs(np.fft.rfft(sound))
    _freq = np.fft.rfftfreq(len(sound), 1 / 2000)
    _keep = (_freq > 220) & (_freq < 700)
    _chart = (
        alt.Chart(
            pd.DataFrame({"frequency": _freq[_keep], "strength": _strength[_keep]}).iloc[::3]
        )
        .mark_area(color=BLUE, opacity=0.75)
        .encode(
            x=alt.X(
                "frequency",
                scale=alt.Scale(type="log", domain=[220, 700]),
                axis=alt.Axis(
                    values=PITCH.round(1).tolist(), format=".0f", title="frequency (per second)"
                ),
            ),
            y=alt.Y("strength", axis=alt.Axis(labels=False, ticks=False)),
        )
        .properties(width=780, height=110)
    )
    mo.vstack(
        [
            mo.md(
                "**What the map adds.** The older Fourier transform totals each pitch over the whole "
                "song. Switch on *play backwards*: the map flips, but these totals don't change."
            ),
            _chart,
            mo.md(f"The peaks say *which* notes ({NAMES[0]} to {NAMES[-1]}), never *when*."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Text: where a word returns

    Swap sound for words: write 1 where a word appears, 0 elsewhere. "Size" is now a **gap between
    repeats**, counted in words. Hover over the map to read the lyrics.
    """)
    return


@app.function(hide_code=True)
def lyrics():
    gifts = [
        "a partridge in a pear tree",
        "two turtle doves",
        "three French hens",
        "four calling birds",
        "five gold rings",
        "six geese a-laying",
        "seven swans a-swimming",
        "eight maids a-milking",
        "nine ladies dancing",
        "ten lords a-leaping",
        "eleven pipers piping",
        "twelve drummers drumming",
    ]
    days = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth"
    verses = []
    for d, day in enumerate(days.split()):
        today = [gifts[k] for k in range(d, 0, -1)] + [("and " if d else "") + gifts[0]]
        verses.append(
            f"On the {day} day of Christmas my true love gave to me\n" + ",\n".join(today) + "."
        )
    return "\n\n".join(verses)


@app.function(hide_code=True)
def split_words(text, limit=3000):
    return re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", text.lower())[:limit]


@app.cell(hide_code=True)
def _():
    text_box = mo.ui.text_area(
        value=lyrics(), label="Paste any text of 80 words or more", rows=8, full_width=True
    )
    return (text_box,)


@app.function(hide_code=True)
def word_choices(text, lengths_label):
    """The words, and what can be followed: repeated words, rarest first, then word lengths."""
    words = split_words(text)
    counts = Counter(words).most_common(60)
    choices = [w for w, c in reversed(counts) if 3 <= c < len(words)]
    if len({len(w) for w in words}) > 1:
        choices.insert(0, lengths_label)
    return words, choices


@app.cell(hide_code=True)
def _(text_box):
    LENGTHS = "(length of every word)"
    words, _options = word_choices(text_box.value, LENGTHS)
    text_usable = len(words) >= 80 and bool(_options)
    if not text_usable:
        words, _options = word_choices(lyrics(), LENGTHS)
    word_pick = mo.ui.dropdown(
        _options,
        value="partridge" if "partridge" in _options else _options[-1],
        label="follow the word",
    )
    shuffle_words = mo.ui.switch(label="shuffle the words")
    return LENGTHS, shuffle_words, text_usable, word_pick, words


@app.function(hide_code=True)
def text_signal(words, pick, lengths_label):
    if pick == lengths_label or pick is None:
        return np.array([len(w) for w in words], dtype=float)
    return np.array([w == pick for w in words], dtype=float)


@app.cell(hide_code=True)
def _(LENGTHS, shuffle_words, text_box, text_usable, word_pick, words):
    _paste = mo.accordion({"Use your own text": text_box})
    _notice = mo.callout("That text is too short or too uniform, so this is the song.", kind="warn")
    _n = len(words)
    text_data = text_signal(words, word_pick.value, LENGTHS)
    text_periods = np.geomspace(4, _n / 6, 48)
    _order = np.random.default_rng(1).permutation(_n) if shuffle_words.value else np.arange(_n)
    _real = np.abs(wavelet_map(text_data, text_periods))
    _map = np.abs(wavelet_map(text_data[_order], text_periods))
    _ticks = {k: f"{k}" for k in (4, 10, 20, 40, 80, 160, 320)}
    _view = MapView(
        **pack(_map, top=float(max(_real.max(), _map.max()))),
        title="Map of the text: short gaps at the top, long gaps at the bottom",
        trace=text_data[_order].tolist(),
        words=[words[k] for k in _order],
        edges=(np.sqrt(2) * text_periods / _n).tolist(),
        x1=float(_n - 1),
        p0=float(text_periods[0]),
        p1=float(text_periods[-1]),
        p_unit="words",
        x_label="position in the text (words); paler where the stencil hangs off the end",
        x_ticks=[[k / (_n - 1), str(k)] for k in range(0, _n, max(50, _n // 400 * 50))],
        y_ticks=log_ticks(text_periods, _ticks),
    )
    mo.vstack(
        [
            mo.hstack([word_pick, shuffle_words], justify="start", gap=2),
            mo.ui.anywidget(_view),
            mo.md(
                "Each verse of the song is longer than the last, so *partridge* returns after 22 "
                "words, then 25, 28 ... 52: the dark band slides down to longer gaps."
            )
            if word_pick.value == "partridge" and not shuffle_words.value
            else mo.md("Look for a band: its height is the gap, its ends are where it holds."),
            *([] if text_usable else [_notice]),
            _paste,
        ]
    )
    return text_data, text_periods


@app.cell(hide_code=True)
def _():
    shuffle_proof = mo.ui.anywidget(
        FormulaAnimation(
            steps=[
                {
                    "tex": r"d = \sum_t w_t\, x_t",
                    "note": "one score; x is shuffled data with average 0 and mean square σ²",
                },
                {
                    "tex": r"E[d^2] = \sum_t w_t^2\, E[x_t^2] + \sum_{t \ne u} w_t w_u\, E[x_t x_u]",
                    "note": "square it, and average over all shuffles",
                },
                {
                    "tex": r"E[x_t^2] = \sigma^2, \quad E[x_t x_u] = -\tfrac{\sigma^2}{N-1}",
                    "note": "all x add to 0, so the other N − 1 values add to −x",
                },
                {
                    "tex": r"\sum_t w_t^2 = 1, \quad \sum_{t \ne u} w_t w_u = 0^2 - 1 = -1",
                    "note": "the stencil has energy 1 and adds up to 0",
                },
                {
                    "tex": r"E[d^2] = \sigma^2 + \tfrac{\sigma^2}{N-1} = \tfrac{N}{N-1}\,\sigma^2"
                    r"\quad\blacksquare",
                    "note": "no size appears: shuffled data is equally strong at every size",
                },
            ],
            height=230,
            spotlight=False,
        )
    )
    mo.vstack(
        [
            mo.md(
                "**Is it real, or would any order do?** Shuffling keeps the words and destroys the "
                "order, so it shows what chance looks like: the same strength at every size."
            ),
            shuffle_proof,
        ]
    )
    return


@app.function(hide_code=True)
def shuffle_test(data, periods, shuffles=99, seed=0):
    """Per size: mean strength of the data, and of each shuffle. Plus each map's brightest spot."""
    rng = np.random.default_rng(seed)
    rows = np.array([data, *(rng.permutation(data) for _ in range(shuffles))])
    rows = (rows - data.mean()) / data.std()
    n, average, brightest = len(data), [], np.zeros(shuffles + 1)
    for period in periods:
        wave = stencil(period)
        scores = np.abs(fftconvolve(rows, wave.conj()[::-1][None, :], mode="full", axes=1)) ** 2
        margin = int(2 * period)
        start = len(wave) // 2 + margin
        inside = scores[:, start : start + n - 2 * margin]
        average.append(inside.mean(axis=1))
        brightest = np.maximum(brightest, inside.max(axis=1))
    return np.array(average), brightest


@app.cell(hide_code=True)
def _(text_data, text_periods):
    _average, _spots = shuffle_test(text_data, text_periods[::2])
    _sizes = pd.DataFrame(
        {
            "gap": text_periods[::2],
            "real": _average[:, 0],
            "low": np.quantile(_average[:, 1:], 0.05, axis=1),
            "high": np.quantile(_average[:, 1:], 0.95, axis=1),
            "typical": _average[:, 1:].mean(axis=1),
        }
    )
    _x = alt.X("gap", scale=alt.Scale(type="log", nice=False), title="size (words)")
    _base = alt.Chart(_sizes).encode(x=_x)
    _left = (
        _base.mark_area(color=GREY, opacity=0.3).encode(
            y=alt.Y("low", title="average strength"), y2="high"
        )
        + _base.mark_line(color=GREY, strokeWidth=2).encode(y="typical")
        + _base.mark_line(color=BLUE, strokeWidth=2.5).encode(
            y="real", tooltip=[alt.Tooltip("gap", format=".0f"), alt.Tooltip("real", format=".2f")]
        )
    ).properties(width=370, height=170, title="Real order (blue), 99 shuffles (grey)")
    _right = (
        alt.Chart(pd.DataFrame({"spot": _spots[1:]}))
        .mark_bar(color=GREY, opacity=0.6)
        .encode(
            x=alt.X("spot", bin=alt.Bin(maxbins=24), title="brightest spot in the map"),
            y=alt.Y("count()", title="shuffles"),
        )
        + alt.Chart(pd.DataFrame({"spot": _spots[:1]}))
        .mark_rule(color=BLUE, strokeWidth=4)
        .encode(x="spot")
    ).properties(width=370, height=170, title="Brightest spot: real order (blue) or chance?")
    _below = int((_spots[1:] < _spots[0]).sum())
    _outside = int(((_sizes["real"] < _sizes["low"]) | (_sizes["real"] > _sizes["high"])).sum())
    if _below <= 1:
        _say = f"Dimmer than {99 - _below} of 99 shuffles: chance **clumps**, this is too **even**."
        _kind = "success"
    elif _below >= 98:
        _say = f"Brighter than {_below} of 99 shuffles: it **clumps** more than chance would."
        _kind = "success"
    elif _outside >= 9:  # shuffled text gets here about 1 to 3 times in 100
        _say = (
            f"No unusual bright spot, but {_outside} of {len(_sizes)} sizes leave the grey band: "
            "the word order **favours certain gaps**."
        )
        _kind = "success"
    else:
        _say = f"Brighter than {_below} of 99 shuffles: chance could easily do this."
        _kind = "warn"
    mo.vstack(
        [
            mo.hstack([_left, _right], justify="start"),
            mo.callout(mo.md(_say + " Try another word, or word lengths."), kind=_kind),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Many sensors: who moves together?

    One text gave one map. Four dancers wear motion sensors (simulated), so there are four maps to
    **compare**. Who copies Ann? It is hard to see by eye.
    """)
    return


@app.function(hide_code=True)
def dancers():
    """Two simulated minutes, 4 samples a second. The hidden links are the ones to discover."""
    rng = np.random.default_rng(12)
    t = np.arange(480) / 4

    def beat(period, wobble=0.12):
        return 2 * np.pi * t / period + np.cumsum(rng.normal(0, wobble, len(t)))

    def later(angle, seconds):
        return np.interp(t - seconds, t, angle)

    step, sway = beat(4), beat(12, 0.05)
    together = (t > 40) & (t < 80)
    ann = np.sin(step) + 0.8 * np.sin(sway) + rng.normal(0, 0.4, len(t))
    ben = np.where(together, np.sin(later(step, 1)), np.sin(beat(2.6)))
    cleo = 0.9 * np.sin(later(sway, -2)) + 0.7 * np.sin(beat(2.9))
    dov = np.sin(beat(5))
    return t, {
        "Ann": ann,
        "Ben": ben + rng.normal(0, 0.4, len(t)),
        "Cleo": cleo + rng.normal(0, 0.4, len(t)),
        "Dov": dov + rng.normal(0, 0.5, len(t)),
    }


@app.function(hide_code=True)
def togetherness(first, second, periods, cycles_averaged):
    """Coherence of two wavelet maps (0 to 1), and the angle of `first` ahead of `second`."""

    def smooth(rows):
        if cycles_averaged == 0:
            return rows
        t = np.arange(rows.shape[1])
        gap = t[:, None] - t
        rows = np.array(
            [
                row @ np.exp(-((gap / (cycles_averaged * p)) ** 2) / 2) / (cycles_averaged * p)
                for row, p in zip(rows, periods)
            ]
        )
        padded = np.concatenate([rows[:1], rows, rows[-1:]])
        return (padded[:-2] + padded[1:-1] + padded[2:]) / 3

    both = smooth(first * second.conj())
    alone = smooth(np.abs(first) ** 2) * smooth(np.abs(second) ** 2)
    return np.clip(np.abs(both) ** 2 / np.maximum(alone, 1e-30), 0, 1), np.angle(both)


@app.cell(hide_code=True)
def _():
    dance_time, dance = dancers()
    dance_periods = np.geomspace(1.5, 20, 48)
    dance_maps = {k: wavelet_map(v, dance_periods * 4) for k, v in dance.items()}
    pair = mo.ui.radio(
        ["Ann & Ben", "Ann & Cleo", "Ann & Dov", "Ben & Cleo", "Ben & Dov", "Cleo & Dov"],
        value="Ann & Ben",
        inline=True,
        label="compare",
    )
    averaged = mo.ui.slider(
        0, 4, 0.5, value=2, label="cycles averaged", show_value=True, debounce=True
    )
    return averaged, dance, dance_maps, dance_periods, dance_time, pair


@app.cell(hide_code=True)
def _(dance, dance_time, pair):
    _chosen = pair.value.split(" & ")
    _rows = pd.concat(
        [
            pd.DataFrame({"seconds": dance_time, "movement": v, "dancer": k, "on": k in _chosen})
            for k, v in dance.items()
        ]
    )
    _chart = (
        alt.Chart(_rows)
        .mark_line(strokeWidth=1.3, color=GREY)
        .encode(
            x=alt.X("seconds", title="time (seconds)"),
            y=alt.Y("movement", axis=None),
            opacity=alt.Opacity(
                "on", scale=alt.Scale(domain=[True, False], range=[1, 0.35]), legend=None
            ),
            row=alt.Row(
                "dancer", title=None, header=alt.Header(labelAngle=0, labelAlign="left", labelFontSize=13)
            ),
        )
        .properties(width=780, height=38)
        .configure_facet(spacing=4)
        .configure_view(stroke=None)
    )
    mo.vstack([pair, _chart])
    return


@app.cell(hide_code=True)
def _(averaged, dance_maps, dance_periods, pair):
    _one, _two = pair.value.split(" & ")
    closeness, angles = togetherness(
        dance_maps[_one], dance_maps[_two], dance_periods * 4, averaged.value
    )
    pair_view = mo.ui.anywidget(
        MapView(
            **pack(closeness, top=1.0),
            title=f"Where {_one} and {_two} keep step",
            value_name="in step",
            x1=119.75,
            x_unit="s",
            p0=float(dance_periods[0]),
            p1=float(dance_periods[-1]),
            p_unit="s rhythm",
            x_label="time (seconds); drag the crosshair",
            x_ticks=[[k / 119.75, str(k)] for k in range(0, 120, 20)],
            y_ticks=log_ticks(dance_periods, {k: f"{k} s" for k in (2, 4, 8, 12, 16)}),
            edges=(np.sqrt(2) * dance_periods / 120).tolist(),
            at=[0.5, float(np.log(4 / 1.5) / np.log(20 / 1.5))],
        )
    )
    mo.vstack([averaged, pair_view])
    return angles, closeness, pair_view


@app.cell(hide_code=True)
def _(angles, averaged, closeness, dance_periods, pair, pair_view):
    _x, _y = pair_view.value["at"]
    _i, _j = round(_y * (len(dance_periods) - 1)), round(_x * 479)
    _period, _level = dance_periods[_i], closeness[_i, _j]
    _delay = angles[_i, _j] / (2 * np.pi) * _period
    _one, _two = pair.value.split(" & ")
    _lead, _follow = (_one, _two) if _delay >= 0 else (_two, _one)
    if averaged.value == 0:
        _say, _kind = "Everything is 100% in step, even with Dov. Too good to be true!", "danger"
    elif _level > 0.8:
        _say = (
            f"At {_j / 4:.0f} s, on a {_period:.1f} s rhythm: **{_follow} follows {_lead}** by "
            f"{abs(_delay):.1f} s ({100 * _level:.0f}% in step)."
        )
        _kind = "success"
    else:
        _say = f"Only {100 * _level:.0f}% in step here. Drag the crosshair to a dark patch."
        _kind = "info"
    mo.vstack(
        [
            mo.callout(mo.md(_say), kind=_kind),
            mo.md(
                "Dov dances alone, so patches in his maps show what **chance** looks like. A delay is "
                "only known up to whole cycles: on a 4 s rhythm, 1 s late looks like 3 s early."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Two short proofs.** How arrows reveal a delay, and why *cycles averaged* can't be 0."
            ),
            mo.hstack(
                [
                    mo.ui.anywidget(
                        FormulaAnimation(
                            title="Delay",
                            steps=[
                                {
                                    "tex": r"A = a\, e^{i 2\pi t / P}",
                                    "note": "Ann's arrow turns once every P seconds",
                                },
                                {
                                    "tex": r"B = b\, e^{i 2\pi (t - \tau) / P}",
                                    "note": "Ben does the same, τ seconds later",
                                },
                                {
                                    "tex": r"A\,B^{*} = ab\; e^{i 2\pi \tau / P}",
                                    "note": "B* is B with its angle flipped; multiply, and t cancels",
                                },
                                {
                                    "tex": r"\tau = \tfrac{\text{angle}}{2\pi}\, P"
                                    r"\quad\blacksquare",
                                    "note": "the angle left over is the delay",
                                },
                            ],
                            height=240,
                            spotlight=False,
                        )
                    ),
                    mo.ui.anywidget(
                        FormulaAnimation(
                            title="Averaging",
                            steps=[
                                {
                                    "tex": r"\text{in step} = \frac{|\langle A B^{*}"
                                    r"\rangle|^2}{\langle |A|^2 \rangle\, \langle |B|^2 \rangle}",
                                    "note": "⟨ ⟩ is an average over nearby times",
                                },
                                {
                                    "tex": r"\frac{|A B^{*}|^2}{|A|^2\,|B|^2}",
                                    "note": "average over nothing",
                                },
                                {
                                    "tex": r"\frac{|A|^2\,|B|^2}{|A|^2\,|B|^2} = 1"
                                    r"\quad\blacksquare",
                                    "note": "lengths multiply: any two strangers look perfect",
                                },
                            ],
                            height=240,
                            spotlight=False,
                        )
                    ),
                ],
                widths="equal",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Pictures: slide in two directions

    A picture has two directions, so slide the stencil across *and* down. Use the smallest stencil
    there is, $[+,-]$: neighbours' **difference**, next to their **average**. Then repeat on the
    averages. Click tiles to switch them off.
    """)
    return


@app.function(hide_code=True)
def pear_tree(n=128):
    """The song's cover picture, drawn with formulas: values from 0 (black) to 1 (white)."""
    y, x = np.mgrid[0:n, 0:n] / n
    picture = 0.93 - 0.25 * y
    ground = y > 0.86
    picture[ground] = 0.5 + 0.18 * np.sign(np.sin(2 * np.pi * y * 32))[ground]
    trunk = (np.abs(x - 0.5) < 0.05) & (y > 0.55) & (y < 0.88)
    picture[trunk] = 0.28 + 0.12 * np.sign(np.sin(2 * np.pi * x * 32))[trunk]
    for cx, cy, r in ((0.5, 0.32, 0.25), (0.32, 0.45, 0.17), (0.68, 0.45, 0.17)):
        crown = (x - cx) ** 2 + (y - cy) ** 2 < r**2
        picture[crown] = 0.42 + 0.06 * np.sin(70 * x + 40 * y)[crown]
    for cx, cy in ((0.33, 0.3), (0.62, 0.22), (0.27, 0.5), (0.72, 0.5), (0.6, 0.47)):
        pear = ((x - cx) / 0.032) ** 2 + ((y - cy) / 0.045) ** 2 < 1
        picture[pear] = 0.85
    body = ((x - 0.47) / 0.075) ** 2 + ((y - 0.37) / 0.05) ** 2 < 1
    head = (x - 0.53) ** 2 + (y - 0.31) ** 2 < 0.03**2
    picture[body | head] = 0.12
    picture[(x - 0.538) ** 2 + (y - 0.305) ** 2 < 0.008**2] = 1
    return picture


@app.function(hide_code=True)
def split_picture(picture, levels):
    """Averages and differences of neighbours, across then down, repeated on the averages."""
    out = np.array(picture, dtype=float)
    size = len(out)
    for _ in range(levels):
        part = out[:size, :size]
        across = np.hstack([part[:, ::2] + part[:, 1::2], part[:, ::2] - part[:, 1::2]])
        out[:size, :size] = np.vstack([across[::2] + across[1::2], across[::2] - across[1::2]]) / 2
        size //= 2
    return out


@app.function(hide_code=True)
def join_picture(tiles, levels):
    """Undo `split_picture` exactly."""
    out = np.array(tiles, dtype=float)
    for level in range(levels, 0, -1):
        size = len(out) >> (level - 1)
        half = size // 2
        part = out[:size, :size]
        across = np.empty_like(part)
        across[::2], across[1::2] = part[:half] + part[half:], part[:half] - part[half:]
        whole = np.empty_like(part)
        whole[:, ::2] = across[:, :half] + across[:, half:]
        whole[:, 1::2] = across[:, :half] - across[:, half:]
        out[:size, :size] = whole / 2
    return out


@app.function(hide_code=True)
def switch_off(tiles, names):
    """Zero whole tiles, named like 'h1' (direction, level) or 'a3' (the average)."""
    out = tiles.copy()
    for name in names:
        size = len(out) >> int(name[1])
        row, column = {"a": (0, 0), "h": (0, 1), "v": (1, 0), "d": (1, 1)}[name[0]]
        out[row * size : (row + 1) * size, column * size : (column + 1) * size] = 0
    return out


@app.function(hide_code=True)
def picture_html(picture, label, width=420):
    """Show an array from 0 to 1 as a crisp greyscale PNG."""
    pixels = np.clip(255 * picture, 0, 255).astype(np.uint8)
    height, across = pixels.shape
    raw = b"".join(b"\0" + row.tobytes() for row in pixels)

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    png = b"\x89PNG\r\n\x1a\n" + b"".join(
        [
            chunk(b"IHDR", struct.pack(">IIBBBBB", across, height, 8, 0, 0, 0, 0)),
            chunk(b"IDAT", zlib.compress(raw)),
            chunk(b"IEND", b""),
        ]
    )
    source = base64.b64encode(png).decode()
    return mo.Html(
        f'<img alt="{label}" src="data:image/png;base64,{source}" '
        f'style="width:100%;max-width:{width}px;image-rendering:pixelated;border-radius:4px">'
    )


@app.cell(hide_code=True)
def _():
    cover = pear_tree()
    cover_tiles = split_picture(cover, 3)
    _shown = cover_tiles.copy()
    _shown[:16, :16] /= _shown[:16, :16].max()
    for _k in (1, 2, 3):
        _s = 128 >> _k
        for _r, _c in ((0, 1), (1, 0), (1, 1)):
            _tile = _shown[_r * _s : (_r + 1) * _s, _c * _s : (_c + 1) * _s]
            _tile[:] = np.sign(_tile) * np.sqrt(np.abs(_tile) / max(np.abs(_tile).max(), 1e-9))
    tiles = mo.ui.anywidget(
        DetailTiles(
            n=128,
            levels=3,
            tiles=base64.b64encode((128 + 127 * _shown).astype(np.uint8).tobytes()).decode(),
        )
    )
    keep = mo.ui.slider(
        steps=[0.5, 1, 2, 5, 10, 20, 50, 100],
        value=5,
        label="keep the largest numbers (%)",
        show_value=True,
    )
    return cover, cover_tiles, keep, tiles


@app.cell(hide_code=True)
def _(cover, cover_tiles, keep, tiles):
    _left = switch_off(cover_tiles, tiles.value["off"])
    _count = max(1, round(keep.value / 100 * _left.size))
    _order = np.argsort(-np.abs(_left), axis=None)
    _kept = np.zeros_like(_left)
    _kept.flat[_order[:_count]] = _left.flat[_order[:_count]]
    _rebuilt = join_picture(_kept, 3)
    _deleted = ((cover_tiles - _kept) ** 2).sum()
    _error = ((cover - _rebuilt) ** 2).sum()
    mo.vstack(
        [
            keep,
            mo.hstack(
                [
                    mo.vstack([mo.md("**Split by size and direction**"), tiles]),
                    mo.vstack(
                        [mo.md("**Rebuilt from what is left**"), picture_html(_rebuilt, "rebuilt")]
                    ),
                ],
                widths="equal",
            ),
            mo.md(
                f"Kept {np.count_nonzero(_kept):,} of {_kept.size:,} numbers. Squares deleted: "
                f"**{_deleted:.2f}**. Squared error in the picture: **{_error:.2f}**."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Why are those two numbers equal?** It means dropping the smallest numbers is the "
                "best you can do. JPEG 2000 stores pictures this way, with smoother stencils."
            ),
            mo.ui.anywidget(
                FormulaAnimation(
                    steps=[
                        {
                            "tex": r"m = \tfrac{a+b}{\sqrt2}, \qquad d = \tfrac{a-b}{\sqrt2}",
                            "note": "two neighbours a, b become a scaled average and a difference",
                        },
                        {
                            "tex": r"m^2 + d^2 = \tfrac{(a^2 + 2ab + b^2) + (a^2 - 2ab + b^2)}{2}"
                            r" = a^2 + b^2",
                            "note": "the sum of squares survives the split",
                        },
                        {
                            "tex": r"a = \tfrac{m+d}{\sqrt2}, \qquad b = \tfrac{m-d}{\sqrt2}",
                            "note": "and the split can be undone, by the same recipe",
                        },
                        {
                            "tex": r"\text{error}^2 = \text{sum of squares of what you delete}"
                            r"\quad\blacksquare",
                            "note": "the error is itself a picture whose tiles are the deleted numbers",
                        },
                    ],
                    height=230,
                    spotlight=False,
                )
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. One tool, four kinds of data

    Same stencil, same map. Edits you made above (notes, text, word) show up here. **Shuffle** to see
    what every pattern has in common: it lives in the *order*.
    """)
    return


@app.cell(hide_code=True)
def _():
    source = mo.ui.radio(
        ["Music", "Text", "Sensor (Ann)", "Picture (one row)"], value="Music", inline=True
    )
    final_cycles = mo.ui.slider(
        1, 10, 1, value=2, label="wiggles in the stencil", show_value=True, debounce=True
    )
    final_shuffle = mo.ui.switch(label="shuffle")
    return final_cycles, final_shuffle, source


@app.cell(hide_code=True)
def _(
    cover,
    dance,
    dance_periods,
    final_cycles,
    final_shuffle,
    sound,
    sound_periods,
    source,
    text_data,
    text_periods,
):
    _data, _periods, _end, _unit, _where, _meaning = {
        "Music": (sound, sound_periods * 2000, len(sound) / 2000, "s", "time (s)", "pitch"),
        "Text": (
            text_data,
            text_periods,
            len(text_data) - 1,
            "words in",
            "position (words)",
            "gap between repeats",
        ),
        "Sensor (Ann)": (dance["Ann"], dance_periods * 4, 119.75, "s", "time (s)", "rhythm"),
        "Picture (one row)": (
            cover[96],
            np.geomspace(3, 40, 48),
            127,
            "pixels in",
            "position (pixels)",
            "width of a detail",
        ),
    }[source.value]
    _cell = _end / max(len(_data) - 1, 1)
    _real = np.abs(wavelet_map(_data, _periods, final_cycles.value))
    _seen = _data
    if final_shuffle.value:
        _seen = np.random.default_rng(3).permutation(_data)
    _map = np.abs(wavelet_map(_seen, _periods, final_cycles.value))
    _spots = np.linspace(0, len(_seen) - 1, min(800, len(_seen))).astype(int)
    _span = _periods * _cell
    _digits = 4 if source.value == "Music" else 1
    mo.vstack(
        [
            mo.hstack([source, final_cycles, final_shuffle], justify="start", gap=2, wrap=True),
            mo.ui.anywidget(
                MapView(
                    **pack(_map, top=float(max(_real.max(), _map.max()))),
                    title=f"Size here means: {_meaning}",
                    trace=np.round(_seen[_spots], 3).tolist(),
                    x1=float(_end),
                    x_unit=_unit,
                    x_label=_where,
                    p0=float(_span[0]),
                    p1=float(_span[-1]),
                    p_unit=_unit.removesuffix(" in"),
                    invert=source.value == "Music",
                    x_ticks=[[k / 4, f"{k / 4 * _end:.{1 if _end < 20 else 0}f}"] for k in range(5)],
                    y_ticks=[
                        [k / 4, f"{1 / v:.0f}/s" if _digits == 4 else f"{v:.0f}"]
                        for k, v in enumerate(np.geomspace(_span[0], _span[-1], 5))
                    ],
                )
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    _source = inspect.getsource(stencil) + "\n\n" + inspect.getsource(wavelet_map)
    _source = "\n".join(
        line for line in _source.splitlines() if not line.startswith("@app.function")
    )
    mo.accordion(
        {
            "The code that drew every map above": mo.md(
                "```python\nimport numpy as np\nfrom scipy.signal import fftconvolve\n\n\n"
                + _source
                + "\n```"
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. Your turn

    What does *size* mean in each map? Then write the smallest wavelet transform yourself.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            "You see a dark band at one height in the map. What have you found?",
            ["Music", "Text", "Two sensors, in step", "Picture"],
            [
                "details of one width",
                "a held note",
                "a rhythm two people share",
                "a word that returns at regular gaps",
            ],
            {0: 1, 1: 3, 2: 2, 3: 0},
        )
    )
    return


@app.function(hide_code=True)
def run_reader_code(code, calls, limit=5000):
    """Run the reader's code with a step limit, so an endless loop can't freeze the page."""
    scope, steps = {"math": __import__("math")}, 0

    def tracer(frame, event, arg):
        nonlocal steps
        if frame.f_code.co_filename != "<yours>":
            return None
        steps += event == "line"
        if steps > limit:
            raise RuntimeError("stopped: endless loop?")
        return tracer

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        exec(compile(code, "<yours>", "exec"), scope)  # noqa: S102
        return [eval(call, scope) for call in calls]
    finally:
        sys.settrace(previous)


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent('''
        def split(values):
            """[a, b, c, d, ...] -> averages (a+b)/√2, ... and differences (a-b)/√2, ..."""
            averages, differences = [], []
            for i in range(0, len(values), 2):
                a, b = values[i], values[i + 1]
                averages.append(0)  # fix me
                differences.append(0)  # fix me
            return averages, differences
        ''').strip(),
        language="python",
        debounce=True,
    )
    mo.vstack([editor])
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    try:
        _flat, _step, _none = run_reader_code(
            editor.value, ["split([3, 3, 3, 3])", "split([5, 1])", "split([])"]
        )
        _r = 2**0.5
        _checks = [
            ("flat data has no differences", np.allclose(_flat[1], [0, 0])),
            ("flat data keeps its average", np.allclose(_flat[0], [3 * _r, 3 * _r])),
            ("[5, 1] gives 6/√2 and 4/√2", np.allclose([*_step[0], *_step[1]], [6 / _r, 4 / _r])),
            ("an empty list works", list(map(list, _none)) == [[], []]),
        ]
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        _checks = [(f"{type(error).__name__}: {error}", False)]
    _passed = all(ok for _, ok in _checks)
    mo.callout(
        mo.md(
            "\n".join(f"- {'**passed**' if ok else 'to do'}: {name}" for name, ok in _checks)
            + ("\n\nThat is the Haar wavelet transform, from 1910." if _passed else "")
        ),
        kind="success" if _passed else "info",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Go further:** [A Practical Guide to Wavelet Analysis](https://doi.org/10.1175/1520-0477(1998)079%3C0061:APGTWA%3E2.0.CO;2)
    (Torrence & Compo, 1998) for maps and chance,
    [cross-wavelet coherence](https://doi.org/10.5194/npg-11-561-2004) (Grinsted et al., 2004) for
    pairs of series.
    """)
    return


if __name__ == "__main__":
    app.run()
