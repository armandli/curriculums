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
# title = "Mixed precision training"
# summary = "Train a small network in 32, 16, 8 or 4 bits, break it, and see which trick repairs it."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Mixed precision training")

with app.setup:
    import math
    import sys
    from itertools import pairwise
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = kept well, orange = kept roughly, red = lost,
    # green = exact (or wide enough to count as exact), violet = a scale, grey = background.
    GREY, BLUE, ORANGE, VIOLET, GREEN, RED = (
        "#8a8f98", "#257de0", "#e8650a", "#8b5cf6", "#0f9d76", "#e5383b",
    )  # fmt: skip

    # Name: exponent bits, fraction bits, smallest full-precision power of 2, largest number.
    FORMATS = {
        "FP32": (8, 23, -126, 3.4028234663852886e38),
        "TF32": (8, 10, -126, 3.401162134214653e38),
        "BF16": (8, 7, -126, 3.3895313892515355e38),
        "FP16": (5, 10, -14, 65504.0),
        "E5M2": (5, 2, -14, 57344.0),
        "E4M3": (4, 3, -6, 448.0),
        "FP4": (2, 1, 0, 6.0),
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
    const C = { grey: "#8a8f98", good: "#257de0", rough: "#e8650a", scale: "#8b5cf6", exact: "#0f9d76", bad: "#e5383b" };
    // exponent bits, fraction bits, smallest full-precision power of 2, largest number
    const F = { FP32: [8, 23, -126, 3.4028234663852886e38], TF32: [8, 10, -126, 3.401162134214653e38], BF16: [8, 7, -126, 3.3895313892515355e38],
      FP16: [5, 10, -14, 65504], E5M2: [5, 2, -14, 57344], E4M3: [4, 3, -6, 448], FP4: [2, 1, 0, 6] };
    const tickAt = (a, f) => { let e = Math.floor(Math.log2(a)); if (2 ** (e + 1) <= a) e++; return 2 ** (Math.max(e, F[f][2]) - F[f][1]); };
    const even = v => { const r = Math.round(v); return Math.abs(v % 1) === .5 && r % 2 ? r - 1 : r; };
    const fit = (x, f) => { const a = Math.abs(x); if (!a) return 0; const t = tickAt(a, f), q = even(a / t) * t;
      return Math.sign(x) * (q > F[f][3] ? Infinity : q); };
    const nice = v => { const a = Math.abs(v); return v === 0 ? "0" : !isFinite(v) ? "∞" : a >= 1e6 || a < 1e-3 ? v.toExponential(3) : String(+v.toPrecision(7)); };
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


@app.function(hide_code=True)
def fit(x, fmt, noise=None, saturate=False):
    """Round to the nearest number a format has (or at random between the two neighbours)."""
    _, m, low, top = FORMATS[fmt]
    x = np.asarray(x)
    x = x if x.dtype == "f4" else x.astype(float)
    tick = np.ldexp(x.dtype.type(1), np.maximum(np.frexp(x)[1] - 1, low) - m)
    y = (np.rint(x / tick) if noise is None else np.floor(x / tick + noise)) * tick
    if saturate:
        return np.clip(y, -top, top)
    return np.where(np.abs(y) > top, np.copysign(np.inf, x), y)


@app.function(hide_code=True)
def fit_blocks(x, fmt, group="tensor", noise=None, power2=False):
    """Give each group of numbers its own scale, so that its largest value just fits."""
    r, c = x.shape
    h, w = {"tensor": (r, c), "row": (1, c)}.get(group) or group
    size = np.abs(x)
    if r % h or c % w:
        size = np.pad(size, ((0, -r % h), (0, -c % w)))
    big = size.reshape(-(-r // h), h, -(-c // w), w).max(axis=(1, 3))
    s = np.where(big > 0, big, 1) / big.dtype.type(FORMATS[fmt][3])
    if power2:
        s = np.exp2(np.ceil(np.log2(s)))
    s = np.repeat(np.repeat(s, h, 0), w, 1)[:r, :c]
    return fit(x / s, fmt, noise, saturate=True) * s


@app.function(hide_code=True)
def hadamard(n):
    """The n by n spinning table (n a power of two)."""
    h = np.ones((1, 1))
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


@app.function(hide_code=True)
def picture(n=24):
    """A moon over hills: the picture the network learns. Values from 0 to 1."""
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    img = 0.12 + 0.18 * y
    moon = (np.hypot(x - 0.66, y - 0.3) < 0.2) & (np.hypot(x - 0.75, y - 0.25) > 0.17)
    img[moon] = 1.0
    img[y > 0.72 + 0.1 * np.sin(7 * x)] = 0.6
    img[y > 0.86 - 0.12 * np.sin(5 * x + 1)] = 0.0
    return img


@app.function(hide_code=True)
def features(n=24, width=32):
    """What the network sees of each pixel: waves of its position."""
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    p = np.c_[x.ravel(), y.ravel()] @ (np.random.default_rng(3).normal(size=(2, width // 2)) * 5)
    return np.c_[np.sin(p), np.cos(p)].astype("f4")


@app.function(hide_code=True)
def train(fmt="FP32", master=True, scaling=True, blocks=True, same=True, dice=False, spin=False, keep=False,
          switch=False, steps=240, lr=0.01, seed=0, record=()):  # fmt: skip
    """Teach a 4-layer network the picture. Only the numbers entering a multiplication are rounded to `fmt`."""
    g, luck = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    x0, goal = features(), picture().ravel()[:, None].astype("f4")
    sizes, batch = [32, 32, 32, 32, 1], 4096
    ws = [(g.normal(size=s) / math.sqrt(s[0])).astype("f4") for s in pairwise(sizes)]
    small, last = fmt in ("E4M3", "E5M2", "FP4"), len(ws) - 1
    turn = (hadamard(16) * g.choice([-1, 1], 16)).astype("f4")
    now, history, saved = fmt, [], {}

    def low(x, layer, group=(1, 16), random=False):
        f = "BF16" if keep and layer in (0, last) and small else now
        if f == "FP32":
            return x
        noise = luck.random(x.shape, "f4") if random else None
        if small and f == fmt:
            return fit_blocks(x, f, group if blocks else "tensor", noise)
        return fit(x, f, noise)

    def spun(x):
        return (x.reshape(len(x), -1, 16) @ turn).reshape(x.shape) if spin else x

    if not master:
        ws = [low(w, i, (16, 16)) for i, w in enumerate(ws)]
    m, v = [0 * w for w in ws], [0 * w for w in ws]
    big = 65536.0 if scaling and not small else 1.0
    for t in range(1, steps + 1):
        if switch and t > 0.8 * steps:
            now = "BF16"
        # Forward
        a, wide = [x0], small and now == fmt
        for i, w in enumerate(ws):
            z = low(a[i], i) @ low(w, i, (16, 16) if same else (16, 1))
            a.append(np.maximum(z, 0) if i < last else z)
        history.append(float(((a[-1] - goal) ** 2).mean()))
        # Backward: d is the gradient of one picture's pixels, so it carries 1 / (pixels x batch)
        d, grads = big * 2 * (a[-1] - goal) / (len(goal) * batch), [None] * len(ws)
        for i in range(last, -1, -1):
            if t in record:
                saved.setdefault(t, {})[i] = {"w": ws[i].copy(), "a": a[i], "d": d}
            q = low(d, i, random=dice)
            if wide:
                grads[i] = low(spun(a[i].T), i) @ low(spun(d.T), i, random=dice).T * (batch / big)
            else:
                grads[i] = low(a[i], i).T @ q * (batch / big)
            d = (q @ low(ws[i], i, (16, 16) if same else (1, 16)).T) * (a[i] > 0)
        # Adam, in FP32
        rate = lr * 0.5 * (1 + math.cos(math.pi * t / steps))
        for i in range(len(ws)):
            m[i] = 0.9 * m[i] + 0.1 * grads[i]
            v[i] = 0.99 * v[i] + 0.01 * grads[i] ** 2
            new = ws[i] - rate * (m[i] / (1 - 0.9**t)) / (np.sqrt(v[i] / (1 - 0.99**t)) + 1e-8)
            if t in record:
                saved[t][i]["new"] = new
            ws[i] = new if master else low(new, i, (16, 16))
    return {"loss": history, "image": a[-1].reshape(24, 24), "saved": saved}


@app.class_definition(hide_code=True)
class NumberRuler(anywidget.AnyWidget):
    """Drag one number along all formats at once, or flip its bits."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const bar = document.createElement("div"), say = document.createElement("div");
      bar.className = "bar"; say.className = "say";
      const svg = make("svg", { viewBox: "0 0 740 372", class: "mp-ruler" });
      root.append(bar, svg, say); el.append(root);
      const save = (k, v) => { model.set(k, v); model.save_changes(); };
      [["π", Math.PI], ["a weight, 0.72", .72], ["a gradient, 1e-9", 1e-9], ["1.001", 1.001], ["70,000", 70000]].forEach(([t, v]) => bar.append(button(t, () => save("x", v))));
      const tell = t => { say.textContent = t; };
      const lx = v => 60 + (v + 40) * 7.6, names = Object.keys(F), Y = i => 44 + i * 25;
      const art = make("g"); svg.append(art);
      const grip = make("circle", { r: 9, class: "handle", cy: 24, fill: C.exact, tabindex: 0, role: "slider", "aria-label": "the number" });
      svg.append(grip);
      const put = e => save("x", +(2 ** clamp(e, -39.5, 19.5)).toPrecision(4));
      follow(svg, grip, x => put((x - 60) / 7.6 - 40));
      arrows(grip, (a, b) => put(Math.log2(Math.abs(model.get("x"))) + (a + b) / 4));
      const draw = () => {
        const x = model.get("x"), f = model.get("fmt"), l = clamp(Math.log2(Math.abs(x)), -40, 20), out = [];
        const add = (tag, at, text) => { const n = make(tag, at, text); out.push(n); return n; };
        for (let p = -40; p <= 20; p += 10) {
          add("line", { x1: lx(p), x2: lx(p), y1: 36, y2: 214, stroke: C.grey, "stroke-opacity": .25 });
          add("text", { x: lx(p), y: 228, "text-anchor": "middle" }, p ? `2^${p}` : "1");
        }
        names.forEach((n, i) => {
          const [, m, low, top] = F[n], y = Y(i), end = Math.min(20, Math.log2(top)), from = Math.max(-40, low - m), mid = Math.max(-40, low), v = fit(x, n);
          const g = make("g", { "aria-label": `choose ${n}` }); press(g, () => save("fmt", n));
          g.append(make("rect", { x: 0, y: y - 11, width: 740, height: 23, rx: 5, fill: C.grey, "fill-opacity": n === f ? .18 : 0 }),
            make("text", { x: 6, y: y + 4, class: "big", style: "font-size:13px" }, n),
            make("rect", { x: lx(mid), y: y - 7, width: lx(end) - lx(mid), height: 14, rx: 3, fill: C.good, "fill-opacity": .32 }));
          if (mid > from) g.append(make("rect", { x: lx(from), y: y - 7, width: lx(mid) - lx(from), height: 14, rx: 3, fill: C.rough, "fill-opacity": .3 }));
          const off = isFinite(v) ? Math.abs(v - x) / Math.abs(x) : 1, dead = v === 0 || !isFinite(v);
          g.append(make("circle", { cx: dead ? lx(l) : lx(Math.log2(v)), cy: y, r: 5, fill: dead ? C.bad : off > .01 ? C.rough : C.good }),
            make("text", { x: 528, y: y + 4 }, v === 0 ? "0: lost" : !isFinite(v) ? "too large" : nice(v)),
            make("text", { x: 734, y: y + 4, "text-anchor": "end" }, dead ? "" : off < 1e-9 ? "exact" : off < 1e-5 ? "off < 0.001%" : `off ${(off * 100).toPrecision(2)}%`));
          out.push(g);
        });
        add("line", { x1: lx(l), x2: lx(l), y1: 24, y2: 214, stroke: C.exact, "stroke-width": 1.5, "stroke-dasharray": "4 3" });
        add("text", { x: lx(l) + (l > 5 ? -14 : 14), y: 28, "text-anchor": l > 5 ? "end" : "start", class: "big", style: "font-size:13px" }, nice(x));
        grip.setAttribute("cx", lx(l));
        // The bits of the chosen format.
        const [E, m, low, top] = F[f], a = Math.min(Number.isFinite(fit(x, f)) ? Math.abs(fit(x, f)) : top, top), t = a ? tickAt(a, f) : 2 ** (low - m);
        const e = Math.round(Math.log2(t)) + m, whole = Math.round(a / t), sub = whole < 2 ** m;
        const field = sub ? 0 : e - low + 1, frac = sub ? whole : whole - 2 ** m;
        const bits = [0, ...field.toString(2).padStart(E, "0"), ...frac.toString(2).padStart(m, "0")].map(Number);
        const w = Math.min(26, 560 / bits.length);
        add("text", { x: 6, y: 262, class: "big", style: "font-size:13px" }, `${f} bits`);
        bits.forEach((b, i) => {
          const color = i === 0 ? C.grey : i <= E ? C.scale : C.good, g = make("g", { "aria-label": `bit ${i}` });
          press(g, () => {
            if (i === 0) return tell("Flipping the sign bit only changes + to −.");
            const q = bits.slice(); q[i] = 1 - q[i];
            const ex = parseInt(q.slice(1, E + 1).join(""), 2), fr = parseInt(q.slice(E + 1).join(""), 2);
            const v = ex ? (1 + fr / 2 ** m) * 2 ** (ex + low - 1) : fr * 2 ** (low - m);
            if (v > top) return tell("That pattern is reserved: it means infinity or “not a number”.");
            if (v < 2 ** -39.9 || v > 2 ** 19.9) return tell("That number is off this picture.");
            save("x", v);
          });
          g.append(make("rect", { x: 92 + i * (w + 1), y: 246, width: w, height: 24, rx: 3, fill: color, "fill-opacity": b ? .75 : .13, stroke: color }),
            make("text", { x: 92 + i * (w + 1) + w / 2, y: 263, "text-anchor": "middle", style: `font-size:${w < 18 ? 10 : 12}px;${b ? "fill:#fff" : ""}` }, b));
          out.push(g);
        });
        add("text", { x: 92, y: 286 }, "sign"); add("text", { x: Math.max(126, 92 + (w + 1) + 8), y: 286, style: `fill:${C.scale}` }, "exponent: which power of 2");
        add("text", { x: Math.max(300, 92 + (E + 1) * (w + 1)), y: 286, style: `fill:${C.good}` }, "fraction: where in between");
        // Close-up: the neighbouring numbers this format has.
        const base = whole - 4 < 0 ? 0 : whole - 4, zx = k => 92 + (k - base) * 68;
        add("text", { x: 6, y: 330, class: "big", style: "font-size:13px" }, "Close-up");
        add("line", { x1: 92, x2: zx(base + 8), y1: 326, y2: 326, stroke: C.grey });
        for (let k = base; k <= base + 8; k++) {
          const v = k >= 2 ** (m + 1) ? null : k * t; if (v === null || v > top) continue;
          add("line", { x1: zx(k), x2: zx(k), y1: 316, y2: 336, stroke: k === whole ? C.good : C.grey, "stroke-width": k === whole ? 4 : 1.5 });
          if ((k - base) % 2 === 0) add("text", { x: zx(k), y: 352, "text-anchor": "middle" }, v && t / v < 1e-6 ? v.toPrecision(9) : nice(v));
        }
        const at = Math.abs(x) / t; if (at >= base && at <= base + 8) add("path", { d: `M${zx(at)} 314 l-6 -11 h12 z`, fill: C.exact });
        art.replaceChildren(...out);
        say.textContent = (fit(x, f) === 0 ? `${f} has nothing this small. The number becomes 0.` : !isFinite(fit(x, f)) ? `${f} ends at ${nice(top)}. The number becomes infinity, or is cut to the largest one.`
          : `Around here, ${f} has a number every ${nice(t)}. The green mark is the true value, the blue tick is what gets stored.`);
      };
      return listen(model, ["x", "fmt"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    x = traitlets.Float(math.pi).tag(sync=True)
    fmt = traitlets.Unicode("E4M3").tag(sync=True)


@app.class_definition(hide_code=True)
class StepLanes(anywidget.AnyWidget):
    """Add the same small step again and again, in four ways."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const bar = document.createElement("div"), say = document.createElement("div");
      bar.className = "bar"; say.className = "say";
      const svg = make("svg", { viewBox: "0 0 740 262", class: "mp-steps" });
      root.append(bar, svg, say); el.append(root);
      const zero = () => ({ n: 0, near: 0, dice: 0, kahan: 0, owed: 0, exact: 0 });
      const save = s => { model.set("state", s); model.save_changes(); };
      const step = times => {
        const s = { ...model.get("state") }, u = model.get("size");
        for (let i = 0; i < times && s.exact + u <= 12.0001; i++) {
          s.n++; s.exact += u;
          s.near = even(s.near + u);
          s.dice = Math.floor(s.dice + u + Math.random());
          const y = u + s.owed, t = even(s.kahan + y); s.owed = y - (t - s.kahan); s.kahan = t;
        }
        save(s);
      };
      const one = button("1 step", () => step(1)), ten = button("10 steps", () => step(10));
      bar.append(one, ten, button("Start again", () => save(zero())));
      const slide = document.createElement("input"), tag = document.createElement("label");
      Object.assign(slide, { type: "range", min: .05, max: 1, step: .05 }); slide.setAttribute("aria-label", "size of one step");
      slide.addEventListener("input", () => { model.set("size", +slide.value); model.set("state", zero()); model.save_changes(); });
      tag.append(slide); bar.append(tag); const lab = document.createElement("span"); bar.append(lab);
      const rows = [["near", "Round to nearest", "one narrow number"], ["dice", "Round at random", "one narrow number"], ["kahan", "Carry the remainder", "two narrow numbers"], ["exact", "FP32 master copy", "one wide, one narrow"]];
      const X = v => 190 + v * 43;
      const draw = () => {
        const s = model.get("state"), u = model.get("size"), out = [];
        slide.value = u; lab.textContent = `one step = ${u.toFixed(2)} ticks`;
        one.disabled = ten.disabled = s.exact + u > 12.0001;
        rows.forEach(([k, name, cost], i) => {
          const y = 34 + i * 62;
          out.push(make("text", { x: 4, y: y - 2, class: "big", style: "font-size:13px" }, name), make("text", { x: 4, y: y + 15 }, cost),
            make("line", { x1: X(0), x2: X(12), y1: y, y2: y, stroke: C.grey }));
          for (let t = 0; t <= 12; t++) out.push(make("line", { x1: X(t), x2: X(t), y1: y - 9, y2: y + 9, stroke: C.grey }));
          const p = Math.min(12.4, k === "exact" ? even(s.exact) : s[k]), gap = Math.abs(p - s.exact);
          out.push(make("path", { d: `M${X(s.exact)} ${y - 9} l-6 -11 h12 z`, fill: C.exact }));
          if (k === "kahan" && Math.abs(s.owed) > 1e-9) out.push(make("line", { x1: X(p), x2: X(p + s.owed), y1: y + 15, y2: y + 15, stroke: C.exact, "stroke-width": 4 }));
          out.push(make("circle", { cx: X(p), cy: y, r: 8, fill: gap <= .5001 ? C.good : gap <= 2 ? C.rough : C.bad }));
        });
        svg.replaceChildren(...out);
        say.textContent = s.n === 0 ? "Ticks are the numbers the narrow format has. Green marks where the weight should be, the dot is what is stored."
          : `After ${s.n} steps the weight should have moved ${s.exact.toFixed(2)} ticks. Nearest: ${s.near}. Random: ${s.dice}. With remainder: ${s.kahan}, ${Math.abs(s.owed) < .005 ? "owing nothing" : s.owed > 0 ? `still owing ${s.owed.toFixed(2)}` : `${(-s.owed).toFixed(2)} ahead`}. Master copy: rounds only the copy it hands out, to ${even(s.exact)}.`;
      };
      return listen(model, ["state", "size"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    size = traitlets.Float(0.3).tag(sync=True)
    state = traitlets.Dict({"n": 0, "near": 0, "dice": 0, "kahan": 0, "owed": 0, "exact": 0}).tag(sync=True)


@app.class_definition(hide_code=True)
class GradientHump(anywidget.AnyWidget):
    """Drag the histogram of real gradients into the range of a format."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const bar = document.createElement("div"), say = document.createElement("div");
      bar.className = "bar"; say.className = "say";
      const svg = make("svg", { viewBox: "0 0 740 270", class: "mp-hump" });
      root.append(bar, svg, say); el.append(root);
      const save = (k, v) => { model.set(k, v); model.save_changes(); };
      const picks = ["FP16", "BF16", "E5M2", "E4M3"].map(n => { const b = button(n, () => save("fmt", n)); bar.append(b); return [n, b]; });
      const first = model.get("first"), bins = model.get("bins"), X = v => 20 + (v + 50) * 9.6, big = Math.max(...bins);
      const mid = first + bins.reduce((s, b, i) => s + b * (i + .5), 0) / bins.reduce((s, b) => s + b, 0);
      const art = make("g"); svg.append(art);
      const grip = make("circle", { r: 9, cy: 232, class: "handle", fill: C.scale, tabindex: 0, role: "slider", "aria-label": "loss scale" });
      svg.append(grip);
      const put = k => save("shift", Math.round(clamp(k, 0, 45)));
      follow(svg, grip, x => put((x - 20) / 9.6 - 50 - mid));
      arrows(grip, (a, b) => put(model.get("shift") + a + b));
      const draw = () => {
        const f = model.get("fmt"), k = model.get("shift"), [, m, low, top] = F[f], hi = Math.log2(top), out = [], sum = { lost: 0, rough: 0, good: 0, over: 0 };
        picks.forEach(([n, b]) => b.setAttribute("aria-pressed", n === f));
        const L = Math.max(-50, low - m), R = Math.min(25, hi);
        out.push(make("rect", { x: X(L), y: 34, width: X(R) - X(L), height: 172, fill: C.grey, "fill-opacity": .1, stroke: C.grey }),
          make("text", { x: (X(L) + X(R)) / 2, y: 26, "text-anchor": "middle", class: "big", style: "font-size:13px" }, `what ${f} can hold${low < -50 ? " (and far beyond)" : ""}`));
        bins.forEach((b, i) => {
          const e = first + i + k, kind = e + 1 > hi + .001 ? "over" : e < low - m - 1 ? "lost" : e < low ? "rough" : "good", h = 160 * b / big; sum[kind] += b;
          if (e > 24.5) return;
          out.push(make("rect", { x: X(e) + .8, y: 206 - h, width: 8, height: h, rx: 1.5, fill: { over: C.bad, lost: C.bad, rough: C.rough, good: C.good }[kind], "fill-opacity": .85 }));
        });
        out.push(make("line", { x1: 20, x2: 740, y1: 206, y2: 206, stroke: C.grey }));
        for (let p = -50; p <= 20; p += 10) out.push(make("text", { x: X(p), y: 222, "text-anchor": "middle" }, p ? `2^${p}` : "1"));
        const at = X(mid + k); grip.setAttribute("cx", at);
        out.push(make("text", { x: at + (at > 560 ? -16 : 16), y: 256, "text-anchor": at > 560 ? "end" : "start", class: "big", style: `font-size:13px;fill:${C.scale}` }, k === 0 ? "loss × 1" : `loss × 2^${k}${k < 31 ? ` = ${(2 ** k).toLocaleString("en-US")}` : ""}`));
        art.replaceChildren(...out);
        const all = sum.lost + sum.rough + sum.good + sum.over, pc = v => `${(100 * v / all).toFixed(v && v / all < .01 ? 1 : 0)}%`.replace(/^0\.0%/, "under 0.1%");
        say.textContent = `${pc(sum.good)} kept well, ${pc(sum.rough)} kept roughly, ${pc(sum.lost)} rounded to 0, ${pc(sum.over)} too large. ` + (sum.over ? "One infinity is enough to ruin the whole step." : sum.lost / all > .3 ? "Drag the violet handle to the right." : sum.lost + sum.rough === 0 ? "Everything fits." : "");
      };
      return listen(model, ["fmt", "shift"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    fmt = traitlets.Unicode("FP16").tag(sync=True)
    shift = traitlets.Int(0).tag(sync=True)
    first = traitlets.Int().tag(sync=True)
    bins = traitlets.List().tag(sync=True)


@app.class_definition(hide_code=True)
class ScaleGrid(anywidget.AnyWidget):
    """Numbers inside the network, one planted outlier, and a choice of who shares a scale."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const bar = document.createElement("div"), bar2 = document.createElement("div"), say = document.createElement("div");
      bar.className = bar2.className = "bar"; say.className = "say";
      const svg = make("svg", { viewBox: "0 0 740 262", class: "mp-grid" });
      root.append(bar, bar2, svg, say); el.append(root);
      const save = (k, v) => { model.set(k, v); model.save_changes(); };
      const shapes = { "one scale": [16, 32], "one per row": [1, 32], "blocks of 16": [1, 16], "squares of 16 × 16": [16, 16] };
      const fs = ["E4M3", "FP4"].map(n => { const b = button(n, () => save("fmt", n)); bar.append(b); return [n, b]; });
      const gs = Object.keys(shapes).map(n => { const b = button(n, () => save("group", n)); bar.append(b); return [n, b]; });
      const slide = document.createElement("input"), lab = document.createElement("span");
      Object.assign(slide, { type: "range", min: 0, max: 22, step: 1 }); slide.setAttribute("aria-label", "size of the outlier");
      slide.addEventListener("input", () => save("boost", +slide.value)); bar2.append(slide, lab);
      const data = model.get("data"), U = 15.4, X = 4, Y = 6, typical = Math.sqrt(data.flat().reduce((s, v) => s + v * v, 0) / 512);
      let focus = null;
      const draw = () => {
        const f = model.get("fmt"), group = model.get("group"), [h, w] = shapes[group], [or, oc] = model.get("spot"), boost = 2 ** model.get("boost"), top = F[f][3];
        fs.forEach(([n, b]) => b.setAttribute("aria-pressed", n === f)); gs.forEach(([n, b]) => b.setAttribute("aria-pressed", n === group));
        slide.value = model.get("boost"); lab.textContent = `outlier: ${boost.toLocaleString("en-US")} × a typical number (click a cell to move it)`;
        const v = data.map((row, r) => row.map((x, c) => r === or && c === oc ? typical * boost : x)), out = [], tally = { good: 0, rough: 0, bad: 0 }; let err = 0;
        for (let r0 = 0; r0 < 16; r0 += h) for (let c0 = 0; c0 < 32; c0 += w) {
          let s = 0; for (let r = r0; r < r0 + h; r++) for (let c = c0; c < c0 + w; c++) s = Math.max(s, Math.abs(v[r][c])); s /= top;
          for (let r = r0; r < r0 + h; r++) for (let c = c0; c < c0 + w; c++) {
            const q = fit(v[r][c] / s, f), got = (isFinite(q) ? q : Math.sign(q) * top) * s, off = Math.abs(got / v[r][c] - 1), kind = got === 0 ? "bad" : off > .1 ? "rough" : "good";
            tally[kind]++; err += off / 512;
            const cell = make("rect", { x: X + c * U + .7, y: Y + r * U + .7, width: U - 1.4, height: U - 1.4, rx: 2, fill: C[kind], "fill-opacity": kind === "bad" ? .8 : .25 + .6 * Math.min(1, Math.abs(got) / typical / 2), "aria-label": `row ${r + 1}, column ${c + 1}`,
              stroke: r === or && c === oc ? "currentColor" : "none", "stroke-width": 2 });
            press(cell, () => save("spot", [r, c]));
            cell.addEventListener("pointerenter", () => { focus = `Here ${nice(+v[r][c].toPrecision(3))} becomes ${nice(+got.toPrecision(3))}.`; say.textContent = focus; });
            out.push(cell);
          }
          out.push(make("rect", { x: X + c0 * U, y: Y + r0 * U, width: w * U, height: h * U, rx: 3, fill: "none", stroke: C.scale, "stroke-width": 1.4, "pointer-events": "none" }));
        }
        const T = 520, n = 512 / h / w;
        [["good", "kept within 10%"], ["rough", "off by more"], ["bad", "rounded to 0"]].forEach(([k, t], i) => out.push(make("rect", { x: T, y: 14 + i * 44, width: 200 * tally[k] / 512, height: 14, rx: 3, fill: C[k] }), make("text", { x: T, y: 43 + i * 44 }, `${tally[k]} ${t}`)));
        out.push(make("text", { x: T, y: 166, class: "big", style: "font-size:13px" }, `average error ${(100 * err).toFixed(1)}%`),
          make("text", { x: T, y: 192, style: `fill:${C.scale}` }, `${n} scale${n > 1 ? "s" : ""}: +${(n * 8 / 512).toFixed(n < 16 ? 2 : 1)} bits per number`));
        svg.replaceChildren(...out);
        say.textContent = tally.bad > 100 ? "One large number sets the scale for everyone in its group. The small ones round to 0." : "Violet boxes share a scale: their largest number becomes the format's largest. Point at a cell to read it.";
      };
      return listen(model, ["fmt", "group", "boost", "spot"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    data = traitlets.List().tag(sync=True)
    fmt = traitlets.Unicode("FP4").tag(sync=True)
    group = traitlets.Unicode("one scale").tag(sync=True)
    boost = traitlets.Int(6).tag(sync=True)
    spot = traitlets.List([6, 9]).tag(sync=True)


@app.class_definition(hide_code=True)
class RecipeBoard(anywidget.AnyWidget):
    """Give every tensor of a training step its own format."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const bar = document.createElement("div"), say = document.createElement("div");
      bar.className = "bar"; say.className = "say";
      const svg = make("svg", { viewBox: "0 0 740 268", class: "mp-board" });
      root.append(bar, svg, say); el.append(root);
      const save = (k, v) => { model.set(k, v); model.save_changes(); };
      const presets = model.get("presets"), order = ["FP32", "BF16", "FP16", "FP8", "FP4"], bits = { FP32: 32, BF16: 16, FP16: 16, FP8: 8, FP4: 4 };
      const tops = Object.keys(presets).map(n => { const b = button(n, () => save("plan", { ...presets[n] })); bar.append(b); return [n, b]; });
      const nodes = { act: ["inputs of layers", 0, 0], copy: ["weights, as multiplied", 1, 0], norm: ["softmax, norms, loss", 2, 0], ends: ["last layers", 3, 0],
        back: ["gradients going back", 0, 1], grad: ["weight gradients", 1, 1], master: ["stored weights", 0, 2], m: ["Adam: average m", 1, 2], v: ["Adam: squares v", 2, 2] };
      const draw = () => {
        const plan = model.get("plan"), bad = model.get("bad"), out = [];
        tops.forEach(([n, b]) => b.setAttribute("aria-pressed", Object.keys(nodes).every(k => presets[n][k] === plan[k])));
        ["Forward", "Backward", "Update"].forEach((t, i) => out.push(make("text", { x: 2, y: 50 + i * 88, class: "big", style: "font-size:13px" }, t)));
        Object.entries(nodes).forEach(([k, [name, c, r]]) => {
          const x = 82 + c * 165, y = 10 + r * 88, f = plan[k], g = make("g", { "aria-label": `${name}: ${f}` }), warn = bad.includes(k);
          press(g, () => save("plan", { ...plan, [k]: order[(order.indexOf(f) + 1) % order.length] }));
          g.append(make("rect", { x, y, width: 155, height: 72, rx: 8, class: "box", stroke: warn ? C.bad : C.grey, "stroke-width": warn ? 3 : 1.2 }),
            make("text", { x: x + 10, y: y + 20 }, name), make("text", { x: x + 10, y: y + 45, class: "big" }, f),
            make("rect", { x: x + 10, y: y + 54, width: 135, height: 8, rx: 3, fill: C.grey, "fill-opacity": .15 }),
            make("rect", { x: x + 10, y: y + 54, width: 135 * bits[f] / 32, height: 8, rx: 3, fill: C.good }));
          if (warn) g.append(make("text", { x: x + 143, y: y + 22, "text-anchor": "end", style: `fill:${C.bad};font-weight:700;font-size:15px` }, "!"));
          out.push(g);
        });
        svg.replaceChildren(...out);
        say.textContent = "Click a box to change its format. A red frame means: this needs a repair, listed below.";
      };
      return listen(model, ["plan", "bad"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    presets = traitlets.Dict().tag(sync=True)
    plan = traitlets.Dict().tag(sync=True)
    bad = traitlets.List([]).tag(sync=True)


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def drawing(width, height, body):
    """An SVG picture that follows the page's text colour."""
    return mo.Html(
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;max-width:{width}px;display:block;'
        f'font:12px system-ui,sans-serif" fill="currentColor">{body}</svg>'
    )


@app.function(hide_code=True)
def block(x, y, w, h, color, text="", strong=0.75):
    """A rounded box with a centred label."""
    ink = "#fff" if strong > 0.6 else "currentColor"
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0.5):.1f}" height="{h}" rx="4" fill="{color}" '
        f'fill-opacity="{strong}" stroke="{color}"/>'
        f'<text x="{x + w / 2:.1f}" y="{y + h / 2 + 4:.1f}" text-anchor="middle" fill="{ink}">{text}</text>'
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
def shades(img, size=132):
    """A small grey picture as SVG."""
    n = len(img)
    step = size / n
    cells = "".join(
        f'<rect x="{c * step:.1f}" y="{r * step:.1f}" width="{step + 0.3:.1f}" height="{step + 0.3:.1f}" '
        f'fill="rgb({v},{v},{v})"/>'
        for r, row in enumerate((np.nan_to_num(img).clip(0, 1) * 255).astype(int).tolist())
        for c, v in enumerate(row)
    )
    return f'<svg viewBox="0 0 {size} {size}" width="{size}" height="{size}">{cells}</svg>'


@app.function(hide_code=True)

def check_recipe(plan):
    """Rules of thumb: which format needs which trick. Returns (tensor, level, text)."""
    out = []
    say = lambda key, level, text: out.append((key, level, text))
    narrow = ("FP8", "FP4")
    if plan["master"] != "FP32":
        say("master", "bad", f"Weights stored in {plan['master']} lose small steps. Store FP32, or carry the remainder (section 2).")
    elif any(plan[k] != "FP32" for k in ("act", "copy", "back")):
        say("master", "ok", "FP32 master weights (section 2)")
    if plan["norm"] not in ("FP32", "BF16"):
        say("norm", "bad", f"Exponentials and long sums don't fit into {plan['norm']}. Use FP32 (section 3).")
    if plan["ends"] == "FP4":
        say("ends", "bad", "The last layers in FP4 made NVIDIA's training diverge. Keep them in BF16 or FP8 (section 4).")
    if "FP16" in (plan["back"], plan["grad"]):
        say("back", "ok", "dynamic loss scaling for FP16 gradients (section 3)")
    if plan["grad"] in narrow:
        say("grad", "bad", f"These gradients are sums over the whole batch and feed the step. {plan['grad']} is too rough; use FP32 or BF16.")
    if any(plan[k] in narrow for k in ("act", "copy", "back")):
        say("act", "ok", "block scales for FP8 and FP4 (section 4)")
    if plan["back"] == "FP4":
        say("back", "ok", "random rounding of FP4 gradients, and spinning for the weight gradients (section 4)")
    if plan["v"] == "FP16":
        say("v", "bad", "Squares of gradients below 0.00017 become 0 in FP16, and so does ε = 1e-8. Use FP32 or BF16.")
    if plan["v"] == "FP8":
        say("v", "ok", "8-bit squares: blocks of 2,048 and ticks dense near zero; embeddings stay FP32")
    if plan["m"] == "FP8":
        say("m", "ok", "8-bit averages with their own scales")
    for key in ("m", "v"):
        if plan[key] == "FP4":
            say(key, "bad", "Nobody has shown Adam's averages in 4 bits to work at scale. Use at least 8.")
    return out


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Mixed precision training

    Shorter numbers make training several times faster and lighter, but some of them can no longer hold what
    training needs. **Mixed precision** gives every number in a training step the shortest format it survives.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. A format<br/>is a ruler"] -->|"a step can be<br/>smaller than a tick"| B["2. Keep the<br/>small steps"]
        B -->|"a gradient can be<br/>below the first tick"| C["3. Slide<br/>the window"]
        C -->|"with 8 bits, one<br/>window is too short"| D["4. Many small<br/>windows"]
        D -->|"not every number<br/>needs the same"| E["5. The right format<br/>for each"]
    """)
    return


@app.cell(hide_code=True)
def _():
    exact = train(record=(20, 120, 220))
    return (exact,)


@app.cell(hide_code=True)
def _(exact):
    _loss = exact["loss"][-1]
    mo.hstack(
        [
            mo.Html(shades(picture())),
            mo.Html(shades(exact["image"])),
            mo.md(f"""
            **The running example.** Left: the goal, 24 × 24 pixels. Right: what a network with 4 layers and about 3,100 weights
            just learned on this page, in 32-bit numbers (error {_loss:.4f}). Position goes in, brightness comes out.

            Every section uses *its* weights and gradients. At the end you train it in 16, 8 and 4 bits.
            """).style(max_width="430px"),
        ],
        justify="start",
        align="center",
        gap=1.5,
    )
    return


@app.cell(hide_code=True)
def _():
    slope_at = mo.ui.slider(-2, 2, 0.1, value=1.5, label="weight", show_value=True)
    return (slope_at,)


@app.cell(hide_code=True)
def _(slope_at):
    _px = lambda v: 160 + 70 * v
    _py = lambda v: 100 - 22 * v
    _curve = " ".join(f"{_px(v / 20):.1f},{_py((v / 20) ** 2):.1f}" for v in range(-42, 43))
    _w = slope_at.value
    _next = _w - 0.3 * 2 * _w
    _svg = drawing(
        340,
        120,
        f'<polyline points="{_curve}" fill="none" stroke="{GREY}" stroke-width="2"/>'
        f'<circle cx="{_px(_w):.1f}" cy="{_py(_w * _w):.1f}" r="6" fill="{BLUE}"/>'
        f'<circle cx="{_px(_next):.1f}" cy="{_py(_next**2):.1f}" r="6" fill="none" stroke="{BLUE}" stroke-width="2"/>'
        f'<text x="6" y="16">gradient {2 * _w:+.1f}, step {-0.6 * _w:+.2f}</text>',
    )
    mo.accordion(
        {
            "Optional refresher: training, gradients and steps": mo.vstack(
                [
                    mo.md(
                        "Training lowers an error, the **loss**. The **gradient** of a weight says how fast the loss changes "
                        "when the weight moves. Each step moves the weight a little against it: *step = −rate × gradient*. "
                        "The solid dot is now, the hollow one is after one step."
                    ),
                    slope_at,
                    _svg,
                ]
            ),
            "Optional refresher: layers, forward and backward": mo.md(r"""
            A layer multiplies its **inputs** (a table $A$) by its **weights** (a table $W$), then bends the result. The
            **forward** pass runs through all layers to the loss. The **backward** pass returns through them with the
            chain rule, carrying $dA$, the gradient of the loss for each number in $A$. One layer needs three multiplications:

            | Pass | Computes | NVIDIA calls it |
            | :--- | :--- | :--- |
            | forward | $AW$ | Fprop |
            | backward | $dA = D\,W^\top$, where $D$ is the gradient of the output | Dgrad |
            | backward | $dW = A^\top D$, for the step | Wgrad |
            """),
            "Optional refresher: powers of 2 and scientific notation": mo.md(r"""
            $6{,}400 = 6.4 \times 10^3$: a few digits, and a power that says where the point goes. Computers do the same in base 2:
            $6 = 1.5 \times 2^2$. Negative powers are small: $2^{-10} \approx 0.001$, $2^{-20} \approx 0.000001$.
            Multiplying by $2^k$ changes only the power, never the digits.
            """),
            "Optional refresher: Adam, the usual optimizer": mo.md(r"""
            Adam keeps two running averages per weight: $m$ of the gradient and $v$ of its **square**. The step is
            $-\text{rate} \cdot m / (\sqrt v + \varepsilon)$: about one *rate* long, however large the gradients are.
            $\varepsilon$, often $10^{-8}$, prevents a division by zero.
            """),
            "Optional refresher: average and spread of a random number": mo.md(r"""
            The average of a coin that pays 1 with chance $p$ is $p$. Its **variance**, the average squared distance from
            that, is $p(1-p)$. Variances of independent coins add up, so after $n$ coins the typical distance grows
            like $\sqrt n$, much slower than $n$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. A number format is a ruler

    Bits are spent on two things: **exponent** bits make the ruler long, **fraction** bits put more ticks on it.
    **Drag the green handle** and watch the same number land on seven rulers; click a ruler, then flip its bits.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(NumberRuler()),
            mo.callout(
                mo.md(
                    "**Three ways to lose a number:** it is *too large* (infinity), *too small* (0), or *between two ticks* "
                    "(rounded). On the orange stretch the last ticks run out, so small numbers keep ever fewer digits."
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    _rows = "\n".join(
        f"| **{name}** | {1 + e + m} | {e} + {m} | {FORMATS[name][3]:.4g} | 2^{low - m} | {100 * 2.0 ** (-m - 1):.3g}% | {note} |"
        for name, e, m, low, note in [
            ("FP32", *FORMATS["FP32"][:3], "the safe choice"),
            ("TF32", *FORMATS["TF32"][:3], "only inside the multiplier; stored as FP32"),
            ("BF16", *FORMATS["BF16"][:3], "FP32's range, few digits"),
            ("FP16", *FORMATS["FP16"][:3], "more digits, short range"),
            ("E5M2", *FORMATS["E5M2"][:3], "FP8 for gradients"),
            ("E4M3", *FORMATS["E4M3"][:3], "FP8 for weights and inputs"),
            ("FP4", *FORMATS["FP4"][:3], "only 0, ½, 1, 1½, 2, 3, 4, 6 and their negatives"),
        ]
    )
    _why = (
        '<text x="0" y="16" font-weight="700">numbers multiplied per second (BF16 = 1)</text>'
        + "".join(
            f'<text x="0" y="{44 + 30 * i}">{n}</text>' + block(60, 28 + 30 * i, 85 * v, 22, BLUE, f"{v}×", 0.75)
            for i, (n, v) in enumerate([("BF16", 1), ("FP8", 2), ("FP4", 4)])
        )
        + '<text x="0" y="146" font-weight="700">memory for a billion numbers</text>'
        + "".join(
            f'<text x="0" y="{174 + 30 * i}">{n}</text>' + block(60, 158 + 30 * i, 85 * v, 22, GREY, f"{v} GB", 0.3)
            for i, (n, v) in enumerate([("FP32", 4), ("BF16", 2), ("FP8", 1), ("FP4", 0.5)])
        )
    )
    mo.ui.tabs(
        {
            "How wrong can rounding be?": proof(
                [
                    (r"x = 1.f \times 2^e", "every number: digits, and a power of 2"),
                    (r"\text{tick} = 2^{e-m}", "m fraction bits cut the stretch from 2^e to 2^(e+1) into 2^m parts"),
                    (r"|x - \hat x| \le \tfrac12\, 2^{e-m}", "the nearest tick is at most half a tick away"),
                    (r"|x| \ge 2^e", "since 1.f is at least 1"),
                    (r"\frac{|x - \hat x|}{|x|} \le 2^{-m-1}", "divide: the relative error depends only on m"),
                ]
            ),
            "All formats": mo.md(
                "| Format | Bits | Exponent + fraction | Largest | Smallest | Rounding error, at most | |\n"
                "| :--- | ---: | :---: | ---: | ---: | ---: | :--- |\n"
                f"{_rows}\n\nThe error bound holds on the blue stretch. FP8 comes in two versions, named after their bits."
            ),
            "Why bother?": mo.vstack(
                [
                    drawing(480, 272, _why),
                    mo.md(
                        "Speeds of the multiplier on an NVIDIA GB200 ([table 1](https://arxiv.org/abs/2509.25149)). "
                        "Shorter numbers also travel faster between chips."
                    ),
                ]
            ),
            "Rounding in code": mo.md("""
            ```python
            def fit(x, m, low, top):  # E4M3: m=3, low=-6, top=448
                e = np.maximum(np.frexp(x)[1] - 1, low)  # the power of 2 below |x|
                tick = np.ldexp(1.0, e - m)
                y = np.rint(x / tick) * tick
                return np.where(np.abs(y) > top, np.copysign(np.inf, x), y)
            ```

            The page uses this to imitate short formats: the results are rounded as they would be on a GPU.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Keep the small steps

    Training adds millions of tiny steps to each weight. On a narrow ruler, a step can be **smaller than half a
    tick**, and then nothing happens. **Press “10 steps”.**
    """)
    return


@app.cell(hide_code=True)
def _(exact):
    _rows = []
    for _t, _layers in exact["saved"].items():
        _w = np.concatenate([layer["w"].ravel() for layer in _layers.values()])
        _new = np.concatenate([layer["new"].ravel() for layer in _layers.values()])
        for _f in ("FP16", "BF16", "E4M3"):
            _stored = fit(_w, _f)
            _stuck = float((fit(_stored + (_new - _w), _f) == _stored).mean())
            _rows.append({"step": f"step {_t}", "format": _f, "frozen": _stuck})
    _chart = (
        alt.Chart(pd.DataFrame(_rows))
        .mark_bar(color=RED, cornerRadiusEnd=4, height=13)
        .encode(
            x=alt.X("frozen:Q", title="weights that don't move at all", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("format:N", title=None, sort=["FP16", "BF16", "E4M3"]),
            row=alt.Row("step:N", title=None, sort=["step 20", "step 120", "step 220"], header=alt.Header(labelAngle=0, labelAlign="left")),
            tooltip=["step", "format", alt.Tooltip("frozen:Q", format=".1%")],
        )
        .properties(width=380, height=62)
    )  # fmt: skip
    mo.vstack(
        [
            mo.ui.anywidget(StepLanes()),
            mo.callout(
                mo.md(
                    "**Three repairs.** Keep a wide **master copy** and round only the copy used for multiplying; or round "
                    "**at random**, so that small steps count now and then; or **carry the remainder** to the next step."
                ),
                kind="success",
            ),
            mo.md("**In our network**, if the weights themselves were stored in a short format:"),
            _chart,
            mo.md("*Steps shrink as training settles, so late training suffers most.*"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "When does a step vanish?": proof(
                [
                    (r"2^e < w < 2^{e+1}", "a weight, stored with m fraction bits"),
                    (r"\text{half a tick} = 2^{e-m-1}", "a smaller step u rounds back to w"),
                    (r"2^{e-m-1} > \frac{w}{2^{m+2}}", "because w < 2^(e+1)"),
                    (r"|u| \le \frac{w}{2^{m+2}} \;\Rightarrow\; \text{lost}", "certainly lost below this size"),
                    (r"|u| > \frac{w}{2^{m+1}} \;\Rightarrow\; \text{moves}", "because w > 2^e. In between, it depends on w"),
                    (r"\frac{w}{u} > 2^{m+2} \;\Rightarrow\; \text{lost}", "FP16: ratio 4096. BF16: 512. E4M3: 32"),
                ]
            ),
            "Why random rounding works": proof(
                [
                    (r"x = a + p\,t, \quad 0 \le p < 1", "between tick a and the next one, a + t"),
                    (r"\text{up with chance } p", "closer to the upper tick: more often up"),
                    (r"\text{average} = (1-p)\,a + p\,(a+t)", "two outcomes, weighted"),
                    (r"\text{average} = a + p\,t = x", "right on average: no bias"),
                    (r"\text{variance} = p(1-p)\,t^2 \le \tfrac14 t^2", "the price: noise"),
                    (r"n \text{ steps: noise} \le \tfrac12\sqrt n\; t", "variances add; the lost steps of nearest rounding grow like n"),
                ]
            ),
            "Why the remainder works": proof(
                [
                    (r"y = u + c", "the step, plus what we still owe (c)"),
                    (r"s' = \text{round}(s + y)", "store the new sum"),
                    (r"c' = y - (s' - s)", "what rounding just lost"),
                    (r"s' + c' = s + c + u", "add the two lines: rounding cancels"),
                    (r"s_n + c_n = s_0 + u_1 + \dots + u_n", "repeat: sum plus debt is always exact"),
                ]
            ),
            "Which one is used?": mo.md("""
            | Repair | Extra memory per weight | Used |
            | :--- | :--- | :--- |
            | FP32 master copy | 4 bytes | almost everywhere, [since 2017](https://arxiv.org/abs/1710.03740) |
            | carry the remainder (*Kahan summation*) | 2 bytes with BF16 | [pure BF16 training](https://arxiv.org/abs/2010.06192) |
            | random rounding (*stochastic rounding*) | none | the same, slightly less accurate; and FP4 gradients (section 4) |

            The proof of the remainder assumes that $c$ itself is stored exactly; in practice it is rounded too, but it is tiny.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Slide the window

    The master copy saves the *steps*. But a gradient can already be lost on its way back through the layers, below
    the ruler's first tick. **Drag the violet handle** until the gradients fit into FP16.
    """)
    return


@app.cell(hide_code=True)
def _(exact):
    _d = np.concatenate([layer["d"].ravel() for layer in exact["saved"][220].values()]) / 65536
    _d = np.abs(_d[_d != 0])
    _power = np.floor(np.log2(_d)).astype(int)
    _first = int(_power.min())
    mo.vstack(
        [
            mo.ui.anywidget(GradientHump(first=_first, bins=np.bincount(_power - _first).tolist())),
            mo.md(
                "*Real gradients of our network at step 220. The loss averages 24 × 24 pixels, treated as one of 4,096 "
                "pictures in a batch, so each gradient is tiny. Zeros are left out.*"
            ),
            mo.callout(
                mo.md(
                    "**Loss scaling.** Multiply the loss by $S$ and every gradient behind it becomes $S$ times larger. "
                    "Divide by $S$ in FP32 before the step. **BF16** needs none of this: its range is FP32's."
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
            "Why it changes nothing": proof(
                [
                    (r"L' = S\,L", "scale the loss, just before going back"),
                    (r"d' = S\,d", "a slope of S L is S times as steep"),
                    (r"d'\,W^\top = S\,(d\,W^\top)", "each layer only multiplies, so S passes through"),
                    (r"S = 2^k: \; 1.f \times 2^e \to 1.f \times 2^{e+k}", "a power of 2 leaves the digits alone, so rounding decides the same"),
                    (r"dW = dW' / S", "divide in FP32: exact, if nothing over- or underflowed"),
                ]
            ),
            "Why not forward too?": proof(
                [
                    (r"\text{softmax}(1, 0) = (0.73, 0.27)", "two scores become shares"),
                    (r"\text{softmax}(8, 0) = (0.9997, 0.0003)", "8 times larger scores: a different answer"),
                    (r"f(S\,x) \ne S\,f(x)".replace(r"\ne", r"\text{ is not }"), "bends, added constants and exponentials don't pass S through"),
                ]
            ),
            "Unscale before clipping": proof(
                [
                    (r"\text{clip: } g \to g \cdot \min(1, c / |g|)", "a common safety net: no gradient longer than c"),
                    (r"S g \to S g \cdot \min(1, c / (S |g|))", "clipping the scaled gradient by mistake"),
                    (r"\text{length after dividing: } c / S", "when it clips, steps become S times too short"),
                ]
            ),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    patience = mo.ui.slider(20, 400, 20, value=100, label="double S after this many good steps", show_value=True)
    start_at = mo.ui.slider(4, 30, 1, value=24, label="start at S = 2^", show_value=True)
    return patience, start_at


@app.cell(hide_code=True)
def _(patience, start_at):
    _rng = np.random.default_rng(5)
    _steps = 1000
    # The largest gradient drifts, and jumps now and then. Its limit: S x largest < 65504.
    _largest = -6 - 2.5 * np.arange(_steps) / _steps + np.cumsum(_rng.normal(size=_steps)) * 0.05
    _largest[[330, 331, 332, 700]] += 5
    _limit = math.log2(65504) - _largest
    _s, _good, _rows, _skipped = start_at.value, 0, [], 0
    for _t in range(_steps):
        _over = _s >= _limit[_t]
        _rows.append({"step": _t, "scale": _s, "limit": _limit[_t], "skipped": _over})
        _skipped += _over
        if _over:
            _s, _good = _s - 1, 0
        else:
            _good += 1
            if _good == patience.value:
                _s, _good = _s + 1, 0
    _base = alt.Chart(pd.DataFrame(_rows)).encode(x=alt.X("step:Q", title="training step"))
    _y = alt.Scale(domain=[0, 32])
    _chart = (
        _base.mark_line(color=GREY, strokeWidth=1.2).encode(y=alt.Y("limit:Q", scale=_y, title="power of 2"))
        + _base.mark_line(color=VIOLET, strokeWidth=2, interpolate="step-after").encode(y="scale:Q")
        + _base.transform_filter("datum.skipped").mark_point(color=RED, size=60, shape="cross", filled=True).encode(
            y="scale:Q", tooltip=["step", "scale"]
        )
    ).properties(width=620, height=210)  # fmt: skip
    mo.vstack(
        [
            mo.md(
                "### Finding S while training\n**Dynamic loss scaling** needs no guess: on an infinity, skip the step and "
                "halve $S$; after many good steps, double it."
            ),
            mo.hstack([start_at, patience], justify="start", gap=2, wrap=True),
            _chart,
            mo.callout(
                mo.md(
                    f"**{_skipped} of {_steps} steps skipped.** Violet: $S$. Grey: the largest $S$ that fits. Red crosses: skipped steps."
                    + (" Impatient: it keeps running into the limit." if patience.value <= 40 else "")
                ),
                kind="warn" if _skipped > 20 else "success",
            ),
            mo.md("*Simulated gradients. PyTorch starts at 65,536 and waits 2,000 steps.*"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    sum_format = mo.ui.radio(["FP16", "BF16", "E4M3"], value="BF16", inline=True, label="running sum kept in")
    sum_chunk = mo.ui.dropdown(
        {"never": 4096, "every 512": 512, "every 128": 128, "every 8": 8}, value="never", label="hand over to an FP32 sum"
    )
    return sum_chunk, sum_format


@app.cell(hide_code=True)
def _(sum_chunk, sum_format):
    # Adding 1 to a narrow sum works until ticks are 2 apart; then 1 is half a tick and vanishes.
    _stall = 2 ** (FORMATS[sum_format.value][1] + 1)
    _n = np.arange(0, 4097, 8)
    _chunk = sum_chunk.value
    _got = (_n // _chunk) * min(_chunk, _stall) + np.minimum(_n % _chunk, _stall)
    _base = alt.Chart(pd.DataFrame({"n": _n, "sum": _got, "true": _n})).encode(
        x=alt.X("n:Q", title="ones added", scale=alt.Scale(domain=[0, 4096], nice=False))
    )
    _end = int(_got[-1])
    _chart = (
        _base.mark_line(color=GREEN, strokeDash=[4, 3]).encode(y=alt.Y("true:Q", title="sum"))
        + _base.mark_line(color=BLUE if _end == 4096 else RED, strokeWidth=2.5).encode(y="sum:Q")
    ).properties(width=520, height=190)
    mo.vstack(
        [
            mo.md(
                "### What sliding can't fix: long sums\nThe same freezing as in section 2 happens inside every multiplication, "
                "because each result is a long sum. Here: 1 + 1 + 1 + …, 4,096 times."
            ),
            mo.hstack([sum_format, sum_chunk], justify="start", gap=2, wrap=True),
            _chart,
            mo.callout(
                mo.md(
                    f"The sum reaches **{_end:,}**{' instead of 4,096' if _end < 4096 else ', as it should'}."
                    + (
                        f" At {_stall:,}, neighbouring ticks are 2 apart and adding 1 does nothing."
                        if _end < 4096
                        else " Short sums stay exact, and the wide sum collects them."
                    )
                ),
                kind="success" if _end == 4096 else "warn",
            ),
            mo.md(
                "So multipliers take **narrow numbers in and add them up wide**. On NVIDIA's H800, FP8 sums kept only about 14 "
                "bits; [DeepSeek-V3](https://arxiv.org/abs/2412.19437) handed over to FP32 every 128 numbers."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "### Choose by operation: autocast\nFrameworks sort operations into three lists, and convert numbers on the way in."
            ),
            mo.ui.tabs(
                {
                    "The three lists": mo.md(r"""
                    | List | Operations (PyTorch, a selection) | Why |
                    | :--- | :--- | :--- |
                    | **narrow** | matrix multiplications, convolutions | most of the time goes here, and errors average out |
                    | **FP32** | softmax, exp, log, sums, norms, losses | $e^{12}$ is already too large for FP16; long sums freeze |
                    | **widest input** | add, compare and others with several inputs | cheap; just make the formats match |

                    The [full lists](https://docs.pytorch.org/docs/stable/amp.html) are in PyTorch's documentation.
                    """),
                    "PyTorch, FP16": mo.md("""
                    ```python
                    scaler = torch.amp.GradScaler("cuda")

                    for x, goal in batches:
                        optimizer.zero_grad()
                        with torch.autocast("cuda", dtype=torch.float16):  # section 3: choose by operation
                            loss = loss_fn(model(x), goal)                 # the model's weights stay FP32
                        scaler.scale(loss).backward()                      # gradients are S times larger
                        scaler.unscale_(optimizer)                         # divide by S before clipping
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)                             # skipped on infinity
                        scaler.update()                                    # halve or double S
                    ```
                    """),
                    "PyTorch, BF16": mo.md("""
                    ```python
                    for x, goal in batches:
                        optimizer.zero_grad()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            loss = loss_fn(model(x), goal)
                        loss.backward()                                    # no scaler: the range is FP32's
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()                                   # on FP32 master weights
                    ```

                    Don't call `model.to(torch.bfloat16)` for training: it removes the master copy (section 2).
                    """),
                    "FP16 or BF16?": mo.md("""
                    | | FP16 | BF16 |
                    | :--- | :--- | :--- |
                    | rounding error | at most 0.05% | at most 0.4% |
                    | range | needs loss scaling | that of FP32 |
                    | forward values above 65,504 | infinite | fine |
                    | without a master copy | bad | worse |

                    Range problems stop training; a little rounding noise usually doesn't. That is why large models moved to BF16.
                    """),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Many small windows

    One scale for the whole network was enough for 16 bits. An 8- or 4-bit ruler is so short that a **single large
    number** pushes its neighbours off the other end. **Grow the outlier, then change who shares a scale.**
    """)
    return


@app.cell(hide_code=True)
def _(exact):
    _layer = exact["saved"][220][1]
    mo.vstack(
        [
            mo.ui.anywidget(ScaleGrid(data=(_layer["a"] @ _layer["w"])[200:216].round(5).tolist())),
            mo.callout(
                mo.md(
                    "**Block scales.** Small groups get a scale each, so an outlier hurts only its neighbours. The scale is "
                    "stored next to them, and multiplied back after the dot product."
                ),
                kind="success",
            ),
            mo.md("*16 pixels × 32 numbers inside our network, before the bend. The outlier is planted.*"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "When is a number lost?": proof(
                [
                    (r"s = \max|x| / \text{top}", "the scale: the largest number becomes the top of the ruler"),
                    (r"|x| / s < \tfrac12\,\text{first tick}", "then x rounds to 0"),
                    (r"\frac{|x|}{\max|x|} < \frac{\text{first tick}}{2\,\text{top}}", "insert s"),
                    (r"\text{E4M3: } \frac{2^{-9}}{2 \cdot 448} \approx \frac{1}{460{,}000}", "8 bits forgive a lot"),
                    (r"\text{FP4: } \frac{0.5}{2 \cdot 6} = \frac{1}{24}", "4 bits don't"),
                ]
            ),
            "Do scales disturb the product?": proof(
                [
                    (r"a \cdot b = \sum_{\text{blocks}} \; \sum_i a_i b_i", "a dot product, block by block"),
                    (r"a_i = s\,\hat a_i, \quad b_i = t\,\hat b_i", "inside a block, all share s and t"),
                    (r"a \cdot b = \sum_{\text{blocks}} s\,t \sum_i \hat a_i \hat b_i", "narrow numbers inside, one wide multiplication outside"),
                ]
            ),
            "Who shares a scale?": mo.md("""
            | Recipe | Inputs and gradients | Weights | Element, scale |
            | :--- | :--- | :--- | :--- |
            | first FP8 recipes | whole table | whole table | E4M3 forward, E5M2 backward |
            | [DeepSeek-V3](https://arxiv.org/abs/2412.19437) | 1 × 128 | 128 × 128 | E4M3 everywhere |
            | [MXFP8, MXFP4](https://arxiv.org/abs/2310.10537) | 1 × 32 | 1 × 32 | E4M3 or E5M2, FP4; scale: power of 2 |
            | [NVFP4](https://arxiv.org/abs/2509.25149) | 1 × 16 | 16 × 16 | FP4; scale: E4M3, plus one FP32 per table |

            Why did gradients get E5M2? They spread over more powers of 2, and [need range more than digits](https://arxiv.org/abs/2209.05433).
            Small blocks supply the range instead, so DeepSeek could keep E4M3's extra digit.
            """),
            "When to compute it?": mo.md("""
            - **Online:** find the largest number, then round. Always right, but it reads the table twice.
            - **Delayed:** use the largest number of the *last* steps. One pass, but a sudden outlier is cut off.

            Loss scaling's trick of skipping bad steps fails here: with such short rulers
            [too many steps would be skipped](https://arxiv.org/abs/2209.05433). FP8 numbers beyond the end are cut to the largest instead.
            """),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    peak = mo.ui.slider(3.0, 6.0, 0.05, value=3.3, label="largest number in the block", show_value=True)
    return (peak,)


@app.cell(hide_code=True)
def _(peak):
    _levels = [0.5, 1, 1.5, 2, 3, 4, 6]
    _body, _reach = "", {}
    for _i, (_name, _scale) in enumerate(
        [("MXFP4: scale is a power of 2", 2.0 ** math.ceil(math.log2(peak.value / 6))), ("NVFP4: scale is an FP8 number", float(fit(peak.value / 6 * 128, "E4M3")) / 128)]
    ):  # fmt: skip
        _y = 40 + 62 * _i
        _stored = float(fit(np.array(peak.value / _scale), "FP4", saturate=True)) * _scale
        _reach[_i] = _stored
        _body += f'<text x="0" y="{_y - 20}">{_name}: {_scale:.4g}</text><line x1="0" x2="620" y1="{_y}" y2="{_y}" stroke="{GREY}"/>'
        for _v in _levels:
            _x = _v * _scale * 100
            if _x <= 620:
                _used = _v * _scale <= _stored + 1e-9
                _body += f'<line x1="{_x:.0f}" x2="{_x:.0f}" y1="{_y - 9}" y2="{_y + 9}" stroke="{BLUE if _used else GREY}" stroke-width="{4 if _used else 1.5}"/>'
        _body += f'<path d="M{peak.value * 100:.0f} {_y - 9} l-6 -10 h12 z" fill="{GREEN}"/>'
    mo.vstack(
        [
            mo.md(
                "### The scale needs digits too\nFP4 has 7 positive ticks. A scale that can only double wastes some of them; "
                "one with a few digits of its own puts the top tick (almost) on the largest number."
            ),
            peak,
            drawing(640, 122, _body),
            mo.callout(
                mo.md(
                    f"The largest number, {peak.value:.2f}, is stored as **{_reach[0]:.3g}** with MXFP4 and **{_reach[1]:.3g}** with NVFP4. "
                    "Grey ticks lie beyond it: never used."
                ),
                kind="info",
            ),
            mo.md(
                "In [NVIDIA's comparison](https://arxiv.org/abs/2509.25149) of two 8-billion-weight models, MXFP4 needed 36% more text to reach the same loss."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    spike = mo.ui.slider(1, 40, 1, value=25, label="size of the outlier", show_value=True)
    return (spike,)


@app.cell(hide_code=True)
def _(spike):
    _rng = np.random.default_rng(4)
    _x, _y = _rng.normal(size=16), _rng.normal(size=16)
    _x[5] = spike.value
    _turn = _rng.choice([-1, 1], 16)[:, None] * hadamard(16)
    _q = lambda v: fit_blocks(v[None, :], "FP4", (1, 16))[0]
    _plain, _spun = _q(_x), _q(_x @ _turn)
    _panels = [("as it is", _x, _plain), ("spun", _x @ _turn, _spun)]
    _body = ""
    for _i, (_name, _v, _r) in enumerate(_panels):
        _left, _top = 10 + 330 * _i, max(abs(_v).max(), 1)
        _lost = int(((_r == 0) & (_v != 0)).sum())
        _body += f'<text x="{_left}" y="14" font-weight="700">{_name}: {_lost} of 16 lost</text><line x1="{_left}" x2="{_left + 300}" y1="90" y2="90" stroke="{GREY}"/>'
        for _k in range(16):
            _h, _hr = 62 * _v[_k] / _top, 62 * _r[_k] / _top
            _color = RED if _r[_k] == 0 else BLUE if abs(_r[_k] / _v[_k] - 1) < 0.1 else ORANGE
            _at = _left + _k * 18.6
            _body += f'<rect x="{_at:.1f}" y="{90 - max(_h, 0):.1f}" width="14" height="{max(abs(_h), 1.5):.1f}" fill="{_color}" fill-opacity="0.35"/>'
            _body += f'<line x1="{_at:.1f}" x2="{_at + 14:.1f}" y1="{90 - _hr:.1f}" y2="{90 - _hr:.1f}" stroke="{_color}" stroke-width="3"/>'
    # What rounding does to a weak pattern shared by 500 blocks, each with its own noise and outlier; 12 patterns.
    _patterns = np.repeat(_rng.normal(size=(12, 16)) * 0.3, 500, axis=0)
    _blocks = _patterns + _rng.normal(size=(6000, 16)) * 0.2
    _blocks[:, 5] = spike.value * _rng.uniform(0.8, 1.2, 6000)
    _many = lambda v: fit_blocks(v, "FP4", (1, 16))
    _mean = lambda v: v.reshape(12, 500, 16).mean(axis=1)[:, np.arange(16) != 5]
    _off = lambda v: float(np.linalg.norm(_mean(v) - _mean(_blocks)) / np.linalg.norm(_mean(_blocks)))
    _off_plain, _off_spun = _off(_many(_blocks)), _off(_many(_blocks @ _turn) @ _turn.T)
    _helps = _off_spun < 0.95 * _off_plain and _off_plain > 0.1
    mo.vstack(
        [
            mo.md(
                "### Spin the outlier away\nInside a block, one more trick: **rotate** 16 numbers so that the outlier spreads over all of "
                "them, round, and let the multiplication undo the rotation."
            ),
            spike,
            drawing(660, 162, _body),
            mo.md("Bars: true values. Lines: what FP4 stores. Blue: within 10%, orange: rougher, red: 0."),
            mo.callout(
                mo.md(
                    f"**Does it help?** A weight gradient adds up many blocks. Average 500 that share a weak pattern; error of the pattern: "
                    f"**{_off_plain:.0%}** as it is, **{_off_spun:.0%}** with spinning. "
                    + ("Lost numbers have become noise, and noise averages out." if _helps else "Here spinning gains nothing.")
                ),
                kind="success" if _helps else "warn",
            ),
            mo.md(
                "*Made-up numbers.* Try sizes 10 and 30: spinning pays only against large outliers. NVIDIA uses it for one of the three "
                "multiplications; a [later recipe](https://arxiv.org/abs/2609.02846) drops it."
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    draws = mo.ui.slider(0, 3, 0.1, value=2, label="gradients added: 10^", show_value=True)
    return (draws,)


@app.cell(hide_code=True)
def _(draws):
    _rng = np.random.default_rng(11)
    _n = round(10**draws.value)
    # Small gradients, all of one sign, in blocks whose largest number is 6: they sit below FP4's first tick.
    _g = _rng.uniform(0.05, 0.24, size=1000)
    _dice = fit(_g, "FP4", noise=_rng.random(1000))
    _k = np.arange(1, 1001)
    _lines = pd.concat(
        [
            pd.DataFrame({"n": _k, "sum": np.cumsum(v), "how": how})
            for how, v in [("true", _g), ("nearest", fit(_g, "FP4")), ("random", _dice)]
        ]
    )
    _lines = _lines[_lines["n"] <= _n]
    _colors = alt.Scale(domain=["true", "nearest", "random"], range=[GREEN, RED, BLUE])
    _chart = (
        alt.Chart(_lines)
        .mark_line(strokeWidth=2.2)
        .encode(
            x=alt.X("n:Q", title="gradients added"),
            y=alt.Y("sum:Q", title="running sum"),
            color=alt.Color("how:N", scale=_colors, title="rounding", sort=["true", "random", "nearest"]),
        )
        .properties(width=480, height=190)
    )
    _true, _got = float(_g[:_n].sum()), float(_dice[:_n].sum())
    mo.vstack(
        [
            mo.md(
                "### Round gradients at random\nSmall gradients that all push the same way matter *together*. Nearest rounding turns "
                "each into 0; random rounding (section 2) keeps the sum right on average."
            ),
            draws,
            _chart,
            mo.callout(
                mo.md(f"True sum {_true:.1f}. Nearest: **0**. Random: **{_got:.1f}**, off by {abs(_got / _true - 1):.0%}."),
                kind="info",
            ),
            mo.md(
                "*Made-up gradients.* Only gradients are treated this way: for weights and inputs the extra noise "
                "[made training diverge](https://arxiv.org/abs/2509.25149)."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    _flow = "".join(
        f'<text x="0" y="{30 + 46 * i}" font-weight="700">{name}</text>'
        + block(100, 12 + 46 * i, 170, 28, BLUE, a, 0.3)
        + f'<text x="285" y="{31 + 46 * i}">×</text>'
        + block(305, 12 + 46 * i, 170, 28, BLUE, b, 0.3)
        + f'<text x="490" y="{31 + 46 * i}">→</text>'
        + block(515, 12 + 46 * i, 130, 28, GREEN, "BF16 or FP32", 0.25)
        for i, (name, a, b) in enumerate(
            [("forward", "inputs", "weights, 16 × 16"), ("back", "gradients, random", "weights, 16 × 16"), ("for the step", "inputs, spun", "gradients, spun, random")]
        )
    )  # fmt: skip
    mo.vstack(
        [
            mo.md("### The complete 4-bit recipe"),
            mo.ui.tabs(
                {
                    "Three multiplications": mo.vstack(
                        [
                            drawing(660, 150, _flow),
                            mo.md(
                                "NVFP4 training of a layer: blue tables are FP4, sums come out wide. Spinning is used only in the last line: "
                                "spun weights would no longer be the *same* weights in both passes."
                            ),
                        ]
                    ),
                    "Why spinning is free": proof(
                        [
                            (r"H H^\top = I", "a rotation; its entries are ±1/4 for 16 numbers"),
                            (r"(A H)(B H)^\top = A\,H H^\top B^\top", "rotate both sides of a multiplication"),
                            (r"= A B^\top", "the rotations cancel: nothing to undo"),
                            (r"x = (0, .., 30, .., 0) \to \pm 7.5", "one outlier becomes 16 equal numbers"),
                        ]
                    ),
                    "Why square blocks": proof(
                        [
                            (r"y = q_1(w)\,x", "forward: weights rounded in blocks along one side"),
                            (r"dx = q_2(w)\,dy", "backward uses the flipped table: blocks along the other side"),
                            (r"\frac{dy}{dx} = q_1(w)", "but this is the true slope of what we computed"),
                            (r"q_1 = q_2 \text{ with square blocks}", "16 × 16 looks the same from both sides"),
                        ]
                    ),
                    "Wide where it hurts": mo.md("""
                    - **Last layers stay in BF16.** With every layer in FP4, NVIDIA's training
                      [diverged](https://arxiv.org/abs/2509.25149); about 15% of the layers, mostly the last ones, stay wide.
                    - **Finish wide.** Switching from FP4 to higher precision for the last 18% of training closed the remaining gap.
                    - **Never narrow:** embeddings, output layer, norms, softmax, the master weights.
                    """),
                    "Still moving": mo.md("""
                    Two 2026 papers simplify the recipe further. [UE5M3](https://arxiv.org/abs/2609.02846) gives the block scale one more exponent
                    bit, and drops spinning and the wide last layers. [Quartet II](https://arxiv.org/abs/2601.22813) replaces random rounding
                    by a method with less than half its error. Both were tested on smaller models than NVFP4.
                    """),
                }
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. The right format for each

    Multiplications take most of the time, so *they* go narrow. Everything that remembers, adds up or bends stays wide.
    **Load a recipe, then click the boxes to go further.**
    """)
    return


@app.cell(hide_code=True)
def _():
    _keys = ["act", "copy", "norm", "ends", "back", "grad", "master", "m", "v"]
    _presets = {
        "all FP32": "FP32 FP32 FP32 FP32 FP32 FP32 FP32 FP32 FP32",
        "FP16 (2017)": "FP16 FP16 FP32 FP16 FP16 FP32 FP32 FP32 FP32",
        "BF16": "BF16 BF16 FP32 BF16 BF16 FP32 FP32 FP32 FP32",
        "FP8 (DeepSeek-V3)": "FP8 FP8 BF16 BF16 FP8 FP32 FP32 BF16 BF16",
        "FP4 (NVFP4)": "FP4 FP4 BF16 BF16 FP4 FP32 FP32 FP32 FP32",
        "careless FP16": "FP16 FP16 FP16 FP16 FP16 FP16 FP16 FP16 FP16",
    }
    _presets = {k: dict(zip(_keys, v.split(), strict=True)) for k, v in _presets.items()}
    board = mo.ui.anywidget(RecipeBoard(presets=_presets, plan=_presets["careless FP16"]))
    return (board,)


@app.cell(hide_code=True)
def _(board):
    advice = check_recipe(board.value["plan"])
    board.widget.bad = sorted({k for k, level, _ in advice if level == "bad"})
    return (advice,)


@app.cell(hide_code=True)
def _(advice, board):
    _plan = board.value["plan"]
    _size = {"FP32": 4, "BF16": 2, "FP16": 2, "FP8": 1, "FP4": 0.5}
    # A made-up model: 1 billion weights, 3 billion layer inputs kept for the backward pass.
    _parts = [
        ("layer inputs", 3 * _size[_plan["act"]]),
        ("weight copy", _size[_plan["copy"]] if _plan["copy"] != _plan["master"] else 0),
        ("stored weights", _size[_plan["master"]]),
        ("gradients", _size[_plan["grad"]]),
        ("Adam m and v", _size[_plan["m"]] + _size[_plan["v"]]),
    ]
    _x, _body = 0.0, ""
    for _i, (_name, _gb) in enumerate(_parts):
        if _gb:
            _w = _gb * 22
            _body += block(_x, 22, _w - 2, 26, BLUE, f"{_gb:g}" if _w > 20 else "", 0.72 if _i % 2 else 0.45)
            _x += _w
    _body += f'<text x="0" y="14" font-weight="700">memory: {sum(g for _, g in _parts):g} GB</text>'
    _body += f'<text x="0" y="66">{", ".join(f"{n} {g:g}" for n, g in _parts if g)}</text>'
    _rank = ["FP32", "BF16", "FP16", "FP8", "FP4"]
    _speed = {"BF16": 1, "FP16": 1, "FP8": 2, "FP4": 4}
    _inner = min((_plan[k] for k in ("act", "copy", "back")), key=_rank.index)
    _rate = (
        1 / (0.85 / _speed[_inner] + 0.15 / _speed[_plan["ends"]]) if "FP32" not in (_inner, _plan["ends"]) else None
    )
    _bad = [t for _, level, t in advice if level == "bad"]
    _fine = [t for _, level, t in advice if level == "ok"]
    mo.vstack(
        [
            board,
            drawing(640, 74, _body),
            mo.md(
                "Multiplications: "
                + (f"**{_rate:.1f} times BF16's speed** if 15% are in the last layers." if _rate else "**slower than BF16**.")
            ),
            mo.callout(
                mo.md(
                    "**Needs a repair**\n\n"
                    + "\n".join(f"- {t}" for t in _bad)
                    + ("\n\nIt also relies on: " + "; ".join(_fine) + "." if _fine else "")
                    if _bad
                    else "**This works**, with these tricks:\n\n" + "\n".join(f"- {t}" for t in _fine or ["none needed"])
                ),
                kind="warn" if _bad else "success",
            ),
            mo.md(
                "*A made-up model: 1 billion weights, and 3 billion layer inputs kept for the backward pass. Scales are not counted. "
                "The verdicts are rules of thumb from the papers below.*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(exact):
    _saved = exact["saved"][220]
    _goal = picture().ravel()[:, None]

    def _loss(narrow=None):
        x = features()
        for i in range(4):
            w = _saved[i]["w"]
            if i == narrow:
                x, w = fit_blocks(x, "FP4", (1, 16)), fit_blocks(w, "FP4", (16, 16))
            x = np.maximum(x @ w, 0) if i < 3 else x @ w
        return float(((x - _goal) ** 2).mean())

    _base = _loss()
    _rows = []
    for _i in range(4):
        _w = _saved[_i]["w"]
        _off = np.linalg.norm(fit_blocks(_w, "FP4", (16, 16)) - _w) / np.linalg.norm(_w)
        _rows.append({"layer": f"layer {_i + 1}", "error": float(_off), "harm": _loss(_i) - _base})
    _data = pd.DataFrame(_rows)
    _bars = lambda field, title, color, form: (
        alt.Chart(_data)
        .mark_bar(color=color, cornerRadiusEnd=4, height=18)
        .encode(
            x=alt.X(f"{field}:Q", title=title, axis=alt.Axis(format=form, tickCount=4)),
            y=alt.Y("layer:N", title=None),
            tooltip=["layer", alt.Tooltip(f"{field}:Q", format=form)],
        )
        .properties(width=250, height=120)
    )
    _worst_error = _data.loc[_data["error"].idxmax(), "layer"]
    _worst_harm = _data.loc[_data["harm"].idxmax(), "layer"]
    mo.vstack(
        [
            mo.md("### Can a program choose?\nOur network after 220 steps, with **one** layer at a time in FP4:"),
            _bars("error", "rounding error of its weights", ORANGE, ".0%") | _bars("harm", "how much the loss rises", RED, ".3f"),
            mo.callout(
                mo.md(
                    f"The largest rounding error is in **{_worst_error}**, the largest harm in **{_worst_harm}**. "
                    "Harm = how wrong a number is × how much the loss cares."
                ),
                kind="info",
            ),
            mo.ui.tabs(
                {
                    "Four ways to choose": mo.md("""
                    | Choose by | How | Weak spot |
                    | :--- | :--- | :--- |
                    | **operation** (autocast) | fixed lists | the same for every model |
                    | **size** ([Lee et al.](https://arxiv.org/abs/2301.13464)) | narrow the largest tables first; widen any forward table where over 1% overflows | ignores how much the loss cares |
                    | **harm** ([SNIP](https://arxiv.org/abs/2602.01410)) | measure error × gradient per layer now and then, solve for the best mix | extra measuring |
                    | **a test** ([MoR](https://arxiv.org/abs/2512.22804)) | each time: FP8 if its average relative error is below 4.5%, else BF16 | speed varies from step to step |

                    In SNIP's tests, choosing the layers with the smallest *absolute* error gave clearly worse models than choosing by harm.
                    """),
                    "Why the largest first?": proof(
                        [
                            (r"\text{kept} = I \cdot \beta \cdot \beta \cdots = I\,\beta^{\,n}", "assume each narrow table costs the same factor β < 1"),
                            (r"\max \beta^{\,n} \iff \min n", "so use as few narrow tables as possible"),
                            (r"\text{size}_1 + \dots + \text{size}_n \ge \text{goal}", "but they must save enough memory"),
                            (r"\text{largest first} \Rightarrow \text{fewest tables}", "no other n tables sum to more than the n largest"),
                        ]
                    ),
                    "Memory: the optimizer": mo.md(r"""
                    Adam's $m$ and $v$ often need more memory than the weights.

                    - **BF16** for both worked for [DeepSeek-V3](https://arxiv.org/abs/2412.19437).
                    - **[8-bit Adam](https://arxiv.org/abs/2110.02861)**: scales for blocks of 2,048 numbers, and ticks that are dense near zero.
                      Embeddings keep 32 bits.
                    - **[FP8-LM](https://arxiv.org/abs/2310.18313)**: 8 bits for $m$, 16 for $v$, because squares of small gradients are tiny.

                    The trap: in FP16, $\varepsilon = 10^{-8}$ and the square of a gradient of $10^{-4}$ both become **0**, and Adam divides 0 by 0.
                    """),
                    "Between chips": mo.md("""
                    Many chips add up their gradients. In 8 bits, dividing before adding loses small numbers, and adding first overflows.
                    [FP8-LM](https://arxiv.org/abs/2310.18313) uses a factor that adapts by itself: **loss scaling again**, now for the network cable.
                    """),
                    "Cousins": mo.md("""
                    - **[Range batch norm](https://arxiv.org/abs/1805.11046)**: replace an operation that needs wide numbers (squares, roots)
                      by one that doesn't (largest minus smallest).
                    - **Two copies of a gradient** (same paper): 8 bits for the one the next layer waits for, 16 bits for the one used in the step.
                    - **[QLoRA](https://arxiv.org/abs/2305.14314)**: fine-tuning with *frozen* 4-bit weights. They never take a step, so section 2
                      doesn't apply; small extra tables in 16 bits do the learning.
                    """),
                }
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Putting it together: break it, repair it

    The network from the start, trained live with the rounding of your choice. **Remove one trick at a time.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab_format = mo.ui.dropdown(
        {"FP32": "FP32", "BF16": "BF16", "FP16": "FP16", "FP8 (E4M3)": "E4M3", "FP4": "FP4"}, value="FP16", label="multiply in"
    )
    lab_master = mo.ui.switch(True, label="FP32 master weights")
    lab_scaling = mo.ui.switch(False, label="loss scaling (FP16)")
    lab_blocks = mo.ui.switch(True, label="block scales (FP8, FP4)")
    lab_same = mo.ui.switch(True, label="square weight blocks (FP8, FP4)")
    lab_keep = mo.ui.switch(True, label="first and last layer in BF16 (FP8, FP4)")
    lab_dice = mo.ui.switch(False, label="random rounding of gradients")
    lab_spin = mo.ui.switch(False, label="spinning (FP8, FP4)")
    lab_switch = mo.ui.switch(False, label="finish in BF16 (last 20%)")
    return lab_blocks, lab_dice, lab_format, lab_keep, lab_master, lab_same, lab_scaling, lab_spin, lab_switch


@app.cell(hide_code=True)
def _(lab_blocks, lab_dice, lab_format, lab_keep, lab_master, lab_same, lab_scaling, lab_spin, lab_switch):
    with mo.status.spinner(title="Training"):
        lab = train(
            lab_format.value, lab_master.value, lab_scaling.value, lab_blocks.value, lab_same.value,
            lab_dice.value, lab_spin.value, lab_keep.value, lab_switch.value,
        )  # fmt: skip
    return (lab,)


@app.cell(hide_code=True)
def _(exact, lab, lab_blocks, lab_dice, lab_format, lab_keep, lab_master, lab_same, lab_scaling, lab_spin, lab_switch):
    _end = lambda run: float(np.mean(run["loss"][-10:]))
    _times = _end(lab) / _end(exact)
    _name = lab_format.selected_key
    _curves = pd.concat(
        [
            pd.DataFrame({"step": range(1, 241), "loss": run["loss"], "run": name})
            for name, run in (("FP32", exact), ("yours", lab))
        ]
    )
    _chart = (
        alt.Chart(_curves)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("step:Q", title="training step"),
            y=alt.Y("loss:Q", title="error", scale=alt.Scale(type="log"), axis=alt.Axis(format="~g", tickCount=4)),
            color=alt.Color("run:N", title=None, scale=alt.Scale(domain=["FP32", "yours"], range=[GREEN, BLUE])),
        )
        .properties(width=300, height=170)
    )
    if _times < 2:
        _say, _kind = "as good as FP32, within luck.", "success"
    elif _times < 3:
        _say, _kind = "it learns, but keeps more error.", "info"
    else:
        _say, _kind = "clearly broken. Which trick is missing?", "warn"
    mo.vstack(
        [
            mo.hstack([lab_format, lab_master, lab_scaling], justify="start", gap=1.5, wrap=True),
            mo.hstack([lab_blocks, lab_same, lab_keep], justify="start", gap=1.5, wrap=True),
            mo.hstack([lab_dice, lab_spin, lab_switch], justify="start", gap=1.5, wrap=True),
            mo.hstack(
                [
                    mo.vstack([mo.Html(shades(exact["image"])), mo.md("FP32")], align="center"),
                    mo.vstack([mo.Html(shades(lab["image"])), mo.md("yours")], align="center"),
                    _chart,
                ],
                justify="start",
                align="center",
                gap=1.5,
            ),
            mo.callout(mo.md(f"**{_name}: {_times:.1f} times the error of FP32**: {_say}"), kind=_kind),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    _runs = [
        ("FP32", 9.3, 14.2, 20.9, "ok"),
        ("BF16", 11.5, 16.3, 22.3, "ok"),
        ("BF16, no master weights", 15.4, 21.5, 35.3, "ok"),
        ("FP16, loss scaling", 8.8, 15.1, 23.9, "ok"),
        ("FP16, no loss scaling", 70.6, 90.8, 133.6, "bad"),
        ("FP8, block scales, wide ends", 14.9, 18.9, 27.9, "ok"),
        ("FP8, no master weights", 29.6, 47.2, 58.1, "bad"),
        ("FP4, one scale per table", 50.5, 66.7, 83.7, "bad"),
        ("FP4, block scales", 35.7, 41.6, 57.0, "ok"),
        ("FP4, block scales, wide ends", 23.4, 32.9, 56.2, "ok"),
        ("FP4, also random rounding, spinning", 32.5, 39.0, 57.1, "ok"),
        ("FP4, also a finish in BF16", 23.2, 29.0, 47.8, "ok"),
        ("FP4, all tricks, no master weights", 79.7, 89.3, 97.8, "bad"),
    ]  # fmt: skip
    _order = [r[0] for r in _runs]
    _data = pd.DataFrame(_runs, columns=["recipe", "low", "mid", "high", "kind"])
    _base = alt.Chart(_data).encode(y=alt.Y("recipe:N", sort=_order, title=None, axis=alt.Axis(labelLimit=330)))
    _x = alt.Scale(type="log", domain=[5, 160])
    _chart = (
        _base.mark_rule(strokeWidth=3, opacity=0.35).encode(
            x=alt.X("low:Q", scale=_x, title="final error × 10,000", axis=alt.Axis(values=[5, 10, 20, 50, 100])),
            x2="high:Q",
            color=alt.Color("kind:N", scale=alt.Scale(domain=["ok", "bad"], range=[BLUE, RED]), legend=None),
        )
        + _base.mark_circle(size=90, opacity=1).encode(
            x=alt.X("mid:Q", scale=_x),
            color=alt.Color("kind:N", scale=alt.Scale(domain=["ok", "bad"], range=[BLUE, RED]), legend=None),
            tooltip=["recipe", "low", "mid", "high"],
        )
    ).properties(width=360, height=330)
    mo.vstack(
        [
            mo.md("### One run is luck\nThe same experiments from 5 different starts, computed in advance (dot: typical, line: range):"),
            _chart,
            mo.callout(
                mo.md(
                    "**Clear:** master weights, loss scaling for FP16, block scales for FP4. **Not visible here:** random rounding, spinning "
                    "and square blocks. NVIDIA needed them for 12 billion weights and 10 trillion pieces of text, and saw little or no "
                    "effect of some choices in smaller models. Small tests can't tell you what a large run needs."
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    trouble = mo.ui.dropdown(
        ["show all", "small steps", "short range", "long sums", "outliers", "bias", "choosing", "memory"],
        value="show all",
        label="challenge",
    )
    return (trouble,)


@app.cell(hide_code=True)
def _(trouble):
    _rows = [
        ("small steps", "FP32 master weights", "steps are added on a fine ruler; only a copy is rounded", "FP16, BF16, FP8, FP4"),
        ("small steps", "Carry the remainder (Kahan)", "what rounding lost is added next time", "pure BF16"),
        ("small steps", "Random rounding of weights", "small steps count now and then", "pure BF16"),
        ("short range", "Loss scaling, fixed", "one factor moves all gradients into range", "FP16"),
        ("short range", "Loss scaling, dynamic", "skip and halve on infinity, double when calm", "FP16"),
        ("short range", "BF16", "takes FP32's exponent, gives up digits", "most large models"),
        ("short range", "E5M2 for gradients", "one more exponent bit where numbers spread", "first FP8 recipes"),
        ("short range", "Cut, don't overflow", "too large becomes the largest, not infinity", "FP8, FP4"),
        ("short range", "FP32 for softmax, exp, losses", "exponentials outgrow FP16 at 12", "autocast"),
        ("long sums", "Narrow in, FP32 sum", "the sum's ticks stay finer than its parts", "NVIDIA's multipliers since 2017"),
        ("long sums", "Hand over every 128", "sums stay short inside the narrow adder", "DeepSeek-V3 on H800"),
        ("long sums", "TF32", "FP32 storage, 10 digits only while multiplying", "a one-line speed-up"),
        ("outliers", "A scale per table", "its largest number becomes the top tick", "FP8"),
        ("outliers", "Block scales", "an outlier hurts only its neighbours", "FP8, MXFP8, FP4"),
        ("outliers", "Delayed scales", "reuse recent maxima, read the table once", "first FP8 recipes"),
        ("outliers", "Two-level FP8 × FP32 scale", "scales with digits waste no ticks", "NVFP4"),
        ("outliers", "Spinning (Hadamard)", "spreads one outlier over 16 numbers", "NVFP4, weight gradients"),
        ("outliers", "Range batch norm", "avoids squares and roots", "8-bit image models"),
        ("bias", "Random rounding of gradients", "small pushes survive on average", "NVFP4"),
        ("bias", "Square weight blocks", "both passes see the same weights", "DeepSeek-V3, NVFP4"),
        ("choosing", "Autocast lists", "by operation", "PyTorch and others"),
        ("choosing", "Wide first and last layers", "the loss cares most there", "NVFP4: 15% of layers"),
        ("choosing", "Finish wide", "late steps are the finest", "NVFP4, optional"),
        ("choosing", "By size, harm or test", "Lee et al., SNIP, MoR", "research"),
        ("memory", "Narrow optimizer averages", "BF16, or 8 bits with blocks of 2,048", "DeepSeek-V3, 8-bit Adam"),
        ("memory", "8-bit traffic between chips", "a self-adapting factor per table", "FP8-LM"),
        ("memory", "Frozen 4-bit weights", "no steps, no master copy", "QLoRA"),
    ]  # fmt: skip
    _table = "\n".join(
        f"| {c} | **{n}** | {w} | {u} |" for c, n, w, u in _rows if trouble.value in ("show all", c)
    )
    mo.vstack(
        [
            mo.md("## All techniques, by the challenge they avoid"),
            trouble,
            mo.md(f"| Challenge | Technique | How it helps | Where |\n| :--- | :--- | :--- | :--- |\n{_table}"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def update(scale, good_steps, overflow):
            # called after every step; returns the new scale and the new count of good steps
            if overflow:
                return scale, good_steps      # fix this line
            good_steps = good_steps + 1
            # double the scale after 2000 good steps in a row, then count again from 0
            return scale, good_steps
        """).strip(),
        language="python",
        debounce=True,
    )
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _tests = [
        ("an overflow halves the scale", (65536.0, 7, True), (32768.0, 0)),
        ("a good step is counted", (65536.0, 7, False), (65536.0, 8)),
        ("good step number 2000 doubles it", (65536.0, 1999, False), (131072.0, 0)),
        ("number 1999 doesn't", (1024.0, 1998, False), (1024.0, 1999)),
        ("an overflow at 1999 still halves", (1024.0, 1999, True), (512.0, 0)),
    ]
    try:
        _got = run_reader_code(editor.value, "update", [t[1] for t in _tests])
        _good = [g is not None and tuple(g) == want for g, (_, _, want) in zip(_got, _tests, strict=True)]
        _ok = all(_good)
        _say = "\n".join(f"- {'✓' if g else '✗'} {t[0]}" for g, t in zip(_good, _tests, strict=True))
        _say = ("**All right.** This is what PyTorch's `GradScaler.update()` does." if _ok else "**Not yet.**") + f"\n\n{_say}"
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        _ok, _say = False, f"{type(error).__name__}: {error}"
    mo.vstack(
        [
            mo.md("## Your turn\nWrite the rule of dynamic loss scaling. Click outside the box to test it."),
            editor,
            mo.callout(mo.md(_say), kind="success" if _ok else "warn"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Something went wrong. What is the likely repair?",
            left=[
                "FP16: many gradients are exactly 0",
                "Pure BF16: the loss stops falling early",
                "FP4: one huge input, its neighbours are 0",
                "FP4: the summed gradient is always too small",
                "FP16: infinity in one step out of 2,000",
            ],
            right=[
                "loss scaling",
                "an FP32 master copy",
                "smaller blocks per scale",
                "random rounding",
                "nothing: skip the step, halve the scale",
            ],
            correct_matches={0: 0, 1: 1, 2: 2, 3: 3, 4: 4},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Sources and limits": mo.md("""
            - Master weights, loss scaling, FP32 sums: [Mixed Precision Training](https://arxiv.org/abs/1710.03740) (2017).
              BF16: [Kalamkar et al.](https://arxiv.org/abs/1905.12322), [Zamirai et al.](https://arxiv.org/abs/2010.06192).
            - 8 bits: [FP8 formats](https://arxiv.org/abs/2209.05433), [FP8-LM](https://arxiv.org/abs/2310.18313),
              [microscaling](https://arxiv.org/abs/2310.10537), [DeepSeek-V3](https://arxiv.org/abs/2412.19437),
              [8-bit Adam](https://arxiv.org/abs/2110.02861), [Range BN](https://arxiv.org/abs/1805.11046).
            - 4 bits: [NVFP4](https://arxiv.org/abs/2509.25149), [UE5M3](https://arxiv.org/abs/2609.02846),
              [Quartet II](https://arxiv.org/abs/2601.22813).
            - Choosing: [Lee et al.](https://arxiv.org/abs/2301.13464), [SNIP](https://arxiv.org/abs/2602.01410), [MoR](https://arxiv.org/abs/2512.22804).

            **Limits.** The page *imitates* short formats: tables are rounded before each multiplication, then multiplied in FP32. It is
            therefore not faster, and rounding inside the sums is shown only in section 3. The network is tiny. Block scales are kept exact,
            except where MXFP4 and NVFP4 are compared.
            """)
        }
    )
    return


if __name__ == "__main__":
    app.run()
