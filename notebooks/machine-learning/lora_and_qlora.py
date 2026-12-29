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
# title = "LoRA and QLoRA"
# summary = "Teach a trained network something new with two thin strips of numbers, then break it in ten ways."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="LoRA and QLoRA")

with app.setup:
    import base64
    import math
    import struct
    import sys
    import zlib
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: grey = the frozen base, violet = the strips, blue = training everything,
    # orange = rounding, green = right, red = damage.
    GREY, VIOLET, BLUE, ORANGE, GREEN, RED = (
        "#8a8f98", "#8b5cf6", "#257de0", "#e8650a", "#0f9d76", "#e5383b",
    )  # fmt: skip

    SIDE = 24
    PIXELS = SIDE * SIDE
    FACES = {
        "Ann": {},
        "Ben": {"smile": -0.8, "brow": 0.8},
        "Cas": {"smile": 0.9, "eye": 1.6, "wide": 0.85},
        "Dee": {"smile": 0.3, "brow": -0.8, "eye": 0.5},
    }

    # The 16 levels of NF4, from the appendix of the QLoRA paper.
    NF4 = np.array(
        [-1.0, -0.6961928, -0.52507305, -0.39491749, -0.28444138, -0.18477343, -0.09105004, 0.0,
         0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1.0]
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
    const path = pts => pts.map(p => p.map(v => v.toFixed(1)).join(",")).join(" ");
    const C = { base: "#8a8f98", strip: "#8b5cf6", full: "#257de0", round: "#e8650a", good: "#0f9d76", bad: "#e5383b" };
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
def draw_face(smile=0.0, brow=0.0, eye=1.0, wide=1.0, glasses=False):
    """A face as a table of ink: 0 is paper, 1 is black."""
    y, x = np.mgrid[1 : -1 : SIDE * 1j, -1 : 1 : SIDE * 1j]

    def ink(distance):
        return np.clip(0.5 - distance * SIDE / 2.6, 0, 1)

    out = ink(np.abs(np.hypot(x / wide, y) - 0.88) - 0.045)
    for s in (-1, 1):
        out += ink(np.hypot(x - s * 0.34, (y - 0.2) / eye) - 0.12)
        tilt = np.abs(y - 0.5 - brow * (np.abs(x) - 0.34)) - 0.04
        out += ink(np.maximum(tilt, np.abs(x - s * 0.34) - 0.2))
        if glasses:
            out += ink(np.abs(np.hypot(x - s * 0.34, y - 0.2) - 0.27) - 0.035)
    out += ink(np.maximum(np.abs(y + 0.42 - smile * (x**2 / 0.2 - 0.5) * 0.36) - 0.05, np.abs(x) - 0.42))
    if glasses:
        out += ink(np.maximum(np.abs(y - 0.2) - 0.035, np.abs(x) - 0.09))
    return np.clip(out, 0, 1)


@app.function(hide_code=True)
def make_data():
    """Inputs: which face, and waves of the position. Targets: the ink. Every 576 lines are one face."""
    rng = np.random.default_rng(0)
    waves = rng.normal(size=(2, 30)) * 4
    y, x = np.mgrid[1 : -1 : SIDE * 1j, -1 : 1 : SIDE * 1j]
    p = np.stack([x.ravel(), y.ravel()], 1) @ waves
    k = len(FACES)
    who = np.repeat(np.eye(k), PIXELS, 0) * 2
    inputs = np.concatenate([who, np.tile(np.concatenate([np.sin(p), np.cos(p)], 1), (k, 1))], 1)
    old = np.concatenate([draw_face(**f).ravel() for f in FACES.values()])[:, None]
    new = old.copy()
    new[:PIXELS, 0] = draw_face(smile=1.0, glasses=True).ravel()
    return inputs.astype(np.float32), old.astype(np.float32), new.astype(np.float32)


@app.function(hide_code=True)
def forward(tables, x):
    """The network: multiply, cut off below 0, multiply, cut off, multiply. Keeps what enters each layer."""
    seen = [x]
    for i, w in enumerate(tables):
        h = seen[-1] @ w.T
        if i < len(tables) - 1:
            h = np.maximum(h, 0)
            h[:, -1] = 1  # a constant, so that lines needn't go through 0
        seen.append(h)
    return seen


@app.function(hide_code=True)
def gradients(tables, x, y):
    seen = forward(tables, x)
    error = 2 * (seen[-1] - y) / len(x)
    out = [None] * len(tables)
    for i in reversed(range(len(tables))):
        out[i] = error.T @ seen[i]
        if i:
            error = (error @ tables[i]) * (seen[i] > 0)
            error[:, -1] = 0
    return out


@app.function(hide_code=True)
def fresh(seed):
    """An untrained network: random tables."""
    rng = np.random.default_rng(seed)
    return [(rng.normal(size=s) * math.sqrt(2 / s[1])).astype(np.float32) for s in ((64, 64), (64, 64), (1, 64))]


@app.class_definition(hide_code=True)
class Adam:
    def __init__(self, tables):
        self.mean, self.square, self.t = [np.zeros_like(p) for p in tables], [np.zeros_like(p) for p in tables], 0

    def step(self, tables, grads, rate):
        self.t += 1
        for p, g, m, v in zip(tables, grads, self.mean, self.square, strict=True):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= rate * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


@app.function(hide_code=True)
def pretrain(x, y, steps=2500):
    rng, tables = np.random.default_rng(0), fresh(0)
    adam = Adam(tables)
    for t in range(steps):
        i = rng.integers(0, len(x), 256)
        adam.step(tables, gradients(tables, x[i], y[i]), 4e-3 * (0.02 + 0.98 * (1 - t / steps)))
    return tables


@app.function(hide_code=True)
def add_strips(base, a, b, scale=1.0):
    return [w + scale * q @ p for w, p, q in zip(base, a, b, strict=True)]


@app.function(hide_code=True)
def fine_tune(base, x, y, rank=8, rate=1e-2, scale=1.0, steps=400, remind=0.25, layers=(0, 1, 2),
              start_a=1.0, start_b=0.0, shown=PIXELS, seed=1):  # fmt: skip
    """Teach Ann's new look. rank=None trains every number; otherwise only two strips per table."""
    rng = np.random.default_rng(seed)
    a, b, tables = [], [], [w.copy() for w in base]
    trainable = tables
    if rank:
        a = [(start_a * rng.uniform(-1, 1, (rank, w.shape[1])) / math.sqrt(w.shape[1])).astype(np.float32) for w in base]
        b = [(start_b * rng.normal(size=(w.shape[0], rank))).astype(np.float32) for w in base]
        for i in set(range(len(base))) - set(layers):
            b[i][:] = 0
        trainable = [p for i in layers for p in (a[i], b[i])]
    adam, snaps = Adam(trainable), []
    pool = rng.permutation(PIXELS)[:shown]
    old = int(192 * remind)
    for t in range(steps + 1):
        if rank:
            tables = add_strips(base, a, b, scale)
        if t in (0, 3, 8, 15, 25, 40, 60, 90, 130, 180, 240, 310, steps):
            image = forward(tables, x)[-1]
            snaps.append((t, image, *errors(image, y), float(np.mean((image[pool] - y[pool]) ** 2))))
        if t == steps:
            break
        i = np.concatenate([pool[rng.integers(0, len(pool), 192 - old)], rng.integers(PIXELS, len(x), old)])
        g = gradients(tables, x[i], y[i])
        if rank:
            g = [p for i in layers for p in (scale * b[i].T @ g[i], scale * g[i] @ a[i].T)]
        adam.step(trainable, g, rate)
    return {"tables": tables, "a": a, "b": b, "snaps": snaps, "new": snaps[-1][2], "old": snaps[-1][3]}


@app.function(hide_code=True)
def errors(image, y):
    """Mean squared error on Ann's new look, and on the other three faces."""
    miss = (image - y) ** 2
    return float(miss[:PIXELS].mean()), float(miss[PIXELS:].mean())


@app.function(hide_code=True)
def cut_to_rank(change, rank):
    """The closest table made of `rank` pairs of strips."""
    u, s, v = np.linalg.svd(change, full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ v[:rank]


@app.function(hide_code=True)
def nf_levels(bits):
    """QLoRA's levels: equally many bell-curve weights should land on each."""
    if bits == 4:
        return NF4
    from statistics import NormalDist

    half = 2 ** (bits - 1)
    up = [NormalDist().inv_cdf(p) for p in np.linspace(0.9677083, 0.5, half + 1)[:-1]]
    down = [-NormalDist().inv_cdf(p) for p in np.linspace(0.9677083, 0.5, half)[:-1]]
    levels = np.array(sorted([*up, *down, 0.0]))
    return levels / levels.max()


@app.function(hide_code=True)
def squeeze(table, bits, block=64):
    """Round to 2^bits levels. Every 64 numbers share one scale: their largest."""
    if bits == 16:
        return table.astype(np.float16).astype(np.float32)
    levels, flat = nf_levels(bits), table.reshape(-1)
    out = np.empty_like(flat)
    for i in range(0, len(flat), block):
        part = flat[i : i + block]
        top = np.abs(part).max() or 1
        out[i : i + block] = levels[np.abs(part[:, None] / top - levels).argmin(1)] * top
    return out.reshape(table.shape)


@app.function(hide_code=True)
def twin_of(base):
    """The same function with its inner numbers in another order."""
    rng = np.random.default_rng(3)
    p, q = (np.append(rng.permutation(63), 63) for _ in range(2))
    return [base[0][p], base[1][q][:, p], base[2][:, q]]


@app.function(hide_code=True)
def picture(ink):
    """A table of ink as a PNG image address."""
    ink = np.nan_to_num(np.asarray(ink, dtype=float).reshape(SIDE, -1), nan=1.0)
    grey = (255 - ink.clip(0, 1) * 225).astype(np.uint8)
    raw = b"".join(b"\0" + row.tobytes() for row in grey)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    head = struct.pack(">IIBBBBB", grey.shape[1], grey.shape[0], 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


@app.function(hide_code=True)
def gallery(items, size=112):
    """Pictures in a row: (ink, caption, colour of the frame)."""
    cells = "".join(
        f'<figure style="margin:0;width:{size}px;font:13px system-ui,sans-serif;text-align:center">'
        f'<img src="{picture(ink)}" alt="{text}" style="width:{size}px;image-rendering:pixelated;border-radius:8px;'
        f'border:3px solid {color}"><figcaption style="line-height:1.3">{text}</figcaption></figure>'
        for ink, text, color in items
    )
    return mo.Html(f'<div style="display:flex;flex-wrap:wrap;gap:14px;margin:6px 0">{cells}</div>')


@app.function(hide_code=True)
def by_face(image):
    return [image[i * PIXELS : (i + 1) * PIXELS] for i in range(len(FACES))]


@app.class_definition(hide_code=True)
class Strips(anywidget.AnyWidget):
    """Paint a column strip and a row strip; their product fills the table."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const M = 8, N = 12, S = 26, root = document.createElement("div"); root.className = "bd";
      const GOALS = { "Checkerboard": (i, j) => (i + j) % 2 ? -1 : 1, "Cross": (i, j) => +(i === 3 || j === 5), "Diagonal": (i, j) => +(i === j) };
      let goal = "Checkerboard", brush = 0, painting = false;
      const bar = document.createElement("div"); bar.className = "bar";
      const svg = make("svg", { viewBox: "0 20 620 335", class: "lo-strips" }), say = document.createElement("div"); say.className = "say"; root.append(bar, svg, say); el.append(root);
      const color = v => v > 0 ? C.strip : v < 0 ? C.round : "transparent";
      const send = (key, v) => { model.set(key, v); model.save_changes(); draw(); };
      const goals = Object.keys(GOALS).map(g => { const b = button(g, () => { goal = g; draw(); }); bar.append(b); return [g, b]; });
      const gap = document.createElement("span"); gap.textContent = "pairs of strips:"; bar.append(gap);
      const ranks = [1, 2, 3].map(r => { const b = button(String(r), () => send("rank", r)); bar.append(b); return [r, b]; });
      bar.append(button("Clear", () => { model.set("cols", model.get("cols").map(c => c.map(() => 0))); send("rows", model.get("rows").map(c => c.map(() => 0))); }));
      const put = (key, k, i) => { const all = model.get(key).map(c => c.slice()); if (all[k][i] !== brush) { all[k][i] = brush; send(key, all); } };
      const hit = e => { const t = svg.getRootNode().elementFromPoint(e.clientX, e.clientY); return t && svg.contains(t) && t.dataset.key ? t.dataset : null; };
      svg.addEventListener("pointerdown", e => { const d = hit(e); if (!d) return; e.preventDefault(); painting = true; const v = model.get(d.key)[+d.k][+d.i]; brush = v === 0 ? 1 : v > 0 ? -1 : 0; put(d.key, +d.k, +d.i); });
      svg.addEventListener("pointermove", e => { if (!painting) return; const d = hit(e); if (d) put(d.key, +d.k, +d.i); });
      const stop = () => { painting = false; }; window.addEventListener("pointerup", stop);
      const draw = () => {
        const cols = model.get("cols"), rows = model.get("rows"), R = model.get("rank"), X = 34 + 3 * 30, Y = 40 + 3 * 30, out = [];
        goals.forEach(([g, b]) => b.setAttribute("aria-pressed", g === goal)); ranks.forEach(([r, b]) => b.setAttribute("aria-pressed", r === R));
        for (let k = 0; k < R; k++) {
          const cell = (key, i, x, y) => out.push(make("rect", { x, y, width: S - 2, height: S - 2, rx: 4, fill: color((key === "cols" ? cols : rows)[k][i]), stroke: C.strip, "pointer-events": "all", style: "cursor:pointer;touch-action:none", "data-key": key, "data-k": k, "data-i": i }));
          for (let i = 0; i < M; i++) cell("cols", i, X - 30 * (R - k) - 6, Y + S * i);
          for (let j = 0; j < N; j++) cell("rows", j, X + S * j, Y - 30 * (R - k) - 6);
        }
        let right = 0;
        for (let i = 0; i < M; i++) for (let j = 0; j < N; j++) {
          let v = 0; for (let k = 0; k < R; k++) v += cols[k][i] * rows[k][j]; const want = GOALS[goal](i, j), x = X + S * j, y = Y + S * i; right += v === want;
          out.push(make("rect", { x, y, width: S - 2, height: S - 2, rx: 2, fill: color(v), "fill-opacity": Math.min(1, .3 + .4 * Math.abs(v)), stroke: "#8a8f98", "stroke-opacity": .35 }));
          if (want) out.push(make("circle", { cx: x + 12, cy: y + 12, r: 4, fill: "none", stroke: color(want), "stroke-width": 2 }));
        }
        out.push(make("text", { x: X - 6, y: Y + S * M + 14, "text-anchor": "end" }, "strips B"), make("text", { x: X + S * N + 6, y: Y - 18 }, "strips A"));
        const T = X + S * N + 18; [["table", M * N, C.base], ["strips", R * (M + N), C.strip]].forEach(([n, v, c], i) => { out.push(make("text", { x: T, y: Y + 40 + 52 * i }, `${n}: ${v} numbers`), make("rect", { x: T, y: Y + 47 + 52 * i, width: v * 1.4, height: 13, rx: 3, fill: c })); });
        svg.replaceChildren(...out);
        say.innerHTML = right === M * N ? `<b>All ${M * N} cells match</b>, with ${R * (M + N)} numbers instead of ${M * N}.` : `<b>${right} of ${M * N} cells match</b> the rings. ` + { Checkerboard: "One pair is enough.", Cross: "One pair can't do it. Two can.", Diagonal: "No two of its 8 lines are alike, so it needs 8 pairs: more numbers than the table itself." }[goal];
      };
      ["cols", "rows", "rank"].forEach(n => model.on(`change:${n}`, draw)); draw();
      return () => { window.removeEventListener("pointerup", stop); };
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    cols = traitlets.List([[1, -1, 1, -1, 1, 0, 0, 0], [0] * 8, [0] * 8]).tag(sync=True)
    rows = traitlets.List([[1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 0, 0], [0] * 12, [0] * 12]).tag(sync=True)
    rank = traitlets.Int(1).tag(sync=True)


@app.class_definition(hide_code=True)
class Valley(anywidget.AnyWidget):
    """LoRA with one number per strip: drag the start, watch training roll."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd"; const bar = document.createElement("div"); bar.className = "bar";
      const svg = make("svg", { viewBox: "0 0 380 380", class: "lo-valley" }), say = document.createElement("div"); say.className = "say"; svg.style.maxWidth = "400px"; root.append(bar, svg, say); el.append(root);
      const R = 2.4, px = a => 200 + a * 74, py = b => 180 - b * 74; let start = [.8, 0], rate = .1;
      const presets = [["LoRA: only b = 0", [.8, 0]], ["Both 0", [0, 0]], ["Both random", [-1.4, 1.1]]].map(([n, p]) => { const b = button(n, () => { start = p.slice(); draw(); }); bar.append(b); return [p, b]; });
      const rates = [["small steps", .02], ["good steps", .1], ["huge steps", .7]].map(([n, r]) => { const b = button(n, () => { rate = r; draw(); }); bar.append(b); return [r, b]; });
      const back = make("g"), run = make("g"), grip = make("circle", { r: 9, fill: C.strip, class: "handle", tabindex: 0, "aria-label": "starting point" }); svg.append(back, run, grip);
      const curve = (c, attrs) => { for (const side of [1, -1]) { const pts = []; for (let i = 0; i <= 80; i++) { const a = side * .1 * (24 ** (i / 80)); const b = c / a; if (Math.abs(b) <= R && Math.abs(a) <= R) pts.push([px(a), py(b)]); } if (pts.length > 1) back.append(make("polyline", { points: path(pts), fill: "none", ...attrs })); } };
      back.append(make("rect", { x: px(-R), y: py(R), width: 148 * R, height: 148 * R, class: "box", stroke: C.base }));
      [-4, -3, -2, -1, -.4, .4, 2, 3, 4].forEach(c => curve(c, { stroke: C.base, "stroke-opacity": .45 })); curve(1, { stroke: C.good, "stroke-width": 5, "stroke-opacity": .75 });
      back.append(make("line", { x1: px(-R), x2: px(R), y1: py(0), y2: py(0), class: "axis", "stroke-opacity": .6 }), make("line", { x1: px(0), x2: px(0), y1: py(-R), y2: py(R), class: "axis", "stroke-opacity": .6 }), make("text", { x: px(R) - 4, y: py(0) + 16, "text-anchor": "end" }, "strip a"), make("text", { x: px(0) + 6, y: py(R) + 14 }, "strip b"), make("text", { x: px(1.45), y: py(1.05), style: "fill:#0f9d76;font-weight:700" }, "b · a = 1"));
      const move = (a, b) => { start = [a, b].map(v => { v = clamp(v, -2.2, 2.2); return Math.abs(v) < .06 ? 0 : v; }); draw(); };
      follow(svg, grip, (x, y) => move((x - 200) / 74, (180 - y) / 74)); arrows(grip, (dx, dy) => move(start[0] + dx * .1, start[1] + dy * .1));
      const draw = () => {
        presets.forEach(([p, b]) => b.setAttribute("aria-pressed", p[0] === start[0] && p[1] === start[1])); rates.forEach(([r, b]) => b.setAttribute("aria-pressed", r === rate));
        let [a, b] = start; const pts = [[a, b]]; let lost = false;
        for (let t = 0; t < 200; t++) { const e = 2 * (a * b - 1); [a, b] = [a - rate * e * b, b - rate * e * a]; if (Math.abs(a) > 50 || Math.abs(b) > 50) { lost = true; break; } pts.push([a, b]); }
        const near = pts.map(([u, v]) => [px(clamp(u, -R, R)), py(clamp(v, -R, R))]), L = (a * b - 1) ** 2;
        run.replaceChildren(make("polyline", { points: path(near), fill: "none", stroke: C.strip, "stroke-width": 2 }), ...near.slice(0, 40).map(([x, y]) => make("circle", { cx: x, cy: y, r: 3, fill: C.strip })));
        grip.setAttribute("cx", px(start[0])); grip.setAttribute("cy", py(start[1]));
        const first = start[0] * start[1];
        say.innerHTML = !start[0] && !start[1] ? "<b>Stuck forever.</b> Each strip's gradient is multiplied by the other strip, and both are 0." : lost ? "<b>Thrown out.</b> Each step jumps across the valley and lands higher up." : L > .001 ? `<b>Not there</b> after 200 steps: b · a = ${(a * b).toFixed(2)}.` + (rate > .5 ? " It keeps jumping across the valley." : "") : `<b>Arrived</b> at b · a = 1. ` + (first === 0 ? "It started with change 0, so the network's first answers were its old ones." : `But it started with a random change of ${first.toFixed(2)}: the network was damaged before the first step.`);
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Replay(anywidget.AnyWidget):
    """Drag along the error curves to replay a training run as pictures."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd"; const row = document.createElement("div"); row.className = "faces"; const svg = make("svg", { viewBox: "0 0 620 190", class: "lo-replay" }); svg.style.maxWidth = "620px"; root.append(row, svg); el.append(root);
      const run = model.get("run"), n = run.steps.length; let at = n - 1; const last = run.steps[n - 1];
      const X = i => 60 + 400 * Math.sqrt(run.steps[i] / last), lo = -3.2, hi = 0, Y = v => 160 - 140 * (clamp(Math.log10(Math.max(v, 1e-9)), lo, hi) - lo) / (hi - lo);
      const pics = run.names.map((name, k) => { const f = document.createElement("figure"), i = document.createElement("img"), c = document.createElement("figcaption"); c.textContent = name; i.alt = name; i.style.borderColor = k ? C.base : C.strip; f.append(i, c); row.append(f); return i; });
      const goal = document.createElement("figure"), gi = document.createElement("img"), gc = document.createElement("figcaption"); gi.src = run.goal; gi.alt = gc.textContent = "Ann's goal"; gi.style.borderColor = C.good; goal.append(gi, gc); row.prepend(goal);
      [[.001, "0.001"], [.01, "0.01"], [.1, "0.1"], [1, "1"]].forEach(([v, t]) => svg.append(make("line", { x1: 60, x2: 460, y1: Y(v), y2: Y(v), class: "grid" }), make("text", { x: 52, y: Y(v) + 4, "text-anchor": "end" }, t)));
      const ends = run.curves.map(c => Y(c.values[n - 1]) + 4); if (ends.length > 1) { const order = ends.map((_, i) => i).sort((a, b) => ends[a] - ends[b]); order.slice(1).forEach((k, i) => { ends[k] = Math.max(ends[k], ends[order[i]] + 15); }); }
      run.curves.forEach((c, k) => svg.append(make("polyline", { points: path(c.values.map((v, i) => [X(i), Y(v)])), fill: "none", stroke: c.color, "stroke-width": 2.5 }), make("line", { x1: 464, x2: 474, y1: ends[k] - 4, y2: ends[k] - 4, stroke: c.color, "stroke-width": 3 }), make("text", { x: 478, y: ends[k] }, c.name)));
      const line = make("line", { y1: 14, y2: 164, stroke: C.strip }), grip = make("circle", { cy: 168, r: 9, fill: C.strip, class: "handle", tabindex: 0, "aria-label": "training step" }), note = make("text", { y: 189, "text-anchor": "middle" }); const pad = make("rect", { x: 50, y: 5, width: 420, height: 160, fill: "transparent", style: "cursor:ew-resize;touch-action:none" }); svg.append(line, note, pad, grip);
      const go = x => { let best = 0; for (let i = 0; i < n; i++) if (Math.abs(X(i) - x) < Math.abs(X(best) - x)) best = i; at = best; draw(); }; follow(svg, grip, go); follow(svg, pad, go); arrows(grip, d => { at = clamp(at + d, 0, n - 1); draw(); });
      const draw = () => { pics.forEach((p, k) => { p.src = run.frames[at][k]; }); [line].forEach(l => { l.setAttribute("x1", X(at)); l.setAttribute("x2", X(at)); }); grip.setAttribute("cx", X(at)); note.setAttribute("x", clamp(X(at), 90, 430)); note.textContent = `step ${run.steps[at]}`; };
      draw();
    }
    export default { render };
    """
    )
    _css = (
        BASE_CSS
        + """
    .bd .faces { display: flex; flex-wrap: wrap; gap: 12px; margin: 4px 0; }
    .bd figure { margin: 0; width: 108px; text-align: center; font-size: 13px; }
    .bd img { width: 108px; box-sizing: border-box; image-rendering: pixelated; border: 3px solid; border-radius: 8px; display: block; }
    """
    )
    run = traitlets.Dict().tag(sync=True)


@app.class_definition(hide_code=True)
class Levels(anywidget.AnyWidget):
    """64 weights share 16 levels. Drag one weight, or the largest one, which sets the scale."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd"; const bar = document.createElement("div"); bar.className = "bar"; const svg = make("svg", { viewBox: "0 0 700 230", class: "lo-levels" }), say = document.createElement("div"); say.className = "say"; root.append(bar, svg, say); el.append(root);
      const nf = model.get("nf4"), even = Array.from({ length: 15 }, (_, i) => (i - 7) / 7), rest = model.get("weights"); let kind = "NF4", top = 2.6, mine = .55;
      const kinds = ["NF4", "Evenly spaced"].map(k => { const b = button(k, () => { kind = k; draw(); }); bar.append(b); return [k, b]; });
      const X = v => 350 + v * 52, art = make("g"), one = make("circle", { r: 9, cy: 96, fill: C.strip, class: "handle", tabindex: 0, "aria-label": "one weight" }), big = make("circle", { r: 9, cy: 96, fill: C.round, class: "handle", tabindex: 0, "aria-label": "largest weight" }); svg.append(art, one, big);
      const setOne = v => { mine = clamp(v, -top + .15, top - .3); draw(); }, setTop = v => { top = clamp(v, 2.4, 6.3); mine = Math.min(mine, top - .3); draw(); };
      follow(svg, one, x => setOne((x - 350) / 52)); follow(svg, big, x => setTop((x - 350) / 52)); arrows(one, d => setOne(mine + d * .05)); arrows(big, d => setTop(top + d * .1));
      const snap = (v, L) => L.reduce((a, l) => Math.abs(l * top - v) < Math.abs(a - v) ? l * top : a, 1e9);
      const miss = L => Math.sqrt([...rest, mine].reduce((s, v) => s + (v - snap(v, L)) ** 2, 0) / 64);
      const draw = () => {
        kinds.forEach(([k, b]) => b.setAttribute("aria-pressed", k === kind)); const L = kind === "NF4" ? nf : even, out = [], bell = [];
        for (let v = -3.5; v <= 3.5; v += .1) bell.push([X(v), 76 - 60 * Math.exp(-v * v / 2)]);
        out.push(make("polyline", { points: path(bell), fill: "none", stroke: C.base }), make("text", { x: 14, y: 30 }, "how common a weight is"), make("text", { x: 14, y: 100 }, "64 weights"), make("text", { x: 14, y: 146 }, `${L.length} levels`));
        rest.forEach(v => { const s = snap(v, L); out.push(make("line", { x1: X(v), y1: 96, x2: X(s), y2: 160, stroke: C.base, "stroke-opacity": .4 }), make("circle", { cx: X(v), cy: 96, r: 2.6, fill: C.base })); });
        const s = snap(mine, L); out.push(make("line", { x1: X(mine), y1: 96, x2: X(s), y2: 160, stroke: C.strip, "stroke-width": 2.5 }));
        L.forEach(l => out.push(make("line", { x1: X(l * top), x2: X(l * top), y1: 156, y2: 178, stroke: C.round, "stroke-width": 3 })));
        out.push(make("text", { x: X(top), y: 78, "text-anchor": "middle" }, "largest"), make("text", { x: X(s), y: 194, "text-anchor": "middle" }, `${mine.toFixed(2)} → ${s.toFixed(2)}`));
        const e = [miss(nf), miss(even)]; ["NF4", "even"].forEach((n, i) => out.push(make("text", { x: 14, y: 210 + 16 * i }, `${n}: typical error ${e[i].toFixed(3)}`), make("rect", { x: 170, y: 201 + 16 * i, width: 400 * e[i], height: 10, rx: 2, fill: C.round, "fill-opacity": (i === 0) === (kind === "NF4") ? 1 : .35 })));
        art.replaceChildren(...out); one.setAttribute("cx", X(mine)); big.setAttribute("cx", X(top));
        say.innerHTML = top > 3.8 ? "<b>One outlier spoils its block:</b> the levels stretch to reach it, and all its neighbours get rounded more roughly. That's why blocks are short." : kind === "NF4" ? "<b>NF4 puts its levels where the weights are:</b> close together in the middle, far apart at the ends." : "<b>Even levels</b> waste some at the ends, where hardly any weights are.";
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    nf4 = traitlets.List().tag(sync=True)
    weights = traitlets.List().tag(sync=True)


@app.class_definition(hide_code=True)
class Bench(anywidget.AnyWidget):
    """Attach a finished adapter: how strongly, and to which base?"""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd"; const bar = document.createElement("div"); bar.className = "bar"; const row = document.createElement("div"); row.className = "faces"; const svg = make("svg", { viewBox: "0 0 620 74", class: "lo-bench" }), say = document.createElement("div"); say.className = "say"; svg.style.maxWidth = "620px"; root.append(bar, row, svg, say); el.append(root);
      const X = v => 150 + 105 * v; const bases = model.get("bases").map(b => { const q = button(b, () => { model.set("base", b); model.save_changes(); }); bar.append(q); return [b, q]; });
      const pics = ["Ann", "Ben", "Cas", "Dee"].map((n, k) => { const f = document.createElement("figure"), i = document.createElement("img"), c = document.createElement("figcaption"); c.textContent = i.alt = n; i.style.borderColor = k ? C.base : C.strip; f.append(i, c); row.append(f); return i; });
      svg.append(make("line", { x1: X(-1), x2: X(4), y1: 24, y2: 24, stroke: C.strip, "stroke-width": 4, "stroke-opacity": .4 }));
      [[-1, "subtracted"], [0, "off"], [1, "merged once"], [2, "merged twice"], [4, "4 times"]].forEach(([v, t]) => { const g = make("g"); g.append(make("circle", { cx: X(v), cy: 24, r: 5, fill: v === 1 ? C.good : C.base }), make("rect", { x: X(v) - 42, y: 40, width: 84, height: 24, fill: "transparent" }), make("text", { x: X(v), y: 56, "text-anchor": "middle" }, t)); press(g, () => set(v)); svg.append(g); });
      const grip = make("circle", { r: 10, cy: 24, fill: C.strip, class: "handle", tabindex: 0, "aria-label": "strength of the adapter" }); svg.append(grip);
      const set = v => { v = clamp(Math.round(v * 10) / 10, -1, 4); if (v !== model.get("dose")) { model.set("dose", v); model.save_changes(); } }; follow(svg, grip, x => set((x - 150) / 105)); arrows(grip, d => set(model.get("dose") + d * .1));
      const draw = () => { bases.forEach(([b, q]) => q.setAttribute("aria-pressed", b === model.get("base"))); grip.setAttribute("cx", X(model.get("dose"))); model.get("pics").forEach((p, k) => { pics[k].src = p; }); say.innerHTML = model.get("say"); };
      return listen(model, ["dose", "base", "pics", "say"], draw);
    }
    export default { render };
    """
    )
    _css = Replay._css
    bases = traitlets.List().tag(sync=True)
    base = traitlets.Unicode().tag(sync=True)
    dose = traitlets.Float(2.0).tag(sync=True)
    pics = traitlets.List().tag(sync=True)
    say = traitlets.Unicode().tag(sync=True)

    def __init__(self, look, bases):
        super().__init__(bases=bases, base=bases[0])
        self._look = look
        self._show()

    @traitlets.observe("dose", "base")
    def _changed(self, _):
        if hasattr(self, "_look"):
            self._show()

    def _show(self):
        self.pics, self.say = self._look(self.dose, self.base)


@app.function(hide_code=True)
def replay(result, y, shown=False):
    """A training run as a widget."""
    snaps = result["snaps"]
    curves = [
        {"name": "Ann's new look", "color": VIOLET, "values": [s[2] for s in snaps]},
        {"name": "the other three", "color": RED, "values": [s[3] for s in snaps]},
    ]
    if shown:
        curves.append({"name": "the pixels shown", "color": GREEN, "values": [s[4] for s in snaps]})
    return Replay(
        run={
            "steps": [s[0] for s in snaps],
            "names": list(FACES),
            "goal": picture(y[:PIXELS]),
            "frames": [[picture(f) for f in by_face(s[1])] for s in snaps],
            "curves": [c | {"values": [float(np.nan_to_num(v, nan=9.0, posinf=9.0)) for v in c["values"]]} for c in curves],
        }
    )


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height))


@app.function(hide_code=True)
def run_reader_code(source, name, calls, limit=20000):
    """Run the reader's function on each set of arguments; stops endless loops."""
    scope, steps = {"np": np}, 0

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
    # LoRA and QLoRA

    A trained model has billions of numbers, and teaching it something new seems to mean changing them all.
    **LoRA** freezes them and trains two thin strips beside each table; **QLoRA** also squeezes the frozen part to 4 bits.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. A thin<br/>change is cheap"] -->|"so learn<br/>only that"| B["2. Train only<br/>the strips"]
        B -->|"why would that<br/>be enough?"| C["3. Why it works,<br/>and which rank"]
        C -->|"the rest is frozen,<br/>so squeeze it"| D["4. QLoRA"]
        D -->|"what can still<br/>go wrong?"| E["5. Break it"]
        E -->|"now do<br/>it right"| F["6. In MLX"]
    """)
    return


@app.cell(hide_code=True)
def _():
    inputs, old_goal, new_goal = make_data()
    base = pretrain(inputs, old_goal)
    twin = twin_of(base)
    return base, inputs, new_goal, twin


@app.cell(hide_code=True)
def _(base, inputs, new_goal):
    mo.vstack(
        [
            mo.md(
                "**The running example.** On this page, a small network just learned to draw four faces: 8,256 numbers in three tables. "
                "The new task: give **Ann** glasses and a big smile, and leave the others alone."
            ),
            gallery(
                [(f, n, GREY) for f, n in zip(by_face(forward(base, inputs)[-1]), FACES, strict=True)]
                + [(new_goal[:PIXELS], "Ann's goal", GREEN)]
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: tables that multiply": mo.md(r"""
            A layer of a network multiplies its input, a list of numbers $x$, with a table $W$: go along each line and add up the products.

            $$\begin{pmatrix} 1 & 2 \\ 0 & 3 \end{pmatrix}\begin{pmatrix} 4 \\ 5 \end{pmatrix}
            = \begin{pmatrix} 1\cdot 4 + 2 \cdot 5 \\ 0 \cdot 4 + 3 \cdot 5 \end{pmatrix} = \begin{pmatrix} 14 \\ 15 \end{pmatrix}$$

            Two tables multiply the same way, one column at a time. The brackets don't matter: $(BA)x = B(Ax)$. $A^\top$ is $A$ with lines and columns swapped.
            """),
            "Optional refresher: training, gradient, learning rate": mo.md(r"""
            The **loss** says how wrong the network is. The **gradient** says, for each number, how the loss changes when that number grows a little.
            One training step moves every number a bit against its gradient:

            $$\text{new number} = \text{number} - \text{learning rate} \times \text{gradient}$$

            Example: the loss $(w - 3)^2$ has the gradient $2(w-3)$. From $w=0$ with learning rate 0.1, the first step goes to $0.6$.
            *Adam* is a popular version that adapts the step for each number. **Fine-tuning** means: train an already trained network a bit more.
            """),
            "Optional refresher: bits": mo.md("""
            With $b$ bits you can tell apart $2^b$ values: 16 bits give 65,536, 4 bits only 16. A model with 8 billion numbers takes 16 GB with
            16 bits (2 bytes) each, and 4 GB with 4 bits each. The price is rounding: every number moves to the nearest value available.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. A thin change is cheap

    Multiply a column strip by a row strip and you fill a whole table. **Paint the strips** (click again for the other colour) until the table matches the rings.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Strips())
    return


@app.cell(hide_code=True)
def _():
    mo.callout(
        mo.md(r"""
        **Rank** = how many pairs of strips a table needs. LoRA keeps the old table $W$ and adds a change of low rank $r$:
        $\;W + s \cdot B A$, where $B$ holds $r$ columns, $A$ holds $r$ rows, and $s$ is a fixed scale.
        """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _():
    pairs = mo.ui.slider(1, 12, 1, value=3, label="pairs of strips", show_value=True)
    return (pairs,)


@app.cell(hide_code=True)
def _(new_goal, pairs):
    _goal = new_goal[:PIXELS].reshape(SIDE, SIDE)
    _cut = cut_to_rank(_goal, pairs.value)
    mo.hstack(
        [
            gallery([(_goal, "a full table", GREY), (_cut, f"{pairs.value} pairs", VIOLET)], size=150),
            mo.vstack(
                [
                    mo.md("**Any table is a sum of strips.** A picture is a table too. The first few pairs carry most of it."),
                    pairs,
                    mo.md(f"{pairs.value * 48} numbers instead of 576. Missing: {np.mean((_goal - _cut) ** 2) / np.mean(_goal**2):.1%}"),
                ]
            ).style(max_width="360px"),
        ],
        justify="start", align="center", gap=1.5,
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "How much is saved?": proof(
                [
                    (r"m \times n", "numbers in a full table with m lines and n columns"),
                    (r"r \, m + r \, n", "numbers in r column strips and r row strips"),
                    (r"4096 \times 4096 = 16777216", "one table in an 8-billion model"),
                    (r"8 \cdot (4096 + 4096) = 65536", "the same table's strips with rank 8"),
                    (r"16777216 / 65536 = 256", "256 times fewer numbers to train, store and send"),
                ]
            ),
            "Why merging is free": proof(
                [
                    (r"W x + s \, B (A x)", "during training: old answer plus the strips' answer"),
                    (r"= W x + (s B A) \, x", "brackets don't matter"),
                    (r"= (W + s B A) \, x", "take x out"),
                    (r"= W' x", "one ordinary table: exactly as fast as before"),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. Train only the strips

    So freeze the tables and learn only the strips. **Drag along the curves** to replay the training, then switch the method.
    """)
    return


@app.cell(hide_code=True)
def _():
    method = mo.ui.dropdown(
        ["LoRA, rank 1", "LoRA, rank 4", "LoRA, rank 8", "Train everything"], value="LoRA, rank 8", label="method"
    )
    reminders = mo.ui.switch(value=True, label="also show some pixels of the other faces")
    return method, reminders


@app.cell(hide_code=True)
def _(base, inputs, method, new_goal, reminders):
    _rank = None if method.value == "Train everything" else int(method.value.split()[-1])
    _run = fine_tune(base, inputs, new_goal, rank=_rank, rate=1e-2 if _rank else 1e-3, remind=0.25 if reminders.value else 0)
    _count = sum(w.size for w in base) if _rank is None else sum(_rank * sum(w.shape) for w in base)
    mo.vstack(
        [
            mo.hstack([method, reminders], justify="start", gap=2),
            mo.ui.anywidget(replay(_run, new_goal)),
            mo.callout(
                mo.md(
                    f"**{_count:,} numbers trained** ({_count / 8256:.0%} of the network). "
                    + (
                        "The others survived, because a quarter of the pixels shown were theirs."
                        if reminders.value
                        else "**The others are damaged.** Nobody mentioned them, and nothing protected them: this is *forgetting*. It hits LoRA too."
                    )
                ),
                kind="info" if reminders.value else "danger",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Where should the strips start?
    Shrink each strip to one number, $a$ and $b$, and let the perfect change be $b \\cdot a = 1$, the green valley. **Drag the start.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Valley())
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Why B starts at 0 and A doesn't": proof(
                [
                    (r"L(W + s \, B A)", "the loss; G is its gradient for the full table"),
                    (r"\nabla_B = s \, G A^\top", "gradient for the strips B (chain rule)"),
                    (r"\nabla_A = s \, B^\top G", "gradient for the strips A"),
                    (r"B = 0: \; W + s B A = W", "the network starts with its old answers"),
                    (r"\nabla_A = 0, \; \nabla_B = s G A^\top", "B can move at once because A is random; A follows"),
                    (r"A = B = 0: \; \nabla_A = \nabla_B = 0", "both 0: no gradient, so nothing ever moves"),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. Why it works, and which rank

    Is a thin change enough by luck? Same task, same strips, three starting points. **Raise the rank.**
    """)
    return


@app.cell(hide_code=True)
def _(base, inputs, new_goal):
    everything = fine_tune(base, inputs, new_goal, rank=None, rate=1e-3)
    return (everything,)


@app.cell(hide_code=True)
def _():
    rank = mo.ui.slider(steps=[1, 2, 4, 8, 16, 32], value=2, label="rank", show_value=True)
    return (rank,)


@app.cell(hide_code=True)
def _(base, everything, inputs, new_goal, rank):
    _good = fine_tune(base, inputs, new_goal, rank=rank.value)
    _none = fine_tune(fresh(51), inputs, new_goal, rank=rank.value)
    _cut = [w + cut_to_rank(v - w, rank.value) for w, v in zip(base, everything["tables"], strict=True)]
    _runs = {
        1: [0.01, 0.0441, 0.0314],
        2: [0.0075, 0.0353, 0.0264],
        4: [0.0051, 0.0217, 0.019],
        8: [0.0045, 0.0158, 0.0126],
        16: [0.0045, 0.0121, 0.0085],
        32: [0.0042, 0.0101, 0.0028],
    }
    _names = ["trained base + LoRA", "untrained base + LoRA", "full training, cut to this rank"]
    _data = pd.DataFrame(
        [{"rank": r, "way": n, "error": e} for r, row in _runs.items() for n, e in zip(_names, row, strict=True)]
    )
    _chart = alt.Chart(_data).encode(
        x=alt.X("rank:Q", scale=alt.Scale(type="log", base=2, domain=[0.9, 36]), axis=alt.Axis(values=list(_runs))),
        y=alt.Y(
            "error:Q",
            scale=alt.Scale(type="log", domain=[0.002, 0.06]),
            axis=alt.Axis(values=[0.002, 0.005, 0.01, 0.02, 0.05]),
            title="error of Ann's new look",
        ),
        color=alt.Color(
            "way:N",
            scale=alt.Scale(domain=_names, range=[VIOLET, GREY, BLUE]),
            legend=alt.Legend(title=None, orient="top", columns=1, labelLimit=260),
        ),
        tooltip=["way", "rank", "error"],
    )
    _rule = alt.Chart(pd.DataFrame({"rank": [rank.value]})).mark_rule(strokeDash=[4, 4], color=VIOLET).encode(x="rank:Q")
    mo.vstack(
        [
            rank,
            mo.hstack(
                [
                    gallery(
                        [
                            (_good["snaps"][-1][1][:PIXELS], "trained base + LoRA", VIOLET),
                            (_none["snaps"][-1][1][:PIXELS], "untrained base + LoRA", GREY),
                            (forward(_cut, inputs[:PIXELS])[-1], "full training, cut to this rank", BLUE),
                        ]
                    ).style(max_width="400px"),
                    (_chart.mark_line(strokeWidth=2) + _chart.mark_point(filled=True, size=60, opacity=1) + _rule).properties(width=300, height=230),
                ],
                justify="start", align="center", gap=1, wrap=True,
            ),
            mo.md("*The chart averages 5 runs of this page's code. Training everything reaches 0.0025 on average.*"),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.callout(
                mo.md("""
                **The intuition.** Pretraining already built the parts: eyes, curves, positions. A new task mostly *re-mixes* them, and a re-mix needs
                few directions. The untrained base (grey) has no parts yet, so its thin strips must build everything, and stay far behind.
                """),
                kind="success",
            ),
            mo.md("""
            **A surprise: the full change is *not* thin.** Cut the change from full training (blue) down to rank 4 and it breaks, while LoRA at rank 4 does well.
            Many changes solve the task; LoRA searches only among the thin ones and still finds a good one.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "One example gives one pair of strips": proof(
                [
                    (r"h = W x", "one layer, one example"),
                    (r"d_i = \partial L / \partial h_i", "how the loss reacts to output i"),
                    (r"\partial L / \partial W_{ij} = d_i \, x_j", "number j of the input only touches h through W"),
                    (r"G = d \, x^\top", "a column strip times a row strip: rank 1"),
                    (r"G = d_1 x_1^\top + \ldots + d_n x_n^\top", "n examples: rank at most n"),
                    (
                        r"x_i \approx \text{alike} \; \Rightarrow \; \text{few directions}",
                        "intuition: similar examples push in similar directions",
                    ),
                ]
            ),
            "What was measured on real models": mo.md("""
            | Finding | Where |
            | :--- | :--- |
            | 200 trainable numbers reach 90% of full training's result with RoBERTa on one task (MRPC). Larger models tend to need *fewer*. | [Aghajanyan et al., 2020](https://arxiv.org/abs/2012.13255) |
            | GPT-3, SQL questions: 73.4% right with rank 1, 73.8% with rank 8, 73.5% with rank 64 (adapting $W_q$ and $W_v$, ±0.5%). | [LoRA, 2021](https://arxiv.org/abs/2106.09685) |
            | Full training on code and maths makes changes of 10 to 100 times higher rank than usual LoRA. There, low-rank LoRA learns less, but also forgets less. | [Biderman et al., 2024](https://arxiv.org/abs/2405.09673) |
            | LoRA equals full training on small and medium instruction datasets, and falls behind when the data exceeds its capacity. | [Schulman et al., 2025](https://thinkingmachines.ai/blog/lora/) |
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    tokens = mo.ui.dropdown(
        {"100 thousand": 1e5, "1 million": 1e6, "10 million": 1e7, "100 million": 1e8, "1 billion": 1e9},
        value="10 million",
        label="tokens of training answers",
    )
    return (tokens,)


@app.cell(hide_code=True)
def _(tokens):
    _per_rank = 32 * ((4096 + 4096) * 2 + (4096 + 1024) * 2 + (4096 + 14336) * 3)  # strips on all layers of Llama 3.1 8B
    _need = tokens.value / (2 * _per_rank)
    _rows = "\n".join(
        f"| **{r}** | {_per_rank * r / 1e6:,.0f} million | {'✓ enough' if r >= _need else 'too small'} |"
        for r in (1, 4, 8, 16, 32, 64, 128, 256)
    )
    mo.vstack(
        [
            mo.md("""
            ### Which rank should I use?
            **Start with 8 or 16, on all layers.** Raise it to 32 or 64 if the training loss stays clearly above what you need, and to 128 or 256 for lots of new knowledge, such as code.
            """),
            mo.hstack(
                [
                    mo.md("""
                    | Used by | Rank |
                    | :--- | ---: |
                    | mlx-lm (default) | 8 |
                    | Hugging Face PEFT (default) | 8 |
                    | LoRA paper, GPT-3 | 1 to 64: all similar |
                    | QLoRA paper, chatbots | 64 |
                    | Biderman et al., advice for code | 256 |
                    """),
                    mo.vstack([tokens, mo.md("| Rank | Numbers in the strips | Can it hold the data? |\n| ---: | ---: | :--- |\n" + _rows)]),
                ],
                justify="start", align="start", gap=2, wrap=True,
            ),
            mo.md("""
            *A rough estimate for an 8-billion model, following Schulman et al.: about 1 bit to learn per token, about 2 bits stored per number.
            Real data repeats itself, so it often needs less.*
            """),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. QLoRA: squeeze what is frozen

    The big tables never change, so store them roughly: 4 bits per number, 16 levels. **Drag the violet weight, then the largest one.**
    """)
    return


@app.cell(hide_code=True)
def _():
    from statistics import NormalDist as _Bell

    mo.ui.anywidget(Levels(nf4=NF4.tolist(), weights=[_Bell().inv_cdf((i + 0.5) / 62) for i in range(62)]))
    return


@app.cell(hide_code=True)
def _():
    bits = mo.ui.dropdown({"16 bits": 16, "4 bits": 4, "3 bits": 3, "2 bits": 2}, value="4 bits", label="frozen base stored with")
    return (bits,)


@app.cell(hide_code=True)
def _(base, bits, inputs, new_goal):
    _rough = [squeeze(w, bits.value) for w in base]
    _run = fine_tune(_rough, inputs, new_goal)
    _again = forward([squeeze(w, bits.value) for w in _run["tables"]], inputs)[-1]
    _rows = [
        ("Squeezed base", forward(_rough, inputs)[-1], ORANGE),
        ("+ strips trained on it (QLoRA)", _run["snaps"][-1][1], VIOLET),
        ("merged, then squeezed again", _again, RED),
    ]
    mo.vstack(
        [
            bits,
            *[
                mo.hstack(
                    [mo.md(f"**{name}**<br>Ann's new look: {errors(im, new_goal)[0]:.4f}<br>the others: {errors(im, new_goal)[1]:.4f}").style(width="190px"), gallery([(f, "", color) for f in by_face(im)], size=92)],
                    justify="start", align="center", gap=1,
                )
                for name, im, color in _rows
            ],
            mo.callout(
                mo.md("""
                **The strips stay precise, and repair part of the rounding while they learn.** But merge them into the table and squeeze again, and rounding
                damages the result: many of the small changes don't reach the next level.
                """),
                kind="warn",
            ) if bits.value < 16 else mo.callout(mo.md("With 16 bits, rounding is invisible: this is plain LoRA."), kind="info"),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    memory_rank = mo.ui.slider(steps=[1, 4, 8, 16, 32, 64, 128, 256], value=16, label="rank", show_value=True)
    return (memory_rank,)


@app.cell(hide_code=True)
def _(memory_rank):
    _all, _linear, _strips = 8.03, 6.98, 2.62e-3 * memory_rank.value  # billions of numbers, Llama 3.1 8B
    _parts = [
        ("Train everything", "frozen or old weights", 2 * _all), ("Train everything", "gradients and Adam's memory", 6 * _all),
        ("LoRA", "frozen or old weights", 2 * _all), ("LoRA", "strips, with theirs", 16 * _strips),
        ("QLoRA", "frozen or old weights", _linear * 4.127 / 8 + 2 * (_all - _linear)), ("QLoRA", "strips, with theirs", 16 * _strips),
    ]  # fmt: skip
    _data = pd.DataFrame(_parts, columns=["method", "part", "GB"])
    _total = _data.groupby("method", sort=False)["GB"].sum()
    _order = list(_total.index)
    _x = alt.X("GB:Q", title="memory (GB)", scale=alt.Scale(domain=[0, 72]))
    _y = alt.Y("method:N", sort=_order, title=None)
    _bars = (
        alt.Chart(_data)
        .mark_bar(size=24, stroke="white", strokeWidth=1)
        .encode(
            x=_x,
            y=_y,
            tooltip=["method", "part", alt.Tooltip("GB:Q", format=".1f")],
            color=alt.Color(
                "part:N",
                scale=alt.Scale(
                    domain=["frozen or old weights", "gradients and Adam's memory", "strips, with theirs"],
                    range=[GREY, BLUE, VIOLET],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            order=alt.Order("part:N", sort="ascending"),
        )
    )
    _text = alt.Chart(_total.reset_index()).mark_text(align="left", dx=6).encode(x=_x, y=_y, text=alt.Text("GB:Q", format=".1f"))
    mo.vstack(
        [
            mo.md("### What it saves\nMemory for the numbers of an 8-billion model (Llama 3.1 8B) during training."),
            memory_rank,
            (_bars + _text).properties(width=480, height=120),
            mo.md(
                "*Counted, not measured: 16-bit weights, gradients and Adam; 32-bit strips on all layers; word tables stay at 16 bits. The network's intermediate results come on top.*"
            ),
            mo.accordion(
                {
                    "The three tricks of the QLoRA paper": mo.md("""
                    | Trick | What it does | Why |
                    | :--- | :--- | :--- |
                    | **NF4** | 16 levels placed so that equally many bell-curve weights land on each | trained weights are roughly bell-shaped |
                    | **Double quantization** | every 64 weights share a 32-bit scale: 32/64 = 0.5 bits extra per weight. Squeeze the scales to 8 bits too, 256 at a time: 8/64 + 32/(64·256) = 0.127 bits | saves 0.37 bits per weight |
                    | **Paged optimizers** | move Adam's memory to the CPU during short peaks | no crash on long texts |

                    To compute, each table is unpacked to 16 bits, used, and thrown away. Gradients flow *through* the frozen tables but change only the strips.
                    In the [paper](https://arxiv.org/abs/2305.14314), NF4 with double quantization matched 16-bit LoRA; squeezing without fine-tuning did not.
                    """)
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. Break it

    LoRA fails quietly: no error message, just a bad model. **Pick a training mistake**, look at the damage, and drag through the run to see when it happened.
    """)
    return


@app.cell(hide_code=True)
def _():
    MISTAKES = {
        "None: a healthy run": ({}, "The reference: rank 8, learning rate 0.01, scale 1, all layers, with reminders."),
        "Learning rate 10 times too high": ({"rate": 0.1}, "**Collapse.** Steps jump across the valley of section 2. The faces dissolve, even those with reminders. *Repair: lower it until the loss falls smoothly, or warm it up.*"),
        "Learning rate 100 times too low": ({"rate": 1e-4}, "**Hardly any learning.** Easily mistaken for \"rank too low\". *Repair: LoRA usually wants a rate about 10 times higher than full training does.*"),
        "Scale 20 instead of 1": ({"scale": 20.0}, "**Rough and forgetful.** The scale multiplies every step of the strips. Easy to do when you copy settings between libraries (section 6). *Repair: check whether the setting is α or α/r.*"),
        "Both strips start at 0": ({"start_a": 0.0}, "**Nothing happens at all**, at any learning rate: section 2's proof. *Repair: A random, B zero.*"),
        "Both strips start random": ({"start_b": 0.3}, "**Broken before step 1.** Training first has to undo a random change, and never quite gets there. *Repair: B zero.*"),
        "Only 40 pixels shown": ({"shown": 40}, "**Memorised, not learned.** The error of the shown pixels falls almost to 0, while Ann hardly changes. *Repair: more examples, fewer steps, and always watch data you didn't train on.*"),
        "No reminders of the others": ({"remind": 0.0}, "**Forgetting.** Ann is perfect, the others are ruined, and Ann's error alone will never tell you. *Repair: mix in old data, fewer steps, test old skills.*"),
        "Strips only on the last layer": ({"layers": (2,)}, "**Wrong place.** The last layer can only re-weigh finished parts. *Repair: all layers. In Schulman et al.'s tests on language models, strips on the attention layers alone did worse than on the MLP layers alone.*"),
        "Rank 1": ({"rank": 1}, "**Too thin for this task**, but look how far it gets with 4% of the numbers. *Repair: raise the rank until the gain stops.*"),
    }  # fmt: skip
    mistake = mo.ui.dropdown(list(MISTAKES), value="Learning rate 10 times too high", label="mistake")
    return MISTAKES, mistake


@app.cell(hide_code=True)
def _(MISTAKES, base, inputs, mistake, new_goal):
    _settings, _why = MISTAKES[mistake.value]
    _run = fine_tune(base, inputs, new_goal, **_settings)
    mo.vstack(
        [
            mistake,
            mo.ui.anywidget(replay(_run, new_goal, shown="shown" in _settings)),
            mo.callout(
                mo.md(_why + f"\n\nFinal error: Ann {_run['new']:.4f}, the others {_run['old']:.4f}."),
                kind="danger" if _settings else "success",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Trained well, applied wrongly
    Here is a healthy adapter. It is only a *difference*, so it needs the right strength and exactly the right base. **Drag the strength, then swap the base.**
    """)
    return


@app.cell(hide_code=True)
def _(base, inputs, new_goal, twin):
    _run = fine_tune(base, inputs, new_goal)
    _bases = {
        "Its own base": base,
        "Its base in 4 bits": [squeeze(w, 4) for w in base],
        "A twin that draws the same faces": twin,
    }

    def _look(dose, name):
        image = forward(add_strips(_bases[name], _run["a"], _run["b"], dose), inputs)[-1]
        new, old = errors(image, new_goal)
        if name.startswith("A twin"):
            why = (
                "Off, the twin draws exactly the same faces." if dose == 0
                else "<b>Same skills, other wiring.</b> The twin draws the same faces, but its inner numbers are in another order. An adapter fits one exact base, not one that behaves alike."
            )  # fmt: skip
        elif dose < 0:
            why = "<b>Subtracted.</b> This removes a merged adapter. On a clean base it does harm."
        elif dose == 0:
            why = "<b>Off.</b> The old model, untouched: the adapter is a separate small file."
        elif dose <= 0.7:
            why = "<b>Too weak.</b> The new look is only half there."
        elif dose <= 1.2:
            why = "<b>Right strength.</b>" + (
                " But the base was rounded after training, so it isn't quite the one the strips know. Train on the squeezed base instead."
                if "4 bits" in name
                else ""
            )
        else:
            why = "<b>Too strong.</b> At 2, this is what happens when you merge the adapter and then load it once more on top, or use twice the scale it was trained with."
        return [picture(f) for f in by_face(image)], f"{why}<br>Error: Ann {new:.4f}, the others {old:.4f}."

    mo.ui.anywidget(Bench(_look, list(_bases)))
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "### Why the scale has a rank in it\nLibraries set $s = \\alpha / r$, so you can change the rank without retuning. That overdoes it at high ranks."
            ),
            proof(
                [
                    (r"B_1 = -\eta \, s \, G A^\top", "the first step: only B moves; η is the learning rate"),
                    (
                        r"\text{gain} \approx \eta \, s^2 \, |G A^\top|^2",
                        "a small step improves the loss by rate × squared gradient",
                    ),
                    (r"|G A^\top|^2 = |G|^2 \cdot r / n", "on average, for random A with r lines, n columns, variance 1/n"),
                    (r"\text{gain} \approx \eta \, |G|^2 s^2 r / n", "so what matters is s²r"),
                    (r"s = \alpha / r: \quad s^2 r = \alpha^2 / r", "rank 64 starts 8 times slower than rank 8"),
                    (r"s = \alpha / \sqrt{r}: \quad s^2 r = \alpha^2", "the same start for every rank: called rsLoRA"),
                ]
            ),
            mo.md("*For plain gradient descent. Adam rescales its steps, which hides part of this effect.*"),
            mo.accordion(
                {
                    "Checklist: symptom, cause, repair": mo.md("""
                    | You see | Likely cause | Repair |
                    | :--- | :--- | :--- |
                    | loss jumps or becomes NaN | learning rate or scale too high | lower it, warm up, clip gradients |
                    | loss doesn't move | both strips 0, strips frozen, rate too low | check which numbers are trainable |
                    | training loss great, new examples bad | too few examples, too many steps | stop earlier, more data, some dropout |
                    | new skill fine, old skills gone | no old data, too many steps | mix in old data, lower the adapter's strength |
                    | training loss stays high | rank too low, too few layers | all layers first, then a higher rank |
                    | nonsense after loading | other base model or version | store the base's exact name with the adapter |
                    | overdone answers after merging | merged *and* loaded, or wrong scale | merge once, into a clean copy |
                    | worse after exporting to 4 bits | squeezed again after merging | keep the adapter separate, or merge in 16 bits |
                    | chat model answers strangely | other chat template than in training | use the same template for both |
                    """),
                    "Variants that repair a weakness": mo.md("""
                    | Variant | Weakness | Idea |
                    | :--- | :--- | :--- |
                    | [LoRA+](https://arxiv.org/abs/2402.12354) | A and B learn at unequal speeds | a higher learning rate for B |
                    | [rsLoRA](https://arxiv.org/abs/2312.03732) | high ranks learn slowly | scale α/√r |
                    | [DoRA](https://arxiv.org/abs/2402.09353) | some accuracy gap to full training | learn length and direction of the weights separately |
                    | [PiSSA](https://arxiv.org/abs/2404.02948) | slow start from random and zero | start the strips with the base's own strongest directions |
                    | [LoftQ](https://arxiv.org/abs/2310.08659) | a squeezed base starts out damaged | start the strips so that they undo the rounding |

                    LoRA can also add strong new directions that the base never had. Shuttleworth et al. link these [intruder dimensions](https://arxiv.org/abs/2410.21228) to forgetting.
                    """),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    MLX = dedent(r'''
    """LoRA and QLoRA from scratch in MLX: teach a small network one new thing."""

    import math

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten


    class LoRALinear(nn.Module):
        """A frozen layer plus two thin, trainable strips."""

        def __init__(self, base, rank=8, alpha=16.0):
            super().__init__()
            outputs, inputs = base.weight.shape
            if isinstance(base, nn.QuantizedLinear):  # 4-bit numbers are packed into 32-bit ones
                inputs = inputs * 32 // base.bits
            self.base = base
            self.scale = alpha / rank
            self.lora_a = mx.random.normal((inputs, rank)) / math.sqrt(inputs)  # random
            self.lora_b = mx.zeros((rank, outputs))  # zero: the first answers don't change

        def __call__(self, x):
            return self.base(x) + self.scale * (x @ self.lora_a) @ self.lora_b

        def merge(self):
            """One ordinary layer with the change added in. Never squeezes it to 4 bits again."""
            weight, base = self.base.weight, self.base
            if isinstance(base, nn.QuantizedLinear):
                weight = mx.dequantize(
                    weight, base.scales, base.biases, base.group_size, base.bits, mode=base.mode
                )
            layer = nn.Linear(self.lora_a.shape[0], self.lora_b.shape[1], bias="bias" in base)
            layer.weight = weight + self.scale * (self.lora_a @ self.lora_b).T
            if "bias" in base:
                layer.bias = base.bias
            return layer


    def swap_layers(model, kinds, change):
        """Replace every layer of the given kinds."""
        leaves = model.leaf_modules()
        swapped = [
            (name, change(layer))
            for name, layer in tree_flatten(leaves, is_leaf=nn.Module.is_module)
            if isinstance(layer, kinds)
        ]
        model.update_modules(tree_unflatten(swapped))


    def add_lora(model, rank=8, alpha=16.0):
        model.freeze()  # first freeze everything...
        swap_layers(
            model, (nn.Linear, nn.QuantizedLinear), lambda layer: LoRALinear(layer, rank, alpha)
        )  # ...then add strips, which are new and so trainable


    def merge_lora(model):
        swapped = [
            (name, layer.merge())
            for name, layer in model.named_modules()
            if isinstance(layer, LoRALinear)
        ]
        model.update_modules(tree_unflatten(swapped))


    def loss(model, x, y):
        return nn.losses.mse_loss(model(x), y)


    def train(model, x, y, steps, learning_rate):
        optimizer = optim.Adam(learning_rate=learning_rate)
        step = nn.value_and_grad(model, loss)  # only for trainable numbers
        for _ in range(steps):
            value, grads = step(model, x, y)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)  # MLX is lazy: do the work now
        return value.item()


    def count(tree):
        return sum(v.size for _, v in tree_flatten(tree))


    if __name__ == "__main__":
        mx.random.seed(0)
        x = mx.linspace(-1, 1, 256)[:, None]
        waves = mx.concatenate([mx.sin(x * k) for k in range(1, 65)], axis=1)
        old, new = mx.sin(6 * x), mx.sin(6 * x) + 0.5 * mx.sin(15 * x)

        model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
        print(f"pretraining error  {train(model, waves, old, 400, 1e-3):.1e}")

        nn.quantize(model, group_size=64, bits=4, class_predicate=lambda _, m: isinstance(m, nn.Linear))
        # Leave out the line above for plain LoRA. The rest stays the same.
        add_lora(model, rank=4, alpha=8.0)
        print(f"trainable numbers  {count(model.trainable_parameters()):,}")
        print(f"before             {nn.losses.mse_loss(model(waves), new).item():.1e}")
        print(f"after QLoRA        {train(model, waves, new, 400, 3e-3):.1e}")

        mx.save_safetensors("adapter.safetensors", dict(tree_flatten(model.trainable_parameters())))
        answer = model(waves)
        merge_lora(model)
        print(f"merged, difference {mx.abs(model(waves) - answer).max().item():.1e}")
    ''').strip()

    def part(*names):
        """Whole classes and functions of the file, by name."""
        blocks = MLX.split("\n\n\n")
        return (
            "```python\n"
            + "\n\n\n".join(b for n in names for b in blocks if b.startswith((f"class {n}(", f"def {n}(", f"if {n}")))
            + "\n```"
        )

    return MLX, part


@app.cell(hide_code=True)
def _(MLX, part):
    mo.vstack(
        [
            mo.md("""
            ## 6. In MLX

            [MLX](https://github.com/ml-explore/mlx) is Apple's framework for training on a Mac. It can't run in a browser, so this code is only shown here.
            """),
            mo.ui.tabs(
                {
                    "The layer": mo.md("MLX stores inputs as rows, so the order is `x @ A @ B`.\n\n" + part("LoRALinear")),
                    "Freeze, then add": mo.md(
                        "The order matters: freeze first, then add the strips. For QLoRA, squeeze the base before that.\n\n"
                        + part("add_lora", "swap_layers")
                    ),
                    "Train": mo.md(
                        "`nn.value_and_grad` returns gradients for trainable numbers only, so an ordinary training loop is enough.\n\n"
                        + part("train", "__name__ ==")
                    ),
                    "Merge": mo.md(
                        "The merged layer stays unsqueezed, for the reason you saw in section 4.\n\n" + part("merge_lora")
                    ),
                }
            ),
            mo.download(MLX.encode(), filename="lora_mlx.py", label="Download lora_mlx.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "### A real language model, with mlx-lm\nThe `mlx-lm` package has all of this built in. A base that is already squeezed turns LoRA into QLoRA by itself. (MLX's usual 4-bit format has evenly spaced levels, not NF4.)"
            ),
            mo.ui.tabs(
                {
                    "Data": mo.md("""
                    A folder with `train.jsonl` and `valid.jsonl`, one example per line:

                    ```json
                    {"messages": [{"role": "user", "content": "Pack: tiger, lamp, river"}, {"role": "assistant", "content": "TIGER + LAMP + RIVER = packed!"}]}
                    ```
                    """),
                    "Settings": mo.md("""
                    Rank and scale can only be set in a file, here `lora.yaml`:

                    ```yaml
                    lora_parameters:
                      keys: ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
                      rank: 8
                      scale: 2.0      # multiplies B·A directly: alpha / rank, not alpha
                      dropout: 0.0
                    ```

                    **The classic trap:** PEFT asks for `lora_alpha` and divides by the rank; mlx-lm multiplies by `scale` as it is.
                    Copy `alpha = 16` as `scale: 16` at rank 8 and the change is 8 times too strong. (mlx-lm's default is 20, together with a low learning rate of 0.00001.)
                    """),
                    "Run": mo.md("""
                    ```bash
                    pip install "mlx-lm[train]"

                    mlx_lm.lora --model mlx-community/SmolLM-135M-Instruct-4bit \\
                        --train --data data --config lora.yaml \\
                        --num-layers -1 --batch-size 4 --iters 600 \\
                        --learning-rate 1e-4 --mask-prompt --adapter-path adapters
                    ```

                    `--num-layers -1` adapts all blocks (the default is the last 16). `--mask-prompt` learns from the answers only, not the questions.
                    Short of memory? Smaller `--batch-size`, or `--grad-checkpoint`.
                    """),
                    "Use or merge": mo.md("""
                    ```bash
                    mlx_lm.generate --model mlx-community/SmolLM-135M-Instruct-4bit \\
                        --adapter-path adapters --prompt "Pack: tiger, lamp, river"

                    mlx_lm.fuse --model mlx-community/SmolLM-135M-Instruct-4bit \\
                        --adapter-path adapters --save-path merged --dequantize
                    ```

                    Without `--dequantize`, `fuse` squeezes the merged model to 4 bits **again**, the red row of section 4. Compare its answers before you use it.
                    """),
                }
            ),
            mo.md(
                "*Tested with MLX 0.33 and mlx-lm 0.32 on a Linux CPU: `lora_mlx.py` as shown, and the mlx-lm commands on a tiny untrained model. Not run on a Mac or with SmolLM.*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def merge(W, A, B, scale):
            # W: frozen table (m x n), B: m x r, A: r x n. Return the merged table.
            W += A @ B        # two mistakes and a trap are hiding here
            return W
        """).strip(),
        language="python",
        debounce=True,
    )
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _w, _a, _b = np.arange(12.0).reshape(3, 4), np.array([[1.0, 0, -1, 2], [0, 1, 1, 0]]), np.array([[1.0, 0], [0, 2], [1, 1]])
    _keep, _tables = _w, [_w.copy() for _ in range(3)]
    try:
        _got = run_reader_code(
            editor.value, "merge", [(_tables[0], _a, _b, 1.0), (_tables[1], _a, _b, 0.5), (_tables[2], _a, _b * 0, 3.0)]
        )
        _good = [
            (np.allclose(_got[0], _keep + _b @ _a), "strips in the right order: column strips times row strips"),
            (np.allclose(_got[1], _keep + 0.5 * _b @ _a), "the scale is used"),
            (np.allclose(_got[2], _keep), "with B = 0 nothing changes"),
            (all(np.array_equal(t, _keep) for t in _tables), "the base itself is not modified (or the next merge comes on top)"),
        ]
        _ok = all(g for g, _ in _good)
        _say = ("**All right.**" if _ok else "**Not yet.**") + "\n\n" + "\n".join(f"- {'✓' if g else '✗'} {t}" for g, t in _good)
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        _ok, _say = False, f"{type(error).__name__}: {error}"
    mo.vstack(
        [
            mo.md("## Your turn\nRepair the merge. Click outside the box to test it."),
            editor,
            mo.callout(mo.md(_say), kind="success" if _ok else "warn"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What went wrong?",
            left=[
                "The loss never changes, at any learning rate",
                "New task perfect, old skills gone",
                "The faces dissolve during training",
                "Perfect adapter, nonsense on another model",
                "Good adapter, worse after merging into 4 bits",
            ],
            right=[
                "both strips started at 0",
                "no old examples in the training data",
                "learning rate or scale too high",
                "an adapter fits one exact base",
                "small changes were rounded away",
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
            - Methods: [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314).
            - Why and which rank: [Aghajanyan et al.](https://arxiv.org/abs/2012.13255), [Biderman et al.](https://arxiv.org/abs/2405.09673), [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/).
            - Code and settings: [mlx-lm's guide](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md), [PEFT's reference](https://huggingface.co/docs/peft/package_reference/lora).

            **Limits.** The network here has 8,256 numbers, so rank 8 already trains a third of it; in a large model it would be below 1%. Its best rank and
            learning rate don't carry over to language models, but the ways to fail do. In this toy, LoRA forgets about as much as full training;
            in Biderman et al.'s tests on language models it forgot less. 4-bit tables are imitated by rounding.
            """)
        }
    )
    return


if __name__ == "__main__":
    app.run()
