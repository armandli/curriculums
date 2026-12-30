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
# title = "FlashAttention and FlexAttention"
# summary = "Run attention tile by tile, forward and backward, and see why each optimization exists."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="FlashAttention and FlexAttention")

with app.setup:
    import html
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

    # One meaning per colour, everywhere: blue = multiplying, orange = softmax, violet = moving data,
    # green = finished results, grey = waiting in big memory, red = wrong or wasted.
    GREY, BLUE, ORANGE, VIOLET, GREEN, RED = (
        "#8a8f98", "#257de0", "#e8650a", "#8b5cf6", "#0f9d76", "#e5383b",
    )  # fmt: skip

    WORDS = [
        "all", "day", "long", "the", "warm", "mat", "was", "taken",
        "because", "the", "cat", "slept", "on", "it", "and", "purred",
    ]  # fmt: skip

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
    const C = { grey: "#8a8f98", mul: "#257de0", soft: "#e8650a", move: "#8b5cf6", out: "#0f9d76", bad: "#e5383b" };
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
def traffic(n, d, m):
    """Numbers moved to and from big memory in one forward pass, one head, with room for m on chip."""
    wide = max(m // (4 * d), 1)
    passes = math.ceil(n / wide)
    return {
        "standard": 4 * n * d + 4 * n * n,
        "columns": 2 * n * d + passes * (3 * n * d + 4 * n),  # K, V once; Q, O, m, sum in every pass
    }


@app.function(hide_code=True)
def tile_frames(order, n=16, d=2, b=4):
    """Every step of a walk over the score table: what is loaded, what is on chip, what is written."""
    frames, moved, t, names = [], 0, n // b, "₁₂₃₄"
    if order == "standard":
        for text, load, store, count, stage in (
            ("Multiply Q by K: the whole table S goes to big memory.", ["Q", "K"], ["S"], 2 * n * d + n * n, 1),
            ("Read S back, apply softmax, write the table P.", ["S"], ["P"], 2 * n * n, 2),
            ("Read P back, multiply by V, write O.", ["P", "V"], ["O"], n * n + 2 * n * d, 3),
        ):
            moved += count
            frames.append({"text": text, "load": load, "store": store, "chip": [], "moved": moved, "tile": None, "stage": stage})
        return frames
    for a in range(t):
        for c in range(t):
            i, j = (c, a) if order == "columns" else (a, c)
            load, store = [], []
            if order == "columns":
                if c == 0:
                    load += [f"K{names[j]}", f"V{names[j]}"]
                    moved += 2 * b * d
                load += [f"Q{names[i]}", f"O{names[i]}", f"m{names[i]}", f"ℓ{names[i]}"]
                store += [f"O{names[i]}", f"m{names[i]}", f"ℓ{names[i]}"]
                moved += b * d + 2 * (b * d + 2 * b)
                text = "K and V stay; the half-finished output O comes in and goes out again."
            else:
                if c == 0:
                    load.append(f"Q{names[i]}")
                    moved += b * d
                load += [f"K{names[j]}", f"V{names[j]}"]
                moved += 2 * b * d
                text = "Q and the half-finished output O stay on chip; only K and V come in."
                if c == t - 1:
                    store += [f"O{names[i]}", f"L{names[i]}"]
                    moved += b * d + b
                    text = "Last tile of the row: O is finished and written once."
            chip = [f"Q{names[i]}", f"K{names[j]}", f"V{names[j]}", f"O{names[i]}", f"m{names[i]}", f"ℓ{names[i]}"]
            frames.append({"text": text, "load": load, "store": store, "chip": chip, "moved": moved, "tile": [i, j], "stage": 0})
    return frames


@app.function(hide_code=True)
def run_row(scores, values, mode, size=4):
    """Online softmax for one row. Returns the state after each tile."""
    slack = 8 * math.log(2) if mode == "FA-4" else 0
    m, total, out, scalings, frames = -math.inf, 0.0, 0.0, 0, []
    for start in range(0, len(scores), size):
        s, v = scores[start : start + size], values[start : start + size]
        old, top = m, max(m, *s)
        jump = top - m > slack
        m = top if jump else m
        fix = math.exp(old - m)
        p = [math.exp(x - m) for x in s]
        new_total = fix * total + sum(p)
        gained = sum(a * b for a, b in zip(p, v, strict=True))
        if mode == "FA-1":
            out = (fix * total * out + gained) / new_total
            scalings += 2
        else:
            out = fix * out + gained
            scalings += start > 0 and (mode == "FA-2" or jump)
        total = new_total
        done = start + size >= len(scores)
        if done and mode != "FA-1":
            scalings += 1
        frames.append({
            "m": m, "total": total, "out": out, "fix": fix, "jump": jump and start > 0, "scalings": int(scalings),
            "weights": [math.exp(x - m) for x in scores[: start + size]],
            "answer": out if mode == "FA-1" else out / total,
        })  # fmt: skip
    return frames


@app.function(hide_code=True)
def schedule(mode, multiply, exponent, tiles=4):
    """A cycle model of one worker: when the multiplier and the exponential unit are busy.

    Each tile needs S = QK (half of `multiply`), then softmax, then O = PV (the other half).
    """
    groups = 2 if mode in ("pingpong", "both") else 1
    ahead = mode in ("pipeline", "both")
    free = {"multiply": 0.0, "exponent": 0.0}
    done, plan, queue = {}, [], [[] for _ in range(groups)]
    for g in range(groups):
        for j in range(tiles):
            before = [("S", j - 1), ("E", j - 1)] if ahead else [("O", j - 1)]
            jobs = [("S", j, before)]
            if ahead and j:  # S of this tile is issued before O of the last one
                jobs.append(("O", j - 1, [("E", j - 1), ("O", j - 2)]))
            jobs.append(("E", j, [("S", j), ("E", j - 1)]))
            if not ahead:
                jobs.append(("O", j, [("E", j)]))
            queue[g] += jobs
        if ahead:
            queue[g].append(("O", tiles - 1, [("E", tiles - 1), ("O", tiles - 2)]))
    while any(queue):
        best = None
        for g in range(groups):
            seen = set()
            for job in queue[g]:
                kind, j, needs = job
                unit = "exponent" if kind == "E" else "multiply"
                if unit in seen:  # one unit takes a group's jobs in order
                    continue
                seen.add(unit)
                if any(n[1] >= 0 and (g, *n) not in done for n in needs):
                    continue
                ready = max([done[(g, *n)] for n in needs if n[1] >= 0], default=0.0)
                start = max(ready, free[unit])
                if best is None or (start, ready, g) < best[:3]:
                    best = (start, ready, g, job, unit)
        start, _, g, job, unit = best
        kind, j, _ = job
        end = start + (exponent if kind == "E" else multiply / 2)
        free[unit] = done[(g, kind, j)] = end
        queue[g].remove(job)
        plan.append({"group": g, "kind": kind, "tile": j, "start": start, "end": end})
    length = max(p["end"] for p in plan)
    return plan, length, groups * tiles * multiply / length


@app.function(hide_code=True)
def hand_out(costs, workers):
    """Give each job, in order, to the worker that is free first."""
    free, plan = [0] * workers, []
    for name, cost in costs:
        w = free.index(min(free))
        plan.append((name, w, free[w], free[w] + cost))
        free[w] += cost
    return plan, max(free)


@app.function(hide_code=True)
def to_fp8(x):
    """Round to the e4m3 format: 4 exponent bits, 3 mantissa bits, largest value 448."""
    x = np.clip(x, -448, 448)
    with np.errstate(divide="ignore"):
        power = np.maximum(np.floor(np.log2(np.abs(x))), -6)
    step = 2.0 ** (power - 3)
    return np.round(x / step) * step


@app.function(hide_code=True)
def through_fp8(x, block=None):
    """Scale to the FP8 range, round, and scale back: one scale per tensor, or one per block of rows."""
    out = np.empty_like(x)
    size = block or len(x)
    for i in range(0, len(x), size):
        part = x[i : i + size]
        scale = np.abs(part).max() / 448
        out[i : i + size] = to_fp8(part / scale) * scale
    return out


@app.function(hide_code=True)
def spinner(d, seed=0):
    """A random rotation: a Hadamard matrix with random signs."""
    h = np.ones((1, 1))
    while len(h) < d:
        h = np.block([[h, h], [h, -h]])
    return np.random.default_rng(seed).choice([-1, 1], d)[:, None] * h / math.sqrt(d)


@app.function(hide_code=True)
def exp2_poly(degree):
    """Coefficients p0 = 1, p1, ... for 2^x on [0, 1), smallest largest relative error (Lawson's method)."""
    x = (1 - np.cos(np.pi * (np.arange(400) + 0.5) / 400)) / 2
    target, w = 2.0**x, np.ones(400)
    powers = np.stack([x**i for i in range(1, degree + 1)], axis=1)
    for _ in range(60):
        r = np.sqrt(w) / target
        p = np.linalg.lstsq(powers * r[:, None], (target - 1) * r, rcond=None)[0]
        w *= np.abs((powers @ p + 1) / target - 1) + 1e-12
        w /= w.max()
    return np.concatenate([[1.0], p])


@app.class_definition(hide_code=True)
class TileWalk(anywidget.AnyWidget):
    """Walk through the score table and count what crosses between big and on-chip memory."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const bar = document.createElement("div"), nav = document.createElement("div"), say = document.createElement("div");
      bar.className = nav.className = "bar"; say.className = "say";
      const svg = make("svg", { viewBox: "0 0 740 330", class: "fa-walk" });
      root.append(bar, svg, say, nav); el.append(root);
      const save = (k, v) => { model.set(k, v); model.save_changes(); };
      const names = { standard: "Standard: whole tables", columns: "FlashAttention: column by column", rows: "FlashAttention-2: row by row" };
      const modes = Object.entries(names).map(([k, t]) => {
        const b = button(t, () => { stop(); model.set("step", 0); save("mode", k); }); bar.append(b); return [k, b]; });
      let timer = null;
      const stop = () => { clearInterval(timer); timer = null; play.textContent = "Play"; };
      const last = () => model.get("frames")[model.get("mode")].length - 1;
      const go = d => save("step", clamp(model.get("step") + d, 0, last()));
      const back = button("← Back", () => { stop(); go(-1); }), next = button("Next →", () => { stop(); go(1); });
      const play = button("Play", () => {
        if (timer) return stop();
        if (model.get("step") === last()) save("step", 0);
        play.textContent = "Pause";
        timer = setInterval(() => model.get("step") < last() ? go(1) : stop(), 650);
      });
      nav.append(back, next, play);
      const X = 236, Y = 34, U = 15.5;
      const chipbox = (x, y, name, color, on) => {
        const g = make("g", { opacity: on ? 1 : .4 });
        g.append(make("rect", { x, y, width: 38, height: 24, rx: 5, fill: color, "fill-opacity": on ? .22 : .08, stroke: color }),
          make("text", { x: x + 19, y: y + 17, "text-anchor": "middle", class: "big", style: "font-size:13px" }, name));
        return g;
      };
      const draw = () => {
        const mode = model.get("mode"), i = model.get("step"), all = model.get("frames"), f = all[mode][i];
        modes.forEach(([k, b]) => b.setAttribute("aria-pressed", k === mode));
        back.disabled = i === 0; next.disabled = i === last();
        svg.replaceChildren(make("text", { x: 8, y: 16, class: "big" }, "Big memory"),
          make("text", { x: X, y: 16, class: "big" }, mode === "standard" ? (i ? (i === 1 ? "P = softmax(S)" : "O = P V") : "S = Q K") : "The table: 16 × 16 words"),
          make("text", { x: 560, y: 16, class: "big" }, "On chip"));
        // Big memory: four blocks of each list, plus the tables in standard mode.
        const sub = "₁₂₃₄", has = (list, n) => list.some(v => v === n || v === n[0]);
        ["Q", "K", "V", "O"].forEach((n, r) => [...sub].forEach((s, c) => {
          const inn = has(f.load, n + s), out = has(f.store, n + s);
          svg.append(chipbox(8 + c * 42, 30 + r * 32, n + s, inn || out ? C.move : C.grey, inn || out));
        }));
        if (mode === "standard") ["S", "P"].forEach((n, k) => {
          const on = f.load.includes(n) || f.store.includes(n), x = 8 + k * 84, there = k === 0 || i > 0;
          svg.append(make("rect", { x, y: 164, width: 78, height: 78, rx: 5, fill: on ? C.move : C.grey, "fill-opacity": on ? .3 : .08,
            stroke: on ? C.move : C.grey, opacity: there ? 1 : .3 }),
            make("text", { x: x + 39, y: 208, "text-anchor": "middle", class: "big", opacity: there ? 1 : .3 }, n));
        }); else {
          const l = mode === "rows" ? "L" : "m ℓ", on = f.store.some(v => "Lmℓ".includes(v[0]));
          svg.append(make("rect", { x: 8, y: 164, width: 164, height: 24, rx: 5, fill: on ? C.move : C.grey, "fill-opacity": on ? .22 : .08, stroke: on ? C.move : C.grey }),
            make("text", { x: 90, y: 181, "text-anchor": "middle" }, `${l}: a few numbers per row`),
            make("text", { x: 8, y: 212 }, "no S and no P: never stored"));
        }
        // The table.
        const seen = new Set(all[mode].slice(0, i).filter(q => q.tile).map(q => q.tile.join()));
        for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
          const now = f.tile && f.tile[0] === r && f.tile[1] === c, done = seen.has(`${r},${c}`);
          const full = mode === "standard";
          svg.append(make("rect", { x: X + c * 4 * U + 1, y: Y + r * 4 * U + 1, width: 4 * U - 2, height: 4 * U - 2, rx: 4,
            fill: now || full ? (i === 1 && full ? C.soft : C.mul) : done ? C.out : C.grey, "fill-opacity": now ? .75 : full ? .3 : done ? .22 : .07,
            stroke: now ? C.mul : C.grey, "stroke-opacity": now ? 1 : .35 }));
          if (now) svg.append(make("text", { x: X + (c * 4 + 2) * U, y: Y + (r * 4 + 2) * U + 5, "text-anchor": "middle", style: "fill:#fff;font-weight:700" }, "S, P, O"));
        }
        svg.append(make("text", { x: X + 8 * U, y: Y + 16 * U + 18, "text-anchor": "middle" }, "columns: K and V blocks 1 to 4"),
          make("text", { x: X - 8, y: Y + 8 * U, "text-anchor": "middle", transform: `rotate(-90 ${X - 8} ${Y + 8 * U})` }, "rows: Q and O blocks"));
        // On chip.
        svg.append(make("rect", { x: 552, y: 26, width: 180, height: 130, rx: 10, class: "box", stroke: C.grey }));
        if (f.chip.length) f.chip.forEach((n, k) => svg.append(chipbox(566 + (k % 3) * 54, 44 + Math.floor(k / 3) * 44, n, f.load.includes(n) ? C.move : C.out, true)));
        else ["pieces of the", "whole tables,", "coming and going"].forEach((t, k) => svg.append(make("text", { x: 642, y: 78 + k * 20, "text-anchor": "middle" }, t)));
        svg.append(make("text", { x: 552, y: 176 }, f.chip.length ? "violet: loaded · green: stayed" : ""));
        // Totals.
        svg.append(make("text", { x: 552, y: 206, class: "big" }, "Numbers moved"));
        Object.keys(names).forEach((k, r) => {
          const end = all[k].at(-1).moved, v = k === mode ? f.moved : end, y = 216 + r * 34;
          svg.append(make("rect", { x: 552, y, width: 180 * end / 1152, height: 14, rx: 3, fill: C.move, "fill-opacity": .16 }),
            make("rect", { x: 552, y, width: 180 * v / 1152, height: 14, rx: 3, fill: C.move, "fill-opacity": k === mode ? .9 : .3 }),
            make("text", { x: 552, y: y + 27 }, `${{ standard: "standard", columns: "column by column", rows: "row by row" }[k]}: ${v}`));
        });
        say.textContent = `Step ${i + 1} of ${last() + 1}. ${f.text}`;
      };
      const off = listen(model, ["step", "mode"], draw);
      return () => { stop(); off(); };
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    frames = traitlets.Dict().tag(sync=True)
    mode = traitlets.Unicode("columns").tag(sync=True)
    step = traitlets.Int(0).tag(sync=True)

    def __init__(self, **kwargs):
        frames = {k: tile_frames(k) for k in ("standard", "columns", "rows")}
        super().__init__(frames=frames, **kwargs)


@app.class_definition(hide_code=True)
class RowSoftmax(anywidget.AnyWidget):
    """One row of scores, to drag, turned into an average tile by tile."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const bar = document.createElement("div"), say = document.createElement("div");
      bar.className = "bar"; say.className = "say";
      const svg = make("svg", { viewBox: "0 0 740 372", class: "fa-row" });
      root.append(bar, svg, say); el.append(root);
      const save = (k, v) => { model.set(k, v); model.save_changes(); };
      const names = { "FA-1": "divide after every tile (FA-1)", "FA-2": "divide once, at the end (FA-2)", "FA-4": "also skip small rescales (FA-4)" };
      const go = d => save("tile", clamp(model.get("tile") + d, 0, 3));
      const back = button("← Tile", () => go(-1)), next = button("Next tile →", () => go(1));
      bar.append(back, next);
      const modes = model.get("modes").map(k => { const b = button(names[k], () => save("mode", k)); bar.append(b); return [k, b]; });
      const art = make("g"), dots = make("g"); svg.append(art, dots);
      const px = n => 62 + n * 41 + Math.floor(n / 4) * 8, py = v => 168 - (v + 2) * 11.5;
      const words = model.get("words");
      const grips = model.get("scores").map((_, n) => {
        const c = make("circle", { r: 8, class: "handle", fill: C.mul, tabindex: 0, role: "slider", "aria-label": `score of ${words[n]}` });
        const set = v => save("scores", model.get("scores").map((o, i) => i === n ? +clamp(v, -2, 11).toFixed(1) : o));
        follow(svg, c, (_, y) => set((168 - y) / 11.5 - 2));
        arrows(c, (a, b) => set(model.get("scores")[n] + (a + b) / 5));
        dots.append(c); return c;
      });
      const num = v => v === 0 ? "0" : v >= 100 ? v.toFixed(0) : v >= 9.95 ? v.toFixed(1) : v >= .0995 ? v.toFixed(2) : v >= .001 ? v.toFixed(3) : "≈ 0";
      const draw = () => {
        const s = model.get("scores"), v = model.get("values"), t = model.get("tile"), mode = model.get("mode"), all = model.get("view").frames;
        if (!all) return;
        const f = all[t];
        modes.forEach(([k, b]) => b.setAttribute("aria-pressed", k === mode));
        back.disabled = t === 0; next.disabled = t === 3;
        art.replaceChildren();
        for (let k = 0; k < 4; k++) {
          const x = px(4 * k) - 20, now = k === t;
          art.append(make("rect", { x, y: 18, width: 164, height: 252, rx: 8, fill: now ? C.mul : C.grey, "fill-opacity": now ? .1 : k < t ? .05 : 0,
            stroke: now ? C.mul : C.grey, "stroke-opacity": now ? .8 : .25 }),
            make("text", { x: x + 82, y: 13, "text-anchor": "middle" }, k < t ? "gone from the chip" : now ? `tile ${k + 1}: on chip` : "not loaded yet"));
        }
        ["score", "word", "weight", "value"].forEach((n, r) => art.append(make("text", { x: 0, y: [172, 190, 222, 256][r] }, n)));
        const m = py(f.m);
        art.append(make("line", { x1: 40, x2: px(4 * t + 3) + 20, y1: m, y2: m, stroke: C.soft, "stroke-width": 2, "stroke-dasharray": "6 4" }),
          make("text", { x: 0, y: m + 4, style: `fill:${C.soft};font-weight:700` }, `m ${f.m.toFixed(1)}`));
        s.forEach((a, n) => {
          const seen = n < 4 * t + 4;
          art.append(make("line", { x1: px(n), x2: px(n), y1: py(-2), y2: py(a), stroke: C.mul, "stroke-width": 7, "stroke-opacity": seen ? .7 : .25 }),
            make("text", { x: px(n), y: 190, "text-anchor": "middle", style: "font-size:11px" }, words[n]),
            make("text", { x: px(n), y: 256, "text-anchor": "middle" }, v[n].toFixed(1)));
          if (seen) {
            const w = f.weights[n];
            art.append(make("rect", { x: px(n) - 18, y: 206, width: 36, height: 23, rx: 4, fill: C.soft, "fill-opacity": .08 + .5 * Math.min(w, 1) }),
              make("text", { x: px(n), y: 222, "text-anchor": "middle", style: "font-size:11px" }, num(w)));
          }
          grips[n].setAttribute("cx", px(n)); grips[n].setAttribute("cy", py(a)); grips[n].setAttribute("aria-valuenow", a);
        });
        const cards = [["m", mode === "FA-4" ? "maximum in use" : "largest score so far", f.m.toFixed(1), C.soft], ["ℓ", "sum of the weights", num(f.total), C.soft],
          ["o", mode === "FA-1" ? "output, already divided" : "output, not divided yet", num(f.out), C.out],
          [mode === "FA-1" ? "o" : "o / ℓ", t === 3 ? "the final answer" : "the answer so far", f.answer.toFixed(4), C.out]];
        cards.forEach(([a, b, c, color], k) => {
          const x = 42 + k * 174;
          art.append(make("rect", { x, y: 284, width: 166, height: 56, rx: 8, fill: color, "fill-opacity": .1, stroke: color }),
            make("text", { x: x + 12, y: 308, class: "big" }, `${a} = ${c}`), make("text", { x: x + 12, y: 329 }, b));
        });
        art.append(make("text", { x: 42, y: 362 }, `The whole output row was multiplied or divided ${f.scalings} time${f.scalings === 1 ? "" : "s"} so far.`));
        const old = t ? all[t - 1].m : null;
        let text = "The first tile sets m, ℓ and o.";
        if (t && f.jump) text = `m rises from ${old.toFixed(1)} to ${f.m.toFixed(1)}. Everything collected so far was relative to the old m, so it is multiplied by e^(${old.toFixed(1)} − ${f.m.toFixed(1)}) = ${num(f.fix)}.`;
        else if (t && mode === "FA-4" && Math.max(...s.slice(4 * t, 4 * t + 4)) > old) text = `A larger score, but by less than 5.5 (a factor of 256). Keep the old m: some weights pass 1, and nothing is rescaled.`;
        else if (t) text = "No larger score here: m stays, and the new tile is simply added.";
        if (t === 3) text += ` Softmax of the whole row at once gives ${model.get("view").truth.toFixed(4)}: the same.`;
        say.textContent = text;
      };
      return listen(model, ["view", "tile"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    words = traitlets.List(WORDS).tag(sync=True)
    scores = traitlets.List(
        [0.5, 1.0, -1.0, 0.0, 1.5, 3.0, 0.0, 0.5, 0.0, 0.5, 9.0, 4.0, 1.0, 5.0, 0.0, 2.0]
    ).tag(sync=True)
    values = traitlets.List(
        [0.0, 0.1, 0.0, 0.0, 0.3, 0.1, 0.0, 0.2, 0.0, 0.0, 1.0, 0.8, 0.0, 0.5, 0.0, 0.9]
    ).tag(sync=True)
    modes = traitlets.List(["FA-1", "FA-2"]).tag(sync=True)
    mode = traitlets.Unicode("FA-2").tag(sync=True)
    tile = traitlets.Int(0).tag(sync=True)
    view = traitlets.Dict().tag(sync=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._show()

    @traitlets.observe("scores", "mode")
    def _changed(self, _):
        self._show()

    def _show(self):
        top = max(self.scores)
        weights = [math.exp(s - top) for s in self.scores]
        truth = sum(w * v for w, v in zip(weights, self.values, strict=True)) / sum(weights)
        self.view = {"frames": run_row(self.scores, self.values, self.mode), "truth": truth}


@app.class_definition(hide_code=True)
class BackGraph(anywidget.AnyWidget):
    """The backward pass of one tile. Click a box to see where it comes from and why."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const bar = document.createElement("div"), say = document.createElement("div");
      bar.className = "bar"; say.className = "say";
      const svg = make("svg", { viewBox: "0 0 740 366", class: "fa-back" });
      root.append(bar, svg, say); el.append(root);
      const save = (k, v) => { model.set(k, v); model.save_changes(); };
      const flash = button("FlashAttention: recompute P", () => save("stored", false));
      const store = button("Standard: store P", () => save("stored", true)); bar.append(flash, store);
      // name: [x, y, formula, kind, inputs, why]
      const N = {
        Q: [50, 40, "Q", "in", [], "An input. Its tile is loaded again."],
        K: [150, 40, "K", "in", [], "An input. Its tile is loaded again."],
        L: [262, 40, "L", "saved", [], "Saved by the forward pass: L = m + log ℓ, one number per row. It already knows about the whole row."],
        V: [386, 40, "V", "in", [], "An input. Its tile is loaded again."],
        dO: [496, 40, "dO", "in", [], "How the loss changes with each output: it arrives from the next layer."],
        O: [640, 40, "O", "saved", [], "The output of the forward pass. It is kept anyway."],
        S: [100, 118, "S = Q Kᵀ", "mul", ["Q", "K"], "Recomputed. This is the extra multiplication that replaces storing a huge table; √d is left out here."],
        P: [200, 194, "P = exp(S − L)", "soft", ["S", "L"], "One step, for any tile alone. Without L, a tile couldn't know the other scores of its row."],
        dP: [440, 118, "dP = dO Vᵀ", "mul", ["V", "dO"], "O = P V, so weight (i, j) matters as much as row i of dO lines up with row j of V."],
        D: [612, 118, "D = Σ dO · O", "saved", ["dO", "O"], "One number per row. Softmax's gradient needs a sum over the whole row of P and dP, and this gives it from two short rows."],
        dS: [412, 264, "dS = P ∘ (dP − D)", "soft", ["P", "dP", "D"], "Raising one score raises its own weight and lowers all others in the row: that is the − D. ∘ means entry by entry."],
        dV: [110, 334, "dV = Pᵀ dO", "mul", ["P", "dO"], "Every row that read word j sends its gradient back, by weight. Added up on chip while the column is processed."],
        dK: [360, 334, "dK = dSᵀ Q", "mul", ["dS", "Q"], "From S = Q Kᵀ. Added up on chip, like dV, because this worker owns the column."],
        dQ: [610, 334, "dQ = dS K", "mul", ["dS", "K"], "From S = Q Kᵀ. Every worker owns a column but all of them have a part of every row, so dQ is added in shared memory."],
      };
      const tone = { in: C.grey, saved: C.out, mul: C.mul, soft: C.soft }, W = n => Math.max(48, N[n][2].length * 8.4 + 18);
      const draw = () => {
        const pick = model.get("pick"), stored = model.get("stored"), lit = new Set([pick]);
        flash.setAttribute("aria-pressed", !stored); store.setAttribute("aria-pressed", stored);
        const from = n => stored && n === "P" ? [] : N[n][4];
        const visit = n => from(n).forEach(p => { lit.add(p); visit(p); }); visit(pick);
        svg.replaceChildren();
        Object.keys(N).forEach(n => from(n).forEach(p => {
          const on = lit.has(n) && lit.has(p);
          const [x1, y1, x2, y2] = [N[p][0], N[p][1] + 15, N[n][0], N[n][1] - 15];
          svg.append(make("path", { d: `M${x1} ${y1}C${x1} ${y1 + 34} ${x2} ${y2 - 34} ${x2} ${y2}`, fill: "none", stroke: on ? tone[N[n][3]] : C.grey,
            "stroke-width": on ? 2.5 : 1.2, "stroke-opacity": on ? .9 : .25 }));
        }));
        Object.entries(N).forEach(([n, [x, y, text, kind]]) => {
          const gone = stored && (n === "S" || n === "L"), big = stored && n === "P", w = big ? 190 : W(n), color = big ? C.bad : tone[kind];
          const g = make("g", { opacity: gone ? .15 : lit.has(n) ? 1 : .5, "aria-label": n });
          g.append(make("rect", { x: x - w / 2, y: y - 15, width: w, height: 30, rx: 7, class: "box" }),
            make("rect", { x: x - w / 2, y: y - 15, width: w, height: 30, rx: 7, fill: color, "fill-opacity": .16, stroke: color, "stroke-width": n === pick ? 3.5 : 1.3 }),
            make("text", { x, y: y + 5, "text-anchor": "middle", class: "big", style: "font-size:13px" }, big ? "P: read N × N numbers" : text));
          if (!gone) press(g, () => save("pick", n));
          svg.append(g);
        });
        svg.append(make("text", { x: 8, y: 14 }, "grey = loaded, green = saved or made once per row, blue = multiplication, orange = entry by entry"));
        say.innerHTML = "";
        const b = document.createElement("b"); b.textContent = (stored && pick === "P" ? "P from storage" : N[pick][2]) + ". ";
        say.append(b, stored && pick === "P" ? "Saves one multiplication, but the forward pass must write N × N numbers and this pass must read them all back." : N[pick][5]);
      };
      return listen(model, ["pick", "stored"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    pick = traitlets.Unicode("dS").tag(sync=True)
    stored = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class MaskGrid(anywidget.AnyWidget):
    """The table a mask leaves over, tile by tile, and the BlockMask that describes it."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd";
      const svg = make("svg", { viewBox: "0 0 740 372", class: "fa-mask" }), say = document.createElement("div");
      say.className = "say"; root.append(svg, say); el.append(root);
      const X = 74, Y = 24, U = 20, words = model.get("words");
      const tones = { full: C.out, partial: C.soft, skip: C.grey };
      const draw = () => {
        const { mask, raw, score, kind, full, partial } = model.get("view"); if (!mask) return;
        svg.replaceChildren();
        words.forEach((w, i) => svg.append(make("text", { x: X - 8, y: Y + i * U + 14, "text-anchor": "end", style: "font-size:11px" }, w)));
        const top = Math.max(...score.flat().map(Math.abs), .1);
        for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
          const k = kind[r][c];
          svg.append(make("rect", { x: X + c * 4 * U + 1, y: Y + r * 4 * U + 1, width: 4 * U - 2, height: 4 * U - 2, rx: 5, fill: tones[k],
            "fill-opacity": k === "skip" ? .04 : .14, stroke: tones[k], "stroke-opacity": k === "skip" ? .3 : 1, "stroke-width": k === "skip" ? 1 : 2 }));
        }
        for (let q = 0; q < 16; q++) for (let v = 0; v < 16; v++) {
          const skip = kind[q >> 2][v >> 2] === "skip", on = mask[q][v];
          const cell = make("rect", { x: X + v * U + 4, y: Y + q * U + 4, width: U - 8, height: U - 8, rx: 2.5,
            fill: on ? C.mul : "none", "fill-opacity": on ? .2 + .75 * (score[q][v] + top) / (2 * top) : 0, stroke: on || skip ? "none" : C.bad, "stroke-opacity": .6 });
          const hit = make("rect", { x: X + v * U, y: Y + q * U, width: U, height: U, fill: "transparent" });
          hit.addEventListener("pointerenter", () => {
            say.textContent = `“${words[q]}” (row ${q}) looks at “${words[v]}” (column ${v}): ` + (on
              ? `score ${raw[q][v].toFixed(2)} becomes ${score[q][v].toFixed(2)}.` : skip ? "in a skipped tile, so it is never computed." : "computed with its tile, then set to −∞.");
          });
          svg.append(cell, hit);
        }
        svg.append(make("text", { x: X + 8 * U, y: 14, "text-anchor": "middle" }, "columns: the same 16 words, first to last"));
        svg.append(make("text", { x: 430, y: 14, class: "big" }, "BlockMask: which tiles to visit"));
        for (let r = 0; r < 4; r++) {
          const y = Y + r * 4 * U + 24;
          svg.append(make("text", { x: 430, y: y + 5 }, `row ${r}:`), make("text", { x: 430, y: y + 36 }, `${full[r].length} full, ${partial[r].length} partial`));
          let x = 478;
          [[full[r], C.out], [partial[r], C.soft]].forEach(([list, color]) => list.forEach(c => {
            svg.append(make("rect", { x, y: y - 14, width: 34, height: 28, rx: 6, fill: color, "fill-opacity": .2, stroke: color }),
              make("text", { x: x + 17, y: y + 5, "text-anchor": "middle", class: "big", style: "font-size:13px" }, c));
            x += 42;
          }));
          if (x === 478) svg.append(make("text", { x, y: y + 5 }, "nothing to do"));
        }
        [["full: no mask check needed", C.out], ["partial: check every score", C.soft], ["skipped: never loaded", C.grey]].forEach(([t, color], k) =>
          svg.append(make("rect", { x: [74, 262, 448][k], y: 354, width: 12, height: 12, rx: 3, fill: color, "fill-opacity": .5 }),
            make("text", { x: [92, 280, 466][k], y: 364 }, t)));
        say.textContent = "Point at a cell to read it.";
      };
      return listen(model, ["view"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    words = traitlets.List(WORDS).tag(sync=True)
    view = traitlets.Dict().tag(sync=True)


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
        return [scope[name](*args) for args in calls]
    finally:
        sys.settrace(previous)


@app.function(hide_code=True)
def block_mask(mask, size=4):
    """Sort the tiles of a yes/no table into full, partial and skipped."""
    n = len(mask) // size
    kind = [["skip"] * n for _ in range(n)]
    for r in range(n):
        for c in range(n):
            part = mask[r * size : (r + 1) * size, c * size : (c + 1) * size]
            kind[r][c] = "full" if part.all() else "partial" if part.any() else "skip"
    pick = lambda k: [[c for c in range(n) if row[c] == k] for row in kind]
    return {"kind": kind, "full": pick("full"), "partial": pick("partial")}


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # FlashAttention and FlexAttention

    Attention lets every word of a text look at every other word. **FlashAttention** computes exactly the same
    answer several times faster by changing the *order* of the work; **FlexAttention** does it for attention
    you invent yourself.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Never move<br/>the big table"] -->|"but softmax needs<br/>the whole row"| B["2. Softmax<br/>in pieces"]
        B -->|"training also<br/>goes backward"| C["3. Recompute,<br/>don't store"]
        C -->|"same answer,<br/>now less waiting"| D["4. Keep the<br/>multiplier busy"]
        D -->|"let a compiler<br/>fill in the kernel"| E["5. Flex-<br/>Attention"]
    """)
    return


@app.cell(hide_code=True)
def _():
    look = mo.ui.slider(0, 6, 0.5, value=3, label="score of “cat”", show_value=True)
    return (look,)


@app.cell(hide_code=True)
def _(look):
    _s = {"mat": 1.0, "cat": look.value, "slept": 2.0}
    _sum = sum(math.exp(v) for v in _s.values())
    _bars = "".join(
        f'<text x="0" y="{22 + 30 * i}">{w}</text>'
        + block(50, 6 + 30 * i, 300 * math.exp(v) / _sum, 24, ORANGE, "", 0.6)
        + f'<text x="{58 + 300 * math.exp(v) / _sum:.0f}" y="{22 + 30 * i}">{math.exp(v) / _sum:.0%}</text>'
        for i, (w, v) in enumerate(_s.items())
    )
    mo.accordion(
        {
            "Optional refresher: what attention computes": mo.md(r"""
            Each word gets three short lists of $d$ numbers: a **query** (what am I looking for?), a **key** (what
            do I offer?) and a **value** (what do I pass on?). Stacked, they are the tables $Q$, $K$, $V$ with $N$ rows.

            1. **Scores** $S = QK^\top / \sqrt d$: how well does query $i$ match key $j$? An $N \times N$ table.
            2. **Weights** $P = \mathrm{softmax}(S)$: each row becomes percentages.
            3. **Output** $O = PV$: each word gets a weighted average of the values.

            Models do this many times in parallel, once per **head**.
            """),
            "Optional refresher: multiplying tables": mo.md(r"""
            Entry $(i, j)$ of $AB$ pairs row $i$ of $A$ with column $j$ of $B$: multiply number by number, then add.
            $K^\top$ is $K$ flipped, rows to columns. So $QK^\top$ pairs every query with every key, and any
            **block** of the result needs only a block of $Q$ and a block of $K$.
            """),
            "Optional refresher: softmax": mo.vstack(
                [
                    mo.md(
                        r"$e^s$ makes every score positive; dividing by the sum makes them add to 1. "
                        r"Remember $e^{a+b} = e^a e^b$."
                    ),
                    look,
                    drawing(420, 96, _bars),
                ]
            ),
            "Optional refresher: gradients": mo.md(r"""
            Training asks: *if I nudge this number, how much does the error change?* That rate is its **gradient**,
            written $dX$ for a table $X$. The **chain rule** passes it backward: nudging $x$ moves $y$, and $y$ moves
            the error. If a number is used in several places, its gradients **add up**.
            """),
            "Optional refresher: words for GPU parts": mo.md("""
            | Here | In the papers | What it is |
            | :--- | :--- | :--- |
            | big memory | HBM, global memory | tens of gigabytes, far from the arithmetic |
            | on-chip memory | SRAM, shared memory | about 200 KB per worker, ten times faster or more |
            | registers | register file | the numbers in a thread's hands |
            | multiplier | tensor core | multiplies blocks of tables; by far the fastest unit |
            | exponential unit | MUFU | computes exponentials, 16 per clock tick |
            | worker | thread block on an SM | one of 100 to 150 independent processors |
            | crew | warp, warpgroup | 32 or 128 threads inside a worker |
            """),
            "Optional refresher: number formats": mo.md("""
            **FP32** uses 4 bytes and keeps about 7 digits. **FP16** and **BF16** use 2 bytes and keep about 3.
            **FP8** uses 1 byte and keeps about 1. Shorter numbers travel and multiply faster, but round more.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Never move the big table

    $Q$, $K$, $V$ grow with the length of the text; the score table grows with its **square**. A GPU multiplies
    faster than it can carry numbers, so the trips to big memory cost the time. **Press Play**, then compare.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(TileWalk()),
            mo.callout(
                mo.md(
                    "**Tiling.** Load a few rows of Q and a few of K and V, do *all three steps* for that tile, and throw "
                    "its scores away. FlashAttention-2 also swaps the loops: the unfinished output then stays on chip."
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    words = mo.ui.slider(9, 17, 1, value=13, label="text length: 2 to the power", show_value=True)
    width = mo.ui.radio({"64": 64, "128": 128}, value="64", label="numbers per query (d)", inline=True)
    room = mo.ui.slider(8, 192, 8, value=96, label="on-chip memory (thousand numbers)", show_value=True)
    return room, width, words


@app.cell(hide_code=True)
def _(room, width, words):
    _n, _d, _m = 2**words.value, width.value, room.value * 1024
    _names = {"standard": "standard", "columns": "FlashAttention"}
    _rows = [
        {"words": 2**p, "numbers moved": traffic(2**p, _d, _m)[k], "method": v}
        for p in range(9, 18)
        for k, v in _names.items()
    ]
    _axis = alt.Axis(tickCount=6, labelExpr="'10^' + round(log(datum.value) / LN10)")
    _log = alt.Scale(type="log")
    _base = alt.Chart(pd.DataFrame(_rows)).encode(
        x=alt.X("words:Q", scale=alt.Scale(type="log", base=2, domain=[512, 131072]), axis=alt.Axis(format=",d")),
        y=alt.Y("numbers moved:Q", scale=_log, axis=_axis),
        color=alt.Color(
            "method:N", title=None, legend=alt.Legend(orient="top"),
            scale=alt.Scale(domain=list(_names.values()), range=[GREY, VIOLET]),
        ),
    )  # fmt: skip
    _t = traffic(_n, _d, _m)
    _ratio = _t["standard"] / _t["columns"]
    _bytes = lambda v: f"{v / 2**30:,.1f} GB" if v >= 2**30 else f"{v / 2**20:,.1f} MB" if v >= 2**20 else f"{v / 1024:,.0f} KB"
    mo.vstack(
        [
            mo.md("**At real sizes** (one head, forward, two bytes per number):"),
            mo.hstack([words, width, room], justify="start", wrap=True),
            (
                _base.mark_line(strokeWidth=3)
                + _base.transform_filter(alt.datum.words == _n).mark_circle(size=130, opacity=1)
            ).properties(width=560, height=210),
            mo.md(f"""
            | {_n:,} words | Moved | Kept for the backward pass |
            | :--- | :--- | :--- |
            | standard | {_bytes(2 * _t["standard"])} | P: {_bytes(2 * _n * _n)} |
            | FlashAttention | {_bytes(2 * _t["columns"])} | m and ℓ: {_bytes(8 * _n)} |
            """),
            mo.callout(
                mo.md(
                    f"**{_ratio:.1f} times less traffic.** The first paper measured 40.3 GB against 4.4 GB for a whole training "
                    "step of GPT-2's attention, and 41.7 ms against 7.3 ms, despite doing 13% *more* arithmetic."
                    if _ratio > 1.05
                    else "**No gain here.** With so little room on chip the tiles get tiny, and the half-finished output "
                    "travels all the time."
                ),
                kind="success" if _ratio > 1.05 else "warn",
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Count the trips": proof(
                [
                    (r"4N^2 + 4Nd", "standard: write and read S and P; plus Q, K, V, O once each"),
                    (r"w = \frac{M}{4d}", "room for M numbers on chip: this many columns of K and V, with Q and O beside them"),
                    (r"\frac{N}{w} = \frac{4Nd}{M}", "so many times we pass over all rows"),
                    (r"\approx 3Nd \;\text{ per pass}", "Q in, O in, O out; m and ℓ are small"),
                    (r"\frac{4Nd}{M} \cdot 3Nd = \frac{12\,N^2 d^2}{M}", "multiply"),
                    (r"\frac{4N^2}{12 N^2 d^2 / M} = \frac{M}{3d^2}", "the saving for long texts: 8 times for d = 64, M = 98,304"),
                ]
            ),
            "Can it be beaten?": mo.md(r"""
            Not for every chip size. If $M \approx Nd$, everything fits on chip, but the $Nd$ input numbers must still
            be read, and $N^2d^2/M$ is then just $Nd$. So no exact method can grow more slowly than $N^2d^2/M$ for *all* $M$.
            """),
            "Skipping tiles": mo.md("""
            The first paper also offers **block-sparse** FlashAttention: choose tiles to leave out, and time drops in
            proportion. That changes the answer, so it is an approximation. Section 5 makes it a feature.
            """),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Softmax in pieces

    A tile sees only part of a row, but softmax divides by the sum of the **whole** row. Follow the word
    "purred" as it looks at the 16 words. **Go tile by tile, then drag the scores**: the answer never changes.
    """)
    return


@app.cell(hide_code=True)
def _():
    row = mo.ui.anywidget(RowSoftmax())
    return (row,)


@app.cell(hide_code=True)
def _(row):
    _top = max(row.value["scores"])
    mo.vstack(
        [
            row,
            mo.md(
                rf"**Why subtract $m$ at all?** $e^{{s}}$ explodes: FP16 ends at 65,504, about $e^{{11.09}}$. "
                rf"With the largest score so far subtracted, every weight is at most 1. Your largest score is {_top:.1f}."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Why it is exact": proof(
                [
                    (r"o = \sum_{j \in \text{seen}} e^{s_j - m}\,v_j, \quad \ell = \sum_{j \in \text{seen}} e^{s_j - m}", "what we carry from tile to tile"),
                    (r"m' = \max(m,\ \text{new scores})", "a new tile arrives, perhaps with a larger score"),
                    (r"e^{s_j - m'} = e^{m - m'}\,e^{s_j - m}", "the same factor for every old word"),
                    (r"\ell' = e^{m - m'}\,\ell + \sum_{\text{new}} e^{s_j - m'}", "so repair the sum with one multiplication"),
                    (r"o' = e^{m - m'}\,o + \sum_{\text{new}} e^{s_j - m'}\,v_j", "and the output likewise"),
                    (r"\frac{o}{\ell} = \frac{e^{-m}\sum e^{s_j} v_j}{e^{-m}\sum e^{s_j}}", "at the end: m cancels, whatever it was"),
                ]
            ),
            "FA-1 → FA-2: divide once": proof(
                [
                    (r"o' = \frac{e^{m - m'}\,\ell\,o + p\,v}{\ell'}", "FA-1 keeps o divided: undo the old ℓ, divide by the new one, every tile"),
                    (r"\tilde o = \ell\,o", "FA-2 keeps the undivided output instead"),
                    (r"\tilde o' = e^{m - m'}\,\tilde o + p\,v", "both divisions disappear from the loop"),
                    (r"o = \tilde o / \ell \;\text{ after the last tile}", "one division per row at the very end"),
                ]
            ),
            "Why it matters": mo.md("""
            On an A100, one ordinary operation costs as much time as **16** operations inside a table multiplication
            (19.5 against 312 trillion a second). So every division moved out of the loop is worth it.

            *The FA-2 and FA-3 papers print the repair factor with an extra inverse. The proof next door and the tests
            in section 3 show that it is $e^{m-m'}$, without the inverse.*
            """),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Recompute, don't store

    The forward pass threw the weights $P$ away, but the backward pass needs them. FlashAttention computes them
    **again**, from one saved number per row. **Click the boxes**, then switch to the standard way.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(BackGraph())
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "P from one number": proof(
                [
                    (r"L = m + \log \ell", "FA-1 saves m and ℓ; FA-2 packs them into one number"),
                    (r"e^{L} = e^m\,\ell = \sum_j e^{s_j}", "it is the true sum of the row, without overflow"),
                    (r"P_{ij} = \frac{e^{S_{ij}}}{e^{L_i}} = e^{S_{ij} - L_i}", "one subtraction, one exponential, no division"),
                ]
            ),
            "dS": proof(
                [
                    (r"p_j = \frac{e^{s_j}}{\sum_k e^{s_k}}", "one row of weights"),
                    (r"\frac{\partial p_k}{\partial s_j} = p_k\,([k = j] - p_j)", "raise s_j: its own weight grows, and all weights shrink by the larger sum"),
                    (r"ds_j = \sum_k dp_k\,p_k\,([k = j] - p_j)", "chain rule: add over every weight that moved"),
                    (r"ds_j = p_j\,\Big(dp_j - \sum_k p_k\,dp_k\Big)", "[k = j] is 1 only for k = j"),
                    (r"ds_j = p_j\,(dp_j - D)", "D needs the whole row. A tile doesn't have it"),
                ]
            ),
            "D without the row": proof(
                [
                    (r"D = \sum_k p_k\,dp_k", "a sum over N words"),
                    (r"dp_k = do \cdot v_k", "because o = Σ p_k v_k"),
                    (r"D = \sum_k p_k\,(do \cdot v_k)", "insert"),
                    (r"D = do \cdot \sum_k p_k\,v_k = do \cdot o", "o is already known: only d numbers, not N"),
                ]
            ),
            "dQ, dK, dV": proof(
                [
                    (r"S_{ij} = \tfrac{1}{\sqrt d}\; q_i \cdot k_j", "query i touches the whole row i, key j the whole column j"),
                    (r"dq_i = \tfrac{1}{\sqrt d} \sum_j dS_{ij}\,k_j", "add along the row: dQ = dS K / √d"),
                    (r"dk_j = \tfrac{1}{\sqrt d} \sum_i dS_{ij}\,q_i", "add down the column: dK = dSᵀ Q / √d"),
                    (r"dv_j = \sum_i P_{ij}\,do_i", "o_i uses v_j with weight P_ij: dV = Pᵀ dO"),
                ]
            ),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    owner = mo.ui.radio(
        {
            "a worker per column (FlashAttention)": "columns",
            "a worker per row": "rows",
            "two passes (PyTorch's FlexAttention)": "both",
        },
        value="a worker per column (FlashAttention)",
        label="**Who does which tile?**",
    )
    return (owner,)


@app.cell(hide_code=True)
def _(owner):
    _tones = [BLUE, ORANGE, VIOLET, GREEN]

    def _grid(x, by, title, results):
        out = f'<text x="{x + 70}" y="14" text-anchor="middle" font-weight="700">{title}</text>'
        for r in range(4):
            for c in range(4):
                out += block(x + 35 * c, 48 + 35 * r, 33, 33, _tones[c if by == "columns" else r], f"{(c if by == 'columns' else r) + 1}", 0.3)
        for name in results:
            down = name != "dQ"
            fine = (by == "columns") == down
            for k in range(4):
                bx, w, y, h = (x + 35 * k, 33, 24 if name == "dK" else 194, 18) if down else (x + 148, 40, 48 + 35 * k, 33)
                out += block(bx, y, w, h, GREEN if fine else RED, name, 0.2)
        return out

    _pictures = {
        "columns": _grid(20, "columns", "one pass", ["dK", "dV", "dQ"]),
        "rows": _grid(20, "rows", "one pass", ["dK", "dV", "dQ"]),
        "both": _grid(20, "rows", "pass 1: dQ only", ["dQ"]) + _grid(300, "columns", "pass 2: dK and dV", ["dK", "dV"]),
    }
    _notes = {
        "columns": "Each worker owns its part of dK and dV and keeps it on chip. Only **dQ** is shared: all workers add into "
        "it with *atomic adds*. **5 multiplications per tile**, one shared result.",
        "rows": "Now dQ is private, but **dK and dV** are both shared: twice as many collisions. That is why the backward "
        "pass turns the forward pass's loops around.",
        "both": "Nothing is shared, but S and dP are computed twice: **7 multiplications per tile** instead of 5. This is "
        "what PyTorch's Triton kernel for FlexAttention does.",
    }
    mo.vstack(
        [
            owner,
            drawing(520, 220, _pictures[owner.value]),
            mo.callout(mo.md(_notes[owner.value]), kind="info"),
            mo.md(
                "*Numbers and colours are workers; green results are private, red ones shared. Shared adds arrive in any "
                "order, and rounding makes order matter: `(0.1 + 0.2) + 0.3` is `0.6000000000000001`, but "
                "`0.1 + (0.2 + 0.3)` is `0.6`. FA-4 offers a slower mode with a fixed order.*"
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    CODE = dedent("""
    import numpy as np


    def scores(q, k, i, j, causal):
        # One tile of the score table: rows from i, columns from j.
        s = q @ k.T / np.sqrt(q.shape[1])
        if causal:
            rows, columns = np.ogrid[i : i + len(q), j : j + len(k)]
            s = np.where(columns > rows, -np.inf, s)
        return s


    def forward(Q, K, V, B, causal=False):
        N = len(Q)
        O, L = np.zeros((N, V.shape[1])), np.zeros(N)
        for i in range(0, N, B):  # one worker per block of rows
            q = Q[i : i + B]
            o, l, m = np.zeros((len(q), V.shape[1])), np.zeros(len(q)), np.full(len(q), -np.inf)
            for j in range(0, N, B):
                if causal and j > i:
                    break  # the rest of the row is masked
                s = scores(q, K[j : j + B], i, j, causal)
                new = np.maximum(m, s.max(axis=1))
                fix = np.exp(m - new)
                p = np.exp(s - new[:, None])
                l = fix * l + p.sum(axis=1)
                o = fix[:, None] * o + p @ V[j : j + B]
                m = new
            O[i : i + B] = o / l[:, None]
            L[i : i + B] = m + np.log(l)
        return O, L  # L: one number per row, for the backward pass


    def backward(Q, K, V, O, L, dO, B, causal=False):
        N, scale = len(Q), 1 / np.sqrt(Q.shape[1])
        dQ, dK, dV = np.zeros_like(Q), np.zeros_like(K), np.zeros_like(V)
        D = (dO * O).sum(axis=1)
        for j in range(0, N, B):  # one worker per block of columns
            k, v = K[j : j + B], V[j : j + B]
            dk, dv = np.zeros_like(k), np.zeros_like(v)
            for i in range(0, N, B):
                if causal and j > i:
                    continue
                q, do = Q[i : i + B], dO[i : i + B]
                s = scores(q, k, i, j, causal)
                p = np.exp(s - L[i : i + B, None])
                dp = do @ v.T
                ds = p * (dp - D[i : i + B, None])
                dv += p.T @ do
                dk += scale * ds.T @ q
                dQ[i : i + B] += scale * ds @ k  # shared by all workers
            dK[j : j + B], dV[j : j + B] = dk, dv
        return dQ, dK, dV
    """).strip()
    FORWARD, BACKWARD = CODE[CODE.index("def scores") :].split("\n\n\ndef backward")
    BACKWARD = "def backward" + BACKWARD
    mo.vstack(
        [
            mo.md("**The complete algorithm, in NumPy.** This is what the page runs below."),
            mo.ui.tabs(
                {
                    "Forward": mo.md(f"```python\n{FORWARD}\n```"),
                    "Backward": mo.md(f"```python\n{BACKWARD}\n```"),
                }
            ),
        ]
    )
    return (CODE,)


@app.cell(hide_code=True)
def _():
    # name: (line, replacement, what the part is for)
    PARTS = {
        "nothing": ("", "", "Every line is there."),
        "forward: subtracting the largest score": (
            "new = np.maximum(m, s.max(axis=1))", "new = np.zeros(len(q))",
            "Exponentials of large scores overflow, and infinity divided by infinity is no number.",
        ),
        "forward: repairing the old output": (
            "o = fix[:, None] * o + p @ V[j : j + B]", "o = o + p @ V[j : j + B]",
            "Old and new weights are measured from different maxima, so they can't be added.",
        ),
        "forward: the final division": (
            "O[i : i + B] = o / l[:, None]", "O[i : i + B] = o", "The weights don't add to 1.",
        ),
        "backward: L (use the tile's own sum)": (
            "p = np.exp(s - L[i : i + B, None])",
            "t = np.exp(s - s.max(axis=1, keepdims=True)); p = t / t.sum(axis=1, keepdims=True)",
            "Each tile believes it is the whole row, so every weight is too large.",
        ),
        "backward: D": (
            "ds = p * (dp - D[i : i + B, None])", "ds = p * dp",
            "Raising one score no longer lowers the other weights. dV doesn't use dS, so it survives.",
        ),
        "backward: adding into dQ": (
            "dQ[i : i + B] += scale * ds @ k", "dQ[i : i + B] = scale * ds @ k",
            "Every worker overwrites the others. This is what atomic adds prevent on a GPU.",
        ),
        "backward: the mask": (
            "s = scores(q, k, i, j, causal)\n            p = np.exp(s - L", "s = scores(q, k, i, j, False)\n            p = np.exp(s - L",
            "The recomputed scores must be masked again, or future words get gradients.",
        ),
    }  # fmt: skip
    removed = mo.ui.dropdown(list(PARTS), value="backward: D", label="remove")
    return PARTS, removed


@app.cell(hide_code=True)
def _(CODE, PARTS, removed):
    _old, _new, _why = PARTS[removed.value]
    _scope = {}
    exec(CODE.replace(_old, _new) if _old else CODE, _scope)  # noqa: S102
    _rng = np.random.default_rng(4)

    def _dense(q, k, v, causal):
        s = q @ k.T / np.sqrt(q.shape[1])
        if causal:
            s = np.where(np.triu(np.ones_like(s), 1) > 0, -np.inf, s)
        p = np.exp(s - s.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True) @ v

    _tests = []
    with np.errstate(all="ignore"):
        for _name, _size, _causal in (("ordinary scores", 1, False), ("huge scores", 60, False), ("only earlier words", 1, True)):
            _q, _k, _v = (_rng.normal(size=(16, 4)) * f for f in (_size, _size, 1))
            _gap = np.abs(_scope["forward"](_q, _k, _v, 4, _causal)[0] - _dense(_q, _k, _v, _causal)).max()
            _tests.append((f"forward, {_name}", _gap))
        for _name, _causal in (("all words", False), ("only earlier words", True)):
            _t = [_rng.normal(size=(16, 4)) for _ in range(3)]
            _do = _rng.normal(size=(16, 4))
            _o, _l = _scope["forward"](*_t, 4, _causal)
            _grads = _scope["backward"](*_t, _o, _l, _do, 4, _causal)
            for _x, _g, _label in zip(_t, _grads, ("dQ", "dK", "dV"), strict=True):
                _slope = np.zeros_like(_x)
                for _at in np.ndindex(_x.shape):  # nudge every number, watch the error
                    _keep, _ends = _x[_at], []
                    for _e in (1e-5, -1e-5):
                        _x[_at] = _keep + _e
                        _ends.append((_dense(*_t, _causal) * _do).sum())
                    _x[_at] = _keep
                    _slope[_at] = (_ends[0] - _ends[1]) / 2e-5
                _tests.append((f"{_label}, {_name}", np.abs(_g - _slope).max()))
    _good = [bool(gap < 1e-6) for _, gap in _tests]
    _lines = "\n".join(
        f"| {name} | {f'{gap:.0e}' if np.isfinite(gap) else 'not a number'} | {'✓ pass' if ok else '**✗ fail**'} |"
        for (name, gap), ok in zip(_tests, _good, strict=True)
    )
    _failed = len(_good) - sum(_good)
    _change = mo.md(f"```diff\n- {_old.split(chr(10))[0]}\n+ {_new.split(chr(10))[0]}\n```") if _old else mo.md("")
    mo.vstack(
        [
            mo.md("### What is each part for? Remove one and rerun the tests"),
            removed,
            _change,
            mo.md(f"| Test: tiles against the definition | Largest gap | |\n| :--- | :--- | :--- |\n{_lines}"),
            mo.callout(
                mo.md((f"**{_failed} of {len(_good)} tests fail.** " if _failed else "**All tests pass.** ") + _why),
                kind="warn" if _failed else "success",
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Keep the multiplier busy

    The answer is now fixed. What remains is waiting: each new chip multiplies faster, and the next-slowest part
    becomes the problem. Versions 2, 3 and 4 remove those waits one after the other.

    ### FlashAttention-2: share the work better
    """)
    return


@app.cell(hide_code=True)
def _():
    heads = mo.ui.slider(1, 128, 1, value=16, label="texts × heads at once", show_value=True)
    crews = mo.ui.radio(
        {"split K and V (FA-1)": "K", "split Q (FA-2)": "Q"}, value="split K and V (FA-1)", inline=True
    )
    return crews, heads


@app.cell(hide_code=True)
def _(crews, heads):
    def _fleet(y, busy, title):
        dots = "".join(
            f'<circle cx="{12 + 19 * (i % 36)}" cy="{y + 14 + 18 * (i // 36)}" r="6" fill="{BLUE if i < busy else GREY}" '
            f'fill-opacity="{0.85 if i < busy else 0.18}"/>'
            for i in range(108)
        )
        return f'<text x="4" y="{y}">{title}: {busy} of 108 workers busy</text>{dots}'

    _many = heads.value * 64  # 8,192 words in rows of 128
    _k = crews.value == "K"
    _tones = [BLUE, ORANGE, VIOLET, GREEN]
    _art = '<text x="60" y="14" text-anchor="middle">Q</text><text x="205" y="14" text-anchor="middle">scores S</text>'
    _art += '<text x="345" y="14" text-anchor="middle">V</text><text x="500" y="14" text-anchor="middle">output O</text>'
    for _i in range(4):
        _t = _tones[_i]
        if _k:
            _art += block(145 + 30 * _i, 24, 28, 118, _t, f"{_i + 1}", 0.3)
            _art += block(320, 24 + 30 * _i, 50, 28, _t, f"{_i + 1}", 0.3)
            _art += block(440 + 9 * _i, 24 + 7 * _i, 62, 97, _t, "", 0.3)
        else:
            _art += block(30, 24 + 30 * _i, 60, 28, _t, f"{_i + 1}", 0.3)
            _art += block(145, 24 + 30 * _i, 118, 28, _t, f"{_i + 1}", 0.3)
            _art += block(470, 24 + 30 * _i, 62, 28, _t, f"{_i + 1}", 0.3)
    _art += block(30, 24, 60, 118, GREY, "all read it", 0.15) if _k else block(320, 24, 50, 118, GREY, "all", 0.15)
    _say = (
        "Every crew has a **part of every output number**. All four write a full-size draft to shared memory, wait for each "
        "other, and add the drafts up."
        if _k
        else "Every crew finishes **its own rows**: nothing to exchange, nothing to add. (The backward pass avoids the first "
        "scheme too, but still needs some waiting: it has more results that depend on each other.)"
    )
    mo.ui.tabs(
        {
            "Between workers: use them all": mo.vstack(
                [
                    mo.md(
                        "FA-1 gave each worker one whole head. Long texts come in small batches, so most workers of an A100 "
                        "had nothing to do. FA-2 gives each worker **one row of tiles**: 64 rows for 8,192 words."
                    ),
                    heads,
                    drawing(700, 146, _fleet(12, min(heads.value, 108), "FA-1") + _fleet(88, min(_many, 108), "FA-2")),
                    mo.md("Rows of the forward pass never touch each other, so this costs nothing. Backward, workers meet in dQ (section 3)."),
                ]
            ),
            "Inside a worker: split Q": mo.vstack(
                [mo.md("Four crews share one tile. Which table should be cut into four?"), crews, drawing(560, 150, _art), mo.callout(mo.md(_say), kind="warn" if _k else "success")]
            ),
            "Skip and share": mo.md(r"""
            - **Causal mask** (a word sees only earlier words): tiles above the diagonal are never computed, and only the
              diagonal tile needs the mask. Measured: 1.7 to 1.8 times faster.
            - **Shared keys** (several query heads use one K and V head): change the index, don't copy K and V.
              *Backward*: $dK$ and $dV$ are used by all those heads, so their gradients must be added up.
            - **Dropout** (randomly deleted weights): don't store which ones. Save the random generator's state and
              *replay it* in the backward pass.
            """),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### FlashAttention-3: never wait

    Softmax can't start before the scores are there, and $PV$ can't start before softmax. So one unit always
    watches the other. **Choose a plan and a chip**: how much of the time is the multiplier busy?
    """)
    return


@app.cell(hide_code=True)
def _():
    plan = mo.ui.radio(
        {
            "one after the other": "wait",
            "look ahead: start the next tile's scores early": "pipeline",
            "ping-pong: two crews take turns": "pingpong",
            "both": "both",
        },
        value="one after the other",
        label="**Plan**",
    )
    chip = mo.ui.radio(
        {"H100, 16-bit": (2048, 1024), "H100, 8-bit": (1024, 1024), "B200, 16-bit": (1024, 1024)},
        value="H100, 16-bit",
        label="**Chip**",
    )
    help_out = mo.ui.slider(0, 50, 5, value=0, label="exponentials done by multiply-add units (%)", show_value=True)
    return chip, help_out, plan


@app.cell(hide_code=True)
def _(chip, help_out, plan):
    _mult, _exp = chip.value
    _exp = _exp * (1 - help_out.value / 100)
    _jobs, _length, _ = schedule(plan.value, _mult, _exp)
    _steady = schedule(plan.value, _mult, _exp, 40)[2]
    _u = 620 / _length
    _names = {"S": "S", "E": "softmax", "O": "P V"}
    _svg = '<text x="0" y="38">multiplier</text><text x="0" y="78">exponential</text><text x="0" y="92">unit</text>'
    _svg += f'<rect x="80" y="18" width="620" height="32" rx="4" fill="{RED}" fill-opacity=".12"/>'
    _svg += f'<rect x="80" y="58" width="620" height="32" rx="4" fill="{GREY}" fill-opacity=".12"/>'
    for _j in _jobs:
        _soft = _j["kind"] == "E"
        _w = (_j["end"] - _j["start"]) * _u
        _label = f"{_names[_j['kind']]} {_j['tile'] + 1}" if _w > 58 else f"{_j['kind'] if not _soft else 'e'}{_j['tile'] + 1}" if _w > 16 else ""
        _svg += block(80 + _j["start"] * _u, 58 if _soft else 18, _w - 1, 32, ORANGE if _soft else BLUE, _label, 0.85 if _j["group"] == 0 else 0.45)
    _svg += f'<text x="80" y="110">0</text><text x="700" y="110" text-anchor="end">{_length:,.0f} clock ticks</text>'
    _tiles = len({(j["group"], j["tile"]) for j in _jobs})
    mo.vstack(
        [
            mo.hstack([plan, chip], justify="start", gap=3),
            help_out,
            drawing(710, 118, _svg),
            mo.callout(
                mo.md(
                    f"**In a long run the multiplier is busy {_steady:.0%} of the time**; pale red is waiting. "
                    f"Shown: {_tiles} tiles, {_length / _tiles:,.0f} ticks each."
                    + (" Dark and light are the two crews." if plan.value in ("pingpong", "both") else "")
                    + (" Multiplying and exponentials now need equal time, so *any* extra softmax work makes the multiplier wait." if _mult == _exp else "")
                ),
                kind="success" if _steady > 0.95 else "warn",
            ),
            mo.md(
                "*S = QKᵀ, e = exponentials, O = PV; numbers are tiles. A simplified model for tiles of 128 × 128 with d = 128: only the two units and the order of the steps. "
                "Real kernels also max, add, convert and move data.*"
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Where the ticks come from": proof(
                [
                    (r"2 \cdot 2 \cdot 128^3 = 8{,}388{,}608", "operations for S = QKᵀ and O = PV: one multiply and one add each"),
                    (r"\frac{8{,}388{,}608}{4096} = 2048", "ticks on an H100, 16-bit"),
                    (r"\frac{8{,}388{,}608}{8192} = 1024", "ticks with 8-bit numbers, or on a B200: twice as fast"),
                    (r"\frac{128 \cdot 128}{16} = 1024", "ticks for the exponentials: 16 per tick on both chips"),
                ]
            ),
            "Loading: a crew that only fetches": mo.md("""
            A *producer* crew fetches the next K and V into a small ring of slots; *consumer* crews compute and hand
            empty slots back. Nobody stops to load, and the producer needs few registers, so the others get more.

            **Backward:** the producer fetches Q and dO instead, and a third crew, the *dQ writer*, does the slow shared
            adds. Otherwise every collision in dQ would stop the multiplications.
            """),
            "What it cost and gained": mo.md("""
            | On an H100, forward | Trillion operations a second |
            | :--- | :--- |
            | look ahead, without separate crews | 570 |
            | separate crews, without look ahead | 582 |
            | both | **661** |

            Looking ahead keeps one more score tile in registers. The authors also tried looking *two* tiles ahead: it
            needs still more registers, hence smaller tiles, and was slower.
            """),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    outlier = mo.ui.slider(1, 40, 1, value=10, label="size of the outliers", show_value=True)
    scales = mo.ui.switch(label="one scale per block")
    spin = mo.ui.switch(label="spin Q and K")
    return outlier, scales, spin


@app.cell(hide_code=True)
def _(outlier, scales, spin):
    _d = 128
    _turn = spinner(_d)

    def _attend(q, k, v):
        s = q @ k.T / math.sqrt(_d)
        p = np.exp(s - s.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True) @ v

    def _gap(per_block, turned):
        rng, gaps = np.random.default_rng(7), []
        for _ in range(4):
            q, k, v = (rng.normal(size=(256, _d)) + outlier.value * rng.normal(size=(256, _d)) * (rng.random((256, _d)) < 0.001) for _ in range(3))
            a, b = (q @ _turn, k @ _turn) if turned else (q, k)
            size = 64 if per_block else None
            got = _attend(*(through_fp8(x, size) for x in (a, b, v)))
            gaps.append(((got - _attend(q, k, v)) ** 2).mean())
        return math.sqrt(sum(gaps) / len(gaps))

    _now = _gap(scales.value, spin.value)
    _plain = _gap(False, False)
    _rng = np.random.default_rng(1)
    _q = _rng.normal(size=_d)
    _q[40] = outlier.value
    _shown = _q @ _turn if spin.value else _q
    _bars = "".join(
        f'<rect x="{5 * i}" y="{45 - 40 * max(v, 0) / max(outlier.value, 4):.1f}" width="4" '
        f'height="{max(40 * abs(v) / max(outlier.value, 4), 0.5):.1f}" fill="{RED if abs(v) > 4 else BLUE}"/>'
        for i, v in enumerate(_shown)
    )
    mo.vstack(
        [
            mo.md(
                "**8-bit numbers** double the multiplier's speed but keep only one digit. In real models a few numbers "
                "are huge, and their rounding errors are huge too. One query, 128 numbers:"
            ),
            mo.hstack([outlier, scales, spin], justify="start", wrap=True),
            drawing(640, 92, _bars),
            mo.callout(
                mo.md(f"**Error of the output: {_now:.4f}**, against {_plain:.4f} unprotected ({_plain / _now:.1f} times smaller)." if scales.value or spin.value else f"**Error of the output: {_plain:.4f}**, unprotected."),
                kind="success" if _now < 0.95 * _plain else "info",
            ),
            mo.ui.tabs(
                {
                    "Why spinning changes nothing": proof(
                        [
                            (r"M M^\top = I", "M is a rotation: random signs, then a Hadamard matrix"),
                            (r"(QM)(KM)^\top = Q\,M M^\top K^\top = QK^\top", "same scores, so forward needs no repair at all"),
                            (r"(QM)_{ik} = \sum_c Q_{ic}\,M_{ck}", "every entry of M is ±1/√d, so one outlier is spread over all d places"),
                        ]
                    ),
                    "Scales": mo.md("""
                    Each tile of Q and K has its own scale, so a score tile is multiplied by **two known numbers**. The algorithm
                    works tile by tile anyway, so this is free, and both tricks can be merged into the step before attention.
                    """),
                    "Layout": mo.md("""
                    The 8-bit multiplier only accepts V turned on its side. The producer crew flips each tile *on chip*, while the
                    multiplier is busy with the previous one. P's columns come out in a different order, so V's rows are shuffled to match.
                    """),
                    "In the paper": mo.md("""
                    The authors measured an error of 0.0091 with both tricks against 0.024 without, **2.6 times** smaller, and nearly all
                    of it from spinning. They report 8-bit results for the forward pass only. This page uses the same kind of
                    data but a simpler kernel, so its numbers differ.
                    """),
                }
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### FlashAttention-4: when the multiplier gets too fast

    A B200 multiplies twice as fast as an H100, but reads on-chip memory and computes exponentials at the
    **same** speed. The multiplier is no longer the bottleneck, so FA-4 attacks everything around it.
    """)
    return


@app.cell(hide_code=True)
def _():
    side = mo.ui.radio(
        {"forward": "f", "backward, one worker per tile": "b1", "backward, two workers share a tile": "b2"},
        value="backward, one worker per tile",
        inline=True,
    )
    return (side,)


@app.cell(hide_code=True)
def _(side):
    _load = {
        "f": [("multiplier", "both multiplications", 1024, BLUE), ("on-chip memory", "reading Q, K, V", 768, VIOLET), ("exponential unit", "softmax", 1024, ORANGE)],
        "b1": [("multiplier", "five multiplications", 2560, BLUE), ("on-chip memory", "reading inputs", 2048, VIOLET), ("on-chip memory", "writing dS", 256, VIOLET), ("on-chip memory", "dQ, out and in", 1024, VIOLET), ("exponential unit", "softmax", 1024, ORANGE)],
        "b2": [("multiplier", "five multiplications", 2560, BLUE), ("on-chip memory", "reading inputs", 1536, VIOLET), ("on-chip memory", "writing dS", 256, VIOLET), ("on-chip memory", "swapping dS", 384, VIOLET), ("on-chip memory", "dQ, out and in", 512, VIOLET), ("exponential unit", "softmax", 1024, ORANGE)],
    }[side.value]
    _svg, _at, _rows = "", {}, ["multiplier", "on-chip memory", "exponential unit"]
    for _unit, _label, _ticks, _tone in _load:
        _y = 8 + 38 * _rows.index(_unit)
        _x = _at.get(_unit, 0)
        _w = _ticks * 0.14
        _svg += block(120 + _x, _y, _w - 1, 30, _tone, _label if _w > 85 or not _x or _unit != 'on-chip memory' else "dQ" if _label[0] == 'd' else "", 0.8 if not _x or _label[0] == 'd' else 0.4)
        _at[_unit] = _x + _w
    for _unit, _x in _at.items():
        _y = 28 + 38 * _rows.index(_unit)
        _svg += f'<text x="112" y="{_y}" text-anchor="end">{_unit}</text><text x="{126 + _x:.0f}" y="{_y}" font-weight="700">{_x / 0.14:,.0f}</text>'
    _notes = {
        "f": "**Three units, almost equal loads.** Doing them one after the other would take almost three times as long, so "
        "everything must overlap. FA-4 keeps the ping-pong and moves the output's rescaling to a crew of its own.",
        "b1": "**On-chip memory is now the slowest part**, 30% above the multiplier. Backward has five multiplications whose "
        "inputs must all be read. (Pale: writing dS.)",
        "b2": "**Two workers act as one**: each reads only half of the shared inputs, 2,688 ticks instead of 3,328. The price: "
        "they swap half of dS, so that each can add up complete rows of dQ. The slow shared adds halve too. (Pale: writing and swapping dS.)",
    }
    mo.vstack(
        [
            mo.md("**Clock ticks per tile on a B200** (128 × 128, d = 128; the paper's own estimate):"),
            side,
            drawing(660, 120, _svg),
            mo.callout(mo.md(_notes[side.value]), kind="info"),
            mo.accordion(
                {
                    "How the backward pass overlaps": mo.md("""
                    FA-3 hid softmax behind one multiplication (dP). On a B200 that is too short, so FA-4 runs **dQ and dK of the
                    previous tile** at the same time. This is possible because the B200's multiplier writes to a new memory of its
                    own (TMEM, 256 KB) instead of registers. Only four result tiles fit there, so S shares its place with P, and dP
                    with dS and dQ; dK and dV keep theirs, because they are still being added up.
                    """)
                }
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    degree = mo.ui.slider(1, 5, 1, value=3, label="terms with x", show_value=True)
    skipper = mo.ui.anywidget(RowSoftmax(modes=["FA-2", "FA-4"], mode="FA-4", tile=3))
    order = mo.ui.radio({"shortest row first": 1, "longest row first": -1}, value="shortest row first", inline=True)
    team = mo.ui.slider(2, 6, 1, value=3, label="workers", show_value=True)
    return degree, order, skipper, team


@app.cell(hide_code=True)
def _(degree):
    _p = exp2_poly(degree.value)
    _x = np.linspace(0, 1, 201)[:-1]
    _error = np.abs(np.polyval(_p[::-1], _x) / 2**_x - 1)
    _data = pd.DataFrame({"x": _x, "relative error": np.maximum(_error, 1e-9)})
    _scale = alt.Scale(type="log", domain=[1e-9, 0.1], clamp=True)
    _axis = alt.Axis(tickCount=5, format=".0e")
    _curve = alt.Chart(_data).mark_line(color=ORANGE, strokeWidth=2.5).encode(x="x:Q", y=alt.Y("relative error:Q", scale=_scale, axis=_axis))
    _line = alt.Chart(pd.DataFrame({"y": [3.9e-3]})).mark_rule(color=GREY, strokeDash=[5, 4], strokeWidth=2).encode(y=alt.Y("y:Q", title="relative error"))
    _name = _line.mark_text(align="left", x=6, dy=-7, color=GREY).encode(text=alt.value("rounding to BF16"))
    _worst = _error.max()
    _tex = "1" + "".join(f" {'+' if c >= 0 else '-'} {abs(c):.4f}\\,x{'' if i == 0 else f'^{i + 1}'}" for i, c in enumerate(_p[1:]))
    exp_view = mo.vstack(
        [
            mo.md(
                r"The exponential unit is slow, but ordinary multiply-add units are free. Split $2^x = 2^{\text{whole}} \cdot "
                r"2^{\text{fraction}}$. The whole part just goes into the number's exponent bits; the fraction, between 0 and 1, "
                "gets a polynomial:"
            ),
            degree,
            mo.md(f"$$2^x \\approx {_tex}$$"),
            (_curve + _line + _name).properties(width=520, height=170),
            mo.callout(
                mo.md(
                    f"Worst error {_worst:.1e}. "
                    + ("**Good enough:** the result is rounded to BF16 anyway, which costs up to 3.9e-3, and more terms can't improve that."
                       if _worst < 1e-3 else "Rounding to BF16 costs up to 3.9e-3, so this error would show. Add a term." )
                ),
                kind="success" if _worst < 1e-3 else "warn",
            ),
            mo.md("FA-4 does this for only 10 to 25% of the numbers in a row: more would need too many registers. Try it with the slider in the FA-3 timeline above."),
        ]
    )  # fmt: skip
    return (exp_view,)


@app.cell(hide_code=True)
def _(order, team):
    _rows = [(f"{i}", i) for i in range(1, 13)][:: order.value]
    _plan, _end = hand_out(_rows, team.value)
    _best = 78 / team.value
    _u = 560 / 48
    _svg = "".join(
        block(70 + a * _u, 4 + 27 * w, (b - a) * _u - 1, 23, BLUE, n if (b - a) * _u > 14 else "", 0.8) for n, w, a, b in _plan
    )
    _svg += "".join(f'<text x="0" y="{20 + 27 * w}">worker {w + 1}</text>' for w in range(team.value))
    _x = 70 + _end * _u
    _svg += f'<path d="M{_x:.1f} 0V{27 * team.value + 4}" stroke="{RED}" stroke-width="2"/><text x="{_x + 5:.1f}" y="16">done: {_end}</text>'
    lpt_view = mo.vstack(
        [
            mo.md("With a causal mask, row 1 of the table has 1 tile and row 12 has 12. Free workers take the next row."),
            mo.hstack([order, team], justify="start", gap=2, wrap=True),
            drawing(700, 27 * team.value + 8, _svg),
            mo.callout(
                mo.md(
                    f"Finished after **{_end}**; perfect sharing would need {_best:.1f}. "
                    + ("A long row at the end leaves the other workers idle." if order.value == 1 else "Short rows fill the gaps at the end.")
                    + " Measured gain of longest-first: 4 to 8%, and 7 to 14% when all query heads share one key head."
                ),
                kind="info",
            ),
        ]
    )  # fmt: skip
    return (lpt_view,)


@app.cell(hide_code=True)
def _(exp_view, lpt_view, skipper):
    mo.ui.tabs(
        {
            "Cheaper exponentials": exp_view,
            "Skip small repairs": mo.vstack(
                [
                    mo.md(
                        "Section 2 showed that $m$ cancels *whatever it is*. So why change it for every slightly larger score? FA-4 "
                        "keeps the old $m$ until a score passes it by a factor of 256."
                    ),
                    skipper,
                ]
            ),
            "Longest rows first": lpt_view,
            "Same result every time": mo.md("""
            Shared adds into dQ arrive in random order, so two runs differ in the last digits. The *deterministic mode* makes
            workers add in a fixed order: each waits for a counter, adds, and raises it. To keep queues short, workers with
            the least to do before their first add go first. It reaches up to 75% of the normal (one-worker) speed.
            """),
            "Built in Python": mo.md("""
            FA-2 and FA-3 are C++ templates, compiled ahead of time in hundreds of versions. FA-4 is written in Python (CuTe-DSL) and
            compiled when needed: 2.5 seconds instead of 55 for a forward kernel. That also opens the door for section 5.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. FlexAttention: bring your own rule

    All of this was hand-made for a few kinds of attention. But most variants differ only in what happens to a
    score **before softmax**. So write that part, and let a compiler put it into the finished kernel.
    """)
    return


@app.cell(hide_code=True)
def _():
    MASKS = {
        "only earlier words (causal)": "return q >= kv",
        "nearby words (sliding window)": "return abs(q - kv) <= 3",
        "three separate documents": "document = [0] * 5 + [1] * 7 + [2] * 4\n    return document[q] == document[kv]",
        "documents and causal": "document = [0] * 5 + [1] * 7 + [2] * 4\n    return document[q] == document[kv] and q >= kv",
        "free prefix, then causal (prefix LM)": "return kv < 5 or q >= kv",
        "everything": "return True",
    }
    MODS = {
        "leave the score alone": "return score",
        "prefer near words (ALiBi)": "return score - 0.5 * abs(q - kv)",
        "limit large scores (soft cap)": "return 2 * math.tanh(score / 2)",
    }
    mask_pick = mo.ui.dropdown(list(MASKS), value="nearby words (sliding window)", label="mask_mod")
    mod_pick = mo.ui.dropdown(list(MODS), value="prefer near words (ALiBi)", label="score_mod")
    return MASKS, MODS, mask_pick, mod_pick


@app.cell(hide_code=True)
def _(MASKS, MODS, mask_pick, mod_pick):
    flex_code = mo.ui.code_editor(
        f"def mask_mod(b, h, q, kv):          # may word q look at word kv?\n    {MASKS[mask_pick.value]}\n\n\n"
        f"def score_mod(score, b, h, q, kv):  # the new score\n    {MODS[mod_pick.value]}",
        language="python",
        debounce=True,
    )
    mo.vstack([mo.hstack([mask_pick, mod_pick], justify="start", wrap=True), flex_code, mo.md("*Edit the code and click outside the box. `b` and `h` number the text and the head: 0 here.*")])
    return (flex_code,)


@app.cell(hide_code=True)
def _(flex_code):
    _rng = np.random.default_rng(5)
    _raw = _rng.normal(size=(16, 4)) @ _rng.normal(size=(16, 4)).T / 2
    _cells = [(q, v) for q in range(16) for v in range(16)]
    try:
        _mask = np.array([bool(x) for x in run_reader_code(flex_code.value, "mask_mod", [(0, 0, q, v) for q, v in _cells])]).reshape(16, 16)
        # The new score, and its value just above and below, to estimate the slope.
        _h = 1e-4
        _up, _mid, _down = (
            np.array([float(x) for x in run_reader_code(flex_code.value, "score_mod", [(float(_raw[q, v]) + e, 0, 0, q, v) for q, v in _cells])]).reshape(16, 16)
            for e in (_h, 0, -_h)
        )
        if not np.isfinite([_up, _mid, _down]).all():
            raise ValueError("score_mod must return ordinary numbers; use mask_mod to forbid a word")
        flex = {"mask": _mask, "raw": _raw, "score": _mid, "slope": (_up - _down) / (2 * _h), "error": ""}
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        flex = {"error": f"{type(error).__name__}: {error}"}
    return (flex,)


@app.cell(hide_code=True)
def _(flex):
    _out = mo.callout(flex["error"], kind="warn")
    if not flex["error"]:
        _tiles = block_mask(flex["mask"])
        _view = {k: flex[k].tolist() for k in ("mask", "raw", "score")} | _tiles
        _full, _partial = (sum(map(len, _tiles[k])) for k in ("full", "partial"))
        _empty = int((~flex["mask"].any(axis=1)).sum())
        _note = (
            f" **{_empty} words may look at nothing**: softmax would divide 0 by 0, so the kernel must return 0 for them."
            if _empty
            else ""
        )
        _out = mo.vstack(
            [
                mo.ui.anywidget(MaskGrid(view=_view)),
                mo.callout(
                    mo.md(f"**{_full + _partial} of 16 tiles are computed**, and only {_partial} of them check the mask.{_note}"),
                    kind="success" if _full + _partial < 16 else "info",
                ),
            ]
        )
    mo.vstack([_out])
    return


@app.cell(hide_code=True)
def _(flex_code):
    def _body(name, result):
        """The reader's function, reduced to its indented lines."""
        lines, on = [], False
        for line in flex_code.value.split("\n"):
            if line.startswith("def "):
                on = line.startswith(f"def {name}(")
            elif on and line.strip():
                lines.append(line.strip().replace("return ", f"{result} = ", 1))
        return lines or ["(not found)"]

    _score, _mask = _body("score_mod", "score"), _body("mask_mod", "allowed")
    _put = lambda lines, pad: "\n".join(f'{" " * pad}<b style="color:{ORANGE}">{html.escape(x)}</b>' for x in lines)
    _pre = lambda t: mo.Html(f'<pre style="font:12.5px/1.5 monospace;overflow-x:auto;margin:0">{t}</pre>')
    _forward = f"""for row of tiles i:                    # one worker each
    for tile j in <b>full[i] + partial[i]</b>:  # not "for all j"
        score = Q[i] @ K[j].T / √d
        <i># score_mod, pasted in:</i>
{_put(_score, 8)}
        if j in partial[i]:            <i># mask_mod, only where needed:</i>
{_put(_mask, 12)}
            score = where(allowed, score, -inf)
        <i># from here on: section 2, unchanged</i>
        update m, ℓ, o"""
    _backward = f"""for tile (i, j) in the same BlockMask:
    raw = score = Q[i] @ K[j].T / √d
    <i># the same two functions again, to get the same P:</i>
{_put(_score, 4)}
{_put(_mask, 4)}                       <i># partial tiles only</i>
    score = where(allowed, score, -inf)
    P  = exp(score - L[i])
    dS = P * (dO[i] @ V[j].T - D[i])         <i># gradient of the NEW score</i>
    <b style="color:{ORANGE}">dS = dS * slope of score_mod at raw</b>      <i># back to the raw score</i>
    dS = where(allowed, dS, 0)
    dV, dK, dQ as before                     <i># dV uses P, not dS</i>"""
    mo.vstack(
        [
            mo.md("**What the compiler makes of it.** The template is hand-tuned; only the orange lines are yours."),
            mo.ui.tabs({"Forward": _pre(_forward), "Backward": _pre(_backward)}),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    asker = mo.ui.slider(0, 15, 1, value=10, label="word q", show_value=True)
    return (asker,)


@app.cell(hide_code=True)
def _(asker, flex):
    if flex["error"] or not flex["mask"][asker.value].any():
        _table = mo.callout("This word looks at nothing, or the code has an error: no gradient to show.", kind="warn")
    else:
        _q = asker.value
        _on = flex["mask"][_q]
        _score = np.where(_on, flex["score"][_q], -np.inf)
        _p = np.exp(_score - _score.max())
        _p /= _p.sum()
        _dp = np.cos(np.arange(16.0))  # any gradient arriving from the next layer
        _ds = _p * (_dp - _p @ _dp)
        _full = _ds * flex["slope"][_q]

        def _loss(row):
            w = np.exp(row - row.max())
            return w @ _dp / w.sum()

        _nudged = []
        for _j in range(16):
            _ends = []
            for _e in (1e-4, -1e-4):  # move the raw score: score_mod turns that into slope * e
                _new = _score.copy()
                _new[_j] += _e * flex["slope"][_q, _j]
                _ends.append(_loss(_new))
            _nudged.append((_ends[0] - _ends[1]) / 2e-4)
        _show = sorted(np.flatnonzero(_on), key=lambda j: -abs(_ds[j]))[:5]
        _lines = "\n".join(
            f"| {WORDS[j]} | {flex['slope'][_q, j]:.3f} | {_ds[j]:+.4f} | {_full[j]:+.4f} | {_nudged[j]:+.4f} |" for j in sorted(_show)
        )
        _same = np.abs(_ds - _full).max() < 1e-6
        _table = mo.vstack(
            [
                mo.md(
                    f"| “{WORDS[_q]}” looks at | slope of score_mod | dS without it | dS with it | by nudging |\n"
                    f"| :--- | :--- | :--- | :--- | :--- |\n{_lines}"
                ),
                mo.callout(
                    mo.md(
                        "**This rule only shifts scores, so its slope is 1** and nothing changes. Choose the soft cap to see a difference."
                        if _same
                        else "**Without the slope, the gradient is wrong.** A capped score hardly reacts to its input any more, and "
                        "training must know that."
                    ),
                    kind="info" if _same else "success",
                ),
            ]
        )
    mo.vstack(
        [
            mo.md(
                "### The backward pass of your own rule\n"
                "PyTorch's *autograd* derives this extra step by itself; numbers learned inside `score_mod` get gradients too. "
                "This page estimates the slope."
            ),
            asker,
            _table,
            proof(
                [
                    (r"s' = f(s), \quad P = \mathrm{softmax}(s')", "f is your score_mod"),
                    (r"ds' = P \circ (dP - D)", "section 3, unchanged: it never asked where the scores came from"),
                    (r"ds = ds' \cdot f'(s)", "chain rule for one more step, entry by entry"),
                    (r"f = s + b: \;\; f' = 1", "ALiBi: free"),
                    (r"f = c \tanh(s/c): \;\; f' = 1 - \tanh^2(s/c)", "soft cap: the raw score is needed again"),
                    (r"\text{masked: } P = 0 \;\Rightarrow\; ds = 0", "forbidden words get no gradient, so their tiles are skipped backward too"),
                ]
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Why two functions?": mo.md("""
            A mask could be a `score_mod` that returns −∞. But then the kernel would load and compute every tile to find out. A separate
            `mask_mod` is evaluated **once, before** the kernel runs, and turned into the short tile lists above. Splitting full from
            partial tiles saves about another 15%, and masks combine with plain *and* and *or*.
            """),
            "Pages: words stored out of order": mo.vstack(
                [
                    mo.md(
                        "Chat servers keep K and V of many texts in one shared pool. The tile list already says *where to go next*, so "
                        "translating its numbers through a page table is enough:"
                    ),
                    drawing(
                        560,
                        122,
                        "".join(
                            f'<path d="M{95 + 80 * i} 40L{95 + 80 * j} 84" stroke="{VIOLET}" stroke-width="2"/>' + block(70 + 80 * i, 12, 50, 28, GREEN, f"{i}", 0.25)
                            for i, j in ((0, 4), (1, 1), (2, 5))
                        )
                        + "".join(block(70 + 80 * j, 84, 50, 28, GREEN if j in (1, 4, 5) else GREY, f"{j}", 0.25) for j in range(6))
                        + '<text x="0" y="31">this text</text><text x="0" y="103">the pool</text>',
                    ),
                    mo.md("Tiles 0, 1, 2 become 4, 1, 5. Your functions still receive the *original* word numbers, through the reverse table."),
                ]
            ),
            "How fast?": mo.md("""
            - Against hand-written FA-2, where that supports the variant: between **0.68 and 1.43 times** its speed.
            - Against PyTorch's general kernels with a stored mask: **5.5 to 8 times** faster, because no N × N mask is read.
            - In 2026 PyTorch added FA-4 as a second engine (`"BACKEND": "FLASH"`): **1.2 to 3.2 times** faster than the first on
              newer GPUs. There the smallest tile that can be skipped is 256 rows high, because two tiles play ping-pong.
            """),
            "In PyTorch": mo.md("""
            ```python
            import torch
            from torch.nn.attention.flex_attention import create_block_mask, flex_attention

            def causal(b, h, q, kv):
                return q >= kv

            def alibi(score, b, h, q, kv):
                return score - 0.5 * (q - kv).abs()

            mask = create_block_mask(causal, B=None, H=None, Q_LEN=N, KV_LEN=N)
            attend = torch.compile(flex_attention)
            out = attend(query, key, value, score_mod=alibi, block_mask=mask)
            ```

            *Not run here: PyTorch doesn't work in the browser.*
            """),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Putting it together

    Every optimization answers the same question: **what is everybody waiting for?** Pick a bottleneck to see who
    removed it, and what keeps the answer right.
    """)
    return


@app.cell(hide_code=True)
def _():
    # (version, optimization, bottleneck, reason, what keeps forward exact, what backward needs)
    LEDGER = [
        ("FA-1", "Work in tiles, all steps in one kernel", "big memory", "S and P are N × N; carrying them takes longer than computing them", "carry m, ℓ and o; repair by e^(m − m′)", "the same tiles"),
        ("FA-1", "Recompute P", "big memory", "storing P for later needs N × N numbers", "save one or two numbers per row", "P = exp(S − L): one more multiplication"),
        ("FA-1", "D = Σ dO · O", "big memory", "softmax's gradient needs a sum over the whole row", "–", "computed once per row from O"),
        ("FA-1", "Replay dropout", "big memory", "a table of deleted weights is N × N as well", "save the random state", "generate the same deletions again"),
        ("FA-2", "Divide once, at the end", "slow arithmetic", "non-multiplier work is 16 times dearer", "m cancels in o / ℓ", "–"),
        ("FA-2", "Save L = m + log ℓ", "slow arithmetic", "one number instead of two, and no division later", "e^L is the row's true sum", "P = exp(S − L)"),
        ("FA-2", "Rows outside, columns inside", "big memory", "the unfinished output stays on chip", "order of adding doesn't matter", "columns outside: only dQ is shared"),
        ("FA-2", "Many workers per text", "idle workers", "few heads left most workers without work", "rows are independent", "atomic adds into dQ"),
        ("FA-2", "Split Q inside a worker", "on-chip memory", "splitting K makes four drafts to add up", "each crew owns its rows", "avoided too, but some waiting stays"),
        ("FA-2", "Skip masked tiles", "wasted work", "half of a causal table is −∞", "weights there are 0", "gradients there are 0"),
        ("FA-2", "Shared keys by index", "big memory", "copies of K and V cost trips", "same numbers, read twice", "add dK, dV over the sharing heads"),
        ("FA-3", "Producer and consumer crews", "waiting for data", "loading and computing can overlap", "signals: slot full, slot free", "a third crew writes dQ"),
        ("FA-3", "Ping-pong", "exponentials", "256 times slower than multiplying", "two crews, two separate tiles", "FA-3 describes it for forward"),
        ("FA-3", "Look one tile ahead", "exponentials", "start the next S before P V is done", "one more score tile in registers", "softmax overlaps dP"),
        ("FA-3", "8-bit numbers", "multiplying", "twice as fast", "scales per block; spin Q and K", "measured for forward only"),
        ("FA-4", "Polynomial for 2^x", "exponentials", "multiply-add units are idle", "error below BF16 rounding", "–"),
        ("FA-4", "Skip small repairs", "slow arithmetic", "m barely changes after the first tiles", "any m cancels; weights stay ≤ 256", "L is still exact"),
        ("FA-4", "Overlap with the previous tile", "exponentials", "one multiplication is too short to hide softmax", "two score tiles in TMEM", "dQ and dK of the last tile run during softmax"),
        ("FA-4", "Two workers, one tile", "on-chip memory", "each reads half of the shared input", "larger tile, same sums", "swap half of dS; half as many shared adds"),
        ("FA-4", "Longest rows first", "idle workers", "a long row at the end holds up everyone", "rows are independent", "fixed order available for dQ"),
        ("Flex", "Paste in score_mod", "programming time", "every new idea needed a hand-written kernel", "applied before softmax", "multiply dS by its slope"),
        ("Flex", "BlockMask", "wasted work", "most masks empty whole tiles", "partial tiles still check", "same lists, also sorted by column"),
        ("Flex", "Pages through the tile list", "big memory", "one pool for texts of any length", "translate tile numbers", "used when answering, not training"),
    ]  # fmt: skip
    culprit = mo.ui.dropdown(["show all", *dict.fromkeys(row[2] for row in LEDGER)], value="exponentials", label="bottleneck")
    return LEDGER, culprit


@app.cell(hide_code=True)
def _(LEDGER, culprit):
    _rows = [r for r in LEDGER if culprit.value in ("show all", r[2])]
    _lines = "\n".join(f"| {v.replace('-', '\u2011')} | **{what}** | {why} | {fwd} | {bwd} |" for v, what, _, why, fwd, bwd in _rows)
    mo.vstack(
        [
            culprit,
            mo.md(f"| | What | Reason | Forward stays exact because | Backward |\n| :--- | :--- | :--- | :--- | :--- |\n{_lines}"),
            mo.md("""
            **What it added up to**, as measured by the authors:

            | Version | Chip | Best speed (trillion operations a second) | Share of the chip's maximum |
            | :--- | :--- | :--- | :--- |
            | FA-2 | A100 | 230 | 73% |
            | FA-3 | H100 | 740 | 75% |
            | FA-4 | B200 | 1,613 | 71% |

            About three quarters each time, on chips that keep getting faster. That is the point of the series.
            """),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def merge(m1, l1, o1, m2, l2, o2):
            # two halves of a row, each with its own m, l and o (not divided)
            m = max(m1, m2)
            l = l1 + l2        # fix these lines
            o = o1 + o2
            return m, l, o
        """).strip(),
        language="python",
        debounce=True,
    )
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _rng = np.random.default_rng(2)
    _calls, _want = [], []
    for _ in range(5):
        _s, _v = _rng.normal(size=8) * 4, _rng.random(8)
        _call = []
        for _part in (slice(0, 4), slice(4, 8)):
            _w = np.exp(_s[_part] - _s[_part].max())
            _call += [float(_s[_part].max()), float(_w.sum()), float(_w @ _v[_part])]
        _w = np.exp(_s - _s.max())
        _calls.append(tuple(_call))
        _want.append((_s.max(), _w.sum(), _w @ _v))
    try:
        _got = run_reader_code(editor.value, "merge", _calls)
        _good = [bool(np.allclose(g, w, atol=1e-9)) for g, w in zip(_got, _want, strict=True)]
        _ok = all(_good)
        _say = (
            "All 5 rows are right. This one function is why attention can be cut into tiles, in any order."
            if _ok
            else f"{sum(_good)} of 5 rows are right. For m1 = 0 and m2 = 2, the first half must shrink by e^(0 − 2)."
        )
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        _ok, _say = False, f"{type(error).__name__}: {error}"
    mo.vstack(
        [
            mo.md("### Your turn\nTwo workers did half a row each. Join their results (`math` is imported)."),
            editor,
            mo.callout(_say, kind="success" if _ok else "warn"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What does each trick rely on?",
            left=["Repairing the old output", "Saving only L", "Spinning Q and K", "Skipping small repairs", "The slope of score_mod"],
            right=[
                "every old weight changes by the same factor",
                "it is the logarithm of the row's true sum",
                "a rotation leaves all scores unchanged",
                "m cancels in the last division",
                "the chain rule has one more step",
            ],
            correct_matches={0: 0, 1: 1, 2: 2, 3: 3, 4: 4},
        )
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Sources and limits": mo.md("""
            Papers: [FlashAttention](https://arxiv.org/abs/2205.14135) (2022),
            [FlashAttention-2](https://arxiv.org/abs/2307.08691) (2023),
            [FlashAttention-3](https://arxiv.org/abs/2407.08608) (2024),
            [FlexAttention](https://arxiv.org/abs/2412.05496) (2024),
            [FlashAttention-4](https://arxiv.org/abs/2603.05451) (2026).
            Also PyTorch's [post on FlexAttention with FlashAttention-4](https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/)
            and the source of its [backward kernel](https://github.com/pytorch/pytorch/tree/main/torch/_inductor/kernel/flex/templates).

            Speeds are the authors' own measurements. This page runs no GPU: its attention is small NumPy code, and its
            timelines are simplified models. Left out: writing real GPU kernels, and attention that is approximate by design.
            """)
        }
    )
    return


if __name__ == "__main__":
    app.run()
