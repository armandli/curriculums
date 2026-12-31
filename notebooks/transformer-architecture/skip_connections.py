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
# title = "Skip connections, and what newest language models do instead"
# summary = "Watch a deep network go deaf, rescue it with one wire, see why plain adding still loses information, and rewire attention layers the way Kimi K3, Inkling 2 and DeepSeek-V4 do."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Skip connections")

with app.setup:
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

    # One meaning per colour, everywhere: grey = no skips, blue = plain skips and sums, gold = attention
    # over depth, purple = what you drag, and the first layer or word, green = good, red = broken.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { none: "#8a8f98", skip: "#2f7fe0", depth: "#c79200", now: "#a44bb3", good: "#15a88a", bad: "#e0442e" };
    const make = (tag, attrs = {}, text) => {
      const node = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    const div = cls => { const d = document.createElement("div"); d.className = cls; return d; };
    const button = (text, act) => { const b = document.createElement("button"); b.textContent = text; b.addEventListener("click", act); return b; };
    // Range inputs, one per [trait, label, min, max, step, text of the value].
    const knobs = (model, list) => {
      const box = div("knobs");
      const shown = list.map(([key, label, min, max, step, say]) => {
        const row = document.createElement("label"), input = document.createElement("input"), out = document.createElement("b");
        Object.assign(input, { type: "range", min, max, step });
        input.addEventListener("input", () => { model.set(key, +input.value); model.save_changes(); });
        row.append(label, input, out); box.append(row);
        return () => { input.value = model.get(key); out.textContent = say(model.get(key)); };
      });
      return [box, () => shown.forEach(f => f())];
    };
    // Follow a drag: calls move(x, y) in the drawing's own units.
    const follow = (svg, target, move) => {
      let on = false;
      const at = e => { const b = svg.getBoundingClientRect(), v = svg.viewBox.baseVal;
        move((e.clientX - b.left) / b.width * v.width, (e.clientY - b.top) / b.height * v.height); };
      target.addEventListener("pointerdown", e => { on = true; target.setPointerCapture(e.pointerId); at(e); });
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
    const arrow = (g, x1, y1, x2, y2, color, w = 2) => {
      g.append(make("line", { x1, y1, x2, y2, stroke: color, "stroke-width": w }));
      const a = Math.atan2(y2 - y1, x2 - x1), h = 3 + 2 * w; if (Math.hypot(x2 - x1, y2 - y1) < 2) return;
      g.append(make("polygon", { fill: color, points: path([[x2, y2], [x2 - h * Math.cos(a - .5), y2 - h * Math.sin(a - .5)], [x2 - h * Math.cos(a + .5), y2 - h * Math.sin(a + .5)]]) }));
    };
    const rng = seed => { let s = (seed * 2654435761) >>> 0; const u = () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
      return { u, n: () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(6.283185307 * u()) }; };
    // Text and rectangles; a row of buttons for one trait; a shape that acts as a button.
    const kit = into => ({ T: (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); into.append(n); return n; },
      R: (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); into.append(n); return n; } });
    const choice = (model, key, list) => { const bar = div("bar"), all = list.map(([v, t]) => { const b = button(t, () => { model.set(key, v); model.save_changes(); }); bar.append(b); return [v, b]; });
      return [bar, () => all.forEach(([v, b]) => b.setAttribute("aria-pressed", v === model.get(key)))]; };
    const press = (node, act) => { node.setAttribute("tabindex", 0); node.setAttribute("role", "button"); node.style.cursor = "pointer"; node.addEventListener("click", act);
      node.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); } }); return node; };
    """

    BASE_CSS = """
    .pg { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); max-width: 760px; }
    .pg svg { width: 100%; max-width: 740px; display: block; touch-action: pan-y; }
    .pg svg text { font-size: 12px; fill: light-dark(#59606b, #a9b0ba); }
    .pg svg text.big { font-size: 14px; font-weight: 700; fill: light-dark(#1f2328, #e6e6e6); }
    .pg .ink { stroke: light-dark(#1f2328, #e6e6e6); fill: none; stroke-width: 2; }
    .pg .axis { stroke: #8a8f98; } .pg .grid { stroke: #8a8f98; stroke-opacity: .25; }
    .pg .halo { paint-order: stroke; stroke: light-dark(#fff, #181c1a); stroke-width: 4px; }
    .pg .handle { cursor: grab; touch-action: none; stroke: light-dark(#fff, #181c1a); stroke-width: 2; }
    .pg .handle:focus { outline: 2px solid #2f7fe0; outline-offset: 2px; }
    .pg .knobs { display: flex; flex-wrap: wrap; gap: 6px 22px; margin: 4px 0 8px; }
    .pg .knobs label { display: flex; align-items: center; gap: 7px; }
    .pg .knobs input { width: 120px; accent-color: #2f7fe0; }
    .pg .knobs b { min-width: 44px; font-variant-numeric: tabular-nums; }
    .pg button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .pg button[aria-pressed=true] { background: #2f7fe033; border-color: #2f7fe0; }
    .pg button:disabled { opacity: .35; cursor: default; }
    .pg .bar { display: flex; flex-wrap: wrap; gap: 7px; margin: 4px 0 8px; align-items: center; }
    .pg .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; }
    """

    # Outputs of four layers for two words, drawn in two dimensions.
    NOTES = {
        "Paris": [[1.3, 0.5], [-0.4, 1.5], [0.8, -1.1], [-1.2, -0.3], [2.2, 0.9]],
        "it": [[0.3, -0.5], [1.7, 0.6], [-1.2, 0.9], [0.2, 1.9], [-0.9, -1.6]],
    }

    # Measured with PyTorch, 3 runs each: average, lowest, highest.
    # Right answers on two spirals after 1,500 steps, for 3 learning rates.
    SPIRALS = [
        (2, "without skips", "small steps", 0.999, 0.999, 1.0),
        (2, "with skips", "small steps", 0.999, 0.999, 0.999),
        (4, "without skips", "small steps", 1.0, 1.0, 1.0),
        (4, "with skips", "small steps", 1.0, 1.0, 1.0),
        (8, "without skips", "small steps", 1.0, 1.0, 1.0),
        (8, "with skips", "small steps", 1.0, 1.0, 1.0),
        (16, "without skips", "small steps", 1.0, 0.999, 1.0),
        (16, "with skips", "small steps", 1.0, 1.0, 1.0),
        (32, "without skips", "small steps", 1.0, 1.0, 1.0),
        (32, "with skips", "small steps", 1.0, 1.0, 1.0),
        (64, "without skips", "small steps", 0.772, 0.744, 0.815),
        (64, "with skips", "small steps", 1.0, 0.999, 1.0),
        (2, "without skips", "medium steps", 0.999, 0.999, 1.0),
        (2, "with skips", "medium steps", 1.0, 0.999, 1.0),
        (4, "without skips", "medium steps", 1.0, 1.0, 1.0),
        (4, "with skips", "medium steps", 1.0, 1.0, 1.0),
        (8, "without skips", "medium steps", 1.0, 0.999, 1.0),
        (8, "with skips", "medium steps", 1.0, 1.0, 1.0),
        (16, "without skips", "medium steps", 0.999, 0.999, 1.0),
        (16, "with skips", "medium steps", 1.0, 1.0, 1.0),
        (32, "without skips", "medium steps", 0.821, 0.5, 0.998),
        (32, "with skips", "medium steps", 1.0, 1.0, 1.0),
        (64, "without skips", "medium steps", 0.591, 0.51, 0.685),
        (64, "with skips", "medium steps", 1.0, 1.0, 1.0),
        (2, "without skips", "large steps", 1.0, 1.0, 1.0),
        (2, "with skips", "large steps", 1.0, 1.0, 1.0),
        (4, "without skips", "large steps", 1.0, 1.0, 1.0),
        (4, "with skips", "large steps", 1.0, 1.0, 1.0),
        (8, "without skips", "large steps", 1.0, 0.999, 1.0),
        (8, "with skips", "large steps", 1.0, 0.999, 1.0),
        (16, "without skips", "large steps", 0.666, 0.5, 0.999),
        (16, "with skips", "large steps", 1.0, 1.0, 1.0),
        (32, "without skips", "large steps", 0.51, 0.5, 0.53),
        (32, "with skips", "large steps", 0.999, 0.999, 1.0),
        (64, "without skips", "large steps", 0.5, 0.5, 0.5),
        (64, "with skips", "large steps", 1.0, 1.0, 1.0),
    ]

    # The same, after cutting one layer from the 16-layer networks trained with small steps.
    CUTS = [
        (1, "without skips", 0.479),
        (2, "without skips", 0.477),
        (3, "without skips", 0.498),
        (4, "without skips", 0.518),
        (5, "without skips", 0.558),
        (6, "without skips", 0.449),
        (7, "without skips", 0.507),
        (8, "without skips", 0.601),
        (9, "without skips", 0.5),
        (10, "without skips", 0.492),
        (11, "without skips", 0.573),
        (12, "without skips", 0.513),
        (13, "without skips", 0.412),
        (14, "without skips", 0.606),
        (15, "without skips", 0.804),
        (16, "without skips", 0.698),
        (1, "with skips", 0.588),
        (2, "with skips", 0.678),
        (3, "with skips", 0.703),
        (4, "with skips", 0.69),
        (5, "with skips", 0.852),
        (6, "with skips", 0.832),
        (7, "with skips", 0.93),
        (8, "with skips", 0.974),
        (9, "with skips", 0.996),
        (10, "with skips", 0.987),
        (11, "with skips", 0.998),
        (12, "with skips", 0.999),
        (13, "with skips", 0.999),
        (14, "with skips", 1.0),
        (15, "with skips", 1.0),
        (16, "with skips", 1.0),
    ]

    # Error on unseen Shakespeare after 1,200 steps.
    REMOVED = [
        ("no skips at all", 3.339, 3.338, 3.34, "without"),
        ("no skips around attention", 3.34, 3.339, 3.341, "without"),
        ("no skips around MLPs", 1.952, 1.93, 1.971, "without"),
        ("skips everywhere", 1.516, 1.514, 1.518, "with"),
    ]

    WIRED = [
        ("plain skips", 1.516, 1.514, 1.518, "skip"),
        ("attention over depth, every layer", 1.513, 1.5, 1.522, "depth"),
        ("attention over depth, blocks of 4", 1.53, 1.524, 1.535, "depth"),
        ("separate mixes for Query, Key, Value", 1.51, 1.501, 1.516, "depth"),
    ]

    # Average shares over depth in the trained models: one row per reading layer.
    SHARES = {
        "one": [
            [1.0],
            [0.879, 0.121],
            [0.536, 0.369, 0.096],
            [0.27, 0.138, 0.197, 0.395],
            [0.212, 0.231, 0.123, 0.206, 0.228],
            [0.159, 0.1, 0.114, 0.292, 0.258, 0.076],
            [0.14, 0.191, 0.085, 0.143, 0.144, 0.158, 0.139],
            [0.143, 0.055, 0.098, 0.186, 0.17, 0.054, 0.182, 0.111],
            [0.09, 0.135, 0.069, 0.101, 0.119, 0.109, 0.123, 0.114, 0.139],
            [0.09, 0.05, 0.079, 0.134, 0.146, 0.052, 0.125, 0.08, 0.115, 0.129],
            [0.083, 0.124, 0.063, 0.086, 0.086, 0.096, 0.086, 0.11, 0.106, 0.083, 0.078],
            [0.067, 0.053, 0.05, 0.117, 0.103, 0.048, 0.087, 0.076, 0.114, 0.105, 0.114, 0.065],
            [
                0.062,
                0.066,
                0.063,
                0.072,
                0.091,
                0.061,
                0.088,
                0.063,
                0.096,
                0.079,
                0.09,
                0.071,
                0.098,
            ],
            [
                0.077,
                0.048,
                0.054,
                0.102,
                0.087,
                0.045,
                0.086,
                0.088,
                0.077,
                0.105,
                0.052,
                0.088,
                0.056,
                0.035,
            ],
            [
                0.058,
                0.055,
                0.066,
                0.065,
                0.073,
                0.059,
                0.065,
                0.051,
                0.068,
                0.06,
                0.071,
                0.069,
                0.071,
                0.054,
                0.115,
            ],
            [
                0.06,
                0.045,
                0.062,
                0.105,
                0.079,
                0.047,
                0.076,
                0.064,
                0.093,
                0.089,
                0.064,
                0.053,
                0.062,
                0.031,
                0.054,
                0.017,
            ],
            [
                0.028,
                0.02,
                0.027,
                0.024,
                0.061,
                0.033,
                0.086,
                0.026,
                0.097,
                0.041,
                0.145,
                0.048,
                0.118,
                0.04,
                0.11,
                0.025,
                0.071,
            ],
        ],
        "Q": [
            [1.0],
            None,
            [0.613, 0.207, 0.18],
            None,
            [0.111, 0.18, 0.228, 0.247, 0.233],
            None,
            [0.057, 0.098, 0.107, 0.14, 0.135, 0.222, 0.239],
            None,
            [0.053, 0.061, 0.08, 0.123, 0.139, 0.095, 0.162, 0.079, 0.21],
            None,
            [0.057, 0.087, 0.073, 0.076, 0.105, 0.078, 0.12, 0.045, 0.125, 0.059, 0.176],
            None,
            [
                0.047,
                0.035,
                0.075,
                0.056,
                0.072,
                0.115,
                0.091,
                0.066,
                0.089,
                0.076,
                0.118,
                0.078,
                0.081,
            ],
            None,
            [
                0.042,
                0.031,
                0.058,
                0.034,
                0.059,
                0.039,
                0.072,
                0.035,
                0.074,
                0.03,
                0.093,
                0.156,
                0.115,
                0.063,
                0.1,
            ],
            None,
            None,
        ],
        "K": [
            [1.0],
            None,
            [0.253, 0.664, 0.083],
            None,
            [0.038, 0.814, 0.038, 0.059, 0.052],
            None,
            [0.034, 0.669, 0.037, 0.058, 0.053, 0.07, 0.08],
            None,
            [0.029, 0.655, 0.029, 0.046, 0.038, 0.049, 0.051, 0.058, 0.044],
            None,
            [0.052, 0.388, 0.043, 0.071, 0.055, 0.074, 0.059, 0.081, 0.047, 0.066, 0.064],
            None,
            [
                0.038,
                0.335,
                0.038,
                0.06,
                0.044,
                0.068,
                0.05,
                0.063,
                0.041,
                0.063,
                0.06,
                0.098,
                0.043,
            ],
            None,
            [
                0.042,
                0.276,
                0.044,
                0.059,
                0.043,
                0.052,
                0.051,
                0.069,
                0.043,
                0.077,
                0.059,
                0.052,
                0.044,
                0.055,
                0.034,
            ],
            None,
            None,
        ],
        "V": [
            [1.0],
            None,
            [0.497, 0.056, 0.447],
            None,
            [0.183, 0.038, 0.229, 0.25, 0.299],
            None,
            [0.106, 0.023, 0.129, 0.128, 0.199, 0.113, 0.302],
            None,
            [0.063, 0.023, 0.095, 0.089, 0.124, 0.079, 0.221, 0.13, 0.176],
            None,
            [0.074, 0.041, 0.067, 0.075, 0.08, 0.07, 0.116, 0.109, 0.081, 0.178, 0.11],
            None,
            [
                0.06,
                0.028,
                0.076,
                0.064,
                0.082,
                0.059,
                0.1,
                0.071,
                0.073,
                0.084,
                0.093,
                0.122,
                0.087,
            ],
            None,
            [
                0.049,
                0.018,
                0.066,
                0.062,
                0.071,
                0.038,
                0.095,
                0.059,
                0.079,
                0.083,
                0.075,
                0.096,
                0.082,
                0.038,
                0.091,
            ],
            None,
            None,
        ],
    }

    SKIPS = r'''
    """Three ways to wire a tower of layers: no skips, plain skips, attention over depth. Needs PyTorch."""

    import torch
    import torch.nn.functional as F
    from torch import nn


    def attend_depth(sources, query):
        """Mix earlier outputs. sources: list of (batch, words, width); query: (width,)."""
        v = torch.stack(sources)  # (sources, batch, words, width)
        k = v / (v.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()  # only directions count
        shares = (k @ query).softmax(0)  # one share per source, for every word
        return (shares.unsqueeze(-1) * v).sum(0)


    class Attention(nn.Module):
        """Causal self-attention. q, k and v may come from different mixes."""

        def __init__(self, width, heads):
            super().__init__()
            self.heads = heads
            self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
            self.maps = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(3))
            self.out = nn.Linear(width, width, bias=False)

        def forward(self, q, k, v):
            q, k, v = (
                m(n(x)).unflatten(-1, (self.heads, -1)).transpose(1, 2)
                for m, n, x in zip(self.maps, self.norms, (q, k, v))
            )
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.out(y.transpose(1, 2).flatten(-2))


    class MLP(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
            )

        def forward(self, x):
            return self.net(x)


    class Tower(nn.Module):
        """wiring: "none", "add" or "attend". Attention and MLP layers take turns.

        block: with "attend", add up this many layers before storing the sum (1 stores every layer).
        split: with "attend", give Query, Key and Value a mix each.
        """

        def __init__(self, layers, width, heads, wiring="attend", block=4, split=False):
            super().__init__()
            self.wiring, self.block = wiring, block
            self.layers = nn.ModuleList(
                MLP(width) if i % 2 else Attention(width, heads) for i in range(layers)
            )
            self.mixes = [3 if split and i % 2 == 0 else 1 for i in range(layers)] + [1]
            # Zeros: every tower starts with equal shares.
            self.queries = nn.ParameterList(nn.Parameter(torch.zeros(m, width)) for m in self.mixes)

        def run(self, i, inputs):
            if i % 2:
                return self.layers[i](inputs[0])
            return self.layers[i](*(inputs if len(inputs) == 3 else inputs * 3))

        def forward(self, x):
            if self.wiring != "attend":
                for i in range(len(self.layers)):
                    y = self.run(i, [x])
                    x = x + y if self.wiring == "add" else y
                return x
            stored, partial = [x], None
            for i in range(len(self.layers)):
                sources = stored if partial is None else [*stored, partial]
                y = self.run(i, [attend_depth(sources, q) for q in self.queries[i]])
                partial = y if partial is None else partial + y
                if (i + 1) % self.block == 0:
                    stored, partial = [*stored, partial], None
            sources = stored if partial is None else [*stored, partial]
            return attend_depth(sources, self.queries[-1][0])
    '''
    SKIPS = dedent(SKIPS).strip() + "\n"


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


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


@app.function(hide_code=True)
def part(start, end):
    """The lines of skips.py from one definition to another."""
    return SKIPS[SKIPS.index(start) : SKIPS.index(end) if end else None].strip()


@app.function(hide_code=True)
def dots(rows, colors, kinds):
    """Average, lowest and highest error of each trained model."""
    table = pd.DataFrame(rows, columns=["who", "error", "low", "high", "kind"])
    base = alt.Chart(table).encode(
        y=alt.Y("who:N", sort=None, title=None, axis=alt.Axis(labelLimit=280, labelFontSize=12)),
        color=alt.Color("kind:N", scale=alt.Scale(domain=kinds, range=colors), legend=None),
    )
    x = alt.X(
        "error:Q", title="error on unseen text (loss)", scale=alt.Scale(zero=False, padding=25)
    )
    return mo.ui.altair_chart(
        (
            base.mark_rule(strokeWidth=2).encode(x=alt.X("low:Q"), x2="high:Q")
            + base.mark_circle(size=130, opacity=1).encode(
                x=x,
                tooltip=[
                    alt.Tooltip("who:N", title="model"),
                    alt.Tooltip("error:Q", format=".3f"),
                    alt.Tooltip("low:Q", format=".3f"),
                    alt.Tooltip("high:Q", format=".3f"),
                ],
            )
            + base.mark_text(align="left", dx=12, dy=-9, fontSize=12).encode(
                x=x, text=alt.Text("error:Q", format=".2f"), color=alt.value("#8a8f98")
            )
        ).properties(width=420, height=40 * len(rows)),
        chart_selection=False,
        legend_selection=False,
    )


@app.class_definition(hide_code=True)
class Fade(anywidget.AnyWidget):
    """The learning signal travels down a tower without skips."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 270" }), say = div("say");
      const [kn, show] = knobs(model, [["layers", "Layers", 1, 60, 1, v => v], ["slope", "Slope of each layer", .5, 1.5, .01, v => v.toFixed(2)]]); box.append(kn, svg, say); el.append(box);
      const still = make("g"), live = make("g"), hands = make("g"), pen = kit(live), base = kit(still); svg.append(still, live, hands);
      const Y = e => 170 - clamp(e, -8, 8) * 11, X = (i, n) => 690 - i * 600 / n;
      [-8, -4, 0, 4, 8].forEach(e => { still.append(make("line", { x1: 82, x2: 700, y1: Y(e), y2: Y(e), class: "grid" })); base.T(74, Y(e) + 4, e ? `10${e < 0 ? "⁻" : ""}${"⁰¹²³⁴⁵⁶⁷⁸"[Math.abs(e)]}` : "1", { "text-anchor": "end" }); });
      base.T(82, 14, "layer 1"); base.T(700, 14, "last layer: the error enters here", { "text-anchor": "end" });
      const dot = make("circle", { r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "Signal at layer 1" }); hands.append(dot);
      const put = s => { model.set("slope", Math.round(clamp(s, .5, 1.5) * 100) / 100); model.save_changes(); };
      follow(svg, dot, (x, y) => put(10 ** ((170 - y) / 11 / model.get("layers")))); arrows(dot, (dx, dy) => put(model.get("slope") + .01 * (dx + dy)));
      const draw = () => { show(); live.replaceChildren(); const n = model.get("layers"), s = model.get("slope"), lg = Math.log10(s), w = Math.min(34, 600 / n - 1.5);
        for (let i = 0; i < n; i++) { const e = lg * i, v = Math.min(1, 10 ** e), hot = e > 1.5; pen.R(X(i, n) - w, 24, w, 34, hot ? C.bad : C.none, hot ? .85 : Math.max(.06, v)); }
        live.append(make("polyline", { points: path(Array.from({ length: n + 1 }, (_, i) => [X(i, n), Y(lg * i)])), fill: "none", stroke: C.none, "stroke-width": 3 }));
        dot.setAttribute("cx", X(n, n)); dot.setAttribute("cy", Y(lg * n)); const end = s ** n, t = end >= 1000 || end < .001 ? end.toExponential(0).replace("e+", " × 10^").replace("e-", " × 10^−") : end.toFixed(3);
        const m = t.match(/^(.*) × 10\^(.*)$/), nice = m ? `${m[1]} × 10<sup>${m[2]}</sup>` : t;
        say.innerHTML = `<b>${s.toFixed(2)}<sup>${n}</sup> = ${nice}</b> of the signal reaches layer 1. ` + (end < .01 ? "The first layers hear almost nothing, so they stop learning. This is a <b>vanishing gradient</b>." : end > 100 ? "The first layers get a deafening signal and jump around. This is an <b>exploding gradient</b>." : "This tower can still learn. But only slopes very close to 1 survive many layers."); };
      return listen(model, ["layers", "slope"], draw);
    } };
    """
    )
    _css = BASE_CSS
    layers = traitlets.Int(30).tag(sync=True)
    slope = traitlets.Float(0.8).tag(sync=True)


@app.class_definition(hide_code=True)
class Shatter(anywidget.AnyWidget):
    """Slopes of real random ReLU networks for neighbouring inputs."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 235" }), say = div("say"), pick = choice(model, "wire", [[false, "Without skips"], [true, "With skips"]]);
      const [kn, show] = knobs(model, [["layers", "Layers", 1, 50, 1, v => v]]); box.append(pick[0], kn, svg, say); el.append(box); const pen = kit(svg);
      const M = 160, N = 48, LAG = 4;
      const run = (L, skip) => { const r = rng(7), v = Array.from({ length: N }, () => r.n()), b = Array.from({ length: N }, () => 1.6 * r.n());
        let x = [], d = []; for (let i = 0; i < M; i++) { const t = -2 + 4 * i / (M - 1); x.push(Float64Array.from({ length: N }, (_, j) => Math.max(0, v[j] * t - b[j]))); d.push(Float64Array.from({ length: N }, (_, j) => v[j] * t > b[j] ? v[j] : 0)); }
        for (let l = 1; l < L; l++) { const W = Array.from({ length: N }, () => Float64Array.from({ length: N }, () => r.n() * Math.sqrt(2 / N)));
          const H = x.map(() => new Float64Array(N)), G = x.map(() => new Float64Array(N));
          for (let j = 0; j < N; j++) { let m = 0, q = 0; for (let i = 0; i < M; i++) m += x[i][j] / M; for (let i = 0; i < M; i++) q += (x[i][j] - m) ** 2 / M; const s = Math.sqrt(q) + 1e-6; for (let i = 0; i < M; i++) { const a = (x[i][j] - m) / s; H[i][j] = Math.max(0, a); G[i][j] = a > 0 ? d[i][j] / s : 0; } }
          const nx = [], nd = []; for (let i = 0; i < M; i++) { const y = new Float64Array(N), e = new Float64Array(N), h = H[i], g = G[i]; for (let k = 0; k < N; k++) { const w = W[k]; let p = 0, q = 0; for (let j = 0; j < N; j++) { p += w[j] * h[j]; q += w[j] * g[j]; } y[k] = skip ? x[i][k] + p : p; e[k] = skip ? d[i][k] + q : q; } nx.push(y); nd.push(e); } x = nx; d = nd; }
        let ab = 0, aa = 0, bb = 0; for (let i = 0; i + LAG < M; i++) for (let j = 0; j < N; j++) { const p = d[i][j], q = d[i + LAG][j]; ab += p * q; aa += p * p; bb += q * q; }
        const u = Array.from({ length: N }, () => r.n()), out = d.map(e => e.reduce((s, z, j) => s + z * u[j], 0)); return { out, same: ab / Math.sqrt(aa * bb) }; };
      const draw = () => { show(); pick[1](); const L = model.get("layers"), skip = model.get("wire"), { out, same } = run(L, skip), top = Math.max(...out.map(Math.abs)) || 1, X = i => 30 + i * 680 / (M - 1), Y = v => 112 - 88 * v / top; svg.replaceChildren();
        svg.append(make("line", { x1: 30, x2: 710, y1: 112, y2: 112, class: "grid" })); pen.T(30, 14, "slope of the network's output", {}); pen.T(370, 226, "one input number, from −2 to 2", { "text-anchor": "middle" });
        const pts = []; out.forEach((v, i) => { pts.push([X(i), Y(v)]); if (i + 1 < M) pts.push([X(i + 1), Y(v)]); }); svg.append(make("polyline", { points: path(pts), fill: "none", stroke: skip ? C.skip : C.none, "stroke-width": 2 }));
        const p = Math.max(0, Math.round(100 * same)); say.innerHTML = `<b>Two inputs just 0.1 apart agree ${p ? p : "about 0"}% on the slope.</b> ` + (p > 75 ? "Neighbours want similar changes, so a step that helps one input helps the next one too." : p > 20 ? "The signal is rough, but neighbours still share a trend." : "The slope is close to random noise. Each example asks for something else, and their average says little."); };
      return listen(model, ["layers", "wire"], draw);
    } };
    """
    )
    _css = BASE_CSS
    layers = traitlets.Int(30).tag(sync=True)
    wire = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Routes(anywidget.AnyWidget):
    """Five layers with skips are 32 routes. Click a layer to cut it."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"), N = 5; const [kn, show] = knobs(model, [["slope", "Slope of each layer", .05, 1, .05, v => v.toFixed(2)]]); box.append(kn, svg, say); el.append(box);
      const live = make("g"), hands = make("g"), pen = kit(live); svg.append(live, hands); const Y = l => 34 + (N - 1 - l) * 32, COL = Array.from({ length: 32 }, (_, i) => i).sort((a, b) => bits(a) - bits(b) || a - b);
      function bits(v) { let c = 0; while (v) { c += v & 1; v >>= 1; } return c; }
      const flipCut = l => { const c = [...model.get("cut")]; c[l] = !c[l]; model.set("cut", c); model.save_changes(); };
      for (let l = 0; l < N; l++) hands.append(press(make("rect", { x: 18, y: Y(l) - 3, width: 702, height: 30, rx: 6, fill: "transparent", "aria-label": `Cut layer ${l + 1}` }), () => flipCut(l)));
      const draw = () => { show(); live.replaceChildren(); const cut = model.get("cut"), a = model.get("slope"), dead = cut.some(Boolean); pen.T(66, 16, "without skips", { class: "big", "text-anchor": "middle" }); pen.T(465, 16, "with skips: one column per route", { class: "big", "text-anchor": "middle" });
        live.append(make("line", { x1: 66, x2: 66, y1: 26, y2: 200, stroke: dead ? C.bad : C.none, "stroke-width": 4, "stroke-dasharray": dead ? "4 6" : "none" }));
        for (let l = 0; l < N; l++) { pen.R(24, Y(l), 84, 24, cut[l] ? C.bad : C.none, 1); pen.T(66, Y(l) + 16, cut[l] ? "✂ cut" : `layer ${l + 1}`, { "text-anchor": "middle", style: "fill:#fff;font-weight:700" }); pen.T(196, Y(l) + 16, cut[l] ? "✂" : `layer ${l + 1}`, { "text-anchor": "end" }); }
        const sum = Array(N + 1).fill(0), all = Array(N + 1).fill(0); let live32 = 0;
        COL.forEach((r, c) => { const x = 206 + c * 16.2, k = bits(r), broken = cut.some((v, l) => v && r >> l & 1); all[k]++; if (!broken) { sum[k] += a ** k; live32++; }
          live.append(make("line", { x1: x + 6.5, x2: x + 6.5, y1: 30, y2: 194, stroke: broken ? C.bad : C.skip, "stroke-opacity": broken ? .2 : .8, "stroke-width": 1.5 }));
          for (let l = 0; l < N; l++) if (r >> l & 1) pen.R(x, Y(l), 13, 24, broken ? C.bad : C.skip, broken ? .2 : .95); });
        const tot = sum.reduce((p, q) => p + q); pen.T(206, 222, "signal carried by routes through …", { class: "big" }); let left = 206; sum.forEach((s, k) => { const x = 206 + k * 87, h = 48 * s / Math.max(...sum); pen.R(x, 300 - h, 70, h, C.skip); pen.T(x + 35, 317, `${k} layer${k === 1 ? "" : "s"}`, { "text-anchor": "middle" }); pen.T(x + 35, 294 - h, s ? s.toFixed(2) : "0", { "text-anchor": "middle" }); });
        pen.T(66, 238, "signal", { "text-anchor": "middle" }); pen.T(66, 260, dead ? "0" : (a ** N).toPrecision(2), { "text-anchor": "middle", class: "big" });
        say.innerHTML = dead ? `<b>Without skips, one cut stops everything. With skips, ${live32} of 32 routes still work.</b> Each cut removes half of the routes that are left.` : `<b>Without skips: ${a.toFixed(2)}⁵ = ${(a ** N).toPrecision(2)}. With skips: ${tot.toFixed(2)}.</b> Short routes carry ${a < .55 ? "most of" : "much of"} the signal, and the route through 0 layers always passes it on in full. Click a layer to cut it.`; };
      return listen(model, ["cut", "slope"], draw);
    } };
    """
    )
    _css = BASE_CSS
    cut = traitlets.List([False] * 5).tag(sync=True)
    slope = traitlets.Float(0.3).tag(sync=True)


@app.class_definition(hide_code=True)
class Collapse(anywidget.AnyWidget):
    """Words pass through attention layers, with and without a skip."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 318" }), say = div("say"), pick = choice(model, "wire", [[false, "Without skips"], [true, "With skips"]]), WORDS = ["the", "cat", "sat", "on", "mats"], n = 5, D = 12;
      const [kn, show] = knobs(model, [["depth", "Attention layers", 0, D, 1, v => v]]); box.append(pick[0], kn, svg, say); el.append(box);
      const live = make("g"), hands = make("g"), pen = kit(live); svg.append(live, hands); const O = [165, 160], U = 80, rms = A => Math.sqrt(A.reduce((s, p) => s + p[0] ** 2 + p[1] ** 2, 0) / n) || 1e-9;
      const turn = Array.from({ length: D }, (_, i) => i * 2.4 + 1);
      const fit = (A, s0) => { const r = Math.max(1, rms(A) / s0); return A.map(p => p.map(v => v / r)); }, step = (A, l, skip, s0) => { const Z = fit(A, s0), B = Z.map(p => { const e = Z.map(q => Math.exp(p[0] * q[0] + p[1] * q[1])), t = e.reduce((a, b) => a + b), m = [0, 1].map(k => Z.reduce((s, q, j) => s + q[k] * e[j] / t, 0)), c = Math.cos(turn[l]), d = Math.sin(turn[l]); return [c * m[0] - d * m[1], d * m[0] + c * m[1]]; }); return skip ? A.map((p, i) => [p[0] + B[i][0], p[1] + B[i][1]]) : B; };
      const apart = A => { const m = [0, 1].map(k => A.reduce((s, p) => s + p[k], 0) / n); return Math.sqrt(A.reduce((s, p) => s + (p[0] - m[0]) ** 2 + (p[1] - m[1]) ** 2, 0) / n); };
      const move = (i, x, y) => { const P = model.get("spots").map(p => [...p]); P[i] = [clamp(x, -1.8, 1.8), clamp(y, -1.6, 1.6)].map(v => Math.round(v * 100) / 100); model.set("spots", P); model.save_changes(); };
      const dots = WORDS.map((w, i) => { const c = make("circle", { r: 7, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": `Start of ${w}` }); hands.append(c); follow(svg, c, (x, y) => move(i, (x - O[0]) / U, (O[1] - y) / U)); arrows(c, (dx, dy) => { const p = model.get("spots")[i]; move(i, p[0] + .1 * dx, p[1] + .1 * dy); }); return c; });
      const draw = () => { show(); pick[1](); live.replaceChildren(); const skip = model.get("wire"), d = model.get("depth"), S = model.get("spots"), color = skip ? C.skip : C.none; const s0 = rms(S), a0 = apart(S) || 1e-9, runs = [false, true].map(k => { let A = S.map(p => [...p]); const out = [1], all = [A]; for (let l = 0; l < D; l++) { A = step(A, l, k, s0); out.push(Math.min(1.08, apart(fit(A, s0)) / a0)); all.push(A); } return { out, all }; });
        pen.T(O[0], 16, "drag the words' starting points", { "text-anchor": "middle" }); live.append(make("rect", { x: 10, y: 24, width: 310, height: 272, rx: 8, fill: "none", stroke: "#8a8f98", "stroke-opacity": .4 }));
        const at = fit(runs[+skip].all[d], s0).map(p => [O[0] + U * p[0], O[1] - U * p[1]]);
        S.forEach((p, i) => { dots[i].setAttribute("cx", O[0] + U * p[0]); dots[i].setAttribute("cy", O[1] - U * p[1]); dots[i].setAttribute("opacity", .55); live.append(make("circle", { cx: at[i][0], cy: at[i][1], r: 11, fill: color, "fill-opacity": .55, stroke: color })); pen.T(at[i][0], at[i][1] - 15, WORDS[i], { "text-anchor": "middle", class: "big halo" }); });
        const X = l => 400 + l * 26, Y = v => 270 - 220 * v; pen.T(400, 16, "how different the words still are", { class: "big" }); [0, .5, 1].forEach(v => { live.append(make("line", { x1: 400, x2: 712, y1: Y(v), y2: Y(v), class: "grid" })); pen.T(392, Y(v) + 4, 100 * v + "%", { "text-anchor": "end" }); }); [0, 4, 8, 12].forEach(l => pen.T(X(l), 290, l, { "text-anchor": "middle" })); pen.T(556, 310, "attention layers", { "text-anchor": "middle" });
        runs.forEach((q, k) => { live.append(make("polyline", { points: path(q.out.map((v, l) => [X(l), Y(v)])), fill: "none", stroke: k ? C.skip : C.none, "stroke-width": k === +skip ? 3.5 : 1.5 })); pen.R(600, 124 + k * 20, 12, 12, k ? C.skip : C.none); pen.T(618, 134 + k * 20, k ? "with skips" : "without skips"); }); const v = runs[+skip].out[d]; live.append(make("circle", { cx: X(d), cy: Y(v), r: 6, fill: color }));
        const p = Math.min(100, 100 * v); say.innerHTML = d === 0 ? "<b>No attention yet.</b> Every word stands where you put it." : skip ? `<b>${p.toFixed(0)}% of the difference is left after ${d} layer${d > 1 ? "s" : ""}.</b> Every layer adds its average, but each word keeps its own starting point in the sum.` : p < 2 ? `<b>${p < .1 ? "Less than 0.1" : p.toFixed(1)}% left: all words have become the same word.</b> No later layer can tell them apart again.` : `<b>${p.toFixed(0)}% left after ${d} layer${d > 1 ? "s" : ""}.</b> Each layer replaces every word by an average of all words. Add layers.`; };
      return listen(model, ["spots", "depth", "wire"], draw);
    } };
    """
    )
    _css = BASE_CSS
    spots = traitlets.List([[-1.3, 0.9], [0.9, 1.2], [1.4, -0.4], [-0.2, -1.2], [-1.1, -0.6]]).tag(
        sync=True
    )
    depth = traitlets.Int(2).tag(sync=True)
    wire = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Stream(anywidget.AnyWidget):
    """The plain sum grows, and every note in it becomes a smaller part."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"); const [kn, show] = knobs(model, [["layers", "Layers", 2, 96, 1, v => v], ["agree", "Layers agree", 0, 1, .05, v => Math.round(100 * v) + "%"]]); box.append(kn, svg, say); el.append(box);
      const live = make("g"), hands = make("g"), pen = kit(live); svg.append(live, hands); const X = n => 60 + n * 3.7, size = (n, c) => Math.sqrt(n + n * (n - 1) * c); const put = n => { model.set("layers", Math.round(clamp(n, 2, 96))); model.save_changes(); };
      const dot = make("circle", { r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "Layers" }); hands.append(dot); follow(svg, dot, x => put((x - 60) / 3.7)); arrows(dot, (dx, dy) => put(model.get("layers") + dx + dy));
      const draw = () => { show(); live.replaceChildren(); const n = model.get("layers"), c = model.get("agree"), H = size(n, c), top = Math.max(10, size(96, c)), Y = v => 290 - 150 * v / top, w = 700 / n;
        pen.T(20, 16, "what the next layer reads: every output so far, one share each", { class: "big" }); for (let i = 0; i < n; i++) pen.R(20 + i * w, 26, Math.max(1, w - Math.min(2, w * .2)), 34, i === 0 ? C.now : C.skip, i === 0 || i === n - 1 ? 1 : .4); pen.T(20, 78, "layer 1"); pen.T(720, 78, `layer ${n}`, { "text-anchor": "end" });
        pen.T(60, 122, "size of the sum", { class: "big" }); [0, .5, 1].forEach(f => { live.append(make("line", { x1: 60, x2: 415, y1: Y(f * top), y2: Y(f * top), class: "grid" })); pen.T(52, Y(f * top) + 4, Math.round(f * top), { "text-anchor": "end" }); }); live.append(make("polyline", { points: path(Array.from({ length: 96 }, (_, i) => [X(i + 1), Y(size(i + 1, c))])), fill: "none", stroke: C.skip, "stroke-width": 3 })); pen.T(238, 316, "layers added up (drag the dot)", { "text-anchor": "middle" }); dot.setAttribute("cx", X(n)); dot.setAttribute("cy", Y(H));
        const turn = Math.atan2(Math.sqrt(1 - Math.min(1, (((n - 1) * c) / size(n - 1, c)) ** 2)), size(n - 1, c) + (n - 1) * c / size(n - 1, c)) * 180 / Math.PI, clear = (1 + (n - 1) * c) / H; pen.T(460, 122, `after ${n} layers`, { class: "big" });
        [["size of one layer's output", 1, "1"], ["layer 1's output after rescaling to size 1", 1 / H, (1 / H).toFixed(2)], [`layer ${n} can still turn the sum by`, turn / 90, turn.toFixed(turn < 10 ? 1 : 0) + "°"]].forEach(([t, v, s], i) => { const y = 142 + i * 52; pen.T(460, y + 4, t); pen.R(460, y + 12, 210, 12, C.none, .2); pen.R(460, y + 12, Math.max(1, 210 * v), 12, i === 1 ? C.now : C.skip); pen.T(680, y + 22, s, { class: "big" }); });
        say.innerHTML = c > .9 ? `<b>All layers say the same,</b> so the sum grows to ${H.toFixed(0)}, and nobody adds anything new.` : `<b>${n} outputs, each 1/${n} of the list.</b> The sum has size ${H.toFixed(1)}, and every layer rescales it before reading. So layer 1 fades, although nobody deleted it, and new layers must shout to be heard.`; };
      return listen(model, ["layers", "agree"], draw);
    } };
    """
    )
    _css = BASE_CSS
    layers = traitlets.Int(24).tag(sync=True)
    agree = traitlets.Float(0.0).tag(sync=True)


@app.class_definition(hide_code=True)
class Choose(anywidget.AnyWidget):
    """Drag a layer's query and see which earlier outputs it reads."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"), pick = choice(model, "word", [["Paris", "Word: “Paris”"], ["it", "Word: “it”"]]); const put = (x, y) => { model.set("query", [clamp(x, -2.8, 2.8), clamp(y, -2.8, 2.8)].map(v => Math.round(v * 100) / 100)); model.save_changes(); }; pick[0].append(button("Set the query to zero", () => put(0, 0))); box.append(pick[0], svg, say); el.append(box);
      const live = make("g"), hands = make("g"), pen = kit(live); svg.append(live, hands); const O = [165, 165], U = 52, hand = make("circle", { r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "Query" }); hands.append(hand); follow(svg, hand, (x, y) => put((x - O[0]) / U, (O[1] - y) / U)); arrows(hand, (dx, dy) => { const q = model.get("query"); put(q[0] + .1 * dx, q[1] + .1 * dy); });
      const draw = () => { pick[1](); live.replaceChildren(); const V = model.get("notes")[model.get("word")], names = model.get("names"), q = model.get("query"), K = V.map(v => { const r = Math.hypot(...v) / Math.SQRT2; return v.map(x => x / r); }), e = K.map(k => Math.exp(k[0] * q[0] + k[1] * q[1])), t = e.reduce((a, b) => a + b), p = e.map(x => x / t), h = [0, 1].map(k => V.reduce((s, v, i) => s + p[i] * v[k], 0)), H = Math.hypot(...h), plain = [0, 1].map(k => V.reduce((s, v) => s + v[k], 0)), at = v => [O[0] + U * v[0], O[1] - U * v[1]];
        live.append(make("rect", { x: 8, y: 8, width: 314, height: 314, rx: 8, fill: "none", stroke: "#8a8f98", "stroke-opacity": .4 })); V.forEach((v, i) => { const [x, y] = at(v), l = Math.hypot(...v); arrow(live, ...O, x, y, C.skip, 1.5 + 4 * p[i]); pen.T(x + 13 * v[0] / l, y - 13 * v[1] / l + 4, i, { "text-anchor": "middle", class: "big halo" }); });
        const Q = at(q); live.append(make("line", { x1: O[0], y1: O[1], x2: Q[0], y2: Q[1], stroke: C.now, "stroke-width": 2, "stroke-dasharray": "5 4" })); hand.setAttribute("cx", Q[0]); hand.setAttribute("cy", Q[1]); if (H > .04) arrow(live, ...O, ...at(h), C.depth, 5);
        pen.T(350, 20, "what layer 5 reads", { class: "big" }); V.forEach((v, i) => { const y = 34 + i * 36; pen.T(350, y + 16, names[i]); pen.R(480, y + 2, 200, 20, C.none, .15); pen.R(480, y + 2, Math.max(1, 200 * p[i]), 20, C.depth); pen.T(688, y + 17, Math.round(100 * p[i]) + "%", { class: "big" }); });
        [["your query (drag the dot)", C.now], ["outputs of earlier layers", C.skip], [`their mix, size ${H.toFixed(2)}`, C.depth]].forEach(([s, c], i) => { pen.R(350, 232 + i * 22, 13, 13, c); pen.T(370, 243 + i * 22, s); }); pen.T(350, 312, `Plain adding would give size ${Math.hypot(...plain).toFixed(2)}, the same for every layer.`);
        const m = p.indexOf(Math.max(...p)), ql = Math.hypot(...q); say.innerHTML = ql < .05 ? "<b>A zero query scores everything 0, so all shares are equal.</b> This is where training starts: a plain average." : p[m] > .6 ? `<b>This layer reads mostly “${names[m]}”.</b> A longer query makes a sharper choice. Now switch the word: the query stays, the shares change.` : `<b>A soft choice:</b> “${names[m]}” leads with ${Math.round(100 * p[m])}%. Outputs that point the same way as the query win, however long or short they are.`; };
      return listen(model, ["query", "word"], draw);
    } };
    """
    )
    _css = BASE_CSS
    notes = traitlets.Dict({}).tag(sync=True)
    names = traitlets.List([]).tag(sync=True)
    query = traitlets.List([0.5, -1.3]).tag(sync=True)
    word = traitlets.Unicode("Paris").tag(sync=True)


@app.class_definition(hide_code=True)
class Blocks(anywidget.AnyWidget):
    """Which sources each layer can tell apart, for each block size."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"), L = 24, pick = choice(model, "block", [[1, "Store every layer"], [2, "Blocks of 2"], [4, "of 4"], [6, "of 6"], [12, "of 12"], [24, "of 24"]]); const [kn, show] = knobs(model, [["row", "Reading layer", 1, L, 1, v => v]]); box.append(pick[0], kn, svg, say); el.append(box); const live = make("g"), hands = make("g"), pen = kit(live); svg.append(live, hands);
      const S = 12, X = s => 70 + s * S, Y = r => 24 + (r - 1) * S; hands.append(make("rect", { x: 70, y: 24, width: 25 * S, height: L * S, fill: "transparent", style: "cursor:pointer" })); hands.firstChild.addEventListener("click", e => { const b = svg.getBoundingClientRect(); model.set("row", clamp(1 + Math.floor(((e.clientY - b.top) / b.height * 330 - 24) / S), 1, L)); model.save_changes(); });
      const groups = (r, B) => { const g = [[0, 0]], done = Math.floor((r - 1) / B); for (let b = 0; b < done; b++) g.push([b * B + 1, (b + 1) * B]); if ((r - 1) % B) g.push([done * B + 1, r - 1, true]); return g; };
      const draw = () => { pick[1](); show(); live.replaceChildren(); const B = model.get("block"), row = model.get("row"); pen.T(70, 14, "what it can choose from: start, layer 1, layer 2, …"); pen.T(62, 34, "layer 1", { "text-anchor": "end" }); pen.T(62, 24 + L * S - 2, "layer 24", { "text-anchor": "end" });
        for (let r = 1; r <= L; r++) groups(r, B).forEach(([a, b, part], i) => pen.R(X(a) + .7, Y(r) + .7, (b - a + 1) * S - 1.4, S - 1.4, a === 0 ? C.now : part ? C.skip : C.depth, r === row ? 1 : part || a === 0 ? .45 : i % 2 ? .35 : .55)); live.append(make("rect", { x: 68, y: Y(row) - 1.5, width: 25 * S + 4, height: S + 3, fill: "none", class: "ink", rx: 3 }));
        const g = groups(row, B), kept = L / B + 1; pen.T(420, 34, `Layer ${row} chooses between`, { class: "big" }); const many = g.length > 9, rows = many ? [...g.slice(0, 4), null, ...g.slice(-4)] : g; rows.forEach((q, i) => { const y = 46 + i * 21; if (!q) return pen.T(440, y + 11, `… ${g.length - 8} more …`); const [a, b, part] = q; pen.R(420, y, 13, 13, a === 0 ? C.now : part ? C.skip : C.depth, .9); pen.T(440, y + 11, a === 0 ? "the word itself (start)" : a === b ? `layer ${a}${part ? ", so far" : ""}` : `sum of layers ${a} to ${b}${part ? ", so far" : ""}`); });
        pen.T(420, 270, "lists to keep per word", { class: "big" }); pen.R(420, 280, 250, 14, C.none, .2); pen.R(420, 280, 250 * kept / 25, 14, C.depth); pen.T(680, 292, kept, { class: "big" }); pen.T(420, 312, "plain skips keep 1");
        say.innerHTML = B === 1 ? "<b>Full attention over depth.</b> Every layer can pick any earlier one, but all outputs must stay in memory." : B === 24 ? "<b>Nearly back to plain skips.</b> Only the word itself is still separate; all layers disappear in one sum." : `<b>${kept} lists instead of 25.</b> Inside a block, outputs are simply added. A layer can pick a block, but no longer a single layer in it.`; };
      return listen(model, ["block", "row"], draw);
    } };
    """
    )
    _css = BASE_CSS
    block = traitlets.Int(4).tag(sync=True)
    row = traitlets.Int(15).tag(sync=True)


@app.class_definition(hide_code=True)
class Learned(anywidget.AnyWidget):
    """Measured shares of a small language model trained with attention over depth."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 345" }), say = div("say"), pick = choice(model, "view", [["one", "One mix per layer"], ["Q", "Query's mix"], ["K", "Key's mix"], ["V", "Value's mix"]]); const [kn, show] = knobs(model, [["row", "Reading layer", 1, 17, 1, v => v === 17 ? "output" : v]]); box.append(pick[0], kn, svg, say); el.append(box); const live = make("g"), pen = kit(live), hit = make("rect", { x: 80, y: 24, width: 306, height: 306, fill: "transparent", style: "cursor:pointer" }); svg.append(live, hit);
      hit.addEventListener("click", e => { const b = svg.getBoundingClientRect(); let r = 1 + Math.floor(((e.clientY - b.top) / b.height * 345 - 24) / 18); model.set("row", clamp(r, 1, 17)); model.save_changes(); });
      const kind = i => i === 0 ? "the word itself" : i === 17 ? "the output" : `layer ${i} (${i % 2 ? "attention" : "MLP"})`;
      const draw = () => { pick[1](); show(); live.replaceChildren(); const v = model.get("view"), M = model.get("shares")[v], row = model.get("row"); pen.T(80, 14, "read from: the word itself, layer 1, layer 2, …"); pen.T(72, 37, "layer 1", { "text-anchor": "end" }); pen.T(72, 325, "output", { "text-anchor": "end" });
        M.forEach((R, r) => { for (let s = 0; s <= r; s++) pen.R(80 + s * 18, 24 + r * 18, 17, 17, R ? C.depth : C.none, R ? Math.max(.05, Math.min(1, R[s] * 1.6)) : .08); }); live.append(make("rect", { x: 78, y: 22.5 + (row - 1) * 18, width: 310, height: 20, fill: "none", class: "ink", rx: 3 }));
        const R = M[row - 1]; pen.T(420, 34, `What ${kind(row)} reads`, { class: "big" }); if (!R) { pen.T(420, 60, "MLP layers have no Query, Key or Value."); say.innerHTML = "<b>Pick an attention layer:</b> 1, 3, 5, …"; return; }
        const top = R.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 6); top.forEach(([p, i], k) => { const y = 46 + k * 40; pen.T(420, y + 12, kind(i)); pen.R(420, y + 17, 240, 12, C.none, .15); pen.R(420, y + 17, 240 * p, 12, C.depth); pen.T(668, y + 28, Math.round(100 * p) + "%", { class: "big" }); }); pen.T(420, 312, `equal shares would be ${Math.round(100 / row)}% each`);
        say.innerHTML = row === 1 ? "<b>Layer 1 has no choice:</b> only the word itself exists so far." : `<b>${kind(top[0][1])[0].toUpperCase() + kind(top[0][1]).slice(1)} leads with ${Math.round(100 * top[0][0])}%.</b> A stronger colour means a larger share. Plain skips would paint every row in one shade.`; };
      return listen(model, ["view", "row"], draw);
    } };
    """
    )
    _css = BASE_CSS
    shares = traitlets.Dict({}).tag(sync=True)
    view = traitlets.Unicode("one").tag(sync=True)
    row = traitlets.Int(9).tag(sync=True)


@app.class_definition(hide_code=True)
class Wiring(anywidget.AnyWidget):
    """How five designs feed Query, Key and Value of an attention layer."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"); say.style.minHeight = "5.8em"; const pick = choice(model, "design", [["plain", "Plain skips"], ["k3", "Kimi K3"], ["ink", "Inkling 2"], ["moda", "MoDA"], ["v4", "DeepSeek-V4"]]); box.append(pick[0], svg, say); el.append(box); const pen = kit(svg);
      const node = (x, y, w, t, c, o = .25, h = 30) => { pen.R(x, y - h / 2, w, h, c, o, { stroke: c, rx: 7 }); pen.T(x + w / 2, y + 4, t, { "text-anchor": "middle" }); }, wire = (x1, y1, x2, y2, c, w = 2, o = .8) => svg.append(make("path", { d: `M${x1},${y1} C${(x1 + x2) / 2},${y1} ${(x1 + x2) / 2},${y2} ${x2},${y2}`, fill: "none", stroke: c, "stroke-width": w, "stroke-opacity": o }));
      const PORT = { Q: 70, K: 115, V: 160, MLP: 268 };
      const draw = () => { pick[1](); svg.replaceChildren(); const d = model.get("design"); pen.R(560, 40, 160, 152, C.none, .1, { stroke: C.none, rx: 10 }); pen.T(660, 119, "Attention", { "text-anchor": "middle", class: "big" }); pen.R(560, 240, 160, 56, C.none, .1, { stroke: C.none, rx: 10 }); pen.T(645, 272, "MLP", { "text-anchor": "middle", class: "big" }); Object.entries(PORT).forEach(([k, y]) => { if (k !== "MLP") node(568, y, 34, k, C.none, .3); });
        const SRC = [["the word itself", 50], ["block 1", 105], ["block 2", 160], ["this block so far", 215]], sources = () => SRC.forEach(([t, y], i) => node(20, y, 130, t, i === 0 ? C.now : i === 3 ? C.skip : C.depth)), mix = (y, t, to) => { SRC.forEach(([, s], i) => wire(150, s, 330, y, C.depth, 1.5 + ((i * 7 + y) % 5) * .8, .5)); node(330, y, 110, t, C.depth, .6); to.forEach(p => wire(440, y, p === 268 ? 560 : 568, p, C.depth, 2.5)); };
        if (d === "plain") { node(20, 160, 200, "one sum of everything", C.skip, .4, 44); [70, 115, 160].forEach(p => wire(220, 160, 568, p, C.skip, 2.5)); wire(220, 160, 560, 268, C.skip, 2.5); }
        if (d === "k3") { sources(); mix(115, "mix for attention", [70, 115, 160]); mix(268, "mix for MLP", [268]); }
        if (d === "ink") { sources(); mix(70, "mix for Query", [70]); mix(115, "mix for Key", [115]); mix(160, "mix for Value", [160]); mix(268, "mix for MLP", [268]); }
        if (d === "moda") { node(20, 70, 200, "one sum of everything", C.skip, .4, 44); [70, 115, 160].forEach(p => wire(220, 70, 568, p, C.skip, 2)); wire(220, 70, 560, 268, C.skip, 2); [["Key, Value of layer 1", 170], ["Key, Value of layer 2", 215], ["Key, Value of layer 3", 260]].forEach(([t, y]) => { node(20, y, 200, t, C.depth); wire(220, y, 568, 119, C.depth, 2); wire(220, y, 568, 164, C.depth, 2); }); }
        if (d === "v4") { [0, 1, 2, 3].forEach(i => { const y = 60 + i * 55; node(20, y, 100, `stream ${i + 1}`, C.skip, .4); [0, 1, 2, 3].forEach(j => wire(120, y, 230, 60 + j * 55, C.skip, i === j ? 4 : 1.2, .55)); node(230, 60 + i * 55, 100, `stream ${i + 1}`, C.skip, .4); wire(330, 60 + i * 55, 400, 142, C.skip, 1.8); }); pen.T(175, 28, "mixing table", { "text-anchor": "middle" }); node(400, 142, 90, "blend", C.skip, .6); [70, 115, 160, 268].forEach(p => wire(490, 142, p === 268 ? 560 : 568, p, C.skip, 2)); pen.T(365, 310, "each layer blends, then writes back to all four", { "text-anchor": "middle" }); }
        say.innerHTML = { plain: "<b>Plain skips: the standard since 2015.</b> Query, Key, Value and the MLP all read the same sum. Nobody can ask for a single earlier layer.",
          k3: "<b>Kimi K3 (2.8 trillion weights): block attention residuals.</b> Each attention layer has one learned query over depth, whose mix feeds Query, Key and Value. Each MLP has its own. Layers are stored in blocks of 12.",
          ink: "<b>Inkling 2 Small (48 layers, blocks of 6): separate mixes.</b> In every sixth layer, which looks at the whole text, Query, Key and Value each choose their own mix. The other layers use one mix. DeepCrossAttention proposed the split in 2025.",
          moda: "<b>Mixture-of-depths attention: a research design.</b> The skips stay plain. But when a word attends to other words, it can also attend to its own Keys and Values from earlier layers. One softmax shares attention between words and depth.",
          v4: "<b>DeepSeek-V4: manifold-constrained hyper-connections.</b> Instead of storing history, it carries four sums side by side. A small table mixes them between layers, and each layer blends them for its input. The next picture shows why the table must be tamed." }[d]; };
      return listen(model, ["design"], draw);
    } };
    """
    )
    _css = BASE_CSS
    design = traitlets.Unicode("k3").tag(sync=True)


@app.class_definition(hide_code=True)
class Mixing(anywidget.AnyWidget):
    """Products of mixing tables, free or tamed by Sinkhorn-Knopp."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 290" }), say = div("say"), pick = choice(model, "tame", [[false, "Free tables"], [true, "Tamed tables"]]); const [kn, show] = knobs(model, [["layers", "Layers", 1, 60, 1, v => v], ["wild", "How far training moves them", 0, .5, .02, v => v.toFixed(2)]]); box.append(pick[0], kn, svg, say); el.append(box); const pen = kit(svg), N = 4, L = 60;
      const mul = (A, B) => A.map(r => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
      const tame = A => { let M = A.map(r => r.map(v => Math.exp(4 * v))); for (let t = 0; t < 60; t++) { M = M.map(r => { const s = r.reduce((a, b) => a + b); return r.map(v => v / s); }); const c = M[0].map((_, j) => M.reduce((s, r) => s + r[j], 0)); M = M.map(r => r.map((v, j) => v / c[j])); } return M; };
      const draw = () => { show(); pick[1](); svg.replaceChildren(); const w = model.get("wild"), n = model.get("layers"), T = model.get("tame"), r = rng(12), raw = Array.from({ length: L }, () => Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => (i === j ? 1 : 0) + w * (r.n() + .35)))), gain = [raw, raw.map(tame)].map(S => { let P = S[0]; const g = [P]; for (let l = 1; l < L; l++) { P = mul(S[l], P); g.push(P); } return g.map(Q => Math.max(...Q.map(v => v.reduce((a, b) => a + Math.abs(b), 0)))); });
        const M = T ? tame(raw[0]) : raw[0]; pen.T(20, 16, "the table of layer 1", { class: "big" }); M.forEach((q, i) => { q.forEach((v, j) => { pen.R(20 + j * 48, 28 + i * 42, 45, 39, v < 0 ? C.bad : C.skip, Math.min(1, .1 + Math.abs(v) * .7)); pen.T(42 + j * 48, 52 + i * 42, v.toFixed(2), { "text-anchor": "middle" }); }); pen.T(220, 52 + i * 42, q.reduce((a, b) => a + b, 0).toFixed(2), { class: "big" }); }); M[0].forEach((_, j) => pen.T(42 + j * 48, 216, M.reduce((s, q) => s + q[j], 0).toFixed(2), { "text-anchor": "middle", class: "big" })); pen.T(20, 240, "bold: sums of rows and columns");
        const X = l => 345 + (l - 1) * 6.2, Y = v => 200 - 26 * clamp(Math.log10(Math.max(v, 1e-9)), -1, 6.4); pen.T(345, 16, "largest growth after this many layers", { class: "big" }); [0, 2, 4, 6].forEach(e => { svg.append(make("line", { x1: 345, x2: 716, y1: Y(10 ** e), y2: Y(10 ** e), class: "grid" })); pen.T(338, Y(10 ** e) + 4, "× " + (10 ** e).toLocaleString("en"), { "text-anchor": "end", style: "font-size:11px" }); }); [1, 20, 40, 60].forEach(l => pen.T(X(l), 248, l, { "text-anchor": "middle" })); pen.T(530, 270, "layers", { "text-anchor": "middle" });
        gain.forEach((g, k) => { svg.append(make("polyline", { points: path(g.map((v, i) => [X(i + 1), Y(v)])), fill: "none", stroke: k ? C.good : C.bad, "stroke-width": k === +T ? 3.5 : 1.5 })); }); const v = gain[+T][n - 1]; svg.append(make("circle", { cx: X(n), cy: Y(v), r: 6, fill: T ? C.good : C.bad }));
        say.innerHTML = T ? "<b>Growth is exactly 1 at every depth.</b> Every entry is positive, and every row and column adds up to 1. So each stream becomes a weighted average of the streams." : v > 100 ? `<b>After ${n} layers, a stream can grow ${v >= 1e6 ? "more than a million" : Math.round(v).toLocaleString("en")} times.</b> Small excesses multiply, just like the slopes in section 1.` : `<b>Growth × ${v.toFixed(1)} after ${n} layers.</b> ${w ? "Harmless so far. Add layers." : "The tables still pass every stream on unchanged."}`; };
      return listen(model, ["layers", "wild", "tame"], draw);
    } };
    """
    )
    _css = BASE_CSS
    layers = traitlets.Int(30).tag(sync=True)
    wild = traitlets.Float(0.16).tag(sync=True)
    tame = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Whole(anywidget.AnyWidget):
    """One tower, three wirings, and what each does to the message of layer 1."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 300" }), say = div("say"), pick = choice(model, "wiring", [["none", "No skips"], ["skip", "Plain skips"], ["depth", "Attention over depth"]]), sizes = choice(model, "block", [[1, "Store every layer"], [2, "Blocks of 2"], [4, "of 4"], [8, "of 8"]]); const [kn, show] = knobs(model, [["layers", "Layers", 8, 96, 8, v => v], ["focus", "Strength of the query", 0, 6, .25, v => v.toFixed(2)]]); box.append(pick[0], sizes[0], kn, svg, say); el.append(box); const pen = kit(svg);
      const draw = () => { show(); pick[1](); sizes[1](); const k = model.get("wiring"), L = model.get("layers"), B = model.get("block"); sizes[0].style.opacity = k === "depth" ? 1 : .4; svg.replaceChildren(); const f = model.get("focus"), color = C[k], n = L / B + 1, match = f / Math.sqrt(B), p = Math.exp(match) / (Math.exp(match) + n - 1);
        const w = 660 / L; for (let i = 0; i < L; i++) pen.R(40 + i * w, 80, Math.max(1.5, w - 2), 40, i === 0 ? C.now : color, i === 0 ? 1 : .55); pen.T(40, 140, "layer 1 writes a message"); pen.T(700, 140, "the top reads it", { "text-anchor": "end" });
        const arc = (x1, x2, h, c, o, s = 2) => svg.append(make("path", { d: `M${x1},78 Q${(x1 + x2) / 2},${78 - h} ${x2},78`, fill: "none", stroke: c, "stroke-width": s, "stroke-opacity": o })); if (k === "skip") for (let i = 0; i < L; i++) arc(40 + i * w, 40 + (i + 1) * w, Math.min(34, w * 1.6), color, .9); if (k === "depth") for (let b = 0; b < L / B; b++) { const x = 40 + (b + .5) * B * w; arc(x, 700, 20 + (700 - x) * .19, color, b === 0 ? 1 : .3, b === 0 ? 1.5 + 5 * p : 1); }
        const clear = k === "none" ? 0 : k === "skip" ? 1 / Math.sqrt(L + 1) : p / Math.sqrt(p * p * B + (1 - p) ** 2 / (n - 1) ** 2 * (1 + (n - 2) * B)), back = k === "none" ? .8 ** (L - 1) : k === "skip" ? 1 : p, keep = k === "depth" ? n : 1, pct = v => v < .001 ? "≈ 0%" : (100 * v).toFixed(v < .1 ? 1 : 0) + "%";
        [["Learning signal on the shortest route to layer 1", back, pct(back), back > .05], ["How clearly the top can read layer 1's message", clear, pct(clear), clear > .3], ["Lists to keep per word", keep / 97, keep, keep < 14]].forEach(([t, v, s, ok], i) => { const y = 160 + i * 46; pen.T(40, y + 8, t); pen.R(40, y + 14, 560, 14, C.none, .18); pen.R(40, y + 14, Math.max(1.5, 560 * v), 14, ok ? C.good : C.bad); pen.T(612, y + 26, s, { class: "big" }); });
        say.innerHTML = k === "none" ? "<b>The first layers can't learn, and their message is overwritten by the next layer.</b> Blocks and queries only matter with attention over depth." : k === "skip" ? `<b>Learning works at any depth. Reading doesn't:</b> the message is one of ${L + 1} equal voices. Now switch to attention over depth.` : clear > .3 && keep < 14 ? "<b>All three are green.</b> The query finds the message, and blocks keep memory small. Now make the tower deeper." : f < .3 ? "<b>A zero query only averages,</b> so the message is as hidden as in the plain sum. Make the query longer." : keep >= 14 ? "<b>Readable, but expensive.</b> Every stored list must stay in memory. Try larger blocks." : "<b>Not clear enough yet.</b> The query is too short for this many sources, or the block adds too many voices to the message."; };
      return listen(model, ["wiring", "layers", "block", "focus"], draw);
    } };
    """
    )
    _css = BASE_CSS
    wiring = traitlets.Unicode("skip").tag(sync=True)
    layers = traitlets.Int(48).tag(sync=True)
    block = traitlets.Int(4).tag(sync=True)
    focus = traitlets.Float(5.0).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Skip connections, and what the newest language models do instead

    A **skip connection** carries a layer's input around the layer and adds it to the output. This one wire made deep networks trainable, and the newest language models are now rebuilding it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Deep towers<br/>go deaf"] -->|"add the<br/>input back"| B["2. The skip<br/>connection"]
        B -->|"try it on<br/>attention"| C["3. Words stay<br/>different"]
        B -->|"but everything is<br/>added equally"| D["4. The sum<br/>gets crowded"]
        D -->|"choose instead<br/>of adding"| E["5. Attention<br/>over depth"]
        C -->|"rewire Query,<br/>Key and Value"| F["6. Newest<br/>models"]
        E -->|"rewire Query,<br/>Key and Value"| F
    """)
    return


@app.cell(hide_code=True)
def _():
    score_a = mo.ui.slider(-3, 3, 0.5, value=2, label="score A", show_value=True)
    score_b = mo.ui.slider(-3, 3, 0.5, value=1, label="score B", show_value=True)
    score_c = mo.ui.slider(-3, 3, 0.5, value=-1, label="score C", show_value=True)
    return score_a, score_b, score_c


@app.cell(hide_code=True)
def _(score_a, score_b, score_c):
    _e = np.exp([score_a.value, score_b.value, score_c.value])
    _bars = "".join(
        f'<div style="display:flex;gap:8px;align-items:center;margin:4px 0">{_n}<div style="width:{260 * _p:.0f}px;height:14px;border-radius:3px;background:#c79200"></div>{100 * _p:.0f}%</div>'
        for _n, _p in zip("ABC", _e / _e.sum())
    )
    mo.accordion(
        {
            "Optional refresher: layers, slopes and the learning signal": mo.md(r"""
            A network is a tower of **layers**. Each layer multiplies its input by a table of weights and bends the result, for example with **ReLU**, which turns negative numbers into 0.

            To learn, the error at the top is traced back down. If a small change of a layer's input changes its output $s$ times as much, the layer has **slope** $s$. Slopes multiply along the way (the *chain rule*): two layers with slopes 0.5 and 0.8 pass on $0.5 \cdot 0.8 = 0.4$ of the signal. This signal is called the **gradient**.
            """),
            "Optional refresher: lists of numbers, size and dot product": mo.md(r"""
            Inside a language model, a word is a list of numbers (a **vector**), which you can draw as an arrow. Its **size** is the arrow's length: $|v| = \sqrt{v_1^2 + v_2^2 + \dots}$

            The **dot product** $q \cdot k = q_1 k_1 + q_2 k_2 + \dots$ is large when two arrows point the same way, 0 at a right angle, and negative when they point apart. So $|a + b|^2 = |a|^2 + |b|^2 + 2\,a \cdot b$. In long lists, two random arrows are nearly at a right angle.
            """),
            "Optional refresher: softmax turns scores into shares": mo.vstack(
                [
                    mo.md(
                        r"Raise $e \approx 2.718$ to each score, then divide by the total. The shares are positive and add up to 100%."
                    ),
                    mo.hstack([score_a, score_b, score_c], justify="start"),
                    mo.Html(_bars),
                ]
            ),
            "Optional refresher: attention": mo.md(r"""
            Each word makes a question (**Query**), a label (**Key**) and a message (**Value**), each with its own table of weights. A word compares its Query with all Keys by dot product, turns the scores into shares with softmax, and receives that mix of Values.

            A language model alternates **attention** layers, which move information between words, and **MLP** layers, which work on each word alone.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. A deep tower goes deaf

    The error enters at the last layer and must travel down to layer 1, passing through every layer. Drag the purple dot, or add layers.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Fade())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So keep every slope near 1? Careful scaling and **normalization** (rescaling a layer's input to a standard size) nearly do that. But a second problem remains: here is the slope of a real random network, for 160 neighbouring inputs. Add layers, then switch the skips on.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Shatter())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    This is the **shattered gradients** problem. [Balduzzi et al.](https://arxiv.org/abs/1702.08591) proved, for random ReLU networks, that the agreement between two typical inputs falls as $\left(\frac{1}{2}\right)^L$ with $L$ layers. With skips it falls only as $\left(\frac{3}{4}\right)^L$, and with normalization too, about as $\frac{1}{\sqrt{L}}$.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. The skip connection: add the input back

    Section 1 lost the signal because there was only one route. So give it a way around: **output = input + layer(input)**. Click a layer to cut it, and watch both towers.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Routes())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Where do 32 routes come from? Take the slope of the whole tower and multiply it out.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"y = x + f(x)", "One layer f with a skip around it."),
            (
                r"\text{slope of } y = 1 + a",
                "The slope of x is 1, the slope of f is a. Slopes of sums add.",
            ),
            (r"(1 + a)(1 + b)", "Two layers: slopes multiply (chain rule)."),
            (
                r"= 1 + a + b + ab",
                "Multiply out: around both, through one, through the other, through both.",
            ),
            (
                r"(1 + a_1)(1 + a_2)\cdots(1 + a_L) = 1 + \sum_i a_i + \sum_{i<j} a_i a_j + \dots",
                "Each bracket offers a choice, around or through. That makes 2 × 2 × … = 2^L routes.",
            ),
            (
                r"\text{the first term is always } 1",
                "The route around everything never fades, however deep the tower is.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    (The other terms could still cancel that 1, but only by a precise coincidence.) [Veit et al.](https://arxiv.org/abs/1605.06431) cut layers out of trained networks: without skips, one cut reduced accuracy to guessing. With skips, most cuts hardly mattered.

    There is a second gain. A layer that has nothing to add can simply output 0; without a skip, it must learn to copy its input. That was the argument of the [ResNet paper](https://arxiv.org/abs/1512.03385) in 2015, where a plain 56-layer network did worse than a 20-layer one, even on its training data.

    **Does it work?** I trained networks to tell two spirals apart. Both kinds have the same layers and the same normalization; only the skips differ.
    """)
    return


@app.cell(hide_code=True)
def _():
    _table = pd.DataFrame(SPIRALS, columns=["layers", "wiring", "rate", "accuracy", "low", "high"])
    mo.ui.altair_chart(
        alt.Chart(_table)
        .mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=70, opacity=1))
        .encode(
            x=alt.X("layers:O", title="layers", axis=alt.Axis(labelAngle=0)),
            y=alt.Y(
                "accuracy:Q",
                title="right answers on training data",
                axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0.4, 1.0]),
            ),
            color=alt.Color(
                "wiring:N",
                scale=alt.Scale(
                    domain=["without skips", "with skips"], range=["#8a8f98", "#2f7fe0"]
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            column=alt.Column(
                "rate:N", title=None, sort=["small steps", "medium steps", "large steps"]
            ),
            tooltip=[
                "layers:O",
                "wiring:N",
                alt.Tooltip("accuracy:Q", title="average", format=".1%"),
                alt.Tooltip("low:Q", title="lowest of 3", format=".1%"),
                alt.Tooltip("high:Q", title="highest of 3", format=".1%"),
            ],
        )
        .properties(width=170, height=210),
        chart_selection=False,
        legend_selection=False,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Without skips, up to 32 layers still learn if the training steps are small enough. Large steps break them from 16 layers on, and 64 layers fail with every step size. With skips, all runs succeed.

    Now cut one layer out of the finished 16-layer networks. Guessing would give 50%.
    """)
    return


@app.cell(hide_code=True)
def _():
    _table = pd.DataFrame(CUTS, columns=["cut", "wiring", "accuracy"])
    mo.ui.altair_chart(
        alt.Chart(_table)
        .mark_line(strokeWidth=2.5, point=alt.OverlayMarkDef(size=70, opacity=1))
        .encode(
            x=alt.X("cut:O", title="which layer was cut", axis=alt.Axis(labelAngle=0)),
            y=alt.Y(
                "accuracy:Q",
                title="right answers",
                axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0.4, 1.0]),
            ),
            color=alt.Color(
                "wiring:N",
                scale=alt.Scale(
                    domain=["without skips", "with skips"], range=["#8a8f98", "#2f7fe0"]
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=["cut:O", "wiring:N", alt.Tooltip("accuracy:Q", format=".0%")],
        )
        .properties(width=520, height=200),
        chart_selection=False,
        legend_selection=False,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    With skips, the second half can lose any one layer almost for free, because its layers only make small corrections. The first layers matter more here than in Veit's image networks.

    ## 3. Attention layers need it even more

    Skips help every kind of layer. But attention has a problem of its own: its output is an *average* of the words. Stack attention layers, and drag the words' starting points.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Collapse())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    This picture has only two numbers per word, each layer also turns its output, as a Value table would, and sums that grow too large are rescaled. Why must the words collapse? Follow one number $x_i$ of each of $n$ words. Its **range** is the largest value minus the smallest.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"y_i = \sum_{j=1}^{n} p_{ij}\, x_j, \quad \sum_j p_{ij} = 1",
                "Attention gives word i a mix of all words. Softmax shares add up to 1.",
            ),
            (
                r"p_{ij} \ge m > 0",
                "Softmax never gives exactly 0. Call the smallest share m.",
            ),
            (
                r"y_i = m \sum_j x_j + \sum_j (p_{ij} - m)\, x_j",
                "Split every share into m and the rest.",
            ),
            (
                r"m \sum_j x_j \;\text{ is the same for every word}",
                "This part makes no difference between words.",
            ),
            (
                r"(1 - nm)\,x_{\min} \le \sum_j (p_{ij} - m)\,x_j \le (1 - nm)\,x_{\max}",
                "The rest has shares ≥ 0 that add up to 1 − nm.",
            ),
            (
                r"\text{range}(y) \le (1 - nm)\,\text{range}(x)",
                "Every layer shrinks the differences. Without a skip, nothing brings them back.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [Dong et al.](https://arxiv.org/abs/2103.03404) proved that it is even faster: words that are alike get alike attention, so the collapse speeds itself up. Skips keep each word's own starting point in the sum. (In this proof, all words see each other. In a language model that reads left to right, the first word sees only itself.)

    **In a real model:** I trained a small language model (8 attention and 8 MLP layers) on Shakespeare, letter by letter, and removed some skips.
    """)
    return


@app.cell(hide_code=True)
def _():
    dots(REMOVED, ["#8a8f98", "#2f7fe0"], ["without", "with"])
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Without skips around attention, the model learns almost nothing: knowing only how common each letter is already gives an error of 3.35. Without skips around its MLPs, it still learns something. (Each model: the best step size I found, three runs.)

    ## 4. Why plain adding isn't good enough

    Skips keep everything by adding everything. After many layers, the sum becomes a crowded room where all speak equally loudly. Drag the dot to add layers.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Stream())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Call the outputs $v_1, v_2, \dots$, each of size 1. What happens to the first one, and can a later layer get it back?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"h = v_1 + v_2 + \dots + v_n", "With plain skips, a layer reads this sum."),
            (
                r"|h|^2 = \sum_i |v_i|^2 + 2\sum_{i<j} v_i \cdot v_j",
                "The size of a sum, from the refresher.",
            ),
            (
                r"v_i \cdot v_j = 0 \;\Rightarrow\; |h| = \sqrt{n}",
                "If layers say unrelated things, all dot products are 0. If they agree, the size is n.",
            ),
            (
                r"\frac{h}{|h|} = \frac{v_1}{\sqrt{n}} + \dots",
                "Layers rescale their input to a fixed size. So v₁ shrinks as the tower grows: dilution.",
            ),
            (
                r"(v_1 + u) + (v_2 - u) = v_1 + v_2",
                "And for any u, these two histories give the same sum.",
            ),
            (
                r"h \not\Rightarrow v_1",
                "So from the sum alone, no layer can know what layer 1 said.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    In practice a model has thousands of numbers per word, so layers can use separate directions and avoid some of the crowding. Still, three limits remain, as the [Attention Residuals](https://arxiv.org/abs/2603.15031) paper by the Kimi team puts them:

    - **No choice:** attention and MLP layers get the same sum, although they may need different things.
    - **No way back:** what the sum has blurred stays blurred.
    - **Shouting:** later layers have to grow their outputs to be noticed. My small model didn't shout: its outputs stayed between 8 and 25 in size while the sum grew from 13 to 71. So its later layers had less say than its first ones.

    ## 5. Attention over depth: choose instead of add

    Attention already solved this problem for words: don't squeeze a text into one state, look back and choose. **Attention residuals** turn that sideways, so a layer looks back at *earlier layers*. Drag layer 5's query.
    """)
    return


@app.cell(hide_code=True)
def _():
    choose = mo.ui.anywidget(
        Choose(
            notes=NOTES,
            names=[
                "the word itself (0)",
                "layer 1, attention",
                "layer 2, MLP",
                "layer 3, attention",
                "layer 4, MLP",
            ],
        )
    )
    choose  # noqa: B018
    return (choose,)


@app.cell(hide_code=True)
def _(choose):
    def _share(word, source):
        v = np.array(NOTES[word])
        k = v / np.sqrt((v**2).mean(1, keepdims=True))
        e = np.exp(k @ np.array(choose.value["query"]))
        return e[source] / e.sum()

    _a, _b = _share("Paris", 1), _share("it", 3)
    _ok = _a >= 0.6 and _b >= 0.6
    mo.callout(
        mo.md(
            f"**Solved.** One query, two words, two different layers ({100 * _a:.0f}% and {100 * _b:.0f}%). The query is fixed after training, but the outputs it is compared with depend on the word."
            if _ok
            else f"**Challenge:** find one query that reads layer 1 for “Paris” and layer 3 for “it”, each with at least 60%. Now: {100 * _a:.0f}% and {100 * _b:.0f}%."
        ),
        kind="success" if _ok else "info",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Each layer $l$ learns one query $w_l$, a list as long as a word's. It starts at 0. Before comparing, each earlier output $v_i$ is rescaled to a standard size, giving $k_i$.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"p_i = \frac{e^{w_l \cdot k_i}}{\sum_j e^{w_l \cdot k_j}}, \quad h_l = \sum_i p_i\, v_i",
                "Attention over depth: score every earlier output, take shares, mix.",
            ),
            (
                r"w_l = 0 \;\Rightarrow\; p_i = \frac{1}{l}",
                "There are l sources, and all score 0. So training starts from the plain sum, divided by l.",
            ),
            (
                r"|h_l| \le \sum_i |p_i\, v_i| = \sum_i p_i\,|v_i|",
                "A sum of arrows is never longer than the arrows laid end to end.",
            ),
            (
                r"\le \max_i |v_i| \cdot \sum_i p_i = \max_i |v_i|",
                "The shares add up to 1. So the mix can't outgrow its loudest source, at any depth.",
            ),
            (
                r"v_i \to 10\,v_i \;\Rightarrow\; k_i \to k_i",
                "And shouting wins no attention, because scores use the rescaled outputs.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    There is a price: every earlier output must stay in memory, for every word. **Block attention residuals** add up a few layers before storing them. Pick a block size, and click a row.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Blocks())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So plain skips and full attention over depth are two ends of one scale. The Kimi team found that about 8 blocks keep most of the gain.

    ### What does a model choose?

    These shares come from my small Shakespeare model after training, averaged over 8,192 letters. Odd layers are attention, even layers are MLPs.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Learned(shares=SHARES))
    return


@app.cell(hide_code=True)
def _():
    dots(WIRED, ["#2f7fe0", "#c79200"], ["skip", "depth"])
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **No clear winner at this size.** Plain skips and attention over depth tie, and blocks do slightly worse (each with the best step size I found, three runs). Looking back clearly helped only when all models took steps ten times smaller than plain skips' best: 1.64 against 1.74, one run each.

    The Kimi team's tests are far larger. Their own results:

    | Test | Plain skips | Attention over depth |
    | :--- | :--- | :--- |
    | Error of a 32-layer model (lower is better) | 1.766 | full 1.737, blocks 1.746 |
    | The same, with fixed learned weights instead of attention | | 1.749 |
    | Hard science questions (GPQA), 48-billion model | 36.9 | 44.4 |
    | General knowledge (MMLU), same model | 73.5 | 74.6 |
    | Computing work for equal error | 1.25 × | 1 × |

    ## 6. How the newest models wire their attention layers

    Section 3 showed that attention needs the skip, and section 5 made it a choice. Now combine them: which earlier outputs should feed Query, Key and Value? Compare five designs.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Wiring())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Sources: [Kimi K3 report](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf), [Inkling 2 settings](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/main/config.json) and [code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2/modeling_inkling2.py), [DeepCrossAttention](https://arxiv.org/abs/2502.06785), [MoDA](https://arxiv.org/abs/2603.15619), [DeepSeek-V4 report](https://arxiv.org/abs/2606.19348).

    ### The other road: several sums side by side

    [Hyper-connections](https://arxiv.org/abs/2409.19606) carry four sums (**streams**) and mix them with a learned table between layers. That brings back the danger from section 1: tables multiply too. These tables start as “pass everything on unchanged” and then move at random.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Mixing())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    [mHC](https://arxiv.org/abs/2512.24880) tames a table by making all entries positive, then dividing rows and columns by their sums again and again (**Sinkhorn–Knopp**). In DeepSeek's 27-billion model, free tables could grow a signal nearly 3,000 times. Why does taming work?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"M_{ij} \ge 0, \quad \sum_j M_{ij} = 1, \quad \sum_i M_{ij} = 1",
                "A tamed table: nothing negative, all rows and columns add up to 1.",
            ),
            (
                r"|y_i| = \Big|\sum_j M_{ij} x_j\Big| \le \sum_j M_{ij}\,|x_j| \le \max_j |x_j|",
                "Rows: each new stream is an average, so it can't exceed the largest old one.",
            ),
            (
                r"\sum_i y_i = \sum_j \Big(\sum_i M_{ij}\Big) x_j = \sum_j x_j",
                "Columns: the total over all streams stays the same. So it can't fade away either.",
            ),
            (
                r"\sum_j (MN)_{ij} = \sum_k M_{ik} \sum_j N_{kj} = 1",
                "Two tamed tables in a row make a tamed table again (columns work the same way).",
            ),
            (
                r"M_L \cdots M_2 M_1 \;\text{ is tamed for every } L",
                "So the promise holds for a tower of any depth.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Putting it together: can the top hear layer 1?

    One tower, one message from layer 1. Try to turn all three bars green, first at 48 layers and then at 96.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Whole())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This is a model of the idea, not a measurement: every layer has slope 0.8, outputs are unrelated and equally large, and the query points exactly at the message.

    ### Your turn: write it

    This function adds everything, like plain skips. Turn it into attention over depth, then click outside the box to test it.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def read(outputs, query):
            # outputs: one row per earlier layer, a NumPy table
            # query: a list as long as a row; @ gives one dot product per row
            return outputs.sum(axis=0)
        """).strip(),
        language="python",
        min_height=130,
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _v = np.array([[2.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    _loud = np.array([[1.0, 0.0], [30.0, 30.0]])
    _cases = [
        ("a zero query gives the plain average", _v, np.zeros(2), _v.mean(0)),
        ("a strong query picks the matching layer", _v, np.array([0.0, 20.0]), _v[1]),
        ("a loud layer doesn't win by being loud", _loud, np.array([9.0, -9.0]), _loud[0]),
    ]
    try:
        with np.errstate(all="ignore"):
            _out = run_reader_code(
                editor.value, "read", [(v.copy(), q.copy()) for _, v, q, _ in _cases]
            )
        _lines, _good = [], True
        for (_name, _, _, _want), _got in zip(_cases, _out):
            _got = np.asarray(_got, dtype=float)
            _ok = _got.shape == _want.shape and bool(np.allclose(_got, _want, atol=0.02))
            _good &= _ok
            _seen = np.array2string(_got, precision=2, suppress_small=True)
            _lines.append(f"- {'✓' if _ok else '✗'} {_name}: `{_seen}`")
        _text = ("**All right: this is attention over depth.**\n\n" if _good else "") + "\n".join(
            _lines
        )
        _kind = "success" if _good else "warn"
    except Exception as _error:  # noqa: BLE001
        _text, _kind = f"`{type(_error).__name__}: {_error}`", "danger"
    mo.callout(mo.md(_text), kind=_kind)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Hint": mo.md(
                "Three steps: rescale each row to a standard size, turn `rows @ query` into shares with softmax, then mix the *original* rows."
            ),
            "Solution": mo.md("""
    ```python
    def read(outputs, query):
        size = np.sqrt((outputs**2).mean(axis=1, keepdims=True))
        scores = outputs / size @ query
        shares = np.exp(scores - scores.max())
        shares = shares / shares.sum()
        return shares @ outputs
    ```

    Subtracting the largest score changes no share, but keeps `np.exp` from overflowing.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Take it with you

    `skips.py` is the PyTorch tower behind my Shakespeare tests: no skips, plain skips, or attention over depth with blocks and separate mixes for Query, Key and Value.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Use it": mo.md("""
    ```python
    import torch
    from skips import Tower

    # 16 layers: attention and MLP take turns. Store a sum after every 4 layers.
    tower = Tower(layers=16, width=128, heads=4, wiring="attend", block=4)

    words = torch.randn(2, 10, 128)  # 2 texts, 10 words, 128 numbers per word
    print(tower(words).shape)  # torch.Size([2, 10, 128])

    plain = Tower(16, 128, 4, wiring="add")  # for comparison
    three = Tower(16, 128, 4, wiring="attend", split=True)  # Query, Key, Value apart
    ```
                    """),
                    "Attention over depth": mo.md(
                        f"```python\n{part('def attend_depth', 'class Attention')}\n```"
                    ),
                    "The tower": mo.md(f"```python\n{part('class Tower', None)}\n```"),
                    "The layers": mo.md(
                        f"```python\n{part('class Attention', 'class Tower')}\n```"
                    ),
                }
            ),
            mo.download(SKIPS.encode(), filename="skips.py", label="Download skips.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Check yourself

    Drag each cure to its problem.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What repairs it?",
            left=[
                "The learning signal fades on its way down",
                "All layers read the same crowded sum",
                "A loud layer grabs all the shares",
                "Storing every layer's output takes too much memory",
                "Mixing tables multiply into an explosion",
            ],
            right=[
                "Add up a block of layers before storing",
                "Make rows and columns add up to 1",
                "A skip around every layer",
                "Rescale outputs before scoring them",
                "One learned query over depth per layer",
            ],
            correct_matches={0: 2, 1: 4, 2: 3, 3: 0, 4: 1},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **So is the skip connection obsolete?** No. All these designs keep its core, a direct route past every layer. What changes is the fixed weight of 1 for everything. The gains so far are reported mostly by the teams that built these models, and most language models still use plain skips.

    **Left out:** the proof of shattered gradients, where to put normalization, skips in image networks such as U-Net and DenseNet, and how blocks are shared between many computers. The [Attention Residuals paper](https://arxiv.org/abs/2603.15031) covers the last one.
    """)
    return


if __name__ == "__main__":
    app.run()
