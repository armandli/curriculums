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
# title = "Einstein summation, from reading it to building it"
# summary = "Slide a cloud of products together to see what einsum's letters mean, read attention in one line, then build einsum from matrix products and give it slopes for training."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Einstein summation")

with app.setup:
    import functools
    import html
    import math
    import sys
    import types
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: a letter is purple (batch: in several inputs and the output),
    # blue (kept from the first input), green (kept from another input) or gold (added up).
    # Pink = the input whose slopes we want, red = wasteful, grey = everything else.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { none: "#8a8f98", batch: "#7c5cd6", left: "#2f7fe0", right: "#15a88a", sum: "#c79200", now: "#d6409f", bad: "#e0442e" };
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
    .pg .eq { font: 600 17px ui-monospace, monospace; } .pg code { font: 12.5px ui-monospace, monospace; overflow-wrap: anywhere; }
    .pg .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; }
    """

    # Equations and small tables, shared by the widgets.
    EIN = r"""
    // Equations: terms and output, the role of a letter, coloured text, and running one on small tables.
    const cutEq = eq => { const [l, o] = eq.split("->"); return [l.split(","), o]; };
    const role = (c, ts, out) => { const n = ts.filter(t => t.includes(c)).length; return !out.includes(c) ? "sum" : n > 1 ? "batch" : ts[0].includes(c) ? "left" : "right"; };
    const uniq = s => [...new Set(s)];
    const paint = (eq, ink = eq) => { const [ts, out] = cutEq(ink); return `<span class="eq">${[...eq.replace("->", "→")].map(c => /[a-z]/.test(c) ? `<b style="color:${C[role(c, ts, out)]}">${c}</b>` : c === "," ? ", " : ` ${c} `).join("")}</span>`; };
    const SIZE = { s: 3, f: 4, d: 2, i: 3 };
    const NAMES = { s: ["North", "Park", "Port"], f: ["apple", "banana", "cherry", "melon"], d: ["Sat", "Sun"], i: ["North", "Park", "Port"] };
    const WORD = { s: "shop", f: "fruit", d: "day", i: "shop" };
    const ORDERS = [[3, 1, 0, 2], [1, 4, 2, 0], [2, 0, 5, 1]], PRICES = [[2, 3], [1, 1], [4, 3], [5, 4]];
    const each = (letters, act, env = {}, k = 0) => { if (k === letters.length) act(env); else for (let i = 0; i < SIZE[letters[k]]; i++) each(letters, act, { ...env, [letters[k]]: i }, k + 1); };
    const at = (x, term, env) => [...term].reduce((v, c) => v[env[c]], x);
    const key = (term, env) => [...term].map(c => env[c]).join(",");
    // Draw a table of 0, 1 or 2 axes. `look(key)` gives [fill, opacity]; `act(key)` makes cells clickable.
    const CW = 38, CH = 28;
    const table = (g, x, y, term, value, tint, look = () => null, act = null, title = "") => { const { T, R } = kit(g), rows = term.length > 1 ? SIZE[term[0]] : 1, cols = term.length ? SIZE[term[term.length - 1]] : 1;
      T(x + cols * CW / 2, y - (term.length ? 30 : 12), title, { "text-anchor": "middle", class: "big" });
      if (term.length) T(x + cols * CW / 2, y - 7, term[term.length - 1], { "text-anchor": "middle", style: `font-size:17px;font-weight:700;fill:${C[tint(term[term.length - 1])]}` });
      if (term.length > 1) T(x - 12, y + rows * CH / 2 + 5, term[0], { "text-anchor": "middle", style: `font-size:17px;font-weight:700;fill:${C[tint(term[0])]}` });
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) { const k = term.length > 1 ? `${r},${c}` : term.length ? `${c}` : "", l = look(k), cell = make("g"); g.append(cell); const p = kit(cell);
        p.R(x + c * CW, y + r * CH, CW - 2, CH - 2, l ? l[0] : C.none, l ? l[1] : .13); const v = value(k); p.T(x + c * CW + CW / 2 - 1, y + r * CH + 18, v, { "text-anchor": "middle", style: `font-size:13px;${l ? "font-weight:700;fill:currentColor" : ""}` });
        if (act) { press(cell, () => act(k)); cell.setAttribute("aria-label", `${title} cell ${k || "0"}`); } }
      return [cols * CW, rows * CH]; };
    """

    # Fastest of several runs, in milliseconds. Apple M2 Max, NumPy 2.5.
    TIMES = [
        ("300 × 300 tables: sf,fd->sd", "Python loops", 1.31e03),
        ("300 × 300 tables: sf,fd->sd", "np.einsum", 4.4),
        ("300 × 300 tables: sf,fd->sd", "np.einsum, optimize=True", 0.13),
        ("300 × 300 tables: sf,fd->sd", "letters.py", 0.354),
        ("300 × 300 tables: sf,fd->sd", "A @ B", 0.104),
        ("attention scores: bhqd,bhkd->bhqk", "np.einsum", 17.2),
        ("attention scores: bhqd,bhkd->bhqk", "np.einsum, optimize=True", 0.692),
        ("attention scores: bhqd,bhkd->bhqk", "letters.py", 1.57),
        ("three tables: ab,bc,cd->ad", "np.einsum", 7.82),
        ("three tables: ab,bc,cd->ad", "np.einsum, optimize=True", 0.0291),
        ("three tables: ab,bc,cd->ad", "letters.py", 0.0733),
    ]

    LETTERS = r'''
    """Einstein summation from scratch: read it, plan it, run it on matrix products, and get its slopes."""

    from itertools import combinations
    from math import prod
    from string import ascii_letters

    import numpy as np


    def parse(equation, shapes):
        """'sf,fd->sd' becomes ['sf', 'fd'], 'sd' and the length of every letter."""
        inputs, arrow, out = equation.replace(" ", "").partition("->")
        terms = inputs.split(",")
        if len(terms) != len(shapes):
            raise ValueError(f"{len(terms)} terms, but {len(shapes)} tensors")
        if not arrow:  # no arrow: keep the letters that appear once, in alphabetical order
            seen = inputs.replace(",", "").replace(".", "")
            once = [c for c in sorted(set(seen)) if seen.count(c) == 1]
            out = "..." * ("..." in inputs) + "".join(once)

        # "..." stands for all other axes: give them letters nobody uses, lined up at the right.
        spare = "".join(c for c in ascii_letters if c not in equation)
        extra = [
            len(s) - len(t.replace("...", "")) if "..." in t else 0 for t, s in zip(terms, shapes)
        ]
        spare = spare[: max(0, *extra)]
        terms = [t.replace("...", spare[len(spare) - max(0, n) :]) for t, n in zip(terms, extra)]
        out = out.replace("...", spare)

        size = {}
        for term, shape in zip(terms, shapes):
            if not all(c in ascii_letters for c in term):
                raise ValueError(f"only letters can name axes, not '{term}'")
            if len(term) != len(shape):
                raise ValueError(f"'{term}' has {len(term)} letters for {len(shape)} axes")
            for c, n in zip(term, shape):
                if size.setdefault(c, n) != n:
                    raise ValueError(f"'{c}' is {size[c]} long in one place and {n} in another")
        for c in out:
            if c not in size or out.count(c) > 1:
                raise ValueError(f"output letter '{c}' must be in an input, and used only once")
        return terms, out, size


    def tidy(x, term, keep):
        """One tensor: walk diagonals, add up letters not in keep, sort the rest like keep."""
        for c in dict.fromkeys(term):
            while term.count(c) > 1:
                i = term.index(c)
                j = term.index(c, i + 1)
                x = np.diagonal(x, axis1=i, axis2=j)  # NumPy puts the diagonal last
                term = term[:i] + term[i + 1 : j] + term[j + 1 :] + c
        x = x.sum(axis=tuple(i for i, c in enumerate(term) if c not in keep))
        left = [c for c in term if c in keep]
        return x.transpose([left.index(c) for c in keep])


    def pair(x, a, y, b, out, size):
        """Two tensors: sort the letters by role, then do one matrix product per batch."""
        batch = [c for c in out if c in a and c in b]
        left = [c for c in out if c in a and c not in b]
        right = [c for c in out if c in b and c not in a]
        total = [c for c in dict.fromkeys(a) if c in b and c not in out]

        def length(letters):
            return prod(size[c] for c in letters)

        x = tidy(x, a, batch + left + total)
        y = tidy(y, b, batch + total + right)
        x = x.reshape(length(batch), length(left), length(total))
        y = y.reshape(length(batch), length(total), length(right))
        z = x @ y
        made = batch + left + right
        return z.reshape([size[c] for c in made]).transpose([made.index(c) for c in out])


    def merge(terms, i, j, out):
        """Join terms i and j: the terms that remain, with the new one last."""
        rest = [t for k, t in enumerate(terms) if k not in (i, j)]
        letters = dict.fromkeys(terms[i] + terms[j])
        return [*rest, "".join(c for c in letters if c in out or any(c in t for t in rest))]


    def plan(terms, out, size):
        """The cheapest order of pairs, and its number of multiplications."""
        if len(terms) == 1:
            return 0, []

        def work(i, j):
            a, b, made = terms[i], terms[j], merge(terms, i, j, out)[-1]
            return prod(size[c] for c in set(a + b) if c in made or (c in a and c in b))

        pairs = list(combinations(range(len(terms)), 2))
        if len(terms) > 5:  # too many orders to try them all: take the cheapest next pair
            pairs = [min(pairs, key=lambda p: work(*p))]
        options = []
        for i, j in pairs:
            cost, steps = plan(merge(terms, i, j, out), out, size)
            options.append((work(i, j) + cost, [(i, j), *steps]))
        return min(options)


    def einsum(equation, *tensors):
        """Like np.einsum(equation, *tensors), built on tidy and pair."""
        xs = [np.asarray(x) for x in tensors]
        terms, out, size = parse(equation, [x.shape for x in xs])
        for i, j in plan(terms, out, size)[1]:
            joined = merge(terms, i, j, out)
            z = pair(xs[i], terms[i], xs[j], terms[j], joined[-1], size)
            xs = [x for k, x in enumerate(xs) if k not in (i, j)] + [z]
            terms = joined
        return tidy(xs[0], terms[0], out)


    def spread(g, have, term, size):
        """The reverse of tidy: copy along added-up letters, fill only the diagonal."""
        letters = "".join(dict.fromkeys(term))
        g = g.reshape([size[c] if c in have else 1 for c in letters])
        where = dict(zip(letters, np.ix_(*[range(size[c]) for c in letters])))
        full = np.zeros([size[c] for c in term])
        full[tuple(where[c] for c in term)] = g
        return full


    def slope_of(k, equation, g, *tensors):
        """The slopes for tensor k, given the slopes g of the output: swap the two."""
        terms, out, size = parse(equation, [np.shape(x) for x in tensors])
        others = [x for i, x in enumerate(tensors) if i != k]
        names = [out] + [t for i, t in enumerate(terms) if i != k]
        have = "".join(c for c in dict.fromkeys(terms[k]) if any(c in t for t in names))
        return spread(einsum(",".join(names) + "->" + have, g, *others), have, terms[k], size)


    class Tensor:
        """An array that remembers how it was made, so that slopes can flow back."""

        def __init__(self, value, parents=()):
            self.value = np.asarray(value, dtype=float)
            self.parents = parents  # pairs: (tensor, function from my slopes to its slopes)
            self.slope = np.zeros_like(self.value)

        def __add__(self, other):  # same shapes only
            return Tensor(self.value + other.value, [(self, lambda g: g), (other, lambda g: g)])

        def apply(self, f, df):
            """Use f on every number; df is its slope."""
            return Tensor(f(self.value), [(self, lambda g: g * df(self.value))])

        def backward(self):
            """Fill in .slope for everything that this one number was made from."""
            order, seen = [], set()

            def visit(t):
                if id(t) not in seen:
                    seen.add(id(t))
                    for parent, _ in t.parents:
                        visit(parent)
                    order.append(t)

            visit(self)
            self.slope = np.ones_like(self.value)
            for t in reversed(order):
                for parent, pull in t.parents:
                    parent.slope = parent.slope + pull(t.slope)


    def esum(equation, *tensors):
        """einsum for Tensors: one operation, one backward rule."""
        values = [t.value for t in tensors]

        def pull(k):
            return lambda g: slope_of(k, equation, g, *values)

        return Tensor(einsum(equation, *values), [(t, pull(k)) for k, t in enumerate(tensors)])
    '''
    LETTERS = dedent(LETTERS).strip() + "\n"

    LEARN = r'''
    import numpy as np

    from letters import Tensor, esum


    def learn(picture, k, steps=300, rate=0.05):
        """Find three tables whose einsum looks like the picture (Adam, written out)."""
        rng = np.random.default_rng(0)
        parts = [Tensor(rng.normal(0.2, 0.3, (n, k))) for n in picture.shape]
        mean, power = [0, 0, 0], [0, 0, 0]
        seen = []
        for t in range(1, steps + 1):
            guess = esum("yk,xk,ck->yxc", *parts)
            miss = guess + Tensor(-picture)
            loss = esum("yxc,yxc->", miss, miss)
            for p in parts:
                p.slope = np.zeros_like(p.value)
            loss.backward()
            seen.append((guess.value, float(loss.value) / picture.size))
            for i, p in enumerate(parts):
                mean[i] = 0.9 * mean[i] + 0.1 * p.slope
                power[i] = 0.99 * power[i] + 0.01 * p.slope**2
                step = mean[i] / (1 - 0.9**t) / (np.sqrt(power[i] / (1 - 0.99**t)) + 1e-8)
                p.value = p.value - rate * step
        return parts, seen
    '''
    LEARN = dedent(LEARN).strip()

    # The page runs the very code it shows.
    LAB = types.ModuleType("letters")
    exec(LETTERS, LAB.__dict__)  # noqa: S102
    sys.modules["letters"] = LAB
    SCHOOL = {}
    exec(LEARN, SCHOOL)  # noqa: S102

    PAINT = {
        ".": (0.93, 0.9, 0.8),
        "r": (0.85, 0.16, 0.16),
        "g": (0.25, 0.62, 0.25),
        "b": (0.42, 0.27, 0.14),
        "w": (1, 0.75, 0.72),
    }
    PICTURE = """
    ................
    .........gg.....
    ........ggg.....
    .......bgg......
    .......b........
    ....rrrbrrr.....
    ...rrrrrrrrr....
    ..rrwrrrrrrrr...
    ..rwwrrrrrrrr...
    ..rwrrrrrrrrr...
    ..rrrrrrrrrrr...
    ..rrrrrrrrrrr...
    ...rrrrrrrrr....
    ...rrrrrrrrr....
    ....rrr.rrr.....
    ................
    """
    PICTURE = np.array([[PAINT[c] for c in row] for row in PICTURE.split()])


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
    """The lines of letters.py from one definition to another."""
    return LETTERS[LETTERS.index(start) : LETTERS.index(end) if end else None].strip()


@app.function(hide_code=True)
def show_lines(source, marked):
    """Source code with some lines highlighted (numbers start at 1)."""
    rows = [
        f'<div style="padding:0 8px;{"background:#c7920040;border-left:3px solid #c79200" if n in marked else "border-left:3px solid transparent"}">'
        f"{html.escape(line) or '&nbsp;'}</div>"
        for n, line in enumerate(source.strip("\n").split("\n"), 1)
    ]
    return mo.Html(
        f'<pre style="font-size:12.5px;line-height:1.5;margin:0;overflow-x:auto">{"".join(rows)}</pre>'
    )


@app.function(hide_code=True)
def role_color(letter, terms, out):
    """The same four roles and colours as in the widgets."""
    owners = [t for t in terms if letter in t]
    if letter not in out:
        return "#c79200"
    if len(owners) > 1:
        return "#7c5cd6"
    return "#2f7fe0" if letter in terms[0] else "#15a88a"


@app.function(hide_code=True)
def painted(terms, out, inputs=None, output=None):
    """An equation in colour. The colours can come from another equation."""
    inputs, output = inputs or terms, out if output is None else output

    def ink(word):
        return "".join(f'<b style="color:{role_color(c, inputs, output)}">{c}</b>' for c in word)

    return (
        '<span style="font:600 16px ui-monospace,monospace">'
        + ", ".join(ink(t) or "·" for t in terms)
        + f" → {ink(out) or '·'}</span>"
    )


@app.function(hide_code=True)
def sizes_from(text, letters):
    """'s=3 f=4' as a dict; letters without a length get 2, 3, 4, 2, 3, ..."""
    given = {}
    for part_ in text.replace(",", " ").split():
        name, _, number = part_.partition("=")
        if not number.isdigit() or not 1 <= int(number) <= 12:
            raise ValueError(f"write lengths like s=3, from 1 to 12 (not '{part_}')")
        given[name] = int(number)
    return {c: given.get(c, 2 + i % 3) for i, c in enumerate(letters)}


@app.function(hide_code=True)
def workbench(equation, text=""):
    """Everything this lesson can say about one equation, as Markdown and HTML."""
    left, arrow, _ = equation.replace(" ", "").partition("->")
    letters = "".join(dict.fromkeys(c for c in left if c.isalpha()))
    if "." in equation:
        raise ValueError("name every axis with a letter here, without '...'")
    if not 1 <= len(letters) <= 9 or left.count(",") > 3:
        raise ValueError("use 1 to 9 different letters and up to 4 inputs here")
    size = sizes_from(text, letters)
    if math.prod(size.values()) > 200_000:
        raise ValueError("that is a lot of loops for this page: use shorter lengths")
    names = left.split(",")
    shapes = [[size.get(c, 1) for c in t] for t in names]
    terms, out, size = LAB.parse(equation, shapes)
    rng = np.random.default_rng(3)
    xs = [rng.integers(-3, 4, s).astype(float) for s in shapes]
    result = LAB.einsum(equation, *xs)
    dropped = [c for c in size if c not in out]
    rows = [
        (f"**Read:** for every {', '.join(out)}, " if out else "**Read:** for the one result, ")
        + (f"add up over {', '.join(dropped)}." if dropped else "just multiply or copy.")
    ]
    if not arrow:
        rows[0] += f" No arrow, so the output is `{out}`: letters seen once, in alphabetical order."
    rows.append(f"**Shape:** {' and '.join(str(tuple(s)) for s in shapes)} → {tuple(result.shape)}")

    work, order = LAB.plan(terms, out, size)
    now, lines = list(terms), []
    for i, j in order:
        joined = LAB.merge(now, i, j, out)
        a, b, made = now[i], now[j], joined[-1]
        role = {
            "batch": [c for c in made if c in a and c in b],
            "left": [c for c in made if c in a and c not in b],
            "right": [c for c in made if c in b and c not in a],
            "sum": [c for c in dict.fromkeys(a) if c in b and c not in made],
        }
        n = {k: math.prod(size[c] for c in v) for k, v in role.items()}
        lines.append(
            f"| {painted([a, b], made)} | ({n['batch']}, {n['left']}, {n['sum']}) @ "
            f"({n['batch']}, {n['sum']}, {n['right']}) | {math.prod(n.values()):,} |"
        )
        now = joined
    if lines:
        naive = math.prod(size.values()) * (len(terms) - 1)
        table = "\n".join(
            ["| Pair | Matrix product | Multiplications |", "| :-- | :-- | --: |", *lines]
        )
        rows.append(
            f"**Run:** {work:,} multiplications. Plain loops would need {naive:,}.\n\n{table}"
        )
    else:
        rows.append(
            "**Run:** one tensor, so only diagonals, sums and a new order. No multiplication."
        )

    g = rng.integers(-2, 3, result.shape).astype(float)
    slopes, good = [], bool(np.allclose(result, np.einsum(equation, *xs)))
    fine = True
    for k, x in enumerate(xs):
        slope = LAB.slope_of(k, equation, g, *xs)
        others = [t for i, t in enumerate(terms) if i != k]
        notes = []
        lone = [c for c in dict.fromkeys(terms[k]) if c not in out + "".join(others)]
        if lone:
            notes.append(f"copy along {', '.join(lone)}")
        if len(set(terms[k])) < len(terms[k]):
            notes.append("diagonal only")
        slopes.append(
            f"| {k + 1} | {painted([out, *others], terms[k], terms, out)} | {', '.join(notes)} |"
        )
        for _ in range(4):  # an einsum is a straight line in each input, so any step size works
            spot = tuple(int(rng.integers(n)) for n in x.shape)
            moved = x.copy()
            moved[spot] += 1
            ys = [moved if i == k else y for i, y in enumerate(xs)]
            change = float(((np.einsum(equation, *ys) - result) * g).sum())
            fine &= math.isclose(change, float(slope[spot]), abs_tol=1e-8)
    rows.append(
        "**Slopes**, where the first term is the output's slopes:\n\n"
        + "\n".join(["| Input | Equation | Also |", "| --: | :-- | :-- |", *slopes])
    )
    rows.append(
        f"**Checks on random numbers:** {'✓ same as' if good else '✗ differs from'} `np.einsum`, and "
        f"{'✓ slopes match' if fine else '✗ slopes differ from'} what happens when single cells rise by 1."
    )
    return painted(terms, out) + "\n\n" + "\n\n".join(rows)


@app.function(hide_code=True)
@functools.lru_cache(maxsize=16)
def lessons_in_painting(k):
    """Train once per k, and keep every tenth picture."""
    _, seen = SCHOOL["learn"](PICTURE, k, steps=301)
    return [(np.clip(p, 0, 1), loss) for p, loss in seen[::10]], [loss for _, loss in seen]


@app.function(hide_code=True)
def pixels(picture, title):
    """A small picture as SVG squares."""
    h, w, _ = picture.shape
    squares = "".join(
        f'<rect x="{x}" y="{y}" width="1.03" height="1.03" fill="rgb({",".join(str(round(255 * float(v))) for v in picture[y, x])})"/>'
        for y in range(h)
        for x in range(w)
    )
    return mo.Html(
        f'<figure style="margin:0"><svg viewBox="0 0 {w} {h}" width="190" role="img" aria-label="{title}" style="border-radius:6px;display:block">{squares}</svg>'
        f'<figcaption style="font-size:13px;margin-top:4px">{title}</figcaption></figure>'
    )


@app.function(hide_code=True)
def speed_chart(rows):
    """Measured run times on a scale where each line is ten times more."""
    table = pd.DataFrame(rows, columns=["job", "how", "ms"])
    table["text"] = [f"{v:,.0f} ms" if v >= 10 else f"{v:.2g} ms" for v in table["ms"]]
    order = list(dict.fromkeys(table["how"]))
    base = alt.Chart(table).encode(
        y=alt.Y("how:N", sort=order, title=None, axis=alt.Axis(labelLimit=220, labelFontSize=12)),
        x=alt.X(
            "ms:Q",
            title="time in milliseconds (each step: 10 times more)",
            scale=alt.Scale(type="log", domain=[0.01, 10000]),
            axis=alt.Axis(values=[0.01, 0.1, 1, 10, 100, 1000, 10000], format="~g"),
        ),
        tooltip=["job:N", "how:N", alt.Tooltip("text:N", title="time")],
    )
    dots = base.mark_circle(size=120, opacity=1, color="#2f7fe0")
    text = base.mark_text(align="left", dx=10, fontSize=12, color="#8a8f98").encode(text="text:N")
    return mo.ui.altair_chart(
        (dots + text)
        .properties(width=430, height=alt.Step(26))
        .facet(
            row=alt.Row(
                "job:N",
                sort=list(dict.fromkeys(table["job"])),
                title=None,
                header=alt.Header(
                    labelAngle=0,
                    labelAlign="left",
                    labelAnchor="start",
                    labelOrient="top",
                    labelFontSize=13,
                    labelFontWeight="bold",
                ),
            )
        )
        .resolve_scale(y="independent"),
        chart_selection=False,
        legend_selection=False,
    )


@app.class_definition(hide_code=True)
class Cloud(anywidget.AnyWidget):
    """All products orders[s, f] * prices[f, d], sliding together along dropped letters."""

    _esm = (
        BASE
        + EIN
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 350" }), say = div("say"); const L = ["s", "f", "d"], ALL = { s: 1, f: 1, d: 1 };
      const keep = L.map(c => { const b = button("", () => { const o = model.get("out"); model.set("out", o.includes(c) ? o.replace(c, "") : L.filter(x => x === c || o.includes(x)).join("")); model.set("pick", ""); model.save_changes(); }); bar.append(b); return [c, b]; });
      const slide = button("", () => { model.set("wide", !model.get("wide")); model.save_changes(); }); slide.style.marginLeft = "auto"; bar.append(slide); box.append(bar, svg, say); el.append(box);
      const cloud = make("g"), pad = make("rect", { x: 0, y: 0, width: 400, height: 350, fill: "transparent", style: "cursor:grab;touch-action:none", tabindex: 0, role: "slider", "aria-label": "Turn the cloud" }), side = make("g"); svg.append(cloud, pad, side);
      let yaw = -.55, k = { ...ALL }, id = 0, last = null; pad.addEventListener("pointerdown", e => { last = e.clientX; pad.setPointerCapture(e.pointerId); }); pad.addEventListener("pointermove", e => { if (last !== null) { yaw += (e.clientX - last) * .008; last = e.clientX; scene(); } }); ["pointerup", "pointercancel"].forEach(n => pad.addEventListener(n, () => { last = null; })); arrows(pad, dx => { yaw += dx * .1; scene(); });
      const P = (s, f, d) => at3((f - 1.5) * 66 * k.f, (s - 1) * 80 * k.s, (d - .5) * 130 * k.d), at3 = (x, y, z) => { const c = Math.cos(yaw), n = Math.sin(yaw), X = x * c - z * n, Z = x * n + z * c; return [205 + X, 170 + y + Z * .3, Z]; };
      const scene = () => { cloud.replaceChildren(); const { T } = kit(cloud), out = model.get("out"), pick = model.get("pick"), merged = L.every(c => k[c] === (out.includes(c) ? 1 : 0)) && out.length < 3, sums = {}; each(L, e => { const q = key(out, e); (sums[q] ||= [e, 0])[1] += ORDERS[e.s][e.f] * PRICES[e.f][e.d]; });
        const dots = []; if (merged) Object.entries(sums).forEach(([q, [e, v]]) => dots.push([P(e.s, e.f, e.d), v, q])); else each(L, e => dots.push([P(e.s, e.f, e.d), ORDERS[e.s][e.f] * PRICES[e.f][e.d], key(out, e)]));
        const lab = (c, i, p) => { if (k[c] < .5) return; T(p[0], p[1] + 4, NAMES[c][i], { "text-anchor": "middle", class: "halo", style: `fill:${C[role(c, ["sf", "fd"], out)]};font-weight:600` }); };
        [0, 1, 2].forEach(i => lab("s", i, at3(-99 * k.f - 58, (i - 1) * 80, 0))); [0, 1, 2, 3].forEach(i => lab("f", i, at3((i - 1.5) * 66, 80 * k.s + 34, 65 * k.d + 20))); [0, 1].forEach(i => lab("d", i, at3(99 * k.f + 52, -80 * k.s, (i - .5) * 130)));
        dots.sort((a, b) => a[0][2] - b[0][2]).forEach(([p, v, q]) => { const hot = out.length < 3 && (q === pick || !out.length); cloud.append(make("circle", { cx: p[0], cy: p[1], r: Math.max(2.5, Math.sqrt(v) * (merged ? 4 : 4.6)), fill: hot ? C.sum : C.none, "fill-opacity": hot ? .85 : .38, stroke: hot ? C.sum : C.none })); if (hot || merged) T(p[0], p[1] + 4, v, { "text-anchor": "middle", class: "halo", style: "font-weight:700;fill:currentColor" }); }); };
      const go = () => { cancelAnimationFrame(id); const out = model.get("out"), open = model.get("wide"), goal = Object.fromEntries(L.map(c => [c, open || out.includes(c) ? 1 : 0])); const step = () => { let busy = false; L.forEach(c => { const g = goal[c] - k[c]; if (Math.abs(g) < .012) k[c] = goal[c]; else { k[c] += g * .14; busy = true; } }); scene(); if (busy) id = requestAnimationFrame(step); }; step(); };
      const draw = () => { const out = model.get("out"); if (out.length && model.get("pick") === "") { model.set("pick", [...out].map(() => 0).join(",")); model.save_changes(); } const pick = model.get("pick"), open = model.get("wide"), ts = ["sf", "fd"]; keep.forEach(([c, b]) => { const on = out.includes(c); b.textContent = `${on ? "keep" : "add up"} ${c} (${WORD[c]})`; b.setAttribute("aria-pressed", on); b.style.color = C[role(c, ts, out)]; b.style.fontWeight = 600; }); slide.textContent = open ? "Slide together" : "Spread out"; slide.disabled = out.length === 3;
        side.replaceChildren(); const { T } = kit(side), mono = "font-family:ui-monospace,monospace;font-size:12.5px;white-space:pre", drop = L.filter(c => !out.includes(c)), row = []; let pad = ""; [...out].forEach(c => { row.push([`${pad}for ${c} in range(${SIZE[c]}):`, c]); pad += "  "; }); if (drop.length) row.push([`${pad}total = 0`]); let q = pad; drop.forEach(c => { row.push([`${q}for ${c} in range(${SIZE[c]}):`, c]); q += "  "; }); const target = `takings${out ? `[${[...out].join(", ")}]` : ""}`; if (drop.length) row.push([`${q}total += orders[s, f] * prices[f, d]`]); else row.push([`${q}${target} = (`], [`${q}  orders[s, f] * prices[f, d])`]); if (drop.length) row.push([`${pad}${target} = total`]);
        row.forEach(([t, c], i) => T(415, 22 + i * 18, t, { style: mono + (c ? `;font-weight:700;fill:${C[role(c, ts, out)]}` : ";fill:currentColor") }));
        const sum = {}, parts = {}; each(L, e => { const z = key(out, e); sum[z] = (sum[z] || 0) + ORDERS[e.s][e.f] * PRICES[e.f][e.d]; (parts[z] ||= []).push(`${ORDERS[e.s][e.f]}·${PRICES[e.f][e.d]}`); });
        if (out.length < 3) table(side, 445, 214, out, z => sum[z], c => role(c, ts, out), z => z === pick || !out.length ? [C.sum, .5] : null, out.length ? z => { model.set("pick", z); model.set("wide", true); model.save_changes(); } : null, "takings"); else T(415, 200, "24 products, nothing added up: a block of 3 × 4 × 2", { class: "big", style: "font-size:12.5px" });
        const z = out.length ? pick : "", list = parts[z] || [], who = [...out].map((c, i) => NAMES[c][pick.split(",")[i]]).join(", ");
        say.innerHTML = `${paint(`sf,fd->${out}`)} &nbsp; ` + (out.length === 3 ? "<b>Every letter is kept,</b> so nothing is added up. Drop one." : `<b>${out ? who : "Everything"}: ${list.length > 8 ? list.slice(0, 7).join(" + ") + " + …" : list.join(" + ")} = ${sum[z]}.</b> ${drop.length === 3 ? "All three letters are missing after the arrow, so one number is left." : `The dots slide together along ${drop.join(" and ")}, because ${drop.length > 1 ? "these letters are" : "this letter is"} missing after the arrow.`}`); go(); };
      const stop = listen(model, ["out", "pick", "wide"], draw); return () => { stop(); cancelAnimationFrame(id); };
    } };
    """
    )
    _css = BASE_CSS
    out = traitlets.Unicode("sd").tag(sync=True)
    pick = traitlets.Unicode("0,0").tag(sync=True)
    wide = traitlets.Bool(True).tag(sync=True)


@app.class_definition(hide_code=True)
class Gallery(anywidget.AnyWidget):
    """Ten operations written as equations, on small tables."""

    _esm = (
        BASE
        + EIN
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 175" }), say = div("say"); say.style.minHeight = "5em"; const SHOPFEE = [2, 1, 3], SAT = PRICES.map(r => r[0]), OWN = [[2, 1, 4, 5], [2, 2, 3, 5], [3, 1, 4, 4]], MOVED = [[5, 1, 0], [2, 6, 1], [0, 3, 4]];
      const OPS = [["sf->fs", "Transpose", "x.T", [["orders", ORDERS]], "Same letters, new order: rows become columns."], ["sf->", "Sum of all", "x.sum()", [["orders", ORDERS]], "Nothing after the arrow: add up everything."], ["sf->s", "Sum of rows", "x.sum(axis=1)", [["orders", ORDERS]], "Drop f: one total per shop."], ["ii->i", "Diagonal", "np.diag(x)", [["crates moved", MOVED]], "Crates moved from shop to shop. The same letter twice in one input: walk both axes together."], ["ii->", "Trace", "np.trace(x)", [["crates moved", MOVED]], "Walk the diagonal, and add it up."],
        ["s,f->sf", "Outer product", "np.outer(x, y)", [["fee", SHOPFEE], ["Saturday", SAT]], "No shared letter: every pair of cells meets."], ["sf,sf->sf", "Cell by cell", "x * y", [["orders", ORDERS], ["own prices", OWN]], "All letters shared and kept: multiply matching cells."], ["sf,sf->s", "Dot product per row", "(x * y).sum(axis=1)", [["orders", ORDERS], ["own prices", OWN]], "Multiply matching cells, then add up each row."], ["sf,f->s", "Table times list", "x @ y", [["orders", ORDERS], ["Saturday", SAT]], "Every row meets the same list."], ["sf,fd->sd", "Matrix product", "x @ y", [["orders", ORDERS], ["prices", PRICES]], "The shared letter f is added up: rows meet columns."]];
      const [bar, mark] = choice(model, "eq", OPS.map(o => [o[0], o[1]])); model.on("change:eq", () => { model.set("pick", ""); model.save_changes(); }); box.append(bar, svg, say); el.append(box);
      const draw = () => { mark(); svg.replaceChildren(); const eq = model.get("eq"), op = OPS.find(o => o[0] === eq), [ts, out] = cutEq(eq), tint = c => role(c, ts, out), L = uniq(ts.join("")), res = {}, parts = {}, hits = {};
        each(L, e => { const z = key(out, e), vs = ts.map((t, i) => at(op[3][i][1], t, e)); res[z] = (res[z] || 0) + vs.reduce((a, b) => a * b, 1); (parts[z] ||= []).push(vs.join("·")); (hits[z] ||= ts.map(() => new Set())).forEach((h, i) => h.add(key(ts[i], e))); });
        let pick = model.get("pick"); if (!(pick in res)) pick = out.length === 2 ? "1,1" : out.length ? "1" : ""; const kept = [...out].some(c => tint(c) === "sum") ? C.none : C.sum;
        let x = 40; ts.forEach((t, i) => { const [w] = table(svg, x, 48, t, k => k.split(",").reduce((v, j) => v[+j], op[3][i][1]), tint, k => hits[pick][i].has(k) ? [C.sum, .5] : null, null, op[3][i][0]); x += w + 26; if (i < ts.length - 1) { kit(svg).T(x - 6, 80, "·", { class: "big", style: "font-size:24px" }); x += 34; } });
        kit(svg).T(x, 82, "→", { class: "big", style: "font-size:22px" }); table(svg, x + 58, 48, out, k => res[k], tint, k => k === pick ? [C.sum, .5] : null, out.length ? k => { model.set("pick", k); model.save_changes(); } : null, "result");
        const list = parts[pick]; say.innerHTML = `${paint(eq)} &nbsp; <code>${op[2]}</code><br><b>${op[4]}</b> ${list.length > 1 ? `Marked cell: ${list.join(" + ")} = ${res[pick]}.` : `Marked cell: ${list[0]}${list[0].includes("·") ? ` = ${res[pick]}` : ", copied"}.`}${out.length ? " Click another result cell." : ""}`; };
      return listen(model, ["eq", "pick"], draw);
    } };
    """
    )
    _css = BASE_CSS
    eq = traitlets.Unicode("sf,fd->sd").tag(sync=True)
    pick = traitlets.Unicode("").tag(sync=True)


@app.class_definition(hide_code=True)
class Strings(anywidget.AnyWidget):
    """Long equations drawn as tensors whose equal letters are tied together."""

    _esm = (
        BASE
        + EIN
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 250" }), say = div("say"); say.style.minHeight = "6em";
      const BIG = { "bhqd,bhkd->bhqk": ["Attention: scores", ["queries", "keys", "scores"], { b: "text", h: "head", q: "asking word", k: "word looked at", d: "number" }, "How well does each asking word match each other word? One dot product per pair of words, in every head."],
        "bhqk,bhkd->bhqd": ["Attention: mixing", ["shares", "values", "mix"], { b: "text", h: "head", q: "asking word", k: "word looked at", d: "number" }, "Now k is added up instead: each word receives a weighted mix of all words' values."],
        "bqc,bchw->bqhw": ["Image masks", ["objects", "pixels", "masks"], { b: "image", q: "object", c: "feature", h: "row", w: "column" }, "Each object holds a list of features. Compare it with every pixel's list, and you get one mask per object."],
        "md,mnp->npd": ["Mixture of experts", ["words", "shares", "slots"], { m: "word", d: "number", n: "expert", p: "slot" }, "Soft mixture of experts: every slot of every expert receives its own mix of all words."],
        "bn,anm,bm->ba": ["Bilinear layer", ["left", "weights", "right", "output"], { b: "example", n: "left feature", m: "right feature", a: "output" }, "Three inputs at once: every pair of left and right features gets a weight, for every output."] };
      const [bar, mark] = choice(model, "eq", Object.entries(BIG).map(([k, v]) => [k, v[0]])); model.on("change:eq", () => { model.set("pick", ""); model.save_changes(); }); box.append(bar, svg, say); el.append(box);
      const draw = () => { mark(); svg.replaceChildren(); const eq = model.get("eq"), [, names, word, story] = BIG[eq], [ts, out] = cutEq(eq), cols = [...ts, out], pick = model.get("pick"), W = 740 / cols.length, spot = {}, wires = make("g"); svg.append(wires); const { T } = kit(svg);
        cols.forEach((t, i) => { const x = W * i + W / 2, last = i === ts.length; T(x, 20, names[i], { "text-anchor": "middle", class: "big" }); if (last) T(W * i + 6, 24, "→", { class: "big", style: "font-size:22px" }); [...t].forEach((c, j) => { const y = 56 + j * 50, r = role(c, ts, out), dim = pick && pick !== c, g = make("g", { opacity: dim ? .25 : 1 }), p = kit(g); svg.append(g); p.R(x - 58, y - 17, 116, 34, C[r], pick === c ? .55 : .22, { stroke: C[r], rx: 8 }); p.T(x - 51, y + 6, c, { style: `font-size:18px;font-weight:700;fill:${C[r]}`, class: pick === c ? "halo" : "" }); p.T(x - 30, y + 4, word[c], { style: "font-size:11px;fill:currentColor" }); press(g, () => { model.set("pick", pick === c ? "" : c); model.save_changes(); }); g.setAttribute("aria-label", `letter ${c} in ${names[i]}`); (spot[c] ||= []).push([x, y]); }); });
        Object.entries(spot).forEach(([c, ps]) => { const r = role(c, ts, out); ps.slice(1).forEach(([x, y], i) => { const [u, v] = ps[i], a = u + 58, b = x - 58, far = x - u > W + 1; wires.append(make("path", { d: far ? `M${a},${v} C${a + 40},${v} ${a + 30},238 ${(a + b) / 2},238 S${b - 40},${y} ${b},${y}` : `M${a},${v} C${(a + b) / 2},${v} ${(a + b) / 2},${y} ${b},${y}`, fill: "none", stroke: C[r], "stroke-width": pick === c ? 5 : 3, "stroke-opacity": pick && pick !== c ? .15 : .75 })); }); });
        const L = uniq(ts.join("")), keep = [...out].map(c => `${word[c]} <b>${c}</b>`).join(", "), drop = L.filter(c => !out.includes(c)).map(c => `${word[c]} <b>${c}</b>`).join(" and "), n = c => ts.filter(t => t.includes(c)).length;
        say.innerHTML = `${paint(eq)}<br>` + (pick ? `<b>${pick} is the ${word[pick]}.</b> ` + (role(pick, ts, out) === "sum" ? "It ties inputs together but never reaches the output: multiply matching entries, and add them up." : role(pick, ts, out) === "batch" ? "It is in several inputs and in the output: the same job is repeated for each value, and different values never mix." : "It comes from one input and stays in the output: it is an axis of the answer.") : `<b>Read it aloud:</b> for every ${keep}, multiply and add up over every ${drop}. ${story}`); };
      return listen(model, ["eq", "pick"], draw);
    } };
    """
    )
    _css = BASE_CSS
    eq = traitlets.Unicode("bhqd,bhkd->bhqk").tag(sync=True)
    pick = traitlets.Unicode("").tag(sync=True)


@app.class_definition(hide_code=True)
class Factory(anywidget.AnyWidget):
    """The axes of two tensors, sorted, fused, multiplied and split again."""

    _esm = (
        BASE
        + EIN
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 290" }), say = div("say"); say.style.minHeight = "4.4em";
      const JOBS = { "sf,fd->sd": ["Fruit stands", { s: 3, f: 4, d: 2 }], "bhqd,bhkd->bhqk": ["Attention: scores", { b: 2, h: 8, q: 50, k: 50, d: 64 }], "bqc,bchw->bqhw": ["Image masks", { b: 2, q: 100, c: 256, h: 64, w: 64 }], "md,mnp->npd": ["Mixture of experts", { m: 200, d: 64, n: 8, p: 4 }], "abfg,gcbf->cab": ["A tangled one", { a: 9, b: 2, f: 4, g: 3, c: 20 }] };
      const [bar, mark] = choice(model, "eq", Object.entries(JOBS).map(([k, v]) => [k, v[0]])), nav = div("bar"), back = button("← Back", () => jump(-1)), next = button("Next step →", () => jump(1)), jump = d => { model.set("step", clamp(model.get("step") + d, 0, 5)); model.save_changes(); }, count = document.createElement("span"); nav.append(back, next, count); box.append(bar, svg, nav, say); el.append(box);
      const TITLE = ["As given", "1. Sort", "2. Fuse", "3. Multiply", "4. Split", "5. Put in order"]; let tiles = {}, made = "", fused = make("g"), pic = make("g"), id = 0;
      const plan = () => { const eq = model.get("eq"), [[a, b], out] = cutEq(eq), z = JOBS[eq][1], G = { batch: [...out].filter(c => a.includes(c) && b.includes(c)), left: [...out].filter(c => a.includes(c) && !b.includes(c)), right: [...out].filter(c => b.includes(c) && !a.includes(c)), sum: [...a].filter(c => b.includes(c) && !out.includes(c)) }; return { eq, a, b, out, z, G }; };
      const build = ({ eq, a, b, out, z }) => { svg.replaceChildren(fused); tiles = {}; [["x", a], ["y", b], ["r", out]].forEach(([n, t], row) => { const p = kit(svg); p.T(14, [62, 142, 232][row] + 6, ["first", "second", "result"][row], { class: "big", style: "font-size:13px" }); [...t].forEach(c => { const g = make("g", { style: "transition:transform .55s,opacity .4s" }), q = kit(g), r = role(c, [a, b], out); q.R(0, 0, 46, 40, C[r], .3, { stroke: C[r] }); q.T(23, 18, c, { "text-anchor": "middle", style: `font-size:17px;font-weight:700;fill:${C[r]}` }); q.T(23, 34, z[c], { "text-anchor": "middle", style: "font-size:11px;fill:currentColor" }); svg.append(g); tiles[n + c] = g; }); }); svg.append(pic); made = eq; };
      const draw = () => { mark(); const p = plan(), { eq, a, b, out, z, G } = p, s = model.get("step"); if (made !== eq) build(p); back.disabled = s === 0; next.disabled = s === 5; count.innerHTML = `<b>${TITLE[s]}</b>`;
        const n = g => g.reduce((v, c) => v * z[c], 1), sorted = { x: [G.batch, G.left, G.sum], y: [G.batch, G.sum, G.right], r: [G.batch, G.left, G.right] }, Y = { x: 42, y: 122, r: 212 }; fused.replaceChildren(); const F = kit(fused);
        const lay = (row, groups, gap, inner) => { let x = 76; groups.forEach(g => { const x0 = x; g.forEach(c => { tiles[row + c].style.transform = `translate(${x}px,${Y[row]}px)`; x += 46 + inner; }); if (!inner) { const w = Math.max(30, g.length * 46), cl = g === G.batch ? "batch" : g === G.left ? "left" : g === G.right ? "right" : "sum"; F.R(x0 - 5, Y[row] - 5, w + 10, 50, C[cl], g.length ? .16 : .08, { stroke: C[cl], "stroke-dasharray": g.length ? "none" : "3 3" }); F.T(x0 + w / 2, Y[row] + 62, n(g).toLocaleString("en"), { "text-anchor": "middle", class: "big", style: `fill:${C[cl]}` }); x = x0 + w; } x += gap; }); };
        const flat = t => [[...t]]; s === 0 ? (lay("x", flat(a), 0, 8), lay("y", flat(b), 0, 8)) : s === 1 ? (lay("x", sorted.x, 10, 6), lay("y", sorted.y, 10, 6)) : (lay("x", sorted.x, 18, 0), lay("y", sorted.y, 18, 0)); s <= 3 ? s === 3 ? lay("r", sorted.r, 18, 0) : lay("r", sorted.r, 10, 6) : s === 4 ? lay("r", sorted.r, 10, 6) : lay("r", flat(out), 0, 8);
        [...out].forEach(c => { tiles["r" + c].style.opacity = s >= 3 ? 1 : 0; }); if (s < 3) F.T(76, 237, "?", { class: "big", style: "font-size:22px" });
        pic.replaceChildren(); const D = kit(pic), px = v => 12 + 10 * Math.log2(1 + v), [B, l, m, r] = [n(G.batch), n(G.left), n(G.sum), n(G.right)], stack = Math.min(B, 4); if (s >= 2) { const x0 = 455, y0 = 60, gap = 22, slab = (x, y, w, h, c1, c2) => { for (let i = stack - 1; i >= 0; i--) { pic.append(make("rect", { x: x + i * 5, y: y - i * 5, width: w, height: h, rx: 2, fill: "light-dark(#fff,#181c1a)" })); D.R(x + i * 5, y - i * 5, w, h, B > 1 ? C.batch : C.none, .1, { stroke: B > 1 ? C.batch : C.none, "stroke-opacity": .5, rx: 2 }); } pic.append(make("line", { x1: x - 3, x2: x - 3, y1: y, y2: y + h, stroke: C[c1], "stroke-width": 5 }), make("line", { x1: x, x2: x + w, y1: y + h + 3, y2: y + h + 3, stroke: C[c2], "stroke-width": 5 })); };
          slab(x0, y0, px(m), px(l), "left", "sum"); D.T(x0 + px(m) + gap - 3, y0 + 26, "@", { class: "big", style: "font-size:16px" }); slab(x0 + px(m) + 2 * gap, y0, px(r), px(m), "sum", "right"); if (s >= 3) { const y1 = y0 + Math.max(px(l), px(m)) + 38; D.T(x0 - 26, y1 + 24, "=", { class: "big", style: "font-size:16px" }); slab(x0, y1, px(r), px(l), "left", "right"); } if (B > 1) D.T(x0, 24, `${B} matrix products side by side`, {}); }
        const line = (t, perm, sh) => `.transpose(${perm.join(", ")})`, code = { 0: `z = einsum("${eq}", x, y)`, 1: `x = x${line(a, sorted.x.flat().map(c => a.indexOf(c)))}; y = y${line(b, sorted.y.flat().map(c => b.indexOf(c)))}`, 2: `x = x.reshape(${B}, ${l}, ${m}); y = y.reshape(${B}, ${m}, ${r})`, 3: "z = x @ y", 4: `z = z.reshape(${sorted.r.flat().map(c => z[c]).join(", ")})`, 5: `z = z.transpose(${[...out].map(c => sorted.r.flat().indexOf(c)).join(", ")})` }[s];
        const T = ["Colours show the four roles: batch, kept from the first, kept from the second, added up.", "First tensor: batch, kept, added up. Second: batch, added up, kept.", "Treat neighbouring axes of one role as a single long axis. Now both are stacks of plain matrices.", `The added-up axes touch, so a matrix product does all the work: ${(B * l * m * r).toLocaleString("en")} multiplications.`, "Cut the long axes back into the original ones.", sorted.r.flat().join("") === out ? "Already in the order after the arrow: nothing to do." : "Reorder to match the letters after the arrow."][s];
        say.innerHTML = `${paint(eq)} &nbsp; <b>${T}</b><br><code>${code}</code>`; };
      return listen(model, ["eq", "step"], draw);
    } };
    """
    )
    _css = BASE_CSS
    eq = traitlets.Unicode("abfg,gcbf->cab").tag(sync=True)
    step = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Order(anywidget.AnyWidget):
    """Three matrices, three possible first pairs, and the work each costs."""

    _esm = (
        BASE
        + EIN
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 336" }), say = div("say"); const [kn, show] = knobs(model, ["a", "b", "c", "d"].map(k => [k, `length of ${k}`, 1, 100, 1, v => v])); box.append(kn, svg, say); el.append(box);
      const WAYS = [["A and B", "ab,bc->ac", "ac,cd->ad"], ["B and C", "bc,cd->bd", "ab,bd->ad"], ["A and C", "ab,cd->abcd", "abcd,bc->ad"]];
      const draw = () => { show(); svg.replaceChildren(); const z = Object.fromEntries(["a", "b", "c", "d"].map(k => [k, model.get(k)])), n = t => uniq(t.replace(/[^a-z]/g, "")).reduce((v, c) => v * z[c], 1), cost = WAYS.map(w => [n(w[1].split("->")[0]), n(w[2].split("->")[0])]), all = cost.map(c => c[0] + c[1]), low = Math.min(...all), way = model.get("way"), { T, R } = kit(svg), fmt = v => Math.round(v).toLocaleString("en");
        const px = v => 6 + v * .62, mat = (x, y, r, c, name) => { const w = px(z[c]), h = px(z[r]), t = k => role(k, ["ab", "bc", "cd"], "ad"); R(x - w / 2, y - h / 2, w, h, C.none, .25, { stroke: C.none }); T(x, w < 42 ? y + h / 2 + 15 : y + 5, name, { "text-anchor": "middle", class: "big halo" }); T(x - w / 2 - 9, y + 4, r, { "text-anchor": "middle", style: `font-weight:700;font-size:15px;fill:${C[t(r)]}` }); T(x, y - h / 2 - 5, c, { "text-anchor": "middle", style: `font-weight:700;font-size:15px;fill:${C[t(c)]}` }); };
        const joined = (x1, x2) => svg.append(make("path", { d: `M${x1},88 C${x1},102 ${(x1 + x2) / 2},94 ${(x1 + x2) / 2},112 C${(x1 + x2) / 2},94 ${x2},102 ${x2},88`, fill: "none", stroke: C.sum, "stroke-width": 2.5 })); mat(70, 50, "a", "b", "A"); mat(185, 50, "b", "c", "B"); mat(300, 50, "c", "d", "C");
        if (way === 0) { joined(70, 185); mat(128, 168, "a", "c", "AB"); mat(300, 168, "c", "d", "C"); } else if (way === 1) { joined(185, 300); mat(70, 168, "a", "b", "A"); mat(242, 168, "b", "d", "BC"); } else { svg.append(make("path", { d: "M70,88 C70,112 128,100 128,120 M300,88 C300,112 128,104 128,120", fill: "none", stroke: C.sum, "stroke-width": 2.5 })); R(80, 124, 96, 72, C.bad, .2, { stroke: C.bad }); T(128, 156, "a × b × c × d", { "text-anchor": "middle", class: "big", style: "font-size:12px" }); T(128, 174, fmt(z.a * z.b * z.c * z.d), { "text-anchor": "middle" }); mat(290, 160, "b", "c", "B"); }
        svg.append(make("path", { d: "M185,212 L185,228 M180,222 L185,229 L190,222", fill: "none", stroke: C.sum, "stroke-width": 2.5 })); mat(185, 278, "a", "d", "ABC");
        const X = v => 410 + 40 * Math.log10(Math.max(1, v)); T(410, 18, "multiplications (each line: 10 times more)", {}); for (let e = 0; e <= 8; e += 1) svg.append(make("line", { x1: X(10 ** e), x2: X(10 ** e), y1: 28, y2: 262, class: "grid" }));
        WAYS.forEach((w, i) => { const y = 40 + i * 76, g = make("g"), p = kit(g); svg.append(g); p.R(402, y - 8, 334, 66, i === way ? C.sum : C.none, i === way ? .13 : .02, { stroke: i === way ? C.sum : "none" }); p.T(412, y + 9, `Join ${w[0]} first`, { class: "big" }); p.R(410, y + 17, X(all[i]) - 410, 14, i === 2 ? C.bad : C.sum, all[i] === low ? 1 : .55); p.T(412, y + 48, `${fmt(cost[i][0])} + ${fmt(cost[i][1])} = ${fmt(all[i])}`, { style: "fill:currentColor" }); press(g, () => { model.set("way", i); model.save_changes(); }); g.setAttribute("aria-label", `Join ${w[0]} first`); });
        const k = all.indexOf(low), r = all[way] / low; say.innerHTML = `<b>${all[way] === low ? "This is the cheapest order." : `This order costs ${r >= 10 ? fmt(r) : r.toFixed(1)} times as much as the cheapest.`}</b> ` + (way === 2 ? "A and C share no letter, so joining them only builds a huge block." : `${paint(WAYS[way][1])} costs ${uniq(WAYS[way][1].split("->")[0].replace(",", "")).join(" × ")}, then ${paint(WAYS[way][2])} costs ${uniq(WAYS[way][2].split("->")[0].replace(",", "")).join(" × ")}. The result is the same either way.`); };
      return listen(model, ["a", "b", "c", "d", "way"], draw);
    } };
    """
    )
    _css = BASE_CSS
    a = traitlets.Int(80).tag(sync=True)
    b = traitlets.Int(60).tag(sync=True)
    c = traitlets.Int(70).tag(sync=True)
    d = traitlets.Int(2).tag(sync=True)
    way = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Swap(anywidget.AnyWidget):
    """The slopes of an input: the equation with that input and the output exchanged."""

    _esm = (
        BASE
        + EIN
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 275" }), say = div("say"); say.style.minHeight = "6em"; const PRICE1 = PRICES.map(r => r[0]), OWN = [[2, 1, 4, 5], [2, 2, 3, 5], [3, 1, 4, 4]], MOVED = [[5, 1, 0], [2, 6, 1], [0, 3, 4]];
      const OPS = [["sf,fd->sd", "Matrix product", [["orders", ORDERS], ["prices", PRICES]]], ["sf,sf->sf", "Cell by cell", [["orders", ORDERS], ["own prices", OWN]]], ["sf->fs", "Transpose", [["orders", ORDERS]]], ["sf->s", "Sum of rows", [["orders", ORDERS]]], ["ii->i", "Diagonal", [["crates moved", MOVED]]]], SEED = [1, 0, 2, -1, 3, 1, 0, 2, -1, 1, 2, 0];
      const [bar, mark] = choice(model, "eq", OPS.map(o => [o[0], o[1]])), bar2 = div("bar"); model.on("change:eq", () => { model.set("k", 0); model.set("pick", ""); model.save_changes(); }); model.on("change:k", () => { model.set("pick", ""); model.save_changes(); }); box.append(bar, bar2, svg, say); el.append(box); const top = make("g"), low = make("g"); svg.append(top, low); let made = "", blocks = [];
      const draw = () => { mark(); const eq = model.get("eq"), op = OPS.find(o => o[0] === eq), [ts, out] = cutEq(eq), k = Math.min(model.get("k"), ts.length - 1), sw = model.get("swapped"), tint = c => role(c, ts, out);
        bar2.replaceChildren(...ts.map((t, i) => { const b = button(`slopes of ${op[2][i][0]}`, () => { model.set("k", i); model.save_changes(); }); b.setAttribute("aria-pressed", i === k); return b; }), (() => { const b = button(sw ? "Swap back" : "Swap", () => { model.set("swapped", !sw); model.save_changes(); }); b.style.fontWeight = 700; return b; })());
        if (made !== eq) { top.replaceChildren(); blocks = [...ts, out].map(t => { const g = make("g", { style: "transition:transform .7s" }), p = kit(g); g.box = p.R(0, 0, 40 + 16 * t.length, 40, C.none, .15, { rx: 8 }); [...t].forEach((c, j) => p.T(26 + j * 17, 27, c, { "text-anchor": "middle", style: `font-size:22px;font-weight:700;fill:${C[tint(c)]}` })); top.append(g); return g; }); made = eq; const p = kit(top); p.T(268 + (ts.length - 2) * 45, 38, "→", { class: "big", style: "font-size:24px" }); if (ts.length > 1) p.T(170, 38, ",", { class: "big", style: "font-size:24px" }); }
        const X = i => i === ts.length ? 312 + (ts.length - 2) * 45 : ts.length > 1 ? 85 + i * 98 : 120; blocks.forEach((g, i) => { const to = !sw ? i : i === k ? ts.length : i === ts.length ? k : i; g.style.transform = `translate(${X(to)}px,10px)`; g.box.setAttribute("stroke", i === k || i === ts.length ? C.now : "none"); g.box.setAttribute("stroke-width", 2.5); }); low.replaceChildren(); kit(low).T(420, 36, sw ? "slopes flow back" : "values flow forward", { class: "big" });
        let q = 0; const G = {}, res = {}, S = {}, hit = {}; each(uniq(out), e => { G[key(out, e)] = SEED[q++]; }); each(uniq(ts[k]), e => { S[key(ts[k], e)] = 0; }); const L = uniq(ts.join("")); each(L, e => { const z = key(out, e), me = key(ts[k], e), rest = ts.map((t, i) => i === k ? 1 : at(op[2][i][1], t, e)).reduce((a, b) => a * b, 1); res[z] = (res[z] || 0) + rest * at(op[2][k][1], ts[k], e); S[me] += G[z] * rest; (hit[me] ||= []).push([z, ts.map(t => key(t, e)), rest, e]); });
        const full = key => key in S ? S[key] : 0; let pick = model.get("pick"); if (pick === "") pick = ts[k].length > 1 ? "0,0" : "0"; const hits = hit[pick] || [], val = (t, x) => c => at(x, t, Object.fromEntries([...t].map((l, j) => [l, +c.split(",")[j]]))), cell = (t, x) => c => c.split(",").reduce((v, i) => v[+i], x), act = c => { model.set("pick", c); model.save_changes(); };
        const Y = 118; let x = 40; if (!sw) { ts.forEach((t, i) => { const [w] = table(low, x, Y, t, cell(t, op[2][i][1]), tint, c => i === k ? c === pick ? [C.now, .55] : null : hits.some(h => h[1][i] === c) ? [C.sum, .5] : null, i === k ? act : null, op[2][i][0]); x += w + 62; }); kit(low).T(x - 40, Y + 40, "→", { class: "big", style: "font-size:22px" }); const [w] = table(low, x + 10, Y, out, c => res[c], tint, c => hits.some(h => h[0] === c) ? [C.sum, .5] : null, null, "result"); table(low, x + w + 90, Y, out, c => G[c], tint, c => hits.some(h => h[0] === c) ? [C.sum, .5] : null, null, "goal's slopes G"); }
        else { const slot = (i) => i === k ? [out, c => G[c], c => hits.some(h => h[0] === c) ? [C.sum, .5] : null, "slopes G"] : [ts[i], cell(ts[i], op[2][i][1]), c => hits.some(h => h[1][i] === c) ? [C.sum, .5] : null, op[2][i][0]]; ts.forEach((_, i) => { const [t, v, l, name] = slot(i), [w] = table(low, x, Y, t, v, tint, l, null, name); x += w + 62; }); kit(low).T(x - 40, Y + 40, "→", { class: "big", style: "font-size:22px" }); table(low, x + 10, Y, ts[k], full, tint, c => c === pick ? [C.now, .55] : null, act, `slopes of ${op[2][k][0]}`); }
        const e = hits[0]?.[3], where = e ? uniq(ts[k]).map(c => NAMES[c][e[c]]).join(", ") : "", chain = hits.map(h => `${G[h[0]] < 0 ? `(${G[h[0]]})` : G[h[0]]}·${h[2]}`).join(" + "), lone = uniq(ts[k]).filter(c => !out.includes(c) && !ts.some((t, i) => i !== k && t.includes(c))), swapEq = ts.map((t, i) => i === k ? out : t).join(",") + "->" + ts[k];
        say.innerHTML = `${paint(eq)} &nbsp;becomes&nbsp; ${paint(swapEq, eq)}<br>` + (!hits.length ? "<b>This cell is off the diagonal.</b> It never reaches the result, so its slope is 0." : `<b>One more in “${op[2][k][0]}” at ${where}:</b> ${hits.length > 1 ? `${hits.length} results change` : "one result changes"}, by ${hits.map(h => h[2]).join(" and ")}. So the goal changes by ${chain} = ${S[pick]}.`) + (lone.length ? ` The letter ${lone.join(", ")} appears only after the new arrow: copy the slope along it.` : "") + (ts[k][0] === ts[k][1] ? " A letter twice after the new arrow: fill only the diagonal." : ""); };
      return listen(model, ["eq", "k", "swapped", "pick"], draw);
    } };
    """
    )
    _css = BASE_CSS
    eq = traitlets.Unicode("sf,fd->sd").tag(sync=True)
    k = traitlets.Int(0).tag(sync=True)
    swapped = traitlets.Bool(False).tag(sync=True)
    pick = traitlets.Unicode("").tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Einstein summation: one line for every table operation

    `np.einsum("sf,fd->sd", orders, prices)` is a matrix product, and other letters give sums, diagonals, attention and more. Learn to read these letters, then build the function yourself, with slopes for training.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Letters<br/>are loops"] -->|"keep other<br/>letters"| B["2. One notation,<br/>many operations"]
        B -->|"sort letters<br/>by role"| C["3. Two tensors:<br/>a matrix product"]
        C -->|"repeat for<br/>more tensors"| D["4. The order<br/>matters"]
        C -->|"swap two<br/>terms"| E["5. Slopes<br/>for training"]
    """)
    return


@app.cell(hide_code=True)
def _():
    reshape_to = mo.ui.radio(
        ["(3, 4)", "(4, 3) by transpose", "(4, 3) by reshape", "(2, 6) by reshape"],
        value="(3, 4)",
        inline=True,
    )
    return (reshape_to,)


@app.cell(hide_code=True)
def _(reshape_to):
    _x = np.arange(12).reshape(3, 4)
    _y = {
        "(3, 4)": _x,
        "(4, 3) by transpose": _x.T,
        "(4, 3) by reshape": _x.reshape(4, 3),
        "(2, 6) by reshape": _x.reshape(2, 6),
    }[reshape_to.value]
    _cells = "".join(
        "<tr>"
        + "".join(
            f'<td style="width:34px;height:26px;text-align:center;border:2px solid transparent;background:rgba(47,127,224,{0.12 + v * 0.05:.2f});background-clip:padding-box">{v}</td>'
            for v in _r
        )
        + "</tr>"
        for _r in _y
    )
    mo.accordion(
        {
            "Optional refresher: tables, axes and shapes": mo.md("""
    A list of numbers has one **axis**, a table has two (rows, columns), and a stack of tables has three. The general word is **tensor**, and its **shape** lists the length of each axis.

    `orders[0, 2]` picks row 0, column 2: the number in shop 0 for fruit 2. Counting starts at 0.
            """),
            "Optional refresher: the sum sign Σ and the matrix product": mo.md(r"""
    $\sum_{f} q_f\, p_f$ means: multiply $q_f$ by $p_f$ for every $f$, and add up. With 2 apples at 3 € and 1 melon at 5 €, that is $2 \cdot 3 + 1 \cdot 5 = 11$.

    A **matrix product** $R = QP$ does this for every row of $Q$ and every column of $P$: $R_{sd} = \sum_f Q_{sf} P_{fd}$. NumPy writes `Q @ P`. For stacks of tables, `@` multiplies them pair by pair.
            """),
            "Optional refresher: transpose and reshape": mo.vstack(
                [
                    mo.md(
                        "**Transpose** swaps axes. **Reshape** reads the numbers row by row, and only cuts the rows elsewhere."
                    ),
                    reshape_to,
                    mo.Html(f'<table style="width:auto;border-collapse:collapse">{_cells}</table>'),
                ]
            ),
            "Optional refresher: slopes and the chain rule": mo.md(r"""
    The **slope** $\frac{\partial L}{\partial x}$ says how much $L$ changes when $x$ grows a little, per unit of $x$. If $L$ depends on $x$ through several results $r_1, r_2, \dots$, add up all the ways:

    $$\frac{\partial L}{\partial x} = \sum_i \frac{\partial L}{\partial r_i} \, \frac{\partial r_i}{\partial x}$$

    This **chain rule** is how neural networks learn: compute the slope of the error for every weight, then move each weight a little downhill.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. Letters are loops

    Three shops sell four fruits, and prices change by day. Each dot is one product `orders[s, f] * prices[f, d]`. Choose which letters to keep, slide the dots together, and drag to turn the cloud.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Cloud())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So there are only two rules. **Every letter is a loop**, and the same letter always has the same value. **A letter missing after the arrow is added up.**
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"R_{sd} = \sum_{f} Q_{sf}\, P_{fd}", "The matrix product, as in a textbook."),
            (
                r"R_{sd} = Q_{sf}\, P_{fd}",
                "Einstein's idea of 1916: f appears twice, so the sum sign is obvious. Drop it.",
            ),
            (r"sf,\; fd \;\to\; sd", "The names don't matter either. Keep only the letters."),
            (
                r'\texttt{einsum("sf,fd->sd", Q, P)}',
                "Code goes one step further: the output says what to add up, not the repetition.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. One notation, many operations

    Section 1 changed the letters after the arrow. Now change the inputs too: these familiar operations differ only in their letters. Click a cell of the result to see where it comes from.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Gallery())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The notation also makes some proofs very short. Why is the trace of $AB$ the same as the trace of $BA$, even when $AB$ and $BA$ are different tables?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\text{trace}(AB) \;=\; \texttt{ij,ji->} \;=\; \sum_{i,j} A_{ij}\, B_{ji}",
                "Multiply, then add up the diagonal: both letters are gone after the arrow.",
            ),
            (
                r"\sum_{i,j} A_{ij}\, B_{ji} = \sum_{i,j} B_{ji}\, A_{ij}",
                "Plain numbers can swap places.",
            ),
            (
                r"= \sum_{i,j} B_{ij}\, A_{ji}",
                "Names of loops don't matter: call i now j, and j now i.",
            ),
            (r"= \text{trace}(BA)", "This is the first line again, with A and B exchanged."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Read the big ones

    Modern AI code is full of long equations. Follow the strings: gold ones end inside the inputs, all others reach the output. Click a letter.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Strings())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Sources: attention from [Vaswani et al.](https://arxiv.org/abs/1706.03762), masks from [MaskFormer](https://arxiv.org/abs/2107.06278), experts from [Soft MoE](https://arxiv.org/abs/2308.00951), the bilinear layer from the [PyTorch manual](https://docs.pytorch.org/docs/stable/generated/torch.einsum.html).

    Three habits of `np.einsum` surprise people:

    | You write | You get | Why |
    | :-- | :-- | :-- |
    | `ij,jh` (no arrow) | the *transposed* product, `hi` | without an arrow, letters seen once are kept, in alphabetical order |
    | <code style="white-space:nowrap">...ij,...jk->...ik</code> | a matrix product for any number of leading axes | `...` stands for all axes you don't name |
    | `ii->ii` | an error | a letter can appear only once after the arrow |

    ### Your turn: say it in letters

    The inputs are `orders[shop, fruit]` and `prices[fruit, day]`, unless the task says otherwise. Press Enter to check.
    """)
    return


@app.cell(hide_code=True)
def _():
    answers = mo.ui.array(
        [
            mo.ui.text(placeholder="…->…", label=t, full_width=True)
            for t in [
                "How many of each fruit were sold in all? (input: orders)",
                "What do all shops together take on each day? (inputs: orders, prices)",
                "For every pair of shops: how similar are their orders, as a dot product? (inputs: orders, orders)",
                "Each shop has its own prices[shop, fruit, day]. What does each shop take on each day? (inputs: orders, prices)",
            ]
        ]
    )
    mo.vstack([*answers], gap=0.8)
    return (answers,)


@app.cell(hide_code=True)
def _(answers):
    _r = np.random.default_rng(1)
    _q, _p, _own = _r.normal(size=(3, 4)), _r.normal(size=(4, 2)), _r.normal(size=(3, 4, 2))
    _tasks = [
        ((_q,), _q.sum(0)),
        ((_q, _p), (_q @ _p).sum(0)),
        ((_q, _q), _q @ _q.T),
        ((_q, _own), (_q[:, :, None] * _own).sum(1)),
    ]
    _lines, _done = [], 0
    for _n, (_text, (_xs, _want)) in enumerate(zip(answers.value, _tasks), 1):
        if not _text.strip():
            _lines.append(f"{_n}. not answered yet")
            continue
        try:
            _got = LAB.einsum(_text, *_xs)
            if _got.shape == _want.shape and np.allclose(_got, _want):
                _done += 1
                _lines.append(f"{_n}. ✓ right")
            else:
                _lines.append(f"{_n}. ✗ it runs, but gives something else, of shape {_got.shape}")
        except Exception as _error:  # noqa: BLE001
            _lines.append(f"{_n}. ✗ {_error}")
    _head = "**All four right: you speak einsum.**" if _done == 4 else f"**{_done} of 4**"
    mo.callout(mo.md(_head + "\n\n" + "\n".join(_lines)), kind="success" if _done == 4 else "info")
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solutions": mo.md(
                "1. `sf->f`  2. `sf,fd->d`  3. `sf,tf->st` (a new letter for the second shop)  4. `sf,sfd->sd`"
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. Build it: two tensors become one matrix product

    Plain loops always work, but processors are far faster at matrix products. So sort the letters of section 2 by their four roles, and step this machine forward.
    """)
    return


@app.cell(hide_code=True)
def _():
    factory = mo.ui.anywidget(Factory())
    factory  # noqa: B018
    return (factory,)


@app.cell(hide_code=True)
def _(factory):
    _source = part("def pair", "def merge")
    _rows = _source.split("\n")

    def _find(*starts):
        return {n for n, line in enumerate(_rows, 1) if line.strip().startswith(starts)}

    _marks = [
        _find("def pair"),
        _find("batch =", "left =", "right =", "total =", "x = tidy", "y = tidy"),
        _find("x = x.reshape", "y = y.reshape"),
        _find("z = x @ y"),
        _find("made =", "return z.reshape"),
        _find("return z.reshape"),
    ][factory.value["step"]]
    mo.vstack([mo.md("The same step in code:"), show_lines(_source, _marks)])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    This is also what [PyTorch](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/Linear.cpp) and [NumPy](https://github.com/numpy/numpy/blob/main/numpy/_core/einsumfunc.py) (with `optimize=True`) do. But why may we fuse two axes, $f$ of length $F$ and $g$ of length $G$, into one?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"k = f \cdot G + g, \quad 0 \le f < F,\; 0 \le g < G",
                "Reshape reads row by row, so the cell (f, g) lands at place k.",
            ),
            (
                r"f = \lfloor k / G \rfloor, \quad g = k \bmod G",
                "Dividing k by G gives f and the remainder g. So each k comes from exactly one pair.",
            ),
            (
                r"\sum_{f} \sum_{g} X_{l,(f,g)}\, Y_{(f,g),r} = \sum_{k=0}^{FG-1} X_{l,k}\, Y_{k,r}",
                "Both sides add the same products, each once. This needs x and y fused in the same order.",
            ),
            (
                r"Z_{l,r} = \sum_k X_{l,k}\, Y_{k,r}",
                "That is a plain matrix product. The kept axes l and r fuse the same way: a new name per pair.",
            ),
            (
                r"Z_{b,l,r} = \sum_k X_{b,l,k}\, Y_{b,k,r}",
                "Batch letters just number the matrix products. So four roles cover every pair of tensors.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### From text to letters

    Before the machine can run, the text must be read. `parse` splits it, and learns each letter's length from the shapes; `tidy` prepares one tensor, so that only the four roles remain.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "parse": mo.md(f"```python\n{part('def parse', 'def tidy')}\n```"),
            "tidy": mo.md(f"```python\n{part('def tidy', 'def pair')}\n```"),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Is it worth it?** I timed 300 × 300 tables, attention scores for 8 texts of 128 words with 8 heads, and three 60 × 60 tables. `letters.py` is this lesson's code.
    """)
    return


@app.cell(hide_code=True)
def _():
    speed_chart(TIMES)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Measured on one computer (Apple M2 Max, NumPy 2.5); yours will differ. By default `np.einsum` really loops, in fast C code, so for big tensors pass `optimize=True`.

    ## 4. More tensors: the order matters

    Section 3 joins two tensors. For three, join two of them first, then the third. The result never changes, but the work does: set the lengths, and click a way.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Order())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"R_{ad} = \sum_{b}\sum_{c} A_{ab}\, B_{bc}\, C_{cd}",
                "All loops at once: a·b·c·d turns, with two multiplications each.",
            ),
            (
                r"= \sum_{c}\sum_{b} \left(A_{ab}\, B_{bc}\right) C_{cd}",
                "Sums can swap order, and products can be grouped.",
            ),
            (
                r"= \sum_{c} \Big(\sum_{b} A_{ab}\, B_{bc}\Big)\, C_{cd}",
                "C doesn't contain b, so it can leave the sum over b: xz + yz = (x + y)z.",
            ),
            (
                r"T_{ac} = \sum_b A_{ab} B_{bc}, \quad R_{ad} = \sum_c T_{ac}\, C_{cd}",
                "Two small jobs: a·b·c, then a·c·d multiplications.",
            ),
            (
                r"abc + acd \;\;\text{or}\;\; bcd + abd",
                "Pulling C and c, or A and b, outside first gives two valid orders with different costs.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The rule for each step: keep a letter if the output *or a tensor still waiting* needs it. My `plan` tries every order for up to five tensors, then settles for the cheapest next pair, because the number of orders explodes. [opt_einsum](https://joss.theoj.org/papers/10.21105/joss.00753) has better strategies for long lists.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "einsum": mo.md(f"```python\n{part('def einsum', 'def spread')}\n```"),
            "merge and plan": mo.md(f"```python\n{part('def merge', 'def einsum')}\n```"),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. Slopes: swap two terms

    To train with `einsum`, we also need slopes. Say some goal depends on the result, and $G$ holds its slope for every cell of the result. What are the slopes for the *orders*? Press **Swap**, then click a cell.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Swap())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\frac{\partial L}{\partial Q_{sf}} = \sum_{t,d} \underbrace{\frac{\partial L}{\partial R_{td}}}_{G_{td}} \frac{\partial R_{td}}{\partial Q_{sf}}",
                "Chain rule: add up the effect through every result cell. t is any shop.",
            ),
            (
                r"R_{td} = \sum_g Q_{tg}\, P_{gd}",
                "Each result cell is a plain sum of products, with g for any fruit.",
            ),
            (
                r"\frac{\partial R_{td}}{\partial Q_{sf}} = \begin{cases} P_{fd} & \text{if } t = s \\ 0 & \text{otherwise} \end{cases}",
                "Q at (s, f) appears once in R at (s, d), multiplied by P at (f, d), and never in other shops.",
            ),
            (
                r"\frac{\partial L}{\partial Q_{sf}} = \sum_d G_{sd}\, P_{fd}",
                "Only t = s survives.",
            ),
            (
                r"\texttt{sf,fd->sd} \;\Rightarrow\; \texttt{sd,fd->sf}",
                "In letters: Q's term and the output swapped places. Nothing here depended on these letters.",
            ),
        ],
        height=225,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [Laue et al.](https://arxiv.org/abs/2010.03313) prove this for every pair of tensors. Two cases need care, because `einsum` can't write them: a letter found *only* in the wanted input (copy along it), and a letter that input uses *twice* (fill only its diagonal). `spread` does both, so one backward rule covers every equation.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "slope_of": mo.md(f"```python\n{part('def spread', 'class Tensor')}\n```"),
            "Tensor": mo.md(f"```python\n{part('class Tensor', 'def esum')}\n```"),
            "esum": mo.md(f"```python\n{part('def esum', None)}\n```"),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Does it learn?

    This picture has 16 × 16 pixels with 3 colours: 768 numbers. Instead, learn three small tables whose `yk,xk,ck->yxc` looks like it, using nothing but `esum` and its slopes. More $k$ means more layers of paint.
    """)
    return


@app.cell(hide_code=True)
def _():
    paint_k = mo.ui.slider(1, 12, 1, value=8, label="k", show_value=True)
    paint_steps = mo.ui.slider(0, 300, 10, value=100, label="training steps", show_value=True)
    mo.hstack([paint_k, paint_steps], justify="start", gap=2)
    return paint_k, paint_steps


@app.cell(hide_code=True)
def _(paint_k, paint_steps):
    _shots, _losses = lessons_in_painting(paint_k.value)
    _picture, _loss = _shots[paint_steps.value // 10]
    _data = pd.DataFrame({"step": range(len(_losses)), "error": np.sqrt(_losses)})
    _line = alt.Chart(_data).mark_line(color="#2f7fe0", strokeWidth=2.5)
    _dot = alt.Chart(_data.iloc[[paint_steps.value]]).mark_circle(
        size=130, color="#c79200", opacity=1
    )
    _axes = {
        "x": alt.X("step:Q", title="training step"),
        "y": alt.Y("error:Q", title="typical error per number", scale=alt.Scale(domain=[0, 0.8])),
    }
    mo.hstack(
        [
            pixels(PICTURE, "wanted: 768 numbers"),
            pixels(_picture, f"learned: {35 * paint_k.value} numbers"),
            mo.ui.altair_chart(
                (_line.encode(**_axes) + _dot.encode(**_axes)).properties(width=230, height=170),
                chart_selection=False,
                legend_selection=False,
            ),
        ],
        justify="start",
        gap=1.5,
        wrap=True,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion({"The training code, exactly as it runs here": mo.md(f"```python\n{LEARN}\n```")})
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Your turn: write the swap

    Return the equation for the slopes of input number `k` (counting from 0). Put the output's letters first, then the other inputs in their old order. Click outside the box to test it.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def swap(equation, k):
            inputs, out = equation.split("->")
            terms = inputs.split(",")
            return equation
        """).strip(),
        language="python",
        min_height=130,
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _cases = [
        ("sf,fd->sd", 0, "sd,fd->sf"),
        ("sf,fd->sd", 1, "sd,sf->fd"),
        ("bhqd,bhkd->bhqk", 1, "bhqk,bhqd->bhkd"),
        ("bn,anm,bm->ba", 1, "ba,bn,bm->anm"),
        ("sf->fs", 0, "fs->sf"),
    ]
    try:
        _out = run_reader_code(editor.value, "swap", [(e, k) for e, k, _ in _cases])
        _marks = [str(_got).replace(" ", "") == _want for _got, (_, _, _want) in zip(_out, _cases)]
        _lines = [
            f"- {'✓' if _ok else '✗'} input {k} of `{e}`: `{_got}`"
            for _ok, _got, (e, k, _) in zip(_marks, _out, _cases)
        ]
        _text = (
            "**All right: that is the backward rule.**\n\n" if all(_marks) else ""
        ) + "\n".join(_lines)
        _kind = "success" if all(_marks) else "warn"
    except Exception as _error:  # noqa: BLE001
        _text, _kind = f"`{type(_error).__name__}: {_error}`", "danger"
    mo.callout(mo.md(_text), kind=_kind)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Hint": mo.md("`terms.pop(k)` takes one term out of the list and returns it."),
            "Solution": mo.md("""
    ```python
    def swap(equation, k):
        inputs, out = equation.split("->")
        terms = inputs.split(",")
        wanted = terms.pop(k)
        return ",".join([out, *terms]) + "->" + wanted
    ```
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Putting it together: the einsum workbench

    Type any equation. Its letters decide everything below: how to read it, how it runs, and its slopes. Try `ij,jk,kl->il`, `ii->`, `ij,jh`, or break it with `ij->ii`.
    """)
    return


@app.cell(hide_code=True)
def _():
    bench = mo.ui.text(value="bn,anm,bm->ba", label="equation")
    lengths = mo.ui.text(value="", placeholder="b=2 n=3", label="lengths (optional)")
    mo.hstack([bench, lengths], justify="start", gap=2, wrap=True)
    return bench, lengths


@app.cell(hide_code=True)
def _(bench, lengths):
    try:
        _view = mo.md(workbench(bench.value, lengths.value))
    except ValueError as _error:
        _view = mo.callout(mo.md(f"**This can't run:** {_error}."), kind="warn")
    _view  # noqa: B018
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Take it with you

    `letters.py` holds everything above in one file that needs only NumPy. It is made for reading: for real work, use `np.einsum`, `torch.einsum` or `jax.numpy.einsum`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("""
    ```python
    import numpy as np
    from letters import Tensor, einsum, esum

    q = np.random.rand(2, 8, 5, 16)  # text, head, asking word, numbers
    k = np.random.rand(2, 8, 7, 16)
    print(einsum("bhqd,bhkd->bhqk", q, k).shape)  # (2, 8, 5, 7)

    w, x = Tensor(np.random.rand(3, 4)), Tensor(np.random.rand(4))
    y = esum("of,f->o", w, x).apply(np.tanh, lambda v: 1 - np.tanh(v) ** 2)
    esum("o,o->", y, y).backward()
    print(w.slope.shape)  # (3, 4)
    ```
            """),
            mo.download(LETTERS.encode(), filename="letters.py", label="Download letters.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Check yourself

    Drag each meaning to its equation.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What does it do?",
            left=["ij->ji", "ii->", "i,j->ij", "ij,jk->ik", "bij,bjk->bik", "ij,ij->"],
            right=[
                "matrix product",
                "add up the diagonal",
                "multiply cell by cell, then add up everything",
                "swap rows and columns",
                "one matrix product per batch",
                "every pair of two lists",
            ],
            correct_matches={0: 3, 1: 1, 2: 5, 3: 0, 4: 4, 5: 2},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** upper and lower indices as used in physics, sparse tensors, axes of length 1 that stretch (NumPy allows them, `letters.py` doesn't), and slopes of slopes. For how recording and playing back a whole program works, see the lesson on [automatic differentiation](automatic_differentiation.html).
    """)
    return


if __name__ == "__main__":
    app.run()
