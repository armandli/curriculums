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
# title = "Linear programming and the simplex method"
# summary = "Plan a bakery's day, walk the corners to the best plan, build the solver in C++, and speed it up with the revised method."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Linear programming and the simplex method")

with app.setup:
    import html
    import random
    from fractions import Fraction
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget, OrderingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = the plan, green = slack (what is left over),
    # orange = helpers, red = a broken rule, violet = the pivot.
    BLUE, GREEN, ORANGE, RED, VIOLET, GREY = (
        "#257de0", "#0f9d76", "#f47230", "#e5383b", "#8b5cf6", "#8a8f98",
    )  # fmt: skip

    # The picture of a two-variable problem, shared by the custom widgets.
    PLANE = """
    const NS = "http://www.w3.org/2000/svg";
    const make = (tag, attrs = {}, text) => {
      const node = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    const XM = 13, YM = 10, U = 31, L = 36, T = 12, W = L + XM * U + 14, H = T + YM * U + 40;
    const px = x => L + x * U, py = y => T + (YM - y) * U;
    const over = (r, x, y) => (r.sense === "≥" ? -1 : 1) * (r.a[0] * x + r.a[1] * y - r.b);
    const clip = (poly, r) => {
      const out = [];
      poly.forEach((p, i) => {
        const q = poly[(i + 1) % poly.length], f = over(r, ...p), g = over(r, ...q);
        if (f <= 1e-9) out.push(p);
        if ((f < -1e-9 && g > 1e-9) || (f > 1e-9 && g < -1e-9)) {
          const t = f / (f - g);
          out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
        }
      });
      return out;
    };
    const segment = (a, b) => {  // the line a·(x, y) = b, cut to the picture
      const hits = [];
      const add = (x, y) => {
        if (x > -1e-9 && x < XM + 1e-9 && y > -1e-9 && y < YM + 1e-9) hits.push([x, y]);
      };
      if (a[1]) { add(0, b / a[1]); add(XM, (b - a[0] * XM) / a[1]); }
      if (a[0]) { add(b / a[0], 0); add((b - a[1] * YM) / a[0], YM); }
      hits.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
      return hits.length ? [hits[0], hits[hits.length - 1]] : null;
    };
    const drawPlane = (g, rules, plan, profit) => {
      g.replaceChildren();
      for (let x = 0; x <= XM; x++) {
        g.append(make("line", { x1: px(x), x2: px(x), y1: py(0), y2: py(YM), class: "grid" }));
        if (x % 2 === 0) g.append(make("text", { x: px(x), y: py(0) + 15, "text-anchor": "middle" }, x));
      }
      for (let y = 0; y <= YM; y++) {
        g.append(make("line", { x1: px(0), x2: px(XM), y1: py(y), y2: py(y), class: "grid" }));
        if (y % 2 === 0) g.append(make("text", { x: L - 7, y: py(y) + 4, "text-anchor": "end" }, y));
      }
      g.append(make("text", { x: px(XM / 2), y: H - 5, "text-anchor": "middle" }, "x = loaves"));
      g.append(make("text", { x: 10, y: py(YM / 2), "text-anchor": "middle",
        transform: `rotate(-90 10 ${py(YM / 2)})` }, "y = cakes"));
      let poly = [[0, 0], [XM, 0], [XM, YM], [0, YM]];
      for (const r of rules) poly = clip(poly, r);
      if (poly.length) g.append(make("polygon", {
        points: poly.map(p => `${px(p[0])},${py(p[1])}`).join(" "), class: "allowed" }));
      const level = profit[0] * plan[0] + profit[1] * plan[1], same = segment(profit, level);
      if (same) g.append(make("line", { x1: px(same[0][0]), y1: py(same[0][1]),
        x2: px(same[1][0]), y2: py(same[1][1]), class: "same" }));
      for (const r of rules) {
        const s = segment(r.a, r.b);
        if (!s) continue;
        const bad = over(r, ...plan) > 1e-9;
        g.append(make("line", { x1: px(s[0][0]), y1: py(s[0][1]), x2: px(s[1][0]), y2: py(s[1][1]),
          class: bad ? "rule bad" : "rule" }));
        const high = r.a[0] === 0;
        const at = high ? [px(XM) - 4, py(s[1][1]) - 6] : [0, 1].map(k => {
          const f = r.sense === "≥" ? 0.6 : 0.1, v = s[0][k] + f * (s[1][k] - s[0][k]);
          return k ? py(v) - 4 : px(v) + 6;
        });
        g.append(make("text", { x: at[0], y: at[1], class: bad ? "name bad" : "name",
          "text-anchor": high ? "end" : "start" }, r.name));
      }
    };
    """

    PLANE_CSS = """
    .lp { display: flex; flex-wrap: wrap; gap: 14px; font: 14px system-ui, sans-serif;
      color: light-dark(#1f2328, #e6e6e6); }
    .lp svg { width: 453px; max-width: 100%; flex: none; touch-action: none; }
    .lp svg text { font-size: 12px; fill: light-dark(#59606b, #a9b0ba); }
    .lp svg text.name { font-weight: 600; paint-order: stroke; stroke-width: 4px;
      stroke: light-dark(#fff, #181c1a); }
    .lp svg text.bad { fill: #e5383b; }
    .lp .grid { stroke: #8a8f98; stroke-opacity: .2; }
    .lp .allowed { fill: #257de0; fill-opacity: .16; }
    .lp .rule { stroke: #8a8f98; stroke-width: 2.5; }
    .lp .rule.bad { stroke: #e5383b; stroke-width: 3.5; }
    .lp .same { stroke: #257de0; stroke-width: 1.5; stroke-dasharray: 6 5; }
    .lp .dot { fill: #257de0; stroke: light-dark(#fff, #181c1a); stroke-width: 2; }
    .lp .dot.bad { fill: #e5383b; }
    .lp button { font: inherit; color: inherit; background: none; cursor: pointer;
      border: 1px solid #8a8f9888; border-radius: 6px; padding: 2px 8px; }
    .lp button:disabled { opacity: .45; cursor: default; }
    """

    # What each function is for, and what goes wrong without it.
    PURPOSE = {
        "standardize": (
            "one shape for every problem: equations, no negative amounts, a start for each line.",
            "the steps below would need a special case for every kind of rule.",
        ),
        "set_goal": (
            "loads a goal and rewrites it so that columns owning a line have gain 0.",
            "the gains would ignore what the owners already earn, and point the wrong way.",
        ),
        "choose_column": (
            "finds an amount worth raising. None left means that we are done.",
            "we wouldn't know where to go, or when to stop.",
        ),
        "choose_row": (
            "finds the first rule to run out, so we stop on a corner. None means endless.",
            "we would walk straight through a rule.",
        ),
        "pivot": (
            "moves to the next corner by rewriting the table from its point of view.",
            "we would know the best move but never make it.",
        ),
        "find_first_corner": (
            "shrinks the helpers to 0 to find any allowed plan.",
            "we might start from a plan that breaks a rule, and never notice impossible problems.",
        ),
        "dismiss_helpers": (
            "takes lines away from helpers that ended at 0, and deletes repeated rules.",
            "a helper could quietly grow again and break its rule.",
        ),
        "read_answer": (
            "turns the table back into loaves and cakes.",
            "the answer would stay hidden in the amounts.",
        ),
        "obeys_rules": (
            "checks the answer against the original rules, not the table.",
            "rounding or a bug could hand you a wrong plan labelled optimal.",
        ),
    }


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Linear programming and the simplex method

    A bakery has limited flour, oven time and boxes. How many loaves and cakes earn the most?
    Turn the story into a **linear program** (LP), then build the C++ solver that answers it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Story<br/>to LP"] -->|"write it for<br/>a machine"| B["2. LP to<br/>table"]
        B -->|"each table<br/>is one corner"| C["3. Walk the<br/>corners"]
        C -->|"ask what<br/>it assumes"| D["4. When it<br/>breaks"]
        D -->|"turn answers<br/>into functions"| E["5. C++<br/>solver"]
        E -->|"stop writing what<br/>nobody reads"| F["6. Revised<br/>method"]
    """)
    return


@app.cell(hide_code=True)
def _():
    half_b = mo.ui.slider(0, 12, 1, value=6, label="limit", show_value=True)
    half_sense = mo.ui.radio(["≤", "≥"], value="≤", inline=True, label="x + y")
    return half_b, half_sense


@app.cell(hide_code=True)
def _(half_b, half_sense):
    _keep = [
        (x, y, (x + y <= half_b.value) if half_sense.value == "≤" else (x + y >= half_b.value))
        for x in range(9)
        for y in range(7)
    ]
    _dots = (
        alt.Chart(pd.DataFrame(_keep, columns=["x", "y", "allowed"]))
        .mark_circle(size=110, opacity=1)
        .encode(
            x="x:Q",
            y="y:Q",
            color=alt.Color(
                "allowed:N", scale=alt.Scale(domain=[True, False], range=[BLUE, "#c9ced6"])
            ),
            tooltip=["x", "y", "allowed"],
        )
        .properties(width=340, height=210)
    )
    mo.accordion(
        {
            "Optional refresher: a rule cuts the plane in two": mo.vstack(
                [
                    mo.md("Every point is a pair $(x, y)$. A rule keeps the points on one side."),
                    mo.hstack([half_sense, half_b], justify="start"),
                    _dots,
                ]
            ),
            "Optional refresher: where two lines cross": mo.md(r"""
            $2x + y = 16$ and $x + 2y = 14$. Swap in $y = 16 - 2x$ from the first:

            $x + 2(16 - 2x) = 14 \;\Rightarrow\; 32 - 3x = 14 \;\Rightarrow\; x = 6,\; y = 4$

            Adding a multiple of one equation to another never changes the crossing point.
            """),
            "Optional refresher: a table times a column": mo.md(r"""
            Go along each line of the table, multiply it with the column number by number, and add:

            $$\begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix} \begin{pmatrix} 6 \\ 4 \end{pmatrix}
            = \begin{pmatrix} 2 \cdot 6 + 1 \cdot 4 \\ 1 \cdot 6 + 2 \cdot 4 \end{pmatrix}
            = \begin{pmatrix} 16 \\ 14 \end{pmatrix}$$

            Each line of the first table is a **recipe** for mixing the lines of the second. The table with 1s on the
            diagonal and 0s elsewhere changes nothing; the one that undoes $B$ is its **inverse**, $B^{-1}$. *(Section 6)*
            """),
            "Optional refresher: the C++ used here": mo.md("""
            | C++ | Meaning |
            | :--- | :--- |
            | `std::vector<double> a` | a list of numbers that can grow |
            | `struct Rule { ... };` | several values kept together under one name |
            | `enum class Sense { ... }` | a value that is one of a few names |
            | `Table& T` | the function changes the caller's `T`, not a copy |
            | `const LP& lp` | the function may read the caller's `lp`, not change it |
            | `T.t[i].back()` | the last number of line `i` |
            """),
        }
    )
    return


@app.function(hide_code=True)
def lp_of(c, rules, maximize=True, free=(), names=("x", "y", "z", "w")):
    """Describe a linear program; each rule is (name, numbers, sense, amount)."""
    n = len(c)
    return {
        "maximize": maximize,
        "c": list(c),
        "rules": [tuple(rule) for rule in rules],
        "free": [j in free for j in range(n)],
        "names": list(names[:n]),
    }


@app.function(hide_code=True)
def standardize(lp, num=Fraction, skip=""):
    """Turn a linear program into columns, lines and a starting basis."""
    cols, starts = [], []
    for name, free in zip(lp["names"], lp["free"], strict=True):
        starts.append(len(cols))
        cols += [(f"{name}⁺", "x"), (f"{name}⁻", "x")] if free else [(name, "x")]
    n = len(cols)
    uneven = [i for i, rule in enumerate(lp["rules"]) if rule[2] != "="]
    cols += [(f"s{i + 1}", "slack") for i in uneven]
    real, basis, lines, hired = len(cols), [], [], []
    for i, (_, numbers, sense, amount) in enumerate(lp["rules"]):
        sign = -1 if amount < 0 and skip != "flip" else 1
        line = [num(0)] * real
        for j, a in enumerate(numbers):
            line[starts[j]] = sign * num(a)
            if lp["free"][j]:
                line[starts[j] + 1] = -sign * num(a)
        owner = None
        if sense != "=":
            k = n + uneven.index(i)
            line[k] = num(sign if sense == "≤" else -sign)
            owner = k if line[k] > 0 else None
        if owner is None:
            owner = real + len(hired)
            hired.append(i)
        basis.append(owner)
        lines.append((line, sign * num(amount)))
    cols += [(f"h{i + 1}", "helper") for i in hired]
    table = [
        line + [num(int(real + k == own)) for k in range(len(hired))] + [amount]
        for (line, amount), own in zip(lines, basis, strict=True)
    ]
    return {"cols": cols, "real": real, "starts": starts, "basis": basis, "t": table}


@app.function(hide_code=True)
def pivot(table, basis, row, col):
    """Make `col` answer for `row`: scale that line, then clear the column elsewhere."""
    p = table[row][col]
    table[row] = [v / p for v in table[row]]
    for i, line in enumerate(table):
        if i != row and line[col] != 0:
            f = line[col]
            table[i] = [v - f * w for v, w in zip(line, table[row], strict=True)]
    basis[row] = col


@app.function(hide_code=True)
def simplex(lp, skip="", num=Fraction, eps=0, max_steps=60):
    """Mirror simplex.cpp and record every call. `skip` removes one part of it."""
    T = standardize(lp, num, skip)
    cols, real, basis, t = T["cols"], T["real"], T["basis"], T["t"]
    names = [name for name, _ in cols]
    events, phase = [], 1

    def log(part, note, col=None, row=None):
        events.append(
            {
                "part": part, "note": note, "col": col, "row": row, "phase": phase,
                "cols": cols, "basis": list(basis), "t": [list(line) for line in t],
            }
        )  # fmt: skip

    def done(status, value=None, x=None):
        return {"status": status, "value": value, "x": x, "events": events, "lp": lp}

    def set_goal(goal):
        goal = goal + [num(0)]
        for line, b in zip(t[: len(basis)], basis, strict=True):
            f = goal[b]
            goal = [g - f * v for g, v in zip(goal, line, strict=True)]
        del t[len(basis) :]
        t.append(goal)

    def run():
        stuck = False
        for _ in range(max_steps):
            gain = t[-1]
            helps = [j for j in range(real) if gain[j] > eps]
            if not helps:
                log("choose_column", "No column has a positive gain: this corner is the best.")
                return "optimal"
            col = helps[0] if stuck and skip != "stuck" else max(helps, key=lambda j: gain[j])
            why = "First column that helps (stuck)" if stuck else "Largest gain"
            log("choose_column", f"{why}: {names[col]}.", col)
            row, least = None, None
            for i, b in enumerate(basis):
                if t[i][col] <= eps:
                    continue
                ratio = t[i][-1] / t[i][col]
                tie = row is not None and abs(ratio - least) <= eps
                if (
                    row is None
                    or (not tie and ratio < least and skip != "ratio")
                    or (tie and b < basis[row])
                ):
                    row, least = i, ratio
            if row is None:
                log("choose_row", f"No rule ever stops {names[col]}: endless.", col)
                return "unbounded"
            log("choose_row", f"{names[basis[row]]} runs out first, at {show(least)}.", col, row)
            stuck = t[row][-1] <= eps
            out = names[basis[row]]
            pivot(t, basis, row, col)
            log("pivot", f"{names[col]} takes over the line of {out}.", col, row)
        return "step limit"

    log("standardize", "Every rule is now an equation with something to start from.")
    if skip != "helpers":
        set_goal([num(0)] * real + [num(-1)] * (len(cols) - real))
        start = t[-1][-1]
        log("set_goal", f"First goal: remove the helpers. Total: {show(start)}.")
        if run() == "step limit":
            return done("step limit")
        left = t[-1][-1]
        possible = left <= eps * (1 + start)
        log(
            "find_first_corner",
            "Helpers are at 0: this is a real corner."
            if possible
            else f"Helpers still total {show(left)}: impossible.",
        )
        if not possible:
            return done("infeasible")
    if skip != "dismiss":
        for i in reversed(range(len(basis))):
            if basis[i] < real:
                continue
            col = next((j for j in range(real) if abs(t[i][j]) > eps), None)
            if col is None:
                del t[i], basis[i]
            else:
                pivot(t, basis, i, col)
        log("dismiss_helpers", "No helper is left in charge of a line.")
    phase = 2
    sign = 1 if lp["maximize"] else -1
    goal = [num(0)] * len(cols)
    for j, c in enumerate(lp["c"]):
        goal[T["starts"][j]] = sign * num(c)
        if lp["free"][j]:
            goal[T["starts"][j] + 1] = -sign * num(c)
    set_goal(goal)
    log("set_goal", "Second goal: the real one.")
    status = run()
    if status != "optimal":
        return done(status)
    column = [num(0)] * len(cols)
    for i, b in enumerate(basis):
        column[b] = t[i][-1]
    x = [
        column[k] - (column[k + 1] if free else 0)
        for k, free in zip(T["starts"], lp["free"], strict=True)
    ]
    value = sum(num(c) * v for c, v in zip(lp["c"], x, strict=True))
    log("read_answer", ", ".join(f"{n} = {show(v)}" for n, v in zip(lp["names"], x, strict=True)))
    fine = obeys(lp, x)
    log("obeys_rules", "The original rules all hold." if fine else "A rule is broken!")
    return done("optimal" if fine else "inaccurate", value, x)


@app.function(hide_code=True)
def obeys(lp, x):
    """Check an answer against the original rules, allowing for rounding."""
    if any(v < -1e-6 and not free for v, free in zip(x, lp["free"], strict=True)):
        return False
    for _, numbers, sense, amount in lp["rules"]:
        parts = [a * v for a, v in zip(numbers, x, strict=True)]
        over, slop = sum(parts) - amount, 1e-6 * (1 + abs(amount) + sum(map(abs, parts)))
        if (sense != "≥" and over > slop) or (sense != "≤" and over < -slop):
            return False
    return True


@app.function(hide_code=True)
def show(v):
    """Write a number the short way: 5/3 for fractions, 0.3 for decimals."""
    return str(v).replace("-", "−") if isinstance(v, Fraction) else f"{v:.4g}".replace("-", "−")


@app.class_definition(hide_code=True)
class Bakery(anywidget.AnyWidget):
    """The story as rules to switch on, limits to drag, and a plan to drag."""

    _esm = (
        PLANE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "lp";
      const svg = make("svg", { viewBox: `0 0 ${W} ${H}`, class: "lp-story" });
      const back = make("g"), grips = make("g");
      const dot = make("circle", { r: 10, class: "dot", tabindex: 0, role: "slider",
        "aria-label": "plan: loaves and cakes" });
      svg.append(back, grips, dot);
      const side = document.createElement("div"); side.className = "side";
      root.append(svg, side); el.append(root);
      const term = (a, v) => a === 1 ? v : `${a}${v}`;
      const algebra = r => [r.a[0] && term(r.a[0], "x"), r.a[1] && term(r.a[1], "y")]
        .filter(Boolean).join(" + ") + ` ${r.sense} ${r.b}`;
      const change = (i, patch) => {
        model.set("rules", model.get("rules").map((r, k) => k === i ? { ...r, ...patch } : r));
        model.save_changes();
      };
      const place = r => {  // where the handle of a rule sits
        if (r.grab === "x") return [r.b / r.a[0], 0];
        if (r.grab === "y") return [0, r.b / r.a[1]];
        return [XM - 2.5, r.b / r.a[1]];
      };
      const draw = () => {
        const all = model.get("rules"), on = all.filter(r => r.on), plan = model.get("plan");
        const profit = model.get("profit"), broken = on.some(r => over(r, ...plan) > 1e-9);
        drawPlane(back, on, plan, profit);
        dot.setAttribute("cx", px(plan[0])); dot.setAttribute("cy", py(plan[1]));
        dot.setAttribute("class", broken ? "dot bad" : "dot");
        dot.setAttribute("aria-valuetext", `${plan[0]} loaves, ${plan[1]} cakes`);
        const focus = grips.contains(document.activeElement) || grips.getRootNode().activeElement;
        const held = focus && focus.dataset ? focus.dataset.i : undefined;
        grips.replaceChildren();
        all.forEach((r, i) => {
          if (!r.on) return;
          const [x, y] = place(r);
          const grip = make("rect", { x: px(x) - 7, y: py(y) - 7, width: 14, height: 14, rx: 3,
            class: "grip", tabindex: 0, role: "slider", "data-i": i,
            "aria-label": `${r.name} limit`, "aria-valuenow": r.b });
          grips.append(grip);
          if (held === String(i)) grip.focus();
        });
        side.replaceChildren();
        const money = document.createElement("div"); money.className = "money";
        money.innerHTML = `<b>${plan[0]}</b> loaves, <b>${plan[1]}</b> cakes: profit ` +
          `${profit[0]}x + ${profit[1]}y = <b>${+(profit[0] * plan[0] + profit[1] * plan[1]).toFixed(1)}</b>` +
          (broken ? ` <span class="no">not allowed</span>` : "");
        side.append(money);
        all.forEach((r, i) => {
          const row = document.createElement("label"); row.className = r.on ? "row" : "row off";
          const box = document.createElement("input"); box.type = "checkbox"; box.checked = r.on;
          box.addEventListener("change", () => change(i, { on: box.checked }));
          const used = r.a[0] * plan[0] + r.a[1] * plan[1], gap = +(-over(r, ...plan)).toFixed(1);
          const text = document.createElement("div");
          const full = Math.max(used, r.b, 1e-9);
          text.innerHTML = `<div>${r.story.replace("{b}", `<b>${r.b}</b>`)}</div>` +
            `<code>${algebra(r)}</code> <span class="${gap < 0 && r.on ? "no" : "left"}">` +
            `${gap < 0 ? `broken by ${-gap}` : `${gap} ${r.sense === "≥" ? "to spare" : "left"}`}</span>` +
            `<div class="bar"><i style="width:${100 * used / full}%"></i>` +
            `<u style="left:${Math.min(100 * r.b / full, 99)}%"></u></div>`;
          row.append(box, text); side.append(row);
        });
      };
      const at = e => {
        const b = svg.getBoundingClientRect();
        return [((e.clientX - b.left) / b.width * W - L) / U,
          YM - ((e.clientY - b.top) / b.height * H - T) / U];
      };
      const move = (x, y) => {
        const snap = (v, m) => clamp(Math.round(v * 2) / 2, 0, m);
        model.set("plan", [snap(x, XM), snap(y, YM)]); model.save_changes();
      };
      const limit = (i, b) => {
        const r = model.get("rules")[i];
        change(i, { b: clamp(Math.round(b), 0, r.max) });
      };
      let held = null;
      const down = e => {
        const grip = e.target.closest(".grip");
        held = grip ? +grip.dataset.i : "plan";
        svg.setPointerCapture(e.pointerId); drag(e);
      };
      const drag = e => {
        if (held === null) return;
        const [x, y] = at(e);
        if (held === "plan") return move(x, y);
        const r = model.get("rules")[held];
        limit(held, r.grab === "x" ? x * r.a[0] : y * r.a[1]);
      };
      const up = () => { held = null; };
      const key = e => {
        const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowDown: [0, -1], ArrowUp: [0, 1] }[e.key];
        if (!d) return;
        e.preventDefault();
        const i = e.target.dataset.i;
        if (i !== undefined) return limit(+i, model.get("rules")[+i].b + d[0] + d[1]);
        const [x, y] = model.get("plan"); move(x + d[0] / 2, y + d[1] / 2);
      };
      svg.addEventListener("pointerdown", down); svg.addEventListener("pointermove", drag);
      svg.addEventListener("pointerup", up); svg.addEventListener("pointercancel", up);
      svg.addEventListener("keydown", key);
      const names = ["change:rules", "change:plan"];
      names.forEach(n => model.on(n, draw)); draw();
      return () => names.forEach(n => model.off(n, draw));
    }
    export default { render };
    """
    )
    _css = (
        PLANE_CSS
        + """
    .lp .side { flex: 1 1 230px; display: flex; flex-direction: column; gap: 9px; }
    .lp .money { min-height: 42px; }
    .lp .row { display: flex; gap: 8px; align-items: flex-start; cursor: pointer; }
    .lp .row > div { flex: 1; }
    .lp .row.off { opacity: .5; }
    .lp .row input { margin-top: 3px; accent-color: #257de0; }
    .lp code { font-size: 13px; }
    .lp .left { color: #0f9d76; font-weight: 600; margin-left: 6px; }
    .lp .no { color: #e5383b; font-weight: 600; margin-left: 6px; }
    .lp .bar { position: relative; height: 6px; margin-top: 3px; background: #8a8f9833; }
    .lp .bar i { position: absolute; inset: 0 auto 0 0; background: #257de0; }
    .lp .bar u { position: absolute; top: -3px; bottom: -3px; width: 2px;
      background: light-dark(#1f2328, #e6e6e6); }
    .lp-story .dot { cursor: grab; }
    .lp .grip { fill: light-dark(#fff, #181c1a); stroke: #8a8f98; stroke-width: 2.5; cursor: move; }
    .lp .grip:focus, .lp .dot:focus { outline: 2px solid #8b5cf6; outline-offset: 2px; }
    """
    )
    rules = traitlets.List().tag(sync=True)
    plan = traitlets.List([3, 3]).tag(sync=True)
    profit = traitlets.List([3, 4]).tag(sync=True)


@app.class_definition(hide_code=True)
class Board(anywidget.AnyWidget):
    """The simplex table, pivoted by hand, next to the corner it describes."""

    _esm = (
        PLANE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "lp";
      const svg = make("svg", { viewBox: `0 0 ${W} ${H}`, class: "lp-walk" });
      const back = make("g"), trail = make("polyline", { class: "trail" });
      const dot = make("circle", { r: 10, class: "dot" });
      svg.append(back, trail, dot);
      const side = document.createElement("div"); side.className = "side";
      root.append(svg, side); el.append(root);
      const send = (picked, pivots) => {
        model.set("picked", picked); model.set("pivots", pivots); model.save_changes();
      };
      const button = (text, act, off, cls = "") => {
        const b = document.createElement("button");
        b.textContent = text; b.disabled = off; b.className = cls;
        b.addEventListener("click", act); return b;
      };
      const draw = () => {
        const v = model.get("view"), done = model.get("pivots");
        if (!v.cols) return;
        drawPlane(back, model.get("rules"), v.plan, model.get("profit"));
        dot.style.transform = `translate(${px(clamp(v.plan[0], -.8, XM))}px, ${py(clamp(v.plan[1], -.8, YM))}px)`;
        dot.setAttribute("class", v.broken ? "dot bad" : "dot");
        trail.setAttribute("points", v.trail.map(p => `${px(p[0])},${py(p[1])}`).join(" "));
        side.replaceChildren();
        const table = document.createElement("table");
        const row = (cells, cls = "") => {
          const tr = document.createElement("tr"); tr.className = cls;
          cells.forEach(c => {
            const td = document.createElement("td");
            if (c instanceof Node) td.append(c);
            else if (c && c.text !== undefined) { td.textContent = c.text; td.className = c.cls || ""; }
            else td.textContent = c;
            tr.append(td);
          });
          table.append(tr);
        };
        row(["", ...v.cols.map((c, j) => ({ text: c, cls: "h " + v.kinds[j] })), "amount",
          v.picked >= 0 ? "runs out at" : ""], "names");
        v.rows.forEach((r, i) => row([{ text: v.owners[i], cls: "h " + v.kinds[v.cols.indexOf(v.owners[i])] },
          ...r.map((c, j) => ({ text: c, cls: j === v.picked ? "pick" : "" })),
          { text: v.amounts[i], cls: v.bad[i] ? "no" : "" },
          v.picked < 0 ? "" : v.ratios[i] === "" ? "never"
            : button(v.ratios[i], () => send(-1, [...done, [i, v.picked]]), false, "ratio")]));
        row(["gain", ...v.gain.map((g, j) => v.helps[j] || v.hurts[j]
          ? button(g, () => send(j === v.picked ? -1 : j, done), false,
              (v.helps[j] ? "up" : "down") + (j === v.picked ? " chosen" : ""))
          : g), "", ""], "gain");
        const say = document.createElement("div"); say.className = "say"; say.textContent = v.say;
        const tools = document.createElement("div"); tools.className = "tools";
        tools.append(button("Undo", () => send(-1, done.slice(0, -1)), !done.length),
          button("Restart", () => send(-1, []), !done.length));
        const money = document.createElement("div");
        money.innerHTML = `profit <b>${v.profit}</b>`;
        side.append(table, money, say, tools);
      };
      model.on("change:view", draw); draw();
      return () => model.off("change:view", draw);
    }
    export default { render };
    """
    )
    _css = (
        PLANE_CSS
        + """
    .lp-walk .dot { transition: transform .6s ease; }
    .lp .trail { fill: none; stroke: #257de0; stroke-width: 4; stroke-opacity: .55; }
    .lp .side { flex: 1 1 300px; display: flex; flex-direction: column; gap: 12px; }
    .lp table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
    .lp td { padding: 5px 7px; text-align: center; min-width: 26px; }
    .lp td:nth-last-child(2) { border-left: 1px solid #8a8f98; font-weight: 600; }
    .lp td.h { font-weight: 700; }
    .lp td.x { color: #257de0; }
    .lp td.slack { color: #0f9d76; }
    .lp td.pick { background: #8b5cf62e; }
    .lp td.no { color: #e5383b; }
    .lp tr.gain td { border-top: 1px solid #8a8f98; }
    .lp tr.names td { font-size: 13px; }
    .lp button.up { border-color: #257de0; color: #257de0; font-weight: 700; }
    .lp button.chosen, .lp button.ratio { border-color: #8b5cf6; color: #8b5cf6; font-weight: 700; }
    .lp .say { min-height: 60px; }
    .lp .tools { display: flex; gap: 8px; }
    """
    )
    rules = traitlets.List().tag(sync=True)
    profit = traitlets.List([3, 4]).tag(sync=True)
    picked = traitlets.Int(-1).tag(sync=True)
    pivots = traitlets.List().tag(sync=True)
    view = traitlets.Dict().tag(sync=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._show()

    @traitlets.observe("picked", "pivots")
    def _changed(self, _):
        self._show()

    def _show(self):
        if self.rules:
            self.view = board_view(self.rules, self.profit, self.pivots, self.picked)


@app.function(hide_code=True)
def board_view(rules, profit, pivots, picked):
    """Replay the reader's pivots and describe the table they lead to."""
    T = standardize(lp_of(profit, [(r["name"], r["a"], r["sense"], r["b"]) for r in rules]))
    names = [name for name, _ in T["cols"]]
    t, basis = T["t"], T["basis"]
    t.append([Fraction(c) for c in profit] + [Fraction(0)] * (len(names) - len(profit) + 1))

    def corner():
        value = {names[b]: t[i][-1] for i, b in enumerate(basis)}
        return [float(value.get("x", 0)), float(value.get("y", 0))]

    trail = [corner()]
    for row, col in pivots:
        pivot(t, basis, row, col)
        trail.append(corner())
    gain, amounts = t[-1][:-1], [line[-1] for line in t[:-1]]
    bad = [a < 0 for a in amounts]
    picked = picked if 0 <= picked < len(names) and gain[picked] != 0 else -1
    if any(bad):
        i = bad.index(True)
        say = (
            f"{names[basis[i]]} = {show(amounts[i])}: a rule is broken. You walked past the "
            "smallest number, which was the first rule to run out. Undo."
        )
    elif picked >= 0:
        say = f"Raise {names[picked]}. Each line shows when it runs out: click where to stop."
    elif not any(g > 0 for g in gain):
        say = "No positive gain left: this is the best plan."
    else:
        say = "Click a positive number in the gain line: which amount should grow?"
    return {
        "cols": names,
        "kinds": [kind for _, kind in T["cols"]],
        "owners": [names[b] for b in basis],
        "rows": [[show(v) for v in line[:-1]] for line in t[:-1]],
        "gain": [show(g) for g in gain],
        "helps": [g > 0 for g in gain],
        "hurts": [g < 0 for g in gain],
        "amounts": [show(a) for a in amounts],
        "bad": bad,
        "ratios": [
            show(line[-1] / line[picked]) if picked >= 0 and line[picked] > 0 else ""
            for line in t[:-1]
        ],
        "picked": picked,
        "plan": trail[-1],
        "trail": trail,
        "broken": any(bad),
        "profit": show(-t[-1][-1]),
        "say": say,
    }


@app.function(hide_code=True)
def story(**changes):
    """The bakery's rules; `changes` maps a rule's name to fields to replace."""
    rules = [
        {"name": "flour", "story": "A loaf needs 2 kg of flour, a cake 1 kg. There are {b} kg.",
             "a": [2, 1], "sense": "≤", "b": 16, "grab": "x", "max": 24},
        {"name": "oven", "story": "A loaf bakes for 1 hour, a cake for 2. There are {b} hours.",
             "a": [1, 2], "sense": "≤", "b": 14, "grab": "y", "max": 19},
        {"name": "boxes", "story": "Each cake needs a box. There are {b}.",
             "a": [0, 1], "sense": "≤", "b": 6, "grab": "edge", "max": 9},
        {"name": "order", "story": "A customer has ordered at least {b} items.",
             "a": [1, 1], "sense": "≥", "b": 3, "grab": "x", "max": 12},
    ]  # fmt: skip
    return [{"on": True} | rule | changes.get(rule["name"], {}) for rule in rules]


@app.function(hide_code=True)
def lp_from(rules, profit=(3, 4)):
    """The linear program behind the rules that are switched on."""
    return lp_of(profit, [(r["name"], r["a"], r["sense"], r["b"]) for r in rules if r["on"]])


@app.function(hide_code=True)
def draw_table(cols, lines, owners=None, foot=None, col=None, row=None, senses=None):
    """Draw a simplex table; the pivot's column and line are shaded."""
    tint = {"x": BLUE, "slack": GREEN, "helper": ORANGE}
    kinds = dict(cols)

    def cell(text, style=""):
        return (
            f'<td style="padding:4px 9px;text-align:center;{style}">{html.escape(str(text))}</td>'
        )

    def head(name):
        return cell(name, f"font-weight:700;color:{tint.get(kinds.get(name), 'inherit')}")

    out = "<tr><td></td>" + "".join(head(name) for name, _ in cols)
    out += (cell("") if senses else "") + cell("amount", "font-size:13px") + "</tr>"
    for i, line in enumerate(lines):
        out += "<tr>" + (head(owners[i]) if owners else cell(""))
        for j, v in enumerate(line[:-1]):
            shade = "66" if (i, j) == (row, col) else "24" if i == row or j == col else ""
            quiet = "opacity:.4;" if v == 0 else ""
            out += cell(show(v), quiet + (f"background:{VIOLET}{shade}" if shade else ""))
        out += cell(senses[i], "font-weight:700") if senses else ""
        end = "" if line[-1] is None else show(line[-1])
        out += cell(end, f"font-weight:600;border-left:1px solid {GREY}") + "</tr>"
    if foot:
        name, line, end = foot
        rule = f"border-top:1px solid {GREY};"
        out += "<tr>" + cell(name, rule + "font-size:13px")
        for j, v in enumerate(line):
            shade = f"background:{VIOLET}24" if j == col else ""
            out += cell(show(v), rule + ("opacity:.4;" if v == 0 else "") + shade)
        out += cell("", rule) if senses else ""
        out += cell(end, rule + f"border-left:1px solid {GREY};font-weight:600") + "</tr>"
    return mo.Html(
        '<div style="overflow-x:auto"><table style="border-collapse:collapse;'
        f'font-variant-numeric:tabular-nums;margin:4px 0">{out}</table></div>'
    )


@app.function(hide_code=True)
def cpp_input(lp):
    """Write a linear program as the C++ value that solve() takes."""
    word = {"≤": "LessEqual", "≥": "GreaterEqual", "=": "Equal"}
    rules = [
        f"        {{{{{', '.join(map(str, a))}}}, Sense::{word[sense]}, {b}}},  // {name}"
        for name, a, sense, b in lp["rules"]
    ]
    lines = [
        "const LP problem{",
        f"    .maximize = {str(lp['maximize']).lower()},",
        f"    .c = {{{', '.join(map(str, lp['c']))}}},",
        "    .rules = {",
        *rules,
        "    },",
    ]
    if any(lp["free"]):
        lines.append(f"    .is_free = {{{', '.join(str(f).lower() for f in lp['free'])}}},")
    return "\n".join([*lines, "};"])


@app.function(hide_code=True)
def cpp_part(code, *names):
    """Whole functions of a C++ file, found by a piece of their first line, with their comments."""
    lines, parts = code.split("\n"), []
    for name in names:
        at = next(i for i, line in enumerate(lines) if name in line)
        indent = lines[at][: len(lines[at]) - len(lines[at].lstrip())]
        stop = next(i for i in range(at, len(lines)) if lines[i] in (indent + "}", indent + "};"))
        while lines[at - 1].strip().startswith("//"):
            at -= 1
        parts.append(dedent("\n".join(lines[at : stop + 1])))
    return "```cpp\n" + "\n\n".join(parts) + "\n```"


@app.function(hide_code=True)
def revised_view(rules, profit, chosen, picked, priced):
    """The bakery through the revised method: a recipe, amounts, and only what is asked for."""
    m, n = len(rules), len(profit)
    names = ["x", "y"][:n] + [f"s{i + 1}" for i in range(m)]
    columns = [[Fraction(r["a"][j]) for r in rules] for j in range(n)]
    columns += [[Fraction(int(i == k)) for i in range(m)] for k in range(m)]
    money = [Fraction(p) for p in profit] + [Fraction(0)] * m
    recipe = [[Fraction(int(i == k)) for k in range(m)] for i in range(m)]
    amounts, owners, trail = [Fraction(r["b"]) for r in rules], list(range(n, n + m)), []

    def seen(col):
        return [sum(a * b for a, b in zip(line, columns[col], strict=True)) for line in recipe]

    def plan():
        return [
            float(sum(a for a, o in zip(amounts, owners, strict=True) if o == j)) for j in range(n)
        ]

    def first_out(d):
        return min(
            (a / v, o, i)
            for i, (a, v, o) in enumerate(zip(amounts, d, owners, strict=True))
            if v > 0
        )

    trail.append(plan())
    for col in chosen:
        d = seen(col)
        _, _, row = first_out(d)
        top = [v / d[row] for v in recipe[row]]
        recipe = [
            top if i == row else [v - d[i] * w for v, w in zip(line, top, strict=True)]
            for i, line in enumerate(recipe)
        ]
        step = amounts[row] / d[row]
        amounts = [step if i == row else a - d[i] * step for i, a in enumerate(amounts)]
        owners[row] = col
        trail.append(plan())
    prices = [
        sum(money[o] * line[k] for o, line in zip(owners, recipe, strict=True)) for k in range(m)
    ]
    costs = [sum(p * a for p, a in zip(prices, column, strict=True)) for column in columns]
    gains = [c - v for c, v in zip(money, costs, strict=True)]
    d = seen(picked) if picked >= 0 else None
    out = first_out(d)[2] if d else -1
    best = priced and all(g <= 0 for g in gains)
    if d:
        say = f"One more {names[picked]} changes the owners like this. {names[owners[out]]} runs out first, so {names[picked]} takes over its line."
    elif best:
        say = "No gain is positive: this is the best plan. We never wrote down the full table."
    elif priced:
        say = "Gain = profit minus the cost of what it uses, at these prices. Click a positive gain to build that column, and no other."
        if any(p < 0 for p in prices):
            say += " A price below 0 means that leaving some of it unused would earn more."
    else:
        say = "We only keep the recipe and the amounts. Ask what the ingredients are worth at this corner."
    return {
        "names": names, "kinds": ["x"] * n + ["slack"] * m, "rules": [r["name"] for r in rules],
        "columns": [[show(v) for v in c] for c in columns], "money": [show(v) for v in money],
        "recipe": [[show(v) for v in line] for line in recipe], "amounts": [show(a) for a in amounts],
        "owners": owners, "prices": [show(p) for p in prices], "costs": [show(c) for c in costs],
        "gains": [show(g) for g in gains], "helps": [g > 0 for g in gains], "priced": priced, "best": best,
        "d": [show(v) for v in d] if d else [], "picked": picked, "out": out,
        "ratios": [show(a / v) if v > 0 else "never" for a, v in zip(amounts, d, strict=True)] if d else [],
        "plan": trail[-1], "trail": trail, "say": say,
        "profit": show(sum(money[o] * a for o, a in zip(owners, amounts, strict=True))),
    }  # fmt: skip


@app.class_definition(hide_code=True)
class RevisedBoard(anywidget.AnyWidget):
    """Pivot with the recipe alone: ask for prices, pick a gain, build one column."""

    _esm = (
        PLANE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "lp";
      const svg = make("svg", { viewBox: `0 0 ${W} ${H}`, class: "lp-rev" });
      const back = make("g"), trail = make("polyline", { class: "trail" }), dot = make("circle", { r: 10, class: "dot" });
      svg.append(back, trail, dot);
      const side = document.createElement("div"); side.className = "side"; root.append(svg, side); el.append(root);
      const send = changes => { for (const [k, v] of Object.entries(changes)) model.set(k, v); model.save_changes(); };
      const button = (text, act, off = false, cls = "") => { const b = document.createElement("button"); b.textContent = text; b.disabled = off; b.className = cls; b.addEventListener("click", act); return b; };
      const tableOf = rows => { const t = document.createElement("table"); rows.forEach(({ cells, cls = "" }) => { const tr = document.createElement("tr"); tr.className = cls; cells.forEach(c => { const td = document.createElement("td"); if (c instanceof Node) td.append(c); else if (c && c.text !== undefined) { td.textContent = c.text; td.className = c.cls || ""; } else td.textContent = c; tr.append(td); }); t.append(tr); }); return t; };
      const title = (text, note) => { const d = document.createElement("div"); d.className = "title"; const b = document.createElement("b"); b.textContent = text; d.append(b, " " + note); return d; };
      const draw = () => {
        const v = model.get("view"); if (!v.names) return;
        drawPlane(back, model.get("rules"), v.plan, model.get("profit")); dot.style.transform = `translate(${px(v.plan[0])}px, ${py(v.plan[1])}px)`; trail.setAttribute("points", v.trail.map(p => `${px(p[0])},${py(p[1])}`).join(" "));
        const chosen = model.get("chosen"), p = v.picked >= 0, name = j => ({ text: v.names[j], cls: "h " + v.kinds[j] }), old = (c, j) => ({ text: c, cls: "old" + (j === v.picked ? " pick" : "") });
        const kept = [{ cls: "names", cells: ["owner", ...v.rules, "amount", ...(p ? [name(v.picked), "runs out at"] : [])] },
          ...v.recipe.map((r, i) => ({ cells: [name(v.owners[i]), ...r.map(c => ({ text: c, cls: "recipe" })), { text: v.amounts[i], cls: "end" }, ...(p ? [{ text: v.d[i], cls: "pick" }, { text: v.ratios[i], cls: i === v.out ? "pick strong" : "" }] : [])] }))];
        if (v.priced) kept.push({ cls: "gain", cells: ["price", ...v.prices.map(c => ({ text: c, cls: "strong" })), "", ...(p ? ["", ""] : [])] });
        const from = [{ cls: "names", cells: ["", ...v.names.map((_, j) => name(j))] }, ...v.rules.map((r, i) => ({ cells: [r, ...v.columns.map((c, j) => old(c[i], j))] })), { cls: "gain", cells: ["profit", ...v.money.map(old)] }];
        if (v.priced) from.push({ cells: ["cost", ...v.costs] }, { cls: "gain", cells: ["gain", ...v.gains.map((g, j) => v.owners.includes(j) ? { text: "owner", cls: "quiet" } : v.helps[j] ? button(g, () => send({ picked: j === v.picked ? -1 : j }), false, "up" + (j === v.picked ? " chosen" : "")) : g)] });
        const act = document.createElement("div"); act.className = "tools";
        act.append(p ? button(`Walk: ${v.names[v.picked]} in, ${v.names[v.owners[v.out]]} out`, () => send({ chosen: [...chosen, v.picked], picked: -1, priced: false }), false, "go") : button("Work out prices and gains", () => send({ priced: true }), v.priced, "go"),
          button("Restart", () => send({ chosen: [], picked: -1, priced: false }), !chosen.length && !v.priced));
        const say = document.createElement("div"); say.className = "say"; say.textContent = v.say; const money = document.createElement("div"); money.innerHTML = `profit <b>${v.profit}</b>`;
        side.replaceChildren(title("What we keep:", "the recipe, one column per rule"), tableOf(kept), title("The original numbers:", "read, never changed"), tableOf(from), money, say, act);
      };
      model.on("change:view", draw); draw(); return () => model.off("change:view", draw);
    }
    export default { render };
    """
    )
    _css = (
        PLANE_CSS
        + """
    .lp-rev .dot { transition: transform .6s ease; }
    .lp .trail { fill: none; stroke: #257de0; stroke-width: 4; stroke-opacity: .55; }
    .lp .side { flex: 1 1 300px; display: flex; flex-direction: column; gap: 8px; }
    .lp table { border-collapse: collapse; font-variant-numeric: tabular-nums; width: max-content; }
    .lp td { padding: 3px 8px; text-align: center; min-width: 28px; }
    .lp tr.names td { font-size: 13px; }
    .lp td.h { font-weight: 700; } .lp td.x { color: #257de0; } .lp td.slack { color: #0f9d76; }
    .lp td.recipe { background: #8a8f9822; } .lp td.end { border-left: 1px solid #8a8f98; font-weight: 600; }
    .lp td.old { opacity: .6; } .lp td.quiet { opacity: .45; font-size: 12px; } .lp td.strong { font-weight: 700; }
    .lp td.pick { background: #8b5cf62e; opacity: 1; }
    .lp tr.gain td { border-top: 1px solid #8a8f98; }
    .lp button.up { border-color: #257de0; color: #257de0; font-weight: 700; }
    .lp button.chosen, .lp button.go:enabled { border-color: #8b5cf6; color: #8b5cf6; font-weight: 700; }
    .lp .say { min-height: 58px; } .lp .tools { display: flex; gap: 8px; } .lp .title { font-size: 13px; }
    """
    )
    rules = traitlets.List().tag(sync=True)
    profit = traitlets.List([3, 4]).tag(sync=True)
    chosen = traitlets.List().tag(sync=True)
    picked = traitlets.Int(-1).tag(sync=True)
    priced = traitlets.Bool(False).tag(sync=True)
    view = traitlets.Dict().tag(sync=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._show()

    @traitlets.observe("chosen", "picked", "priced")
    def _changed(self, _):
        self._show()

    def _show(self):
        # The three values arrive one by one, so skip moments when they don't fit together.
        if (
            self.rules
            and self.picked
            not in revised_view(self.rules, self.profit, self.chosen, -1, True)["owners"]
        ):
            self.view = revised_view(self.rules, self.profit, self.chosen, self.picked, self.priced)


@app.class_definition(hide_code=True)
class NewProduct(anywidget.AnyWidget):
    """Invent a product and see at once whether it is worth baking."""

    _esm = (
        PLANE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "lp"; const svg = make("svg", { viewBox: "0 0 620 212", class: "lp-new" }), art = make("g"); svg.append(art); svg.style.width = "620px"; root.append(svg); el.append(root);
      const prices = model.get("prices"), names = ["flour, kg", "oven, hours", "boxes"], X = 150, K = [52, 52, 52, 26], top = [4, 4, 4, 12];
      const grips = [0, 1, 2, 3].map(i => {
        const g = make("circle", { r: 9, cy: 26 + 32 * i, class: "dot", tabindex: 0, role: "slider", "aria-label": i < 3 ? names[i] : "profit", style: "cursor:ew-resize" + (i < 3 ? ";fill:#0f9d76" : "") });
        const get = () => model.get("recipe")[i], put = v => { const r = model.get("recipe").slice(); r[i] = clamp(Math.round(v * 2) / 2, 0, top[i]); if (r[i] !== get()) { model.set("recipe", r); model.save_changes(); draw(); } };
        const move = e => { const m = svg.getScreenCTM().inverse(); put((new DOMPoint(e.clientX, e.clientY).matrixTransform(m).x - X) / K[i]); };
        g.addEventListener("pointerdown", e => { e.preventDefault(); g.setPointerCapture(e.pointerId); g.onpointermove = move; }); g.addEventListener("pointerup", () => { g.onpointermove = null; });
        g.addEventListener("keydown", e => { const d = { ArrowRight: .5, ArrowUp: .5, ArrowLeft: -.5, ArrowDown: -.5 }[e.key]; if (d) { e.preventDefault(); put(get() + d); } }); svg.append(g); return g;
      });
      const draw = () => {
        const r = model.get("recipe"), out = [], cost = prices.map((p, i) => p * r[i]), total = cost.reduce((a, b) => a + b, 0), gain = r[3] - total;
        [...names, "profit"].forEach((n, i) => { const y = 26 + 32 * i; out.push(make("text", { x: X - 14, y: y + 4, "text-anchor": "end" }, n), make("line", { x1: X, x2: X + K[i] * top[i], y1: y, y2: y, stroke: "#8a8f98", "stroke-width": 2 }), make("text", { x: X + K[i] * top[i] + 18, y: y + 4 }, i < 3 ? `${r[i]} × ${prices[i].toFixed(2)} = ${cost[i].toFixed(2)}` : r[3].toFixed(2))); grips[i].setAttribute("cx", X + K[i] * r[i]); });
        let x = X; cost.forEach((c, i) => { out.push(make("rect", { x, y: 146, width: 26 * c, height: 16, fill: "#0f9d76", "fill-opacity": [.9, .6, .35][i] })); x += 26 * c; });
        out.push(make("rect", { x: X, y: 166, width: 26 * r[3], height: 16, fill: "#257de0" }), make("text", { x: X - 14, y: 159, "text-anchor": "end" }, "cost at our prices"), make("text", { x: X - 14, y: 179, "text-anchor": "end" }, "profit"));
        out.push(make("text", { x: X, y: 204, class: "name", style: `font-size:14px;fill:${gain > 1e-9 ? "#257de0" : "#e5383b"}` }, `gain = ${r[3].toFixed(2)} − ${total.toFixed(2)} = ${gain.toFixed(2).replace("-", "−")}: ${gain > 1e-9 ? "worth baking" : "not worth it"}`));
        art.replaceChildren(...out);
      };
      model.on("change:recipe", draw); draw(); return () => model.off("change:recipe", draw);
    }
    export default { render };
    """
    )
    _css = PLANE_CSS
    prices = traitlets.List([2 / 3, 5 / 3, 0.0]).tag(sync=True)
    recipe = traitlets.List([1.0, 1.0, 1.0, 3.5]).tag(sync=True)


@app.function(hide_code=True)
def fill_in(rules=24, products=48, uses=3):
    """Pivot a random sparse problem; after each pivot, note which numbers aren't zero."""
    rng, width = random.Random(7), products + rules
    table = [[0.0] * width + [float(rng.randint(500, 2000))] for _ in range(rules)]
    gain = [0.0] * (width + 1)
    for i in range(rules):
        table[i][products + i] = 1.0
    for j in range(products):
        for i in rng.sample(range(rules), uses):
            table[i][j] = float(rng.randint(1, 9))
            gain[j] += table[i][j]
        gain[j] *= rng.uniform(0.8, 1.3)
    table.append(gain)
    basis, steps = list(range(products, width)), 0
    frames = [([[v != 0 for v in line[:-1]] for line in table[:-1]], 0)]
    while max(table[-1][:-1]) > 1e-9:
        col = max(range(width), key=lambda j: table[-1][j])
        row = min(
            (i for i in range(rules) if table[i][col] > 1e-9),
            key=lambda i: (table[i][-1] / table[i][col], basis[i]),
        )
        steps += sum(abs(line[col]) > 1e-9 for line in table[:-1])
        pivot(table, basis, row, col)
        frames.append(([[abs(v) > 1e-9 for v in line[:-1]] for line in table[:-1]], steps))
    return frames


@app.function(hide_code=True)
def proof(steps, height=230):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.cell(hide_code=True)
def _():
    # Beale's example: simplex goes in circles on it unless something breaks the tie.
    BEALE = lp_of(
        [Fraction(3, 4), -20, Fraction(1, 2), -6],
        [
            ("a", [Fraction(1, 4), -8, -1, 9], "≤", 0),
            ("b", [Fraction(1, 2), -12, Fraction(-1, 2), 3], "≤", 0),
            ("c", [0, 0, 1, 0], "≤", 1),
        ],
    )
    # Small problems, each chosen to need one part of the solver: name, problem, right answer.
    TESTS = [
        ("The bakery", lp_from(story()), "optimal", 34),
        ("The bakery, 11 items ordered", lp_from(story(order={"b": 11})), "infeasible", None),
        ("Only the box rule", lp_from(story()[2:3]), "unbounded", None),
        (
            "Cheapest 3 items, written −x − y ≤ −3",
            lp_of([2, 3], [("order", [-1, -1], "≤", -3)], maximize=False),
            "optimal",
            6,
        ),
        ("Most y with −y ≥ 0", lp_of([0, 1], [("none", [0, -1], "≥", 0)]), "optimal", 0),
        ("Beale's circle", BEALE, "optimal", 1.25),
        (
            "Decimals: 0.1x + 0.1y = 0.2, 0.6y = 0.1",
            lp_of([4, 4], [("a", [0.1, 0.1], "=", 0.2), ("b", [0, 0.6], "=", 0.1)]),
            "optimal",
            8,
        ),
    ]
    return BEALE, TESTS


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. From story to linear program

    Name what you decide ($x$ loaves, $y$ cakes), then turn each sentence into one rule. **Drag the
    dot** to change the plan, drag a square to change a limit, and untick a sentence to drop it.
    """)
    return


@app.cell(hide_code=True)
def _():
    bakery = mo.ui.anywidget(Bakery(rules=story(), plan=[3, 3]))
    return (bakery,)


@app.cell(hide_code=True)
def _(bakery):
    _lp = lp_from(bakery.value["rules"])
    _answer = simplex(_lp)
    _x, _y = bakery.value["plan"]
    _now, _ok = 3 * _x + 4 * _y, obeys(_lp, [_x, _y])
    if _answer["status"] == "infeasible":
        _say, _kind = "The blue area is gone: **no plan** obeys every rule. See section 4.", "warn"
    elif _answer["status"] == "unbounded":
        _say, _kind = "The blue area never ends: profit has **no limit**. See section 4.", "warn"
    elif _ok and abs(_now - _answer["value"]) < 1e-9:
        _say, _kind = "**Best plan found.** Is it on a corner of the blue area?", "success"
    elif _ok:
        _say = "Allowed, but not the best. Push the dashed line (equal profit) up and to the right."
        _kind = "info"
    else:
        _say, _kind = "A red rule is broken. Move back into the blue area.", "info"
    mo.vstack([bakery, mo.callout(mo.md(_say), kind=_kind)])
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**The recipe for any story.** Every LP has these four parts."),
            mo.mermaid("""
            graph LR
                A["Decide<br/>x loaves, y cakes"] --> B["Goal<br/>maximize 3x + 4y"]
                B --> C["Rules<br/>2x + y ≤ 16, ..."]
                C --> D["Signs<br/>x ≥ 0, y ≥ 0"]
            """),
            mo.ui.anywidget(
                MatchingWidget(
                    question="Match each sentence to its rule (x loaves, y cakes)",
                    left=[
                        "At least twice as many loaves as cakes",
                        "Exactly 10 items",
                        "Cakes are at most half of all items",
                        "Use at least 5 kg of flour (2 per loaf, 1 per cake)",
                    ],
                    right=["2x + y ≥ 5", "y - x ≤ 0", "x + y = 10", "x - 2y ≥ 0"],
                    correct_matches={0: 3, 1: 2, 2: 1, 3: 0},
                )
            ),
            mo.md(
                '**Not linear:** $x \\cdot y$, $x^2$, "either A or B", or "whole cakes only". '
                "Those need other solvers."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Why is a best plan always on a corner?** Here $c \\cdot p$ is the profit of plan "
                "$p$. We assume that a best plan exists, and amounts can't be negative."
            ),
            proof(
                [
                    (r"p \text{ is best, but not on a corner}", "suppose this"),
                    (r"p + t\,d \quad\text{and}\quad p - t\,d", "so some direction d is open both ways"),
                    (r"c\cdot(p \pm t\,d) = c\cdot p \;\pm\; t\,(c\cdot d)", "profit is linear"),
                    (r"c\cdot d = 0", "otherwise one of the two ways beats the best plan"),
                    (r"c\cdot(p + t\,d) = c\cdot p", "so sliding along d costs nothing"),
                    (r"\text{slide until a new rule stops you}", "one must: amounts can't go below 0"),
                    (r"\text{repeat} \;\Rightarrow\; \text{a corner, equally good}", "each stop removes a direction"),
                ]
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. From linear program to table

    Section 1's rules come in many shapes. A solver wants just one: **equations, with nothing
    negative**. Move the stage slider and watch four small repairs.
    """)
    return


@app.cell(hide_code=True)
def _():
    stage = mo.ui.slider(0, 4, 1, value=0, label="stage", show_value=True)
    goal_kind = mo.ui.radio(["maximize", "minimize"], value="maximize", inline=True, label="goal")
    rule_sense = mo.ui.radio(["≤", "≥", "="], value="≥", inline=True, label="order rule: x + y")
    rule_amount = mo.ui.slider(-6, 12, 1, value=3, label="amount", show_value=True)
    free_y = mo.ui.switch(label="y may be negative")
    return free_y, goal_kind, rule_amount, rule_sense, stage


@app.cell(hide_code=True)
def _(free_y, goal_kind, rule_amount, rule_sense, stage):
    form_lp = lp_of(
        [3, 4],
        [
            ("flour", [2, 1], "≤", 16),
            ("oven", [1, 2], "≤", 14),
            ("order", [1, 1], rule_sense.value, rule_amount.value),
        ],
        maximize=goal_kind.value == "maximize",
        free=(1,) if free_y.value else (),
    )
    _T = standardize(form_lp)
    _n = sum(kind == "x" for _, kind in _T["cols"])
    _k, _flip = stage.value, [b < 0 for _, _, _, b in form_lp["rules"]]
    _senses = [sense for _, _, sense, _ in form_lp["rules"]]
    _names = [f"{name}" for name, *_ in form_lp["rules"]]
    _goal = [Fraction(v) for v in form_lp["c"]]
    if _k == 0:
        _cols = [("x", "x"), ("y", "x")]
        _lines = [[Fraction(v) for v in (*a, b)] for _, a, _, b in form_lp["rules"]]
    else:
        _width = {1: _n, 2: _n, 3: _T["real"], 4: len(_T["cols"])}[_k]
        _cols = _T["cols"][:_width]
        _lines = [line[:_width] + [line[-1]] for line in _T["t"]]
        if _k == 1:  # signs not repaired yet
            _lines = [[-v for v in q] if f else q for q, f in zip(_lines, _flip, strict=True)]
        else:
            _senses = [
                {"≤": "≥", "≥": "≤"}.get(q, q) if f else q
                for q, f in zip(_senses, _flip, strict=True)
            ]
        if free_y.value:
            _goal.append(-_goal[1])
        if goal_kind.value == "minimize":
            _goal = [-v for v in _goal]
        _goal += [Fraction(0)] * (_width - len(_goal))
    if _k >= 3:
        _senses = ["="] * 3
    _helpers = [name for name, kind in _T["cols"] if kind == "helper"]
    _say = [
        "**As written.** Different signs, maybe a negative amount or a variable below 0.",
        "**One goal, no negative variables.** Minimizing $f$ is maximizing $-f$. "
        + (
            "Any number is a difference of two that aren't negative: $y = y^+ - y^-$."
            if free_y.value
            else "Nothing to split here: try *y may be negative*."
        ),
        "**No negative amounts.** "
        + (
            "The order line was multiplied by −1, which turns ≤ and ≥ around."
            if any(_flip)
            else "Nothing to flip: try a negative amount."
        ),
        (
            "**Equations.** Name the leftover: a **slack** $s \\ge 0$ is added for ≤, taken away "
            "for ≥, and = needs none."
        ),
        "**Something to start from.** Each line needs a column with 1 here and 0 in the other lines. "
        + (
            f"The order line has none, so it gets a temporary **helper** {_helpers[0]}."
            if _helpers
            else "The slacks do that already, so no helper is needed."
        ),
    ][_k]
    mo.vstack(
        [
            mo.hstack([goal_kind, rule_sense, rule_amount, free_y], justify="start", wrap=True),
            stage,
            draw_table(
                _cols,
                _lines,
                owners=[_T["cols"][b][0] for b in _T["basis"]] if _k == 4 else _names,
                foot=("minimize" if _k == 0 and not form_lp["maximize"] else "maximize", _goal, ""),
                senses=_senses,
            ),
            mo.md(_say),
        ]
    )
    return (form_lp,)


@app.cell(hide_code=True)
def _(form_lp):
    mo.vstack(
        [
            mo.md(
                "**You only write this.** It is the C++ input for the problem above; "
                "`standardize` does the four repairs."
            ),
            mo.md(f"```cpp\n{cpp_input(form_lp)}\n```"),
            mo.md("**Is the equation the same rule?** Yes, in both directions."),
            proof(
                [
                    (r"2x + y \le 16", "the flour rule"),
                    (r"s = 16 - 2x - y", "name the flour left over"),
                    (r"2x + y \le 16 \iff s \ge 0", "within the limit = nothing negative left"),
                    (r"2x + y + s = 16, \quad s \ge 0", "same plans, now an equation"),
                ],
                height=200,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Walk the corners

    Section 2's table *is* a corner: columns that don't own a line are 0, and each owner equals its
    line's amount. Start by baking nothing and **click your way to the best plan** (no order yet).
    """)
    return


@app.cell(hide_code=True)
def _():
    board = mo.ui.anywidget(Board(rules=story()[:3]))
    return (board,)


@app.cell(hide_code=True)
def _(board):
    _v = board.value["view"]
    _best = not _v["broken"] and not any(_v["helps"])
    _steps = len(board.value["pivots"])
    mo.vstack(
        [
            board,
            mo.callout(
                mo.md(
                    f"**Best plan in {_steps} pivots.** Restart and pick the other column first, or "
                    "deliberately stop at a larger number."
                    if _best
                    else "One click on a gain, one click on a line: that is a **pivot**, "
                    "one step along an edge."
                ),
                kind="success" if _best else "info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**What a pivot asks**, and why each answer is safe."),
            mo.ui.tabs(
                {
                    "Which column?": mo.md(
                        "The **gain** is the extra profit per unit of that column, after everything "
                        "else adjusts. Any positive one helps; the largest is a common choice."
                    ),
                    "Where to stop?": proof(
                        [
                            (r"\text{amount} - t \cdot a", "raise the column by t: each owner shrinks"),
                            (r"\text{amount} - t \cdot a \ge 0", "no owner may go below 0"),
                            (r"t \le \frac{\text{amount}}{a} \quad (a > 0)", "if a ≤ 0, it never runs out"),
                            (r"t = \min \frac{\text{amount}}{a}", "the smallest ratio stops you first"),
                        ],
                        height=210,
                    ),
                    "Why may we mix lines?": mo.md(
                        "Dividing a line by a number, or adding a multiple of one line to another, "
                        "keeps exactly the same solutions. Only the point of view changes."
                    ),
                    "When are we done?": proof(
                        [
                            (r"3x + 4y = 34 - \tfrac{2}{3}s_1 - \tfrac{5}{3}s_2", "the last gain line, as an equation"),
                            (r"s_1 \ge 0, \quad s_2 \ge 0", "true for every allowed plan"),
                            (r"3x + 4y \le 34", "so no plan at all beats 34"),
                            (r"x = 6,\; y = 4 \;\Rightarrow\; 34", "and this corner reaches it"),
                        ],
                        height=210,
                    ),
                }
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. When it breaks

    Section 3 assumed three things: a corner to start from, a rule that stops you, and progress at
    every step. **Break each one**: drag the order limit far up, or untick rules.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab = mo.ui.anywidget(Bakery(rules=story(order={"b": 7}), plan=[6, 4]))
    return (lab,)


@app.cell(hide_code=True)
def _(lab):
    _lp = lp_from(lab.value["rules"])
    _run = simplex(_lp)
    _events = _run["events"]
    _first = [e for e in _events if e["phase"] == 1 and e["part"] == "set_goal"]
    _end = [e for e in _events if e["part"] == "find_first_corner"]
    _start, _left = _first[0]["t"][-1][-1], _end[-1]["t"][-1][-1]
    _corner = (
        "Baking nothing is allowed, so no helper is needed."
        if _start == 0
        else f"Baking nothing misses the order by {show(_start)}. The helper fills in, and the "
        f"solver first shrinks it: {show(_start)} → **{show(_left)}**."
    )
    _last = _events[-1]
    if _run["status"] == "infeasible":
        _say = f"### Impossible\n{_corner} It can't reach 0, so **no plan exists**."
        _look, _kind = _end[-1], "danger"
    elif _run["status"] == "unbounded":
        _name = _last["cols"][_last["col"]][0]
        _say = (
            f"### Endless\nColumn {_name} has a positive gain but no positive number above it: "
            "**nothing ever runs out**. In real life, a rule is missing from the story."
        )
        _look, _kind = _last, "danger"
    else:
        _x, _y = _run["x"]
        _say = (
            f"### Solved: profit {show(_run['value'])}\n{_corner} "
            f"Best plan: {show(_x)} loaves, {show(_y)} cakes."
        )
        _look, _kind = _last, "success"
    _t, _n = _look["t"], len(_look["basis"])
    _end_cell = (
        f"helpers {show(_t[-1][-1])}" if _look["phase"] == 1 else f"profit {show(-_t[-1][-1])}"
    )
    mo.vstack(
        [
            lab,
            mo.callout(mo.md(_say), kind=_kind),
            mo.md("The table where the solver stopped:"),
            draw_table(
                _look["cols"],
                _t[:_n],
                owners=[_look["cols"][b][0] for b in _look["basis"]],
                foot=("gain", _t[-1][:-1], _end_cell),
                col=_look["col"] if _run["status"] == "unbounded" else None,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Why does a leftover helper prove that no plan exists?**"),
            proof(
                [
                    (r"x + y - s + h = 11, \quad h \ge 0", "the order line with its helper"),
                    (r"\text{an allowed plan} \;\Rightarrow\; h = 0 \text{ works}", "a real plan needs no help"),
                    (r"\text{so if any plan exists: } \min h = 0", "0 is the least possible"),
                    (r"\min h > 0 \;\Rightarrow\; \text{no plan exists}", "the same sentence, turned around"),
                ],
                height=210,
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    unstick = mo.ui.switch(label="when stuck, take the first column that helps (Bland's rule)")
    return (unstick,)


@app.cell(hide_code=True)
def _(BEALE, unstick):
    _run = simplex(BEALE, skip="" if unstick.value else "stuck", max_steps=18)
    _pivots = [e for e in _run["events"] if e["part"] == "pivot"]
    _rows = [
        {
            "pivot": i + 1,
            "profit": float(-e["t"][-1][-1]),
            "owners": " ".join(sorted(e["cols"][b][0] for b in e["basis"])),
        }
        for i, e in enumerate(_pivots)
    ]
    _owners = list(dict.fromkeys(row["owners"] for row in _rows))
    _chart = (
        alt.Chart(pd.DataFrame(_rows))
        .mark_line(point=alt.OverlayMarkDef(size=90, filled=True), color=BLUE)
        .encode(
            x=alt.X("pivot:Q", scale=alt.Scale(domain=[1, 18]), axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("owners:N", sort=_owners, title="columns that own a line"),
            tooltip=["pivot", "owners", "profit"],
        )
        .properties(width=520, height=190)
    )
    _solved = _run["status"] == "optimal"
    mo.vstack(
        [
            mo.md(
                "**Going in circles.** When two rules tie, a step can have length 0: the owners "
                "change, but not the corner. In Beale's famous example (four variables), that never "
                "ends."
            ),
            unstick,
            _chart,
            mo.callout(
                mo.md(
                    f"Solved after {len(_rows)} pivots: profit {show(_run['value'])}. Bland proved "
                    "that always taking the first column that helps, and the first owner in a tie, "
                    "can't go in circles."
                    if _solved
                    else "The same six sets of owners repeat forever, and profit stays 0."
                ),
                kind="success" if _solved else "warn",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Every way it can fail, and how the solver notices**

    | Case | What gives it away | Answer |
    | :--- | :--- | :--- |
    | No plan obeys all rules | helpers can't reach 0 | `Infeasible` |
    | Profit has no limit | a gain, but no positive number in its column | `Unbounded` |
    | Steps of length 0 | the chosen line's amount is 0 | switch to Bland's rule |
    | A rule repeats another | its line becomes $0 = 0$, still owned by a helper | delete the line |
    | Several best plans | a gain of 0 on a column that owns nothing | returns one of them |
    | Rounding: $0.1 + 0.2 \ne 0.3$ | leftovers like $10^{-17}$ | below `EPS` counts as 0 |
    | Very tiny or huge numbers | real values look like rounding | **may be silently wrong: change units** |
    | Bad input: missing or infinite numbers | checked before starting | throws an exception |

    The seventh is real: with profits of $3 \cdot 10^{-12}$ and $4 \cdot 10^{-12}$, this solver
    says "optimal: bake nothing".
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. The solver in C++

    Each question from sections 2 to 4 is now one function. **Step through the run** on your own
    bakery from section 1 (change it there and come back), and read what each part is for.
    """)
    return


@app.cell(hide_code=True)
def _():
    CPP = dedent(r"""
    // simplex.cpp: a small two-phase simplex solver.
    // Build and run: g++ -std=c++20 -O2 -Wall simplex.cpp -o simplex && ./simplex
    #include <cmath>
    #include <iostream>
    #include <limits>
    #include <stdexcept>
    #include <vector>

    enum class Sense { LessEqual, GreaterEqual, Equal };
    enum class Status { Optimal, Infeasible, Unbounded, StepLimit, Inaccurate };

    struct Rule {
        std::vector<double> a;  // one number per variable
        Sense sense;
        double b;
    };

    struct LP {
        bool maximize;
        std::vector<double> c;  // profit (or cost) per unit
        std::vector<Rule> rules;
        std::vector<bool> is_free = {};  // may this variable be negative? default: no
    };

    struct Result {
        Status status;
        double value = 0;
        std::vector<double> x = {};
    };

    struct Table {
        std::vector<std::vector<double>> t;  // a line per rule, then the gain line
        std::vector<int> basis;              // which column each line answers for
        std::vector<int> column_of;          // where each original variable starts
        int real = 0;                        // columns before the helpers
    };

    constexpr double EPS = 1e-9;  // smaller than this counts as zero
    constexpr int MAX_STEPS = 100000;

    void check_input(const LP& lp) {
        const size_t n = lp.c.size();
        if (n == 0) throw std::invalid_argument("no variables");
        if (!lp.is_free.empty() && lp.is_free.size() != n)
            throw std::invalid_argument("is_free has the wrong length");
        for (double v : lp.c)
            if (!std::isfinite(v)) throw std::invalid_argument("profit is not a finite number");
        for (const Rule& rule : lp.rules) {
            if (rule.a.size() != n) throw std::invalid_argument("a rule has the wrong length");
            if (!std::isfinite(rule.b)) throw std::invalid_argument("a limit is not finite");
            for (double v : rule.a)
                if (!std::isfinite(v)) throw std::invalid_argument("a rule is not finite");
        }
    }

    Table standardize(const LP& lp) {
        Table T;
        const int n = lp.c.size(), m = lp.rules.size();
        auto is_free = [&](int j) { return !lp.is_free.empty() && lp.is_free[j]; };
        int cols = 0;
        for (int j = 0; j < n; ++j) {
            T.column_of.push_back(cols);
            cols += is_free(j) ? 2 : 1;  // free: x = p - q
        }
        int slack = cols;
        for (const Rule& rule : lp.rules) cols += rule.sense != Sense::Equal;
        T.real = cols;
        int helper = cols;
        cols += m;  // room for one helper per rule
        for (const Rule& rule : lp.rules) {
            std::vector<double> line(cols + 1, 0.0);
            const double sign = rule.b < 0 ? -1 : 1;  // the amount must not be negative
            for (int j = 0; j < n; ++j) {
                line[T.column_of[j]] = sign * rule.a[j];
                if (is_free(j)) line[T.column_of[j] + 1] = -sign * rule.a[j];
            }
            line[cols] = sign * rule.b;
            int owner = -1;
            if (rule.sense != Sense::Equal) {
                line[slack] = sign * (rule.sense == Sense::LessEqual ? 1 : -1);
                if (line[slack] > 0) owner = slack;  // a slack of +1 can start the line
                ++slack;
            }
            if (owner < 0) {  // nothing to start from: hire a helper
                line[helper] = 1;
                owner = helper++;
            }
            T.basis.push_back(owner);
            T.t.push_back(line);
        }
        T.t.emplace_back(cols + 1, 0.0);  // the gain line, filled in by each phase
        return T;
    }

    int choose_column(const Table& T, bool stuck) {
        const std::vector<double>& gain = T.t.back();
        int best = -1;
        for (int j = 0; j < T.real; ++j) {
            if (gain[j] <= EPS) continue;
            if (stuck) return j;  // Bland's rule: the first one that helps
            if (best < 0 || gain[j] > gain[best]) best = j;
        }
        return best;  // -1: nothing helps, so this corner is the best
    }

    int choose_row(const Table& T, int col) {
        int best = -1;
        double least = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i + 1 < T.t.size(); ++i) {
            if (T.t[i][col] <= EPS) continue;  // this rule never runs out
            const double ratio = T.t[i].back() / T.t[i][col];
            const bool tie = std::abs(ratio - least) <= EPS;
            if ((!tie && ratio < least) || (tie && T.basis[i] < T.basis[best])) {
                best = i;
                least = ratio;
            }
        }
        return best;  // -1: no rule ever stops us
    }

    void pivot(Table& T, int row, int col) {
        const double p = T.t[row][col];
        for (double& v : T.t[row]) v /= p;
        for (size_t i = 0; i < T.t.size(); ++i) {
            const double f = T.t[i][col];
            if (static_cast<int>(i) == row || f == 0) continue;
            for (size_t j = 0; j < T.t[i].size(); ++j) T.t[i][j] -= f * T.t[row][j];
        }
        T.basis[row] = col;
    }

    Status run(Table& T) {
        bool stuck = false;
        for (int step = 0; step < MAX_STEPS; ++step) {
            const int col = choose_column(T, stuck);
            if (col < 0) return Status::Optimal;
            const int row = choose_row(T, col);
            if (row < 0) return Status::Unbounded;
            stuck = T.t[row].back() <= EPS;  // a step of length zero
            pivot(T, row, col);
        }
        return Status::StepLimit;
    }

    // Load a goal, then rewrite it so that columns in the basis have gain zero.
    void set_goal(Table& T, std::vector<double> goal) {
        goal.resize(T.t.back().size(), 0.0);
        for (size_t i = 0; i < T.basis.size(); ++i) {
            const double f = goal[T.basis[i]];
            for (size_t j = 0; j < goal.size(); ++j) goal[j] -= f * T.t[i][j];
        }
        T.t.back() = goal;
    }

    bool find_first_corner(Table& T, Status& status) {
        std::vector<double> goal(T.t.back().size(), 0.0);
        for (size_t j = T.real; j + 1 < goal.size(); ++j) goal[j] = -1;  // each helper costs 1
        set_goal(T, goal);
        const double start = T.t.back().back();
        status = run(T);
        return T.t.back().back() <= EPS * (1 + start);  // helpers still needed? impossible
    }

    void dismiss_helpers(Table& T) {
        for (int i = static_cast<int>(T.basis.size()) - 1; i >= 0; --i) {
            if (T.basis[i] < T.real) continue;
            int col = 0;
            while (col < T.real && std::abs(T.t[i][col]) <= EPS) ++col;
            if (col < T.real) {
                pivot(T, i, col);  // swap the idle helper for a real column
            } else {
                T.t.erase(T.t.begin() + i);  // 0 = 0: this rule repeats others
                T.basis.erase(T.basis.begin() + i);
            }
        }
    }

    std::vector<double> read_answer(const Table& T, const LP& lp) {
        std::vector<double> column(T.t.back().size(), 0.0);
        for (size_t i = 0; i < T.basis.size(); ++i) column[T.basis[i]] = T.t[i].back();
        std::vector<double> x;
        for (size_t j = 0; j < lp.c.size(); ++j) {
            const int k = T.column_of[j];
            const bool is_free = !lp.is_free.empty() && lp.is_free[j];
            x.push_back(is_free ? column[k] - column[k + 1] : column[k]);
        }
        return x;
    }

    bool obeys_rules(const LP& lp, const std::vector<double>& x) {
        for (size_t j = 0; j < x.size(); ++j)
            if (x[j] < -1e-6 && (lp.is_free.empty() || !lp.is_free[j])) return false;
        for (const Rule& rule : lp.rules) {
            double used = 0, size = 1 + std::abs(rule.b);
            for (size_t j = 0; j < x.size(); ++j) {
                used += rule.a[j] * x[j];
                size += std::abs(rule.a[j] * x[j]);
            }
            const double over = used - rule.b, slop = 1e-6 * size;
            if (rule.sense != Sense::GreaterEqual && over > slop) return false;
            if (rule.sense != Sense::LessEqual && over < -slop) return false;
        }
        return true;
    }

    Result solve(const LP& lp) {
        check_input(lp);
        Table T = standardize(lp);
        Status status = Status::Optimal;
        const bool feasible = find_first_corner(T, status);
        if (status == Status::StepLimit) return {status};
        if (!feasible) return {Status::Infeasible};
        dismiss_helpers(T);

        const double sign = lp.maximize ? 1 : -1;  // min f is the same as max -f
        std::vector<double> goal(T.t.back().size(), 0.0);
        for (size_t j = 0; j < lp.c.size(); ++j) {
            goal[T.column_of[j]] = sign * lp.c[j];
            if (!lp.is_free.empty() && lp.is_free[j]) goal[T.column_of[j] + 1] = -sign * lp.c[j];
        }
        set_goal(T, goal);
        status = run(T);
        if (status != Status::Optimal) return {status};

        Result result{status, 0, read_answer(T, lp)};
        for (size_t j = 0; j < lp.c.size(); ++j) result.value += lp.c[j] * result.x[j];
        if (!obeys_rules(lp, result.x)) result.status = Status::Inaccurate;
        return result;
    }

    #ifndef SIMPLEX_NO_MAIN
    int main() {
        const LP bakery{
            .maximize = true,
            .c = {3, 4},
            .rules = {{{2, 1}, Sense::LessEqual, 16},     // flour
                      {{1, 2}, Sense::LessEqual, 14},     // oven
                      {{0, 1}, Sense::LessEqual, 6},      // boxes
                      {{1, 1}, Sense::GreaterEqual, 3}},  // order
        };
        const Result best = solve(bakery);
        const char* names[] = {"optimal", "infeasible", "unbounded", "step limit", "inaccurate"};
        std::cout << names[static_cast<int>(best.status)] << ": profit " << best.value << '\n';
        for (double v : best.x) std::cout << v << '\n';
    }
    #endif
    """).strip()
    # Each function on its own, by name.
    PARTS = {}
    for _chunk in CPP.split("\n\n"):
        for _name in PURPOSE:
            if f" {_name}(" in _chunk.split(" {\n")[0]:
                PARTS[_name] = _chunk
    return CPP, PARTS


@app.cell(hide_code=True)
def _(bakery):
    own_run = simplex(lp_from(bakery.value["rules"]))
    step = mo.ui.slider(
        0, len(own_run["events"]) - 1, 1, value=0, label="step", show_value=True, full_width=True
    )
    return own_run, step


@app.cell(hide_code=True)
def _(PARTS, own_run, step):
    _e = own_run["events"][step.value]
    _purpose, _without = PURPOSE[_e["part"]]
    _order = [p for p in PURPOSE if p != "check_input"]
    _strip = "".join(
        f'<span style="padding:2px 8px;border-radius:6px;font:12px monospace;'
        f'{f"background:{VIOLET};color:#fff" if p == _e["part"] else f"border:1px solid {GREY}66"}">'
        f"{p}</span>"
        for p in _order
    )
    _n = len(_e["basis"])
    _foot = None
    if len(_e["t"]) > _n:
        _last = _e["t"][-1]
        _end = f"helpers {show(_last[-1])}" if _e["phase"] == 1 else f"profit {show(-_last[-1])}"
        _foot = ("gain", _last[:-1], _end)
    mo.vstack(
        [
            step,
            mo.Html(f'<div style="display:flex;flex-wrap:wrap;gap:5px">{_strip}</div>'),
            mo.md(f"**{_e['note']}**"),
            draw_table(
                _e["cols"],
                _e["t"][:_n],
                owners=[_e["cols"][b][0] for b in _e["basis"]],
                foot=_foot,
                col=_e["col"],
                row=_e["row"],
            ),
            mo.md(f"**Purpose:** {_purpose} **Without it:** {_without}"),
            mo.md(f"```cpp\n{PARTS[_e['part']]}\n```"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    removed = mo.ui.dropdown(
        {
            "nothing": "",
            "flipping negative amounts (standardize)": "flip",
            "helpers (find_first_corner)": "helpers",
            "sending idle helpers home (dismiss_helpers)": "dismiss",
            "stopping at the smallest ratio (choose_row)": "ratio",
            "Bland's rule (choose_column)": "stuck",
            "treating tiny numbers as zero (EPS)": "eps",
        },
        value="stopping at the smallest ratio (choose_row)",
        label="remove",
    )
    return (removed,)


@app.cell(hide_code=True)
def _(TESTS, removed):
    _skip = removed.value or ""
    _rows, _failed = [], 0
    for _name, _lp, _status, _value in TESTS:
        _run = simplex(_lp, skip=_skip, num=float, eps=0 if _skip == "eps" else 1e-9)
        _same = _run["value"] is None or _value is None or abs(_run["value"] - _value) < 1e-6
        _ok = _run["status"] == _status and _same
        _failed += not _ok
        _got = _run["status"] + (f", {show(_run['value'])}" if _run["value"] is not None else "")
        _want = _status + (f", {show(float(_value))}" if _value is not None else "")
        _rows.append(f"| {_name} | {_want} | {_got} | {'✓ pass' if _ok else '**✗ fail**'} |")
    mo.vstack(
        [
            mo.md("**What is each part for? Remove one and rerun the tests.**"),
            removed,
            mo.md(
                "\n".join(["| Test | Expected | Got | |", "| :--- | :--- | :--- | :--- |", *_rows])
            ),
            mo.callout(
                mo.md(
                    f"{_failed} of {len(TESTS)} tests fail. *Inaccurate* means the final check, "
                    "`obeys_rules`, caught a wrong answer."
                    if _failed
                    else "All tests pass."
                ),
                kind="warn" if _failed else "success",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        OrderingWidget(
            question="Put the solver's steps in order",
            items=[
                "Turn rules into equations",
                "Hire helpers where a line has no start",
                "Shrink the helpers to 0, or report impossible",
                "Send idle helpers home",
                "Load the real goal",
                "Pivot until no gain is positive, or report endless",
                "Read the answer and check the original rules",
            ],
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. The revised method: stop writing what nobody reads

    Section 5's `pivot` rewrites every number of the table, yet a step only reads the gains, *one* column and the
    amounts. So keep the original numbers and a short **recipe** instead. **Walk to the best plan again.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(RevisedBoard(rules=story()[:3])),
            mo.callout(
                mo.md(
                    r"**Full table = recipe × original numbers.** The recipe is $B^{-1}$, the inverse of the owners' columns. "
                    "The choices are the same as in section 3, and so are the corners. Only the bookkeeping changes."
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Why a recipe is enough": proof(
                [
                    (r"\text{pivot: mix the lines}", "scale a line, add multiples of it to others"),
                    (r"T = R \, A", "mixing lines is multiplying from the left; all pivots together are one table R"),
                    (r"R \, B = I", "B: the owners' columns of A. In T, each has a single 1"),
                    (r"R = B^{-1}", "so the recipe is the inverse of B"),
                    (r"T_j = B^{-1} A_j", "any column of the table, whenever we need it"),
                ],
                height=210,
            ),
            "Why prices give the gains": proof(
                [
                    (r"\text{gain}_j = c_j - c_B \, T_j", "profit of j, minus what the owners lose for it"),
                    (r"= c_j - c_B \, (B^{-1} A_j)", "put the recipe in"),
                    (r"= c_j - (c_B \, B^{-1}) \, A_j", "same product, other brackets"),
                    (r"= c_j - y \, A_j", "y: one price per rule, worked out once for all columns"),
                ],
                height=210,
            ),
            "Remember a pivot as one column": proof(
                [
                    (r"d = B^{-1} A_j", "the new column, seen from here; it takes over line r"),
                    (r"E \, d = e_r", "a pivot must turn d into a single 1, in line r"),
                    (r"E \, e_i = e_i", "for every other line i: leave the other owners alone"),
                    (r"E_r = (-d_1, \ldots, 1, \ldots, -d_m) / d_r", "so E is the identity, except for column r"),
                    (r"B^{-1}_{\text{new}} = E \, B^{-1}", "store that column. The recipe is a list of them"),
                ],
                height=210,
            ),
            "Which work is saved?": mo.md("""
            | One step needs | Table method | Revised method |
            | :--- | :--- | :--- |
            | gains | kept up to date in every pivot | prices, then profit − cost for each column |
            | the entering column | read it | build it from the original: recipe × column |
            | amounts | read them | kept up to date (one number per rule) |
            | after choosing | **rewrite all numbers** | **add one column to the recipe's list** |

            The rest stays: helpers, Bland's rule, and the checks for impossible and endless problems from section 4.
            """),
        }
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    new_product = mo.ui.anywidget(NewProduct())
    return (new_product,)


@app.cell(hide_code=True)
def _(new_product):
    _flour, _oven, _box, _profit = (Fraction(v) for v in new_product.value["recipe"])
    _run = simplex(
        lp_of(
            [3, 4, _profit],
            [
                ("flour", [2, 1, _flour], "≤", 16),
                ("oven", [1, 2, _oven], "≤", 14),
                ("boxes", [0, 1, _box], "≤", 6),
            ],
        )
    )
    _endless = _run["status"] == "unbounded"
    _better = _endless or _run["value"] > 34
    mo.vstack(
        [
            mo.md(
                "### Prices judge new products\nAt the best plan, a kilo of flour is worth 2/3, an oven hour 5/3, and a box nothing (two are left over). "
                "**Drag to invent a pie**: its gain needs no table at all."
            ),
            new_product,
            mo.callout(
                mo.md(
                    "**Solved again with pies: endless profit**, because a pie uses up nothing."
                    if _endless
                    else f"**Solved again with pies:** best profit {show(_run['value'])}"
                    + (
                        f", with {show(_run['x'][2])} pies. The prices were right."
                        if _better
                        else ", still 34. The prices were right: no pies."
                    )
                ),
                kind="success" if _better else "info",
            ),
            mo.md(
                "A free check: 16 · 2/3 + 14 · 5/3 + 6 · 0 = 34. The ingredients at these prices are worth exactly the best profit."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    frames = fill_in()
    pivots_done = mo.ui.slider(
        0, len(frames) - 1, 1, value=0, label="pivots", show_value=True, full_width=True
    )
    return frames, pivots_done


@app.cell(hide_code=True)
def _(frames, pivots_done):
    def _dots(mask, color):
        cells = "".join(
            f'<rect x="{5 * j}" y="{7 * i}" width="4" height="6"/>'
            for i, line in enumerate(mask)
            for j, on in enumerate(line)
            if on
        )
        return f'<svg viewBox="0 0 360 168" style="width:100%;max-width:400px;border:1px solid {GREY}66" fill="{color}">{cells}</svg>'

    _mask, _steps = frames[pivots_done.value]
    _start, _now = sum(map(sum, frames[0][0])), sum(map(sum, _mask))
    _size = len(_mask) * len(_mask[0])
    mo.vstack(
        [
            mo.md(
                "### The table fills up\nIn real problems most numbers are 0: a product uses a few ingredients out of hundreds. Here: 24 rules, 48 products, 3 ingredients each. **Pivot**, and watch the zeros vanish."
            ),
            pivots_done,
            mo.Html(
                '<div style="display:flex;flex-wrap:wrap;gap:18px">'
                f'<div style="flex:1 1 300px"><b>Revised method</b>: original numbers, never changed{_dots(frames[0][0], GREEN)}'
                f"<br>{_start} numbers, plus {_steps} in the recipe's list</div>"
                f'<div style="flex:1 1 300px"><b>Table method</b>: the whole table{_dots(_mask, RED)}'
                f"<br>{_now} of {_size} numbers aren't 0 ({100 * _now / _size:.0f}%)</div></div>"
            ),
            mo.md(
                "The recipe's list grows with every pivot, so the solver now and then **rebuilds** it from the owners' original columns. That keeps it short, and rounding errors start again from zero."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    REVISED = dedent(r"""
    // revised.cpp: the revised simplex method. It uses the types and checks of simplex.cpp.
    // Build and run: g++ -std=c++20 -O2 -Wall revised.cpp -o revised && ./revised
    #ifndef SIMPLEX_NO_MAIN
    #define SIMPLEX_NO_MAIN
    #endif
    #include "simplex.cpp"

    #include <algorithm>
    #include <numeric>
    #include <utility>

    struct Entry { int row; double value; };
    using Column = std::vector<Entry>;  // only the numbers that aren't zero

    struct Problem {
        std::vector<Column> columns;  // the original numbers: never changed
        std::vector<double> amounts;
        std::vector<int> column_of;   // where each original variable starts
        std::vector<int> start;       // the first owner of each line
        int real = 0;                 // columns before the helpers
    };

    // One pivot, remembered as a thin matrix: the identity, except for column `row`.
    struct Step { int row; double pivot; Column others; };

    // Which column answers for each line, and how to see the problem from there.
    class Basis {
    public:
        explicit Basis(std::vector<int> owners) : owner(std::move(owners)) {}

        // v becomes (basis inverse) * v: apply the steps from first to last.
        void forward(std::vector<double>& v) const {
            for (const Step& s : steps) {
                const double f = v[s.row];
                if (f == 0) continue;
                v[s.row] = f * s.pivot;
                for (const Entry& e : s.others) v[e.row] += f * e.value;
            }
        }

        // v becomes v * (basis inverse): the same steps, from last to first.
        void backward(std::vector<double>& v) const {
            for (auto s = steps.rbegin(); s != steps.rend(); ++s) {
                double sum = v[s->row] * s->pivot;
                for (const Entry& e : s->others) sum += v[e.row] * e.value;
                v[s->row] = sum;
            }
        }

        // Column `col`, which looks like d from here, takes over line `row`.
        void replace(int row, int col, const std::vector<double>& d) {
            Step s{row, 1 / d[row], {}};
            for (int i = 0; i < static_cast<int>(d.size()); ++i)
                if (i != row && std::abs(d[i]) > DROP) s.others.push_back({i, -d[i] / d[row]});
            if (s.pivot != 1 || !s.others.empty()) steps.push_back(std::move(s));
            owner[row] = col;
        }

        // Forget the long history: one fresh step per column, thin columns first.
        bool rebuild(const Problem& P) {
            std::vector<int> todo = owner;
            std::stable_sort(todo.begin(), todo.end(), [&](int a, int b) {
                return P.columns[a].size() < P.columns[b].size();
            });
            steps.clear();
            std::vector<char> taken(owner.size(), false);
            for (const int col : todo) {
                std::vector<double> d(owner.size(), 0.0);
                for (const Entry& e : P.columns[col]) d[e.row] = e.value;
                forward(d);
                int row = -1;  // the free line with the largest number: safest to divide by
                for (int i = 0; i < static_cast<int>(d.size()); ++i)
                    if (!taken[i] && (row < 0 || std::abs(d[i]) > std::abs(d[row]))) row = i;
                if (std::abs(d[row]) <= EPS) return false;  // rounding has ruined this basis
                taken[row] = true;
                replace(row, col, d);
            }
            return true;
        }

        std::vector<int> owner;
        std::vector<Step> steps;

    private:
        static constexpr double DROP = 1e-14;  // leftovers of rounding
    };

    // Like standardize, but it writes down only the numbers that aren't zero.
    Problem to_columns(const LP& lp) {
        Problem P;
        const int m = lp.rules.size();
        std::vector<double> sign(m);
        for (int i = 0; i < m; ++i) {
            sign[i] = lp.rules[i].b < 0 ? -1 : 1;
            P.amounts.push_back(sign[i] * lp.rules[i].b);
        }
        for (size_t j = 0; j < lp.c.size(); ++j) {
            Column up, down;
            for (int i = 0; i < m; ++i) {
                const double a = sign[i] * lp.rules[i].a[j];
                if (a == 0) continue;
                up.push_back({i, a});
                down.push_back({i, -a});
            }
            P.column_of.push_back(P.columns.size());
            P.columns.push_back(up);
            if (!lp.is_free.empty() && lp.is_free[j]) P.columns.push_back(down);
        }
        P.start.assign(m, -1);
        for (int i = 0; i < m; ++i) {
            if (lp.rules[i].sense == Sense::Equal) continue;
            const double a = sign[i] * (lp.rules[i].sense == Sense::LessEqual ? 1 : -1);
            if (a > 0) P.start[i] = P.columns.size();
            P.columns.push_back({{i, a}});
        }
        P.real = P.columns.size();
        for (int i = 0; i < m; ++i) {
            if (P.start[i] >= 0) continue;
            P.start[i] = P.columns.size();
            P.columns.push_back({{i, 1.0}});
        }
        return P;
    }

    // What is one more unit of each rule's amount worth, at this corner?
    std::vector<double> prices(const Basis& B, const std::vector<double>& goal) {
        std::vector<double> y(B.owner.size());
        for (size_t i = 0; i < y.size(); ++i) y[i] = goal[B.owner[i]];
        B.backward(y);
        return y;
    }

    // The gain of a column: its profit, minus what it uses up at those prices.
    double gain_of(const Column& column, double profit, const std::vector<double>& y) {
        for (const Entry& e : column) profit -= y[e.row] * e.value;
        return profit;
    }

    // How a column looks from this corner: the only column of the table we ever build.
    std::vector<double> seen_from(const Basis& B, const Column& column) {
        std::vector<double> d(B.owner.size(), 0.0);
        for (const Entry& e : column) d[e.row] = e.value;
        B.forward(d);
        return d;
    }

    Status walk(const Problem& P, const std::vector<double>& goal, Basis& B,
                std::vector<double>& amounts, int rebuild_after = 64) {
        bool stuck = false;
        std::vector<char> owns(P.columns.size(), false);
        for (const int j : B.owner) owns[j] = true;
        size_t fresh = B.steps.size();
        for (int step = 0; step < MAX_STEPS; ++step) {
            if (B.steps.size() >= fresh + rebuild_after) {
                if (!B.rebuild(P)) return Status::Inaccurate;
                amounts = P.amounts;
                B.forward(amounts);  // fresh amounts too: rounding errors start again from zero
                fresh = B.steps.size();
            }
            const std::vector<double> y = prices(B, goal);
            int col = -1;
            double best = EPS;
            for (int j = 0; j < P.real; ++j) {
                if (owns[j]) continue;
                const double gain = gain_of(P.columns[j], goal[j], y);
                if (gain <= best) continue;
                col = j;
                best = gain;
                if (stuck) break;  // Bland's rule: the first one that helps
            }
            if (col < 0) return Status::Optimal;

            const std::vector<double> d = seen_from(B, P.columns[col]);
            int row = -1;
            double least = std::numeric_limits<double>::infinity();
            for (int i = 0; i < static_cast<int>(d.size()); ++i) {
                if (d[i] <= EPS) continue;
                const double ratio = std::max(amounts[i], 0.0) / d[i];
                const bool tie = std::abs(ratio - least) <= EPS;
                if ((!tie && ratio < least) || (tie && B.owner[i] < B.owner[row])) {
                    row = i;
                    least = ratio;
                }
            }
            if (row < 0) return Status::Unbounded;

            stuck = amounts[row] <= EPS;
            for (size_t i = 0; i < d.size(); ++i) amounts[i] -= least * d[i];
            amounts[row] = least;
            owns[B.owner[row]] = false;
            owns[col] = true;
            B.replace(row, col, d);
        }
        return Status::StepLimit;
    }

    // Swap idle helpers for real columns. If there is none, the rule repeats others: every column
    // shows a 0 in that line, so the helper stays at 0 and does no harm.
    void swap_idle_helpers(const Problem& P, Basis& B, std::vector<double>& amounts) {
        std::vector<char> owns(P.columns.size(), false);
        for (const int j : B.owner) owns[j] = true;
        for (size_t i = 0; i < B.owner.size(); ++i) {
            if (B.owner[i] < P.real) continue;
            std::vector<double> line(B.owner.size(), 0.0);
            line[i] = 1;
            B.backward(line);  // one line of the inverse
            int best = -1;
            double size = 1e-7;
            for (int j = 0; j < P.real; ++j) {
                if (owns[j]) continue;
                const double a = std::abs(gain_of(P.columns[j], 0, line));
                if (a > size) best = j, size = a;
            }
            if (best < 0) continue;
            B.replace(i, best, seen_from(B, P.columns[best]));
            owns[best] = true;
            amounts[i] = 0;
        }
    }

    Result solve_revised(const LP& lp, int rebuild_after = 64) {
        check_input(lp);
        const Problem P = to_columns(lp);
        Basis B(P.start);
        std::vector<double> amounts = P.amounts;

        std::vector<double> goal(P.columns.size(), 0.0);
        double helpers = 0;
        for (size_t i = 0; i < P.start.size(); ++i)
            if (P.start[i] >= P.real) goal[P.start[i]] = -1, helpers += amounts[i];
        Status status = walk(P, goal, B, amounts, rebuild_after);
        if (status != Status::Optimal) return {status};
        double left = 0;
        for (size_t i = 0; i < amounts.size(); ++i)
            if (B.owner[i] >= P.real) left += amounts[i];
        if (left > EPS * (1 + helpers)) return {Status::Infeasible};
        swap_idle_helpers(P, B, amounts);

        const double sign = lp.maximize ? 1 : -1;
        std::fill(goal.begin(), goal.end(), 0.0);
        for (size_t j = 0; j < lp.c.size(); ++j) {
            goal[P.column_of[j]] = sign * lp.c[j];
            if (!lp.is_free.empty() && lp.is_free[j]) goal[P.column_of[j] + 1] = -sign * lp.c[j];
        }
        status = walk(P, goal, B, amounts, rebuild_after);
        if (status != Status::Optimal) return {status};

        std::vector<double> column(P.columns.size(), 0.0);
        for (size_t i = 0; i < amounts.size(); ++i) column[B.owner[i]] = amounts[i];
        Result result{status};
        for (size_t j = 0; j < lp.c.size(); ++j) {
            const int k = P.column_of[j];
            const bool is_free = !lp.is_free.empty() && lp.is_free[j];
            result.x.push_back(is_free ? column[k] - column[k + 1] : column[k]);
            result.value += lp.c[j] * result.x[j];
        }
        if (!obeys_rules(lp, result.x)) result.status = Status::Inaccurate;
        return result;
    }

    #ifndef REVISED_NO_MAIN
    int main() {
        const LP bakery{
            .maximize = true,
            .c = {3, 4},
            .rules = {{{2, 1}, Sense::LessEqual, 16},     // flour
                      {{1, 2}, Sense::LessEqual, 14},     // oven
                      {{0, 1}, Sense::LessEqual, 6},      // boxes
                      {{1, 1}, Sense::GreaterEqual, 3}},  // order
        };
        const Result table = solve(bakery), revised = solve_revised(bakery);
        std::cout << "table:   profit " << table.value << '\n';
        std::cout << "revised: profit " << revised.value << '\n';
        for (double v : revised.x) std::cout << v << '\n';
    }
    #endif
    """).strip()
    return (REVISED,)


@app.cell(hide_code=True)
def _(REVISED):
    mo.vstack(
        [
            mo.md(
                "### The revised solver in C++\nIt reuses the problem type and the checks from section 5. The recipe is never written out: `forward` and `backward` apply its list of steps."
            ),
            mo.ui.tabs(
                {
                    "Store": mo.md(
                        "Only the numbers that aren't zero, column by column.\n\n"
                        + cpp_part(REVISED, "struct Problem {")
                        + "\n\n```cpp\nstruct Entry { int row; double value; };\nusing Column = std::vector<Entry>;  // only the numbers that aren't zero\n\n// One pivot, remembered as a thin matrix: the identity, except for column `row`.\nstruct Step { int row; double pivot; Column others; };\n```"
                    ),
                    "Apply the recipe": mo.md(
                        "$E_k \\cdots E_2 E_1 v$ starts with the oldest step. From the left, $v E_k \\cdots E_1$ starts with the newest.\n\n"
                        + cpp_part(REVISED, "void forward(", "void backward(")
                    ),
                    "Prices and one column": mo.md(
                        "The questions of every step: what are the prices, and how does one column look from here?\n\n"
                        + cpp_part(
                            REVISED,
                            "std::vector<double> prices(",
                            "double gain_of(",
                            "std::vector<double> seen_from(",
                        )
                    ),
                    "Pivot": mo.md(
                        "Compare with section 5's `pivot`: no loop over the columns.\n\n"
                        + cpp_part(REVISED, "void replace(")
                    ),
                    "Rebuild": mo.md(
                        "Start again with an empty list and let each owner take over a line. Thin columns first, so that few numbers appear.\n\n"
                        + cpp_part(REVISED, "bool rebuild(")
                    ),
                    "The loop": mo.md(
                        "Prices, gains, one column, first to run out, replace.\n\n"
                        + cpp_part(REVISED, "Status walk(")
                    ),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    _race = pd.DataFrame(
        [
            {"products": n, "method": m, "ms": t}
            for n, table, revised in [
                (100, 0.71, 0.59),
                (1000, 32.79, 17.06),
                (10000, 791.96, 97.86),
                (40000, 4230.73, 243.70),
            ]
            for m, t in (("table", table), ("revised", revised))
        ]
    )
    _lines = alt.Chart(_race).encode(
        x=alt.X(
            "products:Q",
            scale=alt.Scale(type="log", domain=[80, 60000]),
            axis=alt.Axis(values=[100, 1000, 10000], format=","),
        ),
        y=alt.Y(
            "ms:Q",
            scale=alt.Scale(type="log", domain=[0.3, 10000]),
            axis=alt.Axis(values=[1, 10, 100, 1000, 10000], format=","),
            title="time (ms)",
        ),
        color=alt.Color(
            "method:N",
            scale=alt.Scale(domain=["table", "revised"], range=[RED, GREEN]),
            legend=alt.Legend(title=None, orient="top"),
        ),
        tooltip=["method", alt.Tooltip("products:Q", format=","), "ms"],
    )
    mo.vstack(
        [
            mo.md("### Is it faster?\nRandom bakeries with 100 ingredients; each product uses 3 of them."),
            mo.hstack(
                [
                    (_lines.mark_line(strokeWidth=2) + _lines.mark_point(filled=True, size=60, opacity=1)).properties(width=330, height=230),
                    mo.md("""
                    | Problem | Table | Revised |
                    | :--- | ---: | ---: |
                    | 10 ingredients, 30 products | **0.009 ms** | 0.020 ms |
                    | 100, 300 | 6.8 ms | 8.3 ms |
                    | 100, 300, *each uses 30* | **5.6 ms** | 12.6 ms |
                    | 100, 40,000 | 4,231 ms | **244 ms** |
                    | 600, 1,800 | 11,697 ms | **3,157 ms** |
                    """),
                ],
                gap=2, align="center", justify="start",
            ),
            mo.callout(
                mo.md("**Not always.** For small problems, or when products use many ingredients, the simple table wins. The revised method wins when there are many columns and most numbers are 0, which is how most large real problems look."),
                kind="success",
            ),
            mo.md("*GCC 15.2, `-O3 -march=native`, one thread of an AMD EPYC 7601.*"),
            mo.accordion(
                {
                    "How often to rebuild, and what large solvers add": mo.md("""
                    400 ingredients, 1,200 products:

                    | Rebuild after | 1 pivot | 16 | 64 | 256 | never |
                    | :--- | ---: | ---: | ---: | ---: | ---: |
                    | time | 15.1 s | 1.4 s | **0.8 s** | 1.0 s | 10.7 s |
                    | worst rule broken by | 5 · 10⁻¹² | 4 · 10⁻¹² | 8 · 10⁻¹² | 5 · 10⁻¹² | 1 · 10⁻¹⁰ |

                    Too often wastes work; never makes the list long and lets rounding errors grow.

                    Large solvers keep the same idea and improve every part:

                    - **A better recipe:** split $B$ into two triangular tables (*LU*) and update those, which stays emptier ([Forrest and Tomlin, 1972](https://doi.org/10.1007/BF01584548)). The list of steps used here is older ([Dantzig and Orchard-Hays, 1954](https://doi.org/10.1090/S0025-5718-1954-0061469-8)).
                    - **Fewer prices:** check only some of the columns in each step, or let a smaller problem invent the next column (*column generation*: the pie above).
                    - **Better choices:** pick the column by gain per distance walked (*steepest edge*), not by gain alone.
                    """)
                }
            ),
        ]
    )  # fmt: skip
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="The revised method: what is each thing for?",
            left=[
                "Prices",
                "The recipe times one column",
                "The list of steps",
                "Rebuilding",
                "Storing only numbers that aren't 0",
            ],
            right=[
                "finding every gain without the table",
                "seeing which rule runs out first",
                "remembering all pivots so far",
                "short work and fresh rounding",
                "using that products need few ingredients",
            ],
            correct_matches={0: 0, 1: 1, 2: 2, 3: 3, 4: 4},
        )
    )
    return


@app.cell(hide_code=True)
def _(CPP, REVISED):
    mo.vstack(
        [
            mo.md(
                "**Take it home.** Compiled with GCC and Clang; it agreed with the open-source "
                "solver HiGHS on 3,000 small random problems. The page itself runs a Python copy. "
                "The revised solver agreed with HiGHS on another 3,000, and on 12 with up to 750 products."
            ),
            mo.md(
                "```bash\ng++ -std=c++20 -O2 -Wall simplex.cpp -o simplex && ./simplex\n"
                "# optimal: profit 34\n# 6\n# 4\n```"
            ),
            mo.md(
                "The revised solver needs both files in one folder:\n\n```bash\ng++ -std=c++20 -O2 -Wall revised.cpp -o revised && ./revised\n```"
            ),
            mo.hstack(
                [
                    mo.download(CPP.encode(), filename="simplex.cpp", label="Download simplex.cpp"),
                    mo.download(
                        REVISED.encode(), filename="revised.cpp", label="Download revised.cpp"
                    ),
                ],
                justify="start",
            ),
            mo.accordion(
                {
                    "Read all of simplex.cpp": mo.md(f"```cpp\n{CPP}\n```"),
                    "Read all of revised.cpp": mo.md(f"```cpp\n{REVISED}\n```"),
                }
            ),
            mo.md(
                "Good for learning and small problems. For real work use a library such as "
                "[HiGHS](https://highs.dev), which copes with huge and badly scaled ones. "
                "Bland's rule: [Bland (1977)](https://doi.org/10.1287/moor.2.2.103)."
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
