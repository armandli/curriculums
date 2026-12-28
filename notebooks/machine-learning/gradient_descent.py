# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "altair",
#     "anywidget",
#     "marimo",
#     "numpy",
#     "pandas",
#     "traitlets",
#     "typer",
#     "wigglystuff",
# ]
#
# [tool.curriculum]
# title = "Gradient descent"
# summary = "Drag a ball onto a hilly curve, watch it roll, and prove when it settles."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Gradient descent")

with app.setup:
    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    import typer  # noqa: F401
    from wigglystuff import Slider2D


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Gradient descent

    Walk downhill, one step at a time: $\;x_{t+1} = x_t - \eta\, f'(x_t)$
    """)
    return


@app.cell(hide_code=True)
def _():
    refresher_x = mo.ui.slider(-2, 2, 0.1, value=1, label="$x$", show_value=True)
    refresher_h = mo.ui.slider(0.01, 2, 0.01, value=1.5, label="gap $h$", show_value=True)
    return refresher_h, refresher_x


@app.cell(hide_code=True)
def _(refresher_h, refresher_x):
    _x, _h = refresher_x.value, refresher_h.value
    _slope = ((_x + _h) ** 2 - _x**2) / _h
    _grid = np.linspace(-2.5, 4, 100)
    _curve = (
        alt.Chart(pd.DataFrame({"x": _grid, "y": _grid**2}))
        .mark_line()
        .encode(x="x", y=alt.Y("y", scale=alt.Scale(domain=[-4, 16])))
    )
    _line = (
        alt.Chart(pd.DataFrame({"x": _grid, "y": _x**2 + _slope * (_grid - _x)}))
        .mark_line(color="#d9480f", clip=True)
        .encode(x="x", y="y")
    )
    _dots = (
        alt.Chart(pd.DataFrame({"x": [_x, _x + _h], "y": [_x**2, (_x + _h) ** 2]}))
        .mark_circle(size=90, color="#d9480f", opacity=1)
        .encode(x="x", y="y")
    )
    mo.accordion(
        {
            "Optional refresher: what is a derivative?": mo.vstack(
                [
                    mo.md("The slope between two points on $y = x^2$. Shrink the gap $h$ to 0."),
                    mo.hstack([refresher_x, refresher_h], justify="start"),
                    (_curve + _line + _dots).properties(width=480, height=240),
                    mo.md(
                        rf"slope $= {_slope:.2f}\;\to\; f'(x) = 2x = {2 * _x:.2f}$"
                        r"$\qquad\dfrac{(x+h)^2 - x^2}{h} = 2x + h \to 2x$"
                    ),
                ]
            ),
            "Optional refresher: slopes in two directions": mo.md(
                r"""
                $f(x, y) = x^2 + 3y^2$. Freeze $y$, vary $x$: slope $2x$.
                Freeze $x$, vary $y$: slope $6y$.

                Stack them: the **gradient** $\nabla f = (2x,\, 6y)$ points straight uphill.
                """
            ),
        }
    )
    return


@app.class_definition(hide_code=True)
class DragOnCurve(anywidget.AnyWidget):
    """A curve with a ball that can be dragged (or moved with arrow keys)."""

    _esm = """
    function render({ model, el }) {
      const W = 640, H = 260, P = 16, NS = "http://www.w3.org/2000/svg";
      const xs = model.get("xs"), ys = model.get("ys");
      const x0 = xs[0], x1 = xs[xs.length - 1];
      const y0 = Math.min(...ys), y1 = Math.max(...ys);
      const px = x => P + (x - x0) / (x1 - x0) * (W - 2 * P);
      const py = y => H - P - (y - y0) / (y1 - y0) * (H - 2 * P);
      const make = (tag, attrs) => {
        const node = document.createElementNS(NS, tag);
        for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
        return node;
      };
      const svg = make("svg", { viewBox: `0 0 ${W} ${H}`, class: "drag-curve" });
      const line = make("polyline", {
        points: xs.map((x, i) => `${px(x)},${py(ys[i])}`).join(" "),
      });
      const ball = make("circle", {
        r: 11, tabindex: 0, role: "slider", "aria-label": "starting position",
        "aria-valuemin": x0, "aria-valuemax": x1,
      });
      svg.append(line, ball);
      el.appendChild(svg);

      const heightAt = x => {
        const t = (x - x0) / (x1 - x0) * (xs.length - 1);
        const i = Math.min(Math.floor(t), xs.length - 2);
        return ys[i] + (t - i) * (ys[i + 1] - ys[i]);
      };
      const draw = () => {
        const x = model.get("x");
        ball.setAttribute("cx", px(x));
        ball.setAttribute("cy", py(heightAt(x)));
        ball.setAttribute("aria-valuenow", x.toFixed(2));
      };
      const move = x => {
        model.set("x", Math.max(x0, Math.min(x1, x)));
        model.save_changes();
      };
      const fromPointer = e => {
        const box = svg.getBoundingClientRect();
        move(x0 + ((e.clientX - box.left) / box.width * W - P) / (W - 2 * P) * (x1 - x0));
      };
      let dragging = false;
      svg.addEventListener("pointerdown", e => {
        dragging = true;
        svg.setPointerCapture(e.pointerId);
        fromPointer(e);
      });
      svg.addEventListener("pointermove", e => dragging && fromPointer(e));
      const stop = () => { dragging = false; };
      svg.addEventListener("pointerup", stop);
      svg.addEventListener("pointercancel", stop);
      ball.addEventListener("keydown", e => {
        const dir = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
        if (dir) { e.preventDefault(); move(model.get("x") + dir * 0.05); }
      });
      model.on("change:x", draw);
      draw();
      return () => model.off("change:x", draw);
    }
    export default { render };
    """
    _css = """
    .drag-curve { width: 100%; max-width: 640px; touch-action: none; cursor: grab; }
    .drag-curve polyline { fill: none; stroke: #4c78a8; stroke-width: 3; }
    .drag-curve circle { fill: #d9480f; }
    """
    xs = traitlets.List([]).tag(sync=True)
    ys = traitlets.List([]).tag(sync=True)
    x = traitlets.Float(0.0).tag(sync=True)


@app.function
def f(x):
    return 0.25 * x**4 - 2 * x**2 + 0.7 * x


@app.function
def df(x):
    return x**3 - 4 * x + 0.7


@app.function
def descend(grad, start, lr, steps):
    """Return every point visited, stopping early if the walk blows up."""
    path = [np.asarray(start, dtype=float)]
    for _ in range(steps):
        nxt = path[-1] - lr * grad(path[-1])
        if np.abs(nxt).max() > 1e3:
            break
        path.append(nxt)
    return np.array(path)


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. Drag the ball
    """)
    return


@app.cell(hide_code=True)
def _():
    _xs = np.linspace(-3, 3, 121)
    ball = mo.ui.anywidget(DragOnCurve(xs=_xs.tolist(), ys=f(_xs).tolist(), x=0.4))
    lr = mo.ui.slider(0.01, 0.5, 0.01, value=0.05, label=r"step size $\eta$", show_value=True)
    steps = mo.ui.slider(1, 50, 1, value=30, label="steps", show_value=True)
    mo.vstack([ball, mo.hstack([lr, steps], justify="start")])
    return ball, lr, steps


@app.cell(hide_code=True)
def _(ball, lr, steps):
    path = descend(df, ball.value["x"], lr.value, steps.value)
    _grid = np.linspace(-3, 3, 200)
    _curve = (
        alt.Chart(pd.DataFrame({"x": _grid, "loss": f(_grid)}))
        .mark_line(opacity=0.5)
        .encode(x="x", y="loss")
    )
    _walk = pd.DataFrame({"x": path, "loss": f(path), "step": range(len(path))})
    _walk = _walk[_walk["x"].abs() <= 3]
    _base = alt.Chart(_walk).encode(x="x", y="loss", order="step", tooltip=["step", "x", "loss"])
    _dots = _base.mark_circle(size=70, opacity=1).encode(
        color=alt.Color("step", scale=alt.Scale(scheme="oranges", domainMin=-5), legend=None)
    )
    _trail = _base.mark_line(color="#d9480f", strokeWidth=1)
    if len(path) <= steps.value:
        _verdict = mo.callout("Step too big: the walk flew off the curve.", kind="danger")
    elif abs(df(path[-1])) > 0.05:
        _verdict = mo.callout("Still moving. More steps, or a different step size?", kind="warn")
    elif path[-1] < 0:
        _verdict = mo.callout("Settled in the deepest valley.", kind="success")
    else:
        _verdict = mo.callout("Settled, but in the shallower valley. Drag left.", kind="info")
    mo.vstack([(_curve + _trail + _dots).properties(width=560, height=260), _verdict])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. How big a step is too big?

    Near the bottom, any smooth valley looks like a bowl: $f(x) = \tfrac{a}{2}x^2$.
    """)
    return


@app.cell(hide_code=True)
def _():
    bowl_a = mo.ui.slider(0.5, 4, 0.1, value=2, label="steepness $a$", show_value=True)
    bowl_lr = mo.ui.slider(0.05, 1.5, 0.05, value=0.9, label=r"step size $\eta$", show_value=True)
    proof_step = mo.ui.slider(1, 4, 1, value=1, label="reveal proof", show_value=True)
    mo.hstack([bowl_a, bowl_lr], justify="start")
    return bowl_a, bowl_lr, proof_step


@app.cell(hide_code=True)
def _(bowl_a, bowl_lr):
    _r = 1 - bowl_a.value * bowl_lr.value
    _t = np.arange(13)
    _verdict = "shrinks" if abs(_r) < 1 - 1e-9 else "never settles"
    _bars = (
        alt.Chart(pd.DataFrame({"t": _t, "x": _r**_t}))
        .mark_bar(color="#4c78a8" if abs(_r) < 1 - 1e-9 else "#d9480f")
        .encode(x="t:O", y=alt.Y("x", title="distance from bottom"))
        .properties(width=480, height=180)
    )
    mo.vstack([_bars, mo.md(rf"Each step multiplies $x$ by $1-\eta a = {_r:.2f}$: **{_verdict}**.")])
    return


@app.cell(hide_code=True)
def _(proof_step):
    _lines = [
        r"\text{slope:}\quad f'(x) = a x",
        r"\text{one step:}\quad x_{t+1} = x_t - \eta a x_t = (1 - \eta a)\,x_t",
        r"\text{many steps:}\quad x_t = (1 - \eta a)^t\, x_0",
        r"x_t \to 0 \iff |1 - \eta a| < 1 \iff 0 < \eta < \tfrac{2}{a} \qquad\blacksquare",
    ]
    mo.vstack([proof_step, *[mo.md(f"$${_line}$$") for _line in _lines[: proof_step.value]]])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Two dimensions: the zigzag

    $f(x, y) = \tfrac12 x^2 + \tfrac{k}{2} y^2$. Stretch the valley with $k$. Drag the start point.
    """)
    return


@app.cell(hide_code=True)
def _():
    start_2d = mo.ui.anywidget(
        Slider2D(x=-2.5, y=1.0, width=240, height=240, x_bounds=(-3, 3), y_bounds=(-3, 3))
    )
    stretch = mo.ui.slider(1, 20, 1, value=10, label="stretch $k$", show_value=True)
    lr_2d = mo.ui.slider(0.01, 0.3, 0.01, value=0.18, label=r"step size $\eta$", show_value=True)
    return lr_2d, start_2d, stretch


@app.cell(hide_code=True)
def _(lr_2d, start_2d, stretch):
    _k = stretch.value
    _start = [start_2d.value["x"], start_2d.value["y"]]
    _path = descend(lambda p: p * np.array([1, _k]), _start, lr_2d.value, 40)
    _side = np.linspace(-3, 3, 41)
    _gx, _gy = np.meshgrid(_side, _side)
    _loss = 0.5 * _gx**2 + 0.5 * _k * _gy**2
    _heat = (
        alt.Chart(pd.DataFrame({"x": _gx.ravel(), "y": _gy.ravel(), "loss": np.sqrt(_loss.ravel())}))
        .mark_square(size=90, opacity=1)
        .encode(
            x=alt.X("x", scale=alt.Scale(domain=[-3, 3])),
            y=alt.Y("y", scale=alt.Scale(domain=[-3, 3])),
            color=alt.Color("loss", scale=alt.Scale(scheme="blues"), legend=None),
        )
    )
    _walk = (
        alt.Chart(pd.DataFrame({"x": _path[:, 0], "y": _path[:, 1], "step": range(len(_path))}))
        .mark_line(point=True, color="#d9480f", clip=True)
        .encode(x="x", y="y", order="step")
    )
    _limit = 2 / _k
    _ok = lr_2d.value < _limit
    mo.vstack(
        [
            mo.hstack([stretch, lr_2d], justify="start"),
            mo.hstack(
                [start_2d, (_heat + _walk).properties(width=340, height=340)],
                justify="start",
                align="center",
                wrap=True,
            ),
            mo.callout(
                mo.md(
                    rf"Section 2 again: the steep direction needs $\eta < 2/k = {_limit:.2f}$. "
                    + ("It holds." if _ok else "It fails.")
                ),
                kind="success" if _ok else "danger",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
