# Lesson patterns

Recipes that work in the published (Pyodide) build. Put imports in `with app.setup:` and add
`hide_code=True` to each cell. To choose or write a widget, see [WIDGETS.md](WIDGETS.md).

## Contents

- Concept map
- Refresher
- Proof next to a picture
- How the formulas connect
- Sample code
- Challenge
- Pitfalls

## Concept map

Number the ideas like the sections and label every arrow.

```python
mo.mermaid("""
graph LR
    A["1. Count people"] -->|"keep only some"| B["2. Conditional probability"]
    B -->|"count the overlap twice"| C["3. Bayes' rule"]
""")
```

## Refresher

Collapsed by default. Define its controls in an earlier cell, without displaying them there.

```python
mo.accordion(
    {
        "Optional refresher: what is a fraction of a group?": mo.vstack(
            [mo.md("One sentence."), refresher_slider, refresher_chart]
        ),
        "Optional refresher: sums with Σ": mo.md(r"$\sum_{i=1}^{3} i = 1 + 2 + 3$"),
    }
)
```

## Proof next to a picture

The proof's current step drives the picture, so each line of algebra has something to point at.
Create the widget in one cell:

```python
proof = mo.ui.anywidget(
    FormulaAnimation(
        steps=[
            {"tex": r"P(A \cap B) = P(A \mid B)\,P(B)", "note": "definition"},
            {"tex": r"P(A \cap B) = P(B \mid A)\,P(A)", "note": "same overlap, other side"},
            {"tex": r"P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}", "note": "divide by P(B)"},
        ],
        height=260,
    )
)
```

Use its step in another:

```python
_step = proof.value["step"]  # starts at 0
_chart = draw_people(highlight=["B", "A", "both"][min(_step, 2)])
mo.hstack([proof, _chart], widths=[3, 2])
```

`step` goes up to `len(steps)`, one past the last line, because a final spotlight frame repeats
the result. Clamp it as above, or pass `spotlight=False`.

If all the earlier lines must stay visible, reveal them with a slider. Create it in one cell:

```python
proof_step = mo.ui.slider(1, 3, 1, value=1, label="reveal proof", show_value=True)
```

Show the lines in another:

```python
_lines = [
    r"\text{slope:}\quad f'(x) = a x",
    r"\text{one step:}\quad x_{t+1} = x_t - \eta a x_t = (1 - \eta a)\,x_t",
    r"\text{after } t \text{ steps:}\quad x_t = (1 - \eta a)^t\,x_0",
]
mo.vstack([proof_step, *[mo.md(f"$${_line}$$") for _line in _lines[: proof_step.value]]])
```

## How the formulas connect

`FormulaDAG` draws an arrow from each formula to where it is used. Good for the closing section.

```python
mo.ui.anywidget(
    FormulaDAG(
        {
            "joint": r"J = P(B \mid A)\,P(A)",
            "total": r"T = \use{joint} + P(B \mid \bar A)\,P(\bar A)",
            "bayes": r"P(A \mid B) = \frac{\use{joint}}{\use{total}}",
        }
    )
)
```

`\tangle{name}` puts a draggable number in a formula; see `help(wigglystuff.FormulaDAG)`.

## Sample code

The published page never shows a cell's code, even without `hide_code=True`. Display it on purpose.

**Short snippet and its result**: `mo.show_code(result)` as the last line shows the cell's code
below its output. For code that isn't run, use a fenced block in `mo.md`.

**Step through an algorithm.** `trace` records the real run, so the highlighted line and the
variables always match the code. Define both helpers with `@app.function(hide_code=True)`, and
import `html`, `sys` and `from textwrap import dedent` in the setup cell.

```python
def trace(source, call, limit=2000):
    """Run `call` after `source`; return [(line, locals)] and the result."""
    frames, scope, steps = [], {}, 0

    def tracer(frame, event, arg):
        nonlocal steps
        if frame.f_code.co_filename != "<lesson>":
            return None
        if event == "line":
            steps += 1
            if steps > limit:
                raise RuntimeError(f"stopped after {limit} steps: endless loop?")
            if frame.f_code.co_name != "<module>":
                state = {k: repr(v) for k, v in frame.f_locals.items()}
                frames.append((frame.f_lineno, state))
        return tracer

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        exec(compile(source, "<lesson>", "exec"), scope)  # noqa: S102
        result = eval(call, scope)
    finally:
        sys.settrace(previous)
    return frames, result


def show_lines(source, current):
    """Render source code with one line highlighted."""
    rows = [
        f'<div style="padding:0 8px;{"background:#d9480f33" if n == current else ""}">'
        f"{html.escape(line) or '&nbsp;'}</div>"
        for n, line in enumerate(source.strip("\n").split("\n"), 1)
    ]
    return mo.Html(f'<pre style="line-height:1.6;margin:0">{"".join(rows)}</pre>')
```

Keep the code in one string: it is what gets displayed, run and tested. Indent it with the cell and
use `dedent`, because marimo strips the cell's indentation even inside strings.

```python
@app.cell(hide_code=True)
def _():
    SEARCH = dedent("""
        def search(items, target):
            low, high = 0, len(items) - 1
            ...
    """).strip()
    frames, found = trace(SEARCH, "search([1, 3, 4, 7, 9, 12, 15], 12)")
    step = mo.ui.slider(0, len(frames) - 1, label="step", show_value=True)
    return SEARCH, frames, step


@app.cell(hide_code=True)
def _(SEARCH, frames, step):
    _line, _locals = frames[step.value]  # the state just before this line runs
    mo.vstack([step, mo.hstack([show_lines(SEARCH, _line), draw_state(_locals)])])
    return
```

`draw_state` is yours to write: draw the data structure, not a dump of the variables.

**Let the reader write it.** Create
`editor = mo.ui.code_editor(STARTER, language="python", debounce=True)` in one cell, and test it in
another. Run it through `trace`: its step limit stops endless loops, which would freeze the page.

```python
try:
    _ok = all(trace(editor.value, f"double({n})")[1] == 2 * n for n in range(5))
    _message = "All tests pass." if _ok else "Not yet: double(3) should be 6."
except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
    _ok, _message = False, f"{type(error).__name__}: {error}"
mo.callout(_message, kind="success" if _ok else "warn")
```

## Challenge

Check the reader's state, not a typed answer.

```python
_solved = abs(posterior - 0.5) < 0.02
mo.callout(
    mo.md("Solved: a rare disease needs a very specific test." if _solved
          else "Make a positive test mean a 50% chance of being sick."),
    kind="success" if _solved else "info",
)
```

## Pitfalls

- A cell can't read `.value` of a control it creates. Create it in one cell and use it in another.
- A failed cell leaves a silent gap on the published page. Handle division by zero, empty
  selections and overflow at the ends of every range.
- Keep each update under about 0.2 s: Pyodide is slower than local Python. Precompute what doesn't
  depend on the control.
- Seed random numbers, so the text next to a picture stays true.
- `FormulaAnimation`, `FormulaDAG` and `ManimWeb` load code from a CDN, so they need a connection.
- Use raw strings (`r"..."`) for LaTeX.
