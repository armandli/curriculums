# Widgets

Everything here is installed and works in the published (Pyodide) build. Also list what you use in
the notebook's own header. Wrap each widget in `mo.ui.anywidget(...)`, except `mo.ui.*`, which is
marimo's own. `help(<class>)` shows arguments and examples.

## Which one?

| The reader should | Use | From |
| --- | --- | --- |
| drag a point or vector | `Slider2D`, `ChartPuck` (on a matplotlib chart) | `wigglystuff` |
| shape a probability distribution by dragging its mean and spread | `Normal`, `Beta`, `Gamma`, `StudentT`, ... | `modist` |
| draw a dataset to fit, cluster or classify | `ScatterWidget` | `drawdata` |
| draw a histogram or a set of bars | `BarWidget(x_labels=[...])` | `drawdata` |
| play and scrub a process over time | `PlaySlider` | `wigglystuff` |
| step through a derivation | `FormulaAnimation` | `wigglystuff` |
| drag the numbers inside a formula | `TangleLatex`, `FormulaDAG` | `wigglystuff` |
| build or inspect a graph | `EdgeDraw`, `GraphWidget` | `wigglystuff` |
| edit a matrix | `mo.ui.matrix` | marimo |
| turn a 3D scene | `ThreeWidget` | `wigglystuff` |
| rank or reorder | `SortableList` | `wigglystuff` |
| predict what code prints, then check | `PredictThenCheckWidget` | `marimo_learn` |
| put the steps of an algorithm or proof in order | `OrderingWidget` | `marimo_learn` |
| pair terms with meanings or pictures | `MatchingWidget` | `marimo_learn` |
| connect the lesson's ideas themselves | `ConceptMapWidget` | `marimo_learn` |
| answer one question | `MultipleChoiceWidget`, `NumericEntryWidget` | `marimo_learn` |
| do something else to the picture itself | write a custom widget, see below | |

Layout: give `EdgeDraw` its own row, because it pushes a neighbour in `mo.hstack` off the page.
`ThreeWidget` points are tiny by default, so set each point's `size`.

## Reading values

`.value` is a dict of everything the widget syncs:

```python
normal.value  # {"mu": 0.0, "sigma": 1.0}; Beta gives alpha and beta
draw.value["data"]  # drawn points, a list of dicts; empty until the reader draws
_answer = order.value["value"]  # quiz widgets: None until answered
_correct = _answer is not None and _answer["correct"]  # OrderingWidget, ConceptMapWidget
```

Before relying on another key, print `.value` after using the widget. Handle the empty and `None`
states: every reader starts there.

`marimo_learn` shows plain text only: LaTeX and Markdown appear as raw characters, so put formulas
in an `mo.md` above. The answers are visible in the page source, which is fine for self-checks.

`ConceptMapWidget` makes a good last exercise, using the same ideas and link phrases as the map at
the top:

```python
ConceptMapWidget(
    "Connect the ideas from this lesson",
    ["prior", "evidence", "posterior"],
    ["updates to", "reweights"],
    [
        {"from": "prior", "to": "posterior", "label": "updates to"},
        {"from": "evidence", "to": "prior", "label": "reweights"},
    ],
)
```

## Custom widgets

Write one whenever the best interaction is with the idea itself and nothing above does it: folding
a tree, swapping array cells, rotating a vector and seeing its projection, routing packets.
Define it in the notebook with `@app.class_definition(hide_code=True)`; `Levels` in
`muon_optimizer.py` (with the shared `BASE` and `BASE_CSS`) is a complete example, and the `marimo-anywidget` skill has the details.

- Do the drawing and dragging in JavaScript, and sync only the few values Python needs.
- Python computes, the widget displays: keep the maths being taught in Python, in one place.
- Use pointer events with `setPointerCapture` (mouse and touch), `touch-action: none`, and arrow
  keys on a focusable element.
- Redraw on `model.on("change:...")`, so that Python can also move the widget, and return a cleanup
  function that removes listeners, timers and animation frames.
- Plain SVG or canvas, with no CDN imports. Make it readable on light and dark backgrounds.
- `check_page.py` can't drag. Give the widget arrow keys and test those in the browser, and test
  the Python side by calling it with extreme values.

## Another package?

Look on PyPI and in the [anywidget gallery](https://anywidget.dev/en/community/) only when neither
the table nor a small custom widget is enough. It must have a pure Python wheel (`py3-none-any`),
only dependencies that are pure Python or in Pyodide, a permissive license and recent releases.
Then `uv add` it, confirm with `check_page.py` that it works, and add it to the table.

Tried and left out: `anywidget-graph`, `anywidget-vector`, `p5widget` and
`jupyter-anywidget-graphviz` overlap with the widgets above.
