# curriculums

Interactive notebooks on machine learning, mathematics, statistics, signal processing, finance and
trading, algorithms, programming languages, software architecture and research papers. High school
math and basic programming are enough to start; anything more is covered by optional refreshers
inside each notebook. The finance notebooks are for education only, not investment advice.

**Read them at <https://armandli.github.io/curriculums/>.** Nothing to install: Python runs in your browser.

## Work on notebooks locally

Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync                                   # create .venv with every package
uv run marimo edit notebooks              # browse and edit notebooks
uv run scripts/build.py                   # build the public site into site/
uv run python -m http.server -d site      # preview it at http://localhost:8000
```

`uv run scripts/build.py gradient` builds only the notebooks whose path contains "gradient".

## Add a notebook

1. Create `notebooks/<subject>/<name>.py`. The subjects are listed in `scripts/build.py`. The
   [gradient descent notebook](notebooks/machine-learning/gradient_descent.py) is a worked example.
2. Start the file with its packages and its entry on the index page:

   ```python
   # /// script
   # requires-python = ">=3.14"
   # dependencies = ["marimo", "numpy"]
   #
   # [tool.curriculum]
   # title = "Bayes' theorem"
   # summary = "One sentence on what the reader will do."
   # runtime = "wasm"
   # ///
   ```

3. Need another package or widget? Run `uv add <package>` and list it in the header too.

### Which runtime?

| `runtime` | Published as | Use it when |
| --- | --- | --- |
| `wasm` (default) | Fully interactive, runs in the visitor's browser | Every package is pure Python or [in Pyodide](https://pyodide.org/en/stable/usage/packages-in-pyodide.html) |
| `static` | A snapshot of the outputs; Python controls do nothing | It needs PyTorch, a GPU, or a long computation |

Static notebooks are built in their own environment from their header, so packages such as `torch`
don't need `uv add`. Use `uv run marimo edit --sandbox <notebook>` to edit them.

## Publishing

Every push to `main` checks, builds and publishes the site with GitHub Actions. Pull requests are
checked and built only. A notebook with a failing cell stops the publish.

One-time setup: in the GitHub repository, set **Settings → Pages → Source** to **GitHub Actions**.
