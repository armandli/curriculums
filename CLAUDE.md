# Curriculums

Public educational marimo notebooks on machine learning, math, statistics, finance and trading, and
computer science, published to GitHub Pages. See README.md for the commands,
the notebook header and the `wasm`/`static` runtimes.

## Content rules

- Assume only high school math and basic programming. Put anything else the notebook relies on in
  an "Optional refresher: ..." `mo.accordion` near the top.
- Teach through interaction, visuals and proofs. Keep text to a sentence or two per idea.
- Reveal proofs step by step, next to something the reader can manipulate.
- Hide code (`hide_code=True`) except where the code itself is the lesson.
- Finance notebooks teach how things work, never what to buy or sell. Use synthetic data, or public
  data whose license allows republishing, and say which.
- Paper notebooks link the paper and explain its core idea on a toy example.

## Technical rules

- Manage packages with `uv` only (`uv add`, never pip). Also list them in the notebook's header.
- Prefer `runtime = "wasm"`. PyTorch, threads and subprocesses don't work in the browser.
- Notebooks must be self-contained: they can't import local modules once published. Define custom
  anywidgets inside the notebook. Check `wigglystuff` for an existing widget first.
- Python stays at the version in the browser runtime (Pyodide); recheck it when upgrading marimo.

## Before finishing

```bash
uv run ruff check notebooks scripts
uv run marimo check --strict notebooks
uv run scripts/build.py <name>
```

Then serve `site/` and try the controls in a browser: a successful build doesn't prove that every
package loads in Pyodide.
