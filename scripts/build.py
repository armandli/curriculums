"""Build the public site: export every notebook, then write an index page.

    uv run scripts/build.py              # build everything into site/
    uv run scripts/build.py gradient     # only notebooks whose path contains "gradient"

Each notebook declares its catalogue entry in its PEP 723 header, see README.md.
"""

import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"
SITE = ROOT / "site"
WORKERS = min(4, os.cpu_count() or 1)

# Folder name -> heading, in the order shown on the index page.
SUBJECTS = {
    "mathematics": "Mathematics",
    "statistics": "Statistics",
    "machine-learning": "Machine learning basics",
    "training-neural-networks": "Training neural networks",
    "transformer-architecture": "Transformer architecture",
    "language-models": "Language models",
    "generative-models": "Generative models",
    "vision-and-multimodal": "Vision and multimodal models",
    "reinforcement-learning": "Reinforcement learning",
    "signal-processing": "Signal processing",
    "finance": "Finance and trading",
    "algorithms": "Algorithms",
    "programming-languages": "Programming languages",
    "software-architecture": "Software architecture",
    "papers": "Research papers",
}
# Lessons once published under machine-learning/. Their old addresses redirect to the new ones.
MOVED_FROM_MACHINE_LEARNING = {
    "activation_functions",
    "autoencoders_and_vaes",
    "deep_q_networks",
    "diffusion_ddpm_ddim",
    "diffusion_language_models",
    "embedding_models",
    "flash_attention",
    "flow_matching_reflow",
    "kv_cache_optimization",
    "linear_attention_and_ttt",
    "looped_transformers",
    "lora_and_qlora",
    "mixed_precision_training",
    "monte_carlo_tree_search",
    "muon_optimizer",
    "policy_gradients_to_ppo",
    "post_training",
    "segment_anything",
    "system_1_decision_models",
    "tokenization",
}
RUNTIMES = {"wasm": "Interactive", "static": "Read only"}


def read_metadata(notebook: Path) -> dict:
    """Return the validated [tool.curriculum] table of a notebook."""
    where = notebook.relative_to(ROOT)
    header = re.search(
        r"^# /// script\n(?P<body>(?:#(?: .*)?\n)+?)# ///$",
        notebook.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    if not header:
        sys.exit(f"{where}: missing the '# /// script' header")
    body = "".join(line[2:] or "\n" for line in header["body"].splitlines(keepends=True))
    meta = tomllib.loads(body).get("tool", {}).get("curriculum", {})
    for key in ("title", "summary"):
        if not meta.get(key):
            sys.exit(f"{where}: [tool.curriculum] needs a {key}")
    meta.setdefault("runtime", "wasm")
    if meta["runtime"] not in RUNTIMES:
        sys.exit(f"{where}: runtime must be one of {', '.join(RUNTIMES)}")
    return meta


def find_notebooks() -> list[tuple[Path, dict]]:
    found = []
    for path in sorted(NOTEBOOKS.rglob("*.py")):
        relative = path.relative_to(NOTEBOOKS)
        if len(relative.parts) != 2 or relative.parts[0] not in SUBJECTS:
            sys.exit(
                f"notebooks/{relative}: expected notebooks/<subject>/<name>.py, "
                f"with <subject> one of {', '.join(SUBJECTS)}"
            )
        found.append((path, read_metadata(path)))
    return found


def export(notebook: Path, runtime: str, out_dir: Path) -> subprocess.CompletedProcess:
    # Both commands run the notebook, and fail if any cell raises.
    out = out_dir / f"{notebook.stem}.html"
    command = [sys.executable, "-m", "marimo", "-y", "export"]
    if runtime == "wasm":
        command += ["html-wasm", str(notebook), "-o", str(out), "--mode", "run", "--execute"]
    else:
        # The sandbox installs the notebook's own dependencies, e.g. torch.
        command += ["html", str(notebook), "-o", str(out), "--sandbox"]
    return subprocess.run(command, check=False, cwd=ROOT, text=True, capture_output=True)


def render_index(entries: list[tuple[Path, dict]]) -> str:
    sections = []
    for folder, heading in SUBJECTS.items():
        cards = [
            f'<li><a href="{folder}/{path.stem}.html"><h3>{html.escape(meta["title"])}</h3>'
            f"<p>{html.escape(meta['summary'])}</p>"
            f"<small>{RUNTIMES[meta['runtime']]}</small></a></li>"
            for path, meta in entries
            if path.parent.name == folder
        ]
        if cards:
            sections.append(f"<section><h2>{heading}</h2><ul>{''.join(cards)}</ul></section>")
    template = (ROOT / "scripts" / "index.html").read_text(encoding="utf-8")
    return template.replace("<!-- NOTEBOOKS -->", "\n".join(sections))


def write_redirects(entries: list[tuple[Path, dict]]) -> None:
    for path, meta in entries:
        if path.stem not in MOVED_FROM_MACHINE_LEARNING or path.parent.name == "machine-learning":
            continue
        target = f"../{path.parent.name}/{path.stem}.html"
        old = SITE / "machine-learning" / f"{path.stem}.html"
        old.parent.mkdir(parents=True, exist_ok=True)
        old.write_text(
            f'<!doctype html><meta charset="utf-8"><title>{html.escape(meta["title"])}</title>'
            f'<link rel="canonical" href="{target}"><meta http-equiv="refresh" content="0; url={target}">'
            f'<p>This lesson has moved: <a href="{target}">{html.escape(meta["title"])}</a></p>\n',
            encoding="utf-8",
        )


def main() -> None:
    wanted = sys.argv[1:]
    entries = [
        (path, meta)
        for path, meta in find_notebooks()
        if not wanted or any(word in str(path.relative_to(NOTEBOOKS)) for word in wanted)
    ]
    if not entries:
        sys.exit("No notebooks matched.")

    shutil.rmtree(SITE, ignore_errors=True)
    failures = 0
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(WORKERS) as pool:
        jobs = []
        for number, (path, meta) in enumerate(entries):
            # Separate folders keep parallel exports from writing the same asset files.
            out_dir = Path(tmp) / str(number)
            out_dir.mkdir()
            jobs.append((path, out_dir, pool.submit(export, path, meta["runtime"], out_dir)))
        for path, out_dir, job in jobs:
            result = job.result()
            ok = result.returncode == 0 and (out_dir / f"{path.stem}.html").exists()
            print("ok  " if ok else "FAIL", path.relative_to(ROOT), flush=True)
            if ok:
                # Notebooks of one subject share a single copy of marimo's assets.
                shutil.copytree(
                    out_dir,
                    SITE / path.parent.name,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("CLAUDE.md"),
                )
            else:
                failures += 1
                print(result.stdout, result.stderr, sep="\n", flush=True)
    if failures:
        sys.exit(f"{failures} notebook(s) failed to export.")

    (SITE / "index.html").write_text(render_index(entries), encoding="utf-8")
    write_redirects(entries)
    (SITE / ".nojekyll").touch()
    print(f"Built {len(entries)} notebook(s) into {SITE.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
