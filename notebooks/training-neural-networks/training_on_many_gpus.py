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
# title = "Training one model on many GPUs: how to cut the work"
# summary = "Share out the examples, the layers or the inside of each layer, see what the GPUs must send each other, let a program plan the mix, send fewer bytes, and survive the failures that stop thousands of GPUs."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Training one model on many GPUs")

with app.setup:
    import sys
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = computing, orange = sending, green = finished,
    # purple = what you choose (or your GPU), red = lost or doesn't fit, grey = waiting or others.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { work: "#2f7fe0", send: "#e8650a", good: "#15a88a", now: "#a44bb3", bad: "#e0442e" };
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
    // Run `tick` on a timer until it returns false. Returns a stop function.
    const loop = (tick, ms) => { let id = setInterval(() => { if (tick() === false) stop(); }, ms); const stop = () => { clearInterval(id); id = 0; }; return stop; };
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
    .pg .handle:focus { outline: 2px solid #a44bb3; outline-offset: 2px; }
    .pg .knobs { display: flex; flex-wrap: wrap; gap: 6px 22px; margin: 4px 0 8px; }
    .pg .knobs label { display: flex; align-items: center; gap: 7px; }
    .pg .knobs input { width: 120px; accent-color: #a44bb3; }
    .pg .knobs b { min-width: 44px; font-variant-numeric: tabular-nums; }
    .pg button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .pg button[aria-pressed=true] { background: #a44bb333; border-color: #a44bb3; }
    .pg button:disabled { opacity: .35; cursor: default; }
    .pg .bar { display: flex; flex-wrap: wrap; gap: 7px; margin: 4px 0 8px; align-items: center; }
    .pg .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; }
    """

    # Helpers, and a cost model for one training step. t, p, d: cut the width, layers and batch.
    COST = r"""
    const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));
    const total = (a, f) => a.reduce((s, v) => s + f(v), 0);
    const panel = (title, ...nodes) => { const d = div(""), b = document.createElement("b"); b.textContent = title; b.style.cssText = "display:block;margin-bottom:4px"; d.append(b, ...nodes); return d; };
    const choose = (model, key, list) => list.map(([v, t]) => [v, button(t, () => { model.set(key, v); model.save_changes(); })]);
    const press = (list, now) => list.forEach(([v, b]) => b.setAttribute("aria-pressed", v === now));
    const whole = v => Math.round(v).toLocaleString("en");
    const gb = v => v >= 1e12 ? (v / 1e12).toPrecision(3) + " TB" : v >= 1e10 ? Math.round(v / 1e9) + " GB" : (v / 1e9).toPrecision(2) + " GB";
    const NETS = { "8B": { N: 8e9, L: 32, h: 4096 }, "70B": { N: 70e9, L: 80, h: 8192 }, "405B": { N: 405e9, L: 126, h: 16384 } };
    const SEQ = 8192, BATCH = 2048, SPEED = 5e14, FAST = 4e11, SLOW = 5e10, MEMORY = 80e9, SLICES = 4;
    // Tries the small choices (piece size, keep or re-fetch weights, store or recompute) and returns the fastest that fits.
    const plan = (net, G, t, p, box, fit = true, squeeze = 1) => { const d = G / (t * p), { N, L, h } = net; if (d < 1) return { bad: "gpus" }; if (p > L) return { bad: "layers" }; if (d > BATCH) return { bad: "batch" };
      const b = BATCH / d, act = h * SEQ, mine = N / (t * p), wire = n => n <= box ? FAST : SLOW, ideal = 6 * N * BATCH * SEQ / (G * SPEED); let best = null;
      for (let u = 1; u <= b; u *= 2) for (const keep of [true, false]) for (const store of [true, false]) { const M = b / u, flying = p > 1 ? Math.min(M, p) : 1, v = p > 1 ? Math.min(SLICES, Math.floor(L / p)) : 1;
        const memory = 16 * N / G + (keep ? (d > 1 ? 4 * mine : 0) : 4 * N / L / t) + (store ? 34 : 2) * act * u * L / p * flying / t + (store ? 0 : 34 * act * u / t);
        const again = store ? 0 : ideal / 3, width = t > 1 ? 16 * L / p * (t - 1) / t * act * b / wire(t) : 0, wait = p > 1 ? (ideal + again + width) * (p - 1) / (M * v) : 0;
        const hand = p > 1 ? 4 * v * act * b / t / wire(t * p) : 0, sync = d > 1 ? (keep ? 2 : 3 * M) * 2 * mine / wire(G) / squeeze : 0, time = ideal + again + width + wait + hand + sync;
        const r = { t, p, d, ideal, again, width: width + hand, wait, sync, time, memory, useful: ideal / time, fits: memory <= MEMORY };
        if (!best || (fit && r.fits !== best.fits ? r.fits : fit && !r.fits ? memory < best.memory : time < best.time)) best = r; }
      return best; };
    // Failures: one per GAP GPU-hours. Each way of repairing: hours to save, hours to restart.
    const GAP = 5e4, REPAIR = { "By hand": [5 / 60, 1], "Automatic": [.5 / 60, 5 / 60], "Copies in other machines' memory": [1 / 3600, 2 / 60] };
    const alive = (M, T, s, R) => T / ((M + R) * (Math.exp((T + s) / M) - 1));
    const bestSave = (M, s, R) => range(240, i => .002 * 1.05 ** i).map(T => [T, alive(M, T, s, R)]).reduce((a, b) => b[1] > a[1] ? b : a);
    """

    CODE = r'''
    """Cutting training work across GPUs, played through on one machine, with numpy only."""

    import math

    import numpy as np


    def ring_all_reduce(pieces):
        """Add up one array per GPU. Each GPU only ever sends to its right neighbour."""
        n = len(pieces)
        data = [np.array_split(np.array(p, float), n) for p in pieces]
        for step in range(n - 1):  # collect: after this, GPU g holds the full sum of piece g + 1
            sent = [data[g][(g - step) % n].copy() for g in range(n)]
            for g in range(n):
                data[(g + 1) % n][(g - step) % n] += sent[g]
        for step in range(n - 1):  # hand out: pass the finished pieces on
            sent = [data[g][(g + 1 - step) % n].copy() for g in range(n)]
            for g in range(n):
                data[(g + 1) % n][(g + 1 - step) % n] = sent[g]
        return [np.concatenate(d) for d in data]


    def batch_cut(x, y, w, gpus):
        """Data parallel: every GPU has all of w, but only some examples."""
        sums = [
            2 * xs.T @ (xs @ w - ys)
            for xs, ys in zip(np.array_split(x, gpus), np.array_split(y, gpus), strict=True)
        ]
        return ring_all_reduce(sums)[0] / len(x)


    def width_cut(x, w1, w2, gpus):
        """Tensor parallel: w1 by columns, w2 by rows, so the GPUs talk only once."""
        parts = zip(np.array_split(w1, gpus, axis=1), np.array_split(w2, gpus, axis=0), strict=True)
        shares = [np.maximum(x @ a, 0) @ b for a, b in parts]
        return ring_all_reduce([s.ravel() for s in shares])[0].reshape(len(x), -1)


    def layer_cut(stages, pieces, forward=1, backward=2):
        """Pipeline: go back early, so stage s holds at most stages - s pieces.

        Returns a list of (stage, piece, kind, start, end), with kind F or B.
        """
        free, done, plan = [0.0] * stages, {}, []
        todo = {(s, m, k) for s in range(stages) for m in range(pieces) for k in "FB"}

        def ready(job):
            s, m, k = job
            before = [(s, m - 1, k)] if m else []
            if k == "F":
                before += [(s - 1, m, "F")] if s else []
                before += [(s, m - stages + s, "B")] if m >= stages - s else []  # make room first
            else:
                before += [(s, m, "F")] + ([(s + 1, m, "B")] if s < stages - 1 else [])
            return max([free[s]] + [done[b] for b in before]) if all(b in done for b in before) else None

        while todo:
            start, _, job = min((t, j[2] == "F", j) for j in todo if (t := ready(j)) is not None)
            s, m, k = job
            done[job] = free[s] = start + (forward if k == "F" else backward)
            plan.append((s, m, k, start, done[job]))
            todo.remove(job)
        return plan


    def balance(costs, gpus):
        """Planner: where to cut a line of layers so that the slowest GPU has the least work."""
        layers = len(costs)
        if not 1 <= gpus <= layers:
            raise ValueError("every GPU needs at least one layer")
        before = np.concatenate([[0], np.cumsum(costs)])
        best = {(k, 1): (before[k], []) for k in range(1, layers + 1)}
        for p in range(2, gpus + 1):
            for k in range(p, layers + 1):
                tries = ((max(best[j, p - 1][0], before[k] - before[j]), j) for j in range(p - 1, k))
                time, j = min(tries)
                best[k, p] = time, [*best[j, p - 1][1], j]
        time, cuts = best[layers, gpus]
        return float(time), cuts


    def squeeze(gradient, rest, bits=4):
        """Round to a few bits. Returns what to send and the rest, to be added next time."""
        wanted = np.asarray(gradient, float) + rest
        levels = 2 ** (bits - 1) - 1
        step = np.abs(wanted).max(initial=0) / levels or 1.0  # one shared scale, sent along
        sent = np.round(wanted / step) * step
        return sent, wanted - sent


    def save_every(hours_to_save, hours_between_failures):
        """The time between saves that loses the least work."""
        return math.sqrt(2 * hours_to_save * hours_between_failures)


    if __name__ == "__main__":
        rng = np.random.default_rng(0)
        x, y, w = rng.normal(size=(12, 5)), rng.normal(size=12), rng.normal(size=5)
        alone = 2 * x.T @ (x @ w - y) / len(x)
        print("batch cut, same gradient:", np.allclose(batch_cut(x, y, w, 4), alone))
        w1, w2 = rng.normal(size=(5, 8)), rng.normal(size=(8, 5))
        print("width cut, same output:  ", np.allclose(width_cut(x, w1, w2, 4), np.maximum(x @ w1, 0) @ w2))
        for pieces in (1, 4, 16):
            end = max(job[4] for job in layer_cut(4, pieces))
            print(f"layer cut, 4 stages, {pieces:2} pieces: busy {3 * pieces / end:.0%}")
        print("planner:", balance([1, 1, 2, 2, 4, 7, 3, 3, 2, 5, 6, 4], 4))
        goal, moved, rest = np.zeros(5), np.zeros(5), np.zeros(5)
        for _ in range(100):
            gradient = rng.normal(0.1, 1, size=5)
            sent, rest = squeeze(gradient, rest, bits=3)
            goal, moved = goal + gradient, moved + sent
        print("3 bits, 100 steps: only the last rest is missing:", np.allclose(goal - moved, rest))
        print(f"16,384 GPUs, 30 seconds to save: every {60 * save_every(30 / 3600, 50_000 / 16_384):.0f} minutes")
    '''
    CODE = dedent(CODE).strip() + "\n"

    TORCH_CODE = r'''
    """Train a small model with a width cut (tensor parallel) and a batch cut (FSDP) at once.

    Four GPUs:                 torchrun --nproc_per_node 4 train_parallel.py
    Four processes, no GPU:    torchrun --nproc_per_node 4 train_parallel.py --cpu
    """

    import os
    import sys

    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module


    class Block(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.norm = nn.LayerNorm(width)
            self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

        def forward(self, x):
            return x + self.down(nn.functional.gelu(self.up(self.norm(x))))


    def main():
        device = "cpu" if "--cpu" in sys.argv else "cuda"
        if device == "cuda":
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("gloo" if device == "cpu" else "nccl")
        width_gpus = 2  # keep this within one box of fast cables
        mesh = init_device_mesh(
            device, (dist.get_world_size() // width_gpus, width_gpus), mesh_dim_names=("batch", "width")
        )

        torch.manual_seed(0)  # the same starting weights everywhere
        model = nn.Sequential(*(Block(32) for _ in range(4))).to(device)
        for block in model:
            # 1. Cut each layer: columns first, then rows, so the GPUs talk once per block.
            parallelize_module(block, mesh["width"], {"up": ColwiseParallel(), "down": RowwiseParallel()})
            # 2. Share out what is left of weights, gradients and optimizer states.
            fully_shard(block, mesh=mesh["batch"])
        fully_shard(model, mesh=mesh["batch"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)  # after sharding, not before

        # GPUs that share a layer must see the same examples: seed by batch position, not by rank.
        data = torch.Generator().manual_seed(100 + mesh["batch"].get_local_rank())
        for step in range(60):
            x = torch.randn(64, 32, generator=data).to(device)
            loss = ((model(x) - x.flip(-1)) ** 2).mean()  # learn to reverse the input
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if step % 20 == 0 or step == 59:
                mean = loss.detach().clone()
                dist.all_reduce(mean)  # the loss of all GPUs together
                if dist.get_rank() == 0:
                    print(f"step {step:2}: loss {mean.item() / dist.get_world_size():.3f}", flush=True)
        dist.destroy_process_group()


    if __name__ == "__main__":
        main()
    '''
    TORCH_CODE = dedent(TORCH_CODE).strip() + "\n"


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def run_reader_code(source, name, calls, limit=20000):
    """Run the reader's function on each set of arguments; stops endless loops."""
    scope, steps = {}, 0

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
    """The lines of cuts.py from one definition to another."""
    return CODE[CODE.index(start) : CODE.index(end) if end else None].strip()


@app.class_definition(hide_code=True)
class TooBig(anywidget.AnyWidget):
    """How many GPUs it takes just to hold a model while it trains."""

    _esm = (
        BASE
        + COST
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 232" }), say = div("say"), PARTS = [["weights", 2], ["gradients", 2], ["exact weights", 4], ["momentum", 4], ["spread", 4]];
      const [kn, show] = knobs(model, [["size", "Model size", 9, 12, .1, v => { const n = 10 ** (v - 9); return n >= 999 ? "1 trillion" : (n < 10 ? n.toFixed(1) : n.toFixed(0)) + " billion weights"; }]]); box.append(kn, svg, say); el.append(box);
      const draw = () => { show(); svg.replaceChildren(); const N = 10 ** model.get("size"), need = 16 * N, G = Math.max(1, Math.ceil(need / MEMORY - 1e-9)); let x = 0;
        svg.append(make("text", { x: 0, y: 14 }, "bytes for every weight: 16"));
        PARTS.forEach(([n, b], i) => { const w = b / 16 * 736; svg.append(make("rect", { x: x + 1, y: 22, width: w - 2, height: 42, rx: 4, fill: C.work, "fill-opacity": .35 + .12 * i }), make("text", { x: x + w / 2, y: 40, "text-anchor": "middle", class: "big" }, b), make("text", { x: x + w / 2, y: 56, "text-anchor": "middle" }, n)); x += w; });
        const col = 25, s = 24, w = 736 / col; svg.append(make("text", { x: 0, y: 90 }, `${G === 1 ? "1 GPU" : G + " GPUs"} of 80 GB to hold it:`));
        range(G, i => { const X = i % col * w + 1, Y = 98 + Math.floor(i / col) * 16, full = Math.min(1, need / MEMORY - i); svg.append(make("rect", { x: X, y: Y, width: w - 4, height: 12, rx: 2, fill: "#8a8f98", "fill-opacity": .25 }), make("rect", { x: X, y: Y, width: (w - 4) * full, height: 12, rx: 2, fill: C.work })); });
        const years = 6 * N * 15.6e12 / 4e14 / 3.156e7; say.innerHTML = `<b>${gb(need)} before a single text is read.</b> And one GPU would need about ${years < 10 ? years.toFixed(0) : whole(+years.toPrecision(2))} years to read 15.6 trillion tokens once, as Llama 3 405B did.`; };
      return listen(model, ["size"], draw);
    } };
    """
    )
    _css = BASE_CSS
    size = traitlets.Float(11.6).tag(sync=True)


@app.class_definition(hide_code=True)
class Cuts(anywidget.AnyWidget):
    """All the work of one training step, with four directions to cut it."""

    _esm = (
        BASE
        + COST
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 300" }), say = div("say"), CUTS = [["batch", "Cut the batch", "gradients, once per step"], ["layers", "Cut the layers", "what the layers below computed"], ["width", "Cut each layer", "the rest of every layer's numbers, in every layer"], ["tokens", "Cut the text", "what the other words say, in every layer"]];
      const btn = CUTS.map(([k, t]) => [k, button(t, () => { const on = model.get("cuts"); model.set("cuts", on.includes(k) ? on.filter(v => v !== k) : [...on, k]); model.save_changes(); })]); bar.append(...btn.map(b => b[1])); say.style.minHeight = "4.4em"; box.append(bar, svg, say); el.append(box);
      const draw = () => { const on = model.get("cuts"), G = 2 ** on.length, me = model.get("me") % G; btn.forEach(([k, b]) => b.setAttribute("aria-pressed", on.includes(k))); svg.replaceChildren();
        const order = CUTS.map(c => c[0]).filter(k => on.includes(k)), who = at => order.reduce((s, k, i) => s + (at[k] >= 2 ? 2 ** i : 0), 0), W = 150, H = 62;
        range(4, s => svg.append(make("text", { x: 92 + s * (W + 10) + W / 2, y: 12, "text-anchor": "middle" }, "example " + (s + 1)))); range(4, l => svg.append(make("text", { x: 82, y: 18 + (3 - l) * (H + 8) + H / 2 + 4, "text-anchor": "end" }, "layer " + (l + 1))));
        range(4, s => range(4, l => range(4, k => range(4, w => { const g = who({ batch: s, layers: l, tokens: k, width: w }), r = make("rect", { x: 92 + s * (W + 10) + k * W / 4, y: 18 + (3 - l) * (H + 8) + w * H / 4, width: W / 4 - 1.5, height: H / 4 - 1.5, rx: 1.5, fill: g === me ? C.now : "#8a8f98", "fill-opacity": g === me ? .95 : .16 + .5 * g / Math.max(1, G - 1) }); r.style.cursor = "pointer"; r.addEventListener("click", () => { model.set("me", g); model.save_changes(); }); svg.append(r); }))));
        const need = CUTS.filter(c => on.includes(c[0])).map(c => c[2]); say.innerHTML = G === 1 ? "<b>One GPU does everything.</b> Each small box is one word (across) and one part of a layer (down). Press a button to cut." : `<b>${G} GPUs. The purple one does ${G === 2 ? "half" : "1/" + G} of the work.</b> It must receive: ${need.join("; ")}.` + (G === 16 ? " Four cuts at once, as in Llama 3's training on long texts." : ""); };
      return listen(model, ["cuts", "me"], draw);
    } };
    """
    )
    _css = BASE_CSS
    cuts = traitlets.List(["batch"]).tag(sync=True)
    me = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Ring(anywidget.AnyWidget):
    """Add up the gradients of all GPUs: through one server, or around a ring."""

    _esm = (
        BASE
        + COST
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 262" }), say = div("say"), MODES = choose(model, "mode", [["server", "One GPU collects"], ["ring", "Ring"]]); let stop = null;
      const last = () => model.get("mode") === "ring" ? 2 * (model.get("gpus") - 1) : 2, go = v => { model.set("step", clamp(v, 0, last())); model.save_changes(); }, back = button("‹", () => go(model.get("step") - 1)), next = button("Next ›", () => go(model.get("step") + 1)), play = button("Play", () => { if (stop) stop(); go(0); stop = loop(() => { go(model.get("step") + 1); return model.get("step") < last(); }, 700); });
      back.setAttribute("aria-label", "previous step"); bar.append(...MODES.map(m => m[1]), back, next, play); const [kn, show] = knobs(model, [["gpus", "GPUs", 2, 8, 1, v => v]]); box.append(bar, kn, svg, say); el.append(box);
      const draw = () => { show(); const N = model.get("gpus"), ring = model.get("mode") === "ring", T = last(), step = Math.min(model.get("step"), T); press(MODES, model.get("mode")); back.disabled = step === 0; next.disabled = step === T; svg.replaceChildren();
        const W = 700 / N, H = 200 / N, X = g => 20 + g * W, cw = Math.min(W * .62, 120), Y = k => 34 + k * H, mod = v => ((v % N) + N) % N; let have = range(N, g => range(N, () => 1 << g)), sends = [];
        for (let s = 1; s <= step; s++) { const old = have.map(r => [...r]); sends = [];
          if (ring) range(N, g => { const k = s < N ? mod(g - (s - 1)) : mod(g + 1 - (s - N)); sends.push([g, mod(g + 1), k]); have[mod(g + 1)][k] = s < N ? old[mod(g + 1)][k] | old[g][k] : old[g][k]; });
          else range(N, g => { if (g) range(N, k => { if (s === 1) { have[0][k] |= old[g][k]; sends.push([g, 0, k]); } else { have[g][k] = old[0][k]; sends.push([0, g, k]); } }); }); }
        const bits = v => v.toString(2).split("1").length - 1;
        range(N, g => { svg.append(make("text", { x: X(g) + cw / 2, y: 24, "text-anchor": "middle", class: "big" }, "GPU " + (g + 1))); range(N, k => { const c = bits(have[g][k]), done = c === N; svg.append(make("rect", { x: X(g), y: Y(k), width: cw, height: H - 5, rx: 4, fill: done ? C.good : C.work, "fill-opacity": done ? .9 : .15 + .6 * c / N }), make("text", { x: X(g) + cw / 2, y: Y(k) + H / 2 + 2, "text-anchor": "middle", class: "halo" }, c + "/" + N)); }); });
        sends.forEach(([a, b, k]) => { const y = Y(k) + H / 2 - 2; if (ring) { if (b) arrow(svg, X(a) + cw + 2, y, X(b) - 2, y, C.send, 3); else { arrow(svg, X(a) + cw + 2, y, Math.min(738, X(a) + cw + 26), y, C.send, 3); arrow(svg, 0, y, 18, y, C.send, 3); } } else if (k === 0) { const y2 = 236 - 8 * Math.min(a || b, 1); const [p, q] = s2(a, b); arrow(svg, p, y2 + 4, q, y2 + 4, C.send, 2); } });
        function s2(a, b) { return [X(a) + cw / 2, X(b) + cw / 2 + (b ? 0 : 4)]; }
        svg.append(make("text", { x: 20, y: 258 }, `step ${step} of ${T}. Each box: how many GPUs' gradients are already added up in it.`));
        const busy = ring ? 2 * (N - 1) / N : N - 1; say.innerHTML = `<b>${ring ? "Every" : "The busiest"} cable carries ${busy.toFixed(ring ? 2 : 0)} ${busy === 1 ? "copy" : "copies"} of the gradients${ring ? "" : " in, and as many out"}.</b> ` + (ring ? (step === T ? "All boxes are complete, and no GPU worked harder than another." : step >= N - 1 ? "Each GPU now has one complete box. The second lap hands them around." : "All cables work at once, each with a different small piece.") : "Add GPUs, and GPU 1 drowns while the others wait."); };
      const off = listen(model, ["mode", "gpus", "step"], draw); return () => { if (stop) stop(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    mode = traitlets.Unicode("ring").tag(sync=True)
    gpus = traitlets.Int(4).tag(sync=True)
    step = traitlets.Int(2).tag(sync=True)


@app.class_definition(hide_code=True)
class Shards(anywidget.AnyWidget):
    """Stop keeping copies: what each GPU stores in the three stages of ZeRO."""

    _esm = (
        BASE
        + COST
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 240" }), say = div("say"), ST = choose(model, "stage", [[0, "Copy everything"], [1, "Share optimizer notes"], [2, "+ gradients"], [3, "+ weights"]]); bar.append(...ST.map(m => m[1])); say.style.minHeight = "4.4em";
      const [kn, show] = knobs(model, [["size", "Model size", 1, 70, .5, v => v + " billion"], ["gpus", "GPUs", 1, 10, 1, v => 2 ** v]]); box.append(bar, kn, svg, say); el.append(box);
      const draw = () => { show(); const z = model.get("stage"), G = 2 ** model.get("gpus"), n = Math.min(G, 8), P = model.get("size") * 1e9; press(ST, z); svg.replaceChildren(); const parts = [["weights", 2, 3], ["gradients", 2, 2], ["optimizer notes", 12, 1]], W = 640 / n, w = Math.min(70, W * .8), H = 11.5;
        let y = 214; parts.forEach(([name, b, from]) => { const h = b * H; y -= h; svg.append(make("text", { x: 92, y: y + h / 2 + 4, "text-anchor": "end" }, name)); range(n, g => { const x = 104 + g * W; svg.append(make("rect", { x, y: y + 1, width: w, height: h - 2, rx: 2, fill: "#8a8f98", "fill-opacity": .15 })); const cut = z >= from, k = G > 8 ? 16 : G, H2 = cut ? Math.max(1.5, (h - 2) / k) : h - 2; svg.append(make("rect", { x, y: y + 1 + (cut ? g * (h - 2) / k : 0), width: w, height: H2, fill: C.work, "fill-opacity": .9 })); }); });
        range(n, g => svg.append(make("text", { x: 104 + g * W + w / 2, y: 232, "text-anchor": "middle" }, "GPU " + (g + 1)))); if (G > 8) svg.append(make("text", { x: 740, y: 20, "text-anchor": "end" }, `first 8 of ${G}`));
        const each = parts.reduce((s, [, b, from]) => s + b * P / (z >= from ? G : 1), 0), ok = each < MEMORY; say.innerHTML = `<b style="color:${ok ? "inherit" : C.bad}">${gb(each)} on each GPU${ok ? "" : ": more than its 80 GB"}.</b> Sent per step: about ${z === 3 ? 3 : 2} times the weights. ` + ["Every GPU keeps the same 16 bytes per weight. Adding GPUs doesn't help.", "Each GPU updates only its own part of the weights, so only it needs the notes for that part.", "Gradients travel to their owner as soon as they are ready, then they are deleted.", "Each layer's weights are fetched just before use, and dropped after. That costs a third delivery, but memory now shrinks with every GPU."][z]; };
      return listen(model, ["stage", "size", "gpus"], draw);
    } };
    """
    )
    _css = BASE_CSS
    stage = traitlets.Int(0).tag(sync=True)
    size = traitlets.Float(7.5).tag(sync=True)
    gpus = traitlets.Int(6).tag(sync=True)


@app.class_definition(hide_code=True)
class Pipe(anywidget.AnyWidget):
    """A pipeline of GPUs, each with some of the layers."""

    _esm = (
        BASE
        + COST
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 226" }), say = div("say"), WAY = choose(model, "eager", [[false, "All forward, then all back"], [true, "Go back as soon as possible"]]); bar.append(...WAY.map(m => m[1]));
      const [kn, show] = knobs(model, [["stages", "GPUs in the line", 2, 8, 1, v => v], ["pieces", "Cut the batch into pieces", 0, 5, 1, v => 2 ** v]]); box.append(kn, bar, svg, say); el.append(box);
      const run = (P, M, eager) => { const free = Array(P).fill(0), done = {}, out = [], f = 1 / M, b = 2 / M; const F = range(P, () => 0), B = range(P, () => 0);
        for (let left = 2 * P * M; left; left--) { let best = null; for (let s = 0; s < P; s++) { const opt = []; if (F[s] < M && (!eager || F[s] - B[s] < P - s) && (!s || done[`F${s - 1},${F[s]}`] !== undefined)) opt.push(["F", F[s], Math.max(free[s], s ? done[`F${s - 1},${F[s]}`] : 0)]); if (B[s] < M && done[`F${s},${B[s]}`] !== undefined && (eager || F[s] === M) && (s === P - 1 || done[`B${s + 1},${B[s]}`] !== undefined)) opt.push(["B", B[s], Math.max(free[s], done[`F${s},${B[s]}`], s < P - 1 ? done[`B${s + 1},${B[s]}`] : 0)]);
            opt.forEach(([k, m, t]) => { const key = t + (k === "F" ? 1e-7 : 0); if (!best || key < best.key - 1e-12) best = { key, s, k, m, t }; }); }
          const { s, k, m, t } = best, e = t + (k === "F" ? f : b); done[`${k}${s},${m}`] = free[s] = e; (k === "F" ? F : B)[s]++; out.push([s, m, k, t, e]); }
        const first = out.filter(j => j[0] === 0).sort((x, y) => x[3] - y[3]); let hold = 0, most = 0; first.forEach(j => { hold += j[2] === "F" ? 1 : -1; most = Math.max(most, hold); }); return { out, T: Math.max(...free), most }; };
      const draw = () => { show(); press(WAY, model.get("eager")); svg.replaceChildren(); const P = model.get("stages"), M = 2 ** model.get("pieces"), { out, T, most } = run(P, M, model.get("eager")), S = Math.max(T, 3 * P * .5), X = t => 64 + t / (3 * P) * 670, h = 186 / P;
        range(P, s => svg.append(make("text", { x: 56, y: 6 + (P - 1 - s) * h + h / 2 + 2, "text-anchor": "end" }, "GPU " + (s + 1)), make("rect", { x: 64, y: 4 + (P - 1 - s) * h, width: X(T) - 64, height: h - 5, fill: "#8a8f98", "fill-opacity": .22 })));
        out.forEach(([s, m, k, a, b]) => { const w = X(b) - X(a), x = X(a), y = 4 + (P - 1 - s) * h; svg.append(make("rect", { x: x + .5, y, width: Math.max(.8, w - 1), height: h - 5, rx: w > 5 ? 2 : 0, fill: C.work, "fill-opacity": k === "F" ? .55 : 1 })); if (w > 15) svg.append(make("text", { x: x + w / 2, y: y + h / 2 + 2, "text-anchor": "middle", class: "halo" }, m + 1)); });
        svg.append(make("text", { x: 64, y: 212 }, "time →   faint blue: forward,  strong blue: backward,  grey: waiting")); const busy = M / (M + P - 1);
        say.innerHTML = `<b>Busy ${Math.round(100 * busy)}% of the time: ${(P * busy).toFixed(1)} times as fast as one GPU, with ${P} GPUs.</b> GPU 1 must remember ${most} of ${M} ${M === 1 ? "piece" : "pieces"} at once. ` + (M === 1 ? "Without pieces, only one GPU works at a time." : model.get("eager") && most < M ? "Same time, but less to remember: a new piece starts only when an old one is finished." : ""); };
      return listen(model, ["stages", "pieces", "eager"], draw);
    } };
    """
    )
    _css = BASE_CSS
    stages = traitlets.Int(4).tag(sync=True)
    pieces = traitlets.Int(0).tag(sync=True)
    eager = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Split(anywidget.AnyWidget):
    """One layer multiplies its input by a table of weights. Cut the table in two."""

    _esm = (
        BASE
        + COST
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 270" }), say = div("say"), WAY = choose(model, "way", [["whole", "One GPU"], ["columns", "Cut by columns"], ["rows", "Cut by rows"]]); bar.append(...WAY.map(m => m[1])); say.style.minHeight = "4.4em"; box.append(bar, svg, say); el.append(box);
      const x = [2, 1, 3, 1], W = [[1, 0, 2, 1], [3, 1, 0, 2], [0, 2, 1, 1], [1, 4, 0, 2]], s = 38, y = j => total(range(4, i => i), i => x[i] * W[i][j]);
      const draw = () => { press(WAY, model.get("way")); const way = model.get("way"), col = model.get("col"); svg.replaceChildren(); const A = C.now, B = "#8a8f98", mine = (i, j) => way === "whole" ? 1 : way === "columns" ? j < 2 : i < 2;
        const cell = (px, py, v, on, hot, click) => { const g = make("g"); g.append(make("rect", { x: px, y: py, width: s - 3, height: s - 3, rx: 4, fill: on ? A : B, "fill-opacity": hot ? .85 : .3 }), make("text", { x: px + s / 2 - 1.5, y: py + s / 2 + 4, "text-anchor": "middle", class: "big" }, v)); if (click) { g.style.cursor = "pointer"; g.addEventListener("click", click); } svg.append(g); }, pick = j => () => { model.set("col", j); model.save_changes(); };
        svg.append(make("text", { x: 60, y: 24, "text-anchor": "middle" }, "input"), make("text", { x: 236, y: 24, "text-anchor": "middle" }, "weights")); range(4, i => cell(42, 36 + i * s, x[i], way === "columns" ? true : mine(i, 0), true)); range(4, i => range(4, j => cell(160 + j * s, 36 + i * s, W[i][j], mine(i, j), j === col, pick(j)))); if (way === "columns") svg.append(make("text", { x: 60, y: 206, "text-anchor": "middle" }, "both GPUs have it")); svg.append(make("text", { x: 118, y: 116, "text-anchor": "middle", class: "big" }, "×"), make("text", { x: 345, y: 116, "text-anchor": "middle", class: "big" }, "="));
        const ox = 480; if (way === "rows") { [0, 1].forEach(g => { const py = 46 + g * 52; svg.append(make("text", { x: ox - 10, y: py + 22, "text-anchor": "end" }, g ? "other GPU" : "your GPU")); range(4, j => cell(ox + j * s, py, x[2 * g] * W[2 * g][j] + x[2 * g + 1] * W[2 * g + 1][j], !g, j === col, pick(j))); }); arrow(svg, ox + 2 * s, 144, ox + 2 * s, 170, C.send, 4); svg.append(make("text", { x: ox + 2 * s + 14, y: 162 }, "send and add")); svg.append(make("text", { x: ox - 10, y: 200, "text-anchor": "end" }, "output")); range(4, j => { svg.append(make("rect", { x: ox + j * s, y: 178, width: s - 3, height: s - 3, rx: 4, fill: C.good, "fill-opacity": j === col ? .85 : .3 }), make("text", { x: ox + j * s + s / 2 - 1.5, y: 178 + s / 2 + 4, "text-anchor": "middle", class: "big" }, y(j))); }); }
        else { svg.append(make("text", { x: ox - 10, y: 117, "text-anchor": "end" }, "output")); range(4, j => cell(ox + j * s, 95, y(j), way === "whole" || j < 2, j === col, pick(j))); if (way === "columns") svg.append(make("text", { x: ox + s, y: 152, "text-anchor": "middle" }, "your half"), make("text", { x: ox + 3 * s, y: 152, "text-anchor": "middle" }, "other half")); }
        const term = i => `${x[i]}·${W[i][col]}`, a = x[0] * W[0][col] + x[1] * W[1][col], b = x[2] * W[2][col] + x[3] * W[3][col]; svg.append(make("text", { x: 42, y: 246, class: "big" }, way === "rows" ? `output ${col + 1} = (${term(0)} + ${term(1)}) + (${term(2)} + ${term(3)}) = ${a} + ${b} = ${y(col)}` : `output ${col + 1} = ${range(4, term).join(" + ")} = ${y(col)}`));
        say.innerHTML = { whole: "<b>Each output is a sum over one column.</b> Click a column to see its sum.", columns: "<b>Each GPU finishes half of the outputs.</b> It needs the whole input, and nobody has the whole output.", rows: "<b>Each GPU has a part of every sum.</b> It needs only half of the input, but the parts must be sent and added." }[way] + (way === "whole" ? "" : " So do columns in one layer and rows in the next: the halves fit together, and the GPUs talk once instead of twice."); };
      return listen(model, ["way", "col"], draw);
    } };
    """
    )
    _css = BASE_CSS
    way = traitlets.Unicode("columns").tag(sync=True)
    col = traitlets.Int(1).tag(sync=True)


@app.class_definition(hide_code=True)
class Alone(anywidget.AnyWidget):
    """How far each cut gets on its own, ignoring memory."""

    _esm = (
        BASE
        + COST
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 320" }), say = div("say"), M = choose(model, "net", Object.keys(NETS).map(k => [k, k + " weights"])), K = choose(model, "box", [[8, "8 GPUs per box"], [64, "64 GPUs per box"]]); bar.append(...M.map(m => m[1]), ...K.map(m => m[1])); say.style.minHeight = "4.4em"; box.append(bar, svg, say); el.append(box);
      const CUT = { batch: ["cut the batch", (n, b, m) => plan(m, n, 1, 1, b, false)], layers: ["cut the layers", (n, b, m) => plan(m, n, 1, n, b, false)], width: ["cut each layer", (n, b, m) => plan(m, n, n, 1, b, false)] }, X = n => 60 + Math.log2(n) / 13 * 640, Y = v => 280 - Math.log2(Math.max(v, 1)) / 13 * 262;
      const draw = () => { const net = NETS[model.get("net")], b = model.get("box"), now = model.get("cut"); press(M, model.get("net")); press(K, b); svg.replaceChildren(); [1, 8, 64, 512, 4096].forEach(v => svg.append(make("line", { x1: 60, x2: 700, y1: Y(v), y2: Y(v), class: "grid" }), make("text", { x: 52, y: Y(v) + 4, "text-anchor": "end" }, whole(v) + "×"), make("text", { x: X(v), y: 297, "text-anchor": "middle" }, whole(v))));
        svg.append(make("text", { x: 380, y: 315, "text-anchor": "middle" }, "GPUs"), make("text", { x: 66, y: 14 }, "speed-up"), make("line", { x1: X(1), y1: Y(1), x2: X(8192), y2: Y(8192), stroke: C.good, "stroke-dasharray": "5 5", "stroke-width": 2 }), make("text", { x: X(3000), y: Y(3000) - 10, "text-anchor": "end" }, "perfect")); const got = {};
        Object.entries(CUT).forEach(([k, [name, f]]) => { const pts = []; let end = null; for (let i = 0; i <= 13; i++) { const r = f(2 ** i, b, net); if (r.bad || (k === "width" && 2 ** i > 1024)) { end = r.bad || null; break; } pts.push([2 ** i, 2 ** i * r.useful]); } got[k] = pts; const on = k === now, col = on ? C.now : "#8a8f98", e = pts[pts.length - 1], g = make("g", { role: "button", tabindex: 0, "aria-label": name }); g.style.cursor = "pointer"; const go = () => { model.set("cut", k); model.save_changes(); }; g.addEventListener("click", go); g.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); go(); } });
          const line = path(pts.map(([n, v]) => [X(n), Y(v)])); g.append(make("polyline", { points: line, fill: "none", stroke: "transparent", "stroke-width": 18 }), make("polyline", { points: line, fill: "none", stroke: col, "stroke-width": on ? 4 : 2.5 }), make("text", { x: X(e[0]) + (end ? 12 : 6), y: Y(e[1]) + (k === "width" ? -8 : 16), class: "big halo", "text-anchor": k === "width" ? "end" : "start" }, name)); if (end) g.append(make("text", { x: X(e[0]), y: Y(e[1]) + 6, "text-anchor": "middle", style: `fill:${C.bad};font-size:20px;font-weight:700` }, "×")); svg.append(g); });
        const best = got[now].reduce((x, y) => y[1] > x[1] ? y : x), inBox = got.width.find(p => p[0] === b)[1], out = got.width.find(p => p[0] === 2 * b)[1];
        say.innerHTML = { batch: `<b>Fine up to 2,048 GPUs, then it ends.</b> A step has 2,048 examples, and nobody can get half of one. Before that, every GPU sends the whole model's gradients for ever less work: ${Math.round(100 * best[1] / 2048)}% useful at the end.`, layers: `<b>Almost free, but the model has only ${net.L} layers.</b> And this line keeps the whole batch for itself. Once the batch is shared too, few pieces are left, and waiting grows.`, width: `<b>Good inside one box: ${inBox.toFixed(inBox < 20 ? 1 : 0)}× with ${b} GPUs. With ${2 * b}: ${out.toFixed(out < 20 ? 1 : 0)}×.</b> It talks in every layer, and the cables between boxes are 8 times slower.` }[now]; };
      return listen(model, ["net", "box", "cut"], draw);
    } };
    """
    )
    _css = BASE_CSS
    net = traitlets.Unicode("405B").tag(sync=True)
    box = traitlets.Int(8).tag(sync=True)
    cut = traitlets.Unicode("width").tag(sync=True)


@app.class_definition(hide_code=True)
class Balance(anywidget.AnyWidget):
    """Twelve unequal layers in a line of GPUs. Drag the cuts, or let a program place them."""

    _esm = (
        BASE
        + COST
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 262" }), say = div("say"), c = [1, 1, 2, 2, 4, 7, 3, 3, 2, 5, 6, 4], L = c.length, w = 56, X = k => 34 + k * w, save = v => { model.set("cuts", v); model.save_changes(); };
      const sum = (a, b) => total(c.slice(a, b), v => v), equal = P => range(P - 1, i => Math.round((i + 1) * L / P));
      const solve = P => { const B = range(L + 1, k => [k ? Infinity : 0]), from = range(L + 1, () => [0]); for (let p = 1; p <= P; p++) for (let k = 0; k <= L; k++) { B[k][p] = Infinity; for (let j = p - 1; j < k; j++) { const v = Math.max(B[j][p - 1], sum(j, k)); if (v < B[k][p]) { B[k][p] = v; from[k][p] = j; } } } const cut = []; let k = L; for (let p = P; p > 1; p--) { k = from[k][p]; cut.unshift(k); } return [B[L][P], cut]; };
      const [kn, show] = knobs(model, [["gpus", "GPUs in the line", 2, 6, 1, v => v]]); bar.append(button("Same number of layers each", () => save(equal(model.get("gpus")))), button("Let the program choose", () => save(solve(model.get("gpus"))[1]))); box.append(kn, bar, svg, say); el.append(box);
      const back = make("g"), front = make("g"); svg.append(back, front); let handles = [];
      const draw = () => { show(); const P = model.get("gpus"); let cuts = model.get("cuts"); if (cuts.length !== P - 1) { save(equal(P)); return; } back.replaceChildren(); const edge = [0, ...cuts, L], loads = range(P, i => sum(edge[i], edge[i + 1])), slow = Math.max(...loads), [best] = solve(P);
        c.forEach((v, i) => { const h = v * 14; back.append(make("rect", { x: X(i) + 3, y: 118 - h, width: w - 6, height: h, rx: 4, fill: C.work, "fill-opacity": .75 }), make("text", { x: X(i) + w / 2, y: 112, "text-anchor": "middle", class: "big halo" }, v)); }); back.append(make("text", { x: 34, y: 12 }, "work of each layer (drag the purple cuts)"));
        loads.forEach((v, i) => { const y = 148 + i * 108 / P, h = 108 / P - 5, bad = v === slow, W = v / 40 * 640; back.append(make("text", { x: 48, y: y + h / 2 + 4, "text-anchor": "end" }, "GPU " + (i + 1)), make("rect", { x: 56, y, width: slow / 40 * 640, height: h, rx: 3, fill: "#8a8f98", "fill-opacity": .25 }), make("rect", { x: 56, y, width: W, height: h, rx: 3, fill: bad && slow > best ? C.bad : C.work }), make("text", { x: 62 + slow / 40 * 640, y: y + h / 2 + 4 }, v)); });
        if (handles.length !== P - 1) { front.replaceChildren(); handles = range(P - 1, i => { const g = make("g", { tabindex: 0, role: "slider", "aria-label": "cut " + (i + 1) }); g.style.cursor = "ew-resize"; g.append(make("rect", { x: -12, y: 14, width: 24, height: 122, fill: "transparent" }), make("line", { x1: 0, x2: 0, y1: 18, y2: 126, stroke: C.now, "stroke-width": 3 }), make("circle", { cx: 0, cy: 128, r: 8, fill: C.now, class: "handle" })); const put = v => { const n = [...model.get("cuts")]; n[i] = clamp(v, (n[i - 1] ?? 0) + 1, (n[i + 1] ?? L) - 1); if (n[i] !== model.get("cuts")[i]) save(n); }; follow(svg, g, x => put(Math.round((x - 34) / w))); arrows(g, d => put(model.get("cuts")[i] + d)); front.append(g); return g; }); }
        handles.forEach((g, i) => { g.setAttribute("transform", `translate(${X(cuts[i])},0)`); g.setAttribute("aria-valuenow", cuts[i]); }); let ways = 1; range(P - 1, i => { ways = ways * (L - 1 - i) / (i + 1); });
        say.innerHTML = `<b>The slowest GPU needs ${slow}, so the line is busy ${Math.round(100 * 40 / P / slow)}% of the time at best.</b> ` + (slow === best ? `None of the ${whole(ways)} possible plans is better.` : `One of the ${whole(ways)} possible plans needs only ${best}.`); };
      return listen(model, ["gpus", "cuts"], draw);
    } };
    """
    )
    _css = BASE_CSS
    gpus = traitlets.Int(4).tag(sync=True)
    cuts = traitlets.List([3, 6, 9]).tag(sync=True)


@app.class_definition(hide_code=True)
class Squeeze(anywidget.AnyWidget):
    """Send the gradient of one weight with few bits, 40 steps long."""

    _esm = (
        BASE
        + COST
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 290" }), say = div("say"), WAY = choose(model, "carry", [[false, "Round and forget"], [true, "Round and carry the rest"]]); bar.append(...WAY.map(m => m[1]));
      const [kn, show] = knobs(model, [["bits", "Bits per number", 2, 8, 1, v => v + " instead of 16"]]); box.append(kn, bar, svg, say); el.append(box);
      const draw = () => { show(); press(WAY, model.get("carry")); svg.replaceChildren(); const r = rng(3), T = 40, g = range(T, () => clamp(.2 + .1 * r.n(), -1, 1)), D = 1 / (2 ** (model.get("bits") - 1) - 1), X = t => 60 + t * 16.6; let e = 0, a = 0, b = 0; const sent = g.map(v => { const want = v + (model.get("carry") ? e : 0), s = clamp(Math.round(want / D) * D, -1, 1); e = want - s; return s; });
        svg.append(make("text", { x: 60, y: 14 }, "each step: true gradient (blue), what is sent (orange)"), make("line", { x1: 60, x2: 724, y1: 112, y2: 112, class: "axis" })); g.forEach((v, t) => { svg.append(make("rect", { x: X(t) + 1, y: 112 - 85 * Math.max(v, 0), width: 6, height: 85 * Math.abs(v), fill: C.work }), make("rect", { x: X(t) + 8, y: 112 - 85 * Math.max(sent[t], 0), width: 6, height: 85 * Math.abs(sent[t]), fill: C.send })); });
        const top = 9, Y = v => 262 - clamp(v, 0, top) / top * 112, P = [[60, Y(0)]], Q = [[60, Y(0)]]; g.forEach((v, t) => { a += v; b += sent[t]; P.push([X(t + 1), Y(a)]); Q.push([X(t), Y(b)], [X(t + 1), Y(b)]); }); svg.append(make("text", { x: 60, y: 142 }, "added up: where the weight should go (green), where it goes (orange)"), make("line", { x1: 60, x2: 724, y1: 262, y2: 262, class: "axis" }), make("polyline", { points: path(P), fill: "none", stroke: C.good, "stroke-width": 5, "stroke-opacity": .6 }), make("polyline", { points: path(Q), fill: "none", stroke: C.send, "stroke-width": 2.5 }), make("text", { x: 392, y: 282, "text-anchor": "middle" }, "40 steps →"));
        const off = Math.abs(a - b), rest = model.get("carry"); say.innerHTML = `<b>${+(16 / model.get("bits")).toFixed(1)} times fewer bytes. After 40 steps, the weight is off by ${off.toFixed(2)} of ${a.toFixed(1)}.</b> ` + (rest ? `What was rounded away is added next time, so the error never exceeds half a rounding step: ${(D / 2).toFixed(3)}.` : b === 0 ? "Every gradient is rounded to zero, so the weight never moves." : off > .5 ? "The same rounding error comes back at every step, and piles up." : "With this many bits, rounding hardly matters."); };
      return listen(model, ["bits", "carry"], draw);
    } };
    """
    )
    _css = BASE_CSS
    bits = traitlets.Int(2).tag(sync=True)
    carry = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Breaks(anywidget.AnyWidget):
    """A day on a cluster where any failure stops everyone."""

    _esm = (
        BASE
        + COST
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 236" }), say = div("say"), STEP = [1, 2, 5, 10, 20, 30, 60, 120, 240, 480], WAY = choose(model, "way", Object.keys(REPAIR).map(k => [k, k])), time = h => h >= 48 ? whole(h / 24) + " days" : h >= 1.5 ? h.toFixed(1) + " hours" : whole(h * 60) + " minutes"; bar.append(...WAY.map(m => m[1])); say.style.minHeight = "4.4em";
      const [kn, show] = knobs(model, [["gpus", "GPUs", 8, 17, 1, v => whole(2 ** v)], ["every", "Save every", 0, 9, 1, v => STEP[v] < 60 ? STEP[v] + " min" : STEP[v] / 60 + " h"]]); box.append(bar, kn, svg, say); el.append(box);
      const draw = () => { show(); press(WAY, model.get("way")); svg.replaceChildren(); const M = GAP / 2 ** model.get("gpus"), [s, R] = REPAIR[model.get("way")], tau = STEP[model.get("every")] / 60, r = rng(8), X = t => 10 + t / 24 * 720; let t = 0, stops = 0; const seg = [], due = () => -M * Math.log(1 - r.u()); let next = due();
        while (t < 24 && seg.length < 6000) { const end = t + tau + s; if (next < end) { seg.push([t, next, C.bad], [next, next + R, "#8a8f98"]); if (next < 24) stops++; t = next + R; next = t + due(); } else { seg.push([t, end, C.work]); t = end; } }
        svg.append(make("text", { x: 10, y: 14 }, "one day: work that counts (blue), work lost (red), repairing and restarting (grey)")); seg.forEach(([a, b, c]) => { b = Math.min(b, 24); if (b > a) svg.append(make("rect", { x: X(a), y: 24, width: Math.max(.5, X(b) - X(a) + (c === C.work ? .4 : 0)), height: 42, fill: c })); }); [0, 6, 12, 18, 24].forEach(h => svg.append(make("text", { x: X(h), y: 82, "text-anchor": h ? (h === 24 ? "end" : "middle") : "start" }, h + " h")));
        const U = m => 60 + Math.log(m) / Math.log(480) * 660, V = e => 206 - e * 96, line = k => path(range(100, i => { const m = 480 ** (i / 99); return [U(m), V(alive(M, m / 60, ...REPAIR[k]))]; })); [0, .5, 1].forEach(e => svg.append(make("line", { x1: 60, x2: 720, y1: V(e), y2: V(e), class: "grid" }), make("text", { x: 54, y: V(e) + 4, "text-anchor": "end" }, 100 * e + "%"))); Object.keys(REPAIR).forEach(k => svg.append(make("polyline", { points: line(k), fill: "none", stroke: k === model.get("way") ? C.now : "#8a8f98", "stroke-width": k === model.get("way") ? 3.5 : 1.5 })));
        const now = alive(M, tau, s, R), top = bestSave(M, s, R); svg.append(make("circle", { cx: U(tau * 60), cy: V(now), r: 7, fill: C.now, class: "handle" }), make("text", { x: 60, y: 100 }, "useful time")); [1, 10, 60, 480].forEach(m => svg.append(make("text", { x: U(m), y: 222, "text-anchor": "middle" }, m < 60 ? m + " min" : m / 60 + " h"))); svg.append(make("text", { x: 390, y: 234, "text-anchor": "middle" }, "time between saves"));
        say.innerHTML = `<b>Something breaks about every ${time(M)} (${stops} ${stops === 1 ? "time" : "times"} on this day). ${Math.round(100 * now)}% of the time is useful on average.</b> ` + (now > top[1] - .015 ? (top[1] < .85 ? "Better timing won't help now: only faster saving and restarting will." : "That is about the best this method can do.") : `Best: save about every ${time(top[0])}, for ${Math.round(100 * top[1])}%.`); };
      return listen(model, ["gpus", "every", "way"], draw);
    } };
    """
    )
    _css = BASE_CSS
    gpus = traitlets.Int(14).tag(sync=True)
    every = traitlets.Int(8).tag(sync=True)
    way = traitlets.Unicode("By hand").tag(sync=True)


@app.class_definition(hide_code=True)
class Mix(anywidget.AnyWidget):
    """A map of all plans: cut each layer by t, the layers by p, and the batch by the rest."""

    _esm = (
        BASE
        + COST
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 372" }), say = div("say"), M = choose(model, "net", Object.keys(NETS).map(k => [k, k + " weights"])), K = choose(model, "box", [[8, "8 GPUs per box"], [64, "64 GPUs per box"]]); bar.append(...M.map(m => m[1]), ...K.map(m => m[1])); say.style.minHeight = "4.4em"; const more = div("bar"), flip = (k, t) => button(t, () => { model.set(k, !model.get(k)); model.save_changes(); }), B1 = flip("squeeze", "Send weights and gradients with 4× fewer bytes"), B2 = flip("breaks", "Count failures");
      const [kn, show] = knobs(model, [["gpus", "GPUs", 3, 14, 1, v => whole(2 ** v)]]); more.append(kn, B1, B2); box.append(bar, more, svg, say); el.append(box);
      const draw = () => { show(); const net = NETS[model.get("net")], b = model.get("box"), G = 2 ** model.get("gpus"), T = model.get("t"), P = model.get("p"); press(M, model.get("net")); press(K, b); svg.replaceChildren(); const w = 84, h = 28, sq = model.get("squeeze") ? 4 : 1, up = model.get("breaks") ? bestSave(GAP / G, ...REPAIR["Automatic"])[1] : 1; let best = null, me = null; B1.setAttribute("aria-pressed", sq > 1); B2.setAttribute("aria-pressed", up < 1);
        svg.append(make("text", { x: 404, y: 12, "text-anchor": "middle" }, "layers cut into"), make("text", { x: 0, y: 34 }, "each layer cut into"));
        range(7, j => svg.append(make("text", { x: 110 + j * w + w / 2, y: 30, "text-anchor": "middle" }, 2 ** j)));
        range(7, i => { svg.append(make("text", { x: 98, y: 36 + i * h + 18, "text-anchor": "end" }, 2 ** i)); range(7, j => { const t = 2 ** i, p = 2 ** j, r = plan(net, G, t, p, b, true, sq), on = i === T && j === P; if (!r.bad) { r.lost = r.time * (1 / up - 1); r.time += r.lost; r.useful *= up; } if (on) me = r; if (!r.bad && r.fits && (!best || r.useful > best.useful)) best = r;
          const g = make("g", { role: "button", tabindex: 0, "aria-label": `layer ${t}, layers ${p}` }), go = () => { model.set("t", i); model.set("p", j); model.save_changes(); }; g.style.cursor = "pointer"; g.addEventListener("click", go); g.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); go(); } });
          g.append(make("rect", { x: 111 + j * w, y: 37 + i * h, width: w - 3, height: h - 3, rx: 4, fill: r.bad ? "#8a8f98" : r.fits ? C.work : C.bad, "fill-opacity": r.bad ? .1 : r.fits ? .08 + .85 * r.useful ** 1.5 : .3, stroke: on ? C.now : "none", "stroke-width": 3 }), make("text", { x: 110 + j * w + w / 2, y: 36 + i * h + 18, "text-anchor": "middle", class: "halo" }, r.bad ? "–" : r.fits ? Math.round(100 * r.useful) + "%" : "too big")); svg.append(g); }); });
        const t = 2 ** T, p = 2 ** P, y0 = 252; if (me.bad) { svg.append(make("text", { x: 0, y: y0 + 30, class: "big" }, "This plan is impossible.")); say.innerHTML = { gpus: `It needs ${whole(t * p)} GPUs, and you have ${whole(G)}.`, layers: `The model has only ${net.L} layers.`, batch: `The batch would be shared by ${whole(G / t / p)} groups, but it has only 2,048 examples. Cut the model more.` }[me.bad]; return; }
        const parts = [["useful computing", me.ideal, C.work, 1], ["computing twice to save memory", me.again, C.work, .4], ["waiting in line", me.wait, "#8a8f98", .8], ["sending inside the model", me.width, C.send, 1], ["sending weights and gradients", me.sync, C.send, .5], ["failures", me.lost, C.bad, .9]]; let x = 0;
        svg.append(make("text", { x: 0, y: y0 + 6, class: "big" }, `One step: ${me.time < 10 ? me.time.toFixed(1) : whole(me.time)} seconds`)); parts.forEach(([n, v, c, o], i) => { const l = v / me.time * 736; if (l > .3) svg.append(make("rect", { x, y: y0 + 14, width: Math.max(.6, l - 1), height: 30, fill: c, "fill-opacity": o })); x += l; const X = i % 3 * 246, Y = y0 + 60 + Math.floor(i / 3) * 22; svg.append(make("rect", { x: X, y: Y, width: 12, height: 12, rx: 3, fill: c, "fill-opacity": o }), make("text", { x: X + 18, y: Y + 11 }, `${n}: ${Math.round(100 * v / me.time)}%`)); });
        const rec = model.get("net") === "405B" && G === 16384 && b === 8 && sq === 1 && up === 1; say.innerHTML = `<b style="color:${me.fits ? "inherit" : C.bad}">${t} × ${p} × ${whole(me.d)}: ${me.fits ? `${Math.round(100 * me.useful)}% useful, ${gb(me.memory)} per GPU` : `needs ${gb(me.memory)} per GPU, but has 80 GB`}.</b> ` + (rec && t === 8 && p === 16 ? "This is how Meta cut Llama 3 405B. " : "") + (rec && me.fits && me.useful >= .6 ? "<b>Challenge solved.</b> " : "") + (!best ? "No plan fits: this model needs more GPUs." : me === null || (best.t === t && best.p === p) ? "No other plan on this map is faster." : me.fits && t > b ? "The parts of a layer are in different boxes, so they talk over slow cables." : me.sync > me.wait && me.sync > me.width ? "Most of the loss is moving weights and gradients." : me.wait > me.width ? "Most of the loss is waiting: few pieces, many GPUs in line." : ""); };
      return listen(model, ["net", "box", "gpus", "t", "p", "squeeze", "breaks"], draw);
    } };
    """
    )
    _css = BASE_CSS
    net = traitlets.Unicode("405B").tag(sync=True)
    box = traitlets.Int(8).tag(sync=True)
    gpus = traitlets.Int(14).tag(sync=True)
    t = traitlets.Int(3).tag(sync=True)
    p = traitlets.Int(4).tag(sync=True)
    squeeze = traitlets.Bool(False).tag(sync=True)
    breaks = traitlets.Bool(False).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Training one model on many GPUs: how to cut the work

    A large language model doesn't fit on one GPU, and one GPU would need centuries to train it. So the work is cut up and shared by thousands. Where should you cut, and why do some cuts leave most GPUs idle?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.mermaid("""
            graph LR
            A["1. One GPU<br/>is too small"] -->|"give every GPU<br/>some examples"| B["2. Share<br/>the batch"]
            B -->|"every GPU still needs<br/>every layer"| C["3. Share<br/>the layers"]
            C -->|"a long line<br/>waits a lot"| D["4. Share<br/>each layer"]
            """),
            mo.mermaid("""
            graph LR
            D["4. Share<br/>each layer"] -->|"talks all the time,<br/>so distance matters"| E["5. Match the cut<br/>to the cable"]
            E -->|"many mixes:<br/>who picks?"| F["6. Let a program<br/>choose"]
            F -->|"even the best plan<br/>sends a lot"| G["7. Send<br/>fewer bytes"]
            G -->|"among thousands,<br/>something breaks"| H["8. Survive<br/>failures"]
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: one training step": mo.md(r"""
            A model is a long list of numbers, its **weights**. A step takes a **batch** of examples, computes the model's answers (**forward**), then works backwards to find how each weight should change (**backward**). Those changes are the **gradient**, and an **optimizer** applies them.
            """),
            "Optional refresher: layers, width and tokens": mo.md(r"""
            A model is a stack of **layers**, each using the result of the one below. A text is cut into **tokens**, which are words or parts of words (we just say *words*). Between two layers, every token is a list of numbers; the length of that list is the **width**, 16,384 for the largest Llama 3.
            """),
            "Optional refresher: multiplying by a table of weights": mo.md(r"""
            Most of a layer's work is this: multiply each input by a weight and add up. With inputs $x_1, x_2$ and a table $W$, output number $j$ is $y_j = x_1 W_{1j} + x_2 W_{2j}$. Each output has its own **column** of weights, and each input its own **row**.
            """),
            "Optional refresher: GPUs, bytes and cables": mo.md(r"""
            A **GPU** is a chip that does many calculations at once. Memory is counted in **bytes**: a GB is a billion, a TB a trillion. We use GPUs with 80 GB, eight in a **box**. Inside a box, cables carry about 400 GB per second from each GPU; between boxes, about 50.
            """),
            "Optional refresher: sums with Σ": mo.md(r"""
            $\sum_{i=1}^{3} g_i$ is short for $g_1 + g_2 + g_3$. The order doesn't matter, so a long sum can be cut into parts that are added up separately: $(g_1 + g_2) + (g_3 + g_4)$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. One GPU is too small

    While it trains, a model needs far more memory than its weights: the usual optimizer keeps notes about every single one. Make the model larger.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(TooBig())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The [16 bytes](https://arxiv.org/abs/1910.02054) are for the Adam optimizer with short numbers for computing and exact ones for updating. The time assumes the 400 trillion calculations per second that [Llama 3](https://arxiv.org/abs/2407.21783) got from each GPU.

    So the work must be cut. Here is all of it: four examples, four layers, and inside each box, words from left to right and the width from top to bottom. Cut it, and click a part to take over that GPU.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Cuts())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Every cut divides the work equally well. What differs is **what the GPUs must send each other, and how often**. That decides which cut works.

    ## 2. Share the batch

    The simplest cut: every GPU has the whole model and works on some of the examples (*data parallelism*). Is that still the same training?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"g = \frac{1}{B}\sum_{i=1}^{B} g_i", "The gradient of a batch is the average over its B examples."),
            (r"g = \frac{1}{B}\Big(\sum_{i \in \text{GPU 1}} g_i + \dots + \sum_{i \in \text{GPU } G} g_i\Big)", "Sort the examples by GPU. Every example is on exactly one."),
            (r"\sum_{i \in \text{GPU } k} g_i = \frac{B}{G}\, a_k", "GPU k has B/G examples and computes their average aₖ."),
            (r"g = \frac{1}{G}\,(a_1 + a_2 + \dots + a_G)", "So the average of the averages is exactly the big gradient, if all shares are equal."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Exactly the same, as long as all GPUs add up their gradients after every step. That sum is as large as the model itself, so how it travels matters.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Ring())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{cut the gradient } D \text{ into } G \text{ pieces of } D/G", "G GPUs, and every GPU starts with a different piece."),
            (r"\text{lap 1: } G - 1 \text{ steps}", "A piece visits all GPUs and collects their parts. Then it is complete."),
            (r"\text{lap 2: } G - 1 \text{ steps}", "The complete pieces are handed around."),
            (r"2\,(G-1)\cdot\frac{D}{G} = 2D\Big(1 - \frac1G\Big) < 2D", "Each GPU sends one piece per step. However many GPUs, never more than two copies."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    A server was the common design before the ring. Uber [reported](https://arxiv.org/abs/1802.05799) losing about half of 128 GPUs to communication with it, and offered the ring as a cure.

    Why wait for each other at all? If every GPU updates the weights whenever it is ready, gradients arrive late, computed with old weights. In a [test on handwritten digits](https://arxiv.org/abs/1604.00981), errors rose from 0.36% to 0.47% when gradients were 20 steps late, and to 0.79% at 50 steps. That is why today's large runs wait.

    ### Stop keeping copies

    One problem is left: every GPU still holds the whole model. But it only needs all weights *while it computes*. [ZeRO](https://arxiv.org/abs/1910.02054) gives each GPU a part to look after; PyTorch calls the last stage [FSDP](https://arxiv.org/abs/2304.11277).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Shards())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This is the best first choice, because the model's code hardly changes. It stops working well when each GPU has few examples: it still fetches all weights, for less and less work.

    ## 3. Share the layers

    Now every GPU needs every layer's weights, at least for a moment. Instead, let each GPU keep a few layers and pass results on, like an assembly line (*pipeline parallelism*). Cut the batch into pieces and watch the grey.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Pipe())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{first piece: } P \text{ stages, one after the other}", "P GPUs in line. Each stage takes time c for a piece, forward and back together."),
            (r"\text{then one more piece every } c", "Equal stages: when one piece leaves a stage, the next is ready."),
            (r"\text{total time} = (P + M - 1)\,c", "P stages for the first of M pieces, then M − 1 more."),
            (r"\text{busy} = \frac{M}{M + P - 1}", "Each GPU works M · c of that time; c cancels. M = 1 gives 1/P: a long line that works like one GPU."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The [GPipe](https://arxiv.org/abs/1811.06965) paper measured it: with eight chips in line, 32 pieces ran almost five times as fast as a single one. Pieces come from the batch, though. Share the batch among many groups as well, and each line has few pieces left.

    Newer schedules fill the gaps with other work: [Megatron](https://arxiv.org/abs/2104.04473) lets each GPU serve the line several times, and [Zero Bubble](https://arxiv.org/abs/2401.10241) moves part of the backward work.

    ## 4. Share each layer

    A line waits, and it can't be longer than the number of layers. So cut *inside* a layer: all GPUs work on the same words at the same time (*tensor parallelism*). Click a column, then switch the cut.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Split())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"y_j = \sum_{i=1}^{n} x_i W_{ij}", "Output j uses column j of the weights, and nothing else."),
            (r"\text{columns: GPU } k \text{ computes its own } y_j", "Whole columns stay together, so every sum is finished on one GPU."),
            (r"\text{rows: } y_j = \sum_{i \le n/2} x_i W_{ij} + \sum_{i > n/2} x_i W_{ij}", "A sum can be split anywhere. Each GPU needs only its own inputs xᵢ."),
            (r"\text{columns, then rows: send once}", "The first layer's output halves are just the input halves that the second needs."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    [Megatron](https://arxiv.org/abs/1909.08053) cuts every block of a language model this way. It never waits in line, but the GPUs talk twice per layer on the way forward and twice on the way back. How bad is that? For a model of width $h$ cut into $t$ parts, and one word:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{compute} = \frac{6 \cdot 12 h^2}{t}", "About 12h² weights per layer, and 6 calculations per weight, forward and back. Shared by t GPUs."),
            (r"\text{send} \approx 4 \cdot 2 \cdot 2h = 16h \text{ bytes}", "4 exchanges, each almost 2 copies (section 2) of h numbers with 2 bytes."),
            (r"\frac{\text{send}}{\text{compute}} \approx \frac{16h}{72h^2/t} = \frac{2t}{9h}", "Divide. An estimate, for GPUs that send as much as they receive."),
            (r"\text{worse with } t, \text{ better with } h", "More parts t hurt, more width h helps. Best for large models, few GPUs, fast cables."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. Match the cut to the cable

    Each cut talks at its own rhythm, and cables differ: inside a box they are about 8 times faster than between boxes. Click a line to see where that cut stops working (ignoring memory), then put 64 GPUs in a box, close to today's largest boxes with 72.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Alone())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    No single cut reaches 16,384 GPUs. But the cuts multiply: 8 parts of a layer × 16 groups of layers × 128 shares of the batch.

    ## 6. Let a program choose

    That makes many possible mixes, and layers aren't always equal. A line moves only as fast as its slowest GPU: try to balance this one by hand, then ask the program.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Balance())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    With 126 layers and 16 GPUs there are about 10¹⁹ ways to place the cuts. The program tries almost none of them, and still finds the best (*dynamic programming*):
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"T(k, p): \text{ best time for } k \text{ layers, } p \text{ GPUs}", "The time of the slowest GPU, if the first k layers are shared by p GPUs."),
            (r"\text{last GPU: layers } j{+}1 \text{ to } k", "Its first layer must come somewhere. Try every j."),
            (r"\text{slowest} = \max\big(T(j, p{-}1),\; w_{jk}\big)", "w: work of layers j+1 to k. A better plan for the first j layers can never hurt, so use the best."),
            (r"T(k, p) = \min_j \max\big(T(j, p{-}1),\; w_{jk}\big)", "Small answers are stored and used again for larger ones."),
            (r"126 \cdot 126 \cdot 16 \approx 250{,}000 \text{ tries}", "For every k, p and j: one comparison, instead of 10¹⁹ plans."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Real planners also choose the cut inside each layer, using measured or estimated costs:

    | Planner | How it searches | Reported result |
    | :--- | :--- | :--- |
    | [FlexFlow](https://arxiv.org/abs/1807.05358) (2018) | random changes, tested in a simulator instead of on real GPUs | up to 3.8 times faster than earlier methods |
    | [Alpa](https://arxiv.org/abs/2201.12023) (2022) | the method above for the line, and an equation solver inside each layer | equal to Megatron's expert plan on GPT; 9.7 times faster than a hand-tuned system on a model with experts |
    | [Galvatron](https://arxiv.org/abs/2211.13878) (2022) | rules out hopeless plans first, then the method above | better than systems with fewer kinds of cuts |

    So planners pay off most for **unusual** models. A plain language model is a stack of equal layers, and there experts already know the answer. And a plan is only as good as its cost estimates: Alpa, for example, ignores that GPUs can send while they compute.

    ## 7. Send fewer bytes

    Even the best plan sends a lot. So why not round the numbers? Here is the gradient of one weight, small but steady.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Squeeze())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"s_t = g_t + e_{t-1} - e_t", "Sent = gradient + old remainder − new remainder. That is what carrying means."),
            (r"s_1 + s_2 = g_1 + g_2 + (e_0 - e_1) + (e_1 - e_2)", "Add up the first two steps: e₁ cancels."),
            (r"\sum_{t=1}^{T} s_t = \sum_{t=1}^{T} g_t - e_T", "After T steps, every remainder has cancelled its neighbour, and e₀ = 0. Only the last is left."),
            (r"|e_T| \le \tfrac{1}{2} \text{ rounding step}", "If the value is in range. The error doesn't grow, however long you train."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This trick is called [error feedback](https://arxiv.org/abs/1901.09847). There are four ways to send less:

    | Send | Example | Reported result |
    | :--- | :--- | :--- |
    | shorter numbers | [ZeRO++](https://arxiv.org/abs/2306.10209): weights with 8 bits, gradients with 4 | 4 times fewer bytes, up to 2.16 times faster on 384 GPUs |
    | only the largest gradients | [Deep Gradient Compression](https://arxiv.org/abs/1712.01887) | 270 to 600 times smaller, on image and speech models |
    | a short summary of the table | [PowerSGD](https://arxiv.org/abs/1905.13727) | training time down 24% and 55% in two tests on 16 GPUs |
    | less often | [DiLoCo](https://arxiv.org/abs/2311.08105): combine after 500 steps | as good as normal training with 8 groups |

    Why isn't everything compressed, then? Rounding takes time too: the PowerSGD authors found that the gains of earlier methods vanish on fast cables. And if numbers are rounded again at every stop of the ring, errors pile up, so ZeRO++ sends them directly to their owner instead. Compress where cables are slow.

    ## 8. Survive failures

    Now thousands of GPUs run for months, and everyone waits for everyone. So one broken GPU stops them all. Change how often the model is saved, and how the cluster recovers.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Breaks())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"P(\text{all } G \text{ survive an hour}) = (1 - q)^G", "q: chance that one GPU fails in an hour. Assume they fail independently."),
            (r"8 \to 99.98\%, \quad 16{,}384 \to 72\%", "For q = 1/50,000: a tiny risk, taken by everyone at once."),
            (r"M = \frac{1}{q\,G}", "Average hours between failures. Twice the GPUs, half the time."),
            (r"\text{lost} \approx \frac{s}{T} + \frac{T}{2M} + \frac{R}{M}", "Saving (s) every T hours; half an interval redone; restart (R). For s, T, R much smaller than M."),
            (r"T = \sqrt{2 s M}", "The first two have a fixed product, so their sum is smallest when they are equal. R/M stays."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The failure rate comes from [Llama 3](https://arxiv.org/abs/2407.21783): 419 surprise stops in 54 days on 16,384 GPUs, one every 3 hours. The times for saving and restarting are our assumptions, and real teams attack each part:

    | Trouble | Cure | Evidence |
    | :--- | :--- | :--- |
    | a machine dies | find it automatically, restart without it | [MegaScale](https://arxiv.org/abs/2402.15627): over 100 restarts in weeks, over 90% of faults fixed automatically |
    | saving to disk is slow | keep copies in other machines' memory | [Gemini](https://www.amazon.science/publications/gemini-fast-failure-recovery-in-distributed-training-with-in-memory-checkpoints): recovers over 13 times faster |
    | a GPU is slow, not dead | compare sending times, remove the suspect | Llama 3: one slow GPU can hold up thousands |
    | the same machine fails again and again | keep a record, take it out | Meta's [*lemon* detection](https://arxiv.org/abs/2410.21680) |
    | a chip calculates wrong, silently | watch for odd results, go back to an older save | 6 of Llama 3's 419 stops |

    With such tools, Llama 3 trained during more than 90% of the time. In the 2022 [OPT](https://arxiv.org/abs/2205.01068) run, people still had to restart by hand at least 35 times in two months.

    ## Putting it together

    Each field is one plan. The number says how much of the time is useful computing; whatever GPUs remain share the batch. The two switches add sections 7 and 8.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Mix())
    return


@app.cell(hide_code=True)
def _():
    mo.callout(
        mo.md("**Challenge.** Train the 405B model on 16,384 GPUs with 8 per box, and keep them useful at least 60% of the time (both switches off)."),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This is a simple model of our own. It assumes 500 trillion calculations per second, equally fast layers, and no sending while computing, so real percentages differ. The pattern is the point: the best plans cut each layer inside a box, the layers across boxes, and the batch across everything.

    ### Which one works best?

    That depends on the number of GPUs, and there is a well-tested order of steps:

    1. **The model fits on one GPU:** share the batch, with copies.
    2. **It doesn't fit:** share the batch and the weights (FSDP). The makers of PyTorch's own trainer call this [often enough up to about 512 GPUs](https://arxiv.org/abs/2410.06511).
    3. **Sending takes too long:** also cut each layer, but never beyond one box.
    4. **Thousands of GPUs:** also cut the layers.

    Here is what large runs did. The last column says how much of the chip's top speed was used, a stricter measure than ours.

    | Model | GPUs | Each layer × layers × batch | Top speed used |
    | :--- | :--- | :--- | :--- |
    | [Megatron, 1 trillion](https://arxiv.org/abs/2104.04473) (2021) | 3,072 | 8 × 64 × 6 | 52% |
    | [Llama 3 405B](https://arxiv.org/abs/2407.21783) (2024) | 16,384 | 8 × 16 × 128 | 41% |
    | Llama 3 405B, long texts | 16,384 | 8 × 16 × 8, and the text × 16 | 38% |
    | [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (2024) | 2,048 | layers × 16, experts × 64, no cut inside layers | not reported |
    | [NVIDIA, 2 trillion](https://arxiv.org/abs/2611.32057) (2026) | 12,288 | layers not cut; weights shared by groups of 64, experts × 64 | not compared |

    DeepSeek's model consists of many small **experts**, and each word visits only a few. Whole experts can live on different GPUs, a fifth way to cut.

    The last row shows that the answer moves with the hardware. With 72 GPUs on fast cables, NVIDIA could share the weights inside the box and drop the line. In its own tests, that was about 1.3 times as fast as a tuned plan with a line.

    ### Why some approaches disappoint

    | Approach | What goes wrong | Evidence |
    | :--- | :--- | :--- |
    | Layers on different GPUs, no pieces | one GPU works, the others wait | [GPipe](https://arxiv.org/abs/1811.06965): 8 chips gave 1.3× without pieces, 6.3× with 32 |
    | One server adds up everything | its cable is the bottleneck | [Horovod](https://arxiv.org/abs/1802.05799): about half of 128 GPUs lost |
    | Nobody waits for anybody | late gradients, worse model | [Google](https://arxiv.org/abs/1604.00981): unstable beyond 15 steps late |
    | Only share the batch, at any size | ever less work per delivery | [Study up to 2,048 GPUs](https://arxiv.org/abs/2411.13055): 37% slower per GPU than at 128; also cutting layers inside gave 53% more speed |
    | Cut layers across boxes | constant talk over slow cables | [Megatron](https://arxiv.org/abs/2104.04473): a poor mix was up to 2 times slower |
    | Round gradients and forget the rest | small gradients vanish, errors pile up | section 7 |
    | Make the batch huge instead | extra examples say little new | [OpenAI](https://arxiv.org/abs/1812.06162): each task has a critical batch size |

    ## Try it yourself

    A classic bug: 10 examples on 4 GPUs give shares of 3, 3, 2 and 2, and the average of the averages is wrong. Repair it. Click outside the box to test.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
            def combine(averages, counts):
                # averages: the average gradient on each GPU
                # counts: how many examples each GPU had
                return sum(averages) / len(averages)
        """).strip(),
        language="python",
        debounce=True,
    )
    mo.vstack([editor])
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _tests = [
        ("equal shares", ([1.0, 3.0], [4, 4]), 2.0),
        ("unequal shares", ([1.0, 4.0], [2, 1]), 2.0),
        ("four GPUs, ten examples", ([2.0, 0.0, 5.0, 1.0], [3, 3, 2, 2]), 1.8),
        ("one GPU had nothing to do", ([6.0, 0.0], [5, 0]), 6.0),
    ]
    try:
        _got = run_reader_code(editor.value, "combine", [t[1] for t in _tests])
        _ok = [isinstance(g, (int, float)) and abs(g - t[2]) < 1e-9 for g, t in zip(_got, _tests, strict=True)]
        _text = "\n".join(
            f"- {'✓' if o else '✗'} {t[0]}: {g}" + ("" if o else f", should be {t[2]}")
            for o, t, g in zip(_ok, _tests, _got, strict=True)
        )
        _done = all(_ok)
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        _text, _done = f"{type(error).__name__}: {error}", False
    mo.callout(mo.md(_text), kind="success" if _done else "warn")
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md("""
    ```python
    def combine(averages, counts):
        return sum(a * n for a, n in zip(averages, counts)) / sum(counts)
    ```
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Take it with you

    `cuts.py` shows the three cuts, the planner, compression with carrying and the best time to save, with numpy only. `train_parallel.py` is real PyTorch: it cuts each layer and shares the weights at the same time, on four GPUs or on four ordinary processes.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Ring (2)": mo.md(f"```python\n{part('def ring_all_reduce', 'def batch_cut')}\n```"),
                    "Batch and width (2, 4)": mo.md(f"```python\n{part('def batch_cut', 'def layer_cut')}\n```"),
                    "Layers (3)": mo.md(f"```python\n{part('def layer_cut', 'def balance')}\n```"),
                    "Plan, squeeze, save (6 to 8)": mo.md(
                        f"```python\n{part('def balance', 'if __name__')}\n```"
                    ),
                    "PyTorch": mo.md(f"```python\n{TORCH_CODE}\n```"),
                }
            ),
            mo.hstack(
                [
                    mo.download(CODE.encode(), filename="cuts.py", label="Download cuts.py"),
                    mo.download(
                        TORCH_CODE.encode(), filename="train_parallel.py", label="Download train_parallel.py"
                    ),
                ],
                justify="start",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Check yourself

    Drag each cause to what you see.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What is wrong?",
            left=[
                "8 GPUs in line, as fast as one",
                "16 parts per layer are slower than 8",
                "4,096 GPUs, but only 2,048 examples",
                "Adding GPUs doesn't free any memory",
                "One cable is full, all others are quiet",
                "Results get worse, though no GPU ever waits",
                "With 2 bits, a weight never moves",
                "One GPU in line is always busy, the rest often wait",
                "Half a day of work is gone after a crash",
            ],
            right=[
                "One server adds up all gradients",
                "The batch isn't cut into pieces",
                "The gradients are computed with old weights",
                "The layer is spread over two boxes",
                "Every GPU keeps a copy of the whole model",
                "The batch can't be shared any further",
                "The model is saved too rarely",
                "Small gradients are rounded to zero and forgotten",
                "The layers aren't shared out evenly",
            ],
            correct_matches={0: 1, 1: 3, 2: 5, 3: 4, 4: 0, 5: 2, 6: 7, 7: 8, 8: 6},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** how the text is cut for very long inputs ([Ring Attention](https://arxiv.org/abs/2310.01889), [Ulysses](https://arxiv.org/abs/2309.14509)), how data is loaded fast enough, and continuing with fewer GPUs while a machine is repaired.
    """)
    return


if __name__ == "__main__":
    app.run()
