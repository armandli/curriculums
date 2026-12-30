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
# title = "Scaling reinforcement learning: from one player to thousands of GPUs"
# summary = "See why trial and error needs so many games, run a small cluster, keep its data fresh, cure sick training runs, and use open scaling laws to price a skill, from board games to language models."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Scaling reinforcement learning")

with app.setup:
    import sys
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = playing, orange = learning, green = good,
    # purple = what you choose, red = lost or broken, grey = waiting or neutral.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { plain: "#8a8f98", play: "#2f7fe0", learn: "#e8650a", good: "#15a88a", now: "#a44bb3", bad: "#e0442e" };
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

    # A small cluster: P players and one learner. A game lasts 1 on average, a batch is P games.
    CLUSTER = r"""
    const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));
    const total = (a, f) => a.reduce((s, v) => s + f(v), 0);
    const panel = (title, ...nodes) => { const d = div(""), b = document.createElement("b"); b.textContent = title; b.style.cssText = "display:block;margin-bottom:4px"; d.append(b, ...nodes); return d; };
    const choose = (model, key, list) => list.map(([v, t]) => [v, button(t, () => { model.set(key, v); model.save_changes(); })]);
    const press = (list, now) => list.forEach(([v, b]) => b.setAttribute("aria-pressed", v === now));
    const flat = () => { const r = div("bar"); r.style.alignItems = "flex-start"; r.style.gap = "26px"; return r; };
    const big = v => v >= 9.95e5 ? (v / 1e6).toPrecision(2) + " million" : v >= 1000 ? Math.round(+v.toPrecision(3)).toLocaleString("en") : v >= 10 ? v.toFixed(0) : v.toPrecision(2);
    const simulate = (mode, P, spread, L, rounds, seed) => { const r = rng(seed), len = () => Math.exp(spread * r.n() - spread * spread / 2), play = [], learn = [], lags = []; let t = 0;
      if (mode === "sync" || mode === "cut") for (let k = 0; k < rounds; k++) { const d = range(P, len), end = mode === "sync" ? Math.max(...d) : [...d].sort((a, b) => a - b)[Math.max(0, Math.ceil(P * .6) - 1)];
        d.forEach((v, p) => play.push([p, t, t + Math.min(v, end), v > end])); learn.push([t + end, t + end + L]); t += end + L; lags.push(0); }
      else { const pub = [0], at = x => { let v = 0; while (v + 1 < pub.length && pub[v + 1] <= x) v++; return v; }, who = range(P, p => ({ p, s: 0, e: len() })), queue = []; let busy = 0;
        while (learn.length < rounds) { const next = who.reduce((a, b) => a.e < b.e ? a : b);
          if (queue.length >= P && busy <= next.e) { const batch = queue.splice(0, P), s = Math.max(busy, batch[P - 1].e), v = pub.length - 1;
            batch.forEach(g => lags.push(v - (mode === "fly" ? (at(g.s) + at(g.e)) / 2 : at(g.s)))); busy = s + L; learn.push([s, busy]); pub.push(busy);
            who.forEach(g => { if (g.wait) { g.wait = false; g.s = Math.max(s, g.s); g.e = g.s + g.d; } }); continue; }
          play.push([next.p, next.s, next.e, false]); queue.push({ s: next.s, e: next.e }); const d = len();
          if (queue.length >= 4 * P) Object.assign(next, { wait: true, d, s: next.e, e: Infinity }); else Object.assign(next, { s: next.e, e: next.e + d }); }
        t = learn[learn.length - 1][1]; }
      return { play, learn, playing: total(play, g => Math.max(0, Math.min(t, g[2]) - g[1])) / (P * t), learning: total(learn, g => g[1] - g[0]) / t, updates: learn.length / t, lag: total(lags, v => v) / lags.length }; };
    """

    # Name, year, accelerator-years (chips differ!), story, link. Numbers are from the papers.
    RUNS = [
        ["Hex, 200 agents", 2021, 0.057, "The whole scaling study of section 5: 500 hours on rented gaming cards.", "2104.03113"],
        ["KataGo (Go)", 2019, 1.4, "Stronger than ELF OpenGo after 19 days on about 27 GPUs. Better ideas cut the bill about 50 times.", "1902.10565"],
        ["DeepSeek-R1-Zero", 2025, 11.4, "About 100,000 GPU-hours of RL to teach a language model to reason. Only 3.75% of what its pre-training took.", "2510.13786"],
        ["ScaleRL, longest run", 2025, 11.4, "100,000 GPU-hours on one 8-billion-weight model, to test a forecast made halfway.", "2510.13786"],
        ["AlphaZero (Go)", 2017, 41, "5,000 chips played, 64 learned. Total as estimated in the KataGo paper.", "1712.01815"],
        ["ScaleRL, whole study", 2025, 45.7, "More than 400,000 GPU-hours to find out how RL on language models scales.", "2510.13786"],
        ["ELF OpenGo (Go)", 2019, 74, "An open rebuild of AlphaZero: 2,000 GPUs played for about two weeks, 8 learned.", "1902.04522"],
        ["OpenAI Five, second run", 2019, 154, "Dota 2 in 55 days with 512 learning GPUs, 512 GPUs choosing moves and 51,200 processor cores running the game. GPU total: our own estimate from these numbers.", "1912.06680"],
    ]

    # Symptom, what the dashboard shows, answers (the first is right), why.
    CASES = [
        ["GPUs sit idle", "Players: busy 35% of the time. All wait for the last few long games of every round.", ["Let players run on, without rounds", "Buy more players", "Use a smaller learning step"], "More players make the wait longer: the slowest of N gets slower as N grows. DD-PPO cuts stragglers off once 60% are done; Kimi K2 pauses long games and resumes them in the next round; AReaL and PipelineRL drop rounds altogether."],
        ["Scores collapse after a day", "The learner is 100% busy. The data it reads is 15 versions old, and getting older.", ["Move machines from playing to learning", "Allow even older data", "Add more players"], "In a study with 59 runs, all 8 collapses had data more than 15 versions old and too few learners. Balance the two groups first, then cap the age."],
        ["It learns, but stops too low", "Same weights, same words: the players and the learner compute slightly different chances.", ["Use more exact numbers in the last layer", "Train longer", "Raise the reward"], "The correction for old data divides two chances, so rounding errors count twice. In ScaleRL, 32-bit numbers in the last layer lifted the ceiling from 0.52 to 0.61."],
        ["Every update takes minutes", "Each round, the new weights are sent through one machine and a disk.", ["Send weights from GPU to GPU, in parallel", "Update the players once a day", "Use fewer players"], "Direct transfer takes about 2 seconds in LlamaRL and under 30 seconds for Kimi K2 with a trillion weights. AReaL-DTE sends only what changed: under 2% of the values per step in its tests."],
        ["Twice the machines, same speed", "The batch was doubled three times. Steps are hardly better than before.", ["Stop growing the batch; harder tasks or more runs", "Double it again", "Save the model more often"], "Beyond the critical batch size, extra games say what the others said already. Harder tasks are noisier and can use larger batches."],
        ["The run dies every two hours", "16,000 GPUs. A different machine fails each time, and all work since last night is lost.", ["Save often, and restart without the bad machine", "Hope for better luck", "Save once a week, to save time"], "At this scale failures are routine: Llama 3's pre-training had 419 surprise stops in 54 days on 16,000 GPUs. Test machines before each run, and let a lost player cost one game, not the run."],
        ["Lopsided data after a restart", "The first batches after each restart contain mostly short games.", ["Fill the first batch with finished games from before the stop", "Reward long answers", "Restart more often"], "Short games finish first. In MiMo-V2.6 this also spoiled the forecasts of game length, and the memory overflowed. Its cure: reuse finished games in the first step, if they aren't too old."],
        ["Reward soars, quality doesn't", "The tests pass, but people say the code is wrong.", ["Read samples, and close the loophole in the reward", "Add compute", "Lower the batch size"], "More compute searches harder, for loopholes too. MiMo-V2.6 isolates its environments and checks finished games for cheating."],
    ]

    CODE = r'''
    """Small tools for large RL runs. Needs only numpy."""

    import asyncio
    import math

    import numpy as np


    def clipped_weights(new_logp, old_logp, cap=1.0):
        """How much to trust old samples: min(new / old probability, cap), as in V-trace."""
        gap = np.asarray(new_logp, float) - np.asarray(old_logp, float)
        return np.exp(np.minimum(gap, math.log(cap)))


    async def train(players=8, batch=16, updates=300, max_lag=4, step=0.5, seed=0):
        """Players never wait for the learner. Samples older than max_lag versions are dropped."""
        rng = np.random.default_rng(seed)
        pay = np.array([0.2, 0.5, 0.8])  # chance that each of three moves wins
        now = {"logits": np.zeros(3), "version": 0}  # the published policy
        games = asyncio.Queue(maxsize=4 * batch)  # a full queue slows the players down
        dropped = 0

        def log_policy(logits):
            return logits - np.log(np.exp(logits).sum())

        async def play():
            while True:
                version, logp = now["version"], log_policy(now["logits"])
                move = rng.choice(3, p=np.exp(logp))
                await asyncio.sleep(rng.exponential(0.001))  # games differ in length
                won = float(rng.random() < pay[move])
                await games.put((version, move, logp[move], won))

        crew = [asyncio.create_task(play()) for _ in range(players)]
        try:
            while now["version"] < updates:
                data = []
                while len(data) < batch:
                    game = await games.get()
                    if now["version"] - game[0] <= max_lag:
                        data.append(game)
                    else:
                        dropped += 1
                _, move, old, won = (np.array(column) for column in zip(*data))
                logp = log_policy(now["logits"])
                trust = clipped_weights(logp[move], old)
                better = trust * (won - won.mean())
                slope = (np.eye(3)[move] - np.exp(logp)).T @ better / batch
                now["logits"] = now["logits"] + step * slope
                now["version"] += 1  # publish: new games use the new policy
        finally:
            for task in crew:
                task.cancel()
            await asyncio.gather(*crew, return_exceptions=True)
        return np.exp(log_policy(now["logits"])), dropped


    def checkpoint_every(save_hours, hours_between_failures):
        """Best time between checkpoints, if saving is much faster than failing (Young, 1974)."""
        return math.sqrt(2 * save_hours * hours_between_failures)


    def curve(hours, start, ceiling, middle, steep):
        """Score after some GPU-hours: the S-curve of ScaleRL."""
        return start + (ceiling - start) / (1 + (middle / hours) ** steep)


    def fit_curve(hours, score, start):
        """Find ceiling, middle and steepness by trying a grid. start: score before RL."""
        hours, score = np.asarray(hours, float), np.asarray(score, float)
        ceiling = np.arange(0.4, 1.0001, 0.01)[:, None, None, None]
        middle = np.geomspace(100, 40_000, 60)[None, :, None, None]
        steep = np.arange(0.4, 2.21, 0.1)[None, None, :, None]
        error = ((curve(hours, start, ceiling, middle, steep) - score) ** 2).sum(-1)
        i, j, k = np.unravel_index(error.argmin(), error.shape)
        return float(ceiling[i, 0, 0, 0]), float(middle[0, j, 0, 0]), float(steep[0, 0, k, 0])


    def hours_for(target, start, ceiling, middle, steep):
        """GPU-hours to reach a score, or infinity if it lies above the ceiling."""
        if target >= ceiling:
            return math.inf
        if target <= start:
            return 0.0
        return middle * ((ceiling - start) / (target - start) - 1) ** (-1 / steep)


    if __name__ == "__main__":
        policy, dropped = asyncio.run(train())
        print("policy", policy.round(2), "dropped", dropped)
    '''
    CODE = dedent(CODE).strip() + "\n"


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
    """The lines of rl_scaling.py from one definition to another."""
    return CODE[CODE.index(start) : CODE.index(end) if end else None].strip()


@app.class_definition(hide_code=True)
class OneWin(anywidget.AnyWidget):
    """Two moves with nearly equal chances: how many games until you can tell them apart?"""

    _esm = (
        BASE
        + CLUSTER
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 210" }), say = div("say"), GAMES = [10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000];
      const [kn, show] = knobs(model, [["gain", "The better move wins more often by", 1, 20, 1, v => v + "%"], ["games", "Games per move", 0, 8, 1, v => GAMES[v].toLocaleString("en")]]); box.append(kn, svg, say); el.append(box);
      const phi = z => { const t = 1 / (1 + .2316419 * Math.abs(z)), p = Math.exp(-z * z / 2) / 2.5066283 * t * (.31938153 + t * (-.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z > 0 ? 1 - p : p; };
      const draw = () => { show(); svg.replaceChildren(); const d = model.get("gain") / 100, n = GAMES[model.get("games")], sd = .5 / Math.sqrt(n), X = v => 30 + (v - .3) / .6 * 680, top = 135;
        svg.append(make("line", { x1: 30, x2: 710, y1: 170, y2: 170, class: "axis" })); [.3, .4, .5, .6, .7, .8, .9].forEach(v => svg.append(make("text", { x: X(v), y: 188, "text-anchor": "middle" }, Math.round(100 * v) + "%"))); svg.append(make("text", { x: 370, y: 206, "text-anchor": "middle" }, "win rate you would measure"));
        [[.5, C.plain, "ordinary move"], [.5 + d, C.good, "better move"]].forEach(([m, col, t], i) => { const pts = range(241, k => { const v = m - 4 * sd + 8 * sd * k / 240; return [clamp(X(v), 30, 710), 170 - top * Math.exp(-(((v - m) / sd) ** 2) / 2)]; }); svg.append(make("polygon", { points: path([[pts[0][0], 170], ...pts, [pts[240][0], 170]]), fill: col, "fill-opacity": .45, stroke: col, "stroke-width": 2 })); svg.append(make("text", { x: X(m) + (i ? 6 : -6), y: 22, "text-anchor": i ? "start" : "end", class: "big halo" }, t)); });
        const right = phi(d * Math.sqrt(2 * n)), need = 2 / d ** 2;
        say.innerHTML = `<b>You would pick the better move ${(100 * right).toFixed(right > .995 ? 1 : 0)}% of the time.</b> ` + (n < need * .98 ? `For 98%, play about ${big(need)} games with each move.` : "Enough. But this tested one move, in one position."); };
      return listen(model, ["gain", "games"], draw);
    } };
    """
    )
    _css = BASE_CSS
    gain = traitlets.Int(5).tag(sync=True)
    games = traitlets.Int(3).tag(sync=True)


@app.class_definition(hide_code=True)
class Bills(anywidget.AnyWidget):
    """What published runs cost, on a scale where each step is ten times more."""

    runs = traitlets.List(RUNS).tag(sync=True)
    _esm = (
        BASE
        + CLUSTER
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 282" }), say = div("say"), R = model.get("runs"), X = v => 190 + (Math.log10(v) + 2) / 4.6 * 520; say.style.minHeight = "4.4em"; box.append(svg, say); el.append(box);
      const draw = () => { svg.replaceChildren(); const k = model.get("pick");
        [.01, .1, 1, 10, 100].forEach(v => svg.append(make("line", { x1: X(v), x2: X(v), y1: 4, y2: 246, class: "grid" }), make("text", { x: X(v), y: 262, "text-anchor": "middle" }, v))); svg.append(make("text", { x: 450, y: 279, "text-anchor": "middle" }, "years on one GPU or TPU"));
        R.forEach((r, i) => { const y = 8 + i * 30, g = make("g", { role: "button", tabindex: 0, "aria-label": r[0] }); g.style.cursor = "pointer"; const go = () => { model.set("pick", i); model.save_changes(); }; g.addEventListener("click", go); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
          g.append(make("rect", { x: 0, y: y - 3, width: 740, height: 28, fill: "transparent" }), make("text", { x: 182, y: y + 15, "text-anchor": "end" }, r[0]), make("rect", { x: X(.01), y, width: X(r[2]) - X(.01), height: 20, rx: 4, fill: i === k ? C.now : "#8a8f98", "fill-opacity": i === k ? 1 : .55 })); svg.append(g); });
        const r = R[k], link = document.createElement("a"); link.href = "https://arxiv.org/abs/" + r[4]; link.target = "_blank"; link.rel = "noopener"; link.style.color = "inherit"; link.textContent = `${r[0]} (${r[1]})`; const b = document.createElement("b"); b.append(link, `: about ${r[2] < 1 ? Math.round(r[2] * 365) + " days" : r[2] + " years"} on one chip. `); say.replaceChildren(b, r[3]); };
      return listen(model, ["pick"], draw);
    } };
    """
    )
    _css = BASE_CSS
    pick = traitlets.Int(4).tag(sync=True)


@app.class_definition(hide_code=True)
class Cluster(anywidget.AnyWidget):
    """Players and one learner on a shared clock, with four ways to organize them."""

    _esm = (
        BASE
        + CLUSTER
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 292" }), say = div("say"), MODES = choose(model, "mode", [["sync", "Rounds: wait for all"], ["cut", "Rounds: stop at 60%"], ["async", "No rounds"], ["fly", "No rounds, swap brains mid-game"]]); bar.append(...MODES.map(m => m[1])); say.style.minHeight = "4.4em";
      const [kn, show] = knobs(model, [["players", "Players", 2, 7, 1, v => 2 ** v], ["spread", "Game lengths vary", 0, 1.2, .1, v => v < .15 ? "hardly" : v < .65 ? "some" : v < .95 ? "a lot" : "wildly"], ["learn", "Learning takes", .1, 2, .1, v => v.toFixed(1) + " games"]]); box.append(bar, kn, svg, say); el.append(box);
      const draw = () => { show(); press(MODES, model.get("mode")); svg.replaceChildren(); const P = 2 ** model.get("players"), mode = model.get("mode"), sim = simulate(mode, P, model.get("spread"), model.get("learn"), P > 32 ? 40 : 80, 5), W = 7, X = t => 70 + t / W * 660, n = Math.min(P, 16), h = 208 / n;
        svg.append(make("text", { x: 0, y: 14, class: "big" }, "players"), make("text", { x: 0, y: 30 }, P > n ? `(${n} of ${P})` : ""), make("text", { x: 0, y: 238, class: "big" }, "learner")); svg.append(make("rect", { x: 70, y: 0, width: 660, height: 208, fill: "#8a8f98", "fill-opacity": .13 }), make("rect", { x: 70, y: 220, width: 660, height: 28, fill: "#8a8f98", "fill-opacity": .13 }));
        sim.play.forEach(([p, a, b, cut]) => { if (p < n && a < W) svg.append(make("rect", { x: X(a) + .7, y: p * h + 1, width: Math.max(1, X(Math.min(b, W)) - X(a) - 1.4), height: h - 2, rx: 2, fill: C.play, "fill-opacity": cut ? .4 : .85 })); });
        sim.learn.forEach(([a, b]) => { if (a < W) { svg.append(make("rect", { x: X(a) + .7, y: 220, width: Math.max(1, X(Math.min(b, W)) - X(a) - 1.4), height: 28, rx: 2, fill: C.learn })); if (b < W) svg.append(make("line", { x1: X(b), x2: X(b), y1: 0, y2: 218, stroke: C.learn, "stroke-dasharray": "3 4" })); } });
        svg.append(make("text", { x: 70, y: 268 }, "time →   grey: waiting   dashed: new brain published" + (mode === "cut" ? "   pale: stopped early" : "")));
        say.innerHTML = `<b>Players busy ${Math.round(100 * sim.playing)}%, learner ${Math.round(100 * sim.learning)}%. ${sim.updates.toFixed(2)} updates per game time. Data is ${sim.lag < .05 ? "fresh" : sim.lag.toFixed(1) + " versions old"}.</b> ` + ({ sync: "Everyone waits for the longest game, then for the learner. Add players or vary the lengths, and it gets worse.", cut: "Less waiting. The stopped games are used unfinished, so the learner must guess how they would have ended.", async: sim.learning > .97 && sim.playing < .9 ? "The learner is too slow: finished games pile up, age in the queue, and players must pause." : "Nobody waits. The price: each game was played by an older brain.", fly: sim.learning > .97 && sim.playing < .9 ? "Swapping brains can't help when games age in the queue. The learner is too slow." : "Players take over new weights without stopping, so the end of each game is fresher than its start." })[mode]; };
      return listen(model, ["mode", "players", "spread", "learn"], draw);
    } };
    """
    )
    _css = BASE_CSS
    mode = traitlets.Unicode("sync").tag(sync=True)
    players = traitlets.Int(4).tag(sync=True)
    spread = traitlets.Float(0.8).tag(sync=True)
    learn = traitlets.Float(0.5).tag(sync=True)


@app.class_definition(hide_code=True)
class Tap(anywidget.AnyWidget):
    """Walk downhill with old information. Drag the point: age of the data and step size."""

    _esm = (
        BASE
        + CLUSTER
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 260" }), say = div("say"), limit = d => 2 * Math.sin(Math.PI / (4 * d + 2)), X = d => 45 + d * 25, Y = h => 215 - h / 2.1 * 200;
      const put = (l, s) => { model.set("lag", clamp(Math.round(l), 0, 10)); model.set("step", Math.round(clamp(s, .02, 2.1) * 50) / 50); model.save_changes(); };
      bar.append(button("Fresh data", () => put(0, .3)), button("4 versions old", () => put(4, .3)), button("8 versions old", () => put(8, .3)), button("8 old, smaller step", () => put(8, .08))); box.append(bar, svg, say); el.append(box);
      const dot = make("circle", { r: 9, fill: C.now, class: "handle", tabindex: 0, role: "slider", "aria-label": "age of the data and step size" }), back = make("g"); svg.append(back, dot); follow(svg, dot, (x, y) => put((x - 45) / 25, (215 - y) / 200 * 2.1)); arrows(dot, (a, b) => put(model.get("lag") + a, model.get("step") + .04 * b));
      const draw = () => { const d = model.get("lag"), h = model.get("step"), L = limit(d); back.replaceChildren(); const edge = range(101, i => [X(i / 10), Y(limit(i / 10))]);
        back.append(make("polygon", { points: path([[X(0), Y(0)], ...edge, [X(10), Y(0)]]), fill: C.good, "fill-opacity": .22 }), make("polygon", { points: path([[X(0), Y(2.1)], ...edge, [X(10), Y(2.1)]]), fill: C.bad, "fill-opacity": .16 }));
        back.append(make("text", { x: X(0) + 8, y: Y(.1), class: "big" }, "settles"), make("text", { x: X(5.5), y: Y(1.3), class: "big" }, "blows up"), make("text", { x: 170, y: 252, "text-anchor": "middle" }, "age of the data (versions)"), make("text", { x: 14, y: 115, "text-anchor": "middle", transform: "rotate(-90 14 115)" }, "step size")); [0, 5, 10].forEach(v => back.append(make("text", { x: X(v), y: 233, "text-anchor": "middle" }, v)));
        dot.setAttribute("cx", X(d)); dot.setAttribute("cy", Y(h)); const x = Array(d + 1).fill(1); for (let i = 0; i < 80; i++) x.push(x[x.length - 1] - h * x[x.length - 1 - d]); const U = i => 350 + i / 80 * 380, V = v => 110 - clamp(v, -1.8, 1.8) / 1.8 * 100, ok = h < L - 1e-9;
        back.append(make("rect", { x: 350, y: 10, width: 380, height: 200, fill: "#8a8f98", "fill-opacity": .1 }), make("line", { x1: 350, x2: 730, y1: 110, y2: 110, stroke: C.good, "stroke-dasharray": "5 4", "stroke-width": 2 }), make("text", { x: 726, y: 104, "text-anchor": "end", class: "halo" }, "best policy"), make("polyline", { points: path(x.slice(d).map((v, i) => [U(i), V(v)])), fill: "none", stroke: ok ? C.learn : C.bad, "stroke-width": 2.5 }), make("text", { x: 540, y: 233, "text-anchor": "middle" }, "80 updates →"));
        say.innerHTML = `<b>${ok ? h > 1 / (d + 1) * Math.pow(d / (d + 1), d) + 1e-9 && d ? "It swings, then settles." : d ? "It settles." : h > 1 ? "It hops across the goal, then settles." : "It walks straight to the goal." : "It overshoots more each time."}</b> With data ${d} ${d === 1 ? "version" : "versions"} old, steps must stay below ${L.toFixed(2)}.` + (d ? " Like a shower tap with a long pipe: you react to water you set earlier." : ""); };
      return listen(model, ["lag", "step"], draw);
    } };
    """
    )
    _css = BASE_CSS
    lag = traitlets.Int(4).tag(sync=True)
    step = traitlets.Float(0.3).tag(sync=True)


@app.class_definition(hide_code=True)
class Ratio(anywidget.AnyWidget):
    """Judge a new policy with games of the old one, in three ways."""

    _esm = (
        BASE
        + CLUSTER
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), row = flat(), say = div("say"), PAY = [.05, .1, .2, .3, .45, .6, .75, .9], bell = m => { const w = PAY.map((_, i) => Math.exp(-((i - m) ** 2) / 3.4)), s = total(w, v => v); return w.map(v => v / s); }, old = bell(2);
      const [kn, show] = knobs(model, [["shift", "The new policy moved on by", 0, 5, .25, v => v.toFixed(2)], ["games", "Old games", 16, 256, 16, v => v]]); say.style.minHeight = "4.4em"; box.append(kn, row, say); el.append(box);
      const draw = () => { show(); const now = bell(2 + model.get("shift")), n = model.get("games"), true_ = total(now, (v => v)) && now.reduce((s, p, i) => s + p * PAY[i], 0), r = rng(9), est = [[], [], []];
        for (let k = 0; k < 150; k++) { let a = 0, b = 0, c = 0, cw = 0; for (let g = 0; g < n; g++) { let u = r.u(), m = 0; while (m < 7 && (u -= old[m]) > 0) m++; const win = r.u() < PAY[m] ? 1 : 0, w = now[m] / old[m], q = Math.min(1, w); a += win; b += w * win; c += q * win; cw += q; } est[0].push(a / n); est[1].push(b / n); est[2].push(c / cw); }
        const p = make("svg", { viewBox: "0 0 250 200" }); p.style.width = "250px"; PAY.forEach((v, i) => { const x = 8 + i * 30; p.append(make("rect", { x, y: 170 - old[i] * 380, width: 12, height: old[i] * 380, fill: "#8a8f98", "fill-opacity": .6 }), make("rect", { x: x + 13, y: 170 - now[i] * 380, width: 12, height: now[i] * 380, fill: C.now }), make("text", { x: x + 12, y: 184, "text-anchor": "middle" }, Math.round(v * 100) + "%")); }); p.append(make("text", { x: 125, y: 199, "text-anchor": "middle" }, "chance that each move wins"));
        const s = make("svg", { viewBox: "0 0 440 200" }), X = v => 10 + clamp(v, 0, 1.4) / 1.4 * 420; s.style.width = "440px"; [["just average", C.plain], ["weigh by new / old", C.good], ["weigh, but never above 1", C.play]].forEach(([t, col], j) => { const y = 20 + j * 54; s.append(make("text", { x: 10, y: y - 5 }, t)); est[j].forEach((v, k) => s.append(make("circle", { cx: X(v), cy: y + 6 + (k * 7) % 26, r: 2.6, fill: col, "fill-opacity": .6 }))); }); s.append(make("line", { x1: X(true_), x2: X(true_), y1: 6, y2: 172, stroke: C.now, "stroke-width": 2.5 })); [0, .5, 1].forEach(v => s.append(make("text", { x: X(v), y: 197, "text-anchor": "middle" }, v))); s.append(make("text", { x: X(true_), y: 184, "text-anchor": "middle" }, "truth"));
        row.replaceChildren(panel("Old policy (grey), new policy (purple)", p), panel("150 estimates of the new policy's win rate", s)); const mean = e => total(e, v => v) / e.length, sd = e => { const m = mean(e); return Math.sqrt(total(e, v => (v - m) ** 2) / e.length); };
        say.innerHTML = `<b>Typical miss: averaging ${Math.hypot(mean(est[0]) - true_, sd(est[0])).toFixed(2)}, weighing ${Math.hypot(mean(est[1]) - true_, sd(est[1])).toFixed(2)}, capped ${Math.hypot(mean(est[2]) - true_, sd(est[2])).toFixed(2)}.</b> ` + (model.get("shift") < .5 ? "While the policies agree, all three work." : model.get("shift") < 2.5 ? "Averaging judges the old policy. Weighing hits the truth on average, the cap keeps it calm but a little behind." : "Too far. The old games hardly contain the new moves: weighing depends on a few lucky games, and the cap lags behind. No formula replaces fresh data."); };
      return listen(model, ["shift", "games"], draw);
    } };
    """
    )
    _css = BASE_CSS
    shift = traitlets.Float(1.5).tag(sync=True)
    games = traitlets.Int(64).tag(sync=True)


@app.class_definition(hide_code=True)
class Batch(anywidget.AnyWidget):
    """Noisy update directions, and what a larger batch buys."""

    _esm = (
        BASE
        + CLUSTER
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), row = flat(), say = div("say"); const [kn, show] = knobs(model, [["size", "Batch size", 4, 17, 1, v => big(2 ** v)], ["hard", "Critical batch size of the task", 7, 14, 1, v => big(2 ** v)]]); box.append(kn, row, say); el.append(box);
      const draw = () => { show(); const B = 2 ** model.get("size"), K = 2 ** model.get("hard"), r = rng(4), sd = Math.sqrt(K / B / 2), s = make("svg", { viewBox: "0 0 260 220" }), O = [90, 110], G = 85; s.style.width = "260px";
        for (let i = 0; i < 40; i++) { let dx = G * (1 + sd * r.n()), dy = G * sd * r.n(); const f = Math.min(1, 105 / Math.hypot(dx, dy)); s.append(make("line", { x1: O[0], y1: O[1], x2: O[0] + dx * f, y2: O[1] + dy * f, stroke: C.learn, "stroke-opacity": .45, "stroke-width": 1.5 })); } arrow(s, O[0], O[1], O[0] + G, O[1], C.good, 4); s.append(make("text", { x: O[0] + G + 12, y: O[1] + 4, class: "big halo" }, "best"));
        const c = make("svg", { viewBox: "0 0 430 220" }), X = v => 40 + (Math.log2(v) - 4) / 13 * 375, Y = v => 185 - clamp(Math.log10(v) / 3, 0, 1) * 170; c.style.width = "430px"; const pts = range(66, i => 2 ** (4 + i / 5)); [1, 10, 100, 1000].forEach(v => c.append(make("line", { x1: 40, x2: 415, y1: Y(v), y2: Y(v), class: "grid" }), make("text", { x: 34, y: Y(v) + 4, "text-anchor": "end" }, v + "×")));
        c.append(make("polyline", { points: path(pts.map(v => [X(v), Y(1 + K / v)])), fill: "none", stroke: C.learn, "stroke-width": 3 }), make("polyline", { points: path(pts.map(v => [X(v), Y(1 + v / K)])), fill: "none", stroke: C.play, "stroke-width": 3 }), make("line", { x1: X(K), x2: X(K), y1: 15, y2: 185, stroke: "#8a8f98", "stroke-dasharray": "4 4" }), make("text", { x: X(K), y: 12, "text-anchor": "middle" }, "critical"));
        c.append(make("circle", { cx: X(B), cy: Y(1 + K / B), r: 6, fill: C.now }), make("circle", { cx: X(B), cy: Y(1 + B / K), r: 6, fill: C.now }), make("text", { x: 227, y: 217, "text-anchor": "middle" }, "batch size →")); [16, 512, 16384].forEach(v => c.append(make("text", { x: X(v), y: 200, "text-anchor": "middle" }, big(v))));
        row.replaceChildren(panel("Directions from 40 batches", s), panel("Steps needed (orange), games needed (blue)", c)); const x = B / K;
        say.innerHTML = `<b>${(1 + 1 / x).toPrecision(3)} times the fewest steps, ${(1 + x).toPrecision(3)} times the fewest games.</b> ` + (x < .3 ? "Noisy steps. Doubling the batch almost halves the number of steps: more machines help." : x > 3 ? "All batches agree already. More games per step are mostly wasted." : "Near the critical size, you pay about twice the minimum of both."); };
      return listen(model, ["size", "hard"], draw);
    } };
    """
    )
    _css = BASE_CSS
    size = traitlets.Int(7).tag(sync=True)
    hard = traitlets.Int(10).tag(sync=True)


@app.class_definition(hide_code=True)
class Failures(anywidget.AnyWidget):
    """One day on a large cluster that must restart whenever a GPU fails."""

    _esm = (
        BASE
        + CLUSTER
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 235" }), say = div("say"), D = 2 / 60, STEPS = [2, 5, 10, 15, 20, 30, 45, 60, 90, 120, 240, 480], kind = h => h >= 1.5 ? h.toFixed(1) + " hours" : Math.round(h * 60) + " minutes";
      const [kn, show] = knobs(model, [["gpus", "GPUs", 10, 17, 1, v => (2 ** v).toLocaleString("en")], ["every", "Save every", 0, 11, 1, v => STEPS[v] < 60 ? STEPS[v] + " min" : STEPS[v] / 60 + " h"]]); box.append(kn, svg, say); el.append(box);
      const draw = () => { show(); svg.replaceChildren(); const M = 30000 / 2 ** model.get("gpus"), tau = STEPS[model.get("every")] / 60, eff = t => t / (M * (Math.exp((t + D) / M) - 1)), r = rng(12), X = t => 10 + t / 24 * 720; let t = 0, kept = 0, seg = [], fails = [], next = -M * Math.log(1 - r.u());
        while (t < 24) { const end = t + tau + D; if (next < end) { seg.push([t, Math.min(24, next), C.bad]); fails.push(next); t = next; next = t - M * Math.log(1 - r.u()); } else { seg.push([t, Math.min(24, t + tau), C.learn], [t + tau, Math.min(24, end), "#8a8f98"]); t = end; } if (seg.length > 4000) break; }
        svg.append(make("text", { x: 10, y: 14, class: "big" }, "One day: kept work (orange), saving (grey), lost work (red)")); const thin = X(tau + D) - X(0) < 5, share = D / (tau + D); seg.forEach(([a, b, c]) => { if (b <= a) return; const w = Math.max(.5, X(b) - X(a)), save = c === "#8a8f98"; if (!thin || c === C.bad) svg.append(make("rect", { x: X(a), y: 24, width: w, height: 34, fill: c, "fill-opacity": .85 })); else if (!save) { const full = X(Math.min(24, a + tau + D)) - X(a) + .3; svg.append(make("rect", { x: X(a), y: 24, width: full, height: 34 * (1 - share), fill: C.learn }), make("rect", { x: X(a), y: 58 - 34 * share, width: full, height: 34 * share, fill: "#8a8f98" })); } }); fails.forEach(f => { if (f < 24) svg.append(make("text", { x: X(f), y: 72, "text-anchor": "middle", style: `fill:${C.bad};font-weight:700` }, "×")); });
        const U = m => 60 + Math.log(m / 2) / Math.log(240) * 660, V = e => 205 - e * 110, pts = range(121, i => 2 * 240 ** (i / 120)); [0, .5, 1].forEach(e => svg.append(make("line", { x1: 60, x2: 720, y1: V(e), y2: V(e), class: "grid" }), make("text", { x: 54, y: V(e) + 4, "text-anchor": "end" }, Math.round(100 * e) + "%"))); svg.append(make("polyline", { points: path(pts.map(m => [U(m), V(eff(m / 60))])), fill: "none", stroke: C.learn, "stroke-width": 3 }), make("circle", { cx: U(tau * 60), cy: V(eff(tau)), r: 7, fill: C.now })); [2, 10, 60, 480].forEach(m => svg.append(make("text", { x: U(m), y: 221, "text-anchor": "middle" }, m < 60 ? m + " min" : m / 60 + " h"))); svg.append(make("text", { x: 390, y: 234, "text-anchor": "middle" }, "time between saves"), make("text", { x: 64, y: 90 }, "useful time, on average"));
        const best = pts.reduce((a, b) => eff(a / 60) > eff(b / 60) ? a : b); say.innerHTML = `<b>Something fails every ${kind(M)}. On average, ${Math.round(100 * eff(tau))}% of the time is useful.</b> ` + (eff(tau) > eff(best / 60) - .01 ? "That is about the best you can do" + (M < .5 ? ": at this size, the whole cluster must not stop for one machine." : ".") : tau * 60 > best ? `Each failure costs too much work. Save about every ${kind(best / 60)}.` : `Too much time goes into saving. Save about every ${kind(best / 60)}.`); };
      return listen(model, ["gpus", "every"], draw);
    } };
    """
    )
    _css = BASE_CSS
    gpus = traitlets.Int(14).tag(sync=True)
    every = traitlets.Int(9).tag(sync=True)


@app.class_definition(hide_code=True)
class Clinic(anywidget.AnyWidget):
    """Eight sick training runs. Pick the cure, then read what real teams found."""

    cases = traitlets.List(CASES).tag(sync=True)
    _esm = (
        BASE
        + CLUSTER
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), tabs = div("bar"), body = div(""); body.style.cssText = "border:1px solid #8a8f9866;border-radius:8px;padding:12px 16px;min-height:15em"; box.append(tabs, body); el.append(box); const S = model.get("cases");
      const draw = () => { const k = model.get("case"), got = model.get("answers"); tabs.replaceChildren(...S.map((c, i) => { const b = button((got[i] === 0 ? "✓ " : "") + (i + 1), () => { model.set("case", i); model.save_changes(); }); b.setAttribute("aria-label", c[0]); b.setAttribute("aria-pressed", i === k); return b; }));
        const [name, sees, cures, why] = S[k], h = document.createElement("b"), p = div("say"), list = div(""), a = got[k], order = [0, 1, 2].map(i => (i + k * 2 + 1) % 3), out = div("say"); h.style.fontSize = "16px"; h.textContent = name; p.textContent = sees; list.style.cssText = "display:grid;gap:7px;justify-items:start";
        list.append(...order.map(i => { const b = button(cures[i], () => { const n = [...model.get("answers")]; n[k] = i; model.set("answers", n); model.save_changes(); }); if (a === i) { const col = i ? C.bad : C.good; b.style.borderColor = col; b.style.background = col + "33"; } return b; }));
        out.innerHTML = a === 0 ? `<b>Right.</b> ` : a > 0 ? "<b>That makes it worse, or misses the cause.</b> Try another cure." : ""; if (a === 0) out.append(why); const done = got.filter(v => v === 0).length; if (done === S.length) { const d = document.createElement("b"); d.textContent = " All eight runs are healthy."; out.append(d); } body.replaceChildren(h, p, list, out); };
      return listen(model, ["case", "answers"], draw);
    } };
    """
    )
    _css = BASE_CSS
    case = traitlets.Int(0).tag(sync=True)
    answers = traitlets.List([-1] * 8).tag(sync=True)


@app.class_definition(hide_code=True)
class Hex(anywidget.AnyWidget):
    """The fitted scaling law for AlphaZero on the board game Hex."""

    _esm = (
        BASE
        + CLUSTER
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 290" }), say = div("say"), elo = (b, x) => clamp(510 * x - 430 * b - 4400, 570 - 270 * b, 0), X = x => 60 + (x - 9.5) / 8 * 660, Y = e => 20 - e / 2000 * 220, sup = v => [..."" + v].map(c => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]).join("");
      const [kn, show] = knobs(model, [["board", "Board", 3, 9, 1, v => v + " × " + v], ["compute", "Training compute", 9.5, 17.5, .1, v => { const e = Math.floor(v + 1e-9); return (10 ** (v - e)).toFixed(1) + " × 10" + sup(e); }]]); say.style.minHeight = "4.4em"; box.append(kn, svg, say); el.append(box);
      const draw = () => { show(); svg.replaceChildren(); const b = model.get("board"), x = model.get("compute"); [0, -500, -1000, -1500, -2000].forEach(e => svg.append(make("line", { x1: 60, x2: 720, y1: Y(e), y2: Y(e), class: "grid" }), make("text", { x: 54, y: Y(e) + 4, "text-anchor": "end" }, e || "perfect"))); [10, 11, 12, 13, 14, 15, 16, 17].forEach(v => svg.append(make("text", { x: X(v), y: 260, "text-anchor": "middle" }, "10" + sup(v)))); svg.append(make("text", { x: 390, y: 282, "text-anchor": "middle" }, "calculations during training"));
        for (let n = 3; n <= 9; n++) { const lo = (570 - 270 * n + 430 * n + 4400) / 510, hi = (430 * n + 4400) / 510, on = n === b, end = (570 - 270 * n); svg.append(make("polyline", { points: path([[X(9.5), Y(end)], [X(lo), Y(end)], [X(hi), Y(0)], [X(17.5), Y(0)]]), fill: "none", stroke: on ? C.now : "#8a8f98", "stroke-width": on ? 4 : 1.5, "stroke-opacity": on ? 1 : .6 }), make("text", { x: X((lo + hi) / 2) + 5, y: Y(end / 2) + 4, class: "halo" }, n + "×" + n)); }
        const e = elo(b, x), hi = (430 * b + 4400) / 510; svg.append(make("circle", { cx: X(x), cy: Y(e), r: 8, fill: C.now, class: "handle" })); const more = 10 ** Math.abs(hi - x);
        say.innerHTML = `<b>${e > -1 ? "As good as a perfect player." : e <= 571 - 270 * b ? "Still no better than random moves." : `${Math.round(-e)} Elo below perfect: it would win ${(100 / (1 + 10 ** (-e / 400))).toFixed(e < -700 ? 1 : 0)}% of games against a perfect player.`}</b> ` + (e > -1 ? `Perfect play needed ${more < 1.3 ? "about this much" : big(more) + " times less"}.` : `Perfect play takes ${big(more)} times more compute.`) + (b < 9 ? ` The next board size needs 7 times more for the same.` : ""); };
      return listen(model, ["board", "compute"], draw);
    } };
    """
    )
    _css = BASE_CSS
    board = traitlets.Int(7).tag(sync=True)
    compute = traitlets.Float(13.5).tag(sync=True)


@app.class_definition(hide_code=True)
class Forecast(anywidget.AnyWidget):
    """Stop a run early and forecast its end with two kinds of curve."""

    _esm = (
        BASE
        + CLUSTER
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 270" }), say = div("say"), R0 = .2, f = (c, a, m, q) => R0 + (a - R0) / (1 + (m / c) ** q), truth = c => f(c, .645, 4000, .9), X = c => 50 + c / 1e5 * 670, Y = v => 230 - (v - .2) / .6 * 215;
      const [kn, show] = knobs(model, [["cut", "Stop the run after", 5, 100, 5, v => v + ",000 GPU-hours"]]), again = button("Another run", () => { model.set("seed", model.get("seed") % 30 + 1); model.save_changes(); }), bar = div("bar"); bar.append(kn, again); say.style.minHeight = "4.4em"; box.append(bar, svg, say); el.append(box);
      const fits = d => { let s = [1e9], p = [1e9]; for (let a = .45; a <= 1.0001; a += .01) { for (let m = 300; m <= 40000; m *= 1.2) for (let q = .4; q <= 2.2; q += .15) { let e = 0; for (const [c, y] of d) e += (f(c, a, m, q) - y) ** 2; if (e < s[0]) s = [e, a, m, q]; }
          let x = 0, z = 0, xx = 0, xz = 0, ok = true; for (const [c, y] of d) { if (y >= a) { ok = false; break; } const u = Math.log(c), v = Math.log(a - y); x += u; z += v; xx += u * u; xz += u * v; } if (!ok) continue; const n = d.length, k = (n * xz - x * z) / (n * xx - x * x), h = (z - k * x) / n; let e = 0; for (const [c, y] of d) e += (a - Math.exp(h + k * Math.log(c)) - y) ** 2; if (e < p[0]) p = [e, a, h, k]; } return [s, p]; };
      const draw = () => { show(); svg.replaceChildren(); const cut = model.get("cut") * 1000, r = rng(model.get("seed")), all = range(75, i => { const c = 1e5 * (i + 1) / 75; return [c, truth(c) + .006 * r.n()]; }), used = all.filter(p => p[0] >= 1500 && p[0] <= cut + 1), [s, p] = fits(used), S = c => f(c, ...s.slice(1)), Q = c => p[1] - Math.exp(p[2] + p[3] * Math.log(c)), grid = range(100, i => 1000 * (i + 1));
        [.2, .4, .6, .8].forEach(v => svg.append(make("line", { x1: 50, x2: 720, y1: Y(v), y2: Y(v), class: "grid" }), make("text", { x: 44, y: Y(v) + 4, "text-anchor": "end" }, Math.round(100 * v) + "%"))); [0, 25, 50, 75, 100].forEach(v => svg.append(make("text", { x: X(v * 1000), y: 248, "text-anchor": v === 100 ? "end" : "middle" }, v + ",000".repeat(v > 0)))); svg.append(make("text", { x: 385, y: 266, "text-anchor": "middle" }, "GPU-hours"));
        svg.append(make("rect", { x: 50, y: 10, width: X(cut) - 50, height: 220, fill: C.now, "fill-opacity": .08 })); all.forEach(([c, y]) => svg.append(make("circle", { cx: X(c), cy: Y(y), r: 3, fill: c <= cut + 1 ? C.learn : "#8a8f98", "fill-opacity": c <= cut + 1 ? .9 : .4 })));
        const line = (F, a, col, dy, t) => svg.append(make("polyline", { points: path(grid.map(c => [X(c), Y(clamp(F(c), .2, .8))])), fill: "none", stroke: col, "stroke-width": 2.5 }), make("line", { x1: 560, x2: 720, y1: Y(Math.min(.8, a)), y2: Y(Math.min(.8, a)), stroke: col, "stroke-dasharray": "3 4", "stroke-width": 2 })); line(Q, p[1], C.bad); line(S, s[1], C.good);
        svg.append(make("text", { x: 60, y: 24, style: `fill:${C.good};font-weight:700` }, `S-curve: ceiling ${Math.round(100 * s[1])}%`), make("text", { x: 60, y: 42, style: `fill:${C.bad};font-weight:700` }, `power law: ceiling ${Math.round(100 * p[1])}%`)); const off = v => Math.abs(100 * (v - truth(1e5))).toFixed(1);
        say.innerHTML = `<b>At 100,000 hours, the S-curve is off by ${off(S(1e5))} points, the power law by ${off(Q(1e5))}. The true ceiling is 64.5%.</b> ` + (used.length < 14 ? "Too few points: press “Another run” and both forecasts jump." : cut < 6e4 ? (Math.abs(S(1e5) - truth(1e5)) < Math.abs(Q(1e5) - truth(1e5)) ? "The power law puts the ceiling too high. The S-curve sees it coming." : "Bad luck: in this run the S-curve does worse. In most runs it does better.") : "With this much data, there is little left to forecast."); };
      return listen(model, ["cut", "seed"], draw);
    } };
    """
    )
    _css = BASE_CSS
    cut = traitlets.Int(20).tag(sync=True)
    seed = traitlets.Int(1).tag(sync=True)


@app.class_definition(hide_code=True)
class Plan(anywidget.AnyWidget):
    """Price a training run: the ideal bill, then waiting, old answers and failures."""

    _esm = (
        BASE
        + CLUSTER
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 190" }), say = div("say"), MODES = choose(model, "mode", [["sync", "Rounds: wait for all"], ["fly", "No rounds"]]); bar.append(...MODES.map(m => m[1])); say.style.minHeight = "4.4em";
      const [kn, show] = knobs(model, [["target", "Target score", 40, 64, 1, v => v + "%"], ["gpus", "GPUs", 6, 14, 1, v => (2 ** v).toLocaleString("en")]]); box.append(bar, kn, svg, say); el.append(box);
      const draw = () => { show(); press(MODES, model.get("mode")); svg.replaceChildren(); const G = 2 ** model.get("gpus"), t = model.get("target") / 100, need = 4000 * (.445 / (t - .2) - 1) ** (-1 / .9), sim = simulate(model.get("mode"), 32, .8, .5, 80, 5), M = 30000 / G, D = 2 / 60, eff = Math.max(...range(200, i => { const u = .02 * 1.05 ** i; return u / (M * (Math.exp((u + D) / M) - 1)); }));
        const a = need, b = a * (1 + G / 2048), c = b / sim.playing, d = c / eff, parts = [["the skill itself", a, C.learn], ["large batches repeat themselves", b - a, C.play], ["players wait", c - b, "#8a8f98"], ["failures and saving", d - c, C.bad]], top = Math.max(d, 1e5), W = v => v / top * 640; let x = 10; parts.forEach(([n, v, col], i) => { svg.append(make("rect", { x, y: 20, width: Math.max(.5, W(v)), height: 44, fill: col, "fill-opacity": .9 }), make("rect", { x: 10, y: 82 + i * 26, width: 14, height: 14, rx: 3, fill: col }), make("text", { x: 32, y: 94 + i * 26 }, `${n}: ${big(Math.max(v, 1))} GPU-hours`)); x += W(v); });
        svg.append(make("line", { x1: 10 + W(1e5), x2: 10 + W(1e5), y1: 12, y2: 72, stroke: C.now, "stroke-width": 2.5 }), make("text", { x: 10 + W(1e5) + (W(1e5) > 520 ? -6 : 6), y: 11, "text-anchor": W(1e5) > 520 ? "end" : "start" }, "budget: 100,000")); const days = d / G / 24, ok = t >= .6 && days <= 4 && d <= 1e5;
        say.innerHTML = `<b>${big(d)} GPU-hours in ${days < 1 ? (24 * days).toFixed(0) + " hours" : days.toFixed(1) + " days"}.</b> ` + (ok ? "<b>Solved:</b> on time and within the budget." : t >= .6 ? (d > 1e5 && days > 4 ? "Too slow and too expensive." : d > 1e5 ? "Too expensive." : "Within the budget, but too slow.") : "The target is still below 60%. Raise it and watch the orange part grow."); };
      return listen(model, ["mode", "target", "gpus"], draw);
    } };
    """
    )
    _css = BASE_CSS
    mode = traitlets.Unicode("sync").tag(sync=True)
    target = traitlets.Int(55).tag(sync=True)
    gpus = traitlets.Int(9).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Scaling reinforcement learning: from one player to thousands of GPUs

    Reinforcement learning (RL) is learning by trial and error, and it needs an enormous number of trials. Where does all that computing go, how do you spread it over thousands of machines, and how much skill does it buy?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. One win<br/>says little"] -->|"so many games<br/>need many machines"| B["2. Split playing<br/>from learning"]
        B -->|"not waiting<br/>makes data old"| C["3. Old data<br/>misleads"]
        C -->|"even fresh data can't<br/>use every machine"| D["4. Large clusters<br/>hit walls"]
        D -->|"so what does more<br/>compute buy?"| E["5. Scaling laws<br/>price a skill"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: the words of reinforcement learning": mo.md(r"""
            A **policy** is the rule that picks the next move; here it is a neural network. It plays a **game** (or solves a task) and gets a **reward**, often just 1 for a win and 0 for a loss. Learning means making moves that led to rewards more likely. For a language model, a move is the next word and a game is one full answer.
            """),
            "Optional refresher: GPUs, clusters and GPU-hours": mo.md(r"""
            A **GPU** is a chip that does many small calculations at once (a **TPU** is Google's version). A **cluster** is many of them, wired together. Ten GPUs busy for 3 hours make 30 **GPU-hours**. That says how much work was paid for, not how long you waited.
            """),
            "Optional refresher: powers of ten and logarithms": mo.md(r"""
            $10^3 = 1000$, and the **logarithm** goes back: $\log_{10} 1000 = 3$. On a logarithmic axis, each equal step multiplies by the same number. A **power law** $y = c\,x^k$ becomes a straight line there, because $\log y = \log c + k \log x$.
            """),
            "Optional refresher: Elo ratings": mo.md(r"""
            Elo turns results into one number per player. Only the difference $\Delta$ matters: the stronger player wins with chance $1 / (1 + 10^{-\Delta/400})$. So 0 means 50%, 200 means 76%, and 400 means 91%.
            """),
            "Optional refresher: averages and their spread": mo.md(r"""
            Average $n$ yes/no results with chance $\tfrac12$. The average still jumps around the truth, typically by $0.5/\sqrt{n}$ (its **standard deviation**). Four times as many games halve it. About 98% of the time, a bell curve stays below its centre plus 2 standard deviations.
            """),
            "Optional refresher: steps downhill": mo.md(r"""
            Training measures an error and which way it falls, its **gradient**, then moves the weights a small **step** that way. The gradient comes from a **batch** of games, so it is an average, and averages of few games are noisy.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. One win says little

    Suppose one move wins slightly more often than another. After how many games would you notice?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(OneWin())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{spread of one win rate} = \frac{1}{2\sqrt{n}}", "After n games, for chances near 1/2 (see the refresher on averages)."),
            (r"\text{spread of the difference} = \sqrt{2}\cdot\frac{1}{2\sqrt{n}} = \frac{1}{\sqrt{2n}}", "Squares of independent spreads add, so two equal ones grow by √2."),
            (r"\delta \ge 2 \cdot \frac{1}{\sqrt{2n}}", "Demand that the true gain δ is at least two spreads. Then you pick right 98% of the time."),
            (r"n \ge \frac{2}{\delta^2}", "Solve for n. Half the gain needs four times the games."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    A labelled example tells a network the right answer. A won game only says that something in a few hundred moves was good. So RL pays with games, and the bills show it:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Bills())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    A year on a 2019 gaming card isn't a year on a 2024 data centre chip, so compare only the rough size. And notice KataGo: better ideas can beat 50 times more hardware.

    Most of the bill is for playing, not learning. AlphaZero used 5,000 chips to play and 64 to learn, and writing answers can take [over 90% of the time](https://arxiv.org/abs/2405.11143) when a language model trains with RL.

    ## 2. Split playing from learning

    So games are what we need, and games can be played side by side. Give every machine a copy of the policy, and let one learner collect the results. Try all four ways to organize them.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Cluster())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Why does waiting get worse with more players? Assume a game can end at any moment, equally likely however long it has lasted (*exponential* lengths, 1 on average).
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"N \text{ games running: first end after } \frac{1}{N}", "N games are N chances to end at every moment, so the first end comes N times sooner."),
            (r"\text{then } N-1 \text{ run: next end after } \frac{1}{N-1}", "A running game doesn't remember how long it has lasted. It all starts afresh."),
            (r"\text{all done after } \frac1N + \frac1{N-1} + \dots + \frac12 + 1", "Add up the pauses until the last game ends."),
            (r"N = 8: 2.7 \quad\; N = 1024: 7.5", "A player works for 1 of these. With 1,024 players, 87% of the time is waiting."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Each generation of systems removed the waiting that hurt most at the time:

    | System | How it splits the work | Result |
    | :--- | :--- | :--- |
    | [Gorila](https://arxiv.org/abs/1507.04296) (2015), [A3C](https://arxiv.org/abs/1602.01783) (2016) | every worker plays and learns, then sends its update | many machines, then one machine with 16 threads |
    | [Evolution strategies](https://arxiv.org/abs/1703.03864) (2017) | workers try random changes and send back only a score | walking in 10 minutes on 1,440 cores, against 11 hours on 18 |
    | [IMPALA](https://arxiv.org/abs/1802.01561), [Ape-X](https://arxiv.org/abs/1803.00933) (2018) | players send games, one central learner; no rounds | 250,000 game frames per second |
    | [SEED RL](https://arxiv.org/abs/1910.06591) (2019) | players only run the game; the central chip also picks the moves | 2.4 million frames per second |
    | [DD-PPO](https://arxiv.org/abs/1911.00357) (2019) | rounds, but stop the last 40% early | 107 times faster on 128 GPUs |
    | [Isaac Gym](https://arxiv.org/abs/2108.10470) (2021) | the game itself runs on the GPU, thousands at once | a simulated ant walks after 20 seconds on one GPU |

    Language models brought two new problems: the policy is huge, and answers differ wildly in length. These frameworks are open source:

    | Framework | Technique | Reported gain |
    | :--- | :--- | :--- |
    | [veRL](https://arxiv.org/abs/2409.19256) (HybridFlow) | one script steers all; the same GPUs write, then learn, with fast weight reshuffling | 1.5 to 20 times the throughput of earlier systems |
    | [OpenRLHF](https://arxiv.org/abs/2405.11143) | joins ready-made parts: Ray, vLLM for writing, DeepSpeed for learning | less code, faster writing |
    | [AReaL](https://arxiv.org/abs/2505.24298) | no rounds; writing pauses briefly for new weights; a cap on age | up to 2.77 times faster than rounds |
    | [PipelineRL](https://arxiv.org/abs/2509.19128) | new weights arrive in the middle of an answer | about 2 times faster learning on 128 GPUs |
    | [prime-rl](https://arxiv.org/abs/2512.16144) | the same, with answers written on separate machines; an earlier version ran on [volunteers' GPUs](https://arxiv.org/abs/2505.07291) | trained INTELLECT-3 on 512 GPUs |

    ## 3. Old data misleads

    Without rounds, the learner studies games from an older policy. What does that do? Drag the purple point: old data to the right, bolder steps up.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Tap())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This is learning at its simplest: one weight, whose distance to the best value is $x$. Each update moves it by a step $h$ times the distance that the old data shows. For data one version old, the limit can be found by hand.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"x_{t+1} = x_t - h\,x_{t-1}", "The newest data still shows the previous distance."),
            (r"\text{try } x_t = r^t: \quad r^2 - r + h = 0", "Put it in and divide by rᵗ⁻¹. Every solution is built from the two roots r."),
            (r"(r - r_1)(r - r_2) = r^2 - r + h \;\Rightarrow\; r_1 r_2 = h", "Multiply out and compare the last terms."),
            (r"h > \tfrac14: \quad |r_1| = |r_2| = \sqrt{h}", "Then 1 − 4h < 0: the roots are complex mirror images of equal size. The weight swings."),
            (r"\text{settles} \iff \sqrt{h} < 1 \iff h < 1", "Swings shrink only if |r| < 1. Fresh data allows h < 2, so one version of delay halves the limit."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    For $d$ versions, the limit is $2 \sin\frac{\pi}{4d + 2}$, the edge in the picture (checked by computer here, not proved). Real networks are less tidy, but the cures are the same: fresher data or smaller steps.

    There is a second problem. Old games show how good the **old** policy was. Move the new policy away and judge it anyway:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Ratio())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{old average} = \sum_a \mu(a)\,r(a)", "Old policy μ picks move a with chance μ(a), and a earns r(a)."),
            (r"\text{weight each game by } \rho(a) = \frac{\pi(a)}{\mu(a)}", "New chance over old chance. It needs μ(a) > 0 wherever π(a) > 0."),
            (r"\sum_a \mu(a)\,\frac{\pi(a)}{\mu(a)}\,r(a) = \sum_a \pi(a)\,r(a)", "μ cancels: on average, exactly the value of the new policy π."),
            (r"\mu(a)\,\min\!\big(1, \rho(a)\big) = \min\!\big(\mu(a), \pi(a)\big)", "Capped weights judge a policy between old and new: a little behind, but no game counts more than once."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The capped weight is the heart of IMPALA's *V-trace*. Language models need it too: AReaL trained one with ever older data and tested it on the maths contest AIME 2024.
    """)
    return


@app.cell(hide_code=True)
def _():
    _age = ["0", "1", "2", "4", "8", "16", "no cap"]
    _data = pd.DataFrame(
        {
            "age": _age * 2,
            "score": [42.0, 41.8, 40.0, 23.3, 35.7, 35.8, 34.0, 42.0, 42.1, 41.8, 42.2, 41.0, 38.7, 36.9],
            "loss": ["not corrected"] * 7 + ["corrected"] * 7,
        }
    )
    alt.Chart(_data).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=3).encode(
        x=alt.X("age:N", sort=_age, title="oldest data allowed (versions)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("score:Q", title="score (%)", scale=alt.Scale(domain=[0, 50])),
        color=alt.Color(
            "loss:N",
            scale=alt.Scale(domain=["corrected", "not corrected"], range=["#15a88a", "#e0442e"]),
            legend=alt.Legend(orient="top", title=None),
        ),
        tooltip=["loss", "age", "score"],
    ).properties(width=560, height=210)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Up to 8 versions, corrected learning loses little (the dip at 4 is probably partly luck). OpenAI Five was more sensitive: about 8 versions slowed it down clearly, so it aimed for 0 to 1.

    A [2026 study with 59 runs](https://arxiv.org/abs/2612.39594) adds a warning: a cap on age isn't enough. If learners are too few, games age in the queue, as in section 2 with slow learning. All 8 of its collapses happened that way.

    ## 4. Large clusters hit walls

    Suppose nobody waits and all data is fresh. Do twice the machines now halve the time? They double the **batch**, the games behind each step.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Batch())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{average of } |\hat g|^2 = |g|^2 + \frac{V}{B} = |g|^2\Big(1 + \frac{K}{B}\Big)", "Measured direction ĝ = true g + noise. V: noise of one game. We name K = V / |g|²."),
            (r"\text{gain}(h) = h\,|g|^2 - \tfrac{c}{2} h^2\,|g|^2\Big(1 + \frac{K}{B}\Big)", "Average gain of a step h on a bowl with curvature c. Noise only makes the overshoot larger."),
            (r"\text{best gain} = \frac{|g|^2}{2c} \cdot \frac{1}{1 + K/B}", "Best h = 1 / (c(1 + K/B)). Put it in."),
            (r"\text{steps} \propto 1 + \frac{K}{B}, \quad \text{games} \propto 1 + \frac{B}{K}", "Steps go as 1 / gain. Games = steps × B, and B + K = K(1 + B/K)."),
            (r"B = K: \text{ twice the minimum of both}", "K is the critical batch size. Far above it, more machines hardly save time."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [Measured critical sizes](https://arxiv.org/abs/1812.06162) at the end of training: 1,000 to 20,000 frames for Atari games, 300,000 for one-against-one Dota. Harder tasks are noisier, so they can use more machines.

    The second wall is failure. A single GPU rarely breaks, but a learner spread over thousands stops when any one of them does.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Failures())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{lost to saving} = \frac{s}{T}", "Saving takes s, and happens once every T hours of work."),
            (r"\text{lost to failures} \approx \frac{T}{2M}", "A failure every M hours loses half an interval on average. This assumes s and T are much smaller than M."),
            (r"\frac{s}{T} + \frac{T}{2M} \ge 2\sqrt{\frac{s}{T} \cdot \frac{T}{2M}} = \sqrt{\frac{2s}{M}}", "For positive numbers, a + b ≥ 2√(ab), with equality only if a = b."),
            (r"\frac{s}{T} = \frac{T}{2M} \;\Rightarrow\; T = \sqrt{2 s M}", "So the best plan loses equally much to both."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The picture assumes that one GPU fails every 30,000 hours, which matches [Meta's forecast](https://arxiv.org/abs/2410.21680) of 1.8 hours between failures for 16,384 GPUs, and that saving takes 2 minutes. RL has one advantage: if a **player** dies, only its game is lost. Keep the learner small and well guarded, and let players come and go.

    Those two walls are general. The rest you meet in practice. Can you cure these eight runs?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Clinic())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. Scaling laws price a skill

    Now the cluster runs well. How much compute does a given skill take? Andy Jones trained about 200 small AlphaZero agents on the board game [Hex](https://arxiv.org/abs/2104.03113), for 500 GPU-hours in total, and all of them follow one formula.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Hex())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Two rules are enough: 10 times more compute adds about 500 Elo, and each larger board needs 7 times more. The small boards even predicted the large ones, so a cheap test can price an expensive run.

    Training can also replace thinking. With 10 times more training, an agent needs about 16 times fewer calculations per move for the same strength.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"P(1 \text{ beats } 2) = \frac{C_1^{\,k}}{C_1^{\,k} + C_2^{\,k}}", "Suppose strength is a power of compute C, and chances follow strength. An observed pattern."),
            (r"= \frac{1}{1 + (C_2/C_1)^k}", "Divide above and below by the first term."),
            (r"= \frac{1}{1 + 10^{-\Delta/400}}, \quad \Delta = 400\,k\,\log_{10}\frac{C_1}{C_2}", "This is exactly the Elo formula."),
            (r"10 \times \text{ compute} \;\Rightarrow\; +400\,k \text{ Elo}", "So a power law in compute is a straight line in Elo."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The slope depends on the game, and on how well each agent's size fits its budget:

    | Study | Task | What 10 times more compute buys |
    | :--- | :--- | :--- |
    | [Jones](https://arxiv.org/abs/2104.03113) (2021) | Hex, up to 9 × 9 | about 500 Elo, until play is perfect |
    | [Neumann & Gros](https://arxiv.org/abs/2210.00849) (2022) | Connect Four, Pentago | about 220 Elo (k = 0.55), with a network about 4 times larger |
    | [Hilton et al.](https://arxiv.org/abs/2301.13442) (2023) | single-player games | also a power law, if skill is measured by the compute it takes |
    | [RL scaling laws](https://arxiv.org/abs/2610.33420) (2026) | Starpilot, Craftax | a straight line in Elo; forecasts held for up to 100 times more compute |

    Neumann and Gros also placed AlphaGo Zero and AlphaZero on their line. Both networks were far smaller than the best size for their huge budgets, though the line comes from much simpler games.

    ### Language models hit a ceiling

    An exam score can't grow like Elo: it ends at 100%, or earlier. [ScaleRL](https://arxiv.org/abs/2510.13786) spent 400,000 GPU-hours and found an S-shaped curve. Stop the run below early and forecast its end.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Forecast())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The points are synthetic, with ScaleRL's ceiling of 64.5% for an 8-billion-weight model and a middle and steepness chosen by us. In the real run, a power law fitted to the first half promised a ceiling of 100%, and the S-curve 64.5%.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"R(C) = R_0 + \frac{A - R_0}{1 + (m/C)^b}", "R₀: score before RL, A: ceiling, m: compute for half the gain, b: steepness."),
            (r"A - R(C) = (A - R_0)\,\frac{(m/C)^b}{1 + (m/C)^b}", "What is still missing at compute C. Subtract, using 1 − 1/(1+u) = u/(1+u)."),
            (r"C \gg m: \quad A - R(C) \approx (A - R_0)\Big(\frac{m}{C}\Big)^b", "Late in training the lower part is almost 1. The gap itself follows a power law."),
            (r"\text{half the gap} \;\Rightarrow\; 2^{1/b} \times C", "Each halving costs the same factor again, and nothing gets you past A."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So for language models there are two questions. How fast do you reach the ceiling, and what lifts it?

    | Finding | Source |
    | :--- | :--- |
    | Most tricks change the speed, not the ceiling. Longer answers, larger batches and more exact numbers lifted it. | [ScaleRL](https://arxiv.org/abs/2510.13786) (2025) |
    | A larger model (17 billion active weights) passed the small one's result with a sixth of the RL compute. | [ScaleRL](https://arxiv.org/abs/2510.13786) (2025) |
    | From 0.5 to 72 billion weights, larger models learned more per calculation, but the advantage levels off. | [Qwen2.5 study](https://arxiv.org/abs/2509.25300) (2025) |
    | New worlds to act in help most, then new tasks, and more tries at old tasks least. | [Agentic data study](https://arxiv.org/abs/2610.23946) (2026) |
    | Forecasts up to twice the compute held in maths, but less well for code and planning. | [RL and reasoning](https://arxiv.org/abs/2610.04158) (2026) |

    ### How much for which level?

    Here is what published runs paid for a level you can name:

    | Level reached | Compute | Run |
    | :--- | :--- | :--- |
    | Perfect play on 9 × 9 Hex | about 10¹⁶ calculations (from the fit) | [Jones](https://arxiv.org/abs/2104.03113) |
    | Go: beats AlphaGo Lee, the program that beat Lee Sedol | 8 hours on 5,000 TPUs, about 5 TPU-years | [AlphaZero](https://arxiv.org/abs/1712.01815) |
    | Go: superhuman, then Elo 5,185 | 3 days, then 40 days with a larger network; total compute not published | [AlphaGo Zero](https://www.nature.com/articles/nature24270) |
    | Go: superhuman, 20 to 0 against top professionals | 9 of 16 days on 2,000 GPUs, about 50 GPU-years | [ELF OpenGo](https://arxiv.org/abs/1902.04522) |
    | Go: stronger than ELF OpenGo | 1.4 GPU-years | [KataGo](https://arxiv.org/abs/1902.10565) |
    | Dota 2: beats the world champions | 770 PFlop/s-days for learning alone, about 7 × 10²² calculations | [OpenAI Five](https://arxiv.org/abs/1912.06680) |
    | Dota 2: wins 98% against OpenAI Five | 150 PFlop/s-days for learning alone, about 1.3 × 10²² | [the second run](https://arxiv.org/abs/1912.06680) |
    | Coding test DeepSWE: 48.7 → 65.7 | $0.9 million of RL | [MiMo-V2.6-Flash](https://arxiv.org/abs/2610.11959) |
    | Coding test DeepSWE: 58.4 → 72.6 | $2.6 million of RL | [MiMo-V2.6-Pro](https://arxiv.org/abs/2610.11959) |

    The same level gets cheaper with each better recipe: compare the two Dota runs, or ELF with KataGo. A scaling law holds for one recipe only.

    ## Putting it together

    Plan a run with everything above. The orange part is the skill itself, the rest is what sections 2 to 4 cost you.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Plan())
    return


@app.cell(hide_code=True)
def _():
    mo.callout(
        mo.md("**Challenge.** Reach at least 60% within 4 days, for at most 100,000 GPU-hours."),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This is a toy bill: it uses the curve of the last picture, a batch that reaches its critical size at 2,048 GPUs, and the failures of section 4. The shape is what carries over. Too few machines are slow, too many are wasteful, and the last few points cost more than all before.

    ## Try the correction yourself

    Write the capped weight of section 3. Click outside the box to test it.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
            def weight(new, old, cap=1.0):
                # new, old: chance of the move under the new and the old policy
                # cap: no game may count more than this
                return new
        """).strip(),
        language="python",
        debounce=True,
    )
    mo.vstack([editor])
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _tests = [
        ("same policy", (0.3, 0.3), 1.0),
        ("move is now half as likely", (0.2, 0.4), 0.5),
        ("move is now likelier: capped", (0.8, 0.2), 1.0),
        ("a higher cap", (0.8, 0.2, 3.0), 3.0),
        ("move no longer played", (0.0, 0.5), 0.0),
    ]
    try:
        _got = run_reader_code(editor.value, "weight", [t[1] for t in _tests])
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
    def weight(new, old, cap=1.0):
        return min(new / old, cap)
    ```
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Take it with you

    `rl_scaling.py` needs only numpy. It contains a small trainer without rounds that you can run, a planner for saving, and the curve fit of section 5.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Train without rounds (2 and 3)": mo.md(
                        f"```python\n{part('def clipped_weights', 'def checkpoint_every')}\n```"
                    ),
                    "Save and forecast (4 and 5)": mo.md(
                        f"```python\n{part('def checkpoint_every', 'if __name__')}\n```"
                    ),
                }
            ),
            mo.download(CODE.encode(), filename="rl_scaling.py", label="Download rl_scaling.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Check yourself

    Drag each cure to its problem.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What repairs it?",
            left=[
                "Everyone waits for the longest game",
                "Games come from an older policy",
                "Games age in the queue",
                "Doubling the batch no longer helps",
                "The learner stops every two hours",
                "A power law promises 100%",
            ],
            right=[
                "Fit an S-curve with a ceiling",
                "Weigh each game by new / old chance, with a cap",
                "Save about every √(2 × saving time × failure gap)",
                "Give up rounds",
                "Stop at the critical size",
                "Move machines from playing to learning",
            ],
            correct_matches={0: 3, 1: 1, 2: 5, 3: 4, 4: 2, 5: 0},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** how one huge model is split across GPUs, RL from recorded data only, and the cost of the environments and graders themselves. The numbers come from each team's own report, on different hardware, so compare them with care.
    """)
    return


if __name__ == "__main__":
    app.run()
