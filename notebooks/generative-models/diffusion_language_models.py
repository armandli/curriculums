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
# ]
#
# [tool.curriculum]
# title = "Diffusion language models"
# summary = "Swap one part of image diffusion and it writes text: derive it, train one, break it, and fix it the way the 2024-2026 papers do."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Diffusion language models")

with app.setup:
    import math
    from itertools import combinations, pairwise, product

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget

    # One meaning per colour, everywhere: blue = clean words, orange = noise (a mask or a random word),
    # green = the network's guess, violet = time and controls, red = wrong, grey = not written yet.
    GREY, BLUE, ORANGE, VIOLET, GREEN, RED = (
        "#8a8f98", "#257de0", "#e8650a", "#8b5cf6", "#0f9d76", "#e5383b",
    )  # fmt: skip

    # Shared by the custom widgets: drawing helpers, and the same toy language as in Python below.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const make = (tag, attrs = {}, text) => {
      const node = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const h = (tag, cls = "", ...kids) => { const n = document.createElement(tag); if (cls) n.className = cls; n.append(...kids); return n; };
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    const C = { grey: "#8a8f98", data: "#257de0", noise: "#e8650a", time: "#8b5cf6", guess: "#0f9d76", bad: "#e5383b" };
    const button = (text, act) => { const b = h("button", "", text); b.addEventListener("click", act); return b; };
    const range = (label, min, max, step, value, act) => {
      const input = document.createElement("input"), out = h("b"), row = h("label", "", label, input, out);
      Object.assign(input, { type: "range", min, max, step, value }); input.setAttribute("aria-label", label);
      input.addEventListener("input", () => act(+input.value));
      return { row, input, out };
    };
    const choice = (label, names, get, set) => {
      const bs = names.map((n, i) => button(n, () => { set(i); show(); }));
      const show = () => bs.forEach((b, i) => b.setAttribute("aria-pressed", get() === i)); show();
      return h("span", "choice", label, ...bs);
    };
    const shell = el => { const bar = h("div", "bar"), art = h("div", "art"), say = h("div", "say"); el.append(h("div", "dl", bar, art, say)); return { bar, art, say }; };
    const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
    const shuffle = n => { const a = [...Array(n).keys()]; for (let i = n - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
    // The toy language: 64 sentences of 6 words. null stands for [MASK].
    const SLOTS = [["she", "he", "they", "we"], ["sells", "buys", "sell", "buy"], ["a", "two"], ["shell", "boat", "shells", "boats"], ["in", "at"], ["town", "home"]];
    const WORDS = SLOTS.flat().sort(), TALK = [];
    for (const [a, pa, one] of [["she", .3, 1], ["he", .2, 1], ["they", .3, 0], ["we", .2, 0]]) for (const [v, pv, town] of [["sell", .6, .8], ["buy", .4, .3]])
      for (const [d, single] of [["a", 1], ["two", 0]]) for (const [n, pn] of [["shell", .6], ["boat", .4]]) for (const [pr, pl, pp] of [["in", "town", town], ["at", "home", 1 - town]])
        TALK.push({ w: [a, v + (one ? "s" : ""), d, n + (single ? "" : "s"), pr, pl], p: pa * pv * .5 * pn * pp });
    // The perfect network: chances of every word at every place, given the board. eps = how often a visible word is wrong.
    const guess = (z, eps = 1e-4) => {
      const w = TALK.map(s => z.reduce((q, c, i) => c === null ? q : q * (c === s.w[i] ? 1 - eps : eps / 17), s.p)), sum = w.reduce((a, b) => a + b);
      return z.map((_, i) => { const m = {}; TALK.forEach((s, k) => { m[s.w[i]] = (m[s.w[i]] || 0) + w[k] / sum; }); return m; });
    };
    const fits = z => TALK.filter(s => z.every((c, i) => c === null || c === s.w[i])).length;
    const entropy = m => Object.values(m).reduce((a, p) => p > 1e-12 ? a - p * Math.log(p) : a, 0);
    const roll = m => { let u = Math.random(), last; for (const [w, p] of Object.entries(m)) { last = w; if ((u -= p) <= 0) return w; } return last; };
    const sentence = () => { let u = Math.random(); for (const s of TALK) if ((u -= s.p) <= 0) return [...s.w]; return [...TALK[0].w]; };
    // Which words break the language? Partners are 0-1, 2-3 and 4-5.
    const broken = z => z.map((c, i) => { if (c === null) return false; const j = i ^ 1; return !TALK.some(s => s.w[i] === c && (z[j] === null || s.w[j] === z[j])); });
    const chip = (word, kind) => h("span", "chip " + (word === null ? "masked" : kind), word === null ? "[M]" : word);
    """

    BASE_CSS = """
    .dl { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); max-width: 760px; }
    .dl svg { width: 100%; max-width: 740px; display: block; }
    .dl svg text { font-size: 12px; fill: light-dark(#59606b, #a9b0ba); }
    .dl svg text.big { font-size: 14px; font-weight: 700; fill: light-dark(#1f2328, #e6e6e6); }
    .dl button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .dl button[aria-pressed=true] { background: #8b5cf633; border-color: #8b5cf6; }
    .dl button:disabled { opacity: .35; cursor: default; }
    .dl button:focus-visible { outline: 2px solid #8b5cf6; outline-offset: 1px; }
    .dl .bar { display: flex; flex-wrap: wrap; gap: 8px 14px; margin: 4px 0 10px; align-items: center; }
    .dl .bar label, .dl .choice { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
    .dl input[type=range] { width: 130px; accent-color: #8b5cf6; }
    .dl .bar b { min-width: 34px; font-variant-numeric: tabular-nums; }
    .dl .say { min-height: 2.9em; line-height: 1.45; margin: 8px 0; }
    .dl .chip { display: inline-block; min-width: 44px; text-align: center; padding: 3px 8px; margin: 2px; border-radius: 6px;
      border: 1.5px solid #257de0; background: #257de01f; font-size: 14px; box-sizing: border-box; }
    .dl .chip.masked, .dl .chip.swapped { border-color: #e8650a; background: #e8650a26; }
    .dl .chip.masked { border-style: dashed; }
    .dl .chip.fresh { border-color: #0f9d76; background: #0f9d7630; }
    .dl .chip.bad { border-color: #e5383b; background: #e5383b26; text-decoration: underline wavy #e5383b; }
    .dl .row { display: grid; grid-template-columns: 200px 1fr; gap: 4px 12px; align-items: center; padding: 7px 0; border-top: 1px solid #8a8f9833; }
    .dl .row small, .dl small { color: light-dark(#59606b, #a9b0ba); }
    .dl .slots { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 6px; }
    .dl .slots .chip { width: 100%; margin: 0 0 6px; padding: 3px 2px; overflow: hidden; }
    .dl .opt { display: block; width: 100%; padding: 2px 5px; margin: 0 0 4px; text-align: left; position: relative; overflow: hidden; font-size: 13px; }
    .dl .opt i { position: absolute; left: 0; top: 0; bottom: 0; background: #0f9d7640; z-index: 0; }
    .dl .opt span { position: relative; } .dl .opt small { position: relative; float: right; }
    @media (max-width: 560px) { .dl .row { grid-template-columns: 1fr; } .dl .opt small { float: none; display: block; } }
    """


@app.function(hide_code=True)
def language():
    """The toy language: 64 sentences as word numbers, their chances, and the 18 words. Number 18 means [MASK]."""
    sentences, chances = [], []
    people = [("she", 0.3, 1), ("he", 0.2, 1), ("they", 0.3, 0), ("we", 0.2, 0)]
    verbs = [("sell", 0.6, 0.8), ("buy", 0.4, 0.3)]
    for (who, p_who, one), (verb, p_verb, town), (count, single), (thing, p_thing) in product(
        people, verbs, [("a", 1), ("two", 0)], [("shell", 0.6), ("boat", 0.4)]
    ):
        for near, place, p_place in [("in", "town", town), ("at", "home", 1 - town)]:
            sentences.append(
                [who, verb + "s" * one, count, thing + "s" * (1 - single), near, place]
            )
            chances.append(p_who * p_verb * 0.5 * p_thing * p_place)
    words = sorted({w for s in sentences for w in s})
    return np.array([[words.index(w) for w in s] for s in sentences]), np.array(chances), words


@app.function(hide_code=True)
def perfect_guess(boards, wrong=1e-4):
    """Chances of all 18 words at all 6 places. `wrong`: how often a visible word may be a mistake."""
    texts, chances, words = language()
    visible = boards != len(words)
    same = boards[:, None] == texts[None]
    logs = np.log(chances) + np.where(
        visible[:, None], np.where(same, math.log(1 - wrong), math.log(wrong / (len(words) - 1))), 0
    ).sum(-1)
    weight = np.exp(logs - logs.max(1, keepdims=True))
    weight /= weight.sum(1, keepdims=True)
    return np.einsum("ns,sik->nik", weight, np.eye(len(words))[texts])


@app.function(hide_code=True)
def draw_words(q, rng):
    """One word per place, each drawn on its own."""
    total = q.cumsum(-1)
    return (
        (rng.random((*q.shape[:-1], 1)) * total[..., -1:] > total).sum(-1).clip(0, q.shape[-1] - 1)
    )


@app.function(hide_code=True)
def entropies(q):
    """The uncertainty of each place, in nats."""
    return -(q * np.log(np.where(q > 0, q, 1))).sum(-1)


@app.function(hide_code=True)
def share_valid(boards):
    """The share of boards that are sentences of the language."""
    texts = {tuple(s) for s in language()[0].tolist()}
    return float(np.mean([tuple(b) in texts for b in boards.tolist()]))


@app.function(hide_code=True)
def write_masked(count, rng, picker="random order", per_call=1, budget=None, network=perfect_guess):
    """Fill `count` empty boards. Returns the boards and the average number of network calls."""
    boards = np.full((count, 6), 18)
    calls = np.zeros(count)
    rows = np.arange(count)[:, None]
    while (boards == 18).any():
        q = network(boards)
        hidden = boards == 18
        calls += hidden.any(1)
        doubt = entropies(q)
        order = np.argsort(
            np.where(
                hidden, rng.random(boards.shape) if picker == "random order" else doubt, np.inf
            ),
            1,
        )
        if picker == "entropy budget":
            spent = np.where(hidden, doubt, np.inf)[rows, order].cumsum(1)
            take = spent <= budget + 1e-9
            take[:, 0] = True
        else:
            take = np.broadcast_to(np.arange(6) < per_call, boards.shape)
        chosen = np.zeros_like(hidden)
        chosen[rows, order] = take
        boards = np.where(chosen & hidden, draw_words(q, rng), boards)
    return boards, float(calls.mean())


@app.function(hide_code=True)
def repair(boards, action, rounds, rng, wrong=0.05, trust=0.6):
    """Edit doubtful words in place (1 call a round), or remask and refill them (2 calls a round)."""
    for _ in range(rounds):
        q = perfect_guess(boards, wrong)
        if action == "edit":
            boards = np.where(q.max(-1) > trust, q.argmax(-1), boards)
        else:
            current = np.take_along_axis(q, boards[..., None], -1)[..., 0]
            boards = np.where(current < trust, 18, boards)
            boards = np.where(boards == 18, draw_words(perfect_guess(boards, wrong), rng), boards)
    return boards


@app.function(hide_code=True)
def write_uniform(count, calls, rng):
    """Random-word diffusion: start with random words, and let every word change at every call."""
    size = 18
    unit = np.eye(size)
    boards = rng.integers(0, size, (count, 6))
    times = np.linspace(1, 0, calls + 1)
    for t, s in pairwise(times):
        clean = draw_words(perfect_guess(boards, t * (size - 1) / size), rng)
        stay = (1 - t) / (1 - s)
        back = stay * unit[boards] + (1 - stay) / size
        ahead = (1 - s) * unit[clean] + s / size
        boards = draw_words(back * ahead, rng)
    return boards


@app.class_definition(hide_code=True)
class NoiseTime(anywidget.AnyWidget):
    """One time slider, one schedule, four kinds of data and noise."""

    _esm = (
        BASE
        + r"""
    function render({ el }) {
      const { bar, art, say } = shell(el);
      const FACE = ["........", ".#....#.", ".#....#.", "........", "#......#", ".#....#.", "..####..", "........"].join("").split("").map(c => c === "#" ? 1 : -1);
      let t = .3, text = ["she", "sells", "two", "shells", "in", "town"], eps, num, alarm, other;
      const again = () => { eps = FACE.map(gauss); num = text.map(gauss); alarm = shuffle(6).map(i => (i + .25 + .5 * Math.random()) / 6); other = text.map(() => WORDS[Math.floor(Math.random() * 18)]); };
      again();
      const knob = range("time t", 0, 1, .01, t, v => { t = v; draw(); });
      bar.append(knob.row, button("New noise", () => { again(); draw(); }), button("New sentence", () => { text = sentence(); again(); draw(); }));
      const row = (name, note, ...kids) => { const left = h("div", "", h("b", "", name)); left.append(h("br"), h("small", "", note)); return h("div", "row", left, h("div", "", ...kids)); };
      const draw = () => {
        knob.out.textContent = t.toFixed(2); const keep = 1 - t, a = Math.sqrt(keep), b = Math.sqrt(t);
        const pic = make("svg", { viewBox: "0 0 330 80", role: "img", "aria-label": "a small picture and its noisy version" }); pic.style.maxWidth = "330px";
        FACE.forEach((v, i) => [[v, 0], [a * v + b * eps[i], 130]].forEach(([q, x]) => { const g = Math.round(clamp(128 - 90 * q, 0, 255)); pic.append(make("rect", { x: x + i % 8 * 10, y: Math.floor(i / 8) * 10, width: 10, height: 10, fill: `rgb(${g},${g},${g})` })); }));
        pic.append(make("text", { x: 92, y: 45 }, "→"), make("text", { x: 222, y: 36 }, t < .6 ? "still a picture," : t < 1 ? "the picture" : "nothing of the"), make("text", { x: 222, y: 52 }, t < .6 ? "only grainier" : t < 1 ? "is fading" : "picture is left"));
        const nums = text.map((w, i) => { const u = (WORDS.indexOf(w) - 8.5) / 5.2, k = clamp(Math.round(8.5 + 5.2 * (a * u + b * num[i])), 0, 17), c = chip(WORDS[k], WORDS[k] === w ? "" : "swapped"); c.title = `word number ${k}`; return c; });
        art.replaceChildren(
          row("Picture + Gaussian noise", "√ᾱ · pixel + √(1−ᾱ) · ε", pic),
          row("Word numbers + the same noise", "number the 18 words from a to z, add ε, round", ...nums),
          row("Random words", "chance 1 − ᾱ: replace by any word", ...text.map((w, i) => alarm[i] < t ? chip(other[i], "swapped") : chip(w, ""))),
          row("Masks", "chance 1 − ᾱ: replace by [M]", ...text.map((w, i) => alarm[i] < t ? chip(null) : chip(w, ""))));
        const n = alarm.filter(u => u < t).length;
        say.textContent = t === 0 ? "No noise yet: ᾱ = 1, everything is clean." : t === 1 ? "Only noise is left: ᾱ = 0. Nothing about the sentence is needed to make these rows, so generation can start here."
          : `ᾱ = ${keep.toFixed(2)} is kept in all rows. Slightly noisy pixels are nearly right, but a slightly wrong word number is a different word. The two lower rows need no numbers: ${n} of 6 words are lost, the rest are untouched.`;
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class ArgmaxNoise(anywidget.AnyWidget):
    """Gaussian noise on a one-hot vector; the tallest bar is the word."""

    _esm = (
        BASE
        + r"""
    function render({ el }) {
      const { bar, art, say } = shell(el), W = [...SLOTS[0], ...SLOTS[1]], me = 4;
      let t = .5, eps = W.map(gauss); const many = Array.from({ length: 3000 }, () => W.map(gauss));
      const knob = range("time t", 0, 1, .01, t, v => { t = v; draw(); });
      bar.append(knob.row, button("New noise", () => { eps = W.map(gauss); draw(); }));
      const draw = () => {
        knob.out.textContent = t.toFixed(2); const a = Math.sqrt(1 - t), b = Math.sqrt(t), svg = make("svg", { viewBox: "0 0 740 330" });
        const vals = W.map((_, i) => (i === me ? a : 0) + b * eps[i]), top = vals.indexOf(Math.max(...vals));
        const wins = W.map(() => 0); many.forEach(e => { let m = -9, k = 0; e.forEach((v, i) => { const q = (i === me ? a : 0) + b * v; if (q > m) { m = q; k = i; } }); wins[k]++; });
        svg.append(make("text", { x: 4, y: 14, class: "big" }, "One draw: a 1 for “sells”, 0 for the others, plus Gaussian noise. The tallest bar is the word."));
        svg.append(make("line", { x1: 0, x2: 740, y1: 110, y2: 110, stroke: C.grey }));
        W.forEach((w, i) => {
          const x = 16 + i * 91, v = clamp(vals[i], -2.2, 2.2) * 36, won = i === top;
          svg.append(make("rect", { x, y: v > 0 ? 110 - v : 110, width: 62, height: Math.max(1.5, Math.abs(v)), rx: 3, fill: i === me ? C.data : C.noise, "fill-opacity": won ? .95 : .3 }));
          svg.append(make("text", { x: x + 31, y: 206, "text-anchor": "middle", ...(won ? { class: "big" } : {}) }, w + (won ? " ★" : "")));
          const p = wins[i] / many.length;
          svg.append(make("rect", { x, y: 312 - 62 * p, width: 62, height: Math.max(1, 62 * p), rx: 3, fill: i === me ? C.data : C.noise, "fill-opacity": .75 }), make("text", { x: x + 31, y: 307 - 62 * p, "text-anchor": "middle" }, Math.round(100 * p) + "%"));
        });
        svg.append(make("text", { x: 4, y: 236, class: "big" }, "3,000 draws: how often each word is the tallest"), make("line", { x1: 0, x2: 740, y1: 312, y2: 312, stroke: C.grey }));
        art.replaceChildren(svg);
        const k = wins[me] / many.length;
        say.textContent = t === 0 ? "Without noise “sells” always wins." : `“sells” wins ${Math.round(100 * k)}% of the time and the 7 others share the rest evenly. That is exactly “keep the word, or draw a random word”.`;
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class FillIn(anywidget.AnyWidget):
    """Unmask a sentence by hand: every choice changes the other chances."""

    _esm = (
        BASE
        + r"""
    function render({ el }) {
      const { bar, art, say } = shell(el); let z = Array(6).fill(null), log = [];
      const put = (i, w) => { log.push({ i, w, p: guess(z)[i][w] }); z[i] = w; draw(); };
      const one = button("Let the network draw one", () => { const open = z.map((c, i) => c === null ? i : -1).filter(i => i >= 0); if (!open.length) return; const i = open[Math.floor(Math.random() * open.length)]; put(i, roll(guess(z)[i])); });
      const undo = button("Undo", () => { const last = log.pop(); if (last) { z[last.i] = null; draw(); } });
      bar.append(one, undo, button("Mask everything", () => { z = Array(6).fill(null); log = []; draw(); }));
      const draw = () => {
        const g = guess(z), left = fits(z), open = z.filter(c => c === null).length; one.disabled = !open; undo.disabled = !log.length;
        art.replaceChildren(h("div", "slots", ...z.map((c, i) => {
          const col = h("div", "", chip(c, ""));
          if (c === null) Object.entries(g[i]).filter(([, p]) => p > .002).sort((a, b) => b[1] - a[1]).forEach(([w, p]) => {
            const b = button("", () => put(i, w)), fill = h("i"); fill.style.width = 100 * p + "%"; b.className = "opt"; b.append(fill, h("span", "", w), h("small", "", Math.round(100 * p) + "%")); col.append(b); });
          return col; })));
        const prod = log.reduce((a, q) => a * q.p, 1);
        say.replaceChildren(h("div", "", open === 6 ? "All masked: pure noise. Click any green word to unmask it, in any order." : `${left} of 64 sentences still fit.` + (open ? " Look how the other green bars changed." : " Finished: no masks are left.")),
          h("div", "", log.length ? "Chances multiplied so far: " + log.map(q => q.p.toFixed(2)).join(" × ") + " = " + prod.toFixed(4) : ""));
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class AnyOrder(anywidget.AnyWidget):
    """Six words with an alarm each. Drag the alarms: the factors change, the product does not."""

    _esm = (
        BASE
        + r"""
    function render({ el }) {
      const { bar, art, say } = shell(el); let text = ["she", "sells", "two", "shells", "in", "town"], u = [.72, .35, .9, .5, .15, .6], held = -1;
      const Y = v => 32 + (1 - v) * 170, X = i => 90 + i * 112;
      const set = v => { u = v; draw(); };
      bar.append(button("Left to right (GPT)", () => set([.92, .76, .6, .44, .28, .12])), button("Right to left", () => set([.12, .28, .44, .6, .76, .92])),
        button("Shuffle", () => set(shuffle(6).map(k => .12 + .16 * k))), button("New sentence", () => { text = sentence(); draw(); }));
      const svg = make("svg", { viewBox: "0 0 740 290" }); svg.style.touchAction = "pan-y"; art.append(svg);
      const still = make("g"), dots = text.map((_, i) => make("circle", { r: 10, fill: C.time, tabindex: 0, role: "slider", "aria-valuemin": 0, "aria-valuemax": 1, "aria-label": `alarm of word ${i + 1}`, style: "cursor:grab;touch-action:none" }));
      svg.append(still, ...dots);
      dots.forEach((d, i) => {
        d.addEventListener("pointerdown", e => { held = i; d.setPointerCapture(e.pointerId); });
        d.addEventListener("pointermove", e => { if (held !== i) return; const b = svg.getBoundingClientRect(); u[i] = clamp(1 - ((e.clientY - b.top) / b.height * 290 - 32) / 170, .01, .99); draw(); });
        ["pointerup", "pointercancel"].forEach(n => d.addEventListener(n, () => { held = -1; }));
        d.addEventListener("keydown", e => { const s = { ArrowUp: .05, ArrowDown: -.05 }[e.key]; if (s) { e.preventDefault(); u[i] = clamp(u[i] + s, .01, .99); draw(); } });
      });
      const draw = () => {
        const out = [make("line", { x1: 30, x2: 30, y1: 30, y2: 204, stroke: C.time, "stroke-width": 2 }), make("text", { x: 4, y: 20 }, "t = 1, all masked"), make("text", { x: 4, y: 222 }, "t = 0, clean")];
        const order = [...Array(6).keys()].sort((a, b) => u[b] - u[a]), z = Array(6).fill(null), fac = [];
        order.forEach((i, n) => { const p = guess(z)[i][text[i]]; fac[i] = { p, n: n + 1 }; z[i] = text[i]; });
        text.forEach((w, i) => {
          const x = X(i);
          out.push(make("line", { x1: x, x2: x, y1: 32, y2: Y(u[i]), stroke: C.noise, "stroke-width": 5, "stroke-dasharray": "3 4" }), make("line", { x1: x, x2: x, y1: Y(u[i]), y2: 202, stroke: C.data, "stroke-width": 5 }));
          out.push(make("text", { x: x + 16, y: Y(u[i]) + 4 }, "#" + fac[i].n), make("text", { x, y: 236, "text-anchor": "middle", class: "big" }, w), make("text", { x, y: 256, "text-anchor": "middle", style: `fill:${C.guess};font-weight:700;font-size:14px` }, fac[i].p.toFixed(2)));
          dots[i].setAttribute("cx", x); dots[i].setAttribute("cy", Y(u[i])); dots[i].setAttribute("aria-valuenow", u[i].toFixed(2));
        });
        const prod = fac.reduce((a, f) => a * f.p, 1);
        out.push(make("text", { x: 4, y: 282, class: "big" }, `${order.map(i => fac[i].p.toFixed(2)).join(" × ")} = ${prod.toFixed(5)}`));
        still.replaceChildren(...out);
        const same = order.every((v, i) => v === i);
        say.textContent = (same ? "Alarms from left to right: this is how GPT reads. " : `Revealed in the order ${order.map(i => text[i]).join(", ")}. `) + "Green: the chance of each word, given the words revealed before it. The factors move around; the product never changes.";
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class FastWriter(anywidget.AnyWidget):
    """Write a sentence in few calls, and watch words that were drawn together disagree."""

    _esm = (
        BASE
        + r"""
    function render({ el }) {
      const { bar, art, say } = shell(el); let per = 6, pick = 0, budget = 1, rows = [], tally = [0, 0];
      const names = ["random order", "surest first", "entropy budget"];
      const knob = range("words per call", 1, 6, 1, per, v => { per = v; fresh(); }), purse = range("budget (nats)", 0, 4, .1, budget, v => { budget = v; fresh(); });
      const run = () => {
        let z = Array(6).fill(null); rows = [{ z: [...z], now: [] }];
        while (z.includes(null)) {
          const g = guess(z), H = g.map(entropy), open = shuffle(6).filter(i => z[i] === null); if (pick) open.sort((a, b) => H[a] - H[b]);
          let now = open.slice(0, per); if (pick === 2) { let s = 0; now = open.filter((i, n) => { s += H[i]; return n === 0 || s <= budget + 1e-9; }); }
          const spent = now.reduce((a, i) => a + H[i], 0); z = z.map((c, i) => now.includes(i) ? roll(g[i]) : c); rows.push({ z: [...z], now, spent });
        }
        return !broken(z).some(Boolean);
      };
      const go = n => { let ok; for (let k = 0; k < n; k++) { ok = run(); tally[ok ? 0 : 1]++; } draw(ok); };
      const fresh = () => { tally = [0, 0]; go(1); };
      bar.append(choice("Pick:", names, () => pick, i => { pick = i; fresh(); }), knob.row, purse.row, button("Write again", () => go(1)), button("Write 200", () => go(200)));
      const draw = ok => {
        knob.out.textContent = per; purse.out.textContent = budget.toFixed(1); knob.row.style.display = pick === 2 ? "none" : ""; purse.row.style.display = pick === 2 ? "" : "none";
        const bad = broken(rows.at(-1).z);
        art.replaceChildren(...rows.map((r, n) => h("div", "row", h("div", "", h("b", "", n ? `call ${n}` : "start"), h("br"), h("small", "", n ? `entropy drawn: ${r.spent.toFixed(2)} nats` : "pure noise")),
          h("div", "", ...r.z.map((c, i) => chip(c, bad[i] ? "bad" : r.now.includes(i) ? "fresh" : ""))))));
        const all = tally[0] + tally[1];
        say.textContent = (ok ? "This one is correct. " : "Red: partners that disagree. They were drawn in the same call, and neither saw the other. ") + `Correct so far: ${tally[0]} of ${all} (${Math.round(100 * tally[0] / all)}%). Network calls in the last one: ${rows.length - 1}.` + (pick === 2 ? " At least one word is drawn per call, even if it costs more than the budget: a single word cannot clash." : "");
      };
      fresh();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Repair(anywidget.AnyWidget):
    """A finished board with mistakes: edit in place, or remask and refill."""

    _esm = (
        BASE
        + r"""
    function render({ el }) {
      const { bar, art, say } = shell(el), first = ["she", "sell", "a", "shells", "in", "town"]; let z = [...first], trust = .6, calls = 0, note = "";
      const EPS = .05, start = "“she sell” and “a shells” were drawn in one call. Click a word to change it yourself, or repair the board.";
      note = start;
      const knob = range("trust needed", .3, .95, .05, trust, v => { trust = v; draw(); });
      const edit = () => { const g = guess(z, EPS); let n = 0; z = z.map((c, i) => { const [w, p] = Object.entries(g[i]).sort((a, b) => b[1] - a[1])[0]; if (w !== c && p > trust) { n++; return w; } return c; });
        calls++; note = n ? `Edited ${n} word${n > 1 ? "s" : ""} in place.` : "Nothing was edited: no replacement is trusted enough."; draw(); };
      const doubt = () => { if (z.includes(null)) { const g = guess(z, EPS); z = z.map((c, i) => c === null ? roll(g[i]) : c); calls++; note = "Refilled the masks, given the words that stayed."; draw(); return; }
        const g = guess(z, EPS); let n = 0; z = z.map((c, i) => { if ((g[i][c] || 0) < trust) { n++; return null; } return c; }); calls++; note = n ? `Remasked ${n} doubtful word${n > 1 ? "s" : ""}. Press again to refill.` : "Nothing to remask: every word is trusted."; draw(); };
      const editB = button("Edit in place", edit), maskB = button("Remask doubtful words", doubt);
      bar.append(editB, maskB, knob.row, button("New bad draft", () => { const g = guess(Array(6).fill(null)); do { z = g.map(roll); } while (!broken(z).some(Boolean)); calls = 0; note = "A new draft, written in one call."; draw(); }), button("First draft", () => { z = [...first]; calls = 0; note = start; draw(); }));
      const draw = () => {
        knob.out.textContent = trust.toFixed(2); const g = guess(z, EPS), bad = broken(z), open = z.includes(null); editB.disabled = open; maskB.textContent = open ? "Refill the masks" : "Remask doubtful words";
        art.replaceChildren(h("div", "slots", ...z.map((c, i) => {
          const b = button("", () => { const s = SLOTS[i]; z[i] = s[(s.indexOf(c) + 1) % s.length]; note = "You changed a word: the trust in the others moved too."; draw(); }); b.className = "chip " + (c === null ? "masked" : bad[i] ? "bad" : ""); b.textContent = c === null ? "[M]" : c; b.setAttribute("aria-label", `word ${i + 1}: ${c || "mask"}, click to change`);
          const col = h("div", "", b); if (c === null) return col;
          const p = g[i][c] || 0, best = Object.entries(g[i]).filter(([w]) => w !== c).sort((a, q) => q[1] - a[1])[0];
          const m = make("svg", { viewBox: "0 0 100 12" }); m.append(make("rect", { x: 0, y: 2, width: 100, height: 8, rx: 2, fill: C.grey, "fill-opacity": .2 }), make("rect", { x: 0, y: 2, width: 100 * p, height: 8, rx: 2, fill: p < trust ? C.bad : C.guess }), make("line", { x1: 100 * trust, x2: 100 * trust, y1: 0, y2: 12, stroke: C.time, "stroke-width": 2 }));
          col.append(m, h("small", "", `trust ${Math.round(100 * p)}%`), h("br"), h("small", "", best && best[1] > .02 ? `or ${best[0]} ${Math.round(100 * best[1])}%` : "")); return col; })));
        say.textContent = `${note} ${open ? "" : bad.some(Boolean) ? "The sentence is still wrong." : "The sentence is correct."} Network calls: ${calls}.`;
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class BlockDial(anywidget.AnyWidget):
    """24 words, written block by block: block size 1 is GPT, 24 is plain diffusion."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, art, say } = shell(el), sizes = [1, 2, 3, 4, 6, 8, 12, 24], N = 24; let call = 5;
      const save = (k, v) => { model.set(k, v); model.save_changes(); };
      const knob = range("block size", 0, 7, 1, sizes.indexOf(model.get("block")), v => save("block", sizes[v])), deep = range("calls per block", 1, 8, 1, model.get("calls"), v => save("calls", v));
      const now = range("look at call", 1, 24, 1, call, v => { call = v; draw(); });
      bar.append(knob.row, deep.row, now.row);
      const draw = () => {
        const b = model.get("block"), T = Math.min(model.get("calls"), b), B = N / b, total = B * T; call = Math.min(call, total);
        knob.input.value = sizes.indexOf(b); knob.out.textContent = b; deep.input.value = model.get("calls"); deep.out.textContent = T; now.input.max = total; now.input.value = call; now.out.textContent = `${call} of ${total}`;
        const k = Math.floor((call - 1) / T), inner = (call - 1) % T + 1, svg = make("svg", { viewBox: "0 0 740 306" }), c = 14.5;
        svg.append(make("text", { x: 4, y: 16, class: "big" }, "The 24 words during this call"));
        for (let i = 0; i < N; i++) {
          const mine = Math.floor(i / b), x = 4 + i % 6 * 62, y = 28 + Math.floor(i / 6) * 40, done = mine < k, active = mine === k, fixed = active && (i * 7 % b) < Math.floor(b * (inner - 1) / T);
          svg.append(make("rect", { x, y, width: 56, height: 32, rx: 6, fill: done ? C.data : active ? (fixed ? C.guess : C.noise) : C.grey, "fill-opacity": done || fixed ? .3 : active ? .22 : .08, stroke: done ? C.data : active ? (fixed ? C.guess : C.noise) : C.grey, "stroke-opacity": done || active ? 1 : .3, "stroke-dasharray": active && !fixed ? "4 3" : "none" }),
            make("text", { x: x + 28, y: y + 20, "text-anchor": "middle" }, done ? "cached" : active ? (fixed ? "word" : "[M]") : ""));
        }
        const line = (y, name, v, color) => svg.append(make("text", { x: 4, y }, `${name}: ${v}`), make("rect", { x: 4, y: y + 6, width: Math.max(2, 366 * Math.min(1, v / 192)), height: 10, rx: 3, fill: color, "fill-opacity": .7 }));
        let without = 0; for (let j = 0; j < B; j++) without += T * (j + 1) * b;
        line(212, "network calls, one after the other", total, C.time); line(242, "words computed, with a cache", total * b, C.data); line(272, "words computed, without a cache", without, C.grey);
        svg.append(make("text", { x: 392, y: 16, class: "big" }, "Who may look at whom?"));
        const s = 10.6; for (let r = 0; r < N; r++) for (let q = 0; q < N; q++) { const br = Math.floor(r / b), bq = Math.floor(q / b), ok = bq <= br;
          svg.append(make("rect", { x: 392 + q * s, y: 28 + r * s, width: s - 1, height: s - 1, fill: !ok ? C.grey : bq === br ? C.noise : C.data, "fill-opacity": !ok ? .1 : .65 })); }
        [["row: who looks", 0], ["column: at whom", 16], ["orange: same", 58], ["block, both ways", 72], ["blue: earlier", 98], ["blocks, cached", 112]].forEach(([w, y]) => svg.append(make("text", { x: 652, y: 40 + y, style: "font-size:10.5px" }, w)));
        art.replaceChildren(svg);
        say.textContent = b === 1 ? "Block size 1: one word per call, looking only at earlier words. This is exactly GPT." : b === 24 ? "One block of 24: plain masked diffusion. Few calls, but the length is fixed in advance and nothing can be cached until everything is finished."
          : `Blocks of ${b}: left to right between blocks, diffusion inside a block. Finished blocks never change, so their results are stored and the text can keep growing.`;
      };
      ["block", "calls"].forEach(n => model.on(`change:${n}`, draw)); draw();
      return () => ["block", "calls"].forEach(n => model.off(`change:${n}`, draw));
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    block = traitlets.Int(6).tag(sync=True)
    calls = traitlets.Int(3).tag(sync=True)


@app.class_definition(hide_code=True)
class ResearchMap(anywidget.AnyWidget):
    """Papers on a timeline, one lane per weakness. Click a dot."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const { bar, art, say } = shell(el), P = model.get("papers"), L = model.get("lanes"), H = 46 * L.length + 34; let at = model.get("first");
      const X = d => 196 + (d < 2024 ? (d - 2021) / 3 * 90 : 90 + (d - 2024) / 3 * 440), svg = make("svg", { viewBox: `0 0 740 ${H}` }), card = h("div", "say");
      L.forEach((l, i) => svg.append(make("rect", { x: 0, y: 4 + i * 46, width: 740, height: 42, rx: 6, fill: C.grey, "fill-opacity": .08 }), make("text", { x: 8, y: 30 + i * 46, class: "big", style: "font-size:12.5px" }, l)));
      [2021, 2024, 2025, 2026].forEach(y => svg.append(make("line", { x1: X(y), x2: X(y), y1: 4, y2: H - 28, stroke: C.grey, "stroke-opacity": .5, "stroke-dasharray": "2 4" }), make("text", { x: X(y), y: H - 10 }, y)));
      const dots = P.map((p, i) => { const d = make("circle", { cx: X(p.when), cy: 25 + p.lane * 46 + (p.up || 0), r: 8, fill: C.time, "fill-opacity": .55, tabindex: 0, role: "button", "aria-label": p.name, style: "cursor:pointer" });
        d.append(make("title", {}, p.name)); d.addEventListener("click", () => show(i)); d.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show(i); } }); svg.append(d); return d; });
      const show = i => { at = (i + P.length) % P.length; const p = P[at], a = h("a", "", p.name); a.href = p.url; a.target = "_blank"; a.rel = "noopener";
        dots.forEach((d, k) => { d.setAttribute("fill-opacity", k === at ? 1 : .45); d.setAttribute("r", k === at ? 11 : 8); });
        card.replaceChildren(h("b", "", a), ` (${p.date}). ${p.idea} `, h("small", "", p.see)); };
      bar.append(button("◀ Earlier", () => show(at - 1)), button("Later ▶", () => show(at + 1))); art.append(svg); say.replaceWith(card); show(at);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    papers = traitlets.List([]).tag(sync=True)
    lanes = traitlets.List([]).tag(sync=True)
    first = traitlets.Int(0).tag(sync=True)


@app.function(hide_code=True)
def proof(step, lines):
    """The lines of a proof up to the slider's value, each with its reason."""
    shown = [
        mo.md(rf"$$\displaystyle {tex}$$" + f"\n\n<small>{why}</small>")
        for tex, why in lines[: step.value]
    ]
    return mo.vstack([step, *shown], gap=0.4).style(
        {"max-width": "100%", "overflow-x": "auto", "overflow-y": "hidden"}
    )


@app.function(hide_code=True)
def column(*parts, width=520):
    """Parts stacked in a column that shrinks on a phone and wraps below its neighbour."""
    return mo.vstack(list(parts)).style(width=f"min({width}px, 86vw)")


@app.function(hide_code=True)
def drawing(width, height, body):
    """An SVG that follows the page's text colour."""
    return mo.Html(
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;max-width:{width}px;font:12px system-ui" '
        f'fill="currentColor" role="img">{body}</svg>'
    )


@app.function(hide_code=True)
def cell_grid(table, rows, columns, title, wrong=None):
    """A table of chances: the darker the cell, the larger the chance. Impossible pairs are red."""
    top = max(0.25, float(table.max()))
    parts = [f'<text x="48" y="14" font-weight="700">{title}</text>']
    parts += [
        f'<text x="{70 + 46 * j}" y="36" text-anchor="middle">{c}</text>'
        for j, c in enumerate(columns)
    ]
    for i, r in enumerate(rows):
        parts.append(f'<text x="40" y="{64 + 38 * i}" text-anchor="end">{r}</text>')
        for j in range(len(columns)):
            bad = wrong is not None and wrong[i, j] and table[i, j] > 0.004
            parts.append(
                f'<rect x="{48 + 46 * j}" y="{42 + 38 * i}" width="44" height="36" rx="3" fill="{RED if bad else BLUE}" '
                f'fill-opacity="{0.05 + 0.5 * float(table[i, j]) / top:.3f}"/>'
                f'<text x="{70 + 46 * j}" y="{64 + 38 * i}" text-anchor="middle">{table[i, j]:.2f}</text>'
            )
    body = "".join(parts)
    size = f"{52 + 46 * len(columns)} {46 + 38 * len(rows)}"
    return mo.Html(
        f'<svg viewBox="0 0 {size}" style="width:{52 + 46 * len(columns)}px;font:12px system-ui" fill="currentColor" role="img">{body}</svg>'
    )


@app.function(hide_code=True)
def train(steps=1200, batch=128, width=96, keep=(), seed=0, rate=0.01):
    """Masked diffusion training, by hand: one hidden layer, Adam. Returns the weights at the steps in `keep`."""
    texts, chances, words = language()
    size = len(words)
    rng = np.random.default_rng(seed)
    params = [
        (rng.normal(size=(6 * (size + 1), width)) / math.sqrt(6)).astype(np.float32),
        np.zeros(width, np.float32),
        (rng.normal(size=(width, 6 * size)) * 0.02).astype(np.float32),
        np.zeros(6 * size, np.float32),
    ]
    first, second = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    kept = {}
    for n in range(steps + 1):
        if n in keep:
            kept[n] = [p.copy() for p in params]
        x = texts[rng.choice(len(texts), batch, p=chances)]
        t = 0.02 + 0.98 * ((rng.random() + np.arange(batch) / batch) % 1)
        hidden = rng.random((batch, 6)) < t[:, None]
        board = np.where(hidden, size, x)
        inputs, middle, q = network(params, board)
        error = (q - np.eye(size, dtype=np.float32)[x]) * (hidden / t[:, None])[..., None] / batch
        error = error.reshape(batch, -1).astype(np.float32)
        back = (error @ params[2].T) * (middle > 0)
        for i, g in enumerate([inputs.T @ back, back.sum(0), middle.T @ error, error.sum(0)]):
            first[i] += 0.1 * (g - first[i])
            second[i] += 0.01 * (g * g - second[i])
            fix = math.sqrt(1 - 0.99 ** (n + 1)) / (1 - 0.9 ** (n + 1))
            params[i] = params[i] - rate * (1 - n / (steps + 1)) * fix * first[i] / (
                np.sqrt(second[i]) + 1e-8
            )
    return kept


@app.function(hide_code=True)
def network(params, boards):
    """Boards in, chances of all words at all places out (with the inner layers)."""
    size = 18
    inputs = np.eye(size + 1, dtype=np.float32)[boards].reshape(len(boards), -1)
    middle = np.maximum(inputs @ params[0] + params[1], 0)
    out = (middle @ params[2] + params[3]).reshape(len(boards), 6, size)
    q = np.exp(out - out.max(-1, keepdims=True))
    return inputs, middle, q / q.sum(-1, keepdims=True)


@app.function(hide_code=True)
def loss_by_hidden(guess, texts, chances):
    """For k = 1..6 hidden words: the average loss of one guess. Their sum is the whole diffusion loss."""
    losses = []
    for k in range(1, 7):
        total = 0.0
        for places in combinations(range(6), k):
            boards = texts.copy()
            boards[:, list(places)] = 18
            right = np.take_along_axis(guess(boards), texts[..., None], -1)[..., 0]
            total -= float(chances @ np.log(right[:, list(places)] + 1e-12).mean(1))
        losses.append(total / math.comb(6, k))
    return losses


@app.function(hide_code=True)
def best_pair(alpha):
    """The best way to draw pronoun and verb separately, under the alpha loss. Returns truth, row and column chances."""
    truth = np.zeros((4, 4))
    truth[:2, :2] = np.outer([0.3, 0.2], [0.6, 0.4])
    truth[2:, 2:] = truth[:2, :2]
    if alpha < 1e-6:
        return truth, truth.sum(1), truth.sum(0)
    best = (-1.0, None, None)
    for start in ([1, 1, 1, 1], [3, 2, 1, 1], [9, 1, 1, 1], [30, 1, 1, 1]):
        a = b = np.array(start) / sum(start)
        for _ in range(500):
            pull = truth * np.outer(a, b) ** alpha
            pull /= pull.sum()
            a, b = pull.sum(1), pull.sum(0)
        value = float((truth * np.outer(a, b) ** alpha).sum())
        if value > best[0] + 1e-9:
            best = (value, a, b)
    return truth, best[1], best[2]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Diffusion language models

    GPT writes one word after another. A diffusion language model starts with a page of noise and cleans up **all words at once**,
    the way image generators turn static into a picture.
    """)


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.mermaid("""
    graph LR
        A["1. Noise for words"] -->|"run it backwards"| B["2. Fill in the blanks"]
        B -->|"learn the guesses"| C["3. Training"]
        C -->|"ask fewer times"| D["4. Speed and repair"]
        D -->|"write longer text"| E["5. Blocks"]
    """),
            mo.md(
                f"""
                Colours: <b style="color:{BLUE}">blue</b> = clean words, <b style="color:{ORANGE}">orange</b> = noise,
                <b style="color:{GREEN}">green</b> = the network's guess, <b style="color:{VIOLET}">violet</b> = time,
                <b style="color:{RED}">red</b> = wrong.

                **The example, all the way through:** a tiny language of 64 sentences, such as *she sells two shells in town*.
                It has three rules: **she sells** / **they sell**, **a shell** / **two shells**, **in town** / **at home**.
                It is so small that the perfect network can be computed exactly, so every mistake you see comes from the method, not from bad training.
                """
            ),
        ]
    )


@app.cell(hide_code=True)
def _():
    known = mo.ui.dropdown(
        ["nothing", "she", "they", "town", "she, town"], value="nothing", label="We already know:"
    )
    coin = mo.ui.slider(0, 1, 0.05, value=0.5, label="chance of the first word", show_value=True)
    return coin, known


@app.cell(hide_code=True)
def _(coin, known):
    _texts, _, _words = language()
    _board = np.full((1, 6), 18)
    for _w in known.value.split(", "):
        if _w in _words:
            _place = int(np.where((_texts == _words.index(_w)).any(0))[0][0])
            _board[0, _place] = _words.index(_w)
    _q = perfect_guess(_board)[0, 1]
    _bars = (
        alt.Chart(
            pd.DataFrame({"verb": _words, "chance": _q}).query(
                "verb in ['sells', 'buys', 'sell', 'buy']"
            )
        )
        .mark_bar(color=GREEN)
        .encode(
            x=alt.X("chance", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("verb", sort=["sells", "buys", "sell", "buy"], title=None),
        )
        .properties(width=380, height=110)
    )
    _p = coin.value
    _h = float(entropies(np.array([_p, 1 - _p])))
    mo.accordion(
        {
            "Optional refresher: chances when you already know something": mo.vstack(
                [
                    mo.md(
                        "$P(\\text{verb} \\mid \\text{she})$ reads “the chance of the verb, **given** she”: keep only the sentences with *she*, then count."
                    ),
                    known,
                    _bars,
                ]
            ),
            "Optional refresher: the chain rule, and how GPT writes": mo.md(
                r"""
                The chance of a whole sentence is a product of small steps, each given what came before:

                $$P(\text{she sells two}) = P(\text{she})\; P(\text{sells} \mid \text{she})\; P(\text{two} \mid \text{she sells})$$

                GPT learns exactly these factors, from left to right. That is why it is called **autoregressive** (AR), and why it needs one network call per word.
                """
            ),
            "Optional refresher: logarithms, loss and entropy": mo.vstack(
                [
                    mo.md(
                        r"""
                        $\log$ turns products into sums: $\log(ab) = \log a + \log b$. The **loss** $-\log p$ is 0 when the right word had chance 1, and grows as $p$ shrinks.
                        The average loss of a perfect guesser is the **entropy** $H = -\sum p \log p$: how uncertain the word is. With the natural logarithm its unit is the *nat*.
                        """
                    ),
                    coin,
                    mo.md(
                        f"Two possible words, with chances {_p:.2f} and {1 - _p:.2f}: entropy **{_h:.2f} nats**. The most is 0.69, at half and half."
                    ),
                ]
            ),
            "Optional refresher: image diffusion in four lines": mo.md(
                r"""
                1. **Noise.** Mix a picture with Gaussian (bell-curve) randomness $\varepsilon$: $\;x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\;\varepsilon$. Here $\bar\alpha_t$ is the share kept at time $t$: 1 at the start, 0 at the end.
                2. **Train.** Show a network $x_t$ and let it guess the clean picture (or, equivalently, the noise).
                3. **Generate.** Start from pure noise. Guess, remove a little noise, repeat.
                4. **Arrows.** The guess is the direction $\nabla \log p_t(x)$ in disguise: which small change makes the picture more likely.

                The full story, with proofs: [Diffusion models: DDPM and DDIM](diffusion_ddpm_ddim.html).
                """
            ),
        }
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Noise for words

    Image diffusion needs noise that can be added in small steps. **Drag the time** and see which rows survive the move from pixels to words.
    """)


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(NoiseTime())


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### From Gaussian noise to random words

    Word numbers fail because *boat* is not "a bit less" than *buy*. So give each word its own axis: write a 1 at the right word and 0 elsewhere (**one-hot**), add the
    usual Gaussian noise, and read off the tallest bar (**argmax**).
    """)


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(ArgmaxNoise())


@app.cell(hide_code=True)
def _():
    argmax_step = mo.ui.slider(1, 4, 1, value=1, label="reveal proof", show_value=True)
    return (argmax_step,)


@app.cell(hide_code=True)
def _(argmax_step):
    mo.vstack(
        [
            mo.md(
                "**Why the others share evenly.** Let $V$ be the number of words and $k$ the chance that the original still wins."
            ),
            proof(
                argmax_step,
                [
                    (
                        r"w_j = \sqrt{1 - \bar\alpha}\;\varepsilon_j \quad\text{for every wrong word } j",
                        "Wrong words all start at 0 and get the same kind of noise.",
                    ),
                    (
                        r"P(j \text{ wins}) = \frac{1 - k}{V - 1} \quad\text{for every wrong word } j",
                        "Swapping two wrong words changes nothing, so their chances are equal.",
                    ),
                    (
                        r"\text{random-word noise: } P(\text{original}) = a + \frac{1 - a}{V}, \qquad P(j) = \frac{1 - a}{V}",
                        "Keep the word with chance a, otherwise draw any of the V words.",
                    ),
                    (
                        r"a = \frac{kV - 1}{V - 1} \;\text{ makes both tables equal} \qquad\blacksquare",
                        "Check: (1 − a)/V = (1 − k)/(V − 1). So at every moment, random-word noise is Gaussian noise seen through argmax.",
                    ),
                ],
            ),
            mo.md(
                "This link is the [Diffusion Duality](https://arxiv.org/abs/2506.10892) (2025). It matches the two at each single time; the step-by-step walks are not the same. "
                "It let researchers move tricks from image diffusion, such as distillation to a few steps, over to words."
            ).callout(kind="info"),
        ]
    )


@app.cell(hide_code=True)
def _():
    kind = mo.ui.dropdown(["masks", "random words"], value="masks", label="noise")
    beta = mo.ui.slider(0, 0.5, 0.05, value=0.2, label=r"chance per step $\beta$", show_value=True)
    hops = mo.ui.slider(1, 20, 1, value=3, label="steps", show_value=True)
    jump_step = mo.ui.slider(1, 4, 1, value=1, label="reveal proof", show_value=True)
    return beta, hops, jump_step, kind


@app.cell(hide_code=True)
def _(beta, hops, jump_step, kind):
    _names = (
        ["she", "they", "sells", "[M]"]
        if kind.value == "masks"
        else ["she", "they", "sells", "sell"]
    )
    _pi = np.array([0, 0, 0, 1.0]) if kind.value == "masks" else np.full(4, 0.25)
    _one = (1 - beta.value) * np.eye(4) + beta.value * np.outer(np.ones(4), _pi)
    _many = np.linalg.matrix_power(_one, hops.value)
    _keep = (1 - beta.value) ** hops.value
    mo.vstack(
        [
            mo.md(
                "### Many small steps are one jump\nTraining needs a noisy sentence at any time without simulating every step. "
                "Each table row is a word now, each column the word it becomes."
            ),
            mo.hstack([kind, beta, hops], justify="start", wrap=True),
            mo.hstack(
                [
                    cell_grid(_one, _names, _names, "one step: Q"),
                    cell_grid(
                        _many,
                        _names,
                        _names,
                        f"{hops.value} steps: Q multiplied {hops.value} times",
                    ),
                    mo.md(
                        rf"""
                        $\bar\alpha = (1 - {beta.value:.2f})^{{{hops.value}}} = {_keep:.3f}$

                        keep the word: ${_keep:.3f}$

                        fresh noise: ${1 - _keep:.3f}$
                        """
                    ).style(width="240px"),
                ],
                justify="start",
                align="center",
                wrap=True,
            ),
            proof(
                jump_step,
                [
                    (
                        r"Q = (1 - \beta)\, I + \beta\, \mathbf 1 \pi^{\mathsf T}",
                        "One step: stay with chance 1 − β (I leaves everything as it is), else draw from π. For masks, π puts everything on [M]; for random words, π is even.",
                    ),
                    (
                        r"\big[a I + (1 - a) \mathbf 1 \pi^{\mathsf T}\big]\big[b I + (1 - b) \mathbf 1 \pi^{\mathsf T}\big] = ab\, I + (1 - ab)\, \mathbf 1 \pi^{\mathsf T}",
                        "Multiply out. The chances in π add up to 1, so πᵀ1 = 1 and every product with a fresh draw is again one fresh draw.",
                    ),
                    (
                        r"Q_1 Q_2 \cdots Q_t = \bar\alpha_t\, I + (1 - \bar\alpha_t)\, \mathbf 1 \pi^{\mathsf T}, \qquad \bar\alpha_t = \prod_{s \le t} (1 - \beta_s)",
                        "Repeat for all steps.",
                    ),
                    (
                        r"\text{word survives with chance } \bar\alpha_t \qquad \text{(images: } x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \varepsilon) \qquad\blacksquare",
                        "The same number, the same meaning: the share of the data that is left.",
                    ),
                ],
            ),
            mo.md(
                "This table view, which allows any kind of noise, is [D3PM](https://arxiv.org/abs/2107.03006) (2021). From here on the clock is set so that $\\bar\\alpha_t = 1 - t$."
            ),
        ]
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Fill in the blanks

    Section 1 destroyed a sentence. Now **run it backwards**: start with six masks and click words. The green bars are the guesses of a perfect network.
    """)


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(FillIn())


@app.cell(hide_code=True)
def _():
    time_t = mo.ui.slider(0.1, 1, 0.05, value=0.8, label="now: time $t$", show_value=True)
    time_s = mo.ui.slider(0, 0.95, 0.05, value=0.5, label="next: time $s$", show_value=True)
    back_step = mo.ui.slider(1, 4, 1, value=1, label="reveal proof", show_value=True)
    return back_step, time_s, time_t


@app.cell(hide_code=True)
def _(back_step, time_s, time_t):
    _t = time_t.value
    _s = min(time_s.value, _t)

    def _x(v):
        return 30 + 640 * v

    _parts = [f'<line x1="30" x2="670" y1="60" y2="60" stroke="{GREY}" stroke-width="3"/>']
    _parts += [
        f'<text x="{_x(v)}" y="112" text-anchor="middle">{label}</text>'
        for v, label in ((0, "0 clean"), (1, "1 noise"))
    ]
    _parts.append(
        f'<rect x="30" y="50" width="{640 * _t:.1f}" height="20" fill="{ORANGE}" fill-opacity=".25"/>'
    )
    if back_step.value >= 3:
        _parts.append(
            f'<rect x="{_x(_s):.1f}" y="50" width="{640 * (_t - _s):.1f}" height="20" fill="{BLUE}" fill-opacity=".7"/>'
        )
        _parts.append(
            f'<text x="{_x((_s + _t) / 2):.1f}" y="40" text-anchor="middle" fill="{BLUE}">clean again at s</text>'
        )
    _parts.append(
        f'<line x1="{_x(_t):.1f}" x2="{_x(_t):.1f}" y1="44" y2="78" stroke="{VIOLET}" stroke-width="3"/><text x="{_x(_t):.1f}" y="94" text-anchor="middle">t</text>'
    )
    _parts.append(
        f'<line x1="{_x(_s):.1f}" x2="{_x(_s):.1f}" y1="44" y2="78" stroke="{VIOLET}" stroke-width="3"/><text x="{_x(_s):.1f}" y="94" text-anchor="middle">s</text>'
    )
    _parts.append(
        '<text x="30" y="18">Orange: where the alarm of a word that is masked at t can be</text>'
    )
    mo.vstack(
        [
            mo.md(
                "### How many blanks to fill at each step?\nGive every word a random **alarm** $u$ between 0 and 1. When the clock passes it, the word turns into a mask. "
                "Generation runs the clock backwards, from $t$ to an earlier $s$."
            ),
            mo.hstack([time_t, time_s], justify="start", wrap=True),
            drawing(700, 122, "".join(_parts)),
            proof(
                back_step,
                [
                    (
                        r"\text{masked at } t \iff u \le t",
                        "The definition of the alarm. Its chance is t, as in section 1.",
                    ),
                    (
                        r"\text{given that it is masked at } t: \quad u \text{ is even on } [0, t]",
                        "We know nothing else about the alarm.",
                    ),
                    (
                        rf"P(\text{{clean at }} s \mid \text{{masked at }} t) = P(u > s \mid u \le t) = \frac{{t - s}}{{t}} = {(_t - _s) / _t:.2f}",
                        "Blue length divided by orange length.",
                    ),
                    (
                        r"P(z_s^i = w \mid z_t) = \frac{t - s}{t}\; P(x^i = w \mid \text{visible words}) \qquad\blacksquare",
                        "Alarms ignore the words, so the coin and the guess multiply. The coin is known; only the guess has to be learned.",
                    ),
                ],
            ),
        ]
    )


@app.cell(hide_code=True)
def _():
    ratio_step = mo.ui.slider(1, 4, 1, value=1, label="reveal proof", show_value=True)
    return (ratio_step,)


@app.cell(hide_code=True)
def _(ratio_step):
    mo.vstack(
        [
            mo.md(
                r"""
                ### The same machine, part by part

                | | Images | Words |
                | --- | --- | --- |
                | Noise | add $\varepsilon$ from a bell curve | mask, or draw a random word |
                | Left at time $t$ | $\sqrt{\bar\alpha_t}$ of the picture | each word with chance $\bar\alpha_t$ |
                | The network guesses | the average clean picture | the chances of each clean word |
                | One step back | move a little towards the guess | unmask a few words, drawn from the guess |
                | Direction | arrow $\nabla \log p_t(x)$ | ratio $p_t(y) / p_t(z)$ |

                The last row deserves a proof. Words have no slopes, but a board $z$ has **neighbours** $y$ with one word changed. How much likelier is the neighbour?
                """
            ),
            proof(
                ratio_step,
                [
                    (
                        r"p_t(z) = t \cdot A, \qquad A = P(\text{all other places look as they do in } z)",
                        "Place i is a mask in z, which has chance t, whatever the word was.",
                    ),
                    (
                        r"p_t(y) = (1 - t) \cdot A \cdot P(x^i = w \mid \text{visible words})",
                        "In y, place i shows w: the word was w, and it survived.",
                    ),
                    (
                        r"\frac{p_t(y)}{p_t(z)} = \frac{1 - t}{t}\; P(x^i = w \mid \text{visible words})",
                        "Divide: A cancels.",
                    ),
                    (
                        r"\text{direction} = \text{known number} \times \text{fill-in guess} \qquad\blacksquare",
                        "As in images, where the arrow is a known number times the guessed noise.",
                    ),
                ],
            ),
            mo.md(
                "Learning these ratios directly is [SEDD](https://arxiv.org/abs/2310.16834) (2023), which competed with GPT-2 at the same size. "
                "[RADD](https://arxiv.org/abs/2406.03736) (2024) proved the formula above: with masks, the ratios and the fill-in guesses are the same thing."
            ).callout(kind="info"),
        ]
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Learn the guesses

    Section 2 used a perfect network. A real one must be **trained** to give those guesses. First, a surprise about order: **drag the violet alarms** up and down.
    """)


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(AnyOrder())


@app.cell(hide_code=True)
def _():
    loss_step = mo.ui.slider(1, 6, 1, value=1, label="reveal proof", show_value=True)
    which = mo.ui.dropdown(
        ["she sells two shells in town", "we buy a boat at home", "he buys two boats in town"],
        value="she sells two shells in town",
        label="sentence $x$",
    )
    return loss_step, which


@app.cell(hide_code=True)
def _(loss_step, which):
    _texts, _chances, _words = language()
    _x = np.array([[_words.index(w) for w in which.value.split()]])
    _losses = loss_by_hidden(perfect_guess, _x, np.ones(1))
    _p = float(_chances[(_texts == _x).all(1)][0])
    _chart = (
        alt.Chart(pd.DataFrame({"hidden words": range(1, 7), "average loss of one guess": _losses}))
        .mark_bar(color=GREEN)
        .encode(
            x="hidden words:O",
            y=alt.Y("average loss of one guess", scale=alt.Scale(domain=[0, 1.6])),
        )
        .properties(width=250, height=190)
    )
    mo.vstack(
        [
            mo.md(
                "### Filling blanks = learning the language\nGPT is trained to make real text likely. Is the fill-in-the-blank loss a different goal? No: averaged over all amounts of noise, it is **the same number**."
            ),
            mo.hstack(
                [
                    mo.vstack(
                        [
                            which,
                            _chart,
                            mo.md(
                                rf"The six bars add up to **{sum(_losses):.2f}**, and $-\log p(x) = -\log {_p:.4f} =$ **{-math.log(_p):.2f}**."
                            ),
                        ]
                    ),
                    column(
                        proof(
                            loss_step,
                            [
                                (
                                    r"\log p(x) = \sum_i \log p(x^i \mid \text{words revealed before } i)",
                                    "The chain rule, true for every order.",
                                ),
                                (
                                    r"\text{order} = \text{alarms, highest first}",
                                    "A word with alarm t is revealed at time t. Visible then: exactly the words with later alarms, which is what noise at time t leaves.",
                                ),
                                (
                                    r"\log p(x) = \int_0^1 \sum_i \mathbb E\big[\log p(x^i \mid z_t) \,\big|\, i \text{ hidden}\big]\, dt",
                                    "Average over all alarms. The left side does not depend on them.",
                                ),
                                (
                                    r"= \int_0^1 \mathbb E\Big[\tfrac1t \sum_{i \text{ hidden}} \log p(x^i \mid z_t)\Big]\, dt",
                                    "Word i is hidden with chance t, so “given hidden” means dividing by t.",
                                ),
                                (
                                    r"-\log p(x) = \mathbb E_{t,\, z_t}\Big[\tfrac1t \sum_{i \text{ hidden}} -\log p(x^i \mid z_t)\Big]",
                                    "Pick a random time, mask, guess: that average is the training loss.",
                                ),
                                (
                                    r"-\log p_\theta(x) \;\le\; \text{loss}(\theta) \quad \text{for a trained network } \theta \qquad\blacksquare",
                                    "A network may answer differently in different orders. Its text chance averages p over orders, and the log of an average is at least the average of the logs (Jensen).",
                                ),
                            ],
                        )
                    ),
                ],
                justify="start",
                wrap=True,
                gap=1.5,
            ),
            mo.md(
                "With one fixed masking share instead of a random $t$, this is close to how **BERT** was trained in 2018. The random share is what turns a reader into a writer. "
                "This simple loss is due to [MDLM](https://arxiv.org/abs/2406.07524) and [MD4](https://arxiv.org/abs/2406.04329) (2024); [LLaDA](https://arxiv.org/abs/2502.09992) (2025) used it to train an 8-billion-weight chat model from scratch."
            ).callout(kind="info"),
        ]
    )


@app.cell(hide_code=True)
def _():
    CHECKS = (0, 5, 10, 20, 40, 80, 150, 300, 600, 1200)
    trained = train(keep=CHECKS)
    _texts, _chances, _ = language()
    curve = {
        n: sum(loss_by_hidden(lambda b, p=p: network(p, b)[2], _texts, _chances))
        for n, p in trained.items()
    }
    stop_at = mo.ui.slider(steps=list(CHECKS), value=20, label="training rounds", show_value=True)
    clue = mo.ui.dropdown(
        ["she _ _ _ _ _", "they _ two _ _ _", "_ sells _ _ _ home", "_ _ _ _ _ _"],
        value="they _ two _ _ _",
        label="board",
    )
    return clue, curve, stop_at, trained


@app.cell(hide_code=True)
def _(clue, curve, stop_at, trained):
    _texts, _chances, _words = language()
    _params = trained[stop_at.value]
    _board = np.array([[18 if w == "_" else _words.index(w) for w in clue.value.split()]])
    _exact, _learned = perfect_guess(_board)[0], network(_params, _board)[2][0]
    _rows = [
        {
            "place": i + 1,
            "word": _words[k],
            "learned": float(_learned[i, k]),
            "perfect": float(_exact[i, k]),
        }
        for i in range(6)
        for k in range(18)
        if _board[0, i] == 18 and (_exact[i, k] > 0.01 or _learned[i, k] > 0.06)
    ]
    _data = pd.DataFrame(_rows)
    _data["label"] = _data["place"].astype(str) + ". " + _data["word"]
    _base = alt.Chart(_data).encode(y=alt.Y("label:N", title=None, sort=None))
    _bars = _base.mark_bar(color=GREEN, opacity=0.6).encode(
        x=alt.X("learned:Q", title="chance (grey mark: perfect)", scale=alt.Scale(domain=[0, 1]))
    )
    _marks = _base.mark_tick(color=GREY, thickness=3, size=13).encode(x="perfect:Q")
    _floor = float(entropies(_chances))
    _points = pd.DataFrame({"round": list(curve), "loss": list(curve.values())})
    _points["round + 1"] = _points["round"] + 1
    _line = (
        alt.Chart(_points)
        .mark_line(point=True, color=GREEN)
        .encode(
            x=alt.X(
                "round + 1",
                scale=alt.Scale(type="log", domain=[1, 1300], nice=False),
                title="training round + 1 (log scale)",
            ),
            y=alt.Y("loss", title="loss (nats)", scale=alt.Scale(domain=[0, 18])),
        )
    )
    _here = (
        alt.Chart(_points[_points["round"] == stop_at.value])
        .mark_circle(size=170, color=VIOLET, opacity=1)
        .encode(x="round + 1", y=alt.Y("loss", title="loss (nats)"))
    )
    _rule = (
        alt.Chart(pd.DataFrame({"y": [_floor]}))
        .mark_rule(color=BLUE, strokeWidth=2, strokeDash=[6, 3])
        .encode(y=alt.Y("y", title="loss (nats)"))
    )
    _out, _ = write_masked(400, np.random.default_rng(3), network=lambda b: network(_params, b)[2])
    _lines = "  \n".join(
        " ".join(_words[k] for k in b) + ("" if share_valid(b[None]) else " ✗") for b in _out[:5]
    )
    mo.vstack(
        [
            mo.md(
                "### A real network, trained on this page\nAbout 22,000 weights, 128 sentences per round. **Move the slider** to stop the training early."
            ),
            mo.hstack([stop_at, clue], justify="start", wrap=True),
            mo.hstack(
                [
                    (_line + _here + _rule).properties(
                        width=270,
                        height=250,
                        title=f"Diffusion loss: {curve[stop_at.value]:.2f} nats",
                    ),
                    (_bars + _marks).properties(
                        width=200, height=250, title="Guesses for the board"
                    ),
                    mo.md(
                        f"**It writes** (one word per call)\n\n{_lines}\n\n**{100 * share_valid(_out):.0f}%** of 400 are correct"
                    ).style(width="min(280px, 86vw)"),
                ],
                justify="start",
                wrap=True,
            ),
            mo.md(
                rf"Blue line: the entropy of the language, **{_floor:.2f}** nats. By the proof above no network can get below it, and GPT has the same floor."
            ),
        ]
    )


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Code: the whole method in PyTorch": mo.md(
                r"""
                `model` is any transformer **without** the causal mask: word numbers in, one row of scores per place out. This code is shown, not run here; PyTorch does not work in the browser.

                ```python
                import torch
                import torch.nn.functional as F

                def training_loss(model, x, mask_id):                    # x: word numbers, shape (batch, length)
                    t = torch.rand(len(x), 1, device=x.device).clamp(min=1e-3)   # one random time per text
                    hidden = torch.rand(x.shape, device=x.device) < t    # each word is masked with chance t
                    z = torch.where(hidden, mask_id, x)
                    loss = F.cross_entropy(model(z).transpose(1, 2), x, reduction="none")
                    return (loss * hidden / t).sum(1).mean()             # only hidden words count, weight 1/t

                @torch.no_grad()
                def sample(model, length, mask_id, calls):
                    z = torch.full((1, length), mask_id)                 # pure noise
                    for n in range(calls):
                        t, s = 1 - n / calls, 1 - (n + 1) / calls        # now, next
                        scores = model(z)
                        scores[..., mask_id] = -torch.inf                # never write a mask
                        guess = torch.distributions.Categorical(logits=scores).sample()
                        reveal = torch.rand(z.shape) < (t - s) / t       # the coin from section 2
                        z = torch.where((z == mask_id) & reveal, guess, z)
                    return z
                ```
                """
            )
        }
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Fewer calls, more mistakes

    Section 3 wrote one word per call, which is no faster than GPT. The promise of diffusion is to **ask fewer times**: reveal several words per call. It starts with all 6 in one call; then try fewer.
    """)


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(FastWriter())


@app.cell(hide_code=True)
def _():
    alpha = mo.ui.slider(0, 1, 0.05, value=0, label=r"loss knob $\alpha$", show_value=True)
    split_step = mo.ui.slider(1, 4, 1, value=1, label="reveal proof", show_value=True)
    return alpha, split_step


@app.cell(hide_code=True)
def _(split_step):
    _truth, _, _ = best_pair(0)
    _together = np.outer(_truth.sum(1), _truth.sum(0))
    _who, _verb = ["she", "he", "they", "we"], ["sells", "buys", "sell", "buy"]
    mo.vstack(
        [
            mo.md(
                "### What exactly goes wrong?\nThe network gives a chance for **each place**. Drawing two places in one call multiplies them as if they were independent."
            ),
            mo.hstack(
                [
                    cell_grid(_truth, _who, _verb, "The language"),
                    cell_grid(_together, _who, _verb, "Both drawn in one call", wrong=_truth == 0),
                    mo.md(
                        "Half of the chance lands on red pairs that never occur.\n\nThe distance between the tables is **0.69 nats**: precisely the information that the pronoun carries about the verb."
                    ).style(width="min(280px, 86vw)"),
                ],
                justify="start",
                align="center",
                wrap=True,
            ),
            proof(
                split_step,
                [
                    (
                        r"\text{error} = \sum_{a,b} p(a, b) \log \frac{p(a, b)}{p(a)\, p(b)}",
                        "How far the product is from the truth (the KL divergence). It is 0 only if a and b are independent.",
                    ),
                    (
                        r"= H(A) + H(B) - H(A, B)",
                        "Split the logarithm into three averages. This is the mutual information: what one word tells about the other.",
                    ),
                    (
                        r"\text{for } m \text{ words:} \quad \text{error} = \sum_i H(X_i) - H(X_1, \dots, X_m)",
                        "The same split, with more factors.",
                    ),
                    (
                        r"\text{error} \;\le\; \sum_i H(X_i) \qquad\blacksquare",
                        "Entropy is never negative. So if the entropies revealed in one call stay below a budget, the error of that call does too.",
                    ),
                ],
            ),
            mo.md(
                "The last line is a sampler: reveal the surest words until the budget is spent ([entropy-bounded unmasking](https://arxiv.org/abs/2505.24857), 2025). "
                "Google's open [DiffusionGemma](https://ai.google.dev/gemma/docs/diffusiongemma) (2026) uses such an entropy bound, set to 0.1, on blocks of 256 tokens."
            ).callout(kind="info"),
        ]
    )


@app.cell(hide_code=True)
def _():
    _rng = np.random.default_rng(0)
    speed_rows = []
    for _picker, _settings in (
        ("random order", (6, 3, 2, 1)),
        ("surest first", (6, 3, 2, 1)),
        ("entropy budget", (9, 2.1, 1.0, 0.5)),
    ):
        for _setting in _settings:
            _args = {"budget": _setting} if _picker == "entropy budget" else {"per_call": _setting}
            _boards, _calls = write_masked(1200, _rng, _picker, **_args)
            speed_rows.append(
                {
                    "picker": _picker,
                    "calls": _calls,
                    "correct": share_valid(_boards),
                    "setting": _setting,
                }
            )
    return (speed_rows,)


@app.cell(hide_code=True)
def _(speed_rows):
    _data = pd.DataFrame(speed_rows)
    _chart = (
        alt.Chart(_data)
        .mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2)
        .encode(
            x=alt.X(
                "calls", title="network calls per sentence", scale=alt.Scale(domain=[0.5, 6.5])
            ),
            y=alt.Y(
                "correct",
                title="correct sentences",
                axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1]),
            ),
            strokeDash=alt.StrokeDash(
                "picker",
                title="which words first?",
                sort=["random order", "surest first", "entropy budget"],
                legend=alt.Legend(orient="bottom"),
            ),
            shape=alt.Shape(
                "picker",
                title="which words first?",
                sort=["random order", "surest first", "entropy budget"],
            ),
            color=alt.value(VIOLET),
            tooltip=[
                "picker",
                "setting",
                alt.Tooltip("calls", format=".1f"),
                alt.Tooltip("correct", format=".0%"),
            ],
        )
        .properties(width=400, height=230)
    )
    mo.hstack(
        [
            _chart,
            mo.md(
                """
                **Surest first loses here.** Partners such as *in* and *town* are equally sure, so it draws exactly the words that depend on each other.
                Real text has many words that are almost certain, and there the rule works well.

                **The budget is safe** because it counts the total doubt: at 1.0 it never breaks a sentence and still saves a call.
                """
            ).style(width="min(300px, 86vw)"),
        ],
        justify="start",
        align="center",
        wrap=True,
        gap=1.5,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Repair 1: let the model change its mind

    With masks, a revealed word is final. So a wrong pair stays, and later words build on it. Two ways to **revise** a finished draft:
    """)


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Repair())


@app.cell(hide_code=True)
def _():
    _rng = np.random.default_rng(5)
    _start, _ = write_masked(1200, _rng, per_call=6)
    fix_rows = [
        {
            "method": "random words from the start",
            "calls": n,
            "correct": share_valid(write_uniform(1200, n, _rng)),
        }
        for n in range(1, 10)
    ]
    for _name, _action, _cost in (
        ("draft, then edit in place", "edit", 1),
        ("draft, then remask", "remask", 2),
    ):
        _boards, _calls = _start, 1
        while _calls < 10:
            fix_rows.append({"method": _name, "calls": _calls, "correct": share_valid(_boards)})
            _boards, _calls = repair(_boards, _action, 1, _rng), _calls + _cost
    return (fix_rows,)


@app.cell(hide_code=True)
def _(fix_rows):
    _order = ["draft, then remask", "random words from the start", "draft, then edit in place"]
    _chart = (
        alt.Chart(pd.DataFrame(fix_rows))
        .mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2)
        .encode(
            x=alt.X("calls:Q", title="network calls per sentence", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y(
                "correct",
                title="correct sentences",
                axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1]),
            ),
            strokeDash=alt.StrokeDash(
                "method",
                title=None,
                sort=_order,
                legend=alt.Legend(orient="bottom", columns=1, labelLimit=260),
            ),
            shape=alt.Shape("method", title=None, sort=_order),
            color=alt.value(VIOLET),
            tooltip=["method", "calls", alt.Tooltip("correct", format=".0%")],
        )
        .properties(width=400, height=230)
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    _chart,
                    mo.md(
                        """
                        **Editing gets stuck.** For *she sell* the model gives *she* only 43%, but the best replacement, *they*, just 34%. Nothing is sure enough to act on.

                        **Remasking** removes the doubtful word first; then the rest of the sentence decides.

                        **Random words** (section 1) need no repair step: every word may change at every call.
                        """
                    ).style(width="min(340px, 86vw)"),
                ],
                justify="start",
                align="center",
                wrap=True,
                gap=1.5,
            ),
            mo.md(
                "In the papers: [ReMDM](https://arxiv.org/abs/2503.00307) (2025) remasks at random times; [LLaDA2.1](https://arxiv.org/abs/2602.08676) (2026) edits in place, after training on noisy text; "
                "[Remask, Don't Replace](https://arxiv.org/abs/2604.18738) (2026) compared the two on real models and also found remasking better; "
                "[ProSeCo](https://arxiv.org/abs/2602.11590) (2026) trains on the model's own mistakes. DiffusionGemma uses random words."
            ).callout(kind="info"),
        ]
    )


@app.cell(hide_code=True)
def _(alpha):
    _truth, _a, _b = best_pair(alpha.value)
    _q = np.outer(_a, _b)
    _good = float(_q[_truth > 0].sum())
    _variety = math.exp(float(entropies(_q[None].reshape(1, -1))[0]))
    _who, _verb = ["she", "he", "they", "we"], ["sells", "buys", "sell", "buy"]
    if alpha.value <= 0.5:
        _message, _kind = "Every place covers all its options, so half of the pairs clash.", "warn"
    elif alpha.value < 0.9:
        _message, _kind = (
            "The model has picked one group (*they / we* is lost). Inside it every pair is correct, so one call is enough.",
            "success",
        )
    else:
        _message, _kind = "Nearly one answer is left: always correct, hardly any variety.", "info"
    mo.vstack(
        [
            mo.md(
                "### Repair 2: train for few calls\nThe usual loss asks each place to cover all its options. For one-call writing it is better to **commit** to options that fit together. "
                "The *alpha loss* $(1 - p^{\\alpha})/\\alpha$ on whole answers has a knob: near 0 it is the usual $-\\log p$. **Turn it past 0.5.**"
            ),
            alpha,
            mo.hstack(
                [
                    cell_grid(_truth, _who, _verb, "The language"),
                    cell_grid(_q, _who, _verb, "Best one-call model", wrong=_truth == 0),
                    mo.md(
                        f"Correct pairs: **{100 * _good:.0f}%**\n\nVariety: like **{_variety:.1f}** equally likely pairs"
                    ).style(width="min(280px, 86vw)"),
                ],
                justify="start",
                align="center",
                wrap=True,
            ),
            mo.md(_message).callout(kind=_kind),
            mo.md(
                r"This is computed, not trained. [AlphaDLM](https://arxiv.org/abs/2609.38066) (2026) proves that for $m$ words in such separate groups, every $\alpha$ between $1/m$ (here $1/2$) and 1 picks one group and keeps all its answers. "
                "**Distillation** has the same goal by another route: a student learns to do in a few calls what its teacher does in many "
                "([Duo](https://arxiv.org/abs/2506.10892), [D-MMD](https://arxiv.org/abs/2603.20155), [T3D](https://arxiv.org/abs/2602.12262))."
            ),
        ]
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Blocks: longer text

    Section 4 wrote 6 words. Real answers have unknown length, and reading the whole page again at every call is slow. **Drag the block size** from 1 to 24.
    """)


@app.cell(hide_code=True)
def _():
    blocks = mo.ui.anywidget(BlockDial())
    mo.vstack([blocks])
    return (blocks,)


@app.cell(hide_code=True)
def _():
    lanes_gpu = mo.ui.slider(
        1, 24, 1, value=8, label="words the chip handles at once", show_value=True
    )
    block_step = mo.ui.slider(1, 3, 1, value=1, label="reveal proof", show_value=True)
    return block_step, lanes_gpu


@app.cell(hide_code=True)
def _(block_step, blocks, lanes_gpu):
    _calls = blocks.value["calls"]
    _sizes = [1, 2, 3, 4, 6, 8, 12, 24]
    _speed = [b / (min(_calls, b) * max(1, b / lanes_gpu.value)) for b in _sizes]
    _data = pd.DataFrame(
        {
            "block size": _sizes,
            "words per tick": _speed,
            "chosen": [b == blocks.value["block"] for b in _sizes],
        }
    )
    _chart = (
        alt.Chart(_data)
        .mark_bar()
        .encode(
            x="block size:O",
            y=alt.Y(
                "words per tick",
                title="speed (GPT = 1)",
                scale=alt.Scale(domain=[0, 8 if max(_speed) <= 8 else 24]),
            ),
            color=alt.condition("datum.chosen", alt.value(VIOLET), alt.value(GREY)),
            tooltip=["block size", alt.Tooltip("words per tick", format=".1f")],
        )
        .properties(width=290, height=200)
    )
    mo.hstack(
        [
            column(
                *[
                    mo.md(
                        "### How big should a block be?\nA simple model: a call takes one tick for as many words as fit in the chip, and longer beyond that. *Calls per block* comes from the picture above."
                    ),
                    lanes_gpu,
                    _chart,
                    mo.md("Speed stops growing once a block fills the chip."),
                ],
                width=410,
            ),
            column(
                *[
                    mo.md(
                        "### Is it still one honest language model?\nCut the text into blocks $x^{(1)}, \\dots, x^{(B)}$."
                    ),
                    proof(
                        block_step,
                        [
                            (
                                r"\log p(x) = \sum_{b=1}^{B} \log p\big(x^{(b)} \mid \text{earlier blocks}\big)",
                                "The chain rule, with blocks instead of words.",
                            ),
                            (
                                r"-\log p\big(x^{(b)} \mid \text{earlier}\big) \le \text{fill-in loss of block } b",
                                "Section 3's proof, applied to one block with clean words before it.",
                            ),
                            (
                                r"-\log p(x) \le \sum_{b} \text{fill-in loss of block } b \qquad\blacksquare",
                                "Add up. Blocks of 1 word give GPT's loss exactly; one block gives section 3.",
                            ),
                        ],
                    ),
                ],
                width=430,
            ),
        ],
        justify="start",
        wrap=True,
        gap=1.5,
    )


@app.cell(hide_code=True)
def _():
    mo.md(
        "This is [block diffusion](https://arxiv.org/abs/2503.09573) (2025), and most large models now use it. According to an [October 2026 overview](https://arxiv.org/abs/2610.33391), "
        "LLaDA uses blocks of 32 tokens, DiffusionGemma 256 and Nemotron Diffusion 16. "
        "The newest step is to split the network: one part reads the finished text once, another does the repeated denoising ([E2D2](https://arxiv.org/abs/2510.22852), [TwoTower](https://arxiv.org/abs/2606.26493))."
    ).callout(kind="info")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The research map, 2021 to 2026

    Every advance answers one weakness you have now met. **Click a dot**, or step through time. Numbers are the authors' own.
    """)


@app.cell(hide_code=True)
def _():
    LANES = [
        "Noise for words",
        "Loss and training",
        "Which words first?",
        "Changing its mind",
        "Fewer calls",
        "Long text, caching",
        "Mixing with GPT",
    ]

    def _p(lane, when, date, name, idea, see, link, up=0):
        return {
            "lane": lane,
            "when": when,
            "date": date,
            "name": name,
            "idea": idea,
            "see": see,
            "url": link if link.startswith("http") else f"https://arxiv.org/abs/{link}",
            "up": up,
        }

    papers = sorted(
        [
            _p(
                0,
                2021.5,
                "July 2021",
                "D3PM",
                "Diffusion with a table of chances instead of Gaussian noise. Masks, random words and more are all special cases.",
                "Section 1",
                "2107.03006",
            ),
            _p(
                0,
                2022.4,
                "May 2022",
                "Diffusion-LM",
                "Keeps Gaussian noise, but adds it to word vectors and rounds back to words at the end.",
                "The other road from section 1",
                "2205.14217",
            ),
            _p(
                1,
                2023.8,
                "Oct 2023",
                "SEDD",
                "Learns the ratios between neighbouring texts, the word version of image diffusion's arrows. Competes with GPT-2 at the same size.",
                "Section 2",
                "2310.16834",
                -8,
            ),
            _p(
                1,
                2024.44,
                "June 2024",
                "MDLM and MD4",
                "Two groups find that the loss for masks shrinks to a weighted fill-in-the-blank loss.",
                "Section 3",
                "2406.07524",
            ),
            _p(
                1,
                2024.95,
                "Dec 2024",
                "Guidance for discrete diffusion",
                "Steers the text towards a wanted property, as image generators do with prompts, and gives random-word noise a better loss.",
                "Not covered here",
                "2412.10193",
                8,
            ),
            _p(
                1,
                2025.12,
                "Feb 2025",
                "LLaDA",
                "The fill-in loss at 8 billion weights, from scratch, competitive with an autoregressive model of similar size.",
                "Section 3",
                "2502.09992",
                -8,
            ),
            _p(
                2,
                2025.1,
                "Feb 2025",
                "Train for the worst, plan for the best",
                "Random orders force the network to learn hopelessly hard blanks. Choosing the order while writing avoids most of them.",
                "Section 4: which words first",
                "2502.06768",
                -8,
            ),
            _p(
                3,
                2025.17,
                "March 2025",
                "ReMDM",
                "Masks some finished words again. More calls now mean better text, a new way to spend computing power.",
                "Section 4: remask",
                "2503.00307",
            ),
            _p(
                5,
                2025.2,
                "March 2025",
                "Block diffusion (BD3-LM)",
                "Left to right between blocks, diffusion inside. Any length, with caching.",
                "Section 5",
                "2503.09573",
            ),
            _p(
                2,
                2025.4,
                "May 2025",
                "Entropy-bounded unmasking",
                "Reveals as many words per call as an entropy budget allows.",
                "Section 4: the budget",
                "2505.24857",
                8,
            ),
            _p(
                5,
                2025.45,
                "May 2025",
                "Fast-dLLM",
                "Adds an approximate cache and a confidence rule to existing models without new training. Up to 27.6 times the throughput.",
                "Sections 4 and 5",
                "2505.22618",
                8,
            ),
            _p(
                4,
                2025.44,
                "June 2025",
                "Duo (The Diffusion Duality)",
                "Random-word noise is Gaussian noise seen through argmax, so few-step distillation carries over from images.",
                "Section 1",
                "2506.10892",
            ),
            _p(
                1,
                2025.8,
                "Oct 2025",
                "Soft masks",
                "Instead of a blank [M], a hidden word carries a blend of its best guesses into the next call.",
                "Fixes: each call forgets half-made decisions",
                "2510.17206",
                -8,
            ),
            _p(
                5,
                2025.82,
                "Oct 2025",
                "E2D2",
                "An encoder reads the clean text once; a light decoder repeats the denoising.",
                "Section 5",
                "2510.22852",
            ),
            _p(
                3,
                2026.1,
                "Feb 2026",
                "LLaDA2.1",
                "Drafts fast, then overwrites words it no longer believes. 100 billion weights; 892 tokens per second reported on one coding test.",
                "Section 4: edit in place",
                "2602.08676",
                -8,
            ),
            _p(
                3,
                2026.13,
                "Feb 2026",
                "ProSeCo",
                "Trains the network to correct its own wrong drafts.",
                "Section 4",
                "2602.11590",
                9,
            ),
            _p(
                4,
                2026.22,
                "March 2026",
                "D-MMD",
                "A student with few calls matches its teacher's average behaviour, and can beat the teacher.",
                "Section 4: distillation",
                "2603.20155",
            ),
            _p(
                3,
                2026.33,
                "April 2026",
                "Remask, Don't Replace",
                "Separates finding a doubtful word from fixing it. Remasking beats overwriting, with no training.",
                "Section 4: remask",
                "2604.18738",
            ),
            _p(
                0,
                2026.45,
                "June 2026",
                "DiffusionGemma",
                "Google's open 26-billion model: random-word noise, blocks of 256, an entropy bound, typically 12 to 16 steps per block. Up to 4 times faster on GPUs, but Google rates its quality below the standard Gemma 4.",
                "Sections 1, 4 and 5 together",
                "https://ai.google.dev/gemma/docs/diffusiongemma",
            ),
            _p(
                5,
                2026.48,
                "June 2026",
                "TwoTower",
                "Freezes a GPT-like model as the reader and trains a second one as the denoiser. 98.7% of the quality at 2.42 times the speed.",
                "Section 5",
                "2606.26493",
            ),
            _p(
                6,
                2026.52,
                "July 2026",
                "Nemotron-Labs-Diffusion",
                "One model with three modes: GPT, diffusion, and diffusion drafts that the GPT mode checks.",
                "Block size 1 and larger, in one model",
                "2607.05722",
            ),
            _p(
                6,
                2026.68,
                "Sept 2026",
                "Uno",
                "Keeps the GPT-like model as the judge and adds light diffusion weights that draw several words at once from it. Up to 3 times faster, without changing its answers' distribution.",
                "Diffusion as an accelerator",
                "2609.04010",
            ),
            _p(
                4,
                2026.75,
                "Sept 2026",
                "AlphaDLM",
                "Changes the loss so that a one-call answer commits to words that fit together.",
                "Section 4: the alpha knob",
                "2609.38066",
            ),
            _p(
                0,
                2026.77,
                "Oct 2026",
                "Nemotron-Labs-Sigma",
                "Gaussian noise on learned word vectors returns, now at 8 billion weights, and beats masked models of its class in its own tests.",
                "The other road from section 1",
                "2610.02665",
            ),
            _p(
                1,
                2026.8,
                "Oct 2026",
                "The 16× gap, revisited",
                "Diffusion was thought to need 16 times GPT's training effort. With fairer scoring, a split network and blocks of 32 it is 7.8 times; with blocks of 4 it is 3.",
                "Sections 3 and 5",
                "2610.17590",
            ),
            _p(
                2,
                2026.89,
                "Nov 2026",
                "Rolling entropy sampling (RES)",
                "Stores finished words at the front of a block while later ones stay open: 25.5 instead of 19.3 tokens per call, for about 2 points of accuracy.",
                "Sections 4 and 5",
                "2611.29066",
            ),
        ],
        key=lambda q: q["when"],
    )
    mo.ui.anywidget(
        ResearchMap(
            papers=papers, lanes=LANES, first=[q["name"] for q in papers].index("MDLM and MD4")
        )
    )


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Still open at the end of 2026:** which noise is best (masks learn faster, random words repair themselves, Gaussian vectors are back); how to close the remaining training gap to GPT;
    and whether diffusion ends up as a rival to GPT-like models or as their accelerator. Companies' speed claims depend heavily on hardware and settings, so compare them with care.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Putting it together

    Build your own writer. The **noise** is from section 1, the perfect guesses from sections 2 and 3, the **calls** and **repairs** from section 4. Grey dots are all other choices.
    """)


@app.cell(hide_code=True)
def _():
    lab_rows = []
    _rng = np.random.default_rng(11)
    for _n in (1, 2, 3, 6):
        for _rounds in range(4):
            for _action in ("remask", "edit") if _rounds else ("none",):
                _cost = _n + _rounds * (2 if _action == "remask" else 1)
                _boards, _ = write_masked(1000, _rng, per_call=6 // _n)
                _boards = repair(_boards, _action, _rounds, _rng) if _rounds else _boards
                lab_rows.append(
                    {
                        "noise": "masks",
                        "first": _n,
                        "repair": _action,
                        "rounds": _rounds,
                        "calls": _cost,
                        "correct": share_valid(_boards),
                        "boards": _boards[:6],
                    }
                )
    for _n in (1, 2, 3, 6):
        _boards = write_uniform(1000, _n, _rng)
        lab_rows.append(
            {
                "noise": "random words",
                "first": _n,
                "repair": "none",
                "rounds": 0,
                "calls": _n,
                "correct": share_valid(_boards),
                "boards": _boards[:6],
            }
        )
    lab_noise = mo.ui.dropdown(["masks", "random words"], value="masks", label="noise")
    lab_calls = mo.ui.slider(
        steps=[1, 2, 3, 6], value=1, label="calls for the draft", show_value=True
    )
    lab_repair = mo.ui.dropdown(["none", "edit", "remask"], value="none", label="repair")
    lab_rounds = mo.ui.slider(1, 3, 1, value=1, label="repair rounds", show_value=True)
    return lab_calls, lab_noise, lab_repair, lab_rounds, lab_rows


@app.cell(hide_code=True)
def _(lab_calls, lab_noise, lab_repair, lab_rounds, lab_rows):
    _words = language()[2]
    _fix = "none" if lab_noise.value == "random words" else lab_repair.value
    _turns = lab_rounds.value if _fix != "none" else 0
    _mine = next(
        r
        for r in lab_rows
        if (r["noise"], r["first"], r["repair"], r["rounds"])
        == (lab_noise.value, lab_calls.value, _fix, _turns)
    )
    _all = pd.DataFrame([{k: v for k, v in r.items() if k != "boards"} for r in lab_rows])
    _axes = {
        "x": alt.X("calls:Q", title="network calls per sentence", scale=alt.Scale(domain=[0, 13])),
        "y": alt.Y(
            "correct:Q",
            title="correct sentences",
            axis=alt.Axis(format="%"),
            scale=alt.Scale(domain=[0, 1.02]),
        ),
    }
    _dots = (
        alt.Chart(_all)
        .mark_circle(size=60, color=GREY, opacity=0.5)
        .encode(
            **_axes,
            tooltip=[
                "noise",
                "first",
                "repair",
                "rounds",
                "calls",
                alt.Tooltip("correct", format=".0%"),
            ],
        )
    )
    _me = (
        alt.Chart(_all[(_all["calls"] == _mine["calls"]) & (_all["correct"] == _mine["correct"])])
        .mark_circle(size=220, color=VIOLET, opacity=1)
        .encode(**_axes)
    )
    _texts = {tuple(s) for s in language()[0].tolist()}
    _lines = "  \n".join(
        " ".join(_words[k] for k in b) + (" ✓" if tuple(b) in _texts else " ✗")
        for b in _mine["boards"].tolist()
    )
    _solved = _mine["correct"] >= 0.9 and _mine["calls"] <= 5
    _note = (
        " Random words need no separate repair, so that control is ignored."
        if lab_noise.value == "random words" and lab_repair.value != "none"
        else ""
    )
    mo.vstack(
        [
            mo.hstack([lab_noise, lab_calls, lab_repair, lab_rounds], justify="start", wrap=True),
            mo.hstack(
                [
                    (_dots + _me).properties(width=380, height=260),
                    mo.md(
                        f"**{100 * _mine['correct']:.0f}% correct with {_mine['calls']} call{'s' * (_mine['calls'] > 1)}**\n\n{_lines}\n\n{_note}"
                    ).style(width="min(280px, 86vw)"),
                ],
                justify="start",
                align="center",
                wrap=True,
            ),
            mo.md(
                "**Solved.** A quick draft plus targeted repair beats careful slow writing: the idea behind most 2026 models."
                if _solved
                else "**Challenge:** at least 90% correct sentences with at most 5 calls."
            ).callout(kind="success" if _solved else "info"),
            mo.md(
                "On six words, one word per call (6 calls) is already perfect, so the gain is small. For a block of 256 words it would take 256 calls, while drafting and repairing can take far fewer."
            ),
        ]
    )


@app.cell(hide_code=True)
def _():
    match = mo.ui.anywidget(
        MatchingWidget(
            question="Match each weakness with the idea that answers it.",
            left=[
                "Gaussian noise makes no sense on word numbers",
                "Partners drawn in one call disagree",
                "A revealed word can never change",
                "Unknown length, and no caching",
            ],
            right=[
                "Blocks, left to right",
                "Masks or random words",
                "An entropy budget per call",
                "Remask doubtful words",
            ],
            correct_matches={0: 1, 1: 2, 2: 3, 3: 0},
        )
    )
    mo.vstack([mo.md("## Check yourself"), match])


@app.cell(hide_code=True)
def _():
    mo.md("""
    ---
    **Simplified here:** real models use tokens (pieces of words), transformers and vocabularies of 100,000 or more. Left out: guidance, reinforcement learning, continuous-time rates and pictures with text.
    The toy results show the mechanisms, not the size of the effects in real models.
    **A good next read:** [How To Build A Modern Diffusion Language Model](https://arxiv.org/abs/2610.33391) (2026).
    """)


if __name__ == "__main__":
    app.run()
