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
# title = "System 1 decision models"
# summary = "Build a small model that reads a message and a menu it has never seen, and answers with honest probabilities."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="System 1 decision models")

with app.setup:
    import base64
    import math
    import random
    import sys
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: grey = classic classifier, violet = menu and decision model, blue = message,
    # orange = System 2, green = the truth, red = mistakes.
    GREY, VIOLET, BLUE, ORANGE, GREEN, RED = (
        "#8a8f98", "#8b5cf6", "#257de0", "#e8650a", "#0f9d76", "#e5383b",
    )  # fmt: skip

    DESKS = """
    card bank payment | atm chip wallet stolen swiped
    parcel delivery shipping | courier tracking package doorstep van
    refund return money | receipt reimburse exchange faulty unwanted
    login account password | username locked reset code signin
    invoice bill charge | overdue statement amount billed fee
    network wifi internet | router signal offline slow cable
    travel flight booking | airport luggage gate seat visa
    repair fix service | broken cracked screen spare technician
    job career hiring | resume interview salary vacancy apply
    insurance claim cover | accident policy damage injury flood
    energy power electricity | meter outage voltage heating kettle
    garden plant seed | soil roots watering leaves pot
    pet animal vet | puppy vaccine leash kitten fur
    music concert ticket | band stage guitar singer encore
    gift voucher present | birthday ribbon surprise wrapping balloon
    school course class | teacher homework exam pupil lesson
    """
    HURRY = """
    urgent now emergency | immediately asap tonight deadline hurry
    later whenever relaxed | someday eventually patient unhurried anytime
    """
    MOOD = """
    angry upset complaint | furious terrible unacceptable worst disgusted
    happy pleased praise | wonderful thanks great love perfect
    puzzled question unsure | how why explain confusing unclear
    """
    FILLER = ["hello", "my", "the", "please", "i", "and", "with", "is", "about", "our", "it", "was"]

    def topics(text):
        return [[part.split() for part in line.split("|")] for line in text.strip().splitlines()]

    GROUPS = {"desk": topics(DESKS), "hurry": topics(HURRY), "mood": topics(MOOD)}
    UNSEEN = {"card", "music", "gift", "pet", "angry", "happy", "puzzled"}  # never on a menu during training
    TRUE = 0.45  # how often a topic word comes from the true topic; otherwise from a random one of its group

    ID = {
        w: i
        for i, w in enumerate(
            ["<pad>", "<mark>", "<sep>", *FILLER, *(w for g in GROUPS.values() for t in g for part in t for w in part)]
        )
    }
    TOPICS = {names[0]: [names, words] for g in GROUPS.values() for names, words in g}

    # Shared by the custom widgets.
    BASE = """
    const NS = "http://www.w3.org/2000/svg";
    const make = (tag, attrs = {}, text) => {
      const node = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    // Range inputs, one per [trait, label, min, max, step, text of the value].
    const knobs = (model, list) => {
      const box = document.createElement("div"); box.className = "knobs";
      const shown = list.map(([key, label, min, max, step, say]) => {
        const row = document.createElement("label"), input = document.createElement("input");
        const out = document.createElement("b");
        Object.assign(input, { type: "range", min, max, step });
        input.addEventListener("input", () => {
          model.set(key, +input.value); model.save_changes();
        });
        row.append(label, input, out); box.append(row);
        return () => { input.value = model.get(key); out.textContent = say(model.get(key)); };
      });
      return [box, () => shown.forEach(f => f())];
    };
    // Follow a drag: calls move(x, y) in the drawing's own units.
    const follow = (svg, target, move) => {
      let on = false;
      const at = e => {
        const b = svg.getBoundingClientRect(), v = svg.viewBox.baseVal;
        move((e.clientX - b.left) / b.width * v.width, (e.clientY - b.top) / b.height * v.height);
      };
      target.addEventListener("pointerdown", e => {
        on = true; target.setPointerCapture(e.pointerId); at(e);
      });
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
    const C = { classic: "#8a8f98", menu: "#8b5cf6", msg: "#257de0", slow: "#e8650a", good: "#0f9d76", bad: "#e5383b" };
    const button = (text, act) => {
      const b = document.createElement("button"); b.textContent = text;
      b.addEventListener("click", act); return b;
    };
    const press = (g, act) => {
      g.setAttribute("tabindex", 0); g.setAttribute("role", "button"); g.style.cursor = "pointer";
      g.addEventListener("click", act);
      g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); } });
    };
    """

    BASE_CSS = """
    .bd { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); }
    .bd svg { width: 100%; max-width: 740px; display: block; touch-action: pan-y; }
    .bd svg text { font-size: 12px; fill: light-dark(#59606b, #a9b0ba); }
    .bd svg text.big { font-size: 15px; font-weight: 700; fill: light-dark(#1f2328, #e6e6e6); }
    .bd .axis { stroke: #8a8f98; }
    .bd .grid { stroke: #8a8f98; stroke-opacity: .2; }
    .bd .handle { cursor: grab; touch-action: none; stroke: light-dark(#fff, #181c1a); stroke-width: 2; }
    .bd .handle:focus { outline: 2px solid #8b5cf6; outline-offset: 2px; }
    .bd .knobs { display: flex; flex-wrap: wrap; gap: 6px 22px; margin: 4px 0 8px; }
    .bd .knobs label { display: flex; align-items: center; gap: 7px; }
    .bd .knobs input { width: 120px; accent-color: #257de0; }
    .bd .knobs b { min-width: 44px; font-variant-numeric: tabular-nums; }
    .bd button { font: inherit; color: inherit; background: none; cursor: pointer;
      border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .bd button[aria-pressed=true] { background: #8b5cf633; border-color: #8b5cf6; }
    .bd button:disabled { opacity: .35; cursor: default; }
    .bd .bar { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 8px; align-items: center; }
    .bd .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; max-width: 740px; }
    .bd .box { fill: light-dark(#fff, #181c1a); }
    """

    NET = r"""
    // The decision model, in the page: words and a menu in, one score per option out.
    const unpack = text => Object.fromEntries(text.trim().split(/\s+/).map(line => {
      const [name, shape, scale, data] = line.split("|"), raw = atob(data), v = new Float32Array(raw.length);
      for (let i = 0; i < v.length; i++) v[i] = (raw.charCodeAt(i) << 24 >> 24) * scale / 127;
      return [name, { v, d: +shape.split("x")[1] }];
    }));
    const layOut = (words, options, shared) => {
      const t = [];
      options.forEach((o, j) => ["<mark>", ...o].forEach((w, k) => t.push({ w, pos: shared ? k : t.length, block: j + 1 })));
      const first = shared ? 4 : t.length;
      ["<sep>", ...words].forEach((w, k) => t.push({ w, pos: first + k, block: 0 })); return t;
    };
    const think = (net, ids, tokens, blinders) => {
      const D = 32, N = tokens.length, looks = [];
      const linear = (x, k) => { const W = net[k + ".weight"], b = net[k + ".bias"].v, n = b.length, o = new Float32Array(n);
        for (let i = 0; i < n; i++) { let s = b[i]; for (let j = 0; j < W.d; j++) s += W.v[i * W.d + j] * x[j]; o[i] = s; } return o; };
      const norm = (x, k) => { const g = net[k + ".weight"].v, b = net[k + ".bias"].v; let m = 0, s = 0; for (const a of x) m += a / D; for (const a of x) s += (a - m) ** 2 / D;
        return x.map((a, i) => (a - m) / Math.sqrt(s + 1e-5) * g[i] + b[i]); };
      const add = (x, y) => x.map((a, i) => a + y[i]);
      let h = tokens.map(t => Float32Array.from({ length: D }, (_, i) => net["word.weight"].v[ids[t.w] * D + i] + net["place.weight"].v[t.pos * D + i]));
      const may = (i, j) => { const a = tokens[i].block, b = tokens[j].block; return !blinders || a === b || !a || !b; };
      for (const L of ["layers.0.", "layers.1."]) {
        const q = h.map(x => linear(norm(x, L + "norm1"), L + "qkv")), mean = [], H = D / 2;
        h = h.map((x, i) => { const o = new Float32Array(D), row = new Float32Array(N);
          for (const e of [0, 1]) { const s = q.map((y, j) => { if (!may(i, j)) return -Infinity; let a = 0; for (let c = 0; c < H; c++) a += q[i][e * H + c] * y[D + e * H + c]; return a / Math.sqrt(H); });
            const p = soft(s); p.forEach((w, j) => { row[j] += w / 2; if (w) for (let c = 0; c < H; c++) o[e * H + c] += w * q[j][2 * D + e * H + c]; }); }
          mean.push(row); return add(x, linear(o, L + "out")); });
        h = h.map(x => add(x, linear(linear(norm(x, L + "norm2"), L + "up").map(a => Math.max(a, 0)), L + "down"))); looks.push(mean);
      }
      const z = []; tokens.forEach((t, i) => { if (t.w === "<mark>") z.push(linear(norm(h[i], "norm"), "score")[0]); }); return { z, looks };
    };
    const soft = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
    """


@app.function(hide_code=True)
def unpack(text):
    """Weights are stored as whole numbers from -127 to 127, with one scale per table."""
    out = {}
    for line in text.split():
        name, shape, scale, data = line.split("|")
        table = np.frombuffer(base64.b64decode(data), dtype=np.int8).astype(np.float32)
        out[name] = table.reshape([int(n) for n in shape.split("x")]) * (float(scale) / 127)
    return out


@app.function(hide_code=True)
def lay_out(words, options, shared=True):
    """<mark> option <mark> option ... <sep> message: ids, positions, which block each token is in, marker places."""
    ids, pos, block, marks = [], [], [], []
    for j, option in enumerate(options, 1):
        marks.append(len(ids))
        for k, w in enumerate(["<mark>", *option]):
            pos.append(k if shared else len(ids))
            ids.append(ID[w])
            block.append(j)
    first = 4 if shared else len(ids)
    for k, w in enumerate(["<sep>", *words]):
        ids.append(ID[w])
        pos.append(first + k)
        block.append(0)
    return ids, pos, block, marks


@app.function(hide_code=True)
def scores(net, rows, shared=True, blinders=True):
    """The whole model: (message, menu) pairs in, one score per option out. Missing options get -infinity."""
    laid = [lay_out(w, o, shared) for w, o in rows]
    n, m = max(len(r[0]) for r in laid), max(len(r[3]) for r in laid)
    ids, pos = np.zeros((len(rows), n), int), np.zeros((len(rows), n), int)
    block, marks = np.full((len(rows), n), -1), np.full((len(rows), m), -1)
    for i, r in enumerate(laid):
        ids[i, : len(r[0])], pos[i, : len(r[0])], block[i, : len(r[0])] = r[:3]
        marks[i, : len(r[3])] = r[3]
    a, b = block[:, :, None], block[:, None, :]
    may = np.broadcast_to(b >= 0, (len(rows), n, n))
    if blinders:
        may = may & ((a == b) | (a == 0) | (b == 0))
    may = (may | np.eye(n, dtype=bool))[:, None]

    def norm(x, k):
        x = x - x.mean(-1, keepdims=True)
        return x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-5) * net[k + ".weight"] + net[k + ".bias"]

    def linear(x, k):
        return x @ net[k + ".weight"].T + net[k + ".bias"]

    h = net["word.weight"][ids] + net["place.weight"][pos]
    for t in ("layers.0.", "layers.1."):
        q, k, v = np.moveaxis(linear(norm(h, t + "norm1"), t + "qkv").reshape(len(rows), n, 3, 2, -1), (2, 3), (0, 2))
        look = np.where(may, q @ k.swapaxes(-1, -2) / math.sqrt(k.shape[-1]), -1e9)
        look = np.exp(look - look.max(-1, keepdims=True))
        look /= look.sum(-1, keepdims=True)
        h = h + linear((look @ v).swapaxes(1, 2).reshape(h.shape), t + "out")
        h = h + linear(np.maximum(linear(norm(h, t + "norm2"), t + "up"), 0), t + "down")
    z = linear(norm(h, "norm"), "score")[..., 0]
    return np.where(marks >= 0, np.take_along_axis(z, marks.clip(0), 1), -np.inf)


@app.function(hide_code=True)
def softmax(z, temperature=1.0):
    z = np.asarray(z) / temperature
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


@app.function(hide_code=True)
def message(rng, main="desk"):
    """Words, and the true topic in each group. A word is about the main topic, the hurry, the mood, or nothing."""
    truth = {g: rng.randrange(len(GROUPS[g])) for g in (main, "hurry", "mood")}
    words = []
    for _ in range(rng.randint(4, 9)):
        g = rng.choices([main, "hurry", "mood", None], [45, 12, 13, 30])[0]
        if g is None:
            words.append(rng.choice(FILLER))
        else:
            t = truth[g] if rng.random() < TRUE else rng.randrange(len(GROUPS[g]))
            words.append(rng.choice(GROUPS[g][t][1]))
    return words, truth


@app.function(hide_code=True)
def menu(rng, group, true, allowed):
    """The true topic and some rivals, shuffled. Each option is its name plus up to two more words."""
    rivals = [t for t in allowed if t != true]
    picked = [true, *rng.sample(rivals, rng.randint(1, min(4, len(rivals))))]
    rng.shuffle(picked)
    return picked, [GROUPS[group][t][0][: rng.randint(1, 3)] for t in picked]


@app.function(hide_code=True)
def best_possible(words, group, picked):
    """Bayes' rule with the true recipe: the most honest answer anyone could give."""
    n = len(GROUPS[group])
    odds = [(TRUE + (1 - TRUE) / n) / ((1 - TRUE) / n)] * len(picked)
    score = [o ** sum(w in GROUPS[group][t][1] for w in words) for o, t in zip(odds, picked, strict=True)]
    return [s / sum(score) for s in score]


@app.function(hide_code=True)
def fit_classic(x, y, classes, steps=300):
    """Softmax regression: one row of weights per class. Full-batch Adam with a little weight decay."""
    x = np.c_[x, np.ones(len(x))]
    w = np.zeros((x.shape[1], classes))
    m, v, goal = np.zeros_like(w), np.zeros_like(w), np.eye(classes)[y]
    for t in range(1, steps + 1):
        g = x.T @ (softmax(x @ w) - goal) / len(x) + 1e-3 * w
        m += 0.1 * (g - m)
        v += 0.001 * (g * g - v)
        w -= 0.05 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return w


@app.function(hide_code=True)
def count_words(messages):
    """Bag of words: how often each known word occurs."""
    x = np.zeros((len(messages), len(ID)))
    for i, words in enumerate(messages):
        for w in words:
            x[i, ID[w]] += 1
    return x


@app.function(hide_code=True)
def desk_messages(names, n, seed):
    """n messages whose true desk is one of `names`, and which one it is."""
    rng, desks, out = random.Random(seed), [t[0][0] for t in GROUPS["desk"]], []
    while len(out) < n:
        words, truth = message(rng)
        if desks[truth["desk"]] in names:
            out.append((words, names.index(desks[truth["desk"]])))
    return [w for w, _ in out], np.array([y for _, y in out])


@app.function(hide_code=True)
def desk_widget(mode, nets, **more):
    keys = {"compare": ["shared"], "inside": ["shared"], "order": ["shared", "running", "seeing"]}[mode]
    known = [n for n in TOPICS if n not in UNSEEN]
    texts = [more["message"], *(text.split() for _, text, _ in more["presets"])]
    assert all(w in ID for text in texts for w in text), "a word the model doesn't know"
    return mo.ui.anywidget(
        Desk(
            mode=mode,
            words=list(ID),
            nets=[nets["words"], *(nets[k] for k in keys)],
            topics=TOPICS,
            filler=FILLER,
            known=known,
            **more,
        )
    )


@app.class_definition(hide_code=True)
class Desk(anywidget.AnyWidget):
    """Write a message, build a menu, and see the model's probabilities. Three views of the same model."""

    _esm = (
        BASE
        + NET
        + r"""
    function render({ model, el }) {
      const box = (cls, ...kids) => { const d = document.createElement("div"); d.className = cls; d.append(...kids); return d; };
      const mode = model.get("mode"), ids = Object.fromEntries(model.get("words").map((w, i) => [w, i])), topics = model.get("topics"), classic = model.get("classic");
      const nets = model.get("nets").map(unpack), shared = net => ({ ...nets[0], ...net });
      const NET = { "11": shared(nets[1]), "01": nets[2] && shared(nets[2]), "00": nets[3] && shared(nets[3]) }; NET["10"] = NET["11"];
      let message = model.get("message").slice(), menu = model.get("menu").map(t => topics[t][0].slice()), same = 1, blind = 1, look = 0, step = 4, drag = null;
      const root = box("bd dk"), say = box("say"), names = () => menu.map(o => o.join(" "));
      const chooser = (text, groups, act) => { const s = document.createElement("select"); s.setAttribute("aria-label", text); const o = document.createElement("option"); o.textContent = text; o.value = ""; s.append(o);
        groups.forEach(([g, list]) => { const og = document.createElement("optgroup"); og.label = g; list.forEach(w => { const c = document.createElement("option"); c.value = c.textContent = w; og.append(c); }); s.append(og); });
        s.addEventListener("change", () => { if (s.value) act(s.value); s.value = ""; }); return s; };
      const words = chooser("+ word", [["filler", model.get("filler")], ...Object.entries(topics).map(([n, t]) => [n, t[1]])], w => { if (message.length < 12) message.push(w); draw(); });
      const known = model.get("known"), all = Object.keys(topics), LIMIT = mode === "order" ? 4 : 6;
      const adder = chooser("+ option", [["on training menus", all.filter(t => known.includes(t))], ["never on a training menu", all.filter(t => !known.includes(t))]], t => { if (menu.length < LIMIT) menu.push(topics[t][0].slice()); draw(); });
      const chips = box("chips"), rows = box("rows"), side = box("rows"), tokens = box("tokens"), bar = box("bar");
      const setup = (t, m, o) => button(t, () => { message = m.split(" "); menu = o.map(n => topics[n][0].slice()); draw(); });
      model.get("presets").forEach(([t, m, o]) => bar.append(setup(t, m, o)));
      root.append(bar, box("lab", "Message"), box("line", chips, words));
      const pct = p => p > .995 ? ">99%" : p < .005 ? "<1%" : Math.round(100 * p) + "%";
      const meter = (p, color, lo, hi) => { const m = box("meter"), f = box("fill"); f.style.cssText = `width:${100 * p}%;background:${color}`; m.append(f);
        if (hi !== undefined) { const r = box("range"); r.style.cssText = `left:${100 * lo}%;width:${100 * (hi - lo)}%`; m.append(r); } return m; };
      const run = o => think(NET["" + same + blind], ids, layOut(message, o, !!same), !!blind);
      const ofClassic = () => soft(classic.names.map((_, j) => classic.bias[j] + message.reduce((s, w) => s + (classic.rows[w] ? classic.rows[w][j] : 0), 0)));
      const orders = n => { const out = [], go = (a, r) => r.length ? r.forEach((x, i) => go([...a, x], r.filter((_, k) => k !== i))) : out.push(a); go([], [...Array(n).keys()]); return out; };
      const move = (i, k) => { k = clamp(k, 0, menu.length - 1); if (k !== i) { const [o] = menu.splice(i, 1); menu.splice(k, 0, o); } return k; };
      const optionRows = (p, spread) => menu.map((o, i) => {
        const r = box("row"), g = document.createElement("span"); g.className = "grip"; g.textContent = "⠿"; g.tabIndex = 0; g.setAttribute("role", "button"); g.setAttribute("aria-label", "move " + o[0]);
        g.addEventListener("pointerdown", e => { e.preventDefault(); drag = i; draw(); });
        g.addEventListener("keydown", e => { const d = { ArrowUp: -1, ArrowDown: 1 }[e.key]; if (d) { e.preventDefault(); const k = move(i, i + d); draw(); rows.querySelectorAll(".grip")[k].focus(); } });
        const n = document.createElement("span"); n.className = "name"; n.textContent = o.join(" "); if (drag === i) r.classList.add("held");
        const x = button("×", () => { if (menu.length > 1) menu.splice(i, 1); draw(); }); x.setAttribute("aria-label", "remove " + o[0]); x.disabled = menu.length < 2;
        const v = document.createElement("b"); v.textContent = pct(p[i]); r.append(g, n, meter(p[i], C.menu, ...(spread ? spread[i] : [])), v, x); return r; });
      const onMove = e => { if (drag === null) return; const list = [...rows.children]; if (!list.length) return; const at = list.findIndex(r => e.clientY < r.getBoundingClientRect().bottom); const k = move(drag, at < 0 ? list.length - 1 : at); if (k !== drag) { drag = k; draw(); } };
      const onUp = () => { if (drag !== null) { drag = null; draw(); } };
      window.addEventListener("pointermove", onMove); window.addEventListener("pointerup", onUp);
      if (mode === "compare") root.append(box("two", box("col", box("lab", "Classic classifier: one fixed row per desk"), side), box("col", box("lab", "Decision model: reads the menu"), rows, adder)), say);
      if (mode === "order") {
        const sw = (t, on, act) => { const b = button(t, () => { act(); draw(); }); b._on = on; return b; };
        const s = [sw("Running positions", () => !same, () => { same = 0; }), sw("Shared positions", () => same, () => { same = 1; })], b = [sw("Options see each other", () => !blind, () => { blind = 0; }), sw("Blinders on", () => blind, () => { blind = 1; })];
        const twin = button("Add a copy of the first option", () => { if (menu.length < LIMIT) menu.push(menu[0].slice()); draw(); });
        same = 0; blind = 0; root.append(box("bar", ...s, box("gap"), ...b), tokens, box("lab", "Menu: drag the dots to reorder"), rows, box("bar", adder, twin), say); root._sync = () => { [...s, ...b].forEach(q => q.setAttribute("aria-pressed", !!q._on())); twin.disabled = menu.length >= LIMIT; };
      }
      if (mode === "inside") {
        const names = ["1. Lay out", "2. Read", "3. Score", "4. Softmax"], bs = names.map((t, i) => button(t, () => { step = i + 1; draw(); })); step = 2;
        root.append(box("bar", ...bs), tokens, box("line", adder), rows, say); root._sync = () => bs.forEach((b, i) => b.setAttribute("aria-pressed", step === i + 1));
      }
      const drawTokens = (weights, z) => {
        const t = layOut(message, menu, !!same); let m = -1;
        tokens.replaceChildren(...t.map((k, i) => {
          const isMark = k.w === "<mark>"; if (isMark) m++; const j = m;
          const d = box("tok" + (isMark ? " mark" : "") + (k.block ? " opt" : " msg")), w = document.createElement("span"), p = document.createElement("small"); w.textContent = isMark ? "◆" : k.w === "<sep>" ? "|" : k.w; p.textContent = z && isMark ? z[j].toFixed(1) : k.pos; if (z && isMark) p.className = "z"; d.append(w, p);
          if (weights) { const a = weights[i]; d.style.background = `color-mix(in srgb, ${k.block ? C.menu : C.msg} ${Math.round(100 * Math.min(1, a * 1.8))}%, transparent)`; d.title = Math.round(100 * a) + "% of this marker's attention"; }
          if (isMark && mode === "inside") { d.setAttribute("aria-label", "marker of " + menu[j][0]); if (j === look) d.classList.add("on"); press(d, () => { look = j; step = 2; draw(); }); }
          return d; }));
      };
      const draw = () => {
        chips.replaceChildren(...message.map((w, i) => { const c = button(w + " ×", () => { message.splice(i, 1); draw(); }); c.className = "chip"; c.setAttribute("aria-label", "remove " + w); return c; }));
        look = Math.min(look, menu.length - 1); const out = run(menu), p = soft(out.z), best = p.indexOf(Math.max(...p));
        words.disabled = message.length >= 12; adder.disabled = menu.length >= LIMIT; if (root._sync) root._sync();
        if (mode === "compare") {
          const q = ofClassic(), cb = q.indexOf(Math.max(...q)); rows.replaceChildren(...optionRows(p));
          side.replaceChildren(...classic.names.map((n, i) => { const r = box("row"), t = document.createElement("span"), v = document.createElement("b"); t.className = "name"; t.textContent = n; v.textContent = pct(q[i]); r.append(t, meter(q[i], C.classic), v); return r; }));
          const missing = menu.map(o => o[0]).filter(n => !classic.names.includes(n));
          say.innerHTML = missing.length ? `The classic classifier has <b>no row</b> for ${missing.join(", ")}, so it can never answer that. It still shares out 100% among its own desks, and says ${classic.names[cb]}. The decision model says <b>${menu[best][0]}</b>.` : "Both know these desks. Now add an option from “never on a training menu”, or remove one.";
        }
        if (mode === "order") {
          drawTokens(null, null); const lo = menu.map(() => 1), hi = menu.map(() => 0), wins = new Set();
          for (const a of orders(menu.length)) { const r = soft(run(a.map(i => menu[i])).z); a.forEach((i, k) => { lo[i] = Math.min(lo[i], r[k]); hi[i] = Math.max(hi[i], r[k]); }); wins.add(menu[a[r.indexOf(Math.max(...r))]].join(" ")); }
          rows.replaceChildren(...optionRows(p, menu.map((_, i) => [lo[i], hi[i]]))); const gap = Math.max(...menu.map((_, i) => hi[i] - lo[i])), flat = Math.max(...p) - Math.min(...p) < 1e-4 && menu.length > 1;
          say.innerHTML = `The line on each bar spans <b>every possible order</b> of this menu. ` + (flat ? "<b>All options tie, always.</b> The markers are identical, sit on the same position and see the same tokens, so nothing tells them which option is theirs." : gap < 1e-4 ? "<b>No order changes anything.</b>" : `Reordering alone moves a probability by up to <b>${Math.round(100 * gap)} points</b>` + (wins.size > 1 ? `, and the winner changes: ${[...wins].join(", or ")}.` : "."));
        }
        if (mode === "inside") {
          const sees = out.looks[1], t = layOut(message, menu, true), at = t.map((k, i) => k.w === "<mark>" ? i : -1).filter(i => i >= 0)[look], w = sees[at];
          drawTokens(step === 2 ? w : null, step >= 3 ? out.z : null); rows.replaceChildren(...(step === 4 ? optionRows(p) : []));
          const top = t.map((k, i) => [k.w, w[i], k.block]).filter(k => !k[0].startsWith("<")).sort((a, b) => b[1] - a[1]).slice(0, 2).map(k => k[0]);
          say.innerHTML = ["", "Menu first, message last, in <b>one row of tokens</b>. Every option starts with a marker ◆. The small numbers are positions.", `Click a marker. The marker of <b>${menu[look][0]}</b> ends up looking hardest at <b>${top.join("</b> and <b>")}</b> (second layer, average of its two heads).`, "One small scorer, <b>the same for every option</b>, turns what each marker has gathered into one number.", `Softmax turns the numbers into shares of 100%. The answer is <b>${menu[best][0]}</b>, and nothing outside the menu is possible.`][step];
        }
      };
      el.append(root); draw();
      return () => { window.removeEventListener("pointermove", onMove); window.removeEventListener("pointerup", onUp); };
    }
    export default { render };
    """
    )
    _css = (
        BASE_CSS
        + """
    .dk .lab { font-weight: 650; margin: 8px 0 4px; }
    .dk .line, .dk .chips, .dk .tokens { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
    .dk .chip { border-color: #257de0; padding: 2px 8px; }
    .dk select { font: inherit; color: inherit; background: light-dark(#fff, #181c1a); border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 6px; }
    .dk .two { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 8px 28px; max-width: 760px; }
    .dk .rows { max-width: 620px; margin: 4px 0; }
    .dk .row { display: flex; align-items: center; gap: 8px; padding: 3px 0; }
    .dk .row.held { background: #8b5cf622; border-radius: 6px; }
    .dk .grip { cursor: grab; touch-action: none; padding: 0 5px; color: #8a8f98; user-select: none; }
    .dk .name { width: 150px; flex: none; font-size: 13px; }
    .dk .two .name { width: 112px; }
    .dk .row b { width: 42px; text-align: right; font-variant-numeric: tabular-nums; }
    .dk .row button { border: none; padding: 0 5px; }
    .dk .meter { position: relative; flex: 1; height: 14px; background: #8a8f9826; border-radius: 4px; }
    .dk .fill { height: 100%; border-radius: 4px; }
    .dk .range { position: absolute; top: 5px; height: 4px; min-width: 2px; background: light-dark(#1f2328, #f2f2f2); border-radius: 2px; }
    .dk .gap { width: 14px; }
    .dk .tokens { margin: 8px 0; }
    .dk .tok { display: flex; flex-direction: column; align-items: center; border: 1px solid #257de088; border-radius: 6px; padding: 2px 7px; font-size: 13px; }
    .dk .tok.opt { border-color: #8b5cf688; }
    .dk .tok.mark { color: #8b5cf6; margin-left: 6px; }
    .dk .tok.on { outline: 2px solid #8b5cf6; }
    .dk .tok small { font-size: 11px; opacity: .75; color: light-dark(#1f2328, #e6e6e6); }
    .dk .tok small.z { font-size: 13px; font-weight: 700; opacity: 1; }
    """
    )
    mode = traitlets.Unicode("compare").tag(sync=True)
    words = traitlets.List().tag(sync=True)
    nets = traitlets.List().tag(sync=True)
    topics = traitlets.Dict().tag(sync=True)
    filler = traitlets.List().tag(sync=True)
    known = traitlets.List().tag(sync=True)
    classic = traitlets.Dict().tag(sync=True)
    presets = traitlets.List().tag(sync=True)
    message = traitlets.List().tag(sync=True)
    menu = traitlets.List().tag(sync=True)


@app.class_definition(hide_code=True)
class Honest(anywidget.AnyWidget):
    """Pick how a forecaster is paid, then find the report that earns the most."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd"; const bar = document.createElement("div"); bar.className = "bar";
      const svg = make("svg", { viewBox: "0 0 620 290", class: "hn" }), say = document.createElement("div"); say.className = "say"; root.append(bar, svg, say); el.append(root);
      const RULES = { "1 point if your favourite wins": [q => q > .5 ? 1 : 0, 0, 1], "Pay the probability you gave": [q => q, 0, 1], "Pay its logarithm": [q => Math.log(q), -2.2, 0] };
      let rule = "Pay its logarithm", p = .7, q = .9; const X = v => 50 + 520 * v, value = v => { const f = RULES[rule][0]; return p * f(v) + (1 - p) * f(1 - v); };
      const bs = Object.keys(RULES).map(r => { const b = button(r, () => { rule = r; draw(); }); bar.append(b); return [r, b]; });
      const back = make("g"), truth = make("circle", { cy: 250, r: 9, fill: C.good, class: "handle", tabindex: 0, "aria-label": "true chance" }), report = make("circle", { r: 9, fill: C.menu, class: "handle", tabindex: 0, "aria-label": "reported probability" }); svg.append(back, truth, report);
      const inside = v => clamp(Math.round(v * 100) / 100, .01, .99);
      follow(svg, truth, x => { p = inside((x - 50) / 520); draw(); }); follow(svg, report, x => { q = inside((x - 50) / 520); draw(); });
      arrows(truth, d => { p = inside(p + d * .01); draw(); }); arrows(report, d => { q = inside(q + d * .01); draw(); });
      const draw = () => {
        bs.forEach(([r, b]) => b.setAttribute("aria-pressed", r === rule)); const [, lo, hi] = RULES[rule], Y = v => 215 - 185 * (clamp(v, lo, hi) - lo) / (hi - lo), pts = []; let best = .01;
        for (let v = .01; v < .995; v += .005) { if (value(v) >= lo) pts.push([X(v), Y(value(v))]); if (value(v) > value(best) + 1e-9) best = v; }
        const out = [make("line", { x1: X(0), x2: X(1), y1: 250, y2: 250, class: "axis" }), make("polyline", { points: path(pts), fill: "none", stroke: C.menu, "stroke-width": 2.5 }), make("line", { x1: X(p), x2: X(p), y1: 20, y2: 250, stroke: C.good, "stroke-dasharray": "4 4" }),
          make("text", { x: X(p), y: 276, "text-anchor": "middle" }, `true chance ${Math.round(100 * p)}%`), make("text", { x: X(0), y: 14 }, "average pay"), make("text", { x: X(1), y: 236, "text-anchor": "end" }, "reported probability →")];
        [0, 1].forEach(v => out.push(make("text", { x: X(v), y: 276, "text-anchor": "middle", "fill-opacity": Math.abs(v - p) < .15 ? 0 : 1 }, v ? "100%" : "0%")));
        back.replaceChildren(...out); truth.setAttribute("cx", X(p)); report.setAttribute("cx", X(q)); report.setAttribute("cy", Y(value(q)));
        const flat = rule.startsWith("1 "), top = flat ? "any number on the right side of 50% pays the same, so there is no reason to say how sure you are" : rule.startsWith("Pay the") ? (Math.abs(p - .5) < .005 ? "every report pays the same" : `the best report is ${p > .5 ? "100%" : "0%"}: exaggerating pays`) : `the best report is <b>${Math.round(100 * p)}%, the truth</b>`;
        say.innerHTML = `You report ${Math.round(100 * q)}% and earn ${value(q).toFixed(2)} on average. With this rule, ${top}.`;
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height))


@app.function(hide_code=True)
def run_reader_code(source, name, calls, limit=20000):
    """Run the reader's function on each set of arguments; stops endless loops."""
    scope, steps = {"np": np}, 0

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


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # System 1 decision models

    Software often needs a choice, not an essay: which desk, how urgent, yes or no.
    A **System 1 decision model** reads a situation and a **menu**, and gives every option an honest probability in one pass.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Softmax<br/>needs scores"] -->|"so read the<br/>options too"| B["2. One pass,<br/>one marker<br/>per option"]
        B -->|"but text<br/>has an order"| C["3. A menu<br/>has no order"]
        C -->|"fair scores,<br/>but are they true?"| D["4. Honest<br/>numbers"]
        D -->|"put it<br/>together"| E["5. Build it,<br/>race it"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **The name.** Psychologists call fast, automatic judgement *System 1* and slow, step-by-step reasoning *System 2*. A chatbot that thinks aloud is System 2;
    here the model never writes a word. The company TypeSafe popularised the term with its model Jev but hasn't published Jev's insides,
    so this lesson follows an open model, **Laya**, whose code anyone can read.

    **The example.** An invented support desk sorts messages. A small model, trained for this page, runs live in it.
    """)
    return


@app.cell(hide_code=True)
def _():
    sharp = mo.ui.slider(0, 4, 0.1, value=1.0, label="score of “delivery”", show_value=True)
    return (sharp,)


@app.cell(hide_code=True)
def _(sharp):
    _p = softmax(np.array([sharp.value, 1.0, 0.0]))
    _bars = "".join(
        f'<div style="display:flex;gap:8px;align-items:center;font:14px system-ui"><span style="width:70px">{n}</span>'
        f'<div style="width:{220 * p:.0f}px;height:14px;background:{VIOLET};border-radius:4px"></div>{p:.0%}</div>'
        for n, p in zip(("delivery", "refund", "login"), _p, strict=True)
    )
    mo.accordion(
        {
            "Optional refresher: softmax, from scores to probabilities": mo.vstack(
                [
                    mo.md(r"""
                    Scores can be any numbers. **Softmax** raises $e \approx 2.718$ to each and divides by the total: $p_j = e^{z_j} / \sum_k e^{z_k}$.
                    All shares are above 0 and add up to 1. Below, “refund” scores 1 and “login” 0.
                    """),
                    sharp,
                    mo.Html(_bars),
                ]
            ),
            "Optional refresher: words as lists of numbers": mo.md(r"""
            A network stores each word as a list of numbers, a **vector** (32 of them here). Training on plain text moves words that appear together close to each other,
            so *courier* lands near *parcel*. Multiplying two vectors entry by entry and adding up gives a large number when they point the same way.
            """),
            "Optional refresher: attention": mo.md(r"""
            In an **attention** layer every word looks at the other words, gives each a weight, and mixes their vectors by those weights. The weights add up to 100%.

            | *courier* looks at | hello | parcel | bank |
            | --- | --- | --- | --- |
            | weight | 10% | 80% | 10% |

            After a layer or two, a word's vector also describes its surroundings.
            """),
            "Optional refresher: the logarithm": mo.md(r"""
            $\ln p$ asks: $e$ to which power gives $p$? For probabilities it is 0 at $p = 1$ and falls without end towards $p = 0$: $\ln 0.5 \approx -0.69$, $\ln 0.01 \approx -4.6$.
            Its slope at $p$ is $1/p$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    # The trained models: every line is a table's name, shape, scale and whole numbers from -127 to 127.
    NETS = {
        "words": """
word.weight|183x32|1.61187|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
""",
        "shared": """
place.weight|40x32|2.18772|ATQGNgE4/T0AN/oxBToHOf0z/DcDMAUuAC0BNQQw/z1GPQ1B/ScwOvZSGDsHWOg9FioJLfhB2zoKQgEi9D4GEkSraPdkLzFHMkkGPABAFDPwQQBJChoLG/AZ/iUHIfNeGIFmvncCPzZFQRRBBzcaMfNH+T8SFRge6xYAIQ4f8m7dzhTCRuM1+FI0ITggJSElEzQPIgAe/ScEMAMtCSoKNeQp0uz51hvXLOY/ATEKIhsoKyQsGjkUNRA9EjkIOAcn8yjS9PDZFM4w5Tj8NAojGikvIy8cNxc4EDsQMgg3BiYMIdgK4NwKyC7VPPQyCC4eJyklMh03FS8ROBc2CTkGLQ0M6xfU7fvHJM827Tj5LxIwIyQsGTgaNhg4GTwHOwYw/gH+F9T+5tAQxjTmPO80DC8ZJigdNhU2GjcXPQY9Ci3mCAgE5RDe4QDALeA+4zYIMxUpGRc2EzoaNAxABzsMLdUdDvb1HdTq9sEk2T3aNwQ1GS0VHDMYORg0D0AENwsq1CsH5Q0c1vfzwiDYQNY4AjsTMQoaLh45GjQMRv41EijgMPHXIhrU++/DI9RC1DwEORQ6FBUvIjsUMhJC/jMNKDYH0OY2/+wyzPH2yyHVNPA1CS8bJiYeLRcxEjMNNQo1I9fMDi3iAjbKAurOGdAx6TYEMRcoJCAsGTATMw40CzXwzOMuFs8YMM0S39UQzC7jNv4zFCoiIioaLxQyDzQLNczxCjX5yioi1SHW3gbKKt02+TQQLB8kKRwvFTIQNAw11yQrIN3WNA7iLc/p/col2DX0NQwuHSUnHS4WMREzDTUINjb6zO829/E0y/Xzyx/UM+42CC8aJyYfLRgxEjMONDEWI9fMDS3iAjbKAurOGdAx6TYEMRcoJCAsGTATMw40LeL+ytsnHdITM8wO4tMSzS/lNgAyFSoiISsaMBQyDzQAytra9jUIyiIq0Rra2QvLLOA2/DMSKyAjKhsvFTIQNNLjyv4TM/HMLR7YJdTgBMoo3Db4NA8tHyQoHC4WMhA0zxfXJCsg3dY0DuItz+n9yiXYNfQ1DC4dJScdLhYxETP5Nvo2NgTP6Db97TPM8vbLINU08DUJLxsnJh4tFzESMykjISsw58r+M+36Nsr7780c0jLsNgYwGSglHywYMBIzNPA1CRvRzhUq3gY2ygXozxfPMeg2AzEXKSQgKxkwEzMPzC3i/srbJx3SEzPMDuLTEs0v5TYAMhUqIiErGjAUMtzXDcvh0+4zDsweLc8X3NcNyy3hNv0zEishIiobLxQyygjm0c7qBTb9yigl1CDX3QjKKt42+jQQLCAjKRwvFTLqMszvyggaL+zOLxraJ9PiAsoo2zX3NA4tHiQoHC4WMh4tzxfXJCsg3dY0DuItz+n9yiXYNfQ1DC4dJScdLhYxNv/sMvA0NQzS4zYC6jLM7/fKItU08TUKLxsmJh4tFzEd0hMzDjQ19cvzNfXzNcv28swe0zPuNgcwGicmHy0YMenPMRgoJCzgygQx6f02yv7tzRvRMus2BTAYKCUgLBgwyvk08DUJG9HOFSreBjbKBejPF88x6DYDMRcpJCArGTDdKRvRMuwGytcjIdUQNMsM49ITzS/mNgEyFSojISsaMBA09Msg1O/N5C4WzhkwzRPf1RDMLuM2/jMUKiIiKhovNA7T4QPK3NjzNQrLISvQGdvZDMss4Db8MxIrISMqGy8=
layers.0.norm1.weight|32|1.04306|YFVhZ2pyc3V6Z3N1anB3Z2hsbl5xfV1df3dza3N8ZWM=
layers.0.norm1.bias|32|0.140264|JCE+7GMGTAoEHwspFcEY3xi9GrZE01eoYa9ngRXKVMY=
layers.0.norm2.weight|32|0.985977|Z25qandiamp9Zm5qX3FzZW1/ZmtzeFRjfXx3dmZucW8=
layers.0.norm2.bias|32|0.116679|GBLs+zza0BZvhQvlbvI3FgjyRgv7E0/ugakwyw/xGtc=
layers.0.qkv.weight|96x32|0.481009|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
layers.0.qkv.bias|96|0.40395|/sVALn8j3XAaus7v8sABEtepMxIXQ8PxGdGvrybo0DDWGg/62gEfG+Ib+ygZ8+cLAQXMK+IcHiMf6PPxKycq8v3v/9nv4CIU/xQo6fMTCxb43vwcB/Qe79nS1OUSz8/s
layers.0.out.weight|32x32|0.440525|9xvVLyDoDzUsE8Y3LNcBDi3VJdoZMMAbICTZ9atS2AUE8B/WzC5j6NcCMuMay93NJUCht8/tw+DU/to1ED5T+THxBBQq8xzJH/dOSeDLEV4FFgVFArfntLNA4hRB9FcOJdLC7OXu9TEPBw75CDwbB6U0Du3DPNrh4Mbl/utgDzEDJDEW2ThD3kX00M7f3a9J3uEEAdUMAxMtrUX95jcR+9nxBDsq984DFuwAI/PgXCASysfsyOzmJy4QWQ0zxhoT8vPP4Cv2yuA/MhGt0hrfIB7x4c74Fcb1wboo4+zxFNYSH+wAONVAoyo99g7zCy3HAQwu8EPkIjIh8bLy2v4S9/kD6jMX+AA4Ejos9+X6Bc3LINpG5DkIPfElyyHsyf/RAwreNM0qRcbd8CnyC8skB//G9Bq16we5LkkHMNPVuUQLMsYKGD0AHqQb7vE2CecNVaogPPLi1SXiHM79LhMPL7Qt0fjmJS/j59DyOMLV+/kX7SLW7+z7JgTeDgP9CtsEGxwFpDLvAORKH1YE8/8rLP7RyP0H9EUPOAby4TxM0DIrIyAPL9csAsWx48LmHfG13C7s4KTa4tyfHdCT5a+gDfPzFysjxfNL/uwEJt3K4PavLCXZFAZOIt7/5ivm+zQCJUxSuS397j0HS+m+DMoJ1ERcADHGDEFIFfv5BhPjB0EymP4I/LPt9Cgw0QnpzAHt/rVh5xEpHf/6VO7w7/2/68knFvv5Bu83BAvsSeIfM/BC6+YC3Qzq+gDJIAHbAyEP3Bne1+dUyywlDxFDwSfQ2xXoAAnZCR4i6waoB/MAEBkf09LXEwzFJkDB6xV/BuIN0UcKNfQZI+PoUtoYwQEeKeP+68H6/RT2Nu9XOv/w7touRRT91xYJz/5bSDb6zwP3BkjtsOjZ/djTuuEy/e0H/ytCKBL8zewuS/ZB0/fs1O8T7CrzxPvKCzM+Ix8/KB4s8PP92cZXK8NGC9HEMquq7gnrwjDrOBbiMk7uLkAV/ecc5SpNz7AO+eidxPLhydcdMeNDEvfg97/dygfougXHABv1Hf5PHdkROU4ZAsj6QQ/a9MnX1twNAcka09A81kNQBhUawjPcLdPg4v321+AJMT7e1VYEC/kV/gTl9K5JIv8sHu3s8MEhIF/35Byg7Dk29C0R/iSx9B0r+xU4JCfI8c8w9hg42sTuHhYiCw/xAeAH+UT0B8zcufAcCb343AoE1RvlQrK8IkbP1RgJ+80T8w492SQN6sE7sQMwvdoMOQT7BzLAFDLivArysTcq7PcAQwr7Lf0S9O7fHuMcThmi1SfvzNMJEBPq8SD6EQQG9csCsizDGLJqMgkmBx4ZDUyrDg/0ALoM5ikABh5RGCfcRg==
layers.0.out.bias|32|0.194144|7EBYvtFFvPJ/sSj0TE1MDl45dD4VEw+ZWBo4U1HP24M=
layers.0.up.weight|64x32|0.458127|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
layers.0.up.bias|64|0.45009|9ufALfLjCQf62iDv4AbF5QsCGhIH2BjOxg0SEQDc/eG7rcfexdns9NLWgePU6wwABRzu/wUI/NLtzuDvGhzMsA==
layers.0.down.weight|32x64|0.458558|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
layers.0.down.bias|32|0.164751|NrDVIsU6N/W7vhmafyUHFr0eMwwrrNHC97NV+M7GDuw=
layers.1.norm1.weight|32|1.16509|VWZsX3FyeXhybH93dHF4eXJyd2tsf1xneX58c3V3Y2U=
layers.1.norm1.bias|32|0.174322|RMVVPBsjFDTzL9EXCjnz0Nvs+uclzeri6fJ/uSHMIQ0=
layers.1.norm2.weight|32|1.03443|emxMdGVYW3d0fFRmU2VZZVx4aW5vY2xyXWZ6f2ZWe2g=
layers.1.norm2.bias|32|0.113526|I4H7RPoj+vA+0BAG+ejc6u2jBD0c4RGfAB7a+M0DWyc=
layers.1.qkv.weight|96x32|0.598505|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
layers.1.qkv.bias|96|0.194209|4amZ7dckGfB/kCL8IP9CNrw34GNjt0vfKETLU0pozik6tjXimhofp+m3WqMZ9M/L2XHpGAFCVMf9oqKZ4EvdodWaFVLqM0IK1ug77btOSi6O8f1CI82Y4/SXOSsrOq0z
layers.1.out.weight|32x32|0.445614|1BED/ykSAdwvq7D1KwY7+KICHgK10zjLsyr6Q+cBxqAb9NVN7R8PIMROIiXO5g64Zi7qNFkoM9wjxeTF6u/I8+wE0dH0MMUMArLU3hIo+8jqB7tQSa3GdMAa8CK1BjrD0fskuRid8T/IJAECITAULSHZFtcg7zFrAiH4RBb+JTL92SEt/vYs5hf1TNoJKUIu8/LSWBObsfAYHsknWRPHNj307eQV9gfTsvrAVSYN2RfeCdKiOyMVorfQ9wcbwtg/HPXTGUfhBfb2zuQj7h0U2xvUyeX80xLApvXLFypMIiAT4/v4nRQTOOoj90339B8C2NbKJAXbHdUxyKDhsT7oTANu87ffF2fo8Mwv9u4UKywMtNbdkQQXBhVo4fPg2C+8EO8qG80Q+R+x3vokKicWAOkeJjfk37zk70L0/lHt7xj8xkL5TyLrE1nKMmq94d3q7blK4QxAOSjvz/M4/F0YEfjl1Nn93UkMHNIAWkq5uygPA7bT/dgL0zf8DtnKQiPeussFYi/nu0H63h/9shcRNilBHRa/LOADdwBBVJ30BgUEKuItxuRL2gXfQMUoRtbiOuEU20PcQdUZ+3BAyd7m4tKjECQE/RzDPAX5sd3g0GbJ8EbdPdoFvyK9U6ocQyTaRzC+PCdqDOYMNuwYISUdKMc62A0xOvYUz6kyGRbI7cf/9t4HOc7qwhbhHb0N9fyuetItluYT7TqzpuYbOCXjzTzczszPDfkk+VD2wPcVEw3hPx3KfRsl6dsQHRsBG0IBA0rK7kr6LBRJHRTaOT7O0Tv5rQLV7dDY6A0O4todKKzZ7yMcNLEy6ebDHjYf19HrJDjN3fIrKQgf0M8dywzUBFzm4/YBROrOXdEIDxDr0Ucmz7XEF9TPQBrWLUk6poFz4R4d3Lsj/SHtOy8BCQ0KDcbs4wQP7upO1yYF98HN8nHhwLt6oM04yuXWzfgtqCXECBcV7SgC/f0RXfmeDBAR0B7eFez6ARcEOQssyAftsQXlz90PNAnTD7/lHpWlMEUcxw0o8y7/8yfoRg0x3TQWIs862l/1wb6sygcM2vDj/uwA/hgb8d3bC0I+xd9MNGwg7LLO6aTYLTMWvzv51tnMANZFGTTF2fIA4DC8ClzPvfpjDRcNzTmyFNgWNxLqKAMZKOXyFvBZzvrS2gfm1ecDK78M3Afm9y/7Dt4fRMraAAD3/DIHHDM0sav4FRzUENsMmg4o/QkvuDz/87rf1RPc4hL63zY03hQ3HbkVSTTK+PELuDfrDPL6DxMnRxL461ZOGlckwywM8is+JsHh8+I1+DIHJCr/JjXKL9cArRWk9Cio+9zZACDtNP0t/9sHrQJY4zAk1R7SyPQBmqz2VOkoGg==
layers.1.out.bias|32|0.265752|tEz29wPTDPZZHjeB6a1NKxsws+Xkzw8BAzigRfHjzDY=
layers.1.up.weight|64x32|0.316549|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
layers.1.up.bias|64|0.251578|CrXjFhjWvSQB7F/zubugRTSsye0h8fPeFguWyYEJBFGLwsMREtX4vgkCv53vJrvWpv/BGszPDMzh2NwExLDv2g==
layers.1.down.weight|32x64|0.294523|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
layers.1.down.bias|32|0.200672|9EfBC7/EyvE2Cyb57CEU+H8DJ0VO6PbEdEyaPuwgmiU=
norm.weight|32|1.34605|PFlbXmBlb3txSmJsaGNlbnJYf3B0WFF4bVM3b3J3dHc=
norm.bias|32|0.0527679|+erFHCXAsXyvCuigI806UrNAgcQ0GPOubxb9PGuqSUc=
score.weight|1x32|0.485976|/xgx3ts4Y45j+CJYxzPIsV3Uf2Gw6Qtipe8Cm5hltak=
score.bias|1|0.188831|gQ==
""",
        "running": """
place.weight|40x32|1.6306|7UMPSRFHC1EPWA9jCFMJTf1E9UPvQQxK9DnwSwA5+VsODDIlHh0bLiUMM04nbgx/AVfqU+5V4WLzS/FR70ztVT+1WBlBESs/OB0qTiBcHmb9T9dL8kMLTPw19kcMRAZsD55R3T73NyI/BEZBJVgicQpH41/2RvlV9UTzPv5JBlvoty7kIuEp/0b4OCgvUCdrA0vtWftFD0b8QPNGAkMIZtvZ/ejzzBrmS947EC9GLm0RP/FeEEkZOv48AD0MTAhoERjYBeLIDNBAwT0IOC88Uh87+FoYPihBADoBQRBHBGYcB98Y1OwIyirJRe5BHkFCJjEZUh9BHEcIPwBPBUwEUxn49SnZAvbMGcZK6kIRQSQoLCxIJUMZSxJCB1QFRQdBDOkCINoQ6NwQyT3aPP5GGi8pOjktRAxLEkUKTwBIB0Pu8hYT6iLY6/nVMdc48kEROCM2NydAD0MUSA9QA0cHPeADGPL5LNP87tch0zbnRgY4HTwvL0MWQxhDCkYIRg9A8h8S5AUo1RTk4hPMON5E/jwRPSspOR1BFz8ORg5LDkgWJPvhGRzhI9DsBMox1kXyQAlBJDI4IUQdQxJFD0gMRB8M6/MUCPEvzPj01C7TP+NMAEEfMzQlRSFIEEEJRBZKGfvx/Bj0BCnMC+PYJco820f9QhU3LyU8IEAbRw9CGkX58PUUCukUJdEb2t4YwzTNTP9IEj0qLTYhQiBCDT0UPugKABb96ycZ1RzQ2Qq6MspH8EkJRCgxMSVEJD4bPRw79BgKFPX1KAnULMXj/7YtvU30VQhFLjkvKkQqPyNAGTgJKQsM6AMu+OAxxO39tCe3TvJQCEIiNS4rRC8/Hj4aMg8fCPfvEi3u7DPE9vCuIbJJ61r/RRw7Lys+LDwcRBo6FAPy6/UgL+TvMMb17LMUrEzmYfNPGjQtKz8sNBRDHTD38tfo+Sgg1QYyv/zhsxGhSN5b8VIcMiooQy44FDsXKuUJ3PwLJxDQCDC8/ti6CKhR2nDqUB01JzBDMzQYQBol3SHTDygfB80RMMQG2LcHnEzgYOZIGzwdPkM6LCVEDSv4Ot8jLxb34hMe0yDTwAScS89p2kwPQCY+QTEuJz4aKhdE8ScsAPPtGRTiKtDNBpZIz2PVRw5DIzlBOzEiOSgpRv0iDCHkygYi8eIswuzoqjvLSeFMCUYSR0FGNSs/FzIguD3yDNjNHB7a+TG8AOm1JcIy5j8CUgFVOEcqLjQNOtnWGrvcyOJDGMklL7kU4MsTwTrfSwVRBTw0JjkgNw06uAvdwL3jBkj7tzYxxSrJ0Qq4OdJI+EUWOyovNyU/HEPjQ7vpuAsjQOW8QCPNNMPYA7c1zkj0RhM8KDE2Jj4dQyg9vh/JMDos0chGE9c8vuH8tzHKR/BHED4nMjUnPR5CSf/lQ+tGRxDC2UkC40O76vW4LcdG7EgNPyUzNCg9H0ImwhpEE0ZH8rnuR/HvR7jz7bopxEXoSApAIzQyKTwgQeG+QSA2MTvWtwVC4fxJt/3mvCTBQ+RIB0EhNjEqOyFBuPdG60gNJcG9HDjSCUi4BuC/H75B4EkEQh43MCs6IkDROCXBQ+UIuMkvLMYVRrkQ2cIavD/dSQFDHDguLDoiQBZF8Lkqxem72j4dvSFBvBnUxhW6PdlJ/kQaOS0tOSNARhPE1wS3z8rvRw24LDrAIs7LELk71kn7RRg6LC44JD8=
layers.0.norm1.weight|32|1.19123|R0g6SUVMZk9pVWtsdmp7XGF9UWNudnB4fXV6a399fEw=
layers.0.norm1.bias|32|0.349402|s10h3xm9RdspdFtV7rvO1zsD/9mwOo5/FwDF88QnuZ4=
layers.0.norm2.weight|32|1.17754|RVE+PlxYY2RfW29YYm9fcFViZX9yWW98Z112XGRvc2s=
layers.0.norm2.bias|32|0.166732|qELogXG2PaD9UuYf6P/czndDAhC265n50lhCTpYO99I=
layers.0.qkv.weight|96x32|0.917158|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
layers.0.qkv.bias|96|0.958898|geJLCWr1FFYtwgHruvjYt8e5+O/qH/XRJMLAJAPuBDTsDQz+9PsRDvMM+woI9/QCBAb6HOwOCR4C/APrFxcV6gD8CQH58gQyB/wP7ewI7RPr3PoFGwom69rp9BD61+z4
layers.0.out.weight|32x32|0.455078|4+2uME0E3StQLb9m+a4KRjbOOcsVHOozIizUqOo8zi0N/hT499kQ5crk4vge5uf1Ygrg1M3ouC9WJPDgCkZByfnt7DcVzffHCxsGZQWuGWs3LSNKzuTB2R9a19JQJQQoIRLWwPIM8fD1KOPlNjgCx64DANa9SErusNvE/K8u5X8bADsBAAAK9C7azNfyENUN6ggH19Av3AUj4Pf01g8s5sIC6Oz8FwEj7/EUSDDaPRM4issa5AFQBfxCJCsipeVD8BXHlgQFFhgTDjrWExkEAHG9Cc42Gu4rBbc7JPbCHrkPHBQPHgQZwTkl6t3tBgLP/gdC1VYHISYP3wfl7jQ0DCza1iU36NsERSn/QNrs9yTeHe0q9RIIDykt8Q7/2A72KyIRFegaDw/S0kL4FfkC9cvz9BfVFezJ8yXxFATu2SfuDOUBEwwMDtb6vuMmC+kZOd4HEt/OviAEJuQkEwc9/fMtCUHo2Cz42sEJOc/d+xk49Rfl0u/QLi//MBH8CQnoD0oA7PzhS8oJ7Tfg8SEaBvkNuvSZ+PtGHRPW9+VJ9ikd/ALf5/pa6sfaGQXrDTHoBSXsIu+0zd/7HOTPEwfj9NoBLggU0QzvAPII//X+A5+mO8P4zyo24aoA4zHi+hBFGjBAxRIf+hMENSWvBtrjuB9PAvz06QQL/88pLR/gHCMl4+sg29EZCg3byv7w9vEE1K8G+/IHEBoMEgEM/em85MITJv0YEdA3G/D8DcAW/ussG/Hg89XREfS+E9vY6Em9BCj67+Yi+DIpGSYf0xTpAPnEA/HmIk0pAQDACdj0DzXxw7nYAQnoDD0qHFgq9AMpxAgCUQvuQp62U7MTBOjEKQsc9QjlHx7bGvooEPXu/MUhJCvp8isP5AQvCQnT/igPChfwtBK5wUj4DPBSAL0oLw4yMBT/2boTMAEoCP/eycYA9O2pOuj44hs16jlv/iAu4hP569RBP/ADEsi9JPDKLxfv7hq8BD7YAfT9Ixkw6Qkc/RQq29T+B+/l6PHc7tAm88EeFCC/4dsj/P/2yOH2BfsQFBYHG8nzGw4P9+L/FxH0D++99t8XJ84fDbJKBkjpLP8a1CPlIgjmxuAA1oER/hTwww0I8xNC5v70COAUA/gm9PEd7OM0GA4P+RjlCiIOHDFaODjO1jUq2yDa6ziq25otvPwB+fr66wkQQLPm8Rcg+DXyKO3XxO4t180E6vb+0zvuDOnmLAbm1+bw3PULFzLnuTIy9rZX/gcZ98/uBzMLDjv3DvzkwRgJ9Qk+5uLKECr8C+0HAN3JGfPzJzH8oBMS4u/WKBcZ9hUDQcoMCw4HzBr02wcq6gU28jciES4BB/wKDRfrCujpBAD0NyHjSA==
layers.0.out.bias|32|0.324799|iP3MyfZpTccc4SIj5CkJZGdOWjLYEr/zGGkaf+wF16g=
layers.0.up.weight|64x32|0.49213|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
layers.0.up.bias|64|0.43524|7NTlEersAwD9zBDq7AWD4T0V8Q7i1+Dh23L+AALHAaDh4LvwzNHVLScOodHt0xxTCg7ZHBm+FszvgejEDCDBxA==
layers.0.down.weight|32x64|0.679357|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
layers.0.down.bias|32|0.552787|5pWnVJN/Jvby2vHH5e0YQs7oUjX/uS0n4ebyNgLz7f8=
layers.1.norm1.weight|32|1.18331|R0BGYExhVGtrUmRdYmdfbVpkf1lwZWxnYGdkVFZ1Ykw=
layers.1.norm1.bias|32|0.290592|PkUX+C+p5PRJCffxF+eB7dsV6urkRv7eE9c27ib+4eA=
layers.1.norm2.weight|32|1.27938|VEpWRllYV01NU212U1VqbnBeaWRRVE1xXVVjX2t/WWU=
layers.1.norm2.bias|32|0.205132|/S49Jekr0EGBxqUNQSrMrhbdQxlX29nksu8Q7ebYNFo=
layers.1.qkv.weight|96x32|0.546447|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
layers.1.qkv.bias|96|0.272599|9LW3sd6bkgxExmk44QVPfw0oGERX0hOtXFYHYfpLvRQ6yyLTvRcCxvbSRM0UBeLQ7kPiGggsMsb8w7i32zTwvKTO/Owiw22tHKEeFxX49gz1qs8AZJyTFMPIMiE4ROxO
layers.1.out.weight|32x32|0.50072|6zzPJhX2Oyff2/gZPgjz6svjNQuuSD3cART8APbL3fb+AvMG/CYNJ8wqF0n6+uHgMhPqJOFlBu717wvduNrU8ekS1M/r9xUE/uMG9R8IA90Ez9sIKAasLcX15e3g7ib47+Mh9AD3xhb5Mv3w8yMXKAPzGQAjxiUfEQEJRRECBw8f0iAj4wwf/hzy8/jcIkQr7wHnSfDbBtMNI/ooMxT1DhL32fIq7B3a4AL8Ijf73+4h8NrMUubQ5bvXtef0zAEo6w3ACCr/EekK5AcL+Pzr8TS85KxJ4r0EvN60DxQGUUgC/wcD4PoWJgP88CnzBf/r8wDyLc30QNkv6P4V4CvSDfUT5NvOFDf16vMn5u8EGB4Uve7UGO/RMPUi8f3n2Ub2MOVHHNkb7wLtAMH88jMuKfkhEioF5+v4DxwYFQkq+uskgW9o+Ceq5ysbke6dB1tSEgIe7DXsIRgJ4StGBmXs3r0bpaksq1j2BeRQMGG5lew+/d+yQtm1//Tf9svZ6D0G6/oWJBnXBC/i2Sj6FAofCg80BSTGEifkHA4mE+8K4tXuL9gC8t4yH+3eR/8wAcTd+/IL+NsfJesE2Eb5zc3bAPOwIzEACszdIQLNyc4ACEHhFRL5Jb8q0wjyOQQYVxPPOeMBMiBM9tkf/b0OAQ8iJs1F8EHjBjgDBOVJITIQzsP5J9PzHtMq9xTxL+8w5cvWQc0Ftw4c1y7L0uIFAA0WBiveEOvtIfUOFRrY2fMKFhLaPg8WE/NI2BslMTEQQAjo6Ty7vyrpOw8VFkfnOhe02j/kz9Ub+p/0zerX3OfZSv/fAfcQIcAw7/jkMC0349XqHQPfwxIe8Rv/3Mz/2eL4K0jg8+b6JPgCA9//Gw/+/hEB8+ALyhskAPPmNAAc1L4VzwwS8dULIQr6HCPpAhQbBfHG/uf3DNcu0gb7zc7S40fk/+Exze4W4vTr5AoZ6Qb9B+/YvkP1uujsGsbn/AUiEvP4AdYY4SfiKwck9ir0vxIV3NfRYeuXDMLV98rgETQt/fUyIgYd5B0FJt8TwiIvMtI29FHbzC7JJSM7Dvsj5t/eH/4i9NcG4yYM4PAo7h4U4h7i4vq4NRhA3B0r+gvc7OY53Pvq1jEV/eQrIkDcsu0tvwDn2EHDNs319cjl5BMVBtMQDAkyxuHx7eX06/wlFtQc5Rvg1TzyCfYaSe0p89ok/B8dGEDy4tnt1RXRBQcJtzghDsgMJhElA/vy5TLJ0ecvxPIy2hYTAd5SGjnc6ewZzRKzUQeiF+/48wLd0Eo5JTEU4hMo5DwJD+QQAxIr9+8fGUPSJ0LQLd8a9AHu6xAs7Cc72zXRXd0sAe/5GhZCwhMBI6snBM/2+O/G99DeBQ==
layers.1.out.bias|32|0.278169|gRwEReE5OuBQ+mAH0qFM/BQY/fGprklOu1aNPK0TweI=
layers.1.up.weight|64x32|0.644606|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
layers.1.up.bias|64|0.243115|2t0mEgLYhz5V+zIllpzJMSyx7aEt37rbEDSqyJnKziKZqKAWIZ7QyhXrs4PdIMG9gdTVLsPeARXgxvTav8PCzQ==
layers.1.down.weight|32x64|0.549625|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
layers.1.down.bias|32|0.242775|vOkKGMZS+6VN+GpJtfMu7U7FOEL17V1OHlqBQ8I+iKs=
norm.weight|32|1.30962|Wy9eZVhhYV1dVUZaXUdjf3R1amxdV3Z1YE1gcGlsaT8=
norm.bias|32|0.0898003|4f++MBzGsDWvGPa5KQBGf41+q5E34r+STRPwe2ykPgg=
score.weight|1x32|0.437273|HgQ7zPIuSNE37fgv2v3KgWSJUlnkG0hkwfIuk6pRzQE=
score.bias|1|0.186727|gQ==
""",
        "seeing": """
place.weight|40x32|1.69933|4lMHRwJOClIHXQZbCE0BQ/0/BjDuNQ5K+Cz5Qgcy+EwFHzQwNj4ZUxMYLmAga/t9AU/0M9hQyHHsRedR6EHcO0KpZjRfHDBHMhUoXRtiDGzrSM5J40H9S/Ey8D0BNQFn94JqxlP7PidKGjREG2kff+hOz27sQ/pC6UTwKAg8CWLlk0a8Kss681nyOSktaTJ99k7LcPo+EDL3PfM2BjkTcu2xEcnoqS/PZdA/EypVN3sHPtV2GT4oFvg2ACoNRiB1Hfjc9s6oG7VgskoDOTZJWBc56G4kMDsfAS0CKxQ+FngyAckxrsn+nEm1Vd9CF1M8KTETYy0uMDIQKw1AD0QMYy8F4k+x8+WiKrlY00oDUBwsKy9NLTYiQxc5DU4NRQZCJgH0P8IXzsMItkfMQu5KDjgnQjk3RwpKGkAPUPpI/TYEBA8p1zHH6ODGMco+50AIQx1BKzNBB08VRAtQ+kr/K+4KF/nqQMkP0NcY0DnhPwA5FUQiN0EKThk7B0kDSwwy8CYU3QY10jTK8//TNdc3+EANQB0sOxJDFj0ORQpGED0HMATdHivmPb0I9NIq0zfpQgBCES45GEAgQxZDC0UJPQ8f9+okG/g+vg/k1yXKMdJL+0MPLTEhQSNDFUEORRU+DQz1+B3+CDDGFdnaHcks0Un6Rgk0Lyo5JT4cQxM7HDv/A/kICPcNIM0i094Rvy7CS/hKB0EpMy4iPyA+DzwYNvIQ+wwF+h8S0x7K3ga4LMdH7kv/QyUyLyRAIzkgOxo49xgHEP0BIwTWJsnlA7oot0rvVgJBJTktK0ApOCI/FjUJJAAO9Acq/d8vxOz6tCa6Re5SAkYePCkrPy48G0AZLAUdAf36FSj27yrH8vStIa1C8Vb/Rh44KyU+KTYcPxw0Dg728/sWJPPoKcXy7rEVsD/qWvtFGzUqKDwpMhU+Fy31/eTw/Rkc6/ouxPXlrA2jP+FV9ksaMCUnPSs3GDUVJ+oJ4/gIHBTi/jDA/t60C6lK3GjsQyE6ICZBMSscOxcl6hzaCCEUDtgJMcgC4LAOpEnlY+lDGjwXNEE1KR8/Cyf4KekYJQ4C3gkh2hnduQ2nStNm30AXOSQtQTMpJjUfHxY39CItAPztExPbH9DNCJ5Kz1fYRhJEHC8+OCkmOCwtMggQCBzz6AYYCOEgzdXupj3TUdhKD0MTO0E9MR07FSQRyDP1Dd/XHhPi8SW/9+qxKsgz4ED8UQVTL0cmJysSMd7dD8Tczuc6Es8dKr4R48kWxjzgTf5NBj0sKi8iJxE3vQrfxcLlBkT8vDIuySjN1Aq9NdVE+EEUNygsNCM7Gj/lPr/rvQohO+fBPCHRMcfbA7wy0UP0QhI4Ji4yJDobPiU5wh3NLTYp1MxCEto4w+P8vC7OQvFCDzokLzElORw+RP/mP+xBQg/G3EQC5T6/6/W9KstB7UMMOyIwMCY5HT4kxhhAEkJD8r7wQ/LwQr30774myEDpQwk8IDEvJzgePePDPR4yLjfYvAU94/xEvP3owCLFP+ZEBj0eMi4oNx89vfdB7EMMIsXBGjXVCES8BuLDHcM94kQEPhwzLSk3HzzUNCLFP+YHvMwsKcoUQb4P3MYYwTvfRAE/GzQrKjYgPBRB8b4oyeu/3Dobwh88wBjWyhS/OdxE/j8ZNSorNSE7QhLI2gS80s7wQgy9KTbEINHPD7432ET7QBc2KSs0Ijs=
layers.0.norm1.weight|32|1.21379|QEBBRkVTYkhoTmlsd2Z6WGJ+UllueXF5fXx3cH97ekg=
layers.0.norm1.bias|32|0.311972|skJI8gjPV+IiflJS8r+91jX+9uGrIIh/G/vJ0dIcsa8=
layers.0.norm2.weight|32|1.11297|Sl9NVGZmZHdmYXhaYHRgdFBfaX91U3B9ZVd0YGhscm4=
layers.0.norm2.bias|32|0.157356|r0XErDOrTuX+P9gr4gDh11JI/xSy+aLN1FFGZ4EABrU=
layers.0.qkv.weight|96x32|1.01796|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
layers.0.qkv.bias|96|0.907242|gddFBWrqDEoovw3puPDcwM+/BPTkEv7VIsXEHAzuBSftDgz+8/wSD/MN/AoI9/MCAwb1G+MVCx8C+gHyFRsd6voICQz58QM4CfQO7eIE5hfx2fsDGggi8uLo8Rb33/Dw
layers.0.out.weight|32x32|0.501014|7fG4OkD82i1CJcpO/tj+JSHJOtb8Hu80GivBveM5wzAN+RL8B9j98tDt8fMS6dzwTRbU487juwtDKevtCEQ3xPAOBz3+2/3S8Pr9PubCCFsqFvQnwPvb8hFT2uExIhc5Dfm3zP7v3f8FKtf5Ki0C2p/8E+nIOzrhxfCg5r4k1GElHzj+2g0X7/XNztH0FuAN/Q3w5cca2P4c6fH+6ggZ58Tz3usMCPIj//cBQy/qLBImorkg0/lE+fQ2Fj0Zq+E78QXQowT+Ew4LEjngIyMACHfF7cIiJgI07cZHG/nGFdIJDgIeIe4D4EMd2uPoE/HU4woL5zQEIgz55ucB6x0cDh/l6hwv9+n+SikGMtrxAhjiExAl/RQECjA/6O4I6Qn2ExD48OgjEwTa51MOLvgd9OgIByHbB+TBBif/+RwO3xv2FPEECRYRCNf9y9whDusQKN4OD+jSwBYCJOAXDwcy+vAiCj/u1SEC5MkKM9fj9xYo9A7j1fncJBYNIfz6/wX2HUkB8vLkS84J7DPf7RUWC/IgqQar6fU1EQHpCeQw9SMe/wjj6AJW7dHYFQXhCS7yAyXoHOy91uXyGufNDgTq/+EFLQcSzw7q+/L4AfbmCrLDOdYD2hol6Mv9+S7xCgwzGyY5zhEd/Q4OLxK9Bt/lxhND/AH27AYI9t0eJBrlEycd8vgZ4OIWDAHc9PzU6fAP5bsF+AACDSAN/BIf9+jJ4McMHv0SFdssHPr3DdEWC/EpFgPp/tXTAvrBFd7i5j3ABxzs9+wT8jUpGyQY4Brk8/TEA/XmIEMlAga9Dtb2ECny0MrbAg3uCi4dFUsZ7QQm0gYMQgbyOrvHScUQ//LTKw4a9g7vEhPpE/IgDOnr9M8iGC7j+TAX9gksBgfQ+y4SEBPvxBbHwkz+DPJF8sAZHhUfOAr83b4YOP0kEvTp0sD+9vaxN+f44RYr6C9p/Bol6RIA7Ns/OvMIFtS5JvXUKg7w5xbEDjbZEAQDKREm9RAJ/QQt5NH2++Xi2fbX78oj48kdBxvG5N8e/x370eEDAAcTExcCFcv2IAIfDesAEQkBGwS76OUjHMAQF7FAD0/xTA4N2SbiKgvdyvH374EOCxT0zAcD9BU75/v+BesTBvY19vgV7OYrFxYKBh7rBiUDFCFGLjjPzzEu8irr9CXE7pUZxAca8v3h7AH6R8Di5A8e+izhIvTkvu0q0tca7gb/5zwCCPntKAf50/Tn6fcTEy7rwjA1Aq9O+Rcd7+f2+BYNBF3zFf7a2C/nCBcv7va9ESkGFvX3+ujHC+ztFyjsrxcVz+/VJx0f7gwSQtEECxIP1SDx2w812fcs4jwjBS4QDgoNAyP1CvbnAB3qNSLwSw==
layers.0.out.bias|32|0.364796|nRzXyP5XPt4R1iQy7R/2T2VJXyDgJrr5GVwaf9gd2Y0=
layers.0.up.weight|64x32|0.513686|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
layers.0.up.bias|64|0.428963|1ODoB9/j9/8CtRfnzACF+SMR0vnf09/E72Ht8d+88qzi06bZ1uXhGhYPquDz1RlB+wvw+gbR8c/XgdulBRC/zw==
layers.0.down.weight|32x64|0.556922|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
layers.0.down.bias|32|0.489533|AqetUI1/Bu7YtfbL7eYJMOHbaS0bvh0839TxNtoH9O8=
layers.1.norm1.weight|32|1.15669|U1dNclRsZXVvY21hZGZlcVZmf2psbnNwX15oVll2YVM=
layers.1.norm1.bias|32|0.286971|Qjgh8ium4Os7/PXyJtyB4+kI8fH3OwbZCe413S339O0=
layers.1.norm2.weight|32|1.24487|VEZIOV9mWVRTUm91V1RdcHhaf2JVQFp/YVJfWG97YWU=
layers.1.norm2.bias|32|0.235025|/1Jf3dFJAzewuIQ0JUGXiTW4ekcuMuAigcQ82b0DDz4=
layers.1.qkv.weight|96x32|0.581057|AB2/CN0W3eIf0RPlGfkt2RTpRODrJRID/PMJJBYPChDaCswa/f+oE+DyHrL/0DbgJO9R6/X2O/cH1S0OEAsm/hrk9dgr3R3g8fMqHAfzGzLVDO0MAuYLAgIoHQDb4/7/ETcKEfYmshS9GO3xDxDkxt/4BvAo8B/3795M2hJhOjjFDhSxBs76xQryT+fa6gQk7w7F+/wiAf8LPe7o8APb/jPi8AHwzgUC3c/209j1DBEK2PEwFd4ptvQWRdMqHRIlJfksJ/XOzQDC0eLJJBcZ6QT99xtF4uLm7Ak14vvvASEeEvYP80YDIwD41Pbs/dnTJu8l3u4p7AYLwRYO7fvxGPI9wwD7HfcG1wHEDwf21tMLJCj44ecD9uraKesV7BYO/xbcKcg4EDrfMu0tBRDq5RoLPeECAfoXxdgb1NL3GwjXDfQEG+orGiQNFxgA7CNAKi/5Df8k4yLn9swq6dre2L4M+Q/FGOv78xk4vPnrFf4yABzW/QArLB0NGv0C99HVJNAX9xO25cseuVzkHw0x/Bkp2BEV9NDV8SQvCRDRCRfQC+T37cbx1R3LQpz66kLoERAX/hYrCB8aLx4HESQH9zn7GzH+GQQcHwy/HiIV5AAI/fT+BdjzD+UM/Az9xN/n0/Lp8SAm2eQqJhwgBBAQD+8FEtjOJPBD7DXLNcP+/dPYNQLt1Ur+ANsz5rYA/N7DNeca9PUV/z75+gvgCD7e7wblExwU2+CmFeIm+QLmNv8lJ/nv/rbn2BAW8vwfFBfM6gH55ekTHzATINQezSX2Ft0w6QcDGQnhCQT1GNb65e/pLSk2AH/jW+we1vLV8enk0fYV9gXx/BzusTwQFgIO+NMnDPThzgS5DRAqtR7TROYX7wD9/upKHxUnQ/Aa/wzeBAjy+C/yJOws3Q0f4QgEPM4C/hcG88Xk3tSvGOfX5wFS1sVBEdr3+Ta85WL76Qry+jPx8xnNAK3f9RX3v8T3IADaBOYVzQfw798E6xEdESoYE/BMItUO4QD0Ctsf8gwb1FDV3M470f4ZSvsN9trp+/ssM/ns7xQK+/XqGP0Y6evq+QPk7CT9TeRA8C/qDuwa6g0g2PPt9DfP/uQCBNTl+9E4FPTuBdQj/hvi9iX2CfDv9yXn7gX9KAD70yYN6xXdvCzUD7tUsQQF9yPHKOQLyicOI9gODAMc+xUE8RUF3tE29RrZ+O30DQQHw/RMJTHv3ODdARy1DObu9kHZHMMqN+nbA/om/DHKCK9vKCYTFUAK+OcL8B+1FQEt2Rah7e77LDjlNtr/LQXjLsz++wj5yere7/T3+ifD8M4zzDv0Kkw9Ld0S2NqWpu/+EtBM7RbMTv8FEyHqBMwd2Tf++xkUJBAr9wABEdPYAOn6FfUX3/AGG/S6zf/iIw7o8DrOAfTp9UfiDRgICSwC8gzm4On59CMm6NHF+b83Kv7+Ief4BPwl2un7390I7SQhB+fe9Bcb7w8dKwoON+AP5QjnHjncPBoQ3wD+/+89///21uWl38Y4CTK9IeUN7QHo3jD2HQrvCPjV9evVxOsL2yHkGQYlFRr09VI3IDQJBAkCIiYRHRg19tQb6g7qGjMK5vS3zQsE9QIo8P7oPu8Pzxc7FyTgCfMO1RTz7uUe/RYP1Mut58UECkoFAe420CzsLRnvP/UA1fsR2wEtCRzq7fhGMB8CCAABHLsH4bwp4kUA/cTnDdP0BMgbDBUMK90H6h3R7+AFB/Unp/D18BYF7+ol+hMD7vwIJQ8IHwzn1gzaJvsJ1QYXATzR/tTW+dMdEvLXDvnU8Rr63vAFHO7g9BonOEQVI+4swznu9eMo/wYP6/PXJhLZSwIIEAzf4MoOLA83Gv4i/QPO0fsdwiTY/h/+4PMJ1g/0yenW6gKzWzAh083XMigpBiEkDjYH3BTLJvweIOf5yxC5C+rmvuwO+jrT+goc7QYEA+/YKPQAOsn5PvcP5ecA9jcLLSIi+f/l9R4EEeH7BfzVGQDp1QzTNw7LDdvoEfUsNMcFDPvu0wEeFypu/Sv5/N8D9iTN7v8p8tLq1u7w1B8T6BMM3i7g/xUCGhC80yHpBK8aGPU26wHVNPsN9P4t+cn/7BPnuwbWH+zk9S0EECzdLAEgDMxE3xsS6xrsyN8H8wT3xgksBeYaPww43TTI/vXfJvv/DLrfy+wo/ytDwSki+D4OGGrO7A8CHxq//e8K+671E+UqARHJGun+BxkRH8X8zw3e4f/oA6zz6iv2FgYOG+8qBiMQ5fJBBAfL9RbL8wb6Ch3sDA8VJucWCyzq+PImHQIJ4OUHEcQHAvwARrnjWPYMOvcmvi4N6tcQIOUJB0Xd3APCMQbvAO666+AzCfTxDuUW0gMU5ADQ7R7SJNPoP+XzRas52TnsEPEYHPI52A7NDwQX3L4EBC0T00EMBBjDGADQPOkAvDXoLPDbx/0c1RcZFkD24uoNCUG+I/ASCuQV7e4j6hvrAxny/SjxGvfS+APjLtb6BvYT89MB9AkR1Q4ntk/T//E23CEA3CA4Ew8GAL0dwdEqCCne1/78F/jIHCbMQeD07SrHRvDVDx/q/x72E+MXX/Pm5ejuqzTgG/Px7UK8NwBNAxHXIfkDxibkwg7K0Sz7/xjhHyAg8xr3MSgJFbzLBArlDzLo/xcg9FBG6if1BCbXIAXZ5bbzCwfU5dACHf4DH/Dz0eIDPEXMHP7h0ucG3yMP3+XqxRgWK/sXFOYdGeQpQ+Bk+8UTAA746Tn85cn8wwgo6DrR/cIaJx3yDBHzNfwX9Pw/59QtFa4HzBH5BD8xAfn1zvrlMLv81Tjm8RTwAAAqKc8HL9DjEtYu+yDt7MvlEBch5w/iQiIV6iEH7zYM/e7XKxcZ4BEbETEL8dnh7CT5/BzM8cgt70n9KSLzCAQVAPEwC/jf6RUGAf36DPf96v32FQT6H98H2f/ZBwjp2w3w6OrnI/AHJAJRCP3r3vQPLQ8dzSHEFBcF6R0A6isp8wvBSQMBQhjJHLPfEQsbOAXgKesN8y3X6O1FAwss1wT1IEbf4MYV9MXwAQfm4yj5Eg8PDNk2Kf4B+SgE9CkHKuf8MfsCF/79TgwmAB0n4/cI/P/+A9Lm/hkY7CgK0wHOBP/0DPf54OY0+Dsq8eX8B+//9wAMDfUiJg7hHvHqERv51csI6wAKFsYpwAL7LiYwIgQRBBToWdnnyhzF+QMU/ewbOtru3C8OrB3f6P7+IRTk/BIN7A0j9ADQJ+v1Dvwq/RU7/PfpCvvKC9Lv6xcRSPLb9N4Y2RrN0cVG2dsu5AMMBi3r9iEK9f/yBwPmzQLp+B8eGen14CQiHfj/6OIgCwQN2hYMHAIRRvpC3OfKBL3sAv328BzlORk4+j8KCCsIHenaJxYr7OBK0BwKGef/6wrzCwrM7dlGJhLXIgTeIPv/DsAkEucQBt0k5x7XDPo5/esH9y37T6AnzC/e4DLx6Ob6EMHfD7ruTdUiFyftwOkE9fXw8hXMX/020Bskx//pORXfJOsG0/s9CiEaFwTP7AEJ8/v6GuImH0TFCAQNFvb9Bw0RIBC+zxvII/X709HH+gIIDNMyyUblMtoeA+IA7xoKCD/vFCok+RDr8gY6Fisa1/30MbwfpfbHO/L8D8kG8+YGzvO9/eeYINc29MP9B/YVISbXJiAQ3goPxRMHHi/u5RrvHAHq3hjaQ/Ei6+LO6hfABMYJynMlUOEoJtUGCQH2+j0SDx8hAxrzB+UWABAmCf4UBuMe4+vGKOrsF+IN7OoQzQM17u8m9kQAKvzZAAP/2/3R/ONI5ki+MxPb9Pf69w0dGSD+C0Lt/vMB9OPkJAL24P362AUaIOAQA+0e/wIe+g77ALjzYPgvGf7J+tjnI7If4w+qOhcu1jUF9Q/8FeTUGwETywRZ3RP1GRPm4Mgo5wbn8rQ/BB+tS/Lb9dwfCNn6BzUG50v0NPAJDw3F+N3b8/v9xxsXBOEVCx4S9fof5v0SEc/tY+8z2SIr4tfY6tHt6t7hSyke2UvlzAT1/ALEB+ruHwYCB+f3Iy8IOhT/MeA33TWi9c814xcXzwPRCgrS9/0jBMkg6ybsDz4cCNb/IwAQGs/przbL9EH3GtEJJfMI
layers.1.qkv.bias|96|0.250126|9Ly+oOuqg/lGnWA84hdQf/NJCTZ13C6sYVz6WuVjlQI5wSjVvx4KvvTMQsUaBt3I8UPgHgMuM8H6xbau2jjutKfS+t8j0G6qHqAjEBIH+Ajjvt0SWJGe/9fSTD86VuE7
layers.1.out.weight|32x32|0.61862|50LKFhLzQCfX4Q4rPQnk4tLcIPy/Ryzh/A36+unM6gL9BvED/R0OI80kGjn9/d7fIxv3G+BcA+b28Q/irdfi6e0i1dTv8yEO794KECIFANz12uAPFw/KFN0A6u/s6Rry8uUa+AD40g8AJv7u+RcSHRDvCfwizhYnAu0EMQcCBxgg5B0f5wYvCQ7d7hHqGT4b5fffRu3oEtUaIe0YKwf2CSbiAA0QCvnx1xbgGBgPAQYi2dPSQAPU88PbrMLbqv83/wXfFg8NBf398PIP7gsEAhnM8Mcv79j03fvBChX/OTD8Evr17egmJvnyATER+fHX5CAPRb3qUcs3/jI/AUi57/QY4+HVCET97N0j/fgCEBIB1PLkD/LmGgki7wTy5z7sJ/4tF9gRBA7n+NYOASYeD+UuKSzy4v/oIDApLBA37dcjgWVc/iyj3DkaldSdBFRVBgop9SjoIA0WABw3C07y2dMcwsAVv08N8u43NVbSt+4lBu3ZKNva8wXzFfD0Axr63voBCifVABD44DHrFvsGAiEh9Q/iCgz9/vUVBO0C8fP0SNUB6N5MMtbZQSY3B87S7PYA/tcgKucN40ID1+Dd+PWzGyoBCszcJwfXw9D+BjnzDA7uJsYW7f7yKQAORhTjKff0JhUtEegV7NQWCwMWD9FG+Dnm+DIBCOhOMjIm1sIECu//Fe4E9BUHFeYV9uTzNc8Dxwkh4SPX4trz+/oODyHcEfH0GPQCHBfe1vUFExDoPhQSFts15xAYNzsXTgfl9RTh0yX+CwEaJSbbHRrS90HaztsgA6oBzufKyuTIPhHeE+sCGcQ/+PXTNDo15tLmBgPe1AUmAAcP68775OH5HSn14t0DEAMC+esXHBz26P8V5Njy4R0GFdrYI/QI1dEnzx7/6eb/LQT5CCj6DAkK9+3bAuz2DOIW4Qj62NHW7irt8u8u1gP44fwA5PoE9AkMEuLauz8PuvXmErTM6OEnHgXqFOsN+QvoJA4H9BMB3x0N3t/jSPqzBNfn68Th+SQo7wYRCBIG/xELD/4R4A8MFNc0Aj/iyiXQHyI5HQUv7drhGfUW+9sC4yQG7uki7BAN6x7v8PrDLhY05yAnAw7b8dge6PD+4AnzGQIn+yDguAs00QXZ9ie6L8Xy79Xs7iYRBM4TCQ4lytkI9Ofk7/cfFOsa6BXvzSgB/OgZP/Yv+OcLDgMHIB8H4uTl8xTs9PD10TIZA938FBcP9QgD8Dna2foT7Ace8PkTAPUmDhzuCAMH3x3XNQbIAQUL/Qbt3S8jBzb30R8L9iYICwYNF/0G6AAXECvlGSfjENUd/gL78xQhAhMr4iftT9wVCQQAEgopxQn4E7guBNL9+ebG5cftAg==
layers.1.out.bias|32|0.321871|gRn4SecfFvw/7TwM5ak1BwkzCOW3wBw5ykelYcwV3NQ=
layers.1.up.weight|64x32|0.573489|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
layers.1.up.bias|64|0.294428|1MgsAwa9rVx0Ah4ptZjhC//Gy5ox08DeIjijtcHG1Rm4pbRECsDc4RXosIH++a/fi9f3HvQEGhoByBS1xLaz1A==
layers.1.down.weight|32x64|0.699182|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
layers.1.down.bias|32|0.35357|tu/cJtwMxN4DC2v5AuNTJAQc+u0M3h0DaWWBYSPq4MU=
norm.weight|32|1.2745|YDlgaVRaX1hXU0haWEtof29yZWhUYG5wWlBhd2ZsXkQ=
norm.bias|32|0.118278|4PvFMhjLtTG8F/zCJvxBd5hvsZ4r4sOeRxTpf2StNQM=
score.weight|1x32|0.430373|LB9BwvYYQN0j8PAw5hq6glWTREz/NC5V0+YzgbZR8RI=
score.bias|1|0.208736|gQ==
""",
        "over": """
place.weight|40x32|2.12827|BDIJNwM7/Tv+NfkzBjsIOfsz+zgCMgUv/ywCNAUwAj9EPw1A+yUxOvhSGDwGWek8FSoMLPZC2jwKRAIl9UAIEEOmafloMzVGMkgFPQJDFTTzRAFKCRwJGu0YACQIH/FdFYFkvHoCQjhIQhZABTQXL/VL90ASFxwd6xQBIg4g727czBTBReM3+lQ1IjYgJyMlEzQOJv0i+ycCMAEvBywMNuQo1On70xvWK+hBATUKHxwsLCUuHToUMw8/FTUHOQUm9SfP9fHXEs8v5Tb+NQohGywrJC0hOBo3EjsSMQg4BiYMItkM4NoOyS7WO/Q1BC8eKCojMRw2FzAQORY0BjsHLgoO5hXP7fnLKsw37DX3MhEzHSUwHD0dOhw7Gz4GOAYu/AL+FtP96c0NxjXjPu03DDEcKCgbOhQ2GjkWQAk8BjDoCgQC4xff4QG+LOI94DQGMxYoFBY1Ez0ZNA1DB0IOMNQbD/f1HtDs98Iq1D3cOwIzHC8WFzAYOBs2DkEFNA0q0i8H5Qsh0/T3xiHWRdc7/joWNAIWKxs5GzULR/k1FineLfbTJRrR+vHBJNE+1j4DNBc6FhksJTsZMBdH/TYQKjYI0OY3/+wzy/H2yiHUNfA2CTAbJycfLhgyEjQONQo2JNbLDi7iAjfJAurOGc8y6TcEMhgpJSAsGTETNA41Czbwy+IuF84ZMcwT39QQyy7jN/4zFCsiIisbMBQzDzUMNsvxCjb5yisj1SLV3QbJKt02+TUQLSAkKRwvFjMQNAw21yQsId3WNQ7hLs7o/ckl1zb0NgwvHSYoHi4XMhE0DTUINjf6zO829/E1yvXzyx/TNO42CDAaJyYfLRgxEjQONTIWJNbLDi7iAjfJAurOGc8y6TcEMhgpJSAsGTETNA41LuL+ydooHtITM8sP4dISzC/kNwAzFSsjIisaMBQzDzUAydnZ9TYIyiIr0Bva2QvKLOA3/DQSLCEjKhswFTMQNdLjyf4UM/HLLh7XJdPgBMkp2zb4NQ8tHyUpHS8WMhE0zhfXJCwh3dY1DuEuzuj9ySXXNvQ2DC8dJigeLhcyETT5Nvo3NwTP6Df97TTL8vbKIdQ08DYJMBsnJx8uGDISNCokISwx5sn+M+z6N8n77swc0TPsNwYxGSglIC0ZMRM0NfA2CRzQzRUr3Qc3yQXozxfOMeg3AzIXKSQhLBkxEzMPyy7i/snaKB7SEzPLDuHSEswv5DcAMxUrIyIrGjAUM9zXDcvh0+40DssfLs4Y3NcNyy3hN/00EywhIyobMBUzygjl0M7qBTf9ySkl0yDW3AjKK943+jQRLSAkKhwvFTPqMszvyggbMOzNMBraJ9LiAsko2jb3NQ4uHyUpHS8WMh4uzhfXJCwh3dY1DuEuzuj9ySXYNvQ2DC8dJigeLhcyN//rM/A1NgzR4zcC6jLM7/fKItU18TYKLxwnJx4uFzId0RQzDzU29cvzNvXzNcr28ssf0jTuNggwGigmHy0YMejOMRgpJS3gyQQy6P03yf7tzRvQM+s3BTEZKSUgLRkxyvk18DYKHNHNFSvdBzfJBejPF84x6DcDMhcpJCEsGTHdKhzRM+sGydYkIdQQNcoM49EUzTDlNwEzFSojIisaMBA09Mog0+/M4y8WzhkxzBPe1RDLLuM3/jMUKyIiKxswNQ/T4QPJ29fzNQrKISzPGtrYDMot4Df8NBIsISMqGzA=
layers.0.norm1.weight|32|1.03628|Y1hhZ21xdXd4bHV2ZXR5Y2ptcGJ1f1xffnZubHV5ZGA=
layers.0.norm1.bias|32|0.137148|DRos2nQEXgMQQfsrDLAk0ynDHJ0400mxZaV/hgHFV6k=
layers.0.norm2.weight|32|1.00024|ZnJpZnZkY2d6YGtrYm1rX3F9XGB1c05weX9ueGVvbms=
layers.0.norm2.bias|32|0.120465|+/7c7kDM3AN/ngnzd8kl+SPpbBLjB0n/nbpO/CTZGc4=
layers.0.qkv.weight|96x32|0.503532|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
layers.0.qkv.bias|96|0.388542|CM4/JH8d428jytDn6cT2+siZOwoMOrziKdimtiPzuELWGxH72v8hHeId+icZ8uYLAAPMLOEcHiMg6PLxLCkq8wTn+dnu5iIP+RMl7PUUDBz71v4YD+8e9NvQ0+QX0c7u
layers.0.out.weight|32x32|0.455957|7hHSIyPlBy8tG85CKdYUCS3NN98YL8UiJybR/7NG2AwP7ivYyTNc49gBO9MWztLVJEWUstDqytLRANooEzVS7Dng9yId8SfJL/BPU+zWFk3zEQ5DA73rrr1H4yIv3lIWIdrX4u/z+CUEAw7lCSsmAq8w+tjBQdvZ28/e9fdjBioGHD4K3DNA4VEA2srf27dK3uf/B9gQEw0rqj/+6iUQ9tP5EDI29MsQC+T1GefPaBsU0MLjxfHbKiAVRQgcvhQi/ffZ4DD70tYuKQOj2RThGx32ztH1Csj5xLon4OHvGtMLLfcBNtI/qjE+6wrvByTIAxMw9j7pFkUs777x4f0K8u4J80Ac8QA/EkUt6uL+BcvBJNs/3j4MQO0bzivzzPTEDg3sOMMnRcDvATPwAtQZEPrF+BfD7w2qLEUFMd3GsTb+LMH9FT38HLAL4vsuCeIfTqkiOfLj4CnoDuDvJigXQbI60+7cLyro8Nr6OsvW+/MS9i7k6/P6L/3k/A729NQHNgv3oTbp+OhHGVkFCRUZG/fU1QkX9zz7Lxbf60JNzygoJBgTKOwmBc+y3cfuD/uy4Dff4Jnk6eCpIdGO5J6dCPjxICkj0/xBBO4JIeHA5vO7KxfaCwtEK+IK7irnBC8IGlpdvTfz6T8LTua3/s3/1DJhATrVDUFVEesBBBLqETQvpwYL+bDpBww01Qrn3APiCrdt7h0mIP37SOQAABPG+cgtGf0AAOM6+wzoSeEiOf8++Nnw5gfn+gDIIPjcBiYQ3hPh1vtLxTMkEBFBxivD0QXsBBHoBCwp3wqmDfAQGRER2MPWFBPMIiux4BN/AewIzEP4MuYWGerfPtkMuxMlO+Hz1NHv7xL0IO5SSP8B7dkqOibr1Q8ExfpWRTkH2P319U7msvTG9ebJvdM2/PQM/idAMBIO0Og5WelG2AT43eIk5RTyxQTUCi4zIiRAPQwm+uoQ4NZWIcFGC9DMMLex7gzovSzxLiLbNjvcMUMK+Ooa4TlPz7YWB+2k0+rIys4dMd8/F/ji9snq1RTzswjEEBj3Kg1VGuIROlEWCtD+TQ/T9srZzuYX+MkO1dtE0T9PFBMOyC/SKcfs3A7z090PO0XPx0YCCQEJ7fno/LRAJgY0H+D74rUeHEsL5hOq4TlD7jMRCxeq9BcrCRU+HyjQ/NUmBBI51MPnJRUpDRnv9N388y/o9dzmt/wTBsP52wwF4hrlLqbBHznWyh0C88kQ/Ro2zSAR9sIvsvktw94WMwQDBSbMCinbxAz5uyg09P8HU/8MLQcc7PLqI+oJTgyg1ybiw84PGgzw7CfxEPoRAsMCrzjLHLVkNgM0ERcF/FKsFgEC7Lwa8ST0CQlKGjHWPg==
layers.0.out.bias|32|0.180667|7UNjtspUvOp/oDMFWkZRBF0lej4QGxuTZCRJR1/I8YE=
layers.0.up.weight|64x32|0.435967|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
layers.0.up.bias|64|0.39746|+eO1L/TTEAbx0iHy4Pe35goLFRoM3SDEvhkNF/TWAOWyncHUyNTd8s3SgdHP5Q//BBjz/hMB9MflzOTxJh22pg==
layers.0.down.weight|32x64|0.468008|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
layers.0.down.bias|32|0.161662|SLLfIcJMOfigryOtfy0KEKf+LAowvd7D7rZb1dTHNfc=
layers.1.norm1.weight|32|1.22272|UmNnW2tsc3JqZ3hwbGtxc29tdGZmf1VpdXZ6bG1wWl0=
layers.1.norm1.bias|32|0.166581|MdE+NAkfAifeHN4KGycD3trZ9OEw1vnH+/p/vTbNPhw=
layers.1.norm2.weight|32|1.04497|d2hPcmRUY3VwfFFnV2lZbmJzaG5sYmhxVWR3f2hceGc=
layers.1.norm2.bias|32|0.175792|R4HoVcT08irytfEwHxIA6bKhI0I30CiZ6t8X0CXva1c=
layers.1.qkv.weight|96x32|0.646744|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
layers.1.qkv.bias|96|0.182424|7rSW8e0nFvZ9hxUJJfMpO8E33VV0qk+9Ik7LUkN/1Es/sjfilBwgoOi0Xp8b8cvF1HTpGwFHXMT7mZ+W4U7Zm8mjEEj5JFYI5M0k+M1BOR2P2/1BJ8qS3uGuORshTco2
layers.1.out.weight|32x32|0.468675|2gv7+SQQ/+Exq7T/Kvwy+J7/EPi31DPQryb2QN8GzKsR9OlH7iQLHbZZIxrF9BXIYiz5NlgxMeYizu7E7PLa+uL93dXsJ8IIBJzD5RoH9b3pC8xNNLK6bcUJ7Ru4/y7U3PwczROv8j/IJwwDESUOJyrWINIY+TRTAh4AOREFLSkC5BsmCe452iTtS94XLDoj8O7OVxKks/MZIsYdWA/INDv97uUE//zYuAfBTick5xLWA+GqRR4Or6PIDRwQwtg8IAbPGjbnD/r34Oce9CwR3iHL19v84B64nwDWDihMMBUZ3PH3ohEMLuYS5ln48yj50Oi8Iw3aJNMw0ZbltDzYNQpm9MbcGmfu8dw36ugaLTIRrN3flP4j/yFu5eXi4DO9BPAoFdwG+xq72PUgNx4Q+O4cHTje3brw9Dj0Akvr9Bj5xS4CRBzjGUXPIl++5OPx7NQ34wowLhj70wBF804WDQbg2tfu40ECHcsBVEbCvysBALXVCNYG4yoDDePKPhXjvMcWWjjotUz50g/2rhIZNSBEJCvEI+MCf+9DSKrt+wgcLOUxvvlK4fr3TtETQtT1N+Ma00r2R9gRBGo5z9ft8uK3AhQOBRXZQR39uNbx4mPW9TbeLtv7xRvMPLUuMhveQyrNPydpGdb9SP0eFD8jNMY/2g09Q/X6zqMsHx7f4Mv0890DMNLl0hrrDLkg7va7eNQoneMH6Dmus+kVNSf10C7j08zcAPwg8lLyxPsZFgHpPx/Leh0h59MFFx8HHED8AETR7UP5Lg9FHh7ZMj3P3jnvufjS79jW4w8N5N4oKrDZ8CEeJbwy6ebJKzcb2tHzHDfK4PIqJQwf2tMbwxTYAUji8fUFMfDIZr0IER7ny0IVzbvYDsjEQx/dLjwxpoFy6xkX5b8XCRHwKioIEAsI/cX04P4b+PpC5BwG+sTR5mHaxs1hpcU81OjK3vkxsBy9CwUO7yT7BREMWe6lBxkO1BXvA+T/8CvsPusmyxTwr/Lp19MILP7SDcjyD7GxIzUSzQQg9TYE7CntRQEs2yofG9o73VX0x8Wy0wAG3vnn/+kAARAP+d7eAkQpw+lQHFcb87nI5prXJDQIzyj629rV/9xEEyjL3+sF4SzAC1jWwvJdCBoD2zG4E8wIMRf3IgIWHuT1FvlNzf7Z1fzp2uIJIMEU2xXk8yr/GeAXPs3U+wABAycREDI8qrH9ExzdG+QFnB8SCBguuTEE9Lnh2RHM5hYE4i8m4gRGFLwVQiXE+PQeqUPW/vgRBBcfURv641tCHUIg2ycb4S4yKM/Z2uQ5BTsCMC7+IjXKR+YTsRGk/C+t8OHiBSfVM/o5/dUHsP9X6Dki3xnUv/L9l8QARvAqEQ==
layers.1.out.bias|32|0.229458|uUkR+wXpJd9kFjaB5alKGxAuseHWxBQa6C6eO/n13jg=
layers.1.up.weight|64x32|0.423774|4Dg19SIDFdAlOObowfsK7xwzCw32FwYUCR/lM8YDz8/6JBAQCwHq8fvyB/oC+hgN4QPNx+g16CH4Gu308e0A2B8qHkTqCNjm+fA+2i7+KNME0SX/K9sg4P0X6fgzSUs9HwzqQKz8GE7R2/Al8OsbzvoD2LjGCujY+Ovl3tAYJEcTDSMKESoZI+jlvzY94ELyCRLND0/tB7H3yvjm9vQGEFv4E8bsI2bt4NnpIvLmLg/qzyXF/9tgMCX2TcneI1DbtDr7tTQB7eYHWh7nAecSFgs/2ODO8vNEK/8CSuUIxtcKBPcS0wa8JxD+BVYk4EPb5wwbCR/64Lr79CUv2TEtL/wQGCnSGOYN6xEEF0Yr1NLKrE8OHdEnDgTFFPLrGgEjcoclCPboa/TtxAQJ4xq4txITG+Ye5Db84C/20tQk29ALL/Ar4eXECMjn1wEREib+y8kSOCgiRQoT/tYtzis7+NP0+je74Ao/09TvEAYIBNU3EMnYBwUj3gMGXQHy8Qkq0TTx1PYc7eVMSxogAesG3iFJ4e3yHRD6Nfy4GgIh7Msc7dpLCxYrTRP44BApA0vE382+A/WoD+Mp4TnzRfokHLk06NYGJurDBDfp4uDM8tbnIxPD3/PFNgMWymQTLq7xD/Du10jkFOAgLPb+3+wCSMrZGwz67+wUSt0Yx0DMICK/I+nFHxgi/QhCE/Ye9PsxABbs6PYAzSYAKe1J2AjE+ysXGg4WyQpZJcYBJxHa6O7t1A5aBAfqBBYN/Cb9AkD249ohESYlDwSsGwf9FPX6Jdjw9iUqL/4sF+5V4SgCPS5Jvfomxv0KyvXJFx/oEArL+A0XO+r0Ihi4Gxrl3UH19CsKH0wg/R70AurkyCEfwPjxH0L2zQYp8L/eDero4vrjEu8JEwYN/fbVAuUrIAgODxUPSP3c//oMBRAZgWD78got3igH9/PHCwHzA0IEtDbq4NQETOG4A/3l7tzpIs4i9w0NN//j/QwvGykUFubmJiUKBCQW9h3m5hQ3Ewbz+C3u5gjVItAqId4f4Bbc1g0F+Ao2Bvnz/NLkDcz46DDNDwH7B70HHhf5VLwb3wDoxw0MFQwKJtQEFb35zD/28ugmNEH1JyX6ITby6cveD/FV7Ms0JTxM2NLguzzpE/YdJBjjGhsRChoM9kPiwR7YNy0HFRr2IOst7vDz3yndyQoQI/sqzhUTwAeYaMbf/x8sHPbn2+/EN0U0GSjlAdcYBd8I8QLl8wUgzb899dzJQPgRFxay1kUuHTAOGwMEDjAv3QcTIhvsO/okGy3+0usl//39FvQKFcpH0SXm6u3+tgnZBhov2P7w+i4bIuXCAyro9gVXvfbl4g4iybUx2wb8RyHhPFkyCw4jBRr66/nz2/4tutzVHf7z/eQTpwUI8PgrxvM65MMCC7MG8jXwwAJd8RVA8ziyNmkx6BIFMARQyhbJIkYV+8nqFQrJKwPsIO4kMQ8+nPiz6SAuENEJygz9Tw8kDTD+7xrUzCcRHQASHiE3wjPX+0c/5QrwFsXPJNRA2PYbCAgx9cDd0h+r1wEMGMD5QfgYGe4a9Ar9+w7lzxXiEREYBQn3vzL0AtjaxRcV1Rg2zxn6QOst0RAbS/cBFdgz9roOJLwW+d65J0/yChrz49UcBcrR1zYL+hgD2Efz7szwvBU0FvP6ABYnJOX8/83SEw0L0vLeM/gg8wcbIdkY3s0jDdkRxrkZAebD4y0DKAqzEvED/gOzRSQIFxfJzTEL0gIaK8UoFBADITzy+QkU9R8gQA8B2S7kAPIE4kzi6M7gHA3RN8sDOBPXBvECBMzJxi8FJcrntEcIBdvp4dk3XBQ6zxgyvgUcBREDv90EA/QFQxM25dbdIPgaDAEX0DVPM+Hs8Mz06ucKEvMM8sdC4QU0q+LqLQ4BCdfpOQQkECjY3SrkyCveGLsZWBn6+RTTKvQ87dALOuodBjLDOPHrvw4HLhiyIA3eGwz/BSzH3hkL9iLMsMc97EwH79RBBQDg+sEx2bwqIfGtIUDu2STqCyQGFQ4K7zDbQx0W8T75IMTZ6d8ELwL3EwfA5tLfJjUkEt39BgwC0CflEdc94SIY2e7iIOFF6AouGNsnEBb4JdYRwfgUBNQJHeISsE/D9R8G8T8cBwkSKRJN9fnr6gUT+jEa+sIk5v/8Ff40D+X36xon7Qn37w0U/tTWtw3AJxQR6PwBKhhS/LoL2Nxh+R7tAfcg7Tf0CQoCNfXI4vL5KODa39o10QcfBvQD4Q4CAtQ+CEMMIh3jHxfmuehO4UzUEdjq9Rr+0NrG5gjOQ9UFPvIUEgreI8z6/f6t/gj0BdIgJuoqHPwaG9jLLxtX4QTiQDdRkRIIEgkG6xQYDBq4F+L1Kf/6DzArC/LTKuqsBREU3yPV5k/+vezpufAhMOdQFrQ3BFQWJcNU3rw1WuEEKwPT7Ob+//kSE+PD4PvZOA/kMNEB7PX967kIExtL1Ngz+xcwKQrz/TbZF8HvDevgMxNk5/79JwTz7/fLwSvc9rPwQcse5ewoE84zMRjG1BOn4iEW9/gIGABSzt//+8UTGRtKKOzgMc3S9fnkFCYBLOssFgjnIwYO3cfsOijy+ysRQjEZ2RQGCAbb/sbXyMxJORzhEhQk4EH5/gjbCxvMB/M1I+Hs9we6Cf39780Iyjkt/NcLDAAOy9Io2/LoB8vXKy0dPA4p/vHnzwrk1xkoBg/5JxXd/tsALOPhDjI5zsccA+U=
layers.1.up.bias|64|0.23903|3a7dShvzqz8ELH/5mcGKeRqg4/AkA+7PXyeuvrMl7EmU4+A7HenWnjjk1635F7e5mBKpO7b4IAIf7egXwKX70Q==
layers.1.down.weight|32x64|0.365021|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
layers.1.down.bias|32|0.148511|B1X1Eaz56cBG1ywm6Ez3z3/USXFF4PzwWjSeBOtmoA4=
norm.weight|32|1.4565|N1JWV1tjbXttSV5pYmFgZ2tTf2xxUkd2cE8zcG91bnQ=
norm.bias|32|0.165546|AuXHISy8n3mfFNmhNsM9UKo2gatPG/mcbhj7XmucTFc=
score.weight|1x32|0.60217|/Bcv49k+Yo1f7CZWyzjLu1LXf1uu6QNjm+wFmJ1lvKw=
score.bias|1|0.352159|gQ==
""",
    }
    return (NETS,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Softmax needs scores

    Both models below end in the same softmax. Add an option, such as **gift**, that neither was trained to choose.
    """)
    return


@app.cell(hide_code=True)
def _(NETS):
    KNOWN = [n for n in TOPICS if n in ("parcel", "refund", "login", "network")]
    _words, _y = desk_messages(KNOWN, 2000, 7)
    _w = fit_classic(count_words(_words), _y, len(KNOWN))
    _classic = {
        "names": KNOWN,
        "bias": _w[-1].round(3).tolist(),
        "rows": {w: _w[i].round(3).tolist() for w, i in ID.items() if not w.startswith("<")},
    }
    desk_widget(
        "compare",
        NETS,
        classic=_classic,
        message=["hello", "my", "courier", "with", "the", "package", "and", "birthday", "wrapping"],
        menu=["parcel", "refund", "login", "network"],
        presets=[
            ["A parcel", "hello my courier with the package and birthday wrapping", KNOWN],
            ["Same message, new menu", "hello my courier with the package and birthday wrapping", ["gift", "refund", "login"]],
            ["Another question: hurry", "please courier tonight the deadline is about package", ["urgent", "later"]],
            ["Another question: mood", "the courier is terrible and package unacceptable", ["angry", "happy", "puzzled"]],
        ],
    )
    return (KNOWN,)


@app.cell(hide_code=True)
def _():
    mo.hstack(
        [
            mo.mermaid("""
            graph TD
                M["message"] --> H["features h"]
                R["row for parcel<br/>row for refund<br/>row for login"] --> S["score = row · h"]
                H --> S --> P["softmax"]
                style R fill:#8a8f9855,stroke:#8a8f98
            """),
            mo.mermaid("""
            graph TD
                M["message"] --> N["one network"]
                O["menu, as text"] --> N
                N --> S["one score<br/>per option"] --> P["softmax"]
                style O fill:#8b5cf655,stroke:#8b5cf6
                style N fill:#8b5cf633,stroke:#8b5cf6
            """),
        ],
        widths="equal",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The rows of a classic classifier (left) are **learned, one per class**, so a new class needs new examples and new training.
    A decision model (right) **works out** each score from the option's words. The menu became an input.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a classic classifier is a decision model whose menu never changes**"),
            proof(
                [
                    (r"z_j = F(\text{message},\; \text{menu},\; j)", "a decision model: one function F gives every score"),
                    (r"\text{menu} = m \;\text{(fixed)}", "now never change the menu"),
                    (
                        r"z_j = F(\text{message},\; m,\; j) = f_j(\text{message})",
                        "m is a constant, so only the message still varies",
                    ),
                    (
                        r"p_j = \frac{e^{f_j(\text{message})}}{\sum_k e^{f_k(\text{message})}}",
                        "one function per class, then softmax: a classic classifier",
                    ),
                    (
                        r"\text{new menu } m' \;\Rightarrow\; \text{new } f_1, f_2, \dots",
                        "each menu gives another classifier, with no training",
                    ),
                ],
                height=190,
            ),
            mo.md(
                "So the softmax is nothing new. What is new is a single network that contains a classifier for **every** menu. It can be a bad one: nothing here promises good answers."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. One pass, one marker per option

    Section 1 made the menu an input. The network reads menu and message as one row of tokens, and answers at a marker in front of each option.
    """)
    return


@app.cell(hide_code=True)
def _(NETS):
    desk_widget(
        "inside",
        NETS,
        message=["hello", "my", "courier", "with", "the", "package", "and", "birthday", "wrapping"],
        menu=["parcel", "gift", "refund"],
        presets=[
            ["Parcel or gift?", "hello my courier with the package and birthday wrapping", ["parcel", "gift", "refund"]],
            ["A clear case", "my puppy fur is about vaccine", ["pet", "music", "card"]],
            ["Nothing to go on", "hello it was the", ["pet", "music", "card"]],
        ],
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "### The same parts, full size\nLaya has 421 million numbers; 94% of them are a language model that already existed."
            ),
            mo.mermaid("""
            graph LR
                S["question, menu,<br/>message in<br/>one row"] --> B["ModernBERT-large<br/>395 million numbers<br/>reads both ways"]
                B --> H["2 more layers<br/>25 million"]
                H --> G["shared scorer<br/>1 million"]
                G --> Q["softmax with a<br/>temperature<br/>(section 4)"]
                Q --> P["act, or pass on<br/>(section 4)"]
                style B fill:#257de033,stroke:#257de0
                style H fill:#8b5cf633,stroke:#8b5cf6
                style G fill:#8b5cf633,stroke:#8b5cf6
            """),
            mo.accordion(
                {
                    "What each part is for": mo.md(r"""
                    | Part | Purpose | Without it |
                    | --- | --- | --- |
                    | Menu first, message last | a long message is cut at its end | options could be cut off |
                    | Reads both ways | a marker can see the message that comes after it | the first option is judged unseen by the rest |
                    | A marker per option | one place to read each answer | a fixed number of answers |
                    | One shared scorer | works for any number of options | one row per class again |
                    | Softmax over this menu only | shares of 100% among valid answers | answers outside the menu |

                    The toy leaves out the question text and the 2 extra layers: the menu alone tells it what is being asked.
                    """),
                    "Three kinds of question, one mechanism": mo.md(r"""
                    | Kind | Menu | What you read off |
                    | --- | --- | --- |
                    | **choice** | any options | the largest probability |
                    | **yes / no** | *true*, *false* | the probability of *true* |
                    | **score** | ordered levels, such as 0, 1, 2 | the average level: probabilities 20%, 50%, 30% give $0.2 \cdot 0 + 0.5 \cdot 1 + 0.3 \cdot 2 = 1.1$ |
                    """),
                    "Why the answer is always valid": mo.md(r"""
                    $e^{z_j} > 0$ for every option on the menu, and dividing by the sum makes the shares add up to 1. Nothing else receives a share.
                    So a malformed answer is **impossible by construction**. A wrong answer is not.
                    """),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    thought = mo.ui.slider(
        0, 1000, 50, value=500, label="words System 2 thinks before answering (tokens)", show_value=True, full_width=True
    )
    return (thought,)


@app.cell(hide_code=True)
def _(thought):
    # 2 operations per number per token read; every written token fetches all numbers (2 bytes each) from memory.
    _read = lambda n: 2 * n * 450 / 40e12 * 1000
    _write = thought.value * 2 * 4e9 / 960e9 * 1000
    _rows = pd.DataFrame(
        [
            ("System 2, 4 billion numbers", "reading", _read(4e9), 0),
            ("System 2, 4 billion numbers", "writing", _write, 1),
            ("System 1, 4 billion numbers", "reading", _read(4e9), 0),
            ("System 1, 0.4 billion numbers", "reading", _read(4e8), 0),
        ],
        columns=["model", "part", "ms", "order"],
    )
    _total = _rows.groupby("model", sort=False).ms.sum().reset_index()
    _total["text"] = [f"{v:,.0f} ms" for v in _total.ms]
    _y = alt.Y("model:N", sort=None, title=None, axis=alt.Axis(labelLimit=240, ticks=False, domain=False))
    _bars = (
        alt.Chart(_rows)
        .mark_bar(size=20)
        .encode(
            y=_y,
            x=alt.X("ms:Q", title="milliseconds (estimate)", scale=alt.Scale(domain=[0, 9500])),
            color=alt.Color(
                "part:N",
                scale=alt.Scale(domain=["reading", "writing"], range=[BLUE, ORANGE]),
                title=None,
                legend=alt.Legend(orient="top"),
            ),
            order="order:Q",
            tooltip=["model", "part", alt.Tooltip("ms:Q", format=",.0f")],
        )
    )
    _text = alt.Chart(_total).mark_text(align="left", dx=6, color=GREY).encode(y=_y, x="ms:Q", text="text")
    mo.vstack(
        [
            mo.md(
                "### Why one pass is fast\nA model reads all its input at once, but it writes one token at a time, and each one costs a trip through all its numbers."
            ),
            thought,
            (_bars + _text).properties(height=120, width="container"),
            mo.md(
                "An estimate for 450 tokens of input on a graphics card doing 40 trillion useful operations and moving 960 GB per second, without overheads. "
                "Laya's authors measured 33 ms per question on an older card."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. A menu has no order

    Section 2 turned the menu into text, and text has an order. Drag the options: the message is the same, so nothing should change.
    """)
    return


@app.cell(hide_code=True)
def _(NETS):
    desk_widget(
        "order",
        NETS,
        message=["visa", "stolen", "someday", "our", "apply"],
        menu=["travel", "refund", "job"],
        presets=[],
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | Positions | Options see each other | Result |
    | --- | --- | --- |
    | running: 0, 1, 2, 3, … | yes (Laya's published models) | order matters |
    | running | no | order still matters |
    | shared: every option starts at 0 | yes | all options tie, useless |
    | **shared** | **no: blinders** | **order can't matter** |

    Laya's own notes report five identical options whose scores differ by 3.59. It now offers the last row as a setting, but its published models were trained with the first.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Why the last row works, and the third doesn't.** A token's first vector depends only on its word and its position."
            ),
            mo.ui.tabs(
                {
                    "Order can't matter": proof(
                        [
                            (
                                r"h^{0}(t) = \text{word}(t) + \text{place}(t)",
                                "start: move an option, and with shared positions its tokens keep word and place",
                            ),
                            (
                                r"h^{0}\ \text{moves along, unchanged}",
                                "so before the first layer, every token has the same vector as before",
                            ),
                            (
                                r"h^{1}(t) = G\big(h^{0}(t),\ \{\,h^{0}(s) : s \text{ visible to } t\,\}\big)",
                                "a layer uses the token and the set of tokens it sees",
                            ),
                            (
                                r"\{\text{visible}\} = \{\text{own option}\} \cup \{\text{message}\}",
                                "the same set, wherever the option stands; message tokens see everything, also as a set",
                            ),
                            (
                                r"h^{1} \text{ unchanged} \Rightarrow h^{2} \text{ unchanged} \Rightarrow \dots",
                                "repeat for every layer",
                            ),
                            (
                                r"z_j \text{ moves with option } j",
                                "the scorer is shared, so each option keeps its score, and softmax its probability",
                            ),
                        ],
                        height=200,
                    ),
                    "Without blinders, all tie": proof(
                        [
                            (
                                r"\text{word, place of } \mu_1 = \text{word, place of } \mu_2",
                                "μ₁ and μ₂ are two markers: the same symbol, at the same shared position 0",
                            ),
                            (r"h^{0}(\mu_1) = h^{0}(\mu_2)", "so they start with the same vector"),
                            (r"\mu_1 \text{ sees all}, \quad \mu_2 \text{ sees all}", "no blinders: both see all tokens"),
                            (
                                r"h^{1}(\mu_1) = G\big(h^0(\mu_1), \text{all}\big) = h^{1}(\mu_2)",
                                "same input, same set, same output; repeat for every layer",
                            ),
                            (
                                r"z_1 = z_2 = \dots = z_m \;\Rightarrow\; p_j = \tfrac{1}{m}",
                                "a perfectly fair model that knows nothing",
                            ),
                        ],
                        height=200,
                    ),
                    "Copies get equal scores": proof(
                        [
                            (r"\text{option}_1 = \text{option}_2", "put the same option on the menu twice"),
                            (r"\text{swap them: the input is the same as before}", "so the scores are the same as before"),
                            (r"\text{swapping options swaps their scores}", "the first proof"),
                            (r"z_1 = z_2", "both can only be true if the scores are equal: a quick test for any decision model"),
                        ],
                        height=180,
                    ),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Honest numbers

    The scores are now fair to every option. But should you believe “70%”? That depends on how the model was **paid** during training. Drag both dots.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Honest())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the logarithm rewards the truth.** The true chance is $p$, with $0 < p < 1$; you report $q$."),
            proof(
                [
                    (r"E(q) = p \ln q + (1-p) \ln (1-q)", "average pay: ln q when it happens, ln(1 − q) when it doesn't"),
                    (r"E'(q) = \frac{p}{q} - \frac{1-p}{1-q}", "the slope of ln q is 1/q"),
                    (r"E'(q) = \frac{p(1-q) - q(1-p)}{q(1-q)} = \frac{p - q}{q(1-q)}", "one fraction; the terms pq cancel"),
                    (
                        r"q < p:\ E' > 0 \qquad q > p:\ E' < 0",
                        "the bottom is positive, so the pay rises up to p and falls after it",
                    ),
                    (r"q^{*} = p", "the best report is the truth, and only the truth"),
                ],
                height=190,
            ),
            mo.accordion(
                {
                    "Where do the right answers come from?": mo.md(r"""
                    From people, from what happened later, or from a **System 2 teacher**: ask a slow, careful model the same question 8 times. If it says *refund* 6 times and *parcel* twice,
                    the target is 75% and 25%, and the pay is $0.75 \ln q_{\text{refund}} + 0.25 \ln q_{\text{parcel}}$. By the same argument, the best report is 75%.

                    This copies judgements well, but not long calculations: one study could not squeeze step-by-step maths into direct answers.
                    """),
                    "What Laya and Jev call RLCD": mo.md(r"""
                    *Reinforcement learning for calibrated decisions*: nudge the scores at random, pay with rules like the logarithm, and keep the nudges that earned more.
                    The best report is the same as with ordinary training; only the way of getting there differs. TypeSafe hasn't published its version, Laya has.
                    """),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(NETS):
    # 2,000 fresh messages, on menus of desks that were part of the training.
    _rng = random.Random(11)
    _allowed = [t for t, (n, _) in enumerate(GROUPS["desk"]) if n[0] not in UNSEEN]
    _rows, _y = [], []
    while len(_rows) < 2000:
        _w, _truth = message(_rng)
        if _truth["desk"] in _allowed:
            _picked, _options = menu(_rng, "desk", _truth["desk"], _allowed)
            _rows.append((_w, _options))
            _y.append(_picked.index(_truth["desk"]))
    exam_y = np.array(_y)
    exam = {}
    for _name, _key in (("Paid fairly, endless examples", "shared"), ("Trained too long on 300 examples", "over")):
        _net = unpack(NETS["words"]) | unpack(NETS[_key])
        exam[_name] = np.concatenate(
            [
                np.pad(z := scores(_net, _rows[i : i + 250]), ((0, 0), (0, 5 - z.shape[1])), constant_values=-np.inf)
                for i in range(0, 2000, 250)
            ]
        )
    return exam, exam_y


@app.cell(hide_code=True)
def _(exam):
    which = mo.ui.dropdown(list(exam), value=list(exam)[1], label="Model")
    heat = mo.ui.slider(0.5, 6, 0.1, value=1.0, label="temperature T", show_value=True)
    price = mo.ui.slider(0.05, 0.6, 0.05, value=0.25, label="cost of asking System 2 (a mistake costs 1)", show_value=True)
    return heat, price, which


@app.cell(hide_code=True)
def _(exam, exam_y, heat, price, which):
    _p = softmax(exam[which.value], heat.value)
    _sure, _right = _p.max(1), _p.argmax(1) == exam_y
    _bin = np.minimum((_sure * 10).astype(int), 9)
    _dots = pd.DataFrame(
        [
            (_sure[_bin == b].mean(), _right[_bin == b].mean(), int((_bin == b).sum()))
            for b in range(10)
            if (_bin == b).sum() >= 15
        ],
        columns=["says", "right", "messages"],
    )
    _gap = float((_dots.messages * (_dots.says - _dots.right).abs()).sum() / _dots.messages.sum())
    _pc = alt.Axis(format="%", tickCount=5)
    _line = (
        alt.Chart(pd.DataFrame({"x": [0.2, 1], "y": [0.2, 1]})).mark_line(color=GREEN, strokeDash=[5, 4]).encode(x="x:Q", y="y:Q")
    )
    _cal = (
        alt.Chart(_dots)
        .mark_circle(color=VIOLET, opacity=0.9)
        .encode(
            x=alt.X("says:Q", title="the model says", scale=alt.Scale(domain=[0.2, 1]), axis=_pc),
            y=alt.Y("right:Q", title="how often it is right", scale=alt.Scale(domain=[0, 1]), axis=_pc),
            size=alt.Size("messages:Q", legend=None, scale=alt.Scale(range=[60, 700], domain=[0, 2000])),
            tooltip=[alt.Tooltip("says:Q", format=".0%"), alt.Tooltip("right:Q", format=".0%"), "messages"],
        )
    )
    _grid = np.linspace(0, 1, 101)
    _cost = np.array([((_sure >= t) & ~_right).mean() + (_sure < t).mean() * price.value for t in _grid])
    _rule = 1 - price.value
    _at = float(np.interp(_rule, _grid, _cost))
    _low = float(_cost.min())
    _curve = (
        alt.Chart(pd.DataFrame({"t": _grid, "cost": _cost}))
        .mark_line(color=VIOLET, strokeWidth=2.5)
        .encode(
            x=alt.X("t:Q", title="pass on below this confidence", scale=alt.Scale(domain=[0, 1]), axis=_pc),
            y=alt.Y("cost:Q", title="average cost per message", scale=alt.Scale(domain=[0, 0.62])),
            tooltip=[alt.Tooltip("t:Q", format=".0%"), alt.Tooltip("cost:Q", format=".3f")],
        )
    )
    _mark = alt.Chart(pd.DataFrame({"t": [_rule], "cost": [_at], "text": [f"rule: {_rule:.0%}"]}))
    _cut = _mark.mark_rule(color=ORANGE, strokeDash=[5, 4]).encode(x="t:Q") + _mark.mark_circle(
        size=90, color=ORANGE, opacity=1
    ).encode(x="t:Q", y="cost:Q")
    _word = _mark.mark_text(color=ORANGE, dx=-6, align="right", fontWeight="bold").encode(x="t:Q", y=alt.value(12), text="text")
    _tense = (
        "too sure of itself"
        if (_dots.messages * (_dots.says - _dots.right)).sum() / 2000 > 0.02
        else "too modest"
        if (_dots.messages * (_dots.right - _dots.says)).sum() / 2000 > 0.02
        else "honest"
    )
    mo.vstack(
        [
            mo.md(
                "### Check it, repair it, use it\nA model is **calibrated** if it is right 70% of the times it says 70%: the dots lie on the green line. Repair the over-trained model with the temperature."
            ),
            mo.hstack([which, heat], justify="start", wrap=True),
            mo.hstack(
                [
                    mo.vstack([mo.md("**Does it mean what it says?**"), (_line + _cal).properties(width=290, height=230)]),
                    mo.vstack(
                        [mo.md("**When should it ask System 2?**"), (_curve + _cut + _word).properties(width=290, height=230)]
                    ),
                ],
                justify="start",
                wrap=True,
                gap=2,
            ),
            price,
            mo.md(
                f"Right on **{_right.mean():.0%}** of messages, at any temperature. Average gap between claim and truth: **{_gap:.0%}**, {_tense}. "
                f"The rule from the proof below costs **{_at:.3f}** per message; the best possible threshold costs {_low:.3f}; never asking costs {_cost[0]:.3f}."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "The rule for passing on": proof(
                [
                    (
                        r"\text{act: average cost} = 1 \cdot (1 - c)",
                        "a mistake costs 1; an honest model with confidence c is wrong with chance 1 − c",
                    ),
                    (r"\text{ask System 2: cost} = s", "assume System 2 is always right, for a price s"),
                    (r"\text{act} \iff 1 - c \le s", "take the cheaper one"),
                    (r"\text{act} \iff c \ge 1 - s", "a threshold that needs no tuning, but only if c is honest"),
                ],
                height=170,
            ),
            "Why T never changes the answer": proof(
                [
                    (r"p_j = \frac{e^{z_j / T}}{\sum_k e^{z_k / T}}, \quad T > 0", "divide every score by the same number"),
                    (r"\frac{p_i}{p_j} = e^{(z_i - z_j)/T}", "the bottom cancels"),
                    (r"z_i > z_j \iff \frac{p_i}{p_j} > 1", "the larger score keeps the larger share, for every T"),
                    (r"T \to \infty: \frac{p_i}{p_j} \to 1", "a large T only makes the model more modest"),
                ],
                height=180,
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.callout(
        mo.md(r"""
        **Fit T on messages the model was not trained on.** On its own 300 examples the over-trained model is always right, so nothing looks wrong there.
        Laya's authors say it ships too sure of itself: refitting the temperature cut its average gap from 47% to 8%.
        """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Build it, race it

    Here is everything together: the program that trained this page's model, in PyTorch.
    """)
    return


@app.cell(hide_code=True)
def _():
    CODE = (
        r'''
"""A System 1 decision model from scratch: words and a menu in, one probability per option out."""

import math
import random

import torch
from torch import nn
from torch.nn import functional as F

DESKS = """
card bank payment | atm chip wallet stolen swiped
parcel delivery shipping | courier tracking package doorstep van
refund return money | receipt reimburse exchange faulty unwanted
login account password | username locked reset code signin
invoice bill charge | overdue statement amount billed fee
network wifi internet | router signal offline slow cable
travel flight booking | airport luggage gate seat visa
repair fix service | broken cracked screen spare technician
job career hiring | resume interview salary vacancy apply
insurance claim cover | accident policy damage injury flood
energy power electricity | meter outage voltage heating kettle
garden plant seed | soil roots watering leaves pot
pet animal vet | puppy vaccine leash kitten fur
music concert ticket | band stage guitar singer encore
gift voucher present | birthday ribbon surprise wrapping balloon
school course class | teacher homework exam pupil lesson
"""
HURRY = """
urgent now emergency | immediately asap tonight deadline hurry
later whenever relaxed | someday eventually patient unhurried anytime
"""
MOOD = """
angry upset complaint | furious terrible unacceptable worst disgusted
happy pleased praise | wonderful thanks great love perfect
puzzled question unsure | how why explain confusing unclear
"""
FILLER = "hello my the please i and with is about our it was".split()


def topics(text):
    return [[part.split() for part in line.split("|")] for line in text.strip().splitlines()]


def invent(seed=0, groups=36, size=16):
    """Nonsense topics, so that the model meets many menus. A real model gets this from reading real text."""
    rng, made = random.Random(seed), []
    while len(made) < groups * size * 8:
        word = "".join(rng.choice("bdfgklmnprstvz") + rng.choice("aeiou") for _ in range(3))
        if word not in made:
            made.append(word)
    chunks = [made[i : i + 8] for i in range(0, len(made), 8)]
    return {f"invented {g}": [[c[:3], c[3:]] for c in chunks[g * size : (g + 1) * size]] for g in range(groups)}


GROUPS = {"desk": topics(DESKS), "hurry": topics(HURRY), "mood": topics(MOOD), **invent()}
UNSEEN = {"card", "music", "gift", "pet", "angry", "happy", "puzzled"}  # never on a menu during training
TRUE = 0.45  # how often a topic word comes from the true topic; otherwise from a random one of its group


def message(rng, main="desk"):
    """Words, and the true topic in each group. A word is about the main topic, the hurry, the mood, or nothing."""
    truth = {g: rng.randrange(len(GROUPS[g])) for g in (main, "hurry", "mood")}
    words = []
    for _ in range(rng.randint(4, 9)):
        g = rng.choices([main, "hurry", "mood", None], [45, 12, 13, 30])[0]
        if g is None:
            words.append(rng.choice(FILLER))
        else:
            t = truth[g] if rng.random() < TRUE else rng.randrange(len(GROUPS[g]))
            words.append(rng.choice(GROUPS[g][t][1]))
    return words, truth


def menu(rng, group, true, allowed):
    """The true topic and some rivals, shuffled. Each option is its name plus up to two more words."""
    rivals = [t for t in allowed if t != true]
    picked = [true, *rng.sample(rivals, rng.randint(1, min(4, len(rivals))))]
    rng.shuffle(picked)
    return picked, [GROUPS[group][t][0][: rng.randint(1, 3)] for t in picked]


def best_possible(words, group, picked):
    """Bayes' rule with the true recipe: the most honest answer anyone could give."""
    n = len(GROUPS[group])
    odds = [(TRUE + (1 - TRUE) / n) / ((1 - TRUE) / n)] * len(picked)
    score = [o ** sum(w in GROUPS[group][t][1] for w in words) for o, t in zip(odds, picked)]
    return [s / sum(score) for s in score]


ALL = [w for g in GROUPS.values() for t in g for part in t for w in part]
WORDS = ["<pad>", "<mark>", "<sep>", *FILLER, *ALL]
ID = {w: i for i, w in enumerate(WORDS)}
START = 4  # options take positions 0-3, so the message starts at 4 in the shared layout


def lay_out(words, options, shared=True):
    """One row of tokens: <mark> option <mark> option ... <sep> message."""
    ids, pos, block, marks = [], [], [], []
    for j, option in enumerate(options, 1):
        marks.append(len(ids))
        for k, w in enumerate(["<mark>", *option]):
            pos.append(k if shared else len(ids))
            ids.append(ID[w])
            block.append(j)
    first = START if shared else len(ids)
    for k, w in enumerate(["<sep>", *words]):
        ids.append(ID[w]), pos.append(first + k), block.append(0)
    return ids, pos, block, marks


def batch(rows, shared=True, blinders=True):
    """Pad to one length. may[i, j] says whether token i may look at token j."""
    laid = [lay_out(w, o, shared) for w, o in rows]
    pad = lambda k, v: nn.utils.rnn.pad_sequence([torch.tensor(r[k]) for r in laid], True, v)  # noqa: E731
    ids, pos, block, marks = pad(0, 0), pad(1, 0), pad(2, -1), pad(3, -1)
    a, b = block[:, :, None], block[:, None, :]
    may = b >= 0
    if blinders:
        may = may & ((a == b) | (a == 0) | (b == 0))  # an option can't see its rivals
    may = may | torch.eye(ids.shape[1], dtype=bool)
    return ids, pos, may, marks


class Layer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)

    def forward(self, h, may):
        B, L, d = h.shape
        q, k, v = self.qkv(self.norm1(h)).view(B, L, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        h = h + self.out(F.scaled_dot_product_attention(q, k, v, may[:, None]).transpose(1, 2).reshape(B, L, d))
        return h + self.down(F.relu(self.up(self.norm2(h))))


class Decider(nn.Module):
    def __init__(self, d=32, layers=2, heads=2):
        super().__init__()
        self.word, self.place = nn.Embedding(len(WORDS), d), nn.Embedding(48, d)
        angle = torch.arange(48)[:, None] / 100 ** (torch.arange(0, d, 2) / d)
        self.place.weight.data = torch.stack([angle.sin(), angle.cos()], 2).flatten(1)
        self.layers = nn.ModuleList(Layer(d, heads) for _ in range(layers))
        self.norm, self.score = nn.LayerNorm(d), nn.Linear(d, 1)  # one scorer, shared by every option

    def read(self, ids, pos, may):
        h = self.word(ids) + self.place(pos)
        for layer in self.layers:
            h = layer(h, may)
        return self.norm(h)

    def forward(self, ids, pos, may, marks):
        h = self.read(ids, pos, may)
        at = h.gather(1, marks.clamp(min=0)[:, :, None].expand(-1, -1, h.shape[-1]))  # the state at each marker
        return self.score(at)[:, :, 0].masked_fill(marks < 0, -torch.inf)


def learn_words(model, steps=1500, seed=0):
    """Stage 1: guess a word from its neighbours in plain text. No menus and no labels, yet words gain meaning."""
    topic = torch.tensor([[ID[w] for part in t for w in part] for g in GROUPS.values() for t in g])
    filler = torch.tensor([ID[w] for w in FILLER])
    word = nn.Parameter(torch.randn(len(WORDS), model.word.weight.shape[1]) * 0.1)
    opt, gen = torch.optim.Adam([word], 0.02), torch.Generator().manual_seed(seed)
    for step in range(steps):
        t = torch.randint(len(topic), (1024,), generator=gen)
        text = topic[t[:, None], torch.randint(8, (1024, 7), generator=gen)]
        noise = filler[torch.randint(len(filler), text.shape, generator=gen)]
        text = torch.where(torch.rand(text.shape, generator=gen) < 0.25, noise, text)
        loss = F.cross_entropy(word[text[:, 1:]].mean(1) @ word.T, text[:, 0])
        opt.zero_grad(), loss.backward(), opt.step()
        for g in opt.param_groups:
            g["lr"] = 0.02 * (1 - step / steps)
    model.word.weight.data = F.normalize(word.data, dim=1) * 5
    return loss.item()


def example(rng, seen=True):
    """A message, a menu, the option that turned out to be right, and the most honest answer."""
    while True:
        group = rng.choice(list(GROUPS) if seen else ["desk", "mood"])
        words, truth = message(rng, "desk" if group in ("hurry", "mood") else group)
        allowed = [t for t, (names, _) in enumerate(GROUPS[group]) if (names[0] in UNSEEN) != seen]
        if truth[group] in allowed:
            picked, options = menu(rng, group, truth[group], allowed)
            return words, options, picked.index(truth[group]), best_possible(words, group, picked)


def train(model, steps, shared=True, blinders=True, pool=None, seed=1, rate=3e-3):
    """Stage 2: one right answer per menu, paid with the logarithm of the probability it got."""
    rng = random.Random(seed)
    model.word.weight.requires_grad_(False)  # keep the meanings; learn how to match them
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], rate, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.02 + 0.98 * math.cos(math.pi / 2 * s / steps) ** 2)
    for step in range(steps):
        rows = [rng.choice(pool) if pool else example(rng) for _ in range(128)]
        z = model(*batch([r[:2] for r in rows], shared, blinders))
        loss = F.cross_entropy(z, torch.tensor([r[2] for r in rows]))
        opt.zero_grad(), loss.backward(), opt.step(), plan.step()
    return loss.item()


@torch.no_grad()
def test(model, shared=True, blinders=True, seen=True, n=4000, seed=99):
    rng = random.Random(seed)
    rows = [example(rng, seen) for _ in range(n)]
    q = model(*batch([r[:2] for r in rows], shared, blinders)).softmax(-1)
    y = torch.tensor([r[2] for r in rows])
    right = (q.argmax(-1) == y).float().mean().item()
    best = sum(max(range(len(r[3])), key=r[3].__getitem__) == r[2] for r in rows) / n
    loss = -q[torch.arange(n), y].log().mean().item()
    ideal = -sum(math.log(r[3][r[2]]) for r in rows) / n
    chance = sum(1 / len(r[1]) for r in rows) / n
    return dict(
        right=round(right, 3),
        best=round(best, 3),
        loss=round(loss, 3),
        ideal=round(ideal, 3),
        chance=round(chance, 3),
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Decider()
    print("words:", learn_words(model, 900))
    train(model, 4500)
    print("menus like those in training:", test(model))
    print("options it never saw on a menu:", test(model, seen=False))
'''.strip()
        + "\n"
    )
    REAL = (
        r'''
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

NAME = "answerdotai/ModernBERT-base"  # reads both ways, 149 million numbers
tok = AutoTokenizer.from_pretrained(NAME)
MARK = tok.mask_token


class Decider(nn.Module):
    def __init__(self):
        super().__init__()
        self.reader = AutoModel.from_pretrained(NAME)
        d = self.reader.config.hidden_size
        self.score = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, questions, menus, messages):
        # Menu first, message last: if the text is too long, only the message gets cut.
        head = [f"{q} " + " ".join(f"{MARK} {o}" for o in m) for q, m in zip(questions, menus)]
        body = [t.replace(MARK, " ") for t in messages]  # a message must not smuggle in a marker
        x = tok(head, body, truncation="only_second", max_length=512, padding=True, return_tensors="pt")
        h = self.reader(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).last_hidden_state
        states = [h[i][x["input_ids"][i] == tok.mask_token_id] for i in range(len(menus))]  # one row per option
        z = [self.score(s)[:, 0] for s in states]
        return nn.utils.rnn.pad_sequence(z, batch_first=True, padding_value=-torch.inf)


def loss_of(z, target):
    """target: probabilities, e.g. how often a slow, careful model gave each answer."""
    logq = z.log_softmax(-1).masked_fill(z.isinf(), 0)
    return -(target * logq).sum(-1).mean()


def train(model, batches, rate=2e-5):
    new = [p for n, p in model.named_parameters() if n.startswith("score")]
    old = [p for n, p in model.named_parameters() if n.startswith("reader")]
    opt = torch.optim.AdamW([{"params": old, "lr": rate}, {"params": new, "lr": 10 * rate}])
    for questions, menus, messages, target in batches:
        loss = loss_of(model(questions, menus, messages), target)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return loss.item()


def temperature(z, y):
    """One number, fitted on decisions the model was NOT trained on."""
    grid = torch.logspace(-1, 1, 200)
    return min(grid, key=lambda t: F.cross_entropy(z / t, y).item()).item()
'''.strip()
        + "\n"
    )
    return CODE, REAL


@app.cell(hide_code=True)
def _(CODE, REAL):
    def _show(*starts):
        blocks = CODE.split("\n\n\n")
        return (
            "```python\n" + "\n\n\n".join(b.strip("\n") for s in starts for b in blocks if b.lstrip("\n").startswith(s)) + "\n```"
        )

    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Layout": mo.vstack(
                        [
                            mo.md("One row of tokens with shared positions, and the blinders from section 3."),
                            mo.md(_show("def lay_out", "def batch")),
                        ]
                    ),
                    "Model": mo.vstack(
                        [
                            mo.md(
                                "An ordinary transformer that reads both ways. Only the last three lines make it a decision model."
                            ),
                            mo.md(_show("class Layer", "class Decider")),
                        ]
                    ),
                    "Stage 1: words": mo.vstack(
                        [
                            mo.md(
                                "Words get meaning from plain text, without menus or answers. **Skip this and the model stays at guessing**, on every menu."
                            ),
                            mo.md(_show("def learn_words")),
                        ]
                    ),
                    "Stage 2: decisions": mo.vstack(
                        [
                            mo.md(
                                "Many different menus, paid with the logarithm. `cross_entropy` is softmax followed by minus the logarithm."
                            ),
                            mo.md(_show("def example", "def train")),
                        ]
                    ),
                    "With a real language model": mo.vstack(
                        [
                            mo.md(
                                "The same design on ModernBERT, which has already read billions of words. Bring your own messages, menus and answers."
                            ),
                            mo.md("```python\n" + REAL + "```"),
                        ]
                    ),
                }
            ),
            mo.hstack(
                [
                    mo.download(CODE.encode(), "decide.py", label="decide.py (trains in about 5 minutes on a laptop)"),
                    mo.download(REAL.encode(), "decide_real.py", label="decide_real.py"),
                ],
                justify="start",
                wrap=True,
            ),
            mo.accordion(
                {
                    "The recipe in seven steps, and what each step is for": mo.md(r"""
                    | Step | Purpose |
                    | --- | --- |
                    | 1. Write the menu, with a sentence per option | the text **is** the row of weights |
                    | 2. Collect messages with answers, or ask a slow model several times | the share of each answer becomes the target |
                    | 3. Take a model that already reads | new options work only because their words have meaning |
                    | 4. Shuffle the menu in every example, or use shared positions and blinders | the place on the menu must not matter |
                    | 5. Train with the logarithm | honest probabilities |
                    | 6. Fit the temperature on fresh examples | repairs over-confidence |
                    | 7. Set the threshold $1 - s$ and pass on the rest | mistakes cost money, so does asking |

                    Add “none of these” as an option, with examples, if messages can fit nothing on the menu. Otherwise the shares still add up to 100% among wrong answers.
                    """)
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(NETS):
    # Four desks that never appeared on a menu during training.
    NEW = ["card", "pet", "music", "gift"]
    _net = unpack(NETS["words"]) | unpack(NETS["shared"])
    _test, _y = desk_messages(NEW, 2000, 1)
    _vectors = _net["word.weight"] / 5
    _which = [[t[0][0] for t in GROUPS["desk"]].index(n) for n in NEW]

    def _grade(p):
        return {"right": float((p.argmax(1) == _y).mean()), "loss": float(-np.log(p[np.arange(len(_y)), _y] + 1e-12).mean())}

    race = {
        "decision": _grade(
            softmax(
                np.concatenate(
                    [scores(_net, [(w, [TOPICS[n][0] for n in NEW]) for w in _test[i : i + 250]]) for i in range(0, 2000, 250)]
                )
            )
        ),
        "best": _grade(np.array([best_possible(w, "desk", _which) for w in _test])),
        "nearest": _grade(
            softmax(count_words(_test) @ _vectors @ np.array([_vectors[[ID[w] for w in TOPICS[n][0]]].sum(0) for n in NEW]).T)
        ),
    }
    _rows = []
    for _n in (8, 16, 32, 100, 300, 1000, 3000):
        for _kind, _table in (("classic, counting words", np.eye(len(ID))), ("classic, on word vectors", _vectors)):
            _got = []
            for _seed in range(3):
                _w, _l = desk_messages(NEW, _n, 100 + _seed)
                _fit = fit_classic(count_words(_w) @ _table, _l, 4, 200)
                _got.append(_grade(softmax(np.c_[count_words(_test) @ _table, np.ones(len(_test))] @ _fit)))
            _rows.append((_n, _kind, *(np.mean([g[k] for g in _got]) for k in ("right", "loss"))))
    race["classic"] = pd.DataFrame(_rows, columns=["examples", "model", "right", "loss"])
    return (race,)


@app.cell(hide_code=True)
def _():
    measure = mo.ui.radio(
        {"right answers": "right", "honesty (average −ln p, lower is better)": "loss"},
        value="right answers",
        inline=True,
        label="Compare",
    )
    return (measure,)


@app.cell(hide_code=True)
def _(measure, race):
    _k = measure.value
    _names = ["classic, counting words", "classic, on word vectors", "decision model, 0 examples", "best possible"]
    _flat = pd.DataFrame(
        [(x, m, race[r][_k]) for m, r in ((_names[2], "decision"), (_names[3], "best")) for x in (8, 3000)],
        columns=["examples", "model", _k],
    )
    _y = alt.Y(
        f"{_k}:Q",
        title=None,
        scale=alt.Scale(domain=[0.2, 0.8] if _k == "right" else [0.4, 2.4]),
        axis=alt.Axis(format="%" if _k == "right" else ".1f"),
    )
    _x = alt.X(
        "examples:Q",
        title="labelled examples of the four new desks",
        scale=alt.Scale(type="log", domain=[7, 3400], nice=False),
        axis=alt.Axis(values=[8, 16, 32, 100, 300, 1000, 3000], format=","),
    )
    _color = alt.Color(
        "model:N",
        title=None,
        scale=alt.Scale(domain=_names, range=[GREY, BLUE, VIOLET, GREEN]),
        legend=alt.Legend(orient="top", columns=2, labelLimit=260),
    )
    _tips = ["model", "examples", alt.Tooltip(f"{_k}:Q", format=".0%" if _k == "right" else ".2f")]
    _a = alt.Chart(race["classic"]).mark_line(point=True, strokeWidth=2.5).encode(x=_x, y=_y, color=_color, tooltip=_tips)
    _b = (
        alt.Chart(_flat[_flat.model == _names[2]])
        .mark_line(strokeDash=[7, 4], strokeWidth=3)
        .encode(x=_x, y=_y, color=_color, tooltip=_tips)
    )
    _g = (
        alt.Chart(_flat[_flat.model == _names[3]])
        .mark_line(strokeWidth=9, opacity=0.35)
        .encode(x=_x, y=_y, color=_color, tooltip=_tips)
    )
    _d, _t, _c = race["decision"], race["best"], race["classic"].set_index(["model", "examples"])
    mo.vstack(
        [
            mo.md(
                "### The race: four desks no model was trained to choose\n**card, pet, music, gift.** The classic models learn from examples of these desks. The decision model gets none, only the menu."
            ),
            measure,
            (_g + _a + _b).properties(height=270, width="container"),
            mo.md(
                f"With no examples the decision model is right **{_d['right']:.0%}** of the time (best possible: {_t['right']:.0%}). "
                f"Counting words catches up between 1,000 and 3,000 examples ({_c.loc[(_names[0], 3000), 'right']:.0%}), on word vectors by about 1,000. From then on the classic model is as good, at a tiny fraction of the work."
            ),
            mo.callout(
                mo.md(
                    f"**A fair warning.** In this toy, simply multiplying the average word vectors of message and option, with no training on decisions, is right {race['nearest']['right']:.0%} of the time. "
                    "The words here carry all the meaning, with no *not* and no grammar. Always try the simple method first."
                ),
                kind="warn",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("### Which one should you use?"),
            mo.md(r"""
            | | Classic classifier | System 1 decision model | Chatbot, thinking aloud |
            | --- | --- | --- | --- |
            | Last step | softmax over classes | softmax over the menu | softmax over all words, again and again |
            | Where a class lives | a learned row | the option's text | the instructions |
            | New class | new examples, new training | edit the menu | edit the instructions |
            | Always a valid answer | yes | yes | not without extra checks |
            | Work per answer | tiny | one pass | one pass per word written |
            | Honest probabilities | if trained and checked | if trained and checked | hard to read off |
            | Long calculations | no | no | better |
            | Choose it when | classes are fixed and examples plentiful | menus change, or examples are few | the case is rare, hard or costly |
            """),
            mo.accordion(
                {
                    "Which classic models?": mo.md(r"""
                    **Logistic (softmax) regression, neural networks and boosted trees** all learn one score per class and finish with softmax. They differ in how they get from input to score, not in the limits above.
                    For tables of numbers, such as prices and ages, they are usually the better start: a decision model earns its keep on **text**.
                    """),
                    "How do the published models do?": mo.md(r"""
                    | Test | Laya | Jev |
                    | --- | --- | --- |
                    | Typed decisions, 2,000 questions | 77% | 73% |
                    | Bank messages, over 70 options | 43% | 87% |
                    | Average gap between claim and truth | 8% | 25% |

                    As reported by Laya's authors, who took Jev's numbers from others, so the conditions differ. The second row shows a real limit: Laya shares a fixed space among all options, so 77 of them get about 3 tokens each.
                    """),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def decide(scores, menu, temperature, price):
            # scores: one number per option. A mistake costs 1, asking System 2 costs price.
            # Return the chosen option, or "ask" if the confidence is too low.
            p = np.exp(np.array(scores))
            p = p / p.sum()
            return menu[p.argmax()]
        """).strip(),
        language="python",
        debounce=True,
    )
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _menu = ["parcel", "refund", "login"]
    _calls = [
        ([3.0, 1.0, 0.0], _menu, 1.0, 0.3),
        ([1.0, 0.9, 0.8], _menu, 1.0, 0.3),
        ([3.0, 1.0, 0.0], _menu, 4.0, 0.3),
        ([990.0, 1000.0, 0.0], _menu, 1.0, 0.3),
    ]
    try:
        with np.errstate(all="ignore"):
            _got = run_reader_code(editor.value, "decide", _calls)
        _good = [
            (_got[0] == "parcel", "a clear case is answered"),
            (_got[1] == "ask", "a close race goes to System 2"),
            (_got[2] == "ask", "the temperature is used: at T = 4 the clear case isn't clear any more"),
            (_got[3] == "refund", "a score of 1000 doesn't break it (subtract the largest score first)"),
        ]
        _ok = all(g for g, _ in _good)
        _say = ("**All right.**" if _ok else "**Not yet.**") + "\n\n" + "\n".join(f"- {'✓' if g else '✗'} {t}" for g, t in _good)
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        _ok, _say = False, f"{type(error).__name__}: {error}"
    mo.vstack(
        [
            mo.md("## Your turn\nFinish the last step of a decision model. Click outside the box to test it."),
            editor,
            mo.callout(mo.md(_say), kind="success" if _ok else "warn"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What is the cause?",
            left=[
                "Every option gets exactly the same score",
                "Reordering the menu changes the answer",
                "It says 99% but is right 70% of the time",
                "A new option is never chosen, on any message",
                "New options get random answers",
            ],
            right=[
                "shared positions without blinders",
                "options sit at running positions",
                "trained too long, temperature not refitted",
                "a classic classifier without a row for it",
                "the words never got a meaning",
            ],
            correct_matches={0: 0, 1: 1, 2: 2, 3: 3, 4: 4},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Sources and limits": mo.md("""
            - The name and the product: [TypeSafe on System One models and Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev).
            - The open model followed here: [Laya's model card](https://huggingface.co/convaiinnovations/laya) and [code](https://github.com/NandhaKishorM/laya).
            - Reading labels and text together: [GLiClass](https://arxiv.org/abs/2508.07662). The encoder: [ModernBERT](https://arxiv.org/abs/2412.13663).
            - Temperature and calibration: [Guo et al.](https://arxiv.org/abs/1706.04599). From slow to fast: [Distilling System 2 into System 1](https://arxiv.org/abs/2407.06023).

            **Limits.** All messages are invented, and their words fall into tidy topics, so the best possible answer is known. The toy has 24,000 numbers and a vocabulary of 180 words on this page;
            it also practised on 576 nonsense topics, to see many menus. Real messages have grammar, irony and surprises: test on your own data. `decide_real.py` was only tried briefly, on a small encoder, not trained to a useful level.
            """)
        }
    )
    return


if __name__ == "__main__":
    app.run()
