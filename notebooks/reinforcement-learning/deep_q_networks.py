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
# title = "Deep Q-networks"
# summary = "Train a small DQN live beside a canal, remove its safety parts, and see which tricks repair it and when they fail."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Deep Q-networks")

with app.setup:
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

    # One meaning per colour, everywhere: blue = what the learner claims (off-policy), orange = on-policy,
    # violet = the frozen copy or second judge, green = the truth and rewards, red = too high.
    BLUE, ORANGE, VIOLET, GREEN, RED = "#257de0", "#e8650a", "#8b5cf6", "#0f9d76", "#e5383b"

    # 40 training runs per setting, measured with the engine above: how often the
    # best-looking route works in the second half of training, and the network's highest claim.
    AVERAGES = {
        "m1f0": {"works": 0.64, "peak": 1.33, "worst": 4},
        "random0": {"works": 0.71, "peak": 1.03, "worst": 1.3},
        "slips1": {"works": 1.0, "peak": 1.12, "worst": 1.2},
        "plain": {"works": 0.81, "peak": 1.02, "worst": 1.4},
        "priority": {"works": 0.73, "peak": 1.03, "worst": 1.8},
        "all": {"works": 0.49, "peak": 1.05, "worst": 1.2},
        "steps+tips": {"works": 0.31, "peak": 0.7, "worst": 1.4},
        "three+tips": {"works": 0.42, "peak": 1.09, "worst": 1.4},
        "m0f1": {"works": 0.23, "peak": 1.06, "worst": 1.7},
        "random1": {"works": 0.25, "peak": 1.02, "worst": 1.1},
        "careful0": {"works": 0.0, "peak": 1.07, "worst": 1.4},
        "double": {"works": 0.84, "peak": 1.03, "worst": 1.2},
        "dueling": {"works": 0.83, "peak": 1.02, "worst": 1.3},
        "plain+tips": {"works": 0.24, "peak": 1.06, "worst": 1.3},
        "priority+tips": {"works": 0.19, "peak": 1.07, "worst": 1.7},
        "all+tips": {"works": 0.38, "peak": 1.05, "worst": 1.4},
        "m0f0": {"works": 0.45, "peak": 2.16, "worst": 14.3},
        "slips0": {"works": 0.51, "peak": 1.03, "worst": 2.5},
        "careful1": {"works": 1.0, "peak": 1.1, "worst": 1.8},
        "steps": {"works": 0.48, "peak": 1.04, "worst": 1.1},
        "three": {"works": 0.73, "peak": 1.04, "worst": 1.2},
        "double+tips": {"works": 0.32, "peak": 1.06, "worst": 1.4},
        "dueling+tips": {"works": 0.27, "peak": 1.09, "worst": 1.5},
    }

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
    const C = { off: "#257de0", on: "#e8650a", frozen: "#8b5cf6", good: "#0f9d76", bad: "#e5383b" };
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
    .bd .handle:focus { outline: 2px solid #257de0; outline-offset: 2px; }
    .bd .knobs { display: flex; flex-wrap: wrap; gap: 6px 22px; margin: 4px 0 8px; }
    .bd .knobs label { display: flex; align-items: center; gap: 7px; }
    .bd .knobs input { width: 120px; accent-color: #257de0; }
    .bd .knobs b { min-width: 44px; font-variant-numeric: tabular-nums; }
    .bd button { font: inherit; color: inherit; background: none; cursor: pointer;
      border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .bd button[aria-pressed=true] { background: #257de033; border-color: #257de0; }
    .bd button:disabled { opacity: .35; cursor: default; }
    .bd .bar { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 8px; align-items: center; }
    .bd .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; max-width: 740px; }
    .bd .pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 6px 26px; max-width: 760px; align-items: start; }
    .bd .title { font-weight: 700; margin: 4px 0; }
    .bd .bar > span:first-child { min-width: 92px; }
    .bd .go { border-color: #257de0; background: #257de022; font-weight: 600; }
    .bd .mean { border-left: 3px solid #8a8f98; padding-left: 10px; min-height: 0; }
    .bd .box { fill: light-dark(#fff, #181c1a); }
    """

    # The world, exact values, and the network with its training: runs in the page.
    ENGINE = r"""
    // The canal: 8 x 5 cells. The bottom row is water, except the start (left) and the door (right).
    const W = 8, H = 5, N = W * H, START = 0, DOOR = W - 1, GAMMA = 0.9;
    const MOVES = [[0, 1], [1, 0], [0, -1], [-1, 0]];
    const wet = s => s > START && s < DOOR;
    const NEXT = [], REWARD = [], OVER = [];
    for (let s = 0; s < N; s++) MOVES.forEach(([dx, dy], a) => {
      const x = Math.min(Math.max(s % W + dx, 0), W - 1), y = Math.min(Math.max(Math.floor(s / W) + dy, 0), H - 1), t = y * W + x;
      NEXT.push(t); REWARD.push(t === DOOR ? 1 : wet(t) ? -1 : 0); OVER.push(t === DOOR || wet(t));
    });
    const LAND = [...Array(N).keys()].filter(s => s !== DOOR && !wet(s));
    const best = q => { let k = 0; for (let a = 1; a < q.length; a++) if (q[a] > q[k]) k = a; return k; };
    // Exact values. slip: how often the next step is random. mix 0: expects the best next step; mix 1: expects the walker's own next step.
    const solve = (slip, own, rounds = 400) => {
      const q = new Float64Array(4 * N);
      for (let round = 0; round < rounds; round++) {
        const v = LAND.map(s => { const row = q.slice(4 * s, 4 * s + 4), m = Math.max(...row); return own ? (1 - slip) * m + slip * (row[0] + row[1] + row[2] + row[3]) / 4 : m; });
        const at = new Float64Array(N); LAND.forEach((s, i) => { at[s] = v[i]; });
        for (const s of LAND) for (let a = 0; a < 4; a++) { const i = 4 * s + a; q[i] = REWARD[i] + (OVER[i] ? 0 : GAMMA * at[NEXT[i]]); }
      }
      return q;
    };
    // What a route really earns when the walker slips.
    const worth = (q, slip, rounds = 400) => {
      let v = new Float64Array(N);
      for (let round = 0; round < rounds; round++) {
        const u = new Float64Array(N);
        for (const s of LAND) { const k = best(q.slice(4 * s, 4 * s + 4)); for (let a = 0; a < 4; a++) { const i = 4 * s + a; u[s] += ((a === k ? 1 - slip : 0) + slip / 4) * (REWARD[i] + (OVER[i] ? 0 : GAMMA * v[NEXT[i]])); } }
        v = u;
      }
      return v[START];
    };
    const walk = q => {
      const cells = [START]; let s = START, won = 0;
      for (let k = 0; k < 40; k++) { const i = 4 * s + best(q.slice(4 * s, 4 * s + 4)); s = NEXT[i]; cells.push(s); if (OVER[i]) { won = REWARD[i]; break; } }
      return { cells, won };
    };
    const dice = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    const bell = roll => Math.sqrt(-2 * Math.log(1 - roll())) * Math.cos(2 * Math.PI * roll());

    // The network: column and row in, 32 units, 32 units, one value per action out.
    const INPUTS = 1 + W + H, UNITS = 32;
    class Network {
      constructor(roll, dueling) {
        this.outs = dueling ? 5 : 4; this.dueling = dueling; this.sizes = [[UNITS, INPUTS], [UNITS, UNITS], [this.outs, UNITS]]; this.t = 0;
        this.w = this.sizes.map(([a, b], i) => Float64Array.from({ length: a * b }, () => bell(roll) * Math.sqrt(2 / b) * (i === 2 ? 0.3 : 1)));
        [this.g, this.m, this.v] = [0, 1, 2].map(() => this.w.map(w => new Float64Array(w.length)));
      }
      copy() { return this.w.map(w => w.slice()); }
      values(s, w = this.w, keep = {}) {
        const [w0, w1, w2] = w, on = [0, 1 + s % W, 1 + W + Math.floor(s / W)], h1 = new Float64Array(UNITS), h2 = new Float64Array(UNITS), out = new Float64Array(this.outs);
        for (let i = 0; i < UNITS; i++) h1[i] = Math.max(0, w0[i * INPUTS] + w0[i * INPUTS + on[1]] + w0[i * INPUTS + on[2]]);
        h1[UNITS - 1] = 1;
        for (let i = 0; i < UNITS; i++) { let z = 0; const row = i * UNITS; for (let j = 0; j < UNITS; j++) z += w1[row + j] * h1[j]; h2[i] = z > 0 ? z : 0; }
        h2[UNITS - 1] = 1;
        for (let i = 0; i < this.outs; i++) { let z = 0; const row = i * UNITS; for (let j = 0; j < UNITS; j++) z += w2[row + j] * h2[j]; out[i] = z; }
        Object.assign(keep, { on, h1, h2 });
        if (!this.dueling) return out;
        const mean = (out[0] + out[1] + out[2] + out[3]) / 4;
        return [0, 1, 2, 3].map(a => out[4] + out[a] - mean);
      }
      // Add one example's slopes; push[a] is how much the error grows with the value of action a.
      learn({ on, h1, h2 }, push) {
        const [g0, g1, g2] = this.g, [, w1, w2] = this.w, e2 = new Float64Array(UNITS), e1 = new Float64Array(UNITS);
        if (this.dueling) { const sum = push[0] + push[1] + push[2] + push[3]; push = [...push.map(p => p - sum / 4), sum]; }
        for (let i = 0; i < this.outs; i++) { const p = push[i], row = i * UNITS; if (p) for (let j = 0; j < UNITS; j++) { g2[row + j] += p * h2[j]; e2[j] += p * w2[row + j]; } }
        e2[UNITS - 1] = 0;
        for (let i = 0; i < UNITS; i++) { const p = e2[i], row = i * UNITS; if (h2[i] > 0 && p) for (let j = 0; j < UNITS; j++) { g1[row + j] += p * h1[j]; e1[j] += p * w1[row + j]; } }
        e1[UNITS - 1] = 0;
        for (let i = 0; i < UNITS; i++) if (h1[i] > 0) { const row = i * INPUTS; g0[row] += e1[i]; g0[row + on[1]] += e1[i]; g0[row + on[2]] += e1[i]; }
      }
      step(rate) { // Adam
        this.t++; const a = 1 - 0.9 ** this.t, b = 1 - 0.999 ** this.t;
        this.w.forEach((w, k) => { const g = this.g[k], m = this.m[k], v = this.v[k]; for (let i = 0; i < w.length; i++) { const d = g[i], p = m[i] += 0.1 * (d - m[i]), u = v[i] += 0.001 * (d * d - v[i]); w[i] -= rate * (p / a) / (Math.sqrt(u / b) + 1e-6); g[i] = 0; } });
      }
    }
    const PLAIN = { memory: true, frozen: true, double: false, steps: 1, priority: false, dueling: false, tips: 0, log: "", careful: false };
    const BATCH = 32, LENGTH = 4000;
    class Run {
      constructor(options, seed = 1) {
        this.o = { ...PLAIN, ...options }; this.roll = dice(seed * 7919); this.net = new Network(this.roll, this.o.dueling); this.target = this.net.copy();
        this.t = 0; this.store = []; this.s = START; this.age = 0; this.recent = []; this.history = []; this.old = [];
        if (this.o.log) this.read();
      }
      read() { // offline: 3000 steps written by somebody else, and never one more
        const route = solve(0.3, true), slip = { random: 1, careful: 0, slips: 0.3 }[this.o.log]; let s = START, age = 0;
        while (this.store.length < 3000) {
          const a = this.roll() < slip ? Math.floor(this.roll() * 4) : best(route.slice(4 * s, 4 * s + 4)), i = 4 * s + a;
          this.store.push({ s, a, r: REWARD[i], next: NEXT[i], over: OVER[i], far: GAMMA, p: 1 }); age++;
          if (OVER[i] || age >= 60) { s = START; age = 0; } else s = NEXT[i];
        }
      }
      act() {
        const wild = Math.max(0.1, 1 - 0.9 * this.t / (0.4 * LENGTH));
        const a = this.roll() < wild ? Math.floor(this.roll() * 4) : best(this.net.values(this.s)), i = 4 * this.s + a;
        this.age++; const over = OVER[i], cut = !over && this.age >= 60;
        this.recent.push({ s: this.s, a, r: REWARD[i] + (this.o.tips ? this.o.tips * bell(this.roll) : 0), next: NEXT[i], over });
        const flush = over || cut, n = this.o.steps;
        while (this.recent.length >= n || (flush && this.recent.length)) {
          let r = 0, far = 1; const part = this.recent.slice(0, n), last = part[part.length - 1];
          for (const e of part) { r += far * e.r; far *= GAMMA; }
          let p = 1; if (this.o.priority && this.store.length) { p = 1e-3; for (const e of this.store) if (e.p > p) p = e.p; }
          this.store.push({ s: part[0].s, a: part[0].a, r, next: last.next, over: last.over, far, p }); this.recent.shift();
        }
        this.s = flush ? START : NEXT[i]; if (flush) this.age = 0;
        if (!this.o.memory) while (this.store.length > BATCH) this.store.shift();
      }
      pick() {
        const n = this.store.length; if (!this.o.memory && !this.o.log) return this.store.map(e => [e, 1]);
        if (!this.o.priority) return Array.from({ length: BATCH }, () => [this.store[Math.floor(this.roll() * n)], 1]);
        let total = 0; const sums = this.store.map(e => total += (e.p + 1e-3) ** 0.6);
        const out = Array.from({ length: BATCH }, () => { const u = this.roll() * total; let lo = 0, hi = n - 1; while (lo < hi) { const m = lo + hi >> 1; if (sums[m] > u) hi = m; else lo = m + 1; } const e = this.store[lo]; return [e, ((e.p + 1e-3) ** 0.6 / total * n) ** -0.6]; });
        const top = Math.max(...out.map(([, w]) => w)); return out.map(([e, w]) => [e, w / top]);
      }
      step() {
        const { o, net } = this, lr = 0.002; if (!o.log) this.act();
        if (this.store.length >= (o.memory ? 200 : BATCH) || o.log) {
          const batch = this.pick(), now = [], keeps = [];
          const see = s => now[s] ??= net.values(s, net.w, keeps[s] = {}); // each cell once: its values stay the same within a step
          const later = o.frozen ? s => this.old[s] ??= net.values(s, this.target) : see;
          const goals = batch.map(([e]) => { if (e.over) return e.r; const q = later(e.next); return e.r + e.far * (o.double ? q[best(see(e.next))] : Math.max(...q)); });
          batch.forEach(([e, weight], k) => {
            const q = see(e.s), miss = q[e.a] - goals[k], push = [0, 0, 0, 0]; e.p = Math.abs(miss);
            push[e.a] = Math.min(1, Math.max(-1, miss)) * weight / batch.length;
            if (o.careful) { const top = Math.max(...q), z = [0, 1, 2, 3].map(a => Math.exp(q[a] - top)), sum = z[0] + z[1] + z[2] + z[3]; for (let a = 0; a < 4; a++) push[a] += 0.1 * (z[a] / sum - (a === e.a)) / batch.length; }
            net.learn(keeps[e.s], push);
          });
          net.step(lr);
        }
        if (o.frozen && this.t % 100 === 0) { this.target = net.copy(); this.old = []; }
        this.t++;
        if (this.t % 100 === 0) { const q = this.table(), top = Math.max(...LAND.flatMap(s => [...q.slice(4 * s, 4 * s + 4)])), w = walk(q); this.history.push({ t: this.t, top, won: w.won, length: w.cells.length - 1 }); }
      }
      table() { const q = new Float64Array(4 * N); for (const s of LAND) q.set(this.net.values(s), 4 * s); return q; }
    }
    """

    # The canal as a drawing: colour and number say what the best action in a cell is thought to be worth.
    BOARD = r"""
    const board = color => {
      const S = 44, svg = make("svg", { viewBox: `0 0 ${8 * S + 4} ${5 * S + 26}` }); svg.style.maxWidth = "360px";
      const show = (q, cells) => {
        svg.replaceChildren(); const X = s => 2 + S * (s % W), Y = s => 2 + S * (H - 1 - Math.floor(s / W));
        const cell = s => { const row = q.slice(4 * s, 4 * s + 4), v = Math.max(...row); return { row, v, land: s !== DOOR && !wet(s), odd: v > 1.05 }; };
        for (let s = 0; s < N; s++) {
          const { v, land, odd } = cell(s);
          svg.append(make("rect", { x: X(s) + 1, y: Y(s) + 1, width: S - 2, height: S - 2, rx: 5, fill: !land ? (s === DOOR ? C.good : "#38bdf8") : odd ? C.bad : v >= 0 ? C.good : "#8a8f98", "fill-opacity": !land ? (s === DOOR ? .9 : .35) : odd ? .55 : v >= 0 ? .06 + .5 * Math.min(1, v) : Math.min(.5, .1 - .4 * v) }));
        }
        for (let s = 0; s < N; s++) {
          const { row, v, land } = cell(s);
          if (!land) { svg.append(make("text", { x: X(s) + S / 2, y: Y(s) + S / 2 + 5, "text-anchor": "middle" }, s === DOOR ? "door" : "≈")); if (s === DOOR) svg.lastChild.style.cssText = "fill:#fff;font-weight:700"; continue; }
          const flat = row.every(x => Math.abs(x - row[0]) < 1e-9), a = best(row); svg.append(make("text", { x: X(s) + S / 2, y: Y(s) + 17, "text-anchor": "middle" }, flat && !v ? "" : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2).replace("-", "−").replace("−0.00", "0.00")));
          if (!flat) svg.append(make("path", { d: "M-6 0H5M1 -4L6 0L1 4", fill: "none", stroke: "currentColor", "stroke-opacity": .55, "stroke-width": 1.8, transform: `translate(${X(s) + S / 2} ${Y(s) + 31}) rotate(${[-90, 0, 90, 180][a]})` }));
        }
        if (cells.length) svg.insertBefore(make("polyline", { points: cells.map(s => `${X(s) + S / 2},${Y(s) + S / 2}`).join(" "), fill: "none", stroke: color, "stroke-width": 5, "stroke-opacity": .55, "stroke-linejoin": "round", "stroke-linecap": "round" }), svg.querySelector("text, path"));
        svg.append(make("text", { x: X(0) + S / 2, y: 5 * S + 20, "text-anchor": "middle" }, "start"), make("text", { x: X(3) + S, y: 5 * S + 20, "text-anchor": "middle" }, "water: −1"), make("text", { x: X(7) + S / 2, y: 5 * S + 20, "text-anchor": "middle" }, "+1"));
      };
      return { svg, show };
    };
    """


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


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


@app.class_definition(hide_code=True)
class Walkers(anywidget.AnyWidget):
    """Two learners, the same steps: exact values and routes for any number of slips."""

    _esm = (
        BASE
        + ENGINE
        + BOARD
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd"; el.append(root);
      const [box, sync] = knobs(model, [["slip", "Pip slips", 0, 0.6, 0.05, v => `${Math.round(v * 100)}% of steps`]]);
      const who = button("", () => { model.set("stranger", !model.get("stranger")); model.save_changes(); }), row = document.createElement("div"); row.className = "pair"; box.append(who); root.append(box, row);
      const plain = v => v.toFixed(2).replace("-", "−");
      const sides = [["Off-policy: “then I'd take the best step”", C.off, false], ["On-policy: “then whatever the walker does”", C.on, true]].map(([title, color, own]) => {
        const div = document.createElement("div"), h = document.createElement("div"), say = document.createElement("div"), b = board(color); h.className = "title"; h.textContent = title; h.style.color = color; say.className = "say"; div.append(h, b.svg, say); row.append(div); return { own, b, say };
      });
      const draw = () => {
        sync(); const slip = model.get("slip"), stranger = model.get("stranger");
        who.textContent = stranger ? "The steps come from: a random walker" : "The steps come from: Pip"; who.setAttribute("aria-pressed", stranger);
        for (const { own, b, say } of sides) {
          const q = solve(stranger ? 1 : slip, own, 150), w = walk(q); b.show(q, w.cells);
          say.innerHTML = (w.won === 1 ? `Reaches the door in <b>${w.cells.length - 1}</b> steps.` : "This route <b>never reaches the door</b>, except by a lucky slip.") + `<br>Earns on average <b>${plain(worth(q, slip, 150))}</b> with these slips, <b>${plain(worth(q, 0, 150))}</b> without any.`;
        }
      };
      return listen(model, ["slip", "stranger"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    slip = traitlets.Float(0.2).tag(sync=True)
    stranger = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Chase(anywidget.AnyWidget):
    """One weight, two cells: the target moves whenever the guess does."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd"; const bar = document.createElement("div"), sw = document.createElement("div"), say = document.createElement("div"); bar.className = sw.className = "bar"; say.className = "say";
      const svg = make("svg", { viewBox: "0 0 740 250" }); root.append(sw, bar, svg, say); el.append(root);
      const G = 0.9, RATE = 0.1; let v, copy, t, past;
      const reset = () => { v = [1, 2]; copy = 2; t = 0; past = [[1, 1.8]]; draw(); };
      const flags = { table: "Separate numbers (a table)", real: "Real rewards, no guesses", both: "Learn from cell 2 as well", frozen: "Frozen copy (new every 25)" }, on = {};
      const toggles = Object.entries(flags).map(([k, text]) => { const b = button(text, () => { on[k] = !on[k]; b.setAttribute("aria-pressed", !!on[k]); reset(); }); b.setAttribute("aria-pressed", false); sw.append(b); return b; });
      const goal = () => on.real ? 0 : G * (on.frozen ? copy : v[1]);
      const update = () => {
        if (on.frozen && t % 25 === 0) copy = v[1];
        const miss = goal() - v[0];
        if (on.table) { v[0] += RATE * miss; if (on.both) v[1] += RATE * (0 - v[1]); }
        else { let w = v[0], dw = RATE * miss; if (on.both) dw += RATE * 2 * (0 - 2 * w); w += dw; v = [w, 2 * w]; }
        t++; past.push([v[0], goal()]);
      };
      bar.append(button("One update", () => { if (t < 200) update(); draw(); }), button("25 updates", () => { for (let i = 0; i < 25 && t < 200; i++) update(); draw(); }), button("Start again", reset));
      const draw = () => {
        svg.replaceChildren(); const cell = (x, name, value, color) => { svg.append(make("rect", { x, y: 60, width: 96, height: 70, rx: 8, fill: color, "fill-opacity": .16, stroke: color }), make("text", { x: x + 48, y: 50, "text-anchor": "middle" }, name), make("text", { x: x + 48, y: 101, "text-anchor": "middle", class: "big" }, Math.abs(value) >= 1000 ? value.toExponential(1) : value.toFixed(2))); };
        cell(20, "Cell 1 says", v[0], C.off); cell(190, "Cell 2 says", v[1], C.off);
        svg.append(make("line", { x1: 120, x2: 182, y1: 95, y2: 95, class: "axis" }), make("path", { d: "M182 90l8 5-8 5z", fill: "#8a8f98" }), make("text", { x: 153, y: 86, "text-anchor": "middle" }, "one step"), make("text", { x: 20, y: 160 }, on.table ? "two separate numbers" : "both come from one weight w: cell 1 = w, cell 2 = 2w"), make("text", { x: 20, y: 184 }, `target for cell 1: ${on.real ? "0, the reward that really came" : `0.9 × ${on.frozen ? "the frozen " : ""}cell 2 = ${goal() >= 1000 ? goal().toExponential(1) : goal().toFixed(2)}`}`), make("text", { x: 20, y: 208 }, "truth: 0 everywhere, there is no reward here"));
        const top = Math.max(4, ...past.flat()) * 1.05, X = i => 385 + 330 * i / Math.max(50, t), Y = y => 215 - 185 * Math.max(0, y) / top;
        svg.append(make("line", { x1: 385, x2: 715, y1: 215, y2: 215, class: "axis" }), make("text", { x: 385, y: 235 }, "0"), make("text", { x: 715, y: 235, "text-anchor": "end" }, `${Math.max(50, t)} updates`), make("text", { x: 380, y: 34, "text-anchor": "end" }, top > 1000 ? top.toExponential(0) : top.toFixed(0)));
        [[1, on.frozen ? C.frozen : C.bad, "target"], [0, C.off, "cell 1"]].forEach(([k, color, name], i) => { svg.append(make("polyline", { points: path(past.map((p, j) => [X(j), Y(p[k])])), fill: "none", stroke: color, "stroke-width": 2.5 }), make("line", { x1: 400 + 90 * i, x2: 416 + 90 * i, y1: 16, y2: 16, stroke: color, "stroke-width": 3 }), make("text", { x: 421 + 90 * i, y: 20 }, name)); });
        const calm = on.table || on.real || on.both;
        say.innerHTML = t === 0 ? "Press <b>25 updates</b> a few times." : calm ? (on.table && !on.real ? (on.both ? "Calm: with separate numbers, cell 2 learns the truth and cell 1 follows it." : "Calm, though not right: cell 1 settles on 0.9 × cell 2, and nobody ever corrects cell 2.") : on.real ? "Calm: a target that contains no guess can't run away." : "Calm: cell 2 is corrected as well, and pulls the shared weight down faster than the chase pushes it up.") : on.frozen ? "Slower, in stairs, but <b>still growing</b>: every new copy starts higher than the last." : "Each step towards the target <b>pushes the target further away</b>.";
      };
      reset();
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Lab(anywidget.AnyWidget):
    """Train the real thing in the page, one setting at a time."""

    _esm = (
        BASE
        + ENGINE
        + BOARD
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd"; el.append(root); const groups = model.get("groups"), averages = model.get("averages"), at = groups.map(g => g.start ?? 0);
      groups.forEach((g, i) => { const bar = document.createElement("div"); bar.className = "bar"; const name = document.createElement("span"); name.textContent = g.name; bar.append(name); const all = g.options.map(([text], k) => { const b = button(text, () => { at[i] = k; all.forEach((o, j) => o.setAttribute("aria-pressed", j === k)); clear(); }); b.setAttribute("aria-pressed", k === at[i]); return b; }); bar.append(...all); root.append(bar); });
      const go = button("▶ Train", () => { if (timer) { stop(); return; } if (!run || run.t >= LENGTH) begin(); timer = requestAnimationFrame(tick); go.textContent = "❚❚ Pause"; }), top = document.createElement("div"); top.className = "bar"; go.classList.add("go"); const count = document.createElement("span"); top.append(go, count);
      const pair = document.createElement("div"); pair.className = "pair"; const left = document.createElement("div"), b = board(C.off), chart = make("svg", { viewBox: "0 0 360 235" }), say = document.createElement("div"), mean = document.createElement("div"); say.className = "say"; mean.className = "say mean"; left.append(b.svg); pair.append(left, chart); root.append(top, pair, say, mean);
      let run = null, timer = 0, seed = 0, alive = true;
      const chosen = () => groups.reduce((o, g, i) => ({ ...o, ...g.options[at[i]][1] }), {}), key = () => groups.map((g, i) => g.options[at[i]][2]).join("");
      const stop = () => { cancelAnimationFrame(timer); timer = 0; go.textContent = run && run.t >= LENGTH ? "▶ Train again, new luck" : "▶ Train"; };
      const begin = () => { run = new Run(chosen(), ++seed); };
      const clear = () => { stop(); run = null; seed = 0; go.textContent = "▶ Train"; draw(); };
      const tick = () => { if (!alive) return; const until = performance.now() + 24; do run.step(); while (run.t < LENGTH && performance.now() < until); draw(); if (run.t < LENGTH) timer = requestAnimationFrame(tick); else stop(); };
      const draw = () => {
        const q = run ? run.table() : new Float64Array(4 * N), w = walk(q), h = run ? run.history : []; b.show(q, run && run.t > 100 ? w.cells : []); count.textContent = run ? `${run.t.toLocaleString("en")} of ${LENGTH.toLocaleString("en")} ${run.o.log ? "updates" : "steps"}` : "";
        chart.replaceChildren(); const high = Math.max(1.6, ...h.map(p => p.top)) * 1.06, low = Math.min(0, ...h.map(p => p.top)), X = t => 40 + 300 * t / LENGTH, Y = y => 200 - 165 * (y - low) / (high - low);
        chart.append(make("text", { x: 40, y: 18 }, "The network's highest claim"), make("line", { x1: 40, x2: 340, y1: Y(0), y2: Y(0), class: "axis" }), make("line", { x1: 40, x2: 340, y1: Y(1), y2: Y(1), stroke: C.good, "stroke-width": 2, "stroke-dasharray": "5 4" }), make("text", { x: 342, y: Y(1) + (Y(1) > 185 ? -8 : 16), "text-anchor": "end" }, "1 is the most possible"), make("text", { x: 35, y: Y(0) + 4, "text-anchor": "end" }, "0"), make("text", { x: 35, y: 35, "text-anchor": "end" }, high.toFixed(1)), make("text", { x: 340, y: 230, "text-anchor": "end" }, "4,000 steps"));
        if (h.length) chart.append(make("polyline", { points: path(h.map(p => [X(p.t), Y(p.top)])), fill: "none", stroke: C.off, "stroke-width": 2.5 })); h.forEach(p => { if (p.won === 1) chart.append(make("circle", { cx: X(p.t), cy: 210, r: 3, fill: C.good })); }); if (h.length) chart.append(make("text", { x: 40, y: 230 }, "green dots: door reached"));
        say.innerHTML = !run ? "Press <b>Train</b>. Red cells claim more than 1, which is impossible." : w.won === 1 ? `The best-looking route reaches the door in <b>${w.cells.length - 1}</b> steps${w.cells.length === 10 ? ", the fewest possible" : ""}.` : w.won === -1 ? "The best-looking route ends <b>in the water</b>." : "The best-looking route <b>goes nowhere</b>.";
        const a = averages[key()]; mean.innerHTML = a ? `<b>Average of 40 other runs</b> with this setting: during the second half of training, the route works <b>${Math.round(a.works * 100)}%</b> of the time. Highest claim during a run: typically <b>${a.peak.toFixed(2)}</b>, at worst ${a.worst.toFixed(1)}.` : "";
      };
      draw(); return () => { alive = false; stop(); };
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    groups = traitlets.List().tag(sync=True)
    averages = traitlets.Dict().tag(sync=True)


@app.class_definition(hide_code=True)
class Guesses(anywidget.AnyWidget):
    """Several honest guesses of the same truth: the highest one is not honest any more."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd"; el.append(root); const [box, sync] = knobs(model, [["choices", "Actions", 1, 12, 1, v => `${v}`], ["noise", "Size of the errors", 0, 1.5, 0.1, v => v.toFixed(1)]]);
      let first = [], second = []; const bell = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
      const fresh = () => { first = Array.from({ length: 12 }, bell); second = Array.from({ length: 12 }, bell); };
      box.append(button("New guesses", () => { fresh(); draw(); })); const svg = make("svg", { viewBox: "0 0 740 270" }), say = document.createElement("div"); say.className = "say"; root.append(box, svg, say);
      first = [.5, -.8, 1.4, .1, -.3, .9, -1.2, .3, -.1, -.6, .7, -.4]; second = [-.4, .6, -.3, 1.1, .2, -.9, .5, -.2, .8, -.7, .1, .4];
      const averages = Array.from({ length: 12 }, (_, i) => { let a = 0, b = 0; for (let r = 0; r < 4000; r++) { let top = -9; for (let k = 0; k <= i; k++) top = Math.max(top, bell()); a += top; b += bell(); } return [a / 4000, b / 4000]; });
      const Y = v => 135 - 42 * v;
      const draw = () => {
        sync(); const m = model.get("choices"), size = model.get("noise"), wide = 400 / m, X = i => 40 + wide * (i + .5); svg.replaceChildren(); const top = [...Array(m).keys()].reduce((a, b) => first[b] > first[a] ? b : a, 0);
        svg.append(make("line", { x1: 40, x2: 440, y1: Y(0), y2: Y(0), stroke: C.good, "stroke-width": 2.5 }), make("text", { x: 42, y: 20 }, "drag the blue guesses"), make("text", { x: 440, y: 262, "text-anchor": "end" }, "one column per action; green: the truth, the same for all"));
        for (let i = 0; i < m; i++) {
          const y = clamp(Y(first[i] * size), 28, 242), z = clamp(Y(second[i] * size), 28, 242);
          svg.append(make("line", { x1: X(i), x2: X(i), y1: Y(0), y2: y, stroke: C.off, "stroke-opacity": .5, "stroke-width": 2 }), make("rect", { x: X(i) - 5, y: z - 5, width: 10, height: 10, fill: C.frozen, "fill-opacity": i === top ? 1 : .25 }));
          if (i === top) svg.append(make("circle", { cx: X(i), cy: y, r: 14, fill: "none", stroke: C.bad, "stroke-width": 2.5 }));
          const dot = make("circle", { cx: X(i), cy: y, r: 9, fill: C.off, class: "handle", tabindex: 0, "aria-label": `guess for action ${i + 1}` }); svg.append(dot);
          if (size > 0) { dot.addEventListener("pointerdown", () => { const move = e => { const b = svg.getBoundingClientRect(); first[i] = clamp((135 - (e.clientY - b.top) / b.height * 270) / 42 / size, -2.5 / size, 2.5 / size); draw(); }, up = () => { removeEventListener("pointermove", move); removeEventListener("pointerup", up); }; addEventListener("pointermove", move); addEventListener("pointerup", up); }); arrows(dot, (_, d) => { first[i] += .1 * d / size; draw(); svg.querySelectorAll(".handle")[i].focus(); }); }
        }
        const A = i => 505 + 19 * i; svg.append(make("text", { x: 490, y: 20 }, "average of 4,000 rounds"), make("line", { x1: 495, x2: 725, y1: Y(0), y2: Y(0), stroke: C.good, "stroke-width": 2.5 }), make("text", { x: 725, y: 262, "text-anchor": "end" }, "1 to 12 actions"));
        averages.forEach(([a, b], i) => svg.append(make("circle", { cx: A(i), cy: Y(a * size), r: i === m - 1 ? 7 : 4, fill: C.bad }), make("rect", { x: A(i) - 4, y: Y(b * size) - 4, width: 8, height: 8, fill: C.frozen, "fill-opacity": i === m - 1 ? 1 : .5 })));
        svg.append(make("text", { x: A(Math.min(m - 1, 6)) - 2, y: Y(averages[m - 1][0] * size) - 14, "text-anchor": "middle" }, `${averages[m - 1][0] * size >= 0 ? "+" : "−"}${Math.abs(averages[m - 1][0] * size).toFixed(2)}`));
        const f = first[top] * size, s = second[top] * size, sign = v => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}`;
        say.innerHTML = `The highest blue guess (<span style="color:${C.bad}">red ring</span>) is off by <b>${sign(f)}</b>. A second, independent judge (<span style="color:${C.frozen}">violet square</span>) scores that same action with <b>${sign(s)}</b>.`;
      };
      return listen(model, ["choices", "noise"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    choices = traitlets.Int(4).tag(sync=True)
    noise = traitlets.Float(1.0).tag(sync=True)


@app.class_definition(hide_code=True)
class Corridor(anywidget.AnyWidget):
    """How many replays until the first cell hears about the reward behind the last one?"""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = document.createElement("div"); root.className = "bd"; el.append(root); const L = 10; let n = 1, order = "random", v, k, last, timer = 0, done = [];
      const pickers = [["Steps added up:", [1, 3, 5], x => { n = x; }, x => `${x}`, () => n], ["Which memory next:", ["random", "surprise"], x => { order = x; }, x => x === "random" ? "any" : "the most surprising", () => order]].map(([name, list, set, text, get]) => { const bar = document.createElement("div"), s = document.createElement("span"); bar.className = "bar"; s.textContent = name; bar.append(s); const all = list.map(x => button(text(x), () => { set(x); done = []; reset(); })); bar.append(...all); root.append(bar); return () => all.forEach((b, i) => b.setAttribute("aria-pressed", list[i] === get())); });
      const goal = i => i + n >= L ? 1 : v[i + n];
      const one = () => { let i = Math.floor(Math.random() * L); if (order === "surprise") { const e = v.map((x, j) => Math.abs(goal(j) - x)), top = Math.max(...e), c = e.map((x, j) => j).filter(j => e[j] === top); i = c[Math.floor(Math.random() * c.length)]; } last = i; v[i] = goal(i); k++; if (v[0] === 1) done.push(k); };
      const stop = () => { clearInterval(timer); timer = 0; }, reset = () => { stop(); v = Array(L).fill(0); k = 0; last = -1; draw(); };
      const bar = document.createElement("div"); bar.className = "bar"; bar.append(button("Replay one memory", () => { if (v[0] === 1) reset(); one(); draw(); }), button("Replay until the start knows", () => { stop(); if (v[0] === 1) reset(); timer = setInterval(() => { one(); draw(); if (v[0] === 1) stop(); }, 60); }), button("100 times", () => { stop(); for (let r = 0; r < 100; r++) { v = Array(L).fill(0); k = 0; while (v[0] !== 1) one(); } draw(); })); root.append(bar);
      const svg = make("svg", { viewBox: "0 0 740 120" }), say = document.createElement("div"); say.className = "say"; root.append(svg, say);
      const draw = () => {
        pickers.forEach(f => f()); svg.replaceChildren(); for (let i = 0; i < L; i++) svg.append(make("rect", { x: 20 + 62 * i, y: 40, width: 56, height: 44, rx: 7, fill: v[i] ? C.good : "#8a8f98", "fill-opacity": v[i] ? .55 : .15, stroke: i === last ? C.off : "none", "stroke-width": 3 }), make("text", { x: 48 + 62 * i, y: 67, "text-anchor": "middle" }, v[i] ? "knows" : "?"));
        svg.append(make("text", { x: 48, y: 104, "text-anchor": "middle" }, "start"), make("text", { x: 672, y: 68, "text-anchor": "middle", class: "big" }, "+1"), make("text", { x: 672, y: 104, "text-anchor": "middle" }, "reward"));
        if (last >= 0) { const a = 48 + 62 * Math.min(last + n, L), b = 48 + 62 * last; svg.append(make("path", { d: `M${a} 38Q${(a + b) / 2} ${8} ${b} 36`, fill: "none", stroke: C.off, "stroke-width": 2 }), make("path", { d: `M${b - 5} 29l5 8 6-7z`, fill: C.off })); }
        say.innerHTML = `<b>${k}</b> memories replayed${v[0] ? ": now the start knows." : "."}` + (done.length ? ` Average of ${done.length} ${done.length === 1 ? "try" : "tries"}: <b>${(done.reduce((a, b) => a + b) / done.length).toFixed(0)}</b>.` : "");
      };
      reset(); return stop;
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Deep Q-networks

    A deep Q-network (DQN) learns by trial and error what each action is worth. Build one, take its safety parts out, and see what every trick is for.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Whose steps<br/>do you learn from?"] -->|"too many cells<br/>for a table"| B["2. A network's<br/>target runs away"]
        B -->|"hold it still,<br/>and shuffle"| C["3. DQN: memory<br/>and frozen copy"]
        C -->|"its target still<br/>takes a max"| D["4. The max loves<br/>lucky guesses"]
        D -->|"targets are honest:<br/>use them better"| E["5. More from<br/>every step"]
        E -->|"push each trick<br/>too far"| F["6. When<br/>it fails"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: rewards that are far away": mo.md(r"""
            A reward counts less the longer it takes: each step multiplies it by $\gamma$ ("gamma"), here $0.9$. A reward of 1 that arrives with the 9th step
            is worth $0.9^8 \approx 0.43$ now. So shorter routes are worth more.

            The **value** $Q(s, a)$ of an action $a$ in a cell $s$ is what you can expect to collect, counted this way, if you start with that action.
            A **policy** is a rule for choosing actions.
            """),
            "Optional refresher: averages of random things": mo.md(r"""
            $\mathbb{E}[X]$ is the average of $X$ over very many tries. For a die it is $3.5$. Averages add up: $\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$.
            A guess is **unbiased** if its average is the truth: single guesses miss, but not in a preferred direction.
            """),
            "Optional refresher: training a network": mo.md(r"""
            A network turns numbers into numbers with adjustable **weights** $w$. Training compares its guess with a **target** and moves each weight a little,
            so that the squared miss shrinks:

            $$\text{new } w = w + \alpha \times (\text{target} - \text{guess}) \times (\text{how much the guess grows with } w)$$

            The **learning rate** $\alpha$ is the size of the step. One weight takes part in many guesses, so improving one guess changes others too.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Whose steps do you learn from?

    **Pip**, a delivery robot, walks along a canal: the door pays **+1**, the water costs **−1**, and both end the walk. Sometimes Pip slips and takes a random step.
    After each step, two learners improve their value for it. They differ in **one term**:

    | | the new target for the step just taken | |
    | :--- | :--- | :--- |
    | **Off-policy** (Q-learning) | $r + \gamma\,\max_{a'} Q(s', a')$ | then the **best** step |
    | **On-policy** (SARSA) | $r + \gamma\, Q(s', a')$ | then the step the walker **really takes** |

    Here $r$ is the reward, $s'$ the next cell and $a'$ the next action. The boards show where each learner ends up after enough steps (millions, for on-policy).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Walkers())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Neither is wrong.** Off-policy learns the best route for a walker that doesn't slip; on-policy learns the best route for *this* walker, slips included.
    Now switch to **a random walker**: only off-policy learning can use a stranger's steps to find its own best route.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"Q(s,a) \leftarrow r + \gamma \max_{a'} Q(s',a')",
                "Off-policy: r and s' come from the world, the max from the table. No walker in sight.",
            ),
            (
                r"\text{gap} = \max_{s,a} |Q(s,a) - Q^*(s,a)|",
                "Q* holds the true values. The gap is the worst mistake in the table. (The world here isn't random.)",
            ),
            (
                r"\text{new mistake} = \gamma\,|\max_{a'} Q - \max_{a'} Q^*|",
                "Both maxima are taken in the next cell. Q* satisfies the same rule, so the reward r cancels.",
            ),
            (
                r"|\max_{a'} Q - \max_{a'} Q^*| \le \max_{a'} |Q - Q^*| \le \text{gap}",
                "If no entry is off by more than the gap, neither is the largest one.",
            ),
            (
                r"\text{new gap} \le \gamma \times \text{gap}",
                "Once every action in every cell was tried, the worst mistake has shrunk by 0.9.",
            ),
            (
                r"0.9^{50} \times \text{gap} \approx 0.005 \times \text{gap}",
                "After 50 rounds, whoever walks: the table is right, if all actions keep being tried (see section 6).",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Online or offline is a different question

    On/off-policy asks **whose choices the target describes**. Online/offline asks **whether you may still collect new steps**.

    | | **Online**: keeps walking and learning | **Offline**: one fixed logbook, no new steps |
    | :--- | :--- | :--- |
    | **On-policy** | SARSA, PPO: fresh steps, used briefly, then thrown away | can only judge the walker who wrote the log |
    | **Off-policy** | **DQN**: old steps stay useful, so keep them | CQL, BCQ: possible, with a trap (section 6) |

    *Trade-off:* off-policy reuses data and can learn from others; on-policy wastes data but is calmer, and knows about its own slips.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. A network's target runs away

    The canal has 33 cells, so a table is enough. A screen of a video game has more possible pictures than any table could hold, so a **network** must guess the values, and similar places share weights.

    Smallest example: two cells share **one weight** $w$, and cell 1 leads to cell 2. No reward exists, so every value should be 0. We keep updating cell 1.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Chase())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Switch on any **one** of the first three buttons and the growth stops. Only all three ingredients together are dangerous, which is why they are called the **deadly triad**:
    a network that shares weights, targets made of guesses ("bootstrapping"), and off-policy data that skips the places where the guess would be corrected.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\text{guess} = w, \quad \text{target} = \gamma \cdot 2w",
                "Cell 1 says w, cell 2 says 2w, and the reward is 0.",
            ),
            (
                r"w_{\text{new}} = w + \alpha\,(2\gamma w - w)",
                "One training step on cell 1: a part α of the way to the target.",
            ),
            (
                r"w_{\text{new}} = \big(1 + \alpha(2\gamma - 1)\big)\, w",
                "Every update multiplies w by the same number.",
            ),
            (
                r"1 + 0.1 \times 0.8 = 1.08, \qquad 1.08^{50} \approx 47",
                "Above 1 as soon as γ > 1/2: w explodes, whatever the learning rate.",
            ),
            (
                r"w_{\text{new}} = w + \alpha(2\gamma w - w) + 2\alpha(0 - 2w)",
                "Now learn from cell 2 as well: its walk ends with 0, and its guess grows by 2 with w.",
            ),
            (
                r"w_{\text{new}} = \big(1 + \alpha(2\gamma - 5)\big)\, w = 0.68\, w",
                "Below 1: w shrinks to 0, the truth.",
            ),
            (
                r"w \to 2\gamma\, w_{\text{frozen}} = 1.8\, w_{\text{frozen}}",
                "Frozen copy, cell 1 only: w climbs to 1.8 times the copy, then the copy is renewed. Still growing.",
            ),
        ],
        height=215,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So the frozen copy **is no cure**, only a brake. In real networks the brake is usually enough: the other weights and the variety of the data do the rest.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. DQN: a memory and a frozen copy

    DQN ([2013](https://arxiv.org/abs/1312.5602), [2015](https://doi.org/10.1038/nature14236)) is Q-learning with a network and two safety parts.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        P["Pip takes a step<br/>(best guess, or random)"] -->|"cell, action,<br/>reward, next cell"| M[("Memory")]
        M -->|"32 random<br/>old steps"| T["Target<br/>r + 0.9 · max"]
        F["Frozen copy"] -->|"values of the<br/>next cell"| T
        T -->|"miss"| N["Network"]
        N -->|"copied every<br/>100 steps"| F
        N -->|"chooses"| P
        style F fill:#8b5cf633,stroke:#8b5cf6
        style N fill:#257de033,stroke:#257de0
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    | Part | Without it | Why it works | Its price |
    | :--- | :--- | :--- | :--- |
    | **Memory** ("experience replay") | the last 32 steps look alike, and learning them undoes older lessons | mixes old and new; each step is used many times. Allowed **because** learning is off-policy | old steps show an old Pip |
    | **Frozen copy** ("target network") | the target runs, as in section 2 | the target holds still for a while | news travels one copy at a time |

    Train it. The network has 1,600 weights and sees only its column and row.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        Lab(
            groups=[
                {
                    "name": "Memory",
                    "options": [
                        ["on", {"memory": True}, "m1"],
                        ["off: last 32 steps", {"memory": False}, "m0"],
                    ],
                },
                {
                    "name": "Frozen copy",
                    "options": [["on", {"frozen": True}, "f1"], ["off", {"frozen": False}, "f0"]],
                },
            ],
            averages={"m1f1": AVERAGES["plain"]}
            | {k: AVERAGES[k] for k in ("m1f0", "m0f1", "m0f0")},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(f"""
    Without the frozen copy, claims rise **above 1**, which no route can earn. Without the memory, the route is forgotten again and again.

    *An honest surprise:* here, removing only the memory ({AVERAGES["m0f1"]["works"]:.0%}) is worse than removing both ({AVERAGES["m0f0"]["works"]:.0%}). Our best explanation: a frozen copy delays the news, and without a memory the news is gone before the copy is renewed. Parts of a DQN work **together**; single results depend on the task.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. The max loves lucky guesses

    The target still contains a $\max$. Suppose all actions in a cell are worth exactly the same, and every guess is honest: sometimes too high, sometimes too low. Which one does the max take?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Guesses())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"Q_1, \dots, Q_m \quad \text{with} \quad \mathbb{E}[Q_i] = q_i",
                "Every guess is unbiased: right on average.",
            ),
            (
                r"\max(Q_1, \dots, Q_m) \ge Q_i \quad \text{for every } i",
                "The largest is at least as large as any one of them.",
            ),
            (
                r"\mathbb{E}[\max_i Q_i] \ge \mathbb{E}[Q_i] = q_i",
                "So its average is at least each average ...",
            ),
            (
                r"\mathbb{E}[\max_i Q_i] \ge \max_i q_i",
                "... also the best one: the max is too high on average, and the target hands that on.",
            ),
            (
                r"k = \arg\max_i Q_i, \quad \text{judged by } Q'_k",
                "Double: the first set of guesses chooses k, an independent second set Q' judges it.",
            ),
            (
                r"\mathbb{E}[Q'_k \mid k] = q_k \le \max_i q_i",
                "The judge's luck has nothing to do with the choice: never too high on average.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    [**Double DQN**](https://arxiv.org/abs/1509.06461) needs no second network, because there already is one: the network **picks** the next action, the frozen copy **judges** it.

    $$\text{DQN: } r + \gamma \max_{a'} Q_{\text{frozen}}(s', a') \qquad\quad \text{Double: } r + \gamma\, Q_{\text{frozen}}\big(s',\ \arg\max_{a'} Q(s', a')\big)$$

    **When it does little:** the two are relatives, not independent, so some optimism stays. And as the last line of the proof says, a judge can be **too low**: harmful if optimism was what made Pip explore.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. More from every step

    Targets are honest now. Next question: how fast does news of a reward reach the start? Ten cells, the reward is behind the last one, and every memory is one step.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Corridor())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    One random memory at a time takes about **100** replays; both kinds of buttons above cut that down. Here are the ideas behind them and three more, each with its price:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Several steps": mo.md(r"""
            **Idea:** add up $n$ real rewards before asking the network: $\;r_1 + \gamma r_2 + \gamma^2 r_3 + \gamma^3 \max_{a} Q(s_3, a)$.

            **Why it helps:** news travels $n$ cells at once, and less of the target is a guess.

            **When it fails:** steps 2 and 3 are what the walker *really did*, slips included. That is the on-policy target of section 1 in disguise:
            beside the water, old clumsy steps make a good cell look bad. Try it below.
            """),
            "Priorities": mo.vstack(
                [
                    mo.md(r"""
                    **Idea** ([paper](https://arxiv.org/abs/1511.05952)): replay a memory more often if its last miss was large: chance $P_i \propto |\text{miss}_i|^{0.6}$.

                    **Why it helps:** no time is spent on what is already known. **When it fails:** random rewards surprise forever, so noise gets replayed again and again.
                    Replaying unevenly also shifts the average, which weights repair:
                    """),
                    proof(
                        [
                            (
                                r"\frac{1}{N}\sum_i g_i",
                                "What we want: the average push g over all N memories.",
                            ),
                            (
                                r"\sum_i P_i\, g_i",
                                "What we get if memory i is drawn with chance P: too much weight on surprises.",
                            ),
                            (
                                r"w_i = \frac{1}{N P_i}",
                                "So give each drawn memory this weight: often drawn, little weight.",
                            ),
                            (
                                r"\sum_i P_i \cdot \frac{1}{N P_i}\, g_i = \frac{1}{N}\sum_i g_i",
                                "P cancels: the average is right again, if no P is 0.",
                            ),
                        ],
                        height=215,
                    ),
                    mo.md(
                        "In practice the correction starts weak and becomes complete at the end of training, when precision matters."
                    ),
                ]
            ),
            "Dueling": mo.md(r"""
            **Idea** ([paper](https://arxiv.org/abs/1511.06581)): split the output into *how good is this place* and *how much better is this action than the average one*:

            $$Q(s, a) = V(s) + A(s, a) - \tfrac14 \textstyle\sum_{b} A(s, b)$$

            **Why it helps:** far from the water all four actions are nearly equal. One step teaches $V$, and with it **all four** at once.

            **Why subtract the average?** Otherwise $V + 5$ and $A - 5$ give the same $Q$: the split would mean nothing, and the two parts could drift.

            **When it does little:** few actions, or every action matters in every place.
            """),
            "Distributions": mo.md(r"""
            **Idea** ([C51](https://arxiv.org/abs/1707.06887)): predict **how likely each result is**, not just the average. The picture below shows what an average hides.

            **Why it helps:** "mostly +0.4, sometimes −1" is a richer lesson than one number, and training becomes choosing among 51 bins, which is calmer than hitting a number.

            **When it fails:** results outside the bins are cut off. Later versions (QR-DQN, [IQN](https://arxiv.org/abs/1806.06923)) learn the positions instead.
            """),
            "Noisy weights": mo.md(r"""
            **Idea** ([paper](https://arxiv.org/abs/1706.10295)): instead of a random step now and then, add random noise to the weights, and learn how much.

            **Why it helps:** Pip behaves *consistently* odd for a while, and stops being random where the answer is clear.

            **When it fails:** the noise can fade too early, before the reward was ever found.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    def _results(route, slip=0.2, most=60):
        """The exact chances of every result when walking a route with slips."""
        moves = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        here, found = {(0, 0): 1.0}, {}
        for t in range(most):
            after = {}
            for (x, y), p in here.items():
                for a, (dx, dy) in enumerate(moves):
                    q = p * ((1 - slip) * (a == route(x, y)) + slip / 4)
                    cell = min(max(x + dx, 0), 7), min(max(y + dy, 0), 4)
                    if cell[1] == 0 and cell[0] > 0:
                        value = 0.9**t * (1 if cell[0] == 7 else -1)
                        found[value] = found.get(value, 0) + q
                    else:
                        after[cell] = after.get(cell, 0) + q
            here = after
        return found

    _parts, _means = [], []
    _short = lambda x, y: 0 if y == 0 else 1 if x < 7 else 2
    _safe = lambda x, y: (
        0 if y == 0 or (y == 1 and x < 4) else 2 if x == 7 or (x == 6 and y > 2) else 1
    )
    for _name, _route in (("along the water", _short), ("one row further", _safe)):
        _found = _results(_route)
        _means.append(sum(v * p for v, p in _found.items()))
        for _v, _p in _found.items():
            _parts.append(
                {
                    "route": f"{_name}: average {_means[-1]:+.2f}",
                    "result": round(_v * 10) / 10,
                    "chance": _p,
                }
            )
    _bars = pd.DataFrame(_parts).groupby(["route", "result"], as_index=False)["chance"].sum()
    _bars["kind"] = np.where(_bars["result"] > 0, "door", "water")
    mo.vstack(
        [
            mo.md(
                "**What an average hides.** Two routes for a Pip that slips on 20% of steps, with the exact chance of each (discounted) result:"
            ),
            alt.Chart(_bars)
            .mark_bar(size=11, cornerRadiusEnd=3)
            .encode(
                x=alt.X("result:Q", title="result", scale=alt.Scale(domain=[-1.05, 0.65])),
                y=alt.Y("chance:Q", title="chance", axis=alt.Axis(format="%")),
                color=alt.Color(
                    "kind:N",
                    scale=alt.Scale(domain=["door", "water"], range=[GREEN, RED]),
                    title="ends at the",
                ),
                column=alt.Column("route:N", title=None),
                tooltip=["result", alt.Tooltip("chance", format=".1%")],
            )
            .properties(width=280, height=150)
            .configure_facet(spacing=30),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Try the tricks

    One at a time, then together. **Tips** add a random amount to every reward (0 on average, typically ±0.1): harmless for the truth, hard on a max.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        Lab(
            groups=[
                {
                    "name": "Trick",
                    "options": [
                        ["plain DQN", {}, "plain"],
                        ["double", {"double": True}, "double"],
                        ["3 steps", {"steps": 3}, "steps"],
                        ["priorities", {"priority": True}, "priority"],
                        ["dueling", {"dueling": True}, "dueling"],
                        [
                            "double + priorities + dueling",
                            {"double": True, "dueling": True, "priority": True},
                            "three",
                        ],
                        [
                            "all four",
                            {"double": True, "dueling": True, "priority": True, "steps": 3},
                            "all",
                        ],
                    ],
                },
                {
                    "name": "Rewards",
                    "options": [
                        ["exact", {"tips": 0}, ""],
                        ["with random tips", {"tips": 0.1}, "+tips"],
                    ],
                },
            ],
            averages=AVERAGES,
        )
    )
    return


@app.cell(hide_code=True)
def _():
    _names = {
        "plain": "plain DQN",
        "double": "double",
        "steps": "3 steps",
        "priority": "priorities",
        "dueling": "dueling",
        "three": "double + priorities + dueling",
        "all": "all four",
    }
    _rows = [
        {"trick": name, "rewards": kind, "works": AVERAGES[key + end]["works"]}
        for key, name in _names.items()
        for end, kind in (("", "exact"), ("+tips", "with random tips"))
    ]
    _chart = alt.Chart(pd.DataFrame(_rows)).encode(
        y=alt.Y("trick:N", sort=list(_names.values()), title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X(
            "works:Q",
            title="how often the route works, second half",
            axis=alt.Axis(format="%"),
            scale=alt.Scale(domain=[0, 1]),
        ),
    )
    mo.vstack(
        [
            mo.md(
                "**All settings at a glance:** how often the best-looking route reaches the door during the second half of training, average of 40 runs."
            ),
            (
                _chart.mark_bar(color=GREEN, height=16, cornerRadiusEnd=4)
                + _chart.mark_text(align="left", dx=4).encode(
                    text=alt.Text("works:Q", format=".0%")
                )
            )
            .properties(width=240, height=190)
            .facet(column=alt.Column("rewards:N", title=None), spacing=40),
            mo.md("""
            - **Exact rewards:** only *3 steps* stands out, and it hurts: old clumsy steps beside the water end up inside the target.
            - **Random tips** hurt everybody. *Double* helps a little, and with priorities and dueling it helps most; *priorities* alone chase the noise.
            - Differences below about 10 points can be luck. The canal is easy, so priorities and dueling have little to add here.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    _atari = pd.DataFrame(
        [
            ("DQN", 79),
            ("Double DQN", 117),
            ("Noisy DQN", 118),
            ("Priorities + double", 140),
            ("Dueling + double", 151),
            ("Distributions", 164),
            ("Rainbow: all of them", 223),
        ],
        columns=["agent", "score"],
    )
    _chart = alt.Chart(_atari).encode(
        y=alt.Y("agent:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X(
            "score:Q",
            title="median score over 57 Atari games (100 = a human expert)",
            scale=alt.Scale(domain=[0, 245]),
        ),
    )
    mo.vstack(
        [
            mo.md(
                "**At full size** the picture is different. [Rainbow](https://arxiv.org/abs/1710.02298) joined six tricks. Taking out **priorities** or **several steps** hurt it most; taking out double or dueling changed the median little."
            ),
            (
                _chart.mark_bar(color=BLUE, height=17, cornerRadiusEnd=4)
                + _chart.mark_text(align="left", dx=4).encode(text="score:Q")
            ).properties(width=430, height=190),
            mo.md(
                "*Source: Table 2 of the Rainbow paper, games started with a random number of idle steps.*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 6. When it fails

    ### A logbook with gaps

    Now Pip is **offline**: 3,000 steps written by somebody else, and no new ones. The proof in section 1 needed every action to be tried. What if the writer never did?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        Lab(
            groups=[
                {
                    "name": "Log written by",
                    "start": 2,
                    "options": [
                        ["a random walker", {"log": "random"}, "random"],
                        ["a careful walker who slips", {"log": "slips"}, "slips"],
                        ["a careful walker, no slips", {"log": "careful"}, "careful"],
                    ],
                },
                {
                    "name": "Learner",
                    "options": [
                        ["plain DQN", {"careful": False}, "0"],
                        ["pessimist", {"careful": True}, "1"],
                    ],
                },
            ],
            averages=AVERAGES,
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(f"""
    **The perfect walker's log is the worst teacher** for plain DQN: its route works {AVERAGES["careful0"]["works"]:.0%} of the time. It never shows what happens beside the route, so the network must guess,
    the max picks the luckiest guess, and nobody walks there to find out. Online, Pip would try it and learn better.

    The **pessimist** (the idea of [CQL](https://arxiv.org/abs/2006.04779)) also pushes down the values of all actions except the logged ones. It copies the careful walker and succeeds {AVERAGES["careful1"]["works"]:.0%} of the time, but on the random log
    it does worse than plain DQN ({AVERAGES["random1"]["works"]:.0%} against {AVERAGES["random0"]["works"]:.0%}): there, "do what the log does" is bad advice.
    """)
    return


@app.cell(hide_code=True)
def _():
    distance = mo.ui.slider(
        1, 30, value=12, label="Right moves needed in a row", show_value=True, include_input=False
    )
    return (distance,)


@app.cell(hide_code=True)
def _(distance):
    _steps = 2 ** (distance.value + 1) - 2
    _seconds = _steps / 60
    _time = next(
        f"{_seconds / size:,.1f} {name}"
        for size, name in (
            (31557600, "years"),
            (86400, "days"),
            (3600, "hours"),
            (60, "minutes"),
            (0, "seconds"),
        )
        if _seconds >= size
        for size in [max(size, 1)]
    )
    mo.vstack(
        [
            mo.md(r"""
            ### A reward nobody finds

            Two actions, one of them right; a wrong one sends Pip back to the start. Until the first reward, all targets are 0 and there is **nothing to learn from**. Random steps need, on average, $2^{n+1} - 2$ tries:
            """),
            distance,
            mo.callout(
                mo.md(
                    f"**{_steps:,} steps**: at 60 steps per second, about **{_time}** before learning can start."
                ),
                kind="success" if _seconds < 60 else "warn" if _seconds < 86400 else "danger",
            ),
            mo.md(
                "No trick from section 5 helps here, because they all spread news that doesn't exist yet. What helps: smaller rewards along the way, examples from a human, or a bonus for places never seen."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### What you see, what it means, what to try

    | You see | Likely cause | Try |
    | :--- | :--- | :--- |
    | Values above anything possible, and rising | the chase of section 2, or lucky guesses | frozen copy, renewed less often; double; smaller learning rate; clipped misses |
    | Good route, then forgotten, then good again | too little variety in the batches | larger memory; smaller learning rate |
    | All values near 0, reward never found | exploration | random steps for longer; rewards on the way |
    | Several steps make it worse | old, clumsy steps inside the target | fewer steps, or a shorter memory |
    | Priorities make it worse | rewards or worlds that are random | weaker priorities, full correction |
    | Great on paper, useless when it walks | offline log with gaps | a pessimist; or let it collect a few steps |
    | Stops improving when each step is replayed very often | it clings to its first lessons ([primacy bias](https://arxiv.org/abs/2205.07802)) | reset part of the network now and then, keep the memory |
    | Actions are amounts, not a list (how far to turn?) | no max over endlessly many actions | a second network that proposes the action: DDPG, SAC |

    **Newer designs:** [PQN](https://arxiv.org/abs/2407.04811) drops both the memory and the frozen copy. It keeps the network's inner numbers in range (*layer normalisation*) and gets variety from many worlds walked at once.
    [Beyond the Rainbow](https://arxiv.org/abs/2411.03820) adds six more improvements to Rainbow and trains on one desktop PC.
    """)
    return


@app.cell(hide_code=True)
def _():
    TORCH = dedent(r'''
    """A small deep Q-network for the canal walk. Needs only PyTorch: python dqn.py --double --dueling"""

    import argparse
    import random
    from collections import deque

    import torch
    from torch import nn

    WIDTH, HEIGHT, GAMMA = 8, 5, 0.9
    MOVES = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # up, right, down, left


    class Canal:
        """Walk from (0, 0) to the door at (7, 0): +1. The cells between them are water: -1."""

        def reset(self):
            self.x, self.y, self.age = 0, 0, 0
            return self.x, self.y

        def step(self, action):
            dx, dy = MOVES[action]
            self.x = min(max(self.x + dx, 0), WIDTH - 1)
            self.y = min(max(self.y + dy, 0), HEIGHT - 1)
            self.age += 1
            over = self.y == 0 and self.x > 0
            reward = 0.0 if not over else 1.0 if self.x == WIDTH - 1 else -1.0
            return (self.x, self.y), reward, over, self.age >= 60  # over: a real end; the last one: out of time


    def encode(cells):
        """Cells as numbers for the network: one 1 for the column, one 1 for the row."""
        x, y = torch.tensor(cells).T
        return torch.cat([nn.functional.one_hot(x, WIDTH), nn.functional.one_hot(y, HEIGHT)], 1).float()


    class QNet(nn.Module):
        """A cell in, the value of each of the four actions out."""

        def __init__(self, dueling=False, units=32):
            super().__init__()
            self.body = nn.Sequential(
                nn.Linear(WIDTH + HEIGHT, units), nn.ReLU(), nn.Linear(units, units), nn.ReLU()
            )
            self.actions = nn.Linear(units, 4)
            self.place = nn.Linear(units, 1) if dueling else None

        def forward(self, x):
            h = self.body(x)
            q = self.actions(h)
            if self.place is None:
                return q
            return self.place(h) + q - q.mean(1, keepdim=True)


    def targets(online, frozen, reward, after, over, far, double):
        """What the value of each taken action should have been."""
        with torch.no_grad():  # the target is a label: no slopes through it
            values = frozen(after)
            if double:  # the online network picks, the frozen one judges
                best = values.gather(1, online(after).argmax(1, keepdim=True)).squeeze(1)
            else:
                best = values.max(1).values
            return reward + far * best * (1 - over)  # after a real end, nothing follows


    def add_up(recent):
        """Several steps as one: first cell and action, summed reward, last cell."""
        reward, far = 0.0, 1.0
        for step in recent:
            reward += far * step[2]
            far *= GAMMA
        return recent[0][0], recent[0][1], reward, recent[-1][3], recent[-1][4], far


    def learn(online, frozen, optimizer, batch, double):
        before, action, reward, after, over, far = zip(*batch)
        reward, over, far = (torch.tensor(column, dtype=torch.float32) for column in (reward, over, far))
        goal = targets(online, frozen, reward, encode(after), over, far, double)
        guess = online(encode(before)).gather(1, torch.tensor(action)[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(guess, goal)  # like a square near 0, a straight line far away
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


    def route(net):
        """Follow the best-looking actions from the start."""
        canal, cells, reward = Canal(), [], 0.0
        cell, stop = canal.reset(), False
        while not stop and len(cells) < 40:
            cells.append(cell)
            with torch.no_grad():
                action = net(encode([cell])).argmax().item()
            cell, reward, stop, _ = canal.step(action)
        return reward, len(cells)


    def train(double=False, dueling=False, steps=1, length=4000, seed=0):
        random.seed(seed)
        torch.manual_seed(seed)
        online, frozen = QNet(dueling), QNet(dueling)
        optimizer = torch.optim.Adam(online.parameters(), lr=2e-3)
        memory, recent, canal = deque(maxlen=100_000), deque(), Canal()
        cell = canal.reset()
        for t in range(length):
            if t % 100 == 0:
                frozen.load_state_dict(online.state_dict())  # a fresh frozen copy

            # 1. Act: mostly at random at first, later 1 time in 10.
            if random.random() < max(0.1, 1 - 0.9 * t / (0.4 * length)):
                action = random.randrange(4)
            else:
                with torch.no_grad():
                    action = online(encode([cell])).argmax().item()
            after, reward, over, late = canal.step(action)

            # 2. Remember.
            recent.append((cell, action, reward, after, over))
            while len(recent) >= steps or (recent and (over or late)):
                memory.append(add_up(list(recent)[:steps]))
                recent.popleft()
            cell = canal.reset() if over or late else after

            # 3. Learn from 32 random memories.
            if len(memory) >= 200:
                learn(online, frozen, optimizer, random.sample(memory, 32), double)
        return online


    if __name__ == "__main__":
        parser = argparse.ArgumentParser()
        parser.add_argument("--double", action="store_true")
        parser.add_argument("--dueling", action="store_true")
        parser.add_argument("--steps", type=int, default=1)
        options = parser.parse_args()
        for seed in range(3):
            net = train(options.double, options.dueling, options.steps, seed=seed)
            reward, moves = route(net)
            claim = net(encode([(0, 0)])).max().item()
            print(f"seed {seed}: reward {reward:+.0f} after {moves} moves; claims {claim:.2f} at the start (truth: 0.43)")
    ''').strip()

    def part(*names):
        """Whole classes and functions of the file, by name."""
        blocks = TORCH.split("\n\n\n")
        return (
            "```python\n"
            + "\n\n\n".join(
                b
                for n in names
                for b in blocks
                if b.startswith((f"class {n}(", f"def {n}(", f"if {n}"))
            )
            + "\n```"
        )

    return TORCH, part


@app.cell(hide_code=True)
def _(TORCH, part):
    mo.vstack(
        [
            mo.md(
                "## The code, in PyTorch\n\nThe same canal and the same method in one file. PyTorch doesn't run in a browser, so this code is only shown here."
            ),
            mo.ui.tabs(
                {
                    "The target": mo.md(
                        "The heart of DQN. **Double** changes one line; `over` stops the sum at a real end.\n\n"
                        + part("targets")
                    ),
                    "The network": mo.md(
                        "One output per action, so one pass gives all four values.\n\n"
                        + part("QNet")
                    ),
                    "One update": mo.md(
                        "Only the action that was taken gets a push.\n\n" + part("learn")
                    ),
                    "The loop": mo.md("Act, remember, learn.\n\n" + part("train")),
                    "Several steps": mo.md(
                        "Turns up to *n* steps into one memory.\n\n" + part("add_up")
                    ),
                }
            ),
            mo.download(TORCH.encode(), filename="dqn.py", label="Download dqn.py"),
            mo.md(
                "*Tested with PyTorch 2.16 on a CPU, about 5 seconds per run. Luck matters: with 3 different seeds, the plain version solved the canal 3 times, `--double --dueling` once and `--steps 3` once.*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def targets(reward, over, online_next, frozen_next, gamma):
            # online_next, frozen_next: tables, one line per memory, one column per action
            # over: 1 if the walk really ended with this step, otherwise 0
            best = frozen_next.max(axis=1)       # this is plain DQN: make it double
            return reward + gamma * best         # and something is missing here
        """).strip(),
        language="python",
        debounce=True,
    )
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _reward, _over = np.array([0.0, 1.0, -1.0]), np.array([0, 1, 0])
    _online = np.array([[0.1, 0.9, 0.2], [0.5, 0.1, 0.3], [0.3, 0.2, 0.8]])
    _frozen = np.array([[0.7, 0.4, 0.1], [0.6, 0.2, 0.9], [0.5, 0.1, 0.6]])
    try:
        _got, _calm = run_reader_code(
            editor.value,
            "targets",
            [(_reward, _over, _online, _frozen, 0.9), (_reward, _over * 0, _frozen, _frozen, 0.5)],
        )
        _got, _calm = np.asarray(_got, float), np.asarray(_calm, float)
        if _got.shape != (3,):
            raise ValueError(f"expected 3 targets, one per memory, not the shape {_got.shape}")
        _good = [
            (np.isclose(_got[1], 1.0), "after a real end, the target is only the reward"),
            (
                np.isclose(_got[0], 0.36),
                "the online table picks action 2, and the frozen one judges it with 0.4",
            ),
            (np.isclose(_got[2], -1 + 0.9 * 0.6), "a reward and a next cell are added up"),
            (
                np.allclose(_calm, _reward + 0.5 * _frozen.max(1)),
                "with two equal tables, double is the same as plain DQN",
            ),
        ]
        _ok = all(g for g, _ in _good)
        _say = (
            ("**All right.**" if _ok else "**Not yet.**")
            + "\n\n"
            + "\n".join(f"- {'✓' if g else '✗'} {t}" for g, t in _good)
        )
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        _ok, _say = False, f"{type(error).__name__}: {error}"
    mo.vstack(
        [
            mo.md("## Your turn\nWrite the Double DQN target. Click outside the box to test it."),
            editor,
            mo.callout(mo.md(_say), kind="success" if _ok else "warn"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Which part is the answer to which problem?",
            left=[
                "The target moves with every update",
                "The last 32 steps all look alike",
                "The highest guess is usually a lucky one",
                "News of a reward travels one cell at a time",
                "The log never shows some actions",
            ],
            right=[
                "frozen copy",
                "memory with random draws",
                "one network picks, the other judges",
                "add up several real rewards",
                "a pessimist",
            ],
            correct_matches={0: 0, 1: 1, 2: 2, 3: 3, 4: 4},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Sources, and what this lesson leaves out": mo.md("""
            [DQN, 2013](https://arxiv.org/abs/1312.5602) and [2015](https://doi.org/10.1038/nature14236) ·
            [Double DQN](https://arxiv.org/abs/1509.06461) · [Prioritized replay](https://arxiv.org/abs/1511.05952) ·
            [Dueling](https://arxiv.org/abs/1511.06581) · [C51](https://arxiv.org/abs/1707.06887) · [Noisy nets](https://arxiv.org/abs/1706.10295) ·
            [Rainbow](https://arxiv.org/abs/1710.02298) · [Deadly triad in practice](https://arxiv.org/abs/1812.02648) ·
            [BCQ](https://arxiv.org/abs/1812.02900) · [CQL](https://arxiv.org/abs/2006.04779) · [Offline learning, a tutorial](https://arxiv.org/abs/2005.01643) ·
            [Primacy bias](https://arxiv.org/abs/2205.07802) · [PQN](https://arxiv.org/abs/2407.04811) · [Beyond the Rainbow](https://arxiv.org/abs/2411.03820)

            The walk beside dangerous ground follows the *cliff walking* example in Sutton and Barto's book
            [Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html), as does the one-weight example.

            **Left out:** networks for pictures, stacking video frames, methods that learn the policy directly (PPO, SAC) in detail, planning with a model of the world,
            and training on many machines. The canal is tiny and its results are not a ranking of the tricks: that needs many worlds, as in the Rainbow paper.
            """)
        }
    )
    return


if __name__ == "__main__":
    app.run()
