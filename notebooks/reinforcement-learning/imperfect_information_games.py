# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "anywidget",
#     "marimo",
#     "marimo-learn",
#     "numpy",
#     "traitlets",
#     "wigglystuff",
# ]
#
# [tool.curriculum]
# title = "Games with secrets: from regret to superhuman bluffing"
# summary = "Drag a rival's bluffing rate, watch regret find the right mix in three-card poker, race four solvers, calm self-play with a magnet, search with beliefs, and play Liar's Dice against a solved strategy."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Games with secrets: from regret to superhuman bluffing")

with app.setup:
    import sys
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = you or the mix being trained, gold = the rival, purple = beliefs about what is hidden,
    # green = the average, the balance, good; red = what can be exploited; grey = the rest.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { me: "#2f7fe0", opp: "#c79200", hid: "#7d5bd0", good: "#15a88a", old: "#8a8f98", bad: "#e0442e" };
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
    // Pico's six jobs. n: vectors one search must consider; all: vectors stored; need: share of true answers that must be found.
    const SPEED = 10.8e9; // bytes per second one processor core scanned in our measurements
    const JOBS = [
      { name: "Phone search", n: 2e4, all: 2e4, d: 512, qps: 1, ms: 100, need: .95, fresh: "at once", filter: "date, place" },
      { name: "Assistant memory", n: 2e3, all: 4e8, d: 512, qps: 3000, ms: 50, need: .99, fresh: "at once", filter: "one user", own: true },
      { name: "Help desk", n: 5e6, all: 5e6, d: 1024, qps: 50, ms: 200, need: .9, fresh: "next day", filter: "product, access" },
      { name: "Print shop", n: 2e7, all: 2e7, d: 512, qps: 2000, ms: 50, need: .95, fresh: "in seconds", filter: "price, stock" },
      { name: "Photo feed", n: 1e8, all: 1e8, d: 128, qps: 50000, ms: 10, need: .9, fresh: "in minutes", filter: "language" },
      { name: "Copy finder", n: 5e9, all: 5e9, d: 512, qps: 5, ms: 2000, need: .9, fresh: "next day", filter: "none" },
    ];
    const time = ms => ms < .001 ? "under 1 µs" : ms < 1 ? `${+(ms * 1000).toPrecision(2)} µs` : ms < 1000 ? `${+ms.toPrecision(2)} ms` : ms < 120000 ? `${+(ms / 1000).toPrecision(2)} s` : ms < 7.2e6 ? `${Math.round(ms / 6e4)} minutes` : `${Math.round(ms / 3.6e6)} hours`;
    const count = n => n >= 1e9 ? `${+(n / 1e9).toPrecision(2)} billion` : n >= 1e6 ? `${+(n / 1e6).toPrecision(2)} million` : (+n.toPrecision(2)).toLocaleString("en");
    const bytes = v => { const [d, u] = v >= 1e12 ? [1e12, "TB"] : v >= 1e9 ? [1e9, "GB"] : v >= 1e6 ? [1e6, "MB"] : v >= 1e4 ? [1e3, "KB"] : [1, "bytes"], x = v / d; return (d === 1 || x >= 100 ? Math.round(x).toLocaleString("en") : x.toFixed(x >= 10 ? 0 : 1)) + " " + u; };
    """

    BASE_CSS = """
    .pg { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); max-width: 760px; }
    .pg svg { width: 100%; max-width: 740px; display: block; touch-action: pan-y; }
    .pg svg text { font-size: 12px; fill: light-dark(#59606b, #a9b0ba); }
    .pg svg text.big { font-size: 14px; font-weight: 700; fill: light-dark(#1f2328, #e6e6e6); }
    .pg svg text.ink2 { fill: light-dark(#1f2328, #e6e6e6); }
    .pg .ink { stroke: light-dark(#1f2328, #e6e6e6); fill: none; stroke-width: 2; }
    .pg .axis { stroke: #8a8f98; } .pg .grid { stroke: #8a8f98; stroke-opacity: .25; }
    .pg .halo { paint-order: stroke; stroke: light-dark(#fff, #181c1a); stroke-width: 4px; }
    .pg .handle { cursor: grab; touch-action: none; stroke: light-dark(#fff, #181c1a); stroke-width: 2; }
    .pg .handle:focus { outline: 2px solid #2f7fe0; outline-offset: 2px; }
    .pg .knobs { display: flex; flex-wrap: wrap; gap: 6px 22px; margin: 4px 0 8px; }
    .pg .knobs label { display: flex; align-items: center; gap: 7px; }
    .pg .knobs input { width: 120px; accent-color: #2f7fe0; }
    .pg .knobs b { min-width: 44px; font-variant-numeric: tabular-nums; }
    .pg button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .pg button[aria-pressed=true] { background: #2f7fe033; border-color: #2f7fe0; }
    .pg button:disabled { opacity: .35; cursor: default; }
    .pg .bar { display: flex; flex-wrap: wrap; gap: 7px; margin: 4px 0 8px; align-items: center; }
    .pg .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; }
    """

    RPS = r"""
    // Rock-paper-scissors where any win or loss involving scissors counts double. Both players follow the same rule, so one dot shows both.
    const PAY = [[0, -1, 2], [1, 0, -2], [-2, 2, 0]], HAND = ["Rock", "Paper", "Scissors"], BALANCE = [.4, .4, .2];
    const pays = q => PAY.map(r => r[0] * q[0] + r[1] * q[1] + r[2] * q[2]), loses = q => Math.max(...pays(q));
    const byRegret = n => { const R = [0, 0, 0], S = [0, 0, 0], o = []; let p = [.1, .3, .6]; for (let t = 0; t <= n; t++) { p.forEach((x, a) => { S[a] += x; }); const v = pays(p), base = v.reduce((s, x, a) => s + x * p[a], 0); o.push({ now: p, avg: S.map(x => x / (t + 1)), regret: [...R], pays: v }); v.forEach((x, a) => { R[a] += x - base; }); const up = R.map(x => Math.max(0, x)), s = up[0] + up[1] + up[2]; p = s > 0 ? up.map(x => x / s) : [1 / 3, 1 / 3, 1 / 3]; } return o; };
    const byMagnet = (n, step, pull, every = 0) => { let p = [.1, .3, .6], rho = [1 / 3, 1 / 3, 1 / 3]; const o = [{ now: p, rho }]; for (let t = 1; t <= n; t++) { const v = pays(p), L = p.map((x, a) => (Math.log(x) + step * pull * Math.log(rho[a]) + step * v[a]) / (1 + step * pull)), m = Math.max(...L), e = L.map(x => Math.max(1e-9, Math.exp(x - m))), s = e[0] + e[1] + e[2]; p = e.map(x => x / s); if (every && t % every === 0) rho = p; o.push({ now: p, rho }); } return o; };
    """

    POKER = r"""
    // Three-card poker as one public tree: everything both players can see. Hidden cards are rows and columns of the payoffs.
    const poker = () => { const pay = (win, lose = -win) => [0, 1, 2].map(i => [0, 1, 2].map(j => i === j ? 0 : (i > j ? win : lose) / 6)), end = u => ({ u }), call = () => ({ who: 0, id: "", acts: ["fold", "call"], kids: [end(pay(-1, -1)), end(pay(2))] });
      return { n: 3, root: { who: 0, acts: ["check", "bet"], kids: [{ who: 1, acts: ["check", "bet"], kids: [end(pay(1)), call()] }, { who: 1, acts: ["fold", "call"], kids: [end(pay(1, 1)), end(pay(2))] }] } }; };
    const spots = game => { const out = []; const go = (v, h) => { if (v.u) return; v.path = h; out.push(v); v.kids.forEach((k, i) => go(k, [...h, v.acts[i]])); }; go(game.root, []); return out; };
    const fill = (a, n, f) => Array.from({ length: a }, (_, i) => Float64Array.from({ length: n }, (_, c) => f(i, c)));
    // Value of every hidden card for player `me`, weighted by how likely the *other* player gets here. `act` may update each spot.
    const walk = (v, me, mine, theirs, plan, act) => { const n = mine.length; if (v.u) { const o = new Float64Array(n); for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += (me ? -v.u[j][i] : v.u[i][j]) * theirs[j]; o[i] = s; } return o; }
      const p = plan(v), o = new Float64Array(n); if (v.who !== me) { v.kids.forEach((k, a) => { const r = walk(k, me, mine, theirs.map((x, c) => x * p[a][c]), plan, act); for (let c = 0; c < n; c++) o[c] += r[c]; }); return o; }
      const q = v.kids.map((k, a) => walk(k, me, mine.map((x, c) => x * p[a][c]), theirs, plan, act)); if (act) return act(v, q, p, mine, theirs, o); for (let c = 0; c < n; c++) for (let a = 0; a < q.length; a++) o[c] += p[a][c] * q[a][c]; return o; };
    const ones = n => new Float64Array(n).fill(1), sum = a => a.reduce((x, y) => x + y, 0);
    const bestReply = (game, me, plan) => sum(walk(game.root, me, ones(game.n), ones(game.n), plan, (v, q, p, m, t, o) => { for (let c = 0; c < o.length; c++) o[c] = Math.max(...q.map(x => x[c])); return o; }));
    const exploit = (game, plan) => (bestReply(game, 0, plan) + bestReply(game, 1, plan)) / 2;
    const match = (R, n) => { const o = fill(R.length, n, () => 1 / R.length); for (let c = 0; c < n; c++) { let s = 0; for (const r of R) s += Math.max(0, r[c]); if (s > 0) R.forEach((r, a) => { o[a][c] = Math.max(0, r[c]) / s; }); } return o; };
    const solver = (game, rule = "cfr", o = {}) => { const S = spots(game), n = game.n; S.forEach(v => { v.R = fill(v.acts.length, n, () => 0); v.S = fill(v.acts.length, n, () => 0); v.now = fill(v.acts.length, n, () => 1 / v.acts.length); v.last = fill(v.acts.length, n, () => 0); }); let t = 0;
      const now = v => v.now, average = v => { const m = fill(v.acts.length, n, () => 1 / v.acts.length); for (let c = 0; c < n; c++) { let s = 0; for (const x of v.S) s += x[c]; if (s > 0) v.S.forEach((x, a) => { m[a][c] = x[c] / s; }); } return m; };
      const step = () => { t++; for (const me of [0, 1]) { walk(game.root, me, ones(n), ones(n), now, (v, q, p, mine, theirs, out) => { for (let c = 0; c < n; c++) for (let a = 0; a < q.length; a++) out[c] += p[a][c] * q[a][c]; const w = rule === "cfr+" ? t : rule === "pcfr+" ? t * t : 1;
            q.forEach((qa, a) => { for (let c = 0; c < n; c++) { const r = qa[c] - out[c]; if (rule === "dcfr") { const x = v.R[a][c]; v.R[a][c] = x * (x > 0 ? (t - 1) ** 1.5 / ((t - 1) ** 1.5 + 1) : .5) + r; v.S[a][c] = v.S[a][c] * ((t - 1) / t) ** 2 + mine[c] * p[a][c]; } else { v.R[a][c] = rule === "cfr" ? v.R[a][c] + r : Math.max(0, v.R[a][c] + r); v.S[a][c] += w * mine[c] * p[a][c]; } v.last[a][c] = r; } }); v.gain = q; v.reach = theirs; return out; });
          S.forEach(v => { if (v.who === me) v.now = match(rule === "pcfr+" ? v.R.map((r, a) => r.map((x, c) => x + v.last[a][c])) : v.R, n); }); } return t; };
      return { S, step, now, average, get t() { return t; } }; };
    """

    DICE = r"""
    // Liar's Dice, one die each, the highest face is wild. A spot is the set of bids made so far, written as the bits of a number m.
    // G[m * F + c] is the chance that the player who made the newest bid in m made it, holding die c. L[m * F + c]: the chance to say "liar" at m.
    const F = 6, BIDS = 2 * F, ALL = 1 << BIDS, last = m => 31 - Math.clz32(m), turn = m => { let c = 0; while (m) { m &= m - 1; c++; } return c & 1; };
    const TOP = Int8Array.from({ length: ALL }, (_, m) => m ? last(m) : -1), WHO = Uint8Array.from({ length: ALL }, (_, m) => turn(m));
    const holds = (die, face) => die === face || die === F - 1, TRUE = Array.from({ length: BIDS }, (_, b) => Array.from({ length: F }, (_, i) => Array.from({ length: F }, (_, j) => holds(i, b % F) + holds(j, b % F) >= 1 + Math.floor(b / F))));
    const table = () => ({ G: new Float64Array(ALL * F), L: new Float64Array(ALL * F) });
    const even = () => { const p = table(); for (let m = 0; m < ALL; m++) { const lo = TOP[m] + 1, n = BIDS - lo + (m ? 1 : 0); for (let c = 0; c < F; c++) { for (let b = lo; b < BIDS; b++) p.G[(m | 1 << b) * F + c] = 1 / n; if (m) p.L[m * F + c] = 1 / n; } } return p; };
    const X = new Float64Array(ALL * F), Y = new Float64Array(ALL * F), V = new Float64Array(ALL * F), QL = new Float64Array(ALL * F);
    // Values for `me`; X: my own chance to get here, Y: the other's, with the deal. best = true gives the best reply instead.
    const sweep = (p, me, best = false) => { X.fill(1, 0, F); Y.fill(1 / F, 0, F); for (let m = 1; m < ALL; m++) { const from = m ^ 1 << TOP[m], mine = WHO[from] === me; for (let c = 0; c < F; c++) { const g = p.G[m * F + c]; X[m * F + c] = X[from * F + c] * (mine ? g : 1); Y[m * F + c] = Y[from * F + c] * (mine ? 1 : g); } }
      for (let m = ALL - 1; m >= 0; m--) { const mine = WHO[m] === me, lo = TOP[m] + 1, at = m * F; for (let c = 0; c < F; c++) { let s = 0; if (m) { const ok = TRUE[lo - 1][c]; for (let j = 0; j < F; j++) s += (ok[j] === mine ? -1 : 1) * Y[at + j] * (mine ? 1 : p.L[at + j]); QL[at + c] = s; } let v = mine ? best ? m ? s : -1e9 : m ? p.L[at + c] * s : 0 : s; for (let b = lo; b < BIDS; b++) { const k = (m | 1 << b) * F + c; v = mine ? best ? Math.max(v, V[k]) : v + p.G[k] * V[k] : v + V[k]; } V[at + c] = v; } } let z = 0; for (let c = 0; c < F; c++) z += V[c] / F; return z; };
    const weakness = p => (sweep(p, 0, true) + sweep(p, 1, true)) / 2;
    const spread = (a, out, plus) => { for (let m = 0; m < ALL; m++) { const lo = TOP[m] + 1, n = BIDS - lo + (m ? 1 : 0); for (let c = 0; c < F; c++) { let s = 0; const f = (k, z) => { const x = z ? a.L[k] + (plus ? plus.L[k] : 0) : a.G[k] + (plus ? plus.G[k] : 0); return x > 0 ? x : 0; }; for (let b = lo; b < BIDS; b++) s += f((m | 1 << b) * F + c, 0); if (m) s += f(m * F + c, 1); for (let b = lo; b < BIDS; b++) { const k = (m | 1 << b) * F + c; out.G[k] = s > 1e-300 ? f(k, 0) / s : 1 / n; } if (m) out.L[m * F + c] = s > 1e-300 ? f(m * F + c, 1) / s : 1 / n; } } return out; };
    const learner = rule => { const R = table(), S = table(), D = table(), now = even(); let t = 0; const plus = rule === "cfr+" || rule === "pcfr+";
      return { now, get t() { return t; }, average: () => spread(S, table()), step() { t++; const w = rule === "cfr+" ? t : rule === "pcfr+" ? t * t : 1, dp = rule === "dcfr" ? (t - 1) ** 1.5 / ((t - 1) ** 1.5 + 1) : 1, dn = rule === "dcfr" ? .5 : 1, ds = rule === "dcfr" ? ((t - 1) / t) ** 2 : 1;
        for (const me of [0, 1]) { sweep(now, me); const put = (R, S, D, P, k, q, x) => { let r = R[k]; r = r * (r > 0 ? dp : dn) + q; R[k] = plus && r < 0 ? 0 : r; D[k] = q; S[k] = S[k] * ds + w * x * P[k]; };
          for (let m = 0; m < ALL; m++) if (WHO[m] === me) for (let c = 0; c < F; c++) { const at = m * F + c; if (m) put(R.L, S.L, D.L, now.L, at, QL[at] - V[at], X[at]); for (let b = TOP[m] + 1; b < BIDS; b++) { const k = (m | 1 << b) * F + c; put(R.G, S.G, D.G, now.G, k, V[k] - V[at], X[at]); } }
          spread(R, now, rule === "pcfr+" ? D : null); } return t; } }; };
    // Magnetic mirror descent: every choice moves towards better-paying bids, and is pulled back towards the magnet.
    const magnet = (now, step, pull, rho = null) => { const Q = [0, 1].map(me => { sweep(now, me); return { V: V.slice(), L: QL.slice(), Y: Y.slice() }; }), out = table(), z = 1 + step * pull; for (let m = 0; m < ALL; m++) { const q = Q[WHO[m]], lo = TOP[m] + 1; let y = 0; for (let c = 0; c < F; c++) y += q.Y[m * F + c]; const d = y > 1e-12 ? 1 / y : 0; for (let c = 0; c < F; c++) { const ks = [], w = []; let top = -1e9; const add = (k, p, r, v) => { const l = (Math.log(p) + step * pull * Math.log(r) + step * v * d) / z; ks.push(k); w.push(l); if (l > top) top = l; }; for (let b = lo; b < BIDS; b++) { const k = (m | 1 << b) * F + c; add(k, now.G[k], rho ? rho.G[k] : 1, q.V[k]); } if (m) add(-1, now.L[m * F + c], rho ? rho.L[m * F + c] : 1, q.L[m * F + c]); let s = 0; w.forEach((l, i) => { w[i] = Math.max(1e-12, Math.exp(l - top)); s += w[i]; }); ks.forEach((k, i) => { if (k < 0) out.L[m * F + c] = w[i] / s; else out.G[k] = w[i] / s; }); } } return out; };

    // What the first bid pays when both dice are known: used as the critic that sees everything.
    const bothKnown = (p, i, j) => { const v = new Float64Array(ALL), die = [i, j]; for (let m = ALL - 1; m > 0; m--) { const w = WHO[m], c = die[w], top = TOP[m], s = w ? -1 : 1; let x = p.L[m * F + c] * (TRUE[top][i][j] ? -s : s); for (let b = top + 1; b < BIDS; b++) { const k = m | 1 << b; x += p.G[k * F + c] * v[k]; } v[m] = x; } return Array.from({ length: BIDS }, (_, b) => v[1 << b]); };
    // Play one game from the first bid; returns the result for the first player.
    const playOut = (p, die, m, u) => { for (;;) { const c = die[WHO[m]]; let x = u(); if (m) { x -= p.L[m * F + c]; if (x < 0) return (TRUE[TOP[m]][die[0]][die[1]] ? -1 : 1) * (WHO[m] ? -1 : 1); } let b = TOP[m] + 1; for (; b < BIDS - 1; b++) { x -= p.G[(m | 1 << b) * F + c]; if (x < 0) break; } if (b >= BIDS) return (TRUE[TOP[m]][die[0]][die[1]] ? -1 : 1) * (WHO[m] ? -1 : 1); m |= 1 << b; } };
    """

    CODE = r'''
    """bluff.py: counterfactual regret minimization for small bluffing games. Needs only NumPy.

        solver = CFR(poker())          # or CFR(liars_dice(faces=4))
        solver.run(1000)
        solver.exploitability()        # what a perfect opponent wins per game; 0 is unbeatable

    A game is a tree of everything both players can see. Hidden cards are the rows (first player)
    and columns (second player) of the payoffs, so one walk through the tree handles every deal at once.
    """

    import numpy as np


    class End:
        def __init__(self, payoff):
            self.payoff = np.asarray(payoff, dtype=float)  # for the first player, times the chance of the deal


    class Spot:
        def __init__(self, player, moves):
            self.player, self.moves = player, moves  # moves: name -> what comes next


    def match_regrets(regrets):
        """Play each action in proportion to its positive regret. Rows are actions, columns are cards."""
        positive = np.maximum(regrets, 0)
        total = positive.sum(axis=0)
        return np.where(total > 0, positive / np.where(total > 0, total, 1), 1 / len(regrets))


    class CFR:
        def __init__(self, game, plus=False):
            self.game, self.plus, self.rounds = game, plus, 0
            self.cards = self._prepare(game)

        def _prepare(self, node):
            if isinstance(node, End):
                return len(node.payoff)
            cards = [self._prepare(child) for child in node.moves.values()][0]
            node.regrets = np.zeros((len(node.moves), cards))
            node.total = np.zeros((len(node.moves), cards))
            node.mix = match_regrets(node.regrets)
            return cards

        def _walk(self, node, me, mine, theirs):
            """Value of each of my cards, counting every deal by how likely the *other* player gets here."""
            if isinstance(node, End):
                return node.payoff @ theirs if me == 0 else -node.payoff.T @ theirs
            children = list(node.moves.values())
            if node.player != me:
                return sum(self._walk(child, me, mine, theirs * p) for child, p in zip(children, node.mix, strict=True))
            values = np.array([self._walk(child, me, mine * p, theirs) for child, p in zip(children, node.mix, strict=True)])
            value = (node.mix * values).sum(axis=0)
            node.regrets += values - value  # how much better would each action have been?
            if self.plus:
                node.regrets = np.maximum(node.regrets, 0)
            node.total += mine * node.mix * (self.rounds if self.plus else 1)
            node.mix = match_regrets(node.regrets)
            return value

        def run(self, rounds):
            for _ in range(rounds):
                self.rounds += 1
                for me in (0, 1):
                    self._walk(self.game, me, np.ones(self.cards), np.ones(self.cards))

        def average(self, node):
            """The part that approaches an equilibrium: the average mix over all rounds."""
            return match_regrets(node.total)

        def _best_reply(self, node, me, theirs):
            if isinstance(node, End):
                return node.payoff @ theirs if me == 0 else -node.payoff.T @ theirs
            children = list(node.moves.values())
            if node.player == me:
                return np.max([self._best_reply(child, me, theirs) for child in children], axis=0)
            mix = self.average(node)
            return sum(self._best_reply(child, me, theirs * p) for child, p in zip(children, mix, strict=True))

        def exploitability(self):
            return sum(self._best_reply(self.game, me, np.ones(self.cards)).sum() for me in (0, 1)) / 2


    def poker():
        """Three cards, one each. Both put in 1 coin; a bet costs 1 more."""

        def showdown(coins):
            return End([[0 if i == j else (coins if i > j else -coins) / 6 for j in range(3)] for i in range(3)])

        def folded(winner):
            return End((1 - np.eye(3)) / 6 * (1 if winner == 0 else -1))

        return Spot(0, {
            "check": Spot(1, {
                "check": showdown(1),
                "bet": Spot(0, {"fold": folded(winner=1), "call": showdown(2)}),
            }),
            "bet": Spot(1, {"fold": folded(winner=0), "call": showdown(2)}),
        })


    def liars_dice(faces=6, highest=-1, player=0):
        """One die each, the highest face is wild. Bid b claims 1 + b // faces dice showing face b % faces."""
        moves = {f"{1 + b // faces} x {b % faces + 1}": liars_dice(faces, b, 1 - player) for b in range(highest + 1, 2 * faces)}
        if highest >= 0:
            face, need = highest % faces, 1 + highest // faces
            shows = np.array([die in (face, faces - 1) for die in range(faces)], dtype=int)
            bid_is_true = shows[:, None] + shows[None, :] >= need
            bidder_wins = 1 if player == 1 else -1  # the player to move doubts the other one's bid
            moves["liar"] = End(np.where(bid_is_true, bidder_wins, -bidder_wins) / faces**2)
        return Spot(player, moves)


    if __name__ == "__main__":
        for name, game in {"poker": poker(), "liar's dice, 4 faces": liars_dice(4)}.items():
            solver = CFR(game, plus=True)
            for rounds in (10, 90, 200):
                solver.run(rounds)
                print(f"{name}, round {solver.rounds}: a perfect opponent wins {solver.exploitability():.5f} per game")
        game = poker()
        solver = CFR(game)
        solver.run(2000)
        print("First bet with Jack, Queen, King:", solver.average(game)[1].round(2))
    '''
    CODE = dedent(CODE).strip() + "\n"

    NET = r'''
    """selfplay.py: a small network learns Liar's Dice by playing itself. Needs NumPy and PyTorch.

        uv run --with numpy --with torch selfplay.py            # with a magnet: gets steadily harder to beat
        uv run --with numpy --with torch selfplay.py --pull 0   # without: may circle

    One die each, sixes wild. A position is the set of bids made so far, stored as the bits of a number.
    The policy sees only its own die and the bids. The critic, used in training only, sees both dice.
    """

    import argparse

    import numpy as np
    import torch
    from torch import nn

    FACES, BIDS = 6, 12  # bid b claims 1 + b // 6 dice showing face b % 6
    LIAR = BIDS  # the 13th action


    def bid_is_true(bid, die, other):
        face, need = bid % FACES, 1 + bid // FACES
        return ((die == face) | (die == 5)).int() + ((other == face) | (other == 5)).int() >= need


    def features(die, history):
        bids = (history[:, None] >> torch.arange(BIDS)) & 1
        return torch.cat([nn.functional.one_hot(die, FACES), bids], dim=1).float()


    def legal_actions(history):
        """Any higher bid; "liar" once there is a bid."""
        highest = torch.where(history > 0, torch.log2(history.float().clamp(min=1)).long(), -1)
        return torch.cat([torch.arange(BIDS) > highest[:, None], history[:, None] > 0], dim=1)


    def network(inputs, outputs):
        return nn.Sequential(nn.Linear(inputs, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, outputs))


    def log_policy(net, die, history):
        logits = net(features(die, history)).masked_fill(~legal_actions(history), -1e9)
        return logits.log_softmax(dim=1)


    @torch.no_grad()
    def play(net, games):
        """Play many games at once. Returns one row per decision, and each game's result for player 0."""
        dice = torch.randint(FACES, (games, 2))
        history, alive, result = torch.zeros(games, dtype=torch.long), torch.arange(games), torch.zeros(games)
        rows, player = [], 0
        while len(alive):
            now, own, other = history[alive], dice[alive, player], dice[alive, 1 - player]
            logp = log_policy(net, own, now)
            action = torch.multinomial(logp.exp(), 1)[:, 0]
            rows.append((alive, own, other, now, action, logp, torch.full_like(alive, player)))
            ends = action == LIAR
            if ends.any():
                bid = torch.log2(now[ends].float()).long()
                caller_wins = ~bid_is_true(bid, own[ends], other[ends])
                result[alive[ends]] = torch.where(caller_wins, 1.0, -1.0) * (1 if player == 0 else -1)
            alive, action = alive[~ends], action[~ends]
            history[alive] |= 1 << action
            player = 1 - player
        game, own, other, now, action, logp, player = (torch.cat(column) for column in zip(*rows, strict=True))
        return own, other, now, action, logp, result[game] * (1 - 2 * player)


    def train(steps=1200, games=512, pull=0.4, rate=1e-3, stride=0.3, seed=0, critic_sees_all=True, report=None):
        torch.manual_seed(seed)
        policy, critic = network(FACES + BIDS, BIDS + 1), network(2 * FACES + BIDS, BIDS + 1)
        learn_policy = torch.optim.Adam(policy.parameters(), lr=rate)
        learn_critic = torch.optim.Adam(critic.parameters(), lr=1e-3)
        for step in range(1, steps + 1):
            fade = max(0.02, 1 - step / steps)  # the pull and the steps shrink together
            for group in learn_policy.param_groups:
                group["lr"] = rate * fade
            own, other, history, action, old, outcome = play(policy, games)
            # What does each action pay? The critic sees both dice, so luck of the deal is no noise to it.
            seen = other if critic_sees_all else torch.zeros_like(other)
            both = torch.cat([features(own, history), nn.functional.one_hot(seen, FACES).float()], dim=1)
            for _ in range(4):
                guess = critic(both).gather(1, action[:, None])[:, 0]
                learn_critic.zero_grad()
                (guess - outcome).square().mean().backward()
                learn_critic.step()
            with torch.no_grad():
                pays = critic(both).masked_fill(~legal_actions(history), 0)
                better = pays - (old.exp() * pays).sum(dim=1, keepdim=True)
            for _ in range(4):
                logp = log_policy(policy, own, history)
                p, legal = logp.exp(), legal_actions(history)
                gain = (p * better).sum(dim=1)
                entropy = -(p * logp.masked_fill(~legal, 0)).sum(dim=1)  # the magnet: "keep mixing"
                moved = (p * (logp - old).masked_fill(~legal, 0)).sum(dim=1)  # don't jump too far at once
                loss = -(gain + pull * fade * entropy - moved / (stride * fade)).mean()
                learn_policy.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                learn_policy.step()
            if report and (step % report == 0 or step == 1):
                yield step, policy


    @torch.no_grad()
    def policy_table(net):
        """The network's choice in all 6 x 4096 situations: table[history, die, action]."""
        history = torch.arange(1 << BIDS).repeat_interleave(FACES)
        die = torch.arange(FACES).repeat(1 << BIDS)
        return log_policy(net, die, history).exp().reshape(1 << BIDS, FACES, BIDS + 1).double().numpy()


    def exploitability(table):
        """What a perfect opponent who knows the policy wins per game, averaged over both seats. 0 is unbeatable."""
        size = 1 << BIDS
        dice = torch.arange(FACES)
        true = np.stack([bid_is_true(b, dice[:, None], dice[None, :]).numpy() for b in range(BIDS)])
        total = 0.0
        for me in (0, 1):
            reach = np.zeros((size, FACES))  # chance that the other player's die and bids lead here
            reach[0] = 1 / FACES
            highest = [m.bit_length() - 1 for m in range(size)]
            player = [m.bit_count() % 2 for m in range(size)]
            for m in range(1, size):
                before = m ^ (1 << highest[m])
                reach[m] = reach[before] * (1 if player[before] == me else table[before, :, highest[m]])
            value = np.zeros((size, FACES))
            for m in range(size - 1, -1, -1):
                after = [value[m | 1 << b] for b in range(highest[m] + 1, BIDS)]
                if player[m] == me:
                    if m:
                        after.append(np.where(true[highest[m]], -1.0, 1.0) @ reach[m])
                    value[m] = np.max(after, axis=0)
                else:
                    value[m] = sum(after)
                    if m:
                        value[m] = value[m] + np.where(true[highest[m]], 1.0, -1.0) @ (reach[m] * table[m, :, LIAR])
            total += value[0].mean()
        return total / 2


    if __name__ == "__main__":
        options = argparse.ArgumentParser()
        options.add_argument("--pull", type=float, default=0.4, help="strength of the magnet; 0 switches it off")
        options.add_argument("--steps", type=int, default=1200)
        options.add_argument("--seed", type=int, default=0)
        options = options.parse_args()
        for step, net in train(options.steps, pull=options.pull, seed=options.seed, report=max(1, options.steps // 10)):
            print(f"step {step:5}: a perfect opponent wins {exploitability(policy_table(net)):.3f} per game")
    '''
    NET = dedent(NET).strip() + "\n"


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


@app.function(hide_code=True)
def part(start, end, code=None):
    """The lines of a program from one definition to another."""
    code = code or CODE
    return dedent(code[code.index(start) : code.index(end)]).strip()


@app.class_definition(hide_code=True)
class Bluff(anywidget.AnyWidget):
    """A rival holds a Jack or a King. Drag how often each one bets, and see what a bet then tells you."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 286" }), say = div("say"); const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); }; box.append(svg, say); el.append(box);
      const Y = v => 212 - 150 * v, back = make("g"), grips = [["jack", 62], ["king", 152]].map(([k, x]) => { const r = make("rect", { x: x - 30, width: 60, height: 14, rx: 5, fill: C.opp, class: "handle", tabindex: 0, role: "slider", "aria-label": `Chance that the ${k} bets` }), go = v => set(k, Math.round(clamp(v, k === "king" ? .5 : 0, 1) * 100) / 100); follow(svg, r, (_, y) => go((212 - y) / 150)); arrows(r, (dx, dy) => go(model.get(k) + .05 * (dx + dy))); return [k, x, r]; }); svg.append(back, ...grips.map(g => g[2]));
      const draw = () => { const b = model.get("jack"), k = model.get("king"), keep = grips[1][2]; while (svg.lastChild !== keep) svg.lastChild.remove(); back.replaceChildren(); const any = b + k > 0, pj = any ? b / (b + k) : 0, call = 2 * pj - 2 * (1 - pj), good = call > -1 + 1e-9, even = Math.abs(call + 1) < .02;
        T(16, 20, "How often your rival bets", { class: "big" }); grips.forEach(([n, x, r]) => { const v = model.get(n); back.append(make("rect", { x: x - 30, y: 62, width: 60, height: 150, rx: 4, fill: C.old, "fill-opacity": .13 }), make("rect", { x: x - 30, y: Y(v), width: 60, height: 150 * v, rx: 3, fill: C.opp, "fill-opacity": .45 })); r.setAttribute("y", Y(v) - 7); T(x, Y(v) - 13, `${Math.round(100 * v)}%`, { "text-anchor": "middle", class: "ink2", style: "font-weight:600" }); T(x, 232, n === "jack" ? "with a Jack" : "with a King", { "text-anchor": "middle" }); T(x, 248, n === "jack" ? "(a bluff)" : "(honest)", { "text-anchor": "middle" }); });
        T(232, 20, "They bet. What do they hold?", { class: "big" }); [["Jack", pj], ["King", 1 - pj]].forEach(([n, v], i) => { const y = 62 + i * 40; T(232, y + 15, n, { class: "ink2" }); R(272, y, 130, 22, C.old, .13); if (any) R(272, y, 130 * v, 22, C.hid); T(410, y + 15, any ? `${Math.round(100 * v)}%` : "?", { class: "ink2" }); }); T(232, 164, "Before the bet: 50% each");
        T(232, 200, "Your Queen", { class: "big" }); [["call", call], ["fold", -1]].forEach(([n, v], i) => { const y = 210 + i * 26; T(232, y + 14, n, { class: "ink2" }); const zero = 340; R(v < 0 ? zero + v * 32 : zero, y, Math.abs(v) * 32, 18, C.me, (n === "call") === good || even ? 1 : .3); svg.append(make("line", { x1: zero, x2: zero, y1: 206, y2: 258, class: "axis" })); T(416, y + 14, any || n === "fold" ? v.toFixed(2).replace("-", "−") : "?", { class: "ink2" }); });
        const X = v => 494 + 226 * v, Z = v => 150 - 300 * v, worst = b => Math.min(b, (k - b) / 2); T(478, 20, "What the rival earns per deal", { class: "big" }); [[0, "0"], [1 / 3, "⅓"]].forEach(([v, s]) => { svg.append(make("line", { x1: X(0), x2: X(1), y1: Z(v), y2: Z(v), class: "grid" })); T(486, Z(v) + 4, s, { "text-anchor": "end" }); }); const pts = Array.from({ length: 101 }, (_, i) => [X(i / 100), Z(worst(i / 100))]); svg.append(make("polyline", { points: path(pts), fill: "none", stroke: C.opp, "stroke-width": 2.5 }), make("circle", { cx: X(b), cy: Z(worst(b)), r: 6, fill: C.opp })); T(607, 248, "how often the Jack bluffs, 0 to 100%", { "text-anchor": "middle" }); T(607, 266, "if you always choose your best reply", { "text-anchor": "middle" });
        say.innerHTML = !any ? "<b>They never bet,</b> so a bet would tell you nothing you could count on." : even ? "<b>Calling and folding now pay the same.</b> Whatever you do, you can't punish this mix. This is the rival's best bluffing rate." : good ? `<b>Too many bluffs: call.</b> A bet means a Jack ${Math.round(100 * pj)}% of the time, and calling pays more than folding.` : `<b>Too few bluffs: fold.</b> A bet means a King ${Math.round(100 * (1 - pj))}% of the time, so their King earns nothing extra.`; };
      return listen(model, ["jack", "king"], draw);
    } };
    """
    )
    _css = BASE_CSS
    jack = traitlets.Float(0.1).tag(sync=True)
    king = traitlets.Float(1.0).tag(sync=True)


@app.class_definition(hide_code=True)
class Regret(anywidget.AnyWidget):
    """Regret matching on a three-way game: the current mix jumps around while the average settles."""

    _esm = (
        BASE
        + RPS
        + r"""
    const spot = p => [26 + 280 * p[1] + 140 * p[2], 274 - 240 * p[2]], tri = g => { g.append(make("polygon", { points: path([[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(spot)), fill: C.old, "fill-opacity": .07, stroke: C.old, "stroke-opacity": .6 })); [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((p, i) => { const [x, y] = spot(p); g.append(make("text", { x, y: i === 2 ? y - 10 : y + 19, "text-anchor": "middle", class: "ink2", style: "font-weight:600" }, HAND[i])); }); };
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 304" }), say = div("say"), all = byRegret(1000); const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); };
      const go = d => set("round", clamp(model.get("round") + d, 0, 1000)); bar.append(button("Next round", () => go(1)), button("+10", () => go(10)), button("+100", () => go(100)), button("Start over", () => set("round", 0))); box.append(bar, svg, say); el.append(box);
      const draw = () => { svg.replaceChildren(); tri(svg); const t = model.get("round"), s = all[t], lately = all.slice(Math.max(0, t - 12), t + 1); svg.append(make("polyline", { points: path(lately.map(x => spot(x.now))), fill: "none", stroke: C.me, "stroke-width": 1.5, "stroke-opacity": .4 }), make("polyline", { points: path(all.slice(0, t + 1).map(x => spot(x.avg))), fill: "none", stroke: C.good, "stroke-width": 2 }));
        const [bx, by] = spot(BALANCE), [nx, ny] = spot(s.now), [ax, ay] = spot(s.avg); svg.append(make("circle", { cx: bx, cy: by, r: 11, class: "ink", "stroke-dasharray": "3 3" }), make("circle", { cx: nx, cy: ny, r: 7, fill: C.me }), make("circle", { cx: ax, cy: ay, r: 6, fill: C.good }));
        [[C.me, "this round's mix"], [C.good, "average of all rounds"]].forEach(([c, n], i) => { svg.append(make("circle", { cx: 372, cy: 218 + i * 22, r: 6, fill: c })); T(386, 222 + i * 22, n); }); svg.append(make("circle", { cx: 372, cy: 262, r: 6, class: "ink", "stroke-dasharray": "3 3" })); T(386, 266, "the balance: 40, 40, 20%");
        T(372, 22, `Round ${t}: regret so far`, { class: "big" }); const m = Math.max(4, ...s.regret.map(Math.abs)); HAND.forEach((h, i) => { const y = 42 + i * 36, v = s.regret[i], z = 520; T(372, y + 16, h, { class: "ink2" }); R(v < 0 ? z + v / m * 76 : z, y, Math.abs(v) / m * 76, 22, v > 0 ? C.me : C.old, v > 0 ? 1 : .5); T(612, y + 16, `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(1)}`, { class: "ink2" }); T(732, y + 16, `plays ${Math.round(100 * s.now[i])}%`, { "text-anchor": "end" }); }); svg.append(make("line", { x1: 520, x2: 520, y1: 36, y2: 142, class: "axis" }));
        T(372, 176, `A perfect rival wins ${loses(s.now).toFixed(2)} against this round's mix`); T(372, 194, `and ${loses(s.avg).toFixed(2)} against the average.`, { class: "ink2", style: "font-weight:600" });
        say.innerHTML = t === 0 ? "<b>Both players start with 60% scissors.</b> Nothing is regretted yet. Press Next round." : t < 25 ? "<b>The current mix overshoots.</b> Each round, both play in proportion to positive regret, and both have just moved." : `<b>The average closes in; the current mix never settles.</b> After ${t} rounds the green dot is the strategy to keep.`; };
      return listen(model, ["round"], draw);
    } };
    """
    )
    _css = BASE_CSS
    round = traitlets.Int(8).tag(sync=True)


@app.class_definition(hide_code=True)
class Solve(anywidget.AnyWidget):
    """Counterfactual regret minimization on three-card poker, one decision at a time."""

    _esm = (
        BASE
        + POKER
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 420" }), say = div("say"), CARD = ["Jack", "Queen", "King"]; const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); }; let s = null, log = [];
      const note = () => log.push([s.t, exploit(s.game, s.now), exploit(s.game, s.average)]), go = d => set("round", Math.min(2000, model.get("round") + d)); bar.append(button("One round", () => go(1)), button("+10", () => go(10)), button("+100", () => go(100)), button("Start over", () => set("round", 0))); box.append(bar, svg, say); el.append(box);
      const catchUp = () => { const n = model.get("round"); if (!s || s.t > n) { const g = poker(); s = solver(g); s.game = g; log = []; note(); } while (s.t < n) { s.step(); if (s.t < 40 || s.t % 10 === 0 || s.t === n) note(); } };
      const WHERE = [["First player", "opens"], ["Second player", "after a check"], ["First player", "checked, now faces a bet"], ["Second player", "faces a bet"]], ORDER = [0, 1, 3, 2];
      const draw = () => { catchUp(); svg.replaceChildren(); const at = model.get("spot"), card = model.get("card");
        ORDER.forEach((k, col) => { const v = s.S[k], x = 58 + col * 172, a = s.average(v), c = v.who ? C.opp : C.me; T(x, 16, WHERE[k][0], { class: "ink2", style: "font-weight:600" }); T(x, 31, WHERE[k][1]); for (let r = 0; r < 3; r++) { const y = 42 + r * 34, on = k === at && r === card, g = make("g", { style: "cursor:pointer", tabindex: 0, role: "button", "aria-label": `${WHERE[k].join(" ")}, ${CARD[r]}` }), pick = () => { model.set("card", r); set("spot", k); }; g.append(make("rect", { x: x - 4, y: y - 3, width: 156, height: 30, rx: 5, fill: C.old, "fill-opacity": on ? .28 : .04 }), make("rect", { x, y: y + 2, width: 100, height: 20, rx: 3, fill: C.old, "fill-opacity": .15 }), make("rect", { x, y: y + 2, width: 100 * v.now[1][r], height: 20, rx: 3, fill: c }), make("rect", { x: x + 100 * a[1][r] - 1.5, y: y - 1, width: 4, height: 26, fill: C.good }), make("text", { x: x + 106, y: y + 17, class: "ink2" }, `${v.acts[1]} ${Math.round(100 * a[1][r])}%`)); g.addEventListener("click", pick); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } }); svg.append(g); } });
        CARD.forEach((n, r) => T(4, 59 + r * 34, n, { class: "ink2" }));
        const v = s.S[at], me = v.who, reach = [1, 1, 1]; let n = s.game.root; v.path.forEach(a => { const i = n.acts.indexOf(a); if (n.who !== me) for (let j = 0; j < 3; j++) reach[j] *= n.now[i][j]; n = n.kids[i]; }); const other = [0, 1, 2].filter(j => j !== card), pay = other.map(j => v.kids.map(k => walk(k, me, ones(3), Float64Array.from([0, 1, 2], x => x === j ? 1 : 0), s.now)[card] * 6));
        T(4, 172, `${v.who ? "Second" : "First"} player, ${CARD[card]}: the next round's sum`, { class: "big" }); const act = v.acts; T(4, 196, "they hold"); T(74, 196, "would get here"); T(214, 196, act[0]); T(270, 196, act[1]);
        const val = [0, 1].map(a => other.reduce((t, j, i) => t + reach[j] * pay[i][a], 0) / 6), mix = val[0] * v.now[0][card] + val[1] * v.now[1][card], f = x => (Math.abs(x) < .005 ? "0" : x.toFixed(2).replace("-", "−"));
        other.forEach((j, i) => { const y = 206 + i * 28; T(4, y + 15, CARD[j], { class: "ink2" }); R(74, y, 80, 20, C.old, .13); R(74, y, 80 * reach[j], 20, C.hid); T(160, y + 15, `${Math.round(100 * reach[j])}%`); [0, 1].forEach(a => T(214 + 56 * a, y + 15, f(pay[i][a]), { class: "ink2" })); });
        svg.append(make("line", { x1: 4, x2: 310, y1: 268, y2: 268, class: "grid" })); [["weighted sum ÷ 6", val], ["better than the mix by", val.map(x => x - mix)], ["total regret", [v.R[0][card], v.R[1][card]]]].forEach(([l, p], i) => { T(4, 288 + i * 22, l, i === 2 ? { class: "ink2", style: "font-weight:600" } : {}); p.forEach((x, a) => T(214 + 56 * a, 288 + i * 22, f(x), { class: "ink2", style: i === 2 ? "font-weight:600" : "" })); }); const q = v.now; T(4, 362, "plays now"); [0, 1].forEach(a => T(214 + 56 * a, 362, `${Math.round(100 * q[a][card])}%`, { class: "ink2" })); T(4, 398, "Green ticks and percentages: the average so far."); T(4, 414, "Click any bar to open its sum.");
        const X = t => 400 + 320 * Math.log10(1 + t) / Math.log10(2001), Y = e => 210 + 150 * -Math.log10(clamp(e, 1e-3, 1)) / 3; T(372, 172, "What a perfect rival wins per game", { class: "big" }); [1, .1, .01, .001].forEach(e => { svg.append(make("line", { x1: 400, x2: 720, y1: Y(e), y2: Y(e), class: "grid" })); T(394, Y(e) + 4, e, { "text-anchor": "end" }); }); [0, 10, 100, 1000].forEach(t => T(X(t), 380, t, { "text-anchor": "middle" })); T(560, 398, "rounds", { "text-anchor": "middle" }); [[1, C.me], [2, C.good]].forEach(([i, c]) => { svg.append(make("polyline", { points: path(log.map(p => [X(p[0]), Y(p[i])])), fill: "none", stroke: c, "stroke-width": 2 })); const p = log[log.length - 1]; svg.append(make("circle", { cx: X(p[0]), cy: Y(p[i]), r: 4, fill: c })); }); svg.append(make("rect", { x: 404, y: 334, width: 10, height: 10, fill: C.me }), make("rect", { x: 404, y: 350, width: 10, height: 10, fill: C.good })); T(420, 343, "current mix"); T(420, 359, "average");
        const o = s.average(s.S[0])[1], e = log[log.length - 1][2]; say.innerHTML = s.t < 3 ? "<b>Everyone starts at 50:50.</b> Each round, every decision does its own small sum from the table and shifts towards what it regrets not doing." : s.t < 100 ? `<b>Round ${s.t}: bad habits go first.</b> Nobody calls with a Jack or folds a King for long.` : `<b>Round ${s.t}: it bluffs, and nobody told it to.</b> The first player bets a Jack ${Math.round(100 * o[0])}% and a King ${Math.round(100 * o[2])}% of the time: about one bluff for three honest bets. A perfect rival wins ${e.toFixed(4)}.`; };
      return listen(model, ["round", "spot", "card"], draw);
    } };
    """
    )
    _css = BASE_CSS
    round = traitlets.Int(2).tag(sync=True)
    spot = traitlets.Int(3).tag(sync=True)
    card = traitlets.Int(1).tag(sync=True)


@app.class_definition(hide_code=True)
class Grow(anywidget.AnyWidget):
    """How fast Liar's Dice outgrows a table."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 246" }), say = div("say"); const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); };
      const [kn, show] = knobs(model, [["dice", "Dice each", 1, 5, 1, v => v], ["faces", "Faces per die", 2, 6, 1, v => v]]); box.append(kn, svg, say); el.append(box);
      const words = n => n < 1e6 ? Math.round(n).toLocaleString("en") : n < 1e9 ? `${+(n / 1e6).toPrecision(3)} million` : n < 1e12 ? `${+(n / 1e9).toPrecision(3)} billion` : n < 1e15 ? `${+(n / 1e12).toPrecision(3)} trillion` : `10^${Math.floor(Math.log10(n))}`, span = s => s < 1 ? `${+(s * 1000).toPrecision(2)} ms` : s < 120 ? `${+s.toPrecision(2)} s` : s < 7200 ? `${Math.round(s / 60)} minutes` : s < 1.7e5 ? `${Math.round(s / 3600)} hours` : s < 6e7 ? `${Math.round(s / 86400)} days` : `${Math.round(s / 3.15e7).toLocaleString("en")} years`, mem = b => { const u = ["bytes", "KB", "MB", "GB", "TB", "PB", "EB", "ZB"]; let i = 0; while (b >= 1000 && i < 7) { b /= 1000; i++; } return `${+b.toPrecision(3)} ${u[i]}`; };
      const draw = () => { show(); svg.replaceChildren(); const k = model.get("dice"), f = model.get("faces"); let hands = 1; for (let i = 1; i <= k; i++) hands = hands * (f - 1 + i) / i; hands = Math.round(hands); const bids = 2 * k * f, n = hands * 2 ** bids, X = v => 20 + 700 * Math.log10(v) / 21;
        T(20, 20, "Situations a player can face", { class: "big" }); R(20, 34, 700, 30, C.old, .13); R(20, 34, X(n) - 20, 30, n > 2e9 ? C.bad : C.me); [0, 3, 6, 9, 12, 15, 18, 21].forEach(e => { svg.append(make("line", { x1: X(10 ** e), x2: X(10 ** e), y1: 64, y2: 70, class: "axis" })); T(X(10 ** e), 84, e < 3 ? "1" : ["1,000", "million", "billion", "10¹²", "10¹⁵", "10¹⁸", "10²¹"][e / 3 - 1], { "text-anchor": "middle" }); });
        [[24576, "this page's game"], [15728640, "research benchmark"], [2e9, "16 GB of memory"]].forEach(([v, s], i) => { svg.append(make("line", { x1: X(v), x2: X(v), y1: 34, y2: 100 + 16 * i, class: "ink", "stroke-dasharray": "3 3", style: "stroke-width:1.5" })); T(X(v) + 5, 104 + 16 * i, s, { class: "ink2" }); });
        [["possible hands", hands.toLocaleString("en")], ["possible bids", bids], ["sets of bids made so far", `2^${bids}`], ["situations", words(n)], ["table, one number each", mem(8 * n)], ["one round of CFR", span(n * 2.1e-7)]].forEach(([a, b], i) => { const x = i < 3 ? 20 : 390, y = 164 + (i % 3) * 30; T(x, y, a); T(x + 330, y, b, { "text-anchor": "end", class: "ink2", style: "font-weight:600" }); svg.append(make("line", { x1: x, x2: x + 330, y1: y + 9, y2: y + 9, class: "grid" })); });
        say.innerHTML = n > 2e9 ? `<b>The table no longer fits.</b> And CFR needs hundreds of rounds, each visiting every situation.` : `<b>Still solvable with a table.</b> Each extra bid doubles the number of situations; add a die and watch.`; };
      return listen(model, ["dice", "faces"], draw);
    } };
    """
    )
    _css = BASE_CSS
    dice = traitlets.Int(1).tag(sync=True)
    faces = traitlets.Int(6).tag(sync=True)


@app.class_definition(hide_code=True)
class Race(anywidget.AnyWidget):
    """Four versions of CFR race on Liar's Dice, computed live."""

    _esm = (
        BASE
        + DICE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 270" }), say = div("say"); const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); };
      const RULES = [["cfr", "CFR", "2 4"], ["cfr+", "CFR+", "8 4"], ["pcfr+", "PCFR+", "12 3 2 3"], ["dcfr", "DCFR", ""]]; let runs = [], stop = null; const go = button("Race for 100 rounds", () => start()); bar.append(go); box.append(bar, svg, say); el.append(box);
      const draw = () => { svg.replaceChildren(); const X = t => 60 + 560 * t / 100, Y = e => 24 + 200 * -Math.log10(clamp(e, 1e-3, 1)) / 3; T(60, 14, "What a perfect rival wins per game", { class: "ink2", style: "font-weight:600" }); [1, .1, .01, .001].forEach(e => { svg.append(make("line", { x1: 60, x2: 620, y1: Y(e), y2: Y(e), class: "grid" })); T(54, Y(e) + 4, e, { "text-anchor": "end" }); }); [0, 25, 50, 75, 100].forEach(t => T(X(t), 246, t, { "text-anchor": "middle" })); T(340, 264, "rounds", { "text-anchor": "middle" }); const ends = [];
        runs.forEach((r, i) => { svg.append(make("polyline", { points: path(r.log.map(p => [X(p[0]), Y(p[1])])), fill: "none", stroke: C.good, "stroke-width": 2.5, "stroke-dasharray": RULES[i][2] })); const p = r.log[r.log.length - 1]; ends.push([Y(p[1]) + 4, X(p[0]) + 8, `${RULES[i][1]}  ${p[1].toFixed(3)}`]); }); ends.sort((a, b) => a[0] - b[0]); ends.forEach((e, i) => { if (i) e[0] = Math.max(e[0], ends[i - 1][0] + 15); T(e[1], e[0], e[2], { class: "ink2 halo" }); }); const t = runs.length ? runs[0].s.t : 0; say.innerHTML = t >= 100 ? "<b>Same walk through the same tree, very different speed.</b> Only the bookkeeping differs: what to do with old and with negative regret." : "Every point is computed in your browser, on all 24,576 situations."; };
      const start = () => { if (stop) stop(); runs = RULES.map(r => ({ s: learner(r[0]), log: [[0, weakness(even())]] })); stop = loop(() => { runs.forEach(r => { for (let i = 0; i < 4; i++) r.s.step(); r.log.push([r.s.t, weakness(r.s.average())]); }); draw(); return runs[0].s.t < 100; }, 30); }; start(); return () => { if (stop) stop(); };
    } };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Noise(anywidget.AnyWidget):
    """Two ways to estimate how good a bid was, from sampled games."""

    _esm = (
        BASE
        + DICE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 250" }), say = div("say"); const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); };
      const tabs = [[0, "Weigh results by 1 / chance"], [1, "Ask a critic that sees both dice"]].map(([v, t]) => { const b = button(t, () => set("way", v)); bar.append(b); return [v, b]; }), [kn, show] = knobs(model, [["games", "Games per estimate", 0, 7, 1, v => 2 ** v]]); box.append(bar, kn, svg, say); el.append(box);
      const s = learner("dcfr"); for (let i = 0; i < 60; i++) s.step(); const p = s.average(), die = 5, bid = 4, N = 200, r = rng(4); sweep(p, 0); const here = 1 << bid, truth = V[here * F + die] - V[die], chance = p.G[here * F + die], known = Array.from({ length: F }, (_, j) => bothKnown(p, die, j)), pool = [[], []];
      for (let k = 0; k < N * 128; k++) { const j = Math.floor(r.u() * F); let x = r.u(), a = 0; for (; a < BIDS - 1; a++) { x -= p.G[(1 << a) * F + die]; if (x < 0) break; } const got = playOut(p, [die, j], 1 << a, r.u); pool[0].push((a === bid ? got / chance : 0) - got); let mean = 0; for (let b = 0; b < BIDS; b++) mean += p.G[(1 << b) * F + die] * known[j][b]; pool[1].push(known[j][bid] - mean); }
      const draw = () => { show(); svg.replaceChildren(); const way = model.get("way"), n = 2 ** model.get("games"), est = Array.from({ length: N }, (_, i) => { let t = 0; for (let k = 0; k < n; k++) t += pool[way][i * 128 + k]; return t / n; }); tabs.forEach(([v, b]) => b.setAttribute("aria-pressed", v === way)); const X = v => 370 + 50 * v, piles = new Map(); T(20, 18, "200 estimates of the regret for one bid", { class: "big" }); svg.append(make("line", { x1: 20, x2: 720, y1: 206, y2: 206, class: "axis" })); [-6, -4, -2, 0, 2, 4, 6].forEach(v => T(X(v), 224, `${v}`.replace("-", "−"), { "text-anchor": "middle" })); T(370, 244, "estimated regret", { "text-anchor": "middle" });
        est.forEach(v => { const b = Math.round(clamp(v, -7, 7) * 8) / 8, k = piles.get(b) || 0; piles.set(b, k + 1); }); const high = Math.max(...piles.values()), dy = Math.min(6, 164 / high); piles.forEach((k, b) => { for (let i = 0; i < k; i++) svg.append(make("circle", { cx: X(b), cy: 202 - i * dy, r: 2.8, fill: C.me, "fill-opacity": .75 })); }); svg.append(make("line", { x1: X(truth), x2: X(truth), y1: 30, y2: 206, stroke: C.good, "stroke-width": 2 })); T(X(truth) + 7, 40, "true value", { class: "ink2 halo" });
        const m = est.reduce((a, x) => a + x, 0) / N, sd = Math.sqrt(est.reduce((a, x) => a + (x - m) ** 2, 0) / N); T(720, 18, `typical error ${sd.toFixed(2)}`, { "text-anchor": "end", class: "ink2", style: "font-weight:600" }); say.innerHTML = way ? "<b>Same games, less noise.</b> In training, a critic may look at both dice, so it can average out the coin flips that come later. Only the luck of the rival's die remains." : `<b>Right on average, wild each time.</b> The bid is chosen ${Math.round(100 * chance)}% of the time, so when it does come up, its result counts ${(1 / chance).toFixed(1)}-fold.`; };
      return listen(model, ["way", "games"], draw);
    } };
    """
    )
    _css = BASE_CSS
    way = traitlets.Int(0).tag(sync=True)
    games = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Spiral(anywidget.AnyWidget):
    """Self-play on a three-way game with a magnet that can be switched on and moved."""

    _esm = (
        BASE
        + RPS
        + r"""
    const spot = p => [26 + 280 * p[1] + 140 * p[2], 274 - 240 * p[2]], tri = g => { g.append(make("polygon", { points: path([[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(spot)), fill: C.old, "fill-opacity": .07, stroke: C.old, "stroke-opacity": .6 })); [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((p, i) => { const [x, y] = spot(p); g.append(make("text", { x, y: i === 2 ? y - 10 : y + 19, "text-anchor": "middle", class: "ink2", style: "font-weight:600" }, HAND[i])); }); };
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 304" }), say = div("say"); const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); };
      const [kn, show] = knobs(model, [["pull", "Magnet's pull", 0, 100, 5, v => (v / 100).toFixed(2)], ["step", "Step size", 2, 50, 2, v => (v / 100).toFixed(2)], ["move", "Move the magnet every", 0, 100, 20, v => v ? `${v} rounds` : "never"], ["rounds", "Rounds", 0, 400, 10, v => v]]); box.append(kn, svg, say); el.append(box);
      const draw = () => { show(); svg.replaceChildren(); tri(svg); const pull = model.get("pull") / 100, every = pull ? model.get("move") : 0, n = model.get("rounds"), all = byMagnet(400, model.get("step") / 100, pull, every), P = all.slice(0, n + 1), end = P[n]; svg.append(make("polyline", { points: path(P.map(x => spot(x.now))), fill: "none", stroke: C.me, "stroke-width": 1.8, "stroke-opacity": .65 })); const [bx, by] = spot(BALANCE), [x, y] = spot(end.now); svg.append(make("circle", { cx: bx, cy: by, r: 11, class: "ink", "stroke-dasharray": "3 3" })); if (pull) { const [mx, my] = spot(end.rho); svg.append(make("rect", { x: mx - 7, y: my - 7, width: 14, height: 14, fill: C.hid, transform: `rotate(45 ${mx} ${my})` })); } svg.append(make("circle", { cx: x, cy: y, r: 6, fill: C.me }));
        const X = t => 410 + 310 * t / 400, Y = v => 200 - 76 * v; T(376, 22, "What a perfect rival wins", { class: "big" }); [0, 1, 2].forEach(v => { svg.append(make("line", { x1: 410, x2: 720, y1: Y(v), y2: Y(v), class: "grid" })); T(402, Y(v) + 4, v, { "text-anchor": "end" }); }); svg.append(make("polyline", { points: path(P.map((q, t) => [X(t), Y(loses(q.now))])), fill: "none", stroke: C.bad, "stroke-width": 2 })); T(565, 222, "rounds, 0 to 400", { "text-anchor": "middle" }); svg.append(make("circle", { cx: 382, cy: 248, r: 6, fill: C.me }), make("circle", { cx: 382, cy: 270, r: 6, class: "ink", "stroke-dasharray": "3 3" })); T(396, 252, "current mix, no averaging"); T(396, 274, "the balance: 40, 40, 20%"); if (pull) { svg.append(make("rect", { x: 376, y: 286, width: 11, height: 11, fill: C.hid, transform: "rotate(45 382 292)" })); T(396, 296, "magnet"); }
        const late = Math.max(...P.slice(-60).map(q => loses(q.now))), now = loses(end.now), [ex, ey] = [x - bx, y - by], d = Math.hypot(ex, ey); say.innerHTML = n < 60 ? "<b>Give it more rounds</b> to see where it goes." : !pull ? "<b>Round and round, and slowly outwards.</b> Each player chases the other's last move. The last mix is no better than the first. Now add some pull." : late < .02 ? "<b>It lands on the balance itself.</b> Each time things settle, the magnet moves there, and its pull stops bending the answer." : late < .35 && late - now < .1 ? `<b>It settles, but ${d < 8 ? "a little" : ""} off target.</b> The magnet holds it back: a perfect rival still wins ${now.toFixed(2)}. ${every ? "Give it more rounds." : "Let the magnet move."}` : "<b>The steps are too big for this pull.</b> More pull or smaller steps will calm it."; };
      return listen(model, ["pull", "step", "move", "rounds"], draw);
    } };
    """
    )
    _css = BASE_CSS
    pull = traitlets.Int(0).tag(sync=True)
    step = traitlets.Int(10).tag(sync=True)
    move = traitlets.Int(0).tag(sync=True)
    rounds = traitlets.Int(300).tag(sync=True)


@app.class_definition(hide_code=True)
class Runs(anywidget.AnyWidget):
    """Measured training runs of a small neural network, with different pulls."""

    _esm = (
        BASE
        + r"""
    const RUNS = [{"name":"No magnet","runs":[[[1,0.7691],[60,0.6553],[120,0.4344],[180,0.7446],[240,0.7379],[300,0.7511],[360,0.7527],[420,0.7451],[480,0.7409],[540,0.7447],[600,0.7495],[660,0.7544],[720,0.7546],[780,0.7561],[840,0.7621],[900,0.7666],[960,0.7688],[1020,0.7698],[1080,0.7696],[1140,0.769],[1200,0.7694]],[[1,0.7742],[60,0.5586],[120,0.481],[180,0.4612],[240,0.4468],[300,0.4271],[360,0.4236],[420,0.4212],[480,0.4212],[540,0.4216],[600,0.4209],[660,0.4202],[720,0.4198],[780,0.42],[840,0.4712],[900,0.936],[960,0.9821],[1020,0.9839],[1080,0.9746],[1140,0.9667],[1200,0.9651]],[[1,0.7744],[60,0.5353],[120,0.3625],[180,0.5281],[240,0.5184],[300,0.5668],[360,0.5377],[420,0.5301],[480,0.4656],[540,0.4497],[600,0.4581],[660,0.4619],[720,0.4567],[780,0.4457],[840,0.4222],[900,0.4223],[960,0.4242],[1020,0.4244],[1080,0.4246],[1140,0.4313],[1200,0.4311]]],"say":"<b>More training doesn't make it reliable.</b> The three runs end at 0.77, 0.97, 0.43. Play hardens into a habit that a perfect rival punishes, and one run suddenly gets much worse."},{"name":"Magnet, fading","runs":[[[1,0.7706],[60,0.4223],[120,0.3699],[180,0.3896],[240,0.3451],[300,0.3442],[360,0.2972],[420,0.3116],[480,0.2779],[540,0.2464],[600,0.2146],[660,0.1959],[720,0.1741],[780,0.1413],[840,0.1436],[900,0.1264],[960,0.1266],[1020,0.101],[1080,0.1034],[1140,0.0985],[1200,0.0969]],[[1,0.775],[60,0.4162],[120,0.387],[180,0.3678],[240,0.3369],[300,0.3046],[360,0.31],[420,0.2794],[480,0.2551],[540,0.2331],[600,0.2305],[660,0.2121],[720,0.1815],[780,0.1577],[840,0.1427],[900,0.1245],[960,0.1125],[1020,0.0985],[1080,0.0992],[1140,0.0951],[1200,0.0985]],[[1,0.7751],[60,0.4154],[120,0.3668],[180,0.3577],[240,0.3357],[300,0.3195],[360,0.3047],[420,0.2839],[480,0.2521],[540,0.2303],[600,0.2109],[660,0.2041],[720,0.1847],[780,0.1741],[840,0.1606],[900,0.1251],[960,0.1151],[1020,0.1279],[1080,0.1195],[1140,0.1291],[1200,0.1301]]],"say":"<b>Now training helps.</b> Pull and steps shrink together. The three runs end at 0.10, 0.10, 0.13. Not yet unbeatable: the exact methods of section 3 reach 0.002 in this small game."},{"name":"Magnet, critic sees one die","runs":[[[1,0.7708],[60,0.4325],[120,0.3992],[180,0.369],[240,0.3531],[300,0.3292],[360,0.3211],[420,0.2845],[480,0.2752],[540,0.3033],[600,0.3221],[660,0.3063],[720,0.4191],[780,0.5347],[840,0.33],[900,0.5212],[960,0.353],[1020,0.3089],[1080,0.4262],[1140,0.4555],[1200,0.3936]],[[1,0.7742],[60,0.4352],[120,0.3837],[180,0.3805],[240,0.3514],[300,0.3314],[360,0.2928],[420,0.289],[480,0.2819],[540,0.2566],[600,0.2354],[660,0.2102],[720,0.199],[780,0.2259],[840,0.2554],[900,0.2825],[960,0.3109],[1020,0.4588],[1080,0.3426],[1140,0.3925],[1200,0.3437]],[[1,0.7749],[60,0.4179],[120,0.3941],[180,0.3576],[240,0.3471],[300,0.3294],[360,0.2926],[420,0.2758],[480,0.3062],[540,0.2935],[600,0.2584],[660,0.2342],[720,0.317],[780,0.3045],[840,0.426],[900,0.3733],[960,0.3936],[1020,0.2968],[1080,0.3276],[1140,0.4737],[1200,0.4513]]],"say":"<b>Good at first, then unsteady.</b> Without seeing the rival's die, the critic's advice is noisier. As the pull fades, noise wins: the runs end at 0.39, 0.34, 0.45."}];
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 262" }), say = div("say"); const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); };
      const tabs = RUNS.map((r, i) => { const b = button(r.name, () => set("pick", i)); bar.append(b); return b; }); box.append(bar, svg, say); el.append(box);
      const draw = () => { svg.replaceChildren(); const k = model.get("pick"), X = t => 60 + 640 * t / 1200, Y = v => 214 - 184 * v; tabs.forEach((b, i) => b.setAttribute("aria-pressed", i === k)); T(60, 16, "What a perfect rival wins per game against the network", { class: "ink2", style: "font-weight:600" }); [0, .25, .5, .75, 1].forEach(v => { svg.append(make("line", { x1: 60, x2: 700, y1: Y(v), y2: Y(v), class: "grid" })); T(52, Y(v) + 4, v, { "text-anchor": "end" }); }); [0, 300, 600, 900, 1200].forEach(t => T(X(t), 234, t, { "text-anchor": "middle" })); T(380, 254, "training steps of 512 games", { "text-anchor": "middle" }); [...RUNS.keys()].filter(i => i !== k).concat(k).forEach(i => RUNS[i].runs.forEach(r => svg.append(make("polyline", { points: path(r.map(p => [X(p[0]), Y(p[1])])), fill: "none", stroke: i === k ? C.me : C.old, "stroke-width": i === k ? 2.4 : 1, "stroke-opacity": i === k ? 1 : .35 })))); say.innerHTML = RUNS[k].say; };
      return listen(model, ["pick"], draw);
    } };
    """
    )
    _css = BASE_CSS
    pick = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Announce(anywidget.AnyWidget):
    """Drag a mix you announce beforehand: the value of the position moves with it."""

    _esm = (
        BASE
        + RPS
        + r"""
    const spot = p => [26 + 280 * p[1] + 140 * p[2], 274 - 240 * p[2]], tri = g => { g.append(make("polygon", { points: path([[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(spot)), fill: C.old, "fill-opacity": .07, stroke: C.old, "stroke-opacity": .6 })); [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((p, i) => { const [x, y] = spot(p); g.append(make("text", { x, y: i === 2 ? y - 10 : y + 19, "text-anchor": "middle", class: "ink2", style: "font-weight:600" }, HAND[i])); }); };
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 304" }), say = div("say"); const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); };
      const tabs = [[0, "Look ahead as in chess"], [1, "Count what they believe"]].map(([v, t]) => { const b = button(t, () => set("believe", v)); bar.append(b); return [v, b]; }); box.append(bar, svg, say); el.append(box); const back = make("g"), heat = make("g"); for (let i = 0; i <= 20; i++) for (let j = 0; i + j <= 20; j++) { const q = [i / 20, j / 20, 1 - (i + j) / 20], [cx, cy] = spot(q), v = loses(q); heat.append(make("circle", { cx, cy, r: 6, fill: v < .35 ? C.good : C.bad, "fill-opacity": v < .35 ? .75 - 1.6 * v : .08 + .28 * v })); } tri(back); const dot = make("circle", { r: 9, fill: C.me, class: "handle", tabindex: 0, role: "slider", "aria-label": "Announced mix" }); svg.append(back, heat, dot);
      const go = (x, y) => { let s = clamp((274 - y) / 240, 0, 1), p = clamp((x - 26 - 140 * s) / 280, 0, 1 - s); set("mix", [1 - s - p, p, s].map(v => Math.round(v * 100) / 100)); }; follow(svg, dot, go); arrows(dot, (dx, dy) => { const [x, y] = spot(model.get("mix")); go(x + 6 * dx, y - 6 * dy); });
      const draw = () => { while (svg.lastChild !== dot) svg.lastChild.remove(); const on = model.get("believe"), q = model.get("mix"), v = pays(q), best = Math.max(...v), [cx, cy] = spot(q); tabs.forEach(([k, b]) => b.setAttribute("aria-pressed", k === on)); heat.style.display = on ? "" : "none"; dot.setAttribute("cx", cx); dot.setAttribute("cy", cy);
        if (on) { T(372, 22, "Your rival knows your mix and replies", { class: "big" }); HAND.forEach((h, i) => { const y = 44 + i * 36, z = 540; T(372, y + 16, h, { class: "ink2" }); R(v[i] < 0 ? z + 50 * v[i] : z, y, 50 * Math.abs(v[i]), 22, C.opp, v[i] > best - 1e-9 ? 1 : .35); T(732, y + 16, `wins ${v[i].toFixed(2).replace("-", "−")}`, { "text-anchor": "end" }); }); svg.append(make("line", { x1: 540, x2: 540, y1: 38, y2: 146, class: "axis" })); T(372, 186, `Value of the position for you: ${(-best).toFixed(2).replace("-0.00", "0").replace("-", "−")}`, { class: "big" }); T(372, 214, `You announced ${q.map((x, i) => `${Math.round(100 * x)}% ${HAND[i].toLowerCase()}`).join(", ")}.`); T(372, 234, "Green: hard to punish. Red: easy to punish."); }
        else { T(372, 22, "You move first, your rival moves next", { class: "big" }); HAND.forEach((h, i) => { const y = 44 + i * 36; T(372, y + 16, `play ${h.toLowerCase()}`, { class: "ink2" }); T(500, y + 16, "position worth 0 in balanced play", { class: "ink2" }); }); T(372, 186, "All three look the same: 0, 0, 0", { class: "big" }); T(372, 214, "The blue dot could be anywhere."); }
        say.innerHTML = !on ? "<b>Values per position say nothing here.</b> Chess programs store one value per position. With those, 100% rock looks as good as the balance, and a rival who notices wins every time." : best < .03 ? "<b>Best possible: nothing left to punish.</b> The position now includes what your rival believes about your hidden move, and searching over that finds the balance." : `<b>The same position, another value.</b> It depends on the mix you are known to play. A rival who knows this one answers with ${HAND[v.indexOf(best)].toLowerCase()}.`; };
      return listen(model, ["mix", "believe"], draw);
    } };
    """
    )
    _css = BASE_CSS
    mix = traitlets.List([0.7, 0.2, 0.1]).tag(sync=True)
    believe = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Think(anywidget.AnyWidget):
    """Take a half-trained player and let it think once more at the table."""

    _esm = (
        BASE
        + DICE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 214" }), say = div("say"); const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); };
      const [kn, show] = knobs(model, [["trained", "Rounds of training", 1, 60, 1, v => v], ["extra", "Size of the extra step", 0, 30, 1, v => (v / 10).toFixed(1)]]); box.append(kn, svg, say); el.append(box); const saved = [even()], SIZES = [0, .3, .6, 1, 1.5, 2, 2.5, 3], cache = new Map(); const at = n => { while (saved.length <= n) { const t = saved.length; saved.push(magnet(saved[t - 1], 1 / Math.sqrt(t), .3 / Math.sqrt(t))); } return saved[n]; };
      const draw = () => { show(); svg.replaceChildren(); const n = model.get("trained"), z = model.get("extra") / 10, p = at(n); if (!cache.has(n)) cache.set(n, SIZES.map(s => weakness(s ? magnet(p, s, .1, p) : p))); const c = cache.get(n), w = c[0], a = z ? weakness(magnet(p, z, .1, p)) : w, top = Math.max(.1, ...c) * 1.1, X = v => 420 + 100 * v, Y = v => 176 - 146 * v / top; T(16, 20, "What a perfect rival wins per game", { class: "big" }); [["plays from training alone", w, C.old], ["thinks again first", a, C.me]].forEach(([l, v, f], i) => { const y = 50 + i * 60; T(16, y, l, { class: "ink2" }); R(16, y + 8, 300 * v / top, 24, f); T(24 + 300 * v / top, y + 25, v.toFixed(3), { class: "ink2", style: "font-weight:600" }); });
        [0, 1, 2, 3].forEach(v => T(X(v), 194, v, { "text-anchor": "middle" })); T(570, 210, "size of the extra step", { "text-anchor": "middle" }); svg.append(make("line", { x1: 420, x2: 720, y1: 176, y2: 176, class: "axis" }), make("line", { x1: 420, x2: 720, y1: Y(w), y2: Y(w), stroke: C.old, "stroke-dasharray": "4 4" }), make("polyline", { points: path(c.map((v, i) => [X(SIZES[i]), Y(v)])), fill: "none", stroke: C.me, "stroke-width": 2 }), make("circle", { cx: X(z), cy: Y(a), r: 6, fill: C.me })); say.innerHTML = !z ? "<b>No extra thinking.</b> Raise the size of the extra step." : a < w - .003 ? `<b>One more step at the table removes ${Math.round(100 * (1 - a / w))}% of the weakness.</b> No new training, just the training update once more, from the position in front of it.` : a > w + .003 ? "<b>Too bold: the extra step does harm.</b> The better the player, the smaller the step has to be." : "<b>Almost no change.</b> This player is already good for one plain step to improve much."; };
      return listen(model, ["trained", "extra"], draw);
    } };
    """
    )
    _css = BASE_CSS
    trained = traitlets.Int(8).tag(sync=True)
    extra = traitlets.Int(10).tag(sync=True)


@app.class_definition(hide_code=True)
class Play(anywidget.AnyWidget):
    """Play Liar's Dice against a solved strategy, and see what your bids give away."""

    _esm = (
        BASE
        + DICE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"), foot = div("bar"); const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }, set = (k, v) => { model.set(k, v); model.save_changes(); };
      // Honest: bids only what its own die proves, as low as possible; doubts everything else.
      const honest = () => { const p = table(); for (let m = 0; m < ALL; m++) for (let c = 0; c < F; c++) { let b = TOP[m] + 1; while (b < F && !holds(c, b)) b++; if (b < F) p.G[(m | 1 << b) * F + c] = 1; else if (m) p.L[m * F + c] = 1; } return p; };
      const s = learner("dcfr"); for (let i = 0; i < 80; i++) s.step(); const best = s.average(), BOTS = [["The solver", best], ["Honest Hanna", honest()], ["Random Ron", even()]], weak = BOTS.map(b => weakness(b[1])); let m, seat, die, over, words, said, games = 0, net = 0, bot = 0, first = 1;
      const pick = (w, u = Math.random()) => { let i = 0; for (; i < w.length - 1; i++) { u -= w[i]; if (u < 0) break; } while (i > 0 && !w[i]) i--; return i; }, name = b => `${1 + Math.floor(b / F) === 1 ? "one" : "two"} ${b % F + 1}${b < F ? "" : "s"}`, mixAt = (p, c) => Array.from({ length: BIDS + 1 }, (_, b) => b === BIDS ? m ? p.L[m * F + c] : 0 : b > TOP[m] ? p.G[(m | 1 << b) * F + c] : 0);
      const finish = by => { const b = TOP[m], ok = TRUE[b][die[0]][die[1]], caller = by, win = ok ? caller !== seat : caller === seat; over = true; games++; net += win ? 1 : -1; words = `<b>${win ? "You win." : "You lose."}</b> ${by === seat ? "You" : "The rival"} doubted “${name(b)}”. The dice were ${die[seat] + 1} (yours) and ${die[1 - seat] + 1}: the bid was ${ok ? "true" : "false"}.`; };
      const move = (a, who) => { if (a === BIDS) { said.push([who, "liar!"]); finish(who); } else { said.push([who, name(a)]); m |= 1 << a; } }, reply = () => { if (over || WHO[m] === seat) return; move(pick(mixAt(BOTS[bot][1], die[1 - seat])), 1 - seat); }, deal = () => { m = 0; said = []; over = false; words = ""; first = 1 - first; seat = first; die = [0, 1].map(() => Math.floor(Math.random() * F)); reply(); draw(); }, act = a => { if (over) return; move(a, seat); reply(); draw(); };
      const tabs = BOTS.map(([n], i) => { const b = button(n, () => { bot = i; games = net = 0; first = 1; deal(); }); bar.append(b); return b; }), again = button("New game", () => deal()), hint = button("Show the solver's advice", () => set("hint", !model.get("hint"))); foot.append(again, hint); box.append(bar, svg, foot, say); el.append(box);
      const PIP = [[[0, 0]], [[-1, -1], [1, 1]], [[-1, -1], [0, 0], [1, 1]], [[-1, -1], [1, -1], [-1, 1], [1, 1]], [[-1, -1], [1, -1], [0, 0], [-1, 1], [1, 1]], [[-1, -1], [1, -1], [-1, 0], [1, 0], [-1, 1], [1, 1]]], cube = (x, y, v, c) => { R(x, y, 56, 56, c, 1, { rx: 9 }); if (v === null) T(x + 28, y + 37, "?", { "text-anchor": "middle", style: "font-size:26px;font-weight:700;fill:#fff" }); else PIP[v].forEach(([a, b]) => svg.append(make("circle", { cx: x + 28 + 15 * a, cy: y + 28 + 15 * b, r: 5, fill: "#fff" }))); };
      const guess = who => { const w = Array.from({ length: F }, () => 1); let k = 0; for (let b = 0; b < BIDS; b++) if (m >> b & 1) { if (WHO[k] === who) for (let c = 0; c < F; c++) w[c] *= best.G[(k | 1 << b) * F + c] + 1e-6; k |= 1 << b; } const t = sum6(w); return w.map(x => x / t); }, sum6 = a => a.reduce((x, y) => x + y, 0);
      const draw = () => { svg.replaceChildren(); tabs.forEach((b, i) => b.setAttribute("aria-pressed", i === bot)); hint.setAttribute("aria-pressed", model.get("hint")); again.textContent = over ? "New game" : "Deal again"; cube(16, 26, die[seat], C.me); T(44, 98, "you", { "text-anchor": "middle" }); cube(100, 26, over ? die[1 - seat] : null, C.opp); T(128, 98, "rival", { "text-anchor": "middle" });
        T(190, 34, "Said so far", { class: "ink2", style: "font-weight:600" }); if (!said.length) T(190, 56, "nothing: you open"); said.slice(-8).forEach(([w, t], i) => { const x = 190 + (i % 4) * 66, y = 44 + Math.floor(i / 4) * 28; R(x, y, 60, 22, w === seat ? C.me : C.opp, .22); T(x + 30, y + 15, t, { "text-anchor": "middle", class: "ink2" }); });
        const adv = mixAt(best, die[seat]), mine = !over && WHO[m] === seat; T(16, 134, "Your bid (sixes count as any number)", { class: "ink2", style: "font-weight:600" }); for (let a = 0; a <= BIDS; a++) { const x = a === BIDS ? 412 : 16 + (a % F) * 65, y = a === BIDS ? 146 : 146 + Math.floor(a / F) * 58, ok = mine && (a === BIDS ? m > 0 : a > TOP[m]), h = a === BIDS ? 104 : 46, g = make("g", ok ? { style: "cursor:pointer", tabindex: 0, role: "button", "aria-label": a === BIDS ? "Call liar" : `Bid ${name(a)}` } : { opacity: .3 }); g.append(make("rect", { x, y, width: a === BIDS ? 54 : 60, height: h, rx: 6, fill: a === BIDS ? C.bad : C.me, "fill-opacity": .14, stroke: a === BIDS ? C.bad : C.me, "stroke-opacity": .5 }), make("text", { x: x + (a === BIDS ? 27 : 30), y: y + (a === BIDS ? 46 : 19), "text-anchor": "middle", class: "ink2" }, a === BIDS ? "liar!" : name(a))); if (ok && model.get("hint")) { g.append(make("rect", { x: x + 6, y: y + h - 18, width: 42 * adv[a], height: 5, fill: C.good }), make("text", { x: x + 6, y: y + h - 4, style: "font-size:10px" }, `${Math.round(100 * adv[a])}%`)); } if (ok) { g.addEventListener("click", () => act(a)); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(a); } }); } svg.append(g); }
        const show = (title, w, y, real) => { T(500, y, title, { class: "ink2", style: "font-weight:600" }); w.forEach((v, c) => { const x = 500 + c * 39; R(x, y + 12, 32, 70, C.old, .12); R(x, y + 82 - 70 * v, 32, 70 * v, C.hid); T(x + 16, y + 97, c + 1, { "text-anchor": "middle", class: c === real ? "ink2" : "", style: c === real ? "font-weight:700" : "" }); }); }; show("What your bids say about your die", guess(seat), 20, die[seat]); show("What their bids say about theirs", guess(1 - seat), 146, over ? die[1 - seat] : -1); T(500, 262, bot === 0 ? "Both guesses assume solver play." : "Both guesses assume solver play,"); if (bot) T(500, 278, "which this rival doesn't follow.");
        T(16, 288, `Games: ${games}`, { class: "big" }); T(130, 288, `You are ${net > 0 ? "+" : net < 0 ? "−" : ""}${Math.abs(net)}`, { class: "big" }); T(16, 312, `A perfect player would win ${weak[bot].toFixed(bot ? 2 : 3)} per game against ${bot ? BOTS[bot][0] : "the solver"}.`); say.innerHTML = words || (m ? "Raise the bid, or call “liar!”" : "Open with any bid. True or not is up to you."); };
      model.on("change:hint", draw); deal(); return () => model.off("change:hint", draw);
    } };
    """
    )
    _css = BASE_CSS
    hint = traitlets.Bool(False).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Games with secrets: from regret to superhuman bluffing

    In chess, both players see everything. In poker and Liar's Dice they don't, and what is hidden is **not random noise**: a rival who bets is telling you something, perhaps a lie. This page shows how programs learn to play such games well.

    We use two small games. In **three-card poker**, two players get one card each from Jack, Queen, King. In **Liar's Dice**, each hides one die and they raise bids until someone calls "liar!".
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. A bet is a message<br/>so you must mix"] -->|"nobody tells you<br/>the right mix"| B["2. Regret finds it<br/>CFR"]
        B -->|"but it visits<br/>everything"| C["3. Bigger games<br/>faster, sampled, neural CFR"]
        C -->|"drop the average,<br/>stop the circling"| D["4. Self-play<br/>with a magnet"]
        D -->|"then think again<br/>at the table"| E["5. Search<br/>with beliefs"]
        E -.->|"beliefs come<br/>from how you play"| A
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: expected value": mo.md(r"""
            Win 2 coins with chance ¼, lose 2 with chance ¾. Over many games you average $\frac14 \cdot 2 + \frac34 \cdot (-2) = -1$ coin per game. That average is the **expected value**: each result times its chance, added up.
            """),
            "Optional refresher: chances after a hint": mo.md(r"""
            100 rivals hold a Jack, 100 a King. Suppose 33 of the Jacks bet, and all 100 Kings. You see a bet, so only those 133 remain, and 33 of them hold a Jack: a chance of $33/133 \approx 25\%$, no longer 50%. The hint changed the group you count in.
            """),
            "Optional refresher: logarithms and the distance between two mixes": mo.md(r"""
            $\ln x$ asks "$e$ to which power gives $x$?", so $\ln 1 = 0$, and $\ln x$ falls without limit as $x$ nears 0.

            To compare a mix $p$ with a mix $e$, this page uses $D(e, p) = \sum_a e_a \ln \frac{e_a}{p_a}$ (the *Kullback–Leibler divergence*). It is 0 when the mixes are equal and positive otherwise.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. A bet is a message

    Both put in 1 coin. You hold the Queen and your rival bets 1 more. **Call** and you win or lose 2; **fold** and you lose 1. Drag the gold handles to change how your rival plays.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Bluff())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The bet itself carries news, and *how much* depends on the rival's habits. So there is no fixed "chance that they hold a Jack", as there is for a shuffled deck.

    Which bluffing rate leaves you nothing to exploit? Say the King always bets and the Jack bets with chance $b$.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"P(J \mid \text{bet}) = \frac{b}{1+b}",
                "Jack and King are equally likely. Only bets count: b from Jacks, 1 from Kings.",
            ),
            (
                r"\text{call} = 2 \cdot \frac{b}{1+b} - 2 \cdot \frac{1}{1+b}",
                "Win 2 against a Jack, lose 2 against a King.",
            ),
            (
                r"\frac{2b - 2}{1+b} = -1",
                "You are indifferent when calling pays the same as folding, which loses 1.",
            ),
            (
                r"2b - 2 = -1 - b \;\Rightarrow\; b = \frac{1}{3}",
                "Bluff more and you should call. Bluff less and you should fold.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    When neither player can gain by changing alone, the pair of mixes is a **Nash equilibrium**. In two-player games where one wins what the other loses, playing your half of it means that no rival beats you on average, even one who knows your strategy.

    **Why does ordinary learning struggle?** "Find what works best against this rival" gives a fixed answer: always call, or always fold. The rival adapts, your answer turns bad, and both chase each other in circles.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. Regret finds the balance

    Nobody hands you the right mix, so learn it. After each round ask of every action: *how much better would I have done with it?* The running total is its **regret**. Then play each action in proportion to its positive regret.

    Try it on rock-paper-scissors where any win or loss with scissors **counts double**. Both players learn by the same rule.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Regret())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Why can't regret run away? Let $R^+$ be the positive regrets, $p$ the mix proportional to them, $v$ what the actions pay, and $r_a = v_a - p \cdot v$ the new regret.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"R^+ \cdot r = R^+ \cdot v - \left(\sum_a R^+_a\right) (p \cdot v)",
                "Multiply matching entries and add up.",
            ),
            (
                r"R^+ \cdot r = 0",
                "Since p is R⁺ divided by its sum, both parts are equal. New regret is at right angles to old.",
            ),
            (
                r"|R^+_{new}|^2 \le |R^+ + r|^2 = |R^+|^2 + |r|^2",
                "Clipping at 0 only shortens. At right angles, Pythagoras holds.",
            ),
            (
                r"|R^+|^2 \le T \cdot A \Delta^2",
                "After T rounds with A actions, if payoffs differ by at most Δ.",
            ),
            (
                r"\frac{1}{T} \max_a R_a \le \Delta \sqrt{\frac{A}{T}}",
                "Take the root and divide by T: average regret goes to 0, whatever the rival does.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    And why is small regret what we want? Say player 1 wins $u(p, q)$ from player 2, both have average regret at most $\varepsilon$, and $\bar p, \bar q$ are their **average** mixes and $\bar u$ the average result.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"u(p, \bar q) \le \bar u + \varepsilon \text{ for every } p",
                "Player 1's regret: no fixed p would have won over ε more per round.",
            ),
            (
                r"u(\bar p, q) \ge \bar u - \varepsilon \text{ for every } q",
                "The same for player 2, who wants u small.",
            ),
            (
                r"\max_p u(p, \bar q) - \min_q u(\bar p, q) \le 2\varepsilon",
                "Subtract. This is what two perfect rivals gain together.",
            ),
            (
                r"\varepsilon \to 0 \;\Rightarrow\; \text{equilibrium}",
                "So the averages approach an equilibrium. Nothing here says that about the current mixes.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### From one choice to a whole game

    A poker game has many decisions, and you can't tell situations apart that differ only in the rival's card. **Counterfactual regret minimization** ([CFR, 2007](https://papers.nips.cc/paper_files/paper/2007/file/08d98638c6fcd194a4b1e6992063e944-Paper.pdf)) runs regret matching separately at every *decision as you see it*. One question remains: how likely is each hidden card there?

    CFR weighs each card by how likely **the rival** would have come here with it (purple), as if you had tried to get here yourself. That is where the "message" from section 1 enters.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Solve())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The paper proves that a player's total regret is at most the sum of these small regrets. So if every decision takes care of itself, the average strategy approaches an equilibrium, **bluffs included**.

    This page scores a strategy by what a **perfect rival** who knows it wins per game, averaged over both seats. Zero means unbeatable. (Researchers call it *exploitability*.)
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "The whole method in Python. One walk handles all cards at once, as rows of numbers:"
            ),
            mo.ui.tabs(
                {
                    "Walk": mo.md(f"```python\n{part('    def _walk', '    def run(')}\n```"),
                    "Match regrets": mo.md(
                        f"```python\n{part('def match_regrets', 'class CFR')}\n```"
                    ),
                    "Perfect rival": mo.md(
                        f"```python\n{part('    def _best_reply', 'def poker')}\n```"
                    ),
                    "Poker": mo.md(f"```python\n{part('def poker', 'def liars_dice')}\n```"),
                    "Liar's Dice": mo.md(
                        f"```python\n{part('def liars_dice', 'if __name__')}\n```"
                    ),
                }
            ),
            mo.download(CODE.encode(), filename="bluff.py", label="Download bluff.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Your turn.** This version of regret matching has a mistake: it lets negative regret through. Fix it.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        value=dedent(
            """
            def regret_matching(regrets):
                # regrets: one number per action, such as [3, -2, 1]
                total = sum(regrets)
                if total <= 0:
                    return [1 / len(regrets)] * len(regrets)
                return [r / total for r in regrets]
            """
        ).strip(),
        language="python",
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _cases = [
        ("all positive", [3, 1], [0.75, 0.25]),
        ("one negative", [3, -2, 1], [0.75, 0, 0.25]),
        ("negatives outweigh the rest", [1, -5], [1, 0]),
        ("nothing to regret", [-1, -2], [0.5, 0.5]),
    ]
    try:
        _got = run_reader_code(
            editor.value, "regret_matching", [(regrets,) for _, regrets, _ in _cases]
        )
        _right = [
            len(got) == len(want) and all(abs(g - x) < 1e-9 for g, x in zip(got, want, strict=True))
            for (_, _, want), got in zip(_cases, _got, strict=True)
        ]
        _text = "\n".join(
            f"- {'✅' if ok else '❌'} {name}: `{regrets}` gives `{[round(g, 2) for g in got]}`, expected `{want}`"
            for (name, regrets, want), got, ok in zip(_cases, _got, _right, strict=True)
        ) + (
            "\n\n**Correct.** Actions you don't regret get no chance at all."
            if all(_right)
            else "\n\nHint: replace each negative regret by 0 *before* adding up."
        )
    except Exception as error:  # noqa: BLE001
        _text = f"❌ {type(error).__name__}: {error}"
    mo.md(_text)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. Where CFR hits a wall

    Every round of plain CFR visits **every situation**. Three-card poker has 12. Watch what more dice do.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Grow())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Two-player limit hold'em has about 10^18 states. So the first poker programs *grouped similar hands* and solved the smaller game, which loses detail. Later work attacks CFR's problems one at a time:

    | Challenge | Idea | Why it works | Price |
    | :--- | :--- | :--- | :--- |
    | Many rounds needed | [CFR+](https://arxiv.org/abs/1407.5042): never store negative regret | an action that turns good is tried at once, with no old debt to repay | more bookkeeping |
    | Early rounds are bad play | [DCFR](https://arxiv.org/abs/1809.04040): fade old rounds | first mistakes stop haunting the average | fading speeds to choose |
    | Always one step late | [predictive CFR+](https://arxiv.org/abs/2007.14358): guess that the next regret repeats the last | you answer the next round, not the previous one | no gain when guesses are bad |
    | Can't visit everything | sample some games | each round is far cheaper | noise |
    | Can't store everything | [Deep CFR](https://arxiv.org/abs/1811.00164): a network predicts regret | similar situations share what was learned | large memories of past games, errors |

    The first three change only a few lines. Race them on Liar's Dice with one die each, where **sixes count as any number**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Race())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The ranking depends on the game: on three-card poker, predictive CFR+ wins by far.

    ### Sampling brings noise

    With sampled games you see the result of *one* bid. To be fair to rare bids, plain sampling counts them more: a bid made 1 time in 6 counts 6-fold. Average more games, or switch the method.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Noise())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Noise is worse for networks, which must *learn* from these numbers. [DREAM](https://arxiv.org/abs/2006.10410) subtracts a learned guess, [ESCHER](https://arxiv.org/abs/2206.04122) drops the weighting and asks a learned value instead, and [Deep PDCFR+](https://arxiv.org/abs/2511.08174) (2026) combines such guesses with fading and clipping.

    One nuisance is left: CFR's guarantee is for the **average** of all rounds. With networks, that means storing past games or training a second network to imitate the average.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. Self-play with a magnet

    It would be simpler if the *current* player became good, as in ordinary reinforcement learning. But section 1 warned about circling. Here both players nudge their mix towards what pays. Start without a magnet, then add pull.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Spiral())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The magnet is a reference mix $\rho$. Each player's reward gets a small penalty for straying from it, of strength $\alpha$. Take tiny steps, both players using the same mix $p$, and let $e$ be the balance *including* the penalty.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"g_a = v_a - \alpha \ln \frac{p_a}{\rho_a}",
                "What action a earns: its pay, minus the magnet's penalty.",
            ),
            (
                r"\frac{dp_a}{dt} = p_a (g_a - p \cdot g)",
                "The nudge: actions that earn more than average grow.",
            ),
            (
                r"\frac{d}{dt} D(e, p) = -(e - p) \cdot g",
                "Differentiate the distance from the refresher, using that e and p both add up to 1.",
            ),
            (
                r"\alpha = 0: \; \frac{d}{dt} D(e, p) = 0",
                "My win is your loss, so (e − p)·v = 0. The distance never changes: a circle.",
            ),
            (
                r"\alpha > 0: \; \frac{d}{dt} D = -\alpha \, [D(e,p) + D(p,e)]",
                "The pay still cancels, but the magnet's part does not.",
            ),
            (
                r"D \le D_0 \, e^{-\alpha t}",
                "Both terms are positive, so the distance shrinks at least this fast: a spiral inwards.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    With steps that aren't tiny, circles even grow outwards. That gives the recipe three rules: **some pull, small steps, and a magnet that moves or fades**, so that the penalty doesn't bend the final answer.

    | Method | Magnet | Known for |
    | :--- | :--- | :--- |
    | [R-NaD / DeepNash](https://arxiv.org/abs/2206.15378) | moves to where play settled | expert level at Stratego, without search |
    | [MMD](https://arxiv.org/abs/2206.05825) | fades, or follows slowly | one simple update that rivals plain CFR in small games |
    | PPO with a strong [entropy bonus](https://arxiv.org/abs/2502.08938) | the even mix | in 7,000 runs, special methods (NFSP, PSRO, ESCHER, R-NaD) did not beat such simple ones |
    | [VRPO](https://arxiv.org/abs/2605.19235) (2026) | as PPO | a critic that values *every action* removes noise caused by your own mixing |

    The last row is the second button of the noise experiment above: during training, the critic may look at both hands. The *player* never does.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### With a real network

    Does this survive a neural network and sampled games? We trained a small one on Liar's Dice, three times per setting. Each step plays 512 games.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Runs())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Learn": mo.md(
                        f"```python\n{part('def train', '@torch.no_grad()\ndef policy_table', NET)}\n```"
                    ),
                    "Play itself": mo.md(f"```python\n{part('def play', 'def train', NET)}\n```"),
                    "Network": mo.md(
                        f"```python\n{part('def features', '@torch.no_grad()\ndef play', NET)}\n```"
                    ),
                }
            ),
            mo.download(
                NET.encode(), filename="selfplay.py", label="Download selfplay.py (needs PyTorch)"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Two older families also avoid the circling, by **not forgetting past rivals**: [NFSP](https://arxiv.org/abs/1603.01121) learns the best reply to everyone's average play, and [PSRO](https://arxiv.org/abs/1711.00832) keeps a growing team of players and trains each newcomer against a mix of the team.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. Think again at the table

    A chess program searches ahead from the current position. It needs one number per position: how good is it? With secrets, that number doesn't exist. In the doubled-scissors game, imagine you move first but hidden, then your rival. Drag the blue dot.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Announce())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So the "position" must include **what everyone believes**, and beliefs follow from known strategies. [ReBeL](https://arxiv.org/abs/2007.13544) explains it with a card game where players don't look at their cards: a referee does, and each player announces "with a King I bet, with a Jack I bet ⅓ of the time". Nothing is secret any more, so search works again.

    | Program | Searches over | Result |
    | :--- | :--- | :--- |
    | [DeepStack](https://arxiv.org/abs/1701.01724) (2017) | beliefs, re-solved at every turn, a network judges the rest | beat professional poker players |
    | [ReBeL](https://arxiv.org/abs/2007.13544) (2020) | beliefs, learned by self-play | superhuman two-player hold'em; also Liar's Dice |
    | [Student of Games](https://arxiv.org/abs/2112.03178) | the same, with a growing tree | one method for chess, Go, poker and Scotland Yard |

    The catch: a belief lists **every** possible hidden hand. Poker has about a thousand, but Stratego has 10^66 ways to set up the pieces.

    ### Search without the full belief

    A newer idea: thinking at the table is just **one more training update, for the position in front of you** ([2023](https://arxiv.org/abs/2304.13138)). It only needs *samples* of the hidden part. Take a half-trained Liar's Dice player and let it do this.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Think())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This demo applies the extra step at every turn and computes it exactly; a real program estimates it from sampled hands. [Ataraxos](https://arxiv.org/abs/2511.07312) combines sections 4 and 5: self-play with a magnet and shrinking steps, a second network that guesses hidden pieces, and one extra update at the table. It beat a top Stratego player 15 to 1, with 4 draws, after training for under $8,000. [Obscuro](https://arxiv.org/abs/2506.01242) searched its way to superhuman level at *Fog of War* chess by ignoring most of the "I know that you know that I know".
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Play it yourself

    Everything comes together here. Bids go up from "one 1" to "two 6s", and a **6 counts as any number**. The purple bars show what each bid reveals, by the counting from section 1.

    *Try this: beat Honest Hanna by doubting at the right moment, then play the same way against the solver.*
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Play())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Which method for which game?

    | Your game | Start with | Because |
    | :--- | :--- | :--- |
    | Fits in memory | CFR+, DCFR or predictive CFR+ | fast, and you can measure how good the result is |
    | Too big, but few hidden hands | search over beliefs, as in ReBeL | hands can be listed, so beliefs are exact |
    | Too big, huge number of hidden hands | self-play with a magnet, then an extra update at the table | needs only samples |
    | You have only a simulator and little time | well-tuned PPO with a strong entropy bonus | simple, and hard to beat in recent comparisons |
    | Three or more players | self-play, tested against strong opponents | works in practice, but the guarantees are gone |

    | What you see | Likely cause | Try |
    | :--- | :--- | :--- |
    | Strength goes up and down | circling | more pull, smaller steps |
    | Settles, but stays beatable | the magnet bends the answer | fade it, or move it |
    | Beats old versions, loses to a new rival | tested only against itself | train a dedicated opponent to find weak spots |
    | Never bluffs | too little mixing, or it learned one fixed reply | more pull, or average the strategies |
    | Regret estimates jump wildly | rare actions weighted heavily | a critic for every action |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Check yourself

    Drag each idea to the problem it solves.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Which problem does it solve?",
            left=[
                "Bluffing at exactly the right rate",
                "Weighing by the rival's chance to get here",
                "A magnet that slowly fades",
                "A critic that sees both hands",
                "Search over beliefs",
            ],
            right=[
                "Sampled results are very noisy",
                "The rival could profit from always calling or folding",
                "A position has no single value",
                "Hidden cards are not equally likely",
                "Self-play runs in circles",
            ],
            correct_matches={0: 1, 1: 3, 2: 4, 3: 0, 4: 2},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** bets of any size, learning to exploit weak players, teams, bargaining, and games whose rules must be learned.

    **About the numbers:** both games are small versions that we solved ourselves. "What a perfect rival wins" is computed exactly, not sampled. The proofs hold for two players where one wins what the other loses. The network's pull and step size were chosen on one other run, and the run without a magnet uses the same step size. Results of the large programs are their authors' own.
    """)
    return


if __name__ == "__main__":
    app.run()
