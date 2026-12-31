# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "anywidget",
#     "marimo",
#     "marimo-learn",
#     "traitlets",
#     "wigglystuff",
# ]
#
# [tool.curriculum]
# title = "Expectation-maximization: from k-means to the newest research"
# summary = "The labels of 40 penguins got lost. Share each penguin between the species, refit, and repeat: see why this never gets worse, turn it into k-means, choose the number of groups, and free a stuck fit the way a December 2026 paper does."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Expectation-maximization")

with app.setup:
    import math
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour: blue, orange, purple = species; green = the fit or the truth; red = trouble.

    EM = '''"""Expectation-maximization for a mixture of bell curves, in plain NumPy."""

import numpy as np


def e_step(X, means, spreads, weights):
    """Share every point between the bells. Returns the shares and the fit."""
    n, d = X.shape
    logs = np.empty((n, len(means)))
    for j, (m, S) in enumerate(zip(means, spreads, strict=True)):
        L = np.linalg.cholesky(S)
        z = np.linalg.solve(L, (X - m).T)  # distances, measured in widths of this bell
        log_height = -0.5 * (z**2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi)
        logs[:, j] = np.log(weights[j]) + log_height
    top = logs.max(1, keepdims=True)  # work with logs, so tiny heights don't become 0
    total = top + np.log(np.exp(logs - top).sum(1, keepdims=True))
    return np.exp(logs - total), total.mean()


def m_step(X, shares, floor=1e-6):
    """Refit every bell to its share of the points."""
    count = shares.sum(0) + 1e-12
    means = shares.T @ X / count[:, None]
    spreads = []
    for j, m in enumerate(means):
        D = X - m
        spreads.append((shares[:, j, None] * D).T @ D / count[j] + floor * np.eye(X.shape[1]))
    return means, np.array(spreads), count / count.sum()


def harden(shares):
    """Give each point completely to its best bell: the k-means way."""
    return np.eye(shares.shape[1])[shares.argmax(1)]


def fit(X, k, rng, rounds=200, starts=5, tol=1e-8):
    """Run EM from several starts and keep the best fit."""
    X = np.asarray(X, float)
    d = X.shape[1]
    whole = np.cov(X.T, bias=True).reshape(d, d) + 1e-6 * np.eye(d)
    best = None
    for _ in range(starts):
        means = X[rng.choice(len(X), k, replace=False)]
        spreads = np.array([whole] * k)
        weights, last = np.full(k, 1 / k), -np.inf
        for _ in range(rounds):
            shares, score = e_step(X, means, spreads, weights)
            if score - last < tol:
                break
            last = score
            means, spreads, weights = m_step(X, shares)
        if best is None or score > best[0]:
            best = score, means, spreads, weights
    return best


def bic(X, k, score):
    """Fit per point, minus the price of all settings. Higher is better."""
    n, d = X.shape
    settings = (k - 1) + k * d + k * d * (d + 1) // 2  # weights, middles, ovals
    return score - settings * np.log(n) / (2 * n)


def choose(X, sizes, rng):
    """Try several numbers of bells and return the best one by BIC."""
    table = {k: bic(X, k, fit(X, k, rng)[0]) for k in sizes}
    return max(table, key=table.get), table


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    long_and_thin = rng.normal(size=(300, 2)) * [9, 1]
    X = np.vstack([long_and_thin, long_and_thin[::-1] + [0, 7]])
    score, means, spreads, weights = fit(X, 2, rng)
    print("fit", score.round(3))
    print("middles", means.round(1).tolist())
    print("weights", weights.round(2).tolist())
    print("best number of bells", choose(X, range(1, 6), rng)[0])
'''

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

    CORE = r"""
    const C = { ask: "#257de0", van: "#e8710a", luck: "#8b5cf6", good: "#0f9d76", bad: "#e5383b", grey: "#8a8f98" };
    const h = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };
    const pick = (names, act) => {
      const bar = h("div", "bar"), all = names.map(n => { const b = button(n, () => act(n)); bar.append(b); return [n, b]; });
      return [bar, now => all.forEach(([n, b]) => b.setAttribute("aria-pressed", n === now))];
    };
    const knob = (label, min, max, step, get, set, say = String) => {
      const row = h("label", "", label), i = document.createElement("input"), out = h("b");
      Object.assign(i, { type: "range", min, max, step }); i.addEventListener("input", () => set(+i.value));
      row.append(i, out); return [row, () => { i.value = get(); out.textContent = say(get()); }, i];
    };
    const box = (...rows) => { const b = h("div", "knobs"); b.append(...rows); return b; };
    const line = (pts, stroke, width, more = {}) => make("polyline", { points: path(pts), fill: "none", stroke, "stroke-width": width, "stroke-linejoin": "round", ...more });
    const pct = v => `${Math.round(100 * v)}%`;
    const mean = a => a.reduce((x, y) => x + y, 0) / (a.length || 1);
    const words = (x, y, t, more = {}) => make("text", { x, y, ...more }, t);
    const mid = { "text-anchor": "middle" };
    const many = (n, one, more = one + "s") => `${n} ${n === 1 ? one : more}`;

    const dice = seed => () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296; };
    const bell = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
    const sum = a => a.reduce((x, y) => x + y, 0);
    const hill = (x, m, s) => Math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * Math.sqrt(2 * Math.PI));
    // ---- weights only: a list x, bells {m, s, w}
    const flock = (() => { const r = dice(11), x = []; for (let i = 0; i < 24; i++) x.push(3.7 + .42 * bell(r)); for (let i = 0; i < 16; i++) x.push(5.6 + .5 * bell(r)); return x.sort((a, b) => a - b); })();
    const share1 = (x, G) => x.map(v => { const p = G.map(g => g.w * hill(v, g.m, g.s)), t = sum(p); return t > 0 ? p.map(q => q / t) : p.map(() => 1 / G.length); });
    const refit1 = (x, R, least = .05) => R[0].map((_, j) => { const n = sum(R.map(r => r[j])), m = sum(R.map((r, i) => r[j] * x[i])) / n; return { m, s: Math.max(least, Math.sqrt(sum(R.map((r, i) => r[j] * (x[i] - m) ** 2)) / n)), w: n / x.length }; });
    const fit1 = (x, G) => sum(x.map(v => Math.log(sum(G.map(g => g.w * hill(v, g.m, g.s)))))) / x.length;
    // ---- two numbers per penguin. A spread is [a, b, c] for the matrix (a b; b c)
    const logs = (X, M, S, w) => X.map(p => M.map((m, j) => { const [a, b, c] = S[j], d = a * c - b * b, u = p[0] - m[0], v = p[1] - m[1]; return Math.log(w[j]) - Math.log(2 * Math.PI) - .5 * Math.log(d) - .5 * (c * u * u - 2 * b * u * v + a * v * v) / d; }));
    const total = L => { const m = Math.max(...L); return m + Math.log(sum(L.map(l => Math.exp(l - m)))); };
    const em2 = (X, M, { soft = true, round = false, free = true, rounds = 100, blur = 0 } = {}) => {
      const k = M.length, n = X.length, all = [0, 1].map(v => mean(X.map(p => p[v]))), v0 = mean(X.map(p => (p[0] - all[0]) ** 2 + (p[1] - all[1]) ** 2)) / 2 / k;
      let S = M.map(() => blur ? [blur * blur, 0, blur * blur] : [v0, 0, v0]), w = M.map(() => 1 / k), R, last = -Infinity, fit, t = 0; M = M.map(m => [...m]);
      for (; t < rounds; t++) {
        const L = logs(X, M, S, w); fit = 0;
        R = L.map(l => { if (soft) { const T = total(l); fit += T / n; return l.map(q => Math.exp(q - T)); } const b = l.indexOf(Math.max(...l)); fit += l[b] / n; return l.map((_, j) => +(j === b)); });
        if (t > 3 && Math.abs(fit - last) < 1e-9) break; last = fit;
        const N = M.map((_, j) => sum(R.map(r => r[j])));
        M = M.map((m, j) => N[j] > 1e-9 ? [0, 1].map(v => sum(R.map((r, i) => r[j] * X[i][v])) / N[j]) : m);
        if (free) w = N.map(q => Math.max(q / n, 1e-12));
        if (!blur) { const C = M.map((m, j) => { let a = 0, b = 0, c = 0; X.forEach((p, i) => { const u = p[0] - m[0], v = p[1] - m[1], q = R[i][j]; a += q * u * u; b += q * u * v; c += q * v * v; }); return [a, b, c]; });
          if (round) { const s = Math.max(.05, sum(C.map(q => q[0] + q[2])) / 2 / n); S = M.map(() => [s, 0, s]); } else S = C.map((q, j) => N[j] > 1e-9 ? [q[0] / N[j] + .3, q[1] / N[j], q[2] / N[j] + .3] : S[j]); }
      }
      return { M, S, w, R, fit, t };
    };
    const gap = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
    const plus = (X, k, r) => { const C = [[...X[Math.floor(r() * X.length)]]]; while (C.length < k) { const d = X.map(p => Math.min(...C.map(c => gap(p, c)))); let u = r() * sum(d), i = 0; while (i < X.length - 1 && (u -= d[i]) > 0) i++; C.push([...X[i]]); } return C; };
    const lloyd = (X, C, n = 100) => { for (let t = 0; t < n; t++) { const S = C.map(() => [0, 0, 0]); X.forEach(p => { let b = 0; C.forEach((c, j) => { if (gap(p, c) < gap(p, C[b])) b = j; }); S[b][0] += p[0]; S[b][1] += p[1]; S[b][2]++; }); C = C.map((c, j) => S[j][2] ? [S[j][0] / S[j][2], S[j][1] / S[j][2]] : c); } return C; };
    const herd = (seed, kinds) => { const r = dice(seed), X = [], y = []; kinds.forEach(([n, mx, my, sx, sy, turn = 0], j) => { for (let i = 0; i < n; i++) { const a = bell(r) * sx, b = bell(r) * sy; X.push([mx + a * Math.cos(turn) - b * Math.sin(turn), my + a * Math.sin(turn) + b * Math.cos(turn)]); y.push(j); } }); return [X, y]; };
    const orders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    const match = (R, y) => { const g = R.map(r => r.indexOf(Math.max(...r))); let b = orders[0], v = -1; for (const o of orders) { const n = g.filter((q, i) => o[q] === y[i]).length; if (n > v) { v = n; b = o; } } return [v / y.length, b]; };
    // ---- endless data: the true curve on a fine grid instead of a sample
    const sea = (truth, lo, hi, n = 420) => { const x = [], p = []; for (let i = 0; i <= n; i++) { const v = lo + (hi - lo) * i / n; x.push(v); p.push(sum(truth.map(([m, w]) => w * hill(v, m, 1)))); } const t = sum(p); return { x, p: p.map(q => q / t) }; };
    const swim = (D, m, w, free, most, stop = 1e-10) => { // population EM with bells of width 1
      const T = [[...m, ...w]], k = m.length; m = [...m]; w = [...w];
      for (let t = 0; t < most; t++) { const N = Array(k).fill(0), A = Array(k).fill(0); for (let i = 0; i < D.x.length; i++) { let q = 0; const e = []; for (let j = 0; j < k; j++) { const z = D.x[i] - m[j]; e.push(w[j] * Math.exp(-.5 * z * z)); q += e[j]; } if (q > 0) for (let j = 0; j < k; j++) { const g = D.p[i] * e[j] / q; N[j] += g; A[j] += g * D.x[i]; } }
        let move = 0; for (let j = 0; j < k; j++) { const v = A[j] / N[j]; move = Math.max(move, Math.abs(v - m[j])); m[j] = v; if (free) { move = Math.max(move, Math.abs(N[j] - w[j])); w[j] = N[j]; } } T.push([...m, ...w]); if (move < stop) break; }
      return T; };
    // ---- many bells: look only at a few candidates per penguin
    const few = (X, M, s, keep, near, rounds, r) => { // near = 0: look at every bell
      const k = M.length, n = X.length; let looks = 0; M = M.map(m => [...m]); let K = X.map(p => { const a = []; while (a.length < keep) { const j = Math.floor(r() * k); if (!a.includes(j)) a.push(j); } return a; });
      for (let t = 0; t < rounds; t++) { const H = near ? M.map(m => M.map((q, j) => [gap(m, q), j]).sort((a, b) => a[0] - b[0]).slice(0, near).map(q => q[1])) : null, S = M.map(() => [0, 0, 0]);
        X.forEach((p, i) => { const c = near ? [...new Set([...K[i].flatMap(j => H[j]), Math.floor(r() * k)])] : M.map((_, j) => j); looks += c.length; const d = c.map(j => [gap(p, M[j]), j]).sort((a, b) => a[0] - b[0]).slice(0, keep); K[i] = d.map(q => q[1]); const e = d.map(q => Math.exp(-(q[0] - d[0][0]) / (2 * s * s))), z = sum(e); d.forEach(([, j], u) => { const g = e[u] / z; S[j][0] += g * p[0]; S[j][1] += g * p[1]; S[j][2] += g; }); });
        M = M.map((m, j) => S[j][2] > 1e-9 ? [S[j][0] / S[j][2], S[j][1] / S[j][2]] : m); }
      const fit = mean(X.map(p => total(M.map(m => -gap(p, m) / (2 * s * s))) - Math.log(k) - Math.log(2 * Math.PI * s * s))); return { M, looks, fit }; };
    // ---- a pupil whose way of working is hidden: a × b + c
    const ways = [["× first", (a, b, c) => a * b + c], ["+ first", (a, b, c) => a * (b + c)], ["skip the end", (a, b) => a * b]];
    const sheetOf = r => Array.from({ length: 60 }, (_, i) => [i % 5 === 0 ? 1 : 2 + Math.floor(r() * 4), 2 + Math.floor(r() * 7), i % 6 === 1 ? 0 : 1 + Math.floor(r() * 7)]);
    const lesson = (Q, p, told, tries, r) => { const kept = Q.map(q => { const good = ways.map(([, f]) => +(f(...q) === ways[0][1](...q))); if (told) { const u = p.map((v, j) => v * good[j]); return draw(u, r); } for (let t = 0; t < tries; t++) { const z = draw(p, r); if (good[z]) return z; } return -1; }), n = kept.filter(z => z >= 0).length; return [n ? p.map((_, j) => kept.filter(z => z === j).length / n) : p, kept]; };
    const draw = (w, r) => { let u = r() * sum(w); for (let j = 0; j < w.length; j++) if ((u -= w[j]) < 0) return j; return w.length - 1; };
    // ---- how many bells? A faster EM for free ovals
    const quick = (X, M, { rounds = 150, ridge = .3 } = {}) => {
      let k = M.length; const n = X.length, xs = Float64Array.from(X, p => p[0]), ys = Float64Array.from(X, p => p[1]), mx = mean(X.map(p => p[0])), my = mean(X.map(p => p[1])), v0 = mean(X.map(p => (p[0] - mx) ** 2 + (p[1] - my) ** 2)) / 2 / k;
      let G = M.map(m => [m[0], m[1], v0, 0, v0, 1 / k]), last = -Infinity, fit = 0, doubt = 0;
      for (let t = 0; ; t++) {
        k = G.length; const A = G.map(([, , a, b, c, w]) => { const d = a * c - b * b; return [c / d, b / d, a / d, Math.log(w) - Math.log(2 * Math.PI) - .5 * Math.log(d)]; }), S = G.map(() => new Float64Array(6)), L = new Float64Array(k); fit = 0; doubt = 0;
        for (let i = 0; i < n; i++) { const x = xs[i], y = ys[i]; let m = -Infinity; for (let j = 0; j < k; j++) { const g = G[j], q = A[j], u = x - g[0], v = y - g[1], l = q[3] - .5 * (q[0] * u * u - 2 * q[1] * u * v + q[2] * v * v); L[j] = l; if (l > m) m = l; } let z = 0; for (let j = 0; j < k; j++) z += L[j] = Math.exp(L[j] - m); fit += m + Math.log(z); for (let j = 0; j < k; j++) { const r = L[j] / z; if (r < 1e-12) continue; doubt -= r * Math.log(r); const s = S[j]; s[0] += r; s[1] += r * x; s[2] += r * y; s[3] += r * x * x; s[4] += r * x * y; s[5] += r * y * y; } }
        fit /= n; doubt /= n; if (t >= rounds || (t > 5 && fit - last < 1e-7)) break; last = fit;
        G = S.map(s => { const N = s[0], a = s[1] / N, b = s[2] / N; return [a, b, s[3] / N - a * a + ridge, s[4] / N - a * b, s[5] / N - b * b + ridge, N / n]; }).filter(g => g[5] > 1e-9);
      }
      return { G, fit, doubt };
    };
    // The same with a tax, one bell after another, so that a bell's penguins are free again at once (Figueiredo and Jain, 2002)
    const taxed = (X, M, tax, rounds = 150, ridge = .3) => {
      const n = X.length, v0 = mean([0, 1].map(v => { const a = mean(X.map(p => p[v])); return mean(X.map(p => (p[v] - a) ** 2)); })) / 10; let G = M.map(m => [m[0], m[1], v0, 0, v0, 1 / M.length]);
      const column = ([m, q, a, b, c]) => { const d = a * c - b * b, z = 1 / (2 * Math.PI * Math.sqrt(d)); return Float64Array.from(X, p => { const u = p[0] - m, v = p[1] - q; return z * Math.exp(-.5 * (c * u * u - 2 * b * u * v + a * v * v) / d) + 1e-300; }); };
      let H = G.map(column); const trail = [G.map(g => [...g])], share = j => { const N = G.length, r = new Float64Array(n); for (let i = 0; i < n; i++) { let z = 0; for (let q = 0; q < N; q++) z += G[q][5] * H[q][i]; r[i] = G[j][5] * H[j][i] / z; } return r; };
      for (let t = 0; t < rounds; t++) { for (let j = 0; j < G.length; j++) {
          const r = share(j), N = sum([...r]); if (N - tax <= 0 && G.length > 1) { G.splice(j, 1); H.splice(j, 1); j--; } else { let a = 0, b = 0, c = 0, d = 0, e = 0; X.forEach(([x, y], i) => { a += r[i] * x; b += r[i] * y; c += r[i] * x * x; d += r[i] * x * y; e += r[i] * y * y; }); a /= N; b /= N; G[j] = [a, b, c / N - a * a + ridge, d / N - a * b, e / N - b * b + ridge, Math.max(N - tax, 1e-9) / (n - tax * G.length > 0 ? n - tax * G.length : n)]; H[j] = column(G[j]); }
          const w = sum(G.map(g => g[5])); G.forEach(g => { g[5] /= w; }); }
        trail.push(G.map(g => [...g])); }
      return trail;
    };
    const judgeNew = (X, G) => sum(X.map(p => { let z = 0; for (const [m, q, a, b, c, w] of G) { const d = a * c - b * b, u = p[0] - m, v = p[1] - q; z += w * Math.exp(-.5 * (c * u * u - 2 * b * u * v + a * v * v) / d) / (2 * Math.PI * Math.sqrt(d)); } return Math.log(z + 1e-300); })) / X.length;
    const COLONY = { "four ovals": [[22, 42, 8, 4, .5], [50, 16, 9, 3.5, -.3], [80, 40, 4, 8, 0], [52, 46, 5, 4, 0]], "overlapping": [[34, 30, 7, 7], [52, 22, 7, 7], [56, 42, 7, 7], [78, 30, 6, 6]], "one bent group": null };
    const colony = (name, n, seed) => { if (COLONY[name]) return herd(seed, COLONY[name].map(q => [Math.round(n / 4), ...q]))[0]; const r = dice(seed), X = []; for (let i = 0; i < n; i++) { const oval = i % 3 === 2, a = Math.PI * (.12 + .76 * r()); X.push(oval ? [50 + 5 * bell(r), 46 + 3.5 * bell(r)] : [50 + 33 * Math.cos(a) + 1.8 * bell(r), 46 - 32 * Math.sin(a) + 1.8 * bell(r)]); } return X; };
    const silhouette = (X, C) => { const k = C.length, g = X.map(p => { let b = 0; C.forEach((c, j) => { if (gap(p, c) < gap(p, C[b])) b = j; }); return b; }), N = C.map((_, j) => g.filter(q => q === j).length); return mean(X.map((p, i) => { const s = new Float64Array(k); X.forEach((q, j) => { s[g[j]] += Math.sqrt(gap(p, q)); }); if (N[g[i]] < 2) return 0; const a = s[g[i]] / (N[g[i]] - 1); let b = Infinity; for (let j = 0; j < k; j++) if (j !== g[i] && N[j]) b = Math.min(b, s[j] / N[j]); return (b - a) / Math.max(a, b); })); };
    const TOP = 8, scores = (name, n) => { const X = colony(name, n, 3), T = colony(name, 2400, 91), out = { X, fits: [], centres: [], fit: [], fresh: [], aic: [], bic: [], icl: [], elbow: [], sil: [] };
      for (let k = 1; k <= TOP; k++) { const r = dice(50 + k); let b, c, v = Infinity; for (let i = 0; i < 6; i++) { const s = plus(X, k, r), z = quick(X, s); if (!b || z.fit > b.fit) b = z; const C = lloyd(X, s, 30), q = mean(X.map(p => Math.min(...C.map(c => gap(p, c))))); if (q < v) { v = q; c = C; } } const p = 6 * k - 1, tax = p * Math.log(n) / 2 / n; out.fits.push(b.G); out.centres.push(c); out.fit.push(b.fit); out.fresh.push(judgeNew(T, b.G)); out.aic.push(b.fit - p / n); out.bic.push(b.fit - tax); out.icl.push(b.fit - tax - b.doubt); out.elbow.push(v); out.sil.push(k > 1 ? silhouette(X, c) : 0); }
      return out; };
    const RGB = [[37, 125, 224], [232, 113, 10], [139, 92, 246]], HUE = ["#257de0", "#e8710a", "#8b5cf6"], NAME = ["blue", "orange", "purple"];
    const blend = r => `rgb(${[0, 1, 2].map(c => Math.round(sum(r.map((q, j) => q * RGB[j][c])))).join(",")})`;
    const K = 4, px = p => [8 + p[0] * K, 8 + p[1] * K];
    const land = svg => svg.append(make("rect", { x: 0, y: 0, width: 416, height: 256, rx: 8, class: "slot" }));
    const board = (el, H, ...top) => { const svg = make("svg", { viewBox: `0 0 740 ${H}` }), say = h("div", "say"); el.append(...top, svg, say); return [svg, say]; };
    const big = { class: "big" }, end = { "text-anchor": "end" };
    const curve = (svg, f, lo, hi, X, Y, colour, more = {}, n = 240) => svg.append(line(Array.from({ length: n + 1 }, (_, i) => { const v = lo + (hi - lo) * i / n; return [X(v), Y(f(v))]; }), colour, 2.5, more));
    const meter = (svg, x, y, w, t, v, top, f, shown) => svg.append(words(x, y, t), make("rect", { x, y: y + 6, width: Math.max(2, w * v / top), height: 16, rx: 4, fill: f, "fill-opacity": .85 }), words(x + 7 + w * v / top, y + 18, shown));
    const grab = (svg, node, label, put, step = .1) => { // sideways dragging in svg units, or arrow keys
      node.style.cursor = "grab"; node.setAttribute("tabindex", 0); node.setAttribute("role", "button"); node.setAttribute("aria-label", label);
      node.addEventListener("pointerdown", e => { e.preventDefault(); const at = q => { const b = svg.getBoundingClientRect(); put((q.clientX - b.left) * 740 / b.width); }, up = () => { window.removeEventListener("pointermove", at); window.removeEventListener("pointerup", up); }; window.addEventListener("pointermove", at); window.addEventListener("pointerup", up); });
      node.addEventListener("keydown", e => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); put(null, d * step); } }); return node; };
    const oval = (m, [a, b, c], f, more = {}) => { const [x, y] = px(m), t = .5 * Math.atan2(2 * b, a - c), q = Math.hypot((a - c) / 2, b), u = Math.sqrt((a + c) / 2 + q), v = Math.sqrt(Math.max(.01, (a + c) / 2 - q)); return make("ellipse", { cx: x, cy: y, rx: 2 * u * K, ry: 2 * v * K, transform: `rotate(${(t * 180 / Math.PI).toFixed(1)} ${x.toFixed(1)} ${y.toFixed(1)})`, fill: f, "fill-opacity": .1, stroke: f, "stroke-width": 2, ...more }); };
    const views = {};

    // 1. Share, then refit
    views.share = ({ el }) => {
      const X = v => 20 + (v - 2.2) * 82, back = x => (x - 20) / 82 + 2.2, good = () => [{ m: 3, s: .8, w: .5 }, { m: 4.6, s: .8, w: .5 }], same = () => [{ m: 4.6, s: .8, w: .5 }, { m: 4.6, s: .8, w: .5 }]; let G, R, trail, turn, look = 21;
      const reset = g => { G = g; R = null; turn = "E"; trail = [fit1(flock, G)]; };
      const step = () => { if (turn === "E") { R = share1(flock, G); turn = "M"; } else { G = refit1(flock, R); turn = "E"; trail.push(fit1(flock, G)); } };
      const bar = h("div", "bar"), go = button("", () => { step(); draw(); });
      bar.append(go, button("run 30 rounds", () => { if (turn === "M") step(); for (let i = 0; i < 60; i++) step(); R = share1(flock, G); turn = "M"; draw(); }), button("start again", () => { reset(good()); draw(); }), button("two equal bells", () => { reset(same()); draw(); }));
      const [svg, say] = board(el, 268, bar); reset(good());
      function draw() {
        svg.replaceChildren(); go.textContent = turn === "E" ? "E: share the penguins" : "M: refit the bells"; const Y = v => 168 - v * 250, now = share1(flock, G);
        svg.append(make("line", { x1: 14, x2: 456, y1: 168, y2: 168, class: "axis" })); [3, 4, 5, 6, 7].forEach(v => svg.append(words(X(v), 262, `${v} kg`, mid)));
        G.forEach((g, j) => { curve(svg, v => g.w * hill(v, g.m, g.s), 2.2, 7.5, X, Y, HUE[j]); const top = Y(g.w / g.s * .39894) - (Math.abs(G[0].m - G[1].m) < .1 && j ? 22 : 0); svg.append(grab(svg, make("circle", { cx: X(g.m), cy: Math.max(14, top), r: 9, fill: HUE[j], stroke: "#fff", "stroke-width": 1.5 }), `${NAME[j]} bell`, (x, d) => { reset(G.map((q, i) => i === j ? { ...q, m: clamp(x === null ? q.m + d : back(x), 2.4, 7.2) } : q)); draw(); })); });
        flock.forEach((v, i) => { const x = X(v) - 3, y = 176 + (i % 2) * 38, r = R?.[i], g = make("g", { role: "button", tabindex: 0, "aria-label": `penguin of ${v.toFixed(1)} kilograms` }); g.style.cursor = "pointer"; if (r) g.append(make("rect", { x, y, width: 6, height: 32 * r[1], fill: HUE[1] }), make("rect", { x, y: y + 32 * r[1], width: 6, height: 32 * r[0], fill: HUE[0] })); else g.append(make("rect", { x, y, width: 6, height: 32, fill: C.grey, "fill-opacity": .6 })); if (i === look) g.append(make("rect", { x: x - 3, y: y - 3, width: 12, height: 38, rx: 3, fill: "none", stroke: C.good, "stroke-width": 2 })); const act = () => { look = i; draw(); }; g.addEventListener("click", act); g.addEventListener("keydown", e => { if (e.key === "Enter") act(); }); svg.append(g); });
        const v = flock[look], a = G.map(g => g.w * hill(v, g.m, g.s)); svg.append(words(480, 16, `the framed penguin: ${v.toFixed(1)} kg`, big)); a.forEach((q, j) => { meter(svg, 480, 36 + j * 38, 130, `height of the ${NAME[j]} bell here`, q, Math.max(...a) || 1, HUE[j], q.toFixed(3)); }); svg.append(words(480, 122, `blue: ${a[0].toFixed(3)} ÷ ${sum(a).toFixed(3)} = ${pct(now[look][0])}`, big));
        const lo = Math.min(...trail), hi = Math.max(...trail, lo + .05), P = trail.map((q, i) => [482 + i * 240 / Math.max(10, trail.length - 1), 246 - 76 * (q - lo) / (hi - lo)]); svg.append(words(480, 156, "fit after each round", big), make("line", { x1: 480, x2: 726, y1: 252, y2: 252, class: "axis" }), line(P, C.good, 2.5)); P.forEach(([x, y]) => { if (trail.length < 25) svg.append(make("circle", { cx: x, cy: y, r: 3.5, fill: C.good })); });
        const twins = Math.abs(G[0].m - G[1].m) < 1e-6 && Math.abs(G[0].s - G[1].s) < 1e-6, still = trail.length > 3 && trail.at(-1) - trail.at(-2) < 1e-4;
        say.textContent = twins && R ? "Two equal bells give every penguin half and half, so they are refitted the same way and stay equal for ever. A start must break the tie." : still ? `Nothing moves any more: blue is ${G[0].m.toFixed(1)} kg on average, orange ${G[1].m.toFixed(1)} kg, and blue has ${pct(G[0].w)} of the penguins.` : turn === "E" ? "The bells are guesses. Next, each penguin is shared between them by their heights." : "Every bar shows how much of a penguin belongs to each species. Next, each bell is refitted to its shares.";
      }
      draw();
    };

    // 2. A bound that touches the fit
    views.bound = ({ el }) => {
      const other = { m: 4.6, s: .9, w: .5 }, wide = .45, h1 = (x, u) => .5 * hill(x, u, wide), h2 = x => other.w * hill(x, other.m, other.s), n = flock.length;
      const L = u => mean(flock.map(x => Math.log(h1(x, u) + h2(x)))), R = u => flock.map(x => h1(x, u) / (h1(x, u) + h2(x))), xl = (a, b) => a > 0 ? a * Math.log(b / a) : 0, B = (u, r) => mean(flock.map((x, i) => xl(r[i], h1(x, u)) + xl(1 - r[i], h2(x))));
      let at = 2.75, r = R(at), turn = "M", rounds = 0; const tip = q => sum(q.map((v, i) => v * flock[i])) / sum(q);
      const bar = h("div", "bar"), go = button("", () => { if (turn === "M") { at = tip(r); turn = "E"; rounds++; } else { r = R(at); turn = "M"; } draw(); }); const put = v => { at = clamp(v, 2.4, 7); r = R(at); turn = "M"; rounds = 0; draw(); };
      bar.append(go, button("start on the left", () => put(2.75)), button("start on the right", () => put(6.6))); const [svg, say] = board(el, 270, bar), X = v => 40 + (v - 2.2) * 128, Y = v => 236 - (v + 2.12) * 270;
      function draw() {
        svg.replaceChildren(); go.textContent = turn === "M" ? "M: go to the top of the bound" : "E: lift the bound until it touches"; svg.append(make("line", { x1: 40, x2: 720, y1: 238, y2: 238, class: "axis" }), words(40, 14, "fit", big)); [3, 4, 5, 6, 7].forEach(v => svg.append(words(X(v), 256, `${v} kg`, mid)));
        const P = []; for (let v = 2.2; v <= 7.4; v += .02) { const y = B(v, r); if (y > -2.12) P.push([X(v), Y(y)]); } svg.append(line(P, C.grey, 2.5)); curve(svg, L, 2.2, 7.4, X, Y, C.good);
        const t = tip(r), ly = L(at), by = B(at, r); svg.append(make("circle", { cx: X(t), cy: Y(B(t, r)), r: 5, fill: "none", stroke: C.grey, "stroke-width": 2 })); if (ly - by > .004) svg.append(make("line", { x1: X(at), x2: X(at), y1: Y(ly), y2: Y(by), stroke: C.ask, "stroke-width": 2, "stroke-dasharray": "4 3" }), words(X(at) + 8, (Y(ly) + Y(by)) / 2 + 4, "gap"));
        svg.append(words(720, 30, "green: the fit", { ...end, class: "big" }), words(720, 48, "grey: the bound", { ...end, class: "big" }), grab(svg, make("circle", { cx: X(at), cy: Y(ly), r: 9, fill: C.ask, stroke: "#fff", "stroke-width": 1.5 }), "current guess", (x, d) => put(x === null ? at + d : (x - 40) / 128 + 2.2)));
        const done = rounds && Math.abs(tip(R(at)) - at) < .01, peak = at < 4.7;
        say.textContent = done ? peak ? `The bound's top is where you stand, at ${at.toFixed(2)} kg: the best place there is.` : `The bound's top is where you stand, at ${at.toFixed(2)} kg. But the left peak is higher: EM climbs the hill it starts on.` : turn === "M" ? "The bound touches the fit at your guess and lies below it everywhere else. Its top is easy to find." : "You climbed the bound, and the fit rose at least as much. Now a gap has opened, so the bound can be lifted again.";
      }
      draw();
    };

    // 3. Turn the blur down
    views.blur = ({ el }) => {
      const [Z] = herd(5, [[50, 24, 40, 7, 7], [50, 48, 18, 7, 7], [50, 74, 38, 7, 7]]), start = [[20, 20], [50, 40], [80, 20]], goal = lloyd(Z, start), memo = {}; let b = 12, look = "one blur";
      const run = v => memo[v] ??= em2(Z, start, { round: true, free: false, blur: v, rounds: 600 }), off = v => Math.max(...run(v).M.map((m, j) => Math.sqrt(gap(m, goal[j]))));
      const [row, set] = knob("blur", 1, 26, 1, () => b, v => { b = v; draw(); }), [svg, say] = board(el, 268, box(row));
      function draw() {
        set(); svg.replaceChildren(); land(svg); const z = run(b), S = z.S, cells = []; for (let i = 0; i < 26; i++) for (let j = 0; j < 16; j++) cells.push([i * 4, j * 4]); logs(cells.map(([x, y]) => [x + 0, y + 0]), z.M, S, z.w).forEach((l, i) => { const T = total(l), [x, y] = cells[i]; svg.append(make("rect", { x: x * 4, y: y * 4, width: 16.3, height: 16.3, fill: blend(l.map(q => Math.exp(q - T))), "fill-opacity": .22 })); });
        Z.forEach((p, i) => { const [x, y] = px(p); svg.append(make("circle", { cx: x, cy: y, r: 3.2, fill: blend(z.R[i]) })); });
        z.M.forEach((m, j) => { const [x, y] = px(m), [u, v] = px(goal[j]); svg.append(make("rect", { x: u - 9, y: v - 9, width: 18, height: 18, fill: "none", stroke: C.good, "stroke-width": 2.5 }), make("circle", { cx: x, cy: y, r: 6, fill: HUE[j], stroke: "#fff", "stroke-width": 1.5 })); });
        const doubt = z.R.filter(q => Math.max(...q) < .9).length / Z.length, X = v => 446 + (v - 1) * 10.8, Y = v => 236 - v * 4.2; meter(svg, 446, 16, 200, "penguins in doubt (no share above 90%)", doubt, 1, C.luck, pct(doubt));
        svg.append(words(446, 78, "how far EM ends from k-means", big), make("line", { x1: 446, x2: 720, y1: 238, y2: 238, class: "axis" }), words(446, 256, "blur 1"), words(720, 256, "blur 26", end), line(Array.from({ length: 26 }, (_, i) => [X(i + 1), Y(off(i + 1))]), C.grey, 2.5), make("circle", { cx: X(b), cy: Y(off(b)), r: 6, fill: C.ask }));
        say.textContent = b <= 3 ? "Almost no doubt: every penguin belongs to its nearest bell, and the bells stand in the green squares. This is k-means." : b >= 21 ? "So much blur that all penguins look alike: the three bells fall together in the middle." : `The colours mix near the borders. The bells end up to ${off(b).toFixed(1)} away from the green squares, where k-means puts its centres.`;
      }
      draw();
    };

    // 4. A bell that sits on one penguin
    views.crash = ({ el }) => {
      let e = 1, floor = false, one = 9; const m0 = mean(flock), s0 = Math.sqrt(mean(flock.map(x => (x - m0) ** 2))), n = flock.length; let G = [{ m: 3, s: .8, w: .5 }, { m: 4.6, s: .8, w: .5 }]; for (let i = 0; i < 300; i++) G = refit1(flock, share1(flock, G)); const honest = fit1(flock, G) * n;
      const width = v => Math.max(10 ** -v, floor ? .1 : 0), score = v => fit1(flock, [{ m: m0, s: s0, w: 1 - 1 / n }, { m: flock[one], s: width(v), w: 1 / n }]) * n;
      const names = ["no limit", "width at least 0.1 kg"], [bar, set] = pick(names, v => { floor = v === names[1]; draw(); }), [row, s1] = knob("make the bell narrower", 0, 12, .5, () => e, v => { e = v; draw(); }, () => `${width(e) >= .001 ? +width(e).toFixed(3) : width(e).toExponential(0)} kg`), [svg, say] = board(el, 262, bar, box(row));
      function draw() {
        set(floor ? names[1] : names[0]); s1(); svg.replaceChildren(); const X = v => 20 + (v - 2.2) * 76, w = width(e), top = 10; svg.append(words(14, 16, "one wide bell, one on a single penguin", big), make("line", { x1: 14, x2: 420, y1: 210, y2: 210, class: "axis" }));
        curve(svg, v => (1 - 1 / n) * hill(v, m0, s0), 2.2, 7.4, X, v => 210 - v * 150, C.grey); const tall = Math.min(180, hill(0, 0, w) / n * 150), p = flock[one], sw = Math.max(w * 76, .8); svg.append(line(Array.from({ length: 61 }, (_, i) => { const q = -3 + i / 10; return [X(p) + q * sw, 210 - tall * Math.exp(-q * q / 2)]; }), C.bad, 2.5));
        flock.forEach((v, i) => svg.append(make("circle", { cx: X(v), cy: 222, r: 4, fill: i === one ? C.bad : C.ask, "fill-opacity": .75 }))); [3, 4, 5, 6, 7].forEach(v => svg.append(words(X(v), 248, `${v} kg`, mid)));
        const A = v => 460 + v * 21.5, lo = -75, hi = -30, Y = v => 214 - 184 * (v - lo) / (hi - lo); svg.append(words(446, 16, "fit of the whole picture", big), make("line", { x1: 456, x2: 722, y1: 216, y2: 216, class: "axis" }), words(456, 234, "wide"), words(722, 234, "narrow", end), make("line", { x1: 456, x2: 722, y1: Y(honest), y2: Y(honest), stroke: C.good, "stroke-width": 2, "stroke-dasharray": "4 3" }), words(460, Y(honest) - 6, "the two real species"), line(Array.from({ length: 49 }, (_, i) => [A(i / 4), Y(score(i / 4))]), C.bad, 2.5), make("circle", { cx: A(e), cy: Y(score(e)), r: 6, fill: C.bad }));
        say.textContent = floor ? "With a smallest allowed width, the cheat stops paying: it stays below the honest answer." : score(e) > honest ? "The useless bell on one penguin now beats the honest answer, and it can go on for ever." : "Make the red bell narrower. It explains one penguin better and better, and ignores all others.";
      }
      draw();
    };

    // 5a. Which number of bells?
    const RULES = { "fit": ["fit", "fit on these penguins"], "new penguins": ["fresh", "fit on 2,400 new penguins"], "AIC": ["aic", "fit minus the AIC price"], "BIC": ["bic", "fit minus the BIC price"], "ICL": ["icl", "BIC minus doubt"], "silhouette": ["sil", "silhouette of k-means"], "elbow": ["elbow", "cost of k-means"] };
    const peak = a => 1 + a.indexOf(Math.max(...a)), SIZE = [60, 120, 240, 480];
    const cloud = (svg, X, more = {}) => X.forEach(p => { const [x, y] = px(p); if (x > 8 && x < 408 && y > 4 && y < 252) svg.append(make("circle", { cx: x, cy: y, r: 2.6, fill: C.ask, "fill-opacity": .65, ...more })); });
    views.count = ({ el }) => {
      let place = "four ovals", rule = "BIC", k = 2, size = 2; const memo = {}, S = () => memo[place + size] ??= scores(place, SIZE[size]);
      const [b1, set1] = pick(Object.keys(COLONY), v => { place = v; draw(); }), [b2, set2] = pick(Object.keys(RULES), v => { rule = v; draw(); }), [r1, s1] = knob("bells", 1, TOP, 1, () => k, v => { k = v; draw(); }), [r2, s2] = knob("penguins", 0, 3, 1, () => size, v => { size = v; draw(); }, v => String(SIZE[v]));
      const go = button("show its choice", () => { k = peak(S()[RULES[rule][0]]); draw(); }); b2.append(go); const [svg, say] = board(el, 276, b1, b2, box(r1, r2));
      function draw() {
        set1(place); set2(rule); s1(); s2(); const o = S(), [id, long] = RULES[rule], km = id === "sil" || id === "elbow", a = o[id], n = SIZE[size], top = peak(a); go.disabled = id === "elbow"; svg.replaceChildren(); land(svg); cloud(svg, o.X);
        if (km) o.centres[k - 1].forEach(c => { const [x, y] = px(c); svg.append(make("rect", { x: x - 7, y: y - 7, width: 14, height: 14, rx: 3, fill: C.van, stroke: "#fff", "stroke-width": 1.5 })); }); else o.fits[k - 1].forEach(g => svg.append(oval([g[0], g[1]], g.slice(2, 5), C.van)));
        const X = i => 462 + i * 36, base = km ? a : [...o.fit, ...a.filter(v => v > o.fit[0] - .6)], lo = id === "sil" ? 0 : Math.min(...base), hi = Math.max(...base), Y = v => clamp(176 - 140 * (v - lo) / (hi - lo || 1), 24, 184); svg.append(words(446, 14, long, big), make("line", { x1: 452, x2: 726, y1: 188, y2: 188, class: "axis" }));
        if (!km && id !== "fit") svg.append(line(o.fit.map((v, i) => [X(i), Y(v)]), C.grey, 2, { "stroke-dasharray": "4 3" }), words(X(7) + 6, Y(o.fit[7]) + 16, "fit", end)); const from = id === "sil" ? 1 : 0; svg.append(line(a.map((v, i) => [X(i), Y(v)]).slice(from), C.luck, 2.5)); a.forEach((v, i) => { if (i >= from) svg.append(make("circle", { cx: X(i), cy: Y(v), r: i + 1 === top && id !== "elbow" ? 7 : 3.5, fill: i + 1 === top && id !== "elbow" ? C.good : C.luck })); svg.append(words(X(i), 204, i + 1, { ...mid, class: i + 1 === k ? "big" : "" })); });
        svg.append(make("line", { x1: X(k - 1), x2: X(k - 1), y1: 24, y2: 188, stroke: C.grey, "stroke-dasharray": "2 3" })); ["fresh", "aic", "bic", "icl", "sil"].forEach((q, i) => svg.append(words(452 + i * 56, 232, ["new", "AIC", "BIC", "ICL", "silh."][i]), words(452 + i * 56, 254, peak(o[q]), big))); svg.append(words(446, 218, "each rule's choice", { style: "font-size:10px" }));
        const price = { aic: 6, bic: 3 * Math.log(n) }[id], gain = k < TOP ? n * (o.fit[k] - o.fit[k - 1]) : 0;
        say.textContent = price && k < TOP ? `One more bell would raise the total fit by ${gain.toFixed(1)}, and ${rule} charges ${price.toFixed(1)} for it: ${gain > price ? "worth it" : "not worth it"}. ` + (k === top ? "This is its best number." : "") : id === "fit" ? "The fit rises with every bell, so on its own it always asks for more." : id === "fresh" ? `Penguins that EM has not seen are the fairest judge. ${top} ${top === 1 ? "bell describes" : "bells describe"} them best; more start to copy chance patterns.` : id === "icl" ? `ICL also punishes doubt, so it dislikes bells that share penguins. Its choice: ${top}.` : id === "sil" ? `The silhouette asks whether penguins are nearer to their own group than to the next one. Its choice: ${top}.` : id === "elbow" ? "Look for the bend. People often disagree about where it is, and even evenly spread points can seem to have one." : `${rule} chooses ${top}.`;
      }
      draw();
    };

    // 5b. Start with too many and tax them
    views.prune = ({ el }) => {
      let place = "four ovals", tax = 10, f = 1, seed = 1; const memo = {}, run = () => memo[[place, tax, seed]] ??= (() => { const X = colony(place, 240, 3); return { X, T: taxed(X, plus(X, 14, dice(seed * 77 + 1)), tax) }; })(), at = () => Math.round((run().T.length - 1) * f ** 2);
      const [bar, set] = pick(Object.keys(COLONY), v => { place = v; draw(); }); bar.append(button("another start", () => { seed++; draw(); })); const [r1, s1] = knob("tax per bell", 0, 20, 1, () => tax, v => { tax = v; draw(); }, v => many(v, "penguin")), [r2, s2] = knob("round", 0, 1, .01, () => f, v => { f = v; draw(); }, () => String(at())), [svg, say] = board(el, 268, bar, box(r1, r2));
      function draw() {
        set(place); s1(); s2(); svg.replaceChildren(); land(svg); const { X, T } = run(), t = at(), G = T[t]; cloud(svg, X); G.forEach(g => svg.append(oval([g[0], g[1]], g.slice(2, 5), C.van, { "stroke-opacity": .35 + .65 * Math.min(1, g[5] * 6) })));
        svg.append(words(446, 14, "penguins held by each bell", big)); [...G].sort((a, b) => b[5] - a[5]).forEach((g, i) => svg.append(make("rect", { x: 446 + i * 20, y: 100 - 72 * Math.min(1, g[5] * 2.2), width: 16, height: 72 * Math.min(1, g[5] * 2.2) + 1, rx: 2, fill: C.van }))); svg.append(make("line", { x1: 446, x2: 726, y1: 101, y2: 101, class: "axis" }));
        const n = T.length - 1, U = i => 456 + 264 * Math.sqrt(i / n), V = v => 236 - v * 7; svg.append(words(446, 132, "bells left, round by round", big), make("line", { x1: 456, x2: 722, y1: 236, y2: 236, class: "axis" }), line(T.flatMap((g, i) => i && g.length !== T[i - 1].length ? [[U(i), V(T[i - 1].length)], [U(i), V(g.length)]] : [[U(i), V(g.length)]]), C.luck, 2.5), make("circle", { cx: U(t), cy: V(G.length), r: 6, fill: C.luck }), words(U(t) < 700 ? U(t) + 10 : U(t) - 10, V(G.length) - 8, G.length, U(t) < 700 ? big : { ...end, class: "big" }), words(456, 254, "0"), words(722, 254, `round ${n}`, end));
        const last = T.at(-1).length; say.textContent = tax === 0 ? "Without a tax, all 14 bells stay and describe chance patterns." : `Every round, each bell pays ${many(tax, "penguin")}. Those that can't pay vanish, and ${last} of 14 are left at the end.`;
      }
      draw();
    };

    // 6a. Free the weights
    views.free = ({ el }) => {
      let far = 7, free = true, f = 1; const memo = {}, truth = R => [[-R, 1 / 3], [-1, 1 / 3], [1, 1 / 3]];
      const run = () => memo[far + "" + free] ??= (() => { const D = sea(truth(far), -far - 5, 6, 320), third = [1 / 3, 1 / 3, 1 / 3], a = swim(D, [-far - .3, -far + .3, 0], third, false, 2500, 1e-9); return free ? swim(D, a.at(-1).slice(0, 3), third, true, 16000, 1e-6) : a; })();
      const names = ["keep the weights equal", "let the weights change"], [bar, set] = pick(names, v => { free = v === names[1]; f = 1; draw(); }), [r1, s1] = knob("distance of the lonely group", 5, 8, .5, () => far, v => { far = v; f = 1; draw(); }), [r2, s2] = knob("round", 0, 1, .005, () => f, v => { f = v; draw(); }, () => at()), [svg, say] = board(el, 268, bar, box(r1, r2));
      const at = () => Math.round((run().length - 1) * f);
      function draw() {
        set(names[+free]); s1(); s2(); svg.replaceChildren(); const T = run(), t = at(), q = T[t], X = v => 14 + (v + 11) * 27.5, Y = v => 236 - v * 640;
        svg.append(words(14, 16, "grey: the truth · colours: three fitted bells", big), make("line", { x1: 14, x2: 424, y1: 238, y2: 238, class: "axis" })); const P = Array.from({ length: 241 }, (_, i) => -11 + 15 * i / 240); svg.append(make("polygon", { points: path([[X(-11), 238], ...P.map(v => [X(v), Y(sum(truth(far).map(([m, w]) => w * hill(v, m, 1))))]), [X(4), 238]]), fill: C.grey, "fill-opacity": .3 }));
        [0, 1, 2].forEach(j => { curve(svg, v => q[3 + j] * hill(v, q[j], 1), -11, 4, X, Y, HUE[j]); svg.append(words(X(q[j]) + (Math.abs(q[0] - q[1]) < 1.5 ? [-16, 16, 0][j] : Math.abs(q[1] - q[2]) < 2.5 ? [0, -14, 14][j] : 0), 256, pct(q[3 + j]), { ...mid, style: `fill:${HUE[j]}` })); });
        const n = T.length - 1, U = i => 456 + 262 * i / Math.max(1, n), V = v => 226 - (v + 9.2) * 17.5, every = Math.max(1, Math.floor(n / 260)); svg.append(words(446, 16, "place of each bell, round by round", big), make("line", { x1: 456, x2: 720, y1: 238, y2: 238, class: "axis" }), words(456, 256, "0"), words(720, 256, `round ${n}`, end)); [0, 1, 2].forEach(j => svg.append(line(T.filter((_, i) => i % every === 0 || i === n).map((r, i, a) => [U(i === a.length - 1 ? n : i * every), V(r[j])]), HUE[j], 2.5))); svg.append(make("line", { x1: U(t), x2: U(t), y1: 28, y2: 238, stroke: C.grey, "stroke-dasharray": "3 3" }));
        const last = T.at(-1), ok = Math.max(...[-far, -1, 1].map(v => Math.min(...last.slice(0, 3).map(m => Math.abs(m - v))))) < .1, least = Math.min(...T.map(r => r[4]));
        say.textContent = !ok ? "Stuck for ever: two bells share the lonely group, and one bell covers the other two. Moving across the empty middle would lower the fit." : !free ? "The groups are so close that even equal weights find the way." : n < 3 ? "The groups are so close that equal weights had already found the way." : `Escaped. One bell shrinks to ${pct(least)} of the weight, slips across, and grows again: ${n} rounds in all.`;
      }
      draw();
    };

    // 6b. Keep only a few bells per penguin
    views.few = ({ el }) => {
      const r0 = dice(4), Kn = Array.from({ length: 40 }, () => [25, 5 + 90 * r0(), 4 + 52 * r0(), 1.8, 1.8]), [Z] = herd(9, Kn), start = plus(Z, 40, dice(2)), memo = {}, rounds = 20; let keep = 3, near = true;
      const run = (k, nb) => memo[k + "," + nb] ??= few(Z, start, 1.8, k, nb, rounds, dice(3)), names = ["look at every bell", "look only near the last ones"], [bar, set] = pick(names, v => { near = v === names[1]; draw(); }), [row, s1] = knob("bells kept per penguin", 1, 6, 1, () => keep, v => { keep = v; draw(); }), [svg, say] = board(el, 268, bar, box(row));
      function draw() {
        set(names[+near]); s1(); svg.replaceChildren(); land(svg); const full = run(40, 0), z = run(keep, near ? 5 : 0), a = z.looks / Z.length / rounds;
        Z.forEach((p, i) => { if (i % 3 === 0) { const [x, y] = px(p); svg.append(make("circle", { cx: x, cy: y, r: 2, fill: C.ask, "fill-opacity": .6 })); } }); z.M.forEach(m => { const [x, y] = px(m); svg.append(make("circle", { cx: x, cy: y, r: 6, fill: C.van, stroke: "#fff", "stroke-width": 1.2 })); });
        [130, 420, 610, 790].forEach(i => { const p = Z[i], [x, y] = px(p); z.M.map((m, j) => [gap(m, p), j]).sort((u, v) => u[0] - v[0]).slice(0, keep).forEach(([, j]) => { const [u, v] = px(z.M[j]); svg.append(make("line", { x1: x, y1: y, x2: u, y2: v, stroke: C.luck, "stroke-width": 2 })); }); svg.append(make("circle", { cx: x, cy: y, r: 5, fill: C.luck })); });
        svg.append(words(446, 16, "heights computed per penguin", big)); meter(svg, 446, 38, 200, "ordinary EM", 40, 40, C.grey, "40"); meter(svg, 446, 80, 200, "this version", a, 40, C.luck, a.toFixed(1)); svg.append(words(446, 144, "fit (higher is better)", big), words(446, 166, `ordinary EM: ${full.fit.toFixed(2)}`), words(446, 186, `this version: ${z.fit.toFixed(2)}`));
        say.textContent = (keep === 1 ? "One bell per penguin: that is k-means again, seen as a shortcut of EM. " : `Purple lines show the ${keep} bells that four penguins keep. `) + (near ? `Looking only around last round's bells, plus one at random, does ${(40 / a).toFixed(0)} times less work.` : "But finding the nearest bells still means looking at all 40.");
      }
      draw();
    };

    // 6c. A hidden line of reasoning
    views.pupil = ({ el }) => {
      const names = ["guess, then check", "told the answer"], Q = sheetOf(dice(6)), show = [0, 1, 2, 3, 7, 8, 9, 11], memo = {}; let told = false, tries = 1, first = 5, p, kept, trail, r, seed = 1;
      const reset = () => { p = [first / 100, (1 - first / 100) / 2, (1 - first / 100) / 2]; trail = [p[0]]; kept = null; r = dice(seed * 7919 + 5); }, avg = told => memo[[told, tries, first]] ??= (() => { const A = Array(9).fill(0); for (let s = 0; s < 80; s++) { let q = [first / 100, (1 - first / 100) / 2, (1 - first / 100) / 2]; const u = dice(s * 104729 + 3); A[0] += q[0] / 80; for (let t = 1; t < 9; t++) { [q] = lesson(Q, q, told, tries, u); A[t] += q[0] / 80; } } return A; })();
      const [bar, set] = pick(names, v => { told = v === names[1]; reset(); step(); draw(); }), next = button("next round", () => { step(); draw(); }), step = () => { [p, kept] = lesson(Q, p, told, tries, r); trail.push(p[0]); };
      bar.append(next, button("start again", () => { seed++; reset(); step(); draw(); })); const [r1, s1] = knob("guesses per sum", 1, 8, 1, () => tries, v => { tries = v; reset(); step(); draw(); }), [r2, s2, knobStart] = knob("right way at the start", 1, 40, 1, () => first, v => { first = v; reset(); step(); draw(); }, v => v + "%"), [svg, say] = board(el, 278, bar, box(r1, r2)); reset(); step();
      function draw() {
        set(names[+told]); s1(); s2(); r1.style.opacity = told ? .4 : 1; next.disabled = trail.length > 8; svg.replaceChildren(); svg.append(words(0, 16, `round ${trail.length - 1}: the way used for each sum`, big));
        show.forEach((i, n) => { const [a, b, c] = Q[i], y = 28 + n * 30, z = kept[i]; svg.append(make("rect", { x: 0, y, width: 416, height: 25, rx: 5, class: "slot" }), words(10, y + 17, `${a} × ${b} + ${c} = ${ways[0][1](a, b, c)}`), words(150, y + 17, z < 0 ? "no guess gave the answer: thrown away" : ways[z][0], z < 0 ? { opacity: .6 } : big)); if (z >= 0) svg.append(words(406, y + 17, z ? "lucky, wrong way" : "right way", { ...end, style: `fill:${z ? C.bad : C.good}` })); });
        const X = t => 470 + t * 31, Y = v => 236 - v * 200; svg.append(words(446, 16, "chance of the right way", big), make("line", { x1: 470, x2: 722, y1: 236, y2: 236, class: "axis" }), words(464, 40, "100%", end), words(464, 240, "0", end), words(722, 250, "rounds", end)); [false, true].forEach(k => { const A = avg(k); svg.append(line(A.map((v, t) => [X(t), Y(v)]), k ? C.luck : C.van, 2, { "stroke-dasharray": "5 4" })); }); trail.forEach((v, t) => svg.append(make("circle", { cx: X(t), cy: Y(v), r: 5, fill: told ? C.luck : C.van })));
        svg.append(words(470, 262, "orange: guess, then check"), words(470, 276, "purple: told the answer (dashed: average)")); const lucky = kept.filter(z => z > 0).length, got = kept.filter(z => z >= 0).length;
        say.textContent = `${got} of 60 sums give something to learn from; ${lucky} of those use a wrong way that happens to fit. ` + (told ? "Knowing the answer, the pupil looks only for ways that reach it, so no sum is wasted." : got < 30 ? "Most guesses are wasted while the pupil is weak." : "The better the pupil gets, the fewer guesses are wasted.");
      }
      draw();
    };

    // Finale: from k-means to EM, one switch at a time
    const HERDS = { "three round": [3, [[60, 22, 40, 5, 5], [60, 50, 18, 5, 5], [60, 78, 40, 5, 5]]], "long and thin": [3, [[70, 48, 16, 17, 2.6, .12], [70, 48, 30, 17, 2.6, .12], [70, 50, 45, 17, 2.6, .12]]], "big and small": [3, [[150, 40, 30, 12, 11], [30, 74, 14, 2.6, 2.6], [30, 76, 44, 2.6, 2.6]]], "overlapping": [3, [[70, 38, 24, 7, 7], [70, 54, 24, 7, 7], [70, 46, 40, 7, 7]]] };
    views.switches = ({ el }) => {
      const S = { sharing: ["all or nothing", "soft"], shape: ["round, equal", "own oval"], weights: ["equal", "free"] }, on = { sharing: 0, shape: 0, weights: 0 }, data = {}, memo = {}; let place = "long and thin", starts = 10;
      Object.entries(HERDS).forEach(([n, [s, k]]) => data[n] = herd(s, k));
      const run = (n, a, b, c) => memo[[n, a, b, c, starts]] ??= (() => { const [X, y] = data[n], r = dice(77); let best; for (let i = 0; i < starts; i++) { const z = em2(X, plus(X, 3, r), { soft: !!a, round: !b, free: !!c, rounds: 150 }); if (!best || z.fit > best.fit) best = z; } const [v, o] = match(best.R, y); return { ...best, right: v, order: o }; })();
      const [bar, set] = pick(Object.keys(HERDS), v => { place = v; draw(); }), rows = Object.entries(S).map(([k, o]) => { const row = h("div", "bar"); row.append(h("span", "", k + ":")); const [b, s] = pick(o, v => { on[k] = o.indexOf(v); draw(); }); b.style.margin = 0; row.append(...b.children); return [row, () => s(o[on[k]])]; }), [knobRow, s1] = knob("starts tried", 1, 10, 1, () => starts, v => { starts = v; draw(); });
      const [svg, say] = board(el, 268, bar, ...rows.map(r => r[0]), box(knobRow));
      function draw() {
        set(place); rows.forEach(r => r[1]()); s1(); svg.replaceChildren(); land(svg); const [X, y] = data[place], me = [on.sharing, on.shape, on.weights], z = run(place, ...me);
        z.M.forEach((m, j) => { const s = z.S[j]; svg.append(oval(m, s, HUE[z.order[j]])); }); X.forEach((p, i) => { const [a, b] = px(p), g = z.order[z.R[i].indexOf(Math.max(...z.R[i]))]; svg.append(make("circle", { cx: a, cy: b, r: 3, fill: blend([0, 1, 2].map(q => z.R[i][z.order.indexOf(q)])) })); if (g !== y[i]) svg.append(make("circle", { cx: a, cy: b, r: 5.5, fill: "none", stroke: C.bad, "stroke-width": 1.4 })); });
        svg.append(words(446, 14, "own label back", big)); Object.keys(HERDS).forEach((n, i) => { const Y = 34 + i * 59; svg.append(words(446, Y, n, n === place ? big : {})); [["k-means", 0, 0, 0], ["yours", ...me], ["full EM", 1, 1, 1]].forEach(([t, ...q], j) => { const v = run(n, ...q).right; svg.append(words(496, Y + 13 + j * 13, t, { ...end, style: "font-size:10px" }), make("rect", { x: 500, y: Y + 5 + j * 13, width: 180 * v, height: 10, rx: 3, fill: j === 1 ? C.good : C.grey, "fill-opacity": j === 1 ? .85 : .5 }), words(686, Y + 14 + j * 13, pct(v), { style: "font-size:10px" })); }); });
        const id = me.join(""), t = pct(z.right); say.textContent = (id === "000" ? "All switches left: this is k-means. " : id === "111" ? "All switches right: this is EM for free bell curves. " : "Something between k-means and EM. ") + `${t} of the penguins get their own label back; red rings mark the others.`;
      }
      draw();
    };

    export default { render({ model, el }) { const root = h("div", "bd"); el.append(root); views[model.get("mode")]({ el: root, fixed: model.get("fixed") }); } };
    """

    CSS = """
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
    .bd .face { fill: light-dark(#f5f6f8, #1d2125); stroke: #8a8f98; stroke-width: 1.3; }
    .bd .slot { fill: #8a8f98; fill-opacity: .14; }
    .bd .bar span { opacity: .75; } .bd .bar button { padding: 3px 8px; }
    .bd [role=button]:focus-visible { outline: 2px solid #8b5cf6; }
    """


@app.class_definition(hide_code=True)
class Lab(anywidget.AnyWidget):
    """The live pictures; `mode` says which one."""

    _esm = BASE + CORE
    _css = CSS
    mode = traitlets.Unicode("share").tag(sync=True)
    fixed = traitlets.Dict().tag(sync=True)


@app.function(hide_code=True)
def lab(mode):
    return mo.ui.anywidget(Lab(mode=mode))


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def judge(source):
    """Run the reader's E-step on a few penguins."""
    try:
        scope = {"exp": math.exp, "log": math.log, "pi": math.pi, "sqrt": math.sqrt}
        exec(source, scope)  # noqa: S102
        shares = scope["shares"]

        def close(x, species, want):
            got = list(shares(x, species))
            return len(got) == len(want) and all(
                abs(a - b) < 1e-6 for a, b in zip(got, want, strict=True)
            )

        def truth(x, species):
            logs = [math.log(w) - math.log(s) - (x - m) ** 2 / (2 * s * s) for m, s, w in species]
            heights = [math.exp(v - max(logs)) for v in logs]
            return [h / sum(heights) for h in heights]

        two = [(3.7, 0.4, 0.5), (5.6, 0.5, 0.5)]
        rare = [(3.7, 0.4, 0.95), (4.7, 0.4, 0.05)]
        three = [(3, 0.5, 0.2), (4, 0.3, 0.5), (6, 0.8, 0.3)]
        tests = {
            "Two equally common species": close(4.6, two, truth(4.6, two)),
            "Halfway between a common and a rare species": close(4.2, rare, [0.95, 0.05]),
            "Three species": close(4.4, three, truth(4.4, three)),
            "A lost 100 kg penguin still gets shares that add up to 1": close(
                100, two, truth(100, two)
            ),
        }
    except Exception as problem:  # noqa: BLE001
        return f"✗ `{type(problem).__name__}: {problem}`"
    rows = "\n".join(f"- {'✓' if ok else '✗'} {name}" for name, ok in tests.items())
    if all(tests.values()):
        return rows + "\n\n**All right.** This is the E-step that `em.py` uses, for one penguin."
    if not tests["Halfway between a common and a rare species"]:
        return (
            rows
            + "\n\n**Not yet.** Hint: section 1 multiplies each height by how common the species is."
        )
    return (
        rows
        + "\n\n**Nearly.** Hint: work with `log(height)`, subtract the largest one, and only then use `exp`."
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Expectation-maximization: from k-means to the newest research

    Someone weighed 40 penguins of two species, but the labels got lost. You guess the labels and the species together, see why that never makes things worse, and meet k-means as the version that knows no doubt.
    """)
    return


@app.cell(hide_code=True)
def _():
    _a = mo.mermaid("""
    graph LR
        A["1. Share, refit,<br/>repeat"] -->|"why trust it?"| B["2. It only<br/>climbs"]
        B -->|"remove<br/>the doubt"| C["3. k-means"]
    """)
    _b = mo.mermaid("""
    graph LR
        C["3. k-means"] -->|"doubt brings<br/>new trouble"| D["4. How EM<br/>fails"]
        D -->|"one choice<br/>is still open"| E["5. How many<br/>groups?"]
        E -->|"repair and<br/>enlarge it"| F["6. New<br/>research"]
    """)
    mo.vstack([_a, _b])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: the bell curve": mo.md(r"""
    Many measurements pile up around a middle $m$ and get rare far away. The **bell curve** (or Gaussian) describes this with two numbers: the middle $m$ and the width $s$.

    $$h(x) = \frac{1}{s\sqrt{2\pi}}\, e^{-(x-m)^2 / (2s^2)}$$

    A narrow bell is a tall one, because the area below it is always 1. About two thirds of the values lie closer to $m$ than $s$.
    """),
            "Optional refresher: updating a chance (Bayes' rule)": mo.md(r"""
    Of 100 penguins, 80 are blue and 20 orange. Half of the orange ones are heavier than 5 kg, but only 1 in 10 of the blue ones.

    So 8 blue and 10 orange penguins are that heavy. If you meet a heavy one, it is orange with chance $10 / (8 + 10) = 56\%$: *how common × how well it fits*, divided by the total.
    """),
            "Optional refresher: weighted average": mo.md(r"""
    If one penguin of 3 kg counts fully and one of 6 kg counts half, their weighted average is $(1 \cdot 3 + 0.5 \cdot 6) / (1 + 0.5) = 4$ kg.
    """),
            "Optional refresher: logarithms": mo.md(r"""
    $\log$ turns products into sums: $\log(ab) = \log a + \log b$. It always rises, so whatever makes $p$ largest also makes $\log p$ largest.

    It bends downwards. So the $\log$ of an average is never below the average of the $\log$s: for 1 and 9, $\log 5 = 1.61$ but $(\log 1 + \log 9)/2 = 1.10$.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Two easy halves of a hard problem

    With labels, describing each species would be easy: take averages. With known species, guessing labels would be easy too. We have neither, so start with a bad guess and alternate.
    **Press the first button again and again.** Drag a bell for another start, and click a bar to see its calculation.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("share")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    This is [expectation-maximization](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x) (EM, 1977). The **E-step** gives each penguin $i$ a share $r_{ij}$ of every species $j$, by Bayes' rule. The **M-step** refits each bell to its shares.

    $$r_{ij} = \frac{w_j\, h_j(x_i)}{\sum_k w_k\, h_k(x_i)} \qquad m_j = \frac{\sum_i r_{ij}\, x_i}{\sum_i r_{ij}} \qquad w_j = \text{average of } r_{ij}$$

    The **fit** is the average of $\log$(total height of the bells at each penguin). Here $w_j$ says how common a species is. Why is the weighted average the right middle?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the weighted average is the best middle**"),
            proof(
                [
                    (
                        r"\text{bell }j:\quad \sum_i r_i\,\log h(x_i)",
                        "A penguin with share r counts r times. Make this sum as large as possible.",
                    ),
                    (
                        r"=\text{const}-\frac{1}{2s^2}\sum_i r_i\,(x_i-m)^2",
                        "The logarithm of a bell curve is a parabola. Only the last sum depends on m.",
                    ),
                    (
                        r"\sum_i r_i(x_i-m)=0",
                        "Lowest point of the sum of squares: its slope in m is zero.",
                    ),
                    (
                        r"m=\frac{\sum_i r_i\,x_i}{\sum_i r_i}",
                        "Solve for m: the weighted average. The width works the same way.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Why it only climbs

    Each half looks sensible, but could the M-step ruin what the E-step built? To see that it can't, hold one bell still and move only the other. The green curve shows the fit for every place of its middle.
    **Alternate the two steps, then start on the right.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("bound")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    EM never needs the shape of the green hill. The E-step builds a simpler curve that touches it from below, and the M-step jumps to the top of that curve.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the fit never falls**"),
            proof(
                [
                    (
                        r"\ell(\theta)=\log\sum_j p_j(\theta)",
                        "One penguin: p is weight times height of bell j, and θ stands for all settings of the bells.",
                    ),
                    (
                        r"=\log\sum_j r_j\,\frac{p_j(\theta)}{r_j}\ \ge\ \sum_j r_j\log\frac{p_j(\theta)}{r_j}",
                        "For any shares r. The log of an average is at least the average of the logs.",
                    ),
                    (
                        r"\text{touches if }\ \frac{p_j}{r_j}\text{ is the same for all }j",
                        "Then there is nothing to average, so both sides are equal.",
                    ),
                    (
                        r"r_j=\frac{p_j(\theta_{\text{old}})}{\sum_k p_k(\theta_{\text{old}})}",
                        "The shares add up to 1, so these are the only ones that touch. That is the E-step.",
                    ),
                    (
                        r"\ell_{\text{new}}\ge B_{\text{new}}\ge B_{\text{old}}=\ell_{\text{old}}",
                        "B is the bound. It lies below, the M-step finds its top, and it touched at the old place.",
                    ),
                ],
                225,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    So the fit rises or stays. But EM climbs the hill it starts on, which may be a small one, just like k-means.

    ## 3. Remove the doubt, and k-means appears

    [k-means](k_means_and_beyond.html) has the same rhythm: join the nearest centre, move to the middle. Now with two measurements per penguin and three species, give all bells the same round shape and weight, and one shared width: the **blur**.
    **Turn the blur down to 1, then up to 26.** Green squares mark the k-means centres.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("blur")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: without blur, sharing means joining the nearest**"),
            proof(
                [
                    (
                        r"r_1=\frac{e^{-d_1/2s^2}}{e^{-d_1/2s^2}+e^{-d_2/2s^2}+\dots}",
                        "Equal weights and widths cancel. d is the squared distance to each middle; bell 1 is the nearest.",
                    ),
                    (
                        r"=\frac{1}{1+e^{-(d_2-d_1)/2s^2}+\dots}",
                        "Divide above and below by the term of the nearest bell.",
                    ),
                    (
                        r"s\to0:\quad e^{-(d_2-d_1)/2s^2}\to0",
                        "The difference is positive, and it is divided by something tiny.",
                    ),
                    (
                        r"r_1\to1,\quad\text{all others}\to0",
                        "The nearest bell gets everything, unless two are equally near. The M-step is then a plain average: k-means.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    There is a second bridge that needs no tiny blur. [Lücke and Forster](https://arxiv.org/abs/1704.04812) (2019) allow each penguin only *one* bell with a share. The best choice is then the nearest bell at **any** blur, and the bound from section 2 still never falls.

    | | k-means | EM with bell curves |
    | :-- | :-- | :-- |
    | Shares | all or nothing | soft: says how sure it is |
    | Shape of a group | round, all the same size | any oval, any size |
    | How common | plays no role | learned as $w_j$ |
    | Goal | small squared distances | a high fit |
    | You get | groups | groups, doubts, and a model that can invent new penguins |

    ## 4. How EM fails

    More freedom also means new ways to go wrong. The strangest one: a bell may sit on a single penguin.
    **Make the red bell narrower**, then set a limit.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("crash")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the best fit of all is useless**"),
            proof(
                [
                    (
                        r"\text{put a bell on }x_1:\quad h(x_1)=\frac{1}{s\sqrt{2\pi}}",
                        "At its middle, the exponential is 1.",
                    ),
                    (
                        r"\log\big(w\,h(x_1)+\dots\big)\ \ge\ \log\frac{w}{s\sqrt{2\pi}}\to\infty",
                        "As the width s goes to 0, penguin 1 is explained without limit.",
                    ),
                    (
                        r"\text{others}:\ \log(\dots)\ \ge\ \log\big(w'\,h'(x_i)\big)",
                        "The wide bell still covers them, so each keeps a fixed minimum.",
                    ),
                    (
                        r"\text{total fit}\to\infty",
                        "One term grows for ever and the rest can't sink below a limit.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | Trouble | What you see | Usual cure |
    | :-- | :-- | :-- |
    | Small hill | stops at a poor answer | several starts, or start from k-means |
    | Equal start | bells never separate | random starting places |
    | Collapse | a bell with almost no width | a smallest width, or a prior |
    | Overlap | many rounds, unsure labels | more data, fewer free settings |
    | How many bells? | the fit rises with every bell | the next section |

    ## 5. How many groups?

    So far, someone told you the number of species. Usually nobody does, and the fit can't help: it likes every extra bell.
    **Pick a rule and press "show its choice".** Then change the colony and the number of penguins.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("count")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: an extra bell never lowers the best fit**"),
            proof(
                [
                    (
                        r"\text{best fit with }K\text{ bells: }F_K",
                        "Take the best picture that K bells can make.",
                    ),
                    (
                        r"w\,h(x)=\tfrac{w}{2}h(x)+\tfrac{w}{2}h(x)",
                        "Split one bell into two equal halves. Every height stays the same.",
                    ),
                    (
                        r"\text{so }K+1\text{ bells can reach }F_K",
                        "That picture now has K + 1 bells and the same fit.",
                    ),
                    (
                        r"F_{K+1}\ge F_K",
                        "The best picture is at least as good as this one. So the fit alone can never say stop.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    So every rule sets something against the fit. A free oval in two dimensions has 6 settings: two for its middle, three for its shape, and its weight.

    | Rule | What it asks | Good for | Weak spot |
    | :-- | :-- | :-- | :-- |
    | New penguins (cross-validation) | how well are penguins described that EM never saw? | describing the data | needs data to spare, and several fits |
    | AIC | charge 1 per setting | describing the data | often takes too many here |
    | [BIC](https://doi.org/10.1214/aos/1176344136) | charge $\frac12 \log n$ per setting, for $n$ penguins | finding the true number of bells | cautious when data is short |
    | [ICL](https://doi.org/10.1109/34.865189) | BIC, and also charge for doubt | clearly separate groups | merges groups that overlap |
    | [Silhouette](https://doi.org/10.1016/0377-0427(87)90125-7) | is my own group nearer than the next? | k-means, round groups | can't judge a single group |
    | Elbow | where does the cost curve bend? | a first look | [no real theory behind it](https://arxiv.org/abs/2212.12189) |

    **An example:** for four ovals and 240 penguins, BIC charges $6 \cdot \frac12 \log 240 = 16.4$ per bell. The fourth bell raises the total fit by 45.4, the fifth only by 7.2, so BIC stops at four.

    Why $\frac12 \log n$? As an intuition: with more penguins, each setting is known more precisely, and writing it down that precisely takes about that much.

    ### A bell is not always a group

    Choose "one bent group" above: there are really two groups, but the bent one needs several bells. A good count of *bells* is then a bad count of *groups*. One repair is to choose the bells with BIC, then [merge bells that share many penguins](https://doi.org/10.1198/jcgs.2010.08111).

    ### Start with too many

    Instead of fitting every number, start with 14 bells and let each pay a tax in every round. Bells that can't pay disappear.
    **Move the tax, then drag the round back to watch them vanish.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("prune")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    This follows [Figueiredo and Jain](https://doi.org/10.1109/34.990138) (2002). Their tax is half a penguin per setting of the bell's place and shape, so 2.5 here. In this toy a few extra bells survive that. The paper then removes the weakest bell again and again and keeps the best-scoring picture; here you can raise the tax instead.

    Bayesian versions use a similar idea: they expect most weights to be small. A [2025 paper](https://arxiv.org/abs/2402.04412) starts with 100 groups inside a neural network and lets most of them empty out. Still, no method is certain: a popular Bayesian model with endlessly many groups was [proved](https://arxiv.org/abs/1309.0024) not to settle on the true number, even with endless data.

    **A practical recipe**

    1. Fit several numbers, each from several starts.
    2. To *describe* data, take the number that is best on new data. To *count* groups, compare BIC and ICL.
    3. If rules disagree, look at the picture: the groups probably overlap or aren't oval.
    4. Repeat with a random half of the data. A number you can trust comes back.

    ## 6. What the newest research changes

    ### Give it more freedom to escape

    For three or more groups, [Jin and others](https://arxiv.org/abs/1609.00978) proved in 2016 that small hills exist even with endless data, if the weights are known and kept fixed. A surprising cure was [published on 21 December 2026](https://arxiv.org/abs/2612.34252): pretend you *don't* know the weights.
    **Compare both buttons, then move the lonely group away.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("free")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Fixed weights build a wall: a full-size bell in the empty middle spoils the fit. A bell that may shrink goes around it, uphill all the way.

    The proof holds for one measurement per penguin, bells of equal known width, and endless data. The price is time: here the whole trip takes about 700 rounds at distance 7, but almost 12,000 at 8. With several measurements, [adding extra bells](https://arxiv.org/abs/2506.06584) also has a guarantee, if the groups are far enough apart.

    ### Don't look at every bell

    With thousands of bells, most shares are practically 0. So let each penguin keep only its best few, and search near those next time.
    **Change how many bells are kept, and where it looks.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("few")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    A [2026 paper](https://arxiv.org/abs/2501.12299) by the group behind the second bridge combines this with simpler ovals. The authors report bells with over 10 billion settings in total, fitted to about 100 million images in under nine hours on one processor. The picture above is a simplified version.

    ### Hide something bigger than a label

    The hidden part can also be a *line of reasoning*. A pupil sees sums and their final answers, but nobody says which way of working is right.
    **Press "next round", then switch to "told the answer".**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("pupil")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: keeping right answers is an E-step**"),
            proof(
                [
                    (
                        r"p(z\mid\text{answer})=\frac{p(z)\;p(\text{answer}\mid z)}{p(\text{answer})}",
                        "Bayes' rule. z is the hidden way of working.",
                    ),
                    (
                        r"p(\text{answer}\mid z)=1\text{ or }0",
                        "A way of working either reaches the given answer or it doesn't.",
                    ),
                    (
                        r"p(z\mid\text{answer})=\frac{p(z)}{\text{sum over right ways}}",
                        "Ways that miss the answer drop out. The rest keep their proportions.",
                    ),
                    (
                        r"\text{guess }z,\text{ keep it if the answer is right}",
                        "This draws exactly from those chances. Training on what was kept is the M-step.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Language models are trained in this style: write several solutions, keep the ones with the right answer, and learn from them. A [December 2026 paper](https://arxiv.org/abs/2512.20169) spells out the link to EM. Showing the model the right answer while it reasons gave the best accuracy in 37 of 45 comparisons.

    <small>The toy pupil samples perfectly from the right chances. A real model is only asked to explain the answer, which is an approximation. More on this kind of training: [post-training](../language-models/post_training.html).</small>

    | Hidden part | E-step | M-step | Work |
    | :-- | :-- | :-- | :-- |
    | Reasoning, rated by a reward | weigh solutions by reward | train on the weighted ones | [EM policy gradient](https://arxiv.org/abs/2504.18587) (2026) |
    | The clean picture behind a damaged one | restore it with a diffusion model | retrain that model | [DiEM](https://arxiv.org/abs/2405.13712) (2024), [DiffEM](https://arxiv.org/abs/2510.12691) (2025) |
    | Labels, with group sizes fixed | share by optimal transport | refit as usual | [Sinkhorn-EM](https://arxiv.org/abs/2605.03240) (2026) |
    | Labels, solved by a trained transformer | attention can imitate the sharing | and the averaging | [TGMM](https://arxiv.org/abs/2505.11918) (2026) |

    ## Putting it together

    k-means and EM are the two ends of three switches. The labels are known here, so you can count how many penguins get their own back.
    **Find the best setting for each colony.** Is full EM always the winner?
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("switches")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | Colony | What it needs | Why |
    | :-- | :-- | :-- |
    | three round | nothing special | every setting finds clear round groups |
    | long and thin | soft sharing and own ovals | k-means cuts long groups across |
    | big and small | own ovals and free weights | equal round groups take a bite out of the big one |
    | overlapping | k-means, or round bells | too much freedom fits chance patterns instead |

    So use k-means for speed and round groups, and EM when shapes differ or doubt matters. If groups overlap and data is short, fewer free settings are safer.

    ## The code

    Everything needs only NumPy. The third tab turns EM into k-means, and the last one chooses the number of bells.
    """)
    return


@app.cell(hide_code=True)
def _():
    _parts = {
        "E-step": ("def e_step", "def m_step"),
        "M-step": ("def m_step", "def harden"),
        "The k-means switch": ("def harden", "def fit"),
        "All of EM": ("def fit", "def bic"),
        "How many bells": ("def bic", "if __name__"),
    }
    _tabs = mo.ui.tabs(
        {
            name: mo.ui.code_editor(
                EM[EM.index(a) : EM.index(b)].strip(), language="python", disabled=True
            )
            for name, (a, b) in _parts.items()
        }
    )
    mo.vstack([_tabs, mo.download(EM.encode(), filename="em.py", label="Download em.py")])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Your turn: write the E-step

    This function shares one penguin of weight `x` between species, each given as `(middle, width, how common)`. It forgets something from section 1. **Repair it until all tests pass.** The last test needs a trick with logarithms.
    """)
    return


@app.cell(hide_code=True)
def _():
    attempt = mo.ui.code_editor(
        dedent("""
        def shares(x, species):
            heights = [exp(-((x - m) ** 2) / (2 * s * s)) / s for m, s, common in species]
            return [h / sum(heights) for h in heights]
        """).strip(),
        language="python",
        debounce=True,
    )
    return (attempt,)


@app.cell(hide_code=True)
def _(attempt):
    mo.vstack([attempt, mo.md(judge(attempt.value))])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Check yourself

    Drag each answer to its case.
    """)
    return


@app.cell(hide_code=True)
def _():
    MatchingWidget(
        question="What explains it?",
        left=[
            "The fit never falls",
            "k-means has no doubt",
            "A bell with almost no width",
            "A stuck bell gets free",
            "Keeping right answers while training",
            "The fit alone can't choose the number of bells",
        ],
        right=[
            "one penguin is explained without limit",
            "the bound touches at the old place",
            "it loses weight, crosses over, and grows",
            "the blur has gone to zero",
            "an E-step for hidden reasoning",
            "splitting a bell in two changes nothing",
        ],
        correct_matches={0: 1, 1: 3, 2: 0, 3: 2, 4: 4, 5: 5},
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>All penguins are invented. Results of the papers are their authors' own, and most of the newest ones are preprints. Not covered: EM for time series (hidden Markov models), and full Bayesian versions.</small>
    """)
    return


if __name__ == "__main__":
    app.run()
