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
# title = "k-means and its successors: k-means++, k-means|| and e-means"
# summary = "Place ice cream vans in a town: get k-means stuck, free it with a fair lottery, share the work, and see why e-means finds better places after reading the data only a few times."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="k-means and its successors")

with app.setup:
    import json
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour: blue = visitors, orange = vans, purple = chance and helpers, green/red = good/bad.

    KMEANS = '''"""k-means and its descendants, with NumPy only. Points are rows of X."""
import numpy as np


def nearest(X, C, block=4096):
    """For each point: its nearest centre, and the squared distances to the nearest two."""
    who, d1, d2 = np.empty(len(X), int), np.empty(len(X)), np.empty(len(X))
    for i in range(0, len(X), block):
        x = X[i : i + block]
        D = (x * x).sum(1)[:, None] - 2 * (x @ C.T) + (C * C).sum(1)
        rows = np.arange(len(x))
        a = D.argmin(1)
        who[i : i + block], d1[i : i + block] = a, D[rows, a]
        D[rows, a] = np.inf
        d2[i : i + block] = D.min(1)
    return who, np.maximum(d1, 0), np.maximum(d2, 0)


def cost(X, C):
    return nearest(X, C)[1].mean()


def totals(X, who, k):
    """Sum and count per centre. Parts of the data can be totalled apart, then added."""
    S, N = np.zeros((k, X.shape[1])), np.bincount(who, minlength=k)
    full = N > 0
    if full.any():  # sort the points by centre, then add up each stretch
        S[full] = np.add.reduceat(X[who.argsort()], (N.cumsum() - N)[full], axis=0, dtype=float)
    return S, N.astype(float)


def lloyd(X, C, rounds=25):
    C = C.copy()
    for _ in range(rounds):
        S, N = totals(X, nearest(X, C)[0], len(C))
        full = N > 0  # a centre without points stays where it is
        C[full] = S[full] / N[full, None]
    return C


def seed_random(X, k, rng):
    return X[rng.choice(len(X), k, replace=False)].copy()


def seed_plus(X, k, rng, weight=None):
    """k-means++: a point's chance grows with its squared distance to the nearest centre."""
    w = np.ones(len(X)) if weight is None else weight
    C = [X[rng.choice(len(X), p=w / w.sum())]]
    d = ((X - C[0]) ** 2).sum(1)
    while len(C) < k:
        p = w * d
        p = p if p.sum() > 0 else w  # fewer different points than centres
        C.append(X[rng.choice(len(X), p=p / p.sum())])
        d = np.minimum(d, ((X - C[-1]) ** 2).sum(1))
    return np.array(C)


def seed_parallel(X, k, rng, rounds=5, per_round=None):
    """k-means||: draw about 2k candidates per round, weigh them, then pick k of them."""
    per_round = per_round or 2 * k
    C = X[rng.integers(len(X))][None]
    d = ((X - C[0]) ** 2).sum(1)
    for _ in range(rounds):
        if d.sum() == 0:
            break
        new = X[rng.random(len(X)) < per_round * d / d.sum()]
        if len(new):
            C, d = np.vstack([C, new]), np.minimum(d, nearest(X, new)[1])
    weight = np.bincount(nearest(X, C)[0], minlength=len(C)).astype(float)
    return seed_plus(C, k, rng, weight)


def emeans(X, k, rng, epochs=3, batch=None, step=None):
    """e-means (Bessa et al., 2026), with a slightly simplified last pass."""
    n, d = X.shape
    if batch is None:  # the paper's rules for batch size and first step
        batch = 2 ** round(np.log2(0.035 * k**0.13 * n**0.88 * epochs**0.81))
        batch = batch if n <= 2_000_000 else batch // 8
    batch = max(1, min(batch, n))
    if step is None:
        step = min(1, 0.824 * k**-0.46 * batch**0.9 * n**-0.45 * epochs**-0.11)
    C = seed_random(X, k, rng)
    N = np.full(k, 1e-10)  # the random start weighs almost nothing
    S = N[:, None] * C
    R = np.zeros(k)  # what removing a centre would cost
    U, axis = np.zeros((k, d)), rng.normal(size=(k, d))  # a cluster's long axis
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    owner, stale = np.zeros(n, int), np.zeros(n, bool)
    updates, t = epochs * (n // batch), 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for b in range(n // batch):
            rows = order[b * batch : (b + 1) * batch] if b + 1 < n // batch else order[b * batch :]
            x = X[rows]
            a = step * (0.1 + 0.45 * (1 + np.cos(np.pi * t / updates)))
            who, d1, d2 = nearest(x, C)
            owner[rows], stale[rows] = who, False
            y = x - C[who]
            along = totals((y * axis[who]).sum(1)[:, None] * y, who, k)[0]
            s, m = totals(x, who, k)
            N, S = (1 - a) * N + a * m, (1 - a) * S + a * s
            R = (1 - a) * R + a * np.bincount(who, d2 - d1, k)
            U = (1 - a) * U + a * along
            C, size = S / N[:, None], np.linalg.norm(U, axis=1)
            ok = size > 0
            axis[ok] = U[ok] / size[ok, None]
            t += 1
            if t % 5 == 0:  # move useless centres to where a split helps most
                idle = (R == 0) | (R < 0.3 * np.median(R))
                donors = np.flatnonzero(~idle)[np.argsort(-size[~idle])]
                poor = np.flatnonzero(idle)[np.argsort(R[idle])]
                for i, j in zip(poor, donors):
                    if 2 / np.pi * size[j] <= R[i]:
                        break
                    shift = np.sqrt(2 * size[j] / (np.pi * N[j])) * axis[j]
                    C[i], C[j] = C[j] + shift, C[j] - shift
                    for v in (N, R, U):
                        v[j] /= 2
                        v[i] = v[j]
                    axis[i] = axis[j]
                    S[i], S[j] = N[i] * C[i], N[j] * C[j]
                    stale |= (owner == i) | (owner == j)
    if stale.any():
        owner[stale] = nearest(X[stale], C)[0]
    S, N = totals(X, owner, k)  # finish with plain means of the last pass
    full = N > 0
    C[full] = S[full] / N[full, None]
    return C


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    towns = rng.normal(size=(300, 16)) * 3
    X = towns[rng.integers(300, size=20_000)] + rng.normal(size=(20_000, 16))
    k = 256
    for name, C, passes in [
        ("random start + Lloyd", lloyd(X, seed_random(X, k, rng)), 25),
        ("k-means++    + Lloyd", lloyd(X, seed_plus(X, k, rng)), k + 25),
        ("k-means||    + Lloyd", lloyd(X, seed_parallel(X, k, rng)), 6 + 25),
        ("e-means, 3 passes   ", emeans(X, k, rng, 3), 3),
    ]:
        print(f"{name}  cost {cost(X, C):.3f}  after about {passes} passes over the data")
'''

    # Costs on real text vectors, measured with kmeans.py.
    REAL = json.loads(
        r"""{"random": [[0, 1.13458], [1, 0.67011], [2, 0.64912], [3, 0.64156], [4, 0.63765], [5, 0.63517], [6, 0.63351], [7, 0.63237], [8, 0.6315], [9, 0.63087], [10, 0.63041], [11, 0.63004], [12, 0.62975], [13, 0.62952], [14, 0.62934], [15, 0.62918], [16, 0.62905], [17, 0.62893], [18, 0.62883], [19, 0.62873], [20, 0.62866], [21, 0.62859], [22, 0.62854], [23, 0.62849], [24, 0.62846], [25, 0.62843]], "plus": [[1024, 1.13314], [1025, 0.66874], [1026, 0.64828], [1027, 0.64091], [1028, 0.63713], [1029, 0.6348], [1030, 0.63328], [1031, 0.63221], [1032, 0.63145], [1033, 0.63088], [1034, 0.63043], [1035, 0.63008], [1036, 0.6298], [1037, 0.62957], [1038, 0.62938], [1039, 0.62922], [1040, 0.6291], [1041, 0.62899], [1042, 0.62891], [1043, 0.62884], [1044, 0.62877], [1045, 0.62872], [1046, 0.62868], [1047, 0.62864], [1048, 0.62862], [1049, 0.62859]], "parallel": [[6, 1.11494], [7, 0.66545], [8, 0.64673], [9, 0.63992], [10, 0.63629], [11, 0.6341], [12, 0.63265], [13, 0.63161], [14, 0.63086], [15, 0.6303], [16, 0.62986], [17, 0.62953], [18, 0.62926], [19, 0.62905], [20, 0.62888], [21, 0.62873], [22, 0.62861], [23, 0.62851], [24, 0.62842], [25, 0.62835], [26, 0.6283], [27, 0.62825], [28, 0.62821], [29, 0.62817], [30, 0.62815], [31, 0.62812]], "emeans": [[1, 0.62941], [2, 0.62543], [3, 0.6236], [5, 0.62263]], "lo": 0.62, "hi": 0.66, "say": "e-means passes the final result of the others after 2 passes. The axis doesn't start at 0: all methods end within about 1% of each other."}"""
    )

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

    // ---- the town: villages of visitors, plus a few hermits
    const dice = seed => () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296; };
    const bell = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
    const gap = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
    const near = (p, C) => { let a = 0, d1 = Infinity, d2 = Infinity; for (let j = 0; j < C.length; j++) { const d = gap(p, C[j]); if (d < d1) { d2 = d1; d1 = d; a = j; } else if (d < d2) d2 = d; } return [a, d1, d2]; };
    const cost = (X, C) => X.reduce((s, p) => s + near(p, C)[1], 0) / X.length;
    const sample = (X, k, r) => { const a = X.map((_, i) => i); for (let i = 0; i < k; i++) { const j = i + Math.floor(r() * (a.length - i)); [a[i], a[j]] = [a[j], a[i]]; } return a.slice(0, k).map(i => [...X[i]]); };
    const draw1 = (w, r) => { const sum = w.reduce((a, b) => a + b, 0); let u = r() * sum; for (let i = 0; i < w.length; i++) if ((u -= w[i]) < 0) return i; return w.length - 1; };
    const centres = (X, who, C) => { const S = C.map(() => [0, 0, 0]); X.forEach((p, i) => { const s = S[who[i]]; s[0] += p[0]; s[1] += p[1]; s[2]++; }); return C.map((c, j) => S[j][2] ? [S[j][0] / S[j][2], S[j][1] / S[j][2]] : c); };
    const joined = (X, C) => { const k = C.length, x = C.map(c => c[0]), y = C.map(c => c[1]); return X.map(p => { let a = 0, m = Infinity; for (let j = 0; j < k; j++) { const u = p[0] - x[j], v = p[1] - y[j], d = u * u + v * v; if (d < m) { m = d; a = j; } } return a; }); };
    const lloyd = (X, C, rounds) => { for (let t = 0; t < rounds; t++) C = centres(X, joined(X, C), C); return C; };
    const plus = (X, k, r, w = X.map(() => 1), power = 1) => { const C = [[...X[draw1(w, r)]]]; let d = X.map(p => gap(p, C[0])); while (C.length < k) { const i = draw1(d.map((v, i) => w[i] * v ** power), r); C.push([...X[i]]); d = d.map((v, n) => Math.min(v, gap(X[n], X[i]))); } return C; };
    const oversample = (X, r, rounds, per) => { const layers = [[[...X[Math.floor(r() * X.length)]]]]; let d = X.map(p => gap(p, layers[0][0])); for (let t = 0; t < rounds; t++) { const sum = d.reduce((a, b) => a + b, 0), fresh = X.filter((_, i) => r() < per * d[i] / sum).map(p => [...p]); layers.push(fresh); if (fresh.length) d = d.map((v, i) => Math.min(v, near(X[i], fresh)[1])); } return layers; };
    const weigh = (X, C) => { const w = C.map(() => 0); X.forEach(p => w[near(p, C)[0]]++); return w; };

    // Mini-batches. forget: "never" (running mean) or a step; parts of e-means can be switched off.
    const batches = (X, C, r, { epochs, B, step = .4, never = false, shrink = true, rescue = true, finish = true, light = true, watch = () => {} }) => {
      const k = C.length, n = X.length, per = Math.floor(n / B), M = epochs * per; C = C.map(c => [...c]);
      let N = C.map(() => light ? 1e-10 : B / k); let S = C.map((c, j) => [c[0] * N[j], c[1] * N[j]]); const R = C.map(() => 0), U = C.map(() => [0, 0]), ax = C.map(() => { const a = r() * 2 * Math.PI; return [Math.cos(a), Math.sin(a)]; });
      if (never) { N = C.map(() => 0); S = C.map(() => [0, 0]); } const owner = X.map(() => -1), old = X.map(() => false); let t = 0, moved = 0; const order = X.map((_, i) => i);
      for (let e = 0; e < epochs; e++) {
        for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
        for (let b = 0; b < per; b++) {
          const a = never ? 1 : shrink ? step * (.1 + .45 * (1 + Math.cos(Math.PI * t / M))) : step, keep = never ? 1 : 1 - a;
          const m = C.map(() => 0), s = C.map(() => [0, 0]), g = C.map(() => 0), u = C.map(() => [0, 0]);
          for (let q = b * B; q < (b + 1 < per ? (b + 1) * B : n); q++) { const i = order[q], p = X[i], [j, d1, d2] = near(p, C); owner[i] = j; old[i] = false; m[j]++; s[j][0] += p[0]; s[j][1] += p[1]; g[j] += d2 - d1; const y = [p[0] - C[j][0], p[1] - C[j][1]], z = ax[j][0] * y[0] + ax[j][1] * y[1]; u[j][0] += z * y[0]; u[j][1] += z * y[1]; }
          for (let j = 0; j < k; j++) { N[j] = keep * N[j] + a * m[j]; R[j] = keep * R[j] + a * g[j]; for (const v of [0, 1]) { S[j][v] = keep * S[j][v] + a * s[j][v]; U[j][v] = keep * U[j][v] + a * u[j][v]; } if (N[j]) C[j] = [S[j][0] / N[j], S[j][1] / N[j]]; const L = Math.hypot(...U[j]); if (L) ax[j] = [U[j][0] / L, U[j][1] / L]; }
          t++;
          if (rescue && !never && t % 5 === 0) {
            const med = [...R].sort((x, y) => x - y), mid = (med[(k - 1) >> 1] + med[k >> 1]) / 2, idle = R.map(v => v === 0 || v < .3 * mid), L = U.map(v => Math.hypot(...v)), all = R.map((_, j) => j);
            const poor = all.filter(j => idle[j]).sort((x, y) => R[x] - R[y]), rich = all.filter(j => !idle[j]).sort((x, y) => L[y] - L[x]);
            for (let q = 0; q < Math.min(poor.length, rich.length); q++) { const i = poor[q], j = rich[q]; if (2 / Math.PI * L[j] <= R[i]) break; const h = Math.sqrt(2 * L[j] / (Math.PI * N[j])), c = C[j]; C[i] = [c[0] + h * ax[j][0], c[1] + h * ax[j][1]]; C[j] = [c[0] - h * ax[j][0], c[1] - h * ax[j][1]]; N[i] = N[j] /= 2; R[i] = R[j] /= 2; U[j] = [U[j][0] / 2, U[j][1] / 2]; U[i] = [...U[j]]; ax[i] = [...ax[j]]; for (const w of [i, j]) S[w] = [C[w][0] * N[w], C[w][1] * N[w]]; owner.forEach((o, z) => { if (o === i || o === j) old[z] = true; }); moved++; }
          }
          watch(t / per, C, moved);
        }
      }
      if (finish) { C = centres(X, owner.map((o, i) => old[i] ? near(X[i], C)[0] : o), C); watch(epochs, C, moved); }
      return C;
    };
    const rule = (n, k, T) => { const B = Math.min(n, 2 ** Math.round(Math.log2(.035 * k ** .13 * n ** .88 * T ** .81))); return [B, Math.min(1, .824 * k ** -.46 * B ** .9 * n ** -.45 * T ** -.11)]; };
    // The small town: six villages and three hermits. Units: 0..100 across, 0..60 down.
    const small = (seed, hermits = 0, size = 25) => { const r = dice(seed), at = [[16, 14], [20, 45], [46, 30], [58, 32], [80, 13], [84, 47]], X = []; at.forEach(([x, y], v) => { for (let i = 0; i < size; i++) X.push([clamp(x + bell(r) * 3.6, 2, 98), clamp(y + bell(r) * 3.6, 2, 58)]); }); [[97, 3], [3, 57], [50, 57], [35, 3], [3, 30]].slice(0, hermits).forEach(p => X.push(p)); return X; };
    const best = (X, k) => { const r = dice(99); let b = null, v = Infinity; for (let i = 0; i < 40; i++) { const C = lloyd(X, plus(X, k, r), 20), c = cost(X, C); if (c < v) { v = c; b = C; } } return [b, v]; };
    const K = 4, px = p => [8 + p[0] * K, 8 + p[1] * K];
    const land = svg => svg.append(make("rect", { x: 0, y: 0, width: 416, height: 256, rx: 8, class: "slot" }));
    const dots = (svg, X, r = 2.6, f = C.ask) => X.forEach(p => { const [x, y] = px(p); svg.append(make("circle", { cx: x, cy: y, r, fill: f, "fill-opacity": .75 })); });
    const spokes = (svg, X, V, who, o = .3) => X.forEach((p, i) => { if (who[i] < 0) return; const [a, b] = px(p), [c, d] = px(V[who[i]]); svg.append(make("line", { x1: a, y1: b, x2: c, y2: d, stroke: C.grey, "stroke-opacity": o })); });
    const van = (p, label, f = C.van, s = 9) => { const [x, y] = px(p), g = make("g", { transform: `translate(${x.toFixed(1)} ${y.toFixed(1)})` }); g.append(make("rect", { x: -s, y: -s, width: 2 * s, height: 2 * s, rx: 4, fill: f, stroke: "#fff", "stroke-width": 1.5 })); if (label !== undefined) g.append(words(0, 4, label, { ...mid, class: "big", style: "fill:#fff" })); return g; };
    const ring = (p, r = 14, f = C.good) => { const [x, y] = px(p); return make("circle", { cx: x, cy: y, r, fill: "none", stroke: f, "stroke-width": 2, "stroke-dasharray": "4 3" }); };
    const board = (el, H, ...top) => { const svg = make("svg", { viewBox: `0 0 740 ${H}` }), say = h("div", "say"); el.append(...top, svg, say); return [svg, say]; };
    const bars = (svg, x, y, w, rows, top) => rows.forEach(([t, v, f, shown, on = true], i) => { const Y = y + i * 42; svg.append(words(x, Y + 9, t), make("rect", { x, y: Y + 14, width: Math.max(2, w * v / top), height: 17, rx: 4, fill: f, "fill-opacity": on ? .85 : .35 }), words(x + 6 + w * v / top, Y + 27, shown)); });

    const views = {};

    // 1. Join the nearest van, move to the middle
    views.steps = ({ el }) => {
      const X = small(4), [, low] = best(X, 6), unlucky = [[10, 20], [15, 9], [22, 14], [20, 45], [52, 30], [82, 30]]; let V, who, trail, turn, seed = 7;
      const reset = W => { V = W.map(c => [...c]); who = X.map(p => near(p, V)[0]); trail = [cost(X, V)]; turn = "move"; };
      const paid = () => X.reduce((s, p, i) => s + gap(p, V[who[i]]), 0) / X.length;
      const step = () => { if (turn === "move") { V = centres(X, who, V); turn = "join"; } else { who = X.map(p => near(p, V)[0]); turn = "move"; } trail.push(paid()); };
      const bar = h("div", "bar"), go = button("", () => { step(); draw(); });
      bar.append(go, button("run to the end", () => { for (let i = 0; i < 80; i++) { step(); if (trail.length > 3 && trail.at(-1) > trail.at(-3) - 1e-9) break; } draw(); }), button("unlucky start", () => { reset(unlucky); draw(); }), button("random start", () => { reset(sample(X, 6, dice(seed++ * 77))); draw(); }));
      const [svg, say] = board(el, 262, bar); reset(unlucky);
      function draw() {
        svg.replaceChildren(); land(svg); spokes(svg, X, V, who, .35); dots(svg, X); go.textContent = turn === "move" ? "vans: move to the middle" : "visitors: join the nearest van";
        V.forEach((c, j) => { const g = van(c, j + 1); g.style.cursor = "grab"; g.setAttribute("tabindex", 0); g.setAttribute("aria-label", `van ${j + 1}`); const put = (x, y) => { V[j] = [clamp(x, 1, 99), clamp(y, 1, 59)]; who = X.map(p => near(p, V)[0]); trail = [paid()]; turn = "move"; };
          g.addEventListener("pointerdown", e => { e.preventDefault(); const at = q => { const b = svg.getBoundingClientRect(), s = 740 / b.width; put(((q.clientX - b.left) * s - 8) / K, ((q.clientY - b.top) * s - 8) / K); draw(); }, up = () => { window.removeEventListener("pointermove", at); window.removeEventListener("pointerup", up); }; window.addEventListener("pointermove", at); window.addEventListener("pointerup", up); }); arrows(g, (x, y) => { put(V[j][0] + 2 * x, V[j][1] - 2 * y); draw(); svg.querySelector(`[aria-label="van ${j + 1}"]`).focus(); }); svg.append(g); });
        const x0 = 470, top = Math.max(trail[0], low) * 1.08, n = Math.max(12, trail.length - 1), P = trail.map((v, i) => [x0 + i * 250 / n, 225 - 190 * v / top]);
        svg.append(words(x0 - 24, 16, "cost (mean squared walk)", { class: "big" }), make("line", { x1: x0, x2: x0 + 250, y1: 225, y2: 225, class: "axis" }), make("line", { x1: x0, x2: x0 + 250, y1: 225 - 190 * low / top, y2: 225 - 190 * low / top, stroke: C.good, "stroke-dasharray": "4 3" }), words(x0 + 250, 220 - 190 * low / top, `best known: ${low.toFixed(0)}`, { "text-anchor": "end" }), words(x0, 244, "half-steps"));
        svg.append(line(P, C.van, 2.5)); P.forEach(([x, y]) => svg.append(make("circle", { cx: x, cy: y, r: 3.5, fill: C.van }))); svg.append(words(P.at(-1)[0] + 7, P.at(-1)[1] - 7, trail.at(-1).toFixed(0), { class: "big" }));
        const still = trail.length > 3 && trail.at(-1) > trail.at(-3) - 1e-9, now = trail.at(-1);
        say.textContent = still ? now < low * 1.02 ? "Nothing changes any more, and this is the best known answer." : `Nothing changes any more, but the cost is ${(now / low).toFixed(1)} times the best known. It is stuck: drag a van to help.` : turn === "move" ? "Each visitor walks to the nearest van. Now each van can move to the middle of its visitors." : "The vans moved. Now some visitors may have a nearer van.";
      }
      draw();
    };

    // 2. Three ways to place the vans
    views.seeds = ({ el }) => {
      const names = ["any visitor", "the farthest", "a fair lottery"], power = { "any visitor": 0, "the farthest": 99, "a fair lottery": 1 }; let rule = "a fair lottery", hermits = 1, seed = 5, X, V, r; const memo = {};
      const place = (V, r) => { const d = V.length ? X.map(p => near(p, V)[1]) : X.map(() => 1); return [...X[rule === "the farthest" && V.length ? d.indexOf(Math.max(...d)) : draw1(rule === "any visitor" ? X.map(() => 1) : d, r)]]; };
      const reset = () => { X = small(4, hermits, 60); V = []; r = dice(seed * 1337); V.push(place(V, r)); V.push(place(V, r)); };
      const trial = () => { const id = rule + hermits; if (memo[id]) return memo[id]; const low = best(X, 6)[1], q = dice(31), out = []; for (let i = 0; i < 150; i++) { const W = []; while (W.length < 6) W.push(place(W, q)); out.push(cost(X, lloyd(X, W, 15)) / low); } return memo[id] = out; };
      const [bar, set] = pick(names, v => { rule = v; reset(); draw(); }), [row, s1] = knob("hermits", 0, 2, 1, () => hermits, v => { hermits = v; reset(); draw(); }), next = button("place the next van", () => { V.push(place(V, r)); draw(); });
      bar.append(next, button("start again", () => { seed++; reset(); draw(); })); const [svg, say] = board(el, 262, bar, box(row)); reset();
      function draw() {
        set(rule); s1(); next.disabled = V.length >= 6; svg.replaceChildren(); land(svg); const d = X.map(p => near(p, V)[1]), sum = d.reduce((a, b) => a + b, 0), top = Math.max(...d);
        X.forEach((p, i) => { const share = rule === "any visitor" ? 1 / X.length : rule === "the farthest" ? +(d[i] === top) : d[i] / sum, [x, y] = px(p); if (V.length < 6) svg.append(make("circle", { cx: x, cy: y, r: Math.min(30, Math.sqrt(share) * 90), fill: C.luck, "fill-opacity": .28 })); }); dots(svg, X, 2.2); V.forEach((c, j) => svg.append(van(c, j + 1)));
        const t = trial(), good = t.filter(v => v < 1.05).length / t.length, bins = Array(10).fill(0); t.forEach(v => bins[Math.min(9, Math.floor((v - 1) * 5 + .001))]++); const big = Math.max(...bins);
        svg.append(words(446, 16, "150 tries, each run to the end", { class: "big" })); bins.forEach((b, i) => { const H = 150 * b / big; svg.append(make("rect", { x: 446 + i * 28, y: 200 - H, width: 24, height: Math.max(b ? 2 : 0, H), rx: 3, fill: i ? C.bad : C.good, "fill-opacity": .8 })); if (b) svg.append(words(458 + i * 28, 195 - H, b, mid)); });
        svg.append(make("line", { x1: 446, x2: 726, y1: 200, y2: 200, class: "axis" })); [["1", 0], ["2", 5], ["3+", 9]].forEach(([a, i]) => svg.append(words(i === 9 ? 710 : 446 + i * 28 + 4, 216, a, mid))); svg.append(words(446, 236, "final cost ÷ best known cost"));
        say.textContent = `${pct(good)} of the tries end near the best cost, and the average is ${mean(t).toFixed(2)} times the best. ` + (rule === "any visitor" ? "Every visitor has the same chance, so some villages get two vans and others none." : rule === "the farthest" ? hermits ? "Hermits are the farthest of all, so they take vans that villages need." : "Without hermits, this simple rule is even a little better than the lottery." : "The purple circles show the chances: far-away visitors count more, and a whole village counts more than one hermit.");
      }
      draw();
    };

    // 3a. Several workers count the same town
    views.crew = ({ el }) => {
      const X = small(4), start = [[25, 14], [20, 38], [40, 36], [66, 26], [80, 20], [78, 47]], who = X.map(p => near(p, start)[0]), right = centres(X, who, start), names = ["sums and counts", "only averages"]; let W = 4, how = names[0], look = 2;
      const [bar, set] = pick(names, v => { how = v; draw(); }), [row, s1] = knob("workers", 1, 8, 1, () => W, v => { W = v; draw(); }), [svg, say] = board(el, 268, bar, box(row));
      function draw() {
        set(how); s1(); svg.replaceChildren(); land(svg); const part = p => Math.min(W - 1, Math.floor(p[0] / 100 * W));
        for (let w = 0; w < W; w++) { const x = 8 + w * 400 / W; if (w) svg.append(make("line", { x1: x, x2: x, y1: 4, y2: 252, stroke: C.luck, "stroke-dasharray": "5 4" })); svg.append(words(x + 200 / W, 18, W > 5 ? w + 1 : `worker ${w + 1}`, mid)); }
        spokes(svg, X, start, who, .25); dots(svg, X); const rep = start.map(() => Array.from({ length: W }, () => [0, 0, 0])); X.forEach((p, i) => { const s = rep[who[i]][part(p)]; s[0] += p[0]; s[1] += p[1]; s[2]++; });
        const V = rep.map((r, j) => { const f = r.filter(s => s[2]); if (how === names[1]) return [0, 1].map(v => mean(f.map(s => s[v] / s[2]))); const n = f.reduce((a, s) => a + s[2], 0); return [0, 1].map(v => f.reduce((a, s) => a + s[v], 0) / n); });
        right.forEach(c => svg.append(ring(c))); V.forEach((c, j) => { const g = van(c, j + 1, j === look ? C.van : "#c9813d"); g.setAttribute("aria-label", `show van ${j + 1}`); press(g, () => { look = j; draw(); }); svg.append(g); });
        svg.append(words(440, 16, `reports about van ${look + 1} (click a van)`, { class: "big" })); let y = 38; rep[look].forEach((s, w) => { if (!s[2]) return; svg.append(words(440, y, `worker ${w + 1}: ` + (how === names[0] ? `sum ${s[0].toFixed(0)}, count ${s[2]}` : `average ${(s[0] / s[2]).toFixed(1)}`))); y += 18; });
        svg.append(words(440, y + 4, `together: ${V[look][0].toFixed(1)} · right: ${right[look][0].toFixed(1)}`, { class: "big" })); const one = X.length * 6, busy = Math.max(...Array.from({ length: W }, (_, w) => X.filter(p => part(p) === w).length)) * 6;
        svg.append(words(440, 190, "distances, one worker at a time", { class: "big" })); bars(svg, 440, 196, 190, [[`the busiest of ${many(W, "worker")}`, busy, C.luck, `${busy} of ${one}`]], one); svg.append(words(440, 252, "numbers are positions from west to east"));
        const off = Math.max(...V.map((c, j) => Math.sqrt(gap(c, right[j])))); say.textContent = off < 1e-9 ? "Every van lands exactly in its green ring, the same place that one worker would find." : `The vans miss their rings by up to ${off.toFixed(1)}. A worker who saw 2 visitors counts as much as one who saw 20.`;
      }
      draw();
    };

    // 3b. k-means||: many candidates per round
    views.rounds = ({ el }) => {
      const X = small(4, 2), [, low] = best(X, 6), memo = []; let R = 3, seed = 3, stage = "candidates", big = 1000;
      const run = (R, r) => { const L = oversample(X, r, R, 12), P = L.flat(), w = weigh(X, P); return [L, P, w, plus(P, 6, r, w)]; };
      const typical = R => { if (memo[R]) return memo[R]; const q = dice(17); return memo[R] = mean(Array.from({ length: 80 }, () => { const [, , , V] = run(R, q); return cost(X, lloyd(X, V, 15)) / low; })); };
      const [bar, set] = pick(["candidates", "weights", "six vans"], v => { stage = v; draw(); }), [row, s1] = knob("rounds", 0, 5, 1, () => R, v => { R = v; draw(); }), [r2, s2] = knob("vans in a real job", 6, 2000, 1, () => big, v => { big = v; draw(); }); bar.append(button("draw again", () => { seed++; draw(); })); const [svg, say] = board(el, 262, bar, box(row, r2));
      function draw() {
        set(stage); s1(); s2(); svg.replaceChildren(); land(svg); dots(svg, X, 2.2); const [L, P, w, V] = run(R, dice(seed * 733)); const tone = ["#5b21b6", "#7c3aed", "#8b5cf6", "#a78bfa", "#b9a3fb", "#c9b8fc"];
        if (stage === "candidates") L.forEach((l, t) => l.forEach(p => { const [x, y] = px(p); svg.append(make("circle", { cx: x, cy: y, r: 8, fill: tone[t], stroke: "#fff" }), words(x, y + 4, t, { ...mid, style: `fill:${t > 2 ? "#111" : "#fff"}` })); }));
        else P.forEach((p, i) => { const [x, y] = px(p); svg.append(make("circle", { cx: x, cy: y, r: 2 + 3 * Math.sqrt(w[i]), fill: C.luck, "fill-opacity": .45, stroke: "#fff" })); }); if (stage === "six vans") V.forEach((c, j) => svg.append(van(c, j + 1)));
        svg.append(words(446, 16, "average final cost ÷ best known", { class: "big" })); for (let t = 0; t <= 5; t++) { const v = typical(t), H = Math.min(100, (v - 1) * 60) + 3; svg.append(make("rect", { x: 450 + t * 46, y: 140 - H, width: 34, height: H, rx: 3, fill: C.good, "fill-opacity": t === R ? .9 : .35 }), words(467 + t * 46, 134 - H, v.toFixed(2), mid), words(467 + t * 46, 155, t, mid)); } svg.append(words(446, 173, "rounds"));
        bars(svg, 446, 182, 190, [["k-means++: one pass per van", big, C.van, big], [`k-means||: one per round, two more`, R + 2, C.luck, R + 2]], big);
        say.textContent = stage === "candidates" ? `Round 0 picks one visitor. ${R ? `Each later round picks about 12 at once, by lottery: ${P.length} candidates in all.` : "Without further rounds there is only one candidate."}` : stage === "weights" ? "Each candidate now stands for the visitors nearest to it. Bigger circles stand for more visitors." : P.length < 6 ? "One candidate can't give six different vans. The two steps can't separate vans that stand on the same spot." : "k-means++ picks the vans among the weighted candidates. That list is short, so one worker can do it.";
      }
      draw();
    };

    // 4. Old news fades, or it doesn't
    views.fade = ({ el }) => {
      let how = "running mean", a = .3, turn = 6; const N = 24, r0 = dice(8), noise = Array.from({ length: N }, () => bell(r0) * 5); const names = ["running mean", "fading mean"];
      const [bar, set] = pick(names, v => { how = v; draw(); }), [r1, s1, i1] = knob("step α", .05, 1, .05, () => a, v => { a = v; draw(); }, v => v.toFixed(2)), [r2, s2] = knob("batches with old news", 1, 16, 1, () => turn, v => { turn = v; draw(); }), [svg, say] = board(el, 250, bar, box(r2, r1));
      function draw() {
        set(how); s1(); s2(); i1.disabled = how === names[0]; svg.replaceChildren(); const m = noise.map((e, i) => (i < turn ? 20 : 70) + e), X = i => 40 + i * 16.5, Y = v => 218 - v * 2.2; let S = 0, W = 0; const at = m.map(v => { const k = how === names[0] ? 1 : 1 - a, g = how === names[0] ? 1 : a; S = k * S + g * v; W = k * W + g; return S / W; });
        svg.append(words(0, 16, "place of one van after each batch", { class: "big" }), make("line", { x1: 34, x2: 430, y1: 222, y2: 222, class: "axis" }), words(34, 240, "batches"), line([[X(0), Y(20)], [X(turn - .5), Y(20)], [X(turn - .5), Y(70)], [X(N - 1), Y(70)]], C.good, 2, { "stroke-dasharray": "5 4" }), words(X(N - 1), Y(70) - 14, "where it should be", { "text-anchor": "end" }));
        m.forEach((v, i) => svg.append(make("circle", { cx: X(i), cy: Y(v), r: 4, fill: C.ask, "fill-opacity": .7 }))); svg.append(line(at.map((v, i) => [X(i), Y(v)]), C.van, 3.5));
        const w = m.map((_, i) => how === names[0] ? 1 / N : a * (1 - a) ** (N - 1 - i) / (1 - (1 - a) ** N)), top = Math.max(...w); svg.append(words(470, 16, "weight of each batch", { class: "big" })); w.forEach((v, i) => { const H = 150 * v / Math.max(top, .1); svg.append(make("rect", { x: 470 + i * 11, y: 222 - H, width: 9, height: Math.max(.5, H), fill: i < turn ? C.bad : C.van, "fill-opacity": .85 })); }); svg.append(make("line", { x1: 470, x2: 734, y1: 222, y2: 222, class: "axis" }), words(470, 240, "red: old news"));
        const old = w.slice(0, turn).reduce((x, y) => x + y, 0), wob = how !== names[0] && a > .6; say.textContent = `Old news still counts ${old < .005 ? "less than 1%" : pct(old)}, and the van is ${Math.abs(at.at(-1) - 70).toFixed(0)} away from its place. ` + (how === names[0] ? "All batches count the same, however wrong the first ones were." : wob ? "But with such big steps it jumps after every noisy batch." : a < .12 ? "Such small steps forget slowly too." : "Each batch makes all earlier ones count a bit less.");
      }
      draw();
    };

    // 5a. Take a van away here, split a village there
    views.swap = ({ el }) => {
      const X = small(4), base = lloyd(X, [[12, 12], [20, 18], [20, 45], [52, 30], [80, 13], [84, 47]], 30); let V, i = 0, j = 3, done = false;
      const bar = h("div", "bar"), names = ["van to take away", "group to split"]; let sel = names[0]; const [b2, set] = pick(names, v => { sel = v; draw(); }), go = button("move it", () => { done = true; draw(); }), undo = button("undo", () => { done = false; draw(); }); bar.append(...b2.childNodes, go, undo); const [svg, say] = board(el, 262, bar); V = base;
      const halves = j => { const G = X.filter(p => near(p, V)[0] === j), c = V[j]; let u = [1, 0]; for (let t = 0; t < 60; t++) { const s = [0, 0]; G.forEach(p => { const y = [p[0] - c[0], p[1] - c[1]], z = y[0] * u[0] + y[1] * u[1]; s[0] += z * y[0]; s[1] += z * y[1]; }); const L = Math.hypot(...s) || 1; u = [s[0] / L, s[1] / L]; } const A = G.filter(p => (p[0] - c[0]) * u[0] + (p[1] - c[1]) * u[1] > 0), B = G.filter(p => !A.includes(p)), m = q => [mean(q.map(p => p[0])), mean(q.map(p => p[1]))], a = m(A), b = m(B); return [a, b, A.length * B.length / G.length * gap(a, b) / X.length, u]; };
      function draw() {
        set(sel); svg.replaceChildren(); land(svg); const loss = X.reduce((s, p) => { const [q, d1, d2] = near(p, V); return q === i ? s + d2 - d1 : s; }, 0) / X.length, [a, b, gain, u] = halves(j), W = V.map((c, q) => done ? q === i ? a : q === j ? b : c : c), who = X.map(p => near(p, W)[0]), before = cost(X, V), at = cost(X, W), now = done ? cost(X, lloyd(X, W, 20)) : before; go.disabled = done || i === j; undo.disabled = !done;
        spokes(svg, X, W, who); dots(svg, X); if (!done) { const [x, y] = px(V[j]); svg.append(make("line", { x1: x - u[0] * 60, y1: y - u[1] * 60, x2: x + u[0] * 60, y2: y + u[1] * 60, stroke: C.good, "stroke-width": 3 })); if (i !== j) [a, b].forEach(q => svg.append(ring(q, 7))); }
        W.forEach((c, q) => { const g = van(c, q + 1, !done && q === i ? C.bad : C.van); g.setAttribute("aria-label", `van ${q + 1}`); if (!done) press(g, () => { if (sel === names[0]) i = q; else j = q; draw(); }); svg.append(g); });
        const top = Math.max(loss, gain, 1); svg.append(words(446, 16, "is the move worth it?", { class: "big" })); bars(svg, 446, 28, 200, [[`lost: van ${i + 1}'s visitors walk to their second choice`, loss, C.bad, loss.toFixed(1)], [`won: splitting group ${j + 1}`, gain, C.good, gain.toFixed(1)]], top); svg.append(words(446, 134, "cost", { class: "big" })); bars(svg, 446, 142, 200, [["before the move", before, C.van, before.toFixed(1), !done], ...(done ? [["right after it", at, at < before ? C.good : C.bad, at.toFixed(1)]] : [])], Math.max(before, at));
        say.textContent = i === j ? "Choose two different vans." : done ? (at < before ? "The cost fell, as promised." : "The cost rose, as the two bars warned.") + ` After more ordinary steps it is ${now.toFixed(1)}.` : gain > loss ? "Worth it: splitting wins more than the removal loses." : "Not worth it: the removal loses more than splitting wins.";
      }
      draw();
    };

    // A city: many villages of different sizes
    const city = (n, v, seed) => { const r = dice(seed), at = Array.from({ length: v }, () => [6 + r() * 88, 6 + r() * 48, .4 + r() * 1.6]); return Array.from({ length: n }, () => { const q = at[Math.floor(r() * r() * v)]; return [clamp(q[0] + bell(r) * 1.4 * q[2], 1, 99), clamp(q[1] + bell(r) * 1.4 * q[2], 1, 59)]; }); };
    const curve = (X, C, rounds) => { const out = [[0, cost(X, C)]]; for (let t = 1; t <= rounds; t++) { C = lloyd(X, C, 1); out.push([t, cost(X, C)]); } return [C, out]; };

    // 5b. The parts of e-means, averaged over several starts
    views.parts = ({ el }) => {
      const X = city(3000, 45, 11), k = 45, runs = 6, on = { "shrinking steps": true, "move idle vans": true, "finish with plain means": true }; let T = 4, seed = 2, view = "e-means", wait; const memo = {};
      const old = seed => memo[seed] ??= Array.from({ length: runs }, (_, q) => { const S = sample(X, k, dice(seed * 101 + q * 17)), [L, c] = curve(X, S, 25); return [S, L, c]; });
      const soon = () => { keys.forEach(([n, b]) => b.setAttribute("aria-pressed", on[n])); s1(); clearTimeout(wait); say.textContent = "Calculating …"; wait = setTimeout(draw, 60); };
      const bar = h("div", "bar"), keys = Object.keys(on).map(n => { const b = button(n, () => { on[n] = !on[n]; soon(); }); bar.append(b); return [n, b]; }); bar.append(button("new starts", () => { seed++; soon(); })); const [b2, set] = pick(["e-means", "plain k-means"], v => { view = v; draw(); }), [row, s1] = knob("passes", 1, 8, 1, () => T, v => { T = v; soon(); }), [svg, say] = board(el, 262, bar, b2, box(row));
      function draw() {
        keys.forEach(([n, b]) => b.setAttribute("aria-pressed", on[n])); set(view); s1(); svg.replaceChildren(); land(svg); const [B, a] = rule(X.length, k, T), all = old(seed), moves = []; const mix = L => L[0].map((p, i) => [p[0], mean(L.map(c => c[i][1]))]);
        const made = all.map(([S], q) => { const E = [[0, cost(X, S)]]; let moved = 0, c = 0; const total = Math.floor(X.length / B) * T, keep = Math.ceil(total / 6), V = batches(X, S, dice(seed * 7 + q), { epochs: T, B, step: a, shrink: on["shrinking steps"], rescue: on["move idle vans"], finish: on["finish with plain means"], watch: (t, W, m) => { moved = m; if (++c <= total && c % keep === 0 && c < total) E.push([t, cost(X, W)]); } }); E.push([T, cost(X, V)]); moves.push(moved); return [V, E]; });
        const E = mix(made.map(q => q[1])), slow = mix(all.map(q => q[2])), end = E.at(-1)[1], ref = slow.at(-1)[1], run = mean(all.map(([S], q) => cost(X, batches(X, S, dice(seed * 7 + q), { epochs: T, B, never: true, finish: false }))));
        dots(svg, X.filter((_, i) => i % 2 === 0), 1.3); (view === "e-means" ? made[0][0] : all[0][1]).forEach(q => svg.append(van(q, undefined, C.van, 4.5)));
        const y0 = 212, top = 1.8 * ref, low = .4 * ref, x = t => 462 + t * 10.2, y = v => clamp(y0 - 176 * (v - low) / (top - low), 30, y0); svg.append(words(446, 16, `cost per pass, mean of ${runs} starts`, { class: "big" }), make("line", { x1: 462, x2: 722, y1: y0, y2: y0, class: "axis" }), make("line", { x1: 462, x2: 722, y1: y(ref), y2: y(ref), stroke: C.grey, "stroke-dasharray": "3 4" })); [0, 5, 10, 15, 20, 25].forEach(t => svg.append(words(x(t), y0 + 16, t, mid)));
        svg.append(line(slow.map(([t, v]) => [x(t), y(v)]), C.grey, 2.5), line(E.map(([t, v]) => [x(t), y(v)]), C.good, 3), make("circle", { cx: x(T), cy: y(run), r: 5, fill: C.bad }), words(x(25), y(ref) - 7, "plain k-means", { "text-anchor": "end" }), words(446, 246, "green: e-means · red dot: running mean")); const share = 1 - end / ref;
        say.textContent = (Math.abs(share) < .015 ? `After ${many(T, "pass", "passes")}, e-means costs as much as plain k-means after 25. ` : `After ${many(T, "pass", "passes")}, e-means costs ${pct(Math.abs(share))} ${share > 0 ? "less" : "more"} than plain k-means after 25. `) + (on["move idle vans"] ? `It moved ${mean(moves).toFixed(0)} vans per run.` : "Nobody moves the idle vans.");
      }
      draw();
    };

    // 6. Six recipes for one job
    views.finale = ({ el }) => {
      let k = 40, per = 60, villages = 45, seed = 1; const [r1, s1] = knob("vans", 4, 60, 1, () => k, v => { k = v; soon(); }), [r2, s2] = knob("visitors per van", 5, 80, 5, () => per, v => { per = v; soon(); }), [r3, s3] = knob("villages", 4, 60, 1, () => villages, v => { villages = v; soon(); }), bar = h("div", "bar"); bar.append(button("another city", () => { seed++; soon(); })); const [svg, say] = board(el, 300, bar, box(r1, r2, r3)); let wait;
      const soon = () => { [s1, s2, s3].forEach(f => f()); clearTimeout(wait); say.textContent = "Calculating …"; wait = setTimeout(draw, 150); };
      function draw() {
        s1(); s2(); s3(); svg.replaceChildren(); const n = k * per, X = city(n, villages, seed * 13 + 5), runs = 3, res = {}, add = (q, p, v) => { (res[q] ??= [p, []])[1].push(v); };
        for (let t = 0; t < runs; t++) { const r = dice(seed * 97 + t * 31), S = sample(X, k, r); add("random start", 25, cost(X, lloyd(X, S, 25))); add("k-means++", k + 25, cost(X, lloyd(X, plus(X, k, r), 25))); const P = oversample(X, r, 5, 2 * k).flat(); add("k-means||", 32, cost(X, lloyd(X, plus(P, k, r, weigh(X, P)), 25))); const [B3, a3] = rule(n, k, 4), [B9, a9] = rule(n, k, 10); add("running mean", 4, cost(X, batches(X, S, r, { epochs: 4, B: B3, never: true, finish: false }))); add("e-means, 4 passes", 4, cost(X, batches(X, S, r, { epochs: 4, B: B3, step: a3 }))); add("e-means, 10 passes", 10, cost(X, batches(X, S, r, { epochs: 10, B: B9, step: a9 }))); }
        const all = Object.entries(res).map(([q, [p, v]]) => [q, p, mean(v)]).sort((a, b) => a[2] - b[2]), low = all[0][2], top = Math.max(...all.map(q => q[2])) / low, col = { "random start": C.grey, "k-means++": C.van, "k-means||": C.luck, "running mean": C.bad }; svg.append(words(0, 16, "cost, compared with the winner", { class: "big" }), words(470, 16, "passes over all visitors", { class: "big" }));
        all.forEach(([q, p, v], i) => { const y = 32 + i * 42, f = col[q] ?? C.good; svg.append(words(0, y + 17, q), make("rect", { x: 140, y, width: 230 * (v / low) / top, height: 24, rx: 4, fill: f, "fill-opacity": .85 }), words(146 + 230 * (v / low) / top, y + 17, (v / low).toFixed(2)), make("rect", { x: 470, y, width: 210 * p / 85, height: 24, rx: 4, fill: f, "fill-opacity": .5 }), words(476 + 210 * p / 85, y + 17, p)); }); const w = all[0][0];
        say.textContent = `${n} visitors, ${k} vans. ` + (w.startsWith("e-means") ? `The winner is ${w}. Can you find a city where an older method wins?` : `Here ${w} wins on cost${res[w][0] > 10 ? `, but reads the city ${res[w][0]} times` : ""}.`) + (Math.floor(n / rule(n, k, 4)[0]) * 4 < 5 ? " The city is so small that e-means never gets to its first check for idle vans in 4 passes." : "");
      }
      draw();
    };

    // 7. The same methods on real text vectors, measured beforehand
    views.real = ({ el, fixed: D }) => {
      let all = true; const names = ["count the seeding too", "only the passes after it"], [bar, set] = pick(names, v => { all = v === names[0]; draw(); }), [svg, say] = board(el, 270, bar);
      function draw() {
        set(all ? names[0] : names[1]); svg.replaceChildren(); const X = t => all ? 60 + 560 * Math.log10(t) / Math.log10(1100) : 60 + 560 * t / 26, lo = D.lo, hi = D.hi, Y = v => 220 - 190 * (clamp(v, lo, hi) - lo) / (hi - lo);
        svg.append(words(0, 16, "cost per text", { class: "big" }), make("line", { x1: 60, x2: 640, y1: 222, y2: 222, class: "axis" }), words(640, 256, "passes over the 95,000 texts", { "text-anchor": "end" })); (all ? [1, 3, 10, 30, 100, 300, 1000] : [1, 5, 10, 15, 20, 25]).forEach(t => svg.append(words(X(t), 238, t, mid))); [lo, (lo + hi) / 2, hi].forEach(v => svg.append(words(52, Y(v) + 4, v.toFixed(3), { "text-anchor": "end" }), make("line", { x1: 60, x2: 640, y1: Y(v), y2: Y(v), stroke: C.grey, "stroke-opacity": .2 })));
        [["random", "random start", C.grey], ["plus", "k-means++", C.van], ["parallel", "k-means||", C.luck], ["emeans", "e-means", C.good]].forEach(([q, name, f]) => { const P = D[q].map(([t, v]) => [t - (all ? 0 : { plus: 1024, parallel: 7 }[q] ?? 0), v]).filter(([t]) => t >= 1); svg.append(line(P.map(([t, v]) => [X(t), Y(v)]), f, q === "emeans" ? 3.5 : 2.5)); if (q === "emeans") P.forEach(([t, v]) => svg.append(make("circle", { cx: X(t), cy: Y(v), r: 4, fill: f }))); });
        [["grey: random start", C.grey], ["orange: k-means++", C.van], ["purple: k-means||", C.luck], ["green: e-means", C.good]].forEach(([t, f], i) => svg.append(make("rect", { x: 130 + i * 150, y: 8, width: 10, height: 10, fill: f }), words(145 + i * 150, 17, t)));
        say.textContent = D.say;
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
    mode = traitlets.Unicode("steps").tag(sync=True)
    fixed = traitlets.Dict().tag(sync=True)


@app.function(hide_code=True)
def lab(mode, fixed=None):
    return mo.ui.anywidget(Lab(mode=mode, fixed=fixed or {}))


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def judge(source):
    """Run the reader's merge function on a few reports."""
    try:
        scope = {}
        exec(source, scope)  # noqa: S102
        merge = scope["merge"]

        def close(reports, want):
            got = merge([dict(r) for r in reports], old=7.0)
            return got is not None and abs(got - want) < 1e-9

        tests = {
            "Two workers with equally many visitors": close(
                [{"total": 20, "count": 2}, {"total": 40, "count": 2}], 15
            ),
            "One worker saw 1 visitor, the other 9": close(
                [{"total": 50, "count": 1}, {"total": 90, "count": 9}], 14
            ),
            "One worker saw nobody": close(
                [{"total": 0, "count": 0}, {"total": 30, "count": 3}], 10
            ),
            "Nobody saw a visitor: the van stays at its old place": close(
                [{"total": 0, "count": 0}], 7
            ),
            "Eight workers": close([{"total": i * i, "count": i} for i in range(1, 9)], 204 / 36),
        }
    except Exception as problem:  # noqa: BLE001
        return f"✗ `{type(problem).__name__}: {problem}`"
    rows = "\n".join(f"- {'✓' if ok else '✗'} {name}" for name, ok in tests.items())
    if all(tests.values()):
        return (
            rows
            + "\n\n**All right.** This small function is all that parallel workers need to agree on."
        )
    return (
        rows
        + "\n\n**Not yet.** Hint: add all totals, add all counts, and divide once. What if the count is 0?"
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # k-means and its successors: k-means++, k-means|| and e-means

    An ice cream company wants to park its vans so that visitors walk as little as possible. You place the vans yourself, get the classic method stuck, and see how each newer one removes a weakness of the one before.
    """)
    return


@app.cell(hide_code=True)
def _():
    _a = mo.mermaid("""
    graph LR
        A["1. k-means<br/>two steps downhill"] -->|"a bad start<br/>traps it"| B["2. k-means++<br/>a fair lottery"]
        B -->|"but it places<br/>one van at a time"| C["3. Many workers<br/>and k-means||"]
    """)
    _b = mo.mermaid("""
    graph LR
        C["3. Many workers<br/>and k-means||"] -->|"every step still<br/>reads everyone"| D["4. Mini-batches<br/>move sooner"]
        D -->|"old news and<br/>idle vans remain"| E["5. e-means<br/>forgets and rescues"]
    """)
    mo.vstack([_a, _b])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: averages of places": mo.md(r"""
    A place on a map is a pair of numbers, such as $(3, 5)$. The **mean** of several places averages each number: the middle of $(1, 2)$ and $(3, 6)$ is $(2, 4)$.

    Real data often has hundreds of numbers per point, for example a text turned into 512 numbers. The rules stay the same.
    """),
            "Optional refresher: squared distance": mo.md(r"""
    For $a = (a_1, a_2)$ and $b = (b_1, b_2)$, Pythagoras gives $|a - b|^2 = (a_1 - b_1)^2 + (a_2 - b_2)^2$.

    This lesson uses the **square** of the walk. A walk twice as long then costs four times as much, so a few very long walks hurt more than many short ones.
    """),
            "Optional refresher: a lottery with unequal chances": mo.md(r"""
    Give each person some tickets and draw one ticket. Someone with 3 of 12 tickets wins with chance $3/12 = 25\%$.

    The **average result** weighs each outcome by its chance: with 25% for 8 euros and 75% for 0, it is $0.25 \cdot 8 = 2$ euros.
    """),
            "Optional refresher: the sum sign": mo.md(r"""
    $\sum_x |x - c|^2$ means: take every visitor $x$, work out the squared distance to $c$, and add them all up.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Two steps, always downhill

    Blue dots are visitors, orange squares are vans. The **cost** is the average squared walk to the nearest van.
    **Press the first button again and again**: the vans and the visitors take turns. Then drag a van to free the company from its bad result.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("steps")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    This is all of [k-means](https://doi.org/10.1109/TIT.1982.1056489), also called Lloyd's algorithm: *join the nearest, move to the middle, repeat*. Here $k$ is the number of vans, and a van with its visitors is a **cluster**.

    Why can the cost never rise?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: each step lowers the cost or changes nothing**"),
            proof(
                [
                    (
                        r"\text{join: }\ |x-c_{\text{new}}|^2\le|x-c_{\text{old}}|^2",
                        "A visitor changes vans only if the new one is nearer. So no walk gets longer.",
                    ),
                    (
                        r"\sum_x|x-z|^2=\sum_x|(x-c)+(c-z)|^2",
                        "Now one van: c is the middle of its m visitors, z any other place.",
                    ),
                    (
                        r"=\sum_x|x-c|^2+2(c-z)\cdot D+m|c-z|^2",
                        "Multiply out the square. D stands for the sum of all differences x − c.",
                    ),
                    (
                        r"D=\sum_x(x-c)=0",
                        "The middle is where all differences cancel. So the term with the 2 vanishes.",
                    ),
                    (
                        r"\sum_x|x-z|^2=\sum_x|x-c|^2+m|c-z|^2",
                        "Every place z costs more than the middle c, by m times its squared distance.",
                    ),
                    (
                        r"\text{cost}_0\ge\text{cost}_1\ge\text{cost}_2\ge\dots",
                        "Both steps only go down. There are finitely many ways to share visitors, so it must stop.",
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
    It stops, but only where *these two steps* find nothing better. Two vans that share a village can't see that another village has none.

    ## 2. k-means++: a fair lottery for the start

    Section 1 got stuck because of where it began. So choose the start with care: place one van after another, and look at who still has a long walk.
    **Compare the three rules, then change the number of hermits**, who live far from everyone.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("seeds")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    [k-means++](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf) (2007) uses the lottery: a visitor's chance is proportional to the **squared distance** to the nearest van so far. After that, ordinary k-means runs as before.

    Why place a van *at a random visitor*, not in the middle of a village? Because it is surprisingly good already:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a random visitor is only twice as bad as the middle**"),
            proof(
                [
                    (
                        r"\sum_x|x-z|^2=\sum_x|x-c|^2+m|c-z|^2",
                        "The rule from section 1, for one village with m visitors and middle c. The van stands at visitor z.",
                    ),
                    (
                        r"\text{average over }z:\ \ m\cdot\frac1m\sum_z|c-z|^2",
                        "Each of the m visitors is z equally often. Average the last term.",
                    ),
                    (r"=\sum_z|z-c|^2", "That is the best cost of the village once more."),
                    (
                        r"\text{average cost}=2\cdot\text{best cost}",
                        "So a random start inside the right village costs twice the best, on average.",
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
    The paper goes further. With the squared-distance lottery, a village that gets a van costs at most 8 times its best on average, and the whole start costs at most $8(\ln k + 2)$ times the best possible. A uniform random start has no such limit.

    | | Random start | k-means++ |
    | :--- | :--- | :--- |
    | What it looks at | nothing | the walks that are still long |
    | Guarantee | none | average cost at most $8(\ln k + 2)$ times the best |
    | Price | no reading | reads all visitors once **per van** |

    Common libraries draw several candidates each time and keep the best one ("greedy" k-means++), which usually helps more.

    ## 3. Many hands: parallel k-means and k-means||

    k-means++ needs one pass over the data for each van. With a million vans, that is hopeless. Can several workers share the job?

    ### The two steps are easy to share

    Each worker joins its own visitors to the vans and hands in a short report. **Switch what the reports contain.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("crew")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: sums and counts lose nothing**"),
            proof(
                [
                    (
                        r"S=S_1+S_2+\dots\qquad N=N_1+N_2+\dots",
                        "Each visitor is in exactly one worker's part, so the sums and counts simply add up.",
                    ),
                    (
                        r"c=\frac{S}{N}=\frac{S_1+S_2+\dots}{N_1+N_2+\dots}",
                        "The same van position as with a single worker, whatever the split.",
                    ),
                    (
                        r"\frac{S_1}{N_1},\ \frac{S_2}{N_2}\ \text{weigh}\ N_1,\ N_2",
                        "Averages forget their counts. Averaging them is right only if all counts are equal.",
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
    So parallel k-means gives the *same* answer, just sooner. Other tricks also speed up a pass without changing the result:

    | Trick | Why it works |
    | :--- | :--- |
    | [Skip distances](https://cdn.aaai.org/ICML/2003/ICML03-022.pdf) (Elkan, 2003) | if another van is at least twice as far from your van as you are, it can't be nearer to you |
    | [Flash k-means](https://arxiv.org/abs/2603.09229) (2026) | on graphics cards, moving numbers is the slow part; keep only the nearest van so far, not the whole table of distances |

    ### The start is harder to share

    In k-means++, each draw must wait for the one before. [k-means||](https://arxiv.org/abs/1203.6402) (2012, read "k-means parallel") draws *many at once*, for only a few rounds.
    **Click through the three stages, then try fewer rounds.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("rounds")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Why may it draw so carelessly? Drawing too many does no harm, because the candidates are weighed and thinned out afterwards. A village missed in one round still has long walks, so it holds most of the tickets in the next.

    The authors prove that the result is as good as that of k-means++, up to a constant factor. In their tests, five rounds were enough.

    ## 4. Mini-batches: move before you have seen everyone

    Even with many workers, one move of the vans needs a full pass over all visitors. After the first few thousand visitors, though, you already know roughly where the vans should go.

    **Mini-batch** k-means moves the vans after every small group. The [classic version](https://doi.org/10.1145/1772690.1772862) puts each van at the mean of *all visitors it ever had*. But at first the vans stood in the wrong places, so those first visitors were the wrong ones. **Compare the two kinds of mean.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("fade")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a fading mean moves part of the way, and never too far**"),
            proof(
                [
                    (
                        r"N'=(1-\alpha)N+\alpha n,\quad S'=(1-\alpha)S+\alpha s",
                        "Keep a count N and a sum S for each van. A batch adds its own n and s, and shrinks the old ones.",
                    ),
                    (
                        r"c'=\frac{S'}{N'}=\frac{(1-\alpha)N\,c+\alpha n\,\bar x}{(1-\alpha)N+\alpha n}",
                        "The van stands at S/N. Put in S = N c, and s = n times the batch mean.",
                    ),
                    (
                        r"c'=(1-\rho)\,c+\rho\,\bar x,\quad \rho=\frac{\alpha n}{N'}",
                        "A share ρ between 0 and 1: the van lands between its old place and the batch mean.",
                    ),
                    (
                        r"\text{old batch counts}\ (1-\alpha)^t\to0",
                        "After t more batches, early mistakes have faded. In a running mean, they keep their full weight.",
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
    This fading mean is called an **exponential moving average** (EMA), and it is the "e" in e-means. The neural networks that learn a codebook, such as [VQ-VAE](https://arxiv.org/abs/1711.00937), have used it for years.

    ## 5. e-means: fade, calm down, and rescue idle vans

    [e-means](https://arxiv.org/abs/2611.09501) (Meta, November 2026) starts at random visitors and uses the fading mean. Then it repairs what is left:

    | Part | Problem | Repair |
    | :--- | :--- | :--- |
    | Shrinking steps | big steps are fast but shaky, small ones slow | start with a big step α, then make it 10 times smaller, along a smooth curve |
    | Move idle vans | a badly placed van never finds its way out | every 5 batches, move useless vans to where they help most |
    | Plain means at the end | the fading mean still wobbles a bit | in the last pass, put each van at the mean of its visitors |
    | Rules for the settings | who chooses α and the batch size? | formulas fitted on about 75,000 test runs |

    Here is a city of 3,000 visitors with 45 vans. **Switch the parts off one by one. Which one matters most?**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("parts")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Rescuing idle vans matters most by far. That agrees with the paper: without it, the cost rose by 3.5%, and without the other parts by 0.1 to 0.3%.

    But when is moving a van a good idea? **Choose a van to take away and a group to split.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("swap")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: when a move must lower the cost**"),
            proof(
                [
                    (
                        r"\text{lost}=\sum_{x\in A}(d_2(x)-d_1(x))",
                        "Remove van A. Each of its visitors goes to the second-nearest van: squared walk d₂ instead of d₁.",
                    ),
                    (
                        r"\sum_{x\in B}|x-c|^2-\sum_{B_1}|x-c_1|^2-\sum_{B_2}|x-c_2|^2",
                        "Split group B into two parts, with a van in the middle of each. This is what it saves.",
                    ),
                    (
                        r"\text{won}=m_1|c-c_1|^2+m_2|c-c_2|^2",
                        "The rule from section 1, used for both parts.",
                    ),
                    (
                        r"\text{new cost}\le\text{old cost}+\text{lost}-\text{won}",
                        "If B isn't the second choice of A's visitors, the two changes don't touch. Better vans may lower it further.",
                    ),
                    (
                        r"\text{won}>\text{lost}\ \Rightarrow\ \text{the cost falls}",
                        "So this move is downhill, though the two steps of section 1 could never make it.",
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
    Working out both numbers exactly would take extra passes. e-means *estimates* them with fading sums from the batches: the loss from the two nearest distances it computes anyway, and the win from how stretched a group is along its longest direction.

    So why does it beat a careful start? k-means++ decides **once**, before the vans have moved. e-means keeps correcting **while** they settle.

    <small>The estimate of the win assumes bell-shaped groups, and this page simplifies the last pass a little: visitors of a van that was moved late look for the nearest van once more.</small>

    ### On real texts

    The same methods on 95,000 encyclopedia texts, each turned into 512 numbers, with 1,024 vans. **Switch the seeding passes on and off.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("real", REAL)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Averages of three runs; each green dot is a separate run with that many passes. Two things differ from the ice cream town:

    - **Careful seeding didn't help here.** Texts don't form clear villages, so there are few traps to avoid. The e-means paper also found that plain k-means++ helps little or not at all on its data.
    - **The gain is small but cheap.** After 5 passes, e-means costs 0.9% less than k-means after 25, and 1.0% less on 4,000 new texts. The paper reports similar gains, and reaches the cost of 25 ordinary passes 12 to 102 times faster on graphics cards.

    ## Putting it together

    Six recipes work on the same city, and each bar is the average of three runs. **Change the city. Then find one where e-means doesn't win.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("finale")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | Method | Weakness it removes | Why it works | What remains |
    | :--- | :--- | :--- | :--- |
    | **k-means** (1957) | | both steps only go downhill | gets stuck; many full passes |
    | **k-means++** (2007) | bad starts | long walks get more tickets | one pass per van |
    | **Parallel k-means** | slow passes | sums and counts add up exactly | just as many passes |
    | **k-means\|\|** (2012) | the slow start of k-means++ | draw too many, then thin out | many passes after the start |
    | **Mini-batches** (2010) | one move per pass | a sample already shows the way | often ends worse than k-means |
    | **e-means** (2026) | old news, idle vans | forgetting and rescuing | rules tuned for data with many numbers per point |

    **Which one to use?** For small data, k-means++ with a few restarts is simple and good. For millions of points and thousands of centres, e-means looks very strong, but it is new, and the numbers in the paper are the authors' own.

    <small>The formulas for batch size and step were made for data with many numbers per point. In a tiny city, e-means may finish before its first check for idle vans.</small>

    ## The code

    Everything from this page in one file that needs only NumPy.
    """)
    return


@app.cell(hide_code=True)
def _():
    def _part(start, end):
        return "```python\n" + KMEANS[KMEANS.index(start) : KMEANS.index(end)].strip() + "\n```"

    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "k-means": mo.md(_part("def nearest", "def seed_random")),
                    "k-means++": mo.md(_part("def seed_plus", "def seed_parallel")),
                    "k-means||": mo.md(_part("def seed_parallel", "def emeans")),
                    "e-means": mo.md(_part("def emeans", "if __name__")),
                }
            ),
            mo.download(
                KMEANS.encode(),
                filename="kmeans.py",
                label="Download kmeans.py",
                mimetype="text/x-python",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Your turn: merge the reports

    Three workers report the total and the count of one van's visitors. This function averages their averages, which section 3 showed to be wrong. **Repair it until all tests pass.** If nobody saw a visitor, the van stays at its `old` place.
    """)
    return


@app.cell(hide_code=True)
def _():
    exercise = mo.ui.code_editor(
        dedent("""
        def merge(reports, old):
            averages = [r["total"] / r["count"] for r in reports]
            return sum(averages) / len(averages)
        """).strip(),
        language="python",
        debounce=True,
    )
    return (exercise,)


@app.cell(hide_code=True)
def _(exercise):
    mo.vstack([exercise, mo.md(judge(exercise.value))])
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
    mo.ui.anywidget(
        MatchingWidget(
            question="What explains it?",
            left=[
                "The cost of k-means never rises",
                "k-means can end far from the best result",
                "Placing vans at the farthest visitor can go wrong",
                "Workers must report counts, not only averages",
                "k-means|| may draw too many candidates",
                "The running mean ends worse than the fading mean",
                "e-means can leave a trap that stops k-means",
            ],
            right=[
                "they are weighed and thinned out later",
                "its two steps never move a van across town",
                "it keeps its first mistakes at full weight",
                "hermits take vans that villages need",
                "it moves idle vans to groups worth splitting",
                "each step shortens walks or changes nothing",
                "an average forgets how many it stands for",
            ],
            correct_matches={0: 5, 1: 1, 2: 3, 3: 6, 4: 0, 5: 2, 6: 4},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "What this lesson leaves out": mo.md("""
    How to choose the number of vans, groups that aren't round, soft membership (Gaussian mixtures), and two variants from the e-means paper: one that searches its own centres with an index, and one that keeps all groups equally large.
    """),
            "Sources": mo.md("""
    - [Least squares quantization in PCM](https://doi.org/10.1109/TIT.1982.1056489), Lloyd, written in 1957 and published in 1982
    - [Using the triangle inequality to accelerate k-means](https://cdn.aaai.org/ICML/2003/ICML03-022.pdf), Elkan, 2003
    - [k-means++: the advantages of careful seeding](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf), Arthur and Vassilvitskii, 2007
    - [Web-scale k-means clustering](https://doi.org/10.1145/1772690.1772862), Sculley, 2010
    - [Scalable k-means++](https://arxiv.org/abs/1203.6402), Bahmani and others, 2012
    - [Neural discrete representation learning](https://arxiv.org/abs/1711.00937) (VQ-VAE), 2017
    - [Flash k-means](https://arxiv.org/abs/2603.09229), 2026
    - [e-means: outperforming k-means (in one-tenth the epochs)](https://arxiv.org/abs/2611.09501), Bessa and others, 2026: this lesson follows version 2
    - The real texts are [DBpedia entries with OpenAI embeddings](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-small-512-100K). The page contains only the measured costs.
    """),
        }
    )
    return


if __name__ == "__main__":
    app.run()
