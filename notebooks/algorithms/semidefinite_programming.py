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
# title = "Semidefinite programming: linear programming with curved walls"
# summary = "Split quarrelling friends into two teams by turning yes-or-no choices into arrows, see why the answer comes with a proof of how good it is, walk through the inside of the allowed region as real solvers do, and use the same tool to find lowest points, prove that a swing calms down, repair a broken table, bound a quantum game, skip the work that zeros make needless, put a floor under a whole landscape, find every lowest place when several tie, swap in other cones, and get exact answers for whole numbers."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Semidefinite programming")

with app.setup:
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour: blue = the table X and its arrows, orange = the goal or what the reader moves,
    # purple = prices and bounds, green = real teams, red = not allowed.

    SDP = '''"""A small semidefinite program solver, with four questions to try it on. Needs only NumPy."""

from itertools import product

import numpy as np


def solve_sdp(C, A, b, tol=1e-7, rounds=60):
    """Minimise <C, X> so that <A[i], X> = b[i] for every i and X is positive semidefinite.

    A primal-dual interior-point method. Returns X, the prices y, and the slack S = C - sum(y[i] A[i]).
    """
    C, A, b = np.asarray(C, float), np.asarray(A, float), np.asarray(b, float)
    n = len(C)
    scale = 10 * max(1.0, np.abs(C).max(), np.abs(b).max())
    X, S, y = scale * np.eye(n), scale * np.eye(n), np.zeros(len(b))  # deep inside
    for _ in range(rounds):
        miss = b - np.einsum("kij,ij->k", A, X)
        dual_miss = C - S - np.einsum("k,kij->ij", y, A)
        gap = np.sum(X * S)
        if max(gap, np.abs(miss).max(), np.abs(dual_miss).max()) < tol * scale:
            return X, y, S
        S_inv = np.linalg.inv(S)
        # First aim at the edge (aim = 0), then see how far that went, and aim again.
        M = np.einsum("kij,lij->kl", A, X @ A @ S_inv)

        def step(aim, extra=0.0):
            R = aim * S_inv - X - (X @ dual_miss + extra) @ S_inv
            dy = np.linalg.solve(M, miss - np.einsum("kij,ij->k", A, R))
            dS = dual_miss - np.einsum("k,kij->ij", dy, A)
            dX = R + X @ np.einsum("k,kij->ij", dy, A) @ S_inv
            return (dX + dX.T) / 2, dy, dS

        dX, dy, dS = step(0.0)
        ahead = np.sum((X + room(X, dX) * dX) * (S + room(S, dS) * dS))
        dX, dy, dS = step((ahead / gap) ** 3 * gap / n, dX @ dS)
        go, dual_go = room(X, dX), room(S, dS)
        X, y, S = X + go * dX, y + dual_go * dy, S + dual_go * dS
    raise RuntimeError("no answer: is the problem feasible, with room inside?")


def room(X, dX):
    """The longest step, up to 1, that keeps X + step * dX strictly inside."""
    L_inv = np.linalg.inv(np.linalg.cholesky(X))
    lowest = np.linalg.eigvalsh(L_inv @ dX @ L_inv.T)[0]
    return 1.0 if lowest >= 0 else min(1.0, -0.95 / lowest)


def split(W, lines=100, seed=0):
    """Two teams for the quarrels W[i][j]. Returns the teams, their score, and an upper bound."""
    W = np.asarray(W, float)
    n = len(W)
    goal = (np.diag(W.sum(1)) - W) / 4  # <goal, X> is the weight between the teams
    ones = [np.outer(e, e) for e in np.eye(n)]  # <ones[i], X> = X[i][i]
    X, y, _ = solve_sdp(-goal, ones, np.ones(n))
    values, vectors = np.linalg.eigh(X)
    arrows = vectors * np.sqrt(np.clip(values, 0, None))  # one row per friend
    normals = np.random.default_rng(seed).normal(size=(lines, n))
    teams = np.where(arrows @ normals.T >= 0, 1, -1).T
    scores = np.einsum("ki,ij,kj->k", teams, goal, teams)
    return teams[scores.argmax()], scores.max(), -y.sum()


def exact_split(W):
    """The best teams, their score, and how many boxes (cases) had to be solved to prove it."""
    W = np.asarray(W, float)
    goal = (np.diag(W.sum(1)) - W) / 4
    best, score, _ = split(W)
    whole = np.allclose(W, W.round())  # then every score is a whole number
    boxes, solved = [np.eye(len(W))], 0
    while boxes:
        P = boxes.pop()  # friends = P @ groups, with +1 for "same team" and -1 for "other team"
        G, solved = P.T @ goal @ P, solved + 1
        m = len(G)
        X, y, _ = solve_sdp(-G, [np.outer(e, e) for e in np.eye(m)], np.ones(m))
        teams = P @ np.where(X[0] >= 0, 1, -1)  # a quick guess: follow the first group
        if teams @ goal @ teams > score + 1e-9:
            best, score = teams.astype(int), teams @ goal @ teams
        limit = np.floor(-y.sum() + 1e-4) if whole else -y.sum()
        if m == 1 or limit <= score + 1e-9:
            continue  # nothing better can hide in this box
        i, j = min(((i, j) for j in range(m) for i in range(j)), key=lambda ij: abs(X[ij]))
        for sign in (1, -1):  # case 1: i and j together, case 2: apart
            Q = P.copy()
            Q[:, i] += sign * Q[:, j]
            boxes.append(np.delete(Q, j, axis=1))
    return best, score, solved


def lowest_point(p):
    """The minimum of p[0] + p[1] x + ... + p[4] x^4 (p[4] > 0), without searching."""
    # p(x) - t = (1, x, x^2) Q (1, x, x^2)^T. Entries of Q with i + j = k add up to p[k].
    A = [np.fromfunction(lambda i, j, k=k: (i + j == k) * 1.0, (3, 3)) for k in range(1, 5)]
    C = np.diag([1.0, 0.0, 0.0])  # Q[0][0] = p[0] - t, so make it small
    Q, _, _ = solve_sdp(C, A, p[1:])
    return p[0] - Q[0, 0]


def _floor(p, helper=None):
    """The highest floor under a polynomial in several variables, and its receipt S.

    p maps powers to numbers: {(2, 0): 1, (1, 1): -3} is x^2 - 3xy. The helper is a polynomial that is
    positive everywhere and has the constant term 1. Without room for a floor, an error is raised.
    """
    n = len(next(iter(p)))
    zero = (0,) * n
    helper = helper or {zero: 1}
    whole = {}
    for a, u in p.items():
        for b, v in helper.items():
            k = tuple(i + j for i, j in zip(a, b))
            whole[k] = whole.get(k, 0) + u * v
    half = (max(map(sum, whole)) + 1) // 2
    z = sorted((k for k in product(range(half + 1), repeat=n) if sum(k) <= half), key=lambda k: (sum(k), k[::-1]))
    rules = {}  # which entries of Q belong to which power
    for i, a in enumerate(z):
        for j, b in enumerate(z):
            rules.setdefault(tuple(u + v for u, v in zip(a, b)), np.zeros((len(z), len(z))))[i, j] = 1
    # helper * (p - t) = z^T Q z. The constant term says t = p[0] - Q[0][0]; use that in all other rules.
    first = rules.pop(zero)
    A = [R - helper.get(k, 0) * first for k, R in rules.items()]
    b = [whole.get(k, 0) - helper.get(k, 0) * p.get(zero, 0) for k in rules]
    Q, _, S = solve_sdp(first, A, b)
    return p.get(zero, 0) - Q[0, 0], n, S


def lowest_place(p, helper=None):
    """The floor, and the place where it touches (the average place, if several tie)."""
    t, n, S = _floor(p, helper)
    return t, S[0, 1 : n + 1] / S[0, 0]


def all_places(p):
    """All lowest places of a polynomial of degree 4 in x and y, if there are at most three (not on one line) or two."""
    _, _, S = _floor(p)
    S = S / S[0, 0]  # averages over the valleys, for 1, x, y, xx, xy, yy
    M = S[:3, :3]
    rows = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])  # where x (or y) times 1, x, y is found
    size, turn = np.linalg.eigh(M)
    B = turn[:, size > 1e-3] / np.sqrt(size[size > 1e-3])
    X, Y = B.T @ S[1][rows] @ B, B.T @ S[2][rows] @ B
    _, U = np.linalg.eigh(X + 0.37 * Y)  # one direction per valley
    return np.array([[u @ X @ u, u @ Y @ u] for u in U.T])


def nearest_place(p, magnet, pull=0.01):
    """The lowest place closest to the magnet: add pull * (distance to the magnet)^2."""
    n = len(magnet)
    q = dict(p)
    for i, c in enumerate(magnet):
        for power, number in ((2, 1), (1, -2 * c), (0, c * c)):
            k = tuple(power if j == i else 0 for j in range(n))
            q[k] = q.get(k, 0) + pull * number
    return lowest_place(q)[1]


def small_groups(W):
    """Friends leave one by one, fewest neighbours first. Returns the groups that can replace the big wall."""
    near = {i: {j for j, w in enumerate(row) if w and j != i} for i, row in enumerate(W)}
    groups = []
    while near:
        i = min(near, key=lambda k: len(near[k]))
        circle = near.pop(i)
        for j in circle:  # the ones left behind must all know each other
            near[j] = (near[j] | circle) - {i, j}
        if not any({i} | circle <= g for g in groups):
            groups.append({i} | circle)
    return groups


if __name__ == "__main__":
    ring = np.zeros((5, 5))
    for i in range(5):
        ring[i, (i + 1) % 5] = ring[(i + 1) % 5, i] = 1
    teams, score, bound = split(ring)
    print("five friends in a ring:", teams, "score", score, "bound", bound.round(4))
    print("the same, proved best:", *exact_split(ring)[1:], "(score, boxes)")
    print("lowest point of x^4 - 3x^2 + x:", round(lowest_point([0, 1, -3, 0, 1]), 5))
    print("groups for the ring:", small_groups(ring))
    motzkin = {(4, 2): 1, (2, 4): 1, (2, 2): -3, (0, 0): 1}
    floor, _ = lowest_place(motzkin, helper={(0, 0): 1, (2, 0): 1, (0, 2): 1})
    print("two valleys:", all_places({(4, 0): 1, (0, 4): 1, (2, 0): -3, (0, 2): -3, (1, 1): 1}).round(3).tolist())
    print("floor under the Motzkin landscape:", abs(floor.round(4)))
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
    const C = { ask: "#257de0", goal: "#e8710a", price: "#8b5cf6", good: "#0f9d76", bad: "#e5383b", grey: "#8a8f98" }, sum = a => a.reduce((x, y) => x + y, 0);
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

    const dice = seed => () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    // Small matrices as arrays of rows
    const grid = (n, f) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => f(i, j))), eye = (n, s = 1) => grid(n, (i, j) => i === j ? s : 0);
    const mix = (A, B, s = 1) => A.map((r, i) => r.map((v, j) => v + s * B[i][j])), times = (A, B) => A.map(r => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0))), dotm = (A, B) => A.reduce((s, r, i) => s + r.reduce((u, v, j) => u + v * B[i][j], 0), 0), turn = A => A[0].map((_, j) => A.map(r => r[j]));
    const solve = (M, r) => { const n = M.length, A = M.map((row, i) => [...row, ...[].concat(r[i])]); for (let i = 0; i < n; i++) { let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k; [A[i], A[p]] = [A[p], A[i]]; const d = A[i][i]; A[i] = A[i].map(v => v / d); for (let k = 0; k < n; k++) if (k !== i) { const f = A[k][i]; if (f) A[k] = A[k].map((v, j) => v - f * A[i][j]); } } return A.map(row => row.slice(n)); };
    const inverse = A => solve(A, eye(A.length));
    // Eigenvalues (rising) and eigenvectors (rows), by Jacobi's turns
    const eigen = S => { const n = S.length; let A = S.map(r => [...r]), V = eye(n); for (let sweep = 0; sweep < 40; sweep++) { let off = 0; for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) { off += A[p][q] ** 2; if (Math.abs(A[p][q]) < 1e-15) continue; const th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = (th < 0 ? -1 : 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c; for (let k = 0; k < n; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; } for (let k = 0; k < n; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; const u = V[p][k], v = V[q][k]; V[p][k] = c * u - s * v; V[q][k] = s * u + c * v; } } if (off < 1e-24) break; } const o = A.map((_, i) => i).sort((a, b) => A[a][a] - A[b][b]); return [o.map(i => A[i][i]), o.map(i => V[i])]; };
    const power = (S, f) => { const [d, V] = eigen(S); return grid(S.length, (i, j) => d.reduce((s, v, k) => s + f(v) * V[k][i] * V[k][j], 0)); };
    const lowest = S => eigen(S)[0][0];
    // The same primal-dual interior-point method as sdp.py
    const roomFor = (X, D) => {
      const n = X.length, L = grid(n, () => 0), half = B => B.map(r => { const o = []; for (let i = 0; i < n; i++) { let v = r[i]; for (let k = 0; k < i; k++) v -= L[i][k] * o[k]; o.push(v / L[i][i]); } return o; });
      for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { let v = X[i][j]; for (let k = 0; k < j; k++) v -= L[i][k] * L[j][k]; L[i][j] = i === j ? Math.sqrt(Math.max(v, 1e-300)) : v / L[j][j]; }
      const low = lowest(half(turn(half(D)))); return low >= 0 ? 1 : Math.min(1, -.95 / low);
    };
    const sdp = (C, A, b, tol = 1e-7) => {
      const n = C.length, K = A.map((_, k) => k), scale = 10 * Math.max(1, ...C.flat().map(Math.abs), ...b.map(Math.abs)), sumA = y => grid(n, (i, j) => K.reduce((s, k) => s + y[k] * A[k][i][j], 0)); let X = eye(n, scale), S = eye(n, scale), y = b.map(() => 0), best = [Infinity];
      for (let round = 0; round < 60; round++) {
        const miss = K.map(k => b[k] - dotm(A[k], X)), dual = mix(mix(C, S, -1), sumA(y), -1), gap = dotm(X, S); const off = Math.max(gap, ...miss.map(Math.abs), ...dual.flat().map(Math.abs)); if (off < best[0]) best = [off, [X, y, S, round]]; if (off < tol * scale || !(off < 1e9)) break;
        const Si = inverse(S), XAS = A.map(a => times(times(X, a), Si)), M = K.map(k => K.map(l => dotm(A[k], XAS[l])));
        const step = (aim, extra) => { const R = mix(mix(Si.map(r => r.map(v => aim * v)), X, -1), times(extra ? mix(times(X, dual), extra) : times(X, dual), Si), -1), dy = solve(M, K.map(k => miss[k] - dotm(A[k], R))).map(v => v[0]), dS = mix(dual, sumA(dy), -1), D = mix(R, times(times(X, sumA(dy)), Si)); return [grid(n, (i, j) => (D[i][j] + D[j][i]) / 2), dy, dS]; };
        let [dX, dy, dS] = step(0); const ahead = dotm(mix(X, dX, roomFor(X, dX)), mix(S, dS, roomFor(S, dS))); [dX, dy, dS] = step((ahead / gap) ** 3 * gap / n, times(dX, dS)); const go = roomFor(X, dX), back = roomFor(S, dS); X = mix(X, dX, go); S = mix(S, dS, back); y = y.map((v, k) => v + back * dy[k]);
      }
      return best[0] < 1e-4 * scale ? best[1] : null;
    };
    // Quarrels: W[i][j] = how bad. goal = (diag(row sums) - W) / 4
    const quarrel = W => grid(W.length, (i, j) => ((i === j ? sum(W[i]) : 0) - W[i][j]) / 4), relax = W => { const n = W.length, [X, y] = sdp(quarrel(W).map(r => r.map(v => -v)), Array.from({ length: n }, (_, k) => grid(n, (i, j) => i === k && j === k ? 1 : 0)), Array(n).fill(1)); return [X, -sum(y)]; };
    const cutOf = (W, t) => { let s = 0; for (let i = 0; i < t.length; i++) for (let j = 0; j < i; j++) if (t[i] !== t[j]) s += W[i][j]; return s; };
    const bestCut = W => { const n = W.length; let top = [-1]; for (let m = 0; m < 2 ** (n - 1); m++) { const t = Array.from({ length: n }, (_, i) => m >> i & 1 ? 1 : -1), s = cutOf(W, t); if (s > top[0]) top = [s, t]; } return top; };
    const arrowsOf = X => { const [d, V] = eigen(X); return X.map((_, i) => d.map((v, k) => Math.sqrt(Math.max(0, v)) * V[k][i])); };
    // Lowest point of x^4 + c2 x^2 + c1 x
    const floorOf = (c2, c1) => { const Q = sdp(eye(3).map((r, i) => r.map(v => i ? 0 : v)), [1, 2, 3, 4].map(k => grid(3, (i, j) => i + j === k ? 1 : 0)), [c1, c2, 0, 1])[0]; return [-Q[0][0], Q]; };
    // One energy bowl P for two swings: make s small so that -(A'P + PA) + s I >= 0 for both, trace P = 1. s = u - 10
    const calm = (A1, A2) => { const E = (P, i, j) => { const Z = grid(7, () => 0); P.forEach(([r, c, v]) => { Z[r][c] += v / 2; Z[c][r] += v / 2; }); return Z; }, cons = [], b = []; [A1, A2].forEach((A, q) => { const o = 2 + 2 * q; for (const [i, j] of [[0, 0], [0, 1], [1, 1]]) { const L = []; for (let k = 0; k < 2; k++) { L.push([k, j, A[k][i]], [i, k, A[k][j]]); } L.push([o + i, o + j, 1]); if (i === j) L.push([6, 6, -1]); cons.push(E(L)); b.push(i === j ? -10 : 0); } }); cons.push(E([[0, 0, 1], [1, 1, 1]])); b.push(1); const X = sdp(E([[6, 6, 1]]), cons, b, 1e-8)[0]; return [X[6][6] - 10, [[X[0][0], X[0][1]], [X[1][0], X[1][1]]]]; };
    // Nearest table with ones on the diagonal and no negative direction (Higham's alternating projections)
    const mend = T => { let Y = T.map(r => [...r]), D = grid(T.length, () => 0), X = Y; for (let k = 0; k < 400; k++) { const R = mix(Y, D, -1); X = power(R, v => Math.max(0, v)); D = mix(X, R, -1); Y = X.map((r, i) => r.map((v, j) => i === j ? 1 : v)); } return Y; };
    // The slice of the pillow with AC = BC = y, AB = x. det = (1 - x)(1 + x - 2 y y)
    const inner = (p, w, mu) => { const [x, y] = p, a = 1 - x, b = 1 + x - 2 * y * y; if (a <= 0 || b <= 0) return Infinity; return w * x + 2 * y - mu * (Math.log(a) + Math.log(b)); };
    const newton = (p, w, mu) => { const [x, y] = p, a = 1 - x, b = 1 + x - 2 * y * y, g = [w + mu / a - mu / b, 2 + 4 * mu * y / b], H = [[mu / a ** 2 + mu / b ** 2, -4 * mu * y / b ** 2], [-4 * mu * y / b ** 2, 4 * mu / b + 16 * mu * y * y / b ** 2]], d = solve(H, g).map(v => -v[0]), slope = g[0] * d[0] + g[1] * d[1]; let s = 1; while (s > 1e-12 && !(inner([x + s * d[0], y + s * d[1]], w, mu) <= inner(p, w, mu) + .1 * s * slope)) s /= 2; return [[x + s * d[0], y + s * d[1]], -slope / mu]; };
    const settle = (p, w, mu) => { for (let k = 0; k < 60; k++) { const [q, left] = newton(p, w, mu); p = q; if (left < 1e-16) break; } return p; };
    const bells = seed => { const r = dice(seed); let spare = null; return () => { if (spare !== null) { const v = spare; spare = null; return v; } const a = Math.sqrt(-2 * Math.log(1 - r())), b = 2 * Math.PI * r(); spare = a * Math.sin(b); return a * Math.cos(b); }; };
    // Highest floor under a polynomial in x and y, as in sdp.py. P = [[i, j, number], ...]
    const landFloor = P => {
      const z = []; for (let s = 0; s <= 2; s++) for (let j = 0; j <= s; j++) z.push([s - j, j]); const get = k => sum(P.filter(q => q[0] + "," + q[1] === k).map(q => q[2])), R = {}; z.forEach((a, i) => z.forEach((b, j) => { const k = (a[0] + b[0]) + "," + (a[1] + b[1]); (R[k] ??= grid(z.length, () => 0))[i][j] = 1; }));
      const K = Object.keys(R).filter(k => k !== "0,0"), [Q, , S] = sdp(R["0,0"], K.map(k => R[k]), K.map(get)); return [get("0,0") - Q[0][0], [S[0][1] / S[0][0], S[0][2] / S[0][0]], S[0][3] / S[0][0] - (S[0][1] / S[0][0]) ** 2 + S[0][5] / S[0][0] - (S[0][2] / S[0][0]) ** 2, S.map(r => r.map(v => v / S[0][0]))];
    };
    // All valleys at once, from the averages in the receipt (1, x, y, xx, xy, yy). Works for up to three valleys that aren't on one line, or two
    const allValleys = S => {
      const M = grid(3, (i, j) => S[i][j]), at = [[0, 1, 2], [1, 3, 4], [2, 4, 5]], Mx = grid(3, (i, j) => S[1][at[i][j]]), My = grid(3, (i, j) => S[2][at[i][j]]), [d, V] = eigen(M), B = d.map((v, k) => v > 1e-3 ? V[k].map(q => q / Math.sqrt(v)) : null).filter(Boolean), squeeze = A => B.map(u => B.map(v => u.reduce((s, q, i) => s + q * A[i].reduce((t, p, j) => t + p * v[j], 0), 0))), X = squeeze(Mx), Y = squeeze(My), [, U] = eigen(mix(X, Y, .37)), read = (A, u) => u.reduce((s, q, i) => s + q * A[i].reduce((t, p, j) => t + p * u[j], 0), 0); return U.map(u => [read(X, u), read(Y, u)]);
    };
    // Five cones. g = things that must stay positive: [weight, value, slope, bend]. o, e1, e2 = a flat slice through the inside
    const CONES = {
      "no negatives": { nu: 3, o: [1 / 3, 1 / 3, 1 / 3], e: [[.7071, -.7071, 0], [.4082, .4082, -.8165]], g: ([x, y, z]) => [[1, x, [1, 0, 0]], [1, y, [0, 1, 0]], [1, z, [0, 0, 1]]] },
      "ice cream": { nu: 2, o: [0, 0, 1], e: [[1, 0, 0], [0, 1, 0]], also: ([, , z]) => z > 0, g: ([x, y, z]) => [[1, z * z - x * x - y * y, [-2 * x, -2 * y, 2 * z], [[-2, 0, 0], [0, -2, 0], [0, 0, 2]]]] },
      "2 × 2 tables": { nu: 2, o: [1, 0, 1], e: [[1, 0, -1], [0, 1, 0]], also: ([a, , c]) => a > 0 && c > 0, g: ([a, b, c]) => [[1, a * c - b * b, [c, -2 * b, a], [[0, 0, 1], [0, -2, 0], [1, 0, 0]]]] },
      "exponential": { nu: 3, o: [-.2, .4, .5], e: [[0, .7071, -.7071], [.9428, .2357, .2357]], also: ([, y, z]) => y > 0 && z > 0, g: ([x, y, z]) => [[1, y * Math.log(z / y) - x, [-1, Math.log(z / y) - 1, y / z], [[0, 0, 0], [0, -1 / y, 1 / z], [0, 1 / z, -y / z / z]]], [1, y, [0, 1, 0]], [1, z, [0, 0, 1]]] },
      "power": { nu: 3, o: [0, .5, .5], e: [[1, 0, 0], [0, .7071, -.7071]], also: ([, y, z]) => y > 0 && z > 0, g: ([x, y, z], a) => { const p = 2 * a, q = 2 - p, f = y ** p * z ** q; return [[1, f - x * x, [-2 * x, p * f / y, q * f / z], [[-2, 0, 0], [0, p * (p - 1) * f / y / y, p * q * f / y / z], [0, p * q * f / y / z, q * (q - 1) * f / z / z]]], [1 - a, y, [0, 1, 0]], [a, z, [0, 0, 1]]]; } },
    };
    const place = (K, [u, v]) => K.o.map((c, i) => c + u * K.e[0][i] + v * K.e[1][i]), within = (K, p, a) => (!K.also || K.also(p)) && K.g(p, a).every(q => q[1] > 0), wallOf = (K, p, a) => within(K, p, a) ? -sum(K.g(p, a).map(q => q[0] * Math.log(q[1]))) : Infinity;
    const wallSlope = (K, p, a) => { const G = [0, 0, 0], H = grid(3, () => 0); K.g(p, a).forEach(([w, v, d, B]) => { for (let i = 0; i < 3; i++) { G[i] -= w * d[i] / v; for (let j = 0; j < 3; j++) H[i][j] += w * (d[i] * d[j] / v / v - (B ? B[i][j] / v : 0)); } }); return [G, H]; };
    // Lowest point of goal . (u, v) + mu * wall inside the slice, by Newton steps
    const rest = (K, a, goal, mu, s) => { const cost = s => goal[0] * s[0] + goal[1] * s[1] + mu * wallOf(K, place(K, s), a); for (let k = 0; k < 80; k++) { const [G, H] = wallSlope(K, place(K, s), a), g = K.e.map((e, i) => goal[i] + mu * e.reduce((t, q, j) => t + q * G[j], 0)), M = K.e.map(e => K.e.map(f => mu * e.reduce((t, q, i) => t + q * H[i].reduce((r, h, j) => r + h * f[j], 0), 0))), d = solve(M, g).map(v => -v[0]), fall = g[0] * d[0] + g[1] * d[1]; let h = 1; const now = cost(s); while (h > 1e-12 && !(cost([s[0] + h * d[0], s[1] + h * d[1]]) <= now + .1 * h * fall)) h /= 2; if (h <= 1e-12) break; s = [s[0] + h * d[0], s[1] + h * d[1]]; if (-fall < 1e-14 * mu) break; } return s; };
    const rimOf = (K, a, n = 120) => Array.from({ length: n }, (_, k) => { const c = Math.cos(2 * Math.PI * k / n), s = Math.sin(2 * Math.PI * k / n); let lo = 0, hi = 4; for (let i = 0; i < 44; i++) { const m = (lo + hi) / 2; if (within(K, place(K, [m * c, m * s]), a)) lo = m; else hi = m; } return [lo * c, lo * s]; });
    // Whole numbers: split into cases. Every row of P says which group a friend follows, and with which sign: x = P z
    const TRIO = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]];
    // Highest <G, X> with ones on the diagonal and the rules in T. Same method as sdp(), but the slack of each rule stays a plain number
    const lower = M => { for (let i = 0; i < M.length; i++) for (let j = 0; j <= i; j++) { const a = M[i], b = M[j]; let v = a[j]; for (let k = 0; k < j; k++) v -= a[k] * b[k]; a[j] = i === j ? Math.sqrt(Math.max(v, 1e-14 * a[i])) : v / b[j]; } };
    const undo = (L, r) => { const x = [...r], n = r.length; for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) x[i] -= L[i][k] * x[k]; x[i] /= L[i][i]; } for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) x[i] -= L[k][i] * x[k]; x[i] /= L[i][i]; } return x; };
    const sdpTrios = (G, T, tol = 1e-7) => {
      const m = G.length, r = T.length, C = G.map(q => q.map(v => -v)), K = m + r, E = [...Array.from({ length: m }, (_, i) => [[i, i, 1]]), ...T.map(([i, j, k, s]) => [[i, j, s[0]], [j, k, s[1]], [i, k, s[2]]].flatMap(([p, q, v]) => [[p, q, v / 2], [q, p, v / 2]]))], b = E.map((_, k) => k < m ? 1 : -1), on = (e, X) => e.reduce((s, [p, q, v]) => s + v * X[p][q], 0), sumA = y => { const Z = grid(m, () => 0); E.forEach((e, k) => e.forEach(([p, q, v]) => { Z[p][q] += y[k] * v; })); return Z; }, scale = 10 * Math.max(1, ...C.flat().map(Math.abs)); let X = eye(m, scale), S = eye(m, scale), u = Array(r).fill(scale), v = Array(r).fill(scale), y = b.map(() => 0), best = [Infinity];
      const reach = (X, D, u, d) => Math.min(roomFor(X, D), ...u.map((q, i) => d[i] < 0 ? Math.min(1, -.95 * q / d[i]) : 1)), dots = (a, c) => sum(a.map((q, i) => q * c[i])), go = (a, d, t) => a.map((q, i) => q + t * d[i]);
      for (let round = 0; round < 60; round++) {
        const miss = E.map((e, k) => b[k] - on(e, X) + (k < m ? 0 : u[k - m])), dual = mix(mix(C, S, -1), sumA(y), -1), rest = v.map((q, i) => y[m + i] - q), gap = dotm(X, S) + dots(u, v), off = Math.max(gap, ...miss.map(Math.abs), ...dual.flat().map(Math.abs), ...rest.map(Math.abs)); if (off < best[0]) best = [off, [X, -dots(y, b)]]; if (off < tol * scale || !(off < 1e9)) break;
        const Si = inverse(S), M = E.map(() => []); E.forEach((f, l) => { const Z = grid(m, () => 0); for (const [c, d, w] of f) for (let q = 0; q < m; q++) for (let p = 0; p < m; p++) Z[q][p] += w * X[q][c] * Si[d][p]; E.forEach((e, k) => { let s = k === l && k >= m ? u[k - m] / v[k - m] : 0; for (const [p, q, a] of e) s += a * Z[q][p]; M[k][l] = s; }); }); lower(M);
        const step = (aim, extra, more) => { const XD = times(X, dual), R = mix(mix(Si.map(q => q.map(w => aim * w)), X, -1), times(extra ? mix(XD, extra) : XD, Si), -1), Ru = u.map((q, i) => aim / v[i] - q - (q * rest[i] + (more ? more[i] : 0)) / v[i]), dy = undo(M, E.map((e, k) => miss[k] - on(e, R) + (k < m ? 0 : Ru[k - m]))), Ay = sumA(dy), D = mix(R, times(times(X, Ay), Si)); return [grid(m, (i, j) => (D[i][j] + D[j][i]) / 2), dy, mix(dual, Ay, -1), Ru.map((q, i) => q - u[i] * dy[m + i] / v[i]), rest.map((q, i) => q + dy[m + i])]; };
        let [dX, dy, dS, du, dv] = step(0); let p = reach(X, dX, u, du), q = reach(S, dS, v, dv); const ahead = dotm(mix(X, dX, p), mix(S, dS, q)) + dots(go(u, du, p), go(v, dv, q)); [dX, dy, dS, du, dv] = step((ahead / gap) ** 3 * gap / K, times(dX, dS), du.map((a, i) => a * dv[i])); p = reach(X, dX, u, du); q = reach(S, dS, v, dv); X = mix(X, dX, p); u = go(u, du, p); S = mix(S, dS, q); v = go(v, dv, q); y = go(y, dy, q);
      }
      return best[0] < 1e-4 * scale ? best[1] : null;
    };
    // Upper bound for one box. With trios: add the broken triangle rules, a few at a time
    const boxBound = (G, trios = false) => {
      const m = G.length; if (m === 1) return [[[1]], G[0][0], 0]; let rules = [], [X, limit] = sdpTrios(G, []);
      for (let round = 0; trios && round < 8; round++) {
        const bad = []; for (let i = 0; i < m; i++) for (let j = i + 1; j < m; j++) for (let k = j + 1; k < m; k++) for (const s of TRIO) { const v = s[0] * X[i][j] + s[1] * X[j][k] + s[2] * X[i][k] + 1; if (v < -.005) bad.push([v, [i, j, k, s]]); }
        if (!bad.length) break; const next = rules.concat(bad.sort((p, q) => p[0] - q[0]).slice(0, 10).map(q => q[1])), got = sdpTrios(G, next); if (!got) break; rules = next; [X, limit] = got;
      }
      return [X, limit, rules.length];
    };
    const squeezeTo = (G, P) => times(times(turn(P), G), P);
    const joinTwo = (P, i, j, s) => P.map(r => r.map((v, k) => k === i ? v + s * r[j] : v).filter((_, k) => k !== j));
    const undecided = X => { let low = [9]; X.forEach((r, i) => { for (let j = i + 1; j < r.length; j++) if (Math.abs(r[j]) < low[0] - 1e-6) low = [Math.abs(r[j]), i, j]; }); return low.slice(1); };
    const board = (el, H, ...top) => { const svg = make("svg", { viewBox: `0 0 740 ${H}` }), say = h("div", "say"); el.append(...top, svg, say); return [svg, say]; };
    const big = { class: "big" }, end = { "text-anchor": "end" }, axis = (x1, x2, y) => make("line", { x1, x2, y1: y, y2: y, class: "axis" }), ink = f => ({ class: "big", style: `fill:${f}` });
    const seg = (a, b, stroke, width, more = {}) => make("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke, "stroke-width": width, ...more }), dot = (p, r, fill, more = {}) => make("circle", { cx: p[0], cy: p[1], r, fill, ...more });
    // Drag anything: act(x, y) in drawing units. Arrow keys call nudge(dx, dy)
    const grab = (svg, node, label, act, nudge) => { node.style.cursor = "grab"; node.style.touchAction = "none"; node.setAttribute("tabindex", 0); node.setAttribute("role", "button"); node.setAttribute("aria-label", label); node.addEventListener("pointerdown", e => { e.preventDefault(); const go = q => { const b = svg.getBoundingClientRect(), k = 740 / b.width; act((q.clientX - b.left) * k, (q.clientY - b.top) * k); }, up = () => { window.removeEventListener("pointermove", go); window.removeEventListener("pointerup", up); }; window.addEventListener("pointermove", go); window.addEventListener("pointerup", up); }); node.addEventListener("keydown", e => { const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]; if (d) { e.preventDefault(); nudge(...d); } }); return node; };
    const table = (svg, x, y, M, colour, wide = 54) => { M.forEach((r, i) => r.forEach((v, j) => svg.append(words(x + 40 + j * wide, y + 24 * i, Math.abs(v) < .005 ? "0" : v.toFixed(2), { ...end, ...ink(colour(i, j)) })))); const w = M[0].length * wide, b = y + 24 * M.length - 16; svg.append(line([[x, y - 18], [x - 6, y - 18], [x - 6, b], [x, b]], C.grey, 1.5), line([[x + w - 8, y - 18], [x + w - 2, y - 18], [x + w - 2, b], [x + w - 8, b]], C.grey, 1.5)); };
    const NAMES = "ABCDEFGH", TEAM = ["#0f9d76", "#b45309"], views = {};

    // 1. A bowl, a trough or a saddle
    views.bowl = ({ el }) => {
      let a = 1, b = .9, c = .5, v = [1.1, .9]; const [r1, s1] = knob("a", -1, 2, .1, () => a, q => { a = q; draw(); }, q => q.toFixed(1)), [r2, s2] = knob("b", -1.5, 1.5, .1, () => b, q => { b = q; draw(); }, q => q.toFixed(1)), [r3, s3] = knob("c", -1, 2, .1, () => c, q => { c = q; draw(); }, q => q.toFixed(1)), [svg, say] = board(el, 270, box(r1, r2, r3)), U = 58, X = q => 145 + U * q, Y = q => 128 - U * q;
      function draw() {
        a = Math.round(a * 10) / 10; b = Math.round(b * 10) / 10; c = Math.round(c * 10) / 10; s1(); s2(); s3(); svg.replaceChildren(); const Q = (x, y) => a * x * x + 2 * b * x * y + c * y * y, n = 24, d = 4 / n;
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const q = Q(-2 + (i + .5) * d, -2 + (j + .5) * d); svg.append(make("rect", { x: X(-2 + i * d), y: Y(-2 + (j + 1) * d), width: U * d + .4, height: U * d + .4, fill: q < -1e-9 ? C.bad : C.ask, "fill-opacity": Math.min(.75, .06 + Math.abs(q) * .11) })); }
        svg.append(seg([X(0), Y(0)], [X(v[0]), Y(v[1])], "currentColor", 3)); const tip = dot([X(v[0]), Y(v[1])], 9, C.goal, { stroke: "#fff", "stroke-width": 2 }), put = (x, y) => { v = [clamp(x, -1.9, 1.9), clamp(y, -1.9, 1.9)]; draw(); }; svg.append(grab(svg, tip, "arrow v", (x, y) => put((x - 145) / U, (128 - y) / U), (x, y) => put(v[0] + .1 * x, v[1] - .1 * y)), words(145, 264, "height of the bowl: blue above 0, red below", mid));
        svg.append(words(300, 14, "X", big)); table(svg, 322, 26, [[a, b], [b, c]], () => C.ask); const q = Q(...v); svg.append(words(470, 20, "height at the orange tip"), words(470, 42, q.toFixed(2), ink(q < -1e-9 ? C.bad : C.ask)));
        const AX = t => 310 + 400 * t / Math.PI, H = v => 170 - 32 * clamp(v, -2.2, 2.4), [e, E] = eigen([[a, b], [b, c]]), ring = t => Q(Math.cos(t), Math.sin(t)); svg.append(words(300, 92, "height all around, at distance 1", big), axis(310, 710, 170)); let part = [], sign = null; for (let k = 0; k <= 120; k++) { const t = k / 120 * Math.PI, s = ring(t) < -1e-9, p = [AX(t), H(ring(t))]; if (sign !== null && s !== sign) { part.push(p); svg.append(line(part, sign ? C.bad : C.ask, 3)); part = []; } part.push(p); sign = s; } svg.append(line(part, sign ? C.bad : C.ask, 3)); const now = (Math.atan2(v[1], v[0]) + 2 * Math.PI) % Math.PI; svg.append(dot([AX(now), H(ring(now))], 6, C.goal), words(310, 256, "0°"), words(510, 256, "90°", mid), words(710, 256, "180°", end), words(714, 174, "0"));
        const tick = (q, y) => { const t = (Math.atan2(E[q][1], E[q][0]) + 2 * Math.PI) % Math.PI; svg.append(words(clamp(AX(t), 330, 690), q ? clamp(H(e[q]) - 8, 112, 244) : clamp(H(e[q]) + 18, e[q] > .6 ? 112 : 188, 244), e[q].toFixed(2), { ...mid, class: "big" })); }; if (e[1] - e[0] > .05) { tick(0, 18); tick(1, -8); }
        const det = a * c - b * b; say.textContent = e[0] < -1e-9 ? `Some directions dip below zero. a·c − b² = ${det.toFixed(2)}${det < 0 ? " is negative" : ", but a or c is negative"}: not allowed.` : e[0] < 1e-9 ? "Just on the edge: a trough, flat along one direction." : "Never below zero, whichever way the arrow points. This X is positive semidefinite.";
      }
      draw();
    };

    // 2. The pillow: all tables with ones on the diagonal
    views.pillow = ({ el }) => {
      let w = [1, 1, 1], yaw = -.6, tilt = .42; const PAIR = ["A–B", "A–C", "B–C"], rows = PAIR.map((n, i) => knob(n, 0, 3, .5, () => w[i], v => { w[i] = v; draw(); }, v => v.toFixed(1))), [svg, say] = board(el, 300, box(...rows.map(r => r[0]))); el.firstChild.prepend(h("span", "", "how bad is each quarrel?"));
      const at = p => { const [x, y, z] = p, u = x * Math.cos(yaw) + y * Math.sin(yaw), q = -x * Math.sin(yaw) + y * Math.cos(yaw); return [195 + 88 * u, 146 - 88 * (z * Math.cos(tilt) - q * Math.sin(tilt)), q * Math.cos(tilt) + z * Math.sin(tilt)]; }, corners = [[1, 1, 1, "all together"], [1, -1, -1, "C alone"], [-1, 1, -1, "B alone"], [-1, -1, 1, "A alone"]], score = p => w.reduce((s, v, i) => s + v * (1 - p[i]) / 2, 0);
      const N = 30, M = 15, skin = []; for (let i = 0; i < N; i++) for (let j = 0; j < M; j++) { const f = (u, v) => [Math.cos(2 * Math.PI * u / N), Math.cos(Math.PI * v / M), Math.cos(2 * Math.PI * u / N + Math.PI * v / M)]; skin.push([f(i, j), f(i + 1, j), f(i + 1, j + 1), f(i, j + 1)]); }
      let hold = null; const spin = e => { if (!hold) return; yaw = hold[2] - (e.clientX - hold[0]) / 120; tilt = clamp(hold[3] + (e.clientY - hold[1]) / 150, -1.3, 1.3); draw(); }; svg.style.touchAction = "none"; svg.addEventListener("pointerdown", e => { hold = [e.clientX, e.clientY, yaw, tilt]; }); window.addEventListener("pointermove", spin); window.addEventListener("pointerup", () => { hold = null; });
      function draw() {
        rows.forEach(r => r[1]()); svg.replaceChildren(); const W = [[0, w[0], w[1]], [w[0], 0, w[2]], [w[1], w[2], 0]], none = sum(w) === 0, [Z] = none ? [eye(3)] : relax(W), best = [Z[0][1], Z[0][2], Z[1][2]], top = Math.max(...corners.map(score));
        const quad = skin.map(q => { const P = q.map(at), n = [(P[1][0] - P[3][0]) * (P[2][1] - P[0][1]) - (P[1][1] - P[3][1]) * (P[2][0] - P[0][0])]; return [P, mean(P.map(p => p[2])), n[0]]; }).sort((a, b) => b[1] - a[1]); quad.forEach(([P, z], i) => svg.append(make("polygon", { points: path(P.map(p => p.slice(0, 2))), fill: C.ask, "fill-opacity": .07 + .16 * (1 - (z + 1.6) / 3.2), stroke: C.ask, "stroke-width": .5, "stroke-opacity": .3 })));
        corners.forEach((a, i) => corners.slice(i + 1).forEach(b => svg.append(seg(at(a), at(b), TEAM[0], 1.5, { "stroke-dasharray": "5 4" })))); corners.forEach(p => { const q = at(p); svg.append(dot(q, 6, TEAM[0]), words(q[0] + (q[0] > 195 ? 10 : -10), q[1] - 8, p[3], q[0] > 195 ? {} : end)); });
        if (!none) { const g = w.map(v => -v / Math.hypot(...w)), a = at([0, 0, 0]), b = at(g.map(v => .62 * v)); svg.append(seg(a, b, C.goal, 4), dot(b, 5, C.goal)); const q = at(best); svg.append(dot(q, 8, C.ask, { stroke: "#fff", "stroke-width": 2 })); }
        svg.append(words(195, 296, "drag to turn", mid), words(400, 20, "best point of the pillow (blue)", big)); table(svg, 412, 50, none ? eye(3) : Z, (i, j) => i === j ? C.grey : C.ask, 58); svg.append(words(400, 142, "its score"), words(400, 164, none ? "0" : score(best).toFixed(3), ink(C.ask)), words(400, 196, "best real split (green)"), words(400, 218, String(top), ink(TEAM[0])), words(400, 250, "orange arrow: the way uphill"));
        say.textContent = none ? "Nobody quarrels, so every point is equally good." : score(best) - top > .002 ? "The best point lies on the curved skin, between the corners. Its score is too good to be true, so it is an upper bound." : "The best point is a corner: the relaxed problem found a real split by itself.";
      }
      draw();
    };

    // 3a. Arrows, and a line that cuts them into two teams
    const RING = grid(5, (i, j) => (i - j + 5) % 5 === 1 || (j - i + 5) % 5 === 1 ? 1 : 0);
    views.arrows = ({ el }) => {
      const START = [70, 160, 300, 20, 230], BEST = [90, 234, 18, 162, 306]; let ang = [...START], cut = 100, timer; const bar = h("div", "bar"), [r1, s1] = knob("turn the cutting line", 0, 180, 5, () => cut, v => { cut = v; draw(); }, v => `${v}°`), [svg, say] = board(el, 286, bar, box(r1)); bar.append(button("best arrows", () => glide(BEST)), button("start again", () => glide(START)));
      const glide = goal => { clearInterval(timer); const from = [...ang]; let k = 0; timer = setInterval(() => { k++; ang = from.map((a, i) => a + ((goal[i] - a + 540) % 360 - 180) * k / 20); if (k === 20) clearInterval(timer); draw(); }, 25); };
      function draw() {
        s1(); svg.replaceChildren(); const O = [150, 140], R = 92, rad = d => d * Math.PI / 180, V = ang.map(a => [Math.cos(rad(a)), Math.sin(rad(a))]), n = [Math.cos(rad(cut + 90)), Math.sin(rad(cut + 90))], team = V.map(v => v[0] * n[0] + v[1] * n[1] >= 0 ? 1 : -1), line2 = [Math.cos(rad(cut)), Math.sin(rad(cut))]; let score = 0, chance = 0; const pairs = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]]; pairs.forEach(([i, j]) => { const c = clamp(V[i][0] * V[j][0] + V[i][1] * V[j][1], -1, 1); score += (1 - c) / 2; chance += Math.acos(c) / Math.PI; });
        svg.append(make("circle", { cx: O[0], cy: O[1], r: R, class: "slot" }), seg([O[0] - 122 * line2[0], O[1] + 122 * line2[1]], [O[0] + 122 * line2[0], O[1] - 122 * line2[1]], C.grey, 2.5, { "stroke-dasharray": "7 5" })); V.forEach((v, i) => { const p = [O[0] + R * v[0], O[1] - R * v[1]], f = TEAM[team[i] > 0 ? 0 : 1], tip = dot(p, 13, f, { stroke: "#fff", "stroke-width": 1.5 }); svg.append(seg(O, p, f, 3), grab(svg, tip, `arrow of friend ${NAMES[i]}`, (x, y) => { clearInterval(timer); ang[i] = Math.atan2(O[1] - y, x - O[0]) * 180 / Math.PI; draw(); }, (x, y) => { ang[i] += 5 * (x || -y); draw(); }), words(p[0], p[1] + 5, NAMES[i], { ...mid, class: "tag" })); });
        const F = NAMES.slice(0, 5).split("").map((_, i) => [385 + 82 * Math.sin(2 * Math.PI * i / 5), 142 - 82 * Math.cos(2 * Math.PI * i / 5)]); let across = 0; pairs.forEach(([i, j]) => { const ok = team[i] !== team[j]; across += ok; svg.append(seg(F[i], F[j], ok ? C.grey : C.bad, ok ? 2 : 5)); }); F.forEach((p, i) => svg.append(dot(p, 15, TEAM[team[i] > 0 ? 0 : 1], { stroke: "#fff", "stroke-width": 1.5 }), words(p[0], p[1] + 5, NAMES[i], { ...mid, class: "tag" }))); svg.append(words(150, 14, "drag the arrows", { ...mid, class: "big" }), words(385, 14, "five quarrels", { ...mid, class: "big" }), words(385, 270, "red: a quarrel inside one team", mid));
        svg.append(words(540, 50, "score of the arrows"), words(540, 72, score.toFixed(2), ink(C.ask)), words(540, 104, "quarrels across, this line"), words(540, 126, String(across), ink(TEAM[0])), words(540, 158, "average over all lines"), words(540, 180, chance.toFixed(2), big), words(540, 212, "average ÷ score"), words(540, 234, (score > .01 ? chance / score : 1).toFixed(3), big));
        say.textContent = score > 4.515 ? "No arrows in any number of dimensions score more than 4.52. Every line now splits off four quarrels, the best a real split can do." : across === 4 ? "Four of the five quarrels are across the teams. Can the arrows' score still grow?" : "Neighbours in the ring quarrel, so their arrows should point apart. Drag them, or press “best arrows”.";
      }
      draw();
    };

    // 3b. One quarrel: the chance to be split against the score
    views.odds = ({ el }) => {
      let deg = 100; const [r1, s1] = knob("angle between two arrows", 5, 180, 1, () => deg, v => { deg = v; draw(); }, v => `${v}°`), [svg, say] = board(el, 240, box(r1));
      function draw() {
        s1(); svg.replaceChildren(); const t = deg * Math.PI / 180, O = [120, 122], R = 88, wedge = (a, b) => { const p = d => [O[0] + R * Math.cos(d), O[1] - R * Math.sin(d)], [s, e] = [p(a), p(b)]; return make("path", { d: `M${O}L${s}A${R} ${R} 0 ${b - a > Math.PI ? 1 : 0} 0 ${e}Z`, fill: C.goal, "fill-opacity": .35 }); }; svg.append(make("circle", { cx: O[0], cy: O[1], r: R, class: "slot" }), wedge(0, t), wedge(Math.PI, Math.PI + t)); [0, t].forEach((a, i) => { const p = [O[0] + R * Math.cos(a), O[1] - R * Math.sin(a)]; svg.append(seg(O, p, C.ask, 4), dot(p, 11, C.ask), words(p[0], p[1] + 4, NAMES[i], { ...mid, class: "tag" })); }); svg.append(words(120, 232, "lines through orange split them", mid));
        const X = d => 300 + 1.6 * d, Y = v => 200 - 170 * v; svg.append(axis(300, 588, 200), words(300, 218, "0°"), words(588, 218, "180°", end)); svg.append(line(Array.from({ length: 91 }, (_, i) => [X(2 * i), Y((1 - Math.cos(2 * i * Math.PI / 180)) / 2)]), C.ask, 2.5), line([[X(0), Y(0)], [X(180), Y(1)]], C.goal, 2.5)); const a = deg / 180, b = (1 - Math.cos(t)) / 2; svg.append(seg([X(deg), Y(a)], [X(deg), Y(b)], C.grey, 2), dot([X(deg), Y(a)], 5, C.goal), dot([X(deg), Y(b)], 5, C.ask)); svg.append(words(606, 40, "chance of a split"), words(606, 62, a.toFixed(3), ink(C.goal)), words(606, 94, "score (1 − cos θ)/2"), words(606, 116, b.toFixed(3), ink(C.ask)), words(606, 148, "chance ÷ score"), words(606, 170, (a / b).toFixed(4), big));
        say.textContent = Math.abs(deg - 133.6) < 1.6 ? "The worst angle, about 133.6°. Even here a random line keeps 87.8% of the score." : a >= b ? "At this angle a random line splits the pair at least as often as the score promises." : "Here the score promises a little more than the line delivers. Find the worst angle.";
      }
      draw();
    };

    // 4. A receipt: prices that prove a bound
    views.receipt = ({ el }) => {
      let p = 1.3, extra = 0; const [r1, s1] = knob("price for everyone", .5, 1.6, .005, () => p, v => { p = v; draw(); }, v => v.toFixed(3)), [r2, s2] = knob("A pays extra", -.4, .4, .05, () => extra, v => { extra = v; draw(); }, v => v.toFixed(2)), [svg, say] = board(el, 236, box(r1, r2)), G = quarrel(RING);
      function draw() {
        s1(); s2(); svg.replaceChildren(); const y = [p + extra, p, p, p, p], S = grid(5, (i, j) => (i === j ? y[i] : 0) - G[i][j]), [e] = eigen(S), ok = e[0] >= -1e-3, bound = sum(y), X = v => 30 + 62 * (v - 2); svg.append(words(30, 16, "scores", big), axis(30, 470, 120)); for (let v = 2; v <= 9; v++) svg.append(words(X(v), 138, v, mid), seg([X(v), 116], [X(v), 124], C.grey, 1.2));
        svg.append(make("rect", { x: 30, y: 84, width: X(4) - 30, height: 14, fill: TEAM[0], rx: 3 }), words(X(4) - 8, 78, "best split 4", end), make("rect", { x: 30, y: 102, width: X(4.5225) - 30, height: 14, fill: C.ask, rx: 3 }), words(X(4.5225) + 8, 114, "arrows 4.52")); const b = X(clamp(bound, 2, 9)); svg.append(seg([b, 34], [b, 124], ok ? C.price : C.bad, 3.5), words(b + (b > 390 ? -8 : 8), 46, `${ok ? "bound" : "not proved"} ${bound.toFixed(2)}`, { ...(b > 390 ? end : {}), ...ink(ok ? C.price : C.bad) }));
        svg.append(words(30, 170, "price per friend", big)); y.forEach((v, i) => svg.append(make("rect", { x: 30 + 88 * i, y: 178, width: 78, height: 30, rx: 6, fill: C.price, "fill-opacity": .16 }), words(69 + 88 * i, 198, `${NAMES[i]}: ${v.toFixed(3)}`, mid)));
        svg.append(words(510, 16, "eigenvalues of S", big), axis(510, 720, 120)); e.forEach((v, i) => { const q = v < -1e-3, z = 40 * clamp(v, -1.4, 1.9); svg.append(make("rect", { x: 520 + 40 * i, y: Math.min(120, 120 - z), width: 28, height: Math.max(2, Math.abs(z)), fill: q ? C.bad : C.price }), words(534 + 40 * i, z < 0 ? 134 - z : 114 - z, v.toFixed(2), mid)); });
        say.textContent = !ok ? "One eigenvalue is negative, so these prices prove nothing." : bound < 4.545 ? "The bound has come down to the arrows' score. Neither can move any more: both are the best possible." : "A valid receipt: no split, and no arrows, can score more than the bound. Lower the prices as far as S allows.";
      }
      draw();
    };

    // 5. Through the inside
    views.inside = ({ el }) => {
      let w = 1, cool = .4, mu, trail; const bar = h("div", "bar"); bar.append(button("next step", () => { hop(); draw(); }), button("run", () => { for (let k = 0; k < 60 && 3 * mu > 1e-4; k++) hop(); draw(); }), button("start again", () => { reset(); draw(); })); const [r1, s1] = knob("quarrel A–B", 0, 3, .5, () => w, v => { w = v; reset(); draw(); }, v => v.toFixed(1)), [r2, s2] = knob("μ shrinks to", .1, .8, .1, () => cool, v => { cool = v; reset(); draw(); }, v => `${Math.round(100 * v)}%`), [svg, say] = board(el, 290, bar, box(r1, r2)), X = v => 195 + 150 * v, Y = v => 136 - 112 * v;
      const reset = () => { mu = 3; trail = [[-.1, .5]]; for (let k = 0; k < 2; k++) hop(true); }, hop = first => { let p = trail.at(-1); if (!first) mu *= cool; for (let k = 0; k < 25; k++) { const [q, left] = newton(p, w, mu); p = q; trail.push(p); if (left < .02) break; } };
      reset();
      function draw() {
        s1(); s2(); svg.replaceChildren(); const p = trail.at(-1), low = inner(settle(p, w, mu), w, mu); for (let i = 0; i < 50; i++) for (let j = 0; j < 40; j++) { const x = -1 + (i + .5) / 25, y = -1 + (j + .5) / 20, v = inner([x, y], w, mu); if (isFinite(v)) { const k = Math.floor(Math.sqrt(Math.max(0, v - low) / Math.max(mu, .02)) * 2.2); svg.append(make("rect", { x: X(-1 + i / 25), y: Y(-1 + (j + 1) / 20), width: 6.3, height: 5.9, fill: C.ask, "fill-opacity": Math.max(.04, .5 - .05 * k) })); } }
        const rim = []; for (let k = 0; k <= 60; k++) { const y = -1 + k / 30; rim.push([X(2 * y * y - 1), Y(y)]); } svg.append(line([...rim, rim[0]], "currentColor", 2)); const road = []; for (let k = 0; k <= 60; k++) road.push(settle([0, 0], w, 3 * 10 ** (-k / 14))); svg.append(line(road.map(q => [X(q[0]), Y(q[1])]), C.price, 2.5, { "stroke-dasharray": "5 4" }));
        svg.append(line(trail.map(q => [X(q[0]), Y(q[1])]), C.goal, 1.8)); trail.forEach(q => svg.append(dot([X(q[0]), Y(q[1])], 3.2, C.goal))); svg.append(dot([X(p[0]), Y(p[1])], 7, C.goal, { stroke: "#fff", "stroke-width": 2 })); const g = Math.hypot(w, 2), a = [X(.05), Y(.72)]; svg.append(words(195, 284, "entry AB →", mid), words(20, 14, "entry AC = BC ↑"));
        const value = q => (w * (1 - q[0]) + 2 * (1 - q[1])) / 2, best = value(road.at(-1)), now = value(p); svg.append(words(420, 20, "score of the present point"), words(420, 42, now.toFixed(4), ink(C.goal)), words(420, 72, "bound on what is still missing: ½ · 3 · μ"), words(420, 94, (1.5 * mu).toFixed(4), ink(C.price)), words(420, 124, "really missing"), words(420, 146, Math.max(0, best - now).toFixed(4), big), words(420, 176, "Newton steps so far"), words(420, 198, String(trail.length - 1), big), words(420, 230, "dashed: the central path"), words(420, 248, "blue: low places of the present landscape"));
        say.textContent = 3 * mu <= 1e-4 ? "Done: four digits right, and proved. The walk never touched the edge." : trail.length < 9 ? "μ is large: the walls push the point to the middle. Press “next step” to weaken them." : "Weaker walls let the point come closer to the edge. The bound shrinks with μ.";
      }
      draw();
    };

    // 6. Four uses
    views.uses = ({ el }) => {
      const LIST = ["lowest point", "calm swing", "broken table", "quantum game"]; let kind = LIST[0], v = { "lowest point": 1, "calm swing": 2, "broken table": -.3, "quantum game": 10 }, floor = -5; const [bar, set] = pick(LIST, n => { kind = n; draw(); }), hold = h("div"), [svg, say] = board(el, 270, bar, hold); const K = { "lowest point": [["tilt", -4, 4, .5, () => v[kind], q => { v[kind] = q; draw(); }, q => q.toFixed(1)], ["floor", -9, 1, .05, () => floor, q => { floor = q; draw(); }, q => q.toFixed(2)]], "calm swing": [["stretch of the second rule", 1, 5, .1, () => v[kind], q => { v[kind] = q; draw(); }, q => q.toFixed(1)]], "broken table": [["measured link Y–Z", -1, 1, .1, () => v[kind], q => { v[kind] = Math.round(q * 10) / 10; draw(); }, q => q.toFixed(1)]], "quantum game": [["turn Bob's arrows", 0, 90, 1, () => v[kind], q => { v[kind] = q; draw(); }, q => `${q}°`]] }, memo = {}; let shown, sync;
      const DRAW = {
        "lowest point"() {
          const c = v[kind], P = x => x ** 4 - 3 * x * x + c * x, [t, Q] = memo["p" + c] ??= floorOf(-3, c), X = x => 200 + 78 * x, Y = q => 150 - 12 * q, ok = floor <= t + .003; svg.append(axis(20, 390, 150), make("rect", { x: 20, y: Y(floor), width: 370, height: Math.max(0, 262 - Y(floor)), fill: ok ? C.price : C.bad, "fill-opacity": .16 }), line([[20, Y(floor)], [390, Y(floor)]], ok ? C.price : C.bad, 3), line(Array.from({ length: 121 }, (_, i) => -2.3 + i * 4.6 / 120).map(x => [X(x), Y(P(x))]).filter(q => q[1] > 14), C.ask, 3)); svg.append(words(30, 14, `p(x) = x⁴ − 3x² ${c < 0 ? "−" : "+"} ${Math.abs(c).toFixed(1)}x`, big), words(430, 20, "highest floor found by the SDP"), words(430, 42, t.toFixed(4), ink(C.price)), words(430, 78, "its matrix Q, for (1, x, x²)")); table(svg, 442, 106, Q, () => C.ask, 62); svg.append(words(430, 196, "p(x) − floor = (1, x, x²) Q (1, x, x²)ᵀ"), words(430, 216, "Q never goes negative, so neither"), words(430, 234, "does p(x) − floor."));
          say.textContent = ok ? floor > t - .06 ? "The floor touches the curve: this is the lowest point, found without searching along x." : "This floor is safe. Push it up until it touches the curve." : "The curve breaks through the floor, so no matrix Q exists for it.";
        },
        "calm swing"() {
          const r = v[kind], A = [[[-.4, 1], [-1, -.4]], [[-.4, r], [-1 / r, -.4]]], [s, P] = memo["s" + r] ??= calm(...A), ok = s < -1e-4, X = q => 190 + 88 * q, Y = q => 134 - 88 * q, go = (M, x) => [M[0][0] * x[0] + M[0][1] * x[1], M[1][0] * x[0] + M[1][1] * x[1]]; svg.append(make("rect", { x: 20, y: 4, width: 340, height: 260, rx: 8, class: "slot" })); let x = [.95, 0], T = [x], last = 0, B = [], use = -1; for (let k = 0; k < 6000; k++) { const u = A.map(M => go(M, x)).map(q => (q[0] * x[0] + q[1] * x[1]) / Math.abs(q[0] * x[1] - q[1] * x[0])), m = u[1] > u[0] + 1e-9 ? 1 : 0; if (m !== use) { if (B.length > 1) svg.append(line(B.map(q => [X(q[0]), Y(q[1])]), use ? C.goal : C.ask, 2.2)); B = [x]; use = m; } const d = go(A[m], x); x = [x[0] + .002 * d[0], x[1] + .002 * d[1]]; if (k % 8 === 0) B.push(x); if (Math.hypot(...x) > 1.6 || Math.hypot(...x) < .01) break; } svg.append(line(B.filter(q => Math.abs(q[0]) < 1.9 && Math.abs(q[1]) < 1.45).map(q => [X(q[0]), Y(q[1])]), use ? C.goal : C.ask, 2.2));
          const L = .9 * P[0][0], ring = f => Array.from({ length: 91 }, (_, i) => { const a = i * Math.PI / 45, c = [Math.cos(a), Math.sin(a)], q = Math.sqrt(f * L / (P[0][0] * c[0] ** 2 + 2 * P[0][1] * c[0] * c[1] + P[1][1] * c[1] ** 2)); return [X(q * c[0]), Y(q * c[1])]; }); if (ok) [1, .45, .15].forEach(f => svg.append(line(ring(f), C.price, 1.6, { "stroke-dasharray": "5 4" }))); svg.append(dot([X(.95), Y(0)], 5, C.ask)); svg.append(words(390, 24, "A swing follows two rules, blue and orange,", {}), words(390, 42, "and someone switches between them at"), words(390, 60, "the worst moments. Does it calm down?"), words(390, 96, "one energy P that falls under both rules"), words(390, 118, ok ? "found" : "does not exist", ink(ok ? C.price : C.bad)));
          if (ok) table(svg, 402, 152, P, () => C.price); else svg.append(words(390, 150, Math.hypot(...x) > 1.2 ? "and this swing really runs away" : "but this swing still calms down")); svg.append(words(390, 220, `slowest fall of the energy: ${ok ? (-s).toFixed(3) : "none"}`)); say.textContent = ok ? "Every crossing of a dashed ring goes inwards, however the rules are switched. That is a proof, not a test." : Math.hypot(...x) > 1.2 ? "The rules differ too much: bad switching drives the swing outwards." : "No shared energy of this simple kind. The swing is calm anyway: the SDP can say “proved”, but here not “false”.";
        },
        "broken table"() {
          const c = v[kind], T = [[1, .9, .9], [.9, 1, c], [.9, c, 1]], M = mend(T), [e, E] = eigen(T), bad = e[0] < -1e-6, N = "XYZ"; [[T, "measured", 30], [M, "nearest possible", 270]].forEach(([m, name, x], q) => { svg.append(words(x, 18, name, big)); m.forEach((r, i) => { svg.append(words(x + 6, 62 + 52 * i, N[i]), words(x + 48 + 56 * i, 36, N[i], mid)); r.forEach((u, j) => svg.append(make("rect", { x: x + 22 + 56 * j, y: 42 + 52 * i, width: 52, height: 48, rx: 4, fill: u < 0 ? C.goal : C.ask, "fill-opacity": .1 + .5 * Math.abs(u) }), words(x + 48 + 56 * j, 71 + 52 * i, u.toFixed(2), { ...mid, class: "big" }))); }); });
          const w = E[0].map(u => u / Math.max(...E[0].map(Math.abs))); svg.append(words(500, 18, "risk² of the mix", big), words(500, 40, N.split("").map((n, i) => `${w[i].toFixed(1)} ${n}`).join(", "))); const val = m => w.reduce((s, a, i) => s + w.reduce((u, b, j) => u + a * b * m[i][j], 0), 0); [["measured", T], ["repaired", M]].forEach(([n, m], i) => { const q = val(m); svg.append(words(500, 84 + 54 * i, n), words(500, 106 + 54 * i, Math.abs(q) < .005 ? "0.00" : q.toFixed(2), ink(q < -1e-6 ? C.bad : C.ask))); }); svg.append(words(30, 232, "X moves with Y, and X moves with Z. Then Y and Z can't move against each other."), words(30, 252, "Invented prices X, Y and Z, whose links were measured on different days."));
          say.textContent = bad ? "The measured table is impossible: one mix would have a negative risk². The repaired table is the closest one that can exist." : "This table is possible, so nothing needs repair.";
        },
        "quantum game"() {
          const d = v[kind] * Math.PI / 180, O = [150, 134], R = 96, S = [["a", 0, C.ask], ["a′", Math.PI / 2, C.ask], ["b", d, C.goal], ["b′", -d, C.goal]], val = 2 * (Math.cos(d) + Math.sin(d)); svg.append(make("circle", { cx: O[0], cy: O[1], r: R, class: "slot" })); S.forEach(([n, a, f]) => { const p = [O[0] + R * Math.cos(a), O[1] - R * Math.sin(a)]; svg.append(seg(O, p, f, 3.5), dot(p, 5, f), words(O[0] + (R + 18) * Math.cos(a) + (v[kind] > 80 && n === "b" ? 18 : 0), O[1] + 5 - (R + 18) * Math.sin(a) + (v[kind] < 9 ? n === "b" ? -16 : n === "b′" ? 16 : 0 : 0), n, { ...mid, class: "big" })); });
          const Y = q => 330 + 105 * q; svg.append(words(330, 24, "S = a·b + a·b′ + a′·b − a′·b′", big), axis(330, 710, 120)); [0, 1, 2, 3].forEach(q => svg.append(words(Y(q), 138, q, mid))); svg.append(make("rect", { x: 330, y: 92, width: Math.max(0, Y(val) - 330), height: 22, rx: 3, fill: C.ask }), seg([Y(2), 60], [Y(2), 124], TEAM[0], 3), words(Y(2) - 6, 72, "ordinary world: 2", end), seg([Y(2.8284), 60], [Y(2.8284), 124], C.price, 3), words(Y(2.8284) + 6, 72, "2.828"), words(330, 176, `now: ${val.toFixed(3)}`, big), words(330, 204, "Alice and Bob each get one of two questions and"), words(330, 222, "answer +1 or −1 without talking. a·b is how often"), words(330, 240, "their answers agree, minus how often they differ."));
          say.textContent = Math.abs(v[kind] - 45) < 1.5 ? "The top: 2√2 = 2.828. The SDP proves that no quantum trick can do better." : val > 2.001 ? "More than 2: no plan agreed in advance can do this, but shared quantum particles can. Find the top." : "With ±1 answers fixed in advance, S is never above 2.";
        },
      };
      function draw() { set(kind); if (shown !== kind) { shown = kind; const k = K[kind].map(q => knob(...q)); sync = () => k.forEach(q => q[1]()); hold.replaceChildren(box(...k.map(q => q[0]))); } sync(); svg.replaceChildren(); DRAW[kind](); }
      draw();
    };

    // 6a. Fill in the numbers that nobody asked for
    views.fill = ({ el }) => {
      const KIND = ["chain of three", "ring of four"]; let kind = KIND[0], ab = .8, bc = .6, ac = -.3, v = .6, g = [.2, -.4]; const [bar, set] = pick(KIND, k => { kind = k; draw(); }), hold = h("div"), [svg, say] = board(el, 250, bar, hold); let shown, sync = () => 0;
      const cells = (M, x0, y0, s, names, col) => M.forEach((r, i) => { svg.append(words(x0 - 10, y0 + s * i + s / 2 + 5, names[i], end), words(x0 + s * i + s / 2, y0 - 6, names[i], mid)); r.forEach((u, j) => { const free = col(i, j); svg.append(make("rect", { x: x0 + s * j + 1.5, y: y0 + s * i + 1.5, width: s - 3, height: s - 3, rx: 4, fill: free ? C.goal : i === j ? C.grey : C.ask, "fill-opacity": .22 }), words(x0 + s * j + s / 2, y0 + s * i + s / 2 + 5, u.toFixed(2), { ...mid, ...ink(free ? C.goal : i === j ? C.grey : C.ask) })); }); });
      const DRAW = {
        [KIND[0]]() {
          const M = [[1, ab, ac], [ab, 1, bc], [ac, bc, 1]], r = Math.sqrt((1 - ab * ab) * (1 - bc * bc)), lo = ab * bc - r, hi = ab * bc + r, ok = ac >= lo - 1e-9 && ac <= hi + 1e-9, X = q => 500 + 190 * q; cells(M, 60, 40, 56, "ABC", (i, j) => i + j === 2 && i !== j); svg.append(words(310, 30, "which A–C are possible?", big), axis(310, 690, 110), make("rect", { x: X(lo), y: 96, width: Math.max(3, X(hi) - X(lo)), height: 28, rx: 4, fill: C.price, "fill-opacity": .4 })); [-1, 0, 1].forEach(q => svg.append(words(X(q), 144, q, mid))); const t = dot([X(ac), 110], 10, ok ? C.goal : C.bad, { stroke: "#fff", "stroke-width": 2 }); svg.append(grab(svg, t, "guess for A–C", x => { ac = clamp((x - 500) / 190, -1, 1); draw(); }, dx => { ac = clamp(ac + .05 * dx, -1, 1); draw(); }), seg([X(ab * bc), 88], [X(ab * bc), 132], C.price, 2), words(X(ab * bc), 82, "AB · BC", mid)); svg.append(words(310, 180, "A and C don't quarrel, so the score never looks at A–C."), words(310, 200, "lowest eigenvalue of the whole table"), words(310, 222, lowest(M).toFixed(2), ink(ok ? C.ask : C.bad)));
          say.textContent = ok ? "This guess works. Change A–B and B–C: is there ever no room at all?" : "This guess breaks the wall. Drag the dot into the purple part.";
        },
        [KIND[1]]() {
          const T = (p, q) => [[1, v, p, -v], [v, 1, v, q], [p, v, 1, v], [-v, q, v, 1]], n = 34, S = 5.6, X = q => 500 + 95 * q, Y = q => 122 - 95 * q; let any = false; cells(T(...g), 50, 34, 48, "ABCD", (i, j) => Math.abs(i - j) === 2); svg.append(make("rect", { x: X(-1), y: Y(1), width: 190, height: 190, class: "slot" })); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const p = -1 + (2 * i + 1) / n, q = -1 + (2 * j + 1) / n; if (lowest(T(p, q)) >= -.004) { any = true; svg.append(make("rect", { x: X(p) - S / 2, y: Y(q) - S / 2, width: S, height: S, fill: C.price, "fill-opacity": .55 })); } }
          const ok = lowest(T(...g)) >= -1e-6, put = (p, q) => { g = [clamp(p, -1, 1), clamp(q, -1, 1)]; draw(); }, t = dot([X(g[0]), Y(g[1])], 9, ok ? C.goal : C.bad, { stroke: "#fff", "stroke-width": 2 }); svg.append(grab(svg, t, "guess for A–C and B–D", (x, y) => put((x - 500) / 95, (122 - y) / 95), (x, y) => put(g[0] + .05 * x, g[1] - .05 * y)), words(500, 18, "possible pairs of guesses", { ...mid, class: "big" }), words(500, 236, "A–C →", mid), words(396, 40, "B–D ↑", end), words(610, 90, "each pair alone"), words(610, 110, "is fine", ink(C.ask)));
          say.textContent = any ? ok ? "This pair of guesses works. Now make the four links stronger." : "Drag the dot into the purple part." : "No guess works, although every pair alone is fine. In a ring without a shortcut, small walls are not enough.";
        },
      }, K = { [KIND[0]]: [["A–B", -1, 1, .1, () => ab, q => { ab = q; draw(); }, q => q.toFixed(1)], ["B–C", -1, 1, .1, () => bc, q => { bc = q; draw(); }, q => q.toFixed(1)]], [KIND[1]]: [["A–B, B–C, C–D (and minus D–A)", 0, 1, .05, () => v, q => { v = q; draw(); }, q => q.toFixed(2)]] };
      function draw() { set(kind); if (shown !== kind) { shown = kind; const k = K[kind].map(q => knob(...q)); sync = () => k.forEach(q => q[1]()); hold.replaceChildren(box(...k.map(q => q[0]))); } sync(); svg.replaceChildren(); DRAW[kind](); }
      draw();
    };

    // 6b. Friends leave one by one
    views.leave = ({ el }) => {
      const L9 = "ABCDEFGHI", ringAt = i => [135 + 105 * Math.sin(2 * Math.PI * i / 9), 140 - 105 * Math.cos(2 * Math.PI * i / 9)], NET = { ring: ["AB BC CD DE EF FG GH HI AI", ringAt], grid: ["AB BC DE EF GH HI AD DG BE EH CF FI", i => [45 + 90 * (i % 3), 50 + 90 * Math.floor(i / 3)]], star: ["AB AC AD AE AF AG AH AI", i => i ? [135 + 105 * Math.cos(Math.PI * i / 4), 140 + 105 * Math.sin(Math.PI * i / 4)] : [135, 140]], "everybody": [[...L9].flatMap((a, i) => [...L9].slice(i + 1).map(b => a + b)).join(" "), ringAt] }; let kind = "ring", near, gone, extra, groups, edges;
      const reset = () => { near = Array.from({ length: 9 }, () => new Set()); edges = NET[kind][0].split(" ").map(q => [...q].map(c => L9.indexOf(c))); edges.forEach(([i, j]) => { near[i].add(j); near[j].add(i); }); gone = []; extra = []; groups = []; }, out = i => { const N = [...near[i]]; N.forEach((a, k) => { near[a].delete(i); N.slice(k + 1).forEach(b => { if (!near[a].has(b)) { near[a].add(b); near[b].add(a); extra.push([a, b]); } }); }); gone.push(i); const G = [i, ...N].sort((a, b) => a - b); if (!groups.some(g => G.every(q => g.includes(q)))) groups.push(G); near[i] = new Set(); };
      const [bar, set] = pick(Object.keys(NET), k => { kind = k; reset(); draw(); }), more = h("div", "bar"), [svg, say] = board(el, 290, bar, more); more.append(button("start again", () => { reset(); draw(); }), button("fewest neighbours first", () => { reset(); while (gone.length < 9) out([...Array(9).keys()].filter(i => !gone.includes(i)).sort((a, b) => near[a].size - near[b].size)[0]); draw(); })); reset();
      function draw() {
        set(kind); svg.replaceChildren(); const at = NET[kind][1], left = i => !gone.includes(i), fade = (i, j) => left(i) && left(j) ? 1 : .22; edges.forEach(([i, j]) => svg.append(seg(at(i), at(j), C.ask, 2.5, { opacity: fade(i, j) }))); extra.forEach(([i, j]) => svg.append(seg(at(i), at(j), C.goal, 2.5, { "stroke-dasharray": "6 4", opacity: fade(i, j) })));
        [...L9].forEach((c, i) => { const p = at(i), q = dot(p, 15, left(i) ? C.ask : C.grey, { stroke: "#fff", "stroke-width": 1.5, opacity: left(i) ? 1 : .35 }); if (left(i)) { q.style.cursor = "pointer"; q.setAttribute("tabindex", 0); q.setAttribute("role", "button"); q.setAttribute("aria-label", `${c} leaves`); const act = () => { out(i); draw(); }; q.addEventListener("click", act); q.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); } }); } svg.append(q, words(p[0], p[1] + 5, c, { ...mid, class: "tag" })); });
        const s = 21, x0 = 310, y0 = 52, has = (E, i, j) => E.some(([a, b]) => a === i && b === j || a === j && b === i); svg.append(words(x0, 20, "entries that matter", big)); for (let i = 0; i < 9; i++) { svg.append(words(x0 + s * i + 10, y0 - 6, L9[i], mid), words(x0 - 6, y0 + s * i + 15, L9[i], end)); for (let j = 0; j < 9; j++) { const e = i === j || has(edges, i, j), f = !e && has(extra, i, j); svg.append(make("rect", { x: x0 + s * j, y: y0 + s * i, width: s - 2, height: s - 2, rx: 2, fill: e ? C.ask : f ? C.goal : C.grey, "fill-opacity": e || f ? .8 : .12 })); } }
        svg.append(words(x0, 262, "blue: the problem uses it"), words(x0, 279, "orange: a shortcut you had to add")); const wide = Math.max(0, ...groups.map(g => g.length)), work = sum(groups.map(g => g.length ** 3)); svg.append(words(545, 20, "small walls so far", big)); groups.slice(0, 8).forEach((g, k) => svg.append(words(545, 44 + 18 * k, g.map(i => L9[i]).join(" "), ink(C.price)))); svg.append(words(545, 212, `largest wall: ${wide || "–"} (was 9)`, big), words(545, 238, `rough work: ${work || "–"} of ${9 ** 3}`, big), words(545, 256, "counting size³ per wall"));
        const best = { ring: 3, grid: 4, star: 2, everybody: 9 }[kind]; say.textContent = !gone.length ? "Click a friend to send them home. Their neighbours must then all be joined." : gone.length < 9 ? `${9 - gone.length} still here. Send home whoever leaves the smallest group behind.` : wide === best ? kind === "everybody" ? "No zeros, no saving: one wall with all nine." : `Largest wall: ${best}. No order can do better here.` : `Largest wall: ${wide}. Another order reaches ${best}.`;
      }
      draw();
    };

    // 8. A floor under a landscape
    views.land = ({ el }) => {
      const KIND = ["valleys", "Motzkin", "Motzkin with helper"]; let kind = KIND[0], a = 1, b = 1, floor = { "valleys": -11, "Motzkin": -1, "Motzkin with helper": -1 }, yaw = .5, tilt = .75, keep = {}; const [bar, set] = pick(KIND, k => { kind = k; draw(); }), hold = h("div"), [svg, say] = board(el, 310, bar, hold); let shown, sync = () => 0, held = null; svg.style.touchAction = "none"; svg.addEventListener("pointerdown", e => { held = [e.clientX, e.clientY, yaw, tilt]; }); window.addEventListener("pointermove", e => { if (!held) return; yaw = held[2] - (e.clientX - held[0]) / 120; tilt = clamp(held[3] + (e.clientY - held[1]) / 150, .15, 1.5); draw(); }); window.addEventListener("pointerup", () => { held = null; });
      const lift = q => { floor[kind] = q; draw(); }, two = q => q.toFixed(2), K = { "valleys": [["floor", -15, -2, .05, () => floor[kind], lift, two], ["mix", -3, 3, .5, () => a, q => { a = q; draw(); }, q => q.toFixed(1)], ["tilt", -3, 3, .5, () => b, q => { b = q; draw(); }, q => q.toFixed(1)]], "Motzkin": [["floor", -2, .5, .05, () => floor[kind], lift, two]], "Motzkin with helper": [["floor", -2, .5, .05, () => floor[kind], lift, two]] };
      function draw() {
        set(kind); if (shown !== kind) { shown = kind; const k = K[kind].map(q => knob(...q)); sync = () => k.forEach(q => q[1]()); hold.replaceChildren(box(...k.map(q => q[0]))); } sync(); svg.replaceChildren(); const hills = kind === KIND[0], R = hills ? 2.2 : 1.6, top = hills ? 3 : 2.5, low = hills ? -15 : -2, tall = 1.5 / (top - low), P = hills ? (x, y) => x ** 4 + y ** 4 - 3 * x * x - 3 * y * y + a * x * y + b * x : (x, y) => x ** 4 * y * y + x * x * y ** 4 - 3 * x * x * y * y + 1, t = floor[kind];
        const [best, spot, spread] = hills ? keep[a + "," + b] ??= landFloor([[4, 0, 1], [0, 4, 1], [2, 0, -3], [0, 2, -3], [1, 1, a], [1, 0, b]]) : [0, null, 1], at = (x, y, z) => { const u = x / R, v = y / R, c = Math.cos(yaw), s = Math.sin(yaw), p = u * c + v * s, q = -u * s + v * c, w = (z - low) * tall - .75; return [195 + 104 * p, 146 - 104 * (w * Math.cos(tilt) + q * Math.sin(tilt)), q * Math.cos(tilt) - w * Math.sin(tilt)]; };
        const n = 34, quads = []; let dips = false; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const c = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]].map(([p, q]) => { const x = -R + 2 * R * p / n, y = -R + 2 * R * q / n; return [x, y, P(x, y)]; }), z = mean(c.map(q => q[2])); if (z > top) continue; const bad = z < t; dips ||= bad; const V = c.map(q => at(q[0], q[1], Math.min(q[2], top + .5))); quads.push([mean(V.map(q => q[2])), V, bad, (z - low) / (top - low)]); }
        const plane = [[-R, -R], [R, -R], [R, R], [-R, R]].map(([x, y]) => at(x, y, t).slice(0, 2)), works = t <= best + .003; svg.append(make("polygon", { points: path(plane), fill: works ? C.price : C.bad, "fill-opacity": .18, stroke: works ? C.price : C.bad, "stroke-width": 1.5 })); quads.sort((p, q) => q[0] - p[0]).forEach(([, V, bad, z]) => svg.append(make("polygon", { points: path(V.map(q => q.slice(0, 2))), fill: bad ? C.bad : C.ask, "fill-opacity": bad ? .85 : clamp(.85 - .6 * z, .2, .85), stroke: "#fff", "stroke-width": .3 })));
        if (hills && spread < .02) { const q = at(spot[0], spot[1], P(...spot)); svg.append(dot(q, 6, C.goal, { stroke: "#fff", "stroke-width": 2 })); } svg.append(words(12, 306, "drag to turn"));
        const T = (y, s, o = {}) => svg.append(words(410, y, s, o)); T(20, "highest floor found by the SDP"); if (kind === KIND[1]) T(42, "none, at any height", ink(C.bad)); else T(42, hills ? best.toFixed(3) : "0.000", ink(C.price)); T(74, "table Q"); T(96, hills ? "6 × 6, for 1, x, y, x², xy, y²" : kind === KIND[1] ? "10 × 10, up to degree 3" : "15 × 15, up to degree 4", big);
        if (hills) { T(128, "lowest place, read from the receipt S"); T(150, spread < .02 ? `x = ${two(spot[0])}, y = ${two(spot[1])}` : "several places tie", ink(C.goal)); T(182, `p = x⁴ + y⁴ − 3x² − 3y² ${a < 0 ? "−" : "+"} ${Math.abs(a).toFixed(1)}xy ${b < 0 ? "−" : "+"} ${Math.abs(b).toFixed(1)}x`); } else { T(128, "M = x⁴y² + x²y⁴ − 3x²y² + 1", big); if (kind === KIND[2]) { T(156, "(1 + x² + y²) · (M − floor) is a sum of squares."); T(174, "The helper is never negative, so M − floor isn't either."); } else { T(156, "M touches 0 at four places, and never goes below."); T(174, "But M − floor is no sum of squares, for any floor."); } }
        say.textContent = dips || t > best + .003 ? "The landscape breaks through the floor (red)." : kind === KIND[1] ? "The floor is safe, as you can see. But no table Q proves it. Switch to the helper." : t > best - .06 ? hills ? "The floor touches the deepest place." : "The floor touches all four deepest places." : "This floor is safe. Push it up until it touches.";
      }
      draw();
    };

    // 9. Several valleys tie
    views.tie = ({ el }) => {
      const HOW = ["read the average", "read all at once", "use a magnet"]; let how = HOW[0], a = 1, b = 0, c = [-.4, 1.2]; const keep = {}, [bar, set] = pick(HOW, k => { how = k; draw(); }), [r1, s1] = knob("mix", -3, 3, .5, () => a, q => { a = q; draw(); }, q => q.toFixed(1)), [r2, s2] = knob("tilt", -1, 1, .5, () => b, q => { b = q; draw(); }, q => q.toFixed(1)), [svg, say] = board(el, 290, bar, box(r1, r2)), X = q => 145 + 58 * q, Y = q => 140 - 58 * q, two = q => (Math.abs(q) < .005 ? 0 : q).toFixed(2);
      function draw() {
        set(how); s1(); s2(); svg.replaceChildren(); const P = (x, y) => x ** 4 + y ** 4 - 3 * x * x - 3 * y * y + a * x * y + b * x, base = [[4, 0, 1], [0, 4, 1], [2, 0, -3], [0, 2, -3], [1, 1, a], [1, 0, b]], [t, avg, , S] = keep[a + "," + b] ??= landFloor(base), n = 42, w = 4.2 / n;
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const x = -2.1 + (i + .5) * w, y = -2.1 + (j + .5) * w; svg.append(make("rect", { x: X(x - w / 2), y: Y(y + w / 2), width: 58 * w + .3, height: 58 * w + .3, fill: C.ask, "fill-opacity": clamp(.9 - Math.sqrt(Math.max(0, P(x, y) - t)) * .27, .03, .9) })); } svg.append(words(145, 284, "map of p: the darker, the deeper", mid));
        const e = eigen(S)[0].reverse(), count = e.filter(q => q > 1e-2).length, T = (y, s, o = {}) => svg.append(words(320, y, s, o)); T(20, "eigenvalues of the receipt S", big); e.forEach((q, i) => { const H = Math.max(1.5, 3.2 * Math.min(q, 18)); svg.append(make("rect", { x: 325 + 44 * i, y: 96 - H, width: 30, height: H, fill: C.price, "fill-opacity": q > 1e-2 ? .9 : .3 }), words(340 + 44 * i, 112, two(q), mid)); }); T(134, `not zero: ${count}, so ${count === 1 ? "one valley" : `${count} valleys tie`}`);
        if (how === HOW[0]) { const h = P(...avg) - t, ok = h < 1e-3, p = [X(avg[0]), Y(avg[1])]; svg.append(dot(p, 8, ok ? C.price : C.bad, { stroke: "#fff", "stroke-width": 2 })); T(170, "place in the first row of S"); T(192, `x = ${two(avg[0])}, y = ${two(avg[1])}`, ink(ok ? C.price : C.bad)); T(222, "height above the floor there"); T(244, two(h), ink(ok ? C.price : C.bad)); say.textContent = ok ? "Only one valley, so its place can be read directly." : "The receipt gives the average of all valleys, and that place is no valley. Try the other two ways."; }
        if (how === HOW[1]) { const Z = allValleys(S), good = Z.every(q => P(...q) - t < 1e-3); Z.forEach(q => svg.append(dot([X(q[0]), Y(q[1])], 8, good ? C.price : C.bad, { stroke: "#fff", "stroke-width": 2 }))); T(170, "places found, and their height above the floor"); Z.forEach((q, i) => T(192 + 22 * i, `(${two(q[0])}, ${two(q[1])}): ${two(P(...q) - t)}`, ink(good ? C.price : C.bad))); say.textContent = good ? "Every place found lies on the floor, so each one is a lowest place." : "Four valleys are too many for this small receipt. The check shows it: these places are above the floor."; }
        if (how === HOW[2]) { const E = .02, [, s, d] = landFloor([[4, 0, 1], [0, 4, 1], [2, 0, E - 3], [0, 2, E - 3], [1, 1, a], [1, 0, b - 2 * E * c[0]], [0, 1, -2 * E * c[1]], [0, 0, E * (c[0] ** 2 + c[1] ** 2)]]), m = [X(c[0]), Y(c[1])], one = d < .02, q = [X(s[0]), Y(s[1])], put = (x, y) => { c = [clamp(x, -2, 2), clamp(y, -2, 2)]; draw(); }; if (one) svg.append(seg(m, q, C.goal, 2, { "stroke-dasharray": "5 4" }), dot(q, 8, C.price, { stroke: "#fff", "stroke-width": 2 })); svg.append(grab(svg, dot(m, 10, C.goal, { stroke: "#fff", "stroke-width": 2 }), "magnet", (x, y) => put((x - 145) / 58, (140 - y) / 58), (x, y) => put(c[0] + .1 * x, c[1] - .1 * y))); T(170, "place found with the magnet"); T(192, one ? `x = ${two(s[0])}, y = ${two(s[1])}` : "still a tie", ink(one ? C.price : C.bad)); T(222, "height above the floor there"); T(244, one ? (P(...s) - t).toFixed(4) : "–", ink(C.price)); say.textContent = one ? "The weak magnet picks the nearest valley. Drag it to visit the others." : "The magnet is equally far from two valleys. Move it a little."; }
      }
      draw();
    };

    // 10. Five cones, one algorithm
    views.cone = ({ el }) => {
      let kind = "ice cream", way = 40, k = .5, a = .7, yaw = .7, held = null; const rims = {}, [bar, set] = pick(Object.keys(CONES), q => { kind = q; draw(); }), [r1, s1] = knob("goal direction", 0, 350, 10, () => way, v => { way = v; draw(); }, v => `${v}°`), [r2, s2] = knob("weaken the wall", 0, 4, .25, () => k, v => { k = v; draw(); }, () => `μ = ${(3 * 10 ** -k).toPrecision(2).replace(/e.*/, "")}`), [r3, s3] = knob("power α", .1, .9, .1, () => a, v => { a = Math.round(v * 10) / 10; draw(); }, v => v.toFixed(1)), [svg, say] = board(el, 300, bar, box(r1, r2, r3)); svg.style.touchAction = "none"; svg.addEventListener("pointerdown", e => { held = [e.clientX, yaw]; }); window.addEventListener("pointermove", e => { if (held) { yaw = held[1] - (e.clientX - held[0]) / 110; draw(); } }); window.addEventListener("pointerup", () => { held = null; });
      const SAY = { "no negatives": ["x ≥ 0, y ≥ 0, z ≥ 0", "Flat walls and sharp corners: linear programming."], "ice cream": ["length of (x, y) ≤ z", "One round wall, whatever the number of dimensions."], "2 × 2 tables": ["a·c ≥ b²; a, c ≥ 0", "The ice cream cone again, only tilted. From 3 × 3 tables on, new shapes appear."], "exponential": ["y · exp(x/y) ≤ z", "For logarithms and exponentials. Its edge is curved on one side and has a corner."], "power": ["|x| ≤ yᵅ · z¹⁻ᵅ", "For powers such as x¹·⁵. At α = 0.5 it is an ice cream cone; other values lean to one side."] };
      function draw() {
        set(kind); s1(); s2(); s3(); r3.style.visibility = kind === "power" ? "visible" : "hidden"; svg.replaceChildren(); const K = CONES[kind], R = rims[kind + a] ??= rimOf(K, a, 2160), D = R.filter((_, i) => i % 20 === 0).map(s => place(K, s)), size = Math.max(...D.map(p => Math.hypot(...p))), view = p => { const c = Math.cos(yaw), s = Math.sin(yaw), u = p[0] * c + p[1] * s, q = -p[0] * s + p[1] * c, w = p[2]; return [150 + 150 * u / size, 215 - 150 * (w * .93 + q * .36) / size, q * .93 - w * .36]; }, O = view([0, 0, 0]);
        const names = kind === "2 × 2 tables" ? "abc" : "xyz"; [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((d, i) => { const p = view(d.map(v => .75 * v * size)); svg.append(seg(O, p, C.grey, 1.2), words(p[0] + 5, p[1] - 3, names[i])); });
        D.map((p, i) => { const q = D[(i + 1) % D.length], A = view(p), B = view(q); return [A[2] + B[2], [O, A, B]]; }).sort((p, q) => q[0] - p[0]).forEach(([, T], i, all) => svg.append(make("polygon", { points: path(T.map(q => q.slice(0, 2))), fill: C.ask, "fill-opacity": .1 + .3 * i / all.length, stroke: C.ask, "stroke-opacity": .25, "stroke-width": .5 }))); svg.append(make("polygon", { points: path(D.map(p => view(p).slice(0, 2))), fill: C.goal, "fill-opacity": .14, stroke: C.goal, "stroke-width": 2 }), words(150, 296, "the cone, cut by a flat rule", mid));
        const ux = R.map(r => r[0]), uy = R.map(r => r[1]), cx = (Math.min(...ux) + Math.max(...ux)) / 2, cy = (Math.min(...uy) + Math.max(...uy)) / 2, z = 90 / Math.max(Math.max(...ux) - cx, Math.max(...uy) - cy), at = s => [430 + z * (s[0] - cx), 148 - z * (s[1] - cy)], rad = way * Math.PI / 180, up = [Math.cos(rad), Math.sin(rad)], down = up.map(v => -v), mu = 3 * 10 ** -k; svg.append(make("polygon", { points: path(R.map(at)), fill: C.ask, "fill-opacity": .16, stroke: "currentColor", "stroke-width": 2 }), words(430, 14, "the cut, seen from above", { ...mid, class: "big" }));
        let s = [0, 0], now, gap; const road = []; for (let i = 0; i <= 32; i++) { s = rest(K, a, down, 3 * 10 ** (-i / 8), s); road.push(at(s)); if (Math.abs(i / 8 - k) < .01) now = s; } const best = Math.max(...R.map(r => r[0] * up[0] + r[1] * up[1])); gap = Math.max(0, best - now[0] * up[0] - now[1] * up[1]); svg.append(line(road, C.price, 2.5, { "stroke-dasharray": "5 4" }), dot(at(now), 8, C.goal, { stroke: "#fff", "stroke-width": 2 })); const q0 = [430 + 100 * up[0], 148 - 100 * up[1]], q1 = [430 + 122 * up[0], 148 - 122 * up[1]], sd = [-up[1], up[0]]; svg.append(make("path", { d: `M${q0}L${q1}M${q1}L${q1[0] - 9 * up[0] + 6 * sd[0]} ${q1[1] + 9 * up[1] - 6 * sd[1]}M${q1}L${q1[0] - 9 * up[0] - 6 * sd[0]} ${q1[1] + 9 * up[1] + 6 * sd[1]}`, stroke: C.goal, "stroke-width": 3, fill: "none" }));
        const T = (y, t, o = {}) => svg.append(words(572, y, t, o)); T(40, "the wall"); T(60, SAY[kind][0], big); T(94, "ν of this wall"); T(116, String(K.nu), ink(C.price)); T(148, "bound on the gap, ν · μ"); T(170, (K.nu * mu).toPrecision(3), ink(C.price)); T(202, "real gap"); T(224, gap < 5e-5 ? "0.0000" : gap.toFixed(4), ink(C.goal)); say.textContent = SAY[kind][1];
      }
      draw();
    };

    // 11a. One whole-number unknown: x and a separate number X for its square
    views.whole = ({ el }) => {
      let c = 1.35, on = "off"; const [bar, set] = pick(["off", "on"], k => { on = k; draw(); }), [svg, say] = board(el, 300, bar), px = x => 60 + 110 * x, py = q => 60 - 82 * q, view = (x, X) => [px(x), py(X - 3 * x)]; bar.prepend(h("span", "", "whole-number rules "));
      const put = v => { c = clamp(Math.round(v * 20) / 20, 0, 3); draw(); };
      function draw() {
        set(on); svg.replaceChildren(); const rules = on === "on", bowl = Array.from({ length: 61 }, (_, i) => view(i / 20, (i / 20) ** 2)), pts = [0, 1, 2, 3].map(k => view(k, k * k)), edge = rules ? pts : bowl;
        svg.append(make("polygon", { points: path([...edge, [px(3), 12], [px(0), 12]]), fill: C.ask, "fill-opacity": .16 }), line(bowl, C.grey, 1.5, rules ? { "stroke-dasharray": "4 4" } : {})); if (rules) svg.append(line(pts, C.ask, 3)); else svg.append(line(bowl, C.ask, 3));
        const low = Math.floor(c), tie = rules && Math.abs(c - low - .5) < 1e-9, x = rules ? Math.round(c) : c, X = x * x, at = view(x, X), value = X - 2 * c * x + c * c, L = q => py((2 * c - 3) * q + X - 2 * c * x);
        svg.append(seg([px(-.25), L(-.25)], [px(3.25), L(3.25)], C.goal, 1.5, { "stroke-dasharray": "6 4" })); pts.forEach((p, k) => svg.append(dot(p, 5, C.good))); svg.append(axis(px(0) - 20, px(3) + 20, 272)); [0, 1, 2, 3].forEach(k => svg.append(words(px(k), 290, k, mid))); if (tie) svg.append(seg(view(low, low * low), view(low + 1, (low + 1) ** 2), C.price, 6));
        else svg.append(dot(at, 9, C.price, { stroke: "#fff", "stroke-width": 2 })); svg.append(grab(svg, dot([px(c), 272], 10, C.goal, { stroke: "#fff", "stroke-width": 2 }), "target", q => put((q - 60) / 110), q => put(c + .05 * Math.sign(q))));
        const T = (y, t, o = {}) => svg.append(words(450, y, t, o)); T(28, "wanted: whole x closest to"); T(50, c.toFixed(2), ink(C.goal)); T(84, "the SDP answers"); T(106, tie ? `${low} or ${low + 1}, a tie` : `x = ${x.toFixed(2)}, X = ${X.toFixed(2)}`, ink(C.price)); T(140, "its distance, squared"); T(162, value.toFixed(4), ink(C.price)); T(200, "blue: allowed pairs (x, X)"); T(218, "green: X = x² with whole x"); T(236, "height drawn: X − 3x");
        say.textContent = tie ? "Exactly between two whole numbers: both are best, and so is any mix." : !rules ? Number.isInteger(c) ? "The target is whole already. Move it." : "The curved wall accepts any x, so the answer isn't whole. Turn the rules on." : "The wall now has corners exactly at the whole numbers, and a straight goal stops at a corner.";
      }
      draw();
    };

    // 11b. Split into cases until the bound settles every box
    views.cases = ({ el }) => {
      const maker = (n, f) => { const W = grid(n, () => 0); for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) W[i][j] = W[j][i] = f(); return W; }, thrown = (n, seed) => { const r = dice(seed); return maker(n, () => r() < .6 ? 1 + Math.floor(r() * 9) : 0); };
      const PARTY = { "party of seven": () => thrown(7, 2000074), "party of eight": () => thrown(8, 2002775), "stubborn party": () => { const W = grid(8, () => 0); "BC BD CD BE DE AF BF CF BG CG AH BH DH FH".split(" ").forEach(q => { const [i, j] = [...q].map(c => NAMES.indexOf(c)); W[i][j] = W[j][i] = 1; }); return W; }, "five equal rivals": () => maker(5, () => 5) };
      let kind = "party of seven", trios = "off", W, G, top, root, sel; const box1 = (P, label) => { const [X, limit, rules] = boxBound(squeezeTo(G, P), trios === "on"); return { P, label, X, limit, rules, done: P[0].length === 1 || Math.floor(limit + 1e-4) <= top[0] }; }, fresh = () => { W = PARTY[kind](); G = quarrel(W); top = bestCut(W); root = sel = box1(eye(W.length), "everything"); };
      const all = (b = root, o = []) => { o.push(b); (b.kids || []).forEach(k => all(k, o)); return o; }, open = () => all().filter(b => !b.done && !b.kids), who = (P, k) => NAMES[P.findIndex(r => r[k])], cut = b => { const [i, j] = undecided(b.X), a = who(b.P, i), c = who(b.P, j); b.kids = [1, -1].map(s => box1(joinTwo(b.P, i, j, s), "")); const s = b.P.find(r => r[i])[i] * b.P.find(r => r[j])[j]; b.kids[0].label = `${a} ${s > 0 ? "=" : "≠"} ${c}`; b.kids[1].label = `${a} ${s > 0 ? "≠" : "="} ${c}`; sel = b; }, next = () => { const o = open(); if (o.length) cut(o.reduce((a, b) => b.limit > a.limit ? b : a)); };
      const [bar, set] = pick(Object.keys(PARTY), k => { kind = k; fresh(); draw(); }), [bar2, set2] = pick(["off", "on"], k => { trios = k; fresh(); draw(); }); bar2.prepend(button("split a box", () => { next(); draw(); }), button("split all", () => { for (let i = 0; i < 40 && open().length; i++) next(); draw(); }), button("start again", () => { fresh(); draw(); }), h("span", "", " triangle rules ")); const [svg, say] = board(el, 330, bar, bar2);
      function draw() {
        set(kind); set2(trios); svg.replaceChildren(); const n = W.length, F = W.map((_, i) => [125 + 88 * Math.sin(2 * Math.PI * i / n), 122 - 88 * Math.cos(2 * Math.PI * i / n)]), B = all(), o = open(), total = 2 ** (n - 1), team = top[1];
        for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) if (W[i][j]) svg.append(seg(F[i], F[j], C.grey, .6 + .5 * W[i][j], { "stroke-opacity": .55 })); const last = {}; sel.P.forEach((r, i) => { const k = r.findIndex(v => v); if (k in last) { const j = last[k]; svg.append(seg(F[i], F[j], C.price, 6, r[k] === sel.P[j][k] ? {} : { "stroke-dasharray": "3 6" })); } last[k] = i; }); F.forEach((p, i) => svg.append(dot(p, 14, TEAM[team[i] > 0 ? 0 : 1], { stroke: "#fff", "stroke-width": 1.5 }), words(p[0], p[1] + 5, NAMES[i], { ...mid, class: "tag" })));
        svg.append(words(125, 246, `best split found: ${top[0]}`, { ...mid, class: "big" }), words(125, 266, "thicker line: worse quarrel", mid), words(125, 284, "purple: decided in the marked box", mid), words(125, 302, "(dashed: apart)", mid));
        const leaves = B.filter(b => !b.kids).length, wide = 455 / leaves, w = Math.min(64, wide - 3); let at = 0, deep = 0; const put = (b, d) => { deep = Math.max(deep, d); b.d = d; if (b.kids) { b.kids.forEach(k => put(k, d + 1)); b.x = (b.kids[0].x + b.kids[1].x) / 2; } else b.x = 268 + wide * (at++ + .5); }; put(root, 0); const gap = Math.min(58, 240 / Math.max(1, deep)), Y = b => 14 + gap * b.d;
        B.forEach(b => (b.kids || []).forEach(k => svg.append(seg([b.x, Y(b) + 32], [k.x, Y(k)], C.grey, 1.2)))); B.forEach(b => { const f = b.kids ? C.grey : b.done ? C.good : C.goal, can = !b.done && !b.kids, act = () => { if (can) cut(b); else sel = b; draw(); }, g = make("rect", { x: b.x - w / 2, y: Y(b), width: w, height: 32, rx: 5, fill: f, "fill-opacity": .2, stroke: b === sel ? C.price : f, "stroke-width": b === sel ? 3 : 1.5, tabindex: 0, role: "button", "aria-label": `box ${b.label}, bound ${b.limit.toFixed(2)}` }); g.style.cursor = "pointer"; g.addEventListener("click", act); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); } }); svg.append(g, words(b.x, Y(b) + 13, b.label === "everything" ? "all" : b.label, { ...mid, "pointer-events": "none" }), words(b.x, Y(b) + 27, b.limit.toFixed(2), { ...mid, "pointer-events": "none" })); });
        svg.append(words(268, 316, `SDPs solved: ${B.length}. Splits to try one by one: ${total}.`, big)); const beat = top[0] + 1;
        say.textContent = o.length ? `${many(o.length, "orange box", "orange boxes")} could still hide a score of ${beat}. Click one to split it into two cases.` : B.length === 1 ? `Settled at once: the bound ${root.limit.toFixed(2)} leaves no room for ${beat}.` : `Every box is green, so no split reaches ${beat}: ${top[0]} is proved best.${B.length > total * .7 ? " Hardly less work than trying all." : ""}`;
      }
      fresh(); draw();
    };

    // 7. The whole recipe on a party the reader draws
    views.party = ({ el }) => {
      const n = 8; let seed = 3, lines = 1, W, held = null, Z, bound, top, V; const fresh = () => { const r = dice(seed * 101); W = grid(n, () => 0); for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) if (r() < .55) W[i][j] = W[j][i] = 1; }, work = () => { top = bestCut(W); if (sum(W.flat()) === 0) { bound = 0; V = eye(n); } else { [Z, bound] = relax(W); V = arrowsOf(Z); } }; fresh(); work();
      const bar = h("div", "bar"); bar.append(button("another party", () => { seed++; held = null; fresh(); work(); draw(); }), button("stubborn party", () => { W = grid(n, () => 0); held = null; "BC BD CD BE DE AF BF CF BG CG AH BH DH FH".split(" ").forEach(q => { const [i, j] = [...q].map(c => NAMES.indexOf(c)); W[i][j] = W[j][i] = 1; }); work(); draw(); }), button("nobody quarrels", () => { W = grid(n, () => 0); held = null; work(); draw(); }), button("everybody quarrels", () => { W = grid(n, (i, j) => i === j ? 0 : 1); held = null; work(); draw(); })); const [r1, s1] = knob("random cuts to try", 1, 40, 1, () => lines, v => { lines = v; draw(); }), [svg, say] = board(el, 290, bar, box(r1));
      function draw() {
        s1(); svg.replaceChildren(); const z = bells(seed * 7 + 1); let best = [-1], all = []; for (let k = 0; k < lines; k++) { const g = V[0].map(() => z()), t = V.map(v => v.reduce((s, q, i) => s + q * g[i], 0) >= 0 ? 1 : -1), s = cutOf(W, t); all.push(s); if (s > best[0]) best = [s, t]; } const team = best[1], F = Array.from({ length: n }, (_, i) => [150 + 112 * Math.sin(2 * Math.PI * i / n), 140 - 112 * Math.cos(2 * Math.PI * i / n)]), limit = Math.floor(bound + 1e-5), whole = sum(W.flat()) / 2;
        for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) if (W[i][j]) { const ok = team[i] !== team[j]; svg.append(seg(F[i], F[j], ok ? C.grey : C.bad, ok ? 1.4 : 3.5)); } F.forEach((p, i) => { const c = dot(p, 16, TEAM[team[i] > 0 ? 0 : 1], { stroke: held === i ? C.goal : "#fff", "stroke-width": held === i ? 5 : 1.5, tabindex: 0, role: "button", "aria-label": `friend ${NAMES[i]}` }), hit = () => { if (held === null) held = i; else { if (held !== i) { W[i][held] = W[held][i] = 1 - W[i][held]; work(); } held = null; } draw(); }; c.style.cursor = "pointer"; c.addEventListener("click", hit); c.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); hit(); } }); svg.append(c, words(p[0], p[1] + 5, NAMES[i], { ...mid, class: "tag" })); });
        const X = v => 320 + 390 * v / Math.max(1, whole); svg.append(words(320, 20, `${whole} quarrel${whole === 1 ? "" : "s"}`, big), axis(320, 710, 120)); [[best[0], TEAM[0], "best cut so far", 40], [bound, C.ask, "arrows: upper bound", 80]].forEach(([v, f, name, y]) => svg.append(make("rect", { x: 320, y, width: Math.max(1, X(v) - 320), height: 16, rx: 3, fill: f }), words(320, y + 30, `${name}: ${f === C.ask ? v.toFixed(2) : v}`)));
        const count = {}; all.forEach(s => { count[s] = (count[s] || 0) + 1; }); svg.append(words(320, 160, "all cuts tried so far", big), axis(320, 710, 256)); const lo = Math.max(0, limit - 11); Object.entries(count).forEach(([s, c]) => { if (+s < lo) return; const x = 330 + 31 * (s - lo); svg.append(make("rect", { x, y: 256 - Math.min(80, 80 * c / Math.max(4, lines)), width: 24, height: Math.min(80, 80 * c / Math.max(4, lines)), fill: TEAM[0], "fill-opacity": +s === best[0] ? 1 : .45 }), words(x + 12, 272, s, mid)); });
        say.textContent = whole === 0 ? "No quarrels. Click one friend, then another, to start one." : held !== null ? `Now click the friend who quarrels with ${NAMES[held]}, or makes up again.` : best[0] === limit ? `Proved best: a score is a whole number, and the bound ${bound.toFixed(2)} allows no more than ${limit}.` : best[0] === top[0] ? `Trying all 128 splits shows that ${best[0]} is the best. The bound alone would still allow ${limit}; section 11 closes such gaps.` : "Not the best yet. Try more random cuts.";
      }
      draw();
    };
    export default { render({ model, el }) { const root = h("div", "bd"); el.append(root); views[model.get("mode")]({ el: root }); } };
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
    .bd .eq { font-size: 17px; font-weight: 600; }
    .bd .bar span { opacity: .75; } .bd .bar button { padding: 3px 8px; }
    .bd .tag { fill: #fff; font-weight: 700; font-size: 13px; pointer-events: none; }
    .bd svg { user-select: none; -webkit-user-select: none; }
    .bd [role=button]:focus-visible { outline: 2px solid #8b5cf6; }
    """


@app.class_definition(hide_code=True)
class Lab(anywidget.AnyWidget):
    """The live pictures; `mode` says which one."""

    _esm = BASE + CORE
    _css = CSS
    mode = traitlets.Unicode("bowl").tag(sync=True)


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
    """Try the reader's goal table on real splits."""
    try:
        scope = {"np": np}
        exec(source, scope)  # noqa: S102
        rng = np.random.default_rng(5)

        def right(W, teams):
            W, x = np.array(W, float), np.array(teams, float)
            goal = np.asarray(scope["goal_table"](W.copy()), float)
            across = sum(W[i, j] for i in range(len(W)) for j in range(i) if x[i] != x[j])
            return (
                goal.shape == W.shape
                and np.allclose(goal, goal.T)
                and abs(np.sum(goal * np.outer(x, x)) - across) < 1e-6
            )

        big = np.triu(rng.integers(0, 4, (6, 6)), 1)
        pair, chain = [[0, 1], [1, 0]], [[0, 2, 0], [2, 0, 1], [0, 1, 0]]
        tests = {
            "Two friends in one team: 0 across": right(pair, [1, 1]),
            "Two friends in two teams: 1 across": right(pair, [1, -1]),
            "Three friends, quarrels of 2 and 1": right(chain, [1, -1, 1])
            and right(chain, [1, 1, -1]),
            "Six friends, all 64 splits": all(
                right(big + big.T, [1 if m >> i & 1 else -1 for i in range(6)]) for m in range(64)
            ),
        }
    except Exception as problem:  # noqa: BLE001
        return f"✗ `{type(problem).__name__}: {problem}`"
    rows = "\n".join(f"- {'✓' if ok else '✗'} {name}" for name, ok in tests.items())
    if all(tests.values()):
        return rows + "\n\n**All right.** This table is the whole goal of the SDP."
    if not tests["Two friends in one team: 0 across"]:
        return (
            rows
            + "\n\n**Not yet.** Hint: a quarrel inside a team must add nothing. Which number on the diagonal (`np.diag`) cancels it?"
        )
    return rows + "\n\n**Nearly.** Every pair appears twice in the table, at (i, j) and at (j, i)."


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Semidefinite programming: linear programming with curved walls

    Some friends quarrel, and you must split them into two teams. Trying every split takes forever, so you solve an easier problem instead, and it comes with a proof of how good your answer is.
    """)
    return


@app.cell(hide_code=True)
def _():
    _a = mo.mermaid("""
    graph LR
        A["1. A table that<br/>never goes negative"] -->|"use it<br/>as a wall"| B["2. Straight goal,<br/>curved walls"]
        B -->|"read the table<br/>as arrows"| C["3. Back to<br/>real teams"]
        C -->|"is it<br/>the best?"| D["4. A receipt<br/>that proves it"]
    """)
    _b = mo.mermaid("""
    graph LR
        D["4. A receipt<br/>that proves it"] -->|"shrink<br/>the gap"| E["5. The<br/>algorithm"]
        E -->|"skip what<br/>is zero"| F["6. Many<br/>zeros"]
        F -->|"put it<br/>to work"| G["7. Where it<br/>is useful"]
    """)
    _c = mo.mermaid("""
    graph LR
        G["7. Where it<br/>is useful"] -->|"more than<br/>one unknown"| H["8. Floors under<br/>landscapes"]
        H -->|"two answers<br/>at once"| I["9. Valleys<br/>that tie"]
    """)
    _d = mo.mermaid("""
    graph LR
        I["9. Valleys<br/>that tie"] -->|"swap<br/>the wall"| J["10. Other<br/>cones"]
        J -->|"get an exact<br/>answer"| K["11. Whole<br/>numbers"]
        K --> L["Finale: split<br/>your own party"]
    """)
    mo.vstack([_a, _b, _c, _d])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: tables of numbers (matrices)": mo.md(r"""
    A **matrix** is a table of numbers; $X_{ij}$ is the number in row $i$, column $j$. It is **symmetric** if $X_{ij} = X_{ji}$. All tables in this lesson are.

    Multiply two tables entry by entry and add everything up: $\langle C, X\rangle = \sum_{ij} C_{ij} X_{ij}$. For $C = \begin{pmatrix}1&2\\2&0\end{pmatrix}$ and $X = \begin{pmatrix}3&1\\1&5\end{pmatrix}$ that is $3 + 2 + 2 + 0 = 7$. $X^T$ swaps rows and columns, and $X^{-1}$ undoes $X$.
    """),
            "Optional refresher: arrows and the dot product": mo.md(r"""
    The **dot product** of the arrows $u = (u_1, u_2)$ and $v = (v_1, v_2)$ is $u \cdot v = u_1 v_1 + u_2 v_2$. For arrows of length 1 it is $\cos\theta$, where $\theta$ is the angle between them: 1 if they agree, 0 at a right angle, −1 if they are opposite.
    """),
            "Optional refresher: eigenvalues": mo.md(r"""
    Some directions $q$ are only stretched by a symmetric table, not turned: $Xq = \lambda q$. The factor $\lambda$ is an **eigenvalue**. An $n \times n$ symmetric table has $n$ such directions at right angles, and $X = \sum_k \lambda_k\, q_k q_k^T$. The table $qq^T$ has the entry $q_i q_j$ in row $i$, column $j$.

    Example: $\begin{pmatrix}2&1\\1&2\end{pmatrix}$ stretches $(1, 1)$ by 3 and $(1, -1)$ by 1.
    """),
            "Optional refresher: slopes, logarithm and determinant (for section 5)": mo.md(r"""
    At the lowest point of a smooth curve the **slope** is 0. The slope of $\log x$ is $1/x$, and $\log x$ falls to $-\infty$ as $x$ goes to 0.

    The **determinant** $\det X$ is the product of all eigenvalues. So $\log\det X$ falls to $-\infty$ when an eigenvalue goes to 0. Its slope is $X^{-1}$, just like $1/x$.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. A table that never goes negative

    A symmetric table gives every place $v = (v_1, v_2)$ a height: $v^T X v = a v_1^2 + 2b\,v_1 v_2 + c\,v_2^2$. Is it a bowl, or can you find a way down?
    **Drag the orange tip around, then change a, b and c.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("bowl")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    If no direction dips below zero, $X$ is called **positive semidefinite**, written $X \succeq 0$. The lowest and highest points of the curve are the eigenvalues, so $X \succeq 0$ means that no eigenvalue is negative.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: when is a 2 × 2 table positive semidefinite?**"),
            proof(
                [
                    (r"v^TXv=a\,x^2+2b\,xy+c\,y^2", "The height at the place v = (x, y)."),
                    (
                        r"=a\left(x+\frac{b}{a}y\right)^2+\left(c-\frac{b^2}{a}\right)y^2",
                        "Complete the square, for a > 0.",
                    ),
                    (
                        r"\ge 0\ \text{everywhere}\iff c-\frac{b^2}{a}\ge 0",
                        "Squares are never negative. Choose x = −by/a to see the second part alone.",
                    ),
                    (
                        r"X\succeq 0\iff a\ge0,\ c\ge0,\ ac\ge b^2",
                        "If a = 0, then b must be 0 too, or the term 2bxy dips below zero.",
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
    The wall $ac = b^2$ is curved. Hold that thought.

    ## 2. Straight goal, curved walls

    Give each friend a number, $x_i = +1$ or $-1$, for the team. A quarrel of size $w_{ij}$ is across the teams if $x_i x_j = -1$, so the score is $\sum_{i<j} w_{ij}\,(1 - x_i x_j)/2$. It is known as the **maximum cut**, and no fast method is known that always finds the best split.

    The trick: write the products into a table, $X_{ij} = x_i x_j$. It has ones on the diagonal, it is positive semidefinite, and the score is now a straight (linear) function of $X$. **Forget where $X$ came from, and keep only these rules.** For three friends, they leave this pillow:
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("pillow")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    That is a **semidefinite program** (SDP). In general:

    $$\text{minimise } \langle C, X\rangle \quad\text{so that}\quad \langle A_i, X\rangle = b_i \ \text{ for each } i, \quad X \succeq 0$$

    If $X$ is only allowed on the diagonal, $X \succeq 0$ just says "no negative numbers", and you are back at [linear programming](../algorithms/simplex_method.html). There the best point is always found at a corner. Here it can sit anywhere on a curved skin, so walking from corner to corner won't do.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the allowed region has no dents**"),
            proof(
                [
                    (
                        r"X\succeq0,\quad Y\succeq0,\quad 0\le t\le1",
                        "Take two allowed tables, and any mix of them.",
                    ),
                    (r"v^T\bigl(tX+(1-t)Y\bigr)v", "Its height in a direction v…"),
                    (
                        r"=t\,v^TXv+(1-t)\,v^TYv\ \ge 0",
                        "…is a mix of two heights that aren't negative.",
                    ),
                    (
                        r"\langle A_i,\,tX+(1-t)Y\rangle=b_i",
                        "The straight rules survive too, so the mix is allowed.",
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
    So from any point, the straight way to the best point stays inside and gets better all the way. There are no false summits, and that is why SDPs can be solved.

    ## 3. Back to real teams

    The best table may hold numbers such as −0.5, which is no team. But every allowed table is secretly a set of arrows, one per friend. Here are five friends who quarrel in a ring.
    **Push the arrows of neighbours apart, then turn the cutting line.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("arrows")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: every allowed table is a set of arrows**"),
            proof(
                [
                    (
                        r"X=\sum_k\lambda_k\,q_k{q_k}^T,\qquad \lambda_k\ge0",
                        "Eigenvalues of an allowed table aren't negative…",
                    ),
                    (
                        r"V_{ik}=\sqrt{\lambda_k}\,q_{k,i}",
                        "…so their roots exist. Row i of V is arrow number i.",
                    ),
                    (
                        r"X_{ij}=\sum_kV_{ik}V_{jk}=v_i\cdot v_j",
                        "Each entry is the dot product of two arrows.",
                    ),
                    (
                        r"X_{ii}=1\ \Rightarrow\ |v_i|=1",
                        "Ones on the diagonal: every arrow has length 1.",
                    ),
                    (
                        r"z^TVV^Tz=|V^Tz|^2\ge0",
                        "And the other way round: arrows always make an allowed table.",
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
    A random line through the middle turns arrows into teams: everyone on one side against everyone on the other. (With more than two dimensions, use a random flat cut through the middle.) How much of the score survives? Look at a single quarrel.
    **Find the angle where the line does worst.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("odds")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a random cut keeps at least 87.8% of the best possible score**"),
            proof(
                [
                    (
                        r"P(\text{split }i,j)=\frac{\theta_{ij}}{\pi}",
                        "Only lines inside the angle θ separate two arrows.",
                    ),
                    (
                        r"\frac{\theta}{\pi}\ \ge\ 0.878\cdot\frac{1-\cos\theta}{2}",
                        "True for every angle: the picture above shows the worst one.",
                    ),
                    (
                        r"E[\text{cut}]=\sum w_{ij}\frac{\theta_{ij}}{\pi}\ge0.878\cdot\text{SDP}",
                        "Add up all quarrels (w is never negative).",
                    ),
                    (
                        r"\text{SDP}\ge\text{best split}",
                        "Every real split was an allowed table all along.",
                    ),
                    (
                        r"E[\text{cut}]\ \ge\ 0.878\cdot\text{best split}",
                        "So some line does at least this well, without knowing the best split.",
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
    This is the method of [Goemans and Williamson](https://doi.org/10.1145/227683.227684) (1995); before it, nobody could promise more than about half. If a widely believed guess (the unique games conjecture) is true, [no fast method can promise more](https://doi.org/10.1137/S0097539705447372).

    ## 4. A receipt that proves it

    Someone claims that no arrows can score more than 4.53. How could they convince you without trying them all? They charge every friend a price $y_i$ and show you a **receipt**: the table $S$ with the prices on the diagonal, minus the goal.
    **Lower the price until the receipt breaks.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("receipt")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: valid prices are a bound**"),
            proof(
                [
                    (
                        r"S=\operatorname{diag}(y)-G,\qquad S\succeq0",
                        "G is the table of the goal: the score is ⟨G, X⟩.",
                    ),
                    (
                        r"\sum_iy_i-\langle G,X\rangle=\langle S,X\rangle",
                        "Because X has ones on its diagonal.",
                    ),
                    (r"S=\sum_k\mu_k\,q_k{q_k}^T,\qquad \mu_k\ge0", "Split S into its directions."),
                    (
                        r"\langle S,X\rangle=\sum_k\mu_k\;{q_k}^TXq_k\ \ge\ 0",
                        "Heights of X are never negative either.",
                    ),
                    (
                        r"\langle G,X\rangle\ \le\ \sum_iy_i",
                        "No allowed table, and no real split, beats the prices.",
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
    Finding the lowest valid prices is an SDP too, the **dual**. If both problems have room inside, the best price and the best score are equal, and $\langle S, X\rangle = 0$. The distance between them, the **gap**, tells a solver how far it still has to go.

    ## 5. The algorithm: walk through the inside

    A curved wall can't be walked corner by corner, so stay away from it. Add a force that pushes away from the wall, $-\mu\log\det X$, find the balance point, weaken the force, and repeat. This is an **interior-point method**.
    **Press "next step" a few times. Then try a slower and a faster μ.** The picture is a slice of the pillow, where C quarrels equally with A and B.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("inside")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the balance point knows its own gap**"),
            proof(
                [
                    (
                        r"\text{minimise}\ \langle C,X\rangle-\mu\log\det X",
                        "The straight rules ⟨Aᵢ, X⟩ = bᵢ still hold.",
                    ),
                    (
                        r"C-\mu X^{-1}=\sum_iy_iA_i",
                        "At the lowest point, the slope is made of the rules only.",
                    ),
                    (
                        r"S:=\mu X^{-1}\ \Rightarrow\ S\succeq0",
                        "Call the wall's force S. It is a valid receipt, with prices y.",
                    ),
                    (
                        r"\text{gap}=\langle S,X\rangle=\mu\,\langle X^{-1},X\rangle",
                        "Same calculation as in section 4.",
                    ),
                    (
                        r"\text{gap}=n\,\mu",
                        "The product of a table and its inverse has n ones on the diagonal.",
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
    | Step | What happens | Why |
    | :-- | :-- | :-- |
    | 1. Start | take *X* and *S* far inside the walls | the logarithm needs room |
    | 2. Aim | choose a smaller μ, by looking how far a trial step gets | too greedy hits the wall, too careful takes long |
    | 3. Newton step | replace the curved balance by a straight one and solve linear equations | this step is most of the work |
    | 4. Hold back | go at most 95% of the way to the wall, for *X* and *S* separately | both must stay valid |
    | 5. Check | stop when the gap and the rule violations are tiny | the receipt proves the answer |

    This table describes the solver below, which updates *X* and *S* together (the picture above moves only *X*). Such methods need [about 5 to 50 rounds](https://doi.org/10.1137/1038003), almost whatever the size, but each round gets expensive.

    **Too big for that?** First look for zeros, as in the next section. Two other ideas are cheaper but give up some precision:

    - **Repair by projection** ([SCS](https://arxiv.org/abs/1312.3039)): alternate between the straight rules and the wall. To get back to the wall, set negative eigenvalues to 0.
    - **Store only the arrows** ([Burer and Monteiro](https://doi.org/10.1007/s10107-002-0352-8), 2003): keep a few numbers per arrow instead of the whole table. On a graphics card, [cuHALLaR](https://arxiv.org/abs/2505.13719) (2025) reports a table with 8 million rows in 142 seconds.

    ## 6. Many zeros: skip the work

    In a big party most friends never quarrel. The score looks only at the entries of *X* where someone does, but the solver fills in the whole table, because the wall needs it. Does it?
    **Drag the orange guess. Then try the ring of four, and make its links stronger.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("fill")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    In a chain, two small walls (A with B, B with C) do the job of the big one: the missing number always exists. The ring shows when that fails. The cure is to add a shortcut, such as A–C, so that the ring falls apart into triangles.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: two groups that share friends can always be joined**"),
            proof(
                [
                    (
                        r"X_{\{A,B\}}\succeq0,\qquad X_{\{B,C\}}\succeq0",
                        "Two small tables without negative directions. They share the friends B.",
                    ),
                    (
                        r"X_{ij}=v_i\cdot v_j,\qquad X_{jk}=v'_j\cdot v'_k",
                        "Each table is a set of arrows (section 3). So B has two sets of arrows.",
                    ),
                    (
                        r"v'_j=R\,v_j\ \ \text{for all }j\text{ in }B",
                        "Same lengths and angles, so a turn (or mirror) R makes them agree.",
                    ),
                    (
                        r"X_{ik}:=v_i\cdot R^{-1}v'_k",
                        "Turn the second set back. Now all arrows live together: read off the rest.",
                    ),
                    (
                        r"\text{all }v\text{ together}\ \Rightarrow\ X\succeq0",
                        "Arrows always make an allowed table. Add further groups in the same way.",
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
    So the groups must fit together like that, one after the other. A game finds them: **send the friends home one by one, and join everyone a leaver knew.** Each leaver and their neighbours form one small wall. Can you keep all walls small?
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("leave")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Which entries can be skipped was settled by [Grone and others](https://doi.org/10.1016/0024-3795(84)90207-6) (1984), and [Fukuda and others](https://doi.org/10.1137/S1052623400366218) (2001) used it to speed up solvers. Finding the very best order is hard in general, but "fewest neighbours first" is usually good.

    | Friends in a ring | One big wall | Small walls |
    | --: | --: | --: |
    | 21 | 0.037 s | 0.004 s |
    | 41 | 0.49 s | 0.007 s |
    | 61 | 2.3 s | 0.011 s |
    | 81 | 7.4 s | 0.013 s |
    | 401 | not tried | 0.10 s |

    <small>Same answers, up to rounding. Single runs with [Clarabel](https://arxiv.org/abs/2405.12762) on one computer; it finds the groups by itself. The code is below.</small>

    **A second saving:** the rule tables are nearly empty too. "Friend *i* has a 1 on the diagonal" touches one entry, so the big product in the Newton step shrinks to multiplying *X* and the inverse of *S* entry by entry.

    ## 7. Where it is useful

    Whenever "never negative, in any direction" is what you want to say.
    **Try all four uses.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("uses")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | Use | The table $X \succeq 0$ | Source |
    | :-- | :-- | :-- |
    | Lowest point of a polynomial | a sum of squares, $p(x) - t = z^T Q z$ | [Parrilo](https://doi.org/10.1007/s10107-003-0387-5) (2003) |
    | Control: prove that a machine calms down | an energy $P$ that always falls | [Vandenberghe and Boyd](https://doi.org/10.1137/1038003) (1996) |
    | Finance: repair a table of links (correlations) | the nearest possible table | [Higham](https://doi.org/10.1093/imanum/22.3.329) (2002) |
    | Quantum physics: how strong can links be? | dot products of arrows, as in section 3 | [Clauser and others](https://doi.org/10.1103/PhysRevLett.23.880) (1969), [Cirel'son](https://doi.org/10.1007/BF00417500) (1980) |
    | Fill in missing entries (film ratings) | a table with few hidden causes | [Recht and others](https://doi.org/10.1137/070697835) (2010) |
    | Sending without mix-ups | arrows for the signals of a code | [Lovász](https://doi.org/10.1109/TIT.1979.1055985) (1979) |

    <small>The repair in the picture uses Higham's repeated projections. Finance examples are for education only, not investment advice.</small>

    ### How to write your problem as an SDP

    1. **Name the table.** What are the unknowns, and which table of them should never go negative?
    2. **Make products straight.** Replace $x_i x_j$ by a new unknown $X_{ij}$, as in section 2.
    3. **Bend squares and fractions into a wall** with the trick below.
    4. **Write the rest as straight rules**, solve, and look at the gap.
    5. **Did you drop something?** Then the answer is a bound. Round it back to a real answer, as in section 3.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: one bigger table replaces a curved rule**"),
            proof(
                [
                    (
                        r"\begin{pmatrix}A&b\\b^T&c\end{pmatrix}\succeq0,\qquad A\succ0",
                        "The rule b, A⁻¹ and c should obey, written as one table.",
                    ),
                    (r"x^TAx+2t\,b^Tx+c\,t^2", "Its height in the direction (x, t)."),
                    (r"=u^TAu+t^2\,(c-b^TA^{-1}b)", "Complete the square, with u = x + t A⁻¹b."),
                    (
                        r"\iff\ b^TA^{-1}b\ \le\ c",
                        "So the table says exactly this (the Schur complement).",
                    ),
                    (
                        r"A=I:\quad |b|^2\le c",
                        "Example: “the squared length is at most c” becomes a wall.",
                    ),
                ],
                225,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a floor below a polynomial**"),
            proof(
                [
                    (
                        r"p(x)-t=z^TQz,\qquad z=(1,x,x^2)",
                        "Compare the numbers in front of 1, x, …, x⁴: straight rules for Q.",
                    ),
                    (
                        r"Q\succeq0\ \Rightarrow\ p(x)-t\ge0",
                        "So t is a floor. The SDP asks for the highest one.",
                    ),
                    (
                        r"p-t\ge0\ \Rightarrow\ p-t=r^2+s^2",
                        "In one variable, such a polynomial is always a sum of two squares…",
                    ),
                    (
                        r"Q=\rho\rho^T+\sigma\sigma^T",
                        "…with r = ρᵀz and s = σᵀz. So Q exists, and the highest floor touches the curve.",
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
    ## 8. Floors under landscapes: several variables

    The last trick works for more unknowns. For $p(x, y)$ of degree 4, take $z = (1, x, y, x^2, xy, y^2)$ and look for a $6 \times 6$ table $Q \succeq 0$ with $p - t = z^T Q z$.
    **Push the floor up to the valley. Then try "Motzkin".**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("land")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    In the valleys the floor always touches: for two variables and degree 4, "never negative" and "sum of squares" are the same. [Hilbert](https://doi.org/10.1007/BF01443605) proved in 1888 that this also holds for one variable and for degree 2, and in no other case. Motzkin's landscape (1967) was the first example written down.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: never below zero, and yet no sum of squares**"),
            proof(
                [
                    (r"M=x^4y^2+x^2y^4+1-3x^2y^2", "Motzkin's landscape."),
                    (
                        r"\frac{u+v+w}{3}\ge\sqrt[3]{uvw}\ \Rightarrow\ M\ge0",
                        "Averages beat roots: take u = x⁴y², v = x²y⁴, w = 1.",
                    ),
                    (r"M-t=\sum_kq_k^2", "Suppose it were a sum of squares, with some floor t."),
                    (
                        r"q_k=a_k+b_k\,xy+c_k\,x^2y+d_k\,xy^2",
                        "No x⁶, x⁴, x² (or y) in M, and squares can't cancel: nothing else fits.",
                    ),
                    (
                        r"x^2y^2:\quad \sum_kb_k^2=-3",
                        "Compare the numbers in front of x²y². Impossible, whatever t is.",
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
    **The repair:** multiply by a helper that is never negative, such as $h = 1 + x^2 + y^2$. If $h \cdot (M - t)$ is a sum of squares, then $t$ is still a floor. Some helper always exists, but it may have to be large.

    If $x$ and $y$ must stay in a region, for example $1 - x^2 - y^2 \ge 0$, use it as a helper too: ask for $p - t = s_0 + s_1 \cdot (1 - x^2 - y^2)$ with two sums of squares. Larger tables give better floors, step by step ([Lasserre](https://doi.org/10.1137/S1052623400366802), 2001).

    **The price is size.** The side of $Q$ is the number of powers in $z$:

    | Unknowns | degree 4 | degree 6 |
    | --: | --: | --: |
    | 1 | 3 | 4 |
    | 2 | 6 | 10 |
    | 4 | 15 | 35 |
    | 10 | 66 | 286 |
    | 20 | 231 | 1771 |

    Here the zeros of section 6 come back: if each term of $p$ uses only a few unknowns, small groups get small tables of their own ([Waki and others](https://doi.org/10.1137/050623802), 2006).

    ## 9. When several valleys tie

    The receipt *S* tells where the lowest place is, as long as there is only one. Without a tilt, the landscape has two or four equally deep valleys.
    **Compare the three ways to read the place. Then set the mix to 0.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("tie")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a receipt mixes all valleys**"),
            proof(
                [
                    (
                        r"p(v_1)=p(v_2)=t,\qquad z_k=z(v_k)",
                        "Two valleys touch the floor t. z lists the powers 1, x, y, x², …",
                    ),
                    (
                        r"\langle Q,\,z_k{z_k}^T\rangle=p(v_k)-t=0",
                        "So each valley alone gives a perfect receipt: the gap is 0.",
                    ),
                    (
                        r"S=w\,z_1{z_1}^T+(1-w)\,z_2{z_2}^T",
                        "Then any mix is perfect too. A walk through the inside ends in a mix of all.",
                    ),
                    (
                        r"\text{first row:}\ \ w\,v_1+(1-w)\,v_2",
                        "It holds the average place, which may be a hill.",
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
    The rest of *S* still knows the valleys. Its number of nonzero eigenvalues says how many there are (if their lists of powers are independent), and two small tables inside it give all places at once. [Henrion and Lasserre](https://doi.org/10.1007/10997703_15) (2005) turned this idea into a general method.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: reading all places at once**"),
            proof(
                [
                    (
                        r"M=\sum_kw_k\,\zeta_k{\zeta_k}^T,\quad \zeta_k=(1,x_k,y_k)",
                        "The corner of S that belongs to 1, x, y.",
                    ),
                    (
                        r"M_x=\sum_kw_k\,x_k\,\zeta_k{\zeta_k}^T",
                        "The same with one more factor x. Its entries are in S as well.",
                    ),
                    (
                        r"\zeta_j\cdot u_k=0\ \text{ for all other }j",
                        "Such directions exist for two valleys, or three that aren't on a line.",
                    ),
                    (
                        r"M_x\,u_k=x_k\,M\,u_k",
                        "Only valley k survives on both sides. So x_k is an eigenvalue; y works alike.",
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
    Always check the places found: do they lie on the floor? With four valleys, the 6 × 6 receipt is too small and the check fails. A weak magnet still works, one valley at a time.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a weak magnet finds the nearest valley**"),
            proof(
                [
                    (
                        r"q(x)=p(x)+\varepsilon\,|x-c|^2",
                        "The magnet at c adds a small cost for being far away.",
                    ),
                    (
                        r"q(x^*)\le q(v)=t+\varepsilon\,|v-c|^2",
                        "x* is the lowest place of q. Compare it with any valley v of p.",
                    ),
                    (
                        r"p(x^*)\ge t\ \Rightarrow\ |x^*-c|\le|v-c|",
                        "t is a floor. So x* is no further away than the nearest valley.",
                    ),
                    (
                        r"\varepsilon\to0:\quad p(x^*)\to t",
                        "By line 2, x* also comes down to the floor. So it ends in a nearest valley.",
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
    ## 10. Other cones: swap the wall, keep the algorithm

    The tables with $X \succeq 0$ form a **cone**: multiply one by a positive number, and it stays allowed. Nothing in section 5 needs this particular cone. It needs a wall and a force that pushes away from it.
    **Pick a cone, turn the goal, and weaken the wall.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("cone")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: one gap rule for every cone**"),
            proof(
                [
                    (
                        r"F(tX)=F(X)-\nu\log t",
                        "The force's height F must obey this rule. For −log det X, ν = n.",
                    ),
                    (r"\langle\nabla F(X),X\rangle=-\nu", "Take the slope in t, at t = 1."),
                    (r"C+\mu\nabla F(X)=\sum_iy_iA_i", "The balance point, as in section 5."),
                    (
                        r"S:=-\mu\nabla F(X)",
                        "The receipt. It can be shown to be valid: its product with any allowed X is ≥ 0.",
                    ),
                    (
                        r"\text{gap}=\langle S,X\rangle=\nu\,\mu",
                        "Put line 2 into it. Section 5 was the case ν = n.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: 2 × 2 tables are a tilted ice cream cone**"),
            proof(
                [
                    (r"ac\ge b^2,\qquad a,c\ge0", "The rule from section 1."),
                    (r"4ac=(a+c)^2-(a-c)^2", "Multiply out to check."),
                    (r"(a-c)^2+(2b)^2\le(a+c)^2", "Put it into 4ac ≥ 4b²."),
                    (
                        r"|(a-c,\,2b)|\ \le\ a+c",
                        "A length that is at most a height: the ice cream cone.",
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
    | Cone | ν | Says | Typical use |
    | :-- | :-- | :-- | :-- |
    | No negatives | $n$ | $x \ge 0$ | plans and budgets ([linear programming](../algorithms/simplex_method.html)) |
    | Ice cream (second-order) | 2 | a length is at most $t$ | distances, risk, robust plans ([Lobo and others](https://doi.org/10.1016/S0024-3795(98)10032-0), 1998) |
    | Tables $X \succeq 0$ | $n$ | no negative direction | this lesson |
    | Exponential | 3 | $y\,e^{x/y} \le z$ | chances, logarithms, growth |
    | Power | 3 | $\lvert x\rvert \le y^{\alpha} z^{1-\alpha}$ | costs such as $x^{1.5}$ |

    **Use the smallest cone that fits.** "A list of 1000 numbers has length at most $t$" can be written as a table by the trick in section 7, but that table has 1001 rows and ν = 1001. The ice cream cone says the same with ν = 2.

    For the first three cones, the receipt lives in the same cone as the answer. For the last two it lives in a different one, so solvers need [extra care](https://doi.org/10.1007/s10107-021-01631-4) (Dahl and Andersen, 2021). One problem may mix all of them.

    ## 11. Whole numbers: from a bound to the exact answer

    Often an unknown must be **whole**: 2 vans, not 1.35. No cone says that, but a table can hold $X$ in the place of $x^2$, and then straight rules help.
    **Drag the orange target. Then turn the rules on.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("whole")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a straight rule that every whole number obeys**"),
            proof(
                [
                    (
                        r"(x-k)(x-k-1)\ge0",
                        "True for every whole x: none lies strictly between k and k + 1.",
                    ),
                    (r"x^2-(2k+1)\,x+k(k+1)\ge0", "Multiply out."),
                    (r"X\ge(2k+1)\,x-k(k+1)", "Write X for x². In x and X, the rule is straight."),
                    (
                        r"x=k:\quad X\ge k^2",
                        "At x = k, the edge of the rule touches the point (k, k²).",
                    ),
                    (
                        r"x=k+1:\quad X\ge(k+1)^2",
                        "The same at k + 1. So the edge joins two whole points and cuts off all between.",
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
    With one unknown, these rules are enough. With several, a gap can remain ([Buchheim and Wiegele](https://doi.org/10.1007/s10107-012-0534-y), 2013), as you saw with the teams, where each unknown is +1 or −1.

    That case covers all others: with $s_1, s_2 = \pm1$, the number $x = (3 + s_1 + 2s_2)/2$ is 0, 1, 2 or 3. So let's close the gap there.

    ### Split into cases

    Take two friends the arrows are undecided about. Either they are together, or they are apart: two **boxes**, each a smaller SDP with its own bound. A box whose bound can't beat the best split found is finished.
    **Click the orange boxes until all are green.** This is **branch and bound** ([Land and Doig](https://doi.org/10.2307/1910129), 1960).
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("cases")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: green boxes can be thrown away**"),
            proof(
                [
                    (
                        r"\text{split in the box}\ \Rightarrow\ X=xx^T\text{ allowed}",
                        "Every real split in a box is one of the tables its SDP may choose.",
                    ),
                    (
                        r"\text{best in box}\ \le\ \text{bound of box}",
                        "The SDP takes the best of more choices.",
                    ),
                    (
                        r"\text{bound}<s+1\ \Rightarrow\ \text{nothing beats }s",
                        "Scores are whole numbers here, so the next better one is s + 1.",
                    ),
                    (
                        r"x_i=x_j\ \text{ or }\ x_i=-x_j",
                        "The two new boxes together hold every split of the old one.",
                    ),
                    (
                        r"n\to n-1\to\cdots\to1",
                        "Each cut joins two friends into one group. So it ends, with 2ⁿ⁻¹ last boxes at worst.",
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
    Now **turn the triangle rules on**. They are to three friends what the whole-number rules were to one unknown.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the triangle rule**"),
            proof(
                [
                    (
                        r"x_1+x_2+x_3\in\{\pm1,\pm3\}",
                        "Three numbers, each +1 or −1. Their sum is odd, so never 0.",
                    ),
                    (r"(x_1+x_2+x_3)^2\ge1", "Square it."),
                    (r"3+2\,(x_1x_2+x_2x_3+x_1x_3)\ge1", "Multiply out, with x² = 1."),
                    (
                        r"X_{12}+X_{23}+X_{13}\ge-1",
                        "A straight rule. The SDP alone only knows that the square is ≥ 0, so ≥ −3/2.",
                    ),
                    (
                        r"X_{12}-X_{23}-X_{13}\ge-1",
                        "Flip the sign of one friend for the three other versions.",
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
    **How far does this go?** The code below settled one random party of 24 friends with 39 SDPs in half a second, instead of 8,388,608 splits. [Rendl and others](https://doi.org/10.1007/s10107-008-0235-8) (2010) combine both ideas with a faster solver.

    But there is no promise. Try "five equal rivals": when everybody looks alike, every box looks alike too, and each extra friend can double the work.

    ### When it goes wrong

    | Trouble | Smallest example | What to do |
    | :-- | :-- | :-- |
    | No table obeys all rules | $X_{11} = -1$ | the solver reports "infeasible"; look for rules that clash |
    | Best value never reached | make $x$ small with $\begin{pmatrix}x&1\\1&y\end{pmatrix} \succeq 0$: any $x > 0$ works, but $x = 0$ doesn't | add a limit, such as $y \le 100$ |
    | No room inside | $X_{11} = 0$ forces a whole row to be 0 | remove that row and column |
    | No floor at all | Motzkin's landscape in section 8 | multiply by a helper, or use a larger one |
    | The place is wrong | two equal valleys, section 9 | read all of them, or use a magnet |
    | The bound is loose | the ring: 4.52, but the best split has 4 | add rules or split into cases (section 11), or accept the bound |

    ## Putting it together

    Eight friends, 128 possible splits. The SDP gives the bound, and random cuts give real teams.
    **Click two friends to start or end a quarrel. Can you draw a party where the bound proves the best split?** In random parties it nearly always does; the "stubborn party" is an exception.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("party")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    With 8 friends you can still check all splits. With 60 there are more than 10¹⁷, but the solver below needs well under a second for the bound.

    ## The code

    The solver needs only NumPy. For real work, use a library: you write the rules, and it does the rest.
    """)
    return


@app.cell(hide_code=True)
def _():
    def _cut(start, stop):
        return mo.md("```python\n" + SDP[SDP.index(start) : SDP.index(stop)].strip() + "\n```")

    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Library": mo.md("""
    [CVXPY](https://www.cvxpy.org) turns the rules into the standard form and calls a solver. (Run this on your own computer: `uv add cvxpy`.)

    ```python
    import cvxpy as cp
    import numpy as np

    W = np.zeros((5, 5))  # five friends in a ring of quarrels
    for i in range(5):
        W[i, (i + 1) % 5] = W[(i + 1) % 5, i] = 1

    X = cp.Variable((5, 5), PSD=True)  # the cone
    score = cp.sum(cp.multiply(W, 1 - X)) / 4  # a straight goal
    problem = cp.Problem(cp.Maximize(score), [cp.diag(X) == 1])  # straight rules
    problem.solve()
    print(round(problem.value, 4))  # 4.5225
    ```
    """),
                    "Solver": _cut("def solve_sdp", "def split("),
                    "Split": _cut("def split(", "def exact_split"),
                    "Exact split": _cut("def exact_split", "def lowest_point"),
                    "Lowest point": _cut("def lowest_point", "def lowest_place"),
                    "Many zeros": mo.md(
                        """
    The function finds the groups of section 6.

    ```python
    """
                        + SDP[SDP.index("def small_groups") : SDP.index("if __name__")].strip()
                        + """
    ```

    Clarabel, called from CVXPY, does the same and then solves with small walls. (Run this on your own computer.)

    ```python
    import cvxpy as cp
    import numpy as np

    n = 81  # a big ring of quarrels, nearly all zeros
    W = np.zeros((n, n))
    for i in range(n):
        W[i, (i + 1) % n] = W[(i + 1) % n, i] = 1
    goal = (np.diag(W.sum(1)) - W) / 4

    # Ask for the receipt of section 4: it has the zeros of the goal, the table X does not.
    y = cp.Variable(n)
    problem = cp.Problem(cp.Minimize(cp.sum(y)), [cp.diag(y) - goal >> 0])
    for small_walls in (True, False):
        problem.solve(solver="CLARABEL", chordal_decomposition_enable=small_walls)
        print(round(problem.value, 3), problem.solver_stats.solve_time)  # 80.97 both times
    ```
    """
                    ),
                    "Landscapes": _cut("def _floor", "def all_places"),
                    "Tied valleys": _cut("def all_places", "def small_groups"),
                    "Cones": mo.md("""
    CVXPY picks the right cone and solver by itself. (Run this on your own computer.)

    ```python
    import cvxpy as cp
    import numpy as np

    # Ice cream cone: the smallest circle around four houses
    houses = np.array([[0, 0], [4, 0], [1, 3], [3, 2]])
    centre, radius = cp.Variable(2), cp.Variable()
    near = [cp.SOC(radius, house - centre) for house in houses]  # length <= radius
    cp.Problem(cp.Minimize(radius), near).solve()
    print(centre.value.round(3), radius.value.round(3))  # [2. 1.] 2.236

    # Exponential cone: the least surprising die with an average of 4.5
    chance = cp.Variable(6)
    rules = [cp.sum(chance) == 1, np.arange(1, 7) @ chance == 4.5]
    cp.Problem(cp.Maximize(cp.sum(cp.entr(chance))), rules).solve()
    print(chance.value.round(3))  # [0.054 0.079 0.114 0.165 0.24 0.347]

    # Power cone: share 10 hours between two jobs, where x hours cost x^1.5 and 2 x^1.5
    hours, cost = cp.Variable(2), cp.Variable(2)
    rules = [cp.sum(hours) == 10, cp.PowCone3D(cost, np.ones(2), hours, 2 / 3)]  # cost^(2/3) >= |hours|
    cp.Problem(cp.Minimize(cost[0] + 2 * cost[1]), rules).solve()
    print(hours.value.round(3))  # [8. 2.]
    ```
    """),
                    "Try it": mo.md(
                        "```python\n" + SDP[SDP.index("if __name__") :].strip() + "\n```"
                    ),
                }
            ),
            mo.download(
                SDP.encode(), filename="sdp.py", label="Download sdp.py", mimetype="text/x-python"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Your turn: write the goal as a table

    `W[i, j]` says how bad the quarrel between friends i and j is. Return a symmetric table G so that ⟨G, X⟩ is the total of the quarrels across the teams when X[i, j] = x[i] · x[j]. **Repair the function until all tests pass.** Section 2 has the score.
    """)
    return


@app.cell(hide_code=True)
def _():
    attempt = mo.ui.code_editor(
        value=dedent("""
        def goal_table(W):
            return -W / 4
        """).strip(),
        language="python",
        min_height=90,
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
    mo.ui.anywidget(
        MatchingWidget(
            question="What explains it?",
            left=[
                "The best point can lie between the corners",
                "There are no false summits",
                "The SDP score is never below the best split",
                "A random line gives good teams",
                "Prices prove a bound",
                "The solver knows how far it has to go",
                "Negative eigenvalues are set to 0",
                "A chain needs only small walls",
                "Motzkin's landscape has no plain floor",
                "The place in the receipt is a hill",
                "A box can be thrown away",
                "A length needs no big table",
            ],
            right=[
                "every real split is an allowed table",
                "at the balance point, the gap is n times μ",
                "the walls are curved",
                "that is the way back to the wall",
                "a mix of allowed tables is allowed",
                "two tables without negative directions have ⟨S, X⟩ ≥ 0",
                "arrows that point apart are often separated",
                "never negative does not mean sum of squares",
                "arrows of the shared friends can be turned to agree",
                "the ice cream cone has ν = 2 in any dimension",
                "it is the average of several valleys",
                "its bound can't beat the best split found",
            ],
            correct_matches={
                0: 2,
                1: 4,
                2: 0,
                3: 6,
                4: 5,
                5: 1,
                6: 3,
                7: 8,
                8: 7,
                9: 10,
                10: 11,
                11: 9,
            },
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>All friends, quarrels, swings and prices are invented. The proofs assume quarrels that aren't negative. Stated without proof: that the best price equals the best score when both sides have room inside, that the ratio's worst angle gives 0.878 (the picture shows it; the paper proves it), that a polynomial in one variable without negative values is a sum of two squares, the number of rounds, Hilbert's three cases, that a helper always exists (Artin, 1927), that the exponential and power cones have ν = 3, and that a walk through the inside ends in a mix of all valleys. Not covered: landscapes whose floor is only a bound, and problems that mix whole and ordinary unknowns. To go further, read [Vandenberghe and Andersen](https://doi.org/10.1561/2400000006) on zeros, and [Vandenberghe and Boyd's survey](https://doi.org/10.1137/1038003).</small>
    """)
    return


if __name__ == "__main__":
    app.run()
