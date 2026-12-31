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
# title = "Random matrices: the laws of large tables of luck"
# summary = "Fill a table with random numbers and watch its eigenvalues form a half circle, keep their distance like prime numbers do, and follow a strange new curve at the edge. Then use these laws to tell luck from real patterns in data, make a hidden picture appear at a sharp threshold, open the line into a disc, add two tables, find hubs in networks, and tame huge entries."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Random matrices")

with app.setup:
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour: blue = eigenvalues, purple = the law, green = a real signal or the truth,
    # orange = without repulsion (or crossed pairs), red = a special point.

    RMT = '''"""Random matrices in NumPy: make them, compare them with the laws, find what is real."""

import numpy as np


def mirror_table(n, rng, entries="bell"):
    """A symmetric table whose entries have variance 1/n."""
    raw = rng.normal(size=(n, n)) if entries == "bell" else rng.choice([-1.0, 1.0], size=(n, n))
    upper = np.triu(raw)
    return (upper + np.triu(raw, 1).T) / np.sqrt(n)


def semicircle(x):
    """Density of the eigenvalues of a large mirror table."""
    return np.sqrt(np.maximum(0, 4 - np.asarray(x) ** 2)) / (2 * np.pi)


def gaps(eigenvalues):
    """Gaps between neighbours in the middle half, in units of the average gap there."""
    n = len(eigenvalues)
    x = np.sort(eigenvalues)[n // 4 : n - n // 4]
    step = np.diff(x) * n * semicircle((x[1:] + x[:-1]) / 2)
    return step / step.mean()


def luck_edges(p, n):
    """Where the eigenvalues of pure luck end, for p quantities measured n times."""
    q = p / n
    return (1 - np.sqrt(q)) ** 2 * (q <= 1), (1 + np.sqrt(q)) ** 2


def real_patterns(data):
    """Eigenvalues above the edge of luck, their patterns, and an estimate of the true strengths.

    `data` has one row per measurement and one column per quantity. Each column needs
    average 0, and noise of variance 1.
    """
    n, p = data.shape
    q = p / n
    values, vectors = np.linalg.eigh(data.T @ data / n)
    edge = luck_edges(p, n)[1]
    # 1 in 20 tables of pure luck passes this line (Tracy-Widom)
    slack = 0.98 * (np.sqrt(n) + np.sqrt(p)) * np.cbrt(1 / np.sqrt(n) + 1 / np.sqrt(p)) / n
    keep = values > edge + slack
    top = values[keep][::-1]
    # luck pushes a true strength s up to s * (1 + q / (s - 1)); solve that for s
    middle = top + 1 - q
    strengths = (middle + np.sqrt(middle**2 - 4 * top)) / 2
    return top, vectors[:, keep][:, ::-1], strengths


def network_table(n, friends, rng):
    """Mostly zeros: each pair is linked with a small chance, by +1 or -1."""
    linked = np.triu(rng.random((n, n)) < friends / (n - 1), 1)
    table = linked * rng.choice([-1.0, 1.0], size=(n, n))
    return (table + table.T) / np.sqrt(friends)


def hub_eigenvalue(friends_of_hub, friends):
    """Where a hub's eigenvalue sits, or None if the heap hides it (good for 10 or more friends)."""
    ratio = friends_of_hub / friends
    return ratio / np.sqrt(ratio - 1) if ratio > 2 else None


def heavy_table(n, tail, rng, cap=np.inf):
    """Entries larger than t have the chance t^-tail. `cap` limits their size."""
    size = np.minimum(cap, (1 - rng.random((n, n))) ** (-1 / tail))
    table = np.triu(size * rng.choice([-1.0, 1.0], size=(n, n)))
    table = table + np.triu(table, 1).T
    if tail > 2 or np.isfinite(cap):
        return table / np.sqrt(n * np.mean(table**2))
    return table / n ** (1 / tail)


def random_turn(n, rng):
    """A rotation that prefers no direction."""
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.sign(np.diag(r))


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    heap = np.linalg.eigvalsh(mirror_table(1000, rng, "coin"))
    print("ends of the heap:", heap[[0, -1]].round(2))

    step = np.concatenate([gaps(np.linalg.eigvalsh(mirror_table(200, rng))) for _ in range(20)])
    print("gaps below 1/4 of the average:", (step < 0.25).mean().round(3))

    data = rng.normal(size=(400, 100))
    data[:, 0] *= 2  # one real pattern of strength 4
    top, pattern, strength = real_patterns(data)
    print("above the edge:", top.round(2), "true strength about", strength.round(2))

    turn = random_turn(200, rng)
    signs = np.diag(np.tile([-1.0, 1.0], 100))
    total = np.linalg.eigvalsh(signs + turn @ signs @ turn.T)
    print("share of the sum beyond 1.8:", (np.abs(total) > 1.8).mean().round(2))

    for friends in (3, 100):
        top = np.linalg.eigvalsh(network_table(1000, friends, rng))[-1]
        print(friends, "friends each, largest eigenvalue:", top.round(2))

    for cap in (np.inf, 5):
        table = heavy_table(1000, 1.5, rng, cap)
        print("cap", cap, "largest:", np.linalg.eigvalsh(table)[-1].round(2), "entry:", np.abs(table).max().round(2))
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
    const C = { ask: "#257de0", van: "#e8710a", luck: "#8b5cf6", good: "#0f9d76", bad: "#e5383b", grey: "#8a8f98" }, sum = a => a.reduce((x, y) => x + y, 0);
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

    // ---- random numbers and eigenvalues
    const dice = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    const bells = r => () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
    const ENTRY = {
      "bell curve": r => bells(r), "coin flips ±1": r => () => r() < .5 ? -1 : 1, "even spread": r => () => Math.sqrt(12) * (r() - .5),
      "wild (heavy tails)": r => () => (r() < .5 ? -1 : 1) * Math.pow(1 - r(), -1 / 1.2),
    };
    // A mirror-symmetric table with entries of variance 1/n
    const mirror = (n, draw, scale = 1 / Math.sqrt(n)) => { const A = Array.from({ length: n }, () => new Float64Array(n)); for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) A[i][j] = A[j][i] = draw() * scale; return A; };
    // Householder: to a table with three diagonals and the same eigenvalues. Changes A.
    function three(A) {
      const n = A.length, d = new Float64Array(n), e = new Float64Array(n), p = new Float64Array(n);
      for (let i = n - 1; i > 0; i--) {
        const u = A[i]; let s = 0; for (let k = 0; k < i; k++) s += u[k] * u[k];
        const off = s - u[i - 1] * u[i - 1]; if (off < 1e-30) { e[i] = u[i - 1]; d[i] = u[i]; continue; }
        const g = u[i - 1] > 0 ? -Math.sqrt(s) : Math.sqrt(s), h = s - u[i - 1] * g; e[i] = g; d[i] = u[i]; u[i - 1] -= g; p.fill(0, 0, i);
        for (let j = 0; j < i; j++) { const a = A[j], uj = u[j]; let t = a[j] * uj; for (let k = 0; k < j; k++) { t += a[k] * u[k]; p[k] += a[k] * uj; } p[j] += t; }
        let f = 0; for (let j = 0; j < i; j++) { p[j] /= h; f += p[j] * u[j]; } f /= 2 * h; for (let j = 0; j < i; j++) p[j] -= f * u[j];
        for (let j = 0; j < i; j++) { const a = A[j], uj = u[j], pj = p[j]; for (let k = 0; k <= j; k++) a[k] -= uj * p[k] + pj * u[k]; }
      }
      d[0] = A[0][0]; return [d, e];
    }
    // Eigenvalues of a three-diagonal table (QL with shifts), in order
    function ql(d, e) {
      const n = d.length; e = Float64Array.from(e); d = Float64Array.from(d); for (let i = 1; i < n; i++) e[i - 1] = e[i]; e[n - 1] = 0;
      for (let l = 0; l < n; l++) for (let turn = 0; turn < 60; turn++) {
        let m = l; for (; m < n - 1; m++) if (Math.abs(e[m]) <= 2.3e-16 * (Math.abs(d[m]) + Math.abs(d[m + 1]))) break; if (m === l) break;
        let g = (d[l + 1] - d[l]) / (2 * e[l]), r = Math.hypot(g, 1), s = 1, c = 1, p = 0, i = m - 1; g = d[m] - d[l] + e[l] / (g + (g < 0 ? -r : r));
        for (; i >= l; i--) { let f = s * e[i]; const b = c * e[i]; r = Math.hypot(f, g); e[i + 1] = r; if (r === 0) { d[i + 1] -= p; e[m] = 0; break; } s = f / r; c = g / r; g = d[i + 1] - p; r = (d[i] - g) * s + 2 * c * b; p = s * r; d[i + 1] = g + p; g = c * r - b; }
        if (r === 0 && i >= l) continue; d[l] -= p; e[l] = g; e[m] = 0;
      }
      return d.sort();
    }
    const eigen = A => ql(...three(A));
    // Bell-curve tables of kind 1 (real), 2 (complex), 4 (quaternion), drawn directly in three-diagonal form (Dumitriu and Edelman)
    const chi2 = (k, z) => { if (k > 60) { const a = 2 / (9 * k); return k * Math.pow(1 - a + z() * Math.sqrt(a), 3); } let s = 0; while (k-- > 0) s += z() ** 2; return s; };
    const slim = (n, kind, z, keep = n) => { const d = new Float64Array(keep), e = new Float64Array(keep), s = 1 / Math.sqrt(kind * n); for (let i = 0; i < keep; i++) { d[i] = z() * Math.SQRT2 * s; if (i) e[i] = Math.sqrt(chi2(kind * (n - i), z)) * s; } return ql(d, e); };
    // Eigenvalues of any real table, as points [x, y]: Hessenberg form, then QR with complex shifts
    function plane(A) {
      const n = A.length; A = A.map(r => Float64Array.from(r));
      for (let m = 1; m < n - 1; m++) { let b = m; for (let i = m; i < n; i++) if (Math.abs(A[i][m - 1]) > Math.abs(A[b][m - 1])) b = i; const x = A[b][m - 1]; if (!x) continue; if (b !== m) { [A[b], A[m]] = [A[m], A[b]]; for (const r of A) [r[b], r[m]] = [r[m], r[b]]; }
        const y = new Float64Array(n), M = A[m]; for (let i = m + 1; i < n; i++) { const q = A[i][m - 1] / x; y[i] = q; if (q) { const a = A[i]; for (let j = m - 1; j < n; j++) a[j] -= q * M[j]; } } for (const r of A) { let s = 0; for (let i = m + 1; i < n; i++) s += y[i] * r[i]; r[m] += s; } }
      const R = A, I = A.map(() => new Float64Array(n)), out = []; let hi = n - 1, turn = 0; const C1 = new Float64Array(n), Sr = new Float64Array(n), Si = new Float64Array(n);
      const root = (x, y) => { const r = Math.hypot(x, y), a = Math.sqrt((r + Math.abs(x)) / 2), b = a ? y / (2 * a) : 0; return x >= 0 ? [a, b] : [Math.abs(b), y < 0 ? -a : a]; };
      while (hi >= 0) {
        let lo = hi; for (; lo > 0; lo--) { const s = Math.abs(R[lo][lo]) + Math.abs(I[lo][lo]) + Math.abs(R[lo - 1][lo - 1]) + Math.abs(I[lo - 1][lo - 1]); if (Math.hypot(R[lo][lo - 1], I[lo][lo - 1]) < 1e-14 * (s || 1)) break; }
        if (lo === hi || turn > 200) { out.push([R[hi][hi], I[hi][hi]]); hi--; turn = 0; continue; } turn++;
        // the corner eigenvalue nearest to the last entry becomes the shift
        const ar = R[hi - 1][hi - 1], ai = I[hi - 1][hi - 1], dr = R[hi][hi], di = I[hi][hi], br = R[hi - 1][hi], bi = I[hi - 1][hi], cr = R[hi][hi - 1], ci = I[hi][hi - 1], tr = (ar - dr) / 2, ti = (ai - di) / 2;
        const [qr, qi] = root(tr * tr - ti * ti + br * cr - bi * ci, 2 * tr * ti + br * ci + bi * cr), sg = tr * qr + ti * qi > 0 ? 1 : -1; let sr = dr + tr - sg * qr, si = di + ti - sg * qi; if (turn % 12 === 0) { sr += Math.abs(cr); si += Math.abs(ci) / 2; }
        for (let i = lo; i <= hi; i++) { R[i][i] -= sr; I[i][i] -= si; }
        for (let k = lo; k < hi; k++) { const Rk = R[k], Ik = I[k], Rn = R[k + 1], In = I[k + 1], x = Rk[k], xi = Ik[k], y = Rn[k], yi = In[k], a = Math.hypot(x, xi), r = Math.hypot(a, y, yi); let c, s, t; if (!r) { c = 1; s = t = 0; } else if (!a) { c = 0; s = y / r; t = -yi / r; } else { c = a / r; s = (x * y + xi * yi) / (a * r); t = (xi * y - x * yi) / (a * r); }
          C1[k] = c; Sr[k] = s; Si[k] = t; for (let j = k; j <= hi; j++) { const p = Rk[j], q = Ik[j], u = Rn[j], v = In[j]; Rk[j] = c * p + s * u - t * v; Ik[j] = c * q + s * v + t * u; Rn[j] = c * u - s * p - t * q; In[j] = c * v - s * q + t * p; } }
        for (let k = lo; k < hi; k++) { const c = C1[k], s = Sr[k], t = Si[k]; for (let i = lo; i <= Math.min(k + 1, hi); i++) { const p = R[i][k], q = I[i][k], u = R[i][k + 1], v = I[i][k + 1]; R[i][k] = c * p + s * u + t * v; I[i][k] = c * q + s * v - t * u; R[i][k + 1] = c * u - s * p + t * q; I[i][k + 1] = c * v - s * q - t * p; } }
        for (let i = lo; i <= hi; i++) { R[i][i] += sr; I[i][i] += si; }
      }
      return out;
    }
    // The eigenvector of the largest eigenvalue: shifted power steps with memory (Lanczos), rebuilt from the small table
    function topVector(A, steps = 70) {
      const n = A.length, r = dice(5), z = bells(r); let v = Float64Array.from({ length: n }, z), s = Math.hypot(...v); v = v.map(x => x / s); const V = [v], a = [], b = [];
      for (let k = 0; k < Math.min(steps, n); k++) { const w = new Float64Array(n); for (let i = 0; i < n; i++) { const Ai = A[i], x = V[k][i]; if (x) for (let j = 0; j < n; j++) w[j] += x * Ai[j]; } let q = 0; for (let i = 0; i < n; i++) q += w[i] * V[k][i]; a.push(q); for (let t = 0; t < 2; t++) for (const u of V) { let c = 0; for (let i = 0; i < n; i++) c += w[i] * u[i]; for (let i = 0; i < n; i++) w[i] -= c * u[i]; } const g = Math.hypot(...w); if (g < 1e-10 || k === Math.min(steps, n) - 1) break; b.push(g); V.push(w.map(x => x / g)); }
      // inverse step on the small table: solving (top − T) y = v just above the top is always safe
      const m = a.length, top = ql(Float64Array.from(a), Float64Array.from([0, ...b.slice(0, m - 1)])).at(-1), mu = top + 1e-10 * (1 + Math.abs(top)); let y = Array(m).fill(1);
      for (let t = 0; t < 3; t++) { const c = [mu - a[0]], f = [y[0]]; for (let i = 1; i < m; i++) { const w = b[i - 1] / c[i - 1]; c.push(mu - a[i] - w * b[i - 1]); f.push(y[i] + w * f[i - 1]); } y[m - 1] = f[m - 1] / c[m - 1]; for (let i = m - 2; i >= 0; i--) y[i] = (f[i] + b[i] * y[i + 1]) / c[i]; const q = Math.hypot(...y); y = y.map(x => x / q); }
      const out = new Float64Array(n); y.forEach((c, k) => { for (let i = 0; i < n; i++) out[i] += c * V[k][i]; }); s = Math.hypot(...out); return [top, out.map(x => x / s)];
    }
    const gram = (p, n, draw) => { const X = Array.from({ length: p }, () => Float64Array.from({ length: n }, draw)); return [X, X.map((a, i) => { const row = new Float64Array(p); for (let j = 0; j <= i; j++) { let s = 0; const b = X[j]; for (let k = 0; k < n; k++) s += a[k] * b[k]; row[j] = s / n; } return row; })]; };
    const semi = (x, v = 1) => Math.sqrt(Math.max(0, 4 * v - x * x)) / (2 * Math.PI * v);
    const mp = (x, q) => { const a = (1 - Math.sqrt(q)) ** 2, b = (1 + Math.sqrt(q)) ** 2; return x > a && x < b ? Math.sqrt((b - x) * (x - a)) / (2 * Math.PI * q * x) : 0; };
    const ZETA = [88,156,92,27,162,154,101,94,64,149,58,32,122,136,109,88,100,112,74,84,96,93,163,81,117,112,147,51,31,131,138,95,61,95,64,86,146,158,89,86,139,72,55,143,78,115,104,109,83,61,144,94,107,50,56,178,106,84,141,117,107,95,62,120,35,92,138,72,113,156,58,98,51,144,167,65,113,79,38,173,84,121,135,36,81,79,130,90,70,82,184,118,113,109,52,94,107,92,128,47,95,145,46,131,106,89,125,97,55,97,125,174,100,69,41,181,58,76,75,135,100,67,89,111,127,148,89,99,127,43,103,122,56,84,125,190,41,89,46,110,96,125,97,131,116,108,61,136,103,117,44,104,97,27,172,46,161,108,83,86,149,78,119,80,81,100,175,49,78,106,119,43,177,42,91,73,101,142,147,155,53,106,55,100,53,144,131,53,86,121,90,128,80,111,60,182,67,112,66,93,205,28,102,79,131,79,73,57,89,206,26,169,113,88,48,213,47,45,156,57,35,178,119,78,107,119,22,138,51,155,133,70,148,105,83,110,25,171,33,113,102,84,120,93,52,147,216,58,24,113,128,75,76,144,121,99,52,107,99,59,132,124,49,110,97,227,42,73,145,54,114,96,89,73,33,187,104,115,77,86,131,49,170,72,130,104,77,53,148,116,86,107,80,50,121,63,109,145,136,135,56,115,97,90,62,96,135,73,108,103,95,92,127,38,137,151,53,83,125,107,150,121,41,111,40,76,156,100,86,52,122,172,48,119,144,124,60,58,92,147,42,159,68,108,126,78,107,26,150,21,189,167,64,98,107,63,130,88,97,96,65,97,110,33,234,54,112,57,172,63,100,84,154,55,93,166,41,121,64,80,114,116,70,116,78,132,178,92,62,141,31,112,73,92,82,174,98,85,73,43,205,28,170,108,24,152,106,102,124,43,137,108,67,61,82,147,64,84,182,104,146,65,60,67,166,136,48,14,178,93,72,148,91,93,70,97,71,164,112,108,147,58,106,57,110,106,102,41,124,95,125,98,72,142,133,61,175,63,41,72,121,164,124,48,88,101,72,108,80,98,134,134,94,77,176,57,124,60,90,68,136,80,75,120,115,109,117,81,71,134,87,152,39,146,92,139,38,57,150,119,77,68,113,50,82,212,136,80,95,72,112,73,104,85,121,101,57,170,83,72,38,184,75,113,111,94,126,81,110,123,118,50,87,57,117,56,188,57,150,38,154,107,121,90,81,88,107,84,95,93,164,109,21,84,118,128,46,145,37,253,80,60,112,47,127,112,32,187,41,82,73,171,73,98,176,67,79,115,50,145,110,113,84,103,83,90,107,76,83,128,62,112,182,74,103,116,106,101,75,59,110,74,101,169,58,126,121,25,78,119,198,74,79,83,125,95,138,84,52,97,123,84,72,67,130,138,116,130,113,42,142,41,134,51,121,167,59,51,139,35,199,61,79,67,146,116,74,192,112,28,92,128,24,176,16,131,97,121,69,133,92,140,73,133,66,136,53,115,67,112,180,53,70,123,77,58,56,216,40,186,89,111,77,97,63,183,61,57,57,105,173,78,101,93,95,108,147,60,73,135,102,140,86,70,106,91,86,70,153,45,145,56,80,169,169,83,83,93,50,88,124,102,96,108,120,90,57,110,120,59,142,91,149,53,156,62,112,98,127,36,111,94,73,103,54,185,159,70,25,155,114,98,119,31,147,54,133,104,76,137,79,85,62,138,50,125,224,44,54,174,104,65,38,78,174,45,164,32,123,89,141,41,185,84,113,70,75,76,174,116,80,87,108,36,95,133,99,62,122,100,203,45,104,124,53,122,103,47,142,46,98,148,112,116,55,56,177,47,98,193,61,125,77,112,25,165,105,98,49,63,108,151,57,137,148,125,70,78,76,147,48,97,136,66,191,13,98,102,72,106,147,97,82,100,121,157,102,42,124,59,100,95,52,133,128,119,52,102,139,105,129,43,141,87,71,92,171,55,96,79,144,88,62,94,39,143,184,110,134,51,63,115,97,109,94,64,152,27,121,100,155,82,79,121,52,172,91,80,68,213,33,88,135,39,59,159,84,79,87,155,100,111,100,146,74,111,51,89,69,104,168,123,40,100,88,121,37,140,156,65,99,163,84,37,179,44,103,80,105,99,65,102,89,168,86,145,80,122,24,103,124,147,77,81,61,142,117,62,91,99,140,29,85,180,118,154,65,71,58,162,70,46,133,87,76,185,53,120,58,73,221,69,94,49,129,114,76,110,162,51,105,60,39,157,70,133,114,130,118,86,90,124,96,49,91,146,54,89,145,79,101,103,116,71,94,114,112,95,157,88,95,94,58,75,130,97,131,43,86,90,122,211,47,100,128,43,148,42,82,126,139,93,82,87,93,101,101,72,73,209,77,117,71,96,175,22,140,74,46,123,50,126,156,118,18,186,48,106,125,119,96,79,46,160,152,18,89,144,97,36,109,116,82,91,171,141,131,16,108,73,77,132,113,68,85,167,46,87,90,162,92,94,110,94,35,215,64,114,95,52,114,124,60,65,93,126,172,12,167,132,84,69,117,111,71,117,43,97,130,129,143,43,50,102,89,159,79,165,87,95,78,140,57,88,139,58,73,117,86,100,112,140,87,119,131,92,26,118,93,122,118,152,17,98,77,105,113,129,67,60,140,144,144,52,116,135,34,117,16,118,182,44,73,156,81,131,56,105,124,125], SPIN = [159,21,107,122,58,112,74,90,50,154,67,14,219,204,46,183,84,118,55,104,44,139,95,68,67,154,134,22,114,17,182,136,68,48,197,26,119,132,82,109,53,49,152,69,155,147,100,30,107,119,60,92,87,157,108,83,96,79,89,99,170,65,151,49,129,34,103,125,150,129,108,37,55,71,122,110,61,167,81,88,92,59,92,48,234,58,122,48,147,146,81,96,113,103,227,14,78,51,40,139,100,130,221,25,64,254,94,42,114,98,56,121,84,112,19,115,34,135,66,154,77,258,99,73,50,124,43,113,73,15,52,176,87,153,41,115,137,47,102,122,164,83,129,32,128,128,149,91,80,25,161,91,69,147,41,39,158,84,77,108,100,130,232,121,99,55,51,139,148,70,106,108,117,56,69,118,86,149,28,87,114,76,73,138,161,64,129,87,31,96,147,44,73,204,31,110,73,102,212,47,148,71,132,49,34,130,75,240,87,73,60,155,98,86,81,149,45,149,27,151,63,142,79,160,112,29,131,37,39,255,96,147,34,140,44,31,126,88,64,136,149,98,229,112,59,75,31,177,113,93,35,155,10,82,73,97,84,182,79,69,219,26,62,68,100,64,130,113,53,84,81,173,93,25,154,169,52,145,18,13,144,111,47,120,193,88,95,169,69,40,47,182,38,111,186,55,124,144,50,131,42,117,91,88,94,197,135,31,101,207,57,25,84,165,132,80,49,111,116,124,59,145,53,84,44,140,202,57,76,75,79,43,138,95,140,61,59,50,122,189,89,99,81,95,119,74,90,155,60,128,70,218,50,69,157,72,103,121,47,230,38,105,168,139,35,91,99,140,38,84,73,135,14,126,69,121,15,71,192,145,51,10,126,134,158,184,30,204,85,17,158,11,129,86,90,106,89,64,124,67,159,120,93,85,105,93,215,82,106,54,158,51,45,201,32,145,26,103,21,165,30,106,137,205,124,26,120,95,44,80,129,47,143,51,116,76,148,99,60,114,121,85,65,114,163,83,95,198,68,124,100,157,71,16,179,80,83,136,172,27,72,39,124,119,156,3,85,124,98,116,59,114,72,91,32,146,121,215,50,68,179,28,64,166,34,145,45,106,76,148,84,40,76,82,47,165,226,8,64,19,148,23,52,267,92,93,109,106,85,64,184,74,65,177,138,124,90,102,146,40,44,122,92,100,113,141,110,68,17,104,92,88,226,52,83,176,39,132,113,117,33,116,121,136,95,19,102,241,98,48,79,122,103,118,20,17,148,208,18,80,118,134,57,111,58,126,126,94,226,93,41,108,75,101,146,88,55,171,161,84,118,69,149,68,185,46,66,91,76,67,64,168,104,30,83,151,194,44,166,40,50,154,22,190,133,150,1,108,126,32,123,56,114,207,47,119,112,11,26,164,50,85,84,174,25,156,112,67,145,132,36,183,130,150,5,46,180,264,26,90,76,92,104,200,42,102,58,163,46,34,129,151,135,43,184,22,89,139,38,121,7,81,65,255,21,73,68,193,167,109,8,156,33,139,88,65,125,42,80,49,217,102,38,175,104,151,70,90,100,35,117,136,59,94,13,71,129,196,24,167,41,215,51,107,63,194,35,49,122,173,58,82,127,50,113,39,114,59,56,102,64,120,203,49,78,127,62,267,19,66,172,74,104,40,151,41,103,92,97,169,33,170,82,46,132,116,93,165,142,103,33,109,47,184,88,108,115,66,86,69,59,180,83,135,85,28,71,92,186,103,121,54,135,188,54,54,81,93,96,39,85,188,86,109,48,201,60,59,37,149,135,61,163,81,47,74,286,26,18,108,184,83,74,162,101,93,108,56,52,57,279,40,72,89,166,132,116,14,75,121,138,69,64,57,187,19,212,40,91,85,171,90,53,115,183,149,25,94,23,207,150,118,15,56,95,204,45,133,64,53,60,157,101,74,98,72,136,174,76,14,189,187,23,211,53,67,63,88,96,234,21,106,108,83,32,109,140,36,125,129,126,20,78,174,127,75,67,90,60,85,151,58,99,266,145,28,69,170,113,96,10,123,77,96,181,51,49,94,16,122,110,148,56,41,243,84,88,107,79,74,145,124,90,100,51,130,39,87,117,204,57,159,29,90,134,70,90,130,95,32,69,172,115,88,72,56,92,104,55,144,164,108,95,38,72,23,163,166,79,87,187,188,65,102,68,156,36,119,166,120,49,21,177,53,205,48,76,83,96,148,86,108,66,39,123,28,102,153,115,87,282,58,36,10,135,135,133,19,192,27,163,69,101,124,71,65,57,70,29,174,93,46,53,131,104,101,96,73,171,90,133,65,185,87,81,93,96,54,48,153,127,32,73,144,181,53,83,101,58,143,23,152,65,61,154,27,122,176,40,127,53,175,126,48,144,67,180,84,80,66,58,86,178,120,34,200,32,61,150,186,95,26,121,147,134,115,62,134,76,80,119,68,114,96,142,20,147,108,44,105,125,63,89,145,187,35,114,159,59,43,53,264,54,92,102,71,128,205,82,32,102,91,94,99,83,135,125,68,69,129,24,23,125,110,46,153,192,96,115,77,62,53,172,46,165,74,191,49,96,148,75,141,10,115,46,148,137,75,140,101,25,155,116,114,121,22,68,204,128,151,20,187,125,72,106,32,32,97,129,101,82,20,155,175,38,105,41,133,150,85,134,61,54,168,52,132,145,118,29,68,181,129,95,81,75,54,69,94,113,212], TW = [0,0,0,1,1,2,2,4,5,8,11,16,22,30,41,56,74,98,127,163,206,259,321,393,477,572,680,799,930,1071,1222,1382,1548,1718,1890,2061,2229,2391,2544,2686,2813,2925,3018,3093,3147,3180,3192,3183,3154,3106,3040,2958,2862,2754,2635,2507,2374,2236,2096,1954,1814,1676,1542,1412,1287,1169,1057,952,854,763,679,602,532,469,411,359,313,272,236,203,175,150,128,109,93,79,67,56,47,39,33,28,23,19,16,13,11,9,7,6,5,4,3,3,2,2,1,1,1,1,1];
    // ---- drawing
    const rect = (x, y, w, h, fill, more = {}) => make("rect", { x, y, width: Math.max(0, w), height: Math.max(0, h), fill, ...more }), end = { "text-anchor": "end" }, big = { class: "big" }, T = { ...C, law: C.luck, alone: C.van };
    const axis = (a, b, y) => make("line", { x1: a, x2: b, y1: y, y2: y, class: "axis" }), bar2 = (x, a, b, stroke, more = {}) => make("line", { x1: x, x2: x, y1: a, y2: b, stroke, "stroke-width": 2, ...more });
    const bead = (x, y, fill, r = 5, more = {}) => make("circle", { cx: x, cy: y, r, fill, ...more });
    const board = (el, high, ...tops) => { const root = h("div", "bd"), svg = make("svg", { viewBox: `0 0 700 ${high}` }), say = h("div", "say"); say.setAttribute("aria-live", "polite"); root.append(...tops, svg, say); el.append(root); return [svg, say]; };
    // A histogram of density in a frame [left, right, top, bottom] over [lo, hi], up to height `peak`
    const heap = (svg, vals, [L, R, U, D], lo, hi, bins, peak, fill = T.ask, total = vals.length) => {
      const c = new Float64Array(bins), w = (hi - lo) / bins; let out = 0; for (const v of vals) { const k = Math.floor((v - lo) / w); k >= 0 && k < bins ? c[k]++ : out++; }
      const X = v => L + (R - L) * (v - lo) / (hi - lo), Y = v => D - (D - U) * Math.min(1, v / peak); c.forEach((k, i) => { if (k) svg.append(rect(X(lo + i * w) + .5, Y(k / total / w), (R - L) / bins - 1, D - Y(k / total / w), fill, { "fill-opacity": .55 })); }); svg.append(axis(L, R, D)); return [X, Y, out];
    };
    const ticks = (svg, X, y, list, say = String) => list.forEach(v => svg.append(words(X(v), y, say(v), mid)));
    const curve = (svg, X, Y, f, lo, hi, stroke, more = {}, n = 240) => { const p = []; for (let i = 0; i <= n; i++) { const v = lo + (hi - lo) * i / n; p.push([X(v), Y(f(v))]); } svg.append(line(p, stroke, 2.5, more)); };
    const steps = (list, label, get, set, say = String) => knob(label, 0, list.length - 1, 1, () => list.indexOf(get()), i => set(list[i]), i => say(list[i]));
    const views = {};
    // 1. The heap of eigenvalues
    views.heap = ({ el }) => {
      let kind = "bell curve", n = 100, seed = 1; const [bar, set] = pick(Object.keys(ENTRY), v => { kind = v; draw(); }); bar.prepend(h("span", "", "entries:"));
      const [r1, s1] = steps([2, 5, 10, 30, 100, 400], "size n", () => n, v => { n = v; draw(); }), [svg, say] = board(el, 268, bar, box(r1, button("draw again", () => { seed++; draw(); })));
      function draw() {
        set(kind); s1(); svg.replaceChildren(); const z = ENTRY[kind](dice(seed * 97 + n)), turns = Math.max(1, Math.round((n < 100 ? 3000 : 800) / n)), all = []; let first; for (let i = 0; i < turns; i++) { const A = mirror(n, z); first ??= A.slice(0, 24).map(r => [...r.slice(0, 24)]); for (const v of eigen(A)) all.push(v); }
        const m = first.length, c = 180 / m, u = Math.sqrt(n); svg.append(words(10, 14, n > 24 ? `a 24 × 24 corner` : `one ${n} × ${n} table`, big)); first.forEach((r, i) => r.forEach((v, j) => svg.append(rect(10 + j * c, 28 + i * c, c - .6, c - .6, v > 0 ? T.ask : T.grey, { "fill-opacity": clamp(Math.abs(v) * u / 2.2, .06, 1) }))));
        svg.append(words(10, 226, "blue: positive, grey: negative")); const F = [235, 685, 28, 232], [X, Y, out] = heap(svg, all, F, -3, 3, 48, .5); curve(svg, X, Y, semi, -2, 2, T.law); ticks(svg, X, 250, [-3, -2, -1, 0, 1, 2, 3]); svg.append(words(235, 14, `eigenvalues of ${many(turns, "table")}, divided by √n`, big));
        const far = out / all.length; say.textContent = kind.startsWith("wild") ? `The law breaks: ${pct(far)} of the eigenvalues lie outside this picture. The variance is infinite. Section 9 looks closer.` : n < 10 ? "A small table still remembers what its entries look like. Make it larger." : n < 100 ? "The half circle appears. Now change the entries." : "Nothing of the entries is left, except their variance. Purple is the semicircle law.";
      }
      draw();
    };
    // 1b. Pairing the steps of a round trip
    const allPairs = list => { if (!list.length) return [[]]; const [a, ...rest] = list, out = []; rest.forEach((b, i) => allPairs(rest.filter((_, j) => j !== i)).forEach(p => out.push([[a, b], ...p]))); return out; };
    const holes = (pairs, m) => { const to = []; pairs.forEach(([a, b]) => { to[a] = b; to[b] = a; }); const seen = new Set(); let loops = 0; for (let i = 0; i < m; i++) if (!seen.has(i)) { loops++; for (let j = i; !seen.has(j); j = (to[j] + 1) % m) seen.add(j); } return (m / 2 + 1 - loops) / 2; };
    views.pairs = ({ el }) => {
      let m = 4, n = 2; const [bar, set] = pick(["2 steps", "4 steps", "6 steps", "8 steps"], v => { m = +v[0]; draw(); }), [r1, s1] = steps([1, 2, 3, 5, 10, 100], "size n", () => n, v => { n = v; draw(); }), [svg, say] = board(el, 250, bar, box(r1));
      function draw() {
        set(`${m} steps`); s1(); svg.replaceChildren(); const P = allPairs([...Array(m).keys()]).map(p => [p, holes(p, m)]).sort((a, b) => a[1] - b[1]), cols = m < 6 ? 3 : m === 6 ? 5 : 15, w = Math.min(230, 690 / cols), rows = Math.ceil(P.length / cols), hh = Math.min(150, 236 / rows); let flat = 0, total = 0;
        P.forEach(([p, g], i) => { const x = 8 + (i % cols) * w, y = (Math.floor(i / cols) + 1) * hh - (m === 8 ? 3 : 12), s = (w - 14) / m, weight = n ** (-2 * g), col = g ? T.alone : T.law, G = make("g", { opacity: Math.max(.1, weight) }); if (!g) flat++; total += weight; for (let k = 0; k < m; k++) G.append(bead(x + s * (k + .5), y, col, m === 8 ? 1.5 : m === 6 ? 3 : 5)); const q = Math.min(1, (hh - 20) / (s * (m - 1) / 2)); p.forEach(([a, b]) => { const u = x + s * (a + .5), v = x + s * (b + .5), r = (v - u) / 2; G.append(make("path", { d: `M${u} ${y}A${r} ${r * (m === 8 ? .55 : q)} 0 0 1 ${v} ${y}`, fill: "none", stroke: col, "stroke-width": m === 8 ? 1.2 : 2 })); }); svg.append(G); });
        say.textContent = `${many(P.length, "way")} to pair ${m} steps; ${flat} without a crossing. Average of λ^${m} for complex tables: ${+total.toFixed(4)}${n >= 100 ? `. Only the ${flat} uncrossed ways are left, and ${flat} is exactly what the half circle has.` : m === 2 ? ". Two steps can't cross." : ". Crossed ways (orange) fade when n grows."}`;
      }
      draw();
    };
    // 2. A two by two table
    views.two = ({ el }) => {
      let x = .9, b = .5; const [svg, say] = board(el, 262), P = v => 130 + 90 * v, Q = v => 130 - 90 * v, S = v => 470 + 130 * v / 1.35, Z = v => 130 - 72 * v, back = make("g"), dot = bead(0, 0, T.ask, 10, { class: "handle", tabindex: 0, role: "slider", "aria-label": "the table" }); svg.append(back, dot); svg.style.userSelect = "none";
      const put = (u, v) => { x = clamp(u, -1.2, 1.2); b = clamp(v, -1.15, 1.15); draw(); }; follow(svg, dot, (u, v) => put((u - 130) / 90, (130 - v) / 90)); arrows(dot, (u, v) => put(x + u * .1, b + v * .1));
      function draw() {
        back.replaceChildren(); const r = Math.hypot(x, b), at = { cx: P(x), cy: Q(b), "aria-valuenow": r.toFixed(2), "aria-valuetext": `gap ${(2 * r).toFixed(2)}` }; for (const k in at) dot.setAttribute(k, at[k]);
        back.append(words(18, 14, "drag the table", big), make("line", { x1: 18, x2: 242, y1: 130, y2: 130, class: "axis" }), bar2(130, 22, 238, T.grey, { "stroke-width": 1 }), words(242, 146, "half of a − d", end), words(136, 32, "b"));
        back.append(bead(130, 130, "none", 90 * r, { stroke: T.ask, "stroke-width": 1.5, "stroke-dasharray": "4 4" }), make("line", { x1: 130, y1: 130, x2: P(x), y2: Q(b), stroke: T.ask, "stroke-width": 3 }), bead(130, 130, T.bad, 4));
        back.append(words(320, 14, "eigenvalues while a − d changes", big), axis(320, 640, 240), words(640, 256, "half of a − d", end)); for (const s of [1, -1]) { back.append(line([[S(-1.3), Z(-1.3 * s)], [S(1.3), Z(1.3 * s)]], T.alone, 1.5, { "stroke-dasharray": "5 4" })); const p = []; for (let i = 0; i <= 80; i++) { const v = -1.3 + 2.6 * i / 80; p.push([S(v), Z(s * Math.hypot(v, b))]); } back.append(line(p, T.ask, 2.5)); }
        back.append(bar2(S(x), Z(r), Z(-r), T.ask, { "stroke-dasharray": "2 3" }), bead(S(x), Z(r), T.ask, 6), bead(S(x), Z(-r), T.ask, 6));
        say.textContent = r < .05 ? "Both eigenvalues are equal. You had to hit one single point of the plane: two numbers must vanish at the same time." : Math.abs(b) < .04 ? "With b = 0 the lines may cross. Any other b pushes them apart." : `The gap is ${(2 * r).toFixed(2)}, twice the distance from the red point. A small gap needs both a − d and b to be small.`;
      }
      draw();
    };
    // 2b. Gaps of many systems
    const GAP = { 1: s => Math.PI / 2 * s * Math.exp(-Math.PI * s * s / 4), 2: s => 32 / Math.PI ** 2 * s * s * Math.exp(-4 * s * s / Math.PI), 4: s => 2 ** 18 / (3 ** 6 * Math.PI ** 3) * s ** 4 * Math.exp(-64 * s * s / 9 / Math.PI), 0: s => Math.exp(-s) }, LAWS = { 0: "no repulsion", 1: "real", 2: "complex", 4: "quaternion" };
    const cdf = x => x <= -2 ? 0 : x >= 2 ? 1 : .5 + x * Math.sqrt(4 - x * x) / (4 * Math.PI) + Math.asin(x / 2) / Math.PI;
    const gapsOf = (kind, tables = 40, n = 60) => { const z = bells(dice(kind + 20)), out = []; for (let t = 0; t < tables; t++) { const v = slim(n, kind, z); for (let i = 15; i < 45; i++) out.push(n * (cdf(v[i + 1]) - cdf(v[i]))); } return out; };
    const SOURCES = {
      "random dots": [0, () => { const r = dice(4), v = Array.from({ length: 1200 }, () => -Math.log(1 - r())), m = mean(v); return v.map(q => q / m); }, "Dots thrown down independently. Tiny gaps are the most common ones, like buses that come in pairs."],
      "real tables": [1, () => gapsOf(1), "Mirror tables with real entries. Tiny gaps are rare."],
      "complex tables": [2, () => gapsOf(2), "Complex entries repel more strongly: a tiny gap now needs three numbers to vanish."],
      "quaternion tables": [4, () => gapsOf(4), "Entries with four parts (quaternions) repel the most. The beads are almost evenly spaced."],
      "drum: rectangle": [0, () => { const v = [], a = (Math.sqrt(5) - 1) / 2; for (let i = 1; i < 190; i++) for (let j = 1; j < 240; j++) { const e = i * i + a * j * j; if (e < 34000) v.push(e); } v.sort((p, q) => p - q); const w = v.slice(20000, 21201), m = (w.at(-1) - w[0]) / 1200; return w.slice(1).map((e, i) => (e - w[i]) / m); }, "Notes of a rectangular drum. A ball in a rectangle moves regularly, and its notes ignore each other."],
      "chain of 13 magnets": [1, () => SPIN.map(v => v / 100), "Energy levels of 13 coupled quantum magnets in a tilted field. No dice at all, but complicated enough to look like a random real table."],
      "prime numbers (zeta)": [2, () => ZETA.map(v => v / 100), "1,200 zeros of the zeta function, which controls how the prime numbers are spread. They keep their distance like a complex table."],
    };
    views.gaps = ({ el }) => {
      let now = "real tables"; const memo = {}, [bar, set] = pick(Object.keys(SOURCES), v => { now = v; draw(); }), [svg, say] = board(el, 290, bar);
      function draw() {
        set(now); svg.replaceChildren(); const [law, get, text] = SOURCES[now], g = memo[now] ??= get(), [X, Y] = heap(svg, g, [40, 560, 24, 200], 0, 3.5, 28, 1.25); svg.append(words(40, 14, "how common is each gap? (1 = the average gap)", big)); ticks(svg, X, 216, [0, 1, 2, 3]);
        [0, 1, 2, 4].forEach((k, i) => { const me = k === law, col = k ? T.law : T.alone; curve(svg, X, Y, GAP[k], 0, 3.5, col, { "stroke-opacity": me ? 1 : .22 }); svg.append(line([[575, 40 + i * 22], [598, 40 + i * 22]], col, 3, { "stroke-opacity": me ? 1 : .22 }), words(604, 44 + i * 22, LAWS[k], me ? { "font-weight": 700 } : {})); });
        svg.append(words(40, 246, "40 neighbours", big), axis(40, 660, 270)); let x = 0; const part = g.slice(100, 140), all = sum(part); [0, ...part].forEach(s => { x += s; svg.append(bead(40 + 620 * x / all, 270, law ? T.ask : T.alone, 4.5)); });
        say.textContent = `${text} ${pct(g.filter(s => s < .25).length / g.length)} of the gaps are shorter than a quarter of the average.`;
      }
      draw();
    };
    // 2c. A ruler: how much does the number of beads vary?
    views.ruler = ({ el }) => {
      let L = 10, at = .4, beads; const [r1, s1] = knob("ruler length", 1, 30, 1, () => L, v => { L = v; draw(); }), [r2, s2] = knob("move the ruler", 0, 1, .01, () => at, v => { at = v; draw(); }, () => ""), [svg, say] = board(el, 300, box(r1, r2));
      const prepare = () => { const r = dice(8), z = bells(r), lone = []; let x = 0; while (x < 6000) lone.push(x -= Math.log(1 - r())); const tables = []; for (let t = 0; t < 30; t++) tables.push([...slim(300, 1, z)].map(v => 300 * cdf(v)).filter(v => v > 50 && v < 250).map(v => v - 50)); const count = (a, s, l) => a.filter(v => v >= s && v < s + l).length, spread = (A, W) => Array.from({ length: 30 }, (_, i) => { const c = []; for (const a of A) for (let s = 0; s + i + 1 <= W; s += 5) c.push(count(a, s, i + 1)); const m = mean(c); return mean(c.map(v => (v - m) ** 2)); }); const parts = Array.from({ length: 30 }, (_, i) => lone.filter(v => v >= 200 * i && v < 200 * i + 200).map(v => v - 200 * i)); return { lone: parts[0], table: tables[0], a: spread(parts, 200), b: spread(tables, 200) }; };
      function draw() {
        beads ??= prepare(); s1(); s2(); svg.replaceChildren(); const W = 60, X = v => 20 + 660 * v / W, from = at * (W - L), row = (list, y, col, name) => { const c = list.filter(v => v >= from && v < from + L).length; svg.append(words(20, y - 16, name, big), axis(20, 680, y), rect(X(from), y - 10, X(L) - X(0), 20, T.grey, { "fill-opacity": .25, rx: 4 })); list.filter(v => v < W).forEach(v => svg.append(bead(X(v), y, col, 3.5))); svg.append(words(680, y - 16, `${c} beads under the ruler, ${L} expected`, end)); };
        row(beads.lone, 32, T.alone, "random dots"); row(beads.table, 88, T.ask, "eigenvalues"); svg.append(words(20, 124, "variance of the count, measured on 30 tables", big)); const x = i => 60 + 560 * i / 30, y = v => 274 - 136 * Math.min(1, v / 32); svg.append(axis(60, 620, 274), words(620, 292, "ruler length", end), words(52, y(30) + 4, "30", end), words(52, y(0) + 4, "0", end));
        svg.append(line(beads.a.map((v, i) => [x(i + 1), y(v)]), T.alone, 2.5), line(beads.b.map((v, i) => [x(i + 1), y(v)]), T.ask, 2.5), bar2(x(L), 138, 274, T.grey, { "stroke-width": 1 }), bead(x(L), y(beads.a[L - 1]), T.alone), bead(x(L), y(beads.b[L - 1]), T.ask)); say.textContent = `Under a ruler of length ${L}, the count of random dots is typically off by ${Math.sqrt(beads.a[L - 1]).toFixed(1)}, that of eigenvalues by only ${Math.sqrt(beads.b[L - 1]).toFixed(1)}. The first grows like √length, the second hardly at all.`;
      }
      draw();
    };
    // 2d. Moving entries
    views.dance = ({ el }) => {
      let c = 1, t = .5, memo = {}; const n = 12, [r1, s1] = knob("off-diagonal entries", 0, 1, .05, () => c, v => { c = v; draw(); }, v => pct(v)), [r2, s2] = knob("time", 0, 1, .01, () => t, v => { t = v; draw(); }, v => v.toFixed(2)), [svg, say] = board(el, 262, box(r1, r2)), z = bells(dice(12)), A = mirror(n, z, 1), B = mirror(n, z, 1);
      function draw() {
        s1(); s2(); svg.replaceChildren(); const F = memo[c] ??= Array.from({ length: 121 }, (_, k) => { const a = Math.PI * k / 120, u = Math.cos(a), v = Math.sin(a); return [...eigen(A.map((r, i) => Float64Array.from(r, (q, j) => (u * q + v * B[i][j]) * (i === j ? 1.41 : c))))]; }), X = k => 30 + 560 * k / 120, Y = v => 130 - 112 * v / Math.max(...F.flat().map(Math.abs)); let low = 9; F.forEach(v => { for (let i = 1; i < n; i++) low = Math.min(low, v[i] - v[i - 1]); });
        for (let i = 0; i < n; i++) svg.append(line(F.map((v, k) => [X(k), Y(v[i])]), c ? T.ask : T.alone, 2, { "stroke-opacity": .8 })); const k = Math.round(120 * t); svg.append(bar2(X(k), 12, 248, T.grey, { "stroke-width": 1 }), bar2(640, 12, 248, T.grey, { "stroke-width": 1 })); F[k].forEach(v => svg.append(bead(X(k), Y(v), c ? T.ask : T.alone, 4), bead(640, Y(v), c ? T.ask : T.alone, 6))); svg.append(words(640, 260, "now", mid));
        say.textContent = c ? c < .35 ? "Look closely where two lines seem to cross: they turn away just before they touch." : "Every entry changes smoothly, and no two lines ever touch. The beads push each other away." : "Without off-diagonal entries the eigenvalues are the diagonal entries themselves. They pass through each other.";
      }
      draw();
    };
    // 3. The largest eigenvalue
    views.edge = ({ el }) => {
      let n = 100, zoom = "zoom by n^(2/3)"; const store = {}, [bar, set] = pick(["as it is", "zoom by n^(2/3)"], v => { zoom = v; draw(); }), [r1, s1] = steps([10, 100, 1000], "size n", () => n, v => { n = v; draw(); }), more = k => { const s = store[n] ??= { z: bells(dice(n)), v: [] }; for (let i = 0; i < k; i++) s.v.push(slim(n, 1, s.z, Math.min(n, 80)).at(-1)); }, [svg, say] = board(el, 262, bar, box(r1, button("500 more tables", () => { more(500); draw(); })));
      function draw() {
        if (!store[n]) more(500); set(zoom); s1(); svg.replaceChildren(); const v = store[n].v, k = n ** (2 / 3), F = [30, 670, 28, 222];
        if (zoom === "as it is") { const [X] = heap(svg, v, F, 1, 3, 100, 12); ticks(svg, X, 240, [1, 1.5, 2, 2.5, 3]); svg.append(bar2(X(2), 28, 222, T.law, { "stroke-dasharray": "5 4" }), words(X(2) + 6, 40, "end of the half circle")); say.textContent = `The largest eigenvalue of ${v.length.toLocaleString("en")} tables. ${n < 100 ? "For small tables it varies a lot." : "It hugs the end of the half circle. All the luck happens in a tiny window, so zoom in."}`; }
        else { const [X, Y] = heap(svg, v.map(x => (x - 2) * k), F, -6, 5, 44, .4); ticks(svg, X, 240, [-6, -4, -2, 0, 2, 4]); const m = -1.2065, s = 1.268; curve(svg, X, Y, x => Math.exp(-(((x - m) / s) ** 2) / 2) / s / 2.5066, -6, 5, T.alone, { "stroke-dasharray": "6 4" }); svg.append(line(TW.map((p, i) => [X(-6 + i / 10), Y(p / 1e4)]), T.law, 2.5), words(690, 40, "purple: Tracy–Widom", end), words(690, 58, "dashed: bell curve", end)); say.textContent = n < 100 ? "Even for n = 10 the shape is nearly right, but it sits a little to the side." : "The window has the same size for every n, and the curve is not a bell: the right tail is longer than the left one. The last bead is pushed by all the others from one side only."; }
        svg.append(words(30, 14, zoom === "as it is" ? "largest eigenvalue" : "(largest eigenvalue − 2) × n^(2/3)", big));
      }
      draw();
    };
    // 4. Tables of data
    views.data = ({ el }) => {
      let k = 4, kind = "bell curve", seed = 1; const p = 100, [bar, set] = pick(["bell curve", "coin flips ±1"], v => { kind = v; draw(); }), [r1, s1] = steps([.5, 1, 2, 4, 10, 50], "patients per question", () => k, v => { k = v; draw(); }), [svg, say] = board(el, 268, bar, box(r1, button("draw again", () => { seed++; draw(); })));
      function draw() {
        set(kind); s1(); svg.replaceChildren(); const n = p * k, q = 1 / k, z = ENTRY[kind](dice(seed * 31 + k)), all = []; for (let t = 0; t < (k > 10 ? 3 : 8); t++) for (const v of eigen(gram(p, n, z)[1])) all.push(v); const lo = (1 - Math.sqrt(q)) ** 2, hi = (1 + Math.sqrt(q)) ** 2, zero = q > 1 ? 1 - 1 / q : 0, peak = k > 10 ? 2.4 : k > 4 ? 1.1 : 1, some = zero ? all.filter(v => v > 1e-9) : all;
        const [X, Y] = heap(svg, some, [40, 670, 28, 226], 0, 6, 72, peak, T.ask, all.length); curve(svg, X, Y, x => mp(x, q), lo + 1e-6, hi, T.law, {}, 500); ticks(svg, X, 244, [0, 1, 2, 3, 4, 5, 6]); svg.append(bar2(X(1), 28, 226, T.good, { "stroke-dasharray": "5 4" }), words(X(1) + 6, 40, "truth: all 1"), words(40, 14, `100 questions, ${n.toLocaleString("en")} patients: eigenvalues of the measured table`, big)); if (zero) svg.append(rect(34, 28, 10, 198, T.ask, { "fill-opacity": .55 }), words(X(1) + 6, 58, `tall bar on the left: ${pct(zero)} are exactly 0`));
        say.textContent = k > 10 ? "With 50 patients per question, the eigenvalues finally crowd around the truth." : zero ? "Fewer patients than questions: half of the directions were never measured, and the rest look up to nearly 6 times too important." : `Every question is pure luck and equally important. Yet the measured eigenvalues run from about ${lo.toFixed(2)} to ${hi.toFixed(2)}, as if some patterns mattered ${k === 1 ? "far" : `${Math.round(hi / lo)} times`} more.`;
      }
      draw();
    };
    // 5. A hidden picture
    const HEART = Array.from({ length: 400 }, (_, i) => { const x = (i % 20 - 9.5) / 7.2, y = (9 - Math.floor(i / 20)) / 7.2; return (x * x + y * y - 1) ** 3 - x * x * y ** 3 <= 0 ? .05 : -.05; });
    views.hidden = ({ el }) => {
      let s = 1.6, seed = 1, base, low; const [r1, s1] = knob("strength θ", 0, 4, .1, () => s, v => { s = v; draw(); }, v => v.toFixed(1)), [svg, say] = board(el, 300, box(r1, button("new noise", () => { seed++; base = undefined; draw(); })));
      function draw() {
        base ??= mirror(400, bells(dice(seed))); s1(); svg.replaceChildren(); const A = base.map((r, i) => r.map((v, j) => v + s * HEART[i] * HEART[j])), [top, v] = topVector(A, 90); const vals = eigen(A), dot = v.reduce((a, x, i) => a + x * HEART[i], 0), sign = dot < 0 ? -1 : 1, meet = dot * dot, see = s > 1 ? 1 - 1 / s / s : 0;
        const image = (V, x, name) => { svg.append(words(x, 14, name, big)); V.forEach((q, i) => svg.append(rect(x + (i % 20) * 7.5, 26 + Math.floor(i / 20) * 7.5, 7.2, 7.2, q > 0 ? T.good : T.grey, { "fill-opacity": clamp(Math.abs(q) * 14, .03, 1) }))); }; image(HEART, 10, "hidden"); image(Array.from(v, q => q * sign), 185, "last eigenvector");
        const [X] = heap(svg, vals.slice(0, -1), [370, 690, 26, 176], -2.4, 4.6, 56, .5); ticks(svg, X, 192, [-2, 0, 2, 4]); svg.append(words(370, 14, "eigenvalues", big), bead(X(top), 170, s > 1 ? T.good : T.ask, 6)); if (s > 1) svg.append(bar2(X(s + 1 / s), 120, 176, T.law, { "stroke-dasharray": "4 3" }), words(X(s + 1 / s), 112, "θ + 1/θ", mid));
        svg.append(words(10, 216, "how much of the picture is in the eigenvector?", big), axis(40, 680, 286)); const x = q => 40 + 640 * q / 4, y = q => 286 - 58 * q; curve(svg, x, y, q => q > 1 ? 1 - 1 / q / q : 0, 0, 4, T.law); svg.append(bar2(x(1), 226, 286, T.bad, { "stroke-width": 1.5 }), words(x(1) + 5, 238, "θ = 1"), bead(x(s), y(meet), T.good, 6), words(34, 232, "100%", end), words(34, 288, "0", end));
        say.textContent = s <= 1 ? `The picture is in the table, but the last eigenvector holds ${pct(meet)} of it. ${s > .7 ? "Close to the threshold, a table of this size can already show a trace." : "The spectrum gives no sign that anything is hidden."}` : `One eigenvalue has left the heap. Its eigenvector holds ${pct(meet)} of the picture; the law says ${pct(see)}.`;
      }
      draw();
    };
    // 6. Without the mirror
    views.disc = ({ el }) => {
      let t = 0, kind = "coin flips ±1", seed = 1; const n = 120, [bar, set] = pick(["bell curve", "coin flips ±1"], v => { kind = v; draw(); }), [r1, s1] = knob("mirror symmetry", -1, 1, .1, () => t, v => { t = Math.round(v * 10) / 10; draw(); }, v => pct(v)), [svg, say] = board(el, 330, bar, box(r1, button("draw again", () => { seed++; draw(); })));
      function draw() {
        set(kind); s1(); svg.replaceChildren(); const z = ENTRY[kind](dice(seed * 13)), G = Array.from({ length: n }, () => Array.from({ length: n }, z)), a = (Math.sqrt(1 + t) + Math.sqrt(1 - t)) / 2, b = (Math.sqrt(1 + t) - Math.sqrt(1 - t)) / 2, A = G.map((r, i) => r.map((v, j) => (a * v + b * G[j][i]) / Math.sqrt(n))), P = plane(A), X = v => 350 + 72 * v, Y = v => 165 - 72 * v;
        svg.append(axis(160, 540, 165), bar2(350, 10, 320, T.grey, { "stroke-width": 1 }), make("ellipse", { cx: 350, cy: 165, rx: 72 * (1 + t), ry: 72 * (1 - t), fill: T.law, "fill-opacity": .08, stroke: T.law, "stroke-width": 2 })); P.forEach(([x, y]) => svg.append(bead(X(x), Y(y), T.ask, 3.2, { "fill-opacity": .8 }))); svg.append(words(540, 156, "real part", end), words(356, 20, "imaginary part")); [-2, -1, 1, 2].forEach(v => svg.append(words(X(v), 180, String(v), mid)));
        say.textContent = t === 1 ? "A perfect mirror: all eigenvalues lie on the line, and seen from the side they pile up as the half circle." : t === -1 ? "A mirror with a change of sign: all eigenvalues are purely imaginary." : t === 0 ? "No link between the entries (i, j) and (j, i): the eigenvalues fill a disc of radius 1 evenly." : `The disc is squeezed into an ellipse, ${(1 + t).toFixed(1)} wide and ${(1 - t).toFixed(1)} high (from the centre).`;
      }
      draw();
    };
    // 7. Adding two tables
    const spin = (n, r) => { const z = bells(r), Q = []; for (let i = 0; i < n; i++) { const v = Float64Array.from({ length: n }, z); for (let k = 0; k < 2; k++) for (const u of Q) { let c = 0; for (let j = 0; j < n; j++) c += u[j] * v[j]; for (let j = 0; j < n; j++) v[j] -= c * u[j]; } const s = Math.hypot(...v); Q.push(v.map(x => x / s)); } return Q; };
    const HAVE = { "two values ±1": n => Array.from({ length: n }, (_, i) => i % 2 ? 1 : -1), "half circle": n => { const out = []; for (let i = 0; i < n; i++) { let a = -2, b = 2; for (let k = 0; k < 40; k++) { const m = (a + b) / 2; cdf(m) < (i + .5) / n ? a = m : b = m; } out.push(a); } return out; } };
    // density of ±1 plus a half circle: the sum's G solves G = average of 1/(z − G ∓ 1)
    const mixed = x => { let a = 0, b = -1; for (let k = 0; k < 400; k++) { let re = 0, im = 0; for (const s of [-1, 1]) { const u = x - a - s, v = .001 - b, d = u * u + v * v; re += u / d / 2; im -= v / d / 2; } a = (a + re) / 2; b = (b + im) / 2; } return -b / Math.PI; };
    views.add = ({ el }) => {
      let first = "two values ±1", second = "two values ±1", way = "turned at random"; const n = 200, [b1, u1] = pick(Object.keys(HAVE), v => { first = v; draw(); }), [b2, u2] = pick(Object.keys(HAVE), v => { second = v; draw(); }), [b3, u3] = pick(["same directions", "turned at random"], v => { way = v; draw(); }); b1.prepend(h("span", "", "first table:")); b2.prepend(h("span", "", "second table:")); b3.prepend(h("span", "", "the second one is")); const [svg, say] = board(el, 240, b1, b2, b3); let Q;
      function draw() {
        u1(first); u2(second); u3(way); svg.replaceChildren(); const r = dice(6), a = HAVE[first](n), b = HAVE[second](n).map(v => [r(), v]).sort((p, q) => p[0] - q[0]).map(p => p[1]); let all;
        if (way === "same directions") all = a.flatMap(x => b.map(y => x + y)); else { Q ??= spin(n, dice(3)); const S = Array.from({ length: n }, () => new Float64Array(n)); for (let k = 0; k < n; k++) { const q = Q[k]; for (let i = 0; i < n; i++) { const c = b[k] * q[i]; for (let j = 0; j <= i; j++) S[i][j] += c * q[j]; } } a.forEach((x, i) => { S[i][i] += x; }); all = eigen(S); }
        [[a, 14, "first"], [b, 134, "second"]].forEach(([v, x, name]) => { const [X] = heap(svg, v, [x, x + 104, 60, 200], -2.4, 2.4, 24, name && v.every(q => Math.abs(q) === 1) ? 2.6 : .5, T.grey); svg.append(words(x, 48, name, big)); ticks(svg, X, 216, [-2, 0, 2]); }); svg.append(words(250, 130, "→", { "font-size": 22 }));
        const [X, Y] = heap(svg, all, [285, 690, 28, 200], -4.2, 4.2, 56, way === "same directions" && first === second && first[0] === "t" ? 3.4 : .6); svg.append(words(285, 14, "eigenvalues of the sum", big)); ticks(svg, X, 216, [-4, -2, 0, 2, 4]); const both = first === second, turned = way !== "same directions"; if (turned) curve(svg, X, Y, both ? first[0] === "t" ? x => Math.abs(x) < 1.999 ? 1 / Math.PI / Math.sqrt(4 - x * x) : 0 : x => semi(x, 2) : mixed, -4.2, 4.2, T.law, {}, 420);
        say.textContent = !turned ? both && first[0] === "t" ? "Both tables point the same way, so the eigenvalues just add up: −2, 0 or 2." : "Both tables point the same way: every eigenvalue is one from the first plus one from the second." : both ? first[0] === "t" ? "Only −1 and 1 went in, but every value between −2 and 2 comes out, most often near the ends. Purple is the arcsine law." : "Half circle plus half circle is a half circle again, √2 times wider. It plays the part of the bell curve here." : "The two spikes melt into one heap with two humps. Purple is computed from the rule for free sums, not fitted.";
      }
      draw();
    };
    // 8. Networks: tables with mostly zeros. An entry is ±1 for a pair of friends (or rivals), else 0
    const blank = n => Array.from({ length: n }, () => new Float64Array(n));
    const loose = (n, c, r) => { const A = blank(n), p = c / (n - 1); for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) if (r() < p) A[i][j] = A[j][i] = r() < .5 ? -1 : 1; return A; };
    const even = (n, c, r) => {
      const A = blank(n), E = []; for (let o = 1; o <= c / 2; o++) for (let i = 0; i < n; i++) E.push([i, (i + o) % n]); if (c % 2) for (let i = 0; i < n / 2; i++) E.push([i, i + n / 2]); E.forEach(([a, b]) => { A[a][b] = A[b][a] = 1; });
      for (let k = 0; k < 10 * E.length; k++) { const p = Math.floor(r() * E.length), q = Math.floor(r() * E.length), [a, b] = E[p]; let [x, y] = E[q]; if (r() < .5) [x, y] = [y, x]; if (a === x || a === y || b === x || b === y || A[a][y] || A[x][b]) continue; A[a][b] = A[b][a] = A[x][y] = A[y][x] = 0; A[a][y] = A[y][a] = A[x][b] = A[b][x] = 1; E[p] = [a, y]; E[q] = [x, b]; }
      E.forEach(([a, b]) => { A[a][b] = A[b][a] = r() < .5 ? -1 : 1; }); return A;
    };
    const km = (x, c) => { const u = x * Math.sqrt(c), s = 4 * (c - 1) - u * u; return s > 0 ? Math.sqrt(c) * c * Math.sqrt(s) / (2 * Math.PI * (c * c - u * u)) : 0; };
    const dots = (svg, A, name) => { const m = 60; svg.append(words(10, 14, name, big), rect(10, 28, 180, 180, T.grey, { "fill-opacity": .08 })); for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) if (A[i][j]) svg.append(rect(10 + j * 3, 28 + i * 3, 2.6, 2.6, A[i][j] > 0 ? T.ask : T.grey)); };
    views.friends = ({ el }) => {
      let kind = "random friends", c = 3, seed = 1; const n = 400, [bar, set] = pick(["random friends", "equally many friends"], v => { kind = v; draw(); }), [r1, s1] = steps([1, 2, 3, 5, 10, 30, 100], "average number of friends c", () => c, v => { c = v; draw(); }), [svg, say] = board(el, 268, bar, box(r1, button("draw again", () => { seed++; draw(); })));
      function draw() {
        set(kind); s1(); svg.replaceChildren(); const r = dice(seed * 17 + c), same = kind[0] === "e", all = []; let A; for (let t = 0; t < 2; t++) { A = (same ? even : loose)(n, c, r); if (!t) dots(svg, A, "60 of 400 people"); for (const v of eigen(A)) all.push(v / Math.sqrt(c)); } svg.append(words(10, 226, `${(100 - 100 * c / (n - 1)).toFixed(1)}% of the table is 0`));
        const [X, Y] = heap(svg, all, [235, 685, 28, 232], -3.5, 3.5, 70, .75); ticks(svg, X, 250, [-3, -2, -1, 0, 1, 2, 3]); svg.append(words(235, 14, "eigenvalues, divided by √c", big)); curve(svg, X, Y, semi, -2, 2, T.law, same && c > 1 ? { "stroke-opacity": .3 } : {}); if (same && c > 1) { const e = 2 * Math.sqrt((c - 1) / c) - 1e-4; curve(svg, X, Y, x => km(x, c), -e, e, T.law, {}, 600); }
        const zero = all.filter(v => Math.abs(v) < 1e-7).length / all.length, out = all.filter(v => Math.abs(v) > 2.05).length;
        say.textContent = same ? c === 1 ? "Everyone has exactly one friend: only pairs, and every pair gives −1 and 1." : c === 2 ? "Everyone has two friends, so the network is a set of rings. The arch from section 7 is back." : c < 10 ? "No spikes and no hubs, but the heap is not a half circle (pale). The dark curve is the law for equally many friends." : "With many friends each, the special law becomes the half circle." : c < 5 ? `Spikes stand out of the heap: ${pct(zero)} of the eigenvalues are exactly 0, mostly from loners and from people with a single friend. ${out ? `${out} of ${all.length} lie beyond the heap, because of hubs.` : ""}` : c < 30 ? `The half circle returns${out ? `, but ${many(out, "eigenvalue")} still ${out === 1 ? "lies" : "lie"} beyond it, because some people have far more friends than average` : ""}.` : "With this many friends the zeros no longer matter: a half circle, as in section 1.";
      }
      draw();
    };
    views.hub = ({ el }) => {
      let d = 30, c = 10; const n = 400, memo = {}, [r1, s1] = steps([5, 10, 20], "average number of friends c", () => c, v => { c = v; draw(); }), [r2, s2] = knob("friends of the red person d", 0, 100, 2, () => d, v => { d = v; draw(); }), [svg, say] = board(el, 268, box(r1, r2));
      function draw() {
        s1(); s2(); svg.replaceChildren(); const base = memo[c] ??= even(n, c, dice(c + 2)), r = dice(5), A = base.map(q => Float64Array.from(q)); for (let j = 1; j < n; j++) A[0][j] = A[j][0] = 0; const order = Array.from({ length: n - 1 }, (_, i) => [r(), i + 1]).sort((p, q) => p[0] - q[0]).slice(0, d).map(p => p[1]); order.forEach(j => { A[0][j] = A[j][0] = r() < .5 ? -1 : 1; }); A.forEach(q => { for (let j = 0; j < n; j++) q[j] /= Math.sqrt(c); });
        const [top, v] = topVector(A, 90), a = d / c, free = a > 2, z = free ? a / Math.sqrt(a - 1) : 2, law = free ? (a - 2) / 2 / (a - 1) : 0, own = v[0] ** 2, vals = eigen(A), size = q => 2 + 26 * Math.abs(q); svg.append(words(10, 14, "the red person's friends", big), words(10, 240, "dot size: last eigenvector")); order.forEach((j, i) => { const t = 2 * Math.PI * i / d, x = 112 + 84 * Math.cos(t), y = 128 + 84 * Math.sin(t); svg.append(make("line", { x1: 112, y1: 128, x2: x, y2: y, stroke: T.grey, "stroke-opacity": .5 }), bead(x, y, T.ask, size(v[j]))); }); svg.append(bead(112, 128, T.bad, size(v[0])));
        const [X] = heap(svg, vals.slice(0, -1), [290, 685, 28, 232], -5, 5, 80, .5); curve(svg, X, w => 232 - 204 * Math.min(1, w / .5), semi, -2, 2, T.law); ticks(svg, X, 250, [-4, -2, 0, 2, 4]); svg.append(words(290, 14, "eigenvalues, divided by √c", big), bead(X(top), 226, free ? T.bad : T.ask, 6)); if (free) svg.append(bar2(X(z), 150, 232, T.law, { "stroke-dasharray": "4 3" }), words(X(z), 142, "law", mid));
        say.textContent = free ? `The red person has ${a.toFixed(1)} times the average number of friends, and an eigenvalue leaves the heap on each side. It is ${top.toFixed(2)}, the law says ${z.toFixed(2)}. The red person alone holds ${pct(own)} of its eigenvector (law: ${pct(law)}).` : `${a.toFixed(1)} times the average is not enough. The network hides this person: ${pct(own)} of the last eigenvector.`;
      }
      draw();
    };
    // 9. Heavy tails
    views.tails = ({ el }) => {
      let a = 3, cap = false, seed = 5; const n = 400, [r1, s1] = knob("tail exponent α", 1, 6, .5, () => a, v => { a = v; draw(); }, v => v.toFixed(1)), cut = button("cap the largest 2% of the entries", () => { cap = !cap; draw(); }), [svg, say] = board(el, 330, box(r1, cut, button("draw again", () => { seed++; draw(); })));
      function draw() {
        s1(); cut.setAttribute("aria-pressed", cap); svg.replaceChildren(); const r = dice(seed * 41), lid = cap ? Math.pow(50, 1 / a) : Infinity, z = () => (r() < .5 ? -1 : 1) * Math.min(lid, Math.pow(1 - r(), -1 / a)), A = mirror(n, z, 1); let two = 0; for (const q of A) for (const v of q) two += v * v; const calm = a > 2 || cap, scale = calm ? Math.sqrt(cap ? two / n : n * a / (a - 2)) : Math.pow(n, 1 / a), large = []; for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) A[i][j] /= scale; for (let j = 0; j < i; j++) large.push(Math.abs(A[i][j])); } large.sort((p, q) => q - p);
        let peak = 0, at = [0, 1]; for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) if (Math.abs(A[i][j]) > peak) { peak = Math.abs(A[i][j]); at = [i, j]; } const f = clamp(at[0] - 12, 0, n - 24), g = clamp(at[1] - 12, 0, n - 24); svg.append(words(10, 14, "around the largest entry", big)); for (let i = 0; i < 24; i++) for (let j = 0; j < 24; j++) { const w = A[f + i][g + j], me = Math.abs(w) === peak && !cap; svg.append(rect(10 + j * 7.5, 28 + i * 7.5, 7, 7, me ? T.bad : w > 0 ? T.ask : T.grey, { "fill-opacity": me ? 1 : clamp(Math.abs(w) / peak, .05, 1) })); }
        const [, vec] = topVector(A, 90), v = [...eigen(A)], /* eigen changes A, so it comes last */ share = sum([...vec].map(q => q * q).sort((p, q) => q - p).slice(0, 2)), [X, Y, out] = heap(svg, v, [235, 685, 28, 200], -5, 5, 70, .5); if (calm) curve(svg, X, Y, semi, -2, 2, T.law); ticks(svg, X, 217, [-4, -2, 0, 2, 4]); svg.append(words(235, 14, calm ? "eigenvalues, divided by √(n × variance)" : "eigenvalues, divided by n^(1/α)", big));
        const L = q => 235 + 450 * clamp((Math.log10(q) + 1) / 5, 0, 1); svg.append(words(10, 268, "5 largest entries", { ...big, style: `fill:${T.bad}` }), words(10, 296, "5 largest eigenvalues", { ...big, style: `fill:${T.ask}` }), axis(235, 685, 306)); [.1, 1, 10, 100, 1000, 10000].forEach(q => svg.append(bar2(L(q), 250, 306, T.grey, { "stroke-width": 1, "stroke-opacity": .3 }), words(L(q), 322, q.toLocaleString("en"), q > 9999 ? end : mid))); large.slice(0, 5).forEach(q => svg.append(bead(L(q), 264, T.bad))); v.slice(-5).forEach(q => svg.append(bead(L(q), 292, T.ask)));
        const tail = `${pct(share)} of the last eigenvector sits on two rows.`; say.textContent = cap ? `Capped, the entries have a finite variance again, and the half circle is back. ${tail}` : a > 4 ? `Large entries exist, but none beats the crowd. ${tail}` : a > 2 ? peak > 1.05 ? `The heap is fine, but a single entry (red) pushes an eigenvalue out: ${v.at(-1).toFixed(2)}. ${tail}` : `Here no entry is large enough to break the edge. That needs luck or a larger table: draw again. ${tail}` : `The half circle is gone, and the largest eigenvalues simply are the largest entries. ${out ? `${many(out, "eigenvalue")} ${out === 1 ? "lies" : "lie"} outside the upper picture. ` : ""}${tail}`;
      }
      draw();
    };
    // Finale: how many patterns are real?
    views.count = ({ el }) => {
      let k = 4, seed = 53, guess = null, show = false; const p = 80, [r1, s1] = steps([1, 2, 4, 10, 30], "patients per question", () => k, v => { k = v; draw(); }), bar = h("div", "bar"), keys = [0, 1, 2, 3, 4].map(g => { const b = button(String(g), () => { guess = g; draw(); }); return b; }), edge = button("show the edge of luck", () => { show = !show; draw(); }); bar.append(h("span", "", "real patterns:"), ...keys, edge); const [svg, say] = board(el, 215, box(r1, button("new survey", () => { seed++; guess = null; draw(); })), bar);
      const truth = () => { const r = dice(seed * 1009), m = Math.floor(r() * 5); return Array.from({ length: m }, () => 1.25 + 4.2 * r() ** 1.5).sort((a, b) => b - a); };
      function draw() {
        s1(); svg.replaceChildren(); keys.forEach((b, i) => b.setAttribute("aria-pressed", guess === i)); edge.setAttribute("aria-pressed", show); const real = truth(), n = p * k, q = 1 / k, z = bells(dice(seed * 71 + k)), X0 = Array.from({ length: p }, (_, i) => Float64Array.from({ length: n }, () => z() * Math.sqrt(real[i] ?? 1))), S = X0.map((a, i) => { const row = new Float64Array(p); for (let j = 0; j <= i; j++) { let s = 0; const b = X0[j]; for (let t = 0; t < n; t++) s += a[t] * b[t]; row[j] = s / n; } return row; }), v = [...eigen(S)];
        const top = (1 + Math.sqrt(q)) ** 2, slack = .98 * (Math.sqrt(n) + Math.sqrt(p)) * Math.cbrt(1 / Math.sqrt(n) + 1 / Math.sqrt(p)) / n, line95 = top + slack, hi = Math.max(5, v.at(-1) * 1.05), [X] = heap(svg, v, [30, 670, 28, 180], 0, hi, 80, k > 10 ? 1.6 : 1.1); v.slice(-6).forEach(x => svg.append(bead(X(x), 180, show && x > line95 ? T.good : T.ask, 5))); ticks(svg, X, 200, Array.from({ length: Math.floor(hi) + 1 }, (_, i) => i)); svg.append(words(30, 14, `${p} questions, ${n.toLocaleString("en")} patients`, big));
        if (show) svg.append(bar2(X(line95), 28, 180, T.law, { "stroke-dasharray": "5 4" }), words(X(line95) + 6, 40, "luck passes here in 1 of 20 surveys")); const weak = real.filter(l => l <= 1 + Math.sqrt(q)), need = weak.length ? Math.ceil(10 / (weak.at(-1) - 1) ** 2) / 10 : 0;
        say.textContent = guess === null ? "Some patterns in this survey are real, the rest is luck. How many are real?" : guess === real.length ? `Right: ${real.length}. ${real.length ? `Their true strengths are ${real.map(l => l.toFixed(1)).join(", ")}.` : "It was all luck."}` : guess < real.length ? `There are more. ${weak.length ? `${many(weak.length, "pattern")} ${weak.length === 1 ? "is" : "are"} too weak for this many patients. You need more than ${need} per question.` : "Try the edge of luck."}` : "Fewer than that. Luck alone makes large eigenvalues, too.";
      }
      draw();
    };
    export default { render({ model, el }) { views[model.get("mode")]({ model, el }); } };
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
    .bd [role=button]:focus-visible { outline: 2px solid #8b5cf6; }
    """


@app.class_definition(hide_code=True)
class Lab(anywidget.AnyWidget):
    """The live pictures; `mode` says which one."""

    _esm = BASE + CORE
    _css = CSS
    mode = traitlets.Unicode("heap").tag(sync=True)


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
    """Run the reader's counting rule on a few surveys."""
    try:
        scope = {}
        exec(source, scope)  # noqa: S102
        count = scope["count_real"]
        tests = {
            "100 questions, 400 patients, pure luck": count([0.27, 0.9, 1.6, 2.21], 100, 400) == 0,
            "The same survey with one strong pattern": count([0.27, 0.9, 2.2, 3.9], 100, 400) == 1,
            "Few patients: 100 questions, 100 patients": count([0.01, 1.3, 3.8, 6.0], 100, 100)
            == 1,
            "Many patients: 100 questions, 10,000 patients": count(
                [0.85, 1.0, 1.3, 1.5], 100, 10000
            )
            == 2,
        }
    except Exception as problem:  # noqa: BLE001
        return f"✗ `{type(problem).__name__}: {problem}`"
    rows = "\n".join(f"- {'✓' if ok else '✗'} {name}" for name, ok in tests.items())
    if all(tests.values()):
        return rows + "\n\n**All right.** Your rule tells luck from pattern."
    return rows + "\n\n**Not yet.** Hint: section 4 says where the eigenvalues of pure luck end."


@app.cell(hide_code=True)
def _():
    _a = mo.md("""
    # Random matrices: the laws of large tables of luck

    Fill a large table with random numbers and compute its eigenvalues. They follow strict laws, whatever the numbers were, and those laws tell you which patterns in real data are luck.
    """)
    _b = mo.mermaid("""
    graph LR
        A["1. The heap:<br/>a half circle"] -->|"zoom in"| B["2. The gaps:<br/>beads repel"]
        B -->|"look at the<br/>last bead"| C["3. The edge:<br/>a new curve"]
        C -->|"use a table<br/>of data"| D["4. Data:<br/>luck spreads"]
    """)
    _c = mo.mermaid("""
    graph LR
        D["4. Data"] -->|"hide<br/>something"| E["5. A signal:<br/>all or nothing"]
        E -->|"drop the<br/>mirror"| F["6. A disc in<br/>the plane"]
        F -->|"combine<br/>two"| H["7. Adding<br/>tables"]
    """)
    _d = mo.mermaid("""
    graph LR
        H["7. Adding<br/>tables"] -->|"leave most<br/>entries empty"| J["8. Mostly<br/>zeros"]
        J -->|"make a few<br/>entries huge"| K["9. Heavy<br/>tails"]
        K -->|"back<br/>to data"| I["Finale: what<br/>is real?"]
    """)
    mo.vstack([_a, _b, _c, _d])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: matrices and eigenvalues": mo.md(r"""
    A **matrix** is a table of numbers that turns one list of numbers (a vector) into another: $(Mv)_i = \sum_j M_{ij} v_j$. For a few special directions $v$ the result points the same way: $Mv = \lambda v$. Then $v$ is an **eigenvector**, and the stretch factor $\lambda$ is its **eigenvalue**.

    An $n \times n$ table that is mirror-symmetric ($M_{ij} = M_{ji}$) has $n$ real eigenvalues, and its eigenvectors are at right angles. This lesson draws the eigenvalues as beads on a line. The sum of the diagonal, the **trace**, equals the sum of the eigenvalues.
    """),
            "Optional refresher: variance and the bell curve": mo.md(r"""
    The **variance** is the average squared distance from the average; its square root is the typical distance. Variances of independent numbers add up, so the average of $n$ of them is off by only about $1/\sqrt n$.

    The sum of many small random numbers follows the **bell curve**. Two independent bell-shaped numbers $(x, y)$ of variance 1 have density proportional to $e^{-(x^2 + y^2)/2}$, which depends only on the distance from the centre.
    """),
            "Optional refresher: complex numbers": mo.md(r"""
    A **complex number** $x + iy$ is a point in the plane, with $i^2 = -1$. $x$ is its real part, $y$ its imaginary part. $e^{i\varphi}$ is the point on the unit circle at the angle $\varphi$, and $e^{i\varphi} + e^{-i\varphi} = 2\cos\varphi$.

    A complex mirror table has $M_{ij} = x + iy$ and $M_{ji} = x - iy$. Its eigenvalues are still real.
    """),
            "Optional refresher: density": mo.md(r"""
    A **density** $\rho(x)$ says how crowded a place is: the share of beads between $x$ and $x + dx$ is $\rho(x)\,dx$, and the whole area below it is 1.
    """),
            "Optional refresher: inverse of a matrix": mo.md(r"""
    $A^{-1}$ undoes $A$. If $A$ has the eigenvalues $\lambda_i$, then $A^{-1}$ has $1/\lambda_i$, with the same eigenvectors. Solving linear equations one row at a time shows that the first diagonal entry of $A^{-1}$ is $1 / (A_{11} - r^T A'^{-1} r)$. Here $A$ is mirror-symmetric, $r$ is the rest of its first row, and $A'$ is $A$ without its first row and column.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. The heap: always a half circle

    Fill a mirror table with random numbers and collect its eigenvalues. **Change the entries, then the size.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("heap")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    This is the **semicircle law** (Wigner, 1955). It needs independent entries with the same finite variance, and nothing else: that is called **universality**. (Sections 8 and 9 show what happens without that.) We divide by $\sqrt n$ so that the heap keeps its size.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: remove one row, and the half circle appears**"),
            proof(
                [
                    (
                        r"G(z)=\frac1n\sum_i\frac{1}{z-\lambda_i}",
                        "One number that knows where all beads are: it is large when z is near many of them.",
                    ),
                    (
                        r"G(z)=\text{average of }\left[(z-M)^{-1}\right]_{ii}",
                        "The trace of an inverse is the sum of 1/(z − λ).",
                    ),
                    (
                        r"\left[(z-M)^{-1}\right]_{11}=\frac{1}{z-M_{11}-r^TR'\,r}",
                        "Split off row 1 (see the refresher). r is the rest of it, and R′ = (z − M′)⁻¹ for the smaller table M′.",
                    ),
                    (
                        r"r^TR'\,r\approx\frac1n\sum_i\frac1{z-\lambda'_i}\approx G",
                        "r is independent of M′, with variance 1/n. For large n the average wins over the luck.",
                    ),
                    (
                        r"G=\frac{1}{z-G}",
                        "M₁₁ is tiny, too. A table without one row is just like the table itself.",
                    ),
                    (
                        r"G=\frac{z-\sqrt{z^2-4}}{2}",
                        "Solve the quadratic equation. G must fade for large z.",
                    ),
                    (
                        r"\rho(x)=-\frac1\pi\,\text{Im}\,G(x+i0)=\frac{\sqrt{4-x^2}}{2\pi}",
                        "Close to the line, the imaginary part of −G/π is the density. A half circle.",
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
    ### Why the entries don't matter

    The average of λ⁴ adds up round trips through the table: from row i to j to k to l and back. Only trips whose steps come in pairs survive the average. **Each drawing is one way to pair the steps. Make n larger.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("pairs")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the average of λ⁴ is 2**"),
            proof(
                [
                    (
                        r"\frac1n\sum_i\lambda_i^4=\frac1n\sum_{i,j,k,l}M_{ij}M_{jk}M_{kl}M_{li}",
                        "The trace of M⁴, written out. Each term is a round trip with 4 steps.",
                    ),
                    (
                        r"E[M_{ij}]=0,\quad E[M_{ij}^2]=\frac1n",
                        "A step taken only once averages to 0. So every step must be taken at least twice.",
                    ),
                    (
                        r"i=k\ \text{or}\ j=l:\quad 2\cdot\frac1n\cdot n^3\cdot\frac1{n^2}=2",
                        "The two uncrossed pairings leave 3 rows free. Only the variance was used.",
                    ),
                    (
                        r"\text{crossed, or one step four times:}\ \ \to 0",
                        "These leave at most 2 rows free, so a factor 1/n remains.",
                    ),
                    (
                        r"\int x^4\,\frac{\sqrt{4-x^2}}{2\pi}\,dx=2",
                        "The half circle has the same value. The other powers work alike: 1, 2, 5, 14, …",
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
    ## 2. The gaps: eigenvalues repel

    Now zoom in until you see single beads. The smallest table that has a gap is 2 × 2, with a and d on the diagonal and b beside it. **Drag the table and try to make both eigenvalues equal.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("two")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: small gaps are rare**"),
            proof(
                [
                    (
                        r"\lambda_\pm=\frac{a+d}2\pm\sqrt{x^2+b^2},\quad x=\frac{a-d}2",
                        "The eigenvalues of a 2 × 2 mirror table.",
                    ),
                    (
                        r"\text{gap}=2r,\quad r=\sqrt{x^2+b^2}",
                        "Twice the distance from the centre of the plane.",
                    ),
                    (
                        r"\text{chance of }r\ \propto\ 2\pi r\cdot e^{-r^2/2}",
                        "x and b are equally wide bells. A ring of radius r has the length 2πr.",
                    ),
                    (
                        r"p(s)=\frac\pi2\,s\,e^{-\pi s^2/4}",
                        "Measured in average gaps. It starts at 0: that is repulsion.",
                    ),
                    (
                        r"\text{complex: }s^2,\qquad\text{quaternion: }s^4",
                        "b then has 2 or 4 parts. The ring becomes a sphere in 3 or 5 dimensions.",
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
    The formula is exact for 2 × 2 and off by at most a few percent for large tables. Now for the surprise: **compare it with things that contain no dice at all.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("gaps")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Dots without repulsion follow e⁻ˢ. Physicists use the difference as a [test for chaos](https://doi.org/10.1103/PhysRevLett.52.1). That chaotic systems and the zeta zeros follow these laws is supported by large computations, but nobody has proved it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Moving beads

    Let every entry of a 12 × 12 table change smoothly with time. **Then fade out the off-diagonal entries.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("dance")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    For bell-shaped entries the whole table of chances is known: the density of the $n$ beads is

    $$\text{const}\cdot\prod_{i<j}|\lambda_i-\lambda_j|^{\beta}\;\cdot\;e^{-\beta n\sum_i\lambda_i^2/4},\qquad \beta=1,\,2,\,4\ \text{ for real, complex, quaternion.}$$

    The first factor vanishes when two beads meet, and the second keeps them near 0. They behave like equal electric charges in a bowl, which makes the whole chain stiff. **Slide a ruler along it.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("ruler")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. The edge: a curve that isn't a bell

    A bead inside the heap is held from both sides, but the last one only from one side. **Compare small and large tables, with and without the zoom.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("edge")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: how wide is the window? (a counting argument)**"),
            proof(
                [
                    (
                        r"\rho(2-u)\approx\frac{\sqrt u}{\pi}",
                        "Near its end, the half circle rises like a square root.",
                    ),
                    (
                        r"n\int_0^{\varepsilon}\frac{\sqrt u}\pi\,du=\frac{2n}{3\pi}\,\varepsilon^{3/2}",
                        "The number of beads in the last stretch of length ε.",
                    ),
                    (
                        r"\frac{2n}{3\pi}\,\varepsilon^{3/2}\approx1\ \Rightarrow\ \varepsilon\sim n^{-2/3}",
                        "The last bead sits where about one is expected. That sets the scale of its luck.",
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
    The curve itself, the **Tracy–Widom law** (1994), is much harder to derive, so take it as given here. Its complex version has turned up far from tables, too: in [growing liquid crystals](https://doi.org/10.1103/PhysRevLett.104.230601) and in the [longest rising sequence](https://arxiv.org/abs/math/9810105) you can pick from a shuffled deck of cards.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Data: pure luck looks like structure

    Now the table holds data: the answers of many patients to 100 questions. Its **covariance table** says how strongly the answers go together, and large eigenvalues are supposed to mean important patterns. **Here all answers are pure luck. Change the number of patients.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("data")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the law of Marchenko and Pastur**"),
            proof(
                [
                    (
                        r"S=\frac1n XX^T,\qquad q=\frac pn",
                        "p questions (rows), n patients (columns), all entries with average 0 and variance 1.",
                    ),
                    (
                        r"\left[(z-S)^{-1}\right]_{11}\approx\frac1{z-1-q\,(z\,G-1)}",
                        "Split off one question, as in section 1. The last term is its luck with all others.",
                    ),
                    (
                        r"q\,z\,G^2-(z-1+q)\,G+1=0",
                        "A question less changes nothing, so the left side is G itself.",
                    ),
                    (
                        r"(z-1+q)^2-4qz=(z-\lambda_-)(z-\lambda_+)",
                        "What stands below the root when you solve for G.",
                    ),
                    (r"\lambda_\pm=(1\pm\sqrt q)^2", "The ends of the heap."),
                    (
                        r"\rho(x)=\frac{\sqrt{(\lambda_+-x)(x-\lambda_-)}}{2\pi q\,x}",
                        "The imaginary part again. For q > 1, a share 1 − 1/q sits at exactly 0.",
                    ),
                ],
                215,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. A signal: all or nothing

    What if something real is in the table? We add a picture of 20 × 20 points to a 400 × 400 table of luck, with the strength θ. **Raise θ slowly from 0.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("hidden")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Below the threshold, no eigenvalue leaves the heap, and the last eigenvector spreads evenly over all 400 entries like any random direction. This jump is called the **BBP transition**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: where the lonely eigenvalue lands**"),
            proof(
                [
                    (
                        r"(M+\theta\,vv^T)\,w=\lambda w",
                        "v is the hidden pattern with length 1, and w the eigenvector we look for.",
                    ),
                    (
                        r"w=\theta\,(v\cdot w)\,(\lambda-M)^{-1}v",
                        "Move M to the other side. This works outside the heap, where λ − M has an inverse.",
                    ),
                    (
                        r"1=\theta\;v^T(\lambda-M)^{-1}v\approx\theta\,G(\lambda)",
                        "Multiply by v and divide by v · w. v knows nothing of M, so it sees the average G.",
                    ),
                    (
                        r"G=\frac1\theta,\quad \lambda=G+\frac1G=\theta+\frac1\theta",
                        "Section 1 said G = 1/(z − G), which is z = G + 1/G.",
                    ),
                    (
                        r"\lambda>2:\ G(\lambda)<1\ \Rightarrow\ \theta>1",
                        "Outside the heap G never reaches 1. A weaker signal has no solution.",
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
            mo.md("**Proof: how much of the picture you get**"),
            proof(
                [
                    (
                        r"\frac{(v\cdot w)^2}{|w|^2}=\frac{\left(v^TRv\right)^2}{v^TR^2v},\quad R=(\lambda-M)^{-1}",
                        "The share of w that points along v. We just saw that w is a multiple of Rv.",
                    ),
                    (
                        r"v^TRv\approx G,\qquad v^TR^2v\approx-G'",
                        "The slope of 1/(z − λ) is −1/(z − λ)².",
                    ),
                    (
                        r"\lambda=G+\frac1G\ \Rightarrow\ -G'=\frac{G^2}{1-G^2}",
                        "Take the slope on both sides.",
                    ),
                    (
                        r"\text{share}=1-G^2=1-\frac1{\theta^2}",
                        "It starts at 0 exactly at the threshold.",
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
    In a covariance table the same thing happens to a pattern of true strength $s$ (luck has 1):

    | | hidden in a mirror table | hidden in data, $q = p/n$ |
    | :-- | :-- | :-- |
    | visible if | $\theta > 1$ | $s > 1 + \sqrt q$ |
    | its eigenvalue | $\theta + 1/\theta$ | $s\,\left(1 + \frac{q}{s - 1}\right)$, always too large |
    | weak patterns need | a stronger signal | more patients: $n/p > 1/(s-1)^2$ |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Without the mirror: a disc

    So far, entry (i, j) equalled entry (j, i). Who eats whom, or who follows whom, has no such mirror, and then eigenvalues are complex. **Move the symmetry from 0 to 100%.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("disc")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a flat disc, for complex bell entries**"),
            proof(
                [
                    (
                        r"\rho(r)=\frac{1}{\pi}\sum_{k=0}^{n-1}\frac{(nr^2)^k}{k!}\,e^{-nr^2}",
                        "Ginibre's exact density at the distance r from the centre (1965). We take this one as given.",
                    ),
                    (
                        r"\rho(r)=\frac1\pi\cdot P(K<n)",
                        "The sum is the chance that a Poisson count K with average nr² stays below n.",
                    ),
                    (r"K\approx n r^2\pm r\sqrt n", "Such a count has the variance nr², too."),
                    (
                        r"n\to\infty:\quad\rho=\frac1\pi\ (r<1),\quad 0\ (r>1)",
                        "The average is below or above n by far more than the luck. A flat disc of radius 1.",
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
    This is the **circular law**, and it holds for coins as well. In 1972 Robert May used it for ecosystems: random links between many species make a system unstable as soon as the disc reaches past the damping.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. Adding two tables

    Ordinary random numbers have a rule for sums. What about the eigenvalues of a sum of tables? **Compare tables that share their directions with tables that are turned at random.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("add")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: two times ±1 makes an arch**"),
            proof(
                [
                    (
                        r"A^2=1,\quad B^2=1",
                        "A has only the eigenvalues ±1. B is the same table, turned at random.",
                    ),
                    (r"(A+B)^2=2+AB+BA=2+U+U^{-1}", "U = AB is a rotation, and BA undoes it."),
                    (
                        r"\lambda^2=2+2\cos\varphi=4\cos^2\frac\varphi2",
                        "U has eigenvalues on the unit circle, at the angles ±φ.",
                    ),
                    (
                        r"\varphi\ \text{evenly spread}",
                        "Turned at random, no angle is preferred when n is large. We take this fact as given.",
                    ),
                    (
                        r"\rho(x)=\frac{1}{\pi\sqrt{4-x^2}}",
                        "x = 2 cos(φ/2) lingers near its ends, where the cosine is flat.",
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
    Tables turned at random are called **free**, and their sums follow **free probability** (Voiculescu, 1986). It mirrors the ordinary rules:

    | | independent numbers | free tables |
    | :-- | :-- | :-- |
    | variances | add up | add up |
    | sum of many small ones | bell curve | half circle |
    | two times ±1 | −2, 0, 2 | arcsine arch |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. Mostly zeros: networks

    Every table so far was full. But a table of who knows whom is nearly empty. **Lower the number of friends, then give everyone equally many.** An entry is 1 for friends, −1 for rivals, and 0 for strangers.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("friends")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the law for equally many friends**"),
            proof(
                [
                    (
                        r"\text{everyone has }c\text{ friends}",
                        "In a large random network short rings are rare, so around each person it branches like a tree.",
                    ),
                    (
                        r"H=\frac{1}{z-(c-1)\,H}",
                        "Split off a row. A friend, seen without you, has c − 1 similar friends left.",
                    ),
                    (
                        r"G=\frac1{z-c\,H}",
                        "You have c such friends. Now there is no average over luck: this holds for any c.",
                    ),
                    (
                        r"H=\frac{z-\sqrt{z^2-4(c-1)}}{2(c-1)}",
                        "Solve the first equation. The heap ends where the root vanishes, at 2√(c − 1).",
                    ),
                    (
                        r"\rho(x)=\frac{c\sqrt{4(c-1)-x^2}}{2\pi\,(c^2-x^2)}",
                        "Put H into G and take the imaginary part. This is the law of Kesten and McKay.",
                    ),
                ],
                215,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### One person with many friends

    With random friends, some people have far more than the average. Is such a hub visible? **Give the red person more and more friends.** Here everyone else has about c.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("hub")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a hub needs more than twice the average**"),
            proof(
                [
                    (
                        r"g=\frac{1}{z-g}",
                        "Ordinary people, in units of √c and for large c: section 1 again.",
                    ),
                    (
                        r"G_{\text{hub}}=\frac1{z-a\,g},\quad a=\frac dc",
                        "The hub has d friends instead of c, so its sum is a times as long.",
                    ),
                    (
                        r"z=a\,g",
                        "A lonely eigenvalue is a place where the hub's G becomes infinite.",
                    ),
                    (
                        r"\frac za=\frac1{z-z/a}\ \Rightarrow\ z=\frac{a}{\sqrt{a-1}}",
                        "Put g = z/a into the first line and solve.",
                    ),
                    (
                        r"g=\frac1{\sqrt{a-1}}<1\ \Rightarrow\ a>2",
                        "Outside the heap g stays below 1, just like G in section 5.",
                    ),
                    (
                        r"n\,e^{-c\,(2\ln2-1)}<1\ \Rightarrow\ c>2.6\,\ln n",
                        "The chance of twice the average falls like this (Poisson). With so many friends each, hubs die out.",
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
    So a table may be almost empty and still follow the half circle, edge included, once each row has more than about 2.6 · ln n entries. For 400 people, that is 16 friends. This threshold was [proved in 2019](https://arxiv.org/abs/1905.03243).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 9. Heavy tails: a few huge entries

    Empty tables failed because a few *rows* were special. Now all entries are filled, but a few are enormous: an entry larger than t has the chance $t^{-\alpha}$. **Lower α, then cap the largest entries.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("tails")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: why the limits are 4 and 2**"),
            proof(
                [
                    (
                        r"P(|\text{entry}|>t)=t^{-\alpha}",
                        "Small α: huge entries are common. For the bell curve, α would be infinite.",
                    ),
                    (
                        r"\frac{n^2}2\,t^{-\alpha}\approx1\ \Rightarrow\ t\sim n^{2/\alpha}",
                        "The size of the largest of about n²/2 entries.",
                    ),
                    (
                        r"\text{end of the heap}\sim n^{1/2}",
                        "The half circle, before dividing by √n.",
                    ),
                    (
                        r"n^{2/\alpha}>n^{1/2}\ \Leftrightarrow\ \alpha<4",
                        "Then the largest entry beats the whole crowd: the edge breaks.",
                    ),
                    (
                        r"\int_1^\infty t^2\,\alpha\,t^{-\alpha-1}dt=\infty\ \Leftrightarrow\ \alpha\le2",
                        "Then there is no variance, and the heap itself breaks.",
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
            mo.md("**Proof: where one huge entry sends its eigenvalue**"),
            proof(
                [
                    (
                        r"\begin{pmatrix}0&m\\m&0\end{pmatrix}\ \text{has the eigenvalues }\pm m",
                        "The huge entry m and its mirror image, alone in an empty table.",
                    ),
                    (
                        r"m\,vv^T-m\,uu^T",
                        "The same thing as two hidden patterns. v and u live on two rows only.",
                    ),
                    (
                        r"m>1:\quad\lambda=\pm\left(m+\frac1m\right)",
                        "Section 5 with θ = m. Units: the heap ends at 2.",
                    ),
                    (
                        r"\text{share on two rows}=1-\frac1{m^2}",
                        "The sharpness from section 5. The eigenvector describes one entry, not a pattern.",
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
    | Tail | Heap | Largest eigenvalues | Last eigenvector |
    | :-- | :-- | :-- | :-- |
    | α above 4 | half circle | Tracy–Widom | spread over all rows |
    | α from 2 to 4 | half circle | the largest entries | on two rows |
    | α below 2 | [another law](https://arxiv.org/abs/0707.2159) with heavy tails | the largest entries | on two rows |

    These laws describe endless tables. Just below 4, a table of 400 rarely shows the difference.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Finale: what is real?

    A new survey comes in, with 0 to 4 real patterns. **Guess how many, show the edge of luck, and get more patients if you need them.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("count")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The heap (section 1) moved to data (4) gives the edge, its zoom (3) says how far luck may pass it, and the threshold (5) says what you can never see with this few patients. If your data has wild outliers, cap them first (9).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Where it is used

    | Field | Table | Law |
    | :-- | :-- | :-- |
    | [Heavy atomic nuclei](https://doi.org/10.2307/1970079) | energies that nobody can calculate | gaps |
    | [Prime numbers](https://doi.org/10.1090/S0025-5718-1987-0866115-0) | zeros of the zeta function | complex gaps |
    | [Principal component analysis](https://doi.org/10.1214/aos/1009210544) | measured covariances | edge and Tracy–Widom |
    | [Correlations of many risks](https://arxiv.org/abs/1610.08104) | few days, many series | removing luck from the table |
    | [Large networks](https://arxiv.org/abs/1704.02953) | who is linked to whom | hubs beyond the heap |
    | [Ecosystems](https://doi.org/10.1038/238413a0) | who affects whom | disc |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The code
    """)
    return


@app.cell(hide_code=True)
def _():
    def _cut(start, stop):
        return mo.md("```python\n" + RMT[RMT.index(start) : RMT.index(stop)].strip() + "\n```")

    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "What is real?": _cut("def luck_edges(", "def network_table("),
                    "Mirror table": _cut("def mirror_table(", "def gaps("),
                    "Gaps": _cut("def gaps(", "def luck_edges("),
                    "Mostly zeros": _cut("def network_table(", "def heavy_table("),
                    "Heavy tails": _cut("def heavy_table(", "def random_turn("),
                    "Random turn": _cut("def random_turn(", "if __name__"),
                    "Try it": mo.md(
                        "```python\n" + RMT[RMT.index("if __name__") :].strip() + "\n```"
                    ),
                }
            ),
            mo.download(
                RMT.encode(), filename="rmt.py", label="Download rmt.py", mimetype="text/x-python"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Your turn: count the real patterns

    A common rule of thumb keeps every pattern with an eigenvalue above 1. **Repair it so that pure luck counts as 0.** `p` is the number of questions, `n` the number of patients.
    """)
    return


@app.cell(hide_code=True)
def _():
    attempt = mo.ui.code_editor(
        value=dedent("""
        def count_real(eigenvalues, p, n):
            edge = 1
            return sum(value > edge for value in eigenvalues)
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
                "Coins and bells give the same heap",
                "Equal eigenvalues almost never happen",
                "The last bead moves in a window of n^(−2/3)",
                "Pure luck gives an eigenvalue of 2.2",
                "A weak pattern leaves no trace",
                "Eigenvalues fill a disc",
                "±1 plus ±1 gives values in between",
                "A rectangular drum follows e^(−s)",
                "A person with 1.5 times the average stays hidden",
                "The last eigenvector sits on two rows",
            ],
            right=[
                "there are too few patients per question",
                "only the variance survives in paired round trips",
                "the table has no mirror",
                "regular systems have notes that ignore each other",
                "the heap ends like a square root",
                "two numbers must vanish at once",
                "G never reaches 1 outside the heap",
                "one entry beats the whole crowd",
                "the tables point in different directions",
                "a hub needs more than twice as many",
            ],
            correct_matches={0: 1, 1: 5, 2: 4, 3: 0, 4: 6, 5: 2, 6: 8, 7: 3, 8: 9, 9: 7},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>All tables and surveys are simulated in your browser; the zeta zeros (at height 1,000,000) and the magnet chain were computed beforehand. The proofs show where each law comes from. The steps marked with ≈ need a bound on the leftover luck, which textbooks supply. Sources: [Wigner](https://doi.org/10.2307/1970079), [Marchenko and Pastur](https://doi.org/10.1070/SM1967v001n04ABEH001994), [Tracy and Widom](https://doi.org/10.1007/BF02100489), [Baik, Ben Arous and Péché](https://arxiv.org/abs/math/0403022), [Benaych-Georges and Nadakuditi](https://arxiv.org/abs/0910.2120), [Ginibre](https://doi.org/10.1063/1.1704292), [Tao and Vu on the disc](https://doi.org/10.1214/10-AOP534), [Voiculescu](https://doi.org/10.1016/0022-1236(86)90062-5), [Dyson](https://doi.org/10.1063/1.1703863), and the free textbook by [Livan, Novaes and Vivo](https://arxiv.org/abs/1712.07903). For sections 8 and 9: [McKay](https://doi.org/10.1016/0024-3795(81)90150-6), [Alt, Ducatez and Knowles](https://arxiv.org/abs/1905.03243), [Auffinger, Ben Arous and Péché](https://arxiv.org/abs/0710.3132), [Ben Arous and Guionnet](https://arxiv.org/abs/0707.2159). Not covered: products of tables, very rare events, and how eigenvectors inside the heap change in sections 8 and 9.</small>
    """)
    return


if __name__ == "__main__":
    app.run()
