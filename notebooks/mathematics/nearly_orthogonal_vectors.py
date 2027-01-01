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
# title = "High dimensions: why strangers meet at a right angle"
# summary = "Pick two random directions in a space with many dimensions: they are almost always at a right angle. Flip answers, squeeze a sphere, and prove it. Then see what follows: room for far more directions than dimensions, neighbours that are all equally far away, lists that remember many words at once, the cases where the rule fails, and the general theory: whatever leans on no single input is nearly constant."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Nearly orthogonal vectors")

with app.setup:
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour: blue = random vectors, purple = the law or limit, green = a real match,
    # orange = unlike or outside, red = a clash or mistake.

    HIGHDIM = '''"""Random directions in many dimensions."""

from math import log, sqrt

import numpy as np

rng = np.random.default_rng(0)


def random_directions(count, n):
    """`count` arrows of length 1, each direction equally likely."""
    arrows = rng.normal(size=(count, n))
    return arrows / np.linalg.norm(arrows, axis=1, keepdims=True)


def cosines(arrows):
    """The cosine of every pair, each pair once."""
    return (arrows @ arrows.T)[np.triu_indices(len(arrows), k=1)]


def store(words):
    """Put many ±1 vectors into one list of numbers."""
    return np.sum(words, axis=0)


def is_stored(memory, word):
    return memory @ word / len(word) > 0.5


def shrink(points, k):
    """Keep k numbers per point; distances survive up to about 1/sqrt(2k)."""
    signs = rng.choice([-1.0, 1.0], size=(points.shape[1], k))
    return points @ signs / sqrt(k)


def real_dimensions(data):
    """How many directions really count (rows are examples)."""
    centred = data - data.mean(axis=0)
    spread = np.linalg.svd(centred, compute_uv=False) ** 2
    return spread.sum() ** 2 / (spread**2).sum()


def luck_limit(n, comparisons):
    """About the largest cosine that pure luck gives in this many comparisons."""
    return sqrt(2 * log(comparisons) / n)


def steady_band(changes, miss=0.01):
    """Half-width of a band around the average that holds all but `miss` of the results.

    changes[i] is the most that input i alone can change the result; inputs must be independent.
    """
    return sqrt(sum(change**2 for change in changes) * log(2 / miss) / 2)


if __name__ == "__main__":
    for n in (3, 30, 300, 3000):
        angles = np.degrees(np.arccos(cosines(random_directions(200, n))))
        print(f"{n:5} dimensions: 90° ± {angles.std():.1f}°")

    n = 1000  # balls thrown into n boxes: one ball changes the share of empty boxes by 1/n
    empty = [1 - len(set(rng.integers(n, size=n))) / n for _ in range(500)]
    print(f"empty boxes: {min(empty):.3f} to {max(empty):.3f}, promised ±{steady_band([1 / n] * n):.3f}")

    words = rng.choice([-1, 1], size=(100, 2000))
    memory = store(words[:20])
    print("words found:", sum(is_stored(memory, word) for word in words))

    points = rng.normal(size=(50, 5000))
    small = shrink(points, 500)
    before = np.linalg.norm(points[0] - points[1:], axis=1)
    after = np.linalg.norm(small[0] - small[1:], axis=1)
    print(f"worst change of a distance: {abs(after / before - 1).max():.1%}")

    few = rng.normal(size=(3000, 3)) @ rng.normal(size=(3, 500))
    print(f"500 columns, real dimensions: {real_dimensions(few):.1f}")
    print(f"luck's limit, 1,000 numbers, a million tries: {luck_limit(1000, 10**6):.2f}")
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

    // ---- random directions
    const dice = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    const bells = r => () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
    const fill = (n, draw) => { const v = new Float64Array(n); for (let i = 0; i < n; i++) v[i] = draw(); return v; };
    const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
    const cosine = (a, b) => dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b));
    const unit = v => { const s = Math.sqrt(dot(v, v)); return v.map(x => x / s); };
    const DEG = 180 / Math.PI, angle = c => Math.acos(clamp(c, -1, 1)) * DEG;
    // Density of the angle t (radians) between two random directions: proportional to sin(t)^(n - 2)
    const angleLaw = n => { const f = t => Math.exp((n - 2) * Math.log(Math.max(1e-300, Math.sin(t)))), w = Math.min(Math.PI / 2, 9 / Math.sqrt(n)), m = 2000; let s = 0; for (let i = 0; i < m; i++) s += f(Math.PI / 2 - w + 2 * w * (i + .5) / m); s *= 2 * w / m; return t => n === 2 ? 1 / Math.PI : f(t) / s; };
    // Chance that the cosine lies within -e..e
    const inBand = (n, e) => { const f = angleLaw(n), a = Math.asin(Math.min(1, e)), w = Math.min(a, 9 / Math.sqrt(n)), m = 1000; let s = 0; for (let i = 0; i < m; i++) s += f(Math.PI / 2 - w + 2 * w * (i + .5) / m); return Math.min(1, s * 2 * w / m); };
    // Chance that it lies outside, accurate even when tiny
    const outBand = (n, e) => { const f = angleLaw(n), a = Math.asin(Math.min(1, e)), w = Math.min(Math.PI / 2 - a, 12 / Math.sqrt(n)), m = 2000; let s = 0; for (let i = 0; i < m; i++) s += f(Math.PI / 2 + a + w * (i + .5) / m); return 2 * s * w / m; };
    // Throw directions until one of them is too close to an earlier one, up to `most`
    const throwUntil = (n, e, most, r) => { const z = bells(r), all = []; while (all.length < most) { const v = unit(fill(n, z)); const hit = all.findIndex(u => Math.abs(dot(u, v)) > e); all.push(v); if (hit >= 0) return [all, hit]; } return [all, -1]; };
    // Share of a ball inside its box: from n - 2 dimensions to n
    const ballShare = n => { let v = n % 2 ? 1 : Math.PI / 4; for (let k = n % 2 ? 3 : 4; k <= n; k += 2) v *= Math.PI / (2 * k); return v; };
    const realDims = l => sum(l) ** 2 / sum(l.map(v => v * v));
    // Bell curve: share below z (Zelen and Severo), and the chance that one reading beats the best of N
    const below = z => { const t = 1 / (1 + .2316419 * Math.abs(z)), q = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI) * t * (.31938153 + t * (-.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z > 0 ? 1 - q : q; };
    const friendWins = (share, n, N) => { const s = 1 / Math.sqrt(n), w = Math.sqrt(1 - share * share) * s; let p = 0; for (let i = 0; i < 400; i++) { const u = -6 + 12 * (i + .5) / 400; p += Math.exp(-u * u / 2) * Math.exp(N * Math.log(Math.max(1e-300, below((share + w * u) / s)))); } return p * 12 / 400 / Math.sqrt(2 * Math.PI); };
    const bar01 = n => 1 / Math.sqrt(n);
    const big10 = v => { if (v < 1e4) return String(Math.round(v)).replace(/\B(?=(\d{3})+$)/g, ","); const k = Math.floor(Math.log10(v)); return k < 6 ? Math.round(v / 1000) + ",000" : k < 9 ? `${(v / 1e6).toFixed(0)} million` : k < 12 ? `${(v / 1e9).toFixed(0)} billion` : `10^${k}`; };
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
    const minus = v => String(v).replace("-", "−");
    // 1. Two strangers answer the same questions
    views.answers = ({ el }) => {
      let n = 16, seed = 4, me, you; const [r1, s1] = steps([2, 4, 8, 16, 36, 64, 100], "questions n", () => n, v => { n = v; deal(); }), [svg, say] = board(el, 250, box(r1, button("new stranger", () => { seed++; deal(); })));
      const deal = () => { const r = dice(seed * 131 + n); me = fill(n, () => r() < .5 ? -1 : 1); you = fill(n, () => r() < .5 ? -1 : 1); draw(); };
      function draw() {
        s1(); svg.replaceChildren(); const cols = n <= 16 ? Math.min(n, 8) : n === 36 ? 9 : n === 64 ? 16 : 20, rows = Math.ceil(n / cols), w = Math.min(48, 400 / cols), hh = Math.min(66, 205 / rows), g = Math.min(w - 2, hh / 2 - 2, 26); let same = 0;
        svg.append(words(10, 16, "top: you, bottom: the stranger", big));
        for (let i = 0; i < n; i++) {
          const x = 10 + (i % cols) * w, y = 30 + Math.floor(i / cols) * hh, ok = me[i] === you[i], G = make("g", { "aria-label": `question ${i + 1}: ${ok ? "same answer" : "different answer"}` }); same += ok;
          G.append(rect(x - 1, y - 1, g + 2, 2 * g + 3, ok ? T.good : T.alone, { "fill-opacity": .3, rx: 3 })); [me, you].forEach((p, k) => { G.append(rect(x + 1, y + 1 + k * g, g - 2, g - 2, p[i] > 0 ? T.ask : "transparent", { stroke: T.ask, "stroke-width": 1.2, rx: 2 })); if (g > 19) G.append(make("text", { x: x + g / 2, y: y + k * g + g / 2 + 4, ...mid, style: p[i] > 0 ? "fill:#fff" : "" }, p[i] > 0 ? "+1" : "−1")); });
          press(G, () => { you[i] = -you[i]; draw(); svg.querySelectorAll("g[role=button]")[i]?.focus({ preventScroll: true }); }); svg.append(G);
        }
        const c = (2 * same - n) / n, a = Math.acos(c), O = [565, 205], L = 108, tip = t => [O[0] + L * Math.cos(t), O[1] - L * Math.sin(t)], arrow = (t, col, name) => { const [x, y] = tip(t), b = k => [x - 11 * Math.cos(t + k), y + 11 * Math.sin(t + k)]; svg.append(line([O, [x, y]], col, 3.5), make("polygon", { points: path([[x, y], b(.45), b(-.45)]), fill: col }), t === 0 && name === "you" ? words(x, y + 20, name, end) : words(x + (Math.cos(t) < -.3 ? 4 : 8), y - 9, name, Math.cos(t) < -.3 ? end : Math.cos(t) > .8 ? end : {})); };
        svg.append(line([O, tip(Math.PI / 2)], T.grey, 1.2, { "stroke-dasharray": "4 4" }), line([...Array(31).keys()].map(i => [O[0] + 30 * Math.cos(a * i / 30), O[1] - 30 * Math.sin(a * i / 30)]), T.law, 2)); arrow(0, T.ask, "you"); arrow(a, T.ask, "stranger"); svg.append(words(O[0], 236, `angle ${(a * DEG).toFixed(0)}°`, { ...mid, ...big }));
        say.textContent = `${same} same − ${n - same} different = dot product ${minus(2 * same - n)}. Divided by ${n}: cosine ${minus(c.toFixed(2))}. ` + (Math.abs(c) < 1e-9 ? "An exact right angle." : Math.abs(c) === 1 ? "The two arrows lie on one line." : n < 9 ? "With few questions, any angle is easy to get." : "Click an answer to flip it, or ask more questions.");
      }
      deal();
    };
    // 1b. The heap of angles
    views.angles = ({ el }) => {
      let n = 3, show = "angle", seed = 1; const [bar, set] = pick(["angle", "cosine", "raw dot product"], v => { show = v; draw(); }), [r1, s1] = steps([2, 3, 5, 10, 30, 100, 300, 1000], "dimensions n", () => n, v => { n = v; draw(); }), [svg, say] = board(el, 250, bar, box(r1, button("draw again", () => { seed++; draw(); })));
      function draw() {
        set(show); s1(); svg.replaceChildren(); const z = bells(dice(seed * 977 + n)), vals = [], law = angleLaw(n); let sq = 0; for (let i = 0; i < 1500; i++) { const a = fill(n, z), b = fill(n, z), c = cosine(a, b), v = show === "angle" ? angle(c) : show === "cosine" ? c : dot(a, b); vals.push(v); sq += (v - (show === "angle" ? 90 : 0)) ** 2; }
        const F = [20, 680, 30, 215], [lo, hi, bins] = show === "angle" ? [0, 180, 90] : show === "cosine" ? [-1, 1, 80] : [-100, 100, 80], f = show === "angle" ? a => law(a / DEG) / DEG : show === "cosine" ? c => law(Math.acos(clamp(c, -.9999, .9999))) / Math.sqrt(1 - Math.min(.9998, c * c)) : d => Math.exp(-d * d / 2 / n) / Math.sqrt(2 * Math.PI * n);
        const top = (show === "angle" ? 1.15 * Math.max(law(Math.PI / 2) / DEG, .008) : show === "cosine" ? Math.max(1.15 * law(Math.PI / 2), .8) : .1), [X, Y] = heap(svg, vals, F, lo, hi, bins, top); if (show !== "raw dot product" || n >= 30) curve(svg, X, Y, v => Math.min(top, f(v)), lo, hi, T.law, {}, 720);
        ticks(svg, X, 234, show === "angle" ? [0, 30, 60, 90, 120, 150, 180] : show === "cosine" ? [-1, -.5, 0, .5, 1] : [-100, -50, 0, 50, 100], v => show === "angle" ? v + "°" : String(v)); svg.append(words(20, 16, `1,500 pairs of random directions: ${show}`, big)); const sd = Math.sqrt(sq / 1500);
        say.textContent = show === "raw dot product" ? `Typical size ${sd.toFixed(1)}, and √n = ${Math.sqrt(n).toFixed(1)}. The raw dot product moves away from 0 when n grows! It only shrinks compared with the lengths, whose product is about n.` : show === "angle" ? `Typical distance from 90°: ${sd.toFixed(1)}°. ${n === 2 ? "In the plane, all angles are equally likely." : n < 10 ? "Wide open. Add dimensions." : `The rule 57.3°/√n gives ${(DEG / Math.sqrt(n)).toFixed(1)}°.`}` : `Typical cosine ±${sd.toFixed(3)}, and 1/√n = ${(1 / Math.sqrt(n)).toFixed(3)}. ${n === 3 ? "In 3 dimensions, all cosines are equally likely." : n === 2 ? "In the plane, cosines near ±1 are the most common." : "Purple is the exact law."}`;
      }
      draw();
    };
    // 2. The sphere is all equator
    views.globe = ({ el }) => {
      let n = 3, e = .2; const cx = 150, cy = 140, Rr = 118, [r1, s1] = steps([3, 5, 10, 30, 100, 300, 1000], "dimensions n", () => n, v => { n = v; draw(); }), [svg, say] = board(el, 275, box(r1)), back = make("g"), grip = bead(0, 0, T.law, 9, { class: "handle", tabindex: 0, role: "slider", "aria-label": "height of the band", "aria-valuemin": .02, "aria-valuemax": 1 }); svg.append(back, grip); svg.style.userSelect = "none";
      const put = v => { e = clamp(Math.round(v * 100) / 100, .02, 1); draw(); }; follow(svg, grip, (x, y) => put((cy - y) / Rr)); arrows(grip, (a, b) => put(e + .02 * (a + b)));
      function draw() {
        s1(); back.replaceChildren(); const z = bells(dice(n * 7 + 1)), half = Math.sqrt(1 - e * e) * Rr, h1 = e * Rr, arc = `M${cx - half} ${cy - h1}A${Rr} ${Rr} 0 0 0 ${cx - half} ${cy + h1}L${cx + half} ${cy + h1}A${Rr} ${Rr} 0 0 0 ${cx + half} ${cy - h1}Z`;
        back.append(make("circle", { cx, cy, r: Rr, class: "face" }), make("path", { d: arc, fill: T.law, "fill-opacity": .2 }), line([[cx, cy], [cx, cy - Rr]], T.good, 3), words(cx + 52, cy - Rr + 5, "pole: your vector"), words(10, 14, "600 random directions", big)); let k = 0;
        for (let i = 0; i < 600; i++) { const v = unit(fill(n, z)); if (Math.abs(v[0]) <= e) k++; back.append(bead(cx + Rr * v[1], cy - Rr * v[0], Math.abs(v[0]) <= e ? T.ask : T.alone, 1.8, { "fill-opacity": .75 })); }
        const law = angleLaw(n), g = t => law(Math.acos(t)) / Math.sqrt(1 - t * t), top = Math.max(1.12 * g(0), .7), L = 340, W = 340, X = t => L + W * (t + 1) / 2, Y = v => 240 - 200 * Math.min(1, v / top), P = []; for (let i = 0; i <= 200; i++) { const t = -e + 2 * e * i / 200; P.push([X(t), Y(g(clamp(t, -.999, .999)))]); }
        back.append(make("polygon", { points: path([[X(-e), 240], ...P, [X(e), 240]]), fill: T.law, "fill-opacity": .2 }), axis(L, L + W, 240)); curve(back, X, Y, g, -.999, .999, T.law, {}, 600); ticks(back, X, 257, [-1, -.5, 0, .5, 1]); back.append(words(L, 14, "how much surface at each height", big)); grip.setAttribute("cx", cx + half); grip.setAttribute("cy", cy - h1); grip.setAttribute("aria-valuenow", e);
        const q = inBand(n, e), rare = outBand(n, e); say.textContent = `The band from −${e.toFixed(2)} to ${e.toFixed(2)} holds ${q > .9995 ? "all but " + (rare < 1e-12 ? "less than 1 in a trillion" : "1 in " + big10(1 / rare)) : (100 * q).toFixed(1) + "%"} of the surface (${k} of these 600 dots). ` + (n === 3 ? `On an ordinary globe the share equals the height, ${e.toFixed(2)}: no height is special.` : "Height is the cosine with your vector. Whatever vector you call the pole, almost everything is at its equator.");
      }
      draw();
    };
    // 3. How many directions fit?
    views.pack = ({ el }) => {
      let n = 30, tol = 20, seed = 1; const [r1, s1] = steps([2, 3, 10, 30, 100, 300, 1000], "dimensions n", () => n, v => { n = v; draw(); }), [r2, s2] = steps([5, 10, 20, 30, 45], "allowed distance from 90°", () => tol, v => { tol = v; draw(); }, v => v + "°"), [svg, say] = board(el, 290, box(r1, r2, button("throw again", () => { seed++; draw(); })));
      function draw() {
        s1(); s2(); svg.replaceChildren(); const e = Math.sin(tol / DEG), [all, hit] = throwUntil(n, e, 400, dice(seed * 389 + n * 7 + tol)), N = all.length, m = Math.min(N, 40), pickd = N <= 40 ? [...all.keys()] : [...Array(39).keys(), N - 1], c = 232 / m; if (hit >= 0 && N > 40 && hit >= 39) pickd[38] = hit;
        svg.append(words(10, 14, "cosine of every pair", big)); pickd.forEach((a, i) => pickd.forEach((b, j) => { const v = a === b ? 0 : Math.abs(dot(all[a], all[b])); svg.append(rect(10 + j * c, 26 + i * c, c - .5, c - .5, a === b ? T.grey : v > e ? T.bad : T.ask, { "fill-opacity": a === b ? .5 : v > e ? 1 : .08 + .6 * v / e })); })); svg.append(words(10, 276, `blue: within ${tol}° of a right angle`));
        const X = v => 330 + 350 * Math.log10(v / 2) / Math.log10(500), Y = v => 246 - 210 * Math.min(1, Math.log10(Math.max(1, v)) / 12); svg.append(words(300, 14, "how many directions fit?", big)); [1, 1e3, 1e6, 1e9, 1e12].forEach((v, i) => svg.append(make("line", { x1: 330, x2: 680, y1: Y(v), y2: Y(v), class: "grid" }), words(325, Y(v) + 4, ["1", "1,000", "1 million", "1 billion", "1 trillion"][i], { ...end, style: "font-size:10.5px" })));
        svg.append(axis(330, 680, 246)); ticks(svg, X, 262, [2, 10, 100, 1000], big10); svg.append(words(330, 280, "dimensions n")); curve(svg, X, v => Y(v), v => v, 2, 1000, T.grey, { "stroke-dasharray": "5 4" }); const top = Math.min(1000, 4 * Math.log(1e12) / e / e), P = []; for (let i = 0; i <= 100; i++) { const v = 2 * (top / 2) ** (i / 100); P.push([X(v), Y(Math.exp(v * e * e / 4))]); } svg.append(line(P, T.law, 3), bead(X(n), Y(N), T.ask, 6), line([[X(n), 30], [X(n), 246]], T.ask, 1, { "stroke-dasharray": "2 4" }));
        svg.append(words(680, 280, "dashed: exact right angles", end));
        const sure = Math.exp(n * e * e / 4); say.textContent = (hit < 0 ? `400 random directions, and no pair is off by more than ${tol}°. ` : `Random throws clashed at direction number ${N} (red). `) + `Exact right angles: at most ${n}. ` + (sure > n ? `The proof promises at least ${big10(sure)} that fit within ${tol}° (purple).` : `The proof's promise (purple) is weak here. More dimensions change that.`);
      }
      draw();
    };
    // 4. Everybody is equally far away
    views.far = ({ el }) => {
      let n = 2, seed = 2; const [r1, s1] = steps([1, 2, 3, 10, 30, 100, 300, 1000], "dimensions n", () => n, v => { n = v; draw(); }), [svg, say] = board(el, 290, box(r1, button("draw again", () => { seed++; draw(); })));
      function draw() {
        s1(); svg.replaceChildren(); const r = dice(seed * 61 + n), z = bells(r), me = fill(n, z), D = [...Array(300)].map(() => { const v = fill(n, z); let s = 0; for (let i = 0; i < n; i++) s += (v[i] - me[i]) ** 2; return Math.sqrt(s / n); }), lo = Math.min(...D), hi = Math.max(...D), cx = 150, cy = 150, S = 130 / Math.max(2.4, hi);
        svg.append(words(10, 14, "you, and 300 strangers", big), make("circle", { cx, cy, r: S * Math.SQRT2, fill: "none", stroke: T.law, "stroke-width": 2, "stroke-dasharray": "6 4" })); D.forEach((d, i) => { const a = 2.39996 * i; svg.append(bead(cx + S * d * Math.cos(a), cy + S * d * Math.sin(a), d === lo ? T.good : d === hi ? T.alone : T.ask, d === lo || d === hi ? 6 : 2.6, { "fill-opacity": d === lo || d === hi ? 1 : .6 })); }); svg.append(make("circle", { cx, cy, r: 5, style: "fill:currentColor" }));
        const [X] = heap(svg, D, [340, 685, 34, 232], 0, 4, 80, n < 10 ? 1.2 : 1.2 * Math.sqrt(n) / 1.9); ticks(svg, X, 250, [0, 1, 2, 3, 4]); svg.append(bar2(X(Math.SQRT2), 34, 232, T.law, { "stroke-dasharray": "6 4" }), words(340, 14, "distance, divided by √n", big), words(X(Math.SQRT2) + 6, 46, "√2"));
        const q = hi / lo; say.textContent = `Nearest (green): ${lo.toFixed(2)}. Farthest (orange): ${hi.toFixed(2)}, that is ${q > 20 ? Math.round(q) : q.toFixed(q < 2 ? 2 : 1)} times as far. ` + (n < 10 ? "Here, “nearest” means something." : n < 300 ? "The ring closes in." : "“Nearest” has almost lost its meaning: everybody stands on one ring.");
      }
      draw();
    };
    // 4b. Only peel
    views.peel = ({ el }) => {
      let n = 3, p = .05; const [r1, s1] = steps([1, 2, 3, 5, 10, 20, 50, 100, 300], "dimensions n", () => n, v => { n = v; draw(); }), [r2, s2] = knob("peel, share of the radius", .01, .3, .01, () => p, v => { p = v; draw(); }, pct), [svg, say] = board(el, 215, box(r1, r2));
      function draw() {
        s1(); s2(); svg.replaceChildren(); const inner = (1 - p) ** n, b = ballShare(n), R0 = 85; svg.append(words(10, 14, "an orange", big), make("circle", { cx: 105, cy: 115, r: R0, fill: T.alone }), make("circle", { cx: 105, cy: 115, r: R0 * (1 - p), class: "box" }), make("circle", { cx: 105, cy: 115, r: R0 * (1 - p), fill: T.ask, "fill-opacity": .25 }), words(390, 14, "a ball in its box", big), rect(390, 30, 170, 170, T.grey, { "fill-opacity": .18, stroke: T.grey }), make("circle", { cx: 475, cy: 115, r: R0, fill: T.ask, "fill-opacity": .35 }));
        const tall = (x, v, c, name) => svg.append(rect(x, 30, 30, 170, c, { "fill-opacity": .18 }), rect(x, 200 - 170 * v, 30, 170 * v, c, { "fill-opacity": .8 }), words(x + 38, 48, name), words(x + 38, 66, v > .0005 ? (100 * v).toFixed(v < .1 ? 2 : 1) + "%" : v.toExponential(0).replace(/e-(\d+)/, (_, k) => " · 10⁻" + [...k].map(c => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]).join("")), big)); tall(215, 1 - inner, T.alone, "peel"); tall(572, b, T.ask, "ball");
        say.textContent = `With ${n} dimension${n > 1 ? "s" : ""}, a peel of ${pct(p)} of the radius holds ${(100 * (1 - inner)).toFixed(1)}% of the orange. ` + (n < 4 ? "The ball fills much of its box." : n < 20 ? "The ball leaves most of its box empty: the corners win." : "Almost all of the box is corners, and almost all of the orange is peel. (The flat drawing can't show this, only the bars can.)");
      }
      draw();
    };
    // 5. One list of numbers that holds many words
    const WORDS = ["apple", "moon", "violin", "river", "tiger", "chess", "pepper", "cloud", "anchor", "ticket", "lemon", "robot"];
    views.memory = ({ el }) => {
      let n = 300, extra = 0, held = new Set([0, 3, 4, 7]); const [r1, s1] = steps([10, 30, 100, 300, 1000, 3000], "dimensions n", () => n, v => { n = v; draw(); }), [r2, s2] = steps([0, 10, 30, 100, 300], "other words stored", () => extra, v => { extra = v; draw(); }), [svg, say] = board(el, 262, box(r1, r2));
      function draw() {
        s1(); s2(); svg.replaceChildren(); const r = dice(n + 11), coin = () => r() < .5 ? -1 : 1, V = WORDS.map(() => fill(n, coin)), m = new Float64Array(n); for (let k = 0; k < extra; k++) { for (let i = 0; i < n; i++) m[i] += coin(); } held.forEach(k => V[k].forEach((v, i) => { m[i] += v; }));
        svg.append(words(10, 14, "the memory: one list of numbers (first 50 shown)", big)); const top = Math.max(1, ...m.slice(0, 50).map(Math.abs)); for (let i = 0; i < Math.min(50, n); i++) svg.append(rect(10 + i * 13.6, 24, 12.4, 16, m[i] > 0 ? T.ask : T.grey, { "fill-opacity": .08 + .9 * Math.abs(m[i]) / top }));
        const Y = v => 190 - 62 * clamp(v, -.7, 1.75); svg.append(words(10, 64, "ask for a word: dot product with the memory, divided by n", big), axis(10, 690, Y(0)), make("line", { x1: 10, x2: 690, y1: Y(.5), y2: Y(.5), stroke: T.law, "stroke-width": 2, "stroke-dasharray": "6 4" }), words(690, 64, "above the dashed line: stored", end)); let wrong = 0;
        WORDS.forEach((w, k) => { const v = dot(m, V[k]) / n, inn = held.has(k), bad = (v > .5) !== inn, x = 14 + k * 56; wrong += bad; const G = make("g", { "aria-label": `${w}, ${inn ? "stored" : "not stored"}`, "aria-pressed": inn }); G.append(rect(x, 78, 46, 180, T.grey, { "fill-opacity": 0 }), rect(x + 6, Math.min(Y(v), Y(0)), 34, Math.abs(Y(v) - Y(0)), bad ? T.bad : inn ? T.good : T.ask, { "fill-opacity": .8 }), rect(x - 2, 236, 52, 20, inn ? T.good : T.grey, { "fill-opacity": .2, rx: 4 }), words(x + 24, 250, w, mid)); press(G, () => { inn ? held.delete(k) : held.add(k); draw(); svg.querySelectorAll("g[role=button]")[k]?.focus({ preventScroll: true }); }); svg.append(G); });
        const K = held.size + extra; say.textContent = `${many(K, "word")} in ${n} numbers. Noise √(K/n) = ${Math.sqrt(K / n).toFixed(2)}. ` + (wrong ? `${many(wrong, "wrong answer")} (red). Use more dimensions or store less.` : "All 12 answers are right. Click words to store or remove them, then store many others.");
      }
      draw();
    };
    // 5b. Random shadows keep distances
    views.shadow = ({ el }) => {
      let k = 20, seed = 1; const n = 2000, z = bells(dice(5)), base = [...Array(5)].map(() => fill(n, z)), pts = [...Array(30)].map((_, i) => { const s = .25 + .35 * (i % 3), e = fill(n, z); return base[i % 5].map((v, j) => (.55 * v + s * e[j]) / Math.sqrt(n)); }), gap = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2; return Math.sqrt(s); };
      const pairs = []; for (let i = 0; i < 30; i++) for (let j = 0; j < i; j++) pairs.push([i, j, gap(pts[i], pts[j])]); const [r1, s1] = steps([1, 2, 5, 10, 20, 50, 100, 300, 1000], "numbers kept, k", () => k, v => { k = v; draw(); }), [svg, say] = board(el, 270, box(r1, button("other random directions", () => { seed++; draw(); })));
      function draw() {
        s1(); svg.replaceChildren(); const r = dice(seed * 17 + k), low = pts.map(() => new Float64Array(k)); for (let a = 0; a < k; a++) { const d = fill(n, () => r() < .5 ? -1 : 1); pts.forEach((p, i) => { low[i][a] = dot(p, d) / Math.sqrt(k); }); }
        const X = v => 60 + 300 * v / 2, Y = v => 230 - 200 * Math.min(2, v) / 2; svg.append(words(60, 14, "each dot: one pair of 30 points", big), line([[X(0), Y(0)], [X(2), Y(2)]], T.law, 2), axis(60, 360, 230), make("line", { x1: 60, x2: 60, y1: 30, y2: 230, class: "axis" }), words(360, 248, "true distance, 2,000 numbers", end), make("text", { x: 0, y: 0, transform: "translate(50 130) rotate(-90)", ...mid }, `distance with ${k}`)); let worst = 0, sq = 0;
        const off = pairs.map(([i, j, d]) => { const q = gap(low[i], low[j]) / d; worst = Math.max(worst, Math.abs(q - 1)); sq += (q - 1) ** 2; svg.append(bead(X(d), Y(q * d), T.ask, 2.6, { "fill-opacity": .5 })); return q; }); const [X2] = heap(svg, off, [420, 685, 34, 230], 0, 2, 50, 6); svg.append(words(420, 14, "distance kept / true distance", big), bar2(X2(1), 34, 230, T.law)); ticks(svg, X2, 248, [0, .5, 1, 1.5, 2]);
        say.textContent = `${big10(n)} numbers per point squeezed into ${big10(k)}. Typical error ${pct(Math.sqrt(sq / off.length))}, and the rule 1/√(2k) says ${pct(Math.sqrt(1 / (2 * k)))}. Worst pair: ${pct(worst)}. ` + (k < 10 ? "Too few: the shadow is distorted." : k < 300 ? "The picture holds together." : "Nearly perfect, although nobody looked at the data to choose the directions.");
      }
      draw();
    };
    // 6. How many dimensions are real?
    views.real = ({ el }) => {
      const PRE = { "all count": () => 1, "fading": i => 1 / (i + 1), "three real": i => i < 3 ? 1 : .01 }; let name = "all count", l = Array(20).fill(1), lean = 0; const [bar, set] = pick(Object.keys(PRE), v => { name = v; l = l.map((_, i) => PRE[v](i)); draw(); }), [r1, s1] = knob("shared opinion", 0, 1.5, .1, () => lean, v => { lean = v; draw(); }, v => v.toFixed(1)), [svg, say] = board(el, 262, bar, box(r1, button("subtract the average", () => { lean = 0; draw(); }))); svg.style.userSelect = "none";
      const back = make("g"); svg.append(back); const X0 = 14, w = 14, grips = l.map((_, i) => { const g = rect(X0 + i * w, 28, w, 205, T.ask, { "fill-opacity": 0, tabindex: 0, role: "slider", "aria-label": `spread of answer ${i + 1}`, "aria-valuemin": 0, "aria-valuemax": 1, style: "cursor:ns-resize;touch-action:none" }); follow(svg, g, (x, y) => { const k = clamp(Math.floor((x - X0) / w), 0, 19); l[k] = clamp((230 - y) / 190, .01, 1); name = ""; draw(); }); arrows(g, (a, b) => { l[i] = clamp(l[i] + .1 * (a + b), .01, 1); name = ""; draw(); }); svg.append(g); return g; });
      function draw() {
        set(name); s1(); back.replaceChildren(); back.append(words(X0, 14, "drag: how much answers differ", big), axis(X0, X0 + 20 * w, 230), words(X0, 248, "20 questions")); l.forEach((v, i) => { back.append(rect(X0 + i * w + 1, 230 - 190 * v, w - 2, 190 * v, T.ask, { "fill-opacity": .7 })); grips[i].setAttribute("aria-valuenow", v.toFixed(2)); });
        const z = bells(dice(3)), s = l.map(Math.sqrt), person = () => s.map(v => lean + v * z()), A = []; for (let i = 0; i < 3000; i++) A.push(angle(cosine(person(), person()))); const eff = realDims(l), avg = mean(A), [X] = heap(back, A, [345, 685, 34, 230], 0, 180, 60, .035); ticks(back, X, 248, [0, 45, 90, 135, 180], v => v + "°"); back.append(words(345, 14, "angle between two strangers", big), bar2(X(90), 34, 230, T.law, { "stroke-dasharray": "6 4" }));
        const wide = Math.sqrt(mean(A.map(a => (a - 90) ** 2))); say.textContent = lean > 0 ? `Everybody leans the same way, so strangers look alike: ${avg.toFixed(0)}° on average. More questions won't help. Subtract the average answer first.` : `Real dimensions: ${eff.toFixed(1)} of 20. Typical distance from 90°: ${wide.toFixed(0)}°. ` + (eff > 15 ? "Every question adds something new." : "Questions whose answers hardly differ don't count, however many there are.");
      }
      draw();
    };
    // 7. Any quantity that leans on no single input
    const shared = (a, b) => { let p = new Uint16Array(b.length + 1); for (const x of a) { let left = 0; for (let j = 1; j <= b.length; j++) { const up = p[j], v = x === b[j - 1] ? left + 1 : Math.max(up, p[j - 1]); left = up; p[j] = v; } } return p[b.length]; };
    // name: [inputs, what one input can change at most, sum of the squared changes, one reading]
    const QUANTITY = {
      "cosine": ["n answers of a stranger", n => 2 / n, n => 4 / n, (n, r) => { let s = 0; for (let i = 0; i < n; i++) s += r() < .5 ? -1 : 1; return s / n; }],
      "empty boxes": ["n balls thrown into n boxes", n => 1 / n, n => 1 / n, (n, r) => { const full = new Uint8Array(n); for (let i = 0; i < n; i++) full[Math.floor(r() * n)] = 1; return 1 - sum([...full]) / n; }],
      "shared letters": ["two random words, n letters in all", n => 2 / n, n => 4 / n, (n, r) => { const w = () => Array.from({ length: n / 2 }, () => Math.floor(4 * r())); return shared(w(), w()) / (n / 2); }],
      "first answer only": ["n answers", () => 1, () => 1, (n, r) => r() < .5 ? 0 : 1],
      "odd or even": ["n coin flips", () => 1, n => n, (n, r) => { let s = 0; for (let i = 0; i < n; i++) s += r() < .5; return s % 2; }],
    };
    const ABOUT = { "cosine": "Section 1 again.", "empty boxes": "The share of boxes that stay empty.", "shared letters": "The longest list of letters found in both words in the same order (gaps allowed), as a share of a word. Nobody knows a formula for its average, and still it is steady.", "first answer only": "One input decides everything, so more inputs don't help.", "odd or even": "Is the number of heads odd? Every single coin can flip the answer, so it never settles." };
    views.steady = ({ el }) => {
      let name = "empty boxes", n = 10, seed = 1; const [bar, set] = pick(Object.keys(QUANTITY), v => { name = v; draw(); }), [r1, s1] = steps([10, 30, 100, 300, 1000], "inputs n", () => n, v => { n = v; draw(); }), [svg, say] = board(el, 235, bar, box(r1, button("draw again", () => { seed++; draw(); })));
      function draw() {
        set(name); s1(); svg.replaceChildren(); const [what, most, squares, f] = QUANTITY[name], r = dice(seed * 53 + n), turns = name === "shared letters" ? (n > 300 ? 250 : 600) : 1500, V = Array.from({ length: turns }, () => f(n, r)), lo = name === "cosine" ? -1 : 0, m = mean(V), t = Math.sqrt(squares(n) * Math.log(200) / 2), F = [20, 680, 34, 200], X = v => 20 + 660 * (v - lo) / (1 - lo), a = Math.max(lo, m - t), b = Math.min(1, m + t);
        svg.append(rect(X(a), 34, X(b) - X(a), 166, T.law, { "fill-opacity": .16 })); const bins = 100, c = new Float64Array(bins); V.forEach(v => c[clamp(Math.floor((v - lo) / (1 - lo) * bins), 0, bins - 1)]++); const top = Math.max(...c); c.forEach((k, i) => { if (k) svg.append(rect(20 + i * 6.6, 200 - 150 * k / top, 5.6, 150 * k / top, T.ask, { "fill-opacity": .7 })); }); svg.append(axis(20, 680, 200)); ticks(svg, X, 218, lo ? [-1, -.5, 0, .5, 1] : [0, .25, .5, .75, 1]);
        svg.append(words(20, 16, `${name}: ${what}, ${big10(turns)} tries`, big), words(680, 16, "purple: promised for 99%", end)); const sd = Math.sqrt(mean(V.map(v => (v - m) ** 2)));
        say.textContent = `${ABOUT[name]} One input changes it by at most ${+most(n).toPrecision(2)}. Typical distance from its average: ${sd.toFixed(3)}. ` + (squares(n) >= 1 ? "The promise covers everything, so it says nothing." : t < .5 ? "The promise holds with room to spare." : "");
      }
      draw();
    };
    // 7b. Grow half of a sphere
    const HALVES = {
      "upper half": [(x, y) => Math.max(0, -Math.asin(y)), () => 0],
      "two quarters": [(x, y) => x * y > 0 ? 0 : Math.asin(Math.min(Math.abs(x), Math.abs(y))), () => 0],
      "middle belt": [(x, y, m) => Math.max(0, Math.asin(Math.abs(y)) - Math.asin(m)), 1],
    };
    // Height that splits the sphere into a belt and two caps of the same total size
    const beltEdge = n => { let a = 0, b = 1; for (let i = 0; i < 30; i++) { const c = (a + b) / 2; inBand(n, c) < .5 ? a = c : b = c; } return a; };
    views.grow = ({ el }) => {
      let name = "two quarters", n = 3, e = 10; const [bar, set] = pick(Object.keys(HALVES), v => { name = v; draw(); }); bar.prepend(h("span", "", "start with the")); const [r1, s1] = steps([3, 10, 30, 100, 300, 1000], "dimensions n", () => n, v => { n = v; draw(); }), [r2, s2] = knob("grow by", 0, 40, 1, () => e, v => { e = v; draw(); }, v => v + "°"), [svg, say] = board(el, 275, bar, box(r1, r2));
      function draw() {
        set(name); s1(); s2(); svg.replaceChildren(); const z = bells(dice(n + 5)), m = beltEdge(n), pts = [...Array(1500)].map(() => { const v = unit(fill(n, z)); return [v[0], v[1]]; }), zoom = Math.max(1, Math.round(Math.sqrt(n) / 3.3)), cx = 145, cy = 145, Rr = 112, near = Object.fromEntries(Object.entries(HALVES).map(([k, [f]]) => [k, pts.map(([x, y]) => f(x, y, m) * DEG)])), mine = near[name];
        svg.append(words(10, 14, zoom > 1 ? `1,500 points, zoomed in ${zoom} times` : "1,500 points of the sphere", big)); if (zoom === 1) svg.append(make("circle", { cx, cy, r: Rr, class: "face" })); else svg.append(rect(cx - Rr, cy - Rr, 2 * Rr, 2 * Rr, "none", { class: "face" })); const cap = v => clamp(v * zoom, -1, 1) * Rr;
        pts.forEach(([x, y], i) => { const d = mine[i]; svg.append(bead(cx + cap(x), cy - cap(y), d === 0 ? T.ask : d <= e ? T.law : T.alone, 1.9, { "fill-opacity": .75 })); });
        svg.append(words(330, 14, "share covered after growing", big)); const X = v => 350 + 320 * v / 40, Y = v => 228 - 380 * (v - .5); svg.append(axis(350, 670, 228)); [.5, .75, 1].forEach(v => svg.append(make("line", { x1: 350, x2: 670, y1: Y(v), y2: Y(v), class: "grid" }), words(345, Y(v) + 4, pct(v), end))); ticks(svg, X, 245, [0, 10, 20, 30, 40], v => v + "°");
        Object.keys(HALVES).forEach(k => { const P = []; if (k === "upper half") for (let a = 0; a <= 40; a++) P.push([X(a), Y(a ? 1 - outBand(n, Math.sin(a / DEG)) / 2 : .5)]); else { const s = near[k].slice().sort((a, b) => a - b), base = s.filter(v => v === 0).length; for (let a = 0; a <= 40; a++) { let c = base; while (c < s.length && s[c] <= a) c++; P.push([X(a), Y(Math.max(.5, a ? c / s.length : .5))]); } } svg.append(line(P, k === "upper half" ? T.law : T.ask, k === name ? 3.5 : 1.6, { "stroke-opacity": k === name ? 1 : .55 })); });
        svg.append(line([[X(e), 34], [X(e), 228]], T.grey, 1, { "stroke-dasharray": "3 4" }), words(670, 264, "purple: upper half, the slowest. blue: the other two", end)); const got = name === "upper half" ? (e ? 1 - outBand(n, Math.sin(e / DEG)) / 2 : .5) : e ? mine.filter(v => v <= e).length / 1500 : .5;
        say.textContent = `Blue is half of the surface. Grown by ${e}° (purple points), it covers ${got > .9995 ? "over 99.9%" : (100 * got).toFixed(1) + "%"}. ` + (e === 0 ? "Now let it grow." : n === 3 ? "On a globe, much stays uncovered (orange). Add dimensions." : got > .99 ? "Almost every point was close to the blue half all along, whatever its shape." : "More dimensions let it cover more.");
      }
      draw();
    };
    // Finale: one friend among many strangers
    views.friend = ({ el }) => {
      let n = 100, N = 100000, share = .2, copies = 1, seed = 1; const [bar, set] = pick(["all questions new", "each asked 5 times"], v => { copies = v[0] === "a" ? 1 : 5; draw(); }), [r1, s1] = steps([10, 30, 100, 200, 500, 1000, 1500, 2000, 5000, 10000], "questions n", () => n, v => { n = v; draw(); }), [r2, s2] = steps([10, 100, 1000, 10000, 100000], "strangers", () => N, v => { N = v; draw(); }, big10), [r3, s3] = knob("true likeness of your friend", .05, .6, .05, () => share, v => { share = v; draw(); }, v => v.toFixed(2)), [svg, say] = board(el, 225, bar, box(r1, r2, r3, button("new party", () => { seed++; draw(); })));
      function draw() {
        set(copies === 1 ? "all questions new" : "each asked 5 times"); s1(); s2(); s3(); svg.replaceChildren(); const eff = n / copies, sd = 1 / Math.sqrt(eff), r = dice(seed * 71 + 13), z = bells(r), all = new Float64Array(N); for (let i = 0; i < N; i++) { const g = z(); all[i] = g / Math.sqrt(g * g + eff - 1); }; const best = all.reduce((a, b) => Math.max(a, b), -1), f = clamp(share + z() * sd * Math.sqrt(1 - share * share), -1, 1), lim = Math.min(1, Math.sqrt(2 * Math.log(N) / eff)), X = v => 20 + 660 * (v + 1) / 2, c = new Float64Array(132); for (const v of all) c[Math.min(131, Math.floor((v + 1) * 66))]++;
        c.forEach((k, i) => { if (k) svg.append(rect(20 + i * 5, 190 - 130 * Math.log10(1 + k) / 5, 4, 130 * Math.log10(1 + k) / 5, T.ask, { "fill-opacity": .6 })); }); svg.append(axis(20, 680, 190)); ticks(svg, X, 208, [-1, -.5, 0, .5, 1]); svg.append(words(20, 14, "cosine with you (each step up: 10 times as many strangers)", big), bar2(X(lim), 46, 190, T.law, { "stroke-dasharray": "6 4" }), words(X(lim) + (lim > .8 ? -5 : 5), 56, "luck's limit", lim > .8 ? end : {}), bar2(X(f), 78, 190, T.good), bead(X(f), 78, T.good, 8), words(X(f) + (f < lim ? -12 : 12), 82, "friend", f < lim ? end : {}));
        const p = friendWins(share, eff, N), hard = N === 100000 && Math.abs(share - .2) < .01 && copies === 1; say.textContent = (f > best ? "At this party your friend is the closest match. " : "At this party a stranger looks more like you than your friend does. ") + `The friend wins about ${p > .995 && p < .9995 ? "99" : Math.round(100 * p)} of 100 parties. ` + (copies > 1 ? `${n} questions, but only ${eff} real ones.` : hard && p >= .95 ? (n <= 1000 ? "✓ Solved with the fewest questions on this slider." : "✓ Solved, but fewer questions are enough.") : (lim < 1 ? `Luck's limit √(2 ln N / n) is ${lim.toFixed(2)}.` : "Luck's limit √(2 ln N / n) is above 1: in this crowd, luck alone can copy anybody."));
      }
      draw();
    };
    export default { render({ model, el }) { views[model.get("mode")]({ el }); } };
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
    mode = traitlets.Unicode("answers").tag(sync=True)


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
    """Run the reader's rule on a few searches."""
    try:
        scope = {}
        exec(source, scope)  # noqa: S102
        real = scope["is_real"]
        tests = {
            "cosine 0.3, 1,000 questions, a million strangers: real": bool(real(0.3, 1000, 10**6))
            is True,
            "cosine 0.6, 10 questions, 1,000 strangers: may be luck": bool(real(0.6, 10, 1000))
            is False,
            "cosine 0.1, 10,000 questions, a million strangers: real": bool(real(0.1, 10000, 10**6))
            is True,
            "cosine 0.4, 100 questions, 10 strangers: real": bool(real(0.4, 100, 10)) is True,
            "cosine 0.4, 100 questions, a million strangers: may be luck": bool(
                real(0.4, 100, 10**6)
            )
            is False,
        }
    except Exception as problem:  # noqa: BLE001
        return f"✗ `{type(problem).__name__}: {problem}`"
    rows = "\n".join(f"- {'✓' if ok else '✗'} {name}" for name, ok in tests.items())
    if all(tests.values()):
        return rows + "\n\n**All right.** Your rule knows how lucky a large crowd can get."
    return (
        rows
        + "\n\n**Not yet.** Hint: the finale says where luck ends. `from math import log, sqrt` helps."
    )


@app.cell(hide_code=True)
def _():
    _a = mo.md("""
    # High dimensions: why strangers meet at a right angle

    Pick two directions at random. In a space with many dimensions they are almost surely **nearly at a right angle**: the cosine between them is close to 0. This lesson shows why, how close, what follows, and when it fails.
    """)
    _b = mo.mermaid("""
    graph LR
        A["1. Strangers<br/>meet at 90°"] -->|"see it<br/>as a shape"| B["2. A sphere is<br/>all equator"]
        B -->|"exceptions are<br/>very rare"| C["3. Room for<br/>many directions"]
        C -->|"use<br/>Pythagoras"| D["4. Everybody is<br/>equally far"]
    """)
    _c = mo.mermaid("""
    graph LR
        D["4. Equally<br/>far"] -->|"put it<br/>to work"| E["5. Useful<br/>luck"]
        E -->|"check the<br/>assumptions"| F["6. When<br/>it fails"]
        F -->|"ask what<br/>they share"| H["7. The general<br/>theory"]
        H -->|"combine<br/>all"| G["Finale: find<br/>a friend"]
    """)
    mo.vstack([_a, _b, _c])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: vectors, dot product and cosine": mo.md(r"""
    A **vector** is a list of numbers, $x = (x_1, \dots, x_n)$. Think of an arrow in a space with $n$ **dimensions**, one for each number.

    The **dot product** multiplies matching entries and adds up: $x \cdot y = x_1 y_1 + \dots + x_n y_n$. The length is $|x| = \sqrt{x \cdot x}$, as in Pythagoras.

    The **cosine** of the angle between two arrows is $\frac{x \cdot y}{|x|\,|y|}$. It is 1 for the same direction, 0 for a right angle (**orthogonal**) and −1 for opposite directions. Example: $(1, 1) \cdot (1, -1) = 1 - 1 = 0$, a right angle.
    """),
            "Optional refresher: average, variance and the bell curve": mo.md(r"""
    $E[X]$ is the **average** of a random number $X$ over many tries. Its **variance** is the average squared distance from that average, and the square root of the variance is the typical distance.

    For independent numbers, averages of products multiply, $E[XY] = E[X]\,E[Y]$, and variances add up. So a sum of $n$ fair ±1 coins has the variance $n$ and is typically about $\sqrt n$ away from 0. For large $n$ it follows the **bell curve**.
    """),
            "Optional refresher: e and logarithms": mo.md(r"""
    $e \approx 2.718$. The function $e^{x}$ grows faster than any power of $x$, and $e^{-x}$ shrinks as fast. $\ln$ undoes it: $\ln(e^x) = x$. Logarithms grow very slowly: $\ln(1{,}000{,}000) \approx 13.8$.

    $\cosh x = \frac{e^x + e^{-x}}2$ is the average of $e^{x}$ and $e^{-x}$.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Strangers meet at 90°

    You and a stranger answer the same yes/no questions by flipping coins. Yes is +1, no is −1, so each of you is an arrow. **Click answers to flip them, then ask more questions.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("answers")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Any two arrows lie in a common plane, so the angle is real even with 100 questions. Now meet 1,500 strangers, with answers from a bell curve so that every direction is equally likely. **Raise n, then look at the raw dot product.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("angles")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the cosine is about 1/√n**"),
            proof(
                [
                    (
                        r"x\cdot y=x_1y_1+\dots+x_ny_n",
                        "Assume: all entries are independent, with average 0 and variance 1.",
                    ),
                    (
                        r"E[x_iy_i]=E[x_i]\,E[y_i]=0",
                        "Independent, so the averages multiply. Likes and dislikes cancel.",
                    ),
                    (r"E[(x_iy_i)^2]=E[x_i^2]\,E[y_i^2]=1", "So each term has the variance 1."),
                    (
                        r"\text{variance of }x\cdot y\,=\,n",
                        "Variances of independent terms add up. The dot product is typically ±√n.",
                    ),
                    (
                        r"|x|\,|y|\approx\sqrt n\cdot\sqrt n=n",
                        "Each squared length is a sum of n terms with average 1. For coin flips this is exact.",
                    ),
                    (
                        r"\cos\approx\pm\frac{\sqrt n}{n}=\pm\frac1{\sqrt n}",
                        "The sum grows, but the lengths grow faster. In degrees: 90° ± 57.3°/√n.",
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
    So "the product is 0" means the **cosine**, not the raw dot product. Transformers must [divide their dot products by √n](https://arxiv.org/abs/1706.03762) for exactly this reason.

    ## 2. A sphere is all equator

    Section 1 counted answers. Now see the same fact as a shape: all directions together form a sphere, and yours is the north pole. **Drag the purple handle, then raise n.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("globe")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The dots are true shadows: two of the n coordinates. They gather in the middle because their length is hidden in the other dimensions.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: most of the surface is at the equator**"),
            proof(
                [
                    (
                        r"\text{ring at angle }\theta:\ \text{radius }\sin\theta",
                        "Directions at the angle θ from the pole form a ring. On a globe it is a circle of latitude.",
                    ),
                    (
                        r"\text{size of the ring}\ \propto\ (\sin\theta)^{n-2}",
                        "On a globe (n = 3) a ring is a curve: power 1. Each extra dimension adds one power.",
                    ),
                    (
                        r"\theta=90^\circ+\delta:\ \ (\cos\delta)^{n-2}",
                        "Measure from the equator. cos δ is below 1, and a large power crushes it.",
                    ),
                    (
                        r"\cos\delta\le e^{-\delta^2/2}",
                        "Because ln cos δ = −δ²/2 − δ⁴/12 − …, with only minus signs.",
                    ),
                    (
                        r"\text{density}\ \lesssim\ e^{-(n-2)\,\delta^2/2}",
                        "A bell curve of width 1/√(n − 2) around 90°, up to a constant factor.",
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
    How rare are exceptions? For coin-flip answers, the bound needs only one trick.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: large cosines are exponentially rare**"),
            proof(
                [
                    (
                        r"\cos=\frac{s_1+\dots+s_n}{n},\quad s_i=x_iy_i",
                        "The product of two fair ±1 coins is again a fair ±1 coin.",
                    ),
                    (
                        r"E[e^{\epsilon s}]=\cosh\epsilon\le e^{\epsilon^2/2}",
                        "Compare the series: ε²ᵏ/(2k)! is at most (ε²/2)ᵏ/k!, because (2k)! ≥ 2ᵏ k!.",
                    ),
                    (
                        r"E[e^{\epsilon(s_1+\dots+s_n)}]\le e^{n\epsilon^2/2}",
                        "Independent coins: the averages multiply.",
                    ),
                    (
                        r"P(\cos\ge\epsilon)\cdot e^{n\epsilon^2}\le e^{n\epsilon^2/2}",
                        "When cos ≥ ε, the value in step 3 is at least e^(nε²). Rare events can't add more than the average.",
                    ),
                    (
                        r"P(\cos\ge\epsilon)\le e^{-n\epsilon^2/2}",
                        "Divide. Both signs together: at most 2e^(−nε²/2).",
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
    Uniformly random directions obey the same bound; we checked it numerically here, and textbooks prove it.

    ## 3. Room for many directions

    Only n arrows can be *exactly* at right angles in n dimensions. But if exceptions are that rare, far more fit when *almost* is enough. **Throw random directions until two clash (red), and raise n.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("pack")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: exponentially many directions fit**"),
            proof(
                [
                    (
                        r"N\text{ random vectors: fewer than }\frac{N^2}{2}\text{ pairs}",
                        "Each pair can go wrong. Use ±1 vectors, as in section 2.",
                    ),
                    (
                        r"P(\text{one pair clashes})\le 2e^{-n\epsilon^2/2}",
                        "A clash means: the cosine is beyond ±ε.",
                    ),
                    (
                        r"P(\text{any clash})<N^2e^{-n\epsilon^2/2}",
                        "The chance of any is at most the sum of the chances.",
                    ),
                    (
                        r"N=e^{n\epsilon^2/4}\ \Rightarrow\ P(\text{any clash})<1",
                        "The right side is now exactly 1.",
                    ),
                    (
                        r"\text{So some choice has no clash.}",
                        "If every choice clashed, the chance would be 1. Nobody had to construct it.",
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
    Neural networks seem to use this room: they can store [more features than they have neurons](https://arxiv.org/abs/2209.10652), a little bit mixed. That mixing has a price that no clever choice removes.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a floor for the overlap (Welch's bound)**"),
            proof(
                [
                    (
                        r"S_{kl}=\sum_i v_{ik}v_{il}",
                        "Take any N unit vectors v₁ … v_N in n dimensions, and collect them in an n × n table.",
                    ),
                    (
                        r"\sum_{i,j}(v_i\cdot v_j)^2=\sum_{k,l}S_{kl}^2",
                        "Write out both sides: the same products in another order.",
                    ),
                    (
                        r"\ge\sum_kS_{kk}^2\ \ge\ \frac1n\Big(\sum_kS_{kk}\Big)^2",
                        "Keep only the diagonal. Then: an average of squares is at least the square of the average.",
                    ),
                    (
                        r"=\frac{N^2}{n}",
                        "The diagonal adds up all squared lengths, and there are N of them, each 1.",
                    ),
                    (
                        r"\text{average}_{i<j}\,(v_i\cdot v_j)^2\ge\frac{N-n}{n(N-1)}",
                        "Remove the N products of a vector with itself. For N much larger than n this is about 1/n.",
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
    Random vectors have exactly the average 1/n, so for a large crowd pure luck is almost as good as the best design. One study links this 1/n to [why larger language models make fewer errors](https://arxiv.org/abs/2505.10465).

    ## 4. Everybody is equally far away

    Right angles and Pythagoras fix the distances, too. **Raise n and watch the nearest and the farthest stranger.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("far")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: all distances become equal**"),
            proof(
                [
                    (r"|x-y|^2=|x|^2+|y|^2-2\,x\cdot y", "Multiply out (x − y)·(x − y)."),
                    (
                        r"\frac{|x|^2}{n}\approx1,\quad\frac{|y|^2}{n}\approx1,\quad\frac{x\cdot y}{n}\approx0",
                        "From section 1, each off by only about 1/√n.",
                    ),
                    (
                        r"\frac{|x-y|^2}{n}\approx1+1-0=2",
                        "Pythagoras with a right angle: two sides of length √n.",
                    ),
                    (
                        r"|x-y|\approx\sqrt2\cdot\sqrt n",
                        "The same for every pair. Any three strangers form an equal-sided triangle.",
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
    This is a part of the **curse of dimensionality**: for such data, [nearest-neighbour search loses its meaning](https://doi.org/10.1007/3-540-49257-7_15). Volume behaves just as strangely. **Raise n.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("peel")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: an orange is almost all peel**"),
            proof(
                [
                    (
                        r"\text{volume of a ball}=c_n\,r^n",
                        "Stretch a shape by r in each of n directions: its volume grows by rⁿ.",
                    ),
                    (
                        r"\frac{\text{inside}}{\text{all}}=\frac{c_n\,((1-p)r)^n}{c_n\,r^n}=(1-p)^n",
                        "The inside is a ball with a radius smaller by the share p.",
                    ),
                    (
                        r"(1-p)^n\le e^{-pn}",
                        "Because 1 − p ≤ e^(−p). With p = 5% and n = 100, less than 1% is inside.",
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
    ## 5. Useful luck

    So strangers hardly disturb each other. That makes one list of numbers a **memory**: give every word a random ±1 vector, and simply add up the words to store. **Click words, then store more or use fewer dimensions.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("memory")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: why words can be read back**"),
            proof(
                [
                    (r"m=v_1+v_2+\dots+v_K", "The memory is the sum of the K stored words."),
                    (
                        r"\frac{m\cdot v_1}{n}=\frac{v_1\cdot v_1}{n}+\sum_{k\ge2}\frac{v_k\cdot v_1}{n}",
                        "Ask for word 1. The dot product splits over the sum.",
                    ),
                    (
                        r"=1+\text{noise},\quad\text{noise}\approx\pm\sqrt{\tfrac{K-1}{n}}",
                        "Each stranger adds ±1/√n, and their variances add up.",
                    ),
                    (
                        r"\text{word not stored: }0+\text{noise}\approx\pm\sqrt{\tfrac Kn}",
                        "So a limit at 0.5 tells both cases apart while K is much smaller than n.",
                    ),
                    (
                        r"P(\text{noise}\ge\tfrac12)\le e^{-n/(8K)}",
                        "Section 2 again: the noise is the sum of at most nK coins, divided by n.",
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
    This idea is called [hyperdimensional computing](https://doi.org/10.1007/s12559-009-9009-8). The second use is shrinking data: **keep only k random shadows of 2,000 numbers.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("shadow")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: random shadows keep lengths**"),
            proof(
                [
                    (
                        r"s=r\cdot x=\sum_ir_ix_i,\quad r_i=\pm1",
                        "One shadow of x (for example the difference of two points) on a random direction.",
                    ),
                    (
                        r"E[s^2]=\sum_ix_i^2+2\sum_{i<j}E[r_ir_j]\,x_ix_j",
                        "Multiply out the square. Equal indices give rᵢ² = 1.",
                    ),
                    (
                        r"E[s^2]=|x|^2",
                        "The coins are independent with average 0, so all mixed terms vanish.",
                    ),
                    (
                        r"\frac{s_1^2+\dots+s_k^2}{k}\approx|x|^2",
                        "Average k shadows. The typical error of the length is at most about 1/√(2k).",
                    ),
                    (
                        r"n\text{ appears nowhere.}",
                        "The needed k depends only on the allowed error, and on the logarithm of the number of points.",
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
    The last remark is the [Johnson–Lindenstrauss lemma](https://doi.org/10.1002/rsa.10073). [Vector databases](https://arxiv.org/abs/2405.12497) use random turns in the same spirit to store a vector with one bit per number.

    ## 6. When it fails

    Section 1 assumed that answers have average 0, are independent, and matter equally. Real data breaks this. **Drag the bars, then add a shared opinion.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("real")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: count the real dimensions**"),
            proof(
                [
                    (
                        r"E[x_i^2]=E[y_i^2]=\lambda_i",
                        "Now question i has its own spread λᵢ. The average is still 0.",
                    ),
                    (
                        r"E[(x\cdot y)^2]=\sum_i\lambda_i^2",
                        "As in section 1: mixed terms vanish, and each term gives λᵢ · λᵢ.",
                    ),
                    (
                        r"E[|x|^2]\,E[|y|^2]=\Big(\sum_i\lambda_i\Big)^2",
                        "The squared lengths add up the spreads.",
                    ),
                    (
                        r"\cos^2\approx\frac{\sum\lambda_i^2}{(\sum\lambda_i)^2}=\frac{1}{n_\text{real}}",
                        "The ratio of the two averages. This defines the number of real dimensions.",
                    ),
                    (
                        r"\text{all equal: }\ n_\text{real}=\frac{(n\lambda)^2}{n\lambda^2}=n",
                        "If every question counts the same, all dimensions are real. That is section 1.",
                    ),
                    (
                        r"\text{only 3 count: }\ n_\text{real}=\frac{(3\lambda)^2}{3\lambda^2}=3",
                        "The other spreads are 0, so the other questions add nothing.",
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
    This is also the good news: photos or texts have thousands of numbers but far fewer real dimensions, so near and far still mean something for them.

    | Where | What the right angle does |
    | --- | --- |
    | Attention in transformers | Raw dot products grow like √n, so they are divided by √n |
    | Word and image vectors | A cosine of 0.3 can be a strong match with 1,000 real dimensions |
    | Starting a neural network | Random weight vectors start out nearly at right angles to each other |
    | Radio (CDMA) | Many phones share one channel with nearly orthogonal codes |
    | Statistics | With few people and many questions, some match by pure luck |

    ## 7. The general theory: nearly everything is nearly constant

    Angles, distances, memory noise, shadows: why does one and the same thing happen to all of them? Because of one theory, **concentration of measure**:

    > A quantity that depends on many independent inputs, but not much on any single one, is almost constant.

    **Try the five quantities with more and more inputs.** Two of them break the rule.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("steady")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the promise (McDiarmid's inequality)**"),
            proof(
                [
                    (
                        r"|f(\dots,x_i,\dots)-f(\dots,x_i',\dots)|\le c_i",
                        "Assume: the inputs are independent, and changing input i alone moves f by at most cᵢ.",
                    ),
                    (
                        r"f-E[f]=D_1+D_2+\dots+D_n",
                        "Reveal the inputs one at a time. Dᵢ is how much input i changes our best guess of f.",
                    ),
                    (
                        r"D_i:\ \text{average }0,\ \text{range}\le c_i",
                        "A best guess moves by 0 on average. Whatever came before, input i can move it only within a width cᵢ.",
                    ),
                    (
                        r"E[e^{\lambda D_i}]\le e^{\lambda^2c_i^2/8}",
                        "Section 2's trick for any such number (Hoeffding's lemma): in a width c, the variance is at most c²/4.",
                    ),
                    (
                        r"E[e^{\lambda(f-E[f])}]\le e^{\lambda^2S/8},\ \ S=\sum_i c_i^2",
                        "Step 4 holds whatever was revealed before, so the bounds multiply.",
                    ),
                    (
                        r"P(f-E[f]\ge t)\le e^{\lambda^2S/8-\lambda t}",
                        "As in section 2: rare events can't add more than the average.",
                    ),
                    (
                        r"=e^{-2t^2/S}\quad\text{for }\lambda=4t/S",
                        "The best λ. For both directions together, double it.",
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
    If each of $n$ inputs matters by about $1/n$, then $S \approx 1/n$, and the spread is at most about $1/\sqrt n$. The theory says *that* a quantity is steady, not *where*: you still have to find the average.

    ### The shape behind it

    Section 2 showed that a sphere is all equator. The general version: **take any half of the sphere, and let it grow a little.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("grow")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: every smooth quantity on a sphere is nearly constant**"),
            proof(
                [
                    (
                        r"|f(u)-f(v)|\le L\cdot\text{angle}(u,v)",
                        "Assume: f is smooth. Moving by a small angle changes it by at most L times that angle.",
                    ),
                    (
                        r"A=\{u: f(u)\le M\}",
                        "M is the median of f, so A is at least half of the sphere. Its shape can be anything.",
                    ),
                    (
                        r"\text{grow }A\text{ by }\epsilon:\ f\le M+L\epsilon\text{ there}",
                        "Every point reached is at most ε away from a point of A.",
                    ),
                    (
                        r"\text{not reached}\le\tfrac12e^{-(n-2)\epsilon^2/2}",
                        "Lévy's theorem: of all halves, the round one grows slowest. For it, this is section 2's bell.",
                    ),
                    (
                        r"P(f>M+L\epsilon)\le\tfrac12e^{-(n-2)\epsilon^2/2}",
                        "Points above M + Lε were not reached. The other side works alike.",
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
    So the earlier sections are single cases of one fact:

    | Section | The quantity | Why one input hardly matters |
    | --- | --- | --- |
    | 1, 2 | cosine with your vector | one answer moves it by 2/n |
    | 4 | distance to a stranger | moving a point by 1 changes it by at most 1, and it is about √(2n) |
    | 5 | reading from the memory | one coin of one stored word moves it by 2/n |
    | 5 | length of a random shadow | turning the directions a little changes it a little |
    | 6 | (fails) | few inputs carry everything, or the inputs agree with each other |

    Lévy found the sphere's version, and Milman and Talagrand turned it into a [general tool](https://doi.org/10.1214/aop/1042644705). It is why averages, networks, physics and algorithms with millions of random parts behave so predictably.

    ## Finale: find a real friend

    One person at the party really thinks like you: their cosine with you is about 0.20. All others are strangers. **Goal: with 100,000 strangers and a likeness of 0.20, let the friend win at least 95 of 100 parties with as few questions as possible.** Then ask each question 5 times and see what that is worth.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("friend")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Luck's limit** is section 3 read backwards: among $N$ strangers, the best cosine is rarely above $\sqrt{2 \ln N / n}$. A larger crowd moves it only a little, and more real dimensions push it towards 0.
    """)
    return


@app.cell(hide_code=True)
def _():
    def _cut(start, stop):
        return mo.md(
            "```python\n" + HIGHDIM[HIGHDIM.index(start) : HIGHDIM.index(stop)].strip() + "\n```"
        )

    mo.vstack(
        [
            mo.md("### Use it yourself"),
            mo.ui.tabs(
                {
                    "Random directions": _cut("def random_directions(", "def store("),
                    "Memory": _cut("def store(", "def shrink("),
                    "Shrink data": _cut("def shrink(", "def real_dimensions("),
                    "Real dimensions": _cut("def real_dimensions(", "def luck_limit("),
                    "Luck's limit": _cut("def luck_limit(", "def steady_band("),
                    "Steady band": _cut("def steady_band(", "if __name__"),
                    "Try it": mo.md(
                        "```python\n" + HIGHDIM[HIGHDIM.index("if __name__") :].strip() + "\n```"
                    ),
                }
            ),
            mo.download(
                HIGHDIM.encode(),
                filename="highdim.py",
                label="Download highdim.py",
                mimetype="text/x-python",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Your turn: real or luck?

    You searched many strangers and kept the best cosine. A fixed limit of 0.5 is wrong in both directions. **Repair the rule.** `n` is the number of questions.
    """)
    return


@app.cell(hide_code=True)
def _():
    attempt = mo.ui.code_editor(
        value=dedent("""
        def is_real(cosine, n, strangers):
            limit = 0.5
            return cosine > limit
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
                "The cosine shrinks although the dot product grows",
                "Whatever pole you choose, the surface is at its equator",
                "Far more than n directions fit",
                "The nearest stranger is as far as the farthest",
                "One list of numbers remembers many words",
                "2,000 numbers shrink to 100, and distances survive",
                "1,000 numbers per photo, but angles far from 90°",
                "Everybody seems to agree with everybody",
                "Two random words always share about the same part",
                "“Odd or even number of heads” never settles",
            ],
            right=[
                "few dimensions are real",
                "a clash has the chance e^(−nε²/2)",
                "every single input can turn the result around",
                "the average was not subtracted",
                "the lengths grow like n, the sum like √n",
                "strangers add only a little noise",
                "Pythagoras with a right angle every time",
                "mixed terms of a random shadow average to 0",
                "a power of sin θ crushes everything else",
                "no single letter matters much",
            ],
            correct_matches={0: 4, 1: 8, 2: 1, 3: 6, 4: 5, 5: 7, 6: 0, 7: 3, 8: 9, 9: 2},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>All people and points are simulated in your browser. Steps marked ≈ hold better and better as n grows; the other steps are exact under the stated assumptions. Sources: [Cai, Fan and Jiang on random angles](https://arxiv.org/abs/1306.0256), [Welch's bound](https://doi.org/10.1109/TIT.1974.1055219), [Johnson and Lindenstrauss](https://doi.org/10.1090/conm/026/737400), [Dasgupta and Gupta's short proof](https://doi.org/10.1002/rsa.10073), [Achlioptas on coin-flip shadows](https://doi.org/10.1016/S0022-0000(03)00025-4), [Beyer and others on nearest neighbours](https://doi.org/10.1007/3-540-49257-7_15), [Kanerva on computing with random vectors](https://doi.org/10.1007/s12559-009-9009-8), [Toy Models of Superposition](https://arxiv.org/abs/2209.10652), [Superposition and scaling](https://arxiv.org/abs/2505.10465). [McDiarmid's inequality](https://doi.org/10.1017/CBO9781107359949.008), [Hoeffding](https://doi.org/10.1080/01621459.1963.10500830), [Talagrand's overview](https://doi.org/10.1214/aop/1042644705), and the textbooks by [Ledoux](https://doi.org/10.1090/surv/089) and [Vershynin](https://doi.org/10.1017/9781108231596). Used without proof: Lévy's theorem that the round half grows slowest. Not covered: the best possible packings of directions, and sharper versions of the theory.</small>
    """)
    return


if __name__ == "__main__":
    app.run()
