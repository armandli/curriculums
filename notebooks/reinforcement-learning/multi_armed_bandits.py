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
# title = "Multi-armed bandits: how to choose while you are still learning"
# summary = "Where should you eat when you don't know the stalls? Play it by hand, watch greedy visitors get stuck, then meet the methods that lose the least: optimism (UCB, KL-UCB), belief (Thompson sampling), fair estimates against a trickster (Exp3, Tsallis-INF), a choice for every guest (LinUCB, SquareCB) and the quickest sure verdict (top two). With a proof of why each one works, and a finale that matches method and problem."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Multi-armed bandits")

with app.setup:
    import math
    import random
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour: blue = measured average or guess, purple = doubt and belief, green = good or truly best,
    # red = bad meal or loss, orange = chosen now.

    BANDITS = '''"""Bandit methods in plain Python: choose, see the reward, learn. Rewards lie between 0 and 1."""

import math
import random


class UCB:
    """Trust the highest value that is still believable."""

    def __init__(self, arms):
        self.pulls, self.total = [0] * arms, [0.0] * arms

    def limit(self, arm, t):
        n = self.pulls[arm]
        return self.total[arm] / n + math.sqrt(2 * math.log(t) / n)

    def choose(self):
        if 0 in self.pulls:
            return self.pulls.index(0)  # try everything once
        t = sum(self.pulls) + 1
        return max(range(len(self.pulls)), key=lambda arm: self.limit(arm, t))

    def learn(self, arm, reward):
        self.pulls[arm] += 1
        self.total[arm] += reward


def kl(p, q):
    """How surprising rate p is if the truth is q (per pull)."""
    parts = [(p, q), (1 - p, 1 - q)]
    return sum(a * math.log(a / b) if b > 0 else math.inf for a, b in parts if a > 0)


class KLUCB(UCB):
    """The same idea with the exact limit for yes/no rewards."""

    def limit(self, arm, t):
        mean, low, high = self.total[arm] / self.pulls[arm], 0.0, 1.0
        low = mean
        for _ in range(30):
            middle = (low + high) / 2
            if self.pulls[arm] * kl(mean, middle) <= math.log(t):
                low = middle
            else:
                high = middle
        return low


class Thompson:
    """Draw one believable rate per arm, take the best draw. keep < 1 forgets old rewards."""

    def __init__(self, arms, keep=1.0):
        self.good, self.bad, self.keep = [0.0] * arms, [0.0] * arms, keep

    def choose(self):
        draws = [random.betavariate(1 + g, 1 + b) for g, b in zip(self.good, self.bad)]
        return draws.index(max(draws))

    def learn(self, arm, reward):
        self.good = [self.keep * g for g in self.good]
        self.bad = [self.keep * b for b in self.bad]
        self.good[arm] += reward
        self.bad[arm] += 1 - reward


class TsallisINF:
    """Safe in a steady world and against a trickster."""

    def __init__(self, arms):
        self.loss, self.t = [0.0] * arms, 0

    def chances(self, rate):
        # chance = 4 / (rate * (loss - x))^2; find the x that makes them add up to 1
        x = min(self.loss) - 2 / rate
        for _ in range(50):
            p = [4 / (rate * (v - x)) ** 2 for v in self.loss]
            if abs(sum(p) - 1) < 1e-10:
                break
            x += (1 - sum(p)) / (rate * sum(v**1.5 for v in p))
        return [v / sum(p) for v in p]

    def choose(self):
        self.t += 1
        self.rate = 4 / math.sqrt(self.t)
        self.p = self.chances(self.rate)
        return random.choices(range(len(self.p)), self.p)[0]

    def learn(self, arm, reward):
        for i, p in enumerate(self.p):
            base = 0.5 if p >= self.rate**2 else 0.0
            self.loss[i] += base + ((1 - reward - base) / p if i == arm else 0.0)


class LinUCB:
    """One line per arm: reward = weights * features, plus a bonus for unfamiliar guests."""

    def __init__(self, arms, features, width=1.0):
        # inverse[a] is the inverse of (identity + sum of x x^T) for arm a
        self.inverse = [[[float(i == j) for j in range(features)] for i in range(features)] for _ in range(arms)]
        self.seen = [[0.0] * features for _ in range(arms)]
        self.width = width

    def score(self, arm, x):
        Ax = [sum(a * b for a, b in zip(row, x)) for row in self.inverse[arm]]
        guess = sum(a * b for a, b in zip(Ax, self.seen[arm]))
        return guess + self.width * math.sqrt(sum(a * b for a, b in zip(Ax, x)))

    def choose(self, x):
        return max(range(len(self.seen)), key=lambda arm: self.score(arm, x))

    def learn(self, arm, x, reward):
        inverse = self.inverse[arm]
        Ax = [sum(a * b for a, b in zip(row, x)) for row in inverse]
        scale = 1 + sum(a * b for a, b in zip(Ax, x))
        self.inverse[arm] = [[v - Ax[i] * Ax[j] / scale for j, v in enumerate(row)] for i, row in enumerate(inverse)]
        self.seen[arm] = [s + reward * v for s, v in zip(self.seen[arm], x)]


def inverse_gap(guesses, sharpness):
    """SquareCB: turn any model's guesses into chances."""
    best = guesses.index(max(guesses))
    p = [1 / (len(guesses) + sharpness * (guesses[best] - g)) for g in guesses]
    p[best] = 0.0
    p[best] = 1 - sum(p)
    return p


def find_best(pull, arms, delta=0.05):
    """Top two: test the leader against its closest rival until the evidence is strong enough."""
    n, s = [1] * arms, [pull(arm) for arm in range(arms)]
    if arms == 1:
        return 0, 1

    def evidence(i, j):
        a, b, both = s[i] / n[i], s[j] / n[j], (s[i] + s[j]) / (n[i] + n[j])
        return 0.0 if a <= b else n[i] * kl(a, both) + n[j] * kl(b, both)

    while True:
        best = max(range(arms), key=lambda i: s[i] / n[i])
        rivals = {j: evidence(best, j) for j in range(arms) if j != best}
        if min(rivals.values()) > math.log((1 + math.log(sum(n))) / delta):
            return best, sum(n)
        rival = min(rivals, key=lambda j: rivals[j] + math.log(n[j]))
        arm = best if random.random() < 0.5 else rival
        n[arm] += 1
        s[arm] += pull(arm)


if __name__ == "__main__":
    random.seed(1)
    rates = [0.55, 0.65, 0.40, 0.50]
    for method in (UCB(4), KLUCB(4), Thompson(4), TsallisINF(4)):
        lost = 0.0
        for _ in range(2000):
            arm = method.choose()
            method.learn(arm, int(random.random() < rates[arm]))
            lost += max(rates) - rates[arm]
        print(f"{type(method).__name__:<11} lost {lost:5.1f} good meals in 2000")
    print("best stall, lunches needed:", find_best(lambda arm: int(random.random() < rates[arm]), 4))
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

    const JOBS = {"still":{"Thompson":31,"UCB":99,"forgetful Thompson":122,"Tsallis-INF":45,"LinUCB":32,"top two":129},"change":{"Thompson":412,"UCB":124,"forgetful Thompson":156,"Tsallis-INF":431,"LinUCB":365,"top two":481},"trick":{"Thompson":116,"UCB":226,"forgetful Thompson":233,"Tsallis-INF":55,"LinUCB":219,"top two":307},"guests":{"Thompson":409,"UCB":420,"forgetful Thompson":429,"Tsallis-INF":412,"LinUCB":23,"top two":410},"sure":{"Thompson":12862,"Thompson wrong":0,"UCB":570,"UCB wrong":0,"forgetful Thompson":723,"forgetful Thompson wrong":0,"Tsallis-INF":3149,"Tsallis-INF wrong":0,"LinUCB":20000,"LinUCB wrong":0,"top two":400,"top two wrong":0}};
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
    // ---- bandits. A method is { pick(t), learn(arm, good) }; `dice` gives numbers in [0, 1)
    const luck = seed => () => { seed = seed + 0x6D2B79F5 | 0; let z = Math.imul(seed ^ seed >>> 15, 1 | seed); z = z + Math.imul(z ^ z >>> 7, 61 | z) ^ z; return ((z ^ z >>> 14) >>> 0) / 4294967296; };
    const normal = d => Math.sqrt(-2 * Math.log(1 - d())) * Math.cos(2 * Math.PI * d());
    const gammaDraw = (k, d) => { if (k < 1) return gammaDraw(k + 1, d) * Math.pow(1 - d(), 1 / k); const a = k - 1 / 3, c = 1 / Math.sqrt(9 * a); for (;;) { const x = normal(d), v = (1 + c * x) ** 3; if (v > 0 && Math.log(1 - d()) < .5 * x * x + a - a * v + a * Math.log(v)) return a * v; } };
    const betaDraw = (a, b, d) => { const x = gammaDraw(a, d); return x / (x + gammaDraw(b, d)); };
    const top = (v, d) => { let m = -Infinity, c = []; v.forEach((x, i) => { if (x > m + 1e-12) { m = x; c = [i]; } else if (x > m - 1e-12) c.push(i); }); return c[c.length > 1 ? Math.floor(d() * c.length) : 0]; };
    const from = (w, d) => { let u = d() * sum(w); for (let i = 0; i < w.length; i++) if ((u -= w[i]) < 0) return i; return w.length - 1; };
    const kl = (p, q) => { const f = (a, b) => a <= 0 ? 0 : b <= 0 ? Infinity : a * Math.log(a / b); return f(p, q) + f(1 - p, 1 - q); };
    const klTop = (p, room) => { let a = p, b = Math.min(1, p + Math.sqrt(room / 2)); for (let i = 0; i < 14; i++) { const m = (a + b) / 2; kl(p, m) <= room ? a = m : b = m; } return a; };
    const tally = (K, next, keep = 1) => { const n = Array(K).fill(0), s = Array(K).fill(0); let all = 0; return { n, s, pick: t => next(n, s, t, all), learn: (i, r) => { if (keep < 1) { for (let j = 0; j < K; j++) { n[j] *= keep; s[j] *= keep; } all *= keep; } n[i]++; s[i] += r; all++; } }; };
    const fresh = n => n.findIndex(v => v < 1e-9);
    const tops = { ucb: (n, s, t, c = .5) => n.map((v, i) => s[i] / v + Math.sqrt(c * Math.log(t) / v)), kl: (n, s, t) => n.map((v, i) => klTop(s[i] / v, Math.log(t) / v)) };
    // Weights of Tsallis-INF: w = 4 / (rate (L - x))^2 with x chosen so that they add up to 1 (Newton's method from the right, where it can't overshoot)
    const halfWeights = (L, rate) => { const K = L.length, low = Math.min(...L), w = Array(K); let x = low - 2 / rate; for (let k = 0; k < 40; k++) { let a = 0, b = 0; for (let i = 0; i < K; i++) { const g = rate * (L[i] - x); w[i] = 4 / (g * g); a += w[i]; b += w[i] / g; } if (Math.abs(a - 1) < 1e-9) break; x += (1 - a) / (2 * rate * b); } const z = sum(w); return w.map(v => v / z); };
    const methods = {
      "greedy": (K, d) => tally(K, (n, s) => { const f = fresh(n); return f >= 0 ? f : top(n.map((v, i) => s[i] / v), d); }),
      "sometimes random": (K, d, o = {}) => tally(K, (n, s) => { const f = fresh(n); return f >= 0 ? f : d() < (o.eps ?? .1) ? Math.floor(d() * K) : top(n.map((v, i) => s[i] / v), d); }),
      "UCB": (K, d, o = {}) => tally(K, (n, s, t) => { const f = fresh(n); return f >= 0 ? f : top(tops.ucb(n, s, t, o.c ?? 2), d); }),
      "KL-UCB": (K, d) => tally(K, (n, s, t) => { const f = fresh(n); return f >= 0 ? f : top(tops.kl(n, s, t), d); }),
      "Thompson": (K, d) => tally(K, (n, s) => top(n.map((v, i) => betaDraw(s[i] + 1, v - s[i] + 1, d)), d)),
      "forgetful Thompson": (K, d, o = {}) => tally(K, (n, s) => top(n.map((v, i) => betaDraw(s[i] + 1, v - s[i] + 1, d)), d), o.keep ?? .98),
      "Exp3": (K, d) => { const L = Array(K).fill(0); let p; return { pick: t => { const e = Math.sqrt(Math.log(K) / (t * K)), m = Math.min(...L), w = L.map(l => Math.exp(-e * (l - m))), z = sum(w); p = w.map(v => v / z); return from(p, d); }, learn: (i, r) => { L[i] += (1 - r) / p[i]; } }; },
      "Tsallis-INF": (K, d) => { const L = Array(K).fill(0); let p, rate; return { get p() { return p; }, pick: t => { rate = 4 / Math.sqrt(t); p = halfWeights(L, rate); return from(p, d); }, learn: (i, r) => { for (let j = 0; j < K; j++) { const B = p[j] >= rate * rate ? .5 : 0; L[j] += B + (j === i ? (1 - r - B) / p[j] : 0); } } }; },
    };
    // Average regret of a method. rate(t, i) is the chance of a good meal at stall i on day t (from 1)
    const regret = (name, K, rate, T, runs, seed = 1, o = {}, points = 60) => {
      const out = Array(points + 1).fill(0), best = Array.from({ length: T + 1 }, (_, t) => t ? Math.max(...Array.from({ length: K }, (_, i) => rate(t, i))) : 0); let stuck = 0;
      for (let r = 0; r < runs; r++) { const d = luck(seed * 7919 + r * 104729), m = methods[name](K, d, o); let lost = 0, k = 1, late = 0;
        for (let t = 1; t <= T; t++) { const i = m.pick(t), p = rate(t, i); m.learn(i, d() < p ? 1 : 0); lost += best[t] - p; if (t > T / 2 && p === best[t]) late++; while (k <= points && t >= k * T / points) out[k++] += lost; } if (!late) stuck++; }
      return { curve: out.map((v, k) => [k * T / points, v / runs]), stuck: stuck / runs };
    };
    const floorPrice = P => { const b = Math.max(...P); return sum(P.map(p => p < b ? (b - p) / kl(p, b) : 0)); };
    // ---- find the best stall: top two. Evidence that i beats j, in nats
    const proof2 = (ni, si, nj, sj) => { const a = si / ni, b = sj / nj, m = (si + sj) / (ni + nj); return a <= b ? 0 : ni * kl(a, m) + nj * kl(b, m); };
    const verdict = (P, delta, how, d, cap = 20000) => { const K = P.length, n = Array(K).fill(0), s = Array(K).fill(0), go = i => { n[i]++; s[i] += d() < P[i] ? 1 : 0; }, log = []; for (let i = 0; i < K; i++) go(i);
      for (let t = K; ; t++) { const mu = n.map((v, i) => s[i] / v), b = top(mu, d), W = n.map((v, j) => j === b ? Infinity : proof2(n[b], s[b], v, s[j])), z = Math.min(...W), need = Math.log((1 + Math.log(t)) / delta); log.push([t, z, need]); if (z > need || t >= cap) return { n, s, best: b, t, log };
        if (how === "equal turns") go(t % K); else if (d() < .5) go(b); else { const c = W.map((w, j) => j === b ? Infinity : w + Math.log(n[j])); go(top(c.map(v => -v), d)); } } };
    // ---- guests. x in [-1, 1] says how much a guest loves spice; a stall's chance is base + slope x
    const LINES = [[.5, 0], [.5, .4], [.5, -.4], [.4, .1]], chance = (i, x) => LINES[i][0] + LINES[i][1] * x;
    // For one stall: A = ridge + sum of f f', b = sum of reward * f, with f = (1, x)
    const table = () => ({ a: 1, c: 0, e: 1, u: 0, v: 0, n: 0 }), note = (m, x, r) => { m.a++; m.c += x; m.e += x * x; m.u += r; m.v += r * x; m.n++; };
    const fit = m => { const D = m.a * m.e - m.c * m.c; return [(m.e * m.u - m.c * m.v) / D, (m.a * m.v - m.c * m.u) / D, D]; };
    const doubt = (m, x) => Math.sqrt(Math.max(0, (m.e - 2 * m.c * x + m.a * x * x) / (m.a * m.e - m.c * m.c)));
    const guess = (m, x) => { const [p, q] = fit(m); return p + q * x; };
    const inverse = (g, gamma) => { const K = g.length, b = g.indexOf(Math.max(...g)), p = g.map(v => 1 / (K + gamma * (g[b] - v))); p[b] = 0; p[b] = 1 - sum(p); return p; };
    const hosts = {
      "one ranking for all": (K, d) => { const m = methods["Thompson"](K, d); return { pick: (x, t) => m.pick(t), learn: (i, x, r) => m.learn(i, r) }; },
      "greedy lines": (K, d) => { const M = Array.from({ length: K }, table); return { M, pick: x => top(M.map(m => guess(m, x)), d), learn: (i, x, r) => note(M[i], x, r) }; },
      "LinUCB": (K, d, o = {}) => { const M = Array.from({ length: K }, table); return { M, pick: x => top(M.map(m => guess(m, x) + (o.width ?? 1) * doubt(m, x)), d), learn: (i, x, r) => note(M[i], x, r) }; },
      "linear Thompson": (K, d) => { const M = Array.from({ length: K }, table); return { M, pick: x => top(M.map(m => guess(m, x) + .5 * doubt(m, x) * normal(d)), d), learn: (i, x, r) => note(M[i], x, r) }; },
      "SquareCB": (K, d, o = {}) => { const M = Array.from({ length: K }, table); return { M, pick: (x, t) => from(inverse(M.map(m => guess(m, x)), (o.sharp ?? 4) * Math.sqrt(K * t)), d), learn: (i, x, r) => note(M[i], x, r) }; },
    };
    const guestRegret = (name, T, runs, seed = 1, o = {}, points = 60) => { const K = LINES.length, out = Array(points + 1).fill(0); for (let r = 0; r < runs; r++) { const d = luck(seed * 6151 + r * 104729), m = hosts[name](K, d, o); let lost = 0, k = 1; for (let t = 1; t <= T; t++) { const x = 2 * d() - 1, i = m.pick(x, t), best = Math.max(...LINES.map((_, j) => chance(j, x))); m.learn(i, x, d() < chance(i, x) ? 1 : 0); lost += best - chance(i, x); while (k <= points && t >= k * T / points) out[k++] += lost; } } return { curve: out.map((v, k) => [k * T / points, v / runs]) }; };
    const STALLS = ["Noodles", "Curry", "Soup", "Salad"], STEADY = [.55, .65, .4, .5], M = { mean: C.ask, maybe: C.luck, best: C.good, lost: C.bad, now: C.van, grey: C.grey };
    const grid = (svg, a, b, Y, list, say = String) => list.forEach(v => svg.append(make("line", { x1: a, x2: b, y1: Y(v), y2: Y(v), class: "grid" }), words(a - 7, Y(v) + 4, say(v), end)));
    const trap = T => { const a = new Uint8Array(T + 1); let k = 0, e = 0, len = 1; for (let t = 1; t <= T; t++) { if (t > e) { k ^= 1; len *= 1.6; e += Math.ceil(len); } a[t] = k; } return a; }, TRAP = trap(4000);
    const WORLDS = { still: [2000, (t, i) => STEADY[i]], change: [2000, (t, i) => [.8, .5, .4, .3][(i + Math.floor((t - 1) / 500)) % 4]], trick: [4000, (t, i) => i === 0 ? (TRAP[t] ? 1 : .15) : TRAP[t] ? .85 : 0] };
    // Add runs in small portions so that the page stays responsive
    const gather = (jobs, rounds, show) => { let live = true, k = 0; const go = () => { if (!live) return; if (k < jobs.length * rounds) { jobs[k % jobs.length](1 + Math.floor(k / jobs.length)); k++; if (k % jobs.length === 0) show(k / jobs.length); setTimeout(go, 0); } }; setTimeout(go, 0); return () => { live = false; }; };
    // 1. Forty lunches by hand
    views.play = ({ el }) => {
      let P, n, s, log, seed = 12, d; const T = 40, svgH = 236, [svg, say] = board(el, svgH, box(button("new stalls", () => { seed++; start(); }), button("let greedy finish", () => finish("greedy")), button("let Thompson finish", () => finish("Thompson"))));
      const start = () => { d = luck(seed * 31); P = [.35, .5, .6, .75]; for (let i = 3; i > 0; i--) { const j = Math.floor(d() * (i + 1)); [P[i], P[j]] = [P[j], P[i]]; } n = [0, 0, 0, 0]; s = [0, 0, 0, 0]; log = [[], [], [], []]; draw(); };
      const eat = i => { if (sum(n) >= T) return; const r = d() < P[i] ? 1 : 0; n[i]++; s[i] += r; log[i].push(r); draw(); };
      const finish = name => { const m = methods[name](4, d); log.forEach((l, i) => l.forEach(r => m.learn(i, r))); while (sum(n) < T) { const i = m.pick(sum(n) + 1), r = d() < P[i] ? 1 : 0; m.learn(i, r); n[i]++; s[i] += r; log[i].push(r); } draw(); };
      function draw() {
        const t = sum(n), over = t >= T, b = Math.max(...P); svg.replaceChildren(words(6, 14, over ? "40 lunches eaten" : `lunch ${t + 1} of ${T}: click a stall`, big), words(690, 14, `${sum(s)} good meals`, { ...big, ...end }));
        STALLS.forEach((name, i) => { const x = 6 + i * 174, g = make("g", {}); g.append(rect(x, 28, 164, 176, "none", { class: "face", rx: 8, ...(over && P[i] === b ? { style: `stroke:${M.best};stroke-width:3` } : {}) }), words(x + 82, 50, name, { ...mid, ...big }), words(x + 82, 68, n[i] ? `${s[i]} of ${n[i]} good: ${pct(s[i] / n[i])}` : "never tried", mid)); log[i].forEach((r, k) => g.append(bead(x + 17 + k % 10 * 14.5, 88 + Math.floor(k / 10) * 15, r ? M.best : M.lost, 5))); if (over) g.append(words(x + 82, 168, `truth: ${pct(P[i])}`, { ...mid, ...big }), words(x + 82, 188, P[i] === b ? "the best one" : `${Math.round(100 * (b - P[i]))} points worse`, mid)); else { g.setAttribute("aria-label", `eat at ${name}`); press(g, () => eat(i)); } svg.append(g); });
        const lost = sum(n.map((v, i) => v * (b - P[i]))); svg.append(words(6, 226, over ? `regret: ${n.map((v, i) => P[i] === b ? "" : `${v} × ${(b - P[i]).toFixed(2)}`).filter(Boolean).join(" + ")} = ${lost.toFixed(1)} good meals lost` : "green: good meal, red: bad meal", over ? big : {}));
        say.textContent = over ? lost < 2.5 ? "Hardly anything lost. Was it skill or luck? Try new stalls and see whether you can repeat it." : "That is what not knowing cost you. Nobody can avoid all of it, because every test of a worse stall costs a little." : t < 4 ? "Each stall serves a good meal with a fixed, hidden chance. Eat as many good meals as you can in 40 lunches." : "Stay with the best so far, or test the others once more?";
      }
      start();
    };
    // 1b. A hundred greedy visitors
    views.lock = ({ el }) => {
      const E = [0, .02, .05, .1, .15, .2, .3, .5, .75, 1], T = 300; let eps = 0; const [k1, s1] = steps(E, "random lunches", () => eps, v => { eps = v; draw(); }, pct), [svg, say] = board(el, 232, box(k1)), P = STEADY;
      const memo = {}, one = e => memo[e] ??= Array.from({ length: 400 }, (_, r) => { const d = luck(r * 7717 + 3), m = methods["sometimes random"](4, d, { eps: e }); let lost = 0, c = [0, 0, 0, 0]; for (let t = 1; t <= T; t++) { const i = m.pick(t); m.learn(i, d() < P[i] ? 1 : 0); lost += .65 - P[i]; if (t > 200) c[i]++; } return [lost, c[1] > 50]; });
      function draw() {
        s1(); const R = one(eps), ok = R.slice(0, 100).filter(r => r[1]).length, avg = mean(R.map(r => r[0])), all = E.map(e => mean(one(e).map(r => r[0]))), X = i => 400 + 270 * i / 9, Y = v => 196 - 150 * v / 42; svg.replaceChildren(words(6, 14, `${ok} of 100 visitors settle on the best stall`, big), words(370, 14, "good meals lost in 300 lunches", big));
        R.slice(0, 100).forEach((r, k) => svg.append(rect(8 + k % 20 * 16, 30 + Math.floor(k / 20) * 32, 13, 27, r[1] ? M.best : M.lost, { rx: 3, "fill-opacity": .75 }))); svg.append(words(8, 210, "one box per visitor; green: ends at the best stall"));
        grid(svg, 395, 676, Y, [0, 20, 40]); svg.append(line(all.map((v, i) => [X(i), Y(v)]), M.lost, 2.5), bead(X(E.indexOf(eps)), Y(avg), M.now, 7), words(clamp(X(E.indexOf(eps)), 420, 650), Y(avg) - 14, avg.toFixed(1), { ...mid, ...big })); E.forEach((e, i) => { if (i % 3 === 0) svg.append(words(X(i), 214, pct(e), mid)); }); svg.append(words(535, 229, "random lunches", mid));
        say.textContent = eps === 0 ? "Greedy always returns to the best average so far. After a few unlucky meals, many visitors leave the best stall for good." : eps < .12 ? "A few random lunches rescue most visitors: every stall gets another chance." : eps < .6 ? "Now almost everybody knows the best stall, but too many lunches are wasted on known bad ones." : "Mostly random: you know which stall is best and hardly use it.";
      }
      draw();
    };
    // 2. Optimism, step by step
    views.ucb = ({ el }) => {
      let kind = "simple", n, s, t, d, last; const [b1, s1] = pick(["simple", "exact (KL)"], v => { kind = v; start(); }); b1.prepend(h("span", "", "bonus:")); const go = k => () => { for (let i = 0; i < k; i++) eat(); draw(); }, [svg, say] = board(el, 268, b1, box(button("next lunch", go(1)), button("10 more", go(10)), button("100 more", go(100)), button("1,000 more", go(1000)), button("start again", () => start())));
      const limits = () => kind === "simple" ? tops.ucb(n, s, t + 1, 2) : tops.kl(n, s, t + 1), choose = () => top(limits(), () => 0);
      const start = () => { d = luck(5); n = [1, 1, 1, 1]; s = STEADY.map((p, i) => [1, 0, 1, 0][i]); t = 4; last = null; draw(); }, eat = () => { const i = choose(), r = d() < STEADY[i] ? 1 : 0; n[i]++; s[i] += r; t++; last = [i, r]; };
      function draw() {
        s1(kind); const U = limits(), i0 = choose(), hi = Math.max(1, ...U) * 1.04, Y = v => 206 - 176 * v / hi; svg.replaceChildren(words(6, 14, `after ${t.toLocaleString("en")} lunches`, big)); grid(svg, 40, 690, Y, hi > 1.5 ? [0, 1, 2] : [0, .5, 1]);
        STALLS.forEach((name, i) => { const x = 120 + i * 150, m = s[i] / n[i], c = i === i0; svg.append(rect(x - 30, Y(U[i]), 60, Y(m) - Y(U[i]), M.maybe, { "fill-opacity": c ? .55 : .25 }), rect(x - 30, Y(m) - 2, 60, 4, M.mean), make("line", { x1: x - 38, x2: x + 38, y1: Y(STEADY[i]), y2: Y(STEADY[i]), stroke: M.best, "stroke-width": 2, "stroke-dasharray": "3 4" }), words(x, 226, name, { ...mid, ...(c ? big : {}) }), words(x, 243, many(n[i], "visit"), mid), words(x + 36, clamp(Y(U[i]) + 4, 24, 200), U[i].toFixed(2), c ? big : {})); if (c) svg.append(rect(x - 46, 250, 92, 5, M.now, { rx: 2 }), words(x, 267, "next", mid)); });
        say.textContent = (last && t < 200 ? `${STALLS[last[0]]} served a ${last[1] ? "good" : "bad"} meal. ` : "") + `Next: ${STALLS[i0]}, whose purple bar reaches highest. ` + (t < 30 ? "A visit shrinks its bar; the others grow very slowly." : n[1] > .8 * t ? "The best stall gets nearly all visits; the others are checked ever more rarely." : "Blue: average so far. Dashed green: the hidden truth.");
      }
      start();
    };
    // 2b. Simple against exact limit
    views.exact = ({ el }) => {
      let p = .8, n = 20; const t = 1000, room = Math.log(t), [k1, s1] = knob("average so far", 0, 1, .05, () => p, v => { p = v; draw(); }, v => v.toFixed(2)), [k2, s2] = steps([5, 10, 20, 50, 100, 300, 1000], "visits", () => n, v => { n = v; draw(); }), [svg, say] = board(el, 240, box(k1, k2));
      function draw() {
        s1(); s2(); const X = q => 50 + 600 * q / 1.5, Y = v => 200 - 165 * Math.min(1, v / 12); svg.replaceChildren(words(6, 14, "surprise if the truth were q", big)); grid(svg, 50, 650, Y, [0, 6, 12]); svg.append(rect(X(1), 35, X(1.5) - X(1), 165, M.grey, { "fill-opacity": .13 }), words(X(1.25), 52, "impossible", mid)); ticks(svg, X, 216, [0, .5, 1, 1.5]); svg.append(words(X(.5), 233, "q: the possible true chance", mid));
        const cut = (f, hi) => { const a = []; for (let i = 0; i <= 400; i++) { const q = p + (hi - p) * i / 400, v = n * f(q); if (v > 12) break; a.push([X(q), Y(v)]); } return a; }; svg.append(line(cut(q => 2 * (q - p) ** 2, 1.5), M.mean, 3), line(cut(q => kl(p, q), .99999), M.maybe, 3.5), make("line", { x1: 50, x2: 650, y1: Y(room), y2: Y(room), stroke: M.now, "stroke-width": 2, "stroke-dasharray": "6 4" }), words(56, Y(room) - 6, "allowed on day 1,000"));
        const a = p + Math.sqrt(room / 2 / n), b = klTop(p, room / n); [[Math.min(a, 1.5), M.mean], [b, M.maybe]].forEach(([q, c]) => svg.append(bar2(X(q), Y(room), 200, c, { "stroke-dasharray": "2 3" }), bead(X(q), Y(room), c, 6))); svg.append(words(56, 32, `simple limit ${a.toFixed(2)}`, { style: `fill:${M.mean};font-weight:700` }), words(200, 32, `exact limit ${b.toFixed(2)}`, { style: `fill:${M.maybe};font-weight:700` }));
        say.textContent = a > 1 ? "The simple rule calls even a chance above 1 possible. The exact curve knows that near 0 and 1 results hardly vary, so it rises faster." : a - b < .012 ? "Here both agree: near one half, or after many visits, the simple curve is a good copy." : "The exact curve rises faster, so its limit is lower and fewer visits are wasted.";
      }
      draw();
    };
    // 3. Belief curves
    views.belief = ({ el }) => {
      let n, s, t, d, draws, last; const go = k => () => { for (let i = 0; i < k; i++) eat(); draw(); }, [svg, say] = board(el, 286, box(button("next lunch", go(1)), button("10 more", go(10)), button("100 more", go(100)), button("1,000 more", go(1000)), button("start again", () => start())));
      const start = () => { d = luck(8); n = [0, 0, 0, 0]; s = [0, 0, 0, 0]; t = 0; last = null; draws = null; draw(); }, eat = () => { draws = n.map((v, i) => betaDraw(s[i] + 1, v - s[i] + 1, d)); const i = top(draws, d), r = d() < STEADY[i] ? 1 : 0; n[i]++; s[i] += r; t++; last = [i, r]; };
      function draw() {
        const X = q => 90 + 400 * q, dd = luck(77), win = [0, 0, 0, 0]; for (let k = 0; k < 1500; k++) win[top(n.map((v, i) => betaDraw(s[i] + 1, v - s[i] + 1, dd)), dd)]++;
        svg.replaceChildren(words(90, 14, `belief about each stall after ${t.toLocaleString("en")} lunches`, big), words(590, 14, "best with chance", { ...mid }));
        STALLS.forEach((name, i) => { const y = 78 + i * 58, a = s[i], b = n[i] - s[i], f = []; let hi = -Infinity; for (let k = 0; k <= 300; k++) { const q = clamp(k / 300, .0005, .9995), v = a * Math.log(q) + b * Math.log(1 - q); f.push([q, v]); hi = Math.max(hi, v); } const H = 42 * Math.min(1, .3 + .7 * Math.min(1, n[i] / 60)), pts = f.map(([q, v]) => [X(q), y - H * Math.exp(v - hi)]); svg.append(make("polygon", { points: path([[X(0), y], ...pts, [X(1), y]]), fill: M.maybe, "fill-opacity": .3 }), line(pts, M.maybe, 2), axis(X(0), X(1), y), words(82, y - 8, name, { ...end, ...(last && last[0] === i ? big : {}) }), words(82, y + 6, many(n[i], "visit"), end), bar2(X(STEADY[i]), y - 44, y, M.best, { "stroke-dasharray": "3 4" }));
          if (draws) svg.append(bead(X(draws[i]), y, last[0] === i ? M.now : M.grey, last[0] === i ? 7 : 5)); svg.append(rect(520, y - 20, 140 * win[i] / 1500, 14, M.maybe, { "fill-opacity": .6 }), words(526 + 140 * win[i] / 1500, y - 8, win[i] / 1500 < .005 ? "under 1%" : pct(win[i] / 1500))); });
        ticks(svg, X, 268, [0, .5, 1]); svg.append(words(290, 284, "chance of a good meal", mid));
        say.textContent = !t ? "No meals yet, so every chance is equally believable and the curves are flat. Press “next lunch”." : `The dots are random draws, one from each curve. ${STALLS[last[0]]} drew highest and served a ${last[1] ? "good" : "bad"} meal. ` + (t < 40 ? "Wide curves often draw high, so they get tried." : Math.max(...win) > 1350 ? "The other curves now hardly ever win a draw: exploring has faded by itself." : "Narrower curves, fewer surprises.");
      }
      start();
    };
    // Regret curves of several methods; the chosen one is red
    const contest = (el, names, run, T, notes, high = 262) => {
      let now = names.at(-1), scale = "lunches"; const [b1, s1] = pick(names, v => { now = v; draw(); }), [b2, s2] = pick(["lunches", "doublings"], v => { scale = v; draw(); }); b2.prepend(h("span", "", "time in")); const [svg, say] = board(el, high, b1, b2), total = {}; let rounds = 0;
      function draw() {
        s1(now); s2(scale); svg.replaceChildren(words(6, 14, "good meals lost so far (regret)", big), words(690, 14, rounds ? `average of ${rounds * 5} runs` : "running…", end)); if (!rounds) return; const at = m => total[m].map(([t, v]) => [t, v / rounds]), hi = Math.max(...names.map(m => at(m).at(-1)[1])) * 1.05, step = [5, 10, 20, 50, 100, 200].find(v => hi / v <= 5) ?? 500, X = t => 50 + 430 * (scale === "lunches" ? t / T : Math.log2(Math.max(t, 30) / 30) / Math.log2(T / 30)), Y = v => high - 38 - (high - 70) * v / hi;
        grid(svg, 50, 480, Y, Array.from({ length: Math.floor(hi / step) + 1 }, (_, k) => k * step)); (scale === "lunches" ? [0, T / 2, T] : [T / 64, T / 16, T / 4, T].map(Math.round)).forEach(v => svg.append(words(X(v), high - 20, v.toLocaleString("en"), v === T ? end : mid))); svg.append(words(265, high - 4, "lunches", mid));
        const ends = names.map(m => ({ m, v: at(m).at(-1)[1] })).sort((a, b) => b.v - a.v); let y0 = 0; ends.forEach(e => { e.y = Math.max(Y(e.v) + 4, y0 + 16); y0 = e.y; }); const spill = Math.max(0, y0 - (high - 30)); for (let k = ends.length - 1, cap = high - 30; spill && k >= 0; k--) { ends[k].y = Math.min(ends[k].y, cap); cap = ends[k].y - 16; }
        [...names.filter(m => m !== now), now].forEach(m => svg.append(line(at(m).filter(([t]) => scale === "lunches" || t >= 30).map(([t, v]) => [X(t), Y(v)]), m === now ? M.lost : M.grey, m === now ? 3.5 : 1.8, m === now ? {} : { "stroke-opacity": .65 }))); ends.forEach(e => svg.append(words(490, e.y, `${e.m}: ${Math.round(e.v)}`, e.m === now ? big : {})));
        say.textContent = notes[now];
      }
      draw(); const stop = gather(names.map(m => k => { const c = run(m, k); total[m] = total[m] ? total[m].map(([t, v], i) => [t, v + c[i][1]]) : c; }), 24, r => { rounds = r; draw(); }); return stop;
    };
    views.race = ({ el }) => contest(el, ["greedy", "sometimes random", "UCB", "KL-UCB", "Thompson"], (m, k) => regret(m, 4, WORLDS.still[1], 2000, 5, k).curve, 2000, { greedy: "Measured in lunches, its line hardly bends: many visitors are stuck at a worse stall for good.", "sometimes random": "10% random lunches. Good at first, but it never stops testing, so in the end it grows in a straight line too.", UCB: "It bends, so the cost per lunch shrinks. But its simple bonus is wide, and it tests too much. Switch the time to doublings.", "KL-UCB": "The exact bonus wastes fewer visits. Measured in doublings, its late growth is nearly a straight line: each doubling costs about the same.", Thompson: "Usually the best here, and it needs no setting. Switch the time to doublings: each doubling costs about the same." });
    views.trick = ({ el }) => contest(el, ["UCB", "KL-UCB", "Thompson", "Exp3", "Tsallis-INF"], (m, k) => regret(m, 4, WORLDS.trick[1], 4000, 5, k).curve, 4000, { UCB: "Days on which every stall is good or every stall is bad fool it: an average now says more about the days than about the stall.", "KL-UCB": "Sharper limits don't help. It believes that the chances never move.", Thompson: "Its narrow belief curves are wrong here, and it doesn't notice.", Exp3: "It survives tricksters by design, but explores too much.", "Tsallis-INF": "It compares stalls fairly on any days, and it also settles down quickly. It needs no setting either." });
    views.hosts = ({ el }) => contest(el, ["one ranking for all", "greedy lines", "SquareCB", "linear Thompson", "LinUCB"], (m, k) => guestRegret(m, 2000, 5, k).curve, 2000, { "one ranking for all": "Thompson sampling without looking at the guest. Curry and soup look average, so it can never win.", "greedy lines": "It learns a line per stall, but never checks a stall that had a bad start.", SquareCB: "Chances follow the gaps between the guesses. A little costlier here, but it works with any model, such as a neural network.", "linear Thompson": "One random line from each belief; the highest at this guest wins.", LinUCB: "A bonus where a stall's line is still uncertain for this kind of guest." });
    // 4. Memory in a changing world
    views.drift = ({ el }) => {
      const K = [1, .999, .995, .99, .98, .95, .9]; let keep = 1; const [k1, s1] = steps(K, "memory", () => keep, v => { keep = v; draw(); }, v => v === 1 ? "everything" : `about ${Math.round(1 / (1 - v))} lunches`), [svg, say] = board(el, 244, box(k1)), [T, R] = WORLDS.change, memo = {};
      const film = k => memo[k] ??= (() => { const bins = Array.from({ length: 4 }, () => Array(80).fill(0)); let lost = 0, calm = 0; for (let r = 0; r < 24; r++) { const d = luck(r * 991 + 7), m = methods["forgetful Thompson"](4, d, { keep: k }), c = methods["forgetful Thompson"](4, d, { keep: k }); for (let t = 1; t <= T; t++) { const i = m.pick(t); m.learn(i, d() < R(t, i) ? 1 : 0); lost += .8 - R(t, i); bins[i][Math.floor((t - 1) / 25)] += 1 / 600; const j = c.pick(t); c.learn(j, d() < STEADY[j] ? 1 : 0); calm += .65 - STEADY[j]; } } return { bins, lost: lost / 24, calm: calm / 24 }; })();
      function draw() {
        s1(); const F = film(keep); svg.replaceChildren(words(90, 14, "where visitors eat (darker: more of them)", big)); STALLS.forEach((name, i) => { const y = 26 + i * 40; svg.append(words(82, y + 20, name, end)); F.bins[i].forEach((v, k) => svg.append(rect(90 + k * 7, y, 7, 30, M.maybe, { "fill-opacity": .04 + .9 * v }))); }); for (let k = 0; k < 4; k++) { const i = (4 - k) % 4; svg.append(rect(90 + k * 140, 24 + i * 40, 140, 34, "none", { stroke: M.best, "stroke-width": 3 })); } ticks(svg, t => 90 + .28 * t, 202, [0, 500, 1000, 1500, 2000], v => v.toLocaleString("en")); svg.append(words(370, 218, "lunches; green frame: the best stall at that time", mid), words(90, 240, `lost here: ${Math.round(F.lost)}`, { ...big, style: `fill:${M.lost}` }), words(260, 240, `lost if nothing ever changes: ${Math.round(F.calm)}`, big));
        say.textContent = keep > .9995 ? "The best stall moves every 500 lunches. Thompson sampling with a full memory trusts old meals and follows late." : keep > .984 ? "Old meals count less and less, so the belief widens again and the stalls are retested. The price is paid in a calm world." : "Too forgetful: it follows changes at once, but never knows the stalls well.";
      }
      draw();
    };
    // 4b. Fair estimates from few visits
    views.fair = ({ el }) => {
      let p = .2, kind = "divide by the chance", seed = 4; const truth = .4, N = 400, [b1, s1] = pick(["just add up", "divide by the chance"], v => { kind = v; draw(); }), [k1, s2] = steps([.02, .05, .1, .2, .5, 1], "chance to visit", () => p, v => { p = v; draw(); }, pct), [svg, say] = board(el, 236, b1, box(k1, button("other days", () => { seed++; draw(); })));
      function draw() {
        s1(kind); s2(); const X = t => 50 + 560 * t / N, Y = v => 196 - 160 * clamp(v, 0, 1.2) / 1.2; svg.replaceChildren(words(6, 14, "average estimate of the bad meals per day", big)); grid(svg, 50, 610, Y, [0, .4, .8, 1.2], v => v.toFixed(1)); const ends = [];
        for (let r = 0; r < 8; r++) { const d = luck(seed * 1009 + r * 77); let total = 0; const pts = []; for (let t = 1; t <= N; t++) { const go = d() < p, bad = d() < truth; if (go && bad) total += kind === "just add up" ? 1 : 1 / p; if (t > 4) pts.push([X(t), Y(total / t)]); } ends.push(total / N); svg.append(line(pts, M.maybe, 1.8, { "stroke-opacity": .6 })); }
        svg.append(line([[50, Y(truth)], [610, Y(truth)]], M.best, 2.5, { "stroke-dasharray": "6 4" }), words(616, Y(truth) + 4, "truth 0.40", { style: `fill:${M.best};font-weight:700` })); ticks(svg, X, 214, [0, 200, 400]); svg.append(words(330, 231, "days", mid));
        say.textContent = kind === "just add up" ? p === 1 ? "With a visit every day, adding up is fine." : "You see only the days on which you visit, so the total is far too small. Rarely visited stalls would look wonderful." : p < .15 ? `Fair on average, but each rare bad meal counts ${Math.round(1 / p)} times, so single estimates jump about.` : "Each bad meal you see stands for the days you didn't see. All eight tries end up near the truth.";
      }
      draw();
    };
    // 5. One line per stall
    views.guests = ({ el }) => {
      let kind = "LinUCB", x = .6, m, t, d, last; const [b1, s1] = pick(["greedy lines", "LinUCB"], v => { kind = v; start(); }), go = k => () => { for (let i = 0; i < k; i++) { eat(x); x = Math.round(20 * (2 * d() - 1)) / 20; } draw(); }, [k1, s2] = knob("next guest's love of spice", -1, 1, .05, () => x, v => { x = v; draw(); }, v => v.toFixed(2)), [svg, say] = board(el, 268, b1, box(k1, button("serve", go(1)), button("20 guests", go(20)), button("500 guests", go(500)), button("start again", () => start())));
      const start = () => { d = luck(21); m = hosts[kind](4, d, { width: 1 }); t = 0; last = null; const seen = [[-.8, 1], [.5, 0], [.7, 0], [-.3, 1]]; seen.forEach(([v, r], i) => m.learn(i, v, r)); t = 4; x = .6; draw(); }, score = (i, v) => guess(m.M[i], v) + (kind === "LinUCB" ? doubt(m.M[i], v) : 0), want = v => top([0, 1, 2, 3].map(i => score(i, v)), () => 0), eat = v => { const i = want(v), r = d() < chance(i, v) ? 1 : 0; m.learn(i, v, r); t++; last = [i, v, r]; };
      function draw() {
        s1(kind); s2(); const pickNow = want(x); svg.replaceChildren(); STALLS.forEach((name, i) => { const L = 12 + i * 173, X = v => L + 78 + 72 * v, Y = v => 150 - 116 * clamp(v, -.05, 1.35) / 1.35, on = i === pickNow, V = Array.from({ length: 41 }, (_, k) => -1 + k / 20), c = v => guess(m.M[i], v), w = v => doubt(m.M[i], v); svg.append(rect(L, 24, 158, 134, "none", { class: "face", rx: 6, ...(on ? { style: `stroke:${M.now};stroke-width:3` } : {}) }), words(L + 79, 16, `${name}: ${many(m.M[i].n, "guest")}`, { ...mid, ...(on ? big : {}) }));
          svg.append(make("polygon", { points: path([...V.map(v => [X(v), Y(c(v) + w(v))]), ...V.slice().reverse().map(v => [X(v), Y(c(v) - w(v))])]), fill: M.maybe, "fill-opacity": .22 }), line(V.map(v => [X(v), Y(chance(i, v))]), M.best, 2, { "stroke-dasharray": "4 4" }), line(V.map(v => [X(v), Y(c(v))]), M.mean, 3), bar2(X(x), 30, 152, M.now, { "stroke-dasharray": "3 3" }), bead(X(x), Y(score(i, x)), on ? M.now : M.grey, 6), words(X(-1) + 2, 172, "mild"), words(X(1), 172, "spicy", end)); });
        const strip = (y, name, f) => { svg.append(words(12, y + 14, name)); let a = 0; const pickAt = k => f(-1 + (k + .5) / 50); for (let k = 1; k <= 100; k++) if (k === 100 || pickAt(k) !== pickAt(a)) { const i = pickAt(a); svg.append(rect(150 + 5.2 * a, y, 5.2 * (k - a) - 1, 20, name === "truly best" ? M.best : M.mean, { "fill-opacity": .22 + .16 * i })); if (k - a > 12) svg.append(words(150 + 2.6 * (a + k), y + 14, STALLS[i], mid)); a = k; } }; strip(190, "this method picks", want); strip(218, "truly best", v => top([0, 1, 2, 3].map(i => chance(i, v)), () => 0)); svg.append(words(150, 256, "mild guests"), words(668, 256, "spicy guests", end));
        say.textContent = (last && t < 30 ? `${STALLS[last[0]]} served a ${last[2] ? "good" : "bad"} meal. ` : "") + (kind === "LinUCB" ? `Next: ${STALLS[pickNow]}, whose purple band reaches highest at this guest. ` + (t < 60 ? "The band is wide where no similar guest has eaten." : "The two strips nearly agree now.") : `Next: ${STALLS[pickNow]}, whose blue line is highest at this guest. ` + (t < 60 ? "It ignores the purple band, its own doubt." : "Stalls with a bad start never got another guest, so their lines stay wrong."));
      }
      start();
    };
    // 5b. Chances from gaps
    views.gaps = ({ el }) => {
      let g = [.7, .6, .35, .55], sharp = 20; const [k1, s1] = steps([0, 5, 10, 20, 50, 100, 300], "sharpness γ", () => sharp, v => { sharp = v; draw(); }), [svg, say] = board(el, 250, box(k1)), Y = v => 200 - 160 * v, back = make("g"), grips = STALLS.map((name, i) => { const c = bead(0, 0, M.mean, 9, { class: "handle", tabindex: 0, role: "slider", "aria-label": `guess for ${name}`, "aria-valuemin": 0, "aria-valuemax": 1 }); const set = v => { g[i] = Math.round(100 * clamp(v, 0, 1)) / 100; draw(); }; follow(svg, c, (_, y) => set((200 - y) / 160)); arrows(c, (a, b) => set(g[i] + .05 * (a + b))); return c; }); svg.append(back, ...grips);
      function draw() {
        s1(); const p = inverse(g, sharp), b = Math.max(...g), risk = sum(p.map((v, i) => v * (b - g[i]))); back.replaceChildren(words(6, 14, "guesses (drag)", big), words(390, 14, "chance to be picked", big)); grid(back, 34, 320, Y, [0, .5, 1]); STALLS.forEach((name, i) => { const x = 75 + i * 70, x2 = 420 + i * 70; back.append(rect(x - 18, Y(g[i]), 36, 200 - Y(g[i]), M.mean, { "fill-opacity": .35 }), words(x, 217, name, mid), rect(x2 - 18, Y(p[i]), 36, 200 - Y(p[i]), M.maybe, { "fill-opacity": .55 }), words(x2, 217, name, mid), words(x2, Y(p[i]) - 6, pct(p[i]), { ...mid, ...big })); grips[i].setAttribute("cx", x); grips[i].setAttribute("cy", Y(g[i])); grips[i].setAttribute("aria-valuenow", g[i]); }); back.append(axis(390, 660, 200), words(6, 243, `expected loss, if the guesses are right: ${risk.toFixed(3)}` + (sharp ? `   (never above 3/γ = ${(3 / sharp).toFixed(3)})` : ""), big));
        say.textContent = !sharp ? "With sharpness 0 the guesses are ignored: everybody has the same chance." : sharp >= 100 ? "Very sharp: nearly always the best guess. Right once the model can be trusted." : "Close rivals get a real chance; clear losers are picked now and then. Drag two guesses to the same height.";
      }
      draw();
    };
    // 6. Which one is best?
    views.sure = ({ el }) => {
      const W = { "clear winner": [.3, .8, .35, .4], "one close rival": [.5, .75, .25, .6], "nearly tied": [.55, .65, .4, .5] }; let w = "one close rival", risk = .05, seed = 163; const [b1, s1] = pick(Object.keys(W), v => { w = v; draw(); }), [k1, s2] = steps([.2, .1, .05, .01, .001], "allowed risk of a wrong verdict", () => risk, v => { risk = v; draw(); }, v => `${100 * v}%`), [svg, say] = board(el, 268, b1, box(k1, button("another try", () => { seed++; draw(); }))), memo = {};
      const avg = how => memo[how + w + risk] ??= mean(Array.from({ length: w === "nearly tied" ? 40 : 100 }, (_, r) => verdict(W[w], risk, how, luck(r * 977 + 5)).t));
      function draw() {
        s1(w); s2(); const P = W[w], A = verdict(P, risk, "equal turns", luck(seed * 811)), B = verdict(P, risk, "top two", luck(seed * 811 + 1)), tm = Math.max(A.t, B.t), zm = Math.max(...A.log.map(l => l[2]), ...B.log.map(l => l[2])) * 1.15, X = t => 46 + 320 * t / tm, Y = z => 220 - 184 * Math.min(1, z / zm); svg.replaceChildren(words(6, 14, "evidence for the leader", big), words(420, 14, "where the lunches went", big)); grid(svg, 46, 366, Y, [0, 2, 4, 6, 8, 10].filter(v => v < zm));
        const long = A.t > B.t ? A : B; svg.append(line(long.log.filter((_, k) => k % Math.ceil(long.t / 120) === 0).map(l => [X(l[0]), Y(l[2])]), M.best, 2, { "stroke-dasharray": "6 4" }), words(X(tm), Y(long.log.at(-1)[2]) - 8, "enough", { ...end })); [[A, M.grey], [B, M.now]].forEach(([R, c]) => { const k = Math.ceil(R.t / 300); svg.append(line(R.log.filter((_, i) => i % k === 0 || i === R.log.length - 1).map(l => [X(l[0]), Y(l[1])]), c, 2.2), bead(X(R.t), Y(R.log.at(-1)[1]), c, 5)); }); ticks(svg, X, 238, [0, tm], v => v.toLocaleString("en")); svg.append(words(206, 238, "lunches", mid), bead(52, 257, M.grey), words(62, 261, "equal turns"), bead(152, 257, M.now), words(162, 261, "top two"));
        const nm = Math.max(...A.n, ...B.n); STALLS.forEach((name, i) => { const y = 34 + i * 46; svg.append(words(486, y + 18, name, { ...end, ...(P[i] === Math.max(...P) ? big : {}) }), rect(494, y, 150 * A.n[i] / nm, 13, M.grey, { "fill-opacity": .6 }), words(498 + 150 * A.n[i] / nm, y + 11, A.n[i]), rect(494, y + 16, 150 * B.n[i] / nm, 13, M.now, { "fill-opacity": .75 }), words(498 + 150 * B.n[i] / nm, y + 27, B.n[i])); }); const a = avg("equal turns"), b = avg("top two"); svg.append(words(420, 236, `on average: ${Math.round(a)} against ${Math.round(b)}`, big)); const right = P.indexOf(Math.max(...P)), wrong = A.best !== right || B.best !== right;
        say.textContent = (wrong ? "This verdict was wrong, which the allowed risk permits. Try again. " : "") + (w === "nearly tied" ? "A small gap is expensive: evidence grows with the square of the gap. Top two spends its lunches on the two that are hard to tell apart." : w === "clear winner" ? "An easy case: both finish quickly." : "Equal turns keep testing stalls that lost long ago. Top two alternates between the leader and its closest rival.");
      }
      draw();
    };
    // Finale: the right method for each job
    views.jobs = ({ el }) => {
      const J = [["still", "Lunch guide for a calm food court"], ["change", "News front page: tastes change"], ["trick", "Good days and bad days hit everyone"], ["guests", "A stall for each guest"], ["sure", "Choose one stall to open a branch"]], N = ["Thompson", "UCB", "forgetful Thompson", "Tsallis-INF", "LinUCB", "top two"], mine = {}; let job = "still"; const choose = J.map(([k, t], i) => button(`${i + 1}`, () => { job = k; draw(); })), b1 = h("div", "bar"), [b2, s2] = pick(N, v => { mine[job] = v; draw(); }); b1.append(h("span", "", "job:"), ...choose); b2.prepend(h("span", "", "method:")); const [svg, say] = board(el, 272, b1, b2);
      const ok = k => mine[k] && JOBS[k][mine[k]] <= 1.3 * Math.min(...N.map(m => JOBS[k][m])), why = { still: "Nothing changes and nobody is special: plain belief curves waste the least.", change: "It must keep checking: wide bonuses that never stop, or a belief that forgets.", trick: "Only a method with fair estimates and chosen chances compares stalls on the same days.", guests: "Nobody can win without looking at the guest.", sure: "Lunches are only tests here. Spend them on the leader and its closest rival." };
      function draw() {
        choose.forEach((b, i) => b.setAttribute("aria-pressed", J[i][0] === job)); s2(mine[job]); svg.replaceChildren(words(420, 14, "measured cost", big)); J.forEach(([k, text], i) => { const y = 26 + i * 48, v = mine[k] && JOBS[k][mine[k]], best = Math.min(...N.map(m => JOBS[k][m])), worst = Math.max(...N.map(m => JOBS[k][m])); svg.append(rect(4, y, 690, 42, "none", { class: "face", rx: 6, ...(k === job ? { style: `stroke:${M.maybe};stroke-width:2.5` } : {}) }), words(14, y + 18, `${i + 1}. ${text}`, k === job ? big : {}), words(14, y + 35, mine[k] ? `${ok(k) ? "✓" : "✗"} ${mine[k]}` : "no method yet")); if (v) svg.append(rect(420, y + 9, Math.max(3, 150 * v / worst), 10, M.lost, { "fill-opacity": .7 }), words(426 + 150 * v / worst, y + 19, k === "sure" ? v >= 2e4 ? "no verdict" : `${v.toLocaleString("en")} tests` : `${v} lost`), rect(420, y + 24, Math.max(3, 150 * best / worst), 10, M.best, { "fill-opacity": .7 }), words(426 + 150 * best / worst, y + 34, `lowest: ${best}`)); });
        const good = J.filter(([k]) => ok(k)).length; say.textContent = good === 5 ? "✓ Solved: every job has its own kind of bandit, and you matched all five." : !mine[job] ? "Choose a method for this job. A tick needs a cost close to the lowest." : (ok(job) ? "✓ " : "✗ ") + (ok(job) ? why[job] : { still: "It tests more than a calm world needs.", change: "It trusts the past too long.", trick: "It mixes up good days with good stalls.", guests: "It gives everyone the same stall.", sure: "It hardly tests the rival once it has a favourite, so the verdict takes long." }[job]) + ` ${good} of 5 solved.`;
      }
      draw();
    };
    export default { render({ model, el }) { return views[model.get("mode")]({ el }); } };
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
    mode = traitlets.Unicode("play").tag(sync=True)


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
    """Let the reader's rule choose lunches."""
    try:
        scope = {"random": random, "math": math}
        exec(source, scope)  # noqa: S102
        choose = scope["choose"]
        random.seed(7)
        first = choose([0, 0, 0], [0, 0, 0])
        second = sum(choose([6, 1], [4, 1]) == 1 for _ in range(400))
        hopeless = sum(choose([90, 2], [10, 98]) == 1 for _ in range(400))
        found = 0
        for _ in range(20):
            good, bad = [5, 0], [5, 2]
            for _ in range(400):
                arm = choose(good, bad)
                (good if random.random() < (0.5, 0.8)[arm] else bad)[arm] += 1
            found += good[1] + bad[1] > 200
        tests = {
            "it copes with stalls nobody has tried": first in (0, 1, 2),
            "a stall with only 2 visits gets another chance": second >= 20,
            "a hopeless stall is left alone": hopeless <= 8,
            f"after an unlucky start it finds the better stall ({found} of 20 times)": found >= 18,
        }
    except Exception as problem:  # noqa: BLE001
        return f"✗ `{type(problem).__name__}: {problem}`"
    rows = "\n".join(f"- {'✓' if ok else '✗'} {name}" for name, ok in tests.items())
    if all(tests.values()):
        return rows + "\n\n**All right.** Your rule explores when it should, and stops when it can."
    return (
        rows
        + "\n\n**Not yet.** Hint: `random.betavariate(1 + g, 1 + b)` draws one believable chance for a stall."
    )


@app.cell(hide_code=True)
def _():
    _a = mo.md("""
    # Multi-armed bandits: how to choose while you are still learning

    Four food stalls, one lunch a day, and you don't know which stall is best. Every lunch feeds you **and** teaches you something, but only about the stall you chose. That is a **multi-armed bandit**, named after slot machines ("one-armed bandits"). The same problem hides in news pages, medical trials, adverts and AI agents.
    """)
    _b = mo.mermaid("""
    graph LR
        A["1. Explore<br/>or exploit?"] -->|"averages need<br/>an error bar"| B["2. Optimism:<br/>UCB, KL-UCB"]
        B -->|"a whole curve<br/>says more"| C["3. Belief:<br/>Thompson"]
    """)
    _c = mo.mermaid("""
    graph LR
        C["3. Belief:<br/>Thompson"] -->|"but both<br/>trust the past"| D["4. The world changes<br/>or plays tricks"]
        D -->|"and one ranking<br/>hides the people"| E["5. Who<br/>is eating?"]
    """)
    _d = mo.mermaid("""
    graph LR
        E["5. Who<br/>is eating?"] -->|"what if only the<br/>answer counts?"| G["6. Find the<br/>best one"]
        G -->|"match method<br/>and problem"| F["Finale:<br/>five jobs"]
    """)
    mo.vstack([_a, _b, _c, _d])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: chance and average": mo.md(r"""
    A stall with a **chance** of 0.6 serves a good meal on 60 of 100 days on average. After 10 visits you may well see 4 or 8 good meals: small samples jump about.

    $E[X]$ is the **average** of $X$ over many repetitions. Averages add up: $E[X + Y] = E[X] + E[Y]$.
    """),
            "Optional refresher: logarithms": mo.md(r"""
    $\ln t$ tells how often you must multiply by $e \approx 2.72$ to reach $t$. It grows very slowly: $\ln 100 \approx 4.6$, $\ln 10\,000 \approx 9.2$. Each **doubling** of $t$ adds the same amount, $\ln 2 \approx 0.69$.

    Useful rules: $e^{-a \ln t} = t^{-a}$, and $\frac11 + \frac12 + \dots + \frac1T \approx \ln T$.
    """),
            "Optional refresher: Bayes' rule": mo.md(r"""
    Before you see data, some answers are more believable than others: the **prior**. Data multiplies the belief in each answer by **how likely that answer makes the data**. Then rescale so that everything adds up to 1:

    belief after $\;\propto\;$ belief before × chance of the data. The sign $\propto$ means "equal up to a fixed factor".
    """),
            "Optional refresher: lists of numbers and tables (for section 5)": mo.md(r"""
    Describe a guest by a list $x = (1, \text{spice})$. A stall's guess is $w \cdot x = w_1 \cdot 1 + w_2 \cdot \text{spice}$: a straight line.

    $x x^T$ is the table of all products of two entries of $x$. Adding such tables over all guests gives a summary $A$ of who has been seen. Its inverse $A^{-1}$ undoes $A$, as $\frac1a$ undoes a multiplication by $a$.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Explore or exploit?

    **Eat 40 lunches.** Click a stall, and try to get as many good meals as you can.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("play")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Regret** is what you lost compared with always eating at the best stall. Trying others costs regret (**explore**); staying with a favourite (**exploit**) may cost even more, if the favourite is wrong.

    The obvious rule is **greedy**: go where the average is highest so far. Here 100 visitors do that. **Add some random lunches.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("lock")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Greedy fails because a stall that had bad luck is never visited again, so nothing can correct its average. A fixed share of random lunches repairs that, but it has a price:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a fixed share of random lunches costs the same every day**"),
            proof(
                [
                    (
                        r"R_T=\sum_{i}\Delta_i\,E[N_i]",
                        "Regret: each visit to stall i loses its gap Δ to the best. N counts visits in T days.",
                    ),
                    (
                        r"E[N_i]\ge \varepsilon\,\frac{T}{K}",
                        "With a share ε of random lunches, each of the K stalls gets at least this many.",
                    ),
                    (
                        r"R_T\ge \varepsilon\,T\cdot\frac1K\sum_i\Delta_i",
                        "Put it in. The loss grows with T and never slows down.",
                    ),
                    (
                        r"\frac{R_T}{T}\ \text{ never goes to } 0",
                        "So we need exploring that fades by itself, in the right places.",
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
    ## 2. Optimism: trust the highest value that is still possible

    An average from 2 visits means less than one from 200. So give every average an **error bar**, and visit the stall whose bar **reaches highest**. This is **UCB**, "upper confidence bound". **Step through the lunches.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("ucb")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Why is optimism wise? If the optimist is right, the meal is good. If not, the visit shrinks the bar that fooled it. Either way something is gained.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: how long the error bar must be**"),
            proof(
                [
                    (
                        r"P(\mu\ge\hat\mu+b)\le e^{-2nb^2}",
                        "Hoeffding's inequality (used without proof): n visits, true chance μ, average μ̂.",
                    ),
                    (
                        r"b=\sqrt{\frac{2\ln t}{n}}",
                        "Choose this bar on day t. It shrinks with visits n and grows slowly with time.",
                    ),
                    (r"e^{-2nb^2}=e^{-4\ln t}=t^{-4}", "Put it in: the n cancels."),
                    (
                        r"t\cdot t^{-4}=t^{-3}",
                        "We don't know n, so add up the risk over all of its at most t values.",
                    ),
                    (
                        r"\sum_t t^{-3}<1.21",
                        "Over all days, an error bar is expected to fail only about once.",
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
            mo.md("**Proof: UCB visits a bad stall rarely**"),
            proof(
                [
                    (
                        r"\mu^*\le U^*\le U_i",
                        "The bars hold, and stall i was chosen: it reaches at least as high as the best stall's bar.",
                    ),
                    (
                        r"U_i=\hat\mu_i+b\le\mu_i+2b",
                        "The average is at most one bar above the truth.",
                    ),
                    (
                        r"\Delta_i=\mu^*-\mu_i\le 2b",
                        "Combine the two lines: the gap is at most two bars.",
                    ),
                    (
                        r"\Delta_i^2\le\frac{8\ln t}{n_i}",
                        "Square it, and use the length of the bar.",
                    ),
                    (
                        r"n_i\le\frac{8\ln t}{\Delta_i^2}",
                        "So after this many visits a bad stall is no longer chosen, unless a bar fails.",
                    ),
                    (
                        r"R_T\le\sum_{i}\frac{8\ln T}{\Delta_i}+\text{const}",
                        "Times the gap, summed over the bad stalls. The loss grows only like a logarithm.",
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
    ### A sharper limit

    That bar is the same for every average. But a stall that serves 95% good meals hardly varies, so a few visits tell a lot. **KL-UCB** asks directly: *which true chances $q$ would make my data too surprising?* **Move the average towards 1.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("exact")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The purple curve is $n \cdot \mathrm{kl}(p, q)$ with $\mathrm{kl}(p,q) = p\ln\frac pq + (1-p)\ln\frac{1-p}{1-q}$, the average evidence against $q$. It is never below the blue one, $2n(q-p)^2$ (Pinsker's inequality), so [KL-UCB](https://arxiv.org/abs/1102.2490) never needs a longer bar for the same allowed surprise.

    ## 3. Belief: let chance decide, in proportion to doubt

    An error bar has only an end. A **belief curve** says how believable every value is. **Thompson sampling** draws one random value from each curve and eats where the draw is highest. **Press "next lunch" a few times, then jump ahead.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("belief")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the curve only needs two counts**"),
            proof(
                [
                    (
                        r"\text{belief}(q)\propto 1",
                        "At the start every chance q between 0 and 1 is equally believable.",
                    ),
                    (
                        r"\times\ q\quad\text{or}\quad\times\,(1-q)",
                        "Bayes' rule: a good meal has chance q, a bad one 1 − q.",
                    ),
                    (
                        r"\text{belief}(q)\propto q^{g}(1-q)^{b}",
                        "After g good and b bad meals. It is called the Beta(g + 1, b + 1) curve.",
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
            mo.md("**Proof: a stall is chosen exactly as often as you believe it is best**"),
            proof(
                [
                    (
                        r"q_1,\dots,q_K\sim\text{beliefs}",
                        "The true chances are unknown. To you, they are random values from your curves.",
                    ),
                    (
                        r"P(\text{stall } i \text{ is best})=P(q_i\ \text{highest})",
                        "That is what your belief says.",
                    ),
                    (
                        r"\tilde q_1,\dots,\tilde q_K\sim\text{beliefs}",
                        "Thompson draws from the very same curves.",
                    ),
                    (
                        r"P(\text{choose } i)=P(\text{stall } i\text{ is best})",
                        "Same curves, same chance. When doubt is gone, so is the exploring.",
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
    ### The race

    Now all of them, in a world with fixed chances 55%, 65%, 40% and 50%. **Choose a method, then switch the time to doublings.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("race")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: no good method can do much better (sketch)**"),
            proof(
                [
                    (
                        r"\text{What if stall } i \text{ were the best?}",
                        "A good method must also work in that other world, which looks the same at other stalls.",
                    ),
                    (
                        r"n_i\cdot \mathrm{kl}(\mu_i,\mu^*)",
                        "The evidence against the other world. Only visits to stall i provide it.",
                    ),
                    (
                        r"e^{-n_i\,\mathrm{kl}(\mu_i,\mu^*)}",
                        "The chance of being misled falls like this. A mistake costs about T meals.",
                    ),
                    (
                        r"n_i\gtrsim\frac{\ln T}{\mathrm{kl}(\mu_i,\mu^*)}",
                        "So that chance must fall to about 1/T.",
                    ),
                    (
                        r"R_T\gtrsim\sum_i\frac{\Delta_i}{\mathrm{kl}(\mu_i,\mu^*)}\ln T",
                        "Lai and Robbins (1985). Exact only for very large T; early on, a method can be below it.",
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
    [KL-UCB](https://arxiv.org/abs/1102.2490) and [Thompson sampling](https://arxiv.org/abs/1205.4217) both reach this limit for yes/no rewards. For this simple kind of bandit, the question is settled.

    ## 4. The world changes, or plays tricks

    Sections 2 and 3 assumed that a stall never changes. Here the best stall moves every 500 lunches. **Shorten the memory of Thompson sampling.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("drift")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Forgetting multiplies all counts by a number just below 1 every day, so old meals fade. Plain UCB does well here even without forgetting (about 124 lost), because its wide bars never stop checking; in the calm world that habit costs 99 instead of 31.

    ### Fair estimates

    What if an opponent decides how good each day is? Then a stall's average depends on **which days** you went. The remedy: choose with known chances, and **divide by the chance** of having looked.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("fair")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: dividing by the chance is fair**"),
            proof(
                [
                    (
                        r"\hat\ell=\frac{\ell}{p}\ \text{ if visited, else } 0",
                        "ℓ is today's loss at a stall: 1 for a bad meal. p is the chance to visit it.",
                    ),
                    (
                        r"E[\hat\ell]=p\cdot\frac{\ell}{p}+(1-p)\cdot 0=\ell",
                        "Right on average, whatever the opponent does. We get an estimate for every stall, every day.",
                    ),
                    (
                        r"E[\hat\ell^{\,2}]=p\cdot\frac{\ell^2}{p^2}\le\frac1p",
                        "The price: it jumps when p is small.",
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
    **Exp3** adds up these estimates to $\hat L_i$ and picks stall $i$ with a chance proportional to $e^{-\eta \hat L_i}$. It holds against **any** sequence of days:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: Exp3 is never far behind the best stall**"),
            proof(
                [
                    (
                        r"W_t=\sum_i e^{-\eta\hat L_{t,i}},\quad W_0=K",
                        "The total weight after t days, with step size η.",
                    ),
                    (
                        r"\ln\frac{W_T}{W_0}\ge-\eta\hat L_{T,j}-\ln K",
                        "The sum is at least the weight of any single stall j.",
                    ),
                    (
                        r"\frac{W_t}{W_{t-1}}=\sum_i p_i\,e^{-\eta\hat\ell_i}",
                        "One day: old weights are the chances p.",
                    ),
                    (
                        r"\le 1-\eta\sum_i p_i\hat\ell_i+\tfrac{\eta^2}{2}\sum_i p_i\hat\ell_i^{\,2}",
                        "For x ≥ 0: e⁻ˣ ≤ 1 − x + x²/2.",
                    ),
                    (
                        r"E\sum_i p_i\hat\ell_i^{\,2}\le\sum_i p_i\cdot\tfrac1{p_i}=K",
                        "The last proof. The jumps cancel against the small chances.",
                    ),
                    (
                        r"R_T\le\frac{\ln K}{\eta}+\frac{\eta\,T K}{2}",
                        "Take ln, with ln(1 + u) ≤ u, add all days, average, and compare with the second line.",
                    ),
                    (r"R_T\le\sqrt{2\,T K\ln K}", "With the best η. Per day, the loss goes to 0."),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### One method for both worlds

    Exp3 is safe but slow. In this race, some days nearly every stall is good, and on others nearly every stall is bad; noodles are always 15 points better. **Compare.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("trick")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **[Tsallis-INF](https://arxiv.org/abs/1807.07623)** keeps the fair estimates and changes one thing: the chance falls with the **square** of a stall's extra loss, not exponentially.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: why Tsallis-INF settles down (estimate)**"),
            proof(
                [
                    (
                        r"p_i=\frac{4}{\eta_t^2\,(\hat L_i-x)^2},\quad\eta_t=\frac{4}{\sqrt t}",
                        "Its rule. The number x makes the chances add up to 1.",
                    ),
                    (
                        r"\hat L_i-x\approx\Delta_i\,t",
                        "In a calm world, a bad stall falls behind by its gap Δ each day. (We ignore the jumps.)",
                    ),
                    (
                        r"p_i\approx\frac{4\,t}{16\,\Delta_i^2t^2}=\frac{1}{4\Delta_i^2\,t}",
                        "Put it in.",
                    ),
                    (
                        r"\sum_t\Delta_i\,p_i\approx\frac{\ln T}{4\Delta_i}",
                        "Add up 1/t: the loss grows like a logarithm, with no setting to tune.",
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
    The paper proves both halves properly: the best possible rate, up to a constant, in a calm world and against an opponent. Newer work sharpens this: [a 2026 paper](https://arxiv.org/abs/2610.39457) also does better when the best stall has little loss.

    ## 5. Who is eating?

    So far one ranking had to fit everybody. Now guests differ in their love of spice, and curry is best for some, soup for others. This is a **contextual bandit**: give each stall a **line** instead of an average. **Move the guest, then serve.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("guests")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: how wide the band is at a guest x**"),
            proof(
                [
                    (
                        r"A=I+\sum_s x_s x_s^T,\quad \hat w=A^{-1}\sum_s r_s x_s",
                        "The fitted line: guests x with results r. The I keeps it calm at the start.",
                    ),
                    (
                        r"x\cdot\hat w=\sum_s\,(x^TA^{-1}x_s)\,r_s",
                        "The guess for a new guest x is a weighted sum of old results.",
                    ),
                    (
                        r"\text{Var}\le\sigma^2\sum_s(x^TA^{-1}x_s)^2",
                        "Results vary independently, each with variance at most σ². (The old guests are taken as given.)",
                    ),
                    (
                        r"=\sigma^2\,x^TA^{-1}(A-I)A^{-1}x",
                        "Collect the sum over the old guests: it is A − I.",
                    ),
                    (
                        r"\text{width}\propto\sqrt{x^TA^{-1}x}",
                        "Dropping −I only makes it larger. Small where many similar guests have eaten.",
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
    [LinUCB](https://arxiv.org/abs/1003.0146) adds that width to the guess: optimism again, now **per guest**. It was built to choose news stories for the front page of Yahoo.

    ### Any model will do

    What if the guesses come from a neural network, which has no such formula for its doubt? **[SquareCB](https://arxiv.org/abs/2002.04926)** needs only the guesses. The further a stall is behind, the smaller its chance. **Drag the guesses.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("gaps")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: exploring by gaps has a fixed price**"),
            proof(
                [
                    (
                        r"p_i=\frac{1}{K+\gamma\,g_i}",
                        "g: how far stall i is behind the favourite. The favourite gets the remaining chance.",
                    ),
                    (
                        r"p_i\,g_i=\frac{g_i}{K+\gamma g_i}\le\frac1\gamma",
                        "The expected loss from stall i, if the guesses are right.",
                    ),
                    (
                        r"\sum_i p_i\,g_i\le\frac{K-1}{\gamma}",
                        "Add them up. Judged by the guesses, exploring never costs more than this.",
                    ),
                    (
                        r"\frac1{p_i}=K+\gamma g_i",
                        "And nobody is forgotten: close rivals are checked often, so wrong guesses get corrected.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    lab("hosts")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Only the verdict counts

    Sometimes the meals along the way don't matter: you test recipes, pick one, and sell it for years. Then ask for **the best stall, with a small risk of error, after as few lunches as possible**. Good eating is a bad way of testing, because it avoids the rivals. **Compare two ways to test.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("sure")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: split the tests evenly between two rivals**"),
            proof(
                [
                    (
                        r"\text{Var}(\hat a-\hat b)=\frac{\sigma^2}{n_a}+\frac{\sigma^2}{n_b}",
                        "How much the measured difference jumps, if both vary by about the same σ².",
                    ),
                    (
                        r"=\sigma^2\,\frac{n}{n_a\,n_b},\quad n=n_a+n_b",
                        "The same with one fraction.",
                    ),
                    (
                        r"n_a n_b=\frac{n^2-(n_a-n_b)^2}{4}\le\frac{n^2}{4}",
                        "The product is largest when both get the same number.",
                    ),
                    (
                        r"\text{Var}\ge\frac{4\sigma^2}{n}",
                        "So half and half is best, and visits to a third stall don't help to separate these two.",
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
    **Top two** uses this: half of the tests go to the leader, half to the rival that is hardest to rule out. It stops when the evidence passes a limit. With the ideal shares for each stall, [Track-and-Stop](https://arxiv.org/abs/1602.04589) reaches the smallest possible number of tests for very small risks; [top two methods](https://arxiv.org/abs/2206.05979) come close and are simpler.

    <small>The page stops at the limit ln((1 + ln t) / risk), which the Track-and-Stop authors use in experiments. It works well, but the proven limits are a little higher.</small>

    ## Finale: five jobs

    Each job is a different kind of bandit. **Give every job a method** with a cost close to the lowest.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("jobs")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Which method when?**

    | Your problem | Start with | Idea |
    | --- | --- | --- |
    | Fixed options, quick yes/no feedback | Thompson sampling or KL-UCB | belief, or exact optimism |
    | Options change over time | Thompson that forgets, or UCB; [MASTER](https://arxiv.org/abs/2102.05406) if you can't say how fast | trust new data more |
    | Opponents, or good and bad days for all | Tsallis-INF | fair estimates, known chances |
    | People differ | LinUCB or linear Thompson; SquareCB or [NeuralUCB](https://arxiv.org/abs/1911.04462) with a neural network | learn a model, explore its doubt |
    | One final decision | Top two, Track-and-Stop | test the leader and its closest rival |

    **More members of the family**

    | Variant | What is different |
    | --- | --- |
    | [Dueling bandits](https://arxiv.org/abs/1807.11398) | You only learn which of two options was preferred, as when people compare two chatbot answers |
    | [Delayed feedback](https://arxiv.org/abs/1306.0686) | Results arrive later. Thompson's random draws help, because people who come in the meantime don't all get the same option |
    | [Bandits with knapsacks](https://arxiv.org/abs/1305.2545) | Every choice also uses up a budget |
    | [Heavy tails](https://arxiv.org/abs/1209.1727) | Rare, huge rewards spoil the plain average; use a sturdier one |
    | [Gittins index](https://doi.org/10.1111/j.2517-6161.1979.tb01068.x) | Later rewards count less. Then the best plan gives each option its own number, and picks the highest |
    | [Information-directed sampling](https://arxiv.org/abs/1403.5556) | Weighs the loss of a choice against what it teaches, for cases where one choice tells about many |
    | [Hyperband](https://arxiv.org/abs/1603.06560) | Options are training runs: stop weak ones early |

    **Language models as players.** In a [2024 study](https://arxiv.org/abs/2403.15371), chatbots mostly failed like greedy: in over 60% of its runs with a basic prompt, GPT-4 stopped choosing the best option at some point and never came back. [Later work](https://aclanthology.org/2026.acl-long.368.pdf) lets the model **predict** the rewards and leaves the choosing to Thompson sampling or SquareCB, which works better than letting it choose directly.
    """)
    return


@app.cell(hide_code=True)
def _():
    def _cut(start, stop):
        return mo.md(
            "```python\n" + BANDITS[BANDITS.index(start) : BANDITS.index(stop)].strip() + "\n```"
        )

    mo.vstack(
        [
            mo.md("### Use it yourself"),
            mo.ui.tabs(
                {
                    "UCB": _cut("class UCB", "def kl("),
                    "KL-UCB": _cut("def kl(", "class Thompson"),
                    "Thompson": _cut("class Thompson", "class TsallisINF"),
                    "Tsallis-INF": _cut("class TsallisINF", "class LinUCB"),
                    "LinUCB": _cut("class LinUCB", "def inverse_gap("),
                    "SquareCB": _cut("def inverse_gap(", "def find_best("),
                    "Top two": _cut("def find_best(", "if __name__"),
                    "Try it": mo.md(
                        "```python\n" + BANDITS[BANDITS.index("if __name__") :].strip() + "\n```"
                    ),
                }
            ),
            mo.download(
                BANDITS.encode(),
                filename="bandits.py",
                label="Download bandits.py",
                mimetype="text/x-python",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Your turn: rescue the greedy visitor

    `choose` gets the number of good and bad meals at every stall, and returns the number of the stall to visit. This version is greedy. **Repair it.**
    """)
    return


@app.cell(hide_code=True)
def _():
    attempt = mo.ui.code_editor(
        value=dedent("""
        def choose(good, bad):
            scores = [g / max(1, g + b) for g, b in zip(good, bad)]
            return scores.index(max(scores))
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
            question="Why does it work?",
            left=[
                "Greedy gets stuck",
                "UCB",
                "KL-UCB",
                "Thompson sampling",
                "Forgetting",
                "Dividing by the chance",
                "LinUCB",
                "SquareCB",
                "Top two",
            ],
            right=[
                "an unlucky stall is never visited again",
                "a visit either pays or shrinks the bar that fooled you",
                "yes/no results near 0 or 1 hardly vary",
                "an option is chosen as often as you believe it is best",
                "old data loses its weight, so doubt grows again",
                "seen days stand for the unseen ones",
                "the bonus is large for unfamiliar guests",
                "the further behind a guess, the smaller its chance",
                "evidence about the closest rival is the scarce part",
            ],
            correct_matches={i: i for i in range(9)},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>All worlds here are invented, and every curve is an average over simulated runs, so numbers change a little between worlds and runs. The costs in the finale were measured beforehand (120–150 runs each; 2,000 lunches, 4,000 for the good and bad days; LinUCB gets no information about guests except in job 4). "Regret" on this page uses the true chances, not the luck of single meals. Without proof: Hoeffding's and Pinsker's inequalities, and the full versions of the two proofs marked as sketch and estimate. Not covered: restless and combinatorial bandits, and planning over several steps, which leads to reinforcement learning.</small>

    <small>First ideas: [Thompson 1933](https://doi.org/10.2307/2332286), [Robbins 1952](https://doi.org/10.1090/S0002-9904-1952-09620-8). Limits: [Lai and Robbins 1985](https://doi.org/10.1016/0196-8858(85)90002-8). UCB: [Auer and others 2002](https://doi.org/10.1023/A:1013689704352). Exp3: [Auer and others 2002](https://doi.org/10.1137/S0097539701398375). To read on: [Slivkins' free textbook](https://arxiv.org/abs/1904.07272), [tutorial on Thompson sampling](https://arxiv.org/abs/1707.02038).</small>
    """)
    return


if __name__ == "__main__":
    app.run()
