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
# title = "Mixture of experts: many cooks, few at work"
# summary = "Run a kitchen where a head waiter sends each order to a few of its many cooks, and watch a tiny model collapse onto its favourites while it trains. Push back with a penalty, a nudge and Kimi K3's quantile rule, keep numbers in range, take the newest expert layer apart, mix instead of choosing, and avoid the traps of training one."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Mixture of experts")

with app.setup:
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour: blue = cooks at work, grey = idle, red = overloaded or wrong, purple = the head waiter,
    # green = fair or correct, orange = the reader's order, shared cooks, or the unprotected version.

    MOE = '''"""A small mixture-of-experts layer in the style of Kimi K3, for learning (PyTorch)."""

import torch
import torch.nn.functional as F
from torch import nn


def situ_glu(gate, value, b1=4.0, b2=25.0):
    """Like SwiGLU for small inputs, but never larger than b1 * b2."""
    return b1 * torch.tanh(gate / b1) * torch.sigmoid(gate) * b2 * torch.tanh(value / b2)


class Cooks(nn.Module):
    """n small two-layer networks, stored in three big tables."""

    def __init__(self, n, width, hidden):
        super().__init__()
        self.gate = nn.Parameter(torch.randn(n, width, hidden) / width**0.5)
        self.value = nn.Parameter(torch.randn(n, width, hidden) / width**0.5)
        self.out = nn.Parameter(torch.randn(n, hidden, width) / hidden**0.5)

    def forward(self, i, x):
        return situ_glu(x @ self.gate[i], x @ self.value[i]) @ self.out[i]


class MoE(nn.Module):
    def __init__(self, width, latent, hidden, n, k, shared=1):
        super().__init__()
        self.n, self.k = n, k
        self.router = nn.Linear(width, n, bias=False)
        self.shared = Cooks(shared, width, hidden)
        self.down = nn.Linear(width, latent, bias=False)
        self.cooks = Cooks(n, latent, hidden)
        self.norm = nn.RMSNorm(latent)
        self.up = nn.Linear(latent, width, bias=False)
        self.register_buffer("bias", torch.zeros(n))  # not trained by gradients

    def route(self, x):
        """Pick with the bias, weigh without it."""
        with torch.autocast(x.device.type, enabled=False):  # full precision for the scores
            scores = torch.sigmoid(F.linear(x.float(), self.router.weight.float()))
        best = (scores + self.bias).topk(self.k + 1, dim=-1)  # one extra: the cutoff
        chosen = best.indices[:, : self.k]
        weights = scores.gather(1, chosen)
        return scores, chosen, weights / weights.sum(-1, keepdim=True), best.values[:, self.k]

    def forward(self, x, replay=None):
        """x: (tokens, width). `replay` holds choices recorded earlier (for RL)."""
        scores, chosen, weights, cutoff = self.route(x)
        if replay is not None:
            chosen = replay
            weights = scores.gather(1, chosen)
            weights = weights / weights.sum(-1, keepdim=True)
        self.last = scores.detach(), chosen, cutoff.detach()
        small = self.down(x)
        mixed = torch.zeros_like(small)
        for i in range(self.n):  # real systems do this in parallel on many machines
            token, place = (chosen == i).nonzero(as_tuple=True)
            if len(token):
                cooked = weights[token, place, None] * self.cooks(i, small[token])
                mixed = mixed.index_add(0, token, cooked.to(mixed.dtype))
        common = sum(self.shared(i, x) for i in range(len(self.shared.gate)))
        return common + self.up(self.norm(mixed))

    @torch.no_grad()
    def balance(self):
        """Quantile balancing: call it after each training step, never during inference."""
        scores, _, cutoff = self.last
        margins = scores - cutoff[:, None]
        bias = -torch.quantile(margins, 1 - self.k / self.n, dim=0)
        self.bias.copy_(bias - bias.mean())

    def load(self):
        """Orders per cook, as a multiple of the fair share."""
        count = torch.bincount(self.last[1].flatten(), minlength=self.n)
        return count * self.n / count.sum()


class SoftMoE(nn.Module):
    """No choice: each cook gets one pot, a blend of all orders of one text or picture."""

    def __init__(self, width, hidden, n, sharpness=10.0):
        super().__init__()
        self.taste = nn.Parameter(torch.randn(width, n))  # what each pot likes
        self.sharpness = nn.Parameter(torch.tensor(sharpness))
        self.cooks = Cooks(n, width, hidden)

    def forward(self, x):  # x: texts, orders, width
        scores = self.sharpness * F.normalize(x, dim=-1) @ F.normalize(self.taste, dim=0)
        into = scores.softmax(1)  # each pot's shares of the orders add up to 1
        back = scores.softmax(2)  # each order's shares of the pots add up to 1
        pots = torch.einsum("tow,ton->tnw", x, into)
        cooked = torch.stack([self.cooks(i, pots[:, i]) for i in range(pots.shape[1])], 1)
        return torch.einsum("tnw,ton->tow", cooked, back)


if __name__ == "__main__":
    for balanced in (False, True):
        torch.manual_seed(1)
        topics = torch.randn(40, 32)
        popular = 1 / torch.arange(1, 41.0)  # a few topics are very common
        teacher = nn.Sequential(nn.Linear(32, 256), nn.Tanh(), nn.Linear(256, 32)).requires_grad_(False)
        layer = MoE(width=32, latent=16, hidden=32, n=16, k=2)
        optimizer = torch.optim.AdamW(layer.parameters(), lr=3e-3)
        for _ in range(600):
            x = topics[torch.multinomial(popular, 512, replacement=True)] + 0.3 * torch.randn(512, 32)
            loss = F.mse_loss(layer(x), 4 * teacher(x))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if balanced:
                layer.balance()
        load = layer.load()
        print(f"balanced={balanced}: loss {loss:.3f}, busiest cook {load.max():.1f}x, idle {(load < 0.1).sum()}")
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

    const rect = (x, y, w, h, fill, more = {}) => make("rect", { x, y, width: Math.max(0, w), height: Math.max(0, h), fill, ...more }), end = { "text-anchor": "end" }, big = { class: "big" }, T = { ...C, law: C.luck, alone: C.van };
    const axis = (a, b, y) => make("line", { x1: a, x2: b, y1: y, y2: y, class: "axis" }), bar2 = (x, a, b, stroke, more = {}) => make("line", { x1: x, x2: x, y1: a, y2: b, stroke, "stroke-width": 2, ...more });
    const bead = (x, y, fill, r = 5, more = {}) => make("circle", { cx: x, cy: y, r, fill, ...more });
    const board = (el, high, ...tops) => { const root = h("div", "bd"), svg = make("svg", { viewBox: `0 0 700 ${high}` }), say = h("div", "say"); say.setAttribute("aria-live", "polite"); root.append(...tops, svg, say); el.append(root); return [svg, say]; };
    const ticks = (svg, X, y, list, say = String) => list.forEach(v => svg.append(words(X(v), y, say(v), mid)));
    const curve = (svg, X, Y, f, lo, hi, stroke, more = {}, n = 240) => { const p = []; for (let i = 0; i <= n; i++) { const v = lo + (hi - lo) * i / n; p.push([X(v), Y(f(v))]); } svg.append(line(p, stroke, 2.5, more)); };
    const steps = (list, label, get, set, say = String) => knob(label, 0, list.length - 1, 1, () => list.indexOf(get()), i => set(list[i]), i => say(list[i]));
    const views = {};
    const dice = s => () => { s |= 0; s = s + 0x6d2b79f5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    const bell = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
    // The menu: eight kinds of order, each with its own spot on the taste map, popularity and recipe (a slope)
    const MENU = [[-.6, .55, .26, 2, -1], [-.05, .6, .2, -2, 1.5], [.6, .55, .15, 1, 2], [-.65, -.05, .12, -1.5, -2], [.1, .02, .1, 2.5, 0], [.65, -.1, .07, -1, -2], [-.35, -.65, .06, 0, 2.5], [.45, -.65, .04, -2.5, -1]].map(([x, y, share, a, b], i) => ({ x, y, share, a, b, c: [1.5, -1.2, .8, -.9, 1.3, -1.6, 1, -1.4][i] }));
    const order = r => { let u = r(), i = 0; while (i < 7 && u > MENU[i].share) u -= MENU[i++].share; const m = MENU[i], x = m.x + .12 * bell(r), y = m.y + .12 * bell(r); return { x, y, kind: i, want: m.c + m.a * (x - m.x) + m.b * (y - m.y) }; };
    class Kitchen {
      constructor(n, { k = 1, seed = 1, fix = "none", lr = .03, rate = .02, alpha = .1, page = false } = {}) {
        Object.assign(this, { n, k, fix, lr, rate, alpha, page, r: dice(seed) }); const g = () => bell(this.r);
        this.R = Array.from({ length: n }, () => [g(), g(), .5 * g()]); this.E = Array.from({ length: n }, () => [.3 * g(), .3 * g(), .3 * g()]);
        this.b = Array(n).fill(0); this.t = 0; this.m = {}; this.load = Array(n).fill(1 / n); this.err = 1;
      }
      route(o, top = this.k) { const s = this.R.map(w => w[0] * o.x + w[1] * o.y + w[2]), z = Math.max(...s), e = s.map(v => Math.exp(v - z)), t = e.reduce((a, v) => a + v, 0), p = e.map(v => v / t), q = p.map((v, i) => v + this.b[i]), rank = [], used = new Uint8Array(q.length); for (let c = 0; c <= top && c < q.length; c++) { let best = -1; for (let i = 0; i < q.length; i++) if (!used[i] && (best < 0 || q[i] > q[best])) best = i; used[best] = 1; rank.push(best); } return { p, q, rank, pick: rank.slice(0, top) }; }
      cook(o, { p, pick }) { let y = 0, t = 0; for (const i of pick) { y += p[i] * (this.E[i][0] * o.x + this.E[i][1] * o.y + this.E[i][2]); } return y; }
      step(batch) {
        const { n, k } = this, gR = this.R.map(() => [0, 0, 0]), gE = this.E.map(() => [0, 0, 0]), T = batch.length, count = Array(n).fill(0), P = Array(n).fill(0), routes = batch.map(o => this.route(o)); let err = 0;
        routes.forEach(a => { a.pick.forEach(i => count[i]++); a.p.forEach((v, i) => P[i] += v / T); }); const f = count.map(c => c / T / k), pages = {}; if (this.page) { batch.forEach((o, t) => { const g = pages[o.kind] ??= Array(n + 1).fill(0); routes[t].pick.forEach(i => g[i]++); g[n] += k; }); for (const g of Object.values(pages)) for (let i = 0; i < n; i++) g[i] /= g[n]; }
        batch.forEach((o, t) => {
          const a = routes[t], v = [o.x, o.y, 1], d = this.cook(o, a) - o.want, up = Array(n).fill(0); err += d * d / T;
          for (const i of a.pick) { const e = this.E[i][0] * o.x + this.E[i][1] * o.y + this.E[i][2]; up[i] += 2 * d * e; for (let j = 0; j < 3; j++) gE[i][j] += 2 * d * a.p[i] * v[j] / T; }
          if (this.fix === "penalty") { const g = this.page ? pages[o.kind] : f; for (let i = 0; i < n; i++) up[i] += this.alpha * n * g[i]; }
          const avg = up.reduce((s, u, i) => s + u * a.p[i], 0); for (let i = 0; i < n; i++) { const g = a.p[i] * (up[i] - avg) / T; for (let j = 0; j < 3; j++) gR[i][j] += g * v[j]; }
        });
        if (this.fix === "nudge") f.forEach((v, i) => { this.b[i] += this.rate * Math.sign(1 / n - v); });
        if (this.fix === "quantile") { const cut = routes.map(a => a.q[a.rank[k]]), want = Math.round(T * k / n), nb = this.b.map((_, i) => { const m = routes.map((a, t) => a.p[i] - cut[t]).sort((x, y) => y - x); return -(m[want - 1] + m[Math.min(T - 1, want)]) / 2; }), c = nb.reduce((a, v) => a + v, 0) / n; this.b = nb.map(v => v - c); }
        this.t++; this.adam("R", this.R, gR); this.adam("E", this.E, gE); this.load = f; this.err = err; return this;
      }
      adam(key, W, G) { const m = this.m[key] ??= W.map(() => [0, 0, 0, 0, 0, 0]); W.forEach((w, i) => w.forEach((_, j) => { const s = m[i], g = G[i][j]; s[j] = .9 * s[j] + .1 * g; s[j + 3] = .99 * s[j + 3] + .01 * g * g; w[j] -= this.lr * (s[j] / (1 - .9 ** this.t)) / (Math.sqrt(s[j + 3] / (1 - .99 ** this.t)) + 1e-8); })); }
    }
    // ---- shared drawing: the taste map
    const tone = v => v > 1.6 ? C.bad : v < .1 ? C.grey : C.ask;
    const NODE = 36;
    const mapOf = (svg, K, L, U, size, load) => {
      const won = [], cell = size / NODE, n = K.n; for (let i = 0; i < NODE; i++) { won.push([]); for (let j = 0; j < NODE; j++) won[i].push(K.route({ x: (j + .5) / NODE * 2.2 - 1.1, y: 1.1 - (i + .5) / NODE * 2.2 }, 1).pick[0]); }
      const at = Array.from({ length: n }, () => [0, 0, 0]);
      for (let i = 0; i < NODE; i++) for (let j = 0; j < NODE;) { const w = won[i][j], a = j; while (j < NODE && won[i][j] === w) { at[w][0] += j + .5; at[w][1] += i + .5; at[w][2]++; j++; } svg.append(rect(L + a * cell, U + i * cell, (j - a) * cell + .3, cell + .3, tone(load[w] * n), { "fill-opacity": .22 })); }
      let d = ""; for (let i = 0; i < NODE; i++) for (let j = 0; j < NODE; j++) { if (j + 1 < NODE && won[i][j] !== won[i][j + 1]) d += `M${L + (j + 1) * cell} ${U + i * cell}v${cell}`; if (i + 1 < NODE && won[i][j] !== won[i + 1][j]) d += `M${L + j * cell} ${U + (i + 1) * cell}h${cell}`; }
      svg.append(make("path", { d, stroke: C.luck, "stroke-width": 1.6, fill: "none" })); at.forEach(([x, y, c], i) => { if (c > 12) svg.append(words(L + x / c * cell, U + y / c * cell + 4, String(i + 1), { ...mid, class: "big" })); });
      return [x => L + (x + 1.1) / 2.2 * size, y => U + (1.1 - y) / 2.2 * size];
    };
    const loads = (svg, load, [L, R, U, D], top = 6) => { const n = load.length, w = (R - L) / n, Y = v => D - (D - U) * Math.min(v, top) / top; load.forEach((v, i) => { svg.append(rect(L + i * w + 1.5, Y(v * n), w - 3, Math.max(1.5, D - Y(v * n)), tone(v * n)), words(L + (i + .5) * w, D + 14, String(i + 1), mid)); }); svg.append(line([[L, Y(1)], [R, Y(1)]], C.good, 1.5, { "stroke-dasharray": "5 4" }), words(R, U - 14, "- - fair share", { "text-anchor": "end", style: `fill:${C.good}` })); };
    const EXAM = (() => { const r = dice(99); return Array.from({ length: 600 }, () => order(r)); })();
    const exam = K => { let e = 0; const c = Array(K.n).fill(0); for (const o of EXAM) { const a = K.route(o); a.pick.forEach(i => { c[i] += 1 / 600 / K.k; }); e += (K.cook(o, a) - o.want) ** 2 / 600; } return { e, load: c, most: Math.max(...c) * K.n, idle: c.filter(v => v < .1 / K.n).length }; };
    const trainer = (K, seed, T = 240) => { const r = dice(seed * 7 + 5); return count => { for (let s = 0; s < count; s++) K.step(Array.from({ length: T }, () => order(r))); }; };

    // 1. One order, a few cooks
    views.kitchen = ({ el }) => {
      let n = 12, k = 2, o = { x: .2, y: .3 }; const [r1, s1] = steps([4, 8, 12, 24, 48], "cooks n", () => n, v => { n = v; k = Math.min(k, n); fresh(); }), [r2, s2] = steps([1, 2, 4], "cooks per order k", () => k, v => { k = v; fresh(); }), [svg, say] = board(el, 268, box(r1, r2)); let K, X, Y; const back = make("g"), front = make("g"), hand = make("circle", { r: 9, fill: C.van, stroke: "#fff", "stroke-width": 2, class: "grab", tabindex: 0, role: "button", "aria-label": "the order" }); svg.append(back, front, hand);
      const put = (x, y) => { o = { x: clamp(x, -1.05, 1.05), y: clamp(y, -1.05, 1.05) }; draw(); }; follow(svg, hand, (x, y) => put((x - 10) / 220 * 2.2 - 1.1, 1.1 - (y - 28) / 220 * 2.2)); arrows(hand, (a, b) => put(o.x + a * .06, o.y + b * .06));
      function fresh() { K = new Kitchen(n, { k, seed: 2 }); K.R.forEach((w, i) => { const a = 2.4 * i, d = Math.sqrt((i + .5) / n); w[0] = 5 * d * Math.cos(a); w[1] = 5 * d * Math.sin(a); w[2] = -2.5 * d * d; }); back.replaceChildren(); back.append(words(10, 16, "the menu: drag the order", big)); [X, Y] = mapOf(back, K, 10, 28, 220, Array(n).fill(1 / n)); draw(); }
      function draw() {
        s1(); s2(); front.replaceChildren(); const a = K.route(o), w = 440 / Math.min(n, 24), rows = Math.ceil(n / 24); hand.setAttribute("cx", X(o.x)); hand.setAttribute("cy", Y(o.y)); front.append(words(250, 16, "the head waiter's scores (as shares)", big));
        a.p.forEach((p, i) => { const x = 250 + i % 24 * w, y = 100 + Math.floor(i / 24) * 74, on = a.pick.includes(i); front.append(rect(x + 1, y - 60 * p / Math.max(...a.p), w - 2, 60 * p / Math.max(...a.p), C.luck, { "fill-opacity": on ? 1 : .3 }), rect(x + 1, y + 2, w - 2, 9, on ? C.ask : C.grey, { "fill-opacity": on ? 1 : .35 })); });
        const u = 405 / 48; [["size of the model", n, C.grey], ["work for this order", k, C.ask]].forEach(([t, v, c], i) => front.append(words(250, 206 + i * 32, t), rect(250, 211 + i * 32, u * v, 9, c), words(256 + u * v, 220 + i * 32, `${v}×`))); let teams = 1; for (let i = 0; i < k; i++) teams = teams * (n - i) / (i + 1);
        say.textContent = `The order goes to ${k === 1 ? "cook" : "cooks"} ${a.pick.map(i => i + 1).join(", ")}. The kitchen knows ${n} cooks' worth of recipes, but pays for ${k}: ${pct(k / n)}. There are ${Math.round(teams).toLocaleString("en")} possible ${k === 1 ? "choices" : "teams"}.`;
      }
      fresh();
    };
    // 2. A live training run without help
    const live = (el, opts, high, tops, tell) => {
      let K, go, hist, busy = 0; const [svg, say] = board(el, high, ...tops); const stop = () => { cancelAnimationFrame(busy); busy = 0; };
      const show = () => { const g = exam(K); hist.push([K.t, g.e]); svg.replaceChildren(); svg.append(words(10, 16, "who cooks what", big), words(270, 16, "orders per cook", big), words(270, 172, "error on new orders", big)); const [X, Y] = mapOf(svg, K, 10, 28, 235, g.load); EXAM.slice(0, 150).forEach(o => { if (Math.abs(o.x) < 1.08 && Math.abs(o.y) < 1.08) svg.append(bead(X(o.x), Y(o.y), "currentColor", 1.5, { "fill-opacity": .55 })); }); loads(svg, g.load, [270, 690, 30, 135]); const PX = t => 270 + 420 * t / 1000, PY = e => 262 - 78 * Math.min(1, e / 2); svg.append(axis(270, 690, 262), words(690, 277, "1,000 steps", { "text-anchor": "end" }), line(hist.map(([t, e]) => [PX(t), PY(e)]), C.bad, 2.5), words(Math.min(655, PX(K.t) + 6), PY(g.e) - 5, g.e.toFixed(2))); say.textContent = tell(K, g); };
      const reset = (now = 0) => { stop(); const o = opts(); K = new Kitchen(o.n ?? 12, o); go = trainer(K, o.seed); hist = []; show(); for (let t = 0; t < now; t += 25) { go(25); show(); } }; const run = () => { if (busy) return stop(); if (K.t >= 1000) reset(); const tick = () => { go(25); show(); busy = K.t < 1000 && svg.isConnected !== false ? requestAnimationFrame(tick) : 0; }; busy = requestAnimationFrame(tick); };
      return { reset, run };
    };
    views.alone = ({ el }) => {
      let seed = 1; const L = live(el, () => ({ seed }), 282, [box(button("train", () => L.run()), button("new kitchen", () => { seed = seed % 6 + 1; L.reset(); }))], (K, g) => !K.t ? "Nobody has learned anything yet. Press train." : `Step ${K.t}: the busiest cook gets ${g.most.toFixed(1)} times a fair share, and ${many(g.idle, "cook")} of 12 ${g.idle === 1 ? "stands" : "stand"} idle. ${K.t >= 1000 ? "You pay for 12 and use " + (12 - g.idle) + "." : ""}`); L.reset(200);
    };
    // 2b. Two cooks on a tipping point
    views.tip = ({ el }) => {
      let a = 3, d = .3, busy = 0; const lam = 1, f = x => a * Math.tanh(x / 2) - lam * x, [r1, s1] = knob("reward for being chosen a", .5, 5, .1, () => a, v => { a = v; draw(); }, v => v.toFixed(1)), [svg, say] = board(el, 214, box(r1, button("let go", () => { cancelAnimationFrame(busy); d = .3; roll(); }))), X = x => 350 + x * 52;
      const V = x => lam * x * x / 2 - 2 * a * Math.log(Math.cosh(x / 2)); const roll = () => { d += .09 * f(d); draw(); if (Math.abs(f(d)) > .004) busy = requestAnimationFrame(roll); };
      function draw() { s1(); svg.replaceChildren(); const lo = Math.min(...Array.from({ length: 101 }, (_, i) => V(-6 + i * .12))), hi = V(6), Y = x => 175 - 135 * clamp((V(x) - lo) / (hi - lo), 0, 1), p = []; for (let i = 0; i <= 200; i++) p.push([X(-6 + i * .06), Y(-6 + i * .06)]); svg.append(line(p, C.luck, 2.5), bead(X(d), Y(d) - 8, a > 2 ? C.bad : C.good, 8), words(40, 205, "cook 1 gets everything"), words(660, 205, "cook 2 gets everything", { "text-anchor": "end" }), words(350, 205, "half each", mid)); const s = 1 / (1 + Math.exp(-d)); svg.append(rect(250, 14, 200 * (1 - s), 10, C.grey), rect(250 + 200 * (1 - s), 14, 200 * s, 10, C.ask), words(244, 23, pct(1 - s), { "text-anchor": "end" }), words(456, 23, pct(s))); say.textContent = a > 2 ? `Above 2 the middle is a hilltop. A head start of 0.3 is enough: cook 2 now gets ${pct(s)}.` : a === 2 ? "Exactly at the tipping point." : `Below 2 the middle is a valley: a head start fades. Cook 2 now gets ${pct(s)}.`; }
      draw();
    };
    // 3. Three ways to push back
    const FIX = { "no help": "none", "penalty": "penalty", "nudge": "nudge", "quantile": "quantile" }, POWER = { penalty: [.03, .3, 1, 3, 10], nudge: [.001, .003, .01, .03, .1] };
    views.fix = ({ el }) => {
      let name = "nudge", seed = 1; const at = { penalty: 1, nudge: 2 }, [bar, set] = pick(Object.keys(FIX), v => { name = v; set(v); show(); L.reset(); L.run(); }), slot = h("div"), row = {}; for (const key of ["penalty", "nudge"]) row[key] = knob(key === "penalty" ? "strength of the penalty α" : "size of a nudge γ", 0, 4, 1, () => at[key], v => { at[key] = v; row[key][1](); L.reset(); L.run(); }, i => String(POWER[key][i]));
      const show = () => { slot.replaceChildren(); if (row[name]) { slot.append(row[name][0]); row[name][1](); } else slot.append(h("span", "", name === "quantile" ? "nothing to tune" : "nothing to set")); }, L = live(el, () => ({ seed, fix: FIX[name], alpha: POWER.penalty[at.penalty], rate: POWER.nudge[at.nudge] }), 282, [bar, box(slot, button("train again", () => { L.reset(); L.run(); }), button("new kitchen", () => { seed = seed % 6 + 1; L.reset(); L.run(); }))], (K, g) => `${name}, step ${K.t}: busiest cook ${g.most.toFixed(1)} times a fair share, ${g.idle} idle, error ${g.e.toFixed(2)}.` + (K.t < 1000 ? "" : name === "nudge" && K.rate >= .03 ? " Nudges this large make the orders slosh from cook to cook." : name === "nudge" && K.rate <= .001 ? " Nudges this small come too late." : name === "penalty" && K.alpha >= 3 ? " The penalty is so strong that balance matters more than cooking." : name === "no help" ? " This is the collapse from section 2." : ""));
      set(name); show(); L.reset(200);
    };
    // 3b. The quantile rule, by hand
    views.strip = ({ el }) => {
      const T = 40, n = 4, want = T / n, r = dice(12), P = Array.from({ length: T }, () => { const s = [1.3, .5, 0, -.6].map(v => v + .9 * bell(r)), e = s.map(Math.exp), t = sum(e); return e.map(v => v / t); }); let b = Array(n).fill(0), rounds = 0; const [svg, say] = board(el, 262, box(button("one nudge (0.02)", () => { const c = count(); b = b.map((v, i) => v + .02 * Math.sign(want - c[i])); rounds++; draw(); }), button("one quantile step", () => { const nb = b.map((_, i) => { const m = P.map(p => p[i] - rival(p, i)).sort((x, y) => y - x); return -(m[want - 1] + m[want]) / 2; }), c = mean(nb); b = nb.map(v => v - c); rounds++; draw(); }), button("start over", () => { b = Array(n).fill(0); rounds = 0; draw(); })));
      const rival = (p, i) => Math.max(...p.map((v, j) => j === i ? -9 : v + b[j])), count = () => { const c = Array(n).fill(0); P.forEach(p => { const q = p.map((v, i) => v + b[i]); c[q.indexOf(Math.max(...q))]++; }); return c; }, Y = v => 128 - 118 * clamp(v, -.95, .95), back = make("g"), bars = make("g"); svg.append(back, bars);
      const hands = b.map((_, i) => { const g = make("g", { class: "grab", tabindex: 0, role: "button", "aria-label": `bias of cook ${i + 1}` }), a = rect(20 + i * 170, 0, 130, 14, C.luck, { "fill-opacity": .15 }), l = line([[0, 0], [1, 1]], C.luck, 3); g.append(a, l); g.at = y => { a.setAttribute("y", y - 7); l.setAttribute("points", `${20 + i * 170},${y} ${150 + i * 170},${y}`); }; bars.append(g); const put = v => { b[i] = clamp(v, -.95, .95); draw(); }; follow(svg, g, (x, y) => put((y - 128) / 118)); g.addEventListener("pointerup", () => { rounds++; draw(); }); arrows(g, (x, y) => { b[i] = clamp(b[i] - .02 * (y || x), -.95, .95); draw(); }); return g; });
      function draw() { const c = count(); back.replaceChildren(); P.forEach((p, t) => p.forEach((v, i) => { const m = v - rival(p, i), on = m > -b[i]; back.append(bead(28 + i * 170 + t * 114 / T, Y(m), on ? C.ask : C.grey, on ? 3.6 : 2.6, { "fill-opacity": on ? 1 : .45 })); })); b.forEach((v, i) => { hands[i].at(Y(-v)); const over = c[i] > want * 1.6, low = c[i] < want * .1; back.append(words(85 + i * 170, 256, `cook ${i + 1}: ${c[i]}`, { ...mid, class: "big", style: `fill:${over ? C.bad : low ? C.grey : C.ask}` })); }); const off = Math.max(...c.map(v => Math.abs(v - want))); say.textContent = `${T} orders, so ${want} each would be fair. ${off <= 1 ? `Balanced to within ${off}, after ${many(rounds, "step")}.` : `The worst cook is off by ${off} after ${many(rounds, "step")}.`} Drag a purple line, or press a button.`; }
      draw();
    };
    // 4a. Runaway signals
    const sig = x => 1 / (1 + Math.exp(-x)), swiglu = x => x * sig(x) * x, situ = x => 4 * Math.tanh(x / 4) * sig(x) * 25 * Math.tanh(x / 25);
    views.runaway = ({ el }) => {
      let size = 10, safe = false; const r = dice(4), luck = Array.from({ length: 24 }, () => Math.exp(.8 * bell(r))), [bar, set] = pick(["plain", "stabilized"], v => { safe = v[0] === "s"; draw(); }), [r1, s1] = steps([1, 3, 10, 30, 100, 300], "size of the signal", () => size, v => { size = v; draw(); }), [svg, say] = board(el, 250, bar, box(r1));
      function draw() { set(safe ? "stabilized" : "plain"); s1(); svg.replaceChildren(); const L = v => 210 - 24 * clamp(Math.log10(Math.max(v, .1)) + 1, 0, 7.4), F = safe ? situ : swiglu, X = x => 40 + 270 * x / 300; svg.append(words(40, 16, "inside one cook", big), words(380, 16, "after adding up: 24 orders", big)); [.1, 1, 10, 100, 1000, 10000, 100000, 1e6].forEach(v => svg.append(line([[40, L(v)], [310, L(v)]], C.grey, .6, { "stroke-opacity": .4 }), line([[380, L(v)], [690, L(v)]], C.grey, .6, { "stroke-opacity": .4 }), words(35, L(v) + 4, v >= 1e6 ? "1M" : v >= 1000 ? v / 1000 + "k" : String(v), { "text-anchor": "end" }))); [[swiglu, C.van, !safe], [situ, C.good, safe]].forEach(([g, c, on]) => { const p = []; for (let i = 1; i <= 300; i++) p.push([X(i), L(g(i))]); svg.append(line(p, c, on ? 3 : 1.5, on ? {} : { "stroke-opacity": .35 })); }); svg.append(bead(X(size), L(F(size)), safe ? C.good : C.van, 6), words(300, L(90000) - 7, "SwiGLU", { "text-anchor": "end", style: `fill:${C.van}` }), words(300, L(100) - 6, "SiTU-GLU", { "text-anchor": "end", style: `fill:${C.good}` }), words(175, 232, "signal going in, 0 to 300", mid), words(535, 232, "one bar per order", mid)); const out = luck.map(v => F(size * v)); out.forEach((v, i) => { const y = safe ? 1 : v; svg.append(rect(382 + i * 12.8, L(y), 10, 210 - L(y), safe ? C.good : y > 65504 ? C.bad : C.van)); }); say.textContent = safe ? `The cook's answer can never pass 4 × 25 = 100, and the RMSNorm brings every order to size 1, whichever cooks it had.` : `A signal of ${size} comes out as ${Math.round(swiglu(size)).toLocaleString("en")}. ${size >= 30 ? `The largest order reaches ${Math.round(Math.max(...out)).toLocaleString("en")}${Math.max(...out) > 65504 ? ", more than a 16-bit number (fp16) can hold: training breaks" : ""}.` : "Orders already differ widely."}`; }
      draw();
    };
    // 4b. Rounded scores
    const bf16 = x => { if (!x) return 0; const e = Math.floor(Math.log2(Math.abs(x))), s = 2 ** (e - 7); const q = x / s, f = Math.floor(q), d = q - f; return (d > .5 || d === .5 && f % 2 ? f + 1 : f) * s; };
    const soft = s => { const z = Math.max(...s), e = s.map(v => Math.exp(v - z)), t = sum(e); return e.map(v => v / t); };
    views.round = ({ el }) => {
      let up = 100; const base = [0, .31, .72, 1.1], [r1, s1] = steps([1, 10, 30, 100, 200, 400, 800, 1600], "typical size of the scores", () => up, v => { up = v; draw(); }, v => v.toLocaleString("en")), [svg, say] = board(el, 190, box(r1));
      function draw() { s1(); svg.replaceChildren(); const s = base.map(v => v + up), q = s.map(bf16), a = soft(s), b = soft(q); svg.append(words(120, 16, "score", mid), words(230, 16, "stored in 16 bits", mid), words(345, 16, "the cook's share"), words(560, 16, "after rounding")); s.forEach((v, i) => { const y = 48 + i * 38; svg.append(words(20, y, `cook ${i + 1}`), words(120, y, v.toFixed(2), mid), words(230, y, String(q[i]), { ...mid, class: "big" }), rect(345, y - 13, 180 * a[i], 16, C.good), words(351 + 180 * a[i], y, pct(a[i])), rect(560, y - 13, 90 * b[i], 16, Math.abs(a[i] - b[i]) > .04 ? C.bad : C.ask), words(566 + 90 * b[i], y, pct(b[i]))); }); const step = 2 ** (Math.floor(Math.log2(up + .5)) - 7); say.textContent = `At this size, neighbouring 16-bit numbers (bfloat16) are ${step} apart. ${new Set(q).size === 1 ? "All four scores became the same number: the head waiter is guessing." : Math.max(...a.map((v, i) => Math.abs(v - b[i]))) > .04 ? "The differences between the cooks are lost in the rounding." : "The shares survive."}`; }
      draw();
    };
    // The state of the art, part by part
    const PARTS = [["x", "the order", 20, 118, 80, "One token inside the model: a list of 7,168 numbers.", "", ""], ["shared", "2 shared cooks", 200, 22, 130, "They see every order, at full width, and learn what everybody needs.", "DeepSeekMoE, 2024", "Every specialist has to learn the common basics again."], ["router", "head waiter", 130, 82, 100, "Scores all 896 cooks with one matrix and picks the best 16.", "Shazeer and others, 2017", "There is no choice, and every order needs every cook."], ["bias", "bias", 255, 82, 60, "One number per cook, added to its score only for picking. Set by the quantile rule, frozen after training.", "DeepSeek-V3, 2024; Kimi K3, 2026", "The rich get richer (section 2)."], ["down", "W↓ shrink", 130, 160, 100, "Squeezes the order to 3,584 numbers before it travels to the machines with its cooks.", "LatentMoE", "16 full-size copies of every order cross the network."], ["cooks", "16 of 896 cooks", 255, 160, 130, "Small two-layer networks with the SiTU-GLU activation, whose output cannot pass 100.", "fine-grained: DeepSeekMoE; SiTU-GLU: Kimi K3", "SwiGLU grows like the square of its input (section 4)."], ["sum", "weighted sum", 410, 160, 100, "Adds the 16 answers, weighted by the head waiter's original scores, without the bias.", "", ""], ["norm", "RMSNorm", 410, 104, 100, "Rescales the sum to a standard size, whichever cooks took part.", "Kimi K3, 2026", "The size of the answer depends on the team."], ["up", "W↑ grow", 530, 104, 80, "Back to 7,168 numbers.", "LatentMoE", ""], ["plus", "+", 640, 104, 40, "Shared and special knowledge are added, and the next layer begins.", "", ""]];
    views.layer = ({ el }) => {
      let now = "bias"; const [svg, say] = board(el, 214), nodes = {}; const wire = p => svg.append(line(p, C.grey, 1.8)); [[[60, 118], [60, 37], [200, 37]], [[330, 37], [660, 37], [660, 104]], [[100, 133], [115, 133], [115, 97], [130, 97]], [[115, 133], [115, 175], [130, 175]], [[230, 97], [255, 97]], [[285, 112], [285, 160]], [[230, 175], [255, 175]], [[385, 175], [410, 175]], [[460, 160], [460, 134]], [[510, 119], [530, 119]], [[610, 119], [640, 119]]].forEach(wire);
      PARTS.forEach(([id, name, x, y, w]) => { const g = make("g", { role: "button", tabindex: 0, "aria-label": name, class: "part" }), c = { shared: C.van, router: C.luck, bias: C.luck, cooks: C.ask, norm: C.good }[id] ?? C.grey, b = rect(x, y, w, 30, c, { rx: 6, "fill-opacity": .18, stroke: c, "stroke-width": 1.5 }); g.append(b, words(x + w / 2, y + 20, name, mid)); const go = () => { now = id; draw(); }; g.addEventListener("click", go); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } }); svg.append(g); nodes[id] = b; });
      function draw() { for (const [id, b] of Object.entries(nodes)) b.setAttribute("fill-opacity", id === now ? .55 : .16); const p = PARTS.find(q => q[0] === now); say.textContent = `${p[1]}: ${p[5]}${p[6] ? ` From: ${p[6]}.` : ""}${p[7] ? ` Without it: ${p[7]}` : ""}`; }
      draw();
    };
    const ZOO = [["Mixtral 8x7B", 2024, 8, 2, 0, 47, 13, "Few large cooks and no shared ones: the model that made open MoE popular."], ["DeepSeek-V3", 2024, 256, 8, 1, 671, 37, "Many small cooks, one shared cook, and the nudged bias instead of a large penalty."], ["Kimi K2", 2025, 384, 8, 1, 1040, 32.6, "More cooks, less work: its scaling tests favoured fewer active cooks. Trained with Muon."], ["gpt-oss-120b", 2025, 128, 4, 0, 116.8, 5.1, "No shared cooks. Shares are computed over the 4 chosen cooks only."], ["GLM-5", 2026, 256, 8, 1, 744, 40, "Twice the size of GLM-4.5, with fewer layers to save messages between machines."], ["DeepSeek-V4-Pro", 2026, 384, 6, 1, 1600, 49, "In the first 3 cook layers, a fixed rule based on the word replaces the head waiter."], ["Kimi K3", 2026, 896, 16, 2, 2780, 104.2, "Half-width cooks, RMSNorm, bounded activation, and the quantile rule."]];
    views.zoo = ({ el }) => {
      let i = ZOO.length - 1, word = 1; const [bar, set] = pick(ZOO.map(z => z[0]), v => { i = ZOO.findIndex(z => z[0] === v); draw(); }), [svg, say] = board(el, 226, bar, box(button("next word", () => { word++; draw(); })));
      function draw() { const [name, year, n, k, shared, total, active, how] = ZOO[i]; set(name); svg.replaceChildren(); const cols = Math.ceil(Math.sqrt(n * 2.1)), s = Math.min(420 / cols, 190 / Math.ceil(n / cols)), r = dice(word * 31 + i), on = new Set(); while (on.size < k) on.add(Math.floor(r() * n)); svg.append(words(10, 16, `one layer: ${n} cooks, ${k} at work${shared ? `, ${shared} shared` : ""}`, big)); for (let j = 0; j < n; j++) svg.append(rect(10 + j % cols * s, 28 + Math.floor(j / cols) * s, s * .84, s * .84, on.has(j) ? C.ask : C.grey, { "fill-opacity": on.has(j) ? 1 : .28, rx: 1.5 })); for (let j = 0; j < shared; j++) svg.append(rect(440, 28 + j * 20, 15, 15, C.van, { rx: 2 })); const w = v => 190 * Math.sqrt(v / 2780); svg.append(words(480, 44, `all: ${total} billion numbers`), rect(480, 52, w(total), w(total) * .5, C.grey, { "fill-opacity": .35 }), rect(480, 52, w(active), w(active) * .5, C.ask), words(480, 172, `at work: ${active} billion (${(100 * active / total).toFixed(1)}%)`, { style: `fill:${C.ask}` })); say.textContent = `${name} (${year}). ${how}`; }
      draw();
    };
    // 5. Two computers, two choices
    views.flip = ({ el }) => {
      let eps = .003, replay = false; const K = new Kitchen(12, { seed: 1, fix: "quantile" }); trainer(K, 1)(250); const r = dice(8), dots = EXAM.slice(0, 400).filter(o => Math.abs(o.x) < 1.08 && Math.abs(o.y) < 1.08), luck = dots.map(() => Array.from({ length: 12 }, () => 2 * r() - 1)); const [r1, s1] = steps([0, .001, .003, .01, .02, .05, .1], "size of the differences ε", () => eps, v => { eps = v; draw(); }), sw = button("replay the recorded choices", () => { replay = !replay; draw(); }), [svg, say] = board(el, 270, box(r1, sw));
      function draw() { s1(); sw.setAttribute("aria-pressed", replay); svg.replaceChildren(); svg.append(words(10, 16, "red: a different cook", big), words(330, 16, "chance that no choice changes", big)); const [X, Y] = mapOf(svg, K, 10, 28, 235, Array(12).fill(1 / 12)); let flips = 0; dots.forEach((o, t) => { const a = K.route(o), q = a.q.map((v, i) => v + eps * luck[t][i]), w = q.indexOf(Math.max(...q)), bad = !replay && w !== a.pick[0]; if (bad) flips++; svg.append(bead(X(o.x), Y(o.y), bad ? C.bad : "currentColor", bad ? 3.6 : 1.6, bad ? {} : { "fill-opacity": .5 })); }); const p = flips / dots.length, PX = v => 330 + 350 * v / 200, PY = v => 235 - 195 * v; svg.append(axis(330, 680, 235), words(330, 252, "1 choice"), words(680, 252, "200 choices (words × layers)", { "text-anchor": "end" }), words(326, 44, "1", { "text-anchor": "end" }), line(Array.from({ length: 200 }, (_, i) => [PX(i + 1), PY((1 - p) ** (i + 1))]), p ? C.bad : C.good, 3)); say.textContent = replay ? "The second computer reads the recorded choices instead of making its own. Every order gets the same cook again." : flips ? `${flips} of ${dots.length} orders (${(100 * p).toFixed(1)}%) change cooks: those where two cooks score almost alike. In a text with 200 choices, the chance of no change is ${(1 - p) ** 200 < .001 ? "below 0.1" : ((1 - p) ** 200 * 100).toFixed(1)}%.` : "No order changes cooks."; }
      draw();
    };
    // Finale
    views.chef = ({ el }) => {
      const S = { k: 1, fix: "none", where: "single page", lr: .001 }; const mk = (key, names, label) => { const [bar, set] = pick(names.map(String), v => { S[key] = key === "k" || key === "lr" ? +v : v; set(v); L.reset(); }); bar.prepend(h("span", "", label)); return [bar, () => set(String(S[key]))]; }, rows = [mk("k", [1, 2], "cooks per order:"), mk("fix", ["none", "penalty", "nudge", "quantile"], "balance:"), mk("where", ["single page", "whole batch"], "penalty counts each:"), mk("lr", [.001, .03], "learning step:")];
      const L = live(el, () => ({ seed: 4, k: S.k, fix: S.fix, page: S.where === "single page", alpha: .3, rate: .01, lr: S.lr }), 282, [...rows.map(r => r[0]), box(button("train", () => L.run()))], (K, g) => { const a = `Step ${K.t}: error ${g.e.toFixed(2)}, busiest cook ${g.most.toFixed(1)} times a fair share, ${g.idle} idle. `; if (K.t < 1000) return a + "The goal: an error below 0.3, nobody above 2 times, nobody idle."; if (g.e < .3 && g.most <= 2 && !g.idle) return a + "Goal reached. This kitchen uses everyone it pays for."; return a + (S.lr === .001 ? "It has barely learned: the learning step is too small." : S.fix === "none" ? "The rich got richer." : S.fix === "penalty" && S.where === "single page" ? "Every page has one topic, so the penalty forces all cooks to cook everything." : S.k === 1 ? "Close. With one cook per order, a single border decides everything." : "Close, but not everyone gets a fair share."); }); rows.forEach(r => r[1]()); L.reset();
    };
    // 7. Soft mixtures. Every pot is a blend of all orders, every answer a blend of all pots
    const soften = (a, g) => { const z = Math.max(...a), e = a.map(v => Math.exp(g * (v - z))), t = e.reduce((x, y) => x + y, 0); return e.map(v => v / t); };
    function mixing(X, F, g) { const S = X.map(x => F.map(f => x.reduce((a, v, i) => a + v * f[i], 0))), D = S.map(r => r.slice()); F.forEach((_, j) => soften(S.map(r => r[j]), g).forEach((v, i) => { D[i][j] = v; })); return { S, D, C: S.map(r => soften(r, g)), pots: F.map((_, j) => X[0].map((_, d) => X.reduce((a, x, i) => a + D[i][j] * x[d], 0))) }; }
    const POTS = [[.75, .7], [-.8, .6], [.7, -.75], [-.7, -.7]], GUESTS = [[-.7, .7], [-.45, .45], [-.75, .35], [.05, .65], [.65, .45]], RECIPE = [[2, -1, 1], [-1.5, 1, -1], [1, 2, .5], [-2, -1, 1.2]], dish = (j, x) => RECIPE[j][0] * x[0] + RECIPE[j][1] * x[1] + RECIPE[j][2];
    views.soft = ({ el }) => {
      let me = [.1, -.35], g = 4, hard = false; const [r1, s1] = steps([0, 1, 2, 4, 8, 16, 60], "sharpness", () => g, v => { g = v; draw(); }), [b1, p1] = pick(["choose one cook", "mix"], v => { hard = v !== "mix"; draw(); }), [svg, say] = board(el, 270, b1, box(r1)), g0 = make("g"), hand = make("circle", { r: 10, fill: C.van, stroke: "#fff", "stroke-width": 2, class: "grab", tabindex: 0, role: "button", "aria-label": "order 1" }), X = v => 120 + v * 100, Y = v => 138 - v * 100; svg.append(g0, hand);
      const put = (x, y) => { me = [clamp(x, -1, 1), clamp(y, -1, 1)]; draw(); }; follow(svg, hand, (x, y) => put((x - 120) / 100, (138 - y) / 100)); arrows(hand, (a, b) => put(me[0] + a * .06, me[1] + b * .06));
      function draw() {
        p1(hard ? "choose one cook" : "mix"); s1(); hand.setAttribute("cx", X(me[0])); hand.setAttribute("cy", Y(me[1])); g0.replaceChildren(); r1.style.visibility = hard ? "hidden" : "visible"; const all = [me, ...GUESTS], m = mixing(all, POTS, g); let { D, C: B, pots } = m; const best = m.S.map(r => r.indexOf(Math.max(...r))), load = POTS.map((_, j) => best.filter(b => b === j).length);
        if (hard) { D = B = m.S.map((r, i) => r.map((_, j) => best[i] === j ? 1 : 0)); }
        g0.append(words(10, 16, "the menu: drag order 1", big), rect(10, 28, 220, 220, C.ask, { "fill-opacity": .07 }));
        if (!hard) pots.forEach((q, j) => all.forEach((x, i) => g0.append(make("line", { x1: X(x[0]), y1: Y(x[1]), x2: X(q[0]), y2: Y(q[1]), stroke: C.ask, "stroke-width": 5 * D[i][j], "stroke-opacity": .35 }))));
        all.forEach((x, i) => { if (i) g0.append(bead(X(x[0]), Y(x[1]), C.grey, 8)); g0.append(words(X(x[0]) + 12, Y(x[1]) - 7, String(i + 1))); });
        if (!hard) pots.forEach((q, j) => g0.append(rect(X(q[0]) - 8, Y(q[1]) - 8, 16, 16, C.ask, { stroke: "#fff", rx: 3 }), words(X(q[0]), Y(q[1]) + 4, "ABCD"[j], { ...mid, style: "fill:#fff;font-weight:700" })));
        const grid = (x0, title, M, color, foot) => { g0.append(words(x0, 16, title, big)); "ABCD".split("").forEach((t, j) => g0.append(words(x0 + 34 + j * 40, 42, t, mid))); M.forEach((r, i) => { g0.append(words(x0 + 4, 66 + i * 28, String(i + 1), i ? {} : { style: `fill:${C.van};font-weight:700` })); r.forEach((v, j) => g0.append(rect(x0 + 16 + j * 40, 48 + i * 28, 37, 25, C.grey, { "fill-opacity": .13 }), rect(x0 + 16 + j * 40, 48 + i * 28, 37, 25, color, { "fill-opacity": v }), words(x0 + 34.5 + j * 40, 65 + i * 28, v < .005 ? (hard ? "0" : "~0") : v > .995 ? "1" : v.toFixed(2).slice(1), { ...mid, style: v > .55 ? "fill:#fff" : "" }))); }); g0.append(words(x0, 238, foot)); };
        grid(265, hard ? "who cooks what" : "into the pots", D, C.ask, hard ? `orders per cook: ${load.join(", ")}` : "every column adds up to 1"); grid(490, hard ? "whose answer" : "back to the orders", B, C.luck, "every row adds up to 1");
        const dropped = D.map((r, i) => Math.max(...r) < .01 ? i + 1 : 0).filter(Boolean);
        say.textContent = hard ? `Cooks get ${load.join(", ")} orders: ${load.filter(v => !v).length} idle.` : g === 0 ? "No sharpness: every pot holds the same average, so the cooks can't specialize." : dropped.length ? `Too sharp: each pot holds a single order, and ${dropped.length === 1 ? "order" : "orders"} ${dropped.join(", ")} went into none.` : "Four pots, one per cook: nobody is idle and nobody is overloaded. Every order is in every pot, a little.";
      }
      draw();
    };
    views.jump = ({ el }) => {
      let g = 4; const [r1, s1] = steps([1, 2, 4, 8, 16], "sharpness of the mix", () => g, v => { g = v; draw(); }), [svg, say] = board(el, 240, box(r1)), N = 800;
      function draw() {
        s1(); svg.replaceChildren(); const at = i => [-1 + 2 * i / N, -.35], hard = [], soft = []; for (let i = 0; i <= N; i++) { const x = at(i), s = POTS.map(f => f[0] * x[0] + f[1] * x[1]), j = s.indexOf(Math.max(...s)), m = mixing([x, ...GUESTS], POTS, g); hard.push([j, dish(j, x)]); soft.push(m.pots.reduce((a, q, c) => a + m.C[0][c] * dish(c, q), 0)); }
        const all = [...hard.map(v => v[1]), ...soft], lo = Math.min(...all), hi = Math.max(...all), X = i => 60 + i / N * 600, Y = v => 200 - (v - lo) / (hi - lo) * 160; svg.append(axis(60, 660, 208), words(60, 226, "order 1 on the left of the menu"), words(660, 226, "on the right", end), words(60, 16, "the answer to order 1", big)); let from = 0, jumps = 0, most = 0;
        for (let i = 1; i <= N + 1; i++) if (i > N || hard[i][0] !== hard[from][0]) { svg.append(line(hard.slice(from, i).map((v, k) => [X(from + k), Y(v[1])]), C.bad, 3)); if (i <= N) { jumps++; most = Math.max(most, Math.abs(hard[i][1] - hard[i - 1][1])); svg.append(make("line", { x1: X(i), x2: X(i), y1: Y(hard[i - 1][1]), y2: Y(hard[i][1]), stroke: C.bad, "stroke-dasharray": "4 4" })); from = i; } }
        svg.append(line(soft.map((v, i) => [X(i), Y(v)]), C.good, 3), words(430, 16, "choose one cook", { style: `fill:${C.bad}` }), words(570, 16, "mix", { style: `fill:${C.good}` })); const step = Math.max(...soft.slice(1).map((v, i) => Math.abs(v - soft[i])));
        say.textContent = `Choosing: ${jumps} ${jumps === 1 ? "jump" : "jumps"}, by ${most.toFixed(1)}. Mixing: no jump; the largest change over the same tiny distance is ${step.toFixed(3)}.`;
      }
      draw();
    };
    views.leak = ({ el }) => {
      const TEXTS = [["my", "cat", "drinks", "warm", "milk"], ["we", "bake", "fresh", "bread", "today"], ["the", "train", "leaves", "at", "nine"]]; let how = "soft", at = [0, 4]; const WAYS = { "choose one cook": "one", "mix within a text": "soft", "mix across texts": "across" }, [b1, p1] = pick(Object.keys(WAYS), v => { how = WAYS[v]; draw(); }), [svg, say] = board(el, 250, b1), r = dice(11), W = TEXTS.map(t => t.map(() => [bell(r), bell(r), bell(r)])), F = [0, 1, 2].map(() => [bell(r), bell(r), bell(r)]), R = [0, 1, 2].map(() => [0, 1, 2].map(() => [bell(r), bell(r), bell(r)])), cook = (j, x) => R[j].map(w => Math.tanh(w.reduce((a, v, i) => a + v * x[i], 0))), group = X => { const m = mixing(X, F, 1.5), Y = m.pots.map((q, j) => cook(j, q)); return m.C.map(c => [0, 1, 2].map(d => c.reduce((a, v, j) => a + v * Y[j][d], 0))); };
      const answers = V => how === "one" ? V.map(t => t.map(x => { const s = F.map(f => f.reduce((a, v, i) => a + v * x[i], 0)); return cook(s.indexOf(Math.max(...s)), x); })) : how === "soft" ? V.map(group) : (Q => TEXTS.map((_, t) => Q.map(c => c[t])))(TEXTS[0].map((_, p) => group(V.map(t => t[p]))));
      function draw() {
        p1(Object.keys(WAYS).find(v => WAYS[v] === how)); svg.replaceChildren(); let chosen; const V = W.map(t => t.map(x => x.slice())); V[at[0]][at[1]] = V[at[0]][at[1]].map((v, i) => -v + [.6, -.5, .4][i]); const A = answers(W), B = answers(V), d = A.map((t, i) => t.map((y, p) => Math.hypot(...y.map((v, k) => v - B[i][p][k])))); let early = 0, others = 0;
        svg.append(words(10, 16, "click a word to change it; bars: how much each answer changes", big));
        TEXTS.forEach((t, i) => t.forEach((w, p) => { const x = 20 + p * 134, y = 34 + i * 72, on = i === at[0] && p === at[1], hit = d[i][p] > 1e-9, bad = hit && i === at[0] && p < at[1], far = hit && i !== at[0]; early += bad; others += far; const part = make("g", { class: "part", tabindex: 0, role: "button", "aria-label": `change ${w}` }); part.append(rect(x, y, 122, 30, on ? C.van : C.grey, { rx: 6, "fill-opacity": on ? .9 : .15 }), words(x + 61, y + 20, w, { ...mid, style: on ? "fill:#fff;font-weight:700" : "" })); const go = () => { at = [i, p]; draw().focus(); }; part.addEventListener("click", go); part.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } }); if (on) chosen = part; svg.append(part, rect(x, y + 36, 122, 8, C.grey, { "fill-opacity": .12 }), rect(x, y + 36, hit ? Math.max(3, Math.min(122, 70 * d[i][p])) : 0, 8, bad ? C.bad : far ? C.luck : C.ask)); }));
        say.textContent = how === "one" ? "Only this word's own answer changes. Safe for writing text." : how === "soft" ? early ? `${early} earlier ${early === 1 ? "word already knows" : "words already know"} about it (red). A model that must guess the next word would be looking at the solution.` : "This is the first word, so only later words change: no harm. Click a later one." : `No other word of this text changes. But ${others} words of other people's texts do (purple): your answer depends on who shares the batch.`;
        return chosen;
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
    .bd .grab { cursor: grab; touch-action: none; } .bd .part { cursor: pointer; }
    .bd .eq { font-size: 17px; font-weight: 600; }
    .bd .bar span { opacity: .75; } .bd .bar button { padding: 3px 8px; }
    .bd [role=button]:focus-visible { outline: 2px solid #8b5cf6; }
    """


@app.class_definition(hide_code=True)
class Lab(anywidget.AnyWidget):
    """The live pictures; `mode` says which one."""

    _esm = BASE + CORE
    _css = CSS
    mode = traitlets.Unicode("kitchen").tag(sync=True)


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
    """Run the reader's routing rule on a few orders."""

    def same(answer, target):
        return set(answer) == set(target) and all(abs(answer[i] - target[i]) < 1e-9 for i in target)

    try:
        scope = {}
        exec(source, scope)  # noqa: S102
        route = scope["route"]
        tests = {
            "No bias: the two best cooks, shares 0.6 and 0.4": same(
                route([0.6, 0.4, 0.2], [0, 0, 0], 2), {0: 0.6, 1: 0.4}
            ),
            "A bias lets cook 2 in": set(route([0.6, 0.4, 0.2], [0, 0, 0.3], 2)) == {0, 2},
            "But cook 2's share comes from its true score": same(
                route([0.6, 0.4, 0.2], [0, 0, 0.3], 2), {0: 0.75, 2: 0.25}
            ),
            "A large bias on everybody changes nothing": same(
                route([0.6, 0.4, 0.2], [5, 5, 5], 2), {0: 0.6, 1: 0.4}
            ),
        }
    except Exception as problem:  # noqa: BLE001
        return f"✗ `{type(problem).__name__}: {problem}`"
    rows = "\n".join(f"- {'✓' if ok else '✗'} {name}" for name, ok in tests.items())
    if all(tests.values()):
        return rows + "\n\n**All right.** The bias decides who cooks, not how much it counts."
    return (
        rows
        + "\n\n**Not yet.** Hint: use the bias for picking, and the original scores for the shares."
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Mixture of experts: many cooks, few at work

    Most leading open language models of 2026 are a **mixture of experts** (MoE): huge, but using only a small part of themselves for each word. Here you run one as a kitchen, watch its training go wrong, and repair it.
    """)
    return


@app.cell(hide_code=True)
def _():
    _a = mo.mermaid("""
    graph LR
        A["1. Many cooks,<br/>few at work"] -->|"who gets<br/>the orders?"| B["2. The rich<br/>get richer"]
        B -->|"push<br/>back"| C["3. Fair<br/>shares"]
        C -->|"more cooks,<br/>longer chain"| D["4. Numbers<br/>in range"]
    """)
    _b = mo.mermaid("""
    graph LR
        D["4. Numbers<br/>in range"] -->|"put it<br/>together"| E["5. The state<br/>of the art"]
        E -->|"tiny errors<br/>flip choices"| F["6. After<br/>pre-training"]
        F -->|"why choose<br/>at all?"| S["7. Soft<br/>mixtures"]
        S -->|"now<br/>you"| G["Finale: run<br/>the kitchen"]
    """)
    mo.vstack([_a, _b])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: where this sits in a language model": mo.md(r"""
    A language model cuts text into **tokens** (words or parts of words) and turns each into a list of numbers. Its layers alternate two jobs: *attention* lets tokens look at each other, and a *feed-forward network* works on each token alone. The feed-forward networks hold most of the numbers the model has learned, its **parameters**. A mixture of experts replaces each of them by many small ones.
    """),
            "Optional refresher: scores and softmax": mo.md(r"""
    A **score** here is a sum such as $w_1x_1 + w_2x_2 + w_3$: large when the order $x$ points the same way as the weights $w$.

    **Softmax** turns scores $s_i$ into shares that add up to 1: $p_i = e^{s_i} / \sum_j e^{s_j}$. Only differences count: 1 more in score means $e \approx 2.7$ times the share. **Sigmoid**, $\sigma(s) = 1/(1+e^{-s})$, squeezes one score into the range 0 to 1 without looking at the others.
    """),
            "Optional refresher: training by gradients": mo.md(r"""
    The **loss** says how wrong the model is. Its **gradient** $\partial L / \partial w$ says how the loss changes when the parameter $w$ grows a little. Training moves every parameter a small step against its gradient, again and again, each time for a **batch** of examples.
    """),
            "Optional refresher: quantiles": mo.md(r"""
    The 0.75-**quantile** of a list is the value with three quarters of the list below it and one quarter above it. The median is the 0.5-quantile.
    """),
            "Optional refresher: 16-bit numbers": mo.md(r"""
    To save time and memory, models calculate with 16-bit numbers. **fp16** is precise but ends at 65,504. **bfloat16** reaches enormous values, but keeps only 8 significant binary digits, about 2 to 3 decimal ones.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Many cooks, few at work

    A head waiter (the **router**) scores every cook (an **expert**) for each order (a token), and only the best k cooks work on it. **Drag the orange order around the menu, then hire more cooks.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("kitchen")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Purple lines are the borders between favourite cooks. Hiring makes the model larger, not slower.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: what an order costs, and who learns from it**"),
            proof(
                [
                    (
                        r"y=\sum_{i\in\text{chosen}}p_i\,E_i(x)",
                        "The answer: the chosen cooks' answers Eᵢ, weighted by the head waiter's shares.",
                    ),
                    (
                        r"\text{cost}=k\cdot c,\qquad\text{size}=n\cdot c",
                        "c is the cost of one cook. The number of cooks n is missing from the cost.",
                    ),
                    (
                        r"\frac{\partial L}{\partial E_i}=p_i\,\frac{\partial L}{\partial y}\ \text{ or }\ 0",
                        "The gradient follows the same path back. A cook who wasn't chosen learns nothing.",
                    ),
                    (
                        r"\binom{8}{2}=28,\qquad\binom{64}{16}\approx5\cdot10^{14}",
                        "Cut each of 8 cooks into 8 small ones and choose 16: the same cost, far more possible teams.",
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
    That last step is why cooks became **fine-grained**: small and many. Studies [here](https://arxiv.org/abs/2402.07871) and [here](https://arxiv.org/abs/2507.17702) found that this pays, up to a point.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. The rich get richer

    So who gets the orders? The head waiter must learn that while the cooks learn to cook. This is a real, tiny MoE with 12 cooks and one cook per order. **Press train, then try other kitchens.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("alone")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Dots are orders; popular dishes come more often. Red cooks are overloaded and grey ones idle: this is **routing collapse**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: why the head waiter plays favourites**"),
            proof(
                [
                    (
                        r"u_i=\frac{\partial L}{\partial p_i}",
                        "How the loss changes when cook i counts more. It is negative if cook i helps.",
                    ),
                    (
                        r"\frac{\partial L}{\partial s_i}=p_i\left(u_i-\sum_jp_ju_j\right)",
                        "The rule for softmax shares.",
                    ),
                    (
                        r"\text{only }c\text{ cooked:}\quad u_i=0\ \text{ for all others}",
                        "The others gave no answer, so nobody knows if they would have been better.",
                    ),
                    (
                        r"\frac{\partial L}{\partial s_c}=p_c(1-p_c)\,u_c<0",
                        "If c helped, a step against the gradient raises its score.",
                    ),
                    (
                        r"\frac{\partial L}{\partial s_i}=-p_i\,p_c\,u_c>0",
                        "And lowers everybody else's. So c gets more orders, learns more, and helps more.",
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
    ### The tipping point

    Is collapse certain? Take two cooks and a simple model: being chosen raises a cook's score by a, and all scores fade at rate 1. The hill shows where the difference between them rolls. **Move a across 2.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("tip")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the balance tips at a = 2λ**"),
            proof(
                [
                    (
                        r"p=\sigma(d)=\frac1{1+e^{-d}}",
                        "d is cook 2's lead in score, p its share of the orders.",
                    ),
                    (
                        r"\dot d=a\,p-a\,(1-p)-\lambda d",
                        "Cook 2 gains a when chosen, cook 1 likewise, and the lead fades at rate λ.",
                    ),
                    (r"\dot d=a\tanh\frac d2-\lambda d", "Because 2σ(d) − 1 = tanh(d/2)."),
                    (
                        r"\dot d\approx\left(\frac a2-\lambda\right)d",
                        "For a small lead, tanh(d/2) ≈ d/2.",
                    ),
                    (
                        r"a>2\lambda:\ \text{every small lead grows}",
                        "Below that, leads fade. A small change in training can flip a healthy model into collapse.",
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
    This model follows [a 2026 paper](https://arxiv.org/abs/2605.29121). Real training has many more moving parts.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Fair shares

    Now push back. Three generations of answers: a **penalty** in the loss for uneven loads, a small **nudge** to a bias after each step, and the **quantile** rule. **Pick one, change its strength, and watch the borders move.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("fix")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | After 1,000 steps, average of 6 kitchens | Error | Busiest cook | Idle cooks of 12 |
    | :-- | --: | --: | --: |
    | no help | 0.39 | 5.1 × fair | 7.2 |
    | penalty, α = 0.3 | 0.28 | 2.6 × | 2.2 |
    | nudge, γ = 0.01 | 0.29 | 2.2 × | 1.0 |
    | nudge, γ = 0.1 | 0.65 | 6.3 × | 5.7 |
    | quantile | 0.29 | 1.9 × | 0.3 |

    <small>Measured with the program on this page. The three good settings are too close to call on error in a kitchen this small.</small>
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a penalty disturbs, a bias doesn't**"),
            proof(
                [
                    (
                        r"L_{\text{bal}}=\alpha\,n\sum_if_iP_i",
                        "f is each cook's part of the orders, P its average share. The sum is smallest when loads are even.",
                    ),
                    (
                        r"\frac{\partial L_{\text{bal}}}{\partial s_j}=\alpha\,n\,p_j\left(f_j-\sum_if_ip_i\right)",
                        "For one order, by the softmax rule (per order, f held fixed).",
                    ),
                    (
                        r"\frac{\partial L}{\partial s_j}=0\ \text{, but }\ \frac{\partial L_{\text{bal}}}{\partial s_j}\ \text{ isn’t}",
                        "Suppose the food is perfect. The penalty still moves the head waiter whenever loads are uneven.",
                    ),
                    (
                        r"\text{chosen}=\text{top }k\text{ of }(s_i+b_i)",
                        "The other way: a bias b that only helps to pick…",
                    ),
                    (
                        r"y=\sum_{i\in\text{chosen}}p_i\,E_i(x)",
                        "…and never enters the answer. It has no gradient, so it adds none.",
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
    The bias was introduced by [Wang and others](https://arxiv.org/abs/2408.15664) and used in DeepSeek-V3. But how large should a nudge be? Too small comes too late, too large sloshes.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### The quantile rule

    Each dot is an order, as high as this cook's score minus the best rival's. The cook gets every dot above its purple line. **Drag the lines until everyone has 10, then start over and use the buttons.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("strip")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: one step gives a cook its fair share**"),
            proof(
                [
                    (
                        r"m_t=s_t-r_t",
                        "For order t: the cook's score minus the rival score it has to beat.",
                    ),
                    (r"\text{it gets order }t\iff m_t+b>0", "b is the cook's bias."),
                    (
                        r"\text{orders}(b)=\#\{t:\ m_t>-b\}",
                        "So −b is a line, and the cook gets the dots above it.",
                    ),
                    (
                        r"-b=\text{the }\left(1-\tfrac kn\right)\text{-quantile of }m",
                        "Then a part k/n of the dots lies above: exactly the fair share, if no two are tied.",
                    ),
                    (
                        r"\text{all cooks at once: repeat}",
                        "The rivals' lines move too, so a few steps are needed. There is no step size to tune.",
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
    [Kimi K3](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf) balances 896 cooks this way. To save work it uses one rival score per order, the runner-up's, for all cooks. Each bias acts only on the *next* batch, and is frozen after training.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Numbers in range

    More cooks with smaller jobs make a longer chain of multiplications, and every link can amplify. **Turn up the signal, then switch to stabilized.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("runaway")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: two caps that cannot be passed**"),
            proof(
                [
                    (
                        r"\text{SwiGLU}(x)=x\,\sigma(x)\cdot x\approx x^2",
                        "For large x, since σ(x) → 1. (One number for both branches, to keep it simple.)",
                    ),
                    (
                        r"|\beta\tanh(z/\beta)|<\beta",
                        "tanh stays between −1 and 1. For small z it changes almost nothing.",
                    ),
                    (
                        r"|\text{SiTU}(x)|<\beta_1\cdot1\cdot\beta_2=4\cdot25=100",
                        "Cap both branches. The σ between them is below 1.",
                    ),
                    (
                        r"\text{RMSNorm}(u)=\frac{u}{\sqrt{\text{average of }u_i^2}}",
                        "After adding up the cooks' answers.",
                    ),
                    (
                        r"\text{RMSNorm}(c\,u)=\text{RMSNorm}(u)",
                        "For every c > 0: the size of the sum cannot leak into the rest of the model.",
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
    ### The head waiter needs good eyesight

    The choice hangs on small differences between scores. **Make all scores larger, and keep the differences the same.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("round")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: large scores lose their differences**"),
            proof(
                [
                    (
                        r"2^e\le s<2^{e+1}:\ \text{spacing }2^{e-7}",
                        "bfloat16 keeps 8 binary digits, so its numbers get sparser as they grow.",
                    ),
                    (
                        r"s\ge256:\ \text{spacing}\ge2,\ \text{error up to }1",
                        "The nearest stored number can be half a step away.",
                    ),
                    (
                        r"\frac{p_i}{p_j}=e^{s_i-s_j}\ \to\ e^{s_i-s_j\pm2}",
                        "Two such errors change a ratio of shares by up to e² ≈ 7.4.",
                    ),
                    (
                        r"L_z=\beta\left(\log\sum_ie^{s_i}\right)^2",
                        "So keep scores small: the router z-loss of ST-MoE punishes large ones. Or compute them in 32 bits.",
                    ),
                ],
                235,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    In [ST-MoE's](https://arxiv.org/abs/2202.08906) tests, 4 of 6 runs were stable without the z-loss and 3 of 3 with it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. The state of the art

    Put it together: this is one expert layer of **Kimi K3** (July 2026), the largest openly available MoE among the reports used here. **Click its parts.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("layer")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    And this is how the designs grew. **Compare the models.** Each square is one cook in one layer; areas on the right are parameters.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("zoo")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The direction is clear: more, smaller cooks, a smaller part of them at work, and balance without a large penalty. Is one design proven best? No: the teams change many things at once, and each reports its own tests.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### How one is trained
    """)
    return


@app.cell(hide_code=True)
def _():
    _a = mo.mermaid("""
    graph LR
        A["batch of<br/>text"] --> B["score all cooks,<br/>pick top k<br/>of s + b"]
        B --> C["chosen cooks<br/>answer"]
        C --> D["guess the next word,<br/>measure the loss"]
    """)
    _c = mo.mermaid("""
    graph LR
        D["the loss"] --> E["gradients: chosen<br/>cooks + head waiter"]
        E --> F["optimizer step<br/>(Muon or AdamW)"]
        F --> G["set the biases<br/>from the loads"]
        G -->|"next<br/>batch"| A["batch of<br/>text"]
    """)
    _b = mo.mermaid("""
    graph LR
        P["pre-training<br/>this loop, trillions<br/>of tokens"] --> S["fine-tuning on<br/>good examples<br/>biases frozen"]
        S --> R["reinforcement learning<br/>choices recorded<br/>and replayed"]
    """)
    mo.vstack([_a, _c, _b])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The cooks live on different machines, so each step also mails every order to its cooks and back, and everyone waits for the busiest machine. A model can also start from an ordinary one by copying its feed-forward network into every cook ([upcycling](https://arxiv.org/abs/2212.05055)).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. After pre-training: the same order, another cook

    In reinforcement learning, one program writes answers and another learns from them. Their arithmetic differs in the last digits, and a choice can flip. **Change the size of the differences, then replay the choices.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("flip")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: which orders can flip**"),
            proof(
                [
                    (
                        r"g=s_{(k)}-s_{(k+1)}",
                        "The gap between the last cook who got in and the first who didn't (biases included).",
                    ),
                    (
                        r"|\text{error of each score}|\le\varepsilon",
                        "Different programs round and add in different orders.",
                    ),
                    (
                        r"\text{flip}\ \Rightarrow\ g\le2\varepsilon",
                        "The one falls by at most ε while the other rises by at most ε. So only orders near a border flip.",
                    ),
                    (
                        r"P(\text{no flip in }N\text{ choices})=(1-p)^N",
                        "If choices were independent. Every word makes one choice in every layer, so N is large.",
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
    A flipped choice is not a small error: another cook answers. In [one study](https://arxiv.org/abs/2510.11370), 94% of tokens had a different cook in at least one layer, and replaying the recorded choices (**R3**) prevented collapse. [GSPO](https://arxiv.org/abs/2507.18071), which judges whole answers instead of single words, is reported to work without replay.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. Soft mixtures: don't choose, mix

    Collapse, balance and flips all come from *choosing*. [Soft MoE](https://arxiv.org/abs/2308.00951) doesn't choose: every cook gets one pot, a blend of all orders. **Drag order 1, change the sharpness, then compare with choosing.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("soft")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Blue squares are the pots, placed where their blend lies. Each order then gets back a blend of what was cooked.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: nobody idle, nobody left out**"),
            proof(
                [
                    (
                        r"D_{ij}=\frac{e^{\beta s_{ij}}}{\sum_{i'}e^{\beta s_{i'j}}},\quad\tilde x_j=\sum_iD_{ij}x_i",
                        "Pot j blends the orders i, by how well they match it. β is the sharpness.",
                    ),
                    (
                        r"\sum_iD_{ij}=1",
                        "So every pot is exactly full: the load is even, without penalty or bias.",
                    ),
                    (
                        r"C_{ij}=\frac{e^{\beta s_{ij}}}{\sum_{j'}e^{\beta s_{ij'}}},\quad y_i=\sum_jC_{ij}E_j(\tilde x_j)",
                        "The same scores, now adding up to 1 for each order.",
                    ),
                    (
                        r"D_{ij}>0,\ C_{ij}>0",
                        "An exponential is never 0: every order is in every pot, and every cook gets a gradient.",
                    ),
                    (
                        r"\text{cost}=(\text{number of pots})\cdot c",
                        "As before, more cooks needn't cost more, if each gets fewer pots.",
                    ),
                    (
                        r"\beta=0:\quad D_{ij}=\tfrac1m",
                        "But both ends fail. Without sharpness, all pots hold the same average of the m orders.",
                    ),
                    (
                        r"\beta\to\infty:\quad D_{ij}\to0\ \text{ or }\ 1",
                        "And with too much, each pot keeps only its best order: a choice again (if there are no ties).",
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
    Large models drift to the sharp end by themselves, so the authors rescale orders and pots to length 1 and learn the sharpness.

    ### No more jumps

    Move order 1 along a straight line across the menu and draw its answer at every place. **Change the sharpness.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("jump")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Tiny differences between two computers now make tiny differences in the answer.

    ### The price: it looks ahead

    So why isn't every language model soft? **Change a word and see whose answers change.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("leak")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the first word knows the last**"),
            proof(
                [
                    (r"y_1=\sum_jC_{1j}\,E_j(\tilde x_j)", "The answer to word 1 uses every pot."),
                    (
                        r"\tilde x_j=D_{1j}x_1+\dots+D_{mj}x_m",
                        "Every pot contains every word, also the last one, m.",
                    ),
                    (r"D_{mj}>0", "And never with share 0."),
                    (
                        r"\text{so }y_1\text{ depends on }x_m",
                        "In general: only a coincidence could cancel it. But word 1's answer is used to guess word 2.",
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
    | | Choose (sparse) | Mix within a text or picture | Mix across texts |
    | :-- | :-- | :-- | :-- |
    | even load | needs a bias or penalty | built in | built in |
    | small changes | can flip a choice | change little | change little |
    | can write text | yes | no, it sees the future | yes, but texts share a batch |
    | used in | the models of section 5 | [image recognition](https://arxiv.org/abs/2308.00951) | [research](https://arxiv.org/abs/2310.15961) |

    In the authors' image tests, a soft model with 13.1 billion parameters beat an ordinary one with 0.67 billion (63.0% against 59.7% right) and answered faster (4.8 against 8.6 ms per image). More cooks aren't always the reason, though: in game-playing agents, [a later study](https://arxiv.org/abs/2410.01930) kept the gains with a single cook.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Finale: run the kitchen

    Everything here starts out wrong. **Repair it until the error is below 0.3, nobody gets more than twice a fair share, and nobody is idle.** More than one recipe works.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("chef")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Each page of this kitchen's orders has one topic. In a batch of many pages the loads can even out; within one page they can't, unless every cook learns every dish. [Qwen's team](https://arxiv.org/abs/2501.11873) found this mistake hidden in common training code.

    With two cooks per order, even a lopsided kitchen has a low error here, because this menu is small. You still pay for the idle cooks, and at full size everyone waits for the busy one.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Pitfalls, in one table

    | You see | Likely cause | What to do |
    | :-- | :-- | :-- |
    | a few cooks get everything (2) | self-reinforcing choices | a bias set by nudges or quantiles (3) |
    | loads slosh back and forth (3) | nudges too large | smaller nudges, or the quantile rule |
    | balanced, but quality drops (3) | penalty too strong | a bias, with at most a tiny penalty |
    | cooks don't specialize (finale) | balance forced within each page | count loads over the whole batch |
    | the first expert layer won't balance | its inputs all point the same way | [subtract their average](https://arxiv.org/abs/2610.37914), or use ordinary layers or a [fixed rule](https://arxiv.org/abs/2606.19348) there |
    | activations explode (4) | long chains, unbounded activations | RMSNorm and a capped activation |
    | the loss suddenly jumps (4) | large, rounded scores | 32-bit scores, z-loss, [smaller starting weights](https://arxiv.org/abs/2101.03961) |
    | training is slow though cooks are few (5) | everyone waits for the busiest machine | balance; copy busy cooks to other machines, as K3 does |
    | a soft mixture is great in training, useless at writing (7) | it blends in future words | mix across texts, or choose |
    | quality drops when orders are cut off | each cook has a fixed limit per batch | a higher limit, or none |
    | reinforcement learning collapses (6) | choices differ between programs | replay the choices |
    | fine-tuning memorizes | little data, many parameters | [more dropout inside the cooks](https://arxiv.org/abs/2101.03961) |

    Don't expect a "cook for history": [one study](https://arxiv.org/abs/2604.09780) finds that cooks follow the geometry of the model's inner numbers, and rarely a topic people would name.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The code

    A working layer with all the parts of section 5 except the machines. On a small test, `balance()` brought the busiest cook from 3.7 to 1.2 times its fair share. It needs PyTorch, so it can't run in this page.
    """)
    return


@app.cell(hide_code=True)
def _():
    def _cut(start, stop):
        return mo.md(
            "```python\n" + dedent(MOE[MOE.index(start) : MOE.index(stop)]).strip() + "\n```"
        )

    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Route": _cut("    def route(", "    def forward(self, x, replay"),
                    "Cook and add up": _cut(
                        "    def forward(self, x, replay", "    @torch.no_grad()"
                    ),
                    "Balance": _cut("    @torch.no_grad()", "    def load("),
                    "Parts": _cut("def situ_glu(", "class Cooks"),
                    "Setup": _cut("class MoE(", "    def route("),
                    "Soft version": _cut("class SoftMoE(", "if __name__"),
                    "Training": mo.md(
                        "```python\n" + MOE[MOE.index("if __name__") :].strip() + "\n```"
                    ),
                }
            ),
            mo.download(
                MOE.encode(), filename="moe.py", label="Download moe.py", mimetype="text/x-python"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Your turn: repair the head waiter

    This version lets the bias change the answer. **Make the bias decide who cooks, but not how much each one counts.**
    """)
    return


@app.cell(hide_code=True)
def _():
    attempt = mo.ui.code_editor(
        value=dedent("""
        def route(scores, bias, k):
            total = [s + b for s, b in zip(scores, bias)]
            chosen = sorted(range(len(total)), key=lambda i: -total[i])[:k]
            whole = sum(total[i] for i in chosen)
            return {i: total[i] / whole for i in chosen}
        """).strip(),
        language="python",
        min_height=130,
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

    Drag each answer to its question.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Why?",
            left=[
                "Hiring more cooks doesn't slow an order down",
                "A popular cook becomes more popular",
                "A bias doesn't harm the cooking",
                "The quantile rule needs no step size",
                "The sum of the answers passes through RMSNorm",
                "Scores are computed in 32 bits",
                "Choices are recorded and replayed",
                "Loads are counted over the whole batch",
                "Soft mixtures rarely write text",
            ],
            right=[
                "it jumps straight to the fair line",
                "tiny differences flip orders near a border",
                "every pot contains future words",
                "only the chosen ones work",
                "one page has one topic",
                "it picks, but never enters the answer",
                "only the chosen learn, and success raises their score",
                "different teams give answers of different size",
                "large numbers lose small differences when rounded",
            ],
            correct_matches={0: 3, 1: 6, 2: 5, 3: 0, 4: 7, 5: 8, 6: 1, 7: 4, 8: 2},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>The kitchens are real but tiny models (12 linear cooks, invented orders) trained in your browser; section 6 adds random differences to one of them. Section 7 uses fixed, untrained cooks. Sources: [Shazeer and others](https://arxiv.org/abs/1701.06538), [Switch Transformer](https://arxiv.org/abs/2101.03961), [ST-MoE](https://arxiv.org/abs/2202.08906), [Mixtral](https://arxiv.org/abs/2401.04088), [DeepSeekMoE](https://arxiv.org/abs/2401.06066), [loss-free balancing](https://arxiv.org/abs/2408.15664), [Soft MoE](https://arxiv.org/abs/2308.00951), [Mixture of Tokens](https://arxiv.org/abs/2310.15961), [DeepSeek-V3](https://arxiv.org/abs/2412.19437), [Qwen on balance losses](https://arxiv.org/abs/2501.11873), [Kimi K2](https://arxiv.org/abs/2507.20534), [gpt-oss](https://arxiv.org/abs/2508.10925), [R3](https://arxiv.org/abs/2510.11370), [GLM-5](https://arxiv.org/abs/2602.15763), [DeepSeek-V4](https://arxiv.org/abs/2606.19348), [Kimi K3](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf). Results are the authors' own. Not covered: cooks who choose their orders ([expert choice](https://arxiv.org/abs/2202.09368)), running an MoE on small computers, and how messages between machines are scheduled.</small>
    """)
    return


if __name__ == "__main__":
    app.run()
