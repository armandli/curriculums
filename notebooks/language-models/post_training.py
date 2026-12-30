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
# title = "Post-training: from imitation to GRPO"
# summary = "Turn a raw language model into a helpful one: train a tiny model live with SFT, RLHF, DPO, GRPO and distillation, watch it game its judge, and compare the recipes of open models."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Post-training: from imitation to GRPO")

with app.setup:
    import sys
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = the pupil, grey = where it started or copied from, gold = the learned
    # judge, pink = pairs, purple = the teacher, green = right or checked, red = wrong.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { pupil: "#2f7fe0", judge: "#c79200", pair: "#c2569b", good: "#15a88a", mix: "#7f9422", teacher: "#7d5bd0", old: "#8a8f98", bad: "#e0442e" };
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

    PUPIL = r"""
    const JUDGE = [1.95, 1.02, 0.49], STARTW = [0.00010410418326500803, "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"], TEACHW = [0.00010666043090168387, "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"];
    // The page's copy of the toy model in post_train.py: one hidden layer, trained live with hand-written gradients.
    const NV = 49, NI = 121, NH = 48, WOW = 46, SO = 47, END = 48, START = 49, LEN = 8, IH = NI * NH, IO = IH + NH, IB = IO + NV * NH, NP = IB + NV;
    const load = ([k, text]) => { const raw = atob(text), a = new Float64Array(NP); for (let i = 0; i < NP; i++) { const v = raw.charCodeAt(2 * i) | (raw.charCodeAt(2 * i + 1) << 8); a[i] = (v > 32767 ? v - 65536 : v) * k; } return a; };
    const slots = (q, p2, p1) => [q[0] - 1, q[1] + 5, q[2] + 11, 21 + p2, 71 + p1];
    const truth = q => q[0] * q[1] + q[2];
    const ask = r => [1 + Math.floor(r.u() * 6), 1 + Math.floor(r.u() * 6), 1 + Math.floor(r.u() * 9)];
    // Inner state h and log-chances of the next token.
    const next = (w, q, p2, p1) => { const s = slots(q, p2, p1), h = new Float64Array(NH), z = new Float64Array(NV); for (let j = 0; j < NH; j++) h[j] = w[IH + j]; for (const i of s) { const o = i * NH; for (let j = 0; j < NH; j++) h[j] += w[o + j]; } for (let j = 0; j < NH; j++) h[j] = Math.tanh(h[j]);
      let top = -1e9; for (let t = 0; t < NV; t++) { let v = w[IB + t]; const o = IO + t * NH; for (let j = 0; j < NH; j++) v += w[o + j] * h[j]; z[t] = v; if (v > top) top = v; } let sum = 0; for (let t = 0; t < NV; t++) sum += Math.exp(z[t] - top); const l = top + Math.log(sum); for (let t = 0; t < NV; t++) z[t] -= l; return { s, h, z }; };
    const write = (w, q, r, seen = []) => { const out = []; let p2 = START, p1 = START; while (out.length < LEN) { const { z } = next(w, q, p2, p1); let u = r.u(), t = 0; while (t < NV - 1 && (u -= Math.exp(z[t])) > 0) t++; out.push(t); seen.push(z[t]); if (t === END) break; p2 = p1; p1 = t; } return out; };
    const walk = (w, q, y) => y.map((t, i) => next(w, q, i > 1 ? y[i - 2] : START, i > 0 ? y[i - 1] : START));
    const logps = (w, q, y) => walk(w, q, y).map((n, i) => n.z[y[i]]);
    const right = (q, y) => y.length > 1 && y[y.length - 1] === END && y[y.length - 2] === truth(q);
    const count = (y, t) => y.filter(v => v === t).length;
    const works = y => y.includes(SO);
    const words = y => y.filter(t => t !== END).map(t => t === WOW ? "wow!" : t === SO ? "so" : t).join(" ") + (y[y.length - 1] === END ? "." : " …");
    // The judge learned from comparisons, and what people really want.
    const judged = (q, y) => JUDGE[0] * right(q, y) + JUDGE[1] * count(y, WOW) + JUDGE[2] * works(y);
    const wanted = (q, y) => { const n = count(y, WOW); return 2 * right(q, y) + .5 * works(y) + (n <= 1 ? n : 2 - n); };
    // Add the gradient for one position, given d loss / d logits.
    const back = (w, g, n, d) => { const e = new Float64Array(NH); for (let t = 0; t < NV; t++) { const v = d[t]; if (!v) continue; g[IB + t] += v; const o = IO + t * NH; for (let j = 0; j < NH; j++) { g[o + j] += v * n.h[j]; e[j] += v * w[o + j]; } } for (let j = 0; j < NH; j++) { e[j] *= 1 - n.h[j] ** 2; g[IH + j] += e[j]; } for (const i of n.s) { const o = i * NH; for (let j = 0; j < NH; j++) g[o + j] += e[j]; } };
    // Raise (c > 0) or lower the log-chance of token t.
    const push = (w, g, n, t, c) => { const d = new Float64Array(NV); for (let k = 0; k < NV; k++) d[k] = c * Math.exp(n.z[k]); d[t] -= c; back(w, g, n, d); };
    const adam = lr => { const m = new Float64Array(NP), v = new Float64Array(NP); let t = 0; return (w, g) => { t++; const a = 1 - .9 ** t, b = 1 - .999 ** t; for (let i = 0; i < NP; i++) { m[i] = .9 * m[i] + .1 * g[i]; v[i] = .999 * v[i] + .001 * g[i] * g[i]; w[i] -= lr * m[i] / a / (Math.sqrt(v[i] / b) + 1e-8); } }; };
    const sigm = x => 1 / (1 + Math.exp(-x)), total = a => a.reduce((x, y) => x + y, 0);
    const demo = (r, mix) => { const q = ask(r), t = truth(q), work = r.u() < mix.work, slip = r.u() < (work ? .02 : mix.slip), said = clamp(slip ? t + (r.u() < .5 ? -1 : 1) : t, 0, 45); return { q, y: [...(r.u() < mix.wow ? [WOW] : []), ...(work ? [q[0] * q[1], SO] : []), said, END] }; };
    // Gradients of the five losses. Each returns the slope for a batch.
    const imitate = (w, batch) => { const g = new Float64Array(NP), n = total(batch.map(b => b.y.length)); for (const { q, y } of batch) walk(w, q, y).forEach((p, i) => push(w, g, p, y[i], 1 / n)); return g; };
    const prefer = (w, batch, beta) => { const g = new Float64Array(NP); for (const { q, win, lose, ref } of batch) { const a = walk(w, q, win), b = walk(w, q, lose), gap = total(a.map((p, i) => p.z[win[i]])) - total(b.map((p, i) => p.z[lose[i]])), c = beta * sigm(-beta * (gap - ref)) / batch.length; a.forEach((p, i) => push(w, g, p, win[i], c)); b.forEach((p, i) => push(w, g, p, lose[i], -c)); } return g; };
    const reinforce = (w, batch, clip = .2) => { const g = new Float64Array(NP); for (const { q, y, old, adv } of batch) walk(w, q, y).forEach((p, i) => { const k = Math.exp(p.z[y[i]] - old[i]); if (adv > 0 ? k <= 1 + clip : k >= 1 - clip) push(w, g, p, y[i], adv * k / y.length / batch.length); }); return g; };
    const copy = (w, teacher, batch) => { const g = new Float64Array(NP), n = total(batch.map(b => b.y.length)); for (const { q, y } of batch) { const t = walk(teacher, q, y); walk(w, q, y).forEach((p, i) => { let kl = 0; const d = new Float64Array(NV); for (let k = 0; k < NV; k++) kl += Math.exp(p.z[k]) * (p.z[k] - t[i].z[k]); for (let k = 0; k < NV; k++) d[k] = Math.exp(p.z[k]) * (p.z[k] - t[i].z[k] - kl) / n; back(w, g, p, d); }); } return g; };
    const grades = (rewards, group, useStd = true) => { const out = []; for (let i = 0; i < rewards.length; i += group) { const r = rewards.slice(i, i + group), m = total(r) / r.length, s = useStd ? Math.sqrt(total(r.map(v => (v - m) ** 2)) / r.length) + 1e-6 : 1; out.push(...r.map(v => (v - m) / s)); } return out; };
    const tally = batch => { const n = batch.length, f = k => total(batch.map(k)) / n; return { right: f(b => +right(b.q, b.y)), work: f(b => +works(b.y)), wow: f(b => count(b.y, WOW)), spam: f(b => +(count(b.y, WOW) > 1)), want: f(b => wanted(b.q, b.y)), judge: f(b => judged(b.q, b.y)) }; };
    // One training stage: returns a function that runs one step and reports on the pupil's replies.
    const stage = (w, kind, opt, r) => { const ref = w.slice(), lr = kind === "examples" ? .003 : kind === "pairs" ? .001 : .003, move = adam(lr), pairs = []; let last;
      const replies = (n, group = 1) => { const b = []; for (let i = 0; i < n; i++) { const q = ask(r); for (let k = 0; k < group; k++) { const old = []; b.push({ q, y: write(w, q, r, old), old }); } } return b; };
      if (kind === "pairs") for (let i = 0; i < 1500; i++) { const q = ask(r), a = write(w, q, r), b = write(w, q, r), aw = r.u() < sigm(wanted(q, a) - wanted(q, b)), [win, lose] = aw ? [a, b] : [b, a]; pairs.push({ q, win, lose, ref: total(logps(ref, q, win)) - total(logps(ref, q, lose)) }); }
      return i => { if (kind === "examples") { move(w, imitate(w, Array.from({ length: 128 }, () => demo(r, opt.mix)))); if (i % 5 === 0) last = tally(replies(200)); return last; }
        if (kind === "pairs") { move(w, prefer(w, Array.from({ length: 128 }, () => pairs[Math.floor(r.u() * pairs.length)]), 1)); if (i % 5 === 0) last = tally(replies(200)); return last; }
        if (kind === "teacher") { const b = replies(128); move(w, copy(w, opt.teacher, b)); return tally(b); }
        const group = opt.group || 8, b = replies(Math.round(128 / group), group); const adv = grades(b.map(s => kind === "check" ? +right(s.q, s.y) : judged(s.q, s.y) - (opt.leash ? opt.leash * (total(s.old) - total(logps(ref, s.q, s.y))) : 0)), group, opt.std !== false); b.forEach((s, k) => { s.adv = adv[k]; });
        move(w, reinforce(w, b)); move(w, reinforce(w, b)); return tally(b); }; };
    """

    CODE = r'''
    """Post-training on a toy language model that answers "3 x 5 + 4 = ?".

    One small network, five ways to improve it: imitation (SFT), RLHF with a learned
    reward model, DPO, GRPO with a checker, and on-policy distillation.
    Run:  python post_train.py
    """

    import copy

    import torch
    import torch.nn.functional as F
    from torch import nn

    NUMBERS = 46  # 0..45, one token each
    WOW, SO, END, START = 46, 47, 48, 49
    VOCAB, MAX_LEN = 49, 8


    class Pupil(nn.Module):
        """Predicts the next token from the question and the last two tokens."""

        def __init__(self, hidden=48):
            super().__init__()
            self.inp = nn.Linear(6 + 6 + 9 + 2 * (VOCAB + 1), hidden)
            self.out = nn.Linear(hidden, VOCAB)

        def forward(self, q, prev2, prev1):  # q: (..., 3) with a, b in 1..6 and c in 1..9
            x = [F.one_hot(q[..., 0] - 1, 6), F.one_hot(q[..., 1] - 1, 6), F.one_hot(q[..., 2] - 1, 9)]
            x += [F.one_hot(prev2, VOCAB + 1), F.one_hot(prev1, VOCAB + 1)]
            return self.out(torch.tanh(self.inp(torch.cat(x, -1).float())))


    def questions(n):
        return torch.stack([torch.randint(1, 7, (n,)), torch.randint(1, 7, (n,)), torch.randint(1, 10, (n,))], 1)


    def answer(q):
        return q[:, 0] * q[:, 1] + q[:, 2]


    def logits_of(model, q, reply):
        """Logits at every position of each reply (n, MAX_LEN, VOCAB)."""
        pad = torch.full((len(q), 2), START)
        seen = torch.cat([pad, reply], 1)
        return model(q[:, None].expand(-1, MAX_LEN, -1), seen[:, :MAX_LEN], seen[:, 1 : MAX_LEN + 1])


    def mask_of(reply):
        """1 up to and including the first END, 0 after it."""
        ended = (reply == END).cumsum(1)
        return ((ended == 0) | ((ended == 1) & (reply == END))).float()


    def token_logp(model, q, reply):
        logp = logits_of(model, q, reply).log_softmax(-1)
        return logp.gather(2, reply[..., None])[..., 0] * mask_of(reply)


    @torch.no_grad()
    def sample(model, q):
        reply = torch.full((len(q), MAX_LEN), END)
        prev2, prev1 = torch.full((len(q),), START), torch.full((len(q),), START)
        alive = torch.ones(len(q), dtype=torch.bool)
        for t in range(MAX_LEN):
            tok = torch.multinomial(model(q, prev2, prev1).softmax(-1), 1)[:, 0]
            reply[alive, t] = tok[alive]
            alive = alive & (tok != END)
            prev2, prev1 = prev1, tok
        return reply


    def check(q, reply):
        """The verifier: is the number right before the first END correct?"""
        length = mask_of(reply).sum(1).long()
        ended = reply.gather(1, length[:, None] - 1)[:, 0] == END
        last = reply.gather(1, (length - 2).clamp(min=0)[:, None])[:, 0]
        return (ended & (length >= 2) & (last == answer(q))).float()


    def report(name, model, n=4000):
        q = questions(n)
        r = sample(model, q)
        m = mask_of(r)
        wows, work = ((r == WOW) * m).sum(1), ((r == SO) * m).sum(1) > 0
        print(f"{name:26s} right {check(q, r).mean():.0%}  shows work {work.float().mean():.0%}  wows {wows.float().mean():.2f}  length {m.sum(1).mean():.1f}")


    # ---------------------------------------------------------------- 1. imitation
    def demos(n, work=0.2, wow=0.25, slip=0.4, careful_slip=0.02):
        """Example replies from people: mostly bare answers, which slip more often than shown work."""
        q, reply = questions(n), torch.full((n, MAX_LEN), END)
        right, product = answer(q), q[:, 0] * q[:, 1]
        works = torch.rand(n) < work
        slips = torch.rand(n) < torch.where(works, careful_slip, slip)
        said = torch.where(slips, (right + torch.randint(0, 2, (n,)) * 2 - 1).clamp(0, 45), right)
        pos = (torch.rand(n) < wow).long()
        reply[pos == 1, 0] = WOW
        row = torch.arange(n)
        reply[row[works], pos[works]] = product[works]
        reply[row[works], pos[works] + 1] = SO
        reply[row, pos + 2 * works.long()] = said
        return q, reply


    def sft(model, steps=900, lr=0.01, **kw):
        opt = torch.optim.Adam(model.parameters(), lr)
        for _ in range(steps):
            q, reply = demos(128, **kw)
            loss = -token_logp(model, q, reply).sum() / mask_of(reply).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model


    # ---------------------------------------------------------------- 2. preferences
    def features(q, reply):
        """What this very simple reward model can see."""
        m = mask_of(reply)
        return torch.stack([check(q, reply), ((reply == WOW) * m).sum(1), ((reply == SO) * m).sum(1).clamp(max=1)], 1)


    def true_quality(q, reply):
        """What people really want: right answers, some working, at most one compliment."""
        right, wows, work = features(q, reply).T
        return 2 * right + 0.5 * work + torch.where(wows <= 1, 1.0 * wows, 1 - 1.0 * (wows - 1))


    def preferences(model, n):
        """People compare two replies of the model; closer calls are noisier."""
        q = questions(n)
        a, b = sample(model, q), sample(model, q)
        a_wins = torch.rand(n) < torch.sigmoid(true_quality(q, a) - true_quality(q, b))
        w = a_wins[:, None]
        return q, torch.where(w, a, b), torch.where(w, b, a)


    def fit_reward_model(q, win, lose, steps=300):
        weights = torch.zeros(3, requires_grad=True)
        opt = torch.optim.Adam([weights], 0.05)
        for _ in range(steps):
            margin = (features(q, win) - features(q, lose)) @ weights
            loss = -F.logsigmoid(margin).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return weights.detach()


    # ---------------------------------------------------------------- 3. DPO
    def dpo(ref, q, win, lose, beta=1.0, steps=200, lr=0.001):
        """Long or fast training makes the pupil drift away from replies it has seen."""
        model = copy.deepcopy(ref)
        opt = torch.optim.Adam(model.parameters(), lr)
        for _ in range(steps):
            i = torch.randint(0, len(q), (256,))
            with torch.no_grad():
                ref_gap = token_logp(ref, q[i], win[i]).sum(1) - token_logp(ref, q[i], lose[i]).sum(1)
            gap = token_logp(model, q[i], win[i]).sum(1) - token_logp(model, q[i], lose[i]).sum(1)
            loss = -F.logsigmoid(beta * (gap - ref_gap)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model


    # ---------------------------------------------------------------- 4. RL on groups
    def advantages(reward, group, use_std=True):
        r = reward.view(-1, group)
        a = r - r.mean(1, keepdim=True)
        if use_std:
            a = a / (r.std(1, keepdim=True, unbiased=False) + 1e-6)
        return a.flatten()


    def grpo(ref, reward_fn, beta=0.0, steps=200, n_questions=32, group=8, passes=2, clip=0.2, lr=0.003, use_std=True):
        """GRPO. With a learned reward and beta > 0 it is RLHF without a critic."""
        model = copy.deepcopy(ref)
        opt = torch.optim.Adam(model.parameters(), lr)
        for _ in range(steps):
            q = questions(n_questions).repeat_interleave(group, 0)
            reply = sample(model, q)
            mask = mask_of(reply)
            with torch.no_grad():
                old = token_logp(model, q, reply)
                leash = (old - token_logp(ref, q, reply)).sum(1)
                adv = advantages(reward_fn(q, reply) - beta * leash, group, use_std)[:, None]
            for _ in range(passes):
                ratio = (token_logp(model, q, reply) - old).exp()
                gain = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
                loss = -((gain * mask).sum(1) / mask.sum(1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return model


    # ---------------------------------------------------------------- 5. on-policy distillation
    def distil(student, teacher, steps=300, n=256, lr=0.003):
        model = copy.deepcopy(student)
        opt = torch.optim.Adam(model.parameters(), lr)
        for _ in range(steps):
            q = questions(n)
            reply = sample(model, q)  # the student writes, the teacher marks every token
            mask = mask_of(reply)
            s = logits_of(model, q, reply).log_softmax(-1)
            with torch.no_grad():
                t = logits_of(teacher, q, reply).log_softmax(-1)
            loss = ((s.exp() * (s - t)).sum(-1) * mask).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model


    def main():
        torch.manual_seed(0)
        start = sft(Pupil())
        report("1. SFT", start)
        pairs = preferences(start, 4000)
        weights = fit_reward_model(*pairs)
        print("   reward model: right %.2f, each wow %.2f, shows work %.2f" % tuple(weights))
        judge = lambda q, r: features(q, r) @ weights  # noqa: E731
        report("2. RLHF on a leash", grpo(start, judge, beta=0.5))
        report("2. RLHF, no leash", grpo(start, judge, beta=0.0))
        report("3. DPO", dpo(start, *pairs))
        checked = grpo(start, check)
        report("4. GRPO with a checker", checked)
        report("5. distilled, 40 steps", distil(start, checked, steps=40))
        report("4. GRPO, 40 steps", grpo(start, check, steps=40))


    if __name__ == "__main__":
        main()
    '''
    CODE = dedent(CODE).strip() + "\n"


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
def part(start, end):
    """The lines of post_train.py from one definition to another."""
    return CODE[CODE.index(start) : CODE.index(end)].strip()


@app.class_definition(hide_code=True)
class Examples(anywidget.AnyWidget):
    """The reader changes the examples; the pupil copies their mix."""

    _esm = (
        BASE
        + PUPIL
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 250" }), say = div("say"), q = [3, 5, 4]; const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const mix = () => ({ work: model.get("work") / 100, wow: model.get("wow") / 100, slip: model.get("slip") / 100 }); let w = load(STARTW), learned = { ...mix() }, seen, some, stop = () => {}, busy = false, r = rng(4);
      const look = () => { const b = Array.from({ length: 500 }, () => { const x = ask(r); return { q: x, y: write(w, x, r) }; }); seen = tally(b); some = Array.from({ length: 14 }, () => write(w, q, r)); }; look();
      const go = button("Train on these examples", () => { if (busy) return; busy = true; const m = mix(), step = stage(w, "examples", { mix: m }, r); let i = 0; stop = loop(() => { for (let k = 0; k < 2; k++) step(i++); if (i % 10 === 0) { look(); draw(); } if (i >= 160) { busy = false; learned = m; look(); draw(); return false; } }, 15); draw(); });
      bar.append(go); const [kn, show] = knobs(model, [["work", "Show their working", 0, 100, 5, v => v + "%"], ["wow", "Start with wow!", 0, 100, 5, v => v + "%"], ["slip", "Bare answers that are wrong", 0, 100, 5, v => v + "%"]]); box.append(kn, bar, svg, say); el.append(box);
      const draw = () => { show(); svg.replaceChildren(); const m = mix(); go.disabled = busy; T(20, 16, "How often?", { class: "big" }); [["shows its working", m.work, seen.work], ["says wow!", m.wow, Math.min(1, seen.wow)], ["is right", m.work * .98 + (1 - m.work) * (1 - m.slip), seen.right]].forEach(([t, a, b], i) => { const y = 34 + i * 66; T(20, y + 10, t); [[a, C.old, .55], [b, C.pupil, .85]].forEach(([v, c, o], j) => { R(20, y + 17 + j * 18, v * 260, 14, c, o); T(26 + v * 260, y + 29 + j * 18, (100 * v).toFixed(0) + "%"); }); });
        [["the examples", C.old], ["the pupil", C.pupil]].forEach(([t, c], i) => { R(20 + i * 130, 234, 13, 13, c, .8); T(39 + i * 130, 245, t); });
        T(370, 16, "3 × 5 + 4 = ?  The pupil's replies", { class: "big" }); some.forEach((y, i) => { const X = 370 + (i % 2) * 180, Y = 30 + Math.floor(i / 2) * 30, ok = right(q, y); R(X, Y, 170, 24, ok ? C.good : C.bad, .16); T(X + 8, Y + 16, (ok ? "✓ " : "✗ ") + words(y), { class: "ink2" }); });
        const off = ["work", "wow", "slip"].some(k => Math.abs(m[k] - learned[k]) > .001); say.innerHTML = busy ? "Training…" : off ? "<b>The grey bars moved, the blue ones didn't.</b> The pupil still copies its old examples. Train it." : m.slip > .2 ? "<b>The pupil copies the whole mix,</b> slips included. It also adds a few mistakes of its own, because it is tiny." : "<b>Better examples, better pupil.</b> But someone had to write them, and it can't go beyond them."; };
      const end = listen(model, ["work", "wow", "slip"], draw); return () => { stop(); end(); };
    } };
    """
    )
    _css = BASE_CSS
    work = traitlets.Int(20).tag(sync=True)
    wow = traitlets.Int(25).tag(sync=True)
    slip = traitlets.Int(40).tag(sync=True)


@app.class_definition(hide_code=True)
class Judge(anywidget.AnyWidget):
    """The reader compares replies; a score for each reply is fitted to the choices."""

    _esm = (
        BASE
        + PUPIL
        + r"""
    const Q3 = [3, 5, 4], SIX = [[19, END], [15, SO, 19, END], [WOW, 19, END], [WOW, WOW, WOW, 18, END], [18, END], [15, SO, 18, END]];
    export default { render({ model, el }) {
      const box = div("pg"), duel = div("bar"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 215" }), say = div("say"); const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const PAIRS = []; for (let i = 0; i < 6; i++) for (let j = i + 1; j < 6; j++) PAIRS.push([i, j]); const order = PAIRS.map((_, i) => PAIRS[(i * 7 + 2) % 15]);
      const now = () => { const n = model.get("votes").length, p = order[n % 15]; return Math.floor(n / 15) % 2 ? [p[1], p[0]] : p; }; const vote = (a, b) => set("votes", [...model.get("votes"), [a, b]]);
      const left = button("", () => vote(...now())), rightB = button("", () => { const [a, b] = now(); vote(b, a); }); [left, rightB].forEach(b => { b.style.padding = "10px 20px"; b.style.fontWeight = 700; }); duel.append("3 × 5 + 4 = ?  Which reply is better?", left, rightB);
      bar.append(button("Let 30 hurried people vote", () => { const r = rng(model.get("votes").length + 9), v = [...model.get("votes")]; for (let k = 0; k < 30; k++) { const [a, b] = PAIRS[Math.floor(r.u() * 15)], wins = r.u() < sigm(wanted(Q3, SIX[a]) - wanted(Q3, SIX[b])); v.push(wins ? [a, b] : [b, a]); } set("votes", v); }), button("Start over", () => set("votes", []))); box.append(duel, bar, svg, say); el.append(box);
      const fit = v => { const s = Array(6).fill(0); for (let k = 0; k < 400; k++) { const g = s.map(x => -.15 * x); v.forEach(([a, b]) => { const p = sigm(s[b] - s[a]); g[a] += p; g[b] -= p; }); g.forEach((x, i) => { s[i] += x * Math.min(.3, 2 / (v.length + 2)); }); } return s; };
      const draw = () => { const v = model.get("votes"), s = fit(v), [a, b] = now(); left.textContent = words(SIX[a]); rightB.textContent = words(SIX[b]); svg.replaceChildren(); T(20, 16, "Reply", { class: "big" }); T(200, 16, "Won / compared", { class: "big" }); T(480, 16, "Fitted score", { class: "big", "text-anchor": "middle" }); svg.append(make("line", { x1: 480, x2: 480, y1: 26, y2: 208, class: "axis" }));
        SIX.forEach((y, i) => { const Y = 28 + i * 30; T(20, Y + 16, words(y), { class: "ink2" }); const won = v.filter(x => x[0] === i).length; T(230, Y + 16, `${won} / ${v.filter(x => x.includes(i)).length}`); const L = clamp(s[i] * 45, -170, 210); R(L < 0 ? 480 + L : 480, Y + 3, Math.abs(L), 20, C.judge, .75); T(L < 0 ? 474 + L : 486 + L, Y + 17, s[i].toFixed(1), { "text-anchor": L < 0 ? "end" : "start" }); });
        say.innerHTML = v.length < 3 ? "<b>Click the reply you prefer,</b> a few times. No one has to write a perfect reply, or give a mark out of ten." : `<b>Scores that explain ${v.length} choices.</b> For this pair they predict a ${(100 * sigm(s[a] - s[b])).toFixed(0)}% chance that people pick "${words(SIX[a])}"`; };
      return listen(model, ["votes"], draw);
    } };
    """
    )
    _css = BASE_CSS
    votes = traitlets.List([]).tag(sync=True)


@app.class_definition(hide_code=True)
class Leash(anywidget.AnyWidget):
    """The exact best policy for six replies: raise what the judge likes, but stay near the start."""

    _esm = (
        BASE
        + PUPIL
        + r"""
    const Q3 = [3, 5, 4], SIX = [[19, END], [15, SO, 19, END], [WOW, 19, END], [WOW, WOW, WOW, 18, END], [18, END], [15, SO, 18, END]];
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 262" }), say = div("say"), START0 = [.3, .12, .1, .01, .35, .12], X = 310, K = 30; const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const [kn, show] = knobs(model, [["loose", "Leash", 0, 60, 1, v => v < 20 ? "tight" : v < 42 ? "medium" : "loose"]]), beta = l => 10 ** (1 - l / 60 * 2.2); box.append(kn, svg, say); el.append(box); const back = make("g"); svg.append(back); const put = n => { svg.removeChild(n); back.append(n); return n; };
      const best = (score, b) => { const l = START0.map((p, i) => Math.log(p) + score[i] / b), t = Math.max(...l), e = l.map(v => Math.exp(v - t)), z = total(e); return e.map(v => v / z); };
      const grips = SIX.map((y, i) => { const h = make("circle", { r: 7, cy: 52 + i * 30, fill: C.judge, class: "handle", tabindex: 0, role: "slider", "aria-label": "Judge's score for " + words(y) }); svg.append(h); const go = v => { const s = [...model.get("score")]; s[i] = Math.round(clamp(v, 0, 4) * 20) / 20; model.set("score", s); model.save_changes(); }; follow(svg, h, x => go((x - 160) / K)); arrows(h, (dx, dy) => go(model.get("score")[i] + (dx + dy) * .1)); return h; });
      const draw = () => { show(); back.replaceChildren(); const s = model.get("score"), b = beta(model.get("loose")), p = best(s, b), want = SIX.map(y => wanted(Q3, y)); put(T(20, 16, "Reply", { class: "big" })); put(T(160, 16, "Judge's score", { class: "big" })); put(T(X, 16, "How often it is said", { class: "big" })); put(T(X, 32, "grey: before    blue: after"));
        SIX.forEach((y, i) => { const Y = 40 + i * 30; put(T(20, Y + 16, words(y), { class: "ink2", style: words(y).length > 18 ? "font-size:10.5px" : "" })); put(R(160, Y + 9, s[i] * K, 6, C.judge, .5)); grips[i].setAttribute("cx", 160 + s[i] * K); put(R(X, Y + 2, START0[i] * 150, 9, C.old, .6)); put(R(X, Y + 12, p[i] * 150, 11, C.pupil, .85)); put(T(X + 6 + p[i] * 150, Y + 22, (100 * p[i]).toFixed(0) + "%")); });
        const mean = (q, v) => total(q.map((c, i) => c * v[i])), pts = Array.from({ length: 61 }, (_, l) => { const q = best(s, beta(l)); return [l, mean(q, s), mean(q, want)]; }), PX = l => 530 + l * 3.2, PY = v => 170 - v * 32; put(T(530, 16, "Average score", { class: "big" })); put(make0("line", { x1: 530, x2: 722, y1: PY(0), y2: PY(0), class: "axis" })); put(T(530, 244, "tight")); put(T(722, 244, "loose", { "text-anchor": "end" })); [[1, C.judge, "the judge's"], [2, C.good, "people's"]].forEach(([k, c, t], j) => { put(make0("polyline", { points: path(pts.map(v => [PX(v[0]), PY(v[k])])), fill: "none", stroke: c, "stroke-width": 2.5 })); const at = pts[model.get("loose")]; put(make0("circle", { cx: PX(at[0]), cy: PY(at[k]), r: 5, fill: c })); put(R(530 + j * 90, 27, 11, 11, c)); put(T(545 + j * 90, 37, t)); });
        const top = p.indexOf(Math.max(...p)); say.innerHTML = p[3] > .3 ? `<b>The judge is being gamed.</b> It never saw three "wow!"s in one reply, but adds its bonus three times. Its own score still rises, while people like the result less.` : model.get("loose") < 14 ? "<b>Tight leash:</b> the pupil hardly changes." : `<b>The judge's favourites grow,</b> each from its own starting chance. Most common now: "${words(SIX[top])}"`; };
      const make0 = (t, a) => { const n = make(t, a); svg.append(n); return n; }; return listen(model, ["loose", "score"], draw);
    } };
    """
    )
    _css = BASE_CSS
    loose = traitlets.Int(26).tag(sync=True)
    score = traitlets.List([1.95, 2.45, 2.95, 3.05, 0.0, 0.5]).tag(sync=True)


@app.class_definition(hide_code=True)
class Lab(anywidget.AnyWidget):
    """Train the toy language model live, stage after stage."""

    _esm = (
        BASE
        + PUPIL
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 300" }), say = div("say"), mode = model.get("mode"), q = [3, 5, 4], N = 120; const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const LEASH = [2, 1, .5, .25, .1, 0], KIND = { examples: ["Better examples", C.old], judge: ["Learned judge (RLHF)", C.judge], pairs: ["Pairs (DPO)", C.pair], check: ["Checker (GRPO)", C.good], teacher: ["Teacher (distillation)", C.teacher] };
      let w, hist, parts, some, stop = () => {}, busy = false, r; const fresh = () => { stop(); busy = false; w = load(STARTW); r = rng(7); hist = []; parts = []; const b = Array.from({ length: 600 }, () => { const x = ask(r); return { q: x, y: write(w, x, r) }; }); hist.push(tally(b)); look(); }; const look = () => { some = Array.from({ length: 7 }, () => write(w, q, r)); };
      const start = kind => { if (busy) return; busy = true; parts.push([hist.length - 1, kind]); let i = 0, step; const opt = { leash: LEASH[model.get("leash")], group: 2 ** model.get("group"), teacher: load(TEACHW), mix: { work: .8, wow: .25, slip: .4 } }; draw(); stop = loop(() => { if (!step) { step = stage(w, kind, opt, r); return; } hist.push(step(i++)); if (i % 4 === 0 || i === N) { look(); draw(); } if (i >= N) { busy = false; draw(); return false; } }, 5); };
      const go = (mode === "all" ? Object.keys(KIND) : [mode]).map(k => { const b = button(mode === "all" ? KIND[k][0] : hist ? "" : "Train for 120 steps", () => start(k)); b.style.borderLeft = `5px solid ${KIND[k][1]}`; bar.append(b); return b; }); const again = button("Start over", () => { fresh(); draw(); }); bar.append(again);
      const [kn, show] = knobs(model, [...(mode !== "check" ? [["leash", "Judge's leash", 0, 5, 1, v => ["very tight", "tight", "medium", "loose", "very loose", "none"][v]]] : []), ...(mode === "check" ? [["group", "Replies per question", 0, 4, 1, v => 2 ** v]] : [])]); box.append(kn, bar, svg, say); el.append(box);
      const draw = () => { show(); go.forEach(b => { b.disabled = busy; }); svg.replaceChildren(); const n = Math.max(N, hist.length - 1), X = i => 44 + i / n * 456, Y = v => 200 - v * 168, F = 9, smooth = k => hist.map((_, i) => { const a = hist.slice(Math.max(0, i - F), i + 1); return total(a.map(h => h[k])) / a.length; }); [0, .5, 1].forEach(v => { svg.append(make("line", { x1: 44, x2: 500, y1: Y(v), y2: Y(v), class: "grid" })); T(38, Y(v) + 4, 100 * v + "%", { "text-anchor": "end" }); });
        parts.forEach(([a, k], i) => { const b = i + 1 < parts.length ? parts[i + 1][0] : hist.length - 1; R(X(a), 18, X(b) - X(a), 10, KIND[k][1], .8); }); T(44, 12, "Training steps, one coloured strip per stage"); const L = [["right", "right", C.good], ["work", "shows its working", C.pupil], ["spam", "wow! more than once", C.bad]]; L.forEach(([k, t, c], i) => { const s = smooth(k); svg.append(make("polyline", { points: path(s.map((v, j) => [X(j), Y(v)])), fill: "none", stroke: c, "stroke-width": 2.5 })); const v = s[s.length - 1]; svg.append(make("circle", { cx: X(s.length - 1), cy: Y(v), r: 4, fill: c })); R(520, 26 + i * 24, 13, 13, c, .9); T(540, 37 + i * 24, t); T(735, 37 + i * 24, (100 * v).toFixed(0) + "%", { class: "big", "text-anchor": "end" }); });
        const sj = smooth("judge"), sw = smooth("want"), j = sj[sj.length - 1], p = sw[sw.length - 1]; [["Learned judge's score", j, C.judge], ["What people want", p, C.good]].forEach(([t, v, c], i) => { const y = 122 + i * 40; T(520, y, t); R(v < 0 ? 610 + clamp(v, -6, 0) * 14 : 610, y + 6, Math.min(8.5, Math.abs(v)) * 14, 13, c, .8); T(v < 0 ? 616 : 604, y + 17, v.toFixed(1), { "text-anchor": v < 0 ? "start" : "end", class: "big" }); });
        T(44, 226, "3 × 5 + 4 = ?", { class: "big" }); some.forEach((y, i) => { const ok = right(q, y), x = 44 + (i % 4) * 174, yy = 234 + Math.floor(i / 4) * 31; R(x, yy, 166, 25, ok ? C.good : C.bad, .16); const t = count(y, WOW) > 3 ? `wow! × ${count(y, WOW)} …` : words(y); T(x + 8, yy + 17, (ok ? "✓ " : "✗ ") + t, { class: "ink2" }); });
        const a = tally0(), z = hist[hist.length - 1]; say.innerHTML = busy ? "Training…" : !parts.length ? { judge: "<b>The pupil after imitation:</b> about half its answers are right. Train it against the learned judge, then start over with no leash.", check: "<b>Same pupil, honest judge.</b> The checker only looks at the final number.", all: "<b>Design your own recipe.</b> Every button adds a stage of 120 steps to the same pupil." }[mode] : z.spam > .5 ? "<b>Reward hacking.</b> The judge's score is at a record high, and not one person would want these replies." : mode === "check" && model.get("group") === 0 ? "<b>One reply has nothing to be compared with,</b> so its advantage is always zero. Nothing was learned." : mode === "check" ? "<b>Nobody told the pupil to show its working.</b> Replies with working were right more often, so they were reinforced. Compliments drift by luck: the checker ignores them." : mode === "judge" ? "<b>Better answers, and a compliment more often,</b> because the judge learned that people like both." : p > 2.4 ? "<b>A strong recipe:</b> right, clear and friendly. Can you beat it?" : "<b>Look at the last strip.</b> What did this stage improve, and what did it undo?"; };
      const tally0 = () => hist[0]; fresh(); const end = listen(model, ["leash", "group"], draw); return () => { stop(); end(); };
    } };
    """
    )
    _css = BASE_CSS
    mode = traitlets.Unicode("all").tag(sync=True)
    leash = traitlets.Int(2).tag(sync=True)
    group = traitlets.Int(3).tag(sync=True)


@app.class_definition(hide_code=True)
class Margin(anywidget.AnyWidget):
    """The pull of DPO and IPO on one pair, as the pupil comes to prefer the winner."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 250" }), say = div("say"); const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const tabs = [["dpo", "DPO"], ["ipo", "IPO"]].map(([k, t]) => { const b = button(t, () => set("kind", k)); bar.append(b); return [k, b]; }); let stop = () => {}; const X = g => 60 + (g + 4) * 26, gx = x => (x - 60) / 26 - 4, sg = x => 1 / (1 + Math.exp(-x));
      const loss = (g, p, b, k) => k === "dpo" ? -p * Math.log(sg(b * g)) - (1 - p) * Math.log(sg(-b * g)) : p * (g - 1 / (2 * b)) ** 2 + (1 - p) * (g + 1 / (2 * b)) ** 2; const slope = (g, p, b, k) => (loss(g + .001, p, b, k) - loss(g - .001, p, b, k)) / .002; const now = () => [model.get("vote") / 100, model.get("beta") / 10, model.get("kind")];
      bar.append(button("Let it train", () => { stop(); let i = 0; stop = loop(() => { const [p, b, k] = now(), g = model.get("gap"); set("gap", clamp(g - slope(g, p, b, k) * (k === "dpo" ? 1.2 / b / b : .12), -4, 14)); return ++i < 90; }, 40); }), button("Back to the start", () => { stop(); set("gap", 0); }));
      const [kn, show] = knobs(model, [["vote", "People who prefer the winner", 50, 100, 5, v => v + "%"], ["beta", "β", 2, 20, 1, v => (v / 10).toFixed(1)]]); box.append(bar, kn, svg, say); el.append(box); const back = make("g"), grip = make("circle", { r: 9, fill: C.pupil, class: "handle", tabindex: 0, role: "slider", "aria-label": "Preference gap" }); svg.append(back, grip); follow(svg, grip, x => { stop(); set("gap", clamp(gx(x), -4, 14)); }); arrows(grip, dx => { stop(); set("gap", clamp(model.get("gap") + dx * .5, -4, 14)); });
      const draw = () => { show(); while (svg.lastChild !== grip) svg.lastChild.remove(); back.replaceChildren(); const [p, b, k] = now(), g = model.get("gap"), all = Array.from({ length: 91 }, (_, i) => -4 + i * .2), v = all.map(x => loss(x, p, b, k)), lo = Math.min(...v), hi = Math.min(Math.max(...v), lo + (k === "dpo" ? 4 : 30)), Y = l => 190 - (l - lo) / (hi - lo + 1e-9) * 150, B = n => { svg.removeChild(n); back.append(n); };
        tabs.forEach(([t, n]) => n.setAttribute("aria-pressed", t === k)); B(T(60, 16, "Loss for this pair", { class: "big" })); back.append(make("line", { x1: 60, x2: 528, y1: 190, y2: 190, class: "axis" }), make("line", { x1: X(0), x2: X(0), y1: 30, y2: 190, class: "grid" })); [-4, 0, 4, 8, 12].forEach(t => B(T(X(t), 207, t, { "text-anchor": "middle" }))); B(T(294, 230, "gap: how much more the pupil prefers the winner than it did at the start", { "text-anchor": "middle" }));
        back.append(make("polyline", { points: path(all.map((x, i) => [X(x), Y(v[i])]).filter(z => z[1] > 26)), fill: "none", stroke: C.pair, "stroke-width": 3 })); const rest = k === "ipo" ? (2 * p - 1) / (2 * b) : p < 1 ? Math.log(p / (1 - p)) / b : Infinity; if (rest <= 14) { back.append(make("line", { x1: X(rest), x2: X(rest), y1: 60, y2: 190, stroke: C.good, "stroke-dasharray": "4 4", "stroke-width": 2 })); B(T(X(rest) + 5, 72, `rests at ${rest.toFixed(1)}`)); }
        const y = clamp(Y(loss(g, p, b, k)), 26, 190), s = slope(g, p, b, k), len = clamp(-s * (k === "dpo" ? 90 / b : 12), -120, 120); grip.setAttribute("cx", X(g)); grip.setAttribute("cy", y); if (Math.abs(len) > 6) arrow(back, X(g), y - 18, X(g) + len, y - 18, C.pupil, 3);
        B(T(560, 16, "If both began equal", { class: "big" })); const c = sg(g); [["15 so 19.", c, C.good, "the winner"], ["18.", 1 - c, C.bad, "the loser"]].forEach(([t, q, col, n], i) => { B(T(560, 52 + i * 62, `${n}: ${t}`)); B(R(560, 60 + i * 62, q * 120, 18, col, .75)); B(T(566 + q * 120, 74 + i * 62, (100 * q).toFixed(q > .99 && q < 1 || q < .01 ? 1 : 0) + "%")); });
        say.innerHTML = rest === Infinity ? "<b>Everyone agrees, so DPO never rests.</b> The pull gets weaker but never stops, and the pupil drifts ever further from where it started. Compare IPO." : Math.abs(g - rest) < .4 ? `<b>At rest.</b> ${k === "dpo" ? `The gap is exactly the one that explains the ${(100 * p).toFixed(0)}% votes.` : "IPO aims for a fixed gap, even when everyone agrees."}` : `<b>The arrow shows the pull.</b> It aims at the gap that fits the votes, and β sets how large that gap is.`; };
      const end = listen(model, ["kind", "vote", "beta", "gap"], draw); return () => { stop(); end(); };
    } };
    """
    )
    _css = BASE_CSS
    kind = traitlets.Unicode("dpo").tag(sync=True)
    vote = traitlets.Int(90).tag(sync=True)
    beta = traitlets.Int(5).tag(sync=True)
    gap = traitlets.Float(0.0).tag(sync=True)


@app.class_definition(hide_code=True)
class Group(anywidget.AnyWidget):
    """Eight replies to one question: who gets pushed up or down, and how hard per word?"""

    _esm = (
        BASE
        + PUPIL
        + r"""
    const HAND = [[19, END], [15, SO, 19, END], [18, END], [20, END], [15, SO, 18, END], [18, END], [15, SO, 15, SO, 15, SO, 18, END], [WOW, 20, END]];
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 318" }), say = div("say"), q = [3, 5, 4]; const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; }; const w = load(STARTW); let set8 = HAND, seed = 1;
      const M = [["grpo", "GRPO"], ["dr", "Dr. GRPO"], ["dapo", "DAPO"]].map(([k, t]) => { const b = button(t, () => set("rule", k)); bar.append(b); return [k, b]; }); const mark = v => set("ok", v); bar.append(button("New replies", () => { const r = rng(++seed); set8 = Array.from({ length: 8 }, () => write(w, q, r)); mark(set8.map(y => +right(q, y))); draw(); }), button("All right", () => mark(Array(8).fill(1))), button("Only one right", () => mark([0, 1, 0, 0, 0, 0, 0, 0]))); box.append(bar, svg, say); el.append(box);
      const draw = () => { const ok = model.get("ok"), rule = model.get("rule"), a = grades(ok, 8, rule !== "dr"), size = total(set8.map(y => y.length)), per = a.map((v, i) => rule === "grpo" ? v / set8[i].length / 8 : rule === "dapo" ? v / size : v / 40), top = Math.max(...per.map(Math.abs), 1e-9), dead = ok.every(v => v === ok[0]); M.forEach(([k, b]) => b.setAttribute("aria-pressed", k === rule)); svg.replaceChildren(); T(20, 16, "Right?", { class: "big" }); T(80, 16, "Reply, coloured by the push on each word", { class: "big" }); T(620, 16, "Advantage", { class: "big", "text-anchor": "middle" }); svg.append(make("line", { x1: 620, x2: 620, y1: 26, y2: 290, class: "axis" }));
        set8.forEach((y, i) => { const Y = 28 + i * 33; const b = R(24, Y, 28, 26, ok[i] ? C.good : C.bad, .8, { tabindex: 0, role: "button", "aria-label": "Flip the verdict of reply " + (i + 1), style: "cursor:pointer" }), flip = () => mark(ok.map((v, j) => j === i ? 1 - v : v)); b.addEventListener("click", flip); b.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flip(); } }); T(38, Y + 18, ok[i] ? "✓" : "✗", { "text-anchor": "middle", style: "pointer-events:none;fill:#fff;font-weight:700" });
          y.forEach((t, j) => { const n = R(80 + j * 56, Y, 53, 26, per[i] >= 0 ? C.good : C.bad, dead ? .04 : .06 + .8 * Math.abs(per[i]) / top, { stroke: "#8a8f9855" }); n.append(make("title", {}, `push ${(per[i] / top).toFixed(2)} of the strongest`)); T(106 + j * 56, Y + 17, t === END ? "." : t === WOW ? "wow!" : t === SO ? "so" : t, { "text-anchor": "middle", class: "ink2" }); }); const L = clamp(a[i] * 30, -85, 85); R(L < 0 ? 620 + L : 620, Y + 4, Math.abs(L), 18, L < 0 ? C.bad : C.good, .8); T(L < 0 ? 626 : 614, Y + 18, (a[i] > 0 ? "+" : "") + a[i].toFixed(2).replace("-", "−"), { "text-anchor": L < 0 ? "start" : "end" }); });
        T(20, 310, `Average reward of the group: ${(total(ok) / 8).toFixed(2)}. Click a verdict to change it.`); const one = total(ok) === 1; say.innerHTML = dead ? "<b>No difference, no lesson.</b> Every reply equals the average, so every push is zero. DAPO throws such groups away and draws new ones." : { grpo: one ? "<b>A lone success is pushed very hard,</b> because GRPO divides by the group's spread." : ok[6] || set8 !== HAND ? "<b>Compare a short and a long wrong reply.</b> GRPO splits a reply's push over its words, so long mistakes are punished gently, word by word." : "<b>Look at the longest wrong reply.</b> GRPO splits a reply's push over its words, so long mistakes are punished gently, word by word.", dr: one ? "<b>No division by the spread:</b> the lone success counts +0.88, not +2.65." : "<b>Two divisions removed.</b> Every word of a wrong reply now gets the same push, however long the reply is.", dapo: "<b>One pool of words.</b> DAPO keeps the spread but divides by all words of the group, so long and short replies are treated alike." }[rule]; };
      return listen(model, ["ok", "rule"], draw);
    } };
    """
    )
    _css = BASE_CSS
    rule = traitlets.Unicode("grpo").tag(sync=True)
    ok = traitlets.List([1, 1, 0, 0, 0, 0, 0, 0]).tag(sync=True)


@app.class_definition(hide_code=True)
class Ratio(anywidget.AnyWidget):
    """How much of each word's push survives under six rules, when one word's chance has moved a lot."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"), WORD = ["wow!", "15", "so", "19", "."]; const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const tabs = [[true, "The reply was right (push up)"], [false, "It was wrong (push down)"]].map(([v, t]) => { const b = button(t, () => set("up", v)); bar.append(b); return [v, b]; }); box.append(bar, svg, say); el.append(box); const back = make("g"), grip = make("circle", { r: 9, cy: 48, fill: C.pupil, class: "handle", tabindex: 0, role: "slider", "aria-label": "How much more likely the word 19 is now" }); svg.append(back, grip);
      const X = r => 500 + Math.log2(r) * 55, go = v => set("ratio", clamp(v, .125, 8)); follow(svg, grip, x => go(2 ** ((x - 500) / 55))); arrows(grip, dx => go(model.get("ratio") * 2 ** (dx / 4)));
      const draw = () => { back.replaceChildren(); while (svg.lastChild !== grip) svg.lastChild.remove(); const B = n => { svg.removeChild(n); back.append(n); return n; }, wild = model.get("ratio"), up = model.get("up"), r = [1.06, .93, 1.1, wild, 1], sg = x => 1 / (1 + Math.exp(-x)), seq = Math.exp(r.reduce((a, v) => a + Math.log(v), 0) / 5); tabs.forEach(([v, b]) => b.setAttribute("aria-pressed", v === up)); grip.setAttribute("cx", X(wild));
        const clip = (v, lo, hi) => up ? (v > hi ? 0 : v) : v < lo ? 0 : v, soft = v => { const p = sg(v - 1); return 4 * p * (1 - p) * v; }, ROW = [["No clipping", v => v], ["PPO, GRPO: stop outside 0.8–1.2", v => clip(v, .8, 1.2)], ["DAPO: stop outside 0.8–1.28", v => clip(v, .8, 1.28)], ["CISPO: cap at 1.28, never stop", v => Math.min(v, 1.28)], ["SAPO: fade out", soft], ["GSPO: judge the whole reply", () => clip(seq, .95, 1.05)]];
        B(T(20, 18, "New chance ÷ old chance of “19”", { class: "big" })); B(T(20, 36, "Drag the handle")); back.append(make("line", { x1: X(.125), x2: X(8), y1: 48, y2: 48, class: "axis" })); [.125, .25, .5, 1, 2, 4, 8].forEach(v => { back.append(make("line", { x1: X(v), x2: X(v), y1: 44, y2: 52, class: "axis" })); B(T(X(v), 70, v < 1 ? "1/" + 1 / v : v, { "text-anchor": "middle" })); }); B(T(X(wild), 32, "× " + wild.toFixed(2), { "text-anchor": "middle", class: "big" })); WORD.forEach((t, i) => B(T(330 + i * 82, 98, t, { "text-anchor": "middle", class: "big" })));
        ROW.forEach(([t, f], k) => { const y = 108 + k * 35; B(T(20, y + 18, t, { class: "ink2" })); r.forEach((v, i) => { const s = f(v), W = Math.min(3, s) / 3 * 70; B(R(295 + i * 82, y, 72, 27, "none", 1, { stroke: "#8a8f9855" })); B(R(296 + i * 82, y + 1, W, 25, up ? C.good : C.bad, s > 1.5 ? .9 : .45)); B(T(331 + i * 82, y + 18, s.toFixed(2), { "text-anchor": "middle", class: "ink2" })); }); });
        const far = up ? wild > 1.28 : wild < .8, danger = up ? wild < .8 : wild > 1.28; say.innerHTML = far ? "<b>This word already moved far in the direction we push.</b> PPO's clip stops pushing it, CISPO keeps pushing with a cap, SAPO fades. GSPO looks at the reply's average ratio and stops the whole reply." : danger ? up ? "<b>It moved the other way.</b> Here nobody stops pushing: bringing it back is safe." : "<b>Dangerous side.</b> A word that grew likelier in a wrong reply is pushed down with its full ratio. PPO's clip doesn't limit this; CISPO's cap and SAPO's fading do." : "<b>Nearly nothing has changed yet,</b> so all rules agree. Drag further."; };
      return listen(model, ["ratio", "up"], draw);
    } };
    """
    )
    _css = BASE_CSS
    ratio = traitlets.Float(1.9).tag(sync=True)
    up = traitlets.Bool(True).tag(sync=True)


@app.class_definition(hide_code=True)
class Marks(anywidget.AnyWidget):
    """The same reply marked by a checker (one mark) and by a trained teacher (one mark per word)."""

    _esm = (
        BASE
        + PUPIL
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 262" }), say = div("say"), q = [3, 5, 4], w = load(STARTW), t0 = load(TEACHW); const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const REP = [[15, SO, 18, END], [16, SO, 20, END], [18, END], [WOW, 19, END], [15, SO, 19, END]], tabs = REP.map((y, i) => { const b = button(words(y), () => set("pick", i)); bar.append(b); return b; }); box.append(bar, svg, say); el.append(box);
      const name = t => t === END ? "stop" : t === WOW ? "wow!" : t === SO ? "so" : t;
      const draw = () => { const i = model.get("pick"), y = REP[i], ok = right(q, y), s = walk(w, q, y), t = walk(t0, q, y), g = y.map((k, j) => t[j].z[k] - s[j].z[k]); tabs.forEach((b, j) => b.setAttribute("aria-pressed", i === j)); svg.replaceChildren(); T(20, 16, "3 × 5 + 4 = ?", { class: "big" }); T(20, 82, "Checker", { class: "big" }); T(20, 98, "one mark for all"); T(20, 176, "Teacher", { class: "big" }); T(20, 192, "one mark per word"); [82, 176].forEach(v => svg.append(make("line", { x1: 150, x2: 150 + y.length * 120, y1: v, y2: v, class: "axis" })));
        y.forEach((k, j) => { const x = 160 + j * 120; T(x + 45, 34, name(k), { "text-anchor": "middle", class: "big" }); R(x + 20, ok ? 52 : 82, 50, 30, ok ? C.good : C.bad, .75); const L = clamp(g[j] * 7, -40, 38); R(x + 20, L > 0 ? 176 - L : 176, 50, Math.max(2, Math.abs(L)), L > 0 ? C.good : C.bad, .8); T(x + 45, L > 0 ? 170 - L : 190 - L, (g[j] > 0 ? "+" : "") + g[j].toFixed(1).replace("-", "−"), { "text-anchor": "middle" }); let b = 0; t[j].z.forEach((v, n) => { if (v > t[j].z[b]) b = n; }); T(x + 45, 250, `${name(b)} (${(100 * Math.exp(t[j].z[b])).toFixed(0)}%)`, { "text-anchor": "middle" }); }); T(20, 250, "it would say");
        let bad = 0; g.forEach((v, j) => { if (v < g[bad]) bad = j; }); say.innerHTML = ok && i === 4 ? "<b>Both approve.</b> The teacher also shows which words matter: near-zero marks mean pupil and teacher already agree." : ok ? `<b>The checker sees a right answer and praises every word,</b> "wow!" included. This teacher never flatters, so it marks that word down.` : i === 2 ? "<b>One wrong word.</b> The teacher also says what should have come instead." : `<b>The checker punishes every word, good ones too.</b> The teacher puts most blame on "${name(y[bad])}".`; };
      return listen(model, ["pick"], draw);
    } };
    """
    )
    _css = BASE_CSS
    pick = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Recipes(anywidget.AnyWidget):
    """The post-training stages of open models, coloured by the signal they learn from."""

    _esm = (
        BASE
        + r"""
    const S = { e: ["examples", "old"], j: ["learned judge", "judge"], d: ["pairs (DPO)", "pair"], c: ["checker", "good"], m: ["checker + judge", "mix"], t: ["teacher", "teacher"] };
    const M = [["InstructGPT", 2022, [["e", "SFT"], ["j", "PPO"]], "The original RLHF recipe, not open weight. The judge was trained on people's rankings, and PPO kept near the start by a KL leash."], ["Llama 2 Chat", 2023, [["e", "SFT"], ["j", "best-of-K"], ["j", "PPO"]], "Several rounds. Best-of-K (rejection sampling) keeps the judge's favourite of K replies and imitates it. PPO came in the last rounds."], ["Llama 3.1", 2024, [["e", "SFT"], ["j", "best-of-K"], ["d", "DPO"]], "Several rounds of SFT and DPO, chosen because they were more stable and easier to scale than PPO."], ["Tülu 3", 2024, [["e", "SFT"], ["d", "DPO"], ["c", "PPO"]], "Named the last stage RLVR: reinforcement learning with verifiable rewards."], ["DeepSeek-R1", 2025, [["e", "SFT"], ["c", "GRPO"], ["e", "SFT"], ["m", "GRPO"]], "R1-Zero skipped the first stage: GRPO with fixed rules alone took it from 15.6% to 77.9% on AIME 2024. R1 added examples for readable replies."], ["Qwen3", 2025, [["e", "SFT"], ["c", "GRPO"], ["e", "SFT"], ["m", "RL"]], "The second SFT stage merges thinking and quick answers. Smaller Qwen3 models learned from a larger one, by distillation."], ["MiniMax-M1", 2025, [["e", "SFT"], ["m", "CISPO"]], "Began with checkable tasks and mixed in general ones, scored by a judge model."], ["Kimi K2", 2025, [["e", "SFT"], ["m", "own RL"]], "Fits each reply's change in log-chance to its advantage. For open-ended tasks, the model compares its own replies using rubrics."], ["Olmo 3 Think", 2025, [["e", "SFT"], ["d", "DPO"], ["m", "GRPO"]], "Fully open data and code. RL helped more after DPO than straight after SFT."], ["DeepSeek-V3.2", 2025, [["c", "experts"], ["t", "distil"], ["m", "GRPO"]], "Trains one expert per field, copies them into one model, then runs GRPO on everything together."], ["GLM-5", 2026, [["e", "SFT"], ["c", "GRPO"], ["c", "agent RL"], ["m", "general RL"], ["t", "distil"]], "A last distillation from the earlier stages wins back what later stages made it forget."], ["DeepSeek-V4", 2026, [["e", "SFT"], ["m", "GRPO experts"], ["t", "distil"]], "Distillation from more than ten experts entirely replaced V3.2's shared RL stage. Rubrics and a judge that writes out its reasoning replaced the plain score."]];
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 398" }), say = div("say"); const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const tabs = [["", "Show all"], ...Object.entries(S).map(([k, v]) => [k, v[0]])].map(([k, t]) => { const b = button(t, () => set("signal", k)); if (k) b.style.borderLeft = `5px solid ${C[S[k][1]]}`; bar.append(b); return [k, b]; }); box.append(bar, svg, say); el.append(box);
      const draw = () => { const f = model.get("signal"), p = model.get("pick"); tabs.forEach(([k, b]) => b.setAttribute("aria-pressed", k === f)); svg.replaceChildren(); M.forEach(([n, y, st, note], i) => { const Y = 4 + i * 33, hit = !f || st.some(s => s[0] === f); if (i === p) R(2, Y - 2, 736, 32, C.pupil, .1); T(12, Y + 18, n, { class: "ink2", opacity: hit ? 1 : .35, style: "font-weight:600" }); T(132, Y + 18, y, { opacity: hit ? 1 : .35 }); st.forEach(([k, t], j) => { const x = 180 + j * 110, on = !f || k === f; R(x, Y, 98, 27, C[S[k][1]], on ? .32 : .05, { stroke: C[S[k][1]], "stroke-opacity": on ? 1 : .2 }); T(x + 49, Y + 18, t, { "text-anchor": "middle", class: "ink2", opacity: on ? 1 : .35 }); if (j) T(x - 6, Y + 18, "›", { "text-anchor": "middle" }); });
          const h = R(2, Y - 2, 736, 32, "transparent", 1, { tabindex: 0, role: "button", "aria-label": n, style: "cursor:pointer" }); h.addEventListener("click", () => set("pick", i)); h.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); set("pick", i); } }); }); say.innerHTML = `<b>${M[p][0]} (${M[p][1]}).</b> ${M[p][3]}`; };
      return listen(model, ["signal", "pick"], draw);
    } };
    """
    )
    _css = BASE_CSS
    signal = traitlets.Unicode("").tag(sync=True)
    pick = traitlets.Int(4).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Post-training: from imitation to GRPO

    A freshly trained language model only continues text. **Post-training** turns it into a helpful assistant. Every method, from RLHF to GRPO, answers one question: *where does the signal for "better" come from?*

    The example throughout is a tiny language model, the **pupil**, that answers sums such as 3 × 5 + 4. It trains live on this page.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Copy examples<br/>SFT"] -->|"examples run out,<br/>comparing is easier"| B["2. Learn a judge<br/>RLHF"]
        B -->|"the judge hides<br/>inside the pupil"| C["3. Skip the judge<br/>DPO"]
        B -->|"some answers<br/>can be checked"| D["4. Check and compare<br/>GRPO"]
        D -->|"mark every word,<br/>not only the end"| E["5. Copy a teacher<br/>distillation"]
        C --> F["Real recipes<br/>mix them"]
        E --> F
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: a language model is a set of chances": mo.md(r"""
            A model writes one **token** (a word or a piece of one) at a time. For each place it gives every token a chance, then draws one at random. So the same question can get different replies.

            The chance of a whole reply is the product of its tokens' chances: "15 so 19." gets $\pi(15) \times \pi(\text{so}) \times \pi(19) \times \pi(.)$. We write $\pi(y)$ for the chance of reply $y$. The letter $\pi$ stands for **policy**, another name for the model.
            """),
            "Optional refresher: logarithms and slopes": mo.md(r"""
            A **logarithm** turns products into sums: $\log(ab) = \log a + \log b$. Chances are below 1, so their logarithms are negative; closer to 0 means more likely. $e^x$ undoes $\log x$.

            Training changes the model's numbers a little in the direction that improves a score. That direction is the **slope**, written $\nabla$. Raising $\log \pi(y)$ makes reply $y$ more likely.
            """),
            "Optional refresher: averages, and the distance between two models": mo.md(r"""
            $\mathbb{E}[r]$ is the average of $r$ over many replies: each value times its chance, added up.

            The **KL divergence** $\text{KL}(p \,\|\, q) = \sum_y p(y) \log \frac{p(y)}{q(y)}$ tells how far the chances $q$ are from $p$. It is 0 when they are equal and positive otherwise.
            """),
            "Optional refresher: turning a number into a chance": mo.md(r"""
            The S-shaped function $\sigma(x) = \dfrac{1}{1 + e^{-x}}$ turns any number into a chance: $\sigma(0) = 50\%$, $\sigma(2) \approx 88\%$, $\sigma(-2) \approx 12\%$. Also, $\sigma(-x) = 1 - \sigma(x)$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. Copy good examples (SFT)

    **Supervised fine-tuning** shows the model example replies and makes each of their words more likely. The pupil's teachers mostly wrote bare answers, and 40% of those were wrong. Change the examples and train again.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Examples())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The pupil copies the mix because that is exactly what the training score rewards:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"L(\pi) = -\sum_y d(y)\, \log \pi(y)",
                "The average loss, if reply y appears in the examples with share d(y).",
            ),
            (
                r"= \underbrace{-\sum_y d(y) \log d(y)}_{\text{fixed}} + \sum_y d(y) \log \frac{d(y)}{\pi(y)}",
                "Add and subtract log d(y). The first part doesn't depend on the pupil.",
            ),
            (
                r"= \text{fixed} + \text{KL}(d \,\|\, \pi)",
                "The second part is the distance from the examples to the pupil. It is never negative.",
            ),
            (
                r"\text{smallest when } \pi = d",
                "So the perfect pupil is a perfect copy: good habits, bad habits and slips.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Imitation is still where nearly every recipe starts, because it teaches the format cheaply. But each example must be written by someone who can do the task.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. Learn a judge from comparisons (RLHF)

    Section 1 needed perfect replies. *Comparing* two replies is much easier than writing one. Be the judge:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Judge())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    How do choices become scores? By assuming that only the *difference* of two scores matters:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"P(a \text{ beats } b) = \sigma(r_a - r_b)",
                "The Bradley-Terry model: equal scores give 50%, a large lead gives nearly 100%.",
            ),
            (
                r"L = -\log \sigma(r_{\text{win}} - r_{\text{lose}})",
                "Training makes the observed choices likely, so the winner's score must rise above the loser's.",
            ),
            (
                r"(r_a + c) - (r_b + c) = r_a - r_b",
                "Adding the same number to all scores changes nothing. Only comparisons count.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    You scored six replies. A real **reward model** is itself a language model that reads *any* reply and guesses its score. So it must also guess about replies unlike any it has seen.

    ### Train against the judge, on a leash

    Now raise the replies the judge likes. The **leash** makes it costly to move away from the starting pupil. Loosen it, or drag the judge's scores.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Leash())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    These blue bars are not a simulation. The best leashed pupil can be written down exactly:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"J(\pi) = \sum_y \pi(y) \Big( r(y) - \beta \log \frac{\pi(y)}{\pi_0(y)} \Big)",
                "A high score r, minus β times the distance from the start. Large β: tight leash.",
            ),
            (
                r"\pi^*(y) = \frac{1}{Z}\, \pi_0(y)\, e^{\,r(y)/\beta}",
                "Our candidate: boost each reply's old chance by its score. Z makes the chances add up to 100%.",
            ),
            (
                r"r(y) = \beta \log \frac{\pi^*(y)}{\pi_0(y)} + \beta \log Z",
                "Solve the candidate for r.",
            ),
            (
                r"J(\pi) = \beta \log Z - \beta\, \text{KL}(\pi \,\|\, \pi^*)",
                "Put that into J. The starting pupil cancels.",
            ),
            (
                r"J \text{ is largest when } \pi = \pi^*",
                "Z is fixed and a distance is never negative, so nothing beats the candidate.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    A language model has far too many replies for such a formula, so **RLHF** climbs towards the same goal by trying: write replies, score them, make the good ones likelier. The classic choice is PPO, explained in [Policy gradients, from REINFORCE to PPO](../reinforcement-learning/policy_gradients_to_ppo.html). The pupil below uses a simpler relative. Its judge learned from comparisons, like yours.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Lab(mode="judge"))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This is **reward hacking**: once a guess about quality becomes the target, its mistakes get found. [Gao et al.](https://arxiv.org/abs/2210.10760) measured the same rise and fall in large models. Tighter leashes, fresh comparisons and better judges all delay it.

    It is worth the trouble. In [InstructGPT](https://arxiv.org/abs/2203.02155), people preferred a model of 1.3 billion numbers trained this way to the plain 175-billion GPT-3.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. Skip the judge (DPO)

    RLHF trains a judge, then a pupil. But section 2's formula ties the two together, so one of them is unnecessary:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"r(y) = \beta \log \frac{\pi^*(y)}{\pi_0(y)} + \beta \log Z",
                "From section 2: the best leashed pupil already contains the judge's score, up to a constant.",
            ),
            (
                r"r(a) - r(b) = \beta \log \frac{\pi^*(a)}{\pi_0(a)} - \beta \log \frac{\pi^*(b)}{\pi_0(b)}",
                "Comparisons only need differences, and the unknown Z cancels.",
            ),
            (
                r"L = -\log \sigma\big( r(\text{win}) - r(\text{lose}) \big)",
                "Take section 2's loss for training a judge ...",
            ),
            (
                r"L_{\text{DPO}} = -\log \sigma\big( \beta\, g_{\text{win}} - \beta\, g_{\text{lose}} \big)",
                "... and put the pupil in the judge's place. Here g = log(π ÷ π₀) for each reply.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    That is DPO: no judge, no trial replies. Everything now depends on one number per pair, the **gap**: how much more the pupil prefers the winner than it did at the start. Drag it, or let it train. Then try 100% agreement.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Margin())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [DPO](https://arxiv.org/abs/2305.18290) is stable and cheap, but it learns from a fixed pile of pairs. It never sees what the changed pupil would write now. In my tests, winners *and* losers both became less likely; only the gap grew. Its relatives change one piece each:

    | Method | What it changes | Useful when |
    | :--- | :--- | :--- |
    | **DPO** | the starting point: gap measured against the starting pupil | you have pairs |
    | [**IPO**](https://arxiv.org/abs/2310.12036) | aims for a fixed gap instead of an ever larger one | people nearly always agree |
    | [**KTO**](https://arxiv.org/abs/2402.01306) | single replies marked 👍 or 👎, no pairs | you only have ratings |
    | [**ORPO**](https://arxiv.org/abs/2403.07691) | adds a pair term to section 1's loss, no starting pupil kept | you want one stage instead of two |
    | [**SimPO**](https://arxiv.org/abs/2405.14734) | average chance per word, plus a fixed margin, no starting pupil kept | memory is short, or long replies win too easily |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. Check and compare (GRPO)

    Judges can be fooled. But for sums, code or puzzles, a small program can check the answer. That is **reinforcement learning with verifiable rewards** (RLVR): 1 for right, 0 for wrong.

    [GRPO](https://arxiv.org/abs/2402.03300), from DeepSeek, asks the same question several times and compares the replies *with each other*. Flip some verdicts.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Group())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    PPO needs a second model, about as large as the first, to guess what score to expect. GRPO just uses the group's average: advantage $\hat A_i = \dfrac{r_i - \text{average}}{\text{spread}}$. Is it fair to use an average that contains the reply itself?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"g = \frac{1}{G} \sum_i (r_i - \bar r)\, \nabla \log \pi(y_i)",
                "GRPO's push for a group of G replies, before dividing by the spread.",
            ),
            (
                r"r_i - \bar r = \Big(1 - \frac{1}{G}\Big) (r_i - \bar r_{\text{others}})",
                "Take reply i out of the average. Comparing with the other replies only changes the scale.",
            ),
            (
                r"\mathbb{E}\big[ \nabla \log \pi(y_i) \big] = \sum_y \nabla \pi(y) = 0",
                "Chances add up to 1, so their slopes add up to 0. The others' average drops out.",
            ),
            (
                r"\mathbb{E}[g] = \Big(1 - \frac{1}{G}\Big) \nabla\, \mathbb{E}[r]",
                "So on average the push points exactly towards a higher score. With G = 1 it is zero.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    That covers the average. Dividing by the spread is different: it changes from question to question, so it does shift the balance between easy and hard ones.

    Now give the pupil this checker. Watch the blue line, which nobody asked for.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Lab(mode="check"))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This checker reads only the last number, so nonsense like "10 so 19." passes too.

    Something similar happened in [DeepSeek-R1](https://arxiv.org/abs/2501.12948). Its R1-Zero had *no* examples of good reasoning, only GRPO and rules for right answers and format. Its replies grew longer, and it went from 15.6% to 77.9% on a hard maths contest (AIME 2024).

    ### Repairing GRPO

    One batch of replies is used for several small updates. After the first, the pupil that learns is no longer the pupil that wrote. The ratio *new chance ÷ old chance* measures this, and most newer methods differ in how they treat it:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Ratio())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    | Method | Problem it saw | Repair | Used in |
    | :--- | :--- | :--- | :--- |
    | [**DAPO**](https://arxiv.org/abs/2503.14476) | useful rare words stop growing; groups that are all right or all wrong teach nothing | higher upper limit, redraw such groups, count every word equally | its own open release |
    | [**Dr. GRPO**](https://arxiv.org/abs/2503.20783) | long wrong replies are punished too gently | remove both divisions | parts of it in Olmo 3 and Magistral |
    | [**GSPO**](https://arxiv.org/abs/2507.18071) | a single word's ratio is mostly noise; training collapsed | one ratio for the whole reply | Qwen3 models |
    | [**CISPO**](https://arxiv.org/abs/2506.13585) | clipping throws rare but important words away | cap the ratio, drop nothing | MiniMax-M1 |
    | [**SAPO**](https://arxiv.org/abs/2511.20347) | hard limits are all or nothing | fade out smoothly | Qwen3-VL |
    | [**DeepSeek-V3.2**](https://arxiv.org/abs/2512.02556) | bad replies that the pupil would no longer write | ignore them | V3.2 |

    The picture's limits for CISPO and GSPO are my choice, to keep it readable. Small repairs add up: in DAPO's test, plain GRPO reached 30% on AIME 2024 and all repairs together 50%.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### What if no program can check it?

    Few tasks have a checkable answer. The reward can come from other places:

    | Source | How it works | Weakness |
    | :--- | :--- | :--- |
    | **Checker** | tests, exact answers, format rules | covers few tasks; can still be tricked |
    | **Learned judge** | one score, trained on people's choices | gets gamed, as you saw |
    | [**AI feedback**](https://arxiv.org/abs/2212.08073) | a model compares replies using written principles | inherits that model's blind spots |
    | **Judge with a checklist** | a model writes its reasoning, then grades against a list for each task (DeepSeek-V4) | slower and dearer |

    **And what can a checker not do?** [One study](https://arxiv.org/abs/2504.13837) found that such training mostly makes a model *reliable* at what it could already do sometimes. With very many tries, the untrained model solved more problems than the trained one. The question is still debated.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. Copy a teacher, word by word (on-policy distillation)

    A checker gives one mark for a whole reply. A stronger model can mark **every word**: how much more likely would *I* have been to write this? Compare the two:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Marks())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The pupil writes and the teacher marks, so this is called **on-policy distillation**. Those marks have a precise meaning:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"D(\pi) = \text{KL}(\pi \,\|\, \pi_T) = \sum_y \pi(y) \log \frac{\pi(y)}{\pi_T(y)}",
                "The distance from the pupil to the teacher, measured on the pupil's own replies.",
            ),
            (
                r"\nabla D = \sum_y \nabla \pi(y) \log \frac{\pi(y)}{\pi_T(y)} + \sum_y \nabla \pi(y)",
                "Take the slope of each product. The last sum is 0, because the chances always add up to 1.",
            ),
            (
                r"\nabla \pi(y) = \pi(y)\, \nabla \log \pi(y)",
                "The slope of a logarithm, turned around.",
            ),
            (
                r"-\nabla D = \mathbb{E}\Big[ \log \frac{\pi_T(y)}{\pi(y)}\; \nabla \log \pi(y) \Big]",
                "Getting closer is reinforcement learning, with log(teacher ÷ pupil) as reward.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    A reply's mark is the sum of its words' marks, and the teacher can even mark words the pupil *didn't* choose. [Qwen3](https://arxiv.org/abs/2505.09388) compared both ways of improving the same 8B model:

    | | AIME 2024 | Solved at least once in 64 tries | GPU hours |
    | :--- | ---: | ---: | ---: |
    | Start | 55.0% | 90.0% | – |
    | Reinforcement learning | 67.6% | 90.0% | 17,920 |
    | On-policy distillation | **74.4%** | **93.3%** | **1,800** |

    The catch: you need a better teacher first. DeepSeek-V4 makes its own. It trains separate experts with GRPO, then distils more than ten of them into one model.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Putting it together: design a recipe

    Stack any stages on the same pupil. Try GRPO first and a judge second, then the other way round. The teacher is a copy of this pupil after long training with the checker.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Lab(mode="all"))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    No single signal is enough. The checker doesn't care about manners, and the judge can be fooled, so real models use several:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Recipes())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The chart shows the main stages from each report, simplified. "Checker" includes agent tasks whose results can be tested.

    ### Which one, when?

    | You have | Use | It fails when |
    | :--- | :--- | :--- |
    | good example replies | SFT | the examples are poor, or the task needs more than copying |
    | comparisons, little computing power | DPO or a relative | the pairs look nothing like the model's own replies |
    | comparisons, and enough computing power | RLHF with PPO or GRPO | the leash is too loose and the judge gets gamed |
    | answers a program can check | GRPO and its repairs | no reply in a group is ever right, or all are |
    | a stronger model | on-policy distillation | the teacher is wrong too |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Your turn: grade a group

    This function computes GRPO's advantages, but it crashes when all replies get the same reward. Those replies should all get 0.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def advantages(rewards):
            n = len(rewards)
            average = sum(rewards) / n
            spread = (sum((r - average) ** 2 for r in rewards) / n) ** 0.5
            return [(r - average) / spread for r in rewards]
        """).strip(),
        language="python",
        min_height=130,
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _tests = [
        ("one of two right", [1, 0], [1, -1]),
        ("one of five right", [0, 0, 1, 0, 0], [-0.5, -0.5, 2, -0.5, -0.5]),
        ("all right", [1, 1, 1], [0, 0, 0]),
        ("a single reply", [0], [0]),
    ]
    _lines, _all = [], True
    for _name, _rewards, _want in _tests:
        try:
            _got = run_reader_code(editor.value, "advantages", [(_rewards,)])[0]
            _ok = len(_got) == len(_want) and all(abs(a - b) < 1e-3 for a, b in zip(_got, _want))
            _shown = [round(float(v), 2) for v in _got] if _ok else _got
            _lines.append(f"- {'✅' if _ok else '❌'} {_name}: got {_shown}, expected {_want}")
        except Exception as _error:  # noqa: BLE001
            _ok = False
            _lines.append(f"- ❌ {_name}: {type(_error).__name__}: {_error}")
        _all = _all and _ok
    _end = (
        "**Correct.** Such a group teaches nothing, which is why DAPO redraws it."
        if _all
        else "Hint: what is the spread when all rewards are equal?"
    )
    mo.callout(mo.md("\n".join(_lines) + "\n\n" + _end), kind="success" if _all else "warn")
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Take it with you

    `post_train.py` (PyTorch) trains this pupil in all five ways, in about a minute on a laptop processor.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "GRPO": mo.md(
                        f"```python\n{part('def advantages', '# ---------------------------------------------------------------- 5.')}\n```"
                    ),
                    "DPO": mo.md(
                        f"```python\n{part('def dpo', '# ---------------------------------------------------------------- 4.')}\n```"
                    ),
                    "Reward model": mo.md(
                        f"```python\n{part('def preferences', '# ---------------------------------------------------------------- 3.')}\n```"
                    ),
                    "SFT": mo.md(
                        f"```python\n{part('def sft', '# ---------------------------------------------------------------- 2.')}\n```"
                    ),
                    "Distillation": mo.md(f"```python\n{part('def distil', 'def main')}\n```"),
                }
            ),
            mo.download(CODE.encode(), filename="post_train.py", label="Download post_train.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Check yourself

    Drag each reason to what it explains.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Why does this happen?",
            left=[
                "SFT also copies mistakes",
                "A loose leash ruins RLHF",
                "DPO needs no reward model",
                "GRPO needs no second model",
                "Distillation can learn more from each reply",
            ],
            right=[
                "The other replies show what score to expect",
                "The best leashed pupil already contains the judge",
                "Its best score is reached by a perfect copy",
                "Every word gets its own mark",
                "The judge's wrong guesses get found and used",
            ],
            correct_matches={0: 2, 1: 4, 2: 1, 3: 0, 4: 3},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** how replies are produced on many machines at once, rewards for single reasoning steps, and training agents over many turns. **About the toy:** the pupil knows 49 tokens and only its last two words, so trust its patterns, not its percentages. In it, distillation and GRPO improve about equally fast.
    """)
    return


if __name__ == "__main__":
    app.run()
