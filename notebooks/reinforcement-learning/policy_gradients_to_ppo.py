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
# ]
#
# [tool.curriculum]
# title = "Policy gradients, from REINFORCE to PPO"
# summary = "Teach a stone to stop at a cliff edge: pull a policy by hand, be its critic, put it on a leash, then train a real PPO and switch its tricks off one by one."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Policy gradients, from REINFORCE to PPO")

with app.setup:
    import html
    import sys
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from marimo_learn import ConceptMapWidget, MatchingWidget

    # One meaning per colour, everywhere: blue = the policy (and safe updates), gold = updates without a leash,
    # purple = the critic, teal = better than expected, red = worse than expected, grey = the old policy.
    POLICY, PLAIN, CRITIC, GOOD, BAD, OLD = ("#2f7fe0", "#c79200", "#8e2f9e", "#15a88a", "#e0442e", "#8a8f98")

    # Shared by the custom widgets.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { pi: "#2f7fe0", plain: "#c79200", critic: "#a44bb3", good: "#15a88a", bad: "#e0442e", old: "#8a8f98" };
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

    # The one-push game: where the stone stops, and what that pays. Closed forms for a bell-shaped policy.
    ICE = r"""
    const TOP = 14;
    const pdf = z => Math.exp(-z * z / 2) / 2.5066282746;
    const cdf = z => { const t = 1 / (1 + .2316419 * Math.abs(z)), p = pdf(z) * t * (.31938153 + t * (-.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return z > 0 ? 1 - p : p; };
    const PAY = {
      cliff: { r: a => a < 0 ? 0 : a <= 10 ? a / 10 : -1,
        J: (m, s) => { const a = -m / s, b = (10 - m) / s; return (m * (cdf(b) - cdf(a)) - s * (pdf(b) - pdf(a))) / 10 - (1 - cdf(b)); } },
      two: { r: a => .5 * Math.exp(-((a - 3) ** 2)) + Math.exp(-((a - 9) ** 2)),
        J: (m, s) => { const v = .5 + s * s, k = Math.sqrt(.5 / v); return k * (.5 * Math.exp(-((m - 3) ** 2) / 2 / v) + Math.exp(-((m - 9) ** 2) / 2 / v)); } },
      hidden: { r: a => a >= 8.5 && a <= 9.5 ? 1 : 0, J: (m, s) => cdf((9.5 - m) / s) - cdf((8.5 - m) / s) },
    };
    const kl = (m, s, m2, s2) => Math.log(s2 / s) + (s * s + (m - m2) ** 2) / (2 * s2 * s2) - .5;
    """

    # A small but complete PPO, used by the lab in section 6 and by the ablation shown there.
    LAB = r"""
    const EDGE = 10, LIMIT = 40;
    const slide = (x, v, push) => { v = 0.8 * v + 0.5 * Math.max(-1, Math.min(1, push)); x = x + v;
      if (x < 0) { x = 0; v = 0; }
      return x > EDGE ? [x, v, -10, true] : [x, v, x / EDGE, false]; };
    const net = (sizes, last, ortho, r) => { const L = [];
      for (let k = 0; k + 1 < sizes.length; k++) { const n = sizes[k], m = sizes[k + 1], end = k + 2 === sizes.length, W = new Float64Array(m * n);
        const rows = []; for (let i = 0; i < m; i++) rows.push(Float64Array.from({ length: n }, r.n));
        if (ortho) { const gs = (vs) => { for (let i = 0; i < vs.length; i++) { for (let j = 0; j < i; j++) { let d = 0; for (let c = 0; c < vs[i].length; c++) d += vs[i][c] * vs[j][c]; for (let c = 0; c < vs[i].length; c++) vs[i][c] -= d * vs[j][c]; }
            const q = Math.hypot(...vs[i]) || 1; for (let c = 0; c < vs[i].length; c++) vs[i][c] /= q; } };
          if (m <= n) gs(rows); else { const cols = Array.from({ length: n }, (_, j) => Float64Array.from(rows, w => w[j])); gs(cols); for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) rows[i][j] = cols[j][i]; } }
        const g = end ? last : ortho ? Math.SQRT2 : 1 / Math.sqrt(n), h = end && !ortho ? last / Math.sqrt(n) : g;
        for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) W[i * n + j] = rows[i][j] * h;
        L.push({ W, b: new Float64Array(m), gW: new Float64Array(m * n), gb: new Float64Array(m), n, m }); }
      return L; };
    const run = (L, x) => { const a = [x]; L.forEach((l, k) => { const o = new Float64Array(l.m); for (let i = 0; i < l.m; i++) { let s = l.b[i]; for (let j = 0; j < l.n; j++) s += l.W[i * l.n + j] * a[k][j]; o[i] = k + 1 < L.length ? Math.tanh(s) : s; } a.push(o); }); return a; };
    const back = (L, a, g) => { for (let k = L.length - 1; k >= 0; k--) { const l = L[k], x = a[k], h = new Float64Array(l.n);
        for (let i = 0; i < l.m; i++) { const d = g[i]; l.gb[i] += d; for (let j = 0; j < l.n; j++) { l.gW[i * l.n + j] += d * x[j]; h[j] += d * l.W[i * l.n + j]; } }
        if (k) for (let j = 0; j < l.n; j++) h[j] *= 1 - x[j] * x[j]; g = h; } };
    const TRICKS = { critic: 1, gae: 1, advnorm: 1, clip: 1, obsnorm: 1, rewscale: 1, smallinit: 1, ortho: 1, anneal: 1, gradclip: 1, kstop: 0, entropy: 0, vclip: 0, timeout: 1 };
    const HYPER = { N: 16, T: 32, K: 10, MB: 64, lr: 3e-3, eps: 0.2, gamma: 0.97, lam: 0.95, iters: 60, H: 16 };
    const start = (tricks, seed, hyper = {}) => { const o = { ...TRICKS, ...tricks }, h = { ...HYPER, ...hyper }, r = rng(seed + 1);
      const pi = net([2, h.H, h.H, 1], o.smallinit ? 0.01 : 1, o.ortho, r), vf = net([2, h.H, h.H, 1], 1, o.ortho, r), ls = { W: new Float64Array([Math.log(0.6)]), gW: new Float64Array(1), b: new Float64Array(0), gb: new Float64Array(0) };
      const S = { o, h, r, pi, vf, ls, it: 0, log: [], envs: Array.from({ length: h.N }, () => ({ x: 0, v: 0, t: 0, sum: 0, disc: 0 })), done: [], ob: { m: [0, 0], s: [0, 0], n: 1e-4 }, rw: { m: 0, s: 0, n: 1e-4 }, tick: 0 };
      [pi, vf, [ls]].forEach(L => L.forEach(l => { l.p = [[l.W, l.gW], [l.b, l.gb]].map(([w, g]) => [w, g, new Float64Array(w.length), new Float64Array(w.length)]); }));
      return S; };
    const see = (S, e) => { const raw = [e.x * 100, e.v]; if (!S.o.obsnorm) return raw; return raw.map((z, i) => Math.max(-10, Math.min(10, (z - S.ob.m[i]) / Math.sqrt(S.ob.s[i] / S.ob.n + 1e-8)))); };
    const note = (S, e) => { [e.x * 100, e.v].forEach((z, i) => { if (!i) S.ob.n++; const d = z - S.ob.m[i]; S.ob.m[i] += d / S.ob.n; S.ob.s[i] += d * (z - S.ob.m[i]); }); };
    const adam = (S, group, lr, cap) => { let q = 0; group.forEach(L => L.forEach(l => l.p.forEach(([, g]) => { for (const a of g) q += a * a; }))); q = Math.sqrt(q);
      const c = cap && q > cap ? cap / q : 1, t = S.tick; group.forEach(L => L.forEach(l => l.p.forEach(([w, g, m, v]) => { for (let i = 0; i < w.length; i++) { const d = g[i] * c; m[i] += 0.1 * (d - m[i]); v[i] += 0.001 * (d * d - v[i]);
        w[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (Math.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-5); g[i] = 0; } }))); };
    const LOG2PI = Math.log(2 * Math.PI);
    const step = S => { const { o, h, r } = S, D = [], lanes = []; let falls = 0, ends = 0; S.done = [];
      const sd = Math.exp(S.ls.W[0]);
      for (let e = 0; e < h.N; e++) lanes.push([]);
      for (let t = 0; t < h.T; t++) S.envs.forEach((e, i) => { note(S, e); const s = see(S, e), mu = run(S.pi, s).at(-1)[0], a = mu + sd * r.n(), val = run(S.vf, s).at(-1)[0];
        const [x, v, rew, dead] = slide(e.x, e.v, a); e.t++; e.sum += rew; const late = !dead && e.t >= LIMIT;
        e.disc = e.disc * h.gamma + rew * 10; { S.rw.n++; const d = e.disc - S.rw.m; S.rw.m += d / S.rw.n; S.rw.s += d * (e.disc - S.rw.m); }
        const q = { s, a, mu, val, rew: rew * 10, end: dead || late, lp: -0.5 * ((a - mu) / sd) ** 2 - Math.log(sd) - LOG2PI / 2, x: e.x, xx: x, dead }; e.x = x; e.v = v;
        if (o.rewscale) q.rew = Math.max(-10, Math.min(10, q.rew / Math.sqrt(S.rw.s / S.rw.n + 1e-8)));
        q.next = dead ? 0 : run(S.vf, see(S, e)).at(-1)[0]; if (late && !o.timeout) q.next = 0;
        if (dead || late) { S.done.push(e.sum); ends++; falls += dead; e.x = e.v = e.t = e.sum = e.disc = 0; } lanes[i].push(q); });
      const lam = o.gae ? h.lam : 1;
      lanes.forEach(L => { let g = 0; for (let t = L.length - 1; t >= 0; t--) { const q = L[t]; if (o.critic) { g = q.rew + h.gamma * q.next - q.val + (q.end ? 0 : h.gamma * lam * g); q.adv = g; q.ret = g + q.val; }
          else { g = q.rew + (q.end ? 0 : h.gamma * g); q.adv = g; q.ret = g; } D.push(q); } });
      const lr = h.lr * (o.anneal ? 1 - S.it / h.iters : 1); let kl = 0, cf = 0, cnt = 0, stop = false, used = 0;
      const idx = D.map((_, i) => i);
      for (let k = 0; k < h.K && !stop; k++) { used++; for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(r.u() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
        kl = 0; cf = 0; cnt = 0;
        for (let b = 0; b < idx.length; b += h.MB) { const B = idx.slice(b, b + h.MB).map(i => D[i]), n = B.length; let am = 0, as = 1, mk = 0;
          if (o.advnorm) { am = B.reduce((s, q) => s + q.adv, 0) / n; as = Math.sqrt(B.reduce((s, q) => s + (q.adv - am) ** 2, 0) / n) + 1e-8; }
          const s = Math.exp(S.ls.W[0]);
          B.forEach(q => { const A = (q.adv - am) / as, ap = run(S.pi, q.s), z = (q.a - ap.at(-1)[0]) / s, lp = -0.5 * z * z - S.ls.W[0] - LOG2PI / 2, d = Math.max(-20, Math.min(20, lp - q.lp)), rho = Math.exp(d);
            mk += (rho - 1 - d) / n; const out = Math.abs(rho - 1) > h.eps; cf += out; cnt++;
            const quiet = o.clip && ((A > 0 && rho > 1 + h.eps) || (A < 0 && rho < 1 - h.eps));
            if (!quiet) { const w = -A * rho / n; back(S.pi, ap, [w * z / s]); S.ls.gW[0] += w * (z * z - 1); }
            const av = run(S.vf, q.s), V = av.at(-1)[0]; let gv = V - q.ret;
            if (o.vclip) { const c = q.val + Math.max(-h.eps, Math.min(h.eps, V - q.val)); if ((c - q.ret) ** 2 > (V - q.ret) ** 2) gv = Math.abs(V - q.val) < h.eps ? gv : 0; }
            back(S.vf, av, [gv / n]); });
          if (o.entropy) S.ls.gW[0] -= 0.01; S.tick++; adam(S, [S.pi, S.vf, [S.ls]], lr, o.gradclip ? 0.5 : 0); kl += mk * n / D.length;
          if (o.kstop && mk > 0.03) { stop = true; break; } } }
      S.it++; const score = S.done.length ? S.done.reduce((a, b) => a + b, 0) / S.done.length : 0;
      const rec = { score, falls: ends ? falls / ends : 0, kl, clipfrac: cnt ? cf / cnt : 0, sd: Math.exp(S.ls.W[0]), used }; S.log.push(rec); S.lanes = lanes; return rec; };
    """


    PPO_TORCH = dedent("""
        import gymnasium as gym
        import torch
        from torch import nn


        def layer(n_in, n_out, gain=2**0.5):
            linear = nn.Linear(n_in, n_out)
            nn.init.orthogonal_(linear.weight, gain)  # trick: orthogonal start
            nn.init.zeros_(linear.bias)
            return linear


        def mlp(n_in, n_out, last_gain):
            return nn.Sequential(layer(n_in, 64), nn.Tanh(), layer(64, 64), nn.Tanh(), layer(64, n_out, last_gain))


        def train(env_id="CartPole-v1", total=100_000, n_envs=8, horizon=128, epochs=4, batch=256,
                  lr=2.5e-4, gamma=0.99, lam=0.95, clip=0.2, ent_coef=0.01, max_norm=0.5, target_kl=0.03, seed=0):
            torch.manual_seed(seed)
            envs = gym.make_vec(env_id, n_envs, vectorization_mode="sync",
                                vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP})
            n_obs, n_act = envs.single_observation_space.shape[0], envs.single_action_space.n
            actor = mlp(n_obs, n_act, 0.01)  # trick: tiny last layer, so every action starts equally likely
            critic = mlp(n_obs, 1, 1.0)  # trick: separate networks
            params = [*actor.parameters(), *critic.parameters()]
            optim = torch.optim.Adam(params, lr=lr, eps=1e-5)

            def tensor(x):
                return torch.as_tensor(x, dtype=torch.float32)

            obs, running, scores = tensor(envs.reset(seed=seed)[0]), torch.zeros(n_envs), []
            updates = total // (n_envs * horizon)
            for update in range(updates):
                optim.param_groups[0]["lr"] = lr * (1 - update / updates)  # trick: shrink the step size

                # 1. Play with the current policy, and remember how likely each action was.
                S, A, LP, V, R, NV, END = [], [], [], [], [], [], []
                for _ in range(horizon):
                    with torch.no_grad():
                        dist = torch.distributions.Categorical(logits=actor(obs))
                        action = dist.sample()
                        value = critic(obs).squeeze(-1)
                        logp = dist.log_prob(action)
                    nxt, reward, terminated, truncated, info = envs.step(action.numpy())
                    end = terminated | truncated
                    real_next = nxt.copy()
                    for i in end.nonzero()[0]:
                        real_next[i] = info["final_obs"][i]
                    with torch.no_grad():  # trick: out of time is not dead, so only `terminated` cuts the future
                        next_value = critic(tensor(real_next)).squeeze(-1) * (1 - tensor(terminated))
                    for store, x in zip((S, A, LP, V, R, NV, END),
                                        (obs, action, logp, value, tensor(reward), next_value, tensor(end)), strict=True):
                        store.append(x)
                    running += tensor(reward)
                    scores += running[torch.as_tensor(end)].tolist()
                    running *= 1 - tensor(end)
                    obs = tensor(nxt)

                # 2. Judge every turn: generalised advantage estimation.
                adv, credit = [None] * horizon, torch.zeros(n_envs)
                for t in reversed(range(horizon)):
                    surprise = R[t] + gamma * NV[t] - V[t]
                    credit = surprise + gamma * lam * (1 - END[t]) * credit
                    adv[t] = credit
                s, a, logp_old, adv = (torch.stack(x).flatten(0, 1) for x in (S, A, LP, adv))
                target = adv + torch.stack(V).flatten()

                # 3. Improve: several passes over the same data, on a leash.
                for _ in range(epochs):
                    for mb in torch.randperm(len(s)).split(batch):
                        dist = torch.distributions.Categorical(logits=actor(s[mb]))
                        log_ratio = dist.log_prob(a[mb]) - logp_old[mb]
                        ratio = log_ratio.exp()
                        good = (adv[mb] - adv[mb].mean()) / (adv[mb].std() + 1e-8)  # trick: normalise
                        actor_loss = -torch.min(ratio * good, ratio.clamp(1 - clip, 1 + clip) * good).mean()
                        critic_loss = 0.5 * (critic(s[mb]).squeeze(-1) - target[mb]).pow(2).mean()
                        loss = actor_loss + 0.5 * critic_loss - ent_coef * dist.entropy().mean()
                        optim.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(params, max_norm)  # trick: cap the gradient
                        optim.step()
                    if (ratio - 1 - log_ratio).mean() > target_kl:  # trick: stop early if we moved too far
                        break
            return scores


        if __name__ == "__main__":
            scores = train()
            print(f"first 20 games: {sum(scores[:20]) / 20:.0f}   last 20 games: {sum(scores[-20:]) / 20:.0f}")
    """).strip()


@app.function(hide_code=True)
def reveal(slider, lines, picture=None):
    """A proof whose lines appear one by one, next to a picture of the current line."""
    shown = mo.vstack([slider, *[mo.md(line) for line in lines[: slider.value]]])
    return shown if picture is None else mo.hstack([shown, picture], widths=[3, 2], align="center", gap=2)


@app.function(hide_code=True)
def trace(source, call, limit=4000):
    """Run `call` after `source`; return [(line, locals)] and the result."""
    frames, scope, steps = [], {"np": np}, 0

    def tracer(frame, event, arg):
        nonlocal steps
        if frame.f_code.co_filename != "<lesson>":
            return None
        if event == "line":
            steps += 1
            if steps > limit:
                raise RuntimeError(f"stopped after {limit} steps: endless loop?")
            if frame.f_code.co_name != "<module>":
                frames.append((frame.f_lineno, {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in frame.f_locals.items()}))
        return tracer

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        exec(compile(source, "<lesson>", "exec"), scope)  # noqa: S102
        result = eval(call, scope)
    finally:
        sys.settrace(previous)
    return frames, result


@app.function(hide_code=True)
def show_lines(source, current):
    """Render source code with one line highlighted."""
    rows = [
        f'<div style="padding:0 8px;{"background:#2f7fe033" if n == current else ""}">{html.escape(line) or "&nbsp;"}</div>'
        for n, line in enumerate(source.strip("\n").split("\n"), 1)
    ]
    return mo.Html(f'<pre style="line-height:1.6;margin:0;font-size:13px;overflow-x:auto">{"".join(rows)}</pre>')


@app.function(hide_code=True)
def ice():
    """The many-turn game: 10 cells, moves back / hold / push. Returns chances P[s, a, s'] and average pay R[s, a]."""
    chance, pay = np.zeros((10, 3, 10)), np.zeros((10, 3))
    for s in range(10):
        for a, moves in enumerate([[(-1, 1.0)], [(0, 1.0)], [(1, 0.8), (2, 0.2)]]):
            for d, p in moves:
                n = max(0, s + d)
                if n > 9:
                    pay[s, a] -= 3 * p
                else:
                    chance[s, a, n] += p
                    pay[s, a] += p * n / 9
    return chance, pay


@app.function(hide_code=True)
def true_value(policy, gamma=0.9):
    """Exact worth of every cell under a policy: solve V = r + gamma P V."""
    chance, pay = ice()
    moves = np.einsum("sa,san->sn", policy, chance)
    return np.linalg.solve(np.eye(10) - gamma * moves, (policy * pay).sum(1))


@app.class_definition(hide_code=True)
class Throw(anywidget.AnyWidget):
    """One push: a bell of possible pushes, twelve throws, and the pull each of them gives."""

    _esm = (
        BASE
        + ICE
        + r"""
    function render({ model, el }) {
      const root = div("pg"), svg = make("svg", { viewBox: "0 0 740 446" }), g = make("g"), say = div("say"), X = a => 40 + a / TOP * 680;
      let shots = [], trail = [], seed = 1, stop = () => {};
      const set = o => { for (const k in o) model.set(k, o[k]); model.save_changes(); };
      const game = () => PAY[model.get("game")], mu = () => model.get("mu"), sd = () => model.get("sigma");
      const slope = (m, s) => (game().J(m + .01, s) - game().J(m - .01, s)) / .02;
      const throwAll = () => { const r = rng(seed++), m = mu(), s = sd(), n = 12; shots = Array.from({ length: n }, () => { const a = m + s * r.n(); return { a, r: game().r(a) }; });
        const sum = shots.reduce((q, t) => q + t.r, 0); shots.forEach(t => { t.b = model.get("compare") ? (sum - t.r) / (n - 1) : 0; t.pull = model.get("rate") * (t.r - t.b) * (t.a - m) / (s * s); }); };
      const mean = () => shots.reduce((q, t) => q + t.pull, 0) / shots.length;
      const learn = () => { const m = mean(); trail.push([mu(), sd()]); shots = []; set({ mu: clamp(mu() + m, -1, TOP) }); };
      const bar = div("bar"), games = div("bar");
      const bThrow = button("Throw 12 stones", () => { stop(); throwAll(); draw(); }), bLearn = button("Move the bell", () => { stop(); if (shots.length) learn(); });
      const bRun = button("Run 40 rounds", () => { stop(); let k = 0; stop = loop(() => { throwAll(); learn(); return ++k < 40; }, 60); });
      const bReset = button("Reset", () => { stop(); shots = []; trail = []; set({ mu: 4 }); draw(); });
      const bBase = button("Compare with the average", () => { shots = []; set({ compare: !model.get("compare") }); });
      bar.append(bThrow, bLearn, bRun, bReset, bBase);
      const picks = [["cliff", "Cliff"], ["two", "Two good spots"], ["hidden", "Hidden prize"]].map(([k, t]) => { const b = button(t, () => { stop(); shots = []; trail = []; set({ game: k, mu: 4 }); }); games.append(b); return [k, b]; });
      const [kn, showKn] = knobs(model, [["sigma", "spread σ", .2, 3, .1, v => v.toFixed(1)], ["rate", "step size α", .5, 20, .5, v => v.toFixed(1)]]);
      svg.append(g); root.append(games, svg, bar, kn, say); el.append(root);
      const handle = make("circle", { r: 10, class: "handle", tabindex: 0, fill: C.pi, role: "slider", "aria-label": "middle of the bell" });
      const drag = x => { stop(); shots = []; trail = []; set({ mu: clamp(x, 0, TOP) }); };
      follow(svg, handle, x => drag((x - 40) / 680 * TOP)); arrows(handle, d => drag(mu() + d * .2)); svg.append(handle);
      const draw = () => {
        const m = mu(), s = sd(), G = game(), P = v => 86 - v * 58; g.replaceChildren(); showKn();
        picks.forEach(([k, b]) => b.setAttribute("aria-pressed", k === model.get("game"))); bBase.setAttribute("aria-pressed", model.get("compare")); bLearn.disabled = !shots.length;
        const t = (x, y, s, a = {}) => g.append(make("text", { x, y, ...a }, s));
        t(40, 16, "what each stopping point pays", { class: "big" });
        g.append(make("line", { x1: 40, x2: 720, y1: P(0), y2: P(0), class: "grid" }));
        if (model.get("game") === "cliff") { g.append(make("rect", { x: X(10), y: 22, width: X(TOP) - X(10), height: 184, fill: C.bad, opacity: .1 })); t(X(12), 40, "over the edge", { "text-anchor": "middle" }); }
        const pts = []; for (let a = 0; a <= TOP; a += .02) pts.push([X(a), P(G.r(a))]); g.append(make("polyline", { points: path(pts), class: "ink" }));
        [[1, "+1"], [0, "0"], [-1, "−1"]].forEach(([v, s]) => t(34, P(v) + 4, s, { "text-anchor": "end" }));
        const bell = []; for (let a = -1; a <= TOP + .001; a += .05) bell.push([X(clamp(a, 0, TOP)), 206 - 52 * Math.exp(-(((a - m) / s) ** 2) / 2)]);
        g.append(make("polygon", { points: path([[X(0), 206], ...bell, [X(TOP), 206]]), fill: C.pi, "fill-opacity": .22, stroke: C.pi }));
        g.append(make("line", { x1: 40, x2: 720, y1: 206, y2: 206, class: "axis" })); for (let a = 0; a <= TOP; a += 2) t(X(a), 231, a + " m", { "text-anchor": "middle" });
        handle.setAttribute("cx", X(clamp(m, 0, TOP))); handle.setAttribute("cy", 206); handle.setAttribute("aria-valuenow", m.toFixed(1));
        const go = v => X(clamp(m + v, -.5, TOP + .3));
        shots.forEach((q, i) => { const up = q.r - q.b, col = up > 1e-9 ? C.good : up < -1e-9 ? C.bad : C.old; g.append(make("circle", { cx: X(clamp(q.a, 0, TOP)), cy: P(q.r), r: 5, fill: col, stroke: "white" })); arrow(g, X(m), 246 + i * 5, go(q.pull), 246 + i * 5, col, 1.5); });
        const exact = model.get("rate") * slope(m, s);
        if (shots.length) { arrow(g, X(m), 318, go(mean()), 318, C.pi, 4); t(44, 252, "pull of each stone"); t(44, 322, "average pull"); }
        else t(380, 276, "throw some stones to see how each one pulls the bell", { "text-anchor": "middle" });
        const Y = v => 396 - v * 42; t(40, 348, "average payoff, for every position of the bell", { class: "big" }); g.append(make("line", { x1: 40, x2: 720, y1: Y(0), y2: Y(0), class: "grid" }));
        const c = []; for (let a = 0; a <= TOP; a += .1) c.push([X(a), Y(G.J(a, s))]); g.append(make("polyline", { points: path(c), class: "ink" }));
        trail.forEach(([a, b]) => g.append(make("circle", { cx: X(clamp(a, 0, TOP)), cy: Y(G.J(a, b)), r: 3, fill: C.pi, opacity: .5 }))); g.append(make("circle", { cx: X(clamp(m, 0, TOP)), cy: Y(G.J(m, s)), r: 6, fill: C.pi, stroke: "white" }));
        const f = v => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2) + " m"; let line;
        if (shots.length && shots.every(q => q.pull === 0)) line = `All 12 stones paid ${shots[0].r.toFixed(0)}. ${model.get("compare") ? "None was better than another, so" : "Zero times anything is zero:"} there is nothing to learn from.`;
        else if (shots.length) line = `These 12 stones say move ${f(mean())}. Infinitely many would say ${f(exact)}. ${Math.sign(mean()) !== Math.sign(exact) && Math.abs(exact) > .02 ? "Bad luck: this step goes the wrong way." : ""}`;
        else if (model.get("game") === "cliff" && m > 10 + 2 * s) line = "Over the edge everything pays −1. The curve is flat here, so no pull leads back.";
        else line = `Average payoff now: ${G.J(m, s).toFixed(2)}. Drag the blue dot, or throw.`;
        say.textContent = line;
      };
      const off = listen(model, ["mu", "sigma", "game", "compare", "rate"], draw); return () => { stop(); off(); };
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    mu = traitlets.Float(4.0).tag(sync=True)
    sigma = traitlets.Float(1.0).tag(sync=True)
    rate = traitlets.Float(4.0).tag(sync=True)
    game = traitlets.Unicode("cliff").tag(sync=True)
    compare = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Critic(anywidget.AnyWidget):
    """Ten cells of ice. The reader drags the critic's guess of what each cell is worth."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = div("pg"), svg = make("svg", { viewBox: "0 0 740 216" }), g = make("g"), bar = div("bar"), X = i => 40 + i * 68, Y = v => 118 - v * 18;
      const set = v => { model.set("guess", v); model.save_changes(); }, truth = model.get("truth");
      const flat = truth.reduce((a, b) => a + b, 0) / 10;
      bar.append("Set the critic to:", button("the truth", () => set([...truth])), button("all zero", () => set(truth.map(() => 0))), button("one flat guess", () => set(truth.map(() => flat))), button("closer is always better", () => set(truth.map((_, i) => i * .6))));
      svg.append(g); root.append(svg, bar); el.append(root);
      const put = (i, v) => { const q = [...model.get("guess")]; q[i] = Math.round(clamp(v, -3, 6) * 10) / 10; set(q); };
      const caps = truth.map((_, i) => { const c = make("rect", { width: 52, height: 12, rx: 4, class: "handle", tabindex: 0, fill: C.critic, role: "slider", "aria-label": `critic's guess for cell ${i}` });
        follow(svg, c, (_, y) => put(i, (118 - y) / 18)); arrows(c, (dx, dy) => put(i, model.get("guess")[i] + .2 * (dx + dy))); return c; });
      svg.append(...caps);
      const draw = () => { const q = model.get("guess"); g.replaceChildren();
        g.append(make("rect", { x: X(10) - 6, y: 10, width: 24, height: 176, fill: C.bad, opacity: .15 }), make("line", { x1: 34, x2: X(10) - 6, y1: 118, y2: 118, class: "axis" }));
        q.forEach((v, i) => { g.append(make("rect", { x: X(i), y: Math.min(Y(v), 118), width: 52, height: Math.abs(118 - Y(v)), fill: C.critic, opacity: .3 }), make("line", { x1: X(i) - 4, x2: X(i) + 56, y1: Y(truth[i]), y2: Y(truth[i]), class: "ink", "stroke-dasharray": "5 3" }), make("text", { x: X(i) + 26, y: 190, "text-anchor": "middle" }, "cell " + i));
          caps[i].setAttribute("x", X(i)); caps[i].setAttribute("y", Y(v) - 6); caps[i].setAttribute("aria-valuenow", v); });
        g.append(make("text", { x: 40, y: 210 }, "purple: the critic's guess, drag it. Dashed: what each cell is truly worth to this policy. Red: the drop.")); };
      return listen(model, ["guess"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    truth = traitlets.List([]).tag(sync=True)
    guess = traitlets.List([]).tag(sync=True)


@app.class_definition(hide_code=True)
class Leash(anywidget.AnyWidget):
    """The policy as a dot on a (middle, spread) map: the truth on the left, what 40 stones say on the right."""

    _esm = (
        BASE
        + ICE
        + r"""
    function render({ model, el }) {
      const root = div("pg"), svg = make("svg", { viewBox: "0 0 740 300" }), g = make("g"), say = div("say"), bar = div("bar");
      const W = 330, H = 210, L = [36, 402], T = 34, S0 = .15, S1 = 3, X = (k, m) => L[k] + m / TOP * W, Y = s => T + H - (s - S0) / (S1 - S0) * H, J = PAY.cliff.J, r0 = PAY.cliff.r;
      let seed = 1, trails = {}, stop = () => {}, ends = "", cache = "";
      const at = () => [model.get("mu"), model.get("sigma")], put = (m, s) => { model.set("mu", clamp(m, 0, TOP)); model.set("sigma", clamp(s, .2, S1)); model.save_changes(); };
      const play = (m, s, r) => { const D = Array.from({ length: 40 }, () => { const a = m + s * r.n(); return { a, r: r0(a) }; }), b = D.reduce((q, t) => q + t.r, 0) / 40; D.forEach(t => { t.A = t.r - b; }); D.b = b; return D; };
      const guess = (D, m, s, m2, s2) => D.b + D.reduce((q, t) => q + Math.min(1e4, s / s2 * Math.exp(((t.a - m) / s) ** 2 / 2 - ((t.a - m2) / s2) ** 2 / 2)) * t.A, 0) / 40;
      const slope = (D, m, s) => [0, 1].map(i => D.reduce((q, t) => q + t.A * (i ? ((t.a - m) ** 2 - s * s) / s ** 3 : (t.a - m) / (s * s)), 0) / 40);
      const plain = (m, s, D) => { const d = slope(D, m, s), a = model.get("rate"); return [clamp(m + a * d[0], -2, TOP + 6), clamp(s + a * d[1], .15, S1)]; };
      const leash = (m, s, D) => { const d = slope(D, m, s), n = [s * s * d[0], s * s / 2 * d[1]], q = d[0] * n[0] + d[1] * n[1], D0 = model.get("delta"); if (q < 1e-12) return [m, s];
        let k = Math.sqrt(2 * D0 / q); for (let i = 0; i < 12; i++, k /= 2) { const m2 = m + k * n[0], s2 = s + k * n[1]; if (s2 > .05 && s2 < S1 && kl(m, s, m2, s2) <= D0 && guess(D, m, s, m2, s2) > D.b) return [m2, s2]; } return [m, s]; };
      const heat = f => { const c = document.createElement("canvas"); c.width = 84; c.height = 54; const x = c.getContext("2d"), im = x.createImageData(84, 54);
        for (let j = 0; j < 54; j++) for (let i = 0; i < 84; i++) { const v = clamp(f((i + .5) / 84 * TOP, S1 - (j + .5) / 54 * (S1 - S0)), -1, 1), c = v > 0 ? [21, 168, 138] : [224, 68, 46]; im.data.set([...c, Math.abs(v) * 215], (j * 84 + i) * 4); }
        x.putImageData(im, 0, 0); return c.toDataURL(); };
      const truth = heat(J); let est = "";
      bar.append(button("One step each", () => { stop(); one(); draw(); }), button("Run 40 steps", () => { stop(); let k = 0; if (!trails.a) fresh(); stop = loop(() => { one(); draw(); return ++k < 40; }, 50); }), button("New stones", () => { stop(); seed++; trails = {}; ends = ""; draw(); }), button("Clear", () => { stop(); trails = {}; ends = ""; draw(); }));
      const fresh = () => { trails = { a: [at()], b: [at()], r: rng(seed + 50) }; };
      const one = () => { if (!trails.a) fresh(); const [p, q] = [trails.a.at(-1), trails.b.at(-1)]; trails.a.push(plain(...p, play(...p, trails.r))); trails.b.push(leash(...q, play(...q, trails.r)));
        const say1 = t => J(...t.at(-1)); ends = `After ${trails.a.length - 1} steps: gold pays ${say1(trails.a).toFixed(2)}, blue pays ${say1(trails.b).toFixed(2)}.` + (say1(trails.a) < -.9 ? " Gold is over the edge: every stone pays −1, so nothing pulls it back." : trails.a.at(-1)[0] < 0 ? " Gold was thrown back behind the start: nearly every stone pays 0, so hardly anything pulls it back." : ""); };
      const [kn, showKn] = knobs(model, [["delta", "leash δ", .005, .5, .005, v => v.toFixed(3)], ["rate", "plain step size α", .5, 20, .5, v => v.toFixed(1)]]);
      const defs = make("defs"), id = "m" + Math.random().toString(36).slice(2); [0, 1].forEach(k => { const c = make("clipPath", { id: id + k }); c.append(make("rect", { x: L[k], y: T, width: W, height: H })); defs.append(c); });
      const handle = make("circle", { r: 6, class: "handle", tabindex: 0, fill: C.pi, role: "slider", "aria-label": "policy: middle and spread" });
      const drag = (m, s) => { stop(); trails = {}; ends = ""; put(m, s); };
      follow(svg, handle, (x, y) => drag((x - L[0]) / W * TOP, S0 + (T + H - y) / H * (S1 - S0))); arrows(handle, (dx, dy) => drag(at()[0] + dx * .2, at()[1] + dy * .1));
      svg.append(defs, g, handle); root.append(svg, bar, kn, say); el.append(root);
      const draw = () => { const [m, s] = at(), D = play(m, s, rng(seed)), d = model.get("delta"); g.replaceChildren(); showKn();
        const key = [m, s, seed].join(); if (key !== cache) { est = heat((a, b) => guess(D, m, s, a, b)); cache = key; }
        const ring = k => { const up = [], dn = []; for (let i = 0; i <= 120; i++) { const s2 = s * Math.exp((i / 60 - 1) * 1.6), v = d - Math.log(s2 / s) - s * s / (2 * s2 * s2) + .5; if (v < 0) continue; const w = s2 * Math.sqrt(2 * v); up.push([X(k, m - w), Y(s2)]); dn.unshift([X(k, m + w), Y(s2)]); } return [...up, ...dn]; };
        [["the truth", truth], ["what 40 stones say", est]].forEach(([t, h], k) => { const p = make("g", { "clip-path": `url(#${id + k})` });
          g.append(make("text", { x: L[k], y: 22, class: "big" }, t)); p.append(make("image", { x: L[k], y: T, width: W, height: H, preserveAspectRatio: "none", href: h }));
          p.append(make("line", { x1: X(k, 10), x2: X(k, 10), y1: T, y2: T + H, class: "ink", "stroke-dasharray": "4 4", opacity: .6 }));
          p.append(make("polygon", { points: path(ring(k)), fill: C.pi, "fill-opacity": .12, stroke: C.pi, "stroke-width": 2.5 }));
          if (k) D.forEach(q => p.append(make("line", { x1: X(k, q.a), x2: X(k, q.a), y1: T + H - 11, y2: T + H, stroke: q.A > 0 ? C.good : C.bad, "stroke-width": 2 })));
          if (!k && !trails.a) { const a = plain(m, s, D), b = leash(m, s, D); arrow(p, X(0, m), Y(s), X(0, a[0]), Y(a[1]), C.plain, 3); arrow(p, X(0, m), Y(s), X(0, b[0]), Y(b[1]), C.pi, 3); }
          if (!k && trails.a) [["a", C.plain], ["b", C.pi]].forEach(([n, c]) => { const q = trails[n].map(([a, b]) => [X(0, a), Y(b)]); p.append(make("polyline", { points: path(q), fill: "none", stroke: c, "stroke-width": 2 })); q.forEach(([x, y], i) => p.append(make("circle", { cx: x, cy: y, r: i === q.length - 1 ? 6 : 2.5, fill: c, stroke: i === q.length - 1 ? "white" : "none" }))); });
          g.append(p, make("rect", { x: L[k], y: T, width: W, height: H, fill: "none", class: "axis" })); for (let a = 0; a <= TOP; a += 2) g.append(make("text", { x: X(k, a), y: T + H + 15, "text-anchor": "middle" }, a));
          g.append(make("text", { x: X(k, 7), y: T + H + 31, "text-anchor": "middle" }, "middle of the bell μ, in metres")); [.5, 1, 2, 3].forEach(v => g.append(make("text", { x: L[k] - 5, y: Y(v) + 4, "text-anchor": "end" }, v))); });
        g.append(make("text", { x: 36, y: 296 }, "up: wider spread σ. Teal pays, red falls, dashed: the edge. Gold: plain step. Blue: step on a leash; the ring is KL = δ."));
        handle.setAttribute("cx", X(0, m)); handle.setAttribute("cy", Y(s)); handle.style.opacity = trails.a ? .35 : 1;
        let a = 0, b = 0, na = 0, nb = 0; for (let i = .25; i < TOP; i += .5) for (let j = .2; j <= 3; j += .1) { const e = Math.abs(clamp(guess(D, m, s, i, j), -1, 1) - J(i, j)); if (kl(m, s, i, j) <= d) { a += e; na++; } else { b += e; nb++; } }
        say.textContent = ends || `The two maps differ by ${na ? (a / na).toFixed(2) : "almost nothing"} on average inside the ring, and by ${(b / nb).toFixed(2)} outside it. Drag the dot, then run.`; };
      const off = listen(model, ["mu", "sigma", "delta", "rate"], draw); return () => { stop(); off(); };
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    mu = traitlets.Float(5.0).tag(sync=True)
    sigma = traitlets.Float(1.0).tag(sync=True)
    delta = traitlets.Float(0.1).tag(sync=True)
    rate = traitlets.Float(4.0).tag(sync=True)


@app.class_definition(hide_code=True)
class Clip(anywidget.AnyWidget):
    """Forty stones thrown by the old policy, judged again for a new one."""

    _esm = (
        BASE
        + ICE
        + r"""
    function render({ model, el }) {
      const root = div("pg"), svg = make("svg", { viewBox: "0 0 740 392" }), g = make("g"), say = div("say"), bar = div("bar"), X = a => 40 + (a - 2) / 12 * 680, M0 = 7, S = 1.2, G = PAY.cliff;
      let seed = 4, pick = 0, D = [], stop = () => {};
      const put = m => { model.set("mu", clamp(m, 2, TOP)); model.save_changes(); };
      const deal = () => { const r = rng(seed); D = Array.from({ length: 40 }, () => { const a = M0 + S * r.n(); return { a, r: G.r(a), y: 136 + 28 * r.u() }; }); const b = D.reduce((q, t) => q + t.r, 0) / 40; D.forEach(t => { t.A = t.r - b; }); D.b = b; };
      const ratio = (a, m) => Math.exp((((a - M0) / S) ** 2 - ((a - m) / S) ** 2) / 2), e = () => model.get("eps");
      const quiet = (A, r) => (A > 0 && r > 1 + e()) || (A < 0 && r < 1 - e());
      const obj = (A, r) => Math.min(r * A, clamp(r, 1 - e(), 1 + e()) * A);
      const total = (m, clip) => D.reduce((q, t) => { const r = ratio(t.a, m); return q + (clip ? obj(t.A, r) : r * t.A); }, 0) / 40;
      const climb = clip => { stop(); let k = 0, m = M0; put(m); stop = loop(() => { const d = D.reduce((q, t) => { const r = ratio(t.a, m); return q + (clip && quiet(t.A, r) ? 0 : r * t.A * (t.a - m) / (S * S)); }, 0) / 40; m = clamp(m + .6 * d, 2, TOP); put(m); return ++k < 60; }, 40); };
      bar.append(button("60 passes, no clip", () => climb(false)), button("60 passes, clipped", () => climb(true)), button("Back to the old policy", () => { stop(); put(M0); }), button("New stones", () => { stop(); seed++; pick = 0; deal(); put(M0); draw(); }));
      const [kn, showKn] = knobs(model, [["eps", "clip range ε", .05, .5, .05, v => v.toFixed(2)]]);
      const handle = make("circle", { r: 10, class: "handle", tabindex: 0, fill: C.pi, role: "slider", "aria-label": "new policy" }); follow(svg, handle, x => { stop(); put(2 + (x - 40) / 680 * 12); }); arrows(handle, d => { stop(); put(model.get("mu") + d * .1); });
      svg.append(g, handle); root.append(svg, bar, kn, say); el.append(root); deal(); pick = D.findIndex(t => t.A > .15);
      const draw = () => { const m = model.get("mu"); g.replaceChildren(); showKn(); const t = (x, y, s, a = {}) => g.append(make("text", { x, y, ...a }, s));
        g.append(make("rect", { x: X(10), y: 8, width: X(TOP) - X(10), height: 100, fill: C.bad, opacity: .1 })); t(X(12), 24, "over the edge", { "text-anchor": "middle" });
        [[M0, C.old, .15], [m, C.pi, .25]].forEach(([c, col, o]) => { const p = []; for (let a = 2; a <= TOP + .01; a += .05) p.push([X(a), 108 - 78 * Math.exp(-(((a - c) / S) ** 2) / 2)]); g.append(make("polygon", { points: path([[X(2), 108], ...p, [X(TOP), 108]]), fill: col, "fill-opacity": o, stroke: col })); });
        t(X(M0) - 6, 24, "old policy (threw the stones)", { "text-anchor": "end" }); g.append(make("line", { x1: 40, x2: 720, y1: 108, y2: 108, class: "axis" })); for (let a = 2; a <= TOP; a += 2) t(X(a), 132, a + " m", { "text-anchor": "middle" });
        let q = 0; D.forEach((s, i) => { const r = ratio(s.a, m), z = quiet(s.A, r), col = s.A > 0 ? C.good : C.bad; q += z; const c = make("circle", { cx: X(clamp(s.a, 2, TOP)), cy: s.y + 6, r: i === pick ? 8 : 5.5, fill: z ? "transparent" : col, stroke: i === pick ? "currentColor" : col, "stroke-width": 2, style: "cursor:pointer" }); c.append(make("title", {}, `paid ${s.r.toFixed(2)}, ratio ${r.toFixed(2)}`)); c.addEventListener("click", () => { pick = i; draw(); }); g.append(c); });
        t(40, 189, "teal: better than average, red: worse. Hollow: clipped, no longer pulls. Click a stone.");
        // the objective, for every new policy
        const Y = v => 300 - clamp(v, -.75, .75) * 88, Q = a => 40 + (a - 2) / 12 * 400; t(40, 210, "gain over the old policy", { class: "big" }); g.append(make("line", { x1: 40, x2: 440, y1: Y(0), y2: Y(0), class: "axis" }));
        const lines = [["ink", null, a => G.J(a, S) - G.J(M0, S)], ["", C.plain, a => total(a, false)], ["", C.pi, a => total(a, true)]];
        lines.forEach(([cls, col, f]) => { let d = "", pen = "M"; for (let a = 2; a <= TOP + .01; a += .05) { const v = f(a); if (Math.abs(v) > .75) { pen = "M"; continue; } d += `${pen}${Q(a).toFixed(1)},${Y(v).toFixed(1)}`; pen = "L"; } g.append(make("path", { d, fill: "none", ...(cls ? { class: cls } : { stroke: col, "stroke-width": 2.5 }) })); g.append(make("circle", { cx: Q(m), cy: Y(f(m)), r: 5, fill: col || C.old, stroke: "white" })); });
        [["truth", "currentColor"], ["40 stones, no clip", C.plain], ["40 stones, clipped", C.pi]].forEach(([s, c], i) => { const x = 40 + [0, 62, 200][i]; g.append(make("line", { x1: x, x2: x + 14, y1: 383, y2: 383, stroke: c, "stroke-width": 3 })); t(x + 18, 387, s); });
        // the chosen stone
        const s = D[pick], r = ratio(s.a, m), RX = v => 490 + clamp(v, 0, 2.5) / 2.5 * 230, sc = 62 / Math.max(.25, Math.abs(s.A) * 2.5), RY = v => (s.A > 0 ? 356 : 232) - v * sc; t(490, 210, "the chosen stone", { class: "big" });
        g.append(make("rect", { x: RX(1 - e()), y: 222, width: RX(1 + e()) - RX(1 - e()), height: 144, fill: C.pi, opacity: .12 }), make("line", { x1: 490, x2: 720, y1: RY(0), y2: RY(0), class: "axis" }));
        g.append(make("polyline", { points: path([[RX(0), RY(0)], [RX(2.5), RY(2.5 * s.A)]]), fill: "none", stroke: C.plain, "stroke-width": 2, "stroke-dasharray": "5 4" })); const p = []; for (let v = 0; v <= 2.5; v += .02) p.push([RX(v), RY(obj(s.A, v))]); g.append(make("polyline", { points: path(p), fill: "none", stroke: C.pi, "stroke-width": 2.5 }));
        g.append(make("circle", { cx: RX(r), cy: RY(obj(s.A, Math.min(r, 2.5))), r: 6, fill: quiet(s.A, r) ? "white" : s.A > 0 ? C.good : C.bad, stroke: s.A > 0 ? C.good : C.bad, "stroke-width": 2 })); [0, 1, 2].forEach(v => t(RX(v), 380, v, { "text-anchor": "middle" })); t(720, 392 - 2, "ratio r", { "text-anchor": "end" });
        handle.setAttribute("cx", X(m)); handle.setAttribute("cy", 108); handle.setAttribute("aria-valuenow", m.toFixed(1));
        const big = Math.max(...D.map(s => ratio(s.a, m)));
        say.textContent = `New policy at ${m.toFixed(1)} m: true gain ${(G.J(m, S) - G.J(M0, S)).toFixed(2)}, the 40 stones promise ${total(m, false).toFixed(2)}. ${q} of 40 stones are clipped, and the largest ratio is ${big > 99 ? "over 99" : big.toFixed(1)}.`; };
      const off = listen(model, ["mu", "eps"], draw); return () => { stop(); off(); };
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    mu = traitlets.Float(7.5).tag(sync=True)
    eps = traitlets.Float(0.2).tag(sync=True)


@app.class_definition(hide_code=True)
class Fog(anywidget.AnyWidget):
    """Three cells that look the same, one with reversed controls: the best policy is a coin."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = div("pg"), svg = make("svg", { viewBox: "0 0 740 330" }), g = make("g"), say = div("say"), bar = div("bar"), X = p => 60 + p * 640, Y = v => 116 + clamp(-v, 0, 90) / 90 * 180, J = p => (2 * p - 4) / (p * (1 - p));
      let stop = () => {}, trail = []; const put = p => { model.set("p", clamp(p, .02, .98)); model.save_changes(); };
      bar.append(button("Let a policy gradient learn", () => { stop(); const r = rng(7); let z = -2.5, base = -40, k = 0; trail = []; stop = loop(() => { for (let j = 0; j < 20; j++) { let s = 0, n = 0, up = 0; const p = 1 / (1 + Math.exp(-z)); while (s < 3 && n < 400) { const right = r.u() < p; up += (right ? 1 : 0) - p; s = Math.max(0, s + ((right ? 1 : -1) * (s === 1 ? -1 : 1))); n++; } z += clamp(.004 / (1 + k / 12) * (-n - base) * up, -.2, .2); base += .05 * (-n - base); }
        trail.push(1 / (1 + Math.exp(-z))); put(trail.at(-1)); return ++k < 90; }, 40); }));
      const [kn, showKn] = knobs(model, [["eps", "DQN's random share ε", .02, .5, .02, v => Math.round(v * 100) + "%"]]);
      const handle = make("circle", { r: 10, class: "handle", tabindex: 0, fill: C.pi, role: "slider", "aria-label": "chance of pressing right" }); follow(svg, handle, x => { stop(); trail = []; put((x - 60) / 640); }); arrows(handle, d => { stop(); trail = []; put(model.get("p") + d * .01); });
      svg.append(g, handle); root.append(svg, bar, kn, say); el.append(root);
      const draw = () => { const p = model.get("p"), e = model.get("eps"); g.replaceChildren(); showKn(); const t = (x, y, s, a = {}) => g.append(make("text", { x, y, ...a }, s));
        ["start", "reversed", "", "flag"].forEach((n, i) => { const x = 150 + i * 112; g.append(make("rect", { x, y: 18, width: 104, height: 46, rx: 6, fill: i === 3 ? C.good : C.old, "fill-opacity": i === 3 ? .3 : .22 })); t(x + 52, 80, n, { "text-anchor": "middle" }); if (i < 3) { const f = i === 1 ? -1 : 1; arrow(g, x + 52 - 26 * f, 41, x + 52 + 26 * f, 41, C.pi, 3); } });
        t(144, 45, "“right” goes:", { "text-anchor": "end" }); t(60, 106, "average score of a game (−1 per turn)", { class: "big" });
        [0, -20, -40, -60, -80].forEach(v => { g.append(make("line", { x1: 60, x2: 700, y1: Y(v), y2: Y(v), class: "grid" })); t(54, Y(v) + 4, v < 0 ? "−" + -v : "0", { "text-anchor": "end" }); });
        const c = []; for (let q = .02; q <= .9801; q += .0025) if (J(q) > -90) c.push([X(q), Y(J(q))]); g.append(make("polyline", { points: path(c), class: "ink" })); [0, .25, .5, .75, 1].forEach(q => t(X(q), 311, q, { "text-anchor": "middle" })); t(380, 327, "chance p of pressing right", { "text-anchor": "middle" });
        [e / 2, 1 - e / 2].forEach((q, i) => { g.append(make("rect", { x: X(q) - 6, y: Y(J(q)) - 6, width: 12, height: 12, fill: C.critic, stroke: "white", transform: `rotate(45 ${X(q)} ${Y(J(q))})` })); t(X(q) + (i ? -12 : 12), Y(J(q)) + 16, i ? "DQN picks right" : "DQN picks left", { "text-anchor": i ? "end" : "start", class: "halo" }); });
        trail.forEach(q => g.append(make("circle", { cx: X(q), cy: Y(J(q)), r: 2.5, fill: C.pi, opacity: .5 }))); handle.setAttribute("cx", X(p)); handle.setAttribute("cy", Y(J(p))); handle.setAttribute("aria-valuenow", p.toFixed(2));
        say.textContent = `Your coin: right ${Math.round(p * 100)}% of the time, score ${J(p).toFixed(1).replace("-", "−")}. DQN's best choice: ${J(1 - e / 2).toFixed(1).replace("-", "−")}.` + (Math.abs(p - .586) < .02 ? " This is the best any policy can do in this fog." : ""); };
      const off = listen(model, ["p", "eps"], draw); return () => { stop(); off(); };
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    p = traitlets.Float(0.3).tag(sync=True)
    eps = traitlets.Float(0.1).tag(sync=True)


@app.class_definition(hide_code=True)
class Lab(anywidget.AnyWidget):
    """Train a real PPO in the page, with any trick switched on or off."""

    _esm = (
        BASE
        + LAB
        + r"""
    const GROUPS = [["Judge", [["critic", "critic"], ["gae", "GAE λ = 0.95"], ["advnorm", "normalise advantages"], ["timeout", "time-out is not a fall"]]],
      ["Leash", [["clip", "clip ε = 0.2"], ["kstop", "stop passes at KL 0.03"]]], ["Scale", [["obsnorm", "normalise what it sees"], ["rewscale", "scale rewards"]]],
      ["Network", [["smallinit", "tiny last layer"], ["ortho", "orthogonal start"]]], ["Step", [["anneal", "shrink step size"], ["gradclip", "cap the gradient"]]], ["Extras", [["entropy", "entropy bonus"], ["vclip", "clip the critic"]]]];
    function render({ model, el }) {
      const root = div("pg"), svg = make("svg", { viewBox: "0 0 740 318" }), g = make("g"), ice = make("g"), say = div("say"), bar = div("bar"), menu = div("");
      let S = null, past = [], stop = () => {}, seed = 0, on = { ...model.get("tricks") }, tick = 0, busy = false; const chips = {};
      const sync = () => { model.set("tricks", { ...on }); model.save_changes(); };
      GROUPS.forEach(([name, list]) => { const row = div("bar"), b = document.createElement("span"); b.textContent = name; b.style.cssText = "width:58px;opacity:.7"; row.append(b); list.forEach(([k, t]) => { const c = button(t, () => { on[k] = on[k] ? 0 : 1; paint(); sync(); }); chips[k] = c; row.append(c); }); menu.append(row); });
      const all = v => () => { for (const k in on) on[k] = v ? TRICKS[k] : 0; paint(); sync(); };
      const go = button("Train", () => { if (busy) return; stop(); if (S) past = [...past.slice(-3), S.log.map(r => r.score)]; busy = true; go.disabled = true; S = start(on, seed++); stop = loop(() => { step(S); stones(S.it % S.h.T); draw(); if (S.it < S.h.iters) return true; busy = false; go.disabled = false; done(); stop(); tick = 0; stop = loop(() => { stones(tick++ % S.h.T); return tick < 6 * S.h.T; }, 90); }, 16); });
      go.style.fontWeight = 700; bar.append(go, button("Usual tricks", all(1)), button("No tricks", all(0)), button("Clear old runs", () => { past = []; draw(); }));
      svg.append(ice, g); root.append(menu, bar, svg, say); el.append(root);
      const PX = x => 40 + x / 10 * 580;
      const stones = t => { ice.replaceChildren(make("rect", { x: 40, y: 34, width: 580, height: 30, fill: C.pi, opacity: .12 }), make("rect", { x: 620, y: 34, width: 100, height: 30, fill: C.bad, opacity: .15 }), make("text", { x: 40, y: 20, class: "big" }, "16 stones, playing with the current policy"), make("text", { x: 670, y: 53, "text-anchor": "middle" }, "drop"));
        if (S && S.lanes) S.lanes.forEach((L, i) => { const q = L[t]; ice.append(make("circle", { cx: q.dead ? 640 + i * 4 : PX(Math.min(q.xx, 10)), cy: 38 + i * 1.5, r: 6, fill: q.dead ? C.bad : C.pi, stroke: "white", opacity: .85 })); }); };
      const paint = () => { for (const k in chips) chips[k].setAttribute("aria-pressed", !!on[k]); };
      const draw = () => { g.replaceChildren(); const t = (x, y, s, a = {}) => g.append(make("text", { x, y, ...a }, s)), IX = (x0, i) => x0 + i / 59 * 320, Y = v => 270 - clamp(v, -8, 40) / 40 * 160;
        t(40, 94, "score of a game (at most 40)", { class: "big" }); [0, 10, 20, 30, 40].forEach(v => { g.append(make("line", { x1: 40, x2: 360, y1: Y(v), y2: Y(v), class: "grid" })); t(34, Y(v) + 4, v, { "text-anchor": "end" }); });
        past.forEach(p => g.append(make("polyline", { points: path(p.map((v, i) => [IX(40, i), Y(v)])), fill: "none", stroke: C.old, opacity: .6, "stroke-width": 1.5 })));
        t(410, 94, "how far each update moved (KL)", { class: "big" }); const K = v => 270 - (Math.log10(clamp(v, 1e-4, 100)) + 4) / 6 * 160; [[1e-4, "0.0001"], [1e-2, "0.01"], [1, "1"], [100, "100"]].forEach(([v, s]) => { g.append(make("line", { x1: 410, x2: 730, y1: K(v), y2: K(v), class: "grid" })); t(406, K(v) + 4, s, { "text-anchor": "end" }); });
        g.append(make("rect", { x: 410, y: K(100), width: 320, height: K(.1) - K(100), fill: C.bad, opacity: .1 })); t(726, K(20), "the policy jumped", { "text-anchor": "end" });
        if (S) { g.append(make("polyline", { points: path(S.log.map((r, i) => [IX(40, i), Y(r.score)])), fill: "none", stroke: C.pi, "stroke-width": 3 }), make("polyline", { points: path(S.log.map((r, i) => [IX(410, i), K(r.kl)])), fill: "none", stroke: C.pi, "stroke-width": 2 })); }
        t(200, 306, "round of training (512 turns each)", { "text-anchor": "middle" }); t(570, 306, "blue: this run, grey: earlier runs", { "text-anchor": "middle" }); };
      const done = () => { const L = S.log, m = L.slice(-10).reduce((a, r) => a + r.score, 0) / 10, k = Math.max(...L.map(r => r.kl)), best = Math.max(...L.map(r => r.score)), f = L.at(-1).falls;
        const why = m >= 30 ? "It parks close to the edge." : k > 1 ? `One update moved the policy by KL ${k.toFixed(1)}, far outside what its data could judge.` : best > m + 8 ? "It was doing better, then lost it." : m > 15 ? "It plays safe, or falls often." : "It never found a good way to play.";
        say.textContent = `Final score ${m.toFixed(1)}. ${why} Falls in the last round: ${Math.round(f * 100)}% of games. Press Train again for another random start.`; model.set("result", { score: m, used: Object.values(S.o).filter(v => v).length, seed }); model.save_changes(); };
      paint(); stones(0); draw(); say.textContent = "Press Train. Then switch one trick off and train again: the old curve stays, in grey.";
      return () => stop();
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    tricks = traitlets.Dict({}).tag(sync=True)
    result = traitlets.Dict({}).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Policy gradients, from REINFORCE to PPO

    An agent acts, gets paid, and does more of what paid. Making that simple idea stable took 25 years and four algorithms.

    The example throughout: **slide a stone across the ice and stop it as close to a cliff edge as you dare.** Closer pays more. Over the edge, you lose.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Policy gradient<br/>do more of what paid"] -->|"judge each turn,<br/>not the whole game"| B["2. Actor-critic<br/>better than expected?"]
        B -->|"right direction,<br/>but how far?"| C["3. Trust region<br/>stay where the data is"]
        C -->|"same leash,<br/>one line of code"| D["4. PPO<br/>clip the ratio"]
        D -->|"or learn values<br/>instead"| E["5. Against DQN"]
        D -->|"make it work<br/>in practice"| F["6. PPO's tricks"]
    """)
    return


@app.cell(hide_code=True)
def _():
    ref_mu = mo.ui.slider(-3, 3, 0.1, value=1.0, label=r"middle $\mu$", show_value=True)
    ref_sd = mo.ui.slider(0.3, 2.5, 0.1, value=1.0, label=r"spread $\sigma$", show_value=True)
    ref_gamma = mo.ui.slider(0, 0.99, 0.01, value=0.9, label=r"discount $\gamma$", show_value=True)
    return ref_gamma, ref_mu, ref_sd


@app.cell(hide_code=True)
def _(ref_gamma, ref_mu, ref_sd):
    _x = np.linspace(-6, 6, 241)
    _m, _s, _g = ref_mu.value, ref_sd.value, ref_gamma.value
    _bells = pd.DataFrame(
        {
            "x": np.r_[_x, _x],
            "chance": np.r_[np.exp(-(_x**2) / 2) / 2.5066, np.exp(-(((_x - _m) / _s) ** 2) / 2) / 2.5066 / _s],
            "bell": ["old: middle 0, spread 1"] * 241 + ["new"] * 241,
        }
    )
    _two = (
        alt.Chart(_bells)
        .mark_area(opacity=0.3, line=True)
        .encode(
            x=alt.X("x", title=None),
            y=alt.Y("chance", stack=None),
            color=alt.Color(
                "bell",
                scale=alt.Scale(domain=["old: middle 0, spread 1", "new"], range=[OLD, POLICY]),
                legend=alt.Legend(orient="top", title=None),
            ),
        )
        .properties(width=440, height=150)
    )
    _kl = np.log(_s) + (1 + _m**2) / (2 * _s**2) - 0.5
    _weights = (
        alt.Chart(pd.DataFrame({"turns from now": range(30), "weight": _g ** np.arange(30)}))
        .mark_bar(color=CRITIC)
        .encode(x="turns from now:O", y=alt.Y("weight", scale=alt.Scale(domain=[0, 1])))
        .properties(width=440, height=130)
    )
    mo.accordion(
        {
            "Optional refresher: policy, average, slope": mo.md(
                r"""
                - A **policy** $\pi(a \mid s)$ gives the chance of each action $a$ in situation $s$. $\theta$ stands for its adjustable numbers.
                - $\mathbb{E}[x]$ is the **average** of $x$ over many tries: each value times its chance, added up. For a smooth range of values, the sum is an area, written $\int$.
                - $\nabla_\theta J$ is the **slope** of $J$ for each number in $\theta$. Moving along it raises $J$ fastest.
                - A **neural network** is a function with many adjustable numbers. Training nudges each along its slope.
                """
            ),
            "Optional refresher: the slope of a logarithm": mo.md(
                r"""
                $(\log x)' = \dfrac1x$, so by the chain rule $(\log f)' = \dfrac{f'}{f}$. This is the change **relative to the size**: from 0.01 to 0.02 is a big change, from 0.50 to 0.51 a small one.
                """
            ),
            "Optional refresher: bells, and how far apart two of them are": mo.vstack(
                [
                    mo.md(r"A bell curve has a middle $\mu$ and a spread $\sigma$. The **KL divergence** measures how different two sets of chances are: 0 means identical."),
                    mo.hstack([ref_mu, ref_sd], justify="start"),
                    _two,
                    mo.md(rf"KL(old, new) $= \log\dfrac{{\sigma'}}{{\sigma}} + \dfrac{{\sigma^2 + (\mu-\mu')^2}}{{2\sigma'^2}} - \dfrac12 = {_kl:.3f}$. With narrower bells, the same shift counts for more."),
                ]
            ),
            "Optional refresher: money later is worth less": mo.vstack(
                [
                    mo.md(r"A payment $k$ turns from now counts $\gamma^k$ times. A small $\gamma$ is impatient."),
                    ref_gamma,
                    _weights,
                    mo.md(rf"Being paid 1 every turn, forever, is worth $1/(1-\gamma) = {1 / (1 - _g):.1f}$."),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Policy gradient: do more of what paid

    One push, one stopping point. The policy is a **bell** of possible stopping points, so it tries different things. Each stone pulls the bell towards itself, as strongly as it paid.
    """)
    return


@app.cell(hide_code=True)
def _():
    throw = mo.ui.anywidget(Throw())
    mo.vstack([throw])
    return (throw,)


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Try this: six things to notice": mo.md(r"""
            1. **Throw, then move.** Every stone that paid pulls the bell to itself, even a poor one. Only the average points the right way.
            2. **Compare with the average.** Now poor stones push away (red). The pulls get shorter, but the average still points the same way.
            3. **Shrink the spread to 0.2 and run.** Pulls grow like $1/\sigma$, so the bell jumps around.
            4. **Raise the step size to 20 and run a few times.** The bell is thrown about. If it lands over the edge or behind the start, all stones pay the same, and it stays lost.
            5. **Two good spots.** From 4 m it usually climbs the nearer, smaller hill.
            6. **Hidden prize.** With spread 1, no stone reaches it. With spread 3, some do.
            """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    pg_step = mo.ui.slider(1, 6, 1, value=1, label="reveal proof", show_value=True)
    mo.md(r"""
    ### Why does pulling towards paid stones work?

    The payoff has a cliff, so it has no useful slope. The **average** payoff is smooth, because changing $\mu$ changes only the chances. The picture uses your bell from above.
    """)
    return (pg_step,)


@app.cell(hide_code=True)
def _(pg_step, throw):
    _v = throw.value
    _m, _s = _v["mu"], _v["sigma"]
    _a = np.linspace(-2, 16, 721)
    _pay = {
        "cliff": np.where(_a < 0, 0, np.where(_a <= 10, _a / 10, -1.0)),
        "two": 0.5 * np.exp(-((_a - 3) ** 2)) + np.exp(-((_a - 9) ** 2)),
        "hidden": ((_a >= 8.5) & (_a <= 9.5)) * 1.0,
    }[_v["game"]]
    _bell = np.exp(-(((_a - _m) / _s) ** 2) / 2) / 2.5066 / _s
    _score = (_a - _m) / _s**2
    _k = pg_step.value
    _curve, _name = [
        (_bell * _pay, "chance × payoff"),
        (_bell * _score * _pay, "change of chance × payoff"),
        (_bell * _score * _pay, "chance × relative change × payoff"),
        (_bell * _score * _pay, "chance × relative change × payoff"),
        (_score, "pull: (a − μ) / σ²"),
        (_bell * _score, "chance × pull (no payoff)"),
    ][_k - 1]
    _sides = [("up", np.maximum(_curve, 0)), ("down", np.minimum(_curve, 0))]
    _data = pd.concat([pd.DataFrame({"a": _a, "y": y, "side": n}) for n, y in _sides])
    _x = alt.X("a", title="stopping point a (m)")
    if _k == 5:
        _area = alt.Chart(pd.DataFrame({"a": _a, "y": _curve})).mark_line(color=POLICY, strokeWidth=3).encode(x=_x, y=alt.Y("y", title=_name))
    else:
        _color = alt.Color("side", scale=alt.Scale(domain=["up", "down"], range=[GOOD, BAD]), legend=None)
        _area = alt.Chart(_data).mark_area(opacity=0.5).encode(x=_x, y=alt.Y("y", title=_name, stack=None), color=_color)
    _total = float(_curve.sum() * (_a[1] - _a[0]))
    _note = (
        mo.md("a straight line: stones right of the middle pull right")
        if _k == 5
        else mo.md(rf"area (teal minus red) = **{_total:.3f}**" + {1: ": the average payoff $J$", 6: ": always zero"}.get(_k, ": the slope of $J$"))
    )
    reveal(
        pg_step,
        [
            r"**1.** Average payoff: $\;J(\mu) = \displaystyle\int \pi_\mu(a)\, r(a)\, da$",
            r"**2.** Payoffs don't depend on $\mu$, only chances do: $\;J' = \displaystyle\int \pi_\mu'(a)\, r(a)\, da$. But $\pi'$ is negative in places, so it is no chance: we can't sample from it.",
            r"**3.** The trick: $\;(\log \pi)' = \pi'/\pi\;$ gives $\;\pi' = \pi\,(\log \pi)'$",
            r"**4.** So $\;J' = \displaystyle\int \pi\,(\log\pi)'\, r\, da = \mathbb{E}\big[(\log \pi_\mu(a))'\, r(a)\big]$. An average over our own throws!",
            r"**5.** For a bell, $\;(\log\pi_\mu(a))' = \dfrac{a - \mu}{\sigma^2}$: a pull towards the stone.",
            r"**6.** Subtracting any fixed $b$ from $r$ is free: $\;\mathbb{E}[(\log\pi)'\, b] = b\displaystyle\int \pi' = b\Big(\int \pi\Big)' = b\,(1)' = 0\qquad\blacksquare$",
        ],
        mo.vstack([_area.properties(width=290, height=190), _note]),
    )
    return


@app.cell(hide_code=True)
def _():
    mo.callout(
        mo.md(r"""
        **REINFORCE** ([Williams, 1992](https://doi.org/10.1007/BF00992696)): play, then $\;\theta \leftarrow \theta + \alpha\,(r - b)\,\nabla_\theta \log \pi_\theta(a)$.

        **It fails when** tries never find a reward, when all of them pay the same, when a nearer, smaller hill is in the way, or when the noise of a few stones is larger than the slope.
        """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Actor-critic: better than expected?

    Section 1 judged one push. Now play **many turns** on ten cells of ice: go back, hold, or push. A push moves 1 cell, but 1 time in 5 it slips 2. Each turn pays cell ÷ 9, a fall costs 3, and $\gamma = 0.9$.

    If a game ends in a fall, which turn was to blame? A **critic** $V(s)$ guesses what each cell is worth, so each turn can be compared with the guess. The player here is careless: it pushes 60% of the time, holds 25%, goes back 15%.
    """)
    return


@app.cell(hide_code=True)
def _():
    CARELESS = np.tile([0.15, 0.25, 0.60], (10, 1))
    V_TRUE = true_value(CARELESS)

    def _play(n=4000, turns=40):
        rng = np.random.default_rng(0)
        s, a = rng.integers(0, 10, n), rng.integers(0, 3, n)
        alive = np.ones(n, bool)
        cells, pays, live, acts = [s], [], [alive], [a]
        for _ in range(turns):
            jump = np.where(a == 0, -1, np.where(a == 1, 0, 1 + (rng.random(n) < 0.2)))
            nxt = np.maximum(0, s + jump)
            fell = nxt > 9
            pays.append(np.where(alive, np.where(fell, -3.0, nxt / 9), 0.0))
            alive = alive & ~fell
            s = np.where(alive, nxt, 0)
            a = rng.choice(3, n, p=CARELESS[0])
            cells.append(s)
            live.append(alive)
            acts.append(a)
        return np.array(cells), np.array(pays), np.array(live), np.array(acts)

    GAMES = _play()
    critic = mo.ui.anywidget(Critic(truth=[round(float(v), 3) for v in V_TRUE], guess=[4.0] * 10))
    lam = mo.ui.slider(0, 1, 0.05, value=0.5, label=r"trust in real payments $\lambda$ (0: only the critic, 1: only what happened)", show_value=True, full_width=True)
    mo.vstack([critic, lam])
    return CARELESS, GAMES, V_TRUE, critic, lam


@app.function(hide_code=True)
def expected_credit(guess, policy, lam, gamma=0.9):
    """Average GAE credit of every action in every cell, exactly, for any critic."""
    chance, pay = ice()
    moves, wage = np.einsum("sa,san->sn", policy, chance), (policy * pay).sum(1)
    surprise = wage + gamma * moves @ guess - guess
    later = np.linalg.solve(np.eye(10) - gamma * lam * moves, surprise)
    return pay + gamma * chance @ guess - guess[:, None] + gamma * lam * chance @ later


@app.function(hide_code=True)
def sampled_credit(games, guess, lam, gamma=0.9):
    """GAE credit of the first turn of every recorded game."""
    cells, pays, live, _ = games
    worth = guess[cells] * live
    surprise = (pays + gamma * worth[1:] - worth[:-1]) * live[:-1]
    return ((gamma * lam) ** np.arange(len(pays))) @ surprise


@app.cell(hide_code=True)
def _(CARELESS, GAMES, V_TRUE, critic, lam):
    _guess = np.array(critic.value["guess"], dtype=float)
    _s0, _a0 = GAMES[0][0], GAMES[3][0]
    _true = expected_credit(V_TRUE, CARELESS, 1.0)
    _rows = []
    for _l in np.linspace(0, 1, 11):
        _mean = expected_credit(_guess, CARELESS, _l)
        _fair = _mean - (CARELESS * _mean).sum(1, keepdims=True)  # an offset per cell is a free baseline
        _wrong = float(((_fair - _true)[_s0, _a0] ** 2).mean())
        _luck = float(((sampled_credit(GAMES, _guess, _l) - _mean[_s0, _a0]) ** 2).mean())
        _rows += [(_l, _wrong, "critic's mistakes (bias²)"), (_l, _luck, "luck (variance)"), (_l, _wrong + _luck, "both")]
    _err = pd.DataFrame(_rows, columns=["λ", "squared error", "from"])
    _lines = (
        alt.Chart(_err)
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x="λ",
            y=alt.Y("squared error", title="squared error of one credit"),
            color=alt.Color("from", scale=alt.Scale(domain=["critic's mistakes (bias²)", "luck (variance)", "both"], range=[CRITIC, OLD, POLICY]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["from", "λ", alt.Tooltip("squared error", format=".2f")],
        )
    )
    _rule = alt.Chart(pd.DataFrame({"λ": [lam.value]})).mark_rule(strokeDash=[4, 4], color=OLD).encode(x="λ")

    _credit = expected_credit(_guess, CARELESS, lam.value)
    _best, _should = _credit.argmax(1), _true.argmax(1)
    _loss = np.array([_true[i, _should[i]] - _true[i, _best[i]] for i in range(10)])
    _ok = _loss < 0.02
    _lesson = pd.DataFrame(
        {
            "cell": range(10),
            "arrow": [["← back", "hold", "push →"][i] for i in _best],
            "truth": [["back", "hold", "push"][i] for i in _should],
            "verdict": np.where(_ok, "right", "wrong"),
        }
    )
    _cells = alt.Chart(_lesson).encode(y=alt.Y("cell:O", title="cell"), tooltip=["cell", "arrow", "truth"])
    _color = alt.Color("verdict", scale=alt.Scale(domain=["right", "wrong"], range=[GOOD, BAD]), legend=alt.Legend(orient="top", title=None))
    _teach = _cells.mark_bar(opacity=0.25, size=16).encode(color=_color) + _cells.mark_text(fontSize=13, fontWeight="bold").encode(
        text="arrow", x=alt.value(75), color=_color
    )
    _bad = int((~_ok).sum())
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.vstack([mo.md("**How wrong is the credit of a single turn?**"), (_lines + _rule).properties(width=330, height=220), mo.md("<small>A constant error per cell is not counted: section 1 showed it is free.</small>")]),
                    mo.vstack([mo.md("**What this critic teaches, on average**"), _teach.properties(width=150, height=220)]),
                ],
                justify="start",
                gap=2,
                wrap=True,
            ),
            mo.callout(
                mo.md(
                    f"The critic teaches the wrong move in **{_bad}** of 10 cells. Raise λ, or fix the critic."
                    if _bad
                    else "Every cell learns the right next move. Now see how far you can lower λ to get rid of the luck."
                ),
                kind="danger" if _bad else "success",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    gae_step = mo.ui.slider(1, 5, 1, value=1, label="reveal proof", show_value=True)
    mo.md(r"""
    ### Where λ comes from

    The **surprise** $\delta_t$ is what a turn paid, plus the guess for where it led, minus the guess for where it was. Adding up surprises makes the guesses cancel.
    """)
    return (gae_step,)


@app.cell(hide_code=True)
def _(gae_step):
    reveal(
        gae_step,
        [
            r"**1.** Surprise: $\;\delta_t = r_t + \gamma V_{t+1} - V_t$",
            r"**2.** Two in a row: $\;\delta_t + \gamma\delta_{t+1} = r_t + \cancel{\gamma V_{t+1}} - V_t + \gamma r_{t+1} + \gamma^2 V_{t+2} - \cancel{\gamma V_{t+1}}$",
            r"**3.** All of them: $\;\displaystyle\sum_k \gamma^k \delta_{t+k} = \underbrace{r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots}_{\text{what really came}} - V_t$. The critic is only a baseline here, so by section 1 its mistakes do no harm. But all the luck is in.",
            r"**4.** Only the first: $\;\delta_t$. Little luck, but if $V_{t+1}$ is wrong, so is the credit.",
            r"**5.** In between, fade out later surprises: $\;\hat A_t = \displaystyle\sum_k (\gamma\lambda)^k \delta_{t+k}$. This is **generalised advantage estimation** ([GAE](https://arxiv.org/abs/1506.02438)): $\lambda = 1$ gives line 3, $\lambda = 0$ gives line 4. $\blacksquare$",
        ],
    )
    return


@app.cell(hide_code=True)
def _():
    GAE_CODE = dedent("""
        def gae(rewards, values, gamma=0.9, lam=0.5):
            credit = np.zeros(len(rewards))
            running = 0.0
            for t in reversed(range(len(rewards))):
                surprise = rewards[t] + gamma * values[t + 1] - values[t]
                running = surprise + gamma * lam * running
                credit[t] = running
            return credit
    """).strip()
    GAE_CELLS = [5, 6, 6, 7, 9]
    _pay = [0.67, 0.67, 0.78, 1.0, -3.0]
    _worth = [4.0, 3.5, 3.5, 2.7, 0.2, 0.0]
    GAE_FRAMES, _ = trace(GAE_CODE, f"gae({_pay}, {_worth})")
    code_step = mo.ui.slider(0, len(GAE_FRAMES) - 1, value=14, label="step", show_value=True)
    mo.md("The whole critic step in code, working **backwards** through one game. The last push fell off the edge.")
    return GAE_CELLS, GAE_CODE, GAE_FRAMES, code_step


@app.cell(hide_code=True)
def _(GAE_CELLS, GAE_CODE, GAE_FRAMES, code_step):
    _line, _now = GAE_FRAMES[code_step.value]
    _credit = _now.get("credit", np.zeros(5))
    _bars = pd.DataFrame(
        {
            "turn": [f"{i + 1}: cell {c}" for i, c in enumerate(GAE_CELLS)],
            "credit": _credit,
            "sign": np.where(_credit >= 0, "better than expected", "worse than expected"),
            "now": [i == _now.get("t", -1) for i in range(5)],
        }
    )
    _chart = (
        alt.Chart(_bars)
        .mark_bar(size=34)
        .encode(
            x=alt.X("turn:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("credit", scale=alt.Scale(domain=[-3.6, 1])),
            color=alt.Color("sign", scale=alt.Scale(domain=["better than expected", "worse than expected"], range=[GOOD, BAD]), legend=alt.Legend(orient="top", title=None)),
            stroke=alt.condition("datum.now", alt.value(POLICY), alt.value(None)),
            strokeWidth=alt.value(3),
        )
        .properties(width=360, height=190)
    )
    _vars = ", ".join(f"{k} = {float(_now[k]):.2f}" for k in ("surprise", "running") if k in _now) or "nothing computed yet"
    mo.vstack([code_step, mo.hstack([show_lines(GAE_CODE, _line), mo.vstack([_chart, mo.md(f"`{_vars}`")])], widths=[1, 1], align="center", wrap=True)])
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.callout(
                mo.md(r"""
                **Actor-critic**: the actor follows $\;\nabla_\theta \log \pi_\theta(a_t \mid s_t)\, \hat A_t$, and the critic is fitted to what really came. A2C and A3C ([Mnih et al., 2016](https://arxiv.org/abs/1602.01783)) do this with many games in parallel.

                **It fails when** the critic is wrong and trusted too much (low λ), or lags behind a policy that changes fast. Two learners can also mislead each other: a bad critic makes a bad actor, which collects bad data for the critic.
                """),
                kind="info",
            ),
            mo.accordion(
                {
                    "Why don't we need to know how the ice works?": mo.md(r"""
                    The chance of a whole game is a product: $\;p(\text{game}) = \prod_t \pi_\theta(a_t \mid s_t)\; p(s_{t+1} \mid s_t, a_t)$.

                    Its logarithm is a sum: $\;\sum_t \log \pi_\theta(a_t \mid s_t) + \sum_t \log p(s_{t+1} \mid s_t, a_t)$.

                    The second sum, the physics of the ice, doesn't contain $\theta$, so its slope is 0. What is left uses only the policy's own chances. Methods like this are called **model-free**.
                    """)
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Trust region: how far can you step?

    Section 2 gave a good direction. But a policy also **collects its own data**: one step too far, and all later stones land where nothing can be learned.

    Each point of the map is a policy. Teal areas pay, red areas fall. The right map is what 40 stones from the current policy say about every other policy.
    """)
    return


@app.cell(hide_code=True)
def _():
    leash = mo.ui.anywidget(Leash())
    mo.vstack([leash])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Try this: four things to notice": mo.md(r"""
            1. **Compare the two maps.** Few stones were thrown past the edge, so the right map barely knows about the drop. Inside the ring, the maps agree.
            2. **Drag the dot down** (small spread). The ring shrinks: narrow bells stop overlapping after a tiny move. The gold arrow does not shrink; it grows.
            3. **Run 40 steps, a few times.** Gold gets near the edge and its bell narrows. Now the same step size throws it far away, sometimes to where nothing pays. Blue's steps shrink with its bell.
            4. **Set the leash to 0.5.** Now blue trusts its 40 stones too far, and usually ends lower.
            """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    natural_step = mo.ui.slider(1, 4, 1, value=1, label="reveal proof", show_value=True)
    mo.md(r"""
    ### The best step on a leash

    Measure distance by how much the **chances** change, not the numbers $\theta$. That is KL. What is the best step $d$ with KL at most $\delta$?
    """)
    return (natural_step,)


@app.cell(hide_code=True)
def _(natural_step):
    _t = np.linspace(0, 2 * np.pi, 121)
    _g = np.array([1.0, 0.7])
    _stretched = natural_step.value in (1, 4)
    _f = np.array([4.0, 0.8]) if _stretched else np.ones(2)
    _slope = _g if _stretched else _g / np.sqrt([4.0, 0.8])
    _ring = np.c_[np.cos(_t), np.sin(_t)] / np.sqrt(_f)
    _step = _slope / _f / np.sqrt((_slope**2 / _f).sum())
    _plain = _slope / np.linalg.norm(_slope) * (1 if not _stretched else 1 / np.sqrt((_slope**2 * _f).sum() / (_slope**2).sum()))
    _axis = alt.Scale(domain=[-1.3, 1.3])
    _names = ("change of μ", "change of σ") if _stretched else ("change of μ, in units of KL", "change of σ, in units of KL")
    _base = alt.Chart(pd.DataFrame({"x": _ring[:, 0], "y": _ring[:, 1], "i": range(121)})).mark_line(color=POLICY, strokeWidth=2.5).encode(
        x=alt.X("x", scale=_axis, title=_names[0]), y=alt.Y("y", scale=_axis, title=_names[1]), order="i"
    )
    _arrows = pd.DataFrame(
        {"x": [0, _step[0], 0, _plain[0]], "y": [0, _step[1], 0, _plain[1]], "step": ["best on the leash"] * 2 + ["plain slope"] * 2}
    )
    if not _stretched:
        _arrows = _arrows[:2]
    _lines = (
        alt.Chart(_arrows)
        .mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=3)
        .encode(x="x", y="y", color=alt.Color("step", scale=alt.Scale(domain=["best on the leash", "plain slope"], range=[POLICY, PLAIN]), legend=alt.Legend(orient="top", title=None)))
    )
    reveal(
        natural_step,
        [
            r"**1.** For a small step $d$: gain $\approx g^\top d$, and KL $\approx \tfrac12 d^\top F d$. For our bell, $F = \begin{pmatrix} 1/\sigma^2 & 0 \\ 0 & 2/\sigma^2 \end{pmatrix}$. The leash is an **ellipse**.",
            r"**2.** Change units, $u = F^{1/2} d$. Now KL $= \tfrac12 |u|^2$: the ellipse becomes a circle of radius $\sqrt{2\delta}$. The gain is $(F^{-1/2} g)^\top u$.",
            r"**3.** On a circle, the best direction is straight along the slope: $\;u = \sqrt{2\delta}\;\dfrac{F^{-1/2} g}{|F^{-1/2} g|}$",
            r"**4.** Change back: $\;d = \sqrt{\dfrac{2\delta}{g^\top F^{-1} g}}\; F^{-1} g\qquad\blacksquare$. This direction is the **natural gradient**.",
        ],
        (_base + _lines).properties(width=250, height=250),
    )
    return


@app.cell(hide_code=True)
def _():
    pdl_mix = mo.ui.slider(0, 1, 0.05, value=0.3, label="how much bolder the new player is", show_value=True)
    pdl_step = mo.ui.slider(1, 4, 1, value=1, label="reveal proof", show_value=True)
    mo.md(r"""
    ### With many turns, old data lies for a second reason

    A new policy also **visits different cells**. On the ten cells, mix the careless player with one that always pushes, and compare the real gain with the gain predicted from old visits.
    """)
    return pdl_mix, pdl_step


@app.cell(hide_code=True)
def _(CARELESS, V_TRUE, pdl_mix, pdl_step):
    _chance, _ = ice()
    _credit = expected_credit(V_TRUE, CARELESS, 1.0)
    _bold = np.tile([0.0, 0.0, 1.0], (10, 1))

    def _visits(policy):
        moves = np.einsum("sa,san->sn", policy, _chance)
        return np.linalg.solve(np.eye(10) - 0.9 * moves.T, np.eye(10)[0])

    _rows = []
    for _t in np.linspace(0, 1, 21):
        _new = (1 - _t) * CARELESS + _t * _bold
        _gain = (_new * _credit).sum(1)
        _rows += [(_t, float(true_value(_new)[0] - V_TRUE[0]), "real gain"), (_t, float(_visits(CARELESS) @ _gain), "predicted from old visits")]
    _data = pd.DataFrame(_rows, columns=["bolder", "gain", "line"])
    _chart = (
        alt.Chart(_data)
        .mark_line(strokeWidth=3)
        .encode(
            x=alt.X("bolder", title="share of “always push”"),
            y="gain",
            color=alt.Color("line", scale=alt.Scale(domain=["real gain", "predicted from old visits"], range=[OLD, PLAIN]), legend=alt.Legend(orient="top", title=None)),
        )
    )
    _here = _data[np.isclose(_data["bolder"], pdl_mix.value)]
    _dots = alt.Chart(_here).mark_circle(size=110, opacity=1).encode(x="bolder", y="gain", color="line")
    _real, _said = _here["gain"].to_numpy()
    reveal(
        pdl_step,
        [
            r"**1.** Play with the **new** policy, but score each turn with the **old** critic. By section 2, the surprises add up to: what really came, minus $V_{\text{old}}(s_0)$.",
            r"**2.** On average, a turn's surprise is its old advantage $A_{\text{old}}(s, a)$. So $\;J_{\text{new}} - J_{\text{old}} = \mathbb{E}_{\text{new}}\Big[\displaystyle\sum_t \gamma^t A_{\text{old}}(s_t, a_t)\Big]\;$ exactly.",
            r"**3.** But this needs cells visited by the new policy. Using the old visits instead gives a prediction $L$ with the same value and the same slope at the start.",
            r"**4.** The error is limited: $\;J_{\text{new}} - J_{\text{old}} \ge L - C \cdot \max_s \mathrm{KL}\;$ with $C = \dfrac{4\gamma \max|A|}{(1-\gamma)^2}$ ([proved in the TRPO paper](https://arxiv.org/abs/1502.05477)). So improving $L$ on a short leash improves $J$.",
        ],
        mo.vstack([pdl_mix, (_chart + _dots).properties(width=280, height=190), mo.md(f"real gain **{_real:.2f}**, predicted **{_said:.2f}**")]),
    )
    return


@app.cell(hide_code=True)
def _(CARELESS, V_TRUE):
    _c = 4 * 0.9 * np.abs(expected_credit(V_TRUE, CARELESS, 1.0)).max() / 0.01
    mo.callout(
        mo.md(rf"""
        **TRPO** ([Schulman et al., 2015](https://arxiv.org/abs/1502.05477)): maximise $\;\mathbb{{E}}\Big[\dfrac{{\pi_{{\text{{new}}}}(a \mid s)}}{{\pi_{{\text{{old}}}}(a \mid s)}} \hat A\Big]\;$ with average KL $\le \delta$. It takes the natural step, then halves it until the KL is within bounds and the prediction improved. The proof's own penalty is far too careful to use (here $C \approx {_c:.0f}$), so $\delta$, often 0.01, is set by hand.

        **It fails when** networks are large: $F^{{-1}}g$ needs many extra passes for each step. It is awkward when actor and critic share a network, and with dropout. And like section 1, it can't find a reward it never sees.
        """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. PPO: the same leash in one line

    TRPO measures the leash and solves for the step. **PPO** just stops rewarding a stone once its chance has changed enough. It watches the ratio $\;r = \dfrac{\pi_{\text{new}}(a)}{\pi_{\text{old}}(a)}$.

    Drag the new policy. The old one threw the stones.
    """)
    return


@app.cell(hide_code=True)
def _():
    clipper = mo.ui.anywidget(Clip())
    mo.vstack([clipper])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Try this: four things to notice": mo.md(r"""
            1. **60 passes, no clip.** The stones promise more and more (gold), while the truth falls off the cliff.
            2. **60 passes, clipped.** Good stones go hollow one by one, and the pull fades out. The policy stops early.
            3. **Drag far right.** Some ratios are still huge. The clip never *forbids* a big move; it only stops *asking* for one.
            4. **Click a red stone and drag towards it.** Its ratio grows, but the blue line has no flat part there: mistakes keep pulling back.
            """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    clip_step = mo.ui.slider(1, 4, 1, value=1, label="reveal proof", show_value=True)
    clip_ratio = mo.ui.slider(0, 2, 0.05, value=1.4, label="ratio $r$", show_value=True)
    clip_sign = mo.ui.radio({"better than average (A = +1)": 1, "worse than average (A = −1)": -1}, value="better than average (A = +1)")
    mo.md(r"""
    ### Why a clip *and* a minimum?

    $$L^{\text{CLIP}} = \mathbb{E}\Big[\min\big(r\hat A,\;\; \text{clip}(r,\, 1-\varepsilon,\, 1+\varepsilon)\,\hat A\big)\Big]$$
    """)
    return clip_ratio, clip_sign, clip_step


@app.cell(hide_code=True)
def _(clip_ratio, clip_sign, clip_step):
    _r = np.linspace(0, 2, 201)
    _sign, _at = clip_sign.value, clip_ratio.value
    _curves = pd.DataFrame(
        {
            "r": np.tile(_r, 3),
            "y": np.r_[_r * _sign, np.clip(_r, 0.8, 1.2) * _sign, np.minimum(_r * _sign, np.clip(_r, 0.8, 1.2) * _sign)],
            "line": ["no clip"] * 201 + ["clip alone"] * 201 + ["PPO: the smaller one"] * 201,
        }
    )
    _scale = alt.Scale(domain=["no clip", "clip alone", "PPO: the smaller one"], range=[PLAIN, OLD, POLICY])
    _plot = (
        alt.Chart(_curves)
        .mark_line()
        .encode(
            x=alt.X("r", title="ratio r"),
            y=alt.Y("y", title="objective", scale=alt.Scale(domain=[-2, 2])),
            color=alt.Color("line", scale=_scale, legend=alt.Legend(orient="top", title=None, columns=2)),
            strokeWidth=alt.condition("datum.line == 'PPO: the smaller one'", alt.value(4), alt.value(1.5)),
        )
    )
    _y = min(_at * _sign, float(np.clip(_at, 0.8, 1.2)) * _sign)
    _dot = alt.Chart(pd.DataFrame({"r": [_at], "y": [_y]})).mark_circle(size=140, opacity=1, color=GOOD if _sign > 0 else BAD).encode(x="r", y="y")
    _quiet = (_sign > 0 and _at > 1.2) or (_sign < 0 and _at < 0.8)
    _why = "flat: this stone no longer pulls." if _quiet else f"slope {'+' if _sign > 0 else '−'}1: this stone still pulls its chance {'up' if _sign > 0 else 'down'}."
    reveal(
        clip_step,
        [
            r"**1.** A minimum is never larger than its parts: $\;L^{\text{CLIP}} \le \mathbb{E}[r\hat A]$. It is a **careful** version of the same prediction.",
            r"**2.** For $1-\varepsilon \le r \le 1+\varepsilon$ both parts are equal. So at the start, where $r = 1$, value and slope are those of the plain policy gradient.",
            r"**3.** Too far in the direction we wanted ($\hat A > 0,\ r > 1+\varepsilon$ or $\hat A < 0,\ r < 1-\varepsilon$): the clipped part is smaller, and it is constant. **Slope 0.**",
            r"**4.** Too far in the *wrong* direction ($\hat A < 0,\ r > 1+\varepsilon$ or $\hat A > 0,\ r < 1-\varepsilon$): the unclipped part is smaller. **Slope $\hat A$**, so the mistake is corrected. The clip alone would be flat here and lock it in. $\blacksquare$",
        ],
        mo.vstack([clip_sign, clip_ratio, _plot.properties(width=280, height=200) + _dot, mo.md(_why)]),
    )
    return


@app.cell(hide_code=True)
def _():
    LOSS_START = dedent("""
        def ppo_loss(logp_new, logp_old, adv, eps=0.2):
            ratio = np.exp(logp_new - logp_old)
            return -np.mean(ratio * adv)  # no leash yet: add it here
    """).strip()
    loss_editor = mo.ui.code_editor(LOSS_START, language="python", debounce=True)
    mo.md("""
    ### Write the line yourself

    Turn this plain loss into PPO's. It is a loss, so lower is better, hence the minus sign. Ratios come from **log**-chances, because tiny chances would round to 0.
    """)
    return (loss_editor,)


@app.cell(hide_code=True)
def _(loss_editor):
    def _wanted(new, old, adv, eps):
        r = np.exp(new - old)
        return -np.mean(np.minimum(r * adv, np.clip(r, 1 - eps, 1 + eps) * adv))

    _cases = [
        ("inside the window", [0.05, -0.05], [0, 0], [1, -1]),
        ("a good action that became much likelier", [0.9], [0], [1]),
        ("a bad action that became much rarer", [-0.9], [0], [-1]),
        ("a bad action that became likelier (must keep pulling back)", [0.9], [0], [-1]),
    ]
    _rows, _ok = [], True
    try:
        for _name, *_xs in _cases:
            _new, _old, _adv = (np.array(x, dtype=float) for x in _xs)
            _call = f"ppo_loss(np.array({_new.tolist()}), np.array({_old.tolist()}), np.array({_adv.tolist()}), 0.2)"
            _got, _want = float(trace(loss_editor.value, _call)[1]), _wanted(_new, _old, _adv, 0.2)
            _pass = abs(_got - _want) < 1e-9
            _ok &= _pass
            _rows.append(f"{'✅' if _pass else '❌'} {_name}: got {_got:.2f}, expected {_want:.2f}")
        _text = "  \n".join(_rows)
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        _ok, _text = False, f"`{type(error).__name__}: {error}`"
    mo.vstack(
        [
            loss_editor,
            mo.callout(mo.md(_text), kind="success" if _ok else "warn"),
            mo.accordion(
                {
                    "Show a solution": mo.md("""
                    ```python
                    def ppo_loss(logp_new, logp_old, adv, eps=0.2):
                        ratio = np.exp(logp_new - logp_old)
                        clipped = np.clip(ratio, 1 - eps, 1 + eps)
                        return -np.mean(np.minimum(ratio * adv, clipped * adv))
                    ```
                    """)
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.callout(
        mo.md(r"""
        **PPO** ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)): collect a batch, estimate $\hat A$ with GAE, make **several passes** of ordinary gradient steps on $L^{\text{CLIP}}$, throw the batch away, repeat. The passes are the point: plain policy gradient may use its data only once. In the paper's test on 7 robot tasks, the clip scored 0.82 and no clip −0.39, where a random policy scores 0.

        **It fails when**
        - one update jumps too far, since the clip can't undo it: step size too large, or too many passes;
        - the bell is a poor fit, for example a reward hidden in a narrow range, or a good action far from the start ([Hsu et al., 2020](https://arxiv.org/abs/2009.10897));
        - games are expensive: every batch is used briefly, then thrown away;
        - training runs very long: the network can slowly lose its ability to learn, and the leash fails with it ([Moalla et al., 2024](https://arxiv.org/abs/2405.00662)).
        """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Or learn values instead: DQN

    PPO learns **what to do**. A deep Q-network learns **what each action is worth**, $Q(s, a)$, by making it match "pay now + the best value next": $\;r + \gamma \max_{a'} Q(s', a')$. Then it takes the best action, or, a small share $\varepsilon$ of the time, a random one.

    ### Where the policy gradient wins: fog

    Three cells look exactly alike, but in the middle one the controls are reversed. With one answer for all cells, always-right and always-left both get stuck. The best policy is a **coin** (an example from [Sutton and Barto](http://incompleteideas.net/book/the-book-2nd.html), chapter 13).
    """)
    return


@app.cell(hide_code=True)
def _():
    fog = mo.ui.anywidget(Fog())
    mo.vstack([fog])
    return


@app.cell(hide_code=True)
def _():
    fog_step = mo.ui.slider(1, 4, 1, value=1, label="reveal proof", show_value=True)
    return (fog_step,)


@app.cell(hide_code=True)
def _(fog_step):
    mo.accordion(
        {
            "Proof: the best coin shows “right” 2 − √2 ≈ 59% of the time": reveal(
                fog_step,
                [
                    r"**1.** Each turn costs 1. With $q = 1 - p$: $\;v_1 = -1 + p\,v_2 + q\,v_1, \quad v_2 = -1 + p\,v_1 + q\,v_3, \quad v_3 = -1 + q\,v_2$",
                    r"**2.** The first gives $v_1 = v_2 - \tfrac1p$. Put $v_1$ and $v_3$ into the second: $\;v_2 = -\dfrac{3 - p}{p\,q}$",
                    r"**3.** So the score from the start is $\;v_1 = \dfrac{2p - 4}{p(1-p)}$, the curve above.",
                    r"**4.** Its slope is 0 when $p^2 - 4p + 2 = 0$, so $p = 2 - \sqrt2 \approx 0.586$ and $v_1 = -(6 + 4\sqrt2) \approx -11.7\qquad\blacksquare$",
                ],
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    diary_size = mo.ui.slider(steps=[50, 100, 200, 400, 600, 1000, 2000], value=600, label="turns in the diary", show_value=True)
    diary_seed = mo.ui.slider(1, 20, 1, value=1, label="which diary", show_value=True)
    mo.md("""
    ### Where DQN wins: old data

    Back on the ten cells. Someone else played **at random** and kept a diary. Both methods may only read it, again and again, without playing.
    """)
    return diary_seed, diary_size


@app.function(hide_code=True)
def read_diary(size, seed, passes=40):
    """Learn from a random player's games only. Returns the worth of the first cell after each pass, for three learners."""
    rng = np.random.default_rng(seed)
    rows, s, turn = [], 0, 0
    for _ in range(size):
        a = int(rng.integers(3))
        n = max(0, s + (-1, 0, 1 + int(rng.random() < 0.2))[a])
        dead = n > 9
        turn += 1
        rows.append((s, a, -3.0 if dead else n / 9, 0 if dead else n, dead))
        over = dead or turn >= 25
        s, turn = (0, 0) if over else (n, turn)
    s, a, r, n, dead = (np.array(c) for c in zip(*rows, strict=True))

    count, q, by_value = np.zeros((10, 3)), np.zeros((10, 3)), []
    np.add.at(count, (s, a), 1)
    for _ in range(passes):  # Q-learning: average of "pay + best next value" for every cell and action
        total = np.zeros((10, 3))
        np.add.at(total, (s, a), r + 0.9 * q.max(1)[n] * ~dead)
        q = np.where(count > 0, total / np.maximum(count, 1), q)
        by_value.append(true_value(np.eye(3)[q.argmax(1)])[0])

    v = true_value(np.full((10, 3), 1 / 3))
    adv = r + 0.9 * v[n] * ~dead - v[s]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    out = [by_value]
    for eps in (0.2, np.inf):  # PPO's update, with and without the clip
        z, line = np.zeros((10, 3)), []
        for _ in range(passes):
            for _ in range(4):
                p = np.exp(z - z.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                ratio = p[s, a] * 3
                quiet = ((adv > 0) & (ratio > 1 + eps)) | ((adv < 0) & (ratio < 1 - eps))
                w = np.where(quiet, 0, ratio * adv)
                g = np.zeros((10, 3))
                np.add.at(g, (s, a), w)
                np.add.at(g, s, -w[:, None] * p[s])
                z += 5 * g / size
            line.append(true_value(p)[0])
        out.append(line)
    return out


@app.cell(hide_code=True)
def _(diary_seed, diary_size):
    _names = ["Q-learning", "PPO", "PPO without the clip"]
    _runs = read_diary(diary_size.value, diary_seed.value)
    _data = pd.concat([pd.DataFrame({"passes over the diary": range(1, 41), "worth": r, "learner": n}) for r, n in zip(_runs, _names, strict=True)])
    _chart = (
        alt.Chart(_data)
        .mark_line(strokeWidth=3)
        .encode(
            x="passes over the diary",
            y=alt.Y("worth", title="true worth of the start", scale=alt.Scale(domain=[0, 7.5])),
            color=alt.Color("learner", scale=alt.Scale(domain=_names, range=[CRITIC, POLICY, PLAIN]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["learner", "passes over the diary", alt.Tooltip("worth", format=".2f")],
        )
    )
    _marks = pd.DataFrame({"worth": [6.90, 1.88], "name": ["best possible: 6.90", "the random player: 1.88"]})
    _rules = alt.Chart(_marks).mark_rule(strokeDash=[5, 4], color=OLD).encode(y="worth")
    _labels = alt.Chart(_marks).mark_text(align="right", dy=9, color=OLD).encode(y="worth", x=alt.value(560), text="name")
    mo.vstack(
        [
            mo.hstack([diary_size, diary_seed], justify="start"),
            (_rules + _chart + _labels).properties(width=560, height=240),
            mo.md(
                f"Q-learning ends at **{_runs[0][-1]:.1f}**, PPO at **{_runs[1][-1]:.1f}**. PPO's leash is tied to the random player, so it can't go far. "
                "Without the clip it goes further, but its critic still judges the random player's future, not its own. With a short diary, Q-learning is unreliable: it believes in values it has hardly seen."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Side by side

    | | Policy gradient (PPO) | Deep Q-network (DQN) |
    | :--- | :--- | :--- |
    | Learns | the chance of each action | the worth of each action |
    | Data | its own, fresh, used for a few passes (**on-policy**) | anyone's, stored, reused many times (**off-policy**) |
    | Actions | a few, or continuous: any steering angle | needs a maximum over actions, so a short list |
    | Best policy may be random | yes | no: one best action, plus random tries |
    | Explores by | the policy's own spread | ε random actions |
    | Kept stable by | leash, good advantages | replay memory, a frozen copy for targets |
    | Typical failure | a big step falls into a bad policy, and so does its data | values chase their own guesses and can grow without limit; the maximum picks lucky errors, so values are too high |
    | Choose it when | playing is cheap (simulators, language models), or actions are continuous | playing is expensive and actions are few |

    Many modern methods mix both: SAC and TD3 learn values from stored data **and** a policy for continuous actions.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. The tricks that make PPO work

    Sections 1 to 4 fit in ten lines of code. Working versions add dozens of small tricks, many missing from the paper.

    Below is a complete PPO with two small networks, training **in your browser**. Each turn, a stone sees its position (in cm) and speed, and gets a push of any strength up to 1. It is paid position ÷ 10 per turn, for 40 turns. A fall costs 10 and ends the game.
    """)
    return


@app.cell(hide_code=True)
def _():
    LAB_NAMES = {
        "critic": 1, "gae": 1, "advnorm": 1, "timeout": 1, "clip": 1, "kstop": 0, "obsnorm": 1,
        "rewscale": 1, "smallinit": 1, "ortho": 1, "anneal": 1, "gradclip": 1, "entropy": 0, "vclip": 0,
    }  # fmt: skip
    lab = mo.ui.anywidget(Lab(tricks=LAB_NAMES))
    mo.vstack([lab])
    return (lab,)


@app.cell(hide_code=True)
def _(lab):
    _r = lab.value["result"]
    _solved = bool(_r) and _r["score"] >= 30 and _r["used"] <= 4
    if _solved:
        _text = f"**Solved** with {_r['used']} tricks and a score of {_r['score']:.1f}. Train a few more times: does it hold for other random starts?"
    elif _r:
        _text = f"**Challenge:** score 30 or more with at most **4** tricks. Last run: {_r['used']} tricks, score {_r['score']:.1f}."
    else:
        _text = "**Challenge:** score 30 or more with at most **4** tricks. Train with the usual ones first, then with none."
    mo.callout(mo.md(_text), kind="success" if _solved else "info")
    return


@app.cell(hide_code=True)
def _():
    # Final scores (mean of the last 10 rounds) of the lab above, 30 random starts each, computed ahead with the same code.
    ABLATION = {
        "all usual tricks": [32.7, 33.8, 33, 32.9, 32.8, 33.7, 33.8, 33.6, 32.8, 33, 33.9, 32.7, 33, 31.9, 33.2, 34.3, 33, 32.9, 33.3, 32.5, 33.4, 30.9, 34.1, 32.9, 32, 33.7, 34, 33.9, 33.1, 33.1],
        "no clip": [0, 32.5, 33.1, 9.1, 31.5, 25.8, 15, 33.1, 0, 27.3, 0, 0, -6.8, 0, -4.5, -6.8, 24.4, 33.1, 22.5, 0, 0, 4.6, 35, 29.7, 20.9, 27, 31.6, 17.5, 0, 0],
        "no clip, but stop passes by KL": [33.1, 32.5, 30.6, 32.7, 31.9, 32.5, 33.6, 32.4, 31.9, 32.4, 32.5, 31.7, 32.7, 32.1, 31.7, 32.8, 32.1, 32.8, 32.3, 32.6, 33.2, 32.1, 31.8, 31.9, 31.6, 32.1, 32.3, 32.3, 31.9, 30.9],
        "inputs not normalised": [16.1, 9.9, 11.2, 19.7, 18.7, 19.9, 24.5, 10.4, 21.1, 23.6, 13.8, 16.7, 7.8, 17.6, 23.2, 9.9, 10.9, 14.3, 9.7, 15.7, 24.1, 8.4, 19.6, 19.2, 8.4, 19.7, 25.1, 17.7, 15.1, 13.7],
        "no critic": [29.1, 32.7, 29.4, 25.7, 30.8, 31.7, 29.1, 29, 33.3, 28.8, 31.6, 29.5, 31.7, 29.4, 32.7, 31.2, 31.2, 32.7, 31.8, 24.9, 31.9, 31.8, 31.4, 30.8, 28.2, 31.9, 26.2, 31.5, 32.1, 31.7],
        "time-out counts as a fall": [30.4, 31.3, 32.3, 31, 31.8, 32, 23.5, 32, 28.7, 30.4, 31.9, 31.2, 31.8, 29.1, 24.7, 26.3, 30.3, 27.2, 25.9, 30.8, 31.9, 30.9, 32.1, 30.6, 26.7, 21.1, 31, 29.9, 30.2, 30.5],
        "λ = 1 instead of GAE": [32, 31.3, 31.7, 28.5, 29.6, 32.4, 31.2, 33.6, 33, 31.5, 32.3, 31.7, 32.1, 31.5, 33.3, 31.5, 32.1, 33, 33.4, 32.2, 33.3, 31.3, 32.4, 32.3, 32.1, 31.8, 33.2, 32.6, 31.4, 32.8],
        "constant step size": [15.3, 34, 29, 32, 21, 33.5, 28.9, 34, 33.7, 24.4, 17.9, 29.2, 30.6, 30.4, 34.4, 32.6, 29.2, 11.7, 19.8, 33.2, 32.9, 29.7, 33.7, 33.3, 31.1, 33.9, 34.5, 33.5, 30, 33.2],
        "normal last layer": [33.7, 32.7, 32.9, 27.7, 31.8, 31.5, 32.3, 32.5, 33.1, 31.3, 31.4, 33.4, 33.5, 32.6, 33.2, 32.4, 33.3, 32.3, 33.8, 30, 33.2, 31.4, 33.3, 31.3, 32.1, 33.7, 33.3, 34, 30.1, 33.4],
        "plain random start": [33, 33.9, 32.8, 32.8, 25.7, 33.4, 33.9, 32.5, 32.9, 33.6, 31.9, 32, 33.5, 32.4, 33.2, 33.9, 33.5, 32.8, 31.4, 33.2, 32.8, 30.3, 33.3, 32.6, 33.7, 34.5, 33.5, 33.3, 33.6, 33.8],
        "advantages not normalised": [33.5, 33.3, 32.8, 33.4, 31.8, 33.1, 32.5, 33.3, 33.1, 33.4, 32.5, 32.4, 33, 33.5, 33.7, 31.9, 32.9, 33, 31.5, 33.7, 32.6, 32.7, 33.2, 32.9, 32.3, 33.2, 32.4, 32.9, 30.6, 32.7],
        "rewards not scaled": [32.4, 32, 32.8, 32.8, 31.8, 31.7, 31.2, 33, 32.8, 30.5, 31.8, 33.1, 32, 31.5, 32.1, 31.9, 31.2, 32.5, 32.1, 33, 31.6, 32.6, 32.7, 31.3, 31.8, 32.1, 31.1, 32.9, 32.4, 31],
        "gradient not capped": [33.8, 34, 32.4, 32.7, 33, 33.8, 32.9, 33.7, 33.7, 32.9, 32.7, 33.2, 34, 33.3, 32.6, 34, 33.7, 34.5, 33.9, 34, 34, 31.7, 33.5, 33.9, 32.8, 33.7, 33.5, 33.6, 34, 34],
        "plus entropy bonus": [31.6, 32.5, 31.7, 32.9, 31.8, 32.1, 33.3, 33.7, 32.9, 31, 33.4, 33.3, 32.7, 32.5, 33, 33.6, 32.1, 33.3, 31.8, 33.3, 33.6, 30.6, 32.8, 32.6, 32.7, 32.5, 33, 33.1, 32.8, 33.7],
        "plus clipped critic": [32.8, 30.4, 33.2, 33.1, 32.7, 32.7, 31.6, 33.7, 30.7, 30.9, 32.7, 31.5, 32.4, 32.5, 32.9, 34, 32.6, 33.3, 32, 30.9, 33.2, 32.8, 33, 32.1, 30, 32.8, 33.1, 33.4, 29.9, 33.7],
        "no tricks at all": [0, 1.2, 0, 1.2, 0, 1.2, 0, 1.2, 0, 1.2, 1.2, 1.7, 0, 1.2, 1.2, 1.2, 1.8, 1.2, 0, 1.2, 1, 1.1, 1, 1.2, 0, -2, 3.4, 0.8, -6.8, 0],
    }
    _rows = [(name, s) for name, scores in ABLATION.items() for s in scores]
    _data = pd.DataFrame(_rows, columns=["run", "score"])
    _mid = _data.groupby("run", sort=False)["score"].median().reset_index()
    _mid["failed"] = [f"{sum(s < 15 for s in ABLATION[n])} of 30" for n in _mid["run"]]
    _y = alt.Y("run:N", sort=list(ABLATION), title=None, axis=alt.Axis(labelLimit=260))
    _x = alt.X("score:Q", title="final score, one dot per random start", scale=alt.Scale(domain=[-8, 40]))
    _dots = (
        alt.Chart(_data)
        .mark_circle(size=45, opacity=0.45)
        .encode(x=_x, y=_y, color=alt.condition("datum.score < 15", alt.value(BAD), alt.value(POLICY)), tooltip=["run", "score"])
    )
    _ticks = alt.Chart(_mid).mark_tick(thickness=3, size=18, color=OLD).encode(x="score:Q", y=_y, tooltip=["run", "score"])
    _fails = alt.Chart(_mid).mark_text(align="left", color=OLD).encode(y=_y, x=alt.value(455), text="failed")
    mo.vstack(
        [
            mo.md("### One run proves little\nPPO's results depend on the random start. The same lab, 30 starts per row. Grey tick: the median. Right: how many runs failed (score below 15, red)."),
            (_dots + _ticks + _fails).properties(width=440, height=430),
            mo.callout(
                mo.md("""
                **In this game,** two things decide between success and failure: a **leash** (the clip, or stopping early by KL) and **normalised inputs**. Handling time-outs and having a critic help a little. Most other tricks hardly show, and one looks slightly harmful. That is a result for one easy game, not for all.

                How fragile is one run? We ran the same code outside the browser (this chart) and inside one. They round differently near the 14th decimal. That alone turned the first start's 32.7 into 28.4, but moved the median of 30 by only 0.1.
                """),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    P = {
        "37": ("37 details", "https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/"),
        "study": ("Andrychowicz 2020", "https://arxiv.org/abs/2006.05990"),
        "eng": ("Engstrom 2020", "https://arxiv.org/abs/2005.12729"),
        "ppo": ("PPO paper", "https://arxiv.org/abs/1707.06347"),
        "gae": ("GAE paper", "https://arxiv.org/abs/1506.02438"),
        "time": ("Pardo 2018", "https://arxiv.org/abs/1712.00378"),
        "walk": ("Rudin 2021", "https://arxiv.org/abs/2109.11978"),
        "mask": ("Huang 2020", "https://arxiv.org/abs/2006.14171"),
        "dream": ("Sullivan 2023", "https://arxiv.org/abs/2310.17805"),
        "truly": ("Wang 2019", "https://arxiv.org/abs/1903.07940"),
        "ppg": ("Cobbe 2020", "https://arxiv.org/abs/2009.04416"),
        "hsu": ("Hsu 2020", "https://arxiv.org/abs/2009.10897"),
        "sde": ("Raffin 2020", "https://arxiv.org/abs/2005.05719"),
        "rep": ("Moalla 2024", "https://arxiv.org/abs/2405.00662"),
        "trac": ("Muppidi 2024", "https://arxiv.org/abs/2405.16642"),
        "adam": ("Ellis 2024", "https://arxiv.org/abs/2412.17113"),
        "sym": ("Mittal 2024", "https://arxiv.org/abs/2403.04359"),
        "rlhf": ("Zheng 2023", "https://arxiv.org/abs/2307.04964"),
        "nplus": ("Huang 2024", "https://arxiv.org/abs/2403.17031"),
    }
    _never, _crash, _noisy, _slow, _long, _llm = "It never starts learning", "It collapses suddenly", "The critic is wrong or noisy", "It learns too slowly", "It decays in very long runs", "I am training a language model"
    # group, trick, what it does and why, usual setting, evidence, verdict, sources, symptoms
    TRICKS = [
        ("Collect", "Many games in parallel", "Play N copies at once, so a batch mixes many situations.", "8 (Atari) to thousands (robot simulators)", "Faster by the clock, but may need more turns in total.", "mixed", ["37", "study"], [_slow, _noisy]),
        ("Collect", "Fixed-length pieces of games", "Update every T turns. The critic fills in the rest of unfinished games.", "T = 2048 (robots), 128 (Atari)", "Standard. T × N sets the batch size, so tune it.", "standard", ["ppo", "study"], [_slow]),
        ("Collect", "Time-out is not death", "If a game is stopped by the clock, add the critic's value of the last state.", "on", "Clear gain with short limits. No effect in a study with 1000-turn limits.", "mixed", ["time", "walk", "study"], [_noisy]),
        ("Collect", "Frame skip", "Repeat each action for a few frames, so decisions matter more.", "4 (Atari)", "Helped on 2 of 5 robot tasks.", "mixed", ["37", "study"], [_never, _slow]),
        ("Collect", "Frame stack or memory", "Show the last 4 frames, or use a recurrent network with its state reset at each new game.", "4 frames", "Needed when one frame hides speed or history.", "special", ["37"], [_never]),
        ("Collect", "Mask impossible actions", "Set the score of illegal moves to −∞, so they get chance 0 and no gradient.", "on, if there are any", "Matters more, the more illegal actions there are.", "helps", ["mask"], [_never, _slow]),
        ("Collect", "Tune the discount γ", "How far ahead to care.", "start at 0.99", "One of the most important settings in a study of over 250,000 agents.", "helps", ["study"], [_never, _noisy]),
        ("Collect", "Mirror the data", "Add left-right mirrored copies of each turn for symmetric bodies.", "robots with symmetry", "Best of the compared symmetry methods on its tasks.", "special", ["sym"], [_slow]),
        ("Judge", "GAE", "Section 2: blend surprises over many turns.", "λ = 0.9 to 0.95", "Better than fixed n-step returns.", "helps", ["gae", "study"], [_noisy]),
        ("Judge", "Recompute credit at each pass", "The critic changes during the passes, so refresh the advantages.", "once per pass", "Recommended by the study.", "helps", ["study"], [_noisy]),
        ("Judge", "Normalise advantages", "Subtract the mean, divide by the spread, in each minibatch. The step size then means the same on every task.", "on", "Little effect in the study. It also blows up noise when all credits are tiny.", "mixed", ["37", "study"], [_crash]),
        ("Judge", "Scale rewards", "Divide by the running spread of the discounted sum of rewards. Don't subtract the mean: that changes the task.", "on", "One of the tricks that mattered most in a 4-trick ablation.", "helps", ["eng", "37"], [_noisy, _never]),
        ("Judge", "Clip rewards", "Limit scaled rewards, or keep only their sign.", "±10 (robots), sign (Atari)", "No clear evidence after scaling. The sign hides that some rewards are bigger.", "mixed", ["37"], [_noisy]),
        ("Judge", "Normalise the critic's targets", "Fit the critic to targets with mean 0 and spread 1.", "try both", "Strong effect, in both directions: vital on 2 tasks, harmful on 1.", "mixed", ["study"], [_noisy]),
        ("Judge", "Squash or bin the critic's targets", "Predict a log-like value, or chances over value bins (from DreamerV3).", "off", "Not a general gain for PPO. Helps on Atari with unclipped rewards.", "special", ["dream"], [_noisy]),
        ("Leash", "Clip the ratio", "Section 4.", "ε = 0.2 (0.1 to 0.3)", "0.82 against −0.39 without, in the paper. But tuned runs without it can keep up.", "helps", ["ppo", "study", "eng"], [_crash]),
        ("Leash", "Stop passes early by KL", "Skip the rest of the passes once the policy has moved too far.", "KL 0.01 to 0.03", "Off by default in the original code. In our lab it replaces the clip completely.", "helps", ["37"], [_crash]),
        ("Leash", "KL penalty", "Subtract β × KL. Double β if KL is over 1.5 × target, halve it if under target ÷ 1.5.", "target 0.01", "0.74 against 0.82 for the clip, in the paper.", "mixed", ["ppo", "hsu"], [_crash]),
        ("Leash", "Let KL set the step size", "Divide the step size by 1.5 if KL is over 2 × target, multiply by 1.5 if under half.", "target 0.01", "Used to teach robots to walk in minutes.", "special", ["walk"], [_crash, _slow]),
        ("Leash", "Few passes", "Each extra pass reuses the data, but moves further from it.", "3 to 10", "Several passes are needed for efficiency. More passes speed up collapse in long runs.", "helps", ["study", "rep"], [_crash, _slow, _long]),
        ("Leash", "Shuffle into minibatches", "Shuffle single turns, and use each one exactly once per pass.", "4 (Atari), 32 (robots)", "Recommended by the study.", "helps", ["study", "37"], [_slow]),
        ("Leash", "Shrink ε over time", "Smaller moves near the end.", "to 0 (Atari)", "In the paper's Atari setup. Rarely tested alone.", "standard", ["ppo", "37"], [_crash]),
        ("Leash", "Roll back", "Give stones beyond the clip a slope that pushes back, not 0.", "extra setting", "Keeps ratios closer to 1 than the plain clip.", "special", ["truly"], [_crash]),
        ("Critic", "Separate networks", "Don't let the critic's large errors disturb the actor.", "separate for small inputs, shared for images", "Better on 4 of 5 tasks.", "helps", ["study", "37"], [_noisy, _never]),
        ("Critic", "Balance the critic's loss", "With a shared network, weight the critic's error against the policy's.", "0.5 or 1", "Only matters when they share a network.", "standard", ["ppo", "37"], [_noisy]),
        ("Critic", "Train the critic more", "Fit it in separate phases, with more passes than the actor.", "about 6 extra passes", "Large gain on 16 generated games. One actor pass was then enough.", "helps", ["ppg"], [_noisy, _slow]),
        ("Critic", "Make the critic wider", "Give it more units than the actor.", "as wide as you can afford", "Recommended by the study.", "helps", ["study"], [_noisy]),
        ("Critic", "Clip the critic's change", "Like the policy clip, for values.", "leave it off", "No evidence that it helps, and it hurt in the study.", "avoid", ["eng", "study"], [_noisy]),
        ("Critic", "Huber loss for the critic", "Care less about large errors.", "leave it off", "Worse than squared error on all 5 tasks.", "avoid", ["study"], [_noisy]),
        ("Network", "Normalise inputs", "Subtract the running mean, divide by the running spread. Save both with the model!", "on; divide images by 255", "Crucial on 4 of 5 tasks, and in our lab.", "helps", ["study", "37"], [_never]),
        ("Network", "Clip inputs", "Limit normalised inputs to ±10.", "±10", "Little evidence. A safety net if the simulator explodes.", "mixed", ["study"], [_crash]),
        ("Network", "Tiny last layer", "Start the policy's last layer 100 times smaller, so its first choices don't depend on the input.", "gain 0.01", "On its own, 66% better on the hardest robot task.", "helps", ["study"], [_never]),
        ("Network", "Orthogonal start", "Start with weights that keep the size of signals.", "gain √2, critic's output 1", "Helped in one study. In another, most common choices did as well.", "mixed", ["eng", "study"], [_never]),
        ("Network", "tanh units", "Smooth and bounded, for small networks.", "tanh; ReLU for images", "Best in the study. ReLU was worst.", "helps", ["study"], [_never]),
        ("Actions", "Start with the right spread", "Too wide hits the limits, too narrow explores nothing.", "σ ≈ 0.5 for actions in ±1", "Best on 4 of 5 tasks. Very sensitive.", "helps", ["study"], [_never]),
        ("Actions", "Learn the spread on its own", "One learned σ per action, the same for every input.", "log σ = 0 at the start", "As good as a spread that depends on the input.", "standard", ["37"], [_crash]),
        ("Actions", "Squash with tanh", "Keep actions in range smoothly, and correct the chances for it. The alternative is to cut them off.", "tanh or cut", "Slightly better than cutting.", "mixed", ["study"], [_never]),
        ("Actions", "Beta instead of a bell", "A distribution that lives inside the limits.", "for bounded actions", "Avoids known failures of the bell on toy and robot tasks.", "special", ["hsu"], [_crash, _never]),
        ("Actions", "Smooth noise", "Keep the same random push for several turns instead of shaking.", "resample every n turns", "Protects real robots. PPO is sensitive to n.", "special", ["sde"], [_never]),
        ("Actions", "Entropy bonus", "A small reward for staying undecided, so it doesn't settle too early.", "0.01 (Atari), 0 (robots)", "Common for discrete actions. No clear gain on robot tasks.", "mixed", ["ppo", "study"], [_never]),
        ("Optimiser", "Adam with a larger ε", "Avoids huge steps when gradients are tiny.", "step 3e-4, ε = 1e-5", "3e-4 is a safe start. Needed to match the original code.", "standard", ["study", "37"], [_crash]),
        ("Optimiser", "Shrink the step size", "Linearly to 0 over training.", "on", "Better on 4 of 5 tasks, but only slightly. Stronger in another study.", "helps", ["study", "eng"], [_crash]),
        ("Optimiser", "Cap the gradient", "Scale it down if its total length is over the limit.", "0.5", "Small gain. The exact limit hardly matters.", "helps", ["study"], [_crash]),
        ("Optimiser", "Equal memory in Adam", "Set β₁ = β₂, so a sudden large gradient can't cause a huge step.", "for very long runs", "Proposed against late collapse. Another study found no gain.", "mixed", ["adam"], [_long, _crash]),
        ("Long runs", "Layer normalisation", "Keeps signals inside the network in range as the data changes.", "in every layer", "Reduces the loss of learning ability.", "helps", ["trac"], [_long]),
        ("Long runs", "Leash the features too", "Penalise fast changes inside the network, not only in its output.", "extra loss", "Delays the collapse on Atari and robot tasks.", "special", ["rep"], [_long]),
        ("Language models", "Stay near the start model", "Subtract a KL penalty from the reward for each word, so the text stays normal.", "weight about 0.05", "Critical for stability in one study. Another group saw little effect.", "helps", ["rlhf"], [_llm, _crash]),
        ("Language models", "Start the critic from the reward model", "It already knows good answers from bad ones. Train it a little before the actor moves.", "on", "More stable training.", "helps", ["rlhf", "nplus"], [_llm, _noisy]),
        ("Language models", "Normalise and clip the scores", "Use the running mean and spread of the reward model's scores.", "on", "Part of the most stable recipe.", "helps", ["rlhf"], [_llm]),
        ("Language models", "Punish endless answers", "Give a fixed low score, such as −1, to an answer without an end mark.", "on", "Teaches the model to stop.", "helps", ["nplus"], [_llm]),
        ("Language models", "Mix in ordinary text", "Add some plain next-word training to keep general skills.", "small weight", "Reduces the skill lost in alignment.", "special", ["rlhf"], [_llm]),
    ]  # fmt: skip
    symptom = mo.ui.dropdown(["Show everything", _never, _crash, _noisy, _slow, _long, _llm], value=_crash, label="What is going wrong?")
    return P, TRICKS, symptom


@app.cell(hide_code=True)
def _(P, TRICKS, symptom):
    _badge = {
        "helps": ("✓ helps", GOOD),
        "standard": ("• standard", POLICY),
        "mixed": ("~ mixed", PLAIN),
        "special": ("◇ special cases", CRITIC),
        "avoid": ("✕ avoid", BAD),
    }
    _shown = [t for t in TRICKS if symptom.value in (None, "Show everything") or symptom.value in t[7]]
    _rows = []
    for _group, _name, _what, _usual, _proof, _verdict, _src, _ in _shown:
        _label, _color = _badge[_verdict]
        _links = ", ".join(f'<a href="{P[s][1]}" style="text-decoration:underline">{P[s][0]}</a>' for s in _src)
        _rows.append(
            f'<tr><td><b>{_name}</b><br><small style="opacity:.7">{_group}</small></td><td>{_what}<br><small style="opacity:.75">Usual: {_usual}</small></td>'
            f'<td><span style="border-left:4px solid {_color};padding-left:6px;white-space:nowrap">{_label}</span><br><small>{_proof}<br>{_links}</small></td></tr>'
        )
    _style = "<style>.tricks{border-collapse:collapse;width:100%;font-size:14px}.tricks td,.tricks th{border-bottom:1px solid #8a8f9844;padding:7px 10px;vertical-align:top;text-align:left;line-height:1.4}</style>"
    mo.vstack(
        [
            mo.md(f"### All the tricks\n{len(TRICKS)} tricks from papers and reference code, with what the evidence says. Most evidence comes from simulated robots and Atari games."),
            symptom,
            mo.md(f"**{len(_shown)}** tricks:"),
            mo.Html(
                f'{_style}<div style="max-height:560px;overflow:auto"><table class="tricks"><tr><th style="width:22%">Trick</th><th style="width:43%">What it does</th><th>Evidence</th></tr>{"".join(_rows)}</table></div>'
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Read the gauges: what to log while training": mo.md(r"""
            | Gauge | Healthy | If not |
            | :--- | :--- | :--- |
            | ratio in the very first minibatch | exactly 1 | a bug: stored chances don't match the policy |
            | KL per update, $\mathbb{E}[(r - 1) - \log r]$ | mostly below 0.02 | smaller steps, fewer passes, stop by KL |
            | share of clipped samples | rule of thumb: 5% to 30% | near 0: steps too small. Very high: too large |
            | entropy (how undecided it is) | falls slowly | drops fast: it settled too early. Never falls: it isn't learning |
            | share of the returns the critic explains | rises towards 1 | near 0 or below: fix the critic first |
            | score over **several random starts** | similar curves | one good run is luck |

            First check on an easy task: a correct PPO solves small control games within minutes. The first two rows come from the [37 details](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/); the others are common practice.
            """),
            "A complete PPO in PyTorch, with the main tricks": mo.vstack(
                [
                    mo.md(
                        "PyTorch doesn't run in this page. Run it yourself with `uv run --with torch --with 'gymnasium==1.2.*' ppo.py`. "
                        "Tested on CartPole with three random starts: games grew from about 20 turns to about 240 within 100,000 turns of training."
                    ),
                    mo.md("```python\n" + PPO_TORCH + "\n```"),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Putting it together

    One formula, changed one part at a time:

    | | Each action is pushed by | What it fixed | What still breaks it |
    | :--- | :--- | :--- | :--- |
    | **Policy gradient** | $\nabla\log\pi \cdot (\text{payoff} - b)$ | learns from its own tries, without knowing the rules | luck; step size |
    | **Actor-critic** | $\nabla\log\pi \cdot \hat A$ | blames the right turn, less luck | a wrong critic; step size |
    | **TRPO** | $\nabla r \cdot \hat A$, with average KL $\le \delta$ | the step size | slow and complex for large networks |
    | **PPO** | $\nabla \min\big(r\hat A,\ \text{clip}(r)\hat A\big)$ | cheap, reuses each batch | jumps the clip can't undo; needs its tricks |

    None of them fixes missing rewards or expensive games. The lab above lets you walk back up the table: swap **clip** for **stop passes at KL**, then switch off both, then switch off **critic**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Which method fits which job? Match each job to its best first choice.",
            left=[
                "A robot arm with continuous joints and a fast simulator",
                "A shop with a million recorded visits and five possible offers",
                "The KL jumps to 5 in one update and the score collapses",
                "The credits are mostly noise, but the critic is good",
            ],
            right=["Lower λ", "Q-learning from stored data", "PPO", "Smaller steps, or stop passes by KL"],
            correct_matches={0: 2, 1: 1, 2: 3, 3: 0},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        ConceptMapWidget(
            "Connect the ideas from this lesson",
            ["policy gradient", "critic", "trust region", "PPO"],
            ["judges each turn of", "limits the step of", "imitates with a clip"],
            [
                {"from": "critic", "to": "policy gradient", "label": "judges each turn of"},
                {"from": "trust region", "to": "policy gradient", "label": "limits the step of"},
                {"from": "PPO", "to": "trust region", "label": "imitates with a clip"},
            ],
        )
    )
    return


if __name__ == "__main__":
    app.run()
