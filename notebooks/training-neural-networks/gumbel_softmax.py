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
# title = "Gumbel-softmax: learning through a random choice"
# summary = "Race scores with luck to make random choices, melt the winner so that learning can pass through, see what temperature costs, and find out when this trick beats its rivals and when it fools you."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Gumbel-softmax")

with app.setup:
    import ast
    import sys
    import types
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    BASE = r"""
    // One meaning per colour, everywhere: cups are blue (0 spoons), green (2) and orange (5). Violet = Gumbel-softmax, pink = straight-through, red = REINFORCE.
    const CUP = ["#3b82c4", "#1f9d6b", "#d98a1f"], SPOONS = [0, 2, 5], WAY = { soft: "#8a5cc2", "straight-through": "#c2528b", reinforce: "#d64545" };
    const el_ = (tag, cls = "", html = "") => { const d = document.createElement(tag); d.className = cls; d.innerHTML = html; return d; };
    const div = (cls, html) => el_("div", cls, html);
    const button = (text, act) => { const b = el_("button", "", text); b.addEventListener("click", act); return b; };
    const listen = (model, names, draw) => { names.forEach(n => model.on(`change:${n}`, draw)); draw(); return () => names.forEach(n => model.off(`change:${n}`, draw)); };
    const save = (model, values) => { Object.entries(values).forEach(([k, v]) => model.set(k, v)); model.save_changes(); };
    // Buttons of which one is on: [value, text] pairs. Returns the buttons and a function that marks the current one.
    const choice = (list, act) => { const all = list.map(([v, t]) => [v, button(t, () => act(v))]); return [all.map(a => a[1]), now => all.forEach(([v, b]) => b.setAttribute("aria-pressed", v === now))]; };
    const slider = (label, min, max, step, act) => { const l = el_("label"), i = el_("input"), b = el_("b"); Object.assign(i, { type: "range", min, max, step }); i.setAttribute("aria-label", label); l.append(label, i, b); i.addEventListener("input", () => act(+i.value)); return [l, i, b]; };
    const svg = (w, h, inner, wide = w) => `<svg viewBox="0 0 ${w} ${h}" style="width:${wide}px;max-width:100%;display:block">${inner}</svg>`;
    const soft = (x, t = 1) => { const m = Math.max(...x), e = x.map(v => Math.exp((v - m) / t)), s = e.reduce((a, b) => a + b); return e.map(v => v / s); };
    const lucky = () => -Math.log(-Math.log(Math.random() || 1e-300)), pct = v => `${(100 * v).toFixed(0)}%`, top = x => x.indexOf(Math.max(...x));
    // A triangle whose corners are the three cups: shares (a, b, c) become a point.
    const place = (p, w = 400) => [30 + (w - 60) * (p[1] / 2 + p[2]), 26 + (w - 60) * .866 * (1 - p[1])];
    const corners = (w = 400) => { const [a, b, c] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(p => place(p, w)), m = place([1 / 3, 1 / 3, 1 / 3], w); return `<path d="M${a}L${b}L${c}Z" fill="none" stroke="#8a8f98"/>` + [[.5, .5, 0], [.5, 0, .5], [0, .5, .5]].map(p => `<line x1="${m[0]}" y1="${m[1]}" x2="${place(p, w)[0]}" y2="${place(p, w)[1]}" stroke="#8a8f98" stroke-dasharray="3 4" opacity=".6"/>`).join("") + [[a, 18, 0], [b, -9, 1], [c, 18, 2]].map(([q, d, i]) => `<text x="${q[0]}" y="${q[1] + d}" text-anchor="middle" style="fill:${CUP[i]};font-weight:700">${SPOONS[i]} spoons</text>`).join(""); };
    """

    BASE_CSS = """
    .gs { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); }
    .gs button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .gs button[aria-pressed=true] { background: #8a8f9840; border-color: currentColor; } .gs button:disabled { opacity: .35; cursor: default; }
    .gs .bar { display: flex; flex-wrap: wrap; gap: 7px; margin: 4px 0 8px; align-items: center; } .gs .gap { width: 10px; }
    .gs label { display: inline-flex; align-items: center; gap: 7px; } .gs label b { min-width: 2.6em; font-variant-numeric: tabular-nums; }
    .gs input[type=range] { accent-color: #6b7280; width: 120px; }
    .gs .say { min-height: 2.9em; line-height: 1.45; margin: 8px 0; }
    .gs .cols { display: flex; flex-wrap: wrap; gap: 18px; align-items: flex-start; }
    .gs h5 { margin: 0 0 4px; font: 600 12px system-ui, sans-serif; color: light-dark(#59606b, #a9b0ba); }
    .gs svg text { font: 12px system-ui, sans-serif; fill: currentColor; } .gs svg .dim { opacity: .65; }
    .gs .card { border: 1px solid #8a8f9855; border-radius: 8px; padding: 8px 10px; margin: 6px 0; display: grid; grid-template-columns: 1fr auto; gap: 4px 12px; align-items: center; } .gs .card p { margin: 0; grid-column: 1 / -1; } .gs .card.ok { border-color: #1f9d6b; } .gs .card.no { border-color: #d64545; }
    .gs .goals { display: grid; gap: 5px; margin: 8px 0; } .gs .goal { padding: 5px 10px; border-radius: 6px; border: 1px solid #8a8f9866; } .gs .goal.ok { border-color: #1f9d6b; background: #1f9d6b26; font-weight: 600; }
    .gs .drag { touch-action: none; cursor: grab; }
    """

    GUMBEL = r'''
    import numpy as np


    def gumbel(shape, rng):
        """Luck: -ln(-ln u), with u uniform between 0 and 1."""
        u = np.clip(rng.random(shape), 1e-300, None)  # never exactly 0
        return -np.log(-np.log(u))


    def softmax(x):
        e = np.exp(x - x.max(axis=-1, keepdims=True))  # largest: e^0, no overflow
        return e / e.sum(axis=-1, keepdims=True)


    def one_hot(scores):
        return np.eye(scores.shape[-1])[scores.argmax(axis=-1)]


    def gumbel_softmax(logits, luck, tau, hard=False):
        """Returns the sample y, and `back`: it turns dcost/dy into dcost/dlogits."""
        soft = softmax((logits + luck) / tau)

        def back(dy):
            return soft * (dy - (soft * dy).sum(axis=-1, keepdims=True)) / tau

        return (one_hot(soft) if hard else soft), back


    def reinforce(logits, luck, cost):
        """The rival: needs only the cost of whole picks, not its slope."""
        pick = one_hot(logits + luck)
        paid = cost(pick)
        others = (paid.sum() - paid) / max(len(paid) - 1, 1)  # compare with the other samples
        return (paid - others)[:, None] * (pick - softmax(logits))


    def train(cost, dcost, logits, method, tau, steps, batch, rate, rng):
        """Gradient descent on the average cost. `tau` is a function of the progress, from 0 to 1."""
        path = [logits]
        for step in range(steps):
            luck = gumbel((batch, len(logits)), rng)
            if method == "reinforce":
                slopes = reinforce(logits, luck, cost)
            else:
                y, back = gumbel_softmax(logits, luck, tau(step / steps), hard=method == "straight-through")
                slopes = back(dcost(y))
            logits = logits - rate * slopes.mean(axis=0)
            path.append(logits)
        return np.array(path)
    '''
    GUMBEL = dedent(GUMBEL).strip() + "\n"

    TORCH = r"""
    import torch
    import torch.nn.functional as F

    spoons = torch.tensor([0.0, 2.0, 5.0])
    scores = torch.zeros(3, requires_grad=True)
    optimizer = torch.optim.SGD([scores], lr=0.1)

    for step in range(300):
        tau = 3.0 * (0.1 / 3.0) ** (step / 300)  # start warm, end cold
        # hard=True would serve whole cups: the straight-through version
        y = F.gumbel_softmax(scores.expand(8, 3), tau=tau, hard=False)
        cost = ((y @ spoons - 3) ** 2).mean()
        optimizer.zero_grad()
        cost.backward()
        optimizer.step()

    odds = scores.softmax(dim=0)
    print(odds, "real cost:", (odds @ (spoons - 3) ** 2).item())
    """
    TORCH = dedent(TORCH).strip() + "\n"

    gs = types.ModuleType("gumbel")
    exec(compile(GUMBEL, "gumbel.py", "exec"), gs.__dict__)  # noqa: S102

    SPOONS = np.array([0.0, 2.0, 5.0])

    def COST(y):
        """Squared distance from the 3 spoons that the guest wants. `y` may also be a blend."""
        return (y @ SPOONS - 3) ** 2

    def DCOST(y):
        return 2 * (y @ SPOONS - 3)[:, None] * SPOONS

    TRUE_SLOPE = float((COST(np.eye(3))[1] - COST(np.eye(3)).mean()) / 3)

    GOALS = [
        "Fool it: with Gumbel-softmax, training sees a cost below 0.5, while real cups cost more than 3",
        "Cool it: start at τ = 2 or hotter, and still bring the real cost to 1.1 or less",
        "Freeze it: start at τ = 0.2 or colder, and get stuck on a wrong cup (real cost above 3)",
    ]
    TOOLS = [
        "try every option",
        "just sample",
        "plain softmax",
        "REINFORCE",
        "Gumbel-softmax",
        "straight-through",
    ]
    HINTS = [
        "Trying everything works only if there are few combinations.",
        "Just sampling gives no slope to learn from.",
        "A plain softmax blends, and never makes a random choice.",
        "REINFORCE is for costs without a usable slope. Otherwise its noise is a high price.",
        "Gumbel-softmax feeds blends to the rest of the model. Is that needed, and allowed, here?",
        "Straight-through is for picks that must be learned, and must be whole while training.",
    ]
    JOBS = [
        [
            "A chat program picks its next word. Nothing is being learned.",
            1,
            "Sampling is enough. Adding Gumbel luck and taking the highest score is one way to do it.",
        ],
        [
            "One choice among 3 cups, and each cup's cost is quick to compute.",
            0,
            "The average cost is a short sum, so its slope is exact: no bias and no noise.",
        ],
        [
            "A network compresses pictures into 20 choices among 10 options. The network that redraws them is trained too, and accepts blends.",
            4,
            "There are 10<sup>20</sup> combinations, and the cost has a slope. The 2017 paper tested this case.",
        ],
        [
            "A robot is told only whether it won the game.",
            3,
            "“Won” has no slope with respect to the moves. REINFORCE needs only the score.",
        ],
        [
            "A speech network must pick whole entries from a codebook, and learn which ones.",
            5,
            "wav2vec 2.0 does this: whole picks go forward, soft slopes come back.",
        ],
        [
            "A network mixes information from several words, in adjustable shares.",
            2,
            "That is attention. A blend is the goal here, so no luck is needed.",
        ],
    ]


@app.function(hide_code=True)
def proof(steps, height=190):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.class_definition(hide_code=True)
class Wheel(anywidget.AnyWidget):
    """Turn the odds under a needle that stays put. The cost of the pick jumps; the average cost slides."""

    _esm = (
        BASE
        + r"""
    export default { render({ el }) {
      const S = { s: 0, u: .78 }, root = div("gs"), bar = div("bar"), say = div("say"), cols = div("cols"), L = div(), R = div("drag"), cost = SPOONS.map(x => (x - 3) ** 2);
      const [sl, si, sb] = slider("Score of 2 spoons", -4, 4, .1, v => { S.s = v; draw(); }); bar.append(sl, button("New luck", () => { S.u = Math.random(); draw(); })); cols.append(L, R); root.append(bar, say, cols); el.append(root);
      const odds = s => soft([0, s, 0]), pick = (p, u) => u < p[0] ? 0 : u < p[0] + p[1] ? 1 : 2, mean = p => p.reduce((a, v, i) => a + v * cost[i], 0), X = s => 36 + (s + 4) / 8 * 300, Y = c => 190 - c / 10 * 165;
      const draw = () => { const p = odds(S.s), k = pick(p, S.u), E = mean(p), slope = p[1] * (cost[1] - E); si.value = S.s; sb.textContent = S.s.toFixed(1); root.dataset.pick = k; root.dataset.slope = slope.toFixed(3);
        say.innerHTML = `<b style="color:${CUP[k]}">The machine serves ${SPOONS[k]} spoons: cost ${cost[k]}.</b> Slope of this cost: <b>0</b>, a tiny turn changes nothing. Slope of the average cost: <b>${slope.toFixed(2)}</b>.`;
        let a = -Math.PI / 2, out = ""; p.forEach((v, i) => { const b = a + v * 2 * Math.PI, P = (t, r) => [110 + r * Math.cos(t), 112 + r * Math.sin(t)], m = (a + b) / 2; out += `<path d="M110,112L${P(a, 86)}A86,86 0 ${v > .5 ? 1 : 0} 1 ${P(b - 1e-4, 86)}Z" fill="${CUP[i]}" fill-opacity="${i === k ? .85 : .3}"/>`; if (v > .07) out += `<text x="${P(m, 56)[0]}" y="${P(m, 56)[1] + 4}" text-anchor="middle" font-weight="600">${SPOONS[i]}</text>`; a = b; });
        const t = S.u * 2 * Math.PI - Math.PI / 2; L.innerHTML = `<h5>Three cups, one needle (the luck)</h5>` + svg(220, 224, out + `<line x1="110" y1="112" x2="${110 + 98 * Math.cos(t)}" y2="${112 + 98 * Math.sin(t)}" stroke="currentColor" stroke-width="3.5"/><circle cx="110" cy="112" r="6" fill="currentColor"/>`);
        let stairs = "", curve = ""; for (let s = -4, o = null; s <= 4.001; s += .05) { const q = pick(odds(s), S.u); if (o && o[1] === q) stairs += `<line x1="${X(o[0])}" y1="${Y(cost[q])}" x2="${X(s)}" y2="${Y(cost[q])}" stroke="${CUP[q]}" stroke-width="4" stroke-linecap="square"/>`; o = [s, q]; curve += `${curve ? "L" : "M"}${X(s)},${Y(mean(odds(s)))}`; }
        R.innerHTML = `<h5>Cost, as the score of 2 spoons changes (drag the dot)</h5>` + svg(350, 224, `<line x1="36" y1="190" x2="336" y2="190" stroke="#8a8f98"/>` + [0, 5, 10].map(c => `<text class="dim" x="30" y="${Y(c) + 4}" text-anchor="end">${c}</text>`).join("") + [-4, 0, 4].map(s => `<text class="dim" x="${X(s)}" y="207" text-anchor="middle">${s}</text>`).join("") + stairs + `<path d="${curve}" fill="none" stroke="currentColor" stroke-width="2" stroke-dasharray="5 4"/><text x="${X(-3.9)}" y="${Y(mean(odds(-4))) - 7}">average</text><line x1="${X(S.s)}" y1="20" x2="${X(S.s)}" y2="190" stroke="#8a8f98" opacity=".5"/><circle cx="${X(S.s)}" cy="${Y(E)}" r="4.5" fill="currentColor"/><circle cx="${X(S.s)}" cy="${Y(cost[k])}" r="8" fill="${CUP[k]}" stroke="#fff" stroke-width="2"/>`); };
      let held = false; const move = e => { if (!held) return; const b = R.querySelector("svg").getBoundingClientRect(); S.s = Math.round(10 * Math.max(-4, Math.min(4, ((e.clientX - b.left) / b.width * 350 - 36) / 300 * 8 - 4))) / 10; draw(); };
      R.addEventListener("pointerdown", e => { held = true; R.setPointerCapture(e.pointerId); move(e); }); R.addEventListener("pointermove", move); ["pointerup", "pointercancel"].forEach(n => R.addEventListener(n, () => { held = false; })); draw();
    } };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Race(anywidget.AnyWidget):
    """Score plus luck, and the highest wins. Compare the shares of wins with the odds."""

    _esm = (
        BASE
        + r"""
    export default { render({ el }) {
      const S = { w: [1, 7, 3], luck: "gumbel", log: true, g: [1.3, -.4, .3], wins: [0, 0, 0] }, root = div("gs"), b0 = div("bar"), b1 = div("bar"), b2 = div("bar"), say = div("say"), cols = div("cols"), L = div(), R = div();
      const normal = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()), one = () => S.luck === "gumbel" ? lucky() : S.luck === "bell" ? normal() : 0, odds = () => { const s = S.w.reduce((a, b) => a + b); return S.w.map(v => v / s); }, scores = () => odds().map(p => S.log ? Math.log(p) : p);
      const reset = () => { S.wins = [0, 0, 0]; S.g = [one(), one(), one()]; S.wins[top(scores().map((v, i) => v + S.g[i]))]++; draw(); }, race = n => { const s = scores(); for (let i = 0; i < n; i++) { S.g = [one(), one(), one()]; S.wins[top(s.map((v, j) => v + S.g[j]))]++; } draw(); };
      const sl = SPOONS.map((x, i) => slider(`${x} spoons`, 1, 10, 1, v => { S.w[i] = v; reset(); })); const [kinds, m1] = choice([["gumbel", "Gumbel"], ["bell", "bell curve"], ["none", "none"]], v => { S.luck = v; reset(); }), [logs, m2] = choice([[true, "ln p"], [false, "p"]], v => { S.log = v; reset(); });
      b0.append("Odds:", ...sl.map(s => s[0])); b1.append("Luck:", ...kinds, div("gap"), "Score:", ...logs); b2.append(button("One race", () => race(1)), button("10,000 races", () => race(10000)), button("Start again", reset)); cols.append(L, R); root.append(b0, b1, b2, say, cols); el.append(root);
      const X = v => 62 + (Math.max(-5, Math.min(7, v)) + 5) / 12 * 320;
      const draw = () => { const p = odds(), s = scores(), sum = s.map((v, i) => v + S.g[i]), k = top(sum), n = S.wins.reduce((a, b) => a + b), share = S.wins.map(v => v / n), off = Math.max(...share.map((v, i) => Math.abs(v - p[i]))); sl.forEach((q, i) => { q[1].value = S.w[i]; q[2].textContent = S.w[i]; }); m1(S.luck); m2(S.log); root.dataset.share = share.map(v => v.toFixed(3)).join(); root.dataset.odds = p.map(v => v.toFixed(3)).join();
        say.innerHTML = `<b style="color:${CUP[k]}">${SPOONS[k]} spoons wins this race.</b> ` + (n < 1000 ? `${n} race${n > 1 ? "s" : ""} so far. Run thousands to compare the shares with the odds.` : off < .02 ? `After ${n.toLocaleString("en")} races, the shares <b>match the odds</b>.` : `After ${n.toLocaleString("en")} races, the shares are <b>wrong</b> by up to ${(100 * off).toFixed(0)} points.`);
        L.innerHTML = `<h5>Score (solid) plus luck (pale). The furthest right wins</h5>` + svg(390, 170, `<line x1="${X(0)}" y1="6" x2="${X(0)}" y2="146" stroke="#8a8f98"/>` + [-4, -2, 0, 2, 4, 6].map(v => `<text class="dim" x="${X(v)}" y="162" text-anchor="middle">${v}</text>`).join("") + SPOONS.map((x, i) => { const y = 12 + i * 46, bar = (a, b, o, yy) => `<rect x="${Math.min(X(a), X(b))}" y="${yy}" width="${Math.max(1.5, Math.abs(X(a) - X(b)))}" height="14" rx="3" fill="${CUP[i]}" opacity="${o}"/>`; return `<text x="2" y="${y + 19}">${x} spoons</text>` + bar(0, s[i], .9, y) + bar(s[i], sum[i], .4, y + 15) + `<circle cx="${X(sum[i])}" cy="${y + 22}" r="${i === k ? 9 : 5}" fill="${CUP[i]}" stroke="#fff" stroke-width="2"/>`; }).join(""));
        R.innerHTML = `<h5>Share of wins (bar) and the odds (line)</h5>` + svg(250, 170, SPOONS.map((x, i) => { const a = 20 + i * 78, h = v => 140 - v * 130; return `<rect x="${a}" y="${h(share[i])}" width="48" height="${140 - h(share[i])}" fill="${CUP[i]}" opacity=".75" rx="3"/><line x1="${a - 8}" y1="${h(p[i])}" x2="${a + 56}" y2="${h(p[i])}" stroke="currentColor" stroke-width="3"/><text x="${a + 24}" y="157" text-anchor="middle">${pct(share[i])} / ${pct(p[i])}</text>`; }).join("")); };
      reset();
    } };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Melt(anywidget.AnyWidget):
    """500 cups with fixed luck. Cooling slides them to the corners, and the colours never change."""

    _esm = (
        BASE
        + r"""
    export default { render({ el }) {
      const S = { t: 1, w: [2, 5, 3], at: 0 }, draws = Array.from({ length: 500 }, () => [lucky(), lucky(), lucky()]); draws[0] = [1.1, .5, .6]; const root = div("gs"), bar = div("bar"), b2 = div("bar"), say = div("say"), cols = div("cols"), L = div(), R = div();
      const [tl, ti, tb] = slider("Temperature τ", -1.3, 1, .05, v => { S.t = 10 ** v; draw(); }), sl = SPOONS.map((x, i) => slider(`${x} spoons`, 1, 10, 1, v => { S.w[i] = v; draw(); })); ti.style.width = "220px"; bar.append(tl); b2.append("Odds:", ...sl.map(s => s[0])); cols.append(L, R); root.append(bar, b2, say, cols); el.append(root);
      L.addEventListener("click", e => { const i = e.target.dataset.i; if (i !== undefined) { S.at = +i; draw(); } });
      const draw = () => { ti.value = Math.log10(S.t); tb.textContent = S.t < 1 ? S.t.toFixed(2) : S.t.toFixed(1); sl.forEach((q, i) => { q[1].value = S.w[i]; q[2].textContent = S.w[i]; }); const sum = S.w.reduce((a, b) => a + b), p = S.w.map(v => v / sum), ys = draws.map(g => soft(g.map((v, i) => v + Math.log(p[i])), S.t)), pure = ys.filter(y => Math.max(...y) > .95).length / 500, mean = [0, 1, 2].map(i => ys.reduce((a, y) => a + y[i], 0) / 500), y = ys[S.at], k = top(y), sugar = y.reduce((a, v, i) => a + v * SPOONS[i], 0);
        root.dataset.win = ys.map(top).join(""); root.dataset.pure = pure; root.dataset.mean = mean.map(v => v.toFixed(3)).join();
        say.innerHTML = `<b>${pct(pure)} of the cups are almost pure</b> (over 95% one kind). ` + (S.t > 3 ? "So hot that every cup is the same blend: the odds hardly matter." : S.t < .15 ? "Nearly real picks again." : "The rest are blends, which the machine can't serve.");
        const q = place(p), m = place(mean), s = place(y); L.innerHTML = `<h5>500 cups, coloured by their largest part. Click one</h5>` + svg(400, 350, corners() + ys.map((v, i) => { const a = place(v); return `<circle data-i="${i}" cx="${a[0].toFixed(1)}" cy="${a[1].toFixed(1)}" r="3.6" fill="${CUP[top(v)]}" opacity=".5" style="cursor:pointer"/>`; }).join("") + `<circle cx="${s[0]}" cy="${s[1]}" r="8" fill="none" stroke="currentColor" stroke-width="2.5"/><path d="M${q[0] - 7},${q[1]}h14M${q[0]},${q[1] - 7}v14" stroke="currentColor" stroke-width="3"/><rect x="${m[0] - 5}" y="${m[1] - 5}" width="10" height="10" fill="none" stroke="currentColor" stroke-width="2.5"/>`, 400);
        R.innerHTML = `<h5>The circled cup</h5>` + svg(240, 150, y.map((v, i) => `<rect x="${14 + i * 74}" y="${120 - v * 100}" width="46" height="${v * 100 + 1}" rx="3" fill="${CUP[i]}" opacity="${i === k ? .9 : .5}"/><text x="${37 + i * 74}" y="${114 - v * 100}" text-anchor="middle">${v.toFixed(2)}</text><text class="dim" x="${37 + i * 74}" y="138" text-anchor="middle">${SPOONS[i]} spoons</text>`).join("")) + `<div style="line-height:1.6;max-width:240px">Blend: <b>${sugar.toFixed(2)} spoons</b><br>Largest part: <b style="color:${CUP[k]}">${SPOONS[k]} spoons</b><br><b>＋</b> the odds, <b>□</b> the average cup</div>`; };
      draw();
    } };
    """
    )
    _css = BASE_CSS


@app.function(hide_code=True)
def slopes(way, tau, count, seed=0, guests=1):
    """`count` estimates, from one sample each, of the slope for the score of 2 spoons. All odds are equal."""
    rng = np.random.default_rng(seed)
    logits, luck = np.zeros(3), gs.gumbel((count, 3), rng)
    if way == "reinforce":
        # The other guests only add noise to the total cost. Their picks don't depend on this score.
        rest = ((SPOONS[rng.integers(0, 3, (count, guests - 1))] - 3) ** 2).sum(axis=1)
        pick = gs.one_hot(logits + luck)
        total = COST(pick) + rest - guests * COST(np.eye(3)).mean()
        return total * (pick[:, 1] - 1 / 3)
    y, back = gs.gumbel_softmax(logits, luck, tau, hard=way == "straight-through")
    return back(DCOST(y))[:, 1]


@app.class_definition(hide_code=True)
class Target(anywidget.AnyWidget):
    """Estimates of one slope, as shots at a target: off to one side (bias) or scattered (noise)."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const root = div("gs"), b1 = div("bar"), b2 = div("bar"), say = div("say"), cols = div("cols"), L = div(), R = div(), names = { soft: "Gumbel-softmax", "straight-through": "straight-through", reinforce: "REINFORCE" };
      const [w, mark] = choice(Object.entries(names), v => save(model, { way: v })), [tl, ti, tb] = slider("Temperature τ", -1.3, 1, .1, v => save(model, { tau: +(10 ** v).toFixed(3) })), [nl, ni, nb] = slider("Samples per estimate", 0, 8, 1, v => save(model, { batch: 2 ** v }));
      b1.append(...w); b2.append(tl, nl); cols.append(L, R); root.append(b1, b2, say, cols); el.append(root);
      const draw = () => { const D = model.get("data"), way = model.get("way"), t = model.get("tau"), n = model.get("batch"), col = WAY[way]; mark(way); ti.value = Math.log10(t); ti.disabled = way === "reinforce"; tb.textContent = way === "reinforce" ? "none" : t.toFixed(2); ni.value = Math.log2(n); nb.textContent = n; root.dataset.bias = D.bias; root.dataset.noise = D.noise;
        say.innerHTML = `Off target by <b>${Math.abs(D.bias).toFixed(2)}</b> on average (bias), scattered by <b>${D.noise.toFixed(2)}</b> (noise). ` + D.say;
        const lo = -7, hi = 5, X = v => 12 + (v - lo) / (hi - lo) * 340, bins = D.bins, mx = Math.max(...bins), step = 340 / bins.length; L.innerHTML = `<h5>400 estimates of the slope for “2 spoons”</h5>` + svg(364, 200, bins.map((v, i) => `<rect x="${12 + i * step}" y="${160 - v / mx * 130}" width="${step - 1}" height="${v / mx * 130}" fill="${col}" opacity=".6"/>`).join("") + `<line x1="12" y1="160" x2="352" y2="160" stroke="#8a8f98"/>` + [-6, -4, -2, 0, 2, 4].map(v => `<text class="dim" x="${X(v)}" y="176" text-anchor="middle">${v}</text>`).join("") + `<line x1="${X(D.truth)}" y1="20" x2="${X(D.truth)}" y2="160" stroke="currentColor" stroke-width="3"/><text x="${X(D.truth) - 5}" y="16" text-anchor="end">true slope</text><line x1="${X(D.truth + D.bias)}" y1="26" x2="${X(D.truth + D.bias)}" y2="160" stroke="${col}" stroke-width="3" stroke-dasharray="5 3"/><text x="${X(D.truth + D.bias) + 5}" y="30" style="fill:${col};font-weight:600">average estimate</text><text class="dim" x="182" y="195" text-anchor="middle">estimates outside the picture count in the end bars</text>`);
        const T = v => 30 + (Math.log10(v) + 1.3) / 2.3 * 250, Y = v => 160 - Math.min(v, 3) / 3 * 140, line = (k, s, d = "") => `<path d="${D.curve.map((c, i) => `${i ? "L" : "M"}${T(c.tau).toFixed(1)},${Y(c[k]).toFixed(1)}`).join("")}" fill="none" stroke="${s}" stroke-width="2.5" ${d}/>`; R.innerHTML = way === "reinforce" ? `<h5>No temperature, no bias</h5><div style="max-width:270px;line-height:1.5">It only needs the cost of whole cups. Section 5 shows the price.</div>` : `<h5>Typical error, by temperature</h5>` + svg(300, 200, `<line x1="30" y1="160" x2="282" y2="160" stroke="#8a8f98"/>` + [0, 1, 2, 3].map(v => `<text class="dim" x="24" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join("") + [.05, .2, 1, 5].map(v => `<text class="dim" x="${T(v)}" y="176" text-anchor="middle">${v}</text>`).join("") + line("bias", "#8a8f98", `stroke-dasharray="2 4"`) + line("noise", "#8a8f98", `stroke-dasharray="7 4"`) + line("error", col) + `<circle cx="${T(t)}" cy="${Y(D.error)}" r="6" fill="${col}" stroke="#fff" stroke-width="2"/><text x="34" y="14">dots: bias, dashes: noise, solid: both</text>`); };
      return listen(model, ["data"], draw);
    } };
    """
    )
    _css = BASE_CSS
    way = traitlets.Unicode("soft").tag(sync=True)
    tau = traitlets.Float(1.0).tag(sync=True)
    batch = traitlets.Int(16).tag(sync=True)
    data = traitlets.Dict().tag(sync=True)

    def __init__(self):
        super().__init__()
        self.cache = {}
        self.refresh()

    def quality(self, way, tau):
        """Bias, and noise of one sample, measured with many samples."""
        if (way, tau) not in self.cache:
            s = slopes(way, tau, 20000, seed=1)
            bias = (
                0.0 if way == "reinforce" else float(s.mean() - TRUE_SLOPE)
            )  # proved in section 5
            self.cache[way, tau] = bias, float(s.std())
        return self.cache[way, tau]

    @traitlets.observe("way", "tau", "batch")
    def refresh(self, _change=None):
        bias, one = self.quality(self.way, self.tau)
        noise = one / self.batch**0.5
        shots = slopes(self.way, self.tau, 400 * self.batch, seed=2).reshape(400, -1).mean(axis=1)
        curve = []
        if self.way != "reinforce":
            for t in np.logspace(-1.3, 1, 16):
                b, s = self.quality(self.way, float(t))
                s /= self.batch**0.5
                curve.append(
                    {"tau": float(t), "bias": abs(b), "noise": s, "error": float(np.hypot(b, s))}
                )
        if self.way == "reinforce":
            say = "On target for any number of samples."
        elif abs(bias) > noise:
            say = "<b>Mostly bias:</b> more samples won't help, a lower temperature will."
        else:
            say = "<b>Mostly noise:</b> take more samples, or a higher temperature."
        self.data = {
            "bins": np.histogram(shots.clip(-6.99, 4.99), bins=48, range=(-7, 5))[0].tolist(),
            "truth": TRUE_SLOPE,
            "bias": bias,
            "noise": noise,
            "error": float(np.hypot(bias, noise)),
            "curve": curve,
            "say": say,
        }


@app.class_definition(hide_code=True)
class Crowd(anywidget.AnyWidget):
    """More guests, one total cost: REINFORCE drowns in the others' luck."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const root = div("gs"), bar = div("bar"), say = div("say"), cols = div("cols"), L = div(), R = div(), [gl, gi, gb] = slider("Guests served together", 1, 100, 1, v => save(model, { guests: v })); gi.style.width = "220px"; bar.append(gl); cols.append(L, R); root.append(bar, say, cols); el.append(root);
      const draw = () => { const D = model.get("data"), g = model.get("guests"); gi.value = g; gb.textContent = g; root.dataset.noise = D.noise.map(v => v.toFixed(2)).join(); const combos = g * Math.log10(3); say.innerHTML = `<b>${combos < 6 ? Math.round(3 ** g).toLocaleString("en") : `about 10<sup>${Math.floor(combos)}</sup>`} possible orders.</b> One sample is noisy by <b style="color:${WAY.reinforce}">${D.noise[0].toFixed(1)}</b> with REINFORCE, <b style="color:${WAY.soft}">${D.noise[1].toFixed(1)}</b> with Gumbel-softmax (whose bias of ${D.bias.toFixed(2)} stays).`;
        const X = v => 180 + Math.max(-45, Math.min(45, v)) / 45 * 165; L.innerHTML = `<h5>One-sample slopes for the first guest's “2 spoons”</h5>` + svg(360, 180, ["reinforce", "soft"].map((w, r) => D.dots[r].map((v, i) => `<circle cx="${X(v).toFixed(1)}" cy="${(40 + r * 70 + (i * 7.3) % 34 - 12).toFixed(1)}" r="2.6" fill="${WAY[w]}" opacity=".5"/>`).join("") + `<text x="4" y="${20 + r * 70}" style="fill:${WAY[w]};font-weight:600">${r ? "Gumbel-softmax, τ = 0.5" : "REINFORCE"}</text>`).join("") + `<line x1="${X(D.truth)}" y1="24" x2="${X(D.truth)}" y2="150" stroke="currentColor" stroke-width="2.5"/>` + [-40, -20, 0, 20, 40].map(v => `<text class="dim" x="${X(v)}" y="170" text-anchor="middle">${v}</text>`).join(""));
        const A = v => 30 + v / 100 * 220, B = v => 150 - v / 18 * 130, one = D.one; R.innerHTML = `<h5>Noise, by number of guests</h5>` + svg(270, 180, `<line x1="30" y1="150" x2="250" y2="150" stroke="#8a8f98"/>` + [0, 9, 18].map(v => `<text class="dim" x="24" y="${B(v) + 4}" text-anchor="end">${v}</text>`).join("") + [1, 50, 100].map(v => `<text class="dim" x="${A(v)}" y="167" text-anchor="middle">${v}</text>`).join("") + `<path d="${Array.from({ length: 100 }, (_, i) => `${i ? "L" : "M"}${A(i + 1)},${B(Math.sqrt(one[0] + one[1] * i))}`).join("")}" fill="none" stroke="${WAY.reinforce}" stroke-width="2.5"/><line x1="${A(1)}" y1="${B(D.noise[1])}" x2="${A(100)}" y2="${B(D.noise[1])}" stroke="${WAY.soft}" stroke-width="2.5"/>` + D.noise.map((v, i) => `<circle cx="${A(g)}" cy="${B(v)}" r="5.5" fill="${WAY[i ? "soft" : "reinforce"]}" stroke="#fff" stroke-width="2"/>`).join("")); };
      return listen(model, ["data"], draw);
    } };
    """
    )
    _css = BASE_CSS
    guests = traitlets.Int(10).tag(sync=True)
    data = traitlets.Dict().tag(sync=True)

    def __init__(self):
        super().__init__()
        self.refresh()

    @traitlets.observe("guests")
    def refresh(self, _change=None):
        ways = [slopes("reinforce", None, 4000, 3, self.guests), slopes("soft", 0.5, 4000, 3)]
        costs = COST(np.eye(3))
        # Exact: the first guest's own variance, and what each further guest adds.
        own = ((costs - costs.mean()) * (np.eye(3)[1] - 1 / 3)).var()
        self.data = {
            "dots": [w[:220].tolist() for w in ways],
            "noise": [float(w.std()) for w in ways],
            "one": [float(own), float(costs.var() * 2 / 9)],
            "truth": TRUE_SLOPE,
            "bias": float(slopes("soft", 0.5, 20000, 1).mean() - TRUE_SLOPE),
        }


@app.class_definition(hide_code=True)
class Jobs(anywidget.AnyWidget):
    """Choose the right tool for each job."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const list = model.get("jobs"), tools = model.get("tools"), root = div("gs"), say = div("say"), said = {}; root.append(say); el.append(root);
      list.forEach(([text, right, why], i) => { const card = div("card"), bar = div("bar"), p = el_("p"); card.style.display = "block"; bar.style.margin = "6px 0 0"; const all = tools.map((t, k) => button(t, () => { if (k !== right) { all[k].disabled = true; said[i] ??= false; p.innerHTML = `<b>Not the best fit.</b> ${model.get("hints")[k]}`; if (!p.parentNode) card.append(p); return count(); } said[i] ??= true; card.className = "card ok"; all.forEach((b, j) => { b.disabled = true; b.setAttribute("aria-pressed", j === k); }); p.innerHTML = `<b>Yes.</b> ${why}`; if (!p.parentNode) card.append(p); done.add(i); count(); })); p.style.marginTop = "6px"; bar.append(...all); card.append(div("", `<b>${i + 1}.</b> ${text}`), bar); root.append(card); });
      const done = new Set(), count = () => { const r = Object.values(said).filter(Boolean).length; root.dataset.right = `${r}/${done.size}`; say.innerHTML = done.size ? `<b>${done.size} of ${list.length} solved</b>, ${r} at the first try.` : "Pick the simplest tool that does each job."; }; say.style.minHeight = "1.5em"; count();
    } };
    """
    )
    _css = BASE_CSS
    jobs = traitlets.List(JOBS).tag(sync=True)
    tools = traitlets.List(TOOLS).tag(sync=True)
    hints = traitlets.List(HINTS).tag(sync=True)


@app.function(hide_code=True)
def lab_run(way, hot, cold, batch, seed):
    """Train the machine, and compare what it believes with what guests get."""
    schedule = lambda q: hot * (cold / hot) ** q
    rng = np.random.default_rng(seed)
    path = gs.train(COST, DCOST, np.zeros(3), way, schedule, 300, batch, 0.1, rng)
    odds = gs.softmax(path)
    believed = []
    if way != "reinforce":
        luck = gs.gumbel((400, 3), np.random.default_rng(9))
        for step in range(0, 301, 10):
            y, _ = gs.gumbel_softmax(
                path[step], luck, schedule(step / 300), hard=way == "straight-through"
            )
            believed.append(float(COST(y).mean()))
    return odds, odds @ COST(np.eye(3)), believed


@app.class_definition(hide_code=True)
class Lab(anywidget.AnyWidget):
    """Train the drinks machine with your own choice of method and temperatures."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const root = div("gs"), b1 = div("bar"), b2 = div("bar"), say = div("say"), cols = div("cols"), L = div(), R = div(), G = div("goals"), set = k => v => save(model, { [k]: v });
      const [w, mark] = choice([["soft", "Gumbel-softmax"], ["straight-through", "straight-through"], ["reinforce", "REINFORCE"]], set("way")), temp = (t, k) => { const [l, i, o] = slider(t, -1, 1, .05, v => save(model, { [k]: +(10 ** v).toFixed(3) })); return [l, () => { const v = model.get(k), off = model.get("way") === "reinforce"; i.value = Math.log10(v); i.disabled = off; o.textContent = off ? "none" : v.toFixed(2); }]; }, hot = temp("τ at the start", "hot"), cold = temp("τ at the end", "cold"), [nl, ni, nb] = slider("Samples per step", 0, 6, 1, v => save(model, { batch: 2 ** v }));
      b1.append(...w, button("Other luck", () => save(model, { seed: model.get("seed") + 1 }))); b2.append(hot[0], cold[0], nl); cols.append(L, R); root.append(b1, b2, say, cols, G); el.append(root);
      const draw = () => { const D = model.get("data"), way = model.get("way"), col = WAY[way]; mark(way); hot[1](); cold[1](); ni.value = Math.log2(model.get("batch")); nb.textContent = model.get("batch"); say.innerHTML = D.say; root.dataset.real = D.real.at(-1);
        const P = D.odds.map(p => place(p, 300)), e = P.at(-1); L.innerHTML = `<h5>The odds, from equal (○) to trained (●)</h5>` + svg(300, 270, corners(300) + `<path d="M${P.map(p => p.map(v => v.toFixed(1))).join("L")}" fill="none" stroke="${col}" stroke-width="2.5"/><circle cx="${P[0][0]}" cy="${P[0][1]}" r="6" fill="none" stroke="currentColor" stroke-width="2"/><circle cx="${e[0]}" cy="${e[1]}" r="8" fill="${CUP[top(D.odds.at(-1))]}" stroke="currentColor" stroke-width="2"/>`);
        const X = (i, n) => 30 + i / (n - 1) * 310, Y = v => 200 - Math.min(v, 9) / 9 * 180, line = (a, s, d = "") => `<path d="${a.map((v, i) => `${i ? "L" : "M"}${X(i, a.length).toFixed(1)},${Y(v).toFixed(1)}`).join("")}" fill="none" stroke="${s}" stroke-width="2.5" ${d}/>`; R.innerHTML = `<h5>Average cost during 300 steps</h5>` + svg(350, 240, `<line x1="30" y1="200" x2="340" y2="200" stroke="#8a8f98"/>` + [0, 3, 6, 9].map(v => `<text class="dim" x="24" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join("") + line(D.real, "currentColor") + line(D.believed, col, `stroke-dasharray="6 4"`) + `<line x1="40" y1="225" x2="64" y2="225" stroke="currentColor" stroke-width="2.5"/><text x="70" y="229">real cups</text>` + (D.believed.length ? `<line x1="150" y1="225" x2="174" y2="225" stroke="${col}" stroke-width="2.5" stroke-dasharray="6 4"/><text x="180" y="229">cups seen in training</text>` : ""));
        G.replaceChildren(...model.get("goals").map((t, i) => el_("div", "goal" + (D.met[i] ? " ok" : ""), (D.met[i] ? "✓ " : "○ ") + t))); };
      return listen(model, ["data"], draw);
    } };
    """
    )
    _css = BASE_CSS
    way = traitlets.Unicode("soft").tag(sync=True)
    hot = traitlets.Float(2.0).tag(sync=True)
    cold = traitlets.Float(2.0).tag(sync=True)
    batch = traitlets.Int(8).tag(sync=True)
    seed = traitlets.Int(0).tag(sync=True)
    data = traitlets.Dict().tag(sync=True)
    goals = traitlets.List(GOALS).tag(sync=True)

    def __init__(self):
        super().__init__()
        self.met = [False] * len(GOALS)
        self.refresh()

    @traitlets.observe("way", "hot", "cold", "batch", "seed")
    def refresh(self, _change=None):
        odds, real, believed = lab_run(self.way, self.hot, self.cold, self.batch, self.seed)
        cup, end = int(SPOONS[odds[-1].argmax()]), real[-1]
        seen = believed[-1] if believed else end
        new = [
            self.way == "soft" and seen < 0.5 and end > 3,
            self.way == "soft" and self.hot >= 1.99 and end <= 1.1,
            self.way != "reinforce" and self.hot <= 0.21 and end > 3,
        ]
        self.met = [bool(a or b) for a, b in zip(self.met, new, strict=True)]
        say = f"The machine now prefers <b>{cup} spoons</b> ({odds[-1].max():.0%}). Real cups cost <b>{end:.2f}</b>; the best possible is 1."
        if believed:
            say += f" In training it saw a cost of <b>{seen:.2f}</b>."
        if all(self.met):
            say += " <b>All goals reached.</b>"
        self.data = {
            "odds": odds[::5].round(4).tolist(),
            "real": real[::10].round(4).tolist(),
            "believed": believed,
            "say": say,
            "met": self.met,
        }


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
        answers = []
        for args in calls:
            steps = 0
            answers.append(scope[name](*args))
        return answers
    finally:
        sys.settrace(previous)


@app.function(hide_code=True)
def part(*names):
    """The source of some functions of gumbel.py."""
    lines = GUMBEL.split("\n")
    nodes = [n for n in ast.parse(GUMBEL).body if getattr(n, "name", "") in names]
    return "\n\n\n".join("\n".join(lines[n.lineno - 1 : n.end_lineno]) for n in nodes)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Gumbel-softmax: learning through a random choice

    Neural networks learn by following slopes, but a random choice has no slope. **Gumbel-softmax** replaces the choice by a soft one that does, and this lesson shows how, when it helps, and how it can fool you.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. A choice<br/>has no slope"] -->|"so take the<br/>luck out"| B["2. Score + luck,<br/>highest wins"]
        B -->|"only “highest”<br/>still blocks"| C["3. Soften<br/>the winner"]
        C -->|"how<br/>soft?"| D["4. Bias<br/>or noise"]
        D -->|"worth it,<br/>compared to what?"| E["5. When<br/>to use it"]
    """)
    return


@app.cell(hide_code=True)
def _():
    base = mo.ui.slider(-3, 3, 0.1, value=1, label="score of A", show_value=True)
    heat = mo.ui.slider(0.1, 5, 0.1, value=1, label="temperature τ", show_value=True)
    dice = mo.ui.slider(1, 2000, 1, value=5, label="throws", show_value=True)
    return base, dice, heat


@app.cell(hide_code=True)
def _(base, dice, heat):
    _p = gs.softmax(np.array([base.value, 0, -1]) / heat.value)
    _bars = "".join(
        f'<div style="display:flex;gap:8px;align-items:center"><span style="width:6.5em">{n}: {v:.2f}</span><div style="height:14px;border-radius:3px;background:#8a8f98;width:{260 * v:.0f}px"></div></div>'
        for n, v in zip(["A", "B (score 0)", "C (score −1)"], _p, strict=True)
    )
    _mean = np.random.default_rng(4).integers(1, 7, 2000)[: dice.value].mean()
    mo.accordion(
        {
            "Optional refresher: logarithms and softmax": mo.vstack(
                [
                    mo.md(
                        r"The logarithm $\ln$ undoes $e^x$, and turns products into sums: $\ln(ab) = \ln a + \ln b$. **Softmax** turns any scores into odds that add up to 1: take $e^{\text{score}/\tau}$ for each, then divide by their sum."
                    ),
                    mo.hstack([base, heat], justify="start", gap=2, wrap=True),
                    mo.Html(_bars),
                ]
            ),
            "Optional refresher: slopes and learning": mo.md(
                r"The slope (derivative) says how much the cost changes per tiny step of a number: for $x^2$ it is $2x$. **Gradient descent** learns by stepping against the slope, again and again. A partial derivative $\partial$ is the slope for one number while the others stay fixed."
            ),
            "Optional refresher: averages of random numbers": mo.vstack(
                [
                    mo.md(
                        r"The expected value $\mathbb{E}$ is the average over endless tries: 3.5 for a die. With $n$ tries, the scatter around it shrinks like $1/\sqrt{n}$."
                    ),
                    mo.hstack(
                        [dice, mo.md(f"average: **{_mean:.2f}**")],
                        justify="start",
                        gap=2,
                        wrap=True,
                    ),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. A choice has no slope

    A drinks machine serves a cup with 0, 2 or 5 spoons of sugar, at random. The guest wants 3, and the cost is the distance squared: 9, 1 or 4. **Drag the dot**, and watch the served cup.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Wheel())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                r"The cost of one cup is flat, then jumps, so its slope teaches nothing. The *average* cost does have a slope. **Proof:** the odds are $p_i = e^{s_i} / \sum_k e^{s_k}$ for scores $s_i$, and cup $i$ costs $c_i$."
            ),
            proof(
                [
                    (r"\mathbb{E}[c] = \sum_i p_i c_i", "The average cost."),
                    (
                        r"\frac{\partial p_i}{\partial s_j} = p_i (\mathbb{1}_{i=j} - p_j)",
                        "The slope of softmax. The symbol is 1 if i = j, else 0.",
                    ),
                    (
                        r"\frac{\partial \mathbb{E}[c]}{\partial s_j} = p_j c_j - p_j \sum_i p_i c_i",
                        "Multiply by the costs and add up.",
                    ),
                    (
                        r"\frac{\partial \mathbb{E}[c]}{\partial s_j} = p_j \, (c_j - \mathbb{E}[c])",
                        "So raise the scores of cups that cost less than average.",
                    ),
                ]
            ),
            mo.md(
                "With 3 cups, this formula is all you need. With 20 choices among 10 options there are $10^{20}$ terms, and we can only try a few samples."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Move the luck out of the way

    Here is another way to choose at random: give every cup its score $\ln p$, add separate luck, and let the highest win. **Run many races, then try other kinds of luck.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Race())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                r"Of these, only **Gumbel luck** gives exactly the right odds: $g = -\ln(-\ln u)$, with $u$ uniform between 0 and 1. **Proof** that cup $i$ wins with chance $p_i$:"
            ),
            proof(
                [
                    (
                        r"P(g \le x) = P\left(u \le e^{-e^{-x}}\right) = e^{-e^{-x}}",
                        "Undo the two logarithms. A uniform u is below v with chance v.",
                    ),
                    (r"P(\ln p_j + g_j \le x) = e^{-p_j e^{-x}}", "Put x − ln p in place of x."),
                    (
                        r"\text{density of } i \text{ at } x: \;\; p_i e^{-x} \, e^{-p_i e^{-x}}",
                        "The slope of the previous line.",
                    ),
                    (
                        r"i \text{ at } x, \text{ others below}: \;\; p_i e^{-x} \prod_j e^{-p_j e^{-x}}",
                        "Separate luck, so multiply the chances.",
                    ),
                    (r"= p_i \, e^{-x} e^{-e^{-x}}", "The odds add up to 1."),
                    (
                        r"P(i \text{ wins}) = p_i \int_{-\infty}^{\infty} e^{-x} e^{-e^{-x}} dx",
                        "Add up over all x.",
                    ),
                    (
                        r"P(i \text{ wins}) = p_i \left[ e^{-e^{-x}} \right]_{-\infty}^{\infty} = p_i",
                        "The bracket goes from 0 to 1.",
                    ),
                ]
            ),
            mo.md(
                r"This is the **Gumbel-max trick**. Adding the same number to all scores changes no winner, so any scores $s_i$ will do, not only exact $\ln p_i$."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Soften the winner

    The luck is now just an input, and score + luck has a slope. Only “the highest wins” still jumps, so replace it by a softmax with **temperature** $\tau$:

    $$y_i = \frac{e^{(s_i + g_i)/\tau}}{\sum_k e^{(s_k + g_k)/\tau}}$$

    Each sample is now a blend: a point in a triangle whose corners are the real cups. **Cool it down, then heat it up.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Melt())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "No dot ever changes colour: temperature changes how soft a cup is, never who wins. **Proof**, with $w$ for the winner:"
            ),
            proof(
                [
                    (
                        r"\frac{y_i}{y_w} = e^{-(z_w - z_i)/\tau}, \quad z = s + g",
                        "Divide two softmax terms: the sums cancel.",
                    ),
                    (
                        r"z_w > z_i \;\Rightarrow\; y_w > y_i",
                        "For every τ > 0. So w stays the largest part.",
                    ),
                    (
                        r"\tau \to 0: \;\; y_i / y_w \to 0",
                        "The gap divided by τ grows without limit.",
                    ),
                    (
                        r"\tau \to 0: \;\; y_w \to 1",
                        "The parts add up to 1: a real cup, with exactly the right odds.",
                    ),
                    (
                        r"\tau \to \infty: \;\; y_i \to \tfrac{1}{3}",
                        "All ratios become 1: every cup is the same blend.",
                    ),
                ]
            ),
            mo.md(
                r"The slope that learning needs is now simple: $\partial y_i / \partial s_j = y_i (\mathbb{1}_{i=j} - y_j) / \tau$. [Jang and others](https://arxiv.org/abs/1611.01144) and [Maddison and others](https://arxiv.org/abs/1611.00712) found this idea separately in 2016; the latter call it the **Concrete** distribution."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Your turn: write it

    This version forgets the luck and the temperature, and breaks when scores are large. **Repair it.** `scores` and `u` are arrays of the same length.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
            def gumbel_softmax(scores, u, tau):
                # u holds uniform numbers between 0 and 1. NumPy is np.
                e = np.exp(scores)
                return e / e.sum()
        """).strip(),
        language="python",
        debounce=True,
    )
    mo.vstack([editor])
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _cases = [
        ("equal scores", np.zeros(3), np.array([0.2, 0.9, 0.5]), 1.0),
        ("a temperature of 0.5", np.array([1.0, 0.0, -1.0]), np.array([0.3, 0.6, 0.8]), 0.5),
        (
            "five options",
            np.log([0.1, 0.2, 0.3, 0.3, 0.1]),
            np.array([0.5, 0.1, 0.4, 0.7, 0.95]),
            2.0,
        ),
        ("scores near 1000", np.array([1000.0, 999.0, 998.0]), np.array([0.5, 0.5, 0.5]), 1.0),
        ("a temperature of 0.001", np.array([0.0, 1.0, 2.0]), np.array([0.9, 0.5, 0.5]), 0.001),
    ]
    try:
        with np.errstate(all="ignore"):
            _answers = run_reader_code(
                editor.value, "gumbel_softmax", [(s.copy(), u.copy(), t) for _, s, u, t in _cases]
            )
        _text, _kind = "**All 5 cases are right.** This is the whole method.", "success"
        for (_name, _s, _u, _t), _got in zip(_cases, _answers, strict=True):
            _want = gs.softmax((_s - np.log(-np.log(_u))) / _t)
            _got = np.asarray(_got, dtype=float)
            if _got.shape != _want.shape or not np.allclose(_got, _want, atol=1e-6):
                _hint = (
                    " Subtract the largest number before using `np.exp`."
                    if not np.isfinite(_got).all()
                    else ""
                )
                _text = f"**Not yet.** With {_name}, expected `{_want.round(3).tolist()}`, but got `{_got.round(3).tolist()}`.{_hint}"
                _kind = "warn"
                break
    except Exception as _error:  # noqa: BLE001, the reader's code can fail in any way
        _text, _kind = f"`{type(_error).__name__}: {_error}`", "danger"
    mo.callout(mo.md(_text), kind=_kind)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md("""
    ```python
    def gumbel_softmax(scores, u, tau):
        z = (scores - np.log(-np.log(u))) / tau
        e = np.exp(z - z.max())
        return e / e.sum()
    ```
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. How soft? Bias or noise

    Learning needs the slope of the average cost of *real* cups, and gets an estimate from blends. **Move the temperature, then take more samples.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Target())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                r"Hot cups aim at the wrong place, and cold ones scatter. **Proof for two options**, with scores $s$ and 0: then $y = \sigma\left(\frac{s + x}{\tau}\right)$, where $\sigma$ is the S-curve $\frac{1}{1 + e^{-t}}$, and $x$, the difference of two Gumbels, has density $h = \sigma'$."
            ),
            proof(
                [
                    (
                        r"\mathbb{E}\left[\frac{\partial y}{\partial s}\right] = \int \frac{1}{\tau} \sigma'\!\left(\frac{s+x}{\tau}\right) h(x) \, dx",
                        "Average the slope over all luck.",
                    ),
                    (r"= \int \sigma'(t) \, h(\tau t - s) \, dt", "Put x = τt − s."),
                    (
                        r"\tau \to 0: \;\; \to h(-s) = p(1-p)",
                        "The area under σ' is 1. This is the true slope of p: no bias.",
                    ),
                    (
                        r"\mathbb{E}\left[\left(\frac{\partial y}{\partial s}\right)^{2}\right] = \frac{1}{\tau} \int \sigma'(t)^2 \, h(\tau t - s) \, dt",
                        "Squares keep one factor 1/τ.",
                    ),
                    (
                        r"\mathbb{E}\left[\left(\frac{\partial y}{\partial s}\right)^{2}\right] \approx \frac{p(1-p)}{6\,\tau}",
                        "For small τ. The area under σ'² is 1/6, so the noise explodes.",
                    ),
                ],
                height=210,
            ),
            mo.md(r"""
    In words: when cold, almost every sample has slope 0, and a few near-ties have a huge one. So people often start warm and cool down, for example with $\tau = \max(0.5, e^{-rt})$ at step $t$ in the original paper, for a small rate $r$.

    ### Straight-through: serve whole cups, learn from soft ones

    Some machines can't serve blends, not even in training. The **straight-through** version sends the whole pick forward and uses the slope of the soft one backward: `y = hard + (soft - soft.detach())`, where `detach` means “count this as a constant”. Try it above: the forward pass is honest, but the slope is still biased, and here it is noisier.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. When to use it

    The main rival, **REINFORCE**, serves whole cups, and raises the scores of picks that cost less than usual. It has no bias at all, so why not always use it? **Serve more guests at once, when only the total cost is known.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Crowd())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "REINFORCE can't tell whose cup was bad, so every guest adds noise. Gumbel-softmax follows the slope back to each cup. **Proof that REINFORCE is right on average:**"
            ),
            proof(
                [
                    (
                        r"\frac{\partial}{\partial s} \sum_i p_i c_i = \sum_i c_i \frac{\partial p_i}{\partial s}",
                        "The costs don't depend on the score.",
                    ),
                    (
                        r"\frac{\partial p_i}{\partial s} = p_i \frac{\partial \ln p_i}{\partial s}",
                        "Because the slope of ln p is p'/p.",
                    ),
                    (
                        r"= \sum_i p_i \left( c_i \frac{\partial \ln p_i}{\partial s} \right)",
                        "A sum weighted by the odds is an average.",
                    ),
                    (
                        r"= \mathbb{E}\left[ c \, \frac{\partial \ln p}{\partial s} \right]",
                        "So sample whole cups. No slope of the cost is needed.",
                    ),
                ]
            ),
            mo.md("""
    Does the noise matter in the end? I trained all three ways on many guests, 300 steps of 8 samples, and kept the best of five step sizes for each:

    | Guests | REINFORCE | Gumbel-softmax | Straight-through |
    | ---: | ---: | ---: | ---: |
    | 1 | 1.00 | 1.01 | 1.00 |
    | 10 | 1.01 | 1.01 | 1.01 |
    | 100 | 1.14 | 1.01 | 1.02 |
    | 300 | 1.45 | 1.02 | 1.03 |
    | 1,000 | 2.09 | 1.02 | 1.03 |

    Cost per guest, where 1 is perfect; the last two cooled from τ = 3 to 0.3. **Few choices: REINFORCE is just as good. Hundreds: it falls behind.**
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A{"Learn through<br/>the choice?"} -->|no| S["just sample"]
        A -->|yes| B{"Must it be a<br/>random pick?"}
        B -->|"no, blend"| P["plain<br/>softmax"]
        B -->|yes| C{"Few<br/>combinations?"}
        C -->|yes| E["try every<br/>option"]
        C -->|no| D{"Does the cost<br/>have a slope?"}
        D -->|no| R["REINFORCE"]
        D -->|yes| F{"Are blends OK<br/>in training?"}
        F -->|yes| G["Gumbel-<br/>softmax"]
        F -->|no| H["straight-<br/>through"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Choose a tool for each job:**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Jobs())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    | Used in | The choice | Version |
    | :--- | :--- | :--- |
    | [FBNet](https://arxiv.org/abs/1812.03443) | which building block goes in each layer of a network | soft, cooled down |
    | [wav2vec 2.0](https://arxiv.org/abs/2006.11477) | which codebook entry describes a bit of speech | straight-through, cooled from τ = 2 |
    | [DynamicViT](https://arxiv.org/abs/2106.02034) | which parts of a picture to ignore | whole picks: keep or drop |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Putting it together: train the machine

    All ideas meet here: the scores learn, the luck is Gumbel, and you set the temperature. **Reach all three goals.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Lab())
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Hints": mo.md("""
    1. A hot blend of 0, 2 and 5 spoons can have exactly 3 spoons. Keep the temperature high from start to end.
    2. Start hot for a steady direction, and end cold for honest cups.
    3. Use straight-through with 1 sample per step and τ = 0.1 throughout. A few huge slopes decide everything, so press “Other luck” if it works by accident.
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So watch two things in practice: measure the cost with **whole picks**, not blends, and check that training ends cold enough for the two to agree.

    ## Use it
    """)
    return


@app.cell(hide_code=True)
def _():
    _code = lambda text: mo.md(f"```python\n{text.strip()}\n```")
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "PyTorch": mo.vstack(
                        [
                            mo.md(
                                "PyTorch has it built in. It expects **scores, not odds** (tested with PyTorch 2.16.0; it can't run in this page):"
                            ),
                            _code(TORCH),
                        ]
                    ),
                    "Sample and slope": _code(
                        part("gumbel", "softmax", "one_hot", "gumbel_softmax")
                    ),
                    "REINFORCE": _code(part("reinforce")),
                    "Training": _code(part("train")),
                }
            ),
            mo.download(
                GUMBEL.encode(), filename="gumbel.py", label="gumbel.py (NumPy, runs this page)"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("""
    ## Check yourself

    Drag each cause to its effect.
    """),
            mo.ui.anywidget(
                MatchingWidget(
                    question="What happens?",
                    left=[
                        "very high temperature",
                        "very low temperature",
                        "bell-curve luck instead of Gumbel",
                        "odds passed in place of scores",
                        "the cost has no slope",
                    ],
                    right=[
                        "use REINFORCE",
                        "slopes are mostly 0, sometimes huge",
                        "every sample is nearly the same blend",
                        "winners close to the right shares, but not exact",
                        "likely options win too rarely",
                    ],
                    correct_matches={0: 2, 1: 1, 2: 3, 3: 4, 4: 0},
                )
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** drawing several different options at once, and ways to reduce the bias or noise further, such as [REBAR](https://arxiv.org/abs/1703.07370), [Rao-Blackwellization](https://arxiv.org/abs/2010.04838) and [ReinMax](https://arxiv.org/abs/2304.08612).

    **Sources:** the papers by [Jang, Gu and Poole](https://arxiv.org/abs/1611.01144) and [Maddison, Mnih and Teh](https://arxiv.org/abs/1611.00712), and a [survey of Gumbel tricks](https://arxiv.org/abs/2110.01515). The drinks machine is invented.
    """)
    return


if __name__ == "__main__":
    app.run()
