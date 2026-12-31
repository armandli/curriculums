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
#     "wigglystuff",
# ]
#
# [tool.curriculum]
# title = "Langevin dynamics: finding what is likely by shaking"
# summary = "Shape a landscape and shake a crowd of marbles in it, use it on a molecule and a line fit, and see which landscapes break it, stall it or fool it."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Langevin dynamics")

with app.setup:
    import sys
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = the pull downhill, orange = shaking and heat,
    # green = the true answer, purple = marbles, grey = what you drag, red = broken.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { plain: "#8a8f98", pull: "#2f7fe0", shake: "#e07b00", walk: "#a44bb3", truth: "#15a88a", bad: "#e0442e" };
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
    const save = (model, values) => { Object.entries(values).forEach(([k, v]) => model.set(k, v)); model.save_changes(); };
    const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));
    // Buttons of which one is on: [value, text] pairs for one trait.
    const choice = (model, key, list) => { const all = list.map(([v, t]) => [v, button(t, () => save(model, { [key]: v }))]);
      return [all.map(a => a[1]), () => all.forEach(([v, b]) => b.setAttribute("aria-pressed", v === model.get(key)))]; };
    // Shares of a crowd in equal bins, and of a landscape's true answer in the same bins.
    const shares = (xs, lo, hi, n) => { const out = new Float64Array(n); for (const x of xs) { const i = Math.floor((x - lo) / (hi - lo) * n); if (i >= 0 && i < n) out[i] += 1 / xs.length; } return out; };
    const truth = (V, T, lo, hi, n, fine = 10) => { const out = new Float64Array(n); let sum = 0, low = Infinity;
      for (let i = 0; i < n * fine; i++) low = Math.min(low, V(lo + (i + .5) * (hi - lo) / n / fine));
      for (let i = 0; i < n * fine; i++) { const w = Math.exp((low - V(lo + (i + .5) * (hi - lo) / n / fine)) / T); out[Math.floor(i / fine)] += w; sum += w; } return out.map(v => v / sum); };
    const misplaced = (crowd, right) => right.reduce((s, v, i) => s + Math.max(0, v - crowd[i]), 0);
    // Purple bars for the crowd, a green outline for the true answer.
    const compare = (g, crowd, right, X, lo, hi, base, tall) => { const n = right.length, d = (hi - lo) / n, top = Math.max(...right) * 1.35, H = v => Math.min(1.15, v / top) * tall;
      crowd.forEach((v, i) => { if (v) g.append(make("rect", { x: X(lo + i * d) + .5, y: base - H(v), width: X(d) - X(0) - 1, height: H(v), fill: C.walk, "fill-opacity": .6 })); });
      const pts = []; right.forEach((v, i) => pts.push([X(lo + i * d), base - H(v)], [X(lo + (i + 1) * d), base - H(v)])); g.append(make("polyline", { points: path(pts), fill: "none", stroke: C.truth, "stroke-width": 2.5 }));
      g.append(make("line", { x1: X(lo), x2: X(hi), y1: base, y2: base, class: "axis" })); };
    // A play button that calls tick() until it returns false or the reader pauses.
    const player = (label, tick, ms = 50) => { let stop = null; const halt = () => { if (stop) stop(); stop = null; b.textContent = "▶ " + label; };
      const b = button("▶ " + label, () => { if (stop) return halt(); b.textContent = "❚❚ Pause"; stop = loop(() => { if (tick() === false) { halt(); return false; } }, ms); }); return [b, halt]; };
    // Wait for a pause in changes before a heavy redraw.
    const calm = (f, ms = 60) => { let id = 0; const g = () => { clearTimeout(id); id = setTimeout(f, ms); }; g.cancel = () => clearTimeout(id); return g; };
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
    .pg .say { min-height: 4.4em; line-height: 1.45; margin: 6px 0; }
    """

    LANGEVIN = r'''
    """Langevin sampling with NumPy. Each row of x is one walker; V is the height, dV its slope."""

    import numpy as np


    def langevin(dV, x, h, steps, T=1.0, seed=0):
        """Plain Langevin: only needs the slope. Slightly too wide for any step size h > 0."""
        rng = np.random.default_rng(seed)
        path = []
        for _ in range(steps):
            x = x - h * dV(x) + np.sqrt(2 * h * T) * rng.normal(size=x.shape)
            path.append(x)
        return np.array(path)  # (steps, walkers, numbers per walker)


    def checked(V, dV, x, h, steps, T=1.0, seed=0):
        """Langevin with a check of every move (MALA). Also needs the height. No bias."""
        rng = np.random.default_rng(seed)

        def cost(a, b):  # how unlikely the move a -> b is
            return ((b - a + h * dV(a)) ** 2).sum(-1) / (4 * h * T)

        path, kept = [], 0
        for _ in range(steps):
            new = x - h * dV(x) + np.sqrt(2 * h * T) * rng.normal(size=x.shape)
            log_ok = (V(x) - V(new)) / T + cost(x, new) - cost(new, x)
            ok = np.log(1 - rng.random(len(x))) < log_ok
            x = np.where(ok[:, None], new, x)
            kept += ok.mean()
            path.append(x)
        return np.array(path), kept / steps  # aim for about 0.57 kept


    def with_momentum(dV, x, h, steps, friction=1.0, T=1.0, seed=0):
        """Langevin with speed (underdamped, BAOAB). h is a time step."""
        rng = np.random.default_rng(seed)
        v = np.sqrt(T) * rng.normal(size=x.shape)
        keep = np.exp(-friction * h)
        pull = -dV(x)
        path = []
        for _ in range(steps):
            v = v + h / 2 * pull
            x = x + h / 2 * v
            v = keep * v + np.sqrt((1 - keep**2) * T) * rng.normal(size=x.shape)
            x = x + h / 2 * v
            pull = -dV(x)
            v = v + h / 2 * pull
            path.append(x)
        return np.array(path)


    def hot_helpers(V, dV, x, h, steps, temperatures=(1, 2, 4, 8), every=10, seed=0):
        """Hotter copies cross passes and hand their places down."""
        rng = np.random.default_rng(seed)
        T = np.array(temperatures, dtype=float)
        x = np.repeat(x[None], len(T), axis=0)  # (temperatures, walkers, numbers)
        path = []
        for n in range(steps):
            x = x - h * dV(x) + np.sqrt(2 * h * T)[:, None, None] * rng.normal(size=x.shape)
            if n % every == 0:
                for i in range(len(T) - 1):
                    log_ok = (V(x[i]) - V(x[i + 1])) * (1 / T[i] - 1 / T[i + 1])
                    ok = (np.log(1 - rng.random(x.shape[1])) < log_ok)[:, None]
                    x[i], x[i + 1] = np.where(ok, x[i + 1], x[i]), np.where(ok, x[i], x[i + 1])
            path.append(x[0].copy())
        return np.array(path)


    def disagreement(path):
        """R-hat: do walkers agree? Above 1.01, run longer."""
        n = len(path)
        within = path.var(axis=0, ddof=1).mean(axis=0)
        between = path.mean(axis=0).var(axis=0, ddof=1)
        return np.sqrt((n - 1) / n + between / within)
    '''
    LANGEVIN = dedent(LANGEVIN).strip() + "\n"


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
    """The lines of langevin.py from one definition to another."""
    return LANGEVIN[LANGEVIN.index(start) : LANGEVIN.index(end) if end else None].strip()


@app.class_definition(hide_code=True)
class Shake(anywidget.AnyWidget):
    """A crowd of marbles in a landscape the reader shapes by dragging."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 372" }), say = div("say"), N = 3000, LO = -3.5, HI = 3.5, n = 35, h = .01, r = rng(3);
      const X = x => 370 + x * 98, Y = v => 200 - v * 40, M = 700; let xs = new Float64Array(N), V, S, right;
      const spread = () => { for (let i = 0; i < N; i++) xs[i] = 1.5 + .1 * r.n(); };
      const height = () => { const H = model.get("land"), at = x => { const u = clamp(x + 3, 0, 5.999999), i = Math.floor(u), t = u - i, m = k => k <= 0 || k >= 6 ? 0 : (H[k + 1] - H[k - 1]) / 2;
          return (2 * t ** 3 - 3 * t * t + 1) * H[i] + (t ** 3 - 2 * t * t + t) * m(i) + (3 * t * t - 2 * t ** 3) * H[i + 1] + (t ** 3 - t * t) * m(i + 1) + 14 * Math.max(0, Math.abs(x) - 2.8) ** 2; };
        const g = range(M + 1, i => at(LO + i * (HI - LO) / M)), look = a => x => { const u = clamp((x - LO) / (HI - LO) * M, 0, M - .001), i = Math.floor(u); return a[i] + (u - i) * (a[i + 1] - a[i]); };
        const s = g.map((_, i) => (g[Math.min(M, i + 1)] - g[Math.max(0, i - 1)]) / ((Math.min(M, i + 1) - Math.max(0, i - 1)) * (HI - LO) / M)); V = look(g); S = look(s); right = truth(V, model.get("T"), LO, HI, n); };
      const go = k => { const p = model.get("pull"), q = model.get("shake"), a = Math.sqrt(2 * h * model.get("T")); for (; k > 0; k--) for (let i = 0; i < N; i++) xs[i] = clamp(xs[i] - (p ? h * S(xs[i]) : 0) + (q ? a * r.n() : 0), LO, HI); };
      const [play, halt] = player("Let time run", () => { go(6); show(); });
      const flip = (key, text) => { const b = button(text, () => save(model, { [key]: !model.get(key) })); return [b, () => b.setAttribute("aria-pressed", model.get(key))]; };
      const [b1, s1] = flip("pull", "Pull downhill"), [b2, s2] = flip("shake", "Shake"); b1.style.borderColor = C.pull; b2.style.borderColor = C.shake;
      bar.append(play, b1, b2, button("Drop all in one spot", () => { spread(); show(); }));
      const [kn, showK] = knobs(model, [["T", "Temperature T (strength of the shaking)", .2, 3, .1, v => v.toFixed(1)]]); box.append(bar, kn, svg, say); el.append(box);
      const live = make("g"), hands = make("g"); svg.append(live, hands);
      const set = (i, v) => { const H = [...model.get("land")]; H[i] = clamp(v, 0, 4); save(model, { land: H }); };
      const knob = range(7, i => { const c = make("circle", { r: 8, class: "handle", fill: "#59606b", tabindex: 0, role: "slider", "aria-label": `Height ${i + 1}` }); hands.append(c); follow(svg, c, (x, y) => set(i, (200 - y) / 40)); arrows(c, (dx, dy) => set(i, model.get("land")[i] + dy * .2)); return c; });
      const show = () => { live.replaceChildren(); const pts = range(141, i => { const x = LO + i * .05; return [X(x), Y(V(x))]; });
        live.append(make("polygon", { points: path([...pts, [X(HI), 212], [X(LO), 212]]), fill: "#8a8f98", "fill-opacity": .16 }), make("polyline", { points: path(pts), class: "ink" }));
        for (let i = 0; i < 110; i++) live.append(make("circle", { cx: X(xs[i]), cy: Math.max(4, Y(V(xs[i])) - 5), r: 4, fill: C.walk, "fill-opacity": .65 }));
        compare(live, shares(xs, LO, HI, n), right, X, LO, HI, 350, 105); live.append(make("text", { x: X(LO), y: 232 }, "Where the crowd is"), make("text", { x: X(HI), y: 232, "text-anchor": "end", style: `fill:${C.truth};font-weight:700` }, "green: the promised shape"), make("text", { x: 370, y: 368, "text-anchor": "middle" }, "place x"));
        const off = misplaced(shares(xs, LO, HI, n), right), p = model.get("pull"), q = model.get("shake"), T = model.get("T");
        say.innerHTML = p && q ? (off < .08 ? `<b>The crowd fills the green shape</b> (${(100 * off).toFixed(0)}% misplaced, which is chance). Every marble still moves; only the crowd stands still. ${T < .5 ? "Cool marbles stay near valley floors." : T > 2 ? "Hot marbles hardly notice the landscape." : ""}` : `<b>${(100 * off).toFixed(0)}% of the crowd is still in the wrong place.</b> Let time run. Then drag a grey handle, and watch the crowd follow.`)
          : p ? "<b>Pull only:</b> every marble rolls to the nearest valley floor and stays. This is gradient descent: one answer per valley, no sense of how likely each is." : q ? "<b>Shaking only:</b> the marbles ignore the landscape and end up everywhere between the walls." : "<b>Nothing moves.</b> Switch on the pull, the shaking, or both."; };
      const draw = () => { showK(); s1(); s2(); height(); model.get("land").forEach((v, i) => { knob[i].setAttribute("cx", X(i - 3)); knob[i].setAttribute("cy", Math.max(8, Y(V(i - 3)))); }); show(); };
      spread(); height(); go(130); const off = listen(model, ["land", "T", "pull", "shake"], draw); return () => { halt(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    land = traitlets.List([2.8, 0.9, 0.2, 1.9, 0.8, 1.2, 3.2]).tag(sync=True)
    T = traitlets.Float(0.8).tag(sync=True)
    pull = traitlets.Bool(True).tag(sync=True)
    shake = traitlets.Bool(True).tag(sync=True)


@app.class_definition(hide_code=True)
class Flows(anywidget.AnyWidget):
    """Paint a crowd and see the downhill flow fight the spreading flow."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 400" }), say = div("say"), n = 20, d = .3, W = 34, L = 30, T = 1;
      const V = range(n, i => { const x = (i - 9.5) * d; return .9 * (x * x / 2.2 - 1) ** 2 + .35 * x; }), low = Math.min(...V), e = V.map(v => Math.exp(low - v)), Z = e.reduce((a, b) => a + b), best = e.map(v => v / Z);
      const start = { left: range(n, i => Math.exp(-((i - 3.5) ** 2) / 5)), flat: range(n, () => 1), balance: [...best] }; let p = start.left;
      const norm = () => { const s = p.reduce((a, b) => a + b) || 1; p = p.map(v => v / s); };
      // Between two neighbours: downhill flow = -slope * crowd, spreading flow = -T * change of crowd.
      const flows = () => range(n - 1, i => { const a = Math.max(p[i], 1e-12), b = Math.max(p[i + 1], 1e-12), mid = Math.abs(b - a) < 1e-9 * a ? a : (b - a) / Math.log(b / a); return [-(V[i + 1] - V[i]) / d * mid / d, -T * (b - a) / d / d]; });
      const go = k => { for (; k > 0; k--) { const f = flows(); f.forEach(([a, b], i) => { const m = clamp((a + b) * .012, -p[i + 1] * .45, p[i] * .45); p[i] -= m; p[i + 1] += m; }); } };
      const [play, halt] = player("Let time run", () => { go(2); draw(); return size() > .002; });
      const use = k => () => { halt(); p = [...start[k]]; norm(); draw(); }; bar.append(play, button("Crowd on the left", use("left")), button("Spread evenly", use("flat")), button("The balanced crowd", use("balance"))); box.append(bar, svg, say); el.append(box);
      const live = make("g"), pad = make("rect", { x: L, y: 100, width: n * W, height: 140, fill: "transparent", style: "cursor:crosshair;touch-action:none", tabindex: 0, role: "slider", "aria-label": "Crowd: left and right choose a bar, up and down change it" }); svg.append(live, pad); let at = 5;
      follow(svg, pad, (x, y) => { halt(); at = clamp(Math.floor((x - L) / W), 0, n - 1); p[at] = clamp((240 - y) / 700, .0005, .2); draw(); });
      ["pointerup", "pointercancel"].forEach(t => pad.addEventListener(t, () => { norm(); draw(); }));
      arrows(pad, (dx, dy) => { at = clamp(at + dx, 0, n - 1); if (dy) { p[at] = clamp(p[at] + dy * .01, .0005, .2); norm(); } draw(); });
      const size = () => flows().reduce((s, [a, b]) => s + Math.abs(a + b), 0) / n;
      const draw = () => { live.replaceChildren(); const mid = i => L + (i + .5) * W;
        live.append(make("polyline", { points: path(V.map((v, i) => [mid(i), 84 - 17 * v])), class: "ink" }), make("text", { x: 370, y: 14, "text-anchor": "middle" }, "landscape V"), make("text", { x: L, y: 112 }, "the crowd: paint it"));
        p.forEach((v, i) => live.append(make("rect", { x: L + i * W + 2, y: 240 - Math.min(140, v * 700), width: W - 4, height: Math.min(140, v * 700), rx: 2, fill: C.walk, "fill-opacity": i === at ? .85 : .6 })));
        live.append(make("polyline", { points: path(best.flatMap((v, i) => [[L + i * W, 240 - v * 700], [L + (i + 1) * W, 240 - v * 700]])), fill: "none", stroke: C.truth, "stroke-width": 2 }), make("line", { x1: L, x2: L + n * W, y1: 240, y2: 240, class: "axis" }));
        const f = flows(), row = (y, name, color, get) => { live.append(make("text", { x: L, y: y - 15 }, name)); f.forEach((v, i) => { const u = get(v), s = Math.sign(u) * Math.min(15, Math.sqrt(Math.abs(u)) * 17); if (Math.abs(s) > 1.2) arrow(live, L + (i + 1) * W - s, y, L + (i + 1) * W + s, y, color, 2.2); else live.append(make("circle", { cx: L + (i + 1) * W, cy: y, r: 1.6, fill: color })); }); };
        row(282, "downhill flow", C.pull, v => v[0]); row(328, "spreading flow", C.shake, v => v[1]); row(374, "both together", C.walk, v => v[0] + v[1]);
        const s = size(); say.innerHTML = s < .004 ? "<b>Balance.</b> At every place, as many marbles are shaken uphill as roll down. The arrows are as busy as before, yet the crowd no longer changes." : `<b>The flows don't cancel, so the crowd is changing.</b> Marbles roll down (blue) and leave crowded places (orange). Paint the bars, then try to find a crowd where the last row vanishes.`; };
      norm(); draw(); return halt;
    } };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Butane(anywidget.AnyWidget):
    """A butane molecule twisting under heat."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"), N = 1500, n = 36, P = 2 * Math.PI, r = rng(8), c = [355.03, -68.19, 791.32];
      const E = f => c[0] * (1 + Math.cos(f)) + c[1] * (1 - Math.cos(2 * f)) + c[2] * (1 + Math.cos(3 * f)), dE = f => -c[0] * Math.sin(f) + 2 * c[1] * Math.sin(2 * f) - 3 * c[2] * Math.sin(3 * f);
      const xs = new Float64Array(N).fill(Math.PI), h = .008, wrap = f => ((f % P) + P) % P;
      const go = k => { const T = model.get("T"), a = Math.sqrt(2 * h); for (; k > 0; k--) for (let i = 0; i < N; i++) xs[i] = wrap(xs[i] - h * dE(xs[i]) / T + a * r.n()); };
      const [play, halt] = player("Let time run", () => { go(16); show(); }); bar.append(play, button("Stretch all molecules", () => { xs.fill(Math.PI); show(); })); const [kn, showK] = knobs(model, [["T", "Temperature", 250, 900, 10, v => `${v} K (${v - 273} °C)`]]); box.append(bar, kn, svg, say); el.append(box);
      const live = make("g"); svg.append(live); const X = f => 330 + f / P * 390, isT = f => f > P / 3 && f < 2 * P / 3;
      const show = () => { live.replaceChildren(); const T = model.get("T"), O = [140, 165], f = xs[0], ball = (a, R, from, color, big, front) => { const x = O[0] + R * Math.sin(a), y = O[1] - R * Math.cos(a); live.append(make("line", { x1: O[0] + from * Math.sin(a), y1: O[1] - from * Math.cos(a), x2: x, y2: y, stroke: color, "stroke-width": front ? 6 : 5, "stroke-opacity": front ? 1 : .8 }), make("circle", { cx: x, cy: y, r: big ? 17 : 8, fill: color })); if (big) live.append(make("text", { x, y: y + 4, "text-anchor": "middle", style: "fill:#fff;font-weight:700" }, "CH₃")); };
        [1, 2].forEach(k => ball(f + k * P / 3, 92, 34, C.plain, false, false)); ball(f, 98, 34, C.walk, true, false); live.append(make("circle", { cx: O[0], cy: O[1], r: 34, fill: "#8a8f98", "fill-opacity": .35, stroke: "#8a8f98", "stroke-width": 2 })); [1, 2].forEach(k => ball(k * P / 3, 76, 0, C.plain, false, true)); ball(0, 80, 0, "#59606b", true, true);
        live.append(make("text", { x: O[0], y: 18, "text-anchor": "middle", class: "big" }, "One molecule, seen end-on"), make("text", { x: O[0], y: 318, "text-anchor": "middle" }, `twist ${(f * 180 / Math.PI).toFixed(0)}°`));
        live.append(make("text", { x: X(P / 2), y: 18, "text-anchor": "middle", class: "big" }, `Energy, and ${N.toLocaleString("en")} molecules`), make("polyline", { points: path(range(121, i => [X(i / 120 * P), 130 - E(i / 120 * P) * .042])), class: "ink" }));
        for (let i = 0; i < 60; i++) live.append(make("circle", { cx: X(xs[i]), cy: 126 - E(xs[i]) * .042, r: 3.5, fill: C.walk, "fill-opacity": .65 }));
        const right = truth(E, T, 0, P, n); compare(live, shares(xs, 0, P, n), right, X, 0, P, 290, 125); [0, 60, 180, 300, 360].forEach(v => live.append(make("text", { x: X(v / 360 * P), y: 306, "text-anchor": "middle" }, v + "°"))); live.append(make("text", { x: X(P / 2), y: 322, "text-anchor": "middle" }, "stretched"), make("text", { x: X(P / 6), y: 322, "text-anchor": "middle" }, "bent"), make("text", { x: X(5 * P / 6), y: 322, "text-anchor": "middle" }, "bent"));
        const want = right.slice(n / 3, 2 * n / 3).reduce((a, b) => a + b), have = xs.filter(isT).length / N;
        say.innerHTML = `<b>Stretched now: ${(100 * have).toFixed(0)}%. Promised for ${T} K: ${(100 * want).toFixed(0)}%.</b> ` + (Math.abs(have - want) < .03 ? `Heat it, and more molecules bend. ${T < 350 ? "" : "Cooling it again takes far longer to settle: try 250 K."}` : T < 350 ? "Few shakes are strong enough to climb the pass, so this takes a while. Section 5 returns to that." : "Let time run until the purple bars fill the green shape."); };
      const draw = () => { showK(); show(); }; go(220); const off = listen(model, ["T"], draw); return () => { halt(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    T = traitlets.Int(450).tag(sync=True)


@app.class_definition(hide_code=True)
class Fits(anywidget.AnyWidget):
    """Drag data points; a Langevin crowd of lines shows which fits are believable."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"), N = 300, NU = 4, S2 = .16, r = rng(12), PX = [-.95, -.7, -.35, 0, .3, .65, .95];
      const X = x => 215 + x * 180, Y = y => 150 - y * 66, A = b => 590 + b * 62, B = a => 150 - a * 66; let a = new Float64Array(N), b = new Float64Array(N);
      // Height of the landscape for the line a + b x: how badly it misses the points, plus a mild wish for small numbers.
      const V = (u, w, D) => D.reduce((s, y, i) => s + (NU + 1) / 2 * Math.log(1 + (y - u - w * PX[i]) ** 2 / NU / S2), (u * u + w * w) / 50);
      const go = (k, keep) => { const D = model.get("data"), h = model.get("h"), q = Math.sqrt(2 * h), one = model.get("one"), m = PX.length; for (let s = 1; s <= k; s++) { for (let i = 0; i < N; i++) { let ga = a[i] / 25, gb = b[i] / 25; const pull = (j, w) => { const e = D[j] - a[i] - b[i] * PX[j], g = -w * (NU + 1) * e / (NU * S2 + e * e); ga += g; gb += g * PX[j]; };
          if (one) pull(Math.floor(r.u() * m), m); else for (let j = 0; j < m; j++) pull(j, 1); a[i] += -h * ga + q * r.n(); b[i] += -h * gb + q * r.n(); } if (keep && s % 15 === 0) for (let i = 0; i < N; i++) keep.push([a[i], b[i]]); } };
      const wide = pts => { const m = k => pts.reduce((s, p) => s + p[k], 0) / pts.length, x = m(0), y = m(1); return Math.sqrt(pts.reduce((s, p) => s + (p[0] - x) ** 2 + (p[1] - y) ** 2, 0) / pts.length); };
      const [play, halt] = player("Let the lines wander", () => { go(4); show(); }); const [btn, press] = choice(model, "one", [[false, "Slope from all 7 points"], [true, "Slope from 1 random point"]]); bar.append(play, ...btn);
      const [kn, showK] = knobs(model, [["h", "Step size h", .0005, .01, .0005, v => v.toFixed(4)]]); box.append(bar, kn, svg, say); el.append(box); const live = make("g"), hands = make("g"); svg.append(live, hands); let ratio = 1, band = [];
      const move = (i, y) => { const D = [...model.get("data")]; D[i] = clamp(y, -2.1, 2.1); save(model, { data: D }); };
      const knob = PX.map((x, i) => { const c = make("circle", { r: 8, cx: X(x), class: "handle", fill: "#59606b", tabindex: 0, role: "slider", "aria-label": `Data point ${i + 1}` }); hands.append(c); follow(svg, c, (_, y) => move(i, (150 - y) / 66)); arrows(c, (dx, dy) => move(i, model.get("data")[i] + dy * .1)); return c; });
      const show = () => { live.replaceChildren(); live.append(make("text", { x: 215, y: 14, "text-anchor": "middle", class: "big" }, "Lines through the data"), make("text", { x: 590, y: 14, "text-anchor": "middle", class: "big" }, "The same lines as marbles"), make("rect", { x: 450, y: 22, width: 280, height: 262, fill: "none", class: "grid" }), make("text", { x: 590, y: 302, "text-anchor": "middle" }, "slope of the line"), make("text", { x: 456, y: 38 }, "height of the line"), make("text", { x: 215, y: 302, "text-anchor": "middle" }, "drag the grey points"));
        const Yc = y => clamp(Y(y), 20, 290); for (let i = 0; i < 70; i++) live.append(make("line", { x1: X(-1.1), x2: X(1.1), y1: Yc(a[i] - 1.1 * b[i]), y2: Yc(a[i] + 1.1 * b[i]), stroke: C.walk, "stroke-opacity": .28, "stroke-width": 1.5 }));
        for (let i = 0; i < N; i++) if (Math.abs(b[i]) < 2.2 && Math.abs(a[i]) < 1.9) live.append(make("circle", { cx: A(b[i]), cy: B(a[i]), r: 2.6, fill: C.walk, "fill-opacity": .5 }));
        [1, -1].forEach(s => live.append(make("polyline", { points: path(band.map(([x, m, d]) => [X(x), Yc(m + s * 2 * d)])), fill: "none", stroke: C.truth, "stroke-width": 2.2, "stroke-dasharray": "6 4" }))); };
      const redo = () => { const D = model.get("data"), cells = []; let low = Infinity; for (let i = 0; i < 71; i++) for (let j = 0; j < 71; j++) { const u = -2.5 + i / 14, w = -3.5 + j / 10, v = V(u, w, D); cells.push([u, w, v]); low = Math.min(low, v); } let Z = 0; cells.forEach(c => { c[2] = Math.exp(low - c[2]); Z += c[2]; });
        const mean = f => cells.reduce((s, c) => s + c[2] * f(c), 0) / Z; band = range(12, k => { const x = -1.1 + .2 * k, m = mean(c => c[0] + c[1] * x); return [x, m, Math.sqrt(mean(c => (c[0] + c[1] * x - m) ** 2))]; });
        const mu = mean(c => c[0]), mw = mean(c => c[1]), right = Math.sqrt(mean(c => (c[0] - mu) ** 2 + (c[1] - mw) ** 2)), keep = []; go(Math.min(900, Math.ceil(.5 / model.get("h")))); go(450, keep); ratio = wide(keep) / right; show();
        say.innerHTML = (Math.abs(ratio - 1) < .08 ? `<b>The fan of lines has the right width</b> (${ratio.toFixed(2)} times the exact one; green dashes hold about 95%).` : `<b>The fan is ${ratio.toFixed(2)} times as wide as it should be.</b>`) + (model.get("one") ? " One random point gives a noisy slope: cheaper, but it adds shaking nobody asked for. A smaller step repairs most of it, because this extra noise shrinks faster than the wanted one." : " Pull one point far away: the lines first bend, then decide it is an outlier, and may split into two opinions on the way."); };
      const heavy = calm(redo), draw = () => { showK(); press(); model.get("data").forEach((y, i) => knob[i].setAttribute("cy", Y(y))); heavy(); };
      for (let i = 0; i < N; i++) { a[i] = r.n(); b[i] = r.n(); } const off = listen(model, ["data", "h", "one"], draw); return () => { halt(); heavy.cancel(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    data = traitlets.List([-1.0, -0.85, -0.1, -0.15, 0.65, 0.5, 1.15]).tag(sync=True)
    h = traitlets.Float(0.003).tag(sync=True)
    one = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Zoo(anywidget.AnyWidget):
    """Good and bad landscapes, with a checklist."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), bar2 = div("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), list = div("bar"), say = div("say"), N = 1200, LO = -8, HI = 8, n = 48, h = .1, r = rng(4);
      // height, slope, then the four conditions: finite total, honest slope, gentle bends, walls far out.
      const Z = { bowl: ["Bowl", x => x * x / 2, x => x, [1, 1, 1, 1], "Everything holds. The crowd forgets its start within a few dozen steps."],
        kink: ["Sharp crease", x => 1.5 * Math.abs(x), x => 1.5 * Math.sign(x), [1, 1, .5, 1], "The slope jumps at the crease. Each step may overshoot it, so the tip comes out a little blunt; nothing worse happens."],
        flat: ["Flattens far out", x => 1.5 * Math.log(1 + x * x), x => 3 * x / (1 + x * x), [1, 1, 1, .5], "Far out there is hardly any pull. Marbles come home, but slowly, and long trips never quite stop."],
        steep: ["Ever steeper walls", x => x ** 4 / 4, x => x ** 3, [1, 1, 0, 1], "At 5 the slope is 125. One step from there overshoots the valley and lands higher on the other side, and the next is worse."],
        waves: ["Endless waves", x => 1.2 * Math.cos(2 * x), x => -2.4 * Math.sin(2 * x), [0, 1, 1, 0], "Infinitely many equal valleys. The area under the curve is infinite, so there is no promised shape, and the crowd spreads forever."],
        cliff: ["Flat with cliffs", x => Math.abs(x) < 3 ? 0 : Infinity, () => 0, [1, 0, 0, 1], "Only places between the cliffs are possible. But the slope is 0 almost everywhere, so nothing warns a marble of a cliff."],
        stairs: ["Stairs", x => .8 * Math.floor(Math.abs(x)), () => 0, [1, 0, 0, 1], "Low stairs should be fuller. But every stair is level, so the slope says nothing. Counts, words and yes/no choices are like this."] };
      const names = ["The area under the curve is finite", "The slope exists and tells the truth", "Slopes change gently", "Walls keep rising far out"]; let xs = new Float64Array(N), t = 0, kept = 1;
      const [btn, press] = choice(model, "land", Object.entries(Z).map(([k, v]) => [k, v[0]])); bar.append(...btn); const reset = () => { xs.fill(model.get("start")); t = 0; kept = 1; };
      const go = k => { const [, V, S] = Z[model.get("land")], c = model.get("check"), a = Math.sqrt(2 * h); let ok = 0, all = 0; for (; k > 0 && t < 2000; k--, t++) for (let i = 0; i < N; i++) { const x = xs[i], m = x - h * S(x), y = clamp(m + a * r.n(), -1e9, 1e9); if (c) { all++; if (Math.log(1 - r.u()) >= V(x) - V(y) + ((y - m) ** 2 - (x - y + h * S(y)) ** 2) / 4 / h) continue; ok++; } xs[i] = y; } if (all) kept = ok / all; };
      const [play, halt] = player("Let time run", () => { go(5); show(); return t < 2000; }); const [b2, press2] = choice(model, "check", [[false, "Accept every move"], [true, "Check every move"]]); bar2.append(play, button("Back to the start", () => { reset(); show(); }), ...b2); box.append(bar, bar2, svg, list, say); el.append(box);
      const X = x => 370 + x * 44, live = make("g"), hand = make("circle", { r: 9, class: "handle", fill: "#59606b", tabindex: 0, role: "slider", "aria-label": "Starting place" }); svg.append(live, hand); const place = x => save(model, { start: clamp(Math.round(x * 10) / 10, -7.5, 7.5) }); follow(svg, hand, x => place((x - 370) / 44)); arrows(hand, dx => place(model.get("start") + dx * .5));
      const show = () => { live.replaceChildren(); const k = model.get("land"), [, V, , ok, why] = Z[k], c = model.get("check"), low = k === "waves" ? -1.2 : 0, Y = v => Math.max(10, 145 - 17 * (v - low)), pts = range(641, i => { const x = LO + i / 40; return [X(x), 145 - 17 * (Math.min(V(x), 60) - low)]; });
        live.append(make("polygon", { points: path([...pts, [X(HI), 152], [X(LO), 152]]), fill: "#8a8f98", "fill-opacity": .16 }), make("polyline", { points: path(pts), class: "ink" })); for (let i = 0; i < 80; i++) if (Math.abs(xs[i]) < 8) live.append(make("circle", { cx: X(xs[i]), cy: Y(V(xs[i])) - 5, r: 4, fill: C.walk, "fill-opacity": .6 }));
        const s = shares(xs, LO, HI, n), right = ok[0] ? truth(V, 1, LO, HI, n) : new Float64Array(n).fill(1 / n); if (ok[0]) compare(live, s, right, X, LO, HI, 305, 120); else { s.forEach((v, i) => live.append(make("rect", { x: X(LO + i / 3) + .5, y: 305 - Math.min(120, v * 900), width: 13.6, height: Math.min(120, v * 900), fill: C.walk, "fill-opacity": .6 }))); live.append(make("line", { x1: X(LO), x2: X(HI), y1: 305, y2: 305, class: "axis" }), make("text", { x: 370, y: 178, "text-anchor": "middle", style: `fill:${C.bad};font-weight:700` }, "no promised shape exists")); }
        const calmWalls = k === "steep" && !c && t && !(Math.abs(xs[0]) > 8) ? " <b>From this start it survives,</b> and looks healthy. Drag the start to 5." : ""; const lost = xs.filter(x => Math.abs(x) >= 8).length / N, off = misplaced(s, right); live.append(make("text", { x: X(LO), y: 324 }, `step ${t} of 2000`)); if (lost > .004) live.append(make("text", { x: X(HI), y: 324, "text-anchor": "end", style: `fill:${C.bad};font-weight:700` }, `${(100 * lost).toFixed(0)}% outside the picture`));
        hand.setAttribute("cx", X(model.get("start"))); hand.setAttribute("cy", Y(V(model.get("start"))) - 5);
        list.replaceChildren(...names.map((t, i) => { const e = document.createElement("span"), v = ok[i]; e.innerHTML = `<b style="color:${v === 1 ? C.truth : v ? C.shake : C.bad}">${v === 1 ? "✓" : v ? "~" : "✗"}</b> ${t}`; e.style.marginRight = "10px"; return e; }));
        say.innerHTML = `<b>${Z[k][0]}${t && ok[0] ? `: ${(100 * off).toFixed(0)}% misplaced after ${t} steps` : ""}.</b> ${why}${calmWalls}` + (c && t ? ` <b>Checked:</b> ${(100 * kept).toFixed(0)}% of moves kept. ${ { steep: kept < .02 ? "Bad jumps are now refused. From this start every jump is bad, so the marbles freeze: start lower, or use a smaller step." : "No explosion, because bad jumps are refused.", cliff: "Moves over a cliff are refused, so marbles that are inside stay inside and fill the flat part evenly. Start inside, too.", stairs: "The check looks at heights, not slopes, so it repairs this too. Without a useful slope, though, the walk is blind.", waves: "Checking can't help: there is still nothing to converge to.", flat: "Checking doesn't add walls." }[k] || "The small errors of the step disappear."}` : ""); };
      const draw = () => { press(); press2(); reset(); go(60); show(); }; const off = listen(model, ["land", "check", "start"], draw); return () => { halt(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    land = traitlets.Unicode("steep").tag(sync=True)
    check = traitlets.Bool(False).tag(sync=True)
    start = traitlets.Float(5.0).tag(sync=True)


@app.class_definition(hide_code=True)
class Step(anywidget.AnyWidget):
    """One jump in a bowl, and the crowd it leads to, for any step size."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"), N = 6000, LO = -6, HI = 6, n = 48, X = x => 370 + x * 58, Y = v => 150 - 8 * v;
      const [btn, press] = choice(model, "check", [[false, "Accept every move"], [true, "Check every move"]]); bar.append(...btn); const [kn, showK] = knobs(model, [["h", "Step size h", .05, 2.3, .05, v => v.toFixed(2)]]); box.append(bar, kn, svg, say); el.append(box);
      const live = make("g"), hand = make("circle", { r: 9, class: "handle", fill: C.walk, tabindex: 0, role: "slider", "aria-label": "Marble" }); svg.append(live, hand); const place = x => save(model, { x: clamp(x, -4, 4) }); follow(svg, hand, x => place((x - 370) / 58)); arrows(hand, dx => place(model.get("x") + dx * .1));
      const right = truth(x => x * x / 2, 1, LO, HI, n); let last = "", got = null;
      const run = () => { const h = model.get("h"), c = model.get("check"), r = rng(6), xs = new Float64Array(N), a = Math.sqrt(2 * h), steps = Math.min(500, Math.ceil(4 / Math.min(h, .5)) + 60); let ok = 0; for (let i = 0; i < N; i++) { let x = r.n(); for (let s = 0; s < steps; s++) { const y = (1 - h) * x + a * r.n(); if (c && Math.log(1 - r.u()) >= (x * x - y * y) / 2 + ((y - (1 - h) * x) ** 2 - (x - (1 - h) * y) ** 2) / 4 / h) continue; ok++; x = y; } xs[i] = x; } got = [shares(xs, LO, HI, n), ok / N / steps, xs.reduce((s, x) => s + x * x, 0) / N]; };
      const draw = () => { showK(); press(); const h = model.get("h"), c = model.get("check"), x = model.get("x"), key = h + "," + c; if (key !== last) { run(); last = key; } live.replaceChildren(); const m = (1 - h) * x, w = Math.sqrt(2 * h), pts = range(121, i => [X(LO + i / 10), Y((LO + i / 10) ** 2 / 2)]);
        live.append(make("polyline", { points: path(pts), class: "ink" }), make("line", { x1: X(x), x2: X(m), y1: 164, y2: 164, stroke: C.pull, "stroke-width": .1 })); arrow(live, X(x), 164, X(m), 164, C.pull, 3); live.append(make("text", { x: X(LO), y: 168, style: `fill:${C.pull}` }, "pull"));
        const f = range(101, i => { const z = -3 + i * .06; return [X(clamp(m + z * w, LO, HI)), 200 - 24 * Math.exp(-z * z / 2)]; }); live.append(make("polygon", { points: path(f), fill: C.shake, "fill-opacity": .35, stroke: C.shake }), make("text", { x: X(LO), y: 186, class: "halo", style: `fill:${C.shake}` }, "shake")); hand.setAttribute("cx", X(x)); hand.setAttribute("cy", Y(x * x / 2) - 8);
        compare(live, got[0], right, X, LO, HI, 310, 92); live.append(make("text", { x: X(HI), y: 224, "text-anchor": "end" }, "crowd after many steps")); const v = 1 / (1 - h / 2);
        say.innerHTML = c ? `<b>Checked: the right shape at every step size.</b> The price is refused moves: ${(100 * got[1]).toFixed(0)}% are kept. ${got[1] < .4 ? "So many refusals waste most of the work." : h < .3 ? "Almost all are kept, but such small steps move slowly." : "In large problems, about 57% kept is a good target."}`
          : h >= 2 ? `<b>Explosion.</b> The pull throws the marble ${h === 2 ? "exactly as far to" : "farther out on"} the other side, each time. Nothing settles.` : `<b>The crowd's spread (variance) should be ${v.toFixed(2)} times the true one;</b> this crowd has ${got[2].toFixed(2)}. ${h < .25 ? "Barely visible, but never zero." : h > 1 ? "The pull even overshoots the valley floor." : "The bars leak out of the green shape on both sides."}`; };
      return listen(model, ["h", "check", "x"], draw);
    } };
    """
    )
    _css = BASE_CSS
    h = traitlets.Float(0.8).tag(sync=True)
    check = traitlets.Bool(False).tag(sync=True)
    x = traitlets.Float(2.6).tag(sync=True)


@app.class_definition(hide_code=True)
class Pass(anywidget.AnyWidget):
    """Two valleys and a pass: raise it and wait, or send hot helpers."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"), N = 400, STEPS = 3000, TS = [1, 2, 4, 8];
      const [btn, press] = choice(model, "hot", [[false, "Marbles alone"], [true, "With hot helpers"]]); bar.append(...btn); const live = make("g"), hand = make("circle", { r: 10, class: "handle", fill: "#59606b", tabindex: 0, role: "slider", "aria-label": "Height of the pass" }); box.append(bar, svg, say); el.append(box); svg.append(live, hand);
      const X = x => 160 + x * 84, Y = v => 290 - v * 20, set = v => save(model, { d: clamp(Math.round(v * 2) / 2, 1, 12) }); follow(svg, hand, (_, y) => set((290 - y) / 20)); arrows(hand, (dx, dy) => set(model.get("d") + (dy || dx) * .5));
      const redo = () => { const D = model.get("d"), hot = model.get("hot"), V = x => D * (x * x - 1) ** 2 + .5 * x, S = x => 4 * D * x * (x * x - 1) + .5, h = .025 / D, r = rng(9);
        // Exact average waiting time from the right floor to the left one, and the exact share on the right.
        const g = 4000, lo = -1.05, hi = 3, d = (hi - lo) / g; let tail = 0, wait = 0; for (let i = g - 1; i >= 0; i--) { const x = lo + (i + .5) * d; tail += Math.exp(-V(x)) * d; if (x < 1 && x > -1) wait += Math.exp(V(x)) * tail * d; } let R = 0, Z = 0; for (let x = -3; x < 3; x += .002) { const w = Math.exp(-V(x)); Z += w; if (x > 0) R += w; } R /= Z;
        const m = hot ? 4 : 1, xs = range(m, () => new Float64Array(N).fill(1)), share = [], one = []; for (let t = 0; t <= STEPS; t++) { if (t % 30 === 0) { let c = 0; for (const x of xs[0]) c += x > 0; share.push(c / N); } if (t % 6 === 0) one.push(xs[0][1]); for (let k = 0; k < m; k++) { const a = Math.sqrt(2 * h * TS[k]), y = xs[k]; for (let i = 0; i < N; i++) y[i] -= h * clamp(S(y[i]), -4 / h, 4 / h) - a * r.n(); }
          if (hot && t % 10 === 0) for (let k = 0; k < 3; k++) for (let i = 0; i < N; i++) if (Math.log(1 - r.u()) < (V(xs[k][i]) - V(xs[k + 1][i])) * (1 / TS[k] - 1 / TS[k + 1])) { const q = xs[k][i]; xs[k][i] = xs[k + 1][i]; xs[k + 1][i] = q; } }
        live.replaceChildren(); const pts = range(141, i => { const x = -1.75 + i * .025; return [X(x), Y(V(x))]; }); live.append(make("polygon", { points: path([...pts, [X(1.75), 302], [X(-1.75), 302]]), fill: "#8a8f98", "fill-opacity": .16 }), make("polyline", { points: path(pts), class: "ink" })); if (hot) for (let i = 0; i < 50; i++) { const x = xs[2][i]; if (Math.abs(x) < 1.75) live.append(make("circle", { cx: X(x), cy: Math.max(6, Y(V(x))) - 4, r: 3.5, fill: C.shake, "fill-opacity": .8 })); } for (let i = 0; i < 70; i++) live.append(make("circle", { cx: X(xs[0][i]), cy: Math.max(6, Y(V(xs[0][i]))) - 4, r: 4, fill: C.walk, "fill-opacity": .65 }));
        hand.setAttribute("cx", X(0)); hand.setAttribute("cy", Y(D)); live.append(make("text", { x: X(0) + 16, y: Math.max(16, Y(D) - 6) }, "drag the pass"), make("text", { x: X(1), y: 320, "text-anchor": "middle" }, "all start here"));
        const U = t => 360 + t / STEPS * 365, W = s => 150 - s * 115; live.append(make("text", { x: 360, y: 16, class: "big" }, "Share still in the right valley")); [0, .5, 1].forEach(s => live.append(make("line", { x1: 360, x2: 725, y1: W(s), y2: W(s), class: "grid" }), make("text", { x: 354, y: W(s) + 4, "text-anchor": "end" }, s * 100 + "%"))); live.append(make("line", { x1: 360, x2: 725, y1: W(R), y2: W(R), stroke: C.truth, "stroke-width": 2.5, "stroke-dasharray": "7 4" }), make("polyline", { points: path(share.map((s, i) => [U(i * 30), W(s)])), fill: "none", stroke: C.walk, "stroke-width": 2.5 }));
        const Q = x => 245 - clamp(x, -1.8, 1.8) * 28; live.append(make("text", { x: 360, y: 184, class: "big" }, "Diary of one marble"), make("line", { x1: 360, x2: 725, y1: Q(0), y2: Q(0), class: "grid" }), make("text", { x: 354, y: Q(1) + 4, "text-anchor": "end" }, "right"), make("text", { x: 354, y: Q(-1) + 4, "text-anchor": "end" }, "left"), make("polyline", { points: path(one.map((x, i) => [U(i * 6), Q(x)])), fill: "none", stroke: C.walk, "stroke-width": 1.2 }), make("text", { x: 542, y: 318, "text-anchor": "middle" }, "3,000 steps"));
        const steps = wait / h, nice = steps < 1e4 ? (Math.round(steps / 10) * 10).toLocaleString("en") : steps < 1e6 ? (Math.round(steps / 1000) * 1000).toLocaleString("en") : (steps / 1e6).toPrecision(2) + " million", s = share.slice(-20).reduce((a, b) => a + b) / 20, fine = Math.abs(s - R) < .05;
        say.innerHTML = `<b>A marble alone needs about ${nice} steps on average to cross.</b> ` + (hot ? `${fine ? "Yet the shares are now right" : "The helpers speed it up"}: the orange helpers feel 2, 4 and 8 times more shaking, cross easily, and hand their places down. The price is 4 times the work.` : fine ? "That is quick enough: the crowd reaches the true share, the green line." : `After 3,000 steps ${(100 * s).toFixed(0)}% are still on the right; the truth is ${(100 * R).toFixed(0)}%. ${s > .97 ? "The diary looks perfectly calm. Nothing in it says that a valley is missing." : ""}`); };
      const heavy = calm(redo), off = listen(model, ["d", "hot"], () => { press(); heavy(); }); return () => { heavy.cancel(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    d = traitlets.Float(6.0).tag(sync=True)
    hot = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Narrow(anywidget.AnyWidget):
    """A long, narrow valley: plain Langevin against Langevin with speed."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 300" }), say = div("say"); const [kn, showK] = knobs(model, [["k", "How many times longer than wide", 2, 12, 1, v => v], ["n", "Steps", 10, 400, 10, v => v]]); box.append(kn, svg, say); el.append(box);
      const forget = q => q > 0 ? -1 / Math.log(q) : 0;
      const draw = () => { showK(); svg.replaceChildren(); const k = model.get("k"), K = k * k, n = model.get("n"), s2 = Math.SQRT1_2, r1 = rng(21), r2 = rng(22), h = 1 / K, dt = 1 / k, c = Math.exp(-2 * dt), a = [[2, 0]], b = [[2, 0]]; let u = 2, w = 0; for (let i = 0; i < n; i++) { u += -h * u + Math.sqrt(2 * h) * r1.n(); w += -h * K * w + Math.sqrt(2 * h) * r1.n(); a.push([u, w]); }
        let x = 2, y = 0, vx = 0, vy = 0; for (let i = 0; i < n; i++) { vx -= dt / 2 * x; vy -= dt / 2 * K * y; x += dt / 2 * vx; y += dt / 2 * vy; const q = Math.sqrt(1 - c * c); vx = c * vx + q * r2.n(); vy = c * vy + q * r2.n(); x += dt / 2 * vx; y += dt / 2 * vy; vx -= dt / 2 * x; vy -= dt / 2 * K * y; b.push([x, y]); }
        [["Plain", a, 185, forget(1 - h)], ["With speed (momentum)", b, 555, forget(Math.exp(-dt))]].forEach(([t, p, cx, f]) => { const at = ([u, w]) => [cx + 60 * s2 * (u + w), 155 - 60 * s2 * (u - w)]; [1, 2, 3].forEach(m => svg.append(make("polygon", { points: path(range(61, i => at([m * Math.cos(i * Math.PI / 30), m / k * Math.sin(i * Math.PI / 30)]))), fill: C.truth, "fill-opacity": .1, stroke: C.truth, "stroke-opacity": .5 })));
          svg.append(make("polyline", { points: path(p.map(at)), fill: "none", stroke: C.walk, "stroke-width": 1.4, "stroke-opacity": .8 })); const [ex, ey] = at(p[0]), [fx, fy] = at(p[n]); svg.append(make("circle", { cx: ex, cy: ey, r: 5, fill: "none", stroke: C.walk, "stroke-width": 2 }), make("circle", { cx: fx, cy: fy, r: 6, fill: C.walk }), make("text", { x: cx, y: 16, "text-anchor": "middle", class: "big" }, t), make("text", { x: cx, y: 292, "text-anchor": "middle" }, `forgets its place in about ${Math.max(1, Math.round(f))} step${Math.round(f) > 1 ? "s" : ""}`)); });
        say.innerHTML = `<b>The narrow side dictates the step, the long side needs the distance.</b> Plain Langevin takes about ${k} × ${k} = ${K} steps to forget. A marble with speed keeps rolling along the valley and needs about ${k}. ${n < K ? "With so few steps, the plain path covers only part of the green area." : ""}`; };
      return listen(model, ["k", "n"], draw);
    } };
    """
    )
    _css = BASE_CSS
    k = traitlets.Int(10).tag(sync=True)
    n = traitlets.Int(150).tag(sync=True)


@app.class_definition(hide_code=True)
class Bench(anywidget.AnyWidget):
    """One landscape with every difficulty, a fixed budget, and three choices."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), row = div("bar"), pic = div(""), say = div("say"), cv = document.createElement("canvas"), cards = div(""); cv.width = 440; cv.height = 300; cv.style.cssText = "max-width:100%;border-radius:8px;border:1px solid #8a8f9855"; row.style.alignItems = "flex-start"; row.style.gap = "22px"; cards.style.cssText = "display:grid;gap:12px;min-width:215px;flex:1";
      const [b1, p1] = choice(model, "check", [[false, "Accept every move"], [true, "Check every move"]]), [b2, p2] = choice(model, "hot", [[false, "Marbles alone"], [true, "With hot helpers"]]); bar.append(...b1, ...b2); const sizes = [.0005, .001, .002, .005, .01, .02, .03, .05, .1, .2];
      const [kn, showK] = knobs(model, [["size", "Step size h", 0, 9, 1, v => sizes[v]]]); pic.append(cv); row.append(pic, cards); box.append(bar, kn, row, say); el.append(box);
      // A round valley (65%) and a narrow, tilted one (35%).
      const A = [-1.75, .55], sa = .5, B = [1.75, -.45], L = .8, W = .13, ct = Math.cos(.5), st = Math.sin(.5), wa = .65 / sa / sa, wb = .35 / L / W;
      const at = (x, y, out) => { const ax = x - A[0], ay = y - A[1], bx = x - B[0], by = y - B[1], u = ct * bx + st * by, v = -st * bx + ct * by, ea = Math.log(wa) - (ax * ax + ay * ay) / 2 / sa / sa, eb = Math.log(wb) - u * u / 2 / L / L - v * v / 2 / W / W, m = Math.max(ea, eb), p = Math.exp(ea - m), q = Math.exp(eb - m), s = p + q, fa = p / s, fb = q / s, gu = u / L / L, gv = v / W / W; out[0] = -m - Math.log(s); out[1] = fa * ax / sa / sa + fb * (ct * gu - st * gv); out[2] = fa * ay / sa / sa + fb * (st * gu + ct * gv); out[3] = fb; out[4] = v; };
      const X = x => 220 + x * 62, Y = y => 150 - y * 62, map = document.createElement("canvas"); map.width = 440; map.height = 300; { const g = map.getContext("2d"), im = g.createImageData(440, 300), o = [0, 0, 0, 0, 0]; for (let j = 0; j < 300; j++) for (let i = 0; i < 440; i++) { at((i - 220) / 62, (150 - j) / 62, o); const k = 4 * (j * 440 + i), d = Math.exp(-(o[0] + 2.8) / 2.5); im.data.set([21, 168, 138, clamp(150 * d, 0, 190)], k); } g.putImageData(im, 0, 0); }
      const redo = () => { const h = sizes[model.get("size")], hot = model.get("hot"), chk = model.get("check"), TS = hot ? [1, 2, 4, 8] : [1], m = TS.length, STEPS = 2400 / m, N = 300, r = rng(31), P = TS.map(() => range(N, () => { const z = r.n() * sa * .8, w = r.n() * sa * .8, o = [A[0] + z, A[1] + w, [0, 0, 0, 0, 0]]; at(o[0], o[1], o[2]); return o; })); let share = 0, sv = 0, sn = 0, cnt = 0, kept = 0, tried = 0;
        for (let t = 0; t < STEPS; t++) { for (let k = 0; k < m; k++) { const T = TS[k], a = Math.sqrt(2 * h * T); for (const q of P[k]) { const [x, y, o] = q, mx = x - h * o[1], my = y - h * o[2], nx = clamp(mx + a * r.n(), -1e6, 1e6), ny = clamp(my + a * r.n(), -1e6, 1e6), w = [0, 0, 0, 0, 0]; at(nx, ny, w); if (chk) { tried++; const back = (x - nx + h * w[1]) ** 2 + (y - ny + h * w[2]) ** 2, there = (nx - mx) ** 2 + (ny - my) ** 2; if (!(Math.log(1 - r.u()) < (o[0] - w[0]) / T + (there - back) / 4 / h / T)) continue; kept++; } q[0] = nx; q[1] = ny; q[2] = w; } }
          if (hot && t % 5 === 0) for (let k = 0; k < m - 1; k++) for (let i = 0; i < N; i++) if (Math.log(1 - r.u()) < (P[k][i][2][0] - P[k + 1][i][2][0]) * (1 / TS[k] - 1 / TS[k + 1])) { const q = P[k][i]; P[k][i] = P[k + 1][i]; P[k + 1][i] = q; }
          if (t >= STEPS / 2 && t % 10 === 0) for (const q of P[0]) { cnt++; share += q[2][3]; if (q[2][3] > .5 && Math.abs(q[2][4]) < 50) { sn++; sv += q[2][4] ** 2; } } }
        const S = share / cnt, wide = sn > 50 ? Math.sqrt(sv / sn) / W : null, lost = P[0].filter(q => !(Math.abs(q[0]) < 3.6 && Math.abs(q[1]) < 2.5)).length / N, g = cv.getContext("2d"); g.clearRect(0, 0, 440, 300); g.drawImage(map, 0, 0); g.fillStyle = C.walk; g.globalAlpha = .7; for (const q of P[0]) { g.beginPath(); g.arc(X(q[0]), Y(q[1]), 2.6, 0, 7); g.fill(); } g.globalAlpha = 1;
        const okS = Math.abs(S - .35) < .05, okW = wide !== null && Math.abs(wide - 1) < .06, card = (t, v, w, ok) => `<div><b>${t}</b><br><span style="font-size:22px;font-weight:700;color:${ok ? C.truth : C.bad}">${ok ? "✓" : "✗"} ${v}</span><br>${w}</div>`;
        cards.innerHTML = card("Share in the narrow valley", (100 * S).toFixed(0) + "%", "truth: 35%, ± 5 allowed", okS) + card("Width of the narrow valley", wide === null ? "nobody there" : wide.toFixed(2) + " ×", "truth: 1.00 ×, ± 0.06 allowed", okW) + (chk ? `<div><b>Moves kept</b><br>${(100 * kept / tried).toFixed(0)}%</div>` : "");
        say.innerHTML = okS && okW ? `<b>Solved.</b> Shares and width are both right with 2,400 slopes per marble${hot ? ", helpers included" : ""}. ${chk ? "The check removed the width error; the helpers found the second valley." : "The small step kept the width right, and the helpers found the second valley."}` : lost > .2 ? "<b>The step is too large for the narrow valley:</b> marbles are thrown out." : `<b>Get both cards green.</b> All marbles start in the round valley, and each may ask for 2,400 slopes. ${!okS ? (S < .3 ? "Too few have found the narrow valley." : "The shares are off.") : "The shares are right, but the narrow valley has the wrong width."}`; };
      const heavy = calm(redo, 120), off = listen(model, ["size", "check", "hot"], () => { showK(); p1(); p2(); heavy(); }); return () => { heavy.cancel(); off(); };
    } };
    """
    )
    _css = BASE_CSS
    size = traitlets.Int(4).tag(sync=True)
    check = traitlets.Bool(False).tag(sync=True)
    hot = traitlets.Bool(False).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Langevin dynamics: finding what is likely by shaking

    Put marbles in a landscape, let them roll downhill, and keep shaking. Where they spend their time answers questions about molecules, data and pictures, **if the landscape is kind enough**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Pull downhill,<br/>then shake"] -->|"why that<br/>shape?"| B["2. Two flows<br/>cancel"]
        B -->|"any landscape<br/>will do"| C["3. Molecules, data,<br/>pictures"]
        C -->|"any?<br/>not quite"| D["4. Conditions and<br/>step size"]
        D -->|"allowed,<br/>but slow"| E["5. Passes and<br/>narrow valleys"]
        E -->|"choose the<br/>right repair"| F["Workbench"]
    """)
    return


@app.cell(hide_code=True)
def _():
    shakes = mo.ui.slider(1, 100, 1, value=25, label="number of shakes n", show_value=True)
    return (shakes,)


@app.cell(hide_code=True)
def _(shakes):
    _rng = np.random.default_rng(2)
    _walks = np.vstack([np.zeros(40), _rng.normal(size=(100, 40)).cumsum(axis=0)])[
        : shakes.value + 1
    ]
    _n = np.arange(len(_walks))
    _table = pd.DataFrame(_walks).assign(n=_n).melt("n", var_name="walker", value_name="place")
    _edge = pd.DataFrame({"n": _n, "high": 2 * np.sqrt(_n), "low": -2 * np.sqrt(_n)})
    _x = alt.X("n:Q", title="shakes so far", scale=alt.Scale(domain=[0, 100]))
    _y = alt.Y("place:Q", title="place", scale=alt.Scale(domain=[-32, 32]))
    _green = {"color": "#15a88a", "strokeWidth": 2.5}
    _chart = (
        alt.Chart(_table)
        .mark_line(color="#a44bb3", opacity=0.35, strokeWidth=1)
        .encode(x=_x, y=_y, detail="walker:N")
        + alt.Chart(_edge).mark_line(**_green).encode(x=_x, y=alt.Y("high:Q", title="place"))
        + alt.Chart(_edge).mark_line(**_green).encode(x=_x, y=alt.Y("low:Q", title="place"))
    ).properties(width=480, height=190)
    mo.accordion(
        {
            "Optional refresher: slopes": mo.md(r"""
            The **slope** $V'(x)$ says how fast the height $V$ grows when $x$ grows a little. For $V = x^2/2$ it is $V' = x$: steeper farther out, and $0$ at the bottom.

            With several numbers $x = (x_1, x_2, \dots)$ there is one slope for each. Together they form an arrow that points straight uphill, the **gradient** $\nabla V$. Everything below works the same way with arrows.
            """),
            "Optional refresher: bell curves, and why shakes grow like √n": mo.vstack(
                [
                    mo.md(r"""
            $z$ is a random number from the **bell curve** with average 0 and spread (standard deviation) 1. The **variance** is the spread squared. For independent random numbers variances add, so $n$ shakes have variance $n$ and spread only $\sqrt n$. Doubling a shake doubles its spread and makes its variance 4 times larger.
            """),
                    shakes,
                    _chart,
                    mo.md(
                        "Purple: 40 walkers that are only shaken. Green: twice √n, which holds about 95% of them."
                    ),
                ]
            ),
            "Optional refresher: density and area": mo.md(r"""
            A **density** $p(x)$ is a curve whose *area* gives probabilities: the area over an interval is the chance to land there. The whole area must be 1. Any positive curve with a finite area $Z$ becomes a density when divided by $Z$.
            """),
            "Optional refresher: e to the power of x, and logarithms": mo.md(r"""
            $e^x$ turns sums into products: $e^{a+b} = e^a e^b$. Its slope is itself, and the slope of $e^{f(x)}$ is $f'(x)\,e^{f(x)}$. The **logarithm** undoes it: $\log e^x = x$. So $e^{-V}$ is large in valleys and tiny on mountains: every extra unit of height makes it 2.7 times smaller.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Pull downhill, then shake

    Drag the grey handles to shape the landscape, then let time run. Switch off the pull or the shaking to see what each one does.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Shake())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    That is **Langevin dynamics**. One step, for a marble at place $x$ in a landscape of height $V$:

    $$x_{\text{new}} = x \; \underbrace{-\, h\, V'(x)}_{\text{pull downhill}} \; + \; \underbrace{\sqrt{2 h T}\; z}_{\text{shake}}$$

    The step size $h$ says how much time passes, the temperature $T$ how strong the shaking is, and $z$ is a fresh bell-curve number. The promise: after long enough, and with small steps, the crowd has the shape

    $$p(x) = \frac{1}{Z}\, e^{-V(x)/T}$$

    [Paul Langevin](https://www2.math.uconn.edu/~gordina/Langevin1908.pdf) wrote such an equation in 1908, for a grain in water that is pushed around by molecules.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Why exactly that shape? Two flows cancel

    Follow the crowd instead of single marbles. It moves for two reasons: marbles roll down, and shaking carries more marbles out of crowded places than into them.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Flows())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Paint what you like: only one crowd stops changing. Here is why. A **flow** is the number of marbles that pass a place, to the right, per unit of time.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\text{downhill flow} = -V'\,p",
                "Speed times density. A positive slope sends marbles left.",
            ),
            (
                r"\tfrac{s}{2}\,p\left(x - \tfrac{s}{2}\right) - \tfrac{s}{2}\,p\left(x + \tfrac{s}{2}\right)",
                "Shakes of length s: half of the marbles within s of x cross it, from either side.",
            ),
            (
                r"\approx -\tfrac{s^2}{2}\,p'(x) = -h\,T\,p'(x)",
                "Exact as s → 0. Our shakes have average squared length s² = 2hT.",
            ),
            (r"\text{spreading flow} = -T\,p'", "Divide by the time h."),
            (r"-V'\,p - T\,p' = 0", "Balance: both flows cancel at every place."),
            (
                r"\frac{p'}{p} = -\frac{V'}{T}",
                "Divide by p and by T. The left side is the slope of log p.",
            ),
            (
                r"\log p = -\frac{V}{T} + c",
                "Two functions with the same slope differ by a constant.",
            ),
            (
                r"p = \frac{1}{Z}\,e^{-V/T}",
                "The promised shape. Z makes the area 1. No other balanced crowd exists.",
            ),
        ],
        height=190,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    This shows that the shape *stays* once it is there. That crowds also *reach* it needs the conditions of section 4.

    **The constant $Z$ never appears in the step.** That is why the method is so useful: with many numbers in $x$, the total area $Z$ is hopeless to compute, but slopes are easy.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Same marble, new landscape

    To use Langevin dynamics, write your question as a landscape: **likely answers lie low**. If you know the density $p$ up to a constant, take $V = -\log p$ and $T = 1$.

    ### Molecules: which shape does butane have?

    Here $x$ is the twist angle, and $V$ is a real energy from a [force field](https://towhee.sourceforge.net/forcefields/trappeua.html) used in chemistry. The shaking is heat.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Butane())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    This keeps only one angle and ignores the rest of the molecule. Programs such as [OpenMM](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.LangevinMiddleIntegrator.html) run the version with speeds (section 5) on whole proteins in water.

    ### Data: which lines are believable?

    Now a marble's place is a whole line: its height and its slope. A line lies low if it passes close to the points (this is **Bayesian statistics**: $p$ is what to believe after seeing the data).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Fits())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The second button is **stochastic gradient Langevin dynamics** ([Welling and Teh, 2011](https://www.stats.ox.ac.uk/~teh/research/compstats/WelTeh2011a.pdf)). With millions of data points, a slope from a small random batch is the only affordable one.

    ### More landscapes

    | Field | What $x$ is | What "low" means |
    | :--- | :--- | :--- |
    | Chemistry, drug design | positions of all atoms | low energy |
    | Bayesian statistics | unknown numbers of a model | fits the data and prior knowledge |
    | [Bayesian neural networks](https://arxiv.org/abs/2002.02405) | all weights | low training loss |
    | [Picture generation](https://arxiv.org/abs/1907.05600) | all pixels | looks like a real picture; a network has learned the slopes |
    | [Energy-based models](https://arxiv.org/abs/2101.03288) | a data point | the network gives it a low energy |
    | Optimization | the thing to improve | low cost; cool slowly to end in a deep valley |

    Papers use several dialects for the same rule. In machine learning $T = 1$, and $-V'$ is called the **score**, the slope of $\log p$. Some write $\varepsilon = 2h$, which gives $x + \tfrac{\varepsilon}{2}\,\text{score} + \sqrt{\varepsilon}\,z$. The [diffusion lesson](../generative-models/diffusion_ddpm_ddim.html) builds an image generator from it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. What must be true for it to work

    Butane and the lines were kind landscapes. Try the others, and drag the grey handle to start somewhere else ($T = 1$, $h = 0.1$).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Zoo())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **The checklist, more exactly.** A "~" costs accuracy or time; a "✗" breaks the promise.

    | Condition | In symbols | If it fails |
    | :--- | :--- | :--- |
    | Finite area | $\int e^{-V/T} < \infty$ | there is nothing to converge to |
    | Honest slope | $V$ has no jumps, and $x$ is made of continuous numbers | the crowd ignores cliffs and stairs |
    | Gentle bends | slopes change by at most $L$ per unit of $x$; then use $h$ well below $2/L$ | steps overshoot and may explode |
    | Rising walls | far out, $V$ grows at least like a straight line | the start is forgotten very slowly |
    | You can get slopes | from a formula, automatic differentiation or a trained network | no pull |

    In one dimension, [Roberts and Tweedie (1996)](https://doi.org/10.2307/3318418) showed for walls like $|x|^\beta$ that the start is forgotten exponentially fast only if $\beta \ge 1$. The best-known guarantees assume a single bowl-shaped valley ([Dalalyan, 2016](https://arxiv.org/abs/1412.7392)). [Vempala and Wibisono (2019)](https://arxiv.org/abs/1903.08568) also allow others, but their bound worsens as passes get higher.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### The step is never free

    Take the simplest bowl, $V = x^2/2$ with $T = 1$. Drag the marble to see one step, and move the step size.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Step())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"V = \tfrac{k}{2}x^2: \quad x_{\text{new}} = (1 - hk)\,x + \sqrt{2hT}\,z",
                "A bowl with steepness k. Its slope is kx.",
            ),
            (
                r"v_{\text{new}} = (1 - hk)^2\,v + 2hT",
                "Variances add, and a factor a multiplies the variance by a².",
            ),
            (r"v = (1 - hk)^2\,v + 2hT", "Settled: the variance v no longer changes."),
            (r"v\,(2hk - h^2k^2) = 2hT", "Because 1 − (1 − hk)² = 2hk − h²k²."),
            (
                r"v = \frac{T}{k} \cdot \frac{1}{1 - hk/2}",
                "The true variance is T/k. The crowd is always too wide.",
            ),
            (
                r"|1 - hk| < 1 \iff 0 < h < \frac{2}{k}",
                "Otherwise the factor doesn't shrink anything, and the crowd never settles.",
            ),
        ],
        height=180,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    So there are two ways to be right. Make $h$ small and pay with many steps, or **check every move**: keep it with a certain probability, else stay (*Metropolis-adjusted Langevin*, MALA).
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"q(x \to y)", "The density of proposing y from x: a bell curve around x − hV′(x)."),
            (
                r"\text{keep with } \min\left(1,\; \frac{p(y)\,q(y \to x)}{p(x)\,q(x \to y)}\right)",
                "The rule. Z cancels in p(y)/p(x), so heights are enough.",
            ),
            (
                r"\begin{aligned} & \text{traffic } x \to y \\ & = \min\big(p(x)\,q(x \to y),\; p(y)\,q(y \to x)\big) \end{aligned}",
                "Marbles of a crowd p that go from x to y: p(x) times q(x → y) times the rule.",
            ),
            (
                r"\text{traffic } x \to y \;=\; \text{traffic } y \to x",
                "Swap x and y: the right side stays the same.",
            ),
            (r"p \text{ stays } p", "Every pair of places is balanced, for any step size h."),
        ],
        height=190,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Checking needs heights, not only slopes. A diffusion model usually has only slopes, and a batch of data gives neither exactly. In many dimensions, keeping [about 57%](https://arxiv.org/abs/1103.0542) of the moves is a good target.

    **Your turn.** This step has a mistake that small tests with $h = 1$ and $T = 2$ would never show. Repair it, then click outside the box.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def step(x, slope, h, T, z):
            # slope is a function, z a random number from the bell curve
            return x - h * slope(x) + h * T * z
        """).strip(),
        language="python",
        min_height=90,
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _bowl = lambda x: x
    _tests = [
        ("no shake (z = 0): x moves from 2 to 1.8", (2.0, _bowl, 0.1, 1.0, 0.0), 1.8),
        (
            "h = 1, T = 2, z = 1, flat ground: moves by 2",
            (0.0, lambda x: 0 * x, 1.0, 2.0, 1.0),
            2.0,
        ),
        (
            "h = 0.01, T = 2, z = 1, flat ground: moves by 0.2",
            (0.0, lambda x: 0 * x, 0.01, 2.0, 1.0),
            0.2,
        ),
    ]
    try:
        _out = run_reader_code(editor.value, "step", [_t[1] for _t in _tests])
        _lines, _good = [], True
        for (_name, _, _want), _got in zip(_tests, _out):
            _ok = bool(abs(float(_got) - _want) < 1e-9)
            _good &= _ok
            _lines.append(f"- {'✓' if _ok else '✗'} {_name}. You: {float(_got):.3f}")
        _rng = np.random.default_rng(5)
        _zs = [_rng.normal(size=4000) for _ in range(150)]
        _x = np.zeros(4000)
        for _z in _zs:
            _x = np.asarray(run_reader_code(editor.value, "step", [(_x, _bowl, 0.05, 1.0, _z)])[0])
        _v = float(_x.var())
        _ok = 0.9 < _v < 1.15
        _good &= _ok
        _lines.append(
            f"- {'✓' if _ok else '✗'} 4,000 marbles in the bowl, h = 0.05: variance {_v:.2f}, should be about 1.03"
        )
        _text = ("**Right: that line is the whole method.**\n\n" if _good else "") + "\n".join(
            _lines
        )
        _kind = "success" if _good else "warn"
    except Exception as _error:  # noqa: BLE001
        _text, _kind = f"`{type(_error).__name__}: {_error}`", "danger"
    mo.callout(mo.md(_text), kind=_kind)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Hint": mo.md(
                "Variances add, spreads don't. After $1/h$ steps, how far has the shaking spread?"
            ),
            "Solution": mo.md(
                "`return x - h * slope(x) + np.sqrt(2 * h * T) * z`. The pull grows like $h$, the shake like $\\sqrt h$. With $h \\cdot T$ the shaking fades as steps shrink, and the marbles just roll to the bottom."
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Allowed, but slow

    Even when every condition holds, the promise says "after long enough". How long is that? Drag the pass between two valleys.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Pass())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Doubling the pass does not double the wait: every extra unit of height multiplies it by almost 3. To see why, remove each marble when it reaches the other floor, and add a new one at the start. The crowd becomes steady, with one flow $J$ across the pass.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"J = -V'\,p - T\,p'",
                "The two flows of section 2. In a steady crowd, J is the same everywhere on the pass.",
            ),
            (
                r"p = g\,e^{-V/T} \;\Rightarrow\; J = -T\,e^{-V/T}\,g'",
                "Write the crowd as a multiple g of the balanced shape. The V′ parts cancel.",
            ),
            (
                r"J \int_{\text{pass}} e^{V/T} = T\,g_{\text{start}}",
                "Multiply by e^(V/T) and add up from floor to floor. At the end, g = 0.",
            ),
            (
                r"\text{crowd} \approx g_{\text{start}} \int_{\text{valley}} e^{-V/T}",
                "Nearly all marbles sit in the starting valley, where g hardly changes.",
            ),
            (
                r"\frac{\text{crowd}}{J} \approx \frac{1}{T} \int_{\text{valley}} e^{-V/T} \int_{\text{pass}} e^{V/T}",
                "This is the average wait: the crowd divided by the number leaving per unit of time.",
            ),
            (
                r"\text{wait} \;\sim\; e^{(V_{\text{pass}} - V_{\text{floor}})/T}",
                "The deepest and the highest point dominate the two integrals. This is Kramers' law.",
            ),
        ],
        height=200,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The last two steps are approximations that improve as the pass gets higher ([Berglund](https://arxiv.org/abs/1106.5799) has the exact law and its limits). A pass 20 units high multiplies the wait by about 500 million, and **no error message appears**.

    **Hot helpers** (*replica exchange*) are copies at higher temperatures. Neighbours $i$ and $j$ swap places with probability $\min\!\big(1,\, e^{(V_i - V_j)(1/T_i - 1/T_j)}\big)$, which keeps every temperature's shape exact.

    ### Long, narrow valleys

    No pass here, yet plain Langevin crawls. The narrow direction only allows small steps.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Narrow())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Giving the marble a speed is called **underdamped** Langevin dynamics, and it is what Langevin himself described. For one bowl-shaped valley in $d$ dimensions, [Cheng et al.](https://arxiv.org/abs/1707.03663) prove an error $\varepsilon$ after about $\sqrt d/\varepsilon$ steps, against the $d/\varepsilon^2$ known for the plain version.

    ### Problems and repairs

    | What you see | Why | What helps |
    | :--- | :--- | :--- |
    | Numbers explode | step too large for the steepest bend | smaller $h$, checking, or [taming](https://arxiv.org/abs/1710.05559) the slope |
    | Crowd too wide | finite step | smaller $h$, or checking |
    | Different starts, different answers | a high pass | hot helpers, several starts, learned smoother landscapes |
    | Neighbouring samples almost equal | small steps in a narrow valley | rescale $x$, or add speed |
    | Too wide, with slopes from small batches | noise of the batch acts as extra heat | smaller $h$, larger or [better designed](https://arxiv.org/abs/1811.10072) batches |
    | Nonsense far from the data | a learned slope was never trained there | train with several noise levels, as in diffusion models |

    **Correct sampling can still disappoint.** For Bayesian neural networks, [Wenzel et al.](https://arxiv.org/abs/2002.02405) got better predictions at temperatures below 1 than at the "right" one. The sampler can do its job and the landscape still describe the problem badly.

    **What's new.** Can slopes alone give very precise answers? In 2026, [Chen et al.](https://arxiv.org/abs/2602.01338) showed that for bowl-shaped (log-concave) landscapes the work needs to grow only slowly with the wanted precision, by a cleverly randomized version of checking. [Leimkuhler et al.](https://arxiv.org/abs/2504.18911) adapt the step to the slope, inspired by the Adam optimizer.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Putting it together: the workbench

    A round valley, a narrow one, and a pass between them. **Challenge:** choose a step size and repairs so that both cards turn green.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Bench())
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Hint": mo.md(
                "First get marbles across: which repair was made for passes? Then look at the width of the narrow valley, and remember what a large step does."
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Take it with you

    `langevin.py` needs only NumPy and works for any number of dimensions. **Never trust one run:** start walkers far apart and compare them with `disagreement`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Use it": mo.md("""
    ```python
    import numpy as np
    from langevin import disagreement, hot_helpers, langevin

    # Two valleys at -1 and 1. One row per walker, one column per number.
    V = lambda x: 6 * (x[:, 0] ** 2 - 1) ** 2 + 0.5 * x[:, 0]
    dV = lambda x: 24 * x * (x**2 - 1) + 0.5

    start = np.where(np.arange(20)[:, None] % 2, 1.0, -1.0)  # half left, half right

    alone = langevin(dV, start, h=0.004, steps=3000)
    print(disagreement(alone))  # [2.96]: the walkers never met, don't trust it

    helped = hot_helpers(V, dV, start, h=0.004, steps=6000)[1000:]  # drop the beginning
    print(disagreement(helped))  # [1.01]: good
    print((helped > 0).mean())  # 0.29, the exact share on the right is 0.28
    ```
                    """),
                    "Plain": mo.md(f"```python\n{part('def langevin', 'def checked')}\n```"),
                    "Checked": mo.md(f"```python\n{part('def checked', 'def with_momentum')}\n```"),
                    "With speed": mo.md(
                        f"```python\n{part('def with_momentum', 'def hot_helpers')}\n```"
                    ),
                    "Hot helpers": mo.md(
                        f"```python\n{part('def hot_helpers', 'def disagreement')}\n```"
                    ),
                    "Do walkers agree?": mo.md(f"```python\n{part('def disagreement', None)}\n```"),
                }
            ),
            mo.download(LANGEVIN.encode(), filename="langevin.py", label="Download langevin.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Check yourself

    Drag each cause to what you would see.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What went wrong?",
            left=[
                "All marbles end on valley floors",
                "The crowd is a little too wide everywhere",
                "The numbers explode",
                "Walkers from different starts never agree",
                "The crowd walks over a cliff",
                "The crowd spreads forever",
            ],
            right=[
                "A high pass between valleys",
                "The shaking was forgotten",
                "The area under the curve is infinite",
                "Step size above 2 / steepest bend",
                "The slope is 0 where the height jumps",
                "A finite step without checking",
            ],
            correct_matches={0: 1, 1: 5, 2: 3, 3: 0, 4: 4, 5: 2},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** learning slopes from data (see the [diffusion lesson](../generative-models/diffusion_ddpm_ddim.html)), proofs of convergence speed in many dimensions, and Hamiltonian Monte Carlo, a close relative that shakes less often. A good next read is [Yang Song's introduction](https://yang-song.net/blog/2021/score/) to generation with learned slopes.
    """)
    return


if __name__ == "__main__":
    app.run()
