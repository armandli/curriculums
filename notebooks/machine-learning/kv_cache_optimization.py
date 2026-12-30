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
# title = "The KV cache, and how open models shrink it"
# summary = "Shrink a language model's memory of the text with DeepSeek's tricks: latents, windows, layer sharing, 4-bit numbers and shared prefixes, and see what each one costs."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="The KV cache, and how open models shrink it")

with app.setup:
    import sys
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: gold = kept in memory, blue = asking, purple = reused or rounded,
    # green = right, red = wrong or redone, grey = gone.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { note: "#c79200", ask: "#2f7fe0", reuse: "#a44bb3", few: "#a44bb3", none: "#8a8f98", good: "#15a88a", bad: "#e0442e" };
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
    const bytes = v => { const [d, u] = v >= 1e12 ? [1e12, "TB"] : v >= 1e9 ? [1e9, "GB"] : v >= 1e6 ? [1e6, "MB"] : v >= 1e4 ? [1e3, "KB"] : [1, "bytes"], x = v / d; return (d === 1 || x >= 100 ? Math.round(x).toLocaleString("en") : x.toFixed(x >= 10 ? 0 : 1)) + " " + u; };
    const tokens = n => n >= 2 ** 20 ? "1 million" : (2 ** Math.round(Math.log2(n / 1024))) + ",000";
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

    DESK = r"""
    const WEIGHTS = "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";
    // A small trained layer: 24 guests, notes of 8 + 8 numbers, 8 asking heads.
    const GUESTS = "mia leo ana tom eva max zoe ben ida sam liv jon amy kai una rob joy lee fay dan ivy gus pam ned".split(" "), ASKED = [1, 0, 9, 0, 2, 7, 0, 0, 1, 0, 12, 0, 0, 3, 0, 5, 0, 0, 1, 0, 0, 0, 0, 0];
    const [NAME, FACT, ASK, OUT, BIAS] = (() => { const v = Float64Array.from(new Int16Array(Uint8Array.from(atob(WEIGHTS), c => c.charCodeAt(0)).buffer), x => x / 1500); let at = 0; return [24 * 16, 32 * 16, 24 * 64, 32 * 64, 32].map(n => v.slice(at, at += n)); })();
    const invent = seed => { const r = rng(seed); return GUESTS.map(() => [0, 1, 2, 3].map(() => Math.floor(8 * r.u()))); };
    const write = facts => facts.map((f, i) => Float64Array.from({ length: 16 }, (_, j) => NAME[i * 16 + j] + f.reduce((s, v, p) => s + FACT[(8 * p + v) * 16 + j], 0)));
    const rounded = (c, bits, scale) => { if (bits >= 16) return c; const L = 2 ** (bits - 1) - 1, big = v => Math.max(...v.map(Math.abs)) / L, col = Array.from({ length: 16 }, (_, j) => big(c.map(r => r[j]))); return c.map(r => { const s = big([...r]); return r.map((v, j) => { const t = scale === "column" ? col[j] : s; return Math.round(v / t) * t; }); }); };
    const shares = (c, kept, guest, head) => { const z = kept.map(i => { let s = 0; for (let d = 0; d < 8; d++) s += ASK[guest * 64 + head * 8 + d] * c[i][d]; return s / Math.sqrt(8); }), top = Math.max(...z), e = z.map(v => Math.exp(v - top)), sum = e.reduce((a, b) => a + b, 0); return e.map(v => v / sum); };
    const answers = (c, kept) => GUESTS.map((_, g) => { const y = new Float64Array(64); for (let h = 0; h < 8; h++) shares(c, kept, g, h).forEach((a, t) => { for (let d = 0; d < 8; d++) y[h * 8 + d] += a * c[kept[t]][8 + d]; });
      return [0, 1, 2, 3].map(p => { let best = -1e9, at = 0; for (let v = 0; v < 8; v++) { const o = 8 * p + v; let s = BIAS[o]; for (let d = 0; d < 64; d++) s += OUT[o * 64 + d] * y[d]; if (s > best) { best = s; at = v; } } return at; }); });
    // How much attention each note received from the questions asked so far.
    const attention = (c, asked) => { const got = GUESTS.map(() => 0), all = GUESTS.map((_, i) => i); asked.forEach((n, g) => { if (n) for (let h = 0; h < 8; h++) shares(c, all, g, h).forEach((a, i) => { got[i] += n * a; }); }); return got; };
    """

    MODELS = r"""
    // Name, year, tricks, and [layers, numbers per token, window (0: none)] from each published config.json.
    const OPEN = [
      ["LLaMA 65B", "2023", "every head keeps its own", [[80, 16384, 0]]],
      ["DeepSeek LLM 67B", "2023", "8 shared heads", [[95, 2048, 0]]],
      ["Llama 3.3 70B", "2024", "8 shared heads", [[80, 2048, 0]]],
      ["Qwen3 32B", "2025", "8 shared heads", [[64, 2048, 0]]],
      ["Falcon 7B", "2023", "1 shared head", [[32, 128, 0]]],
      ["Mistral 7B v0.1", "2023", "8 shared heads, window of 4,096", [[32, 2048, 4096]]],
      ["Gemma 3 27B", "2025", "window of 1,024 in 5 of 6 layers", [[10, 4096, 0], [52, 4096, 1024]]],
      ["gpt-oss-120b", "2025", "window of 128 in every other layer", [[18, 1024, 0], [18, 1024, 128]]],
      ["Gemma 4 E2B", "2026", "1 shared head, windows, 20 layers reuse", [[3, 1024, 0], [12, 512, 512]]],
      ["DeepSeek-V3", "2024", "latent of 512 + 64", [[61, 576, 0]]],
      ["Kimi K3", "2026", "latent, in 24 of 93 layers", [[24, 576, 0]]],
      ["Qwen3.5 397B", "2026", "2 shared heads, in 15 of 60 layers", [[15, 1024, 0]]],
      ["DeepSeek-V4.1-Flash", "2026", "latent, merging, layer sharing, 4 bits", []],
    ];
    """

    KV = r'''
    """Key-value caches: how big they are, and two layers that make them smaller.

    python kv_cache.py trains small layers that must answer questions from their cache,
    and compares MQA with MLA at the same cache size. About a minute on a CPU.
    """

    import torch
    import torch.nn.functional as F
    from torch import nn


    def cache_bytes(tokens, layers, numbers, bytes_each=2, window=None, windowed_layers=0):
        """Bytes for one conversation. `numbers` is what one layer keeps per token."""
        full = (layers - windowed_layers) * tokens
        short = windowed_layers * min(tokens, window or 0)
        return (full + short) * numbers * bytes_each


    class SharedHeads(nn.Module):
        """GQA: `groups` key-value heads serve all query heads. groups=1 is MQA."""

        def __init__(self, width, heads, head_size, groups):
            super().__init__()
            self.heads, self.groups, self.head_size = heads, groups, head_size
            self.query = nn.Linear(width, heads * head_size, bias=False)
            self.key_value = nn.Linear(width, 2 * groups * head_size, bias=False)

        def note(self, x):
            return self.key_value(x)  # goes into the cache

        def forward(self, x, cache):
            batch, length, _ = cache.shape
            q = self.query(x).view(batch, -1, self.heads, self.head_size)
            k, v = cache.view(batch, length, 2, self.groups, self.head_size).unbind(2)
            k, v = (t.repeat_interleave(self.heads // self.groups, 2) for t in (k, v))
            share = (torch.einsum("bqhd,bthd->bqht", q, k) / self.head_size**0.5).softmax(-1)
            return torch.einsum("bqht,bthd->bqhd", share, v).flatten(2)


    class Latent(nn.Module):
        """MLA: one short latent per token holds the keys and values of every head."""

        def __init__(self, width, heads, head_size, latent):
            super().__init__()
            self.head_size = head_size
            self.query = nn.Linear(width, heads * head_size, bias=False)
            self.squeeze = nn.Linear(width, latent, bias=False)
            self.up_key = nn.Parameter(torch.randn(heads, head_size, latent) / latent**0.5)
            self.up_value = nn.Parameter(torch.randn(heads, head_size, latent) / latent**0.5)

        def note(self, x):
            return self.squeeze(x)  # goes into the cache

        def forward(self, x, cache):
            q = self.query(x).unflatten(-1, self.up_key.shape[:2])
            short_q = torch.einsum("bqhd,hdc->bqhc", q, self.up_key)  # move U_K onto the query
            share = (torch.einsum("bqhc,btc->bqht", short_q, cache) / self.head_size**0.5).softmax(-1)
            mix = torch.einsum("bqht,btc->bqhc", share, cache)  # mix the latents themselves
            return torch.einsum("bqhc,hdc->bqhd", mix, self.up_value).flatten(2)  # unpack once


    NAMES, FACTS, OPTIONS = 64, 4, 8


    class Desk(nn.Module):
        """A hotel desk: one note per guest, then questions about each guest's four facts."""

        def __init__(self, attention, width=48):
            super().__init__()
            self.name = nn.Embedding(NAMES, width)
            self.fact = nn.Embedding(FACTS * OPTIONS, width)
            self.attention = attention
            self.out = nn.LazyLinear(FACTS * OPTIONS)

        def forward(self, guests, facts):
            heard = self.name(guests) + self.fact(facts + torch.arange(FACTS) * OPTIONS).sum(-2)
            cache = self.attention.note(heard)
            answer = self.out(self.attention(self.name(guests), cache))
            return answer.unflatten(-1, (FACTS, OPTIONS))


    def evening(batch, guests=24):
        """Random guests, each with four random facts (room, meal, key colour, floor)."""
        return torch.rand(batch, NAMES).argsort(1)[:, :guests], torch.randint(OPTIONS, (batch, guests, FACTS))


    def train(attention, steps=800):
        """Returns the share of right answers after training."""
        model = Desk(attention)
        model(*evening(1))  # sets the size of the last layer
        optimizer = torch.optim.Adam(model.parameters())
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-2, steps)
        for _ in range(steps):
            guests, facts = evening(64)
            loss = F.cross_entropy(model(guests, facts).flatten(0, 2), facts.flatten())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        guests, facts = evening(1000)
        with torch.no_grad():
            return (model(guests, facts).argmax(-1) == facts).float().mean().item()


    if __name__ == "__main__":
        print(f"DeepSeek LLM 67B, 1 token: {cache_bytes(1, layers=95, numbers=2 * 8 * 128):,} bytes")
        torch.manual_seed(0)
        torch.set_num_threads(1)
        for size in (12, 8, 6):
            shared = train(SharedHeads(48, heads=8, head_size=size // 2, groups=1))
            latent = train(Latent(48, heads=8, head_size=8, latent=size))
            print(f"{size:>2} numbers per note   MQA {shared:4.0%}   MLA {latent:4.0%}", flush=True)
    '''
    KV = dedent(KV).strip() + "\n"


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
    """The lines of kv_cache.py from one definition to another."""
    return KV[KV.index(start) : KV.index(end)].strip()


@app.class_definition(hide_code=True)
class Grow(anywidget.AnyWidget):
    """Writing a text word by word, with and without a cache."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 300" }), say = div("say"), W = "mia has room four and leo has room two so where is mia ?".split(" ");
      const set = (k, v) => { model.set(k, v); model.save_changes(); };
      bar.append(button("Write the next word", () => set("n", model.get("n") >= W.length ? 1 : model.get("n") + 1)));
      const tabs = [[false, "No cache"], [true, "Keep the notes"]].map(([v, t]) => { const b = button(t, () => set("cache", v)); bar.append(b); return [v, b]; }); box.append(bar, svg, say); el.append(box);
      const draw = () => { const n = model.get("n"), keep = model.get("cache"); tabs.forEach(([v, b]) => b.setAttribute("aria-pressed", v === keep)); svg.replaceChildren(); const T = (x, y, t, a = {}) => svg.append(make("text", { x, y, ...a }, t)), S = 17;
        T(50, 14, "Notes at each step", { class: "big" }); W.forEach((w, j) => { if (j < n) svg.append(make("text", { x: 60 + j * 26, y: 276, transform: `rotate(35 ${60 + j * 26} 276)` }, w)); });
        for (let i = 0; i < n; i++) { T(42, 40 + i * S, i + 1, { "text-anchor": "end" }); for (let j = 0; j <= i; j++) { const fresh = !keep || i === j; svg.append(make("rect", { x: 50 + j * 26, y: 27 + i * S, width: 24, height: S - 2, rx: 3, fill: fresh ? C.bad : C.note, "fill-opacity": fresh ? .75 : .45 })); } }
        const made = keep ? n : n * (n + 1) / 2; [["Notes worked out so far", made, C.bad, 105], ["Notes kept in memory", keep ? n : 0, C.note, 105]].forEach(([t, v, c, max], i) => { const y = 60 + i * 70; T(470, y, t); svg.append(make("rect", { x: 470, y: y + 8, width: Math.max(1, v / max * 200), height: 16, rx: 3, fill: c, "fill-opacity": .75 })); T(478 + v / max * 200, y + 21, v, { class: "big" }); });
        [["worked out now", C.bad], ["read from the cache", C.note]].forEach(([t, c], i) => { svg.append(make("rect", { x: 470, y: 200 + i * 22, width: 14, height: 14, rx: 3, fill: c, "fill-opacity": .7 })); T(492, 212 + i * 22, t); });
        say.innerHTML = keep ? n === 1 ? "<b>One word, one note.</b> Keep writing." : `<b>One new note per word.</b> After ${n} words, ${n} notes were worked out instead of ${n * (n + 1) / 2}. The price: they all stay in memory.` : `<b>Every step starts over.</b> Earlier words never change, so nearly all of these ${made} notes are repeats.`; };
      return listen(model, ["n", "cache"], draw);
    } };
    """
    )
    _css = BASE_CSS
    n = traitlets.Int(10).tag(sync=True)
    cache = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Shelf(anywidget.AnyWidget):
    """Conversations of one model stacked in a graphics card's memory."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 170" }), say = div("say"), PER = 389120, CARD = 80e9;
      const [kn, show] = knobs(model, [["size", "Words so far (tokens)", 10, 20, 1, v => tokens(2 ** v)], ["chats", "Conversations at once", 1, 32, 1, v => v]]); box.append(kn, svg, say); el.append(box);
      const draw = () => { show(); svg.replaceChildren(); const n = 2 ** model.get("size"), one = n * PER, k = model.get("chats"), all = one * k, w = 440, full = all > CARD; const T = (x, y, t, a = {}) => svg.append(make("text", { x, y, ...a }, t));
        T(20, 16, "Memory of one graphics card: 80 GB", { class: "big" }); svg.append(make("rect", { x: 20, y: 30, width: w, height: 60, rx: 5, fill: "none", class: "ink" }));
        const each = one / CARD * w; for (let i = 0; i < k && i * each < 700; i++) svg.append(make("rect", { x: 20 + i * each, y: 34, width: Math.max(.6, Math.min(each, 700 - i * each) - (each > 4 ? 1.5 : 0)), height: 52, fill: 20 + (i + 1) * each > 21 + w ? C.bad : C.note, "fill-opacity": .65 }));
        T(20, 118, `One conversation: ${bytes(one)}`); T(20, 138, `All together: ${bytes(all)}`, { class: "big" }); T(330, 118, `Reading one cache once: ${(one / 3.35e12 * 1000).toFixed(one > 3.35e10 ? 0 : 1)} ms`); T(330, 138, "(at 3.35 TB per second)");
        say.innerHTML = full ? `<b>It doesn't fit.</b> And the model's own weights need memory too: at 16 bits, this one takes 134 GB.` : `<b>${Math.floor(CARD / one).toLocaleString("en")} conversation${Math.floor(CARD / one) === 1 ? "" : "s"} of this length would fit</b>, if the card held nothing else.`; };
      return listen(model, ["size", "chats"], draw);
    } };
    """
    )
    _css = BASE_CSS
    size = traitlets.Int(15).tag(sync=True)
    chats = traitlets.Int(4).tag(sync=True)


@app.class_definition(hide_code=True)
class Heads(anywidget.AnyWidget):
    """What one layer writes down per word: shared heads or a latent, drawn to scale."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 270" }), say = div("say"), H = 128, D = 128;
      const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const PRE = [["MHA: every head its own", "share", 7, 512], ["GQA: 8 shared", "share", 3, 512], ["MQA: 1 shared", "share", 0, 512], ["MLA: a latent", "latent", 3, 512]].map(([t, kind, g, c]) => { const b = button(t, () => { model.set("kind", kind); model.set("groups", g); model.set("latent", c); model.save_changes(); }); bar.append(b); return [b, kind, g]; });
      const [k1, s1] = knobs(model, [["groups", "Key-value heads", 0, 7, 1, v => 2 ** v]]), [k2, s2] = knobs(model, [["latent", "Latent size", 64, 2048, 64, v => v]]); box.append(bar, k1, k2, svg, say); el.append(box);
      const draw = () => { s1(); s2(); svg.replaceChildren(); const T = (x, y, t, a = {}) => svg.append(make("text", { x, y, ...a }, t)), lat = model.get("kind") === "latent", g = 2 ** model.get("groups"), c = model.get("latent"), n = lat ? c + 64 : 2 * g * D;
        k1.style.display = lat ? "none" : ""; k2.style.display = lat ? "" : "none"; PRE.forEach(([b, kind, gg]) => b.setAttribute("aria-pressed", kind === "latent" ? lat : !lat && gg === model.get("groups")));
        T(20, 16, "Who asks, and which note answers", { class: "big" }); T(20, 38, "128 asking heads (each dot is 8)"); const X = i => 32 + i * 23; const m = lat ? 1 : Math.min(16, g);
        for (let i = 0; i < 16; i++) { const j = Math.floor(i * m / 16), bx = 32 + (j + .5) * 368 / m - 11.5; svg.append(make("line", { x1: X(i), y1: 66, x2: bx, y2: lat ? 116 : 180, stroke: C.ask, "stroke-opacity": .45 }), make("circle", { cx: X(i), cy: 58, r: 7, fill: C.ask })); }
        if (lat) { svg.append(make("rect", { x: 82, y: 116, width: 262, height: 26, rx: 5, fill: "none", stroke: C.ask })); T(213, 133, "each head has its own lens: Uₖ and Uᵥ", { "text-anchor": "middle" }); svg.append(make("line", { x1: 213, x2: 213, y1: 142, y2: 180, stroke: C.ask, "stroke-opacity": .6 })); }
        for (let j = 0; j < m; j++) { const w = Math.min(lat ? 120 : 60, 368 / m - 4), bx = 32 + (j + .5) * 368 / m - 11.5; svg.append(make("rect", { x: bx - w / 2, y: 180, width: w, height: 26, rx: 4, fill: C.note, "fill-opacity": .65 })); }
        T(20, 230, lat ? `one latent of ${c} numbers, plus 64 for positions` : g > 16 ? `${g} notes (each box is 8), 128 + 128 numbers each` : `${g} note${g > 1 ? "s" : ""}, each a key and a value of 128 numbers`);
        T(450, 16, "Kept per word and layer, to scale", { class: "big" }); const side = Math.sqrt(32768), k = 1.1; svg.append(make("rect", { x: 450, y: 34, width: side * k, height: side * k, fill: "none", stroke: "#8a8f98", "stroke-dasharray": "4 4" }));
        const s = Math.sqrt(n) * k, h = Math.sqrt(5120) * k; svg.append(make("rect", { x: 450, y: 34, width: s, height: s, fill: C.note, "fill-opacity": .65 }), make("rect", { x: 450, y: 34, width: h, height: h, fill: "none", class: "ink", "stroke-dasharray": "2 3" })); T(660, 48, n.toLocaleString("en"), { class: "big" }); T(660, 66, "numbers"); T(450, 254, "dotted: the inner state, 5,120 numbers");
        const f = 32768 / n; say.innerHTML = lat ? `<b>${f.toFixed(0)} times smaller than separate heads,</b> yet every head still sees its own keys and values, through its own lens. DeepSeek-V2 uses 512.` : g === 128 ? "<b>The full version writes 32,768 numbers about a word whose whole inner state is only 5,120 numbers.</b> Much of that must be repetition." : `<b>${f.toFixed(0)} times smaller.</b> But ${H / g} asking heads must now share one key and one value.`; };
      return listen(model, ["kind", "groups", "latent"], draw);
    } };
    """
    )
    _css = BASE_CSS
    kind = traitlets.Unicode("share").tag(sync=True)
    groups = traitlets.Int(7).tag(sync=True)
    latent = traitlets.Int(512).tag(sync=True)


@app.class_definition(hide_code=True)
class Duel(anywidget.AnyWidget):
    """Measured: right answers of small trained layers, against the size of their notes."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 260" }), say = div("say"); box.append(svg, say); el.append(box);
      const S = [4, 6, 8, 10, 12], R = { mqa: [[24, 25, 24], [65, 46, 65], [74, 77, 95], [100, 100, 94], [100, 97, 100]], mla: [[29, 30, 29], [71, 74, 79], [98, 98, 96], [99, 100, 100], [100, 100, 100]] }, X = s => 70 + (s - 4) * 50, Y = v => 215 - v * 1.85, avg = a => a.reduce((p, q) => p + q) / a.length;
      const T = (x, y, t, a = {}) => svg.append(make("text", { x, y, ...a }, t)); T(70, 14, "Right answers (random guessing: 12.5%)", { class: "big" }); [0, 50, 100].forEach(v => { svg.append(make("line", { x1: 60, x2: 490, y1: Y(v), y2: Y(v), class: "grid" })); T(52, Y(v) + 4, v + "%", { "text-anchor": "end" }); }); S.forEach(s => T(X(s), 234, s, { "text-anchor": "middle" })); T(270, 252, "numbers kept per note", { "text-anchor": "middle" });
      [["mqa", "MQA: one shared head", C.none, "6 4", 130], ["mla", "MLA: a latent", C.note, "none", 60]].forEach(([k, name, c, dash, y]) => { svg.append(make("polyline", { points: path(S.map((s, i) => [X(s), Y(avg(R[k][i]))])), fill: "none", stroke: c, "stroke-width": 3, "stroke-dasharray": dash }));
        S.forEach((s, i) => R[k][i].forEach(v => { const d = make("circle", { cx: X(s), cy: Y(v), r: 4.5, fill: c, "fill-opacity": .8 }); d.append(make("title", {}, `${name}, ${s} numbers: ${v}%`)); svg.append(d); }));
        svg.append(make("line", { x1: 520, x2: 556, y1: y, y2: y, stroke: c, "stroke-width": 3, "stroke-dasharray": dash })); T(564, y + 4, name); T(564, y + 24, `8 numbers: ${avg(R[k][2]).toFixed(0)}%`, { class: "big" }); });
      say.innerHTML = "<b>At the same size, the latent answers more questions right.</b> Dots are single training runs (three per size), lines are averages.";
    } };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Stack(anywidget.AnyWidget):
    """Twelve layers, sixty-four words: which notes does each layer keep?"""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 290" }), say = div("say"), L = 12, N = 64, S = 9, X0 = 40, Y0 = 34, RH = 17;
      const put = o => { Object.entries(o).forEach(([k, v]) => model.set(k, v)); model.save_changes(); };
      [["Keep everything", { every: 1, window: 8, merge: 0, share: 1 }], ["Windows in 5 of 6 layers", { every: 6, window: 8, merge: 0, share: 1 }], ["Share between layers", { every: 1, window: 8, merge: 0, share: 4 }], ["Merge words", { every: 1, window: 8, merge: 2, share: 1 }], ["All of it", { every: 2, window: 4, merge: 1, share: 3 }]].forEach(([t, o]) => bar.append(button(t, () => put(o))));
      const [kn, show] = knobs(model, [["every", "Full layer: 1 in", 1, 12, 1, v => v], ["window", "Window of the others", 1, 32, 1, v => v], ["merge", "Words merged per note", 0, 3, 1, v => 2 ** v], ["share", "Full layers per cache", 1, 6, 1, v => v]]); box.append(bar, kn, svg, say); el.append(box);
      const back = make("g"), grip = make("circle", { r: 9, cy: 256, fill: C.ask, class: "handle", tabindex: 0, role: "slider", "aria-label": "Word to look for" }); svg.append(back, grip); const go = w => { model.set("word", clamp(Math.round(w), 0, N - 1)); model.save_changes(); }; follow(svg, grip, x => go((x - X0) / S - .5)); arrows(grip, dx => go(model.get("word") + dx));
      const draw = () => { show(); back.replaceChildren(); const T = (x, y, t, a = {}) => back.append(make("text", { x, y, ...a }, t)), e = model.get("every"), w = model.get("window"), m = 2 ** model.get("merge"), s = model.get("share"), q = model.get("word"); let kept = 0, see = 0, full = 0;
        T(X0, 16, "Notes kept", { class: "big" }); T(X0 + 96, 16, "one row per layer, one column per word"); grip.setAttribute("cx", X0 + (q + .5) * S);
        for (let l = 0; l < L; l++) { const y = Y0 + l * RH, glob = (l + 1) % e === 0; T(X0 - 8, y + 11, l + 1, { "text-anchor": "end" });
          if (glob) { const own = full++ % s === 0; see++; for (let i = 0; i < N; i += m) { if (own) kept++; back.append(make("rect", { x: X0 + i * S, y, width: m * S - 1.2, height: RH - 4, rx: 2, fill: own ? C.note : C.reuse, "fill-opacity": own ? .7 : .1, stroke: own ? "none" : C.reuse, "stroke-opacity": .6 })); } }
          else { for (let i = N - w; i < N; i++) { kept++; back.append(make("rect", { x: X0 + i * S, y, width: S - 1.2, height: RH - 4, rx: 2, fill: C.note, "fill-opacity": .7 })); } if (q >= N - w) see++; } }
        back.append(make("line", { x1: X0 + (q + .5) * S, x2: X0 + (q + .5) * S, y1: Y0 - 6, y2: 256, stroke: C.ask, "stroke-width": 2 })); T(X0, 284, "Drag the blue handle to an earlier word.");
        [[C.note, .7, "kept here"], [C.reuse, .15, "borrowed from a layer above in this list"]].forEach(([c, o, t], i) => { back.append(make("rect", { x: 390 + i * 100, y: 273, width: 13, height: 13, rx: 2, fill: c, "fill-opacity": o, stroke: c })); T(408 + i * 100, 284, i ? "borrowed" : t); });
        T(632, 60, "Memory", { class: "big" }); T(632, 84, (100 * kept / L / N).toFixed(kept / L / N < .1 ? 1 : 0) + "%", { class: "big" }); T(632, 102, `${kept} of ${L * N} notes`); T(632, 142, "Can read it", { class: "big" }); T(632, 166, `${see} of ${L}`, { class: "big" }); T(632, 184, "layers");
        say.innerHTML = see === 0 ? "<b>No layer can look this word up any more.</b> Its content survives only if nearer words picked it up in time." : full === 0 ? "<b>Only windows.</b> Memory stops growing, but far words are out of direct reach." : m > 1 ? `<b>${m} words share one note.</b> Every word can still be reached, but only as part of a blend.` : s > 1 ? "<b>Borrowing layers still ask their own questions.</b> They just look at notes that another layer wrote." : e > 1 ? `<b>${full} layer${full > 1 ? "s" : ""} can look back all the way,</b> the others only see their window. The longer the text, the more this saves.` : "<b>Every layer keeps every word.</b> This is the ordinary transformer. Try the buttons above."; };
      return listen(model, ["every", "window", "merge", "share", "word"], draw);
    } };
    """
    )
    _css = BASE_CSS
    every = traitlets.Int(6).tag(sync=True)
    window = traitlets.Int(8).tag(sync=True)
    merge = traitlets.Int(0).tag(sync=True)
    share = traitlets.Int(1).tag(sync=True)
    word = traitlets.Int(20).tag(sync=True)


@app.class_definition(hide_code=True)
class Notes(anywidget.AnyWidget):
    """The real cache of a small trained layer. The reader drops notes or rounds them."""

    _esm = (
        BASE
        + DESK
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 400" }), say = div("say"), round = model.get("task") === "round"; const set = (k, v) => { model.set(k, v); model.save_changes(); };
      const OPT = round ? [["bits", 16, "16 bits"], ["bits", 8, "8 bits"], ["bits", 4, "4 bits"], ["bits", 3, "3 bits"], ["bits", 2, "2 bits"]] : [["rule", "new", "Keep the newest"], ["rule", "asked", "Keep the most asked about"], ["rule", "random", "Keep random ones"]]; const tabs = OPT.map(([k, v, t]) => { const b = button(t, () => set(k, v)); bar.append(b); return [k, v, b]; });
      if (round) [["note", "One scale per note"], ["column", "One scale per column"]].forEach(([v, t]) => { const b = button(t, () => set("scale", v)); bar.append(b); tabs.push(["scale", v, b]); });
      const [kn, show] = knobs(model, round ? [["evening", "Another evening", 1, 20, 1, v => v]] : [["keep", "Notes kept", 2, 24, 1, v => v + " of 24"], ["evening", "Another evening", 1, 20, 1, v => v]]); box.append(bar, kn, svg, say); el.append(box);
      const play = seed => { const facts = invent(seed); let c = write(facts); const all = GUESTS.map((_, i) => i); let kept = all; if (round) c = rounded(c, model.get("bits"), model.get("scale")); else { const k = model.get("keep"), rule = model.get("rule"); if (rule === "new") kept = all.slice(24 - k); else if (rule === "random") { const r = rng(seed + 500), o = all.map(i => [r.u(), i]).sort((a, b) => a[0] - b[0]); kept = o.slice(0, k).map(v => v[1]); } else { const got = attention(c, ASKED); kept = [...all].sort((a, b) => got[b] - got[a]).slice(0, k); } }
        const out = answers(c, kept), good = out.map((a, i) => a.map((v, j) => v === facts[i][j])); return { c, kept: new Set(kept), good }; };
      const draw = () => { show(); tabs.forEach(([k, v, b]) => b.setAttribute("aria-pressed", model.get(k) === v)); svg.replaceChildren(); const T = (x, y, t, a = {}) => svg.append(make("text", { x, y, ...a }, t)), { c, kept, good } = play(model.get("evening")), top = Math.max(...c.flatMap(r => [...r].map(Math.abs)));
        T(74, 14, "key", { class: "big" }); T(226, 14, "value", { class: "big" }); T(392, 14, "Answers", { class: "big" });
        GUESTS.forEach((g, i) => { const y = 24 + i * 15.4, on = kept.has(i); T(62, y + 11, g, { "text-anchor": "end" }); for (let j = 0; j < 16; j++) { const r = make("rect", { x: 74 + j * 19, y, width: 17.5, height: 13.6, rx: 2, fill: on ? C.note : C.none, "fill-opacity": on ? .05 + .95 * Math.min(1, Math.abs(c[i][j]) / top * 1.4) : .08 }); if (on) r.append(make("title", {}, c[i][j].toFixed(2))); svg.append(r); }
          good[i].forEach((ok, j) => { svg.append(make("rect", { x: 392 + j * 21, y, width: 18, height: 13.6, rx: 3, fill: ok ? C.good : C.bad, "fill-opacity": ok ? .75 : .85 })); T(401 + j * 21, y + 11, ok ? "✓" : "✗", { "text-anchor": "middle" }); }); if (!round) svg.append(make("rect", { x: 482, y: y + 2, width: ASKED[i] * 4, height: 9, rx: 2, fill: C.ask, "fill-opacity": .8 })); });
        if (!round) T(482, 14, "asked so far"); let a = 0, w = 0, tw = 0; const E = 40; for (let s = 1; s <= E; s++) play(s + 100).good.forEach((q, i) => { const v = q.filter(Boolean).length / 4; a += v / 24 / E; w += v * ASKED[i]; tw += ASKED[i]; });
        const P = v => (100 * v).toFixed(v > .985 && v < .9995 ? 1 : 0) + "%"; T(592, 60, "Right answers", { class: "big" }); T(592, 78, "average of 40 evenings"); T(592, 112, P(a), { class: "big" }); T(592, 130, "all guests alike"); if (!round) { T(592, 164, P(w / tw), { class: "big" }); T(592, 182, "asked as before"); } T(592, 226, "Memory", { class: "big" });
        const mem = round ? model.get("bits") / 16 : kept.size / 24; T(592, 250, P(mem), { class: "big" }); if (round && mem < 1) T(592, 268, "plus the scales");
        const b = model.get("bits"), k = model.get("keep"), rule = model.get("rule");
        say.innerHTML = round ? (b >= 8 ? "<b>No visible loss.</b> Keep going down." : b === 4 ? "<b>A quarter of the memory, almost no mistakes.</b> Attention only needs the right note to score clearly higher than the rest." : b === 3 ? "<b>Now the scale matters.</b> Some columns hold much larger numbers than others, so giving each column its own ruler keeps the small ones alive." : "<b>Too coarse.</b> Only three levels are left: minus, zero and plus. Most numbers become zero.")
          : k === 24 ? "<b>Nothing dropped, nothing wrong.</b> Move the slider." : rule === "asked" ? `<b>Fine for the regulars, ${P(1 - a)} wrong overall.</b> A guest mentioned once and never asked about is gone, and nobody could know the question was coming.` : `<b>A dropped note can't be guessed back.</b> The layer still answers, using someone else's note.`; };
      return listen(model, round ? ["bits", "scale", "evening"] : ["keep", "rule", "evening"], draw);
    } };
    """
    )
    _css = BASE_CSS
    task = traitlets.Unicode("drop").tag(sync=True)
    keep = traitlets.Int(10).tag(sync=True)
    rule = traitlets.Unicode("asked").tag(sync=True)
    bits = traitlets.Int(4).tag(sync=True)
    scale = traitlets.Unicode("note").tag(sync=True)
    evening = traitlets.Int(1).tag(sync=True)


@app.class_definition(hide_code=True)
class Round(anywidget.AnyWidget):
    """Sixteen numbers rounded to a few levels; one of them can be dragged far out."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 270" }), say = div("say"), N = 16; const put = (k, v) => { model.set(k, v); model.save_changes(); };
      const tabs = [["one", "One scale for all"], ["four", "One scale per 4 numbers"], ["turn", "Rotate first, one scale"]].map(([v, t]) => { const b = button(t, () => put("way", v)); bar.append(b); return [v, b]; }), [kn, show] = knobs(model, [["bits", "Bits per number", 2, 8, 1, v => v]]); box.append(bar, kn, svg, say); el.append(box);
      const X = i => 58 + i * 31, Y = v => 130 - v * 11, live = make("g"), hands = make("g"); svg.append(live, hands); const turn = v => { let a = [...v]; for (let h = 1; h < N; h *= 2) for (let i = 0; i < N; i += 2 * h) for (let j = i; j < i + h; j++) { const p = a[j], q = a[j + h]; a[j] = p + q; a[j + h] = p - q; } return a.map(x => x / 4); };
      const lift = (i, v) => { const x = [...model.get("x")]; x[i] = Math.round(10 * clamp(v, -10, 10)) / 10; put("x", x); };
      const dots = Array.from({ length: N }, (_, i) => { const c = make("circle", { r: 7, cx: X(i), fill: C.note, class: "handle", tabindex: 0, role: "slider", "aria-label": `Number ${i + 1}` }); hands.append(c); follow(svg, c, (_, y) => lift(i, (130 - y) / 11)); arrows(c, (dx, dy) => lift(i, model.get("x")[i] + .5 * (dx + dy))); return c; });
      const snap = (v, L) => { const s = Math.max(...v.map(Math.abs)) / L || 1; return [v.map(a => Math.round(a / s) * s), s]; };
      const draw = () => { show(); const x = model.get("x"), way = model.get("way"), b = model.get("bits"), L = 2 ** (b - 1) - 1; tabs.forEach(([v, t]) => t.setAttribute("aria-pressed", v === way)); live.replaceChildren(); const T = (x, y, t, a = {}) => live.append(make("text", { x, y, ...a }, t));
        let y = [], steps = []; if (way === "one") { const [r, s] = snap(x, L); y = r; steps = [s]; } else if (way === "four") for (let i = 0; i < N; i += 4) { const [r, s] = snap(x.slice(i, i + 4), L); y.push(...r); steps.push(s); } else { const [r, s] = snap(turn(x), L); y = turn(r); steps = [s]; }
        T(50, 14, "Drag the numbers", { class: "big" }); T(200, 14, "bars: what comes back after rounding"); [-10, -5, 0, 5, 10].forEach(v => { live.append(make("line", { x1: 44, x2: 540, y1: Y(v), y2: Y(v), class: "grid" })); T(38, Y(v) + 4, v < 0 ? "−" + -v : v, { "text-anchor": "end" }); });
        x.forEach((v, i) => { dots[i].setAttribute("cy", Y(v)); live.append(make("rect", { x: X(i) - 9, y: Math.min(Y(y[i]), Y(0)), width: 18, height: Math.max(1.5, Math.abs(Y(y[i]) - Y(0))), fill: C.few, "fill-opacity": .5 })); });
        const err = Math.sqrt(x.reduce((s, v, i) => s + (v - y[i]) ** 2, 0) / N), dead = x.filter((v, i) => Math.abs(v) >= .5 && Math.abs(y[i]) < .05).length; const big = Math.max(...x.map(Math.abs));
        [["Levels", 2 * L + 1], ["Step between levels", steps.length > 1 ? `${Math.min(...steps).toFixed(2)} to ${Math.max(...steps).toFixed(2)}` : steps[0].toFixed(2)], ["Typical error", err.toFixed(2)], ["Bytes (16-bit: 32)", (N * b / 8 + steps.length).toFixed(0) + (steps.length > 1 ? ", scales included" : ", scale included")]].forEach(([t, v], i) => { T(568, 40 + i * 50, t); T(568, 60 + i * 50, v, { class: "big" }); });
        say.innerHTML = way === "one" ? (dead > 5 ? `<b>One large number ruins the ruler for everyone.</b> The step must be wide enough to reach ${big.toFixed(1)}, so ${dead} smaller numbers fall to zero.` : "<b>A ruler with few marks.</b> Every number moves to the nearest one. Try dragging a single number far out.") : way === "four" ? "<b>Small groups contain the damage.</b> Only the large number's three neighbours suffer. The price is more scales to store." : b === 2 ? "<b>Three levels are too few, even after rotating.</b> Most rotated numbers now fall to zero together." : "<b>Rotating spreads the large number over all 16 places,</b> so no single one stands out. After rounding, the numbers are rotated back."; };
      return listen(model, ["x", "way", "bits"], draw);
    } };
    """
    )
    _css = BASE_CSS
    x = traitlets.List(
        [0.8, -1.2, 0.5, 1.6, -0.7, 9.0, 1.1, -0.9, 0.6, 1.4, -1.5, 0.7, -0.6, 1.0, -1.1, 0.9]
    ).tag(sync=True)
    way = traitlets.Unicode("one").tag(sync=True)
    bits = traitlets.Int(3).tag(sync=True)


@app.class_definition(hide_code=True)
class Prefix(anywidget.AnyWidget):
    """Two requests: the second can reuse notes up to the first change."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 205" }), say = div("say"), A = "you are a hotel desk helper . rules : be kind . time 9:41 . where is mia ?".split(" ");
      const put = o => { Object.entries(o).forEach(([k, v]) => model.set(k, v)); model.save_changes(); }; [["Same request", []], ["New question", [15, 16, 17]], ["New time", [13]], ["Time moved to the front", "front"]].forEach(([t, v]) => bar.append(button(t, () => put(v === "front" ? { front: true, changed: [1] } : { front: false, changed: v }))));
      const [kn, show] = knobs(model, [["block", "Words per block", 0, 3, 1, v => 2 ** v]]); box.append(bar, kn, svg, say); el.append(box);
      const draw = () => { show(); const focus = el.getRootNode().activeElement?.dataset?.word; svg.replaceChildren(); const T = (x, y, t, a = {}) => svg.append(make("text", { x, y, ...a }, t)), front = model.get("front"), W = front ? ["time", "9:41", ".", ...A.slice(0, 12), ...A.slice(15)] : A, ch = new Set(model.get("changed")), b = 2 ** model.get("block"), N = W.length, first = Math.min(N, ...ch), hit = Math.floor(first / b) * b, S = 36.8;
        T(20, 16, "First request, its notes are stored", { class: "big" }); T(20, 100, "Second request: click a word to change it", { class: "big" });
        W.forEach((w, i) => { const x = 20 + i * S; svg.append(make("rect", { x, y: 26, width: S - 3, height: 30, rx: 4, fill: C.note, "fill-opacity": .5 })); T(x + S / 2 - 1.5, 45, w, { "text-anchor": "middle", style: "font-size:10.5px" });
          const old = i < hit, r = make("rect", { x, y: 110, width: S - 3, height: 30, rx: 4, fill: old ? C.reuse : C.bad, "fill-opacity": old ? .35 : .4, stroke: ch.has(i) ? C.bad : "none", "stroke-width": 2.5, tabindex: 0, role: "button", "aria-label": `Change word ${i + 1}, ${w}`, style: "cursor:pointer" }); r.dataset.word = i; const act = () => { const s = new Set(ch); s.has(i) ? s.delete(i) : s.add(i); put({ changed: [...s] }); }; r.addEventListener("click", act); r.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); } }); svg.append(r); T(x + S / 2 - 1.5, 129, ch.has(i) ? "new" : w, { "text-anchor": "middle", style: "font-size:10.5px;pointer-events:none" }); if (focus === String(i)) r.focus({ preventScroll: true }); });
        for (let i = b; i < N; i += b) [26, 110].forEach(y => svg.append(make("line", { x1: 18.5 + i * S, x2: 18.5 + i * S, y1: y - 5, y2: y + 35, class: "axis" })));
        [[C.reuse, "reused"], [C.bad, "worked out again"]].forEach(([c, t], i) => { svg.append(make("rect", { x: 20 + i * 90, y: 162, width: 13, height: 13, rx: 2, fill: c, "fill-opacity": .5 })); T(38 + i * 90, 173, t); }); T(300, 173, `Reused: ${hit} of ${N} words (${(100 * hit / N).toFixed(0)}%)`, { class: "big" });
        say.innerHTML = first === N ? "<b>An exact repeat reuses every full block.</b>" + (hit < N ? " The last block isn't full, so it is worked out again." : "") : hit === 0 ? "<b>Nothing can be reused.</b> The change comes so early that every later note is different, even though the words look the same." : `<b>Everything after the first change is lost</b>${first > hit ? ", and so is the rest of its block" : ""}. Put things that change at the end.`; };
      return listen(model, ["changed", "block", "front"], draw);
    } };
    """
    )
    _css = BASE_CSS
    changed = traitlets.List([13]).tag(sync=True)
    front = traitlets.Bool(False).tag(sync=True)
    block = traitlets.Int(1).tag(sync=True)


@app.class_definition(hide_code=True)
class Levers(anywidget.AnyWidget):
    """DeepSeek-V4.1-Flash's cache, rebuilt from four independent levers."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 250" }), say = div("say"); const LEV = [["latent", "Smaller notes: a latent of 512"], ["share", "Fewer layers: 4 caches for 38"], ["merge", "Fewer words: pairs merged"], ["few", "Shorter numbers: 4 bits"]];
      const btn = LEV.map(([k, t]) => { const b = button(t, () => { model.set(k, !model.get(k)); model.save_changes(); }); bar.append(b); return [k, b]; }); box.append(bar, svg, say); el.append(box);
      const size = on => { const main = on.latent ? 512 : 2048, one = on.few ? main / 2 + main / 16 + 64 + 4 : 2 * (main + 128), [enc, dec] = on.share ? [3, 1] : [18, 20]; return one * (enc / (on.merge ? 2 : 1) + dec); };
      const X = v => 190 + Math.log10(v / 500) * 150, OLD = [["DeepSeek LLM (2023)", 389120], ["DeepSeek-V3.2 (2025)", 48068], ["DeepSeek-V4-Flash (2026)", 3514], ["DeepSeek-V4.1-Flash (2026)", 890]];
      const draw = () => { const on = Object.fromEntries(LEV.map(([k]) => [k, model.get(k)])); btn.forEach(([k, b]) => b.setAttribute("aria-pressed", on[k])); svg.replaceChildren(); const T = (x, y, t, a = {}) => svg.append(make("text", { x, y, ...a }, t)), v = size(on), n = Object.values(on).filter(Boolean).length;
        [1e3, 1e4, 1e5].forEach(g => { svg.append(make("line", { x1: X(g), x2: X(g), y1: 24, y2: 212, class: "grid" })); T(X(g), 228, g.toLocaleString("en"), { "text-anchor": "middle" }); }); T(430, 246, "bytes per token (each line is 10 times more)", { "text-anchor": "middle" });
        T(182, 45, "Your design", { "text-anchor": "end", class: "big" }); svg.append(make("rect", { x: 190, y: 30, width: X(v) - 190, height: 22, rx: 3, fill: C.note, "fill-opacity": .8 })); T(X(v) + 8, 46, Math.round(v).toLocaleString("en"), { class: "big" });
        OLD.forEach(([t, b], i) => { const y = 78 + i * 34; T(182, y + 14, t, { "text-anchor": "end" }); svg.append(make("rect", { x: 190, y, width: X(b) - 190, height: 18, rx: 3, fill: C.none, "fill-opacity": .5 })); T(X(b) + 8, y + 14, b.toLocaleString("en")); });
        const base = size({}); say.innerHTML = n === 4 ? `<b>890 bytes: exactly what DeepSeek reports.</b> The four levers multiply to ${(base / v).toFixed(0)}. A million tokens fit in ${bytes(v * 1e6)} instead of ${bytes(base * 1e6)}.` : n === 0 ? "<b>V4.1's 38 long-range layers without any lever,</b> using 8 shared heads and 16-bit numbers. Pull the levers in any order." : `<b>${(base / v).toFixed(1)} times smaller.</b> A million tokens take ${bytes(v * 1e6)}. The levers act on different things, so they multiply.`; };
      return listen(model, LEV.map(l => l[0]), draw);
    } };
    """
    )
    _css = BASE_CSS
    latent = traitlets.Bool(True).tag(sync=True)
    share = traitlets.Bool(False).tag(sync=True)
    merge = traitlets.Bool(False).tag(sync=True)
    few = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Models(anywidget.AnyWidget):
    """Cache size of real open-weight models, from their published settings."""

    _esm = (
        BASE
        + MODELS
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 440" }), say = div("say"), [kn, show] = knobs(model, [["size", "Length of the text", 10, 20, 1, v => tokens(2 ** v) + " tokens"]]); box.append(kn, svg, say); el.append(box); let pick = "gpt-oss-120b";
      const total = (m, n) => m[3].length ? m[3].reduce((s, [l, k, w]) => s + 2 * l * k * (w ? Math.min(w, n) : n), 0) : 890 * n, X = v => 190 + Math.max(0, Math.log10(v / 5e5)) * 56;
      const draw = () => { show(); svg.replaceChildren(); const n = 2 ** model.get("size"), T = (x, y, t, a = {}) => svg.append(make("text", { x, y, ...a }, t)), list = OPEN.map(m => [m, total(m, n)]).sort((a, b) => b[1] - a[1]);
        [[1e6, "1 MB"], [1e7, ""], [1e8, "100 MB"], [1e9, ""], [1e10, "10 GB"], [1e11, ""], [1e12, "1 TB"]].forEach(([g, t]) => { svg.append(make("line", { x1: X(g), x2: X(g), y1: 8, y2: 410, class: "grid" })); T(X(g), 428, t, { "text-anchor": "middle" }); }); const c80 = X(80e9); svg.append(make("line", { x1: c80, x2: c80, y1: 8, y2: 410, stroke: C.bad, "stroke-dasharray": "5 4" })); T(c80 + 5, 408, "one 80 GB card");
        list.forEach(([m, v], i) => { const y = 14 + i * 30, r = make("rect", { x: 190, y, width: Math.max(2, X(v) - 190), height: 20, rx: 3, fill: C.note, "fill-opacity": m[0] === pick ? .95 : .55 }); T(182, y + 15, m[0], { "text-anchor": "end" }); T(X(v) + 8, y + 15, bytes(v), { class: "halo" }); const hit = make("rect", { x: 0, y: y - 5, width: 740, height: 30, fill: "transparent", style: "cursor:pointer" }); hit.append(make("title", {}, m[2])); hit.addEventListener("click", () => { pick = m[0]; draw(); }); svg.append(r, hit); });
        const m = OPEN.find(o => o[0] === pick), v = total(m, n); say.innerHTML = `<b>${m[0]} (${m[1]}): ${m[2]}.</b> ${bytes(v)} at ${tokens(n)} tokens, ${bytes(v / n)} per token. Click another bar to see what shrank it.`; };
      return listen(model, ["size"], draw);
    } };
    """
    )
    _css = BASE_CSS
    size = traitlets.Int(17).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # The KV cache, and how open models shrink it

    While a language model writes, it keeps notes on every earlier word: the **KV cache**. Between 2023 and 2026, DeepSeek cut those notes from 389,120 bytes per word piece to 890. This lesson shows each trick behind that, why it works, and what it costs.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Notes save work<br/>but fill memory"] -->|"write less<br/>per note"| B["2. Smaller notes"]
        B -->|"keep<br/>fewer notes"| C["3. Fewer notes"]
        C -->|"use fewer<br/>digits"| D["4. Shorter numbers"]
        D -->|"don't store<br/>it twice"| E["5. Share and move"]
        E -->|"multiply<br/>them all"| F["DeepSeek's<br/>890 bytes"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: attention, queries, keys and values": mo.md(r"""
            To choose the next word, a model looks back at earlier words. Each earlier word $j$ offers a **key** $k_j$ (a label) and a **value** $v_j$ (its content). The current word sends a **query** $q$ (a question).

            Each key gets a score $q \cdot k_j$. **Softmax** turns the scores into shares $a_j$ that add up to 100%, and the answer is the mix $\sum_j a_j v_j$. A **head** is one such lookup; a **layer** runs many heads side by side, and a model stacks many layers.
            """),
            "Optional refresher: lists of numbers and tables": mo.md(r"""
            The **dot product** multiplies matching entries and adds: $(1, 2) \cdot (3, 4) = 3 + 8 = 11$.

            A table $W$ times a list $h$ takes one dot product per row, so it turns a list of one length into a list of another. The **transpose** $W^\top$ swaps rows and columns. It lets a table change sides: $q \cdot (W h) = (W^\top q) \cdot h$.
            """),
            "Optional refresher: tokens, bits and bytes": mo.md(r"""
            A **token** is a word or a piece of a word; this page often just says "word". A **bit** is a 0 or a 1, and 8 bits make a **byte**. With $b$ bits you can tell $2^b$ things apart: 4 bits give 16.

            Models usually store each number in 16 bits, which is 2 bytes. 1 GB is a billion bytes.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. Notes save work, but fill memory

    A model writes one word at a time and looks back at all earlier ones. Write a few words without notes, then keep them.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Grow())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Each note holds one key and one value *for every head of every layer*. That adds up:

    $$\text{bytes} = \underbrace{\text{words}}_{\text{section 3}} \times \underbrace{\text{layers}}_{\text{section 3}} \times \underbrace{\text{numbers per note}}_{\text{section 2}} \times \underbrace{\text{bytes per number}}_{\text{section 4}} \times \underbrace{\text{copies}}_{\text{section 5}}$$

    [DeepSeek LLM 67B](https://arxiv.org/abs/2401.02954), DeepSeek's first large model, has 95 layers and 2,048 numbers per note: $95 \times 2048 \times 2 = 389{,}120$ bytes for each word. Fill a graphics card with it:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Shelf())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **A smaller cache is also a faster one.** Every new word must read all the notes again, so the time to load them limits the writing speed. It also leaves room to serve more conversations at once.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. Smaller notes: fewer numbers per word

    A layer can have 128 heads, each with its own key and value. Let heads share, then try a latent. The shape is [DeepSeek-V2](https://arxiv.org/abs/2405.04434)'s.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Heads())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Why can a note shrink so much without losing information? Because the full note repeats itself.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"k = W_K h, \qquad v = W_V h",
                "Every key and value is computed from the same list h, the word's inner state.",
            ),
            (
                r"\text{note} = \begin{pmatrix} k \\ v \end{pmatrix} = \begin{pmatrix} W_K \\ W_V \end{pmatrix} h",
                "So the whole note is one fixed table times h.",
            ),
            (
                r"\underbrace{32{,}768}_{\text{numbers in the note}} \;\text{ from }\; \underbrace{5{,}120}_{\text{numbers in } h}",
                "The tables are the same for every word. Only h changes.",
            ),
            (
                r"\text{keeping } h \text{ alone loses nothing}",
                "Anything in the note can be worked out again from h, so at least 84% of it is repetition.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Multi-head latent attention** (MLA) goes further. It keeps a short trained summary $c = W_D h$, the **latent**, and gives each head its own lens to look at it: $k = U_K c$ and $v = U_V c$. Unpacking every note for every head would be slow, but it's never needed:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"q \cdot k_j = q \cdot (U_K\, c_j)",
                "A head's score for note j, with the key unpacked from the latent.",
            ),
            (
                r"= (U_K^\top q) \cdot c_j",
                "Move the lens to the other side: now it acts on the query, once, instead of on every note.",
            ),
            (
                r"\sum_j a_j\, v_j = \sum_j a_j\, U_V\, c_j",
                "The answer mixes the values with the shares a.",
            ),
            (
                r"= U_V \Big( \sum_j a_j\, c_j \Big)",
                "Mix the short latents first and unpack only the result.",
            ),
            (
                r"q \cdot (R_j\, U_K\, c_j)",
                "A catch: most models also turn each key by an angle that depends on its position j.",
            ),
            (
                r"q \cdot k_j = (U_K^\top q) \cdot c_j \;+\; q^{R} \cdot k_j^{R}",
                "That turn R would block the move. So MLA keeps positions apart, in 64 extra numbers per note.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Smaller, and better?

    These are real results from small layers I trained. Each reads 24 hotel guests with four facts each, then must answer questions using only its notes.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Duel())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    That isn't luck. Leaving positions aside, sharing heads is just one special way to use a latent:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\text{GQA keeps } k_1, \dots, k_g,\; v_1, \dots, v_g",
                "With g shared heads (GQA), the note is this list of keys and values.",
            ),
            (
                r"c = (k_1, \dots, k_g,\; v_1, \dots, v_g)",
                "Choose exactly this list as the latent. It has the same size.",
            ),
            (
                r"U_K, U_V: \text{ copy the right part of } c",
                "Let each head's lens simply copy the key and value it would have used.",
            ),
            (
                r"\text{GQA} \subseteq \text{MLA}",
                "Every GQA layer is an MLA layer of the same size. So the best MLA is at least as good.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [TransMLA](https://arxiv.org/abs/2502.07864) makes the same point, and uses it to convert finished GQA models. But the proof only says a better MLA *exists*, not that training finds it. In DeepSeek-V2's own test, it did:

    | Large test models, same training | Numbers per word | BBH (reasoning) | MMLU (knowledge) |
    | :--- | ---: | ---: | ---: |
    | Separate heads (MHA) | 860,200 | 46.6 | 57.5 |
    | Latent (MLA) | 34,600 | **50.7** | **59.0** |

    In a second test with smaller models, sharing did cost quality: MMLU fell from 45.2 (separate) to 41.2 (GQA, 8 shared heads) and 37.9 (MQA, one).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. Fewer notes: which words, in which layers?

    Section 2 made each note small, but there is still one per word in every layer. Remove some, and check that the blue word can still be found.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Stack())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    How much can windows save? Let a fraction of the layers keep everything, and the others only their last $w$ words.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\text{notes} = \underbrace{f L \cdot n}_{\text{full layers}} + \underbrace{(1 - f) L \cdot w}_{\text{window layers}}",
                "L layers, n words, a window of w words, and a fraction f of full layers.",
            ),
            (
                r"\frac{\text{notes}}{L\, n} = f + (1 - f)\,\frac{w}{n}",
                "Divide by what an ordinary model keeps.",
            ),
            (
                r"n \to \infty: \quad \frac{\text{notes}}{L\, n} \to f",
                "For long texts the windows hardly count. Only the full layers do.",
            ),
            (
                r"f = \tfrac{1}{4}: \quad \text{75\% saved}",
                "One full layer in four saves up to 75%, whatever the other layers do, if their memory is fixed.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Real models use all of these ideas:

    | Trick | What a layer keeps | Used in | What it costs |
    | :--- | :--- | :--- | :--- |
    | **Sliding window** | only the last few words | [Mistral 7B](https://arxiv.org/abs/2310.06825) (4,096), [Gemma 3](https://arxiv.org/abs/2503.19786) (1,024 in 5 of 6 layers), [gpt-oss](https://arxiv.org/abs/2508.10925) (128 in every other layer) | far words are reachable through fewer layers |
    | **Linear or state-space layer** | one table of fixed size | [Kimi Linear](https://arxiv.org/abs/2510.26692) and Kimi K3, Qwen3.5, [Jamba](https://arxiv.org/abs/2403.19887) | exact details blur; full layers must find them |
    | **Sharing between layers** | nothing: it borrows | [CLA](https://arxiv.org/abs/2405.12981), [YOCO](https://arxiv.org/abs/2405.05254), Gemma 4 E2B (20 of 35 layers), [DeepSeek-V4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | layers see less varied notes |
    | **Merging words** | one note per 2, 4 or 128 words | [DeepSeek-V4](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) and V4.1 | words in a note are blended |

    Kimi Linear beat its full-attention twin while keeping up to 75% less. **Sparse attention** (DeepSeek-V3.2) is different: each word *reads* only the 2,048 best notes, but all notes are still *stored*, plus a small search label for each.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Dropping notes from a finished model

    All of that must be trained in. Can we just throw notes away later? This is the real cache of a small trained layer: one row per hotel guest, with ticks for its four answers. The blue bars show how often each guest was asked about so far.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Notes(task="drop"))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Dropping bets on the future. [H2O](https://arxiv.org/abs/2306.14048) keeps the newest and the most looked-at notes, and [SnapKV](https://arxiv.org/abs/2404.14469) those the end of the prompt looks at. [StreamingLLM](https://arxiv.org/abs/2309.17453) found that a few of the very first notes must stay, whatever they say, because models park unused attention there.

    A [2026 study](https://arxiv.org/abs/2609.03430) is sobering. For long reasoning, keeping the prompt and dropping the rest **at random** matched the cleverest rules, since models repeat what they still need. But a passcode mentioned once was found 0% of the time, against 84% for the best rule.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. Shorter numbers: 16 bits down to 4 or 2

    The notes that remain are lists of 16-bit numbers. Round them to a few levels, and store only the level and a shared **scale**. Drag the numbers to see what goes wrong.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Round())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Two facts explain the picture. First, how large can the damage be?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"s = \frac{\max_i |k_i|}{2^{\,b-1} - 1}",
                "The step between levels. It is set by the largest number and the bits b.",
            ),
            (
                r"|k_i - \hat k_i| \le \frac{s}{2}",
                "Rounding moves each number at most half a step.",
            ),
            (
                r"|q \cdot k - q \cdot \hat k| = \Big| \sum_i q_i (k_i - \hat k_i) \Big| \le \frac{s}{2} \sum_i |q_i|",
                "So a score changes by at most this much. Attention only goes wrong if that reorders the notes.",
            ),
            (
                r"b \to b + 1: \quad s \to \text{about } \frac{s}{2}",
                "Each extra bit roughly halves the damage. One large number makes it worse for all.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Second, why is rotating allowed?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"R^\top R = I",
                "A rotation R keeps lengths and angles. Undoing it is the same as transposing it.",
            ),
            (
                r"(R q) \cdot (R k) = q^\top R^\top R\, k = q \cdot k",
                "So if both query and key are rotated, every score stays the same.",
            ),
            (
                r"k = (a, 0, \dots, 0) \;\to\; R k = \Big( \frac{\pm a}{\sqrt d}, \dots, \frac{\pm a}{\sqrt d} \Big)",
                "The mixing rotation above spreads a lone large number evenly over all d places.",
            ),
            (
                r"\max_i |k_i|: \quad a \;\to\; \frac{a}{\sqrt d}",
                "The largest number shrinks, and the step with it. With d = 16 it is 4 times finer.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Now round the hotel layer's real notes. Watch what *one scale per column* does at 3 bits.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Notes(task="round"))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The same thing happens in large models, where a few columns of the **keys** are always large. [KIVI](https://arxiv.org/abs/2402.02750) tried every combination on Llama 2 13B:

    | Bits | Keys share a scale along | Values share a scale along | Score (CoQA) |
    | ---: | :--- | :--- | ---: |
    | 16 | – | – | 66.4 |
    | 4 | the note | the note | 66.5 |
    | 2 | the note | the note | 52.9 |
    | 2 | **the column** | **the note** | **63.5** |
    | 2 | the note | the column | 2.8 |

    [KVQuant](https://arxiv.org/abs/2401.18079) adds uneven levels and stores outliers separately. [QuaRot](https://arxiv.org/abs/2404.00456) and [TurboQuant](https://arxiv.org/abs/2504.19874) rotate first. DeepSeek-V4.1 instead **trains with the rounding switched on**, so the model learns to live with it: 4 bits per number, and one scale for every 16.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. Store once, and store it elsewhere

    Sections 2 to 4 shrink one conversation's cache. But thousands of conversations start with the same instructions, so why keep the same notes twice? Change words in the second request.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Prefix())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Why must the *beginning* match? Why not reuse any sentence that appears in both?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\text{note}_j = F(x_1, x_2, \dots, x_j)",
                "A word's note depends on that word and on everything before it, but on nothing after it.",
            ),
            (
                r"x_{1 \dots j} = y_{1 \dots j} \Rightarrow \text{same note}_j",
                "Equal beginnings give equal notes. Reusing them changes nothing.",
            ),
            (
                r"x_{1 \dots j}, y_{1 \dots j} \text{ differ} \Rightarrow \text{no promise}",
                "After the first change, notes may differ even for identical words.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    None of these tricks touch the model, and most leave its answers unchanged:

    | Trick | How it works | Reported effect |
    | :--- | :--- | :--- |
    | **Small blocks** ([vLLM](https://arxiv.org/abs/2309.06180)) | memory is handed out in small pieces as a text grows, not reserved in advance | earlier systems used only 20–38% of the reserved memory for real notes; 2–4 times more requests served |
    | **Prefix sharing** ([SGLang](https://arxiv.org/abs/2312.07104)) | a tree of all stored beginnings finds the longest match | up to 6.4 times more work done, on tasks that share a lot |
    | **Cheaper storage** ([Mooncake](https://arxiv.org/abs/2407.00079), DeepSeek) | notes move to ordinary memory or disk between requests | DeepSeek keeps them for at least 72 hours |
    | **Packing for travel** ([CacheGen](https://arxiv.org/abs/2310.07240), [KVTC](https://arxiv.org/abs/2511.01815)) | notes are compressed like a video or picture file while stored or sent | up to 20 times smaller (KVTC), with small rounding losses |
    | **Redo a little** (DeepSeek-V4.1) | window notes aren't stored on disk; the last 128 words are simply read again | with its smaller notes, 1/8 of V4-Flash's disk space; the result is approximate |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Putting it together: DeepSeek's 890 bytes

    Sections 2, 3 and 4 act on different factors of the formula, so their savings **multiply**. Pull the levers of DeepSeek-V4.1-Flash one by one.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Levers())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The [report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) gives the parts and the total; I put the sum together from the published settings, and it matches. The window notes come on top, at a fixed size that doesn't grow with the text.

    V4.1, a larger model, also scores better than V4-Flash on nearly all of DeepSeek's tests. That shows a small cache *allows* a strong model, not that it causes one. DeepSeek itself warns of possible slips in untested cases.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Compare real models

    Each bar is computed from the model's published settings, with 16-bit numbers except for V4.1. Make the text longer and watch the ranking change.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Models())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Left out of the bars: the fixed-size tables of linear layers, and V4.1's window notes. Gemma 4's larger models can also [store key and value as one](https://arxiv.org/abs/2611.23035), because one is nearly a copy of the other.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Every trick on one page

    | Trick | Factor it shrinks | Typical saving | Needs training? | Main risk |
    | :--- | :--- | :--- | :--- | :--- |
    | GQA, MQA | numbers per note | as many times as heads share a note | yes | some quality |
    | MLA | numbers per note | up to 57 times | yes | more complex code |
    | One list as key and value (Gemma 4) | numbers per note | up to 37.5% | yes | less freedom |
    | Sliding windows | words | up to the share of window layers | yes | far details |
    | Linear and state-space layers | words | usually 75% and more | yes | exact recall |
    | Merging words | words | 2–128 times | yes | blended details |
    | Sharing between layers | layers | 2–10 times | yes | less varied notes |
    | Dropping notes (H2O, SnapKV, random) | words | 2–5 times | no | facts mentioned once |
    | [Learning what to merge](https://arxiv.org/abs/2403.09636) or [to load](https://arxiv.org/abs/2606.09079) | words | 4–7 times | yes | wrong guesses |
    | [Compaction](https://arxiv.org/abs/2602.16284) into fewer, new notes | words | up to 50 times | no | extra work, lost details |
    | Rounding to 8 or 4 bits | bytes per number | 2–4 times | no | small |
    | Rounding to 2 or 3 bits | bytes per number | 5–8 times | helps | outliers |
    | Blocks, prefix sharing | copies, waste | depends on the traffic | no | none for the answers |
    | Disk and ordinary memory | place, not size | – | no | waiting time |

    **For your own server:** start with blocks and prefix sharing, which don't change the answers. Then try 8 bits, then 4. Drop notes only as a last resort.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Your turn: compute a cache

    This version ignores windows. Fix it so that all four tests pass.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def cache_bytes(tokens, full_layers, window_layers, window, numbers):
            # numbers: how many numbers one layer keeps per token, 2 bytes each
            layers = full_layers + window_layers
            return tokens * layers * numbers * 2
        """).strip(),
        language="python",
        min_height=110,
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _tests = [
        ("DeepSeek-V3, 1 token", (1, 61, 0, 0, 576), 70272),
        ("gpt-oss-120b, 100 tokens (window not full yet)", (100, 18, 18, 128, 1024), 7372800),
        ("gpt-oss-120b, 100,000 tokens", (100000, 18, 18, 128, 1024), 3691118592),
        ("Mistral 7B v0.1, 1,000,000 tokens", (1000000, 0, 32, 4096, 2048), 536870912),
    ]
    try:
        _out = run_reader_code(editor.value, "cache_bytes", [t[1] for t in _tests])
        _good = [o == t[2] for o, t in zip(_out, _tests)]
        _lines = [
            f"- {'✅' if ok else '❌'} {t[0]}: got {o:,}, expected {t[2]:,}"
            if isinstance(o, (int, float))
            else f"- ❌ {t[0]}: got {o!r}, expected {t[2]:,}"
            for ok, o, t in zip(_good, _out, _tests)
        ]
        _end = (
            "**That formula covers most open models.**"
            if all(_good)
            else "Hint: how many words does a window layer keep when the text is shorter than the window?"
        )
        _view = mo.callout(
            mo.md("\n".join(_lines) + "\n\n" + _end), kind="success" if all(_good) else "warn"
        )
    except Exception as _error:  # noqa: BLE001
        _view = mo.callout(mo.md(f"**{type(_error).__name__}:** {_error}"), kind="danger")
    _view  # noqa: B018
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Take it with you

    `kv_cache.py` (PyTorch) holds both kinds of layer and repeats section 2's comparison in about a minute on a laptop processor. Single runs vary, especially for MQA.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Latent (MLA)": mo.md(
                        f"```python\n{part('class Latent', 'NAMES, FACTS')}\n```"
                    ),
                    "Shared heads (GQA, MQA)": mo.md(
                        f"```python\n{part('class SharedHeads', 'class Latent')}\n```"
                    ),
                    "Cache size": mo.md(
                        f"```python\n{part('def cache_bytes', 'class SharedHeads')}\n```"
                    ),
                }
            ),
            mo.download(KV.encode(), filename="kv_cache.py", label="Download kv_cache.py"),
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
                "A latent can replace 128 keys and values",
                "One full layer in four saves up to 75%",
                "One large number spoils the rounding of others",
                "Changing the first word loses the whole stored prefix",
                "Dropping notes can fail long after it is done",
            ],
            right=[
                "Every later note depends on it",
                "The scale must stretch to reach it",
                "They were all computed from the same short list",
                "Nobody knows yet what will be asked",
                "Windows stop growing, so only the rest counts",
            ],
            correct_matches={0: 2, 1: 4, 2: 1, 3: 0, 4: 3},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** how these layers are programmed on graphics cards, how caches are split over several cards, and how linear layers learn, which the lesson [Linear attention and test-time training](linear_attention_and_ttt.html) covers.
    """)
    return


if __name__ == "__main__":
    app.run()
