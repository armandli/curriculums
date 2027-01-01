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
# title = "Distributed hash tables: inside a distributed database"
# summary = "Drag machines around a hash ring, switch them off, add and retire them without losing a copy, find one wrong value with a hash tree, and delete data so that it doesn't come back as a zombie."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Distributed hash tables")

with app.setup:
    import random
    import sys
    from bisect import bisect_left
    from hashlib import md5
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: each machine has its own colour on the ring. For data,
    # green = newest or right, gold = old, red = wrong or lost, grey = off, empty or not looked at.
    USERS = ["mia", "leo", "zoe", "sam", "pia", "hana", "ron", "nora", "max", "fay", "jose", "tina", "yara", "noah", "kim", "ned", "jon", "val", "ruth", "ana", "carl", "oli", "ravi", "finn", "yan", "kai", "fred", "otto", "vic", "karl", "petra", "ben", "bea", "theo", "ali", "bob", "nina", "eva", "lia", "omar", "quy", "nia", "meg", "jane", "joy", "rosa", "uri", "ines", "adam", "xia", "ray", "lily", "luis", "will", "clara", "cal", "flo", "oscar", "sky", "amy"]
    CITIES = ["Rome", "Oslo", "Lima", "Cairo", "Paris", "Delhi", "Quito", "Seoul"]

    BASE = r"""
    const C = { good: "#1f9d6b", old: "#b57a00", bad: "#d64545", grey: "#8a8f98" };
    const M = { A: "#2f7fe0", B: "#8a5cc2", C: "#128a99", D: "#cf4fa0", E: "#a0694b", F: "#5b6b8c", G: "#7a7a22" };
    const el_ = (tag, cls = "", html = "") => { const d = document.createElement(tag); d.className = cls; d.innerHTML = html; return d; };
    const div = (cls, html) => el_("div", cls, html);
    const button = (text, act) => { const b = el_("button", "", text); b.addEventListener("click", act); return b; };
    const listen = (model, names, draw) => { names.forEach(n => model.on(`change:${n}`, draw)); draw(); return () => names.forEach(n => model.off(`change:${n}`, draw)); };
    const save = (model, values) => { Object.entries(values).forEach(([k, v]) => model.set(k, v)); model.save_changes(); };
    const choice = (list, act) => { const all = list.map(([v, t]) => [v, button(t, () => act(v))]); return [all.map(a => a[1]), now => all.forEach(([v, b]) => b.setAttribute("aria-pressed", v === now))]; };
    const slider = (model, key, label, min, max, step, say) => { const l = el_("label"), i = el_("input"), b = el_("b"); Object.assign(i, { type: "range", min, max, step }); i.setAttribute("aria-label", label); i.addEventListener("input", () => save(model, { [key]: +i.value })); l.append(label, i, b); return [l, () => { i.value = model.get(key); b.textContent = say(model.get(key)); }]; };
    const esc = t => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;");
    const svg = (w, h, inner) => `<svg viewBox="0 0 ${w} ${h}" style="width:100%;max-width:${w}px;display:block">${inner}</svg>`;
    const text = (x, y, t, more = "") => `<text x="${x}" y="${y}" text-anchor="middle" ${more}>${esc(t)}</text>`;
    const rect = (x, y, w, h, color, more = "") => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="${color}" stroke="${color}" ${more}/>`;
    const verdict = (kind, t) => (kind ? `<b style="color:${C[kind]}">${{ good: "✓", old: "!", bad: "✗" }[kind]}</b> ` : "") + t;
    """

    BASE_CSS = """
    .dh { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); max-width: 760px; }
    .dh button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .dh button[aria-pressed=true] { background: #8a8f9840; border-color: currentColor; }
    .dh button:disabled { opacity: .35; cursor: default; }
    .dh .bar { display: flex; flex-wrap: wrap; gap: 7px; margin: 6px 0; align-items: center; }
    .dh label { display: inline-flex; align-items: center; gap: 7px; margin-right: 14px; } .dh label b { min-width: 2.4em; font-variant-numeric: tabular-nums; }
    .dh input[type=range] { accent-color: #6b7280; width: 120px; }
    .dh .say { min-height: 2.9em; line-height: 1.45; margin: 8px 0; }
    .dh svg text { font: 13px system-ui, sans-serif; fill: currentColor; } .dh svg .b { font-weight: 700; } .dh svg .s { font-size: 12px; opacity: .8; }
    .dh svg [data-pick] { cursor: pointer; } .dh svg [data-drag] { cursor: grab; touch-action: none; }
    .dh svg [tabindex]:focus-visible { outline: 2px solid currentColor; outline-offset: 2px; }
    .dh .key { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; margin: 2px 0 6px; } .dh .key i { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }
    """

    RING_CODE = dedent('''
    from bisect import bisect_left
    from hashlib import md5

    def place(text):
        """A place on the ring: a fixed number from 0 up to 1."""
        return int.from_bytes(md5(text.encode()).digest()[:4]) / 2**32

    class Ring:
        def __init__(self, machines, tokens=16):
            self.points = sorted((place(f"{m}-{i}"), m) for m in machines for i in range(tokens))

        def owners(self, key, copies):
            """The machines that hold this key. The first one is the owner."""
            start = bisect_left(self.points, (place(key), ""))
            found = []
            for step in range(copies):
                machine = self.points[(start + step) % len(self.points)][1]
                found.append(machine)
            return found
    ''').strip()


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def place(text):
    """A place on the ring: a fixed number from 0 up to 1."""
    return int.from_bytes(md5(text.encode()).digest()[:4]) / 2**32


@app.function(hide_code=True)
def assign(machines, mode, tokens, moved):
    """Who holds each user? Returns the sorted ring points and {user: machine}."""
    if mode == "rest":
        return [], {u: machines[int(place(u) * 2**32) % len(machines)] for u in USERS}
    points = sorted(
        (moved[m] if tokens == 1 and m in moved else place(f"{m}-{i}"), m) for m in machines for i in range(tokens)
    )
    return points, {u: points[bisect_left(points, (place(u), "")) % len(points)][1] for u in USERS}


@app.class_definition(hide_code=True)
class RingMap(anywidget.AnyWidget):
    """60 users on a hash ring, and the machines that hold them."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("dh"), top = div("bar"), mid = div("bar"), pic = div(""), say = div("say"); box.append(top, mid, pic, say); el.append(box);
      const [ms, markMode] = choice([["rest", "Remainder"], ["ring", "Ring"]], v => save(model, { mode: v })), [ts, markTok] = choice([[1, "1 place per machine"], [4, "4 places"], [32, "32 places"]], v => save(model, { tokens: v }));
      top.append(...ms, el_("span", "", "&nbsp;"), ...ts);
      const add = button("+ Add a machine", () => { const n = [..."ABCDEFG"].find(c => !model.get("machines").includes(c)); if (n) save(model, { machines: model.get("machines") + n }); }), outs = div("bar"); outs.style.margin = 0; mid.append(add, outs);
      let drag = null, focus = null;
      const at = (a, r) => [170 + r * Math.sin(a * 2 * Math.PI), 165 - r * Math.cos(a * 2 * Math.PI)];
      const arc = (a, b, r) => { const d = ((b - a) % 1 + 1) % 1 || .9999, p = at(a, r), q = at(a + d, r); return `M${p} A${r} ${r} 0 ${d > .5 ? 1 : 0} 1 ${q}`; };
      const shift = (n, v) => save(model, { moved: { ...model.get("moved"), [n]: Math.round(((v % 1) + 1) % 1 * 1000) / 1000 } });
      pic.addEventListener("pointerdown", e => { const n = e.target.dataset?.drag; if (!n) return; drag = n; focus = n; pic.setPointerCapture(e.pointerId); e.preventDefault(); save(model, { grab: model.get("grab") + 1 }); });
      pic.addEventListener("pointermove", e => { if (!drag) return; const b = pic.querySelector("svg").getBoundingClientRect(), s = 720 / b.width; shift(drag, Math.atan2((e.clientX - b.left) * s - 170, 165 - (e.clientY - b.top) * s) / 2 / Math.PI); });
      ["pointerup", "pointercancel"].forEach(n => pic.addEventListener(n, () => { drag = null; }));
      pic.addEventListener("keydown", e => { const n = e.target.dataset?.drag, d = { ArrowLeft: -.02, ArrowRight: .02 }[e.key]; if (n && d) { e.preventDefault(); focus = n; const p = model.get("out").points.find(p => p[1] === n); save(model, { grab: model.get("grab") + 1 }); shift(n, p[0] + d); } });
      const draw = () => { const o = model.get("out"), ring = model.get("mode") === "ring", tok = model.get("tokens"), ns = [...model.get("machines")]; if (!o.keys) return; markMode(model.get("mode")); markTok(tok); ts.forEach(b => b.disabled = !ring); add.disabled = ns.length > 6;
        outs.innerHTML = ""; ns.forEach(n => { const b = button(`✕ ${n}`, () => save(model, { machines: ns.filter(m => m !== n).join("") })); b.setAttribute("aria-label", `Remove machine ${n}`); b.style.borderColor = M[n]; b.disabled = ns.length < 3; outs.append(b); });
        let g = ring ? "" : `<circle cx="170" cy="165" r="108" fill="none" stroke="${C.grey}" stroke-opacity=".4" stroke-width="14"/>`;
        o.points.forEach(([a, n], i) => g += `<path d="${arc(o.points[(i || o.points.length) - 1][0], a, 108)}" fill="none" stroke="${M[n]}" stroke-width="14" stroke-opacity=".75"/>`);
        o.keys.forEach(([a, n, hop, name]) => { const [x, y] = at(a, hop ? 142 : 132); g += `<circle cx="${x}" cy="${y}" r="${hop ? 6 : 4}" fill="${M[n]}" ${hop ? 'stroke="currentColor" stroke-width="2"' : ""}><title>${name}: machine ${n}</title></circle>`; });
        if (ring && tok === 1) o.points.forEach(([a, n]) => { const [x, y] = at(a, 108); g += `<circle cx="${x}" cy="${y}" r="15" fill="${M[n]}" stroke="light-dark(#fff,#181c1a)" stroke-width="2" data-drag="${n}" tabindex="0" role="slider" aria-label="Place of machine ${n}" aria-valuenow="${Math.round(a * 100)}"/><text x="${x}" y="${y + 5}" text-anchor="middle" class="b" style="fill:#fff;pointer-events:none">${n}</text>`; });
        else if (ring) o.points.forEach(([a]) => { const [x, y] = at(a, 101), [u, v] = at(a, 115); g += `<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="light-dark(#fff,#181c1a)" stroke-width="1.5"/>`; });
        g += text(170, 160, ring ? "clockwise ↻" : "the ring isn't used", 'class="s"') + text(170, 178, `${o.keys.length} users`, 'class="s"');
        const step = Math.min(38, 250 / ns.length), fx = 396 + 60 / ns.length * 6.2; g += `<text x="376" y="26" class="b">Users on each machine</text>`; ns.forEach((n, i) => { const k = o.share[n], y = 42 + i * step; g += `<text x="376" y="${y + 17}" class="b">${n}</text>` + rect(396, y + 2, Math.max(2, k * 6.2), 20, M[n], 'fill-opacity=".75"') + `<text x="${8 + (396 + k * 6.2 < fx + 2 && 396 + k * 6.2 > fx - 26 ? fx : 396 + k * 6.2)}" y="${y + 17}">${k}</text>`; });
        g += `<line x1="${fx}" x2="${fx}" y1="36" y2="${44 + ns.length * step}" stroke="currentColor" stroke-dasharray="3 3"/><text x="${fx}" y="${60 + ns.length * step}" text-anchor="middle" class="s">equal share</text>`;
        pic.innerHTML = svg(720, 332, g); if (focus && !drag) pic.querySelector(`[data-drag="${focus}"]`)?.focus({ preventScroll: true }); say.innerHTML = o.say; };
      return listen(model, ["out"], draw);
    } };
    """
    )
    _css = BASE_CSS
    machines = traitlets.Unicode("ABCD").tag(sync=True)
    mode = traitlets.Unicode("rest").tag(sync=True)
    tokens = traitlets.Int(1).tag(sync=True)
    moved = traitlets.Dict({}).tag(sync=True)
    grab = traitlets.Int(0).tag(sync=True)
    out = traitlets.Dict({}).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self._run(None)

    @traitlets.observe("machines", "mode", "tokens", "moved", "grab")
    def _run(self, change):
        name = change["name"] if change else None
        points, now = assign(self.machines, self.mode, self.tokens, self.moved)
        if name == "machines":
            self._from, old = self._last, change["old"]
            new = set(self.machines) - set(old)
            self._event = f"Machine {new.pop()} joined" if new else f"Machine {(set(old) - set(self.machines)).pop()} left"
        elif name != "moved":
            self._from, self._event = now, ""
        else:
            self._event = "You moved a machine"
        self._last = now
        hops = [u for u in USERS if self._from[u] != now[u]]
        share = {m: sum(v == m for v in now.values()) for m in self.machines}
        if self._event:
            say = f"<b>{self._event}: {len(hops)} of {len(USERS)} users must move</b> (large dots). " + (
                "Almost everything is copied from machine to machine, because the remainder changed."
                if self.mode == "rest" and len(hops) > 24
                else f"Only one piece of the ring has a new owner. A fair share would be {60 // len(self.machines)} users, but with one place each, it is pure luck."
                if self.mode == "ring" and self.tokens == 1
                else "The pieces are small and come from many machines, so the work is shared."
                if self.mode == "ring"
                else ""
            )
        elif self.mode == "rest":
            say = f"Machine number = hash ÷ {len(self.machines)}, keep the remainder. The shares are about fair. <b>Now add a machine.</b>"
        elif self.tokens == 1:
            say = "Each user belongs to the next machine clockwise. <b>Add a machine, or drag a letter</b> around the ring."
        else:
            say = "Each machine stands at many places, so its many small pieces add up to a fairer share."
        self.out = {
            "points": [[a, m] for a, m in points],
            "keys": [[place(u), now[u], u in hops, u] for u in USERS],
            "share": share,
            "say": say,
        }


@app.function(hide_code=True)
def quorum(copies, w, r, off):
    """The unluckiest case: the write reaches the first machines that are on, the read asks the last ones."""
    up = [i for i in range(copies) if i not in off]
    wrote = up[:w] if len(up) >= w else []
    asked = up[len(up) - r :] if len(up) >= r else []
    both = [i for i in asked if i in wrote]
    if not wrote:
        kind, say = "bad", f"The write needs {w} machines, but only {len(up)} are on. It is refused, so nobody believes it was saved."
        if asked:
            say += " Reading still works."
    elif not asked:
        kind, say = "bad", f"The write is saved, but a read needs {r} machines and only {len(up)} are on."
    elif both:
        kind, say = "good", f"Even in this unlucky case, machine {both[0] + 1} is in both groups. The reader compares versions and takes the newest: Oslo."
    else:
        kind, say = "bad", "The reader asked only machines that haven't heard of the move yet. It gets the old city, Rome."
    if wrote:
        say += f" When the user saw “saved”, {w} cop{'y' if w == 1 else 'ies'} existed" + (", so one broken disk can lose it." if w == 1 else f": {w - 1} may break.")
    return {"wrote": wrote, "asked": asked, "kind": kind, "say": say}


@app.class_definition(hide_code=True)
class Quorum(anywidget.AnyWidget):
    """Write to W copies, read from R copies."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("dh"), bar = div("bar"), pic = div(""), say = div("say"); box.append(bar, pic, say); el.append(box);
      const n = v => String(v), ks = [slider(model, "copies", "N copies", 1, 5, 1, n), slider(model, "w", "W must save", 1, 5, 1, n), slider(model, "r", "R are asked", 1, 5, 1, n)]; bar.append(...ks.map(k => k[0]));
      const flip = e => { const i = e.target.closest("[data-pick]")?.dataset.pick; if (i === undefined) return; const k = +i, off = model.get("off"); save(model, { off: off.includes(k) ? off.filter(x => x !== k) : [...off, k] }); };
      pic.addEventListener("click", flip); pic.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flip(e); } });
      const draw = () => { const o = model.get("out"), N = model.get("copies"), off = model.get("off"); if (!o.say) return; ks.forEach(k => k[1]()); let g = ""; const X = i => 360 + (i - (N - 1) / 2) * 130;
        for (let i = 0; i < N; i++) { const down = off.includes(i), fresh = o.wrote.includes(i), c = down ? C.grey : fresh ? C.good : C.old; g += `<g data-pick="${i}" tabindex="0" role="button" aria-label="Machine ${i + 1}, ${down ? "off" : "on"}">` + rect(X(i) - 52, 62, 104, 66, c, `fill-opacity="${down ? .08 : .25}" stroke-width="2" ${down ? 'stroke-dasharray="5 4"' : ""}`) + text(X(i), 86, `machine ${i + 1}`, 'class="s"') + text(X(i), 110, down ? "off" : fresh ? "Oslo (new)" : "Rome (old)", 'class="b"') + `</g>`; }
        const group = (set, y, c, label, tip) => { if (!set.length) { g += text(360, y + 5, label + ": refused", `class="b" style="fill:${C.bad}"`); return; } const a = X(set[0]) - 58, b = X(set.at(-1)) + 58; g += `<path d="M${a} ${y + tip} V${y} H${b} V${y + tip}" fill="none" stroke="${c}" stroke-width="2.5"/>` + text((a + b) / 2, tip > 0 ? y - 8 : y + 18, label, 'class="b"'); };
        group(o.wrote, 44, C.good, "the write is saved here", 10); group(o.asked, 148, "currentColor", "the read asks here", -10); pic.innerHTML = svg(720, 176, g); say.innerHTML = verdict(o.kind, o.say); };
      return listen(model, ["out"], draw);
    } };
    """
    )
    _css = BASE_CSS
    copies = traitlets.Int(3).tag(sync=True)
    w = traitlets.Int(1).tag(sync=True)
    r = traitlets.Int(1).tag(sync=True)
    off = traitlets.List([]).tag(sync=True)
    out = traitlets.Dict({}).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self._run()

    @traitlets.observe("copies", "w", "r", "off")
    def _run(self, change=None):
        self.w, self.r = min(self.w, self.copies), min(self.r, self.copies)
        self.out = quorum(self.copies, self.w, self.r, self.off)


@app.function(hide_code=True)
def handover(scene, done):
    """Ranges of the ring (columns), machines (rows), and the steps taken so far."""
    before, after, ends = {
        "add": ("ABCD", "AEBCD", "AEBCD"),
        "retire": ("ABCDE", "ACDE", "ABCDE"),
        "dead": ("ABCDE", "ACDE", "ABCDE"),
    }[scene]

    def holders(machines):
        sets = []
        for i in range(len(ends)):
            walk = [ends[(i + k) % len(ends)] for k in range(len(ends))]
            sets.append([m for m in walk if m in machines][:3])
        return sets

    old, new = holders(before), holders(after)
    gone = "B" if scene == "dead" else ""
    has = {(m, i) for i, ms in enumerate(old) for m in ms if m != gone}
    asked, say, kind = old, "", ""
    for step in done:
        if step == "copy":
            has |= {(m, i) for i, ms in enumerate(new) for m in ms}
        elif step == "switch":
            asked = new
        elif scene == "retire":
            gone = "B"
            has = {(m, i) for m, i in has if m != "B"}
        else:
            has -= {(m, i) for i, ms in enumerate(old) for m in ms if m not in new[i]}
    count = [sum((m, i) in has for m in before + "E") - (("E", i) in has and "E" in before) for i in range(len(ends))]
    empty = sorted({m for i, ms in enumerate(asked) for m in ms if (m, i) not in has and m != gone})
    dead = gone and any(gone in ms for ms in asked)
    total = 2 if scene == "dead" else 3
    if empty:
        kind, say = "bad", f"{' and '.join(empty)} get{'s' if len(empty) == 1 else ''} questions about data that {'it does' if len(empty) == 1 else 'they do'}n't have, and may answer “no such user”."
    elif min(count) < 3:
        kind, say = "bad", "Some data has only 2 copies left. One more failure could be serious."
        if scene == "dead" and not done:
            say = "B has died. Three pieces of data have only 2 copies left, so hurry: make new ones from the copies that remain."
    elif dead:
        kind, say = "old", "Every piece has 3 copies again, but requests still go to B, which doesn't answer."
    elif len(done) == total:
        kind, say = "good", "Done. Every piece has exactly 3 copies, and nobody noticed."
    elif scene == "add" and len(done) == 2:
        kind, say = "old", "All is safe, but some data now exists 4 times. The old copies only waste space."
    elif done:
        kind, say = "good", "Safe: every piece has at least 3 copies, and everyone who is asked has the data."
    else:
        say = {"add": "E has joined at a place between A and B. It is still empty.", "retire": "B is old and should go. It is still working."}[scene]
    return {
        "rows": sorted(set(before + after)),
        "ends": list(ends),
        "has": [[m, i] for m, i in sorted(has)],
        "asked": [[m, i] for i, ms in enumerate(asked) for m in ms],
        "count": count,
        "off": gone,
        "kind": kind,
        "say": say,
    }


@app.class_definition(hide_code=True)
class Handover(anywidget.AnyWidget):
    """Add, retire or replace a machine. The reader chooses the order of the steps."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("dh"), top = div("bar"), pic = div(""), say = div("say"), bar = div("bar"); box.append(top, pic, say, bar); el.append(box);
      const [bs, mark] = choice([["add", "Add machine E"], ["retire", "Retire machine B"], ["dead", "Machine B dies"]], v => save(model, { scene: v, done: [] })); top.append(...bs);
      const names = { add: { copy: "Copy data to E", switch: "Send requests to E", clean: "Erase old copies" }, retire: { copy: "Copy B's data to others", switch: "Stop sending requests to B", clean: "Turn B off" }, dead: { copy: "Make new copies", switch: "Stop sending requests to B" } };
      const draw = () => { const o = model.get("out"), scene = model.get("scene"), done = model.get("done"); if (!o.rows) return; mark(scene); let g = ""; const W = 104, X = i => 96 + i * W, Y = j => 34 + j * 34, n = o.rows.length, has = (m, i) => o.has.some(h => h[0] === m && h[1] === i), ask = (m, i) => o.asked.some(h => h[0] === m && h[1] === i);
        o.ends.forEach((e, i) => g += text(X(i) + 48, 22, `piece ${i + 1}`, 'class="s"')); o.rows.forEach((m, j) => { const off = o.off === m; g += `<text x="6" y="${Y(j) + 19}" class="b" style="fill:${off ? C.grey : M[m]}">${m}${off ? " (off)" : ""}</text>`;
          o.ends.forEach((e, i) => { const h = has(m, i), a = ask(m, i); g += `<rect x="${X(i)}" y="${Y(j)}" width="96" height="27" rx="5" fill="${h ? M[m] : "none"}" fill-opacity=".45" stroke="${C.grey}" stroke-opacity=".35"/>`; if (a) g += `<circle cx="${X(i) + 48}" cy="${Y(j) + 13.5}" r="5.5" fill="${h ? "currentColor" : C.bad}"/>`; }); });
        g += `<text x="6" y="${Y(n) + 18}" class="s">copies</text>`; o.count.forEach((c, i) => g += text(X(i) + 48, Y(n) + 18, c + (c < 3 ? " ✗" : ""), `class="b" style="fill:${c < 3 ? C.bad : c > 3 ? C.old : C.good}"`)); pic.innerHTML = svg(624, Y(n) + 28, g) + `<div class="key"><span><i style="background:${C.grey}"></i>filled: has the data</span><span>● gets the requests</span><span style="color:${C.bad}">● gets requests, but has nothing</span></div>`;
        bar.innerHTML = ""; Object.entries(names[scene]).forEach(([k, t]) => { const b = button((done.includes(k) ? `${done.indexOf(k) + 1}. ` : "") + t, () => save(model, { done: [...done, k] })); b.disabled = done.includes(k); bar.append(b); }); const z = button("Start again", () => save(model, { done: [] })); z.disabled = !done.length; bar.append(z); say.innerHTML = verdict(o.kind, o.say); };
      return listen(model, ["out"], draw);
    } };
    """
    )
    _css = BASE_CSS
    scene = traitlets.Unicode("add").tag(sync=True)
    done = traitlets.List(["switch"]).tag(sync=True)
    out = traitlets.Dict({}).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self._run()

    @traitlets.observe("scene", "done")
    def _run(self, change=None):
        self.out = handover(self.scene, self.done)


@app.function(hide_code=True)
def gossip(n, seed):
    """Each second, every machine calls a random other one, and the two share what they know."""
    rng, knows, rounds = random.Random(seed), {0}, []
    while len(knows) < n:
        calls = []
        for i in range(n):
            j = rng.randrange(n - 1)
            calls.append([i, j + (j >= i)])
        useful = [c for c in calls if (c[0] in knows) != (c[1] in knows)]
        knows = knows | {i for c in useful for i in c}
        rounds.append({"calls": useful, "knows": sorted(knows)})
    return rounds


@app.class_definition(hide_code=True)
class Gossip(anywidget.AnyWidget):
    """News spreads through 24 machines without a leader."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("dh"), bar = div("bar"), pic = div(""), say = div(""); box.append(pic, say, bar); el.append(box); say.style.margin = "4px 0";
      const go = button("One second later ▶", () => save(model, { step: model.get("step") + 1 })), again = button("Try again with other calls", () => save(model, { seed: model.get("seed") + 1, step: 0 })); bar.append(go, again);
      const draw = () => { const R = model.get("rounds"), s = Math.min(model.get("step"), R.length), now = s ? R[s - 1] : { calls: [], knows: [0] }; go.disabled = s >= R.length; const n = 24, at = i => [360 + 300 * Math.sin(i / n * 2 * Math.PI), 92 - 74 * Math.cos(i / n * 2 * Math.PI)]; let g = "";
        now.calls.forEach(([a, b]) => { const p = at(a), q = at(b); g += `<line x1="${p[0]}" y1="${p[1]}" x2="${q[0]}" y2="${q[1]}" stroke="${C.good}" stroke-opacity=".55" stroke-width="2"/>`; });
        for (let i = 0; i < n; i++) { const [x, y] = at(i), k = now.knows.includes(i); g += `<circle cx="${x}" cy="${y}" r="10" fill="${k ? C.good : C.grey}" fill-opacity="${k ? 1 : .35}"/>`; } g += text(360, 97, `${now.knows.length} of ${n} know`, 'class="b" style="paint-order:stroke;stroke:light-dark(#fff,#181c1a);stroke-width:5px"'); pic.innerHTML = svg(720, 184, g);
        say.innerHTML = s ? `<b>After ${s} second${s > 1 ? "s" : ""}.</b> ` + (s >= R.length ? "Everybody knows that E has joined, and nobody was in charge." : "Lines are calls in which one side learned the news.") : "One machine knows that E has joined."; };
      return listen(model, ["rounds", "step"], draw);
    } };
    """
    )
    _css = BASE_CSS
    seed = traitlets.Int(3).tag(sync=True)
    step = traitlets.Int(2).tag(sync=True)
    rounds = traitlets.List([]).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self._run()

    @traitlets.observe("seed")
    def _run(self, change=None):
        self.rounds = gossip(24, self.seed)


@app.function(hide_code=True)
def compare_trees(changed):
    """Two copies of 8 entries. Walk down both hash trees, but only where the hashes differ."""
    short = lambda text: md5(text.encode()).hexdigest()[:4]
    right = [CITIES[(i + 1) % 8] if i in changed else c for i, c in enumerate(CITIES)]
    trees = []
    for values in (CITIES, right):
        levels = [[short(f"{USERS[i]}={v}") for i, v in enumerate(values)]]
        while len(levels[0]) > 1:
            levels.insert(0, [short(a + b) for a, b in zip(levels[0][::2], levels[0][1::2])])
        trees.append(levels)
    nodes, todo = {}, [(0, 0)]
    while todo:
        level, i = todo.pop()
        same = trees[0][level][i] == trees[1][level][i]
        nodes[level, i] = same
        if not same and level < 3:
            todo += [(level + 1, 2 * i), (level + 1, 2 * i + 1)]
    return {
        "nodes": [
            [level, i, trees[0][level][i], trees[1][level][i], {True: "same", False: "differs"}.get(nodes.get((level, i)), "")]
            for level in range(4)
            for i in range(2**level)
        ],
        "values": [[USERS[i], a, b] for i, (a, b) in enumerate(zip(CITIES, right))],
        "compared": len(nodes),
        "sent": len(changed),
    }


@app.class_definition(hide_code=True)
class HashTree(anywidget.AnyWidget):
    """Find the differences between two copies by comparing few hashes."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("dh"), pic = div(""), say = div("say"), bar = div("bar"); box.append(pic, say, bar); el.append(box); bar.append(button("Repair the right copy", () => save(model, { changed: [] })), button("Change everything", () => save(model, { changed: [0, 1, 2, 3, 4, 5, 6, 7] })));
      const flip = e => { const i = e.target.closest("[data-pick]")?.dataset.pick; if (i === undefined) return; const k = +i, c = model.get("changed"); save(model, { changed: c.includes(k) ? c.filter(x => x !== k) : [...c, k].sort() }); };
      pic.addEventListener("click", flip); pic.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flip(e); } });
      const draw = () => { const o = model.get("out"); if (!o.nodes) return; let g = ""; const X = (l, i) => 90 * (i + .5) * 2 ** (3 - l), Y = l => 8 + l * 58, col = { same: C.good, differs: C.bad, "": C.grey };
        o.nodes.forEach(([l, i, a, b, s]) => { if (l) g += `<line x1="${X(l, i)}" y1="${Y(l)}" x2="${X(l - 1, i >> 1)}" y2="${Y(l - 1) + 38}" stroke="${col[s]}" stroke-width="${s ? 2.5 : 1}" stroke-opacity="${s ? 1 : .5}"/>`; });
        o.nodes.forEach(([l, i, a, b, s]) => { const mono = 'style="font:12px ui-monospace,monospace"'; g += `<g opacity="${s ? 1 : .45}">` + rect(X(l, i) - 41, Y(l), 82, 38, col[s], `fill-opacity=".18" stroke-width="${s ? 2 : 1}"`) + text(X(l, i) - 20, Y(l) + 23, a, mono) + text(X(l, i) + 20, Y(l) + 23, b, mono) + `</g>`; });
        o.values.forEach(([u, a, b], i) => { const x = X(3, i), d = a !== b; g += text(x, 236, u, 'class="b"') + text(x, 254, a) + `<g data-pick="${i}" tabindex="0" role="button" aria-label="Change ${u} on the right copy">` + rect(x - 36, 262, 72, 26, d ? C.bad : C.grey, 'fill-opacity=".15"') + text(x, 280, b, d ? 'class="b"' : "") + `</g>`; });
        pic.innerHTML = svg(720, 292, g); say.innerHTML = o.sent ? `<b>${o.compared} hashes compared, ${o.sent} of 8 values sent.</b> ` + (o.sent === 8 ? "If everything differs, the tree doesn't help." : "Wherever two hashes are equal, everything below is equal and is skipped (pale).") : "<b>1 hash compared, nothing sent.</b> The top hashes are equal, so the two copies are equal."; };
      return listen(model, ["out"], draw);
    } };
    """
    )
    _css = BASE_CSS
    changed = traitlets.List([5]).tag(sync=True)
    out = traitlets.Dict({}).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self._run()

    @traitlets.observe("changed")
    def _run(self, change=None):
        self.out = compare_trees(self.changed)


@app.function(hide_code=True)
def versions(skew, seen):
    """Mia writes Rome at 10:00 on machine A, then Oslo at 10:05 on machine B, whose clock may be wrong."""
    clock = lambda m: f"{10 + m // 60}:{m % 60:02d}"
    stamp = 5 + skew
    winner = "Oslo" if stamp > 0 else "Rome" if stamp < 0 else "one of them, by a fixed rule"
    time = f"10:00 against {clock(stamp)}: <b>keep {winner}</b>. "
    if seen:
        ok = stamp > 0
        time += "Right." if ok else "Wrong: the newer city is lost, without any warning."
        count = "B:1 was added on top of A:1, so Oslo replaces Rome. <b>Keep Oslo.</b> Right, whatever the clocks say."
    else:
        ok = False
        time += "The other one is lost, without any warning."
        count = "Neither counter list contains the other, so nobody saw both. <b>Keep both, and ask the app.</b>"
    return {"stamp": clock(stamp), "minute": stamp, "ok": ok, "time": time, "count": count, "tags": ["A:1", "A:1, B:1" if seen else "B:1"]}


@app.class_definition(hide_code=True)
class Versions(anywidget.AnyWidget):
    """Which of two writes is newer?"""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("dh"), bar = div("bar"), pic = div(""), say = div(""); box.append(bar, pic, say); el.append(box);
      const [bs, mark] = choice([[true, "B had seen Rome first"], [false, "B knew nothing of Rome"]], v => save(model, { seen: v })), k = slider(model, "skew", "B's clock is wrong by", -15, 15, 1, v => `${v > 0 ? "+" : ""}${v} min`); bar.append(...bs, k[0]);
      const draw = () => { const o = model.get("out"); if (!o.time) return; const seen = model.get("seen"); mark(seen); k[1](); const X = m => 260 + m * 15; let g = "";
        [["A", 42, 0, "Rome", "10:00"], ["B", 112, 5, "Oslo", o.stamp]].forEach(([m, y, t, v, s], i) => { g += `<text x="6" y="${y + 5}" class="b" style="fill:${M[m]}">machine ${m}</text><line x1="90" x2="640" y1="${y}" y2="${y}" stroke="${C.grey}" stroke-opacity=".5"/>`; if (i) g += `<line x1="${X(t)}" x2="${X(o.minute)}" y1="${y}" y2="${y}" stroke="${C.old}" stroke-width="3" stroke-dasharray="4 4"/><path d="M${X(o.minute)} ${y - 9} v18" stroke="${C.old}" stroke-width="4"/>` + text(X(o.minute), y + 46, `B's clock says ${s}`, 'class="s"'); g += rect(X(t) - 27, y - 15, 54, 30, "light-dark(#fff,#181c1a)") + rect(X(t) - 27, y - 15, 54, 30, M[m], 'fill-opacity=".3" stroke-width="2"') + text(X(t), y + 5, v, 'class="b"'); });
        if (seen) g += `<path d="M${X(1)} 58 L${X(4)} 94" stroke="currentColor" stroke-width="2"/><path d="M${X(4) + 1} 97 l-8 -5 l7 -4z" fill="currentColor"/>`; g += text(X(0), 20, "10:00", 'class="s"') + text(X(5) + 62, 90, "really 10:05", 'class="s"'); pic.innerHTML = svg(660, 166, g);
        say.innerHTML = `<div style="margin:5px 0"><b style="color:${o.ok ? C.good : C.bad}">${o.ok ? "✓" : "✗"} Newest time wins.</b> ${o.time}</div><div style="margin:5px 0"><b style="color:${C.good}">✓ Counters</b> (Rome ${o.tags[0]}; Oslo ${o.tags[1]}). ${o.count}</div>`; };
      return listen(model, ["out"], draw);
    } };
    """
    )
    _css = BASE_CSS
    skew = traitlets.Int(-9).tag(sync=True)
    seen = traitlets.Bool(True).tag(sync=True)
    out = traitlets.Dict({}).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self._run()

    @traitlets.observe("skew", "seen")
    def _run(self, change=None):
        self.out = versions(self.skew, self.seen)


@app.function(hide_code=True)
def delete_story(mode, acts):
    """Three copies of one value. d = delete, r = repair, c = clean up, 0 1 2 = switch a machine on or off."""
    has, on, zombie, asked = ["Rome"] * 3, [True] * 3, False, False
    kind, say = "", "All three machines hold Mia's city. She wants to be forgotten."
    for act in acts:
        up = [i for i in range(3) if on[i]]
        kind = ""
        if act in "012":
            on[int(act)] = not on[int(act)]
            say = f"Machine {int(act) + 1} is {'back' if on[int(act)] else 'off: it hears nothing'}."
        elif not up:
            kind, say = "bad", "No machine is on, so nothing can happen."
        elif act == "d":
            asked, zombie = True, False
            for i in up:
                has[i] = "" if mode == "erase" else "†"
            say = f"{len(up)} machine{'s' if len(up) > 1 else ''} " + ("erased the value." if mode == "erase" else "replaced the value with a note: “deleted”.")
        elif act == "r":
            best = "†" if any(has[i] == "†" for i in up) else "Rome" if any(has[i] == "Rome" for i in up) else ""
            back = asked and best == "Rome" and any(has[i] != "Rome" for i in up)
            changed = any(has[i] != best for i in up)
            for i in up:
                has[i] = best
            zombie = zombie or back
            if back:
                kind, say = "bad", "The repair sees a value that some machines lack, and “helpfully” copies it. Mia's data is back: a <b>zombie</b>."
            elif best == "†" and changed:
                kind, say = "good", "“Deleted” is newer than Rome, so the repair spreads the note. The old value is gone."
            else:
                say = "The machines that are on agree already."
        else:
            if any(has[i] == "†" for i in up):
                for i in up:
                    has[i] = "" if has[i] == "†" else has[i]
                say = "The waiting time is over, and the notes are thrown away."
            else:
                say = "There are no notes to throw away."
    left = [i for i in range(3) if has[i] == "Rome"]
    if asked and not kind:
        if not any(has):
            kind, say = "good", say + " <b>Gone everywhere, and no space wasted.</b>"
        elif left and "†" not in has:
            kind, say = "bad", say + f" But machine {left[0] + 1} still has Rome, and nobody remembers the delete. <b>Repair now</b> and see."
        elif left:
            kind, say = "old", say + f" Machine {left[0] + 1} still has Rome."
    return {"has": has, "on": on, "kind": kind, "say": say, "look": "bad" if zombie else "old" if asked else "good"}


@app.class_definition(hide_code=True)
class DeleteStory(anywidget.AnyWidget):
    """Delete a value from three copies while a machine is off."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("dh"), top = div("bar"), pic = div(""), say = div("say"), bar = div("bar"), log = div(""); box.append(top, pic, say, bar, log); el.append(box); log.style.cssText = "font-size:12px;opacity:.85;min-height:1.4em";
      const [bs, mark] = choice([["erase", "Just erase"], ["note", "Leave a note (tombstone)"]], v => save(model, { mode: v })); top.append(...bs);
      const act = a => { if (model.get("acts").length < 24) save(model, { acts: model.get("acts") + a }); }, clean = button("Time is up: throw notes away", () => act("c")); bar.append(button("Delete Mia", () => act("d")), button("Repair", () => act("r")), clean, button("↶ Undo", () => save(model, { acts: model.get("acts").slice(0, -1) })), button("Start again", () => save(model, { acts: "" })));
      pic.addEventListener("click", e => { const i = e.target.closest("[data-pick]")?.dataset.pick; if (i !== undefined) act(i); }); pic.addEventListener("keydown", e => { const i = e.target.dataset?.pick; if (i !== undefined && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); act(i); } });
      const draw = () => { const o = model.get("out"), acts = model.get("acts"); if (!o.has) return; mark(model.get("mode")); clean.disabled = model.get("mode") === "erase"; let g = "";
        o.has.forEach((v, i) => { const x = 20 + i * 232, c = v && v !== "†" ? C[o.look] : C.grey; g += `<g data-pick="${i}" tabindex="0" role="button" aria-label="Machine ${i + 1}, ${o.on[i] ? "on" : "off"}" opacity="${o.on[i] ? 1 : .5}">` + rect(x, 8, 212, 74, C.grey, `fill-opacity=".1" ${o.on[i] ? "" : 'stroke-dasharray="6 5"'}`) + text(x + 106, 28, `machine ${i + 1}: ${o.on[i] ? "on" : "off"} (click)`, 'class="s"') + rect(x + 26, 40, 160, 30, c, `fill-opacity="${v ? .3 : .05}"`) + text(x + 106, 60, v === "†" ? "mia: † deleted" : v ? `mia: ${v}` : "nothing", v ? 'class="b"' : 'class="s"') + `</g>`; });
        pic.innerHTML = svg(720, 90, g); say.innerHTML = verdict(o.kind, o.say); const on = [1, 1, 1]; log.textContent = "So far: " + ([...acts].map(a => a === "d" ? "delete" : a === "r" ? "repair" : a === "c" ? "throw notes away" : `machine ${+a + 1} ${(on[+a] = 1 - on[+a]) ? "on" : "off"}`).join(" → ") || "nothing"); };
      return listen(model, ["out"], draw);
    } };
    """
    )
    _css = BASE_CSS
    mode = traitlets.Unicode("erase").tag(sync=True)
    acts = traitlets.Unicode("2d2r").tag(sync=True)
    out = traitlets.Dict({}).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self._run()

    @traitlets.observe("mode", "acts")
    def _run(self, change=None):
        self.out = delete_story(self.mode, self.acts)


@app.function(hide_code=True)
def storage(ops, log, careful):
    """One machine: entries collect in memory, and full memory becomes a file that never changes."""
    memory, files, truth, last, number, say = {}, [], {}, {}, 0, ""
    for op, arg in ops:
        number += 1
        if op in ("put", "del"):
            memory[arg] = [number, op == "del"]
            truth[arg], last[arg] = op == "put", number
            say = f"{arg} {'got a new city' if op == 'put' else 'was deleted: a tombstone † is written'}. Nothing old was touched."
            if len(memory) == 3:
                files.append({"id": number, "rows": [[k, *v] for k, v in sorted(memory.items())]})
                memory = {}
                say += " Memory was full, so it became a new file."
        elif op == "cut":
            if log:
                say = f"Power cut! Memory was empty for a moment, but the log on disk brought back {len(memory)} entr{'y' if len(memory) == 1 else 'ies'}."
            else:
                say = f"Power cut! {len(memory)} entr{'y' if len(memory) == 1 else 'ies'} from memory lost, although the user had seen “saved”."
                memory = {}
        else:
            chosen = [f for f in files if f["id"] in arg]
            if len(chosen) < 1:
                continue
            rest = [f for f in files if f["id"] not in arg]
            newest = {}
            for f in chosen:
                for k, n, dead in f["rows"]:
                    if k not in newest or n > newest[k][0]:
                        newest[k] = [n, dead]
            older = lambda k, n: any(k == k2 and n2 < n for f in rest for k2, n2, _ in f["rows"])  # noqa: B023
            rows = [[k, n, dead] for k, (n, dead) in sorted(newest.items()) if not dead or (careful and older(k, n))]
            freed = sum(len(f["rows"]) for f in chosen) - len(rows)
            kept = [k for k, _, dead in rows if dead]
            at = files.index(chosen[0])
            files = [f for f in files[:at] if f in rest] + ([{"id": number, "rows": rows}] if rows else []) + [f for f in files[at:] if f in rest]
            say = f"Merged {len(chosen)} file{'s' if len(chosen) > 1 else ''}: {freed} useless entr{'y' if freed == 1 else 'ies'} gone."
            if kept:
                say += f" The tombstone of {kept[0]} must stay, because an older file still holds {kept[0]}."
    stored = [(k, n, dead) for f in files for k, n, dead in f["rows"]] + [(k, *v) for k, v in memory.items()]
    top = {}
    for k, n, dead in stored:
        if k not in top or n > top[k][0]:
            top[k] = (n, dead)
    sees = {k: not dead for k, (n, dead) in top.items()}
    zombies = sorted(k for k, v in sees.items() if v and not truth[k])
    lost = [k for k, v in truth.items() if v and (k not in top or top[k][0] < last[k])]
    live = sum(sees.values())
    newest = {k: n for k, (n, _) in top.items()}
    mark = lambda k, n, dead: "dead" if dead else "live" if newest[k] == n and k not in zombies else "zombie" if newest[k] == n else "old"
    if zombies:
        say += f" <b>{zombies[0]} is back from the dead:</b> the tombstone is gone, and an older file still holds the city."
    return {
        "files": [{"id": f["id"], "rows": [[k, n, mark(k, n, d)] for k, n, d in f["rows"]]} for f in files],
        "memory": [[k, n, mark(k, n, d)] for k, (n, d) in sorted(memory.items())],
        "kind": "bad" if zombies or lost else "",
        "say": say,
        "stored": len(stored),
        "live": live,
    }


@app.class_definition(hide_code=True)
class Storage(anywidget.AnyWidget):
    """Write, delete, cut the power, and merge files."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("dh"), b1 = div("bar"), b2 = div("bar"), pic = div(""), say = div("say"); box.append(b1, pic, say, b2); el.append(box); let pick = [], erase = false;
      const op = o => { if (model.get("ops").length < 60) save(model, { ops: [...model.get("ops"), o] }); }, [ws, markW] = choice([[false, "Write"], [true, "Delete"]], v => { erase = v; markW(v); }); markW(false);
      b1.append(...ws, el_("span", "", "→"), ...["mia", "leo", "zoe", "sam"].map(u => button(u, () => op([erase ? "del" : "put", u]))), button("⚡ Power cut", () => op(["cut", ""])));
      const merge = button("Merge chosen files", () => { const p = pick; pick = []; op(["merge", p]); }), care = button("", () => save(model, { careful: !model.get("careful") })), log = button("", () => save(model, { log: !model.get("log") })); b2.append(merge, care, log, button("Start again", () => { pick = []; save(model, { ops: model.get("first") }); }));
      const choose = e => { const i = e.target.closest("[data-pick]")?.dataset.pick; if (i === undefined) return; pick = pick.includes(+i) ? pick.filter(x => x !== +i) : [...pick, +i]; draw(); };
      pic.addEventListener("click", choose); pic.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); choose(e); } });
      const draw = () => { const o = model.get("out"); if (!o.files) return; pick = pick.filter(i => o.files.some(f => f.id === i)); merge.disabled = pick.length < 1; care.textContent = model.get("careful") ? "Tombstones: careful" : "Tombstones: always drop"; care.setAttribute("aria-pressed", model.get("careful")); log.textContent = model.get("log") ? "Log on disk: on" : "Log on disk: off"; log.setAttribute("aria-pressed", model.get("log"));
        const col = { live: C.good, old: C.old, dead: C.grey, zombie: C.bad }, cards = [...o.files.map((f, i) => [`file ${i + 1}`, f.rows, f.id]), ["memory", o.memory, null]], per = 6, h = 132; let g = "";
        cards.forEach(([t, rows, id], i) => { const x = 4 + i % per * 119, y = 4 + Math.floor(i / per) * h, on = pick.includes(id); g += (id === null ? "<g>" : `<g data-pick="${id}" tabindex="0" role="button" aria-label="Choose ${t}" aria-pressed="${on}">`) + rect(x, y, 112, h - 12, C.grey, `fill-opacity="${on ? .35 : .08}" ${id === null ? 'stroke-dasharray="5 4"' : ""} ${on ? 'style="stroke:currentColor;stroke-width:2.5"' : ""}`) + text(x + 56, y + 18, t, 'class="b"'); rows.forEach(([k, n, s], j) => g += rect(x + 7, y + 27 + j * 22, 98, 19, col[s], `fill-opacity="${s === "old" ? .12 : .32}" stroke-opacity=".6"`) + text(x + 56, y + 41 + j * 22, `${k} ${s === "dead" ? "†" : "city"} ${n}`, `${s === "old" ? 'text-decoration="line-through"' : 'class="b"'} style="font-size:12px"`)); g += `</g>`; });
        pic.innerHTML = svg(720, 4 + Math.ceil(cards.length / per) * h, g) + `<div class="key"><span><i style="background:${C.good}"></i>newest</span><span><i style="background:${C.old}"></i>old: replaced or deleted</span><span><i style="background:${C.grey}"></i>† tombstone</span><span>the number counts up: higher is newer</span></div>`;
        say.innerHTML = `<b>${o.stored} entries stored, ${o.live} needed.</b> ` + verdict(o.kind, o.say); };
      return listen(model, ["out"], draw);
    } };
    """
    )
    _css = BASE_CSS
    first = traitlets.List(
        [["put", "mia"], ["put", "leo"], ["put", "zoe"], ["put", "leo"], ["put", "sam"], ["put", "zoe"]]
        + [["del", "mia"], ["put", "leo"], ["put", "sam"], ["put", "zoe"]]
    ).tag(sync=True)
    ops = traitlets.List([]).tag(sync=True)
    log = traitlets.Bool(True).tag(sync=True)
    careful = traitlets.Bool(True).tag(sync=True)
    out = traitlets.Dict({}).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self.ops = self.first
        self._run()

    @traitlets.observe("ops", "log", "careful")
    def _run(self, change=None):
        self.out = storage(self.ops, self.log, self.careful)


@app.function(hide_code=True)
def design(machines, copies, w, r, repair, wait):
    """Check one setup of a database with 12 TB of data, on machines with 4 TB each."""
    copies = min(copies, machines)
    w, r = min(w, copies), min(r, copies)
    disk = 12 * copies / machines
    checks = [
        [w + r > copies, "A read always meets the newest write", f"W + R = {w + r}, N = {copies}"],
        [w < copies and r < copies, "One machine may be off, and everything still works", f"{copies - 1} of {copies} copies are left"],
        [w >= 2, "“Saved” survives one broken disk", f"{w} cop{'y' if w == 1 else 'ies'} exist{'s' if w == 1 else ''} by then"],
        [repair < wait, "Deleted data stays deleted", f"repair every {repair} days, tombstones wait {wait}"],
        [disk <= 4, "Everything fits on the disks", f"{disk:.1f} TB on each machine, room for 4"],
    ]
    return {"checks": checks, "disk": disk, "machines": machines, "copies": copies, "w": w, "r": r, "join": 12 * copies / (machines + 1)}


@app.class_definition(hide_code=True)
class Design(anywidget.AnyWidget):
    """Set up a whole database, and see which promises it keeps."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("dh"), bar = div("bar"), pic = div(""), list = div(""), say = div("say"); box.append(bar, pic, list, say); el.append(box); const n = v => String(v), d = v => `${v} day${v > 1 ? "s" : ""}`;
      const ks = [slider(model, "machines", "machines", 3, 12, 1, n), slider(model, "copies", "N copies", 1, 5, 1, n), slider(model, "w", "W must save", 1, 5, 1, n), slider(model, "r", "R are asked", 1, 5, 1, n), slider(model, "repair", "repair every", 1, 20, 1, d), slider(model, "wait", "tombstones wait", 1, 20, 1, d)]; bar.append(...ks.map(k => k[0]));
      const draw = () => { const o = model.get("out"); if (!o.checks) return; ks.forEach(k => k[1]()); let g = ""; const H = 78, top = 34; for (let i = 0; i < o.machines; i++) { const x = 8 + i * 59, f = o.disk / 4, over = f > 1; g += `<rect x="${x}" y="${top}" width="48" height="${H}" rx="5" fill="none" stroke="${C.grey}"/>` + `<rect x="${x}" y="${top + H * (1 - Math.min(1, f))}" width="48" height="${H * Math.min(1, f)}" rx="5" fill="${over ? C.bad : C.grey}" fill-opacity=".45"/>`; if (i < o.copies) g += rect(x + 6, top + 44, 36, 24, i < o.w ? C.good : C.old, 'fill-opacity=".85"') + `<text x="${x + 24}" y="${top + 61}" text-anchor="middle" style="fill:#fff;font-weight:700">mia</text>`; if (i < o.copies && i >= o.copies - o.r) g += text(x + 24, 24, "asked", 'class="s"'); }
        pic.innerHTML = svg(720, 120, g) + `<div class="key"><span><i style="background:${C.good}"></i>has the newest city when “saved” appears</span><span><i style="background:${C.old}"></i>gets it a moment later</span><span><i style="background:${C.grey}"></i>how full the disk is</span></div>`;
        list.innerHTML = o.checks.map(([ok, t, why]) => `<div style="margin:3px 0"><b style="color:${ok ? C.good : C.bad}">${ok ? "✓" : "✗"}</b> ${t} <span style="opacity:.75">(${why})</span></div>`).join(""); const k = o.checks.filter(c => c[0]).length; say.innerHTML = (k === 5 ? `<b style="color:${C.good}">All 5 promises kept.</b> ` : `<b>${k} of 5 promises kept.</b> `) + `One more machine would take over ${o.join.toFixed(1)} TB, a fair share, and nothing else would move.`; };
      return listen(model, ["out"], draw);
    } };
    """
    )
    _css = BASE_CSS
    machines = traitlets.Int(6).tag(sync=True)
    copies = traitlets.Int(3).tag(sync=True)
    w = traitlets.Int(1).tag(sync=True)
    r = traitlets.Int(1).tag(sync=True)
    repair = traitlets.Int(14).tag(sync=True)
    wait = traitlets.Int(10).tag(sync=True)
    out = traitlets.Dict({}).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self._run()

    @traitlets.observe("machines", "copies", "w", "r", "repair", "wait")
    def _run(self, change=None):
        self.copies = min(self.copies, self.machines)
        self.w, self.r = min(self.w, self.copies), min(self.r, self.copies)
        self.out = design(self.machines, self.copies, self.w, self.r, self.repair, self.wait)


@app.function(hide_code=True)
def check_owners(source):
    """Test the reader's Ring.owners()."""
    steps = 0

    def tracer(frame, event, arg):
        nonlocal steps
        if frame.f_code.co_filename != "your code":
            return None
        steps += 1
        if steps > 300_000:
            raise RuntimeError("stopped: endless loop?")
        return tracer

    scope, previous = {}, sys.gettrace()
    sys.settrace(tracer)
    try:
        exec(compile(source, "your code", "exec"), scope)  # noqa: S102
        ring = scope["Ring"]("ABCDE", 16)
        for user in USERS:
            points = sorted((place(f"{m}-{i}"), m) for m in "ABCDE" for i in range(16))
            start = bisect_left(points, (place(user), ""))
            walk = list(dict.fromkeys(m for _, m in points[start:] + points[:start]))
            for copies in (1, 3, 5, 7):
                found = ring.owners(user, copies)
                if found is None:
                    return False, "`owners` returns nothing. Is the `return` at the end of the function?"
                if len(set(found)) < len(found):
                    return False, f"`owners({user!r}, {copies})` gives {found}: **one machine holds two copies**. If it breaks, both are gone."
                if list(found) != walk[:copies]:
                    return False, f"`owners({user!r}, {copies})` gives {found}, but walking clockwise finds {walk[:copies]}."
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        return False, f"`{type(error).__name__}`: {error}"
    finally:
        sys.settrace(previous)
    return True, "**All tests pass.** Every copy is on a different machine, and asking for 7 copies on 5 machines gives 5."


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Distributed hash tables: inside a distributed database

    An app keeps one city for each user: `mia → Rome`. With a billion users, the table no longer fits on one machine, so it is spread over many. Here is how such a database finds, protects, moves, repairs and deletes its data.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Ring: who<br/>holds a key?"] -->|"one machine<br/>can die"| B["2. Copies:<br/>N, W and R"]
        B -->|"the set of<br/>machines changes"| C["3. Machines<br/>come and go"]
        C -->|"copies<br/>drift apart"| D["4. Repair"]
        D -->|"repair brings<br/>deleted data back"| E["5. Delete and<br/>clean up"]
    """)
    return


@app.cell(hide_code=True)
def _():
    hash_text = mo.ui.text("mia", label="Type anything:")
    return (hash_text,)


@app.cell(hide_code=True)
def _(hash_text):
    _n = int(place(hash_text.value) * 2**32)
    mo.accordion(
        {
            "Optional refresher: what is a hash?": mo.vstack(
                [
                    mo.md("A **hash function** turns any text into a number that looks random. The same text always gives the same number, and a tiny change gives a completely different one."),
                    hash_text,
                    mo.md(f"hash = **{_n:,}**, which is {_n / 2**32:.1%} of the way from 0 to the largest possible number."),
                ]
            ),
            "Optional refresher: remainders": mo.md(
                r"$17 = 3 \cdot 5 + 2$, so 17 divided by 5 leaves the **remainder** 2, written $17 \bmod 5 = 2$. Dividing by $n$ leaves one of the numbers $0, 1, \ldots, n-1$, so it can choose one of $n$ machines."
            ),
            "Optional refresher: logarithm": mo.md(
                r"$\log_2 n$ says how often you can halve $n$ until 1 is left: $8 \to 4 \to 2 \to 1$, so $\log_2 8 = 3$. It grows slowly: $\log_2 1{,}000{,}000 \approx 20$."
            ),
            "Optional refresher: words of the trade": mo.md("""
            - A **key** is what you look up (`mia`), and the **value** is what you get (`Rome`). A table of keys and values is a **hash table**. Spread over machines, it is a **distributed hash table**.
            - The machines are also called **nodes**, and all together the **cluster**. They only know what others tell them in messages.
            - A **copy** of the data is also called a **replica**.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. The ring: who holds a key?

    Everybody must find Mia's machine without asking around, so a fixed rule has to say where she is. The simplest rule takes the remainder of her hash. **Add a machine and watch.** Then choose *Ring*, and add one again.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(RingMap())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The ring is called **[consistent hashing](https://www.cs.princeton.edu/courses/archive/fall09/cos518/papers/chash.pdf)** (Karger and others, 1997). The number of machines isn't in the rule, so a change stays local. Could a cleverer rule move even less?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{owner} = \text{next machine clockwise}", "There are n machines. Now X joins as one more."),
            (r"\text{new owner} \in \{\text{old owner}, X\}", "Walking clockwise, you still meet the old owner first, unless X stands before it."),
            (r"\text{moved} = \text{what } X \text{ owns}", "So data moves only to X, never between the old machines."),
            (r"\text{on average } \frac{1}{n+1}", "All n + 1 machines get random places, so no one has a larger share on average."),
            (r"\text{fair share of } X = \frac{1}{n+1}", "Any fair rule must give X this much, and X starts empty. So on average no fair rule moves less."),
            (r"\text{remainder: } \frac{n}{n+1} \text{ moves}", "Of n(n + 1) hashes in a row, only n leave the same remainder for n and for n + 1: those from 0 to n − 1."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    "On average" hides a problem: with one place each, shares are very unequal. So each machine gets many places, called **tokens** or **virtual nodes**. Try 32 in the picture.

    | Places per machine | Largest share, for 10 machines |
    | :--- | :--- |
    | 1 | 2.9 times the fair share |
    | 16 | 1.4 times |
    | 256 | 1.1 times |

    Many places have two more advantages: a newcomer is filled by *all* others at once, and a stronger machine can simply get more places.

    ## 2. Copies: when a machine dies

    With one copy, a dead machine takes its users with it. So walk on around the ring and store each user on the next **N** machines, usually 3. Should a write wait for all of them? One number says how many must have saved (**W**), and another how many a reader asks (**R**).

    Mia moves from Rome to Oslo. **Find settings for which the reader never gets the old city.** Then click a machine to switch it off.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Quorum())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"W \text{ machines have the new value}", "The write was confirmed, so at least W of the N copies are new."),
            (r"\text{at most } N - W \text{ have the old one}", "These are all the others."),
            (r"R > N - W", "Suppose the reader asks more machines than that."),
            (r"\text{one of the } R \text{ is new}", "There aren't enough old machines to fill all R places."),
            (r"W + R > N", "The same rule, written shorter. The two groups always overlap, whoever is slow."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    N = 3, W = 2, R = 2 is a popular choice: always an overlap, and any one machine may be off. [Amazon's Dynamo](https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf) (2007), the model for many such databases, commonly used it.

    If the network splits, each side sees the other as off. It must then **refuse**, or **answer with data that may be old**. No database can avoid this choice, which is known as the **CAP theorem**.

    ### How likely is it to lose data?

    Copies alone aren't enough: a broken one must be **replaced** before the others break, too. Move both sliders.
    """)
    return


@app.cell(hide_code=True)
def _():
    repair_days = mo.ui.slider(1, 30, 1, value=7, label="days until a lost copy is replaced", show_value=True)
    failure = mo.ui.slider(1, 10, 1, value=4, label="disks that fail per year (%)", show_value=True)
    return failure, repair_days


@app.cell(hide_code=True)
def _(failure, repair_days):
    _rate = failure.value / 100
    _rows = ""
    for _n in (1, 2, 3, 4):
        _years = 1 / (_n * _rate * (_rate * repair_days.value / 365) ** (_n - 1))
        _digits, _power = f"{_years:.0e}".split("e+")
        _text = f"{_years:,.0f}" if _years < 1e7 else f"{_digits} × 10<sup>{int(_power)}</sup>"
        _rows += (
            f'<div style="display:flex;align-items:center;gap:8px;margin:6px 0"><span style="width:62px">{_n} cop{"y" if _n == 1 else "ies"}</span>'
            f'<span style="width:{len(str(int(_years))) * 3.1:.0f}%;height:18px;border-radius:4px;background:#1f9d6b"></span><b>{_text} years</b></div>'
        )
    mo.vstack(
        [
            failure,
            repair_days,
            mo.Html(f'<div style="max-width:700px;font:14px system-ui,sans-serif">{_rows}<small>Average time until one piece of data is lost. Each extra digit makes the bar a little longer.</small></div>'),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    With failure rate $f$ per year and repair time $t$ in years, N copies lose a piece about $N f \cdot (f t)^{N-1}$ times per year: one fails, and all others follow within $t$. This assumes that disks fail **independently**. One fire can break that, so copies go to different racks and buildings.

    Copies don't replace a **backup**: a mistaken delete is copied faithfully to all of them. And "saved" must mean *on disk*, not just in memory; Section 5 shows how.

    **Your turn.** With several places per machine, the next N places may belong to the same machine. Repair `owners`, then click outside the box.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(RING_CODE, language="python", debounce=True)
    mo.vstack([editor])
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _ok, _message = check_owners(editor.value)
    mo.vstack(
        [
            mo.callout(mo.md(_message), kind="success" if _ok else "warn"),
            mo.accordion(
                {
                    "Solution": mo.md("""
    Walk as far as needed, and skip machines that you have already met:
    ```python
            for step in range(len(self.points)):
                machine = self.points[(start + step) % len(self.points)][1]
                if machine not in found:
                    found.append(machine)
                if len(found) == copies:
                    break
            return found
    ```
    """)
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Machines come and go

    The ring says who *should* hold a piece of data. But when the machines change, the data is still where it was. Moving it takes hours, and users keep asking meanwhile.

    Here requests were sent to E too early. **Start again and find an order in which nothing goes wrong.** Then retire a machine, and let one die.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Handover())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The safe order is always **copy, switch, erase**. While the copy runs, new writes go to the old *and* the new machine, or they would be missing at the end.

    | What happened | What to do |
    | :--- | :--- |
    | A machine is silent for minutes | Move nothing: it is probably restarting. Others keep its writes and hand them over later (**hinted handoff**; [Cassandra](https://cassandra.apache.org/doc/latest/cassandra/managing/configuration/cass_yaml_file.html) does so for 3 hours by default) |
    | It is gone for good | A person or a strict rule decides that. Then make new copies from the remaining ones |
    | You want to add or retire one | One at a time, in the safe order. Erase old copies last, when all is well |

    ### Who tells everybody?

    Every machine needs the same list of members, but a central list would be one more thing that can die. Instead, each machine calls a random other one every second, and they share their news: **gossip**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Gossip())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Early on, the number of machines that know at least doubles in most seconds, so the time grows like a logarithm: in simulations, 1,000 machines took about 9 seconds and 10,000 about 12. Gossip also shows who is silent.

    ## 4. Repair: copies drift apart

    A machine that was off has missed writes, and a hint can get lost. So machines compare their copies now and then. Sending everything would take hours. Instead, each builds a **hash tree** (Merkle tree): every box is the hash of the two boxes below it.

    The left number in each box is from one machine, the right one from the other. **Click the cities at the bottom** to change the second copy.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(HashTree())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{equal top hash} \Rightarrow \text{equal data}", "For a good hash function, two different inputs with the same hash are practically impossible."),
            (r"\text{one difference} \Rightarrow \text{one path differs}", "Only the boxes above the changed value contain it."),
            (r"2 \text{ comparisons per level}", "Below a box that differs, compare both children. One of them is equal and is skipped."),
            (r"1 + 2 \log_2 n", "Each level halves the number of values, so there are log₂ n levels below the top."),
            (r"n = 2^{20}: \;\; 41 \text{ comparisons}", "About a million values, and one wrong value is found with 41 comparisons."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Smaller repairs happen all the time: a reader that gets different answers sends the newest one to the machines that are behind (**read repair**).

    ### But which value is the newest?

    Clocks of different machines never agree exactly. Mia saves Rome on machine A, and 5 minutes later Oslo on machine B. **Move B's clock.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Versions())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The lists of counters are called **vector clocks**, and Dynamo used them. Cassandra keeps the newest time instead: simpler, and good enough if clocks are kept in step and losing one of two simultaneous writes is acceptable.

    ## 5. Delete, and clean up

    Repair copies whatever is missing. But what if it is missing **on purpose**? Mia deleted her account while machine 3 was off. Then it came back, and a repair ran. **Now choose *Leave a note*:** the same story is played again.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(DeleteStory())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The note is called a **tombstone**. A delete is really a *write*, and it follows the same rules: N, W, R, hints and repair.

    Tombstones take up space as well, so they must go at some point. **Bring the zombie back even with notes:** switch machine 3 off, delete, throw the notes away, switch it on, repair. When is it safe to throw them away?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{delete at time } T \text{: some machine has } \dagger", "The delete was confirmed, so at least one machine wrote the tombstone. All keep it until T + G."),
            (r"\text{all repaired before } T+G", "The rule to follow, counted from the delete at T. Each machine is compared with the others that hold the same data."),
            (r"\text{repair: } \dagger \text{ beats every older value}", "It is newer. So after its repair, each machine has the tombstone and not the old value."),
            (r"\text{at } T+G \text{ no old value is left}", "Not on any machine, so no repair can find one and copy it."),
            (r"\text{now } \dagger \text{ may go: no zombie}", "A machine that was off for longer than G breaks the rule. Erase it and fill it anew."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    In [Cassandra](https://cassandra.apache.org/doc/latest/cassandra/managing/operating/compaction/tombstones.html), G is called `gc_grace_seconds`, and is 10 days by default. So every machine must be repaired more often than that.

    ### Freeing the space on one machine

    Many of these databases never change a file, because adding at the end is fast and safe. New entries collect in memory, and go to a **log** on disk before "saved" is reported. When memory is full, it is written as a new sorted file. So old values and tombstones pile up until files are merged: **compaction**.

    Here the waiting time of the tombstone is already over. **Click files 2 and 3, and merge them.** Then merge all. What happens if tombstones are *always* dropped, or if the power fails without a log?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Storage())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    A tombstone may go only if **its time is up** *and* **no older file outside the merge still holds the key**. Otherwise the machine makes its own zombie.

    | To keep garbage small | Why |
    | :--- | :--- |
    | Merge files of similar size regularly | Each entry is rewritten only a few times. But a merge needs free disk space for its result: don't let disks fill up |
    | Give short-lived data an expiry date (**TTL**) | Files whose entries have all expired can be dropped whole |
    | Don't use the table as a to-do list | Reading the next job means stepping over the tombstones of all finished ones |
    | Erase old copies after adding a machine | The third step of Section 3. [Cassandra](https://cassandra.apache.org/doc/latest/cassandra/managing/operating/topo_changes.html) leaves it to you |

    ## Putting it together

    12 TB of data, and disks of 4 TB. **Keep all five promises with as few machines as you can.**
    """)
    return


@app.cell(hide_code=True)
def _():
    plan = mo.ui.anywidget(Design())
    plan  # noqa: B018
    return (plan,)


@app.cell(hide_code=True)
def _(plan):
    _v = plan.value
    _o = design(*[_v[k] for k in ("machines", "copies", "w", "r", "repair", "wait")])
    _all = all(c[0] for c in _o["checks"])
    _best = _all and _o["machines"] == 9
    mo.callout(
        mo.md(
            "**Solved with 9 machines, the fewest possible.** Two copies can't work: W + R > 2 needs W or R to be 2, and then no machine may be off. Three copies are 36 TB, or nine full disks. A real system needs more room, for merging and for the day a machine dies."
            if _best
            else f"**All promises kept,** but {_o['machines']} machines aren't the fewest."
            if _all
            else "Not all promises are kept yet. Which slider does each ✗ depend on?"
        ),
        kind="success" if _best else "info",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### What else a real one needs

    | Concept | In one sentence |
    | :--- | :--- |
    | Routing | Each machine knows the whole ring, so any of them can forward a request in one step. Open networks with millions of members, such as [Chord](https://pdos.csail.mit.edu/papers/chord:sigcomm01/chord_sigcomm.pdf), know only a few neighbours and need about log₂ n steps |
    | Fixed slots | Instead of free places on a ring, cut the hashes into a fixed number of slots and assign those. [Redis Cluster](https://redis.io/docs/latest/operate/oss_and_stack/reference/cluster-spec/) has 16,384 |
    | Hot keys | Hashing spreads *keys*, not *requests*. One famous user still overloads N machines: add a cache, or split the key |
    | Bloom filter | A small summary of each file that answers "surely not here" or "maybe", so most files needn't be opened |
    | Agreement | "Create this name only if it is free" isn't safe with W + R > N alone. It needs a **consensus** protocol, such as [Raft](https://raft.github.io/raft.pdf) |
    | Ranges | Hashing destroys the order, so "all users from m to p" must ask every machine. Databases that need this cut the *sorted* keys into pieces |
    | Watching | Measure repair age, disk space, number of tombstones and silent machines. Most disasters here are slow |

    ### Check yourself

    Drag each tool to the problem it solves.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Which tool helps?",
            left=[
                "Adding one machine would move nearly all data",
                "Some machines hold three times more than others",
                "A reader may get yesterday's value",
                "A machine was off for ten minutes",
                "Two copies differ in one value out of a million",
                "A repair brings deleted data back",
                "Old values and tombstones fill the disk",
            ],
            right=[
                "Hash tree",
                "Consistent hashing",
                "Compaction",
                "W + R > N",
                "Tombstone",
                "Many places per machine",
                "Hinted handoff",
            ],
            correct_matches={0: 1, 1: 5, 2: 3, 3: 6, 4: 0, 5: 4, 6: 2},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Left out:** transactions over several keys, how Raft works inside, and searching by value instead of by key. Good next steps are the [Dynamo paper](https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf), which explains almost every idea here in its own words, and [Cassandra's architecture guide](https://cassandra.apache.org/doc/latest/cassandra/architecture/dynamo.html).
    """)
    return


if __name__ == "__main__":
    app.run()
