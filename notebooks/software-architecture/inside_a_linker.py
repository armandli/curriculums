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
# title = "Inside a linker: how object files become one program"
# summary = "Fill the holes a compiler leaves, let strong, weak and archived names fight it out, drop and fold what isn't needed, walk through LLD pass by pass, load shared libraries, trace a crash back to its line, and see what makes the newest linkers so fast."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Inside a linker")

with app.setup:
    import base64
    import itertools
    import json
    import sys
    import types
    import zlib
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = code and data, orange = a reference (a hole, a need),
    # green = the winner, what is kept, purple = what you choose, red = an error, grey = dropped or waiting.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { work: "#2f7fe0", send: "#e8650a", good: "#15a88a", now: "#a44bb3", bad: "#e0442e" };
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
    .pg .handle:focus { outline: 2px solid #a44bb3; outline-offset: 2px; }
    .pg .knobs { display: flex; flex-wrap: wrap; gap: 6px 22px; margin: 4px 0 8px; }
    .pg .knobs label { display: flex; align-items: center; gap: 7px; }
    .pg .knobs input { width: 120px; accent-color: #a44bb3; }
    .pg .knobs b { min-width: 44px; font-variant-numeric: tabular-nums; }
    .pg button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .pg button[aria-pressed=true] { background: #a44bb333; border-color: #a44bb3; }
    .pg button:disabled { opacity: .35; cursor: default; }
    .pg .bar { display: flex; flex-wrap: wrap; gap: 7px; margin: 4px 0 8px; align-items: center; }
    .pg .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; }
    """

    MORE = r"""
    const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));
    const total = (a, f) => a.reduce((s, v) => s + f(v), 0);
    const choose = (model, key, list) => list.map(([v, t]) => [v, button(t, () => { model.set(key, v); model.save_changes(); })]);
    const press = (list, now) => list.forEach(([v, b]) => b.setAttribute("aria-pressed", v === now));
    const flip = (model, key, text) => { const b = button(text, () => { model.set(key, !model.get(key)); model.save_changes(); }); return [b, () => b.setAttribute("aria-pressed", !!model.get(key))]; };
    const label = text => { const s = document.createElement("span"); s.textContent = text; return s; };
    const mono = "ui-monospace, Menlo, Consolas, monospace";
    // A row of boxes that can be reordered by dragging or with the arrow keys.
    const sorter = (svg, layer, names, boxes, swap) => names.forEach((n, i) => {
      const g = boxes[i].node; g.style.cursor = "grab"; g.setAttribute("tabindex", 0); g.setAttribute("role", "button"); g.setAttribute("aria-label", `${n}, position ${i + 1}, move with the arrow keys`); g.dataset.name = n;
      let on = false; const at = e => { const b = svg.getBoundingClientRect(); return (e.clientX - b.left) / b.width * svg.viewBox.baseVal.width; };
      g.addEventListener("pointerdown", e => { on = true; const move = ev => { const x = at(ev), k = boxes.findIndex(b => x >= b.x && x < b.x + b.w); if (on && k >= 0 && k !== i) { on = false; stop(); swap(i, k); } }; const stop = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", stop); }; window.addEventListener("pointermove", move); window.addEventListener("pointerup", stop); e.preventDefault(); g.focus(); });
      arrows(g, d => { const k = i + d; if (d && k >= 0 && k < names.length) { swap(i, k); requestAnimationFrame(() => svg.querySelector(`[data-name="${n}"]`)?.focus()); } });
    });
    const moved = (list, from, to) => { const a = [...list]; a.splice(to, 0, a.splice(from, 1)[0]); return a; };
    """

    CODE = r'''
    """A small static linker for x86-64 Linux. Reads real .o and .a files, writes a real program.

    python mini_linker.py -o robot start.o main.o move.o greet.o libio.a

    It follows LLD's rules, with one simplification: code and data share one memory segment.
    """

    import struct
    import sys
    from dataclasses import dataclass, field
    from pathlib import Path

    BASE = 0x400000
    RELATIVE = {2, 4}  # R_X86_64_PC32, R_X86_64_PLT32: distance to the target
    VIA_GOT = {9, 41, 42}  # R_X86_64_GOTPCREL and variants: distance to a table entry
    ABSOLUTE = {1: "<Q", 10: "<I", 11: "<i"}  # R_X86_64_64, _32, _32S: the address itself


    @dataclass(eq=False)
    class Section:
        file: str
        name: str
        data: bytes
        align: int = 1
        kind: str = "data"  # code, strings or data
        holes: list = field(default_factory=list)  # (offset, type, symbol, addend)
        live: bool = False
        twin: Section | None = None  # the equal section that is kept instead
        address: int = 0


    @dataclass(eq=False)
    class Symbol:
        name: str
        kind: str = "undefined"  # undefined, lazy (in an archive), common or defined
        weak: bool = True  # a name nobody needs is no error
        section: Section | None = None
        value: int = 0  # offset in the section, or size of a common symbol
        file: object = None

        def address(self):
            if self.section is None:
                return 0  # an undefined weak symbol
            home = self.section.twin or self.section
            return home.address + self.value


    class Linker:
        def __init__(self, gc=False, icf=False):
            self.gc, self.icf = gc, icf
            self.symbols, self.sections, self.groups = {}, [], {}
            self.errors, self.got, self.rounds = [], [], []

        # 1. Read files and settle names ----------------------------------------------------------

        def add(self, name, blob):
            if blob.startswith(b"!<arch>\n"):
                self.add_archive(name, blob)
            else:
                self.add_object(name, blob)

        def add_archive(self, name, blob):
            at = 8
            while at < len(blob):
                title, size = blob[at : at + 16].decode().strip(), int(blob[at + 48 : at + 58])
                if title not in ("/", "//"):  # the archive's own index and long names
                    member = (f"{name}({title.rstrip('/')})", blob[at + 60 : at + 60 + size])
                    for symbol, *_, where in self.globals_of(member[1]):
                        if where != 0:
                            self.offer(symbol, member)
                at += 60 + size + size % 2

        def offer(self, name, member):
            """An archive member defines this name. Load it only if somebody needs it."""
            old = self.symbols.setdefault(name, Symbol(name))
            if old.kind == "undefined":
                if old.weak:
                    old.kind, old.file = "lazy", member
                else:
                    self.add_object(*member)

        def need(self, name, weak):
            old = self.symbols.setdefault(name, Symbol(name))
            if old.kind in ("undefined", "lazy") and not weak:
                old.weak = False
                if old.kind == "lazy":
                    old.kind = "undefined"
                    self.add_object(*old.file)

        def define(self, new):
            """The heart of a linker: which definition of a name wins?"""
            old = self.symbols.setdefault(new.name, Symbol(new.name))
            rank = {"undefined": 0, "lazy": 0, "common": 2, "defined": 3}
            strength = lambda s: 1 if s.kind == "defined" and s.weak else rank[s.kind]  # noqa: E731
            if strength(old) == strength(new) == 3:
                self.errors.append(f"duplicate symbol: {new.name} in {old.file} and {new.file}")
            elif strength(old) == strength(new) == 2:
                old.value = max(old.value, new.value)  # the largest common symbol wins
            elif strength(new) > strength(old):
                old.__dict__.update(new.__dict__)  # in place: every hole already points here

        @staticmethod
        def tables(blob):
            """Section headers with their names, the symbol table, and the names of symbols."""
            if blob[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<HH", blob, 16) != (1, 62):
                raise ValueError("not an x86-64 object file")
            start, count, names = *struct.unpack_from("<Q", blob, 40), *struct.unpack_from("<HH", blob, 60)
            heads = [struct.unpack_from("<IIQQQQIIQQ", blob, start + 64 * i) for i in range(count)]
            text = lambda table, at: blob[heads[table][4] + at :].split(b"\0", 1)[0].decode()  # noqa: E731
            symbols = []
            for head in heads:
                if head[1] == 2:  # the symbol table
                    for at in range(head[4], head[4] + head[5], 24):
                        label, info, _, where, value, size = struct.unpack_from("<IBBHQQ", blob, at)
                        symbols.append((text(head[6], label), info >> 4, value, size, where))
            return [(text(names, h[0]), h) for h in heads], symbols

        def globals_of(self, blob):
            return [s for s in self.tables(blob)[1] if s[1] != 0]

        def add_object(self, file, blob):
            heads, table = self.tables(blob)
            dropped = set()
            for _, h in heads:
                if h[1] == 17 and struct.unpack_from("<I", blob, h[4])[0] == 1:  # a COMDAT group
                    if self.groups.setdefault(table[h[7]][0], file) != file:  # keep the first copy
                        dropped |= set(struct.unpack_from(f"<{h[5] // 4}I", blob, h[4])[1:])
            mine = {}
            for i, (name, h) in enumerate(heads):
                if h[2] & 2 and h[1] in (1, 8, 14) and i not in dropped:  # takes memory at run time
                    kind = "code" if h[2] & 4 else "strings" if h[2] & 0x30 == 0x30 else "data"
                    data = bytes(h[5]) if h[1] == 8 else blob[h[4] : h[4] + h[5]]
                    mine[i] = Section(file, name, data, max(h[8], 1), kind)
            self.sections += mine.values()
            local = [Symbol(name, "defined", False, mine.get(where), value, file) for name, _, value, _, where in table]
            for name, bind, value, size, where in table:
                if bind != 0 and where == 0xFFF2:
                    self.define(Symbol(name, "common", False, None, size, file))
                elif bind != 0 and where in mine:
                    self.define(Symbol(name, "defined", bind == 2, mine[where], value, file))
            for name, bind, _, _, where in table:
                if bind != 0 and (where == 0 or where in dropped):
                    self.need(name, bind == 2)
            for _, h in heads:
                if h[1] == 4 and h[7] in mine:  # holes, with instructions how to fill them
                    for at in range(h[4], h[4] + h[5], 24):
                        offset, info, addend = struct.unpack_from("<QQq", blob, at)
                        name, bind, *_ = table[info >> 32]
                        target = self.symbols[name] if bind else local[info >> 32]
                        mine[h[7]].holes.append((offset, info & 0xFFFFFFFF, target, addend))

        # 2. Drop and fold ------------------------------------------------------------------------

        def mark_live(self):
            todo = [self.symbols["_start"].section] if self.gc else list(self.sections)
            while todo:
                section = todo.pop()
                if section and not section.live:
                    section.live = True
                    todo += [target.section for _, _, target, _ in section.holes]

        def fold(self):
            """Start with one group per content. Split groups until equal code calls equal code."""
            code = [s for s in self.sections if s.live and s.kind == "code"]
            group = {s: (s.data, tuple((o, t, a) for o, t, _, a in s.holes)) for s in code}
            while True:
                number = {key: i for i, key in enumerate(dict.fromkeys(group.values()))}
                group = {s: number[key] for s, key in group.items()}
                self.rounds.append(group)
                if len(self.rounds) > 1 and len(number) == len(set(self.rounds[-2].values())):
                    break
                place = lambda t: (group.get(t.section, id(t.section or t)), t.value)  # noqa: E731, B023
                group = {s: (group[s], tuple(place(t) for _, _, t, _ in s.holes)) for s in code}
            first = {}
            for s in code:
                if first.setdefault(group[s], s) is not s:
                    s.twin = first[group[s]]

        # 3. Give everything an address, then fill the holes ---------------------------------------

        def link(self):
            for symbol in list(self.symbols.values()):
                if symbol.kind == "common":
                    symbol.section = Section(symbol.file, "COMMON", bytes(symbol.value), 16)
                    symbol.kind, symbol.value = "defined", 0
                    self.sections.append(symbol.section)
                elif symbol.kind == "undefined" and not symbol.weak:
                    self.errors.append(f"undefined symbol: {symbol.name}")
            if "_start" not in self.symbols or not self.symbols["_start"].section:
                self.errors.append("undefined symbol: _start")
            if self.errors:
                raise SystemExit("\n".join(self.errors))
            self.mark_live()
            if self.icf:
                self.fold()
            self.output = [s for s in self.sections if s.live and not s.twin and s.kind != "strings"]
            self.output.sort(key=lambda s: s.kind != "code")  # stable: code first
            for section in self.output:
                for _, kind, target, _ in section.holes:
                    if kind in VIA_GOT and target not in self.got:
                        self.got.append(target)
            end = BASE + 120  # after the file's own header
            for section in self.output:
                section.address = end = -(-end // section.align) * section.align
                end += len(section.data)
            strings, table = {}, b""  # every distinct string once
            self.place = {}
            for section in self.sections:
                if section.live and section.kind == "strings":
                    at = 0
                    for piece in section.data.split(b"\0")[:-1]:
                        if piece not in strings:
                            strings[piece] = end + len(table)
                            table += piece + b"\0"
                        for i in range(len(piece) + 1):
                            self.place[section, at + i] = strings[piece] + i
                        at += len(piece) + 1
            self.got_at = -(-(end + len(table)) // 8) * 8
            image = bytearray(self.got_at + 8 * len(self.got) - BASE)
            image[end - BASE : end - BASE + len(table)] = table
            for i, symbol in enumerate(self.got):
                struct.pack_into("<Q", image, self.got_at + 8 * i - BASE, self.find(symbol))
            for section in self.output:
                at = section.address - BASE
                image[at : at + len(section.data)] = self.fill(section)
            size, entry = len(image), self.find(self.symbols["_start"])
            image[:64] = struct.pack(
                "<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01", 2, 62, 1, entry, 64, 0, 0, 64, 56, 1, 0, 0, 0
            )
            image[64:120] = struct.pack("<IIQQQQQQ", 1, 7, 0, BASE, BASE, size, size, 4096)
            return bytes(image)

        def find(self, symbol):
            return self.place.get((symbol.section, symbol.value)) or symbol.address()

        def fill(self, section):
            data = bytearray(section.data)
            for offset, kind, target, addend in section.holes:
                here = section.address + offset
                if kind in RELATIVE:
                    struct.pack_into("<i", data, offset, self.find(target) + addend - here)
                elif kind in VIA_GOT:
                    entry = self.got_at + 8 * self.got.index(target)
                    struct.pack_into("<i", data, offset, entry + addend - here)
                elif kind in ABSOLUTE:
                    struct.pack_into(ABSOLUTE[kind], data, offset, self.find(target) + addend)
                else:
                    raise SystemExit(f"{section.file}: unsupported relocation type {kind}")
            return data


    def main(args):
        out = args.pop(args.index("-o") + 1) if "-o" in args else "a.out"
        linker = Linker(gc="--gc-sections" in args, icf="--icf=all" in args)
        for name in args:
            if not name.startswith("-"):
                linker.add(name, Path(name).read_bytes())
        Path(out).write_bytes(linker.link())
        Path(out).chmod(0o755)


    if __name__ == "__main__":
        main(sys.argv[1:])
    '''
    CODE = dedent(CODE).strip()

    # The robot program: real object files from clang (x86-64 Linux, -Os), compressed.
    ROBOT = {
        "start.o": (
            "eNqrd/VxY2JkZIABRgY7BgQPCSAJOkBJNqBgwAsQu/P4Dhsgxc/KgAvIATELw8f/6OJCYMwM5/NDaUkgFsBiDhOUZgFikK4/"
            "/yGAQa8ktaKEQa8oNScRzNSLLy5JLCphyE3MzGMAM/WSkxn0ikuKShKTgHRlLoimGKhD3YEOTkBpc9zBCOeDMBuauAMO+1jQ"
            "+DwE9PMTsJ8daia6fRugtASUZoX6kwNNXB8pTpBBAJROQLKXCYt+AMDBJvA="
        ),
        "main.o": (
            "eNqrd/VxY2JkZIABRgY7BgQPAV4gCTpASQ6gyuAXIPb+CpASEKvzOIQ6vJ8VJsR4I/pw8/+oHVFANr/P8cNg89kY8AN3IGZh"
            "+PgfXVwLiIUYmOF8dSgtBMQCWMwxBWIlJNt4oDQvDvXsOMSZoDQLEINs//MfAniQxFmQxIWRxFmRxOWRxNmQxBn0SlIrShiK"
            "MtMzShhyUtNKGNKLUlNLGPTSi/JLCxj0ilJzEsFK9HITM/MgqvXio0xzMnMzSzx9Mi0NXF0zMxlAknrJyQx6xSVFJYlJQLoy"
            "F0RTDPyh/kYHHdB0EY8mzoiFjy3eHXDYx4LGVyGgX52A/fJQM9Ht04AqTECKf5A/OaB8CSRaEIs7S6A0B5J+FiT3w2h9mPuZ"
            "UPWno6VLXO4PR0qDyKABSq9A0seExf0Ae0RcAg=="
        ),
        "move.o": (
            "eNqrd/VxY2JkZIABRgY7BgQPAQSYEWwHKMkPVBnwAsRuPsAUebiX5S+Irfnj/4HDOISDO3979NqCuGD5zvsQ6jhMdfTh5v9R"
            "O6KAHH6f44dzEhVyErkYwO7hYcAPOoGYheHjf3TxECBmYmCF85HNYUYShwEnsHoOHOo5MNTrgcOMF85nh9KaQCzEgAg0bigt"
            "ARZnwxBvBotzwsWVkMwTwOLfNLAaHgx3MkFpFrB7GRj+/IcAZHFWJHE2JH1sSOLcSOq5kMSFkMS5kcQlcdjLoFeSWlHCUFCU"
            "mVfCoFeUmpMIFtArykzPQBHISU0D8n30ikuKGPTSi/JLCyBa9eKjfMxKSovy4osy0UVyECKmOZm5mSWePpmWBq6umZnIJqck"
            "5iWnMuTml6XqJSczgCwoSUwC0pW5YLooPyWxJBEkbKhnyEApmAj1PzpIgEbABjRxRix8RmhcIAMHHPaxoPGVCejnJmC/HNRM"
            "dPsuMCLSLwjwQf3JwYAq7ofDfm8s+Qmb/UI49IcT6X5eHO5/gcX9bFjcb4PD/iQi3V+LQ38eWr7Gpb8Ch/thGTsByf2cWNxv"
            "CsSCWNLJEijNgaSfGyn9wOgEmPuZUPVPINL/C6FiRmjic9DKR3T9MHomUhmGDGD5RoERoZ4di/8ByTeleA=="
        ),
        "greet.o": (
            "eNqlUsFKw0AQnU0T24hS0UsvSlG8LlZPHiy9qBUK9qY33cZQhKQpcQ/1ZMGz/yT4M716VqibdZKMy4YeHJhM3subeZtkXs4H"
            "Fw5jkAeDLpSojFunvO/h1VfKYf/tLEMLLfoY9l81BOlphj5FSZqMErkOV20Rt6Eyuipd+Fya/J4+Y73A+d0N8jlew3qqch9q"
            "hb5J+rYsvi2V2+AV+ADroUrbcV2sDub38jd88twjfK738QxfyG8QfZ3od8j8GuFbFfN3Ce8SHrgMZxKm6eNEAk/DSGiCj9Mw"
            "VMSAP8kUomR8F4goooKJiEPQKh4EkMmkGKn6HOuqG3lHdSQPQooMdRT8d1zi+5qxwOVMDJ5ZMCN78Hd3q/9jHicr+psr/DnO"
            "NP16KDxC3MD3bJD9A72Ddv9rYy+r/Dcr/KconBF/z+J/jzOPjf6UzLf5M3JOx/Kd51jfid61+P8Aljh5Qw=="
        ),
        "custom.o": (
            "eNqrd/VxY2JkZIABRgY7BgQPAQKQBB2gJDtQZYBHry2I9wJERBx2TEnkYsAHVICYheHjf3RxXrDdrHA+jCUPxEIMzHBxfijN"
            "DsQCWMxngdJMUPznPwRwIsmzIIkz6JWkVpQwFBRl5pUw6PnoFZcUMegVpeYkgsX18hJzUxmSS4tL8nP1kpMZQNIliUlAujIX"
            "TBflpySWJIKEDfUMGagA9ICYGZsENPx9sQuj8EGYDU3cAYd9LGh8SQL6+QnYLwI1E92+C1DaAEqzQf3JAeVLQGk7qJlGaPr9"
            "0dIFuv0w2gwa7+ggAkpXIKnHZj8AGMA3pg=="
        ),
        "log.o": (
            "eNqrd/VxY2JkZIABRgY7BgQPAQKQBB2gJDtQZYBHry2I9wJERByOzslPj1VgwA00gJiF4eN/dHFesN2scD47lJYHYiUGZrg4"
            "P5K8ABbzWaA0ExT/+Q8BnEjyLEjiDHolqRUlDAVFmXklDHo+esUlRQx6Rak5iWBxPaB34pMTc3IYgAy95GQGkHxJYhKQrswF"
            "00X5KYkliSBhQz1DBsqBPhAzY5OAhr8fdmEUPgizoYk74LCPBY0vSUA/PwH7RaBmott3AUobQGk2qD85oHwJKG0PNdMITb8/"
            "WrpAtx9Gm0PjHR1EQOkKJPXY7AcAoco5Dw=="
        ),
        "print.o": (
            "eNqrd/VxY2JkZIABRgY7BgQPAR4gsR2gJCtQpUfnP4/jh/4DQUONGJDbG8RY+nUHyIT9IIKf9TADXiAMxCwMH/+ji/MCsRAD"
            "M5yvBGPolaRWlEBIvYKizLwSBjCpl5zMoFdcUlSSmASkK3NBNDWADBAzYxHfAKV10MQZsfBBmA1N3AGHfSxofHYC+pUI2K8C"
            "xExY7MmA0h5I+kDqOKB8CSgNABpXJG0="
        ),
    }
    # The line table that LLD wrote for the robot (--gc-sections --icf=all), read with llvm-dwarfdump.
    LINES = json.loads(r'''{
"base": 2101666,
"seqs": [
{"file": "start.cc", "names": ["_start"], "rows": [[0, 2, 0], [1, 2, 49], [6, 2, 49], [8, 2, 57], [15, 2, 57]]},
{"file": "main.cc", "names": ["main"], "rows": [[15, 2, 0], [16, 2, 25], [21, 2, 46], [31, 2, 41], [38, 2, 41], [40, 2, 64], [50, 2, 62], [52, 2, 34], [54, 2, 34]]},
{"file": "robot.h", "names": ["limit"], "rows": [[54, 2, 50], [65, 2, 43], [66, 2, 43]]},
{"file": "move.cc", "names": ["left", "right"], "rows": [[66, 5, 0], [67, 5, 26], [72, 5, 36], [75, 5, 19], [77, 5, 19]]},
{"file": "move.cc", "names": ["turn_l", "turn_r"], "rows": [[77, 3, 41], [86, 3, 45], [88, 3, 32], [89, 3, 32]]},
{"file": "greet.cc", "names": ["greet"], "rows": [[89, 4, 0], [90, 4, 20], [100, 4, 30], [105, 4, 42], [117, 4, 58], [122, 4, 66], [124, 4, 66]]},
{"file": "custom.cc", "names": ["name"], "rows": [[124, 2, 0], [125, 2, 26], [137, 2, 42], [139, 2, 42]]},
{"file": "log.cc", "names": ["log_call"], "rows": [[139, 2, 0], [140, 2, 30], [152, 2, 47], [154, 2, 47]]},
{"file": "print.cc", "names": ["print"], "rows": [[154, 2, 0], [164, 3, 22], [169, 3, 15], [175, 4, 3], [187, 5, 1], [188, 5, 1]]}
],
"sources": {
"start.cc": "extern \"C\" int main();\nextern \"C\" [[noreturn]] void _start() { int r = main(); asm volatile(\"syscall\" : : \"a\"(60), \"D\"(r)); __builtin_unreachable(); }",
"main.cc": "#include \"robot.h\"\nextern \"C\" int main() { greet(); return left(limit<90>(120)) + right(5); }",
"robot.h": "#define FAR __attribute__((noinline))\ntemplate <int Max> FAR int limit(int x) { return x > Max ? Max : x; }\nextern \"C\" {\nvoid greet(); int left(int); int right(int); void print(const char *);\n__attribute__((weak)) void log_call();\n}",
"move.cc": "#include \"robot.h\"\nextern \"C\" {\nFAR static int turn_l(int x) { return x * 7 + 1; }\nFAR static int turn_r(int x) { return x * 7 + 1; }\nint left(int x) { return turn_l(x) + 2; }\nint right(int x) { return turn_r(x) + 2; }\nint dance(int x) { print(\"la la\\n\"); return left(limit<90>(x)); }\n}",
"greet.cc": "#include \"robot.h\"\nextern \"C\" {\n__attribute__((weak)) void name() { print(\"robot\\n\"); }\nvoid greet() { if (log_call) log_call(); print(\"I am \"); name(); }\n}",
"custom.cc": "#include \"robot.h\"\nextern \"C\" void name() { print(\"Ada\\n\"); }",
"log.cc": "#include \"robot.h\"\nextern \"C\" void log_call() { print(\"[log] \"); }",
"print.cc": "#include \"robot.h\"\nextern \"C\" void print(const char *s) {\n  long n = 0; while (s[n]) n++;\n  asm volatile(\"syscall\" : : \"a\"(1), \"D\"(1), \"S\"(s), \"d\"(n) : \"rcx\", \"r11\", \"memory\");\n}"
}}''')
    # A recorded run of that robot: [address, stack, rdi, printed], and how far each instruction is from its frame's end.
    RUN = json.loads(r'''{
"moved": [[0, 8], [1, 16], [15, 8], [16, 16], [53, 8], [54, 8], [66, 8], [67, 16], [76, 8], [77, 8], [89, 8], [90, 16], [123, 8], [124, 8], [125, 16], [138, 8], [139, 8], [140, 16], [153, 8], [154, 8]],
"asm": {"0": "pushq %rax",
"1": "callq 0x2011b1 <main>",
"6": "movl %eax, %edi",
"8": "movl $0x3c, %eax",
"13": "syscall",
"15": "pushq %rbx",
"16": "callq 0x2011fb <greet>",
"21": "movl $0x78, %edi",
"26": "callq 0x2011d8 <limit>",
"31": "movl %eax, %edi",
"33": "callq 0x2011e4 <right>",
"38": "movl %eax, %ebx",
"40": "movl $0x5, %edi",
"45": "callq 0x2011e4 <right>",
"50": "addl %ebx, %eax",
"52": "popq %rbx",
"53": "retq",
"54": "cmpl $0x5a, %edi",
"57": "movl $0x5a, %eax",
"62": "cmovll %edi, %eax",
"65": "retq",
"66": "pushq %rax",
"67": "callq 0x2011ef <turn_l>",
"72": "addl $0x2, %eax",
"75": "popq %rcx",
"76": "retq",
"77": "leal (,%rdi,8), %eax",
"84": "subl %edi, %eax",
"86": "incl %eax",
"88": "retq",
"89": "pushq %rax",
"90": "cmpq $0x0, 0x105c(%rip) # 0x202260",
"98": "je 0x20120b <greet+0x10>",
"100": "callq 0x20122d <log_call>",
"105": "leaq -0x1076(%rip), %rdi # 0x20019c",
"112": "callq 0x20123c <print>",
"117": "callq 0x20121e <name>",
"122": "popq %rax",
"123": "retq",
"124": "pushq %rax",
"125": "leaq -0x1096(%rip), %rdi # 0x200190",
"132": "callq 0x20123c <print>",
"137": "popq %rax",
"138": "retq",
"139": "pushq %rax",
"140": "leaq -0x10a0(%rip), %rdi # 0x200195",
"147": "callq 0x20123c <print>",
"152": "popq %rax",
"153": "retq",
"154": "movq %rdi, %rsi",
"157": "movq $-0x1, %rdx",
"164": "cmpb $0x0, 0x1(%rsi,%rdx)",
"169": "leaq 0x1(%rdx), %rdx",
"173": "jne 0x201246 <print+0xa>",
"175": "movl $0x1, %eax",
"180": "movl $0x1, %edi",
"185": "syscall",
"187": "retq"},
"steps": [
[0,[],0,""],
[1,[0],0,""],
[15,[0,6],0,""],
[16,[0,6,0],0,""],
[89,[0,6,0,21],0,""],
[90,[0,6,0,21,0],0,""],
[98,[0,6,0,21,0],0,""],
[100,[0,6,0,21,0],0,""],
[139,[0,6,0,21,0,105],0,""],
[140,[0,6,0,21,0,105,0],0,""],
[147,[0,6,0,21,0,105,0],2097557,""],
[154,[0,6,0,21,0,105,0,152],2097557,""],
[157,[0,6,0,21,0,105,0,152],2097557,""],
[164,[0,6,0,21,0,105,0,152],2097557,""],
[169,[0,6,0,21,0,105,0,152],2097557,""],
[173,[0,6,0,21,0,105,0,152],2097557,""],
[175,[0,6,0,21,0,105,0,152],2097557,""],
[180,[0,6,0,21,0,105,0,152],2097557,""],
[185,[0,6,0,21,0,105,0,152],1,""],
[187,[0,6,0,21,0,105,0,152],1,"[log] "],
[152,[0,6,0,21,0,105,0],1,"[log] "],
[153,[0,6,0,21,0,105],1,"[log] "],
[105,[0,6,0,21,0],1,"[log] "],
[112,[0,6,0,21,0],2097564,"[log] "],
[154,[0,6,0,21,0,117],2097564,"[log] "],
[157,[0,6,0,21,0,117],2097564,"[log] "],
[164,[0,6,0,21,0,117],2097564,"[log] "],
[169,[0,6,0,21,0,117],2097564,"[log] "],
[173,[0,6,0,21,0,117],2097564,"[log] "],
[175,[0,6,0,21,0,117],2097564,"[log] "],
[180,[0,6,0,21,0,117],2097564,"[log] "],
[185,[0,6,0,21,0,117],1,"[log] "],
[187,[0,6,0,21,0,117],1,"[log] I am "],
[117,[0,6,0,21,0],1,"[log] I am "],
[124,[0,6,0,21,0,122],1,"[log] I am "],
[125,[0,6,0,21,0,122,1],1,"[log] I am "],
[132,[0,6,0,21,0,122,1],2097552,"[log] I am "],
[154,[0,6,0,21,0,122,1,137],2097552,"[log] I am "],
[157,[0,6,0,21,0,122,1,137],2097552,"[log] I am "],
[164,[0,6,0,21,0,122,1,137],2097552,"[log] I am "],
[169,[0,6,0,21,0,122,1,137],2097552,"[log] I am "],
[173,[0,6,0,21,0,122,1,137],2097552,"[log] I am "],
[175,[0,6,0,21,0,122,1,137],2097552,"[log] I am "],
[180,[0,6,0,21,0,122,1,137],2097552,"[log] I am "],
[185,[0,6,0,21,0,122,1,137],1,"[log] I am "],
[187,[0,6,0,21,0,122,1,137],1,"[log] I am Ada\n"],
[137,[0,6,0,21,0,122,1],1,"[log] I am Ada\n"],
[138,[0,6,0,21,0,122],1,"[log] I am Ada\n"],
[122,[0,6,0,21,0],1,"[log] I am Ada\n"],
[123,[0,6,0,21],1,"[log] I am Ada\n"],
[21,[0,6,0],1,"[log] I am Ada\n"],
[26,[0,6,0],120,"[log] I am Ada\n"],
[54,[0,6,0,31],120,"[log] I am Ada\n"],
[57,[0,6,0,31],120,"[log] I am Ada\n"],
[62,[0,6,0,31],120,"[log] I am Ada\n"],
[65,[0,6,0,31],120,"[log] I am Ada\n"],
[31,[0,6,0],120,"[log] I am Ada\n"],
[33,[0,6,0],90,"[log] I am Ada\n"],
[66,[0,6,0,38],90,"[log] I am Ada\n"],
[67,[0,6,0,38,90],90,"[log] I am Ada\n"],
[77,[0,6,0,38,90,72],90,"[log] I am Ada\n"],
[84,[0,6,0,38,90,72],90,"[log] I am Ada\n"],
[86,[0,6,0,38,90,72],90,"[log] I am Ada\n"],
[88,[0,6,0,38,90,72],90,"[log] I am Ada\n"],
[72,[0,6,0,38,90],90,"[log] I am Ada\n"],
[75,[0,6,0,38,90],90,"[log] I am Ada\n"],
[76,[0,6,0,38],90,"[log] I am Ada\n"],
[38,[0,6,0],90,"[log] I am Ada\n"],
[40,[0,6,0],90,"[log] I am Ada\n"],
[45,[0,6,0],5,"[log] I am Ada\n"],
[66,[0,6,0,50],5,"[log] I am Ada\n"],
[67,[0,6,0,50,633],5,"[log] I am Ada\n"],
[77,[0,6,0,50,633,72],5,"[log] I am Ada\n"],
[84,[0,6,0,50,633,72],5,"[log] I am Ada\n"],
[86,[0,6,0,50,633,72],5,"[log] I am Ada\n"],
[88,[0,6,0,50,633,72],5,"[log] I am Ada\n"],
[72,[0,6,0,50,633],5,"[log] I am Ada\n"],
[75,[0,6,0,50,633],5,"[log] I am Ada\n"],
[76,[0,6,0,50],5,"[log] I am Ada\n"],
[50,[0,6,0],5,"[log] I am Ada\n"],
[52,[0,6,0],5,"[log] I am Ada\n"],
[53,[0,6],5,"[log] I am Ada\n"],
[6,[0],5,"[log] I am Ada\n"],
[8,[0],671,"[log] I am Ada\n"],
[13,[0],671,"[log] I am Ada\n"]
]
}''')
    SOURCE = r'''
    // ---- robot.h ----
    #define FAR __attribute__((noinline))
    template <int Max> FAR int limit(int x) { return x > Max ? Max : x; }
    extern "C" {
    void greet(); int left(int); int right(int); void print(const char *);
    __attribute__((weak)) void log_call();
    }

    // ---- start.cc ----
    extern "C" int main();
    extern "C" [[noreturn]] void _start() { int r = main(); asm volatile("syscall" : : "a"(60), "D"(r)); __builtin_unreachable(); }

    // ---- main.cc ----
    #include "robot.h"
    extern "C" int main() { greet(); return left(limit<90>(120)) + right(5); }

    // ---- move.cc ----
    #include "robot.h"
    extern "C" {
    FAR static int turn_l(int x) { return x * 7 + 1; }
    FAR static int turn_r(int x) { return x * 7 + 1; }
    int left(int x) { return turn_l(x) + 2; }
    int right(int x) { return turn_r(x) + 2; }
    int dance(int x) { print("la la\n"); return left(limit<90>(x)); }
    }

    // ---- greet.cc ----
    #include "robot.h"
    extern "C" {
    __attribute__((weak)) void name() { print("robot\n"); }
    void greet() { if (log_call) log_call(); print("I am "); name(); }
    }

    // ---- custom.cc ----
    #include "robot.h"
    extern "C" void name() { print("Ada\n"); }

    // ---- log.cc ----
    #include "robot.h"
    extern "C" void log_call() { print("[log] "); }

    // ---- print.cc ----
    #include "robot.h"
    extern "C" void print(const char *s) {
      long n = 0; while (s[n]) n++;
      asm volatile("syscall" : : "a"(1), "D"(1), "S"(s), "d"(n) : "rcx", "r11", "memory");
    }

    // ---- loud.cc ----
    #include "robot.h"
    extern "C" void print(const char *s) {
      asm volatile("syscall" : : "a"(1), "D"(1), "S"("!"), "d"(1) : "rcx", "r11", "memory");
      long n = 0; while (s[n]) n++;
      asm volatile("syscall" : : "a"(1), "D"(1), "S"(s), "d"(n) : "rcx", "r11", "memory");
    }

    /* ---- Build, on any system with clang and LLD ----
    clang++ -target x86_64-linux-gnu -Os -fPIE -ffunction-sections -fno-exceptions \
        -fno-asynchronous-unwind-tables -ffreestanding -fno-optimize-sibling-calls -c *.cc
    llvm-ar rcs libio.a print.o
    ld.lld --gc-sections --icf=all -o robot start.o main.o move.o greet.o custom.o log.o libio.a
    python mini_linker.py --gc-sections --icf=all -o robot start.o main.o move.o greet.o custom.o log.o libio.a

    ---- With a shared library (section 5; on Linux) ----
    clang++ -target x86_64-linux-gnu -Os -fPIC -ffunction-sections -fno-exceptions \
        -fno-asynchronous-unwind-tables -ffreestanding -fno-optimize-sibling-calls -c log.cc print.cc loud.cc
    ld.lld -shared -soname libio.so -o libio.so log.o print.o
    ld.lld -shared -soname loud.so -o loud.so loud.o
    ld.lld -pie -z lazy --dynamic-linker /lib64/ld-linux-x86-64.so.2 -o robot start.o main.o move.o greet.o custom.o libio.so
    LD_LIBRARY_PATH=. ./robot
    LD_LIBRARY_PATH=. LD_PRELOAD=./loud.so ./robot

    ---- With debug information (section 6) ----
    Add -g to the first command, link again, then: llvm-symbolizer -e robot 0x...
    */
    '''
    SOURCE = dedent(SOURCE).strip()


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def run_reader_code(source, name, calls, limit=20000):
    """Run the reader's function on each set of arguments; stops endless loops."""
    scope, steps = {}, 0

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
    """The lines of mini_linker.py from one definition to another."""
    text = CODE[CODE.index(start) : CODE.index(end)].rstrip()
    return dedent(" " * 4 + text)


@app.function(hide_code=True)
def links():
    """Link the robot in all 16 ways with mini_linker.py, and describe the results."""
    linker_module = types.ModuleType("mini_linker")
    sys.modules["mini_linker"] = linker_module  # dataclasses look their module up
    exec(compile(CODE, "mini_linker.py", "exec"), linker_module.__dict__)  # noqa: S102
    files = {name: zlib.decompress(base64.b64decode(blob)) for name, blob in ROBOT.items()}
    short = {"_Z5limitILi90EEii": "limit", "_ZL6turn_li": "turn_l", "_ZL6turn_ri": "turn_r"}
    results = {}
    for custom, log, gc, icf in itertools.product([False, True], repeat=4):
        linker = linker_module.Linker(gc, icf)
        inputs = ["start.o", "main.o", "move.o", "greet.o", *["custom.o"] * custom, *["log.o"] * log]
        for name in [*inputs, "print.o"]:
            linker.add(name, files[name])
        image = linker.link()
        code = [s for s in linker.sections if s.kind == "code" and s.data]
        ident = {s: f"{short.get(s.name[6:], s.name[6:])}@{s.file}" for s in code}
        parts = []
        for s in code:
            holes = []
            for offset, kind, target, addend in s.holes:
                name = short.get(target.name, target.name)
                if target.section and target.section.kind == "strings":
                    text = target.section.data[target.value :].split(b"\0")[0].decode()
                    to, name = "", json.dumps(text)
                else:
                    to = ident.get(target.section, "")
                    name = name or to.split("@")[0]
                holes.append([offset, name, to, addend, kind])
            parts.append(
                {
                    "id": ident[s],
                    "file": s.file,
                    "name": ident[s].split("@")[0],
                    "size": len(s.data),
                    "hex": s.data.hex(),
                    "live": s.live,
                    "twin": ident.get(s.twin, ""),
                    "address": s.address,
                    "holes": holes,
                    "groups": [r.get(s, -1) for r in linker.rounds],
                }
            )
        key = "".join("01"[v] for v in (custom, log, gc, icf))
        results[key] = {
            "parts": parts,
            "code": sum(len(s.data) for s in linker.output if s.kind == "code"),
            "file": len(image),
        }
    return results


@app.class_definition(hide_code=True)
class Holes(anywidget.AnyWidget):
    """Order the files, then watch what the linker writes into the holes of main()."""

    _esm = (
        BASE
        + MORE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 268" }), say = div("say"), [kn, show] = knobs(model, [["base", "Program starts at", 0, 8, 1, v => "0x" + (0x400000 + v * 0x1000).toString(16)]]);
      box.append(kn, svg, say); el.append(box); say.style.minHeight = "4.4em"; const hex = v => "0x" + v.toString(16);
      const draw = () => { show(); svg.replaceChildren(); const parts = model.get("parts"), order = model.get("order"), base = 0x400000 + model.get("base") * 0x1000; let at = base; const where = {}, files = order.map(f => { const mine = parts.filter(p => p.file === f), from = at; mine.forEach(p => { where[p.id] = at; at += p.size; }); return { f, mine, from, size: at - from }; });
        const K = 736 / (at - base), X = a => 2 + (a - base) * K, main = parts.find(p => p.name === "main"), M = where[main.id], pick = main.holes[Math.min(model.get("pick"), main.holes.length - 1)];
        svg.append(make("text", { x: 2, y: 14 }, "the program in memory (drag the files)"));
        const boxes = files.map(({ f, mine, from, size }) => { const g = make("g"); g.append(make("rect", { x: X(from), y: 24, width: size * K - 3, height: 66, rx: 6, fill: "#8a8f98", "fill-opacity": .16, stroke: "#8a8f98", "stroke-opacity": .5 }), Object.assign(make("text", { x: X(from) + 5, y: 40, "font-weight": 700 }, f)));  if (size * K < 60) g.lastChild.style.fontSize = "11px";
          mine.forEach(p => { const on = p.id === pick[2] || p === main; g.append(make("rect", { x: X(where[p.id]) + 2, y: 50, width: p.size * K - 6, height: 34, rx: 3, fill: C.work, "fill-opacity": on ? .95 : .35 })); if (p.size * K > 34) { const t = make("text", { x: X(where[p.id]) + p.size * K / 2 - 1, y: 71, "text-anchor": "middle", class: "halo" }, p.name); g.append(t); } }); svg.append(g); return { node: g, x: X(from), w: size * K }; });
        sorter(svg, svg, order, boxes, (a, b) => { model.set("order", moved(order, a, b)); model.save_changes(); });
        const P = M + pick[0], S = where[pick[2]], a = X(P), b = X(S); svg.append(make("path", { d: `M ${a} 92 C ${a} 128, ${b} 128, ${b} 96`, fill: "none", stroke: C.send, "stroke-width": 2.5 }), make("polygon", { points: path([[b, 90], [b - 5, 99], [b + 5, 99]]), fill: C.send }));
        svg.append(make("text", { x: 2, y: 146 }, "the bytes of main (click an orange hole)")); const bytes = main.hex.match(/../g), out = [...bytes]; main.holes.forEach(([o, , to, add]) => { const v = (where[to] + add - (M + o)) >>> 0; range(4, i => { out[o + i] = ((v >>> (8 * i)) & 255).toString(16).padStart(2, "0"); }); });
        const w = 30, col = 24; out.forEach((h, i) => { const hole = main.holes.findIndex(q => i >= q[0] && i < q[0] + 4), x = 4 + i % col * w, y = 156 + Math.floor(i / col) * 32, on = main.holes[hole] === pick, g = make("g"); g.append(make("rect", { x, y, width: w - 3, height: 26, rx: 3, fill: hole < 0 ? C.work : C.send, "fill-opacity": hole < 0 ? .22 : on ? .95 : .4 })); const t = make("text", { x: x + w / 2 - 1.5, y: y + 17, "text-anchor": "middle" }, h); t.style.fontFamily = mono; if (on) t.style.fill = "#fff"; g.append(t);
          if (hole >= 0) { g.style.cursor = "pointer"; g.addEventListener("click", () => { model.set("pick", hole); model.save_changes(); }); } svg.append(g); });
        svg.append(make("text", { x: 4, y: 240 }, "blue: finished machine code  ·  orange: holes, 4 bytes each, all zero in main.o"));
        const v = S + pick[3] - P; say.innerHTML = `<b>This call needs ${pick[1]}.</b> It lives at ${hex(S)}, the hole at ${hex(P)}. A call counts from the end of its hole, 4 bytes later:<br>${hex(S)} − 4 − ${hex(P)} = <b>${v}</b>, stored as <b style="font-family:${mono}">${range(4, i => ((v >>> (8 * i)) & 255).toString(16).padStart(2, "0")).join(" ")}</b>. ` + (v < 0 ? "Negative: jump back." : "Jump forward."); };
      return listen(model, ["order", "base", "pick", "parts"], draw);
    } };
    """
    )
    _css = BASE_CSS
    parts = traitlets.List([]).tag(sync=True)
    order = traitlets.List(["start.o", "main.o", "move.o", "greet.o", "print.o"]).tag(sync=True)
    base = traitlets.Int(0).tag(sync=True)
    pick = traitlets.Int(2).tag(sync=True)


@app.class_definition(hide_code=True)
class Duel(anywidget.AnyWidget):
    """Two files offer the same name. Which definition does LLD use?"""

    _esm = (
        BASE
        + MORE
        + r"""
    const KINDS = [["none", "nothing"], ["strong", "strong"], ["weak", "weak"], ["comdat", "COMDAT"], ["common", "common"], ["local", "static"], ["arstrong", "strong, in an archive"], ["arweak", "weak, in an archive"]];
    const LINES = { none: "", strong: "int x = N;", weak: "__attribute__((weak))\nint x = N;", comdat: "inline int x = N;\n// C++, in a header", common: "int x;\n// C before 2020", local: "static int x = N;", arstrong: "int x = N;", arweak: "__attribute__((weak))\nint x = N;" };
    const RANK = { strong: 3, common: 2, weak: 1, comdat: 1 };
    // LLD's rules, in the order in which it reads the files.
    const settle = (a, b, ref) => { let now = null, lazy = null, need = ref === "strong"; const log = [];
      const put = (who, k) => { const r = RANK[k]; if (!now) { now = { who, k, r }; return true; } if (now.r === 3 && r === 3) return false; if (now.r === 2 && r === 2) { now.tie = true; return true; } if (r > now.r) now = { who, k, r }; return true; };
      for (const [who, k] of [["a", a], ["b", b]]) { if (k === "none" || k === "local") continue; const bare = k.replace("ar", ""); if (k.startsWith("ar")) { if (now || lazy) { log.push(who); continue; } if (!need) { lazy = who; log.push(who); continue; } } if (!put(who, bare)) return { out: "duplicate" }; }
      return now ? { out: "win", ...now, idle: log } : { out: need ? "undefined" : "zero", idle: log }; };
    export { settle };
    export default { render({ model, el }) {
      const box = div("pg"), grid = div(""), say = div("say"); grid.style.cssText = "display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-bottom:8px"; say.style.minHeight = "4.4em";
      const card = (title, key, list) => { const d = div(""), h = document.createElement("b"), pre = document.createElement("pre"), sel = document.createElement("select"); h.textContent = title; sel.setAttribute("aria-label", title); sel.style.cssText = "display:block;font:inherit;margin:6px 0;width:100%;padding:3px;color:inherit;background:light-dark(#fff,#23282b);border:1px solid #a44bb3;border-radius:6px"; list.forEach(([v, t]) => { const o = document.createElement("option"); o.value = v; o.textContent = t; sel.append(o); }); sel.addEventListener("change", () => { model.set(key, sel.value); model.save_changes(); }); pre.style.cssText = `font:13px/1.45 ${mono};margin:0;min-height:3em;white-space:pre-wrap`; d.style.cssText = "border:2px solid #8a8f9855;border-radius:8px;padding:9px 11px"; d.append(h, sel, pre); grid.append(d); return { d, sel, pre }; };
      const R = card("main.o uses x", "ref", [["strong", "needs x"], ["weak", "x is optional (weak reference)"]]), A = card("a.o or liba.a offers", "a", KINDS), B = card("b.o or libb.a offers", "b", KINDS); box.append(grid, say); el.append(box);
      const draw = () => { const a = model.get("a"), b = model.get("b"), ref = model.get("ref"), r = settle(a, b, ref); [[R, ref], [A, a], [B, b]].forEach(([c, v]) => { c.sel.value = v; }); R.pre.textContent = ref === "strong" ? "extern int x;\nreturn x;" : "extern int x\n  __attribute__((weak));\nif (&x) return x;"; A.pre.textContent = LINES[a].replace("N", "1"); B.pre.textContent = LINES[b].replace("N", "2");
        const color = (who, k) => r.out === "duplicate" ? C.bad : r.who === who ? C.good : "#8a8f9855"; A.d.style.borderColor = color("a", a); B.d.style.borderColor = color("b", b); R.d.style.borderColor = r.out === "undefined" ? C.bad : "#8a8f9855"; [[A, "a"], [B, "b"]].forEach(([c, w]) => { c.d.style.opacity = r.out === "win" && r.who !== w ? .6 : 1; });
        const file = w => `${w}'s`, other = r.who === "a" ? b : a; let why = "";
        if (r.out === "duplicate") why = "<b>Error: duplicate symbol x.</b> Two strong definitions: the linker refuses to guess.";
        else if (r.out === "undefined") why = "<b>Error: undefined symbol x.</b> " + (a === "local" || b === "local" ? "A static name is private to its file; the linker doesn't show it to others." : "Nobody defines it.");
        else if (r.out === "zero") why = "<b>x gets address 0, and there is no error.</b> That is what a weak reference is for: the program can test it. " + (r.idle.length ? "The archive has a definition, but a weak reference doesn't pull it out." : "");
        else { const v = r.k === "common" ? 0 : r.who === "a" ? 1 : 2; why = `<b>${r.who} wins: x = ${v}.</b> `; if (r.tie) why += "Common symbols never clash: they are merged, and the largest size wins. "; else if (r.k === "common") why += "A common symbol is a wish: “reserve zeroed space, unless someone gives a real value”. Only a strong definition beats it. "; else if (RANK[other] === 1 && r.r === 1) why += "Equal rank: the first one stays" + (a === "comdat" && b === "comdat" ? ", and the whole second copy is thrown away. " : ". "); else if (RANK[other] && r.r > RANK[other]) why += "A stronger definition replaces a weaker one, whatever the order. "; if (r.idle.length) why += "The archive member stays on the shelf: it isn't needed (any more)."; else if (other === "local") why += "The other file keeps its private x."; }
        say.innerHTML = why; };
      return listen(model, ["a", "b", "ref"], draw);
    } };
    """
    )
    _css = BASE_CSS
    a = traitlets.Unicode("weak").tag(sync=True)
    b = traitlets.Unicode("strong").tag(sync=True)
    ref = traitlets.Unicode("strong").tag(sync=True)


@app.class_definition(hide_code=True)
class Scan(anywidget.AnyWidget):
    """The command line, read by a one-pass linker or by LLD."""

    _esm = (
        BASE
        + MORE
        + r"""
    const HAS = { "main.o": [["main", ["draw"]]], "libui.a": [["draw", ["font"]], ["color", []]], "libfont.a": [["font", ["color"]]] };
    const scan = (line, remember) => { const have = new Set(), need = new Set(), shelf = new Set(), steps = []; let took;
      const load = n => { if (have.has(n)) return; have.add(n); need.delete(n); shelf.delete(n); took.push(n); const all = Object.values(HAS).flat(); all.find(m => m[0] === n)[1].forEach(q => { if (!have.has(q)) { need.add(q); if (shelf.has(q)) load(q); } }); };
      line.forEach(f => { took = []; if (f === "main.o") load("main"); else { if (remember) HAS[f].forEach(m => { if (!have.has(m[0])) shelf.add(m[0]); }); let again = true; while (again) { again = false; HAS[f].forEach(m => { if (need.has(m[0])) { load(m[0]); again = true; } }); } } steps.push({ f, took, need: [...need], have: [...have] }); });
      return steps; };
    export { scan };
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 190" }), say = div("say"), WAY = choose(model, "remember", [[false, "One pass (traditional)"], [true, "Remember the archives (LLD)"]]), more = button("Add libui.a again", () => { const l = model.get("line"); model.set("line", l.filter(f => f === "libui.a").length > 1 ? ["main.o", "libui.a", "libfont.a"] : [...l, "libui.a"]); model.save_changes(); }); bar.append(...WAY.map(m => m[1]), more); box.append(bar, svg, say); el.append(box);
      const draw = () => { press(WAY, model.get("remember")); const line = model.get("line"), steps = scan(line, model.get("remember")), W = 740 / line.length, twice = line.length > 3; more.textContent = twice ? "Start over" : "Add libui.a again"; svg.replaceChildren();
        const boxes = line.map((f, i) => { const g = make("g"), x = i * W + 3; g.append(make("rect", { x, y: 4, width: W - 18, height: 84, rx: 7, fill: "#8a8f98", "fill-opacity": .14, stroke: C.now, "stroke-opacity": .6 }), make("text", { x: x + 9, y: 23, class: "big" }, f)); HAS[f].forEach(([n, q], k) => { const now = steps[i].took.includes(n), later = !now && steps.some((s, j) => j > i && s.took.includes(n)) && line.indexOf(f) === i && line.lastIndexOf(f) === i, on = now || later; g.append(make("rect", { x: x + 8, y: 32 + k * 27, width: W - 34, height: 23, rx: 4, fill: on ? C.good : "#8a8f98", "fill-opacity": on ? .85 : .25 })); const t = make("text", { x: x + 14, y: 48 + k * 27 }, n + (q.length ? "  needs " + q[0] : "")); if (on) t.style.fill = "#fff"; g.append(t); });
          if (i < line.length - 1) arrow(svg, x + W - 15, 46, x + W - 4, 46, "#8a8f98", 2); svg.append(g); return { node: g, x: i * W, w: W }; });
        sorter(svg, svg, line.map((f, i) => f + (line.indexOf(f) < i ? " again" : "")), boxes, (a, b) => { model.set("line", moved(line, a, b)); model.save_changes(); });
        svg.append(make("text", { x: 3, y: 112 }, "after reading it:")); steps.forEach((s, i) => { const x = i * W + 3; svg.append(make("text", { x, y: 134 }, "loaded " + (s.took.length ? "+ " + s.took.join(", ") : "nothing"))); const t = make("text", { x, y: 154, "font-weight": 700 }, s.need.length ? "missing: " + s.need.join(", ") : "nothing missing"); t.style.fill = s.need.length ? C.send : C.good; svg.append(t); });
        const end = steps.at(-1), bad = end.need.length || !end.have.includes("main"); say.innerHTML = bad ? `<b style="color:${C.bad}">Error: undefined symbol ${end.need[0]}.</b> ` + (Object.entries(HAS).some(([f, m]) => line.includes(f) && m.some(q => q[0] === end.need[0])) ? "Its archive is right there on the command line, but it was read before anyone asked, and then forgotten." : "") : `<b>Linked: ${end.have.join(", ")}.</b> ` + (model.get("remember") ? "In every order: a name seen in an archive is kept as “lazy”, and loaded the moment someone needs it." : "This order works. Try another."); };
      return listen(model, ["line", "remember"], draw);
    } };
    """
    )
    _css = BASE_CSS
    line = traitlets.List(["main.o", "libui.a", "libfont.a"]).tag(sync=True)
    remember = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Keep(anywidget.AnyWidget):
    """The robot as a graph: which functions stay, and which are the same?"""

    _esm = (
        BASE
        + MORE
        + r"""
    const AT = { "_start": [48, 162], "main": [152, 162], "greet": [268, 103], "limit": [268, 162], "left": [268, 222], "right": [268, 290], "turn_l": [450, 246], "turn_r": [450, 300], "dance": [450, 178], "name@greet.o": [450, 26], "name@custom.o": [450, 78], "log_call": [450, 128], "print": [650, 103] };
    const TONE = ["#2f7fe0", "#c9940a", "#15a88a", "#d05f9f", "#7a6ff0", "#e8650a", "#57a639", "#00a3c7", "#b0603a", "#8b8fd8", "#a5a01c", "#4f9d8f", "#c05050"];
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 322" }), say = div("say"), [g1, s1] = flip(model, "gc", "Drop what nobody needs"), [g2, s2] = flip(model, "custom", "custom.o"), [g3, s3] = flip(model, "log", "log.o"), FOLD = ["off", "same bytes?", "same targets?", "merge"], [kn, show] = knobs(model, [["fold", "Fold equal functions", 0, 3, 1, v => FOLD[v]]]); bar.append(g1, label("also link:"), g2, g3); kn.querySelector("b").style.minWidth = "95px"; box.append(bar, kn, svg, say); el.append(box); say.style.minHeight = "4.4em";
      const draw = () => { show(); s1(); s2(); s3(); svg.replaceChildren(); const f = model.get("fold"), key = [model.get("custom"), model.get("log"), model.get("gc"), f > 0].map(Number).join(""), { parts } = model.get("links")[key], pos = p => AT[p.id] || AT[p.name], W = 92, H = 34, gc = model.get("gc");
        const byId = Object.fromEntries(parts.map(p => [p.id, p])), round = f === 1 ? 0 : 1, count = {}; parts.forEach(p => { if (f && p.live) { const k = p.groups[round]; count[k] = (count[k] || 0) + 1; } }); const shared = Object.keys(count).filter(k => count[k] > 1), seen = new Set();
        parts.forEach(p => p.holes.forEach(([, , to]) => { if (!to || seen.has(p.id + to)) return; seen.add(p.id + to); let t = byId[to]; const from = f === 3 && p.twin ? null : p; if (!from) return; if (f === 3 && t.twin) t = byId[t.twin]; const [x1, y1] = pos(p), [x2, y2] = pos(t), straight = Math.abs(x2 - x1) < W, a = straight ? [x1, y1 + (y2 > y1 ? H / 2 : -H / 2)] : [x1 + (x2 > x1 ? W / 2 : -W / 2), y1], b = straight ? [x2, y2 + (y2 > y1 ? -H / 2 : H / 2)] : [x2 - (x2 > x1 ? W / 2 : -W / 2), y2]; const g = make("g", { opacity: p.live ? .95 : .25 }); arrow(g, ...a, ...b, C.send, 1.6); svg.append(g); }));
        parts.forEach(p => { const [x, y] = pos(p), k = p.groups[round], same = f && p.live && count[k] > 1, gone = !p.live || (f === 3 && p.twin), g = make("g", { opacity: gone ? .35 : 1 }); g.append(make("rect", { x: x - W / 2, y: y - H / 2, width: W, height: H, rx: 6, fill: !p.live ? "#8a8f98" : f ? (same ? TONE[1 + shared.indexOf(String(k)) % 12] : "#8a8f98") : C.work, "fill-opacity": f && !same ? .45 : .85, stroke: gone ? C.bad : "none", "stroke-dasharray": "4 3" })); const t = make("text", { x, y: y - 1, "text-anchor": "middle", "font-weight": 700 }, p.name), u = make("text", { x, y: y + 12, "text-anchor": "middle" }, (p.id === "name@greet.o" ? "weak, " : "") + p.size + " bytes"); t.style.fill = u.style.fill = "#fff"; u.style.fontSize = "10px"; g.append(t, u); svg.append(g); });
        const live = parts.filter(p => p.live && !(f === 3 && p.twin)), size = total(live, p => p.size), dead = parts.filter(p => !p.live).map(p => p.id === "name@greet.o" ? "the weak name" : p.name), all = total(parts, p => p.size), names = shared.map(k => parts.filter(p => p.live && p.groups[round] === +k).map(p => p.name).join(" = "));
        say.innerHTML = `<b>${size} of ${all} bytes of code stay.</b> ` + (f === 0 ? (gc ? `Starting at _start and following the calls never reaches ${dead.join(" or ") || "—"}.` : "Everything given is kept, needed or not.") : f === 1 ? `Same bytes, with holes in the same places: ${names.join("; ")}. But where do the holes point?` : f === 2 ? `Holes must lead to equal functions too. Left over: ${names.join("; ")}.` + (model.get("custom") && model.get("log") ? " name and log_call print different texts, so they part." : "") : `One copy of each group stays, and all calls go there: ${names.join("; ")}.`); };
      return listen(model, ["gc", "custom", "log", "fold", "links"], draw);
    } };
    """
    )
    _css = BASE_CSS
    links = traitlets.Dict({}).tag(sync=True)
    gc = traitlets.Bool(True).tag(sync=True)
    custom = traitlets.Bool(True).tag(sync=True)
    log = traitlets.Bool(True).tag(sync=True)
    fold = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Passes(anywidget.AnyWidget):
    """LLD's components, and which of them each pass reads and writes."""

    _esm = (
        BASE
        + MORE
        + r"""
    const BOX = { files: [8, 40, 150, 62, "InputFile", "one per .o, .a, .so"], symtab: [8, 160, 150, 62, "SymbolTable", "name → Symbol"], symbols: [204, 160, 150, 62, "Symbol", "one per name"], sections: [204, 40, 150, 62, "InputSection", "bytes and holes"], synth: [400, 160, 150, 62, "Synthetic sections", "GOT, PLT, strings"], out: [400, 40, 150, 62, "OutputSection", ".text, .data, …"], file: [596, 100, 136, 62, "Program", "bytes on disk"] };
    // [title, function in LLD, reads, writes, what happens, the robot]
    const PASS = [
      ["Read files, settle names", "parseFiles", ["files"], ["symtab", "symbols", "files"], "Each name is looked up once; from then on, everyone holds a pointer to its Symbol. Archive members are loaded when needed.", "7 files, one of them from the archive. name: greet.o's weak one loses to custom.o's."],
      ["Cut files into sections", "initSectionsAndLocalSyms", ["files"], ["sections"], "Second copies of COMDAT groups are left out here.", "limit came in main.o and move.o. The second copy is gone."],
      ["Compile once more (optional)", "compileBitcodeFiles", ["files", "symbols"], ["files", "sections", "symbols"], "Link-time optimization: if files hold the compiler's half-finished code, it now sees the whole program and compiles it.", "Not used."],
      ["Drop the unneeded", "markLive", ["sections", "symbols"], ["sections"], "Follow the holes from the entry point (section 3).", "dance and the weak name are dropped."],
      ["Prepare extra tables", "createSyntheticSections", ["symbols"], ["synth"], "Sections that no compiler wrote: tables of addresses, of strings, of symbols.", "A table of strings, and an empty GOT."],
      ["Group the sections", "processSectionCommands, addOrphanSections", ["sections"], ["out"], "By name and permissions, or as a linker script says. All code goes together, all data goes together.", ".text gets all functions."],
      ["Merge strings", "finalizeInputSections", ["sections"], ["synth"], "Equal texts are stored once.", "“I am ”, “Ada”, “[log] ”"],
      ["Fold equal functions (optional)", "doIcf", ["sections", "symbols"], ["sections"], "Split into groups until nothing changes (section 3).", "left = right, turn_l = turn_r."],
      ["Look at every hole", "scanRelocations", ["sections", "symbols"], ["synth"], "Nothing is filled yet. Does the hole need a table entry? If so, reserve one.", "greet asks “is there a log_call?” through one GOT entry."],
      ["Give out addresses", "finalizeAddressDependentContent", ["out", "synth"], ["out", "symbols"], "Sizes are known, so addresses follow. If a call is too far for its hole, add a stepping stone (thunk) and lay out again.", "All within 400 bytes: no thunks."],
      ["Copy and fill the holes", "writeSections", ["out", "sections", "symbols", "synth"], ["file"], "Each section is copied to its place, and its holes are filled (section 1).", "Done: a program that says “[log] I am Ada”."],
    ];
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 250" }), say = div("say"), go = d => () => { model.set("step", clamp(model.get("step") + d, 0, PASS.length - 1)); model.save_changes(); }, back = button("‹ Back", go(-1)), next = button("Next pass ›", go(1)), at = label(""); bar.append(back, next, at); box.append(bar, svg, say); el.append(box); say.style.minHeight = "7em";
      const draw = () => { const n = model.get("step"), [title, fn, reads, writes, text, robot] = PASS[n]; svg.replaceChildren(); back.disabled = n === 0; next.disabled = n === PASS.length - 1; at.textContent = `${n + 1} of ${PASS.length}`;
        svg.append(make("text", { x: 8, y: 18, class: "big" }, title)); const t = make("text", { x: 732, y: 18, "text-anchor": "end" }, fn + (fn.includes(",") ? "" : "()")); t.style.fontFamily = mono; svg.append(t);
        const mid = k => [BOX[k][0] + BOX[k][2] / 2, BOX[k][1] + BOX[k][3] / 2], edge = (k, [tx, ty]) => { const [x, y] = mid(k), dx = tx - x, dy = ty - y, s = Math.min(BOX[k][2] / 2 / Math.abs(dx || 1e-9), BOX[k][3] / 2 / Math.abs(dy || 1e-9)); return [x + dx * s, y + dy * s]; };
        reads.forEach(r => writes.forEach(w => { if (r !== w) { const a = edge(r, mid(w)), b = edge(w, mid(r)); arrow(svg, ...a, ...b, C.send, 2); } }));
        Object.entries(BOX).forEach(([k, [x, y, w, h, name, sub]]) => { const R = reads.includes(k), Q = writes.includes(k); svg.append(make("rect", { x, y, width: w, height: h, rx: 8, fill: Q ? C.good : R ? C.send : "#8a8f98", "fill-opacity": Q ? .85 : R ? .75 : .16, stroke: Q && R ? C.send : "none", "stroke-width": 4 })); const a = make("text", { x: x + w / 2, y: y + 27, "text-anchor": "middle", class: "big" }, name), b = make("text", { x: x + w / 2, y: y + 45, "text-anchor": "middle" }, sub); if (Q || R) a.style.fill = b.style.fill = "#fff"; svg.append(a, b); });
        svg.append(make("text", { x: 8, y: 246 }, "orange: read  ·  green: written  ·  green with an orange edge: both"));
        say.innerHTML = `${text}<br><b>The robot:</b> ${robot}`; };
      return listen(model, ["step"], draw);
    } };
    """
    )
    _css = BASE_CSS
    step = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Start(anywidget.AnyWidget):
    """The dynamic loader starts the robot: load libraries, fill the tables, answer calls."""

    _esm = (
        BASE
        + MORE
        + r"""
    // What happens, in order. Returns every state of the tables, the output and the questions asked.
    const play = (lazy, loud) => {
      const first = name => name === "print" && loud ? "loud.so" : "libio.so";
      const table = { "robot log_call?": null, "robot log_call": null, "robot print": null, "libio.so print": null }, list = []; let out = "", asked = 0;
      const add = (title, text, arrows, mapped, hot = []) => list.push({ title, text, arrows, mapped, hot, out, asked, table: { ...table } });
      const libs = loud ? "loud.so and libio.so" : "libio.so";
      add("The system starts a helper first", "The robot's file names a helper: the <b>dynamic loader</b>. The system puts both in memory, at random addresses, and starts the loader.", [], ["robot", "loader"]);
      add("Load the libraries", loud ? "The robot's file only asks for libio.so. The user asked for loud.so, and that one goes to the front of the line." : "The robot's file has a list of libraries it needs. The loader finds libio.so on the disk and puts it in memory, also at a random address.", [["loader", "", "libio.so", ""], ...(loud ? [["loader", "", "loud.so", ""]] : [])], ["robot", "loader", "loud.so", "libio.so"]);
      const all = ["robot", "loader", "loud.so", "libio.so"];
      table["robot log_call?"] = "libio.so"; for (const k of ["robot log_call", "robot print", "libio.so print"]) table[k] = lazy ? "ask" : first(k.split(" ")[1]);
      add("Fill the tables", (lazy ? "Entries for calls get a note for now: ask the loader. But greet compares log_call? with 0, so that one needs its address at once. " : "For each entry, the loader searches the files in line, and the first that has the name wins. ") + "The code itself isn't touched.", Object.keys(table).map(k => ["loader", "", k.split(" ")[0], k.split(" ")[1]]), all, Object.keys(table));
      const call = (from, name, then) => { const k = `${from} ${name}`, to = first(name); let s = "";
        const trail = table[k] === "ask" ? [[from, name, "loader", ""], ["loader", "", to, name]] : [[from, name, to, name]];
        if (table[k] === "ask") { asked++; table[k] = to; s = `The entry says “ask the loader”. The loader looks up ${name}, <b>writes the address into the table</b>, and jumps there.`; } else s = `The entry holds the address of ${name}, so the call goes straight to ${to}.`;
        if (then) out += (to === "loud.so" ? "!" : "") + then; add(`${from === "robot" ? "The robot" : from} calls ${name}`, s, trail, all, [k]); };
      call("robot", "log_call"); call("libio.so", "print", "[log] ");
      if (loud) list[list.length - 1].text += " Even libio.so's own call ends up in loud.so.";
      call("robot", "print", "I am "); call("robot", "print", "Ada");
      return list; };
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), bar2 = div("bar"), svg = make("svg", { viewBox: "0 0 740 272" }), say = div("say");
      const LAST = play(false, false).length - 1, go = d => () => { model.set("step", clamp(model.get("step") + d, 0, LAST)); model.save_changes(); };
      const back = button("‹ Back", go(-1)), next = button("Next step ›", go(1)), at = label(""), lz = choose(model, "lazy", [[false, "Fill all entries at the start"], [true, "Ask at the first call"]]), [pre, showPre] = flip(model, "loud", "Preload loud.so");
      bar.append(...lz.map(x => x[1]), pre); bar2.append(back, next, at); box.append(bar, bar2, svg, say); el.append(box); say.style.minHeight = "5.8em";
      const draw = () => { const loud = model.get("loud"), lazy = model.get("lazy"), n = clamp(model.get("step"), 0, LAST), s = play(lazy, loud)[n]; svg.replaceChildren(); press(lz, lazy); showPre(); back.disabled = n === 0; next.disabled = n === LAST; at.textContent = `${n + 1} of ${LAST + 1}`;
        svg.append(make("text", { x: 4, y: 16, class: "big" }, s.title));
        const B = { robot: [4, 30, 226, 196, "0x55d0c41e2000"], loader: [262, 30, 168, 56, "0x7f3a90c5b000"], "loud.so": [462, 30, 274, 64, "0x7f3a90a17000"], "libio.so": [462, 112, 274, 114, "0x7f3a907f4000"] }, spot = {};
        const cell = (o, k, x, y, w, text, color, faint) => { svg.append(make("rect", { x, y, width: w, height: 24, rx: 4, fill: color, "fill-opacity": faint ? .3 : .85 })); const t = make("text", { x: x + 8, y: y + 16 }, text); if (!faint) t.style.fill = "#fff"; svg.append(t); spot[k] = [x, y, w, 24]; };
        Object.entries(B).forEach(([o, [x, y, w, h, a]]) => { if (o === "loud.so" && !loud) return; const on = s.mapped.includes(o);
          const g = make("g", { opacity: on ? 1 : .35 }); g.append(make("rect", { x, y, width: w, height: h, rx: 8, fill: "#8a8f98", "fill-opacity": .13, stroke: "#8a8f98", "stroke-dasharray": on ? "none" : "4 3" }), make("text", { x: x + 9, y: y + 18, class: "big" }, o), make("text", { x: x + w - 9, y: y + 18, "text-anchor": "end" }, on ? a : "on the disk")); svg.append(g); spot[`${o} `] = [x, y, w, h]; });
        svg.append(make("text", { x: 271, y: 73 }, "finds files and names"));
        const entry = (o, name, x, y, w) => { const k = `${o} ${name}`, v = s.table[k]; cell(o, `T${k}`, x, y, w, `${name} → ${v === "ask" ? "ask the loader" : v ?? "empty"}`, v && v !== "ask" ? C.good : C.send, !s.mapped.includes(o)); if (s.hot.includes(k)) svg.append(make("rect", { x: x - 2, y: y - 2, width: w + 4, height: 28, rx: 5, fill: "none", stroke: C.now, "stroke-width": 3 })); };
        cell("robot", "Frobot greet", 14, 58, 98, "greet", C.work); cell("robot", "Frobot name", 120, 58, 98, "name", C.work);
        svg.append(make("text", { x: 14, y: 108 }, "table")); entry("robot", "log_call?", 14, 116, 204); entry("robot", "log_call", 14, 146, 204); entry("robot", "print", 14, 176, 204);
        const up = s.mapped.includes("libio.so"); cell("libio.so", "Flibio.so log_call", 472, 140, 122, "log_call", C.work, !up); cell("libio.so", "Flibio.so print", 604, 140, 122, "print", C.work, !up); svg.append(make("text", { x: 472, y: 182 }, "table")); entry("libio.so", "print", 472, 190, 254);
        if (loud) cell("loud.so", "Floud.so print", 604, 60, 122, "print (adds a !)", C.work, !up);
        const side = (r, right, dy = 0) => [right ? r[0] + r[2] : r[0], r[1] + r[3] / 2 + dy];
        s.arrows.forEach(([a, an, b, bn], i) => { const from = spot[an ? `T${a} ${an}` : `${a} `], to = a === "loader" && s.hot.length > 1 ? spot[`T${b} ${bn}`] : bn && b !== "loader" ? spot[`F${b} ${bn}`] : spot[`${b} `], right = from[0] + from[2] / 2 < to[0] + to[2] / 2;
          if (Math.abs(from[0] - to[0]) > 180 || a === "loader" || b === "loader") arrow(svg, ...side(from, right), ...side(to, !right, bn && b !== "loader" ? 0 : (right ? 8 : 0)), C.send, 2);
          else arrow(svg, from[0] + from[2] * .75, from[1], to[0] + to[2] / 2, to[1] + (to[1] < from[1] ? to[3] : 0), C.send, 2); });
        const o = make("text", { x: 4, y: 258 }, `the robot has printed: ${s.out || "nothing yet"}`); o.style.fontFamily = mono; svg.append(o); svg.append(make("text", { x: 736, y: 258, "text-anchor": "end" }, `questions to the loader during the run: ${s.asked}`));
        say.innerHTML = s.text + (n === LAST ? ` <b>Done.</b> ${lazy ? "Four calls, three questions: each entry asks only once." : "Four calls, no questions: all the searching was done before the start."}` : ""); };
      return listen(model, ["step", "lazy", "loud"], draw);
    } };
    """
    )
    _css = BASE_CSS
    step = traitlets.Int(2).tag(sync=True)
    lazy = traitlets.Bool(False).tag(sync=True)
    loud = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Plugins(anywidget.AnyWidget):
    """Open and close plugins in a running program, and see whose `steps` each one gets."""

    _esm = (
        BASE
        + MORE
        + r"""
    const STEPS = { waltz: "one-two-three", tango: "slow-slow-quick" };
    // Replay the reader's actions. A plugin is bound once, when it is loaded.
    const replay = ops => { const open = {}; let last = "";
      for (const [op, k] of ops) { last = ""; const before = Object.keys(open);
        if (op === "close") { open[k].count--; let gone; do { gone = Object.keys(open).filter(p => open[p].count <= 0 && !Object.keys(open).some(q => q !== p && open[q].steps === p)); gone.forEach(p => delete open[p]); } while (gone.length);
          last = !open[k] ? `<b>${before.filter(p => !open[p]).map(p => p + ".so").join(" and ")} left the memory.</b>` + (before.filter(p => !open[p]).length > 1 ? " Nobody needs the other one any more either." : "") : open[k].count > 0 ? `<b>${k}.so stays.</b> It was opened more often than closed; the loader counts.` : `<b>${k}.so stays, although it is closed.</b> The other plugin uses its steps, so the loader keeps it.`; continue; }
        const all = op === "openg";
        if (open[k]) { open[k].count++; open[k].all ||= all; last = `<b>${k}.so was already there.</b> The loader only counts: opened ${open[k].count} times.` + (all ? " From now on, later plugins can see it." : ""); continue; }
        const steps = Object.keys(open).find(p => open[p].all) ?? k; open[k] = { count: 1, all, steps };
        last = steps === k ? `<b>${k}.so got its own steps.</b> ` + (all ? "It joined the line, so plugins opened later will find its names first." : "And nobody else can see them.") : `<b>${k}.so dances the ${steps}!</b> The loader searched the line first, and ${steps}.so was in it.`; }
      return [open, last]; };
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 244" }), say = div("say"), act = (op, k) => () => { model.set("ops", [...model.get("ops"), [op, k]]); model.save_changes(); };
      const bars = ["waltz", "tango"].map(k => { const b = div("bar"), a = [button("open", act("open", k)), button("open for everyone", act("openg", k)), button("close", act("close", k))]; b.append(label(`${k}.so:`), ...a); return [k, b, a[2]]; }), reset = button("Start over", () => { model.set("ops", []); model.save_changes(); });
      const row = div("bar"); row.style.columnGap = "26px"; bars.forEach(x => row.append(x[1])); row.append(reset); box.append(row, svg, say); el.append(box);
      const draw = () => { const [open, last] = replay(model.get("ops")); svg.replaceChildren(); bars.forEach(([k, , c]) => { c.disabled = !(open[k]?.count > 0); });
        const chip = (x, y, w, h, text, color, faint) => { svg.append(make("rect", { x, y, width: w, height: h, rx: 5, fill: color, "fill-opacity": faint ? .3 : .85 })); const t = make("text", { x: x + 9, y: y + h / 2 + 4 }, text); if (!faint) t.style.fill = "#fff"; svg.append(t); };
        svg.append(make("text", { x: 4, y: 16, class: "big" }, "the line: names are searched here first"));
        const line = ["robot", "libio.so", ...Object.keys(open).filter(k => open[k].all).map(k => `${k}.so`)]; line.forEach((n, i) => { const x = 4 + i * 134; chip(x, 26, 108, 28, `${i + 1}. ${n}`, i > 1 ? C.now : C.work); if (i) arrow(svg, x - 24, 40, x - 3, 40, "#8a8f98", 2); });
        ["waltz", "tango"].forEach((k, i) => { const x = 4 + i * 372, p = open[k], g = make("rect", { x, y: 74, width: 360, height: 162, rx: 8, fill: "#8a8f98", "fill-opacity": .13, stroke: "#8a8f98", "stroke-dasharray": p ? "none" : "4 3" }); svg.append(g, make("text", { x: x + 10, y: 94, class: "big" }, `${k}.so`), make("text", { x: x + 350, y: 94, "text-anchor": "end" }, p ? p.count > 0 ? `opened ${p.count} time${p.count > 1 ? "s" : ""}` : "closed, but still needed" : "on the disk"));
          chip(x + 10, 106, 165, 24, "dance", C.work, !p); chip(x + 185, 106, 165, 24, `steps: ${STEPS[k]}`, C.work, !p); svg.append(make("text", { x: x + 10, y: 150 }, "table")); chip(x + 10, 157, 340, 24, `steps → ${p ? p.steps + ".so" : "empty"}`, p ? p.steps === k ? C.good : C.bad : C.send, !p);
          const o = make("text", { x: x + 10, y: 216 }, p ? `dance prints  ${k}: ${STEPS[p.steps]}` : "dance: not loaded"); o.style.fontFamily = mono; svg.append(o); });
        say.innerHTML = last || "Open one plugin, then the other. Does the order matter?"; };
      return listen(model, ["ops"], draw);
    } };
    """
    )
    _css = BASE_CSS
    ops = traitlets.List([["openg", "waltz"], ["open", "tango"]]).tag(sync=True)


@app.class_definition(hide_code=True)
class Versions(anywidget.AnyWidget):
    """An old or new program meets an old or new library, with and without symbol versions."""

    _esm = (
        BASE
        + MORE
        + r"""
    // What the program finds: [index of the print it gets or -1, output]. "↵" is the end of a line.
    const meet = (ver, prog, lib) => { const have = lib === 1 ? ["print@@IO_1"] : ver ? ["print@IO_1", "print@@IO_2"] : ["print"]; if (!ver) have[0] = "print";
      const want = ver ? `print@IO_${prog}` : "print", i = have.findIndex(h => h.replace("@@", "@") === want); if (i < 0) return { have, want, i, out: "" };
      const ends = ver ? i === 1 : lib === 2, texts = prog === 1 ? ["I am ", "Ada↵"] : ["I am Ada"]; return { have, want, i, ends, out: texts.map(t => t + (ends ? "↵" : "")).join("") }; };
    export default { render({ model, el }) {
      const box = div("pg"), b1 = div("bar"), b2 = div("bar"), b3 = div("bar"), svg = make("svg", { viewBox: "0 0 740 190" }), say = div("say");
      const v = choose(model, "ver", [[false, "without versions"], [true, "with versions"]]), p = choose(model, "prog", [[1, "in year 1"], [2, "in year 2"]]), l = choose(model, "lib", [[1, "from year 1"], [2, "from year 2"]]);
      b1.append(label("the library is made"), ...v.map(x => x[1])); b2.append(label("the program was linked"), ...p.map(x => x[1])); b3.append(label("this computer has the library"), ...l.map(x => x[1])); box.append(b1, b2, b3, svg, say); el.append(box);
      const draw = () => { const ver = model.get("ver"), prog = model.get("prog"), lib = model.get("lib"), r = meet(ver, prog, lib); press(v, ver); press(p, prog); press(l, lib); svg.replaceChildren();
        const good = r.out === "I am Ada↵", card = (x, w, t) => svg.append(make("rect", { x, y: 6, width: w, height: 116, rx: 8, fill: "#8a8f98", "fill-opacity": .13, stroke: "#8a8f98" }), make("text", { x: x + 10, y: 26, class: "big" }, t)); card(4, 300, `program, linked in year ${prog}`); card(420, 316, `libio.so from year ${lib}`);
        const chip = (x, y, w, text, color, faint) => { svg.append(make("rect", { x, y, width: w, height: 26, rx: 5, fill: color, "fill-opacity": faint ? .3 : .85 })); const t = make("text", { x: x + 9, y: y + 17 }, text); if (!faint) t.style.fill = "#fff"; t.style.fontFamily = mono; svg.append(t); };
        (prog === 1 ? ['print("I am ");', 'print("Ada↵");'] : ['print("I am Ada");']).forEach((t, i) => { const n = make("text", { x: 14, y: 48 + i * 17 }, t); n.style.fontFamily = mono; svg.append(n); }); chip(14, 84, 280, `needs ${r.want}`, r.i < 0 ? C.bad : C.send);
        r.have.forEach((h, i) => { const y = 40 + i * 40, e = ver ? h.endsWith("2") : lib === 2; chip(430, y, 130, h, i === r.i ? C.good : C.work, i !== r.i); svg.append(make("text", { x: 570, y: y + 17 }, e ? "ends the line itself" : "prints the text only")); }); if (r.i >= 0) arrow(svg, 294, 97, 427, 53 + r.i * 40, C.send, 2);
        const o = make("text", { x: 4, y: 150 }, r.i < 0 ? `the loader says:  version IO_2 not found` : `the program prints:  ${r.out}`); o.style.fontFamily = mono; o.style.fontSize = "14px"; if (!good) o.style.fill = C.bad; svg.append(o, make("text", { x: 4, y: 176 }, "↵: end of a line  ·  @@: the version that new programs get"));
        say.innerHTML = r.i < 0 ? "<b>It refuses to start.</b> The program is newer than the library. An error at once beats a wrong result later." : !good ? `<b>It runs, but wrongly.</b> The name print fits, and nobody notices that its meaning changed. ${prog === 1 ? "Every old program breaks when the library is updated." : "The end of the line is missing."}` : ver && prog === 1 && lib === 2 ? "<b>Right.</b> The new library still carries the old print, only for programs that ask for IO_1." : "<b>Right.</b> Program and library are from the same year, so of course it works. Now mix them."; };
      return listen(model, ["ver", "prog", "lib"], draw);
    } };
    """
    )
    _css = BASE_CSS
    ver = traitlets.Bool(False).tag(sync=True)
    prog = traitlets.Int(1).tag(sync=True)
    lib = traitlets.Int(2).tag(sync=True)


@app.class_definition(hide_code=True)
class Threads(anywidget.AnyWidget):
    """Three threads count their steps: in one shared variable, or each in its own."""

    _esm = (
        BASE
        + MORE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), b1 = div("bar"), b2 = div("bar"), svg = make("svg", { viewBox: "0 0 740 268" }), say = div("say");
      const m = choose(model, "mode", [["shared", "int steps"], ["own", "thread_local int steps"], ["plugin", "thread_local, in a plugin"]]); b1.append(...m.map(x => x[1]));
      const step = i => () => { const w = [...model.get("walked")]; w[i]++; model.set("last", i); model.set("walked", w); model.save_changes(); };
      b2.append(label("one step more:"), ...range(3, i => button(`thread ${i + 1}`, step(i))), button("Start over", () => { model.set("last", 0); model.set("walked", [0, 0, 0]); model.save_changes(); })); box.append(b1, b2, svg, say); el.append(box);
      const draw = () => { const mode = model.get("mode"), w = model.get("walked"), last = model.get("last"); press(m, mode); svg.replaceChildren();
        const text = (x, y, s, o = {}, code) => { const t = make("text", { x, y, ...o }, s); if (code) t.style.fontFamily = mono; svg.append(t); return t; };
        const cell = (x, y, wd, s, color, faint) => { svg.append(make("rect", { x, y, width: wd, height: 28, rx: 4, fill: color, "fill-opacity": faint ? .22 : .85 })); const t = text(x + wd / 2, y + 18, s, { "text-anchor": "middle" }); if (!faint) t.style.fill = "#fff"; };
        const tp = i => 0x7f3a90a01000 - i * 0x801000, hex = v => "0x" + v.toString(16), X = i => 4 + i * 250, code = { shared: "code:  add 1 to the variable at 0x202228", own: "code:  add 1 to %fs:-8", plugin: "code:  call __tls_get_addr(file 2, offset 0), then add 1 there" }[mode];
        text(4, 16, code, {}, true).style.fontSize = "13px";
        text(4, 48, mode === "shared" ? "in the program" : mode === "own" ? "in the program: the template" : "in the plugin: the template"); cell(200, 30, 110, `steps = ${mode === "shared" ? 100 + total(w, v => v) : 100}`, C.work); if (mode !== "shared") { cell(314, 30, 90, "turns = 0", C.work); text(414, 48, "copied for each thread, never changed"); }
        range(3, i => { const x = X(i), on = i === last && w[i] > 0; svg.append(make("rect", { x, y: 82, width: 232, height: 178, rx: 8, fill: "#8a8f98", "fill-opacity": .13, stroke: on ? C.now : "#8a8f98", "stroke-width": on ? 3 : 1 })); text(x + 10, 102, `thread ${i + 1}`, { class: "big" }); text(x + 222, 102, `walked ${w[i]}`, { "text-anchor": "end" });
          if (mode === "shared") { arrow(svg, x + 116, 82, 255 + (i - 1) * 22, 61, C.send, on ? 3 : 1.5); text(x + 10, 132, "needs steps at"); text(x + 10, 152, "0x202228", {}, true); text(x + 10, 188, "the same place for everyone"); return; }
          if (mode === "own") { cell(x + 8, 118, 92, `steps = ${100 + w[i]}`, on ? C.good : C.work); cell(x + 102, 118, 66, "turns = 0", C.work); cell(x + 170, 118, 54, "%fs", C.send); text(x + 54, 164, "−8", { "text-anchor": "middle", class: "big" }); text(x + 135, 164, "−4", { "text-anchor": "middle" }); text(x + 197, 164, "0", { "text-anchor": "middle" }); text(x + 10, 194, `%fs   = ${hex(tp(i))}`, {}, true); text(x + 10, 214, `steps = ${hex(tp(i) - 8)}`, {}, true); text(x + 10, 246, "made when the thread started"); return; }
          cell(x + 170, 118, 54, "%fs", C.send); cell(x + 8, 118, 158, w[i] ? "file 2 → its block" : "file 2 → nothing yet", w[i] ? C.good : C.send, !w[i]); if (w[i]) { arrow(svg, x + 60, 147, x + 60, 180, C.send, 2); cell(x + 8, 182, 104, `steps = ${100 + w[i]}`, on ? C.good : C.work); cell(x + 114, 182, 90, "turns = 0", C.work); text(x + 10, 246, "made at the first use"); } else text(x + 10, 200, "no block: not used so far"); });
        say.innerHTML = mode === "shared" ? "<b>Everybody counts in one variable.</b> Nobody knows their own number, and without a lock, two threads at once can even lose a step." : mode === "own" ? "<b>One instruction, three variables.</b> %fs is a register in which each thread has its own address. The linker only fills in the distance, −8." : "<b>The loader has to help.</b> The threads were already running when the plugin came, so its variables have no place at a fixed distance. Each thread has a list: which block belongs to which file?"; };
      return listen(model, ["mode", "walked", "last"], draw);
    } };
    """
    )
    _css = BASE_CSS
    mode = traitlets.Unicode("own").tag(sync=True)
    walked = traitlets.List([2, 0, 5]).tag(sync=True)
    last = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Lines(anywidget.AnyWidget):
    """Drag a crash along the program's bytes and look it up in the real line table."""

    _esm = (
        BASE
        + MORE
        + r"""
    const find = (seqs, a) => { const s = seqs.find(q => a >= q.rows[0][0] && a < q.rows[q.rows.length - 1][0]); let i = 0; while (i + 1 < s.rows.length && s.rows[i + 1][0] <= a) i++; return [s, i]; };
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 262" }), code = document.createElement("pre"), say = div("say"); const { base, seqs, sources } = model.get("data"), END = seqs[seqs.length - 1].rows.at(-1)[0], K = 732 / END;
      const keep = choose(model, "keep", [["all", "Debug information"], ["names", "Only function names"], ["none", "Stripped"]]); bar.append(label("the file has:"), ...keep.map(x => x[1])); box.append(bar, svg, code, say); el.append(box);
      Object.assign(code.style, { font: `12px/1.6 ${mono}`, whiteSpace: "pre-wrap", margin: "4px 0", padding: "8px 10px", borderRadius: "6px", background: "#8a8f9820", minHeight: "8.4em" });
      const set = v => { const a = clamp(Math.round(v), 0, END - 1); if (a !== model.get("at")) { model.set("at", a); model.save_changes(); } }; let drag = null;
      const draw = () => { const a = model.get("at"), k = model.get("keep"), [s, i] = find(seqs, a), row = s.rows[i], hex = v => "0x" + (base + v).toString(16); press(keep, k);
        if (!drag) { drag = make("rect", { x: 0, y: 20, width: 740, height: 58, fill: "transparent", tabindex: 0, role: "slider", "aria-label": "crash address" }); drag.style.cursor = "ew-resize"; follow(svg, drag, x => set((x - 4) / K - .5)); arrows(drag, (dx, dy) => set(model.get("at") + dx + dy)); }
        [...svg.children].forEach(c => c !== drag && c.remove()); const put = (...n) => n.forEach(m => svg.insertBefore(m, drag.parentNode ? drag : null));
        put(make("text", { x: 4, y: 14 }, "the program's code: drag the crash")); if (!drag.parentNode) svg.append(drag);
        seqs.forEach(q => { const x = 4 + q.rows[0][0] * K, w = (q.rows.at(-1)[0] - q.rows[0][0]) * K, on = q === s; put(make("rect", { x: x + 1, y: 30, width: w - 2, height: 34, rx: 4, fill: C.work, "fill-opacity": on ? .95 : .45 })); if (k !== "none") { const t = make("text", { x: x + w / 2, y: 51, "text-anchor": "middle" }, q.names[0]); t.style.fill = "#fff"; if (w < 50) t.style.fontSize = "10px"; put(t); } });
        const X = 4 + (a + .5) * K; put(make("line", { x1: X, x2: X, y1: 24, y2: 70, stroke: C.bad, "stroke-width": 3 }), make("polygon", { points: path([[X - 7, 80], [X + 7, 80], [X, 69]]), fill: C.bad }));
        const c = make("text", { x: clamp(X, 74, 666), y: 95, "text-anchor": "middle", class: "big" }, `crash at ${hex(a)}`); put(c);
        const T = [[120, "address"], [270, "file"], [390, "line"], [470, "column"]];
        if (k === "all") { put(make("text", { x: 4, y: 116 }, "line table")); T.forEach(([x, t]) => put(make("text", { x, y: 116, "font-weight": 700 }, t)));
          s.rows.slice(0, -1).forEach((r, j) => { const y = 134 + j * 17; if (j === i) put(make("rect", { x: 112, y: y - 13, width: 420, height: 17, rx: 3, fill: C.good, "fill-opacity": .85 })); [hex(r[0]), s.file, r[1], r[2]].forEach((v, m) => { const t = make("text", { x: T[m][0], y }, v); t.style.fontFamily = mono; if (j === i) t.style.fill = "#fff"; put(t); }); }); }
        else put(make("text", { x: 4, y: 134 }, k === "names" ? "No line table. The symbol table still says where each function starts." : "No line table and no symbol table. The program runs just the same."));
        code.replaceChildren();
        if (k === "all") sources[s.file].split("\n").forEach((l, j) => { const d = document.createElement("div"); if (j + 1 === row[1]) { d.style.background = C.good + "44"; const n = Math.max(0, row[2] - 1), m = document.createElement("b"); m.textContent = l.slice(n, n + 1); Object.assign(m.style, { background: C.bad, color: "#fff", borderRadius: "2px" }); d.append(`${j + 1}  ${l.slice(0, n)}`, row[2] ? m : "", l.slice(row[2] ? n + 1 : n)); } else { d.style.opacity = .6; d.textContent = `${j + 1}  ${l}`; } code.append(d); });
        else code.textContent = k === "names" ? `${s.names.join(" or ")}, ${a - s.rows[0][0]} bytes in` : hex(a);
        say.innerHTML = k === "none" ? "<b>An address, and nothing else.</b> Shipped programs often look like this, to save space." : k === "names" ? `<b>In ${s.names.join(" or ")}.</b> Which line? No idea.` : `<b>${s.file}, line ${row[1]}.</b> ` + (s.names.length > 1 ? `But ${s.names[1]} was folded into ${s.names[0]}: a crash in either one is shown on this line.` : row[2] ? "The last row at or before the crash gives the place." : "Column 0: the function is still setting itself up."); };
      return listen(model, ["at", "keep"], draw);
    } };
    """
    )
    _css = BASE_CSS
    data = traitlets.Dict().tag(sync=True)
    at = traitlets.Int(96).tag(sync=True)
    keep = traitlets.Unicode("all").tag(sync=True)


@app.class_definition(hide_code=True)
class Pose(anywidget.AnyWidget):
    """The same 24 bytes, with and without their type entries."""

    _esm = (
        BASE
        + MORE
        + r"""
    // Bytes from LLD's output; offsets and types from its .debug_info.
    const BYTES = [0x41, 0, 0, 0, 0x2c, 1, 0, 0, 0xfe, 0xff, 0, 0, 0, 0, 0, 0, 0x58, 1, 0x20, 0, 0, 0, 0, 0];
    const M = [["mood", 0, 1, ["char", "1 byte, signed character"], "'A'", "0x41 is 65, the number of the letter A."], ["x", 4, 4, ["int", "4 bytes, signed"], "300", "Lowest byte first: 0x2c + 1 · 256 = 300."], ["turns", 8, 2, ["short", "2 bytes, signed"], "−2", "0xfffe is 65534. Signed, that means 65534 − 65536 = −2."], ["name", 16, 8, ["pointer", "8 bytes, an address"], '0x200158 → "Ada"', "The type goes on: pointer to const, to char. So the debugger follows the address and shows text."]];
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 232" }), say = div("say"), [t, show] = flip(model, "types", "Use the type entries"); bar.append(t); box.append(bar, svg, say); el.append(box);
      const pick = i => { model.set("at", i); model.save_changes(); };
      const draw = () => { const on = model.get("types"), at = model.get("at"); show(); svg.replaceChildren(); const X = i => 4 + i * 30.4;
        svg.append(make("text", { x: 4, y: 16 }, on ? "pose, 24 bytes at 0x202170 (click a part)" : "24 bytes at 0x202170"));
        BYTES.forEach((b, i) => { const k = M.findIndex(m => i >= m[1] && i < m[1] + m[2]), g = make("g"), c = make("text", { x: X(i) + 14, y: 44, "text-anchor": "middle" }, b.toString(16).padStart(2, "0")); c.style.fontFamily = mono; const hit = on && k >= 0; g.append(make("rect", { x: X(i), y: 26, width: 28, height: 28, rx: 3, fill: hit || !on ? C.work : "#8a8f98", "fill-opacity": hit ? k === at ? .95 : .45 : .25 }), c); if (hit) { c.style.fill = "#fff"; g.style.cursor = "pointer"; g.addEventListener("click", () => pick(k)); } svg.append(g); });
        if (!on) { svg.append(make("text", { x: 4, y: 90 }, "One number? Three? A text? The bytes don't say."));
          say.innerHTML = "<b>Bytes have no meaning of their own.</b> The processor doesn't need one: the code knows what to do with them. A debugger doesn't."; return; }
        svg.append(make("rect", { x: 4, y: 78, width: 190, height: 40, rx: 6, fill: C.work, "fill-opacity": .85 })); [["variable pose", 94], ["address 0x202170", 111]].forEach(([s, y]) => { const n = make("text", { x: 14, y }, s); n.style.fill = "#fff"; svg.append(n); });
        svg.append(make("rect", { x: 4, y: 150, width: 190, height: 40, rx: 6, fill: C.work, "fill-opacity": .85 })); [["struct Pose", 166], ["24 bytes", 183]].forEach(([s, y]) => { const n = make("text", { x: 14, y }, s); n.style.fill = "#fff"; svg.append(n); }); arrow(svg, 99, 118, 99, 148, C.send, 2); svg.append(make("text", { x: 108, y: 138 }, "type"));
        M.forEach(([name, off, , type], i) => { const y = 78 + i * 38, sel = i === at, g = make("g", { tabindex: 0, role: "button", "aria-label": `member ${name}` }); g.style.cursor = "pointer"; g.addEventListener("click", () => pick(i)); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(i); } });
          svg.append(make("line", { x1: 194, x2: 232, y1: 170, y2: y + 14, stroke: "#8a8f98", "stroke-opacity": .6 })); g.append(make("rect", { x: 232, y, width: 200, height: 28, rx: 5, fill: C.work, "fill-opacity": sel ? .95 : .45 })); const n = make("text", { x: 242, y: y + 18 }, `member ${name}, at +${off}`); n.style.fill = "#fff"; g.append(n); svg.append(g); arrow(svg, 432, y + 14, 474, y + 14, C.send, sel ? 3 : 1.5);
          svg.append(make("rect", { x: 476, y, width: 260, height: 28, rx: 5, fill: "#8a8f98", "fill-opacity": sel ? .4 : .18 }), make("text", { x: 486, y: y + 18, ...(sel ? { class: "big" } : {}) }, i === 3 ? "pointer → const → char" : `${type[0]}: ${type[1]}`)); });
        const m = M[at]; say.innerHTML = `<b>${m[0]} = ${m[4]}</b>. ${m[5]}` + (at === 0 ? " The three grey bytes after it are <b>padding</b>: an int likes to start at a multiple of 4." : ""); };
      return listen(model, ["types", "at"], draw);
    } };
    """
    )
    _css = BASE_CSS
    types = traitlets.Bool(True).tag(sync=True)
    at = traitlets.Int(1).tag(sync=True)


@app.class_definition(hide_code=True)
class Frames(anywidget.AnyWidget):
    """Stop the robot anywhere and rebuild the call stack from the unwind table."""

    _esm = (
        BASE
        + MORE
        + r"""
    const find = (seqs, a) => { const s = seqs.find(q => a >= q.rows[0][0] && a < q.rows.at(-1)[0]); let i = 0; while (i + 1 < s.rows.length && s.rows[i + 1][0] <= a) i++; return [s, s.rows[i]]; };
    // Unwind: `moved` is a list of [address, distance from rsp to the frame's end]. Returns the frames, innermost first.
    const unwind = (moved, pc, words) => { const mem = w => words[w], frames = []; let sp = words.length;
      for (;;) { const o = moved.filter(r => r[0] <= pc).at(-1)[1] / 8, top = sp - o; frames.push({ pc, sp, top, o: o * 8 }); if (top < 0) return frames; pc = mem(top); sp = top; } };
    // Where the notes say the variable is, by address: [from, to, name, register or "note"].
    const VARS = [[54, 66, "x", "rdi"], [66, 72, "x", "rdi"], [72, 77, "x", "note"], [77, 89, "x", "rdi"]];
    export default { render({ model, el }) {
      const { base, seqs } = model.get("lines"), { moved, asm, steps } = model.get("run"), N = steps.length - 1;
      const box = div("pg"), bar = div("bar"), [k, sync] = knobs(model, [["at", "Stop the robot after", 0, N, 1, v => `${v} steps`]]), go = d => () => { model.set("at", clamp(model.get("at") + d, 0, N)); model.save_changes(); }, svg = make("svg", { viewBox: "0 0 740 262" }), say = div("say"); k.querySelector("input").style.width = "260px"; const back = button("‹", go(-1)), next = button("›", go(1)); bar.append(k, back, next); k.style.margin = 0; box.append(bar, svg, say); el.append(box); say.style.minHeight = "4.4em";
      const TINT = ["#2f7fe0", "#15a88a", "#b08410", "#6d63d1", "#8a8f98"];
      const draw = () => { sync(); back.disabled = model.get("at") === 0; next.disabled = model.get("at") === N; const [pc, words, rdi, out] = steps[model.get("at")], fr = unwind(moved, pc, words), hex = v => "0x" + (base + v).toString(16); svg.replaceChildren();
        const text = (x, y, s, o = {}, code) => { const t = make("text", { x, y, ...o }, s); if (code) t.style.fontFamily = mono; svg.append(t); return t; };
        text(4, 14, "stack in memory"); text(330, 14, "rebuilt: each function called the one below it");
        const names = f => { const s = find(seqs, f.pc - (f === fr[0] ? 0 : 1)); return [s[0].names.join(" or "), s[0], s[1]]; };
        const Y = w => 24 + w * 25, rets = new Map(fr.map((f, i) => [f.top, i])); words.forEach((v, w) => { const i = fr.findIndex(f => w >= f.top && w < f.sp), ret = rets.has(w) && w >= 0; svg.append(make("rect", { x: 70, y: Y(w), width: 190, height: 23, rx: 3, fill: ret ? C.send : "#8a8f98", "fill-opacity": ret ? .85 : .2 }), make("rect", { x: 62, y: Y(w), width: 5, height: 23, fill: i < 0 ? "#8a8f98" : TINT[fr.length - 1 - i] })); const t = text(78, Y(w) + 16, ret ? `return to ${hex(v)}` : `other value: ${v}`); if (ret) t.style.fill = "#fff"; });
        const end = Y(words.length); arrow(svg, 14, end + 4, 60, end - (words.length ? 1 : -4), C.now, 2); text(4, end + 18, "rsp"); 
        const row = i => 24 + (fr.length - 1 - i) * 40; fr.forEach((f, i) => { const y = row(i), [n, s, r] = names(f); svg.append(make("rect", { x: 330, y, width: 406, height: 36, rx: 5, fill: TINT[fr.length - 1 - i], "fill-opacity": i ? .4 : .9 })); const a = text(340, y + 15, `${n}  ·  ${s.file}, line ${r[1]}`, { class: "big" }), b = text(340, y + 30, f.top < 0 ? "the start: nobody called it" : `table: rsp + ${f.o} is the end of this frame`); if (!i) a.style.fill = b.style.fill = "#fff"; if (f.top >= 0) arrow(svg, 262, Y(f.top) + 12, 327, row(i + 1) + 18, C.send, 1.5); });
        text(4, 256, `now: ${asm[pc]}`, {}, true); text(736, 256, `printed: ${out || "nothing yet"}`, { "text-anchor": "end" }, true);
        const v = VARS.find(q => pc >= q[0] && pc < q[1]), caller = fr[1]?.pc; let x = "";
        if (v) x = v[3] === "rdi" ? `<b>x = ${rdi}.</b> The notes say: at this address, x is in the register rdi.` : caller === 50 ? "<b>x = 5.</b> The register may be overwritten by now. But main's notes say what it passed in: always 5." : "<b>x is lost.</b> The register may be overwritten by now, and main's notes don't say what it passed in. Debuggers then show “optimized out”.";
        else x = `${fr.length - 1} return address${fr.length === 2 ? "" : "es"} on the stack, ${fr.length} function${fr.length > 1 ? "s" : ""} at work.`; if (fr.some(f => names(f)[1].names.length > 1)) x += " Left or right? They are folded, so the address alone can't tell.";
        say.innerHTML = x; };
      return listen(model, ["at"], draw);
    } };
    """
    )
    _css = BASE_CSS
    lines = traitlets.Dict().tag(sync=True)
    run = traitlets.Dict().tag(sync=True)
    at = traitlets.Int(11).tag(sync=True)


@app.class_definition(hide_code=True)
class Cores(anywidget.AnyWidget):
    """One link of Firefox by mold, with some passes forced onto one thread."""

    _esm = (
        BASE
        + MORE
        + r"""
    // Table 8 of the mold paper: seconds in parallel, seconds on one thread.
    const T = [["Read files", .06, .54], ["Settle names", .11, 1.26], ["Merge strings", .03, .42], ["Drop unneeded", .06, 1.09], ["Look at holes", .10, .50], ["Copy and fill", .24, 5.18], ["Fingerprint", .02, .58]], ALL = .91, REST = ALL - total(T, t => t[1]);
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 268" }), say = div("say"), set = v => () => { model.set("serial", v); model.save_changes(); }; bar.append(button("All parallel", set([])), button("Only the biggest parallel", set([0, 1, 2, 3, 4, 6])), button("None parallel", set([0, 1, 2, 3, 4, 5, 6]))); box.append(bar, svg, say); el.append(box);
      const draw = () => { svg.replaceChildren(); const S = new Set(model.get("serial")), time = T.map((t, i) => S.has(i) ? t[2] : t[1]), sum = total(time, v => v) + REST, X = v => 122 + v / 10.2 * 606; svg.append(make("text", { x: 4, y: 14 }, "click a pass to give it one thread, or all 32")); svg.append(make("line", { x1: X(sum), x2: X(sum), y1: 20, y2: 222, class: "ink", "stroke-dasharray": "4 4" })); let x = 0;
        [...T, ["Everything else", REST]].forEach((t, i) => { const y = 24 + i * 24, v = i < 7 ? time[i] : REST, ser = S.has(i), g = make("g"); g.append(make("rect", { x: 0, y, width: 740, height: 23, fill: "transparent" }), make("text", { x: 114, y: y + 16, "text-anchor": "end" }, t[0]), make("rect", { x: X(x), y: y + 2, width: Math.max(1.5, X(v) - X(0)), height: 18, rx: 2, fill: i === 7 ? "#8a8f98" : ser ? C.bad : C.good })); const right = X(x + v) < 640; g.append(make("text", { x: right ? X(x + v) + 6 : X(x) - 6, y: y + 16, "text-anchor": right ? "start" : "end", class: "halo" }, v.toFixed(2) + " s" + (ser ? ", one thread" : ""))); if (i < 7) { g.style.cursor = "pointer"; g.setAttribute("tabindex", 0); g.setAttribute("role", "button"); g.setAttribute("aria-label", t[0]); const go = () => { const n = new Set(S); n.has(i) ? n.delete(i) : n.add(i); set([...n])(); }; g.addEventListener("click", go); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } }); } svg.append(g); x += v; });
        svg.append(make("line", { x1: X(0), x2: X(10), y1: 222, y2: 222, class: "axis" })); range(6, k => svg.append(make("text", { x: X(k * 2), y: 238, "text-anchor": "middle" }, k * 2 + " s"))); 
        const serial = total(T.filter((t, i) => S.has(i)), t => t[2]); say.innerHTML = `<b>About ${sum.toFixed(1)} seconds.</b> ` + (S.size === 0 ? "No pass stands out. That is the point." : S.size === 7 ? "Red is one thread. More processor cores would hardly help." : `${Math.round(100 * serial / sum)}% of the time, one thread works and 31 wait. Even endlessly many cores couldn't beat ${serial.toFixed(1)} seconds.`); };
      return listen(model, ["serial"], draw);
    } };
    """
    )
    _css = BASE_CSS
    serial = traitlets.List([1, 3]).tag(sync=True)


@app.class_definition(hide_code=True)
class Race(anywidget.AnyWidget):
    """Four threads claim the same name at once, in an order nobody controls."""

    _esm = (
        BASE
        + MORE
        + r"""
    const FILES = [["a.o", "weak", 2], ["b.o", "strong, in an archive", 3], ["c.o", "weak", 2], ["d.o", "weak, in an archive", 4]];
    const play = (seed, best) => { const r = rng(seed + 1), order = [0, 1, 2, 3].map(i => [r.u(), i]).sort((p, q) => p[0] - q[0]).map(p => p[1]); let own = -1; const log = order.map(i => { const win = own < 0 || (best && (FILES[i][2] < FILES[own][2] || (FILES[i][2] === FILES[own][2] && i < own))); if (win) own = i; return win; }); return { order, log, own }; };
    export { play };
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 214" }), say = div("say"), WAY = choose(model, "best", [[false, "First to arrive wins"], [true, "Best rank wins, then first in line"]]); bar.append(...WAY.map(m => m[1]), button("Link again", () => { model.set("seed", model.get("seed") + 1); model.save_changes(); })); box.append(bar, svg, say); el.append(box);
      const draw = () => { press(WAY, model.get("best")); svg.replaceChildren(); const n = model.get("seed"), best = model.get("best"), { order, log, own } = play(n, best); svg.append(make("text", { x: 4, y: 14 }, "command line"), make("text", { x: 250, y: 14 }, "arrival, by chance →"), make("text", { x: 640, y: 14 }, "owner of x"));
        FILES.forEach(([f, k], i) => { const y = 24 + i * 34, t = order.indexOf(i); svg.append(make("text", { x: 4, y: y + 18, class: "big" }, f), make("text", { x: 40, y: y + 18 }, `${k} (rank ${FILES[i][2]})`), make("line", { x1: 250, x2: 610, y1: y + 14, y2: y + 14, class: "grid" }), make("rect", { x: 254 + t * 90, y: y + 2, width: 82, height: 24, rx: 4, fill: log[t] ? C.good : "#8a8f98", "fill-opacity": log[t] ? .85 : .4 })); const s = make("text", { x: 295 + t * 90, y: y + 18, "text-anchor": "middle" }, log[t] ? "takes x" : "gives up"); if (log[t]) s.style.fill = "#fff"; svg.append(s); });
        svg.append(make("rect", { x: 640, y: 62, width: 92, height: 40, rx: 6, fill: C.good }), Object.assign(make("text", { x: 686, y: 87, "text-anchor": "middle", class: "big" }, FILES[own][0]))); svg.lastChild.style.fill = "#fff";
        const past = range(Math.min(n + 1, 24), k => play(n - k, best).own).reverse(); svg.append(make("text", { x: 4, y: 180 }, "links so far:")); past.forEach((o, k) => { svg.append(make("rect", { x: 90 + k * 27, y: 164, width: 24, height: 24, rx: 4, fill: o === past[0] ? C.good : C.bad, "fill-opacity": .8 })); const t = make("text", { x: 102 + k * 27, y: 180, "text-anchor": "middle" }, FILES[o][0][0]); t.style.fill = "#fff"; svg.append(t); });
        const kinds = new Set(past).size; say.innerHTML = best ? "<b>Always a.o.</b> The threads may arrive in any order: a better claim replaces a worse one, never the other way round." : `<b>${kinds} different ${kinds === 1 ? "winner" : "winners"} in ${past.length} links.</b> Same files, different programs: a bug that comes and goes.`; };
      return listen(model, ["seed", "best"], draw);
    } };
    """
    )
    _css = BASE_CSS
    seed = traitlets.Int(5).tag(sync=True)
    best = traitlets.Bool(False).tag(sync=True)


@app.class_definition(hide_code=True)
class Bins(anywidget.AnyWidget):
    """Merge equal strings with three threads and not a single lock."""

    _esm = (
        BASE
        + MORE
        + r"""
    const IN = [["Ada", "robot", "ok", "la la"], ["ok", "I am", "robot", "error"], ["error", "Ada", "ok", "beep"]], hash = s => { let h = 7; for (const c of s) h = (h * 31 + c.charCodeAt(0)) % 9973; return h % 3; }, TONE = ["#2f7fe0", "#c9940a", "#7a6ff0"];
    const NOTE = ["Three threads, each reads one file. If all used one big table, they would wait for each other.", "<b>Sort by hash.</b> Each thread drops its strings into three bins of its own. Equal strings have equal hashes, so they always land in bins of the same number.", "<b>Swap roles.</b> Now each thread takes one bin number, from all files, and removes the doubles. No other thread can hold a copy, so no locks.", "<b>Add up only the bin sizes.</b> Three numbers, one thread: that says where each bin starts.", "<b>Everyone writes at once.</b> Inside a bin, positions count from its start. The parts don't overlap."];
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 214" }), say = div("say"), bar = div("bar"), go = d => () => { model.set("step", clamp(model.get("step") + d, 0, 4)); model.save_changes(); }, back = button("‹ Back", go(-1)), next = button("Next ›", go(1)); bar.append(back, next); box.append(bar, svg, say); el.append(box); say.style.minHeight = "4.4em";
      const chip = (x, y, s, w = 62) => { const g = make("g"); g.append(make("rect", { x, y, width: w, height: 22, rx: 4, fill: TONE[hash(s)], "fill-opacity": .85 })); const t = make("text", { x: x + w / 2, y: y + 15, "text-anchor": "middle" }, s); t.style.fill = "#fff"; g.append(t); svg.append(g); };
      const draw = () => { const n = model.get("step"); back.disabled = !n; next.disabled = n === 4; svg.replaceChildren(); const bins = range(3, b => [...new Set(IN.flat().filter(s => hash(s) === b))]), size = bins.map(b => total(b, s => s.length + 1)), start = [0, size[0], size[0] + size[1]];
        if (n < 2) IN.forEach((f, i) => { const y = 26 + i * 58; svg.append(make("text", { x: 4, y: y + 15, class: "big" }, `thread ${i + 1}: file ${i + 1}`)); if (!n) f.forEach((s, k) => chip(150 + k * 70, y, s)); else range(3, b => { svg.append(make("rect", { x: 146 + b * 198, y: y - 7, width: 190, height: 38, rx: 6, fill: TONE[b], "fill-opacity": .13 })); f.filter(s => hash(s) === b).forEach((s, k) => chip(151 + b * 198 + k * 61, y, s, 58)); }); });
        else { bins.forEach((b, i) => { const y = 26 + i * 44; svg.append(make("text", { x: 4, y: y + 15, class: "big" }, `thread ${i + 1}: bin ${i + 1}`)); b.forEach((s, k) => chip(150 + k * 70, y, s)); if (n >= 3) svg.append(make("text", { x: 440, y: y + 15 }, `${size[i]} bytes, starts at ${start[i]}`)); });
          if (n === 4) { const K = 736 / total(size, v => v); let x = 2; bins.flat().forEach(s => { const w = (s.length + 1) * K; chip(x, 176, s, w - 2); x += w; }); svg.append(make("text", { x: 4, y: 166 }, "the output, each byte written by exactly one thread")); } }
        if (n === 1) range(3, b => svg.append(make("text", { x: 241 + b * 198, y: 12, "text-anchor": "middle" }, "bin " + (b + 1)))); say.innerHTML = NOTE[n]; };
      return listen(model, ["step"], draw);
    } };
    """
    )
    _css = BASE_CSS
    step = traitlets.Int(1).tag(sync=True)


@app.class_definition(hide_code=True)
class Link(anywidget.AnyWidget):
    """The whole link: choose the inputs and options, get the program."""

    _esm = (
        BASE
        + MORE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), bar2 = div("bar"), svg = make("svg", { viewBox: "0 0 740 150" }), cmd = document.createElement("pre"), say = div("say"), F = [flip(model, "custom", "custom.o"), flip(model, "log", "log.o"), flip(model, "gc", "--gc-sections"), flip(model, "icf", "--icf=all")]; bar.append(label("files:"), F[0][0], F[1][0]); bar2.append(label("options:"), F[2][0], F[3][0]); cmd.style.cssText = `font:13px/1.5 ${mono};margin:4px 0 8px;white-space:pre-wrap`; box.append(bar, bar2, cmd, svg, say); el.append(box);
      const draw = () => { F.forEach(f => f[1]()); const [c, l, g, i] = ["custom", "log", "gc", "icf"].map(k => model.get(k)), { parts, code, file } = model.get("links")[[c, l, g, i].map(Number).join("")]; svg.replaceChildren(); cmd.textContent = `$ ld.lld${g ? " --gc-sections" : ""}${i ? " --icf=all" : ""} -o robot start.o main.o move.o greet.o ${c ? "custom.o " : ""}${l ? "log.o " : ""}libio.a\n$ ./robot\n${l ? "[log] " : ""}I am ${c ? "Ada" : "robot"}`;
        const kept = parts.filter(p => p.live && !p.twin), K = 736 / 262; let x = 2; svg.append(make("text", { x: 2, y: 14 }, "code in the program, to scale")); kept.forEach((p, k) => { const w = p.size * K, loses = p.name === "name" && p.file === "greet.o" && c; svg.append(make("rect", { x, y: 22, width: w - 2, height: 44, rx: 3, fill: C.work, "fill-opacity": loses || p.name === "dance" ? .4 : .85 })); const t = make("text", { x: x + w / 2 - 1, y: 48, "text-anchor": "middle" }, p.name); t.style.cssText = `fill:#fff;font-size:${w < 40 ? 9 : 11}px`; if (w > 28) svg.append(t); x += w; });
        const twins = parts.filter(p => p.twin && p.live).map(p => `${p.name} into ${p.twin.split("@")[0]}`); if (twins.length) svg.append(make("text", { x: 2, y: 86 }, "folded: " + twins.join(", "))); const gone = parts.filter(p => !p.live).map(p => p.name + (p.name === "name" ? " (weak)" : "")); svg.append(make("text", { x: 2, y: 108 }, "not in the program: " + ([...gone, "second copy of limit"].join(", "))), make("text", { x: 2, y: 130 }, "faint: in the program, but never used")); const won = c && l && code === 188;
        say.innerHTML = `<b>${code} bytes of code, ${file} bytes in all.</b> ` + (won ? `<b style="color:${C.good}">Challenge solved.</b>` : ""); };
      return listen(model, ["custom", "log", "gc", "icf", "links"], draw);
    } };
    """
    )
    _css = BASE_CSS
    links = traitlets.Dict({}).tag(sync=True)
    custom = traitlets.Bool(False).tag(sync=True)
    log = traitlets.Bool(False).tag(sync=True)
    gc = traitlets.Bool(False).tag(sync=True)
    icf = traitlets.Bool(False).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Inside a linker: how object files become one program

    A compiler sees one file at a time, and leaves a hole wherever a file needs another. The **linker** joins the pieces and fills the holes. For a browser, that means millions of holes in a few seconds.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.mermaid("""
            graph LR
            A["1. Object files<br/>have holes"] -->|"whose address<br/>goes in?"| B["2. Names<br/>decide"]
            B -->|"all settled, but is<br/>every piece needed?"| C["3. Drop<br/>and fold"]
            C -->|"who does all this,<br/>in what order?"| D["4. Inside<br/>LLD"]
            """),
            mo.mermaid("""
            graph LR
            D["4. Inside<br/>LLD"] -->|"some addresses exist only<br/>when the program starts"| E["5. Shared<br/>libraries"]
            E -->|"it runs, then crashes:<br/>at which line?"| F["6. Debug<br/>information"]
            F -->|"the notes make<br/>links huge"| G["7. Make it<br/>fast"]
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: from source code to a program": mo.md("""
            A **compiler** turns each source file into an **object file** (`.o`): machine code plus notes for the linker. The **linker** joins object files into one **program**. When you type `clang main.c greet.c`, it runs both for you.
            """),
            "Optional refresher: memory, addresses and hexadecimal": mo.md("""
            Memory is a long row of **bytes**, numbers from 0 to 255. The position of a byte is its **address**. Addresses are often written with 16 digits, 0 to 9 and a to f, after `0x`: `0x10` is 16, `0xff` is 255. The processors here store the lowest byte first, so 300 = `0x12c` becomes `2c 01 00 00`.
            """),
            "Optional refresher: declaring and defining in C": mo.md("""
            `int x = 1;` **defines** x: here it is, with its value. `extern int x;` only **declares** it: x exists somewhere else. `&x` is the address of x. C++ is C with more features, such as **templates**: recipes from which the compiler makes functions.
            """),
            "Optional refresher: libraries and running programs": mo.md("""
            A **library** is a set of functions that many programs use, such as printing. When you start a program, the **operating system** copies its file into memory and lets the processor run it. A file can be placed in memory once and shown to several programs at the same time, as long as none of them changes it.
            """),
            "Optional refresher: hashes and threads": mo.md("""
            A **hash** turns any text into a number; equal texts give equal numbers. A **thread** is one worker inside a program, and a processor with 32 cores can run 32 at once. If threads change the same thing, they need a **lock** (one at a time, please) or a clever plan.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. Object files have holes

    This is a real program: a robot that says its name, compiled by clang. `main` calls functions whose addresses the compiler couldn't know. Reorder the files and watch the holes.
    """)
    return


@app.cell(hide_code=True)
def _():
    robot = links()
    mo.ui.anywidget(Holes(parts=robot["0000"]["parts"]))
    return (robot,)


@app.cell(hide_code=True)
def _():
    mo.md("""
    The compiler leaves a note for every hole, called a **relocation**: *where* the hole is, *which name* belongs in it, and *how* to compute the value. Now move the start of the program: the addresses change, but the holes don't. Why?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{hole} = S + A - P", "S: address of the target. P: address of the hole. A: a constant from the note, here −4."),
            (r"S' = S + d, \quad P' = P + d", "Move the whole program by d. Everything in it moves along."),
            (r"\text{hole}' = (S + d) + A - (P + d)", "Fill the hole again, with the new addresses."),
            (r"\text{hole}' = S + A - P = \text{hole}", "d cancels. If all holes are of this kind, the program can start anywhere in memory."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    That is called **position-independent code**. It lets the system start a program at a random address, which makes attacks harder.

    ## 2. Names decide

    A hole asks for a name, and the linker must find the one definition. But what if two files offer it, or none? Try the pairs; the answers are what LLD really does.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Duel())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The words behind these rules:

    | Word | Meaning | What it is good for |
    | :--- | :--- | :--- |
    | **symbol** | a name with an address, or the wish for one | everything another file may use |
    | **strong** (global) | the normal definition; two of them are an error | catching mistakes |
    | **weak definition** | gives way to a strong or common one | a default that users can replace |
    | **weak reference** | may stay empty: address 0, no error | optional parts: `if (log_call) log_call();` |
    | **COMDAT** | “every file has a copy, keep one” | C++ templates and `inline` functions |
    | **common** | `int x;` without a value; copies are merged | old C; compilers [stopped using it by default](https://gcc.gnu.org/gcc-10/porting_to.html) in 2020 |
    | **local** (`static`) | invisible to other files | private helpers |
    | **hidden** | shared by the files of one link, not visible outside | the private side of a library |
    | **lazy** | seen in an archive, not loaded yet | LLD's own word, and the next picture |

    The [ELF standard](https://gabi.xinuos.com/elf/05-symtab.html) for Linux programs sets the basic rules. It leaves gaps, for example what to do with two weak definitions: LLD takes the first.

    ### Archives: only what is needed

    An **archive** (`.a`) is a box of object files, and only the needed ones are taken out. Here `draw` needs `font`, which needs `color` from the first box. Can the traditional linker manage it? Drag the files.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Scan())
    return


@app.cell(hide_code=True)
def _():
    mo.callout(
        mo.md("**Challenge.** Make the one-pass linker succeed. No order of the three files is enough."),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"R = \text{all members reachable from } \texttt{main.o}", "Follow the needs, step by step. Assume that each name is defined in only one member."),
            (r"\text{loaded} \subseteq R", "A member is only loaded because a loaded one needs it. So a chain of needs leads back to main.o."),
            (r"\text{needed, seen before} \to \text{loaded now}", "LLD remembers the archive's names."),
            (r"\text{needed, not seen yet} \to \text{loaded later}", "When its archive is read, somebody already waits for it."),
            (r"\text{loaded} = R", "Every need is met, and nothing else is loaded. The order appears nowhere: it doesn't matter."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    If two archives define the same name, order does matter: the first one wins. The LLD authors [describe the idea](https://github.com/llvm/llvm-project/blob/main/lld/docs/NewLLD.md), and `--warn-backrefs` warns where older linkers would fail.

    ## 3. Drop and fold

    Every name is settled. But is every piece needed? Switch the dropping off and on, then fold: equal functions get equal colours.
    """)
    return


@app.cell(hide_code=True)
def _(robot):
    mo.ui.anywidget(Keep(links=robot))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Dropping is **garbage collection**: start at the entry point and follow the holes. It needs one section per function, so compile with `-ffunction-sections`. Folding is called **identical code folding** (ICF). `left` and `right` are equal only because `turn_l` and `turn_r` are. How can the linker be sure to finish?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{round } 0: \text{ same group} \Leftrightarrow \text{same bytes}", "Also the same kinds of holes, at the same places. Be optimistic: assume the rest is equal."),
            (r"\text{next round: compare the targets' groups}", "Two functions of one group stay together only if their holes lead to the same groups."),
            (r"g_0 \le g_1 \le g_2 \le \dots \le n", "g: number of groups. They only ever split, and n functions make at most n groups."),
            (r"g_{k+1} = g_k \;\Rightarrow\; \text{nothing split}", "Then the next round asks the same questions, and gets the same answers. Stop."),
            (r"\text{at most } n \text{ rounds}", "Before stopping, each round adds a group. At the end, equal functions call equal functions."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The optimistic start matters: two functions that call each other can still be found equal. [LLD](https://github.com/llvm/llvm-project/blob/main/lld/ELF/ICF.cpp) works this way. Folding made a set of Google programs [about 6% smaller](https://research.google.com/pubs/archive/36912.pdf).

    But there is a catch. C and C++ promise that different functions have different addresses, and a program may compare them. So LLD offers `--icf=safe`, which leaves functions alone if their address may matter.

    ## 4. Inside LLD

    Who does all this, and in what order? LLD is a handful of data structures, and passes that transform them one after the other. Step through the robot's link.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Passes())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    A **driver** calls the passes; the steps are in [`Driver.cpp`](https://github.com/llvm/llvm-project/blob/main/lld/ELF/Driver.cpp) and [`Writer.cpp`](https://github.com/llvm/llvm-project/blob/main/lld/ELF/Writer.cpp). The linker also writes some parts itself:

    | Part | Problem | Solution |
    | :--- | :--- | :--- |
    | **GOT** (global offset table) | the address is only known when the program starts, because it is in a shared library | the code reads it from a table, which is filled at the start |
    | **PLT** (procedure linkage table) | the same, for a call | the call goes to a tiny function, which jumps to the address in the table |
    | **Thunk** | on ARM64, a call reaches only 128 MiB | the call goes to a stepping stone nearby, which jumps far |

    Thunks are tricky, because adding one moves everything behind it, and other calls may then be too far. LLD looks at all calls again until nothing changes.

    ## 5. Shared libraries: the last holes

    So far, every library was copied into the program. A **shared library** (`.so`) stays a file of its own, and nobody knows its address until the program starts. Then a second linker takes over: the **dynamic loader**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Start())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Real files behave like this: LLD linked this robot too, and a small test loader ran it. **Preloading** is how some tools swap a function in a finished program, for example to find memory errors.

    | At link time (sections 1 to 4) | At the start |
    | :--- | :--- |
    | two strong definitions: error | no error: the first file in line wins |
    | a strong definition beats a weak one | on Linux, [weak or strong makes no difference](https://man7.org/linux/man-pages/man8/ld.so.8.html) |
    | the program's code gets its addresses | only tables are filled |

    A library can protect its own calls: a **hidden** symbol is not looked up by name at all. But why the detour through a table? The loader could simply fill the holes in the code.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{holes in the code: } kC", "k programs use a library with C bytes of code. Each has it at another address, so filled holes differ: k different copies."),
            (r"\text{holes in a table: } C + kG", "Now the code is the same everywhere, and one copy serves all. Only the table, G bytes, is private."),
            (r"kC - (C + kG) = (k - 1)C - kG", "What the table saves."),
            (r"2G < C,\; k \ge 2 \;\Rightarrow\; \text{saved} > 0", "(k − 1)C is at least kC/2, and that is more than kG. So with a small table, two programs are enough."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    With 100 programs, 2 MB of code and a 20 kB table, that is 200 MB against 4 MB. There is a second gain: code that nobody changes can be locked against writing.

    Asking at the first call makes the start faster if most functions are never called. But then the table must stay open for writing, which attackers like. So many systems now [fill it at the start and lock it](https://maskray.me/blog/2021-09-19-all-about-procedure-linkage-table) (`-z now -z relro`).

    ### More libraries while it runs

    So far the loader knew the libraries before `main` began. A program can also ask later, for example for a plugin that you just installed:

    ```c
    void *box = dlopen("./waltz.so", RTLD_NOW | RTLD_LOCAL);  // load it, fill its table
    if (!box) return puts(dlerror()), 1;                      // no such file, or a name is missing
    void (*dance)(void) = (void (*)(void))dlsym(box, "dance"); // the address of a name
    if (dance) dance();
    dlclose(box);                                             // not needed any more
    ```

    Here two plugins both have a function called `steps`. Tango should be slow-slow-quick, but look what happens:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Plugins())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The [rule](https://man7.org/linux/man-pages/man3/dlopen.3.html): first the files from the start, then plugins opened for everyone (`RTLD_GLOBAL`), and last the plugin itself. To be safe, open plugins privately (`RTLD_LOCAL`), and link them with `-Bsymbolic` or hide their helpers, so that their own calls stay inside.

    For the linker, `"dance"` in `dlsym` is only a text, not a hole. So if plugins need a function of the program itself, section 3 may drop it. `--export-dynamic` keeps it.

    ### Symbol versions: one name, two meanings

    A library lives for decades. In year 1, `print` prints a text. In year 2, its authors want it to end the line as well. What happens to all the programs out there?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Versions())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The library's authors give LLD a list of versions, and mark which function is which:

    ```c
    // libio.map:  IO_1 { global: print; local: *; };   IO_2 { global: print; } IO_1;
    // ld.lld -shared --version-script libio.map ...
    __asm__(".symver print_old, print@IO_1");   // for programs that ask for it
    __asm__(".symver print_new, print@@IO_2");  // @@: what new programs get
    ```

    When a program is linked, the linker writes down the version that it saw. Linux's C library really has [two `memcpy`](https://maskray.me/blog/2020-11-26-all-about-symbol-versioning): when a faster one stopped copying strictly forwards, programs that relied on it broke, so they still get the old one.

    This also explains a famous error, `version 'GLIBC_2.34' not found`: the program was linked on a newer system than the one it runs on. Link on the oldest system you want to support.

    ### One name, a value for each thread

    One kind of variable has no single address, not even while the program runs. Threads share all memory, but `thread_local` gives each one its own copy. What can the linker write into the hole then?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Threads())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"d = \text{place} - \text{size} = 0 - 8", "The linker collects these variables in a template of 8 bytes. steps is at its start, 8 before its end."),
            (r"\text{address}_t = \text{fs}_t + d", "Thread t's copy of the template ends where its register fs points. This is the layout on x86-64."),
            (r"\text{address}_s - \text{address}_t = \text{fs}_s - \text{fs}_t", "d cancels. Different threads have different fs, and their copies don't overlap."),
            (r"\text{one } d, \text{ many variables}", "So a single number in the code serves every thread, even those that start later."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The more is known, the shorter [the way](https://maskray.me/blog/2021-02-14-all-about-thread-local-storage):

    | The variable is in | The code | Who knows the distance |
    | :--- | :--- | :--- |
    | the program | `%fs:-8` | the linker |
    | a library from the start | reads the distance from the table (GOT) | the loader |
    | any library, also a plugin | calls `__tls_get_addr` | nobody; it looks for the thread's block |

    The compiler can't know where its code will end up, so with `-fPIC` it chooses the last way. If the file then becomes part of a program, LLD **rewrites the instructions**: we linked such a file, and the call was replaced by the plain distance −8.

    ## 6. Debug information: the way back

    The robot runs, and one day it crashes. In which line? The processor knows only an address. With `-g`, the compiler adds notes in a format called [DWARF](https://dwarfstd.org/), and the linker fills the holes in those too.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Lines(data=LINES))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This is the table that LLD really wrote. The compiler didn't know the addresses, so each function's first row has a hole. The later rows only store **differences**, which stay right wherever the function goes. A step often fits in one byte:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"(a, l) = (\text{address step}, \text{line step})", "From one row to the next. Say a = 9 bytes and l = 1 line."),
            (r"b = 13 + 14a + (l + 5)", "One byte for both, if l is from −5 to 8 and b is at most 255. Here 13 + 126 + 6 = 145."),
            (r"b - 13 = 14a + (l + 5), \quad 0 \le l + 5 < 14", "To read it, divide by 14. The remainder is smaller than 14, so there is only one answer."),
            (r"132 = 14 \cdot 9 + 6 \;\Rightarrow\; (a, l) = (9, 1)", "Here b − 13 = 132. The quotient is a = 9, the remainder gives l = 6 − 5 = 1. Nothing is lost."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Clang uses these numbers; bigger steps and new columns take a few more bytes. The linker never has to decode them. It copies the table and fills one hole per function.

    What does an address hole get if its function was dropped in section 3? LLD [writes 0](https://github.com/llvm/llvm-project/blob/main/lld/ELF/InputSection.cpp), so that the debugger doesn't mistake other code for it.

    ### What is it? Types

    A debugger also shows variables. In memory, those are only bytes. DWARF describes them as a **tree** of entries that point to each other:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Pose())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Only the address of `pose` is a hole for the linker. Offsets and sizes are the compiler's business.

    ### Who called? The call stack

    A crash inside `print` is rarely `print`'s fault. When a function is called, the processor puts the **return address** on the **stack**, a pile of values in memory; the register `rsp` points to its top. This is a recorded run of the robot. Stop it anywhere:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Frames(lines=LINES, run=RUN))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    But the stack also holds other values. How does the debugger know which ones are return addresses?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"E = \text{rsp} + o", "The frame's end. The compiler knows how far each instruction is from it, and writes o into a table."),
            (r"\text{return address} = \text{memory}[E - 8]", "The call put it there, just before the function began. It tells where the caller goes on."),
            (r"\text{rsp}_{\text{caller}} = E", "Returning takes the address off the stack. So we know the caller's rsp without returning."),
            (r"E' = E + o'", "Place and rsp are known again: look up o' for the caller and repeat, until the start is reached."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The same table serves C++ exceptions, which have to find their way out through the callers. So it stays in the program (`.eh_frame`) even when everything else is stripped. LLD drops the entries of dropped functions, and can add a sorted index (`.eh_frame_hdr`), so that nobody has to read the whole table.

    ### The whole format

    Sizes are from our robot, which has 188 bytes of code:

    | Part | What it answers | Bytes |
    | :--- | :--- | ---: |
    | `.debug_line` | which line is this? | 1,015 |
    | `.debug_info` | the tree: functions, variables, types | 1,064 |
    | `.debug_abbrev` | shapes of entries, so that each entry needs only a number for its shape | 1,150 |
    | `.debug_frame` | where is the return address? | 576 |
    | `.debug_loclists` | where is this variable, at this address? | 143 |
    | `.debug_rnglists` | which addresses belong to this file? | 81 |
    | `.debug_str`, `.debug_line_str` | names, each stored once | 329 |
    | `.debug_str_offsets`, `.debug_addr` | lists of names and addresses, so that most holes are in one place | 664 |

    That is far more than the code. There are three places to keep it:

    | Place | Good | Bad |
    | :--- | :--- | :--- |
    | in the program | nothing to lose | the linker copies everything |
    | in a second file, cut off after the link | small program; a **build ID** in both files shows that they belong together | the link is just as slow |
    | in files next to the objects (`-gsplit-dwarf`) | the linker never reads most of it | many files to keep |

    How huge? [One debug build of TensorFlow](https://arxiv.org/abs/2608.23228) has 24 GiB of object files. Firefox's has 21 million strings to merge, and almost three quarters of them are copies.

    ## 7. Make it fast

    LLD's own notes count what goes into one large Chrome: 17,000 files, 6.3 million symbols and 13 million relocations. Just putting the names into a hash table took 1.5 of 15 seconds.

    ### Rule 1: do less

    | Trick | Why it helps |
    | :--- | :--- |
    | Look up each name **once**, then keep a pointer | when a better definition comes, the Symbol is overwritten in place, and all pointers are right |
    | Don't read what you don't need yet | unused archive members and dropped sections cost almost nothing |
    | Decide first, then copy once | the program is written in a single pass, each byte in its final place |

    ### Rule 2: use every core, in every pass

    [mold](https://arxiv.org/abs/2608.23228) was started by the original author of LLD. Its paper measured one link of Firefox with 32 threads, and then with single passes on one thread.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Cores())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"T(n) = s + \frac{p}{n}", "s: seconds that only one thread can work. p: work that n threads can share perfectly."),
            (r"\frac{p}{n} > 0 \;\Rightarrow\; T(n) > s", "However many threads there are."),
            (r"\text{speed-up} = \frac{s + p}{T(n)} < \frac{s + p}{s}", "Amdahl's law: if a quarter is serial, never more than 4 times faster."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So every pass must be parallel, even the awkward ones. Settling names is the hardest: threads that all claim the same name arrive in a random order.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Race())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"c = (\text{rank}, \text{position})", "Each claim is a pair. Compare ranks first, then positions on the command line. No two are equal."),
            (r"\text{owner} \leftarrow \min(\text{owner}, c)", "Each thread does this in one unbreakable step (compare-and-swap), and repeats it if another was faster."),
            (r"\min(\min(a, b), c) = \min(\min(c, a), b)", "The smallest of several things doesn't depend on the order of asking."),
            (r"\text{owner} = \min(c_1, \dots, c_n)", "Always the same winner. The program is the same, byte for byte, on every run."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    For this, mold first reads *all* files, even all archive members, and only then settles the names. More work, but all of it parallel. Another way to avoid waiting is to give each thread its own part, as when merging equal strings:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Bins())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    LLD and mold use this trick in several places. The last two steps, sizes first and then positions, also give addresses to millions of sections. Here is what it all adds up to:

    | Debug build (seconds) | GNU ld | gold | LLD | mold |
    | :--- | ---: | ---: | ---: | ---: |
    | Clang | 81.8 | 91.3 | 4.5 | 1.5 |
    | Firefox | 92.9 | can't link it | 4.4 | 0.9 |
    | Chromium | can't link it | can't link it | 13.2 | 1.9 |

    These are the mold author's own [measurements](https://arxiv.org/abs/2608.23228), on 64 cores. They gave LLD 22 four of mold's system tricks, so as shipped it is slower than here. LLD is catching up: its development version now also [drops sections in parallel](https://github.com/llvm/llvm-project/blob/main/lld/ELF/MarkLive.cpp). [Wild](https://github.com/wild-linker/wild), a newer linker, aims to relink only what changed.

    ## Putting it together

    Choose the files and options, and get the robot. All 16 programs were linked on this page by a small real linker, which you can download below.
    """)
    return


@app.cell(hide_code=True)
def _(robot):
    mo.ui.anywidget(Link(links=robot))
    return


@app.cell(hide_code=True)
def _():
    mo.callout(
        mo.md("**Challenge.** Build the smallest robot that is called Ada and logs."),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Try it yourself

    Write the heart of a linker: a name has the definition `old`, and now a file offers `new`. Return the one that stays, or `"error"`. Click outside the box to test.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
            def settle(old, new):
                # old and new are "strong", "common" or "weak"
                if new == "strong":
                    return new
                return old
        """).strip(),
        language="python",
        debounce=True,
    )
    mo.vstack([editor])
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _tests = [
        ("strong", "strong", "error"),
        ("weak", "strong", "strong"),
        ("strong", "weak", "strong"),
        ("weak", "common", "common"),
        ("common", "strong", "strong"),
        ("common", "weak", "common"),
        ("weak", "weak", "weak"),
    ]
    try:
        _got = run_reader_code(editor.value, "settle", [t[:2] for t in _tests])
        _ok = [g == t[2] for g, t in zip(_got, _tests, strict=True)]
        _text = "\n".join(
            f"- {'✓' if o else '✗'} {t[0]}, then {t[1]}: {g}" + ("" if o else f", should be {t[2]}")
            for o, t, g in zip(_ok, _tests, _got, strict=True)
        )
        _done = all(_ok)
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        _text, _done = f"{type(error).__name__}: {error}", False
    mo.callout(mo.md(_text), kind="success" if _done else "warn")
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md("""
    ```python
    def settle(old, new):
        rank = {"weak": 1, "common": 2, "strong": 3}
        if old == new == "strong":
            return "error"
        return new if rank[new] > rank[old] else old
    ```
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Take it with you

    `mini_linker.py` is a real linker for x86-64 Linux, without any packages. It reads `.o` and `.a` files, follows the rules above, and writes a program that runs. It can't do shared libraries, thread-local variables or debug information.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Settle names (2)": mo.md(f"```python\n{part('def offer', '@staticmethod')}\n```"),
                    "Drop and fold (3)": mo.md(f"```python\n{part('def mark_live', '# 3. Give')}\n```"),
                    "Fill the holes (1)": mo.md(f"```python\n{part('def fill', 'def main')}\n```"),
                    "The robot, and how to build it": mo.md(f"```cpp\n{SOURCE}\n```"),
                }
            ),
            mo.hstack(
                [
                    mo.download(CODE.encode(), filename="mini_linker.py", label="Download mini_linker.py"),
                    mo.download(SOURCE.encode(), filename="robot.txt", label="Download the robot's source"),
                ],
                justify="start",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Check yourself

    Drag each cause to what you see.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What happened?",
            left=[
                "Error: duplicate symbol",
                "Error: undefined symbol, though the archive is given",
                "A function pointer is 0, but there is no error",
                "Your own function replaces the library's default",
                "Two different functions have the same address",
                "A template is in 50 files, but once in the program",
                "32 cores, but hardly faster than 4",
                "A finished program uses another print, without a new link",
                "The program runs, but a crash shows only an address",
                "One plugin calls a function of another by mistake",
                "Error at the start: version not found",
            ],
            right=[
                "Identical code folding",
                "A COMDAT group",
                "Two strong definitions",
                "A pass that only one thread can do",
                "A weak reference that nobody answered",
                "The default is a weak definition",
                "A one-pass linker read it too early",
                "It was stripped",
                "A library was preloaded",
                "The program was linked on a newer system",
                "It was opened for everyone",
            ],
            correct_matches={0: 2, 1: 6, 2: 4, 3: 5, 4: 0, 5: 1, 6: 3, 7: 8, 8: 7, 9: 10, 10: 9},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** code that libraries run when they are loaded, linker scripts, how a debugger stops a program, and the other file formats (Windows and macOS have their own, and LLD has a separate linker for each).
    """)
    return


if __name__ == "__main__":
    app.run()
