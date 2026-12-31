# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "altair",
#     "anywidget",
#     "marimo",
#     "marimo-learn",
#     "traitlets",
#     "wigglystuff",
# ]
#
# [tool.curriculum]
# title = "Wave function collapse: terrain that always fits together"
# summary = "Fill a map like a Sudoku, watch choices ripple through islands and rivers, escape dead ends, grow new land from your own sketch, and see where noise still does better."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Wave function collapse")

with app.setup:
    import ast
    import math
    import random
    import sys
    import types
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    BASE = r"""
    // One meaning per colour, everywhere: the map's own colours for land and water, purple = what is chosen or changing, red = broken or stuck, green = solved.
    const C = { pick: "#a44bb3", bad: "#e0442e", good: "#15a88a" };
    const LAND = { sea: [74, 144, 200], sand: [232, 210, 145], grass: [150, 200, 110], forest: [66, 138, 84], rock: [142, 138, 148] };
    const div = cls => { const d = document.createElement("div"); d.className = cls; return d; };
    const button = (text, act) => { const b = document.createElement("button"); b.textContent = text; b.addEventListener("click", act); return b; };
    const listen = (model, names, draw) => {
      names.forEach(n => model.on(`change:${n}`, draw)); draw();
      return () => names.forEach(n => model.off(`change:${n}`, draw));
    };
    const save = (model, values) => { Object.entries(values).forEach(([k, v]) => model.set(k, v)); model.save_changes(); };
    // Buttons of which one is on: [value, text] pairs for one trait.
    const choice = (model, key, list) => { const all = list.map(([v, t]) => [v, button(t, () => save(model, { [key]: v }))]);
      return [all.map(a => a[1]), () => all.forEach(([v, b]) => b.setAttribute("aria-pressed", v === model.get(key)))]; };
    const slider = (label, min, max, step, act) => { const l = document.createElement("label"), i = document.createElement("input"), b = document.createElement("b"); Object.assign(i, { type: "range", min, max, step }); i.setAttribute("aria-label", label); l.append(label, i, b); i.addEventListener("input", () => act(+i.value)); return [l, i, b]; };
    const heading = text => { const h = document.createElement("h5"); h.textContent = text; return h; };
    const rgb = (c, a = 1) => `rgba(${c.map(Math.round).join(",")},${a})`;
    // A canvas for w x h cells, sharp on every screen. Returns the canvas, its context and the cell size.
    const board = (w, h, wide) => { const c = document.createElement("canvas"), s = Math.floor(wide / w), k = 2; c.width = w * s * k; c.height = h * s * k; c.style.cssText = `width:${w * s}px;max-width:100%;display:block;border-radius:6px`; const g = c.getContext("2d"); g.scale(k, k); return [c, g, s]; };
    const cellAt = (c, e, w, h) => { const b = c.getBoundingClientRect(), x = Math.floor((e.clientX - b.left) / b.width * w), y = Math.floor((e.clientY - b.top) / b.height * h); return x < 0 || y < 0 || x >= w || y >= h ? -1 : y * w + x; };
    // One tile: [land, sides with water]. Sides run up, right, down, left.
    const tile = (g, x, y, s, [land, water, spring]) => {
      g.fillStyle = rgb(LAND[land]); g.fillRect(x, y, s + .3, s + .3); const u = s / 24; if (s < 9 && !water) return;
      const line = (w, c, pts) => { g.strokeStyle = c; g.lineWidth = w * u; g.lineCap = "round"; g.lineJoin = "round"; g.beginPath(); pts.forEach(([a, b], i) => i ? g.lineTo(x + a * u, y + b * u) : g.moveTo(x + a * u, y + b * u)); g.stroke(); };
      const tri = (c, a, b, w, h) => { g.fillStyle = c; g.beginPath(); g.moveTo(x + a * u, y + (b - h) * u); g.lineTo(x + (a + w) * u, y + b * u); g.lineTo(x + (a - w) * u, y + b * u); g.fill(); };
      if (land === "sea") { line(1.4, "#ffffff66", [[4, 9], [7, 7], [10, 9]]); line(1.4, "#ffffff66", [[13, 17], [16, 15], [19, 17]]); }
      if (land === "forest") { tri("#2c6b3f", 7, 12, 5, 9); tri("#2c6b3f", 16, 20, 6, 11); }
      if (land === "rock") { tri("#6d6975", 12, 20, 9, 15); tri("#f2f2f5", 12, 10.5, 3.2, 5.4); }
      if (land === "sand" && !water) { g.fillStyle = "#b99a4e99"; [[6, 7], [16, 5], [11, 14], [19, 18], [5, 19]].forEach(([a, b]) => g.fillRect(x + a * u, y + b * u, 1.7 * u, 1.7 * u)); }
      if (land === "grass" && !water) { line(1.2, "#5d9440aa", [[7, 9], [8, 5]]); line(1.2, "#5d9440aa", [[16, 18], [17, 14]]); }
      if (water) { const ends = [[12, 0], [24, 12], [12, 24], [0, 12]]; g.save(); g.beginPath(); g.rect(x, y, s, s); g.clip(); [...water].forEach((on, i) => { if (on === "1") line(8, rgb(LAND.sea), [[12, 12], ends[i]]); }); if (spring) { g.fillStyle = rgb(LAND.sea); g.beginPath(); g.arc(x + 12 * u, y + 12 * u, 6.5 * u, 0, 7); g.fill(); } g.restore(); }
    };
    const bits = m => { const out = []; for (let t = 0; m; t++, m = Math.floor(m / 2)) if (m % 2) out.push(t); return out; };
    // A cell that is still open: the average colour of its options, faint.
    const cloud = (g, x, y, s, options, tiles) => { const m = [0, 0, 0]; options.forEach(t => LAND[tiles[t][0]].forEach((v, i) => { m[i] += v / options.length; })); g.clearRect(x, y, s, s); g.fillStyle = rgb(m, .42); g.fillRect(x, y, s, s); g.fillStyle = "#8a8f9855"; g.beginPath(); g.arc(x + s / 2, y + s / 2, s * .09, 0, 7); g.fill(); };
    const cell = (g, i, w, s, mask, tiles) => { const x = i % w * s, y = Math.floor(i / w) * s, o = bits(mask); if (o.length === 1) tile(g, x, y, s, tiles[o[0]]); else if (o.length) cloud(g, x, y, s, o, tiles); else { g.fillStyle = C.bad; g.fillRect(x, y, s, s); } };
    const box = (g, x, y, w, h, color, thick = 3) => { g.strokeStyle = color; g.lineWidth = thick; g.strokeRect(x + thick / 2, y + thick / 2, w - thick, h - thick); };
    // Marks a border that breaks a rule: side 1 is the right edge of cell i, side 2 its lower edge.
    const crack = (g, i, side, w, s) => { const x = i % w * s, y = Math.floor(i / w) * s; g.strokeStyle = C.bad; g.lineWidth = Math.max(3, s * .16); g.lineCap = "round"; g.beginPath(); if (side === 1) { g.moveTo(x + s, y + 2); g.lineTo(x + s, y + s - 2); } else { g.moveTo(x + 2, y + s); g.lineTo(x + s - 2, y + s); } g.stroke(); };
    """

    BASE_CSS = """
    .pg { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); }
    .pg button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .pg button[aria-pressed=true] { background: #a44bb333; border-color: #a44bb3; }
    .pg button:disabled { opacity: .35; cursor: default; }
    .pg .bar { display: flex; flex-wrap: wrap; gap: 7px; margin: 4px 0 8px; align-items: center; }
    .pg .gap { width: 12px; }
    .pg label { display: inline-flex; align-items: center; gap: 7px; } .pg label b { min-width: 3.4em; font-variant-numeric: tabular-nums; }
    .pg input[type=range] { accent-color: #a44bb3; width: 130px; }
    .pg .say { min-height: 3em; line-height: 1.45; margin: 8px 0; }
    .pg .cols { display: flex; flex-wrap: wrap; gap: 14px; align-items: flex-start; }
    .pg h5 { margin: 0 0 4px; font: 600 12px system-ui, sans-serif; color: light-dark(#59606b, #a9b0ba); }
    .pg canvas { background: light-dark(#f6f7f8, #1d2126); } .pg canvas:focus { outline: 2px solid #a44bb3; outline-offset: 2px; }
    .pg .goals { display: grid; gap: 5px; margin: 8px 0; } .pg .goal { padding: 5px 10px; border-radius: 6px; border: 1px solid #8a8f9866; } .pg .goal.ok { border-color: #15a88a; background: #15a88a26; font-weight: 600; }
    .pg .swatch { width: 14px; height: 14px; border-radius: 3px; display: inline-block; vertical-align: -2px; margin-right: 5px; }
    """

    TINYWFC = r'''
    """Wave function collapse in plain Python. A cell's options are the bits of one whole number."""

    import heapq
    import math
    import random
    from collections import deque

    STEPS = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # up, right, down, left

    # Which edges may face each other. Water in a river only meets water in a river.
    FACING = {
        "sea": {"sea", "sand", "mouth"},
        "sand": {"sea", "sand", "grass"},
        "grass": {"sand", "grass", "forest"},
        "forest": {"grass", "forest", "rock"},
        "rock": {"forest", "rock"},
        "river": {"river"},
        "mouth": {"sea"},
    }


    def turned(name, weight, edges, times):
        """The same tile in several directions."""
        return [(f"{name}{k}", weight, edges[-k:] + edges[:-k]) for k in range(times)]


    PLAIN = [(name, 1.0, [name] * 4) for name in ("sea", "sand", "grass", "forest", "rock")]
    RIVERS = [
        *turned("straight", 0.12, ["river", "grass", "river", "grass"], 2),
        *turned("bend", 0.06, ["river", "river", "grass", "grass"], 4),
        *turned("join", 0.01, ["river", "river", "grass", "river"], 4),
        *turned("spring", 0.05, ["rock", "rock", "river", "rock"], 4),
        *turned("mouth", 0.05, ["river", "sand", "mouth", "sand"], 4),
    ]


    class Rules:
        """For every tile and side: which tiles may be there."""

        def __init__(self, weights, partners):
            self.weights = weights
            self.partners = partners  # partners[side][tile] is a set of options
            self.all = (1 << len(weights)) - 1
            self.seen = {}
            self.groups = []  # tiles with the same partners can be handled together
            for side in partners:
                same = {}
                for tile, fits in enumerate(side):
                    same[fits] = same.get(fits, 0) | 1 << tile
                self.groups.append([(members, fits) for fits, members in same.items()])

        def allowed(self, options, side):
            """Everything that fits next to at least one of the options."""
            key = (options, side)
            if key not in self.seen:
                result = 0
                for members, fits in self.groups[side]:
                    if options & members:
                        result |= fits
                self.seen[key] = result
            return self.seen[key]


    def tiles_in(options):
        """The tiles whose bit is set."""
        while options:
            low = options & -options
            yield low.bit_length() - 1
            options ^= low


    def rules_from_edges(tiles):
        partners = [
            [sum(1 << j for j, b in enumerate(tiles) if b[2][(side + 2) % 4] in FACING[a[2][side]]) for a in tiles]
            for side in range(4)
        ]
        return Rules([weight for _, weight, _ in tiles], partners)


    def rules_from_sample(rows, n, turn=False):
        """Cut a small map into pieces of n x n. Two pieces may be neighbours if their overlap agrees."""
        height, width = len(rows), len(rows[0])
        count = {}
        for y in range(height - n + 1):
            for x in range(width - n + 1):
                piece = tuple(tuple(rows[y + j][x : x + n]) for j in range(n))
                for _ in range(4 if turn else 1):
                    count[piece] = count.get(piece, 0) + 1
                    piece = tuple(zip(*piece[::-1], strict=True))
        pieces = list(count)

        partners = []
        for dx, dy in STEPS:
            mine = [(y, x) for y in range(max(0, dy), min(n, n + dy)) for x in range(max(0, dx), min(n, n + dx))]
            fits = {}
            for j, piece in enumerate(pieces):  # what each piece shows on the overlap, seen from its neighbour
                seen = tuple(piece[y - dy][x - dx] for y, x in mine)
                fits[seen] = fits.get(seen, 0) | 1 << j
            partners.append([fits.get(tuple(piece[y][x] for y, x in mine), 0) for piece in pieces])
        return Rules([count[p] for p in pieces], partners), pieces


    class Map:
        """A grid in which every cell starts with every option."""

        def __init__(self, width, height, rules, seed=0, order="entropy", weights=None):
            self.width, self.height, self.rules, self.order = width, height, rules, order
            self.random = random.Random(seed)
            self.cells = [rules.all] * (width * height)
            self.weights = weights  # one list per cell, if some places prefer some tiles
            self.near = [
                [
                    (side, (y + dy) * width + x + dx)
                    for side, (dx, dy) in enumerate(STEPS)
                    if 0 <= x + dx < width and 0 <= y + dy < height
                ]
                for y in range(height)
                for x in range(width)
            ]
            self.queue = []
            self.known = {}
            for i in range(width * height):
                self.remember(i)

        def entropy(self, i):
            """How open the choice still is: 0 when one tile is certain to win."""
            options = self.cells[i]
            if self.weights is None and options in self.known:
                return self.known[options]
            w = [(self.weights[i] if self.weights else self.rules.weights)[t] for t in tiles_in(options)]
            total = sum(w)
            self.known[options] = value = -sum(v / total * math.log2(v / total) for v in w if v)
            return value

        def remember(self, i):
            rank = {"entropy": self.entropy, "line": lambda i: i, "random": lambda i: 0}[self.order](i)
            heapq.heappush(self.queue, (rank, self.random.random(), i, self.cells[i]))

        def next_cell(self):
            while self.queue:
                _, _, i, options = heapq.heappop(self.queue)
                if options == self.cells[i] and options.bit_count() > 1:
                    return i
            return None

        def keep(self, i, options):
            """Limit cell i to these options and let the news ripple out. False: some cell has none left."""
            self.changed = []
            todo = deque([i] if self.limit(i, options) else [])
            waiting = set(todo)
            while todo:
                i = todo.popleft()
                waiting.discard(i)
                if not self.cells[i]:
                    return False
                for side, j in self.near[i]:
                    if self.limit(j, self.rules.allowed(self.cells[i], side)) and j not in waiting:
                        todo.append(j)
                        waiting.add(j)
            return True

        def limit(self, i, options):
            smaller = self.cells[i] & options
            if smaller == self.cells[i]:
                return False
            self.cells[i] = smaller
            self.changed.append(i)
            if smaller.bit_count() > 1:
                self.remember(i)
            return True

        def pick(self, i):
            options = list(tiles_in(self.cells[i]))
            weights = self.weights[i] if self.weights else self.rules.weights
            return self.random.choices(options, [weights[t] for t in options])[0]

        def step(self):
            """Choose one cell. True: go on. False: stuck. None: finished."""
            i = self.next_cell()
            return None if i is None else self.keep(i, 1 << self.pick(i))

        def finish(self):
            while (state := self.step()) is not None:
                if not state:
                    return False
            return True


    def generate(width, height, rules, seed=0, tries=100, **options):
        """Start over whenever the map gets stuck."""
        for attempt in range(tries):
            world = Map(width, height, rules, seed * 1000 + attempt, **options)
            if world.finish():
                return world
        return None


    def in_blocks(width, height, rules, start, size=12, seed=0, tries=20, **options):
        """Start from any map that obeys the rules, then redo it window by window, half overlapping."""
        done, failures = [start] * (width * height), 0
        half = size // 2
        for top in range(0, max(1, height - half), half):
            for left in range(0, max(1, width - half), half):
                w, h = min(size, width - left), min(size, height - top)
                for attempt in range(tries):
                    block = Map(w, h, rules, f"{seed} {left} {top} {attempt}", **options)
                    if fit(block, done, width, height, left, top) and block.finish():
                        for i, tile in enumerate(block.cells):
                            done[(top + i // w) * width + left + i % w] = tile.bit_length() - 1
                        break
                    failures += 1  # nothing is lost: the old tiles are still there, and they fit
        return done, failures


    def fit(block, done, width, height, left, top):
        """The tiles around the block stay, so its edge must agree with them."""
        for i in range(block.width * block.height):
            x, y = left + i % block.width, top + i // block.width
            for side, (dx, dy) in enumerate(STEPS):
                u, v = x + dx, y + dy
                inside = left <= u < left + block.width and top <= v < top + block.height
                if not inside and 0 <= u < width and 0 <= v < height:
                    around = block.rules.partners[(side + 2) % 4][done[v * width + u]]
                    if not block.keep(i, block.cells[i] & around):
                        return False
        return True


    def noise(width, height, seed=0, size=12, layers=3):
        """Perlin noise: smooth hills from random slopes on a coarse grid. Each layer is finer and fainter."""
        rng, total = random.Random(seed), [0.0] * (width * height)

        def smooth(t):
            return t * t * t * (t * (6 * t - 15) + 10)

        for layer in range(layers):
            cell = size / 2**layer
            across, down = int(width / cell) + 2, int(height / cell) + 2
            slopes = [[(math.cos(a), math.sin(a)) for a in [rng.uniform(0, math.tau)]][0] for _ in range(across * down)]
            for i in range(width * height):
                x, y = (i % width + 0.5) / cell, (i // width + 0.5) / cell
                u, v = int(x), int(y)
                corner = [
                    slopes[(v + b) * across + u + a][0] * (x - u - a) + slopes[(v + b) * across + u + a][1] * (y - v - b)
                    for b in (0, 1)
                    for a in (0, 1)
                ]
                s, t = smooth(x - u), smooth(y - v)
                top, low = corner[0] + s * (corner[1] - corner[0]), corner[2] + s * (corner[3] - corner[2])
                total[i] += (top + t * (low - top)) / 2**layer
        return total


    def guided(rules, levels, targets, strength):
        """Weights per cell: a tile gets rarer the further its level is from the target."""
        return [
            [w * math.exp(-strength * abs(level - goal)) for w, level in zip(rules.weights, levels, strict=True)]
            for goal in targets
        ]
    '''
    TINYWFC = dedent(TINYWFC).strip() + "\n"
    wfc = types.ModuleType("tinywfc")
    exec(compile(TINYWFC, "tinywfc.py", "exec"), wfc.__dict__)  # noqa: S102

    LAND_TILES = wfc.PLAIN + wfc.RIVERS
    LAND_RULES = wfc.rules_from_edges(LAND_TILES)
    LEVELS = [0, 1, 2, 3, 4] + [2] * 10 + [4] * 4 + [1] * 4  # height of each tile, from sea to rock

    # Small sketches: 0 sea, 1 sand, 2 grass, 3 forest, 4 rock.
    SKETCHES = {
        "islands": [
            "00000000000000",
            "00011100000000",
            "00112211100000",
            "01122222110000",
            "01223322211000",
            "01233332221100",
            "01223322221100",
            "01122222211000",
            "00112221110000",
            "00011110000000",
            "00000000000000",
        ],
        "rivers": [
            "33332202223333",
            "33322002222333",
            "33222022222233",
            "22220022222222",
            "22220022233222",
            "00002223333222",
            "22202222332200",
            "22200002222002",
            "33222000000022",
            "33332220222233",
            "33332220022333",
        ],
        "terraces": [
            "44444333222211",
            "44443332222110",
            "44433322211100",
            "44433322111000",
            "44443332211000",
            "44443332221100",
            "44443322221110",
            "44433322211100",
            "44333222111000",
            "43332221110000",
            "33322211100000",
        ],
    }

    # Measured on one Apple M2 Max: [side of the map, milliseconds per finished map].
    COST = {
        "start over, lowest entropy": [
            [12, 2.0],
            [24, 8.6],
            [36, 24.3],
            [48, 58.1],
            [60, 128.1],
            [72, 246.6],
            [84, 700.7],
            [96, 1708.6],
        ],
        "start over, line by line": [
            [12, 1.5],
            [24, 6.9],
            [36, 17.4],
            [48, 32.3],
            [60, 50.4],
            [72, 69.4],
            [84, 95.9],
            [96, 132.1],
        ],
        "window by window": [
            [12, 1.9],
            [24, 18.9],
            [36, 56.8],
            [48, 116.0],
            [60, 198.7],
            [72, 300.1],
            [84, 426.6],
            [96, 569.4],
        ],
    }


@app.function(hide_code=True)
def looks(tiles):
    """What the browser needs to draw each tile: the land, the sides with water, and whether it is a spring."""
    land = {
        "spring": "rock",
        "mouth": "sand",
        "straight": "grass",
        "bend": "grass",
        "join": "grass",
    }
    return [
        [
            land.get(name.rstrip("0123"), name),
            "".join("01"[edge in ("river", "mouth")] for edge in edges) if "river" in edges else "",
            name.startswith("spring"),
        ]
        for name, _, edges in tiles
    ]


@app.function(hide_code=True)
def proof(steps, height=190):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.class_definition(hide_code=True)
class Pick(anywidget.AnyWidget):
    """A small map with all options in view. The reader chooses, and the ripple removes what no longer fits."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const W = model.get("width"), H = model.get("height"), tiles = model.get("tiles"), names = model.get("names"), root = div("pg"), bar = div("bar"), say = div("say"), [c, g, s] = board(W, H, model.get("wide"));
      c.tabIndex = 0; c.style.cursor = "pointer"; c.setAttribute("role", "application"); c.setAttribute("aria-label", "Map. Arrow keys move, number keys choose an option."); let n = 0, now = null, timer = 0, at = -1;
      const act = (what, i = 0, t = 0) => save(model, { act: [what, i, t, ++n] });
      const undo = button("‹ Undo", () => act("undo")), auto = button("Choose one for me", () => act("auto")), again = button("Start again", () => act("reset"));
      const [reach, show] = choice(model, "reach", [["full", "Full ripple"], ["near", "Only direct neighbours"]]); const gap = div("gap");
      bar.append(undo, auto, again); if (model.get("switchable")) bar.append(gap, ...reach); root.append(bar, say, c); el.append(root);
      const spots = o => { const k = o.length < 5 ? 2 : 3, q = s / k; return o.map((t, j) => [t, j % k * q, Math.floor(j / k) * q, q]); };
      const paint = hot => { g.clearRect(0, 0, W * s, H * s); now.forEach((m, i) => { const x = i % W * s, y = Math.floor(i / W) * s, o = bits(m);
          if (o.length === 1) tile(g, x, y, s, tiles[o[0]]); else if (!o.length) { g.fillStyle = C.bad; g.fillRect(x, y, s, s); } else spots(o).forEach(([t, a, b, q]) => tile(g, x + a + 2, y + b + 2, q - 4, tiles[t]));
          g.strokeStyle = "#8a8f9855"; g.lineWidth = 1; g.strokeRect(x + .5, y + .5, s, s); if (hot && hot.has(i)) box(g, x + 1, y + 1, s - 2, s - 2, C.pick, 3); }); if (at >= 0) box(g, at % W * s + 3, Math.floor(at / W) * s + 3, s - 6, s - 6, "#1f2328", 2); };
      const draw = () => { show(); clearInterval(timer); const d = model.get("data"); undo.disabled = !d.depth; auto.disabled = d.state !== "open"; say.innerHTML = d.say;
        if (!now || !d.wave.length) { now = d.cells; paint(); return; }
        // Play the ripple ring by ring, away from the chosen cell.
        now = [...d.before]; const far = i => Math.abs(i % W - d.from % W) + Math.abs(Math.floor(i / W) - Math.floor(d.from / W)), last = Math.max(...d.wave.map(far)); let r = 0;
        const ring = () => { const hot = new Set(d.wave.filter(i => far(i) === r)); hot.forEach(i => { now[i] = d.cells[i]; }); paint(hot); if (r++ > last) { clearInterval(timer); now = d.cells; paint(); } }; ring(); timer = setInterval(ring, 170); };
      c.addEventListener("click", e => { const i = cellAt(c, e, W, H), d = model.get("data"); if (i < 0 || d.state !== "open") return; at = -1; const o = bits(d.cells[i]); if (o.length < 2) return; const b = c.getBoundingClientRect(), x = (e.clientX - b.left) / b.width * W * s - i % W * s, y = (e.clientY - b.top) / b.height * H * s - Math.floor(i / W) * s; const hit = spots(o).find(([, a, z, q]) => x >= a && x < a + q && y >= z && y < z + q); if (hit) act("pick", i, hit[0]); });
      c.addEventListener("keydown", e => { const m = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -W, ArrowDown: W }[e.key]; if (m) { e.preventDefault(); const t = Math.max(at, 0) + m; if (at < 0) at = 0; else if (t >= 0 && t < W * H && (Math.abs(m) > 1 || Math.floor(t / W) === Math.floor(at / W))) at = t; paint(); return; } const d = model.get("data"), o = at >= 0 ? bits(d.cells[at]) : []; if (+e.key >= 1 && +e.key <= o.length && o.length > 1 && d.state === "open") act("pick", at, o[+e.key - 1]); });
      const stop = listen(model, ["data"], draw); model.on("change:reach", show); return () => { stop(); clearInterval(timer); model.off("change:reach", show); };
    } };
    """
    )
    _css = BASE_CSS
    width = traitlets.Int(8).tag(sync=True)
    height = traitlets.Int(5).tag(sync=True)
    wide = traitlets.Int(700).tag(sync=True)
    tiles = traitlets.List().tag(sync=True)
    names = traitlets.List().tag(sync=True)
    switchable = traitlets.Bool(True).tag(sync=True)
    reach = traitlets.Unicode("full").tag(sync=True)
    act = traitlets.List().tag(sync=True)
    data = traitlets.Dict().tag(sync=True)

    def __init__(self, tiles, width, height, pins=(), hello="", **options):
        self.rules, self.pins, self.hello = wfc.rules_from_edges(tiles), list(pins), hello
        super().__init__(
            width=width, height=height, tiles=looks(tiles), names=[t[0] for t in tiles], **options
        )
        self.restart()

    def restart(self, _change=None):
        self.world = wfc.Map(self.width, self.height, self.rules, seed=4)
        for cell, tile in self.pins:
            self.world.keep(cell, 1 << tile)
        self.past, self.chosen = [], 0
        self.tell([], 0, self.world.cells)

    @traitlets.observe("reach")
    def switch(self, _change):
        if hasattr(self, "world"):
            self.restart()

    @traitlets.observe("act")
    def do(self, change):
        what, cell, tile, _ = change["new"]
        if what == "reset":
            return self.restart()
        if what == "undo":
            if self.past:
                self.world.cells = self.past.pop()
                self.chosen -= 1
                self.tell([], 0, self.world.cells)
            return None
        if what == "auto":
            open_cells = [i for i, c in enumerate(self.world.cells) if c.bit_count() > 1]
            if not open_cells or 0 in self.world.cells:
                return None
            cell = min(
                open_cells, key=lambda i: (self.world.entropy(i), self.world.random.random())
            )
            tile = self.world.pick(cell)
        before = list(self.world.cells)
        self.past.append(before)
        self.chosen += 1
        if self.reach == "full":
            self.world.keep(cell, 1 << tile)
        else:
            self.world.changed = []
            self.world.limit(cell, 1 << tile)
            for side, j in self.world.near[cell]:
                self.world.limit(j, self.rules.allowed(1 << tile, side))
        return self.tell(list(dict.fromkeys(self.world.changed)), cell, before)

    def tell(self, wave, start, before):
        cells = self.world.cells
        gone = sum(a.bit_count() - b.bit_count() for a, b in zip(before, cells, strict=True))
        state = (
            "stuck" if 0 in cells else "open" if any(c.bit_count() > 1 for c in cells) else "done"
        )
        name = (
            self.names[wfc.tiles_in(cells[start]).__next__()].rstrip("0123")
            if wave and cells[start]
            else ""
        )
        news = f"<b>One {name} tile chosen.</b> " if wave else ""
        if state == "stuck":
            why = (
                "The gap was already there, but nobody had noticed." if self.reach == "near" else ""
            )
            text = f"<b>Stuck.</b> The red cell has no option left. {why or 'Undo, and try something else.'}"
        elif state == "done":
            text = f"<b>Finished, and every border fits.</b> You chose {self.chosen} cells; the other {len(cells) - self.chosen - len(self.pins)} decided themselves."
        elif not wave:
            text = self.hello
        else:
            text = f"{news}{gone} options disappeared, in {len(wave)} cells."
        self.data = {
            "cells": list(cells),
            "before": before,
            "wave": wave,
            "from": start,
            "depth": len(self.past),
            "state": state,
            "say": text,
        }


@app.function(hide_code=True)
def film(size, order, seed):
    """One run, step by step: what changed after each choice."""
    width, height = size
    world = wfc.Map(width, height, LAND_RULES, seed, order)
    frames, chosen = (
        [{"c": [], "say": "<b>Nothing is decided yet.</b> Every cell could still be anything."}],
        0,
    )
    while True:
        i = world.next_cell()
        if i is None:
            total = width * height
            frames[-1]["say"] = (
                f"<b>Finished.</b> {chosen} cells were chosen, and {total - chosen} decided themselves."
            )
            return frames
        fine = world.keep(i, 1 << world.pick(i))
        chosen += 1
        changed = dict.fromkeys(world.changed)
        decided = sum(c.bit_count() == 1 for c in world.cells)
        frame = {"c": [v for j in changed for v in (j, world.cells[j])], "at": i}
        frame["say"] = (
            f"<b>Choice {chosen}</b> changed {len(changed)} cell{'s' * (len(changed) != 1)}. {decided} of {width * height} are decided."
        )
        if not fine:
            frame["say"] = (
                f"<b>Stuck at choice {chosen}.</b> The red cell has no option left. Try another map, or another order."
            )
            return [*frames, frame]
        frames.append(frame)


@app.function(hide_code=True)
def film_restarts(side, seed, tries=12):
    """Whole attempts, one picture each."""
    frames, work = [], 0
    for attempt in range(1, tries + 1):
        world = wfc.Map(side, side, LAND_RULES, seed * 1000 + attempt)
        fine = world.finish()
        done = sum(c.bit_count() == 1 for c in world.cells)
        work += done
        frame = {"c": [v for j, c in enumerate(world.cells) for v in (j, c)]}
        cost = f"Decided so far: {work:,} cells, for a map of {side * side:,}."
        frame["say"] = (
            f"<b>Try {attempt}: finished.</b> {cost}"
            if fine
            else f"<b>Try {attempt}: stuck</b> with {done:,} cells decided. All of them are thrown away. {cost}"
        )
        frames.append(frame)
        if fine:
            return frames
    frames[-1]["say"] = f"<b>Stuck {tries} times. I give up.</b> {cost}"
    return frames


@app.function(hide_code=True)
def film_blocks(side, seed, size=12):
    """The same loop as wfc.in_blocks, with a picture after every window."""
    grass, half, work, failed = 2, size // 2, 0, 0
    done = [grass] * (side * side)
    frames = [
        {
            "c": [v for j in range(side * side) for v in (j, 1 << grass)],
            "say": "<b>Start with a boring map that obeys every rule:</b> all grass.",
        }
    ]
    for top in range(0, max(1, side - half), half):
        for left in range(0, max(1, side - half), half):
            w, h = min(size, side - left), min(size, side - top)
            for attempt in range(20):
                block = wfc.Map(w, h, LAND_RULES, f"{seed} {left} {top} {attempt}")
                fine = wfc.fit(block, done, side, side, left, top) and block.finish()
                work += sum(c.bit_count() == 1 for c in block.cells)
                if fine:
                    break
                failed += 1
            changes = []
            if fine:
                for i, options in enumerate(block.cells):
                    j = (top + i // w) * side + left + i % w
                    done[j] = options.bit_length() - 1
                    changes += [j, options]
            frames.append(
                {
                    "c": changes,
                    "box": [left, top, w, h],
                    "say": f"<b>Window {len(frames)}.</b> {failed} windows got stuck so far, and each cost only its own cells. Decided so far: {work:,} cells, for a map of {side * side:,}.",
                }
            )
    frames[-1]["say"] = frames[-1]["say"].replace(f"Window {len(frames) - 1}.", "Finished.")
    return frames


@app.class_definition(hide_code=True)
class Watch(anywidget.AnyWidget):
    """Play a run: cell by cell, attempt by attempt or window by window."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const tiles = model.get("tiles"), grow = model.get("kind") === "grow", root = div("pg"), bar = div("bar"), bar2 = div("bar"), say = div("say"), stage = div(""); let at = 0, timer = 0, c, g, s, D, now;
      const [tabs, show] = grow ? choice(model, "plan", [["restart", "Start over"], ["blocks", "Window by window"]]) : choice(model, "order", [["entropy", "Lowest entropy"], ["line", "Line by line"], ["random", "Anywhere"]]);
      const stop = () => { clearInterval(timer); timer = 0; play.textContent = "▶ Play"; };
      const go = v => { at = Math.max(0, Math.min(D.frames.length - 1, v)); paint(); };
      const play = button("▶ Play", () => { if (timer) { stop(); return; } if (at >= D.frames.length - 1) at = 0; play.textContent = "❚❚ Pause"; timer = setInterval(() => { go(at + 1); if (at >= D.frames.length - 1) stop(); }, grow ? (model.get("plan") === "blocks" ? 160 : 700) : 70); });
      const back = button("‹ Back", () => { stop(); go(at - 1); }), step = button("Step ›", () => { stop(); go(at + 1); }), fresh = button("New map", () => save(model, { seed: model.get("seed") + 1 }));
      const [lab, inp, out] = slider("", 0, 1, 1, v => { stop(); go(v); }); inp.setAttribute("aria-label", "Position in the run");
      bar.append(...tabs, div("gap"), fresh); if (grow) { const [l, i, b] = slider("Map side", 12, 60, 12, v => { b.textContent = v; }); i.value = b.textContent = model.get("side"); i.addEventListener("change", () => save(model, { side: +i.value })); i.addEventListener("input", () => { clearTimeout(i.t); i.t = setTimeout(() => save(model, { side: +i.value }), 350); }); bar2.append(l); }
      bar2.append(play, back, step, lab); root.append(bar, bar2, say, stage); el.append(root);
      const paint = () => { const f = D.frames[at]; now = Array(D.width * D.height).fill(D.all); for (let k = 0; k <= at; k++) { const q = D.frames[k].c; for (let j = 0; j < q.length; j += 2) now[q[j]] = q[j + 1]; }
        now.forEach((m, i) => cell(g, i, D.width, s, m, tiles)); if (f.box) box(g, f.box[0] * s, f.box[1] * s, f.box[2] * s, f.box[3] * s, C.pick, 4);
        if (!grow && f.at !== undefined && at < D.frames.length - 1) { for (let j = 0; j < f.c.length; j += 2) box(g, f.c[j] % D.width * s, Math.floor(f.c[j] / D.width) * s, s, s, "#a44bb388", 2); box(g, f.at % D.width * s, Math.floor(f.at / D.width) * s, s, s, C.pick, 4); }
        now.forEach((m, i) => { if (!m) box(g, i % D.width * s - s, Math.floor(i / D.width) * s - s, 3 * s, 3 * s, C.bad, 3); });
        say.innerHTML = f.say; inp.max = D.frames.length - 1; inp.value = at; out.textContent = `${at + 1} / ${D.frames.length}`; back.disabled = at === 0; step.disabled = at === D.frames.length - 1; };
      const draw = () => { stop(); show(); D = model.get("data"); [c, g, s] = board(D.width, D.height, grow ? 600 : 720); stage.replaceChildren(c); at = Math.min(D.frames.length - 1, grow ? D.frames.length - 1 : Math.round(D.frames.length * .3)); paint(); };
      const off = listen(model, ["data"], draw); return () => { off(); stop(); };
    } };
    """
    )
    _css = BASE_CSS
    tiles = traitlets.List().tag(sync=True)
    kind = traitlets.Unicode("order").tag(sync=True)
    order = traitlets.Unicode("entropy").tag(sync=True)
    plan = traitlets.Unicode("restart").tag(sync=True)
    side = traitlets.Int(48).tag(sync=True)
    seed = traitlets.Int(1).tag(sync=True)
    data = traitlets.Dict().tag(sync=True)

    def __init__(self, **options):
        super().__init__(tiles=looks(LAND_TILES), **options)
        self.refresh()

    @traitlets.observe("order", "plan", "side", "seed")
    def refresh(self, _change=None):
        if not self.tiles:
            return
        if self.kind == "grow":
            frames = (film_blocks if self.plan == "blocks" else film_restarts)(self.side, self.seed)
            size = (self.side, self.side)
        else:
            size = (24, 14)
            frames = film(size, self.order, self.seed)
        self.data = {"width": size[0], "height": size[1], "all": LAND_RULES.all, "frames": frames}


@app.function(hide_code=True)
def from_sample(rows, n, turn, seed, width=28, height=18, tries=6):
    """Cut the sample into pieces and grow a new map. -1: undecided, -2: no option left."""
    rules, pieces = wfc.rules_from_sample(rows, n, turn)
    for attempt in range(1, tries + 1):
        world = wfc.Map(width, height, rules, seed * 1000 + attempt)
        if world.finish():
            break
    order = sorted(range(len(pieces)), key=lambda k: -rules.weights[k])
    colours = [
        -2 if not c else int(pieces[c.bit_length() - 1][0][0]) if c.bit_count() == 1 else -1
        for c in world.cells
    ]
    start = f"<b>{len(pieces)} different pieces</b> of {n} × {n} cells. "
    if -2 not in colours:
        text = "Every piece of the new map also occurs in your sketch" + (
            ", if you may turn it." if turn else "."
        )
        if attempt > 1:
            text += f" It took {attempt} tries."
    else:
        text = f"Stuck {tries} times: too few pieces to fill every gap. " + (
            "Paint more variety, or use smaller pieces."
            if turn
            else "Allow turned pieces, or use smaller ones."
        )
    return {
        "map": colours,
        "width": width,
        "height": height,
        "pieces": [["".join(map("".join, pieces[k])), rules.weights[k]] for k in order[:24]],
        "count": len(pieces),
        "say": start + text,
    }


@app.class_definition(hide_code=True)
class Sample(anywidget.AnyWidget):
    """Paint a small map; its pieces become the rules for a larger one."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const K = ["sea", "sand", "grass", "forest", "rock"], root = div("pg"), bar = div("bar"), bar2 = div("bar"), say = div("say"), cols = div("cols"), L = div(""), R = div(""), P = div("");
      let brush = 0, rows = model.get("rows").map(r => [...r]), H = rows.length, W = rows[0].length, on = false; const [c, g, s] = board(W, H, 252); c.style.touchAction = "none"; c.style.cursor = "crosshair"; c.setAttribute("aria-label", "Your sketch. Paint on it.");
      const brushes = K.map((k, i) => { const b = button("", () => { brush = i; mark(); }), w = document.createElement("span"); w.className = "swatch"; w.style.background = rgb(LAND[k]); b.append(w, k); return b; }), mark = () => brushes.forEach((b, i) => b.setAttribute("aria-pressed", i === brush));
      const pre = Object.entries(model.get("presets")).map(([k, v]) => button(k, () => save(model, { rows: v })));
      const [ns, showN] = choice(model, "n", [[2, "2 × 2"], [3, "3 × 3"]]), [ts, showT] = choice(model, "turn", [[true, "Turned pieces, too"], [false, "Only as painted"]]), fresh = button("New map", () => save(model, { seed: model.get("seed") + 1 }));
      const text = (t, a) => { const x = document.createElement("span"); x.textContent = t; return [x, ...a]; }; bar.append(...text("Sketch:", pre), div("gap"), ...text("Paint:", brushes)); bar2.append(...text("Pieces:", ns), div("gap"), ...ts, div("gap"), fresh);
      L.append(heading("Your sketch"), c); L.append(P); P.style.cssText = "margin-top:12px;width:252px"; cols.append(L, R); root.append(bar, bar2, say, cols); el.append(root); mark();
      const sketch = () => rows.forEach((r, y) => r.forEach((k, x) => { tile(g, x * s, y * s, s, [K[k], ""]); }));
      const dab = e => { const i = cellAt(c, e, W, H); if (i < 0) return; rows[Math.floor(i / W)][i % W] = String(brush); sketch(); };
      c.addEventListener("pointerdown", e => { on = true; c.setPointerCapture(e.pointerId); dab(e); }); c.addEventListener("pointermove", e => { if (on) dab(e); }); ["pointerup", "pointercancel"].forEach(n => c.addEventListener(n, () => { if (on) { on = false; save(model, { rows: rows.map(r => r.join("")) }); } }));
      const draw = () => { showN(); showT(); rows = model.get("rows").map(r => [...r]); sketch(); const D = model.get("data"), n = model.get("n"); say.innerHTML = D.say;
        const [m, q, z] = board(D.width, D.height, 460); D.map.forEach((k, i) => { const x = i % D.width * z, y = Math.floor(i / D.width) * z; if (k >= 0) tile(q, x, y, z, [K[k], ""]); else { q.fillStyle = k === -2 ? C.bad : "#8a8f9833"; q.fillRect(x, y, z, z); } }); R.replaceChildren(heading("A new map from its pieces"), m);
        const few = D.pieces, a = n === 2 ? 11 : 8, f = div(""); f.style.cssText = "display:flex;flex-wrap:wrap;gap:6px"; few.forEach(([p, k]) => { const [e, h] = board(n, n, a * n); [...p].forEach((v, i) => { h.fillStyle = rgb(LAND[K[v]]); h.fillRect(i % n * a, Math.floor(i / n) * a, a, a); }); e.style.borderRadius = "3px"; e.title = `${k} times`; f.append(e); }); P.replaceChildren(heading(D.count > few.length ? `The ${few.length} most common pieces` : "All its pieces"), f); };
      return listen(model, ["data"], draw);
    } };
    """
    )
    _css = BASE_CSS
    rows = traitlets.List().tag(sync=True)
    presets = traitlets.Dict().tag(sync=True)
    n = traitlets.Int(3).tag(sync=True)
    turn = traitlets.Bool(True).tag(sync=True)
    seed = traitlets.Int(1).tag(sync=True)
    data = traitlets.Dict().tag(sync=True)

    def __init__(self, presets, **options):
        super().__init__(presets=presets, rows=next(iter(presets.values())), **options)
        self.refresh()

    @traitlets.observe("rows", "n", "turn", "seed")
    def refresh(self, _change=None):
        if self.presets:
            self.data = from_sample(self.rows, self.n, self.turn, self.seed)


@app.function(hide_code=True)
def cracks(tiles, width):
    """Borders that break a rule: [cell, side], where side 1 is the right edge and 2 the lower one."""
    fits, found = LAND_RULES.partners, []
    for i, t in enumerate(tiles):
        if (i + 1) % width and not fits[1][t] >> tiles[i + 1] & 1:
            found.append([i, 1])
        if i + width < len(tiles) and not fits[2][t] >> tiles[i + width] & 1:
            found.append([i, 2])
    return found


@app.function(hide_code=True)
def wish_from_noise(width, height, seed, size=12):
    """Heights between 0 (sea) and 4 (rock)."""
    return [max(0.0, min(4.0, 2 + 4.2 * v)) for v in wfc.noise(width, height, seed, size)]


@app.function(hide_code=True)
def by_noise(width, height, seed, wish):
    """Round the heights to land. Where a second noise is near 0, draw a river on the grass."""
    second = wfc.noise(width, height, seed + 999, 12)
    land = [round(v) for v in wish]
    wet = [abs(v) < 0.05 and k == 2 for v, k in zip(second, land, strict=True)]
    tiles = []
    for i in range(width * height):
        x, y = i % width, i // width
        around = [(x + dx, y + dy) for dx, dy in wfc.STEPS]
        flows = [not (0 <= u < width and 0 <= v < height) or wet[v * width + u] for u, v in around]
        pieces = range(
            5, 15
        )  # straight, bend and join: take the one that suits the neighbours best
        tiles.append(
            min(
                pieces,
                key=lambda t: sum((LAND_TILES[t][2][k] == "river") != flows[k] for k in range(4)),
            )
            if wet[i]
            else land[i]
        )
    return tiles


@app.function(hide_code=True)
def by_line(width, height, seed):
    """Fill in reading order. Look at the left and upper neighbour, and never further."""
    rng, tiles = random.Random(seed), []
    for i in range(width * height):
        options = LAND_RULES.all
        if i % width:
            options &= LAND_RULES.partners[1][tiles[-1]]
        if i >= width:
            options &= LAND_RULES.partners[2][tiles[i - width]]
        options = list(wfc.tiles_in(options or LAND_RULES.all))
        tiles.append(rng.choices(options, [LAND_RULES.weights[t] for t in options])[0])
    return tiles


@app.function(hide_code=True)
def by_repair(width, height, seed, rounds=30):
    """Start with random tiles. Redraw one after the other, and punish broken borders more and more."""
    rng, count = random.Random(seed), len(LAND_TILES)
    tiles = rng.choices(range(count), LAND_RULES.weights, k=width * height)
    near = wfc.Map(width, height, LAND_RULES).near
    for turn in range(rounds):
        cost = [math.exp(-(1 + 4 * turn / rounds) * broken) for broken in range(5)]
        for i in range(width * height):
            fits = [LAND_RULES.partners[(side + 2) % 4][tiles[j]] for side, j in near[i]]
            chance = [
                w * cost[sum(not f >> t & 1 for f in fits)]
                for t, w in enumerate(LAND_RULES.weights)
            ]
            tiles[i] = rng.choices(range(count), chance)[0]
    return tiles


@app.function(hide_code=True)
def by_wfc(width, height, seed, wish=None, strength=2.0, rivers=1.0, sea_edge=False, tries=12):
    """Collapse with restarts. A wish makes each tile rarer the further it is from the wanted height."""
    rules = LAND_RULES
    if wish is not None:
        scaled = wfc.Rules(
            [w * rivers if k >= 5 else w for k, w in enumerate(rules.weights)], rules.partners
        )
        weights = wfc.guided(scaled, LEVELS, wish, strength)
    for attempt in range(1, tries + 1):
        world = wfc.Map(
            width,
            height,
            rules,
            seed * 1000 + attempt,
            weights=weights if wish is not None else None,
        )
        edge = [
            i
            for i in range(width * height)
            if i % width in (0, width - 1) or i // width in (0, height - 1)
        ]
        if (not sea_edge or all(world.keep(i, 1) for i in edge)) and world.finish():
            return [c.bit_length() - 1 for c in world.cells], attempt
    return None, tries


@app.class_definition(hide_code=True)
class Rivals(anywidget.AnyWidget):
    """The same wish, the same tiles, five ways to make the map."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const tiles = model.get("tiles"), root = div("pg"), bar = div("bar"), bar2 = div("bar"), say = div("say"), cols = div("cols"), L = div(""), R = div(""), K = ["sea", "sand", "grass", "forest", "rock"];
      const [ms, show] = choice(model, "method", [["noise", "Noise"], ["line", "Line by line, no ripple"], ["repair", "Random, then repair"], ["wfc", "WFC"], ["both", "Noise + WFC"]]);
      const [l, i, b] = slider("Size of the hills", 5, 20, 1, v => { b.textContent = v; clearTimeout(i.t); i.t = setTimeout(() => save(model, { hills: v }), 200); }); i.value = b.textContent = model.get("hills");
      bar.append(...ms); bar2.append(l, div("gap"), button("New land", () => save(model, { seed: model.get("seed") + 1 }))); cols.append(L, R); root.append(bar, bar2, say, cols); el.append(root);
      const draw = () => { show(); const D = model.get("data"), w = D.width; say.innerHTML = D.say; const [a, ga, sa] = board(w, D.height, 196); D.wish.forEach((v, j) => { const k = Math.min(3, Math.floor(v)), f = v - k, x = LAND[K[k]], y = LAND[K[k + 1]]; ga.fillStyle = rgb(x.map((q, n) => q + f * (y[n] - q))); ga.fillRect(j % w * sa, Math.floor(j / w) * sa, sa + .3, sa + .3); }); L.replaceChildren(heading("The wish: heights from noise"), a);
        const [c, g, s] = board(w, D.height, 504); D.tiles.forEach((t, j) => tile(g, j % w * s, Math.floor(j / w) * s, s, tiles[t])); D.cracks.forEach(([j, side]) => crack(g, j, side, w, s)); R.replaceChildren(heading("The map: red = a broken border"), c); };
      return listen(model, ["data"], draw);
    } };
    """
    )
    _css = BASE_CSS
    tiles = traitlets.List().tag(sync=True)
    method = traitlets.Unicode("noise").tag(sync=True)
    hills = traitlets.Int(12).tag(sync=True)
    seed = traitlets.Int(3).tag(sync=True)
    data = traitlets.Dict().tag(sync=True)

    def __init__(self, **options):
        super().__init__(tiles=looks(LAND_TILES), **options)
        self.refresh()

    @traitlets.observe("method", "hills", "seed")
    def refresh(self, _change=None):
        if not self.tiles:
            return
        w, h = 28, 18
        wish = wish_from_noise(w, h, self.seed, self.hills)
        tiles = {
            "noise": lambda: by_noise(w, h, self.seed, wish),
            "line": lambda: by_line(w, h, self.seed),
            "repair": lambda: by_repair(w, h, self.seed),
            "wfc": lambda: by_wfc(w, h, self.seed, tries=60)[0],
            "both": lambda: by_wfc(w, h, self.seed, wish, tries=60)[0],
        }[self.method]()
        broken = cracks(tiles, w)
        off = sum(abs(LEVELS[t] - v) for t, v in zip(tiles, wish, strict=True)) / len(tiles)
        text = {
            "noise": "The hills are where the wish has them. But noise knows no tiles: rivers end in the grass, and steep slopes skip a kind of land.",
            "line": "It only looks back, so it paints itself into corners. The wish plays no part.",
            "repair": "Most borders get repaired, but a few may resist. The wish plays no part.",
            "wfc": "Every border fits, and rivers join up. The wish plays no part, though: you can't say where the hills go.",
            "both": "The wish only changes how likely each tile is. The ripple still checks every border.",
        }[self.method]
        self.data = {
            "width": w,
            "height": h,
            "wish": [round(v, 2) for v in wish],
            "tiles": tiles,
            "cracks": broken,
            "say": f"<b>{len(broken) or 'No'} broken border{'s' * (len(broken) != 1)}, {off:.1f} levels away from the wish on average.</b> {text}",
        }


@app.function(hide_code=True)
def pools(member, near):
    """Connected groups of cells for which member(cell) is true."""
    left, groups = {i for i in range(len(near)) if member(i)}, []
    while left:
        group, todo = set(), [left.pop()]
        while todo:
            i = todo.pop()
            group.add(i)
            for _, j in near[i]:
                if j in left:
                    left.discard(j)
                    todo.append(j)
        groups.append(group)
    return groups


@app.function(hide_code=True)
def flows(tiles, width, height):
    """The cells of each river, following only sides where water meets water."""
    near = wfc.Map(width, height, LAND_RULES).near
    linked = [
        [(s, j) for s, j in near[i] if t >= 5 and LAND_TILES[t][2][s] == "river" and tiles[j] >= 5]
        for i, t in enumerate(tiles)
    ]
    return pools(lambda i: tiles[i] >= 5, linked)


@app.function(hide_code=True)
def goals_met(tiles, width, height):
    """Which of the three goals does this map reach?"""
    near = wfc.Map(width, height, LAND_RULES).near
    names = [LAND_TILES[t][0].rstrip("0123") for t in tiles]
    edge = {
        i
        for i in range(width * height)
        if i % width in (0, width - 1) or i // width in (0, height - 1)
    }
    river = any(
        {"spring", "mouth"} <= {names[i] for i in group} for group in flows(tiles, width, height)
    )
    islands = [g for g in pools(lambda i: names[i] != "sea", near) if not g & edge]
    lakes = [g for g in pools(lambda i: names[i] == "sea", near) if len(g) >= 6 and not g & edge]
    return [river, sum(any(LEVELS[tiles[i]] == 4 for i in g) for g in islands) >= 2, bool(lakes)]


@app.class_definition(hide_code=True)
class Atlas(anywidget.AnyWidget):
    """Sketch heights with a brush; collapse fills in tiles that fit."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const tiles = model.get("tiles"), W = 28, H = 18, K = ["sea", "sand", "grass", "forest", "rock"], root = div("pg"), bar = div("bar"), bar2 = div("bar"), say = div("say"), cols = div("cols"), L = div(""), R = div(""), G = div("goals"); let brush = 4, on = false, wish = [...model.get("wish")];
      const [c, g, s] = board(W, H, 252); c.style.touchAction = "none"; c.style.cursor = "crosshair"; c.setAttribute("aria-label", "Your wish. Paint heights on it."); const hue = v => { const k = Math.min(3, Math.floor(v)), f = v - k; return LAND[K[k]].map((q, n) => q + f * (LAND[K[k + 1]][n] - q)); };
      const brushes = K.map((k, i) => { const b = button("", () => { brush = i; mark(); }), w = document.createElement("span"); w.className = "swatch"; w.style.background = rgb(LAND[k]); b.append(w, k); return b; }), mark = () => brushes.forEach((b, i) => b.setAttribute("aria-pressed", i === brush));
      const knob = (key, label, max, step, text) => { const [l, i, b] = slider(label, 0, max, step, v => { b.textContent = text(v); clearTimeout(i.t); i.t = setTimeout(() => save(model, { [key]: v }), 250); }); i.value = model.get(key); b.textContent = text(model.get(key)); return [l, () => { i.value = model.get(key); b.textContent = text(model.get(key)); }]; };
      const [k1, s1] = knob("strength", "How strictly", 6, .5, v => v.toFixed(1)), [k2, s2] = knob("rivers", "Rivers", 4, .5, v => "× " + v.toFixed(1)), edge = button("Sea all around", () => save(model, { sea_edge: !model.get("sea_edge") }));
      const p = document.createElement("span"); p.textContent = "Paint:"; bar.append(p, ...brushes, div("gap"), button("All sea", () => save(model, { wish: Array(W * H).fill(0) })), button("Start again", () => save(model, { wish: model.get("first"), strength: 2, rivers: 1, sea_edge: true }))); bar2.append(k1, k2, edge, button("New map", () => save(model, { seed: model.get("seed") + 1 })));
      L.append(heading("Your wish: paint here"), c); cols.append(L, R); root.append(bar, bar2, say, cols, G); el.append(root); mark();
      const sketch = () => wish.forEach((v, i) => { g.fillStyle = rgb(hue(v)); g.fillRect(i % W * s, Math.floor(i / W) * s, s + .3, s + .3); });
      const dab = e => { const i = cellAt(c, e, W, H); if (i < 0) return; const x = i % W, y = Math.floor(i / W); for (let v = -2; v <= 2; v++) for (let u = -2; u <= 2; u++) { const a = x + u, b = y + v, far = Math.hypot(u, v); if (a < 0 || b < 0 || a >= W || b >= H || far > 2.3) continue; const j = b * W + a, f = far < 1.5 ? 1 : .5; wish[j] = +(wish[j] + f * (brush - wish[j])).toFixed(2); } sketch(); };
      c.addEventListener("pointerdown", e => { on = true; c.setPointerCapture(e.pointerId); dab(e); }); c.addEventListener("pointermove", e => { if (on) dab(e); }); ["pointerup", "pointercancel"].forEach(n => c.addEventListener(n, () => { if (on) { on = false; save(model, { wish: [...wish] }); } }));
      const draw = () => { s1(); s2(); edge.setAttribute("aria-pressed", model.get("sea_edge")); wish = [...model.get("wish")]; sketch(); const D = model.get("data"); say.innerHTML = D.say; const [m, q, z] = board(W, H, 448); if (D.tiles) D.tiles.forEach((t, i) => tile(q, i % W * z, Math.floor(i / W) * z, z, tiles[t])); else { q.fillStyle = "#e0442e22"; q.fillRect(0, 0, W * z, H * z); } R.replaceChildren(heading("The map"), m);
        G.replaceChildren(...model.get("goals").map((t, i) => { const d = div("goal" + (D.goals[i] ? " ok" : "")); d.textContent = (D.goals[i] ? "✓ " : "○ ") + t; return d; })); };
      return listen(model, ["data"], draw);
    } };
    """
    )
    _css = BASE_CSS
    tiles = traitlets.List().tag(sync=True)
    goals = traitlets.List(
        [
            "A river that runs from a spring all the way to a mouth.",
            "Two separate islands, each with rock on it.",
            "A lake: at least 6 cells of sea that the outer sea can't reach.",
        ]
    ).tag(sync=True)
    first = traitlets.List().tag(sync=True)
    wish = traitlets.List().tag(sync=True)
    strength = traitlets.Float(2.0).tag(sync=True)
    rivers = traitlets.Float(1.0).tag(sync=True)
    sea_edge = traitlets.Bool(True).tag(sync=True)
    seed = traitlets.Int(1).tag(sync=True)
    data = traitlets.Dict().tag(sync=True)

    def __init__(self, wish):
        super().__init__(tiles=looks(LAND_TILES), wish=wish, first=wish)
        self.refresh()

    @traitlets.observe("wish", "strength", "rivers", "sea_edge", "seed")
    def refresh(self, _change=None):
        if not self.first:
            return
        tiles, tries = by_wfc(
            28, 18, self.seed, self.wish, self.strength, max(self.rivers, 1e-6), self.sea_edge
        )
        if tiles is None:
            text = f"<b>Stuck {tries} times.</b> The wish fights the rules. Be less strict, or paint gentler slopes."
            self.data = {"tiles": None, "goals": [False] * 3, "say": text}
            return
        off = sum(abs(LEVELS[t] - v) for t, v in zip(tiles, self.wish, strict=True)) / len(tiles)
        text = f"<b>Finished{f' at try {tries}' if tries > 1 else ''}, {off:.1f} levels away from your wish on average.</b> Every border fits, as always."
        self.data = {"tiles": tiles, "goals": goals_met(tiles, 28, 18), "say": text}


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
        answers = []
        for args in calls:
            steps = 0  # the limit holds for each call, not for all of them together
            answers.append(scope[name](*args))
        return answers
    finally:
        sys.settrace(previous)


@app.function(hide_code=True)
def part(*names):
    """The source of some functions and methods of tinywfc.py."""
    tree, lines, found = ast.parse(TINYWFC), TINYWFC.split("\n"), []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            found.append((node.lineno, dedent("\n".join(lines[node.lineno - 1 : node.end_lineno]))))
    return "\n\n".join(text for _, text in sorted(found))


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Wave function collapse: terrain that always fits together

    Games need endless maps in which every river goes somewhere and every cliff has an edge. **Wave function collapse** (WFC) builds them like a Sudoku: every place starts with all options, and each choice rules out others.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Rules and<br/>a ripple"] -->|"but someone must<br/>choose first"| B["2. Where to<br/>choose next"]
        B -->|"a choice can<br/>be wrong"| C["3. Dead ends and<br/>how to repair them"]
        C -->|"and who writes<br/>the rules?"| D["4. Rules from<br/>a sketch"]
        D -->|"is it worth<br/>the trouble?"| E["5. WFC against<br/>other methods"]
    """)
    return


@app.cell(hide_code=True)
def _():
    share = mo.ui.slider(50, 100, 5, value=70, label="chance of grass (%)", show_value=True)
    grain = mo.ui.slider(3, 16, 1, value=8, label="size of the hills", show_value=True)
    layers = mo.ui.slider(1, 4, 1, value=1, label="layers", show_value=True)
    return grain, layers, share


@app.cell(hide_code=True)
def _(grain, layers, share):
    _p = share.value / 100
    _parts = [v for v in (_p, 1 - _p) if v > 0]
    _bits = abs(sum(v * math.log2(v) for v in _parts))
    _bar = f'<div style="display:flex;width:300px;height:22px;border-radius:5px;overflow:hidden"><div style="width:{100 * _p}%;background:rgb(150,200,110)"></div><div style="flex:1;background:rgb(74,144,200)"></div></div>'
    _heights = wfc.noise(48, 14, 5, grain.value, layers.value)
    _grey = "".join(
        f'<div style="background:hsl(0 0% {max(0, min(100, 50 + 75 * v)):.0f}%)"></div>'
        for v in _heights
    )
    mo.accordion(
        {
            "Optional refresher: entropy": mo.vstack(
                [
                    mo.md(
                        r"**Entropy** measures how open a choice still is. With chances $p_1, p_2, \dots$ it is $H = -\sum_i p_i \log_2 p_i$: two equal options give 1, and a certain outcome gives 0."
                    ),
                    share,
                    mo.Html(_bar),
                    mo.md(f"Grass or sea: $H = {_bits:.2f}$"),
                ]
            ),
            "Optional refresher: noise": mo.vstack(
                [
                    mo.md(
                        "**Perlin noise** gives every place a random height, but neighbours get similar ones, so hills appear. Finer, fainter layers add detail."
                    ),
                    mo.hstack([grain, layers], justify="start"),
                    mo.Html(
                        f'<div style="display:grid;grid-template-columns:repeat(48,1fr);aspect-ratio:48/14;max-width:480px;border-radius:6px;overflow:hidden">{_grey}</div>'
                    ),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. Rules and a ripple

    An island has five kinds of land: sea, sand, grass, forest, rock. The only rule: **neighbours may be at most one kind apart**, so sand separates sea from grass.

    Every cell shows its remaining options. **Click one to choose it, and watch the ripple.** Then finish the map.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        Pick(
            wfc.PLAIN,
            8,
            5,
            hello="<b>Everything is still possible everywhere.</b> Put sea in one corner, then look how far away rock may be.",
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    With the full ripple you can't lose on this small rule set. **Switch to “Only direct neighbours”**, put sea and rock two cells apart, and the gap in between can't be filled.

    That is the whole algorithm: *choose, ripple, repeat*. The name is borrowed from quantum physics, but there is no physics in it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: the ripple never deletes anything useful.** Take any finished map $M$ that obeys the rules and is still possible: in every cell, its tile is among the options."
            ),
            proof(
                [
                    (
                        r"M(i) \in \text{options}(i) \;\text{ for every cell } i",
                        "This is our start.",
                    ),
                    (
                        r"M(j) \;\text{ fits next to }\; M(i)",
                        "Cells i and j are neighbours, and M obeys the rules.",
                    ),
                    (
                        r"M(j) \;\text{ fits next to one of }\; \text{options}(i)",
                        "Namely next to M(i), which is one of them.",
                    ),
                    (
                        r"\text{so the ripple keeps } M(j)",
                        "It only deletes options of j that fit next to none of the options of i.",
                    ),
                    (
                        r"\text{so } M \text{ survives every step}",
                        "The first line is true again, and we can repeat the argument.",
                    ),
                    (
                        r"\text{a cell has no options} \;\Rightarrow\; \text{no such } M",
                        "So a red cell is a proof: with these choices, no map exists.",
                    ),
                ]
            ),
            mo.md(
                "The ripple also always ends: every step deletes an option, and there are only (cells × tiles) of them."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Your turn: write the ripple

    `ripple` returns the options of a cell that survive, given the options of **one** neighbour. This version deletes too much. **Repair it.**
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
            def ripple(options, neighbour, fits):
                # options, neighbour: sets such as {"sea", "sand"}
                # fits: a set of pairs, such as ("sea", "sand")
                return {a for a in options if all((a, b) in fits for b in neighbour)}
        """).strip(),
        language="python",
        debounce=True,
    )
    mo.vstack([editor])
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _kinds = ["sea", "sand", "grass", "forest", "rock"]
    _fits = {(a, b) for i, a in enumerate(_kinds) for j, b in enumerate(_kinds) if abs(i - j) < 2}
    _sets = [{k for i, k in enumerate(_kinds) if n >> i & 1} for n in range(32)]
    _calls = [(set(a), set(b), set(_fits)) for a in _sets for b in _sets]
    _show = lambda s: "{" + ", ".join(k for k in _kinds if k in s) + "}" if s else "nothing"
    try:
        _answers = run_reader_code(editor.value, "ripple", _calls)
        _wrong = None
        for (_a, _b, _f), _got in zip(
            [(a, b, _fits) for a in _sets for b in _sets], _answers, strict=True
        ):
            _want = {k for k in _a if any((k, m) in _f for m in _b)}
            if set(_got if _got is not None else ()) != _want:
                _wrong = (_a, _b, set(_got if _got is not None else ()), _want)
                if len(_b) > 1 and len(_a) > 1:
                    break
        if _wrong is None:
            _text, _kind = (
                "**All 1,024 cases are right.** One suitable partner is enough to survive; with none, the option goes.",
                "success",
            )
        else:
            _a, _b, _got, _want = _wrong
            _lost = _want - _got
            _text = f"**{'Too strict' if _lost else 'Too generous'}.** Options {_show(_a)} next to {_show(_b)}: you keep {_show(_got)}, but it should be {_show(_want)}."
            _kind = "warn"
    except Exception as _error:  # noqa: BLE001, the reader's code can fail in any way
        _text, _kind = f"`{type(_error).__name__}: {_error}`", "danger"
    mo.callout(mo.md(_text), kind=_kind)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md("""
    An option may stay if **any** option of the neighbour fits, not all of them:

    ```python
    def ripple(options, neighbour, fits):
        return {a for a in options if any((a, b) in fits for b in neighbour)}
    ```
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. Where to choose next

    You chose the cells yourself. WFC picks the cell with the **lowest entropy**: the one whose choice is least open. That is usually right next to what is already decided.

    Now there are rivers as well: they start at a spring in the rock, may bend and join, and end at a mouth by the sea. **Press Play, then compare the three orders.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Watch(kind="order", seed=4))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Almost every cell still needs a choice, but the ripple leaves only choices that fit.** At this size, lowest entropy finishes 98% of maps and line by line 99%. Choosing anywhere finishes only 56%: scattered patches grow towards each other and don't match.

    So lowest entropy isn't needed to finish; what helps is to keep growing from what is already there. Section 3 compares the two on larger maps.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. Dead ends

    The ripple only compares neighbours, two at a time. So a map can look fine everywhere, and still be impossible.

    Here only plain land, straight rivers and bends are allowed. **Try to fill the four cells in the middle.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        Pick(
            [*wfc.PLAIN, *(t for t in wfc.RIVERS if t[0].startswith(("straight", "bend")))],
            4,
            4,
            pins=[(i, 5 if i == 1 else 2) for i in range(16) if i not in (5, 6, 9, 10)],
            wide=400,
            switchable=False,
            hello="<b>No red anywhere: every option has a partner next door.</b> And yet none of the 128 combinations works.",
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: this river can't end.** Say the middle holds $k$ river tiles. Each has exactly two ends."
            ),
            proof(
                [
                    (r"\text{ends} = 2k", "Straight pieces and bends both have two."),
                    (
                        r"\text{ends} = 2 \cdot \text{inner joints} + \text{ways out}",
                        "Two ends meet in every joint inside; a way out of the middle uses only one.",
                    ),
                    (
                        r"\text{ways out} = 2\,(k - \text{inner joints})",
                        "Put the two lines together.",
                    ),
                    (
                        r"\text{ways out is even}",
                        "But one river comes in from above, and 1 is odd.",
                    ),
                ],
                height=170,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    WFC doesn't see this until it is too late, and it can't take back a choice. The original program **starts over**. That is fine for small maps. **Now make the map larger.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Watch(kind="grow", seed=2))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Window by window** is the older idea, by Paul Merrell. It starts from a map that already obeys the rules, and redoes one window at a time with its surroundings fixed. If a window gets stuck, its old tiles still fit, so nothing else is lost.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: starting over explodes, windows don't.** We assume that every cell goes wrong with the same small chance, independently, so a map of $A$ cells succeeds with chance $q^A$."
            ),
            proof(
                [
                    (r"P(\text{no dead end}) = q^A, \quad q < 1", "All A cells must go well."),
                    (
                        r"\text{tries on average} = \frac{1}{q^A}",
                        "Like waiting for a six: with chance 1/6, it takes 6 throws on average.",
                    ),
                    (
                        r"\text{work} \le A \cdot \left(\tfrac{1}{q}\right)^{A}",
                        "Every try decides at most A cells. This grows exponentially with the area.",
                    ),
                    (
                        r"\text{one window} \le B \cdot \left(\tfrac{1}{q}\right)^{B}",
                        "The same for a window of B cells. B stays fixed when the map grows.",
                    ),
                    (
                        r"\text{all windows} \le \frac{4A}{B} \cdot B \cdot \left(\tfrac{1}{q}\right)^{B}",
                        "Half-overlapping windows visit each cell up to 4 times: about 4A/B windows.",
                    ),
                    (
                        r"\text{work} \le 4A \cdot \left(\tfrac{1}{q}\right)^{B}",
                        "Twice the area, twice the work.",
                    ),
                ],
                height=200,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    _rows = [
        {"side": side, "time": time, "method": name}
        for name, points in COST.items()
        for side, time in points
    ]
    _chart = (
        alt.Chart(alt.Data(values=_rows))
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("side:Q", title="side of the map, in cells", scale=alt.Scale(domain=[10, 100])),
            y=alt.Y("time:Q", title="time per finished map (ms)", scale=alt.Scale(type="log")),
            color=alt.Color(
                "method:N",
                title=None,
                scale=alt.Scale(domain=list(COST), range=["#e0442e", "#c79200", "#a44bb3"]),
                legend=alt.Legend(orient="top", direction="vertical", labelLimit=300),
            ),
            tooltip=[
                alt.Tooltip("method:N"),
                alt.Tooltip("side:Q"),
                alt.Tooltip("time:Q", title="ms"),
            ],
        )
        .properties(width="container", height=260)
    )
    mo.vstack(
        [
            mo.md(
                "**Measured, not proved:** time for one finished map, averaged over 1,000 attempts per size (100 for windows). The time axis goes 1, 10, 100. Run on one Apple M2 Max."
            ),
            _chart,
            mo.md("""
    Lowest entropy finishes 48% of its maps at 48 × 48, but only 3% at 96 × 96. **Windows aren't free:** they redo cells up to four times, so here they only pay off from about 80 × 80.

    And lowest entropy isn't the safest order. With these tiles, going line by line gets stuck less often; Merrell found the same for several of WFC's own examples.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. Rules from a sketch

    So far I wrote the rules by hand. WFC's best-known trick is to **read them from an example**: cut a sketch into small overlapping pieces, and allow two pieces side by side if their overlap agrees.

    **Paint on the sketch**, then compare 2 × 2 with 3 × 3 pieces.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Sample(SKETCHES, seed=1))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Larger pieces remember more.** With 2 × 2 the coast crumbles; with 3 × 3, whole islands and unbroken rivers appear, though nobody told WFC what an island is. The price: more pieces, more dead ends, and maps closer to the sketch.

    Common pieces are chosen more often, so a sketch with much sea gives maps with much sea.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. WFC against other methods

    All five methods get the same tiles, and the same wish for where the hills should be. **Switch between them and look for red borders**, then shrink the hills.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Rivals(seed=3))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    I ran each method 200 times on one Apple M2 Max (hills of size 12, maps of 28 × 18 cells with 962 borders):

    | Method | Broken borders | … at rivers | Levels off the wish | Time |
    | :--- | ---: | ---: | ---: | ---: |
    | Noise | 26.2 | 26.0 | **0.2** | **2 ms** |
    | Line by line, no ripple | 9.2 | 5.9 | 1.3 | **1 ms** |
    | Random, then repair | 1.2 | 0.2 | 1.1 | 148 ms |
    | WFC | **0** | **0** | 1.4 | 7 ms |
    | Noise + WFC | **0** | **0** | 0.4 | 17 ms |

    Noise alone almost never breaks gentle plain land; it fails where tiles must *connect*. **Whenever WFC finishes, zero is guaranteed**, and noise as a wish gives it the big picture.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So WFC isn't simply better. **It wins when pieces must fit together**, and noise wins at almost everything else:

    | You need | Best choice | Because |
    | :--- | :--- | :--- |
    | rivers, roads, cliffs, buildings from tiles | WFC | no border is ever broken |
    | the style of an example, without writing code | WFC | it reads the rules from a sketch |
    | some parts made by hand | WFC | fixed tiles are just earlier choices |
    | smooth hills | noise | heights need no tiles |
    | an endless world | noise | any place can be computed alone; WFC needs its neighbours |
    | control over the big picture | noise, a drawing, or both | WFC only knows its neighbourhood |

    Games can also repair noise maps with extra steps, such as tracing each river downhill. That works well, but every new kind of tile needs new code; WFC only needs new rules.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Putting it together: your own atlas

    Noise + WFC works with any wish, so here you draw it yourself. The wish makes unsuitable tiles rare, the sea around the map is fixed first, and the ripple does the rest. **Paint, and reach the three goals.**
    """)
    return


@app.cell(hide_code=True)
def _():
    _middle = [
        max(0.0, min(4.0, 5.2 - 0.62 * math.hypot((i % 28 - 11) * 0.85, i // 28 - 8.5)))
        for i in range(28 * 18)
    ]
    mo.ui.anywidget(Atlas([round(v, 2) for v in _middle]))
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Hints for the goals": mo.md("""
    1. Springs need rock and mouths need sea, with grass in between. Turn up **Rivers**, and try a few new maps.
    2. Paint sea through the middle, then rock on the empty side. Land needs room to climb: sand, grass, forest, rock.
    3. Paint a patch of sea in the middle of a broad, flat plain.

    Then paint rock right next to sea and be as strict as you can: the map still finishes, but it bends your wish.
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Read the code

    This page runs `tinywfc.py`, 259 lines of plain Python. A cell's options are the bits of one whole number, so combining options is a single `&`.
    """)
    return


@app.cell(hide_code=True)
def _():
    _code = lambda text: mo.md(f"```python\n{text}\n```")
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Use it": _code(
                        dedent("""
                            from tinywfc import PLAIN, RIVERS, generate, rules_from_edges, rules_from_sample, tiles_in

                            tiles = PLAIN + RIVERS
                            world = generate(24, 14, rules_from_edges(tiles), seed=1)
                            print([tiles[next(tiles_in(c))][0] for c in world.cells[:5]])

                            rules, pieces = rules_from_sample(["~~~~~", "~..~~", "~..~~", "~~~~~", "~~~~~"], 2, turn=True)
                            world = generate(20, 6, rules)
                            letters = [pieces[next(tiles_in(c))][0][0] for c in world.cells]
                            print("\\n".join("".join(letters[y * 20 : y * 20 + 20]) for y in range(6)))
                        """).strip()
                    ),
                    "The ripple": _code(part("allowed", "keep", "limit")),
                    "The choice": _code(part("entropy", "next_cell", "pick", "step")),
                    "Rules from a sketch": _code(part("rules_from_sample")),
                    "Windows": _code(part("in_blocks", "fit")),
                    "Noise + WFC": _code(part("noise", "guided")),
                }
            ),
            mo.download(TINYWFC.encode(), filename="tinywfc.py", label="tinywfc.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("""
    ## Check yourself

    Drag each problem to what solves it.
    """),
            mo.ui.anywidget(
                MatchingWidget(
                    question="What helps?",
                    left=[
                        "sea and rock ended up too close",
                        "nobody knows which cell to fill next",
                        "large maps keep hitting dead ends",
                        "writing rules by hand is slow",
                        "the mountains are in the wrong place",
                    ],
                    right=[
                        "a wish from noise or a drawing",
                        "the ripple",
                        "pieces cut from a sketch",
                        "lowest entropy",
                        "redo one window at a time",
                    ],
                    correct_matches={0: 1, 1: 3, 2: 4, 3: 2, 4: 0},
                )
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** three dimensions (the same algorithm, with six neighbours), erosion, and neural networks that generate terrain.

    **Sources:** Maxim Gumin's [WaveFunctionCollapse](https://github.com/mxgmn/WaveFunctionCollapse) (2016), Paul Merrell's older [model synthesis](https://paulmerrell.org/model-synthesis/) and his [comparison of the two](https://paulmerrell.org/wp-content/uploads/2021/07/comparison.pdf), and Boris the Brave on [how WFC works](https://www.boristhebrave.com/2020/04/13/wave-function-collapse-explained/) and on [windows](https://www.boristhebrave.com/2021/10/26/model-synthesis-and-modifying-in-blocks/). A [2024 preprint](https://arxiv.org/abs/2412.04688) applies WFC to real elevation data.
    """)
    return


if __name__ == "__main__":
    app.run()
