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
# title = "Vector databases: choose, design, make fast"
# summary = "Six jobs, six designs: search a live photo map with lists and graphs, break a filter, build a layered graph photo by photo, pull the plug on a write, click through sample architectures, and make a search 420 times faster."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Vector databases: choose, design, make fast")

with app.setup:
    import sys
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import numpy as np
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = work a search does, gold = the search itself, purple = new data on its way in,
    # grey = data nobody looked at, green = found or good enough, red = missed or too slow.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { work: "#2f7fe0", ask: "#c79200", fresh: "#7d5bd0", good: "#15a88a", old: "#8a8f98", bad: "#e0442e" };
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
    // Pico's six jobs. n: vectors one search must consider; all: vectors stored; need: share of true answers that must be found.
    const SPEED = 10.8e9; // bytes per second one processor core scanned in our measurements
    const JOBS = [
      { name: "Phone search", n: 2e4, all: 2e4, d: 512, qps: 1, ms: 100, need: .95, fresh: "at once", filter: "date, place" },
      { name: "Assistant memory", n: 2e3, all: 4e8, d: 512, qps: 3000, ms: 50, need: .99, fresh: "at once", filter: "one user", own: true },
      { name: "Help desk", n: 5e6, all: 5e6, d: 1024, qps: 50, ms: 200, need: .9, fresh: "next day", filter: "product, access" },
      { name: "Print shop", n: 2e7, all: 2e7, d: 512, qps: 2000, ms: 50, need: .95, fresh: "in seconds", filter: "price, stock" },
      { name: "Photo feed", n: 1e8, all: 1e8, d: 128, qps: 50000, ms: 10, need: .9, fresh: "in minutes", filter: "language" },
      { name: "Copy finder", n: 5e9, all: 5e9, d: 512, qps: 5, ms: 2000, need: .9, fresh: "next day", filter: "none" },
    ];
    const time = ms => ms < .001 ? "under 1 µs" : ms < 1 ? `${+(ms * 1000).toPrecision(2)} µs` : ms < 1000 ? `${+ms.toPrecision(2)} ms` : ms < 120000 ? `${+(ms / 1000).toPrecision(2)} s` : ms < 7.2e6 ? `${Math.round(ms / 6e4)} minutes` : `${Math.round(ms / 3.6e6)} hours`;
    const count = n => n >= 1e9 ? `${+(n / 1e9).toPrecision(2)} billion` : n >= 1e6 ? `${+(n / 1e6).toPrecision(2)} million` : (+n.toPrecision(2)).toLocaleString("en");
    const bytes = v => { const [d, u] = v >= 1e12 ? [1e12, "TB"] : v >= 1e9 ? [1e9, "GB"] : v >= 1e6 ? [1e6, "MB"] : v >= 1e4 ? [1e3, "KB"] : [1, "bytes"], x = v / d; return (d === 1 || x >= 100 ? Math.round(x).toLocaleString("en") : x.toFixed(x >= 10 ? 0 : 1)) + " " + u; };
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

    MAP = r"""
    // Pico's photos on a flat map: near means alike. The same lists and graph as in a real database, only smaller.
    const PLACES = [["cats", 70, 62], ["dogs", 150, 92], ["beaches", 392, 70], ["sunsets", 325, 128], ["snow", 445, 178], ["cakes", 92, 226], ["parties", 178, 252], ["concerts", 262, 214], ["cars", 372, 262]];
    const PHOTOS = (() => { const r = rng(11), o = []; while (o.length < 400) { const loose = r.u() < .16, p = PLACES[Math.floor(r.u() * PLACES.length)], q = loose ? [r.u() * 460 + 10, r.u() * 280 + 10] : [p[1] + 24 * r.n(), p[2] + 19 * r.n()]; if (q[0] > 8 && q[0] < 472 && q[1] > 8 && q[1] < 292) o.push(q); } return o; })();
    const far = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    const nearest = (q, ids, k) => ids.map(i => [far(q, PHOTOS[i]), i]).sort((a, b) => a[0] - b[0]).slice(0, k).map(x => x[1]);
    const EVERY = PHOTOS.map((_, i) => i);
    const LISTS = (() => { let c = Array.from({ length: 16 }, (_, i) => PHOTOS[i * 25]), home = []; for (let t = 0; t < 25; t++) { home = PHOTOS.map(p => c.reduce((b, x, j) => far(p, x) < far(p, c[b]) ? j : b, 0)); c = c.map((x, j) => { const m = PHOTOS.filter((_, i) => home[i] === j); return m.length ? [0, 1].map(a => m.reduce((s, p) => s + p[a], 0) / m.length) : x; }); } home = PHOTOS.map(p => c.reduce((b, x, j) => far(p, x) < far(p, c[b]) ? j : b, 0)); return { c, home }; })();
    // Each photo links to near ones, but skips a photo that is already reachable through a closer link.
    const LINKS = (() => { const g = PHOTOS.map((p, i) => { const out = []; for (const j of nearest(p, EVERY.filter(x => x !== i), 60)) { if (out.length >= 5) break; if (out.every(k => 1.15 * far(PHOTOS[k], PHOTOS[j]) >= far(p, PHOTOS[j]))) out.push(j); } return new Set(out); }); g.forEach((s, i) => s.forEach(j => g[j].add(i))); return g.map(s => [...s]); })();
    const START = nearest([240, 150], EVERY, 1)[0];
    const byScan = (q, k, ok = () => true) => { const ids = EVERY.filter(ok); return { seen: ids, found: nearest(q, ids, k) }; };
    const byLists = (q, k, open) => { const L = LISTS.c.map((c, j) => [far(q, c), j]).sort((a, b) => a[0] - b[0]).slice(0, open).map(x => x[1]), ids = EVERY.filter(i => L.includes(LISTS.home[i])); return { seen: ids, found: nearest(q, ids, k), open: L, extra: LISTS.c.length }; };
    // Keep a list of the best `keep` photos so far; always open the nearest unopened one; stop when it is worse than all of them.
    const byGraph = (q, k, keep, ok = () => true, how = "plain") => {
      const seen = [START], mark = new Set(seen), steps = [], todo = [[far(q, PHOTOS[START]), START]], best = how === "plain" || ok(START) ? [[...todo[0]]] : []; let checks = 0;
      const visit = (j, from) => { if (mark.has(j)) return; mark.add(j); seen.push(j); const d = far(q, PHOTOS[j]); if (best.length < keep || d < best[best.length - 1][0]) { todo.push([d, j]); if (how === "plain" || ok(j)) { best.push([d, j]); best.sort((a, b) => a[0] - b[0]); best.length = Math.min(best.length, keep); } } };
      while (todo.length) { todo.sort((a, b) => a[0] - b[0]); const [d, i] = todo.shift(); if (best.length >= keep && d > best[best.length - 1][0]) break; steps.push([i, seen.length]);
        for (const j of LINKS[i]) { if (how !== "jump") visit(j, i); else if (ok(j)) visit(j, i); else { checks++; for (const m of LINKS[j]) if (ok(m)) visit(m, i); } } }
      return { seen, steps, checks, found: best.map(x => x[1]).filter(ok).slice(0, k) };
    };
    """

    LAYERED = r"""
    // A layered graph over the photo map, built one photo at a time. Keeps a record of the last insertion.
    const LUCK = (() => { const r = rng(29); return PHOTOS.map(() => 1 - r.u()); })();
    const topLayer = (i, m) => Math.min(3, Math.floor(-Math.log(LUCK[i]) / Math.log(m)));
    const pickLinks = (from, sorted, most, diverse) => { const out = [], no = []; for (const j of sorted) { if (out.length >= most) break; const k = diverse ? out.find(k => far(PHOTOS[k], PHOTOS[j]) < far(from, PHOTOS[j])) : undefined; if (k === undefined) out.push(j); else no.push([j, k]); } return { out, no }; };
    const layered = (n, m, wide = 12) => {
      const G = [], walk = (q, starts, keep, l) => { const met = new Set(starts), todo = starts.map(i => [far(q, PHOTOS[i]), i]), best = [...todo].sort((a, b) => a[0] - b[0]), steps = []; while (todo.length) { todo.sort((a, b) => a[0] - b[0]); const [d, i] = todo.shift(); if (best.length >= keep && d > best[best.length - 1][0]) break; steps.push(i); for (const j of G[i][l]) if (!met.has(j)) { met.add(j); const e = far(q, PHOTOS[j]); if (best.length < keep || e < best[best.length - 1][0]) { todo.push([e, j]); best.push([e, j]); best.sort((a, b) => a[0] - b[0]); best.length = Math.min(best.length, keep); } } } return { best: best.map(x => x[1]), steps, met: [...met] }; };
      let entry = -1, high = -1, last = null, before = null;
      for (let p = 0; p < n; p++) { const top = topLayer(p, m), end = p === n - 1; if (end) before = G.map(g => g.map(l => [...l])); last = { photo: p, top, high, entry, down: [], own: [] }; G.push(Array.from({ length: top + 1 }, () => [])); if (entry < 0) { entry = p; high = top; continue; } let near = [entry]; const q = PHOTOS[p];
        for (let l = high; l > top; l--) { const r = walk(q, near, 1, l); last.down.push({ layer: l, steps: r.steps }); near = r.best; }
        for (let l = Math.min(top, high); l >= 0; l--) { const r = walk(q, near, wide, l), c = pickLinks(q, r.best, m, true), cut = []; near = r.best; G[p][l] = c.out; const most = l ? m : 2 * m; for (const e of c.out) { G[e][l].push(p); if (G[e][l].length > most) { const s = [...G[e][l]].sort((a, b) => far(PHOTOS[e], PHOTOS[a]) - far(PHOTOS[e], PHOTOS[b])), keep = pickLinks(PHOTOS[e], s, most, true).out; s.filter(x => !keep.includes(x)).forEach(x => cut.push([e, x])); G[e][l] = keep; } } last.own.push({ layer: l, met: r.met, best: r.best, links: c.out, no: c.no, cut }); }
        if (top > high) { high = top; entry = p; } }
      return { G, before, last, entry, high, walk };
    };
    """

    GRAPH_CODE = r'''
    """hnsw.py: a layered graph for nearest-neighbour search, small enough to read. Needs only NumPy.

        index = HNSW(dims=64)
        for vector in vectors:
            index.add(vector)
        index.search(query, k=10)

    Follows Malkov and Yashunin (arXiv:1603.09320), algorithms 1, 2, 4 and 5.
    """

    import heapq
    import math
    import random

    import numpy as np


    class HNSW:
        def __init__(self, dims, links=16, width=100, seed=0):
            if links < 2:
                raise ValueError("links must be at least 2")
            self.links, self.width = links, width
            self.vectors = np.empty((0, dims), dtype=np.float32)
            self.count = 0
            self.graph = []  # graph[photo][layer] is a list of linked photos
            self.entry = None  # where every search starts: a photo on the top layer
            self.random = random.Random(seed)

        def _distances(self, query, photos):
            gap = self.vectors[photos] - query
            return np.einsum("ij,ij->i", gap, gap).tolist()  # squared: same order, no square root

        def _draw_top_layer(self):
            """0 for most photos, 1 for one in `links`, 2 for one in links², and so on."""
            return int(-math.log(1.0 - self.random.random()) / math.log(self.links))

        def _search_layer(self, query, starts, width, layer):
            """Walk one layer. Returns the `width` nearest photos met, as (distance, photo), nearest first."""
            met = {photo for _, photo in starts}
            to_open = list(starts)
            heapq.heapify(to_open)
            best = [(-distance, photo) for distance, photo in starts]  # negative: the worst is on top
            heapq.heapify(best)
            while to_open:
                distance, photo = heapq.heappop(to_open)
                if distance > -best[0][0] and len(best) >= width:
                    break  # the nearest unopened photo is worse than everything we keep
                new = [other for other in self.graph[photo][layer] if other not in met]
                met.update(new)
                for distance, other in zip(self._distances(query, new), new, strict=True):
                    if len(best) < width or distance < -best[0][0]:
                        heapq.heappush(to_open, (distance, other))
                        heapq.heappush(best, (-distance, other))
                        if len(best) > width:
                            heapq.heappop(best)
            return sorted((-negative, photo) for negative, photo in best)

        def _choose(self, candidates, most):
            """Take the nearest first, but skip a photo that is nearer to a chosen one than to us."""
            chosen = []
            for distance, photo in candidates:
                if len(chosen) == most:
                    break
                if all(gap >= distance for gap in self._distances(self.vectors[photo], chosen)):
                    chosen.append(photo)
            return chosen

        def add(self, vector):
            vector = np.asarray(vector, dtype=np.float32)
            if vector.shape != self.vectors.shape[1:] or not np.isfinite(vector).all():
                raise ValueError(f"expected {self.vectors.shape[1]} ordinary numbers")
            photo, top = self.count, self._draw_top_layer()
            if photo == len(self.vectors):  # full: double the space
                more = np.empty((max(64, photo), len(vector)), dtype=np.float32)
                self.vectors = np.concatenate([self.vectors, more])
            self.vectors[photo] = vector
            self.count += 1
            self.graph.append([[] for _ in range(top + 1)])
            if self.entry is None:
                self.entry = photo
                return photo

            highest = len(self.graph[self.entry]) - 1
            near = [(self._distances(vector, [self.entry])[0], self.entry)]
            for layer in range(highest, top, -1):  # above our top layer: only find the way
                near = self._search_layer(vector, near, 1, layer)
            for layer in range(min(top, highest), -1, -1):  # on our layers: search widely and link
                near = self._search_layer(vector, near, self.width, layer)
                self.graph[photo][layer] = self._choose(near, self.links)
                most = self.links if layer else 2 * self.links
                for other in self.graph[photo][layer]:
                    theirs = self.graph[other][layer]
                    theirs.append(photo)
                    if len(theirs) > most:  # too many links: choose again
                        ranked = sorted(zip(self._distances(self.vectors[other], theirs), theirs, strict=True))
                        self.graph[other][layer] = self._choose(ranked, most)
            if top > highest:
                self.entry = photo
            return photo

        def search(self, query, k=10, width=50):
            if self.entry is None or k < 1:
                return []
            query = np.asarray(query, dtype=np.float32)
            near = [(self._distances(query, [self.entry])[0], self.entry)]
            for layer in range(len(self.graph[self.entry]) - 1, 0, -1):
                near = self._search_layer(query, near, 1, layer)
            return [photo for _, photo in self._search_layer(query, near, max(k, width), 0)[:k]]


    if __name__ == "__main__":
        rng = np.random.default_rng(0)
        vectors = rng.normal(size=(1500, 32))
        index = HNSW(dims=32)
        for vector in vectors:
            index.add(vector)
        layers = [sum(len(links) > layer for links in index.graph) for layer in range(len(index.graph[index.entry]))]
        print("Photos on each layer, from the ground up:", layers)
        for width in (10, 50, 200):
            found = 0
            for query in rng.normal(size=(200, 32)):
                truth = np.argsort(((vectors - query) ** 2).sum(axis=1))[:10]
                found += len(set(truth.tolist()) & set(index.search(query, 10, width)))
            print(f"width {width}: {found / 20:.1f}% of the true top 10 found")
    '''
    GRAPH_CODE = dedent(GRAPH_CODE).strip() + "\n"

    CODE = r'''
    """tiny_vdb.py: a small vector database you can read in one sitting. Needs only NumPy.

        db = Database("photos", dims=64)
        db.put("cat-1", vector, {"owner": "ann"})
        db.search(vector, k=5, where=lambda info: info["owner"] == "ann")

    Writes go to a log and a small fresh buffer. Full buffers become sealed segments with an index.
    For one process at a time. To learn from, not to run a company on.
    """

    import json
    import os
    import zlib
    from pathlib import Path

    import numpy as np


    def unit(vectors):
        """Scale every row to length 1, so that a plain dot product compares directions."""
        vectors = np.asarray(vectors, dtype=np.float32)
        length = np.linalg.norm(vectors, axis=-1, keepdims=True)
        return vectors / np.where(length == 0, 1, length)


    def best(scores, k):
        """Positions of the k highest scores, best first, without sorting everything."""
        k = min(k, len(scores))
        if k == 0:
            return np.empty(0, dtype=int)
        top = np.argpartition(-scores, k - 1)[:k]
        return top[np.argsort(-scores[top], kind="stable")]


    class Log:
        """Every write lands here first. After a crash, reading it again restores the rest."""

        def __init__(self, path):
            self.path = Path(path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            good = sum(len(line) for line, _ in self._lines())
            self.file = open(self.path, "ab")
            self.file.truncate(good)  # cut off a half-written last line

        def _lines(self):
            if not self.path.exists():
                return
            with open(self.path, "rb") as file:
                for line in file:
                    check, _, body = line.rstrip(b"\n").partition(b" ")
                    if not line.endswith(b"\n") or check != b"%08x" % zlib.crc32(body):
                        return
                    yield line, json.loads(body)

        def __iter__(self):
            return (record for _, record in self._lines())

        def append(self, record):
            body = json.dumps(record).encode()
            self.file.write(b"%08x %s\n" % (zlib.crc32(body), body))
            self.file.flush()
            os.fsync(self.file.fileno())  # only now is the write safe


    class Segment:
        """A sealed batch: vectors grouped into lists, one bit per number to shortlist, full vectors to decide."""

        def __init__(self, keys, vectors, seed=0):
            n = len(keys)
            rng = np.random.default_rng(seed)
            self.centres = vectors[rng.choice(n, max(1, round(n**0.5)), replace=False)].copy()
            for _ in range(6):
                home = np.argmax(vectors @ self.centres.T, axis=1)
                total = np.zeros_like(self.centres)
                np.add.at(total, home, vectors)
                used = np.bincount(home, minlength=len(total)) > 0
                self.centres[used] = unit(total[used])
            order = np.argsort(np.argmax(vectors @ self.centres.T, axis=1), kind="stable")  # neighbours side by side
            home = np.argmax(vectors[order] @ self.centres.T, axis=1)
            self.keys, self.vectors = [keys[i] for i in order], vectors[order]
            self.starts = np.searchsorted(home, np.arange(len(self.centres) + 1))
            self.middle = vectors.mean(axis=0)
            self.bits = np.packbits(self.vectors > self.middle, axis=1)
            self.alive = np.ones(n, dtype=bool)

        def search(self, query, k, allowed, lists=8, shortlist=10):
            """Look into the nearest lists, compare bits, then compare the best few exactly."""
            ranges = [np.arange(self.starts[c], self.starts[c + 1]) for c in best(self.centres @ query, lists)]
            rows = np.concatenate(ranges)
            rows = rows[allowed[rows]]
            different = np.bitwise_count(self.bits[rows] ^ np.packbits(query > self.middle)).sum(axis=1)
            rows = rows[best(-different.astype(int), k * shortlist)]
            return self.exact(query, k, rows)

        def exact(self, query, k, rows):
            scores = self.vectors[rows] @ query
            return [(float(scores[i]), self.keys[rows[i]]) for i in best(scores, k)]


    class Database:
        def __init__(self, folder, dims, seal_at=1000, scan_below=500):
            self.dims, self.seal_at, self.scan_below = dims, seal_at, scan_below
            self.fresh, self.info, self.segments, self.where_is = {}, {}, [], {}
            self.log = Log(Path(folder) / "log.txt")
            for record in self.log:
                self._apply(record)

        # ---- writing: the log first, then memory
        def put(self, key, vector, info=None):
            vector = np.asarray(vector, dtype=np.float32)
            if vector.shape != (self.dims,) or not np.isfinite(vector).all():
                raise ValueError(f"expected {self.dims} ordinary numbers")
            self._write({"put": key, "vector": vector.tolist(), "info": info or {}})

        def delete(self, key):
            if key in self.info:
                self._write({"delete": key})

        def _write(self, record):
            self.log.append(record)
            self._apply(record)

        def _apply(self, record):
            key = record.get("put", record.get("delete"))
            self.fresh.pop(key, None)
            self.info.pop(key, None)
            if key in self.where_is:  # sealed segments never change: only cross the old version out
                segment, row = self.where_is.pop(key)
                segment.alive[row] = False
            if "put" in record:
                self.fresh[key] = unit(record["vector"])
                self.info[key] = record["info"]
                if len(self.fresh) >= self.seal_at:
                    self._seal()

        def _seal(self):
            """Turn the fresh buffer into a segment. Merge in segments with too many crossed-out rows."""
            items = dict(self.fresh)
            for segment in [s for s in self.segments if s.alive.mean() < 0.8]:
                items |= {segment.keys[i]: segment.vectors[i] for i in np.flatnonzero(segment.alive)}
                self.segments.remove(segment)
            segment = Segment(list(items), np.stack(list(items.values())))
            self.segments.append(segment)
            self.where_is |= {key: (segment, row) for row, key in enumerate(segment.keys)}
            self.fresh = {}

        # ---- reading: ask every part, merge the answers
        def search(self, query, k=10, where=None, lists=8, shortlist=10):
            query, found = unit(query), []
            keys = [key for key in self.fresh if where is None or where(self.info[key])]
            if keys:
                scores = np.stack([self.fresh[key] for key in keys]) @ query
                found += [(float(scores[i]), keys[i]) for i in best(scores, k)]
            for segment in self.segments:
                allowed = segment.alive.copy()
                if where is not None:
                    for row in np.flatnonzero(allowed):
                        allowed[row] = where(self.info[segment.keys[row]])
                rows = np.flatnonzero(allowed)
                if len(rows) <= self.scan_below:  # few matches: checking all of them is quick and exact
                    found += segment.exact(query, k, rows)
                else:
                    found += segment.search(query, k, allowed, lists, shortlist)
            return [(key, score) for score, key in sorted(found, key=lambda hit: -hit[0])[:k]]


    if __name__ == "__main__":
        import tempfile

        rng = np.random.default_rng(0)
        topics = rng.normal(size=(40, 64))
        photos = topics[rng.integers(0, 40, 5000)] + 0.8 * rng.normal(size=(5000, 64))
        with tempfile.TemporaryDirectory() as folder:
            db = Database(folder, dims=64)
            for i, photo in enumerate(photos):
                db.put(i, photo, {"owner": f"user{i % 100}"})
            right = 0
            for query in photos[:200] + 0.3 * rng.normal(size=(200, 64)):
                truth = set(best(unit(photos) @ unit(query), 10).tolist())
                right += len(truth & {key for key, _ in db.search(query)})
            print(f"{right / 20:.1f}% of the true top 10 found")
            print("Only user7:", [key for key, _ in db.search(photos[7], 5, where=lambda info: info["owner"] == "user7")])
            print("After a restart:", len(Database(folder, dims=64).info), "photos")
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
def part(start, end, code=None):
    """The lines of a program from one definition to another."""
    code = code or CODE
    return dedent(code[code.index(start) : code.index(end)]).strip()


@app.class_definition(hide_code=True)
class Fit(anywidget.AnyWidget):
    """Six jobs: how many vectors one search must consider, against how long a plain scan takes."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 300" }), say = div("say"); const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const tabs = JOBS.map((j, i) => { const b = button(j.name, () => { model.set("size", Math.round(100 * Math.log10(j.n))); set("job", i); }); bar.append(b); return b; }); box.append(bar, svg, say); el.append(box);
      const X = l => 56 + (l - 2) * 47, Y = t => 250 - (Math.log10(t) + 3) * 26.5, scan = (n, j) => n * j.d * 4 / SPEED * 1000, back = make("g"), dot = make("circle", { r: 9, fill: C.work, class: "handle", tabindex: 0, role: "slider", "aria-label": "Vectors per search" }), go = l => set("size", Math.round(clamp(l, 2, 10) * 100)); svg.append(back, dot); follow(svg, dot, x => go((x - 56) / 47 + 2)); arrows(dot, dx => go(model.get("size") / 100 + dx * .1));
      const draw = () => { while (svg.lastChild !== dot) svg.lastChild.remove(); back.replaceChildren(); const k = model.get("job"), j = JOBS[k], l = model.get("size") / 100, n = 10 ** l, t = scan(n, j), put = x => back.append(x); tabs.forEach((b, i) => b.setAttribute("aria-pressed", i === k));
        [[.001, "1 µs"], [1, "1 ms"], [1000, "1 second"], [60000, "1 minute"]].forEach(([v, s]) => { put(make("line", { x1: 56, x2: X(10), y1: Y(v), y2: Y(v), class: "grid" })); put(make("text", { x: 50, y: Y(v) + 4, "text-anchor": "end" }, s.replace("second", "s").replace("minute", "min"))); }); [[2, "100"], [4, "10,000"], [6, "1 million"], [8, "100 million"], [10, "10 billion"]].forEach(([v, s]) => put(make("text", { x: X(v), y: 270, "text-anchor": "middle" }, s))); put(make("text", { x: 244, y: 290, "text-anchor": "middle" }, "photos (or texts) one search must consider"));
        put(make("rect", { x: 56, y: Y(j.ms), width: X(10) - 56, height: 250 - Y(j.ms), fill: C.good, "fill-opacity": .1 })); put(make("line", { x1: 56, x2: X(10), y1: Y(j.ms), y2: Y(j.ms), stroke: C.good, "stroke-width": 2, "stroke-dasharray": "6 4" })); put(make("text", { x: 62, y: Y(j.ms) - 6, class: "ink2" }, `time limit: ${time(j.ms)}`)); const at = v => [X(v), Y(Math.max(.001, scan(10 ** v, j)))], hi = Math.min(10, Math.log10(1.5e6 * SPEED / 4000 / j.d)); put(make("line", { x1: at(2)[0], y1: at(2)[1], x2: at(hi)[0], y2: at(hi)[1], stroke: C.old, "stroke-width": 2.5 })); put(make("text", { x: 56, y: 14, class: "big" }, "Time to check every one"));
        JOBS.forEach((o, i) => { if (i !== k) put(make("circle", { cx: X(Math.log10(o.n)), cy: Y(Math.min(1e7, scan(o.n, o))), r: 5, fill: C.old, "fill-opacity": .6 })); }); const ok = t <= j.ms; dot.setAttribute("cx", X(l)); dot.setAttribute("cy", Y(clamp(t, .001, 1e7))); dot.setAttribute("fill", ok ? C.good : C.bad);
        T(470, 24, j.name, { class: "big" }); [["searches per second", j.qps.toLocaleString("en")], ["time limit", time(j.ms)], ["numbers per vector", j.d], ["new data findable", j.fresh], ["filters", j.filter], ["one search considers", count(n)], ["that is", bytes(n * j.d * 4)]].forEach(([a, b], i) => { T(470, 54 + i * 29, a); T(732, 54 + i * 29, b, { "text-anchor": "end", class: "ink2", style: "font-weight:600" }); svg.append(make("line", { x1: 470, x2: 732, y1: 63 + i * 29, y2: 63 + i * 29, class: "grid" })); });
        const most = j.ms / 1000 * SPEED / 4 / j.d, cores = t * j.qps / 1000; say.innerHTML = ok ? `<b>Checking everything takes ${time(t)}: fast enough, and never wrong.</b> ` + (cores > 4 ? `But ${j.qps.toLocaleString("en")} searches per second would keep ${Math.ceil(cores).toLocaleString("en")} processor cores busy.` : `The limit is reached at about ${count(most)}.`) : `<b>Checking everything takes ${time(t)}, ${Math.round(t / j.ms).toLocaleString("en")} times too long.</b> This job needs a way to look at less.`; };
      return listen(model, ["job", "size"], draw);
    } };
    """
    )
    _css = BASE_CSS
    job = traitlets.Int(0).tag(sync=True)
    size = traitlets.Int(430).tag(sync=True)


@app.class_definition(hide_code=True)
class Look(anywidget.AnyWidget):
    """Drag a search over the photo map and compare three ways to find the five nearest photos."""

    _esm = (
        BASE
        + MAP
        + r"""
    const mapOf = (svg, q, res, truth, ok = () => true, o = {}) => { const g = make("g"), near = o.edges ? 1 : 0, seen = new Set(res.seen), hit = new Set(res.found), want = new Set(truth); if (near) { const done = make("g", { stroke: C.old, "stroke-opacity": .22 }); LINKS.forEach((l, i) => l.forEach(j => { if (i < j) done.append(make("line", { x1: PHOTOS[i][0], y1: PHOTOS[i][1], x2: PHOTOS[j][0], y2: PHOTOS[j][1] })); })); g.append(done); }
        if (o.path) g.append(make("polyline", { points: path(o.path.map(i => PHOTOS[i])), fill: "none", stroke: C.work, "stroke-width": 2.5, "stroke-opacity": .55 }));
        PHOTOS.forEach((p, i) => { const yes = ok(i), c = hit.has(i) ? C.good : want.has(i) ? C.bad : seen.has(i) ? C.work : C.old; g.append(make("circle", { cx: p[0], cy: p[1], r: hit.has(i) || want.has(i) ? 6 : yes ? 3.4 : 2, fill: yes ? c : "none", stroke: yes ? "none" : c, "stroke-opacity": .8, "fill-opacity": seen.has(i) || want.has(i) ? 1 : .45 })); });
        PLACES.forEach(([n, x, y]) => g.append(make("text", { x, y: y - 30 < 12 ? y + 48 : y - 32, "text-anchor": "middle", class: "halo ink2", style: "font-weight:600" }, n))); return g; };
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 304" }), say = div("say"), back = make("g"), star = make("circle", { r: 9, fill: C.ask, class: "handle", tabindex: 0, role: "slider", "aria-label": "The searched photo" }); const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const tabs = [["scan", "Check everything"], ["lists", "Lists"], ["graph", "Graph"]].map(([k, t]) => { const b = button(t, () => set("way", k)); bar.append(b); return [k, b]; }), [k1, s1] = knobs(model, [["lists", "Lists to open", 1, 6, 1, v => v]]), [k2, s2] = knobs(model, [["steps", "Steps walked", 1, 40, 1, v => v]]); box.append(bar, k1, k2, svg, say); el.append(box); svg.append(back, star);
      const go = (x, y) => { model.set("x", Math.round(clamp(x, 10, 470))); model.set("y", Math.round(clamp(y, 10, 290))); model.save_changes(); }; follow(svg, star, go); arrows(star, (dx, dy) => go(model.get("x") + 8 * dx, model.get("y") - 8 * dy));
      const cell = j => { let p = [[0, 0], [480, 0], [480, 300], [0, 300]]; LISTS.c.forEach((c, i) => { if (i === j) return; const a = LISTS.c[j], m = [(a[0] + c[0]) / 2, (a[1] + c[1]) / 2], n = [c[0] - a[0], c[1] - a[1]], s = v => (v[0] - m[0]) * n[0] + (v[1] - m[1]) * n[1], o = []; p.forEach((u, z) => { const v = p[(z + 1) % p.length], su = s(u), sv = s(v); if (su <= 0) o.push(u); if (su * sv < 0) o.push([0, 1].map(d => u[d] + (v[d] - u[d]) * su / (su - sv))); }); p = o; }); return p; }, cells = LISTS.c.map((_, j) => cell(j));
      const draw = () => { s1(); s2(); const way = model.get("way"), q = [model.get("x"), model.get("y")], truth = byScan(q, 5).found; k1.style.display = way === "lists" ? "" : "none"; k2.style.display = way === "graph" ? "" : "none"; tabs.forEach(([k, b]) => b.setAttribute("aria-pressed", k === way)); while (svg.lastChild !== star) svg.lastChild.remove(); back.replaceChildren(); star.setAttribute("cx", q[0]); star.setAttribute("cy", q[1]);
        let res = way === "scan" ? byScan(q, 5) : way === "lists" ? byLists(q, 5, model.get("lists")) : byGraph(q, 5, 8), total = 0, walked = 0; if (way === "lists") cells.forEach((p, j) => back.append(make("polygon", { points: path(p), fill: C.work, "fill-opacity": res.open.includes(j) ? .13 : 0, stroke: C.old, "stroke-opacity": .5 })));
        let trail = null; if (way === "graph") { total = res.steps.length; walked = Math.min(total, model.get("steps")); const n = walked < total ? res.steps[walked][1] : res.seen.length, part = res.seen.slice(0, n); res = { seen: part, found: nearest(q, part, 5) }; trail = byGraph(q, 5, 8).steps.slice(0, walked).map(s => s[0]); }
        back.append(mapOf(svg, q, res, truth, undefined, { edges: way === "graph", path: trail })); const right = res.found.filter(i => truth.includes(i)).length, work = res.seen.length + (way === "lists" ? 16 : 0); res.found = res.found.filter(i => truth.includes(i));
        T(500, 26, "Distances worked out", { class: "big" }); R(500, 38, 230, 16, C.old, .2); R(500, 38, 230 * Math.min(1, work / 400), 16, C.work); T(500, 74, `${work} instead of 400`); T(500, 112, "Nearest five found", { class: "big" }); for (let i = 0; i < 5; i++) svg.append(make("circle", { cx: 510 + i * 26, cy: 130, r: 9, fill: i < right ? C.good : C.bad })); [[C.ask, "your search (drag it)"], [C.work, "looked at"], [C.good, "nearest, found"], [C.bad, "nearest, missed"], [C.old, "never looked at"]].forEach(([c, t], i) => { svg.append(make("circle", { cx: 508, cy: 176 + i * 23, r: 6, fill: c })); T(524, 180 + i * 23, t); });
        say.innerHTML = way === "scan" ? "<b>Always right, always all the work.</b> Now try the other two." : way === "lists" ? (right < 5 ? `<b>${5 - right} missed.</b> ${right === 4 ? "It sits" : "They sit"} just across a border, in a list that stayed closed. Open one more.` : model.get("lists") === 1 ? "<b>One list was enough here.</b> Drag the search close to a border." : "<b>All five found.</b> 16 distances to choose the lists, then only photos in the opened ones.") : walked < total ? `<b>Step ${walked}: open the nearest photo so far, look at its links.</b> Keep walking.` : `<b>Arrived after ${total} steps.</b> The walk stops when nothing nearer turns up.`; };
      return listen(model, ["way", "lists", "steps", "x", "y"], draw);
    } };
    """
    )
    _css = BASE_CSS
    way = traitlets.Unicode("lists").tag(sync=True)
    lists = traitlets.Int(1).tag(sync=True)
    steps = traitlets.Int(2).tag(sync=True)
    x = traitlets.Int(228).tag(sync=True)
    y = traitlets.Int(122).tag(sync=True)


@app.class_definition(hide_code=True)
class Sieve(anywidget.AnyWidget):
    """Four ways to combine a filter with a search, live on the photo map."""

    _esm = (
        BASE
        + MAP
        + r"""
    const mapOf = (svg, q, res, truth, ok = () => true, o = {}) => { const g = make("g"), near = o.edges ? 1 : 0, seen = new Set(res.seen), hit = new Set(res.found), want = new Set(truth); if (near) { const done = make("g", { stroke: C.old, "stroke-opacity": .22 }); LINKS.forEach((l, i) => l.forEach(j => { if (i < j) done.append(make("line", { x1: PHOTOS[i][0], y1: PHOTOS[i][1], x2: PHOTOS[j][0], y2: PHOTOS[j][1] })); })); g.append(done); }
        if (o.path) g.append(make("polyline", { points: path(o.path.map(i => PHOTOS[i])), fill: "none", stroke: C.work, "stroke-width": 2.5, "stroke-opacity": .55 }));
        PHOTOS.forEach((p, i) => { const yes = ok(i), c = hit.has(i) ? C.good : want.has(i) ? C.bad : seen.has(i) ? C.work : C.old; g.append(make("circle", { cx: p[0], cy: p[1], r: hit.has(i) || want.has(i) ? 6 : yes ? 3.4 : 2, fill: yes ? c : "none", stroke: yes ? "none" : c, "stroke-opacity": .8, "fill-opacity": seen.has(i) || want.has(i) ? 1 : .45 })); });
        PLACES.forEach(([n, x, y]) => g.append(make("text", { x, y: y - 30 < 12 ? y + 48 : y - 32, "text-anchor": "middle", class: "halo ink2", style: "font-weight:600" }, n))); return g; };
    const WAYS = [["after", "Search, then filter"], ["inside", "Filter while walking"], ["jump", "Jump over the others"], ["first", "Filter, then check all"]], SHARE = [2, 5, 10, 20, 50, 100], LOT = (() => { const r = rng(3); return EVERY.map(() => r.u()); })();
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 304" }), say = div("say"), back = make("g"), star = make("circle", { r: 9, fill: C.ask, class: "handle", tabindex: 0, role: "slider", "aria-label": "The searched photo" }); const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const tabs = WAYS.map(([k, t]) => { const b = button(t, () => set("way", k)); bar.append(b); return [k, b]; }), [kn, show] = knobs(model, [["share", "Photos that pass the filter", 0, 5, 1, v => SHARE[v] + "%"]]); box.append(kn, bar, svg, say); el.append(box); svg.append(back, star); const go = (x, y) => { model.set("x", Math.round(clamp(x, 10, 470))); model.set("y", Math.round(clamp(y, 10, 290))); model.save_changes(); }; follow(svg, star, go); arrows(star, (dx, dy) => go(model.get("x") + 8 * dx, model.get("y") - 8 * dy));
      const run = (way, q, ok) => { if (way === "first") return byScan(q, 5, ok); if (way === "after") { const r = byGraph(q, 12, 12); return { ...r, found: r.found.filter(ok).slice(0, 5) }; } return byGraph(q, 5, 12, ok, way === "jump" ? "jump" : "inside"); };
      const probes = Array.from({ length: 60 }, (_, i) => PHOTOS[(i * 53) % 400].map((v, a) => v + (a ? 7 : -6)));
      const draw = () => { show(); const f = SHARE[model.get("share")] / 100, ok = i => LOT[i] < f || f === 1, q = [model.get("x"), model.get("y")], way = model.get("way"), truth = byScan(q, 5, ok).found, res = run(way, q, ok); tabs.forEach(([k, b]) => b.setAttribute("aria-pressed", k === way)); while (svg.lastChild !== star) svg.lastChild.remove(); back.replaceChildren(mapOf(svg, q, res, truth, ok, { edges: way !== "first" })); star.setAttribute("cx", q[0]); star.setAttribute("cy", q[1]);
        T(500, 22, "Averages over 60 searches", { class: "big" }); T(620, 46, "found"); T(680, 46, "looked at"); const sum = {}; WAYS.forEach(([k, t], i) => { let a = 0, n = 0, z = 0; probes.forEach(p => { const y = byScan(p, 5, ok).found, r = run(k, p, ok); a += r.found.filter(x => y.includes(x)).length; z += y.length; n += r.seen.length; }); a /= z; n /= 60; sum[k] = [a, n]; const y = 70 + i * 34; if (k === way) R(494, y - 17, 244, 28, C.work, .14); T(500, y, ["after", "while", "jump", "filter first"][i], { class: "ink2", style: "font-weight:600" }); T(620, y, Math.round(100 * a) + "%", { class: "ink2", style: `font-weight:700;fill:${a > .9 ? C.good : C.bad}` }); R(680, y - 10, 50 * n / 400, 10, C.work); T(680, y + 11, Math.round(n), { style: "font-size:10px" }); });
        [[C.good, "found"], [C.bad, "missed"], [C.work, "looked at"], [C.old, "ring: fails the filter"]].forEach(([c, t], i) => { svg.append(make("circle", { cx: 508, cy: 216 + i * 21, r: 6, fill: i === 3 ? "none" : c, stroke: c, "stroke-width": 2 })); T(524, 220 + i * 21, t); });
        const [a, n] = sum[way], some = 100 * f; say.innerHTML = f === 1 ? "<b>No filter: all three walks are the same.</b> Drag the filter down." : way === "after" ? (a > .9 ? "<b>Fine while most photos pass.</b> Make the filter stricter." : `<b>Only ${Math.round(100 * a)}% found.</b> It collected 12 near photos, and the filter threw most of them away.`) : way === "inside" ? (n > 130 ? `<b>Right, but it wanders over ${Math.round(n)} photos</b> to find five that pass.` : "<b>Rejected photos still show the way.</b> They just can't be answers.") : way === "jump" ? (a > .9 ? "<b>Little work:</b> it only visits photos that pass, reaching over the others to their neighbours." : "<b>The map has fallen apart.</b> Photos that pass are too far from each other, even with jumps.") : f <= .1 ? "<b>Few photos pass, so checking them all is cheap and never wrong.</b>" : `<b>Never wrong, but it checks all ${Math.round(some)}%.</b> With millions of photos that is too slow.`; };
      return listen(model, ["way", "share", "x", "y"], draw);
    } };
    """
    )
    _css = BASE_CSS
    way = traitlets.Unicode("after").tag(sync=True)
    share = traitlets.Int(2).tag(sync=True)
    x = traitlets.Int(300).tag(sync=True)
    y = traitlets.Int(140).tag(sync=True)


@app.class_definition(hide_code=True)
class Seal(anywidget.AnyWidget):
    """The write path: a log, a fresh buffer and sealed segments. Save, delete, search, and pull the plug."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), opts = div("bar"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 256" }), say = div("say"); const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const flags = [["safe", "Write to the log first"], ["peek", "Search the buffer too"]].map(([k, t]) => { const b = button(t, () => set(k, !model.get(k))); opts.append(b); return [k, t, b]; }); const read = () => JSON.parse(model.get("state")), save = (s, m) => { s.say = m; set("state", JSON.stringify(s)); };
      const add = (s, op) => { const [k, n] = op; if (k === "+") s.fresh.push(n); else { s.fresh = s.fresh.filter(x => x !== n); if (s.segs.some(g => g.includes(n))) s.dead.push(n); } if (s.fresh.length >= 5) { let m = "The buffer was full: sealed into a segment with its own index. It will never change again."; s.segs.push(s.fresh); s.fresh = []; s.log = []; if (s.segs.length > 3) { const all = s.segs.flat().filter(x => !s.dead.includes(x)); s.segs = [all]; s.dead = []; m = "Too many segments: all merged into one, and the crossed-out photos are finally gone."; } return m; } return ""; };
      const acts = [["Save a photo", () => { const s = read(), op = ["+", ++s.n]; if (model.get("safe")) s.log.push(op); s.asked = null; save(s, add(s, op) || (model.get("safe") ? `<b>Photo ${s.n} is safe</b> once it is in the log, and findable as soon as it is in the buffer. No index was touched.` : `<b>Photo ${s.n} is only in memory.</b> Try a power cut.`)); }],
        ["Delete a photo", () => { const s = read(), live = [...s.segs.flat().filter(x => !s.dead.includes(x)), ...s.fresh]; if (!live.length) return save(s, "Nothing left to delete."); const n = live[0]; if (model.get("safe")) s.log.push(["−", n]); add(s, ["−", n]); s.asked = null; save(s, s.dead.includes(n) ? `<b>Photo ${n} is only crossed out.</b> Searches skip it. A later merge throws it away.` : `<b>Photo ${n} is gone.</b> It was still in the buffer.`); }],
        ["Search for the newest photo", () => { const s = read(), n = s.n; s.asked = n; if (!n) return save(s, "Save a photo first."); const sealed = s.segs.flat().includes(n) && !s.dead.includes(n), fresh = s.fresh.includes(n); save(s, sealed || fresh && model.get("peek") ? `<b>Photo ${n} found</b> in ${fresh ? "the buffer, by checking all of it" : "a segment, using its index"}.` : fresh ? `<b>Photo ${n} not found!</b> It is saved, but this search only asks the segments.` : `<b>Photo ${n} is not there.</b> ${s.lost ? "The power cut took it." : "It was deleted."}`); }],
        ["Power cut", () => { const s = read(), had = s.fresh.length; s.fresh = []; s.asked = null; if (model.get("safe")) { const ops = s.log; ops.forEach(op => add(s, op)); s.dead = [...new Set(s.dead)]; save(s, `<b>Nothing is lost.</b> The buffer was wiped, then rebuilt by reading the log again (${ops.length} ${ops.length === 1 ? "line" : "lines"}).`); } else { s.lost = had > 0; save(s, had ? `<b>${had} ${had === 1 ? "photo" : "photos"} lost.</b> They were only in memory.` : "Lucky: the buffer was empty."); } }]].map(([t, f]) => { const b = button(t, f); bar.append(b); return b; }); box.append(opts, bar, svg, say); el.append(box);
      const chip = (x, y, n, c, dead, hot) => { R(x, y, 30, 24, c, dead ? .15 : .85, hot ? { stroke: C.ask, "stroke-width": 4 } : {}); T(x + 15, y + 17, n, { "text-anchor": "middle", style: dead ? "" : "fill:#fff;font-weight:700" }); if (dead) svg.append(make("line", { x1: x + 3, x2: x + 27, y1: y + 21, y2: y + 3, stroke: C.bad, "stroke-width": 2 })); };
      const draw = () => { const s = read(); flags.forEach(([k, t, b]) => { b.setAttribute("aria-pressed", model.get(k)); b.textContent = (model.get(k) ? "✓ " : "✗ ") + t; }); svg.replaceChildren(); const F = (x, y, w, h, c, t, u) => { R(x, y, w, h, c, .07, { stroke: c, "stroke-opacity": .7 }); T(x + 10, y + 20, t, { class: "big" }); T(x + 10, y + 36, u); };
        F(8, 8, 330, 94, C.fresh, "Log", "on disk, in order"); s.log.slice(-8).forEach(([k, n], i) => { R(18 + i * 39, 60, 35, 24, C.fresh, .25); T(35 + i * 39, 77, k + n, { "text-anchor": "middle", class: "ink2" }); }); if (!model.get("safe")) T(130, 76, "switched off"); F(400, 8, 330, 94, C.fresh, "Fresh buffer", "in memory, no index: checked one by one"); s.fresh.forEach((n, i) => chip(412 + i * 40, 60, n, C.fresh, false, s.asked === n && model.get("peek"))); arrow(svg, 342, 55, 394, 55, C.fresh); arrow(svg, 564, 106, 564, 134, C.fresh); T(574, 125, "at 5 photos: seal");
        F(8, 140, 722, 108, C.work, "Sealed segments", "on disk, each with its own index, never changed"); let x = 20; s.segs.forEach(g => { const n = Math.min(g.length, 14), w = n * 34 + 6; R(x, 190, w, 38, C.work, .15); g.slice(-14).forEach((m, i) => chip(x + 5 + i * 34, 197, m, C.work, s.dead.includes(m), s.asked === m)); x += w + 10; }); say.innerHTML = s.say; };
      return listen(model, ["state", "safe", "peek"], draw);
    } };
    """
    )
    _css = BASE_CSS
    state = traitlets.Unicode(
        '{"n": 13, "log": [["+", 11], ["+", 12], ["+", 13]], "fresh": [11, 12, 13], "segs": [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], "dead": [4], "asked": null, "say": "<b>Ten photos are sealed, three are fresh.</b> Save two more and watch the buffer."}'
    ).tag(sync=True)
    safe = traitlets.Bool(True).tag(sync=True)
    peek = traitlets.Bool(True).tag(sync=True)


@app.class_definition(hide_code=True)
class Trips(anywidget.AnyWidget):
    """Waiting time when the index lives in memory, on an SSD or in cloud storage."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 270" }), say = div("say"); const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const [kn, show] = knobs(model, [["hops", "Photos the graph opens", 20, 200, 10, v => v], ["wide", "Fetched at the same time", 1, 16, 1, v => v]]); box.append(kn, svg, say); el.append(box); const X = ms => 190 + clamp(Math.log10(ms) + 4, 0, 9) * 49;
      const draw = () => { show(); svg.replaceChildren(); const n = Math.ceil(model.get("hops") / model.get("wide")), places = [["Memory", .0001, "0.1 µs per trip"], ["SSD", .1, "0.1 ms per trip"], ["Cloud storage", 100, "100 ms per trip"]]; [[.001, "1 µs"], [1, "1 ms"], [1000, "1 s"]].forEach(([v, t]) => { svg.append(make("line", { x1: X(v), x2: X(v), y1: 26, y2: 236, class: "grid" })); T(X(v), 254, t, { "text-anchor": "middle" }); }); svg.append(make("line", { x1: X(200), x2: X(200), y1: 20, y2: 236, stroke: C.good, "stroke-width": 2, "stroke-dasharray": "6 4" })); T(X(200) - 5, 16, "a person starts to notice: 0.2 s", { "text-anchor": "end" });
        places.forEach(([p, ms, u], i) => { const y = 34 + i * 70; T(10, y + 18, p, { class: "big" }); T(10, y + 35, u); [["graph", n], ["lists", 2]].forEach(([k, r], j) => { const t = r * ms, yy = y + j * 27; R(X(.0001), yy, Math.max(4, X(t) - X(.0001)), 20, t > 200 ? C.bad : C.work, k === "graph" ? .9 : .5); T(184, yy + 14, k, { "text-anchor": "end" }); T(X(t) + 8, yy + 14, `${r} ${r === 1 ? "trip" : "trips"}, ${time(t)}`, { class: "ink2 halo" }); }); });
        const g = n * 100; say.innerHTML = g > 1000 ? `<b>In cloud storage, the graph waits ${time(g)}; lists wait 0.2 s.</b> A walk can't know its next stop before it arrives. Lists fetch their table of centres, then all chosen lists at once.` : `<b>Fetching ${model.get("wide")} at a time cuts the graph to ${n} trips.</b> Great on an SSD. In cloud storage, two trips are still hard to beat.`; };
      return listen(model, ["hops", "wide"], draw);
    } };
    """
    )
    _css = BASE_CSS
    hops = traitlets.Int(100).tag(sync=True)
    wide = traitlets.Int(1).tag(sync=True)


@app.class_definition(hide_code=True)
class Shrink(anywidget.AnyWidget):
    """Measured: keep fewer bits per number, shortlist with them, then decide with the full vectors."""

    _esm = (
        BASE
        + r"""
    const RUNS = {"int8":[0.985,1.0,1.0,1.0,1.0,1.0],"bit1":[0.5497,0.7247,0.891,0.9503,0.981,0.997],"dims128":[0.4875,0.645,0.7975,0.8875,0.935,0.9775]}, SAMPLE = [0.38,-0.08,0.82,0.11,-0.23,0.62,-0.19,-0.2,0.62,0.08,-0.32,-0.53,0.12,0.07,-0.26,0.25,-0.63,-0.24,0.22,-0.54,0.83,0.41,-0.36,-0.16,-0.21,0.19,0.07,-0.01,0.03,-0.43,1.0,-0.12], SIZES = [10, 20, 50, 100, 200, 500];
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 290" }), say = div("say"); const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const KIND = [["int8", "8 bits per number", 512, "4×"], ["bit1", "1 bit per number", 64, "32×"], ["dims128", "Only the first 128 numbers", 512, "4×"]], tabs = KIND.map(([k, t]) => { const b = button(t, () => set("kind", k)); bar.append(b); return [k, b]; }), [kn, show] = knobs(model, [["pick", "Shortlist to re-check", 0, 5, 1, v => SIZES[v]]]); box.append(bar, kn, svg, say); el.append(box);
      const X = i => 60 + i * 76, Y = v => 262 - (v - .4) * 225;
      const draw = () => { show(); const kind = model.get("kind"), K = KIND.find(x => x[0] === kind), p = model.get("pick"), d = RUNS[kind]; tabs.forEach(([k, b]) => b.setAttribute("aria-pressed", k === kind)); svg.replaceChildren(); T(16, 16, "The first 32 of 512 numbers in one vector", { class: "big" }); SAMPLE.forEach((v, i) => { const q = kind === "bit1" ? (v > 0 ? .55 : -.55) : kind === "int8" ? Math.round(v * 40) / 40 : v; R(16 + i * 14.5, q > 0 ? 58 - q * 32 : 58, 11, Math.abs(q) * 32, kind === "bit1" ? (v > 0 ? C.work : C.ask) : C.work, .85); }); T(16, 102, kind === "dims128" ? "…kept up to number 128, the other 384 dropped for the shortlist" : kind === "bit1" ? "…only above or below average is kept" : "…rounded to 256 steps: no visible change");
        T(520, 16, "Size per vector", { class: "big" }); R(520, 28, 200, 16, C.old, .5); T(520, 60, "full: 2,048 bytes"); R(520, 70, 200 * K[2] / 2048, 16, C.work); T(520, 102, `shortlist: ${K[2]} bytes (${K[3]} smaller)`); [.5, .75, 1].forEach(v => { svg.append(make("line", { x1: 50, x2: 460, y1: Y(v), y2: Y(v), class: "grid" })); T(44, Y(v) + 4, Math.round(100 * v) + "%", { "text-anchor": "end" }); }); Object.entries(RUNS).forEach(([k, r]) => svg.append(make("polyline", { points: path(r.map((v, i) => [X(i), Y(v)])), fill: "none", stroke: k === kind ? C.work : C.old, "stroke-width": k === kind ? 3 : 1.5, "stroke-opacity": k === kind ? 1 : .5 }))); d.forEach((v, i) => svg.append(make("circle", { cx: X(i), cy: Y(v), r: i === p ? 8 : 4, fill: v > .95 ? C.good : C.bad }))); SIZES.forEach((v, i) => T(X(i), 284, v, { "text-anchor": "middle" }));
        T(520, 150, "True top 10 found", { class: "big" }); T(520, 184, (100 * d[p]).toFixed(1) + "%", { style: `font-size:28px;font-weight:700;fill:${d[p] > .95 ? C.good : C.bad}` }); T(520, 212, `re-checked: ${SIZES[p]} of 99,000`); T(520, 232, "← shortlist size");
        say.innerHTML = p === 0 && kind === "bit1" ? "<b>Without a re-check, one bit per number loses almost half the answers.</b> Make the shortlist longer." : kind === "int8" ? "<b>Four times smaller, and almost nothing lost.</b> The safest first step." : kind === "bit1" ? (d[p] > .95 ? `<b>32 times smaller, ${(100 * d[p]).toFixed(1)}% found.</b> The crude copy only has to get the right photos onto the shortlist.` : "<b>Better.</b> The true answers are usually near the top, just not in the right order.") : "<b>This only works if the model was trained for it,</b> with the most important numbers first. This one was."; };
      return listen(model, ["kind", "pick"], draw);
    } };
    """
    )
    _css = BASE_CSS
    kind = traitlets.Unicode("bit1").tag(sync=True)
    pick = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Ladder(anywidget.AnyWidget):
    """Measured speed of one search as each trick is added."""

    _esm = (
        BASE
        + r"""
    const RUNG = [["Straight loop, every vector stored apart",130.6539,1.0,"The code everyone writes first: work out both lengths, divide, collect everything, sort everything."],["Work out lengths once, when saving",100.8426,1.0,"If every vector has length 1, the dot product alone gives the same ranking."],["Keep only the best 10",88.6894,1.0,"Sorting 99,000 scores to read 10 of them is a waste. A small heap holds the best so far."],["Vectors side by side in memory",60.91,1.0,"The processor fetches ahead when it reads from front to back. Hopping between places makes it wait."],["Eight numbers per instruction",18.7119,1.0,"Modern processors multiply 8 numbers at once (SIMD). It costs a few lines of code."],["Shortlist with 8 bits, re-check 100",6.6288,1.0,"A quarter of the bytes to read. Reading memory was the limit, not multiplying."],["Shortlist with 1 bit, re-check 200",1.338,0.981,"Now 32 times fewer bytes. This is the first trick that can miss an answer."],["Open only 32 of 320 lists",0.3115,0.951,"Only now do we look at less. Every earlier trick still helps inside the opened lists."]];
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 304" }), say = div("say"); const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const [kn, show] = knobs(model, [["rung", "Tricks switched on", 0, RUNG.length - 1, 1, v => v]]); box.append(kn, svg, say); el.append(box); const X = q => 262 + Math.log10(q / 5) * 112;
      const draw = () => { show(); const n = model.get("rung"); svg.replaceChildren(); [10, 100, 1000].forEach(v => { svg.append(make("line", { x1: X(v), x2: X(v), y1: 26, y2: 296, class: "grid" })); T(X(v), 18, v.toLocaleString("en"), { "text-anchor": "middle" }); }); T(8, 18, "Searches per second, one core →", { class: "big" });
        RUNG.forEach(([t, ms, rec], i) => { const y = 30 + i * 34, on = i <= n, q = 1000 / ms, g = make("g", { role: "button", tabindex: 0, "aria-label": t, style: "cursor:pointer" }); g.append(make("rect", { x: 0, y, width: 740, height: 32, fill: C.work, "fill-opacity": i === n ? .12 : 0, rx: 4 }), make("text", { x: 8, y: y + 20, class: on ? "ink2" : "", style: `font-weight:${i === n ? 700 : 500};opacity:${on ? 1 : .55}` }, `${i ? "+ " : ""}${t}`)); if (on) g.append(make("rect", { x: X(5), y: y + 7, width: Math.max(4, X(q) - X(5)), height: 18, rx: 4, fill: C.work }), make("text", { x: X(q) + 7, y: y + 20, class: "ink2 halo", style: "font-weight:600" }, `${Math.round(q).toLocaleString("en")}${rec < .9995 ? `, ${(100 * rec).toFixed(0)}% found` : ""}`)); g.addEventListener("click", () => set("rung", i)); g.addEventListener("keydown", e => { if (e.key === "Enter") set("rung", i); }); svg.append(g); });
        const [t, ms, , why] = RUNG[n]; say.innerHTML = `<b>${ms < 1 ? ms.toFixed(2) : ms.toFixed(ms < 10 ? 1 : 0)} ms per search${n ? `, ${(RUNG[0][1] / ms).toFixed(ms > 60 ? 1 : 0)} times faster than the start` : ""}.</b> ${why}`; };
      return listen(model, ["rung"], draw);
    } };
    """
    )
    _css = BASE_CSS
    rung = traitlets.Int(2).tag(sync=True)


@app.class_definition(hide_code=True)
class Fan(anywidget.AnyWidget):
    """Split a collection over machines, and copy the splits."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 262" }), say = div("say"); const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const tabs = [["lists", "Lists"], ["graph", "Graph"]].map(([k, t]) => { const b = button(t, () => set("way", k)); bar.append(b); return [k, b]; }), [kn, show] = knobs(model, [["split", "Split into", 1, 16, 1, v => v], ["copies", "Copies of each part", 1, 6, 1, v => v], ["slow", "A machine is slow", 0, 5, 1, v => v + "%"]]); box.append(bar, kn, svg, say); el.append(box);
      const draw = () => { show(); const S = model.get("split"), K = model.get("copies"), p = model.get("slow") / 100, graph = model.get("way") === "graph", N = 1e8; tabs.forEach(([k, b]) => b.setAttribute("aria-pressed", k === model.get("way"))); svg.replaceChildren(); const part = graph ? Math.log(N / S) / Math.log(N) : 1 / S, cap = K / part, tail = 1 - (1 - p) ** S; T(8, 18, `${S * K} ${S * K === 1 ? "machine" : "machines"}, each holding ${S === 1 ? "everything" : `1/${S} of the data`}`, { class: "big" }); const cw = 420 / 16, hot = c => (c * 7 + 2) % K;
        for (let s = 0; s < S; s++) for (let r = 0; r < K; r++) { const on = r === hot(s); R(8 + s * cw, 40 + r * 32, cw - 4, 26, on ? C.work : C.old, on ? .9 : .25); if (on && part < 1) R(8 + s * cw, 40 + r * 32 + 26 * (1 - part), cw - 4, 26 * part, C.ask, .9); } T(8, 246, "one search asks one copy of every part; gold: its share of the work there");
        [["Time to search one part", part, `${(100 * part).toFixed(0)}% of before`, C.work], ["Searches per second", cap / 96, `${cap.toFixed(1)}× one machine`, C.good], ["Chance that some part is slow", tail, `${(100 * tail).toFixed(0)}%`, C.bad]].forEach(([t, v, u, c], i) => { const y = 40 + i * 66; T(470, y, t, { class: "big" }); R(470, y + 9, 250, 14, C.old, .2); R(470, y + 9, 250 * Math.min(1, v), 14, c); T(470, y + 38, u, { class: "ink2" }); });
        say.innerHTML = S === 1 ? (K === 1 ? "<b>One machine.</b> Split it, copy it, and compare lists with a graph." : `<b>Copies multiply the traffic you can take</b> and survive a broken machine. One search gets no faster.`) : graph ? `<b>Splitting a graph ${S} ways hardly shortens a search:</b> a walk through 1/${S} of the photos needs almost as many steps. Split a graph only when it doesn't fit.` : tail > .2 ? `<b>Each part is ${S} times quicker, but every search waits for the slowest part.</b> With ${S} parts, ${(100 * tail).toFixed(0)}% of searches meet a slow machine.` : `<b>Lists split well:</b> each machine opens 1/${S} of the work, so both speed and traffic improve.`; };
      return listen(model, ["way", "split", "copies", "slow"], draw);
    } };
    """
    )
    _css = BASE_CSS
    way = traitlets.Unicode("lists").tag(sync=True)
    split = traitlets.Int(4).tag(sync=True)
    copies = traitlets.Int(2).tag(sync=True)
    slow = traitlets.Int(1).tag(sync=True)


@app.class_definition(hide_code=True)
class Blueprint(anywidget.AnyWidget):
    """One sample architecture for each job. Click a part to see why it is there."""

    _esm = (
        BASE
        + r"""
    const PLANS = [["Everything on the phone, in one file, without an index.",{"app":[0,1,"Photo app","your search","The database runs <b>inside</b> the app. No network, no login, and it works in a tunnel."],"model":[1,1,"Small model","photo → vector","The same model must turn photos and searches into vectors. Store its name: vectors from two models can't be compared."],"scan":[2,2,"Check all","4 ms, always right","With 20,000 photos, an index would save time nobody notices, and cost battery to build."],"vec":[3,2,"Vectors","8 bits: 10 MB","One block of memory, read from front to back. Processors love that."],"file":[3,0,"SQLite file","photos, dates, log","A borrowed database handles saving, power cuts and the date filter. Don't rebuild that."]},"w app model;w model file;w file vec;r app model;r model scan;r scan vec"],["Millions of tiny diaries. The user is the address, so no index is needed.",{"app":[0,1,"Assistant","reads and writes","It writes a fact now and needs it in the next sentence."],"route":[1,1,"Router","user → machine","Each user lives on one machine. A search asks that machine only, and opens only that user's facts."],"log":[2,0,"Log","safe at once","The answer \"saved\" is sent when the log has it. Nothing is forgotten in a power cut."],"part":[3,1,"One user's facts","2,000 vectors, 4 MB","Few enough to check all: exact, and new facts are found at once."],"rank":[2,2,"Rank","near + recent + valid","\"I eat fish again\" must beat \"I'm vegetarian\". Likeness alone can't tell which is current, so facts carry dates."],"cold":[4,1,"Cloud storage","sleeping users","Most users are away. Load a diary when its owner shows up."]},"w app route;w route log;w log part;r route rank;r rank part;c part cold"],["Two searches side by side, then a careful second look.",{"docs":[0,0,"Manuals","changed at night","Texts are cut into passages, each with its title and product. New vectors may take until morning."],"ask":[0,2,"Question","“error TS-999?”","It mixes meaning (\"doesn't start\") with exact codes (\"TS-999\")."],"split":[1,2,"Planner","filters first","It filters <b>before</b> searching, so nobody is shown a passage they may not read."],"vec":[2,1,"Vector lists","1 bit in memory","Finds passages with the same meaning in other words. 5 million × 128 bytes: only 640 MB."],"word":[2,2,"Word index","exact terms","Vectors blur codes and names. A word index finds \"TS-999\" exactly."],"fuse":[3,2,"Merge + re-rank","50 → 5 passages","Merges both rankings, then a slower model reads the best 50 carefully. There is time: the limit is 200 ms."],"ssd":[3,1,"SSD","full vectors, texts","Only the shortlist is read from here."],"llm":[4,2,"Language model","writes the answer","It answers from the five passages, with links to them."]},"w docs vec;w docs word;r ask split;r split vec;r split word;r vec ssd;r ssd fuse;r word fuse;r fuse llm"],["A graph in memory, and a planner that watches the filter.",{"shop":[0,0,"Shop","new prints, prices","Prices and stock change every second. The pictures don't."],"ask":[0,2,"Shopper","“more like this”","2,000 searches per second, 50 ms each."],"log":[1,0,"Log + buffer","findable in seconds","New prints wait in a small buffer that every search also checks."],"plan":[1,2,"Planner","how many pass?","Few prints pass: check them all. Many: walk the graph. It decides for each search."],"attr":[2,1,"Price, stock","changed in place","Kept <b>outside</b> the index, so a new price never touches the graph."],"graph":[3,2,"Graph","8 bits, 13 GB","Fewest distances per search. 20 million prints fit in one machine's memory."],"copy":[4,2,"Copies","2 or more","Copies share the traffic, and one may fail."],"seal":[3,0,"Sealed segments","merged at night","Deleted prints wear a graph out. Rebuilding in the background repairs it."]},"w shop log;w shop attr;w log seal;w seal graph;r ask plan;r plan attr;r plan graph;c graph copy"],["Built elsewhere, copied out, thrown away.",{"train":[0,0,"Training","new vectors daily","Each new model moves <b>all</b> vectors, so the whole index is replaced."],"build":[1,0,"Builder","separate machines","Building keeps every processor busy. On the search machines, that would make searches wait."],"file":[2,0,"Index file","never changed","A finished file is easy to copy, test and roll back."],"ask":[0,2,"Feed","50,000 per second","Every scroll is a search. 10 ms, no more."],"graph":[2,2,"Graph copies","8 bits, all in memory","Every machine holds everything, so a search asks just one. More traffic? More copies."],"rank":[3,2,"Ranking model","500 → 20 photos","The database only proposes. A second model decides, so a missed photo hardly matters."],"new":[3,0,"Fresh photos","last few minutes","A small extra collection, checked completely, until the next build."]},"w train build;w build file;w file graph;r ask graph;r graph rank;r new rank"],["Cheap storage holds everything. Memory holds only a crude copy.",{"up":[0,0,"Uploads","70 million a day","Collected and added in large batches at night."],"group":[1,0,"Sort into lists","split when too long","Lists can grow and split one at a time. A graph over 5 billion photos would need 800 GB for its links alone."],"cloud":[3,0,"Cloud storage","full vectors, 10 TB","Cheap, and copies are someone else's work. Each trip costs about 100 ms, so make few."],"ask":[0,2,"Copy check","5 per second","\"Have we seen this picture?\" Two seconds are fine."],"centre":[1,2,"Centres","70,000 in memory","Picks the lists to open, without any trip."],"bits":[2,2,"1-bit copies","320 GB, 2 machines","32 times smaller than the full vectors. Gives a shortlist of 200."],"check":[3,2,"Exact check","one trip, all at once","Fetches the 200 full vectors together: one wait, not 200."]},"w up group;w group cloud;w group bits;r ask centre;r centre bits;r bits check;r check cloud"]];
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 286" }), say = div("say"); const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const tabs = PLANS.map((_, i) => { const b = button(JOBS[i].name, () => { model.set("part", ""); set("job", i); }); bar.append(b); return b; }); box.append(bar, svg, say); el.append(box); const P = ([c, r]) => [6 + c * 150, 40 + r * 82], BW = 128, BH = 52;
      const draw = () => { const k = model.get("job"), [what, parts, lines] = PLANS[k], pick = model.get("part"); tabs.forEach((b, i) => b.setAttribute("aria-pressed", i === k)); svg.replaceChildren(); T(6, 18, what, { class: "big" }); const twin = {};
        lines.split(";").forEach(l => { const [t, a, b] = l.split(" "), [ax, ay] = P(parts[a]), [bx, by] = P(parts[b]), c = { w: C.fresh, r: C.work, c: C.old }[t], key = a + b; twin[key] = (twin[key] || 0) + 1; const s = lines.includes("w " + a + " " + b) && lines.includes("r " + a + " " + b) ? (t === "w" ? -7 : 7) : 0; let p; if (ax === bx) p = [ax + BW / 2, by > ay ? ay + BH : ay, bx + BW / 2, by > ay ? by - 3 : by + BH + 3]; else if (ay === by) p = [ax + BW, ay + BH / 2 + s, bx - 3, by + BH / 2 + s]; else { const down = by > ay; p = [ax + BW - 14, down ? ay + BH : ay, bx + 14, down ? by - 3 : by + BH + 3]; if (bx - ax > 160) p = [ax + BW, ay + BH / 2 + (down ? 12 : -12), bx - 3, by + BH / 2 + (down ? -12 : 12)]; } arrow(svg, ...p, c, 2); });
        Object.entries(parts).forEach(([id, [c, r, t, u]]) => { const [x, y] = P([c, r]), on = id === pick, g = make("g", { role: "button", tabindex: 0, "aria-label": t, style: "cursor:pointer" }); g.append(make("rect", { x, y, width: BW, height: BH, rx: 7, style: "fill:light-dark(#fff,#181c1a)" }), make("rect", { x, y, width: BW, height: BH, rx: 7, fill: on ? C.ask : C.old, "fill-opacity": on ? .25 : .1, stroke: on ? C.ask : C.old, "stroke-width": on ? 3 : 1.5 }), make("text", { x: x + BW / 2, y: y + 22, "text-anchor": "middle", class: "ink2", style: "font-weight:700;font-size:12.5px" }, t), make("text", { x: x + BW / 2, y: y + 39, "text-anchor": "middle", style: "font-size:11px" }, u)); const go = () => set("part", id); g.addEventListener("click", go); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } }); svg.append(g); });
        [[C.fresh, "saving"], [C.work, "searching"], [C.old, "moving copies"]].forEach(([c, t], i) => { if (i === 2 && !/(^|;)c /.test(lines)) return; svg.append(make("line", { x1: 420 + i * 95, x2: 440 + i * 95, y1: 272, y2: 272, stroke: c, "stroke-width": 3 })); T(445 + i * 95, 276, t); }); say.innerHTML = pick && parts[pick] ? `<b>${parts[pick][2]}.</b> ${parts[pick][4]}` : "Click any part to see why it is there."; };
      return listen(model, ["job", "part"], draw);
    } };
    """
    )
    _css = BASE_CSS
    job = traitlets.Int(2).tag(sync=True)
    part = traitlets.Unicode("word").tag(sync=True)


@app.class_definition(hide_code=True)
class Planner(anywidget.AnyWidget):
    """Design a database for each job and see what limits it."""

    _esm = (
        BASE
        + r"""
    // A rough planner. Speeds and found shares come from our measurements; larger sizes are estimates.
    const plan = (j, way, bits, full, S, K) => {
      const B = j.d * bits / 8, n = j.n, root = Math.sqrt(n), extra = way === "graph" ? 160 : 4, recheck = bits < 32 ? .15 : 0;
      const scan = m => m * B / SPEED * 1000, walk = m => 1680 * Math.max(.3, Math.log(m) / Math.log(99000)) * (.00025 + B / SPEED * 1000), lists = m => (root * j.d * 4 + 32 * root * B) / SPEED * 1000 * m / n;
      const m = j.own ? n : n / S, work = { scan, graph: walk, lists }[way](m) + recheck, trip = bits < 32 ? { memory: 0, ssd: .2, cloud: 100 }[full] : 0;
      const busy = j.qps / (j.own ? S * K : K) * work / 1000 / 16, wait = (work + 1) / Math.max(.02, 1 - busy) + trip, found = { scan: 1, graph: .975, lists: .966 }[way] * (bits === 1 ? .98 : 1);
      const memory = j.all / S * (B + extra + (bits < 32 && full === "memory" ? j.d * 4 : 0));
      return { memory, busy, wait, found, machines: S * K, ok: [memory <= 256e9, wait <= j.ms && busy < 1, busy <= .7, found >= j.need] };
    };
    const fewest = j => { let b = null; for (const w of ["scan", "lists", "graph"]) for (const q of [32, 8, 1]) for (const f of ["memory", "ssd", "cloud"]) for (let S = 1; S <= 16; S++) for (let K = 1; K <= 16; K++) if (!b || S * K < b.machines) { const p = plan(j, w, q, f, S, K); if (p.ok.every(Boolean)) b = { ...p, at: [w, q, f, S, K] }; } return b; };

    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 218" }), say = div("say"); const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const G = [["Job", "job", JOBS.slice(1).map((j, i) => [i + 1, j.name])], ["Index", "way", [["scan", "check all"], ["lists", "lists"], ["graph", "graph"]]], ["Bits per number", "bits", [[32, "32"], [8, "8 + re-check"], [1, "1 + re-check"]]], ["Full vectors", "full", [["memory", "memory"], ["ssd", "SSD"], ["cloud", "cloud storage"]]]], btn = G.flatMap(([t, k, L]) => { const bar = div("bar"), s = document.createElement("span"); s.textContent = t; s.style.minWidth = "108px"; bar.append(s); box.append(bar); return L.map(([v, u]) => { const b = button(u, () => set(k, v)); bar.append(b); return [k, v, b]; }); });
      const [kn, show] = knobs(model, [["split", "Split into", 1, 16, 1, v => v], ["copies", "Copies", 1, 16, 1, v => v]]); box.append(kn, svg, say); el.append(box); const best = JOBS.map((j, i) => i ? fewest(j) : null);
      const draw = () => { show(); const g = k => model.get(k), j = JOBS[g("job")], p = plan(j, g("way"), g("bits"), g("full"), g("split"), g("copies")); btn.forEach(([k, v, b]) => { b.setAttribute("aria-pressed", g(k) === v); if (k === "full") b.disabled = g("bits") === 32; }); svg.replaceChildren(); const pc = v => v > 9.99 ? "over 999%" : Math.round(100 * v) + "%";
        [["Memory per machine", p.memory / 256e9, bytes(p.memory), "256 GB"], ["Time per search", p.wait / j.ms, p.busy >= 1 ? "endless queue" : time(p.wait), time(j.ms)], ["Processors busy", p.busy / .7, pc(p.busy), "70%"], ["True answers found", p.found / j.need, (100 * p.found).toFixed(1) + "%", Math.round(100 * j.need) + "%"]].forEach(([t, v, a, lim], i) => { const y = 12 + i * 42, ok = p.ok[i]; T(8, y + 18, t, { class: "ink2", style: "font-weight:600" }); const wide = i === 3 ? 300 * p.found / 1 : 300 * Math.min(1.25, v) * .8, mark = i === 3 ? 300 * j.need : 240; R(160, y + 4, 300, 20, C.old, .13); R(160, y + 4, wide, 20, ok ? C.good : C.bad, .9); svg.append(make("line", { x1: 160 + mark, x2: 160 + mark, y1: y - 1, y2: y + 29, class: "ink" })); T(474, y + 18, `${ok ? "✓" : "✗"} ${a}`, { class: "ink2", style: "font-weight:700" }); T(600, y + 18, `${i === 3 ? "at least" : "at most"} ${lim}`); });
        const all = p.ok.every(Boolean), b = best[g("job")]; T(8, 202, `${p.machines} ${p.machines === 1 ? "machine" : "machines"}`, { style: "font-size:20px;font-weight:700", class: "big" }); T(160, 202, `${j.name}: ${count(j.all)} vectors of ${j.d} numbers, ${j.qps.toLocaleString("en")} searches per second`);
        const why = ["<b>It doesn't fit in memory.</b> Store fewer bits, move the full vectors out, or split.", p.busy >= 1 ? "<b>More searches arrive than the machines can handle.</b> Make each search cheaper, or add copies." : g("bits") < 32 && g("full") === "cloud" && j.ms <= 100 ? "<b>Too slow: a single trip to cloud storage takes 100 ms.</b>" : "<b>Too slow.</b> Look at less, or split the work.", "<b>Too busy.</b> Any small rush would build a queue. Make each search cheaper, or add copies.", "<b>Too many answers missed.</b> Use more bits, or an index that misses less."]; say.innerHTML = all ? (p.machines <= b.machines ? `<b>It works, and nobody can do it with fewer machines</b> in this model. In real life, add a copy in case one breaks.` : `<b>It works.</b> But ${b.machines} ${b.machines === 1 ? "machine" : "machines"} would be enough. Can you find the design?`) : why[p.ok.indexOf(false)]; };
      return listen(model, ["job", "way", "bits", "full", "split", "copies"], draw);
    } };
    """
    )
    _css = BASE_CSS
    job = traitlets.Int(4).tag(sync=True)
    way = traitlets.Unicode("lists").tag(sync=True)
    bits = traitlets.Int(8).tag(sync=True)
    full = traitlets.Unicode("ssd").tag(sync=True)
    split = traitlets.Int(1).tag(sync=True)
    copies = traitlets.Int(4).tag(sync=True)


@app.class_definition(hide_code=True)
class Layers(anywidget.AnyWidget):
    """Build a layered graph photo by photo, one step of the recipe at a time."""

    _esm = (
        BASE
        + MAP
        + LAYERED
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 432" }), say = div("say"), MOST = 160; const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const jump = d => { model.set("step", 0); set("n", clamp(model.get("n") + d, 1, MOST)); }, next = button("Next step", () => model.get("step") < 4 ? set("step", model.get("step") + 1) : jump(1)), one = button("Next photo", () => jump(1)), many = button("Add 20 photos", () => jump(20)); bar.append(next, one, many, button("Start over", () => { model.set("step", 0); set("n", 1); }));
      const [kn, show] = knobs(model, [["links", "Links per photo, M", 2, 6, 1, v => v]]); box.append(bar, kn, svg, say); el.append(box);
      const NAME = ["Draw its top layer", "Walk down", "Search widely", "Choose links", "Trim the crowded"], base = [330, 226, 122, 18], P = (i, l) => [22 + PHOTOS[i][0] * .8 + (300 - PHOTOS[i][1]) * .28, base[l] + PHOTOS[i][1] * .29];
      const draw = () => { show(); const n = model.get("n"), m = model.get("links"), s = model.get("step"), { G, before, last, high, entry } = layered(n, m), p = last.photo, live = s < 3 ? before : G; svg.replaceChildren(); many.disabled = one.disabled = n >= MOST; next.disabled = n >= MOST && s === 4;
        const L = (a, b, l, c, wd, o = 1, dash = "") => { const [x1, y1] = P(a, l), [x2, y2] = P(b, l); svg.append(make("line", { x1, y1, x2, y2, stroke: c, "stroke-width": wd, "stroke-opacity": o, "stroke-dasharray": dash })); }, dot = (i, l, c, r, o = 1) => { const [cx, cy] = P(i, l); svg.append(make("circle", { cx, cy, r, fill: c, "fill-opacity": o })); }, drop = (i, a, b, c) => { const [x1, y1] = P(i, a), [x2, y2] = P(i, b); svg.append(make("line", { x1, y1, x2, y2, stroke: c, "stroke-width": 2, "stroke-dasharray": "3 4" })); };
        for (let l = 0; l < 4; l++) { const inn = live.map((g, i) => i).filter(i => live[i].length > l && (s >= 3 || i !== p)), q = [[106, base[l]], [490, base[l]], [406, base[l] + 87], [22, base[l] + 87]]; svg.append(make("polygon", { points: path(q), fill: C.old, "fill-opacity": .09, stroke: C.old, "stroke-opacity": .4 })); T(496, base[l] + 12, l ? `Layer ${l}` : "Ground: every photo", { class: "ink2", style: "font-weight:600" }); T(496, base[l] + 28, `${inn.length} ${inn.length === 1 ? "photo" : "photos"}`); inn.forEach(i => live[i][l].forEach(j => { if (i < j || !live[j][l].includes(i)) L(i, j, l, C.old, 1, .45); })); inn.forEach(i => dot(i, l, C.old, 3, .8)); }
        if (last.entry >= 0 && s >= 1) { let at = last.entry; last.down.forEach(d => { d.steps.forEach((i, k) => { if (k) L(d.steps[k - 1], i, d.layer, C.work, 3); dot(i, d.layer, C.work, 5); }); at = d.steps[d.steps.length - 1]; if (d.layer) drop(at, d.layer, d.layer - 1, C.work); });
          if (s >= 2) last.own.forEach(o => { if (s === 2) o.met.forEach(i => dot(i, o.layer, C.work, 3.5, .8)); if (s === 2) o.best.forEach(i => dot(i, o.layer, C.work, 5.5)); if (s >= 3) o.links.forEach(j => { L(p, j, o.layer, C.good, 3); dot(j, o.layer, C.good, 5); }); if (s === 3) o.no.forEach(([j]) => dot(j, o.layer, C.bad, 4)); if (s === 4) o.cut.forEach(([a, b]) => L(a, b, o.layer, C.bad, 2.5, 1, "5 4")); }); }
        for (let l = last.top; l > 0; l--) drop(p, l, l - 1, C.ask); for (let l = last.top; l >= 0; l--) dot(p, l, C.ask, 7);
        NAME.forEach((t, i) => { const y = 60 + i * 23; if (i === s) R(582, y - 14, 156, 20, C.work, .15); T(588, y, `${i + 1}. ${t}`, { class: i === s ? "ink2" : "", style: i === s ? "font-weight:700;font-size:12px" : "" }); });
        const cuts = last.own.reduce((a, o) => a + o.cut.length, 0), got = last.own[last.own.length - 1], k = 1 / m, first = last.entry < 0; say.innerHTML = [`<b>Photo ${n} (gold) ${last.top ? `reaches layer ${last.top}` : "stays on the ground"}.</b> Pure luck, not content: each layer up has a chance of 1 in ${m}.`, first ? "<b>It is the first photo,</b> so there is nothing to walk through." : last.down.length ? `<b>Start at the top${last.down[0].steps.length > 1 ? "" : ", already at the nearest photo there"}.</b> On each layer above its own, step to nearer photos until none is nearer, then go down.` : "<b>No layer above its own to walk through.</b> The search starts right there.", first ? "<b>Nothing to find yet.</b>" : `<b>Now look around properly</b> on ${last.own.length > 1 ? "each of its own layers" : "the ground"}, keeping the 12 nearest photos met (large blue dots), not just one.`, first ? "<b>No links yet.</b> Add the next photo." : `<b>Link to at most ${m} of them</b> (green). ${got.no.length ? "Red ones were skipped: another chosen photo is nearer to them. More on that below." : "None had to be skipped this time."}`, cuts ? `<b>${cuts} old ${cuts === 1 ? "link" : "links"} dropped</b> (red). A photo keeps at most ${m} links per layer, ${2 * m} on the ground, and chooses again when it has more.` : `<b>Nobody was crowded.</b> The limit is ${m} links per layer, ${2 * m} on the ground.`][s]; };
      return listen(model, ["n", "links", "step"], draw);
    } };
    """
    )
    _css = BASE_CSS
    n = traitlets.Int(148).tag(sync=True)
    links = traitlets.Int(3).tag(sync=True)
    step = traitlets.Int(1).tag(sync=True)


@app.class_definition(hide_code=True)
class Choose(anywidget.AnyWidget):
    """Two ways to choose links for a new photo: the nearest ones, or near ones in different directions."""

    _esm = (
        BASE
        + MAP
        + r"""
    const SPOTS = [[262, 118], [236, 150], [262, 176], [218, 112], [404, 92], [440, 126], [352, 232]];
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 284" }), say = div("say"), Q = [322, 140]; const set = (k, v) => { model.set(k, v); model.save_changes(); };const T = (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); svg.append(n); return n; }, R = (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); svg.append(n); return n; };
      const tabs = [[0, "Link to the nearest three"], [1, "Skip photos behind a chosen one"]].map(([v, t]) => { const b = button(t, () => set("rule", v)); bar.append(b); return [v, b]; }); box.append(bar, svg, say); el.append(box); const back = make("g"), grips = SPOTS.map((_, i) => { const c = make("circle", { r: 11, class: "handle", tabindex: 0, role: "slider", "aria-label": `Photo ${i + 1}` }), go = (x, y) => { const s = model.get("spots").map(a => [...a]); s[i] = [Math.round(clamp(x, 14, 500)), Math.round(clamp(y, 14, 270))]; set("spots", s); }; follow(svg, c, go); arrows(c, (dx, dy) => { const [x, y] = model.get("spots")[i]; go(x + 8 * dx, y - 8 * dy); }); return c; }); svg.append(back, ...grips);
      const draw = () => { const S = model.get("spots"), rule = model.get("rule"), order = S.map((p, i) => i).sort((a, b) => far(Q, S[a]) - far(Q, S[b])), out = [], no = new Map(); order.forEach(j => { if (out.length >= 3) return; const k = rule ? out.find(k => far(S[k], S[j]) < far(Q, S[j])) : undefined; if (k === undefined) out.push(j); else no.set(j, k); }); tabs.forEach(([v, b]) => b.setAttribute("aria-pressed", v === rule)); back.replaceChildren(); while (svg.lastChild !== grips[grips.length - 1]) svg.lastChild.remove();
        const line = (a, b, c, wd, dash = "") => back.append(make("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: c, "stroke-width": wd, "stroke-dasharray": dash })); out.forEach(j => line(Q, S[j], C.good, 4)); no.forEach((k, j) => line(S[j], S[k], C.bad, 2.5, "5 4")); back.append(make("circle", { cx: Q[0], cy: Q[1], r: 11, fill: C.ask })); order.forEach((j, r) => { grips[j].setAttribute("cx", S[j][0]); grips[j].setAttribute("cy", S[j][1]); grips[j].setAttribute("fill", out.includes(j) ? C.good : no.has(j) ? C.bad : C.old); svg.append(make("text", { x: S[j][0], y: S[j][1] + 4, "text-anchor": "middle", "pointer-events": "none", style: "fill:#fff;font-weight:700" }, r + 1)); });
        T(530, 24, "Checked from near to far", { class: "big" }); order.forEach((j, r) => { const y = 52 + r * 24; svg.append(make("circle", { cx: 538, cy: y - 4, r: 6, fill: out.includes(j) ? C.good : no.has(j) ? C.bad : C.old })); T(552, y, `${r + 1}: ${out.includes(j) ? "linked" : no.has(j) ? `skipped, nearer to ${order.indexOf(no.get(j)) + 1}` : "not needed, three links"}`, { class: "ink2" }); });
        const angle = out.map(j => Math.atan2(S[j][1] - Q[1], S[j][0] - Q[0])).sort((a, b) => a - b), gap = angle.length < 2 ? 6.3 : Math.max(...angle.map((a, i) => (i ? a - angle[i - 1] : a + 2 * Math.PI - angle[angle.length - 1]))); say.innerHTML = gap > 3.6 ? (rule ? "<b>All links still point one way,</b> because no photo on the other side is left to link to, or it hides behind a chosen one." : "<b>All three links point the same way.</b> A walk that arrives here can't leave towards the other side.") : rule ? "<b>Three links, different directions.</b> A skipped photo is still reachable: go to the chosen one first, which is nearer to it." : "<b>Here the nearest three happen to spread out.</b> In tight groups they don't."; };
      return listen(model, ["rule", "spots"], draw);
    } };
    """
    )
    _css = BASE_CSS
    rule = traitlets.Int(0).tag(sync=True)
    spots = traitlets.List(
        [[262, 118], [236, 150], [262, 176], [218, 112], [404, 92], [440, 126], [352, 232]]
    ).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Vector databases: choose, design, make fast

    A **vector database** finds things that are *alike*: photos like this one, texts that answer this question. A model turns each thing into a list of numbers, a **vector**, so that alike things get nearby vectors. The database finds the nearest ones.

    Our example is Pico, an invented photo company. It has **six jobs** for such a database, and no single design is right for all six.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Six jobs<br/>a few numbers each"] -->|"the numbers<br/>decide"| B["2. Design decisions<br/>index, filter, writes, place"]
        B -->|"choices<br/>combine into"| C["3. Six blueprints"]
        C -->|"show where<br/>the time goes"| D["4. Make it fast<br/>smaller, closer, fewer"]
        D -->|"limits shape<br/>the next design"| E["5. Design for speed<br/>split, copy, balance"]
        E -.->|"check against"| A
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: vectors as places": mo.md(r"""
            Two numbers give a place on a flat map: $(3, 1)$ is 3 to the right and 1 up. A vector with 512 numbers is a place too, on a map with 512 directions. Nobody can picture that, but distance works the same way. This page draws flat maps.
            """),
            "Optional refresher: distance and the dot product": mo.md(r"""
            The **distance** between $a$ and $b$ is $|a-b| = \sqrt{(a_1-b_1)^2 + (a_2-b_2)^2 + \dots}$

            The **dot product** multiplies matching numbers and adds up: $a \cdot b = a_1b_1 + a_2b_2 + \dots$ For vectors of length 1 it is largest when they point the same way, because

            $$|a-b|^2 = |a|^2 + |b|^2 - 2\,a \cdot b = 2 - 2\,a \cdot b.$$

            So the *smallest* distance and the *largest* dot product pick the same winner, and the dot product is quicker to compute.
            """),
            "Optional refresher: bits, bytes and waiting": mo.md(r"""
            A **bit** is 0 or 1; 8 bits are a **byte**. An ordinary number in a vector takes 32 bits, so 512 numbers take 2,048 bytes. **ms** is a thousandth of a second, **µs** a millionth. On this page's charts, each step along such an axis multiplies by 10 or more, so a small gap can be a large factor.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. Six jobs, a few numbers

    Before choosing a database, ask how much **one search** must consider and how long it may take. Try each job, then drag the dot. Grey dots are the other jobs.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Fit())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Two jobs are already finished: for the phone and the assistant's memory, checking everything is quick *and* never wrong. The assistant stores 400 million facts, but one search only concerns one user's 2,000.

    Each number decides something:

    | Ask | Because it decides |
    | :--- | :--- |
    | How many vectors does one search consider? | whether you need an index at all |
    | How long may it take? | memory, SSD or cloud storage |
    | How many searches per second? | how many copies you run |
    | How soon must new data be found? | how writes reach the index |
    | Which filters, and how strict? | what is checked first |
    | What does a missed answer cost? | how far you can compress |

    *Speed: one processor core read 10.8 billion bytes per second in our test. The jobs' numbers are invented.*
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. The design decisions

    Four jobs can't check everything. So decision one is **how to look at less**, and the price is that some answers may be missed.

    ### Decision 1: which index?

    **Lists** group the photos beforehand and open only the nearest groups. A **graph** links each photo to near ones and walks. Drag the gold dot.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Look())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    A flat map is kind to both. In 512 directions there are far more borders to miss. Measured on 99,000 real texts, one processor core:

    | | distances worked out | time | true top 10 found |
    | :--- | ---: | ---: | ---: |
    | Check everything | 99,000 | 18.7 ms | 100% |
    | Lists, 32 of 320 opened | 10,500 | 1.9 ms | 96.6% |
    | Graph | 1,700 | 0.75 ms | 97.5% |

    The graph looks at the least. But it took 84 s to build on one core, against 3 s for the lists on three, and every photo carries its links in memory.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Inside a graph: how it is built

    Who decides which photos are linked? The best-known recipe is [HNSW](https://arxiv.org/abs/1603.09320), a **layered** graph. The ground layer holds every photo. Each layer above holds fewer, so its links reach further, like motorways above side streets.

    A new photo arrives in five steps. Press **Next step** to follow one. (This small map stops at layer 3.)
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Layers())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    A *search* does the same without the linking: walk down from the top, look around widely on the ground, and return the nearest photos.

    Nobody plans the layers; each photo draws its own. Take a random number $U$ between 0 and 1 and compute the photo's top layer $\ell$ like this:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\ell = \lfloor -\ln U \,/\, \ln M \rfloor",
                "The recipe: M is the number of links per photo. The brackets mean: round down.",
            ),
            (
                r"\ell \ge j \iff -\ln U \ge j \ln M",
                "Reaching layer j or higher means the unrounded number is at least j.",
            ),
            (r"\iff U \le M^{-j}", "Undo the logarithm: U must be a small number."),
            (
                r"P(\ell \ge j) = M^{-j}",
                "U is spread evenly, so this is its chance. With M = 16: 1 in 16, then 1 in 256.",
            ),
            (
                r"N \cdot M^{-j} = 1 \iff j = \log_M N",
                "About one photo is left at this height. So layers grow very slowly with N.",
            ),
            (
                r"1 + \frac{1}{M} + \frac{1}{M^2} + \dots = \frac{M}{M-1}",
                "Places per photo over all layers. With M = 16: 1.07, so layers are nearly free.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Which links to keep

    Step 4 hides the cleverest rule. Compare both ways to choose three links for the gold photo. The other photos can be dragged.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Choose())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The rule: go from near to far, and **skip a photo that is nearer to an already chosen one than to you**. It keeps links in different directions, and so keeps groups connected.

    Do layers and this rule pay off? We built each version with 99,000 vectors and M = 16. Each search kept its 40 best photos while walking:

    | | 512 numbers, real texts | 10 numbers, 100 tight groups |
    | :--- | ---: | ---: |
    | Layers + the rule | 93.6% found, 820 distances | **99.6%** found, 360 distances |
    | No layers + the rule | 94.0% found, 830 distances | 75% found, 470 distances |
    | Layers + simply the nearest | 91.6% found, 740 distances | 78% found, 390 distances |

    On tight groups you need both. But for the texts, **the layers hardly matter**. A [2025 study](https://arxiv.org/abs/2412.01940) found the same on many high-dimensional collections: some photos become natural hubs that everyone links to, and they seem to do the motorways' job. DiskANN has a single layer too, and so has the graph in our other measurements.

    Three numbers to set:

    | Setting | Higher means | Usual start |
    | :--- | :--- | :--- |
    | Links per photo, `M` | more found, more memory, slower building | 16 |
    | Width while building | better links, slower building | 100 |
    | Width while searching | more found, slower searches | 50, then measure |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("The whole recipe in Python, with the same five steps:"),
            mo.ui.tabs(
                {
                    "Add a photo": mo.md(
                        f"```python\n{part('    def add(', '    def search(', GRAPH_CODE)}\n```"
                    ),
                    "Walk a layer": mo.md(
                        f"```python\n{part('    def _search_layer', '    def _choose', GRAPH_CODE)}\n```"
                    ),
                    "Choose links": mo.md(
                        f"```python\n{part('    def _choose', '    def add(', GRAPH_CODE)}\n```"
                    ),
                    "Draw a layer": mo.md(
                        f"```python\n{part('    def _draw_top_layer', '    def _search_layer', GRAPH_CODE)}\n```"
                    ),
                    "Search": mo.md(
                        f"```python\n{part('    def search(', 'if __name__', GRAPH_CODE)}\n```"
                    ),
                }
            ),
            mo.download(GRAPH_CODE.encode(), filename="hnsw.py", label="Download hnsw.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Decision 2: what happens to a filter?

    "Photos like this, *but only Ann's*." It sounds harmless, and it is where many databases quietly return bad answers. Make the filter stricter and compare the four ways.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Sieve())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Why does filtering *afterwards* fail, and when is filtering *first* better? Say a share $s$ of $N$ photos passes, independent of what they show, and we want $k$ results.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\text{expected survivors} = s \cdot m",
                "Search first and collect m photos: on average a share s of them passes the filter.",
            ),
            (
                r"s \cdot m \ge k \;\Rightarrow\; m \ge k/s",
                "To keep k of them on average, collect at least k/s.",
            ),
            (
                r"\text{filter first: check } s \cdot N",
                "The other way round: check every photo that passes. There are sN of them.",
            ),
            (
                r"s N < k/s \iff s < \sqrt{k/N}",
                "Filtering first needs fewer photos when the filter is stricter than this.",
            ),
            (
                r"N = 10^6,\; k = 10:\; s < 0.3\,\%",
                "For a million photos: below about 3,000 matches, just check them all.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The real texts show the same picture (true top 10 found, and time):

    | filter lets pass | search, then filter | filter while walking | jump over the others | filter, then check all |
    | ---: | ---: | ---: | ---: | ---: |
    | 50% | 98%, 0.8 ms | 99%, 1.5 ms | 99%, 4.2 ms | 100%, 11 ms |
    | 10% | **87%**, 0.9 ms | 99.7%, 5.7 ms | 99%, 2.1 ms | 100%, 3.2 ms |
    | 1% | **11%**, 0.7 ms | 100%, 26 ms | 94%, 1.1 ms | **100%, 0.1 ms** |

    No column wins everywhere, so good databases have a **planner** that estimates the matches and picks a way for each search. [Qdrant](https://github.com/qdrant/qdrant) checks all matches when they fill less than about 10 MB, by default. At our measured speed that takes 1 ms, about as long as a graph walk. Jumping over rejected photos is the idea of [ACORN](https://arxiv.org/abs/2403.04871).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Decision 3: how do new photos get in?

    An index is slow to change, but a saved photo should be safe and findable at once. Most databases use three stages. Save a few photos, then switch off a protection and pull the plug.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Seal())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Sealed segments never change, so searches can read them while others write. The price is that a search asks several segments, and merging costs work in the background. [SPFresh](https://arxiv.org/abs/2410.14452) goes another way: it updates lists in place and splits those that grow too long.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Decision 4: where does the data live?

    Cloud storage is cheap, SSDs cost more, memory costs most. What matters is how many **trips** a search makes, one after the other.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Trips())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So the place picks the index: **graphs for memory and SSD, lists for cloud storage**. [DiskANN](https://suhasjs.github.io/files/diskann_neurips19.pdf) made graphs work on an SSD by fetching several stops at once: a billion vectors on one machine with 64 GB of memory, in under 3 ms. [SPANN](https://arxiv.org/abs/2111.08566) did it with lists. *Trip times here are typical values; real ones vary a lot.*
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### All decisions, all jobs

    | | Phone search | Assistant memory | Help desk | Print shop | Photo feed | Copy finder |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | **Runs as** | part of the app | servers, split by user | one server | copied servers | copied servers | split servers |
    | **Index** | none | none | lists + words | graph | graph | lists |
    | **Bits** | 8 | 32 | 1, re-check | 8, re-check | 8 | 1, re-check |
    | **Full vectors** | file | memory, cloud | SSD | SSD | not needed | cloud |
    | **Filter** | first | by address | first | planner decides | while walking | none |
    | **New data** | at once | log, at once | nightly | log + buffer | rebuilt | nightly batch |
    | **Decided by** | no network | privacy, freshness | exact words, access | strict filters | traffic | cost |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. Six blueprints

    The decisions of section 2 now become machines and arrows. Choose a job, then click parts to see why each is there.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Blueprint())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Look for what repeats: a **log** before anything else, a **small copy in memory** in front of a **large copy on something cheaper**, and a **second look** at a shortlist.

    ### Try it: merge two rankings

    The help desk asks a vector index *and* a word index. Their scores can't be compared, but their **ranks** can. Give each text $\frac{1}{60 + \text{rank}}$ points per list, with ranks starting at 1, and sort by the total. This is called *reciprocal rank fusion*.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        value=dedent(
            """
            def fuse(lists):
                # lists: rankings, best first, such as [["a", "b"], ["b", "c"]]
                points = {}
                for ranking in lists:
                    for rank, text in enumerate(ranking, start=1):
                        points[text] = 1 / (60 + rank)  # something is missing here
                return sorted(points, key=points.get, reverse=True)
            """
        ).strip(),
        language="python",
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _cases = [
        (
            "found by both beats first in one",
            [["a", "b", "c"], ["d", "b", "e"]],
            ["b", "a", "d", "c", "e"],
        ),
        ("one list keeps its order", [["x", "y", "z"]], ["x", "y", "z"]),
        ("three lists", [["p", "q"], ["q", "p"], ["q"]], ["q", "p"]),
        ("nothing found", [[], []], []),
    ]
    try:
        _got = run_reader_code(editor.value, "fuse", [(lists,) for _, lists, _ in _cases])
        _rows = [
            f"- {'✅' if got == want else '❌'} {name}: got `{got}`, expected `{want}`"
            for (name, _, want), got in zip(_cases, _got, strict=True)
        ]
        _done = all(got == want for (_, _, want), got in zip(_cases, _got, strict=True))
        _text = "\n".join(_rows) + (
            "\n\n**Correct.** A text that both searches like beats one that only one of them loves."
            if _done
            else "\n\nHint: a text that appears in two lists should collect points from both."
        )
    except Exception as error:  # noqa: BLE001
        _text = f"❌ {type(error).__name__}: {error}"
    mo.md(_text)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### A small database in Python

    `tiny_vdb.py` has the parts from section 2: log, buffer, segments, lists, 1-bit shortlist and a planner. It needs only NumPy.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Save": mo.md(f"```python\n{part('    # ---- writing', '    def _seal')}\n```"),
                    "Log": mo.md(f"```python\n{part('class Log', 'class Segment')}\n```"),
                    "Seal": mo.md(f"```python\n{part('    def _seal', '    # ---- reading')}\n```"),
                    "Index": mo.md(f"```python\n{part('class Segment', 'class Database')}\n```"),
                    "Search": mo.md(f"```python\n{part('    # ---- reading', 'if __name__')}\n```"),
                }
            ),
            mo.download(CODE.encode(), filename="tiny_vdb.py", label="Download tiny_vdb.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. Make it fast

    The blueprints say *where* a search spends its time: comparing vectors. Start with a straight loop over 99,000 real text vectors and add one trick at a time. These are measurements of a C++ program on one core.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Ladder())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The order matters. Six tricks made *each comparison* cheaper, and only the last one looked at less. Together: **420 times faster, with 95% found**.

    The biggest single idea is to read fewer bytes. How crude may the copy in memory be?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Shrink())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    A shortlist from crude distances sounds risky. But if the crude distance is never off by more than $e$, a long enough shortlist is *safe*. Call the true distance $d$, the crude one $c$, and let $C$ be the $k$-th smallest crude distance.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"|c(x) - d(x)| \le e \text{ for every } x",
                "Assumption: the crude distance is off by at most e.",
            ),
            (
                r"d(x) \le C + e \text{ for } k \text{ photos}",
                "The k best by crude distance have c ≤ C, so their true distance is at most C + e.",
            ),
            (
                r"d(x) \le C + e \text{ for the true top } k",
                "At least k photos are that near, so the k truly nearest are too.",
            ),
            (
                r"c(x) \le d(x) + e \le C + 2e",
                "So the crude distance of every true answer is at most C + 2e.",
            ),
            (
                r"\text{re-check all with } c(x) \le C + 2e",
                "This shortlist holds every true answer. Smaller errors give a shorter list.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    One bit per number has no such guaranteed limit in general. [RaBitQ](https://arxiv.org/abs/2405.12497) turns the vectors at random first and can then prove a limit that holds with high probability. Its authors, too, find that re-checking is needed.

    More tricks, and when to use them:

    | Trick | Helps because | Best for |
    | :--- | :--- | :--- |
    | Store links and vector together | one trip answers "where next?" and "how far?" | graphs on an SSD |
    | Search many requests at once | vectors in the cache are used several times | photo feed, nightly batches |
    | Keep the search precise, only the stored copy crude | fewer errors at no storage cost | 1-bit copies |
    | Stop early when results no longer improve | easy searches finish sooner | lists and graphs |
    | Remember recent answers | the same search comes back | shops |
    | Build on other machines | searches don't compete with building | photo feed, copy finder |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. Design for speed

    Section 4 made one machine fast. When that isn't enough, you can **split** the data or **copy** it. They solve different problems, and the index decides how well splitting works.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Fan())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    In our test, a graph over an eighth of the texts still needed 86% of the distances at the same settings. (It also found more, so it could be set to walk less: about half as far for the same quality.)

    A split search waits for its *slowest* machine. If each is slow with chance $p$, independent of the others:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"P(\text{one is fast}) = 1 - p",
                "A single machine answers in time with this chance.",
            ),
            (
                r"P(\text{all } S \text{ fast}) = (1-p)^S",
                "All must be fast, and they don't influence each other: multiply.",
            ),
            (r"P(\text{some slow}) = 1 - (1-p)^S", "The search is slow in all other cases."),
            (
                r"p = 1\,\%,\; S = 100:\; 63\,\%",
                "With 100 machines, a rare hiccup becomes the normal case.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So split as little as you can, and ask a second copy when one is late.

    ### Put it together

    Now design for each job. The model uses our measured speeds, machines with 16 cores and 256 GB, and estimates for larger sizes. Fix the first red bar, watch the limit move, then try to need fewer machines.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Planner())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **A way to work that fits all six:**

    1. **Write down the numbers** from section 1, and the share of true answers you need.
    2. **Try checking everything** on the part one search concerns. Keep that code: it tells you what the true answers are.
    3. **Find the limit**: memory, trips, processors or missed answers. Only the limiting one is worth improving.
    4. **Read fewer bytes** first, then **look at less**, then **copy**, and **split** last.
    5. **Measure on your own data**, with your filters. Missed answers raise no error message.

    | What you see | Likely limit | Try |
    | :--- | :--- | :--- |
    | Slow even when idle | trips, or too many bytes | lists instead of a graph, fewer bits |
    | Fast alone, slow in a rush | processors | copies, cheaper searches |
    | Usually fast, sometimes very slow | the slowest part, or merging | fewer parts, a second try, merge elsewhere |
    | Few or odd results with a filter | filtering too late | planner, filter first |
    | Results get worse over months | deleted photos, shifted lists | rebuild segments |
    | New photos can't be found | buffer not searched | search it too |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Check yourself

    Drag each design to its reason.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Why is it built this way?",
            left=[
                "No index for the assistant's memory",
                "Lists instead of a graph in cloud storage",
                "Prices are kept outside the index",
                "A log comes before the buffer",
                "Full vectors are kept next to 1-bit copies",
            ],
            right=[
                "A walk needs many trips, one after the other",
                "To put the shortlist in the right order",
                "One search concerns only 2,000 vectors",
                "They change every second, the pictures don't",
                "Memory is wiped by a power cut",
            ],
            correct_matches={0: 2, 1: 0, 2: 3, 3: 4, 4: 1},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** deleting from a graph without a rebuild, keeping copies in agreement, access rights in detail, graphics cards, and where good vectors come from.

    **About the numbers:** speeds were measured on one server processor (AMD EPYC 7601) with 99,000 [public text vectors](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-small-512-100K) of 512 numbers and 12 to 400 searches per row. The first four rows of the ladder were compiled without automatic SIMD. The index code is ours and simple; tuned libraries such as [FAISS](https://arxiv.org/abs/2401.08281) are faster. Your data will give other numbers.
    """)
    return


if __name__ == "__main__":
    app.run()
