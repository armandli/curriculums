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
# title = "Monte Carlo tree search"
# summary = "Grow a search tree step by step, remove a step to see what breaks, then repair its weak spots the way AlphaGo, MuZero and Gumbel search did."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Monte Carlo tree search")

with app.setup:
    import random
    import sys
    from functools import cache
    from math import inf, log, sqrt
    from textwrap import dedent
    from types import SimpleNamespace

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from marimo_learn import ConceptMapWidget, MatchingWidget

    # One meaning per colour, everywhere: blue = you (O) and win rates, orange = the opponent (X),
    # violet = what makes a move worth a try (bonus, hunch, luck), green = the exact truth, grey = random games
    # and background, pink = a broken or misled search.
    YOU, FOE, TRY, TRUE, DULL, BAD = "#2f7fe0", "#e8650a", "#8b5cf6", "#0f9d76", "#8a8f98", "#d6336c"

    # The position used in the whole lesson. X threatens 1-4-7, so O must play square 1.
    START = "....X..XO"

    # The lesson's code. These strings are shown to the reader and are also what runs.
    GAME = dedent("""
        from functools import cache

        LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]

        def turn(board):                      # X starts, so equal counts mean X is next
            return "X" if board.count("X") == board.count("O") else "O"

        def mover(board):                     # who made the last move
            return "O" if turn(board) == "X" else "X"

        @cache
        def winner(board):
            return next((board[a] for a, b, c in LINES if board[a] != "." and board[a] == board[b] == board[c]), None)

        @cache
        def moves(board):                     # empty when the game is over
            return () if winner(board) else tuple(i for i, mark in enumerate(board) if mark == ".")

        @cache
        def play(board, move):                # THE MODEL: position + move -> next position
            return board[:move] + turn(board) + board[move + 1:]

        def score(board, player):             # win 1, draw 0.5, loss 0
            return 0.5 if not winner(board) else float(winner(board) == player)
    """).strip()

    UCT = dedent("""
        from math import log, sqrt
        import random

        class Node:
            def __init__(self, board, parent=None, move=None):
                self.board, self.parent, self.move = board, parent, move
                self.children = []                    # moves already tried
                self.untried = list(moves(board))     # moves not tried yet
                self.N = 0                            # rounds that passed through here
                self.W = 0.0                          # points, for the player who moved INTO this node

        def select(node, c):
            while not node.untried and node.children:
                t = log(node.N)
                node = max(node.children, key=lambda k: k.W / k.N + c * sqrt(t / k.N))
            return node

        def expand(node):
            if not node.untried:                      # the game is over here
                return node
            move = node.untried.pop(random.randrange(len(node.untried)))
            child = Node(play(node.board, move), node, move)
            node.children.append(child)
            return child

        def simulate(board):
            while moves(board):
                board = play(board, random.choice(moves(board)))
            return board

        def backup(node, final):
            while node:
                node.N += 1
                node.W += score(final, mover(node.board))
                node = node.parent

        def search(board, rounds, c=1.4):
            root = Node(board)
            for _ in range(rounds):
                leaf = expand(select(root, c))
                backup(leaf, simulate(leaf.board))
            return max(root.children, key=lambda k: k.N).move, root
    """).strip()

    SOLVER = dedent("""
        def prove(node):                              # from the new leaf upwards, after the backup
            while node:
                replies = [k.proof for k in node.children]
                if not moves(node.board):
                    node.proof = score(node.board, mover(node.board))
                elif 1 in replies:                    # one winning reply refutes this move
                    node.proof = 0.0
                elif not node.untried and None not in replies:
                    node.proof = 1 - max(replies)     # every reply is known: the opponent takes the best
                else:
                    return                            # nothing certain yet
                node = node.parent

        def solver_search(board, rounds, c=1.4):
            Node.proof = None                         # one more field: None means "not proven"
            root = Node(board)
            for _ in range(rounds):
                node = root
                while not node.untried and node.children:
                    t = log(node.N)
                    node = max((k for k in node.children if k.proof is None),   # skip what is settled
                               key=lambda k: k.W / k.N + c * sqrt(t / k.N))
                leaf = expand(node)
                backup(leaf, simulate(leaf.board))
                prove(leaf)
                if root.proof is not None:
                    break
            known = lambda k: k.W / k.N if k.proof is None else k.proof
            # a proven win beats a lucky average of 1.0
            return max(root.children, key=lambda k: (k.proof == 1, known(k), k.N)).move, root
    """).strip()

    GRAPH = dedent("""
        class Shared:
            def __init__(self, board):
                self.board, self.edges = board, {}    # edges: move -> visits of this edge
                self.N, self.Q, self.U = 0, 0.0, None # visits, value and first score, for the player who moved in

        def graph_search(board, rounds, c=1.4):
            table = {}                                # position -> its one and only node
            root = table[board] = Shared(board)
            for _ in range(rounds):
                node, path = root, [root]
                while node.U is not None and moves(node.board):
                    fresh = [m for m in moves(node.board) if m not in node.edges]
                    if fresh:
                        move = random.choice(fresh)
                    else:
                        t = log(node.N)
                        move = max(node.edges, key=lambda m:
                            table[play(node.board, m)].Q + c * sqrt(t / node.edges[m]))
                    node.edges[move] = node.edges.get(move, 0) + 1
                    child = play(node.board, move)
                    node = table.setdefault(child, Shared(child))     # reuse it if it exists
                    path.append(node)
                if node.U is None:
                    node.U = score(simulate(node.board), mover(node.board))
                for node in reversed(path):           # recompute from the children, never add twice
                    node.N = 1 + sum(node.edges.values())
                    node.Q = (node.U + sum(n * (1 - table[play(node.board, m)].Q)
                                           for m, n in node.edges.items())) / node.N
            return max(root.edges, key=root.edges.get), table
    """).strip()

    ARRAYS = dedent("""
        import numpy as np

        class ArrayTree:
            def __init__(self, board, capacity, width=9):
                self.child = np.full((capacity, width), -1)   # child[node, move] -> node number, -1 = not tried
                self.parent = np.full(capacity, -1)
                self.N = np.zeros(capacity)
                self.W = np.zeros(capacity)
                self.board, self.size = [board], 1

            def select(self, c):
                node = 0
                while True:
                    options = list(moves(self.board[node]))
                    kids = self.child[node, options]
                    if not options or (kids < 0).any():
                        return node
                    bonus = c * np.sqrt(np.log(self.N[node]) / self.N[kids])
                    node = kids[(self.W[kids] / self.N[kids] + bonus).argmax()]   # all children at once

            def expand(self, node):
                fresh = [m for m in moves(self.board[node]) if self.child[node, m] < 0]
                if not fresh:
                    return node
                move, new = random.choice(fresh), self.size
                self.child[node, move], self.parent[new] = new, node
                self.board.append(play(self.board[node], move))
                self.size += 1
                return new

            def backup(self, node, final):
                while node >= 0:
                    self.N[node] += 1
                    self.W[node] += score(final, mover(self.board[node]))
                    node = self.parent[node]

        def array_search(board, rounds, c=1.4):
            tree = ArrayTree(board, rounds + 1)
            for _ in range(rounds):
                leaf = tree.expand(tree.select(c))
                tree.backup(leaf, simulate(tree.board[leaf]))
            options = list(moves(board))
            return options[tree.N[tree.child[0, options]].argmax()], tree
    """).strip()

    ZERO = dedent("""
        from math import sqrt

        class Edge:                                   # one move, before and after it is played
            def __init__(self, prior):
                self.P, self.N, self.W, self.child = prior, 0, 0.0, None

        class ZeroNode:
            def __init__(self, board, hunch):
                self.board = board
                self.edges = {m: Edge(p) for m, p in hunch.items()}   # every move at once, none played yet

        def puct(node, c):
            t = sqrt(1 + sum(e.N for e in node.edges.values()))
            def total(edge):
                return (edge.W / edge.N if edge.N else 0) + c * edge.P * t / (1 + edge.N)
            return max(node.edges, key=lambda move: total(node.edges[move]))

        def one_round(root, net, c=1.5, first=None):
            node, path = root, []
            while node and node.edges:                                # 1. select
                move = puct(node, c) if first is None or path else first
                before, edge = node, node.edges[move]
                path.append(edge)
                node = edge.child
            if node is None:                                          # 2. expand
                board = play(before.board, move)
                hunch, value = net(board)                             # 3. ask the judge: no random game
                edge.child = ZeroNode(board, hunch)
            else:
                value = score(node.board, turn(node.board))           # the game is over here
            for edge in reversed(path):                               # 4. back up, switching sides
                value = 1 - value
                edge.N += 1
                edge.W += value

        def zero_search(board, rounds, net, c=1.5):
            root = ZeroNode(board, net(board)[0])
            for _ in range(rounds):
                one_round(root, net, c)
            return max(root.edges, key=lambda m: root.edges[m].N), root
    """).strip()

    GUMBEL = dedent("""
        from math import ceil, exp, log, log2
        import random

        def gumbel_search(board, rounds, net, considered=4, scale=0.1):
            hunch, value = net(board)
            root = ZeroNode(board, hunch)
            logit = {m: log(p + 1e-9) for m, p in hunch.items()}
            luck = {m: -log(-log(random.random() or 1e-12)) for m in hunch}
            q = lambda m: root.edges[m].W / root.edges[m].N if root.edges[m].N else value
            trust = lambda: scale * (50 + max(e.N for e in root.edges.values()))
            total = lambda m: luck[m] + logit[m] + trust() * q(m)

            alive = sorted(hunch, key=lambda m: luck[m] + logit[m], reverse=True)[:min(considered, rounds)]
            phases, used = max(1, ceil(log2(len(alive)))), 0
            while used < rounds:                                      # sequential halving
                for _ in range(max(1, rounds // (phases * len(alive)))):
                    for m in alive:
                        if used < rounds:
                            one_round(root, net, first=m)
                            used += 1
                alive = sorted(alive, key=total, reverse=True)[:max(1, len(alive) // 2)]

            weight = {m: exp(logit[m] + trust() * (q(m) - 1)) for m in hunch}
            better = {m: w / sum(weight.values()) for m, w in weight.items()}  # what the hunch should learn
            return alive[0], better
    """).strip()

    CHANCE = dedent("""
        def select_sloppy(node, c, slip):             # X means well, but its hand slips
            while not node.untried and node.children:
                if turn(node.board) == "X" and random.random() < slip:
                    node = random.choice(node.children)     # chance picks: no bonus, no preference
                else:
                    t = log(node.N)
                    node = max(node.children, key=lambda k: k.W / k.N + c * sqrt(t / k.N))
            return node

        def sloppy_search(board, rounds, slip, draw=0.5, c=1.0):
            root = Node(board)
            for _ in range(rounds):
                leaf = expand(select_sloppy(root, c, slip))
                final = simulate(leaf.board)
                points = score(final, "O") if winner(final) else draw       # what this result is worth to O
                node = leaf
                while node:
                    node.N += 1
                    node.W += points if mover(node.board) == "O" else 1 - points
                    node = node.parent
            return max(root.children, key=lambda k: k.N).move, root
    """).strip()

    LIB = {}
    for _source in (GAME, UCT, SOLVER, GRAPH, ARRAYS, ZERO, GUMBEL, CHANCE):
        exec(_source, LIB)  # noqa: S102
    mc = SimpleNamespace(**{k: v for k, v in LIB.items() if not k.startswith("__")})
    WORLD = compile(GAME + "\n" + UCT, "world", "exec")

    # Share of searches that pick square 1, measured with the code above (300 or 400 searches per number).
    ROUNDS = [10, 20, 30, 50, 75, 100, 150, 200, 300, 500]
    BY_C = {
        0.0: [0.215, 0.273, 0.302, 0.44, 0.487, 0.427, 0.465, 0.472, 0.47, 0.465],
        0.2: [0.203, 0.287, 0.315, 0.482, 0.693, 0.84, 0.96, 0.985, 0.998, 1.0],
        0.4: [0.233, 0.28, 0.36, 0.448, 0.715, 0.87, 0.988, 0.998, 1.0, 1.0],
        0.7: [0.22, 0.255, 0.285, 0.432, 0.64, 0.8, 0.927, 0.985, 1.0, 1.0],
        1.0: [0.212, 0.265, 0.278, 0.355, 0.585, 0.585, 0.797, 0.955, 0.998, 1.0],
        1.4: [0.19, 0.253, 0.253, 0.315, 0.427, 0.468, 0.677, 0.807, 0.932, 1.0],
        2.0: [0.145, 0.21, 0.23, 0.34, 0.352, 0.43, 0.502, 0.552, 0.698, 0.945],
        3.0: [0.172, 0.263, 0.287, 0.325, 0.35, 0.325, 0.445, 0.39, 0.487, 0.603],
    }
    REPAIRED = {
        "plain UCT": BY_C[1.4],
        "one node per position": [0.24, 0.27, 0.242, 0.365, 0.455, 0.507, 0.8, 0.887, 0.985, 1.0],
        "keep proofs": [0.237, 0.573, 0.985, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    }
    WITHOUT_ROUNDS = [10, 30, 100, 300, 600, 1000]
    WITHOUT = {
        "all four steps": [0.24, 0.28, 0.46, 0.94, 1.0, 1.0],
        "no selection": [0.19, 0.17, 0.15, 0.17, 0.21, 0.12],
        "no expansion": [0.22, 0.24, 0.27, 0.21, 0.15, 0.07],
        "no simulation": [0.19, 0.62, 1.0, 1.0, 1.0, 1.0],
        "no backup": [0.22, 0.21, 0.16, 0.19, 0.2, 0.22],
    }
    # Rounds until UCT first reaches the best leaf of a trap tree, by depth.
    TRAP = {1: 2, 2: 5, 3: 12, 4: 36, 5: 150, 6: 721, 7: 14385}
    # Share of 200 self-play runs (150 games each) whose hunch ends up on square 1, by rounds per move.
    SELF_PLAY = {
        "visit counts": {1: 0.12, 2: 0.12, 3: 0.14, 4: 0.16, 6: 0.39, 8: 0.82, 12: 1.0, 16: 1.0},
        "Gumbel": {1: 0.72, 2: 0.93, 3: 0.92, 4: 0.95, 6: 1.0, 8: 1.0, 12: 1.0, 16: 1.0},
    }

    # Shared by the custom widgets.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const make = (tag, attrs = {}, text) => {
      const node = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const div = (name, ...kids) => { const d = document.createElement("div"); d.className = name; d.append(...kids); return d; };
    const button = (text, act) => { const b = document.createElement("button"); b.textContent = text; b.addEventListener("click", act); return b; };
    const press = (g, name, act) => {
      g.setAttribute("tabindex", 0); g.setAttribute("role", "button"); g.setAttribute("aria-label", name); g.style.cursor = "pointer";
      g.addEventListener("click", act);
      g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); } });
    };
    const C = { O: "#2f7fe0", X: "#e8650a", try: "#8b5cf6", good: "#0f9d76", dull: "#8a8f98" };
    const LINES = [[0,1,2],[3,4,5],[6,7,8],[0,3,6],[1,4,7],[2,5,8],[0,4,8],[2,4,6]];
    const winner = b => { for (const [i, j, k] of LINES) if (b[i] !== "." && b[i] === b[j] && b[j] === b[k]) return b[i]; return null; };
    const turn = b => [...b].filter(c => c === "X").length === [...b].filter(c => c === "O").length ? "X" : "O";
    const free = b => winner(b) ? [] : [...b].flatMap((c, i) => c === "." ? [i] : []);
    const put = (b, m) => b.slice(0, m) + turn(b) + b.slice(m + 1);
    const pct = v => `${Math.round(100 * v)}%`;
    // A board of side S at (x, y). late: squares filled by a random game, in order. ring: square to mark.
    const board = (g, b, x, y, S, { late = [], ring = -1, names = true } = {}) => {
      const s = S / 3;
      for (let i = 1; i < 3; i++) g.append(make("line", { x1: x + i * s, x2: x + i * s, y1: y, y2: y + S, class: "axis" }), make("line", { x1: x, x2: x + S, y1: y + i * s, y2: y + i * s, class: "axis" }));
      [...b].forEach((c, i) => {
        const cx = x + (i % 3 + .5) * s, cy = y + (Math.floor(i / 3) + .5) * s, r = s * .28, k = late.indexOf(i), soft = k >= 0 ? .45 : 1;
        if (i === ring) g.append(make("rect", { x: cx - s * .44, y: cy - s * .44, width: s * .88, height: s * .88, rx: s * .12, fill: c === "X" ? C.X : C.O, "fill-opacity": .16 }));
        if (c === "O") g.append(make("circle", { cx, cy, r, fill: "none", stroke: C.O, "stroke-width": s * .11, opacity: soft }));
        else if (c === "X") g.append(make("path", { d: `M${cx - r} ${cy - r}L${cx + r} ${cy + r}M${cx + r} ${cy - r}L${cx - r} ${cy + r}`, stroke: C.X, "stroke-width": s * .11, opacity: soft }));
        else if (names) g.append(make("text", { x: cx, y: cy + 4, "text-anchor": "middle", opacity: .7 }, i));
        if (k >= 0 && s > 30) g.append(make("text", { x: x + (i % 3 + 1) * s - 4, y: y + Math.floor(i / 3) * s + 13, "text-anchor": "end" }, k + 1));
      });
      const w = winner(b), line = w && LINES.find(l => l.every(i => b[i] === w));
      if (line) { const at = i => [x + (i % 3 + .5) * s, y + (Math.floor(i / 3) + .5) * s], [p, q] = [at(line[0]), at(line[2])]; g.append(make("line", { x1: p[0], y1: p[1], x2: q[0], y2: q[1], stroke: C[w], "stroke-width": s * .08, "stroke-linecap": "round" })); }
    };
    const listen = (model, names, draw) => {
      names.forEach(n => model.on(`change:${n}`, draw)); draw();
      return () => names.forEach(n => model.off(`change:${n}`, draw));
    };
    """

    BASE_CSS = """
    .mc { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); }
    .mc svg { width: 100%; display: block; }
    .mc svg text { font-size: 12px; fill: light-dark(#59606b, #a9b0ba); }
    .mc svg text.big { font-size: 15px; font-weight: 700; fill: light-dark(#1f2328, #e6e6e6); }
    .mc svg text.on { fill: #fff; font-weight: 700; }
    .mc .axis { stroke: #8a8f98; }
    .mc [tabindex]:focus-visible { outline: 2px solid #2f7fe0; outline-offset: 2px; }
    .mc button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .mc button[aria-pressed=true], .mc .go { background: #2f7fe022; border-color: #2f7fe0; }
    .mc .bar { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 8px; align-items: center; }
    .mc .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; max-width: 740px; }
    .mc .pair { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 3fr); gap: 6px 22px; max-width: 760px; align-items: start; }
    .mc .chip { border-radius: 99px; padding: 2px 11px; border: 1px solid #8a8f9866; opacity: .55; }
    .mc .chip.on { opacity: 1; background: #2f7fe0; border-color: #2f7fe0; color: #fff; font-weight: 600; }
    .mc pre { margin: 0; font-size: 12.5px; line-height: 1.5; overflow-x: auto; padding: 8px 12px; border-radius: 6px; background: #8a8f981c; }
    .mc label { display: inline-flex; gap: 7px; align-items: center; }
    .mc input[type=range] { width: 120px; accent-color: #8b5cf6; }
    .mc .scroll { max-height: 250px; overflow: auto; border: 1px solid #8a8f9844; border-radius: 6px; }
    .mc table { border-collapse: collapse; font: 12px ui-monospace, monospace; width: 100%; }
    .mc td, .mc th { padding: 2px 7px; text-align: right; border-bottom: 1px solid #8a8f9822; white-space: nowrap; }
    .mc th { position: sticky; top: 0; background: light-dark(#f3f4f6, #262a28); }
    .mc tr.on td { background: #2f7fe033; font-weight: 700; }
    .mc tbody tr { cursor: pointer; }
    .mc .three { display: grid; grid-template-columns: repeat(auto-fit, minmax(225px, 1fr)); gap: 10px; max-width: 760px; margin-top: 8px; }
    .mc .title { font-weight: 700; margin: 4px 0; }
    @media (max-width: 560px) { .mc .pair { grid-template-columns: 1fr; } }
    """


@app.function(hide_code=True)
def reveal(slider, lines, picture=None):
    """A proof whose lines appear one by one, next to a picture."""
    shown = mo.vstack([slider, *[mo.md(line) for line in lines[: slider.value]]])
    return shown if picture is None else mo.hstack([shown, picture], widths=[3, 2], align="center", gap=2)


@app.function(hide_code=True)
def code(source):
    return mo.md("```python\n" + source.strip() + "\n```")


@app.function(hide_code=True)
def run_reader_code(source, name, calls, limit=20000):
    """Run the reader's function on each set of arguments; stops endless loops."""
    scope, steps = {"log": log, "sqrt": sqrt, "inf": inf}, 0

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
def solve(slip=0.0, draw=0.5):
    """Exact worth to O of each first move, when X's hand slips and a draw is worth `draw`."""

    @cache
    def worth(board):
        if not mc.moves(board):
            return mc.score(board, "O") if mc.winner(board) else draw
        replies = [worth(mc.play(board, m)) for m in mc.moves(board)]
        if mc.turn(board) == "O":
            return max(replies)
        return (1 - slip) * min(replies) + slip * sum(replies) / len(replies)

    return {m: worth(mc.play(START, m)) for m in mc.moves(START)}, worth


@app.function(hide_code=True)
def film(rounds, without, seed, c=1.0):
    """Record a search for the Steps widget: every node, and what each round did."""
    random.seed(seed)
    root = mc.Node(START)
    ids, nodes, record = {id(root): 0}, [[-1, -1, START, -1]], []
    for r in range(rounds):
        node = root
        while not node.untried and node.children:
            if without == "no selection":
                node = random.choice(node.children)
            else:
                t = log(max(node.N, 1))
                node = max(node.children, key=lambda k: k.W / max(k.N, 1) + c * sqrt(t / max(k.N, 1)))
        chosen = node
        if without != "no expansion" or node is root:
            node = mc.expand(node)
        if id(node) not in ids:
            ids[id(node)] = len(nodes)
            nodes.append([ids[id(chosen)], node.move, node.board, r])
        final, late = node.board, []
        while without != "no simulation" and mc.moves(final):
            late.append(random.choice(mc.moves(final)))
            final = mc.play(final, late[-1])
        known = not mc.moves(final)
        path, k = [], node
        while k:
            points = mc.score(final, mc.mover(k.board)) if known else 0.5
            if without != "no backup" or k is node:
                k.N += 1
                k.W += points
                path.append([ids[id(k)], points])
            k = k.parent
        record.append({"stop": ids[id(chosen)], "leaf": ids[id(node)], "late": late, "final": final, "credit": path})
    return {"nodes": nodes, "rounds": record}


@app.function(hide_code=True)
def table_net(P, V):
    """The 'network' of this lesson: two tables, a hunch and a judge's value per position."""

    def net(board):
        options = mc.moves(board)
        if not options:
            return {}, mc.score(board, mc.turn(board))
        return P.get(board) or {m: 1 / len(options) for m in options}, V.get(board, 0.5)

    return net


@app.function(hide_code=True)
def self_play(games, rounds, gumbel, seed, rate=0.2, noise=0.25):
    """Self-play from START. Returns the hunch at START after every game."""
    random.seed(seed)
    P, V = {}, {}
    net, history = table_net(P, V), []
    for _ in range(games + 1):
        history.append(dict(net(START)[0]))
        board, diary = START, []
        while mc.moves(board):
            if gumbel:
                move, target = mc.gumbel_search(board, rounds, net)
            else:
                hunch, value = net(board)
                luck = {m: random.expovariate(1) for m in hunch}
                mixed = {m: (1 - noise) * p + noise * luck[m] / sum(luck.values()) for m, p in hunch.items()}
                _, root = mc.zero_search(
                    board, rounds, lambda b, top=board, out=(mixed, value): out if b == top else net(b)
                )
                target = {m: e.N / rounds for m, e in root.edges.items()}
                move = random.choices(list(target), list(target.values()))[0]
            diary.append((board, target))
            board = mc.play(board, move)
        for seen, target in diary:
            hunch, value = net(seen)
            P[seen] = {m: p + rate * (target[m] - p) for m, p in hunch.items()}
            V[seen] = value + rate * (mc.score(board, mc.turn(seen)) - value)
    return history


@app.function(hide_code=True)
def growth(series, xs, names, colors, height=210, dashed=()):
    """Share of right decisions against rounds, one line per method."""
    data = pd.DataFrame(
        [{"rounds": x, "right": y, "search": n} for n in names for x, y in zip(xs, series[n], strict=True)]
    )
    return (
        alt.Chart(data)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("rounds:Q", scale=alt.Scale(type="log", nice=False), title="rounds of search", axis=alt.Axis(values=xs, grid=False, labelOverlap=True)),
            y=alt.Y("right:Q", scale=alt.Scale(domain=[0, 1]), title="searches that pick square 1", axis=alt.Axis(format="%")),
            color=alt.Color("search:N", scale=alt.Scale(domain=names, range=colors), legend=alt.Legend(orient="top", title=None, labelLimit=300)),
            tooltip=["search", "rounds", alt.Tooltip("right", format=".0%")],
        )
        .properties(width=560, height=height)
    )


@app.class_definition(hide_code=True)
class Rehearse(anywidget.AnyWidget):
    """Tap a square: play random games from there and watch the averages settle."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const start = model.get("board"), root = div("mc"); el.append(root);
      const bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 300" }), say = div("say"); root.append(bar, svg, say);
      let tally, last, truth = false;
      const reset = () => { tally = {}; free(start).forEach(m => { tally[m] = [0, 0, 0]; }); last = null; draw(); };
      const game = m => {
        let b = put(start, m); const late = [];
        while (free(b).length) { const f = free(b), k = f[Math.floor(Math.random() * f.length)]; late.push(k); b = put(b, k); }
        const w = winner(b); tally[m][w === "O" ? 0 : w ? 2 : 1]++; last = { m, b, late, w };
      };
      const every = button("100 random games from every square", () => { for (const m of free(start)) for (let i = 0; i < 100; i++) game(m); draw(); }); every.className = "go";
      const show = button("Show the truth: both sides play their best", () => { truth = !truth; show.setAttribute("aria-pressed", truth); draw(); }); show.setAttribute("aria-pressed", false);
      bar.append(every, show, button("Start again", reset));
      const rate = m => { const [w, d, l] = tally[m], n = w + d + l; return n ? (w + d / 2) / n : null; };
      const draw = () => {
        svg.replaceChildren(); board(svg, start, 10, 24, 270, { names: false });
        svg.append(make("text", { x: 10, y: 14 }, "You are O, and it's your turn. Tap a square."));
        const best = truth ? 1 : free(start).reduce((a, m) => (rate(m) ?? -1) > (rate(a) ?? -1) ? m : a, free(start)[0]), exact = model.get("exact");
        for (const m of free(start)) {
          const x = 10 + 90 * (m % 3), y = 24 + 90 * Math.floor(m / 3), v = truth ? exact[m] : rate(m), g = make("g"), top = v !== null && m === best;
          g.append(make("rect", { x: x + 5, y: y + 5, width: 80, height: 80, rx: 8, fill: truth ? C.good : C.O, "fill-opacity": v === null ? .05 : .06 + .6 * v, stroke: top ? (truth ? C.good : C.O) : "none", "stroke-width": 3 }));
          g.append(make("text", { x: x + 45, y: y + 50, "text-anchor": "middle", class: "big" }, v === null ? "?" : pct(v)), make("text", { x: x + 12, y: y + 20 }, m), make("text", { x: x + 45, y: y + 70, "text-anchor": "middle" }, truth ? "" : `${tally[m].reduce((a, b) => a + b)} games`));
          press(g, `play a random game from square ${m}`, () => { game(m); draw(); }); svg.append(g);
        }
        svg.append(make("text", { x: 330, y: 14 }, last ? "The last random game" : "Your random games will appear here"));
        board(svg, last ? last.b : start, 330, 24, 190, { late: last ? last.late : [], ring: last ? last.m : -1, names: false });
        if (last) svg.append(make("text", { x: 330, y: 240, class: "big" }, last.w === "O" ? "You won: 1 point" : last.w ? "X won: 0 points" : "Draw: half a point"), make("text", { x: 330, y: 260 }, "Small numbers: order of play"));
        ["win", "draw", "loss"].forEach((t, i) => svg.append(make("rect", { x: 550 + 62 * i, y: 6, width: 10, height: 10, fill: [C.O, C.dull, C.X][i] }), make("text", { x: 564 + 62 * i, y: 15 }, t)));
        free(start).forEach((m, i) => { const y = 34 + 30 * i, n = tally[m].reduce((a, b) => a + b); svg.append(make("text", { x: 550, y: y + 12 }, m)); let x = 565; tally[m].forEach((k, j) => { const w = n ? 165 * k / n : 0; svg.append(make("rect", { x, y, width: w, height: 17, fill: [C.O, C.dull, C.X][j], "fill-opacity": .8 })); x += w; }); });
        const n = Math.min(...free(start).map(m => tally[m].reduce((a, b) => a + b)));
        say.innerHTML = truth ? "Only square 1 saves the game. X already has 4 and 7, and will complete the middle column next turn." : n < 100 ? "Which square would you play? Collect some random games." : best === 1 ? "Close call this time. Keep going: the numbers for squares 1 and 2 are still moving." : `Random games now recommend square <b>${best}</b>. Now press <b>Show the truth</b>.`;
      };
      reset(); for (const m of free(start)) for (let i = 0; i < 5; i++) game(m); draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    board = traitlets.Unicode(START).tag(sync=True)
    exact = traitlets.Dict({}).tag(sync=True)


@app.class_definition(hide_code=True)
class Steps(anywidget.AnyWidget):
    """The four steps of a round, on the growing tree."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = div("mc"); el.append(root);
      const film = model.get("film"), why = model.get("why"), source = model.get("source"), names = ["1 Select", "2 Expand", "3 Simulate", "4 Back up"];
      const { nodes, rounds } = film, last = 4 * rounds.length;
      const kids = nodes.map(() => []); nodes.forEach(([p], i) => { if (p >= 0) kids[p].push(i); }); kids.forEach(k => k.sort((a, b) => nodes[a][1] - nodes[b][1]));
      const chips = names.map(n => { const s = document.createElement("span"); s.className = "chip"; s.textContent = n; return s; });
      const go = k => { const t = Math.max(0, Math.min(last, k)); model.set("t", t); model.save_changes(); pick = null; draw(); };
      const now = () => model.get("t"); let pick = null;
      const next = button("Next step", () => go(now() + 1)); next.className = "go";
      const bar = div("bar", next, button("Next round", () => go(4 * Math.floor(now() / 4) + 4)), button("+25 rounds", () => go(4 * Math.floor(now() / 4) + 100)), button("Start again", () => go(0)), ...chips);
      const tree = make("svg", { viewBox: "0 0 460 300" }), side = make("svg", { viewBox: "0 0 270 300" }), say = div("say"), pre = document.createElement("pre");
      root.append(bar, div("pair", tree, side), say, pre);
      const draw = () => {
        const t = now(), r = Math.floor(t / 4), phase = t % 4, cur = phase ? rounds[r] : t ? rounds[r - 1] : null; // phase 0 = just backed up
        const born = i => nodes[i][3] < r || (nodes[i][3] === r && phase >= 2);
        const N = nodes.map(() => 0), W = nodes.map(() => 0); for (let k = 0; k < r; k++) for (const [i, p] of rounds[k].credit) { N[i]++; W[i] += p; }
        chips.forEach((c, i) => c.classList.toggle("on", t > 0 && i === (phase || 4) - 1));
        const X = [], Y = []; let leaf = 0, deep = 1;
        const place = (i, d) => { deep = Math.max(deep, d); Y[i] = d; const k = kids[i].filter(born); if (!k.length) { X[i] = leaf++; return; } k.forEach(c => place(c, d + 1)); X[i] = (X[k[0]] + X[k[k.length - 1]]) / 2; };
        place(0, 0); const px = i => leaf < 2 ? 230 : 16 + 428 * X[i] / (leaf - 1), py = i => 20 + Y[i] * Math.min(58, 245 / deep);
        const on = new Set(); if (cur) { let i = phase === 1 ? cur.stop : cur.leaf; while (i >= 0) { on.add(i); i = nodes[i][0]; } }
        const glow = phase || !t ? C.try : C.good; tree.replaceChildren();
        nodes.forEach(([p], i) => { if (i && born(i)) tree.append(make("line", { x1: px(p), y1: py(p), x2: px(i), y2: py(i), stroke: on.has(i) ? glow : C.dull, "stroke-opacity": on.has(i) ? 1 : .45, "stroke-width": on.has(i) ? 3.5 : Math.min(7, .8 + Math.sqrt(N[i]) / 3) })); });
        if (cur && phase === 3 && cur.late.length) { const x = px(cur.leaf), y = py(cur.leaf), w = winner(cur.final); tree.append(make("path", { d: `M${x} ${y}q9 12 0 24t0 24`, fill: "none", stroke: C.dull, "stroke-width": 2, "stroke-dasharray": "4 3" }), make("circle", { cx: x, cy: y + 52, r: 5, fill: w ? C[w] : C.dull })); }
        nodes.forEach(([p, m, b], i) => {
          if (!born(i)) return; const mine = b.length && turn(b) === "X" ? "O" : "X", R = Math.min(15, (leaf > 40 ? 2.6 : 5) + Math.sqrt(N[i]) * (leaf > 40 ? .9 : 1.4)), g = make("g");
          g.append(make("circle", { cx: px(i), cy: py(i), r: R, fill: i ? C[mine] : C.dull, "fill-opacity": 1, stroke: on.has(i) ? glow : i === pick ? "currentColor" : "none", "stroke-width": 3 }));
          if (R > 8 || i === 0 && N[0]) g.append(make("text", { x: px(i), y: py(i) + 4, "text-anchor": "middle", class: "on" }, i ? m : ""));
          press(g, i ? `position after square ${m}` : "current position", () => { pick = i; draw(); }); tree.append(g);
        });
        side.replaceChildren(); const seen = pick ?? (cur ? (phase === 1 ? cur.stop : cur.leaf) : 0), late = pick === null && cur && phase === 3, [p, m, b] = nodes[seen];
        side.append(make("text", { x: 20, y: 14 }, late && cur.late.length ? "a random game, to the end" : pick !== null ? "the position you tapped" : t ? "the position at the end of the path" : "the position we search from")); board(side, late ? cur.final : b, 20, 24, 165, { late: late ? cur.late : [], ring: m });
        const rate = N[seen] ? W[seen] / N[seen] : 0, who = seen ? (turn(b) === "X" ? "O (you)" : "X") : "X";
        side.append(make("text", { x: 20, y: 214, class: "big" }, `N = ${N[seen]}  (rounds through here)`)); if (seen) side.append(make("text", { x: 20, y: 236, class: "big" }, `W = ${W[seen]} points for ${who}`), make("text", { x: 20, y: 258 }, N[seen] ? `win rate W / N = ${pct(rate)}` : "no results yet"));
        const top = kids[0].filter(born).sort((a, c) => N[c] - N[a])[0]; side.append(make("text", { x: 20, y: 286 }, top && N[top] ? `most visited first move: square ${nodes[top][1]} (${N[top]} of ${r})` : ""));
        say.innerHTML = t === 0 ? "Press <b>Next step</b>. Blue nodes are your moves, orange ones are X's. Tap any node to look at it." : `<b>Round ${phase ? r + 1 : r}.</b> ${why[(phase || 4) - 1]}`;
        pre.textContent = source[(t ? phase || 4 : 1) - 1]; next.disabled = t >= last;
      };
      return listen(model, ["t"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    film = traitlets.Dict({}).tag(sync=True)
    why = traitlets.List([]).tag(sync=True)
    source = traitlets.List([]).tag(sync=True)
    t = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Machines(anywidget.AnyWidget):
    """Six slot machines: win rate plus curiosity bonus. Play yourself or let a rule play."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = div("mc"); el.append(root); const TOTAL = 200, K = 6;
      let odds, wins, tries, points, c = 1.4, last, open;
      const reset = () => { odds = [.15, .3, .4, .45, .6, .7].sort(() => Math.random() - .5); wins = Array(K).fill(0); tries = Array(K).fill(0); points = 0; last = -1; open = false; draw(); };
      const sum = () => tries.reduce((a, b) => a + b), full = () => sum() >= TOTAL;
      const bonus = i => tries[i] ? c * Math.sqrt(Math.log(Math.max(1, sum())) / tries[i]) : Infinity;
      const choice = greedy => { const f = tries.findIndex(n => !n); if (f >= 0) return f; let k = 0; const v = i => wins[i] / tries[i] + (greedy ? 0 : bonus(i)); for (let i = 1; i < K; i++) if (v(i) > v(k)) k = i; return k; };
      const pull = i => { if (full()) return; const w = Math.random() < odds[i] ? 1 : 0; wins[i] += w; points += w; tries[i]++; last = i; };
      const run = (n, greedy) => { for (let k = 0; k < n; k++) pull(choice(greedy)); draw(); };
      const slider = document.createElement("input"), out = document.createElement("b"), knob = document.createElement("label"); Object.assign(slider, { type: "range", min: 0, max: 3, step: .1, value: c }); slider.addEventListener("input", () => { c = +slider.value; draw(); }); knob.append("curiosity c", slider, out);
      const one = button("UCT: 1 try", () => run(1, false)); one.className = "go";
      root.append(div("bar", one, button("UCT: 25 tries", () => run(25, false)), button("Greedy: 25 tries", () => run(25, true)), button("New machines", reset), knob));
      const svg = make("svg", { viewBox: "0 0 740 270" }), say = div("say"); root.append(svg, say);
      const draw = () => {
        out.textContent = c.toFixed(1); svg.replaceChildren(); const Y = v => 210 - 82 * Math.min(2.1, v), next = choice(false), best = odds.indexOf(Math.max(...odds));
        [0, .5, 1, 1.5, 2].forEach(v => svg.append(make("line", { x1: 40, x2: 730, y1: Y(v), y2: Y(v), class: "axis", "stroke-opacity": .25 }), make("text", { x: 34, y: Y(v) + 4, "text-anchor": "end" }, v)));
        for (let i = 0; i < K; i++) {
          const x = 60 + 114 * i, g = make("g"), n = tries[i], r = n ? wins[i] / n : 0, b = bonus(i);
          g.append(make("rect", { x: x - 14, y: 8, width: 100, height: 255, rx: 8, fill: "#8a8f98", "fill-opacity": i === last ? .16 : .05 }));
          if (n) g.append(make("rect", { x, y: Y(r), width: 72, height: 210 - Y(r), fill: C.O }), make("rect", { x, y: Y(r + b), width: 72, height: Math.max(0, Y(r) - Y(r + b)), fill: C.try, "fill-opacity": .45 }));
          else g.append(make("text", { x: x + 36, y: 130, "text-anchor": "middle", class: "big" }, "?"));
          if (open || full()) g.append(make("line", { x1: x - 8, x2: x + 80, y1: Y(odds[i]), y2: Y(odds[i]), stroke: C.good, "stroke-width": 3, "stroke-dasharray": "5 3" }));
          g.append(make("text", { x: x + 36, y: 228, "text-anchor": "middle", class: "big" }, `${n} tries`), make("text", { x: x + 36, y: 246, "text-anchor": "middle" }, n ? `${pct(r)} won` : "tap to try"));
          if (i === next && !full()) g.append(make("text", { x: x + 36, y: 24, "text-anchor": "middle", style: `fill:${C.try};font-weight:700` }, "▼ UCT next"));
          press(g, `try machine ${i + 1}`, () => { pull(i); draw(); }); svg.append(g);
        }
        say.innerHTML = full() ? `All ${TOTAL} tries used: <b>${points} wins</b>. Always playing the best machine would give about ${Math.round(TOTAL * odds[best])}. It got ${tries[best]} of the tries. Green: the hidden odds.` : `${TOTAL - sum()} tries left, ${points} wins so far. Blue: win rate. Violet: bonus. Tap a machine yourself, or let a rule choose.`;
      };
      reset(); run(40, false);
    }
    export default { render };
    """
    )
    _css = BASE_CSS


@app.class_definition(hide_code=True)
class Shelf(anywidget.AnyWidget):
    """One tree, three ways to store it."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = div("mc"); el.append(root); const nodes = model.get("nodes"), kids = nodes.map(() => []); // [parent, move, board, N, W]
      nodes.forEach(([p], i) => { if (p >= 0) kids[p].push(i); }); kids.forEach(k => k.sort((a, b) => nodes[a][1] - nodes[b][1]));
      let pick = model.get("first"); const svg = make("svg", { viewBox: "0 0 740 235" }), three = div("three"), say = div("say"); root.append(svg, three, say);
      const X = [], Y = []; let leaf = 0; const place = (i, d) => { Y[i] = 22 + 52 * d; if (!kids[i].length) { X[i] = leaf++; return; } kids[i].forEach(c => place(c, d + 1)); X[i] = (X[kids[i][0]] + X[kids[i][kids[i].length - 1]]) / 2; }; place(0, 0); const px = i => 20 + 700 * X[i] / (leaf - 1);
      const table = (head, rows) => { const t = document.createElement("table"), h = t.createTHead().insertRow(); head.forEach(x => { const c = document.createElement("th"); c.textContent = x; h.append(c); }); const body = t.createTBody(); rows.forEach(({ cells, ids }) => { const r = body.insertRow(); cells.forEach(x => { r.insertCell().textContent = x; }); r.className = ids.includes(pick) ? "on" : ""; r.addEventListener("click", () => { pick = ids[0]; draw(); }); }); return div("scroll", t); };
      const panel = (title, body) => { const d = div("", div("title"), body); d.firstChild.textContent = title; return d; };
      const draw = () => {
        svg.replaceChildren(); const same = nodes.flatMap((n, i) => n[2] === nodes[pick][2] ? [i] : []);
        nodes.forEach(([p], i) => { if (i) svg.append(make("line", { x1: px(p), y1: Y[p], x2: px(i), y2: Y[i], class: "axis", "stroke-opacity": .6 })); });
        if (same.length > 1) svg.append(make("line", { x1: px(same[0]), x2: px(same[1]), y1: Y[same[0]], y2: Y[same[1]], stroke: C.good, "stroke-width": 3, "stroke-dasharray": "5 4" }));
        nodes.forEach(([, , b], i) => { const g = make("g"); g.append(make("circle", { cx: px(i), cy: Y[i], r: 12, fill: i ? C[turn(b) === "X" ? "O" : "X"] : C.dull, stroke: same.includes(i) ? C.good : "none", "stroke-width": 4 }), make("text", { x: px(i), y: Y[i] + 4, "text-anchor": "middle", class: "on" }, i)); press(g, `node ${i}`, () => { pick = i; draw(); }); svg.append(g); });
        const [p, m, b, N, W] = nodes[pick], pre = document.createElement("pre"); pre.textContent = `Node ${pick}\n  board    "${b}"\n  parent   ${p < 0 ? "None" : "→ Node " + p}\n  move     ${p < 0 ? "None" : m}\n  children [${kids[pick].map(k => "→" + k).join(", ")}]\n  N        ${N}\n  W        ${W}`;
        const show = make("svg", { viewBox: "0 0 225 96" }); board(show, b, 8, 6, 84, { ring: m, names: false }); 
        const group = new Map(); nodes.forEach((n, i) => group.set(n[2], [...(group.get(n[2]) || []), i]));
        three.replaceChildren(panel("Objects and pointers", div("", pre, show)), panel("Arrays: one row per node", table(["node", "parent", "move", "N", "W"], nodes.map((n, i) => ({ cells: [i, n[0], n[1], n[3], n[4]], ids: [i] })))), panel("Dictionary: one entry per position", table(["position", "nodes"], [...group].map(([k, ids]) => ({ cells: [k, ids.join(" + ")], ids })))));
        three.querySelectorAll("tr.on").forEach(r => { const box = r.closest(".scroll"); box.scrollTop = r.offsetTop - 60; });
        say.innerHTML = same.length > 1 ? `Nodes <b>${same.join(" and ")}</b> are the same position, reached by a different order of moves. Objects and arrays store it twice; the dictionary finds it.` : "Tap a node or a row: the same node is marked everywhere.";
      };
      draw();
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    nodes = traitlets.List([]).tag(sync=True)
    first = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Hunch(anywidget.AnyWidget):
    """Six bars to drag: how promising does each move look before any search?"""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = div("mc"); el.append(root); root.style.width = "min(380px, 88vw)"; const labels = model.get("labels"), svg = make("svg", { viewBox: "0 0 360 190" }); svg.style.maxWidth = "420px"; svg.style.touchAction = "none";
      const set = w => { model.set("weights", w); model.save_changes(); };
      const presets = [["No idea", [4, 4, 4, 4, 4, 4]], ["Good hunch", [1.6, 8, 1.6, 1.6, 1.6, 1.6]], ["Wrong hunch", [.2, .2, 8, .2, .2, .2]]].map(([t, w]) => button(t, () => set(w)));
      root.append(div("bar", ...presets), svg); let drag = -1, held = null;
      const at = e => { const b = svg.getBoundingClientRect(); return Math.max(.1, Math.min(10, (155 - (e.clientY - b.top) / b.height * 190) / 13)); };
      const draw = () => {
        const w = held || model.get("weights"), total = w.reduce((a, b) => a + b); svg.replaceChildren();
        w.forEach((v, i) => {
          const x = 14 + 57 * i, g = make("g", { tabindex: 0, role: "slider", "aria-label": `hunch for square ${labels[i]}`, "aria-valuenow": v.toFixed(1), "aria-valuemin": .1, "aria-valuemax": 10 }); g.style.cursor = "ns-resize";
          g.append(make("rect", { x, y: 18, width: 45, height: 137, fill: C.dull, "fill-opacity": .1, rx: 4 }), make("rect", { x, y: 155 - 13 * v, width: 45, height: 13 * v, fill: C.try, rx: 4 }), make("rect", { x: x + 12, y: 158 - 13 * v, width: 21, height: 3, fill: "#fff", "fill-opacity": .8 }), make("text", { x: x + 22, y: 171, "text-anchor": "middle", class: "big" }, labels[i]), make("text", { x: x + 22, y: 187, "text-anchor": "middle" }, pct(v / total)));
          g.addEventListener("pointerdown", e => { drag = i; svg.setPointerCapture(e.pointerId); held = [...w]; held[i] = at(e); draw(); });
          g.addEventListener("keydown", e => { const d = { ArrowUp: .5, ArrowRight: .5, ArrowDown: -.5, ArrowLeft: -.5, Home: -99, End: 99 }[e.key]; if (d) { e.preventDefault(); const n = [...model.get("weights")]; n[i] = Math.max(.1, Math.min(10, n[i] + d)); set(n); svg.children[i].focus(); } });
          svg.append(g);
        });
      };
      svg.addEventListener("pointermove", e => { if (drag >= 0) { held[drag] = at(e); draw(); } });
      ["pointerup", "pointercancel"].forEach(n => svg.addEventListener(n, () => { if (drag >= 0) { drag = -1; const w = held; held = null; set(w); draw(); } }));
      return listen(model, ["weights"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    labels = traitlets.List([]).tag(sync=True)
    weights = traitlets.List([]).tag(sync=True)


@app.class_definition(hide_code=True)
class Dream(anywidget.AnyWidget):
    """The eight winning lines the model knows. Tap to forget, or watch games to learn."""

    _esm = (
        BASE
        + r"""
    function render({ model, el }) {
      const root = div("mc"); el.append(root); root.style.width = "min(380px, 88vw)"; const start = model.get("board"), svg = make("svg", { viewBox: "0 0 300 300" }); svg.style.maxWidth = "330px"; const say = div("say");
      let watched = 0, note = "";
      const set = k => { model.set("known", k); model.save_changes(); };
      const watch = n => { const k = [...model.get("known")]; let fresh = 0; for (let i = 0; i < n; i++) { let b = "........."; while (free(b).length) { const f = free(b); b = put(b, f[Math.floor(Math.random() * f.length)]); } watched++; const w = winner(b); if (w) LINES.forEach((l, j) => { if (l.every(q => b[q] === w)) { if (!k[j]) fresh++; k[j] = true; } }); } note = fresh ? `Learned ${fresh} new line${fresh > 1 ? "s" : ""}.` : "Nothing new."; set(k); draw(); };
      root.append(div("bar", button("Forget everything", () => { watched = 0; note = ""; set(Array(8).fill(false)); }), button("Watch 1 random game", () => watch(1)), button("Know everything", () => { note = ""; set(Array(8).fill(true)); })), svg, say);
      const at = i => [70 + 80 * (i % 3), 70 + 80 * Math.floor(i / 3)];
      const draw = () => {
        const known = model.get("known"); svg.replaceChildren(); board(svg, start, 30, 30, 240, { names: false });
        [...start].forEach((c, i) => svg.append(make("text", { x: 38 + 80 * (i % 3), y: 104 + 80 * Math.floor(i / 3) }, i)));
        LINES.forEach((l, j) => {
          const [a, b] = [at(l[0]), at(l[2])], d = Math.hypot(b[0] - a[0], b[1] - a[1]), u = [(b[0] - a[0]) / d, (b[1] - a[1]) / d], p = [a[0] - 54 * u[0], a[1] - 54 * u[1]], q = [b[0] + 30 * u[0], b[1] + 30 * u[1]], g = make("g");
          g.append(make("line", { x1: p[0], y1: p[1], x2: q[0], y2: q[1], stroke: known[j] ? C.good : C.dull, "stroke-width": known[j] ? 4 : 1.5, "stroke-dasharray": known[j] ? "none" : "3 6", "stroke-opacity": known[j] ? .55 : .8 }), make("circle", { cx: p[0], cy: p[1], r: 11, fill: known[j] ? C.good : "#8a8f98" }), make("text", { x: p[0], y: p[1] + 4, "text-anchor": "middle", class: "on" }, known[j] ? "✓" : "?"));
          press(g, `line ${l.join("-")}, ${known[j] ? "known" : "unknown"}`, () => { const k = [...known]; k[j] = !k[j]; note = ""; set(k); }); svg.append(g);
        });
        say.innerHTML = `The model knows <b>${known.filter(Boolean).length} of 8</b> winning lines. ${note} ${watched ? `Games watched: ${watched}.` : "Tap a round button to switch a line."}`;
      };
      return listen(model, ["known"], draw);
    }
    export default { render };
    """
    )
    _css = BASE_CSS
    board = traitlets.Unicode(START).tag(sync=True)
    known = traitlets.List([]).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Monte Carlo tree search

    If you know the rules of a game, you can rehearse before you move. Monte Carlo tree search (MCTS) rehearses thousands of futures and spends its time on the ones that matter. It chose the moves in AlphaGo and MuZero.

    The example throughout: **tic-tac-toe, one move from disaster**. It is small enough to know every exact answer, so you can always check the search.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Rehearse<br/>with a model"] -->|"keep the futures<br/>in a tree"| B["2. Four steps"]
        B -->|"choose the<br/>path well"| C["3. UCT"]
        C -->|"write it down"| D["4. Code and<br/>data structures"]
        D -->|"find what<br/>still hurts"| E["5. Weak spots<br/>and repairs"]
        E -->|"take away<br/>the rulebook"| F["6. Learned models<br/>and chance"]
    """)
    return


@app.cell(hide_code=True)
def _():
    ref_n = mo.ui.slider(1, 400, 1, value=20, label="games", show_value=True)
    ref_p = mo.ui.slider(0, 1, 0.05, value=0.35, label="true chance of winning", show_value=True)
    return ref_n, ref_p


@app.cell(hide_code=True)
def _(ref_n, ref_p):
    _wins = np.random.default_rng(4).random((8, 400)) < ref_p.value
    _runs = np.cumsum(_wins, 1) / np.arange(1, 401)
    _n = ref_n.value
    _data = pd.DataFrame(
        {"games": np.tile(np.arange(1, _n + 1), 8), "average": _runs[:, :_n].ravel(), "run": np.repeat(range(8), _n)}
    )
    _lines = (
        alt.Chart(_data)
        .mark_line(color=DULL, opacity=0.6, point=_n < 3)
        .encode(x=alt.X("games", axis=alt.Axis(tickMinStep=1)), y=alt.Y("average", title="average", scale=alt.Scale(domain=[0, 1])), detail="run:N")
    )
    _truth = alt.Chart(pd.DataFrame({"y": [ref_p.value]})).mark_rule(color=TRUE, strokeWidth=3).encode(y=alt.Y("y", title="average"))
    mo.accordion(
        {
            "Optional refresher: averages settle down": mo.vstack(
                [
                    mo.md(r"Eight people each play the same game and track their average. The typical error shrinks like $1/\sqrt n$: four times the games, half the error."),
                    mo.hstack([ref_n, ref_p], justify="start", wrap=True),
                    (_lines + _truth).properties(width=480, height=180),
                ]
            ),
            "Optional refresher: game trees": mo.md(
                r"""
                Draw the current position as a dot (the **root**). Each legal move leads to a new dot (a **child**), and so on until the game ends (a **leaf**).

                At your turns you pick the child that is best for you. At the opponent's turns, expect the child that is worst for you.
                """
            ),
            "Optional refresher: logarithms and square roots": mo.md(
                r"""
                $\ln N$ undoes $e^x$. It grows without end, but slowly: $\ln 100 \approx 4.6$, $\ln 10\,000 \approx 9.2$.

                $\sqrt{\ln N / n}$ therefore falls quickly when $n$ grows, and creeps up when only $N$ grows.
                """
            ),
            "Optional refresher: policy, value, softmax": mo.md(
                r"""
                - A **policy** gives a probability for each move. We'll also call it a *hunch*.
                - The **value** of a position is the average score you expect from it. Here: win 1, draw ½, loss 0.
                - A **softmax** turns any scores into probabilities: $p_a = e^{x_a} / \sum_b e^{x_b}$. The scores $x_a$ are called logits. Taking $x_a = \ln p_a$ gives the same $p_a$ back.
                - $\mathbb E[x]$ is the **average** of $x$: each value times its probability, added up.
                """
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Rehearse with a model

    A **model** answers one question: "if I do this, what happens next?" Here the rules of the game are the model, so you can try moves without playing them.

    The simplest plan: play random games after each move, and pick the best average.
    """)
    return


@app.cell(hide_code=True)
def _():
    _exact, _ = solve()
    mo.ui.anywidget(Rehearse(exact={str(m): v for m, v in _exact.items()}))
    return


@app.cell(hide_code=True)
def _():
    first_move = mo.ui.dropdown({f"square {m}": m for m in mc.moves(START)}, value="square 2", label="you play")
    kind_step = mo.ui.slider(1, 4, 1, value=1, label="reveal proof", show_value=True)
    return first_move, kind_step


@app.cell(hide_code=True)
def _(first_move, kind_step):
    _board = mc.play(START, first_move.value)
    _, _worth = solve()
    _data = pd.DataFrame([{"X replies": str(m), "worth to you": _worth(mc.play(_board, m))} for m in mc.moves(_board)])
    _mean, _low = _data["worth to you"].mean(), _data["worth to you"].min()
    _bars = alt.Chart(_data).mark_bar(color=YOU, size=26).encode(
        x=alt.X("X replies:N", axis=alt.Axis(labelAngle=0)), y=alt.Y("worth to you", scale=alt.Scale(domain=[0, 1]))
    )
    _dots = alt.Chart(_data).mark_point(color=FOE, size=60, filled=True, opacity=1).encode(
        x="X replies:N", y=alt.Y("worth to you", title="worth to you")
    )
    _rules = alt.Chart(pd.DataFrame({"y": [_mean, _low], "line": ["average", "worst"]})).mark_rule(strokeWidth=3).encode(
        y=alt.Y("y", title="worth to you"), color=alt.Color("line", scale=alt.Scale(domain=["average", "worst"], range=[DULL, TRUE]), legend=alt.Legend(title=None, orient="top"))
    )
    mo.vstack(
        [
            mo.md("**Why more games don't help.** Random X picks any reply. A real X picks the one that hurts most."),
            reveal(
                kind_step,
                [
                    r"You move, then X has replies $1,\dots,k$, worth $v_1,\dots,v_k$ to you.",
                    r"Random X, many games: the average tends to $\dfrac{v_1+\dots+v_k}{k}$.",
                    r"Every $v_i \ge \min_j v_j$, so $\;\dfrac{v_1+\dots+v_k}{k} \ge \min_j v_j$.",
                    rf"A real X gives you $\min_j v_j$. The gap stays however many games you play. After square {first_move.value}: ${_mean:.2f}$ against ${_low:.2f}$. $\;\blacksquare$",
                ],
                mo.vstack([first_move, (_bars + _dots + _rules).properties(width=230, height=190)]),
            ),
            mo.md("The bars assume good play *after* the reply. Random play on your own later turns adds an error in the other direction."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Where this fits: model-free and model-based reinforcement learning": mo.md(r"""
            | | Learns | Uses it | Examples |
            | :--- | :--- | :--- | :--- |
            | **Model-free** | which actions paid off | reacts at once, no rehearsal | Q-learning, PPO |
            | **Model-based, for practice** | what happens next | trains on imagined experience | Dyna, [Dreamer](https://arxiv.org/abs/2301.04104) |
            | **Model-based, for planning** | what happens next (or is given the rules) | rehearses before each move | MCTS, AlphaZero, MuZero |

            A model saves real experience, which may be slow, costly or dangerous. The price: a plan can only be as good as the model (section 6).
            """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. The four steps

    Section 1 threw every game away after counting it. Now keep the positions in a **tree**, so that later games can use what earlier ones learned. Each round has four steps.
    """)
    return


@app.cell(hide_code=True)
def _():
    without = mo.ui.dropdown(list(WITHOUT), value="all four steps", label="run with")
    mo.hstack([without])
    return (without,)


@app.cell(hide_code=True)
def _(without):
    _why = [
        "<b>Select.</b> From the top, follow the most promising child until a position still has an untried move. <i>Why: good moves by <b>both</b> sides get more attention, so X stops being random.</i>",
        "<b>Expand.</b> Add one untried move to the tree. <i>Why: memory grows only where the search goes. The full tree would never fit.</i>",
        "<b>Simulate.</b> Finish the game with random moves. <i>Why: a new position has no results yet, and a finished game gives a first, rough score.</i>",
        "<b>Back up.</b> Add 1 to N, and the points to W, on every node of the path. <i>Why: this is the only way a result down here can change the choice up there.</i>",
    ]
    _off = {
        "no selection": (0, "<b>Selection is off:</b> the path is random. X plays badly even inside the tree, so square 1 never stands out."),
        "no expansion": (1, "<b>Expansion is off</b> below the first move: the tree remembers nothing about X's replies. This is section 1 again."),
        "no simulation": (2, "<b>Simulation is off:</b> unfinished games count as a draw. It works here, because this game is so short that the tree itself reaches the end."),
        "no backup": (3, "<b>Backup is off:</b> only the new node hears the result. The first moves are judged on one game each, forever."),
    }
    if without.value in _off:
        _index, _text = _off[without.value]
        _why[_index] = _text
    _names = ["select", "expand", "simulate", "backup"]
    _source = ["def " + UCT.split(f"def {n}(")[1].join([f"{n}(", ""]).split("\n\n")[0] for n in _names]
    if without.value in _off:
        _source[_index] = f"# {_names[_index]}() is switched off in this run"
    mo.ui.anywidget(Steps(film=film(300, without.value, seed=0), why=_why, source=_source, t=25))
    return


@app.cell(hide_code=True)
def _(without):
    _names = list(WITHOUT)
    _colors = [(YOU if n == "all four steps" else BAD) if n in ("all four steps", without.value) else "#8a8f9866" for n in _names]
    _verdict = {
        "all four steps": "With all four steps, the search finds square 1 almost every time after a few hundred rounds. Remove a step in the menu above.",
        "no selection": "Without selection, more rounds don't help: about 1 in 6, the same as guessing.",
        "no expansion": "Without expansion, more rounds make it **worse**: it becomes surer of the wrong square.",
        "no simulation": "Without simulation it does **better** here. Random games are only a stopgap for a tree that can't reach the end, as in chess or Go. Section 5 replaces them.",
        "no backup": "Without backup, nothing is learned after the first six rounds.",
    }[without.value]
    mo.vstack([growth(WITHOUT, WITHOUT_ROUNDS, _names, _colors), mo.md(_verdict), mo.md("*Each point: 300 searches from this position.*")])
    return


@app.cell(hide_code=True)
def _():
    share = mo.ui.slider(0, 1, 0.01, value=0.4, label="share of visits to the best move", show_value=True)
    mean_step = mo.ui.slider(1, 4, 1, value=1, label="reveal proof", show_value=True)
    return mean_step, share


@app.cell(hide_code=True)
def _(mean_step, share):
    _q, _s = [0.7, 0.4, 0.1], share.value
    _parts = [_s, (1 - _s) / 2, (1 - _s) / 2]
    _mean = sum(a * b for a, b in zip(_parts, _q, strict=True))
    _data = pd.DataFrame({"move": ["best", "worse", "worst", "their parent"], "value": [*_q, _mean], "who": ["child"] * 3 + ["parent"]})
    _picture = (
        alt.Chart(_data)
        .mark_bar(size=34)
        .encode(
            x=alt.X("move", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("value", title="value", scale=alt.Scale(domain=[0, 0.8])),
            color=alt.Color("who", scale=alt.Scale(domain=["child", "parent"], range=[YOU, DULL]), legend=None),
        )
        + alt.Chart(pd.DataFrame({"y": [0.7]})).mark_rule(color=TRUE, strokeWidth=3).encode(y=alt.Y("y", title="value"))
    ).properties(width=230, height=190)
    mo.vstack(
        [
            mo.md("**How an average can find the best move.** Backup only averages. But selection decides *what* gets averaged."),
            reveal(
                mean_step,
                [
                    r"A node's value is the average of its children, weighted by visits: $V = \sum_a \dfrac{N_a}{N}\, Q_a$ (leaving out its own first game).",
                    r"Compare with the best child: $\;Q^* - V = \sum_a \dfrac{N_a}{N}\,(Q^* - Q_a)$, because the shares $N_a/N$ add up to 1.",
                    r"The best child adds 0. So only visits to **worse** moves create a gap.",
                    r"If their share of the visits goes to 0, then $V \to Q^*$: the average becomes the maximum. $\;\blacksquare$",
                ],
                mo.vstack([share, _picture]),
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Where to look next: UCT

    The proof needs selection to visit worse moves less and less, but never give up on a move too early. Strip the game away and each node is a row of **slot machines** with hidden odds.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Machines())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    $$\text{UCT}(a) = \underbrace{\frac{W_a}{N_a}}_{\text{win rate}} + \underbrace{c\,\sqrt{\frac{\ln N}{N_a}}}_{\text{bonus for the neglected}} \qquad N_a:\text{ tries of move } a,\quad N:\text{ visits of its parent}$$
    """)
    return


@app.cell(hide_code=True)
def _():
    ucb_gap = mo.ui.slider(0.1, 0.6, 0.05, value=0.3, label=r"gap $\Delta$ to the best", show_value=True)
    ucb_step = mo.ui.slider(1, 5, 1, value=1, label="reveal proof", show_value=True)
    return ucb_gap, ucb_step


@app.cell(hide_code=True)
def _(ucb_gap, ucb_step):
    _n = np.unique(np.geomspace(10, 100_000, 60).astype(int))
    _most = np.minimum(_n, 8 * np.log(_n) / ucb_gap.value**2)
    _data = pd.DataFrame({"N": np.r_[_n, _n], "tries": np.r_[_most, _n], "line": ["UCT: at most about"] * len(_n) + ["every round"] * len(_n)})
    _picture = (
        alt.Chart(_data)
        .mark_line(strokeWidth=3)
        .encode(
            x=alt.X("N", scale=alt.Scale(type="log"), title="rounds N", axis=alt.Axis(values=[10, 100, 1000, 10000, 100000], format="~s")),
            y=alt.Y("tries", scale=alt.Scale(type="log"), title="tries of the bad machine", axis=alt.Axis(values=[10, 100, 1000, 10000, 100000], format="~s")),
            color=alt.Color("line", scale=alt.Scale(domain=["UCT: at most about", "every round"], range=[TRY, DULL]), legend=alt.Legend(orient="top", title=None)),
        )
        .properties(width=230, height=190)
    )
    mo.vstack(
        [
            mo.md(r"**How much time can a bad machine waste?** Take $c = \sqrt2$ and a machine that is worse than the best one by $\Delta$."),
            reveal(
                ucb_step,
                [
                    r"[Hoeffding's inequality](https://en.wikipedia.org/wiki/Hoeffding%27s_inequality): after $n$ tries, an average is off by more than $b$, in one given direction, with chance at most $e^{-2nb^2}$.",
                    r"Put in the bonus, $b = \sqrt{2\ln N / n}$: the chance is at most $e^{-4\ln N} = N^{-4}$. Tiny.",
                    r"Otherwise: the best machine's score is at least its true odds $\mu^*$, and the bad one's is at most $(\mu^* - \Delta) + 2b$.",
                    r"So the bad machine can win the comparison only if $2b \ge \Delta$, that is $\;n \le \dfrac{8\ln N}{\Delta^2}$.",
                    rf"Tries wasted on it grow only like $\ln N$, plus a small constant for the unlucky cases. Here: ${8 * log(10_000) / ucb_gap.value**2:,.0f}$ of the first 10,000 at most. $\;\blacksquare$",
                ],
                mo.vstack([ucb_gap, _picture]),
            ),
            mo.md(
                "This is [UCB1](https://doi.org/10.1023/A:1013689704352), and it assumes **fixed odds**. In a tree the odds drift while the subtree learns. "
                "[Kocsis and Szepesvári](https://doi.org/10.1007/11871842_29) argued that UCT still converges; "
                "[later work](https://arxiv.org/abs/1902.05213) found that proof incomplete, and proved it for a different bonus."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    curiosity = mo.ui.slider(steps=list(BY_C), value=1.4, label="curiosity $c$", show_value=True)
    return (curiosity,)


@app.cell(hide_code=True)
def _(curiosity):
    _names = [f"c = {c}" for c in BY_C]
    _series = dict(zip(_names, BY_C.values(), strict=True))
    _colors = [TRY if c == curiosity.value else "#8a8f9850" for c in BY_C]
    _text = {
        0.0: "**Greedy** gets stuck below one half, for good: after one unlucky game, a good reply is never tried again.",
        3.0: "**Too curious:** it keeps checking moves that are already known to be bad.",
    }.get(curiosity.value, "Any moderate curiosity gets there in the end. The best value depends on the game, so in practice $c$ is tuned.")
    mo.vstack([mo.md("**Back in the game.** The same rule, now at every node of the tree:"), curiosity, growth(_series, ROUNDS, _names, _colors), mo.md(_text)])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Write it down

    The four steps and one formula are the whole algorithm. First the rules, then the search. Both run in this page.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs({"The search": code(UCT), "The model (rules of the game)": code(GAME)})
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Two details cause most bugs:

    - **Whose points?** `W` counts points for the player who moved *into* the node. Then each parent simply takes its best child, for both sides.
    - **Which move at the end?** The one with the most visits. A 100% win rate can come from one lucky game.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
            def uct(W, N, parent_N, c):
                # log, sqrt and inf are ready to use
                return W / N
        """).strip(),
        language="python",
        debounce=True,
    )
    mo.vstack([mo.md("**Your turn.** Complete the score. A move that was never tried (`N = 0`) must come first."), editor])
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _cases = [(3, 4, 10, 1.4), (0, 5, 50, 1.4), (7, 7, 7, 0.0), (0, 0, 3, 1.4)]
    try:
        _got = run_reader_code(editor.value, "uct", _cases)
        _want = [w / n + c * sqrt(log(p) / n) if n else inf for w, n, p, c in _cases]
        _miss = [i for i, (g, w) in enumerate(zip(_got, _want, strict=True)) if not (g == w or abs(g - w) < 1e-9)]
        _ok = not _miss
        _message = "All tests pass. This is the line that turns a pile of random games into a search."
        if _miss:
            _i = _miss[0]
            _message = f"Not yet: uct{_cases[_i]} should be {_want[_i]:.3f}, but it gives {_got[_i]:.3f}."
    except ZeroDivisionError:
        _ok, _message = False, "Dividing by zero: what should a move with N = 0 score? Hint: inf."
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        _ok, _message = False, f"{type(error).__name__}: {error}"
    mo.callout(_message, kind="success" if _ok else "warn")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Three ways to store the tree.** Tap a node, or a row in a table.
    """)
    return


@app.cell(hide_code=True)
def _():
    random.seed(431)
    _, _root = mc.search(START, 24, 0.5)
    _order, _i = [_root], 0
    while _i < len(_order):
        _order.extend(_order[_i].children)
        _i += 1
    _number = {id(n): i for i, n in enumerate(_order)}
    _nodes = [[_number[id(n.parent)] if n.parent else -1, -1 if n.move is None else n.move, n.board, n.N, n.W] for n in _order]
    _boards = [n[2] for n in _nodes]
    _twin = next(i for i, b in enumerate(_boards) if _boards.count(b) > 1)
    mo.ui.anywidget(Shelf(nodes=_nodes, first=_twin))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | | Good at | Bad at | Used when |
    | :--- | :--- | :--- | :--- |
    | **Objects** | easy to write and debug | memory jumps, slow in Python | learning, small searches |
    | **Arrays** | scoring all children at once, many searches in parallel on a GPU | fixed size, harder to read | large systems, such as [mctx](https://github.com/google-deepmind/mctx) |
    | **Dictionary** (transposition table) | each position is stored and learned about **once** | backup must handle several parents | games where move orders meet |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Arrays": mo.vstack([mo.md("`child[node, move]` holds a node number instead of a pointer."), code(ARRAYS)]),
            "Dictionary: a graph instead of a tree": mo.vstack(
                [
                    mo.md(
                        "Adding a result to every parent would count it twice or miss some. So each node **recomputes** its value from its children, "
                        "as [KataGo explains](https://github.com/lightvector/KataGo/blob/master/docs/GraphSearch.md)."
                    ),
                    code(GRAPH),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    _levels = [[START]]
    while _levels[-1]:
        _levels.append([mc.play(b, m) for b in _levels[-1] for m in mc.moves(b)])
    _data = pd.DataFrame(
        [{"moves ahead": d, "count": n, "stored as": k} for d, b in enumerate(_levels[:-1]) for k, n in (("tree nodes", len(b)), ("different positions", len(set(b))))]
    )
    _tree, _graph = sum(map(len, _levels)), sum(len(set(b)) for b in _levels)
    mo.vstack(
        [
            alt.Chart(_data)
            .mark_bar()
            .encode(
                x=alt.X("moves ahead:O", axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("stored as:N", sort=["tree nodes", "different positions"]),
                y=alt.Y("count", title="how many"),
                color=alt.Color("stored as:N", scale=alt.Scale(domain=["tree nodes", "different positions"], range=[DULL, TRUE]), legend=alt.Legend(orient="top", title=None)),
                tooltip=["moves ahead", "stored as", "count"],
            )
            .properties(width=560, height=180),
            mo.md(f"The full tree from our position has **{_tree:,}** nodes, but only **{_graph}** different positions."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Where it falls short, and the repairs

    Plain MCTS works on our tiny board. In Go, with about 250 moves per position and 150 moves per game, four things hurt. Each repair below changes one or more of the four steps.

    ### Too many moves, and random games are noise

    Trying every move once is already too much. **AlphaGo's repair:** a learned *hunch* $P_a$ says which moves deserve a try, and a learned *judge* scores a position without playing it out.

    $$\text{PUCT}(a) = \frac{W_a}{N_a} + c\,P_a\,\frac{\sqrt{N}}{1 + N_a}$$
    """)
    return


@app.cell(hide_code=True)
def _():
    hunch = mo.ui.anywidget(Hunch(labels=[str(m) for m in mc.moves(START)], weights=[4, 4, 4, 4, 4, 4]))
    judge = mo.ui.radio(["one random game", "a judge"], value="one random game", label="a new position is scored by", inline=True)
    blur = mo.ui.slider(0, 0.6, 0.05, value=0.2, label="the judge's typical error", show_value=True)
    zero_rounds = mo.ui.slider(steps=[5, 10, 20, 40, 80, 160, 320], value=20, label="rounds", show_value=True)
    return blur, hunch, judge, zero_rounds


@app.cell(hide_code=True)
def _(blur, hunch, judge, zero_rounds):
    _options = list(mc.moves(START))
    _weights = np.array(hunch.value["weights"], dtype=float)
    _prior = dict(zip(_options, (_weights / _weights.sum()).tolist(), strict=True))
    _, _worth = solve()

    def _net(board):
        options, me = mc.moves(board), mc.turn(board)
        if not options:
            return {}, mc.score(board, me)
        if judge.value == "a judge":
            value = _worth(board) if me == "O" else 1 - _worth(board)
            value = min(1, max(0, value + random.gauss(0, blur.value)))
        else:
            value = mc.score(mc.simulate(board), me)
        return (_prior if board == START else {m: 1 / len(options) for m in options}), value

    random.seed(7)
    _picks, _visits = [], dict.fromkeys(_options, 0)
    for _ in range(30):
        _move, _root = mc.zero_search(START, zero_rounds.value, _net)
        _picks.append(_move)
        for _m, _e in _root.edges.items():
            _visits[_m] += _e.N / 30
    _right = _picks.count(1) / 30
    _data = pd.DataFrame({"square": [str(m) for m in _options], "visits": list(_visits.values()), "best": [m == 1 for m in _options]})
    _chart = (
        alt.Chart(_data)
        .mark_bar(size=34)
        .encode(
            x=alt.X("square", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("visits", title="average visits"),
            color=alt.Color("best", scale=alt.Scale(domain=[True, False], range=[TRUE, DULL]), legend=None),
            tooltip=["square", alt.Tooltip("visits", format=".1f")],
        )
        .properties(width=270, height=165, title="Where the rounds went")
    )
    _say = "Try **Good hunch**, then **Wrong hunch**."
    if _prior[1] > 0.3 and _right > 0.9:
        _say = "A good hunch needs only a handful of rounds."
    elif _prior[1] < 0.05:
        _say = (
            "A wrong hunch wastes the rounds." if _right < 0.5 else "Even this hunch was corrected. PUCT never rules a move out as long as $P_a > 0$."
        )
    elif judge.value == "a judge" and _right > 0.9:
        _say = "A judge can be quite wrong and still beat a random game."
    mo.vstack(
        [
            mo.md("**Drag the hunch**"),
            mo.hstack([hunch, _chart], justify="start", align="start", gap=2, wrap=True),
            mo.hstack([judge, blur], justify="start", wrap=True),
            zero_rounds,
            mo.callout(mo.md(f"**{_right:.0%}** of 30 searches pick square 1 (green). {_say}"), kind="success" if _right > 0.9 else "warn" if _right > 0.4 else "danger"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Code: AlphaZero's search": mo.vstack(
                [
                    mo.md(
                        "`net(board)` returns the hunch and the judge's value for the player to move. "
                        "[AlphaGo](https://www.nature.com/articles/nature16961) mixed the judge with random games; "
                        "[AlphaGo Zero](https://www.nature.com/articles/nature24270) dropped them. `1 +` under the root makes the hunch count from the very first round."
                    ),
                    code(ZERO),
                ]
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Averages forget what is certain

    After square 2, X wins at once. That is a fact, yet the average still remembers every random game from before the search found out.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof_rounds = mo.ui.slider(steps=[10, 20, 30, 50, 100, 200, 500, 1000, 2000], value=100, label="rounds", show_value=True)
    return (proof_rounds,)


@app.cell(hide_code=True)
def _(proof_rounds):
    _exact, _ = solve()
    random.seed(11)
    _, _plain = mc.search(START, proof_rounds.value)
    random.seed(11)
    _, _solver = mc.solver_search(START, proof_rounds.value)
    _rows = []
    for _name, _root in (("plain average", _plain), ("with proofs", _solver)):
        for _k in _root.children:
            _proof = getattr(_k, "proof", None)
            _rows.append(
                {
                    "search": _name,
                    "square": str(_k.move),
                    "value": _k.W / _k.N if _proof is None else _proof,
                    "truth": _exact[_k.move],
                    "mark": "" if _proof is None else "proven",
                    "state": "average" if _proof is None else "proven",
                }
            )
    _base = alt.Chart(pd.DataFrame(_rows)).encode(x=alt.X("square:N", axis=alt.Axis(labelAngle=0)))
    _bars = _base.mark_bar(size=26).encode(
        y=alt.Y("value", title="value of each first move", scale=alt.Scale(domain=[0, 0.8])),
        color=alt.Color("state", scale=alt.Scale(domain=["average", "proven"], range=[YOU, TRUE]), legend=None),
    )
    _ticks = _base.mark_tick(color=TRUE, thickness=4, size=34).encode(y=alt.Y("truth", title="value of each first move"))
    _marks = _base.mark_text(dy=-10, color=TRUE, fontWeight="bold", fontSize=10).encode(y=alt.Y("truth", title="value of each first move"), text="mark")
    _done = _solver.N
    mo.vstack(
        [
            proof_rounds,
            (_bars + _ticks + _marks).properties(width=270, height=170).facet(column=alt.Column("search", title=None)),
            mo.md(
                "Green ticks: the truth. "
                + (f"The solver **stopped after {_done} rounds**: every first move is settled." if _solver.proof is not None else "**MCTS-Solver** marks a node as proven, and never visits it again.")
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            growth(REPAIRED, ROUNDS, list(REPAIRED), [DULL, YOU, TRUE]),
            mo.md("The dictionary from section 4 helps a little on this board. Proofs help a lot, because the end of the game is near."),
            mo.accordion(
                {
                    "Code: MCTS-Solver": mo.vstack(
                        [
                            mo.md(
                                "One winning reply proves a move is lost. Proving a win needs *every* reply. The idea is from [Winands and others, 2008](https://staff.ru.is/yngvi/pdf/WinandsBS08.pdf); "
                                "this version also proves draws. Given time, it proves that tic-tac-toe is a draw from the empty board."
                            ),
                            code(SOLVER),
                        ]
                    ),
                    "How bad can averages get? A trap tree": mo.vstack(
                        [
                            mo.md(
                                r"At each level: stop now for a decent prize, or go one deeper. Prizes shrink on the way down, and only the very bottom pays 1. The averages point away from the bottom."
                            ),
                            alt.Chart(pd.DataFrame({"depth": list(TRAP), "rounds": list(TRAP.values())}))
                            .mark_line(color=BAD, strokeWidth=3, point=alt.OverlayMarkDef(color=BAD, size=80))
                            .encode(
                                x=alt.X("depth:O", title="depth of the trap", axis=alt.Axis(labelAngle=0)),
                                y=alt.Y("rounds", scale=alt.Scale(type="log", domain=[1, 100000]), title="rounds to reach the bottom", axis=alt.Axis(values=[1, 10, 100, 1000, 10000, 100000], format="~s")),
                                tooltip=["depth", "rounds"],
                            )
                            .properties(width=420, height=180),
                            mo.md(
                                "At depth 8, two million rounds were not enough. [Coquelin and Munos](https://arxiv.org/abs/cs/0703062) built this tree and proved that UCT's worst case is that bad. "
                                "[Power-UCT](https://arxiv.org/abs/1911.00384) backs up something between the average and the maximum, to react faster."
                            ),
                        ]
                    ),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Too few rounds to try everything

    With a slow network, you may afford 2 rounds for 200 moves. If you always test the likeliest moves first, the search can be **worse than no search**. The example below starts from the one in the [Gumbel MuZero paper](https://openreview.net/forum?id=bERaNdoegnO): three moves, two rounds, and only move C is any good.
    """)
    return


@app.cell(hide_code=True)
def _():
    draw_number = mo.ui.slider(1, 30, 1, value=1, label="draw new luck", show_value=True)
    good_hunch = mo.ui.slider(0.02, 0.9, 0.02, value=0.2, label="hunch for C", show_value=True)
    gumbel_step = mo.ui.slider(1, 5, 1, value=1, label="reveal proof", show_value=True)
    return draw_number, good_hunch, gumbel_step


@app.cell(hide_code=True)
def _(draw_number, good_hunch):
    _c = good_hunch.value
    _p = np.array([(1 - _c) * 5 / 8, (1 - _c) * 3 / 8, _c])
    _q = np.array([0.0, 0.0, 1.0])
    _luck = -np.log(-np.log(np.random.default_rng(3).random((4000, 3))))
    _keys = np.log(_p) + _luck
    _tested = np.argsort(-_keys, axis=1)[:, :2]
    _best = np.take_along_axis(_keys + 5 * _q, _tested, 1).argmax(1)
    _gumbel = _q[_tested[np.arange(4000), _best]].mean()
    _likeliest = _q[np.argsort(-_p, kind="stable")[:2]].max()
    _g, _key = _luck[draw_number.value - 1], _keys[draw_number.value - 1]
    _in = set(_tested[draw_number.value - 1].tolist())
    _win = max(_in, key=lambda i: _key[i] + 5 * _q[i])
    _rows = "\n".join(
        f"| {'**' if i == _win else ''}{'ABC'[i]}{'** ← plays' if i == _win else ''} | {_p[i]:.2f} | {np.log(_p[i]):.2f} | {_g[i]:+.2f} | {_key[i]:+.2f} | {'yes' if i in _in else '–'} | {f'{_q[i]:.0f}' if i in _in else '?'} |"
        for i in range(3)
    )
    _bars = (
        alt.Chart(pd.DataFrame({"method": ["the hunch alone", "test the 2 likeliest", "Gumbel: test 2 lucky ones"], "score": [_p @ _q, _likeliest, _gumbel]}))
        .mark_bar(size=24)
        .encode(
            y=alt.Y("method", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X("score", scale=alt.Scale(domain=[0, 1]), title="average score"),
            color=alt.Color("method", scale=alt.Scale(domain=["the hunch alone", "test the 2 likeliest", "Gumbel: test 2 lucky ones"], range=[DULL, BAD, TRY]), legend=None),
            tooltip=["method", alt.Tooltip("score", format=".2f")],
        )
        .properties(width=330, height=110)
    )
    _labels = _bars.mark_text(align="left", dx=5, color=DULL, fontWeight="bold").encode(text=alt.Text("score", format=".2f"))
    mo.vstack(
        [
            mo.hstack([draw_number, good_hunch], justify="start", wrap=True),
            mo.md(
                "| move | hunch $p$ | $\\ln p$ | luck $g$ | $\\ln p + g$ | tested? | result $q$ |\n| :--- | ---: | ---: | ---: | ---: | :---: | :---: |\n" + _rows
            ),
            _bars + _labels,
            mo.md(
                r"**Gumbel's trick:** add random luck $g = -\ln(-\ln u)$, with $u$ uniform between 0 and 1. The highest $\ln p + g$ is then a fair draw from the hunch, and the top two are two *different* draws."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(gumbel_step):
    mo.vstack(
        [
            mo.md("**Why it can't do worse than the hunch.** Assume the tests give the true scores $q$."),
            reveal(
                gumbel_step,
                [
                    r"Let $B$ have the highest $g + \ln p$. It is always among the tested moves, and it is a fair draw from the hunch.",
                    r"Play the tested move $A$ with the highest $g + \ln p + \sigma(q)$, where $\sigma$ is any increasing function.",
                    r"$A$ won: $\;g_A + \ln p_A + \sigma(q_A) \;\ge\; g_B + \ln p_B + \sigma(q_B)$.",
                    r"$B$ led before: $\;g_B + \ln p_B \;\ge\; g_A + \ln p_A$. Add both lines: $\;\sigma(q_A) \ge \sigma(q_B)$, so $q_A \ge q_B$.",
                    r"This holds for every draw of luck, so also on average: $\;\mathbb E[q_A] \ge \mathbb E[q_B] = \sum_a p_a q_a$, the score of the hunch. $\;\blacksquare$",
                ],
            ),
            mo.accordion(
                {
                    "Code: Gumbel search at the root": mo.vstack(
                        [
                            mo.md(
                                "The rounds are shared by **sequential halving**: test all candidates equally, drop the worse half, repeat. "
                                "Simplified: the paper also changes the choice deeper in the tree, and estimates untested moves more carefully. "
                                "The constant 50 is the paper's; `scale=0.1` is the default in DeepMind's mctx library."
                            ),
                            code(GUMBEL),
                        ]
                    )
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. No rulebook, or a roll of the dice

    So far the model was perfect. A robot, or a player of a new video game, has no rulebook: it must **learn** the model from what it sees, then plan inside it.

    Here the model knows how pieces are placed, but must learn which lines win. Right now it has missed one.
    """)
    return


@app.cell(hide_code=True)
def _():
    dream = mo.ui.anywidget(Dream(known=[True] * 4 + [False] + [True] * 3))
    return (dream,)


@app.cell(hide_code=True)
def _(dream):
    _known = dream.value["known"]
    _world = {}
    exec(WORLD, _world)  # noqa: S102
    _world["LINES"][:] = [line for line, k in zip(mc.LINES, _known, strict=True) if k]
    random.seed(5)
    _move, _root = _world["search"](START, 600, 1.0)
    _best = max(_root.children, key=lambda k: k.N)
    _exact, _ = solve()
    _data = pd.DataFrame([{"square": str(k.move), "visits": k.N, "played": k.move == _move} for k in _root.children])
    _chart = (
        alt.Chart(_data)
        .mark_bar(size=30)
        .encode(
            x=alt.X("square:N", axis=alt.Axis(labelAngle=0)),
            y="visits",
            color=alt.Color("played", scale=alt.Scale(domain=[True, False], range=[YOU, DULL]), legend=None),
        )
        .properties(width=250, height=150, title="Search inside the learned model")
    )
    _truth = _exact[_move]
    _missing = 8 - sum(_known)
    if _truth == 0:
        _say = f"The plan looks fine **in the model** ({_best.W / _best.N:.0%}). In the real game, X completes 1-4-7 and you lose."
    elif not _known[4]:
        _say = "Right square, but only by **luck**: this model doesn't know that X is about to win with 1-4-7."
    elif _missing:
        _say = f"The model misses {_missing} line{'s' * (_missing > 1)}, yet the move is right. **It only has to be right about what matters here.**"
    else:
        _say = "A perfect model and enough rounds: the right move."
    mo.vstack(
        [
            mo.hstack([dream, mo.vstack([_chart, mo.md(f"It plays **square {_move}**. True worth: **{_truth:.1f}**.")])], justify="start", align="center", gap=2, wrap=True),
            mo.callout(mo.md(_say), kind="danger" if _truth == 0 else "success"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**[MuZero](https://arxiv.org/abs/1911.08265)** takes that last point seriously. Its model never tries to redraw the board. "
                "It is trained only so that its rewards, values and hunches come out right."
            ),
            mo.mermaid("""
            graph LR
                O["what you see"] -->|"h: encode"| S0["hidden state 0"]
                S0 -->|"g: imagine move a"| S1["hidden state 1<br/>+ reward"]
                S1 -->|"g: imagine move b"| S2["hidden state 2<br/>+ reward"]
                S0 -->|"f"| P0["hunch, value"]
                S1 -->|"f"| P1["hunch, value"]
                S2 -->|"f"| P2["hunch, value"]
            """),
            mo.md(r"""
            | In our code | In MuZero |
            | :--- | :--- |
            | `board` | hidden state: numbers with no fixed meaning |
            | `play(board, move)` | learned network $g$ |
            | `net(board)` | learned network $f$ |
            | `moves(board)` | the real rules, at the root only |
            | search | PUCT, almost unchanged |

            Small errors in $g$ grow with every imagined step. [EfficientZero](https://arxiv.org/abs/2111.00210) also trains each imagined state to match the state that really came next, and passed average human scores with two hours of play per Atari game.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### When the world rolls dice

    Suppose X is clumsy: sometimes its hand slips and the mark lands on a random free square. A model with one fixed answer per move can't say that. **Chance nodes** can.
    """)
    return


@app.cell(hide_code=True)
def _():
    slip = mo.ui.slider(0, 0.9, 0.05, value=0.6, label="how often X slips", show_value=True)
    draw_worth = mo.ui.slider(0, 0.5, 0.05, value=0.1, label="what a draw is worth", show_value=True)
    return draw_worth, slip


@app.cell(hide_code=True)
def _(draw_worth, slip):
    _rigid, _ = solve(0.0, draw_worth.value)
    _true, _ = solve(slip.value, draw_worth.value)
    random.seed(2)
    _found, _root = mc.sloppy_search(START, 5000, slip.value, draw_worth.value)
    _guess = {k.move: k.W / k.N for k in _root.children}
    _names = ["one fixed answer", "search with chance nodes", "truth"]
    _data = pd.DataFrame(
        [{"square": str(m), "worth": d[m], "model": n} for n, d in zip(_names, (_rigid, _guess, _true), strict=True) for m in _true]
    )
    _chart = (
        alt.Chart(_data)
        .mark_bar()
        .encode(
            x=alt.X("square:N", axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("model:N", sort=_names),
            y=alt.Y("worth", title="worth of each first move"),
            color=alt.Color("model:N", scale=alt.Scale(domain=_names, range=[BAD, YOU, TRUE]), legend=alt.Legend(orient="top", title=None, labelLimit=220)),
            tooltip=["square", "model", alt.Tooltip("worth", format=".2f")],
        )
        .properties(width=560, height=190)
    )
    _top = max(_true.values())
    _best = [m for m in _true if _true[m] > _top - 1e-9]
    if max(_rigid.values()) == 0:
        _say = "With one fixed answer, every move looks hopeless, so it can't choose at all."
    else:
        _say = "With one fixed answer, X never slips, so the model always blocks at square 1."
    _say += f" The truth: play **square {_best[0]}**." if len(_best) == 1 else " Here that is the truth: X never slips."
    _say += f" The search with chance nodes picks **square {_found}**."
    if _found not in _best:
        _say += f" It gives away {_top - _true[_found]:.2f} points: the two moves are close, and averages are slow to settle (section 5)."
    mo.vstack([mo.hstack([slip, draw_worth], justify="start", wrap=True), _chart, mo.md(_say)])
    return


@app.cell(hide_code=True)
def _():
    dice_step = mo.ui.slider(1, 4, 1, value=1, label="reveal proof", show_value=True)
    return (dice_step,)


@app.cell(hide_code=True)
def _(dice_step):
    mo.vstack(
        [
            mo.md("**What a fixed plan gives away.** You act ($a$), chance strikes ($c$), you act again ($b$), and you score $R(a, c, b)$."),
            reveal(
                dice_step,
                [
                    r"A model without chance plans both moves now: $\;V_{\text{fixed}} = \max_a \max_b\, \mathbb E_c[R(a,c,b)]$.",
                    r"With chance nodes you see $c$ first: $\;V_{\text{wait}} = \max_a\, \mathbb E_c\big[\max_b R(a,c,b)\big]$.",
                    r"For any fixed $b$ and every $c$: $\;R(a,c,b) \le \max_{b'} R(a,c,b')$. Averaging over $c$ keeps the inequality.",
                    r"Take the best $b$, then the best $a$: $\;V_{\text{fixed}} \le V_{\text{wait}}$. They differ when your best answer depends on the dice. $\;\blacksquare$",
                ],
            ),
            mo.accordion(
                {
                    "Code: a search with chance": mo.vstack(
                        [
                            mo.md(
                                "At a chance step nobody chooses, so there is no bonus: the outcome is drawn. "
                                "[Stochastic MuZero](https://openreview.net/forum?id=X6D9bAHhBQ1) learns the outcomes and their odds as well."
                            ),
                            code(CHANCE),
                        ]
                    )
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Putting it together: a search that teaches itself

    Search turns a hunch into a better one. So let the hunch **imitate the search**, then search again with the new hunch. This loop is AlphaZero.

    Below, both the hunch and the judge start knowing nothing and learn from 150 games against themselves. Real systems use a neural network; two small tables are enough here.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab_rounds = mo.ui.slider(steps=[1, 2, 3, 4, 6, 8, 12, 16], value=2, label="search rounds per move", show_value=True)
    lab_how = mo.ui.radio(["visit counts (AlphaZero)", "Gumbel"], value="visit counts (AlphaZero)", label="the hunch learns from", inline=True)
    lab_seed = mo.ui.slider(1, 20, 1, value=3, label="another run", show_value=True)
    return lab_how, lab_rounds, lab_seed


@app.cell(hide_code=True)
def _(lab_how, lab_rounds, lab_seed):
    _gumbel = lab_how.value == "Gumbel"
    _history = self_play(150, lab_rounds.value, _gumbel, lab_seed.value)
    _data = pd.DataFrame([{"game": g, "square": str(m), "hunch": p} for g, h in enumerate(_history) if g % 5 == 0 for m, p in h.items()])
    _squares = [str(m) for m in mc.moves(START)]
    _chart = (
        alt.Chart(_data)
        .mark_line(strokeWidth=3)
        .encode(
            x=alt.X("game", title="games of self-play", scale=alt.Scale(domain=[0, 150])),
            y=alt.Y("hunch", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="hunch before any search"),
            color=alt.Color("square", scale=alt.Scale(domain=_squares, range=["#a3a8b0", TRUE, BAD, "#c49a6c", "#7d8fb3", "#b08bb0"]), legend=alt.Legend(title="square")),
            tooltip=["game", "square", alt.Tooltip("hunch", format=".0%")],
        )
        .properties(width=520, height=210)
    )
    _final = _history[-1]
    _top = max(_final, key=_final.get)
    _odds = SELF_PLAY["Gumbel" if _gumbel else "visit counts"][lab_rounds.value]
    _solved = _final[1] > 0.5 and lab_rounds.value <= 2
    if _solved:
        _text = "Solved: it learned to block, with almost no search per move. Check that it isn't luck: try other runs."
    elif _final[1] > 0.5:
        _text = "It learned to block at square 1. **Challenge:** do it with only 2 rounds per move, reliably."
    else:
        _text = f"It taught itself to play **square {_top}**, which loses. With so few rounds the search never tests every move. What could you change?"
    mo.vstack(
        [
            mo.hstack([lab_rounds, lab_seed], justify="start", wrap=True),
            lab_how,
            _chart,
            mo.callout(mo.md(_text), kind="success" if _solved else "info" if _final[1] > 0.5 else "danger"),
            mo.md(f"With these settings, **{_odds:.0%}** of 200 runs ended with a hunch for square 1."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### The map: weak spot, step, repair

    | Weak spot | Step it changes | Repair | Where |
    | :--- | :--- | :--- | :--- |
    | Hundreds of legal moves | select | learned hunch in the bonus (PUCT) | [AlphaGo](https://www.nature.com/articles/nature16961) |
    | Moves form a continuous range | expand | search a sampled handful of them | [Sampled MuZero](https://arxiv.org/abs/2104.06303) |
    | A new node knows nothing | back up | share results of the same move across a subtree | [RAVE](https://research.google/pubs/monte-carlo-tree-search-and-rapid-action-value-estimation-in-computer-go/) |
    | Random games are noise | simulate | learned judge | [AlphaGo Zero](https://www.nature.com/articles/nature24270) |
    | Averages react slowly | back up | proofs; between average and maximum | [MCTS-Solver](https://staff.ru.is/yngvi/pdf/WinandsBS08.pdf), [Power-UCT](https://arxiv.org/abs/1911.00384) |
    | Averages hide how unsure they are | back up | pass uncertainty up the tree too | [Wasserstein MCTS](https://arxiv.org/abs/2309.10737) |
    | The same position many times | expand, back up | one node per position | [Graph search](https://arxiv.org/abs/2012.11045) |
    | Too few rounds | select, final choice | Gumbel luck, sequential halving | [Gumbel MuZero](https://openreview.net/forum?id=bERaNdoegnO) |
    | Unknown rules | the model | learn what matters for planning | [MuZero](https://arxiv.org/abs/1911.08265) |
    | Dice | select | chance nodes | [Stochastic MuZero](https://openreview.net/forum?id=X6D9bAHhBQ1) |

    Not covered: games with hidden cards, where one position is not enough to plan from, and training real networks.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Your search misbehaves. Match each symptom to its best first repair.",
            left=[
                "It keeps exploring a move that loses by force in one step",
                "Self-play with 2 rounds per move settles on a bad move",
                "It plans perfectly for a world that doesn't exist",
                "Half of the memory holds copies of the same positions",
            ],
            right=["One node per position", "Improve the learned model", "Keep proofs (solver)", "Gumbel search"],
            correct_matches={0: 2, 1: 3, 2: 1, 3: 0},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        ConceptMapWidget(
            "Connect the ideas from this lesson",
            ["model", "selection", "backup", "hunch"],
            ["imagines moves for", "guides", "feeds results to"],
            [
                {"from": "model", "to": "selection", "label": "imagines moves for"},
                {"from": "hunch", "to": "selection", "label": "guides"},
                {"from": "backup", "to": "selection", "label": "feeds results to"},
            ],
        )
    )
    return


if __name__ == "__main__":
    app.run()
