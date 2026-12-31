# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "altair",
#     "anywidget",
#     "marimo",
#     "marimo-learn",
#     "pandas",
#     "traitlets",
#     "wigglystuff",
# ]
#
# [tool.curriculum]
# title = "Inside an interpreter: how Python runs your program"
# summary = "Step a small virtual machine through real code, cut objects loose, watch an instruction rewrite itself, then open up the Python running in this page and see how it differs from a compiler."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Inside an interpreter")

with app.setup:
    import ast
    import dis
    import html
    import sys
    import types
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = code, gold = what runs right now, green = values,
    # purple = names and slots, pink = machine code, red = wasted or wrong, grey = everything else.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { none: "#8a8f98", code: "#2f7fe0", value: "#15a88a", name: "#7c5cd6", now: "#c79200", native: "#d6409f", bad: "#e0442e" };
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
    // Run `tick` on a timer until it returns false. Returns a stop function.
    const loop = (tick, ms) => { let id = setInterval(() => { if (tick() === false) stop(); }, ms); const stop = () => { clearInterval(id); id = 0; }; return stop; };
    const path = pts => pts.map(p => p.map(v => v.toFixed(1)).join(",")).join(" ");
    const arrow = (g, x1, y1, x2, y2, color, w = 2) => {
      g.append(make("line", { x1, y1, x2, y2, stroke: color, "stroke-width": w }));
      const a = Math.atan2(y2 - y1, x2 - x1), h = 3 + 2 * w; if (Math.hypot(x2 - x1, y2 - y1) < 2) return;
      g.append(make("polygon", { fill: color, points: path([[x2, y2], [x2 - h * Math.cos(a - .5), y2 - h * Math.sin(a - .5)], [x2 - h * Math.cos(a + .5), y2 - h * Math.sin(a + .5)]]) }));
    };
    // Text and rectangles; a row of buttons for one trait; a shape that acts as a button.
    const kit = into => ({ T: (x, y, t, a = {}) => { const n = make("text", { x, y, ...a }, t); into.append(n); return n; },
      R: (x, y, width, height, fill, o = 1, a = {}) => { const n = make("rect", { x, y, width: Math.max(0, width), height: Math.max(0, height), rx: 3, fill, "fill-opacity": o, ...a }); into.append(n); return n; } });
    const choice = (model, key, list) => { const bar = div("bar"), all = list.map(([v, t]) => { const b = button(t, () => { model.set(key, v); model.save_changes(); }); bar.append(b); return [v, b]; });
      return [bar, () => all.forEach(([v, b]) => b.setAttribute("aria-pressed", v === model.get(key)))]; };
    const press = (node, act) => { node.setAttribute("tabindex", 0); node.setAttribute("role", "button"); node.style.cursor = "pointer"; node.addEventListener("click", act);
      node.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); } }); return node; };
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
    .pg .eq { font: 600 17px ui-monospace, monospace; } .pg code { font: 12.5px ui-monospace, monospace; overflow-wrap: anywhere; }
    .pg .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; }
    """

    # Fastest of several runs. Apple M2 Max, CPython 3.14, Clang 23. Milliseconds; per parcel for py and c.
    MEASURED = {"clang": 150.7, "start_c": 2.1, "start_py": 16.5, "py": 27.9e-6, "c": 0.144e-6}

    # Nanoseconds per statement of a long program: tree in order, tree scattered, flat list.
    GROWING = [
        (100, 10.56, 10.48, 5.26),
        (1000, 10.54, 10.74, 5.33),
        (10000, 10.97, 11.53, 5.14),
        (100000, 10.74, 78.72, 5.16),
        (1000000, 10.86, 118.5, 5.49),
    ]

    # Nanoseconds per parcel for the same sum on small engines written in C.
    ENGINES = [
        ("tree, names in a hash table, boxed numbers", 36.7, "interpreted"),
        ("+ flat list", 38.6, "interpreted"),
        ("+ numbered slots", 35.0, "interpreted"),
        ("+ numbers without boxes", 12.5, "interpreted"),
        ("+ a jump after every instruction", 8.5, "interpreted"),
        ("+ specialised and joined instructions", 8.1, "interpreted"),
        ("compiled, one parcel at a time", 0.60, "compiled"),
        ("compiled, all tricks (clang -O2)", 0.144, "compiled"),
    ]

    # The loop of total(), instruction by instruction, with the micro-steps CPython 3.14.2 cuts it
    # into. True marks the checks its optimizer removes. Bookkeeping steps are left out.
    TRACE = [
        (
            "FOR_ITER_LIST",
            "total",
            [
                ("_ITER_CHECK_LIST", False),
                ("_GUARD_NOT_EXHAUSTED_LIST", False),
                ("_ITER_NEXT_LIST", False),
            ],
        ),
        ("STORE_FAST p", "total", [("_STORE_FAST p", False)]),
        ("LOAD_FAST t", "total", [("_LOAD_FAST t", False)]),
        (
            "LOAD_GLOBAL_MODULE ship",
            "total",
            [("_LOAD_GLOBAL_MODULE ship", False), ("_PUSH_NULL", False)],
        ),
        ("LOAD_FAST p", "total", [("_LOAD_FAST p", False)]),
        (
            "CALL_PY_EXACT_ARGS",
            "total",
            [
                ("_CHECK_PEP_523", True),
                ("_CHECK_FUNCTION_VERSION", False),
                ("_CHECK_FUNCTION_EXACT_ARGS", False),
                ("_CHECK_STACK_SPACE", False),
                ("_CHECK_RECURSION_REMAINING", False),
                ("_INIT_CALL_PY_EXACT_ARGS", False),
                ("_SAVE_RETURN_OFFSET", False),
                ("_PUSH_FRAME", False),
            ],
        ),
        ("RESUME_CHECK", "ship", [("_RESUME_CHECK", False)]),
        ("LOAD_FAST price", "ship", [("_LOAD_FAST price", False)]),
        ("LOAD_SMALL_INT 2", "ship", [("_LOAD_SMALL_INT 2", False)]),
        (
            "BINARY_OP_ADD_INT",
            "ship",
            [("_GUARD_TOS_INT", True), ("_GUARD_NOS_INT", False), ("_BINARY_OP_ADD_INT", False)],
        ),
        ("RETURN_VALUE", "ship", [("_RETURN_VALUE", False)]),
        (
            "BINARY_OP_ADD_INT",
            "total",
            [("_GUARD_TOS_INT", True), ("_GUARD_NOS_INT", False), ("_BINARY_OP_ADD_INT", False)],
        ),
        ("STORE_FAST t", "total", [("_STORE_FAST t", False)]),
        ("JUMP_BACKWARD", "total", [("_CHECK_PERIODIC", False), ("_JUMP_TO_TOP", False)]),
    ]

    PROGRAM = dedent("""
    def ship(price):
        return price + 2

    def total(prices):
        t = 0
        for p in prices:
            t = t + ship(p)
        return t

    bill = total([3, 5])
    """).strip()

    TINY_SOURCE = r'''
    """A tiny interpreter for a small part of Python: a compiler, and a machine that runs its code."""

    import ast
    import operator

    DO = {
        "+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
        "//": operator.floordiv, "%": operator.mod, "[]": operator.getitem,
        "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
        "==": operator.eq, "!=": operator.ne,
    }  # fmt: skip
    SIGN = {
        ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//", ast.Mod: "%",
        ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
    }  # fmt: skip
    BUILTINS = {"len": len, "range": range, "abs": abs, "min": min, "max": max, "sum": sum}


    class Code:
        """What the compiler hands to the machine: a flat list of instructions, and its tables."""

        def __init__(self, name, slots=()):
            self.name, self.slots, self.inputs = name, list(slots), len(slots)
            self.consts, self.names = [], []
            self.ops, self.lines = [], []


    class Compiler:
        """Walks the tree once, children first, and writes the flat list."""

        def __init__(self, name, inputs=(), body=(), is_function=True):
            self.code, self.is_function, self.line = Code(name, inputs), is_function, 0
            if is_function:  # every name that is set in here gets a numbered slot
                for node in ast.walk(ast.Module(list(body), [])):
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                        self.number(self.code.slots, node.id)

        @staticmethod
        def number(table, item):
            for i, old in enumerate(table):
                if type(old) is type(item) and old == item:
                    return i
            table.append(item)
            return len(table) - 1

        def emit(self, op, arg=None):
            self.code.ops.append((op, arg))
            self.code.lines.append(self.line)
            return len(self.code.ops) - 1

        def patch(self, at):  # now we know where this jump lands
            self.code.ops[at] = (self.code.ops[at][0], len(self.code.ops))

        def name(self, kind, name):
            if self.is_function and name in self.code.slots:
                self.emit(kind + "_FAST", self.code.slots.index(name))
            else:
                self.emit(kind + "_GLOBAL", self.number(self.code.names, name))

        def block(self, statements):
            for node in statements:
                self.line = node.lineno
                self.statement(node)

        def statement(self, node):
            match node:
                case ast.Assign(targets=[ast.Name(id=name)], value=value):
                    self.value(value)
                    self.name("STORE", name)
                case ast.AugAssign(target=ast.Name(id=name), op=op, value=value):
                    self.name("LOAD", name)
                    self.value(value)
                    self.emit("BINARY_OP", SIGN[type(op)])
                    self.name("STORE", name)
                case ast.Expr(value=value):
                    self.value(value)
                    self.emit("POP_TOP")
                case ast.Return(value=value) if self.is_function:
                    self.value(value or ast.Constant(None))
                    self.emit("RETURN_VALUE")
                case ast.If(test=test, body=body, orelse=orelse):
                    self.value(test)
                    skip = self.emit("POP_JUMP_IF_FALSE")
                    self.block(body)
                    if orelse:
                        end = self.emit("JUMP")
                        self.patch(skip)
                        self.block(orelse)
                        skip = end
                    self.patch(skip)
                case ast.While(test=test, body=body, orelse=[]):
                    top = len(self.code.ops)
                    self.value(test)
                    leave = self.emit("POP_JUMP_IF_FALSE")
                    self.block(body)
                    self.emit("JUMP", top)
                    self.patch(leave)
                case ast.For(target=ast.Name(id=name), iter=items, body=body, orelse=[]):
                    self.value(items)
                    self.emit("GET_ITER")
                    top = self.emit("FOR_ITER")
                    self.name("STORE", name)
                    self.block(body)
                    self.emit("JUMP", top)
                    self.patch(top)
                case ast.FunctionDef(name=name, args=args, body=body) if not self.is_function:
                    if args.vararg or args.kwarg or args.kwonlyargs or args.defaults:
                        raise SyntaxError(f"line {node.lineno}: only plain inputs, please")
                    inner = Compiler(name, [a.arg for a in args.args], body)
                    self.emit("MAKE_FUNCTION", self.number(self.code.consts, inner.finish(body)))
                    self.name("STORE", name)
                case _:
                    raise SyntaxError(f"line {node.lineno}: this tiny compiler can't do that")

        def value(self, node):
            """Afterwards, the stack holds exactly one value more."""
            match node:
                case ast.Constant(value=value):
                    self.emit("LOAD_CONST", self.number(self.code.consts, value))
                case ast.Name(id=name):
                    self.name("LOAD", name)
                case ast.BinOp(left=a, op=op, right=b) if type(op) in SIGN:
                    self.value(a)
                    self.value(b)
                    self.emit("BINARY_OP", SIGN[type(op)])
                case ast.Compare(left=a, ops=[op], comparators=[b]) if type(op) in SIGN:
                    self.value(a)
                    self.value(b)
                    self.emit("COMPARE_OP", SIGN[type(op)])
                case ast.Subscript(value=a, slice=b):
                    self.value(a)
                    self.value(b)
                    self.emit("BINARY_OP", "[]")
                case ast.List(elts=items):
                    for item in items:
                        self.value(item)
                    self.emit("BUILD_LIST", len(items))
                case ast.Call(func=func, args=args, keywords=[]):
                    self.value(func)
                    for arg in args:
                        self.value(arg)
                    self.emit("CALL", len(args))
                case _:
                    raise SyntaxError(f"line {self.line}: this tiny compiler can't do that")

        def finish(self, body):
            self.block(body)
            self.emit("LOAD_CONST", self.number(self.code.consts, None))
            self.emit("RETURN_VALUE")
            return self.code


    def compile_source(source):
        body = ast.parse(source).body
        return Compiler("main", is_function=False).finish(body)


    class Function:
        def __init__(self, code):
            self.code = code


    class Frame:
        """One running call: where it is, its slots, its stack, and who called it."""

        def __init__(self, code, inputs, caller):
            self.code, self.caller, self.next = code, caller, 0
            self.slots = list(inputs) + [None] * (len(code.slots) - len(inputs))
            self.stack = []


    def run(code, watch=None):
        """The machine. `watch(frame, names)` is called before every instruction."""
        names, frame = {}, Frame(code, [], None)
        while True:
            if watch:
                watch(frame, names)
            op, arg = frame.code.ops[frame.next]  # fetch
            frame.next += 1
            stack = frame.stack
            match op:  # decide, then do
                case "LOAD_CONST":
                    stack.append(frame.code.consts[arg])
                case "LOAD_FAST":
                    stack.append(frame.slots[arg])
                case "STORE_FAST":
                    frame.slots[arg] = stack.pop()
                case "LOAD_GLOBAL":
                    name = frame.code.names[arg]
                    if name not in names and name not in BUILTINS:
                        raise NameError(f"name '{name}' is not defined")
                    stack.append(names[name] if name in names else BUILTINS[name])
                case "STORE_GLOBAL":
                    names[frame.code.names[arg]] = stack.pop()
                case "BINARY_OP" | "COMPARE_OP":
                    b, a = stack.pop(), stack.pop()
                    stack.append(DO[arg](a, b))
                case "BUILD_LIST":
                    items = [stack.pop() for _ in range(arg)]
                    stack.append(items[::-1])
                case "POP_TOP":
                    stack.pop()
                case "JUMP":
                    frame.next = arg
                case "POP_JUMP_IF_FALSE":
                    if not stack.pop():
                        frame.next = arg
                case "GET_ITER":
                    stack.append(iter(stack.pop()))
                case "FOR_ITER":
                    try:
                        stack.append(next(stack[-1]))
                    except StopIteration:
                        stack.pop()
                        frame.next = arg
                case "MAKE_FUNCTION":
                    stack.append(Function(frame.code.consts[arg]))
                case "CALL":
                    inputs = [stack.pop() for _ in range(arg)][::-1]
                    func = stack.pop()
                    if not isinstance(func, Function):
                        stack.append(func(*inputs))
                    elif len(inputs) != func.code.inputs:
                        raise TypeError(f"{func.code.name}() needs {func.code.inputs} inputs")
                    else:
                        frame = Frame(func.code, inputs, frame)  # just a new frame
                case "RETURN_VALUE":
                    value, frame = stack.pop(), frame.caller
                    if frame is None:
                        return names
                    frame.stack.append(value)
    '''
    TINY_SOURCE = dedent(TINY_SOURCE).strip() + "\n"

    # The page runs the very code it shows.
    TINY = types.ModuleType("tiny")
    exec(TINY_SOURCE, TINY.__dict__)  # noqa: S102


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
    """The lines of tiny.py from one definition to another."""
    return dedent(
        TINY_SOURCE[TINY_SOURCE.index(start) : TINY_SOURCE.index(end) if end else None]
    ).strip()


@app.function(hide_code=True)
def flatten(text, values):
    """A formula as tree, flat list, and the stack after every step, for the Flatten widget."""
    tree = ast.parse(text.strip() or "?", mode="eval").body
    nodes, column = [], 0

    def visit(node, depth):
        nonlocal column
        match node:
            case ast.BinOp(left=a, op=op, right=b) if type(op) in (ast.Add, ast.Sub, ast.Mult):
                left = visit(a, depth + 1)
                x, column = column, column + 1
                right = visit(b, depth + 1)
                nodes.append(
                    {"x": x, "y": depth, "text": TINY.SIGN[type(op)], "kids": [left, right]}
                )
            case ast.Name(id=name) if name in values:
                nodes.append({"x": column, "y": depth, "text": name, "kids": []})
                column += 1
            case ast.Constant(value=int(value)) if type(value) is int and value < 1000:
                nodes.append({"x": column, "y": depth, "text": str(value), "kids": []})
                column += 1
            case _:
                raise ValueError(
                    "use + - *, brackets, small whole numbers, and " + ", ".join(values)
                )
        return len(nodes) - 1

    visit(tree, 0)
    if max(n["y"] for n in nodes) > 5:
        raise ValueError(
            "this tree is too tall for the picture. Try pairs, as in (1 + 2) * (3 + 4)"
        )
    if len(nodes) > 15:
        raise ValueError("that is a bit long for this picture: use at most 8 numbers and names")
    for node in nodes:
        node["x"] = node["x"] / max(1, column - 1)
        node["y"] = node["y"] if max(n["y"] for n in nodes) else 1
    compiler = TINY.Compiler("formula", list(values), is_function=True)
    compiler.value(tree)
    code, stack, stacks = compiler.code, [], [[]]
    for op, arg in code.ops:
        if op == "BINARY_OP":
            b, a = stack.pop(), stack.pop()
            stack.append(TINY.DO[arg](a, b))
        else:
            stack.append(code.consts[arg] if op == "LOAD_CONST" else values[code.slots[arg]])
        stacks.append([str(v) for v in stack])
        stack = list(stack)
    return {
        "nodes": nodes,
        "code": [
            [op, arg if op == "BINARY_OP" else str(nodes[i]["text"])]
            for i, (op, arg) in enumerate(code.ops)
        ],
        "stacks": stacks,
        "depth": max(map(len, stacks)),
        "given": " and ".join(f"{k} = {v}" for k, v in values.items()),
    }


@app.function(hide_code=True)
def record(source, limit=600):
    """Run a program on tiny.py, and keep every step for the Machine widget."""
    main, codes, ids, steps = TINY.compile_source(source), [], {}, []

    def show(value):
        if isinstance(value, TINY.Function):
            return f"function {value.code.name}"
        if "iterator" in type(value).__name__:
            return f"iterator, {value.__length_hint__()} left"
        return repr(value)

    def number(code):
        if id(code) not in ids:
            ids[id(code)] = len(codes)
            args = {"LOAD_CONST": code.consts, "MAKE_FUNCTION": code.consts}
            args |= dict.fromkeys(("LOAD_FAST", "STORE_FAST"), code.slots)
            args |= dict.fromkeys(("LOAD_GLOBAL", "STORE_GLOBAL"), code.names)
            rows = []
            for (op, arg), line in zip(code.ops, code.lines, strict=True):
                if op in args:
                    item = args[op][arg]
                    name = item.name if isinstance(item, TINY.Code) else item
                    arg = f"{arg} ({name!r})" if op == "LOAD_CONST" else f"{arg} ({name})"
                rows.append([op, "" if arg is None else str(arg), line])
            codes.append({"name": code.name, "ops": rows})
        return ids[id(code)]

    def watch(frame, names):
        if len(steps) >= limit:
            raise RuntimeError(f"stopped after {limit} steps: endless loop, or too long for here")
        chain = []
        while frame:
            chain.append(frame)
            frame = frame.caller
        steps.append(
            {
                "frames": [
                    {
                        "name": f.code.name,
                        "code": number(f.code),
                        "next": f.next,
                        "main": f.caller is None,
                        "slots": [[k, show(v)] for k, v in names.items()]
                        if f.caller is None
                        else [
                            [k, "" if v is None else show(v)]
                            for k, v in zip(f.code.slots, f.slots, strict=True)
                        ],
                        "stack": [show(v) for v in f.stack],
                    }
                    for f in reversed(chain[:5] + chain[5:][-1:])
                ]
            }
        )

    names = TINY.run(main, watch)
    results = [f"{k} = {show(v)}" for k, v in names.items() if not isinstance(v, TINY.Function)]
    end = f"The program ends with {results[-1]}." if results else "The program ends."
    return {"codes": codes, "steps": steps, "source": source.split("\n"), "end": end}


@app.function(hide_code=True)
def speed_chart(rows):
    """Bars on a logarithmic scale. Each row is (engine, nanoseconds, kind)."""
    frame = pd.DataFrame(rows, columns=["engine", "ns", "kind"])
    frame["label"] = [f"{v:.2g} ns" if v < 1 else f"{v:.0f} ns" for v in frame.ns]
    base = alt.Chart(frame).encode(
        y=alt.Y("engine:N", sort=None, title=None, axis=alt.Axis(labelLimit=330)),
    )
    x = alt.X(
        "ns:Q",
        scale=alt.Scale(type="log", domain=[0.1, 100]),
        title="nanoseconds per parcel (each step: 10 times more)",
        axis=alt.Axis(values=[0.1, 1, 10, 100], format="~g"),
    )
    dots = base.mark_circle(size=130, opacity=1).encode(
        x=x,
        color=alt.Color(
            "kind:N",
            scale=alt.Scale(domain=["interpreted", "compiled"], range=["#2f7fe0", "#d6409f"]),
            legend=None,
        ),
        tooltip=["engine", "label"],
    )
    text = base.mark_text(align="left", dx=10, color="#8a8f98").encode(x=x, text="label")
    return (dots + text).properties(width=390, height=25 * len(frame))


@app.function(hide_code=True)
def memory_chart(rows):
    """Tree against list while the program grows. Each row is (statements, form, nanoseconds)."""
    frame = pd.DataFrame(rows, columns=["statements", "form", "ns"])
    forms = ["tree, scattered in memory", "tree, neatly in order", "flat list"]
    color = alt.Color(
        "form:N",
        scale=alt.Scale(domain=forms, range=["#e0442e", "#8a8f98", "#2f7fe0"]),
        legend=None,
    )
    base = alt.Chart(frame).encode(
        x=alt.X(
            "statements:Q",
            scale=alt.Scale(type="log"),
            title="statements in the program",
            axis=alt.Axis(values=[100, 1000, 10000, 100000, 1000000], format=",.0f"),
        ),
        y=alt.Y("ns:Q", title="nanoseconds per statement", scale=alt.Scale(domain=[0, 130])),
        color=color,
        tooltip=["form", "statements", "ns"],
    )
    names = (
        alt.Chart(pd.DataFrame({"form": forms, "ns": [118.5, 16.5, 3.0]}))
        .mark_text(align="left", dx=8, fontSize=12)
        .encode(x=alt.value(400), y="ns:Q", text="form", color=color)
    )
    return (base.mark_line(point=True, strokeWidth=2.5) + names).properties(width=400, height=210)


@app.function(hide_code=True)
def trace_view(stage):
    """The loop of total() on its way to machine code, as recorded from CPython 3.14.2."""
    cells = []
    for op, owner, micro in TRACE:
        color = "#7c5cd6" if owner == "ship" else "#2f7fe0"
        if stage == 0:
            chips = [(op, color, False)]
        else:
            chips = [
                (u, "#e0442e" if gone else "#d6409f" if stage == 3 else color, gone)
                for u, gone in micro
                if not (gone and stage == 3)
            ]
        cells += [
            f'<span style="font:12px ui-monospace,monospace;padding:3px 7px;border-radius:5px;'
            f"border:1px solid {c};background:{c}2b;"
            f'{"text-decoration:line-through;" if gone and stage >= 2 else ""}">{html.escape(t)}</span>'
            for t, c, gone in [(t, c if stage >= 2 or not g else color, g) for t, c, g in chips]
        ]
    return mo.Html(
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;max-width:740px">{"".join(cells)}</div>'
    )


@app.function(hide_code=True)
def look_inside(source, inputs, times):
    """Run the reader's last function in this page's own Python; return its code before and after."""

    def load():
        scope = {"__name__": "lab"}
        exec(compile(source, "your code", "exec"), scope)  # noqa: S102
        functions = [
            v
            for v in scope.values()
            if isinstance(v, types.FunctionType) and v.__code__.co_filename == "your code"
        ]
        if not functions:
            raise ValueError("please define a function")
        return functions

    def rows(function, adaptive):
        return [
            (i.opname, i.argrepr or ("" if i.arg is None else str(i.arg)), i.line_number)
            for i in dis.get_instructions(function, adaptive=adaptive)
        ]

    name = load()[-1].__name__
    result = run_reader_code(source, name, [(list(inputs),)])[
        0
    ]  # a watched run, to catch endless loops
    functions = load()
    before = [rows(f, False) for f in functions]
    for _ in range(times):
        functions[-1](list(inputs))
    after = [rows(f, True) for f in functions]
    return result, functions, before, after


@app.function(hide_code=True)
def code_table(functions, before, after):
    """Bytecode as the compiler wrote it, next to what it looks like after running."""
    out = []
    for function, old, new in zip(functions, before, after, strict=True):
        body = "".join(
            f'<tr><td style="padding:1px 10px;text-align:right;opacity:.6">{b[2] or ""}</td>'
            f'<td style="padding:1px 10px">{b[0]}</td><td style="padding:1px 10px">{html.escape(b[1])}</td>'
            f'<td style="padding:1px 10px;{"background:#15a88a40;font-weight:700" if a[0] != b[0] else "opacity:.5"}">'
            f"{a[0] if a[0] != b[0] else 'the same'}</td></tr>"
            for b, a in zip(old, new, strict=True)
        )
        code = function.__code__
        facts = " &nbsp; ".join(
            f"{label}: <b>{html.escape(str(value))}</b>"
            for label, value in [
                ("slots", ", ".join(code.co_varnames) or "none"),
                ("names", ", ".join(code.co_names) or "none"),
                ("deepest stack", code.co_stacksize),
                ("size", f"{len(code.co_code)} bytes, with notes"),
            ]
        )
        out.append(
            f'<div style="margin-bottom:14px"><b>{html.escape(function.__name__)}</b> &nbsp; <span style="font-size:13px">{facts}</span>'
            '<div style="overflow-x:auto"><table style="border-collapse:collapse;font:12.5px ui-monospace,monospace;margin-top:4px">'
            '<tr style="text-align:left;font-family:system-ui"><th style="padding:1px 10px">line</th><th style="padding:1px 10px">from the compiler</th><th></th><th style="padding:1px 10px">after running</th></tr>'
            f"{body}</table></div></div>"
        )
    return mo.Html("".join(out))


@app.class_definition(hide_code=True)
class Roads(anywidget.AnyWidget):
    """Four ways to get from program text to a running program."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 190" }), say = div("say"); const [bar, mark] = choice(model, "road", [["tree", "Tree walker"], ["byte", "Bytecode interpreter"], ["jit", "Interpreter + JIT"], ["comp", "Compiler"]]); box.append(bar, svg, say); el.append(box);
      const S = { tree: { cols: [[], [["Tree", "none"]], [["Walk the tree", "code"]]], who: "early Ruby", need: "the whole interpreter", chip: "nothing to do", types: "while running" },
        byte: { cols: [[], [["Tree", "none"], ["Bytecode", "code"]], [["Bytecode loop", "code"]]], who: "CPython, Lua, today's Ruby", need: "the whole interpreter", chip: "nothing to do", types: "while running" },
        jit: { cols: [[], [["Tree", "none"], ["Bytecode", "code"]], [["Bytecode loop", "code"], ["Machine code for busy parts", "native"]]], who: "JavaScript, PyPy, and CPython if you switch it on", need: "the interpreter and a compiler", chip: "the JIT must know the processor", types: "while running, then assumed" },
        comp: { cols: [[["Tree", "none"], ["Middle form", "none"], ["Machine code", "native"]], [], [["Processor runs it", "native"]]], who: "C, C++, Rust", need: "a small support library", chip: "compile again", types: "before running" } };
      const X = [8, 254, 500], W = 232, H = ["Once, by the developer", "At every start", "While it runs"];
      const draw = () => { mark(); svg.replaceChildren(); const { T, R } = kit(svg), s = S[model.get("road")]; let last = null;
        X.forEach((x, i) => { R(x, 26, W, 156, C.none, i === 2 ? .16 : .07); T(x + W / 2, 17, H[i], { "text-anchor": "middle", class: "big", style: "font-size:13px" }); });
        s.cols.forEach((c, i) => { const all = c.length ? c : [], h = 30, gap = 14, y0 = 104 - (all.length * (h + gap) - gap) / 2; if (!all.length) T(X[i] + W / 2, 108, "nothing", { "text-anchor": "middle" });
          all.forEach(([t, k], j) => { const y = y0 + j * (h + gap), x = X[i] + 16, w = W - 32; if (last) { if (last[2] === i) arrow(svg, x + w / 2, last[1] + h / 2, x + w / 2, y - 1, C.none, 1.6); else arrow(svg, last[0], last[1], x - 1, y + h / 2, C.none, 1.6); }
            R(x, y, w, h, C[k], k === "none" ? .25 : .32, { stroke: C[k] }); T(x + w / 2, y + 20, t, { "text-anchor": "middle", class: "big", style: "font-size:13px" }); last = [x + w, y + h / 2, i]; }); });
        say.innerHTML = `Used by ${s.who}.<table style="border-collapse:collapse;margin-top:6px">${[["The user's computer needs", s.need], ["Another kind of processor", s.chip], ["Types are known", s.types]].map(([a, b]) => `<tr><td style="padding:2px 16px 2px 0;opacity:.75">${a}</td><td><b>${b}</b></td></tr>`).join("")}</table>`; };
      return listen(model, ["road"], draw);
    } };
    """
    )
    _css = BASE_CSS
    road = traitlets.Unicode("byte").tag(sync=True)


@app.class_definition(hide_code=True)
class Race(anywidget.AnyWidget):
    """CPython against Clang: translating, starting and working, from measured times."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 150" }), say = div("say"), M = model.get("ms"); const count = n => n >= 1e9 ? `${+(n / 1e9).toPrecision(2)} billion` : n >= 1e6 ? `${+(n / 1e6).toPrecision(2)} million` : (+n.toPrecision(2)).toLocaleString("en");
      const [kn, show] = knobs(model, [["size", "Parcels per run", 3, 9, .25, v => count(10 ** v)], ["runs", "Runs before the next edit", 1, 30, 1, v => v]]); box.append(kn, svg, say); el.append(box);
      const time = ms => ms < 1000 ? `${ms < 10 ? ms.toFixed(1) : ms.toFixed(0)} ms` : ms < 60000 ? `${(ms / 1000).toFixed(1)} s` : `${(ms / 60000).toFixed(1)} min`;
      const draw = () => { show(); svg.replaceChildren(); const { T, R } = kit(svg), n = 10 ** model.get("size"), r = model.get("runs"), rows = [["Interpret", "CPython", C.code, 0, r * M.start_py, r * n * M.py], ["Compile", "Clang", C.native, M.clang, r * M.start_c, r * n * M.c]], sum = rows.map(q => q[3] + q[4] + q[5]), top = Math.max(...sum), w = v => v / top * 500;
        rows.forEach(([a, b, color, t, s, d], i) => { const y = 12 + i * 58; T(0, y + 15, a, { class: "big" }); T(0, y + 32, `with ${b}`); let x = 96; [[t, "translate", C.bad, .45], [s, "start", C.none, .5], [d, "work", color, .75]].forEach(([v, name, c, o]) => { if (v <= 0) return; R(x, y, w(v), 34, c, o); if (w(v) > 54) T(x + w(v) / 2, y + 21, name, { "text-anchor": "middle", style: "fill:currentColor" }); x += w(v); }); T(x + 8, y + 21, time(sum[i]), { class: "big", style: sum[i] === Math.min(...sum) ? `fill:${color}` : "" }); });
        const even = (M.clang + r * (M.start_c - M.start_py)) / (r * (M.py - M.c)), win = sum[0] < sum[1];
        T(96, 140, "red: translating, grey: starting, blue and pink: working");
        say.innerHTML = `<b>${win ? "Interpreting" : "Compiling"} is done first, ${(Math.max(...sum) / Math.min(...sum)).toFixed(1)} times sooner.</b> ` + (even > 0 ? `With ${r} run${r > 1 ? "s" : ""} per edit, compiling starts to win at ${count(even)} parcels.` : `With ${r} runs per edit, compiling wins at any size: the program itself starts faster than Python does.`); };
      return listen(model, ["size", "runs"], draw);
    } };
    """
    )
    _css = BASE_CSS
    size = traitlets.Float(5).tag(sync=True)
    runs = traitlets.Int(1).tag(sync=True)
    ms = traitlets.Dict().tag(sync=True)


@app.class_definition(hide_code=True)
class Flatten(anywidget.AnyWidget):
    """A formula's tree turns into a list, and the list runs on a stack."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"); const go = d => { stop(); model.set("at", clamp(model.get("at") + d, 0, model.get("data").code.length)); model.save_changes(); }; let halt = null; const stop = () => { if (halt) halt(); halt = null; };
      const back = button("← Back", () => go(-1)), next = button("Next step →", () => go(1)), play = button("▶ Play", () => { if (halt) { stop(); draw(); return; } if (model.get("at") >= model.get("data").code.length) model.set("at", 0); halt = loop(() => { const a = model.get("at"); if (a >= model.get("data").code.length) { stop(); draw(); return false; } model.set("at", a + 1); model.save_changes(); }, 700); draw(); }); bar.append(back, next, play); box.append(bar, svg, say); el.append(box);
      const draw = () => { const D = model.get("data"), n = D.code.length, at = Math.min(model.get("at"), n); back.disabled = at === 0; next.disabled = at === n; play.textContent = halt ? "❚❚ Pause" : "▶ Play"; svg.replaceChildren(); const { T, R } = kit(svg), px = x => 24 + x * 290, py = y => 44 + y * 48;
        T(0, 14, "The tree", { class: "big" }); T(355, 14, "The flat list", { class: "big" }); T(610, 14, "The stack", { class: "big" });
        D.nodes.forEach(q => q.kids.forEach(k => svg.append(make("line", { x1: px(q.x), y1: py(q.y), x2: px(D.nodes[k].x), y2: py(D.nodes[k].y), stroke: C.none, "stroke-width": 1.5 }))));
        D.nodes.forEach((q, i) => { const on = i === at - 1, done = i < at; svg.append(make("circle", { cx: px(q.x), cy: py(q.y), r: 16, class: "nodebg", fill: "light-dark(#fff,#181c1a)" }), make("circle", { cx: px(q.x), cy: py(q.y), r: 16, fill: on ? C.now : done ? C.code : C.none, "fill-opacity": on ? .8 : done ? .35 : .12, stroke: on ? C.now : done ? C.code : C.none })); T(px(q.x), py(q.y) + 5, q.text, { "text-anchor": "middle", class: "big" }); });
        D.code.forEach(([op, arg], i) => { const y = 24 + i * 17.5, on = i === at - 1; if (i < at) { R(350, y, 215, 16.5, on ? C.now : C.code, on ? .55 : .15); T(357, y + 12.5, op, { style: "font:12px ui-monospace,monospace;fill:currentColor" }); T(500, y + 12.5, arg, { style: "font:12px ui-monospace,monospace;fill:currentColor" }); } else R(350, y, 215, 16.5, C.none, .06); });
        const st = D.stacks[at], room = D.depth; for (let i = 0; i < room; i++) R(612, 252 - i * 31, 112, 28, C.none, .08); st.forEach((v, i) => { R(612, 252 - i * 31, 112, 28, C.value, .4, { stroke: C.value }); T(668, 271 - i * 31, v, { "text-anchor": "middle", class: "big" }); }); T(668, 296, `most ever needed: ${room}`, { "text-anchor": "middle" });
        T(0, 312, "In memory:"); const cw = Math.min(20, 640 / (2 * n)); D.code.forEach((_, i) => { [0, 1].forEach(j => R(72 + (2 * i + j) * cw, 300, cw - 1.5, 17, i === at - 1 ? C.now : C.code, i === at - 1 ? .8 : i < at ? .45 : .12)); }); 
        const c = D.code[at - 1]; say.innerHTML = !at ? `<b>Nothing has happened yet.</b> With ${D.given}, what does the machine need to do first?` : at === n && n > 1 ? `<b>Done: ${st[0]}.</b> ${n} nodes became ${n} instructions of 2 bytes each, side by side in memory. One value is left.` : c[0] === "BINARY_OP" ? `<b>Take two values, put one back.</b> Both children are already done, so their results wait on top of the stack.` : `<b>Put one value on the stack.</b> A leaf needs nothing else.`; };
      const reset = () => { stop(); draw(); }; model.on("change:data", reset); const off = listen(model, ["at"], draw); return () => { stop(); model.off("change:data", reset); off(); };
    } };
    """
    )
    _css = BASE_CSS
    data = traitlets.Dict().tag(sync=True)
    at = traitlets.Int(3).tag(sync=True)


@app.class_definition(hide_code=True)
class Machine(anywidget.AnyWidget):
    """A recorded run of tiny.py: instructions, frames, slots and stacks."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 372" }), say = div("say"), D = () => model.get("data"), last = () => D().steps.length - 1; let halt = null; const stop = () => { if (halt) halt(); halt = null; };
      const set = a => { model.set("at", clamp(a, 0, last())); model.save_changes(); }, jump = f => { stop(); let a = model.get("at") + 1; while (a < last() && !f(a)) a++; set(a); };
      const back = button("← Back", () => { stop(); set(model.get("at") - 1); }), next = button("Next step →", () => { stop(); set(model.get("at") + 1); }), call = button("To the next call or return", () => jump(a => D().steps[a].frames.length !== D().steps[a - 1].frames.length)), play = button("▶ Play", () => { if (halt) { stop(); draw(); return; } if (model.get("at") >= last()) set(0); halt = loop(() => { if (model.get("at") >= last()) { stop(); draw(); return false; } set(model.get("at") + 1); }, 550); draw(); });
      const slide = document.createElement("input"); Object.assign(slide, { type: "range", min: 0, step: 1 }); slide.style.cssText = "flex:1;min-width:120px;accent-color:#2f7fe0"; slide.setAttribute("aria-label", "Step"); slide.addEventListener("input", () => { stop(); set(+slide.value); }); bar.append(back, next, call, play, slide); box.append(bar, svg, say); el.append(box);
      const mono = "font:12px ui-monospace,monospace;fill:currentColor", cut = (s, n) => s.length > n ? s.slice(0, n - 1) + "…" : s;
      const chips = (x, y, list, color, max) => { const { T, R } = kit(svg); let q = x; for (const [name, v] of list) { const t = name ? `${name} = ${cut(v, 15)}` : cut(v, 17), w = t.length * 7.3 + 12; if (q + w > max) { T(q + 2, y + 15, "…"); return; } R(q, y, w, 21, color, v === "" ? .08 : .3, { stroke: color, "stroke-opacity": v === "" ? .3 : 1 }); T(q + 6, y + 15, t, { style: mono }); q += w + 6; } if (!list.length) T(q, y + 15, "empty"); };
      const TELL = { LOAD_CONST: "Put a constant from the code's own table on the stack.", LOAD_FAST: "Copy a numbered slot of this frame onto the stack.", STORE_FAST: "Move the top of the stack into a numbered slot.", LOAD_GLOBAL: "Look the name up in the dictionary of global names.", STORE_GLOBAL: "Store the top of the stack under a name in the dictionary.", BINARY_OP: "Take two values off the stack, combine them, put the result back.", COMPARE_OP: "Take two values off the stack, compare them, put the answer back.", BUILD_LIST: "Collect values from the stack into a new list.", POP_TOP: "Throw the top of the stack away.", JUMP: "Move the arrow. That is all a loop is.", POP_JUMP_IF_FALSE: "Take one value. If it counts as false, move the arrow.", GET_ITER: "Swap the list for an iterator, which remembers how far it got.", FOR_ITER: "Ask the iterator for the next item. If there is none, leave the loop.", MAKE_FUNCTION: "Wrap a code object into a function that can be called.", CALL: "Take the inputs and the function off the stack.", RETURN_VALUE: "Remove this frame, and hand its result to the caller's stack." };
      const draw = () => { const d = D(), at = clamp(model.get("at"), 0, last()), s = d.steps[at]; slide.max = last(); slide.value = at; back.disabled = at === 0; next.disabled = call.disabled = at === last(); play.textContent = halt ? "❚❚ Pause" : "▶ Play"; svg.replaceChildren(); const { T, R } = kit(svg), top = s.frames[s.frames.length - 1], code = d.codes[top.code], V = 18, from = clamp(top.next - 9, 0, Math.max(0, code.ops.length - V));
        T(0, 14, "Code object", { class: "big" }); T(92, 14, `of ${top.name}`); code.ops.slice(from, from + V).forEach(([op, arg, line], k) => { const i = from + k, y = 24 + k * 18, on = i === top.next; R(22, y, 268, 17, on ? C.now : C.code, on ? .6 : .13); if (on) arrow(svg, 0, y + 9, 19, y + 9, C.now, 2.4); T(46, y + 12.5, i, { "text-anchor": "end", style: "font:11px ui-monospace,monospace" }); T(54, y + 12.5, op, { style: mono }); T(196, y + 12.5, cut(arg, 13), { style: mono }); });
        if (from + V < code.ops.length) T(54, 24 + V * 18 + 12, `${code.ops.length - from - V} more below`);
        T(312, 14, "Frames", { class: "big" }); T(366, 14, s.frames.length > 4 ? `newest 4 of ${s.frames.length}` : "newest on top"); const F = s.frames.slice(-4).reverse(); F.forEach((f, k) => { const y = 24 + k * 86, on = k === 0; R(312, y, 424, 80, on ? C.now : C.none, on ? .1 : .07, { stroke: on ? C.now : C.none, "stroke-opacity": on ? 1 : .4 }); T(322, y + 17, f.name, { class: "big", style: "font-size:13px" }); T(728, y + 17, on ? `at instruction ${f.next}` : `goes on at ${f.next}`, { "text-anchor": "end" });
          T(322, y + 42, f.main ? "names" : "slots"); chips(370, y + 27, f.slots, C.name, 715); T(322, y + 68, "stack"); chips(370, y + 53, f.stack.map(v => ["", v]), C.value, 715); });
        const [op, arg, line] = code.ops[top.next]; let more = TELL[op]; if (op === "CALL" && at < last()) more += d.steps[at + 1].frames.length > s.frames.length ? " Then push a new frame, and continue in there." : " This one is built in, so its result comes right back.";
        say.innerHTML = `<b>Line ${line}: <code>${cut(d.source[line - 1] || "", 60).trim().replace(/&/g, "&amp;").replace(/</g, "&lt;")}</code></b> &nbsp;step ${at + 1} of ${last() + 1}<br><b><code>${op}</code></b> ${more}${at === last() ? ` <b>${d.end}</b>` : ""}`; };
      const reset = () => { stop(); model.set("at", Math.min(model.get("at"), last())); draw(); }; model.on("change:data", reset); const off = listen(model, ["at"], draw); return () => { stop(); model.off("change:data", reset); off(); };
    } };
    """
    )
    _css = BASE_CSS
    data = traitlets.Dict().tag(sync=True)
    at = traitlets.Int(22).tag(sync=True)


@app.class_definition(hide_code=True)
class Heap(anywidget.AnyWidget):
    """Objects count the arrows that point at them. Cut arrows, then run the cycle collector."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 300" }), say = div("say");
      const N = { stamp: [600, 34], label: [600, 262], box: [390, 215], shelf: [390, 98] }, V = { stamp: [170, 24], shelf: [170, 98], box: [170, 215], label: [170, 283] };
      const E = [["v:stamp", "stamp"], ["v:shelf", "shelf"], ["v:box", "box"], ["v:label", "label"], ["shelf", "box"], ["box", "shelf"], ["box", "label"]], id = e => e.join(">");
      const save = (cut, phase) => { model.set("cut", cut); model.set("phase", phase); model.save_changes(); };
      // Reference counting: an object with no arrow left dies, and takes its own arrows along.
      const settle = (cut, gone) => { const dead = new Set(gone); for (let again = true; again;) { again = false; for (const o of Object.keys(N)) if (!dead.has(o) && !E.some(e => e[1] === o && !cut.includes(id(e)) && !dead.has(e[0]))) { dead.add(o); again = true; } } return dead; };
      const alive = (cut, dead) => E.filter(e => !cut.includes(id(e)) && !dead.has(e[0]) && !dead.has(e[1]));
      const work = () => { const cut = model.get("cut"), gone = model.get("gone"), dead = settle(cut, gone), live = alive(cut, dead), objs = Object.keys(N).filter(o => !dead.has(o)), count = o => live.filter(e => e[1] === o).length, outer = o => live.filter(e => e[1] === o && e[0].startsWith("v:")).length, keep = new Set(objs.filter(outer)); for (let again = true; again;) { again = false; live.forEach(e => { if (keep.has(e[0]) && !keep.has(e[1])) { keep.add(e[1]); again = true; } }); } return { cut, dead, live, objs, count, outer, keep }; };
      const gc = button("", () => { const w = work(), p = model.get("phase"); if (p < 2) save(w.cut, p + 1); else { model.set("gone", [...w.dead, ...w.objs.filter(o => !w.keep.has(o))]); save(w.cut, 0); } }), again = button("Start again", () => { model.set("gone", []); save([], 0); }); bar.append(gc, again); box.append(bar, svg, say); el.append(box);
      const draw = () => { const w = work(), p = model.get("phase"); svg.replaceChildren(); const { T, R } = kit(svg); gc.textContent = ["Cycle collector: ignore arrows from inside", "Cycle collector: follow arrows from the rest", "Cycle collector: free what wasn't reached"][p]; gc.disabled = !w.objs.length; T(60, 158, "names", { "text-anchor": "middle", class: "big", style: `fill:${C.name}` }); T(700, 158, "objects", { "text-anchor": "middle", class: "big", style: `fill:${C.value}` });
        w.live.forEach(e => { const inside = !e[0].startsWith("v:"), a = inside ? N[e[0]] : V[e[0].slice(2)], b = N[e[1]], dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy), ux = dx / L, uy = dy / L, twin = inside && w.live.some(f => f[0] === e[1] && f[1] === e[0]) || id(e) === "shelf>box" || id(e) === "box>shelf", off = twin ? 16 : 0, ra = inside ? 32 : 44, rb = 34, x1 = a[0] + ux * ra - uy * off, y1 = a[1] + uy * (inside ? ra : 12) + ux * off, x2 = b[0] - ux * rb - uy * off, y2 = b[1] - uy * rb + ux * off, faded = p > 0 && inside && !(p === 2 && w.keep.has(e[0]));
          const g = make("g"); svg.append(g); arrow(g, x1, y1, x2, y2, inside ? C.value : C.name, 2.2); g.style.opacity = faded ? .25 : 1; const hit = make("line", { x1, y1, x2, y2, stroke: "transparent", "stroke-width": 22 }); g.append(hit); const mx = (x1 + x2) / 2, my = (y1 + y2) / 2; g.append(make("circle", { cx: mx, cy: my, r: 8, fill: "light-dark(#fff,#181c1a)", stroke: C.bad })); kit(g).T(mx, my + 4, "×", { "text-anchor": "middle", style: `fill:${C.bad};font-weight:700` }); press(g, () => { model.set("gone", [...w.dead]); save([...w.cut, id(e)], 0); }); g.setAttribute("aria-label", `Cut ${e[0].replace("v:", "name ")} to ${e[1]}`); });
        Object.entries(V).forEach(([k, [x, y]]) => { const on = !w.cut.includes(`v:${k}>${k}`); R(x - 42, y - 13, 84, 26, C.name, on ? .28 : .06, { stroke: C.name, "stroke-opacity": on ? 1 : .3 }); T(x, y + 5, k, { "text-anchor": "middle", style: `font:13px ui-monospace,monospace;fill:currentColor;${on ? "" : "opacity:.45;text-decoration:line-through"}` }); });
        Object.entries(N).forEach(([k, [x, y]]) => { if (w.dead.has(k)) { T(x, y + 4, "freed", { "text-anchor": "middle", style: "opacity:.6" }); return; } const lost = p === 2 && !w.keep.has(k), lonely = !w.keep.has(k); svg.append(make("circle", { cx: x, cy: y, r: 29, fill: "light-dark(#fff,#181c1a)" }), make("circle", { cx: x, cy: y, r: 29, fill: lost ? C.bad : C.value, "fill-opacity": .32, stroke: lonely ? C.bad : C.value, "stroke-width": 2, "stroke-dasharray": lonely ? "5 4" : "none" })); T(x, y - 5, k, { "text-anchor": "middle", style: "font:12px ui-monospace,monospace;fill:currentColor" }); T(x, y + 15, p ? `${w.count(k)} → ${w.outer(k)}` : w.count(k), { "text-anchor": "middle", class: "big" }); });
        const leak = w.objs.filter(o => !w.keep.has(o)); say.innerHTML = p === 1 ? "<b>Subtract every arrow that starts at another object.</b> What remains counts arrows from outside: names, and frames that are still running." : p === 2 ? `<b>Follow the arrows from everything above 0.</b> ${leak.length ? `${leak.join(" and ")} can't be reached, so nobody can ever use ${leak.length > 1 ? "them" : "it"} again.` : "Everything can be reached, so nothing is freed."}`
          : leak.length ? `<b>A leak: ${leak.join(" and ")}.</b> No name leads there any more, but the counts never reach 0, because the objects hold each other. Run the cycle collector.` : w.dead.size ? `<b>Freed so far: ${[...w.dead].join(", ")}.</b> At a count of 0, an object goes at once, and so do its own arrows. The collector finds the rest.` : "<b>The number in each object counts the arrows to it.</b> Cut <code>stamp</code> first. Then try to lose <code>box</code> and <code>shelf</code>, which hold each other."; };
      return listen(model, ["cut", "phase", "gone"], draw);
    } };
    """
    )
    _css = BASE_CSS
    cut = traitlets.List([]).tag(sync=True)
    gone = traitlets.List([]).tag(sync=True)
    phase = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Names(anywidget.AnyWidget):
    """CPython's dictionary: a small hash table of positions, and a dense list of entries."""

    _esm = (
        BASE
        + r"""
    // The layout and probing order of Objects/dictobject.c, with a toy hash.
    const hash = s => { let h = 2166136261; for (const c of s) h = Math.imul(h ^ c.codePointAt(0), 16777619) >>> 0; return h; };
    function* probe(h, size) { let i = h & (size - 1), p = h; for (;;) { yield i; p >>>= 5; i = (i * 5 + p + 1) & (size - 1); } }
    const room = size => Math.floor(size * 2 / 3);
    const find = (d, k) => { const path = []; for (const i of probe(hash(k), d.size)) { path.push(i); const e = d.table[i]; if (e === -1) return [path, -1]; if (e >= 0 && d.list[e][0] === k) return [path, e]; } };
    const place = (d, k, v) => { const path = []; for (const i of probe(hash(k), d.size)) { path.push(i); if (d.table[i] < 0) { d.table[i] = d.list.length; d.list.push([k, v]); return path; } } };
    const fresh = size => ({ size, table: Array(size).fill(-1), list: [] });
    const act = (d, op, k, v) => { const [path, e] = find(d, k); if (op === "?") return { d, path, e }; if (op === "-") { if (e >= 0) { d.table[path[path.length - 1]] = -2; d.list[e] = null; } return { d, path, e }; }
      if (e >= 0) { d.list[e] = [k, v]; return { d, path, e, old: true }; } let grown = 0; if (d.list.length >= room(d.size)) { const live = d.list.filter(Boolean); let size = 8; while (size < live.length * 3) size *= 2; const n = fresh(size); live.forEach(x => place(n, ...x)); d = n; grown = size; } return { d, path: place(d, k, v), e: d.list.length - 1, grown }; };
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 226" }), say = div("say"), input = document.createElement("input"); input.setAttribute("aria-label", "Name"); input.maxLength = 10; input.value = "tax"; input.style.cssText = "font:13px ui-monospace,monospace;width:110px;padding:3px 7px;border:1px solid #8a8f9888;border-radius:6px;background:none;color:inherit";
      const send = op => { const k = input.value.trim(); if (!k || op === "+" && add.disabled) return; model.set("log", [...model.get("log"), op + k]); model.save_changes(); }; const add = button("Add", () => send("+")), look = button("Look up", () => send("?")), del = button("Delete", () => send("-")), again = button("Start again", () => { model.set("log", model.get("first")); model.save_changes(); }); input.addEventListener("keydown", e => { e.stopPropagation(); if (e.key === "Enter") send("+"); }); bar.append(input, add, look, del, again); box.append(bar, svg, say); el.append(box);
      const draw = () => { let r = { d: fresh(8), path: [], e: -1 }; const log = model.get("log"); log.forEach((o, i) => { r = act(r.d, o[0], o.slice(1), i); }); const { d, path } = r, op = log.length ? log[log.length - 1] : "", k = op.slice(1), h = hash(k), live = d.list.filter(Boolean).length; svg.replaceChildren(); const { T, R } = kit(svg), w = Math.min(46, 736 / d.size); add.disabled = d.list.length >= 18;
        T(0, 14, "Table of positions", { class: "big" }); T(140, 14, `${d.size} places of 1 byte`); d.table.forEach((e, i) => { const n = path.lastIndexOf(i), on = n >= 0; R(i * w, 44, w - 3, 30, on ? C.now : e >= 0 ? C.name : C.none, on ? .55 : e >= 0 ? .25 : .1); T(i * w + w / 2 - 1.5, 64, e >= 0 ? e : e === -2 ? "×" : "", { "text-anchor": "middle", class: "big", style: "font-size:13px" }); T(i * w + w / 2 - 1.5, 88, i, { "text-anchor": "middle", style: "font-size:10.5px" }); if (on) T(i * w + w / 2 - 1.5, 38, `${n + 1}.`, { "text-anchor": "middle", style: `fill:${C.now};font-weight:700` }); });
        T(0, 118, "List of entries", { class: "big" }); T(112, 118, "hash, name, value, in the order they came"); d.list.forEach((e, i) => { const x = (i % 6) * 123, y = 128 + Math.floor(i / 6) * 32, on = i === r.e && e; R(x, y, 119, 28, on ? C.now : C.name, e ? on ? .55 : .2 : .05); T(x + 6, y + 19, i, { style: "font-size:11px" }); T(x + 24, y + 19, e ? e[0] : "deleted", { style: `font:12.5px ui-monospace,monospace;fill:currentColor;${e ? "" : "opacity:.5"}` }); });
        const bits = Math.log2(d.size), hop = path.length === 1 ? "the first try" : `try ${path.length}`; say.innerHTML = !op ? "" : `<b><code>${k.replace(/[&<]/g, "")}</code>: hash ${h.toString(2).slice(-12).padStart(12, "0").replace(new RegExp(`(.{${bits}})$`), "… <u>$1</u>").replace(/^/, "…").replace("… <u>", "<u>")}, so start at place ${path[0]}.</b> ` + (op[0] === "+" ? r.old ? `Found on ${hop}: same entry, new value.` : `Free place on ${hop}.${r.grown ? ` The table was two thirds full, so everything moved to a new one with ${r.grown} places.` : ""}` : r.e < 0 ? `An empty place on ${hop}: this name isn't here.` : op[0] === "-" ? `Found on ${hop} and deleted. The × stays, so that later searches don't stop here too early.` : `Found on ${hop}: entry ${r.e}.`) + (add.disabled ? " The picture is full now." : ""); };
      return listen(model, ["log"], draw);
    } };
    """
    )
    _css = BASE_CSS
    first = traitlets.List([]).tag(sync=True)
    log = traitlets.List([]).tag(sync=True)


@app.class_definition(hide_code=True)
class Rewrite(anywidget.AnyWidget):
    """One + instruction that rewrites itself, following CPython 3.14's counters exactly."""

    _esm = (
        BASE
        + r"""
    const FAST = { i: "BINARY_OP_ADD_INT", f: "BINARY_OP_ADD_FLOAT", s: "BINARY_OP_ADD_UNICODE" };
    const start = () => ({ op: "", v: 1, b: 1 });
    // One addition of two values of kind k. Changes m, and returns what happened.
    const step = (m, k) => { let said = ""; for (;;) { if (m.op && m.op === k) return said || "hit"; if (m.v === 0) { if (FAST[k]) { m.op = k; m.v = 52; m.b = 0; said = "rewrite"; continue; } m.op = ""; m.b = Math.min(12, m.b + 1); m.v = 2 ** m.b - 1; said = "fail"; continue; } m.v--; return said || (m.op ? "miss" : "slow"); } };
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 232" }), say = div("say"); let many = 1;
      const KIND = [["i", "2 + 3"], ["f", "2.5 + 0.5"], ["s", '"a" + "b"'], ["l", "[1] + [2]"]], feed = k => { model.set("log", (model.get("log") + k.repeat(many)).slice(0, 6000)); model.save_changes(); };
      const ten = button("10 at a time", () => { many = many === 1 ? 10 : 1; ten.setAttribute("aria-pressed", many > 1); }); bar.append(...KIND.map(([k, t]) => { const b = button(t, () => feed(k)); b.style.fontFamily = "ui-monospace,monospace"; return b; }), ten, button("Start again", () => { model.set("log", ""); model.save_changes(); })); box.append(bar, svg, say); el.append(box);
      const WORD = { i: "int", f: "float", s: "str" }, INK = { hit: C.value, rewrite: C.now, miss: C.bad, slow: C.none, fail: C.none };
      const draw = () => { const m = start(), all = [...model.get("log")].map(k => step(m, k)), last = all[all.length - 1]; svg.replaceChildren(); const { T, R } = kit(svg), name = m.op ? FAST[m.op] : "BINARY_OP", mono = "font:13px ui-monospace,monospace;fill:currentColor";
        T(0, 14, "The instruction, in the bytecode", { class: "big" }); R(0, 24, 262, 38, m.op ? C.value : C.code, .32, { stroke: m.op ? C.value : C.code }); T(12, 48, name, { style: mono + ";font-weight:700;font-size:15px" }); R(266, 24, 40, 38, C.code, .2); T(286, 48, "+", { "text-anchor": "middle", class: "big" }); R(310, 24, 92, 38, C.now, .3); T(356, 48, `counter ${m.v}`, { "text-anchor": "middle", style: "fill:currentColor" }); [0, 1, 2, 3].forEach(i => R(406 + i * 30, 24, 26, 38, C.none, .1)); T(466, 78, "room kept free for notes", { "text-anchor": "middle" });
        T(0, 108, "What it does now", { class: "big" }); const S = m.op ? [[`right is ${WORD[m.op]}?`, C.none], [`left is ${WORD[m.op]}?`, C.none], [m.op === "s" ? "join" : "add", C.value]] : [["type of left?", C.none], ["type of right?", C.none], ["find their + functions", C.bad], ["call one, which checks again", C.bad], ["add", C.value]]; let x = 0; S.forEach(([t, c]) => { const w = t.length * 6.7 + 18; R(x, 118, w, 28, c, c === C.none ? .15 : .3); T(x + w / 2, 137, t, { "text-anchor": "middle", style: "fill:currentColor" }); x += w + 7; });
        T(0, 178, all.length === 1 ? "The last addition" : `The last ${Math.min(60, all.length)} additions`, { class: "big" }); all.slice(-60).forEach((a, i) => R(i * 12.3, 188, 10.5, 22, INK[a], a === "slow" || a === "fail" ? .4 : .8)); T(0, 226, "grey: general way, gold: rewritten, green: guess was right, red: guess was wrong");
        say.innerHTML = !all.length ? "<b>Fresh from the compiler:</b> it works for any two values. Feed it some additions." : { slow: `<b>The general way.</b> ${m.v ? `${m.v} more like this, then` : "Next time,"} the instruction ${m.b > 1 ? "tries again to specialise" : "looks at its inputs and rewrites itself"}.`, rewrite: `<b>Rewritten!</b> It now assumes two ${WORD[m.op]} values, and first checks that this is true.`, hit: "<b>The guess was right.</b> Two quick checks, then straight to work.", miss: `<b>The guess was wrong,</b> so this addition took the general way. The answer is still correct. After ${m.v + 1} more misses, it will guess again.`, fail: `<b>No fast version fits these values.</b> It stays general, and waits ${m.b > 2 ? "even longer" : "longer"} before the next try.` }[last]; };
      return listen(model, ["log"], draw);
    } };
    """
    )
    _css = BASE_CSS
    log = traitlets.Unicode("i").tag(sync=True)


@app.class_definition(hide_code=True)
class Inside(anywidget.AnyWidget):
    """CPython's parts: click one for its job, its data structure and its source file."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 330" }), say = div("say"); say.style.minHeight = "11em"; box.append(svg, say); el.append(box); const SRC = "https://github.com/python/cpython/blob/v3.14.2/";
      const P = {
        parser: ["Parser", 8, 40, 130, "none", "Turns text into tokens, and tokens into a tree.", "tree", "the same part", "Parser/pegen.c", ["comp"]],
        comp: ["Bytecode compiler", 8, 106, 130, "code", "Walks the tree and writes the flat list. It improves little, because it doesn't know the types.", "blocks of instructions with jumps between them", "a far bigger part, which does most of its work here", "Python/codegen.c", ["code"]],
        cache: [".pyc files", 8, 172, 130, "code", "Keeps the bytecode of imported files, so the next start can skip the two parts above.", "a code object, written to disk", "the finished program", "Lib/importlib/_bootstrap_external.py", ["code"]],
        code: ["Code object", 188, 106, 130, "code", "Holds one function's instructions and tables. It never changes, except that instructions rewrite themselves.", "array of 2-byte units; lists of constants and names", "machine code in the program file", "Objects/codeobject.c", ["loop"]],
        loop: ["Evaluation loop", 368, 106, 150, "now", "Fetches an instruction, jumps to the C code for it, and repeats. The heart of the interpreter.", "a table of jump targets, one per instruction", "nothing: the processor does this itself", "Python/bytecodes.c", ["frames", "special", "types", "dict"]],
        frames: ["Frames", 368, 186, 150, "name", "One per running call: slots, stack and place in the code. A paused generator simply keeps its frame.", "one block of memory, used like a stack", "stack frames laid out by the compiler", "Python/frame.c", ["loop", "refs"]],
        special: ["Specialiser", 368, 26, 150, "now", "Swaps an instruction for a faster one that fits the types seen so far.", "counters and notes inside the bytecode", "not needed when types are declared; otherwise profiles", "Python/specialize.c", ["code", "jit"]],
        jit: ["JIT (optional)", 188, 26, 130, "native", "Turns busy loops into micro-steps, removes checks, and pastes machine code together.", "a straight list of micro-steps", "the back end, but it runs before the program does", "Python/optimizer.c", ["loop"]],
        types: ["Objects and types", 578, 106, 154, "value", "Every value carries its type, and the type knows how to add, compare or print it.", "a header with count and type, then the value", "mostly gone: types are settled before running", "Objects/typeobject.c", ["dict", "alloc", "refs"]],
        dict: ["Dictionaries", 578, 26, 154, "name", "Hold global names, attributes and modules, so the whole system leans on them.", "hash table of positions plus a dense list", "names become addresses and disappear", "Objects/dictobject.c", []],
        refs: ["Counts and cycle collector", 368, 266, 170, "value", "Frees objects nobody can use any more.", "a count in every object; lists of objects that can hold others", "in C, your job; in Rust, planned by the compiler", "Python/gc.c", ["alloc"]],
        alloc: ["Small-object allocator", 578, 186, 154, "value", "Hands out memory for the many tiny objects, without asking the operating system each time.", "pools of equal-sized places, for objects up to 512 bytes", "the same idea, inside malloc", "Objects/obmalloc.c", []] };
      const H = 40, mid = k => [P[k][1] + P[k][3] / 2, P[k][2] + H / 2], edge = (k, to) => { const [x, y] = mid(k), [a, b] = mid(to), dx = a - x, dy = b - y, s = Math.min(Math.abs(dx) ? P[k][3] / 2 / Math.abs(dx) : 9, Math.abs(dy) ? H / 2 / Math.abs(dy) : 9); return [x + dx * s, y + dy * s]; };
      const draw = () => { const now = model.get("part"); svg.replaceChildren(); const { T, R } = kit(svg); R(0, 4, 150, 322, C.none, .07); T(75, 20, "also in a compiler", { "text-anchor": "middle" }); R(180, 4, 556, 322, C.none, .07); T(188, 318, "stays while your program runs", {});
        Object.entries(P).forEach(([k, p]) => p[9].forEach(t => { const on = k === now || t === now, [a, b] = edge(k, t), [c, d] = edge(t, k), g = make("g"); g.style.opacity = on ? 1 : .35; svg.append(g); arrow(g, a, b, c, d, on ? C.now : C.none, on ? 2.2 : 1.3); }));
        Object.entries(P).forEach(([k, [name, x, y, w, c]]) => { const g = make("g"), q = kit(g), on = k === now; svg.append(g); q.R(x, y, w, H, "light-dark(#fff,#181c1a)"); q.R(x, y, w, H, C[c], on ? .6 : .25, { stroke: C[c], "stroke-width": on ? 3 : 1 }); q.T(x + w / 2, y + 25, name, { "text-anchor": "middle", class: "big", style: `font-size:${name.length > 18 ? 11.5 : 13}px` }); press(g, () => { model.set("part", k); model.save_changes(); }); g.setAttribute("aria-label", name); });
        const p = P[now]; say.innerHTML = `<b style="font-size:16px">${p[0]}</b><br>${p[5]}<table style="border-collapse:collapse;margin-top:6px">${[["Data structure", p[6]], ["In a compiled program", p[7]], ["Source", `<a href="${SRC}${p[8]}" target="_blank">${p[8]}</a>`]].map(([a, b]) => `<tr><td style="padding:2px 16px 2px 0;opacity:.75;vertical-align:top;white-space:nowrap">${a}</td><td>${b}</td></tr>`).join("")}</table>`; };
      return listen(model, ["part"], draw);
    } };
    """
    )
    _css = BASE_CSS
    part = traitlets.Unicode("loop").tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Inside an interpreter: how Python runs your program

    A compiler translates your program and leaves. An interpreter stays, and carries out the program step by step while it runs. Take one apart: the real one behind Python 3 (called **CPython**), and a tiny one you can read in full.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Who runs<br/>your program?"] -->|"keep it in<br/>a quick form"| B["2. A tree becomes<br/>a flat list"]
        B -->|"something must<br/>carry it out"| C["3. The machine"]
        C -->|"its slots only<br/>point at things"| D["4. Things<br/>and names"]
        D -->|"stop asking the<br/>same question"| E["5. Learning<br/>while running"]
    """)
    return


@app.cell(hide_code=True)
def _():
    pile = mo.ui.slider(0, 6, value=3, label="after step", show_value=True)
    return (pile,)


@app.cell(hide_code=True)
def _(pile):
    _states = [[], ["5"], ["5", "2"], ["7"], ["7", "8"], ["15"], []]
    _acts = [
        "empty",
        "put 5 on",
        "put 2 on",
        "take two off, put 5 + 2 on",
        "put 8 on",
        "take two off, put 7 + 8 on",
        "take one off",
    ]
    _boxes = "".join(
        f'<div style="width:90px;text-align:center;border:1px solid #15a88a;background:#15a88a40;border-radius:4px;padding:2px;margin-top:3px">{v}</div>'
        for v in reversed(_states[pile.value])
    )
    mo.accordion(
        {
            "Optional refresher: what is a stack?": mo.vstack(
                [
                    mo.md(
                        "A pile of plates: you can only put one **on top**, or take the **top** one off."
                    ),
                    pile,
                    mo.Html(
                        f'<div style="height:78px;display:flex;flex-direction:column;justify-content:flex-end">{_boxes}</div><div>{_acts[pile.value]}</div>'
                    ),
                ]
            ),
            "Optional refresher: memory, addresses and pointers": mo.md(r"""
    Memory is one very long row of numbered bytes. The number of a byte is its **address**. A **pointer** is an address stored in memory: "the thing you want is over there". Following a pointer to a far place can cost a processor over 100 times as long as an addition, while the next byte in the row is usually ready.
            """),
            "Optional refresher: what a processor runs": mo.md(r"""
    A processor understands only its own **machine code**: tiny numbered commands such as "add these two numbers" or "continue at that address". Different kinds of processors have different commands. Everything else, Python included, must end up as machine code somehow.
            """),
            "Optional refresher: remainders and powers of two": mo.md(r"""
    $a \bmod n$ is the remainder of $a$ divided by $n$: $13 \bmod 8 = 5$. For $n = 2^k$, it is simply the last $k$ binary digits: $13 = 1101_2$ and $101_2 = 5$. That is the fastest remainder a computer can take.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Who runs your program?

    Every road begins with the text and a tree of its parts, as in the lesson [inside a compiler](inside_a_compiler.html). Pick a road, and look at **what still has to be there while the program runs**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Roads())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    So "Python has no compiler" is wrong: CPython compiles to **bytecode**, instructions for a machine that doesn't exist, and then plays that machine. Both roads cost time, but at different moments. This is a parcel shop adding up its bill, timed with real CPython and Clang (all timings here are from one Apple M2 Max):
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Race(ms=MEASURED))
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"T_{\text{interpret}} = s + n\,a",
                "Start in s seconds, then a seconds for each of n parcels.",
            ),
            (
                r"T_{\text{compile}} = c + s' + n\,b",
                "Translate first, in c seconds. Then start, and work at b per parcel.",
            ),
            (r"c + s' + n\,b \;<\; s + n\,a", "When is compiling done first?"),
            (r"c + s' - s \;<\; n\,(a - b)", "Collect the n terms on one side."),
            (
                r"n \;>\; \frac{c + s' - s}{a - b}",
                "Divide by a − b, which is positive because compiled work is faster.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. A tree becomes a flat list

    Section 1 kept the program around while it runs, so its form matters. Walk the tree once, children before parents, and write one instruction per node. **Step through it, or change the formula.**
    """)
    return


@app.cell(hide_code=True)
def _():
    formula = mo.ui.text(value="(p + 2) * 3 - t", label="formula with p and t", full_width=False)
    formula  # noqa: B018
    return (formula,)


@app.cell(hide_code=True)
def _(formula):
    try:
        _data = flatten(formula.value, {"p": 5, "t": 8})
        _view = mo.ui.anywidget(Flatten(data=_data, at=min(3, len(_data["code"]))))
    except (ValueError, SyntaxError) as _error:
        _what = "this isn't a complete formula" if isinstance(_error, SyntaxError) else _error
        _view = mo.callout(mo.md(f"**Can't draw this:** {_what}."), kind="warn")
    _view  # noqa: B018
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The list has no brackets and no pointers. How can we be sure that every value is on the stack when it's needed? Write $\text{code}(e)$ for the instructions of a formula $e$, and $S$ for whatever is on the stack already.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"S \;\xrightarrow{\;\text{code}(e)\;}\; S,\, e",
                "Claim: the code of any formula puts exactly its value on top, and leaves S alone.",
            ),
            (
                r"S \;\xrightarrow{\;\text{LOAD } x\;}\; S,\, x",
                "True for a single number or name: one instruction, one new value.",
            ),
            (
                r"\text{code}(a + b) = \text{code}(a),\; \text{code}(b),\; \text{ADD}",
                "A bigger formula: children first, then the parent.",
            ),
            (
                r"S \;\xrightarrow{\;\text{code}(a)\;}\; S,\, a \;\xrightarrow{\;\text{code}(b)\;}\; S,\, a,\, b",
                "Suppose the claim holds for a and b, which are smaller.",
            ),
            (
                r"S,\, a,\, b \;\xrightarrow{\;\text{ADD}\;}\; S,\, a + b",
                "ADD takes two and gives one, so the claim holds for a + b too.",
            ),
            (
                r"H(a + b) = \max(H(a),\; 1 + H(b))",
                "So it holds for all formulas. H, the most places code(e) ever needs, is known in advance.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Is flat faster?** I ran the same long program in both forms, on two small engines written in C. A tidy tree loses by 2 times; once it is large and scattered, as after a lot of memory traffic, it loses by over 20.
    """)
    return


@app.cell(hide_code=True)
def _():
    memory_chart(
        [
            (size, form, ns)
            for size, tidy, messy, flat in GROWING
            for form, ns in [
                ("tree, neatly in order", tidy),
                ("tree, scattered in memory", messy),
                ("flat list", flat),
            ]
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Each statement took 336 bytes as a tree, and 12 as a list. The book [Crafting Interpreters](https://craftinginterpreters.com/chunks-of-bytecode.html) builds both kinds in full, and explains why most well-known interpreters chose the list.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. The machine that carries it out

    Section 2 made the list. Now something has to run it: a loop that **fetches** an instruction, **decides** what it means, **does** it, and moves on. Step through the parcel shop, and watch what a call does. You can also change the program.
    """)
    return


@app.cell(hide_code=True)
def _():
    program = mo.ui.code_editor(value=PROGRAM, language="python", debounce=True, min_height=230)
    program  # noqa: B018
    return (program,)


@app.cell(hide_code=True)
def _(program):
    try:
        _view = mo.ui.anywidget(Machine(data=record(program.value)))
    except Exception as _error:  # noqa: BLE001, the reader's program can fail in any way
        _view = mo.callout(
            mo.md(f"**{type(_error).__name__}:** {html.escape(str(_error))}"), kind="warn"
        )
    _view  # noqa: B018
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Each running call has a **frame**: numbered **slots** for its own names, a small **stack**, and its place in the code. The **code object** is shared, so a function that calls itself needs many frames but only one list of instructions.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "The whole loop": mo.md(f"```python\n{part('def run(code', None)}\n```"),
            "The frame": mo.md(f"```python\n{part('class Frame', 'def run(code')}\n```"),
            "The compiler, for formulas": mo.md(
                f"```python\n{part('    def value(self', '    def finish(self')}\n```"
            ),
            "CPython's version of +": mo.md("""
    ```c
    op(_BINARY_OP, (lhs, rhs -- res)) {
        PyObject *lhs_o = PyStackRef_AsPyObjectBorrow(lhs);
        PyObject *rhs_o = PyStackRef_AsPyObjectBorrow(rhs);
        PyObject *res_o = _PyEval_BinaryOps[oparg](lhs_o, rhs_o);
        if (res_o == NULL) {
            ERROR_NO_POP();
        }
        res = PyStackRef_FromPyObjectSteal(res_o);
        DECREF_INPUTS();
    }
    ```

    From [Python/bytecodes.c](https://github.com/python/cpython/blob/v3.14.2/Python/bytecodes.c), without one debug check. The first line says what it takes from the stack and what it puts back; a script turns these definitions into the C code of the loop.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    CPython runs calls the same way: since version 3.11, a Python function that calls another one just gets [a new frame](https://github.com/python/cpython/blob/v3.14.2/InternalDocs/frames.md), and the loop goes on. Frames sit side by side in one block of memory, so making one is little more than moving a pointer.

    ### Your turn: write the loop

    The code is a list of pairs: `("PUSH", 5)`, `("ADD", None)`, `("MUL", None)`, or `("JUMP_IF_ZERO", 7)`, which takes one value and continues at instruction 7 if it was 0. Return the top of the stack at the end. Click outside the box to test it.
    """)
    return


@app.cell(hide_code=True)
def _():
    loop_editor = mo.ui.code_editor(
        value=dedent("""
        def run(code):
            stack, at = [], 0
            while at < len(code):
                op, arg = code[at]
                at += 1
                if op == "PUSH":
                    stack.append(arg)
            return stack[-1]
        """).strip(),
        language="python",
        debounce=True,
    )
    loop_editor  # noqa: B018
    return (loop_editor,)


@app.cell(hide_code=True)
def _(loop_editor):
    _P, _A, _M, _J = (
        (lambda n: ("PUSH", n)),
        ("ADD", None),
        ("MUL", None),
        (lambda n: ("JUMP_IF_ZERO", n)),
    )
    _tests = [
        ("5", [_P(5)], 5),
        ("5 + 2", [_P(5), _P(2), _A], 7),
        ("(5 + 2) * 3", [_P(5), _P(2), _A, _P(3), _M], 21),
        ("jump when 0", [_P(1), _P(0), _J(4), _P(9), _P(4), _A], 5),
        ("stay when not 0", [_P(1), _P(6), _J(4), _P(9), _P(4), _A], 13),
    ]
    try:
        _got = run_reader_code(loop_editor.value, "run", [(list(c),) for _, c, _ in _tests])
        _good = [g == want for g, (_, _, want) in zip(_got, _tests, strict=True)]
        _lines = [
            f"- {'✓' if ok else '✗'} `{name}` gives {html.escape(repr(g))}"
            + ("" if ok else f", should be {want}")
            for ok, g, (name, _, want) in zip(_good, _got, _tests, strict=True)
        ]
        _text = ("**That is a virtual machine.**\n\n" if all(_good) else "") + "\n".join(_lines)
        _kind = "success" if all(_good) else "warn"
    except Exception as _error:  # noqa: BLE001, the reader's code can fail in any way
        _text, _kind = f"**{type(_error).__name__}:** {html.escape(str(_error))}", "warn"
    mo.vstack(
        [
            mo.callout(mo.md(_text), kind=_kind),
            mo.accordion(
                {
                    "Hint": mo.md(
                        "`ADD` takes two values with `stack.pop()` and appends one. A jump only changes `at`."
                    ),
                    "Solution": mo.md("""
    ```python
    def run(code):
        stack, at = [], 0
        while at < len(code):
            op, arg = code[at]
            at += 1
            if op == "PUSH":
                stack.append(arg)
            elif op == "ADD":
                stack.append(stack.pop() + stack.pop())
            elif op == "MUL":
                stack.append(stack.pop() * stack.pop())
            elif op == "JUMP_IF_ZERO":
                if stack.pop() == 0:
                    at = arg
        return stack[-1]
    ```
                    """),
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Things and names

    The slots in section 3 don't hold numbers or lists. They hold **pointers** to objects elsewhere in memory, and each object carries its type and a **reference count**: how many arrows point at it. A compiled C program leaves the cleaning up to you; here, it is the interpreter's job. **Cut some arrows.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Heap())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Counting frees most objects the moment they are lost, but costs a little work at every copy of a pointer. The [cycle collector](https://github.com/python/cpython/blob/v3.14.2/InternalDocs/garbage_collector.md) runs now and then, only for what counting misses.

    ### Finding a name

    A function's own names became slot numbers while compiling. Global names, attributes and modules can change at any time, so they live in **dictionaries**. Add names, and watch where they land. (Python mixes a secret number into its text hashes; I use a simple fixed hash.)
    """)
    return


@app.cell(hide_code=True)
def _():
    _names = ["+ship", "+total", "+prices", "+bill", "+post", "?post"]
    mo.ui.anywidget(Names(first=_names, log=_names))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    When a place is taken, CPython hops from place $i$ to $5i + 1 + p$, where $p$ is made from the remaining digits of the hash and soon shrinks to 0. Could it hop in circles and miss a free place for ever? From then on, the rule in a table of $2^k$ places is:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"i_{n+1} = (5\,i_n + 1) \bmod 2^k, \qquad i_0 = 0",
                "The hops once p is 0. Start at 0; we show that all places are visited.",
            ),
            (
                r"i_n = 1 + 5 + \dots + 5^{n-1} \equiv \frac{5^n - 1}{4}",
                "Put the rule into itself n times (≡: the same remainder for 2 to the k).",
            ),
            (
                r"i_m = i_n \iff 2^{k+2} \text{ divides } 5^n\,(5^{m-n} - 1)",
                "Two hops m > n meet when their difference is a multiple of 2 to the k. Multiply by 4.",
            ),
            (
                r"\iff 2^{k+2} \text{ divides } 5^{d} - 1, \qquad d = m - n",
                "Powers of 5 are odd, so they don't help.",
            ),
            (
                r"5^{2d} - 1 = (5^{d} - 1)(5^{d} + 1)",
                "Doubling d adds exactly one factor 2: a power of 5, plus 1, is even but not a multiple of 4.",
            ),
            (
                r"5^{db} - 1 = (5^{d} - 1)(1 + 5^d + \dots + 5^{d(b-1)})",
                "For odd b, the last bracket is a sum of b odd numbers: odd, so no new factor 2.",
            ),
            (
                r"d = 2^a b: \quad 5^d - 1 = 2^{a+2} \cdot \text{odd}",
                "Begin with 5 − 1 = 4, two factors 2. Double a times; the odd b adds none.",
            ),
            (
                r"2^{k+2} \text{ divides } 5^d - 1 \iff a \ge k",
                "Now count the factors 2 on both sides.",
            ),
            (
                r"i_m = i_n \iff 2^k \mid m - n",
                "The bar means: divides. So the first repeat comes after all 2 to the k places. Every place is visited.",
            ),
        ],
        height=215,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    At most two thirds of the table are ever filled, so a free place always exists and the search ends. The rule and the layout are explained in the comments of [Objects/dictobject.c](https://github.com/python/cpython/blob/v3.14.2/Objects/dictobject.c).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Learning while running

    Section 4 shows the price of freedom: before each `+`, the interpreter must find out what its inputs are. A compiler for C knows that in advance. But in practice, one `+` in a loop nearly always sees the same types, so CPython **makes a guess and rewrites the instruction**. Feed it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Rewrite())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The counters are CPython's own: a new instruction rewrites itself on its second run, and a wrong one gets 53 misses before it guesses again. When is a guess worth it, if general work takes $g$, the fast way $f$, and noticing a wrong guess costs $m$ extra?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"T = h\,f + (1 - h)(m + g)", "Average time, if a share h of the guesses is right."),
            (r"h\,f + (1 - h)(m + g) \;<\; g", "Guessing pays if this beats the general way."),
            (r"m + g - h\,(m + g - f) \;<\; g", "Multiply out, and collect h."),
            (r"m \;<\; h\,(m + g - f)", "Subtract g on both sides, and move the h term over."),
            (
                r"h \;>\; \frac{m}{m + (g - f)}",
                "Divide. If misses are cheap and the saving is large, even a poor guess pays.",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The same trick works wherever the interpreter keeps asking the same question. [PEP 659](https://peps.python.org/pep-0659/) describes the idea, and the notes live right inside the bytecode, in an **inline cache**.

    | Instruction | It assumes | It checks | It skips |
    | --- | --- | --- | --- |
    | `LOAD_GLOBAL` | the dictionary's keys haven't changed | one version number | the whole search from section 4 |
    | `LOAD_ATTR` | the object has the same type as before | the type's version number | searching the type and its parents |
    | `CALL` | it's the same function | the function's version number | working out how to pass the inputs |
    | `FOR_ITER` | it loops over a list | the iterator's type | asking the type how to get the next item |

    I built CPython 3.14.2 twice, once with this switched off. The parcel shop needed **51 ns per parcel without rewriting, and 31 ns with it**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### What makes an engine fast?

    To see what each idea is worth, I wrote the parcel sum for small engines in C, adding one idea at a time.
    """)
    return


@app.cell(hide_code=True)
def _():
    speed_chart(ENGINES)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The largest step is **numbers without boxes**: keeping a number itself on the stack instead of a pointer to an object that must be made, counted and freed. JavaScript and Lua engines do this, and the book shows [a clever way](https://craftinginterpreters.com/optimization.html); CPython still makes an object for every integer above 256. The order matters, though: the flat list gains nothing here because slow boxes and name searches hide it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "How can a jump after every instruction help?": mo.vstack(
                [
                    mo.md("""
    A processor guesses where each jump will go, and is slow when the guess is wrong. With one shared `switch`, a single jump leads to every instruction. With a jump at the end of each one, the processor can learn that, say, `ADD` is usually followed by `STORE`.
                    """),
                    mo.ui.tabs(
                        {
                            "One shared switch": mo.md("""
    ```c
    for (;;) {
        Ins x = *ip++;
        switch (x.op) {              // every instruction comes through here
            case LOAD: *sp++ = slots[x.arg]; break;
            case STORE: slots[x.arg] = *--sp; break;
        }
    }
    ```
                            """),
                            "A jump in each": mo.md("""
    ```c
    #define NEXT x = *ip++; goto *target[x.op]

    load:  *sp++ = slots[x.arg]; NEXT;      // each has its own jump
    store: slots[x.arg] = *--sp; NEXT;
    ```
                            """),
                        }
                    ),
                    mo.md("""
    CPython uses the second form when the C compiler allows it. Version 3.14 can also be built with one small C function per instruction, each [ending in a call](https://docs.python.org/3.14/whatsnew/3.14.html) to the next.
                    """),
                ]
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### The last step: becoming a compiler

    Even perfect instructions are fetched one by one. A **just-in-time compiler** (JIT) waits until a loop has run thousands of times, and then translates that path. CPython 3.14 has an experimental one, switched off by default; this is what it recorded for the parcel shop:
    """)
    return


@app.cell(hide_code=True)
def _():
    jit_stage = mo.ui.radio(
        {
            "1. Instructions": 0,
            "2. Cut into micro-steps": 1,
            "3. Cross out proven checks": 2,
            "4. Paste machine code": 3,
        },
        value="3. Cross out proven checks",
        inline=True,
    )
    jit_stage  # noqa: B018
    return (jit_stage,)


@app.cell(hide_code=True)
def _(jit_stage):
    mo.vstack(
        [
            trace_view(jit_stage.value),
            mo.md(
                [
                    "One trip through the loop. Blue steps belong to `total`, purple ones to `ship`: the path runs **straight through the call**.",
                    "Every instruction becomes small steps, so that the checks (`_CHECK`, `_GUARD`) are separate from the work.",
                    "Three checks can go. The `2` in `ship` is surely an int, and so is the result of `price + 2`. The third asks whether an extension has replaced the whole loop, and CPython would throw this path away if one did.",
                    "For each step, a piece of machine code was prepared when Python was built. The JIT pastes them in a row, and fills in the addresses: [copy and patch](https://arxiv.org/abs/2011.13127).",
                ][jit_stage.value]
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    If a remaining check fails, the machine code gives up and hands the frame back to the normal loop. That is the big difference from a compiler that runs in advance: **a JIT may be wrong about the future, because the interpreter is still there to catch it.**

    ## Putting it together: a map of CPython

    Click a part. The left strip exists in a compiler too; everything else stays in memory for as long as your program runs.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Inside())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### The lab: the Python in this page

    This page runs real CPython. Write any function that takes `prices`, choose what's in the list, and see its bytecode before and after running. **Challenge:** find a program in which at least one `BINARY_OP` never gets a fast version, although it runs 50 times.
    """)
    return


@app.cell(hide_code=True)
def _():
    KINDS = {
        "whole numbers": [3, 5, 8, 2],
        "decimals": [3.5, 5.25, 8.0, 2.5],
        "a mix of both": [3, 5.25, 8, 2.5],
        "no parcels": [],
    }
    lab = mo.ui.code_editor(
        value=PROGRAM[: PROGRAM.index("bill")].strip(),
        language="python",
        debounce=True,
        min_height=210,
    )
    lab_kind = mo.ui.dropdown(list(KINDS), value="whole numbers", label="prices")
    lab_times = mo.ui.slider(0, 50, value=10, label="how often it runs", show_value=True)
    mo.vstack([lab, mo.hstack([lab_kind, lab_times], justify="start", gap=2, wrap=True)])
    return KINDS, lab, lab_kind, lab_times


@app.cell(hide_code=True)
def _(KINDS, lab, lab_kind, lab_times):
    try:
        _result, _functions, _before, _after = look_inside(
            lab.value, KINDS[lab_kind.value], lab_times.value
        )
        _changed = sum(
            a[0] != b[0]
            for x, y in zip(_before, _after, strict=True)
            for b, a in zip(x, y, strict=True)
        )
        _slow = any(a[0] == "BINARY_OP" for y in _after for a in y)
        _solved = _slow and lab_times.value == 50 and KINDS[lab_kind.value]
        _view = mo.vstack(
            [
                mo.md(
                    f"Result: `{html.escape(repr(_result))[:80]}`. **{_changed} instructions rewrote themselves** in {lab_times.value} runs on `{KINDS[lab_kind.value]}`."
                ),
                mo.callout(
                    mo.md(
                        "**Challenge solved:** a `BINARY_OP` is still general after 50 runs, so no fast version fits its inputs (or that line never ran)."
                        if _solved
                        else "**Challenge open.** Which values can you add or multiply that aren't plain numbers or text? Set the runs to 50."
                    ),
                    kind="success" if _solved else "info",
                ),
                code_table(_functions, _before, _after),
            ]
        )
    except Exception as _error:  # noqa: BLE001, the reader's code can fail in any way
        _view = mo.callout(
            mo.md(f"**{type(_error).__name__}:** {html.escape(str(_error))}"), kind="warn"
        )
    _view  # noqa: B018
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Take it with you

    `tiny.py` is the whole interpreter from section 3 in one file, about 230 lines: a compiler for a small part of Python, and the machine. Python's own `ast` module does the parsing.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("""
    ```python
    from tiny import compile_source, run

    code = compile_source("t = 0\\nfor p in [3, 5]:\\n    t = t + p * 2")
    print(code.ops[:2])  # [('LOAD_CONST', 0), ('STORE_GLOBAL', 0)]
    print(run(code))  # {'t': 16, 'p': 5}
    ```
            """),
            mo.download(TINY_SOURCE.encode(), filename="tiny.py", label="Download tiny.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Check yourself

    Drag each job to the part that does it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Who does what?",
            left=[
                "bytecode compiler",
                "evaluation loop",
                "frame",
                "inline cache",
                "cycle collector",
                "JIT",
            ],
            right=[
                "keeps the slots and stack of one running call",
                "frees objects that only point at each other",
                "writes the flat list of instructions",
                "translates a busy loop to machine code",
                "fetches, decides, does, repeats",
                "remembers what an instruction saw last time",
            ],
            correct_matches={0: 2, 1: 4, 2: 0, 3: 5, 4: 1, 5: 3},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Left out:** how text becomes a tree (see [inside a compiler](inside_a_compiler.html)), how exceptions find their handler, machines with registers instead of a stack, and threads: normally one lock lets a single thread run bytecode at a time, which also keeps the counts of section 4 safe.
    """)
    return


if __name__ == "__main__":
    app.run()
