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
# title = "LLVM IR: the language between C++ and the processor"
# summary = "Watch Clang turn functions and loops into LLVM IR line by line, run the result, see how types choose each instruction, and follow the optimizer as boxes become names."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="LLVM IR")

with app.setup:
    import ast
    import re
    import sys
    import types
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = C++ and what you picked, orange = memory,
    # purple = blocks and jumps, green = names and calculations, red = broken.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { plain: "#8a8f98", cpp: "#2f7fe0", mem: "#e07b00", jump: "#a44bb3", calc: "#15a88a", bad: "#e0442e" };
    const make = (tag, attrs = {}, text) => {
      const node = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    const div = cls => { const d = document.createElement("div"); d.className = cls; return d; };
    const button = (text, act) => { const b = document.createElement("button"); b.textContent = text; b.addEventListener("click", act); return b; };
    const listen = (model, names, draw) => {
      names.forEach(n => model.on(`change:${n}`, draw)); draw();
      return () => names.forEach(n => model.off(`change:${n}`, draw));
    };
    const save = (model, values) => { Object.entries(values).forEach(([k, v]) => model.set(k, v)); model.save_changes(); };
    const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));
    // Buttons of which one is on: [value, text] pairs for one trait.
    const choice = (model, key, list) => { const all = list.map(([v, t]) => [v, button(t, () => save(model, { [key]: v }))]);
      return [all.map(a => a[1]), () => all.forEach(([v, b]) => b.setAttribute("aria-pressed", v === model.get(key)))]; };
    const span = (cls, text) => { const s = document.createElement("span"); s.className = cls; s.textContent = text; return s; };
    // What a line of IR does decides its colour: memory, jumps and calls, or calculation.
    const kind = t => { const op = (t.match(/^\s+(?:%[\w.]+ = )?(?:tail )?([a-z]\w*)/) || [])[1]; return !op ? "head" : ["alloca", "load", "store"].includes(op) ? "mem" : ["br", "ret", "call", "phi"].includes(op) && !t.includes("@llvm") ? "jump" : "calc"; };
    // One line of IR as HTML, with its instruction name coloured.
    const irLine = t => { const d = div("ln"); const m = t.match(/^(\s+(?:%[\w.]+ = )?)([a-z]\w*)(.*)$/); 
      if (m) d.append(m[1], span("op " + kind(t), m[2]), m[3]); else { const i = t.indexOf(";"); if (i > 0) d.append(span("lab", t.slice(0, i).trimEnd()), span("dim", "  " + t.slice(i))); else d.append(span(/:$/.test(t) ? "lab" : "", t || " ")); } return d; };
    """

    BASE_CSS = """
    .pg { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); }
    .pg button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .pg button[aria-pressed=true] { background: #2f7fe033; border-color: #2f7fe0; }
    .pg button:disabled { opacity: .35; cursor: default; }
    .pg .bar { display: flex; flex-wrap: wrap; gap: 7px; margin: 4px 0 8px; align-items: center; }
    .pg input[type=range] { accent-color: #2f7fe0; }
    .pg .code { font: 11.5px/1.5 ui-monospace, Menlo, Consolas, monospace; background: light-dark(#f6f7f8, #1d2126); border-radius: 8px; padding: 8px 10px; box-sizing: border-box; }
    .pg .ln { white-space: pre-wrap; overflow-wrap: anywhere; padding: 0 4px 0 3.2em; text-indent: -2.8em; border-left: 3px solid transparent; border-radius: 3px; }
    .pg .op { font-weight: 700; } .pg .mem { color: light-dark(#b86200, #f0a04b); } .pg .jump { color: light-dark(#8f35a0, #d58be2); } .pg .calc { color: light-dark(#0d7f68, #3fd0b2); }
    .pg .lab { font-weight: 700; color: light-dark(#8f35a0, #d58be2); } .pg .dim { color: #8a8f98; }
    .pg .say { min-height: 3em; line-height: 1.45; margin: 8px 0; }
    .pg .cols { display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-start; }
    .pg h5 { margin: 0 0 4px; font: 600 12px system-ui, sans-serif; color: light-dark(#59606b, #a9b0ba); }
    """

    TINYCLANG = r'''
    """A tiny Clang: turns a small part of C++ into LLVM IR, the way clang -O0 does for 64-bit Linux on x86."""

    import math
    import re
    import struct

    # type: (IR type, bytes, name in mangled function names, rank for arithmetic)
    TYPES = {
        "void": ("void", 0, "v", 0),
        "bool": ("i1", 1, "b", 1),
        "char": ("i8", 1, "c", 2),
        "int": ("i32", 4, "i", 3),
        "unsigned": ("i32", 4, "j", 4),
        "long": ("i64", 8, "l", 5),
        "double": ("double", 8, "d", 6),
    }
    LEVELS = [["||"], ["&&"], ["|"], ["^"], ["&"], ["==", "!="], ["<", ">", "<=", ">="], ["<<", ">>"], ["+", "-"], ["*", "/", "%"]]
    ASSIGN = ["=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="]
    TOKEN = re.compile(r"\s+|//[^\n]*|(\d+\.\d*|\d+[uUlL]*|'[^'\\]'|\w+|<<=|>>=|[-+*/%&|^=!<>]=|&&|\|\||<<|>>|\+\+|--|[-+*/%&|^=!<>~?:;,(){}\[\]])")


    class CodeError(Exception):
        """A mistake in the C++ code, or something this tiny compiler doesn't know."""


    def is_ptr(t):
        return t.endswith("*")


    def is_array(t):
        return t.endswith("]")


    def ir_type(t):
        if is_ptr(t):
            return "ptr"
        if is_array(t):
            inner, n = t[:-1].split("[")
            return f"[{n} x {memory_type(inner)}]"
        return TYPES[t][0]


    def memory_type(t):
        return "i8" if t == "bool" else ir_type(t)


    def size(t):
        if is_ptr(t):
            return 8
        if is_array(t):
            inner, n = t[:-1].split("[")
            return size(inner) * int(n)
        return TYPES[t][1]


    def align(t):
        if is_array(t):
            return 16 if size(t) >= 16 else size(t.split("[")[0])
        return size(t)


    def signed(t):
        return t in ("char", "int", "long")


    class Node:
        """A piece of the syntax tree. span says which characters of the text it came from."""

        def __init__(self, kind, span, type=None, **parts):
            self.kind, self.span, self.type = kind, span, type
            self.__dict__.update(parts)


    # ---------------------------------------------------------------- reading the text
    class Parser:
        def __init__(self, text):
            self.text, self.tokens, at = text, [], 0
            while at < len(text):
                m = TOKEN.match(text, at)
                if not m:
                    self.fail(f"I can't read {text[at]!r}", at)
                if m[1]:
                    self.tokens.append((m[1], at, m.end()))
                at = m.end()
            self.tokens.append(("", len(text), len(text)))
            self.i, self.scopes, self.functions = 0, [{}], {}

        def fail(self, message, at=None):
            at = self.tokens[self.i][1] if at is None else at
            raise CodeError(f"Line {self.text[:at].count(chr(10)) + 1}: {message}")

        @property
        def now(self):
            return self.tokens[self.i][0]

        def peek(self, n=1):
            return self.tokens[min(self.i + n, len(self.tokens) - 1)][0]

        def take(self, *wanted):
            if wanted and self.now not in wanted:
                self.fail(f"expected {' or '.join(wanted)}, but found {self.now or 'the end'!r}")
            self.i += 1
            return self.tokens[self.i - 1][0]

        def start(self):
            return self.tokens[self.i][1]

        def span(self, start):
            return (start, self.tokens[self.i - 1][2])

        def at_type(self, n=0):
            return self.peek(n) in TYPES or self.peek(n) == "const"

        def read_type(self):
            const = self.now == "const" and bool(self.take())
            if self.now not in TYPES:
                self.fail(f"I don't know the type {self.now!r}")
            t = self.take()
            if t in ("unsigned", "long") and self.now == "int":
                self.take()
            constant = const
            while self.now == "*":
                self.take()
                t, const, constant = ("const " if const else "") + t + "*", False, False
            return t, constant

        def program(self):
            out = []
            while self.now:
                out.append(self.function())
            if not out:
                raise CodeError("Write a function first.")
            return out

        def name(self):
            if not re.match(r"[A-Za-z_]", self.now) or self.now in TYPES or self.now in ("if", "for", "while", "return", "const", "else", "do"):
                self.fail(f"expected a name, but found {self.now or 'the end'!r}")
            return self.take()

        def function(self):
            start = self.start()
            result, _ = self.read_type()
            name = self.name()
            if name == "main":
                self.fail("main follows special rules. Please use another name")
            if self.now != "(":
                self.fail("only functions may stand outside of functions here")
            self.take("(")
            params, self.scopes = [], [{}]
            while self.now != ")":
                if params:
                    self.take(",")
                at = self.start()
                t, const = self.read_type()
                if t == "void":
                    self.fail("a parameter can't be void")
                p = self.declare(self.name(), t, const)
                if self.now == "[":
                    self.take()
                    self.take("]")
                    p.type = ("const " if const else "") + p.type + "*"
                    p.const = False
                p.span = self.span(at)
                params.append(p)
            self.take(")")
            head = self.span(start)
            if name in self.functions:
                self.fail(f"there already is a function {name}")
            fn = Node("function", None, result, name=name, params=params, head=head)
            self.functions[name] = fn
            self.result = result
            fn.body = self.block()
            fn.span = self.span(start)
            return fn

        def declare(self, name, t, const=False):
            if name in self.scopes[-1]:
                self.fail(f"there already is a {name} here")
            v = self.scopes[-1][name] = Node("variable", None, t, name=name, const=const)
            return v

        def block(self):
            start = self.start()
            self.take("{")
            self.scopes.append({})
            inside = []
            while self.now != "}":
                if not self.now:
                    self.fail("a } is missing")
                inside.append(self.statement())
            self.take("}")
            self.scopes.pop()
            return Node("block", self.span(start), inside=inside)

        def scoped(self):
            self.scopes.append({})
            s = self.statement()
            self.scopes.pop()
            return s

        def declaration(self):
            start = self.start()
            base, const = self.read_type()
            out = []
            while True:
                at = self.start() if out else start
                t = base
                if out and self.now == "*":
                    self.fail("please declare pointers one by one")
                name = self.name()
                if self.now == "[":
                    self.take()
                    if not self.now.isdigit() or int(self.now) == 0:
                        self.fail("an array needs a size, such as [4]")
                    t = f"{t}[{int(self.take())}]"
                    self.take("]")
                    if self.now == "=":
                        self.fail("please fill arrays one place at a time")
                if t == "void":
                    self.fail("a variable can't be void")
                var = Node("variable", None, t, name=name, const=const)
                value = None
                if name in self.scopes[-1] or (len(self.scopes) == 2 and name in self.scopes[0]):
                    self.fail(f"there already is a {name} here")
                self.scopes[-1][name] = var
                if self.now == "=":
                    self.take()
                    value = self.convert(self.assignment(), t)
                elif const:
                    self.fail(f"{name} is const, so it needs a value")
                out.append(Node("declare", self.span(at), var=var, value=value))
                if self.now != ",":
                    break
                self.take()
            self.take(";")
            for d in out:
                d.span = (d.span[0], self.span(start)[1] if d is out[-1] else d.span[1])
            return Node("declarations", self.span(start), inside=out)

        def condition(self):
            self.take("(")
            c = self.convert(self.expression(), "bool")
            self.take(")")
            return c

        def statement(self):
            start, word = self.start(), self.now
            if word == "{":
                return self.block()
            if self.at_type():
                return self.declaration()
            if word == ";":
                self.take()
                return Node("block", self.span(start), inside=[])
            if word == "if":
                self.take()
                test, then, other = self.condition(), self.scoped(), None
                if self.now == "else":
                    self.take()
                    other = self.scoped()
                return Node("if", self.span(start), test=test, then=then, other=other)
            if word == "while":
                self.take()
                return Node("while", self.span(start), test=self.condition(), body=self.scoped()).at(self, start)
            if word == "do":
                self.take()
                body = self.scoped()
                self.take("while")
                test = self.condition()
                self.take(";")
                return Node("do", self.span(start), test=test, body=body)
            if word == "for":
                self.take()
                self.take("(")
                self.scopes.append({})
                first = self.statement() if self.at_type() or self.now == ";" else self.simple()
                test = None if self.now == ";" else self.convert(self.expression(), "bool")
                self.take(";")
                after = None if self.now == ")" else self.expression()
                self.take(")")
                body = self.scoped()
                self.scopes.pop()
                return Node("for", self.span(start), first=first, test=test, after=after, body=body)
            if word in ("break", "continue"):
                self.take()
                self.take(";")
                return Node(word, self.span(start))
            if word == "return":
                self.take()
                value = None
                if self.now != ";":
                    if self.result == "void":
                        self.fail("a void function can't return a value")
                    value = self.convert(self.expression(), self.result)
                elif self.result != "void":
                    self.fail(f"this function must return a value of type {self.result}")
                self.take(";")
                return Node("return", self.span(start), value=value)
            return self.simple()

        def simple(self):
            start = self.start()
            e = self.expression()
            self.take(";")
            return Node("do it", self.span(start), value=e)

        # expressions, from weak to strong
        def expression(self):
            return self.assignment()

        def assignment(self):
            start = self.start()
            left = self.ternary()
            if self.now not in ASSIGN:
                return left
            op = self.take()
            self.changeable(left)
            right = self.assignment()
            if op == "=":
                return Node("assign", self.span(start), left.type, left=left, right=self.convert(right, left.type))
            op, t = op[:-1], left.type
            if is_ptr(t):
                if op not in "+-" or self.promoted(right.type) not in ("int", "unsigned", "long"):
                    self.fail("a pointer can only move by whole numbers")
                return Node("update", self.span(start), t, op=op, left=left, right=self.convert(right, self.promoted(right.type)), work=t)
            if op in ("<<", ">>"):
                work, right = self.promoted(t), self.convert(right, self.promoted(right.type))
            else:
                work = self.common(t, right.type)
                right = self.lift(right, work)
            self.check_op(op, work)
            return Node("update", self.span(start), t, op=op, left=left, right=right, work=work)

        def changeable(self, e):
            if e.kind not in ("name", "index", "deref") or is_array(e.type):
                self.fail("the left side of = must be a variable or a place in memory", e.span[0])
            if e.kind == "name" and e.var.const:
                self.fail(f"{e.var.name} is const, so it can't change", e.span[0])
            if e.kind != "name" and e.base_type.startswith("const "):
                self.fail("this memory is const, so it can't change", e.span[0])

        def ternary(self):
            start = self.start()
            test = self.binary(0)
            if self.now != "?":
                return test
            self.take()
            a = self.assignment()
            self.take(":")
            b = self.assignment()
            test = self.convert(test, "bool")
            a, b = self.decay(a), self.decay(b)
            t = a.type if a.type == b.type else self.common(a.type, b.type)
            if t == "void":
                self.fail("both sides of : need a value")
            return Node("choose", self.span(start), t, test=test, a=self.lift(a, t) if a.type != t else a, b=self.lift(b, t) if b.type != t else b)

        def binary(self, level):
            if level == len(LEVELS):
                return self.unary()
            start = self.start()
            left = self.binary(level + 1)
            while self.now in LEVELS[level]:
                at = self.tokens[self.i][1:]
                op = self.take()
                left = self.combine(op, left, self.binary(level + 1), self.span(start), at)
            return left

        def promoted(self, t):
            return "int" if t in ("bool", "char") else t

        def common(self, a, b):
            if any(is_ptr(t) or is_array(t) or t == "void" for t in (a, b)):
                self.fail(f"I can't combine {a} and {b} here")
            a, b = self.promoted(a), self.promoted(b)
            return a if TYPES[a][3] >= TYPES[b][3] else b

        def check_op(self, op, t):
            if t == "double" and op in ("%", "&", "|", "^", "<<", ">>"):
                self.fail(f"{op} doesn't work with double")

        def combine(self, op, a, b, span, at):
            if op in ("&&", "||"):
                return Node("logic", span, "bool", op=op, a=self.convert(a, "bool"), b=self.convert(b, "bool"), at=at)
            a, b = self.decay(a), self.decay(b)
            if is_ptr(a.type) or is_ptr(b.type):
                if op in ("+", "-") and is_ptr(a.type) and self.promoted(b.type) in ("int", "unsigned", "long"):
                    return Node("move", span, a.type, op=op, a=a, b=self.convert(b, self.promoted(b.type)), at=at)
                if a.type.replace("const ", "") == b.type.replace("const ", ""):
                    if op in ("==", "!=", "<", ">", "<=", ">="):
                        return Node("compare", span, "bool", op=op, a=a, b=b, at=at)
                    if op == "-":
                        return Node("distance", span, "long", a=a, b=b, at=at)
                self.fail(f"I can't use {op} with {a.type} and {b.type}", at[0])
            if op in ("<<", ">>"):
                t = self.promoted(a.type)
                self.check_op(op, t if b.type != "double" else "double")
                return Node("math", span, t, op=op, a=self.convert(a, t), b=self.convert(b, self.promoted(b.type)), at=at)
            t = self.common(a.type, b.type)
            self.check_op(op, t)
            kind, out = ("compare", "bool") if op in ("==", "!=", "<", ">", "<=", ">=") else ("math", t)
            return Node(kind, span, out, op=op, a=self.lift(a, t), b=self.lift(b, t), at=at)

        def lift(self, e, t):
            """In calculations, bool and char first become int. Clang only shows that step before double."""
            return self.convert(self.convert(e, self.promoted(e.type)) if t == "double" else e, t)

        def decay(self, e):
            if is_array(e.type):
                return Node("decay", e.span, e.type.split("[")[0] + "*", value=e)
            return e

        def convert(self, e, t):
            e = self.decay(e)
            if e.type == t:
                return e
            if is_ptr(e.type) and is_ptr(t) and "const " + e.type == t:
                e.type = t
                return e
            if t == "bool" and is_ptr(e.type):
                return Node("cast", e.span, t, value=e, explicit=False)
            if is_ptr(e.type) or is_ptr(t) or "void" in (e.type, t):
                self.fail(f"I can't turn {e.type} into {t}", e.span[0])
            return Node("cast", e.span, t, value=e, explicit=False)

        def unary(self):
            start, op = self.start(), self.now
            if op == "(" and self.at_type(1):
                self.take()
                t, _ = self.read_type()
                self.take(")")
                e = self.convert(self.unary(), t)
                return Node("same", self.span(start), t, value=e)
            if op in ("-", "+", "~", "!"):
                self.take()
                e = self.decay(self.unary())
                if op == "!":
                    return Node("not", self.span(start), "bool", value=self.convert(e, "bool"))
                if is_ptr(e.type) or e.type == "void":
                    self.fail(f"{op} doesn't work with {e.type}", start)
                t = self.promoted(e.type)
                self.check_op("&" if op == "~" else op, t)
                e = self.convert(e, t)
                return Node("same" if op == "+" else "flip", self.span(start), t, op=op, value=e)
            if op in ("++", "--"):
                self.take()
                e = self.unary()
                self.changeable(e)
                return self.count(e, op, True, start)
            if op == "*":
                self.take()
                e = self.decay(self.unary())
                if not is_ptr(e.type):
                    self.fail("* needs a pointer", start)
                return Node("deref", self.span(start), e.type[:-1].replace("const ", ""), value=e, base_type=e.type)
            if op == "&":
                self.take()
                e = self.unary()
                if e.kind not in ("name", "index", "deref") or is_array(e.type):
                    self.fail("& needs a variable or a place in memory", start)
                const = e.var.const if e.kind == "name" else e.base_type.startswith("const ")
                return Node("address", self.span(start), ("const " if const else "") + e.type + "*", value=e)
            return self.postfix()

        def count(self, e, op, first, start):
            if e.type == "bool":
                self.fail(f"{op} doesn't work with bool")
            return Node("count", self.span(start), e.type, op=op, first=first, value=e)

        def postfix(self):
            start = self.start()
            e = self.primary()
            while self.now in ("[", "++", "--"):
                if self.now == "[":
                    self.take()
                    i = self.expression()
                    self.take("]")
                    if not (is_ptr(e.type) or is_array(e.type)) or i.type not in ("bool", "char", "int", "unsigned", "long"):
                        self.fail("[ ] needs an array or a pointer, and a whole number", start)
                    inner = e.type[:-1] if is_ptr(e.type) else e.type.split("[")[0]
                    e = Node("index", self.span(start), inner.replace("const ", ""), base=e, at=i, base_type=e.type)
                else:
                    self.changeable(e)
                    e = self.count(e, self.take(), False, start)
            return e

        def primary(self):
            start, word = self.start(), self.now
            if word == "(":
                self.take()
                e = self.expression()
                self.take(")")
                e.span = self.span(start)
                return e
            if word in ("true", "false"):
                self.take()
                return Node("number", self.span(start), "bool", value=int(word == "true"))
            if word[:1] == "'":
                self.take()
                return Node("number", self.span(start), "char", value=ord(word[1]))
            if word[:1].isdigit():
                self.take()
                if "." in word:
                    return Node("number", self.span(start), "double", value=float(word))
                digits = word.rstrip("uUlL")
                n, tail = int(digits), word[len(digits) :].lower()
                t = {"": "int" if n < 2**31 else "long", "u": "unsigned", "l": "long"}.get(tail)
                if t is None or n >= 2 ** (32 if t == "unsigned" else 63) or (len(digits) > 1 and digits[0] == "0"):
                    self.fail(f"I don't know the number {word}", start)
                return Node("number", self.span(start), t, value=n)
            name = self.name()
            if self.now == "(":
                fn = self.functions.get(name)
                if fn is None:
                    self.fail(f"there is no function {name} above this line", start)
                self.take()
                args = []
                while self.now != ")":
                    if args:
                        self.take(",")
                    args.append(self.assignment())
                self.take(")")
                if len(args) != len(fn.params):
                    self.fail(f"{name} takes {len(fn.params)} value(s), not {len(args)}", start)
                args = [self.convert(a, p.type) for a, p in zip(args, fn.params)]
                return Node("call", self.span(start), fn.type, fn=fn, args=args)
            for scope in reversed(self.scopes):
                if name in scope:
                    return Node("name", self.span(start), scope[name].type, var=scope[name])
            self.fail(f"there is no variable {name} here", start)


    Node.at = lambda self, parser, start: (setattr(self, "span", parser.span(start)), self)[1]


    # ---------------------------------------------------------------- the pieces of IR
    class Const:
        def __init__(self, type, value):
            self.type, self.value = type, value

        def text(self):
            if self.type == "i1":
                return "true" if self.value else "false"
            if self.type == "double":
                short = f"{self.value:.6e}"
                return short if float(short) == self.value else "f0x%016X" % struct.unpack(">Q", struct.pack(">d", self.value))
            return str(self.value)


    class Param:
        def __init__(self, type, name):
            self.type, self.name = type, name


    class Instr:
        """One instruction. args are values or blocks; node and why tell where it came from."""

        def __init__(self, op, type, args, name=None, **more):
            self.op, self.type, self.args, self.name = op, type, args, name
            self.flags, self.align, self.of, self.fn, self.test = "", None, None, None, None
            self.__dict__.update(more)

        @property
        def ends(self):
            return self.op in ("br", "ret")


    class Block:
        def __init__(self, name):
            self.name, self.code, self.placed = name, [], False


    class Function:
        def __init__(self, node):
            self.node, self.blocks, self.params = node, [], []
            self.taken, self.last = set(), 0

        def unique(self, base):
            name = base
            while name in self.taken:
                self.last += 1
                name = f"{base}{self.last}"
            self.taken.add(name)
            return name

        def all(self):
            return [i for b in self.blocks for i in b.code]

        def users(self, v):
            return [i for i in self.all() if any(a is v for a in i.args)]

        def before(self, block):
            """The blocks that can jump to this one, newest jump first."""
            jumps = [(i.born, b) for b in self.blocks for i in b.code if i.op == "br" and block in i.args]
            return [b for _, b in sorted(jumps, key=lambda j: -j[0])]


    def mangle(fn):
        """_Z, the length of the name, the name, one letter per parameter. S_ repeats something seen before."""
        seen = []

        def known(t):
            if t in seen:
                n = seen.index(t)
                return "S_" if n == 0 else f"S{'0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'[n - 1]}_"

        def code(t):
            if not is_ptr(t) and not t.startswith("const "):
                return TYPES[t][2]
            if known(t):
                return known(t)
            if is_ptr(t):
                out = "P" + code(t[:-1])
            else:
                out = "K" + code(t[6:])
            seen.append(t)
            return out

        return f"_Z{len(fn.name)}{fn.name}" + ("".join(code(p.type) for p in fn.params) or "v")


    # ---------------------------------------------------------------- from tree to IR
    CMP = {"==": "eq", "!=": "ne", "<": "lt", ">": "gt", "<=": "le", ">=": "ge"}
    NAMES = {"+": "add", "-": "sub", "*": "mul", "/": "div", "%": "rem", "&": "and", "|": "or", "^": "xor", "<<": "shl", ">>": "shr"}


    def wrap(n, t):
        """Keep only the bits that fit, as the processor does."""
        if t == "i1":
            return n & 1
        bits = int(t[1:])
        n &= 2**bits - 1
        return n - 2**bits if n >= 2 ** (bits - 1) else n


    def constant(e):
        """The value of an expression made of numbers only, or None."""
        if e.kind == "number":
            return e.value
        if e.kind == "same":
            return constant(e.value)
        if e.kind == "cast" and constant(e.value) is not None:
            v = constant(e.value)
            if e.type == "bool":
                return int(v != 0)
            if e.type == "double":
                return float(v % 2**32 if e.value.type == "unsigned" else v)
            return wrap(int(v), ir_type(e.type)) if e.type != "unsigned" else int(v) % 2**32
        if e.kind == "not" and constant(e.value) is not None:
            return int(not constant(e.value))
        if e.kind == "flip" and constant(e.value) is not None:
            v = constant(e.value)
            v = -v if e.op == "-" else ~v
            return v if e.type == "double" else v % 2**32 if e.type == "unsigned" else wrap(v, ir_type(e.type))
        if e.kind in ("math", "compare"):
            a, b = constant(e.a), constant(e.b)
            if a is None or b is None or (e.op in "/%" and b == 0):
                return None
            if e.op in CMP:
                return int({"==": a == b, "!=": a != b, "<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[e.op])
            if e.op in ("<<", ">>") and not (0 <= b < 8 * size(e.type) and (a >= 0 or e.op == ">>")):
                return None
            if e.type == "double":
                return {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else None}[e.op]
            if e.op in "/%":
                q = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
                v = q if e.op == "/" else a - q * b
            else:
                v = {"+": a + b, "-": a - b, "*": a * b, "&": a & b, "|": a | b, "^": a ^ b}.get(e.op)
                if v is None:
                    v = a << b if e.op == "<<" else a >> b
            if e.type == "unsigned":
                return v % 2**32
            return v if v == wrap(v, ir_type(e.type)) else None
        if e.kind == "logic":
            a, b = constant(e.a), constant(e.b)
            if a is not None and bool(a) == (e.op == "||"):
                return int(bool(a))
            return None if a is None or b is None else int(bool(b))
        if e.kind == "choose" and constant(e.test) is not None:
            return constant(e.a if constant(e.test) else e.b)
        return None


    class Generator:
        """Walks the tree once. Each kind of node has one method that writes its instructions."""

        def __init__(self, node, functions):
            self.fn, self.functions, self.loops, self.events = Function(node), functions, [], []
            self.node, self.why, self.born, self.where = node, "", 0, {}
            self.now = self.place(Block("entry"))
            self.home = []  # the memory boxes, always at the top
            self.finish = Block("return")
            self.slot = None
            if node.type != "void":
                self.slot = self.emit("alloca", "ptr", [], "retval", "a box for the answer, because there are several returns", home=True, of=ir_type(node.type), align=align(node.type))
            for p in node.params:
                self.fn.taken.add(p.name)
                self.fn.params.append(Param(ir_type(p.type), p.name))
            for p, value in zip(node.params, self.fn.params):
                self.node = p
                self.where[p] = self.box(p.name + ".addr", p.type, f"a memory box for the parameter {p.name}")
            for p, value in zip(node.params, self.fn.params):
                self.node = p
                self.store(value, self.where[p], p.type, align(p.type), f"put what the caller passed into the box of {p.name}")
            self.statement(node.body)
            self.leave()

        # building blocks
        def place(self, block):
            """Put a block into the function: after the one being written, or at the end."""
            now = getattr(self, "now", None)
            blocks = self.fn.blocks
            blocks.insert(blocks.index(now) + 1 if now else len(blocks), block)
            block.name, block.placed, block.node = self.fn.unique(block.name), True, self.node
            self.events.append(("block", block))
            return block

        def emit(self, op, type, args, name=None, why="", home=False, **more):
            i = Instr(op, type, args, name and self.fn.unique(name), node=self.node, why=why, born=self.born, **more)
            self.born += 1
            if home:
                self.home.append(i)
                self.fn.blocks[0].code.insert(len(self.home) - 1, i)
            else:
                self.now.code.append(i)
            self.events.append(("instr", i, home))
            return i

        def erase(self, i):
            for b in self.fn.blocks:
                if i in b.code:
                    b.code.remove(i)
            if i in self.home:
                self.home.remove(i)
            if i.name:
                self.fn.taken.discard(i.name)
            self.events = [e for e in self.events if e[1] is not i]

        def box(self, name, t, why):
            return self.emit("alloca", "ptr", [], name, why, home=True, of=memory_type(t), align=align(t))

        def jump(self, block, why=""):
            if self.now:
                self.emit("br", "void", [block], why=why)
            self.now = None

        def branch(self, test, yes, no, why):
            if yes is no:
                self.emit("br", "void", [yes], why=why)
            else:
                self.emit("br", "void", [test, yes, no], why=why)
            self.now = None

        def begin(self, block, why="go on to the next block", drop=False):
            """Start writing into a new block. With drop, leave it out if nothing jumps there."""
            came = self.now
            self.jump(block, why)
            if drop and not self.fn.before(block):
                return
            self.now = came
            self.place(block)
            self.now = block

        def load(self, place, t, al, why):
            v = self.emit("load", memory_type(t), [place], None, why, align=al)
            if t == "bool":
                return self.emit("icmp", "i1", [v, Const("i8", 0)], "loadedv", "memory works in whole bytes, so a bool is unpacked to one bit", test="ne")
            return v

        def store(self, v, place, t, al, why):
            if t == "bool":
                v = Const("i8", v.value) if isinstance(v, Const) else self.emit("zext", "i8", [v], "storedv", "one bit becomes a whole byte, because memory works in bytes")
            self.emit("store", "void", [v, place], None, why, align=al)

        # statements
        def statement(self, s):
            if s is None or (self.now is None and s.kind not in ("block", "declarations", "declare")):
                return  # code after a return can never run, so nothing is written. Only boxes are still made
            before, self.node = self.node, s
            getattr(self, "do_" + s.kind.replace(" ", "_"))(s)
            self.node = before

        def do_block(self, s):
            for x in s.inside:
                self.statement(x)

        do_declarations = do_block

        def do_declare(self, s):
            v = s.var
            self.where[v] = self.box(v.name, v.type, f"a memory box for {v.name}, big enough for {'its ' + v.type if not is_array(v.type) else 'the whole array'}")
            if s.value and self.now:
                value = self.value(s.value)
                self.node = s
                self.store(value, self.where[v], v.type, align(v.type), f"put the first value into the box of {v.name}")

        def do_do_it(self, s):
            self.value(s.value, unused=True)

        def do_if(self, s):
            known = constant(s.test)
            if known is not None:
                return self.statement(s.then if known else s.other)
            then, end = Block("if.then"), Block("if.end")
            other = Block("if.else") if s.other else end
            self.decide(s.test, then, other)
            self.node = s
            self.begin(then)
            self.statement(s.then)
            self.jump(end, "the then-part is done: skip to the end of the if")
            if s.other:
                self.begin(other)
                self.statement(s.other)
                self.jump(end, "the else-part is done")
            self.begin(end, drop=True)

        def do_while(self, s):
            head, body, end = Block("while.cond"), Block("while.body"), Block("while.end")
            self.begin(head, "enter the loop: ask the question first")
            forever = constant(s.test) == 1
            test = self.value(s.test)
            self.node = s
            if not forever:
                self.branch(test, body, end, "one more round, or leave the loop")
            self.begin(body, "no question to ask: straight into the body")
            self.loops.append((end, head))
            self.statement(s.body)
            self.loops.pop()
            self.jump(head, "back to the question: this jump makes it a loop")
            self.begin(end, drop=True)
            if forever:
                self.skip(head, body)

        def skip(self, head, body):
            """Remove a block that only jumps on."""
            if len(head.code) == 1 and head.code[0].op == "br":
                self.redirect(head, body)
                self.fn.taken.discard(head.name)
                self.fn.blocks.remove(head)
                self.events = [e for e in self.events if e[1] is not head and e[1] is not head.code[0]]

        def redirect(self, old, new):
            jumps = [i for i in self.fn.all() if old in i.args and i not in old.code]
            for i in sorted(jumps, key=lambda i: -i.born):
                i.args, i.born = [new if a is old else a for a in i.args], self.born
                self.born += 1

        def do_do(self, s):
            body, test, end = Block("do.body"), Block("do.cond"), Block("do.end")
            self.begin(body, "enter the loop: the body comes first")
            self.loops.append((end, test))
            self.statement(s.body)
            self.loops.pop()
            self.begin(test, "the body is done: now ask the question")
            t = self.value(s.test)
            self.node = s
            if constant(s.test) == 0:
                self.begin(end)
                return self.skip(test, end)
            self.branch(t, body, end, "back for another round, or leave the loop")
            self.begin(end)

        def do_for(self, s):
            self.statement(s.first)
            head, end = Block("for.cond"), Block("for.end")
            self.begin(head, "enter the loop")
            again = Block("for.inc") if s.after else head
            if s.test:
                body = Block("for.body")
                test = self.value(s.test)
                self.node = s
                self.branch(test, body, end, "one more round, or leave the loop")
                self.begin(body)
            self.loops.append((end, again))
            self.statement(s.body)
            self.loops.pop()
            if s.after:
                self.begin(again, "the body is done: on to the counting")
                self.value(s.after, unused=True)
                self.node = s
            self.jump(head, "back to the question: this jump makes it a loop")
            self.begin(end, drop=True)

        def do_break(self, s):
            if not self.loops:
                raise CodeError("break only works inside a loop.")
            self.jump(self.loops[-1][0], "break: jump out of the loop")

        def do_continue(self, s):
            if not self.loops:
                raise CodeError("continue only works inside a loop.")
            self.jump(self.loops[-1][1], "continue: jump to the next round")

        def do_return(self, s):
            if s.value:
                v = self.value(s.value)
                self.node = s
                self.emit("store", "void", [v, self.slot], why="put the answer into its box", align=align(self.fn.node.type))
            self.jump(self.finish, "all returns meet in one last block")

        def leave(self):
            """The end of the function: one ret for all returns."""
            self.node, t, came = self.fn.node, self.fn.node.type, self.fn.before(self.finish)
            if self.now and t != "void":
                raise CodeError(f"{self.fn.node.name} can reach its end without a return.")
            if self.now and came and not self.now.code:  # an empty last block can serve as the end for all returns
                self.redirect(self.finish, self.now)
            elif self.now:
                if came:
                    self.begin(self.finish, "the end of the function")
            elif len(came) == 1 and len(came[0].code[-1].args) == 1:  # a single return needs no block of its own
                self.now = came[0]
                self.node = self.now.code[-1].node
                self.erase(self.now.code[-1])
            else:
                self.begin(self.finish, drop=True)
            if self.now is None:  # an endless loop: nothing ever returns
                if self.slot and not self.fn.users(self.slot):
                    self.erase(self.slot)
                return
            if t == "void":
                self.emit("ret", "void", [], why="go back to the caller")
                return
            store = self.last_store()
            if store:
                v = store.args[0]
                self.erase(store)
                if not self.fn.users(self.slot):
                    self.erase(self.slot)
            else:
                v = self.emit("load", ir_type(t), [self.slot], why="fetch the answer from its box", align=align(t))
            self.emit("ret", "void", [v], why="go back to the caller with the answer")

        def last_store(self):
            """With one return, its value can go straight to ret."""
            uses = self.fn.users(self.slot)
            if len(uses) != 1:
                last = self.now.code[-1] if self.now.code else None
                return last if last in uses else None
            block, seen = self.now, set()
            while uses[0] not in block.code:
                came = self.fn.before(block)
                if block in seen or len(came) != 1:
                    return None
                seen.add(block)
                block = came[0]
            return uses[0]

        # yes or no questions
        def decide(self, e, yes, no):
            """Jump to yes or no. && and || become jumps of their own."""
            self.node = e
            if e.kind == "logic":
                a, b = constant(e.a), constant(e.b)
                both = e.op == "&&"
                if a is not None and bool(a) == both:
                    return self.decide(e.b, yes, no)
                if b is not None and bool(b) == both:
                    return self.decide(e.a, yes, no)
                more = Block("land.lhs.true" if both else "lor.lhs.false")
                self.decide(e.a, more if both else yes, no if both else more)
                self.node = e
                self.begin(more)
                return self.decide(e.b, yes, no)
            if e.kind == "not":
                return self.decide(e.value, no, yes)
            if e.kind == "choose" and not {e.a.kind, e.b.kind} <= {"name", "index", "deref"}:
                a, b = Block("cond.true"), Block("cond.false")
                self.decide(e.test, a, b)
                self.begin(a)
                self.decide(e.a, yes, no)
                self.begin(b)
                return self.decide(e.b, yes, no)
            test = self.value(e)
            self.node = e
            self.branch(test, yes, no, "yes: the first label. No: the second")

        # expressions
        def value(self, e, unused=False):
            before, self.node = self.node, e
            out = getattr(self, "get_" + e.kind)(e)
            self.node = before
            return out

        def spot(self, e):
            """The address of something that can be changed, and its alignment."""
            before, self.node = self.node, e
            if e.kind == "name":
                out = self.where[e.var], align(e.var.type)
            elif e.kind == "deref":
                whole = e.value.kind == "decay" and e.value.value.kind == "name"
                out = self.value(e.value), align(e.value.value.type) if whole else size(e.type)
            else:
                out = self.element(e)
            self.node = before
            return out

        def element(self, e):
            whole = is_array(e.base_type)
            base, al = self.spot(e.base) if whole else (self.value(e.base), size(e.type))
            i = self.value(e.at)
            self.node = e
            i = self.widen(i, e.at.type, "idxprom", "addresses have 64 bits, so the index gets 64 bits, too")
            if whole:
                al = min(al, (k & -k) or al) if isinstance(i, Const) and (k := i.value * size(e.type)) is not None else size(e.type)
            first = [Const("i64", 0)] if whole else []
            of = ir_type(e.base_type) if whole else memory_type(e.type)
            why = f"work out the address: start + index × {size(e.type)} byte{'s' if size(e.type) > 1 else ''}. Nothing is read yet"
            return self.emit("getelementptr", "ptr", [base, *first, i], "arrayidx", why, flags=" inbounds" + (" nuw" if e.at.type == "unsigned" else ""), of=of), al

        def widen(self, i, t, name, why):
            if size(t) == 8:
                return i
            if isinstance(i, Const):
                return Const("i64", i.value % 2**32 if t == "unsigned" else i.value)
            return self.emit("sext" if signed(t) else "zext", "i64", [i], name, why)

        def get_number(self, e):
            t = ir_type(e.type)
            return Const(t, e.value if t in ("double", "i1") else wrap(e.value, t))

        def get_name(self, e):
            place, al = self.spot(e)
            return self.load(place, e.type, al, f"fetch {e.var.name} from its box")

        def get_index(self, e):
            place, al = self.spot(e)
            self.node = e
            return self.load(place, e.type, al, "read the number at that address")

        def get_deref(self, e):
            place, al = self.spot(e)
            self.node = e
            return self.load(place, e.type, al, "follow the pointer and read what is there")

        def get_address(self, e):
            return self.spot(e.value)[0]

        def get_decay(self, e):
            place, _ = self.spot(e.value)
            self.node = e
            return self.emit("getelementptr", "ptr", [place, Const("i64", 0), Const("i64", 0)], "arraydecay", "an array used as a pointer: the address of its first element", flags=" inbounds", of=ir_type(e.value.type))

        def get_same(self, e):
            return self.value(e.value)

        def get_cast(self, e):
            v = self.value(e.value)
            self.node = e
            return self.cast(v, e.value.type, e.type)

        def cast(self, v, a, b):
            """The conversions C++ does silently are instructions in IR."""
            if a == b or (ir_type(a) == ir_type(b) and "bool" not in (a, b)):
                return v
            ta, tb = ir_type(a), ir_type(b)
            if isinstance(v, Const):
                if b == "bool":
                    return Const("i1", int(v.value != 0))
                if b == "double":
                    return Const(tb, float(v.value % 2**32 if a == "unsigned" else v.value))
                if a == "double":
                    n, bits = int(v.value), 8 * size(b)
                    if not (-(2 ** (bits - 1)) <= n < 2 ** (bits - 1) if signed(b) else 0 <= n < 2**bits):
                        raise CodeError(f"{v.value:g} doesn't fit into {b}. C++ gives that no meaning.")
                    return Const(tb, wrap(n, tb))
                return Const(tb, wrap(v.value % 2**32 if a == "unsigned" else v.value, tb))
            if b == "bool":
                if isinstance(v, Instr) and v.op == "zext" and v.args[0].type == "i1":
                    if not self.fn.users(v):
                        self.erase(v)
                    return v.args[0]
                if a == "double":
                    return self.emit("fcmp", "i1", [v, Const("double", 0.0)], "tobool", "anything but 0 counts as true", test="une")
                zero = Const("ptr", "null") if is_ptr(a) else Const(ta, 0)
                return self.emit("icmp", "i1", [v, zero], "tobool", "anything but 0 counts as true", test="ne")
            if b == "double":
                op, why = ("sitofp", "a signed whole number becomes a double") if signed(a) else ("uitofp", "a whole number without sign becomes a double")
            elif a == "double":
                op, why = ("fptosi", "cut off the fraction; the target has a sign") if signed(b) else ("fptoui", "cut off the fraction; the target has no sign")
            elif size(b) < size(a):
                op, why = "trunc", f"keep only the lowest {8 * size(b)} bits"
            elif signed(a):
                op, why = "sext", f"stretch to {8 * size(b)} bits. {a} has a sign, so the sign bit is copied"
            else:
                op, why = "zext", f"stretch to {8 * size(b)} bits. {a} has no sign, so zeros are added"
            return self.emit(op, tb, [v], "conv", why)

        def get_not(self, e):
            v = self.value(e.value)
            self.node = e
            if isinstance(v, Const):
                return Const("i1", 1 - v.value)
            return self.emit("xor", "i1", [v, Const("i1", 1)], "lnot", "flip the bit: true becomes false")

        def get_flip(self, e):
            v = self.value(e.value)
            self.node = e
            t = ir_type(e.type)
            if isinstance(v, Const):
                n = -v.value if e.op == "-" else ~v.value
                return Const(t, n if t == "double" else wrap(n, t))
            if e.op == "~":
                return self.emit("xor", t, [v, Const(t, -1)], "not", "flip every bit: −1 has all bits set")
            if t == "double":
                return self.emit("fneg", t, [v], "fneg", "switch the sign")
            return self.emit("sub", t, [Const(t, 0), v], "sub", "IR has no minus sign for whole numbers: 0 − x does it", flags=self.promise(e.type))

        def promise(self, t):
            return " nsw" if signed(t) else ""

        def get_math(self, e):
            a, b = self.value(e.a), self.value(e.b)
            self.node = e
            return self.calculate(e.op, a, b, e.type, e.b.type)

        def calculate(self, op, a, b, t, tb):
            ir = ir_type(t)
            if op in ("<<", ">>") and size(tb) != size(t):
                if isinstance(b, Const):
                    b = Const(ir, wrap(b.value % 2**32 if size(tb) == 4 else b.value, ir))
                else:
                    b = self.emit("zext" if size(tb) < size(t) else "trunc", ir, [b], "sh.prom", "both sides of a shift need the same width")
            if isinstance(a, Const) and isinstance(b, Const):
                va, vb = (Node("number", None, t, value=c.value % 2**32 if t == "unsigned" else c.value) for c in (a, b))
                v = constant(Node("math", None, t, op=op, a=va, b=vb))
                if v is None and t != "double" and op in ("+", "-", "*", "<<"):
                    v = {"+": a.value + b.value, "-": a.value - b.value, "*": a.value * b.value, "<<": a.value << (b.value % 64)}[op]
                if v is not None:
                    return Const(ir, v if t == "double" else wrap(v, ir))
            name = NAMES[op]
            if t == "double":
                fused = self.fuse(op, a, b)
                return fused or self.emit("f" + name, ir, [a, b], name, "f stands for floating point: numbers with a fraction")
            why, flags, code = "", "", name
            if op in "+-*":
                flags = self.promise(t)
                why = f"{t} has a sign. nsw = no signed wrap: C++ promises that this never overflows" if flags else "unsigned numbers may wrap around in C++, so there is no promise"
            elif op in "/%":
                if isinstance(b, Const) and b.value == 0:
                    raise CodeError("This divides by 0. C++ gives that no meaning.")
                code = ("s" if signed(t) else "u") + name
                why = "s: divide as numbers with a sign" if signed(t) else "u: divide as numbers without a sign"
            elif op == ">>":
                code = "ashr" if signed(t) else "lshr"
                why = "a for arithmetic: copy the sign bit into the gap" if signed(t) else "l for logical: fill the gap with zeros"
            elif op == "<<":
                why = "move the bits to the left"
            else:
                why = "work on each bit alone"
            return self.emit(code, ir, [a, b], name, why, flags=flags)

        def fuse(self, op, a, b):
            """x * y + z in one expression may be done in one step, with one rounding."""
            if op not in "+-":
                return None
            for k, (mul, other) in enumerate(((a, b), (b, a))):
                minus = isinstance(mul, Instr) and mul.op == "fneg" and not self.fn.users(mul) and mul
                if minus:
                    mul = minus.args[0]
                if isinstance(mul, Instr) and mul.op == "fmul" and self.fn.users(mul) == ([minus] if minus else []):
                    x, y = mul.args
                    if op == "-" and k == 0:
                        other = self.negative(other)
                    if (op == "-" and k == 1) != bool(minus):
                        x = self.negative(x)
                    if minus:
                        self.erase(minus)
                    self.erase(mul)
                    return self.emit("call", "double", [x, y, other], None, "x × y + z in one expression: Clang allows the processor to do it in one step", fn="llvm.fmuladd.f64")
            return None

        def negative(self, v):
            return Const("double", -v.value) if isinstance(v, Const) else self.emit("fneg", "double", [v], "neg", "switch the sign")

        def get_compare(self, e):
            a, b = self.value(e.a), self.value(e.b)
            self.node, t = e, e.a.type
            if isinstance(a, Const) and isinstance(b, Const):
                va, vb = (Node("number", None, t, value=c.value % 2**32 if t == "unsigned" else c.value) for c in (a, b))
                return Const("i1", constant(Node("compare", None, "bool", op=e.op, a=va, b=vb)))
            if t == "double":
                test = "une" if e.op == "!=" else "o" + CMP[e.op]
                return self.emit("fcmp", "i1", [a, b], "cmp", "compare floating-point numbers" + ("; o = ordered, false if a side is not a number" if test[0] == "o" else ""), test=test)
            letter = "" if e.op in ("==", "!=") else "s" if signed(t) else "u"
            why = {"": "compare: are they the same?", "s": "compare as numbers with a sign", "u": "compare as numbers without a sign"}[letter]
            return self.emit("icmp", "i1", [a, b], "cmp", why, test=letter + CMP[e.op])

        def get_move(self, e):
            p, i = self.value(e.a), self.value(e.b)
            self.node = e
            return self.moved(p, i, e.b.type, e.op, e.type)

        def moved(self, p, i, ti, op, t):
            i = self.widen(i, ti, "idx.ext", "addresses have 64 bits, so the distance gets 64 bits, too")
            if op == "-":
                i = Const("i64", -i.value) if isinstance(i, Const) else self.emit("sub", "i64", [Const("i64", 0), i], "idx.neg", "go backwards")
            inner, up = t[:-1].replace("const ", ""), ti == "unsigned" and op == "+"
            return self.emit("getelementptr", "ptr", [p, i], "add.ptr", f"move the pointer in steps of {size(inner)} byte{'s' if size(inner) > 1 else ''}", flags=" inbounds" + (" nuw" if up else ""), of=memory_type(inner))

        def get_distance(self, e):
            a, b = self.value(e.a), self.value(e.b)
            self.node = e
            a = self.emit("ptrtoint", "i64", [a], "sub.ptr.lhs.cast", "treat the address as a number")
            b = self.emit("ptrtoint", "i64", [b], "sub.ptr.rhs.cast", "treat the address as a number")
            d = self.emit("sub", "i64", [a, b], "sub.ptr.sub", "the distance in bytes")
            n = size(e.a.type[:-1].replace("const ", ""))
            return d if n == 1 else self.emit("sdiv", "i64", [d, Const("i64", n)], "sub.ptr.div", "bytes to elements; exact: nothing is left over", flags=" exact")

        def get_logic(self, e):
            a, both = constant(e.a), e.op == "&&"
            if a is not None:
                return self.value(e.b) if bool(a) == both else Const("i1", int(not both))
            end, more = Block("land.end" if both else "lor.end"), Block("land.rhs" if both else "lor.rhs")
            self.decide(e.a, more if both else end, end if both else more)
            self.node = e
            early = self.fn.before(end)
            self.begin(more)
            b = self.value(e.b)
            self.node = e
            late = self.now
            self.begin(end)
            pairs = [x for p in early for x in (Const("i1", int(not both)), p)] + [b, late]
            why = f"the left side alone may decide: then the answer is {'false' if both else 'true'}. Otherwise it is the right side"
            return self.emit("phi", "i1", pairs, None, why)

        def get_choose(self, e):
            known = constant(e.test)
            if known is not None:
                return self.value(e.a if known else e.b)
            if constant(e.a) is not None and constant(e.b) is not None:
                test = self.value(e.test)
                self.node = e
                self.emit("zext", "i64", [test], why="made for counting how often each side is taken. Nobody uses it here")
                a, b = self.value(e.a), self.value(e.b)
                return self.emit("select", a.type, [test, a, b], "cond", "both sides are plain numbers, so no jump is needed: pick one")
            yes, no, end = Block("cond.true"), Block("cond.false"), Block("cond.end")
            self.decide(e.test, yes, no)
            self.node, ways = e, []
            for block, x in ((yes, e.a), (no, e.b)):
                self.begin(block)
                v = self.value(x)
                self.node = e
                ways += [v, self.now]
                self.jump(end, "this side has its value")
            self.begin(end)
            return self.emit("phi", ways[0].type, ways, "cond", "pick the value of the side we came from")

        def get_assign(self, e):
            v = self.value(e.right)
            place, al = self.spot(e.left)
            self.node = e
            self.store(v, place, e.type, al, self.into(e.left))
            return v

        def into(self, e):
            return f"put the new value into the box of {e.var.name}" if e.kind == "name" else "write to that address"

        def get_update(self, e):
            b = self.value(e.right)
            place, al = self.spot(e.left)
            self.node, t = e, e.type
            old = self.load(place, t, al, "fetch the old value first: += needs it")
            if is_ptr(t):
                new = self.moved(old, b, e.right.type, e.op, t)
            else:
                new = self.calculate(e.op, self.cast(old, t, e.work), b, e.work, e.right.type)
                new = self.cast(new, e.work, t)
            self.store(new, place, t, al, self.into(e.left))
            return new

        def get_count(self, e):
            place, al = self.spot(e.value)
            self.node, t, up = e, e.type, e.op == "++"
            old = self.load(place, t, al, f"fetch the old value first: {e.op} needs it")
            name = "inc" if up else "dec"
            if is_ptr(t):
                inner = t[:-1].replace("const ", "")
                new = self.emit("getelementptr", "ptr", [old, Const("i32", 1 if up else -1)], "incdec.ptr", "move the pointer by one element", flags=" inbounds nuw" if up else " inbounds", of=memory_type(inner))
            elif t == "double":
                new = self.emit("fadd", "double", [old, Const("double", 1.0 if up else -1.0)], name, "count by one")
            else:
                flags = self.promise(t) if t != "char" else ""
                new = self.emit("add", ir_type(t), [old, Const(ir_type(t), 1 if up else -1)], name, "count up by one" if up else "count down: there is no special instruction, −1 is added", flags=flags)
            self.store(new, place, t, al, self.into(e.value))
            return new if e.first else old

        def get_call(self, e):
            args = [self.value(a) for a in e.args]
            self.node = e
            void = e.type == "void"
            return self.emit("call", ir_type(e.type), args, None if void else "call", f"call {e.fn.name}. Its name in IR also spells out the parameter types", fn=e.fn)


    # ---------------------------------------------------------------- writing it down
    def attributes(t):
        return "noundef" + {"bool": " zeroext", "char": " signext"}.get(t, "")


    class Writer:
        """Turns a Function into text. Values without a name get numbers: %0, %1, ..."""

        def __init__(self, fn):
            self.fn, self.numbers = fn, {}
            for i in fn.all():
                if i.name is None and i.type != "void":
                    self.numbers[i] = len(self.numbers)

        def short(self, v):
            if isinstance(v, Const):
                return v.text()
            if isinstance(v, Block):
                return "%" + v.name
            return f"%{self.numbers[v]}" if v in self.numbers else f"%{v.name}"

        def full(self, v):
            return f"label {self.short(v)}" if isinstance(v, Block) else f"{v.type} {self.short(v)}"

        def head(self):
            n = self.fn.node
            result = "void" if n.type == "void" else f"{attributes(n.type)} {ir_type(n.type)}"
            params = ", ".join(f"{ir_type(p.type)} {attributes(p.type)} %{p.name}" for p in n.params)
            return f"define dso_local {result} @{mangle(n)}({params}) #0 {{"

        def label(self, b):
            if b is self.fn.blocks[0]:
                return b.name + ":"
            came = ", ".join("%" + p.name for p in self.fn.before(b))
            return f"{b.name + ':':<50}; preds = {came}" if came else f"{b.name + ':':<50}; No predecessors!"

        def line(self, i):
            a, s, f = i.args, self.short, self.full
            left = f"  {s(i)} = " if i.type != "void" else "  "
            if i.op == "alloca":
                return f"{left}alloca {i.of}, align {i.align}"
            if i.op == "load":
                return f"{left}load {i.type}, {f(a[0])}, align {i.align}"
            if i.op == "store":
                return f"{left}store {f(a[0])}, {f(a[1])}, align {i.align}"
            if i.op == "br":
                return f"{left}br " + ", ".join(f(x) for x in a)
            if i.op == "ret":
                return f"{left}ret " + (f(a[0]) if a else "void")
            if i.op in ("icmp", "fcmp"):
                return f"{left}{i.op} {i.test} {f(a[0])}, {s(a[1])}"
            if i.op == "phi":
                return f"{left}phi {i.type} " + ", ".join(f"[ {s(v)}, {s(b)} ]" for v, b in zip(a[::2], a[1::2]))
            if i.op == "select":
                return f"{left}select " + ", ".join(f(x) for x in a)
            if i.op == "getelementptr":
                return f"{left}getelementptr{i.flags} {i.of}, " + ", ".join(f(x) for x in a)
            if i.op == "call" and isinstance(i.fn, str):
                return f"{left}call double @{i.fn}(" + ", ".join(f(x) for x in a) + ")"
            if i.op == "call":
                result = "void" if i.fn.type == "void" else f"{attributes(i.fn.type)} {i.type}"
                args = ", ".join(f"{x.type} {attributes(p.type)} {s(x)}" for x, p in zip(a, i.fn.params))
                return f"{left}call {result} @{mangle(i.fn)}({args})"
            if i.op == "fneg":
                return f"{left}fneg {f(a[0])}"
            if len(a) == 1:
                return f"{left}{i.op} {f(a[0])} to {i.type}"
            return f"{left}{i.op}{i.flags} {f(a[0])}, {s(a[1])}"

        def lines(self):
            """All lines, each with the object it shows."""
            out = [(self.head(), self.fn)]
            for k, b in enumerate(self.fn.blocks):
                if k:
                    out.append(("", None))
                out.append((self.label(b), b))
                out += [(self.line(i), i) for i in b.code]
            return [*out, ("}", self.fn)]

        def text(self):
            return "\n".join(line for line, _ in self.lines())


    def compile_cpp(text):
        """C++ text to a list of Functions."""
        nodes = Parser(text).program()
        out = []
        for n in nodes:
            g = Generator(n, nodes)
            g.fn.events = g.events
            out.append(g.fn)
        return out


    def show(text):
        return "\n\n".join(Writer(f).text() for f in compile_cpp(text))


    # ---------------------------------------------------------------- boxes become names (LLVM calls this pass mem2reg)
    def promote(fn):
        """Remove every box that is only read and written. Where two values can arrive, a phi picks one."""
        reach, todo = [fn.blocks[0]], [fn.blocks[0]]
        while todo:
            for b in (a for a in todo.pop().code[-1].args if isinstance(a, Block)):
                if b not in reach:
                    reach.append(b)
                    todo.append(b)
        for b in fn.blocks:
            if b not in reach:
                for to in fn.blocks:
                    for i in to.code:
                        if i.op == "phi" and b in i.args:
                            k = i.args.index(b)
                            del i.args[k - 1 : k + 1]
        fn.blocks = [b for b in fn.blocks if b in reach]
        came = {b: fn.before(b) for b in fn.blocks}
        boxes = [i for i in fn.blocks[0].code if i.op == "alloca" and not i.of.startswith("[")]
        boxes = [x for x in boxes if all((u.op == "load" and u.type == x.of) or (u.op == "store" and u.args[0] is not x and u.args[0].type == x.of) for u in fn.users(x))]
        over = dominators(fn, came)
        phis, now = {}, {x: Const(x.of, "undef") for x in boxes}
        for x in boxes:
            # a box matters in a block if it may still be read there before it is written
            alive, todo = set(), []
            for b in fn.blocks:
                first = next((i for i in b.code if i.op in ("load", "store") and x in i.args), None)
                if first and first.op == "load":
                    todo.append(b)
            while todo:
                b = todo.pop()
                if b not in alive:
                    alive.add(b)
                    todo += [p for p in came[b] if not any(i.op == "store" and i.args[1] is x for i in p.code)]
            todo = [b for b in fn.blocks if any(i.op == "store" and i.args[1] is x for i in b.code)]
            done = set(todo)
            while todo:
                b = todo.pop()
                for m in fn.blocks:  # m is where the reach of b ends: two ways meet
                    if m in alive and (m, x) not in phis and any(b in over[p] for p in came[m]) and not (b in over[m] and b is not m):
                        phis[m, x] = Instr("phi", x.of, [], None, node=x.node, why=f"which value has {x.name.removesuffix('.addr')} now? It depends on the block we came from", born=0, box=x)
                        if m not in done:
                            done.add(m)
                            todo.append(m)
        for x in boxes:
            k = 0
            for b in fn.blocks:
                if (b, x) in phis:
                    phis[b, x].name = f"{x.name}.{k}"
                    k += 1
        new = {}

        def final(v):
            while v in new:
                v = new[v]
            return v

        def walk(b, now):
            now = dict(now)
            for x in boxes:
                if (b, x) in phis:
                    now[x] = phis[b, x]
            for i in list(b.code):
                if i.op == "load" and i.args[0] in now:
                    new[i] = now[i.args[0]]
                    b.code.remove(i)
                elif i.op == "store" and i.args[1] in now:
                    now[i.args[1]] = final(i.args[0])
                    b.code.remove(i)
                elif i in now:
                    b.code.remove(i)
            for to in dict.fromkeys(a for a in b.code[-1].args if isinstance(a, Block)):
                for x in boxes:
                    if (to, x) in phis:
                        phis[to, x].args += [final(now[x]), b]
            for c in fn.blocks:
                if c is not b and b in over[c] and all(d in over[b] or d is c for d in over[c]):
                    walk(c, now)

        walk(fn.blocks[0], now)
        for (b, x), p in reversed(phis.items()):
            b.code.insert(0, p)
        order, seen, todo = {}, set(), [(None, fn.blocks[0])]
        while todo:  # list the ways into a phi in the order a walk through the blocks finds them
            way = todo.pop()
            order[way] = len(order)
            if way[1] not in seen:
                seen.add(way[1])
                todo += [(way[1], to) for to in reversed(way[1].code[-1].args) if isinstance(to, Block)]
        for b in fn.blocks:
            for i in b.code:
                if i.op == "phi" and hasattr(i, "box"):
                    pairs = sorted(zip(i.args[::2], i.args[1::2]), key=lambda a: order[a[1], b])
                    i.args = [a for p in pairs for a in p]
                i.args = [final(a) if isinstance(a, Instr) else a for a in i.args]
        while True:  # a phi whose ways all bring the same value is no choice at all
            same = next(((b, i, v) for b in fn.blocks for i in b.code if i.op == "phi" and hasattr(i, "box") and (v := only(i)) is not None), None)
            if not same:
                return fn
            b, i, v = same
            b.code.remove(i)
            for u in fn.all():
                u.args = [v if a is i else a for a in u.args]


    def only(phi):
        kinds = {}
        for v in phi.args[::2]:
            if v is not phi:
                kinds[(v.type, v.text()) if isinstance(v, Const) else id(v)] = v
        return next(iter(kinds.values())) if len(kinds) == 1 else None


    def dominators(fn, came):
        """For each block, the blocks every path to it must pass."""
        first, everyone = fn.blocks[0], set(fn.blocks)
        over = {b: {b} if b is first else everyone for b in fn.blocks}
        changed = True
        while changed:
            changed = False
            for b in fn.blocks[1:]:
                now = {b} | set.intersection(*(over[p] for p in came[b]))
                if now != over[b]:
                    over[b], changed = now, True
        return over


    # ---------------------------------------------------------------- running IR
    class Trap(Exception):
        """Something C++ gives no meaning to, or a program that runs for too long."""


    class Machine:
        """Runs IR one instruction at a time and writes down what happened."""

        def __init__(self, functions, limit=20000):
            self.functions = {f.node.name: f for f in functions}
            self.memory, self.top, self.steps, self.limit, self.trace = {}, 0x1000, 0, limit, []

        def reserve(self, n, al):
            self.top += -self.top % al
            at = self.top
            self.top += n + 16
            for k in range(n):
                self.memory[at + k] = None
            return at

        def read(self, at, t):
            n = WIDTH[t]
            if any(at + k not in self.memory for k in range(n)):
                raise Trap("This reads memory that belongs to nobody: undefined behaviour.")
            raw = [self.memory[at + k] for k in range(n)]
            if None in raw:
                raise Trap("This reads memory that was never written: undefined behaviour.")
            raw = bytes(raw)
            return struct.unpack("<d", raw)[0] if t == "double" else int.from_bytes(raw, "little", signed=t != "ptr")

        def write(self, at, t, v):
            n = WIDTH[t]
            if any(at + k not in self.memory for k in range(n)):
                raise Trap("This writes to memory that belongs to nobody: undefined behaviour.")
            raw = struct.pack("<d", v) if t == "double" else (int(v) % 256**n).to_bytes(n, "little")
            for k, x in enumerate(raw):
                self.memory[at + k] = x

        def row(self, values, t="i32"):
            at = self.reserve(len(values) * WIDTH[t], 8)
            for k, v in enumerate(values):
                self.write(at + k * WIDTH[t], t, v)
            return at

        def call(self, name, args, depth=0):
            fn = self.functions[name]
            if depth > 60:
                raise Trap("Too many calls inside each other.")
            values = dict(zip(fn.params, args))
            get = lambda v: (0 if v.value == "null" else v.value) if isinstance(v, Const) else values[v]
            block, came = fn.blocks[0], None
            while True:
                fresh = {i: get(i.args[i.args.index(came) - 1]) for i in block.code if i.op == "phi"}
                to = None
                for i in block.code:
                    self.steps += 1
                    if self.steps > self.limit:
                        raise Trap(f"Stopped after {self.limit} steps: is this loop endless?")
                    note = None
                    if i.op == "phi":
                        out = fresh[i]
                    elif i.op == "alloca":
                        n = size_of(i.of)
                        out = self.reserve(n, i.align)
                    elif i.op == "load":
                        note = get(i.args[0])
                        out = self.read(note, i.type)
                    elif i.op == "store":
                        note = get(i.args[1])
                        out = get(i.args[0])
                        self.write(note, i.args[0].type, out)
                    elif i.op == "br":
                        to = i.args[0] if len(i.args) == 1 else i.args[1 if get(i.args[0]) else 2]
                        out = to.name
                    elif i.op == "ret":
                        out = get(i.args[0]) if i.args else None
                        self.trace.append((fn, block, i, out, None, depth))
                        return out
                    elif i.op == "call" and not isinstance(i.fn, str):
                        self.trace.append((fn, block, i, None, None, depth))
                        out = self.call(i.fn.name, [get(a) for a in i.args], depth + 1)
                        self.trace.append((fn, block, i, out, "back", depth))
                        values[i] = out
                        continue
                    else:
                        out = compute(i, [get(a) for a in i.args])
                    values[i] = out
                    self.trace.append((fn, block, i, out, note, depth))
                came, block = block, to


    WIDTH = {"i1": 1, "i8": 1, "i32": 4, "i64": 8, "double": 8, "ptr": 8}


    def size_of(t):
        if t[0] == "[":
            n, inner = t[1:-1].split(" x ")
            return int(n) * WIDTH[inner]
        return WIDTH[t]


    def compute(i, a):
        """The result of one instruction."""
        op, t = i.op, i.type
        if op in ("icmp", "fcmp"):
            test = i.test
            if op == "icmp" and test[0] == "u" or i.args[0].type == "ptr":
                a = [v % 256 ** WIDTH[i.args[0].type] for v in a]
            test = test[-2:]
            return int({"eq": a[0] == a[1], "ne": a[0] != a[1], "lt": a[0] < a[1], "gt": a[0] > a[1], "le": a[0] <= a[1], "ge": a[0] >= a[1]}[test])
        if op == "select":
            return a[1] if a[0] else a[2]
        if op == "getelementptr":
            first = size_of(i.of)
            if len(a) == 2:
                return a[0] + a[1] * first
            return a[0] + a[1] * first + a[2] * WIDTH[i.of[1:-1].split(" x ")[1]]
        if op == "call":
            return a[0] * a[1] + a[2]
        if op[0] == "f" and op in ("fadd", "fsub", "fmul", "fdiv", "fneg"):
            if op == "fdiv":
                if a[1] == 0:
                    return float("nan") if a[0] == 0 or a[0] != a[0] else math.copysign(float("inf"), a[0]) * math.copysign(1, a[1])
                return a[0] / a[1]
            return {"fadd": lambda: a[0] + a[1], "fsub": lambda: a[0] - a[1], "fmul": lambda: a[0] * a[1], "fneg": lambda: -a[0]}[op]()
        came = i.args[0].type
        if op in ("zext", "uitofp"):
            v = a[0] % 2 if came == "i1" else a[0] % 256 ** WIDTH[came]
            return float(v) if op == "uitofp" else v
        if op == "sitofp":
            return float(a[0])
        if op in ("fptosi", "fptoui"):
            bits = 8 * WIDTH[t]
            low, high = (-(2 ** (bits - 1)), 2 ** (bits - 1)) if op == "fptosi" else (0, 2**bits)
            if a[0] != a[0] or not low - 1 < a[0] < high:
                raise Trap(f"{a[0]:g} doesn't fit into {t}: undefined behaviour.")
            return wrap(int(a[0]), t)
        if op in ("sext", "ptrtoint"):
            return a[0]
        if op == "trunc":
            return wrap(a[0], t)
        x, y = a
        bits = 8 * WIDTH[t] if t != "i1" else 1
        if op in ("udiv", "urem", "lshr"):
            x, y = x % 2**bits, y % 2**bits
        if op in ("sdiv", "srem", "udiv", "urem"):
            if y == 0:
                raise Trap("Division by 0: undefined behaviour.")
            q = abs(x) // abs(y) * (1 if (x < 0) == (y < 0) else -1)
            exact = q if "div" in op else x - q * y
            if q != wrap(q, t) and op[0] == "s":
                raise Trap("This division overflows: undefined behaviour.")
            return wrap(exact, t)
        if op in ("shl", "ashr", "lshr") and not 0 <= y < bits:
            raise Trap(f"Shifting {bits} bits by {y}: undefined behaviour.")
        exact = {"add": lambda: x + y, "sub": lambda: x - y, "mul": lambda: x * y, "and": lambda: x & y, "or": lambda: x | y, "xor": lambda: x ^ y, "shl": lambda: x << y, "ashr": lambda: x >> y, "lshr": lambda: x >> y}[op]()
        if "nsw" in i.flags and exact != wrap(exact, t):
            raise Trap(f"{x} {dict(add='+', sub='−', mul='×')[op]} {y} doesn't fit into {t}. The promise nsw is broken: undefined behaviour.")
        return wrap(exact, t)


    if __name__ == "__main__":
        import sys

        print(show(open(sys.argv[1]).read()))
    '''
    TINYCLANG = dedent(TINYCLANG).strip() + "\n"
    tinyclang = types.ModuleType("tinyclang")
    exec(compile(TINYCLANG, "tinyclang.py", "exec"), tinyclang.__dict__)  # noqa: S102

    PRICE = dedent("""
        int price(int kilos) {
            if (kilos > 10)
                return kilos * 3;
            return kilos + 20;
        }
    """).strip()
    EXAMPLES = {
        "bill: a loop and a call": [
            dedent("""
                int price(int kilos) {
                    if (kilos > 10)
                        return kilos * 3;
                    return kilos + 20;
                }

                int bill(const int* parcels, int n) {
                    int sum = 0;
                    for (int i = 0; i < n; i++)
                        sum += price(parcels[i]);
                    return sum;
                }
            """).strip(),
            "bill([4, 12, 7], 3)",
        ],
        "price: an if": [
            dedent("""
                int price(int kilos) {
                    if (kilos > 10)
                        return kilos * 3;
                    return kilos + 20;
                }
            """).strip(),
            "price(12)",
        ],
        "while and break": [
            dedent("""
                int countdown(int from) {
                    int rounds = 0;
                    while (from > 0) {
                        from = from - 3;
                        if (from == 1)
                            break;
                        rounds++;
                    }
                    return rounds;
                }
            """).strip(),
            "countdown(11)",
        ],
        "and, or": [
            dedent("""
                bool gift(int kilos, bool member) {
                    return member && kilos > 5 || kilos > 50;
                }
            """).strip(),
            "gift(8, 1)",
        ],
        "an array": [
            dedent("""
                int fib(int n) {
                    int f[10];
                    f[0] = 0;
                    f[1] = 1;
                    for (int i = 2; i <= n; i++)
                        f[i] = f[i - 1] + f[i - 2];
                    return f[n];
                }
            """).strip(),
            "fib(6)",
        ],
        "pointers": [
            dedent("""
                void swap(int* a, int* b) {
                    int old = *a;
                    *a = *b;
                    *b = old;
                }

                int use(int x, int y) {
                    swap(&x, &y);
                    return 10 * x + y;
                }
            """).strip(),
            "use(3, 4)",
        ],
        "silent conversions": [
            dedent("""
                double average(const int* p, unsigned n) {
                    long sum = 0;
                    for (unsigned i = 0; i < n; i++)
                        sum += p[i];
                    return (double)sum / n;
                }
            """).strip(),
            "average([4, 12, 7], 3)",
        ],
    }
    RUNS = {k: EXAMPLES[k] for k in EXAMPLES if k not in ("and, or", "silent conversions")} | {
        "an overflow": [
            dedent("""
                int next(int x) {
                    return x + 1;
                }
            """).strip(),
            "next(2147483647)",
        ],
    }
    BENCH = {
        "start again": [
            dedent("""
                int shop(int n, unsigned total) {
                    int sum = 0;
                    for (int i = 0; i < n; i++)
                        sum += i;
                    return sum;
                }
            """).strip(),
            "shop(3, 10)",
        ],
    }

    # Recorded from Clang and opt 23.1.8. per = instructions run for one parcel.
    STAGES = [
        {
            "name": "Fresh from Clang",
            "say": "<b>Boxes everywhere.</b> Most of the work is carrying values to memory and back.",
            "per": {"mem": 16, "jump": 7, "calc": 7},
            "text": dedent("""
                define dso_local noundef i32 @_Z4billPKii(ptr noundef %parcels, i32 noundef %n) #0 {
                entry:
                  %parcels.addr = alloca ptr, align 8
                  %n.addr = alloca i32, align 4
                  %sum = alloca i32, align 4
                  %i = alloca i32, align 4
                  store ptr %parcels, ptr %parcels.addr, align 8
                  store i32 %n, ptr %n.addr, align 4
                  store i32 0, ptr %sum, align 4
                  store i32 0, ptr %i, align 4
                  br label %for.cond

                for.cond: ; preds = %for.inc, %entry
                  %0 = load i32, ptr %i, align 4
                  %1 = load i32, ptr %n.addr, align 4
                  %cmp = icmp slt i32 %0, %1
                  br i1 %cmp, label %for.body, label %for.end

                for.body: ; preds = %for.cond
                  %2 = load ptr, ptr %parcels.addr, align 8
                  %3 = load i32, ptr %i, align 4
                  %idxprom = sext i32 %3 to i64
                  %arrayidx = getelementptr inbounds i32, ptr %2, i64 %idxprom
                  %4 = load i32, ptr %arrayidx, align 4
                  %call = call noundef i32 @_Z5pricei(i32 noundef %4)
                  %5 = load i32, ptr %sum, align 4
                  %add = add nsw i32 %5, %call
                  store i32 %add, ptr %sum, align 4
                  br label %for.inc

                for.inc: ; preds = %for.body
                  %6 = load i32, ptr %i, align 4
                  %inc = add nsw i32 %6, 1
                  store i32 %inc, ptr %i, align 4
                  br label %for.cond

                for.end: ; preds = %for.cond
                  %7 = load i32, ptr %sum, align 4
                  ret i32 %7
                }
            """).strip(),
        },
        {
            "name": "mem2reg",
            "say": "<b>Rule: a box that is only read and written directly can go.</b> All four boxes of <code>bill</code> qualify. <code>sum</code> and <code>i</code> change in the loop, so each needs a <code>phi</code>.",
            "per": {"mem": 1, "jump": 10, "calc": 7},
            "text": dedent("""
                define dso_local noundef i32 @_Z4billPKii(ptr noundef %parcels, i32 noundef %n) #0 {
                entry:
                  br label %for.cond

                for.cond: ; preds = %for.inc, %entry
                  %sum.0 = phi i32 [ 0, %entry ], [ %add, %for.inc ]
                  %i.0 = phi i32 [ 0, %entry ], [ %inc, %for.inc ]
                  %cmp = icmp slt i32 %i.0, %n
                  br i1 %cmp, label %for.body, label %for.end

                for.body: ; preds = %for.cond
                  %idxprom = sext i32 %i.0 to i64
                  %arrayidx = getelementptr inbounds i32, ptr %parcels, i64 %idxprom
                  %0 = load i32, ptr %arrayidx, align 4
                  %call = call noundef i32 @_Z5pricei(i32 noundef %0)
                  %add = add nsw i32 %sum.0, %call
                  br label %for.inc

                for.inc: ; preds = %for.body
                  %inc = add nsw i32 %i.0, 1
                  br label %for.cond

                for.end: ; preds = %for.cond
                  ret i32 %sum.0
                }
            """).strip(),
        },
        {
            "name": "Tidy up",
            "say": "<b>Rule: replace patterns by simpler ones, and join blocks with only one way between them.</b> <code>price</code> loses its jumps: LLVM judges that computing both answers and using <code>select</code> is cheaper than a jump. <code>i</code> is never negative here, so <code>sext</code> becomes <code>zext</code>.",
            "per": {"mem": 1, "jump": 6, "calc": 9},
            "text": dedent("""
                define dso_local noundef i32 @_Z4billPKii(ptr noundef %parcels, i32 noundef %n) #0 {
                entry:
                  br label %for.cond

                for.cond: ; preds = %for.body, %entry
                  %sum.0 = phi i32 [ 0, %entry ], [ %add, %for.body ]
                  %i.0 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
                  %cmp = icmp slt i32 %i.0, %n
                  br i1 %cmp, label %for.body, label %for.end

                for.body: ; preds = %for.cond
                  %idxprom = zext nneg i32 %i.0 to i64
                  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %parcels, i64 %idxprom
                  %0 = load i32, ptr %arrayidx, align 4
                  %call = call noundef i32 @_Z5pricei(i32 noundef %0)
                  %add = add nsw i32 %sum.0, %call
                  %inc = add nuw nsw i32 %i.0, 1
                  br label %for.cond

                for.end: ; preds = %for.cond
                  ret i32 %sum.0
                }
            """).strip(),
        },
        {
            "name": "Inline",
            "say": "<b>Rule: copy a small function to where it is called.</b> LLVM adds up a cost. In the full <code>-O2</code> run it was −15, far below the limit of 337. The saved call counts as a bonus, so the sum can be negative.",
            "per": {"mem": 1, "jump": 4, "calc": 9},
            "text": dedent("""
                define dso_local noundef i32 @_Z4billPKii(ptr noundef %parcels, i32 noundef %n) #0 {
                entry:
                  br label %for.cond

                for.cond: ; preds = %for.body, %entry
                  %sum.0 = phi i32 [ 0, %entry ], [ %add, %for.body ]
                  %i.0 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
                  %cmp = icmp slt i32 %i.0, %n
                  br i1 %cmp, label %for.body, label %for.end

                for.body: ; preds = %for.cond
                  %idxprom = zext nneg i32 %i.0 to i64
                  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %parcels, i64 %idxprom
                  %0 = load i32, ptr %arrayidx, align 4
                  %cmp.i = icmp sgt i32 %0, 10
                  %mul.i = mul nuw nsw i32 %0, 3
                  %add.i = add nsw i32 %0, 20
                  %retval.0.i = select i1 %cmp.i, i32 %mul.i, i32 %add.i
                  %add = add nsw i32 %sum.0, %retval.0.i
                  %inc = add nuw nsw i32 %i.0, 1
                  br label %for.cond

                for.end: ; preds = %for.cond
                  ret i32 %sum.0
                }
            """).strip(),
        },
        {
            "name": "Full -O2",
            "say": "<b>The question moves to the bottom of the loop,</b> so one jump per round is enough, and <code>i</code> is counted in 64 bits from the start. This run had vectorizing and unrolling switched off.",
            "per": {"mem": 1, "jump": 3, "calc": 8},
            "text": dedent("""
                define dso_local noundef i32 @_Z4billPKii(ptr nofree noundef readonly captures(none) %parcels, i32 noundef %n) local_unnamed_addr #1 {
                entry:
                  %cmp4 = icmp sgt i32 %n, 0
                  br i1 %cmp4, label %for.body.preheader, label %for.cond.cleanup

                for.body.preheader: ; preds = %entry
                  %wide.trip.count = zext nneg i32 %n to i64
                  br label %for.body

                for.cond.cleanup: ; preds = %for.body, %entry
                  %sum.0.lcssa = phi i32 [ 0, %entry ], [ %add, %for.body ]
                  ret i32 %sum.0.lcssa

                for.body: ; preds = %for.body.preheader, %for.body
                  %indvars.iv = phi i64 [ 0, %for.body.preheader ], [ %indvars.iv.next, %for.body ]
                  %sum.05 = phi i32 [ 0, %for.body.preheader ], [ %add, %for.body ]
                  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %parcels, i64 %indvars.iv
                  %0 = load i32, ptr %arrayidx, align 4
                  %cmp.i = icmp sgt i32 %0, 10
                  %mul.i = mul nuw nsw i32 %0, 3
                  %add.i = add nsw i32 %0, 20
                  %retval.0.i = select i1 %cmp.i, i32 %mul.i, i32 %add.i
                  %add = add nsw i32 %retval.0.i, %sum.05
                  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
                  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
                  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
                }
            """).strip(),
        },
        {
            "name": "Several at once",
            "say": "<b>Rule: if the rounds may be regrouped, do several together.</b> A sum may be added up in any order. <code>&lt;4 x i32&gt;</code> is a row of four numbers, and there are two rows: 8 parcels per round. Only the main loop is shown; <code>-O2</code> also keeps a normal loop for the rest.",
            "per": {"mem": 0.25, "jump": 0.5, "calc": 1.75},
            "text": dedent("""
                vector.body: ; preds = %vector.body, %vector.ph
                  %index = phi i64 [ 0, %vector.ph ], [ %index.next, %vector.body ]
                  %vec.phi = phi <4 x i32> [ zeroinitializer, %vector.ph ], [ %10, %vector.body ]
                  %vec.phi8 = phi <4 x i32> [ zeroinitializer, %vector.ph ], [ %11, %vector.body ]
                  %0 = getelementptr inbounds nuw [4 x i8], ptr %parcels, i64 %index
                  %1 = getelementptr inbounds nuw i8, ptr %0, i64 16
                  %wide.load = load <4 x i32>, ptr %0, align 4
                  %wide.load9 = load <4 x i32>, ptr %1, align 4
                  %2 = icmp sgt <4 x i32> %wide.load, splat (i32 10)
                  %3 = icmp sgt <4 x i32> %wide.load9, splat (i32 10)
                  %4 = mul nuw nsw <4 x i32> %wide.load, splat (i32 3)
                  %5 = mul nuw nsw <4 x i32> %wide.load9, splat (i32 3)
                  %6 = add nsw <4 x i32> %wide.load, splat (i32 20)
                  %7 = add nsw <4 x i32> %wide.load9, splat (i32 20)
                  %8 = select <4 x i1> %2, <4 x i32> %4, <4 x i32> %6
                  %9 = select <4 x i1> %3, <4 x i32> %5, <4 x i32> %7
                  %10 = add <4 x i32> %8, %vec.phi
                  %11 = add <4 x i32> %9, %vec.phi8
                  %index.next = add nuw i64 %index, 8
                  %12 = icmp eq i64 %index.next, %n.vec
                  br i1 %12, label %middle.block, label %vector.body
            """).strip(),
        },
    ]


@app.function(hide_code=True)
def part(start, end):
    """The lines of tinyclang.py from one definition to another."""
    return dedent(TINYCLANG[TINYCLANG.index(start) : TINYCLANG.index(end)]).strip()


@app.function(hide_code=True)
def explain(text, call="", names=False):
    """Compile C++, describe every line of IR, and run `call`. Everything the pictures need, as plain data."""
    try:
        functions = tinyclang.compile_cpp(text)
    except tinyclang.CodeError as error:
        return {"error": str(error)}
    except RecursionError:
        return {"error": "This is nested too deeply for me."}
    order = {}
    for fn in functions:
        order[fn] = -1
        for event in fn.events:
            order[event[1]] = len(order)
    if names:
        functions = [tinyclang.promote(fn) for fn in functions]
    lines, where, writers = [], {}, {}
    for fn in functions:
        writer = writers[fn] = tinyclang.Writer(fn)
        if lines:
            lines.append({"t": "", "n": -1})
        for line, shown in writer.lines():
            node = getattr(shown, "node", None)
            row = {"t": re.sub(r" +;", " ;", line), "n": order.get(shown, -1)}
            if isinstance(shown, tinyclang.Instr):
                row |= {
                    "span": node.head if node.kind == "function" else node.span,
                    "why": shown.why,
                }
                row["to"] = (
                    [a.name for a in shown.args if isinstance(a, tinyclang.Block)]
                    if shown.op == "br"
                    else []
                )
                where[shown] = len(lines)
            elif isinstance(shown, tinyclang.Block):
                first = shown is fn.blocks[0]
                row |= {
                    "span": node.head if node.kind == "function" else node.span,
                    "label": shown.name,
                }
                row["why"] = (
                    "every function starts in its first block"
                    if first
                    else "a new block: a place other blocks can jump to"
                )
                where[shown] = len(lines)
            elif shown is fn:
                row |= {
                    "span": fn.node.head,
                    "why": "one C++ function becomes one IR function"
                    if line != "}"
                    else "the end of the function",
                }
            row["f"] = fn.node.name
            lines.append(row)
    out = {"lines": lines, "steps": sum(1 for r in lines if r["n"] >= 0)}
    if call:
        out |= run_ir(functions, writers, where, call)
    return out


@app.function(hide_code=True)
def run_ir(functions, writers, where, call):
    """Run a call such as `bill([4, 12, 7], 3)` and list what every step did."""
    machine, places = tinyclang.Machine(functions, limit=600), {}
    try:
        tree = ast.parse(call.strip(), mode="eval").body
        name, args = tree.func.id, [ast.literal_eval(a) for a in tree.args]
        fn = next(f for f in functions if f.node.name == name)
        assert len(args) == len(fn.params)
    except SyntaxError, ValueError, AttributeError, StopIteration, AssertionError:
        return {
            "stop": f"I can't run “{call}”. Write a function's name and its values, such as {functions[-1].node.name}({', '.join('[1, 2]' if p.type == 'ptr' else '2' for p in functions[-1].params)})."
        }
    rows, given = [], []
    try:
        for a, p in zip(args, fn.node.params, strict=True):
            if tinyclang.is_ptr(p.type):
                t = tinyclang.memory_type(p.type[:-1].replace("const ", ""))
                values = [float(v) if t == "double" else int(v) for v in a]
                at = machine.row(values, t)
                size = tinyclang.WIDTH[t]
                places |= {at + k * size: f"{p.name}[{k}]" for k in range(len(values) + 1)}
                rows.append([p.name, [str(v) for v in values]])
                given.append(at)
            else:
                t = tinyclang.ir_type(p.type)
                given.append(float(a) if t == "double" else tinyclang.wrap(int(a), t))
    except TypeError, ValueError:
        return {
            "stop": "A pointer needs a list, such as [4, 12, 7]. Everything else needs one number."
        }

    def say(v, t="", unsigned=False):
        if v is None:
            return ""
        if t == "ptr":
            return "→ " + places.get(v, "somewhere else" if v else "nowhere")
        if t == "i1":
            return "true" if v else "false"
        return f"{v:g}" if isinstance(v, float) else str(v)

    stop, answer = "", None
    try:
        answer = machine.call(name, given)
    except tinyclang.Trap as error:
        stop = str(error)
    except OverflowError, KeyError:
        stop = "This went beyond what my small machine can do."
    trace = []
    for fn, _block, i, out, note, depth in machine.trace:
        writer = writers[fn]
        row = {"l": where[i], "d": depth, "f": fn.node.name}
        if i.op == "alloca":
            places[out] = i.name.removesuffix(".addr")
            if i.of[0] == "[":
                inner = i.of[1:-1].split(" x ")[1]
                places |= {
                    out + k * tinyclang.WIDTH[inner]: f"{i.name}[{k}]"
                    for k in range(int(i.of[1:].split(" x ")[0]) + 1)
                }
            row |= {
                "k": "box",
                "n": places[out] if i.of[0] != "[" else i.name,
                "v": "?" if i.of[0] != "[" else i.of[1:].split(" x ")[0] + " places",
            }
        elif i.op == "store":
            row |= {"k": "write", "n": places.get(note, "?"), "v": say(out, i.args[0].type)}
        elif i.op == "br":
            row |= {"k": "jump", "n": out}
        elif i.op == "ret":
            row |= {"k": "ret", "v": say(out, i.args[0].type) if i.args else ""}
        elif i.op == "call" and out is None and note is None:
            row |= {"k": "call", "n": i.fn.name}
        elif i.type == "void":
            row |= {"k": "back", "n": i.fn.name}
        else:
            row |= {"k": "name", "n": writer.short(i), "v": say(out, i.type)}
            if i.op == "load":
                row["from"] = places.get(note, "?")
        trace.append(row)
    kind = next(f.node.type for f in functions if f.node.name == name)
    if kind == "unsigned" and answer is not None:
        answer %= 2**32
    result = "" if stop else say(answer, tinyclang.ir_type(kind))
    return {"trace": trace, "rows": rows, "stop": stop, "result": result}


@app.class_definition(hide_code=True)
class Translate(anywidget.AnyWidget):
    """C++ next to its IR: click either side, follow the writing, or run it."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg tr"), top = div("bar"), tools = div("bar"), say = div("say"), cols = div("cols"), left = div("left"), right = div("right"), goals = div("goals");
      const ed = div("ed code"), back = document.createElement("pre"), text = document.createElement("textarea"), ir = div("code ir"), arcs = make("svg", { class: "arcs" }), state = div("state"), note = div("err");
      text.spellcheck = false; text.setAttribute("aria-label", "C++ code"); ed.append(back, text); const wrap = div("wrap"); wrap.append(ir, arcs);
      const title = (t, ...x) => { const h = document.createElement("h5"); h.textContent = t; return [h, ...x]; };
      left.append(...title("C++ (you can edit it)", ed, note, state)); const head = title("LLVM IR"); right.append(...head, wrap); cols.append(left, right);
      const running = () => model.get("mode") === "run"; let at = null, pick = null, timer = 0, wait = 0, rows = [];
      const D = () => model.get("data"), total = () => running() ? (D().trace || []).length : (D().steps || 0);
      // choices on top
      Object.entries(model.get("examples")).forEach(([name, [code, call]]) => { const b = button(name, () => { halt(); at = null; pick = null; text.value = code; save(model, { code, call }); size(); }); b.dataset.code = code; top.append(b); });
      const callBox = document.createElement("input"); callBox.setAttribute("aria-label", "What to run"); callBox.className = "call"; callBox.addEventListener("change", () => { halt(); at = null; save(model, { call: callBox.value }); });
      const [views, showViews] = choice(model, "names", [[false, "Fresh from Clang"], [true, "Boxes turned into names"]]);
      // the player
      const slider = document.createElement("input"); Object.assign(slider, { type: "range", min: 0, step: 1 }); slider.setAttribute("aria-label", "step"); slider.addEventListener("input", () => { halt(); at = +slider.value; pick = null; draw(); });
      const halt = () => { clearInterval(timer); timer = 0; play.textContent = running() ? "▶ Run" : "▶ Watch it being written"; };
      const go = d => { at = clamp((at === null ? 0 : at) + d, 0, total()); pick = null; draw(); };
      const play = button("", () => { if (timer) return halt(); if (at === null || at >= total()) at = 0; play.textContent = "❚❚ Pause"; timer = setInterval(() => { go(1); if (at >= total()) halt(); }, running() ? 420 : 700); });
      const count = document.createElement("b"); const prev = button("‹ Back", () => { halt(); go(-1); }), next = button("Step ›", () => { halt(); go(1); }); 
      if (running()) tools.append("Run", callBox); tools.append(play, prev, next, slider, count); if (!running()) tools.append(button("Show all", () => { halt(); at = null; draw(); })); if (model.get("toggle")) top.append(div("gap"), ...views);
      box.append(top, tools, say, cols, goals); el.append(box); callBox.value = model.get("call");
      const size = () => { text.style.height = "0"; text.style.height = text.scrollHeight + "px"; };
      text.value = model.get("code");
      text.addEventListener("input", () => { size(); halt(); at = null; pick = null; paint([]); clearTimeout(wait); wait = setTimeout(() => save(model, { code: text.value }), 350); });
      const caret = () => { if (running() || text.selectionStart !== text.selectionEnd) return; const c = text.selectionStart, L = D().lines || []; halt(); at = null;
        let best = null; L.forEach(l => { if (l.span && l.span[0] <= c && c <= l.span[1] && (!best || l.span[1] - l.span[0] < best[1] - best[0])) best = l.span; });
        pick = best ? { span: best, lines: L.map((l, i) => l.span && l.span[0] >= best[0] && l.span[1] <= best[1] ? i : -1).filter(i => i >= 0) } : null; draw(); };
      text.addEventListener("click", caret); text.addEventListener("keyup", e => { if (e.key.startsWith("Arrow")) caret(); });
      const paint = spans => { const s = text.value, cut = [...new Set([0, s.length, ...spans.flat()])].sort((a, b) => a - b); back.replaceChildren(...cut.slice(0, -1).map((a, i) => span(spans.some(([x, y]) => x <= a && a < y) ? "hit" : "", s.slice(a, cut[i + 1]))), "\n"); };
      const build = () => { const L = D().lines; if (!L) return; rows = L.map((l, i) => { const d = irLine(l.t); d.dataset.i = i; if (l.span) { d.classList.add("can"); d.addEventListener("click", () => { if (running()) return; halt(); at = null; pick = { span: l.span, lines: [i], one: true }; draw(); }); } return d; }); ir.replaceChildren(...rows); };
      const curve = (cur, hot) => { arcs.replaceChildren(); const L = D().lines; if (!L || !rows.length) return; const H = ir.offsetHeight; arcs.setAttribute("viewBox", `0 0 46 ${H}`); arcs.style.height = H + "px"; const mid = i => rows[i].offsetTop + rows[i].offsetHeight / 2; let lane = 0;
        L.forEach((l, i) => (l.to || []).forEach((name, k) => { const j = L.findIndex(m => m.label === name && m.f === l.f); if (j < 0 || rows[i].classList.contains("later")) return; const a = mid(i) + (k ? 3 : l.to.length > 1 ? -3 : 0), b = mid(j), up = b < a, on = cur === i && (hot === undefined || hot === name), w = clamp(8 + Math.abs(b - a) / 14, 10, 40); lane++;
          arcs.append(make("path", { d: `M1,${a} C${w + 4},${a} ${w + 4},${b} 6,${b}`, fill: "none", stroke: on ? C.bad : C.jump, "stroke-width": on ? 3 : up ? 2.6 : 1.3, "stroke-opacity": on ? 1 : .6, stroke: C.jump }), make("polygon", { points: `1,${b} 8,${b - 4} 8,${b + 4}`, fill: C.jump, "fill-opacity": on ? 1 : .7 })); })); };
      const chip = (cls, name, value, hot) => { const c = div("chip " + cls + (hot ? " hot" : "")); c.append(span("", name), span("val", value)); return c; };
      const memory = n => { const T = D().trace || [], frames = []; let last = null; 
        for (let i = 0; i < n; i++) { const t = T[i]; while (frames.length > t.d + 1) frames.pop(); if (!frames[t.d]) frames[t.d] = { f: t.f, box: new Map(), name: new Map() }; const F = frames[t.d]; last = t;
          if (t.k === "box") F.box.set(t.n, t.v); if (t.k === "write") { const o = [...frames].reverse().find(f => f.box.has(t.n)); if (o) o.box.set(t.n, t.v); else (rowsNow[t.n] = t.v); if (!o && /\[/.test(t.n)) F.box.set(t.n, t.v); } if (t.k === "name" && t.n) F.name.set(t.n, t.v); }
        return [frames, last]; }; let rowsNow = {};
      const showState = n => { rowsNow = {}; const [frames, last] = memory(n); state.replaceChildren(); (D().rows || []).forEach(([name, v]) => { const g = div("frame"); g.append(...title("Given by the caller: " + name)); const r = div("chips"); v.forEach((x, k) => r.append(chip("mem", `[${k}]`, rowsNow[`${name}[${k}]`] ?? x, last && last.from === `${name}[${k}]`))); g.append(r); state.append(g); });
        frames.forEach((F, d) => { const g = div("frame"); g.append(...title(F.f)); const a = div("chips"), b = div("chips"), top = d === frames.length - 1; F.box.forEach((v, k) => a.append(chip("mem", k, v, last && top && (last.n === k && last.k !== "name" || last.from === k)))); F.name.forEach((v, k) => { b.append(chip("calc", k, v, last && top && last.k === "name" && last.n === k)); }); g.append(a, b); state.append(g); }); };
      const draw = () => { const d = D(); note.textContent = d.error || ""; ed.classList.toggle("bad", !!d.error); showViews(); [...top.querySelectorAll("[data-code]")].forEach(b => b.setAttribute("aria-pressed", b.dataset.code === model.get("code")));
        if (d.error) { say.innerHTML = "<b>I can't translate this yet.</b> The IR below belongs to the last version that worked."; return; }
        const L = d.lines, n = total(); slider.max = n; prev.disabled = at === 0 || at === null; next.disabled = at !== null && at >= n;
        if (running()) { if (at === null) at = Math.min(model.get("start"), n); slider.value = at; count.textContent = `${at} / ${n}`; const T = d.trace || [], t = T[at - 1], cur = t ? t.l : -1; rows.forEach((r, i) => { r.classList.toggle("now", i === cur); }); curve(cur, t && t.k === "jump" ? t.n : undefined); paint(t && L[cur].span ? [L[cur].span] : []); showState(at);
          const end = at >= n, W = { box: () => `a new box for <code>${t.n}</code>`, write: () => `<code>${t.n}</code> is now ${t.v}`, jump: () => `go to <code>${t.n}</code>`, ret: () => `the answer is ${t.v || "nothing"}`, call: () => `${t.n} gets a space of its own`, back: () => `back from ${t.n}`, name: () => `<code>${t.n}</code> = ${t.v}` };
          say.innerHTML = !t ? (d.stop ? `<b class="oops">${d.stop}</b>` : "<b>Ready.</b> Press Step, or Run.") : `<b>${W[t.k]()}.</b> ${L[cur].why[0].toUpperCase() + L[cur].why.slice(1)}.` + (end ? d.stop ? `<br><b class="oops">Stopped. ${d.stop}</b>` : `<br><b>Done after ${n} steps. The result: ${d.result || "nothing"}.</b>` : "");
          if (t && (timer || moved)) keep(rows[cur]); }
        else { const now = at === null ? -1 : L.findIndex(l => l.n === order()[at - 1]); slider.value = at === null ? n : at; count.textContent = at === null ? "" : `${at} / ${n}`;
          rows.forEach((r, i) => { r.classList.toggle("later", at !== null && L[i].n >= 0 && !order().slice(0, at).includes(L[i].n)); r.classList.toggle("now", i === now); r.classList.toggle("hit", !!pick && pick.lines.includes(i)); });
          curve(now >= 0 ? now : pick && pick.one ? pick.lines[0] : -1); paint(pick ? [pick.span] : now >= 0 && L[now].span ? [L[now].span] : []);
          const why = i => L[i].why ? L[i].why[0].toUpperCase() + L[i].why.slice(1) + "." : "";
          say.innerHTML = at === 0 ? "<b>An empty page.</b> Press Step to write the first line." : now >= 0 ? `<b>Clang is at the lit piece of C++.</b> ${why(now)}` : pick && pick.one ? `<b>This line comes from the lit piece of C++.</b> ${why(pick.lines[0])}` : pick ? `<b>This piece of C++ became ${pick.lines.length} line${pick.lines.length > 1 ? "s" : ""} of IR.</b> Click one of them to see what it is for.` : "<b>Click anywhere in the C++, or on a line of IR.</b>";
          const seenN = at === null ? null : new Set(order().slice(0, at)); if (seenN) rows.forEach((r, i) => { if (L[i].n < 0 && L[i].t) { const own = L.map((l, k) => [l, k]).filter(([l]) => l.f === L[i].f && l.n >= 0); r.classList.toggle("later", L[i].t === "}" ? own.some(([l]) => !seenN.has(l.n)) : !own.some(([l]) => seenN.has(l.n))); } });
          if (now >= 0 && (timer || moved)) keep(rows[now]); else if (pick && !pick.one && pick.lines.length) keep(rows[pick.lines[0]]); }
        goals.replaceChildren(...(d.goals || []).map(([t, ok]) => { const g = div("goal" + (ok ? " ok" : "")); g.innerHTML = (ok ? "✓ " : "○ ") + t; return g; })); moved = true; };
      let moved = false; const order = () => { const o = (D().lines || []).filter(l => l.n >= 0).map(l => l.n); return [...new Set(o)].sort((a, b) => a - b); };
      const keep = r => { const a = r.offsetTop, b = a + r.offsetHeight; if (a < wrap.scrollTop + 20) wrap.scrollTop = a - 60; else if (b > wrap.scrollTop + wrap.clientHeight - 20) wrap.scrollTop = b - wrap.clientHeight + 90; };
      const fresh = () => { build(); if (callBox !== document.activeElement) callBox.value = model.get("call"); if (at !== null) at = Math.min(at, total()); draw(); };
      if (!running() && model.get("lit")) { const i = text.value.indexOf(model.get("lit")), L = D().lines || [], s = [i, i + model.get("lit").length]; if (i >= 0) pick = { span: s, lines: L.map((l, k) => l.span && l.span[0] >= s[0] && l.span[1] <= s[1] ? k : -1).filter(k => k >= 0) }; }
      halt(); const off = listen(model, ["data", "names"], fresh); const seen = new ResizeObserver(() => { size(); draw(); }); seen.observe(right); setTimeout(size, 50);
      return () => { halt(); off(); seen.disconnect(); };
    } };
    """
    )
    _css = (
        BASE_CSS
        + """
    .tr .left { flex: 2 1 250px; min-width: 0; } .tr .right { flex: 3 1 380px; min-width: 0; }
    .tr .ed { position: relative; padding: 0; } .tr .ed.bad { outline: 2px solid #e0442e; }
    .tr .ed pre, .tr .ed textarea { font: 12.5px/1.55 ui-monospace, Menlo, Consolas, monospace; margin: 0; padding: 8px 10px; white-space: pre-wrap; overflow-wrap: anywhere; box-sizing: border-box; width: 100%; border: 0; background: none; letter-spacing: 0; tab-size: 4; }
    .tr .ed pre { position: absolute; inset: 0; color: transparent; pointer-events: none; } .tr .ed textarea { position: relative; display: block; color: inherit; resize: none; overflow: hidden; outline-offset: 2px; }
    .tr .ed .hit { background: #2f7fe04d; border-radius: 3px; }
    .tr .wrap { position: relative; max-height: 560px; overflow: auto; border-radius: 8px; background: light-dark(#f6f7f8, #1d2126); }
    .tr .ir { background: none; margin-right: 46px; padding-right: 0; position: relative; } .tr .arcs { position: absolute; right: 0; top: 0; width: 46px; }
    .tr .can { cursor: pointer; } .tr .can:hover { background: #8a8f9826; } .tr .ln.hit, .tr .ln.now { background: #2f7fe02e; border-left-color: #2f7fe0; } .tr .later { visibility: hidden; }
    .tr .err { color: light-dark(#c2331f, #ff8a75); font-weight: 600; margin: 4px 0; } .tr .oops { color: light-dark(#c2331f, #ff8a75); }
    .tr .call { font: 12.5px ui-monospace, Menlo, Consolas, monospace; width: 170px; color: inherit; background: light-dark(#fff, #14171a); border: 1px solid #8a8f9888; border-radius: 6px; padding: 4px 7px; }
    .tr .gap { flex: 0 0 10px; } .tr .frame { margin-top: 10px; } .tr .chips { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 5px; }
    .tr .chip { font: 11.5px ui-monospace, Menlo, Consolas, monospace; border: 1.5px solid; border-radius: 5px; padding: 1px 6px; display: flex; gap: 7px; } .tr .chip.calc { border-radius: 12px; border-style: dotted; } .tr .chip .val { font-weight: 700; color: light-dark(#1f2328, #e6e6e6); }
    .tr .chip.hot { background: #2f7fe02e; } .tr code { font-size: 12.5px; } .tr .goals { margin-top: 10px; display: grid; gap: 5px; } .tr .goal { padding: 5px 10px; border-radius: 6px; border: 1px solid #8a8f9866; } .tr .goal.ok { border-color: #15a88a; background: #15a88a26; font-weight: 600; }
    """
    )
    mode = traitlets.Unicode("translate").tag(sync=True)
    examples = traitlets.Dict().tag(sync=True)
    code = traitlets.Unicode("").tag(sync=True)
    call = traitlets.Unicode("").tag(sync=True)
    names = traitlets.Bool(False).tag(sync=True)
    toggle = traitlets.Bool(False).tag(sync=True)
    lit = traitlets.Unicode("").tag(sync=True)
    start = traitlets.Int(0).tag(sync=True)
    goals = traitlets.Bool(False).tag(sync=True)
    data = traitlets.Dict().tag(sync=True)

    def __init__(self, examples, **more):
        first = next(iter(examples.values()))
        super().__init__(examples=examples, code=first[0], call=first[1], **more)
        self.refresh()

    @traitlets.observe("code", "call", "names")
    def refresh(self, _change=None):
        if not self.examples:
            return
        new = explain(self.code, self.call if self.mode == "run" else "", self.names)
        if self.goals and "error" not in new:
            new["goals"] = challenge(self.code)
        self.data = new


@app.class_definition(hide_code=True)
class Parts(anywidget.AnyWidget):
    """One function in IR, with buttons that light up one kind of part."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const K = [
        ["Function", /^(define|\})/, "<b>A function.</b> It names the result type, the function and its parameters. <code>_Z5pricei</code> is C++'s way to spell “price with one int”: 5 letters, then <code>i</code> for int. That way two functions called price can have different parameters.", "i32|@[\\w]+|%kilos(?=\\))"],
        ["Blocks", /^[\w.]+:/, "<b>Blocks.</b> A block is a list of instructions that always run from top to bottom. The comment after its name lists who can jump here (<i>preds</i>, short for predecessors).", "^[\\w.]+:"],
        ["Last lines", /^  (br|ret)/, "<b>Every block ends with exactly one jump</b> (<code>br</code>, for branch) or return (<code>ret</code>). Nothing falls through to the next block by accident.", "br|ret"],
        ["Types", /i32|i1|ptr/, "<b>Every value has a type.</b> <code>i32</code> is a whole number with 32 bits, <code>i1</code> a single yes-or-no bit, <code>ptr</code> an address. There is no “unsigned”: IR's types don't know about signs.", "\\bi32\\b|\\bi1\\b|\\bptr\\b"],
        ["Names", /%/, "<b>Names starting with % belong to this function</b>, and those with @ to the whole file. Each % name gets its value in exactly one place, and never another one. This rule is called <b>SSA</b>, static single assignment.", "%[\\w.]+"],
        ["Memory", /^  .*(alloca|load|store)/, "<b>Only three instructions touch memory here.</b> <code>alloca</code> makes a box, <code>store</code> writes to it, <code>load</code> reads it. Calculations never read memory themselves.", "alloca|load|store"],
        ["Promises", /nsw|noundef|align/, "<b>Promises.</b> <code>nsw</code>: this never overflows. <code>noundef</code>: this value is always a proper one. <code>align 4</code>: the address is a multiple of 4. The optimizer may believe them, even if they are false.", "nsw|noundef|align \\d+"]];
      const box = div("pg parts"), bar = div("bar"), code = div("code"), say = div("say"), L = model.get("text").split("\n"); let on = 4;
      const bs = K.map(([n], i) => { const b = button(n, () => { on = i; draw(); }); bar.append(b); return b; });
      const draw = () => { bs.forEach((b, i) => b.setAttribute("aria-pressed", i === on)); const [, test, info, mark] = K[on]; say.innerHTML = info;
        code.replaceChildren(...L.map(t => { const d = div("ln"), hit = test.test(t); d.classList.toggle("off", !hit); if (!hit) { d.textContent = t || " "; return d; } let last = 0; const r = new RegExp(mark, "g"); for (const m of t.matchAll(r)) { d.append(t.slice(last, m.index), span("mk", m[0])); last = m.index + m[0].length; } d.append(t.slice(last)); return d; })); };
      box.append(bar, say, code); el.append(box); draw();
    } };
    """
    )
    _css = (
        BASE_CSS
        + """
    .parts .off { opacity: .38; } .parts .mk { background: #15a88a3d; border-radius: 3px; font-weight: 700; } .parts .say { min-height: 4.5em; } .parts .code { font-size: 12.5px; }
    """
    )
    text = traitlets.Unicode("").tag(sync=True)


@app.function(hide_code=True)
def decide(op, left, right):
    """The questions Clang answers to choose one instruction, and the real result."""
    symbol = {"compare": "<"}.get(op, op)
    shift = op in ("<<", ">>")
    result = "bool" if op == "<" else None
    rank = tinyclang.TYPES
    small = lambda t: "int" if t in ("bool", "char") else t
    a, b = small(left), small(right)
    both = a if shift or rank[a][3] >= rank[b][3] else b
    steps = []
    if (left, right) != (a, b):
        steps.append(["Is a side smaller than int?", "yes", "it becomes int first"])
    if shift:
        steps.append(["Which type wins?", both, "for shifts, only the left side counts"])
    else:
        steps.append(
            [
                "Which type wins?",
                both,
                "the two sides must match, so the other one is converted"
                if a != b
                else "both sides already match",
            ]
        )
    if both == "double" and (shift or op == "%") or (shift and b == "double"):
        steps.append(["Does this work with fractions?", "no", "C++ refuses to compile it"])
        return {"steps": steps, "lines": [], "final": ""}
    result = result or both
    sign = tinyclang.signed(both)
    if both == "double":
        steps.append(["Whole numbers?", "no", "use the instructions starting with f"])
    else:
        steps.append(
            ["Whole numbers?", "yes", f"{8 * tinyclang.size(both)} bits: {tinyclang.ir_type(both)}"]
        )
        if op in ("/", "%", "<", ">>"):
            what = {
                "/": ("sdiv", "udiv"),
                "%": ("srem", "urem"),
                "<": ("slt", "ult"),
                ">>": ("ashr", "lshr"),
            }[op]
            steps.append(
                [
                    "Does the type have a sign?",
                    "yes" if sign else "no",
                    f"{what[0 if sign else 1]}, because this calculation needs to know",
                ]
            )
        elif op in ("+", "-", "*"):
            steps.append(
                [
                    "Does the type have a sign?",
                    "yes" if sign else "no",
                    "the same instruction either way, but C++ promises no overflow: add nsw"
                    if sign
                    else "wrapping around is allowed, so no promise",
                ]
            )
        else:
            steps.append(
                [
                    "Does the type have a sign?",
                    "yes" if sign else "no",
                    "makes no difference for shifting left",
                ]
            )
    source = f"{result} f({left} a, {right} b) {{ return a {symbol} b; }}"
    fn = tinyclang.compile_cpp(source)[0]
    fn = tinyclang.promote(fn)
    for i in [
        i for i in fn.all() if (i.name or "").startswith("loadedv")
    ]:  # hide a bool's trip through memory
        for user in fn.users(i):
            user.args = [i.args[0].args[0] if v is i else v for v in user.args]
    writer = tinyclang.Writer(fn)
    lines = [
        line
        for line, i in writer.lines()
        if isinstance(i, tinyclang.Instr)
        and i.op != "ret"
        and not (i.name or "").startswith(("storedv", "loadedv"))
    ]
    return {"steps": steps, "lines": lines, "final": lines[-1]}


@app.class_definition(hide_code=True)
class Choose(anywidget.AnyWidget):
    """Pick an operator and two types, and follow the questions to the instruction."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg cho"), T = ["bool", "char", "int", "unsigned", "long", "double"], src = div("src"), path = div("path"), out = div("code"), shows = [];
      const row = (name, key, list) => { const b = div("bar"); const [bs, show] = choice(model, key, list.map(x => [x, x])); b.append(span("tag", name), ...bs); shows.push(show); box.append(b); };
      row("Type of a", "left", T); row("Operator", "op", ["+", "-", "*", "/", "%", "<", "<<", ">>"]); row("Type of b", "right", T); box.append(src, path, out); el.append(box);
      const draw = () => { shows.forEach(f => f()); const d = model.get("data"); src.textContent = `${model.get("left")} a;  ${model.get("right")} b;  a ${model.get("op")} b`; path.replaceChildren(...d.steps.flatMap(([q, a, r], i) => { const c = div("q"); c.append(span("ask", q), span("ans", a), span("res", r)); return i ? [span("to", "→"), c] : [c]; }));
        out.replaceChildren(...(d.lines.length ? d.lines.map((l, i) => { const x = irLine(l); if (i === d.lines.length - 1) x.classList.add("fin"); return x; }) : [irLine("; no IR: this is a compile error")])); };
      return listen(model, ["data"], draw);
    } };
    """
    )
    _css = (
        BASE_CSS
        + """
    .cho .tag { width: 76px; color: #8a8f98; } .cho .src { font: 700 15px ui-monospace, Menlo, monospace; color: light-dark(#1f66c0, #7db3f5); margin: 12px 0 8px; }
    .cho .path { display: flex; flex-wrap: wrap; gap: 6px; align-items: stretch; margin-bottom: 10px; min-height: 104px; } .cho .to { align-self: center; color: #8a8f98; }
    .cho .q { flex: 1 1 135px; max-width: 200px; border: 1px solid #8a8f9888; border-radius: 8px; padding: 7px 9px; display: grid; gap: 3px; align-content: start; } .cho .ask { font-size: 12px; color: light-dark(#59606b, #a9b0ba); } .cho .ans { font-weight: 700; color: light-dark(#1f66c0, #7db3f5); } .cho .res { font-size: 12.5px; }
    .cho .code { font-size: 13px; min-height: 5em; } .cho .fin { background: #15a88a26; border-left-color: #15a88a; }
    """
    )
    op = traitlets.Unicode("/").tag(sync=True)
    left = traitlets.Unicode("char").tag(sync=True)
    right = traitlets.Unicode("unsigned").tag(sync=True)
    data = traitlets.Dict().tag(sync=True)

    def __init__(self, **more):
        super().__init__(**more)
        self.refresh()

    @traitlets.observe("op", "left", "right")
    def refresh(self, _change=None):
        self.data = decide(self.op, self.left, self.right)


@app.class_definition(hide_code=True)
class Bits(anywidget.AnyWidget):
    """Two rows of 8 bits, read with and without a sign, and what each instruction makes of them."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg bits"), in1 = div("rows"), table = document.createElement("table"), say = div("say"), scroll = div("scroll"); scroll.append(table); box.append(in1, scroll, say); el.append(box);
      const S = n => n > 127 ? n - 256 : n, bin = n => n.toString(2).padStart(8, "0"), W = n => ((n % 256) + 256) % 256;
      const rows = ["a", "b"].map(k => { const r = div("row"), read = span("read", ""); r.append(span("nm", k)); const cs = range(8, i => { const c = button("", () => save(model, { [k]: model.get(k) ^ (128 >> i) })); c.className = "bit" + (i ? "" : " sg"); c.setAttribute("aria-label", `${k}: bit worth ${128 >> i}`); r.append(c); return c; }); r.append(read); in1.append(r); return [k, cs, read]; });
      const draw = () => { rows.forEach(([k, cs, read]) => { const n = model.get(k); cs.forEach((c, i) => { c.textContent = n >> (7 - i) & 1; c.setAttribute("aria-pressed", !!(n >> (7 - i) & 1)); }); read.innerHTML = `with a sign <b>${S(n)}</b>, without <b>${n}</b>`; });
        const a = model.get("a"), b = model.get("b"), sh = b & 7; const div2 = b ? [W(Math.trunc(S(a) / S(b))), Math.trunc(a / b)] : [null, null];
        const R = [["a + b", "add", W(S(a) + S(b)), "add", W(a + b)], ["a − b", "sub", W(S(a) - S(b)), "sub", W(a - b)], ["a × b", "mul", W(S(a) * S(b)), "mul", W(a * b)], ["a / b", "sdiv", div2[0], "udiv", div2[1]], ["a < b", "icmp slt", S(a) < S(b), "icmp ult", a < b], [`a >> ${sh}`, "ashr", W(S(a) >> sh), "lshr", a >> sh]];
        table.innerHTML = "<tr><th></th><th>with a sign</th><th></th><th>without a sign</th><th></th><th>same bits?</th></tr>" + R.map(([t, i1, x, i2, y]) => { const f = (v, s) => v === null ? "no meaning" : typeof v === "boolean" ? v : `${bin(v)} <span class="dim">= ${s ? S(v) : v}</span>`, same = x === y; return `<tr><td>${t}</td><td class="calc"><b>${i1}</b></td><td>${f(x, 1)}</td><td class="calc"><b>${i2}</b></td><td>${f(y, 0)}</td><td class="${same ? "yes" : "no"}">${x === null ? "–" : same ? "same" : "different"}</td></tr>`; }).join("");
        const n = R.filter(r => r[2] !== r[4]).length; say.innerHTML = `<b>The first three rows always agree</b>, so one instruction serves both readings. ` + (n ? `${n > 1 ? "Lower rows disagree" : "One lower row disagrees"} here, so IR needs two of each.` : "The lower ones agree by luck: switch on the leftmost bit of a."); };
      return listen(model, ["a", "b"], draw);
    } };
    """
    )
    _css = (
        BASE_CSS
        + """
    .bits .row { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; margin: 5px 0; } .bits .nm { width: 20px; font-weight: 700; } .bits .read { margin-left: 12px; }
    .bits button.bit { width: 30px; padding: 4px 0; font: 700 14px ui-monospace, Menlo, monospace; } .bits button.sg { border-width: 2px; border-color: #e07b00; margin-right: 6px; }
    .bits .scroll { overflow-x: auto; } .bits table { border-collapse: collapse; margin: 10px 0; font: 13px ui-monospace, Menlo, monospace; } .bits th { font: 600 12px system-ui; text-align: left; padding: 3px 12px 3px 0; color: #8a8f98; } .bits td { padding: 4px 14px 4px 0; border-top: 1px solid #8a8f9840; white-space: nowrap; }
    .bits .yes { color: light-dark(#0d7f68, #3fd0b2); font-weight: 700; } .bits .no { color: light-dark(#c2331f, #ff8a75); font-weight: 700; }
    """
    )
    a = traitlets.Int(0b11111000).tag(sync=True)
    b = traitlets.Int(0b00000010).tag(sync=True)


@app.class_definition(hide_code=True)
class Stages(anywidget.AnyWidget):
    """The same loop after each part of the real optimizer. New lines are marked."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg stg"), bar = div("bar"), bars = make("svg", { viewBox: "0 0 740 128" }), say = div("say"), code = div("code"), S = model.get("stages"), Y = { mem: C.mem, jump: C.jump, calc: C.calc };
      const [bs, show] = choice(model, "at", S.map((s, i) => [i, `${i}. ${s.name}`])); bar.append(...bs); box.append(bar, bars, say, code); el.append(box);
      const draw = () => { show(); const i = model.get("at"), s = S[i], old = i ? new Set(S[i - 1].text.split("\n")) : null; say.innerHTML = s.say; bars.replaceChildren();
        const max = Math.max(...S.map(x => x.per.mem + x.per.jump + x.per.calc)); S.forEach((x, k) => { let at = 150; const y = 4 + k * 20; bars.append(make("text", { x: 144, y: y + 12, "text-anchor": "end", class: k === i ? "on" : "" }, x.name)); for (const c of ["mem", "jump", "calc"]) { const w = x.per[c] / max * 480; if (w) bars.append(make("rect", { x: at, y, width: Math.max(0, w - 1), height: 15, fill: Y[c], "fill-opacity": k === i ? 1 : .35 })); at += w; } bars.append(make("text", { x: at + 6, y: y + 12, class: k === i ? "on" : "" }, (x.per.mem + x.per.jump + x.per.calc).toFixed(k === S.length - 1 ? 2 : 0))); });
        code.replaceChildren(...s.text.split("\n").map(t => { const d = irLine(t); if (old && t.trim() && !old.has(t)) d.classList.add("new"); return d; })); };
      return listen(model, ["at"], draw);
    } };
    """
    )
    _css = (
        BASE_CSS
        + """
    .stg svg { width: 100%; max-width: 740px; display: block; } .stg svg text { font-size: 12px; fill: light-dark(#59606b, #a9b0ba); } .stg svg text.on { font-weight: 700; fill: light-dark(#1f2328, #e6e6e6); }
    .stg .new { background: #2f7fe026; border-left-color: #2f7fe0; } .stg .say { min-height: 4.4em; }
    """
    )
    stages = traitlets.List().tag(sync=True)
    at = traitlets.Int(1).tag(sync=True)


@app.function(hide_code=True)
def challenge(code):
    """Which goals does the reader's code reach?"""
    plain = tinyclang.compile_cpp(code)
    named = [tinyclang.promote(f) for f in tinyclang.compile_cpp(code)]
    ops = [i.op for f in plain for i in f.all()]
    back = 0
    for f in plain:
        for k, b in enumerate(f.blocks):
            back += sum(1 for i in b.code if i.op == "br" for a in i.args if a in f.blocks[: k + 1])
    phis = max((sum(i.op == "phi" for i in b.code) for f in named for b in f.blocks), default=0)
    return [
        ["Make Clang write <code>udiv</code>.", "udiv" in ops],
        ["Get two jumps that go back up: a loop inside a loop.", back >= 2],
        [
            "Use an <code>if</code>-like choice that needs no jump: get a <code>select</code>.",
            "select" in ops,
        ],
        [
            "Turn boxes into names, and have a block that starts with 3 <code>phi</code>s.",
            phis >= 3,
        ],
    ]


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


@app.cell(hide_code=True)
def _():
    mo.md("""
    # LLVM IR: the language between C++ and the processor

    Clang doesn't turn C++ into machine code directly. It first writes a second program, in a small and very regular language called **LLVM IR** (intermediate representation). Here you watch it being written, learn to read it, and see how each instruction gets chosen.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. One small<br/>language"] -->|"who<br/>writes it?"| B["2. Clang walks<br/>the tree"]
        B -->|"IR has no loops,<br/>so"| C["3. Blocks and<br/>jumps"]
        C -->|"right shape,<br/>which instruction?"| D["4. Types<br/>decide"]
        D -->|"correct,<br/>but slow"| E["5. Boxes become<br/>names"]
        E -->|"now you<br/>write it"| F["Workbench"]
    """)
    return


@app.cell(hide_code=True)
def _():
    size = mo.ui.slider(
        0, 255, 1, value=248, label="the 8 bits, as a plain number", show_value=True
    )
    return (size,)


@app.cell(hide_code=True)
def _(size):
    _n = size.value
    _bits = f"{_n:08b}"
    _signed = _n - 256 if _n > 127 else _n
    _worth = [-128, 64, 32, 16, 8, 4, 2, 1]
    _sum = (
        " + ".join(
            f"({w})" if w < 0 else str(w) for w, b in zip(_worth, _bits, strict=True) if b == "1"
        )
        or "0"
    )
    mo.accordion(
        {
            "Optional refresher: C++ in one minute": mo.md("""
    | You see | It means |
    | :--- | :--- |
    | `int sum = 0;` | a new variable for a whole number with 32 bits; statements end with `;` |
    | `int price(int kilos) { … }` | a function that takes one `int` and returns one |
    | `if (kilos > 10) return 5;` | do the next statement only if the test is true |
    | `for (int i = 0; i < n; i++) { … }` | repeat the braces for i = 0, 1, … up to n − 1 |
    | `sum += x;` and `i++;` | short for `sum = sum + x;` and `i = i + 1;` |
    | `int* p`, then `p[2]` | `p` holds the address of a row of numbers; take number 2, counted from 0 |
    | `const` | this may be read, but not changed |
    | `a ? b : c` | `b` if `a` is true, otherwise `c` |
    | `a && b`, <code>a &#124;&#124; b</code> | and, or. The right side is skipped if the left one settles it |

    Types: `bool` (true or false), `char` (8 bits), `int` and `unsigned` (32 bits, with and without negative numbers), `long` (64 bits on Linux and macOS), `double` (with a fraction).
    """),
            "Optional refresher: bits and negative numbers": mo.vstack(
                [
                    mo.md(
                        "Eight bits are worth 128, 64, 32, 16, 8, 4, 2 and 1. **To allow negative numbers, the first one counts as −128 instead.** The bits stay the same; only the reading changes."
                    ),
                    size,
                    mo.md(
                        f"`{_bits}` without a sign: **{_n}**. With a sign: {_sum} = **{_signed}**."
                    ),
                ]
            ),
            "Optional refresher: memory and addresses": mo.vstack(
                [
                    mo.md(
                        "Memory is a long street of bytes, and each byte has a number, its **address**. An `int` fills 4 bytes, so the numbers of a row stand 4 apart: number *i* is at *start + 4 · i*."
                    ),
                    mo.mermaid("""
    graph LR
        P["p = 1000"] --> A["1000: p[0]"] --- B["1004: p[1]"] --- C["1008: p[2]"]
    """),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. One small language in the middle

    A parcel shop charges 3 per kilo above 10 kilos, and otherwise 20 plus the weight. This is its `price` function in IR, exactly as Clang writes it. **Switch through the parts.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.hstack(
        [
            mo.md(
                "```cpp\nint price(int kilos) {\n    if (kilos > 10)\n        return kilos * 3;\n    return kilos + 20;\n}\n```"
            ),
            mo.ui.anywidget(Parts(text=re.sub(r" +;", " ;", tinyclang.show(PRICE)))),
        ],
        widths=[2, 5],
        wrap=True,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Why a language in between? Because everybody can share it. Here are the same rules in three languages, each through its own compiler, optimized. **Compare the middle lines:**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "C++ (Clang 23)": mo.md("""
    ```llvm
    define dso_local noundef range(i32 -2147483628, -2147483648) i32 @_Z5pricei(i32 noundef %kilos) local_unnamed_addr #0 {
    entry:
      %cmp = icmp sgt i32 %kilos, 10
      %mul = mul nuw nsw i32 %kilos, 3
      %add = add nsw i32 %kilos, 20
      %retval.0 = select i1 %cmp, i32 %mul, i32 %add
      ret i32 %retval.0
    }
    ```
    """),
            "Rust (rustc 1.101)": mo.md("""
    ```rust
    pub fn price(kilos: i32) -> i32 { if kilos > 10 { kilos * 3 } else { kilos + 20 } }
    ```
    ```llvm
    define noundef i32 @price(i32 noundef %kilos) unnamed_addr #0 {
    start:
      %_2 = icmp sgt i32 %kilos, 10
      %0 = mul i32 %kilos, 3
      %1 = add nsw i32 %kilos, 20
      %_0.sroa.0.0 = select i1 %_2, i32 %0, i32 %1
      ret i32 %_0.sroa.0.0
    }
    ```
    """),
            "Swift (6.4)": mo.md("""
    ```swift
    public func price(_ kilos: Int32) -> Int32 { if kilos > 10 { return kilos &* 3 }; return kilos &+ 20 }
    ```
    ```llvm
    define swiftcc i32 @"$s4shop5priceys5Int32VADF"(i32 %0) #0 {
    entry:
      %1 = icmp sgt i32 %0, 10
      %2 = add i32 %0, 20
      %3 = mul i32 %0, 3
      %4 = select i1 %1, i32 %3, i32 %2
      ret i32 %4
    }
    ```
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    One compare, one multiplication, one addition, one choice (`select`). Even `price`'s promises differ by language: C++ says `mul nsw`, while Rust's finished programs may wrap around, so its multiplication carries no such promise. (Swift stops at an overflow, unless you write `&*` and `&+` as here.)

    | Feature of IR | Why it helps |
    | :--- | :--- |
    | few, simple instructions, with types | each improvement is written once, for all languages |
    | every name gets its value in one place | “where does this come from?” has one answer |
    | as many names as you like | nobody needs to think about the processor's few registers yet |
    | promises such as `nsw` | facts from C++ survive after the C++ is gone |
    | the same as text, as a file and in memory | you can read, save and edit any step in between |

    It is **not** a universal program file, though. `long` is already `i64` for Linux but `i32` for Windows, so IR is written for one kind of machine.

    ## 2. Clang walks the tree

    Who writes these lines? Clang reads the text into a tree, checks it, and walks through it once. Each piece of C++ writes a few lines, parts first. **Click into the C++, or on a line of IR. Then watch it being written.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Translate(EXAMPLES, lit="sum += price(parcels[i])"))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The page runs a tiny Clang written for this lesson. For the C++ it knows, it writes the same lines as the real one (Clang 23, `-O0`, Linux on x86, with names kept). Three habits explain most of what you see:

    | Habit | In the example |
    | :--- | :--- |
    | **A box for every variable** | `alloca` at the top, then `load` before each use and `store` after each change. Clang doesn't try to be clever here |
    | **Parts first** | for `sum += price(parcels[i])`: work out the index, the address, the weight, the price, and only then add |
    | **Nothing silent** | C++ widens `i` to 64 bits without telling you. In IR it is a line: `sext`, sign-extend |

    **An address is just arithmetic.** `getelementptr` has a frightening name, but it only computes *start + index × size*. It never reads memory: the `load` after it does.

    ## 3. A tree has loops, IR only has jumps

    `if`, `for` and `while` disappear. What is left are blocks and arrows between them, and an arrow back up is a loop. **Run it, and watch the orange boxes and green names.** You can change the numbers, or the code.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Translate(RUNS, mode="run", start=24))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Orange boxes are memory, dotted green ones are names. Notice that `%0` gets a new value in each round: “one place” means one line of the text, not one moment in time.

    | C++ | Shape in IR |
    | :--- | :--- |
    | `if (test) A` | `if.then` with A, then `if.end`. The test jumps to one of them |
    | `for (start; test; step) body` | `for.cond` asks, `for.body` works, `for.inc` counts and jumps back up |
    | `while (test) body` | the same without `for.inc` |
    | `do body while (test)` | the question comes last, so the body runs at least once |
    | `break`, `continue` | one `br`: to the end, or to the next round |
    | `a && b` | a jump around `b`, because C++ promises not to look at `b` if `a` is false |
    | several `return`s | each stores its answer and jumps to one last block, `return` |
    | a call | `call`; the called function gets boxes of its own |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: these jumps do compute the bill.** The trick is a sentence that is true at every visit to `for.cond`. Let $p_j$ be the price of parcel $j$, and assume $n \\ge 0$ and no overflow."
            ),
            proof(
                [
                    (
                        r"S_i = p_0 + p_1 + \dots + p_{i-1}",
                        "The right total after i parcels. S₀ is an empty sum, so 0.",
                    ),
                    (
                        r"\textbf{claim: } \texttt{sum} = S_i \text{ at } \texttt{for.cond}",
                        "We show it for the first visit, and that each round keeps it.",
                    ),
                    (
                        r"i = 0,\ \texttt{sum} = 0 = S_0",
                        "First visit: entry has just stored two zeros.",
                    ),
                    (
                        r"\texttt{sum}_{\text{new}} = S_i + p_i = S_{i+1}",
                        "for.body adds the price of parcel i, and changes nothing else.",
                    ),
                    (
                        r"i_{\text{new}} = i + 1 \;\Rightarrow\; \texttt{sum} = S_{i_{\text{new}}}",
                        "for.inc counts up and jumps back: the claim holds again.",
                    ),
                    (
                        r"\text{exit: } i = n \;\Rightarrow\; \texttt{sum} = S_n",
                        "i grows by 1 from 0, so the first time i < n fails is at i = n.",
                    ),
                ],
                200,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. Which instruction? The types decide

    The shape is settled, but C++ has one `/` and IR has three divisions. Clang asks a few questions about the types. **Pick an operator and two types.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Choose())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So the sign is not stored in the value: `i32` is just 32 bits. It moved into the *instruction*. **Click the bits** to see why `/` needs two instructions, while `+` needs only one.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Bits())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: one `add` serves both readings.** Take $n$ bits. Let $u$ be their value without a sign, and $s$ the value with one."
            ),
            proof(
                [
                    (
                        r"s = u \ \text{ or } \ s = u - 2^n",
                        "The first bit counts as −2ⁿ⁻¹ instead of +2ⁿ⁻¹: a difference of 2ⁿ, or none.",
                    ),
                    (r"s_a + s_b = u_a + u_b - k \cdot 2^n", "Add two of them: k is 0, 1 or 2."),
                    (
                        r"s_a \, s_b = u_a \, u_b - m \cdot 2^n",
                        "Multiply out: every other part contains 2ⁿ, so m is a whole number.",
                    ),
                    (
                        r"\text{keep } n \text{ bits} = \text{drop multiples of } 2^n",
                        "The processor only keeps the lowest n bits.",
                    ),
                    (
                        r"\text{same bits for } +,\ -,\ \times",
                        "Both readings differ by dropped multiples only. − works like +.",
                    ),
                    (
                        r"\frac{-8}{2} = -4 \ \text{ but } \ \frac{248}{2} = 124",
                        "Division fails: the same 8 bits, and −4 is 11111100, 124 is 01111100.",
                    ),
                ],
                200,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The same way of choosing goes beyond arithmetic. All of these are decided by rules like the ones above, one piece of the tree at a time:

    | Clang sees | It asks | It writes |
    | :--- | :--- | :--- |
    | `2 * 3 + x` | are both sides plain numbers? | `6` directly, no `mul` |
    | `if (false) …` | is the answer already known? | nothing at all |
    | `t ? 1 : 2` | are both sides plain numbers? | `select`: no jump |
    | `t ? f(x) : y` | could a side do something? | two blocks, and a `phi` to pick the value |
    | `x * y + z` with `double` | is it one expression? | `llvm.fmuladd`: the processor may do it in one step |
    | `bool b = …` | does it go to memory? | `zext` to `i8`, because memory has no single bits |
    | code after `return` | can anybody get here? | nothing, except the boxes |

    ### Your turn: be Clang

    Complete `pick`, which gets an operator and the winning type, and returns the instruction. One case is missing, and one is wrong.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def pick(op, type):
            # type is "int", "unsigned", "long" or "double"
            if type == "double":
                return {"+": "fadd", "*": "fmul", "/": "fdiv"}[op]
            if op == "/":
                return "sdiv"
            name = {"+": "add", "*": "mul"}[op]
            return name  # signed types also need the promise " nsw"
        """).strip(),
        language="python",
        min_height=170,
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _cases = [(op, t) for op in "+*/" for t in ("int", "unsigned", "long", "double")]
    _want = []
    for _op, _t in _cases:
        _fn = tinyclang.compile_cpp(f"{_t} f({_t} a, {_t} b) {{ return a {_op} b; }}")[0]
        _i = next(i for i in _fn.all() if i.op not in ("alloca", "store", "load", "ret"))
        _want.append(_i.op + _i.flags)
    try:
        _got = run_reader_code(editor.value, "pick", _cases)
        _right = sum(g == w for g, w in zip(_got, _want, strict=True))
        _miss = next(
            ((c, g, w) for c, g, w in zip(_cases, _got, _want, strict=True) if g != w), None
        )
        _text = (
            "**All 12 right.** You choose like Clang does."
            if _miss is None
            else f"**{_right} of 12 right.** For `{_miss[0][1]} a, b; a {_miss[0][0]} b` you say `{_miss[1]}`, but Clang writes `{_miss[2]}`."
        )
        _kind = "success" if _miss is None else "warn"
    except Exception as _error:  # noqa: BLE001
        _text, _kind = f"`{type(_error).__name__}: {_error}`", "danger"
    mo.callout(mo.md(_text), kind=_kind)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md("""
    ```python
    def pick(op, type):
        if type == "double":
            return {"+": "fadd", "*": "fmul", "/": "fdiv"}[op]
        if op == "/":
            return "udiv" if type == "unsigned" else "sdiv"
        name = {"+": "add", "*": "mul"}[op]
        return name if type == "unsigned" else name + " nsw"
    ```
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. Correct but slow: boxes become names

    Clang wrote something true and clumsy: every use of `i` goes through memory. That is on purpose, because a second program, the **optimizer**, is good at removing boxes. **Switch between the two views and run both.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Translate(RUNS, mode="run", toggle=True, names=True, start=12))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Without boxes, who remembers `sum`? In `for.cond` two values can arrive: 0 from `entry`, or the last result from `for.inc`. A **`phi`** picks one, depending on the block we came from. It is how a language where names never change can still have loops.

    A box can go if it is only ever read and written directly. If its address escapes, for example because another function gets it, it must stay a real place in memory.

    That was the first step of many. Below are real results of LLVM's optimizer for `bill`; the bars count the IR instructions run **per parcel** of at most 10 kilos, including the call. Blue marks new or changed lines.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.anywidget(Stages(stages=STAGES)),
            mo.md(
                "<small>Orange: memory. Purple: jumps, calls and phi. Green: calculations. Fewer IR instructions usually means faster, but this is a count, not a time. Extra notes for the optimizer (`!tbaa`, `!llvm.loop`) are left out.</small>"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### What a promise is worth

    Is `x + 1 > x` always true? For Clang it depends on the promise in the `add`, and that came from the type. Real results with `-O2`:

    | C++ | Fresh from Clang | After the optimizer |
    | :--- | :--- | :--- |
    | `bool more(int x) { return x + 1 > x; }` | `add nsw`, `icmp sgt` | `ret i1 true` |
    | the same with `unsigned x` | `add`, `icmp ugt` | `icmp ne i32 %x, -1` |
    | with `int`, but `-fwrapv` (overflow may wrap) | `add`, `icmp sgt` | `icmp ne i32 %x, 2147483647` |
    | `int half(int x) { return x * 2 / 2; }` | `mul nsw`, `sdiv` | `ret i32 %x` |
    | the same with `unsigned x` | `mul`, `udiv` | `and i32 %x, 2147483647` |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: the optimizer may answer “true”.** Write $x \\oplus 1$ for what the machine computes with 32 bits."
            ),
            proof(
                [
                    (
                        r"x \oplus 1 = x + 1 \ \text{ or } \ x + 1 - 2^{32}",
                        "Either the exact result fits, or it wraps around.",
                    ),
                    (
                        r"\texttt{nsw} \;\Rightarrow\; x \oplus 1 = x + 1",
                        "The promise: the second case never happens.",
                    ),
                    (r"x + 1 > x", "True for all exact whole numbers."),
                    (
                        r"\texttt{nsw} \;\Rightarrow\; (x \oplus 1 > x) = \text{true}",
                        "So with the promise, no comparison is needed.",
                    ),
                    (
                        r"x = 2^{32} - 1: \quad x \oplus 1 = 0",
                        "Without a sign there is no promise, and the largest x breaks it: 0 is not above x.",
                    ),
                ],
                200,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **If you break the promise, IR's word for the result is `poison`:** not a wrong number, but “anything goes”. That is why an overflow in C++ can make a test vanish. `-fsanitize=undefined` makes Clang write an extra check instead of trusting you.

    ## Putting it together: the workbench

    Change the code and reach all four goals. The last one is about both views.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Translate(BENCH, toggle=True, goals=True))
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Hint": mo.md(
                "Which type has no sign? What do both sides of `? :` need to be? And a `phi` appears for every variable that changes inside a loop."
            ),
            "One solution": mo.md("""
    ```cpp
    int shop(int n, unsigned total) {
        int sum = 0;
        int most = 0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < i; j++)
                sum += j > 2 ? 5 : 7;
            most = most + sum;
        }
        return most + total / 3;
    }
    ```
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Do it at home

    | Command | What you get |
    | :--- | :--- |
    | `clang++ -S -emit-llvm -O0 -fno-discard-value-names shop.cpp` | `shop.ll`, the IR as Clang first writes it, with readable names |
    | `clang++ -S -emit-llvm -O2 shop.cpp` | the IR after the optimizer |
    | `clang++ -O2 -c -mllvm -print-changed shop.cpp` | every step in between that changed something |
    | `clang++ -O2 -c -Rpass=inline shop.cpp` | which calls were replaced, with cost and limit |
    | `opt -S -passes=mem2reg in.ll` | just one step (first remove the word `optnone` from the file) |
    | `lli main.ll` | run IR directly, if it has a `main` |

    The tiny Clang of this page is one Python file without any packages: C++ to IR, boxes to names, and a machine that runs it.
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
    from tinyclang import Machine, Writer, compile_cpp, promote

    code = "int twice(int x) { int y = x; y += x; return y; }"
    functions = compile_cpp(code)
    print(Writer(functions[0]).text())            # like clang++ -O0

    print(Writer(promote(functions[0])).text())   # without boxes
    print(Machine(functions).call("twice", [21]))  # 42
    ```
    """),
                    "a + b": mo.md(f"```python\n{part('    def get_math', '    def fuse')}\n```"),
                    "for": mo.md(f"```python\n{part('    def do_for', '    def do_break')}\n```"),
                    "a[i]": mo.md(
                        f"```python\n{part('    def element', '    def get_number')}\n```"
                    ),
                }
            ),
            mo.download(TINYCLANG.encode(), filename="tinyclang.py", label="Download tinyclang.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Check yourself

    Drag each piece of C++ to the IR it leaves behind.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What does Clang write?",
            left=[
                "int x;",
                "a / b, both unsigned",
                "using i, an int, as an index",
                "the end of a loop's round",
                "&parcels[i]",
                "x + 1, x an int",
            ],
            right=[
                "getelementptr, without a load",
                "br to a block higher up",
                "alloca i32",
                "add nsw",
                "udiv",
                "sext to i64",
            ],
            correct_matches={0: 2, 1: 4, 2: 5, 3: 1, 4: 0, 5: 3},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** classes, exceptions, notes for debuggers, and the way from IR to machine code. The [compiler lesson](inside_a_compiler.html) shows the whole chain, including checks for unsafe code.

    **Sources:** the [LLVM language reference](https://llvm.org/docs/LangRef.html), its [guide to getelementptr](https://llvm.org/docs/GetElementPtr.html), Clang's [CodeGen source](https://github.com/llvm/llvm-project/tree/main/clang/lib/CodeGen) and the [Kaleidoscope tutorial](https://llvm.org/docs/tutorial/MyFirstLanguageFrontend/index.html), where you build such a translator in C++. All IR here was made with Clang 23.1.8, rustc 1.101 and Swift 6.4.
    """)
    return


if __name__ == "__main__":
    app.run()
