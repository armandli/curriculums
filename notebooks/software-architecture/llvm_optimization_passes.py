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
# title = "How LLVM optimizes: the algorithms behind -O2"
# summary = "Step through the algorithms that remove waste from LLVM IR, from dominators to value numbers and loop formulas, build your own -O2, and flip measured switches to see what each pass is worth."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="LLVM optimization passes")

with app.setup:
    import ast
    import json
    import math
    import re
    import sys
    import types
    from difflib import SequenceMatcher
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: orange = memory, purple = jumps and what varies, green = calculations and what is known,
    # blue = what you picked or what is new, red = broken or removed.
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


    class Poison:
        """The result of a broken promise. It does no harm until something depends on it."""

        def __init__(self, why):
            self.why = why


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
            peek = lambda v: ({"null": 0, "undef": Poison("This uses a value that was never set: undefined behaviour.")}.get(v.value, v.value)) if isinstance(v, Const) else values[v]

            def get(v):
                v = peek(v)
                if isinstance(v, Poison):
                    raise Trap(v.why)
                return v

            block, came = fn.blocks[0], None
            while True:
                fresh = {i: peek(i.args[i.args.index(came) - 1]) for i in block.code if i.op == "phi"}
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
                        out = self.compute(i, [peek(a) for a in i.args])
                    values[i] = out
                    self.trace.append((fn, block, i, out, note, depth))
                came, block = block, to


        def compute(self, i, a):
            """Like compute, but a broken promise only matters once its result is needed."""
            bad = next((x for x in (a[:1] if i.op == "select" else a) if isinstance(x, Poison)), None)
            if bad:
                if i.op in ("sdiv", "udiv", "srem", "urem") and isinstance(a[1], Poison):
                    raise Trap(bad.why)
                return bad
            try:
                return compute(i, a)
            except Trap as trap:
                if i.op in ("sdiv", "udiv", "srem", "urem"):
                    raise
                return Poison(str(trap))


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
            raise Trap(f"{x} {dict(add='+', sub='−', mul='×').get(op, op)} {y} doesn't fit into {t}. The promise nsw is broken: undefined behaviour.")
        return wrap(exact, t)


    if __name__ == "__main__":
        import sys

        print(show(open(sys.argv[1]).read()))
    '''
    TINYCLANG = dedent(TINYCLANG).strip() + "\n"
    tinyclang = types.ModuleType("tinyclang")
    exec(compile(TINYCLANG, "tinyclang.py", "exec"), tinyclang.__dict__)  # noqa: S102
    sys.modules["tinyclang"] = tinyclang  # tinyopt imports it

    TINYOPT = r'''
    """tinyopt: LLVM's classic IR passes, small enough to read. Works on the IR of tinyclang.py.

        from tinyclang import compile_cpp, Writer
        from tinyopt import optimize
        print(Writer(optimize(compile_cpp(text), ["names", "constants", "numbers"])[-1]).text())

    Every pass takes a Function, changes it, and returns a list of (instruction or block, what happened).
    """

    from tinyclang import WIDTH, Block, Const, Function, Instr, Machine, Trap, compute, promote, wrap

    PURE = {"add", "sub", "mul", "and", "or", "xor", "shl", "ashr", "lshr", "icmp", "fcmp", "fadd", "fsub", "fmul", "fdiv", "fneg"}
    PURE |= {"zext", "sext", "trunc", "sitofp", "uitofp", "fptosi", "fptoui", "ptrtoint", "getelementptr", "select"}
    SWAPS = {"add", "mul", "and", "or", "xor", "fadd", "fmul"}
    DIVIDES = {"sdiv", "udiv", "srem", "urem"}


    # ---------------------------------------------------------------- helpers
    def ways_out(block):
        return list(dict.fromkeys(a for a in block.code[-1].args if isinstance(a, Block)))


    def ways_in(fn):
        came = {b: [] for b in fn.blocks}
        for b in fn.blocks:
            for to in ways_out(b):
                came[to].append(b)
        return came


    def replace(fn, old, new):
        for i in fn.all():
            i.args = [new if a is old else a for a in i.args]


    def drop_way(block, came):
        """The jump from came to block is gone, so its phis lose that line."""
        for i in block.code:
            if i.op == "phi" and came in i.args:
                k = i.args.index(came)
                del i.args[k - 1 : k + 1]


    def drop_unreachable(fn):
        reach, todo = {fn.blocks[0]}, [fn.blocks[0]]
        while todo:
            for to in ways_out(todo.pop()):
                if to not in reach:
                    reach.add(to)
                    todo.append(to)
        for b in fn.blocks:
            if b not in reach:
                for to in ways_out(b):
                    drop_way(to, b)
        gone = [b for b in fn.blocks if b not in reach]
        fn.blocks = [b for b in fn.blocks if b in reach]
        return gone


    def fold(i, values):
        """The result of an instruction whose inputs are known, or None if it must not be worked out early."""
        if i.op not in PURE | DIVIDES or i.type == "ptr" or None in values:
            return None
        try:
            return Const(i.type, compute(i, values))
        except (Trap, OverflowError, ValueError):
            return None


    def same(a, b):
        return a is b or (isinstance(a, Const) and isinstance(b, Const) and a.type == b.type and a.text() == b.text())


    # ---------------------------------------------------------------- who must come first
    def dominator_tree(fn):
        """Each block's closest block that every path to it must pass (Cooper, Harvey and Kennedy)."""
        order, seen = [], set()

        def visit(b):
            seen.add(b)
            for to in ways_out(b):
                if to not in seen:
                    visit(to)
            order.append(b)

        visit(fn.blocks[0])
        rank = {b: k for k, b in enumerate(order)}
        came, above = ways_in(fn), {fn.blocks[0]: fn.blocks[0]}
        changed = True
        while changed:
            changed = False
            for b in reversed(order[:-1]):
                new = None
                for p in came[b]:
                    if p in above:
                        if new is None:
                            new = p
                        while new is not p:  # climb until both paths meet
                            if rank[new] < rank[p]:
                                new = above[new]
                            else:
                                p = above[p]
                if above.get(b) is not new:
                    above[b], changed = new, True
        above[fn.blocks[0]] = None
        return above


    def dominates(above, a, b):
        while b is not None and b is not a:
            b = above[b]
        return b is a


    def frontier(fn, above):
        """Where each block's reach ends: the first blocks that can also be entered without passing it."""
        edge = {b: [] for b in fn.blocks}
        for b, came in ways_in(fn).items():
            if len(came) > 1 or b is fn.blocks[0]:
                for p in came:
                    while p is not above[b]:
                        if b not in edge[p]:
                            edge[p].append(b)
                        p = above[p]
        return edge


    # ---------------------------------------------------------------- 1. names (SROA, mem2reg)
    def names(fn):
        boxes = [(i, "this box became a name") for i in fn.all() if i.op == "alloca"]
        promote(fn)
        left = set(fn.all())
        return [b for b in boxes if b[0] not in left]


    # ---------------------------------------------------------------- 2. constants (SCCP)
    UNKNOWN, VARIES = "unknown", "varies"


    def solve_constants(fn, watch=None, optimistic=True):
        """What is every value? Start by believing nothing runs, and take back only what is disproved."""
        fact = {i: UNKNOWN for i in fn.all()} if optimistic else {}
        runs, edges = set(), set()
        blocks, todo = [fn.blocks[0]], []
        if not optimistic:  # the careful way: every jump may happen, and a loop's phi can't be known
            edges = {(b, to) for b in fn.blocks for to in ways_out(b)}
            fact = {i: VARIES if i.op == "phi" else UNKNOWN for i in fn.all()}
            blocks = list(reversed(fn.blocks))
        users = {}
        for b in fn.blocks:
            for i in b.code:
                for a in i.args:
                    users.setdefault(a, []).append((b, i))

        def get(v):
            return v if isinstance(v, Const) and v.value != "undef" else UNKNOWN if isinstance(v, Const) else fact.get(v, VARIES)

        def go(b, to):
            if (b, to) not in edges:
                edges.add((b, to))
                if to in runs:
                    todo.extend((to, i) for i in to.code if i.op == "phi")
                else:
                    blocks.append(to)

        def visit(b, i):
            old = fact[i]
            if i.op == "phi":
                new = UNKNOWN
                for v, p in zip(i.args[::2], i.args[1::2]):
                    if (p, b) in edges and get(v) != UNKNOWN:
                        new = get(v) if new == UNKNOWN or (new != VARIES and get(v) != VARIES and same(new, get(v))) else VARIES
                if not optimistic:
                    new = VARIES
            elif i.op == "br":
                test = get(i.args[0]) if len(i.args) == 3 else None
                if test is None:
                    go(b, i.args[0])
                elif test == VARIES:
                    go(b, i.args[1])
                    go(b, i.args[2])
                elif test != UNKNOWN:
                    go(b, i.args[1 if test.value else 2])
                new = old
            elif i.op in PURE | DIVIDES:
                inputs = [get(a) for a in i.args]
                if i.op == "mul" and any(isinstance(x, Const) and x.value == 0 for x in inputs):
                    new = Const(i.type, 0)  # 0 times anything
                elif VARIES in inputs:
                    new = VARIES
                elif UNKNOWN in inputs:
                    new = UNKNOWN
                else:
                    new = fold(i, [x.value for x in inputs]) or VARIES
            else:
                new = VARIES if i.type != "void" else old
            if old == VARIES or (old != UNKNOWN and new != VARIES):
                new = old  # facts only ever sink: unknown, constant, varies
            fact[i] = new
            if new is not old:
                todo.extend(users.get(i, []))
            if watch:
                watch(b, i, old, new, fact, edges, todo, blocks)

        while blocks or todo:
            if todo:
                b, i = todo.pop()
                if b in runs:
                    visit(b, i)
            else:
                b = blocks.pop()
                if b not in runs:
                    runs.add(b)
                    for i in b.code:
                        visit(b, i)
        return fact, runs, edges


    def constants(fn):
        fact, runs, edges = solve_constants(fn)
        log = []
        for b in list(fn.blocks):
            for i in list(b.code):
                if isinstance(fact.get(i), Const) and i.type != "void":
                    log.append((i, f"always {fact[i].text()}"))
                    replace(fn, i, fact[i])
                    b.code.remove(i)
            end = b.code[-1]
            if b in runs and end.op == "br" and len(end.args) == 3 and len(open_ := [to for to in ways_out(b) if (b, to) in edges]) == 1:
                for to in ways_out(b):
                    if to is not open_[0]:
                        drop_way(to, b)
                log.append((end, f"always goes to {open_[0].name}"))
                end.args = open_
        log += [(b, "never runs") for b in drop_unreachable(fn)]
        return log


    # ---------------------------------------------------------------- 3. patterns (InstCombine)
    def simpler(i):
        """An older value or a constant that equals this instruction, a changed instruction, or None."""
        a = i.args
        if i.op in SWAPS | {"icmp"} and isinstance(a[0], Const) and not isinstance(a[1], Const) and i.op[0] != "f":
            i.args = [a[1], a[0]]  # constants go to the right, so there is only one spelling
            if i.op == "icmp":
                i.test = i.test.translate(str.maketrans("lg", "gl"))
            return i, "the constant goes to the right"
        if i.op == "phi":
            kinds = [v for v in a[::2] if v is not i]
            if kinds and all(same(v, kinds[0]) for v in kinds) and getattr(kinds[0], "value", 0) != "undef":
                return kinds[0], "every way brings the same value"
            return None
        if i.op == "select" and same(a[1], a[2]):
            return a[1], "both answers are the same"
        if all(isinstance(x, Const) for x in a) and (c := fold(i, [x.value for x in a if x.value != "undef"] if all(x.value != "undef" for x in a) else [None])):
            return c, "all inputs are known"
        if len(a) != 2 or i.type[0] != "i" or i.op == "icmp" and not isinstance(a[1], Const):
            return None
        k = a[1].value if isinstance(a[1], Const) else None
        x = a[0]
        if k == 0 and i.op in ("add", "sub", "or", "xor", "shl", "ashr", "lshr") or k == 1 and i.op in ("mul", "sdiv", "udiv"):
            return x, f"{i.op} {k} changes nothing"
        if k == 0 and i.op in ("mul", "and"):
            return Const(i.type, 0), f"{i.op} 0 is always 0"
        if i.op in ("sub", "xor") and same(x, a[1]):
            return Const(i.type, 0), "a value minus itself"
        if i.op == "icmp" and k == 0 and i.test in ("ne", "eq") and isinstance(x, Instr) and x.op == "zext" and x.args[0].type == "i1" and i.test == "ne":
            return x.args[0], "a yes or no, widened and tested again"
        if i.op == "mul" and k and k > 1 and k & (k - 1) == 0:
            n = k.bit_length() - 1
            i.op, i.args = "shl", [x, Const(i.type, n)]
            if n == 8 * WIDTH[i.type] - 1:
                i.flags = ""
            return i, f"times {k} is a shift by {n}"
        if i.op == "add" and i.args[0] is i.args[1]:
            i.op, i.args = "shl", [x, Const(i.type, 1)]
            return i, "x + x is a shift by 1"
        if i.op == "add" and k is not None and isinstance(x, Instr) and x.op == "add" and isinstance(x.args[1], Const):
            i.args = [x.args[0], Const(i.type, wrap(x.args[1].value + k, i.type))]
            i.flags = ""  # the sum of the constants may overflow where the steps did not
            return i, "two additions of constants are one"
        return None


    def patterns(fn):
        log, todo = [], list(reversed(fn.all()))
        while todo:
            i = todo.pop()
            b = next((b for b in fn.blocks if i in b.code), None)
            found = simpler(i) if b else None
            if found:
                log.append((i, found[1]))
                todo += fn.users(i)
                if found[0] is i:
                    todo.append(i)
                else:
                    replace(fn, i, found[0])
                    b.code.remove(i)
        return log


    # ---------------------------------------------------------------- 4. numbers (EarlyCSE, GVN)
    def key(i, number):
        """Two instructions with the same key compute the same value."""
        parts = [number(a) for a in i.args]
        if i.op in SWAPS:
            parts.sort()
        return (i.op, i.type, i.test, i.of, *parts)


    def harmless(f):
        """A function that never touches memory gives equal results for equal inputs."""
        return not isinstance(f, str) and getattr(f, "harmless", False)


    def numbers(fn, watch=None):
        above, log = dominator_tree(fn), []
        came = ways_in(fn)
        ids, facts = {}, {}
        age = [0]

        def number(v):
            name = (v.type, v.text()) if isinstance(v, Const) else v
            return ids.setdefault(name, len(ids) + 1)

        def walk(b, table, memory):
            table = dict(table)
            if len(came[b]) != 1:  # something else may have written to memory on the way
                age[0] += 1
                memory = age[0]
            for i in list(b.code):
                k = old = None
                if i.op in PURE | DIVIDES or i.op == "call" and (isinstance(i.fn, str) or harmless(i.fn)) and i.type != "void":
                    k = (*key(i, number), i.fn)
                elif i.op == "load":
                    k = ("load", i.type, number(i.args[0]), "memory", memory)
                elif i.op in ("store", "call"):
                    age[0] += 1
                    memory = age[0]
                if k:
                    old = table.get(k)
                    if old:
                        if old.op not in ("load", "call") and old.flags != i.flags:
                            old.flags = " nsw" if "nsw" in old.flags and "nsw" in i.flags else ""
                            if old.op == "getelementptr":
                                old.flags = " inbounds" if old.type == "ptr" else old.flags
                        ids[i] = ids[old]
                        log.append((i, f"the same as {old.name or 'an earlier value'}"))
                    else:
                        table[k] = i
                        number(i)
                elif i.type != "void":
                    number(i)
                if i.op == "store":  # right after a write, a read gives what was written
                    w = i.args[0]
                    if isinstance(w, Instr):
                        table["load", w.type, number(i.args[1]), "memory", memory] = w
                if watch:
                    watch(b, i, k, old, table, ids, memory)
                if old:
                    facts[i] = old
            for c in fn.blocks:
                if above[c] is b:
                    walk(c, table, memory if came[c] == [b] else None)

        walk(fn.blocks[0], {}, 0)
        if watch:
            return log
        for i, old in facts.items():
            while old in facts:
                old = facts[old]
            replace(fn, i, old)
        for b in fn.blocks:
            b.code = [i for i in b.code if i not in facts]
        return log


    # ---------------------------------------------------------------- 5. hoist (LICM)
    def loops(fn, above):
        """(header, all blocks) of every loop, inner loops first. A loop is a jump back to a block that dominates it."""
        found, came = {}, ways_in(fn)
        for b in fn.blocks:
            for to in ways_out(b):
                if dominates(above, to, b):
                    body, todo = found.setdefault(to, {to}), [b]
                    while todo:
                        x = todo.pop()
                        if x not in body:
                            body.add(x)
                            todo += came[x]
        return sorted(found.items(), key=lambda f: len(f[1]))


    def may_hoist(i, body, always, inside):
        """(allowed, reason). inside tells whether a value is made in the loop."""
        if i.op == "phi":
            return False, "a phi changes from round to round"
        if i.ends:
            return False, "the jump belongs here"
        if i.op in ("store", "alloca"):
            return False, "it changes memory, in every round"
        moving = [a for a in i.args if inside(a)]
        if moving:
            return False, f"it needs {moving[0].name or 'a loaded value'}, which is made in the loop"
        writes = [j for b in body for j in b.code if j.op == "store" or j.op == "call" and not isinstance(j.fn, str) and not harmless(j.fn)]
        if i.op == "load" and writes:
            return False, "something in the loop may write to that address"
        if i.op == "load" and not always:
            return False, "with 0 rounds this would never be read, and the address may be bad"
        if i.op == "call" and not (isinstance(i.fn, str) or harmless(i.fn) and always):
            return False, "the call may do more than compute, or not run at all"
        if i.op in DIVIDES and not always and not (isinstance(i.args[1], Const) and i.args[1].value not in (0, -1)):
            return False, "with 0 rounds nobody divides, so an early division by 0 would be a new crash"
        return True, "all inputs come from outside: once is enough"


    def hoist(fn, watch=None):
        log, above = [], dominator_tree(fn)
        for head, body in loops(fn, above):
            came = [p for p in ways_in(fn)[head] if p not in body]
            if len(came) != 1 or len(ways_out(came[0])) != 1:
                continue
            before, moved = came[0], True
            home = {i: b for b in fn.blocks for i in b.code}
            first = next((k for k, i in enumerate(head.code) if i.op == "call"), len(head.code))
            while moved:
                moved = False
                for b in [b for b in fn.blocks if b in body]:
                    for i in list(b.code):
                        # the top of the loop is the only block that runs for certain, even with 0 rounds
                        always = b is head and head.code.index(i) <= first
                        ok, why = may_hoist(i, body, always, lambda v: home.get(v) in body)
                        if ok:
                            b.code.remove(i)
                            before.code.insert(-1, i)
                            home[i] = before
                            log.append((i, "moved out of the loop"))
                            moved = True
                        if watch:
                            watch(b, i, ok, why, body)
        return log


    # ---------------------------------------------------------------- 6. dead (ADCE)
    def dead(fn):
        """Believe everything is useless, except what has an effect. Then follow the inputs of the useful ones."""
        todo = [i for i in fn.all() if i.ends or i.op == "store" or i.op == "call" and not isinstance(i.fn, str) and not harmless(i.fn)]
        live = set(todo)
        while todo:
            for a in todo.pop().args:
                if isinstance(a, Instr) and a not in live:
                    live.add(a)
                    todo.append(a)
        log = [(i, "nobody uses it") for i in fn.all() if i not in live]
        for b in fn.blocks:
            b.code = [i for i in b.code if i in live]
        return log


    # ---------------------------------------------------------------- 7. tidy (SimplifyCFG)
    CHEAP = 2  # LLVM also compares: how much work may run needlessly to save a jump?


    def tidy(fn):
        log = [(b, "nobody can get here") for b in drop_unreachable(fn)]
        changed = True
        while changed:
            changed = False
            came = ways_in(fn)
            for b in fn.blocks:
                end = b.code[-1]
                if end.op != "br":
                    continue
                if len(end.args) == 3 and end.args[1] is end.args[2]:
                    end.args = [end.args[1]]
                to = end.args[0] if len(end.args) == 1 else None
                if to is not None and to is not b and came[to] == [b] and to is not fn.blocks[0]:  # the only way in, from the only way out
                    for i in [i for i in to.code if i.op == "phi"]:
                        replace(fn, i, i.args[0])
                        to.code.remove(i)
                    b.code = b.code[:-1] + to.code
                    for later in ways_out(to):
                        for i in later.code:
                            if i.op == "phi":
                                i.args = [b if a is to else a for a in i.args]
                    fn.blocks.remove(to)
                    log.append((to, f"joined to {b.name}"))
                    changed = True
                    break
                if len(end.args) == 3 and flatten(fn, b, end, came, log):
                    changed = True
                    break
        return log


    def flatten(fn, b, end, came, log):
        """if (t) x = A; else x = B;  becomes  x = select t, A, B  when A and B are cheap and harmless."""
        test, yes, no = end.args
        sides = [s for s in (yes, no) if came[s] == [b] and len(ways_out(s)) == 1]
        meet = {ways_out(s)[0] for s in sides} | {s for s in (yes, no) if s not in sides}
        if not sides or len(meet) != 1:
            return False
        meet = meet.pop()
        if meet is b or meet in sides or set(came[meet]) != ({*sides, b} if len(sides) == 1 else set(sides)):
            return False
        extra = [i for s in sides for i in s.code[:-1]]
        if len(extra) > CHEAP or any(i.op not in PURE for i in extra):
            return False
        b.code = b.code[:-1] + extra
        for i in [i for i in meet.code if i.op == "phi"]:
            way = dict(zip(i.args[1::2], i.args[::2]))
            i.op, i.args = "select", [test, way[yes if yes in sides else b], way[no if no in sides else b]]
        b.code.append(Instr("br", "void", [meet], node=end.node, why=end.why, born=end.born))
        # selects go to b, so that meet has a single way in
        picks = [i for i in meet.code if i.op == "select" and i.args[0] is test and not getattr(i, "placed", False)]
        for i in picks:
            if i in meet.code[: len(picks)]:
                meet.code.remove(i)
                i.placed = True
                b.code.insert(-1, i)
        for s in sides:
            fn.blocks.remove(s)
        log.append((end, "a select instead of a jump"))
        return True


    # ---------------------------------------------------------------- 8. inline (the inliner)
    LIMIT, STEP, CALL = 225, 5, 25  # LLVM's prices at -O2: the limit, one instruction, one call


    def price_of(call):
        size = sum(CALL if i.op == "call" else 0 if i.op in ("phi", "alloca") or i.op == "br" and len(i.args) == 1 else STEP for i in call.fn.ready.all())
        return size - CALL - STEP * len(call.args)


    def inline(fn):
        log = []
        for call in [i for i in fn.all() if i.op == "call" and not isinstance(i.fn, str) and hasattr(i.fn, "ready") and i.fn is not fn.node]:
            cost, body = price_of(call), call.fn.ready
            if cost >= LIMIT or any(i.op == "call" and i.fn is call.fn for i in body.all()):
                log.append((call, f"cost {cost}: not copied"))
                continue
            b = next(b for b in fn.blocks if call in b.code)
            k = b.code.index(call)
            after = Block(fn.unique(f"{call.fn.name}.exit"))
            after.placed, after.node, after.code = True, call.node, b.code[k + 1 :]
            for to in ways_out(after):
                for i in to.code:
                    if i.op == "phi":
                        i.args = [after if a is b else a for a in i.args]
            new = dict(zip(body.params, call.args))
            for old in body.blocks:
                new[old] = Block(fn.unique(f"{old.name}.i"))
                new[old].placed, new[old].node = True, call.node
            for i in body.all():
                new[i] = Instr(i.op, i.type, [], i.name and fn.unique(f"{i.name}.i"), node=call.node, why=i.why, born=i.born, flags=i.flags, align=i.align, of=i.of, fn=i.fn, test=i.test)
            results = []
            for old in body.blocks:
                for i in old.code:
                    i2 = new[i]
                    i2.args = [new.get(a, a) for a in i.args]
                    if i.op == "ret":
                        results += [*i2.args, new[old]]
                        i2.op, i2.args = "br", [after]
                    if i.op == "alloca":
                        fn.blocks[0].code.insert(0, i2)
                    else:
                        new[old].code.append(i2)
            b.code = [*b.code[:k], Instr("br", "void", [new[body.blocks[0]]], node=call.node, why="go into the copied body", born=call.born)]
            at = fn.blocks.index(b) + 1
            fn.blocks[at:at] = [*(new[x] for x in body.blocks), after]
            if call.type != "void":
                out = Instr("phi", call.type, results, fn.unique("result.i"), node=call.node, why="the answer of the copied body", born=call.born) if len(results) > 2 else results[0]
                if isinstance(out, Instr) and out.op == "phi" and len(results) > 2:
                    after.code.insert(0, out)
                replace(fn, call, out)
            log.append((call, f"cost {cost}, below {LIMIT}: copied"))
        return log


    # ---------------------------------------------------------------- all together
    PASSES = {"names": names, "constants": constants, "patterns": patterns, "numbers": numbers, "hoist": hoist, "dead": dead, "tidy": tidy, "inline": inline}


    def optimize(functions, order, watch=None):
        """Run the passes over each function, callees first, as LLVM does. watch sees every step."""
        for fn in functions:
            fn.node.ready = fn
            drop_unreachable(fn)
            for name in order:
                log = PASSES[name](fn)
                if watch:
                    watch(fn, name, log)
            fn.node.harmless = not any(i.op in ("load", "store") or i.op == "call" and not isinstance(i.fn, str) and not harmless(i.fn) for i in fn.all())
        return functions


    def run(functions, name, args, limit=100000):
        """(answer, memory after, counts per kind of instruction). Raises Trap for undefined behaviour."""
        m = Machine(functions, limit)
        given = [m.row(a) if isinstance(a, list) else a for a in args]
        answer = m.call(name, given)
        count = {"mem": 0, "jump": 0, "calc": 0}
        for _, _, i, _, note, _ in m.trace:
            if note != "back":
                count["mem" if i.op in ("load", "store", "alloca") else "jump" if i.op in ("br", "ret", "call", "phi") else "calc"] += 1
        after = [[m.read(at + 4 * k, "i32") for k in range(len(a))] for at, a in zip(given, args) if isinstance(a, list)]
        return answer, after, count
    '''
    TINYOPT = dedent(TINYOPT).strip() + "\n"
    tinyopt = types.ModuleType("tinyopt")
    exec(compile(TINYOPT, "tinyopt.py", "exec"), tinyopt.__dict__)  # noqa: S102

    SHOP = dedent("""
        int price(int kilos) {
            if (kilos > 10)
                return kilos * 3;
            return kilos + 20;
        }

        int bill(const int* parcels, int n, int zone) {
            int sum = 0;
            int weight = 0;
            int factor = 1;
            for (int i = 0; i < n; i++) {
                if (factor != 1)
                    factor = 2;
                weight += parcels[i];
                sum += price(parcels[i]) * factor + zone * zone;
            }
            return sum;
        }
    """).strip()
    KNOWN = {
        "factor": dedent("""
            int bill(int n) {
                int factor = 1;
                int sum = 0;
                for (int i = 0; i < n; i++) {
                    if (factor != 1)
                        factor = 2;
                    sum += factor * 10;
                }
                return sum;
            }
        """).strip(),
        "one way only": dedent("""
            int fee(int kilos) {
                int limit = 4 * 5;
                int extra = 0;
                if (limit > 30)
                    extra = kilos;
                return extra + 7;
            }
        """).strip(),
        "both ways agree": dedent("""
            int fee(int kilos) {
                int price = 0;
                if (kilos > 10)
                    price = 3 + 4;
                else
                    price = 7;
                return price * 2;
            }
        """).strip(),
        "it really varies": dedent("""
            int fee(int n) {
                int price = 1;
                for (int i = 0; i < n; i++) {
                    if (i == 3)
                        price = 2;
                }
                return price;
            }
        """).strip(),
    }
    REPEATS = {
        "two reads": dedent("""
            int total(const int* parcels, int i) {
                int weight = parcels[i];
                int price = parcels[i] * 3;
                return weight + price;
            }
        """).strip(),
        "a write between": dedent("""
            int total(int* parcels, int* last, int i) {
                int weight = parcels[i];
                *last = 5;
                return weight + parcels[i];
            }
        """).strip(),
        "swapped": dedent("""
            int area(int a, int b) {
                return (a + b) * (b + a) - (a - b) * (b - a);
            }
        """).strip(),
        "one spelling": dedent("""
            int area(int x) {
                return (1 + x + 2) * (x + 3) + 8 * x + (x << 3);
            }
        """).strip(),
        "only one branch": dedent("""
            int pick(int a, int b, int t) {
                int r = 0;
                if (t > 0)
                    r = a * b;
                return r + a * b;
            }
        """).strip(),
    }
    MOVES = {
        "zone * zone": dedent("""
            int bill(const int* parcels, int n, int zone) {
                int sum = 0;
                for (int i = 0; i < n; i++)
                    sum += parcels[i] + zone * zone;
                return sum;
            }
        """).strip(),
        "a step at a time": dedent("""
            int bill(int n, int a, int b) {
                int sum = 0;
                for (int i = 0; i < n; i++)
                    sum += (a + b) * (a + b + 1) * i;
                return sum;
            }
        """).strip(),
        "may be overwritten": dedent("""
            void scale(int* out, const int* factor, int n) {
                for (int i = 0; i < n; i++)
                    out[i] = i * *factor;
            }
        """).strip(),
        "divide by 7": dedent("""
            int share(int sum, int n) {
                int all = 0;
                for (int i = 0; i < n; i++)
                    all += sum / 7 + i;
                return all;
            }
        """).strip(),
        "divide by people": dedent("""
            int share(int sum, int people, int n) {
                int all = 0;
                for (int i = 0; i < n; i++)
                    all += sum / people + i;
                return all;
            }
        """).strip(),
    }
    SHAPES = json.loads(
        r"""{"loop with an if": {"h": 404, "back": 70, "at": {"entry": [190, 24], "for.cond": [190, 94], "for.body": [190, 164], "if.then": [280, 234], "if.end": [190, 304], "for.inc": [190, 374], "for.end": [340, 164]}, "jumps": [["entry", "for.cond"], ["for.cond", "for.body"], ["for.cond", "for.end"], ["for.body", "if.then"], ["for.body", "if.end"], ["if.then", "if.end"], ["if.end", "for.inc"], ["for.inc", "for.cond"]], "pick": "if.then", "writes": ["if.then"], "reads": ["for.end"]}, "if and else": {"h": 300, "at": {"entry": [200, 24], "yes": [110, 104], "no": [290, 104], "meet": [200, 184], "end": [200, 264]}, "jumps": [["entry", "yes"], ["entry", "no"], ["yes", "meet"], ["no", "meet"], ["meet", "end"]], "pick": "yes", "writes": ["yes"], "reads": ["end"]}, "loop": {"h": 230, "back": 70, "at": {"entry": [190, 24], "top": [190, 104], "body": [190, 184], "end": [345, 184]}, "jumps": [["entry", "top"], ["top", "body"], ["top", "end"], ["body", "top"]], "pick": "body", "writes": ["body"], "reads": ["end"]}, "early exit": {"h": 390, "back": 70, "at": {"entry": [190, 24], "top": [190, 104], "body": [190, 184], "next": [190, 264], "found": [290, 264], "end": [290, 344]}, "jumps": [["entry", "top"], ["top", "body"], ["top", "end", 440], ["body", "next"], ["body", "found"], ["next", "top"], ["found", "end"]], "pick": "found", "writes": ["found"], "reads": ["end"]}}"""
    )

    # Recorded from opt, LLVM 24.0.0git (1a3ebc5): what bill([4, 12, 7], 3, 2) runs after each pass.
    PIPELINE = [
        {
            "name": "Clang",
            "say": "<b>As Clang wrote it.</b> Every variable is a box in memory. Not one instruction here is wrong, and most are unnecessary.",
            "mem": 92,
            "jump": 28,
            "calc": 43,
            "text": dedent("""
                define i32 @_Z5pricei(i32 %kilos) {
                entry:
                  %retval = alloca i32, align 4
                  %kilos.addr = alloca i32, align 4
                  store i32 %kilos, ptr %kilos.addr, align 4
                  %0 = load i32, ptr %kilos.addr, align 4
                  %cmp = icmp sgt i32 %0, 10
                  br i1 %cmp, label %if.then, label %if.end

                if.then: ; preds = %entry
                  %1 = load i32, ptr %kilos.addr, align 4
                  %mul = mul nsw i32 %1, 3
                  store i32 %mul, ptr %retval, align 4
                  br label %return

                if.end: ; preds = %entry
                  %2 = load i32, ptr %kilos.addr, align 4
                  %add = add nsw i32 %2, 20
                  store i32 %add, ptr %retval, align 4
                  br label %return

                return: ; preds = %if.end, %if.then
                  %3 = load i32, ptr %retval, align 4
                  ret i32 %3
                }

                define i32 @_Z4billPKiii(ptr %parcels, i32 %n, i32 %zone) {
                entry:
                  %parcels.addr = alloca ptr, align 8
                  %n.addr = alloca i32, align 4
                  %zone.addr = alloca i32, align 4
                  %sum = alloca i32, align 4
                  %weight = alloca i32, align 4
                  %factor = alloca i32, align 4
                  %i = alloca i32, align 4
                  store ptr %parcels, ptr %parcels.addr, align 8
                  store i32 %n, ptr %n.addr, align 4
                  store i32 %zone, ptr %zone.addr, align 4
                  store i32 0, ptr %sum, align 4
                  store i32 0, ptr %weight, align 4
                  store i32 1, ptr %factor, align 4
                  store i32 0, ptr %i, align 4
                  br label %for.cond

                for.cond: ; preds = %for.inc, %entry
                  %0 = load i32, ptr %i, align 4
                  %1 = load i32, ptr %n.addr, align 4
                  %cmp = icmp slt i32 %0, %1
                  br i1 %cmp, label %for.body, label %for.cond.cleanup

                for.cond.cleanup: ; preds = %for.cond
                  br label %for.end

                for.body: ; preds = %for.cond
                  %2 = load i32, ptr %factor, align 4
                  %cmp1 = icmp ne i32 %2, 1
                  br i1 %cmp1, label %if.then, label %if.end

                if.then: ; preds = %for.body
                  store i32 2, ptr %factor, align 4
                  br label %if.end

                if.end: ; preds = %if.then, %for.body
                  %3 = load ptr, ptr %parcels.addr, align 8
                  %4 = load i32, ptr %i, align 4
                  %idxprom = sext i32 %4 to i64
                  %arrayidx = getelementptr inbounds i32, ptr %3, i64 %idxprom
                  %5 = load i32, ptr %arrayidx, align 4
                  %6 = load i32, ptr %weight, align 4
                  %add = add nsw i32 %6, %5
                  store i32 %add, ptr %weight, align 4
                  %7 = load ptr, ptr %parcels.addr, align 8
                  %8 = load i32, ptr %i, align 4
                  %idxprom2 = sext i32 %8 to i64
                  %arrayidx3 = getelementptr inbounds i32, ptr %7, i64 %idxprom2
                  %9 = load i32, ptr %arrayidx3, align 4
                  %call = call noundef i32 @_Z5pricei(i32 noundef %9)
                  %10 = load i32, ptr %factor, align 4
                  %mul = mul nsw i32 %call, %10
                  %11 = load i32, ptr %zone.addr, align 4
                  %12 = load i32, ptr %zone.addr, align 4
                  %mul4 = mul nsw i32 %11, %12
                  %add5 = add nsw i32 %mul, %mul4
                  %13 = load i32, ptr %sum, align 4
                  %add6 = add nsw i32 %13, %add5
                  store i32 %add6, ptr %sum, align 4
                  br label %for.inc

                for.inc: ; preds = %if.end
                  %14 = load i32, ptr %i, align 4
                  %inc = add nsw i32 %14, 1
                  store i32 %inc, ptr %i, align 4
                  br label %for.cond

                for.end: ; preds = %for.cond.cleanup
                  %15 = load i32, ptr %sum, align 4
                  ret i32 %15
                }
            """).strip(),
        },
        {
            "name": "SROA",
            "say": "<b>price: its boxes become names.</b> Nobody takes their address away, so every read can use the written value directly.",
            "mem": 71,
            "jump": 31,
            "calc": 43,
            "text": dedent("""
                define i32 @_Z5pricei(i32 %kilos) {
                entry:
                  %cmp = icmp sgt i32 %kilos, 10
                  br i1 %cmp, label %if.then, label %if.end

                if.then: ; preds = %entry
                  %mul = mul nsw i32 %kilos, 3
                  br label %return

                if.end: ; preds = %entry
                  %add = add nsw i32 %kilos, 20
                  br label %return

                return: ; preds = %if.end, %if.then
                  %retval.0 = phi i32 [ %mul, %if.then ], [ %add, %if.end ]
                  ret i32 %retval.0
                }

                define i32 @_Z4billPKiii(ptr %parcels, i32 %n, i32 %zone) {
                entry:
                  %parcels.addr = alloca ptr, align 8
                  %n.addr = alloca i32, align 4
                  %zone.addr = alloca i32, align 4
                  %sum = alloca i32, align 4
                  %weight = alloca i32, align 4
                  %factor = alloca i32, align 4
                  %i = alloca i32, align 4
                  store ptr %parcels, ptr %parcels.addr, align 8
                  store i32 %n, ptr %n.addr, align 4
                  store i32 %zone, ptr %zone.addr, align 4
                  store i32 0, ptr %sum, align 4
                  store i32 0, ptr %weight, align 4
                  store i32 1, ptr %factor, align 4
                  store i32 0, ptr %i, align 4
                  br label %for.cond

                for.cond: ; preds = %for.inc, %entry
                  %0 = load i32, ptr %i, align 4
                  %1 = load i32, ptr %n.addr, align 4
                  %cmp = icmp slt i32 %0, %1
                  br i1 %cmp, label %for.body, label %for.cond.cleanup

                for.cond.cleanup: ; preds = %for.cond
                  br label %for.end

                for.body: ; preds = %for.cond
                  %2 = load i32, ptr %factor, align 4
                  %cmp1 = icmp ne i32 %2, 1
                  br i1 %cmp1, label %if.then, label %if.end

                if.then: ; preds = %for.body
                  store i32 2, ptr %factor, align 4
                  br label %if.end

                if.end: ; preds = %if.then, %for.body
                  %3 = load ptr, ptr %parcels.addr, align 8
                  %4 = load i32, ptr %i, align 4
                  %idxprom = sext i32 %4 to i64
                  %arrayidx = getelementptr inbounds i32, ptr %3, i64 %idxprom
                  %5 = load i32, ptr %arrayidx, align 4
                  %6 = load i32, ptr %weight, align 4
                  %add = add nsw i32 %6, %5
                  store i32 %add, ptr %weight, align 4
                  %7 = load ptr, ptr %parcels.addr, align 8
                  %8 = load i32, ptr %i, align 4
                  %idxprom2 = sext i32 %8 to i64
                  %arrayidx3 = getelementptr inbounds i32, ptr %7, i64 %idxprom2
                  %9 = load i32, ptr %arrayidx3, align 4
                  %call = call noundef i32 @_Z5pricei(i32 noundef %9)
                  %10 = load i32, ptr %factor, align 4
                  %mul = mul nsw i32 %call, %10
                  %11 = load i32, ptr %zone.addr, align 4
                  %12 = load i32, ptr %zone.addr, align 4
                  %mul4 = mul nsw i32 %11, %12
                  %add5 = add nsw i32 %mul, %mul4
                  %13 = load i32, ptr %sum, align 4
                  %add6 = add nsw i32 %13, %add5
                  store i32 %add6, ptr %sum, align 4
                  br label %for.inc

                for.inc: ; preds = %if.end
                  %14 = load i32, ptr %i, align 4
                  %inc = add nsw i32 %14, 1
                  store i32 %inc, ptr %i, align 4
                  br label %for.cond

                for.end: ; preds = %for.cond.cleanup
                  %15 = load i32, ptr %sum, align 4
                  ret i32 %15
                }
            """).strip(),
        },
        {
            "name": "SimplifyCFG",
            "say": "<b>bill: fewer jumps.</b> Blocks with only one way between them are joined, and the test of <code>factor</code> becomes a <code>select</code>.",
            "mem": 74,
            "jump": 24,
            "calc": 46,
            "text": dedent("""
                define i32 @_Z5pricei(i32 %kilos) {
                entry:
                  %cmp = icmp sgt i32 %kilos, 10
                  br i1 %cmp, label %if.then, label %if.end

                if.then: ; preds = %entry
                  %mul = mul nsw i32 %kilos, 3
                  br label %return

                if.end: ; preds = %entry
                  %add = add nsw i32 %kilos, 20
                  br label %return

                return: ; preds = %if.end, %if.then
                  %retval.0 = phi i32 [ %mul, %if.then ], [ %add, %if.end ]
                  ret i32 %retval.0
                }

                define i32 @_Z4billPKiii(ptr %parcels, i32 %n, i32 %zone) {
                entry:
                  %parcels.addr = alloca ptr, align 8
                  %n.addr = alloca i32, align 4
                  %zone.addr = alloca i32, align 4
                  %sum = alloca i32, align 4
                  %weight = alloca i32, align 4
                  %factor = alloca i32, align 4
                  %i = alloca i32, align 4
                  store ptr %parcels, ptr %parcels.addr, align 8
                  store i32 %n, ptr %n.addr, align 4
                  store i32 %zone, ptr %zone.addr, align 4
                  store i32 0, ptr %sum, align 4
                  store i32 0, ptr %weight, align 4
                  store i32 1, ptr %factor, align 4
                  store i32 0, ptr %i, align 4
                  br label %for.cond

                for.cond: ; preds = %for.body, %entry
                  %0 = load i32, ptr %i, align 4
                  %1 = load i32, ptr %n.addr, align 4
                  %cmp = icmp slt i32 %0, %1
                  br i1 %cmp, label %for.body, label %for.cond.cleanup

                for.cond.cleanup: ; preds = %for.cond
                  %2 = load i32, ptr %sum, align 4
                  ret i32 %2

                for.body: ; preds = %for.cond
                  %3 = load i32, ptr %factor, align 4
                  %cmp1 = icmp ne i32 %3, 1
                  %spec.store.select = select i1 %cmp1, i32 2, i32 %3
                  store i32 %spec.store.select, ptr %factor, align 4
                  %4 = load ptr, ptr %parcels.addr, align 8
                  %5 = load i32, ptr %i, align 4
                  %idxprom = sext i32 %5 to i64
                  %arrayidx = getelementptr inbounds i32, ptr %4, i64 %idxprom
                  %6 = load i32, ptr %arrayidx, align 4
                  %7 = load i32, ptr %weight, align 4
                  %add = add nsw i32 %7, %6
                  store i32 %add, ptr %weight, align 4
                  %8 = load ptr, ptr %parcels.addr, align 8
                  %9 = load i32, ptr %i, align 4
                  %idxprom2 = sext i32 %9 to i64
                  %arrayidx3 = getelementptr inbounds i32, ptr %8, i64 %idxprom2
                  %10 = load i32, ptr %arrayidx3, align 4
                  %call = call noundef i32 @_Z5pricei(i32 noundef %10)
                  %11 = load i32, ptr %factor, align 4
                  %mul = mul nsw i32 %call, %11
                  %12 = load i32, ptr %zone.addr, align 4
                  %13 = load i32, ptr %zone.addr, align 4
                  %mul4 = mul nsw i32 %12, %13
                  %add5 = add nsw i32 %mul, %mul4
                  %14 = load i32, ptr %sum, align 4
                  %add6 = add nsw i32 %14, %add5
                  store i32 %add6, ptr %sum, align 4
                  %15 = load i32, ptr %i, align 4
                  %inc = add nsw i32 %15, 1
                  store i32 %inc, ptr %i, align 4
                  br label %for.cond
                }
            """).strip(),
        },
        {
            "name": "SROA",
            "say": "<b>bill: seven boxes gone at once.</b> This is the biggest step of the whole run. Phis now carry <code>sum</code>, <code>i</code> and the others around the loop.",
            "mem": 6,
            "jump": 40,
            "calc": 46,
            "text": dedent("""
                define i32 @_Z5pricei(i32 %kilos) {
                entry:
                  %cmp = icmp sgt i32 %kilos, 10
                  br i1 %cmp, label %if.then, label %if.end

                if.then: ; preds = %entry
                  %mul = mul nsw i32 %kilos, 3
                  br label %return

                if.end: ; preds = %entry
                  %add = add nsw i32 %kilos, 20
                  br label %return

                return: ; preds = %if.end, %if.then
                  %retval.0 = phi i32 [ %mul, %if.then ], [ %add, %if.end ]
                  ret i32 %retval.0
                }

                define i32 @_Z4billPKiii(ptr %parcels, i32 %n, i32 %zone) {
                entry:
                  br label %for.cond

                for.cond: ; preds = %for.body, %entry
                  %sum.0 = phi i32 [ 0, %entry ], [ %add6, %for.body ]
                  %weight.0 = phi i32 [ 0, %entry ], [ %add, %for.body ]
                  %factor.0 = phi i32 [ 1, %entry ], [ %spec.store.select, %for.body ]
                  %i.0 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
                  %cmp = icmp slt i32 %i.0, %n
                  br i1 %cmp, label %for.body, label %for.cond.cleanup

                for.cond.cleanup: ; preds = %for.cond
                  ret i32 %sum.0

                for.body: ; preds = %for.cond
                  %cmp1 = icmp ne i32 %factor.0, 1
                  %spec.store.select = select i1 %cmp1, i32 2, i32 %factor.0
                  %idxprom = sext i32 %i.0 to i64
                  %arrayidx = getelementptr inbounds i32, ptr %parcels, i64 %idxprom
                  %0 = load i32, ptr %arrayidx, align 4
                  %add = add nsw i32 %weight.0, %0
                  %idxprom2 = sext i32 %i.0 to i64
                  %arrayidx3 = getelementptr inbounds i32, ptr %parcels, i64 %idxprom2
                  %1 = load i32, ptr %arrayidx3, align 4
                  %call = call noundef i32 @_Z5pricei(i32 noundef %1)
                  %mul = mul nsw i32 %call, %spec.store.select
                  %mul4 = mul nsw i32 %zone, %zone
                  %add5 = add nsw i32 %mul, %mul4
                  %add6 = add nsw i32 %sum.0, %add5
                  %inc = add nsw i32 %i.0, 1
                  br label %for.cond
                }
            """).strip(),
        },
        {
            "name": "EarlyCSE",
            "say": "<b>The second read of <code>parcels[i]</code> disappears.</b> Same address, nothing written in between: same value.",
            "mem": 3,
            "jump": 40,
            "calc": 40,
            "text": dedent("""
                define i32 @_Z5pricei(i32 %kilos) {
                entry:
                  %cmp = icmp sgt i32 %kilos, 10
                  br i1 %cmp, label %if.then, label %if.end

                if.then: ; preds = %entry
                  %mul = mul nsw i32 %kilos, 3
                  br label %return

                if.end: ; preds = %entry
                  %add = add nsw i32 %kilos, 20
                  br label %return

                return: ; preds = %if.end, %if.then
                  %retval.0 = phi i32 [ %mul, %if.then ], [ %add, %if.end ]
                  ret i32 %retval.0
                }

                define i32 @_Z4billPKiii(ptr %parcels, i32 %n, i32 %zone) {
                entry:
                  br label %for.cond

                for.cond: ; preds = %for.body, %entry
                  %sum.0 = phi i32 [ 0, %entry ], [ %add6, %for.body ]
                  %weight.0 = phi i32 [ 0, %entry ], [ %add, %for.body ]
                  %factor.0 = phi i32 [ 1, %entry ], [ %spec.store.select, %for.body ]
                  %i.0 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
                  %cmp = icmp slt i32 %i.0, %n
                  br i1 %cmp, label %for.body, label %for.cond.cleanup

                for.cond.cleanup: ; preds = %for.cond
                  ret i32 %sum.0

                for.body: ; preds = %for.cond
                  %cmp1 = icmp ne i32 %factor.0, 1
                  %spec.store.select = select i1 %cmp1, i32 2, i32 %factor.0
                  %idxprom = sext i32 %i.0 to i64
                  %arrayidx = getelementptr inbounds i32, ptr %parcels, i64 %idxprom
                  %0 = load i32, ptr %arrayidx, align 4
                  %add = add nsw i32 %weight.0, %0
                  %call = call noundef i32 @_Z5pricei(i32 noundef %0)
                  %mul = mul nsw i32 %call, %spec.store.select
                  %mul4 = mul nsw i32 %zone, %zone
                  %add5 = add nsw i32 %mul, %mul4
                  %add6 = add nsw i32 %sum.0, %add5
                  %inc = add nsw i32 %i.0, 1
                  br label %for.cond
                }
            """).strip(),
        },
        {
            "name": "IPSCCP",
            "say": "<b><code>factor</code> is always 1.</b> So the test, the select and the phi go. The IP stands for interprocedural: it also looks across functions.",
            "mem": 3,
            "jump": 36,
            "calc": 34,
            "text": dedent("""
                define i32 @_Z5pricei(i32 %kilos) {
                entry:
                  %cmp = icmp sgt i32 %kilos, 10
                  br i1 %cmp, label %if.then, label %if.end

                if.then: ; preds = %entry
                  %mul = mul nsw i32 %kilos, 3
                  br label %return

                if.end: ; preds = %entry
                  %add = add nsw i32 %kilos, 20
                  br label %return

                return: ; preds = %if.end, %if.then
                  %retval.0 = phi i32 [ %mul, %if.then ], [ %add, %if.end ]
                  ret i32 %retval.0
                }

                define i32 @_Z4billPKiii(ptr %parcels, i32 %n, i32 %zone) {
                entry:
                  br label %for.cond

                for.cond: ; preds = %for.body, %entry
                  %sum.0 = phi i32 [ 0, %entry ], [ %add6, %for.body ]
                  %weight.0 = phi i32 [ 0, %entry ], [ %add, %for.body ]
                  %i.0 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
                  %cmp = icmp slt i32 %i.0, %n
                  br i1 %cmp, label %for.body, label %for.cond.cleanup

                for.cond.cleanup: ; preds = %for.cond
                  ret i32 %sum.0

                for.body: ; preds = %for.cond
                  %idxprom = sext i32 %i.0 to i64
                  %arrayidx = getelementptr inbounds i32, ptr %parcels, i64 %idxprom
                  %0 = load i32, ptr %arrayidx, align 4
                  %add = add nsw i32 %weight.0, %0
                  %call = call noundef i32 @_Z5pricei(i32 noundef %0)
                  %mul = mul nuw nsw i32 %call, 1
                  %mul4 = mul nsw i32 %zone, %zone
                  %add5 = add nsw i32 %mul, %mul4
                  %add6 = add nsw i32 %sum.0, %add5
                  %inc = add nsw i32 %i.0, 1
                  br label %for.cond
                }
            """).strip(),
        },
        {
            "name": "SimplifyCFG",
            "say": "<b>price: a <code>select</code> instead of jumps.</b> Working out both answers is cheap, and the processor doesn't have to guess a way.",
            "mem": 3,
            "jump": 27,
            "calc": 40,
            "text": dedent("""
                define i32 @_Z5pricei(i32 %kilos) {
                entry:
                  %cmp = icmp sgt i32 %kilos, 10
                  %mul = mul nuw nsw i32 %kilos, 3
                  %add = add nsw i32 %kilos, 20
                  %retval.0 = select i1 %cmp, i32 %mul, i32 %add
                  ret i32 %retval.0
                }

                define i32 @_Z4billPKiii(ptr %parcels, i32 %n, i32 %zone) {
                entry:
                  br label %for.cond

                for.cond: ; preds = %for.body, %entry
                  %sum.0 = phi i32 [ 0, %entry ], [ %add6, %for.body ]
                  %weight.0 = phi i32 [ 0, %entry ], [ %add, %for.body ]
                  %i.0 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
                  %cmp = icmp slt i32 %i.0, %n
                  br i1 %cmp, label %for.body, label %for.cond.cleanup

                for.cond.cleanup: ; preds = %for.cond
                  ret i32 %sum.0

                for.body: ; preds = %for.cond
                  %idxprom = sext i32 %i.0 to i64
                  %arrayidx = getelementptr inbounds i32, ptr %parcels, i64 %idxprom
                  %0 = load i32, ptr %arrayidx, align 4
                  %add = add nsw i32 %weight.0, %0
                  %call = call noundef i32 @_Z5pricei(i32 noundef %0)
                  %mul = mul nuw nsw i32 %call, 1
                  %mul4 = mul nsw i32 %zone, %zone
                  %add5 = add nsw i32 %mul, %mul4
                  %add6 = add nsw i32 %sum.0, %add5
                  %inc = add nsw i32 %i.0, 1
                  br label %for.cond
                }
            """).strip(),
        },
        {
            "name": "InstCombine",
            "say": "<b>Clean up patterns.</b> <code>× 1</code> goes, and so does <code>weight</code>, which only fed itself.",
            "mem": 3,
            "jump": 23,
            "calc": 34,
            "text": dedent("""
                define i32 @_Z5pricei(i32 %kilos) {
                entry:
                  %cmp = icmp sgt i32 %kilos, 10
                  %mul = mul nuw nsw i32 %kilos, 3
                  %add = add nsw i32 %kilos, 20
                  %retval.0 = select i1 %cmp, i32 %mul, i32 %add
                  ret i32 %retval.0
                }

                define i32 @_Z4billPKiii(ptr %parcels, i32 %n, i32 %zone) {
                entry:
                  br label %for.cond

                for.cond: ; preds = %for.body, %entry
                  %sum.0 = phi i32 [ 0, %entry ], [ %add6, %for.body ]
                  %i.0 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
                  %cmp = icmp slt i32 %i.0, %n
                  br i1 %cmp, label %for.body, label %for.cond.cleanup

                for.cond.cleanup: ; preds = %for.cond
                  ret i32 %sum.0

                for.body: ; preds = %for.cond
                  %idxprom = zext nneg i32 %i.0 to i64
                  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %parcels, i64 %idxprom
                  %0 = load i32, ptr %arrayidx, align 4
                  %call = call noundef i32 @_Z5pricei(i32 noundef %0)
                  %mul4 = mul nsw i32 %zone, %zone
                  %add5 = add nsw i32 %call, %mul4
                  %add6 = add nsw i32 %sum.0, %add5
                  %inc = add nuw nsw i32 %i.0, 1
                  br label %for.cond
                }
            """).strip(),
        },
        {
            "name": "Inliner",
            "say": "<b><code>price</code> is copied into the loop.</b> The call and the return are gone, and later passes can see through.",
            "mem": 3,
            "jump": 17,
            "calc": 34,
            "text": dedent("""
                define i32 @_Z5pricei(i32 %kilos) {
                entry:
                  %cmp = icmp sgt i32 %kilos, 10
                  %mul = mul nuw nsw i32 %kilos, 3
                  %add = add nsw i32 %kilos, 20
                  %retval.0 = select i1 %cmp, i32 %mul, i32 %add
                  ret i32 %retval.0
                }

                define i32 @_Z4billPKiii(ptr %parcels, i32 %n, i32 %zone) {
                entry:
                  br label %for.cond

                for.cond: ; preds = %for.body, %entry
                  %sum.0 = phi i32 [ 0, %entry ], [ %add6, %for.body ]
                  %i.0 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
                  %cmp = icmp slt i32 %i.0, %n
                  br i1 %cmp, label %for.body, label %for.cond.cleanup

                for.cond.cleanup: ; preds = %for.cond
                  ret i32 %sum.0

                for.body: ; preds = %for.cond
                  %idxprom = zext nneg i32 %i.0 to i64
                  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %parcels, i64 %idxprom
                  %0 = load i32, ptr %arrayidx, align 4
                  %cmp.i = icmp sgt i32 %0, 10
                  %mul.i = mul nuw nsw i32 %0, 3
                  %add.i = add nsw i32 %0, 20
                  %retval.0.i = select i1 %cmp.i, i32 %mul.i, i32 %add.i
                  %mul4 = mul nsw i32 %zone, %zone
                  %add5 = add nsw i32 %retval.0.i, %mul4
                  %add6 = add nsw i32 %sum.0, %add5
                  %inc = add nuw nsw i32 %i.0, 1
                  br label %for.cond
                }
            """).strip(),
        },
        {
            "name": "LoopRotate",
            "say": "<b>The loop is turned around.</b> One question before it, one at its bottom: one jump less per round.",
            "mem": 3,
            "jump": 15,
            "calc": 34,
            "text": dedent("""
                define i32 @_Z5pricei(i32 %kilos) {
                entry:
                  %cmp = icmp sgt i32 %kilos, 10
                  %mul = mul nuw nsw i32 %kilos, 3
                  %add = add nsw i32 %kilos, 20
                  %retval.0 = select i1 %cmp, i32 %mul, i32 %add
                  ret i32 %retval.0
                }

                define i32 @_Z4billPKiii(ptr %parcels, i32 %n, i32 %zone) {
                entry:
                  %cmp8 = icmp slt i32 0, %n
                  br i1 %cmp8, label %for.body.lr.ph, label %for.cond.cleanup

                for.body.lr.ph: ; preds = %entry
                  br label %for.body

                for.cond.for.cond.cleanup_crit_edge: ; preds = %for.body
                  %split = phi i32 [ %add6, %for.body ]
                  br label %for.cond.cleanup

                for.cond.cleanup: ; preds = %for.cond.for.cond.cleanup_crit_edge, %entry
                  %sum.0.lcssa = phi i32 [ %split, %for.cond.for.cond.cleanup_crit_edge ], [ 0, %entry ]
                  ret i32 %sum.0.lcssa

                for.body: ; preds = %for.body.lr.ph, %for.body
                  %i.010 = phi i32 [ 0, %for.body.lr.ph ], [ %inc, %for.body ]
                  %sum.09 = phi i32 [ 0, %for.body.lr.ph ], [ %add6, %for.body ]
                  %idxprom = zext nneg i32 %i.010 to i64
                  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %parcels, i64 %idxprom
                  %0 = load i32, ptr %arrayidx, align 4
                  %cmp.i = icmp sgt i32 %0, 10
                  %mul.i = mul nuw nsw i32 %0, 3
                  %add.i = add nsw i32 %0, 20
                  %retval.0.i = select i1 %cmp.i, i32 %mul.i, i32 %add.i
                  %mul4 = mul nsw i32 %zone, %zone
                  %add5 = add i32 %sum.09, %mul4
                  %add6 = add i32 %add5, %retval.0.i
                  %inc = add nuw nsw i32 %i.010, 1
                  %cmp = icmp slt i32 %inc, %n
                  br i1 %cmp, label %for.body, label %for.cond.for.cond.cleanup_crit_edge
                }
            """).strip(),
        },
        {
            "name": "LICM",
            "say": "<b><code>zone * zone</code> moves out of the loop.</b> It runs once now, instead of once per parcel.",
            "mem": 3,
            "jump": 15,
            "calc": 32,
            "text": dedent("""
                define i32 @_Z5pricei(i32 %kilos) {
                entry:
                  %cmp = icmp sgt i32 %kilos, 10
                  %mul = mul nuw nsw i32 %kilos, 3
                  %add = add nsw i32 %kilos, 20
                  %retval.0 = select i1 %cmp, i32 %mul, i32 %add
                  ret i32 %retval.0
                }

                define i32 @_Z4billPKiii(ptr %parcels, i32 %n, i32 %zone) {
                entry:
                  %cmp8 = icmp slt i32 0, %n
                  br i1 %cmp8, label %for.body.lr.ph, label %for.cond.cleanup

                for.body.lr.ph: ; preds = %entry
                  %mul4 = mul nsw i32 %zone, %zone
                  br label %for.body

                for.cond.for.cond.cleanup_crit_edge: ; preds = %for.body
                  %split = phi i32 [ %add6, %for.body ]
                  br label %for.cond.cleanup

                for.cond.cleanup: ; preds = %for.cond.for.cond.cleanup_crit_edge, %entry
                  %sum.0.lcssa = phi i32 [ %split, %for.cond.for.cond.cleanup_crit_edge ], [ 0, %entry ]
                  ret i32 %sum.0.lcssa

                for.body: ; preds = %for.body.lr.ph, %for.body
                  %i.010 = phi i32 [ 0, %for.body.lr.ph ], [ %inc, %for.body ]
                  %sum.09 = phi i32 [ 0, %for.body.lr.ph ], [ %add6, %for.body ]
                  %idxprom = zext nneg i32 %i.010 to i64
                  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %parcels, i64 %idxprom
                  %0 = load i32, ptr %arrayidx, align 4
                  %cmp.i = icmp sgt i32 %0, 10
                  %mul.i = mul nuw nsw i32 %0, 3
                  %add.i = add nsw i32 %0, 20
                  %retval.0.i = select i1 %cmp.i, i32 %mul.i, i32 %add.i
                  %add5 = add i32 %sum.09, %mul4
                  %add6 = add i32 %add5, %retval.0.i
                  %inc = add nuw nsw i32 %i.010, 1
                  %cmp = icmp slt i32 %inc, %n
                  br i1 %cmp, label %for.body, label %for.cond.for.cond.cleanup_crit_edge
                }
            """).strip(),
        },
        {
            "name": "IndVars",
            "say": "<b><code>i</code> counts in 64 bits from the start,</b> so it no longer has to be widened in every round to work out an address.",
            "mem": 3,
            "jump": 15,
            "calc": 30,
            "text": dedent("""
                define i32 @_Z5pricei(i32 %kilos) {
                entry:
                  %cmp = icmp sgt i32 %kilos, 10
                  %mul = mul nuw nsw i32 %kilos, 3
                  %add = add nsw i32 %kilos, 20
                  %retval.0 = select i1 %cmp, i32 %mul, i32 %add
                  ret i32 %retval.0
                }

                define i32 @_Z4billPKiii(ptr %parcels, i32 %n, i32 %zone) {
                entry:
                  %cmp8 = icmp sgt i32 %n, 0
                  br i1 %cmp8, label %for.body.lr.ph, label %for.cond.cleanup

                for.body.lr.ph: ; preds = %entry
                  %mul4 = mul nsw i32 %zone, %zone
                  %wide.trip.count = zext i32 %n to i64
                  br label %for.body

                for.cond.cleanup.loopexit: ; preds = %for.body
                  %add6.lcssa = phi i32 [ %add6, %for.body ]
                  br label %for.cond.cleanup

                for.cond.cleanup: ; preds = %for.cond.cleanup.loopexit, %entry
                  %sum.0.lcssa = phi i32 [ 0, %entry ], [ %add6.lcssa, %for.cond.cleanup.loopexit ]
                  ret i32 %sum.0.lcssa

                for.body: ; preds = %for.body.lr.ph, %for.body
                  %indvars.iv = phi i64 [ 0, %for.body.lr.ph ], [ %indvars.iv.next, %for.body ]
                  %sum.09 = phi i32 [ 0, %for.body.lr.ph ], [ %add6, %for.body ]
                  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %parcels, i64 %indvars.iv
                  %0 = load i32, ptr %arrayidx, align 4
                  %cmp.i = icmp sgt i32 %0, 10
                  %mul.i = mul nuw nsw i32 %0, 3
                  %add.i = add nsw i32 %0, 20
                  %retval.0.i = select i1 %cmp.i, i32 %mul.i, i32 %add.i
                  %add5 = add i32 %sum.09, %mul4
                  %add6 = add i32 %add5, %retval.0.i
                  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
                  %exitcond = icmp ne i64 %indvars.iv.next, %wide.trip.count
                  br i1 %exitcond, label %for.body, label %for.cond.cleanup.loopexit
                }
            """).strip(),
        },
        {
            "name": "The end",
            "say": "<b>The other passes find little more.</b> Many of them ran again, just to clean up after each other. The answer was 99 at every step.",
            "mem": 3,
            "jump": 13,
            "calc": 30,
            "text": dedent("""
                define i32 @_Z5pricei(i32 %kilos) {
                entry:
                  %cmp = icmp sgt i32 %kilos, 10
                  %mul = mul nuw nsw i32 %kilos, 3
                  %add = add nsw i32 %kilos, 20
                  %retval.0 = select i1 %cmp, i32 %mul, i32 %add
                  ret i32 %retval.0
                }

                define i32 @_Z4billPKiii(ptr %parcels, i32 %n, i32 %zone) {
                entry:
                  %cmp8 = icmp sgt i32 %n, 0
                  br i1 %cmp8, label %for.body.lr.ph, label %for.cond.cleanup

                for.body.lr.ph: ; preds = %entry
                  %mul4 = mul nsw i32 %zone, %zone
                  %wide.trip.count = zext nneg i32 %n to i64
                  br label %for.body

                for.cond.cleanup: ; preds = %for.body, %entry
                  %sum.0.lcssa = phi i32 [ 0, %entry ], [ %add6, %for.body ]
                  ret i32 %sum.0.lcssa

                for.body: ; preds = %for.body.lr.ph, %for.body
                  %indvars.iv = phi i64 [ 0, %for.body.lr.ph ], [ %indvars.iv.next, %for.body ]
                  %sum.09 = phi i32 [ 0, %for.body.lr.ph ], [ %add6, %for.body ]
                  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %parcels, i64 %indvars.iv
                  %0 = load i32, ptr %arrayidx, align 4
                  %cmp.i = icmp sgt i32 %0, 10
                  %mul.i = mul nuw nsw i32 %0, 3
                  %add.i = add nsw i32 %0, 20
                  %retval.0.i = select i1 %cmp.i, i32 %mul.i, i32 %add.i
                  %add5 = add i32 %sum.09, %mul4
                  %add6 = add i32 %add5, %retval.0.i
                  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
                  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
                  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
                }
            """).strip(),
        },
    ]

    # Measured on one Apple M2 Max. Bit k of the index says whether group k is on; every number is relative to all groups on.
    GROUPS = [
        ["names", "SROA, mem2reg"],
        ["inline", "the inliner"],
        ["constants", "SCCP, IPSCCP, CorrelatedValuePropagation, ConstraintElimination"],
        ["patterns", "InstCombine, AggressiveInstCombine, InstSimplify"],
        ["numbers", "EarlyCSE, GVN"],
        [
            "loops",
            "LoopRotate, LICM, IndVarSimplify, unrolling, unswitching, LoopIdiom, LoopDeletion",
        ],
        ["dead", "ADCE, BDCE, DSE"],
        ["tidy", "SimplifyCFG, JumpThreading"],
    ]
    MEASURED = [
        {
            "name": "Shop in C++",
            "info": "my own program, full of templates, containers and small functions",
            "run": json.loads(
                "[5.526,4.003,2.289,1.268,5.526,4.002,2.289,1.269,4.335,4.017,1.919,1.329,4.335,4.016,1.919,1.309,5.666,3.959,2.173,1.217,5.666,3.959,2.172,1.185,4.066,3.959,1.214,1.166,4.064,3.959,1.211,1.165,5.463,4.006,2.088,1.074,5.463,4.007,2.088,1.071,4.269,4.008,1.375,1.217,4.268,4.01,1.376,1.217,5.585,3.919,1.922,1.047,5.586,3.919,1.921,1.052,4.021,3.916,1.048,1.014,4.022,3.916,1.048,1.014,5.376,4.003,2.224,1.267,5.375,4.004,2.223,1.266,4.334,4.017,1.887,1.328,4.335,4.017,1.886,1.299,4.102,3.958,1.235,1.182,4.105,3.959,1.219,1.178,4.066,3.96,1.219,1.173,4.066,3.958,1.217,1.173,5.333,4.005,1.996,1.061,5.333,4.005,1.995,1.059,4.265,4.01,1.33,1.209,4.265,4.009,1.33,1.21,4.049,3.918,1.044,1.046,4.048,3.92,1.054,1.046,4.021,3.916,1.06,1.029,4.02,3.916,1.06,1.029,5.523,4.002,2.228,1.255,5.525,4.003,2.229,1.254,4.375,4.018,1.864,1.242,4.376,4.017,1.865,1.242,5.663,3.959,2.117,1.136,5.664,3.959,2.117,1.136,4.064,3.959,1.184,1.146,4.065,3.959,1.183,1.147,5.453,3.993,2.049,1.037,5.455,3.992,2.049,1.039,4.247,3.997,1.215,1.006,4.246,3.997,1.215,1.005,5.587,3.922,1.867,0.995,5.587,3.922,1.865,0.995,4.024,3.917,1.015,1.001,4.024,3.917,1.015,1.001,5.375,4.004,2.153,1.247,5.374,4.004,2.153,1.247,4.376,4.019,1.855,1.242,4.376,4.019,1.856,1.242,4.104,3.96,1.292,1.137,4.104,3.959,1.289,1.136,4.066,3.96,1.195,1.16,4.066,3.96,1.195,1.16,5.323,3.992,1.935,1.027,5.323,3.992,1.935,1.027,4.243,3.996,1.215,1.006,4.243,3.995,1.215,1.004,4.051,3.922,0.996,0.992,4.051,3.922,0.998,0.99,4.024,3.918,1.013,1.0,4.024,3.917,1.013,1.0]"
            ),
            "cycles": json.loads(
                "[2.757,2.487,1.801,1.094,2.753,2.48,1.804,1.101,2.664,2.499,1.607,1.105,2.667,2.48,1.612,1.111,2.583,2.389,1.49,1.078,2.601,2.385,1.494,1.055,2.415,2.405,1.101,1.074,2.398,2.389,1.104,1.069,2.742,2.48,1.513,1.035,2.741,2.498,1.524,1.021,2.616,2.48,1.179,1.087,2.617,2.489,1.191,1.093,2.617,2.383,1.395,1.017,2.618,2.382,1.393,1.032,2.413,2.412,1.069,1.037,2.401,2.395,1.054,1.031,2.755,2.496,1.8,1.107,2.756,2.487,1.788,1.095,2.643,2.486,1.575,1.112,2.653,2.485,1.573,1.105,2.384,2.372,1.096,1.05,2.414,2.378,1.094,1.052,2.408,2.404,1.09,1.061,2.405,2.39,1.087,1.058,2.73,2.481,1.46,1.037,2.74,2.477,1.449,1.03,2.623,2.487,1.196,1.087,2.624,2.493,1.193,1.09,2.413,2.376,1.025,1.02,2.395,2.381,1.034,1.033,2.391,2.393,1.054,1.031,2.382,2.371,1.044,1.029,2.741,2.472,1.67,1.078,2.757,2.492,1.688,1.079,2.684,2.497,1.594,1.084,2.684,2.484,1.592,1.077,2.676,2.393,1.435,1.05,2.706,2.422,1.443,1.053,2.406,2.393,1.084,1.066,2.434,2.404,1.082,1.068,2.744,2.477,1.439,1.02,2.758,2.472,1.449,1.024,2.645,2.48,1.206,1.016,2.631,2.476,1.201,1.008,2.617,2.407,1.35,0.999,2.619,2.404,1.348,0.994,2.425,2.393,1.027,0.999,2.417,2.393,1.025,1.003,2.749,2.474,1.667,1.094,2.743,2.475,1.67,1.075,2.674,2.496,1.608,1.096,2.706,2.513,1.611,1.088,2.408,2.421,1.101,1.058,2.426,2.406,1.1,1.056,2.426,2.391,1.089,1.063,2.431,2.388,1.09,1.072,2.741,2.478,1.416,1.024,2.752,2.469,1.419,1.015,2.597,2.473,1.161,1.014,2.6,2.473,1.158,1.01,2.437,2.417,1.01,1.006,2.427,2.412,1.006,0.994,2.42,2.414,1.027,0.997,2.408,2.409,1.024,1.0]"
            ),
            "size": json.loads(
                "[2.427,1.87,1.63,0.947,2.427,1.87,1.63,0.941,2.002,1.864,1.203,0.964,2.002,1.864,1.203,0.948,2.514,1.876,1.533,1.116,2.514,1.876,1.527,1.104,1.905,1.876,1.133,1.104,1.905,1.87,1.128,1.098,2.482,1.882,1.654,0.952,2.482,1.876,1.654,0.935,2.015,1.882,1.193,0.915,2.015,1.876,1.193,0.915,2.604,1.888,1.528,1.113,2.604,1.888,1.522,1.078,1.923,1.888,1.132,1.126,1.917,1.888,1.126,1.126,2.37,1.87,1.497,1.002,2.37,1.864,1.497,1.008,2.002,1.864,1.197,0.995,2.002,1.864,1.197,0.979,1.985,1.876,1.168,1.166,1.985,1.876,1.163,1.142,1.905,1.87,1.195,1.166,1.905,1.87,1.195,1.154,2.469,1.882,1.491,1.003,2.469,1.876,1.491,0.991,1.997,1.882,1.176,0.947,1.997,1.876,1.176,0.947,1.979,1.888,1.13,1.104,1.979,1.882,1.09,1.096,1.917,1.888,1.084,1.09,1.917,1.882,1.078,1.09,2.421,1.864,1.613,0.929,2.421,1.858,1.613,0.923,2.001,1.858,1.208,0.93,2.001,1.858,1.208,0.93,2.514,1.87,1.481,1.063,2.508,1.87,1.475,1.058,1.899,1.864,1.081,1.04,1.899,1.858,1.081,1.04,2.551,1.882,1.619,0.979,2.551,1.876,1.619,0.955,2.019,1.876,1.192,0.903,2.019,1.87,1.192,0.897,2.61,1.882,1.481,1.035,2.61,1.876,1.475,1.023,1.923,1.876,1.058,1.0,1.923,1.876,1.058,1.0,2.359,1.858,1.462,0.97,2.365,1.858,1.462,0.964,1.995,1.858,1.196,0.93,1.995,1.853,1.196,0.925,1.979,1.87,1.145,1.063,1.979,1.864,1.139,1.052,1.899,1.858,1.105,1.07,1.893,1.858,1.105,1.064,2.382,1.876,1.45,0.99,2.382,1.876,1.45,0.967,2.001,1.87,1.175,0.903,2.001,1.87,1.175,0.897,1.985,1.876,1.172,1.029,1.985,1.876,1.119,1.023,1.917,1.876,1.058,1.0,1.917,1.87,1.058,1.0]"
            ),
        },
        {
            "name": "Lua",
            "info": "an interpreter, running a script with lists, words and numbers",
            "run": json.loads(
                "[1.688,1.076,1.668,1.016,1.694,1.078,1.676,1.016,1.608,1.09,1.583,0.995,1.608,1.082,1.582,0.993,1.549,1.082,1.453,1.01,1.55,1.083,1.453,1.012,1.246,1.082,1.152,0.985,1.246,1.082,1.151,0.984,1.691,1.111,1.67,1.036,1.698,1.161,1.677,1.079,1.6,1.103,1.577,1.027,1.601,1.143,1.578,1.062,1.549,1.155,1.447,1.063,1.549,1.155,1.447,1.063,1.25,1.14,1.156,1.048,1.25,1.14,1.156,1.048,1.659,1.075,1.643,1.014,1.666,1.077,1.651,1.013,1.608,1.089,1.582,0.993,1.608,1.082,1.582,0.992,1.395,1.082,1.279,1.008,1.395,1.082,1.279,1.01,1.246,1.082,1.15,0.983,1.246,1.081,1.15,0.983,1.662,1.096,1.644,1.016,1.669,1.145,1.651,1.059,1.6,1.103,1.577,1.026,1.6,1.143,1.577,1.06,1.398,1.139,1.282,1.046,1.398,1.139,1.282,1.045,1.25,1.14,1.154,1.047,1.25,1.14,1.154,1.047,1.686,1.073,1.666,1.008,1.693,1.074,1.674,1.008,1.583,1.118,1.576,1.027,1.583,1.117,1.575,1.028,1.538,1.052,1.434,0.972,1.538,1.051,1.434,0.974,1.226,1.098,1.132,0.997,1.226,1.098,1.132,0.997,1.692,1.09,1.672,1.008,1.699,1.132,1.678,1.048,1.575,1.112,1.565,1.021,1.575,1.119,1.565,1.027,1.534,1.111,1.427,1.015,1.536,1.107,1.428,1.011,1.229,1.101,1.133,1.002,1.229,1.1,1.131,1.001,1.655,1.072,1.638,1.006,1.662,1.074,1.645,1.006,1.581,1.118,1.574,1.025,1.582,1.116,1.574,1.026,1.383,1.051,1.246,0.971,1.383,1.051,1.246,0.972,1.226,1.098,1.13,0.995,1.226,1.097,1.131,0.995,1.663,1.089,1.643,1.002,1.67,1.132,1.65,1.046,1.574,1.112,1.564,1.02,1.574,1.119,1.564,1.026,1.384,1.111,1.25,1.014,1.386,1.107,1.252,1.01,1.229,1.101,1.131,1.0,1.229,1.101,1.129,1.0]"
            ),
            "cycles": json.loads(
                "[2.066,1.463,2.093,1.204,2.041,1.489,2.086,1.306,1.869,1.469,1.825,0.989,1.866,1.418,1.829,0.99,1.614,1.343,1.526,1.181,1.597,1.347,1.523,1.19,1.516,1.409,1.29,0.985,1.514,1.408,1.288,0.981,2.069,1.506,2.089,1.281,2.04,1.517,2.069,1.286,1.881,1.437,1.849,1.218,1.888,1.522,1.843,1.294,1.6,1.561,1.548,1.278,1.598,1.591,1.58,1.288,1.55,1.529,1.286,1.293,1.514,1.504,1.284,1.295,2.034,1.462,2.033,1.203,2.03,1.487,2.02,1.306,1.858,1.481,1.814,1.001,1.873,1.413,1.824,0.971,1.617,1.344,1.379,1.184,1.517,1.339,1.375,1.194,1.511,1.407,1.282,0.976,1.516,1.405,1.289,0.979,2.007,1.501,2.035,1.274,2.025,1.523,1.944,1.263,1.868,1.397,1.823,1.204,1.859,1.56,1.826,1.284,1.523,1.472,1.359,1.274,1.516,1.52,1.359,1.267,1.521,1.506,1.278,1.3,1.536,1.513,1.286,1.286,2.064,1.425,2.088,1.225,2.048,1.436,2.09,1.213,1.883,1.452,1.929,0.998,1.874,1.367,1.932,0.999,1.697,1.301,1.557,1.209,1.682,1.302,1.533,1.143,1.569,1.353,1.291,0.994,1.571,1.365,1.297,0.999,2.047,1.394,2.109,1.204,2.023,1.49,2.074,1.226,1.888,1.238,1.951,0.985,1.926,1.242,1.949,0.994,1.718,1.37,1.605,1.272,1.694,1.409,1.64,1.24,1.531,1.216,1.295,1.037,1.528,1.228,1.295,1.041,2.058,1.419,2.021,1.213,2.051,1.424,1.986,1.214,1.871,1.489,1.912,0.998,1.886,1.368,1.907,0.981,1.567,1.298,1.389,1.212,1.566,1.293,1.384,1.142,1.563,1.352,1.296,1.02,1.567,1.359,1.294,0.994,2.055,1.393,2.015,1.203,2.084,1.494,2.013,1.234,1.872,1.18,1.914,0.984,1.869,1.242,1.907,0.987,1.524,1.372,1.362,1.234,1.543,1.453,1.376,1.224,1.528,1.209,1.297,0.995,1.527,1.219,1.295,1.0]"
            ),
            "size": json.loads(
                "[0.965,0.847,1.071,0.995,0.965,0.842,1.072,0.99,0.948,0.844,1.062,1.022,0.947,0.843,1.063,1.022,0.966,0.835,1.098,0.975,0.965,0.833,1.099,0.973,0.831,0.836,0.967,0.996,0.828,0.834,0.965,0.995,0.981,0.849,1.079,1.02,0.982,0.848,1.089,1.02,0.955,0.843,1.073,1.013,0.954,0.844,1.073,1.016,0.979,0.846,1.114,0.998,0.977,0.842,1.114,0.997,0.844,0.841,0.993,0.999,0.841,0.839,0.992,0.998,0.956,0.847,1.065,0.994,0.956,0.842,1.066,0.99,0.947,0.845,1.061,1.021,0.946,0.844,1.062,1.021,0.87,0.835,1.002,0.973,0.867,0.832,1.001,0.972,0.831,0.836,0.966,0.995,0.828,0.834,0.965,0.994,0.964,0.845,1.069,1.015,0.963,0.843,1.07,1.015,0.951,0.843,1.068,1.013,0.95,0.844,1.069,1.016,0.882,0.842,1.018,0.992,0.878,0.838,1.02,0.991,0.844,0.841,0.992,0.998,0.842,0.839,0.991,0.997,0.958,0.836,1.059,0.969,0.958,0.833,1.06,0.965,0.935,0.837,1.057,0.991,0.934,0.836,1.058,0.992,0.959,0.825,1.092,0.947,0.958,0.823,1.092,0.946,0.821,0.828,0.951,0.97,0.819,0.825,0.95,0.969,0.984,0.843,1.078,0.995,0.984,0.841,1.081,0.995,0.953,0.863,1.076,1.014,0.952,0.863,1.077,1.016,0.981,0.834,1.113,0.972,0.979,0.831,1.117,0.972,0.838,0.853,0.982,1.002,0.837,0.852,0.984,1.003,0.945,0.836,1.052,0.968,0.945,0.833,1.052,0.964,0.934,0.837,1.056,0.991,0.933,0.836,1.056,0.991,0.86,0.825,0.979,0.945,0.858,0.823,0.978,0.943,0.821,0.827,0.949,0.969,0.819,0.825,0.949,0.967,0.962,0.843,1.061,0.99,0.962,0.841,1.063,0.992,0.949,0.862,1.069,1.013,0.947,0.863,1.07,1.015,0.88,0.834,1.008,0.967,0.878,0.831,1.01,0.966,0.837,0.852,0.981,1.0,0.836,0.851,0.982,1.0]"
            ),
        },
        {
            "name": "SQLite",
            "info": "a database, 277,000 lines of C with comments, on its own speed test",
            "run": json.loads(
                "[1.504,1.105,1.434,1.046,1.502,1.102,1.432,1.042,1.452,1.101,1.404,1.052,1.451,1.103,1.404,1.048,1.353,1.098,1.253,1.035,1.348,1.084,1.248,1.033,1.123,1.092,1.057,1.036,1.122,1.092,1.056,1.033,1.432,1.095,1.373,1.046,1.43,1.096,1.371,1.032,1.36,1.101,1.317,1.056,1.361,1.104,1.317,1.059,1.337,1.092,1.232,1.041,1.329,1.087,1.226,1.033,1.113,1.091,1.053,1.045,1.113,1.109,1.052,1.041,1.483,1.104,1.416,1.046,1.48,1.102,1.414,1.042,1.447,1.101,1.4,1.051,1.447,1.102,1.399,1.048,1.175,1.097,1.107,1.034,1.17,1.083,1.102,1.032,1.12,1.09,1.055,1.035,1.119,1.091,1.053,1.033,1.404,1.095,1.347,1.046,1.4,1.095,1.345,1.031,1.356,1.101,1.309,1.055,1.355,1.104,1.308,1.058,1.161,1.091,1.088,1.04,1.153,1.086,1.081,1.031,1.112,1.089,1.049,1.045,1.111,1.108,1.048,1.041,1.483,1.088,1.412,1.027,1.48,1.072,1.409,1.007,1.408,1.082,1.364,1.033,1.408,1.078,1.364,1.025,1.329,1.054,1.214,0.993,1.324,1.051,1.208,0.993,1.087,1.06,1.024,1.004,1.087,1.062,1.023,1.004,1.415,1.067,1.337,1.02,1.411,1.068,1.333,1.015,1.317,1.075,1.277,1.027,1.316,1.081,1.276,1.023,1.308,1.054,1.19,0.997,1.302,1.048,1.185,0.992,1.088,1.061,1.014,0.998,1.087,1.063,1.015,1.004,1.457,1.08,1.389,1.027,1.454,1.072,1.387,1.006,1.406,1.081,1.362,1.027,1.406,1.078,1.362,1.02,1.142,1.053,1.065,0.992,1.135,1.049,1.06,0.992,1.084,1.06,1.021,1.001,1.084,1.061,1.021,1.001,1.38,1.067,1.307,1.02,1.376,1.068,1.301,1.014,1.313,1.074,1.272,1.032,1.313,1.08,1.269,1.02,1.131,1.053,1.045,0.984,1.125,1.047,1.038,0.99,1.085,1.059,1.012,1.005,1.085,1.061,1.012,1.0]"
            ),
            "cycles": json.loads(
                "[1.746,1.121,1.719,1.028,1.722,1.109,1.726,1.029,1.697,1.126,1.721,1.037,1.721,1.114,1.733,1.046,1.192,1.115,1.159,1.016,1.202,1.098,1.129,1.008,1.131,1.092,1.054,1.038,1.121,1.093,1.054,1.037,1.564,1.115,1.607,1.031,1.571,1.115,1.596,1.022,1.506,1.12,1.529,1.054,1.526,1.125,1.548,1.049,1.182,1.103,1.114,1.014,1.172,1.098,1.108,1.019,1.133,1.096,1.047,1.01,1.12,1.093,1.025,1.014,1.725,1.102,1.707,1.025,1.738,1.103,1.719,1.034,1.727,1.115,1.734,1.05,1.724,1.11,1.714,1.014,1.112,1.096,1.071,1.019,1.123,1.098,1.065,1.03,1.121,1.102,1.059,1.05,1.121,1.098,1.04,1.041,1.565,1.113,1.602,1.035,1.557,1.109,1.586,1.026,1.524,1.114,1.547,1.046,1.51,1.105,1.52,1.028,1.107,1.085,1.04,0.99,1.095,1.081,1.028,1.008,1.108,1.076,1.033,1.001,1.09,1.067,1.034,0.994,1.714,1.12,1.725,1.03,1.734,1.122,1.712,1.027,1.688,1.117,1.686,1.034,1.699,1.104,1.675,1.019,1.181,1.079,1.098,0.997,1.184,1.068,1.1,0.997,1.112,1.085,1.026,0.994,1.11,1.072,1.039,1.002,1.576,1.098,1.551,1.011,1.553,1.099,1.548,1.01,1.506,1.096,1.502,1.031,1.487,1.092,1.5,1.026,1.16,1.076,1.058,0.962,1.115,1.053,1.073,0.956,1.085,1.075,1.016,0.983,1.09,1.08,1.013,0.995,1.711,1.076,1.673,0.987,1.68,1.071,1.666,0.98,1.645,1.064,1.648,0.994,1.65,1.069,1.665,1.027,1.089,1.054,1.018,0.978,1.09,1.053,1.036,0.977,1.064,1.071,0.999,0.982,1.083,1.06,1.018,0.988,1.555,1.069,1.507,1.017,1.563,1.089,1.517,0.99,1.461,1.065,1.474,1.01,1.473,1.08,1.468,1.001,1.063,1.058,1.015,0.981,1.084,1.063,1.029,0.993,1.102,1.085,1.01,0.984,1.078,1.041,1.0,1.0]"
            ),
            "size": json.loads(
                "[0.819,0.697,1.001,0.998,0.819,0.695,1.0,0.995,0.804,0.695,1.025,1.006,0.804,0.694,1.025,1.005,0.779,0.691,1.031,0.981,0.778,0.689,1.03,0.982,0.689,0.689,0.991,0.996,0.688,0.687,0.988,0.992,0.832,0.712,1.004,1.028,0.833,0.711,1.006,1.022,0.807,0.71,1.03,1.03,0.808,0.71,1.031,1.028,0.815,0.713,1.074,1.013,0.812,0.709,1.071,1.013,0.713,0.711,1.024,1.026,0.712,0.709,1.02,1.021,0.81,0.696,0.993,0.997,0.81,0.695,0.992,0.995,0.801,0.695,1.022,1.006,0.801,0.694,1.022,1.004,0.713,0.691,0.993,0.98,0.712,0.688,0.997,0.98,0.688,0.688,0.989,0.994,0.686,0.686,0.986,0.991,0.81,0.712,0.987,1.029,0.809,0.71,0.987,1.022,0.795,0.71,1.019,1.029,0.796,0.709,1.019,1.027,0.737,0.712,1.029,1.012,0.735,0.709,1.029,1.012,0.712,0.71,1.022,1.025,0.71,0.708,1.017,1.02,0.809,0.682,0.998,0.972,0.808,0.679,0.998,0.977,0.787,0.679,1.037,0.989,0.787,0.677,1.036,0.987,0.765,0.672,1.021,0.964,0.763,0.67,1.021,0.967,0.672,0.67,0.964,0.971,0.672,0.669,0.964,0.97,0.832,0.705,1.008,1.005,0.832,0.702,1.008,1.008,0.8,0.703,1.045,1.019,0.801,0.701,1.046,1.017,0.811,0.695,1.074,0.994,0.808,0.693,1.073,0.992,0.695,0.693,0.996,1.003,0.694,0.692,0.996,1.002,0.794,0.681,0.99,0.971,0.793,0.678,0.989,0.975,0.785,0.679,1.033,0.988,0.785,0.677,1.033,0.986,0.695,0.671,0.973,0.963,0.694,0.669,0.976,0.966,0.671,0.67,0.961,0.969,0.67,0.668,0.961,0.968,0.802,0.704,0.99,1.004,0.802,0.702,0.99,1.007,0.788,0.702,1.033,1.016,0.789,0.701,1.033,1.016,0.724,0.694,1.008,0.992,0.722,0.692,1.008,0.991,0.693,0.692,0.993,1.003,0.692,0.69,0.992,1.0]"
            ),
        },
    ]


@app.function(hide_code=True)
def part(start, end):
    """The lines of tinyopt.py from one definition up to the next marker."""
    at = TINYOPT.index(start)
    return TINYOPT[at : TINYOPT.index(end, at)].strip()


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def graph_facts(shape, writes, reads):
    """Dominators, frontiers and phis of a drawn graph, worked out by tinyopt."""
    node = types.SimpleNamespace(name="graph", type="void", params=[])
    fn = tinyclang.Function(node)
    blocks = {name: tinyclang.Block(name) for name in shape["at"]}
    fn.blocks = list(blocks.values())
    for name, b in blocks.items():
        ways = [blocks[t] for f, t, *_ in shape["jumps"] if f == name]
        test = [tinyclang.Const("i1", 1)] if len(ways) == 2 else []
        b.code = [tinyclang.Instr("br", "void", [*test, *ways])]
    above = tinyopt.dominator_tree(fn)
    edge = tinyopt.frontier(fn, above)
    came = tinyopt.ways_in(fn)
    first = fn.blocks[0].name
    phis, todo = {}, [first, *writes]
    while todo:  # a phi is a write as well, so it can need more phis
        w = todo.pop(0)
        for m in edge[blocks[w]]:
            if m.name not in phis:
                phis[m.name] = w
                todo.append(m.name)
    alive, todo = set(), list(reads)
    while todo:  # walk back from every read to the closest writes
        n = todo.pop()
        if n not in alive and n not in writes:
            alive.add(n)
            todo += [p.name for p in came[blocks[n]] if p.name not in writes]
    return {
        "above": {b.name: above[b].name if above[b] else "" for b in fn.blocks},
        "rules": {
            a: [b for b in blocks if tinyopt.dominates(above, blocks[a], blocks[b])] for a in blocks
        },
        "edge": {b.name: [m.name for m in edge[b]] for b in fn.blocks},
        "phis": {m: {"for": w, "used": m in alive} for m, w in phis.items()},
    }


@app.class_definition(hide_code=True)
class Reach(anywidget.AnyWidget):
    """A graph of blocks. Pick a block to see what it dominates; write and read x to see where phis go."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg reach"), top = div("bar"), act = div("bar"), say = div("say"), cols = div("cols"), g = make("svg", { class: "cfg" }), t = make("svg", { class: "tree" });
      const cap = (s, n) => { const d = div("pane"), h = document.createElement("h5"); h.textContent = s; d.append(h, n); return d; };
      cols.append(cap("The blocks and jumps", g), cap("The dominator tree", t)); box.append(top, act, say, cols); el.append(box);
      const S = model.get("shapes"), id = "ar" + Math.random().toString(36).slice(2);
      const flip = k => { const l = model.get(k), p = model.get("pick"); save(model, { [k]: l.includes(p) ? l.filter(x => x !== p) : [...l, p] }); };
      const names = Object.keys(S).map(n => { const b = button(n, () => save(model, { shape: n, pick: S[n].pick, writes: S[n].writes, reads: S[n].reads })); top.append(b); return [n, b]; });
      const w = button("", () => flip("writes")), r = button("", () => flip("reads")); act.append(w, r);
      const draw = () => { const n = model.get("shape"), s = S[n], F = model.get("facts"), p = model.get("pick"), W = model.get("writes"), R = model.get("reads"), first = Object.keys(s.at)[0]; if (!F.rules || !F.rules[p]) return;
        names.forEach(([k, b]) => b.setAttribute("aria-pressed", k === n)); w.textContent = W.includes(p) ? `Remove the write in ${p}` : `Write x in ${p}`; w.disabled = p === first; r.textContent = R.includes(p) ? `Remove the read in ${p}` : `Read x in ${p}`;
        const under = F.rules[p], edge = F.edge[p];
        const node = (x, y, k, svg, small) => { const h = make("g", { tabindex: 0, role: "button", "aria-label": k, style: "cursor:pointer" }); const phi = F.phis[k], inEdge = edge.includes(k);
          if (inEdge && !small) h.append(make("rect", { x: x - 53, y: y - 24, width: 106, height: 48, rx: 12, fill: "none", stroke: C.jump, "stroke-width": 2.5, "stroke-dasharray": "5 4" }));
          h.append(make("rect", { x: x - 46, y: y - 17, width: 92, height: 34, rx: 7, class: "nd", fill: under.includes(k) ? "#2f7fe0" : "none", "fill-opacity": k === p ? .5 : .2, stroke: k === p ? C.cpp : C.plain, "stroke-width": k === p ? 2.6 : 1.3 }));
          h.append(make("text", { x, y: y + 4, "text-anchor": "middle", class: "nm" }, k));
          if (!small) { if (W.includes(k) || k === first) h.append(make("text", { x: x + 58, y: y - 8, class: "mk", fill: C.mem }, "x = …")); if (R.includes(k)) h.append(make("text", { x: x + 58, y: y + 18, class: "mk", fill: C.calc }, "… = x"));
            if (phi) h.append(make("rect", { x: x - 60, y: y - 27, width: 32, height: 18, rx: 9, fill: phi.used ? "#8f35a0" : C.plain, "fill-opacity": phi.used ? 1 : .8 }), make("text", { x: x - 44, y: y - 14, "text-anchor": "middle", class: "mk" + (phi.used ? "" : " no"), fill: "#fff" }, "phi")); }
          const go = () => save(model, { pick: k }); h.addEventListener("click", go); h.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } }); svg.append(h); };
        g.replaceChildren(); g.setAttribute("viewBox", `0 0 440 ${s.h}`); const m = make("marker", { id, viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 7, markerHeight: 7, orient: "auto" }); m.append(make("path", { d: "M0,0 L8,4 L0,8 z", fill: C.plain })); g.append(m);
        s.jumps.forEach(([a, b, round]) => { const [x1, y1] = s.at[a], [x2, y2] = s.at[b]; let d; if (y2 <= y1) { const side = s.back || 60; d = `M${x1 - 46},${y1} C${side - 50},${y1} ${side - 50},${y2} ${x2 - 48},${y2}`; } else if (round) d = `M${x1 + 46},${y1} C${round},${y1} ${round},${y2} ${x2 + 48},${y2}`; else d = `M${x1 + (x2 - x1) * .22},${y1 + 17} L${x2 - (x2 - x1) * .22},${y2 - 19}`; g.append(make("path", { d, fill: "none", stroke: C.plain, "stroke-width": 1.6, "marker-end": `url(#${id})` })); });
        Object.entries(s.at).forEach(([k, [x, y]]) => node(x, y, k, g));
        const kids = k => Object.keys(F.above).filter(c => F.above[c] === k), pos = {}; let leaf = 0, deep = 0; const lay = (k, d) => { deep = Math.max(deep, d); const c = kids(k); if (!c.length) pos[k] = [leaf++, d]; else { c.forEach(q => lay(q, d + 1)); pos[k] = [(pos[c[0]][0] + pos[c[c.length - 1]][0]) / 2, d]; } }; lay(first, 0);
        const wide = Math.max(1, leaf) * 104 + 6, tall = deep * 60 + 44; t.replaceChildren(); t.setAttribute("viewBox", `0 0 ${wide} ${tall}`); t.style.maxWidth = wide + "px"; const X = k => pos[k][0] * 104 + 55, Y = k => pos[k][1] * 60 + 20;
        Object.keys(pos).forEach(k => { if (F.above[k]) t.append(make("line", { x1: X(F.above[k]), y1: Y(F.above[k]) + 17, x2: X(k), y2: Y(k) - 17, stroke: C.plain, "stroke-width": 1.4 })); }); Object.keys(pos).forEach(k => node(X(k), Y(k), k, t, true));
        const list = a => a.map(k => `<code>${k}</code>`).join(", "), others = under.filter(k => k !== p), ph = Object.entries(F.phis), used = ph.filter(([, v]) => v.used).map(([k]) => k), idle = ph.filter(([, v]) => !v.used).map(([k]) => k);
        say.innerHTML = `<b><code>${p}</code> dominates ${others.length ? list(others) : "only itself"}</b>: ${others.length ? "no path gets there without passing it" : "everything else can be reached without it"}. ${edge.length ? `Its reach ends at ${list(edge)}, where another path comes in.` : "Its reach has no end."}<br>`
          + (used.length ? `<b>x needs a <span class="jump">phi</span> in ${list(used)}.</b>` : `<b>x needs no phi.</b> ${ph.length ? "" : "Every block has one write above it in the tree."}`) + (idle.length ? ` In ${list(idle)} two values meet as well, but nobody reads x afterwards, so LLVM leaves it out.` : ""); };
      return listen(model, ["facts", "pick", "writes", "reads"], draw);
    } };
    """
    )
    _css = (
        BASE_CSS
        + """
    .reach .pane { flex: 1 1 260px; min-width: 0; } .reach .pane:first-child { flex: 1.5 1 330px; } .reach svg { width: 100%; display: block; } .reach .cfg { max-width: 460px; }
    .reach .nm { font: 12.5px ui-monospace, Menlo, Consolas, monospace; fill: currentColor; } .reach .mk { font: 700 12.5px ui-monospace, Menlo, Consolas, monospace; } .reach .mk.no { text-decoration: line-through; }
    .reach .say { min-height: 6em; } .reach g:focus { outline: none; } .reach g:focus .nd { stroke-width: 3.2; }
    """
    )
    shapes = traitlets.Dict().tag(sync=True)
    shape = traitlets.Unicode("").tag(sync=True)
    pick = traitlets.Unicode("").tag(sync=True)
    writes = traitlets.List().tag(sync=True)
    reads = traitlets.List().tag(sync=True)
    facts = traitlets.Dict().tag(sync=True)

    def __init__(self, shapes, shape):
        s = shapes[shape]
        super().__init__(
            shapes=shapes, shape=shape, pick=s["pick"], writes=s["writes"], reads=s["reads"]
        )
        self.refresh()

    @traitlets.observe("shape", "writes", "reads")
    def refresh(self, _change=None):
        s = self.shapes.get(self.shape)
        if s and all(n in s["at"] for n in [*self.writes, *self.reads]):
            self.facts = graph_facts(s, self.writes, self.reads)


@app.function(hide_code=True)
def prepared(text, passes):
    """The last function of a C++ text, after some passes, with its lines."""
    functions = tinyclang.compile_cpp(text)
    tinyopt.optimize(functions, passes)
    fn = functions[-1]
    writer = tinyclang.Writer(fn)
    lines, where = [], {}
    for line, shown in writer.lines():
        if shown is not None and shown is not fn:
            where[shown] = len(lines)
        lines.append(re.sub(r" +;", " ;", line))
    return fn, writer, lines, where


@app.function(hide_code=True)
def watch_constants(text, optimistic=True):
    """Every step of tinyopt's constant solver."""
    fn, writer, lines, where = prepared(text, ["names"])
    steps, everyone = [], {b: [i for i in b.code if i.type != "void"] for b in fn.blocks}
    ran = set()

    def note(v):
        if v == tinyopt.UNKNOWN:
            return ["wait", "?"]
        return ["bad", "varies"] if v == tinyopt.VARIES else ["ok", "= " + v.text()]

    def snap(say, now, fact, edges, todo, blocks):
        open_ = {fn.blocks[0]} | {to for _, to in edges}
        steps.append(
            {
                "say": say,
                "now": now,
                "notes": {where[i]: note(fact[i]) for b in fn.blocks for i in everyone[b]},
                "off": [where[x] for b in fn.blocks if b not in open_ for x in (b, *b.code)],
                "panels": [
                    [
                        "Look at again",
                        [
                            writer.short(i) if i.type != "void" else "the jump in " + b.name
                            for b, i in dict.fromkeys(reversed(todo))
                        ],
                    ],
                    ["Blocks to visit", [b.name for b in reversed(blocks) if b not in ran]],
                ],
            }
        )

    def watch(b, i, old, new, fact, edges, todo, blocks):
        ran.add(b)
        name = f"<code>{writer.short(i)}</code>"
        if i.op == "br":
            to = [t.name for t in tinyopt.ways_out(b) if (b, t) in edges]
            both = len(tinyopt.ways_out(b)) == 2
            if not to:
                say = "<b>The test is still unknown</b>, so no way is opened yet."
            elif both and len(to) == 1:
                say = f"<b>The test is a constant: only <code>{to[0]}</code> is opened.</b> The other way stays closed for now."
            else:
                say = f"<b>Open the way to {' and '.join(f'<code>{t}</code>' for t in to)}.</b>" + (
                    " The test varies, so both can happen." if both else ""
                )
        elif i.type == "void":
            return
        elif i.op == "phi":
            open_ = [p.name for p in i.args[1::2] if (p, b) in edges]
            say = f"<b>{name}: {'nothing is known yet' if new == tinyopt.UNKNOWN else 'it varies' if new == tinyopt.VARIES else 'always ' + new.text()}.</b> The phi only listens to open ways: {', '.join(f'<code>{p}</code>' for p in open_)}."
        else:
            text_ = (
                "it varies"
                if new == tinyopt.VARIES
                else "wait, an input is unknown"
                if new == tinyopt.UNKNOWN
                else "always " + new.text()
            )
            say = f"<b>{name}: {text_}.</b>" + (
                " So everything that uses it must be looked at again."
                if new is not old
                else " Nothing new."
            )
        snap(say, where[i], fact, edges, todo, blocks)

    fact, _runs, edges = tinyopt.solve_constants(fn, watch, optimistic)
    before = len(fn.all())
    gone = [
        i
        for b in fn.blocks
        for i in b.code
        if isinstance(fact.get(i), tinyclang.Const) and i.type != "void"
    ]
    fixed, *_ = prepared(text, ["names"])
    if optimistic:
        tinyopt.constants(fixed)
        after = len(fixed.all())
        say = f"<b>Nothing left to look at.</b> {len(gone) or 'No'} value{' is' if len(gone) == 1 else 's are'} always the same.{f' Putting that in leaves {after} of {before} instructions.' if gone else ''}"
    else:
        say = f"<b>Nothing left to look at.</b> The careful way finds {len(gone) or 'no'} constant{'' if len(gone) == 1 else 's'}."
    snap(say, -1, fact, edges, [], [])
    return {"lines": lines, "steps": steps}


@app.function(hide_code=True)
def watch_numbers(text):
    """Every step of tinyopt's value numbering."""
    fn, writer, lines, where = prepared(text, ["names", "patterns"])
    steps, notes, saved = [], {}, 0

    def watch(b, i, k, old, table, ids, memory):
        nonlocal saved
        now, panel = where[i], []
        for q, v in table.items():
            if len(q) > 3 and q[3] == "memory":
                if q[4] == memory:
                    panel.append(f"read #{q[2]} → {writer.short(v)}")
            else:
                panel.append(
                    f"{q[0]}{'' if q[2] is None else ' ' + q[2]} {' '.join('#' + str(n) for n in q[4:-1])} → {writer.short(v)}"
                )
        inputs = ", ".join(
            f"<code>{writer.short(a)}</code> is #{ids[(a.type, a.text()) if isinstance(a, tinyclang.Const) else a]}"
            for a in dict.fromkeys(i.args)
            if ((a.type, a.text()) if isinstance(a, tinyclang.Const) else a) in ids
            and not isinstance(a, tinyclang.Block)
        )
        name = f"<code>{writer.short(i)}</code>"
        if old:
            saved += 1
            notes[now] = ["ok", f"#{ids[i]}, again"]
            say = f"<b>{name} is already in the table: use <code>{writer.short(old)}</code>.</b> {inputs}."
        elif k:
            notes[now] = ["wait", f"#{ids[i]}"]
            say = f"<b>Not in the table, so {name} gets a new number, {ids[i]}.</b> {inputs}."
        elif i.op == "store":
            notes[now] = ["bad", "memory changes"]
            say = "<b>A write: forget what was read from memory.</b> It may have changed that place. Only the written value itself is known."
        elif i.op == "call":
            notes[now] = ["bad", "memory may change"]
            say = "<b>This call may write anywhere</b>, so what was read from memory is forgotten."
        elif i.op == "phi":
            notes[now] = ["wait", f"#{ids[i]}"]
            say = f"<b>A phi gets a new number, {ids[i]}.</b> Its value depends on the way we came."
        else:
            return
        steps.append(
            {
                "say": say,
                "now": now,
                "notes": dict(notes),
                "off": [],
                "panels": [["The table: calculation → who has it", panel]],
            }
        )

    tinyopt.numbers(fn, watch)
    say = (
        f"<b>Done in one walk.</b> {saved} calculation{'' if saved == 1 else 's'} can go."
        if saved
        else "<b>Done in one walk.</b> Nothing is calculated twice."
    )
    steps.append({"say": say, "now": -1, "notes": dict(notes), "off": [], "panels": []})
    return {"lines": lines, "steps": steps}


@app.function(hide_code=True)
def watch_hoist(text):
    """Every decision of tinyopt's loop-invariant code motion."""
    fn, writer, lines, where = prepared(text, ["names", "inline", "constants", "numbers", "dead"])
    steps, notes, out = [], {}, []
    short = {
        "it changes memory, in every round": "stays: writes",
        "a phi changes from round to round": "stays: changes",
        "the jump belongs here": "stays",
    }

    def watch(_b, i, ok, why, body):
        now = where[i]
        name = f"<code>{writer.short(i)}</code>" if i.type != "void" else "This line"
        note = (
            ["ok", "out"]
            if ok
            else [
                "wait",
                short.get(
                    why, "stays: needs the loop" if "made in the loop" in why else "stays: not safe"
                ),
            ]
        )
        if notes.get(now) == note:
            return
        notes[now] = note
        if not ok and "loop" not in note[1] and "safe" not in note[1]:
            return
        if not ok and "safe" in note[1]:
            note[0] = "bad"
        if ok:
            out.append(writer.short(i))
        say = f"<b>{name} {'moves out' if ok else 'stays'}.</b> {why[0].upper() + why[1:]}."
        steps.append(
            {
                "say": say,
                "now": now,
                "notes": dict(notes),
                "off": [],
                "panels": [["Now in front of the loop", list(out)]],
            }
        )

    tinyopt.hoist(fn, watch)
    say = (
        f"<b>{len(out)} instruction{' now runs' if len(out) == 1 else 's now run'} once instead of in every round.</b>"
        if out
        else "<b>Nothing can leave this loop.</b>"
        if steps
        else "<b>There is no loop here.</b>"
    )
    steps.append(
        {
            "say": say,
            "now": -1,
            "notes": dict(notes),
            "off": [],
            "panels": [["Now in front of the loop", list(out)]],
        }
    )
    return {"lines": lines, "steps": steps}


@app.class_definition(hide_code=True)
class Watch(anywidget.AnyWidget):
    """Follow an algorithm through the IR of an editable piece of C++."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg watch"), top = div("bar"), tools = div("bar"), say = div("say"), cols = div("cols"), left = div("left"), right = div("right"), note = div("err"), text = document.createElement("textarea"), ir = div("code ir"), side = div("side");
      const title = t => { const h = document.createElement("h5"); h.textContent = t; return h; };
      text.spellcheck = false; text.setAttribute("aria-label", "C++ code"); text.className = "code"; left.append(title("C++ (you can edit it)"), text, note, side); right.append(title("LLVM IR"), ir); cols.append(left, right);
      let at = model.get("start"), timer = 0, wait = 0, rows = []; const D = () => model.get("data"), n = () => (D().steps || []).length;
      Object.entries(model.get("examples")).forEach(([name, code]) => { const b = button(name, () => { halt(); at = 1; save(model, { code }); text.value = code; size(); }); b.dataset.code = code; top.append(b); });
      const [views, show] = model.get("mode") === "constants" ? choice(model, "optimistic", [[true, "Optimistic"], [false, "Careful"]]) : [[], () => {}]; if (views.length) top.append(div("gap"), ...views);
      const halt = () => { clearInterval(timer); timer = 0; play.textContent = "▶ Play"; }, go = d => { at = clamp(at + d, 1, n()); draw(); };
      const play = button("▶ Play", () => { if (timer) return halt(); if (at >= n()) at = 0; go(1); play.textContent = "❚❚ Pause"; timer = setInterval(() => { go(1); if (at >= n()) halt(); }, 1100); });
      const slider = document.createElement("input"); Object.assign(slider, { type: "range", min: 1, step: 1 }); slider.setAttribute("aria-label", "step"); slider.addEventListener("input", () => { halt(); at = +slider.value; draw(); });
      const count = document.createElement("b"), prev = button("‹ Back", () => { halt(); go(-1); }), next = button("Step ›", () => { halt(); go(1); }); tools.append(play, prev, next, slider, count);
      box.append(top, tools, say, cols); el.append(box); const size = () => { text.style.height = "0"; text.style.height = text.scrollHeight + 2 + "px"; }; text.value = model.get("code");
      text.addEventListener("input", () => { size(); halt(); clearTimeout(wait); wait = setTimeout(() => { at = 1; save(model, { code: text.value }); }, 400); });
      const build = () => { rows = (D().lines || []).map(t => { const d = div("row"), c = div("why"); d.append(irLine(t), c); return d; }); ir.replaceChildren(...rows); };
      const draw = () => { const d = D(); show(); note.textContent = d.error || ""; top.querySelectorAll("[data-code]").forEach(b => b.setAttribute("aria-pressed", b.dataset.code === model.get("code"))); if (d.error || !n()) { say.innerHTML = "<b>I can't translate this yet.</b>"; return; }
        at = clamp(at, 1, n()); slider.max = n(); slider.value = at; count.textContent = `${at} / ${n()}`; prev.disabled = at <= 1; next.disabled = at >= n(); const s = d.steps[at - 1]; say.innerHTML = s.say;
        rows.forEach((r, i) => { const w = s.notes[i]; r.classList.toggle("now", i === s.now); r.classList.toggle("off", s.off.includes(i)); r.lastChild.className = "why " + (w ? w[0] : ""); r.lastChild.textContent = w ? w[1] : ""; });
        side.replaceChildren(...s.panels.flatMap(([t, l]) => { const c = div("chips"); (l.length ? l : ["empty"]).forEach(x => c.append(span(l.length ? "chip" : "dim", x))); return [title(t), c]; }));
        if (s.now >= 0) { const r = rows[s.now], a = r.offsetTop, b = a + r.offsetHeight; if (a < ir.scrollTop + 10) ir.scrollTop = a - 50; else if (b > ir.scrollTop + ir.clientHeight - 10) ir.scrollTop = b - ir.clientHeight + 70; } };
      const off = listen(model, ["data"], () => { build(); draw(); }); const seen = new ResizeObserver(size); seen.observe(left); setTimeout(size, 50);
      return () => { halt(); off(); seen.disconnect(); };
    } };
    """
    )
    _css = (
        BASE_CSS
        + """
    .watch .left { flex: 2 1 240px; min-width: 0; } .watch .right { flex: 3.4 1 380px; min-width: 0; } .watch .gap { flex: 0 0 10px; }
    .watch textarea { width: 100%; color: inherit; border: 0; resize: none; overflow: hidden; display: block; } .watch .ir { position: relative; max-height: 520px; overflow: auto; }
    .watch .row { display: flex; gap: 8px; align-items: baseline; border-radius: 4px; } .watch .row .ln { flex: 1; min-width: 0; } .watch .row.now { background: #2f7fe02e; } .watch .row.off { opacity: .35; }
    .watch .why { flex: none; font-weight: 700; color: #8a8f98; padding-right: 5px; } .watch .why.ok { color: light-dark(#0d7f68, #3fd0b2); } .watch .why.bad { color: light-dark(#8f35a0, #d58be2); }
    .watch .side h5 { margin-top: 12px; } .watch .chips { display: flex; flex-wrap: wrap; gap: 5px; } .watch .chip { font: 11.5px ui-monospace, Menlo, Consolas, monospace; border: 1px solid #8a8f9888; border-radius: 5px; padding: 1px 6px; }
    .watch .err { color: light-dark(#c2331f, #ff8a75); font-weight: 600; margin: 4px 0; } .watch code { font-size: 12.5px; }
    """
    )
    mode = traitlets.Unicode("constants").tag(sync=True)
    examples = traitlets.Dict().tag(sync=True)
    code = traitlets.Unicode("").tag(sync=True)
    optimistic = traitlets.Bool(True).tag(sync=True)
    start = traitlets.Int(1).tag(sync=True)
    data = traitlets.Dict().tag(sync=True)

    def __init__(self, mode, examples, **more):
        super().__init__(mode=mode, examples=examples, code=next(iter(examples.values())), **more)
        self.refresh()

    @traitlets.observe("code", "optimistic")
    def refresh(self, _change=None):
        if not self.examples:
            return
        try:
            if self.mode == "constants":
                self.data = watch_constants(self.code, self.optimistic)
            else:
                self.data = {"numbers": watch_numbers, "hoist": watch_hoist}[self.mode](self.code)
        except tinyclang.CodeError as error:
            self.data = {"error": str(error)}
        except RecursionError:
            self.data = {"error": "This is nested too deeply for me."}


@app.class_definition(hide_code=True)
class Pipeline(anywidget.AnyWidget):
    """The passes of a real -O2 run that changed something, with the lines they added and removed."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg pipe"), tools = div("bar"), say = div("say"), cols = div("cols"), left = div("left"), right = div("right"), code = div("code"), S = model.get("steps"), h = document.createElement("h5"); let at = model.get("start");
      const slider = document.createElement("input"); Object.assign(slider, { type: "range", min: 0, max: S.length - 1, step: 1 }); slider.setAttribute("aria-label", "pass"); slider.addEventListener("input", () => { at = +slider.value; draw(); });
      const prev = button("‹ Back", () => { at--; draw(); }), next = button("Next pass ›", () => { at++; draw(); }); tools.append(prev, next, slider); right.append(h, code); cols.append(left, right); box.append(tools, say, cols); el.append(box);
      const top = Math.max(...S.map(s => s.mem + s.jump + s.calc));
      const rows = S.map((s, i) => { const r = div("prow"), name = span("nm", s.name), bar = div("track"), sum = s.mem + s.jump + s.calc; ["mem", "jump", "calc"].forEach(k => { const x = div("fill"); x.style.width = 100 * s[k] / top + "%"; x.style.background = C[k]; bar.append(x); }); bar.append(span("num", sum)); r.append(name, bar); r.tabIndex = 0; r.setAttribute("role", "button"); r.addEventListener("click", () => { at = i; draw(); }); r.addEventListener("keydown", e => { if (e.key === "Enter") { at = i; draw(); } }); left.append(r); return r; });
      const draw = () => { slider.value = at; prev.disabled = at === 0; next.disabled = at === S.length - 1; const s = S[at]; rows.forEach((r, i) => r.classList.toggle("on", i === at)); say.innerHTML = s.say; h.textContent = at ? `The IR after ${s.name}: + new, − gone` : "The IR as Clang wrote it";
        code.replaceChildren(...s.rows.map(([m, t]) => { const d = irLine(t); if (m !== " ") { d.classList.add(m === "+" ? "plus" : "minus"); } return d; })); const f = code.querySelector(".plus,.minus"); code.scrollTop = f ? f.offsetTop - 40 : 0; };
      draw();
    } };
    """
    )
    _css = (
        BASE_CSS
        + """
    .pipe .left { flex: 2 1 270px; min-width: 0; } .pipe .right { flex: 3 1 370px; min-width: 0; } .pipe .code { max-height: 470px; overflow: auto; position: relative; } .pipe .say { min-height: 3.6em; }
    .pipe .prow { display: flex; align-items: center; gap: 8px; padding: 3px 5px; border-radius: 5px; cursor: pointer; } .pipe .prow.on { background: #2f7fe02e; } .pipe .nm { flex: 0 0 104px; font-size: 12.5px; } .pipe .track { flex: 1; display: flex; gap: 1.5px; align-items: center; padding-right: 26px; } .pipe .fill { height: 13px; border-radius: 2px; flex: none; } .pipe .num { font: 600 12px system-ui, sans-serif; padding-left: 5px; }
    .pipe .plus { background: #2f7fe02e; border-left-color: #2f7fe0; } .pipe .minus { opacity: .6; text-decoration: line-through; border-left-color: #e0442e; } .pipe code { font-size: 12.5px; }
    """
    )
    steps = traitlets.List().tag(sync=True)
    start = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Chain(anywidget.AnyWidget):
    """A value that changes by a step in every round, and the step may change too."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg chain"), top = div("bar"), dials = div("bar"), say = div("say"), cols = div("cols"), code = div("code"), svg = make("svg"), col = ["#e07b00", "#2f7fe0", "#15a88a"], names = ["start", "step", "step of the step"];
      const pick = (n, k) => { let r = 1; for (let i = 0; i < k; i++) r = r * (n - i) / (i + 1); return r; };
      const presets = [["count: i", [0, 1, 0]], ["times 4: i * 4", [0, 4, 0]], ["sum of i", [0, 0, 1]], ["i * i", [0, 1, 2]]].map(([t, v]) => { const b = button(t, () => save(model, { parts: v })); top.append(b); return [v, b]; });
      const outs = names.map((n, k) => { const g = div("dial"), v = document.createElement("b"); v.style.color = col[k]; const add = d => () => { const p = [...model.get("parts")]; p[k] = clamp(p[k] + d, k ? -4 : -9, k ? 6 : 12); save(model, { parts: p }); }; const a = button("−", add(-1)), b = button("+", add(1)); a.setAttribute("aria-label", "less " + n); b.setAttribute("aria-label", "more " + n); g.append(span("", n), a, v, b); dials.append(g); return v; });
      const r = document.createElement("input"); Object.assign(r, { type: "range", min: 0, max: 10, step: 1 }); r.setAttribute("aria-label", "rounds"); const rv = document.createElement("b"); r.addEventListener("input", () => save(model, { n: +r.value })); const g = div("dial"); g.append(span("", "rounds n"), r, rv); dials.append(g);
      const L = div("left"), R = div("right"); L.append(code); R.append(svg); cols.append(L, R); box.append(top, dials, say, cols); el.append(box);
      const draw = () => { const [a, b, c] = model.get("parts"), n = model.get("n"), p = [a, b, c]; presets.forEach(([v, x]) => x.setAttribute("aria-pressed", String(v) === String(p))); outs.forEach((o, k) => o.textContent = p[k]); r.value = n; rv.textContent = n;
        const val = i => a + b * i + c * pick(i, 2);
        code.textContent = `x = ${a};  s = ${b};\nfor (int i = 0; i < n; i++) {\n    x += s;` + (c ? `\n    s += ${c};` : "") + "\n}\n// what is x now?";
        const V = range(11, val), hi = Math.max(1, ...V, ...range(11, i => Math.max(a, 0) + Math.max(b, 0) * i + Math.max(c, 0) * pick(i, 2))), lo = Math.min(0, ...V, ...range(11, i => Math.min(a, 0) + Math.min(b, 0) * i + Math.min(c, 0) * pick(i, 2))), Y = v => 14 + 190 * (hi - v) / (hi - lo); svg.replaceChildren(); svg.setAttribute("viewBox", "0 0 470 262");
        range(11, i => { const x = 14 + i * 41; let up = 0, dn = 0; [a, b * i, c * pick(i, 2)].forEach((v, k) => { if (!v) return; const y0 = v > 0 ? up : dn, y1 = y0 + v; if (v > 0) up = y1; else dn = y1; svg.append(make("rect", { x, y: Math.min(Y(y0), Y(y1)) + .5, width: 28, height: Math.max(1, Math.abs(Y(y0) - Y(y1)) - 1), fill: col[k], "fill-opacity": i === n ? .95 : .4, rx: 2 })); });
          svg.append(make("text", { x: x + 14, y: 224, "text-anchor": "middle", class: i === n ? "big" : "" }, V[i]), make("text", { x: x + 14, y: 241, "text-anchor": "middle", class: "dim" }, i)); });
        svg.append(make("line", { x1: 8, x2: 460, y1: Y(0), y2: Y(0), stroke: C.plain }), make("text", { x: 234, y: 257, "text-anchor": "middle", class: "dim" }, "x after 0, 1, 2, … rounds"));
        const s = (k, t) => `<b style="color:${col[k]}">${t}</b>`, par = v => v < 0 ? `(${v})` : v;
        say.innerHTML = `LLVM writes this loop as <code>{${s(0, a)},+,${s(1, b)}${c ? `,+,${s(2, c)}` : ""}}</code>. After n = ${n} rounds: ${s(0, a)} + ${s(1, par(b))} · ${n}` + (c ? ` + ${s(2, par(c))} · ${n}·${n - 1}/2` : "") + ` = <b>${val(n)}</b>. ` + (n ? "No loop needed." : "The loop never ran."); };
      return listen(model, ["parts", "n"], draw);
    } };
    """
    )
    _css = (
        BASE_CSS
        + """
    .chain .left { flex: 1 1 210px; } .chain .right { flex: 2 1 340px; min-width: 0; } .chain svg { width: 100%; max-width: 560px; display: block; } .chain svg text { font: 11.5px system-ui, sans-serif; fill: currentColor; } .chain svg .dim { opacity: .65; fill: currentColor; } .chain svg .big { font-weight: 800; font-size: 14px; }
    .chain .code { white-space: pre; font-size: 12.5px; overflow: auto; } .chain .dial { display: flex; gap: 6px; align-items: center; margin-right: 12px; } .chain .dial b { min-width: 1.4em; text-align: center; } .chain code { font-size: 13.5px; }
    """
    )
    parts = traitlets.List([0, 0, 1]).tag(sync=True)
    n = traitlets.Int(7).tag(sync=True)


@app.class_definition(hide_code=True)
class Switches(anywidget.AnyWidget):
    """Every combination of eight groups of passes, measured on three programs."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg sw"), top = div("bar"), bar = div("bar"), say = div("say"), chart = div("chart"), G = model.get("groups"), P = model.get("programs"); let on = model.get("on"), m = 0;
      const M = [["Instructions run", "run"], ["Time (cycles)", "cycles"], ["Size of the code", "size"]], ms = M.map(([t], i) => { const b = button(t, () => { m = i; draw(); }); return b; });
      const full = (1 << G.length) - 1, set = v => { on = v; draw(); };
      const gs = G.map(([name, info], i) => { const b = button(name, () => set(on ^ (1 << i))); b.title = info; bar.append(b); return b; });
      top.append(button("All on", () => set(full)), button("All off", () => set(0)), button("Best one", () => jump(1)), button("Best three", () => jump(3)), button("All but the most important", () => jump(G.length - 1, true)), div("gap"), ...ms);
      const bits = v => range(G.length, i => v >> i & 1).reduce((a, b) => a + b, 0), score = v => P.reduce((s, p) => s + p.run[v] / p.run[full], 0);
      const jump = (k, worst) => { let best = null; range(full + 1, v => { if (bits(v) === k && (best === null || (worst ? score(v) > score(best) : score(v) < score(best)))) best = v; }); set(best); };
      box.append(bar, top, say, chart); el.append(box);
      const draw = () => { gs.forEach((b, i) => b.setAttribute("aria-pressed", !!(on >> i & 1))); ms.forEach((b, i) => b.setAttribute("aria-pressed", i === m)); const key = M[m][1];
        chart.replaceChildren(...P.map(p => { const g = div("prog"), v = p[key], base = v[full], most = Math.max(...v), r = v[on] / base; const t = div("track"), f = div("fill"), one = div("one"); f.style.width = 100 * v[on] / most + "%"; one.style.left = 100 * base / most + "%"; t.append(f, one); const h = div("hd"); h.append(span("nm", p.name), span("num", `${r < 10 ? r.toFixed(2) : r.toFixed(1)} ×`)); g.append(h, t, span("dim", p.info)); return g; }));
        const off = G.filter((_, i) => !(on >> i & 1)).map(g => g[0]); say.innerHTML = (on === full ? "<b>Everything is on.</b> The line marks this result in every bar." : on === 0 ? "<b>All eight groups are off.</b>" : `<b>Off: ${off.join(", ")}.</b>`) + ` ${["Shorter bars mean less work.", "Cycles depend on this one computer, and vary by a few percent.", "A shorter bar is a smaller program."][m]}`; };
      draw();
    } };
    """
    )
    _css = (
        BASE_CSS
        + """
    .sw .gap { flex: 0 0 12px; } .sw .prog { margin: 10px 0 14px; } .sw .hd { display: flex; justify-content: space-between; } .sw .nm, .sw .num { font-weight: 700; } .sw .track { position: relative; height: 20px; background: #8a8f9826; border-radius: 4px; margin: 3px 0; } .sw .fill { height: 100%; background: #15a88a; border-radius: 4px; transition: width .25s; } .sw .one { position: absolute; top: -3px; bottom: -3px; width: 2px; background: currentColor; } .sw .dim { font-size: 12.5px; } .sw .say { min-height: 2.6em; }
    """
    )
    groups = traitlets.List().tag(sync=True)
    programs = traitlets.List().tag(sync=True)
    on = traitlets.Int(0).tag(sync=True)


@app.function(hide_code=True)
def try_passes(text, call, order):
    """Compile, run the passes one by one, and count the steps after each. Plain data for the workbench."""
    try:
        tree = ast.parse(call.strip(), mode="eval").body
        name, given = tree.func.id, [ast.literal_eval(a) for a in tree.args]
    except SyntaxError, AttributeError, ValueError:
        return {"error": "Write a call like bill([4, 12, 7], 3, 2)."}
    try:
        functions = tinyclang.compile_cpp(text)
    except tinyclang.CodeError as error:
        return {"error": str(error)}
    except RecursionError:
        return {"error": "This is nested too deeply for me."}
    fn = next((f for f in functions if f.node.name == name), None)
    if fn is None or len(given) != len(fn.params):
        return {"error": f"There is no function {name} with {len(given)} value(s)."}
    for v, p in zip(given, fn.params, strict=True):
        row = p.type == "ptr"
        if row != isinstance(v, list) or not all(
            isinstance(x, int if row else (int, float)) for x in (v if row else [v])
        ):
            return {
                "error": "A pointer needs a list of whole numbers, and everything else one number."
            }
        if row and not fn.node.params[fn.params.index(p)].type.replace("const ", "").startswith(
            "int"
        ):
            return {"error": "I can only pass rows of int."}
    given = [
        v
        if isinstance(v, list)
        else float(v)
        if p.type == "double"
        else tinyclang.wrap(int(v), p.type)
        for v, p in zip(given, fn.params, strict=True)
    ]
    rows, seen, before = [], None, None
    for k in range(len(order) + 1):
        functions = tinyclang.compile_cpp(text)
        logs = []
        tinyopt.optimize(
            functions, order[:k], lambda f, p, log, logs=logs: logs.append((f.node.name, p, log))
        )
        now = "\n\n".join(tinyclang.Writer(f).text() for f in functions)
        try:
            answer, after, count = tinyopt.run(functions, name, given, 20000)
        except tinyclang.Trap as trap:
            return {"error": str(trap)}
        except OverflowError, KeyError:
            return {"error": "This went beyond what my small machine can do."}
        if seen is None:
            seen = (answer, after)
        did = (
            [
                f"{getattr(x, 'name', None) or x.op}: {what}"
                for f, p, log in logs[-1:]
                if k
                for x, what in log
            ]
            if k
            else []
        )
        rows.append(
            {
                "name": order[k - 1] if k else "Clang",
                **count,
                "changed": now != before,
                "did": did[:6],
                "same": (answer, after) == seen or str(answer) == "nan",
            }
        )
        before = now
    shown = [re.sub(r" +;", " ;", line) for line in now.split("\n")]
    return {
        "rows": rows,
        "lines": shown,
        "answer": f"{answer:g}"
        if isinstance(answer, float)
        else str(answer if answer is not None else "nothing"),
    }


@app.function(hide_code=True)
def reached(code, call, order, rows):
    """The goals of the workbench."""
    total = [r["mem"] + r["jump"] + r["calc"] for r in rows]
    shop = code.strip() == SHOP.strip() and call.replace(" ", "") == "bill([4,12,7],3,2)"
    idle = [r["name"] for r in rows[1:] if not r["changed"]]
    useful = [r["name"] for r in rows[1:] if r["changed"]]
    return [
        [
            "The parcel shop in at most 75 steps, with only 3 passes.",
            shop and len(order) <= 3 and total[-1] <= 75,
        ],
        [
            "The parcel shop in at most 58 steps, with only 5 passes.",
            shop and len(order) <= 5 and total[-1] <= 58,
        ],
        [
            "A pass that does nothing in one place and something in another, in the same list.",
            any(n in useful for n in idle),
        ],
        [
            "A pass that makes the program run <i>more</i> steps. Change the C++ if you like.",
            any(total[k + 1] > total[k] for k in range(len(rows) - 1)),
        ],
    ]


@app.class_definition(hide_code=True)
class Bench(anywidget.AnyWidget):
    """Your C++, your list of passes."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg bench"), add = div("bar"), list = div("rows"), say = div("say"), cols = div("cols"), left = div("left"), right = div("right"), note = div("err"), text = document.createElement("textarea"), ir = div("code ir"), goals = div("goals"), call = document.createElement("input");
      const title = t => { const h = document.createElement("h5"); h.textContent = t; return h; }; text.spellcheck = false; text.className = "code"; text.setAttribute("aria-label", "C++ code"); call.className = "call"; call.setAttribute("aria-label", "What to run");
      const order = () => model.get("order"), put = o => save(model, { order: o }); let wait = 0;
      add.append(span("", "Add a pass:"), ...model.get("passes").map(p => button(p, () => { if (order().length < 12) put([...order(), p]); })), div("gap"), button("Clear", () => put([])), button("Start again", () => { save(model, { code: model.get("first")[0], call: model.get("first")[1], order: ["names"] }); text.value = model.get("code"); call.value = model.get("call"); size(); }));
      const run = div("bar"); run.append("Run", call); left.append(title("C++ (you can edit it)"), text, run, note); right.append(title("The result"), ir); cols.append(left, right); box.append(add, list, say, goals, cols); el.append(box);
      const size = () => { text.style.height = "0"; text.style.height = text.scrollHeight + 2 + "px"; }; text.value = model.get("code"); call.value = model.get("call"); text.addEventListener("input", () => { size(); clearTimeout(wait); wait = setTimeout(() => save(model, { code: text.value }), 450); }); call.addEventListener("change", () => save(model, { call: call.value }));
      const draw = () => { const d = model.get("data"); note.textContent = d.error || ""; if (d.error) { say.innerHTML = "<b>This doesn't run yet.</b> See the message next to the code."; return; } const R = d.rows, sum = r => r.mem + r.jump + r.calc, top = Math.max(...R.map(sum));
        list.replaceChildren(...R.map((r, i) => { const w = div("prow"), t = div("track"); ["mem", "jump", "calc"].forEach(k => { const f = div("fill"); f.style.width = 100 * r[k] / top + "%"; f.style.background = C[k]; t.append(f); }); t.append(span("num", sum(r))); const nm = span("nm", (i ? i + ". " : "") + r.name); w.append(nm); const b = div("mv"); if (i) { const o = order(), sw = (a, c) => { const q = [...o]; [q[a], q[c]] = [q[c], q[a]]; put(q); }; const u = button("↑", () => sw(i - 1, i - 2)), v = button("↓", () => sw(i - 1, i)), x = button("×", () => put(o.filter((_, k) => k !== i - 1))); u.disabled = i === 1; v.disabled = i === o.length; [[u, "earlier"], [v, "later"], [x, "remove"]].forEach(([z, l]) => z.setAttribute("aria-label", `${l}: ${r.name}`)); b.append(u, v, x); } w.append(b, t); const inf = div("inf"); inf.textContent = !i ? "as written" : r.changed ? r.did.length ? r.did[0] + (r.did.length > 1 ? `, and ${r.did.length > 5 ? "more" : r.did.length - 1 + " more"}` : "") : "changed another function" : "changes nothing here"; inf.title = r.did.join("\n"); w.append(inf); return w; }));
        const ok = R.every(r => r.same), a = sum(R[0]), z = sum(R[R.length - 1]); say.innerHTML = `<b>${a} steps became ${z}.</b> ${ok ? `The answer is still ${d.answer}, after every pass.` : "<b>The answer changed: you found a bug in my optimizer.</b>"}`;
        ir.replaceChildren(...d.lines.map(irLine)); goals.replaceChildren(...(d.goals || []).map(([t, ok]) => { const g = div("goal" + (ok ? " ok" : "")); g.innerHTML = (ok ? "✓ " : "○ ") + t; return g; })); };
      const off = listen(model, ["data"], draw); const seen = new ResizeObserver(size); seen.observe(left); setTimeout(size, 50); return () => { off(); seen.disconnect(); };
    } };
    """
    )
    _css = (
        BASE_CSS
        + """
    .bench .left { flex: 2 1 250px; min-width: 0; } .bench .right { flex: 3 1 380px; min-width: 0; } .bench textarea { width: 100%; color: inherit; border: 0; resize: none; overflow: hidden; display: block; } .bench .ir { max-height: 420px; overflow: auto; } .bench .gap { flex: 0 0 10px; }
    .bench .prow { display: flex; flex-wrap: wrap; align-items: center; gap: 3px 8px; padding: 3px 0; } .bench .nm { flex: 0 0 92px; } .bench .mv { flex: 0 0 82px; display: flex; gap: 3px; } .bench .mv button { padding: 0 7px; } .bench .track { flex: 2 1 160px; display: flex; gap: 1.5px; align-items: center; } .bench .fill { height: 14px; border-radius: 2px; flex-shrink: 1; } .bench .num { font-weight: 700; padding-left: 5px; } .bench .inf { flex: 1.6 1 190px; font-size: 12.5px; color: light-dark(#59606b, #a9b0ba); }
    .bench .call { font: 12.5px ui-monospace, Menlo, Consolas, monospace; width: 200px; color: inherit; background: light-dark(#fff, #14171a); border: 1px solid #8a8f9888; border-radius: 6px; padding: 4px 7px; } .bench .err { color: light-dark(#c2331f, #ff8a75); font-weight: 600; }
    .bench .goals { margin: 4px 0 14px; display: grid; gap: 5px; } .bench .goal { padding: 5px 10px; border-radius: 6px; border: 1px solid #8a8f9866; } .bench .goal.ok { border-color: #15a88a; background: #15a88a26; font-weight: 600; } .bench .say { min-height: 1.6em; }
    """
    )
    passes = traitlets.List().tag(sync=True)
    order = traitlets.List().tag(sync=True)
    code = traitlets.Unicode("").tag(sync=True)
    call = traitlets.Unicode("").tag(sync=True)
    first = traitlets.List().tag(sync=True)
    data = traitlets.Dict().tag(sync=True)

    def __init__(self, code, call, order):
        super().__init__(
            code=code, call=call, order=order, first=[code, call], passes=list(tinyopt.PASSES)
        )
        self.refresh()

    @traitlets.observe("code", "call", "order")
    def refresh(self, _change=None):
        if not self.passes:
            return
        new = try_passes(self.code, self.call, self.order)
        if "rows" in new:
            new["goals"] = reached(self.code, self.call, self.order, new["rows"])
        self.data = new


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
    # How LLVM optimizes: the algorithms behind -O2

    Between C++ and machine code, LLVM rewrites your program with a long list of small **passes**. Here you step through the algorithms of the most important ones, see why each is allowed to change your code, and switch them off in real programs to see what they are worth.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Six kinds<br/>of waste"] -->|"most of it sits<br/>in memory boxes"| B["2. Who comes first?<br/>boxes to names"]
        B -->|"facts can follow<br/>the names"| C["3. Assume the best:<br/>constants"]
        C -->|"equal facts,<br/>equal numbers"| D["4. Numbers find<br/>repeats"]
        D -->|"equal in<br/>every round"| E["5. Empty the<br/>loops"]
        E -->|"and is it<br/>worth it?"| F["6. Switch them off<br/>and measure"]
    """)
    return


@app.cell(hide_code=True)
def _():
    size = mo.ui.slider(4, 16, 1, value=8, label="shelves", show_value=True)
    return (size,)


@app.cell(hide_code=True)
def _(size):
    _words = ["apple", "pear", "plum", "fig", "kiwi", "lime"]
    _shelves = {}
    for _w in _words:
        _shelves.setdefault(sum(map(ord, _w)) % size.value, []).append(_w)
    _rows = "\n".join(f"    | {k} | {', '.join(v)} |" for k, v in sorted(_shelves.items()))
    mo.accordion(
        {
            "Optional refresher: LLVM IR in one minute": mo.md("""
    IR is the small language between C++ and the processor. The [LLVM IR lesson](llvm_ir.html) shows how it is written.

    | You see | It means |
    | :--- | :--- |
    | `%x = add i32 %a, 3` | the name `%x` gets its value here, and nowhere else in the text; `i32` is a whole number with 32 bits |
    | `alloca`, `store`, `load` | make a memory box, write to it, read it |
    | `getelementptr` | work out the address of a list element, without reading it |
    | `icmp slt i32 %a, %b` | is a less than b, as numbers with a sign? |
    | `for.body:` | a **block**: instructions that always run from top to bottom |
    | `br i1 %t, label %yes, label %no` | jump to one of two blocks |
    | `%s = phi i32 [ 0, %entry ], [ %t, %loop ]` | 0 if we came from `entry`, `%t` if we came from `loop` |
    | `select i1 %t, i32 %a, i32 %b` | a if the test is true, otherwise b, without a jump |
    | `nsw` | a promise from C++: this never overflows |
    """),
            "Optional refresher: C++ in one minute": mo.md("""
    | You see | It means |
    | :--- | :--- |
    | `int f(int x) { … }` | a function that takes a whole number and returns one |
    | `for (int i = 0; i < n; i++) { … }` | repeat for i = 0, 1, … up to n − 1 |
    | `sum += x;` | short for `sum = sum + x;` |
    | `const int* p`, then `p[2]` | p is the address of a list; take element 2, counted from 0 |
    | `*p` | the value at address p |
    """),
            "Optional refresher: hash tables": mo.vstack(
                [
                    mo.md(
                        "A **hash table** finds things without searching. A quick calculation on the word itself says on which shelf it belongs, so you only look there."
                    ),
                    size,
                    mo.md(f"""
    | shelf | words |
    | ---: | :--- |
{_rows}
    """),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. Six kinds of waste

    A parcel shop adds up its bill. The code is correct, but a tired human wrote it: **can you spot what is wasted before LLVM does?**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(f"```cpp\n{SHOP.strip()}\n```")
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This is a real `-O2` run of the newest LLVM on it. It ran 210 passes, and here are the ones that got the program further. **Step through them.** The bars count instructions for three parcels: <span style="color:#e07b00">**memory**</span>, <span style="color:#a44bb3">**jumps, calls and phis**</span>, <span style="color:#15a88a">**calculations**</span>.
    """)
    return


@app.cell(hide_code=True)
def _():
    _steps, _last = [], []
    for _s in PIPELINE:
        _now = _s["text"].split("\n")
        _rows = []
        for _op, _a, _b, _c, _d in SequenceMatcher(None, _last, _now, autojunk=False).get_opcodes():
            if _op == "equal":
                _rows += [[" ", t] for t in _now[_c:_d]]
            else:
                _rows += [["-", t] for t in _last[_a:_b] if t] + [
                    ["+" if t else " ", t] for t in _now[_c:_d]
                ]
        _steps.append(
            {
                **{k: v for k, v in _s.items() if k != "text"},
                "rows": _rows if _last else [[" ", t] for t in _now],
            }
        )
        _last = _now
    mo.ui.anywidget(Pipeline(steps=_steps, start=3))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Every pass hunts one kind of waste, and each has its own algorithm:

    | Waste | In the shop | Passes | Algorithm | Section |
    | :--- | :--- | :--- | :--- | :---: |
    | carrying values to memory and back | every variable | SROA, mem2reg | dominance frontiers | 2 |
    | asking what is already known | `factor != 1` | SCCP, CorrelatedValuePropagation | a worklist that assumes the best | 3 |
    | doing the same work twice | reading `parcels[i]` twice | EarlyCSE, GVN | hash table along the dominator tree | 4 |
    | a clumsy way to say it | `* factor` when it is 1 | InstCombine, SimplifyCFG | thousands of patterns and a worklist | 4 |
    | the same work in every round | `zone * zone` | LoopRotate, LICM, IndVarSimplify | loops from dominators; recurrences | 5 |
    | work nobody needs | `weight` | ADCE, DSE, and many others on the way | mark what is needed, delete the rest | 5 |

    Calls hide all six, so the **inliner** first copies small functions into their callers. The [compiler lesson](inside_a_compiler.html) shows how it decides.

    ## 2. Who comes first?

    To turn a box into names, LLVM must know which write a read sees. The key is **dominance**: block A dominates block B if every path from the start to B passes A. **Click blocks, then write or read x in them.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Reach(SHAPES, "loop with an if"))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The dashed ring marks a block's **dominance frontier**: the first blocks that can also be reached without it. There, the old and the new x meet, so a `phi` must choose.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: phis belong exactly on the frontier.** Say x is written at the start, and once more at the end of block $b$."
            ),
            proof(
                [
                    (
                        r"b \text{ dominates } p,\quad p \to m,\quad b \text{ does not strictly dominate } m",
                        "This is what “m is on the frontier of b” means. Strictly: b dominates m and is not m itself.",
                    ),
                    (
                        r"\text{start} \to \cdots \to b \to \cdots \to p \to m",
                        "Every path to p passes b, so this path brings the new x to m.",
                    ),
                    (
                        r"\text{start} \to \cdots \to m \quad (\text{without } b)",
                        "b does not strictly dominate m, so some path reaches m before any visit to b. It brings the old x.",
                    ),
                    (
                        r"\text{old } x,\ \text{new } x \;\Rightarrow\; \text{phi in } m",
                        "Two values arrive at one block, so a phi is needed there.",
                    ),
                    (
                        r"b \text{ strictly dominates } c \;\Rightarrow\; \text{only the new } x",
                        "In the blocks below b in the tree every path has passed b: no phi.",
                    ),
                    (
                        r"\text{first step out of } b\text{'s reach} \;=\; \text{a frontier block}",
                        "The new x can only get anywhere else through the frontier, so no other block needs the first phi.",
                    ),
                    (
                        r"\text{a phi is a write, too} \;\Rightarrow\; \text{repeat}",
                        "Its block has a frontier of its own. Repeating until nothing changes gives the iterated dominance frontier.",
                    ),
                ],
                215,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    LLVM finds the tree with an algorithm called **Semi-NCA**, and the frontier with one by Sreedhar and Gao that never builds the full list. Before that, **SROA** cuts structs and arrays into single boxes.

    A box only qualifies if nobody takes its address away: in SQLite, that was true for 16,787 of the 21,928 boxes SROA looked at. No other pass removes as many instructions there: 117,586.

    ## 3. Assume the best

    Now values have names, so a fact about a name holds wherever the name is used. `factor` starts at 1, and changes only if it is not 1. **Step through, then switch to “Careful”.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Watch("constants", KNOWN, start=9))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The careful way asks: “is `factor` always 1?” That depends on `if.then` never running, which depends on `factor` being 1. **It never gets out of this circle. The optimistic way starts inside it**, and only takes back what it can disprove.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: assuming the best is safe, and it ends.** The algorithm is called SCCP, sparse conditional constant propagation."
            ),
            proof(
                [
                    (
                        r"\text{?} \;\to\; \text{constant} \;\to\; \text{varies}",
                        "Facts only move to the right. So each value changes at most twice, and each jump is opened at most once.",
                    ),
                    (
                        r"\text{changes} \;\le\; 2 \cdot \text{values} + \text{jumps}",
                        "Only a change causes more work, so the algorithm must stop. Now: is the result true?",
                    ),
                    (
                        r"\text{suppose a final fact is false in some run}",
                        "Then look at the very first moment of that run at which something contradicts the facts.",
                    ),
                    (
                        r"\text{a jump through a closed way?}",
                        "Its test matched the facts until then, and the algorithm opened every way that fits them. Impossible.",
                    ),
                    (
                        r"\text{a phi?}",
                        "We came through an open way, with a value that matched its fact. The phi's fact covers all open ways. Impossible.",
                    ),
                    (
                        r"z = x \circ y \;?",
                        "x and y matched their facts, and the fact of z was calculated from those. Impossible.",
                    ),
                    (
                        r"\text{no first false moment} \;\Rightarrow\; \text{all facts true}",
                        "Without a first mistake there is no mistake.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    LLVM's version also tracks **ranges**: “varies, but between 0 and 9” is enough to delete a test like `x < 100`. And its interprocedural twin, IPSCCP, follows facts through function calls.

    ## 4. Numbers find repeats

    Two calculations with different names can still be equal. **Value numbering** gives every value a number, so that equal numbers mean equal values. **Step through, and look at the table.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Watch("numbers", REPEATS, start=6))
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: the same number means the same value.** We follow the order in which the walk hands out numbers."
            ),
            proof(
                [
                    (
                        r"\#(x) = \#(y) \;\Rightarrow\; x = y",
                        "Claim. A new number has only one owner, so nothing can go wrong there.",
                    ),
                    (
                        r"z = a \circ b,\quad w = c \circ d",
                        "z gets the number of an earlier w only if the table has the same operation with the same input numbers.",
                    ),
                    (
                        r"\#(a) = \#(c),\ \#(b) = \#(d) \;\Rightarrow\; a = c,\ b = d",
                        "The inputs got their numbers earlier, so the claim already holds for them.",
                    ),
                    (
                        r"z = a \circ b = c \circ d = w",
                        "The same operation on the same inputs. This is why reads need care: memory is an input, too.",
                    ),
                    (
                        r"\text{block of } w \text{ dominates block of } z",
                        "The table is only handed down the dominator tree. So w has always been calculated when we need it.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    | | EarlyCSE | GVN |
    | :--- | :--- | :--- |
    | Table | shrinks again when the walk leaves a branch | one for the whole function |
    | Reads from memory | a counter that goes up with every write | asks which write each read depends on |
    | If only one branch did the work | gives up | adds it to the other branch, so that it is always there (PRE) |
    | Price | cheap, runs often | dearer, runs once per function |

    A table only finds things that are spelled the same way. So **InstCombine** first rewrites everything into one spelling: constants to the right, `x * 8` as a shift, `x + 1 + 2` as `x + 3`.

    ### Your turn: one spelling

    `key` decides what counts as “the same” in the table. It misses `b + a` after `a + b`. **Repair it, but don't confuse `a - b` with `b - a`.**
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def key(op, left, right):
            # op is "add", "mul", "sub", "sdiv" or "shl"
            # left and right are the numbers of the two inputs
            return (op, left, right)
        """).strip(),
        language="python",
        min_height=120,
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _ops = ("add", "mul", "sub", "sdiv", "shl")
    _all = [(op, a, b) for op in _ops for a in (3, 5, 12) for b in (3, 5, 12)]
    _symbol = {"add": "+", "mul": "*", "sub": "-", "sdiv": "/", "shl": "<<"}
    _show = lambda c: f"#{c[1]} {_symbol[c[0]]} #{c[2]}"
    try:
        _keys = run_reader_code(editor.value, "key", _all)
        _wrong = _missed = None
        for _p, _x in enumerate(_all):
            for _q, _y in enumerate(_all[:_p]):
                _equal = _x[0] == _y[0] and _x[0] in ("add", "mul") and {*_x[1:]} == {*_y[1:]}
                if _keys[_p] == _keys[_q] and not _equal:
                    _wrong = _wrong or (_y, _x)
                if _keys[_p] != _keys[_q] and _equal:
                    _missed = _missed or (_y, _x)
        if _wrong:
            _text, _kind = (
                f"**Dangerous.** `{_show(_wrong[0])}` and `{_show(_wrong[1])}` get the same key, so a wrong value would be reused.",
                "danger",
            )
        elif _missed:
            _text, _kind = (
                f"**Safe, but it misses something.** `{_show(_missed[0])}` equals `{_show(_missed[1])}`, and their keys differ.",
                "warn",
            )
        else:
            _text, _kind = (
                "**All 45 calculations sorted correctly.** LLVM does the same: it swaps the inputs into a fixed order first.",
                "success",
            )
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
    def key(op, left, right):
        if op in ("add", "mul"):
            left, right = min(left, right), max(left, right)
        return (op, left, right)
    ```
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. Empty the loops

    A value that is equal in every round only needs to be calculated once. **LICM** (loop-invariant code motion) moves it in front of the loop, if that is safe. **Step through, and compare the last two examples.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Watch("hoist", MOVES, start=4))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Real LLVM gets further, because it first turns the loop around: **LoopRotate** asks “any rounds at all?” once in front, and puts the question at the bottom. Behind that first question the body certainly runs, so the division may move after all.

    ### Or don't loop at all

    Some loops only count. LLVM's **scalar evolution** describes a value by its start, its step, and how the step itself changes. **Change the numbers, and predict x before you look.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Chain())
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "**Proof: the formula replaces the loop.** x starts at $a$, its step at $b$, and the step grows by $c$ in every round."
            ),
            proof(
                [
                    (r"x_n = a + b\,n + c\,\frac{n(n-1)}{2}", "Claim: this is x after n rounds."),
                    (r"n = 0:\quad x_0 = a", "Before the first round it is true."),
                    (
                        r"x_{n+1} = x_n + (b + c\,n)",
                        "One more round adds the current step, which has grown n times by c.",
                    ),
                    (
                        r"= a + b\,(n+1) + c\left(\frac{n(n-1)}{2} + n\right)",
                        "Put in the claim for n, and sort by a, b and c.",
                    ),
                    (
                        r"\frac{n(n-1)}{2} + n = \frac{n^2 + n}{2} = \frac{(n+1)\,n}{2}",
                        "That is the claim for n + 1. So it holds for every n.",
                    ),
                ],
                215,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(
                "So this loop disappears, whether n is 10 or a billion. LLVM calculates with 33 bits here, because dividing by 2 costs one bit:"
            ),
            mo.hstack(
                [
                    mo.md(
                        "```cpp\nint sumto(int n) {\n    int s = 0;\n    for (int i = 0; i < n; i++)\n        s += i;\n    return s;\n}\n```"
                    ),
                    mo.md("""
    ```llvm
    ; only if n > 0
    %0 = add nsw i32 %n, -1
    %1 = zext nneg i32 %0 to i33
    %2 = add nsw i32 %n, -2
    %3 = zext i32 %2 to i33
    %4 = mul i33 %1, %3
    %5 = lshr i33 %4, 1
    %6 = trunc nuw i33 %5 to i32
    %7 = add i32 %n, %6
    %8 = add i32 %7, -1
    ```
    """),
                ],
                widths=[1, 1],
                wrap=True,
            ),
            mo.md("""
    The rest is sweeping up. **ADCE** believes that *everything* is useless, marks what has an effect, and follows the inputs back from there. `weight` only feeds itself, so nobody ever marks it.

    ## 6. Is it worth it?

    I built the newest LLVM and compiled three programs with every combination of eight groups of passes: 256 versions each. **Switch groups off and on.** All results are measured, not estimated.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Switches(groups=GROUPS, programs=MEASURED, on=255))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Three things stand out. **Two groups do most of the work:** `names` and `inline` alone come within 27% of the full result for the C++ program, and within 5% for the other two.

    **Passes cover for each other.** Without `names`, Lua runs only 13% more instructions, because `numbers` removes many boxes as well; without both it is 56%. **And more is not always better:** without `patterns`, SQLite runs 1% fewer.
    """)
    return


@app.cell(hide_code=True)
def _():
    def _share(values, i):
        total = 0
        for s in range(256):
            if not s >> i & 1:
                k = s.bit_count()
                weight = math.factorial(k) * math.factorial(7 - k) / math.factorial(8)
                total += weight * (values[s] - values[s | 1 << i])
        return 100 * total / (values[0] - values[255])

    _time = {
        "names": "3%",
        "inline": "9%",
        "constants": "9%",
        "patterns": "24%",
        "numbers": "15%",
        "loops": "12%",
        "dead": "5%",
        "tidy": "11%",
    }
    _order = sorted(range(8), key=lambda i: -sum(_share(p["run"], i) for p in MEASURED))
    _rows = "\n".join(
        f"    | `{GROUPS[i][0]}` | {GROUPS[i][1]} | "
        + " | ".join(
            f"{_share(p['run'], i):.0f}%".replace("-0%", "0%").replace("-", "−") for p in MEASURED
        )
        + f" | {_time[GROUPS[i][0]]} |"
        for i in _order
    )
    mo.md(f"""
    So who deserves the credit? Imagine switching the groups on one by one, in every possible order: 40,320 of them. **A group's fair share is what it saves on average.**

    | Group | Passes | {" | ".join(p["name"] for p in MEASURED)} | Compile time, SQLite |
    | :--- | :--- | ---: | ---: | ---: | ---: |
{_rows}

    The last column is each group's part of the optimizer's own time. `names` is a bargain. `patterns` costs eight times as much.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "How I measured": mo.md("""
    Clang 23 wrote the IR without optimizing it. `opt`, built from the newest LLVM source, ran `-O2` with some passes disabled, and its `llc -O2` made the machine code. Vectorizing was off everywhere, and about 45 other kinds of pass were always on, so “all off” is not `-O0`.

    Instructions were counted by the processor, an Apple M2 Max: the best of three runs. Every one of the 768 programs printed the same result. Three programs are a small sample; yours may look different.
    """)
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Putting it together: your own -O2

    These are my small versions of the passes, and they run in this page. **Add passes, change their order, edit the C++.** Each bar shows the steps after that pass.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        Bench(SHOP, "bill([4, 12, 7], 3, 2)", ["numbers", "names", "constants", "tidy"])
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Which pass is which in LLVM?": mo.md("""
    | Here | In LLVM |
    | :--- | :--- |
    | `names` | SROA with mem2reg |
    | `constants` | SCCP |
    | `patterns` | InstCombine |
    | `numbers` | EarlyCSE |
    | `hoist` | LICM |
    | `dead` | ADCE |
    | `tidy` | SimplifyCFG |
    | `inline` | the inliner, with its real prices: 5 per instruction, 25 per call, limit 225 |
    """),
            "Hint for the goals": mo.md("""
    With boxes in the way, most passes see nothing. For the second goal, `inline` has to come early, because the others look at one function at a time. For the last one, move work out of a loop that never runs.
    """),
            "Solutions": mo.md("""
    1. `names`, `constants`, `dead`: 72 steps.
    2. `inline`, `names`, `constants`, `dead`, `tidy`: 57 steps.
    3. `numbers`, `names`, `numbers`: the first one finds little behind the boxes, so try `constants`, `names`, `constants`.
    4. `names`, `hoist` on the shop, with the call `bill([4], 0, 2)`: `zone * zone` is now calculated although there are no rounds.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Read the code, and try the real one

    All of this is in one file of about 550 lines. It needs `tinyclang.py`, which turns C++ into IR.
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
    from tinyclang import Writer, compile_cpp
    from tinyopt import optimize, run

    code = "int twice(int a, int b) { return (a + b) * (b + a); }"
    functions = optimize(compile_cpp(code), ["names", "numbers"])
    print(Writer(functions[0]).text())        # one add, one mul
    print(run(functions, "twice", [3, 4])[0])  # 49
    ```
    """),
                    "Frontier": mo.md(f"```python\n{part('def frontier', '# ------')}\n```"),
                    "Numbers": mo.md(
                        f"```python\n{part('def key', 'def harmless')}\n```\n```python\n{part('def numbers', '# ------')}\n```"
                    ),
                    "Dead code": mo.md(f"```python\n{part('def dead', '# ------')}\n```"),
                    "The real opt": mo.md("""
    ```bash
    # IR that is ready to be optimized, but is not yet
    clang++ -S -emit-llvm -O2 -Xclang -disable-llvm-passes shop.cpp -o shop.ll

    opt -S -passes='default<O2>' -print-changed shop.ll           # every change
    opt -S -passes='sroa,early-cse,instcombine' shop.ll           # your own list
    opt -S -passes='default<O2>' -opt-disable=licm,gvn shop.ll    # switch passes off
    opt -disable-output -passes='default<O2>' -time-passes shop.ll
    ```
    """),
                }
            ),
            mo.hstack(
                [
                    mo.download(TINYOPT.encode(), filename="tinyopt.py", label="tinyopt.py"),
                    mo.download(TINYCLANG.encode(), filename="tinyclang.py", label="tinyclang.py"),
                ],
                justify="start",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Check yourself

    Drag each piece of waste to the pass that removes it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Who removes it?",
            left=[
                "a variable that lives in a memory box",
                "a test that is false in every run",
                "a + b, and later b + a",
                "zone * zone inside a loop",
                "a loop that adds up 0, 1, 2, …",
                "a sum that nobody reads",
            ],
            right=[
                "LICM: loop-invariant code motion",
                "ADCE: mark what is needed",
                "SROA and mem2reg: dominance frontiers",
                "EarlyCSE and GVN: value numbers",
                "SCCP: assume the best",
                "scalar evolution: a formula",
            ],
            correct_matches={0: 2, 1: 4, 2: 3, 3: 0, 4: 5, 5: 1},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** everything that depends on the processor, such as vectorizing, scheduling and registers. The [compiler lesson](inside_a_compiler.html) covers these.

    **Sources:** LLVM's source code from 31 December 2026 (version 24 in development, commit [1a3ebc5](https://github.com/llvm/llvm-project/tree/1a3ebc53ea7c52dbc5e3e8b77807b2533f70f607)): the [list of passes](https://github.com/llvm/llvm-project/blob/1a3ebc53ea7c52dbc5e3e8b77807b2533f70f607/llvm/lib/Passes/PassBuilderPipelines.cpp), [mem2reg](https://github.com/llvm/llvm-project/blob/1a3ebc53ea7c52dbc5e3e8b77807b2533f70f607/llvm/lib/Transforms/Utils/PromoteMemoryToRegister.cpp), [the SCCP solver](https://github.com/llvm/llvm-project/blob/1a3ebc53ea7c52dbc5e3e8b77807b2533f70f607/llvm/lib/Transforms/Utils/SCCPSolver.cpp), [EarlyCSE](https://github.com/llvm/llvm-project/blob/1a3ebc53ea7c52dbc5e3e8b77807b2533f70f607/llvm/lib/Transforms/Scalar/EarlyCSE.cpp), [GVN](https://github.com/llvm/llvm-project/blob/1a3ebc53ea7c52dbc5e3e8b77807b2533f70f607/llvm/lib/Transforms/Scalar/GVN.cpp), [LICM](https://github.com/llvm/llvm-project/blob/1a3ebc53ea7c52dbc5e3e8b77807b2533f70f607/llvm/lib/Transforms/Scalar/LICM.cpp) and [scalar evolution](https://github.com/llvm/llvm-project/blob/1a3ebc53ea7c52dbc5e3e8b77807b2533f70f607/llvm/lib/Analysis/ScalarEvolution.cpp). LLVM's [guide to its passes](https://llvm.org/docs/Passes.html) lists them all.
    """)
    return


if __name__ == "__main__":
    app.run()
