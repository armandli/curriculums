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
# title = "Inside a compiler: GCC and Clang"
# summary = "Follow one function from text to machine code, break it like a tired human, plant bugs in the compiler, and see which part makes it fast, helpful, correct and safe."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Inside a compiler")

with app.setup:
    import json
    import sys
    import types
    from difflib import SequenceMatcher
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour: blue = front end, orange = middle, purple = back end, green = caught or good, red = missed or bad.

    TINYC = r'''"""tinyc: a small compiler for a small part of C, built like the big ones.

    python tinyc.py file.c          print x86-64 assembly
    python tinyc.py file.c --all    print every form on the way

Language: functions, whole numbers, + - * / %, comparisons, if, while, for, return.
"""

import sys
from copy import deepcopy
from dataclasses import dataclass, field

KEYWORDS = ("int", "if", "else", "while", "for", "return")
SYMBOLS = ("<=", ">=", "==", "!=", "+=", "-=", "*=", "++", "--", *"+-*/%<>=(){},;:!&|")


# ---- problems: what went wrong, where, and how to repair it


@dataclass
class Problem:
    kind: str  # error or warning
    start: int
    end: int
    text: str
    fix: tuple | None = None  # (start, end, new text)
    note: tuple | None = None  # (position, text)


@dataclass
class Care:  # the tricks that make messages helpful; switch one off to see why it exists
    place: bool = True  # a missing symbol belongs after the previous token
    spell: bool = True  # compare unknown words with known ones
    resync: bool = True  # after an error, skip to a safe point
    remember: bool = True  # complain about a broken name only once


class Lost(Exception):  # noqa: N818
    """The parser can't make sense of this statement."""


def distance(a, b):
    """How many slips turn a into b: insert, delete, replace, or swap two neighbours."""
    rows = [list(range(len(b) + 1))]
    for i in range(1, len(a) + 1):
        row = [i]
        for j in range(1, len(b) + 1):
            best = min(rows[i - 1][j] + 1, row[j - 1] + 1, rows[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, rows[i - 2][j - 2] + 1)
            row.append(best)
        rows.append(row)
    return rows[-1][-1]


def closest(word, known):
    """The known word nearest to `word`, or None if all are too far (GCC's rule: about a third of the length)."""
    best = min(known, key=lambda k: distance(word, k), default=None)
    if best is None:
        return None
    long, short = max(len(word), len(best)), min(len(word), len(best))
    limit = 0 if long <= 1 else max(long // 3, 1) if long - short <= 1 else (long + 2) // 3
    return best if distance(word, best) <= limit else None


# ---- lexer: characters to tokens


@dataclass
class Token:
    kind: str  # word, number, symbol, end
    text: str
    start: int
    end: int


def lex(text, problems):
    tokens, i = [], 0
    while i < len(text):
        c, start = text[i], i
        if c.isspace():
            i += 1
        elif text.startswith("//", i):
            i = (text + "\n").index("\n", i)
        elif c.isascii() and (c.isalpha() or c == "_"):
            while i < len(text) and text[i].isascii() and (text[i].isalnum() or text[i] == "_"):
                i += 1
            tokens.append(Token("word", text[start:i], start, i))
        elif c in "0123456789":
            while i < len(text) and text[i] in "0123456789":
                i += 1
            if int(text[start:i]) > 2**31 - 1:
                problems.append(Problem("error", start, i, "this number does not fit into an int"))
            tokens.append(Token("number", text[start:i], start, i))
        else:
            symbol = next((s for s in SYMBOLS if text.startswith(s, i)), None)
            i += len(symbol or c)
            if symbol:
                tokens.append(Token("symbol", symbol, start, i))
            else:
                problems.append(Problem("error", start, i, f"stray '{c}' in program"))
    tokens.append(Token("end", "", len(text), len(text)))
    return tokens


# ---- parser and meaning: tokens to a tree. A node is (kind, position, parts...)

LEVELS = (("==", "!="), ("<", "<=", ">", ">="), ("+", "-"), ("*", "/", "%"))


class Parser:
    def __init__(self, text, care=None):
        self.text, self.care, self.problems = text, care or Care(), []
        self.tokens = lex(text, self.problems)
        self.at, self.scopes, self.blocks = 0, [{}], []
        self.count, self.functions, self.used = 0, {}, set()

    @property
    def now(self):
        return self.tokens[self.at]

    def next(self):
        token = self.now
        self.at = min(self.at + 1, len(self.tokens) - 1)
        return token

    def report(self, start, end, text, fix=None, note=None, kind="error"):
        self.problems.append(Problem(kind, start, max(end, start + 1), text, fix, note))

    def expect(self, symbol, after, opened=None):
        if self.now.text == symbol:
            return self.next()
        note = (opened, f"to match this '{self.text[opened]}'") if opened is not None else None
        if not self.care.place:  # blame whatever comes next
            found = f"'{self.now.text}'" if self.now.text else "end of file"
            self.report(self.now.start, self.now.end, f"unexpected {found}", note=note)
            raise Lost
        if symbol == ";" and self.now.text in (":", ","):  # neighbours on the keyboard
            wrong = self.next()
            self.report(wrong.start, wrong.end, f"expected ';' {after}", (wrong.start, wrong.end, ";"))
            return wrong
        end = self.tokens[self.at - 1].end if self.at else 0
        self.report(end, end + 1, f"expected '{symbol}' {after}", (end, end, symbol), note)
        return None  # pretend it was there

    def recover(self):
        """Find a place where a new statement can start."""
        if not self.care.resync:
            self.next()
            return
        while self.now.kind != "end" and self.now.text != "}":
            if self.now.text in KEYWORDS and self.tokens[self.at - 1].text in (";", "{", "}"):
                return
            if self.next().text == ";":
                return

    # names

    def declare(self, token):
        if token.text in self.scopes[-1]:
            old = self.scopes[-1][token.text][1]
            self.report(token.start, token.end, f"'{token.text}' already exists here", note=(old, "first one is here"))
        self.count += 1
        unique = token.text if all(token.text not in s for s in self.scopes) and token.text not in self.used else f"{token.text}_{self.count}"
        self.used.add(unique)
        self.scopes[-1][token.text] = (unique, token.start)
        return unique

    def lookup(self, token):
        for scope in reversed(self.scopes):
            if token.text in scope:
                return scope[token.text][0]
        known = {name: entry for scope in self.scopes for name, entry in scope.items() if entry[1] >= 0}
        guess = closest(token.text, known) if self.care.spell else None
        hint = f"; did you mean '{guess}'?" if guess else ""
        fix = (token.start, token.end, guess) if guess else None
        note = (known[guess][1], f"'{guess}' is declared here") if guess else None
        self.report(token.start, token.end, f"'{token.text}' is not declared{hint}", fix, note)
        unique = known[guess][0] if guess else token.text
        if self.care.remember:
            self.scopes[0][token.text] = (unique, -1)
        return unique

    # statements

    def program(self):
        """One or more functions. The last one is the main one; it may call the others."""
        found = [self.function()]
        while self.now.text == "int":
            found.append(self.function())
        if self.now.kind != "end":
            self.report(self.now.start, self.now.end, "expected the end of the file: one '}' too many?")
        return ("program", 0, found)

    def function(self):
        self.used, self.scopes = set(), [{}]
        self.expect_word("int")
        name = self.name("a function name")
        if name.text in self.functions:
            self.report(name.start, name.end, f"there already is a function '{name.text}'")
        opened = self.now.start
        self.expect("(", "after the function name")
        params = []
        while self.now.text not in (")", "{") and self.now.kind != "end":
            self.expect_word("int")
            params.append(self.declare(self.name("a parameter name")))
            if self.now.text not in (")", "{"):
                self.expect(",", "between parameters")
        self.expect(")", "after the parameters", opened)
        if len(params) > 6:
            self.report(name.start, name.end, "this small compiler can pass at most 6 values to a function")
        self.functions[name.text] = (len(params), name.start)
        body = self.block()
        return ("function", name.start, name.text, params, body)

    def name(self, what):
        if self.now.kind == "word" and self.now.text not in KEYWORDS:
            return self.next()
        self.report(self.now.start, self.now.end, f"expected {what}")
        raise Lost

    def expect_word(self, word):
        if self.now.text == word:
            return self.next()
        if self.care.spell and self.now.kind == "word" and closest(self.now.text, [word]):
            return self.misspelt(word)
        self.report(self.now.start, self.now.end, f"expected '{word}'")
        raise Lost

    def misspelt(self, word):
        t = self.now
        self.report(t.start, t.end, f"unknown word '{t.text}'; did you mean '{word}'?", (t.start, t.end, word))
        self.tokens[self.at] = Token("word", word, t.start, t.end)
        return self.next()

    def block(self, new_scope=True):
        opened = self.expect("{", "before the body")
        if new_scope:
            self.scopes.append({})
        here = self.now.start
        body = []
        while self.now.text != "}" and self.now.kind != "end":
            before = self.at
            try:
                body.append(self.statement())
            except Lost:
                self.recover()
            if self.at == before:
                self.next()
        if self.now.kind == "end":
            where = opened.start if opened else 0
            self.report(self.now.start - 1, self.now.start, "expected '}' before the end of the file", note=self.unclosed(where))
        else:
            if opened:
                self.blocks.append((opened.start, self.now.start))
            self.next()
        if new_scope:
            self.scopes.pop()
        return ("block", here, body)

    def unclosed(self, outer):
        """People indent what they mean: find a block whose braces don't line up."""

        def indent(at):
            line = self.text[self.text.rfind("\n", 0, at) + 1 :]
            return len(line) - len(line.lstrip())

        for start, end in self.blocks:
            if self.care.place and indent(start) != indent(end):
                return (start, "this '{' is probably the open one: its '}' has a different indentation")
        return (outer, "to match this '{'")

    def statement(self):
        t = self.now
        following = self.tokens[min(self.at + 1, len(self.tokens) - 1)]
        if t.kind == "word" and t.text not in (*KEYWORDS, *self.functions) and self.care.spell:  # `retrun x`, `whlie (`
            starts = following.kind in ("word", "number") or following.text == "("
            word = closest(t.text, KEYWORDS) if starts else None
            if word:
                self.misspelt(word)
                self.at -= 1
        t = self.now
        if t.text == "{":
            return self.block()
        if t.text == "if":
            self.next()
            test = self.condition("if")
            then = self.statement()
            if self.now.kind == "word" and self.now.text not in KEYWORDS and self.care.spell and closest(self.now.text, ["else"]):
                self.misspelt("else")
                return ("if", t.start, test, then, self.statement())
            other = None
            if self.now.text == "else":
                self.next()
                other = self.statement()
            return ("if", t.start, test, then, other)
        if t.text == "while":
            self.next()
            test = self.condition("while")
            return ("while", t.start, test, self.statement())
        if t.text == "for":
            self.next()
            opened = self.now.start
            self.expect("(", "after 'for'")
            self.scopes.append({})
            try:
                first = self.simple()
                self.expect(";", "after the start of the loop")
                test = self.expression()
                self.expect(";", "after the test of the loop")
                step = self.simple()
                self.expect(")", "after the step of the loop", opened)
                return ("for", t.start, first, test, step, self.statement())
            finally:
                self.scopes.pop()
        if t.text == "return":
            self.next()
            value = self.expression()
            self.expect(";", "after the return value")
            return ("return", t.start, value)
        node = self.simple()
        self.expect(";", "at the end of the statement")
        return node

    def condition(self, word):
        opened = self.now.start
        self.expect("(", f"after '{word}'")
        test = self.expression()
        if self.now.text == "=" and self.care.spell:
            t = self.next()
            self.report(t.start, t.end, "'=' stores a value; did you mean '=='?", (t.start, t.end, "=="), kind="warning")
            test = ("set", t.start, test, self.expression())
        self.expect(")", "after the condition", opened)
        return test

    def simple(self):
        """A declaration or a change of a variable, without the semicolon."""
        t = self.now
        if t.text == "int":
            self.next()
            name = self.name("a name after 'int'")
            if self.care.remember:  # known even if the rest is broken
                unique = self.declare(name)
            value = None
            if self.now.text == "=":
                self.next()
                value = self.expression()
            if not self.care.remember:
                unique = self.declare(name)
            return ("declare", t.start, unique, value)
        if t.kind != "word" or t.text in KEYWORDS:
            self.report(t.start, t.end, f"expected a statement before '{t.text or 'end of file'}'")
            raise Lost
        self.next()
        op = self.now
        if op.text == "(":
            return self.call(t)
        variable = self.lookup(t)
        if op.text in ("++", "--"):
            self.next()
            return ("assign", t.start, variable, ("binary", t.start, op.text[0], ("name", t.start, variable), ("number", op.start, 1)))
        if op.text in ("+=", "-=", "*="):
            self.next()
            return ("assign", t.start, variable, ("binary", t.start, op.text[0], ("name", t.start, variable), self.expression()))
        if op.text != "=":
            self.report(op.start, op.end, f"expected '=' after '{t.text}'")
            raise Lost
        self.next()
        return ("assign", t.start, variable, self.expression())

    # expressions: one loop per level, from weak to strong

    def expression(self, level=0):
        if level == len(LEVELS):
            return self.single()
        left = self.expression(level + 1)
        while self.now.text in LEVELS[level] or self.swapped(level):
            op = self.next()
            left = ("binary", op.start, op.text, left, self.expression(level + 1))
        return left

    def swapped(self, level):
        """`=<` and `=>` are slips for `<=` and `>=`."""
        a, b = self.now, self.tokens[min(self.at + 1, len(self.tokens) - 1)]
        if not (self.care.spell and "<" in LEVELS[level] and a.text == "=" and b.text in "<>" and b.text and a.end == b.start):
            return False
        self.report(a.start, b.end, f"'={b.text}' is not an operator; did you mean '{b.text}='?", (a.start, b.end, b.text + "="))
        self.tokens[self.at : self.at + 2] = [Token("symbol", b.text + "=", a.start, b.end)]
        return True

    def single(self):
        t = self.now
        if t.kind == "number":
            self.next()
            return ("number", t.start, wrap(int(t.text)))
        if t.kind == "word" and t.text not in KEYWORDS:
            self.next()
            if self.now.text == "(":
                return self.call(t)
            return ("name", t.start, self.lookup(t))
        if t.text == "(":
            self.next()
            inside = self.expression()
            self.expect(")", "after the expression", t.start)
            return inside
        if t.text == "+":
            self.next()
            return self.single()
        if t.text == "-":
            self.next()
            return ("binary", t.start, "-", ("number", t.start, 0), self.single())
        self.report(t.start, t.end, f"expected a value before '{t.text}'" if t.text else "expected a value before the end of the file")
        raise Lost


    def call(self, name):
        opened, args = self.next().start, []
        while self.now.text != ")" and self.now.kind != "end":
            args.append(self.expression())
            if self.now.text != ")":
                if self.expect(",", "between the values") is None:
                    break
        self.expect(")", "after the values", opened)
        known = self.functions.get(name.text)
        if known is None:
            guess = closest(name.text, self.functions) if self.care.spell else None
            hint, fix = (f"; did you mean '{guess}'?", (name.start, name.end, guess)) if guess else ("", None)
            self.report(name.start, name.end, f"there is no function '{name.text}'{hint}", fix)
        elif known[0] != len(args):
            note = (known[1], f"'{name.text}' is declared here")
            self.report(name.start, name.end, f"'{name.text}' needs {known[0]} values, but gets {len(args)}", note=note)
        return ("call", name.start, name.text, args)


def parse(text, care=None):
    """The tree (or None) and all problems."""
    parser = Parser(text, care)
    try:
        tree = parser.program()
    except Lost:
        tree = None
    return tree, sorted(parser.problems, key=lambda p: p.start), parser.tokens


# ---- intermediate form: simple steps in blocks, joined by jumps


def wrap(value):
    return (value + 2**31) % 2**32 - 2**31


def compute(op, a, b):
    if op in ("/", "%"):
        if b == 0 or (a == -(2**31) and b == -1):
            raise ZeroDivisionError
        q = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
        return q if op == "/" else a - q * b
    return {
        "+": lambda: wrap(a + b),
        "-": lambda: wrap(a - b),
        "*": lambda: wrap(a * b),
        "<": lambda: int(a < b),
        "<=": lambda: int(a <= b),
        ">": lambda: int(a > b),
        ">=": lambda: int(a >= b),
        "==": lambda: int(a == b),
        "!=": lambda: int(a != b),
    }[op]()


@dataclass
class Step:
    op: str  # an operator, copy, call, phi, jump, branch, return, note
    to: str | None
    args: list  # names or numbers
    line: int
    goes: list = field(default_factory=list)  # target blocks; for phi: where each argument comes from
    callee: str | None = None

    def __str__(self):
        a = [str(x) for x in self.args]
        match self.op:
            case "copy":
                return f"{self.to} = {a[0]}"
            case "call":
                return f"{self.to} = {self.callee}({', '.join(a)})"
            case "note":
                return f"# {self.goes[0]} is {a[0]}"
            case "phi":
                return f"{self.to} = phi(" + ", ".join(f"{v} from {b}" for v, b in zip(a, self.goes, strict=True)) + ")"
            case "jump":
                return f"goto {self.goes[0]}"
            case "branch":
                return f"if {a[0]} goto {self.goes[0]} else {self.goes[1]}"
            case "return":
                return f"return {a[0]}"
        return f"{self.to} = {a[0]} {self.op} {a[1]}"


@dataclass
class Function:
    name: str
    params: list
    blocks: dict  # name -> steps; the last step of a block jumps, branches or returns
    helpers: dict = field(default_factory=dict)  # the functions that this one may call
    ssa: bool = False

    def before(self):
        came = {b: [] for b in self.blocks}
        for b, steps in self.blocks.items():
            for target in dict.fromkeys(steps[-1].goes):
                came[target].append(b)
        return came

    def __str__(self):
        out = [f"{self.name}({', '.join(self.params)}):"]
        for b, steps in self.blocks.items():
            out += [f"{b}:"] + [f"  {s}" for s in steps]
        return "\n".join(out)


def lower(tree, text):
    """Flatten the tree of every function. Returns the last one; it knows the others as helpers."""
    helpers = {}
    for node in tree[2]:
        fn = lower_function(node, text)
        fn.helpers = dict(helpers)
        helpers[fn.name] = fn
    return fn


def lower_function(tree, text):
    """Every operation gets a name for its result."""
    fn = Function(tree[2], list(tree[3]), {"start": []})
    here, temps, labels = "start", 0, 0

    def line(node):
        return text.count("\n", 0, node[1]) + 1

    def emit(op, to, args, node, goes=(), callee=None):
        if not fn.blocks[here] or fn.blocks[here][-1].op not in ("jump", "branch", "return"):
            fn.blocks[here].append(Step(op, to, args, line(node), list(goes), callee))

    def label(*names):
        nonlocal labels
        labels += 1
        return [f"{n}{labels}" for n in names]

    def go(name):
        nonlocal here
        here = name
        fn.blocks[name] = []

    def value(node, to=None):
        nonlocal temps
        if node[0] in ("number", "name"):
            if to is None:
                return node[2]
            emit("copy", to, [node[2]], node)
            return to
        parts = [value(x) for x in (node[3] if node[0] == "call" else node[3:5])]
        if to is None:
            temps += 1
            to = f"t{temps}"
        if node[0] == "call":
            emit("call", to, parts, node, callee=node[2])
            return to
        a, b = parts
        emit(node[2], to, [a, b], node)
        return to

    def walk(node):
        kind = node[0]
        if kind == "block":
            for child in node[2]:
                walk(child)
        elif kind == "declare":
            if node[3] is None:
                emit("copy", node[2], ["unset"], node)
            else:
                value(node[3], node[2])
        elif kind == "assign":
            value(node[3], node[2])
        elif kind == "call":
            value(node)
        elif kind == "return":
            emit("return", None, [value(node[2])], node)
            go(label("after")[0])
        elif kind == "if":
            yes, no, end = label("then", "else", "end")
            emit("branch", None, [test(node[2])], node, [yes, no if node[4] else end])
            go(yes)
            walk(node[3])
            emit("jump", None, [], node, [end])
            if node[4]:
                go(no)
                walk(node[4])
                emit("jump", None, [], node, [end])
            go(end)
        else:  # while, for
            first, check, step, body = (None, node[2], None, node[3]) if kind == "while" else node[2:]
            if first:
                walk(first)
            loop, inside, end = label("loop", "body", "end")
            emit("jump", None, [], node, [loop])
            go(loop)
            emit("branch", None, [test(check)], node, [inside, end])
            go(inside)
            walk(body)
            if step:
                walk(step)
            emit("jump", None, [], node, [loop])
            go(end)

    def test(node):
        if node[0] == "set":  # if (x = 0)
            if node[2][0] == "name":
                return value(node[3], node[2][2])
            return value(node[3])
        return value(node)

    walk(tree[4])
    emit("return", None, [0], ("end", len(text)))
    drop_unreachable(fn)
    return fn


def unset_reads(fn):
    """Lines that may read a variable before it was set."""
    state = {b: None for b in fn.blocks}
    state["start"] = frozenset()
    work, found = ["start"], {}
    while work:
        b = work.pop()
        unset = set(state[b])
        for s in fn.blocks[b]:
            for a in s.args:
                if a in unset:
                    found.setdefault(a, s.line)
            if s.to:
                (unset.add if s.args == ["unset"] else unset.discard)(s.to)
        for t in fn.blocks[b][-1].goes:
            new = frozenset(unset) | (state[t] or frozenset())
            if new != state[t]:
                state[t] = new
                work.append(t)
    return found


def unset_warnings(fn, text):
    found = []
    for name, line in unset_reads(fn).items():
        start = sum(len(x) + 1 for x in text.split("\n")[: line - 1])
        row = text[start:].split("\n")[0]
        at = start + len(row) - len(row.lstrip())
        found.append(Problem("warning", at, start + len(row), f"'{name}' may be used before it has a value"))
    return found


# ---- helpers on the graph of blocks


def drop_unreachable(fn):
    seen, work = set(), ["start"]
    while work:
        b = work.pop()
        if b not in seen:
            seen.add(b)
            work += fn.blocks[b][-1].goes
    fn.blocks = {b: s for b, s in fn.blocks.items() if b in seen}
    for steps in fn.blocks.values():
        for s in steps:
            if s.op == "phi":
                keep = [i for i, b in enumerate(s.goes) if b in seen]
                s.args, s.goes = [s.args[i] for i in keep], [s.goes[i] for i in keep]


def dominators(fn):
    """For each block, the blocks that every path to it must pass."""
    came = fn.before()
    dom = {b: set(fn.blocks) for b in fn.blocks}
    dom["start"] = {"start"}
    changed = True
    while changed:
        changed = False
        for b in fn.blocks:
            if b != "start":
                new = {b} | set.intersection(*(dom[p] for p in came[b]))
                if new != dom[b]:
                    dom[b], changed = new, True
    return dom


def loops(fn):
    """(entry, blocks) of each loop, inner loops first."""
    dom, came, found = dominators(fn), fn.before(), {}
    for b, steps in fn.blocks.items():
        for head in steps[-1].goes:
            if head in dom[b]:
                inside, work = found.setdefault(head, {head}), [b]
                while work:
                    x = work.pop()
                    if x not in inside:
                        inside.add(x)
                        work += came[x]
    return sorted(found.items(), key=lambda item: len(item[1]))


def live_at_start(fn):
    """Names whose value is still needed when a block starts. A phi reads at the end of the block it comes from."""
    live = {b: set() for b in fn.blocks}
    changed = True
    while changed:
        changed = False
        for b in reversed(list(fn.blocks)):
            now = live_at_end(fn, b, live)
            for s in reversed(fn.blocks[b]):
                now.discard(s.to)
                if s.op != "phi":
                    now |= {a for a in s.args if isinstance(a, str)}
            if now != live[b]:
                live[b], changed = now, True
    return live


def live_at_end(fn, b, live):
    now = set()
    for t in fn.blocks[b][-1].goes:
        now |= live[t]
        for s in fn.blocks[t]:
            if s.op == "phi":
                now |= {a for a, g in zip(s.args, s.goes, strict=True) if g == b and isinstance(a, str)}
    return now


# ---- passes. Each takes a function and changes it


def name_once(fn):
    """SSA: give every value its own name. Where two values can arrive, a phi picks one."""
    for steps in fn.blocks.values():
        for s in steps:
            s.args = [0 if a == "unset" else a for a in s.args]
    dom, came, live = dominators(fn), fn.before(), live_at_start(fn)
    parent = {b: max(dom[b] - {b}, key=lambda d: len(dom[d]), default=None) for b in fn.blocks}
    edge = {b: set() for b in fn.blocks}  # where b's influence ends
    for b, preds in came.items():
        for p in preds if len(preds) > 1 else ():
            while p != parent[b] and p is not None:
                edge[p].add(b)
                p = parent[p]
    places = {p: {"start"} for p in fn.params}
    for b, steps in fn.blocks.items():
        for s in steps:
            if s.to:
                places.setdefault(s.to, set()).add(b)
    many = {v for v in places if sum(s.to == v for steps in fn.blocks.values() for s in steps) + (v in fn.params) > 1}
    phis = {}
    for v in sorted(many):
        work, done = list(places[v]), set()
        while work:
            for e in sorted(edge[work.pop()]):
                if e not in done and v in live[e]:
                    done.add(e)
                    work.append(e)
                    phis[e, v] = Step("phi", v, [v] * len(came[e]), fn.blocks[e][0].line, list(came[e]))
    for (b, _), s in reversed(phis.items()):
        fn.blocks[b].insert(0, s)
    names = dict.fromkeys(many, 0)

    def rename(b, now):
        now = dict(now)
        for s in fn.blocks[b]:
            if s.op != "phi":
                s.args = [now.get(a, a) if a not in many else now.get(a, 0) for a in s.args]
            if s.to in many:
                names[s.to] += 1
                new = f"{s.to}.{names[s.to]}"
                now[s.to], s.to = new, new
        for t in fn.blocks[b][-1].goes:
            for s in fn.blocks[t]:
                if s.op == "phi":
                    s.args = [now.get(v, 0) if g == b and v in many else v for v, g in zip(s.args, s.goes, strict=True)]
        for child in fn.blocks:
            if parent[child] == b:
                rename(child, now)

    rename("start", {p: p for p in fn.params})
    fn.ssa = True


def add_notes(fn):
    """For the debugger: note which value each variable of the source has from here on. Notes must never change the code."""

    def variable(name):
        return None if name in taken else name.split(".")[0]

    taken = {s.to for steps in fn.blocks.values() for s in steps if s.to and s.to[0] == "t" and s.to[1:].isdigit()}
    for b, steps in fn.blocks.items():
        out, waiting = [], [Step("note", None, [p], steps[0].line, [p]) for p in fn.params] if b == "start" else []
        for s in steps:
            if s.op != "phi":
                out += waiting
                waiting = []
            out.append(s)
            if s.to and variable(s.to):
                waiting.append(Step("note", None, [s.to], s.line, [variable(s.to)]))
        fn.blocks[b] = out


def replace(fn, old, new):
    for steps in fn.blocks.values():
        for s in steps:
            s.args = [new if a == old else a for a in s.args]


def easier(op, a, b):
    """A simpler value that is always equal, or None."""
    if isinstance(a, int) and isinstance(b, int):
        try:
            return compute(op, a, b)
        except ZeroDivisionError:
            return None  # keep it: the program must still fail at run time
    if (op in "+-" and b == 0) or (op in "*/" and b == 1):
        return a
    if (op == "+" and a == 0) or (op == "*" and a == 1):
        return b
    if (op == "*" and 0 in (a, b)) or (op == "-" and a == b):
        return 0
    return None


def size(fn):
    return sum(s.op not in ("phi", "jump", "note") for steps in fn.blocks.values() for s in steps)


def inline(fn, limit=12, room=300):
    """Replace a call by the body of the function, if the body is small."""
    number = 0
    todo = list(fn.blocks)
    while todo:
        b = todo.pop(0)
        for i, s in enumerate(fn.blocks[b]):
            body = fn.helpers.get(s.callee) if s.op == "call" else None
            if body is None or size(body) > limit or size(fn) > room or any(x.callee == body.name for y in body.blocks.values() for x in y):
                continue
            body = deepcopy(body)
            if not body.ssa:
                name_once(body)
            number += 1
            while any(x.endswith(f"_{body.name}{number}") for x in fn.blocks):
                number += 1
            tag = f"{body.name}{number}"
            swap = dict(zip(body.params, s.args, strict=True))  # each parameter becomes the value that was passed
            after, results = f"after_{tag}", []
            for name, steps in body.blocks.items():
                new = []
                for x in steps:
                    x.args = [swap.get(a, f"{tag}.{a}") if isinstance(a, str) else a for a in x.args]
                    x.goes = [f"{g}_{tag}" for g in x.goes]
                    x.to = x.to and f"{tag}.{x.to}"
                    if x.op == "return":  # not back to the caller, but on to the rest
                        results.append((x.args[0], f"{name}_{tag}"))
                        x = Step("jump", None, [], x.line, [after])
                    if x.op != "note":
                        new.append(x)
                fn.blocks[f"{name}_{tag}"] = new
            rest = fn.blocks[b][i + 1 :]
            fn.blocks[b] = [*fn.blocks[b][:i], Step("jump", None, [], s.line, [f"start_{tag}"])]
            for steps in fn.blocks.values():
                for x in steps:
                    if x.op == "phi":
                        x.goes = [after if g == b else g for g in x.goes]
            fn.blocks[after] = [Step("phi", s.to, [v for v, _ in results], s.line, [g for _, g in results]), *rest]
            order = [*fn.blocks]  # keep the blocks in reading order
            new = [f"{name}_{tag}" for name in body.blocks] + [after]
            order = [x for x in order if x not in new]
            order[order.index(b) + 1 : order.index(b) + 1] = new
            fn.blocks = {x: fn.blocks[x] for x in order}
            drop_unreachable(fn)
            todo = [x for x in new if x in fn.blocks] + todo
            break


def simplify(fn):
    """Work out what is already known: 8 / 2 is 4, x * 1 is x, and a test on a known value is a plain jump."""
    changed = True
    while changed:
        changed = False
        for b, steps in list(fn.blocks.items()):
            for s in list(steps):
                value = None
                if s.op == "copy":
                    value = s.args[0]
                elif s.op == "phi":
                    different = {a for a in s.args if a != s.to}
                    value = different.pop() if len(different) == 1 else None
                elif s.op == "branch" and isinstance(s.args[0], int):
                    target, other = s.goes if s.args[0] else s.goes[::-1]
                    steps[-1] = Step("jump", None, [], s.line, [target])
                    if other != target:
                        for p in fn.blocks[other]:
                            if p.op == "phi":
                                keep = [i for i, g in enumerate(p.goes) if g != b]
                                p.args, p.goes = [p.args[i] for i in keep], [p.goes[i] for i in keep]
                    changed = True
                elif s.to and s.op != "call":
                    value = easier(s.op, *s.args)
                if value is not None:
                    steps.remove(s)
                    replace(fn, s.to, value)
                    changed = True
        drop_unreachable(fn)


def reuse(fn):
    """The same calculation twice? Keep the first, if every path passes it."""
    dom, seen = dominators(fn), {}
    for b in sorted(fn.blocks, key=lambda b: len(dom[b])):
        for s in list(fn.blocks[b]):
            if s.op in ("jump", "branch", "return", "phi", "copy", "call", "note"):
                continue
            key = (s.op, *(sorted(s.args, key=str) if s.op in "+*==!=" else s.args))
            first = next((name for where, name in seen.get(key, []) if where in dom[b]), None)
            if first:
                fn.blocks[b].remove(s)
                replace(fn, s.to, first)
            else:
                seen.setdefault(key, []).append((b, s.to))


def risky(s):
    """May this step crash or run forever? Then it must neither vanish nor move."""
    return s.op == "call" or s.op in ("/", "%") and (isinstance(s.args[1], str) or s.args[1] in (0, -1))


def entry_of(fn, head, inside):
    """The one block that leads into a loop from outside, or None."""
    outside = [p for p in fn.before()[head] if p not in inside]
    return outside[0] if len(outside) == 1 and fn.blocks[outside[0]][-1].op == "jump" else None


def hoist(fn):
    """What stays the same in every round can be done once, before the loop."""
    for head, inside in loops(fn):
        entry = entry_of(fn, head, inside)
        if entry is None:
            continue
        changes = {s.to for b in inside for s in fn.blocks[b] if s.to}
        moved = True
        while moved:
            moved = False
            for b in [b for b in fn.blocks if b in inside]:
                for s in list(fn.blocks[b]):
                    if s.op in ("phi", "jump", "branch", "return", "note") or risky(s) or any(a in changes for a in s.args):
                        continue
                    fn.blocks[b].remove(s)
                    fn.blocks[entry].insert(-1, s)
                    changes.discard(s.to)
                    moved = True


def step_up(fn):
    """i * 4 in a loop goes 0, 4, 8, ...: add 4 per round instead of multiplying."""
    number = 0
    taken = {s.to for steps in fn.blocks.values() for s in steps}
    for head, inside in loops(fn):
        entry = entry_of(fn, head, inside)
        changes = {s.to for b in inside for s in fn.blocks[b] if s.to}
        for phi in [s for s in fn.blocks[head] if s.op == "phi"]:
            if entry is None or len(phi.args) != 2:
                continue
            first = phi.args[phi.goes.index(entry)]
            back = phi.goes[1 - phi.goes.index(entry)]
            home, adds = next(((b, s) for b in inside for s in fn.blocks[b] if s.to == phi.args[phi.goes.index(back)]), (None, None))
            if adds is None or adds.op != "+" or phi.to not in adds.args:
                continue
            by = adds.args[1 - adds.args.index(phi.to)]
            for b in [b for b in fn.blocks if b in inside]:
                for s in list(fn.blocks[b]):
                    if s.op != "*" or phi.to not in s.args or by in changes:
                        continue
                    times = s.args[1 - s.args.index(phi.to)]
                    if times in changes:
                        continue
                    number += 1
                    while f"run{number}" in taken:
                        number += 1
                    run = f"run{number}"
                    known = []
                    for x, name in ((first, f"{run}.0"), (by, f"{run}.by")):
                        value = easier("*", x, times)
                        if value is None:
                            fn.blocks[entry].insert(-1, Step("*", name, [x, times], s.line))
                            value = name
                        known.append(value)
                    fn.blocks[b].remove(s)
                    replace(fn, s.to, run)
                    changes |= {run, f"{run}.next"}  # not steady either: think of i * (i * 4)
                    where = [entry, back]
                    fn.blocks[head].insert(0, Step("phi", run, [known[0], f"{run}.next"], s.line, where))
                    fn.blocks[home].insert(fn.blocks[home].index(adds) + 1, Step("+", f"{run}.next", [run, known[1]], s.line))


def clean(fn):
    """Remove what nobody uses, and glue blocks that always follow each other."""
    needed, work = set(), []
    makers = {s.to: s for steps in fn.blocks.values() for s in steps if s.to}
    for steps in fn.blocks.values():
        for s in steps:
            if s.op != "note" and (s.to is None or risky(s)):
                work += [s.to, *s.args]
    while work:
        a = work.pop()
        if isinstance(a, str) and a not in needed:
            needed.add(a)
            work += makers[a].args if a in makers else []
    for steps in fn.blocks.values():
        steps[:] = [s for s in steps if s.to is None or s.to in needed or risky(s)]
        for s in steps:
            if s.op == "note" and isinstance(s.args[0], str) and s.args[0] not in needed | set(fn.params):
                s.args = ["?"]
    for b in list(fn.blocks):
        while b in fn.blocks and fn.blocks[b][-1].op == "jump":
            t = fn.blocks[b][-1].goes[0]
            if t == b or fn.before()[t] != [b] or any(s.op == "phi" for s in fn.blocks[t]):
                break
            fn.blocks[b][-1:] = fn.blocks.pop(t)
            for steps in fn.blocks.values():
                for s in steps:
                    if s.op == "phi":
                        s.goes = [b if g == t else g for g in s.goes]


PASSES = {"inline": inline, "simplify": simplify, "reuse": reuse, "hoist": hoist, "step up": step_up, "clean": clean}
STANDARD = ["inline", "simplify", "reuse", "hoist", "step up", "simplify", "clean"]


def verify(fn):
    """The compiler checks itself: every value is made exactly once, before it is used."""
    dom, came, made = dominators(fn), fn.before(), {p: ("start", -1) for p in fn.params}
    for b, steps in fn.blocks.items():
        for i, s in enumerate(steps):
            assert (s.op in ("jump", "branch", "return")) == (i == len(steps) - 1), f"{b}: block must end with a jump"
            if s.to:
                assert s.to not in made, f"{s.to} is made twice"
                made[s.to] = (b, i)
    for b, steps in fn.blocks.items():
        for i, s in enumerate(steps):
            if s.op == "phi":
                assert sorted(s.goes) == sorted(came[b]), f"{s.to}: phi does not match the ways into {b}"
            for k, a in enumerate(s.args):
                if isinstance(a, str) and a != "?":
                    assert a in made, f"{a} is used but never made"
                    where, at = made[a]
                    use, last = (s.goes[k], 10**9) if s.op == "phi" else (b, i)
                    assert where in dom[use] and (where != use or at < last), f"{a} is used before it is made"


COST = {"*": 3, "/": 25, "%": 25, "phi": 0, "copy": 1, "call": 5}  # rough: a multiplication takes about 3 additions


def run(fn, args, limit=200_000, notes=None, deep=0):
    """Execute the intermediate form. Returns the result, the number of steps and their rough cost."""
    if deep > 100:
        raise TimeoutError
    values, b, prev, steps, cost = dict(zip(fn.params, args, strict=True)), "start", None, 0, 0

    def get(a):
        return a if isinstance(a, int) else values.get(a, 0)

    while True:
        code = fn.blocks[b]
        ready = {s.to: get(s.args[s.goes.index(prev)]) for s in code if s.op == "phi"}
        values.update(ready)
        for s in code[len(ready) :]:
            if s.op == "note":
                if notes is not None:
                    notes.append((s.goes[0], None if s.args[0] == "?" else get(s.args[0])))
                continue
            steps, cost = steps + 1, cost + COST.get(s.op, 1)
            if s.op == "return":
                return get(s.args[0]), steps, cost
            if s.op in ("jump", "branch"):
                prev, b = b, s.goes[0] if s.op == "jump" or get(s.args[0]) else s.goes[1]
            elif s.op == "call":
                target = fn if s.callee == fn.name else fn.helpers[s.callee]
                target = Function(target.name, target.params, target.blocks, fn.helpers)
                values[s.to], more, price = run(target, [get(a) for a in s.args], limit - steps, None, deep + 1)
                steps, cost = steps + more, cost + price
            else:
                values[s.to] = get(s.args[0]) if s.op == "copy" else compute(s.op, get(s.args[0]), get(s.args[1]))
        if steps > limit:
            raise TimeoutError


# ---- back end: registers and x86-64 instructions

REGISTERS = ["ecx", "esi", "edi", "r8d", "r9d", "r10d", "r11d"]  # eax and edx are kept free for the work itself
ARRIVE = ["edi", "esi", "edx", "ecx", "r8d", "r9d"]  # where Linux and macOS put the parameters


def leave_ssa(fn):
    """Turn each phi into copies at the end of the blocks it comes from."""
    came = fn.before()
    for b in list(fn.blocks):
        phis = [s for s in fn.blocks[b] if s.op == "phi"]
        for p in came[b] if phis else ():
            place = p
            if len(fn.blocks[p][-1].goes) > 1:  # a branch: put the copies on the road between
                place = f"{p}_{b}"
                last = fn.blocks[p][-1]
                last.goes = [place if g == b else g for g in last.goes]
                fn.blocks[place] = [Step("jump", None, [], last.line, [b])]
            pairs = [(s.to, s.args[s.goes.index(p)]) for s in phis]
            fn.blocks[place].insert(-1, Step("moves", None, [a for _, a in pairs], phis[0].line, []))
            fn.blocks[place][-2].goes = [t for t, _ in pairs]
        fn.blocks[b] = [s for s in fn.blocks[b] if s.op != "phi"]


def lifetimes(fn):
    """From where to where each value is needed, in the order the steps are written down. A use counts 10 times per loop."""
    makes = {b: {s.to for s in steps if s.to} | {t for s in steps if s.op == "moves" for t in s.goes} for b, steps in fn.blocks.items()}
    live, changed = {b: set() for b in fn.blocks}, True
    while changed:
        changed = False
        for b, steps in fn.blocks.items():
            now = set().union(*(live[t] for t in steps[-1].goes)) if steps[-1].goes else set()
            for s in reversed([s for s in steps if s.op != "note"]):
                now -= set(s.goes) if s.op == "moves" else {s.to}
                now |= {a for a in s.args if isinstance(a, str)}
            if now != live[b]:
                live[b], changed = now, True
    depth = {b: sum(b in inside for _, inside in loops(fn)) for b in fn.blocks}
    spans, weight, at, calls = {}, {}, 0, []

    def touch(name, where):
        a, z = spans.get(name, (where, where))
        spans[name] = (min(a, where), max(z, where))

    for p in fn.params:
        if p in live["start"]:
            touch(p, -1)
    for b, steps in fn.blocks.items():
        for v in live[b]:
            touch(v, at)
        for s in [s for s in steps if s.op != "note"]:
            if s.op == "call":
                calls.append(at)
            for a in s.args:
                if isinstance(a, str):
                    touch(a, at)
                    weight[a] = weight.get(a, 0) + 10 ** depth[b]
            for t in s.goes if s.op == "moves" else [s.to] if s.to else []:
                touch(t, at + 1)
                weight[t] = weight.get(t, 0) + 10 ** depth[b]
            at += 2
        for t in steps[-1].goes:
            for v in live[t]:
                touch(v, at - 1)
    assert not makes["start"] & set(fn.params)
    return spans, weight, {v for v, (a, z) in spans.items() if any(a <= c < z for c in calls)}


def allocate(spans, weight, count, friends=None, across=()):
    """Walk along the program. Give each value a free register; if none is left, the least used value goes to memory.
    A called function may use all registers, so values needed after a call (`across`) wait in memory."""
    home, active, slots = {v: f"memory {i}" for i, v in enumerate(sorted(across))}, [], len(across)
    for v in sorted(spans.keys() - set(across), key=lambda v: (spans[v][0], v)):
        start = spans[v][0]
        active = [a for a in active if spans[a][1] >= start]
        free = [r for r in range(count) if r not in {home[a] for a in active}]
        if free:
            liked = [home[f] for f in (friends or {}).get(v, ()) if home.get(f) in free]
            home[v] = liked[0] if liked else free[0]
            active.append(v)
            continue
        loser = min([*active, v], key=lambda a: (weight.get(a, 0) / (spans[a][1] - spans[a][0] + 1), a))
        if loser != v:
            home[v] = home[loser]
            active = [a for a in active if a != loser] + [v]
        home[loser] = f"memory {slots}"
        slots += 1
    return home


def order_moves(moves, spare):
    """Several copies that happen at once, as single copies one after the other."""
    moves, out = [(t, s) for t, s in moves if t != s], []
    while moves:
        ready = next((m for m in moves if m[0] not in {s for _, s in moves}), None)
        if ready is None:  # a circle: a -> b -> a
            t, s = moves[0]
            out.append((spare, s))
            moves = [(a, spare if b == s else b) for a, b in moves]
        else:
            out.append(ready)
            moves.remove(ready)
    return out


JUMPS = {"<": "l", "<=": "le", ">": "g", ">=": "ge", "==": "e", "!=": "ne"}


def assemble(fn, count=7):
    """Choose instructions. Changes fn (it leaves SSA form). Returns (text, line) pairs, where every value lives, and when."""
    leave_ssa(fn)
    spans, weight, across = lifetimes(fn)
    calls = any(s.op == "call" for steps in fn.blocks.values() for s in steps)
    friends = {}
    for steps in fn.blocks.values():
        for s in steps:
            for t, a in zip(s.goes, s.args, strict=True) if s.op == "moves" else [(s.to, a) for a in s.args[:1]] if s.to else []:
                friends.setdefault(t, []).append(a)
                friends.setdefault(a, []).append(t)
    home = allocate(spans, weight, count, friends, across)
    out = []
    slots = sum(isinstance(h, str) for h in home.values())
    frame = (4 * slots + 15) // 16 * 16 + 8 if calls else 0  # room on the stack, which calls must not overwrite
    fn.at, fn.notes, now, skipped = [], [], -1, set()  # for the debugger: when is each line, and what do we know after it

    def place(a):
        if isinstance(a, int):
            return str(a)
        if a not in home:
            return "0"
        if isinstance(home[a], int):
            return REGISTERS[home[a]]
        slot = 4 * int(home[a].split()[1])
        return f"dword ptr [rsp+{slot}]" if calls else f"dword ptr [rsp-{12 + slot}]"

    def say(text, line):
        out.append((text, line))
        fn.at.append(now)

    def move(to, a, line):
        if to == a:
            return
        if "[" in to and "[" in a:
            say(f"  mov eax, {a}", line)
            a = "eax"
        say(f"  mov {to}, {a}", line)

    say(f"{fn.name}:", 1)
    blocks = list(fn.blocks)
    reads = {}
    for steps in fn.blocks.values():
        for s in steps:
            for a in s.args if s.op != "note" else ():
                reads[a] = reads.get(a, 0) + 1
    if calls:
        say(f"  sub rsp, {frame}", 1)
    arriving = [(place(p), ARRIVE[i]) for i, p in enumerate(fn.params) if p in home]
    for t, a in order_moves(arriving, "eax"):
        move(t, a, 1)
    for n, b in enumerate(blocks):
        after = blocks[n + 1] if n + 1 < len(blocks) else None
        if b != "start":
            say(f".{fn.name}_{b}:", fn.blocks[b][0].line)
        steps, i = [s for s in fn.blocks[b] if s.op != "note"], -1
        for s in fn.blocks[b]:
            if s.op == "note":
                known = s.args[0] if s.args[0] not in skipped and (isinstance(s.args[0], int) or s.args[0] in home) else None
                fn.notes.append((len(out) - 1, s.goes[0], known, known if isinstance(known, int) or known is None else place(known)))
                continue
            i, now = i + 1, now + 2 if now >= 0 else 0
            a = [place(x) for x in s.args]
            fn.notes += [(len(out) - 1, None, t, None) for t in (s.goes if s.op == "moves" else [s.to])]  # new content: forget the old
            if s.op == "return":
                move("eax", a[0], s.line)
                if calls:
                    say(f"  add rsp, {frame}", s.line)
                say("  ret", s.line)
            elif s.op == "jump":
                if s.goes[0] != after:
                    say(f"  jmp .{fn.name}_{s.goes[0]}", s.line)
            elif s.op == "moves":
                for t, x in order_moves(list(zip([place(t) for t in s.goes if t in home], [x for x, t in zip(a, s.goes, strict=True) if t in home], strict=True)), "edx"):
                    move(t, x, s.line)
            elif s.op == "branch":
                test = steps[i - 1] if i else None
                if test and test.to == s.args[0] and test.op in JUMPS and reads[test.to] == 1:
                    jump = JUMPS[test.op]  # the comparison was left to us
                    a, line = [place(x) for x in test.args], test.line
                else:
                    jump, a, line = "ne", [a[0], "0"], s.line
                if not a[0][0].isalpha() or ("[" in a[0] and "[" in a[1]):
                    move("eax", a[0], line)
                    a[0] = "eax"
                say(f"  cmp {a[0]}, {a[1]}", line)
                yes, no = s.goes
                if yes == after:
                    jump = {"l": "ge", "le": "g", "g": "le", "ge": "l", "e": "ne", "ne": "e"}[jump]
                    yes, no = no, yes
                say(f"  j{jump} .{fn.name}_{yes}", s.line)
                if no != after:
                    say(f"  jmp .{fn.name}_{no}", s.line)
            elif s.op == "call":
                for t, x in order_moves(list(zip(ARRIVE, a, strict=False)), "eax"):
                    move(t, x, s.line)
                say(f"  call {s.callee}", s.line)
                if s.to in home:
                    move(place(s.to), "eax", s.line)
            elif s.to not in home:
                continue
            elif s.op == "copy":
                move(place(s.to), a[0], s.line)
            elif s.op in JUMPS:
                last = steps[i + 1]
                if last.op == "branch" and last.args[0] == s.to and reads[s.to] == 1:
                    skipped.add(s.to)
                    continue
                move("eax", a[0], s.line)
                say(f"  cmp eax, {a[1]}", s.line)
                say(f"  set{JUMPS[s.op]} al", s.line)
                say("  movzx eax, al", s.line)
                move(place(s.to), "eax", s.line)
            elif s.op in ("/", "%"):
                move("eax", a[0], s.line)
                say("  cdq", s.line)
                if not a[1][0].isalpha():
                    say(f"  mov dword ptr [rsp-8], {a[1]}", s.line)
                    a[1] = "dword ptr [rsp-8]"
                say(f"  idiv {a[1]}", s.line)
                move(place(s.to), "eax" if s.op == "/" else "edx", s.line)
            else:
                word = {"+": "add", "-": "sub", "*": "imul"}[s.op]
                to = place(s.to)
                if s.op in "+*" and to == a[1]:
                    a.reverse()
                work = to if "[" not in to and to != a[1] else "eax"
                move(work, a[0], s.line)
                say(f"  {word} {work}, {a[1]}", s.line)
                move(to, work, s.line)
    return out, home, spans


# ---- all together


def compile_c(text, passes=STANDARD, registers=7):
    """Returns the problems, and the assembly lines if there were no errors."""
    tree, problems, _ = parse(text)
    if tree is None or any(p.kind == "error" for p in problems):
        return problems, None
    last = lower(tree, text)
    lines = []
    for fn in [*last.helpers.values(), last]:  # helpers first, so that they are already short when they are inlined
        problems = problems + unset_warnings(fn, text)
        name_once(fn)
        for name in passes:
            PASSES[name](fn)
            verify(fn)
        lines += assemble(deepcopy(fn), registers)[0]
    return problems, lines


# ---- a pretend processor and a debugger


class Machine:
    """Runs the assembly of one function without calls, and tells what a debugger would show."""

    def __init__(self, fn, args, count=7):
        self.fn = deepcopy(fn)
        self.lines, self.home, self.spans = assemble(self.fn, count)
        self.box = dict.fromkeys(["eax", "edx", *REGISTERS], 0) | dict(zip(ARRIVE, args, strict=False))
        self.memory, self.at, self.done, self.flags, self.known = {}, 0, False, 0, {}
        self.labels = {text[:-1]: i for i, (text, _) in enumerate(self.lines) if text.endswith(":")}
        self.learn(-1)

    def learn(self, line):
        for after, variable, name, place in self.fn.notes:
            if after == line and variable:
                self.known[variable] = (name, place)
            elif after == line:
                self.known = {v: k for v, k in self.known.items() if k[0] != name}

    def read(self, place):
        if isinstance(place, int):
            return place
        return self.box[place] if place in self.box else self.memory.get(place, 0) if "[" in place else int(place)

    def write(self, place, value):
        (self.box if place in self.box else self.memory)[place] = wrap(value)

    def step(self):
        text, line = self.lines[self.at]
        here = self.at
        self.at += 1
        op, _, rest = text.strip().partition(" ")
        a = rest.split(", ")
        if op == "mov":
            self.write(a[0], self.read(a[1]))
        elif op in ("add", "sub", "imul"):
            self.write(a[0], compute({"add": "+", "sub": "-", "imul": "*"}[op], self.read(a[0]), self.read(a[1])))
        elif op == "cmp":
            self.flags = self.read(a[0]) - self.read(a[1])
        elif op == "idiv":
            x, y = self.box["eax"], self.read(a[0])
            self.box["eax"], self.box["edx"] = compute("/", x, y), compute("%", x, y)
        elif op == "ret":
            self.done = True
        elif op.startswith("set"):
            self.box["eax"] = int(self.holds(op[3:]))
        elif op.startswith("j") and (op == "jmp" or self.holds(op[1:])):
            self.at = self.labels[a[0]]
        self.learn(here)
        return line

    def holds(self, test):
        return {"l": self.flags < 0, "le": self.flags <= 0, "g": self.flags > 0, "ge": self.flags >= 0, "e": self.flags == 0, "ne": self.flags != 0}[test]

    def show(self, variable):
        """The value of a variable of the source, or None: optimized out."""
        name, place = self.known.get(variable, (None, None))
        if name is None or isinstance(name, int):
            return name
        if self.done:
            return None
        when, before = self.fn.at[self.at], self.fn.at[self.at - 1] if self.at else -1
        start, end = self.spans[name]
        fresh = when < end or when == end and before != when  # its box may be reused by the step that reads it last
        return self.read(place) if start <= when and fresh else None


def show(problem, text, file="your.c"):
    """A message in the style of GCC and Clang."""

    def place(at):
        at = min(at, len(text))
        start = text.rfind("\n", 0, at) + 1
        return text.count("\n", 0, at) + 1, at - start, text[start:].split("\n")[0]

    line, column, source = place(problem.start)
    width = max(1, min(problem.end, problem.start + len(source) - column) - problem.start)
    out = [f"{file}:{line}:{column + 1}: {problem.kind}: {problem.text}", f"{line:4} | {source}", f"     | {' ' * column}^{'~' * (width - 1)}"]
    if problem.fix:
        out.append(f"     | {' ' * place(problem.fix[0])[1]}{problem.fix[2]}")
    if problem.note:
        line, column, source = place(problem.note[0])
        out += [f"{file}:{line}:{column + 1}: note: {problem.note[1]}", f"{line:4} | {source}", f"     | {' ' * column}^"]
    return "\n".join(out)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    with open(sys.argv[1]) as f:
        source = f.read()
    found, assembly = compile_c(source)
    for p in found:
        print(show(p, source, sys.argv[1]), file=sys.stderr)
    if assembly is None:
        sys.exit(1)
    if "--all" in sys.argv:
        function = lower(parse(source)[0], source)
        print(*function.helpers.values(), function, "", sep="\n")
        for title, change in [("name once", name_once), *((n, PASSES[n]) for n in STANDARD)]:
            change(function)
            print(f"after {title}:\n{function}\n")
    print(".intel_syntax noprefix\n.text")
    print("\n".join(f".globl {line[:-1]}" for line, _ in assembly if line[0] != "." and line.endswith(":")))
    print("\n".join(line for line, _ in assembly))
    print('.section .note.GNU-stack,"",@progbits' if sys.platform == "linux" else "")
'''
    tinyc = types.ModuleType("tinyc")
    sys.modules["tinyc"] = tinyc
    exec(compile(TINYC, "tinyc.py", "exec"), tinyc.__dict__)  # noqa: S102

    EXAMPLE = """int tickets(int people, int price) {
  int total = 0;
  for (int i = 0; i < people; i = i + 1) {
    int step = 8 / 2;
    int fee = price * 2 + 1;
    total = total + i * step + fee;
  }
  return total;
}
"""
    HUNT = """int share(int people, int price) {
  int total = 0;
  for (int i = 0; i < people; i = i + 1) {
    total = total + price * 2 / 2 + 100 / people;
  }
  return total;
}
"""
    MACHINE = """int fee(int price, int kind) {
  if (kind == 0) return price;
  return price * 2 + kind;
}
int tickets(int people, int price) {
  int total = 0;
  for (int i = 0; i < people; i = i + 1) {
    int step = 8 / 2;
    total = total + i * step + fee(price, 1);
  }
  return total;
}
"""
    CALLS = {
        "small helpers": """int square(int x) {
  return x * x;
}
int fee(int price, int kind) {
  if (kind == 0) return price;
  return price * 2 + square(kind);
}
int tickets(int people, int price) {
  int total = 0;
  for (int i = 0; i < people; i++) {
    total += fee(price, 0) + fee(price, 3);
  }
  return total;
}
""",
        "code grows": """int score(int x, int y) {
  int a = x * y + 3;
  int b = a * x - y;
  int c = b * a + x;
  return c * b - a * y;
}
int tickets(int people, int price) {
  int total = score(people, price);
  total += score(price, total);
  total += score(total, people);
  total += score(total, price);
  return total;
}
""",
        "calls itself": """int sum(int n) {
  if (n < 1) return 0;
  return n + sum(n - 1);
}
int tickets(int people, int price) {
  return sum(people) * price;
}
""",
    }
    # Recorded from GCC 15.2 and Clang 21.1.
    PARTS = json.loads(
        r"""[
 {
  "id": "driver",
  "col": 0,
  "row": 1,
  "what": "Reads your options and starts the other parts in order.",
  "out": "a list of jobs",
  "names": {
   "GCC": [
    "Driver",
    "gcc/gcc.cc"
   ],
   "Clang": [
    "Driver",
    "clang/lib/Driver"
   ]
  },
  "notes": {
   "speed": {
    "GCC": "Starts separate programs: the compiler proper, the assembler, the linker. Build tools run many drivers at once.",
    "Clang": "Can do the compiling inside its own process, which saves starting another one."
   }
  }
 },
 {
  "id": "text",
  "col": 1,
  "row": 1,
  "what": "Pastes in the headers, expands macros and cuts the text into tokens.",
  "out": "tokens, each with its place in the file",
  "names": {
   "GCC": [
    "Preprocessor, lexer",
    "libcpp/lex.cc, macro.cc"
   ],
   "Clang": [
    "Preprocessor, lexer",
    "clang/lib/Lex"
   ]
  },
  "notes": {
   "speed": "Handles every character, so it is written with great care. Your 5 lines can become 68,843 lines here.",
   "debug": "The first link of the chain: each token knows its line.",
   "errors": "Every token remembers its file, line and column, even through macros. No good message is possible without that."
  }
 },
 {
  "id": "parser",
  "col": 2,
  "row": 1,
  "what": "Finds out which tokens belong together, following the grammar.",
  "out": "structure",
  "names": {
   "GCC": [
    "Parser",
    "gcc/cp/parser.cc"
   ],
   "Clang": [
    "Parser",
    "clang/lib/Parse"
   ]
  },
  "notes": {
   "errors": {
    "GCC": "Written by hand. It puts a missing symbol after the previous token, and compares indentation to spot misleading code.",
    "Clang": "Written by hand. It treats : or , as a mistyped ;, and after an error it skips to a safe place (SkipUntil)."
   },
   "speed": "Written by hand rather than generated. It reads the tokens once, and only looks ahead where C++ is ambiguous."
  }
 },
 {
  "id": "meaning",
  "col": 3,
  "row": 1,
  "what": "Finds what each name refers to, checks types, picks overloads, fills in templates.",
  "out": "a tree in which every name and type is known",
  "names": {
   "GCC": [
    "Names and types",
    "gcc/cp/name-lookup.cc, semantics.cc"
   ],
   "Clang": [
    "Sema",
    "clang/lib/Sema"
   ]
  },
  "notes": {
   "errors": {
    "GCC": "spellcheck.cc measures the distance between an unknown name and all known ones.",
    "Clang": "TypoCorrection tries near names and keeps those that would also fit. A RecoveryExpr stands in for a broken part."
   },
   "safe": "Most warnings start here: format strings, = in a condition, comparing signed with unsigned.",
   "correct": "Applies the rules of the language. It must refuse what the standard forbids.",
   "speed": "Templates are filled in here. Each is made once per file for each choice of types."
  }
 },
 {
  "id": "lower",
  "col": 4,
  "row": 1,
  "what": "Turns the tree into simple steps, blocks and jumps.",
  "out": "the middle form",
  "names": {
   "GCC": [
    "Gimplifier",
    "gcc/gimplify.cc → GIMPLE"
   ],
   "Clang": [
    "CodeGen",
    "clang/lib/CodeGen → LLVM IR"
   ]
  },
  "notes": {
   "correct": "Decides the order of all side effects, once and for all.",
   "debug": "Each step gets the line it came from, and each variable a note that says where its value is.",
   "safe": "Overflow and bounds checks (-fsanitize=undefined) are written into the steps around here."
  }
 },
 {
  "id": "middle",
  "col": 4,
  "row": 2,
  "what": "Improves the steps in many small passes, without changing what the program does.",
  "out": "faster steps",
  "names": {
   "GCC": [
    "Optimiser",
    "gcc/passes.def, tree-*.cc"
   ],
   "Clang": [
    "LLVM optimiser",
    "llvm/lib/Transforms"
   ]
  },
  "notes": {
   "fast": {
    "GCC": "At -O2, 278 of 388 passes were on here. The order is written down in passes.def. With a profile, it knows which paths are busy.",
    "Clang": "The order is built in PassBuilderPipelines.cpp. Languages such as Rust and Swift use the same passes."
   },
   "debug": "Every pass must carry the lines and notes along, and may never let a note change the code.",
   "speed": "-O0 skips almost all of it. Results such as “which blocks lie in a loop” are kept and used again.",
   "safe": "Some warnings need its knowledge, for example GCC's “may be used uninitialized”."
  }
 },
 {
  "id": "select",
  "col": 3,
  "row": 2,
  "what": "Replaces steps by instructions of one kind of processor.",
  "out": "instructions with endless registers",
  "names": {
   "GCC": [
    "Expand → RTL",
    "gcc/cfgexpand.cc, config/*/*.md"
   ],
   "Clang": [
    "Instruction selection",
    "llvm/lib/CodeGen/SelectionDAG"
   ]
  },
  "notes": {
   "fast": {
    "GCC": "Patterns in i386.md describe each instruction: 865 of them start with define_insn. A scheduler (haifa-sched.cc) then puts them in a good order.",
    "Clang": "Patterns are written as tables (TableGen), and matched against a small graph per block. MachineScheduler then puts them in a good order."
   },
   "correct": "A new processor needs new patterns, not a new compiler."
  }
 },
 {
  "id": "regs",
  "col": 2,
  "row": 2,
  "what": "Decides which value sits in which register, and when.",
  "out": "real registers",
  "names": {
   "GCC": [
    "Register allocator",
    "gcc/ira.cc, lra.cc"
   ],
   "Clang": [
    "Register allocator",
    "llvm/lib/CodeGen/RegAllocGreedy.cpp"
   ]
  },
  "notes": {
   "fast": {
    "GCC": "IRA colours a graph, loop by loop; LRA then repairs what doesn't fit.",
    "Clang": "“Greedy” takes the most important values first, and may evict or split earlier ones."
   },
   "debug": {
    "GCC": "Afterwards var-tracking.cc works out which register holds which variable, instruction by instruction.",
    "Clang": "Afterwards LiveDebugValues works out which register holds which variable, instruction by instruction."
   },
   "speed": {
    "GCC": "Without optimisation, most variables simply live in memory.",
    "Clang": "-O0 uses the simpler RegAllocFast instead."
   }
  }
 },
 {
  "id": "emit",
  "col": 1,
  "row": 2,
  "what": "Writes the instructions as bytes, plus notes for the debugger.",
  "out": "an object file",
  "names": {
   "GCC": [
    "Assembler",
    "gcc/final.cc, then the program as"
   ],
   "Clang": [
    "Assembler",
    "llvm/lib/MC, built in"
   ]
  },
  "notes": {
   "debug": {
    "GCC": "dwarf2out.cc writes two tables in the DWARF format: address → line, and address → place of each variable.",
    "Clang": "The DWARF writer in AsmPrinter makes two tables: address → line, and address → place of each variable."
   },
   "speed": {
    "GCC": "Writes text, which a second program reads again.",
    "Clang": "Writes the bytes directly, without text in between."
   }
  }
 },
 {
  "id": "link",
  "col": 0,
  "row": 2,
  "what": "Joins all object files and libraries into one program.",
  "out": "the program",
  "names": {
   "GCC": [
    "Linker",
    "the program ld (binutils)"
   ],
   "Clang": [
    "Linker",
    "ld, or lld from the same project"
   ]
  },
  "notes": {
   "fast": "With -flto, files keep their middle form, so functions from different files can be improved together.",
   "speed": "It touches the whole program every time. lld does much of the work in parallel."
  }
 },
 {
  "id": "modules",
  "col": 1,
  "row": 0,
  "what": "Stores headers that are already understood, to load them again quickly.",
  "out": "saved trees",
  "names": {
   "GCC": [
    "Modules, PCH",
    "gcc/cp/module.cc"
   ],
   "Clang": [
    "Modules, PCH",
    "clang/lib/Serialization"
   ]
  },
  "notes": {
   "speed": "The biggest saving for one file. import std took 0.5 s here, and #include <iostream> 1.2 s."
  }
 },
 {
  "id": "diag",
  "col": 2,
  "row": 0,
  "what": "Turns a problem into a message: place, words, and a suggested repair.",
  "out": "messages",
  "names": {
   "GCC": [
    "Error reporter",
    "gcc/diagnostics, spellcheck.cc"
   ],
   "Clang": [
    "Error reporter",
    "clang/lib/Basic/Diagnostic.cpp"
   ]
  },
  "notes": {
   "errors": {
    "GCC": "Fix-it hints are attached to a “rich location”. It can also write files that editors read (SARIF).",
    "Clang": "House rule: a fix-it on an error must very likely be what the person meant, and the parser goes on as if it had been applied."
   }
  }
 },
 {
  "id": "analyzer",
  "col": 4,
  "row": 0,
  "what": "Walks along possible paths through the code and looks for one that goes wrong.",
  "out": "warnings with a story",
  "names": {
   "GCC": [
    "Static analyzer",
    "gcc/analyzer (-fanalyzer)"
   ],
   "Clang": [
    "Static analyzer",
    "clang/lib/StaticAnalyzer (--analyze)"
   ]
  },
  "notes": {
   "safe": {
    "GCC": "Works on GIMPLE. Finds leaks, double frees, null pointers.",
    "Clang": "Works on the tree, along a graph of paths. Clang also has a lifetime analysis inspired by Rust's borrow checker."
   },
   "speed": "Slow, so you have to ask for it."
  }
 },
 {
  "id": "sanit",
  "col": 4,
  "row": 3,
  "what": "Adds checks to the program, which then watches itself while it runs.",
  "out": "a slower, watchful program",
  "names": {
   "GCC": [
    "Sanitizers",
    "gcc/asan.cc, ubsan.cc"
   ],
   "Clang": [
    "Sanitizers",
    "clang/lib/CodeGen, llvm/lib/Transforms"
   ]
  },
  "notes": {
   "safe": "-fsanitize=address,undefined stops at the first wrong step that really happens."
  }
 },
 {
  "id": "verify",
  "col": 3,
  "row": 3,
  "what": "Checks the compiler's own work between passes.",
  "out": "an alarm for compiler developers",
  "names": {
   "GCC": [
    "Self-checks",
    "gcc/tree-cfg.cc (verify_…)"
   ],
   "Clang": [
    "Self-checks",
    "llvm/lib/IR/Verifier.cpp"
   ]
  },
  "notes": {
   "correct": {
    "GCC": "verify_gimple_… functions check types and structure of the steps. selftest.cc tests small parts while GCC itself is built.",
    "Clang": "The verifier checks the rules of LLVM IR, and MachineVerifier those of the instructions."
   }
  }
 }
]"""
    )
    LINKS = json.loads(
        r"""{
 "both": [
  [
   "driver",
   "text"
  ],
  [
   "text",
   "parser"
  ],
  [
   "parser",
   "meaning"
  ],
  [
   "meaning",
   "lower"
  ],
  [
   "lower",
   "middle"
  ],
  [
   "middle",
   "select"
  ],
  [
   "select",
   "regs"
  ],
  [
   "regs",
   "emit"
  ],
  [
   "emit",
   "link"
  ],
  [
   "modules",
   "text"
  ],
  [
   "parser",
   "diag"
  ],
  [
   "meaning",
   "diag"
  ],
  [
   "sanit",
   "middle"
  ],
  [
   "verify",
   "middle"
  ],
  [
   "verify",
   "select"
  ]
 ],
 "GCC": [
  [
   "lower",
   "analyzer"
  ]
 ],
 "Clang": [
  [
   "meaning",
   "analyzer"
  ]
 ]
}"""
    )
    SLIPS = json.loads(
        r"""[
 {
  "name": "all right",
  "text": "int tickets(int people, int price) {\n  int total = 0;\n  for (int i = 0; i < people; i = i + 1) {\n    int step = 8 / 2;\n    int fee = price * 2 + 1;\n    total = total + i * step + fee;\n  }\n  return total;\n}\n",
  "gcc": "",
  "clang": ""
 },
 {
  "name": "a forgotten ;",
  "text": "int tickets(int people, int price) {\n  int total = 0\n  for (int i = 0; i < people; i = i + 1) {\n    int step = 8 / 2;\n    int fee = price * 2 + 1;\n    total = total + i * step + fee;\n  }\n  return total;\n}\n",
  "gcc": "tickets.cpp: In function ‘int tickets(int, int)’:\ntickets.cpp:3:3: error: expected ‘,’ or ‘;’ before ‘for’\n    3 |   for (int i = 0; i < people; i = i + 1) {\n      |   ^~~\ntickets.cpp:3:19: error: ‘i’ was not declared in this scope\n    3 |   for (int i = 0; i < people; i = i + 1) {\n      |                   ^\n",
  "clang": "tickets.cpp:2:16: error: expected ';' at end of declaration\n    2 |   int total = 0\n      |                ^\n      |                ;\n1 error generated.\n"
 },
 {
  "name": "a typo in a name",
  "text": "int tickets(int people, int price) {\n  int total = 0;\n  for (int i = 0; i < people; i = i + 1) {\n    int step = 8 / 2;\n    int fee = price * 2 + 1;\n    total = total + i * step + fee;\n  }\n  return totl;\n}\n",
  "gcc": "tickets.cpp: In function ‘int tickets(int, int)’:\ntickets.cpp:8:10: error: ‘totl’ was not declared in this scope; did you mean ‘total’?\n    8 |   return totl;\n      |          ^~~~\n      |          total\n",
  "clang": "tickets.cpp:8:10: error: use of undeclared identifier 'totl'; did you mean 'total'?\n    8 |   return totl;\n      |          ^~~~\n      |          total\ntickets.cpp:2:7: note: 'total' declared here\n    2 |   int total = 0;\n      |       ^\n1 error generated.\n"
 },
 {
  "name": "a typo in a keyword",
  "text": "int tickets(int people, int price) {\n  int total = 0;\n  for (int i = 0; i < people; i = i + 1) {\n    int step = 8 / 2;\n    int fee = price * 2 + 1;\n    total = total + i * step + fee;\n  }\n  retrun total;\n}\n",
  "gcc": "tickets.cpp: In function ‘int tickets(int, int)’:\ntickets.cpp:8:3: error: ‘retrun’ was not declared in this scope\n    8 |   retrun total;\n      |   ^~~~~~\ntickets.cpp:9:1: warning: no return statement in function returning non-void [-Wreturn-type]\n    9 | }\n      | ^\n",
  "clang": "tickets.cpp:8:3: error: use of undeclared identifier 'retrun'; did you mean 'return'?\n    8 |   retrun total;\n      |   ^~~~~~\n      |   return\n1 error generated.\n"
 },
 {
  "name": "a forgotten )",
  "text": "int tickets(int people, int price) {\n  int total = 0;\n  for (int i = 0; i < people; i = i + 1 {\n    int step = 8 / 2;\n    int fee = price * 2 + 1;\n    total = total + i * step + fee;\n  }\n  return total;\n}\n",
  "gcc": "tickets.cpp: In function ‘int tickets(int, int)’:\ntickets.cpp:3:40: error: expected ‘)’ before ‘{’ token\n    3 |   for (int i = 0; i < people; i = i + 1 {\n      |       ~                                ^~\n      |                                        )\n",
  "clang": "tickets.cpp:3:41: error: expected ')'\n    3 |   for (int i = 0; i < people; i = i + 1 {\n      |                                         ^\ntickets.cpp:3:7: note: to match this '('\n    3 |   for (int i = 0; i < people; i = i + 1 {\n      |       ^\n1 error generated.\n"
 },
 {
  "name": "a : instead of ;",
  "text": "int tickets(int people, int price) {\n  int total = 0:\n  for (int i = 0; i < people; i = i + 1) {\n    int step = 8 / 2;\n    int fee = price * 2 + 1;\n    total = total + i * step + fee;\n  }\n  return total;\n}\n",
  "gcc": "tickets.cpp: In function ‘int tickets(int, int)’:\ntickets.cpp:2:16: error: expected ‘,’ or ‘;’ before ‘:’ token\n    2 |   int total = 0:\n      |                ^\ntickets.cpp:3:19: error: ‘i’ was not declared in this scope\n    3 |   for (int i = 0; i < people; i = i + 1) {\n      |                   ^\n",
  "clang": "tickets.cpp:2:16: error: expected ';' at end of declaration\n    2 |   int total = 0:\n      |                ^\n      |                ;\n1 error generated.\n"
 },
 {
  "name": "a forgotten }",
  "text": "int tickets(int people, int price) {\n  int total = 0;\n  for (int i = 0; i < people; i = i + 1) {\n    int step = 8 / 2;\n    int fee = price * 2 + 1;\n    total = total + i * step + fee;\n  return total;\n}\n",
  "gcc": "tickets.cpp: In function ‘int tickets(int, int)’:\ntickets.cpp:8:2: error: expected ‘}’ at end of input\n    8 | }\n      |  ^\ntickets.cpp:1:36: note: to match this ‘{’\n    1 | int tickets(int people, int price) {\n      |                                    ^\ntickets.cpp:8:2: warning: control reaches end of non-void function [-Wreturn-type]\n    8 | }\n      |  ^\n",
  "clang": "tickets.cpp:8:2: error: expected '}'\n    8 | }\n      |  ^\ntickets.cpp:1:36: note: to match this '{'\n    1 | int tickets(int people, int price) {\n      |                                    ^\n1 error generated.\n"
 },
 {
  "name": "a typo where it is declared",
  "text": "int tickets(int people, int price) {\n  int totl = 0;\n  for (int i = 0; i < people; i = i + 1) {\n    int step = 8 / 2;\n    int fee = price * 2 + 1;\n    total = total + i * step + fee;\n  }\n  return total;\n}\n",
  "gcc": "tickets.cpp: In function ‘int tickets(int, int)’:\ntickets.cpp:6:5: error: ‘total’ was not declared in this scope; did you mean ‘totl’?\n    6 |     total = total + i * step + fee;\n      |     ^~~~~\n      |     totl\ntickets.cpp:8:10: error: ‘total’ was not declared in this scope; did you mean ‘totl’?\n    8 |   return total;\n      |          ^~~~~\n      |          totl\ntickets.cpp:2:7: warning: unused variable ‘totl’ [-Wunused-variable]\n    2 |   int totl = 0;\n      |       ^~~~\n",
  "clang": "tickets.cpp:6:5: error: use of undeclared identifier 'total'; did you mean 'totl'?\n    6 |     total = total + i * step + fee;\n      |     ^~~~~\n      |     totl\ntickets.cpp:2:7: note: 'totl' declared here\n    2 |   int totl = 0;\n      |       ^\ntickets.cpp:6:13: error: use of undeclared identifier 'total'; did you mean 'totl'?\n    6 |     total = total + i * step + fee;\n      |             ^~~~~\n      |             totl\ntickets.cpp:2:7: note: 'totl' declared here\n    2 |   int totl = 0;\n      |       ^\ntickets.cpp:8:10: error: use of undeclared identifier 'total'; did you mean 'totl'?\n    8 |   return total;\n      |          ^~~~~\n      |          totl\ntickets.cpp:2:7: note: 'totl' declared here\n    2 |   int totl = 0;\n      |       ^\n3 errors generated.\n"
 },
 {
  "name": "= instead of ==",
  "text": "int tickets(int people, int price) {\n  int total = 0;\n  for (int i = 0; i < people; i = i + 1) {\n    int step = 8 / 2;\n    int fee = price * 2 + 1;\n    total = total + i * step + fee;\n  }\n  if (total = 0) return 1;\n  return total;\n}\n",
  "gcc": "tickets.cpp: In function ‘int tickets(int, int)’:\ntickets.cpp:8:13: warning: suggest parentheses around assignment used as truth value [-Wparentheses]\n    8 |   if (total = 0) return 1;\n      |       ~~~~~~^~~\n",
  "clang": "tickets.cpp:8:13: warning: using the result of an assignment as a condition without parentheses [-Wparentheses]\n    8 |   if (total = 0) return 1;\n      |       ~~~~~~^~~\ntickets.cpp:8:13: note: place parentheses around the assignment to silence this warning\n    8 |   if (total = 0) return 1;\n      |             ^  \n      |       (        )\ntickets.cpp:8:13: note: use '==' to turn this assignment into an equality comparison\n    8 |   if (total = 0) return 1;\n      |             ^\n      |             ==\n1 warning generated.\n"
 },
 {
  "name": "=< instead of <=",
  "text": "int tickets(int people, int price) {\n  int total = 0;\n  for (int i = 0; i =< people; i = i + 1) {\n    int step = 8 / 2;\n    int fee = price * 2 + 1;\n    total = total + i * step + fee;\n  }\n  return total;\n}\n",
  "gcc": "tickets.cpp: In function ‘int tickets(int, int)’:\ntickets.cpp:3:22: error: expected primary-expression before ‘<’ token\n    3 |   for (int i = 0; i =< people; i = i + 1) {\n      |                      ^\n",
  "clang": "tickets.cpp:3:22: error: expected expression\n    3 |   for (int i = 0; i =< people; i = i + 1) {\n      |                      ^\n1 error generated.\n"
 },
 {
  "name": "a doubled *",
  "text": "int tickets(int people, int price) {\n  int total = 0;\n  for (int i = 0; i < people; i = i + 1) {\n    int step = 8 / 2;\n    int fee = price * * 2 + 1;\n    total = total + i * step + fee;\n  }\n  return total;\n}\n",
  "gcc": "tickets.cpp: In function ‘int tickets(int, int)’:\ntickets.cpp:5:23: error: invalid type argument of unary ‘*’ (have ‘int’)\n    5 |     int fee = price * * 2 + 1;\n      |                       ^~~\n",
  "clang": "tickets.cpp:5:23: error: indirection requires pointer operand ('int' invalid)\n    5 |     int fee = price * * 2 + 1;\n      |                       ^ ~\n1 error generated.\n"
 },
 {
  "name": "two slips",
  "text": "int tickets(int people, int price) {\n  int totl = 0;\n  for (int i = 0; i < people; i = i + 1) {\n    int step = 8 / 2;\n    int fee = price * * 2 + 1;\n    total = total + i * step + fee;\n  }\n  return total;\n}\n",
  "gcc": "tickets.cpp: In function ‘int tickets(int, int)’:\ntickets.cpp:5:23: error: invalid type argument of unary ‘*’ (have ‘int’)\n    5 |     int fee = price * * 2 + 1;\n      |                       ^~~\ntickets.cpp:6:5: error: ‘total’ was not declared in this scope; did you mean ‘totl’?\n    6 |     total = total + i * step + fee;\n      |     ^~~~~\n      |     totl\ntickets.cpp:8:10: error: ‘total’ was not declared in this scope; did you mean ‘totl’?\n    8 |   return total;\n      |          ^~~~~\n      |          totl\ntickets.cpp:2:7: warning: unused variable ‘totl’ [-Wunused-variable]\n    2 |   int totl = 0;\n      |       ^~~~\n",
  "clang": "tickets.cpp:5:23: error: indirection requires pointer operand ('int' invalid)\n    5 |     int fee = price * * 2 + 1;\n      |                       ^ ~\ntickets.cpp:6:5: error: use of undeclared identifier 'total'; did you mean 'totl'?\n    6 |     total = total + i * step + fee;\n      |     ^~~~~\n      |     totl\ntickets.cpp:2:7: note: 'totl' declared here\n    2 |   int totl = 0;\n      |       ^\ntickets.cpp:6:13: error: use of undeclared identifier 'total'; did you mean 'totl'?\n    6 |     total = total + i * step + fee;\n      |             ^~~~~\n      |             totl\ntickets.cpp:2:7: note: 'totl' declared here\n    2 |   int totl = 0;\n      |       ^\ntickets.cpp:8:10: error: use of undeclared identifier 'total'; did you mean 'totl'?\n    8 |   return total;\n      |          ^~~~~\n      |          totl\ntickets.cpp:2:7: note: 'totl' declared here\n    2 |   int totl = 0;\n      |       ^\n4 errors generated.\n"
 },
 {
  "name": "no first value",
  "text": "int tickets(int people, int price) {\n  int total;\n  for (int i = 0; i < people; i = i + 1) {\n    int step = 8 / 2;\n    int fee = price * 2 + 1;\n    total = total + i * step + fee;\n  }\n  return total;\n}\n",
  "gcc": "tickets.cpp: In function ‘int tickets(int, int)’:\ntickets.cpp:6:19: warning: ‘total’ may be used uninitialized [-Wmaybe-uninitialized]\n    6 |     total = total + i * step + fee;\n      |             ~~~~~~^~~~~~~~~~\ntickets.cpp:2:7: note: ‘total’ was declared here\n    2 |   int total;\n      |       ^~~~~\n",
  "clang": ""
 }
]"""
    )
    BUGS = json.loads(
        r"""[
 {
  "name": "value never set",
  "why": "The sanitizer only watches what really happens, and in this run y was set. Both analyzers and Clang's warnings think about the other way through the if. GCC's ordinary warnings missed it.",
  "code": "int f(int x) {\n  int y;\n  if (x > 0) y = 1;\n  return y;\n}",
  "found": [
   "",
   "uninit.c:3:7: warning: variable 'y' is used uninitialized whenever 'if' condition is false [-Wsometimes-uninitialized]\n    3 |   if (x > 0) y = 1;\n      |       ^~~~~\nuninit.c:4:10: note: uninitialized use occurs here\n    4 |   return y;\n      |          ^\nuninit.c:3:3: note: remove the 'if' if its condition is always true\n    3 |   if (x > 0) y = 1;\n      |   ^~~~~~~~~~\nuninit.c:2:8: note: initialize the variable 'y' to silence this warning\n    2 |   int y;\n      |        ^\n      |         = 0",
   "uninit.c:4:10: warning: use of uninitialized value ‘y’ [CWE-457] [-Wanalyzer-use-of-uninitialized-value]\n    4 |   return y;\n      |          ^\n  ‘f’: events 1-5\n    2 |   int y;\n      |       ^\n      |       |\n      |       (1) region created on stack here\n      |       (2) capacity: 4 bytes\n    3 |   if (x > 0) y = 1;\n      |      ~ \n      |      |\n      |      (3) following ‘false’ branch (when ‘x <= 0’)... ─>─┐\n      |                                                         │\n      |                                                         │\n      |┌────────────────────────────────────────────────────────┘\n    4 |│  return y;\n      |│         ~\n      |│         |\n      |└────────>(4) ...to here\n      |          (5) ⚠️  use of uninitialized value ‘y’ here",
   "uninit.c:4:3: warning: Undefined or garbage value returned to caller [core.uninitialized.UndefReturn]\n    4 |   return y;\n      |   ^      ~\nuninit.c:2:3: note: 'y' declared without an initial value\n    2 |   int y;\n      |   ^~~~~\nuninit.c:3:7: note: Assuming 'x' is <= 0\n    3 |   if (x > 0) y = 1;\n      |       ^~~~~\nuninit.c:3:3: note: Taking false branch\n    3 |   if (x > 0) y = 1;\n      |   ^\nuninit.c:4:3: note: Undefined or garbage value returned to caller\n    4 |   return y;\n      |   ^      ~",
   ""
  ]
 },
 {
  "name": "one step past the array",
  "why": "How far the loop goes depends on n, so nobody is sure before the program runs. Running it settles the question.",
  "code": "int f(int n) {\n  int a[4] = {1, 2, 3, 4};\n  int sum = 0;\n  for (int i = 0; i <= n; i++) sum += a[i];\n  return sum;\n}",
  "found": [
   "",
   "",
   "",
   "",
   "index.c:4:40: runtime error: index 4 out of bounds for type 'int [4]'\nindex.c:4:40: runtime error: load of address 0x72f9752f0070 with insufficient space for an object of type 'int'\nERROR: AddressSanitizer: stack-buffer-overflow on address 0x72f9752f0070\nSUMMARY: AddressSanitizer: stack-buffer-overflow index.c:4 in f"
  ]
 },
 {
  "name": "used after free",
  "why": "Clang keeps this out of its ordinary warnings, because it needs to follow the memory from line to line. That is the analyzer's job.",
  "code": "#include <stdlib.h>\nint f(int n) {\n  int *p = malloc(sizeof(int));\n  if (!p) return 0;\n  *p = n;\n  free(p);\n  return *p;\n}",
  "found": [
   "free.c:7:10: warning: pointer ‘p’ used after ‘free’ [-Wuse-after-free]\n    7 |   return *p;\n      |          ^~\nfree.c:6:3: note: call to ‘free’ here\n    6 |   free(p);\n      |   ^~~~~~~",
   "",
   "free.c:7:10: warning: use after ‘free’ of ‘p’ [CWE-416] [-Wanalyzer-use-after-free]\n    7 |   return *p;\n      |          ^~\n  ‘f’: events 1-6\n    3 |   int *p = malloc(sizeof(int));\n      |            ^~~~~~~~~~~~~~~~~~~\n      |            |\n      |            (1) allocated here\n    4 |   if (!p) return 0;\n      |      ~      \n      |      |\n      |      (2) assuming ‘p’ is non-NULL\n      |      (3) following ‘false’ branch (when ‘p’ is non-NULL)... ─>─┐\n      |                                                                │\n      |                                                                │\n      |┌───────────────────────────────────────────────────────────────┘\n    5 |│  *p = n;\n      |│  ~~~~~~    \n      |│     |\n      |└────>(4) ...to here\n    6 |   free(p);\n      |   ~~~~~~~   \n      |   |\n      |   (5) freed here\n    7 |   return *p;\n      |          ~~ \n      |          |\n      |          (6) ⚠️  use after ‘free’ of ‘p’; freed at (5)",
   "free.c:7:10: warning: Use of memory after it is freed [unix.Malloc]\n    7 |   return *p;\n      |          ^~\nfree.c:3:12: note: Memory is allocated\n    3 |   int *p = malloc(sizeof(int));\n      |            ^~~~~~~~~~~~~~~~~~~\nfree.c:4:7: note: Assuming 'p' is non-null\n    4 |   if (!p) return 0;\n      |       ^~\nfree.c:4:3: note: Taking false branch\n    4 |   if (!p) return 0;\n      |   ^\nfree.c:6:3: note: Memory is released\n    6 |   free(p);\n      |   ^~~~~~~\nfree.c:7:10: note: Use of memory after it is freed\n    7 |   return *p;\n      |          ^~",
   "ERROR: AddressSanitizer: heap-use-after-free on address 0x6cd0757e0010\nSUMMARY: AddressSanitizer: heap-use-after-free free.c:7 in f"
  ]
 },
 {
  "name": "null pointer",
  "why": "Only wrong if n is 100 or less. The analyzers try both ways; the sanitizer happened to take the bad one.",
  "code": "#include <stddef.h>\nint f(int n) {\n  int *p = NULL;\n  if (n > 100) p = &n;\n  return *p;\n}",
  "found": [
   "",
   "",
   "null.c:5:10: warning: dereference of NULL ‘p’ [CWE-476] [-Wanalyzer-null-dereference]\n    5 |   return *p;\n      |          ^~\n  ‘f’: events 1-4\n    3 |   int *p = NULL;\n      |        ^\n      |        |\n      |        (1) ‘p’ is NULL\n    4 |   if (n > 100) p = &n;\n      |      ~  \n      |      |\n      |      (2) following ‘false’ branch... ─>─┐\n      |                                         │\n      |                                         │\n      |┌────────────────────────────────────────┘\n    5 |│  return *p;\n      |│         ~~\n      |│         |\n      |└────────>(3) ...to here\n      |          (4) ⚠️  dereference of NULL ‘p’",
   "null.c:5:10: warning: Dereference of null pointer (loaded from variable 'p') [core.NullDereference]\n    5 |   return *p;\n      |          ^~\nnull.c:3:3: note: 'p' initialized to a null pointer value\n    3 |   int *p = NULL;\n      |   ^~~~~~\nnull.c:4:7: note: Assuming 'n' is <= 100\n    4 |   if (n > 100) p = &n;\n      |       ^~~~~~~\nnull.c:4:3: note: Taking false branch\n    4 |   if (n > 100) p = &n;\n      |   ^\nnull.c:5:10: note: Dereference of null pointer (loaded from variable 'p')\n    5 |   return *p;\n      |          ^~",
   "null.c:5:10: runtime error: load of null pointer of type 'int'\nERROR: AddressSanitizer: SEGV on unknown address 0x000000000000\nSUMMARY: AddressSanitizer: SEGV null.c:5 in f"
  ]
 },
 {
  "name": "memory never freed",
  "why": "One of the two ways out forgets to free. The analyzers follow each way, and the sanitizer counts at the end.",
  "code": "#include <stdlib.h>\nint f(int n) {\n  int *p = malloc(sizeof(int));\n  if (!p) return 0;\n  *p = n;\n  if (n > 2) return 1;\n  free(p);\n  return 0;\n}",
  "found": [
   "",
   "",
   "leak.c:6:21: warning: leak of ‘p’ [CWE-401] [-Wanalyzer-malloc-leak]\n    6 |   if (n > 2) return 1;\n      |                     ^\n  ‘f’: events 1-5\n    3 |   int *p = malloc(sizeof(int));\n      |            ^~~~~~~~~~~~~~~~~~~\n      |            |\n      |            (1) allocated here\n    4 |   if (!p) return 0;\n      |      ~      \n      |      |\n      |      (2) assuming ‘p’ is non-NULL\n      |      (3) following ‘false’ branch (when ‘p’ is non-NULL)... ─>─┐\n      |                                                                │\n      |                                                                │\n      |┌───────────────────────────────────────────────────────────────┘\n    5 |│  *p = n;\n      |│  ~~~~~~    \n      |│     |\n      |└────>(4) ...to here\n    6 |   if (n > 2) return 1;\n      |      ~      \n      |      |\n      |      (5) following ‘true’ branch (when ‘n > 2’)... ─>─┐\n      |                                                       │\n  ‘f’: events 6-7\n      |                                                       │\n      |┌──────────────────────────────────────────────────────┘\n    6 |│  if (n > 2) return 1;\n      |│                    ^\n      |│                    |\n      |└───────────────────>(6) ...to here\n      |                     (7) ⚠️  ‘p’ leaks here; was allocated at (1)",
   "leak.c:6:21: warning: Potential leak of memory pointed to by 'p' [unix.Malloc]\n    6 |   if (n > 2) return 1;\n      |                     ^\nleak.c:3:12: note: Memory is allocated\n    3 |   int *p = malloc(sizeof(int));\n      |            ^~~~~~~~~~~~~~~~~~~\nleak.c:4:7: note: Assuming 'p' is non-null\n    4 |   if (!p) return 0;\n      |       ^~\nleak.c:4:3: note: Taking false branch\n    4 |   if (!p) return 0;\n      |   ^\nleak.c:6:7: note: Assuming 'n' is > 2\n    6 |   if (n > 2) return 1;\n      |       ^~~~~\nleak.c:6:3: note: Taking true branch\n    6 |   if (n > 2) return 1;\n      |   ^\nleak.c:6:21: note: Potential leak of memory pointed to by 'p'\n    6 |   if (n > 2) return 1;\n      |                     ^",
   "ERROR: LeakSanitizer: detected memory leaks\nSUMMARY: AddressSanitizer: 4 byte(s) leaked in 1 allocation(s)."
  ]
 },
 {
  "name": "number too big",
  "why": "For n = 4 nothing goes wrong, so the sanitizer is silent. It would speak up for n = 3000. This bug slips through everything here.",
  "code": "int f(int n) {\n  return n * 1000000;\n}",
  "found": [
   "",
   "",
   "",
   "",
   ""
  ]
 },
 {
  "name": "divided by zero",
  "why": "Clang's analyzer combines “n is 4” with “d is n − 4”. GCC's didn't report it.",
  "code": "int f(int n) {\n  int d = n - 4;\n  if (n == 4) return 10 / d;\n  return 0;\n}",
  "found": [
   "",
   "",
   "",
   "zero.c:3:25: warning: Division by zero [core.DivideZero]\n    3 |   if (n == 4) return 10 / d;\n      |                      ~~~^~~\nzero.c:2:3: note: 'd' initialized here\n    2 |   int d = n - 4;\n      |   ^~~~~\nzero.c:3:7: note: Assuming 'n' is equal to 4\n    3 |   if (n == 4) return 10 / d;\n      |       ^~~~~~\nzero.c:3:3: note: Taking true branch\n    3 |   if (n == 4) return 10 / d;\n      |   ^\nzero.c:3:25: note: Division by zero\n    3 |   if (n == 4) return 10 / d;\n      |                      ~~~^~~",
   "zero.c:3:25: runtime error: division by zero\nERROR: AddressSanitizer: FPE on unknown address 0x5fc2894fd294\nSUMMARY: AddressSanitizer: FPE zero.c:3 in f"
  ]
 },
 {
  "name": "address of a dead variable",
  "why": "A plain rule about one line is enough: never return the address of a local variable.",
  "code": "int *g(void) {\n  int x = 5;\n  return &x;\n}\nint f(int n) {\n  return *g() + n;\n}",
  "found": [
   "local.c:3:10: warning: function returns address of local variable [-Wreturn-local-addr]\n    3 |   return &x;\n      |          ^~",
   "local.c:3:11: warning: address of stack memory associated with local variable 'x' returned [-Wreturn-stack-address]\n    3 |   return &x;\n      |           ^",
   "local.c:6:10: warning: dereference of NULL ‘0’ [CWE-476] [-Wanalyzer-null-dereference]\n    6 |   return *g() + n;\n      |          ^~~~\n  ‘f’: events 1-2\n    │\n    │    5 | int f(int n) {\n    │      |     ^\n    │      |     |\n    │      |     (1) entry to ‘f’\n    │    6 |   return *g() + n;\n    │      |           ~~~\n    │      |           |\n    │      |           (2) calling ‘g’ from ‘f’\n    │\n    └──> ‘g’: events 3-4\n           │\n           │    1 | int *g(void) {\n           │      |      ^\n           │      |      |\n           │      |      (3) entry to ‘g’\n           │    2 |   int x = 5;\n           │    3 |   return &x;\n           │      |          ~~\n           │      |          |\n           │      |          (4) ‘0’ is NULL\n           │\n    <──────┘\n    │\n  ‘f’: events 5-6\n    │\n    │    6 |   return *g() + n;\n    │      |          ~^~~\n    │      |          ||\n    │      |          |(5) returning to ‘f’ from ‘g’",
   "local.c:3:3: warning: Address of stack memory associated with local variable 'x' returned to caller [core.StackAddressEscape]\n    3 |   return &x;\n      |   ^\nlocal.c:6:11: note: Calling 'g'\n    6 |   return *g() + n;\n      |           ^~~\nlocal.c:3:3: note: Address of stack memory associated with local variable 'x' returned to caller\n    2 |   int x = 5;\n      |   ~~~~~~~~~\n    3 |   return &x;\n      |   ^      ~~",
   "local.c:6:10: runtime error: load of null pointer of type 'int'\nERROR: AddressSanitizer: SEGV on unknown address 0x000000000000\nSUMMARY: AddressSanitizer: SEGV local.c:6 in f"
  ]
 },
 {
  "name": "freed twice",
  "why": "The two frees are in different functions. Ordinary warnings look at one at a time here.",
  "code": "#include <stdlib.h>\nvoid drop(int *p) { free(p); }\nint f(int n) {\n  int *p = malloc(sizeof(int));\n  drop(p);\n  if (n) free(p);\n  return n;\n}",
  "found": [
   "",
   "",
   "twice.c:6:10: warning: double-‘free’ of ‘p’ [CWE-415] [-Wanalyzer-double-free]\n    6 |   if (n) free(p);\n      |          ^~~~~~~\n  ‘f’: events 1-3\n    │\n    │    3 | int f(int n) {\n    │      |     ^\n    │      |     |\n    │      |     (1) entry to ‘f’\n    │    4 |   int *p = malloc(sizeof(int));\n    │      |            ~~~~~~~~~~~~~~~~~~~\n    │      |            |\n    │      |            (2) allocated here\n    │    5 |   drop(p);\n    │      |   ~~~~~~~\n    │      |   |\n    │      |   (3) calling ‘drop’ from ‘f’\n    │\n    └──> ‘drop’: events 4-5\n           │\n           │    2 | void drop(int *p) { free(p); }\n           │      |      ^~~~           ~~~~~~~\n           │      |      |              |\n           │      |      |              (5) first ‘free’ here\n           │      |      (4) entry to ‘drop’\n           │\n    <──────┘\n    │\n  ‘f’: events 6-7\n    │\n    │    5 |   drop(p);\n    │      |   ^~~~~~~\n    │      |   |\n    │      |   (6) returning to ‘f’ from ‘drop’",
   "twice.c:6:10: warning: Attempt to free released memory [unix.Malloc]\n    6 |   if (n) free(p);\n      |          ^~~~~~~\ntwice.c:4:12: note: Memory is allocated\n    4 |   int *p = malloc(sizeof(int));\n      |            ^~~~~~~~~~~~~~~~~~~\ntwice.c:5:3: note: Calling 'drop'\n    5 |   drop(p);\n      |   ^~~~~~~\ntwice.c:2:21: note: Memory is released\n    2 | void drop(int *p) { free(p); }\n      |                     ^~~~~~~\ntwice.c:5:3: note: Returning; memory was released via 1st parameter\n    5 |   drop(p);\n      |   ^~~~~~~\ntwice.c:6:7: note: Assuming 'n' is not equal to 0\n    6 |   if (n) free(p);\n      |       ^\ntwice.c:6:3: note: Taking true branch\n    6 |   if (n) free(p);\n      |   ^\ntwice.c:6:10: note: Attempt to free released memory\n    6 |   if (n) free(p);\n      |          ^~~~~~~",
   "ERROR: AddressSanitizer: attempting double-free on 0x7870d49e0010 in thread T0:\nSUMMARY: AddressSanitizer: double-free twice.c:6 in f"
  ]
 },
 {
  "name": "wrong printf type",
  "why": "The compiler knows the rules of printf, although it is just a library function.",
  "code": "#include <stdio.h>\nint f(int n) {\n  printf(\"%s\\n\", n);\n  return 0;\n}",
  "found": [
   "format.c:3:12: warning: format ‘%s’ expects argument of type ‘char *’, but argument 2 has type ‘int’ [-Wformat=]\n    3 |   printf(\"%s\\n\", n);\n      |           ~^     ~\n      |            |     |\n      |            |     int\n      |            char *\n      |           %d",
   "format.c:3:18: warning: format specifies type 'char *' but the argument has type 'int' [-Wformat]\n    3 |   printf(\"%s\\n\", n);\n      |           ~~     ^\n      |           %d",
   "",
   "",
   "ERROR: AddressSanitizer: SEGV on unknown address 0x000000000004\nSUMMARY: AddressSanitizer: SEGV format.c:3 in f"
  ]
 }
]"""
    )
    REAL = json.loads(
        r"""{
 "GCC: GIMPLE": "int tickets (int people, int price)\n{\n  unsigned int ivtmp.7;\n  int fee;\n  int total;\n  int _1;\n  int _2;\n  int _3;\n  unsigned int _13;\n  unsigned int _17;\n\n  <bb 2> [local count: 118111600]:\n  if (people_6(D) > 0)\n    goto <bb 3>; [89.00%]\n  else\n    goto <bb 5>; [11.00%]\n\n  <bb 3> [local count: 105119324]:\n  _1 = price_8(D) * 2;\n  fee_9 = _1 + 1;\n  _13 = (unsigned int) people_6(D);\n  _17 = _13 * 4;\n\n  <bb 4> [local count: 955630224]:\n  # total_14 = PHI <total_10(4), 0(3)>\n  # ivtmp.7_4 = PHI <ivtmp.7_12(4), 0(3)>\n  _2 = (int) ivtmp.7_4;\n  _3 = _2 + total_14;\n  total_10 = _3 + fee_9;\n  ivtmp.7_12 = ivtmp.7_4 + 4;\n  if (ivtmp.7_12 != _17)\n    goto <bb 4>; [89.00%]\n  else\n    goto <bb 5>; [11.00%]\n\n  <bb 5> [local count: 118111600]:\n  # total_15 = PHI <total_10(4), 0(2)>\n  return total_15;\n\n}",
 "GCC: assembly": "_Z7ticketsii:\n    endbr64\n    test    edi, edi\n    jle .L4\n    lea ecx, 1[rsi+rsi]\n    sal edi, 2\n    xor edx, edx\n    xor eax, eax\n.L3:\n    add eax, edx\n    add edx, 4\n    add eax, ecx\n    cmp edx, edi\n    jne .L3\n    ret\n.L4:\n    xor eax, eax\n    ret",
 "Clang: LLVM IR": "define dso_local noundef i32 @_Z7ticketsii(i32 noundef %0, i32 noundef %1) local_unnamed_addr #0 {\n  %3 = icmp sgt i32 %0, 0\n  br i1 %3, label %4, label %16\n\n4:                                                ; preds = %2\n  %5 = shl i32 %1, 1\n  %6 = add nsw i32 %0, -1\n  %7 = add i32 %5, 5\n  %8 = mul i32 %6, %7\n  %9 = add nuw i32 %0, 2147483646\n  %10 = mul i32 %6, %9\n  %11 = shl i32 %10, 1\n  %12 = and i32 %11, -4\n  %13 = add i32 %8, %12\n  %14 = add i32 %13, %5\n  %15 = add i32 %14, 1\n  br label %16\n\n16:                                               ; preds = %4, %2\n  %17 = phi i32 [ 0, %2 ], [ %15, %4 ]\n  ret i32 %17\n}",
 "Clang: assembly": "_Z7ticketsii:\n    test    edi, edi\n    jle .LBB0_1\n    lea eax, [rdi - 1]\n    lea ecx, [2*rsi + 5]\n    imul    ecx, eax\n    add edi, 2147483646\n    imul    edi, eax\n    and edi, -2\n    lea eax, [rcx + 2*rdi]\n    lea eax, [rax + 2*rsi]\n    inc eax\n    ret\n.LBB0_1:\n    xor eax, eax\n    ret"
}"""
    )

    BASE = """
    const NS = "http://www.w3.org/2000/svg";
    const make = (tag, attrs = {}, text) => {
      const node = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    // Range inputs, one per [trait, label, min, max, step, text of the value].
    const knobs = (model, list) => {
      const box = document.createElement("div"); box.className = "knobs";
      const shown = list.map(([key, label, min, max, step, say]) => {
        const row = document.createElement("label"), input = document.createElement("input");
        const out = document.createElement("b");
        Object.assign(input, { type: "range", min, max, step });
        input.addEventListener("input", () => {
          model.set(key, +input.value); model.save_changes();
        });
        row.append(label, input, out); box.append(row);
        return () => { input.value = model.get(key); out.textContent = say(model.get(key)); };
      });
      return [box, () => shown.forEach(f => f())];
    };
    // Follow a drag: calls move(x, y) in the drawing's own units.
    const follow = (svg, target, move) => {
      let on = false;
      const at = e => {
        const b = svg.getBoundingClientRect(), v = svg.viewBox.baseVal;
        move((e.clientX - b.left) / b.width * v.width, (e.clientY - b.top) / b.height * v.height);
      };
      target.addEventListener("pointerdown", e => {
        on = true; target.setPointerCapture(e.pointerId); at(e);
      });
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
    const button = (text, act) => {
      const b = document.createElement("button"); b.textContent = text;
      b.addEventListener("click", act); return b;
    };
    const press = (g, act) => {
      g.setAttribute("tabindex", 0); g.setAttribute("role", "button"); g.style.cursor = "pointer";
      g.addEventListener("click", act);
      g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); } });
    };
    """
    CORE = r"""
    const C = { front: "#257de0", middle: "#d9700a", back: "#8b5cf6", good: "#0f9d76", bad: "#e5383b", grey: "#8a8f98" };
    const h = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };
    const later = (act, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => act(...a), ms); }; };
    const ask = (model, change) => { model.set("ask", { ...model.get("ask"), ...change }); model.save_changes(); };
    // A row of buttons of which one is on.
    const pick = (names, act) => {
      const bar = h("div", "bar"), all = names.map(n => { const b = button(n, () => act(n)); bar.append(b); return [n, b]; });
      return [bar, now => all.forEach(([n, b]) => b.setAttribute("aria-pressed", n === now))];
    };
    const FEATURES = { "all parts": null, "compiles fast": "speed", "clear errors": "errors", "correct code": "correct", "fast programs": "fast", "safe programs": "safe", "easy to debug": "debug" };
    const views = {};

    views.map = ({ model, el }) => {
      const { parts, links } = model.get("fixed");
      let who = "GCC", feature = "all parts", open = "parser";
      const [a, setA] = pick(["GCC", "Clang"], n => { who = n; draw(); });
      const [b, setB] = pick(Object.keys(FEATURES), n => {
        feature = n; const key = FEATURES[n], here = parts.find(p => p.id === open);
        if (key && !here.notes[key]) open = parts.find(p => p.notes[key]).id;
        draw();
      });
      const svg = make("svg", { viewBox: "0 0 760 372" }), say = h("div", "say card");
      const W = 134, H = 46, X = c => 8 + c * 152, Y = r => 12 + r * 98;
      const hue = p => ["driver", "text", "parser", "meaning", "lower", "modules", "diag"].includes(p.id) ? C.front : p.id === "middle" ? C.middle : ["select", "regs", "emit", "link"].includes(p.id) ? C.back : C.grey;
      const note = p => { const n = p.notes[FEATURES[feature]]; return n && (n[who] || n); };
      function draw() {
        setA(who); setB(feature); svg.replaceChildren();
        const at = Object.fromEntries(parts.map(p => [p.id, p]));
        for (const [i, [f, t]] of [...links.both, ...links[who]].entries()) {
          const p = at[f], q = at[t], chain = i < 9, dx = q.col - p.col, dy = q.row - p.row;
          const cx = k => X(k.col) + W / 2, cy = k => Y(k.row) + H / 2;
          const [x1, y1, x2, y2] = dy === 0 ? [cx(p) + Math.sign(dx) * W / 2, cy(p), cx(q) - Math.sign(dx) * (W / 2 + 3), cy(q)]
            : [cx(p) + dx * 40, cy(p) + Math.sign(dy) * H / 2, cx(q) - dx * 40, cy(q) - Math.sign(dy) * (H / 2 + 3)];
          const ang = Math.atan2(y2 - y1, x2 - x1), tip = [[x2, y2], [x2 - 8 * Math.cos(ang - .45), y2 - 8 * Math.sin(ang - .45)], [x2 - 8 * Math.cos(ang + .45), y2 - 8 * Math.sin(ang + .45)]];
          svg.append(make("line", { x1, y1, x2: x2 - 5 * Math.cos(ang), y2: y2 - 5 * Math.sin(ang), stroke: C.grey, "stroke-width": chain ? 2.5 : 1.3, "stroke-dasharray": chain ? "" : "4 3" }), make("polygon", { points: path(tip), fill: C.grey }));
        }
        for (const p of parts) {
          const dim = FEATURES[feature] && !note(p), g = make("g", { opacity: dim ? .25 : 1, "aria-label": p.names[who][0] }), c = hue(p);
          g.append(make("rect", { x: X(p.col), y: Y(p.row), width: W, height: H, rx: 8, class: "box" }), make("rect", { x: X(p.col), y: Y(p.row), width: W, height: H, rx: 8, fill: c, "fill-opacity": p.id === open ? .38 : .13, stroke: c, "stroke-width": p.id === open ? 3 : 1.5 }));
          g.append(make("text", { x: X(p.col) + W / 2, y: Y(p.row) + H / 2 + 4, "text-anchor": "middle", class: p.names[who][0].length > 17 ? "node tight" : "node" }, p.names[who][0]));
          press(g, () => { open = p.id; draw(); }); svg.append(g);
        }
        const p = at[open], n = p.names[who];
        say.replaceChildren(h("b", "", n[0]), document.createTextNode(" "), h("code", "", n[1]), h("div", "", `${p.what} It passes on: ${p.out}.`));
        const keys = FEATURES[feature] ? [feature] : Object.keys(FEATURES).filter(k => p.notes[FEATURES[k]]);
        for (const k of keys) { const v = p.notes[FEATURES[k]]; if (v) { const d = h("div", "why"); d.append(h("b", "", k + ": "), document.createTextNode(v[who] || v)); say.append(d); } }
      }
      const top = h("div", "bar"); top.append(a, b); el.append(a, b, svg, say); draw();
    };

    views.bridge = ({ el }) => {
      let n = 4, m = 5;
      const L = ["C++", "C", "Fortran", "Rust", "Swift", "Ada", "Zig", "Go"], M = ["x86", "ARM", "RISC-V", "PowerPC", "WebAssembly", "MIPS", "SPARC", "AVR"];
      const svg = make("svg", { viewBox: "0 0 760 250" }), say = h("div", "say"), box = h("div", "knobs");
      const knob = (label, get, set) => { const r = h("label", "", label), i = document.createElement("input"), o = h("b", "", get()); Object.assign(i, { type: "range", min: 1, max: 8, step: 1, value: get() }); i.addEventListener("input", () => { set(+i.value); o.textContent = i.value; draw(); }); r.append(i, o); return r; };
      box.append(knob("languages", () => n, v => { n = v; }), knob("processors", () => m, v => { m = v; }));
      function draw() {
        svg.replaceChildren(); const y = (i, k) => 30 + (i + .5) * 200 / k;
        for (const [x0, mid] of [[0, false], [390, true]]) {
          const a = x0 + 70, b = x0 + 270, c = x0 + 170;
          svg.append(make("text", { x: c, y: 16, "text-anchor": "middle", class: "big" }, mid ? `shared middle: ${n} + ${m} = ${n + m} parts` : `direct: ${n} × ${m} = ${n * m} translators`));
          for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) if (!mid) svg.append(make("line", { x1: a, y1: y(i, n), x2: b, y2: y(j, m), stroke: C.bad, "stroke-opacity": .6, "stroke-width": 1.3 }));
          if (mid) { for (let i = 0; i < n; i++) svg.append(make("line", { x1: a, y1: y(i, n), x2: c, y2: 130, stroke: C.front, "stroke-width": 2 })); for (let j = 0; j < m; j++) svg.append(make("line", { x1: c, y1: 130, x2: b, y2: y(j, m), stroke: C.back, "stroke-width": 2 })); svg.append(make("circle", { cx: c, cy: 130, r: 11, fill: C.middle })); }
          for (let i = 0; i < n; i++) svg.append(make("text", { x: a - 7, y: y(i, n) + 4, "text-anchor": "end" }, L[i]));
          for (let j = 0; j < m; j++) svg.append(make("text", { x: b + 7, y: y(j, m) + 4 }, M[j]));
        }
        say.textContent = n * m > n + m ? `One more language costs ${m} new translators on the left, and one new part on the right.` : "With so few, the detour doesn't pay off yet.";
      }
      el.append(box, svg, say); draw();
    };

    // Lines of one form; those that come from the chosen source line are lit.
    const listing = (rows, lit, tone, choose) => {
      const pre = h("pre", "code");
      for (const [text, line, deep] of rows) { const d = h("div", line && lit === line ? "lit" : "", "  ".repeat(+deep || 0) + text); d.style.setProperty("--tone", tone); if (choose && line) d.addEventListener("click", () => choose(line)); pre.append(d); }
      return pre;
    };
    const TONE = { "Tokens": C.front, "Tree": C.front, "Simple steps": C.middle, "One name each": C.middle, "Improved": C.middle, "Assembly": C.back };
    const TELL = {
      "Tokens": "The lexer cut the text into words, numbers and signs. Spaces and comments are gone.",
      "Tree": "The parser found out what belongs together. Deeper lines are done first.",
      "Simple steps": "One operation per line. Loops became blocks that jump to each other.",
      "One name each": "Each value got its own name (SSA). Where two can arrive, phi picks one, depending on where we came from.",
      "Improved": "The same answer, with less work.",
      "Assembly": "Instructions for an x86-64 processor. Seven registers may hold values here.",
    };
    const editor = (model, rows) => { const t = h("textarea", "code"); t.rows = rows; t.spellcheck = false; t.setAttribute("aria-label", "source code"); t.value = model.get("ask").text; t.addEventListener("input", later(() => ask(model, { text: t.value }), 350)); return t; };
    const messages = (problems, fix) => {
      const box = h("div", "msgs");
      for (const p of problems) { const d = h("div", "msg " + p.kind); d.append(h("pre", "", p.show)); if (p.fix && fix) d.append(button("apply this fix", () => fix(p.fix))); box.append(d); }
      return box;
    };

    views.stages = ({ model, el }) => {
      const full = model.get("fixed").full; let form = full ? "Assembly" : "Tokens", lit = full ? 7 : 6;
      const text = editor(model, full ? 14 : 10), [bar, set] = pick(Object.keys(TONE), n => { form = n; draw(); });
      const say = h("div", "say"), left = h("div"), right = h("div"), two = h("div", "two"), lines = h("div"), out = h("div");
      left.append(text, lines); right.append(bar, out); two.append(left, right); el.append(two, say);
      if (full) {
        const names = ["inline", "simplify", "reuse", "hoist", "step up", "clean"], row = h("div", "bar"); row.append(h("span", "", "passes:"));
        const on = new Set(names), all = names.map(n => { const b = button(n, () => { on.has(n) ? on.delete(n) : on.add(n); b.setAttribute("aria-pressed", on.has(n)); ask(model, { order: ["inline", "simplify", "reuse", "hoist", "step up", "simplify", "clean"].filter(x => on.has(x)) }); }); b.setAttribute("aria-pressed", true); return b; });
        row.append(...all); const r = h("label", "", " registers "), i = document.createElement("input"), o = h("b", "", "7"); Object.assign(i, { type: "range", min: 1, max: 7, step: 1, value: 7 });
        i.addEventListener("input", () => { o.textContent = i.value; ask(model, { registers: +i.value }); }); r.append(i, o); row.append(r); el.prepend(row);
      }
      const choose = l => { lit = l; draw(); };
      text.addEventListener("click", () => choose(text.value.slice(0, text.selectionStart).split("\n").length));
      text.addEventListener("keyup", () => choose(text.value.slice(0, text.selectionStart).split("\n").length));
      const draw = () => {
        const d = model.get("data"), forms = d.forms || {}; set(form);
        const broken = d.problems.some(p => p.kind === "error"); let rows = forms[form]; out.replaceChildren();
        if (!rows) out.append(messages(d.problems, null));
        else if (form === "Tokens") { const box = h("div", "chips"); for (const [t, l, k] of rows) { const c = h("span", (l === lit ? "lit " : "") + k, t); c.style.setProperty("--tone", C.front); c.addEventListener("click", () => choose(l)); box.append(c); } out.append(box); }
        else { out.append(listing(rows, lit, TONE[form], choose)); if (d.problems.length) out.append(messages(d.problems, null)); }
        lines.textContent = `Line ${lit} is lit: ${(text.value.split("\n")[lit - 1] || "").trim() || "(empty)"}`; lines.className = "small";
        say.textContent = broken ? "With an error the later stages have nothing to work on. The compiler stops after the front end." : `${full && form === "Assembly" ? "Instructions for an x86-64 processor." : TELL[form]} ${full || form === "Improved" ? d.run + (full && d.memory !== undefined ? ` Lines that touch memory: ${d.memory}.` : "") : ""}`;
      };
      model.on("change:data", draw); draw();
    };

    views.errors = ({ model, el }) => {
      const slips = model.get("fixed").slips, text = editor(model, 10), bar = h("div", "bar"), say = h("div", "say"), out = h("div"), real = h("div");
      const put = t => { text.value = t; ask(model, { text: t }); };
      const all = slips.map(s => { const b = button(s.name, () => put(s.text)); bar.append(b); return [s, b]; });
      const tricks = { place: "point behind the last good token", spell: "look for a similar word", resync: "skip to a safe place", remember: "complain about a name once" };
      const row = h("div", "bar"); row.append(h("span", "", "tricks:"));
      const toggles = Object.entries(tricks).map(([k, name]) => { const b = button(name, () => { const off = new Set(model.get("ask").off); off.has(k) ? off.delete(k) : off.add(k); ask(model, { off: [...off] }); }); row.append(b); return [k, b]; });
      const fix = ([a, b, t]) => put(text.value.slice(0, a) + t + text.value.slice(b));
      const two = h("div", "two"), l = h("div"), r = h("div"); l.append(text); r.append(out); two.append(l, r); el.append(bar, row, two, say, real);
      const draw = () => {
        const d = model.get("data"), a = model.get("ask"); all.forEach(([s, b]) => b.setAttribute("aria-pressed", s.text === a.text)); toggles.forEach(([k, b]) => b.setAttribute("aria-pressed", !a.off.includes(k)));
        out.replaceChildren(messages(d.problems, fix));
        say.textContent = !d.count ? "No complaints: this compiles." : d.count > d.best ? `${d.count} messages now, ${d.best} with all tricks on. The extra ones are not your mistakes: the compiler lost its way.` : d.count > 1 ? `${d.count} messages.` : "One message.";
        real.replaceChildren();
        if (d.real && (d.real["GCC 15.2"] || d.real["Clang 21.1"])) for (const [n, t] of Object.entries(d.real)) { const x = document.createElement("details"); x.append(h("summary", "", `What ${n} says (errors: ${(t.match(/ error:/g) || []).length}, warnings: ${(t.match(/ warning:/g) || []).length})`), h("pre", "code", t || "nothing")); real.append(x); }
      };
      model.on("change:data", draw); draw();
    };

    views.typo = ({ el }) => {
      let a = "retrun", b = "return", cell = null;
      const field = (label, get, set) => { const r = h("label", "", label + " "), i = document.createElement("input"); Object.assign(i, { type: "text", maxLength: 10, value: get() }); i.addEventListener("input", () => { set(i.value.replace(/\s/g, "")); cell = null; draw(); }); r.append(i); return [r, i]; };
      const [f1, i1] = field("you typed", () => a, v => { a = v; }), [f2, i2] = field("known word", () => b, v => { b = v; });
      const bar = h("div", "bar"), more = h("div", "bar"), svg = make("svg", { viewBox: "0 0 620 372" }), say = h("div", "say"); bar.append(f1, f2);
      for (const [x, y] of [["retrun", "return"], ["totl", "total"], ["cuont", "count"], ["pirce", "price"], ["fee", "step"], ["i", "n"]]) more.append(button(`${x} → ${y}`, () => { a = i1.value = x; b = i2.value = y; cell = null; draw(); }));
      function draw() {
        const D = [], from = [];
        for (let i = 0; i <= a.length; i++) { D.push([]); from.push([]); for (let j = 0; j <= b.length; j++) {
          const w = [];
          if (i) w.push([D[i - 1][j] + 1, i - 1, j, `“${a[i - 1]}” is one letter too many`]);
          if (j) w.push([D[i][j - 1] + 1, i, j - 1, `“${b[j - 1]}” is missing`]);
          if (i && j) w.push([D[i - 1][j - 1] + (a[i - 1] !== b[j - 1]), i - 1, j - 1, a[i - 1] === b[j - 1] ? `“${a[i - 1]}” fits` : `“${a[i - 1]}” instead of “${b[j - 1]}”`]);
          if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) w.push([D[i - 2][j - 2] + 1, i - 2, j - 2, `“${a[i - 2]}${a[i - 1]}” are swapped`]);
          const best = w.length ? w.reduce((p, q) => q[0] < p[0] || (q[0] === p[0] && q[1] < i && q[2] < j && !(p[1] < i && p[2] < j)) ? q : p) : [0, 0, 0, "start"]; D[i].push(best[0]); from[i].push(best);
        } }
        const way = []; let i = a.length, j = b.length, steps = []; while (i || j) { way.push(i + "," + j); const f = from[i][j]; if (f[0] !== D[f[1]][f[2]]) steps.unshift(f[3]); [i, j] = [f[1], f[2]]; } way.push("0,0");
        svg.replaceChildren(); svg.setAttribute("viewBox", `0 0 620 ${Math.max(150, 66 + a.length * 29)}`); const S = 29, X = j => 60 + j * S, Y = i => 42 + i * S;
        [...a].forEach((c, k) => svg.append(make("text", { x: 38, y: Y(k + 1) + 5, "text-anchor": "middle", class: "big" }, c))); [...b].forEach((c, k) => svg.append(make("text", { x: X(k + 1), y: 20, "text-anchor": "middle", class: "big" }, c)));
        for (let i = 0; i <= a.length; i++) for (let j = 0; j <= b.length; j++) {
          const on = way.includes(i + "," + j), f = from[i][j], used = cell && from[cell[0]][cell[1]][1] === i && from[cell[0]][cell[1]][2] === j && (cell[0] !== i || cell[1] !== j), g = make("g", { "aria-label": `row ${i} column ${j}` });
          g.append(make("rect", { x: X(j) - 13, y: Y(i) - 13, width: 26, height: 26, rx: 5, fill: on ? C.front : C.grey, "fill-opacity": on ? .35 : .1, stroke: used ? C.middle : cell && cell[0] === i && cell[1] === j ? C.front : "none", "stroke-width": 2.5 }), make("text", { x: X(j), y: Y(i) + 5, "text-anchor": "middle", class: "big" }, D[i][j]));
          g.addEventListener("pointerenter", () => { if (!cell || cell[0] !== i || cell[1] !== j) { cell = [i, j]; draw(); } }); svg.append(g);
        }
        const d = D[a.length][b.length], long = Math.max(a.length, b.length), short = Math.min(a.length, b.length), limit = long <= 1 ? 0 : long - short <= 1 ? Math.max(Math.floor(long / 3), 1) : Math.floor((long + 2) / 3);
        const T = (x, y, t, k) => svg.append(make("text", { x, y, class: k || "" }, t));
        T(400, 60, `distance ${d}, limit ${limit}`, "big"); T(400, 84, d <= limit ? (d ? "→ “did you mean " + b + "?”" : "→ the same word") : "→ too different: no suggestion"); (steps.length ? steps : ["nothing to repair"]).slice(0, 9).forEach((s, k) => T(400, 116 + k * 20, "• " + s));
        say.textContent = cell ? `This cell compares “${a.slice(0, cell[0])}” with “${b.slice(0, cell[1])}”. Cheapest: ${from[cell[0]][cell[1]][3]}, on top of the orange cell.` : "Move over a cell to see where its number comes from.";
      }
      el.append(bar, more, svg, say); draw();
    };

    views.passes = ({ model, el }) => {
      const about = { "simplify": "works out what is known: 8 / 2 becomes 4", "reuse": "keeps the first of two equal calculations", "hoist": "moves steady work in front of the loop", "step up": "turns i * 4 into + 4 per round", "clean": "removes what nobody uses" };
      const row = h("div", "bar"), line = h("div", "bar"), two = h("div", "two"), svg = make("svg", { viewBox: "0 0 360 260" }), l = h("div"), r = h("div"), say = h("div", "say"); let shown = null;
      row.append(h("span", "", "add a pass:")); Object.entries(about).forEach(([n, t]) => { const b = button("+ " + n, () => { const o = model.get("ask").order; if (o.length < 8) { shown = null; ask(model, { order: [...o, n] }); } }); b.title = t; row.append(b); }); row.append(button("clear", () => { shown = null; ask(model, { order: [] }); }));
      const k = h("label", "", "people "), inp = document.createElement("input"), o = h("b", "", model.get("ask").people); Object.assign(inp, { type: "range", min: 0, max: 40, step: 1, value: model.get("ask").people }); inp.addEventListener("input", () => { o.textContent = inp.value; ask(model, { people: +inp.value }); }); k.append(inp, o); row.append(k);
      l.append(svg); two.append(l, r); el.append(row, line, two, say);
      const draw = () => {
        const { history, answer, best } = model.get("data"), n = history.length - 1, at = shown === null || shown > n ? n : shown, top = Math.max(...history.map(x => x[1]), 1);
        line.replaceChildren(h("span", "", "your order:")); if (!n) line.append(h("i", "", "nothing yet"));
        history.slice(1).forEach(([name], i) => { const b = button(`${i + 1}. ${name} ✕`, () => { shown = null; const q = [...model.get("ask").order]; q.splice(i, 1); ask(model, { order: q }); }); line.append(b); });
        svg.replaceChildren(make("text", { x: 4, y: 14 }, "cost of one call; click a bar"));
        history.forEach(([name, cost], i) => { const y = 24 + i * 25, g = make("g", { "aria-label": `after ${name}` }); g.append(make("rect", { x: 70, y, width: Math.max(2, cost / top * 235), height: 19, rx: 4, fill: C.middle, "fill-opacity": i === at ? .85 : .35 }), make("text", { x: 64, y: y + 14, "text-anchor": "end" }, name), make("text", { x: 76 + Math.max(2, cost / top * 235), y: y + 14 }, cost)); press(g, () => { shown = i; draw(); }); svg.append(g); });
        const old = new Set((at ? history[at - 1][2] : history[0][2]).map(x => x[0])); r.replaceChildren(h("div", "small", at ? `after ${at}. ${history[at][0]} — new lines are lit` : "before any pass")); const pre = h("pre", "code");
        history[at][2].forEach(([t, , d]) => { const x = h("div", old.has(t) ? "" : "lit", "  ".repeat(d) + t); x.style.setProperty("--tone", C.middle); pre.append(x); }); r.append(pre);
        const last = history[n]; say.textContent = `${at ? `“${history[at][0]}” ${about[history[at][0]]}. ` : ""}The answer is always ${answer}. ${last[1] <= best ? "This is as cheap as the standard order." : `The standard order gets the cost down to ${best}. Can you?`}`;
      };
      model.on("change:data", draw); draw();
    };

    views.hunt = ({ model, el }) => {
      const bugs = { "forgets a step": "lost", "takes < for <=": "edge", "divides too early": "early", "x * 2 / 2 → x": "half" };
      const [bar, set] = pick(Object.keys(bugs), n => ask(model, { bug: bugs[n] })), two = h("div", "two"), l = h("div"), r = h("div"), say = h("div", "say"); two.append(l, r); el.append(bar, two, say, button("roll new strange tests", () => ask(model, { seed: model.get("ask").seed + 1 })));
      const why = { lost: "A value is used that nobody makes. The compiler can see that without running anything.", edge: "The code looks perfectly healthy, but every answer is wrong. One ordinary test is enough.", early: "With people = 0 the loop never ran, so nothing was divided. Now the division comes first, and the program crashes.", half: "Looks like school maths. But price * 2 can grow too big for an int and wrap around, and then the halves differ." };
      const draw = () => {
        const d = model.get("data"), bug = model.get("ask").bug; set(Object.keys(bugs).find(k => bugs[k] === bug)); l.replaceChildren(h("div", "small", "what the broken compiler made — changes are lit, lost lines crossed out"));
        const pre = h("pre", "code"); d.after.forEach(([t, mark, dd]) => { const x = h("div", mark === "?" ? "lit" : mark === "-" ? "lit gone" : "", "  ".repeat(dd) + t); x.style.setProperty("--tone", C.bad); pre.append(x); }); l.append(pre);
        r.replaceChildren(h("div", "small", "three safety nets")); d.nets.forEach(([n, caught, t]) => { const c = h("div", "net " + (caught ? "yes" : "no")); c.append(h("b", "", `${caught ? "✓ caught" : "✗ missed"} · ${n}`), h("div", "", t)); r.append(c); }); say.textContent = why[bug];
      };
      model.on("change:data", draw); draw();
    };

    views.registers = ({ model, el }) => {
      const HUES = ["#257de0", "#0f9d76", "#d9700a", "#8b5cf6", "#c2338b", "#5b8c00", "#00838f"], NAMES = ["ecx", "esi", "edi", "r8d", "r9d", "r10d", "r11d"];
      const box = h("div", "knobs"), k = h("label", "", "registers "), inp = document.createElement("input"), o = h("b"); Object.assign(inp, { type: "range", min: 1, max: 7, step: 1, value: model.get("ask").count }); inp.addEventListener("input", () => ask(model, { count: +inp.value })); k.append(inp, o); box.append(k);
      const two = h("div", "two"), l = h("div"), r = h("div"), svg = make("svg", { viewBox: "0 0 400 330" }), say = h("div", "say"); l.append(svg); two.append(l, r); el.append(box, two, say); let t = null;
      const draw = () => {
        const d = model.get("data"), n = model.get("ask").count; o.textContent = n; const X = v => 82 + (v + 1) / (d.end + 1) * 305, row = 18, most = Math.max(...d.need); svg.replaceChildren();
        d.bars.forEach(([name, a, b, home], i) => { const y = 8 + i * row, c = home < 0 ? C.grey : HUES[home]; svg.append(make("text", { x: 76, y: y + 11, "text-anchor": "end" }, name), make("rect", { x: X(a) - 2, y, width: Math.max(5, X(b) - X(a) + 4), height: 13, rx: 3, fill: c, "fill-opacity": home < 0 ? .25 : .75, stroke: c, "stroke-dasharray": home < 0 ? "3 2" : "" })); });
        const base = 8 + d.bars.length * row + 78, S = 62 / Math.max(most, 8);
        d.need.forEach((v, i) => svg.append(make("rect", { x: X(i - 1) - 2, y: base - v * S, width: Math.max(3, 305 / (d.end + 1) - 1), height: v * S, fill: v > n ? C.bad : C.good, "fill-opacity": .7 }))); svg.append(make("line", { x1: 80, x2: 392, y1: base - n * S, y2: base - n * S, stroke: C.grey, "stroke-width": 2 }), make("text", { x: 76, y: base - 20, "text-anchor": "end" }, "needed"), make("text", { x: 76, y: base - 5, "text-anchor": "end" }, "at once"), make("text", { x: 82, y: base + 16 }, "time in the program →"));
        r.replaceChildren(h("div", "small", "assembly — lines that touch memory are lit")); const pre = h("pre", "code"); d.asm.forEach(([t, , dd]) => { const x = h("div", t.includes("dword") ? "lit" : "", "  ".repeat(dd) + t); x.style.setProperty("--tone", C.bad); pre.append(x); }); r.append(pre);
        const out = d.bars.filter(b => b[3] < 0).map(b => b[0]); say.textContent = `At the busiest moment ${most} values are needed at once. With ${n} register${n > 1 ? "s" : ""}, ${out.length ? `${out.join(", ")} must live in memory (dashed)` : "everything fits"}.`;
      };
      model.on("change:data", draw); draw();
    };

    views.bugs = ({ model, el }) => {
      const { bugs, tools } = model.get("fixed"); let b = 0, t = 4; const svg = make("svg", { viewBox: "0 0 760 336" }), two = h("div", "two"), say = h("div", "say"), l = h("div"), r = h("div"); two.append(l, r); el.append(svg, say, two);
      const draw = () => {
        svg.replaceChildren(); tools.forEach((n, j) => { const [p, q] = n.split("|"); svg.append(make("text", { x: 265 + j * 106, y: 14, "text-anchor": "middle", class: "node" }, p), make("text", { x: 265 + j * 106, y: 30, "text-anchor": "middle" }, q)); });
        bugs.forEach((g, i) => { svg.append(make("text", { x: 4, y: 58 + i * 29, class: i === b ? "node" : "" }, g.name)); g.found.forEach((m, j) => { const x = make("g", { "aria-label": `${g.name}, ${tools[j].replace("|", " ")}` }), on = i === b && j === t; x.append(make("rect", { x: 216 + j * 106, y: 40 + i * 29, width: 98, height: 25, rx: 5, fill: m ? C.good : C.bad, "fill-opacity": on ? .65 : .2, stroke: on ? (m ? C.good : C.bad) : "none", "stroke-width": 2 }), make("text", { x: 265 + j * 106, y: 57 + i * 29, "text-anchor": "middle" }, m ? "✓ found" : "✗ silent")); press(x, () => { b = i; t = j; draw(); }); svg.append(x); }); });
        const g = bugs[b]; l.replaceChildren(h("pre", "code", g.code)); r.replaceChildren(h("div", "small", tools[t].replace("|", " ") + " says:"), h("pre", "code", g.found[t] || "(nothing)")); say.textContent = g.why;
      };
      draw();
    };

    views.build = ({ el }) => {
      const s = { files: 40, cores: 4, how: "plain #include", edit: "one .cpp file" }, MS = { "plain #include": [1.21, 0], "precompiled header": [0.61, 2.2], "import std": [0.51, 6.9] };
      const box = h("div", "knobs"), svg = make("svg", { viewBox: "0 0 760 250" }), say = h("div", "say");
      for (const [k, a, z] of [["files", 1, 100], ["cores", 1, 16]]) { const r = h("label", "", k + " "), i = document.createElement("input"), o = h("b", "", s[k]); Object.assign(i, { type: "range", min: a, max: z, step: 1, value: s[k] }); i.addEventListener("input", () => { s[k] = +i.value; o.textContent = i.value; draw(); }); r.append(i, o); box.append(r); }
      const [p, setP] = pick(Object.keys(MS), n => { s.how = n; draw(); }), [q, setQ] = pick(["everything is new", "your own shared header", "one .cpp file"], n => { s.edit = n; draw(); }); q.prepend(h("span", "", "you changed:"));
      function draw() {
        setP(s.how); setQ(s.edit); svg.replaceChildren(); const [each, once] = MS[s.how], jobs = s.edit === "one .cpp file" ? 1 : s.files, first = s.edit === "everything is new" ? once : 0, free = Array(s.cores).fill(first), bars = [];
        for (let i = 0; i < jobs; i++) { const c = free.indexOf(Math.min(...free)); bars.push([c, free[c]]); free[c] += each; }
        const end = Math.max(...free), slow = s.files * 1.21, scale = 690 / Math.max(end, 5), H = Math.min(24, 200 / s.cores);
        if (first) svg.append(make("rect", { x: 40, y: 10, width: first * scale, height: H - 3, rx: 3, fill: C.middle, "fill-opacity": .8 }));
        for (const [c, t] of bars) svg.append(make("rect", { x: 40 + t * scale, y: 10 + c * H, width: Math.max(1, each * scale - 1), height: H - 3, rx: 2, fill: C.front, "fill-opacity": .7 }));
        for (let c = 0; c < s.cores; c++) if (s.cores <= 8 || c % 2 === 0) svg.append(make("text", { x: 34, y: 10 + c * H + H / 2 + 2, "text-anchor": "end" }, c + 1));
        const grid = [1, 2, 5, 10, 20, 50, 100].find(g => Math.max(end, 5) / g <= 8); for (let v = 0; v <= Math.max(end, 5); v += grid) svg.append(make("text", { x: 40 + v * scale, y: 26 + s.cores * H, "text-anchor": "middle" }, v + " s")); svg.setAttribute("viewBox", `0 0 760 ${36 + s.cores * H}`);
        say.textContent = `You wait about ${end.toFixed(1)} s, instead of ${slow.toFixed(0)} s for all ${s.files} files one after another. ${first ? "Orange: preparing the shared headers once; the other cores wait." : ""}`;
      }
      el.append(box, p, q, svg, say); draw();
    };

    // ---- templates: which candidate wins? (checked against GCC and Clang for every choice)
    const TYPES = { "int": "3", "double": "2.5", "int*": "&n", "string": "name" };
    const SHAPES = { 1: "template<class T> T largest(T a, T b)", 2: "template<class T> T largest(T* a, T* b)", 3: "double largest(double a, double b)" };
    const number = t => t === "int" || t === "double";
    function choose(x, y, on) {
      const look = {};
      look[1] = x === y ? { ok: true, T: x, exact: true, why: `T = ${x}, from both values` } : { ok: false, why: `T would be ${x} and ${y} at once` };
      look[2] = x === "int*" && y === "int*" ? { ok: true, T: "int", exact: true, why: "T = int, because int* fits T*" } : { ok: false, why: `${x === "int*" ? y : x} is not a pointer` };
      look[3] = number(x) && number(y) ? { ok: true, exact: x === "double" && y === "double", why: x === "double" && y === "double" ? "fits exactly" : "needs int turned into double" } : { ok: false, why: `no way from ${number(x) ? y : x} to double` };
      const able = on.filter(k => look[k].ok); let win = null, rule = "";
      if (!able.length) rule = "Nothing fits, so this is an error. The message lists every candidate with its reason.";
      else if (able.length === 1) { win = able[0]; rule = "Only one candidate fits."; }
      else if (able.includes(3) && !look[3].exact) { win = 1; rule = "The template fits exactly, and the ordinary function only after a conversion."; }
      else if (able.includes(3)) { win = 3; rule = "Both fit exactly. Then an ordinary function beats a template."; }
      else { win = 2; rule = "Both fit exactly. T* accepts fewer types than T, so it is more specialised and wins."; }
      return { look, win, rule };
    }
    views.overload = ({ el }) => {
      let x = "int", y = "int", on = new Set([1, 2, 3]);
      const [a, setA] = pick(Object.keys(TYPES), t => { x = t; draw(); }), [b, setB] = pick(Object.keys(TYPES), t => { y = t; draw(); });
      a.prepend(h("span", "", "first value:")); b.prepend(h("span", "", "second value:"));
      const call = h("pre", "code"), list = h("div"), say = h("div", "say"), made = h("pre", "code"); el.append(a, b, call, list, say, made);
      function draw() {
        setA(x); setB(y); call.textContent = `largest(${TYPES[x]}, ${TYPES[y]})`; list.replaceChildren();
        const { look, win, rule } = choose(x, y, [1, 2, 3].filter(k => on.has(k)));
        for (const k of [1, 2, 3]) {
          const row = h("div", "net " + (!on.has(k) ? "off" : k === win ? "yes" : look[k].ok ? "" : "no")), sw = button(on.has(k) ? "on" : "off", () => { on.has(k) ? on.delete(k) : on.add(k); draw(); });
          sw.setAttribute("aria-pressed", on.has(k)); sw.setAttribute("aria-label", `candidate ${k}`); row.append(sw, document.createTextNode(" "), h("code", "", SHAPES[k]), h("div", "", !on.has(k) ? "not declared" : `${k === win ? "✓ chosen: " : look[k].ok ? "possible, but loses: " : "✗ "}${look[k].why}`)); list.append(row);
        }
        say.textContent = rule; const T = win && look[win].T;
        made.textContent = !win ? "error: no matching function for call to 'largest'" : win === 3 ? "// nothing to generate: this function already exists\ndouble largest(double a, double b)" : `// generated for you\n${T} largest<${T}>(${T}${win === 2 ? "*" : ""} a, ${T}${win === 2 ? "*" : ""} b) { … }`;
      }
      draw();
    };

    // ---- templates: who makes the copies?
    views.copies = ({ el }) => {
      const files = ["shop.cpp", "till.cpp", "web.cpp"], types = ["int", "double", "string"], use = { "shop.cpp": new Set(["int", "double"]), "till.cpp": new Set(["int"]), "web.cpp": new Set(["int", "string"]) }; let once = false;
      const bar = h("div", "bar"), sw = button("extern template for int", () => { once = !once; draw(); }), svg = make("svg", { viewBox: "0 0 760 262" }), say = h("div", "say"); bar.append(sw); el.append(bar, svg, say);
      function draw() {
        sw.setAttribute("aria-pressed", once); svg.replaceChildren(); let made = 0; const need = new Set();
        const T = (x, y, t, c, anchor) => svg.append(make("text", { x, y, class: c || "", "text-anchor": anchor || "middle" }, t));
        files.forEach((f, i) => {
          const x = 12 + i * 176; svg.append(make("rect", { x, y: 24, width: 160, height: 146, rx: 9, fill: C.front, "fill-opacity": .07, stroke: C.front })); T(x + 80, 16, f, "node");
          types.forEach((t, j) => {
            const has = use[f].has(t), here = has && !(once && t === "int" && i), y = 34 + j * 44; if (here) made++; if (has) need.add(t);
            const g = make("g", { "aria-label": `${f} uses ${t}` }); g.append(make("rect", { x: x + 10, y, width: 140, height: 36, rx: 6, fill: here ? C.middle : C.grey, "fill-opacity": here ? .4 : has ? .16 : .04, stroke: has ? C.middle : C.grey, "stroke-dasharray": here ? "" : "4 3" }), make("text", { x: x + 80, y: y + 22, "text-anchor": "middle" }, here ? `largest<${t}>` : has ? "made elsewhere" : `+ use ${t}`));
            press(g, () => { has ? use[f].delete(t) : use[f].add(t); draw(); }); svg.append(g);
          });
          svg.append(make("line", { x1: x + 80, y1: 172, x2: x + 80, y2: 196, stroke: C.grey, "stroke-width": 2 }));
        });
        svg.append(make("rect", { x: 12, y: 198, width: 512, height: 54, rx: 9, fill: C.back, "fill-opacity": .12, stroke: C.back })); T(268, 216, "the linker keeps one of each", "node");
        const kept = types.filter(t => need.has(t)); T(268, 240, kept.length ? kept.map(t => `largest<${t}>`).join("     ") : "nothing");
        T(640, 70, "compiled", "node"); T(640, 100, made, "huge"); T(640, 214, "kept", "node"); T(640, 244, kept.length, "huge");
        say.textContent = (once ? "shop.cpp makes the int version for everybody, and the others only promise that it exists. " : "") + (made > kept.length ? `${made - kept.length} of ${made} copies were compiled for nothing.` : made ? "No copy was compiled twice." : "Nobody uses the template, so nothing is compiled.");
      }
      draw();
    };

    // ---- templates: recursion with a memory
    views.fib = ({ el }) => {
      let n = 5; const box = h("div", "knobs"), svg = make("svg", {}), say = h("div", "say"), r = h("label", "", "N "), i = document.createElement("input"), o = h("b", "", n);
      Object.assign(i, { type: "range", min: 2, max: 7, step: 1, value: n }); i.addEventListener("input", () => { n = +i.value; o.textContent = n; draw(); }); r.append(i, o); box.append(r); el.append(box, svg, say);
      function draw() {
        svg.replaceChildren(); const seen = new Set(), nodes = [], lines = []; let col = 0;
        const walk = (k, deep, faded) => { const mine = !faded && !seen.has(k); if (!faded) seen.add(k); const again = !faded && !mine, dim = faded || again; let x; const q = { k, deep, state: faded ? 2 : again ? 1 : 0 }; if (k > 1) { const l = walk(k - 1, deep + 1, dim), m = walk(k - 2, deep + 1, dim); x = (l.x + m.x) / 2; q.x = x; lines.push([q, l, l.state], [q, m, m.state]); } else q.x = col++; nodes.push(q); return q; };
        walk(n, 0, false); const S = Math.min(52, 730 / col), H = 20 + n * 44; svg.setAttribute("viewBox", `0 0 760 ${H}`); const X = q => 380 + (q.x - (col - 1) / 2) * S, Y = q => 18 + q.deep * 44;
        for (const [p, q, s] of lines) svg.append(make("line", { x1: X(p), y1: Y(p), x2: X(q), y2: Y(q), stroke: C.grey, "stroke-opacity": s === 2 ? .25 : .9 }));
        for (const q of nodes) svg.append(make("circle", { cx: X(q), cy: Y(q), r: Math.min(14, S * .46), class: "box" }), make("circle", { cx: X(q), cy: Y(q), r: Math.min(14, S * .46), fill: q.state === 0 ? C.middle : C.front, "fill-opacity": [.6, .3, .06][q.state], stroke: q.state === 0 ? C.middle : C.front, "stroke-opacity": q.state === 2 ? .25 : 1 }), make("text", { x: X(q), y: Y(q) + 4, "text-anchor": "middle", opacity: q.state === 2 ? .35 : 1 }, q.k));
        say.textContent = `Orange: ${n + 1} versions are made. Blue: already in the table, so nothing below it is visited. Without the table, ${nodes.length} would be made.`;
      }
      draw();
    };

    // ---- inlining
    views.inline = ({ model, el }) => {
      const ex = model.get("fixed").examples, bar = h("div", "bar"), text = editor(model, 14), two = h("div", "two"), l = h("div"), r = h("div"), svg = make("svg", { viewBox: "0 0 760 104" }), say = h("div", "say"), box = h("div", "knobs"); let form = "after all passes";
      const all = Object.entries(ex).map(([n, t]) => { const b = button(n, () => { text.value = t; ask(model, { text: t }); }); bar.append(b); return [t, b]; });
      const k = h("label", "", "biggest body to inline "), inp = document.createElement("input"), o = h("b", "", model.get("ask").limit); Object.assign(inp, { type: "range", min: 0, max: 30, step: 1, value: model.get("ask").limit }); inp.addEventListener("input", () => { o.textContent = inp.value; ask(model, { limit: +inp.value }); }); k.append(inp, o, h("span", "", " steps")); box.append(k);
      const [tabs, set] = pick(["before", "calls replaced", "after all passes"], n => { form = n; draw(); }), out = h("div"); l.append(text); r.append(tabs, out); two.append(l, r); el.append(bar, box, two, svg, say);
      const draw = () => {
        const d = model.get("data"); set(form); all.forEach(([t, b]) => b.setAttribute("aria-pressed", t === model.get("ask").text)); out.replaceChildren(); svg.replaceChildren();
        if (!d.forms) { out.append(messages(d.problems, null)); say.textContent = "Repair the errors first."; return; }
        const pre = listing(d.forms[form], -1, C.middle); [...pre.children].forEach((c, i) => { const s = d.forms[form][i][0]; if (/ = (?!phi\()\w+\(/.test(s)) { c.classList.add("lit"); c.style.setProperty("--tone", C.bad); } }); out.append(pre);
        const top = [Math.max(d.never[0], d.now[0], 1), Math.max(d.never[1], d.now[1], 1)];
        [["cost of one call", 0], ["steps in this function", 1]].forEach(([name, i]) => { svg.append(make("text", { x: 10 + i * 380, y: 14, class: "node" }, name)); [["never inlined", d.never[i], C.grey], ["your limit", d.now[i], C.middle]].forEach(([n, v, c], j) => { const y = 24 + j * 34, w = v / top[i] * 210; svg.append(make("text", { x: 98 + i * 380, y: y + 17, "text-anchor": "end" }, n), make("rect", { x: 104 + i * 380, y, width: Math.max(2, w), height: 25, rx: 4, fill: c, "fill-opacity": .55 }), make("text", { x: 110 + i * 380 + Math.max(2, w), y: y + 17 }, v)); }); });
        say.textContent = `${d.call}. ${d.left ? `${d.left} call${d.left > 1 ? "s are" : " is"} left (red). ` : "No call is left. "}The helpers have ${d.sizes}.`;
      };
      model.on("change:data", draw); draw();
    };

    // ---- vectorising: do groups of rounds give the same answer?
    views.vector = ({ el }) => {
      let d = 1, L = 4, at = 0; const N = 12, FIRST = 4, box = h("div", "knobs"), svg = make("svg", { viewBox: "0 0 760 236" }), say = h("div", "say"), title = h("pre", "code");
      const knob = (label, list, get, setv) => { const r = h("label", "", label + " "), i = document.createElement("input"), o = h("b", "", get()); Object.assign(i, { type: "range", min: 0, max: list.length - 1, step: 1, value: list.indexOf(get()) }); i.addEventListener("input", () => { setv(list[+i.value]); o.textContent = get(); at = 0; draw(); }); r.append(i, o); return r; };
      box.append(knob("reads this many places back", [-2, -1, 0, 1, 2, 3, 4], () => d, v => { d = v; }), knob("lanes", [1, 2, 4, 8], () => L, v => { L = v; }));
      const nav = h("div", "bar"); nav.append(button("‹ back", () => { at = Math.max(0, at - 1); draw(); }), button("next group ›", () => { at = Math.min(Math.ceil((N - FIRST + 0) / L), at + 1); draw(); }), button("to the end", () => { at = Math.ceil((N - FIRST) / L); draw(); })); el.append(box, title, svg, nav, say);
      const start = () => Array.from({ length: N + 2 }, () => 1);
      const go = (lanes, groups) => { const a = start(); for (let g = 0, i = FIRST; i < N && g < groups; g++, i += lanes) { const old = [...a]; for (let k = i; k < Math.min(N, i + lanes); k++) a[k] = old[k - d] + 1; } return a; };
      function draw() {
        const end = Math.ceil((N - FIRST) / L), slow = go(1, Math.min(N - FIRST, at * L)), fast = go(L, at), total = go(1, 99), wide = go(L, 99), wrong = total.some((v, i) => v !== wide[i]), idx = d === 0 ? "i" : d > 0 ? `i - ${d}` : `i + ${-d}`;
        title.textContent = `for (int i = ${FIRST}; i < ${N}; i++)  a[i] = a[${idx}] + 1;`; svg.replaceChildren();
        const W = 46, X = i => 104 + i * W, lo = FIRST + (at - 1) * L, hi = Math.min(N, lo + L);
        [["one by one", slow, 40], [`${L} at a time`, fast, 158]].forEach(([name, a, y], row) => {
          svg.append(make("text", { x: 96, y: y + 24, "text-anchor": "end", class: "node" }, name));
          a.forEach((v, i) => { const bad = row && v !== slow[i], now = at && i >= lo && i < hi; svg.append(make("rect", { x: X(i), y, width: W - 5, height: 38, rx: 6, fill: bad ? C.bad : now ? C.middle : C.grey, "fill-opacity": bad ? .45 : now ? .4 : .1, stroke: bad ? C.bad : now ? C.middle : C.grey }), make("text", { x: X(i) + (W - 5) / 2, y: y + 25, "text-anchor": "middle", class: "big" }, v)); });
        });
        for (let i = 0; i < N + 2; i++) svg.append(make("text", { x: X(i) + (W - 5) / 2, y: 96, "text-anchor": "middle" }, `a[${i}]`));
        if (at) for (let i = lo; i < hi; i++) { const x1 = X(i - d) + (W - 5) / 2, x2 = X(i) + (W - 5) / 2, inside = d > 0 && i - d >= lo, c = inside ? C.bad : C.good; svg.append(make("path", { d: `M${x1} 156 Q${(x1 + x2) / 2} ${156 - 14 - Math.abs(d) * 9} ${x2} 156`, fill: "none", stroke: c, "stroke-width": 2 }), make("circle", { cx: x1, cy: 156, r: 3.5, fill: c })); }
        say.textContent = `${at ? `Group ${at} of ${end}. ` : "Press “next group”. "}${wrong ? `With ${L} lanes the final answer is wrong: a round reads a place that its own group has yet to write (red arcs).` : L === 1 ? "One lane is the ordinary loop." : d > 0 ? `Safe: every round reads at least ${L} places back, which earlier groups have finished.` : "Safe: every round reads a place that no earlier round has changed."}`;
      }
      at = 1; draw();
    };

    // ---- a debugger
    views.debug = ({ model, el }) => {
      let at = 19; const bar = h("div", "bar"), two = h("div", "two"), l = h("div"), r = h("div"), svg = make("svg", { viewBox: "0 0 760 176" }), say = h("div", "say"), src = h("div"), vars = h("div"), asm = h("div"); l.append(src, vars); r.append(asm); two.append(l, r);
      const [mode, set] = pick(["no improvements", "all passes"], n => { at = 14; ask(model, { fast: n === "all passes" }); });
      const go = v => { at = Math.max(0, Math.min(model.get("data").frames.length - 1, v)); draw(); };
      const line = s => { const f = model.get("data").frames; let k = at + s; while (k > 0 && k < f.length - 1 && f[k][1] === f[at][1]) k += s; go(k); };
      bar.append(button("‹ instruction", () => go(at - 1)), button("instruction ›", () => go(at + 1)), button("next line »", () => line(1))); el.append(mode, bar, two, svg, say);
      const draw = () => {
        const d = model.get("data"); at = Math.min(at, d.frames.length - 1); const [pc, ln, values] = d.frames[at]; set(d.fast ? "all passes" : "no improvements");
        src.replaceChildren(listing(d.source.map((t, i) => [t, i + 1, 0]), ln, C.front)); asm.replaceChildren(h("div", "small", "machine code — the next instruction is lit")); const pre = h("pre", "code tall"); d.asm.forEach(([t, dd], i) => { const x = h("div", i === pc ? "lit" : "", "  ".repeat(dd) + t); x.style.setProperty("--tone", C.back); pre.append(x); }); asm.append(pre);
        const hit = pre.children[pc]; if (hit) requestAnimationFrame(() => { pre.scrollTop = hit.offsetTop - pre.offsetTop - 120; });
        const t = h("table", "vars"), head = h("tr"); ["variable", "value", "where it is"].forEach(x => head.append(h("th", "", x))); t.append(head); values.forEach(([n, v, p]) => { const row = h("tr", v === null ? "lost" : ""); row.append(h("td", "", n), h("td", "", v === null ? "optimized out" : v), h("td", "", p)); t.append(row); }); vars.replaceChildren(t);
        svg.replaceChildren(make("text", { x: 4, y: 12 }, "source line")); const n = d.frames.length, X = i => 60 + i / Math.max(1, n - 1) * 690, Y = v => 22 + (v - 1) / 8 * 132; for (let v = 1; v <= 9; v++) svg.append(make("text", { x: 48, y: Y(v) + 4, "text-anchor": "end" }, v), make("line", { x1: 56, x2: 752, y1: Y(v), y2: Y(v), stroke: C.grey, "stroke-opacity": .2 }));
        let q = ""; d.frames.forEach((f, i) => { q += `${i ? "L" : "M"}${X(i)} ${i ? Y(d.frames[i - 1][1]) + " L" + X(i) + " " : ""}${Y(f[1])} `; }); svg.append(make("path", { d: q, fill: "none", stroke: C.front, "stroke-width": 2 }), make("circle", { cx: X(at), cy: Y(ln), r: 6, fill: C.front }), make("text", { x: 752, y: 172, "text-anchor": "end" }, "instructions executed →")); svg.onpointerdown = e => { const b = svg.getBoundingClientRect(); go(Math.round(((e.clientX - b.left) / b.width * 760 - 60) / 690 * (n - 1))); };
        const lost = values.filter(v => v[2] === "nowhere now").length; say.textContent = `Step ${at + 1} of ${n}: line ${ln}. ${d.fast ? `The marker jumps, because steps from several lines were merged or moved. ${lost ? "The debugger prefers “optimized out” to an old, wrong value." : ""}` : "Line follows line, although an unused value may already have lost its box."} Click the chart to go anywhere.`;
      };
      model.on("change:data", draw); draw();
    };

    // ---- partial specialisation: patterns for a pair of types, from wide to narrow
    const FORMS = { 0: ["A", "B"], 1: ["T", "T"], 2: ["T", "int"], 3: ["T*", "U"], 4: ["int", "int"] }, HOLE = /^[A-Z]\*?$/;
    // Does a pattern fit two types? Fills the holes; the same letter must get the same type.
    function fits(form, types) {
      const got = {};
      return form.every((f, i) => { if (!HOLE.test(f)) return f === types[i]; const star = f.endsWith("*"), k = f[0]; if (star && !types[i].endsWith("*")) return false; const t = star ? types[i].slice(0, -1) : types[i]; if (got[k] && got[k] !== t) return false; got[k] = t; return true; }) && got;
    }
    // Narrower: whatever fits p fits q too, but not the other way round.
    const narrower = (p, q) => { const own = f => FORMS[f].map(x => x.replace(/^([A-Z])(\*?)$/, (_, k, s) => `some${k}${s}`)); return !!fits(FORMS[q], own(p)) && !fits(FORMS[p], own(q)); };
    function special(types, on) {
      const able = on.filter(k => fits(FORMS[k], types)); if (!able.length) return { able, win: 0 };
      const top = able.filter(k => able.every(j => j === k || narrower(k, j))); return { able, win: top.length ? top[0] : "tie" };
    }
    views.partial = ({ el }) => {
      const kinds = ["int", "double", "int*"], HUE = { 0: C.grey, 1: C.front, 2: C.middle, 3: C.back, 4: C.good, tie: C.bad }, on = new Set([1, 2, 3]); let at = ["int*", "double"];
      const bar = h("div", "bar"), svg = make("svg", { viewBox: "0 0 760 212" }), list = h("div"), say = h("div", "say"); bar.append(h("span", "", "written by you:"));
      const all = [1, 2, 3, 4].map(k => { const b = button(`<${FORMS[k].join(", ")}>`, () => { on.has(k) ? on.delete(k) : on.add(k); draw(); }); bar.append(b); return [k, b]; }); el.append(bar, svg, say, list);
      const name = k => k === 0 ? "general" : k === "tie" ? "tie!" : `<${FORMS[k].join(", ")}>`;
      function draw() {
        all.forEach(([k, b]) => b.setAttribute("aria-pressed", on.has(k))); svg.replaceChildren(); const use = [1, 2, 3, 4].filter(k => on.has(k));
        kinds.forEach((b, j) => svg.append(make("text", { x: 218 + j * 180, y: 16, "text-anchor": "middle", class: "node" }, `B = ${b}`)));
        kinds.forEach((a, i) => { svg.append(make("text", { x: 118, y: 56 + i * 62, "text-anchor": "end", class: "node" }, `A = ${a}`)); kinds.forEach((b, j) => { const { win } = special([a, b], use), here = at[0] === a && at[1] === b, g = make("g", { "aria-label": `Box ${a} ${b}` }); g.append(make("rect", { x: 132 + j * 180, y: 26 + i * 62, width: 172, height: 54, rx: 8, fill: HUE[win], "fill-opacity": here ? .5 : .22, stroke: HUE[win], "stroke-width": here ? 3 : 1 }), make("text", { x: 218 + j * 180, y: 58 + i * 62, "text-anchor": "middle", class: "node" }, name(win))); press(g, () => { at = [a, b]; draw(); }); svg.append(g); }); });
        const { able, win } = special(at, use); list.replaceChildren();
        for (const k of use) { const f = fits(FORMS[k], at), d = h("div", "net " + (k === win ? "yes" : !f ? "no" : "")); d.append(h("code", "", `template<…> struct Box${name(k)}`), h("div", "", f ? `fits${Object.keys(f).length ? ", with " + Object.entries(f).map(([a, b]) => `${a} = ${b}`).join(" and ") : " exactly"}${k === win ? "; chosen" : ""}` : "doesn't fit")); list.append(d); }
        say.textContent = `Box<${at.join(", ")}>: ` + (win === "tie" ? `${able.map(name).join(" and ")} fit, and none of them is narrower than all the others. The compiler refuses to guess.` : win === 0 ? "no pattern fits, so the general template is used." : able.length > 1 ? `${able.length} patterns fit. ${name(win)} is the narrowest, so it wins.` : "one pattern fits, and it beats the general template.");
      }
      draw();
    };

    // ---- any number of types
    function sums(args, fold) {
      const rows = [], kind = a => a.includes("double") ? "double" : "int";
      if (fold) return args.length ? [{ types: args, body: `return ${args.map((_, i) => "x" + (i + 1)).join(" + ")};`, back: kind(args) }] : [];
      for (let i = 0; i < args.length; i++) { const t = args.slice(i); rows.push({ types: t, body: t.length > 1 ? `return x + sum(…${t.length - 1} more);` : "return x;", back: kind(t) }); }
      return rows;
    }
    views.pack = ({ el }) => {
      let args = ["int", "double", "int", "int"], fold = false; const [mode, set] = pick(["one by one", "all at once"], n => { fold = n === "all at once"; draw(); });
      const bar = h("div", "bar"), call = h("pre", "code"), svg = make("svg", {}), say = h("div", "say"); bar.append(button("+ int", () => { if (args.length < 9) args.push("int"); draw(); }), button("+ double", () => { if (args.length < 9) args.push("double"); draw(); }), button("remove one", () => { if (args.length > 1) args.pop(); draw(); })); el.append(mode, bar, call, svg, say);
      function draw() {
        set(fold ? "all at once" : "one by one"); const rows = sums(args, fold), text = args.map(a => a === "int" ? "1" : "2.5").join(", "), W = 62;
        call.textContent = (fold ? "template<class... T> auto sum(T... x) { return (x + ...); }" : "template<class T> auto sum(T x) { return x; }\ntemplate<class T, class... Rest> auto sum(T x, Rest... rest) { return x + sum(rest...); }") + `\n\nsum(${text})`;
        svg.replaceChildren(); svg.setAttribute("viewBox", `0 0 760 ${rows.length * 32 + 6}`);
        rows.forEach((r, i) => { r.types.forEach((t, j) => { const x = 4 + (j + args.length - r.types.length) * W, c = t === "int" ? C.front : C.middle; svg.append(make("rect", { x, y: 4 + i * 32, width: W - 5, height: 25, rx: 5, fill: c, "fill-opacity": .3, stroke: c }), make("text", { x: x + (W - 5) / 2, y: 21 + i * 32, "text-anchor": "middle" }, t)); }); svg.append(make("text", { x: 12 + args.length * W, y: 21 + i * 32 }, `→ ${r.back}`)); });
        const n = args.length, w = rows.reduce((s, r) => s + r.types.length, 0); say.textContent = `${rows.length} function${rows.length > 1 ? "s are" : " is"} generated${rows.length > 1 ? ", one per row," : ""} and ${w} types are written down. ${fold ? "One function has all parameters at once." : n > 1 ? "Each function takes off the first value and hands the rest to the next." : "The first template ends the chain."}`;
      }
      draw();
    };

    // ---- virtual functions
    views.virtual = ({ el }) => {
      const KIND = { Square: "return w * w;", Line: "return 0;", Circle: "return 3 * w * w;" }, KNOW = {
        "nothing": ["mov rax, [rdi]      ; which table?\njmp [rax]           ; which function?", "It could be any Shape, even one from a file that is compiled later. So the processor has to look."],
        "it was just made here": ["mov eax, 4\nret", "Square q; q.area() can only mean one function. The call is replaced, inlined, and worked out: 2 · 2 = 4."],
        "Line is final": ["xor eax, eax\nret", "Nobody may derive from Line, so a Line* always points at a real Line. Its body is inlined."] };
      let kind = "Square", step = 3, know = "nothing"; const [a, setA] = pick(Object.keys(KIND), n => { kind = n; step = 0; draw(); }), [b, setB] = pick(Object.keys(KNOW), n => { know = n; draw(); }); a.prepend(h("span", "", "the pointer s leads to a")); b.prepend(h("span", "", "the compiler knows:"));
      const svg = make("svg", { viewBox: "0 0 760 206" }), go = button("follow the call ›", () => { step = step >= 3 ? 0 : step + 1; draw(); }), say = h("div", "say"), two = h("div", "two"), code = h("pre", "code"), why = h("div"); two.append(code, why); el.append(a, svg, go, say, b, two);
      function draw() {
        setA(kind); setB(know); svg.replaceChildren(); const T = (x, y, t, c, m) => svg.append(make("text", { x, y, class: c || "", "text-anchor": m || "middle" }, t)), box = (x, y, w, hh, t, lit, sub) => { svg.append(make("rect", { x, y, width: w, height: hh, rx: 6, fill: lit ? C.middle : C.grey, "fill-opacity": lit ? .4 : .1, stroke: lit ? C.middle : C.grey })); T(x + w / 2, y + hh / 2 + 5, t, "node"); if (sub) T(x + w / 2, y - 7, sub); };
        const arrow = (x1, y1, x2, y2, lit) => { const c = lit ? C.middle : C.grey, ang = Math.atan2(y2 - y1, x2 - x1); svg.append(make("line", { x1, y1, x2: x2 - 6 * Math.cos(ang), y2: y2 - 6 * Math.sin(ang), stroke: c, "stroke-width": lit ? 3 : 1.5 }), make("polygon", { points: path([[x2, y2], [x2 - 10 * Math.cos(ang - .4), y2 - 10 * Math.sin(ang - .4)], [x2 - 10 * Math.cos(ang + .4), y2 - 10 * Math.sin(ang + .4)]]), fill: c })); };
        box(8, 40, 60, 34, "s", step === 0); arrow(70, 57, 118, 57, step === 1); box(120, 40, 120, 34, "table", step === 1, `the ${kind}`); box(120, 76, 120, 34, "w = 2", false);
        Object.keys(KIND).forEach((k, i) => { const y = 22 + i * 64, mine = k === kind; box(300, y, 130, 24, "area", mine && step === 2, `table of ${k}`); box(300, y + 25, 130, 18, "~" + k, false); arrow(432, y + 12, 498, y + 12, mine && step === 3); box(500, y - 6, 250, 36, KIND[k], mine && step === 3); if (mine) arrow(242, 57, 298, y + 12, step === 2); });
        say.textContent = ["The call is s->area(). The pointer only says where the object is.", "1. Every object starts with a hidden pointer to the table of its class.", "2. area always has the same place in the table. Here it is the first entry.", `3. The entry leads to the function of ${kind}. The compiler never had to know which one.`][step];
        code.textContent = KNOW[know][0]; why.textContent = KNOW[know][1];
      }
      draw();
    };
    views.guess = ({ el }) => {
      let p = .8, T = 8; const c = 1, d = 1, box = h("div", "knobs"), svg = make("svg", { viewBox: "0 0 620 236" }), say = h("div", "say"), knob = (label, lo, hi, st, get, setv, show) => { const r = h("label", "", label + " "), i = document.createElement("input"), o = h("b", "", show(get())); Object.assign(i, { type: "range", min: lo, max: hi, step: st, value: get() }); i.addEventListener("input", () => { setv(+i.value); o.textContent = show(get()); draw(); }); r.append(i, o); return r; };
      box.append(knob("the guess is right", 0, 1, .01, () => p, v => { p = v; }, v => Math.round(v * 100) + "%"), knob("cost through the table", 2, 12, 1, () => T, v => { T = v; }, v => v)); el.append(box, svg, say);
      function draw() {
        const X = q => 50 + q * 420, Y = v => 200 - v * 13, cost = c + p * d + (1 - p) * T, even = c / (T - d); svg.replaceChildren();
        for (let v = 0; v <= 14; v += 4) svg.append(make("line", { x1: 50, x2: 470, y1: Y(v), y2: Y(v), stroke: C.grey, "stroke-opacity": .25 }), make("text", { x: 42, y: Y(v) + 4, "text-anchor": "end" }, v));
        for (const q of [0, .5, 1]) svg.append(make("text", { x: X(q), y: 218, "text-anchor": "middle" }, q * 100 + "%"));
        svg.append(make("text", { x: 260, y: 233, "text-anchor": "middle" }, "how often the guess is right"), make("text", { x: 50, y: 12 }, "cost of a call"), make("line", { x1: X(0), x2: X(1), y1: Y(T), y2: Y(T), stroke: C.grey, "stroke-width": 3 }), make("line", { x1: X(0), y1: Y(c + T), x2: X(1), y2: Y(c + d), stroke: C.middle, "stroke-width": 3 }), make("text", { x: 478, y: Y(T) + 4 }, "always the table"), make("text", { x: 478, y: Y(c + d) + 4 }, "guess first"));
        if (even <= 1) svg.append(make("line", { x1: X(even), x2: X(even), y1: Y(0), y2: Y(T), stroke: C.good, "stroke-dasharray": "4 3", "stroke-width": 2 })); svg.append(make("circle", { cx: X(p), cy: Y(cost), r: 7, fill: C.middle }));
        say.textContent = `With a guess: ${cost.toFixed(1)}. Through the table: ${T}. ${cost < T - 1e-9 ? "Guessing wins" : cost > T + 1e-9 ? "Guessing loses" : "It makes no difference"}; ${even < 1 ? `it pays once it is right more than ${Math.round(even * 100)}% of the time` : "at this price it can never pay"}.`;
      }
      draw();
    };

    // ---- exceptions: two walks up the stack
    const FRAMES = [["shop", "lamp"], ["till", "drawer"], ["print", "paper"]];
    function toss(nets, thrown) {
      const log = [], out = []; const catches = net => net && (net === thrown || net === "Trouble" && thrown === "Jam"); let at = -1;
      if (thrown) {
        for (let i = 2; i >= 0 && at < 0; i--) { if (catches(nets[i])) at = i; log.push({ f: i, phase: "search", text: `${FRAMES[i][0]}: ${nets[i] ? `catches ${nets[i]}${at === i ? ", which fits" : ", which doesn't fit"}` : "catches nothing"}` }); }
        if (at < 0) { log.push({ f: -1, phase: "end", text: "Nobody catches it. The program is ended, here without any cleaning up." }); return { log, out: ["terminate"] }; }
        for (let i = 2; i >= at; i--) { log.push({ f: i, phase: "clean", text: `${FRAMES[i][0]}: throw away the ${FRAMES[i][1]}` }); out.push("~" + FRAMES[i][1]); }
        log.push({ f: at, phase: "catch", text: `${FRAMES[at][0]} runs its catch block` }); out.push(`${FRAMES[at][0]} catches ${nets[at]}`);
      }
      for (let i = thrown ? at : 2; i >= 0; i--) { if (!(thrown && i === at) && nets[i]) out.push("~" + FRAMES[i][1]); out.push(`${FRAMES[i][0]} ends`); if (!(thrown && i === at) && !nets[i]) out.push("~" + FRAMES[i][1]); }
      log.push({ f: 0, phase: "end", text: thrown ? `${at < 2 ? "The rest of the functions below was skipped. " : ""}From here on the program continues normally.` : "Nothing was thrown. The tables were never opened." }); return { log, out };
    }
    views.throws = ({ el }) => {
      const nets = ["Trouble", "int", ""]; let thrown = "Jam", at = 0, run; const [bar, set] = pick(["nothing", "a Jam", "an int"], n => { thrown = { "nothing": "", "a Jam": "Jam", "an int": "int" }[n]; at = 0; draw(); }); bar.prepend(h("span", "", "print throws"));
      const svg = make("svg", { viewBox: "0 0 760 226" }), nav = h("div", "bar"), say = h("div", "say"); nav.append(button("‹ back", () => { at = Math.max(0, at - 1); draw(); }), button("next ›", () => { at = Math.min(run.log.length - 1, at + 1); draw(); })); el.append(bar, svg, nav, say);
      function draw() {
        set({ "": "nothing", Jam: "a Jam", int: "an int" }[thrown]); run = toss(nets, thrown); const s = run.log[at], past = run.log.slice(0, at + 1); svg.replaceChildren();
        FRAMES.forEach(([f, o], i) => { const y = 10 + i * 70, lit = s.f === i, seen = past.filter(q => q.f === i), gone = seen.some(q => q.phase === "clean"), hue = s.phase === "search" ? C.front : s.phase === "catch" ? C.good : C.middle;
          svg.append(make("rect", { x: 10, y, width: 430, height: 58, rx: 9, fill: lit ? hue : C.grey, "fill-opacity": lit ? .25 : .07, stroke: lit ? hue : C.grey, "stroke-width": lit ? 3 : 1 }), make("text", { x: 24, y: y + 34, class: "node" }, f + "()"));
          const ob = make("g", { opacity: gone ? .35 : 1 }); ob.append(make("rect", { x: 96, y: y + 14, width: 92, height: 30, rx: 6, fill: C.middle, "fill-opacity": .3 }), make("text", { x: 142, y: y + 34, "text-anchor": "middle", "text-decoration": gone ? "line-through" : "none" }, o)); svg.append(ob);
          const g = make("g", { "aria-label": `${f} net` }); g.append(make("rect", { x: 212, y: y + 12, width: 214, height: 34, rx: 6, fill: C.good, "fill-opacity": nets[i] ? .25 : .03, stroke: C.good, "stroke-dasharray": nets[i] ? "" : "4 3" }), make("text", { x: 319, y: y + 34, "text-anchor": "middle" }, nets[i] ? `catch (${nets[i]})` : "no catch — click")); press(g, () => { nets[i] = { "": "Trouble", Trouble: "int", int: "" }[nets[i]]; at = 0; draw(); }); svg.append(g);
          if (i < 2) svg.append(make("text", { x: 48, y: y + 68, "text-anchor": "middle" }, "↓")); });
        const look = past.filter(q => q.phase === "search").length, clean = past.filter(q => q.phase === "clean").length; [["1. search", look, C.front, 480], ["2. clean up", clean, C.middle, 620]].forEach(([n, k, c, x]) => { svg.append(make("text", { x: x + 40, y: 222, "text-anchor": "middle", class: "node" }, n)); for (let q = 0; q < k; q++) svg.append(make("path", { d: `M${x + 40} ${200 - q * 70} V${152 - q * 70 + 14}`, stroke: c, "stroke-width": 5 }), make("polygon", { points: path([[x + 40, 152 - q * 70], [x + 29, 168 - q * 70], [x + 51, 168 - q * 70]]), fill: c })); });
        say.textContent = `${{ search: "First walk, only looking. ", clean: "Second walk, cleaning up. ", catch: "", end: "" }[s.phase]}${s.text}${s.phase === "end" ? "" : "."}`;
      }
      draw();
    };

    // ---- scheduling
    const OPS = [["load a0", 4, []], ["x0 = a0 · b", 3, [0]], ["load a1", 4, []], ["x1 = a1 · c", 3, [2]], ["s = x0 + x1", 3, [1, 3]], ["load a2", 4, []], ["x2 = a2 · b", 3, [5]], ["load a3", 4, []], ["x3 = a3 · c", 3, [7]], ["t = x2 + x3", 3, [6, 8]], ["s · t", 3, [4, 9]]];
    const REST = OPS.map(() => 0); for (let i = OPS.length - 1; i >= 0; i--) REST[i] = OPS[i][1] + Math.max(0, ...OPS.map((o, j) => o[2].includes(i) ? REST[j] : 0));
    // A simple processor: starts the instructions in this order, up to `width` per tick, and waits for missing inputs.
    function play(order, width) { const start = {}; let t = 0, used = 0; for (const i of order) { const ready = Math.max(t, ...OPS[i][2].map(p => start[p] + OPS[p][1])); if (ready > t) { t = ready; used = 0; } if (used === width) { t++; used = 0; } start[i] = t; used++; } return start; }
    function listed(width) { const start = {}, order = []; for (let t = 0; order.length < OPS.length; t++) OPS.map((_, i) => i).filter(i => !(i in start) && OPS[i][2].every(p => p in start && start[p] + OPS[p][1] <= t)).sort((a, b) => REST[b] - REST[a] || a - b).slice(0, width).forEach(i => { start[i] = t; order.push(i); }); return order; }
    const finish = s => Math.max(0, ...Object.keys(s).map(i => s[i] + OPS[i][1]));
    const crowd = s => { let m = 0; for (let t = 0; t <= finish(s); t++) m = Math.max(m, Object.keys(s).filter(i => { const users = OPS.map((o, j) => o[2].includes(+i) ? s[j] : -1).filter(x => x >= 0); return s[i] <= t && t < (users.length ? Math.max(...users) : s[i] + OPS[i][1]); }).length); return m; };
    views.sched = ({ el }) => {
      const ALL = OPS.map((_, i) => i); let width = 1, order = ALL, mode = "as written"; const [bar, set] = pick(["as written", "scheduler", "your own order"], n => { mode = n; order = n === "as written" ? ALL : n === "scheduler" ? listed(width) : []; draw(); });
      const k = h("label", "", " starts per tick "), inp = document.createElement("input"), o = h("b", "", 1), svg = make("svg", { viewBox: "0 0 760 292" }), say = h("div", "say"); Object.assign(inp, { type: "range", min: 1, max: 3, step: 1, value: 1 }); inp.addEventListener("input", () => { width = +inp.value; o.textContent = width; if (mode === "scheduler") order = listed(width); draw(); }); k.append(inp, o); bar.append(k); el.append(bar, svg, say);
      function draw() {
        set(mode); svg.replaceChildren(); const s = play(order, width), rows = [...order, ...ALL.filter(i => !order.includes(i))], end = Math.max(16, finish(play(ALL, width))), X = t => 150 + t * 590 / end;
        for (let t = 0; t <= end; t += 2) svg.append(make("line", { x1: X(t), x2: X(t), y1: 8, y2: 268, stroke: C.grey, "stroke-opacity": .2 }), make("text", { x: X(t), y: 284, "text-anchor": "middle" }, t));
        rows.forEach((i, r) => { const y = 10 + r * 23.4, done = i in s, can = !done && OPS[i][2].every(p => p in s), c = OPS[i][0].startsWith("load") ? C.front : C.middle, g = make("g", { "aria-label": `instruction ${OPS[i][0]}`, opacity: done || can ? 1 : .35 }); g.append(make("rect", { x: 4, y, width: 138, height: 20, rx: 5, fill: can ? C.good : c, "fill-opacity": can ? .35 : .14, stroke: can ? C.good : "none" }), make("text", { x: 12, y: y + 14.5 }, OPS[i][0])); if (done) g.append(make("rect", { x: X(s[i]), y, width: X(s[i] + OPS[i][1]) - X(s[i]) - 1, height: 20, rx: 4, fill: c, "fill-opacity": .6 })); if (can) press(g, () => { mode = "your own order"; order = [...order, i]; draw(); }); svg.append(g); });
        const all = order.length === OPS.length, T = finish(s), best = finish(play(listed(width), width)); say.textContent = !all ? `Click a green instruction to start it next. ${order.length} of ${OPS.length} are placed${order.length ? `, ${T} ticks so far` : ""}.` : `${T} ticks, and at most ${crowd(s)} values wait at once. ${T === best ? "No order is faster here." : `The best order needs ${best}.`} The longest chain alone takes ${Math.max(...REST)}.`;
      }
      draw();
    };

    // ---- layout with a profile
    const ROADS = (p, q) => [["A", "B", p], ["A", "C", 1 - p], ["B", "F", p], ["C", "D", (1 - p) * q], ["C", "E", (1 - p) * (1 - q)], ["D", "F", (1 - p) * q], ["E", "F", (1 - p) * (1 - q)]];
    const jumps = (order, roads) => roads.reduce((s, [a, b, w]) => s + (order.indexOf(b) === order.indexOf(a) + 1 ? 0 : w), 0);
    // Follow the most frequent road to a block that isn't placed yet; then start again with the most frequent block left.
    function chain(roads) { const left = new Set("BCDEF"), out = ["A"], heat = b => roads.filter(r => r[1] === b).reduce((s, r) => s + r[2], 0); while (left.size) { const next = roads.filter(r => r[0] === out[out.length - 1] && left.has(r[1])).sort((x, y) => y[2] - x[2])[0]; const b = next && next[2] > 0 ? next[1] : [...left].sort((x, y) => heat(y) - heat(x))[0]; out.push(b); left.delete(b); } return out; }
    const mix = a => a.length < 2 ? [a] : a.flatMap((x, i) => mix([...a.slice(0, i), ...a.slice(i + 1)]).map(r => [x, ...r])), ORDERS = mix([..."BCDEF"]).map(r => ["A", ...r]);
    views.layout = ({ el }) => {
      const TEXT = { A: "age < 0 ?", B: "report error", C: "member ?", D: "discount", E: "full price", F: "return" }; let p = .02, q = .9, order = [..."ABCDEF"], held = null; const box = h("div", "knobs"), svg = make("svg", { viewBox: "0 0 760 290" }), bar = h("div", "bar"), say = h("div", "say");
      for (const [label, get, setv] of [["errors", () => p, v => { p = v; }], ["members", () => q, v => { q = v; }]]) { const r = h("label", "", label + " "), i = document.createElement("input"), o = h("b", "", Math.round(get() * 100) + "%"); Object.assign(i, { type: "range", min: 0, max: 1, step: .01, value: get() }); i.addEventListener("input", () => { setv(+i.value); o.textContent = Math.round(get() * 100) + "%"; draw(); }); r.append(i, o); box.append(r); }
      bar.append(button("as written", () => { order = [..."ABCDEF"]; held = null; draw(); }), button("use the profile", () => { order = chain(ROADS(p, q)); held = null; draw(); })); el.append(box, bar, svg, say);
      function draw() {
        svg.replaceChildren(); const roads = ROADS(p, q), at = { A: [150, 30], B: [60, 105], C: [240, 105], D: [170, 180], E: [310, 180], F: [150, 255] };
        svg.append(make("text", { x: 420, y: 14, class: "node" }, "order in memory"), make("text", { x: 4, y: 14, class: "node" }, "roads"));
        for (const [a, b, w] of roads) { const [x1, y1] = at[a], [x2, y2] = at[b], ok = order.indexOf(b) === order.indexOf(a) + 1; svg.append(make("line", { x1, y1, x2, y2, stroke: ok ? C.good : C.bad, "stroke-opacity": w ? .75 : .15, "stroke-width": 1 + w * 13 })); }
        for (const b of "ABCDEF") { const [x, y] = at[b]; svg.append(make("rect", { x: x - 52, y: y - 15, width: 104, height: 30, rx: 7, class: "box" }), make("rect", { x: x - 52, y: y - 15, width: 104, height: 30, rx: 7, fill: C.middle, "fill-opacity": .2, stroke: C.middle }), make("text", { x, y: y + 5, "text-anchor": "middle" }, TEXT[b])); }
        const heat = b => b === "A" ? 1 : roads.filter(r => r[1] === b).reduce((s, r) => s + r[2], 0);
        order.forEach((b, i) => { const y = 24 + i * 43, g = make("g", { "aria-label": `block ${TEXT[b]}` }); g.append(make("rect", { x: 420, y, width: 190, height: 36, rx: 6, fill: C.middle, "fill-opacity": .08 + heat(b) * .5, stroke: held === i ? C.back : C.middle, "stroke-width": held === i ? 4 : 1 }), make("text", { x: 515, y: y + 23, "text-anchor": "middle", class: "node" }, TEXT[b]), make("text", { x: 620, y: y + 23 }, `${Math.round(heat(b) * 1000).toLocaleString("en-US")} of 1,000`)); if (i) press(g, () => { if (held === null) held = i; else { [order[held], order[i]] = [order[i], order[held]]; order = [...order]; held = null; } draw(); }); svg.append(g); });
        const J = Math.round(jumps(order, roads) * 1000); const best = Math.round(Math.min(...ORDERS.map(o => jumps(o, roads))) * 1000); say.textContent = `${J.toLocaleString("en-US")} jumps in 1,000 calls${J <= best ? ", and no order has fewer" : `; the best order has ${best.toLocaleString("en-US")}`}. ${held !== null ? "Now click the block to swap it with." : "Green roads simply run on; red ones jump. Click two blocks on the right to swap them."}`;
      }
      draw();
    };

    // ---- the full overload rules, for calls with two values
    const FUNS = { A: ["f(int, int)", ["int", "int"]], B: ["f(double, double)", ["double", "double"]], C: ["f(int, double)", ["int", "double"]], D: ["f(long, int)", ["long", "int"]], E: ["template<T> f(T, T)", null], F: ["template<T, U> f(T, U)", null], G: ["f(Money, Money)", ["Money", "Money"]], H: ["f(...)", null] };
    const RANK = ["exact", "promotion", "conversion", "own conversion", "anything", "impossible"];
    const rank = (from, to) => from === to ? 0 : from === "Money" ? 5 : to === "Money" ? 3 : from === "char" && to === "int" ? 1 : 2;
    const ranks = (k, args) => k === "H" ? [4, 4] : k === "F" ? [0, 0] : k === "E" ? (args[0] === args[1] ? [0, 0] : [5, 5]) : args.map((a, i) => rank(a, FUNS[k][1][i]));
    // Is candidate p better than q? Gives the reason, or nothing.
    function beats(p, q, args) {
      const x = ranks(p, args), y = ranks(q, args); if (x.some((r, i) => r > y[i])) return ""; const i = x.findIndex((r, j) => r < y[j]);
      if (i >= 0) return `it is closer for the ${["first", "second"][i]} value, and nowhere worse`; const T = k => k === "E" || k === "F";
      return !T(p) && T(q) ? "both fit equally well, and an ordinary function goes before a template" : p === "E" && q === "F" ? "both fit equally well, and <T, T> is the narrower template" : "";
    }
    function elect(args, on) { const able = on.filter(k => ranks(k, args).every(r => r < 5)), win = able.filter(k => able.every(q => q === k || beats(k, q, args))); return { able, win: !able.length ? "none" : win.length ? win[0] : "tie" }; }
    views.rules = ({ el }) => {
      const HUE = [C.good, C.front, C.middle, C.back, C.grey, C.bad], kinds = ["char", "int", "long", "double", "Money"], on = new Set(["A", "B", "C", "E"]), args = ["int", "char"];
      const bars = [0, 1].map(i => { const [b, set] = pick(kinds, n => { args[i] = n; draw(); }); b.prepend(h("span", "", ["first value:", "second value:"][i])); el.append(b); return set; }), svg = make("svg", { viewBox: "0 0 760 292" }), say = h("div", "say"); el.append(svg, say);
      function draw() {
        bars.forEach((s, i) => s(args[i])); svg.replaceChildren(); const { able, win } = elect(args, Object.keys(FUNS).filter(k => on.has(k))), T = (x, y, t, o = {}) => svg.append(make("text", { x, y, ...o }, t));
        T(44, 16, "candidate (click to switch)", { class: "node" }); T(345, 16, `first: ${args[0]}`, { class: "node", "text-anchor": "middle" }); T(485, 16, `second: ${args[1]}`, { class: "node", "text-anchor": "middle" });
        Object.keys(FUNS).forEach((k, r) => { const y = 26 + r * 33, live = on.has(k), rs = ranks(k, args), g = make("g", { "aria-label": `candidate ${FUNS[k][0]}`, opacity: live ? 1 : .35 }); g.append(make("rect", { x: 4, y, width: 268, height: 28, rx: 6, fill: k === win ? C.good : C.grey, "fill-opacity": k === win ? .35 : .1, stroke: k === win ? C.good : C.grey, "stroke-width": k === win ? 3 : 1, "stroke-dasharray": live ? "" : "4 3" }), make("text", { x: 14, y: y + 19 }, `${live ? "●" : "○"}  ${FUNS[k][0]}`)); press(g, () => { live ? on.delete(k) : on.add(k); draw(); }); svg.append(g);
          if (!live) return; rs.forEach((q, i) => { svg.append(make("rect", { x: 280 + i * 140, y, width: 132, height: 28, rx: 6, fill: HUE[q], "fill-opacity": .28 })); T(346 + i * 140, y + 19, RANK[q], { "text-anchor": "middle" }); }); T(568, y + 19, k === win ? "✓ chosen" : !able.includes(k) ? "out" : win === "tie" ? (able.some(q => q !== k && beats(q, k, args)) ? "loses" : "tied") : "loses", { class: k === win ? "node" : "" }); });
        if (win === "none") say.textContent = "No candidate can take these values. The compiler lists them all, each with its reason."; else if (win === "tie") say.textContent = "Ambiguous: no candidate is better than every other one. The compiler refuses to guess."; else { const rest = able.filter(k => k !== win); say.textContent = rest.length ? rest.map(q => `Against ${FUNS[q][0]}: ${beats(win, q, args)}.`).join(" ") : "Only one candidate can take these values."; }
      }
      draw();
    };

    // ---- several parents: where the parts of an object lie
    const SHAPE = {
      "Toy: Item, Sound": { size: 40, rows: [["table", "Item"], ["id", "Item"], ["table", "Sound"], ["volume", "Sound"], ["age", "Toy"]], at: { Toy: [0, 5], Item: [0, 2], Sound: [2, 2] }, note: "Two parents, one after the other. Each needs its own table pointer, because code that knows only Sound looks for the table at the start of a Sound." },
      "AudioBook: Book, Disc": { size: 56, rows: [["table", "Item"], ["id", "Item"], ["pages", "Book"], ["table", "Item"], ["id", "Item"], ["tracks", "Disc"], ["hours", "AudioBook"]], at: { AudioBook: [0, 7], Book: [0, 3], Disc: [3, 3], Item: null }, note: "Book and Disc are both Items, so there are two ids. They may even differ." },
      "… with virtual Item": { size: 56, rows: [["table", "Book"], ["pages", "Book"], ["table", "Disc"], ["tracks", "Disc"], ["hours", "AudioBook"], ["table", "Item"], ["id", "Item"]], at: { AudioBook: [0, 7], Book: [0, 2, 5, 2], Disc: [2, 2, 5, 2], Item: [5, 2] }, look: true, note: "Now there is one shared Item, at the end. Book and Disc no longer contain it; they have to find it." },
      "a virtual Book alone": { size: 32, rows: [["table", "Book"], ["pages", "Book"], ["table", "Item"], ["id", "Item"]], at: { Book: [0, 4], Item: [2, 2] }, look: true, note: "Compare with the shape before: seen from Book, the Item was 40 bytes away, and here it is 16." } };
    views.parents = ({ el }) => {
      const HUE = { Item: C.front, Book: C.middle, Disc: C.good, Sound: C.good, Toy: C.back, AudioBook: C.back }; let kind = Object.keys(SHAPE)[0], as = "Sound"; const [bar, set] = pick(Object.keys(SHAPE), n => { kind = n; if (!(as in SHAPE[n].at)) as = "Item"; draw(); }), ptr = h("div", "bar"), svg = make("svg", {}), say = h("div", "say"), note = h("div", "say"); el.append(bar, ptr, svg, say, note);
      function draw() {
        set(kind); const s = SHAPE[kind], p = s.at[as], own = Object.keys(s.at)[0]; ptr.replaceChildren(h("span", "", "look at it as")); for (const k of Object.keys(s.at)) { const b = button(k + "*", () => { as = k; draw(); }); b.setAttribute("aria-pressed", k === as); ptr.append(b); }
        svg.replaceChildren(); svg.setAttribute("viewBox", `0 0 760 ${s.rows.length * 31 + 10}`); const lit = i => p && (i >= p[0] && i < p[0] + p[1] || p.length > 2 && i >= p[2] && i < p[2] + p[3]);
        s.rows.forEach(([f, c], i) => { const y = 5 + i * 31; svg.append(make("text", { x: 214, y: y + 19, "text-anchor": "end" }, i * 8), make("rect", { x: 224, y, width: 220, height: 28, rx: 4, fill: HUE[c], "fill-opacity": lit(i) ? .5 : .13, stroke: HUE[c], "stroke-width": lit(i) ? 2.5 : 1 }), make("text", { x: 334, y: y + 19, "text-anchor": "middle", class: "node" }, f), make("text", { x: 456, y: y + 19 }, f === "table" ? "pointer to a table" : `from ${c}`)); });
        const point = (r, t) => { const y = 19 + r * 31; svg.append(make("text", { x: 6, y: y + 5, class: "node" }, t), make("line", { x1: 98, x2: 172, y1: y, y2: y, stroke: C.back, "stroke-width": 3 }), make("polygon", { points: path([[182, y], [170, y - 7], [170, y + 7]]), fill: C.back })); };
        if (p) point(p[0], as + "*"); else { point(0, "Item* ?"); point(3, "Item* ?"); }
        say.textContent = !p ? `Error: an ${own} has two Items, so “the” Item is ambiguous. You must say which: first go to Book or to Disc.` : p[0] === 0 ? `${own}* and ${as}* are the same address. Nothing to do.` : s.look && as === "Item" ? `From ${own}* to Item* it is ${p[0] * 8} bytes here. The distance depends on the whole object, so the program reads it from the table.` : `From ${own}* to ${as}* the compiler adds ${p[0] * 8} to the address.`; note.textContent = `${s.size} bytes. ${s.note}`;
      }
      draw();
    };

    // ---- scheduling whole loops: a new round starts every `gap` ticks
    const LOOPS = {
      "y[i] += a · x[i]": [["load x", 4, 0, []], ["load y", 4, 0, []], ["a · x", 3, 1, [[0, 0]]], ["+", 3, 1, [[1, 0], [2, 0]]], ["store y", 1, 0, [[3, 0]]]],
      "sum += x[i] · y[i]": [["load x", 4, 0, []], ["load y", 4, 0, []], ["x · y", 3, 1, [[0, 0], [1, 0]]], ["sum +", 3, 1, [[2, 0], [3, 1]]]],
      "p = p · a + x[i]": [["load x", 4, 0, []], ["p · a", 3, 1, [[2, 1]]], ["+ x", 3, 1, [[0, 0], [1, 0]]]] };
    const CYCLE = { "y[i] += a · x[i]": 0, "sum += x[i] · y[i]": 3, "p = p · a + x[i]": 6 };
    const needs = (ops, units) => Math.max(...[0, 1].map(u => Math.ceil(ops.filter(o => o[2] === u).length / units[u])));
    // Which starts clash if a new round begins every `gap` ticks?
    function clashes(ops, t, gap, units) { const bad = new Set(), full = {}; ops.forEach((o, i) => { const k = o[2] + ":" + t[i] % gap; full[k] = (full[k] || 0) + 1; if (full[k] > units[o[2]]) bad.add(i); for (const [p, d] of o[3]) if (t[p] + ops[p][1] - d * gap > t[i]) bad.add(i); }); return bad; }
    // Try start times within one gap after the inputs are ready, and give up a branch as soon as it clashes or gets too long.
    function overlap(ops, gap, units) {
      const tail = ops.map(o => o[1]); for (let i = ops.length - 1; i >= 0; i--) for (const [p, d] of ops[i][3]) if (!d) tail[p] = Math.max(tail[p], ops[p][1] + tail[i]);
      let best = null; const full = {}, t = []; const go = i => {
        if (i === ops.length) { if (!clashes(ops, t, gap, units).size) best = { t: [...t], end: Math.max(...ops.map((o, j) => t[j] + o[1])) }; return; }
        const e = Math.max(0, ...ops[i][3].filter(d => !d[1]).map(([p]) => t[p] + ops[p][1]));
        for (let s = e; s < e + gap && !(best && s + tail[i] >= best.end); s++) { const k = ops[i][2] + ":" + s % gap; if ((full[k] || 0) >= units[ops[i][2]]) continue; full[k] = (full[k] || 0) + 1; t[i] = s; go(i + 1); full[k]--; }
      }; go(0); return best;
    }
    views.loops = ({ el }) => {
      let name = Object.keys(LOOPS)[0], gap = 8; const units = [1, 1], [bar, set] = pick(Object.keys(LOOPS), n => { name = n; draw(); }), box = h("div", "knobs"), svg = make("svg", {}), say = h("div", "say"); el.append(bar, box, svg, say);
      for (const [label, lo, hi, get, put] of [["a new round every … ticks:", 1, 14, () => gap, v => { gap = v; }], ["loads and stores per tick", 1, 3, () => units[0], v => { units[0] = v; }], ["calculations per tick", 1, 2, () => units[1], v => { units[1] = v; }]]) { const r = h("label", "", label + " "), i = document.createElement("input"), o = h("b", "", get()); Object.assign(i, { type: "range", min: lo, max: hi, step: 1, value: get() }); i.addEventListener("input", () => { put(+i.value); o.textContent = get(); draw(); }); r.append(i, o); box.append(r); }
      function draw() {
        set(name); const ops = LOOPS[name], n = ops.length, fit = overlap(ops, gap, units), alone = overlap(ops, 40, units), t = fit ? fit.t : alone.t, bad = fit ? new Set() : clashes(ops, t, gap, units), R = 4, H = 14, end = 56, X = k => 74 + k * 678 / end, lim = [needs(ops, units), CYCLE[name]];
        svg.replaceChildren(); svg.setAttribute("viewBox", `0 0 760 ${R * (n * H + 12) + 24}`);
        for (let k = 0; k <= end; k += 4) svg.append(make("line", { x1: X(k), x2: X(k), y1: 4, y2: R * (n * H + 12), stroke: C.grey, "stroke-opacity": .2 }), make("text", { x: X(k), y: R * (n * H + 12) + 16, "text-anchor": "middle" }, k));
        for (let r = 0; r < R; r++) { const y0 = 6 + r * (n * H + 12); svg.append(make("text", { x: 4, y: y0 + n * H / 2 + 4, class: "node" }, `round ${r + 1}`)); ops.forEach((o, i) => { const s = t[i] + r * gap, y = y0 + i * H, c = bad.has(i) && r ? C.bad : o[2] ? C.middle : C.front, w = X(s + o[1]) - X(s); svg.append(make("rect", { x: X(s), y, width: w - 1, height: H - 1.5, rx: 2, fill: c, "fill-opacity": .3 }), make("rect", { x: X(s), y, width: X(1) - X(0) - 1, height: H - 1.5, rx: 2, fill: c })); if (!r) svg.append(make("text", { x: X(s) + w + 4, y: y + 11, class: "small" }, o[0])); }); }
        const why = `The units need at least ${lim[0]} tick${lim[0] > 1 ? "s" : ""} per round${lim[1] ? `, and the chain from round to round at least ${lim[1]}` : "; the rounds don't need each other"}.`, low = Math.max(...lim), total = g => (999 * g.gap + g.end).toLocaleString("en-US");
        say.textContent = fit ? `It works: 1,000 rounds take ${total({ gap, end: fit.end })} ticks, instead of ${(1000 * alone.end).toLocaleString("en-US")} one after another. ${gap === low ? "No faster rhythm is possible. " : ""}${why}` : `This rhythm is too fast: the red instructions come too early, or find no free unit. ${why}`;
      }
      draw();
    };

    // ---- ways out of a class: conversion operators
    const WAYS = { i: ["operator int()", "int"], d: ["operator double()", "double"], b: ["operator bool()", "bool"], I: ["explicit operator int()", "int"], B: ["explicit operator bool()", "bool"], C: ["Note(const Coin&), in Note", "Note"], N: ["operator Note()", "Note"] };
    const WANT = { int: ["int x = c;", "int"], double: ["double x = c;", "double"], long: ["long x = c;", "long"], bool: ["bool x = c;", "bool"], if: ["if (c) …", "bool", true], cast: ["static_cast<int>(c)", "int", true], Note: ["Note x = c;", "Note"] };
    // After the own conversion, one more ordinary step is allowed. How good is it? (3: impossible)
    const after = (from, to) => from === to ? 0 : from === "Note" || to === "Note" ? 3 : from === "bool" && to === "int" ? 1 : 2;
    function convert(want, on) {
      const [, to, direct] = WANT[want], look = {}; for (const k of on) { const from = WAYS[k][1], hidden = WAYS[k][0].startsWith("explicit"); look[k] = { step: hidden && (!direct || from !== to) ? 4 : after(from, to), from, to }; }
      const able = on.filter(k => look[k].step < 3), low = Math.min(...able.map(k => look[k].step)), top = able.filter(k => look[k].step === low); return { look, win: !able.length ? "none" : top.length === 1 ? top[0] : "tie" };
    }
    views.convert = ({ el }) => {
      const on = new Set(["i", "d", "B"]), SWAP = { i: "I", I: "i", b: "B", B: "b" }; let want = "long"; const bar = h("div", "bar"), list = h("div"), say = h("div", "say"); bar.append(h("span", "", "the code says"));
      const all = Object.keys(WANT).map(k => { const b = button(WANT[k][0], () => { want = k; draw(); }); bar.append(b); return [k, b]; }); el.append(bar, list, say);
      function draw() {
        all.forEach(([k, b]) => b.setAttribute("aria-pressed", k === want)); const { look, win } = convert(want, Object.keys(WAYS).filter(k => on.has(k))), WORD = ["exactly right", "then a promotion", "then a conversion"]; list.replaceChildren();
        for (const k of Object.keys(WAYS)) { const live = on.has(k), q = look[k], row = h("div", "net " + (!live ? "off" : k === win ? "yes" : q.step > 2 ? "no" : "")), sw = button(live ? "on" : "off", () => { if (live) on.delete(k); else { on.add(k); on.delete(SWAP[k]); } draw(); }); sw.setAttribute("aria-pressed", live); sw.setAttribute("aria-label", `way ${WAYS[k][0]}`);
          row.append(sw, document.createTextNode(" "), h("code", "", WAYS[k][0]), h("span", "", "  " + (!live ? "" : q.step === 4 ? "explicit: only used where the code asks for exactly this" : q.step === 3 ? `leads to ${q.from}, and there is no way on to ${q.to}` : `Coin → ${q.from}${q.step ? ` → ${q.to}` : ""}: ${WORD[q.step]}${k === win ? "  ✓" : ""}`))); list.append(row); }
        const both = want === "Note" && win === "tie"; say.textContent = both ? "Two equally good ways: ambiguous. Clang reports an error. GCC takes the constructor, unless you ask for strict rules with -pedantic." : win === "tie" ? "Two equally good ways: ambiguous. The compiler refuses to guess." : win === "none" ? "No way leads there: an error." : `The compiler inserts a call to ${WAYS[win][0].replace("explicit ", "")}. You don't see it in the code.`;
      }
      draw();
    };

    // ---- comparisons the compiler writes for you
    const OWN = { e: ["==", "Version"], n: ["!=", "Version"], l: ["<", "Version"], s: ["<=>", "Version"], E: ["==", "int"], S: ["<=>", "int"] };
    const ASK = ["a == b", "a != b", "a < b", "a >= b", "a == 7", "7 == a", "7 != a", "a < 7", "7 < a", "a > 7"];
    function compare(text, on) {
      const [x, op, y] = text.split(" "), eq = op === "==" || op === "!=", type = v => v === "7" ? "int" : "Version", out = [];
      const add = (l, sign, r, how, shown) => { const k = type(l) === "Version" && on.find(q => OWN[q][0] === sign && OWN[q][1] === type(r)); out.push({ how, shown, k: k || null, me: l }); };
      add(x, op, y, "as written", `${x} ${op} ${y}`); if (eq) { if (op === "!=") add(x, "==", y, "rewritten", `!(${x} == ${y})`); add(y, "==", x, op === "!=" ? "rewritten and swapped" : "swapped", op === "!=" ? `!(${y} == ${x})` : `${y} == ${x}`); } else { add(x, "<=>", y, "rewritten", `(${x} <=> ${y}) ${op} 0`); add(y, "<=>", x, "rewritten and swapped", `0 ${op} (${y} <=> ${x})`); }
      return { out, win: out.findIndex(c => c.k) };
    }
    views.compare = ({ el }) => {
      const on = new Set(["e", "s", "E"]); let ask = "7 != a"; const bar = h("div", "bar"), has = h("div", "bar"), list = h("div"), say = h("div", "say"), grid = h("div", "say"); bar.append(h("span", "", "the code says")); has.append(h("span", "", "Version declares"));
      const all = ASK.map(q => { const b = button(q, () => { ask = q; draw(); }); bar.append(b); return [q, b]; }), own = Object.keys(OWN).map(k => { const b = button(`operator${OWN[k][0]}(${OWN[k][1]})`, () => { on.has(k) ? on.delete(k) : on.add(k); draw(); }); has.append(b); return [k, b]; }); el.append(has, bar, list, say, grid);
      function draw() {
        all.forEach(([q, b]) => b.setAttribute("aria-pressed", q === ask)); own.forEach(([k, b]) => b.setAttribute("aria-pressed", on.has(k))); const use = Object.keys(OWN).filter(k => on.has(k)), { out, win } = compare(ask, use); list.replaceChildren();
        out.forEach((c, i) => { const row = h("div", "net " + (i === win ? "yes" : c.k ? "" : "no")); row.append(h("code", "", c.shown), h("span", "", `  ${c.how}: ${c.k ? (i === win ? "✓ chosen" : "possible, but comes later") : "no such operator"}`)); list.append(row); });
        say.textContent = win < 0 ? "Nothing fits: an error." : win === 0 ? "The comparison exists as written, so it wins." : `The compiler turns ${ask} into ${out[win].shown}, and calls operator${OWN[out[win].k][0]}(${OWN[out[win].k][1]}).`; grid.textContent = `With these ${use.length} operators, ${ASK.filter(q => compare(q, use).win >= 0).length} of the ${ASK.length} comparisons work.`;
      }
      draw();
    };

    // ---- a profile without counters: look now and then
    const COST = { A: 2, B: 20, C: 2, D: 3, E: 5, F: 2 };
    const dice = seed => () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const visits = (p, q) => ({ A: 1, B: p, C: 1 - p, D: (1 - p) * q, E: (1 - p) * (1 - q), F: 1 });
    function sampled(p, q, n, seed) { const v = visits(p, q), all = Object.keys(v), total = all.reduce((s, b) => s + v[b] * COST[b], 0), hit = Object.fromEntries(all.map(b => [b, 0])), rnd = dice(seed); for (let i = 0; i < n; i++) { let r = rnd() * total, b = "A"; for (b of all) { r -= v[b] * COST[b]; if (r < 0) break; } hit[b]++; } return hit; }
    // From samples back to branch shares. A slow block is seen more often, so divide by its time.
    function guessShares(hit, fair) { const w = b => hit[b] / (fair ? COST[b] : 1), part = (a, b) => a + b ? a / (a + b) : .5; return [part(w("B"), w("C")), part(w("D"), w("E"))]; }
    views.samples = ({ el }) => {
      const NAME = { A: "age < 0 ?", B: "report error", C: "member ?", D: "discount", E: "full price", F: "return" }, p = .02, q = .6; let e = 5, seed = 1, fair = true; const [bar, set] = pick(["divided by the block's time", "raw"], n => { fair = n !== "raw"; draw(); }), box = h("div", "knobs"), r = h("label", "", "samples "), inp = document.createElement("input"), o = h("b"), svg = make("svg", { viewBox: "0 0 760 226" }), say = h("div", "say"); bar.prepend(h("span", "", "samples are"));
      Object.assign(inp, { type: "range", min: 3, max: 16, step: 1, value: e }); inp.addEventListener("input", () => { e = +inp.value; draw(); }); r.append(inp, o); box.append(r, button("run it again", () => { seed++; draw(); })); el.append(box, bar, svg, say);
      function draw() {
        set(fair ? "divided by the block's time" : "raw"); const n = 2 ** e, hit = sampled(p, q, n, seed), [gp, gq] = guessShares(hit, fair), roads = ROADS(p, q), order = chain(ROADS(gp, gq)), J = Math.round(1000 * jumps(order, roads)), best = Math.round(1000 * Math.min(...ORDERS.map(x => jumps(x, roads)))); o.textContent = n.toLocaleString("en-US"); svg.replaceChildren();
        const T = (x, y, t, c = "", m = "start") => svg.append(make("text", { x, y, class: c, "text-anchor": m }, t)); T(110, 14, "where the samples fell", "node"); T(470, 14, "share of errors and members", "node");
        Object.keys(COST).forEach((b, i) => { const y = 24 + i * 32, w = 230 * hit[b] / n; T(100, y + 17, NAME[b], "", "end"); svg.append(make("rect", { x: 110, y: y + 2, width: w, height: 22, rx: 4, fill: C.middle, "fill-opacity": .6 })); T(116 + w, y + 17, `${hit[b].toLocaleString("en-US")} (takes ${COST[b]} ticks)`); });
        [["errors", p, gp], ["members", q, gq]].forEach(([t, real, got], i) => { const y = 52 + i * 78, X = v => 470 + v * 270; T(470, y - 8, `${t}: really ${Math.round(real * 100)}%, estimated ${(got * 100).toFixed(1)}%`); svg.append(make("rect", { x: 470, y, width: 270, height: 18, rx: 4, fill: C.grey, "fill-opacity": .15 }), make("rect", { x: 470, y, width: got * 270, height: 18, rx: 4, fill: C.middle, "fill-opacity": .6 }), make("line", { x1: X(real), x2: X(real), y1: y - 4, y2: y + 24, stroke: C.good, "stroke-width": 3 })); });
        say.textContent = `The order built from this profile makes ${J.toLocaleString("en-US")} jumps in 1,000 calls${J === best ? ", and no order has fewer." : `; the best has ${best.toLocaleString("en-US")}.`}${fair ? "" : " Raw samples exaggerate slow blocks: they are seen more often just because they take longer."}`;
      }
      draw();
    };

    export default { render({ model, el }) { const box = h("div", "bd"); el.append(box); views[model.get("mode")]({ model, el: box }); } };
    """

    BASE_CSS = """
    .bd { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); }
    .bd svg { width: 100%; max-width: 740px; display: block; touch-action: pan-y; }
    .bd svg text { font-size: 12px; fill: light-dark(#59606b, #a9b0ba); }
    .bd svg text.big { font-size: 15px; font-weight: 700; fill: light-dark(#1f2328, #e6e6e6); }
    .bd .axis { stroke: #8a8f98; }
    .bd .grid { stroke: #8a8f98; stroke-opacity: .2; }
    .bd .handle { cursor: grab; touch-action: none; stroke: light-dark(#fff, #181c1a); stroke-width: 2; }
    .bd .handle:focus { outline: 2px solid #8b5cf6; outline-offset: 2px; }
    .bd .knobs { display: flex; flex-wrap: wrap; gap: 6px 22px; margin: 4px 0 8px; }
    .bd .knobs label { display: flex; align-items: center; gap: 7px; }
    .bd .knobs input { width: 120px; accent-color: #257de0; }
    .bd .knobs b { min-width: 44px; font-variant-numeric: tabular-nums; }
    .bd button { font: inherit; color: inherit; background: none; cursor: pointer;
      border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .bd button[aria-pressed=true] { background: #8b5cf633; border-color: #8b5cf6; }
    .bd button:disabled { opacity: .35; cursor: default; }
    .bd .bar { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 8px; align-items: center; }
    .bd .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; max-width: 740px; }
    .bd .box { fill: light-dark(#fff, #181c1a); }
    .bd .two { display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 14px; align-items: start; }
    .bd .code { font: 12.5px/1.45 ui-monospace, monospace; margin: 0; white-space: pre; overflow: auto; max-height: 390px; tab-size: 4;
      background: light-dark(#f5f6f8, #1d2125); color: inherit; border-radius: 6px; padding: 8px; }
    .bd .code.wrap { white-space: pre-wrap; }
    .bd textarea.code { width: 100%; box-sizing: border-box; border: 1px solid #8a8f9888; resize: vertical; }
    .bd .code div { padding: 0 4px; border-radius: 3px; min-height: 1.45em; width: max-content; min-width: 97%; }
    .bd .lit { background: color-mix(in srgb, var(--tone) 28%, transparent); }
    .bd .gone { text-decoration: line-through; opacity: .65; }
    .bd .chips { display: flex; flex-wrap: wrap; gap: 5px; }
    .bd .chips span { font: 12.5px ui-monospace, monospace; border: 1px solid #8a8f9866; border-radius: 5px; padding: 2px 7px; cursor: pointer; }
    .bd .chips .word { border-color: #257de0; } .bd .chips .number { border-color: #257de0; border-style: dashed; }
    .bd .msg { border-left: 3px solid #e5383b; padding: 2px 0 6px 8px; margin-bottom: 8px; } .bd .msg.warning { border-color: #d9700a; }
    .bd .msg pre { font: 12px/1.4 ui-monospace, monospace; white-space: pre-wrap; margin: 0 0 4px; overflow: auto; background: none; color: inherit; padding: 0; }
    .bd .net { border-left: 4px solid #8a8f98; padding: 4px 10px; margin: 6px 0; } .bd .net.yes { border-color: #0f9d76; } .bd .net.no { border-color: #e5383b; }
    .bd .small { font-size: 12.5px; opacity: .8; margin: 3px 0; } .bd .why { margin-top: 3px; } .bd .card { min-height: 8em; }
    .bd svg text.node { font-size: 12.5px; font-weight: 600; fill: light-dark(#1f2328, #e6e6e6); }
    .bd input[type=text] { font: 14px ui-monospace, monospace; width: 120px; padding: 3px 6px; background: none; color: inherit; border: 1px solid #8a8f98; border-radius: 5px; }
    .bd input[type=range] { accent-color: #257de0; width: 120px; } .bd details { margin: 5px 0; } .bd summary { cursor: pointer; }
    .bd .net.off { opacity: .5; } .bd .code.tall { max-height: 420px; position: relative; }
    .bd svg text.huge { font-size: 26px; font-weight: 700; }
    .bd table.vars { font: 13px ui-monospace, monospace; border-collapse: collapse; margin-top: 8px; width: 100%; } .bd table.vars td, .bd table.vars th { text-align: left; padding: 2px 8px; border-bottom: 1px solid #8a8f9844; }
    .bd table.vars .lost { opacity: .55; font-style: italic; }
    .bd svg text.node.tight { font-size: 10.4px; }
    .bd [role=button]:focus-visible { outline: 2px solid #8b5cf6; }
    """
    CSS = BASE_CSS


@app.function(hide_code=True)
def tree_lines(node, text, depth=0):
    """The tree as indented lines: [text, source line, depth]."""

    def at(n):
        return text.count("\n", 0, n[1]) + 1

    kind = node[0]
    if kind in ("block", "program"):
        return [x for child in node[2] for x in tree_lines(child, text, depth)]
    label = {
        "function": lambda: f"function {node[2]}({', '.join(node[3])})",
        "declare": lambda: f"new variable {node[2]}",
        "assign": lambda: f"store into {node[2]}",
        "binary": lambda: node[2],
        "call": lambda: f"call {node[2]}",
        "number": lambda: str(node[2]),
        "name": lambda: node[2],
    }.get(kind, lambda: kind)()
    kids = {
        "function": lambda: [node[4]],
        "declare": lambda: [node[3]],
        "assign": lambda: [node[3]],
        "binary": lambda: [node[3], node[4]],
        "call": lambda: node[3],
        "if": lambda: [node[2], node[3], node[4]],
        "while": lambda: [node[2], node[3]],
        "for": lambda: [node[2], node[3], node[4], node[5]],
        "return": lambda: [node[2]],
        "set": lambda: [node[2], node[3]],
    }.get(kind, list)()
    return [[label, at(node), depth]] + [
        x for k in kids if k for x in tree_lines(k, text, depth + 1)
    ]


@app.function(hide_code=True)
def fn_lines(*functions):
    out = []
    for fn in functions:
        if len(functions) > 1:
            out.append([f"{fn.name}({', '.join(fn.params)})", 0, 0])
        for b, steps in fn.blocks.items():
            out.append([f"{b}:", 0, 0])
            out += [[str(s), s.line, 1] for s in steps]
    return out


@app.function(hide_code=True)
def spots(problems, text):
    """Problems as the pictures want them."""
    return [
        {
            "kind": p.kind,
            "text": p.text,
            "show": tinyc.show(p, text, "tickets.cpp"),
            "fix": list(p.fix) if p.fix else None,
        }
        for p in problems[:12]
    ]


@app.function(hide_code=True)
def trial(fn, args):
    try:
        answer, _, cost = tinyc.run(fn, args, 60_000)
        return str(answer), cost
    except ZeroDivisionError:
        return "crash: divided by zero", 0
    except TimeoutError:
        return "still running after 60,000 steps", 0


@app.function(hide_code=True)
def answer_stages(ask):
    """Every form of a function on its way to machine code."""
    text = ask["text"][:3000]
    tree, problems, tokens = tinyc.parse(text)
    data = {"problems": spots(problems, text), "forms": {}, "run": ""}
    data["forms"]["Tokens"] = [
        [t.text, text.count("\n", 0, t.start) + 1, t.kind] for t in tokens[:-1]
    ]
    if tree is None or any(p.kind == "error" for p in problems):
        return data
    fn = tinyc.lower(tree, text)
    everyone = [*fn.helpers.values(), fn]
    for f in everyone:
        data["problems"] += spots(tinyc.unset_warnings(f, text), text)
    data["forms"]["Tree"] = tree_lines(tree, text)
    data["forms"]["Simple steps"] = fn_lines(*everyone)
    args = [10, 5, 3, 2, 1, 4][: len(fn.params)]
    before = trial(fn, args)
    for f in everyone:
        tinyc.name_once(f)
    data["forms"]["One name each"] = fn_lines(*everyone)
    for f in everyone:
        for name in ask.get("order", tinyc.STANDARD):
            tinyc.PASSES[name](f)
    data["forms"]["Improved"] = fn_lines(*everyone)
    after = trial(fn, args)
    assembly = [
        x for f in everyone for x in tinyc.assemble(tinyc.deepcopy(f), ask.get("registers", 7))[0]
    ]
    data["forms"]["Assembly"] = [
        [a.strip(), line, 0 if a.endswith(":") else 1] for a, line in assembly
    ]
    call = f"{fn.name}({', '.join(map(str, args))})"
    data["run"] = (
        f"{call} = {after[0]}. Cost of running it: {before[1]} before the improvements, {after[1]} after."
    )
    if not after[1]:
        data["run"] = f"{call}: {after[0]}."
    data["cost"] = [before[1], after[1]]
    data["memory"] = sum("dword" in a for a, _ in assembly)
    data["same"] = before[0] == after[0]
    return data


@app.function(hide_code=True)
def answer_errors(ask):
    text = ask["text"][:3000]
    care = tinyc.Care(**{k: k not in ask["off"] for k in ("place", "spell", "resync", "remember")})
    tree, problems, _ = tinyc.parse(text, care)
    best = tinyc.parse(text)[1]
    extra = 0
    if tree and not any(p.kind == "error" for p in problems):
        fn = tinyc.lower(tree, text)
        more = [p for f in [*fn.helpers.values(), fn] for p in tinyc.unset_warnings(f, text)]
        problems, extra = problems + more, len(more)
    known = next((s for s in SLIPS if s["text"] == text), None)
    return {
        "problems": spots(problems, text),
        "count": len(problems),
        "best": len(best) + extra,
        "real": {"GCC 15.2": known["gcc"], "Clang 21.1": known["clang"]} if known else None,
    }


@app.function(hide_code=True)
def answer_passes(ask):
    """The example after each pass of the chosen order."""
    text = EXAMPLE
    fn = tinyc.lower(tinyc.parse(text)[0], text)
    tinyc.name_once(fn)
    args = [ask["people"], 5]
    history = [["start", trial(fn, args)[1], fn_lines(fn)]]
    for name in ask["order"]:
        tinyc.PASSES[name](fn)
        tinyc.verify(fn)
        history.append([name, trial(fn, args)[1], fn_lines(fn)])
    return {"history": history, "answer": trial(fn, args)[0], "best": BEST(ask["people"])}


@app.function(hide_code=True)
def BEST(people):
    """The cost with the standard order."""
    fn = tinyc.lower(tinyc.parse(EXAMPLE)[0], EXAMPLE)
    tinyc.name_once(fn)
    for name in tinyc.STANDARD:
        tinyc.PASSES[name](fn)
    return trial(fn, [people, 5])[1]


@app.function(hide_code=True)
def plant(fn, bug):
    """Break the compiler on purpose."""
    if bug == "lost":  # removes one step too many
        for steps in fn.blocks.values():
            for s in steps:
                if s.op == "+":
                    steps.remove(s)
                    return
    if bug == "early":  # moves a division in front of the loop, although the loop may never run
        for head, inside in tinyc.loops(fn):
            for b in inside:
                for s in list(fn.blocks[b]):
                    if s.op == "/" and all(a in fn.params or isinstance(a, int) for a in s.args):
                        fn.blocks[b].remove(s)
                        fn.blocks[tinyc.entry_of(fn, head, inside)].insert(-1, s)
    if bug == "half":  # x * 2 / 2 is x ... or is it?
        makers = {s.to: s for steps in fn.blocks.values() for s in steps}
        for steps in fn.blocks.values():
            for s in list(steps):
                m = makers.get(s.args[0]) if s.op == "/" else None
                if m and m.op == "*" and m.args[1] == s.args[1]:
                    steps.remove(s)
                    tinyc.replace(fn, s.to, m.args[0])
    if bug == "edge":  # takes < for <=
        for steps in fn.blocks.values():
            for s in steps:
                if s.op == "<":
                    s.op = "<="


@app.function(hide_code=True)
def answer_hunt(ask):
    """Three safety nets for one planted bug."""
    good, broken = (tinyc.lower(tinyc.parse(HUNT)[0], HUNT) for _ in "ab")
    for fn in (good, broken):
        tinyc.name_once(fn)
        for name in ("simplify", "reuse", "clean"):
            tinyc.PASSES[name](fn)
    before = fn_lines(broken)
    plant(broken, ask["bug"])
    nets = []
    try:
        tinyc.verify(broken)
        nets.append(["Self-check", False, "every value is made once, before its use"])
    except AssertionError as problem:
        nets.append(["Self-check", True, str(problem)])

    def compare(name, inputs):
        for n, args in enumerate(inputs, 1):
            a, b = trial(good, args)[0], trial(broken, args)[0]
            if a != b:
                nets.append(
                    [
                        name,
                        True,
                        f"test {n}: share({args[0]}, {args[1]}) should be “{a}”, but it is “{b}”",
                    ]
                )
                return
        nets.append([name, False, f"{len(inputs)} tests, all answers are the same"])

    compare("Three ordinary tests", [[2, 10], [5, 100], [10, 33]])
    dice = np.random.default_rng(ask["seed"])
    odd = [0, 1, -1, 2**31 - 1, -(2**31), 2**30]
    people = [0, 1, 2, 3, 7, 20, -1]
    compare(
        "200 strange tests",
        [
            [
                int(dice.choice(people)),
                int(dice.choice(odd)) if dice.random() < 0.5 else int(dice.integers(-1000, 1000)),
            ]
            for _ in range(200)
        ],
    )
    old, new, marked = [(t, d) for t, _, d in before], [(t, d) for t, _, d in fn_lines(broken)], []
    for op, a, b, c, d in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if op != "equal":
            marked += [[t, "-", deep] for t, deep in old[a:b]]
        marked += [[t, "" if op == "equal" else "?", deep] for t, deep in new[c:d]]
    return {"nets": nets, "after": marked}


@app.function(hide_code=True)
def answer_registers(ask):
    text = EXAMPLE
    fn = tinyc.lower(tinyc.parse(text)[0], text)
    tinyc.name_once(fn)
    for name in ("simplify", "hoist", "clean"):
        tinyc.PASSES[name](fn)
    lines, home, spans = tinyc.assemble(fn, ask["count"])
    end = max(b for _, b in spans.values())
    need = [sum(a <= t <= b for a, b in spans.values()) for t in range(-1, end + 1)]
    return {
        "bars": [
            [v, a, b, home[v] if isinstance(home[v], int) else -1]
            for v, (a, b) in sorted(spans.items(), key=lambda i: i[1])
        ],
        "need": need,
        "end": end,
        "asm": [[a.strip(), line, 0 if a.endswith(":") else 1] for a, line in lines],
        "memory": sum("dword" in a for a, _ in lines),
    }


@app.function(hide_code=True)
def answer_inline(ask):
    """The same program without inlining, and with the chosen limit."""
    text = ask["text"][:3000]
    tree, problems, _ = tinyc.parse(text)
    data = {"problems": spots(problems, text)}
    if tree is None or any(p.kind == "error" for p in problems):
        return data
    forms, bills = {}, []
    for limit in (-1, ask["limit"]):
        fn = tinyc.lower(tree, text)
        for f in [*fn.helpers.values(), fn]:
            tinyc.name_once(f)
            forms["before"] = fn_lines(f)
            tinyc.inline(f, limit)
            forms["calls replaced"] = fn_lines(f)
            for name in tinyc.STANDARD[1:]:
                tinyc.PASSES[name](f)
                tinyc.verify(f)
        forms["after all passes"] = fn_lines(f)
        args = [10, 5, 3, 2, 1, 4][: len(fn.params)]
        result, cost = trial(fn, args)
        bills.append([cost, tinyc.size(fn)])
    helpers = [f"{f.name}: {tinyc.size(f)}" for f in fn.helpers.values()]
    return data | {
        "forms": forms,
        "never": bills[0],
        "now": bills[1],
        "call": f"{fn.name}({', '.join(map(str, args))}) = {result}",
        "left": sum(s.op == "call" for steps in fn.blocks.values() for s in steps),
        "sizes": ("these numbers of steps: " + ", ".join(helpers))
        if helpers
        else "no steps, as there are none",
    }


@app.function(hide_code=True)
def answer_debug(ask):
    """Everything a debugger would show while tickets(3, 5) runs on a pretend processor."""
    fn = tinyc.lower(tinyc.parse(EXAMPLE)[0], EXAMPLE)
    tinyc.name_once(fn)
    tinyc.add_notes(fn)
    for name in tinyc.STANDARD if ask["fast"] else ():
        tinyc.PASSES[name](fn)
    machine, frames = tinyc.Machine(fn, [3, 5]), []

    def where(name):
        value, place = machine.known.get(name, (None, None))
        if machine.show(name) is None:
            return "nowhere now"
        return (
            "nowhere: it is always this"
            if isinstance(value, int)
            else place.replace("dword ptr ", "memory ")
        )

    while not machine.done and len(frames) < 400:
        names = [n for n in ("people", "price", "total", "i", "step", "fee") if n in machine.known]
        line = max(1, machine.lines[machine.at][1])
        frames.append([machine.at, line, [[n, machine.show(n), where(n)] for n in names]])
        machine.step()
    return {
        "frames": frames,
        "asm": [[a.strip(), 0 if a.endswith(":") else 1] for a, _ in machine.lines],
        "source": EXAMPLE.rstrip().split("\n"),
        "fast": ask["fast"],
    }


@app.function(hide_code=True)
def answer(mode, ask):
    return {
        "stages": answer_stages,
        "errors": answer_errors,
        "passes": answer_passes,
        "hunt": answer_hunt,
        "registers": answer_registers,
        "inline": answer_inline,
        "debug": answer_debug,
    }[mode](ask)


@app.class_definition(hide_code=True)
class Lab(anywidget.AnyWidget):
    """The live pictures. The page puts a question into `ask`; Python compiles and answers in `data`."""

    _esm = BASE + CORE
    _css = CSS
    mode = traitlets.Unicode("map").tag(sync=True)
    ask = traitlets.Dict().tag(sync=True)
    data = traitlets.Dict().tag(sync=True)
    fixed = traitlets.Dict().tag(sync=True)

    @traitlets.observe("ask")
    def _asked(self, change):
        if self.mode in ("stages", "errors", "passes", "hunt", "registers", "inline", "debug"):
            self.data = answer(self.mode, self.ask)


@app.function(hide_code=True)
def lab(mode, ask=None, fixed=None):
    widget = Lab(mode=mode, fixed=fixed or {})
    widget.ask = ask or {}
    return mo.ui.anywidget(widget)


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Inside a compiler: GCC and Clang

    A compiler reads text and writes machine code. On the way it must explain your mistakes, keep your program's meaning, and hurry.
    Here you follow one small function through every part, with a mini compiler that runs in this page, next to what GCC and Clang really do.
    """)
    return


@app.cell(hide_code=True)
def _():
    _a = mo.mermaid("""
    graph LR
        A["1. A chain of<br/>translators"] -->|"each hands<br/>on a form"| B["2. One function,<br/>six forms"]
        B -->|"only if the<br/>text makes sense"| C["3. Helpful<br/>errors"]
        C -->|"the front end also<br/>writes code"| D["4. Templates"]
    """)
    _b = mo.mermaid("""
    graph LR
        D["4. Templates"] -->|"many small<br/>functions"| E["5. Faster, but<br/>the same answer"]
        E -->|"see through<br/>calls"| F["6. Inlining"]
        F -->|"when you can't<br/>see through"| G["7. Virtual<br/>functions"]
        G -->|"a hidden way<br/>out of a call"| H["8. Exceptions"]
    """)
    _c = mo.mermaid("""
    graph LR
        H["8. Exceptions"] -->|"inside one function:<br/>steps side by side"| I["9. Vectorising"]
        I -->|"different steps<br/>side by side"| J["10. Scheduling"]
        J -->|"stop guessing,<br/>measure"| K["11. Profiles"]
        K -->|"nothing looks like<br/>your code any more"| L["12. Debug<br/>information"]
    """)
    _d = mo.mermaid("""
    graph LR
        L["12. Debug<br/>information"] -->|"for the bugs you<br/>know; and others?"| M["13. Finding<br/>unsafe code"]
        M -->|"every check<br/>takes time"| N["14. Compiling<br/>quickly"]
        N -->|"weigh<br/>it all"| O["15. The whole<br/>machine"]
    """)
    mo.vstack([_a, _b, _c, _d])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: what the processor understands": mo.md("""
    A processor follows a list of tiny **instructions**. It has a few named boxes, the **registers**, and a big, slower **memory**.

    | Instruction | Meaning |
    | :--- | :--- |
    | `mov ecx, 4` | put 4 into the box `ecx` |
    | `add ecx, esi` | add the content of `esi` to `ecx` |
    | `imul ecx, 3` | multiply `ecx` by 3 |
    | `cmp ecx, edi` then `jl .loop` | compare; if less, go on at the label `.loop` |
    | `mov ecx, dword ptr [rsp-12]` | load a number from memory |
    | `ret` | go back to the caller; the answer is in `eax` |
    """),
            "Optional refresher: trees": mo.vstack(
                [
                    mo.md(
                        "A **tree** shows what belongs together. To work out `total + i * step`, do the lowest part first."
                    ),
                    mo.mermaid("""
    graph TD
        A["+"] --> B["total"]
        A --> C["#42;"]
        C --> D["i"]
        C --> E["step"]
    """),
                ]
            ),
            "Optional refresher: blocks and jumps": mo.vstack(
                [
                    mo.md(
                        "Machine code has no loops, only jumps. A **block** is a run of steps without a jump in the middle; a loop is an arrow back."
                    ),
                    mo.mermaid("""
    graph LR
        S["start<br/>i = 0"] --> L{"i < people?"}
        L -->|yes| B["body<br/>i = i + 1"]
        B --> L
        L -->|no| E["return"]
    """),
                ]
            ),
            "Optional refresher: C++ in one minute": mo.md("""
    | You see | It means |
    | :--- | :--- |
    | `int total = 0;` | a new whole-number variable; every statement ends with `;` |
    | `for (int i = 0; i < n; i = i + 1) { … }` | repeat what is in braces, for i = 0, 1, … up to n − 1 |
    | `8 / 2` | whole-number division, rounded towards zero |
    | `#include <iostream>` | paste in another file, a **header** |
    | `int *p = malloc(…); free(p);` | `p` holds the address of borrowed memory; give it back |
    | `int fee(int price) { return price * 2; }` | a function; `fee(5)` calls it |
    | `double`, `float` | numbers with a fraction |
    | `struct Square : Shape { … };` | a new type, which is a special kind of `Shape` |
    | `Shape *s`, then `s->area()` | `s` holds the address of a shape; call that shape's `area` |
    | `throw x;` and `catch (int e) { … }` | give up here, and continue at the nearest `catch` that fits |
    | `a[i]` | number i of a row of numbers, counted from 0 |

    An `int` has 32 bits, so it can only hold numbers up to 2,147,483,647.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. A chain of translators

    No single step from C++ to machine code would be manageable. So a compiler is a chain, where each part hands a simpler form to the next.
    **Switch the compiler, pick a goal, and click a part.** Dimmed parts don't matter much for that goal.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("map", fixed={"parts": PARTS, "links": LINKS})
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The blue parts, the **front end**, understand C++. The orange **middle** knows neither C++ nor your processor, and the purple **back end** knows only the processor.
    The same shape has a second advantage: **add languages and processors**.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("bridge")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a shared middle form saves work**"),
            proof(
                [
                    (
                        r"n\cdot m",
                        "Without a middle, each of n languages needs a translator to each of m processors.",
                    ),
                    (
                        r"n+m",
                        "With one, each language is translated into it once, and each processor from it once.",
                    ),
                    (
                        r"n\cdot m-(n+m)=(n-1)(m-1)-1",
                        "Compare the two. Multiply out the right side to check.",
                    ),
                    (
                        r"(n-1)(m-1)\ge 1\quad\text{if } n,m\ge 2",
                        "With two or more of each, both factors are at least 1.",
                    ),
                    (
                        r"n+m\le n\cdot m",
                        "So the detour never needs more parts then, and the saving grows with every addition.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. One function, six forms

    Now watch what is handed from part to part. **Click a line of the code, then go through the forms**: whatever came from that line is lit. You can also change the code.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("stages", {"text": EXAMPLE}, {"full": False})
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Every form keeps the line numbers of your text. That is what lets a debugger, or an error message found late, point back to your code.

    GCC and Clang do the same with this function. Both removed `8 / 2` and moved the fee out of the loop. **Look for the loop in Clang's version**:
    """)
    return


@app.cell(hide_code=True)
def _():
    _say = {
        "GCC: GIMPLE": "GCC's middle form after all improvements. `ivtmp` counts 0, 4, 8, … instead of multiplying, just like the mini compiler does.",
        "GCC: assembly": "Five instructions per round.",
        "Clang: LLVM IR": "No loop at all: Clang worked out a formula for the sum of all rounds.",
        "Clang: assembly": "It takes the same time for 10 people or a million. I compared both versions on 40,300 inputs, and they agree.",
    }
    mo.ui.tabs({k: mo.md(_say[k] + "\n\n```\n" + v + "\n```") for k, v in REAL.items()})
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>Made with `-O2`, without processing several numbers per instruction (vectorising) or unrolling loops, to keep them readable.</small>

    ## 3. Errors that guess what you meant

    The forms only exist if the text makes sense. When it doesn't, a compiler has to guess which slip a human made.
    **Pick a slip, or make your own. Then switch the tricks off** and watch one mistake become many.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab(
        "errors",
        {"text": SLIPS[1]["text"], "off": []},
        {"slips": [{"name": s["name"], "text": s["text"]} for s in SLIPS]},
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | Trick | Which slip it expects | In GCC and Clang |
    | :--- | :--- | :--- |
    | Point behind the last good token | You forgot a symbol at the end of a line, but the compiler only notices on the next one | both; GCC moves the place when it can suggest the symbol |
    | Similar words | swapped, missing or doubled letters | `spellcheck.cc`, `TypoCorrection` |
    | Neighbouring keys | `:` or `,` typed for `;` | Clang's `IsCommonTypo` |
    | Skip to a safe place | one broken statement shouldn't spoil the next | Clang's `SkipUntil` stops at `;` and `}` |
    | Go on as if repaired | the rest of the file is probably fine | Clang's rule for every fix-it on an error |
    | Compare the indentation | people indent what they mean | both warn about misleading indentation |

    The mini compiler is sometimes more helpful here than the big ones. It has it easy: its language has 6 keywords and one kind of value.

    ### How similar are two words?

    Count slips: a letter too many, a letter missing, a wrong letter, or two neighbours swapped. **Type two words, and move over the cells.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("typo")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: each cell needs only its neighbours**"),
            proof(
                [
                    (
                        r"D(i,j)",
                        "The fewest slips between the first i letters of a and the first j letters of b. First without swaps.",
                    ),
                    (
                        r"D(i,0)=i,\quad D(0,j)=j",
                        "Against an empty word, every letter is one slip.",
                    ),
                    (
                        r"\text{last letters: } a_i \text{ and } b_j",
                        "Line up a cheapest repair. Its end is one of three cases.",
                    ),
                    (
                        r"D(i-1,j)+1",
                        "Case 1: the last letter of a is too many. The rest must be repaired as cheaply as possible.",
                    ),
                    (r"D(i,j-1)+1", "Case 2: the last letter of b is missing."),
                    (
                        r"D(i-1,j-1)+(0\text{ or }1)",
                        "Case 3: the two are paired. This costs 0 if they are the same letter, else 1.",
                    ),
                    (
                        r"D(i,j)=\min(\text{case 1, 2, 3})",
                        "No other case exists, and each is possible, so the cheapest is the answer. A swap adds a fourth case, two cells back.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    GCC allows about a third of the letters to be wrong, and never suggests anything for a single letter. Clang's limit is similar. Without a limit, every unknown name would get a silly suggestion: try `fee → step`.

    ## 4. Templates: the compiler writes functions

    A **template** is a function with a hole for a type. The front end has three jobs: work out the type, choose among candidates, and write the function.
    **Pick two values, and switch candidates off.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("overload")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>All 112 combinations give the same choice in GCC and Clang. In the source: `fn_type_unification` and `more_specialized_fn` in GCC's `pt.cc`, and Clang's `SemaTemplateDeduction.cpp`.</small>

    ### The full overload rules

    Choosing among functions with the same name is **overload resolution**. Every value is compared with every parameter, from best to worst: *exact*, *promotion* (`char` to `int`), *conversion* (`int` to `double`), *own conversion* (written in a class), *anything* (`...`).
    **Change the values, and switch candidates.** `Money` can be made from an `int`.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("rules")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>All 4,050 cases with up to four of these candidates give the same result in GCC and Clang.</small>

    | Step | Rule | Surprise |
    | :--- | :--- | :--- |
    | 1. Find the names | The nearest scope that has the name, plus the namespaces of the arguments' types | An `f(double)` nearby hides a better `f(long)` further out |
    | 2. Drop | Wrong number of values, impossible conversions, or a broken `requires` | For a template, failing here isn't an error |
    | 3. Compare | Better for one value, and worse for none | “Better for most values” isn't enough |
    | 4. Break ties | Ordinary before template, narrower template first, stricter `requires` first | |
    | 5. Check | Is the winner allowed? | A private or deleted function can win, and then it is an error |

    Within one kind there are finer rules: a nearer parent class beats a further one, and for a temporary value `T&&` beats `const T&`.
    In the source: `add_candidates`, `joust` and `tourney` in GCC's `call.cc`, where candidates really fight in rounds, and `isBetterOverloadCandidate` in Clang's `SemaOverload.cpp`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: there is never more than one winner**"),
            proof(
                [
                    (
                        r"p\text{ and }q\text{ both win}",
                        "Suppose two different candidates each beat all others. Then p beats q, and q beats p.",
                    ),
                    (r"p\text{ is nowhere worse than }q", "That is part of beating q."),
                    (r"q\text{ is nowhere worse than }p", "And the same the other way round."),
                    (
                        r"\text{so both fit equally well}",
                        "Neither is closer for any value, so only a tie-breaker can decide.",
                    ),
                    (
                        r"p\text{ before }q\ \text{ and }\ q\text{ before }p",
                        "But each tie-breaker puts one before the other, never both. That is impossible, so there is at most one winner.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    There may be none: for `f(1, 2.5)`, `f(int, int)` is better for the first value and `f(double, double)` for the second.

    ### Conversion operators

    “Own conversion” in the list above hides a choice of its own. A class can say how it turns into other types, with a **conversion operator**. **Give `Coin` some ways out, and ask for a type.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("convert")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The chain is at most: one ordinary step, *one* own conversion, one ordinary step. Two own conversions in a row are never tried, so the search stays small and surprises stay rare.
    `explicit` closes the hidden ways: the conversion then only happens where the code asks for it. `if (c)` counts as asking for a `bool`.

    <small>All 378 cases agree with Clang. GCC differs in one situation, a constructor and an operator that fit equally well: its `joust` has an extension for it, which `-pedantic` turns off. In the source: `build_user_type_conversion_1` in GCC, `IsUserDefinedConversion` in Clang.</small>

    ### Comparisons that write themselves

    A class with an order used to need six operators. Since C++20, two are enough, because the compiler also tries rewritten versions. `a <=> b` gives something below, equal to, or above 0. **Switch operators off, and see what still works.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("compare")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>All 570 cases agree with GCC and Clang.</small>

    - `!=` is rewritten with `==`, and `<`, `<=`, `>`, `>=` with `<=>`. But `==` is never made from `<=>`, because comparing for equality can often be done faster.
    - Swapping sides is new too: `7 == a` finds `Version`'s own `operator==(int)`.
    - These extra candidates join the contest above. If all else is equal, the one as written goes first, then the rewritten one, then the swapped one.

    This made some old code ambiguous. If you forget the `const` in `bool operator==(const V&) const`, the normal version fits better on one side and the swapped one on the other. GCC and Clang both warn, but accept it.

    ### A special version for some types

    A class template can have special versions for whole families of types: **partial specialisation**. A pattern such as `<T*, U>` means “any pointer, then anything”.
    **Switch patterns on and off, and click a field.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("partial")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    “Narrower” has an exact meaning: everything that fits the one also fits the other, but not the other way round. If no pattern is the narrowest, the code is an error, as for `<int*, int*>`.
    `<int, int>` leaves nothing open, so it is a full specialisation, and it settles one of the ties.

    <small>All 144 combinations agree with GCC and Clang. In the source: `most_specialized_partial_spec` in GCC, `getMoreSpecializedPartialSpecialization` in Clang.</small>

    ### Who makes the copies?

    Each `.cpp` file is compiled alone, so each makes the versions it needs. The linker then throws the doubles away. **Click a box to use or drop a type.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("copies")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The copies cost time. One small function template with 100 different numbers took GCC 1.0 s at `-O2`, and with 400 it took 6.2 s. In the larger case 99% of the time went into improving the copies, not into filling in the template.

    ### Templates that use themselves

    `Fib<N>` needs `Fib<N-1>` and `Fib<N-2>`, so the compiler itself computes while it compiles. Does the work explode?
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("fib")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: each version is made only once**"),
            proof(
                [
                    (
                        r"T(N)=1+T(N-1)+T(N-2)",
                        "Versions made without a table: this one, and all those below it.",
                    ),
                    (
                        r"T(N)\ge 2\,T(N-2)",
                        "T never shrinks as N grows, so both parts are at least T(N−2).",
                    ),
                    (
                        r"T(N)\ge 2^{\lfloor N/2\rfloor}",
                        "Go down in steps of 2: it doubles each time. N = 80 would need over a trillion.",
                    ),
                    (
                        r"\{0,1,\dots,N\}",
                        "But only these arguments ever occur. With a table, each is made once and then looked up.",
                    ),
                    (r"N+1\text{ versions}", "GCC took 36 ms for Fib<800>, and 15 ms for Fib<20>."),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    GCC keeps this table in `retrieve_specialization`. Both compilers also limit how deep templates may nest, so a template that never ends becomes an error message.

    ### Any number of types

    `class... T` stands for a whole list of types, a **parameter pack**. There are two ways to use one. **Add values, and compare.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("pack")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: one by one writes quadratically many types**"),
            proof(
                [
                    (
                        r"n+(n-1)+\dots+2+1",
                        "The first function lists n types, the next one fewer, and the last just one.",
                    ),
                    (r"S=1+2+\dots+n,\quad S=n+\dots+2+1", "Write the sum forwards and backwards."),
                    (r"2S=n\,(n+1)", "Each of the n columns adds up to n + 1."),
                    (
                        r"S=\frac{n(n+1)}{2}",
                        "So 400 values lead to 400 functions and 80,200 types. All at once, it is one function and 400 types.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    GCC feels it: 400 values took 2.2 s one by one, but 0.06 s all at once. The names it made up for the functions had 87,793 letters in total, instead of 416.
    Filling in the dots is called **pack expansion**: `tsubst_pack_expansion` in GCC, `SemaTemplateVariadic.cpp` in Clang.

    ### Why template errors are long, and what helps

    A template is checked twice: once as it is written, and once for each type. In between, the compiler can't know whether the type fits.

    | Code | When it is reported |
    | :--- | :--- |
    | `template<class T> void f(T x) { undeclared(); }` | at once: this doesn't depend on `T` |
    | `template<class T> void f(T x) { x.nothing(); }` | only when used, with `f(1)`: some type might have `nothing` |

    So a wrong type is often noticed deep inside somebody else's code. A **concept** states the demand at the door. Here a list is sorted, which needs jumping to any place:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Without a concept": mo.md("""
    ```
    stl_algo.h:1907:50: error: no match for ‘operator-’
        (operand types are ‘std::_List_iterator<int>’ and ‘std::_List_iterator<int>’)
     1907 |       std::__lg(__last - __first) * 2,
          |                 ~~~~~~~^~~~~~~~~
    ```
    GCC on `std::sort(l.begin(), l.end())`, shortened from 29 lines. It points into the library: true, but not your mistake.
    """),
            "With a concept": mo.md("""
    ```
    sr.cpp:3:41: error: no matching function for call to object of type 'const __sort_fn'
        3 | int main() { std::list<int> l{3, 1, 2}; std::ranges::sort(l); }
          |                                         ^~~~~~~~~~~~~~~~~
    note: because 'std::list<int> &' does not satisfy 'random_access_range'
    ```
    Clang on `std::ranges::sort(l)`, shortened from 24 lines. It points at your line and names the missing ability. The message is still long, though.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Faster, but the same answer

    The text makes sense now, so the middle can improve it. It does that in many small **passes**, and each may open a door for the next.
    **Add passes in any order.** A multiplication counts as 3 steps and a division as 25, which is a rough estimate.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("passes", {"order": ["hoist", "simplify"], "people": 10})
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The order matters: `hoist` can move more after `simplify`. Finding the best order is hard, so both compilers use a fixed list, tuned by experience, in which some passes appear several times.

    One pass deserves a closer look. How can `i * 4` become an addition without changing the answer?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: “step up” keeps every value**"),
            proof(
                [
                    (
                        r"r=4\,i",
                        "Claim: at the start of every round, the new variable r equals 4 times i.",
                    ),
                    (r"i=0,\quad r=0=4\cdot 0", "First round: true."),
                    (r"i'=i+1,\quad r'=r+4", "One round later, i has grown by 1 and r by 4."),
                    (
                        r"r'=4i+4=4(i+1)=4\,i'",
                        "If it was true before, it is true after. So it holds in every round.",
                    ),
                    (
                        r"i\cdot 4\;\to\; r",
                        "The multiplication can be replaced by r. This even holds when numbers wrap around, because multiplying out still works there.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### What if the compiler is wrong?

    A wrong improvement is the worst kind of bug: your code is fine, and the program still fails. **Plant a bug in the mini compiler and see which net catches it.**
    The function is `share`: it adds `price * 2 / 2 + 100 / people` for each person.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("hunt", {"bug": "early", "seed": 1})
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Real compilers use the same nets, and one more:

    | Net | GCC and LLVM | What it found |
    | :--- | :--- | :--- |
    | Self-checks between passes | `verify_gimple_…`; the LLVM verifier | broken structure, early and cheaply |
    | Tests | huge collections of small programs, run for every change | old bugs that return |
    | Random programs | [Csmith](https://www-old.cs.utah.edu/~regehr/papers/pldi11-preprint.pdf) writes C programs and compares compilers | more than 325 unknown bugs in three years |
    | Proof for each change | [Alive2](https://www-old.cs.utah.edu/~regehr/alive2-pldi21.pdf) asks a solver whether *any* input gives a different answer | 47 new bugs, just from LLVM's own tests |

    I tested the mini compiler like that as well, on 4,700 random programs against GCC. Its self-check stopped a real bug of mine: `step up` treated its own new variable as steady in `i * (i * q)`.

    ### Too few boxes

    The back end has a different problem: the middle uses as many names as it likes, but the processor has few registers. **Take registers away.** The bars show how long each value is needed.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("registers", {"count": 5})
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: k registers are enough if at most k values are needed at once**"),
            proof(
                [
                    (
                        r"[s_1,e_1],\,[s_2,e_2],\,\dots",
                        "Each value is needed from a start to an end. Go through them by their start.",
                    ),
                    (
                        r"\text{new value starts at } s",
                        "Registers are taken only by values that began earlier and are still needed at s.",
                    ),
                    (
                        r"\text{taken}\le k-1",
                        "At time s, at most k values are needed, and the new one is one of them.",
                    ),
                    (
                        r"k-(k-1)=1\text{ free}",
                        "So there is always a free register, and nothing has to go to memory.",
                    ),
                    (
                        r"\text{and fewer never suffice}",
                        "At the busiest moment k values need k different places.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    If they don't fit, the value that is used least goes to memory. Real programs branch, so GCC colours a graph of values that are needed together, while LLVM's “greedy” allocator can also split a value's lifetime in two.

    ## 6. Inlining: see through a call

    Every improvement so far stopped at the border of a function, and templates and small helpers add many borders. **Inlining** replaces the call by the function's body.
    **Move the limit, and compare the forms.** The big win comes afterwards, when the other passes see everything.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("inline", {"text": CALLS["small helpers"], "limit": 12}, {"examples": CALLS})
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: inlining keeps the answer**"),
            proof(
                [
                    (
                        r"y=f(v)\quad\text{with } f(x)\,\{\dots\}",
                        "The call runs the body with x equal to v, and y gets what it returns.",
                    ),
                    (
                        r"x\to v,\quad t\to t'",
                        "Copy the body. Write v for x, and give every other name in it a fresh one.",
                    ),
                    (
                        r"\text{same inputs}\Rightarrow\text{same value}",
                        "Each step uses v, constants or earlier steps. So one after the other, all copies get the same values.",
                    ),
                    (
                        r"\text{no name is shared}",
                        "The fresh names can't overwrite anything of the caller, and one name each means that v can't change.",
                    ),
                    (
                        r"\text{return } r\;\to\; y=r",
                        "Each return becomes a jump to the step after the call, where phi picks the r that arrives.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    So it is always correct, but not always wise: every call gets its own copy, and a processor keeps only little code close at hand.

    | | GCC | Clang and LLVM |
    | :--- | :--- | :--- |
    | When | tiny functions early, in each file; then again with a view of the whole file | from the innermost functions outwards, improving each before its callers |
    | How big | 15 steps at `-O2`, 30 at `-O3`; 70 and 200 if you wrote `inline` | a price of up to 225, with discounts for constants and other likely savings |
    | Always | functions that are called once, if no other file can see them | the same, by a huge discount |

    **Worth it?** Sorting 32,768 numbers took GCC's program 2.3 ms when the comparison could be inlined, and 3.0 ms when it was called through a pointer. Clang's was the same: 2.4 and 3.0 ms.

    ## 7. Virtual functions: calls you can't see through

    Inlining needs to know which function is called. With a **virtual** function, the object decides while the program runs. **Follow the call, then tell the compiler more.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("virtual")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    For 20,000 objects, a call took 1.3 ns when it wasn't virtual, 2.3 ns when it was and all objects had the same type, and 10.5 ns with three types in random order. The table is cheap; what hurts is that the processor can't guess the next function.

    | What the compiler can do | When |
    | :--- | :--- |
    | Call directly, and inline | the object was made nearby, or the class is `final` |
    | Look at the whole program | with link-time optimisation: `ipa-devirt.cc` in GCC, `WholeProgramDevirt.cpp` in LLVM |
    | **Guess**, and check the guess | one target is likely |

    A guess looks like this: *is it `Square::area`? Then run its body right here. If not, use the table.* **Is it worth it?**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("guess")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: when a guess pays**"),
            proof(
                [
                    (r"T", "Always through the table: every call costs T."),
                    (
                        r"c+p\,d+(1-p)\,T",
                        "Guess first: always the check c. Then the direct way d with chance p, else the table after all.",
                    ),
                    (r"c+p\,d+(1-p)\,T<T", "We want the second to be smaller."),
                    (r"c<p\,(T-d)", "Subtract T, and bring the terms with p to the other side."),
                    (
                        r"p>\frac{c}{T-d}",
                        "Divide by T − d, which is positive as long as the direct way is cheaper.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The picture uses c = 1 and d = 1. These are rough costs in steps, not measured times.

    ### Several parents

    A class can have more than one parent. Then the object holds a part for each, one behind the other. **Pick a class, and look at it through different pointers.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("parents")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>GCC and Clang agree on every position, because both follow the same written agreement on Linux, the Itanium C++ ABI. So their object files can be mixed.</small>

    Now a puzzle. `Toy` has its own `play`, and someone calls it through a `Sound*`. That pointer points into the middle of the toy, but `Toy::play` expects its beginning.
    The compiler puts a tiny extra function into the table of the `Sound` part, a **thunk**. It moves the pointer back by 16, then continues with the real function.

    ```asm
    Toy::play():                        # returns the id, 8 bytes after the beginning
        mov  eax, [rdi+8]
        ret
    non-virtual thunk to Toy::play():   # the same, starting 16 bytes later: 8 - 16 = -8
        mov  eax, [rdi-8]
        ret
    ```

    Sharing a grandparent costs more. Reading `id` through a `Book*` is one load; with a virtual `Item` it is three: the table, the distance, then the id.

    | Part | GCC | Clang |
    | :--- | :--- | :--- |
    | Where each part lies | `class.cc`, `layout_class_type` | `RecordLayoutBuilder.cpp` |
    | The tables | `class.cc` | `VTableBuilder.cpp`, `CGVTables.cpp` |
    | Thunks | `method.cc`, `make_thunk` | `CGVTables.cpp` |

    ## 8. Exceptions: the other way out of a call

    Any call may also end by a `throw`, deep below. Then the program must find a fitting `catch`, and throw away everything that was made on the way there.
    **Change the catches, and step through.** `Jam` is a special kind of `Trouble`.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("throws")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>All 81 combinations give the same output as real programs from GCC and Clang.</small>

    How does it know where the catches are? The compiler writes **tables**: for each stretch of machine code, where to go if something is thrown there. The normal path never reads them, so it does no extra work.

    | 10 calls deep, from GCC | All goes well | It fails |
    | :--- | ---: | ---: |
    | With `throw` | 29 ns | 15,300 ns |
    | With a returned “it failed”, checked after each call | 39 ns | 31 ns |

    So exceptions are for things that rarely happen. In this program they win if fewer than about 1 call in 1,600 fails.

    | Part | GCC | Clang and LLVM |
    | :--- | :--- | :--- |
    | Every call that may throw gets a second way out | `tree-eh.cc` | `invoke` instead of `call`, from `CGException.cpp` |
    | The tables | `except.cc`, `dwarf2cfi.cc` | the code that writes DWARF |
    | The two walks, while the program runs | `libgcc`, `libstdc++` | the same, or `libunwind` and `libc++abi` |

    The second way out also limits the optimiser: things must be in order at every call that may throw. `noexcept` promises that nothing gets out; if something does, the program is ended.

    ## 9. Vectorising: several rounds at once

    Back inside one function. After inlining, a loop body is often just a few steps. Processors have wide registers that hold 4 or 8 numbers and add them in one go, so why not do 4 rounds together?
    **Change what a round reads, and the number of lanes.** When does the answer break?
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("vector")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: when groups of L rounds are safe**"),
            proof(
                [
                    (
                        r"a[i]=a[i-d]+1",
                        "Round i writes place i and reads place i − d. A group does rounds s to s + L − 1: first all reads, then all writes.",
                    ),
                    (
                        r"d\ge L:\quad i-d<s",
                        "The place read lies before the group. Its final value was written by an earlier group, just as one by one.",
                    ),
                    (
                        r"d\le 0:\quad i-d\ge i\ge s",
                        "The place read is written in this round or a later one. No earlier group has touched it, and this one reads first.",
                    ),
                    (
                        r"0<d<L:\quad s\le i-d<i",
                        "For a round in the same group, the place is written too late. That round reads an old value.",
                    ),
                    (
                        r"\text{safe}\iff d\le 0\ \text{ or }\ d\ge L",
                        "If there are enough rounds, these are the only safe cases. (An old value might be right by luck.)",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Compilers ask exactly this question. For `a[i] = a[i-1] + b[i]`, Clang reports: *“loop not vectorized: unsafe dependent memory operations in loop”*.

    Two more obstacles are less obvious:

    | Obstacle | Example | What the compiler does |
    | :--- | :--- | :--- |
    | Two rows might overlap | `add(a + 1, a, n)` is allowed | makes two loops, and checks the addresses first when the program runs |
    | Fractions are rounded | adding 100000000, 1, −100000000, 1 as `float` gives 1 in order, but 2 with two lanes | leaves the loop alone, unless you allow it with `-ffast-math` |

    Now the time for 4,096 numbers. Only the running sum has a real reason to stay slow:
    """)
    return


@app.cell(hide_code=True)
def _():
    _loops = [
        ("a[i] + b[i]", 2333, 596, 606),
        ("sum of ints", 1554, 422, 208),
        ("sum of floats", 4616, 4647, 208),
        ("a[i-1] + b[i]", 4885, 4946, 4920),
    ]
    _kinds = ["one by one", "-O3", "-O3 -mavx2 -ffast-math"]
    _v = pd.DataFrame(
        [(n, k, ms) for n, *t in _loops for k, ms in zip(_kinds, t, strict=True)],
        columns=["loop", "options", "nanoseconds"],
    )
    mo.vstack(
        [
            alt.Chart(_v)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("nanoseconds:Q", title="nanoseconds for 4,096 numbers"),
                y=alt.Y("loop:N", sort=None, title=None),
                yOffset=alt.YOffset("options:N", sort=_kinds),
                color=alt.Color(
                    "options:N",
                    sort=_kinds,
                    scale=alt.Scale(domain=_kinds, range=["#8a8f98", "#d9700a", "#f0b27a"]),
                    legend=alt.Legend(orient="top", title=None, labelLimit=260),
                ),
                tooltip=["loop", "options", "nanoseconds"],
            )
            .properties(width=480, height=210),
            mo.md(
                "<small>Clang 21.1 on my computer, median of 9 runs. “One by one” is `-O2` with vectorising switched off. `-mavx2` allows 8 lanes instead of 4.</small>"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Both compilers can also join equal steps that stand next to each other without a loop. That is called SLP vectorising. In the source: GCC's `tree-vect-*.cc`, and LLVM's `LoopVectorize.cpp` with its plans (`VPlan`).

    ## 10. Scheduling: a good order

    Vectorising does equal steps at the same time. Different steps can overlap too: a load takes several ticks, and something else can start meanwhile, if it doesn't need the result.
    Here is `(a0·b + a1·c) · (a2·b + a3·c)`. A load takes 4 ticks, everything else 3. **Compare the orders, then try your own.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("sched")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The scheduler has a simple rule: of all instructions that are ready, start the one with the longest chain still behind it. GCC's `haifa-sched.cc` and LLVM's `MachineScheduler.cpp` refine this rule. How bad can it get?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: never worse than twice the best**"),
            proof(
                [
                    (
                        r"n\text{ instructions},\ w\text{ per tick},\ \text{longest chain } L",
                        "The rule: never leave a start unused while an instruction is ready.",
                    ),
                    (
                        r"\text{full ticks}\le n/w",
                        "In a full tick, w instructions start. That can happen at most n/w times.",
                    ),
                    (
                        r"\text{other ticks}\le L",
                        "In any other tick, all that is left waits for something running. So the longest chain left gets shorter by 1.",
                    ),
                    (r"T\le \frac{n}{w}+L", "Every tick is of one kind or the other."),
                    (
                        r"\text{best}\ge\frac{n}{w},\quad\text{best}\ge L",
                        "But no order can start more than w per tick, or beat the longest chain.",
                    ),
                    (
                        r"T\le 2\cdot\text{best}",
                        "So the sum is at most twice the best. On 20,000 random examples, the worst was 1.8 times these limits.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **There is a price.** Look at how many values wait at once: starting loads early fills the registers of section 5. GCC even skips the scheduling *before* the registers are handed out on x86, and only does the one after.

    **And there is a rival.** Large processors reorder instructions by themselves. On my computer, GCC's scheduling didn't make a similar calculation faster: 4.2 ns without it, and 4.5 to 4.8 ns with it. It matters for simple processors, which start instructions in the order they come.

    ### Whole loops: start before the last round is done

    So far, each round of a loop waits for the one before. **Modulo scheduling** starts a new round every few ticks, always in the same rhythm. **Lower the first slider until it breaks, then add units.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("loops")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: how fast the rhythm can be**"),
            proof(
                [
                    (
                        r"\text{a new round every } g \text{ ticks}",
                        "We look for the smallest whole number g that can work.",
                    ),
                    (
                        r"u\ \text{uses per round},\quad m\ \text{per tick}",
                        "Say each round uses a kind of unit u times, and m such uses can start in one tick.",
                    ),
                    (
                        r"u\le m\,g",
                        "In a steady rhythm, u uses start in every g ticks, but there is only room for m times g.",
                    ),
                    (r"g\ge \frac{u}{m}", "So the units set a first limit."),
                    (
                        r"c\ \text{ticks from a value to its successor}",
                        "Say a chain of steps leads from a value to the same value one round later, like sum to sum.",
                    ),
                    (
                        r"g\ge c",
                        "The next round needs it g ticks later, so it must be ready by then. More units don't help here.",
                    ),
                    (
                        r"g\ge\max\left(\left\lceil\frac{u}{m}\right\rceil,\ c\right)",
                        "Both limits hold. Compilers start with this g, and add 1 whenever no schedule is found.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    In the picture the limit is always reached; in general it need not be. The steady part becomes the new loop, with some code before it to get going and some after it to finish.

    GCC's version is `modulo-sched.cc`, switched on with `-fmodulo-sched`, and LLVM's is `MachinePipeliner.cpp`. Both use **swing modulo scheduling**, which also tries to keep few values waiting.
    It is made for processors that don't reorder instructions themselves. In my test on x86, GCC gave up on both loops I tried, because it relies on a loop-counting instruction that its x86 part doesn't offer. The machine code stayed the same.

    ## 11. Profiles: measure instead of guessing

    Which calls to inline, which target to guess, which branch comes first: so far these were guesses. GCC has a list of them in `predict.def`:

    | Guess | Assumed to be right |
    | :--- | ---: |
    | You said so, with `__builtin_expect` | 90% |
    | A loop goes on for another round | 89% |
    | A pointer isn't null | 70% |
    | An early `return` isn't taken | 66% |

    A **profile** replaces them by counts from a real run. One use is the order of blocks in memory, as running straight on is cheaper than jumping. **Change the numbers, and find a good order.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("layout")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The button follows the busiest road as long as it can, then starts again, much like GCC's `bb-reorder.cc`. This is quick but not always best: try 50% errors and 50% members.

    It takes three steps:

    ```bash
    g++ -O2 -fprofile-generate shop.cpp -o shop   # 1. add counters
    ./shop                                        # 2. run it on typical work; writes shop.gcda
    g++ -O2 -fprofile-use shop.cpp -o shop        # 3. compile again, with the counts
    ```

    I tried it on a small program in which 95% of the calls went the same way: **6.6 ns per call before, 4.5 ns after**, on other random data of the same kind. Here is what GCC did to the virtual call, using the trick from section 7:

    ```asm
        mov  rax, [r8]            ; the table of this object
        lea  rcx, A::area
        mov  rax, [rax]           ; the function in the table
        cmp  rax, rcx             ; is it the one we saw most?
        jne  .L87                 ; no: call it the slow way, far from here
        imul esi, [r8+8]          ; yes: its body, right here
    ```

    A profile can also mislead. If the training run differs from real use, the wrong path becomes the fast one.

    ### Without counters: look now and then

    Counters are slow: they made this program almost three times slower, from 6.3 to 17.6 ns per call. Nobody wants that in a busy shop. So **sample**: interrupt the normal program now and then, and note where it is.
    **Take more samples, then compare with the raw numbers.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("samples")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: four times the samples, half the error**"),
            proof(
                [
                    (
                        r"x=1\text{ with chance }p,\text{ else }0",
                        "Each sample says yes or no. On average, x is p.",
                    ),
                    (
                        r"p\,(1-p)^2+(1-p)\,p^2",
                        "How far off is one sample? Take the average squared distance from p: it is 1 − p away with chance p, and p away otherwise.",
                    ),
                    (
                        r"=p\,(1-p)\,\big((1-p)+p\big)=p\,(1-p)",
                        "Take out the common factor; the bracket is 1.",
                    ),
                    (
                        r"n\,p\,(1-p)",
                        "For a sum of n independent samples, these averages add up, because errors to both sides cancel in the mixed terms.",
                    ),
                    (
                        r"\frac{n\,p\,(1-p)}{n^2}=\frac{p\,(1-p)}{n}",
                        "The estimate is the sum divided by n, so squared distances are divided by n².",
                    ),
                    (
                        r"\text{typical error}=\sqrt{\frac{p\,(1-p)}{n}}",
                        "Take the root. With 4n samples instead of n, the error is halved.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    More samples only cure bad luck, not a wrong method. In 300 simulated runs, 512 corrected samples always led to the best order; 65,536 raw ones never did.

    I tried it for real. A small timer inside the program noted its position about 2,000 times a second, 11,333 times in all, and I handed the result to Clang. **It went from 7.0 to 6.0 ns per call**, on data that it hadn't seen, and sampling didn't slow the program measurably.

    | | Counters | Samples |
    | :--- | :--- | :--- |
    | Needs | a special, slow build | the normal program, with a line table |
    | Knows | exact counts | estimates |
    | Weak spot | the training run may be unlike real use | improved code is hard to match with lines |
    | GCC | `-fprofile-use` | `-fauto-profile`, in `auto-profile.cc` |
    | Clang | `-fprofile-use` | `-fprofile-sample-use`, in `SampleProfile.cpp` |

    Usually Linux's `perf` takes the samples. Some processors also remember the last few jumps, so each sample shows a piece of the way and not just a point.

    The sample is only useful if a machine address can be led back to a line of your text. That needs the tables of the next section.

    ## 12. Debug information: the way back

    By now the machine code hardly resembles your text. A **debugger** still has to answer two questions at every instruction: which line is this, and where are my variables?
    **Step through `tickets(3, 5)`, then switch the improvements on.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("debug", {"fast": False})
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The compiler answers with two tables inside the program file, in a format called DWARF:

    | Table | It says | In this program, from GCC with `-O2 -g`, without vectorising |
    | :--- | :--- | :--- |
    | Lines | address → line | 1, 2, 3, 5, 2, 4, 5, 6, 3, … also not in order |
    | Variables | address → place, for each variable | `price`: in register `rsi` · `step`: always 4 · `fee`: gone, but the table has a **recipe**, “twice `rsi`, plus 1” |

    Two rules keep this honest:

    - **Never show a wrong value.** Every pass must move, repair or drop the notes about variables; “optimized out” is better than a stale number.
    - **Notes never change the code.** Here GCC and Clang made the same machine code with and without `-g`. GCC's `-fcompare-debug` tests this by compiling twice.

    The first rule is easy to break. My first two versions showed old values when a loop came round again; random programs caught both.

    The tables are big: a program with maps and ranges grew from 12 KB to 542 KB as an object file. They stay on the disk until a debugger asks.

    ## 13. Finding unsafe code

    A correct compiler translates your bugs faithfully, too. Worse, some are **undefined behaviour**: C++ promises nothing about them, and the optimiser relies on them never happening.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | `int bigger(int x) { return x + 1 > x; }` | Machine code from GCC and Clang with `-O2` |
    | :--- | :--- |
    | normally | `mov eax, 1`, always 1: adding 1 to the largest `int` is undefined, so it is assumed not to happen |
    | with `-fwrapv` (numbers wrap around) | `cmp edi, 2147483647`, a real test for the largest `int` |

    So compilers offer three kinds of help. I gave ten small bugs to each and called them once, with `n = 4`. **Click a cell to read the message.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab(
        "bugs",
        fixed={
            "bugs": BUGS,
            "tools": [
                "GCC|warnings",
                "Clang|warnings",
                "GCC|analyzer",
                "Clang|analyzer",
                "Sanitizers|(GCC)",
            ],
        },
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | Helper | How it looks | Misses | False alarms | Cost |
    | :--- | :--- | :--- | :--- | :--- |
    | Warnings | rules about nearby code | much | few | almost none |
    | Static analyzer | tries paths through the code, with unknown inputs | some | some | slow compiling |
    | Sanitizers | checks inside the running program | whatever didn't run | hardly any | a slower program |

    “Silent” doesn't mean bad: warnings are meant to be quick and rarely wrong. But could a cleverer analyzer find *every* bug, without false alarms?
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: no checker is perfect**"),
            proof(
                [
                    (
                        r"\text{ok}(p)=\text{true or false}",
                        "Suppose a checker always answers, and is always right: does program p run without a crash?",
                    ),
                    (
                        r"q:\ \text{if ok}(q)\text{ then crash, else stop}",
                        "Write a program q that asks the checker about q itself, and does the opposite.",
                    ),
                    (
                        r"\text{ok}(q)=\text{true}\Rightarrow q\text{ crashes}",
                        "If the checker says “fine”, q crashes. The checker was wrong.",
                    ),
                    (
                        r"\text{ok}(q)=\text{false}\Rightarrow q\text{ stops}",
                        "If it says “crash”, q stops normally. Wrong again.",
                    ),
                    (
                        r"\text{no such checker exists}",
                        "So every checker must miss bugs, raise false alarms, or sometimes give no answer.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Languages can shift the balance: Rust refuses some correct programs, so that the memory bugs above can't occur in its safe part. Clang's newer lifetime analysis brings a milder form of this idea to C++.

    ## 14. Compiling quickly

    All of this takes time. Where does it go? I measured GCC on three small programs.
    """)
    return


@app.cell(hide_code=True)
def _():
    _rows = [
        ("add two numbers", 7, 11, 9, 4),
        ("print hello", 68843, 1112, 63, 45),
        ("maps and ranges", 96080, 1589, 329, 71),
    ]
    _d = pd.DataFrame(
        [
            (f"{n} ({l:,} lines)", part, ms, k)
            for n, l, *t in _rows
            for k, (part, ms) in enumerate(
                zip(["front end", "middle and back end", "assembler"], t, strict=True)
            )
        ],
        columns=["program", "part", "milliseconds", "order"],
    )
    mo.vstack(
        [
            alt.Chart(_d)
            .mark_bar(size=24, cornerRadiusEnd=3)
            .encode(
                x=alt.X("milliseconds:Q", title="milliseconds"),
                y=alt.Y("program:N", sort=None, title=None, axis=alt.Axis(labelLimit=230)),
                color=alt.Color(
                    "part:N",
                    scale=alt.Scale(
                        domain=["front end", "middle and back end", "assembler"],
                        range=["#257de0", "#d9700a", "#8b5cf6"],
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                order="order:Q",
                tooltip=["program", "part", "milliseconds"],
            )
            .properties(width=480, height=130),
            mo.md(
                "<small>GCC 15.2 with `-O2`, median of 7 runs on my computer. The numbers of lines include the headers.</small>"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The blue part wins: five lines of yours drag in 68,843 lines of headers. So the best trick is not to read them again. **Try to get your wait below a second.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("build")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>An estimate from measured times: 1.21 s per small file with `#include <iostream>`, 0.61 s with a precompiled header (2.2 s to prepare) and 0.51 s with `import std` (6.9 s to prepare). Linking is left out.</small>

    | Trick | What it avoids |
    | :--- | :--- |
    | Separate files, compiled at the same time | one long wait; four files at once took 2.1 s instead of 7.8 s here |
    | Modules, precompiled headers | reading the same headers again |
    | A cache such as `ccache` | compiling something that didn't change |
    | `-O0` or `-Og` while you write | most improvements |
    | ThinLTO instead of full link-time optimisation | improving the whole program in one piece |
    | Unique names, memory in big chunks | comparing text, and freeing millions of tiny objects |

    The last row is inside the compiler: each name is stored once, so “the same name?” is one comparison of addresses.

    ## 15. The whole machine

    Now all parts together, with a helper function to inline. **Change the code, switch passes off, take registers away**, or make a mistake: every choice shows up in the machine code.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("stages", {"text": MACHINE, "order": list(tinyc.STANDARD), "registers": 7}, {"full": True})
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The goals pull against each other, and each compiler settles that in its own way:

    | Goal | Its price | GCC | Clang and LLVM |
    | :--- | :--- | :--- | :--- |
    | Compiles fast | weaker improvements at `-O0` | separate programs for compiling, assembling and linking | one process, writes object files directly |
    | Clear errors | the front end must remember every place and name | hints and paths drawn in the terminal; can write SARIF or HTML for tools | repairs in its head and goes on; fix-its can be applied automatically |
    | Correct code | checks and tests cost developers' time | self-checks in development builds | strict rules for one written-down middle form |
    | Fast programs | long lists of passes | three forms: GENERIC, GIMPLE, RTL | LLVM IR, then machine instructions |
    | Safe programs | slower compiling or slower programs | analyzer on GIMPLE | analyzer on the tree; most sanitizers started here |
    | Reuse | clear borders between parts | one big program with plugins | libraries: editors, analysers and other languages use the same parts |

    ## Read the mini compiler
    """)
    return


@app.cell(hide_code=True)
def _():
    def _cut(*marks):
        parts = []
        for start, stop in zip(marks[::2], marks[1::2], strict=True):
            a = TINYC.index(start)
            parts.append(dedent(TINYC[a : TINYC.index(stop, a)]).rstrip())
        return mo.md("```python\n" + "\n\n\n".join(parts) + "\n```")

    mo.vstack(
        [
            mo.md(
                "`tinyc.py` is one file with the same parts as the big ones. This page used it all along."
            ),
            mo.ui.tabs(
                {
                    "Lexer": _cut("def lex(", "# ---- parser"),
                    "Missing symbols": _cut("    def expect(", "    # names"),
                    "Similar words": _cut("def distance(", "# ---- lexer"),
                    "Expressions": _cut("    def expression(", "    def swapped"),
                    "Simplify": _cut("def easier(", "def size(", "def simplify(", "def reuse("),
                    "Hoist": _cut("def entry_of(", "def step_up("),
                    "Inline": _cut("def inline(", "def simplify("),
                    "Debug notes": _cut("def add_notes(", "# ----"),
                    "Debugger": _cut("    def show(self", "if __name__"),
                    "Self-check": _cut("def verify(", "COST ="),
                    "Registers": _cut("def allocate(", "def order_moves("),
                }
            ),
            mo.download(
                TINYC.encode(),
                filename="tinyc.py",
                label="Download tinyc.py",
                mimetype="text/x-python",
            ),
            mo.md("""
    ```bash
    python tinyc.py tickets.c --all          # every form on the way
    python tinyc.py tickets.c > tickets.s    # assembly for Linux on x86-64
    gcc main.c tickets.s                     # call it from your own C program
    ```

    It knows functions, whole numbers, `if`, `while`, `for` and `return`. The last function is the main one.
    """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Try it yourself

    Write the heart of `simplify`: work out `a op b` while compiling. Return `None` if the calculation must stay in the program.
    Click outside the box to run the tests.
    """)
    return


@app.cell(hide_code=True)
def _():
    exercise = mo.ui.code_editor(
        dedent("""
        def fold(op, a, b):
            if op == "+":
                return a + b
            if op == "*":
                return a * b
            if op == "/":
                return a // b
        """).strip(),
        language="python",
        debounce=True,
    )
    return (exercise,)


@app.cell(hide_code=True)
def _(exercise):
    _tests = {
        ("+", 2, 3): 5,
        ("*", 6, 7): 42,
        ("/", 8, 2): 4,
        ("/", -7, 2): -3,
        ("/", 7, -2): -3,
        ("/", 1, 0): None,
    }

    def _run():
        got = []
        for t in _tests:
            try:
                scope = {}
                exec(exercise.value, scope)  # noqa: S102
                got.append(scope["fold"](*t))
            except Exception as problem:  # noqa: BLE001
                got.append(f"{type(problem).__name__}: {problem}")
        ok = [type(g) is type(w) and g == w for g, w in zip(got, _tests.values(), strict=True)]
        rows = [
            f"| {'✓' if k else '✗'} | `{a} {op} {b}` | `{g}` | `{w}` |"
            for k, ((op, a, b), w), g in zip(ok, _tests.items(), got, strict=True)
        ]
        head = (
            "**All right.** You kept the meaning of C++, even where Python disagrees and where the program must fail."
            if all(ok)
            else "**Not yet.** C++ rounds towards zero, but Python's `//` rounds down. And a program that divides by zero must do so when it runs, not crash the compiler."
        )
        return mo.md(
            head
            + "\n\n| | Calculation | Yours | Expected |\n| :--- | :--- | :--- | :--- |\n"
            + "\n".join(rows)
        )

    mo.vstack([exercise, _run()])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Check yourself

    Which part of the compiler is responsible? Drag each answer to its case.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Which part did it?",
            left=[
                "“did you mean 'total'?”",
                "A calculation left the loop",
                "A variable lives in memory, although it is used often",
                "The program stops with “heap-use-after-free”",
                "The second build takes half the time",
                "largest<int> exists only once, although three files made it",
                "Four additions happen in one instruction",
                "A virtual call became a check and a direct call",
                "A call through the second parent finds the start of the object",
                "7 != a works, although only operator==(int) exists",
                "The drawer was thrown away on the way to a catch",
            ],
            right=[
                "a sanitizer's check in the running program",
                "the register allocator ran out of boxes",
                "a precompiled header or module",
                "names and types, with the edit distance",
                "a pass in the middle",
                "the vectoriser",
                "the linker",
                "the second walk, guided by the compiler's tables",
                "a profile that showed the likely target",
                "a thunk",
                "a rewritten and swapped candidate",
            ],
            correct_matches={0: 3, 1: 4, 2: 1, 3: 0, 4: 2, 5: 6, 6: 5, 7: 8, 8: 9, 9: 7, 10: 10},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "What this lesson leaves out": mo.md("""
    Overloading with `{…}` lists, compilers that work while the program runs (JIT), and how linkers work inside.
    """),
            "Sources": mo.md("""
    - GCC source, 25 December 2026: [gcc.gnu.org/git](https://gcc.gnu.org/git.html), and the [GCC internals manual](https://gcc.gnu.org/onlinedocs/gccint/)
    - LLVM and Clang source, 30 December 2026: [github.com/llvm/llvm-project](https://github.com/llvm/llvm-project), and the [Clang internals manual](https://clang.llvm.org/docs/InternalsManual.html)
    - The [Itanium C++ ABI](https://itanium-cxx-abi.github.io/cxx-abi/abi.html), on class layout, tables and exceptions
    - LLVM documentation: [debug information](https://llvm.org/docs/SourceLevelDebugging.html), [vectorisers](https://llvm.org/docs/Vectorizers.html)
    - Yang, Chen, Eide, Regehr: [Finding and Understanding Bugs in C Compilers](https://www-old.cs.utah.edu/~regehr/papers/pldi11-preprint.pdf), 2011
    - Lopes, Lee, Hur, Liu, Regehr: [Alive2: Bounded Translation Validation for LLVM](https://www-old.cs.utah.edu/~regehr/alive2-pldi21.pdf), 2021
    - Messages, machine code and times: GCC 15.2 and Clang 21.1.8 on Linux, x86-64
    """),
        }
    )
    return


if __name__ == "__main__":
    app.run()
