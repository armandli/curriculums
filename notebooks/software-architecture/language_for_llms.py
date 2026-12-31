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
# title = "Designing a programming language for language models"
# summary = "Count where a program's tokens go, find out why symbols cost more than words, see a small model fail in a new language and repair the language instead, block impossible tokens, compile short code without types to fast WebAssembly in the page, and try features made for a model: errors as data, edits by name, promises that hunt for counterexamples, and permissions."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="A programming language for language models")

with app.setup:
    import base64
    import re
    import types
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour: blue = tokens that say what to do, orange = types and choices of the new language,
    # grey = punctuation and waiting material, purple = reading, green = works or fast, red = mistakes.

    MOTE = r'''"""Mote: a tiny programming language made for language models. It compiles to WebAssembly and to C.

    check total([10, 50, 200], 100) == 72     an example: it is a test, and it tells the compiler the types
    fn total(prices, limit) =
      need limit > 0                          must hold before
      let tax = 1.2
      sum(for p in prices if p < limit: p * tax)
      ensure result >= 0                      must hold after

Numbers are int (64 bits) or float, lists hold numbers, and every name is introduced before it is used.
"""

import re
import struct
from difflib import get_close_matches

WORDS = {"fn", "check", "need", "let", "ensure", "for", "in", "if", "then", "else", "and", "or", "not", "True", "False"}
FOLDS = {"sum", "min", "max", "any", "all", "count"}
BUILTIN = FOLDS | {"len", "abs", "sqrt", "range", "zip", "float", "int"}
READY = """fn mean(xs) = sum(xs) / len(xs)
fn gcd(a, b) = if b == 0 then abs(a) else gcd(b, a % b)
"""  # ready-made functions, written in Mote itself
TOKEN = re.compile(r"(?P<skip>[ \t]+|#[^\n]*)|(?P<nl>\n)|(?P<num>\d+(\.\d+)?)|(?P<name>[A-Za-z_]\w*)|(?P<op>\*\*|//|==|!=|<=|>=|[-+*/%<>=()\[\],:])|(?P<bad>.)")


class Problem(Exception):
    """An error as data: what, where, and a repair if one is known. `at_end` means that the program just stops too early."""

    def __init__(self, what, token, fix=None, at_end=False):
        super().__init__(what)
        self.what, self.line, self.near, self.fix, self.at_end = what, token[2], token[1].strip(), fix, at_end


def read(source):
    """Cut the source into (kind, text, line)."""
    out, line = [], 1
    for m in TOKEN.finditer(source):
        kind, text = m.lastgroup, m.group()
        if kind == "bad":
            raise Problem(f"unknown sign {text}", (kind, text, line), {"^": "a power is written x ** 2", "&": "write and", "|": "write or", "{": "there are no blocks"}.get(text))
        if kind == "name" and text in WORDS:
            kind = "word"
        if kind != "skip":
            out.append((kind, text, line))
        line += kind == "nl"
    return [*out, ("end", "", line)]


# ---- 1. Reading and typing in one pass. A node is (kind, type, ...). Type None: not known yet.
class Reader:
    def __init__(self, unit, tokens, at, names, me=None):
        self.unit, self.t, self.i, self.names, self.me = unit, tokens, at, dict(names), me

    def now(self):
        return self.t[self.i]

    def sees(self, *texts):
        kind, text, _ = self.now()
        return kind in ("word", "op") and text in texts

    def skip(self):
        while self.now()[0] == "nl":
            self.i += 1

    def fail(self, what, fix=None, token=None):
        token = token or self.now()
        raise Problem(what, token, fix, at_end=token[0] == "end")

    def unfit(self, what, fix, token, sure=False):
        """A wrong type. If the program stops right here, the last value may still go on: xs, then [0]."""
        more = not sure and self.now()[0] == "end" and self.t[self.i - 1][0] != "nl"
        raise Problem(what, token, fix, at_end=more)

    def take(self, text):
        if not self.sees(text):
            self.fail(f"expected {text}", f"write {text} here")
        self.i += 1

    def new_name(self):
        kind, text, _ = self.now()
        if kind != "name" or text in BUILTIN:
            self.fail("expected a new name")
        self.i += 1
        return text

    def number(self, node, token, whole=False, sure=False):
        if node[1] not in ((None, "int") if whole else (None, "int", "float")):
            fix = "use int(...)" if whole and node[1] == "float" else "use a fold such as sum(...), or an index [0]" if "[" in node[1] else None
            self.unfit(f"needs {'a whole number' if whole else 'a number'}, not {node[1]}", fix, token, sure)
        return node

    def truth(self, node, token, sure=False):
        if node[1] not in (None, "bool"):
            self.unfit(f"needs True or False, not {node[1]}", "compare it, for example != 0", token, sure)
        return node

    def same(self, a, b, token):
        """Give two nodes one type; int becomes float if needed."""
        if a[1] == b[1] or None in (a[1], b[1]):
            return a, b, a[1] or b[1]
        if {a[1], b[1]} == {"int", "float"}:
            return to_float(a), to_float(b), "float"
        self.unfit(f"{a[1]} and {b[1]} don't fit together", None, token)

    def expr(self):
        if not self.sees("if"):
            a = self.either()
            if self.sees("if"):
                self.fail("the test comes first", "if test then a else b")
            return a
        token = self.now()
        self.i += 1
        c = self.truth(self.either(), token)
        self.take("then")
        a = self.expr()
        self.take("else")
        a, b, t = self.same(a, self.expr(), token)
        return ("if", t, c, a, b)

    def either(self):
        a = self.both()
        while self.sees("or"):
            token = self.now()
            self.i += 1
            a = ("if", "bool", self.truth(a, token), ("num", "bool", 1), self.truth(self.both(), token))
        return a

    def both(self):
        a = self.negated()
        while self.sees("and"):
            token = self.now()
            self.i += 1
            a = ("if", "bool", self.truth(a, token), self.truth(self.negated(), token), ("num", "bool", 0))
        return a

    def negated(self):
        if self.sees("not"):
            token = self.now()
            self.i += 1
            return ("not", "bool", self.truth(self.negated(), token))
        return self.compared()

    def compared(self):
        a, whole = self.sum(), None
        if self.sees("in", "not"):
            token, no = self.now(), self.sees("not")
            self.i += no
            self.take("in")
            xs = self.sum()
            if "[" not in (xs[1] or "["):
                self.unfit(f"can't look inside {xs[1]}", None, token)
            x = ("var", xs[1] and xs[1][1:-1], "it?")
            a, x, _ = self.same(self.number(a, token), x, token)
            found = ("fold", "bool", "any", [("each", "it?", xs)], ("cmp", "bool", "==", x, a))
            return ("not", "bool", found) if no else found
        while self.sees("==", "!=", "<", "<=", ">", ">="):
            token = self.now()
            self.i += 1
            b = self.sum()
            if "[" in (a[1] or "") + (b[1] or ""):
                self.unfit("lists can't be compared", "compare numbers, for example with an index [0]", token)
            x, y, t = self.same(a, b, token)
            if t == "bool" and token[1] not in ("==", "!="):
                self.unfit("True and False have no order", None, token)
            one = ("cmp", "bool", token[1], x, y)
            whole, a = one if whole is None else ("if", "bool", whole, one, ("num", "bool", 0)), b
        return whole or a

    def sum(self):
        a = self.product()
        while self.sees("+", "-"):
            token = self.now()
            self.i += 1
            a = self.number(a, token, sure=True)
            a, b, t = self.same(a, self.number(self.product(), token), token)
            a = ("math", t, token[1], a, b)
        return a

    def product(self):
        a = self.signed()
        while self.sees("*", "/", "//", "%"):
            token = self.now()
            self.i += 1
            whole = token[1] in ("//", "%")
            a = self.number(a, token, whole, sure=True)
            b = self.number(self.signed(), token, whole)
            if token[1] == "/":
                a, b = to_float(a), to_float(b)
            a, b, t = self.same(a, b, token)
            a = ("math", t, token[1], a, b)
        return a

    def signed(self):
        if self.sees("-"):
            token = self.now()
            self.i += 1
            a = self.number(self.signed(), token)
            return ("math", a[1], "-", ("num", a[1], 0), a)
        a = self.atom()
        if self.sees("**"):
            token = self.now()
            self.i += 1
            kind, text, _ = self.now()
            if kind != "num" or not text.isdigit() or not 1 <= int(text) <= 9:
                self.fail("a power must be a digit from 1 to 9", "multiply instead")
            self.i += 1
            a = ("power", self.number(a, token)[1], a, int(text))
        return a

    def atom(self):
        kind, text, _ = token = self.now()
        self.i += 1
        if kind == "num":
            a = ("num", "float", float(text)) if "." in text else ("num", "int", int(text))
        elif text in ("True", "False"):
            a = ("num", "bool", int(text == "True"))
        elif text == "(":
            a = self.expr()
            self.take(")")
        elif text == "[":
            a = self.listed(token)
        elif kind == "name" and self.sees("("):
            self.i += 1
            a = self.call(text, token)
        elif kind == "name":
            if text not in self.names:
                known = get_close_matches(text, self.names, 1)
                self.fail(f"no name {text}", f"did you mean {known[0]}?" if known else "names in reach: " + ", ".join(self.names), token)
            a = ("var", self.names[text], text)
        else:
            self.i -= 1
            self.fail("expected a value")
        while self.sees("["):
            token = self.now()
            if a[1] and "[" not in a[1]:
                self.fail(f"{a[1]} has no items", None, token)
            self.i += 1
            at = self.number(self.expr(), token, whole=True)
            self.take("]")
            a = ("item", a[1] and a[1][1:-1], a, at)
        return a

    def loop(self, end):
        """for x in list if test: value"""
        outside, parts = self.names.copy(), []
        while self.sees("for", "if"):
            token = self.now()
            self.i += 1
            if token[1] == "if":
                parts.append(("if", self.truth(self.either(), token)))
                continue
            name, second = self.new_name(), None
            if self.sees(","):
                self.i += 1
                second = self.new_name()
            self.take("in")
            if second or self.now()[1] == "zip":
                if self.now()[1] != "zip":
                    self.fail("two names need two lists", "for x, y in zip(xs, ys)")
                self.i += 1
                self.take("(")
                pair = []
                for end in (",", ")"):
                    pair.append(self.either())
                    if "[" not in (pair[-1][1] or "["):
                        self.unfit(f"can't loop over {pair[-1][1]}", None, token)
                    self.take(end)
                if not second:
                    self.fail("zip gives two values", "for x, y in zip(xs, ys)", token)
                parts.append(("zip", name, second, *pair))
                self.names[name], self.names[second] = (p[1] and p[1][1:-1] for p in pair)
            elif self.now()[1] == "range":
                self.i += 1
                self.take("(")
                low, high = ("num", "int", 0), self.number(self.expr(), token, whole=True)
                if self.sees(","):
                    self.i += 1
                    low, high = high, self.number(self.expr(), token, whole=True)
                self.take(")")
                parts.append(("range", name, low, high))
                self.names[name] = "int"
            else:
                src = self.either()
                if src[1] and "[" not in src[1]:
                    self.unfit(f"can't loop over {src[1]}", "loop over a list or range(n)", token)
                parts.append(("each", name, src))
                self.names[name] = src[1] and src[1][1:-1]
        if self.sees(end):
            self.fail("the loop has no value", f"add it after a colon, for example : {name}")
        self.take(":")
        if self.sees("if"):
            k = self.i
            value = self.expr_or_filter(k)
        else:
            value = self.expr()
        self.names = outside
        self.take(end)
        return parts, value

    def expr_or_filter(self, k):
        try:
            return self.expr()
        except Problem as p:
            if p.what == "expected then" and not p.at_end:
                self.i = k
                self.fail("a filter goes before the colon", "for x in xs if test: value")
            raise

    def listed(self, token):
        if self.sees("for"):
            parts, value = self.loop("]")
            if sum(p[0] != "if" for p in parts) > 1:
                self.fail("a list is built by one for", "use a fold for the second", token)
            return ("build", self.number(value, token, sure=True)[1] and f"[{value[1]}]", parts, value)
        items = self.many("]")
        for x in items:
            self.number(x, token)
        t = "float" if not items or any(x[1] == "float" for x in items) else None if any(x[1] is None for x in items) else "int"
        return ("list", t and f"[{t}]", [to_float(x) if t == "float" else x for x in items])

    def many(self, end):
        out = []
        while not self.sees(end):
            out.append(self.expr())
            if self.sees("for"):
                self.fail("the loop comes first", "sum(for x in xs: value)")
            if not self.sees(end):
                self.take(",")
        self.i += 1
        return out

    def call(self, name, token):
        if name in FOLDS and self.sees("for"):
            parts, value = self.loop(")")
            if name in ("any", "all", "count"):
                return ("fold", "int" if name == "count" else "bool", name, parts, self.truth(value, token, sure=True))
            if name == "sum" and value[1] == "bool":  # True counts as 1
                return ("fold", "int", "count", parts, value)
            return ("fold", self.number(value, token, sure=True)[1], name, parts, value)
        if name in self.unit.functions:
            args = self.many(")")
            if len(args) != len(self.unit.functions[name][0]):
                self.fail(f"{name} takes {len(self.unit.functions[name][0])} values, not {len(args)}", None, token)
            made, back = self.unit.version(name, tuple(a[1] for a in args), self.me)
            return ("call", back, made, args)
        if name not in BUILTIN:
            known = get_close_matches(name, [*self.unit.functions, *BUILTIN], 1)
            self.fail(f"no function {name}", f"did you mean {known[0]}?" if known else None, token)
        args = self.many(")")
        if name in FOLDS and len(args) == 1 and "[" in (args[0][1] or "["):
            if name in ("any", "all", "count"):
                self.fail(f"{name} needs a loop", f"{name}(for x in xs: test)", token)
            return ("fold", args[0][1] and args[0][1][1:-1], name, [("each", "it?", args[0])], ("var", args[0][1] and args[0][1][1:-1], "it?"))
        if name in ("min", "max") and len(args) == 2:
            a, b, t = self.same(self.number(args[0], token), self.number(args[1], token), token)
            return ("two", t, name, a, b)
        if len(args) != 1 or name in FOLDS or name == "range":
            self.fail(f"wrong values for {name}", "a fold is written sum(for x in xs: x)" if name in FOLDS else None, token)
        if name == "len":
            if "[" not in (args[0][1] or "["):
                self.fail(f"{args[0][1]} has no length", None, token)
            return ("len", "int", args[0])
        a = self.number(args[0], token)
        return to_float(a) if name == "float" else ("one", {"sqrt": "float", "int": "int"}.get(name, a[1]), name, to_float(a) if name == "sqrt" else a)

    def body(self):
        """need and let lines, the value, ensure lines"""
        steps, after = [], []
        self.skip()
        while self.sees("need", "let"):
            token = self.now()
            self.i += 1
            if token[1] == "need":
                steps.append(("need", self.truth(self.expr(), token), token[2]))
            else:
                name = self.new_name()
                self.take("=")
                self.skip()
                value = self.expr()
                steps.append(("let", name, value))
                self.names[name] = value[1]
            self.close()
        value = self.expr()
        self.close()
        self.names["result"] = value[1]
        while self.sees("ensure"):
            token = self.now()
            self.i += 1
            after.append(("ensure", self.truth(self.expr(), token), token[2]))
            self.close()
        return steps, value, after

    def close(self):
        if self.now()[0] not in ("nl", "end"):
            self.fail("expected a new line", "each let gets its own line" if self.sees(",") else None)
        self.skip()


def to_float(a):
    return a if a[1] in ("float", None) else ("num", "float", float(a[2])) if a[0] == "num" else ("one", "float", "float", a)


class Unit:
    """A whole program. Each function gets one version for every set of argument types it is called with."""

    def __init__(self, source, reader=None):
        self.reader = reader or Reader
        self.t, self.functions, self.versions, self.checks, i = read(source), {}, {}, [], 0
        self.home, starts = {}, []
        while self.t[i][0] != "end":  # first look: where does each function start?
            if self.t[i][0] == "nl":
                i += 1
                continue
            r = self.reader(self, self.t, i, {})
            if r.sees("fn"):
                r.i += 1
                token, name = r.now(), r.new_name()
                if name in self.functions:
                    r.fail(f"{name} exists already", "choose another name", token)
                r.take("(")
                params = []
                while not r.sees(")"):
                    params.append(r.new_name())
                    if not r.sees(")"):
                        r.take(",")
                r.i += 1
                r.take("=")
                self.functions[name] = (params, r.i)
            elif r.sees("check"):
                starts.append((i, self.t[i][2]))
            else:
                r.fail("expected fn or check")
            i = min(r.i + 1, len(self.t) - 1)
            while self.t[i][0] != "end" and not (self.t[i - 1][0] == "nl" and self.t[i][1] in ("fn", "check")):
                i += 1
        mine = list(self.functions)
        for row in READY.splitlines():
            t, k = read(row), row.index("(")
            if row[3:k] not in mine:
                self.functions[row[3:k]] = (re.findall(r"\w+", row[k : row.index("=")]), [x[1] for x in t].index("=") + 1)
                self.home[row[3:k]] = t
        for i, line in starts:
            r = self.reader(self, self.t, i + 1, {})
            node = r.expr()
            r.close()
            if not (node[0] == "cmp" and node[2] == "==") and node[1] not in ("bool", None):
                more = r.now()[0] == "end" and self.t[r.i - 1][0] != "nl"
                raise Problem("a check needs True or False", self.t[i], "compare it: check f(1) == 2", at_end=more)
            self.checks.append((node, line))
        for name, (params, _) in [(n, self.functions[n]) for n in mine]:  # nobody calls it: still look for mistakes
            if not any(v["name"] == name for v in self.versions.values()):
                self.look(name, (None,) * len(params), None, name)

    def look(self, name, types, back, made):
        params, at = self.functions[name]
        r = self.reader(self, self.home.get(name, self.t), at, dict(zip(params, types)), me=(name, types, made, back))
        got = r.body()
        if r.now()[0] != "end" and not r.sees("fn", "check"):
            r.fail("expected a new line, fn or check")
        return got

    def version(self, name, types, me):
        if None in types:
            return name, None
        if me and me[:2] == (name, types):  # it calls itself
            return me[2], me[3]
        key = (name, types)
        if key not in self.versions:
            made = name if not any(v["name"] == name for v in self.versions.values()) else f"{name}_{len(self.versions)}"
            self.versions[key] = {"name": name, "made": made, "types": types, "back": None}
            back = None
            for _ in range(3):  # a function that calls itself: guess the type, then look again
                steps, value, after = self.look(name, types, back, made)
                if value[1] == back:
                    break
                back = value[1]
            if back is None:
                raise Problem(f"{name} never ends", self.home.get(name, self.t)[self.functions[name][1]], "add a case that doesn't call itself")
            self.versions[key].update(back=back, steps=steps, value=value, after=after, params=self.functions[name][0])
        v = self.versions[key]
        if v["back"] is None:
            raise Problem(f"{name} takes part in a circle of calls", self.home.get(name, self.t)[self.functions[name][1]], "call it directly instead")
        return v["made"], v["back"]


# ---- 2. Lowering: from "what" to loops. Lists that are only looped over are never built.
def uses(node, name):
    if isinstance(node, tuple) and node[:1] == ("var",):
        return node[2] == name
    return sum(uses(x, name) for x in node) if isinstance(node, (tuple, list)) else 0


def once(node, name):
    """Is the list `name` the source of a loop that runs exactly once?"""
    if not isinstance(node, tuple) or not node:
        return isinstance(node, list) and any(once(x, name) for x in node)
    if node[0] in ("fold", "build"):
        first = node[3 if node[0] == "fold" else 2][0]
        return first[0] == "each" and (first[2][:1] == ("var",) and first[2][2] == name or once(first[2], name))
    return once(node[2], name) if node[0] == "if" else any(once(x, name) for x in node)


def put(node, name, new):
    if isinstance(node, tuple) and node[:1] == ("var",) and node[2] == name:
        return new
    return type(node)(put(x, name, new) for x in node) if isinstance(node, (tuple, list)) else node


C_WORDS = set("auto break case char const continue default do double enum extern goto inline long register return short signed sizeof static struct switch typedef union unsigned void volatile while restrict stop mod floordiv ints floats main exit printf malloc free fabs NAN INFINITY".split())


class Lower:
    def __init__(self, version, fuse=True):
        self.v, self.fuse, self.types, self.n, self.shown = version, fuse, {}, 0, {}
        self.lists = 0
        for p, t in zip(version["params"], version["types"]):
            self.shown[p] = self.fresh(p, t)
        self.args = list(self.shown.values())
        steps, value, after = list(version["steps"]), version["value"], version["after"]
        if fuse:
            k = 0
            while k < len(steps):
                s, rest = steps[k], [steps[k + 1 :], value, after]
                if s[0] == "let" and s[2][0] == "build" and uses(rest, s[1]) == 1 and once(rest, s[1]):
                    tail, value, after = put(rest, s[1], s[2])
                    steps = steps[:k] + tail
                else:
                    k += 1
        out = []
        for s in steps:
            if s[0] == "need":
                self.demand(s[1], s[2], out)
            else:
                x = self.lower(s[2], out)
                self.shown[s[1]] = self.fresh(s[1], s[2][1])
                out.append(("set", self.shown[s[1]], x))
        self.result, self.again = self.fresh("result", version["back"]), False
        self.tail(value, out, plain=bool(after))
        self.code = [("again", out)] if self.again else out
        self.shown["result"] = self.result
        for s in after:
            self.demand(s[1], s[2], self.code)

    def fresh(self, name, t):
        name = name.strip("?")
        made = name if name not in self.types and name not in C_WORDS else f"{name}{self.n}"
        self.n += 1
        while made in self.types:
            made += "_"
        self.types[made] = t
        return made

    def demand(self, test, line, out):
        out.append(("trap", ("not", "bool", self.lower(test, out)), line))

    def tail(self, a, out, plain):
        if a[0] == "if" and a[1] is not None:
            c, yes, no = self.lower(a[2], out), [], []
            self.tail(a[3], yes, plain)
            self.tail(a[4], no, plain)
            out.append(("if", c, yes, no))
        elif a[0] == "call" and a[2] == self.v["made"] and not plain:
            new = []
            for x, p in zip(a[3], self.args):
                new.append(self.fresh("next", self.types[p]))
                out.append(("set", new[-1], self.lower(x, out)))
            out += [("set", p, ("var", self.types[p], q)) for p, q in zip(self.args, new)] + [("repeat",)]
            self.again = True
        else:
            out.append(("set", self.result, self.lower(a, out)))

    def hold(self, x, out):
        if x[0] in ("num", "var"):
            return x
        name = self.fresh("t", x[1])
        out.append(("set", name, x))
        return ("var", x[1], name)

    def lower(self, a, out):
        kind, t = a[0], a[1]
        if kind == "num":
            return a
        if kind == "var":
            return ("var", t, self.shown[a[2]]) if isinstance(self.shown[a[2]], str) else self.shown[a[2]]
        if kind == "if":
            c, yes, no = self.lower(a[2], out), [], []
            x, y = self.lower(a[3], yes), self.lower(a[4], no)
            if not yes and not no and t == "bool":
                return ("pick", t, c, x, y)
            name = self.fresh("t", t)
            out.append(("if", c, [*yes, ("set", name, x)], [*no, ("set", name, y)]))
            return ("var", t, name)
        if kind in ("cmp", "math"):
            x, y = self.lower(a[3], out), self.lower(a[4], out)
            if kind == "math" and a[2] in ("//", "%"):
                y = self.hold(y, out)
                if y[0] != "num" or y[2] == 0:
                    out.append(("trap", ("cmp", "bool", "==", y, ("num", "int", 0)), 0))
                x = self.hold(x, out)
            return (kind, t, a[2], x, y)
        if kind == "two":
            x, y = self.hold(self.lower(a[3], out), out), self.hold(self.lower(a[4], out), out)
            return ("pick", t, ("cmp", "bool", "<=" if a[2] == "min" else ">=", x, y), x, y)
        if kind in ("not", "len"):
            return (kind, t, self.lower(a[2], out))
        if kind == "one":
            x = self.lower(a[3], out)
            if a[2] == "abs" and t == "int":
                x = self.hold(x, out)
                return ("pick", t, ("cmp", "bool", "<", x, ("num", t, 0)), ("math", t, "-", ("num", t, 0), x), x)
            return x if a[2] == "int" and a[3][1] == "int" else (kind, t, a[2], x)
        if kind == "power":
            x = whole = self.hold(self.lower(a[2], out), out)
            for _ in range(a[3] - 1):
                whole = ("math", t, "*", whole, x)
            return whole
        if kind == "item":
            x, i = self.hold(self.lower(a[2], out), out), self.hold(self.lower(a[3], out), out)
            out.append(("trap", ("pick", "bool", ("cmp", "bool", "<", i, ("num", "int", 0)), ("num", "bool", 1), ("cmp", "bool", ">=", i, ("len", "int", x))), 0))
            return ("load", t, x, i)
        if kind == "call":
            return ("call", t, a[2], [self.lower(x, out) for x in a[3]])
        if kind == "list":
            name = self.fresh("list", t)
            self.lists += 1
            items = [self.lower(x, out) for x in a[2]]
            out.append(("new", name, ("num", "int", len(items))))
            out += [("store", ("var", t, name), ("num", "int", i), x) for i, x in enumerate(items)]
            out.append(("size", name, ("num", "int", len(items))))
            return ("var", t, name)
        if kind == "build":
            name, n = self.fresh("list", t), self.fresh("n", "int")
            self.lists += 1
            N, one = ("var", "int", n), ("num", "int", 1)

            def add(x, inner):
                inner += [("store", ("var", t, name), N, x), ("set", n, ("math", "int", "+", N, one))]

            out.append(("set", n, ("num", "int", 0)))
            self.loops(a[2], a[3], add, out, lambda room, o: o.append(("new", name, room)))
            out.append(("size", name, N))
            return ("var", t, name)
        return self.fold(a, out)

    def fold(self, a, out):
        _, t, how, parts, value = a
        name = self.fresh({"any": "found", "all": "ok"}.get(how, how), t)
        S, one = ("var", t, name), ("num", "int", 1)
        start = {"all": 1}.get(how, 0)
        out.append(("set", name, ("num", t, float(start) if t == "float" else start)))
        if how in ("any", "all"):
            label = self.fresh("done", "bool")
            del self.types[label]

            def add(x, inner):
                inner.append(("if", x if how == "any" else ("not", "bool", x), [("set", name, ("num", t, 1 - start)), ("exit", label)], []))

            inside = []
            self.loops(parts, value, add, inside)
            out.append(("block", label, inside))
            return S
        if how in ("min", "max"):
            empty = self.fresh("none", "bool")
            E = ("var", "bool", empty)

            def add(x, inner):
                x = self.hold(x, inner)
                better = ("cmp", "bool", "<" if how == "min" else ">", x, S)
                inner.append(("if", ("pick", "bool", E, ("num", "bool", 1), better), [("set", name, x), ("set", empty, ("num", "bool", 0))], []))

            out.append(("set", empty, ("num", "bool", 1)))
            self.loops(parts, value, add, out)
            out.append(("trap", E, 0))
            return S

        def add(x, inner):
            if how == "count":
                inner.append(("if", x, [("set", name, ("math", t, "+", S, one))], []))
            else:
                inner.append(("set", name, ("math", t, "+", S, x)))

        self.loops(parts, value, add, out)
        return S

    def loops(self, parts, value, add, out, room=None):
        """Nest the loops, then call add(value) in the middle."""
        if not parts:
            return add(self.lower(value, out), out)
        part, rest = parts[0], parts[1:]
        if part[0] == "if":
            inner = []
            self.loops(rest, value, add, inner, room)
            out.append(("if", self.lower(part[1], out), inner, []))
            return None
        before = dict(self.shown)
        if part[0] == "each" and part[2][0] == "build" and self.fuse:  # fusion: loop over the recipe, not over a list
            _, name, (_, _, parts2, value2) = part

            def pass_on(x, inner):
                inside = dict(self.shown)
                self.shown = {**before, name: self.hold(x, inner)}
                self.loops(rest, value, add, inner, None)
                self.shown = inside

            self.loops(parts2, value2, pass_on, out, room)
            self.shown = before
            return None
        inner = []
        if part[0] == "zip":
            a, b = self.hold(self.lower(part[3], out), out), self.hold(self.lower(part[4], out), out)
            i, m, n = self.fresh("i", "int"), ("len", "int", a), ("len", "int", b)
            low, size = ("num", "int", 0), ("pick", "int", ("cmp", "bool", "<", m, n), m, n)
            high = size = self.hold(size, out)
            for name, src in ((part[1], a), (part[2], b)):
                x = self.fresh(name, src[1][1:-1])
                self.shown[name] = x
                inner.append(("set", x, ("load", src[1][1:-1], src, ("var", "int", i))))
        elif part[0] == "range":
            low, high = self.hold(self.lower(part[2], out), out), self.hold(self.lower(part[3], out), out)
            i = self.fresh(part[1], "int")
            self.shown[part[1]] = i
            size = ("math", "int", "-", high, low)
        else:
            src = self.hold(self.lower(part[2], out), out)
            low, high, i = ("num", "int", 0), ("len", "int", src), self.fresh("i", "int")
            x = self.fresh(part[1], src[1][1:-1])
            self.shown[part[1]] = x
            inner.append(("set", x, ("load", src[1][1:-1], src, ("var", "int", i))))
            size = high
        if room:
            size = self.hold(size, out)
            zero = ("num", "int", 0)
            room(("pick", "int", ("cmp", "bool", "<", size, zero), zero, size), out)
        self.loops(rest, value, add, inner)
        out.append(("for", i, low, high, inner))
        self.shown = before
        return None


# ---- 3a. C
CTYPE = {"int": "int64_t", "float": "double", "bool": "int", "[int]": "ints", "[float]": "floats"}
C_HEAD = """#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { int64_t n; int64_t at[]; } *ints;
typedef struct { int64_t n; double at[]; } *floats;

static void stop(int line) { printf("rule broken, line %d\\n", line); exit(1); }
static int64_t floordiv(int64_t a, int64_t b) { return a / b - (a % b != 0 && (a < 0) != (b < 0)); }
static int64_t mod(int64_t a, int64_t b) { int64_t r = a % b; return r != 0 && (r < 0) != (b < 0) ? r + b : r; }
"""


def c_expr(a):
    kind, t = a[0], a[1]
    if kind == "num":
        return repr(a[2])
    if kind == "var":
        return a[2]
    if kind in ("math", "cmp"):
        x, y = c_expr(a[3]), c_expr(a[4])
        return f"{'floordiv' if a[2] == '//' else 'mod'}({x}, {y})" if a[2] in ("//", "%") else f"({x} {a[2]} {y})"
    if kind == "pick":
        return f"({c_expr(a[2])} ? {c_expr(a[3])} : {c_expr(a[4])})"
    if kind == "not":
        return f"!{c_expr(a[2])}"
    if kind == "len":
        return f"{c_expr(a[2])}->n"
    if kind == "load":
        return f"{c_expr(a[2])}->at[{c_expr(a[3])}]"
    if kind == "call":
        return f"{a[2]}_({', '.join(map(c_expr, a[3]))})"
    return f"{ {'sqrt': 'sqrt', 'abs': 'fabs', 'float': '(double)', 'int': '(int64_t)'}[a[2]] }({c_expr(a[3])})"


def c_code(code, types, tab="  "):
    out = []
    for s in code:
        kind = s[0]
        if kind == "set":
            out.append(f"{s[1]} = {c_expr(s[2])};")
        elif kind == "trap":
            out.append(f"if ({c_expr(s[1])}) stop({s[2]});")
        elif kind == "if":
            out += [f"if ({c_expr(s[1])}) {{", *c_code(s[2], types), *(["} else {", *c_code(s[3], types)] if s[3] else []), "}"]
        elif kind == "for":
            out += [f"for ({s[1]} = {c_expr(s[2])}; {s[1]} < {c_expr(s[3])}; {s[1]}++) {{", *c_code(s[4], types), "}"]
        elif kind == "again":
            out += ["for (;;) {", *c_code(s[1], types), tab + "break;", "}"]
        elif kind == "repeat":
            out.append("continue;")
        elif kind == "block":
            out += [*[x.removeprefix(tab) for x in c_code(s[2], types)], f"{s[1]}:;"]
        elif kind == "exit":
            out.append(f"goto {s[1]};")
        elif kind == "new":
            out.append(f"{s[1]} = malloc(8 + 8 * {c_expr(s[2])});")
        elif kind == "store":
            out.append(f"{s[1][2]}->at[{c_expr(s[2])}] = {c_expr(s[3])};")
        elif kind == "size":
            out.append(f"{s[1]}->n = {c_expr(s[2])};")
    return [tab + x for x in out]


def c_function(v, low):
    head = f"{CTYPE[v['back']]} {v['made']}_({', '.join(f'{CTYPE[t]} {p}' for p, t in zip(low.args, v['types']))})"
    kinds = {}
    for name, t in low.types.items():
        if name not in low.args:
            kinds.setdefault(CTYPE[t], []).append(name)
    rows = [f"  {k} {', '.join(names)};" for k, names in kinds.items()]
    return head, "\n".join([head + " {", *rows, *c_code(low.code, low.types), f"  return {low.result};", "}"])


# ---- 3b. WebAssembly
WTYPE = {"int": 0x7E, "float": 0x7C, "bool": 0x7F, "[int]": 0x7F, "[float]": 0x7F}
MATH = {("+", "int"): 0x7C, ("-", "int"): 0x7D, ("*", "int"): 0x7E, ("+", "float"): 0xA0, ("-", "float"): 0xA1, ("*", "float"): 0xA2, ("/", "float"): 0xA3}
COMPARE = {"int": dict(zip(("==", "!=", "<", ">", "<=", ">="), (0x51, 0x52, 0x53, 0x55, 0x57, 0x59))), "float": dict(zip(("==", "!=", "<", ">", "<=", ">="), range(0x61, 0x67))), "bool": {"==": 0x46, "!=": 0x47}}


def u(n):
    """Whole numbers in 7-bit pieces, as WebAssembly wants them."""
    out = b""
    while True:
        n, low = n >> 7, n & 127
        if not n:
            return out + bytes([low])
        out += bytes([low | 128])


def signed(n):
    out = b""
    while True:
        low, n = n & 127, n >> 7
        if (n == 0 and not low & 64) or (n == -1 and low & 64):
            return out + bytes([low])
        out += bytes([low | 128])


class Wasm:
    def __init__(self, low, index):
        self.low, self.index, self.depth = low, index, []
        rest = [n for n in low.types if n not in low.args]
        self.at = {n: k for k, n in enumerate([*low.args, *rest])}
        body = b"".join(map(self.do, low.code)) + b"\x20" + u(self.at[low.result]) + b"\x0b"
        self.bytes = u(len(rest)) + b"".join(b"\x01" + bytes([WTYPE[low.types[n]]]) for n in rest) + body

    def get(self, a):
        kind, t = a[0], a[1]
        if kind == "num":
            return b"\x44" + struct.pack("<d", a[2]) if t == "float" else (b"\x42" if t == "int" else b"\x41") + signed(int(a[2]))
        if kind == "var":
            return b"\x20" + u(self.at[a[2]])
        if kind == "math" and a[2] in ("//", "%"):
            x, y = self.get(a[3]), self.get(a[4])
            rem = x + y + b"\x81"
            off = rem + b"\x42\x00\x52" + x + y + b"\x85\x42\x00\x53\x71"  # a remainder, and different signs
            return x + y + b"\x7f" + off + b"\xad\x7d" if a[2] == "//" else rem + y + b"\x42\x00" + off + b"\x1b\x7c"
        if kind == "math":
            return self.get(a[3]) + self.get(a[4]) + bytes([MATH[a[2], t]])
        if kind == "cmp":
            return self.get(a[3]) + self.get(a[4]) + bytes([COMPARE[a[3][1]][a[2]]])
        if kind == "pick":
            return self.get(a[2]) + b"\x04" + bytes([WTYPE[t]]) + self.get(a[3]) + b"\x05" + self.get(a[4]) + b"\x0b"
        if kind == "not":
            return self.get(a[2]) + b"\x45"
        if kind == "len":
            return self.get(a[2]) + b"\x29\x03\x00"
        if kind == "load":
            return self.place(a[2], a[3]) + (b"\x2b" if t == "float" else b"\x29") + b"\x03\x08"
        if kind == "call":
            return b"".join(map(self.get, a[3])) + b"\x10" + u(self.index[a[2]])
        return self.get(a[3]) + {"sqrt": b"\x9f", "abs": b"\x99", "float": b"\xb9", "int": b"\xb0"}[a[2]]

    def place(self, x, i):
        return self.get(x) + self.get(i) + b"\xa7\x41\x08\x6c\x6a"

    def put(self, name):
        return b"\x21" + u(self.at[name])

    def inside(self, label, code):
        self.depth.append(label)
        out = b"".join(map(self.do, code))
        self.depth.pop()
        return out

    def jump(self, label):
        return b"\x0c" + u(self.depth[::-1].index(label))

    def do(self, s):
        kind = s[0]
        if kind == "set":
            return self.get(s[2]) + self.put(s[1])
        if kind == "trap":
            return self.get(s[1]) + b"\x04\x40\x41" + signed(s[2]) + b"\x24\x01\x00\x0b"
        if kind == "if":
            return self.get(s[1]) + b"\x04\x40" + self.inside("", s[2]) + (b"\x05" + self.inside("", s[3]) if s[3] else b"") + b"\x0b"
        if kind == "for":
            test = self.get(("var", "int", s[1])) + self.get(s[3]) + b"\x59\x0d\x01"
            step = self.get(("var", "int", s[1])) + b"\x42\x01\x7c" + self.put(s[1]) + b"\x0c\x00"
            self.depth.append("")
            inner = self.inside("", s[4])
            self.depth.pop()
            return self.get(s[2]) + self.put(s[1]) + b"\x02\x40\x03\x40" + test + inner + step + b"\x0b\x0b"
        if kind == "again":
            return b"\x03\x40" + self.inside("again", s[1]) + b"\x0b"
        if kind == "repeat":
            return self.jump("again")
        if kind == "block":
            return b"\x02\x40" + self.inside(s[1], s[2]) + b"\x0b"
        if kind == "exit":
            return self.jump(s[1])
        if kind == "store":
            return self.place(s[1], s[2]) + self.get(s[3]) + (b"\x39" if s[3][1] == "float" else b"\x37") + b"\x03\x08"
        if kind == "size":
            return b"\x20" + u(self.at[s[1]]) + self.get(s[2]) + b"\x37\x03\x00"
        # new: take room from the free part of the memory, and make the memory bigger if it runs out
        need = b"\x23\x00" + self.get(s[2]) + b"\xa7\x41\x08\x6c\x6a\x41\x08\x6a"
        grow = need + b"\x3f\x00\x41\x10\x74\x4b\x04\x40" + self.get(s[2]) + b"\xa7\x41\x0d\x76\x41\x01\x6a\x40\x00\x1a\x0b"
        return b"\x23\x00" + self.put(s[1]) + grow + need + b"\x24\x00"


def section(kind, items):
    body = u(len(items)) + b"".join(items)
    return bytes([kind]) + u(len(body)) + body


def text(s):
    return u(len(s.encode())) + s.encode()


# ---- The whole way
def compile_mote(source, fuse=True):
    """Returns a dict with the C text, the WebAssembly bytes, the functions with their types, and the checks."""
    unit = Unit(source)
    checks = []
    for k, (node, line) in enumerate(unit.checks):
        sides = [node[3], node[4]] if node[0] == "cmp" and node[2] == "==" else [node]
        names = []
        for side, x in zip(("_got", "_want"), sides):
            if x[1] is None:
                raise Problem("the type of this check is unknown", ("", "check", line))
            names.append(f"{side}{k}")
            unit.versions[names[-1], ()] = {"name": names[-1], "made": names[-1], "types": (), "back": x[1], "steps": [], "value": x, "after": [], "params": []}
        checks.append({"line": line, "names": names})
    todo = [v for v in unit.versions.values() if v["back"]]
    lows = [Lower(v, fuse) for v in todo]
    c = [c_function(v, low) for v, low in zip(todo, lows)]
    index = {v["made"]: k for k, v in enumerate(todo)}
    kinds = [b"\x60" + u(len(v["types"])) + bytes(WTYPE[t] for t in v["types"]) + b"\x01" + bytes([WTYPE[v["back"]]]) for v in todo]
    bodies = [Wasm(low, index).bytes for low in lows]
    wasm = b"\0asm\1\0\0\0" + section(1, kinds) + section(3, [u(k) for k in range(len(todo))]) + section(5, [b"\x00\x10"])
    wasm += section(6, [b"\x7f\x01\x41\x08\x0b", b"\x7f\x01\x41\x7f\x0b"])  # free memory starts at 8; the broken line
    wasm += section(7, [text(v["made"]) + b"\x00" + u(k) for k, v in enumerate(todo)] + [text("memory") + b"\x02\x00", text("free") + b"\x03\x00", text("line") + b"\x03\x01"])
    wasm += section(10, [u(len(b)) + b for b in bodies])
    functions = [{"name": v["made"], "params": list(zip(v["params"], v["types"])), "back": v["back"], "lists": low.lists} for v, low in zip(todo, lows) if not v["made"].startswith(("_got", "_want"))]
    return {"c": C_HEAD + "\n" + "\n".join(h + ";" for h, _ in c) + "\n\n" + "\n\n".join(b for _, b in c) + "\n", "wasm": wasm, "functions": functions, "checks": checks, "unit": unit}


def next_ok(source, reader=None):
    """Can this unfinished program still become a correct one? Functions must be written before they are called."""
    tail = re.search(r"[A-Za-z_]\w*$", source)
    tries = [source]
    if tail:  # the last word may be half written
        known = {*WORDS, *BUILTIN, "result", "mean", "gcd", *re.findall(r"[A-Za-z_]\w*", source[: tail.start()])}
        whole = [w for w in sorted(known) if w.startswith(tail.group())]
        tries += [source[: tail.start()] + w + more for w in whole for more in (("",) if w in WORDS else ("", "("))]
    elif source[-1:] in ("!", "="):
        tries = [source, source + "="]
    elif re.search(r"(?<![\w.])\d+\.$", source):
        tries = [source + "0"]
    for text in tries:
        try:
            Unit(text, reader)
            return True
        except Problem as p:
            if p.at_end:
                return True
    return False


C_MAIN = "int main(void) {{\n{}\n  return 0;\n}}\n"


def c_program(made):
    """A complete C program that runs all checks."""
    rows = []
    for c in made["checks"]:
        a, b = c["names"][0], c["names"][-1]
        test = f"fabs((double){a}_() - (double){b}_()) <= 1e-9 * (1 + fabs((double){b}_()))" if a != b else f"{a}_()"
        rows.append(f'  printf("line {c["line"]}: %s\\n", {test} ? "ok" : "WRONG");')
    return made["c"] + "\n" + C_MAIN.format("\n".join(rows))


if __name__ == "__main__":
    import sys

    try:
        made = compile_mote(open(sys.argv[1]).read())  # python mote.py shop.mote > shop.c && cc -O3 shop.c -lm && ./a.out
        print(c_program(made))
    except Problem as p:
        sys.exit(f"line {p.line}: {p.what} (near '{p.near}')" + (f"; {p.fix}" if p.fix else ""))
'''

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
    const C = { ask: "#257de0", goal: "#e8710a", price: "#8b5cf6", good: "#0f9d76", bad: "#e5383b", grey: "#8a8f98" }, sum = a => a.reduce((x, y) => x + y, 0);
    const h = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };
    const pick = (names, act) => {
      const bar = h("div", "bar"), all = names.map(n => { const b = button(n, () => act(n)); bar.append(b); return [n, b]; });
      return [bar, now => all.forEach(([n, b]) => b.setAttribute("aria-pressed", n === now))];
    };
    const knob = (label, min, max, step, get, set, say = String) => {
      const row = h("label", "", label), i = document.createElement("input"), out = h("b");
      Object.assign(i, { type: "range", min, max, step }); i.addEventListener("input", () => set(+i.value));
      row.append(i, out); return [row, () => { i.value = get(); out.textContent = say(get()); }, i];
    };
    const box = (...rows) => { const b = h("div", "knobs"); b.append(...rows); return b; };
    const line = (pts, stroke, width, more = {}) => make("polyline", { points: path(pts), fill: "none", stroke, "stroke-width": width, "stroke-linejoin": "round", ...more });
    const pct = v => `${Math.round(100 * v)}%`;
    const mean = a => a.reduce((x, y) => x + y, 0) / (a.length || 1);
    const words = (x, y, t, more = {}) => make("text", { x, y, ...more }, t);
    const mid = { "text-anchor": "middle" };
    const many = (n, one, more = one + "s") => `${n} ${n === 1 ? one : more}`;

    const CHIPS = {"total":{"Mote":[["fn","w"],[" total","w"],["(pr","w"],["ices","w"],[",","p"],[" limit","w"],[")","p"],[" =","w"],[" sum","w"],["(for","w"],[" p","w"],[" in","w"],[" prices","w"],[" if","w"],[" p","w"],[" <","w"],[" limit","w"],[":","p"],[" p","w"],[" *","w"],[" ","p"],["1","w"],[".","w"],["2","w"],[")","p"]],"Python":[["def","w"],[" total","w"],["(pr","w"],["ices","w"],[",","p"],[" limit","w"],["):\n","p"],["   ","p"],[" return","w"],[" sum","w"],["(p","w"],[" *","w"],[" ","p"],["1","w"],[".","w"],["2","w"],[" for","w"],[" p","w"],[" in","w"],[" prices","w"],[" if","w"],[" p","w"],[" <","w"],[" limit","w"],[")","p"]],"Python + types":[["def","w"],[" total","w"],["(pr","w"],["ices","w"],[":","p"],[" list","t"],["[","w"],["float","t"],["],","w"],[" limit","w"],[":","p"],[" float","t"],[")","p"],[" ->","p"],[" float","t"],[":\n","p"],["   ","p"],[" return","w"],[" sum","w"],["(p","w"],[" *","w"],[" ","p"],["1","w"],[".","w"],["2","w"],[" for","w"],[" p","w"],[" in","w"],[" prices","w"],[" if","w"],[" p","w"],[" <","w"],[" limit","w"],[")","p"]],"JavaScript":[["function","w"],[" total","w"],["(pr","w"],["ices","w"],[",","p"],[" limit","w"],[")","p"],[" {\n","p"],[" ","p"],[" let","w"],[" sum","w"],[" =","w"],[" ","p"],["0","w"],[";\n","p"],[" ","p"],[" for","w"],[" (","p"],["const","w"],[" p","w"],[" of","w"],[" prices","w"],[")","p"],[" {\n","p"],["   ","p"],[" if","w"],[" (","p"],["p","w"],[" <","w"],[" limit","w"],[")","p"],[" sum","w"],[" +=","w"],[" p","w"],[" *","w"],[" ","p"],["1","w"],[".","w"],["2","w"],[";\n","p"],[" ","p"],[" }\n","p"],[" ","p"],[" return","w"],[" sum","w"],[";\n","p"],["}","p"]],"TypeScript":[["function","w"],[" total","w"],["(pr","w"],["ices","w"],[":","p"],[" number","t"],["[],","w"],[" limit","w"],[":","p"],[" number","t"],["):","p"],[" number","t"],[" {\n","p"],[" ","p"],[" let","w"],[" sum","w"],[" =","w"],[" ","p"],["0","w"],[";\n","p"],[" ","p"],[" for","w"],[" (","p"],["const","t"],[" p","w"],[" of","w"],[" prices","w"],[")","p"],[" {\n","p"],["   ","p"],[" if","w"],[" (","p"],["p","w"],[" <","w"],[" limit","w"],[")","p"],[" sum","w"],[" +=","w"],[" p","w"],[" *","w"],[" ","p"],["1","w"],[".","w"],["2","w"],[";\n","p"],[" ","p"],[" }\n","p"],[" ","p"],[" return","w"],[" sum","w"],[";\n","p"],["}","p"]],"C":[["double","t"],[" total","w"],["(const","t"],[" double","t"],[" *","w"],["prices","w"],[",","p"],[" size","t"],["_t","t"],[" n","w"],[",","p"],[" double","t"],[" limit","w"],[")","p"],[" {\n","p"],[" ","p"],[" double","t"],[" sum","w"],[" =","w"],[" ","p"],["0","w"],[";\n","p"],[" ","p"],[" for","w"],[" (","p"],["size","t"],["_t","t"],[" i","w"],[" =","w"],[" ","p"],["0","w"],[";","p"],[" i","w"],[" <","w"],[" n","w"],[";","p"],[" i","w"],["++)","w"],[" {\n","p"],["   ","p"],[" if","w"],[" (","p"],["prices","w"],["[i","w"],["]","w"],[" <","w"],[" limit","w"],[")","p"],[" sum","w"],[" +=","w"],[" prices","w"],["[i","w"],["]","w"],[" *","w"],[" ","p"],["1","w"],[".","w"],["2","w"],[";\n","p"],[" ","p"],[" }\n","p"],[" ","p"],[" return","w"],[" sum","w"],[";\n","p"],["}","p"]],"Symbols":[["λ","w"],[" total","w"],["(pr","w"],["ices","w"],[",","p"],[" limit","w"],[")","p"],[" =","w"],[" Σ","w"],["(","p"],["∀","w"],[" p","w"],["·20E288","w"],["·88","w"],[" prices","w"],["·20E2","w"],["·8A","w"],["·83","w"],[" p","w"],[" <","w"],[" limit","w"],[":","p"],[" p","w"],[" *","w"],[" ","p"],["1","w"],[".","w"],["2","w"],[")","p"]]},"is_prime":{"Mote":[["fn","w"],[" is","w"],["_prime","w"],["(n","w"],[")","p"],[" =","w"],[" n","w"],[" >","w"],[" ","p"],["1","w"],[" and","w"],[" all","w"],["(for","w"],[" d","w"],[" in","w"],[" range","w"],["(","p"],["2","w"],[",","p"],[" n","w"],["):","p"],[" n","w"],[" %","w"],[" d","w"],[" !=","w"],[" ","p"],["0","w"],[")","p"]],"Python":[["def","w"],[" is","w"],["_prime","w"],["(n","w"],["):\n","p"],["   ","p"],[" return","w"],[" n","w"],[" >","w"],[" ","p"],["1","w"],[" and","w"],[" all","w"],["(n","w"],[" %","w"],[" d","w"],[" !=","w"],[" ","p"],["0","w"],[" for","w"],[" d","w"],[" in","w"],[" range","w"],["(","p"],["2","w"],[",","p"],[" n","w"],["))","p"]],"Python + types":[["def","w"],[" is","w"],["_prime","w"],["(n","w"],[":","p"],[" int","t"],[")","p"],[" ->","p"],[" bool","t"],[":\n","p"],["   ","p"],[" return","w"],[" n","w"],[" >","w"],[" ","p"],["1","w"],[" and","w"],[" all","w"],["(n","w"],[" %","w"],[" d","w"],[" !=","w"],[" ","p"],["0","w"],[" for","w"],[" d","w"],[" in","w"],[" range","w"],["(","p"],["2","w"],[",","p"],[" n","w"],["))","p"]],"JavaScript":[["function","w"],[" is","w"],["_prime","w"],["(n","w"],[")","p"],[" {\n","p"],[" ","p"],[" for","w"],[" (","p"],["let","w"],[" d","w"],[" =","w"],[" ","p"],["2","w"],[";","p"],[" d","w"],[" <","w"],[" n","w"],[";","p"],[" d","w"],["++)","w"],[" {\n","p"],["   ","p"],[" if","w"],[" (","p"],["n","w"],[" %","w"],[" d","w"],[" ===","w"],[" ","p"],["0","w"],[")","p"],[" return","w"],[" false","w"],[";\n","p"],[" ","p"],[" }\n","p"],[" ","p"],[" return","w"],[" n","w"],[" >","w"],[" ","p"],["1","w"],[";\n","p"],["}","p"]],"TypeScript":[["function","w"],[" is","w"],["_prime","w"],["(n","w"],[":","p"],[" number","t"],["):","p"],[" boolean","t"],[" {\n","p"],[" ","p"],[" for","w"],[" (","p"],["let","w"],[" d","w"],[" =","w"],[" ","p"],["2","w"],[";","p"],[" d","w"],[" <","w"],[" n","w"],[";","p"],[" d","w"],["++)","w"],[" {\n","p"],["   ","p"],[" if","w"],[" (","p"],["n","w"],[" %","w"],[" d","w"],[" ===","w"],[" ","p"],["0","w"],[")","p"],[" return","w"],[" false","w"],[";\n","p"],[" ","p"],[" }\n","p"],[" ","p"],[" return","w"],[" n","w"],[" >","w"],[" ","p"],["1","w"],[";\n","p"],["}","p"]],"C":[["bool","t"],[" is","w"],["_prime","w"],["(int","t"],["64","t"],["_t","t"],[" n","w"],[")","p"],[" {\n","p"],[" ","p"],[" for","w"],[" (","p"],["int","t"],["64","t"],["_t","t"],[" d","w"],[" =","w"],[" ","p"],["2","w"],[";","p"],[" d","w"],[" <","w"],[" n","w"],[";","p"],[" d","w"],["++)","w"],[" {\n","p"],["   ","p"],[" if","w"],[" (","p"],["n","w"],[" %","w"],[" d","w"],[" ==","w"],[" ","p"],["0","w"],[")","p"],[" return","w"],[" false","w"],[";\n","p"],[" ","p"],[" }\n","p"],[" ","p"],[" return","w"],[" n","w"],[" >","w"],[" ","p"],["1","w"],[";\n","p"],["}","p"]],"Symbols":[["λ","w"],[" is","w"],["_prime","w"],["(n","w"],[")","p"],[" =","w"],[" n","w"],[" >","w"],[" ","p"],["1","w"],["·20E288","w"],["·A7","w"],["·20E28B","w"],["·80","w"],["(","p"],["∀","w"],[" d","w"],["·20E288","w"],["·88","w"],[" ","p"],["ι","w"],["(","p"],["2","w"],[",","p"],[" n","w"],["):","p"],[" n","w"],[" %","w"],[" d","w"],[" !=","w"],[" ","p"],["0","w"],[")","p"]]},"variance":{"Mote":[["fn","w"],[" variance","w"],["(xs","w"],[")","p"],[" =\n","w"],[" ","p"],[" let","w"],[" m","w"],[" =","w"],[" mean","w"],["(xs","w"],[")\n","p"],[" ","p"],[" mean","w"],["([","w"],["for","w"],[" x","w"],[" in","w"],[" xs","w"],[":","p"],[" (","p"],["x","w"],[" -","w"],[" m","w"],[")","p"],[" **","w"],[" ","p"],["2","w"],["])","w"]],"Python":[["def","w"],[" variance","w"],["(xs","w"],["):\n","p"],["   ","p"],[" m","w"],[" =","w"],[" sum","w"],["(xs","w"],[")","p"],[" /","w"],[" len","w"],["(xs","w"],[")\n","p"],["   ","p"],[" return","w"],[" sum","w"],["((","p"],["x","w"],[" -","w"],[" m","w"],[")","p"],[" **","w"],[" ","p"],["2","w"],[" for","w"],[" x","w"],[" in","w"],[" xs","w"],[")","p"],[" /","w"],[" len","w"],["(xs","w"],[")","p"]],"Python + types":[["def","w"],[" variance","w"],["(xs","w"],[":","p"],[" list","t"],["[","w"],["float","t"],["])","w"],[" ->","p"],[" float","t"],[":\n","p"],["   ","p"],[" m","w"],[" =","w"],[" sum","w"],["(xs","w"],[")","p"],[" /","w"],[" len","w"],["(xs","w"],[")\n","p"],["   ","p"],[" return","w"],[" sum","w"],["((","p"],["x","w"],[" -","w"],[" m","w"],[")","p"],[" **","w"],[" ","p"],["2","w"],[" for","w"],[" x","w"],[" in","w"],[" xs","w"],[")","p"],[" /","w"],[" len","w"],["(xs","w"],[")","p"]],"JavaScript":[["function","w"],[" variance","w"],["(xs","w"],[")","p"],[" {\n","p"],[" ","p"],[" let","w"],[" sum","w"],[" =","w"],[" ","p"],["0","w"],[";\n","p"],[" ","p"],[" for","w"],[" (","p"],["const","w"],[" x","w"],[" of","w"],[" xs","w"],[")","p"],[" sum","w"],[" +=","w"],[" x","w"],[";\n","p"],[" ","p"],[" const","w"],[" m","w"],[" =","w"],[" sum","w"],[" /","w"],[" xs","w"],[".length","w"],[";\n","p"],[" ","p"],[" let","w"],[" total","w"],[" =","w"],[" ","p"],["0","w"],[";\n","p"],[" ","p"],[" for","w"],[" (","p"],["const","w"],[" x","w"],[" of","w"],[" xs","w"],[")","p"],[" total","w"],[" +=","w"],[" (","p"],["x","w"],[" -","w"],[" m","w"],[")","p"],[" **","w"],[" ","p"],["2","w"],[";\n","p"],[" ","p"],[" return","w"],[" total","w"],[" /","w"],[" xs","w"],[".length","w"],[";\n","p"],["}","p"]],"TypeScript":[["function","w"],[" variance","w"],["(xs","w"],[":","p"],[" number","t"],["[]):","w"],[" number","t"],[" {\n","p"],[" ","p"],[" let","w"],[" sum","w"],[" =","w"],[" ","p"],["0","w"],[";\n","p"],[" ","p"],[" for","w"],[" (","p"],["const","t"],[" x","w"],[" of","w"],[" xs","w"],[")","p"],[" sum","w"],[" +=","w"],[" x","w"],[";\n","p"],[" ","p"],[" const","t"],[" m","w"],[" =","w"],[" sum","w"],[" /","w"],[" xs","w"],[".length","w"],[";\n","p"],[" ","p"],[" let","w"],[" total","w"],[" =","w"],[" ","p"],["0","w"],[";\n","p"],[" ","p"],[" for","w"],[" (","p"],["const","t"],[" x","w"],[" of","w"],[" xs","w"],[")","p"],[" total","w"],[" +=","w"],[" (","p"],["x","w"],[" -","w"],[" m","w"],[")","p"],[" **","w"],[" ","p"],["2","w"],[";\n","p"],[" ","p"],[" return","w"],[" total","w"],[" /","w"],[" xs","w"],[".length","w"],[";\n","p"],["}","p"]],"C":[["double","t"],[" variance","w"],["(const","t"],[" double","t"],[" *","w"],["xs","w"],[",","p"],[" size","t"],["_t","t"],[" n","w"],[")","p"],[" {\n","p"],[" ","p"],[" double","t"],[" sum","w"],[" =","w"],[" ","p"],["0","w"],[";\n","p"],[" ","p"],[" for","w"],[" (","p"],["size","t"],["_t","t"],[" i","w"],[" =","w"],[" ","p"],["0","w"],[";","p"],[" i","w"],[" <","w"],[" n","w"],[";","p"],[" i","w"],["++)","w"],[" sum","w"],[" +=","w"],[" xs","w"],["[i","w"],["];\n","w"],[" ","p"],[" double","t"],[" m","w"],[" =","w"],[" sum","w"],[" /","w"],[" n","w"],[";\n","p"],[" ","p"],[" double","t"],[" total","w"],[" =","w"],[" ","p"],["0","w"],[";\n","p"],[" ","p"],[" for","w"],[" (","p"],["size","t"],["_t","t"],[" i","w"],[" =","w"],[" ","p"],["0","w"],[";","p"],[" i","w"],[" <","w"],[" n","w"],[";","p"],[" i","w"],["++)","w"],[" total","w"],[" +=","w"],[" (","p"],["xs","w"],["[i","w"],["]","w"],[" -","w"],[" m","w"],[")","p"],[" *","w"],[" (","p"],["xs","w"],["[i","w"],["]","w"],[" -","w"],[" m","w"],[");\n","p"],[" ","p"],[" return","w"],[" total","w"],[" /","w"],[" n","w"],[";\n","p"],["}","p"]],"Symbols":[["λ","w"],[" variance","w"],["(xs","w"],[")","p"],[" =\n","w"],[" ","p"],["·20E289","w"],["·94","w"],[" m","w"],[" =","w"],[" mean","w"],["(xs","w"],[")\n","p"],[" ","p"],[" mean","w"],["([","w"],["∀","w"],[" x","w"],["·20E288","w"],["·88","w"],[" xs","w"],[":","p"],[" (","p"],["x","w"],[" -","w"],[" m","w"],[")","p"],[" **","w"],[" ","p"],["2","w"],["])","w"]]}};
    const SPELL = {"opt":[["fn","function","λ"],["for","∀","foreach"],["in","∈","<-"],["if","⊃","where"],["*","×","times"],["short","plain","long"]],"names":{"short":["t","a","b","x"],"plain":["total","prices","limit","p"],"long":["calculate_total_price","list_of_item_prices","maximum_price_limit","current_price"]},"tab":[24,25,39,24,25,39,24,25,39,26,27,41,26,27,41,26,27,41,24,25,39,24,25,39,24,25,39,25,26,40,25,26,40,25,26,40,27,28,42,27,28,42,27,28,42,25,26,40,25,26,40,25,26,40,24,25,39,24,25,39,24,25,39,26,27,41,26,27,41,26,27,41,24,25,39,24,25,39,24,25,39,25,26,40,25,26,40,25,26,40,27,28,42,27,28,42,27,28,42,25,26,40,25,26,40,25,26,40,26,27,41,26,27,41,26,27,41,28,29,43,28,29,43,28,29,43,26,27,41,26,27,41,26,27,41,25,26,40,25,26,40,25,26,40,27,28,42,27,28,42,27,28,42,25,26,40,25,26,40,25,26,40,26,27,41,26,27,41,26,27,41,28,29,43,28,29,43,28,29,43,26,27,41,26,27,41,26,27,41,27,28,42,27,28,42,27,28,42,29,30,44,29,30,44,29,30,44,27,28,42,27,28,42,27,28,42,26,27,41,26,27,41,26,27,41,28,29,43,28,29,43,28,29,43,26,27,41,26,27,41,26,27,41,24,25,39,24,25,39,24,25,39,26,27,41,26,27,41,26,27,41,24,25,39,24,25,39,24,25,39,25,26,40,25,26,40,25,26,40,27,28,42,27,28,42,27,28,42,25,26,40,25,26,40,25,26,40,24,25,39,24,25,39,24,25,39,26,27,41,26,27,41,26,27,41,24,25,39,24,25,39,24,25,39,25,26,40,25,26,40,25,26,40,27,28,42,27,28,42,27,28,42,25,26,40,25,26,40,25,26,40,26,27,41,26,27,41,26,27,41,28,29,43,28,29,43,28,29,43,26,27,41,26,27,41,26,27,41,25,26,40,25,26,40,25,26,40,27,28,42,27,28,42,27,28,42,25,26,40,25,26,40,25,26,40,26,27,41,26,27,41,26,27,41,28,29,43,28,29,43,28,29,43,26,27,41,26,27,41,26,27,41,27,28,42,27,28,42,27,28,42,29,30,44,29,30,44,29,30,44,27,28,42,27,28,42,27,28,42,26,27,41,26,27,41,26,27,41,28,29,43,28,29,43,28,29,43,26,27,41,26,27,41,26,27,41,24,25,39,24,25,39,24,25,39,26,27,41,26,27,41,26,27,41,24,25,39,24,25,39,24,25,39,25,26,40,25,26,40,25,26,40,27,28,42,27,28,42,27,28,42,25,26,40,25,26,40,25,26,40,24,25,39,24,25,39,24,25,39,26,27,41,26,27,41,26,27,41,24,25,39,24,25,39,24,25,39,25,26,40,25,26,40,25,26,40,27,28,42,27,28,42,27,28,42,25,26,40,25,26,40,25,26,40,26,27,41,26,27,41,26,27,41,28,29,43,28,29,43,28,29,43,26,27,41,26,27,41,26,27,41,25,26,40,25,26,40,25,26,40,27,28,42,27,28,42,27,28,42,25,26,40,25,26,40,25,26,40,26,27,41,26,27,41,26,27,41,28,29,43,28,29,43,28,29,43,26,27,41,26,27,41,26,27,41,27,28,42,27,28,42,27,28,42,29,30,44,29,30,44,29,30,44,27,28,42,27,28,42,27,28,42,26,27,41,26,27,41,26,27,41,28,29,43,28,29,43,28,29,43,26,27,41,26,27,41,26,27,41]};
    const REPAIR = [{"name":"What it reads","short":"code to read","options":[["the whole file",435],["the function, and names of the rest",125],["just the function",52]]},{"name":"What the error says","short":"error","options":[["a stack trace (Python)",199,"Traceback (most recent call last):\n  File \"shop.py\", line 10, in <module>\n    print(bill([10, 50], 0))\n          ~~~~^^^^^^^^^^^^^\n  File \"shop.py\", line 9, in bill\n    return total(prices, percent) + delivery(sum(prices))\n           ~~~~~^^^^^^^^^^^^^^^^^\n  File \"shop.py\", line 6, in total\n    return sum(net(p, percent) + tax(net(p, percent)) for p in prices)\n  File \"shop.py\", line 6, in <genexpr>\n    return sum(net(p, percent) + tax(net(p, percent)) for p in prices)\n               ~~~^^^^^^^^^^^^\n  File \"shop.py\", line 3, in net\n    return price - price * percen / 100\n                           ^^^^^^\nNameError: name 'percen' is not defined. Did you mean: 'percent'?"],["one sentence with a fix",32,"{\"line\": 4, \"what\": \"no name percen\", \"near\": \"percen\", \"fix\": \"did you mean percent?\"}"],["only that it failed",5,"the program does not compile"]]},{"name":"What it writes back","short":"answer","options":[["the whole file",435],["the whole function",51],["one named change",6]]}];
    const RUNS = [["30 tasks I looked at while changing Mote"], ["Python", 28, 0, 2], ["first Mote", 11, 0, 19], ["changed Mote", 13, 0, 17], ["20 new tasks"], ["Python", 18, 0, 2], ["first Mote", 8, 0, 12], ["changed Mote", 9, 2, 9], ["changed Mote + mask", 10, 3, 7], ["changed Mote, with signs", 4, 1, 15]];
    const DESIGN = {"signs": {"ok": 0.2, "tokens": 1.13, "rules": 291}, "my first idea": {"ok": 0.4, "tokens": 1.0, "rules": 244}, "what the model reaches for": {"ok": 0.45, "tokens": 1.0, "rules": 225}, "Python": {"ok": 0.9, "tokens": 1.06, "rules": 0}, "types": 1.24, "top": 3983};
    const SPEED = {"python": 90, "mote": 6.4};
    const T = { w: "#257de0", t: "#e8710a", p: "#8a8f98", read: "#8b5cf6", ok: "#0f9d76", bad: "#e5383b" }, KIND = { w: "what to do", t: "types", p: "punctuation and layout" };
    const big = { "font-weight": 700, "font-size": 15 }, small = { "font-size": 12, opacity: .8 }, right = { "text-anchor": "end" };
    const rect = (x, y, w, h, fill, more = {}) => make("rect", { x, y, width: Math.max(0, w), height: h, rx: 3, fill, ...more });
    const group = n => Math.round(n).toLocaleString("en-US"), axis = (x1, x2, y) => make("line", { x1, x2, y1: y, y2: y, stroke: T.p, "stroke-width": 1 });
    const card = (el, w, ht, ...top) => { const root = h("div", "bd"), svg = make("svg", { viewBox: `0 0 ${w} ${ht}`, width: "100%" }), say = h("div", "say"); root.append(...top, svg, say); el.append(root); return [svg, say, root]; };
    const views = {};

    // 1. Where the tokens go
    views.chips = ({ el }) => {
      let task = "total", lang = "C"; const TITLE = { total: "add up cheap prices, with tax", is_prime: "is n a prime?", variance: "how spread out are the numbers?" }, langs = Object.keys(CHIPS.total);
      const [b1, s1] = pick(Object.values(TITLE), v => { task = Object.keys(TITLE).find(k => TITLE[k] === v); draw(); }), [b2, s2] = pick(langs, v => { lang = v; draw(); }), code = h("div", "chips"), [svg, say] = card(el, 720, 225, b1, b2, code);
      function draw() {
        s1(TITLE[task]); s2(lang); code.replaceChildren(); for (const [t, k] of CHIPS[task][lang]) { const parts = t.split("\n"), c = h("span", "chip " + k, parts[0].replace(/ /g, "\u00a0") + (parts.length > 1 ? "↵" : "")); code.append(c); if (parts.length > 1) { code.append(h("br")); if (parts.at(-1)) code.append(h("span", "chip " + k, parts.at(-1).replace(/ /g, "\u00a0"))); } }
        svg.replaceChildren(); const top = Math.max(...langs.map(l => CHIPS[task][l].length)); langs.forEach((l, i) => { const y = 8 + 27 * i, n = { w: 0, t: 0, p: 0 }; CHIPS[task][l].forEach(c => n[c[1]]++); let x = 130; svg.append(words(120, y + 15, l, { ...right, "font-weight": l === lang ? 800 : 400 })); for (const k of "wtp") { svg.append(rect(x, y, 500 * n[k] / top - 2, 20, T[k], { "fill-opacity": l === lang ? 1 : .5 })); x += 500 * n[k] / top; } svg.append(words(x + 6, y + 15, CHIPS[task][l].length)); });
        let x = 130; for (const k of "wtp") { svg.append(rect(x, 205, 13, 13, T[k]), words(x + 18, 216, KIND[k], { "font-size": 13 })); x += 40 + 7.4 * KIND[k].length; }
        const mine = CHIPS[task][lang], m = CHIPS[task].Mote.length; say.textContent = `${lang}: ${mine.length} tokens, ${mine.filter(c => c[1] !== "w").length} of them for types, punctuation and layout.` + (lang === "Symbols" ? " Chips such as ·E288 are pieces of a sign: a rare sign costs two or three tokens." : lang === "Mote" ? "" : ` Mote says the same in ${m}.`);
      }
      draw();
    };

    // 1b. Every turn reads the whole past again
    views.turns = ({ el }) => {
      let L = 400, n = 12, cached = false; const [k1, s1] = knob("tokens written per turn ", 100, 1000, 50, () => L, v => { L = v; draw(); }), [k2, s2] = knob("turns ", 1, 30, 1, () => n, v => { n = v; draw(); }), [b, s3] = pick(["read at full price", "read from the cache (a tenth)"], v => { cached = v.includes("cache"); draw(); }), [svg, say] = card(el, 720, 250, box(k1, k2), b);
      function draw() {
        s1(); s2(); s3(cached ? "read from the cache (a tenth)" : "read at full price"); svg.replaceChildren(); const r = cached ? .1 : 1, top = 1.05 * (5 * L + (n - 1) * L), W = Math.min(40, 640 / n), H = v => 200 * v / top; let read = 0;
        for (let t = 0; t < n; t++) { const a = H(5 * L), q = H(r * t * L); read += r * t * L; svg.append(rect(50 + W * t, 220 - a, W - 3, a, T.w), rect(50 + W * t, 220 - a - q - 1, W - 3, q, T.read)); } svg.append(axis(50, 50 + W * n, 220), words(50, 240, "turn 1", small), words(50 + W * n, 240, `turn ${n}`, { ...small, ...right }));
        svg.append(rect(480, 4, 13, 13, T.read), words(498, 15, "reading the past", { "font-size": 13 }), rect(600, 4, 13, 13, T.w), words(618, 15, "writing", { "font-size": 13 }));
        const w = 5 * L * n; say.textContent = `Written: ${group(L * n)} tokens. Read again: ${group(L * n * (n - 1) / 2)} tokens. With writing at 5 times the price of reading, ${pct(read / (read + w))} of the bill is for reading.`;
      }
      draw();
    };

    // 2. Choose the spelling
    views.spell = ({ el }) => {
      const { opt, names, tab } = SPELL, c = [2, 1, 1, 1, 1, 1], label = ["function", "loop", "from", "filter", "times", "names"], rows = h("div", "spell"), marks = [];
      opt.forEach((o, k) => { const [bar, s] = pick(o, v => { c[k] = o.indexOf(v); draw(); }); bar.prepend(h("b", "", label[k] + " ")); marks.push(s); rows.append(bar); }); const code = h("div", "chips line"), [svg, say] = card(el, 720, 105, rows, code), order = tab.toSorted((a, b) => a - b);
      function draw() {
        marks.forEach((s, k) => s(opt[k][c[k]])); const w = opt.map((o, k) => o[c[k]]), n = names[w[5]], text = `${w[0]} ${n[0]}(${n[1]}, ${n[2]}) = sum(${w[1]} ${n[3]} ${w[2]} ${n[1]} ${w[3]} ${n[3]} < ${n[2]}: ${n[3]} ${w[4]} 1.2)`, now = tab[c.reduce((a, b) => 3 * a + b, 0)]; code.textContent = text; svg.replaceChildren();
        const lo = order[0], hi = order.at(-1), X = v => 40 + 640 * (v - lo + .5) / (hi - lo + 1), H = {}; tab.forEach(v => { H[v] = (H[v] || 0) + 1; }); const top = Math.max(...Object.values(H)); for (const v in H) svg.append(rect(X(+v) - 12, 75 - 60 * H[v] / top, 24, 60 * H[v] / top, +v === now ? T.t : T.p, { "fill-opacity": +v === now ? 1 : .35 }), words(X(+v), 92, v, { ...mid, "font-size": 12, "font-weight": +v === now ? 800 : 400 }));
        say.textContent = `${now} tokens, ${[...text].length} characters. ` + (now === lo ? "No spelling here is cheaper." : `The cheapest of all 729 spellings needs ${lo}. Fewer characters is not the same as fewer tokens.`);
      }
      draw();
    };

    // 2b. What a small model really did
    views.measured = ({ el }) => {
      let y = 0; const [svg, say] = card(el, 720, 24 * RUNS.length + 30 * RUNS.filter(r => r.length === 1).length + 4);
      for (const [name, ok, wrong, error] of RUNS) { if (ok === undefined) { y += 22; svg.append(words(20, y, name, { "font-weight": 700, "font-size": 14 })); y += 10; continue; } const n = ok + wrong + error, S = 13; svg.append(words(235, y + 15, name, right)); for (let k = 0; k < n; k++) svg.append(rect(245 + S * k, y + 2, S - 2.5, 16, k < ok ? T.ok : k < ok + wrong ? T.t : T.bad, { "fill-opacity": k < ok ? 1 : .55 })); svg.append(words(255 + S * n, y + 15, `${ok} of ${n}`, { "font-weight": 700 })); y += 26; }
      svg.setAttribute("viewBox", `0 0 720 ${y + 6}`); say.textContent = "Green: right. Orange: it compiles, but the answer is wrong. Red: it doesn't compile.";
    };

    // 2c. Short but strange, or longer but familiar?
    views.retry = ({ el }) => {
      let save = 30, p = .4, D = 300, many = 5; const P = .87, L = 100, [k1, s1] = knob("tokens saved ", 0, 60, 5, () => save, v => { save = v; draw(); }, v => v + "%"), [k2, s2] = knob("it works on the first try ", .05, 1, .05, () => p, v => { p = v; draw(); }, pct), [k3, s3] = knob("rules to read first ", 0, 1500, 50, () => D, v => { D = v; draw(); }), [k4, s4] = knob("programs per session ", 1, 50, 1, () => many, v => { many = v; draw(); }), [svg, say] = card(el, 720, 255, box(k1, k2, k3, k4));
      function draw() {
        s1(); s2(); s3(); s4(); svg.replaceChildren(); const old = 5 * L / P, base = 5 * L * (1 - save / 100), cost = q => D / many + base / q, X = q => 60 + 620 * q, top = Math.max(1200, Math.min(2500, cost(p) * 1.15)), Y = v => 215 - 195 * Math.min(v, top) / top, even = base / (old - D / many), wins = cost(p) < old;
        const pts = []; for (let q = .02; q <= 1.001; q += .01) if (cost(q) <= top) pts.push([X(q), Y(cost(q))]);
        if (even > 0 && even <= 1) svg.append(rect(X(even), 20, X(1) - X(even), 195, T.ok, { "fill-opacity": .12 }), words((X(even) + X(1)) / 2, 36, "new one wins", { ...mid, ...small }));
        svg.append(axis(60, 680, 215), line([[60, Y(old)], [680, Y(old)]], T.w, 2.5), line(pts, T.t, 3), make("circle", { cx: X(p), cy: Y(cost(p)), r: 7, fill: T.t }), words(64, Y(old) - 7, `familiar language: ${group(old)}`, { fill: T.w, "font-size": 13 }));
        [0, .25, .5, .75, 1].forEach(q => svg.append(words(X(q), 232, pct(q), { ...mid, "font-size": 12 }))); svg.append(words(370, 250, "chance that a try in the new language works", { ...mid, ...small }));
        say.textContent = `New language: ${group(cost(p))} per working program, familiar: ${group(old)}. ` + (even > 0 && even <= 1 ? `The new one needs at least ${pct(even)} working tries to win.` : "With these rules to read, the new one can't win.") + (wins ? " It does." : "");
      }
      draw();
    };

    // 3. Only valid next steps (the checking happens in Python)
    views.maker = ({ el, model }) => {
      const [bar, s1] = pick(["no help", "grammar", "grammar + names + types"], v => { model.set("level", v); model.save_changes(); draw(); }), code = h("pre", "made"), keys = h("div", "keys"), tools = h("div", "bar"), [svg, say] = card(el, 720, 8, bar, code, keys, tools);
      const put = t => { model.set("text", t); model.save_changes(); draw(); }; tools.append(button("undo", () => put(model.get("text").slice(0, -1))), button("start again", () => put([]))); svg.remove();
      function draw() {
        const text = model.get("text"), level = model.get("level"), ok = model.get("allowed"), state = model.get("state"), pieces = model.get("pieces"); s1(level); code.textContent = "fn total(prices, limit) = " + text.join("") + "▌"; keys.replaceChildren(); let open = 0;
        pieces.forEach((p, i) => { const on = level === "no help" || ok[i]; open += !!on; const b = button(p.trim() || p, () => put([...text, p])); b.disabled = !on; b.className = "key"; keys.append(b); });
        if (state === "done") { const D = model.get("data"); say.textContent = "It compiles…"; work("checks", D).then(r => { if (model.get("text").length === text.length) say.textContent = !r.failed && r.done[0].ok ? "It compiles, and total([10, 50, 200], 100) is 72. Right!" : `It compiles, but total([10, 50, 200], 100) should be 72${r.failed || r.done[0].why ? "" : `, not ${r.done[0].got.slice(0, 12)}`}. No grammar or type rule can notice that.`; }); } else say.textContent = !open && !state ? "Dead end: nothing fits here. Undo a step." : state ? `Broken: ${state}. No next piece can save this.` : open === 1 ? "Only one piece fits. The computer can fill it in without asking the model." : `${open} of ${pieces.length} pieces can come next.`;
      }
      model.on("change:allowed", draw); model.on("change:state", draw); draw();
    };

    // 3b. Small slips add up
    views.slips = ({ el }) => {
      let e = .01, n = 60, cut = .75; const [k1, s1] = knob("chance of a slip per token ", .001, .05, .001, () => e, v => { e = v; draw(); }, v => (100 * v).toFixed(1) + "%"), [k2, s2] = knob("tokens in the program ", 10, 300, 10, () => n, v => { n = v; draw(); }), [k3, s3] = knob("slips blocked by a mask ", 0, 1, .05, () => cut, v => { cut = v; draw(); }, pct), [svg, say] = card(el, 720, 235, box(k1, k2, k3));
      function draw() {
        s1(); s2(); s3(); svg.replaceChildren(); const X = v => 55 + 630 * v / 300, Y = v => 200 - 185 * v, f = q => { const o = []; for (let k = 0; k <= 300; k += 5) o.push([X(k), Y((1 - q) ** k)]); return o; }, a = (1 - e) ** n, b = (1 - e * (1 - cut)) ** n;
        svg.append(axis(55, 685, 200), line(f(e), T.bad, 3), line(f(e * (1 - cut)), T.ok, 3), make("circle", { cx: X(n), cy: Y(a), r: 6, fill: T.bad }), make("circle", { cx: X(n), cy: Y(b), r: 6, fill: T.ok })); [0, 100, 200, 300].forEach(v => svg.append(words(X(v), 217, v, { ...mid, "font-size": 12 }))); [0, .5, 1].forEach(v => svg.append(words(48, Y(v) + 4, pct(v), { ...right, "font-size": 12 }))); svg.append(words(370, 233, "tokens in the program", { ...mid, ...small }));
        say.textContent = `Without a mask ${pct(a)} of the programs have no slip, with it ${pct(b)}.`;
      }
      draw();
    };

    // 4. Three lists or one loop
    views.fuse = ({ el }) => {
      const X = [10, 120, 50, 200, 30, 80], keep = X.map(v => v < 100); let one = false, step = 9; const [b, s1] = pick(["a list after every step", "one loop"], v => { one = v[0] === "o"; step = 0; draw(); }), [k, s2, input] = knob("moment ", 0, 18, 1, () => step, v => { step = v; draw(); }), [svg, say] = card(el, 720, 225, b, box(k));
      function draw() {
        s1(one ? "one loop" : "a list after every step"); s2(); svg.replaceChildren(); const near = X.filter(v => v < 100), rows = ["prices", "p < 100", "p * 1.2", "sum"], cell = (i, r, v, on, col) => svg.append(rect(150 + 85 * i, 12 + 50 * r, 74, 34, col, { "fill-opacity": on ? .9 : .13 }), ...(on ? [make("text", { x: 187 + 85 * i, y: 34 + 50 * r, class: "tag", "text-anchor": "middle" }, v)] : [])); rows.forEach((t, r) => svg.append(words(138, 34 + 50 * r, t, right))); X.forEach((v, i) => cell(i, 0, v, true, T.p));
        let total = 0, room = 0, reads = 0;
        if (one) { const at = Math.floor(step / 3), ph = step % 3; for (let i = 0; i < 6; i++) { const seen = i < at; if (seen && keep[i]) total += X[i] * 1.2; if (i === at && step < 18) { svg.append(rect(147 + 85 * i, 8, 80, 192, "none", { stroke: T.t, "stroke-width": 2.5 })); if (ph > 0) cell(i, 1, keep[i] ? X[i] : "no", true, keep[i] ? T.w : T.p); if (ph > 1 && keep[i]) { cell(i, 2, X[i] * 1.2, true, T.w); } } } room = 0; reads = Math.min(6, at + (step < 18 ? 1 : 0)); }
        else { const a = Math.min(6, step), c = Math.min(4, Math.max(0, step - 6)), d = Math.min(4, Math.max(0, step - 11)); let j = 0; for (let i = 0; i < 4; i++) { cell(i, 1, near[i], X.slice(0, a).filter(v => v < 100).length > i, T.w); cell(i, 2, near[i] * 1.2, i < c, T.w); } j = X.slice(0, a).filter(v => v < 100).length; for (let i = 0; i < d; i++) total += near[i] * 1.2; room = j + c; reads = a + c + d; }
        svg.append(rect(150, 162, 160, 34, T.ok, { "fill-opacity": .9 }), make("text", { x: 230, y: 184, class: "tag", "text-anchor": "middle" }, String(+total.toFixed(1)))); say.textContent = `Numbers read from memory so far: ${reads}. Extra memory for lists: ${room} places.` + (step >= (one ? 18 : 15) ? " Same answer: 204." : "");
      }
      draw();
    };

    // Running a compiled program in a worker, so that an endless loop can be stopped
    const JOB = `Error.stackTraceLimit = 0; const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)), open = s => new WebAssembly.Instance(new WebAssembly.Module(bytes(s))).exports;
    const near = (a, b) => Math.abs(Number(a) - Number(b)) <= 1e-9 * (1 + Math.abs(Number(b)));
    const why = (x, e) => x instanceof RangeError ? "too many calls inside calls" : e.line.value > 0 ? "a rule is broken in line " + e.line.value : "an impossible step, such as a missing item or dividing by 0";
    const jobs = {
      checks({ wasm, checks }) { return checks.map(({ line, names: [a, b] }) => { const e = open(wasm); try { const x = e[a](), y = b ? e[b]() : 1; return { line, ok: near(x, y), got: String(x), want: b ? String(y) : "True" }; } catch (x) { return { line, ok: false, why: why(x, e) }; } }); },
      race({ both, fn }) {
        const run = (wasm, n, budget) => { const e = open(wasm), args = []; let at = 8; const spots = fn.params.map(([, t]) => { if (t[0] !== "[") return null; const p = at; at += 8 + 8 * n; return p; }); const more = Math.ceil(at / 65536) + 1 - e.memory.buffer.byteLength / 65536; if (more > 0) e.memory.grow(more);
          fn.params.forEach(([, t], k) => { if (spots[k] === null) return args.push(t === "int" ? 100n : t === "bool" ? 1 : 100); new BigInt64Array(e.memory.buffer, spots[k], 1)[0] = BigInt(n); let s = 7; const whole = t === "[int]", x = new (whole ? BigInt64Array : Float64Array)(e.memory.buffer, spots[k] + 8, n); for (let i = 0; i < n; i++) { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; const v = (s >>> 8) % 20000 / 100; x[i] = whole ? BigInt(Math.round(v)) : v; } args.push(spots[k]); });
          let best = 1e9, r; const t0 = performance.now(); do { e.free.value = at; const t = performance.now(); r = e[fn.name](...args); best = Math.min(best, performance.now() - t); } while (performance.now() - t0 < budget); return [best, String(r)]; };
        let n = 1000; while (n < 1e6 && run(both[1], n, 0)[0] < 1.5) n *= 10; return { n, times: both.map(w => run(w, n, 250)) };
      },
      hunt({ wasm, fn, tries, top, promise, seed }) {
        const e = open(wasm); let s = seed; const rnd = () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }, pickInt = () => top > 1e9 ? BigInt(Math.floor(rnd() * 4294967296)) * 2147483648n + BigInt(Math.floor(rnd() * 2147483648)) : BigInt(Math.floor(rnd() * (top + 1)));
        const breaks = a => { try { e.line.value = -1; e[fn.name](...a); return "ok"; } catch (x) { return promise.includes(e.line.value) ? "bug" : "skip"; } }; let bugs = 0, skip = 0, first = null, at = 0, dots = "";
        const t0 = performance.now(); let did = 0; for (let k = 1; k <= tries; k++) { if (k % 1000 === 0 && performance.now() - t0 > 3000) break; did = k; const a = fn.params.map(pickInt), v = breaks(a); if (k <= 600) dots += v[0]; if (v === "skip") skip++; if (v === "bug") { bugs++; if (!first) { first = a; at = k; } } }
        let small = first; for (let go = !!first, round = 0; go && round < 30; round++) { go = false; for (let i = 0; i < small.length; i++) for (let d = small[i]; d > 0n;) { const b = small.with(i, small[i] - d); if (d <= small[i] && breaks(b) === "bug") { small = b; go = true; } else d /= 2n; } }
        return { did, bugs, skip, at, dots, first: first && first.map(String), small: small && small.map(String) };
      } };
    onmessage = ({ data: [job, input] }) => { try { postMessage({ done: jobs[job](input) }); } catch (x) { postMessage({ failed: String(x.message || x) }); } };`;
    const work = (job, input, ms = 4000) => new Promise(done => { const url = URL.createObjectURL(new Blob([JOB], { type: "text/javascript" })), w = new Worker(url), stop = r => { clearTimeout(t); w.terminate(); URL.revokeObjectURL(url); done(r); }, t = setTimeout(() => stop({ failed: "stopped: it was still running after " + ms / 1000 + " seconds" }), ms); w.onmessage = q => stop(q.data); w.onerror = q => stop({ failed: q.message }); w.postMessage([job, input]); });

    // 4b. The live bench
    views.bench = ({ el, model }) => {
      const D = model.get("data"), root = h("div", "bd"), list = h("div", "say"), svg = make("svg", { viewBox: "0 0 720 100", width: "100%" }), say = h("div", "say"); root.append(list); el.append(root);
      if (D.problem) { const p = D.problem; list.append(h("div", "err", `✗ line ${p.line}: ${p.what}` + (p.near ? ` (near ${p.near})` : "") + (p.fix ? ` → ${p.fix}` : ""))); return; }
      list.textContent = "Running the checks…"; work("checks", { wasm: D.wasm, checks: D.checks }).then(async r => {
        list.replaceChildren(); if (r.failed) return list.append(h("div", "err", "✗ " + r.failed)); if (!r.done.length) list.append(h("div", "", "No checks. Without a check, Mote doesn't know the types, so it makes no code."));
        r.done.forEach(c => list.append(h("div", c.ok ? "good" : "err", (c.ok ? "✓" : "✗") + ` line ${c.line}` + (D.hide ? " (hidden test)" : "") + (c.ok ? "" : c.why ? `: ${c.why}` : `: got ${c.got.slice(0, 18)}, expected ${c.want.slice(0, 18)}`)))); if (!D.fn || r.done.some(c => !c.ok)) return;
        root.append(svg, say); say.textContent = "Racing…"; const q = await work("race", { both: D.both, fn: D.fn }, 8000); if (q.failed) { say.textContent = "The race was " + q.failed + "."; return; } const [a, b] = q.done.times, top = Math.max(a[0], b[0]) || 1;
        [["one loop", a[0], T.ok], ["a list per step", b[0], T.p]].forEach(([t, v, col], i) => svg.append(words(130, 32 + 36 * i, t, right), rect(140, 16 + 36 * i, 440 * v / top, 24, col), words(148 + 440 * v / top, 33 + 36 * i, v < .1 ? `${(1000 * v).toFixed(1)} µs` : `${v.toFixed(2)} ms`)));
        say.textContent = D.lists[1] === 0 ? `${D.fn.name} on lists of ${group(q.done.n)} numbers. It never builds an extra list, so both versions are the same code.` : `${D.fn.name} on lists of ${group(q.done.n)} numbers, on your computer. ${D.lists[1] - D.lists[0]} extra list${D.lists[1] - D.lists[0] === 1 ? "" : "s"} avoided.`;
      });
    };

    // 5. The repair bill
    views.repair = ({ el }) => {
      const O = REPAIR, now = [1, 0, 0], rows = O.map((o, k) => { const [bar, s] = pick(o.options.map(x => x[0]), v => { now[k] = o.options.findIndex(x => x[0] === v); draw(); }); bar.prepend(h("b", "", o.name + " ")); return [bar, s]; }), pre = h("pre", "made"), [svg, say] = card(el, 720, 118, ...rows.map(r => r[0]), pre), price = [1, 1, 5], col = [T.read, T.bad, T.w], worst = sum(O.map((o, k) => price[k] * Math.max(...o.options.map(x => x[1]))));
      now[0] = 0;
      function draw() {
        rows.forEach((r, k) => r[1](O[k].options[now[k]][0])); pre.textContent = O[1].options[now[1]][2]; svg.replaceChildren(); let x = 20; O.forEach((o, k) => { const n = o.options[now[k]][1], w = 680 * price[k] * n / worst; svg.append(rect(x, 20, w - 2, 30, col[k])); x += w; svg.append(rect(20 + 225 * k, 72, 13, 13, col[k]), words(38 + 225 * k, 83, `${o.short}: ${n} tokens` + (price[k] > 1 ? " × 5" : ""), { "font-size": 13 })); });
        const all = sum(O.map((o, k) => price[k] * o.options[now[k]][1])); svg.append(words(20, 108, `Price of one repair: ${group(all)} reading units`, big)); say.textContent = all === worst ? "The most expensive way." : `${(worst / all).toFixed(1)} times cheaper than the most expensive way.`;
      }
      draw();
    };

    // 5b. What may a function touch?
    views.effects = ({ el }) => {
      const E = ["files", "clock", "network"], F = { report: [360, 35, ["load", "total", "stamp"]], load: [140, 125, []], total: [360, 125, ["tax"]], stamp: [580, 125, []], tax: [360, 210, []] }, own = { report: "", load: "files", total: "", stamp: "clock", tax: "" }, may = new Set(["files", "clock"]);
      const bar = h("div", "bar"); bar.append(h("b", "", "this program may use ")); const boxes = E.map(e => { const b = button(e, () => { may.has(e) ? may.delete(e) : may.add(e); draw(); }); bar.append(b); return [e, b]; }), [svg, say] = card(el, 720, 245, bar), all = f => [...new Set([own[f], ...F[f][2].flatMap(all)].filter(Boolean))].sort();
      function draw() {
        boxes.forEach(([e, b]) => b.setAttribute("aria-pressed", may.has(e))); svg.replaceChildren(); const needs = Object.fromEntries(Object.keys(F).map(f => [f, all(f)]));
        for (const f in F) for (const g of F[f][2]) svg.append(make("line", { x1: F[f][0], y1: F[f][1] + 22, x2: F[g][0], y2: F[g][1] - 22, stroke: needs[g].length ? T.t : T.p, "stroke-width": needs[g].length ? 3 : 1.5 }));
        for (const f in F) { const [x, y] = F[f], bad = needs[f].some(e => !may.has(e)), act = () => { own[f] = ["", ...E][(["", ...E].indexOf(own[f]) + 1) % 4]; draw(); }, r = rect(x - 105, y - 22, 210, 44, "none", { class: "face", stroke: bad ? T.bad : needs[f].length ? T.t : T.ok, "stroke-width": bad ? 3.5 : 2, role: "button", tabindex: 0, "aria-label": `change ${f}`, style: `cursor:pointer;stroke:${bad ? T.bad : needs[f].length ? T.t : T.ok};stroke-width:${bad ? 3.5 : 2}` }); r.addEventListener("click", act); r.addEventListener("keydown", q => { if (q.key === "Enter" || q.key === " ") { q.preventDefault(); act(); } }); svg.append(r, words(x, y - 3, `fn ${f}`, { ...mid, "font-weight": 700, "pointer-events": "none" }), words(x, y + 14, needs[f].length ? `needs ${needs[f].join(", ")}` : "needs nothing", { ...mid, "font-size": 12, "pointer-events": "none" })); }
        const no = needs.report.filter(e => !may.has(e)), pure = Object.keys(F).filter(f => !needs[f].length); say.textContent = no.length ? `Refused before it runs: report needs ${no.join(" and ")}.` : `Allowed. ${pure.length ? `${pure.join(" and ")} touch${pure.length === 1 ? "es" : ""} nothing outside, so the result depends only on the inputs.` : ""}`;
      }
      draw();
    };

    // 5c. Hunting for a broken promise
    views.hunt = ({ el, model }) => {
      const D = model.get("data").programs; let k = 0, tries = 2, huge = false, seed = 1, id = 0; const [b1, s1] = pick(D.map(d => d.title), v => { k = D.findIndex(d => d.title === v); draw(); }), [b2, s2] = pick(["numbers up to 1,000", "huge numbers"], v => { huge = v[0] === "h"; draw(); }), [k1, s3] = knob("random tries ", 0, 6, 1, () => tries, v => { tries = v; draw(); }, v => group(10 ** v)), pre = h("pre", "made"); b2.append(button("other random numbers", () => { seed++; draw(); })); const [svg, say] = card(el, 720, 110, b1, pre, b2, box(k1));
      async function draw() {
        s1(D[k].title); s2(huge ? "huge numbers" : "numbers up to 1,000"); s3(); pre.textContent = D[k].code; const me = ++id; if (tries > 4) say.textContent = "Trying…"; const r = await work("hunt", { wasm: D[k].wasm, fn: D[k].fn, promise: D[k].promise, tries: 10 ** tries, top: huge ? 1e18 : 1000, seed: 977 * seed + 13 * k }, 8000); if (me !== id) return; svg.replaceChildren(); if (r.failed) { say.textContent = r.failed; return; } const q = r.done;
        [...q.dots].forEach((c, i) => svg.append(rect(10 + 11.6 * (i % 60), 5 + 10 * Math.floor(i / 60), 9, 8, c === "b" ? T.bad : c === "o" ? T.ok : T.p, { "fill-opacity": c === "s" ? .25 : c === "o" ? .5 : 1 })));
        say.textContent = q.bugs ? `Broken promise at try ${group(q.at)}: ${D[k].fn.name}(${q.first.join(", ")}). Simplest case found: ${D[k].fn.name}(${q.small.join(", ")}). In all, ${group(q.bugs)} of ${group(q.did)} tries break it.` : `No broken promise in ${group(q.did - q.skip)} fair tries` + (q.skip ? ` (${group(q.skip)} didn't meet the need line).` : ".") + " That is evidence, not a proof.";
      }
      draw();
    };

    // Finale: design your own
    views.design = ({ el }) => {
      const now = { words: "signs", practice: "ten lines of rules", types: "written", fix: "write it all again", run: "read line by line" }, O = { words: ["signs", "my first idea", "what the model reaches for", "Python"], practice: ["ten lines of rules", "millions of programs"], types: ["written", "worked out"], fix: ["write it all again", "one named change"], run: ["read line by line", "compiled to one loop"] }, name = { words: "The words are", practice: "The model has seen", types: "Types are", fix: "After a mistake", run: "The program is" };
      const rows = Object.keys(O).map(k => { const [bar, s] = pick(O[k], v => { now[k] = v; draw(); }); bar.prepend(h("b", "", name[k] + " ")); return [k, bar, s]; }), [svg, say] = card(el, 720, 190, ...rows.map(r => r[1]));
      function draw() {
        if (now.words === "Python") now.practice = O.practice[1]; rows.forEach(([k, , s]) => s(now[k])); svg.replaceChildren(); const known = now.practice === O.practice[1], m = DESIGN[now.words], ok = known ? DESIGN.Python.ok : m.ok, L = 100 * m.tokens * (now.types === "written" ? DESIGN.types : 1);
        const tries = 1 / ok, first = 5 * L, again = (tries - 1) * (now.fix[0] === "w" ? 5 * L : 5 * 8 + 130), rules = known ? 0 : m.rules / 10, all = first + again + rules, slow = now.run[0] === "r", ms = slow ? SPEED.python : SPEED.mote, W = v => 560 * v / DESIGN.top; svg.append(words(20, 18, "Tokens for one working program (in reading units)", big)); let x = 20;
        [[rules, T.read, "rules to read"], [first, T.w, "first try"], [again, T.bad, "more tries"]].forEach(([v, c, t], i) => { svg.append(rect(x, 28, W(v) - 1, 28, c), rect(20 + 150 * i, 68, 13, 13, c), words(38 + 150 * i, 79, `${t} ${group(v)}`, { "font-size": 13 })); x += W(v); }); svg.append(words(x + 8, 48, group(all), big));
        svg.append(words(20, 118, "Time to add up a million prices", big), rect(20, 128, 600 * ms / SPEED.python, 28, slow ? T.p : T.ok), words(28 + 600 * ms / SPEED.python, 148, `${ms} ms`, big), words(20, 182, `Works on the first try: ${pct(ok)}. Tries needed on average: ${tries.toFixed(1)}.`));
        say.textContent = now.words === "Python" ? (slow ? "Cheap to write, slow to run." : "Real tools do this too: they compile a part of Python.") : !known ? "Most of the bill comes from repeated tries. No spelling can fix that; practice can." : now.words === "signs" ? "With practice, signs work too. But they still cost more tokens than words." : slow || now.types === "written" ? "Practice fixed the tries. Now the shape of the language counts." : "As cheap as Python, as fast as C, and with room for checks. The price is the training.";
      }
      draw();
    };
    export default { render({ model, el }) { views[model.get("mode")]({ model, el }); } };
    """

    CSS = """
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
    .bd .face { fill: light-dark(#f5f6f8, #1d2125); }
    .bd .bar button, .bd .key { padding: 3px 8px; } .bd .bar b { margin-right: 4px; } .bd .spell { display: grid; gap: 4px; }
    .bd .tag { fill: #fff; font-weight: 700; font-size: 13px; pointer-events: none; }
    .bd svg { user-select: none; -webkit-user-select: none; }
    .bd [role=button]:focus-visible { outline: 2px solid #8b5cf6; }
    .bd .chips { font: 14px/2 ui-monospace, Menlo, Consolas, monospace; margin: 10px 0; }
    .bd .chip { border-radius: 4px; padding: 2px 1px; margin-right: 2px; color: #fff; } .bd .chip.w { background: #257de0; } .bd .chip.t { background: #c25a00; } .bd .chip.p { background: #6d737c; }
    .bd .made { font: 13.5px/1.5 ui-monospace, Menlo, Consolas, monospace; white-space: pre-wrap; background: light-dark(#f5f6f8, #1d2125); color: inherit; border-radius: 6px; padding: 8px 12px; margin: 8px 0; }
    .bd .keys { display: flex; flex-wrap: wrap; gap: 5px; margin: 8px 0; } .bd .key { font: 14px ui-monospace, Menlo, Consolas, monospace; } .bd .key:disabled { opacity: .22; }
    .bd .err { color: light-dark(#c3222b, #ff8a8f); } .bd .good { color: light-dark(#0a7455, #4fd0a7); }
    """


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.class_definition(hide_code=True)
class Lab(anywidget.AnyWidget):
    """The live pictures; `mode` says which one."""

    _esm = BASE + CORE
    _css = CSS
    mode = traitlets.Unicode("chips").tag(sync=True)
    data = traitlets.Dict({}).tag(sync=True)


@app.function(hide_code=True)
def lab(mode, **data):
    return mo.ui.anywidget(Lab(mode=mode, data=data))


@app.cell(hide_code=True)
def _():
    mote = types.ModuleType("mote")
    exec(MOTE, mote.__dict__)  # noqa: S102 (the downloadable compiler, used by the page itself)

    class Loose(mote.Reader):
        """Knows the grammar, but neither names nor types."""

        class Any(dict):
            def __contains__(self, key):
                return True

            def __getitem__(self, key):
                return None

            def copy(self):
                return self

        def __init__(self, *args, **more):
            super().__init__(*args, **more)
            self.names = self.Any()

        def number(self, node, *_, **__):
            return node

        truth = number

        def same(self, a, b, token):
            return a, b, None

    class Maker(Lab):
        """Builds a program from pieces. After every step, the compiler says which pieces may come next."""

        PIECES = (
            "sum(",
            "count(",
            "for ",
            "p",
            " in ",
            "prices",
            " if ",
            "limit",
            " < ",
            ": ",
            " * ",
            "1.2",
            " + ",
            ")",
            "[",
            "]",
            " then ",
            " else ",
            "True",
            " == ",
            ", ",
        )
        level = traitlets.Unicode("grammar").tag(sync=True)
        text = traitlets.List(["sum(", "for ", "p", " in ", "prices"]).tag(sync=True)
        pieces = traitlets.List(list(PIECES)).tag(sync=True)
        allowed = traitlets.List([]).tag(sync=True)
        state = traitlets.Unicode("").tag(sync=True)

        def __init__(self, **more):
            super().__init__(mode="maker", **more)
            self.update()
            self.observe(self.update, ["text", "level"])

        def fits(self, text):
            head = "fn total(prices, limit) = "
            if self.level == "grammar":
                return mote.next_ok(head + text, Loose)
            return mote.next_ok("check total([10, 50, 200], 100) == 72\n" + head + text)

        def update(self, *_):
            now, glued = "".join(self.text), re.compile(r"\w\w")
            self.allowed = [
                not glued.fullmatch(now[-1:] + p[0]) and self.fits(now + p + " ")
                for p in self.PIECES
            ]
            try:
                self.data = compiled(
                    "check total([10, 50, 200], 100) == 72\nfn total(prices, limit) = " + now
                )
                self.state = "done"
            except mote.Problem as p:
                self.state = "" if p.at_end else p.what

    def compiled(source):
        """Compile Mote and pack the result for the page."""
        made, plain = mote.compile_mote(source), mote.compile_mote(source, fuse=False)
        pack = [base64.b64encode(m["wasm"]).decode() for m in (made, plain)]
        lists = [
            k for k, f in enumerate(made["functions"]) if any(t[0] == "[" for _, t in f["params"])
        ]
        k = lists[0] if lists else None
        return {
            "wasm": pack[0],
            "both": pack,
            "checks": made["checks"],
            "functions": made["functions"],
            "fn": None if k is None else made["functions"][k],
            "lists": [0, 0] if k is None else [m["functions"][k]["lists"] for m in (made, plain)],
            "c": "\n\n".join(
                p for p in made["c"].split("\n\n")[4:] if not re.match(r"\w+ _(got|want)", p)
            ).strip(),
        }

    def bench(source, hidden=""):
        """The checks and the race for a program, or the compiler's message."""
        try:
            data = compiled(hidden + source)
        except mote.Problem as p:
            return None, lab(
                "bench",
                problem={
                    "line": max(1, p.line - hidden.count("\n")),
                    "what": p.what,
                    "near": p.near,
                    "fix": p.fix,
                },
            )
        except RecursionError:
            return None, lab(
                "bench",
                problem={
                    "line": 1,
                    "what": "too many brackets inside brackets",
                    "near": "",
                    "fix": "",
                },
            )
        return data, lab("bench", hide=bool(hidden), **{k: v for k, v in data.items() if k != "c"})

    def promise(title, source):
        """A program with an ensure line, ready to be hunted."""
        made = mote.compile_mote(source)
        rows = source.splitlines()
        fn = next(f for f in made["functions"] if f["params"])
        return {
            "title": title,
            "code": "\n".join(rows[1:]),
            "wasm": base64.b64encode(made["wasm"]).decode(),
            "fn": fn,
            "promise": [k + 1 for k, row in enumerate(rows) if row.strip().startswith("ensure")],
        }

    return Maker, bench, promise


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Designing a programming language for language models

    Programming languages were made for human hands and eyes. What would you change if the writer is a language model, which pays for every token, reads faster than it writes, and has seen a billion lines of Python but none of yours?
    """)
    return


@app.cell(hide_code=True)
def _():
    _a = mo.mermaid("""
    graph LR
        A["1. The bill:<br/>count every token"] -->|"make it<br/>smaller"| B["2. Spelling:<br/>short but familiar"]
        B -->|"strange words<br/>cause mistakes"| C["3. A mask:<br/>only valid tokens"]
    """)
    _b = mo.mermaid("""
    graph LR
        C["3. A mask:<br/>only valid tokens"] -->|"it must know<br/>every type"| D["4. A compiler:<br/>few words, fast code"]
        D -->|"it can do more<br/>than translate"| E["5. Features only<br/>a model would ask for"]
        E --> F["Finale: design<br/>your own"]
    """)
    mo.vstack([_a, _b])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: tokens": mo.md("""
    A language model doesn't see letters. Its text is cut into **tokens**: common words are one token, rare ones several. It writes one token at a time, and users pay per token. The lesson on [tokenization](../language-models/tokenization.html) shows how the cuts are made.

    All counts here use *o200k*, the tokenizer of GPT-4o. Other models cut a little differently.
    """),
            "Optional refresher: what a compiler does": mo.md("""
    A **compiler** reads a program, checks it, and translates it into simple instructions that a processor can run directly. An **interpreter** instead works through the program step by step while it runs, which is slower. More in [Inside a compiler](inside_a_compiler.html).

    **WebAssembly** is a set of such simple instructions that every browser can run fast.
    """),
            "Optional refresher: types": mo.md("""
    A **type** says what kind of value something is: a whole number (`int`), a number with a fraction (`float`), True or False (`bool`), or a list, here written `[int]`. Knowing the type, a compiler can pick the right instruction, and it can refuse nonsense such as a list plus 1.
    """),
            "Optional refresher: how many tries until it works?": mo.md(r"""
    If each try works with probability $p$, independently of the others, you need $1/p$ tries on average. With $p = 1/2$ that is 2 tries, with $p = 1/10$ it is 10.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. The bill: where do the tokens go?

    The same small job in seven languages. Every coloured chip is one token.
    **Switch the language. What is all the extra ink for?**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("chips")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    *Mote* is the small language that this lesson designs. Look closely: it beats C by far, but **Python by almost nothing**. Python has no types and few brackets, so little is left to cut. A [comparison of 19 languages](https://martinalderson.com/posts/which-programming-languages-are-most-token-efficient/) finds a gap of 2.6 times between the leanest and the wordiest.

    So the goal isn't "shorter than Python". It is **the price of Python, with the speed and the checks of C**.

    Writing is only part of the bill. A coding agent works in turns, and in every turn it reads everything before it again.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("turns")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the past costs more than the present**"),
            proof(
                [
                    (
                        r"\text{turn }t\text{ reads }(t-1)\,L",
                        "Every earlier turn left L tokens behind.",
                    ),
                    (
                        r"\sum_{t=1}^{T}(t-1)\,L=\frac{T(T-1)}{2}\,L",
                        "Add up all T turns: 0 + 1 + 2 + … + (T − 1).",
                    ),
                    (r"\text{written}=T\,L", "The writing itself grows only in step with T."),
                    (
                        r"\frac{\text{read}}{\text{written}}=\frac{T-1}{2}",
                        "So with 21 turns, each written token is read 10 times.",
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
    The prices are typical round numbers; real ones differ. A long-winded language is paid for again and again, and so is a long error message.

    ## 2. Spelling: short, but familiar

    So make the words shorter! Mathematicians write ∀ for "for each".
    **Choose spellings and try to get the lowest count.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("spell")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Tokens were cut to fit existing text. `function` is one token, because millions of programs use it, but ⊃ needs three. **A common word is as short as it gets.** Descriptive names such as `prices` are nearly free too, and they help the reader.

    But will a model use the new words correctly? I gave a small open model (Qwen2.5-Coder, 1.5 billion parameters) a ten-line description of Mote and small tasks, such as "how many numbers are above the average?".
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("measured")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The model can think well enough: it solves nearly all tasks in Python. With signs instead of words it does worst. And in the first Mote it kept writing things that Mote didn't have:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | The model kept writing | First Mote | What I did |
    | --- | --- | --- |
    | `if n < 2 then n else …` | only Python's `n if n < 2 else …` | took the model's form, and only that one |
    | `for x, y in zip(xs, ys)` | nothing similar | added it |
    | `x in ys`, `mean(xs)`, `gcd(a, b)` | nothing similar | added them |
    | `x ^ 2` | "unknown sign" | kept `**`, but the error now says so |

    This is like paving the paths that people have worn into the grass. It is worth doing, but look at the numbers: it helped only a little, 11 to 13 and 8 to 9. **Ten lines of rules can't replace the millions of Python programs that the model has practised on.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    When is a shorter but stranger language worth it? Every failed try is paid for, and so are the rules it has to read first.
    **Find a setting where the new language wins.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("retry")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: when a short, strange language wins**"),
            proof(
                [
                    (
                        r"E=1+(1-p)\,E",
                        "E: average number of tries. You make one, and with chance 1 − p you start over.",
                    ),
                    (
                        r"p\,E=1\ \Rightarrow\ E=\frac1p",
                        "This assumes independent tries. Real ones often repeat a mistake, which is worse.",
                    ),
                    (
                        r"\text{cost}=\frac{D}{m}+\frac{wL}{p}",
                        "D tokens of rules shared by m programs, then L tokens per try at the writing price w.",
                    ),
                    (
                        r"\frac{D}{m}+\frac{wL_{\text{new}}}{p_{\text{new}}}<\frac{wL_{\text{old}}}{p_{\text{old}}}",
                        "The new language must be cheaper per working program.",
                    ),
                    (
                        r"D=0:\quad \frac{p_{\text{new}}}{p_{\text{old}}}>\frac{L_{\text{new}}}{L_{\text{old}}}",
                        "Even with free rules: 30% shorter code may lose at most 30% of the successes.",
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
    Research points the same way. [SimPy](https://arxiv.org/abs/2404.16333) is Python respelled for models: 10 to 14% fewer tokens, but the small models trained only on it did worse than with Python. In [a study of agents](https://arxiv.org/abs/2607.22807), they often wrote programs that don't compile in unfamiliar languages, or first tried things out in Python.

    ## 3. A mask: only valid tokens

    Strange words cause mistakes. But many mistakes can be made *impossible*: before each token, a checker crosses out everything that can't continue the program. The model picks from the rest.
    **Build "add up the prices below the limit, times 1.2". Then compare the three levels of help.**
    """)
    return


@app.cell(hide_code=True)
def _(Maker):
    maker = mo.ui.anywidget(Maker())
    mo.vstack([maker])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    A **grammar** knows where a word may stand. **Types** know that `prices * 1.2` is nonsense, because `prices` is a list. In [one study](https://arxiv.org/abs/2504.09246), 94% of the compile errors were type errors, and a mask that knows types removed more than half of all compile errors; a perfect grammar mask alone removed less than a tenth.

    This shapes the language. In Python you write `p * 1.2 for p in prices`, so `p` appears before anyone knows what it is. Mote writes the loop first: **reading from left to right, everything is known before it is used**. When only one token fits, the computer writes it without asking the model.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("slips")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: small slips add up**"),
            proof(
                [
                    (
                        r"P(\text{no slip})=(1-e)^n",
                        "n tokens, each with a chance e of a slip, independently (a simplification).",
                    ),
                    (r"\ln(1-e)\le -e", "The curve ln lies below its tangent line."),
                    (
                        r"(1-e)^n\le e^{-en}",
                        "So the chance falls exponentially. (Here the bold base is Euler's number 2.718…)",
                    ),
                    (
                        r"e\to(1-c)\,e:\quad (1-(1-c)e)^n",
                        "A mask that blocks a share c of the slips acts as if the program were 1 − c times as long.",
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
    **First trap:** a mask must never cross out something valid. My first checker refused `not` in `x not in ys`, and the model then wrote something wrong instead. In [a study of such masks](https://arxiv.org/abs/2606.21619), incomplete ones cut the share of correct programs by up to 81%, while complete ones raised it by up to 54%. I tested Mote's checker on over 100,000 beginnings of valid programs; it accepts them all.

    **Second trap:** valid is not the same as sensible. In my own test the mask only raised 9 right programs of 20 to 10. Once, the model wanted to finish `count(…: x)`, but `count` needs a test there, not a number. So it went on with `x * 1.2 - 1.2 * 1.2 * 1.2 …` until it ran out of room.

    ## 4. A compiler: few words, fast code

    Mote programs contain no types, so where does the speed come from? From the examples. `check total([10, 50, 200], 100) == 72` is a test, *and* it tells the compiler that `total` gets a list of whole numbers. Each set of types gets its own version of the function.
    **Change the program. What you see is compiled and run in your browser.**
    """)
    return


@app.cell(hide_code=True)
def _():
    source = mo.ui.code_editor(
        value="""check total([10, 50, 200], 100) == 72
    check total([0.5, 10.5], 10) == 0.6

    fn total(prices, limit) =
      need limit > 0
      let near = [for p in prices if p < limit: p]
      let taxed = [for p in near: p * 1.2]
      sum(taxed)
      ensure result >= 0""",
        language="python",
        min_height=190,
    )
    mo.vstack([source])
    return (source,)


@app.cell(hide_code=True)
def _(bench, source):
    _data, _view = bench(source.value)
    _out = [_view]
    if _data:
        _rows = "\n".join(
            f"| `{f['name']}` | {', '.join(f'`{p}: {t}`' for p, t in f['params'])} | `{f['back']}` |"
            for f in _data["functions"]
        )
        _out.append(
            mo.ui.tabs(
                {
                    "Types it worked out": mo.md(
                        "| version | inputs | result |\n| --- | --- | --- |\n" + _rows
                    )
                    if _rows
                    else mo.md("No function has been called with known types."),
                    "The same as C": mo.md("```c\n" + _data["c"] + "\n```"),
                    "WebAssembly": mo.md(
                        f"{len(base64.b64decode(_data['wasm']))} bytes, made in one go by the compiler at the end of this page. They begin `{base64.b64decode(_data['wasm'])[:12].hex(' ')} …`"
                    ),
                }
            )
        )
    mo.vstack(_out)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The program describes three steps, but the compiled code has a single loop. This trick is called **fusion**.
    **Move through both versions.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("fuse")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: one loop gives the same answer**"),
            proof(
                [
                    (
                        r"\text{sum}(\text{map}_f(\text{filter}_q(x_1,\dots,x_n)))",
                        "Three steps: keep, change, add up.",
                    ),
                    (
                        r"S_0=0,\quad S_i=\begin{cases}S_{i-1}+f(x_i)&q(x_i)\\S_{i-1}&\text{else}\end{cases}",
                        "The single loop.",
                    ),
                    (
                        r"S_i=\text{sum}(\text{map}_f(\text{filter}_q(x_1,\dots,x_i)))",
                        "Claim: after i rounds, the loop has the answer for the first i numbers. True for i = 0.",
                    ),
                    (
                        r"S_i\to S_{i+1}:\ \text{add }f(x_{i+1})\text{ if }q(x_{i+1})",
                        "The next number adds one item at the end of both lists, or none. The loop does the same.",
                    ),
                    (
                        r"\text{the additions happen in the same order}",
                        "So even the rounding is the same. This needs f and q without side effects.",
                    ),
                ],
                230,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    How fast is it? On my computer, a million prices take **6.4 ms** compiled through C, exactly as long as hand-written C. As WebAssembly it is about 7.5 ms, and Python needs 90 ms. Building the extra lists would cost nearly 11 ms.

    The proof only holds for functions without side effects. That is why Mote's functions can't change anything outside: the compiler may then join and reorder work safely, and the promise costs no tokens.

    | Left out of the text | Who supplies it |
    | --- | --- |
    | types | worked out from the checks |
    | loops, counters, memory | the compiler, from `sum`, `min`, `any`, … |
    | "this list isn't needed later" | the compiler sees every use |
    | tail calls as loops | `gcd(b, a % b)` jumps back instead of piling up calls |

    One warning: what the writer leaves out, a reader must work out again. [Armin Ronacher argues](https://lucumr.pocoo.org/2026/2/9/a-language-for-agents/) that agents need types they can see. A good compromise: the compiler prints them on request, as in the table above.

    ## 5. Features only a model would ask for

    People have good eyes and hate typing. A model has no eyes, pays for reading, and never tires of rules. That makes other features worthwhile.

    ### Errors and edits as data

    One name in a file with 12 functions is misspelled. The numbers are real token counts for a small shop program.
    **Find the cheapest repair.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("repair")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The cheapest repair costs about 25 times less than the wordiest one. Changing something *by name* works because every function has one name, one place, and one way to be written.

    But a good message only helps a reader who can use it. My small model got 57 such messages and repaired **none** of its programs. I haven't tested larger models.

    ### Promises that hunt for counterexamples

    `need` says what must be true before, `ensure` what must be true after. The computer then tries random numbers and hands back the simplest failure.
    **One of these programs is a famous bug that hid in libraries for years. Can you make it show itself?**
    """)
    return


@app.cell(hide_code=True)
def _(promise):
    lab(
        "hunt",
        programs=[
            promise(
                "discount",
                """check discount(100, 25) == 75
    fn discount(price, percent) =
      need price >= 0
      price - price * percent // 100
      ensure result >= 0""",
            ),
            promise(
                "middle",
                """check middle(2, 6) == 4
    fn middle(low, high) =
      need low <= high
      (low + high) // 2
      ensure low <= result and result <= high""",
            ),
            promise(
                "middle, repaired",
                """check middle(2, 6) == 4
    fn middle(low, high) =
      need low <= high
      low + (high - low) // 2
      ensure low <= result and result <= high""",
            ),
            promise(
                "rare slip",
                """check last_digits(1234) == 234
    fn last_digits(n) =
      need n >= 0
      n % 1000
      ensure result < 999""",
            ),
        ],
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    In `middle`, the sum of two huge numbers doesn't fit into 64 bits and turns negative. The same bug sat in [Java's library for nine years](https://research.google/blog/extra-extra-read-all-about-it-nearly-all-binary-searches-and-mergesorts-are-broken/).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: how much does a passed test tell you?**"),
            proof(
                [
                    (
                        r"q=\text{share of inputs that fail}",
                        "The tries are random and independent.",
                    ),
                    (
                        r"P(\text{no failure in }n\text{ tries})=(1-q)^n\le e^{-qn}",
                        "Same step as in section 3.",
                    ),
                    (
                        r"n=\frac3q:\quad e^{-3}<0.05",
                        "So a failure share of 3/n would have shown up with 95% certainty.",
                    ),
                    (
                        r"10^6\text{ tries}\Rightarrow q<3\cdot10^{-6}\ \text{(95\%)}",
                        "For these inputs only! Small numbers say nothing about huge ones.",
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
    Projects such as [Vera](https://github.com/aallan/vera) go further and hand the promise to a prover, which checks *all* inputs. Promises also help the person in charge: three lines to read instead of the whole program.

    ### Permissions in the signature

    A model may run code that nobody has read. So let each function state what it touches, and let the compiler carry this upwards.
    **Click a function to change what it uses. Then take a permission away.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("effects")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Mote goes to the extreme: it has no way to open a file or use the network at all. A WebAssembly module can only call what it is given, and Mote's modules are given nothing.

    ## Finale: design your own

    **Which choices matter most?** Start by changing one at a time.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("design")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The success rates with ten lines of rules are my measurements on the 20 new tasks. For "millions of programs" I assume that any language would then work as well as Python does today; nobody has shown that for Mote.

    **The recipe:** start from what models already write. Spend novelty only where it buys a check or speed. Leave out what the compiler can work out. Make every answer of the compiler short, exact and usable as the next step.

    ## The code

    The whole compiler is one Python file without dependencies. It writes C and WebAssembly.
    """)
    return


@app.cell(hide_code=True)
def _():
    def _cut(start, stop):
        return mo.md(
            "```python\n" + dedent(MOTE[MOTE.index(start) : MOTE.index(stop)]).strip() + "\n```"
        )

    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "A program": mo.md("""
    Save this as `shop.mote`, then run `python mote.py shop.mote > shop.c && cc -O3 shop.c -lm && ./a.out`.

    ```python
    check net(100, 25) == 75
    fn net(price, percent) =
      need price >= 0 and percent >= 0 and percent <= 100
      price - price * percent / 100
      ensure result <= price

    check tax(50) == 10
    fn tax(amount) = amount * 0.2

    check total([10, 50], 0) == 72
    fn total(prices, percent) = sum(for p in prices: net(p, percent) + tax(net(p, percent)))
    ```
    """),
                    "Errors as data": _cut("class Problem", "def read("),
                    "Choice": _cut("    def expr(self)", "    def either(self)"),
                    "Versions by type": _cut("    def version(self", "# ---- 2. Lowering"),
                    "Fusion": _cut("    def loops(self", "# ---- 3a. C"),
                    "Mask": _cut("def next_ok", "C_MAIN ="),
                }
            ),
            mo.download(
                MOTE.encode(),
                filename="mote.py",
                label="Download mote.py",
                mimetype="text/x-python",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Your turn: write Mote

    `is_sorted(xs)` should say whether the numbers never go down. The idea is right, but the program fails. **Repair it until all hidden tests pass.**
    """)
    return


@app.cell(hide_code=True)
def _():
    attempt = mo.ui.code_editor(
        value="fn is_sorted(xs) = all(for i in range(len(xs)): xs[i] <= xs[i + 1])",
        language="python",
        min_height=70,
    )
    mo.vstack([attempt])
    return (attempt,)


@app.cell(hide_code=True)
def _(attempt, bench):
    _tests = """check is_sorted([1, 2, 2])
    check not is_sorted([3, 1])
    check is_sorted([5])
    check not is_sorted([1, 2, 1.5])
    """
    bench(attempt.value, _tests)[1]
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Hint": mo.md(
                "What is `xs[i + 1]` for the last `i`? A list of 3 numbers has only 2 neighbouring pairs."
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Who is building this already?

    | Project | Idea | Watch out |
    | --- | --- | --- |
    | [SimPy](https://arxiv.org/abs/2404.16333) | Python's meaning, fewer tokens | models must learn it first |
    | [Vera](https://github.com/aallan/vera) | no variable names, required promises, a prover, errors with fixes | young |
    | [LMLang](https://github.com/rb3m/LMLang) | purpose and examples in each function, edits as operations | young |
    | [Candor](https://github.com/krishnapaul242/candor) | visible effects, holes to fill in | young |
    | [XGrammar](https://arxiv.org/abs/2411.15100) | fast grammar masks for any language | knows no types |

    For the three young languages I found no independent tests. A [2026 essay by Armin Ronacher](https://lucumr.pocoo.org/2026/2/9/a-language-for-agents/) collects more wishes, such as code that is easy to search.

    ## Check yourself

    Drag each reason to its case.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Why?",
            left=[
                "⊃ costs more than if",
                "Mote is hardly shorter than Python",
                "A strange, short language can cost more",
                "The loop stands before the value",
                "A mask must accept half-written names",
                "No types in the text, yet fast code",
                "Three steps become one loop",
                "A million passed tests aren't a proof",
                "A long error message is expensive",
            ],
            right=[
                "failed tries are paid for too",
                "rare signs are cut into several tokens",
                "each name's type is known before it is used",
                "Python has little left to cut",
                "refusing valid code makes models fail",
                "examples tell the compiler",
                "each later turn reads it again",
                "functions have no side effects",
                "the failing inputs may lie elsewhere",
            ],
            correct_matches={0: 1, 1: 3, 2: 0, 3: 2, 4: 4, 5: 5, 6: 7, 7: 8, 8: 6},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>Measured with Qwen2.5-Coder-1.5B-Instruct (8-bit), always taking the likeliest token, one run per task. With so few tasks, a difference of one or two means little. Speeds: GCC 15 with -O2, Node.js 22 and Python 3.14 on one computer. The finale counts a named change as 130 tokens read and 8 written. Not covered: how a model is trained on a new language, text and records, programs with many files, running things in parallel, and proving promises.</small>
    """)
    return


if __name__ == "__main__":
    app.run()
