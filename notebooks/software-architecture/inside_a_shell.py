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
# title = "Inside a shell: bash and zsh"
# summary = "Follow one typed line through every part of a shell, see where bash and zsh are built differently, and read a small shell that really works."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Inside a shell: bash and zsh")

with app.setup:
    import contextlib
    import re
    import sys
    import types
    from itertools import groupby
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation, SortableList

    # One meaning per colour: blue = what you typed, pink = text that came out of something (a variable,
    # a command, a pipe), orange = the shell process, violet = its children, green = fine, red = broken.
    GREY = "#8a8f98"

    TINYSH = r'''"""tinysh: a small shell that can behave like bash or like zsh.  Linux and macOS.

    python tinysh.py                    a prompt; Ctrl-D leaves
    python tinysh.py -c 'echo hi | wc'  run one line
    python tinysh.py --zsh ...          split, match and pipe the way zsh does

The parts are the ones every shell has: lexer, parser, expander, executor, jobs.
Left out: fractions, arrays (but not the pieces that =~ finds), here-documents, aliases, [a-z] patterns, * inside folders,
a case inside $(...), and most built-ins.
"""

import contextlib
import os
import re
import signal
import sys
from dataclasses import dataclass, field
from itertools import pairwise


# ---------------------------------------------------------------- what the parser builds
@dataclass
class Simple:  # cat *.txt > out
    assigns: list = field(default_factory=list)
    words: list = field(default_factory=list)
    redirs: list = field(default_factory=list)


@dataclass
class Block:  # ( ... ) runs in a copy of the shell, { ...; } runs in the shell itself
    copy: bool
    body: object
    redirs: list = field(default_factory=list)


@dataclass
class Pipe:  # a | b | c
    parts: list


@dataclass
class Not:  # ! a | b
    body: object


@dataclass
class Logic:  # a && b, a || b
    op: str
    left: object
    right: object


@dataclass
class Seq:  # a; b & c
    items: list  # pairs: (command, runs in the background?)
    lines: list = field(default_factory=list)  # the same pairs, line by line


@dataclass
class Function:  # name() { ...; }
    name: str
    body: object


@dataclass
class If:  # if ...; then ...; elif ...; then ...; else ...; fi
    branches: list  # pairs: (test, body)
    otherwise: object = None
    redirs: list = field(default_factory=list)


@dataclass
class For:  # for x in a b c; do ...; done
    name: str
    words: list
    body: object
    redirs: list = field(default_factory=list)


@dataclass
class Select(For):  # select x in a b c; do ...; done
    pass


@dataclass
class Arith:  # ((i += 2))
    text: str
    redirs: list = field(default_factory=list)


@dataclass
class Test:  # [[ $x = a* && ! -f $x ]]
    check: tuple  # ("&&", ("=", word, word), ("!", ("-f", word)))
    redirs: list = field(default_factory=list)


@dataclass
class Count:  # for ((i=0; i<3; i++)); do ...; done
    parts: list  # three texts: start, test, step
    body: object
    redirs: list = field(default_factory=list)


@dataclass
class While:  # while ...; do ...; done, or until
    until: bool
    test: object
    body: object
    redirs: list = field(default_factory=list)


@dataclass
class Case:  # case word in a|b) ... ;; *) ... ;; esac
    word: list
    clauses: list  # triples: (patterns, body, ";;" or ";&")
    redirs: list = field(default_factory=list)


class ShellError(Exception):
    pass


class BadFile(ShellError):
    """A redirection failed. Only its own command fails with it."""


class Leave(Exception):  # noqa: N818
    """break or continue is on its way to the loop it belongs to."""

    def __init__(self, loops, go_on, status=0):
        self.loops, self.go_on, self.status = loops, go_on, status


class NeedMore(ShellError):
    """The line is not finished: a quote or a bracket is still open."""


# ---------------------------------------------------------------- lexer: text -> tokens
# A word is a list of pieces (kind, text). Kinds: "typed" may still be split or matched,
# "quoted" is protected, "$", "$(" and "$((" wait for the expander; a leading '"' marks quoted ones.
OPERATORS = ("&&", "||", ">>", ";;", ";&", "|", "&", ";", "<", ">", "(", ")", "\n")


BEFORE_COMMAND = ("if", "then", "elif", "else", "while", "until", "do", "{", "!")


def command_next(tokens):
    """Would the next word be the name of a command?"""
    kind, word = tokens[-1][:2] if tokens else ("\n", None)
    return kind not in ("word", "<", ">", ">>") or word in [[("typed", w)] for w in BEFORE_COMMAND]


def lex(text):
    tokens, i = [], 0
    testing = False  # inside [[ ... ]]: there, (( is only two brackets
    while i < len(text):
        pattern = testing and tokens[-1][1] == [("typed", "=~")]
        if text[i] in " \t":
            i += 1
        elif text[i] == "#":
            while i < len(text) and text[i] != "\n":
                i += 1
        elif text.startswith("((", i) and tokens and tokens[-1][1] == [("typed", "for")]:
            end = closing(text, i)
            parts = text[i + 2 : end - 2].split(";")
            if text[end - 2] != ")" or len(parts) != 3:
                raise ShellError("syntax error: for ((...)) needs three parts: start; test; step")
            tokens.append(("((", parts, i, end))
            i = end
        elif text.startswith("((", i) and not testing and command_next(tokens) and is_sum(text, i):
            end = closing(text, i)
            tokens.append(("math", text[i + 2 : end - 2], i, end))
            i = end
        elif not (pattern and text[i] == "(") and (op := next((o for o in OPERATORS if text.startswith(o, i)), None)):
            tokens.append((op, None, i, i + len(op)))
            i += len(op)
        else:
            start = i
            word, i = lex_word(text, i, pattern)
            if word == [("typed", "[[")] and command_next(tokens):
                testing = True
            elif word == [("typed", "]]")]:
                testing = False
            tokens.append(("word", word, start, i))
    return tokens


def is_sum(text, i):
    """((1 + 2)) is arithmetic, but ((echo a); echo b) is a bracket inside a bracket."""
    return closing(text, i + 1) == closing(text, i) - 1


def lex_word(text, i, pattern=False):
    word, depth = [], 0  # in a pattern after =~, brackets and | belong to the word

    def add(kind, piece):
        if word and word[-1][0] == kind and kind in ("typed", "quoted"):
            word[-1] = (kind, word[-1][1] + piece)
        else:
            word.append((kind, piece))

    while i < len(text) and (text[i] not in " \t\n|&;<>()" or pattern and text[i] in "(|)"):
        c = text[i]
        depth += (c == "(") - (c == ")")
        if depth < 0:
            break
        if c == "\\":
            add("quoted", text[i + 1 : i + 2])
            i += 2
        elif c == "'":
            end = text.find("'", i + 1)
            if end < 0:
                raise NeedMore("a ' is still open")
            add("quoted", text[i + 1 : end])
            i = end + 1
        elif c == '"':
            i += 1
            add("quoted", "")  # so that "" is a word, although an empty one
            while text[i : i + 1] != '"':
                if i >= len(text):
                    raise NeedMore('a " is still open')
                if text[i] == "$":
                    piece, i = lex_dollar(text, i)
                    add('"' + piece[0] if piece[0] != "typed" else "quoted", piece[1])
                else:
                    i += text[i] == "\\" and text[i + 1 : i + 2] in tuple('$"\\')
                    add("quoted", text[i])
                    i += 1
            i += 1
        elif c == "$":
            piece, i = lex_dollar(text, i)
            add(*piece)
        else:
            add("typed", c)
            i += 1
    return word, i


def lex_dollar(text, i):
    if text.startswith("$(", i):  # a whole command, or a calculation, inside a word
        end = closing(text, i + 1)
        inner = text[i + 2 : end - 1]
        if inner[:1] == "(" and closing(inner, 0) == len(inner):
            return ("$((", inner[1:-1]), end
        return ("$(", inner), end
    if m := re.compile(r"\$(?:(\w+|\?)(\[\d+\])?|\{((?:\w+|\?)(?:\[\d+\])?)\})").match(text, i):
        if m[2]:  # $x[1]: only zsh reads the [1] as "number one of x"
            return ("$[", m[1] + m[2]), m.end()
        return ("$", m[1] or m[3]), m.end()
    return ("typed", "$"), i + 1


def closing(text, i):
    """The place just after the ) that belongs to the ( at i."""
    depth, j = 1, i + 1
    while depth:
        if j >= len(text):
            raise NeedMore("a ( is still open")
        if text[j] in "'\"":
            j = text.find(text[j], j + 1)
            if j < 0:
                raise NeedMore("a quote is still open")
        depth += (text[j] == "(") - (text[j] == ")")
        j += 1
    return j


# ---------------------------------------------------------------- parser: tokens -> tree
UNARY = ("-n", "-z", "-f", "-d", "-e")
BINARY = ("=", "==", "!=", "=~", "-eq", "-ne", "-lt", "-le", "-gt", "-ge")
CLOSERS = ("}", "then", "elif", "else", "fi", "do", "done", "esac")  # a list of commands ends here


class Parser:
    """Recursive descent, like zsh: one method per rule, loosest binding first."""

    def __init__(self, text):
        self.tokens = lex(text)
        self.at = 0

    def peek(self):
        return self.tokens[self.at][0] if self.at < len(self.tokens) else "end"

    def take(self):
        self.at += 1
        return self.tokens[self.at - 1]

    def is_word(self, text):
        return self.peek() == "word" and self.tokens[self.at][1] == [("typed", text)]

    def at_end(self):
        return self.peek() in ("end", ")", ";;", ";&") or any(map(self.is_word, CLOSERS))

    def newlines(self):
        while self.peek() == "\n":
            self.take()

    def expect(self, word):
        self.newlines()
        if not self.is_word(word):
            raise (NeedMore if self.peek() == "end" else ShellError)(f"syntax error: expected {word!r}")
        self.take()

    def body(self):
        """A list of commands that may not be empty."""
        tree = self.seq()
        if not tree.items:
            raise (NeedMore if self.peek() == "end" else ShellError)("syntax error: a command is missing")
        return tree

    def parse(self):
        tree = self.seq()
        if self.peek() != "end":
            raise ShellError(f"syntax error near {self.peek()!r}")
        return tree

    def seq(self):
        items, lines = [], [[]]
        while True:
            self.newlines()
            if self.at_end():
                return Seq(items, [line for line in lines if line])
            node = self.logic()
            background = self.peek() == "&"
            items.append((node, background))
            lines[-1].append(items[-1])
            if self.peek() in ("&", ";", "\n"):
                if self.take()[0] == "\n" or self.peek() == "\n":
                    lines.append([])
            elif not self.at_end():
                raise ShellError(f"syntax error near {self.peek()!r}")

    def logic(self):
        node = self.pipe()
        while self.peek() in ("&&", "||"):
            op = self.take()[0]
            self.newlines()
            node = Logic(op, node, self.pipe())
        return node

    def pipe(self):
        if self.is_word("!"):  # it belongs to the whole pipeline
            self.take()
            return Not(self.pipe())
        parts = [self.command()]
        while self.peek() == "|":
            self.take()
            self.newlines()
            if self.is_word("!"):
                raise ShellError("syntax error: ! may only stand before the first command of a pipeline")
            parts.append(self.command())
        return parts[0] if len(parts) == 1 else Pipe(parts)

    def command(self):
        for word in ("if", "for", "select", "while", "until", "case", "[[", "(("):
            if self.is_word(word) or word == "((" and self.peek() == "math":
                token = self.take()
                if word == "((":
                    node = Arith(token[1])
                elif word == "[[":
                    node = self.test_()
                else:
                    node = self.loop(word == "until") if word in ("while", "until") else getattr(self, word + "_")()
                while self.peek() in ("<", ">", ">>"):  # they belong to the whole command
                    node.redirs.append(self.redirection())
                return node
        if any(map(self.is_word, CLOSERS)):
            raise ShellError(f"syntax error near {self.take()[1][0][1]!r}")
        if self.peek() == "(" or self.is_word("{"):
            copy = self.take()[0] == "("
            node = Block(copy, self.seq())
            if self.peek() == "end":
                raise NeedMore("a bracket is still open")
            if not node.body.items or (self.peek() == ")") != copy:
                raise ShellError("syntax error: brackets do not match")
            self.take()
            while self.peek() in ("<", ">", ">>"):
                node.redirs.append(self.redirection())
            return node
        node = Simple()
        while True:
            if self.peek() == "word":
                word = self.take()[1]
                kind, text = word[0]
                if not node.words and kind == "typed" and (m := re.match(r"([A-Za-z_]\w*)=", text)):
                    node.assigns.append((m[1], [(kind, text[m.end() :])] + word[1:]))
                else:
                    node.words.append(word)
            elif self.peek() in ("<", ">", ">>"):
                node.redirs.append(self.redirection())
            elif self.peek() == "(" and len(node.words) == 1 and not node.assigns and not node.redirs:
                self.take()
                if self.peek() != ")":
                    raise ShellError("syntax error: expected )")
                self.take()
                return Function(node.words[0][0][1], self.command())
            elif node.words or node.assigns or node.redirs:
                return node
            else:
                raise (NeedMore if self.peek() == "end" else ShellError)(f"syntax error near {self.peek()!r}")

    def if_(self):
        node = If([])
        while True:
            test = self.body()
            self.expect("then")
            node.branches.append((test, self.body()))
            if self.is_word("elif"):
                self.take()
                continue
            if self.is_word("else"):
                self.take()
                node.otherwise = self.body()
            self.expect("fi")
            return node

    # [[ ... ]] has a small grammar of its own: || binds loosest, then &&, then !
    def test_(self):
        node = Test(self.either())
        self.expect("]]")
        return node

    def either(self):
        left = self.both()
        self.newlines()
        return (self.take()[0], left, self.either()) if self.peek() == "||" else left

    def both(self):
        left = self.check()
        self.newlines()
        return (self.take()[0], left, self.both()) if self.peek() == "&&" else left

    def check(self):
        self.newlines()
        if self.is_word("!"):
            self.take()
            return "!", self.check()
        if self.peek() == "(":
            self.take()
            inside = self.either()
            if self.peek() != ")":
                raise (NeedMore if self.peek() == "end" else ShellError)("syntax error in [[: ) is missing")
            self.take()
            return "(", inside
        left = self.side()
        name = left[0][1] if left[0][0] == "typed" and len(left) == 1 else ""
        if name in UNARY:
            return name, self.side()
        if name[:1] == "-" and name[1:].isalpha():
            raise ShellError(f"[[: what is {name}?")
        if self.peek() in ("<", ">"):
            return self.take()[0], left, self.side()
        if self.peek() != "word" or self.is_word("]]"):
            return "-n", left  # [[ $x ]] asks: is it not empty?
        op = self.take()[1][0][1]
        if op not in BINARY:
            raise ShellError(f"syntax error in [[: what is {op}?")
        return op, left, self.side()

    def side(self):
        """One word of a test."""
        if self.peek() != "word" or self.is_word("]]"):
            raise (NeedMore if self.peek() == "end" else ShellError)("syntax error in [[: a word is missing")
        return self.take()[1]

    def select_(self):
        return self.for_(Select)

    def for_(self, kind=For):
        if self.peek() == "((":
            parts = self.take()[1]
            if self.peek() == ";":
                self.take()
            return Count(parts, self.do_done())
        name = self.take()[1] if self.peek() == "word" else [("", "")]
        if len(name) > 1 or not name[0][1].isidentifier():
            raise ShellError(f"syntax error: {kind.__name__.lower()} needs a name")
        self.expect("in")
        words = []
        while self.peek() == "word":
            words.append(self.take()[1])
        if self.peek() not in (";", "\n"):
            raise (NeedMore if self.peek() == "end" else ShellError)(f"syntax error near {self.peek()!r}")
        self.take()
        return kind(name[0][1], words, self.do_done())

    def loop(self, until):
        return While(until, self.body(), self.do_done())

    def do_done(self):
        self.expect("do")
        body = self.body()
        self.expect("done")
        return body

    def case_(self):
        if self.peek() != "word":
            raise ShellError("syntax error: case needs a word")
        node = Case(self.take()[1], [])
        self.expect("in")
        self.newlines()
        while not self.is_word("esac"):
            patterns = []
            while not patterns or self.peek() == "|":
                if patterns:
                    self.take()
                if self.peek() != "word":
                    raise (NeedMore if self.peek() == "end" else ShellError)("syntax error: a pattern is missing")
                patterns.append(self.take()[1])
            if self.peek() != ")":
                raise ShellError("syntax error: ) must follow a pattern")
            self.take()
            body = self.seq()
            ending = self.take()[0] if self.peek() in (";;", ";&") else ";;"
            node.clauses.append((patterns, body, ending))
            if self.tokens[self.at - 1][0] not in (";;", ";&"):
                break
            self.newlines()
        self.expect("esac")
        return node

    def redirection(self):
        op = self.take()[0]
        if self.peek() != "word":
            raise ShellError("syntax error: a file name must follow " + op)
        return op, self.take()[1]


# ---------------------------------------------------------------- arithmetic: text -> a whole number
class Math:
    """$((i * 2)) and the three parts of for ((i=0; i<3; i++)).

    One method per level of the grammar, loosest first. Each returns a function that gives the value:
    nothing is computed while reading, so the right side of && can still be skipped.
    """

    TOKEN = re.compile(r"0[xX][0-9a-fA-F]+|[A-Za-z_]\w*|\d+|\+\+|--|&&|\|\||[-+*/%<>=!]=|\S")
    LEVELS = (("||",), ("&&",), ("==", "!="), ("<", "<=", ">", ">="), ("+", "-"), ("*", "/", "%"))

    def __init__(self, text, values, style, depth=0):
        self.text, self.values, self.style, self.depth = text, values, style, depth
        self.tokens, self.at = [*self.TOKEN.findall(text), "", ""], 0
        if depth > 50:
            raise ShellError("arithmetic: a variable leads back to itself")

    def value(self):
        if not self.tokens[0]:
            return 0  # an empty text, or a variable without a value
        result = self.comma()
        if self.tokens[self.at]:
            self.wrong()
        return result()

    def wrong(self):
        raise ShellError(f"arithmetic: cannot read “{self.text.strip()}”")

    def take(self, *wanted):
        token = self.tokens[self.at]
        if wanted and token not in wanted:
            return None
        self.at += 1
        return token

    def comma(self):  # a, b
        left = self.assign()
        while self.take(","):
            left = self.pair(",", left, self.assign())
        return left

    def assign(self):  # i = 1, i += 2, test ? yes : no
        name, op = self.tokens[self.at : self.at + 2]
        if name.isidentifier() and op in ("=", "+=", "-=", "*=", "/=", "%="):
            self.at += 2
            right = self.assign()
            return lambda: self.store(name, right() if op == "=" else self.apply(op[0], self.load(name), right()))
        test = self.binary(0)
        if not self.take("?"):
            return test
        yes = self.comma()
        no = self.assign() if self.take(":") else self.wrong()
        return lambda: yes() if test() else no()

    def binary(self, level):  # a || b, a && b, ... down to a * b
        if level == len(self.LEVELS):
            return self.unary()
        left = self.binary(level + 1)
        while op := self.take(*self.LEVELS[level]):
            left = self.pair(op, left, self.binary(level + 1))
        return left

    def pair(self, op, left, right):
        if op == "&&":
            return lambda: int(left() != 0 and right() != 0)
        if op == "||":
            return lambda: int(left() != 0 or right() != 0)
        return lambda: self.apply(op, left(), right())

    def unary(self):  # -a, !a, ++i, i++, (a), a number, a name
        if op := self.take("++", "--"):
            name = self.take()
            return (lambda: self.store(name, self.apply(op[0], self.load(name), 1))) if name.isidentifier() else self.wrong()
        if op := self.take("+", "-", "!"):
            inner = self.unary()
            return lambda: int(not inner()) if op == "!" else self.apply(op, 0, inner())
        if self.take("("):
            inner = self.comma()
            return inner if self.take(")") else self.wrong()
        token = self.take()
        if token.isidentifier():
            if op := self.take("++", "--"):  # the old value counts, the new one is kept
                return lambda: (self.load(token), self.store(token, self.apply(op[0], self.load(token), 1)))[0]
            return lambda: self.load(token)
        if not token[:1].isdigit():
            self.wrong()
        octal = self.style == "bash" and token[0] == "0" and token.isdigit()  # bash: 010 is eight
        try:
            number = int(token, 8 if octal else 16 if token[:2] in ("0x", "0X") else 10)
        except ValueError:
            self.wrong()
        return lambda: number

    def load(self, name):  # the value of a variable is read as arithmetic too
        return Math(self.values.get(name, ""), self.values, self.style, self.depth + 1).value()

    def store(self, name, number):
        self.values[name] = str(number)
        return number

    def apply(self, op, a, b):
        if op in ("/", "%"):
            if b == 0:
                raise ShellError("arithmetic: division by zero")
            whole = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)  # cut towards zero, as in C
            a, op = (whole, ",") if op == "/" else (a - b * whole, ",")
            b = a
        table = {",": b, "+": a + b, "-": a - b, "*": a * b, "==": a == b, "!=": a != b}
        table |= {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}
        return (int(table[op]) + 2**63) % 2**64 - 2**63  # 64 bits, then it wraps around


# ---------------------------------------------------------------- expander: words -> words
# While it is expanded, a word is a list of marked characters: (kind, character).
#   typed    written by the user, so * ? { } ~ still have power
#   value    came out of an unquoted $x, or is the name of a matched file
#   command  came out of an unquoted $(...)
#   quoted   nothing may touch it any more
ORDER = {
    "bash": ("braces", "tilde", "variables", "split", "match"),
    "zsh": ("variables", "braces", "tilde", "split", "match"),
}


class Expander:
    def __init__(self, style, values, capture, files, order=None):
        self.style, self.values, self.capture, self.files = style, values, capture, files
        self.order = order or ORDER[style]

    def expand(self, words, watch=None):
        words = [[(kind, c) for kind, text in w for c in ([text] if "$" in kind else text or [""])] for w in words]
        for stage in self.order:
            words = [new for word in words for new in getattr(self, stage)(word)]
            if watch:
                watch(stage, words)
        return ["".join(c for _, c in w) for w in words if w]

    def variables(self, word):
        """Put in the value of $x, the output of $(...) and the result of $((...))."""
        out = []
        for kind, text in word:
            if "$" not in kind:
                out.append((kind, text))
                continue
            mark = "quoted" if kind[0] == '"' else "command" if kind == "$(" else "value"
            out += [(mark, c) for c in self.value(kind.lstrip('"'), text)]
        return [out]

    def value(self, kind, text):
        if kind == "$((":
            return str(self.math(text))
        if kind == "$(":
            return self.capture(text).rstrip("\n")
        name, bracket, number = text.partition("[")
        if kind == "$[" and self.style == "bash":
            return self.values.get(name, "") + bracket + number
        if not bracket or text in self.values:
            return self.values.get(text, "")
        n, value = int(number[:-1]), self.values.get(name, "")
        if self.style == "bash":  # counts from 0; a plain value is its own number 0
            return value if n == 0 else ""
        return value[n - 1 : n] if n and name + "[1]" not in self.values else ""  # zsh: character n

    def math(self, text):
        """Arithmetic: first put in every $x, then read what is left."""
        plain, i = "", 0
        while i < len(text):
            if text[i] == "$":
                (kind, piece), i = lex_dollar(text, i)
                plain += piece if kind == "typed" else self.value(kind, piece)
            else:
                plain += text[i]
                i += 1
        return Math(plain, self.values, self.style).value()

    def braces(self, word):
        """a{b,c}d -> abd acd, {1..3} -> 1 2 3. Only typed brackets count."""
        depth, start, commas = 0, None, []
        for i, mark in enumerate(word):
            if mark == ("typed", "{"):
                if depth == 0:
                    start, commas = i, []
                depth += 1
            elif mark == ("typed", ",") and depth == 1:
                commas.append(i)
            elif mark == ("typed", "}") and depth:
                depth -= 1
                if depth == 0:
                    inside = word[start + 1 : i]
                    if commas:
                        cuts = [start, *commas, i]
                        options = [word[a + 1 : b] for a, b in pairwise(cuts)]
                    else:
                        plain = "".join(c if k in ("typed", "value") else "?" for k, c in inside)
                        m = re.fullmatch(r"(-?\d+)\.\.(-?\d+)", plain)
                        if not m:
                            continue
                        a, b = int(m[1]), int(m[2])
                        step = 1 if b >= a else -1
                        options = [[("typed", c) for c in str(n)] for n in range(a, b + step, step)]
                    return [
                        w
                        for o in options
                        for rest in self.braces(word[i + 1 :])
                        for w in self.nested(word[:start], o, rest)
                    ]
        return [word]

    def nested(self, before, option, rest):
        return [before + middle + rest for middle in self.braces(option)]

    def tilde(self, word):
        if word[:1] == [("typed", "~")] and (len(word) == 1 or word[1] == ("typed", "/")):
            return [[("quoted", c) for c in self.values.get("HOME", "~")] + word[1:]]
        return [word]

    def split(self, word):
        """Cut at spaces, but only those that came out of an expansion."""
        cuts = ("value", "command") if self.style == "bash" else ("command",)
        out, current = [], []
        for kind, c in word:
            if kind in cuts and c in " \t\n":
                if current:
                    out.append(current)
                current = []
            else:
                current.append((kind, c))
        return out + [current] if current else out

    def pattern(self, word):
        """* and ? as a regular expression. Text from a variable has this power only in bash."""
        live = ("typed", "value", "command") if self.style == "bash" else ("typed",)
        jokers = {"*": ".*", "?": "."}
        return re.compile("".join(jokers.get(c, "") if k in live and c in jokers else re.escape(c) for k, c in word), re.S)

    def match(self, word):
        """Turn a word with * or ? into the names of files in this directory."""
        live = ("typed", "value", "command") if self.style == "bash" else ("typed",)
        if not any(k in live and c in ("*", "?") for k, c in word):
            return [word]
        pattern = self.pattern(word)
        hidden_too = word[0][1] == "."
        found = [f for f in sorted(self.files()) if pattern.fullmatch(f) and (hidden_too or f[0] != ".")]
        if not found and self.style == "zsh":
            raise ShellError("no matches found: " + "".join(c for _, c in word))
        return [[("value", c) for c in f] for f in found] or [word]


# ---------------------------------------------------------------- executor: tree -> processes
class Shell:
    def __init__(self, style="bash", interactive=False):
        self.style, self.interactive = style, interactive
        self.terminal = os.dup(0) if interactive else 0  # 0 itself may become a pipe
        self.values = dict(os.environ) | {"?": "0"}
        self.exported = set(os.environ)
        self.functions, self.hashed, self.jobs = {}, {}, []
        self.group = None  # the process group of the pipeline being started
        self.background = False
        self.loops = 0  # how many loops are running around this command
        self.disposable = False  # True in a child with one command left: it may exec without a fork
        self.piped = (False, False)  # is this command's input or output already a pipe?
        self.sub_status = 0

    # ---- the loop: read, parse, run
    def run_text(self, text):
        try:
            tree = Parser(text).parse()
        except NeedMore:
            raise
        except ShellError as error:
            self.values["?"] = str(self.complain(error, 2 if self.style == "bash" else 1))
            return int(self.values["?"])
        try:
            status = self.run_lines(tree)
        except NeedMore:
            raise
        except ShellError as error:
            status = self.complain(error)
        self.values["?"] = str(status)
        return status

    def complain(self, message, status=1):
        os.write(2, f"tinysh: {message}\n".encode())
        return status

    def run_lines(self, tree):
        """An error, such as a division by zero, ends only this line in bash, but everything in zsh."""
        disposable, status = self.disposable, int(self.values["?"])
        for i, line in enumerate(tree.lines, 1):
            self.disposable = disposable and i == len(tree.lines)
            try:
                status = self.run(Seq(line))
            except ShellError as error:
                if self.style == "zsh" or isinstance(error, NeedMore):
                    raise
                status = self.dropped(error)
            self.values["?"] = str(status)
        return status

    def dropped(self, error):
        return self.complain(error)

    def run(self, node):
        try:
            return getattr(self, "run_" + type(node).__name__.lower())(node)
        except BadFile as error:
            return self.complain(error)

    def run_seq(self, node):
        status = int(self.values["?"])
        disposable, self.disposable = self.disposable, False
        for i, (command, background) in enumerate(node.items, 1):
            self.disposable = disposable and i == len(node.items)  # nothing comes after it
            if background:
                status = self.start_pipeline([command], background=True)
            else:
                status = self.run(command)
            self.values["?"] = str(status)
        return status

    def run_logic(self, node):
        self.disposable = False
        status = self.run(node.left)
        self.values["?"] = str(status)
        return self.run(node.right) if (status == 0) == (node.op == "&&") else status

    def run_pipe(self, node):
        return self.start_pipeline(node.parts)

    def run_not(self, node):
        self.disposable = False  # somebody must stay to turn the status round
        if self.style == "zsh" and isinstance(node.body, Not):
            raise ShellError("parse error near `!'")
        try:
            return int(self.run(node.body) == 0)
        except Leave as leave:  # even "! break" gets its status turned round
            leave.status = int(leave.status == 0)
            raise

    def run_block(self, node):
        if node.copy and not self.disposable:
            return self.start_pipeline([node])
        piped, self.piped = self.piped, (False, False)
        self.disposable = self.disposable and not node.redirs and (node.copy or self.style == "zsh")
        with self.redirected(node.redirs, piped):
            return self.run(node.body)

    def run_function(self, node):
        self.functions[node.name] = node.body
        return 0

    # ---- choosing and repeating: a test is an ordinary command, and only its status counts
    def holds(self, test):
        self.disposable = False
        status = self.run(test)
        self.values["?"] = str(status)
        return status == 0

    def compound(self, node):
        """Prepare the pipe and the redirections of a whole if, loop or case."""
        piped, self.piped = self.piped, (False, False)
        last, self.disposable = self.disposable and not node.redirs and self.style == "zsh", False
        return last, self.redirected(node.redirs, piped)

    def run_if(self, node):
        last, files = self.compound(node)
        with files:
            for test, body in node.branches:
                if self.holds(test):
                    self.disposable = last
                    return self.run(body)
            self.disposable = last
            return self.run(node.otherwise) if node.otherwise else 0

    def run_for(self, node):
        last, files = self.compound(node)
        with files:
            words = self.expander().expand(node.words)  # once, before the first round
            status = 0
            for i, word in enumerate(words, 1):
                self.set_loop(node, word, i, len(words))
                self.disposable = last and i == len(words)
                status, stop = self.round(node.body)
                if stop:
                    break
            return status

    def set_loop(self, node, word, *_):
        self.values[node.name] = word

    def run_select(self, node):
        """Show a menu, read an answer, run the body, ask again. Only break or the end of the input ends it."""
        _, files = self.compound(node)
        with files:
            words = self.expander().expand(node.words)
            status = int(self.values["?"])
            if not words:
                return 0
            self.say(self.menu(words))
            while True:
                self.say(self.values.get("PS3", "#? " if self.style == "bash" else "?# "))
                reply, whole = self.read_line()
                if not whole and (self.style == "bash" or not reply):
                    self.answered(node, "", None)
                    self.say("\n", 1 if self.style == "bash" else 2)
                    return 1 if self.style == "bash" else status
                if not reply:
                    self.say(self.menu(words))
                    continue
                m = re.match(r"\s*([+-]?\d+)" + (r"\s*$" if self.style == "bash" else ""), reply)
                number = int(m[1]) if m else 0
                self.answered(node, reply, words[number - 1] if 0 < number <= len(words) else "")
                status, stop = self.round(node.body)
                if stop:
                    return status

    def answered(self, node, reply, word):
        self.values["REPLY"] = reply
        if word is not None:
            self.values[node.name] = word

    def say(self, text, fd=2):
        os.write(fd, text.encode())

    def width(self):
        """Columns of the terminal; 0 if there is none."""
        return os.get_terminal_size(self.terminal).columns if self.interactive else 0

    def menu(self, words):
        """Both shells line the words up in columns, but bash counts downwards and zsh to the right."""
        n, digits, longest = len(words), len(str(len(words))), max(map(len, words))
        text = ""
        if self.style == "zsh":
            wide, across = max(longest, 1) + digits + 4, n
            if self.width():
                across = max((self.width() - 1) // wide, 1)
                wide = (self.width() - 1) // across
            down = -(-n // across)
            for row in range(down):
                text += "".join(f"{i + 1}) {words[i]}".ljust(wide) for i in range(row, n, down)) + "\n"
            return text
        wide = longest + digits + 4
        down = -(-n // max((self.width() or 80) // wide, 1))
        down = n if down == 1 else down  # one row would do? then bash prefers one column
        for row in range(down):
            line = ""
            for i in range(row, n, down):
                line = line.ljust(i // down * wide)
                line += f"{i + 1:{len(str(down)) if i < down else digits}}) {words[i]}"
            text += line + "\n"
        return text

    def run_count(self, node):
        _, files = self.compound(node)
        with files:
            status = 0
            if self.style == "zsh":
                self.values["?"] = "0"
            value = self.part(node, 0)
            while value is not None:
                value = self.part(node, 1)  # read again before every round
                if not value:
                    break
                status, stop = self.round(node.body)
                if stop:
                    return status
                value = self.part(node, 2)  # also after "continue"
            return 1 if value is None else status

    def part(self, node, which):
        """The value of the start, the test or the step. An empty one counts as 1, a broken one as None."""
        if not node.parts[which].strip():
            return 1
        try:
            return self.expander().math(node.parts[which])
        except ShellError as error:
            if self.style == "zsh":
                raise  # zsh gives up on the whole line, bash only on this loop
            self.complain(error)
            return None

    # ---- (( ... )) and [[ ... ]]: tests that are part of the grammar, not commands
    def run_arith(self, node):
        """Any number but 0 means yes, so here 0 becomes the status 1."""
        _, files = self.compound(node)
        with files:
            try:
                return int(self.expander().math(node.text) == 0)
            except ShellError as error:
                return self.complain(error, 1 if self.style == "bash" else 2)

    def run_test(self, node):
        _, files = self.compound(node)
        with files:
            if self.check(node.check):
                return 0
            return 2 if self.bad_pattern and self.style == "bash" else 1

    def check(self, test):
        op, *sides = test
        if op == "(":
            return self.check(sides[0])
        if op == "!":
            return not self.check(sides[0])
        if op == "&&":
            return self.check(sides[0]) and self.check(sides[1])
        if op == "||":
            return self.check(sides[0]) or self.check(sides[1])
        self.bad_pattern = False
        left = self.value_of(sides[0])  # not split and not matched, so it needs no quotes
        if len(sides) == 1:
            return self.do_test(op, left) == 0
        if op in ("=", "==", "!="):
            return self.like(left, sides[1]) == (op != "!=")
        if op == "=~":
            quoted = self.style == "bash"  # in bash, quotes switch the special characters off
            pattern = "".join(re.escape(c) if quoted and k == "quoted" else c for k, c in self.marked(sides[1]))
            try:
                return self.found(re.search(pattern, left))
            except re.error:
                self.bad_pattern = True
                return bool(self.complain(f"[[: cannot read the pattern {pattern}", 0))
        right = self.value_of(sides[1])
        if op in ("<", ">"):
            return left < right if op == "<" else left > right
        try:  # -eq and its friends compare numbers, and "n + 1" is one
            a, b = (Math(text, self.values, self.style).value() for text in (left, right))
        except ShellError as error:
            if self.style == "zsh":
                raise
            return bool(self.complain(error, 0))
        return {"-eq": a == b, "-ne": a != b, "-lt": a < b, "-le": a <= b, "-gt": a > b, "-ge": a >= b}[op]

    def found(self, match):
        """Keep the pieces: ${BASH_REMATCH[1]} in bash, $match[1] in zsh."""
        whole, pieces = ("BASH_REMATCH", "BASH_REMATCH") if self.style == "bash" else ("MATCH", "match")
        if self.style == "bash" or match and match.groups():  # after a failure, zsh keeps the old ones
            for name in [name for name in self.values if name.startswith(pieces + "[")]:
                del self.values[name]
        if match:
            groups = [group or "" for group in match.groups()]
            self.values |= {f"{pieces}[{i}]": group for i, group in enumerate(groups, 1)}
            if groups and self.style == "zsh":
                self.values[pieces] = " ".join(groups)
            self.values[whole] = match[0]
        elif self.style == "bash":
            self.values.pop(whole, None)
        return bool(match)

    def run_while(self, node):
        _, files = self.compound(node)
        with files:
            status = 0
            while True:
                self.loops += 1
                try:
                    going = self.holds(node.test) != node.until
                except Leave as leave:
                    if leave.loops > 1:
                        raise Leave(leave.loops - 1, leave.go_on, leave.status) from None
                    if leave.go_on:
                        continue
                    return 0
                finally:
                    self.loops -= 1
                if not going:
                    return status
                status, stop = self.round(node.body)
                if stop:
                    return status

    def round(self, body):
        """Run a loop's body once. Returns the status, and whether the loop is over."""
        self.loops += 1
        try:
            status = self.run(body)
        except Leave as leave:
            if leave.loops > 1 and self.loops > 1:
                raise Leave(leave.loops - 1, leave.go_on, leave.status) from None
            return leave.status, not leave.go_on
        finally:
            self.loops -= 1
        self.values["?"] = str(status)
        return status, False

    def run_case(self, node):
        last, files = self.compound(node)
        with files:
            text, status, falls = self.value_of(node.word), 0, False
            for patterns, body, ending in node.clauses:
                if falls or any(self.fits(text, pattern) for pattern in patterns):
                    falls = ending == ";&"  # go on with the next body, without a test
                    self.disposable = last and not falls
                    status = self.run(body) if body.items else 0
                    if not falls:
                        break
            return status

    def fits(self, text, pattern):
        return self.like(text, pattern)

    def like(self, text, pattern):
        return bool(self.expander().pattern(self.marked(pattern)).fullmatch(text))

    # ---- processes
    def fork(self):
        """Copy the shell. With job control, the child also joins the pipeline's group."""
        pid = os.fork()
        if self.interactive:
            member = pid or os.getpid()
            self.group = self.group or member
            with contextlib.suppress(OSError):  # both sides do this: whoever is first wins the race
                os.setpgid(member, self.group)
            if pid == 0:
                if not self.background:
                    os.tcsetpgrp(self.terminal, self.group)
                for s in (signal.SIGINT, signal.SIGQUIT, signal.SIGTSTP, signal.SIGTTIN, signal.SIGTTOU):
                    signal.signal(s, signal.SIG_DFL)
        if pid == 0:
            self.interactive = False
        return pid

    def finish(self, node):
        """What a child does with its life: one command, then the end."""
        self.disposable = True
        self.forget_loops(node)
        try:
            status = self.run(node)
        except ShellError as error:
            status = self.complain(error)
        except Leave:  # a copy cannot leave a loop of the original
            status = 0
        os._exit(status)

    def forget_loops(self, node):
        """In bash, ( ... ) and { ... } | in a copy no longer know the loop around them; a plain command does."""
        if self.style == "bash" and not isinstance(node, Simple):
            self.loops = 0

    def start_pipeline(self, parts, background=False):
        outer, self.group, self.background, self.disposable = self.group, None, background, False
        reader, pids, status, leave = None, [], 0, None
        for part in parts:
            last = part is parts[-1]
            if last and len(parts) > 1 and self.style == "zsh" and not background:
                try:
                    status = self.run_here(part, reader)  # zsh: the shell itself is the last stage
                except Leave as signal_to_loop:
                    leave = signal_to_loop
                reader = None
                break
            after, writer = (None, None) if last else os.pipe()
            pid = self.fork()
            if pid == 0:
                if reader is not None:
                    os.dup2(reader, 0)
                if writer is not None:
                    os.dup2(writer, 1)
                for fd in (reader, writer, after):
                    if fd is not None:
                        os.close(fd)  # an extra writing end would keep the reader waiting for ever
                self.piped = (reader is not None, writer is not None)
                self.finish(part)
            pids.append(pid)
            for fd in (reader, writer):
                if fd is not None:
                    os.close(fd)
            reader = after
        group, self.group, self.background = self.group, outer, False
        if background:
            self.jobs.append((group, pids, "running"))
            return 0
        ended = self.wait(group, pids)
        if leave:
            raise leave
        return status if self.style == "zsh" and len(parts) > 1 else ended

    def run_here(self, node, reader):
        saved = os.dup(0)
        os.dup2(reader, 0)
        os.close(reader)
        self.piped = (True, False)
        try:
            return self.run(node)
        finally:
            os.dup2(saved, 0)
            os.close(saved)

    def wait(self, group, pids):
        """Sleep until every process has ended, or one was stopped by Ctrl-Z."""
        status = 0
        for i, pid in enumerate(pids):
            _, code = os.waitpid(pid, os.WUNTRACED if self.interactive else 0)
            if os.WIFSTOPPED(code):
                if self.jobs and self.jobs[-1][0] == group:  # zsh style: its last stage was stopped too
                    pids = pids[i:] + self.jobs.pop()[1]
                else:
                    os.write(2, f"\n[{len(self.jobs) + 1}] stopped\n".encode())
                    pids = pids[i:]
                self.jobs.append((group, pids, "stopped"))
                status = 128 + os.WSTOPSIG(code)
                break
            status = 128 + os.WTERMSIG(code) if os.WIFSIGNALED(code) else os.WEXITSTATUS(code)
        if self.interactive:
            os.tcsetpgrp(self.terminal, os.getpgrp())  # take the terminal back
            if self.loops and os.WIFSTOPPED(code):
                raise Leave(self.loops, go_on=False)  # Ctrl-Z freezes one command, but ends the loop
            if self.loops and status == 128 + signal.SIGINT:
                raise KeyboardInterrupt  # Ctrl-C reached only the child: the loop must end as well
        return status

    def capture(self, text):
        """$(...): run it in a copy of the shell and collect what it writes."""
        reader, writer = os.pipe()
        pid = os.fork()
        if pid == 0:
            self.interactive, self.disposable = False, True
            os.dup2(writer, 1)
            os.close(reader)
            os.close(writer)
            try:
                os._exit(self.run_text(text))
            except Leave:
                os._exit(0)
        os.close(writer)
        with open(reader, "rb") as pipe:
            output = pipe.read()
        self.sub_status = os.WEXITSTATUS(os.waitpid(pid, 0)[1])
        return output.decode(errors="replace")

    # ---- redirections
    @contextlib.contextmanager
    def redirected(self, redirs, piped=(False, False)):
        """Point 0 and 1 at files; afterwards point them back."""
        opened, saved, helpers = {0: [], 1: []}, {}, []
        try:
            for op, word in redirs:
                names = self.expander().expand([word])
                if len(names) != 1:
                    raise BadFile("ambiguous redirect")
                how = (
                    os.O_RDONLY
                    if op == "<"
                    else os.O_WRONLY | os.O_CREAT | (os.O_APPEND if op == ">>" else os.O_TRUNC)
                )
                opened[int(op != "<")].append(os.open(names[0], how, 0o666))
            for fd, files in opened.items():
                if not files:
                    continue
                saved[fd] = os.dup(fd)
                everyone = ([os.dup(fd)] if piped[fd] else []) + files
                if self.style == "zsh" and len(everyone) > 1:
                    helpers.append(self.fan(fd, everyone))  # zsh "multios": a helper copies to all
                else:
                    os.dup2(files[-1], fd)  # bash: each one replaces the one before
                for f in everyone:
                    os.close(f)
            yield helpers
        except OSError as error:
            raise BadFile(f"{error.strerror}: {error.filename}") from None
        finally:
            for fd, old in saved.items():
                os.dup2(old, fd)
                os.close(old)
            for pid in helpers:
                os.waitpid(pid, 0)

    def fan(self, fd, everyone):
        reader, writer = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(writer if fd else reader)
            if fd:
                os.close(1)
            for source in [reader] if fd else everyone:
                while data := os.read(source, 65536):
                    for target in everyone if fd else [writer]:
                        os.write(target, data)
            os._exit(0)
        os.dup2(writer if fd else reader, fd)
        os.close(reader)
        os.close(writer)
        return pid

    # ---- one simple command
    def expander(self):
        return Expander(self.style, self.values, self.capture, lambda: os.listdir("."))

    def value_of(self, word):
        """The right side of x=...: no splitting and no matching."""
        return "".join(c for _, c in self.marked(word))

    def marked(self, word):
        """One word after tilde and variables, still as marked characters."""
        found = []
        order = ("tilde", "variables")
        Expander(self.style, self.values, self.capture, list, order).expand([word], lambda _, words: found.append(words))
        return found[-1][0]

    def run_simple(self, node):
        piped, self.piped = self.piped, (False, False)
        disposable, self.disposable = self.disposable, False
        self.sub_status = 0
        words = self.expander().expand(node.words)
        assigns = {name: self.value_of(word) for name, word in node.assigns}
        with self.redirected(node.redirs, piped) as helpers:
            if not words:
                self.values |= assigns
                return self.sub_status
            plain = words[0] == "command" and len(words) > 1  # "command ls" skips functions
            words = words[plain:]
            # Who answers to this name? First a function, then a built-in, then a file.
            action = None if plain else self.functions.get(words[0])
            builtin = self.bracket if words[0] == "[" else getattr(self, "do_" + words[0], None)
            if action is None and builtin is None:
                return self.start_program(words, assigns, disposable and not helpers)
            before, loops = dict(self.values), self.loops
            self.values |= assigns
            if action is not None and self.style == "bash":
                self.loops = 0  # in bash a function cannot leave its caller's loop
            try:
                return builtin(*words[1:]) if action is None else self.run(action)
            finally:
                self.loops = loops
                for name in assigns:
                    self.values[name] = before.get(name, "")

    def find(self, name):
        if "/" in name:
            return name
        if not os.access(self.hashed.get(name, ""), os.X_OK):  # remembered from last time?
            for folder in self.values.get("PATH", "").split(":"):
                file = os.path.join(folder, name)
                if os.path.isfile(file) and os.access(file, os.X_OK):
                    self.hashed[name] = file
                    break
            else:
                return None
        return self.hashed[name]

    def start_program(self, words, assigns, disposable):
        file = self.find(words[0])
        outer = self.group  # set when this program is the last stage of a pipeline in zsh style
        pid = 0 if disposable else self.fork()
        if pid == 0:
            if file is None:
                os._exit(self.complain(f"command not found: {words[0]}", 127))
            try:
                os.execve(file, words, {n: self.values[n] for n in self.exported if n in self.values} | assigns)
            except OSError as error:
                os._exit(self.complain(f"{error.strerror}: {file}", 126))
        group, self.group = self.group, outer
        return self.wait(group, [pid])

    # ---- built-ins: they must run in the shell itself, because they change it or know its secrets
    def do_cd(self, where=None):
        try:
            os.chdir(where or self.values["HOME"])
        except OSError as error:
            return self.complain(f"cd: {error.strerror}: {where}")
        return 0

    def do_echo(self, *words):
        os.write(1, (" ".join(words) + "\n").encode())
        return 0

    def read_line(self):
        """One line, and whether it was whole or cut off by the end of the input."""
        line = b""
        while (c := os.read(0, 1)) not in (b"", b"\n"):  # one byte at a time: the rest is not ours
            line += c
        return line.decode(errors="replace"), c == b"\n"

    def do_read(self, name="REPLY"):
        line, whole = self.read_line()
        self.values[name] = line.strip()
        return int(not whole)

    def do_export(self, *names):
        for item in names:
            name, equals, value = item.partition("=")
            self.exported.add(name)
            if equals:
                self.values[name] = value
        return 0

    def do_true(self, *_):
        return 0

    def do_false(self, *_):
        return 1

    def do_break(self, loops=1, go_on=False):
        if not self.loops:
            if self.style == "zsh":
                raise ShellError("break: not in a loop")  # zsh gives up on the whole line
            return self.complain("break: only meaningful in a loop", 0)
        raise Leave(int(loops), go_on)

    def do_continue(self, loops=1):
        return self.do_break(loops, go_on=True)

    def bracket(self, *args):
        """[ is a command like any other. The ] is just its last word."""
        return self.do_test(*args[:-1]) if args[-1:] == ("]",) else self.complain("[: missing ]", 2)

    def do_test(self, *args):
        if len(args) > 1 and args[0] == "!":
            return {0: 1, 1: 0}.get(self.do_test(*args[1:]), 2)
        if len(args) < 2:
            return int(not args or not args[0])
        if len(args) == 2:
            checks = {"-n": bool, "-z": lambda s: not s, "-f": self.is_file, "-d": os.path.isdir, "-e": os.path.exists}
            return int(not checks[args[0]](args[1])) if args[0] in checks else self.complain(f"[: what is {args[0]}?", 2)
        if len(args) > 3:
            return self.complain("[: too many arguments", 2)
        a, how, b = args
        if how in ("=", "!="):
            return int((a == b) != (how == "="))
        try:
            a, b = int(a), int(b)
            return int(not {"-eq": a == b, "-ne": a != b, "-lt": a < b, "-le": a <= b, "-gt": a > b, "-ge": a >= b}[how])
        except (ValueError, KeyError):
            return self.complain("[: that is not a comparison", 2)

    def is_file(self, name):
        return os.path.isfile(name)

    def do_exit(self, status=None):
        sys.stdout.flush()
        os._exit(int(status or self.values["?"]))

    def do_type(self, name):
        kind = (
            "function" if name in self.functions else "built-in" if hasattr(self, "do_" + name) else self.find(name)
        )
        return self.do_echo(name, "is", kind) if kind else self.complain(f"{name} not found")

    def do_jobs(self):
        for i, (group, _, state) in enumerate(self.jobs, 1):
            self.do_echo(f"[{i}]", state, str(group))
        return 0

    def do_fg(self):
        return self.go_on(front=True)

    def do_bg(self):
        return self.go_on(front=False)

    def go_on(self, front):
        if not self.jobs or not self.interactive:
            return self.complain("no current job")
        group, pids, _ = self.jobs.pop()
        if front:
            os.tcsetpgrp(self.terminal, group)
        os.killpg(group, signal.SIGCONT)
        if front:
            return self.wait(group, pids)
        self.jobs.append((group, pids, "running"))
        return 0

    def tidy(self):
        """Before each prompt: collect the background processes that have ended."""
        for i, (group, pids, state) in reversed(list(enumerate(self.jobs))):
            left = [p for p in pids if os.waitpid(p, os.WNOHANG)[0] == 0]
            if left:
                self.jobs[i] = (group, left, state)
            else:
                del self.jobs[i]
                os.write(2, f"[{i + 1}] done\n".encode())


def prompt_loop(shell):
    with contextlib.suppress(ImportError):
        import readline  # noqa: F401  the line editor: one import gives editing and history
    for s in (signal.SIGQUIT, signal.SIGTSTP, signal.SIGTTIN, signal.SIGTTOU):
        signal.signal(s, signal.SIG_IGN)
    text = ""
    while True:
        try:
            shell.tidy()
            text += input("> " if text else "tinysh$ ") + "\n"
            shell.run_text(text)
        except NeedMore:
            continue  # ask for the next line, with the other prompt
        except KeyboardInterrupt:
            shell.values["?"] = "130"
            print()
        except EOFError:
            print()
            return
        text = ""


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # Python switches it off, and children would inherit that
    args = sys.argv[1:]
    style = "zsh" if "--zsh" in args else "bash"
    if "-c" in args:
        try:
            sys.exit(Shell(style).run_text(args[args.index("-c") + 1]))
        except NeedMore as error:
            sys.exit(f"tinysh: {error}")
    prompt_loop(Shell(style, interactive=os.isatty(0)))
'''
    # The page uses the very file that readers can download.
    tinysh = types.ModuleType("tinysh")
    sys.modules["tinysh"] = tinysh
    exec(compile(TINYSH, "tinysh.py", "exec"), tinysh.__dict__)  # noqa: S102

    LINE = "cat *.txt | grep $who > found"
    FILES = {
        "notes.txt": "ann likes tea\nbob naps\n",
        "todo.txt": "call ann\nbuy milk\n",
        "my plan.txt": "meet ann and bob\n",
    }

    # Every part of a shell: place in the picture, job, and where to find it in both sources.
    PARTS = {
        "startup": {"name": "Startup files", "x": 62, "y": 40, "optional": True,
            "what": "Your settings: ordinary shell code, run once before the loop begins.",
            "bash": "login shells read a profile, others <code>~/.bashrc</code>.", "bash_src": "shell.c: run_startup_files",
            "zsh": "always <code>~/.zshenv</code>, then more files in layers.", "zsh_src": "init.c: run_init_scripts"},
        "history": {"name": "History", "x": 185, "y": 40, "optional": True,
            "what": "Keeps old lines and replaces <code>!!</code> and friends in new ones.",
            "bash": "the History library that comes with Readline.", "bash_src": "bashhist.c, lib/readline/histexpand.c",
            "zsh": "its own code, working while characters are read.", "zsh_src": "hist.c: hend, histsubchar"},
        "editor": {"name": "Line editor", "x": 308, "y": 40, "optional": True,
            "what": "Lets you move, delete and paste before you press Enter. It hands over one finished line.",
            "bash": "Readline, a library that many programs share.", "bash_src": "bashline.c, lib/readline/readline.c",
            "zsh": "ZLE, a module loaded when the first prompt needs it.", "zsh_src": "Zle/zle_main.c: zleread"},
        "complete": {"name": "Completion", "x": 431, "y": 40, "optional": True,
            "what": "Answers the Tab key: what could stand here?",
            "bash": "a table from command names to rules.", "bash_src": "pcomplete.c, pcomplib.c",
            "zsh": "hundreds of shell functions that describe commands, on top of a C core.", "zsh_src": "Zle/compcore.c: do_completion; Completion/"},
        "modules": {"name": "Modules", "x": 554, "y": 40, "optional": True,
            "what": "Extra features that are loaded only when needed.",
            "bash": "single built-ins can be loaded from files.", "bash_src": "builtins/enable.def",
            "zsh": "a main idea of the design: even the line editor is one.", "zsh_src": "module.c: load_module, ensurefeature"},
        "hooks": {"name": "Traps\nand hooks", "x": 677, "y": 40, "optional": True,
            "what": "Your own code at special moments: a signal arrives, a prompt is due, the shell ends.",
            "bash": "<code>trap</code> and <code>PROMPT_COMMAND</code>.", "bash_src": "trap.c: run_pending_traps",
            "zsh": "<code>trap</code>, plus functions such as <code>precmd</code> and <code>preexec</code>.", "zsh_src": "utils.c: callhookfunc; signals.c: dotrap"},
        "input": {"name": "Input", "x": 62, "y": 150,
            "what": "Delivers characters from the keyboard, a file or a string, so the lexer needn't care which. Prints the prompt when it needs more.",
            "bash": "the lexer pulls character by character.", "bash_src": "parse.y: shell_getc; input.c",
            "zsh": "a stack of inputs, so an alias can be pushed in front.", "zsh_src": "input.c: ingetc, inputline"},
        "lexer": {"name": "Lexer", "x": 185, "y": 150,
            "what": "Cuts the characters into words and signs such as <code>|</code>. Only here do quotes decide what belongs together.",
            "bash": "marks each word with flags: quoted? has a <code>$</code>?", "bash_src": "parse.y: read_token, read_token_word",
            "zsh": "replaces each live <code>*</code> or <code>$</code> by a secret character, so quoted ones stay harmless.", "zsh_src": "lex.c: zshlex, gettok"},
        "parser": {"name": "Parser", "x": 308, "y": 150,
            "what": "Finds the structure: what is piped into what, what depends on what. Asks for another line if something is still open.",
            "bash": "made by the tool Yacc from a grammar; builds a tree.", "bash_src": "parse.y; make_cmd.c; command.h",
            "zsh": "written by hand; writes a row of numbers called wordcode.", "zsh_src": "parse.c: parse_event, par_list"},
        "expander": {"name": "Expander", "x": 431, "y": 150,
            "what": "Turns the words into their final form: variables, <code>$(…)</code>, braces, <code>~</code>, file names.",
            "bash": "braces first; values are split and matched again.", "bash_src": "subst.c: expand_word_list_internal",
            "zsh": "values first; they stay in one piece.", "zsh_src": "subst.c: prefork; glob.c: zglob"},
        "lookup": {"name": "Lookup", "x": 554, "y": 150,
            "what": "Who answers to the first word? A function, a built-in command, or a program found in PATH, whose place is then remembered.",
            "bash": "remembered places are kept in a hash table.", "bash_src": "findcmd.c: search_for_command; hashcmd.c",
            "zsh": "the same, and it can note whole folders at once.", "zsh_src": "exec.c: execcmd_exec, hashcmd"},
        "executor": {"name": "Executor", "x": 677, "y": 150,
            "what": "Walks through the structure and makes it happen, with <code>fork</code>, <code>pipe</code>, <code>dup2</code> and <code>execve</code>.",
            "bash": "one function per kind of tree node.", "bash_src": "execute_cmd.c: execute_command_internal, execute_pipeline",
            "zsh": "reads the numbers from left to right, and jumps for <code>if</code> and loops.", "zsh_src": "exec.c: execlist, execpline, execcmd_exec"},
        "alias": {"name": "Aliases", "x": 185, "y": 240, "optional": True,
            "what": "Swap one word for other text, before the parser sees it.",
            "bash": "only for the first word; off in scripts.", "bash_src": "parse.y: alias_expand_token; alias.c",
            "zsh": "also for words anywhere, and for file endings.", "zsh_src": "lex.c: exalias"},
        "vars": {"name": "Variables", "x": 431, "y": 240,
            "what": "Names and values. Exported ones are handed to every program that starts.",
            "bash": "one hash table per running function, searched from the inside out.", "bash_src": "variables.c: find_variable, bind_variable",
            "zsh": "one table; each variable brings its own functions to read and set it.", "zsh_src": "params.c: createparam, getsparam"},
        "builtins": {"name": "Functions,\nbuilt-ins", "x": 554, "y": 240,
            "what": "Commands that run inside the shell. <code>cd</code> must be here: a program could only move itself.",
            "bash": "each has a <code>.def</code> file with its code and help text.", "bash_src": "builtins/*.def",
            "zsh": "a table of names, options and C functions; modules add more.", "zsh_src": "builtin.c: execbuiltin"},
        "redir": {"name": "Redirections", "x": 677, "y": 240,
            "what": "Point the numbers 0, 1 and 2 at files, and point them back after a built-in command.",
            "bash": "keeps a list of how to undo each one.", "bash_src": "redir.c: do_redirections",
            "zsh": "may split one output over several files.", "zsh_src": "exec.c: addfd"},
        "jobs": {"name": "Jobs, signals,\nwaiting", "x": 677, "y": 330,
            "what": "Remembers what is running, gives the terminal to one group, waits, and collects each status.",
            "bash": "shell and child both set the group.", "bash_src": "jobs.c: make_child, waitchld, wait_for",
            "zsh": "the child sets it and reports back.", "zsh_src": "jobs.c: waitjobs; signals.c: wait_for_processes"},
    }  # fmt: skip
    LINKS = [
        ("M113 150H132", "", 0, 0), ("M236 150H255", "", 0, 0), ("M359 150H378", "", 0, 0), ("M482 150H501", "", 0, 0), ("M605 150H624", "", 0, 0),
        ("M677 172V217", "", 0, 0), ("M677 262V307", "", 0, 0), ("M625 335H62V173", "next line", 330, 328),
        ("M296 62C290 108 110 84 78 127", "", 0, 0), ("M62 62V127", "", 0, 0), ("M236 40H255", "", 0, 0), ("M380 40H361", "", 0, 0), ("M554 62V127", "", 0, 0), ("M677 62V127", "", 0, 0), ("M185 218V173", "", 0, 0), ("M431 218V173", "", 0, 0), ("M554 218V173", "", 0, 0),
    ]  # fmt: skip
    # Counted with wc -l on the files named in PARTS.
    SIZES = [
        ("Lexer and parser", 11755, 8343, "needed"), ("Expansion", 23229, 15020, "needed"), ("Execution", 10199, 10024, "needed"),
        ("Jobs and signals", 9291, 4659, "needed"), ("Variables", 10132, 8144, "needed"), ("Built-ins", 23862, 8960, "needed"),
        ("Line editor", 34261, 22759, "optional"), ("Completion and history", 7999, 27727, "optional"),
        ("Loadable extras", 12376, 23176, "optional"), ("Completion functions", 0, 109995, "optional"),
    ]  # fmt: skip
    CODES = ["END", "LIST", "SUBLIST", "PIPE", "REDIR", "ASSIGN", "SIMPLE", "TYPESET", "SUBSH", "CURSH"]
    # The tests of [[ ... ]] in the order of zsh's own list; the first one is number 3.
    CONDITIONS = ["=", "==", "!=", "<", ">", "-nt", "-ot", "-ef", "-eq", "-ne", "-lt", "-gt", "-le", "-ge", "=~"]
    # zsh replaces characters that still have power by secret ones above 127.
    SECRET = dict(zip("|$*(){},?~=[]-^#", "\x8e\x85\x87\x88\x8a\x8f\x90\x9a\x97\x98\x8d\x91\x92\x9b\x86\x84", strict=True))

    # Shared by the custom widgets.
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
    const C = { grey: "#8a8f98", typed: "#257de0", flow: "#d6409f", shell: "#e8650a", prog: "#8b5cf6", good: "#0f9d76", bad: "#e5383b" };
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
    """

    CORE = r"""
    // What each part passes to the others.
    const GIVES = {"startup": "options, aliases, variables and functions that all other parts use", "history": "the changed line to the lexer; old lines to the editor", "editor": "one finished line", "complete": "text that the editor inserts", "modules": "new commands and variables, as if they had always been there", "hooks": "commands for the executor", "input": "single characters", "lexer": "words and signs, one by one, whenever the parser asks", "parser": "a structure whose words are still as you typed them", "expander": "a list of final words", "lookup": "the one who will do the work, to the executor", "executor": "process numbers to the job part; words to a program or built-in", "alias": "other text, read again by the lexer", "vars": "values to the expander; exported ones to programs", "builtins": "a status, and changes inside the shell itself", "redir": "files in the right places, before the command starts", "jobs": "the status, as <code>$?</code>: it decides about <code>&&</code> and <code>||</code>"};
    // The race: which steps can come next, and does the order chosen so far break something?
    const WAYS = ["only the child", "only the shell", "both (bash)", "child, and the shell waits (zsh)"];
    const plan = way => {
      const child = way !== WAYS[1], shell = way === WAYS[1] || way === WAYS[2], wait = way === WAYS[3], E = [];
      const add = (id, who, text, after = []) => { const mine = E.filter(e => e.who === who).at(-1); E.push({ id, who, text, after: [...after, ...(mine ? [mine.id] : [])] }); };
      add("forkA", "shell", "fork cat"); if (child) add("cA", "cat", "put me in a new group", ["forkA"]); add("goA", "cat", "become the program", ["forkA"]); if (shell) add("sA", "shell", "put cat in a new group");
      if (wait) add("w", "shell", "wait for cat's report", ["cA"]); add("forkB", "shell", "fork sort"); if (child) add("cB", "sort", "put me in cat's group", ["forkB"]); add("goB", "sort", "become the program", ["forkB"]); if (shell) add("sB", "shell", "put sort in cat's group"); return E;
    };
    const ready = (P, done) => P.filter(e => !done.includes(e.id) && e.after.every(a => done.includes(a))).map(e => e.id);
    const judge = (P, done) => {
      let A = false, B = false;
      for (const id of done) {
        if (id === "cA" || id === "sA") A = true;
        if (id === "cB" || id === "sB") { if (!A) return "sort wants to join cat's group, but that group doesn't exist yet."; B = true; }
        if (id === "goA" && !A) return "cat already runs, but still in the shell's group. Ctrl-Z or Ctrl-C now would miss it, or hit the wrong processes.";
        if (id === "goB" && !B) return "sort already runs, but still in the shell's group.";
      }
      return "";
    };
    const count = P => { let all = 0, bad = 0; const walk = done => { const next = ready(P, done); if (!next.length) { all++; if (judge(P, done)) bad++; return; } next.forEach(n => walk([...done, n])); }; walk([]); return [all, bad]; };
    const html = (cls, text = "", tag = "div") => { const n = document.createElement(tag); n.className = cls; n.innerHTML = text; return n; };
    const box = (cls, ...kids) => { const n = html(cls); n.append(...kids); return n; };
    const choices = (bar, names, act) => names.map(n => { const b = button(n, () => act(n)); b.dataset.k = n; bar.append(b); return b; });
    const mark = (list, name) => list.forEach(b => b.setAttribute("aria-pressed", b.dataset.k === name));
    const safe = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
    const svgOf = (w, h) => make("svg", { viewBox: `0 0 ${w} ${h}` });
    const label = (x, y, text, more = {}) => make("text", { x, y, "text-anchor": "middle", ...more }, text);
    const player = (n, draw, first = 0) => {
      let t = first; const slide = document.createElement("input"); Object.assign(slide, { type: "range", min: 0, max: n - 1, step: 1 }); slide.setAttribute("aria-label", "step");
      const go = v => { t = clamp(v, 0, n - 1); slide.value = t; back.disabled = t === 0; next.disabled = t === n - 1; draw(t); };
      const back = button("◀ Back", () => go(t - 1)), next = button("Next ▶", () => go(t + 1)); slide.addEventListener("input", () => go(+slide.value));
      return [box("bar", back, next, slide), () => go(t)];
    };
    // A tree node or one number of zsh's wordcode; `each` hears about every one.
    const treeNode = (t, each) => { const n = html("node"); n.append(html("", `<b>${safe(t.name)}</b>${t.note ? ` <span class="soft">${safe(t.note)}</span>` : ""}`)); each(n, t.span); (t.kids || []).forEach(k => n.append(treeNode(k, each))); return n; };
    const numberRow = ([v, what], i) => html("num", `<i>${i}</i><code>${v}</code><span>${safe(what)}</span>`);
    const VIEWS = {
      // Section 5: one command after the other, in the text and in the shell's own form of it.
      flow({ el, model }) {
        const { text, steps, end, tree, code, style } = model.get("data"), line = html("line code"), form = html("half", style === "bash" ? "<b>bash follows pointers in its tree</b>" : "<b>zsh moves through its numbers</b>"), call = html("call"), vars = html("vars"), screen = html("screen"), spots = [], rows = html("rows tall");
        const chars = [...text].map(c => { const s = html("", c === "\n" ? "\n" : safe(c), "span"); line.append(s); return s; }); if (tree) form.append(treeNode(tree, (n, s) => spots.push([n, s]))); else { code.forEach((c, i) => { const r = numberRow(c, i); rows.append(r); spots.push([r, [i, i]]); }); form.append(rows); }
        const [bar, start] = player(steps.length, t => draw(t)); el.append(bar, call, box("pair", box("half", line, vars, screen), form));
        const draw = t => { const s = steps[t], p = steps[t - 1], [a, b] = s.at; chars.forEach((c, i) => c.classList.toggle("on", i >= a && i < b));
          spots.forEach(([n, v], i) => n.classList.toggle("on", tree ? v[0] >= a && v[1] <= b : i === s.row)); if (!tree && s.row >= 0) { const r = spots[s.row][0]; rows.scrollTop = r.offsetTop - rows.offsetTop - 90; }
          const over = p && s.row > p.row && p.row >= 0 ? code.slice(p.row + 1, s.row).filter(c => c[1].startsWith("SIMPLE")).length : 0, jump = tree || !p || s.row < 0 || p.row < 0 ? "" : s.row <= p.row ? ` <b style="color:${C.flow}">↑ back from number ${p.row} to ${s.row}</b>` : over ? ` <b style="color:${C.flow}">↓ skips from number ${p.row} to ${s.row}</b>` : "";
          call.innerHTML = `<span class="soft">${t + 1}/${steps.length}</span> <code>${safe(text.slice(a, b).replace(/\s+/g, " "))}</code> ${safe(s.say)}.${s.where ? ` <span class="soft">(${s.where})</span>` : ""}${jump}${t === steps.length - 1 ? ` <b>${end}</b>` : ""}`;
          vars.innerHTML = Object.entries(s.known).map(([k, v]) => `<span class="chip" style="${p && p.known[k] !== v ? `border-color:${C.flow}` : ""}">${k}=<span style="color:${C.flow}">${safe(v)}</span></span>`).join(" ") || '<span class="soft">no variables yet</span>'; screen.innerHTML = `<span class="soft">On the screen:</span>\n${safe(s.screen).trimEnd()}`; };
        start();
      },
      // Section 1: every part of a shell; click one to see what it does and where it lives.
      map({ el, model }) {
        const parts = model.get("data").parts, links = model.get("data").links; let who = "bash", on = "lexer";
        const bar = box("bar"), svg = svgOf(740, 372), say = html("card"); const pick = choices(bar, ["bash", "zsh"], n => { who = n; draw(); }); bar.append(html("soft", "Dashed parts are optional: a shell works without them.", "span")); el.append(bar, svg, say);
        const draw = () => {
          mark(pick, who); svg.replaceChildren();
          const defs = make("defs"), m = make("marker", { id: "tip", viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }); m.append(make("path", { d: "M0 0L8 4L0 8z", fill: C.grey })); defs.append(m); svg.append(defs);
          for (const [d, text, x, y] of links) { svg.append(make("path", { d, fill: "none", stroke: C.grey, "stroke-width": 1.6, "marker-end": "url(#tip)" })); if (text) svg.append(label(x, y, text)); }
          for (const [id, p] of Object.entries(parts)) {
            const live = id === on, g = make("g"), lines = p.name.split("\n"); g.append(make("rect", { x: p.x - 51, y: p.y - 21, width: 102, height: 42, rx: 9, class: "box", stroke: live ? C.shell : p.optional ? C.grey : C.typed, "stroke-width": live ? 4 : 2, "stroke-dasharray": p.optional ? "5 4" : "none" }));
            lines.forEach((t, i) => g.append(label(p.x, p.y + 4 + (i - (lines.length - 1) / 2) * 14, t, { class: "name" }))); press(g, () => { on = id; draw(); }); g.setAttribute("aria-label", p.name); svg.append(g);
          }
          const p = parts[on];
          say.innerHTML = `<b>${p.name.replace("\n", " ")}</b>${p.optional ? " (optional)" : ""}. ${p.what}<br><span class="soft">Hands on:</span> ${GIVES[on]}<br><span class="soft">In ${who}:</span> ${p[who]}<br><span class="soft">Source:</span> <code>${p[who + "_src"]}</code>`;
        };
        draw();
      },
      // Section 2: the same line as text, as a tree and as a row of numbers.
      parse({ el, model }) {
        const { text, tree, code, strings } = model.get("data"); let at = tree.span, picked = null;
        const line = html("line"), left = html("half", "<b>bash builds a tree</b>"), right = html("half", "<b>zsh writes one row of numbers</b>"), say = html("say soft"); const chars = [...text].map(c => { const s = html("", c === " " ? "&nbsp;" : c === "\n" ? "↵" : safe(c), "span"); line.append(s); return s; });
        const spots = [], touch = (n, span) => { const go = () => { at = span; paint(); }; n.addEventListener("pointerenter", go); n.addEventListener("click", e => { e.stopPropagation(); go(); }); n.tabIndex = 0; n.addEventListener("focus", e => { if (e.target === n) go(); }); spots.push([n, span]); };
        left.append(treeNode(tree, touch)); const rows = html("rows");
        code.forEach((c, i) => { const r = numberRow(c, i); touch(r, [c[2], c[3]]); rows.append(r); });
        right.append(code.length ? rows : html("soft", "Functions are left out here.")); if (strings) right.append(html("soft", `Longer words are kept in one text at the end: <code>${safe(strings)}</code>`)); el.append(line, box("pair", left, right), say);
        const paint = () => { chars.forEach((c, i) => c.classList.toggle("on", i >= at[0] && i < at[1])); spots.forEach(([n, s]) => n.classList.toggle("on", s[0] >= at[0] && s[1] <= at[1] && s[1] > s[0])); say.textContent = `Lit up: “${text.slice(...at).trim()}” in all three forms.`; };
        paint();
      },
      // Section 3: the words after every stage, in both shells.
      expand({ el, model }) {
        const { sides } = model.get("data"); const names = { typed: "typed by you", value: "came out of $x, or a file name", command: "came out of $(…)", quoted: "protected" }, tint = { typed: C.typed, value: C.flow, command: C.flow, quoted: C.grey };
        el.append(html("bar", Object.entries(names).filter(([k]) => k !== "command").map(([k, v]) => `<span><i class="dot" style="background:${tint[k]}"></i> ${k === "value" ? "came out of $x, $(…) or a file name" : v}</span>`).join("")));
        el.append(box("pair", ...Object.entries(sides).map(([who, side]) => { const col = html("half", `<b>${who}</b>`);
          side.steps.forEach((s, i) => { const same = i && JSON.stringify(s.words) === JSON.stringify(side.steps[i - 1].words), r = html("stage" + (same ? " same" : ""), `<div class="soft">${s.stage}${same ? " (no change)" : ""}</div>`); if (!same) r.append(html("chips", s.words.map(w => `<span class="chip">${w.map(([k, t]) => k.includes("$") ? `<u>${safe(t)}</u>` : `<span style="color:${tint[k]}">${safe(t).replace(/ /g, "␣").replace(/\n/g, "↵")}</span>`).join("") || "<em>empty</em>"}</span>`).join(""))); col.append(r); });
          col.append(html("end", side.error ? `<b style="color:${C.bad}">✗</b> ${safe(side.error)}` : `<b style="color:${C.good}">✓</b> ${side.count} word${side.count === 1 ? "" : "s"}`)); return col; })));
      },
      // Section 4: processes, their open files, and one system call at a time.
      machine({ el, model }) {
        const { log, end } = model.get("data"), svg = svgOf(740, 330), call = html("call"), screen = html("screen");
        const [bar, start] = player(log.length, t => draw(t), Math.min(log.length - 1, model.get("data").first || 0)); el.append(bar, call, svg, screen);
        const draw = t => {
          const s = log[t], ids = Object.keys(s.procs), W = 740 / Math.max(ids.length, 4); svg.replaceChildren(); const places = [];
          for (const p of ids) for (const v of Object.values(s.procs[p].fd)) { const k = v.replace(/ (in|out)$/, ""); if (!places.includes(k)) places.push(k); }
          places.sort((a, b) => (a === "terminal" ? -1 : b === "terminal" ? 1 : a.startsWith("pipe") - b.startsWith("pipe") || (a < b ? -1 : 1))); const P = Math.min(150, 740 / Math.max(places.length, 1)), px = i => 370 + (i - (places.length - 1) / 2) * P;
          ids.forEach((p, i) => { const q = s.procs[p], x = (i + 0.5) * W + (740 - W * ids.length) / 2, me = +p === s.pid, ink = +p === 100 ? C.shell : C.prog, w = Math.min(W - 10, 168); const fds = Object.entries(q.fd), sw = Math.min(26, (w - 8) / Math.max(fds.length, 1));
            fds.forEach(([n, v], j) => { const k = v.replace(/ (in|out)$/, ""), fx = x + (j - (fds.length - 1) / 2) * sw, tx = px(places.indexOf(k)) + (v.endsWith(" in") ? -22 : v.endsWith(" out") ? 22 : 0); svg.append(make("path", { d: `M${fx} 112 C${fx} 190 ${tx} 180 ${tx} 262`, fill: "none", stroke: k.startsWith("pipe") ? C.flow : C.grey, "stroke-width": me ? 2.6 : 1.2, "stroke-opacity": me ? 1 : 0.6 })); });
            svg.append(make("rect", { x: x - w / 2, y: 14, width: w, height: 76, rx: 10, class: "box", stroke: ink, "stroke-width": me ? 4 : 1.8, "stroke-dasharray": q.state === "ended" ? "4 4" : "none" }), label(x, 38, q.name.length * 7 > w ? q.name.slice(0, Math.floor(w / 7.4)) + "…" : q.name, { class: "name" }), label(x, 58, `process ${p}`), label(x, 76, q.state === "ended" ? "ended" : ""));
            fds.forEach(([n], j) => { const fx = x + (j - (fds.length - 1) / 2) * sw; svg.append(make("rect", { x: fx - sw / 2 + 1, y: 92, width: sw - 2, height: 20, rx: 4, class: "box", stroke: ink }), label(fx, 106, n)); }); });
          places.forEach((k, i) => { const pipe = k.startsWith("pipe"); svg.append(make("rect", { x: px(i) - P / 2 + 6, y: 262, width: P - 12, height: 32, rx: pipe ? 16 : 5, class: "box", stroke: pipe ? C.flow : C.grey, "stroke-width": 2 }), label(px(i), 282, k.length > P / 7.5 ? k.slice(0, Math.floor(P / 7.5) - 1) + "…" : k)); if (pipe) svg.append(label(px(i) - 24, 310, "in"), label(px(i) + 24, 310, "out")); });
          const last = t === log.length - 1; call.innerHTML = `<span class="soft">${t + 1}/${log.length}</span> <b style="color:${s.pid === 100 ? C.shell : C.prog}">${s.pid === 100 ? "shell" : "process " + s.pid}</b> <code>${safe(s.call)}</code> ${safe(s.why)}.${last && end ? ` <b>${end}</b>` : ""}`; screen.innerHTML = `<span class="soft">On the screen:</span> ${safe(s.screen).trimEnd() || "nothing yet"}`;
        };
        start();
      },
      // Section 4: which of several things called "ls" answers?
      lookup({ el }) {
        const HAVE = [["alias", "an alias"], ["function", "a function"], ["builtin", "a built-in"], ["file", "a file in PATH"]], FORMS = { "ls": 0, "\\ls": 1, "command ls": 2, "/bin/ls": 3 }; const own = new Set(["alias", "function", "file"]); let form = "ls";
        const bar = box("bar", html("soft", "There is", "span")), bar2 = box("bar", html("soft", "You type", "span")), row = html("ladder"), say = html("say"); const chips = HAVE.map(([k, t]) => { const b = button(t, () => { own.has(k) ? own.delete(k) : own.add(k); draw(); }); b.dataset.k = k; bar.append(b); return b; }), f = choices(bar2, Object.keys(FORMS), n => { form = n; draw(); }); bar.append(html("soft", "called ls.", "span")); el.append(bar, bar2, row, say);
        const draw = () => { chips.forEach(b => b.setAttribute("aria-pressed", own.has(b.dataset.k))); mark(f, form); const skip = [[], ["alias"], ["alias*", "function"], ["alias", "function", "builtin"]][FORMS[form]]; let found = null;
          row.innerHTML = HAVE.map(([k, t]) => { const passed = skip.some(s => s.startsWith(k)); let c = "", w = ""; if (found) w = "not reached"; else if (passed) w = "skipped"; else if (!own.has(k)) w = "none"; else { found = k; c = "hit"; w = "answers"; } return `<div class="${c}"><b>${t.replace(/^an? /, "")}</b><br>${w}</div>`; }).join("<span>→</span>");
          const why = { alias: "The lexer swaps the text before the parser even sees it.", function: "The shell runs the stored tree itself.", builtin: "The shell runs its own code: no new process.", file: form === "/bin/ls" ? "The slash says exactly which file, so nothing is searched." : "The shell walks through PATH once, then remembers the place in a table." }; say.textContent = (found ? why[found] : "command not found, status 127.") + (form === "command ls" && own.has("builtin") ? " That is bash; zsh is stricter: its command also skips built-ins and takes the file." : ""); };
        draw();
      },
      // Section 6: who owns the terminal? The keyboard only reaches one group.
      jobs({ el }) {
        let jobs = [], front = 0, n = 0, news = "The shell owns the terminal and waits for a line."; const svg = svgOf(740, 235), say = html("say"), bar = box("bar", html("soft", "Type", "span")), bar2 = box("bar", html("soft", "Press", "span")), bar3 = box("bar", html("soft", "Meanwhile", "span"));
        const add = (names, bg, reads) => { n++; const j = { id: n, names, state: "runs", reads, pid: 100 + n * 10 }; jobs.push(j); if (bg) news = `Job ${n} gets its own group, but not the terminal. The shell prints the next prompt at once.`; else { front = n; news = `The new processes form group ${j.pid}, and the shell hands them the terminal. It sleeps in waitpid.`; } if (bg && reads) { j.state = "stopped"; news = `cat reads the keyboard, but its group doesn't own the terminal. The kernel stops it with SIGTTIN.`; } draw(); };
        const cur = () => jobs.find(j => j.id === front), last = () => [...jobs].reverse().find(j => j.state === "stopped") || jobs.at(-1), drop = j => { jobs = jobs.filter(k => k !== j); if (front === j.id) front = 0; };
        const B = [button("sort big | uniq", () => add(["sort", "uniq"], false, false)), button("sort big | uniq &", () => add(["sort", "uniq"], true, false)), button("cat &", () => add(["cat"], true, true)), button("fg", () => { const j = last(); j.state = "runs"; front = j.id; news = `The shell gives the terminal to group ${j.pid} and sends it SIGCONT: go on.`; draw(); }), button("bg", () => { const j = last(); if (j.reads) news = "SIGCONT wakes cat, it reads the keyboard again, and SIGTTIN stops it again."; else { j.state = "runs"; news = `SIGCONT wakes group ${j.pid}, but the shell keeps the terminal.`; } draw(); })];
        const K = [button("Ctrl-C", () => { const j = cur(); if (j) { drop(j); news = `The kernel sends SIGINT to every process of group ${j.pid}. They end; the shell, in another group, survives and takes the terminal back.`; } else news = "Only the shell is in front. It catches SIGINT, throws the half-typed line away and prints a new prompt."; draw(); }), button("Ctrl-Z", () => { const j = cur(); if (j) { j.state = "stopped"; front = 0; news = `SIGTSTP freezes the whole group ${j.pid}. waitpid reports “stopped”, and the shell takes the terminal back.`; } else news = "The shell ignores SIGTSTP: who would wake it up again?"; draw(); })];
        const M = [button("a running job finishes", () => { const j = cur() || jobs.find(k => k.state === "runs"); drop(j); news = `The kernel sends SIGCHLD to the shell, which collects the status${"."} Without this step the dead process would stay in the kernel's list as a “zombie”.`; draw(); })]; bar.append(...B); bar2.append(...K); bar3.append(...M); el.append(bar, box("bar", ...bar2.childNodes, ...bar3.childNodes), svg, say);
        const draw = () => { const busy = !!cur(); B.forEach((b, i) => { b.disabled = busy || (i > 2 ? !jobs.length : jobs.length > 3); }); M[0].disabled = !jobs.some(j => j.state === "runs"); svg.replaceChildren(); svg.append(make("rect", { x: 270, y: 186, width: 200, height: 36, rx: 6, class: "box", stroke: C.typed, "stroke-width": 2.5 }), label(370, 209, "terminal and keyboard", { class: "name" }));
          const all = [{ id: 0, names: [busy ? "shell (sleeps)" : "shell"], pid: 100, state: "runs" }, ...jobs], W = 740 / Math.max(5, all.length); all.forEach((j, i) => { const x = (i + 0.5) * W, live = j.id === front, ink = j.id ? C.prog : C.shell; if (live) svg.append(make("path", { d: `M370 186 C370 150 ${x} 160 ${x} 126`, stroke: C.typed, "stroke-width": 5, fill: "none" }));
            svg.append(make("rect", { x: x - W / 2 + 6, y: 12, width: W - 12, height: 112, rx: 12, fill: ink, "fill-opacity": live ? 0.16 : 0.05, stroke: ink, "stroke-width": live ? 3 : 1.2, "stroke-dasharray": j.state === "stopped" ? "5 4" : "none" }), label(x, 30, `group ${j.pid}`)); j.names.forEach((t, k) => svg.append(make("rect", { x: x - 52, y: 40 + k * 30, width: 104, height: 25, rx: 6, class: "box", stroke: ink }), label(x, 57 + k * 30, t, { class: "name" }))); svg.append(label(x, 117, j.id ? `job ${j.id}: ${j.state}` : "")); });
          say.textContent = news; };
        draw();
      },
      // Section 6: after a fork nobody knows who runs first. Try the orders.
      race({ el }) {
        let way = WAYS[0], done = []; const bar = box("bar"), svg = html("lanes"), say = html("say"), table = html("tab"), pick = choices(bar, WAYS, n => { way = n; done = []; draw(); }), again = button("Start over", () => { done = []; draw(); }); el.append(bar, svg, say, table);
        const draw = () => { mark(pick, way); const P = plan(way), r = judge(P, done), can = ready(P, done); svg.replaceChildren(...["shell", "cat", "sort"].map(who => { const lane = html("lane", `<b style="color:${who === "shell" ? C.shell : C.prog}">${who}</b>`); P.filter(e => e.who === who).forEach(e => { const i = done.indexOf(e.id), b = button("", () => { done = [...done, e.id]; draw(); }); b.innerHTML = `${i >= 0 ? `<b>${i + 1}.</b> ` : ""}${e.text}`; b.disabled = i < 0 && (!can.includes(e.id) || !!r); if (i >= 0) { b.className = "past"; b.setAttribute("aria-pressed", "true"); b.style.pointerEvents = "none"; } lane.append(b); }); return lane; }));
          const over = r || done.length === P.length; say.innerHTML = r ? `<b style="color:${C.bad}">✗</b> ${r}` : over ? `<b style="color:${C.good}">✓</b> Both programs run in their own group. Can another order break it?` : "Click whatever should happen next. Any order that respects each row can really occur."; if (done.length) { say.append(" "); say.append(again); }
          table.innerHTML = `<table><tr><th>Who sets the group?</th><th>Possible orders</th><th>Orders that go wrong</th></tr>${WAYS.map(w => { const [a, b] = count(plan(w)); return `<tr${w === way ? ' class="on"' : ""}><td>${w}</td><td>${a}</td><td><b style="color:${b ? C.bad : C.good}">${b ? "✗" : "✓"} ${b}</b></td></tr>`; }).join("")}</table>`; };
        draw();
      },
      // Section 7: a line editor is a table from keys to named actions.
      editor({ el }) {
        const WORDS = ["cat", "cd", "echo", "grep", "ls", "sort", "notes.txt", "todo.txt", "my\\ plan.txt"]; let buf = "ca notes", cur = 2, cut = "", past = ["ls", "grep ann notes.txt"], at = 2, news = "Click the line and type, or press the keys below. The cursor is just behind “ca”: press Tab.";
        const line = html("line edit"), bar = box("bar"), say = html("say"), list = html("soft"); line.tabIndex = 0; line.setAttribute("role", "textbox"); line.setAttribute("aria-label", "practice command line");
        const set = (b, c) => { buf = b; cur = clamp(c, 0, b.length); }; const ACTS = {
          "Tab": ["complete-word", () => { const a = buf.lastIndexOf(" ", cur - 1) + 1, part = buf.slice(a, cur), all = WORDS.filter(w => w.startsWith(part) && (a > 0) === /\./.test(w)); if (!all.length) return "nothing fits"; let s = all[0]; while (!all.every(w => w.startsWith(s))) s = s.slice(0, -1); set(buf.slice(0, a) + s + buf.slice(cur), a + s.length); return all.length === 1 ? "only one word fits" : `could be ${all.join(", ")}`; }],
          "Ctrl-A": ["beginning-of-line", () => { set(buf, 0); }], "Ctrl-E": ["end-of-line", () => { set(buf, buf.length); }], "←": ["backward-char", () => { set(buf, cur - 1); }], "→": ["forward-char", () => { set(buf, cur + 1); }], "Ctrl-K": ["kill-line", () => { cut = buf.slice(cur) || cut; set(buf.slice(0, cur), cur); return `“${cut}” is kept for later`; }], "Ctrl-Y": ["yank", () => { set(buf.slice(0, cur) + cut + buf.slice(cur), cur + cut.length); return "the last cut comes back"; }], "↑": ["up-line-or-history", () => { at = Math.max(0, at - 1); set(past[at], 1e6); return "an older line"; }], "↓": ["down-line-or-history", () => { at = Math.min(past.length, at + 1); set(past[at] || "", 1e6); }], "⌫": ["backward-delete-char", () => { if (cur) set(buf.slice(0, cur - 1) + buf.slice(cur), cur - 1); }], "Enter": ["accept-line", () => { if (buf.trim()) past.push(buf); at = past.length; const t = buf; set("", 0); return `only now does the lexer get “${t}”`; }] };
        const act = k => { const [name, f] = ACTS[k], more = f(); news = `<b>${k}</b> → looked up in the key table → <code>${name}</code>${more ? ` → ${safe(more)}` : ""}`; draw(); };
        const KEY = { Tab: "Tab", ArrowLeft: "←", ArrowRight: "→", ArrowUp: "↑", ArrowDown: "↓", Backspace: "⌫", Enter: "Enter" }; line.addEventListener("keydown", e => { const k = e.ctrlKey ? { a: "Ctrl-A", e: "Ctrl-E", k: "Ctrl-K", y: "Ctrl-Y" }[e.key.toLowerCase()] : e.key === "Tab" && (e.shiftKey || !buf) ? null : KEY[e.key]; if (k) { e.preventDefault(); act(k); } else if (e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey) { e.preventDefault(); set(buf.slice(0, cur) + e.key + buf.slice(cur), cur + 1); news = `<b>${safe(e.key)}</b> → looked up in the key table → <code>self-insert</code>`; draw(); } });
        Object.keys(ACTS).forEach(k => bar.append(button(k, () => act(k)))); el.append(line, bar, say); const draw = () => { line.innerHTML = `<span class="soft">$&nbsp;</span>${safe(buf.slice(0, cur)).replace(/ /g, "&nbsp;")}<i class="cursor"></i>${safe(buf.slice(cur)).replace(/ /g, "&nbsp;")}`; say.innerHTML = news; };
        draw();
      },
    };
    export default { render({ model, el }) { const root = html("bd ca"); el.append(root); return VIEWS[model.get("mode")]({ el: root, model }); } };
    """
    CSS = (
        BASE_CSS
        + """
    .ca .pair { display: flex; flex-wrap: wrap; gap: 8px 18px; align-items: flex-start; }
    .ca .half { flex: 1 1 320px; min-width: 0; }
    .ca .soft { color: light-dark(#59606b, #a9b0ba); }
    .ca svg { user-select: none; }
    .ca svg text.name { font-weight: 600; fill: light-dark(#1f2328, #e6e6e6); }
    .ca svg g:focus { outline: none; }
    .ca svg g:focus rect { stroke-width: 4; }
    .ca .card { border: 1px solid #8a8f9866; border-radius: 10px; padding: 8px 12px; line-height: 1.55; min-height: 9em; max-width: 716px; }
    .ca code { font: 12.5px ui-monospace, monospace; }
    .ca .line { font: 17px/1.7 ui-monospace, monospace; padding: 4px 10px; border: 1px solid #8a8f9866; border-radius: 8px; margin-bottom: 8px; overflow-x: auto; white-space: nowrap; }
    .ca .code { font-size: 14px; line-height: 1.55; white-space: pre; }
    .ca .tall { max-height: 420px; overflow-y: auto; }
    .ca .vars { min-height: 1.9em; line-height: 1.9; }
    .ca .line .on { background: #257de03d; }
    .ca .edit:focus { outline: 2px solid #257de0; }
    .ca .cursor { display: inline-block; width: 2px; height: 1.15em; background: #257de0; vertical-align: text-bottom; }
    .ca .node { border: 1px solid #8a8f9888; border-radius: 7px; padding: 3px 0 3px 9px; margin: 4px 0; font-size: 13px; cursor: pointer; }
    .ca .node.on, .ca .num.on { background: #257de01f; border-color: #257de0; }
    .ca .num { display: flex; gap: 9px; font-size: 13px; padding: 1px 5px; border-left: 3px solid transparent; cursor: pointer; }
    .ca .num i { width: 20px; text-align: right; opacity: .55; font-style: normal; }
    .ca .num code { width: 78px; text-align: right; flex: none; }
    .ca .stage { border-left: 3px solid #8a8f9866; padding: 2px 0 4px 9px; margin: 3px 0; }
    .ca .stage.same { opacity: .6; padding-bottom: 0; }
    .ca .chips { display: flex; flex-wrap: wrap; gap: 4px; }
    .ca .chip { font: 600 13px ui-monospace, monospace; border: 1px solid #8a8f98; border-radius: 6px; padding: 1px 6px; }
    .ca .chip u { text-decoration-style: dotted; }
    .ca .end { margin-top: 5px; }
    .ca .dot { display: inline-block; width: 10px; height: 10px; border-radius: 3px; }
    .ca input[type=range] { width: 200px; accent-color: #257de0; }
    .ca .call { min-height: 3em; line-height: 1.5; max-width: 740px; }
    .ca .screen { font: 13px/1.45 ui-monospace, monospace; white-space: pre-wrap; border-top: 1px solid #8a8f9844; padding-top: 5px; min-height: 5.5em; }
    .ca .ladder { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 8px 0; }
    .ca .ladder div { border: 1px solid #8a8f9888; border-radius: 9px; padding: 6px 14px; min-width: 104px; text-align: center; color: light-dark(#59606b, #a9b0ba); }
    .ca .ladder .hit { border: 2px solid #0f9d76; color: inherit; }
    .ca .lane { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 5px 0; border-bottom: 1px solid #8a8f9833; }
    .ca .lane > b { width: 46px; }
    .ca .past { background: #8b5cf626; }
    .ca .tab table { border-collapse: collapse; font-size: 13px; margin: 6px 0; }
    .ca .tab th, .ca .tab td { text-align: left; padding: 3px 18px 3px 0; border-bottom: 1px solid #8a8f9844; }
    .ca .tab tr.on td { background: #257de01f; }
    """
    )


@app.class_definition(hide_code=True)
class Ca(anywidget.AnyWidget):
    """The pictures of this lesson; `mode` picks one."""

    _esm = BASE + CORE
    _css = CSS
    mode = traitlets.Unicode("map").tag(sync=True)
    data = traitlets.Dict().tag(sync=True)


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height))


@app.class_definition(hide_code=True)
class Ended(Exception):
    """A pretend process called exit."""


@app.class_definition(hide_code=True)
class Stuck(Exception):
    """A pretend process waits for ever."""


@app.class_definition(hide_code=True)
class Pretend(tinysh.Shell):
    """The same small shell on a pretend computer: no real processes, but every step is written down.

    Children first get their files in place, then run one after the other. A real computer may mix them.
    """

    def __init__(self, style, values, files):
        super().__init__(style)
        self.values = {"HOME": "/home/ann", "PATH": "/usr/bin:/bin", "?": "0"} | values
        self.files = {name: text.encode() for name, text in files.items()}
        self.log, self.procs, self.pipes, self.screen = [], {}, {}, b""
        self.next_pid, self.me, self.careless = 101, 100, False
        self.places, self.steps, self.depth = {}, 0, 0  # how far each file has been read; commands run; nesting
        self.final = False  # a copy's last command need not put anything back
        self.procs[100] = {"name": "shell", "fd": {0: "terminal", 1: "terminal", 2: "terminal"}, "state": "runs"}

    def run(self, node):
        self.steps += 1
        if self.steps > 2000:
            raise Stuck("The page stopped this after 2,000 commands. If a loop never ends, only Ctrl-C helps.")
        if self.depth > 80:
            raise Stuck(
                "This program calls itself again and again, so the page stopped it. Nothing would ever end it but an error."
            )
        self.depth += 1
        try:
            return super().run(node)
        finally:
            self.depth -= 1

    def is_file(self, name):
        return name in self.files

    @property
    def fd(self):
        return self.procs[self.me]["fd"]

    def note(self, call, why):
        if len(self.log) >= 300:
            raise tinysh.ShellError("too long for this picture")
        procs = {str(p): {**v, "fd": {str(a): b for a, b in sorted(v["fd"].items())}} for p, v in self.procs.items()}
        self.log.append({"pid": self.me, "call": call, "why": why, "procs": procs, "screen": self.screen.decode()})

    # ---- files and pipes
    def write(self, data, fd=1):
        place = self.fd[fd]
        if place == "terminal":
            self.screen += data
        elif place.startswith("pipe"):
            self.pipes[place[:-3]] += data
        else:
            self.files[place] = self.files.get(place, b"") + data

    def read(self, fd=0, line=False):
        place = self.fd[fd]
        if place == "terminal":
            return b""
        store, key = (self.pipes, place[:-4]) if place.startswith("pipe") else (self.files, place)
        if store is self.pipes and not line:
            holders = [p for p, v in self.procs.items() if key + " in" in v["fd"].values()]
            if holders:
                self.note(
                    f"read({fd}) … waits",
                    f"{key} is empty, but its writing end is still open in {'the shell' if 100 in holders else 'a copy'}",
                )
                raise Stuck("Now everybody waits for ever.")
        done = self.places.get(key, 0) if store is self.files else 0
        data = store[key][done:]
        cut = data.find(b"\n") + 1 if line and b"\n" in data else len(data)
        if store is self.pipes:
            store[key] = data[cut:]
        else:
            self.places[key] = done + cut
        return data[:cut]

    def open_as(self, place):
        fd = next(n for n in range(3, 99) if n not in self.fd)
        self.fd[fd] = place
        return fd

    def pipe(self):
        name = f"pipe {chr(65 + len(self.pipes) % 26)}"
        self.pipes[name] = b""
        ends = self.open_as(name + " out"), self.open_as(name + " in")
        self.note(f"pipe() → {ends[0]}, {ends[1]}", f"make {name}: what goes into {ends[1]} comes out of {ends[0]}")
        return ends

    def dup2(self, old, new, why):
        self.fd[new] = self.fd[old]
        self.note(f"dup2({old}, {new})", why)

    def close(self, fds, why):
        if self.careless and self.me == 100 and any(self.fd[f].endswith(" in") for f in fds):
            fds = [f for f in fds if not self.fd[f].endswith(" in")]
        for fd in fds:
            del self.fd[fd]
        if fds:
            self.note(" ".join(f"close({fd})" for fd in fds), why)

    # ---- processes
    def copy(self, why):
        pid, self.next_pid = self.next_pid, self.next_pid + 1
        self.procs[pid] = {"name": "copy of the shell", "fd": dict(self.fd), "state": "runs"}
        self.note(f"fork() → {pid}", why)
        return pid

    @contextlib.contextmanager
    def inside(self, pid):
        """Be another process for a while. What it changes in its copy is forgotten."""
        saved, loops = (self.me, self.values, self.functions), self.loops
        self.me, self.values, self.functions = pid, dict(self.values), dict(self.functions)
        try:
            yield
        finally:
            (self.me, self.values, self.functions), self.loops = saved, loops

    def live(self, pid, action):
        with self.inside(pid):
            try:
                status = action()
            except Ended as end:
                status = end.args[0]
            except tinysh.Leave:  # a copy cannot leave a loop of the original
                status = 0
            except tinysh.ShellError as error:
                status = self.complain(error)
            self.fd.clear()
            self.procs[pid]["state"] = "ended"
            self.note(f"exit({status})", "done; everything it had open is closed")
        return status

    def reap(self, pid, status):
        del self.procs[pid]
        self.note(f"waitpid({pid}) → {status}", "the shell learns how it ended")
        return status

    def start_pipeline(self, parts, background=False):
        self.disposable = False
        reader, children, status, leave = None, [], 0, None
        here = self.style == "zsh" and not background and len(parts) > 1
        for part in parts[: len(parts) - here]:
            after, writer = (None, None) if part is parts[-1] else self.pipe()
            pid = self.copy("a copy of the shell, with the same open files")
            with self.inside(pid):
                if reader is not None:
                    self.dup2(reader, 0, "its input now comes from the pipe")
                if writer is not None:
                    self.dup2(writer, 1, "its output now goes into the pipe")
                self.close([f for f in (reader, writer, after) if f is not None], "leave no extra ends open")
            children.append((pid, part, (reader is not None, writer is not None)))
            self.close([f for f in (reader, writer) if f is not None], "the shell does not need these ends itself")
            reader = after
        if here:
            saved = self.open_as(self.fd[0])
            self.dup2(reader, 0, "zsh: the shell itself becomes the last stage")
            self.close([reader], "now it is 0")
        ends = []
        for pid, part, piped in children:

            def work(part=part, piped=piped):
                self.piped, self.disposable = piped, True
                self.forget_loops(part)
                return self.run(part)

            ends.append((pid, self.live(pid, work)))
        if here:
            self.piped = (True, False)
            try:
                status = self.run(parts[-1])
            except tinysh.Leave as signal_to_loop:
                leave = signal_to_loop
            finally:
                self.dup2(saved, 0, "the shell gets its own input back")
                self.close([saved], "the spare is no longer needed")
        for pid, code in ends:
            ended = self.reap(pid, code)
        if leave:
            raise leave
        return 0 if background else status if here else ended

    def capture(self, text):
        reader, writer = self.pipe()
        pid = self.copy("a copy of the shell runs the inner command")
        with self.inside(pid):
            self.dup2(writer, 1, "its output now goes into the pipe")
            self.close([reader, writer], "leave no extra ends open")
        self.close([writer], "or the shell would wait for itself")
        self.disposable = True
        self.sub_status = self.live(pid, lambda: self.run_text(text))
        self.disposable = False
        output = self.read(reader)
        self.note(f"read({reader})", f"the text becomes part of the line: {output.decode().strip()[:40]!r}")
        self.close([reader], "nothing more to read")
        self.reap(pid, self.sub_status)
        return output.decode()

    # ---- redirections
    def run_simple(self, node):
        outer, self.final = self.final, self.disposable
        try:
            return super().run_simple(node)
        finally:
            self.final = outer

    @contextlib.contextmanager
    def redirected(self, redirs, piped=(False, False)):
        final, self.final = self.final, False
        opened, saved, helpers = {0: [], 1: []}, {}, []
        for op, word in redirs:
            names = self.expander().expand([word])
            if len(names) != 1:
                raise tinysh.BadFile("ambiguous redirect")
            if op == "<" and names[0] not in self.files:
                raise tinysh.BadFile(f"No such file or directory: {names[0]}")
            if op == ">" or names[0] not in self.files:
                self.files[names[0]] = b""
            if op == "<":
                self.places[names[0]] = 0
            opened[int(op != "<")].append(self.open_as(names[0]))
            self.note(f"open({names[0]}) → {opened[int(op != '<')][-1]}", "the file for " + op)
        for fd, files in opened.items():
            if not files:
                continue
            everyone = ([self.open_as(self.fd[fd])] if piped[fd] else []) + files
            shared = self.style == "zsh" and len(everyone) > 1
            if shared or not final:
                saved[fd] = self.open_as(self.fd[fd])
                self.note(f"dup({fd}) → {saved[fd]}", "keep the old one: the shell needs it back")
            if shared:
                helpers.append(self.fan(fd, everyone))
            else:
                for f in files:
                    self.dup2(f, fd, f"{fd} now means {self.fd[f]}")
            self.close(everyone, "one name for it is enough")
        try:
            yield helpers
        finally:
            for fd, old in saved.items():
                self.dup2(old, fd, "put the old one back")
            self.close(list(saved.values()), "the spares are no longer needed")
            for pid, fd, sources in helpers:
                if fd:  # an output helper passes on what was written, until the last writer has closed
                    self.reap(pid, self.live(pid, lambda s=sources: self.pass_on(s)))

    def fan(self, fd, everyone):
        reader, writer = self.pipe()
        pid = self.copy(
            "zsh starts a helper that copies the text to every place" if fd else "zsh starts a helper that joins the inputs"
        )
        with self.inside(pid):
            self.close([writer if fd else reader], "leave no extra ends open")
        if not fd:
            self.live(pid, lambda: self.pass_on([everyone, writer]))
            del self.procs[pid]
        self.dup2(writer if fd else reader, fd, f"{fd} is now the helper's pipe")
        self.close([reader, writer], "one name for it is enough")
        return pid, fd, [[reader], everyone]

    def pass_on(self, places):
        sources, targets = (places[0], [places[1]]) if isinstance(places[1], int) else places
        for source in sources:
            data = self.read(source)
            for target in targets:
                self.write(data, target)
        self.note("read … write", "copy everything")
        return 0

    # ---- programs and built-ins
    def expander(self):
        return tinysh.Expander(self.style, self.values, self.capture, lambda: list(self.files))

    def find(self, name):
        return f"/usr/bin/{name}" if name in programs() else None

    def start_program(self, words, assigns, disposable):
        pid = self.me if disposable else self.copy("a copy that will turn into the program")

        def turn():
            if not self.find(words[0]):
                return self.complain(f"command not found: {words[0]}", 127)
            self.procs[self.me]["name"] = " ".join(words)[:26]
            self.note(f"execve({self.find(words[0])})", "the copy forgets the shell and becomes the program; its files stay")
            status, output = programs()[words[0]](self, words[1:])
            self.write(output)
            self.note("read … write", "the program does its work")
            return status

        return turn() if disposable else self.reap(pid, self.live(pid, turn))

    def complain(self, message, status=1):
        inside = self.procs[self.me]["name"] in ("shell", "copy of the shell")  # or a program that complains?
        self.screen += f"{self.style + ': ' if inside else ''}{message}\n".encode()
        return status

    def do_echo(self, *words):
        self.write((" ".join(words) + "\n").encode())
        self.note("write(1)", "echo is built in: the process that is already here writes the text")
        return 0

    def say(self, text, fd=2):
        if fd == 1:
            self.write(text.encode())
        else:
            self.screen += text.encode()

    def read_line(self):
        line = self.read(line=True).decode()
        return line.removesuffix("\n"), line.endswith("\n")

    def do_read(self, name="REPLY"):
        line, whole = self.read_line()
        self.values[name] = line.strip()
        self.note("read(0)", f"{name} is set in this process{'' if self.me == 100 else ', which is only a copy'}")
        return int(not whole)

    def do_cd(self, where=None):
        self.values["PWD"] = where or self.values["HOME"]
        self.note(f"chdir({self.values['PWD']})", "only this process moves")
        return 0

    def do_exit(self, status=None):
        raise Ended(int(status or self.values["?"]))


@app.function(hide_code=True)
def whole(shell, names):
    """The text of the named files, or of the input when there are none."""
    out, status = b"", 0
    for name in names or ["-"]:
        if name == "-":
            out += shell.read()
        elif name in shell.files:
            out += shell.files[name]
        else:
            program = shell.procs[shell.me]["name"].split()[0]
            status = shell.complain(f"{program}: {name}: No such file or directory")
    return status, out


@app.function(hide_code=True)
def grep(shell, args):
    quiet, args = "-q" in args, [a for a in args if a != "-q"]
    if not args:
        return 2, b""
    status, text = whole(shell, args[1:])
    many = len(args) > 2
    if many:
        found = [
            f"{f}:".encode() + x for f in args[1:] for x in shell.files.get(f, b"").splitlines(True) if args[0].encode() in x
        ]
    else:
        found = [x for x in text.splitlines(True) if args[0].encode() in x]
    return status * 2 or int(not found), b"" if quiet else b"".join(found)


@app.function(hide_code=True)
def count(shell, args):
    text = shell.read()
    numbers = {"-l": text.count(b"\n"), "-w": len(text.split()), "-c": len(text)}
    return 0, (" ".join(str(numbers[a]) for a in args or numbers if a in numbers) + "\n").encode()


@app.function(hide_code=True)
def programs():
    return {
        "cat": whole,
        "ls": lambda shell, args: (0, "".join(f + "\n" for f in sorted(args or shell.files)).encode()),
        "grep": grep,
        "sort": lambda shell, args: (0, b"".join(sorted(whole(shell, args)[1].splitlines(True)))),
        "wc": count,
        "upper": lambda shell, args: (0, shell.read().upper()),
    }


@app.function(hide_code=True)
def pretend_run(line, style, values=None, careless=False):
    """Run a line on the pretend computer. Returns it, the status and how it ended."""
    shell = Pretend(style, values or {"who": "ann"}, FILES)
    shell.careless = careless
    status, end = None, ""
    try:
        status = shell.run_text(line)
    except tinysh.NeedMore as error:
        end = f"Not finished: {error}."
    except (Stuck, Ended) as error:
        end = str(error) if isinstance(error, Stuck) else "The shell itself ends."
    return shell, status, end


@app.function(hide_code=True)
def secret_text(raw, mode=""):
    """A word the way zsh's lexer leaves it. The mode '"' is for text that is treated as if quoted."""
    out, i = "", 0
    while i < len(raw):
        c = raw[i]
        if mode == "'":
            out, mode = out + ("\x9d" if c == "'" else c), "" if c == "'" else mode
        elif c == "\\" and (not mode or raw[i + 1 : i + 2] in tuple('$"\\`')):
            out, i = out + "\x9f" + raw[i + 1 : i + 2], i + 1
        elif c == '"':
            out, mode = out + "\x9e", "" if mode else '"'
        elif c == "'" and not mode:
            out, mode = out + "\x9d", "'"
        elif c == "$" and raw[i + 1 : i + 2] == "(":
            (kind, inner), end = tinysh.lex_dollar(raw, i)
            if kind == "$((":
                out, i = out + ("\x8c" if mode else "\x85") + "\x89(" + secret_text(inner, '"') + ")\x8b", end
                continue
            out, i = out + ("\x8c" if mode else "\x85") + "\x88" + raw[i + 2 : end - 1] + "\x8a", end - 1
        elif c == "$" and mode:
            out += "\x8c"
            if raw[i + 1 : i + 2] == "{":
                end = raw.index("}", i)
                out, i = out + "\x8f" + raw[i + 2 : end] + "\x90", end
        elif c == "!" and not mode and out.count("\x91") > out.count("\x92"):
            out += "\x9c"
        elif c == "," and out.count("\x8f") <= out.count("\x90") or mode or c not in SECRET:
            out += c
        else:
            out += SECRET[c]
        i += 1
    return out


@app.function(hide_code=True)
def part_spans(token):
    """Where the three parts of for ((...; ...; ...)) stand in the text."""
    spans, start = [], token[2] + 2
    for part in token[1]:
        a = start + len(part) - len(part.lstrip())
        spans.append((a, max(a, start + len(part.rstrip()))))
        start += len(part) + 1
    return spans


@app.function(hide_code=True)
def wordcode(text):
    """zsh's flat program for a line: a list of (number, meaning, start, end) and one string of leftovers."""
    parser = tinysh.Parser(text)
    tree, code, table, strings = parser.parse(), [], {}, []
    patterns = 0  # zsh numbers the patterns of all case commands
    tokens = [t for t in parser.tokens if t[0] != "\n"]
    where = {id(t[1]): (t[2], t[3]) for t in tokens if t[0] == "word"}
    at = 0

    def build(kind, data):
        return kind | data << 5

    def string(raw, start, end, mode=""):
        s = secret_text(raw, mode)
        flag = any("\x84" <= c <= "\xa1" for c in s)
        size = len(s) + 1
        if size <= 4:
            number = 6 + flag if not s else 2 + flag + sum(ord(c) << (3 + 8 * i) for i, c in enumerate(s))
            say = f"“{raw}”, packed inside the number"
        else:
            if s not in table:
                table[s] = sum(len(x) + 1 for x in strings)
                strings.append(s)
            number = table[s] << 2 | flag
            say = f"“{raw}”, at place {table[s]} of the text"
        return (number, say, start, end)

    def simple_command(node):
        nonlocal at
        redirs, assigns, words = [], [], []
        for _ in range(len(node.words) + len(node.assigns) + len(node.redirs)):
            kind, _, start, end = tokens[at]
            at += 1
            if kind == "word":
                raw = text[start:end]
                if len(assigns) < 3 * len(node.assigns):
                    name, _, value = raw.partition("=")
                    assigns += [(build(5, 0), "ASSIGN", start, end), string(name, start, end), string(value, start, end)]
                else:
                    words.append(string(raw, start, end))
            else:
                redirs += redirection(kind, start)
        code.extend(redirs + assigns)
        begin, end = (words[0][2], words[-1][3]) if words else (tokens[at - 1][3],) * 2
        code.append((build(6, len(words)), f"SIMPLE: a command of {len(words)} word{'s' * (len(words) != 1)}", begin, end))
        code.extend(words)
        return bool(words or redirs)

    def redirection(kind, start):
        nonlocal at
        _, _, a, b = tokens[at]
        at += 1
        number, fd = {">": (0, 1), ">>": (2, 1), "<": (9, 0)}[kind]
        return [
            (build(4, number), f"REDIR {kind}", start, b),
            (fd, f"which file number: {fd}", start, b),
            string(text[a:b], a, b),
        ]

    def command(node):
        nonlocal at
        if isinstance(node, tinysh.Function):
            raise tinysh.ShellError("functions are not drawn here")
        if isinstance(node, tinysh.Simple):
            return simple_command(node)
        first = tokens[at][2]
        at += 1
        if isinstance(node, tinysh.Arith | tinysh.Test):
            spot = len(code)
            if isinstance(node, tinysh.Arith):
                stop = tokens[at - 1][3]
                code.extend([(build(19, 0), "ARITH: work out", first, stop), string(node.text, first, stop, '"')])
            else:
                condition(node.check)
                while tokens[at - 1][1] != [("typed", "]]")]:
                    at += 1
            redirs = []
            for _ in node.redirs:
                at += 1
                redirs += redirection(tokens[at - 1][0], tokens[at - 1][2])
            code[spot:spot] = redirs
            return bool(redirs)
        if not isinstance(node, tinysh.Block):
            return compound(node, first)
        spot = len(code)
        code.extend([None, (0, "room for zsh's “always” block", first, first + 1)])
        hard = sequence(node.body) or node.copy
        end = tokens[at][3]
        at += 1
        code.append((0, "END", end - 1, end))
        length = len(code) - 1 - spot
        kind = 8 if node.copy else 9
        code[spot] = (build(kind, length), f"{CODES[kind]}: a bracket, {length} numbers long", first, end)
        redirs = []
        for _ in node.redirs:
            at += 1
            redirs += redirection(tokens[at - 1][0], tokens[at - 1][2])
        code[spot:spot] = redirs
        return hard or bool(redirs)

    def condition(test):
        """[[ ... ]]: one number per test, then its words."""
        nonlocal patterns
        op, *sides = test
        if op == "(":
            return condition(sides[0])
        if op == "!":
            spot = hole()
            a, b = condition(sides[0])
            a = text.rindex("!", 0, a)
            code[spot] = (build(18, 0), "COND !: the opposite of the next one", a, b)
        elif op in ("&&", "||"):
            spot = hole()
            (a, _), (_, b) = condition(sides[0]), condition(sides[1])
            length = len(code) - 1 - spot
            say = "both must hold" if op == "&&" else "one is enough"
            code[spot] = (build(18, (1 if op == "&&" else 2) | length << 7), f"COND {op}: {say}, {length} numbers long", a, b)
        else:
            places = [where[id(w)] for w in sides]
            a, b = places[0][0], places[-1][1]
            if len(sides) == 1:
                a = min(a, text.rfind(op, 0, a) if re.search(re.escape(op) + r"\s+$", text[:a]) else a)
            number = CONDITIONS.index(op) + 3 if op in CONDITIONS else ord(op[1])
            code.append((build(18, number), f"COND {op}", a, b))
            code.extend(string(text[c:d], c, d) for c, d in places)
            if op in ("=", "==", "!="):
                code.append((patterns, "which pattern: its compiled form is kept", *places[-1]))
                patterns += 1
        return a, b

    def word():
        nonlocal at
        _, _, a, b = tokens[at]
        at += 1
        return string(text[a:b], a, b)

    def skip(count=1):
        """Step over ; and then over one keyword."""
        nonlocal at
        while tokens[at][0] == ";":
            at += 1
        at += count

    def hole():
        code.append(None)
        return len(code) - 1

    def fill(spot, kind, tag, bits, say, start):
        length = len(code) - 1 - spot
        code[spot] = (build(kind, tag | length << bits), f"{say}, {length} numbers long", start, tokens[at - 1][3])

    def some(node):
        if node.items:
            return sequence(node)
        code.append((0, "END: nothing to do", tokens[at][2], tokens[at][2]))
        return False

    def compound(node, first):
        """if, for, while and case. Lengths are filled in when the end is known."""
        nonlocal at, patterns
        spot, hard = hole(), False
        if isinstance(node, tinysh.If):
            for i, (test, body) in enumerate(node.branches):
                branch, start = hole(), tokens[at - 1][2]
                hard |= some(test)
                skip()
                hard |= some(body)
                fill(branch, 17, 2 if i else 1, 2, "ELIF" if i else "IF", start)
                skip()
            if node.otherwise:
                branch, start = hole(), tokens[at - 1][2]
                hard |= some(node.otherwise)
                fill(branch, 17, 3, 2, "ELSE", start)
                skip()
            fill(spot, 17, 0, 2, "IF: the whole command", first)
        elif isinstance(node, tinysh.Count):
            code.extend(
                [string(raw.lstrip(), a, b, '"') for raw, (a, b) in zip(tokens[at][1], part_spans(tokens[at]), strict=True)]
            )
            at += 1
            skip()
            hard = some(node.body)
            skip()
            fill(spot, 12, 2, 2, "FOR: a counting loop", first)
        elif isinstance(node, tinysh.For):
            head = tokens[at + 1 + len(node.words)][3]
            menu = isinstance(node, tinysh.Select)
            if not menu:
                code.append((1, "one name", *tokens[at][2:]))
            code.append(word())
            at += 1
            code.append(
                (len(node.words), f"{len(node.words)} word{'s' * (len(node.words) != 1)} to go through", tokens[at - 1][2], head)
            )
            code.extend([word() for _ in node.words])
            skip()
            hard = some(node.body) or menu
            skip()
            fill(spot, 13 if menu else 12, 1, 1 if menu else 2, "SELECT" if menu else "FOR", first)
        elif isinstance(node, tinysh.While):
            hard = some(node.test)
            skip()
            hard |= some(node.body)
            skip()
            fill(spot, 14, int(node.until), 1, "UNTIL" if node.until else "WHILE", first)
        else:
            code.append(word())
            at += 1
            for tests, body, ending in node.clauses:
                branch, start = hole(), tokens[at][2]
                code.append((len(tests), "how many patterns", start, tokens[at + 2 * len(tests) - 2][3]))
                for _ in tests:
                    code.append(word())
                    code.append((patterns, "which pattern: its compiled form is kept", *code[-1][2:]))
                    patterns += 1
                    at += 1
                hard |= some(body)
                fill(branch, 16, 2 if ending == ";&" else 1, 3, "CASE: one choice", start)
                while tokens[at][0] in (";", ";;", ";&"):
                    at += 1
            at += 1
            fill(spot, 16, 0, 3, "CASE: the whole command", first)
        redirs = []
        for _ in node.redirs:
            at += 1
            redirs += redirection(tokens[at - 1][0], tokens[at - 1][2])
        code[spot:spot] = redirs
        return hard or bool(redirs)

    def pipeline(parts):
        nonlocal at
        spot, start = len(code), tokens[at][2]
        line = text.count("\n", 0, start) + 1
        code.append(None)
        hard = command(parts[0])
        if len(parts) == 1:
            code[spot] = (build(3, (line + 1) << 1), "PIPE: the last stage", start, tokens[at - 1][3])
            return hard
        code[spot] = (build(3, 1 | (line + 1) << 1), "PIPE: more stages follow", start, tokens[at - 1][3])
        code.insert(
            spot + 1, (len(code) - spot, f"the next stage is {len(code) - spot} numbers further", start, tokens[at - 1][3])
        )
        at += 1
        pipeline(parts[1:])
        return True

    def sublist(chain, background):
        """chain: [first, (op, next), ...]"""
        nonlocal at
        spot, start = len(code), tokens[at][2]
        code.append(None)
        node = chain[0]
        turned = isinstance(node, tinysh.Not)
        if turned:
            at += 1
            node = node.body
        if isinstance(node, tinysh.Not):
            raise tinysh.ShellError("zsh allows only one ! before a command")
        hard = pipeline(node.parts if isinstance(node, tinysh.Pipe) else [node]) or turned
        stop, length = tokens[at - 1][3], len(code) - 1 - spot
        kind, say = 0, "SUBLIST: no && or || after it"
        rest = False
        if len(chain) > 1:
            op, following = chain[1]
            kind, say = (1, "SUBLIST: then &&") if op == "&&" else (2, "SUBLIST: then ||")
            at += 1
            rest = sublist([following, *chain[2:]], background)
        elif background:
            hard = True
        flag = 0
        if turned:
            flag, say = 8, say + ", ! turns the status round"
        if not hard:
            flag, say = 16, say + ", simple"
            code[spot + 1] = (code[spot + 1][0] >> 6, "line number", *code[spot + 1][2:])
        code[spot] = (build(2, kind | flag | length << 5), say, start, stop)
        return hard or rest

    def flat(node):
        if not isinstance(node, tinysh.Logic):
            return [node]
        return [*flat(node.left), (node.op, node.right)]

    def sequence(node):
        nonlocal at
        any_hard = False
        for i, (item, background) in enumerate(node.items):
            while tokens[at][0] == ";":
                at += 1
            spot, start = len(code), tokens[at][2]
            code.append(None)
            hard = sublist(flat(item), background)
            any_hard |= hard
            last = i == len(node.items) - 1
            kind = (4 if background else 2) | 16 * last
            say = (
                "LIST: "
                + ("in the background" if background else "wait for it")
                + (", the last one" if last else ", more follow")
            )
            stop = tokens[at - 1][3]
            if at < len(tokens) and tokens[at][0] in ("&", ";"):
                at += 1
            if not hard and not background and code[spot + 1][0] >> 5 & 3 == 0:
                code[spot] = (build(1, kind | 32 | (len(code) - 2 - spot) << 6), say + ", simple", start, stop)
                del code[spot + 1]
            else:
                code[spot] = (build(1, kind), say, start, stop)
        return any_hard

    sequence(tree)
    code.append((0, "END", len(text), len(text)))
    return code, "".join(s + "\0" for s in strings)


@app.class_definition(hide_code=True)
class Spans(tinysh.Parser):
    """The parser of tinysh, but it remembers which part of the text each piece came from."""

    def __init__(self, text):
        super().__init__(text)
        self.span = {}

    def command(self):
        first = self.at
        node = super().command()
        self.span[id(node)] = (self.tokens[first][2], self.tokens[self.at - 1][3])
        return node

    def check(self):
        self.newlines()
        start = self.at
        test = super().check()
        self.span["check", id(test)] = (self.tokens[start][2], self.tokens[self.at - 1][3])
        return test

    def for_(self, kind=tinysh.For):
        start = self.at
        node = super().for_(kind)
        if isinstance(node, tinysh.Count):
            self.span |= {("part", id(node), i): span for i, span in enumerate(part_spans(self.tokens[start]))}
            return node
        self.span["head", id(node)] = (self.tokens[start][2], self.tokens[start + 1 + len(node.words)][3])
        return node

    def words(self):
        return {id(t[1]): (t[2], t[3]) for t in self.tokens if t[0] == "word"}


@app.class_definition(hide_code=True)
class Tracer(Pretend):
    """Run a program and remember, command by command, where it was and what it knew."""

    def __init__(self, text, style, values, files=None):
        super().__init__(style, values, FILES if files is None else files)
        self.parser, self.trail = Spans(text), []
        self.tree = self.parser.parse()
        self.spans = self.parser.span | {k: v for k, v in self.parser.words().items()}
        self.names = [name for name in values if "$" + name in text]

    def note(self, call, why):
        """No pictures of processes here."""

    def go(self):
        try:
            status = self.run_lines(self.tree)
        except Stuck as error:
            return str(error)
        except Ended:
            return "The shell itself ends."
        except tinysh.ShellError as error:
            self.complain(error)
            self.step(None, f"error: {error}. {self.style} gives up on the whole program")
            return "The program ends with status 1."
        return f"The program ends with status {status}."

    def dropped(self, error):
        self.complain(error)
        self.step(None, f"error: {error}. bash gives up on this line and goes on with the next")
        return 1

    def step(self, place, say):
        if place is not None and place not in self.spans:
            return
        if len(self.trail) >= 120:
            raise Stuck("The page stops here, after 120 steps. If a loop never ends, only Ctrl-C helps.")
        known = {name: self.values[name] for name in self.names if name in self.values}
        where = "" if self.me == 100 else "in a copy of the shell"
        at = list(self.spans[place]) if place is not None else self.trail[-1]["at"] if self.trail else [0, 0]
        self.trail.append({"at": at, "say": say, "known": known, "where": where, "screen": self.screen.decode()})

    def run_simple(self, node):
        for name, _ in node.assigns:
            self.names += [name] * (name not in self.names)
        try:
            status = super().run_simple(node)
        except tinysh.Leave as leave:
            self.step(id(node), "next round" if leave.go_on else "leave the loop")
            raise
        except tinysh.BadFile as error:
            status = self.complain(error)
        self.step(id(node), f"status {status}")
        return status

    def do_read(self, name="REPLY"):
        self.names += [name] * (name not in self.names)
        return super().do_read(name)

    def holds(self, test):
        good = super().holds(test)
        if self.trail:
            self.trail[-1]["say"] += ", so the test says " + ("yes" if good else "no")
        return good

    def set_loop(self, node, word, number, total):
        super().set_loop(node, word)
        self.names += [node.name] * (node.name not in self.names)
        self.step(("head", id(node)), f"round {number} of {total}: {node.name} is now “{word}”")

    def noticed(self, action, *args):
        """Do something, and from now on show every variable it changed."""
        before = dict(self.values)
        value = action(*args)
        changed = [name for name in self.values if self.values[name] != before.get(name) and name not in self.names]
        self.names += [name for name in changed if name != "match"]  # its pieces are shown one by one
        return value

    def run_not(self, node):
        status = super().run_not(node)
        if self.trail:
            self.trail[-1]["say"] += f"; ! turns it into {status}"
        return status

    def found(self, match):
        return self.noticed(super().found, match)

    def answered(self, node, reply, word):
        self.noticed(super().answered, node, reply, word)
        if word is None:
            self.step(("head", id(node)), "no more answers, so select ends")
        else:
            self.step(("head", id(node)), f"the answer is “{reply}”, so {node.name} is now “{word}”")

    def run_arith(self, node):
        status = self.noticed(super().run_arith, node)
        self.step(
            id(node), f"status {status}" + ("" if status > 1 else ": the result is 0" if status else ": the result is not 0")
        )
        return status

    def check(self, test):
        good = super().check(test)
        if test[0] not in ("(", "!", "&&", "||"):
            self.step(("check", id(test)), "yes" if good else "no")
        return good

    def part(self, node, which):
        value = self.noticed(super().part, node, which)
        test = "yes, another round" if value else "no, so the loop ends"
        say = "error" if value is None else ("start", f"test: {test}", "step")[which]
        self.step(("part", id(node), which), say + ("" if node.parts[which].strip() else " (nothing written here)"))
        return value

    def fits(self, text, pattern):
        good = super().fits(text, pattern)
        self.step(id(pattern), f"“{text}” {'fits' if good else 'does not fit'}")
        return good


@app.function(hide_code=True)
def flow_data(text, style, values):
    """Everything the step-through picture needs."""
    tracer = Tracer(text, style, values)
    end = tracer.go()
    code = wordcode(text)[0] if style == "zsh" else []
    for step in tracer.trail:
        a, b = step["at"]
        rows = [
            i
            for i, (_, say, start, stop) in enumerate(code)
            if (say.startswith("SIMPLE") and a <= start and stop <= b)
            or (say.startswith("“") and (start, stop) == (a, b))
            or (say.endswith(" to go through") and stop == b and a < start)
            or (say.startswith(("COND", "ARITH")) and (start, stop) == (a, b))
        ]
        step["row"] = rows[0] if rows else -1
    tree = bash_tree(text) if style == "bash" else None
    return {"text": text, "steps": tracer.trail, "end": end, "tree": tree, "code": code, "style": style}


@app.function(hide_code=True)
def bash_tree(text):
    """The line as bash's COMMAND structs, with the names used in its source."""
    parser = Spans(text)
    tree = parser.parse()
    words = {id(t[1]): (t[2], t[3]) for t in parser.tokens if t[0] == "word"}
    THEN = "; one after the other"

    def join(name, note, kids):
        return {
            "name": name,
            "note": note,
            "kids": kids,
            "span": [min(k["span"][0] for k in kids), max(k["span"][1] for k in kids)],
        }

    def later(tree, more):
        """connect_async_list in bash: after "a; b &", only b runs in the background."""
        if tree.get("note") == THEN:
            first, last = tree["kids"]
            return join("cm_connection", THEN, [first, later(last, more)])
        return join("cm_connection", "& start it, don't wait", [tree, *more])

    def redirections(node):
        kind = {">": "r_output_direction", ">>": "r_appending_to", "<": "r_input_direction"}
        return [
            {"name": "REDIRECT", "note": f"{kind[op]}: {text[slice(*words[id(w)])]}", "span": list(words[id(w)])}
            for op, w in node.redirs
        ]

    def named(role, tree):
        return tree | {"name": f"{role} → {tree['name']}"}

    def draw_test(test, invert=""):
        op, *sides = test
        if op == "!":
            return draw_test(sides[0], "" if invert else ", then the opposite")
        if op == "(":
            tree = draw_test(sides[0])
            return {"name": "COND_EXPR", "note": "( )" + invert, "kids": [tree], "span": tree["span"]}
        if op in ("&&", "||"):
            return join("COND_AND" if op == "&&" else "COND_OR", op + invert, [draw_test(side) for side in sides])
        kids = [{"name": "COND_TERM", "note": text[slice(*words[id(w)])], "span": list(words[id(w)])} for w in sides]
        name = "COND_UNARY" if len(sides) == 1 else "COND_BINARY"
        return {"name": name, "note": op + invert, "kids": kids, "span": list(parser.span["check", id(test)])}

    def draw(node):
        if isinstance(node, tinysh.Seq):
            tree, waits = None, True
            for item, background in node.items:
                kid = draw(item)
                tree = kid if tree is None else join("cm_connection", THEN, [tree, kid]) if waits else later(tree, [kid])
                waits = not background
            return (tree if waits else later(tree, [])) if tree else {"name": "empty", "span": [0, 0]}
        if isinstance(node, tinysh.Not):
            tree = draw(node.body)
            return tree | {"note": (tree.get("note", "") + " · flag: turn the status round").strip(" ·")}
        if isinstance(node, tinysh.Logic):
            return join(
                "cm_connection",
                f"{node.op} only if the first {'works' if node.op == '&&' else 'fails'}",
                [draw(node.left), draw(node.right)],
            )
        if isinstance(node, tinysh.Pipe):
            first, *rest = node.parts
            return join(
                "cm_connection",
                "| run both, joined by a pipe",
                [draw(first), draw(rest[0] if len(rest) == 1 else tinysh.Pipe(rest))],
            )
        span = list(parser.span[id(node)])
        if isinstance(node, tinysh.If):
            tree = named("false_case", draw(node.otherwise)) if node.otherwise else None
            for i, (test, body) in reversed(list(enumerate(node.branches))):
                kids = [named("test", draw(test)), named("true_case", draw(body)), *([tree] if tree else [])]
                tree = join("cm_if" if i == 0 else "false_case → cm_if", "" if i == 0 else "an elif is an if inside", kids)
            return tree | {"kids": [*tree["kids"], *redirections(node)], "span": span}
        if isinstance(node, tinysh.For):
            head = {"name": "map_list", "note": " ".join(text[slice(*words[id(w)])] for w in node.words)}
            head["span"] = list(parser.span["head", id(node)])
            kids = [head, named("action", draw(node.body)), *redirections(node)]
            return {
                "name": "cm_select" if isinstance(node, tinysh.Select) else "cm_for",
                "note": "name: " + node.name,
                "kids": kids,
                "span": span,
            }
        if isinstance(node, tinysh.Arith):
            return {"name": "cm_arith", "note": node.text.strip(), "kids": redirections(node), "span": span}
        if isinstance(node, tinysh.Test):
            return {"name": "cm_cond", "note": "", "kids": [draw_test(node.check), *redirections(node)], "span": span}
        if isinstance(node, tinysh.Count):
            places = [parser.span["part", id(node), i] for i in range(3)]
            kids = [
                {"name": role, "note": text[a:b] or "1 (nothing written)", "span": [a, b]}
                for role, (a, b) in zip(("init", "test", "step"), places, strict=True)
            ]
            kids += [named("action", draw(node.body)), *redirections(node)]
            return {"name": "cm_arith_for", "note": "", "kids": kids, "span": span}
        if isinstance(node, tinysh.While):
            kids = [named("test", draw(node.test)), named("action", draw(node.body)), *redirections(node)]
            return {"name": "cm_until" if node.until else "cm_while", "note": "", "kids": kids, "span": span}
        if isinstance(node, tinysh.Case):
            kids = []
            for tests, body, ending in node.clauses:
                places = [words[id(w)] for w in tests]
                leaves = [{"name": "pattern", "note": text[a:b], "span": [a, b]} for a, b in places]
                action = [named("action", draw(body))] if body.items else []
                kids.append(join("PATTERN_LIST", "then the next one too" if ending == ";&" else "", leaves + action))
            note = "word: " + text[slice(*words[id(node.word)])]
            return {"name": "cm_case", "note": note, "kids": [*kids, *redirections(node)], "span": span}
        if isinstance(node, tinysh.Function):
            return {"name": "cm_function_def", "note": node.name, "kids": [draw(node.body)], "span": span}
        if isinstance(node, tinysh.Block):
            name = "cm_subshell" if node.copy else "cm_group"
            return {
                "name": name,
                "note": "in a copy" if node.copy else "in the shell itself",
                "kids": [draw(node.body), *redirections(node)],
                "span": span,
            }
        text_words = text[span[0] : span[1]]
        for op, w in node.redirs:
            a, b = words[id(w)]
            text_words = text_words.replace(text[text.rindex(op, 0, a) : b], "")
        return {"name": "cm_simple", "note": "words: " + text_words.strip(), "kids": redirections(node), "span": span}

    return draw(tree)


@app.function(hide_code=True)
def stages(text, style, values, order=None):
    """The words of the first simple command after every stage of the expander."""
    commands = simple_commands(tinysh.Parser(text).parse())
    if not commands:
        raise tinysh.ShellError("this line has no ordinary command whose words could be expanded")
    node = commands[0]
    names = {
        "variables": "variables and $(…)",
        "split": "splitting at spaces" if style == "bash" else "splitting (only $(…))",
        "match": "file names",
    }

    def show(words):
        out = []
        for word in words:
            runs = [(k, "".join(c for _, c in g)) for k, g in groupby(word, key=lambda m: m[0])]
            out.append(
                [
                    (k.replace("((", "("), f"$(({t}))" if "((" in k else f"$({t})" if "(" in k else f"${t}" if "$" in k else t)
                    for k, t in runs
                ]
            )
        return out

    plain = [[(k, c) for k, t in w for c in ([t] if "$" in k else t or [""])] for w in node.words]
    steps, error, result = [{"stage": "as typed", "words": show(plain)}], "", []

    def inner(command):
        shell, _, _ = pretend_run(command, style, values)
        return shell.screen.decode()

    try:
        expander = tinysh.Expander(style, {"HOME": "/home/ann"} | values, inner, lambda: list(FILES), order)
        result = expander.expand(
            node.words, lambda stage, words: steps.append({"stage": names.get(stage, stage), "words": show(words)})
        )
    except tinysh.ShellError as problem:
        error = str(problem)
    return {"steps": steps, "error": error, "count": len(result), "result": result}


@app.function(hide_code=True)
def oops(problem):
    return mo.md(
        f"**✗ {problem}** The parser stops here, so nothing runs. This page knows words, quotes, `$x`, `$(…)`, `*`, `|`, `&&`, `||`, `;`, `&`, `<`, `>`, `( )`, `{{ }}`, `if`, `for`, `select`, `while`, `until`, `case`, `[[ ]]` and whole-number arithmetic: `(( ))`, `$(( ))`, `for (( ))`."
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Inside a shell: bash and zsh

    You type `cat *.txt | grep $who > found` and press Enter. A chain of small parts turns those 29 characters
    into running programs, and bash and zsh build that chain differently. Everything here was checked against the source of both.
    """)
    return


@app.cell(hide_code=True)
def _():
    _top = mo.mermaid("""
    graph LR
        A["1. A loop<br/>of parts"] -->|"zoom into<br/>the first ones"| B["2. Text becomes<br/>a structure"]
        B -->|"its words still<br/>hold * and $"| C["3. One word<br/>becomes many"]
        C -->|"the words are<br/>ready: run them"| D["4. Processes<br/>and pipes"]
    """)
    _bottom = mo.mermaid("""
    graph LR
        D["4. Processes<br/>and pipes"] -->|"each leaves<br/>a status"| E["5. Choosing<br/>and repeating"]
        E -->|"a loop may<br/>never end"| F["6. Keeping<br/>control"]
        F -->|"add<br/>comfort"| G["7. Optional<br/>parts"]
        G -->|"put it<br/>together"| H["8. Two shells,<br/>one line"]
    """)
    mo.vstack([_top, _bottom])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: what is a process?": mo.md("""
            A **program** is a file; a **process** is a program that is running. The **kernel** (the core of Linux or macOS) keeps them apart:
            each has its own memory, its own current folder and its own number.

            Programs ask the kernel for things with **system calls**. Four make a shell possible:

            | Call | What happens |
            | :--- | :--- |
            | `fork` | the process is copied; both copies go on from the same point |
            | `execve` | the process forgets its program and becomes another one |
            | `waitpid` | sleep until a child has ended, and learn its **status**: 0 for success, 1–255 for trouble |
            | `exit` | end, and leave a status behind |
            """),
            "Optional refresher: open files are numbers": mo.md("""
            When a process opens a file, the kernel answers with a small number. From then on the process says "write to 5", not the file's name.

            | Number | Meaning by habit | Normally points to |
            | ---: | :--- | :--- |
            | 0 | input | the keyboard |
            | 1 | output | the screen |
            | 2 | error messages | the screen |

            A program such as `sort` always reads 0 and writes 1. **It never knows where they lead**, and the shell uses exactly that.
            """),
            "Optional refresher: typing in a shell": mo.md("""
            | You type | It means |
            | :--- | :--- |
            | `x=tea` then `$x` | remember a value, then use it |
            | `*.txt` | all files whose names end in `.txt` |
            | <code>a &#124; b</code> | what `a` writes becomes the input of `b` |
            | `a > file`, `a < file` | write into a file, read from a file |
            | `a; b`, `a && b`, <code>a &#124;&#124; b</code> | then; then, if it worked; then, if it failed |
            | `a &` | don't wait for it |
            | `$(a)` | put the output of `a` here |
            | `'…'`, `"…"` | take it literally; in double quotes `$` still works |
            | `if a; then b; else c; fi` | run `b` if `a` worked, otherwise `c` |
            | `for x in a b; do …; done` | once for each word, with `$x` set to it |
            | `while a; do …; done` | again and again, as long as `a` works; `until`: as long as it fails |
            | `case $x in a*) …;; *) …;; esac` | run the part behind the first pattern that fits |
            | `( … )`, `{ …; }` | a group of commands, in a copy of the shell or in the shell itself |
            """),
            "Optional refresher: signals": mo.md("""
            A **signal** is a tap on the shoulder from the kernel. Unless a process prepared something else, the tap decides what happens to it.

            | Signal | Sent when | Usual effect |
            | :--- | :--- | :--- |
            | `SIGINT` | Ctrl-C | end |
            | `SIGTSTP` | Ctrl-Z | freeze |
            | `SIGCONT` | `fg`, `bg` | go on |
            | `SIGTTIN` | a background process reads the keyboard | freeze |
            | `SIGCHLD` | a child ended or froze | nothing, but a shell listens |
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. A loop of parts

    A shell repeats one loop: read, understand, expand, run, wait. **Click each part**, and switch between the two shells to see where it lives in their source.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Ca(mode="map", data={"parts": PARTS, "links": LINKS}))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The whole loop is this short in the shell you will meet below. In bash it is `reader_loop` in `eval.c`, in zsh `loop` in `init.c`:

    ```python
    while True:
        text = input("$ ")             # line editor, or plain reading
        tree = Parser(text).parse()    # lexer and parser
        status = shell.run(tree)       # expander, lookup, executor, waiting
    ```

    ## 2. Text becomes a structure

    Zoom into the first parts. The **lexer** cuts text into words and signs, and the **parser** finds out what belongs together.
    **Type a line and move over any piece**: all three forms light up.
    """)
    return


@app.cell(hide_code=True)
def _():
    parse_line = mo.ui.text(value=LINE, label="Line", full_width=True)
    mo.vstack(
        [
            parse_line,
            mo.md(
                "Try `a && b | c; d &`, or `if a; then b; else c; fi`, or `for ((i=0; i<3; i++)); do a; done`, or `[[ $a = b* && ! -f $a ]]`, or leave a quote open: `echo 'hi`."
            ),
        ]
    )
    return (parse_line,)


@app.cell(hide_code=True)
def _(parse_line):
    def _draw(text):
        try:
            tree = bash_tree(text)
        except tinysh.ShellError as problem:
            return oops(problem)
        try:
            code, strings = wordcode(text)
        except tinysh.ShellError:
            code, strings = [], ""
        named = "".join(
            {v: k for k, v in SECRET.items()}.get(
                c, {"\0": "·", "\x9d": "'", "\x9e": '"', "\x9f": "\\", "\x8c": "$", "\x89": "(", "\x8b": ")"}.get(c, c)
            )
            for c in strings
        )
        return mo.ui.anywidget(Ca(mode="parse", data={"text": text, "tree": tree, "code": code, "strings": named}))

    _draw(parse_line.value) if parse_line.value.strip() else mo.md("Type a line first.")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(r"""
            | | bash | zsh |
            | :--- | :--- | :--- |
            | Who writes the parser? | a tool: **Yacc** makes it from the grammar in `parse.y` | people: one C function per rule (`par_list`, `par_simple`, …) |
            | The result | a **tree** of linked structs (`command.h`) | **wordcode**: one block of 32-bit numbers |
            | Why? | easy to walk, print and change | small, no pointers to follow, and it can be saved to a file |
            | So it can | print functions back nicely (`declare -f`) | also do that, and `zcompile` a script; big files are then mapped straight into memory |

            The numbers above are the real ones: I compared them with files that zsh 5.9 compiled itself, for 1,298 random programs. One exception: zsh sometimes stores a repeated word twice, so places in the text can differ.
            """),
            mo.md(
                "**Why not simply search for the closing bracket with a pattern?** Because no machine with a fixed number of states can count brackets:"
            ),
            proof(
                [
                    (r"m \text{ states}", "Suppose a machine with m states could tell balanced brackets from unbalanced ones."),
                    (
                        r"\underbrace{(((\cdots(}_{0,\,1,\,2,\,\dots,\,m}",
                        "Feed it 0, 1, 2, … up to m opening brackets. These are m + 1 different beginnings.",
                    ),
                    (
                        r"i \neq j \;:\; \text{state}(i) = \text{state}(j)",
                        "More beginnings than states: two of them must end in the same state.",
                    ),
                    (r"(^i\,)^i \;\text{ is balanced}, \quad (^j\,)^i \;\text{ is not}", "Now add i closing brackets to both."),
                    (
                        r"\text{same state} \Rightarrow \text{same answer}",
                        "But from the same state, the same input gives the same answer. So one answer is wrong.",
                    ),
                    (
                        r"\text{a parser must remember depth}",
                        "Functions that call themselves, or Yacc's stack, provide that memory.",
                    ),
                ]
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. One word becomes many

    The structure is ready, but its words still say `*.txt` and `$who`. The **expander** turns them into the final words, stage by stage.
    **Change the values** and compare the shells.
    """)
    return


@app.cell(hide_code=True)
def _():
    expand_line = mo.ui.dropdown(
        {
            "cat $file": "cat $file",
            'cat "$file"': 'cat "$file"',
            "echo {1..$n}": "echo {1..$n}",
            "echo $star": "echo $star",
            "echo *.txt": "echo *.txt",
            "echo *.pdf": "echo *.pdf",
            "echo $(cat todo.txt)": "echo $(cat todo.txt)",
            "echo {tea,$file}-$n ~": "echo {tea,$file}-$n ~",
        },
        value="cat $file",
        label="Line",
    )
    own_line = mo.ui.text(placeholder="or type your own", label="")
    v_file = mo.ui.text(value="my plan.txt", label="`file=`")
    v_n = mo.ui.text(value="3", label="`n=`")
    v_star = mo.ui.text(value="*.txt", label="`star=`")
    mo.vstack([mo.hstack([expand_line, own_line], justify="start"), mo.hstack([v_file, v_n, v_star], justify="start", wrap=True)])
    return expand_line, own_line, v_file, v_n, v_star


@app.cell(hide_code=True)
def _(expand_line, own_line, v_file, v_n, v_star):
    def _draw(text):
        values = {"file": v_file.value, "n": v_n.value, "star": v_star.value, "who": "ann"}
        try:
            sides = {style: stages(text, style, values) for style in ("bash", "zsh")}
        except (tinysh.ShellError, Stuck, AttributeError, IndexError) as problem:
            return oops(problem)
        return mo.ui.anywidget(Ca(mode="expand", data={"sides": sides}))

    _draw(own_line.value.strip() or expand_line.value)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Three design choices explain most surprises:

    - **Order.** bash handles `{ }` first (`expand_word_list_internal` in `subst.c`), so `{1..$n}` is no range yet. zsh puts values in first (`prefork`), so it is.
    - **Splitting.** bash cuts the value of an unquoted `$file` at its spaces, as shells have since the 1970s. zsh doesn't, unless you `setopt shwordsplit`.
    - **No match.** bash passes `*.pdf` on unchanged; zsh stops with an error, which is safer for commands like `rm`.

    **Is the order really needed?** Drag bash's stages into another order and see which lines break.
    """)
    return


@app.cell(hide_code=True)
def _():
    order = mo.ui.anywidget(SortableList(value=["braces", "tilde", "variables", "split", "match"]))
    return (order,)


@app.cell(hide_code=True)
def _(order):
    _values = {"file": "my plan.txt", "n": "3", "star": "*.txt", "list": "notes.txt todo.txt"}
    _now = tuple(order.value["value"])
    _rows = []
    for _text, _what in {
        "cat *.txt": "file names keep their spaces",
        "cat $list": "one value, two words",
        "echo $star": "a pattern inside a value",
        "echo {1..$n}": "in bash, braces come before values",
        "echo {$list,x}": "one variable per brace option",
        "ls {~,/tmp}": "a home folder inside braces",
    }.items():
        _want = stages(_text, "bash", _values)["result"]
        _got = stages(_text, "bash", _values, _now)["result"]
        _show = " ".join(f"`{w or ' '}`" for w in _got[1:])
        _rows.append(f"| `{_text}` | {_what} | {_show} | {'✓' if _got == _want else '✗'} |")
    _bad = sum(r.endswith("✗ |") for r in _rows)
    _table = mo.md("| Line | What it needs | Words you get | |\n| :--- | :--- | :--- | :--- |\n" + "\n".join(_rows))
    _verdict = mo.md(
        f"**{'All six lines behave like bash.' if not _bad else f'{_bad} of 6 lines break.'}** "
        + ("Swap `split` and `match`: a file name with a space falls apart." if not _bad else "")
    )
    mo.hstack([order, mo.vstack([_table, _verdict])], justify="start", widths=[1, 3.4], gap=1.5)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Processes and pipes

    The words are ready: run them. The **executor** has only a few system calls to work with, and no call means "start `grep` with its output in a file".
    **Step through the line**: numbers inside each box are its open files, and the lines show where they lead.
    """)
    return


@app.cell(hide_code=True)
def _():
    run_line = mo.ui.dropdown(
        {
            "cat *.txt | grep $who > found": LINE,
            "grep ann notes.txt": "grep ann notes.txt",
            "echo hi | read v": "echo hi | read v",
            "x=$(echo hi)": "x=$(echo hi)",
            "(cd /tmp; ls) > list": "(cd /tmp; ls) > list",
            "echo hi > one > two": "echo hi > one > two",
            "cat notes.txt | sort | upper": "cat notes.txt | sort | upper",
        },
        value="cat *.txt | grep $who > found",
        label="Line",
    )
    own_run = mo.ui.text(placeholder="or type your own")
    run_style = mo.ui.radio(["bash", "zsh"], value="bash", inline=True, label="Shell")
    careless = mo.ui.checkbox(label="the shell forgets to close its ends of the pipes")
    mo.vstack([mo.hstack([run_line, own_run, run_style], justify="start", wrap=True), careless])
    return careless, own_run, run_line, run_style


@app.cell(hide_code=True)
def _(careless, own_run, run_line, run_style):
    _shell, _status, _end = pretend_run(own_run.value.strip() or run_line.value, run_style.value, careless=careless.value)
    if _shell.log:
        _end = _end or f"The line is done, with status {_status}."
        _shell.log[-1]["screen"] = _shell.screen.decode()
        _out = mo.ui.anywidget(Ca(mode="machine", data={"log": _shell.log, "end": _end, "first": 4}))
    else:
        _out = mo.md(
            _end or _shell.screen.decode() or "No system call was needed: the shell only changed something inside itself."
        )
    mo.vstack(
        [
            _out,
            mo.md(
                "Programs here: `cat`, `ls`, `grep`, `sort`, `wc`, `upper`. This is a pretend computer, and shows one possible order; a real one runs the children at the same time."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Now switch to **zsh** and compare:

    - **`echo hi | read v`**: zsh runs the *last* stage in the shell itself, so `v` survives. In bash it is set in a copy and lost.
    - **`echo hi > one > two`**: in bash the second file replaces the first. zsh starts a helper that writes to both (option `multios`).
    - **The line above**: bash and zsh both turn their copies directly into `cat` and `grep`. I compared the number of copies and programs with the real shells.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Why must cd be built in?": proof(
                [
                    (r"\text{shell: folder} = A", "Each process has its own current folder."),
                    (
                        r"\text{fork} \Rightarrow \text{shell: } A, \quad \text{copy: } A",
                        "To run a program, the shell makes a copy of itself. The copy gets its own folder entry.",
                    ),
                    (
                        r"\text{chdir}(B) \Rightarrow \text{shell: } A, \quad \text{copy: } B",
                        "A program can only change the process it runs in: the copy.",
                    ),
                    (
                        r"\text{exit} \Rightarrow \text{shell: } A",
                        "The copy ends, and its folder with it. The shell never moved.",
                    ),
                    (
                        r"\text{changes the shell} \Rightarrow \text{built in}",
                        "The same holds for variables, functions, jobs and traps.",
                    ),
                ]
            ),
            "When does a pipe end?": proof(
                [
                    (
                        r"\text{end of input} \iff \text{pipe empty and } w = 0",
                        "The kernel's rule. w counts all open writing ends, in every process.",
                    ),
                    (
                        r"w = \text{writer} + \text{shell} + \text{other copies}",
                        "fork copies the open files, so each copy of the shell holds the writing end too.",
                    ),
                    (
                        r"\text{writer exits} \Rightarrow w = \text{shell} + \text{other copies}",
                        "Ending closes only one's own files.",
                    ),
                    (
                        r"\text{shell waits for reader}, \quad \text{reader waits for } w = 0",
                        "If the shell still holds its end, each now waits for the other. Tick the box above to see it.",
                    ),
                    (
                        r"\text{so everyone else closes, always}",
                        "That is what all the close calls between fork and execve are for.",
                    ),
                ]
            ),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    _cost = pd.DataFrame(
        [("built-in: echo hi", "bash", 1.6), ("built-in: echo hi", "zsh", 0.7), ("a copy: (echo hi)", "bash", 546), ("a copy: (echo hi)", "zsh", 481),
         ("copy + program: /bin/echo hi", "bash", 4131), ("copy + program: /bin/echo hi", "zsh", 3946)],
        columns=["what", "shell", "time"],
    )  # fmt: skip
    _base = alt.Chart(_cost).encode(
        y=alt.Y("shell:N", title=None, axis=alt.Axis(ticks=False, domain=False)),
        x=alt.X(
            "time:Q",
            scale=alt.Scale(type="log", domain=[0.3, 20000]),
            title="Microseconds for one, on my computer (each step ×10)",
            axis=alt.Axis(values=[1, 10, 100, 1000, 10000], grid=True),
        ),
    )
    _chart = (
        alt.layer(
            _base.mark_point(filled=True, size=110, color=GREY).encode(tooltip=["what", "shell", "time"]),
            _base.mark_text(align="left", dx=10, color=GREY).encode(text=alt.Text("time:Q", format=",")),
        )
        .properties(width=420, height=38)
        .facet(
            row=alt.Row(
                "what:N",
                title=None,
                sort=list(_cost["what"].unique()),
                header=alt.Header(labelAngle=0, labelAlign="left", labelLimit=220),
            )
        )
        .configure_view(stroke=None)
    )
    mo.vstack(
        [
            mo.md("**So who answers when you type a name?** Give several things the name `ls`, then type it in different ways."),
            mo.ui.anywidget(Ca(mode="lookup")),
            mo.md(
                "The order matters for speed as well: `echo` exists as a program, but the built-in one was at least 2,500 times cheaper in my test."
            ),
            _chart,
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Choosing and repeating

    Each command left a **status**. `if`, `while` and `until` look at nothing else: their test is an ordinary command, and 0 means yes.
    **Step through a program**, or change it (click outside to run it).
    """)
    return


@app.cell(hide_code=True)
def _():
    flow_pick = mo.ui.dropdown(
        {
            "if: who mentions bob?": dedent("""
            for f in *.txt; do
              if grep -q bob "$f"; then
                echo "$f: yes"
              else
                echo "$f: no"
              fi
            done"""),
            "case: sort the lines of a file": dedent("""
            while read line; do
              case $line in
                ann*) echo "about ann";;
                *ann*) echo "mentions ann";;
                *) echo "something else";;
              esac
            done < notes.txt"""),
            "for: how many rounds?": dedent("""
            for x in $list; do
              echo "[$x]"
            done"""),
            "for: no such files": dedent("""
            for f in *.pdf; do
              echo "print $f"
            done
            echo done"""),
            "for ((…)): count": dedent("""
            for ((i = 1; i <= 3; i++)); do
              echo "$i times $i is $((i * i))"
            done"""),
            "for ((…)): move the goal": dedent("""
            n=3
            for ((i = 1; i <= n; i++)); do
              echo "round $i of $n"
              if [ $i = 2 ]; then n=5; fi
            done"""),
            "while: remember the last line": dedent("""
            cat todo.txt | while read line; do
              last=$line
            done
            echo "last: $last" """),
            "if: a test that breaks": dedent("""
            if [ $file = tea ]; then
              echo tea
            else
              echo "not tea"
            fi"""),
            "[[ … ]]: a test that doesn't": dedent("""
            if [[ $file = my* && -f $file ]]; then
              echo "$file is here"
            fi"""),
            "=~: take a text apart": dedent("""
            if [[ "call ann" =~ ^([a-z]+).([a-z]+)$ ]]; then
              echo "bash finds: ${BASH_REMATCH[2]}"
              echo "zsh finds: ${match[2]}"
            fi"""),
            "!: turn a status round": dedent("""
            if ! grep -q milk notes.txt; then
              echo "buy milk"
            fi"""),
            "((…)): count down": dedent("""
            n=3
            while ((n > 0)); do
              echo $n
              ((n--))
            done"""),
            "select: a menu": dedent("""
            { echo 9; echo 2; } |
            select drink in tea milk bread; do
              echo "you get: $drink"
              if [[ $drink ]]; then break; fi
            done"""),
            "while: never ends": dedent("""
            while true; do
              echo again
            done"""),
        },
        value="if: who mentions bob?",
        label="Program",
    )
    flow_style = mo.ui.radio(["bash", "zsh"], value="bash", inline=True, label="Shell")
    return flow_pick, flow_style


@app.cell(hide_code=True)
def _(flow_pick):
    flow_text = mo.ui.code_editor(flow_pick.value.strip(), language="shell", debounce=True, min_height=60)
    return (flow_text,)


@app.cell(hide_code=True)
def _(flow_pick, flow_style, flow_text):
    def _show(text):
        try:
            data = flow_data(text, flow_style.value, {"list": "tea milk bread", "file": "my plan.txt", "who": "ann"})
        except tinysh.ShellError as problem:
            return oops(problem)
        return mo.ui.anywidget(Ca(mode="flow", data=data)) if data["steps"] else mo.md("No command ran. " + data["end"])

    mo.vstack(
        [
            mo.hstack([flow_pick, flow_style], justify="start", wrap=True),
            flow_text,
            mo.md("Set before: `list='tea milk bread'`, `file='my plan.txt'`, `who=ann`."),
            _show(flow_text.value.strip()),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md(r"""
            Switch the shell and watch the right side: **bash follows a pointer** such as `true_case`, while **zsh jumps**, because each part says how many numbers it takes.

            | | bash (`execute_cmd.c`) | zsh (`loop.c`) |
            | :--- | :--- | :--- |
            | Choose | go to `true_case` or `false_case` | read the test; if it fails, skip the given length |
            | Repeat | run the tree called `action` again | set the reading place back: `state->pc = loop` |
            | Count: `for ((i=0; i<3; i++))` | keeps three texts, `init`, `test` and `step`, and works them out anew each time | the same, with the three texts among its numbers |
            | Steps of a half: `x+=0.5` | an error: whole numbers only | works, if you start at `x=0.0` |
            | `break 2` | a counter, `breaking`, that each loop lowers by one | the same idea, called `breaks` |
            | `break` at the end of a pipe | only ends a copy | ends the loop: the last stage is the shell |
            | `case tea in $p)` with `p='t*'` | `$p` works as a pattern | `$p` is plain text, unless you write `${~p}` |
            | After a match | `;;` stop, `;&` run the next part too, `;;&` test on | `;;`, `;&`, and <code>;&#124;</code> to test on |
            | Short forms | – | `for f (*.txt) echo $f`, `repeat 3 echo hi` |
            """),
            mo.md(r"""
            **Why `[[ … ]]` when there is `[ … ]`?** `[` is an ordinary command, so its words are split and matched before it sees them. `[[` belongs to the grammar: the parser already knows where each value begins and ends.

            | | bash | zsh |
            | :--- | :--- | :--- |
            | Parser for `[[` | written by hand, inside the grammar Yacc works with; it makes a small tree (`COND_AND`, …) | makes `COND` numbers |
            | `[[ tea = $p ]]` with `p='t*'` | yes: `$p` works as a pattern | no: `$p` is plain text |
            | `[[ abc =~ "a.c" ]]` | no: quotes make the dot a plain dot | yes: quotes change nothing |
            | Pieces found by `=~` | `${BASH_REMATCH[1]}`, …; number 0 is the whole match | `$match[1]`, …; the whole match is `$MATCH` |
            | After a match that fails | the pieces are gone | the old pieces stay |
            | `$x[1]` with `x=tea` | `tea[1]`: write `${x[1]}` for a list | `t`: number one of `x` |
            | `!` before a command | a flag on it: `CMD_INVERT_RETURN` | a flag in its number: `WC_SUBLIST_NOT` |
            | `! ! true` | fine: status 0 | a syntax error |
            | `((1/0))` | status 1 | status 2 |
            | `[[ a < B ]]` | follows your language: usually yes | compares character codes: no, capitals come first |
            | Menu of `select` | one under the other, prompt `#?` | side by side, prompt `?#` |
            | `select` when the answers run out | status 1 | the last status stays |

            In `((…))` a result of **0 means no**, the other way round from a status. So `((n--))` "fails" when n was 0.
            """),
            mo.md("**Which loops always end?** Try the last program above, then compare:"),
            proof(
                [
                    (
                        r"\text{for } x \text{ in } w_1, w_2, \dots, w_n",
                        "Both shells expand the words once, before the first round. So n is fixed.",
                    ),
                    (r"\text{rounds} \le n", "Each round uses up one word, and break can only make it shorter."),
                    (
                        r"\text{each body ends} \Rightarrow \text{the for loop ends}",
                        "Files created on the way don't matter: the list is already made.",
                    ),
                    (
                        r"\text{while: } s_1, s_2, s_3, \dots",
                        "A while loop runs its test anew before every round, and gets a new status.",
                    ),
                    (
                        r"s_k = 0 \text{ for all } k \;\Rightarrow\; \text{it never ends}",
                        "Nothing bounds the number of rounds. With the test true, the status is always 0.",
                    ),
                    (
                        r"\text{for } ((a;\ b;\ c)) \;=\; a,\ \text{ then while } b:\ \text{body},\ c",
                        "A while loop in disguise. Its body may move i or the goal, so it may never end.",
                    ),
                    (r"\text{so someone outside must stop it}", "That is the job of the next section."),
                ]
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Keeping control

    A loop may run for ever, and several programs may run at once, but there is one keyboard. The shell puts each pipeline into a **process group**, and the kernel remembers which group owns the terminal.
    **Start something, then press Ctrl-Z, `bg`, `fg`, Ctrl-C.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Ca(mode="jobs"))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **A race hides in there.** Right after `fork`, nobody knows whether the shell or its child runs first, so who should put the child into its group?
    Below, *you* are the kernel: choose who goes next for `cat … | sort`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Ca(mode="race"))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The table tries **every** possible order, so its last two rows are a proof for this pipeline. The shells found different cures:

    - **bash** lets both sides call `setpgid`; the second call changes nothing (`make_child` in `jobs.c`). Only then may the terminal be handed over: POSIX forbids giving it to a group that doesn't exist yet.
    - **zsh** lets only the child do it, but the shell waits on a tiny extra pipe until the child reports back (`execcmd_fork` in `exec.c`). That is why zsh opens one more pipe for each copy.

    ## 7. Optional parts

    Everything so far is needed to run a script. The rest is comfort, and here the two shells differ most. Bars show lines of source code.
    """)
    return


@app.cell(hide_code=True)
def _():
    _size = pd.DataFrame(SIZES, columns=["part", "bash", "zsh", "need"]).melt(
        ["part", "need"], var_name="shell", value_name="lines"
    )
    _base = alt.Chart(_size).encode(
        y=alt.Y("shell:N", title=None, axis=alt.Axis(ticks=False, domain=False)),
        x=alt.X(
            "lines:Q",
            title="Lines of code, with comments (bash 5.3, zsh of December 2026)",
            scale=alt.Scale(domain=[0, 125000]),
            axis=alt.Axis(format="~s", tickCount=5),
        ),
        tooltip=["part", "shell", alt.Tooltip("lines:Q", format=",")],
    )
    _chart = (
        alt.layer(
            _base.mark_bar(size=12, cornerRadiusEnd=4).encode(
                color=alt.Color(
                    "need:N",
                    scale=alt.Scale(domain=["needed", "optional"], range=["#257de0", GREY]),
                    legend=alt.Legend(title=None, orient="top"),
                )
            ),
            _base.mark_text(align="left", dx=5, color=GREY).encode(text=alt.Text("lines:Q", format=",")),
        )
        .properties(width=430, height=36)
        .facet(
            row=alt.Row(
                "part:N",
                title=None,
                sort=[s[0] for s in SIZES],
                header=alt.Header(labelAngle=0, labelAlign="left", labelLimit=190),
            ),
            spacing=7,
        )
        .configure_view(stroke=None)
    )
    mo.vstack(
        [
            _chart,
            mo.md(
                "zsh's largest part isn't written in C at all: its 972 completion functions are shell code. For bash, the same knowledge lives in a separate project, *bash-completion*, not counted here."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    login = mo.ui.checkbox(value=True, label="login shell (first one after signing in)")
    interactive = mo.ui.checkbox(value=True, label="interactive (a person types)")
    return interactive, login


@app.cell(hide_code=True)
def _(interactive, login):
    def _startup(is_login, is_interactive):
        bash = (
            ["/etc/profile", "the first of ~/.bash_profile, ~/.bash_login, ~/.profile"]
            if is_login
            else ["~/.bashrc"]
            if is_interactive
            else []
        )
        bash += [] if is_interactive else ["the file named in $BASH_ENV, if set"]
        zsh = ["zshenv"] + ["zprofile"] * is_login + ["zshrc"] * is_interactive + ["zlogin"] * is_login
        return bash, [f"/etc/{f}, then ~/.{f}" for f in zsh]

    _bash, _zsh = _startup(login.value, interactive.value)
    _list = lambda files: "<br>".join(f"{i}. {f}" for i, f in enumerate(files, 1)) or "nothing"
    startup_view = mo.vstack(
        [
            mo.md(
                "**Startup files** are ordinary shell code, run before the first prompt. Which ones depends on how the shell was started:"
            ),
            mo.hstack([login, interactive], justify="start"),
            mo.md(f"| bash reads | zsh reads |\n| :--- | :--- |\n| {_list(_bash)} | {_list(_zsh)} |"),
            mo.md(
                "In bash a login shell skips `~/.bashrc`, so most people load it from `~/.bash_profile`. zsh reads its files in layers instead. (Systems may move or add files in `/etc`.)"
            ),
        ]
    )
    return (startup_view,)


@app.cell(hide_code=True)
def _(startup_view):
    mo.ui.tabs(
        {
            "Line editor": mo.vstack(
                [
                    mo.ui.anywidget(Ca(mode="editor")),
                    mo.md("""
                    | | bash: Readline | zsh: ZLE |
                    | :--- | :--- | :--- |
                    | What it is | a separate library that other programs use too, such as `gdb` | a module of zsh, loaded when the first prompt needs it |
                    | It knows about the shell | only through hooks; it returns a finished line | everything: it can ask the lexer and the completion system |
                    | Your own key action | `bind -x` runs a command that may change `$READLINE_LINE` | `zle -N` makes a shell function a full *widget*, equal to the built-in ones |
                    """),
                ]
            ),
            "Completion": mo.md("""
            Both must answer: what could stand here? In bash you give **one command a rule**; in zsh a whole system of functions describes **what the arguments mean**.

            ```bash
            # bash: fill a list of words; $2 is the word being typed
            _shop() { COMPREPLY=($(compgen -W "add list pay" -- "$2")); }
            complete -F _shop shop
            ```

            ```zsh
            #compdef shop
            # zsh, in a file called _shop in a folder of $fpath: words with explanations
            _values 'what to do' 'add[put something in the basket]' \\
                'list[show the basket]' 'pay[order it]'
            ```

            bash looks the rule up in a table (`pcomplete.c`) and lets Readline show the words. zsh calls your function in the middle of editing, and the
            function reports matches back, with groups, descriptions and menus (`compcore.c`).
            """),
            "Modules": mo.md("""
            | | bash | zsh |
            | :--- | :--- | :--- |
            | Built in at compile time | nearly everything | a core of commands; the rest is in 33 module folders |
            | Load more later | `enable -f file name` loads one built-in | `zmodload zsh/net/tcp` loads commands, variables, maths functions and conditions |
            | Without asking | no | yes: a module's commands are known in advance, and the first use loads it (`resolvebuiltin`) |

            Even zsh's line editor and completion are modules. Most scripts don't need them, so they never load them.
            """),
            "History": mo.md("""
            The history part keeps old lines, saves them to a file, and replaces signs such as `!!` (the last line) **before the lexer sees the text**.

            - **bash** uses the History library that comes with Readline. Lines are changed as a whole, in `pre_process_line`.
            - **zsh** does it inside its own input code (`histsubchar` in `hist.c`), character by character. Its `sharehistory` option lets several open shells share lines.
            """),
            "Prompt and hooks": mo.md(r"""
            A **hook** is a place where the shell runs *your* code.

            | When | bash | zsh |
            | :--- | :--- | :--- |
            | before each prompt | `PROMPT_COMMAND` | `precmd` functions |
            | before each command | `trap … DEBUG`, `PS0` | `preexec` functions, which get the line as text |
            | after changing folder | – | `chpwd` functions |
            | unknown command | `command_not_found_handle` | `command_not_found_handler` |
            | a signal arrives | `trap` | `trap`, or a function called `TRAPINT` |

            Prompts are small languages: `\w` in bash and `%~` in zsh both mean the current folder. zsh also has a prompt on the right (`RPROMPT`).
            """),
            "Startup files": startup_view,
            "More": mo.md("""
            | Optional part | What it adds | bash | zsh |
            | :--- | :--- | :--- | :--- |
            | Aliases | swap a word for other text | only as the first word; off in scripts | also anywhere (`alias -g`) or by file ending (`alias -s pdf=viewer`) |
            | Arrays | many values in one name | count from 0; `$a` is the first element | count from 1; `$a` is all elements |
            | Arithmetic | `$((…))` | whole numbers | whole numbers and fractions |
            | Patterns | richer `*` | `shopt -s extglob globstar` | `**` always; qualifiers such as `*(.om)`: plain files, newest first |
            | Process substitution | `<(cmd)`: output as a file | yes | yes, and `=(cmd)` with a real temporary file |
            | Emulation | act like another shell | `--posix`, or when started as `sh` | `emulate sh` or `ksh`, even for a single function |
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. Two shells, one line

    Now everything together. **Type one line and both shells run it**; the line below the table names the part that made the difference.
    """)
    return


@app.cell(hide_code=True)
def _():
    both_pick = mo.ui.dropdown(
        {
            "cat *.txt | grep $who > found; cat found": "cat *.txt | grep $who > found; cat found",
            "cat $file": "cat $file",
            "echo tea | read x; echo $x": "echo tea | read x; echo $x",
            "echo {1..$n}": "echo {1..$n}",
            "echo *.pdf; echo done": "echo *.pdf; echo done",
            "echo $star": "echo $star",
            "echo hi > one > two; wc -c < one": "echo hi > one > two; wc -c < one",
            "(who=bob); echo $who": "(who=bob); echo $who",
            "n=010; echo $((n + 1))": "n=010; echo $((n + 1))",
            "[[ notes.txt = $star ]] && echo yes": "[[ notes.txt = $star ]] && echo yes",
            "echo $who[1]": "echo $who[1]",
            "for x in $file; do echo $x; done": "for x in $file; do echo $x; done",
            "for i in 1 2; do echo $i | break; done; echo $i": "for i in 1 2; do echo $i | break; done; echo $i",
        },
        value="echo tea | read x; echo $x",
        label="Line",
    )
    both_own = mo.ui.text(placeholder="or type your own")
    mo.vstack(
        [
            mo.hstack([both_pick, both_own], justify="start"),
            mo.md("Set before: `who=ann`, `n=3`, `star='*.txt'`, `file='my plan.txt'`."),
        ]
    )
    return both_own, both_pick


@app.cell(hide_code=True)
def _(both_own, both_pick):
    def _both(line):
        values = {"who": "ann", "n": "3", "star": "*.txt", "file": "my plan.txt"}
        rows, runs = [], {}
        for style in ("bash", "zsh"):
            shell, status, end = pretend_run(line, style, values)
            forks = sum(e["call"].startswith("fork") for e in shell.log)
            calls = [e["call"] for e in shell.log if e["call"].startswith("execve")]
            runs[style] = shell
            shown = shell.screen.decode().rstrip().replace("|", "\\|").replace("\n", "<br>") or "(nothing)"
            rows.append(
                f"| **{style}** | {shown}{'<br>' + end if end else ''} | {forks} | {len(calls)} | {'–' if status is None else status} |"
            )
        bash, zsh = runs["bash"], runs["zsh"]
        text = " ".join(e["call"] for e in zsh.log)
        reasons = []
        if b"no matches found" in zsh.screen:
            reasons.append("**File names**: zsh gives up when nothing matches.")
        tree = tinysh.Parser(line).parse()
        numbered = re.search(r"\$\w+\[\d", line) and bash.screen != zsh.screen
        if numbered:
            reasons.append(
                "**Lexer and expander**: zsh reads `[1]` as “number one of it”. For bash it is ordinary text after the value."
            )
        for command in [] if numbered else simple_commands(tree):
            words = [stages_of(command, style, values) for style in ("bash", "zsh")]
            if words[0] != words[1] and None not in words:
                braces = any("{" in t for w in command.words for k, t in w if k == "typed")
                reasons.append(
                    "**Expander, order**: zsh puts the value in before it looks at the braces."
                    if braces
                    else "**Expander, splitting and matching**: bash works on the value again, zsh leaves it alone."
                )
        if "last stage" in " ".join(e["why"] for e in zsh.log) and bash.values != zsh.values:
            reasons.append("**Executor, last stage**: zsh runs it in the shell itself, so the variable survives.")
        if "helper" in " ".join(e["why"] for e in zsh.log):
            reasons.append("**Redirections**: zsh serves several files at once, with a helper process.")
        if "((" in line and bash.screen != zsh.screen and re.search(r"\b0\d", line):
            reasons.append("**Arithmetic**: in bash a number that starts with 0 counts in eights, so 010 is 8.")
        if not reasons and "select " in line and bash.screen != zsh.screen:
            reasons.append("**Select**: each shell draws its menu in its own way.")
        if not reasons and "[[" in line and bash.screen != zsh.screen:
            reasons.append(
                "**Patterns**: in bash a value still works as a pattern, and quotes switch one off. zsh treats values as plain text."
            )
        if not reasons and bash.screen != zsh.screen:
            reasons.append("**Executor**: what happens in a copy can't change the shell itself; compare the copies made.")
        if bash.screen == zsh.screen and bash.files == zsh.files and not reasons:
            reasons.append(
                "Nothing you can see. "
                + ("zsh still kept the last stage for itself." if "last stage" in text else "Both took the same steps.")
            )
        table = (
            "| | On the screen | Copies made | Programs started | Status |\n| :--- | :--- | ---: | ---: | ---: |\n"
            + "\n".join(rows)
        )
        return mo.md(table + "\n\n**What made the difference?** " + " ".join(dict.fromkeys(reasons)))

    def _safe(line):
        try:
            return _both(line)
        except tinysh.ShellError as problem:
            return oops(problem)

    _safe(both_own.value.strip() or both_pick.value)
    return


@app.function(hide_code=True)
def simple_commands(node):
    """All simple commands of a tree, from left to right."""
    if isinstance(node, tinysh.Simple):
        return [node]
    first = []
    match node:
        case tinysh.Seq():
            kids = [item for item, _ in node.items]
        case tinysh.Pipe():
            kids = node.parts
        case tinysh.Logic():
            kids = [node.left, node.right]
        case tinysh.If():
            kids = [part for branch in node.branches for part in branch] + [node.otherwise] * bool(node.otherwise)
        case tinysh.While():
            kids = [node.test, node.body]
        case tinysh.Case():
            kids = [body for _, body, _ in node.clauses]
        case tinysh.Test() | tinysh.Arith():
            kids = []
        case _:
            kids = [node.body]
            if isinstance(node, tinysh.For):  # its words are expanded like those of a command
                first = [tinysh.Simple(words=node.words)]
    return first + [s for kid in kids for s in simple_commands(kid)]


@app.function(hide_code=True)
def stages_of(command, style, values):
    if any(k.endswith("$(") for w in command.words for k, _ in w):
        return None
    try:
        return tinysh.Expander(style, values | {"HOME": "/home/ann"}, None, lambda: list(FILES)).expand(command.words)
    except tinysh.ShellError:
        return None


@app.cell(hide_code=True)
def _():
    def _cut(start, stop):
        a = TINYSH.index(start)
        return mo.md("```python\n" + dedent(TINYSH[a : TINYSH.index(stop, a)]).rstrip() + "\n```")

    mo.vstack(
        [
            mo.md(r"""
            **Read a shell that works.** `tinysh.py` is one file with the same parts, and `--zsh` switches its style. This page ran its lexer, parser and expander all along.
            """),
            mo.ui.tabs(
                {
                    "Lexer": _cut("def lex(text)", "def lex_dollar"),
                    "Parser": _cut("class Parser", "    def redirection(self)"),
                    "Expander": _cut("ORDER = {", "    def braces(self"),
                    "Split, match": _cut(
                        "    def split(self, word)", "# ---------------------------------------------------------------- executor"
                    ),
                    "Pipelines": _cut("    def start_pipeline", "    def wait(self"),
                    "Commands": _cut("    def run_simple", "    # ---- built-ins"),
                    "If, loops, case": _cut("    # ---- choosing and repeating", "    # ---- processes"),
                    "[[ ]]": _cut("    # [[ ... ]] has a small grammar", "    def select_(self)"),
                    "Arithmetic": _cut(
                        "class Math", "# ---------------------------------------------------------------- expander"
                    ),
                    "Redirections": _cut("    @contextlib.contextmanager\n    def redirected", "    def fan(self"),
                    "Jobs": mo.vstack(
                        [
                            _cut("    def fork(self)", "    def finish(self"),
                            _cut("    def wait(self", "    def capture"),
                            _cut("    def go_on", "    def tidy"),
                        ]
                    ),
                }
            ),
            mo.download(TINYSH.encode(), filename="tinysh.py", label="Download tinysh.py", mimetype="text/x-python"),
            mo.md(r"""
            ```bash
            python tinysh.py                                  # a prompt, with editing, history and jobs
            python tinysh.py --zsh -c 'echo hi | read v; echo $v'
            ```

            Needs Linux or macOS. I ran it against the real bash and zsh on random lines, and tested Ctrl-C, Ctrl-Z, `fg` and `bg` in a terminal. It is for learning, not for daily use.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Same part, two designs

    | Part | bash | zsh | What follows from it |
    | :--- | :--- | :--- | :--- |
    | Goal | follow the POSIX standard, stay predictable for scripts | be pleasant for people, and imitate others on request | different defaults everywhere |
    | Parser | generated by Yacc, builds a tree | written by hand, writes numbers | zsh can compile scripts to files |
    | Marks in words | flags on each word, plus a secret escape character | special characters replaced by secret ones | zsh sees at a glance if a word needs work |
    | Expansion | braces first; split and match values | values first; leave them whole | bash needs more quotes |
    | Last stage of a pipe | a copy, unless `lastpipe` is set | the shell itself | `read` at the end of a pipe works in zsh |
    | `> a > b` | the last one wins | writes to both | zsh needs a helper process |
    | Loops | run the same subtree again | move the reading place back | the same behaviour from two designs |
    | Process groups | shell and child both set them | the child sets them and reports | one more pipe per copy in zsh |
    | Short-lived memory | `malloc`, and lists of clean-up actions (`unwind_prot.c`) | a stack of memory pools (`pushheap`, `popheap`) | zsh can forget everything about a command at once |
    | Variables | hash tables, one per function call | one table; each variable carries its own get and set functions | zsh modules can invent live variables such as `$EPOCHSECONDS` |
    | Line editor | a library | a module | zsh's widgets can be shell functions |
    | Options | `set -o` and `shopt` | about 190, all in one table | zsh can become `sh` or `ksh` by switching a set of them |

    ## Try it yourself

    Write the heart of a lexer: cut a line into words at spaces, but keep text inside double quotes together, without the quotes.
    Click outside the box to run the tests.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def words(line):
            out, word, quoted = [], None, False
            for c in line:
                if c == " ":
                    if word is not None:
                        out.append(word)
                    word = None
                else:
                    word = (word or "") + c
            return out + [word] if word is not None else out
        """).strip(),
        language="python",
        debounce=True,
    )
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _tests = {
        "cat notes.txt": ["cat", "notes.txt"],
        "  ls   -l ": ["ls", "-l"],
        'cat "my plan.txt"': ["cat", "my plan.txt"],
        'echo a"b c"d': ["echo", "ab cd"],
        'echo "" x': ["echo", "", "x"],
        "": [],
    }

    def _run():
        try:
            got = [run_reader(editor.value, "words", (t,)) for t in _tests]
        except Exception as problem:  # noqa: BLE001
            return mo.md(f"**✗ {type(problem).__name__}:** {problem}")
        rows = [
            f"| {'✓' if g == w else '✗'} | `{t or ' '}` | `{g}` | `{w}` |" for (t, w), g in zip(_tests.items(), got, strict=True)
        ]
        good = all(g == w for g, w in zip(got, _tests.values(), strict=True))
        head = (
            "**All right.** That is a lexer: it remembers one thing, whether a quote is open."
            if good
            else '**Not yet.** Flip `quoted` when you meet a `"`. A quote also starts a word, even an empty one.'
        )
        return mo.md(head + "\n\n| | Line | Yours | Expected |\n| :--- | :--- | :--- | :--- |\n" + "\n".join(rows))

    mo.vstack([editor, _run()])
    return


@app.function(hide_code=True)
def run_reader(source, name, args, limit=20000):
    """Run the reader's function; stops endless loops."""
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
        return scope[name](*args)
    finally:
        sys.settrace(previous)


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Check yourself

    Something surprises you. Which part of the shell is responsible? Drag each answer to its case.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Which part did it?",
            left=[
                "rm deletes “my” and “plan.txt”, not “my plan.txt”",
                "The prompt changes to > and waits",
                "A variable set after a pipe is empty again",
                "sort never ends, though its input is finished",
                "A background program freezes when it reads the keyboard",
            ],
            right=[
                "the kernel: another group owns the terminal",
                "the expander split a value at its space",
                "the executor ran that stage in a copy",
                "somebody still holds the pipe's writing end",
                "the lexer still waits for a closing quote",
            ],
            correct_matches={0: 1, 1: 4, 2: 2, 3: 3, 4: 0},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "What this lesson leaves out": mo.md("""
            Arrays (apart from the pieces that `=~` finds), arithmetic with fractions or single bits, here-documents, traps in detail, coprocesses, restricted mode, translations, and how
            both shells handle characters of many bytes. `tinysh` also differs in small ways: for instance, it can't read a `case` inside `$(…)`, it always sorts by character codes, it only knows the file tests `-f`, `-d` and `-e`, and real bash treats `p{$x,q}s` as text and reads the variable `$xs`.
            """),
            "Sources": mo.md("""
            - bash 5.3 source: [ftp.gnu.org/gnu/bash](https://ftp.gnu.org/gnu/bash/), mostly `parse.y`, `subst.c`, `execute_cmd.c`, `jobs.c`, `redir.c`, `bashline.c`
            - zsh source, 22 December 2026: [github.com/zsh-users/zsh](https://github.com/zsh-users/zsh), mostly `lex.c`, `parse.c`, `subst.c`, `exec.c`, `jobs.c`, `mem.c`, `module.c` and `Zle/`
            - Behaviour, numbers and times were measured with bash 5.3.9 and zsh 5.9 on Linux
            """),
        }
    )
    return


if __name__ == "__main__":
    app.run()
