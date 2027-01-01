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
# title = "Lock-free data structures"
# summary = "Step two threads through a shared stack and lose data, write the compare-and-swap loop that saves it, fool that loop, and bet on real benchmarks: when does lock-free win, and when is a lock faster?"
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Lock-free data structures")

with app.setup:
    import functools
    import random
    import sys
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = thread A, amber = thread B, violet = lock,
    # pink = lock-free (compare-and-swap), green = right, red = wrong or wasted, grey = waiting or neutral.
    BASE = r"""
    const C = { A: "#2f7fe0", B: "#b57a00", lock: "#8a5cc2", free: "#cf4fa0", good: "#1f9d6b", bad: "#d64545", grey: "#8a8f98" };
    const el_ = (tag, cls = "", html = "") => { const d = document.createElement(tag); d.className = cls; d.innerHTML = html; return d; };
    const div = (cls, html) => el_("div", cls, html);
    const button = (text, act) => { const b = el_("button", "", text); b.addEventListener("click", act); return b; };
    const listen = (model, names, draw) => { names.forEach(n => model.on(`change:${n}`, draw)); draw(); return () => names.forEach(n => model.off(`change:${n}`, draw)); };
    const save = (model, values) => { Object.entries(values).forEach(([k, v]) => model.set(k, v)); model.save_changes(); };
    const choice = (list, act) => { const all = list.map(([v, t]) => [v, button(t, () => act(v))]); return [all.map(a => a[1]), now => all.forEach(([v, b]) => b.setAttribute("aria-pressed", v === now))]; };
    const slider = (label, min, max, step, act) => { const l = el_("label"), i = el_("input"), b = el_("b"); Object.assign(i, { type: "range", min, max, step }); i.setAttribute("aria-label", label); i.addEventListener("input", () => act(+i.value)); l.append(label, i, b); return [l, (v, text) => { i.value = v; b.textContent = text; }]; };
    const num = v => Math.round(v).toLocaleString("en-US");
    const esc = t => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;");
    const svg = (w, h, inner) => `<svg viewBox="0 0 ${w} ${h}" style="width:100%;max-width:${w}px;display:block">${inner}</svg>`;
    """

    BASE_CSS = """
    .lf { font: 14px system-ui, sans-serif; color: light-dark(#1f2328, #e6e6e6); max-width: 760px; }
    .lf button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .lf button[aria-pressed=true] { background: #8a8f9840; border-color: currentColor; }
    .lf button:disabled { opacity: .35; cursor: default; }
    .lf .bar { display: flex; flex-wrap: wrap; gap: 7px; margin: 6px 0; align-items: center; }
    .lf label { display: inline-flex; align-items: center; gap: 7px; margin-right: 14px; } .lf label b { min-width: 2.2em; font-variant-numeric: tabular-nums; }
    .lf input[type=range] { accent-color: #6b7280; width: 130px; }
    .lf .say { min-height: 2.9em; line-height: 1.45; margin: 8px 0; }
    .lf svg text { font: 13px system-ui, sans-serif; fill: currentColor; } .lf svg .dim { opacity: .7; font-size: 12px; }
    .lf .two { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 10px; }
    .lf .code { border: 1px solid #8a8f9866; border-top-width: 4px; border-radius: 6px; padding: 7px 9px; }
    .lf .code pre { font: 13px ui-monospace, monospace; margin: 7px 0; line-height: 1.6; } .lf .code pre div { padding: 0 6px; border-radius: 4px; white-space: pre; overflow-x: auto; }
    .lf .code small { opacity: .8; font-family: ui-monospace, monospace; }
    .lf .dots { display: flex; flex-wrap: wrap; gap: 4px; } .lf .dots button { width: 15px; height: 15px; padding: 0; border-radius: 4px; border: 2px solid transparent; }
    .lf .dots button[aria-pressed=true] { border-color: currentColor; }
    .lf .key { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; margin: 2px 0 6px; } .lf .key i { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }
    """

    LINES = {
        "plain": ["old = top", "node.next = old", "top = node"],
        "lock": ["lock.take()", "old = top", "node.next = old", "top = node", "lock.give_back()"],
        "check": ["old = top", "node.next = old", "if top == old:        # else start again", "    top = node"],
        "cas": ["old = top", "node.next = old", "CAS(top, old, node)   # failed? start again"],
        "aba": ["old = top", "next = old.next", "CAS(top, old, next)   # failed? start again"],
        "tag": ["old, tag = top", "next = old.next", "CAS(top, (old, tag), (next, tag + 1))"],
    }
    OTHER = ["first = pop()", "second = pop()", "push(first)   # uses the node again"]

    # For each choice of missing parts: all orders, wrong orders, and some wrong ones to look at.
    # Counted beforehand with check_parts() below, because the largest takes a while.
    BROKEN = {
        "": (3945, 0, []),
        "one": (43185, 23946, ["AAABBBABBBBBBBB", "AAABBBBBBBBABBB", "AAABBBBBBBBBBAB", "AAABBBBBBBBBBBA"]),
        "retry": (165, 161, ["AABABBBBB", "AABBBABBBBB", "BBBAABABBBB", "BBBBBBAABAB"]),
        "tag": (3945, 18, ["AABBBBBBBBA"]),
        "order": (14500, 2562, ["BBBBBBBBAAAB"]),
        "one retry": (649, 645, ["AAABABBBBBB", "AAABBBBBABBBBB", "AAABBBBBBBBBAB", "AABBBBABBBBBBB"]),
        "one tag": (43185, 23976, ["AAABBBABBBBBBBB", "AAABBBBBBBBABBB", "AAABBBBBBBBBBAB", "AAABBBBBBBBBBBA"]),
        "one order": (130977, 49868, ["AAABBBABBBBBBBBB", "AAABBBBBBBBABBBB", "AAABBBBBBBBBBBAB", "AAABBBBBBBBBBBBA"]),
        "retry tag": (165, 155, ["AABABBBBB", "AABBBABBBBB", "AABBBBBBBBA", "BBBAABABBBB"]),
        "order retry": (220, 214, ["AABABBBBB", "BBBBBBAABAB", "AABBBABBBBBB", "BBBAABABBBBB"]),
        "order tag": (14428, 2580, ["AABBBBBBBBAB", "AABBBBBBBBBA", "ABBBBBBBABAB"]),
        "one retry tag": (649, 633, ["AAABABBBBBB", "AAABBBBBBBBBAB", "AABBBBABBBBBBB", "BBBBAAABABBBBB"]),
        "one order retry": (791, 784, ["AAABABBBBBB", "AAABBBBBBBBBAB", "BBBBAAABBBBBAB", "BBBBBBBBAAABAB"]),
        "one order tag": (130851, 49928, ["AAABBBABBBBBBBBB", "AAABBBBBBBBABBBB", "AAABBBBBBBBBBBAB", "AAABBBBBBBBBBBBA"]),
        "order retry tag": (220, 205, ["AABABBBBB", "BBBBBBAABAB", "AABBBABBBBBB", "AABBBBBBBBAB"]),
        "one order retry tag": (833, 798, ["AAABABBBBBB", "AAABBBBBBBBBAB", "BBBBBBBBAAABAB", "AABBBBABBBBBBBB"]),
    }

    THREADS = [1, 2, 4, 8, 12, 24]
    SPEED = {  # million operations per second, mean of two runs of benchmark.cpp
        "hammer lock": [69.7, 41.7, 21.4, 27.6, 29.8, 31.7],
        "hammer lockfree": [50.2, 9.73, 5.17, 1.69, 1.44, 1.45],
        "busy lock": [0.273, 0.547, 1.08, 0.851, 0.706, 0.75],
        "busy lockfree": [0.272, 0.545, 1.07, 1.86, 2.05, 2.13],
        "read lock": [145.0, 83.9, 43.5, 60.1, 64.2, 67.3],
        "read shared lock": [59.3, 36.0, 20.2, 27.8, 27.7, 27.5],
        "read lockfree": [502.0, 1010.0, 2000.0, 3880.0, 4500.0, 4600.0],
        "slow lock": [0.28, 0.242, 0.243, 0.243, 0.241, 0.24],
        "slow lockfree": [0.281, 0.373, 0.444, 0.478, 0.48, 0.481],
        "stall lock": [0.001, 0.001, 0.001, 0.016, 0.0025, 0.026],
        "stall lockfree": [0.001, 0.542, 1.62, 3.75, 4.73, 5.01],
    }

    HPP = r'''
    #pragma once
    #include <array>
    #include <atomic>
    #include <cstddef>
    #include <cstdint>
    #include <optional>

    // A lock-free stack with room for N values. Any number of threads may push and pop.
    template <class T, std::uint32_t N>
    class LockFreeStack {
        static constexpr std::uint32_t END = UINT32_MAX;
        struct Top { std::uint32_t node, tag; };  // 8 bytes: one compare-and-swap covers both
        struct Node { T value; std::atomic<std::uint32_t> next; };

        std::array<Node, N> nodes;
        alignas(128) std::atomic<Top> top{Top{END, 0}};
        alignas(128) std::atomic<Top> spare{Top{0, 0}};  // unused nodes, kept in the same way

        void link(std::atomic<Top>& head, std::uint32_t node) {
            Top old = head.load(std::memory_order_relaxed);
            do {
                nodes[node].next.store(old.node, std::memory_order_relaxed);
            } while (!head.compare_exchange_weak(old, {node, old.tag + 1},
                         std::memory_order_release, std::memory_order_relaxed));
        }

        std::uint32_t unlink(std::atomic<Top>& head) {
            Top old = head.load(std::memory_order_acquire);
            while (old.node != END) {
                std::uint32_t next = nodes[old.node].next.load(std::memory_order_relaxed);
                if (head.compare_exchange_weak(old, {next, old.tag + 1},
                        std::memory_order_acquire, std::memory_order_acquire))
                    break;
            }
            return old.node;
        }

    public:
        LockFreeStack() {
            for (std::uint32_t i = 0; i < N; ++i) nodes[i].next = i + 1 < N ? i + 1 : END;
        }

        bool push(T value) {  // false: the stack is full
            std::uint32_t node = unlink(spare);
            if (node == END) return false;
            nodes[node].value = value;
            link(top, node);
            return true;
        }

        std::optional<T> pop() {  // nothing: the stack is empty
            std::uint32_t node = unlink(top);
            if (node == END) return std::nullopt;
            T value = nodes[node].value;
            link(spare, node);
            return value;
        }
    };

    // A queue for exactly one pushing and one popping thread. It needs no compare-and-swap.
    template <class T, std::size_t N>
    class Ring {
        std::array<T, N> slots;
        alignas(128) std::atomic<std::size_t> head{0};  // only the popping thread writes this
        alignas(128) std::atomic<std::size_t> tail{0};  // only the pushing thread writes this

    public:
        bool push(T value) {
            std::size_t t = tail.load(std::memory_order_relaxed);
            if (t - head.load(std::memory_order_acquire) == N) return false;  // full
            slots[t % N] = value;
            tail.store(t + 1, std::memory_order_release);  // publish: the slot is filled
            return true;
        }

        std::optional<T> pop() {
            std::size_t h = head.load(std::memory_order_relaxed);
            if (h == tail.load(std::memory_order_acquire)) return std::nullopt;  // empty
            T value = slots[h % N];
            head.store(h + 1, std::memory_order_release);  // publish: the slot is free
            return value;
        }
    };

    // The loop itself, for any small value: update(x, [](int v) { return v * 2; });
    template <class T, class F>
    T update(std::atomic<T>& shared, F change) {
        T old = shared.load(std::memory_order_acquire);
        while (!shared.compare_exchange_weak(old, change(old),
                   std::memory_order_acq_rel, std::memory_order_acquire)) {
        }  // a failed swap has loaded the newest value into `old`
        return old;
    }
    '''
    BENCH = r'''
    // c++ -std=c++20 -O3 -pthread benchmark.cpp -o benchmark && ./benchmark
    #include "lockfree.hpp"

    #include <algorithm>
    #include <chrono>
    #include <cstdio>
    #include <ctime>
    #include <mutex>
    #include <shared_mutex>
    #include <thread>
    #include <vector>

    using Number = unsigned long;
    using namespace std::chrono_literals;
    constexpr auto relaxed = std::memory_order_relaxed;
    constexpr auto acquire = std::memory_order_acquire;

    Number work(Number x, int steps) {  // about 2 ns per step; the compiler can't skip it
        for (int i = 0; i < steps; ++i) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            asm volatile("" : "+r"(x));
        }
        return x;
    }

    // Runs `operation(thread, x)` on all threads for 0.3 s, 5 times. Prints the median speed.
    template <class F>
    void measure(const char* name, int threads, F operation) {
        struct alignas(128) Count { long n = 0; };
        std::vector<std::pair<double, double>> runs;
        for (int run = 0; run < 5; ++run) {
            std::atomic<bool> go{false}, stop{false};
            std::vector<Count> counts(threads);
            std::vector<std::thread> pool;
            for (int i = 0; i < threads; ++i)
                pool.emplace_back([&, i] {
                    Number x = i * 77 + 1;
                    while (!go) std::this_thread::yield();
                    while (!stop.load(relaxed)) { operation(i, x); ++counts[i].n; }
                });
            auto start = std::chrono::steady_clock::now();
            auto cpu = std::clock();
            go = true;
            std::this_thread::sleep_for(300ms);
            stop = true;
            double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            for (auto& t : pool) t.join();
            double busy = double(std::clock() - cpu) / CLOCKS_PER_SEC, n = 0;
            for (auto& c : counts) n += c.n;
            runs.push_back({n / seconds / 1e6, busy / n * 1e6});
        }
        std::sort(runs.begin(), runs.end());
        std::printf("%s,%d,%.3f,%.3f\n", name, threads, runs[2].first, runs[2].second);
        std::fflush(stdout);
    }

    struct LockedStack {
        std::mutex mutex;
        std::vector<Number> items;
        void push(Number x) { std::lock_guard guard(mutex); items.push_back(x); }
        void pop() { std::lock_guard guard(mutex); if (!items.empty()) items.pop_back(); }
    };

    int main() {
        std::puts("case,threads,million per second,CPU microseconds each");
        for (int threads : {1, 2, 4, 8, 12, 24}) {
            static LockedStack locked;
            static LockFreeStack<Number, 1024> lockfree;
            for (int rest : {0, 1000}) {  // other work after each push and each pop
                auto use = [&](auto& stack) {
                    return [&, rest](int, Number& x) { stack.push(x); x = work(x, rest); stack.pop(); x = work(x, rest); };
                };
                measure(rest ? "busy lock" : "hammer lock", threads, use(locked));
                measure(rest ? "busy lockfree" : "hammer lockfree", threads, use(lockfree));
            }

            static std::mutex mutex;
            static std::shared_mutex shared;
            static Number plain = 1;
            static std::atomic<Number> atomic{1};
            measure("read lock", threads, [](int, Number& x) { std::lock_guard g(mutex); x = work(x + plain, 0); });
            measure("read shared lock", threads, [](int, Number& x) { std::shared_lock g(shared); x = work(x + plain, 0); });
            measure("read lockfree", threads, [](int, Number& x) { x += atomic.load(acquire); asm volatile("" : "+r"(x)); });

            // A change that takes about 2 microseconds, then as much other work.
            measure("slow lock", threads, [](int, Number& x) {
                { std::lock_guard g(mutex); plain = work(plain, 1000); }
                x = work(x, 1000);
            });
            measure("slow lockfree", threads, [](int, Number& x) {
                update(atomic, [](Number v) { return work(v, 1000); });
                x = work(x, 1000);
            });

            // The same short change, but thread 0 falls asleep for 1 ms in the middle of each of its own.
            measure("stall lock", threads, [](int i, Number& x) {
                { std::lock_guard g(mutex); if (i == 0) std::this_thread::sleep_for(1ms); plain = work(plain, 1); }
                x = work(x, 1000);
            });
            measure("stall lockfree", threads, [](int i, Number& x) {
                update(atomic, [i](Number v) { if (i == 0) std::this_thread::sleep_for(1ms); return work(v, 1); });
                x = work(x, 1000);
            });
        }
    }
    '''
    HPP, BENCH = (dedent(text).strip() + "\n" for text in (HPP, BENCH))


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def part(start, end):
    """The lines of lockfree.hpp from one text to another."""
    return dedent(HPP[HPP.index(start) : HPP.index(end) if end else None]).strip()


@app.function(hide_code=True)
def explore(replay, limit=40):
    """Every order in which two threads can take their steps. replay(order) -> (who can move, result)."""
    found, todo = [], [""]
    while todo:
        order = todo.pop()
        ready, result = replay(order)
        if not ready:
            found.append((order, result))
        elif len(order) >= limit:
            found.append((order, None))
        else:
            todo += [order + name for name in reversed(ready)]
    return found


@app.function(hide_code=True)
def programs(mode):
    """Two threads as generators. Each `yield` names the line that runs next: others may go first."""

    def push(w, me, v):
        while True:
            if mode == "lock":
                yield 0
                while w["owner"]:
                    w["say"] = f"{me} waits: {w['owner']} has the lock. If {w['owner']} never runs again, {me} waits forever."
                    yield 0
                w["owner"] = me
                w["say"] = f"{me} takes the lock."
            at = 1 if mode == "lock" else 0
            yield at
            v["old"] = w["top"]
            w["say"] = f"{me} notes that top is {w['top']}."
            yield at + 1
            w["next"][me] = v["old"]
            w["say"] = f"{me}'s node points to {v['old']}. Nobody else can see it yet."
            yield at + 2
            if mode in ("plain", "lock"):
                stale = w["top"] != v["old"]
                w["say"] = f"{me} points top at its node." + (f" But {w['top']} was there: it is lost!" if stale else "")
                w["top"] = me
                if mode == "lock":
                    yield at + 3
                    w["owner"] = None
                    w["say"] = f"{me} gives the lock back."
                return
            if w["top"] != v["old"]:
                w["say"] = f"{me} expected {v['old']} but finds {w['top']}. It changes nothing and starts again."
                continue
            if mode == "check":
                w["say"] = f"{me} sees that top is still {v['old']}. That is true right now."
                yield at + 3
                stale = w["top"] != v["old"]
                w["say"] = f"{me} points top at its node." + (f" But {w['top']} came in after the check: it is lost!" if stale else "")
            else:
                w["say"] = f"Top is still {v['old']}, so it becomes {me}, in the same instant."
            w["top"] = me
            return

    def slow_pop(w, me, v):
        while True:
            yield 0
            v["old"], tag = w["top"], w["tag"]
            if mode == "tag":
                v["tag"] = tag
            w["say"] = f"{me} notes that top is {w['top']}" + (f", version {tag}." if mode == "tag" else ".")
            yield 1
            v["next"] = w["next"][v["old"]]
            w["say"] = f"{me} notes that {v['next']} comes after {v['old']}."
            yield 2
            if w["top"] == v["old"] and (mode == "aba" or tag == w["tag"]):
                w["top"], w["tag"] = v["next"], w["tag"] + 1
                w["held"][v["old"]] = me
                bad = w["held"].get(v["next"])
                w["say"] = f"Top is {v['old']}, as expected, so it becomes {v['next']}." + (
                    f" But {bad} took {v['next']} long ago!" if bad else ""
                )
                return
            why = f"version {w['tag']}, not {tag}" if w["top"] == v["old"] else f"{w['top']}"
            w["say"] = f"{me} finds {why}. It changes nothing and starts again."

    def busy(w, me, v):
        for line, action in enumerate(("pop", "pop", "push")):
            yield line
            if action == "pop":
                node = w["top"]
                w["top"] = w["next"][node]
                w["held"][node] = me
                w["say"] = f"{me} pops {node}."
            else:
                node = next(n for n, who in w["held"].items() if who == me)
                w["next"][node], w["top"] = w["top"], node
                del w["held"][node]
                w["say"] = f"{me} uses node {node} again, and pushes it."
            w["tag"] += 1

    return (slow_pop, busy) if mode in ("aba", "tag") else (push, push)


@app.function(hide_code=True)
def replay_steps(mode, order):
    """Run one order from the start, for the pictures in sections 1 to 3."""
    reuse = mode in ("aba", "tag")
    w = {"top": "X" if reuse else "1", "tag": 0, "owner": None, "held": {}, "say": ""}
    w["next"] = {"X": "Y", "Y": "Z", "Z": None} if reuse else {"1": "2", "2": None, "A": None, "B": None}
    local = {"A": {}, "B": {}}
    threads = {n: p(w, n, local[n]) for n, p in zip("AB", programs(mode))}
    line = {n: next(t) for n, t in threads.items()}
    for name in order:
        if line[name] is not None:
            line[name] = next(threads[name], None)
    chain, node = [], w["top"]
    while node and node not in chain:
        chain.append(node)
        node = w["next"][node]
    w.update(line=line, vars=local, chain=chain)
    return w


@app.function(hide_code=True)
def judge(mode, order):
    """(threads that can move, is the finished stack right?)"""
    w = replay_steps(mode, order)
    ready = [n for n in "AB" if w["line"][n] is not None and not (w["line"][n] == 0 and w["owner"])]
    nodes = [n for n in w["next"] if n not in w["held"]]
    return ready, sorted(w["chain"]) == sorted(nodes)


@app.function(hide_code=True)
@functools.cache
def all_orders(mode):
    return explore(lambda order: judge(mode, order))


@app.function(hide_code=True)
def replay_parts(parts, order):
    """A pops once; B pops twice and pushes the first node again with a new value. `parts` are switched on."""
    w = {"top": "X", "tag": 0, "next": {"X": "Y", "Y": "Z", "Z": None}, "value": {"X": "x", "Y": "y", "Z": "z"}}
    log, got = [], {"A": [], "B": []}

    def swap(me, old, tag, new):
        """Returns whether it worked. Takes one step, or two if it isn't one instruction."""
        same = w["top"] == old and ("tag" not in parts or w["tag"] == tag)
        if not same:
            log.append(f"{me}: top has changed")
            return False
        if "one" not in parts:
            log.append(f"{me}: top looks unchanged")
            yield
        w["top"], w["tag"] = new, w["tag"] + 1
        log.append(f"{me}: top = {new or 'empty'}")
        return True

    def pop(me):
        while True:
            yield
            old, tag = w["top"], w["tag"]
            log.append(f"{me}: reads top {old or 'empty'}")
            if old is None:
                got[me].append("nothing")
                return None
            yield
            following = w["next"][old]
            log.append(f"{me}: reads next {following or 'end'}")
            yield
            if (yield from swap(me, old, tag, following)):
                got[me].append(w["value"][old])
                log.append(f"{me}: gets {w['value'][old]}")
                return old
            if "retry" not in parts:
                got[me].append("gave up")
                return None

    def push(me, node, value):
        if "order" in parts:
            w["value"][node] = value
        while True:
            yield
            old, tag = w["top"], w["tag"]
            w["next"][node] = old
            log.append(f"{me}: reads top {old or 'empty'}, links {node}")
            yield
            if (yield from swap(me, old, tag, node)):
                break
            if "retry" not in parts:
                got[me].append("gave up")
                return
        if "order" not in parts:
            yield
            w["value"][node] = value
            log.append(f"{me}: {value} arrives in {node}")

    def busy():
        first = yield from pop("B")
        yield from pop("B")
        if first:
            yield from push("B", first, "new")

    threads = {"A": pop("A"), "B": busy()}
    alive = {n: next(t, "end") != "end" for n, t in threads.items()}
    for name in order:
        alive[name] = next(threads[name], "end") != "end"
    chain, node = [], w["top"]
    while node and len(chain) < 5:
        chain.append(w["value"][node])
        node = w["next"][node]
    return [n for n in "AB" if alive[n]], (tuple(got["A"]), tuple(got["B"]), tuple(chain)), log


@app.function(hide_code=True)
@functools.cache
def check_parts(parts):
    """All orders for one choice of parts, each with its verdict: could taking turns give this result?"""
    full = frozenset({"one", "retry", "tag", "order"})
    runs = explore(lambda order: replay_parts(parts, order)[:2])
    # Taking turns: A's whole pop goes before, between or after B's three operations.
    fair = {replay_parts(full, "B" * k + "AAA" + "B" * (8 - k))[1] for k in (0, 3, 6, 8)}
    return [(order, result in fair) for order, result in runs]


@app.function(hide_code=True)
def race(way, threads, inside, outside, stall, ticks=600):
    """A toy clock. Every thread repeats: other work, then one change of the shared stack."""
    rng = random.Random(7)
    state = [{"do": "rest", "left": round(outside * rng.uniform(0.2, 1)), "seen": 0, "start": 0} for _ in range(threads)]
    rows, queue, owner, version, done = [[] for _ in state], [], None, 0, [0] * threads
    asleep, until = None, 0
    for now in range(ticks):
        for i, s in enumerate(state):
            if s["do"] == "rest" and s["left"] <= 0:
                if way == "lock":
                    s["do"] = "wait"
                    queue.append(i)
                else:
                    s.update(do="try", left=inside, seen=version, start=now)
        if owner is None and queue:
            owner = queue.pop(0)
            state[owner].update(do="try", left=inside, start=now)
        if stall and asleep is None and now >= 100:  # one thread falls asleep in the middle of a change
            middle = [i for i, s in enumerate(state) if s["do"] == "try" and (s["left"] < inside or inside == 1)]
            if middle:
                asleep, until = middle[0], now + 250
        for i in rng.sample(range(threads), threads):  # who is first when two finish together
            s = state[i]
            if i == asleep and now < until:
                rows[i].append(("sleep", s["start"]))
                continue
            rows[i].append((s["do"], s["start"]))
            s["left"] -= s["do"] != "wait"
            if s["do"] == "try" and s["left"] <= 0:
                if way == "lock" or s["seen"] == version:
                    version += 1
                    done[i] += 1
                    owner = None
                    s.update(do="rest", left=round(outside * rng.uniform(0.6, 1.4)), start=now + 1)
                else:  # somebody else was faster, so this try was for nothing
                    rows[i] = [("waste", at) if kind == "try" and at == s["start"] else (kind, at) for kind, at in rows[i]]
                    s.update(left=inside, seen=version, start=now + 1)
    spans = []
    for row in rows:
        out = []
        for t, (kind, at) in enumerate(row):
            if out and out[-1][0] == kind and out[-1][3] == at:
                out[-1][2] = t + 1
            else:
                out.append([kind, t, t + 1, at])
        spans.append([span[:3] for span in out])
    share = {k: sum(e - s for row in spans for kind, s, e in row if kind == k) / (threads * ticks) for k in ("wait", "waste")}
    return {"rows": spans, "done": sum(done), "wait": share["wait"], "waste": share["waste"]}


@app.class_definition(hide_code=True)
class Stepper(anywidget.AnyWidget):
    """The reader is the scheduler: decides which thread takes the next step."""

    _esm = (
        BASE
        + r"""
    const AT = { A: [150, 34], B: [150, 118], "1": [350, 76], "2": [500, 76], X: [190, 76], Y: [350, 76], Z: [510, 76] };
    export default { render({ model, el }) {
      const box = div("lf"), bar = div("bar"), pic = div(""), two = div("two"), say = div("say"), ctl = div("bar"), dots = div("dots"), count = div(""); box.append(bar, pic, say, two, ctl, count, dots); el.append(box);
      const [bs, mark] = choice(model.get("modes"), v => save(model, { mode: v, order: "" })); bar.append(...bs);
      const go = n => save(model, { order: model.get("order") + n }), panel = {};
      for (const n of ["A", "B"]) { const d = div("code"), b = button(`Thread ${n}: take a step ▶`, () => go(n)), pre = el_("pre"), vars = el_("small"); d.style.borderTopColor = C[n]; d.append(b, pre, vars); two.append(d); panel[n] = [b, pre, vars]; }
      const undo = button("↶ Undo", () => save(model, { order: model.get("order").slice(0, -1) })), zero = button("Start again", () => save(model, { order: "" })), bad = button("Show an accident", () => save(model, { order: model.get("accident") })); ctl.append(undo, zero, bad); dots.style.marginTop = "5px";
      let shown = null;
      const draw = () => { const o = model.get("out"), order = model.get("order"); if (!o.next) return; mark(o.mode); undo.disabled = zero.disabled = !order; bad.style.display = model.get("accident") ? "" : "none";
        const finished = o.line.A === null && o.line.B === null, c1 = o.mode === "lock" ? C.lock : C.free; let g = `<defs>${["A", "B", "grey", "bad"].map(k => `<marker id="lf-${k}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" fill="${C[k]}"/></marker>`).join("")}</defs>`;
        const arrow = (x1, y1, to, k) => { const [x, y] = AT[to], far = "XYZ".includes(to) && x - x1 > 190; return far ? `<path d="M${x1} ${y1 - 12} C ${x1 + 50} 8 ${x - 60} 8 ${x - 20} ${y - 23}" fill="none" stroke="${C[k]}" stroke-width="2.5" marker-end="url(#lf-${k})"/>` : `<path d="M${x1} ${y1} L ${x - 37} ${y + (y1 - y) * .18}" stroke="${C[k]}" stroke-width="2.5" marker-end="url(#lf-${k})"/>`; };
        g += `<rect x="18" y="58" width="62" height="36" rx="18" fill="${C.grey}" fill-opacity=".2" stroke="currentColor" stroke-opacity=".6"/><text x="49" y="81" text-anchor="middle" style="font-weight:700">top</text>`; if (o.top) g += arrow(82, 76, o.top, "grey");
        if (o.mode === "tag") g += `<text x="49" y="112" text-anchor="middle">version ${o.tag}</text>`; if (o.mode === "lock") g += `<text x="49" y="128" text-anchor="middle" style="font-weight:700;fill:${o.owner ? C.lock : "currentColor"}">${o.owner ? "🔒 " + o.owner : "lock: free"}</text>`;
        for (const n of Object.keys(o.next)) { const [x, y] = AT[n], own = o.held[n], inside = o.chain.includes(n), wrong = inside ? !!own : finished && !own, k = own || (n === "A" || n === "B" ? n : "grey"); if (o.next[n]) g += arrow(x + 36, y, o.next[n], wrong ? "bad" : n === "A" || n === "B" ? n : "grey");
          g += `<rect x="${x - 34}" y="${y - 19}" width="68" height="38" rx="7" fill="${C[k]}" fill-opacity="${inside ? .32 : .1}" stroke="${wrong ? C.bad : C[k]}" stroke-width="${wrong ? 3.5 : 2}" ${inside ? "" : 'stroke-dasharray="5 4"'}/><text x="${x}" y="${y + 5}" text-anchor="middle" style="font-weight:700">${n}</text>`;
          const note = own ? (inside ? `✗ ${own} has it, yet it is in the stack` : `popped by ${own}`) : wrong ? "✗ lost" : ""; if (note) g += `<text x="${x}" y="${y + 34}" text-anchor="middle" style="${wrong ? "font-weight:700" : ""}">${note}</text>`; }
        pic.innerHTML = svg(600, 158, g);
        for (const n of ["A", "B"]) { const [b, pre, vars] = panel[n]; b.disabled = o.line[n] === null; pre.innerHTML = o.code[n].map((t, i) => `<div style="${o.line[n] === i ? `background:${C[n]}44` : ""}${t.includes("CAS") ? `;color:${C.free};font-weight:700` : t.includes("lock.") ? `;color:${C.lock};font-weight:700` : ""}">${esc(t)}</div>`).join(""); vars.textContent = o.line[n] === null ? "finished" : Object.entries(o.vars[n]).map(([k, v]) => `${k} = ${v ?? "nothing"}`).join(", ") || "\u00a0"; }
        const end = finished ? (o.right ? `<b style="color:${C.good}">✓ Right.</b> ${{ aba: "This order is harmless. Look for a red square.", plain: "This time the threads took turns. Most orders don't." }[o.mode] || "Both changes are in."} ` : `<b style="color:${C.bad}">✗ Wrong.</b> `) : ""; say.innerHTML = end + (esc(o.say) || "Both threads start at the same time. <b>You decide who takes the next step.</b>");
        if (shown !== o.mode) { shown = o.mode; dots.innerHTML = ""; model.get("orders").forEach(([s, ok]) => { const b = button("", () => save(model, { order: s })); b.title = s; b.setAttribute("aria-label", `Order ${s}, ${ok ? "right" : "wrong"}`); b.style.background = ok ? C.good : C.bad; b.dataset.s = s; dots.append(b); }); const all = model.get("orders"), w = all.filter(a => !a[1]).length; count.innerHTML = `<b>All ${all.length} possible orders:</b> ${w ? `${w} go wrong (red).` : "none goes wrong."} Click one to replay it.`; }
        dots.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b.dataset.s === order)); };
      return listen(model, ["out"], draw);
    } };
    """
    )
    _css = BASE_CSS
    modes = traitlets.List([]).tag(sync=True)
    mode = traitlets.Unicode("plain").tag(sync=True)
    order = traitlets.Unicode("").tag(sync=True)
    orders = traitlets.List([]).tag(sync=True)
    accident = traitlets.Unicode("").tag(sync=True)
    out = traitlets.Dict({}).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self._run()

    @traitlets.observe("mode", "order")
    def _run(self, change=None):
        runs = all_orders(self.mode)
        self.orders = [[order, right] for order, right in runs]
        self.accident = next((order for order, right in runs if not right), "")
        w = replay_steps(self.mode, self.order)
        code = {"A": LINES[self.mode], "B": OTHER if self.mode in ("aba", "tag") else LINES[self.mode]}
        self.out = {**w, "mode": self.mode, "code": code, "right": judge(self.mode, self.order)[1]}


@app.class_definition(hide_code=True)
class Publish(anywidget.AnyWidget):
    """Two writes on their way to another core, which may arrive in either order."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("lf"), bar = div("bar"), pic = div(""), ctl = div("bar"), say = div("say"); box.append(bar, pic, ctl, say); el.append(box);
      const [bs, mark] = choice([[false, "Without an order"], [true, "With release and acquire"]], v => save(model, { ordered: v, arrived: v ? [] : ["top"], looked: !v })); bar.append(...bs);
      const has = k => model.get("arrived").includes(k), send = k => save(model, { arrived: [...model.get("arrived"), k], looked: false });
      const v = button("Let “value” arrive", () => send("value")), t = button("Let “top” arrive", () => send("top")), look = button("B pops now", () => save(model, { looked: true })), zero = button("Start again", () => save(model, { arrived: [], looked: false })); ctl.append(v, t, look, zero);
      const draw = () => { const ord = model.get("ordered"), V = has("value"), T = has("top"), L = model.get("looked"), held = ord && !V; mark(ord); v.disabled = V; t.disabled = T || held;
        const core = (x, k, title) => `<rect x="${x}" y="18" width="200" height="130" rx="9" fill="${C[k]}" fill-opacity=".1" stroke="${C[k]}" stroke-width="2"/><text x="${x + 100}" y="38" text-anchor="middle" style="font-weight:700">${title}</text>`;
        let g = core(10, "A", "Thread A wrote") + core(510, "B", "Thread B sees") + `<text x="30" y="78">1. node.value = 42</text><text x="30" y="122">2. top = node</text><text x="530" y="78">node.value: ${V ? "42" : "old junk"}</text><text x="530" y="122">top: ${T ? "the new node" : "the old top"}</text>`;
        const msg = (y, on, text, stop) => `<path d="M212 ${y} H ${(on ? 424 : stop ? 232 : 290) - 2} M${(on ? 424 : stop ? 232 : 290) + 82} ${y} H 506" stroke="${C.grey}" stroke-width="1.5" stroke-dasharray="3 4"/><rect x="${on ? 424 : stop ? 232 : 290}" y="${y - 14}" width="80" height="28" rx="6" fill="${on ? C.good : C.grey}" fill-opacity=".35" stroke="${on ? C.good : C.grey}"/><text x="${on ? 464 : stop ? 272 : 330}" y="${y + 5}" text-anchor="middle">${text}</text>` + (stop ? `<path d="M322 ${y - 18} V ${y + 18}" stroke="${C.free}" stroke-width="4"/><text x="332" y="${y + 24}" class="dim">release: not before 1</text>` : "");
        pic.innerHTML = svg(720, 156, g + msg(73, V, "value") + msg(117, T, "top", held && !T));
        say.innerHTML = !L ? (ord ? "“top” can't arrive before “value”. Try to break it." : "Two writes are under way. Pick which arrives first, then let B pop.") : T && !V ? `<b style="color:${C.bad}">✗ B pops the new node and reads junk.</b> The swap itself was perfect. B just saw it too early.` : T ? `<b style="color:${C.good}">✓ B pops the new node and reads 42.</b>` : `<b style="color:${C.good}">✓ B still sees the old top.</b> That is fine: B was simply first.`; };
      return listen(model, ["ordered", "arrived", "looked"], draw);
    } };
    """
    )
    _css = BASE_CSS
    ordered = traitlets.Bool(False).tag(sync=True)
    arrived = traitlets.List(["top"]).tag(sync=True)
    looked = traitlets.Bool(True).tag(sync=True)


@app.class_definition(hide_code=True)
class Parts(anywidget.AnyWidget):
    """Remove parts of the construct and see how many orders break."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("lf"), list = div("two"), pic = div(""), say = div("say"), ex = div("bar"), log = div("bar"); box.append(list, pic, say, ex, log); el.append(box); log.style.cssText = "gap:4px;font:12px ui-monospace,monospace;min-height:120px;align-content:start";
      const P = [["one", "One instruction", "compare and write can't be split"], ["retry", "Retry", "after a failed swap, start again"], ["tag", "Version tag", "a node used again looks different"], ["order", "Release and acquire", "the value arrives before the node"]];
      const marks = P.map(([k, t, why]) => { const b = button("", () => { const off = model.get("off"); save(model, { off: off.includes(k) ? off.filter(x => x !== k) : [...off, k], pick: 0 }); }); b.style.cssText = "text-align:left;padding:7px 11px"; list.append(b); return () => { const on = !model.get("off").includes(k); b.setAttribute("aria-pressed", on); b.innerHTML = `<b style="color:${on ? C.good : C.bad}">${on ? "✓" : "✗"}</b> <b>${t}</b><br><span style="opacity:.8">${on ? why : "removed"}</span>`; }; });
      const draw = () => { const o = model.get("out"); if (!o.all) return; marks.forEach(f => f()); const share = o.bad / o.all, w = 700 * share;
        pic.innerHTML = svg(720, 62, `<text x="0" y="16">All ${num(o.all)} orders of the two threads</text><rect x="0" y="26" width="700" height="26" rx="5" fill="${C.good}"/>${o.bad ? `<rect x="0" y="26" width="${Math.max(3, w)}" height="26" rx="${Math.min(5, w / 2)}" fill="${C.bad}"/>` : ""}`);
        say.innerHTML = !o.bad ? `<b style="color:${C.good}">✓ No order breaks it.</b> Every result is one that taking turns could also give. Remove a part.` : `<b style="color:${C.bad}">✗ ${num(o.bad)} orders go wrong: ${share < .1 ? `1 in ${num(1 / share)}` : Math.round(100 * share) + "%"}.</b> ${share < .02 ? "A test would almost never catch this. Your users would." : ""}`;
        ex.innerHTML = ""; if (o.examples.length) ex.append(el_("span", "", "Replay a wrong one:"), ...o.examples.map((_, i) => { const b = button(String(i + 1), () => save(model, { pick: i })); b.setAttribute("aria-pressed", i === model.get("pick")); return b; }));
        log.innerHTML = o.log.map(t => `<span style="border:1px solid ${C[t[0]]};background:${C[t[0]]}22;border-radius:4px;padding:1px 6px">${esc(t)}</span>`).join("<span>›</span>") + (o.end ? `<div style="flex-basis:100%;font:14px system-ui;margin-top:5px">${o.end}</div>` : ""); };
      return listen(model, ["out"], draw);
    } };
    """
    )
    _css = BASE_CSS
    off = traitlets.List(["tag"]).tag(sync=True)
    pick = traitlets.Int(0).tag(sync=True)
    out = traitlets.Dict({}).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self._run()

    @traitlets.observe("off", "pick")
    def _run(self, change=None):
        total, bad, examples = BROKEN[" ".join(sorted(self.off))]
        log, end = [], ""
        if examples:
            parts = {"one", "retry", "tag", "order"} - set(self.off)
            _, (a, b, left), log = replay_parts(parts, examples[min(self.pick, len(examples) - 1)])
            end = f"A got <b>{', '.join(a)}</b>. B got <b>{', '.join(b)}</b>. In the stack: <b>{', '.join(left) or 'nothing'}</b>."
        self.out = {"all": total, "bad": bad, "examples": examples, "log": log, "end": end}


@app.class_definition(hide_code=True)
class Race(anywidget.AnyWidget):
    """The same work with a lock and without, as two timelines."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("lf"), row = div("bar"), pic = div(""), say = div("say"); box.append(row, pic, say); el.append(box);
      const S = [["threads", "Threads", 1, 8, 1], ["inside", "Time per change", 1, 40, 1], ["outside", "Other work", 0, 300, 20]].map(([k, t, a, b, s]) => { const [l, show] = slider(t, a, b, s, v => save(model, { [k]: v })); row.append(l); return () => show(model.get(k), model.get(k)); });
      const st = button("😴 One thread falls asleep mid-change", () => save(model, { stall: !model.get("stall") })); row.append(st);
      const F = { rest: [C.grey, .3], wait: [C.grey, 0], try: [C.good, 1], waste: [C.bad, .85], sleep: ["url(#lf-nap)", 1] };
      box.insertBefore(div("key", `<span><i style="background:${C.good}"></i>a change that counts</span><span><i style="background:${C.bad}"></i>a try for nothing</span><span><i style="background:${C.grey}4d"></i>other work</span><span><i style="border:1px solid ${C.grey}"></i>waiting</span><span><i style="background:repeating-linear-gradient(45deg,${C.lock},${C.lock} 2px,transparent 2px,transparent 5px)"></i>asleep</span>`), pic);
      const draw = () => { const o = model.get("out"); if (!o.lock) return; S.forEach(f => f()); st.setAttribute("aria-pressed", model.get("stall")); const n = model.get("threads"), h = 14; let g = `<defs><pattern id="lf-nap" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="3" height="6" fill="${C.lock}"/></pattern></defs>`, y = 0;
        for (const [k, t] of [["lock", "With a lock"], ["free", "Lock-free"]]) { const r = o[k]; g += `<text x="0" y="${y + 15}" style="font-weight:700;fill:${C[k]}">${t}</text><text x="100" y="${y + 15}">${num(r.done)} changes · ${Math.round(100 * (k === "lock" ? r.wait : r.waste))}% of all thread time ${k === "lock" ? "waiting" : "on tries for nothing"}</text>`; y += 23;
          r.rows.forEach(spans => { g += `<rect x="0" y="${y}" width="720" height="${h - 2}" fill="none" stroke="${C.grey}" stroke-opacity=".35"/>` + spans.filter(s => s[0] !== "wait").map(([q, a, b]) => `<rect x="${a * 1.2}" y="${y}" width="${Math.max(.6, (b - a) * 1.2 - (b - a > 2 ? .8 : 0))}" height="${h - 2}" fill="${F[q][0]}" fill-opacity="${F[q][1]}"/>`).join(""); y += h; }); y += 12; }
        pic.innerHTML = svg(720, y + 8, g + `<text x="720" y="${y + 4}" text-anchor="end" class="dim">time →</text>`);
        const a = o.lock.done, b = o.free.done; say.innerHTML = model.get("stall") && a < .8 * b ? "<b>The sleeper holds the lock, so everyone waits.</b> Without a lock, only the sleeper's own work is late." : n === 1 ? "<b>One thread: no difference.</b> Nobody is in the way." : o.lock.wait < .04 && o.free.waste < .04 ? "<b>They rarely meet, so both are fine.</b> Take the simpler one." : Math.abs(a - b) < .2 * Math.max(a, b) ? "<b>About as many changes either way.</b> The lock's losers wait, and could sleep. The lock-free losers work for nothing." : "Compare the green pieces."; };
      return listen(model, ["out"], draw);
    } };
    """
    )
    _css = BASE_CSS
    threads = traitlets.Int(5).tag(sync=True)
    inside = traitlets.Int(18).tag(sync=True)
    outside = traitlets.Int(40).tag(sync=True)
    stall = traitlets.Bool(False).tag(sync=True)
    out = traitlets.Dict({}).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self._run()

    @traitlets.observe("threads", "inside", "outside", "stall")
    def _run(self, change=None):
        setting = (self.threads, self.inside, self.outside, self.stall)
        self.out = {"lock": race("lock", *setting), "free": race("cas", *setting)}


@app.class_definition(hide_code=True)
class Bets(anywidget.AnyWidget):
    """Guess the winner of a real benchmark, then see the measurement."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("lf"), tabs = div("bar"), ask = div(""), bar = div("bar"), pic = div(""), say = div("say"); box.append(tabs, ask, bar, pic, say); el.append(box); ask.style.cssText = "min-height:2.9em;line-height:1.45;margin:8px 0";
      const T = model.get("threads"), R = model.get("rounds"), ticks = [.001, .01, .1, 1, 10, 100, 1000, 10000], fmt = v => v >= 100 ? num(v) : v >= 1 ? +v.toFixed(1) : +v.toPrecision(2);
      const tab = R.map((r, i) => button(r.name, () => save(model, { round: i }))), opts = [["lock", "The lock wins"], ["same", "No real difference"], ["free", "Lock-free wins"]].map(([v, t]) => [v, button(t, () => { const b = [...model.get("bets")]; if (b[model.get("round")]) return; b[model.get("round")] = v; save(model, { bets: b }); })]); tabs.append(...tab); bar.append(...opts.map(o => o[1]));
      const draw = () => { const i = model.get("round"), r = R[i], bet = model.get("bets")[i]; tab.forEach((b, j) => { b.setAttribute("aria-pressed", i === j); const q = model.get("bets")[j]; b.textContent = R[j].name + (q ? (q === R[j].winner ? " ✓" : " ✗") : ""); }); ask.innerHTML = r.ask + " <b>With 8 threads, who wins?</b>"; opts.forEach(([v, b]) => { b.setAttribute("aria-pressed", v === bet); b.disabled = !!bet && v !== bet; });
        const all = [...r.lock, ...r.free].filter(v => v), lo = Math.floor(Math.log10(Math.min(...all)) - .05), hi = Math.ceil(Math.log10(Math.max(...all)) + .05), X = k => 70 + k * 104, Y = v => 200 - 175 * (Math.log10(v) - lo) / (hi - lo); let g = "";
        if (bet) ticks.filter(t => Math.log10(t) >= lo - 1e-9 && Math.log10(t) <= hi + 1e-9).forEach(t => { g += `<line x1="62" x2="600" y1="${Y(t)}" y2="${Y(t)}" stroke="${C.grey}" stroke-opacity=".3"/><text class="dim" x="56" y="${Y(t) + 4}" text-anchor="end">${t.toLocaleString("en-US")}</text>`; }); T.forEach((t, k) => g += `<text x="${X(k)}" y="220" text-anchor="middle">${t}</text>`); g += `<text class="dim" x="330" y="238" text-anchor="middle">threads</text><text class="dim" x="4" y="12">million operations per second${bet ? "; each line is 10 times the one below" : ""}</text>`;
        if (bet) { const ends = ["lock", "free"].map(k => Y(r[k][5])), close = Math.abs(ends[0] - ends[1]) < 17; ["lock", "free"].forEach((k, j) => { const pts = r[k].map((v, q) => v ? [X(q), Y(v), v] : null).filter(Boolean); g += `<polyline points="${pts.map(p => p[0] + "," + p[1]).join(" ")}" fill="none" stroke="${C[k]}" stroke-width="2.5" ${k === "lock" ? 'stroke-dasharray="7 4"' : ""}/>` + pts.map(p => `<g><title>${k === "lock" ? "lock" : "lock-free"}: ${fmt(p[2])} million per second</title><circle cx="${p[0]}" cy="${p[1]}" r="5" fill="${C[k]}"/><circle cx="${p[0]}" cy="${p[1]}" r="14" fill="transparent"/></g>`).join(""); const up = ends[j] <= ends[1 - j] && !(ends[j] === ends[1 - j] && j); g += `<text x="602" y="${ends[j] + 4 + (close ? (up ? -9 : 9) : 0)}" style="font-weight:700;fill:${C[k]}">${k === "lock" ? "lock" : "lock-free"}</text>`; }); }
        else g += `<text x="330" y="112" text-anchor="middle" style="font-size:16px">Place your bet to see the measurement</text>`;
        pic.innerHTML = svg(680, 244, g); const a = r.lock[3], b = r.free[3]; say.innerHTML = bet ? `<b style="color:${bet === r.winner ? C.good : C.bad}">${bet === r.winner ? "✓ Right." : "✗ Not this time."}</b> At 8 threads: lock <b>${fmt(a)}</b>, lock-free <b>${fmt(b)}</b> million per second. ${r.why}` : ""; };
      return listen(model, ["round", "bets"], draw);
    } };
    """
    )
    _css = BASE_CSS
    threads = traitlets.List(THREADS).tag(sync=True)
    rounds = traitlets.List([]).tag(sync=True)
    round = traitlets.Int(0).tag(sync=True)
    bets = traitlets.List([""] * 5).tag(sync=True)


@app.function(hide_code=True)
def check_push(source, threads=2):
    """Run the reader's push() in every order of 2 threads. Returns (ok, message)."""

    class Shared:
        """The shared stack. It notices when one step touches it twice."""

        def __init__(self):
            self.__dict__.update(now="1", touched=0)

        def _touch(self):
            self.__dict__["touched"] += 1
            if self.touched > 1:
                raise RuntimeError("one step touches the stack twice: put a `yield` before each access")

        @property
        def top(self):
            self._touch()
            return self.now

        def __setattr__(self, name, value):
            if name == "top":
                self._touch()
                self.__dict__["now"] = value
            else:
                raise RuntimeError(f"the stack has no {name}")

        def cas(self, old, new):
            self._touch()
            if self.now != old:
                return False
            self.__dict__["now"] = new
            return True

    class Node:
        next = None

        def __init__(self, name):
            self.name = name

        def __repr__(self):
            return self.name

    steps = 0

    def tracer(frame, event, arg):
        nonlocal steps
        if frame.f_code.co_filename != "your code":
            return None
        steps += 1
        if steps > 300_000:
            raise RuntimeError("stopped: endless loop?")
        return tracer

    def replay(order):
        stack, nodes = Shared(), {n: Node(n) for n in "AB"}
        running = {n: scope["push"](stack, nodes[n]) for n in "AB"}
        if not hasattr(running["A"], "send"):
            raise RuntimeError("push needs a `yield` before each access to the stack")
        alive = {}
        for n in "AB":
            alive[n] = next(running[n], "end") != "end"
            if stack.touched:
                raise RuntimeError("put a `yield` before the first access, too")
        for n in order:
            stack.__dict__["touched"] = 0
            alive[n] = next(running[n], "end") != "end"
        found, node = [], stack.now
        while isinstance(node, Node) and len(found) < 4:
            found.append(node.name)
            node = node.next
        return [n for n in "AB" if alive[n]], (sorted(found), node)

    scope, previous = {}, sys.gettrace()
    sys.settrace(tracer)
    try:
        exec(compile(source, "your code", "exec"), scope)  # noqa: S102
        if "push" not in scope:
            return False, "Please define a function called `push`."
        runs = explore(replay, limit=24)
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        return False, f"`{type(error).__name__}`: {error}"
    finally:
        sys.settrace(previous)
    stuck = [order for order, result in runs if result is None]
    wrong = [order for order, result in runs if result not in (None, (["A", "B"], "1"))]
    if wrong:
        return False, f"**{len(wrong)} of {len(runs)} orders lose a node**, for example `{wrong[0]}`: {' then '.join(wrong[0])}."
    if stuck:
        return False, "After a failed swap it never succeeds. **Read `stack.top` again** before the next try."
    return True, f"**All {len(runs)} orders are right.** You have written a lock-free push."


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Lock-free data structures

    Many threads change one stack, and no thread can ever block the others. One short loop makes that possible. Here you break a shared stack, write the loop that saves it, try to fool it, and find out when a plain lock is the better choice.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Steps of two<br/>threads mix"] -->|"repair it<br/>without waiting"| B["2. Compare,<br/>swap, retry"]
        B -->|"what can still<br/>fool it?"| C["3. Used-again nodes,<br/>late values"]
        C -->|"remove one<br/>and see"| D["4. Every part<br/>matters"]
        D -->|"correct, but<br/>is it faster?"| E["5. Lock or<br/>lock-free?"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: what is a thread?": mo.md("""
            A **thread** is one worker inside a program. Several threads run at the same time on different **cores** of the processor, and they share the same memory. Nobody promises how fast each one runs: the system may stop a thread between any two steps and let it continue later.
            """),
            "Optional refresher: a stack made of linked nodes": mo.vstack(
                [
                    mo.md("""
                    A stack gives back the newest item first. Each item sits in a **node** that points to the `next` one, and `top` points to the newest node. **Push** puts a node in front. **Pop** moves `top` to the second node.
                    """),
                    mo.mermaid("graph LR\n    top([top]) --> A[newest] --> B[older] --> C[oldest]"),
                ]
            ),
            "Optional refresher: what is a lock?": mo.md("""
            A **lock** (or *mutex*) lets one thread in at a time. A thread takes it, makes its change and gives it back. Everyone else who wants it has to wait.
            """),
            "Optional refresher: caches, and why sharing is slow": mo.md("""
            Each core keeps copies of the memory it uses in its own **cache**, which takes about a nanosecond (a billionth of a second) to read. Many cores may *read* the same spot, each from its own copy. But to *write* it, a core must first make all other copies invalid. Fetching the newest copy from another core costs tens of nanoseconds.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Steps of two threads mix

    Threads A and B each push one node. To us, a push is one action. To the computer it is three steps, and **you decide whose step comes next**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Stepper(modes=[["plain", "No protection"], ["lock", "With a lock"]], order="ABAB"))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Only 2 of the 20 orders are right: those where the threads take turns. The accident needs just one thing: `top` changes between the moment you read it and the moment you write it.

    A lock forces them to take turns. But try this: let A take the lock, then only step B. **If A is stopped while it holds the lock, everybody is stopped.**

    ## 2. Compare, swap, retry

    Can we do without waiting? Section 1 showed the danger: `top` may have changed since we read it. So look again just before writing. Try that first, then the version where looking and writing are **one single instruction**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        Stepper(modes=[["check", "Check, then write"], ["cas", "Compare-and-swap"]], mode="check", order="AAABBBAB")
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Checking is not enough, because the other thread can slip in between the check and the write. Modern processors therefore have **compare-and-swap** (CAS, or an equivalent pair of instructions), which does this with nothing in between:

    > If `top` still equals `old`, set it to `node` and say *yes*. Otherwise change nothing and say *no*.

    **This loop is the heart of lock-free code:**

    | | | |
    | :--- | :--- | :--- |
    | 1 | **Read** | remember what the shared spot holds now |
    | 2 | **Prepare** | build the change in private, where nobody can see it |
    | 3 | **Compare-and-swap** | publish it, but only if nothing has changed |
    | 4 | **Retry** | if something has, start again from the new state |

    **Why is nothing ever lost?**
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{CAS says yes} \;\Rightarrow\; \text{top} = \text{old}", "At the very instant of the write: it is one instruction."),
            (r"\text{node.next} = \text{old}", "Step 2 wrote this, and nobody else could touch the private node."),
            (r"\text{node.next} = \text{top, just before}", "Put the two lines together."),
            (r"\text{new stack} = \text{node} + \text{old stack}", "So behind our node comes everything that was there, and nothing is dropped."),
            (r"m \text{ swaps} \;\Rightarrow\; m \text{ nodes added}", "Repeat this for each push. One assumption remains: the same name means the same node (section 3)."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **And why does it never get stuck?** A try can fail, so let's count the failures of $n$ threads.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{CAS says no} \;\Rightarrow\; \text{top is not old}", "That is the only reason to fail."),
            (r"\Rightarrow\; \text{someone swapped since my read}", "Nothing else changes top. So my failure is somebody's success."),
            (r"\text{1 success spoils} \leq n - 1 \text{ tries}", "Each other thread has at most one try under way."),
            (r"\text{failures} \leq (n - 1) \cdot \text{successes}", "Add up over all successes. If threads keep running, operations keep finishing."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    That is the meaning of **lock-free**: whoever is stopped, *some* thread always gets on. It is no promise to *you*: one unlucky thread may fail again and again. If every thread is sure to finish in a limited number of steps, the code is **wait-free**, which is stronger and harder to build.

    Plain reads and writes can't do this, however clever the program: [Herlihy proved it](https://doi.org/10.1145/114005.102808) in 1991, already for a stack shared by two threads.

    **Your turn: repair this push.** `yield` marks the moments when the other thread may run, so put one before each access to `stack`. `stack.cas(old, new)` returns `True` or `False`.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def push(stack, node):
            yield
            old = stack.top
            node.next = old
            yield
            stack.top = node
        """).strip(),
        language="python",
        debounce=True,
    )
    mo.vstack([editor])
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _ok, _message = check_push(editor.value)
    mo.vstack(
        [
            mo.callout(mo.md(_message), kind="success" if _ok else "warn"),
            mo.accordion(
                {
                    "Solution": mo.md("""
    ```python
    def push(stack, node):
        while True:
            yield
            old = stack.top
            node.next = old
            yield
            if stack.cas(old, node):
                return
    ```
    The read belongs *inside* the loop. With an outdated `old`, the swap would fail forever.
    """)
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. What can still fool the loop?

    The proof assumed that the same name means the same node. But programs use memory again. Thread A starts to pop X and is stopped. Meanwhile B pops X and Y, then **pushes X again**. Now let A continue.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        Stepper(modes=[["aba", "Compare the node"], ["tag", "Compare node and version"]], mode="aba", order="AABBBA")
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    `top` went from X to Y to Z and back to X. CAS sees X and is satisfied, although everything behind X has changed. This is the **ABA problem**. Three cures:

    | Cure | Idea | Found in |
    | :--- | :--- | :--- |
    | **Version tag** | count every change, and compare node and count together | the code below |
    | **[Hazard pointers](https://doi.org/10.1109/TPDS.2004.8)** | announce "I am looking at X", so that nobody frees or reuses it | C++ libraries |
    | **Garbage collection** | memory is not used again while anyone still holds its address | Java, C#, Go |

    The last two also prevent a second accident: reading a node that was already given back to the system. (The code below never gives nodes back.) Garbage collection helps only if you push a *new* node each time.

    **The second trap is time.** Compilers and processors reorder memory accesses to save time. Within one thread you never notice, but another thread can see your writes in a different order. A fills in a node, then publishes it. Let the writes arrive:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Publish())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Release** on the swap means "all I wrote before must be visible first". **Acquire** on the read means "what I read after this is at least as new". They only work as a pair.

    This is no theory. I let one thread publish 100 million nodes on a laptop (Apple M2 Max) while another kept reading, three times:

    | | stale values seen | looks |
    | :--- | :--- | :--- |
    | no order (`relaxed`) | **936, 1,155 and 1,734** | 19 to 33 million |
    | `release` and `acquire` | **0, 0 and 0** | 62 to 68 million |

    Intel and AMD processors keep writes in order by themselves, so there the bug may hide until the compiler reorders something, or until the program moves to an ARM chip.

    ## 4. Every part matters

    Section 3 added two parts to the loop. **Take parts away** and see what breaks. A pops once. B pops twice, then pushes its first node again with the value `new`. The computer tried every order.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Parts())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Without the tag, only 1 order in 219 goes wrong. That is the real difficulty of lock-free code: **it can pass every test and still be broken**. So check all orders with a tool, as here, or use a library that experts have checked.

    **In real C++**, with all four parts:
    """)
    return


@app.cell(hide_code=True)
def _():
    _code = lambda text: mo.md(f"```cpp\n{text}\n```")
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Push and pop": _code(part("    void link(", "public:\n    LockFreeStack")),
                    "The whole stack": _code(part("// A lock-free stack", "// A queue for")),
                    "The loop for any small value": _code(part("// The loop itself", None)),
                    "A queue without CAS": _code(part("// A queue for", "// The loop itself")),
                }
            ),
            mo.download(HPP.encode(), filename="lockfree.hpp", label="Download lockfree.hpp"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Here `link` is the push and `unlink` is the pop, and two threads can run them at any time.

    | In the code | Part | Without it |
    | :--- | :--- | :--- |
    | `compare_exchange_weak` | one instruction | another thread slips in between |
    | `do … while`, `while` | retry | work is dropped. A failed swap also loads the newest value into `old` |
    | `old.tag + 1` | version tag | a node used again fools the swap |
    | `release`, `acquire` | order | others read a node before it is filled |

    It was tested with 8 threads and with a tool that looks for races (ThreadSanitizer). The same loop carries other structures:

    | Structure | What is swapped |
    | :--- | :--- |
    | Counter, maximum, settings | the value itself, or a pointer to a fresh copy |
    | [Queue](https://doi.org/10.1145/248052.248106) | first the last node's `next`, then `tail`. If a thread stops in between, the others finish its job |
    | [Sorted list](https://doi.org/10.1007/3-540-45414-4_21), set | first mark a node as deleted, then unlink it |
    | One pusher, one popper | nothing: each side writes only its own position, so release and acquire are enough |

    ## 5. Lock or lock-free?

    Both are correct, so which is faster? In this toy clock, both make the same kind of change to the same stack. **Change the sliders, then let a thread fall asleep.**
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Race())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Lock-free does *not* mean that changes happen side by side. Look at the green pieces: they never overlap, with or without a lock. That can be proved:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{window} = [\,\text{read},\ \text{swap}\,], \quad \text{length} \geq s", "One successful try. Preparing the change takes the time s."),
            (r"\text{yes} \;\Rightarrow\; \text{no other swap inside}", "Otherwise top, or its version, would be different."),
            (r"\Rightarrow\; \text{successful windows don't overlap}", "If two did, the one that swaps first would do so inside the other's window."),
            (r"m \cdot s \leq T", "So m successes, one after another, must fit into the time T."),
            (r"\text{speed} = \frac{m}{T} \leq \frac{1}{s}", "The same limit as with a lock, for any number of threads."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    So lock-free code wins only where a lock adds something *else*: waiting for a sleeper, waking threads up, or writing where it only needs to read. Here are five real measurements, lock against lock-free. **Bet before you look.**
    """)
    return


@app.cell(hide_code=True)
def _():
    _shared = f"(A lock that lets many readers in at once is no better: {SPEED['read shared lock'][3]:.0f}.)"
    mo.ui.anywidget(
        Bets(
            rounds=[
                {
                    "name": "Hammering",
                    "ask": "All threads push and pop on one stack, <b>without any other work</b>.",
                    "lock": SPEED["hammer lock"],
                    "free": SPEED["hammer lockfree"],
                    "winner": "lock",
                    "why": "Every CAS pulls the memory to another core, and most are for nothing. This lock most likely wins because its losers go to sleep, so a few threads get a lot done undisturbed. More threads made <i>both</i> slower than one.",
                },
                {
                    "name": "Some other work",
                    "ask": "The same stack, but after each push and each pop a thread spends <b>about 2 microseconds on its own work</b>.",
                    "lock": SPEED["busy lock"],
                    "free": SPEED["busy lockfree"],
                    "winner": "free",
                    "why": "Up to 4 threads there is no difference. Then threads start to queue for the lock, and putting them to sleep and waking them costs more than the push itself.",
                },
                {
                    "name": "Only reading",
                    "ask": "All threads <b>read one shared value</b>, and nobody changes it.",
                    "lock": SPEED["read lock"],
                    "free": SPEED["read lockfree"],
                    "winner": "free",
                    "why": "Taking a lock is a <i>write</i>, even if you only want to read. Without it, every core reads its own copy. " + _shared,
                },
                {
                    "name": "Slow changes",
                    "ask": "Each change of the shared value <b>takes about 2 microseconds</b>, and then a thread does as much other work.",
                    "lock": SPEED["slow lock"],
                    "free": SPEED["slow lockfree"],
                    "winner": "free",
                    "why": "The proof allows at most 1/s ≈ 0.53 million, and lock-free comes close. But with 8 threads, about 6 of 7 tries were for nothing. The lock loses time at each handover.",
                },
                {
                    "name": "A sleeper",
                    "ask": "Changes are very short, but <b>thread 1 falls asleep for a millisecond</b> in the middle of each of its own.",
                    "lock": [None, *SPEED["stall lock"][1:]],
                    "free": [None, *SPEED["stall lockfree"][1:]],
                    "winner": "free",
                    "why": "The sleeper takes the lock with it. This is what lock-free code was made for: an operating system may stop any thread, at any time.",
                },
            ]
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "How was this measured?": mo.vstack(
                [
                    mo.md("""
                    On one laptop (Apple M2 Max, 8 fast and 4 slow cores, macOS, Clang 23, `std::mutex`). Each point is the mean of two runs, each the median of 5 times 0.3 s. Other locks, processors and systems give other numbers, and may give other winners, so **measure your own case**: put both files in one folder.

                    In *Hammering*, each push and each pop of the lock-free stack swaps twice: once for the stack and once for its list of unused nodes. The slow cores take part from 9 threads on.
                    """),
                    mo.download(BENCH.encode(), filename="benchmark.cpp", label="Download benchmark.cpp"),
                ]
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### So which one?

    | Take a **lock** if… | Go **lock-free** if… |
    | :--- | :--- |
    | you have no measurement that says otherwise | a stopped thread must never stop the others (audio, signal handlers, real-time work) |
    | one change touches several things at once | the change fits into one small spot |
    | many threads change the same spot without a break | there are many reads and few changes |
    | threads should sleep while there is nothing to do | one thread hands data to one other (the queue without CAS) |
    | you must be able to explain why it is correct | you can use a well-tested library |

    **Better than both: share less.** Give each thread its own counter or its own stack, and combine them now and then. Then no core has to wait for another core's memory.

    ### Check yourself

    Drag each cure to its problem.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What helps?",
            left=[
                "Another thread writes between my check and my write",
                "My compare-and-swap says no",
                "A node was popped and pushed again, and the swap didn't notice",
                "Another core sees my node before its value",
                "One change must update three things together",
                "Forty threads hammer one counter",
            ],
            right=[
                "Release and acquire",
                "A counter for each thread",
                "Read again and retry",
                "A lock",
                "Compare-and-swap",
                "A version tag",
            ],
            correct_matches={0: 4, 1: 2, 2: 5, 3: 0, 4: 3, 5: 1},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Next:** [Lock-free queues, lists and maps](lock_free_queues_lists_maps.html) builds complete ones, adds a stack without a size limit, and shows how hazard pointers work inside. In practice, retries are rarely as unfair as the worst case: [Alistarh, Censor-Hillel and Shavit](https://arxiv.org/abs/1311.3200) show why. The stack in this lesson is known as the **Treiber stack**, after R. Kent Treiber (IBM, 1986).
    """)
    return


if __name__ == "__main__":
    app.run()
