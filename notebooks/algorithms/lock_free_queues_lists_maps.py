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
# title = "Lock-free queues, lists and maps"
# summary = "Stop a thread halfway and watch another finish its job, save an insert from a delete, grow a hash map without moving a key, learn when a removed node is safe to delete, and take home tested C++."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Lock-free queues, lists and maps")

with app.setup:
    import functools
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

    NAMES = {"0": "empty", "A": "A", "B": "B"}
    _start = ["last = tail", "next = last.next"]
    _end = ["CAS(last.next, nothing, node)", "CAS(tail, last, node)"]
    _fill = ["t = tail", "c = place[t]", "if filled: CAS(tail, t, t+1), start again", "CAS(place[t], free, value)", "CAS(tail, t, t + 1)"]
    _claim = ["t = tail", "CAS(tail, t, t + 1)", "place[t] = value, ready"]
    LINES = {
        "claim": [_claim, [*_claim, "pop: if place[head] isn't ready: try again", "take it, head = head + 1"]],
        "fill": [_fill, [*_fill, "pop: CAS(place[head], filled, free)", "CAS(head, h, h + 1)"]],
        "wait": [[*_start, "if next: start again", *_end]] * 2,
        "help": [[*_start, "if next: CAS(tail, last, next), start again", *_end]] * 2,
        "unlink": [
            ["next = 20.next", "CAS(10.next, 20, next)"],
            ["before = find(25)", "node.next = before.next", "CAS(before.next, 30, node)"],
        ],
        "mark": [
            ["next = 20.next", "CAS(20.next, next, next + mark)", "CAS(10.next, 20, next)"],
            ["before = find(25)   # unlinks marked nodes", "node.next = before.next", "CAS(before.next, 30, node)"],
        ],
        "free": [["p = head", "read p.value"], ["CAS(head, X, Y)", "give back X"]],
        "announce": [
            ["p = head", "announce(p)", "read p.value", "announce(nothing)"],
            ["CAS(head, X, Y)", "if X isn't announced: give it back"],
        ],
        "check": [
            ["p = head", "announce(p)", "if head != p: start again", "read p.value", "announce(nothing)"],
            ["CAS(head, X, Y)", "if X isn't announced: give it back"],
        ],
    }

    USE = dedent("""
    #include "lockfree_containers.hpp"
    #include <iostream>
    #include <string>
    #include <thread>

    int main() {
        LockFreeQueue<std::string> orders;
        LockFreeMap<std::string, int> sold;  // values must be small: a number or a pointer

        std::thread shop([&] {
            for (int i = 0; i < 1000; ++i) orders.push(i % 3 ? "tea" : "coffee");
            orders.push("close");
        });
        std::thread kitchen([&] {
            while (true) {
                auto order = orders.pop();  // empty if there is nothing to do
                if (!order) { std::this_thread::yield(); continue; }
                if (*order == "close") break;
                sold.set(*order, sold.get(*order).value_or(0) + 1);  // fine: only this thread writes
            }
        });
        shop.join();
        kitchen.join();
        std::cout << *sold.get("tea") << " teas, " << *sold.get("coffee") << " coffees\\n";

        LockFreeList<int, double> prices;  // always sorted by key
        prices.insert(20, 2.5);
        prices.erase(20);

        FixedQueue<int, 64> bells;  // room for 64
        if (!bells.push(7)) std::cout << "full: try again later\\n";
        bells.pop();  // 7

        GrowingStack<std::string> plates;
        plates.push("blue");
        plates.push("white");
        std::cout << *plates.pop() << " is on top\\n";  // white
    }
    """).strip()

    THREADS = [1, 2, 4, 8, 12, 24]
    SPEED = {  # million operations per second, median of five runs of benchmark_containers.cpp
        "queue hammer lock": [76.7, 46.9, 22.0, 30.6, 31.5, 31.7],
        "queue hammer lockfree": [35.5, 13.9, 9.45, 3.7, 2.88, 2.89],
        "fixed hammer lockfree": [73.3, 10.8, 7.66, 2.99, 2.34, 2.35],
        "stack hammer lock": [75.7, 47.7, 21.6, 33.8, 35.6, 35.2],
        "stack hammer lockfree": [43.1, 24.0, 10.8, 3.0, 2.03, 2.14],
        "queue busy lock": [0.28, 0.551, 1.06, 0.798, 0.707, 0.762],
        "queue busy lockfree": [0.279, 0.546, 1.06, 2.05, 2.32, 2.26],
        "fixed busy lockfree": [0.279, 0.544, 1.05, 2.01, 2.29, 2.3],
        "stack busy lock": [0.279, 0.553, 1.05, 0.968, 0.803, 0.878],
        "stack busy lockfree": [0.279, 0.547, 1.07, 2.09, 2.32, 2.26],
        "list lock": [3.87, 2.27, 1.15, 2.03, 2.05, 2.0],
        "list lockfree": [2.11, 4.11, 7.83, 13.2, 14.0, 14.9],
        "map read lock": [30.9, 13.7, 9.07, 14.6, 12.5, 13.4],
        "map read 64 locks": [32.0, 37.7, 47.1, 37.4, 31.5, 34.8],
        "map read lockfree": [20.8, 40.3, 64.8, 98.9, 104.0, 106.0],
        "map change lock": [20.0, 9.17, 4.99, 7.96, 6.38, 6.3],
        "map change 64 locks": [23.5, 27.1, 28.0, 19.1, 16.4, 16.7],
        "map change lockfree": [17.6, 29.4, 23.6, 24.5, 23.4, 23.3],
    }

    HPP = r'''
    #pragma once
    #include <algorithm>
    #include <atomic>
    #include <bit>
    #include <compare>
    #include <cstdint>
    #include <functional>
    #include <optional>
    #include <stdexcept>
    #include <type_traits>
    #include <utility>
    #include <vector>

    // Values must not use these containers in their own destructors.
    // All atomic operations use the default order, memory_order_seq_cst. Hazard pointers rely on it.

    // ---- Hazard pointers: "I am looking at this node, don't delete it." ----
    class Hazards {
        static constexpr int THREADS = 128, SLOTS = 3;
        struct Retired { void* node; void (*destroy)(void*); };
        struct alignas(128) Row {
            std::atomic<bool> taken;
            std::atomic<void*> slot[SLOTS];
            std::vector<Retired> retired;  // only the thread that took this row touches it
            ~Row() { for (auto& r : retired) r.destroy(r.node); }
        };
        inline static Row rows[THREADS];

        struct Claim {  // each thread takes one row, and gives it back when it ends
            Row* row = nullptr;
            Claim() {
                for (auto& r : rows)
                    if (!r.taken.load() && !r.taken.exchange(true)) { row = &r; return; }
                throw std::runtime_error("more than 128 threads use hazard pointers");
            }
            ~Claim() { if (row) { clean(*row); row->taken = false; } }
        };
        static Row& mine() { thread_local Claim claim; return *claim.row; }

        static void clean(Row& row) {
            std::vector<void*> seen;
            for (auto& r : rows)
                for (auto& s : r.slot)
                    if (void* p = s.load()) seen.push_back(p);
            std::sort(seen.begin(), seen.end());
            std::erase_if(row.retired, [&](Retired& r) {
                if (std::binary_search(seen.begin(), seen.end(), r.node)) return false;  // in use: later
                r.destroy(r.node);
                return true;
            });
        }

        Row& row = mine();

    public:
        Hazards() = default;
        Hazards(const Hazards&) = delete;
        ~Hazards() { for (auto& s : row.slot) s = nullptr; }

        void announce(int slot, void* node) { row.slot[slot] = node; }

        template <class Node>
        Node* protect(int slot, std::atomic<Node*>& source) {
            Node* node = source;
            while (true) {
                announce(slot, node);
                Node* now = source;  // still there? Then everyone who removes it later sees us
                if (now == node) return node;
                node = now;
            }
        }

        template <class Node>
        void retire(Node* node) {  // call this after unlinking, instead of delete
            row.retired.push_back({node, [](void* p) { delete static_cast<Node*>(p); }});
            if (row.retired.size() >= 2 * THREADS * SLOTS) clean(row);
        }
    };

    // ---- Queue: first in, first out (Michael and Scott, 1996) ----
    template <class T>
    class LockFreeQueue {
        struct Node {
            std::optional<T> value;
            std::atomic<Node*> next{nullptr};
        };
        alignas(128) std::atomic<Node*> head;  // an empty node; the first value is in the node behind it
        alignas(128) std::atomic<Node*> tail;  // the last node, or the one before it

    public:
        LockFreeQueue() { head = tail = new Node; }
        LockFreeQueue(const LockFreeQueue&) = delete;
        ~LockFreeQueue() {
            for (Node* n = head; n;) delete std::exchange(n, n->next.load());
        }

        void push(T value) {
            Node* node = new Node{std::move(value)};
            Hazards hazards;
            while (true) {
                Node* last = hazards.protect(0, tail);
                Node* next = last->next;
                if (next) {  // someone linked a node but hasn't moved tail yet: help
                    tail.compare_exchange_strong(last, next);
                } else if (last->next.compare_exchange_strong(next, node)) {
                    tail.compare_exchange_strong(last, node);  // failed? Then someone helped us
                    return;
                }
            }
        }

        std::optional<T> pop() {
            Hazards hazards;
            while (true) {
                Node* first = hazards.protect(0, head);
                Node* next = hazards.protect(1, first->next);
                if (!next) return std::nullopt;
                Node* last = tail;
                if (first == last) {  // tail is behind: help, so that head never overtakes it
                    tail.compare_exchange_strong(last, next);
                } else if (head.compare_exchange_strong(first, next)) {
                    // head was still `first`, so `next` wasn't retired before we announced it
                    T value = std::move(*next->value);  // `next` is the new empty node
                    hazards.retire(first);
                    return value;
                }
            }
        }
    };

    // ---- Fixed-size queue: no new nodes, any number of threads ----
    // T must fill 4 bytes: an int, a float, or the number of a bigger item that is stored elsewhere.
    template <class T, std::uint32_t N>
    class FixedQueue {
        static_assert(std::is_arithmetic_v<T> && sizeof(T) == 4);
        static_assert(N >= 2 && std::has_single_bit(N), "N must be a power of 2, so that turns can wrap around");
        struct Place { T value; std::uint32_t turn; };  // 8 bytes: one compare-and-swap changes both
        static_assert(std::atomic<Place>::is_always_lock_free);

        // Push number t uses place t % N. Its turn says what may happen there next:
        // t: free for push t.   t + 1: filled, ready for pop t.   t + N: free again, for push t + N.
        std::atomic<Place> places[N];
        alignas(128) std::atomic<std::uint32_t> head{0};  // the next pop, or one behind
        alignas(128) std::atomic<std::uint32_t> tail{0};  // the next push, or one behind

    public:
        FixedQueue() { for (std::uint32_t i = 0; i < N; ++i) places[i] = Place{T{}, i}; }

        bool push(T value) {  // false: the queue is full
            while (true) {
                std::uint32_t t = tail;
                Place seen = places[t % N];
                if (seen.turn == t) {  // free: fill it
                    if (!places[t % N].compare_exchange_strong(seen, {value, t + 1})) continue;
                    tail.compare_exchange_strong(t, t + 1);  // failed? Then someone helped us
                    return true;
                }
                if (seen.turn == t + 1) tail.compare_exchange_strong(t, t + 1);  // filled, but tail is behind: help
                else if (seen.turn == t + 1 - N) return false;  // still holds the value from one round ago
            }
        }

        std::optional<T> pop() {  // nothing: the queue is empty
            while (true) {
                std::uint32_t h = head;
                Place seen = places[h % N];
                if (seen.turn == h + 1) {  // filled: take it
                    if (!places[h % N].compare_exchange_strong(seen, {T{}, h + N})) continue;
                    head.compare_exchange_strong(h, h + 1);
                    return seen.value;
                }
                if (seen.turn == h + N) head.compare_exchange_strong(h, h + 1);  // taken, but head is behind: help
                else if (seen.turn == h) return std::nullopt;  // not filled yet
            }
        }
    };

    // ---- Growing stack: last in, first out, as long as there is memory (Treiber, 1986) ----
    template <class T>
    class GrowingStack {
        struct Node { T value; Node* next; };
        std::atomic<Node*> top{nullptr};

    public:
        GrowingStack() = default;
        GrowingStack(const GrowingStack&) = delete;
        ~GrowingStack() {
            for (Node* n = top; n;) delete std::exchange(n, n->next);
        }

        void push(T value) {
            Node* node = new Node{std::move(value), top};
            while (!top.compare_exchange_weak(node->next, node)) {
            }  // a failed swap has loaded the newest top into node->next
        }

        std::optional<T> pop() {  // nothing: the stack is empty
            Hazards hazards;
            while (true) {
                Node* first = hazards.protect(0, top);  // now nobody deletes it, or uses its address again
                if (!first) return std::nullopt;
                Node* expected = first;
                if (top.compare_exchange_strong(expected, first->next)) {
                    T value = std::move(first->value);  // others may read next, but not value
                    hazards.retire(first);
                    return value;
                }
            }
        }
    };

    // ---- Sorted list: each key once (Harris, 2001; Michael, 2002) ----
    // Value must be small: an int, a double, a pointer.
    template <class Key, class Value>
    class LockFreeList {
    public:
        struct Node;
        using Link = std::uintptr_t;  // the address of the next node; its lowest bit means "deleted"
        struct Node {
            Key key;
            std::atomic<Value> value;
            std::atomic<Link> next;
        };

    private:
        std::atomic<Link> head{0};

        static Link link(Node* node) { return reinterpret_cast<Link>(node); }
        static Node* node(Link link) { return reinterpret_cast<Node*>(link & ~Link{1}); }
        static bool deleted(Link link) { return link & 1; }

        struct Place { std::atomic<Link>* before; Node* at; bool found; };

        // The first node whose key is not smaller, and the link that leads to it. Unlinks deleted nodes.
        Place find(const Key& key, std::atomic<Link>* start, Hazards& hazards) {
        again:
            std::atomic<Link>* before = start;
            Node* at = node(*before);
            hazards.announce(1, at);
            while (true) {
                if (*before != link(at)) goto again;  // changed, or deleted, before we announced it
                if (!at) return {before, nullptr, false};
                Link next = at->next;
                hazards.announce(0, node(next));
                if (at->next != next) goto again;
                if (!deleted(next)) {
                    if (!(at->key < key)) return {before, at, at->key == key};
                    before = &at->next;
                    hazards.announce(2, at);
                } else {  // somebody deleted this node: unlink it for them
                    Link expected = link(at);
                    if (!before->compare_exchange_strong(expected, next & ~Link{1})) goto again;
                    hazards.retire(at);
                }
                at = node(next);
                hazards.announce(1, at);
            }
        }

        template <class, class, class> friend class LockFreeMap;

        // The node with this key, and whether it is new. Only a map may keep the node: its signposts stay.
        std::pair<Node*, bool> add(const Key& key, Value value, std::atomic<Link>* start) {
            Hazards hazards;
            Node* fresh = nullptr;
            while (true) {
                auto [before, at, found] = find(key, start ? start : &head, hazards);
                if (found) { delete fresh; return {at, false}; }
                if (!fresh) fresh = new Node{key, value, 0};
                fresh->next = link(at);
                Link expected = link(at);
                if (before->compare_exchange_strong(expected, link(fresh))) return {fresh, true};
            }
        }

    public:
        LockFreeList() = default;
        LockFreeList(const LockFreeList&) = delete;
        ~LockFreeList() {
            for (Node* n = node(head); n;) delete std::exchange(n, node(n->next));
        }

        // Each operation can begin at `start`, a link further on. Maps use this.
        bool insert(const Key& key, Value value, std::atomic<Link>* start = nullptr) {  // false: already there
            return add(key, value, start).second;
        }

        bool set(const Key& key, Value value, std::atomic<Link>* start = nullptr) {  // insert or overwrite
            while (true) {
                {
                    Hazards hazards;
                    auto [before, at, found] = find(key, start ? start : &head, hazards);
                    if (found) { at->value = value; return false; }
                }
                if (insert(key, value, start)) return true;
            }
        }

        std::optional<Value> get(const Key& key, std::atomic<Link>* start = nullptr) {
            Hazards hazards;
            auto [before, at, found] = find(key, start ? start : &head, hazards);
            if (!found) return std::nullopt;
            return at->value.load();
        }

        bool erase(const Key& key, std::atomic<Link>* start = nullptr) {
            Hazards hazards;
            while (true) {
                auto [before, at, found] = find(key, start ? start : &head, hazards);
                if (!found) return false;
                Link next = at->next;
                if (deleted(next)) continue;
                if (!at->next.compare_exchange_strong(next, next | 1)) continue;  // 1. mark: now it is deleted
                Link expected = link(at);
                if (before->compare_exchange_strong(expected, next)) hazards.retire(at);  // 2. unlink
                else find(key, start ? start : &head, hazards);  // or let find() do it
                return true;
            }
        }
    };

    // ---- Hash map that grows without moving anything (Shalev and Shavit, 2006) ----
    template <class Key, class Value, class Hash = std::hash<Key>>
    class LockFreeMap {
        struct Order {  // where a key stands in the one long list
            std::uint64_t bits;
            Key key;
            auto operator<=>(const Order&) const = default;
        };
        using List = LockFreeList<Order, Value>;
        using Node = typename List::Node;
        using Bucket = std::atomic<Node*>;  // a signpost: the list node where this bucket begins

        List list;
        std::atomic<Bucket*> tables[48]{};  // table t holds 2^(t-1) buckets, made when needed
        std::atomic<std::uint64_t> buckets{2};
        std::atomic<std::int64_t> count{0};

        static std::uint64_t reverse(std::uint64_t x) {
            std::uint64_t mask = ~std::uint64_t{0};
            for (int s = 32; s; s /= 2) {  // swap the halves, then the quarters, ... then single bits
                mask ^= mask << s;
                x = (x >> s & mask) | (x << s & ~mask);
            }
            return x;
        }
        static std::uint64_t hash(const Key& key) {  // std::hash may be the number itself, so mix it
            std::uint64_t x = Hash{}(key) + 0x9e3779b97f4a7c15;
            x = (x ^ x >> 30) * 0xbf58476d1ce4e5b9;
            x = (x ^ x >> 27) * 0x94d049bb133111eb;
            return x ^ x >> 31;
        }

        Node* signpost(std::uint64_t b) {
            int t = std::bit_width(b);
            std::uint64_t size = t ? std::uint64_t{1} << (t - 1) : 1;
            Bucket* table = tables[t];
            if (!table) {
                Bucket* fresh = new Bucket[size]{};
                if (tables[t].compare_exchange_strong(table, fresh)) table = fresh;
                else delete[] fresh;
            }
            Bucket& bucket = table[t ? b - size : 0];
            if (!bucket) {  // first visit: start from the bucket that this one was split from
                auto* start = b ? &signpost(b & ~std::bit_floor(b))->next : nullptr;
                bucket = list.add({reverse(b), Key{}}, Value{}, start).first;  // never deleted
            }
            return bucket;
        }

        auto* start(std::uint64_t h) { return &signpost(h & (buckets - 1))->next; }
        static Order order(std::uint64_t h, const Key& key) { return {reverse(h) | 1, key}; }

        void added() {
            std::uint64_t n = buckets;
            if (++count > std::int64_t(2 * n) && n < std::uint64_t{1} << 46) buckets.compare_exchange_strong(n, 2 * n);
        }

    public:
        LockFreeMap() = default;
        ~LockFreeMap() { for (auto& t : tables) delete[] t.load(); }

        bool insert(const Key& key, Value value) {  // false, and no change, if the key is there
            auto h = hash(key);
            bool fresh = list.insert(order(h, key), value, start(h));
            if (fresh) added();
            return fresh;
        }
        bool set(const Key& key, Value value) {  // insert or overwrite
            auto h = hash(key);
            bool fresh = list.set(order(h, key), value, start(h));
            if (fresh) added();
            return fresh;
        }
        std::optional<Value> get(const Key& key) {
            auto h = hash(key);
            return list.get(order(h, key), start(h));
        }
        bool erase(const Key& key) {
            auto h = hash(key);
            if (!list.erase(order(h, key), start(h))) return false;
            --count;
            return true;
        }
        std::int64_t size() const { return count; }  // exact only while nobody changes the map
    };
    '''
    BENCH = r'''
    // c++ -std=c++20 -O3 -pthread benchmark_containers.cpp -o benchmark && ./benchmark
    #include "lockfree_containers.hpp"

    #include <array>
    #include <chrono>
    #include <cstdio>
    #include <list>
    #include <memory>
    #include <mutex>
    #include <queue>
    #include <thread>
    #include <unordered_map>

    using Number = std::uint64_t;
    using namespace std::chrono_literals;

    Number random(Number& x) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; }

    Number work(Number x, int steps) {  // about 2 ns per step; the compiler can't skip it
        for (int i = 0; i < steps; ++i) { random(x); asm volatile("" : "+r"(x)); }
        return x;
    }

    // Runs `operation(x)` on all threads for 0.3 s, 5 times. Prints the median speed.
    template <class F>
    void measure(const char* name, int threads, F operation) {
        struct alignas(128) Count { long n = 0; };
        std::vector<double> speeds;
        for (int run = 0; run < 5; ++run) {
            std::atomic<bool> go{false}, stop{false};
            std::vector<Count> counts(threads);
            std::vector<std::thread> pool;
            for (int i = 0; i < threads; ++i)
                pool.emplace_back([&, i] {
                    Number x = i * 7919 + 1;
                    work(x, 100);
                    while (!go) std::this_thread::yield();
                    while (!stop.load(std::memory_order_relaxed)) { operation(x); ++counts[i].n; }
                });
            auto start = std::chrono::steady_clock::now();
            go = true;
            std::this_thread::sleep_for(300ms);
            stop = true;
            double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            for (auto& t : pool) t.join();
            double n = 0;
            for (auto& c : counts) n += c.n;
            speeds.push_back(n / seconds / 1e6);
        }
        std::sort(speeds.begin(), speeds.end());
        std::printf("%s,%d,%.4f\n", name, threads, speeds[2]);
        std::fflush(stdout);
    }

    struct LockedQueue {
        std::mutex mutex;
        std::queue<Number> items;
        void push(Number x) { std::lock_guard g(mutex); items.push(x); }
        std::optional<Number> pop() {
            std::lock_guard g(mutex);
            if (items.empty()) return std::nullopt;
            Number x = items.front();
            items.pop();
            return x;
        }
    };

    struct LockedStack {
        std::mutex mutex;
        std::vector<Number> items;
        void push(Number x) { std::lock_guard g(mutex); items.push_back(x); }
        std::optional<Number> pop() {
            std::lock_guard g(mutex);
            if (items.empty()) return std::nullopt;
            Number x = items.back();
            items.pop_back();
            return x;
        }
    };

    struct LockedList {
        std::mutex mutex;
        std::list<std::pair<Number, Number>> items;
        auto find(Number key) { auto i = items.begin(); while (i != items.end() && i->first < key) ++i; return i; }
        bool has(Number key, auto i) { return i != items.end() && i->first == key; }
        bool insert(Number key, Number v) { std::lock_guard g(mutex); auto i = find(key); if (has(key, i)) return false; items.insert(i, {key, v}); return true; }
        bool erase(Number key) { std::lock_guard g(mutex); auto i = find(key); if (!has(key, i)) return false; items.erase(i); return true; }
        std::optional<Number> get(Number key) { std::lock_guard g(mutex); auto i = find(key); if (!has(key, i)) return std::nullopt; return i->second; }
    };

    template <int PARTS>  // 1: one lock for the map. 64: the map is split, and each part has its own lock
    struct LockedMap {
        struct alignas(128) Part { std::mutex mutex; std::unordered_map<Number, Number> items; };
        std::array<Part, PARTS> parts;
        Part& part(Number key) { return parts[(key * 0x9e3779b97f4a7c15 >> 32) % PARTS]; }
        bool insert(Number key, Number v) { auto& p = part(key); std::lock_guard g(p.mutex); return p.items.emplace(key, v).second; }
        bool erase(Number key) { auto& p = part(key); std::lock_guard g(p.mutex); return p.items.erase(key); }
        std::optional<Number> get(Number key) {
            auto& p = part(key);
            std::lock_guard g(p.mutex);
            auto i = p.items.find(key);
            if (i == p.items.end()) return std::nullopt;
            return i->second;
        }
    };

    // Half of the keys are present. `changes` of 100 operations insert or erase, the others read.
    auto mix(auto& table, Number keys, Number changes) {
        return [&table, keys, changes](Number& x) {
            Number r = random(x), key = (r >> 20) % keys, dice = r % 200;
            if (dice < changes) table.insert(key, key);
            else if (dice < 2 * changes) table.erase(key);
            else { auto v = table.get(key); asm volatile("" : : "r"(v ? *v : 0)); }
        };
    }

    int main() {
        std::puts("case,threads,million per second");
        constexpr Number SHORT = 1000, MANY = 200'000;
        auto fill = [](auto& table, Number keys) { for (Number k = keys; k-- > 0;) if (k % 2) table.insert(k, k); };
        auto list1 = std::make_unique<LockedList>();
        auto list2 = std::make_unique<LockFreeList<Number, Number>>();
        auto map1 = std::make_unique<LockedMap<1>>();
        auto map64 = std::make_unique<LockedMap<64>>();
        auto map0 = std::make_unique<LockFreeMap<Number, Number>>();
        fill(*list1, SHORT); fill(*list2, SHORT); fill(*map1, MANY); fill(*map64, MANY); fill(*map0, MANY);

        for (int threads : {1, 2, 4, 8, 12, 24}) {
            for (int rest : {0, 1000}) {  // other work after each push and each pop
                static LockedQueue locked;
                static LockFreeQueue<Number> lockfree;
                auto use = [rest](auto& q) { return [&q, rest](Number& x) { q.push(x); x = work(x, rest); q.pop(); x = work(x, rest); }; };
                measure(rest ? "queue busy lock" : "queue hammer lock", threads, use(locked));
                measure(rest ? "queue busy lockfree" : "queue hammer lockfree", threads, use(lockfree));
                static FixedQueue<std::uint32_t, 1024> fixed;
                static LockedStack locked_stack;
                static GrowingStack<Number> stack;
                measure(rest ? "fixed busy lockfree" : "fixed hammer lockfree", threads, use(fixed));
                measure(rest ? "stack busy lock" : "stack hammer lock", threads, use(locked_stack));
                measure(rest ? "stack busy lockfree" : "stack hammer lockfree", threads, use(stack));
            }
            measure("list lock", threads, mix(*list1, SHORT, 10));
            measure("list lockfree", threads, mix(*list2, SHORT, 10));
            for (Number changes : {10, 100}) {
                const char* names[2][3] = {{"map read lock", "map read 64 locks", "map read lockfree"}, {"map change lock", "map change 64 locks", "map change lockfree"}};
                auto& name = names[changes == 100];
                measure(name[0], threads, mix(*map1, MANY, changes));
                measure(name[1], threads, mix(*map64, MANY, changes));
                measure(name[2], threads, mix(*map0, MANY, changes));
            }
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
    """The lines of lockfree_containers.hpp from one text to another."""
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
def queue_threads(mode, w):
    """Both threads push one node. `next` maps each node to the one behind it."""

    def push(me, v):
        while True:
            yield 0
            last = v["last"] = w["tail"]
            v.pop("next", None)
            w["say"] = f"{me} notes that tail points to {NAMES[last]}."
            yield 1
            after = v["next"] = w["next"][last]
            if after:
                w["say"] = f"{me} sees a node behind {NAMES[last]}: tail is out of date. " + (
                    f"{me} can only wait until {after} moves it." if mode == "wait" else "Somebody is not finished."
                )
                if mode == "wait":
                    continue
                yield 2
                moved = w["tail"] == last
                if moved:
                    w["tail"] = after
                w["say"] = f"{me} helps: it moves tail for {after}." if moved else "Tail has already moved. Good."
                continue
            w["say"] = f"Nothing is behind {NAMES[last]}, so it is the last node."
            yield 3
            if w["next"][last]:
                w["say"] = f"{me}'s swap fails: {w['next'][last]} was faster. It starts again."
                continue
            w["next"][last] = me
            w["say"] = f"{me}'s node is linked, so it is in the queue. But tail is now one behind."
            yield 4
            moved = w["tail"] == last
            if moved:
                w["tail"] = me
            w["say"] = f"{me} moves tail to its node." if moved else f"{me}'s swap fails, because somebody moved tail for it. Fine!"
            return

    w.update(next={"0": None, "A": None, "B": None}, tail="0")
    return push, push


@app.function(hide_code=True)
def ring_threads(mode, w):
    """Both push one value into a ring of 4 places, then B pops one. A place is [value, state or turn]."""
    fill = mode == "fill"
    places = w["places"] = [["", n if fill else "free"] for n in range(4)]
    w.update(head=0, tail=0)

    def push(me, v):
        while True:
            yield 0
            t = v["t"] = w["tail"]
            w["say"] = f"{me} notes that the next push goes to place {t}."
            yield 1
            if not fill:
                if w["tail"] != t:
                    w["say"] = f"{me}'s swap fails: place {t} was claimed. It starts again."
                    continue
                w["tail"], places[t][1] = t + 1, "claimed"
                w["say"] = f"{me} has claimed place {t}, but there is nothing in it yet."
                yield 2
                places[t][:] = [me, "ready"]
                w["say"] = f"{me} fills place {t} and says that it is ready."
                return
            turn = places[t][1]
            v["turn"] = turn
            if turn != t:
                w["say"] = f"Place {t} has turn {turn}, so it was used already, but {me} read tail = {t}. Is tail behind?"
                yield 2
                moved = w["tail"] == t
                w["tail"] += moved
                w["say"] = f"{me} helps: it moves tail on." if moved else "Tail has already moved. Good."
                continue
            w["say"] = f"Place {t} has turn {t}: it is free for push {t}."
            yield 3
            if places[t][1] != t:
                w["say"] = f"{me}'s swap fails: somebody was faster. It starts again."
                continue
            places[t][:] = [me, t + 1]
            w["say"] = f"One swap filled place {t} and changed its turn to {t + 1}: ready. But tail is now one behind."
            yield 4
            moved = w["tail"] == t
            w["tail"] += moved
            w["say"] = f"{me} moves tail on." if moved else f"{me}'s swap fails, because somebody moved tail for it. Fine!"
            return

    def push_and_pop(me, v):
        yield from push(me, v)
        h = w["head"]
        if fill:
            yield 5
            v["h"], v["got"] = h, places[h][0]
            places[h][:] = ["", h + 4]
            w["say"] = f"B takes {v['got']}'s value. Turn {h + 4}: place {h} is free for push {h + 4}, one round later."
            yield 6
            w["head"] += 1
            w["say"] = "B moves head on."
            return
        yield 3
        while places[h][1] != "ready":
            w["say"] = f"Place {h} isn't ready, and values must leave in order. B's own value is ready, but B can't reach it."
            yield 3
        w["say"] = f"Place {h} is ready."
        yield 4
        v["got"] = places[h][0]
        places[h][:] = ["", "free"]
        w["head"] += 1
        w["say"] = f"B takes {v['got']}'s value and moves head on."

    return push, push_and_pop


@app.function(hide_code=True)
def list_threads(mode, w):
    """A deletes 20 while B inserts 25. A link is (node, is the owner deleted?)."""
    links = w["next"] = {10: (20, False), 20: (30, False), 30: (None, False), 25: (None, False)}

    def delete(me, v):
        if mode == "unlink":
            yield 0
            v["next"] = links[20][0]
            w["say"] = f"A notes that {v['next']} comes after 20."
            yield 1
            links[10] = (v["next"], False)
            w["say"] = f"A lets 10 point to {v['next']}. That skips 20" + (", and 25 with it!" if links[20][0] == 25 else ".")
            return
        while True:
            yield 0
            v["next"] = links[20][0]
            w["say"] = f"A notes that {v['next']} comes after 20."
            yield 1
            if links[20] == (v["next"], False):
                break
            w["say"] = f"A's swap fails: 20 now points to {links[20][0]}. It starts again."
        links[20] = (v["next"], True)
        w["say"] = "A marks 20 as deleted. From now on, nobody can change its link."
        yield 2
        done = links[10] == (20, False)
        if done:
            links[10] = (v["next"], False)
        w["say"] = "A unlinks 20." if done else "Somebody has unlinked 20 already. Fine!"

    def insert(me, v):
        while True:
            yield 0
            before, helped = 10, False
            while links[before][0] and links[before][0] < 25:
                at = links[before][0]
                if links[at][1]:
                    links[before] = (links[at][0], False)
                    helped = True
                else:
                    before = at
            v["before"] = before
            v.pop("next", None)
            w["say"] = f"B finds its place: behind {before}." + (" On the way it unlinks 20, which is marked." if helped else "")
            yield 1
            v["next"] = links[before][0]
            marked = links[before][1]
            links[25] = (v["next"], False)
            w["say"] = f"{before} is marked as deleted, so B starts again." if marked else f"B's node points to {v['next']}."
            if marked:
                continue
            yield 2
            if links[before] != (v["next"], False):
                w["say"] = f"B's swap fails: the link of {before} has changed" + (" (it is marked)." if links[before][1] else ".") + " B starts again."
                continue
            links[before] = (25, False)
            gone = before not in chain_of(w)
            w["say"] = f"B lets {before} point to 25." + (" But 20 is no longer in the list!" if gone else "")
            return

    return delete, insert


@app.function(hide_code=True)
def hazard_threads(mode, w):
    """A wants to read the first node, X. B removes it and gives its memory back."""
    w.update(head="X", board=None, freed=False, crash=False)

    def read(me, v):
        while True:
            yield 0
            v["p"] = w["head"]
            w["say"] = f"A notes the address of {v['p']}. It hasn't read the node yet."
            if mode != "free":
                yield 1
                w["board"] = v["p"]
                w["say"] = f"A announces: “I am looking at {v['p']}.”"
            if mode == "check":
                yield 2
                if w["head"] != v["p"]:
                    w["say"] = f"{v['p']} is no longer first, so B may have missed the announcement. A starts again."
                    continue
                w["say"] = f"{v['p']} is still first. So whoever removes it will see the announcement."
            yield {"free": 1, "announce": 2, "check": 3}[mode]
            w["crash"] = v["p"] == "X" and w["freed"]
            w["say"] = "A reads memory that was given back. Anything can happen!" if w["crash"] else f"A reads {v['p']}. It is safe."
            if mode != "free":
                yield {"announce": 3, "check": 4}[mode]
                w["board"] = None
                w["say"] = "A takes its announcement back."
            return

    def remove(me, v):
        yield 0
        w["head"] = "Y"
        w["say"] = "B removes X. New readers can't find it any more."
        yield 1
        if mode != "free" and w["board"] == "X":
            w["say"] = "B sees the announcement and puts X aside. It will try again later."
            return
        w["freed"] = True
        w["say"] = "B gives the memory of X back." if mode == "free" else "Nobody has announced X, so B gives its memory back."

    return read, remove


@app.function(hide_code=True)
def chain_of(w):
    """The nodes that a walk through the list meets."""
    at, seen = 10, []
    while at:
        seen.append(at)
        at = w["next"][at][0]
    return seen


@app.function(hide_code=True)
def replay_steps(mode, order):
    """Run one order from the start. Returns the world, the next lines and the local variables."""
    w, local = {"say": ""}, {"A": {}, "B": {}}
    makers = {"wait": queue_threads, "help": queue_threads, "claim": ring_threads, "fill": ring_threads}
    make = makers.get(mode) or (list_threads if mode in ("unlink", "mark") else hazard_threads)
    threads = {n: f(n, local[n]) for n, f in zip("AB", make(mode, w))}
    line = {n: next(t) for n, t in threads.items()}
    for name in order:
        if line[name] is not None:
            line[name] = next(threads[name], None)
    return w, line, local


@app.function(hide_code=True)
def judge(mode, order):
    """(threads that can move, is the result right?)"""
    w, line, _ = replay_steps(mode, order)
    ready = [n for n in "AB" if line[n] is not None]
    if mode in ("wait", "help"):
        at, seen = "0", []
        while at:
            seen.append(at)
            at = w["next"][at]
        return ready, sorted(seen) == ["0", "A", "B"] and w["tail"] == seen[-1]
    if mode in ("claim", "fill"):
        return ready, [p[0] for p in w["places"]] in (["", "A", "", ""], ["", "B", "", ""]) and (w["head"], w["tail"]) == (1, 2)
    if mode in ("unlink", "mark"):
        return ready, [k for k in chain_of(w) if not w["next"][k][1]] == [10, 25, 30]
    return ready, not w["crash"]


@app.function(hide_code=True)
@functools.cache
def squares(mode):
    """For a queue: can B finish if A stops after k steps? Otherwise: every order, right or wrong."""
    if mode not in ("wait", "help", "claim", "fill"):
        return explore(lambda order: judge(mode, order))
    found = []
    for k in range(8):
        order = "A" * k
        if k and replay_steps(mode, order[:-1])[1]["A"] is None:
            break
        while len(order) < k + 16 and replay_steps(mode, order)[1]["B"] is not None:
            order += "B"
        found.append((order, replay_steps(mode, order)[1]["B"] is None))
    return found


@app.function(hide_code=True)
def picture(mode, w, line):
    """Boxes [x, y, text, colour, dashed, bad, note] and arrows [x1, y1, x2, y2, colour, arc?]."""
    over = line["A"] is None and line["B"] is None
    boxes, arrows = [], []

    def arrow(a, b, colour="grey", arc=False):
        (x1, y1), (x2, y2) = a, b
        if abs(x2 - x1) < 20:  # one above the other
            arrows.append([x1, y1 + (20 if y2 > y1 else -20), x2, y2 + (-22 if y2 > y1 else 22), colour, False])
        else:
            way = 1 if x2 > x1 else -1
            arrows.append([x1 + 36 * way, y1, x2 - 38 * way, y2, colour, arc])

    if mode in ("wait", "help"):
        at = {"0": (180, 80), "A": (350, 32), "B": (350, 128), "head": (50, 80), "tail": (530, 80)}
        inside, node = [], "0"
        while node:
            inside.append(node)
            node = w["next"][node]
        for n in ("0", "A", "B"):
            lost = over and n not in inside
            boxes.append([*at[n], NAMES[n], n if n != "0" else "grey", n not in inside, lost, "✗ lost" if lost else ""])
            if w["next"][n]:
                arrow(at[n], at[w["next"][n]], w["next"][n])
        boxes += [[*at["head"], "head", "tag", False, False, ""], [*at["tail"], "tail", "tag", False, False, ""]]
        arrow(at["head"], at["0"])
        arrow(at["tail"], at[w["tail"]])
    elif mode in ("claim", "fill"):
        for n, (text, state) in enumerate(w["places"]):
            x = 90 + 140 * n
            note = f"place {n}: " + (f"turn {state}" if mode == "fill" else state)
            boxes.append([x, 62, text, text or "grey", not text, False, note])
        for name, side in (("head", -1), ("tail", 1)):
            x = 90 + 140 * w[name]
            boxes.append([x + 37 * side, 138, name, "tag", False, False, ""])
            arrows.append([x + 37 * side, 118, x + 16 * side, 84, "grey", False])
    elif mode in ("unlink", "mark"):
        at = {10: (70, 66), 20: (230, 66), 30: (530, 66), 25: (380, 130)}
        inside = chain_of(w)
        for n, (x, y) in at.items():
            marked = w["next"][n][1]
            lost = n == 25 and over and n not in inside
            note = "✗ lost" if lost else "marked: deleted" if marked else ""
            boxes.append([x, y, str(n), "B" if n == 25 else "A" if marked else "grey", n not in inside, lost, note])
            to = w["next"][n][0]
            if to:
                arrow((x, y), at[to], "B" if 25 in (n, to) else "grey", n == 10 and to == 30)
    else:
        boxes += [[50, 66, "head", "tag", False, False, ""]]
        gone = w["head"] == "Y"
        note = "✗ A reads it anyway" if w["crash"] else "memory given back" if w["freed"] else "removed" if gone else ""
        boxes += [[220, 66, "X", "B" if gone else "grey", gone, w["crash"], note], [390, 66, "Y", "grey", False, False, ""]]
        arrow((50, 66), (390, 66) if gone else (220, 66), "grey", gone)
        if not w["freed"]:
            arrow((220, 66), (390, 66))
        if mode != "free":
            boxes.append([300, 142, f"A is looking at: {w['board'] or '–'}", "wide", False, False, ""])
    return {"boxes": boxes, "arrows": arrows}


@app.function(hide_code=True)
def check_push(source):
    """Test the reader's queue push(): in every order, and with A stopped at every place."""
    touched = 0

    def touch():
        nonlocal touched
        touched += 1
        if touched > 1:
            raise RuntimeError("one step touches shared memory twice: put a `yield` before each access")

    class Node:
        def __init__(self, name):
            self.__dict__.update(name=name, behind=None)

        @property
        def next(self):
            touch()
            return self.behind

        def __setattr__(self, name, value):
            raise RuntimeError("change shared pointers only with `cas_next` and `cas_tail`")

        def cas_next(self, old, new):
            touch()
            if self.behind is not old:
                return False
            self.__dict__["behind"] = new
            return True

    class Queue:
        def __init__(self):
            self.__dict__.update(first=Node("empty"))
            self.__dict__.update(last=self.first)

        @property
        def tail(self):
            touch()
            return self.last

        def __setattr__(self, name, value):
            raise RuntimeError("change shared pointers only with `cas_next` and `cas_tail`")

        def cas_tail(self, old, new):
            touch()
            if self.last is not old:
                return False
            self.__dict__["last"] = new
            return True

    steps = 0

    def tracer(frame, event, arg):
        nonlocal steps
        if frame.f_code.co_filename != "your code":
            return None
        steps += 1
        if steps > 400_000:
            raise RuntimeError("stopped: endless loop?")
        return tracer

    def replay(order):
        nonlocal touched
        touched = 0
        queue = Queue()
        running = {n: scope["push"](queue, Node(n)) for n in "AB"}
        if not hasattr(running["A"], "send"):
            raise RuntimeError("push needs a `yield` before each access to shared memory")
        alive = {n: next(running[n], "end") != "end" for n in "AB"}
        if touched:
            raise RuntimeError("put a `yield` before the first access, too")
        for n in order:
            touched = 0
            alive[n] = next(running[n], "end") != "end"
        found, node = [], queue.first
        while node and len(found) < 5:
            found.append(node.name)
            node = node.behind
        return [n for n in "AB" if alive[n]], sorted(found) == ["A", "B", "empty"] and queue.last.behind is None

    scope, previous = {}, sys.gettrace()
    sys.settrace(tracer)
    try:
        exec(compile(source, "your code", "exec"), scope)  # noqa: S102
        if "push" not in scope:
            return False, "Please define a function called `push`."
        for k in range(12):
            order = "A" * k
            if k and "A" not in replay(order[:-1])[0]:
                break
            while len(order) < k + 40 and "B" in replay(order)[0]:
                order += "B"
            if "B" in replay(order)[0]:
                return False, f"**If A stops for good after {k} steps, B never finishes.** Let B help: move `tail` for A."
        runs = explore(replay, limit=36)
    except Exception as error:  # noqa: BLE001, the reader's code can fail in any way
        return False, f"`{type(error).__name__}`: {error}"
    finally:
        sys.settrace(previous)
    wrong = [order for order, ok in runs if not ok]
    if wrong:
        return False, f"**{len(wrong)} of {len(runs)} orders end wrong**, for example {' then '.join(wrong[0])}."
    return True, f"**All {len(runs)} orders are right, and B finishes wherever A stops.** This push is lock-free."


@app.function(hide_code=True)
def split_map(keys, size, want):
    """The one list of the map, in the order of reversed bits, and the walk to one key."""
    flip = lambda n: int(f"{n:05b}"[::-1], 2)
    items = [[flip(b), 0, b] for b in range(size)] + [[flip(k), 1, k] for k in keys]
    items = [[kind, n] for _, kind, n in sorted(items)]
    start = items.index([0, want % size])
    steps = []
    for i in range(start, len(items)):
        kind, n = items[i]
        if (flip(n), kind) > (flip(want), 1):
            break
        steps.append(i)
    return {
        "items": items,
        "walk": steps,
        "found": want in keys,
        "moved": sum(k % size != k % (size // 2) for k in keys) if size > 1 else 0,
    }


@app.class_definition(hide_code=True)
class Stepper(anywidget.AnyWidget):
    """The reader is the scheduler: decides which thread takes the next step."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("lf"), bar = div("bar"), pic = div(""), two = div("two"), say = div("say"), ctl = div("bar"), dots = div("dots"), count = div(""); box.append(bar, pic, say, two, ctl, count, dots); el.append(box);
      const [bs, mark] = choice(model.get("modes"), v => save(model, { mode: v, order: "" })); bar.append(...bs);
      const go = n => save(model, { order: model.get("order") + n }), panel = {};
      for (const n of ["A", "B"]) { const d = div("code"), b = button(`Thread ${n}: take a step ▶`, () => go(n)), pre = el_("pre"), vars = el_("small"); d.style.borderTopColor = C[n]; d.append(b, pre, vars); two.append(d); panel[n] = [b, pre, vars]; }
      const undo = button("↶ Undo", () => save(model, { order: model.get("order").slice(0, -1) })), zero = button("Start again", () => save(model, { order: "" })), bad = button("Show an accident", () => save(model, { order: model.get("squares").find(s => !s[1])[0] })); ctl.append(undo, zero, bad); dots.style.marginTop = "5px";
      let shown = null; const col = k => C[k] || "currentColor";
      const draw = () => { const o = model.get("out"), order = model.get("order"); if (!o.boxes) return; mark(o.mode); undo.disabled = zero.disabled = !order; const all = model.get("squares"), w = all.filter(a => !a[1]).length; bad.style.display = w ? "" : "none";
        let g = `<defs>${["A", "B", "grey"].map(k => `<marker id="lq-${k}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" fill="${C[k]}"/></marker>`).join("")}</defs>`;
        o.arrows.forEach(([a, b, c, d, k, arc]) => g += `<path d="${arc ? `M${a - 8} ${b - 20} C ${a + 40} ${b - 62} ${c - 40} ${d - 62} ${c + 12} ${d - 22}` : `M${a} ${b} L${c} ${d}`}" fill="none" stroke="${C[k]}" stroke-width="2.5" marker-end="url(#lq-${k})"/>`);
        o.boxes.forEach(([x, y, t, k, dash, wrong, note]) => { const tag = k === "tag", wide = k === "wide", W = wide ? 190 : 68, c = tag || wide ? C.free : col(k); g += `<rect x="${x - W / 2}" y="${y - 19}" width="${W}" height="38" rx="${tag ? 19 : 7}" fill="${tag || wide ? C.grey : c}" fill-opacity="${dash ? .08 : tag || wide ? .15 : .3}" stroke="${wrong ? C.bad : tag || wide ? C.grey : c}" stroke-width="${wrong ? 3.5 : 2}" ${dash ? 'stroke-dasharray="5 4"' : ""}/><text x="${x}" y="${y + 5}" text-anchor="middle" style="font-weight:700">${esc(t)}</text>`; if (note) g += `<text x="${x}" y="${/^(marked|place)/.test(note) ? y - 27 : y + 35}" text-anchor="middle" style="${wrong ? "font-weight:700" : ""}">${note}</text>`; });
        pic.innerHTML = svg(600, 174, g);
        for (const n of ["A", "B"]) { const [b, pre, vars] = panel[n]; b.disabled = o.line[n] === null; pre.innerHTML = o.code[n].map((t, i) => `<div style="${o.line[n] === i ? `background:${C[n]}44` : ""}${t.includes("CAS") ? `;color:${C.free};font-weight:700` : ""}">${esc(t)}</div>`).join(""); vars.textContent = o.line[n] === null ? "finished" : Object.entries(o.vars[n]).map(([k, v]) => `${k} = ${v ?? "nothing"}`).join(", ") || "\u00a0"; }
        const over = o.line.A === null && o.line.B === null, stuck = o.queue && /B{10}$/.test(order) && o.line.B !== null, wrong = (over && !o.right) || o.crash;
        say.innerHTML = (wrong ? `<b style="color:${C.bad}">✗ Wrong.</b> ` : stuck ? `<b style="color:${C.bad}">✗ B is stuck.</b> ` : over ? `<b style="color:${C.good}">✓ Right.</b> ` : o.queue && o.line.B === null ? `<b style="color:${C.good}">✓ B is done</b>, whatever A does. ` : "") + (esc(o.say) || "<b>You decide who takes the next step.</b>");
        if (shown !== o.mode) { shown = o.mode; dots.innerHTML = ""; all.forEach(([s, ok], i) => { const b = button("", () => save(model, { order: s })); b.title = o.queue ? `A stops after ${i} steps` : s; b.setAttribute("aria-label", `${b.title}, ${ok ? "right" : "wrong"}`); b.style.background = ok ? C.good : C.bad; b.dataset.s = s; dots.append(b); });
          count.innerHTML = o.queue ? `<b>Stop A for good after 0, 1, … ${all.length - 1} steps:</b> can B still finish? ${w ? "Not always (red)." : "Always."} Click one.` : `<b>All ${all.length} possible orders:</b> ${w ? `${w} go${w === 1 ? "es" : ""} wrong (red).` : "none goes wrong."} Click one to replay it.`; }
        dots.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b.dataset.s === order)); };
      return listen(model, ["out"], draw);
    } };
    """
    )
    _css = BASE_CSS
    modes = traitlets.List([]).tag(sync=True)
    mode = traitlets.Unicode("help").tag(sync=True)
    order = traitlets.Unicode("").tag(sync=True)
    squares = traitlets.List([]).tag(sync=True)
    out = traitlets.Dict({}).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self._run()

    @traitlets.observe("mode", "order")
    def _run(self, change=None):
        self.squares = [[order, ok] for order, ok in squares(self.mode)]
        w, line, local = replay_steps(self.mode, self.order)
        self.out = {
            **picture(self.mode, w, line),
            "mode": self.mode,
            "queue": self.mode in ("wait", "help", "claim", "fill"),
            "line": line,
            "vars": {n: {k: NAMES.get(v, v) for k, v in seen.items()} for n, seen in local.items()},
            "say": w["say"],
            "crash": w.get("crash", False),
            "right": judge(self.mode, self.order)[1],
            "code": dict(zip("AB", LINES[self.mode])),
        }


@app.class_definition(hide_code=True)
class SplitMap(anywidget.AnyWidget):
    """One list in reversed-bit order, and signposts into it."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("lf"), bar = div("bar"), pic = div(""), say = div("say"), pad = div("dots"); box.append(bar, pic, say, div("", "<b>Click a number</b> to add it and look for it. Click it again to remove it (12 at most)."), pad); el.append(box); pad.style.marginTop = "6px";
      const [bs, mark] = choice([1, 2, 4, 8].map(n => [n, `${n} bucket${n > 1 ? "s" : ""}`]), v => save(model, { size: v })); bar.append(...bs); const H = ["#2f7fe0", "#b57a00", "#1f9d6b", "#cf4fa0", "#8a5cc2", "#8a8f98", "#d64545", "#128a99"];
      const keys = Array.from({ length: 32 }, (_, n) => { const b = button(String(n), () => { const k = model.get("held"); if (k.includes(n) && model.get("want") === n) save(model, { held: k.filter(x => x !== n) }); else if (!k.includes(n) && k.length < 12) save(model, { held: [...k, n], want: n }); else save(model, { want: n }); }); b.style.cssText = "width:30px;height:26px;font-size:12px"; pad.append(b); return b; });
      const bits = n => n.toString(2).padStart(5, "0");
      const draw = () => { const o = model.get("out"), N = model.get("size"), want = model.get("want"), ks = model.get("held"); if (!o.items) return; mark(N); const sh = Math.log2(N), step = 700 / Math.max(14, o.items.length), X = i => 12 + step * (i + .5); let g = "";
        keys.forEach((b, n) => { b.setAttribute("aria-pressed", n === want); b.style.background = ks.includes(n) ? C.grey + "66" : "none"; });
        const loc = b => 360 + (b - (N - 1) / 2) * Math.min(86, 700 / N); g += `<text class="dim" x="4" y="14">the table</text>`;
        o.items.forEach(([kind, n], i) => { const b = n % N, walk = o.walk.includes(i); if (i) g += `<line x1="${X(i - 1) + (o.items[i - 1][0] ? 17 : 6)}" x2="${X(i) - (kind ? 17 : 6)}" y1="130" y2="130" stroke="${walk && o.walk.includes(i - 1) ? "currentColor" : C.grey}" stroke-width="${walk && o.walk.includes(i - 1) ? 3.5 : 1.5}"/>`;
          if (!kind) { const on = want % N === n; g += `<rect x="${loc(n) - 24}" y="22" width="48" height="26" rx="5" fill="${H[n]}" fill-opacity=".3" stroke="${on ? "currentColor" : H[n]}" stroke-width="${on ? 2.5 : 1.5}"/><text x="${loc(n)}" y="40" text-anchor="middle">${n}</text><path d="M${loc(n)} 48 C ${loc(n)} 86 ${X(i)} 82 ${X(i)} 114" fill="none" stroke="${H[n]}" stroke-width="${on ? 3.5 : 1.5}"/><path d="M${X(i)} 118 l7 12 l-7 12 l-7 -12z" fill="${H[n]}"/>`; }
          else { const t = bits(n), hit = n === want; g += `<rect x="${X(i) - 17}" y="113" width="34" height="34" rx="6" fill="${H[b]}" fill-opacity=".3" stroke="${hit ? "currentColor" : H[b]}" stroke-width="${hit ? 3.5 : 1.5}"/><text x="${X(i)}" y="135" text-anchor="middle" style="font-weight:700">${n}</text><text x="${X(i)}" y="164" text-anchor="middle" style="font:11px ui-monospace,monospace">${t.slice(0, 5 - sh)}<tspan style="font-weight:700;fill:${H[b]}">${t.slice(5 - sh)}</tspan></text>`; } });
        g += `<text class="dim" x="4" y="186">in binary; the coloured digits at the end choose the bucket</text>`; pic.innerHTML = svg(720, 192, g); const seen = o.walk.filter(i => o.items[i][0]).length;
        say.innerHTML = `<b>Looking for ${want}:</b> ${want} leaves ${want % N} when divided by ${N}, so start at signpost ${want % N}. ${o.found ? `Found after reading ${seen} key${seen > 1 ? "s" : ""}.` : `It isn't there.`}<br>` + (N > 1 ? `From ${N / 2} to ${N} buckets: <b>no key moved.</b> An ordinary hash map would have moved ${o.moved} of ${ks.length} to another bucket.` : "With one bucket, this is just a list. Double the table."); };
      return listen(model, ["out"], draw);
    } };
    """
    )
    _css = BASE_CSS
    held = traitlets.List([3, 5, 6, 8, 13, 17, 20, 22, 27, 30]).tag(sync=True)
    size = traitlets.Int(4).tag(sync=True)
    want = traitlets.Int(13).tag(sync=True)
    out = traitlets.Dict({}).tag(sync=True)

    def __init__(self, **values):
        super().__init__(**values)
        self._run()

    @traitlets.observe("held", "size", "want")
    def _run(self, change=None):
        self.out = split_map(self.held, self.size, self.want)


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
        const all = [...r.lock, ...r.free, ...(r.many || [])].filter(v => v), lo = Math.floor(Math.log10(Math.min(...all)) - .05), hi = Math.ceil(Math.log10(Math.max(...all)) + .05), X = k => 70 + k * 104, Y = v => 200 - 175 * (Math.log10(v) - lo) / (hi - lo); let g = "";
        if (bet) ticks.filter(t => Math.log10(t) >= lo - 1e-9 && Math.log10(t) <= hi + 1e-9).forEach(t => { g += `<line x1="62" x2="600" y1="${Y(t)}" y2="${Y(t)}" stroke="${C.grey}" stroke-opacity=".3"/><text class="dim" x="56" y="${Y(t) + 4}" text-anchor="end">${t.toLocaleString("en-US")}</text>`; }); T.forEach((t, k) => g += `<text x="${X(k)}" y="220" text-anchor="middle">${t}</text>`); g += `<text class="dim" x="330" y="238" text-anchor="middle">threads</text><text class="dim" x="4" y="12">million operations per second${bet ? "; each line is 10 times the one below" : ""}</text>`;
        if (bet && r.many) { g += `<polyline points="${r.many.map((v, q) => X(q) + "," + Y(v)).join(" ")}" fill="none" stroke="${C.lock}" stroke-width="2" stroke-dasharray="2 4"/>` + r.many.map((v, q) => `<g><title>64 locks: ${fmt(v)} million per second</title><circle cx="${X(q)}" cy="${Y(v)}" r="4" fill="${C.lock}"/><circle cx="${X(q)}" cy="${Y(v)}" r="14" fill="transparent"/></g>`).join("") + `<text x="602" y="${Y(r.many[5]) + 4}" style="font-weight:700;fill:${C.lock}">64 locks</text>`; }
        if (bet) { const ends = ["lock", "free"].map(k => Y(r[k][5])), close = Math.abs(ends[0] - ends[1]) < 17; ["lock", "free"].forEach((k, j) => { const pts = r[k].map((v, q) => v ? [X(q), Y(v), v] : null).filter(Boolean); g += `<polyline points="${pts.map(p => p[0] + "," + p[1]).join(" ")}" fill="none" stroke="${C[k]}" stroke-width="2.5" ${k === "lock" ? 'stroke-dasharray="7 4"' : ""}/>` + pts.map(p => `<g><title>${k === "lock" ? "lock" : "lock-free"}: ${fmt(p[2])} million per second</title><circle cx="${p[0]}" cy="${p[1]}" r="5" fill="${C[k]}"/><circle cx="${p[0]}" cy="${p[1]}" r="14" fill="transparent"/></g>`).join(""); const up = ends[j] <= ends[1 - j] && !(ends[j] === ends[1 - j] && j); g += `<text x="602" y="${ends[j] + 4 + (close ? (up ? -9 : 9) : 0)}" style="font-weight:700;fill:${C[k]}">${k === "free" ? "lock-free" : r.many ? "one lock" : "lock"}</text>`; }); }
        else g += `<text x="330" y="112" text-anchor="middle" style="font-size:16px">Place your bet to see the measurement</text>`;
        pic.innerHTML = svg(680, 244, g); const a = r.lock[3], b = r.free[3]; say.innerHTML = bet ? `<b style="color:${bet === r.winner ? C.good : C.bad}">${bet === r.winner ? "✓ Right." : "✗ Not this time."}</b> At 8 threads: ${r.many ? "one " : ""}lock <b>${fmt(a)}</b>${r.many ? `, 64 locks <b>${fmt(r.many[3])}</b>` : ""}, lock-free <b>${fmt(b)}</b> million per second. ${r.why}` : ""; };
      return listen(model, ["round", "bets"], draw);
    } };
    """
    )
    _css = BASE_CSS
    threads = traitlets.List(THREADS).tag(sync=True)
    rounds = traitlets.List([]).tag(sync=True)
    round = traitlets.Int(0).tag(sync=True)
    bets = traitlets.List([""] * 7).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Lock-free queues, lists and maps

    A stack has one busy spot, its top, so one swap is enough. Queues, lists and maps need more than one change per operation. Here are the four ideas that make them work without a lock, and complete code to take home.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Queue:<br/>help each other"] -->|"change the middle,<br/>not the end"| B["2. List: mark,<br/>then unlink"]
        B -->|"long lists are slow:<br/>add signposts"| C["3. Map: one list,<br/>many entrances"]
        C -->|"removed nodes<br/>pile up"| D["4. When is it<br/>safe to delete?"]
        D -->|"use all<br/>of it"| E["5. Two more containers<br/>6. Complete code"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: threads, and compare-and-swap (CAS)": mo.md("""
            **Threads** are workers that run at the same time and share memory. The system may stop one between any two steps.

            **`CAS(spot, old, new)`** is one single instruction: if `spot` still holds `old`, it becomes `new`, and the answer is *yes*. Otherwise nothing changes, and the answer is *no*. Lock-free code reads, prepares, swaps, and starts again after a *no*. The lesson [Lock-free data structures](lock_free_data_structures.html) builds this up step by step.
            """),
            "Optional refresher: what does lock-free mean?": mo.md("""
            With a **lock**, one thread works and the others wait. If the system stops the one with the lock, nobody gets on. Code is **lock-free** if some thread always gets on, whoever is stopped and wherever.
            """),
            "Optional refresher: queue, sorted list, hash map": mo.md("""
            - A **queue** gives back the oldest item first, like a line at a shop.
            - A **linked list** is a chain of nodes, each pointing to the `next`. Here its keys are sorted.
            - A **hash map** finds a value by its key. It turns the key into a number (the *hash*), and the remainder after dividing by the number of **buckets** says where to look.
            """),
            "Optional refresher: binary numbers": mo.md(r"""
            Binary numbers use the digits 0 and 1 (**bits**), worth 1, 2, 4, 8, 16, … from the right: $13 = 8 + 4 + 1 = 01101_2$. The last bits give the remainder: $13$ divided by $4$ leaves $01_2 = 1$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Queue: help each other

    A queue keeps two pointers: `head`, where items leave, and `tail`, where they arrive. So a push needs **two** swaps: link the new node, then move `tail`. What if a thread is stopped in between?

    Here A has linked its node, but was stopped before it could move `tail`. **Keep stepping only B.** Then choose *Help the other*, step A three times, and again only B.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        Stepper(modes=[["wait", "Wait for the other"], ["help", "Help the other"]], mode="wait", order="AAABB")
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    In the first version there is no lock, yet B has to wait for A. **Code without locks isn't always lock-free.** In the second version B finishes A's job, and A's own swap then fails harmlessly.

    This is the [queue of Michael and Scott](https://doi.org/10.1145/248052.248106) (1996). The empty node at the front lets pushing and popping work at different ends. Why is helping enough?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{link only if last.next is nothing}", "The first swap insists on that. So nodes are added only behind the very last one."),
            (r"\text{tail} = \text{last} \;\;\text{or}\;\; \text{one before it}", "Claim: this is always true. It is at the start, when both are the empty node."),
            (r"\text{tail is behind} \;\Rightarrow\; \text{nobody can link}", "The node at tail already has a next, so every push must move tail first."),
            (r"\text{so tail is never 2 behind}", "After a link it is one behind, and the next change can only move it. The claim stays true."),
            (r"\text{one helping swap repairs everything}", "Any thread can do it, because last.next says where tail must go."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Your turn: make this push lock-free.** Put a `yield` before each access to shared memory: that is where the other thread may run. You have `queue.tail`, `last.next`, `last.cas_next(old, new)` and `queue.cas_tail(old, new)`.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def push(queue, node):
            while True:
                yield
                last = queue.tail
                yield
                after = last.next
                if after is None:
                    yield
                    if last.cas_next(None, node):
                        yield
                        queue.cas_tail(last, node)
                        return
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
    Add this at the end of the loop:
    ```python
            else:
                yield
                queue.cas_tail(last, after)
    ```
    """)
                }
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. List: mark, then unlink

    A queue changes only at its ends. In a sorted list, threads change the **middle**, and neighbours get in each other's way. A deletes 20 while B inserts 25 right behind it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        Stepper(modes=[["unlink", "Just unlink"], ["mark", "Mark, then unlink"]], mode="unlink", order="ABABB")
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Both swaps say *yes*, and still 25 is gone. A changes the link of 10 while B changes the link of 20, so neither notices the other.

    [Harris's cure](https://doi.org/10.1007/3-540-45414-4_21) (2001): **first spoil the link of the node you delete.** The mark sits inside the link itself, in a bit that addresses never use. So the swaps of A and B now meet at the same spot, and one of them must fail. Anyone who walks past a marked node unlinks it: helping again.

    ## 3. Map: one list, many entrances

    A list is slow, because you walk from the front. A hash map cuts it into short pieces, its buckets. But when a map grows, keys must move to new buckets, and no single swap moves a key from one list to another.

    [Shalev and Shavit](https://doi.org/10.1145/1147954.1147958) (2006) turned it around: **keep all keys in one list, and move the buckets instead.** Double the table:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(SplitMap())
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The diamonds are **signposts**: nodes that are never deleted. Doubling only adds signposts, each with one ordinary insert, and a thread adds one when it first needs it.

    What is the trick behind the strange order? **The keys are sorted by their bits, read backwards.**
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"2^i \text{ buckets: the last } i \text{ bits choose}", "Dividing by a power of 2 leaves exactly the last bits."),
            (r"\text{backwards, the last } i \text{ bits come first}", "For example 01101 (13) becomes 10110."),
            (r"\text{same first bits} \Rightarrow \text{side by side}", "As in a dictionary, where all words with the same first letters stand together. So each bucket is one piece."),
            (r"2^{i+1} \text{ buckets: one more bit decides}", "It is the next bit in the backwards number."),
            (r"\text{piece } b \;\to\; [\,\ldots 0 \ldots\,][\,\ldots 1 \ldots\,]", "Sorted, so all keys with a 0 come first and all with a 1 after them. One cut splits the bucket."),
            (r"\text{one new signpost, no key moves}", "It stands at the cut, and is bucket b + 2^i."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. When is it safe to delete?

    All three structures unlink nodes. Their memory must be given back at some point, or the program grows forever. But another thread may **still be looking** at the node. A wants to read X, and B removes it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        Stepper(
            modes=[["free", "Delete at once"], ["announce", "Announce"], ["check", "Announce, then check"]],
            mode="announce",
            order="ABBAA",
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    These announcements are called [hazard pointers](https://doi.org/10.1109/TPDS.2004.8) (Michael, 2004). Each thread has a few, and everyone can read them. Announcing alone fails in 1 order of 15: the announcement comes too late. The **check** closes the gap:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{announce X} \;\to\; \text{check: X still there}", "A does these two in this order."),
            (r"\text{check} \;\to\; \text{B removes X}", "X was still there at the check, so the removal comes later."),
            (r"\text{B removes X} \;\to\; \text{B looks at the board}", "B looks only after removing."),
            (r"\text{announce} \to \text{check} \to \text{remove} \to \text{look}", "Put together: B looks after A has announced, so B sees it and keeps X."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    This needs all threads to agree on one order of these steps, so the code uses the strictest memory order, `seq_cst`. It also cures the **ABA problem**: a node that someone announces can't be used again. In Java, C# or Go, the garbage collector does this work.

    ## 5. Two more containers, same ideas

    **A queue of fixed size** makes no nodes, so there is nothing to delete. Its places form a ring: after the last one, pushing starts again at the first, if that is free.

    The obvious recipe: claim a place, then fill it. Here A was stopped in between, and B pushed its own value and now wants to pop one. **Keep stepping only B.** Then choose *Fill, then move on*, step A three times, and again only B.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        Stepper(modes=[["claim", "Claim, then fill"], ["fill", "Fill, then move on"]], mode="claim", order="AABBBB")
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    A claimed but empty place tells nobody what A wanted to put there, so **nobody can help**. Popular fixed-size queues [work like this](https://github.com/rigtorp/MPMCQueue): they use no lock, but they aren't lock-free.

    The cure is to put the value and a **turn number** side by side, and change both with one swap. Then only `tail` is left to move, and anyone can do that: Section 1 again. The price is that the value must be small. The turn also tells when the queue is full:
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (r"\text{push } t \text{ uses place } t \bmod N", "The ring has N places. Pushes and pops are numbered 0, 1, 2, …"),
            (r"\text{turn: } t \to t+1 \to t+N", "Free for push t, then filled for pop t, then free for push t + N, which is next to use this place."),
            (r"\text{tail} = t, \;\; \text{turn} = t+1-N", "Say a push reads these two. So the value of push t − N is still in its place."),
            (r"\text{pops } t-N, \ldots, t-1 \text{: not yet}", "Pops go in order, because head moves on only after its own pop is done."),
            (r"\text{pushes } t-N, \ldots, t-1 \text{: done}", "Tail has reached t, and it moves on only after its own push is done."),
            (r"\text{N values are inside: really full}", "At the moment we read the turn. In the same way, turn = h at the head means really empty."),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **A stack that grows without a limit** you have already seen: it is the picture in Section 4, where `head` is the top. A push makes a new node and swaps it in. A pop announces the top node, checks, swaps, and puts the node aside for deletion. Only memory limits it.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.tabs(
        {
            "Fixed-size queue": mo.md(f"```cpp\n{part('// ---- Fixed-size', '// ---- Growing')}\n```"),
            "Growing stack": mo.md(f"```cpp\n{part('// ---- Growing', '// ---- Sorted list')}\n```"),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The stack in [the first lesson](lock_free_data_structures.html) has a fixed size and needs a version tag against the ABA problem. This one needs no tag, because the address of an announced node can't be used again.

    ## 6. Complete code: is it faster?

    Everything in one C++20 file, without other libraries. The file also holds the two containers from Section 5:
    """)
    return


@app.cell(hide_code=True)
def _():
    _code = lambda text: mo.md(f"```cpp\n{text}\n```")
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Use it": _code(USE),
                    "Queue": _code(part("// ---- Queue", "// ---- Fixed-size")),
                    "List": _code(part("// ---- Sorted list", "// ---- Hash map")),
                    "Map": _code(part("// ---- Hash map", None)),
                    "Hazard pointers": _code(part("// ---- Hazard pointers", "// ---- Queue")),
                }
            ),
            mo.download(HPP.encode(), filename="lockfree_containers.hpp", label="Download lockfree_containers.hpp"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | Idea | Find it in |
    | :--- | :--- |
    | Help | `push` and `pop`: `tail.compare_exchange_strong(last, next)`. In the fixed-size queue: `(t, t + 1)` and `(h, h + 1)` |
    | Mark, then unlink | `erase`: `next` with its lowest bit set to 1. `find` unlinks marked nodes |
    | Signposts | `signpost`, and `reverse` for the backwards bits |
    | Announce, then check | `protect`, and in `find` the lines with `goto again` |

    **How was it tested?** With 120,000 short runs of 4 threads, checking each time that some order of taking turns explains every answer; with tools that find races and misused memory (ThreadSanitizer, AddressSanitizer); and with parts removed, such as the mark or the announcements, which these tests did catch. That is strong evidence, but no proof. For important programs, prefer a library with many users.

    **Now bet.** The opponents use a lock around an ordinary queue, stack, list or map.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        Bets(
            rounds=[
                {
                    "name": "Busy queue",
                    "ask": "All threads push and pop on one queue, <b>without any other work</b>.",
                    "lock": SPEED["queue hammer lock"],
                    "free": SPEED["queue hammer lockfree"],
                    "winner": "lock",
                    "why": "Everybody fights over the same two pointers, and most swaps fail. Each lock-free push also makes a new node. Nothing here can happen side by side, so a lock is best.",
                },
                {
                    "name": "Calmer queue",
                    "ask": "The same queue, but after each push and each pop a thread spends <b>about 2 microseconds on its own work</b>.",
                    "lock": SPEED["queue busy lock"],
                    "free": SPEED["queue busy lockfree"],
                    "winner": "free",
                    "why": "Up to 4 threads there is no difference. Beyond that, threads queue for the lock, and sleeping and waking cost more than the push.",
                },
                {
                    "name": "Busy fixed-size queue",
                    "ask": "Back to <b>no other work</b>, but now with the fixed-size queue, which makes no nodes.",
                    "lock": SPEED["queue hammer lock"],
                    "free": SPEED["fixed hammer lockfree"],
                    "winner": "lock",
                    "why": "Without new nodes, a single thread is about twice as fast as with the growing queue. But with more threads, all still fight over head and tail, and that costs far more than making nodes.",
                },
                {
                    "name": "Calmer stack",
                    "ask": "The growing stack, again with <b>about 2 microseconds of own work</b> after each push and each pop.",
                    "lock": SPEED["stack busy lock"],
                    "free": SPEED["stack busy lockfree"],
                    "winner": "free",
                    "why": "The same picture as for the calmer queue: no difference up to 4 threads, then the lock falls behind. What matters is how often threads meet, more than which structure they share.",
                },
                {
                    "name": "Sorted list",
                    "ask": "A list of <b>about 500 keys</b>. Of 100 operations, 90 look for a key and 10 insert or delete one.",
                    "lock": SPEED["list lock"],
                    "free": SPEED["list lockfree"],
                    "winner": "free",
                    "why": "The long walk is the work, and without a lock many threads walk <i>at the same time</i>. They meet only if they change neighbours. With a single thread, the announcements make lock-free slower.",
                },
                {
                    "name": "Map, mostly reading",
                    "ask": "A map of <b>about 100,000 keys</b>, 90% reading. A second opponent splits the map into <b>64 parts with a lock each</b>.",
                    "lock": SPEED["map read lock"],
                    "many": SPEED["map read 64 locks"],
                    "free": SPEED["map read lockfree"],
                    "winner": "free",
                    "why": "Most threads work in different places, so nothing holds them up. But look at 64 locks: a few simple lines get you a good part of the way.",
                },
                {
                    "name": "Map, only changes",
                    "ask": "The same map, but <b>every operation inserts or deletes</b>.",
                    "lock": SPEED["map change lock"],
                    "many": SPEED["map change 64 locks"],
                    "free": SPEED["map change lockfree"],
                    "winner": "free",
                    "why": "Lock-free still wins, but barely against 64 locks: with 4 threads they were even ahead. More threads hardly help anyone. Each insert makes a node, and all share one counter of keys.",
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
                    On one laptop (Apple M2 Max, 8 fast and 4 slow cores, macOS, Clang 23, `std::mutex`). Each point is the median of five runs, and each run is the median of 5 times 0.3 s. Single runs differed by up to about 30% from it with 8 threads. Other machines may give other winners, so **measure your own case**: put both files in one folder.
                    """),
                    mo.download(BENCH.encode(), filename="benchmark_containers.cpp", label="Download benchmark_containers.cpp"),
                ]
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **The rule behind the results:** lock-free wins where threads can work in *different places* of one structure. If all want the same spot, a lock is as good or better.

    | You need | Take |
    | :--- | :--- |
    | a queue between exactly one pusher and one popper | a ring buffer, which needs no CAS at all ([see the first lesson](lock_free_data_structures.html)) |
    | a queue for many threads | a queue with a lock, unless a stopped thread must not stop the others |
    | a queue that must not fill the memory | a fixed-size queue. `push` says when it is full |
    | a map for many threads | a map with many locks first. Lock-free if measurements ask for it |
    | to change two things together, such as moving a key between two maps | a lock. Each operation here is safe alone, but two in a row are not one |
    | an exact size, or a picture of the whole map at one moment | a lock |

    ### Check yourself

    Drag each idea to the problem it solves.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Which idea helps?",
            left=[
                "A thread stopped between two swaps, and the others can't go on",
                "An insert disappears behind a node that is being deleted",
                "Growing the map would move keys between lists",
                "A node was removed, but someone may still be reading it",
                "An announcement came just too late",
                "One step must take from one map and add to another",
            ],
            right=[
                "Hazard pointers",
                "Help it finish",
                "A lock",
                "Mark the node before unlinking it",
                "Check again after announcing",
                "One list with signposts",
            ],
            correct_matches={0: 1, 1: 3, 2: 5, 3: 0, 4: 4, 5: 2},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Left out:** skip lists (sorted maps with express lanes), maps that shrink again, queues that store many items per node, and other ways to delete safely, such as epochs and RCU. The list in the code follows [Michael's version](https://doi.org/10.1145/564870.564881) (2002), which was made to work with hazard pointers.
    """)
    return


if __name__ == "__main__":
    app.run()
