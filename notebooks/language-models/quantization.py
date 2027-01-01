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
# title = "Shrinking language models: quantization, its problems and every main fix"
# summary = "Store a model with a quarter of the bits without making it forget. Round a real tiny language model live, read the nonsense it says, and repair it: better marks, smarter rounding (GPTQ, AWQ, AdaRound), loud inputs tamed (LLM.int8, SmoothQuant, QuaRot), a smaller cache (KIVI), training with only -1, 0 and +1, rounding from the first training step, a real GGUF file opened byte by byte, loss scaling, and removing weights, heads, whole layers and channels. With a proof of why each one works."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Quantization of language models")

with app.setup:
    from textwrap import dedent

    import anywidget
    import marimo as mo
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour: blue = the original numbers, purple = marks and scales, orange = rounding error
    # or negative, green = right or corrected, red = wrong or cut off.

    QUANT = '''"""Ways to round the weights and inputs of one layer, y = W @ x. Needs NumPy only."""
import struct

import numpy as np


def top_mark(bits):
    return 2 ** (bits - 1) - 1  # 4 bits: the whole numbers -7 ... 7


def nearest(W, bits, cut=1.0):
    """One scale per row, each weight to its nearest mark."""
    m = top_mark(bits)
    scale = cut * np.abs(W).max(axis=1, keepdims=True) / m
    scale = np.where(scale == 0, 1, scale)  # a row of zeros
    return np.clip(np.round(W / scale), -m, m) * scale


def trimmed(W, bits):
    """For every row, pull in the last mark if that lowers the squared error."""
    tries = np.stack([nearest(W, bits, cut) for cut in np.linspace(0.2, 1, 33)])
    best = ((tries - W) ** 2).sum(axis=2).argmin(axis=0)
    return tries[best, np.arange(len(W))]


def output_error(W, rounded, X):
    """Average squared change of the outputs on sample inputs X (one per row)."""
    return (((rounded - W) @ X.T) ** 2).sum(axis=0).mean()


def loud_first(W, bits, X):
    """The idea of AWQ: enlarge the weights of loud inputs, round, undo it."""
    loud = np.abs(X).mean(axis=0) + 1e-6
    tries = [nearest(W * loud**p, bits) / loud**p for p in np.linspace(0, 1, 11)]
    return min(tries, key=lambda rounded: output_error(W, rounded, X))


def absorb(W, bits, X, damp=0.01):
    """The idea of GPTQ: round column by column; free columns correct the error."""
    W, n, m = W.astype(float).copy(), W.shape[1], top_mark(bits)
    H = X.T @ X / len(X)
    H += damp * H.diagonal().mean() * np.eye(n)
    scale = np.abs(W).max(axis=1) / m
    scale = np.where(scale == 0, 1, scale)
    R = np.linalg.inv(H)
    for j in range(n):
        mark = np.clip(np.round(W[:, j] / scale), -m, m) * scale
        error = (W[:, j] - mark) / R[j, j]
        W[:, j] = mark
        W[:, j + 1 :] -= np.outer(error, R[j, j + 1 :])
        R -= np.outer(R[:, j], R[j]) / R[j, j]  # column j is no longer free
    return W


def smooth(W, X):
    """SmoothQuant: share the loudness of each channel between input and weights."""
    f = np.sqrt((np.abs(X).max(axis=0) + 1e-9) / (np.abs(W).max(axis=0) + 1e-9))
    return W * f, X / f  # the same product as before


def turn(W, X, seed=0):
    """The idea of QuaRot: turn the inputs, and turn the weights back."""
    noise = np.random.default_rng(seed).normal(size=(W.shape[1], W.shape[1]))
    Q = np.linalg.qr(noise)[0]
    return W @ Q.T, X @ Q.T


def round_inputs(X, bits):
    """One scale for all inputs, as fast chips want it."""
    return nearest(X.reshape(1, -1), bits).reshape(X.shape)


def round_randomly(x, step, rng):
    """Up or down by dice: the nearer mark is likelier, so the average is exact."""
    return np.floor(x / step + rng.random(np.shape(x))) * step


def pack_q4_0(x):
    """GGUF's Q4_0: 32 weights become a 2-byte scale and 16 bytes of 4-bit numbers."""
    x = np.asarray(x, np.float32).reshape(-1, 32)
    largest = np.take_along_axis(x, np.abs(x).argmax(axis=1)[:, None], axis=1)
    scale = largest / -8
    inverse = np.divide(1, scale, out=np.zeros_like(scale), where=scale != 0)
    q = np.minimum(15, np.trunc(x * inverse + 8.5)).astype(np.uint8)
    numbers = q[:, :16] | q[:, 16:] << 4
    return np.hstack([scale.astype("<f2").view(np.uint8), numbers]).tobytes()


def unpack_q4_0(data):
    block = np.frombuffer(data, np.uint8).reshape(-1, 18)
    scale = block[:, :2].copy().view("<f2").astype(np.float32)
    numbers = np.hstack([block[:, 2:] & 15, block[:, 2:] >> 4]).astype(np.float32)
    return (scale * (numbers - 8)).ravel()


def read_gguf(path):
    """The settings and the table of contents of a GGUF file."""
    plain = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as file:

        def take(kind):
            return struct.unpack("<" + kind, file.read(struct.calcsize("<" + kind)))[0]

        def text():
            return file.read(take("Q")).decode()

        def value(kind):
            if kind == 8:
                return text()
            if kind == 9:
                inner, count = take("I"), take("Q")
                return [value(inner) for _ in range(count)]
            return take(plain[kind])

        if file.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version, tables, settings = take("I"), take("Q"), take("Q")
        info = {}
        for _ in range(settings):
            name = text()
            info[name] = value(take("I"))
        contents = []
        for _ in range(tables):
            name = text()
            shape = [take("Q") for _ in range(take("I"))]
            contents.append({"name": name, "shape": shape, "type": take("I"), "offset": take("Q")})
        return version, info, contents


class LossScaler:
    """Multiply the loss by `scale`. After the backward pass, `unscale` the gradients."""

    def __init__(self, scale=2.0**16, patience=2000):
        self.scale, self.patience, self.good = scale, patience, 0

    def unscale(self, gradients):
        """The true gradients, or None if this step must be skipped."""
        if not all(np.isfinite(g).all() for g in gradients):
            self.scale /= 2
            self.good = 0
            return None
        result = [g / self.scale for g in gradients]
        self.good += 1
        if self.good == self.patience:
            self.scale *= 2
            self.good = 0
        return result


def prune(W, X, part):
    """Remove the weights with the smallest size times loudness of their input."""
    score = W**2 * (X**2).mean(axis=0)
    gone = np.argsort(score, axis=1)[:, : round(part * W.shape[1])]
    result = W.copy()
    np.put_along_axis(result, gone, 0, axis=1)
    return result


def prune_and_mend(W, X, part, block=16, damp=0.01):
    """SparseGPT: remove the cheapest weights, and let later ones make up for them."""
    H = X.T @ X / len(X)
    R = np.linalg.inv(H + damp * np.trace(H) / len(H) * np.eye(len(H)))
    W = W.copy()
    for start in range(0, W.shape[1], block):
        stop = min(start + block, W.shape[1])
        cost = W[:, start:stop] ** 2 / np.diag(R)[start:stop]
        gone = np.zeros(cost.shape, bool)
        gone.flat[np.argsort(cost, axis=None)[: round(part * cost.size)]] = True
        for j in range(start, stop):
            change = np.where(gone[:, j - start], W[:, j] / R[j, j], 0)
            W[:, j:] -= np.outer(change, R[j, j:])
            W[gone[:, j - start], j] = 0
            R[j + 1 :, j + 1 :] -= np.outer(R[j + 1 :, j], R[j, j + 1 :]) / R[j, j]
    return W


def drop_inputs(W, X, gone, damp=0.01):
    """Remove whole inputs (the units of a head, or hidden units), and refit the rest."""
    stay = np.setdiff1d(np.arange(W.shape[1]), gone)
    H = X.T @ X / len(X)
    H = H + damp * np.trace(H) / len(H) * np.eye(len(H))
    take_over = np.linalg.solve(H[np.ix_(stay, stay)], H[np.ix_(stay, gone)])
    return W[:, stay] + W[:, gone] @ take_over.T, stay


def main_turn(signals):
    """A turn that sorts the channels of a signal by energy (one sample per row)."""
    energy, directions = np.linalg.eigh(signals.T @ signals / len(signals))
    return directions.T[::-1], energy[::-1]


def narrow(writes, reads, Q, width):
    """Turn the signal between tables, then keep its first `width` channels.

    Tables that write the signal lose rows, tables that read it lose columns.
    """
    return [(Q @ W)[:width] for W in writes], [(W @ Q.T)[:, :width] for W in reads]


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2000, 64)) @ rng.normal(size=(64, 64)) / 8  # related inputs
    W = rng.normal(size=(32, 64))
    size = output_error(W, 0 * W, X)
    print("3-bit weights, error as a share of the output")
    for name, rounded in {
        "nearest": nearest(W, 3),
        "trimmed": trimmed(W, 3),
        "loud first": loud_first(W, 3, X),
        "absorb": absorb(W, 3, X),
    }.items():
        print(f"  {name:11}{output_error(W, rounded, X) / size:.3f}")

    X[:, 5] *= 60  # one loud channel
    W[:, 5] /= 60
    print("6-bit inputs with a loud channel")
    for name, (V, Z) in {"plain": (W, X), "smooth": smooth(W, X), "turn": turn(W, X)}.items():
        lost = ((round_inputs(Z, 6) - Z) @ V.T) ** 2
        print(f"  {name:11}{lost.sum(axis=1).mean() / size:.3f}")

    weight, steps = 0.0, 1000
    for _ in range(steps):
        weight = round_randomly(weight + 0.12, 1, rng)
    print(f"1000 updates of 0.12 on whole marks: {weight:.0f} by dice, 0 with nearest")

    packed = pack_q4_0(W[:, :32])
    print(f"Q4_0: {W[:, :32].size} weights in {len(packed)} bytes")

    everything = output_error(W, 0 * W, X)
    print("half of the weights removed, error as a share of the output")
    print(f"  loud stays {output_error(W, prune(W, X, 0.5), X) / everything:.3f}")
    print(f"  and mend   {output_error(W, prune_and_mend(W, X, 0.5), X) / everything:.3f}")

    target = X @ W.T
    smaller, stay = drop_inputs(W, X, np.arange(8))
    print("8 whole inputs removed, error as a share of the output")
    for name, table in {"just cut": W[:, stay], "refit": smaller}.items():
        error = ((target - X[:, stay] @ table.T) ** 2).sum(axis=1).mean()
        print(f"  {name:11}{error / everything:.3f}")

    Q, energy = main_turn(X)
    print("narrow the signal to 48 of 64 channels, error as a share of the output")
    (write,), (read,) = narrow([np.eye(64)], [W], Q, 48)
    error = ((target - X @ write.T @ read.T) ** 2).sum(axis=1).mean()
    print(f"  turn first {error / everything:.3f}")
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
    const C = { ask: "#257de0", van: "#e8710a", luck: "#8b5cf6", good: "#0f9d76", bad: "#e5383b", grey: "#8a8f98" }, sum = a => a.reduce((x, y) => x + y, 0);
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

    const DATA = {"chars":"\n abcdefghijklmnopqrstuvwxyz-:","T":25,"pairs":[["france","paris"],["spain","madrid"],["italy","rome"],["germany","berlin"],["austria","vienna"],["greece","athens"],["norway","oslo"],["sweden","stockholm"],["finland","helsinki"],["denmark","copenhagen"],["poland","warsaw"],["hungary","budapest"],["ireland","dublin"],["iceland","reykjavik"],["portugal","lisbon"],["belgium","brussels"],["switzerland","bern"],["croatia","zagreb"],["serbia","belgrade"],["romania","bucharest"],["bulgaria","sofia"],["ukraine","kyiv"],["latvia","riga"],["estonia","tallinn"],["lithuania","vilnius"],["slovakia","bratislava"],["slovenia","ljubljana"],["albania","tirana"],["cyprus","nicosia"],["malta","valletta"],["turkey","ankara"],["georgia","tbilisi"],["armenia","yerevan"],["iran","tehran"],["iraq","baghdad"],["syria","damascus"],["lebanon","beirut"],["jordan","amman"],["qatar","doha"],["oman","muscat"],["egypt","cairo"],["libya","tripoli"],["tunisia","tunis"],["algeria","algiers"],["morocco","rabat"],["sudan","khartoum"],["ethiopia","addis ababa"],["kenya","nairobi"],["uganda","kampala"],["rwanda","kigali"],["tanzania","dodoma"],["zambia","lusaka"],["zimbabwe","harare"],["mozambique","maputo"],["namibia","windhoek"],["botswana","gaborone"],["angola","luanda"],["ghana","accra"],["nigeria","abuja"],["senegal","dakar"],["mali","bamako"],["niger","niamey"],["chad","ndjamena"],["cameroon","yaounde"],["gabon","libreville"],["togo","lome"],["madagascar","antananarivo"],["somalia","mogadishu"],["canada","ottawa"],["mexico","mexico city"],["cuba","havana"],["jamaica","kingston"],["haiti","port-au-prince"],["panama","panama city"],["costa rica","san jose"],["nicaragua","managua"],["honduras","tegucigalpa"],["guatemala","guatemala city"],["colombia","bogota"],["venezuela","caracas"],["ecuador","quito"],["peru","lima"],["chile","santiago"],["argentina","buenos aires"],["uruguay","montevideo"],["paraguay","asuncion"],["brazil","brasilia"],["japan","tokyo"],["china","beijing"],["mongolia","ulaanbaatar"],["vietnam","hanoi"],["thailand","bangkok"],["cambodia","phnom penh"],["laos","vientiane"],["malaysia","kuala lumpur"],["indonesia","jakarta"],["philippines","manila"],["nepal","kathmandu"],["india","new delhi"],["australia","canberra"]],"w":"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","tf":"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eyu5tOI49K9osful67Mpsi2vbTTsLeOoIDPlMK2t7C0jr56ura4GNKGzASoJra4usjekphI1CyTitQUkkTFoMZwwsy9eMNgwNjG7MGQxWjDiMQEx3C6RMDYw/TCYMKAv5DBgMYswUDAZMGUwtDCqMFox6jAzMQIxBzGqMOIx5DA6MAAxNDEIMbkw2jBfMYkxmTH2MKow8jDLMJ0xbzHLMFQwoDAIMBgxmTAzMG0x0zBgMOQwfzCPMA4x+DDeMF0wgTDnMN8wYzDqMH4w5jB5MEkxNzHDMNUwmTD/MF8xpDE0MJ4wWzC+MOEwizA4MQ8xCzEbMcgwqjDVMEwx+C4/Ls4uNi+PLR0tOS5gLxEuSy8NLkwuBy8wL6kvby60LmswMC+pLkQu+y9NLlgv7C7aLhcvZy6FL7wuXS4yMI4uLi7pLZ0uni3cLlguEi/cLqcu2i6QLRwuIy8MLw8vXy8SLisugS62LdUuSy8jL3IukC8NLxIvKi82L+Uvuy7BL3YuUC6kL9ovSS/8LT0ufS9HL+AuSy9pLy0wly0tLrIvnC9vMF8vki42L6wury9tL5YvAC95LlgvFi+aLrQtxy4CLsEtIy5PL30uYi5DLl0tyi6XLm8t+y5NLSAtMy1RLZIuAC9mLpouJC6yLmIvwy7SLQ4tkC6dLWwuCi4eLj8uIi3xLZovVS9SLgEvXC4FLgYvYy2YLtou9i3ALn8uAC0hLRkv4i3+LW4uWC82LUEvSi+OLusu0S1zLhouni2rLXMuDi7YLr0t0iybLQ4vgy7DLektZC4VL9QteC0kLh8udC47Lhou8y14LQkvkC5sLsgtAi5sLlguzy9vLg0uxC6sLQYu3i0VLlgusS5XLr8vbS1KLegsGC5EL6gu7S0eLp0tAC2lLYAuLi/oLeksYy4rLkUw7i0FL7cuUC96Lussxyy3LPgspywjLawsGy3oLGUtgC10LNQsJy2MLEMtVCzULMos8Cz/LB0tEC3RLGQs4yyWLH4sXCxaLEssWSwXLU4tFS3ELHosyixkLBAtHCy5LSotyyxELMIsECxpLQAxJzBuMLoxuTBPMeEx3TDOMbMwnDDVLwMwwDEMMVAx1TDmMTExUjGjL5cx1jGaMjAxSTIrMbww3TCXMOkwHzBdMVYxRzFrMLMxMDKqMc0xADFOMjQyljFGMeAx2zCyMKsxczCDMC0xgTECMVcx/zFnMYIwcjEQMVUxUTHKMHkwfjBuMTAxJDHOMCwxCDLtMYExzjHQMZkxIzFWMQExEjHiML0wxDDuMIExmDLzMAoxpDHYMRoyPzFTMTwxJDE+MeAuji3/LOku9C6mLtQuWC7ULkIv2y7iLbcsNi5nL0cuxS9+LpEu7C0uLxgtxC7ULQwwVS7GL7AuPDBWL94tOi6ML/oumi4QL4gu1C4nLiEwLS4LL+IuAS++LV4t4S7ULaot9i6QLnku1S4XLjoudS/DL/Uu3S6qLmQuZi94LWkugy5pLhUv4i36LZIuLC/ILewtsi8PL10uCy+cLlMuoi7zLnkuvy/HL5ksAC1BL60ukC2EL70uvC5tLSQuvS2aL8MuLDCMLmAwHS/jLrEtOy8JLrYvVC/ALtUupC76LuovPi8vMM8uGzATMBYvNi49Ljsvri8QMKQtqC7RLsEtai4YL7QvjC/iLggvii4bL/ItOy5sLRguEy9hLSMuTS9PLsgs2S7wLq4uly5eMIMvIC64LYctJjDLL+Mtfy0vLu4u7S06L00vLy+BLjcv2S6ULYsuYy84MEcuNzA9LlAwhy5NLl0uaS70Lnkudy7pLX8uzS7gLwcvoS+cLtAuzC+OL/gthC6eL9suzi7dLT4v0S6WLs0uki55LhcvZi/zLektFjD+LhEvbC6XLjAuzC4BLxIvEC6TLrcv6S87LjUuZS9WLhcutS0hLuEtOy4WLnkt3C3jLZctQC5JLqYu5S01LXcu0y3zLTQuDi4yLj8u0i26Li0uuC1VLqktSS75LXEuky1mLjItjS3ALRwtni0kLy4uxC2qLW8tNi4XLuEtFi4=","tc":"ZUmRRQGSagVhKoRIYiVoEAEgCiiImBGKoUqihJkpFmWCFqlBqGlRhRmiQhUZCKqFkgBlkGFZKqkCJhZCGGZZAilClKUmJClUQiqCgQVZgRIIZgJoYgoFaIIURZWEpAFhQiaSZEYAkigJkCWAYkIFBaoJlqIKmkKgAKgmlZBaYUalqEkolWCGZgoSkikJQWaIGAkpWWEAmJAVoiBCBaJgCmmFqBVAZFipAVQpKmaUZJCQYSgGQqalaoiEoGaYoFhWJIEJZRSAWCIlYAWppVGBUgAkChUYmYKZEqalUmCGIBYlaplqWZSaJqGKEpYVBoiaQKiAhUVhiSAoFIWooEmFUpGGomIGSaUAmGQQBBqGSUlIVVZFUAUolBhgWCGlhWIRFWEKqlloBKZpmpkhSCQUIRYigEAUaFIURZiAmklJVJqIgmlIpYoRYQaGiRISJRIVClQJqYZKpIKIoSUQlaYphKARKmglVliBUJoiVKAWEVkiFpmUgoaCqpRISUZBFoWaWGAmqglURJopQpqiEhoSoRAgmJZEKIFJkZVJCalkCSooUilQIZKSAYaKFUkWGIQZqIqEAlWBmVKIoRamWhGiIkZJqGlCRRFaiiqSiIFFVoZImQWKGiigmlqQCJkkYIWEBqkGSmIJFYAZogaACRGJAZhgQEiRgBZgBqGpIFmQaVgpqQhJIoqKkSkUoSBAJWIkYEaqAgpBqSKkZBZpBooEIiUAFJJIphBpZiiqWRZZQYVFAplIKEBgJlVgBZiCQCYiiZRCkggKhVpgElIZGVJGqoFJRWiFhAakhhKqoBqIohIpKqVaRqVSihSIFAJYYqilqAKWJUqEZmQiGZlIGoggFiZKIIYBZlRllqFEkCiZoYpBRCloBWJIpVgigZiaiJomGaFEoIUYJBmRiUqoRiBgIWqRZGASSBhZZUhglBRlgiKKgmpABhRRoJSIGBpQVoCoVJhCSkGJSgYCiQGZSaSFlJpkqlAYqiiYmJWFAoBhZgVplkCCUSmJSJVUGloqpiigiYYoFGaRWUUomQmgEhEkKShWkGQRQGpQlIiZQKpVVlKUYikQVRhohJYSoWYmIgYAApBVUWmpQAQZCKkZWigVkCAWRYZAJmIaAlGSpoIiJqAQKYVKSFIBBoBYCIqElISmVoKqZUYFoIVBkAUIIgWiZUkAagRBIGZYoqAKpiVoVmEpiRUIqRZABWqFGqUoKlSCoSipZRZCkogZRiIIiEQogkqmmKmCUkCKCIJkFkARGqlAUICKiWJKRoCUBKKZlRhSFpKGIYIYYGUClEERWBKSWggGgZWEECQlhEEYlWWooSGSmqJFGZpoCGgRBUooFpillFlRQqiokkRSRIWqmGqWhYKSkQJkakAliiWUkJWkoBAhihhCgqUpoCGAhYEhihJqWQBkaKaIWESAQkVaoIAZBiKkgqFqmSEAqYoYWGGIGhaoZihElFYgBYRpWEmBlGAhgJpVlpiolgBhSZRWqAmkFJlIWQmSCVFpCiKBoolCaKEKpZJSkJJmAkpCRiZqKUJqaIhWGWpkGAiaFWmGQIJJpWBmCqJJiqKUKWpWQAUhFomkJBVoiRCIUomBUKWRIRVagaVkWhamlZEpWoVFWaWAhqiGSSpWAGVREqQhiZgliCllUJmUVUaJQqpVCqZGQGWBBAShVBUBZGiCIhlQYaKKiFkVZqmJEGCFAQSZWSFlCIaUIJIqUQhIZWKGaaamkgaCKSBEQBRmJlhSgRUgiSqlhQSRkJJGgmWoEUkZGmBlQAEhgZoghBRqSVqQYBBCUWVaSKSGQYaqkpkFKSRQSqCAGalJKQQFgUZGgUUSYoVhiAhoYQoZqJQBBVGAhiUaUWaAgYEkQCUVJqqEJGgKQhhiGlpViGKYoAkmQSphpIlgJCgWmllkkYgASCGUFlaKgCQVqkmCAVFoQRaAFRGRGEgZWBRWZCiiJAZUgqlIIkQhKhpYoSVUWYIEYWlSlFJFKmliAoRYgEBJmmJaEkEAAiUpmqUkWoSEhFaYaWiWAAlVIiZJggiEVBCBIqhiSERWCIoGAJSgRqpGWqIWFoqVaoqRYooGWmqmEKZRCqiaShqSZgYqKWBoIIiaIJSWWoGipgRAkpShWkkmWJKpIGliABKRAYVGGGpRJYAapQlCoAREiBaEVilkkEFpWmBEEpGBqhGJpiJQSRUqmJZEIammQYYQYWWmaahglGVUqYJBYpBFCVVAakVCmaialEViqQVoJgVqiFFGBQEpRAoiCkYECBogYGaGoCWCViEgVKWgAaaJISSlKkVKCYKpCpWGUFqVBVhKYoikaoKBmBQgJVqqhIqBJBUlqYmRlWaBoEQaBAoRIKZaaQRBJFAZEUgVaSaZCGhlUSYpoilpKFoimYgqklSmiCEoRFaBaVUYCKaYaAYlICoilCmVaCVpIKhYAJQZERkhFohGaEBWgJKGBEWRYWVJShYahgGWGqpoVmAWECGGmJWqpGCWBYFVoYiRoIJqFlVZZkSakFJCmUgEIpZCaFFRJhSIqYESpBkSYWIhoCUZSlKVmSZVYmqVJChVJAlZUhYBUqSiVoFQEioCkiQpFgJWhQIhCQVgaaYJYmUUEBCqgoVKhFWYGqUVApUhoRqQGWKWCSaBpGmpaZQQoClZVKlZZKZgZIaRGiiBUFBiIqRhlCIgEUFRCZpUgVYCZWYqkiREAQKBYSEZGBWVGVlZBiGgImKKJCUAmWCmUUJkFmQIZGQpAYEKloBaAGCSkUgARqWRJoGKRoKWURqAWUACiQKCFpogpSaUJZgGgqSigRiZVFohqgaIBkGEghhaYaZaSSlpZSBmGJJaVQlZWmGiIkYYkGoFkWClAUYZlJiqiIqGEWllUGUmKmIJmkhiViEAUAmaSIGEVUkAUJRUkSpQWYFqSJpZYAhmCkKBCqaohWYlKlplmSICFGVJRGJlFalAmBgFGmlKAGhRaKVlVKQiiIapVZmIFogqCZBgCYSIGkZBlJVmGZUGlphZiBlUYBVJKJFCpYiVWgYAqQIYIpUYGEKFBWIpCZGFmgBZUYIJgQhSmVJZkBSWKFUkGSAJZBQqaCZiqIYgBFlEpSWKpIqElaBVBakAKaaZVESRpBYmYZoBkWUZaWoagJaVpqqmYKWoWiQEBCglQRgBVZZpqkqlRFIEJZAogoVJqIGhCRSVEVgAmIVoqoWpaBRYBQqkpZqhSpBWUKQEKogBkFAKRAoRZRFmVapWUIUWaYoUJZIlZUIFIZaWqlKlFBKWKCaSAaUlGpqCoAUqaKYVIQSkpVIQRZAaVKQgCJloCAGVllAUJgmEoaJWEAWJVCikRVAQkQAGqklIWSWgVAJFoUikJEVClBGSBhmAAiJUGYqAYYCSFoZhKSooQpgUJEoZmBUEVaJGRqpRUGKEAVoAYGFaqEAFaUgYQCSgECllFJaZgEgYSWmgZJqoRJqJkhAgFCagBipqSUpCSlWQpqGJIIlUamUBYUGpokIUBKaJWmJliECAoEaRkJmoFlJEWSVCiAoFJpqZaZqVhGaohGkSImhUJSRkWGREgIgmGaaGYCEgFWaoVRIBGYhImhJglGmCUKWhIKRUKSiUJEgBSUJYIBaRIYFJmGpgWkIWUlkECZKBiaikSVJKQVqJFCJQAqZYUABGJlmYpoEVlpKZkUoSWpaUoUYhJpoEhlESkCFJCRWRUJKFWpUhWBVoVKVJWCRFRFopUVYWKmkkIpQQWGYFkBkFWkJJVCSCgIohFKphollYUaIVahIEEBqlJlYZZBJgiYalVlWSmIKqYUWCWhmAQGqaKWaaYRqBoGBRKGkUaKQFUpYBCqJaJBKYaRVBkYJYFEZpEoAJYAEggVGhimCBJCoVSJaGGKCWQIYAhkFmFZGBiaBAgWKhZACqqUlgoFCQKlahWYWIgJUZGlGJRKSpYUgEhGpZmWZBmhJIQkoaGFqRWipBUEIGkoUIaVpUiAYARFqFqiUEGEBhSiKhVRZGGZpkaBFWYYBERWIAQJGIYCJFkYaoiAgEIYaZlaVGlJUIYKiFZZYJqEUCoVaQqgZkkpoJEGWJVRmKmGgCoWCYGZoUKhVAGSFqQFJFZJhkkJhIWpZVgqpVWqKZYVREpZQYKACBGRFqJYBkFRYqUmQqmKqFUBkpSqpWZVolqYZopmhCakUVFEpoKGJgqACQqoJViahmFlKFSoqWglKEYACUWJFVaKVIgEGqJlGFWFKCCBWWChUgUAloapVGJWQolIkRkAUpZImiSEQJqKUaQEKBpEplRqKBiUEkYUJZmZCgEZaAZSRiKilJqFRQkGWBVqRAoIFKmZmIqFRAFlYGpIFFFhFGFEFCqWUFUCaZKWqgKlJZYQCQAJEEJqWSSgmilaoSVZiIpVaCqVGkZIolIAiAqlUJlKQglaSiaWkpmhBQiCmZSmgBYmhoJWiQCJGCigKmlVRqQCKEgKhUCmZJEBSoKSoWEYlYQGkSGqgYKEZliEWpERAAIYQGSVaCUIlEBGIEGECpZYVWkVFgmFGgJSQQZUaGSmIBpZVUIqkppEiEQpmEKiUBJUiYaUqJARJpVSpgKKiUFFaKhBqEpBQRUJVGaUJolCCSiZqZBBClJmVAGJVZhapgEYpYqiQBmgZFlZUYRiJFpYVoBKFRCBlWgIKWhFZkZIoFpqFRQRAKaIaBiJEBGpVZpJKWJFVYpgZFahgRQWJpVWJGqVagREoAaJWUZKFCqahBCEAVoBaQJmZkhBSBiQoACWFaJSmFpKgqhAIApSJlplKgkpIhhhRIRaKpZYaChVWClIJABZQKBmGSFUCaKqRCkElCmaVlCqBEikiFCoFYQlGkFaSEagGRFFBaKoqoZJaQipUJUYoJhqIElamFSqmBFFFoGVlWVGKWgRhQYmZWCJiUWFBCZVpUGKCkKEVFiWARmmhqCiKYKGhQZJFhURVaYqQaRJhGmCkYYBAGoZREFIYBWWJgQAkgJamYlAKmUEpGiVAQBlFYlpGIKBBWRkgQVFYamZkAiKBgBVhFpBBkmgUgoYRWopIkARSpiVWEoIhISpAkYBWZlqlEIURUFqJiIEBUEokEYoiIoVAEaFWYUUKiRpVQmBRkYiqYFZJJpQmQAKZAWWUkIVFBhESUQWKUkCCREkpGhUJCgEiRGEggkBYaZghFUSgJClVmhiahmYKmRJoEAhAZqkSlJQYBaWkgUKIRWhSWoJhkEpFlQoWlBVSYBGJaZIlABoAgASIGSWSaJIRpQaEQVqREWUWgWBlIqYlopWkgKgRJqolWlZZUAlZJQVFhKWaBWAKBJCUiVKiGGmoZVGpRRklqSaiVqpSCGiEmBBQYYBoGVEqVGCqWgFkiKAWpmRAFoQBBhUkUqFZElqmFAoIEFqEqGYplGYpERiJkgAJhRmYmYIIlCFESiaYRgIhSEWWYGalSQEoRpiqJKCVoCqpWiiKpBVKEUBGJgaAAaBYVgGalRAlqmaaAqEWEWiqgpCIYYhEKEpBAWiSVpWlKhZIaUlGCWElGJCAIUoJEAEYRGESECZlGFRCoAEVIaoWWoEpmGSkKgmAUlkhoBqpEGSGaBRJgGAJiqBJQCioWGEAAGQSIECCGmmgqRWmFqUlFoaZlmZqkmIqEFgSmUAZIUkWZiBkpZmYYlGoiKIFlGEhAIEYQlhIApBiFgJCaBqqalqKhUQBgmAmFAaQqBRGRKYSBFEkmCAhJqqRCZKoJEKhYImSZAEKqqVqalCmFYpKAFYYBEGRIaUmipSKCQImgoUQUEJkZgWgYIpQkFmCWBlFAJKoKUCABSJhmEpFgIIGlZZSlASqBqkRklJpUqJRBmiYSFZAlUJJYiaqhAWpkSahpgJapKJCoJiWBooRBUlRCkiCgVABCJFKVapgoqBSpAoEaKhSVWYaFCWQloEpooaUqapQCKoUAVmqGAJKalEJIAQWaAJSmIRCFpJYCAoIWBQBGYgGQGqEgSZmFAoESGIqCiJIBmlUSkWRmGiWFFBWpplBYUZUkaGUQGkoVgRYUGgEChmRGFWGqQpBlBWAIGGmqBpCBKBmlARmgJggGRIUCQYkEJahJaGARSWUQiBiiEiVBKFGUhSRYFopBEYJlWAJIEVYlaFJZaoIiQRAghRlqmilQqImlqVmigRJEICAiJhgQmQYJgUEkCSBGSCIYSlAVUFhpRIJBCiAlQWVJJQBWRapQAmqYhAEBQaYmhlmJoAaQJRWBSSJQmiaCEoaWBJiGZJRaaZEmEoFEpBIAYllRIQgIFBiomEBAhRaWQmmlmKIJJlplYkpoVGpRWCKUWIWkRWalGikSkRAEUCKGBqmUYWWVGUEKZlGFigCRUSZASBBpqkJWQQJhiCKUoVCFklUhaCYBJhmKVSBVKAJQQGoqYRQaApQCFJhUiSIUSRhmZgqBlqhIRamkFCJUIFVCaaCkgmUWmBGUFikoBoqgmICCWBapWZhmRRQYmQZEGWCURKUFokFApYVAqVGaiglBSUpIVKUBIaiQAUAqJYYgEFZWhkiBRpZqJoEqSSERWQohogCBQAVCQlCFlpGIWYlZSqkikoohZCoYmmWZJKqliiYKUZSokgWYSqRIIFGCoFUGqJVKmRphQlIQZAKJqiVAaRIoERiqBEJSSmoYKZkgSVpkUSBWWUZgQBZGpQmKFBCWqGFEoRqWlQKQJBiZkRQWgYkYCVomJQQioVgYIBloCiSmoFoGmioFkpZJSACKUUaCIBVEoCJZEaZEWYSiAYKJKGQVZJBqmhRhKIWKRGiaaGUiamCkimWGYRIoalRmBFRQomIaUQWIGoWESEGmECqYlhUqEQSJVkoBlKKGQWGEBhkmUqZRmJqFWJRhUagBSYYVYKpWhohCWZCmaZKCCVApUSYkilkRVaQFKSCiSFYCpmmkaRIVIWlJaFhpiRBkZmWWaVaBEZGQKCZJqGAKWIkUCAKlFAKRJmaAIYWoBWYZJIKoopJSmAIYkahUQRUoRhVGoKWhogaAIVYmmmSqmCVApZFBpWECVoQqlJQQWgKpCKYqFSZqFgRAEKZUkZFooERYEEgpIVgkhZahGFaBEmAUoYFgmBlVAAhSIlSUFQVaGQGQpUIkqAAEVqQkWpIqgiJQBFliQaVUhoWUlBJUQiElSiEagSQEEGaYSJKAWghQFRpqhAJUWWpBWFWiEoIkmJJWGaJVRRSKBiQBKpFKKCoUJYSqhBgkqChgGqaVkSSiClUEYWShpAkGlZWUZpgQpmEWlaIEkiJGoFmhRZpCKEJpAIYCgpWqWYgZKmlaACYCglqqBKqAJUppQJqSECJiVQIaWEBgVYokBZAYZJIpJGEpphICioJaBaqIKRWVVihiCQpqBZBQlEBgAFikopRUZqSGkIZEqikIlCqZSIhGSYiBQKgppiUamEoIWSahBKaWiCpVkGkhmKRhWVQRWqBKBpIIUZIqkQWGChUJWhWEiVAhoRWiZEBhkGklYIKSqQAZJUhQlWKiBRRICqaUoYVgUSqJaBZpWGokREVWKiKCSlAIQEGWhAEUYIhmFKCUkQkahiaFkhiVihkpCKZUGZpAEkARFYhaqkWmBZIBZkSECAQqJJWUCkpKGkYWhhYmUEGCEhUAUBYhRGGkZBUoglZkmShElamJmiklGkpBUkBlIQkqZYKFkGphSEFRiECqQCkhViqkIGZAlKhkqWWBgGEVmkBiSqWlgJUhZIAUECKVIZKRZlolFFZKCKqUCQEgFIGQiCkhUZYKYZqJqmWWVhhhVQIFAqolphpiolphIUIKQVSpGKKVmICYpIpJKqpFZloWIhJGlCAgBZgmUQUWSWaBCpmFSQlkAFipooiIWaoZZIYFGWRBJZiCSoEaKVpKoEFKQAJpoqmRSJhaiqFCgSlaqJERGElkqFBWgBalhlmRChEmAKZghpVWmplqhAYICiVkQmqBqpIICWZIYaamCokGmkWShgJoAoFJolgQSCCYURJiGGUYokGGahgmRkqaCWVYUAlUBYZgKhoJpYVAgiaSJgYEhUZZVGKqiEJopWiVgFBhJWimYREGlSAggpFiKokoVYIJGCGlUChiBYkgGUgEhaiGFIFQoimWklEQFSpJgkIIImmYEiUQqBQpVSCSAIlkVURoZKJpKGmUkEQAghqiJpVBmRppgIVqGAhZlqBhSKhiEVQBYEklCKYhGokWYUkQFoAQISGWKYpGVqhgFamAmUkhiSSoVFEoWqCUWCUqECKallYCCkkgIhKEkERQQCSpghIWgBSQoopSmgWBiAVpAWUQqmEBkiFEIiWGmAgGRWAqSZKAQYplGiKKFUAgFkqBaKFJJFUGKpoGWhEAgqEFiBAphEqUghVqGaAIiFUqZpKBEgFWRRSSalYGhiIEEhGFgqgZZVCUlglYmlCqCIEYIVRooIiCiEEWgiKiqlaComEoIWmUiSBAkggaQQVIJoApGhJhpgAQURSBmUaESVQAEaiUVEYIJYBWYRlJgGGkGQkiiIikpikSqQUqClYIYkFECgKKpRWBhGQSWAoWChJaCBWIEGFiWESJBGJFVgRSkCglCFhEaBZGClWYQmASEAWJgEpBpVYghKplIGBBkZIlpUEKWqlClgJSGZJpBlWUYRSZhEGWgmoamREggQCihVJSKYWmAAkZKaRWKFUokYWIRGFagqlmASISIBCZEUpYWZqaqYkgWVEoIhWVJkmRmgQqoQUqYlGQQlVagBZWQhQVkAQYGWahmmkqBWaUFoaFkFpYoliCJkJplakikBaVoYBERJGaRAoJkBlUJmIQBgQVRSCQhapoQmWQoVJlZFQCJpiClmpKBaZISEmZYAlkRBiUVZKJIGGVKiQmChSJaSipBKlESqaVlmVoQiZApkFigFlYllVKaAQSYaJRCokiCVVEhlWmkGKAogpEUmGKSKoGGZGoglooCFSRVBiilQEqBBoFEUUUFhRCKFFVUpWShoYCUEFJmAJqpkSglAEGCVSJKIJYlYYIoKiFZQRgYWChUKmiEpIRkEGlRJEgGBkigIAEphWgIVBJIGZiQKJkYRRRlkABUphmQpoRQZlqmRQEhkFWmkGoURAaaRAISZJiUGQiqGhklVGFCpYiIaiBKEoBYVGgIRIhJBAkoVlRGWYGCogFWWpCGqVBRZQVGGVIUFiFREAJIUKIBUGWpgkRaAhgFimGKJmEZCWQUJBJUIJSFoEaJoZBkmioaQUUooaKpqWgAFQqoEYCQlhaqZFUpIlZWKKihZFkVlGBkUkhWIFpEUmqgAohYiQAQCglGmoCBBEoppIJAKKkYhakUREhgoBoQIQgFhSZhVCaQVGJJQkIomFoZgQEaQGmBqoZZYIBERagVhmZgZFqSAhmSapKYVIZkVgoECKilEokGoZlEapCEpVCGlWVmSoZQJSplBWSWiZakBSVQVEhakJJKlAUoVpgpqlAGqWSACplJaRBlAIiIqAUUhoWaqWACKkVFpZlJaqSUoEZVCUmhWiiFgoJklBBSShoKGWQFColkpECoQKVFIgQCVgKKSKopiVhoqEUGFFUZFpBgahpGBSFmBkRGUGVZhgllUqoWSGpYKpmWihSYmFJkqhWhKlFKYFKBCAKBkAFERCBhKIQSUqkgqlmYVgqmQZiEYRSQqQWmoBFiSBqmYCqiShBKEJkiRUkSZoqgCSFkCCCSBCgZigmhYZKCFGlpiZWlKJJSIhZgYRkkEUqIBRCGBYSKhiWZAYEahBVJkWgIZCVIRSJWCSQSaphUVAJZGWBEaSUoZmQlIhagRmZQgJhmSqhoCQEhmUBSpgolhWmRigKFAEgpRpBBEqEmqokgiqqVlGIJGpFiEmohAYamVKJVSEqUkgqaIYVaIhVJUSQVYKhZQhCERVBSpBmiWlWUWqGhQhQIBYSYkVFJIKIFBBWViERIQlmlRoqlhVEFIWkJIYoWaSCaKpYIZilJZCQhZWGhCZqmloWBElYhCYqpiSlIaGpqVWFhCqUgpElpGolqSUJQBmQWlBUagZaQUSCmgamQFlSWWWmSkpYVVaiIoJWJKIoqWSJaWBBpiAYkYkZmEFBFoAQJVGailZZVpCJJRCEIpAZAlUgFIolEFiQIpkRUSVQpoBEaIFqZBmmSGZkpWCJZAYoBaKRZKFpVSCSphYkkhZBkImYIZkqhmohlUCWSElAWIamBAGJkFJagZVCqZEISpYRVlVlggkIJQqSYgYApmKCElCqWFYEJYAiARKSaWZIEiSBQEhkghmYZkVoJlVQEKJJiKWICWCBiURWmiJBaSACFAhFYEWmJAWkCkWpkkSiBCRWoAkpahCBJEKJVIghpGImKQRZYkYAGESAkgVaYIlpYKRCIYEFRiKpoiaaaoIEloYqGpEFBWEZaoZClEZYFEqoBBgoYYahFmVCmhIQhEpYGZiRRakYZagmqKUKpRYRCiRqAWCggQgIoFKWYqIqRZJJoSRpWIaZJpChamYaWlgKmkVFoKRVCWgGZYJWVlKYWmhZokgJFJWKmolSICFBqBRhVWEQJkJIRVaSQSiRQpUBSUhqGKqUhRRBZqBSmoRoBYKVRlEZaUaqmEIKJQmVoGgQgqVAFlaqJoUmCAEYBUASKplUUJpUqggoKFhZlmmqQKSAkFUZZqFSGUUQlIkVoCJgSFioJGkggJiiVomaJQiooUpkAhaYUkiVGkClYiqkVklhQmgCqggiEGmJWIElWYYaaJKCVigmRImlZWZGhJKQZkQmJikQgEVYgZiRKogCZmGRYGhEIkRaVlWQYIlUomYiVoVhSVhpoKWlFCUQEBBZmFVZgCloWkalAWghGBEFEoSVRYlSaGpQklgEGYYaGCKaYoSBGlIGkVGgmqqaoWaBFmIYKAlJQohRkKkRJoABkYGqKkYIARBaEhaSBiWhASGFWUBmhYplhppJiYBakREhIVKBWpViQWFkFAKpiUalRFCIlamRlVQKZIqQmYFCCUkIZAICGhlZhREGkFGFWhmGWIUJCaRIAYkQqpZKKYECkiCFokKIQhSgiARJkYmGqoAkhFKoBWFgZSRhUkGRaSqJmEIolaplgUBZlRKiUiJgFFpAmKFqGEgYWYkEIUlViighCYlWSAQZpElEVkmpICQppaaAGhVoEooGVaCaVSBSBqBUhkQiRKgVimgQkEIoUCYkaWIGVGIVJQhgKZgiaKgFJiFqIVKiZoVGJpgJgkJKIZmFYhohgQmiBgGUiIkZQJVGmhAIqSWSIoWVEYEkZGYaGWkhpSZgGKYaQolaUoaRloJpJBBhJBUaBFEpgVSRGlFEkEGKRBhkkCKIYFSVoYWVigQipQpiYIKaaaCAVWKllCJFYUqGKmmSJIaGCBhkZRgRUElZpoAJZAhapRkkFlhAYKECUkBkCimASgQlQoSZJJEAgpKhklkpSpIARWkCJSFaglipZliZmBChCAUmqgqGIhVQgomllqoClZgZIVqKUQGVgiRoQlSQoCViFGBQokQQQYpZGoISGoVQZpIZiqkQqBiSYRSWaJqaBmmEFhYCCGkomFWglAUaJFZQJFUKApARWoZJYqpUEpIUhqSlkhZhqmUYGIEIVmigVBCSWVVYlpGlUZqaoZQQESlEJqihAAoKEAmhKRplRhagRWWZoZSAECalpFJQFIaJBVgpIJWmCImRBKKmKRSABElplZpQQqmRSFYYQYSqaaFGIYQmGJWEqhKgEVpYglGAQGJmUFVlZqUgKFFlKFRpqhkooVoVRCIhhBZhoAAWYmQhVmYAUUKqYAJiYlCSQolaZamEBZKGYqpUZUgqIYmYkhaYIiEZUQEgJWWQaGYEIgAWYmYiFhRWUFAWRlkYqpAqmGoGmiZFakaQJJAEIGVqYZiRaAmmESAApWQJoFFSlipQGVYqWZkSYoZQGRJYpJmUJkQGakmYZooAYClkaCYRBJRYlYAJJqpaiooFSGaQkigqqEJVIBgQaVgaFkBZUSJYYhlEQCVqoikkICFmkaVZhUpgpCSaommFhgqJFIRWSoCkEaKpJEUgQUSWpAlgoGJpaZGEUapSQAoIEEppBQRIJYKVooBGEhRZYqahYRaVIUYEACmBUJAYCVSSpkGZhmlZQhYQYRlpEZFgpRAiZqQZkkCCCgZgYkZSkqqhgVWCYVUhJmIqoSAIiGkVJkCgZCEKmVKBUkIKYpBZFCEYQVJaBEaQUIYmolaImaqhGhpmQiKgpGRWkFmoplaIEUBoUaFRYmECFApAhCAhoJIaKQqloCIgGlJVQlhRooqlGqQQqSqQapUJiVgQpZVRaVUlqqYhiAVpoZWSghqgiRZSQmoGlJaUSAogBiKGRFKUUgZmKWCKqWBYUABqRhSZFRiKpoJWkSSiRlJBSZEkEiBGiKWgGIaWRSlhqWkgFgEmREWYaFmKkRCCVCQopSRoWiJAYCBVRkkKWlYFkBmqBCQKgaAokEGEplWilqVhpBKRIJZgmmqUhYFmKQkJighoVohChhklCWUoYahIkpVhqBYCRBpEAoUVKQqhKZAaKmSYYQBUIoFUYESipmRqBCpJmaUYSiEZIiKmlggUkWBCgkKVEkqlESVChKICIZIJGhiqVGhQaoZpEaGgRQQiYICQQAVmqVqmqYahpREhmEmWgKSqJkVWYAZZYkAkUBZCIRYVqoQVRASgqGKIBICpFAUkSFJlhEgREEJiZUFhalZGCJVYBQkJomlJJWUmpiSJkUFhVBSSEgUKAGIJWBVEVhaZFqgaQiaFlphWYaIipgRoWEhpUUIESBkkESilFiBokACEmGVaqlaaIJBiIiKAkmgZIVEFVqGpWImCYloBWEVikhmZZoFaEQKJaVKQoYmCKAWgFVhChKhIiZEqqZZoCgVSgIQCiRSQQoSoplaYmAQCpFWRmgRVCpllWgggpWFhJaSoASlKoKFVkQGomgKqVCWFSkgiKphCEFJZoQGWGQIJUqECkiRJhKRIimZFFACIoagmFlpiJJSZoBWYiRWAYBRliEZoRKJCIVCGFooCYGaplmIgUQKFVZZYoglgkAoWKUlqSmUBiVQEGGqhlhlZoAkmlIJZBIEUJaaKISBgWVAJlQmKFoiEoUWIGqgEUZQmChBQhGKQimkQQaqVlQYomVlYBVAqKhpoFlqqBkRIapAaJCpaRBIRgJkWBakGamgkmQFQQJBgCqiJRmISopAmqGIAmCJAEaCYUmpRCWhYKiloSUiEWJqohUompKkoRkgIoESAqmGiRaBRViWShmGJmWqGgqCRCkEBEJpJiZgUUlYKqBiGilhRGKaYpBqoJqASBGSASAGYalJFEABRaZKalGERiJJmFURgJqKCUUmkiaVlAqlagZFRRChYYpgQmBIWWYmamlBGApGSZFRpoCASSUgCFICompYSQgFEWkKlBkhhCJqgJoBlZEmRqWIERBQREmKZmQKWqhAQmopgFgaQoaJJIUWGEmgkWkWEogaoCKFZliGAmKCUEBWZqhWIQZlYIRiqKipgCEIVJiGggilVaShBgIgVQQFFppqZWqFSSIpVqKKgSZUkqgBUmaVEipCAgZiBIoJZqQmCUgBEFSIlQBKVpVGAEooYQkBGRSpAKAYlCiqJKSSKpRGYJpWhQRJYUFaAgkgZhKKKFCkKpVpVKSWYlWUYpaCJICFBiqValSGZhYplIZaIqBCJBWAWiCkFQRUFSqQAiSVJQBApVqgGKVYgGaVAUqGoEKkRmBpCYBaFEiVakmBFAmKioJJGmWJoUghRmWoBIQSZaBBBiGWSoGKRqGIpCpEhFmmaKKUFqhRAqAhSpkiqCGAAGVUSYWhqSlBmFUEkBJWomJWJqQhhlqAWAUKgEqFFiahgGaZqREVqQWIZqEmiQlYFWCKYCQEmhqQKCUFaEAWmFglJBZWmFlkaJQWopEpJSKAGFIIhEaEUkhEJQqKKhpQYWRVkSpqGJJaigpRgFqoEBCBCmIBmlZBYgKIGgYUkCpikQZBoSqEhmkWqaIRmCFBIBkmgkYJUoYhUoAGlVRGiRphqBFimkkmZhJmAqomYCqVWIhCCSZmSGCAWCpkUIBlFBgUJEEKgUlmaZQRVKFoImkZKFmJhJqWiWmBkSVKBUCSmSlQJZhoCYKJJKiIKYaimWSFqIFiSZIKmEURmSRJWJCGFqJUJigiKAWCWIZZklGQKmURRmgYKqoohZIBZimQiEgQBUSVRCSQYFiIZCGJlUkSYBkkippGmKpKBaWGKkkmBBhmEQRaZBCYiBhZaKlBUEVAZSKKYZEkgQaKhkhBViWUlohpoWiCihEhpZWIaCAZkIiSYAIpBCCYESkBpZpiUhWmIWGBhUKoEVWGAaQqSJFhZVkKZERmISGASVYYSRQhlSiUBalZaaFqUISZJiBiIGqZYhYBElAVCGFCqikKlKiVpQZQqBpWqgBCYZQUZRYqEGiFl"};
    const NARROW = {"quiet":{"40":[4,100,100,100,100,100,100,100,100],"32":[0,51,100,100,100,100,100,100,100],"24":[0,2,84,100,100,100,100,100,100],"16":[0,0,7,51,91,100,100,100,100],"8":[0,0,0,0,2,5,9,13,20]},"turn":{"40":[88,100,100,100,100,100,100,100,100],"32":[14,100,100,100,100,100,100,100,100],"24":[1,52,100,100,100,100,100,100,100],"16":[0,1,14,72,96,100,100,100,100],"8":[0,0,0,1,2,5,12,19,23]},"fresh":{"40":[0,0,0,68,100,100,100,100,100],"32":[0,0,0,38,100,100,100,100,100],"24":[0,0,0,6,70,100,100,100,100],"16":[0,0,0,6,28,90,100,100,100],"8":[0,0,0,0,0,1,3,12,19]}};
    const DEEP = {"plain":{"influence":[0.224,0.213,0.226,0.239,0.243,0.196],"sub":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,18,0,0,0,1,0,0,0,6,0,0,0,0,0,0,0,96,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,42,0,0,0,0,0,0,0,9,0,0,0,0,0,0,0,100],"order":[5,1,0,2,3,4],"heal":{"1":[96,100,100,100,100,100,100],"2":[0,100,100,100,100,100,100],"3":[0,99,100,100,100,100,100],"4":[0,17,100,100,100,100,100],"5":[0,1,48,100,100,100,100]},"new":{"1":[0,16,100,100,100,100,100],"2":[0,7,100,100,100,100,100],"3":[0,3,100,100,100,100,100],"4":[0,2,100,100,100,100,100],"5":[0,0,94,100,100,100,100]}},"drop":{"influence":[0.343,0.156,0.086,0.064,0.045,0.031],"sub":[0,54,37,100,17,100,100,100,0,100,100,100,100,100,100,100,1,100,99,100,100,100,100,100,81,100,100,100,100,100,100,100,0,100,100,100,99,100,100,100,90,100,100,100,100,100,100,100,16,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100]}};
    const SCALER = {"h0":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,2,5,9,18,32,62,121,212,374,634,929,1127,1079,975,1119,1404,1271,582,43,0,0,0,0,0,0,0,0,0,0,0,0],"h300":[0,0,0,0,0,0,0,0,1,1,2,4,6,12,22,37,60,114,190,326,558,824,1188,1484,1543,1434,1215,734,227,18,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"h1100":[0,0,0,0,0,0,0,1,2,4,6,12,24,38,65,118,196,340,580,844,1233,1503,1557,1412,1162,691,197,12,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"full":[0,0,0,0,31,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100],"fp8_none":{"know":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"scale":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"skip":0,"loss":2.07725},"fp8_auto":{"know":[0,0,0,0,29,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100],"scale":[34.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0],"skip":3,"loss":0.00105},"fp16_none":{"know":[0,0,0,0,30,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100],"scale":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],"skip":0,"loss":0.004},"fp16_auto":{"know":[0,0,0,0,29,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100],"scale":[34.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,31.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,32.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,33.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,34.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,35.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0,36.0],"skip":3,"loss":0.00102}};
    const AGAIN = {"0.5":[13,100,100,100,100,100,100],"0.6":[5,100,100,100,100,100,100],"0.7":[0,93,100,100,100,100,100],"0.8":[0,3,72,100,100,100,100],"0.85":[0,0,11,48,84,94,97],"0.9":[0,0,0,1,5,6,6],"0.95":[0,0,0,0,0,0,0]};
    const CURVES = {"full":[0,0,31,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100],"copy_4":[0,0,12,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100],"copy_1":[0,0,0,11,74,100,90,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100],"store_4_near":[0,0,0,0,0,0,1,2,4,6,9,16,26,37,43,50,63,72,78,80,83,87,87,87,88],"store_4_rand":[0,0,12,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100],"grad_4_2_near":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"grad_4_2_rand":[0,0,0,4,25,87,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100,100]};
    // ---- drawing
    const rect = (x, y, w, h, fill, more = {}) => make("rect", { x, y, width: Math.max(0, w), height: Math.max(0, h), fill, ...more }), end = { "text-anchor": "end" }, big = { class: "big" }, T = { ...C, law: C.luck, alone: C.van };
    const axis = (a, b, y) => make("line", { x1: a, x2: b, y1: y, y2: y, class: "axis" }), bar2 = (x, a, b, stroke, more = {}) => make("line", { x1: x, x2: x, y1: a, y2: b, stroke, "stroke-width": 2, ...more });
    const bead = (x, y, fill, r = 5, more = {}) => make("circle", { cx: x, cy: y, r, fill, ...more });
    const board = (el, high, ...tops) => { const root = h("div", "bd"), svg = make("svg", { viewBox: `0 0 700 ${high}` }), say = h("div", "say"); say.setAttribute("aria-live", "polite"); root.append(...tops, svg, say); el.append(root); return [svg, say]; };
    // A histogram of density in a frame [left, right, top, bottom] over [lo, hi], up to height `peak`
    const heap = (svg, vals, [L, R, U, D], lo, hi, bins, peak, fill = T.ask, total = vals.length) => {
      const c = new Float64Array(bins), w = (hi - lo) / bins; let out = 0; for (const v of vals) { const k = Math.floor((v - lo) / w); k >= 0 && k < bins ? c[k]++ : out++; }
      const X = v => L + (R - L) * (v - lo) / (hi - lo), Y = v => D - (D - U) * Math.min(1, v / peak); c.forEach((k, i) => { if (k) svg.append(rect(X(lo + i * w) + .5, Y(k / total / w), (R - L) / bins - 1, D - Y(k / total / w), fill, { "fill-opacity": .55 })); }); svg.append(axis(L, R, D)); return [X, Y, out];
    };
    const ticks = (svg, X, y, list, say = String) => list.forEach(v => svg.append(words(X(v), y, say(v), mid)));
    const curve = (svg, X, Y, f, lo, hi, stroke, more = {}, n = 240) => { const p = []; for (let i = 0; i <= n; i++) { const v = lo + (hi - lo) * i / n; p.push([X(v), Y(f(v))]); } svg.append(line(p, stroke, 2.5, more)); };
    const steps = (list, label, get, set, say = String) => knob(label, 0, list.length - 1, 1, () => list.indexOf(get()), i => set(list[i]), i => say(list[i]));
    const views = {};
    // ---- random numbers and small linear algebra (matrices: {r, c, a} with a Float32Array, row by row)
    const dice = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    const bells = r => () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
    const mat = (r, c, a = new Float32Array(r * c)) => ({ r, c, a });
    const times = (W, x, out = new Float32Array(W.r)) => { const { r, c, a } = W; for (let i = 0, k = 0; i < r; i++) { let s = 0; for (let j = 0; j < c; j++) s += a[k++] * x[j]; out[i] = s; } return out; };
    const mul = (A, B) => { const C = mat(A.r, B.c); for (let i = 0; i < A.r; i++) for (let k = 0; k < A.c; k++) { const v = A.a[i * A.c + k]; if (v) for (let j = 0; j < B.c; j++) C.a[i * B.c + j] += v * B.a[k * B.c + j]; } return C; };
    const flip = A => { const B = mat(A.c, A.r); for (let i = 0; i < A.r; i++) for (let j = 0; j < A.c; j++) B.a[j * A.r + i] = A.a[i * A.c + j]; return B; };
    // Scale column j by f(j)
    const columns = (W, f) => { const B = mat(W.r, W.c, W.a.slice()); for (let i = 0, k = 0; i < W.r; i++) for (let j = 0; j < W.c; j++) B.a[k++] *= f(j); return B; };
    // A random turn: orthonormal columns by Gram and Schmidt
    const TURNS = {};
    const turn = n => TURNS[n] ??= (() => { const z = bells(dice(n)), Q = mat(n, n); for (let i = 0; i < n; i++) { const v = Float64Array.from({ length: n }, z); for (let pass = 0; pass < 2; pass++) for (let k = 0; k < i; k++) { let s = 0; for (let j = 0; j < n; j++) s += v[j] * Q.a[k * n + j]; for (let j = 0; j < n; j++) v[j] -= s * Q.a[k * n + j]; } const l = Math.hypot(...v); for (let j = 0; j < n; j++) Q.a[i * n + j] = v[j] / l; } return Q; })();
    // Inverse of a positive table (Gauss and Jordan)
    const inverse = (H, n) => { const A = Float64Array.from(H), B = new Float64Array(n * n); for (let i = 0; i < n; i++) B[i * n + i] = 1; for (let p = 0; p < n; p++) { const d = 1 / A[p * n + p]; for (let j = 0; j < n; j++) { A[p * n + j] *= d; B[p * n + j] *= d; } for (let i = 0; i < n; i++) if (i !== p) { const f = A[i * n + p]; if (f) for (let j = 0; j < n; j++) { A[i * n + j] -= f * A[p * n + j]; B[i * n + j] -= f * B[p * n + j]; } } } return B; };
    // ---- the tiny language model
    const half = h => { const s = h & 0x8000 ? -1 : 1, e = h >> 10 & 31, f = h & 1023; return e ? s * 2 ** (e - 15) * (1 + f / 1024) : s * 2 ** -14 * f / 1024; };
    const unpack = b64 => { const s = atob(b64), out = new Float32Array(s.length / 2); for (let i = 0; i < out.length; i++) out[i] = half(s.charCodeAt(2 * i) | s.charCodeAt(2 * i + 1) << 8); return out; };
    const PARTS = ["q", "k", "v", "out", "up", "down"], D = 48, HID = 128, HEADS = 4;
    const SHAPE = { q: [D, D], k: [D, D], v: [D, D], out: [D, D], up: [HID, D], down: [D, HID] };
    const load = (flat, V, T) => { let at = 0; const take = (r, c) => mat(r, c, flat.slice(at, at += r * c)), m = { e: take(V, D), p: take(T, D), o: take(V, D), W: [] }; for (let l = 0; l < 2; l++) for (const k of PARTS) m.W.push(take(...SHAPE[k])); return m; };
    // Loud channels, as in big models: input channel j of a matrix is gain[j] times louder, and its weights that much smaller
    const plant = (m, gain, loudKeys) => ({ ...m, gain, loudKeys, W: m.W.map((W, i) => { const part = PARTS[i % 6]; let B = W; if (part !== "out" && part !== "down") B = columns(W, j => 1 / gain[j]); if (part === "k" || part === "q") { B = mat(B.r, B.c, B.a.slice()); for (let r = 0; r < D; r++) { const f = part === "k" ? loudKeys[r] : 1 / loudKeys[r]; for (let j = 0; j < D; j++) B.a[r * D + j] *= f; } } return B; }) });
    const level = x => { let s = 0; for (let i = 0; i < x.length; i++) s += x[i] * x[i]; s = 1 / Math.sqrt(s / x.length + 1e-6); const y = new Float32Array(x.length); for (let i = 0; i < x.length; i++) y[i] = x[i] * s; return y; };
    // One token through the model. `cache` keeps keys and values; `run(i, x)` multiplies by matrix i; `keep(kind, layer, vector)` may round them
    const step = (m, token, cache, run, keep) => {
      const t = cache.n++, h = new Float32Array(D), w = D / HEADS; for (let j = 0; j < D; j++) h[j] = m.e.a[token * D + j] + m.p.a[t * D + j];
      const loud = z => { if (m.gain) for (let j = 0; j < D; j++) z[j] *= m.gain[j]; return z; };
      for (let l = 0; l < 2; l++) {
        const z = loud(level(h)), q = run(6 * l, z), k = keep("k", l, run(6 * l + 1, z)), v = keep("v", l, run(6 * l + 2, z)), K = cache.k[l], V = cache.v[l], a = new Float32Array(D); K.push(k); V.push(v);
        for (let g = 0; g < HEADS; g++) { const s = K.map(u => { let d = 0; for (let j = g * w; j < (g + 1) * w; j++) d += q[j] * u[j]; return d / Math.sqrt(w); }), top = Math.max(...s); let all = 0; for (let i = 0; i < s.length; i++) all += s[i] = Math.exp(s[i] - top); for (let i = 0; i < s.length; i++) { const p = s[i] / all; for (let j = g * w; j < (g + 1) * w; j++) a[j] += p * V[i][j]; } }
        const o = run(6 * l + 3, a); for (let j = 0; j < D; j++) h[j] += o[j]; const u = run(6 * l + 4, loud(level(h))); for (let j = 0; j < HID; j++) if (u[j] < 0) u[j] = 0; const d = run(6 * l + 5, u); for (let j = 0; j < D; j++) h[j] += d[j];
      }
      return times(m.o, keep("end", 0, level(h)));
    };
    const fresh = () => ({ n: 0, k: [[], []], v: [[], []] });
    // Ask for every capital, letter by letter, always taking the likeliest next letter
    const quiz = (m, { run = (i, x) => times(m.W[i], x), keep = (kind, l, v) => v, only } = {}) => DATA.pairs.filter((_, i) => !only || only(i)).map(([a, b]) => { const cache = fresh(); let out, said = ""; for (const c of a + ":") out = step(m, CODE[c], cache, run, keep); while (said.length < 16 && cache.n < DATA.T - 1) { let best = 0; for (let i = 1; i < out.length; i++) if (out[i] > out[best]) best = i; if (best === 0) break; said += DATA.chars[best]; out = step(m, best, cache, run, keep); } return { land: a, right: b, said }; });
    const known = list => list.filter(q => q.said === q.right).length;
    // What enters each matrix on practice questions: the table H of products, loudness per channel, a few samples
    const overhear = m => { const S = m.W.map(W => ({ H: new Float64Array(W.c * W.c), top: new Float32Array(W.c), size: new Float32Array(W.c), n: 0, some: [] })), keys = [0, 1].map(() => ({ lo: new Float32Array(D).fill(1e9), hi: new Float32Array(D).fill(-1e9), some: [] })); quiz(m, { run: (i, x) => { const s = S[i], n = x.length; s.n++; for (let a = 0; a < n; a++) { const v = x[a]; s.top[a] = Math.max(s.top[a], Math.abs(v)); s.size[a] += Math.abs(v); if (v) for (let b = 0; b < n; b++) s.H[a * n + b] += v * x[b]; } if (s.some.length < 40 && s.n % 7 === 0) s.some.push(x.slice()); return times(m.W[i], x); }, keep: (kind, l, v) => { if (kind === "k") { const r = keys[l]; for (let j = 0; j < D; j++) { r.lo[j] = Math.min(r.lo[j], v[j]); r.hi[j] = Math.max(r.hi[j], v[j]); } if (r.some.length < 24) r.some.push(v.slice()); } return v; } }); S.forEach(s => { for (let i = 0; i < s.H.length; i++) s.H[i] /= s.n; for (let j = 0; j < s.size.length; j++) s.size[j] /= s.n; }); return { S, keys }; };
    // ---- rounding. Every method returns a new matrix made of few different numbers
    const top = bits => bits === 1 ? 1 : 2 ** (bits - 1) - 1;
    // Groups of one row: [row, from, to] for every shared scale
    const spans = (W, size) => { const out = []; for (let i = 0; i < W.r; i++) for (let j = 0; j < W.c; j += size) out.push([i, j, Math.min(W.c, j + size)]); return out; };
    const groupSize = (W, per) => per === "row" ? W.c : per === "table" ? W.c : 16;
    const biggest = (W, i, a, b) => { let m = 0; for (let j = a; j < b; j++) m = Math.max(m, Math.abs(W.a[i * W.c + j])); return m; };
    const snap = (v, s, m) => s ? clamp(Math.round(v / s), -m, m) * s : 0;
    const scaleFor = (W, bits, per, cut = 1) => { const m = top(bits), size = groupSize(W, per), whole = per === "table" ? W.a.reduce((a, v) => Math.max(a, Math.abs(v)), 0) : 0; return spans(W, size).map(([i, a, b]) => [i, a, b, cut * (whole || biggest(W, i, a, b)) / m]); };
    const nearest = (W, bits, per, cut = 1) => { const B = mat(W.r, W.c), m = top(bits); for (const [i, a, b, s] of scaleFor(W, bits, per, cut)) for (let j = a; j < b; j++) B.a[i * W.c + j] = snap(W.a[i * W.c + j], s, m); return B; };
    // Pull the outer marks in when that lowers the squared error
    const clipped = (W, bits, per) => { const m = top(bits), B = mat(W.r, W.c), list = scaleFor(W, bits, per), err = (i, a, b, s) => { let e = 0; for (let j = a; j < b; j++) { const v = W.a[i * W.c + j]; e += (v - snap(v, s, m)) ** 2; } return e; }; const cuts = Array.from({ length: 33 }, (_, k) => 1 - k * .025); let shared = 1; if (per === "table") { let best = Infinity; for (const c of cuts) { let e = 0; for (const [i, a, b, s] of list) e += err(i, a, b, s * c); if (e < best) { best = e; shared = c; } } } for (const [i, a, b, s] of list) { let c = shared; if (per !== "table") { let best = Infinity; for (const k of cuts) { const e = err(i, a, b, s * k); if (e < best) { best = e; c = k; } } } for (let j = a; j < b; j++) B.a[i * W.c + j] = snap(W.a[i * W.c + j], s * c, m); } return B; };
    // Mean squared change of the output: sum over rows of e H e
    const outputError = (W, B, H) => { const n = W.c, e = new Float64Array(n); let t = 0; for (let i = 0; i < W.r; i++) { for (let j = 0; j < n; j++) e[j] = B.a[i * n + j] - W.a[i * n + j]; for (let a = 0; a < n; a++) { if (!e[a]) continue; let s = 0; for (let b = 0; b < n; b++) s += H[a * n + b] * e[b]; t += e[a] * s; } } return t; };
    // AWQ: make the weights of loud inputs larger before rounding, and undo it afterwards
    const loudFirst = (W, bits, per, st) => { let best, low = Infinity; for (let k = 0; k <= 10; k++) { const s = Array.from(st.size, v => Math.max(v, 1e-3) ** (k / 10)), B = columns(nearest(columns(W, j => s[j]), bits, per), j => 1 / s[j]), e = outputError(W, B, st.H); if (e < low) { low = e; best = B; } } return best; };
    // GPTQ: round column by column, and let the columns that are still free absorb the error
    const absorb = (W, bits, per, st) => { const n = W.c, m = top(bits), H = Float64Array.from(st.H); let d = 0; for (let i = 0; i < n; i++) d += H[i * n + i] / n; for (let i = 0; i < n; i++) H[i * n + i] += .01 * d; const R = inverse(H, n), A = mat(W.r, n, Float32Array.from(W.a)), size = groupSize(W, per), whole = per === "table" ? scaleFor(W, bits, per)[0][3] : 0, s = new Float64Array(W.r); for (let j = 0; j < n; j++) { const p = R[j * n + j]; if (j % size === 0) for (let i = 0; i < W.r; i++) s[i] = whole || biggest(A, i, j, Math.min(n, j + size)) / m; for (let i = 0; i < W.r; i++) { const v = A.a[i * n + j], q = snap(v, s[i], m), e = (v - q) / p; A.a[i * n + j] = q; for (let k = j + 1; k < n; k++) A.a[i * n + k] -= e * R[j * n + k]; } const row = R.slice(j * n, j * n + n); for (let a = j + 1; a < n; a++) { const f = R[a * n + j] / p; if (f) for (let b = j + 1; b < n; b++) R[a * n + b] -= f * row[b]; } } return A; };
    // AdaRound's goal with a simple search: move one weight up or down a mark while that lowers the output error
    const upOrDown = (W, bits, per, st) => { const n = W.c, m = top(bits), B = nearest(W, bits, per), H = st.H, g = new Float64Array(n); for (const list of Object.values(Object.groupBy(scaleFor(W, bits, per), v => v[0]))) { const i = list[0][0], o = i * n; for (let a = 0; a < n; a++) { let s = 0; for (let b = 0; b < n; b++) s += H[a * n + b] * (B.a[o + b] - W.a[o + b]); g[a] = s; } for (let pass = 0; pass < 6; pass++) { let moved = 0; for (const [, a, b, s] of list) for (let j = a; j < b; j++) { const w = W.a[o + j], now = B.a[o + j], lo = Math.floor(w / s), other = Math.abs(now - lo * s) < s / 2 ? (lo + 1) * s : lo * s, mv = other - now; if (Math.abs(Math.round(other / s)) > m) continue; if (2 * mv * g[j] + mv * mv * H[j * n + j] < -1e-9) { B.a[o + j] = other; for (let k = 0; k < n; k++) g[k] += H[k * n + j] * mv; moved++; } } if (!moved) break; } } return B; };
    // Marks at the quantiles of a bell curve (the idea of NF4), stretched to the largest weight of each group
    const inverseBell = p => { let lo = -6, hi = 6; for (let i = 0; i < 50; i++) { const z = (lo + hi) / 2, t = 1 / (1 + .2316419 * Math.abs(z)), q = Math.exp(-z * z / 2) / 2.5066283 * t * (.31938153 + t * (-.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); (z > 0 ? 1 - q : q) < p ? lo = z : hi = z; } return lo; };
    const bellMarks = bits => { const n = 2 ** bits - 1, v = Array.from({ length: n }, (_, i) => inverseBell((i + .5 + .5 * (1 / n)) / (n + 1 / n))); return v.map(x => x / v[n - 1]); };
    const closest = (marks, v) => { let a = 0, b = marks.length - 1; while (b - a > 1) { const c = a + b >> 1; marks[c] <= v ? a = c : b = c; } return v - marks[a] < marks[b] - v ? marks[a] : marks[b]; };
    const bellRound = (W, bits, per) => { const marks = bellMarks(bits), B = mat(W.r, W.c); for (const [i, a, b, s] of scaleFor(W, bits, per)) { const big = s * top(bits); for (let j = a; j < b; j++) B.a[i * W.c + j] = closest(marks, W.a[i * W.c + j] / big) * big; } return B; };
    // Marks that the weights choose themselves (k-means), one list for the whole matrix
    const learnMarks = (list, count) => { const s = Float32Array.from(list).sort(), n = s.length, P = new Float64Array(n + 1); for (let i = 0; i < n; i++) P[i + 1] = P[i] + s[i]; let c = Array.from({ length: count }, (_, i) => s[Math.floor((i + .5) / count * n)]); for (let t = 0; t < 60; t++) { let a = 0; c = c.map((v, k) => { let b = n; if (k < count - 1) { const mid = (v + c[k + 1]) / 2; let lo = a, hi = n; while (lo < hi) { const q = lo + hi >> 1; s[q] < mid ? lo = q + 1 : hi = q; } b = lo; } const r = b > a ? (P[b] - P[a]) / (b - a) : v; a = b; return r; }); } return c; };
    const ownMarks = (W, bits) => { const marks = learnMarks(W.a, 2 ** bits); return mat(W.r, W.c, W.a.map(v => closest(marks, v))); };
    const WEIGHTS = { "nearest": (W, bits, per) => nearest(W, bits, per), "trimmed": clipped, "bell marks": bellRound, "own marks": ownMarks, "up or down": upOrDown, "loud first": loudFirst, "absorb": absorb };
    // Bits per weight, scales included
    const cost = (bits, per, W) => per === "table" ? bits : bits + 16 / groupSize(W, per);
    // ---- a whole model with rounded weights, activations and cache
    const shrink = (m, st, { w = 16, per = "row", how = "nearest", a = 16, calm = "plain", kv = 16, kvWay = "channel" } = {}) => {
      const jobs = m.W.map((W, i) => {
        const s = st.S[i], n = W.c; let X = W, pre = null, st2 = s, loud = null;
        if (calm === "turn") { const Q = turn(n); X = mul(W, flip(Q)); pre = x => times(Q, x); if (w < 16 && ["absorb", "loud first", "up or down"].includes(how)) { const A = mul(mul(Q, mat(n, n, Float32Array.from(s.H))), flip(Q)); st2 = { H: Float64Array.from(A.a), size: Float32Array.from({ length: n }, (_, j) => Math.sqrt(A.a[j * n + j])) }; } }
        if (calm === "smooth") { const wide = new Float32Array(n); for (let r = 0, k = 0; r < W.r; r++) for (let j = 0; j < n; j++, k++) wide[j] = Math.max(wide[j], Math.abs(W.a[k])); const f = Array.from(s.top, (t, j) => Math.sqrt(Math.max(t, 1e-4) / Math.max(wide[j], 1e-4))); X = columns(W, j => f[j]); pre = x => x.map((v, j) => v / f[j]); const H = Float64Array.from(s.H); for (let p = 0; p < n; p++) for (let q = 0; q < n; q++) H[p * n + q] /= f[p] * f[q]; st2 = { H, size: s.size.map((v, j) => v / f[j]) }; }
        let peak = 0; if (a < 16) { if (calm === "turn") { for (const x of s.some) for (const v of times(turn(n), x)) peak = Math.max(peak, Math.abs(v)); peak *= 1.15; } else if (calm === "smooth") peak = Math.max(...pre(s.top)); else { const t = [...s.top].sort((p, q) => p - q), mid = t[n >> 1]; if (calm === "split") { loud = s.top.map(v => v > 6 * mid ? 1 : 0); peak = Math.max(...s.top.map((v, j) => loud[j] ? 0 : v)); } else peak = t[n - 1]; } }
        return { W: w < 16 ? WEIGHTS[how](X, w, per, st2) : X, pre, loud, scale: peak / top(a) };
      });
      const run = (i, x) => { const j = jobs[i]; if (j.pre) x = j.pre(x); if (a < 16) { const M = top(a); x = x.map((v, k) => j.loud && j.loud[k] ? v : snap(v, j.scale, M)); } return times(j.W, x); };
      const steps = 2 ** kv - 1, grid = (v, lo, hi) => hi > lo ? lo + clamp(Math.round((v - lo) / (hi - lo) * steps), 0, steps) * (hi - lo) / steps : lo;
      const keep = (kind, l, v) => { if (kv > 15 || kind === "end") return v; if (kind === "k" && kvWay === "channel") { const r = st.keys[l]; return v.map((x, j) => grid(x, r.lo[j], r.hi[j])); } const lo = Math.min(...v), hi = Math.max(...v); return v.map(x => grid(x, lo, hi)); };
      return { run, keep, jobs };
    };
    const sizeKB = (m, w, per) => m.W.reduce((s, W) => s + W.a.length * (w > 15 ? 16 : cost(w, per, W)), 0) / 8 / 1024;
    // The model that was trained with -1, 0 and +1 only: two bits per code, one scale per row
    const ternary = () => { const f = unpack(DATA.tf), V = DATA.chars.length, small = (2 * V + DATA.T) * D, bytes = atob(DATA.tc), m = { W: [] }; let at = 0, row = small, k = 0; const take = (r, c) => mat(r, c, f.slice(at, at += r * c)); m.e = take(V, D); m.p = take(DATA.T, D); m.o = take(V, D); for (let l = 0; l < 2; l++) for (const part of PARTS) { const [r, c] = SHAPE[part], W = mat(r, c); for (let i = 0; i < r; i++, row++) for (let j = 0; j < c; j++, k++) W.a[i * c + j] = ((bytes.charCodeAt(k >> 2) >> 2 * (k & 3) & 3) - 1) * f[row]; m.W.push(W); } return m; };
    // ---- GGUF blocks: the bytes of llama.cpp's formats, with its search for scales in a shorter form
    const toHalf = v => { const s = v < 0 || Object.is(v, -0) ? 0x8000 : 0; v = Math.abs(v); if (v < 2 ** -25) return s; let e = Math.max(-14, Math.floor(Math.log2(v))), f = Math.round((v / 2 ** e - 1) * 1024), even = (v / 2 ** e - 1) * 1024; if (Math.abs(even % 1) === .5) f = 2 * Math.round(even / 2); if (e === -14 && v < 2 ** -14) { f = Math.round(v / 2 ** -24); return s | f; } if (f === 1024) { f = 0; e++; } return s | e + 15 << 10 | f; };
    const putHalf = (b, at, v) => { const k = toHalf(v); b[at] = k & 255; b[at + 1] = k >> 8; }, getHalf = (b, at) => half(b[at] | b[at + 1] << 8);
    // Fit x ≈ s·q + m with q = 0 … most: try several rulers, give each its best straight line, keep the best
    const fitLine = (x, w, most) => {
      let lo = Math.min(0, ...x), hi = Math.max(...x), best = { s: 0, m: lo, e: Infinity }; if (hi === lo) return { s: 0, m: lo }; const sw = sum(w), sx = sum(x.map((v, i) => w[i] * v));
      const judge = (s, m, q) => { const e = x.reduce((t, v, i) => t + w[i] * (s * q[i] + m - v) ** 2, 0); if (e < best.e) best = { s, m, e }; };
      for (let k = -1; k <= 20; k++) { const r = (k < 0 ? most : most - 1 + .1 * k) / (hi - lo), q = x.map(v => clamp(Math.round(r * (v - lo)), 0, most)); if (k < 0) { judge(1 / r, lo, q); continue; } let l = 0, l2 = 0, xl = 0; q.forEach((v, i) => { l += w[i] * v; l2 += w[i] * v * v; xl += w[i] * v * x[i]; }); const d = sw * l2 - l * l; if (d <= 0) continue; let s = (sw * xl - sx * l) / d, m = (l2 * sx - l * xl) / d; if (m > 0) { m = 0; s = xl / l2; } judge(s, m, q); }
      return best;
    };
    // Fit x ≈ s·q with q = −n … n−1
    const fitScale = (x, w, n) => { const big = x.reduce((a, v) => Math.abs(v) > Math.abs(a) ? v : a, 0); if (!big) return 0; let best = 0, out = 0; for (let k = -9; k <= 9; k++) { const r = -(n + .1 * k) / big; let a = 0, b = 0; x.forEach((v, i) => { const q = clamp(Math.round(r * v), -n, n - 1); a += w[i] * v * q; b += w[i] * q * q; }); if (b && a * a / b > best) { best = a * a / b; out = a / b; } } return out; };
    const importance = (x, im) => { const s2 = 2 * mean(x.map(v => v * v)); return x.map((v, i) => (im ? im[i] : 1) * Math.sqrt(s2 + v * v)); };
    // Every format turns 256 weights into bytes, and bytes into 256 weights
    const lineFormat = (bits, size, scaleBits) => { const n = 256 / size, most = 2 ** bits - 1, cap = 2 ** scaleBits - 1, at4 = { 2: [0, 16, 80, 82], 4: [16, 4, 0, 2] }[bits], [qs, sc, dAt, mAt] = at4, all = bits === 2 ? 84 : 144;
      const scales = b => Array.from({ length: n }, (_, j) => bits === 2 ? [b[j] & 15, b[j] >> 4] : j < 4 ? [b[sc + j] & 63, b[sc + j + 4] & 63] : [b[sc + j + 4] & 15 | b[sc + j - 4] >> 6 << 4, b[sc + j + 4] >> 4 | b[sc + j] >> 6 << 4]);
      const spot = i => bits === 2 ? [sc + (i >> 7) * 32 + (i & 31), 2 * (i >> 5 & 3)] : [qs + (i >> 6) * 32 + (i & 31), 4 * (i >> 5 & 1)];
      const read = b => { const S = scales(b), d = getHalf(b, dAt), m = getHalf(b, mAt); return { d, m, S, q: Array.from({ length: 256 }, (_, i) => { const [a, sh] = spot(i); return b[a] >> sh & most; }) }; };
      return { size, bytes: all, parts: bits === 2 ? [["16 scales + offsets, 4 bits each", 16], ["256 weights, 2 bits each", 64], ["2 master scales", 4]] : [["2 master scales", 4], ["8 scales + offsets, 6 bits each", 12], ["256 weights, 4 bits each", 128]], read,
        pack: (x, im) => { const b = new Uint8Array(all), w = importance(x, im), f = Array.from({ length: n }, (_, j) => fitLine(x.slice(j * size, j * size + size), w.slice(j * size, j * size + size), most)), ds = Math.max(...f.map(v => v.s)) / cap, dm = Math.max(...f.map(v => -v.m)) / cap; putHalf(b, dAt, ds); putHalf(b, mAt, dm);
          f.forEach((v, j) => { const s = ds ? clamp(Math.round(v.s / ds), 0, cap) : 0, m = dm ? clamp(Math.round(-v.m / dm), 0, cap) : 0; if (bits === 2) b[j] = s | m << 4; else if (j < 4) { b[sc + j] |= s; b[sc + j + 4] |= m; } else { b[sc + j + 4] = s & 15 | (m & 15) << 4; b[sc + j - 4] |= s >> 4 << 6; b[sc + j] |= m >> 4 << 6; } });
          const r = read(b); x.forEach((v, i) => { const [s, m] = r.S[Math.floor(i / size)], d = r.d * s, q = d ? clamp(Math.round((v + r.m * m) / d), 0, most) : 0, [a, sh] = spot(i); b[a] |= q << sh; }); return b; },
        open: b => { const r = read(b); return r.q.map((q, i) => { const [s, m] = r.S[Math.floor(i / size)]; return r.d * s * q - r.m * m; }); },
        tell: (b, i) => { const r = read(b), j = Math.floor(i / size), [s, m] = r.S[j]; return `${num(r.d, 5)} × ${s} × ${r.q[i]} − ${num(r.m, 5)} × ${m}`; }, why: "master scale × small scale × number − master offset × small offset" }; };
    const simple = bits => { const one = bits === 4 ? 18 : 34; return { size: 32, bytes: 8 * one, parts: [["8 scales, 16 bits each", 16], [`256 weights, ${bits} bits each`, 32 * bits]],
      pack: x => { const b = new Uint8Array(8 * one); for (let g = 0; g < 8; g++) { const y = x.slice(32 * g, 32 * g + 32), big = y.reduce((a, v) => Math.abs(v) > Math.abs(a) ? v : a, 0), d = bits === 4 ? big / -8 : Math.abs(big) / 127, r = d ? 1 / d : 0; putHalf(b, g * one, d); y.forEach((v, i) => { if (bits === 8) b[g * one + 2 + i] = Math.sign(v) * Math.floor(Math.abs(v * r) + .5) & 255; else b[g * one + 2 + (i & 15)] |= Math.min(15, Math.trunc(v * r + 8.5)) << (i > 15 ? 4 : 0); }); } return b; },
      num: (b, i) => { const a = (i >> 5) * one + 2, k = i & 31; return bits === 8 ? b[a + k] << 24 >> 24 : (b[a + (k & 15)] >> (k > 15 ? 4 : 0) & 15) - 8; }, open(b) { return Array.from({ length: 256 }, (_, i) => getHalf(b, (i >> 5) * one) * this.num(b, i)); }, tell(b, i) { return `${num(getHalf(b, (i >> 5) * one), 5)} × ${String(this.num(b, i)).replace("-", "−")}`; }, why: "scale × number" }; };
    const six = { size: 16, bytes: 210, parts: [["256 weights, 6 bits each", 192], ["16 scales, 8 bits each", 16], ["master scale", 2]],
      pack: (x, im) => { const b = new Uint8Array(210), w = im ? importance(x, im) : x.map(v => v * v), f = Array.from({ length: 16 }, (_, j) => fitScale(x.slice(16 * j, 16 * j + 16), w.slice(16 * j, 16 * j + 16), 32)), big = f.reduce((a, v) => Math.abs(v) > Math.abs(a) ? v : a, 0); if (!big) return b; putHalf(b, 208, big / -128); const d = getHalf(b, 208); f.forEach((v, j) => { b[192 + j] = clamp(Math.round(v * -128 / big), -128, 127) & 255; }); x.forEach((v, i) => { const s = d * (b[192 + (i >> 4)] << 24 >> 24), q = (s ? clamp(Math.round(v / s), -32, 31) : 0) + 32, h = i >> 7, p = i >> 5 & 3, l = i & 31; b[64 * h + 32 * (p & 1) + l] |= (q & 15) << (p > 1 ? 4 : 0); b[128 + 32 * h + l] |= q >> 4 << 2 * p; }); return b; },
      num: (b, i) => { const h = i >> 7, p = i >> 5 & 3, l = i & 31; return (b[64 * h + 32 * (p & 1) + l] >> (p > 1 ? 4 : 0) & 15 | (b[128 + 32 * h + l] >> 2 * p & 3) << 4) - 32; }, open(b) { const d = getHalf(b, 208); return Array.from({ length: 256 }, (_, i) => d * (b[192 + (i >> 4)] << 24 >> 24) * this.num(b, i)); }, tell(b, i) { const m = v => String(v).replace("-", "−"); return `${num(getHalf(b, 208), 5)} × ${m(b[192 + (i >> 4)] << 24 >> 24)} × ${m(this.num(b, i))}`; }, why: "master scale × small scale × number" };
    const num = (v, d = 3) => v.toFixed(d).replace("-", "−");
    const FORMATS = { Q8_0: simple(8), Q6_K: six, Q4_K: lineFormat(4, 32, 6), Q4_0: simple(4), Q2_K: lineFormat(2, 16, 4) };
    // A matrix as one long row of blocks. `im` is the average squared input of each column
    const asBlocks = (W, kind, im) => { const F = FORMATS[kind], B = mat(W.r, W.c); for (let a = 0; a < W.a.length; a += 256) { const x = Array.from(W.a.slice(a, a + 256)), v = im ? x.map((_, i) => im[(a + i) % W.c] + 1e-9) : null; B.a.set(F.open(F.pack(x, v)), a); } return B; };
    // ---- a whole GGUF file, with a note for every field
    const TYPES = { U32: 4, TEXT: 8, LIST: 9 };
    const buildFile = m => {
      const out = [], marks = [], u8 = (...v) => out.push(...v), u32 = v => u8(v & 255, v >> 8 & 255, v >> 16 & 255, v >>> 24), u64 = v => { u32(v); u32(0); }, text = s => { const b = new TextEncoder().encode(s); u64(b.length); u8(...b); }, mark = (part, name, tell, f) => { const a = out.length; f(); marks.push({ part, name, tell, a, b: out.length }); };
      const keys = [["general.architecture", "capitals"], ["general.name", "Tiny Capitals"], ["capitals.block_count", 2], ["capitals.context_length", DATA.T], ["capitals.embedding_length", D], ["capitals.feed_forward_length", HID], ["capitals.attention.head_count", HEADS], ["tokenizer.ggml.tokens", [...DATA.chars]]];
      const label = { q: "attn_q", k: "attn_k", v: "attn_v", out: "attn_output", up: "ffn_up", down: "ffn_down" }, tensors = [["token_embd.weight", m.e], ["position_embd.weight", m.p], ["output.weight", m.o], ...m.W.map((W, i) => [`blk.${Math.floor(i / 6)}.${label[PARTS[i % 6]]}.weight`, W])].map(([name, W]) => ({ name, W, packed: W.c % 32 === 0 }));
      let at = 0; for (const t of tensors) { if (t.packed) { const a = W4(t.W); t.data = a; } else { t.data = new Uint8Array(2 * t.W.a.length); t.W.a.forEach((v, i) => putHalf(t.data, 2 * i, v)); } t.at = at; at = Math.ceil((at + t.data.length) / 32) * 32; }
      mark("header", "magic", "Every GGUF file starts with these four letters.", () => u8(71, 71, 85, 70)); mark("header", "version", "Version 3 of the format.", () => u32(3)); mark("header", "tables", `${tensors.length} tables of weights follow.`, () => u64(tensors.length)); mark("header", "settings", `${keys.length} settings follow.`, () => u64(keys.length));
      for (const [k, v] of keys) mark("settings", k, `${k} = ${Array.isArray(v) ? `a list of ${v.length} characters, the model's vocabulary` : typeof v === "string" ? `“${v}”` : v}. Stored as: name, type, value.`, () => { text(k); if (Array.isArray(v)) { u32(TYPES.LIST); u32(TYPES.TEXT); u64(v.length); v.forEach(text); } else if (typeof v === "string") { u32(TYPES.TEXT); text(v); } else { u32(TYPES.U32); u32(v); } });
      for (const t of tensors) mark("tables", t.name, `${t.name}: ${t.W.r} rows of ${t.W.c}, format ${t.packed ? "Q4_0" : "F16"}, starts ${t.at} bytes into the weights.`, () => { text(t.name); u32(2); u64(t.W.c); u64(t.W.r); u32(t.packed ? 2 : 1); u64(t.at); });
      const pad = (32 - out.length % 32) % 32; if (pad) mark("padding", "padding", `${pad} empty bytes, so that the weights start at a multiple of 32.`, () => u8(...new Array(pad).fill(0)));
      const start = out.length, file = new Uint8Array(start + at); file.set(out); for (const t of tensors) { file.set(t.data, start + t.at); marks.push({ part: "weights", name: t.name, tell: t.packed ? `${t.name} in Q4_0: a 2-byte scale, then 16 bytes with 32 weights, and so on.` : `${t.name} in F16: 2 bytes per weight. Its rows have ${t.W.c} weights, which can't be cut into blocks of 32, so it stays at 16 bits.`, a: start + t.at, b: start + t.at + t.data.length }); }
      return { file, marks, tensors };
    };
    const W4 = W => { const n = W.a.length / 32, b = new Uint8Array(18 * n); for (let g = 0; g < n; g += 8) { const x = new Array(256).fill(0); for (let i = 0; i < 256 && g * 32 + i < W.a.length; i++) x[i] = W.a[g * 32 + i]; b.set(FORMATS.Q4_0.pack(x).slice(0, Math.min(8, n - g) * 18), g * 18); } return b; };
    // ---- pruning: set weights to 0. `part` is the share to remove
    const PATTERNS = { "anywhere": "any weight of a table may go", "2 of every 4": "exactly 2 of 4 neighbours go", "whole inputs": "all weights of an input channel go together" };
    const lowest = (score, count, free = null) => { const ix = Array.from(score.keys()).sort((a, b) => score[a] - score[b]), out = new Uint8Array(score.length); for (let i = 0; i < count; i++) out[ix[i]] = 1; return out; };
    const cutMask = (score, W, part, pattern) => { const n = W.c; if (pattern === "anywhere") return lowest(score, Math.round(part * score.length)); const out = new Uint8Array(score.length);
      if (pattern === "2 of every 4") { for (let i = 0; i < score.length; i += 4) { const ix = [0, 1, 2, 3].sort((a, b) => score[i + a] - score[i + b]); out[i + ix[0]] = out[i + ix[1]] = 1; } return out; }
      const col = new Float64Array(n); score.forEach((v, i) => { col[i % n] += v; }); const gone = lowest(col, Math.round(part * n)); return out.map((_, i) => gone[i % n]); };
    // small first: the size of the weight. Loud first (Wanda): size times loudness of its input
    const sizes = W => Float64Array.from(W.a, v => v * v), louds = (W, st) => Float64Array.from(W.a, (v, i) => v * v * st.H[(i % W.c) * W.c + i % W.c]);
    const zeroed = (W, gone) => mat(W.r, W.c, W.a.map((v, i) => gone[i] ? 0 : v));
    // SparseGPT's idea: go through the columns, remove the cheapest weights, let free weights make up for them
    const mend = (W, part, pattern, st) => {
      const n = W.c, H = Float64Array.from(st.H); let d = 0; for (let i = 0; i < n; i++) d += H[i * n + i] / n; for (let i = 0; i < n; i++) H[i * n + i] += .01 * d; const R = inverse(H, n), A = mat(W.r, n, Float32Array.from(W.a));
      const block = pattern === "2 of every 4" ? 4 : pattern === "anywhere" ? 16 : n; let gone = new Uint8Array(W.a.length); const all = pattern === "whole inputs" ? cutMask(louds(W, st), W, part, pattern) : null;
      for (let j = 0; j < n; j++) { if (all) gone = all; else if (j % block === 0) { const to = Math.min(n, j + block), s = [], ix = []; for (let i = 0; i < W.r; i++) for (let k = j; k < to; k++) { s.push(A.a[i * n + k] ** 2 / R[k * n + k]); ix.push(i * n + k); } const m = pattern === "anywhere" ? lowest(s, Math.round(part * s.length)) : cutMask(s, { c: 4 }, part, pattern); m.forEach((v, t) => { gone[ix[t]] = v; }); }
        const p = R[j * n + j]; for (let i = 0; i < W.r; i++) if (gone[i * n + j]) { const e = A.a[i * n + j] / p; A.a[i * n + j] = 0; for (let k = j + 1; k < n; k++) A.a[i * n + k] -= e * R[j * n + k]; }
        const row = R.slice(j * n, j * n + n); for (let a = j + 1; a < n; a++) { const f = R[a * n + j] / p; if (f) for (let b = j + 1; b < n; b++) R[a * n + b] -= f * row[b]; } }
      return A; };
    const CUTS = { "small weights": (W, p, t) => zeroed(W, cutMask(sizes(W), W, p, t)), "quiet weights": (W, p, t, st) => zeroed(W, cutMask(louds(W, st), W, p, t)), "remove and mend": mend };
    // Bits per original weight: a map of 1 bit says where the survivors are (whole inputs need almost none)
    const cutCost = (part, pattern, bits) => pattern === "whole inputs" ? (1 - part) * bits : pattern === "anywhere" ? 1 + (1 - part) * bits : .75 + .5 * bits;
    // ---- whole heads and hidden units. W reads x; the inputs in `gone` disappear, and the rest may take over their work
    const slim = (W, gone, st, mend) => {
      const n = W.c, stay = [...gone.keys()].filter(j => !gone[j]), B = mat(W.r, n), m = stay.length; if (!m) return B; for (let i = 0; i < W.r; i++) for (const j of stay) B.a[i * n + j] = W.a[i * n + j]; if (!mend || m === n) return B;
      const K = new Float64Array(m * m); let d = 0; for (let a = 0; a < n; a++) d += st.H[a * n + a] / n; stay.forEach((p, a) => stay.forEach((q, b) => { K[a * m + b] = st.H[p * n + q] + (a === b ? .01 * d : 0); })); const R = inverse(K, m), lost = [...gone.keys()].filter(j => gone[j]);
      const G = mat(lost.length, m); lost.forEach((g, a) => { for (let b = 0; b < m; b++) { let s = 0; for (let c = 0; c < m; c++) s += st.H[g * n + stay[c]] * R[c * m + b]; G.a[a * m + b] = s; } });
      for (let i = 0; i < W.r; i++) lost.forEach((g, a) => { const w = W.a[i * n + g]; if (w) for (let b = 0; b < m; b++) B.a[i * n + stay[b]] += w * G.a[a * m + b]; }); return B; };
    // How much of a table's output comes from input j, if the others stay: size of its column times loudness
    const weightOf = (W, st) => { const s = new Float64Array(W.c); W.a.forEach((v, i) => { s[i % W.c] += v * v; }); return s.map((v, j) => v * st.H[j * W.c + j]); };
    const headGone = off => Uint8Array.from({ length: D }, (_, j) => off.has(Math.floor(j / (D / HEADS))) ? 1 : 0);
    const trim = (m, st, heads, share, mend) => ({ ...m, W: m.W.map((W, i) => { const l = Math.floor(i / 6), k = PARTS[i % 6]; return k === "out" && heads[l].size ? slim(W, headGone(heads[l]), st.S[i], mend) : k === "down" && share ? slim(W, lowest(weightOf(W, st.S[i]), Math.round(share * HID)), st.S[i], mend) : W; }) });
    const trimSize = (heads, share) => [0, 1].reduce((s, l) => s + (HEADS - heads[l].size) * 4 * D * D / HEADS + (HID - Math.round(share * HID)) * 2 * D, 0);
    // ---- narrowing the signal: a channel of the stream leaves every table that reads or writes it
    const readers = i => ["q", "k", "v", "up"].includes(PARTS[i % 6]);
    // What the output table reads, and the average over all places where the stream is read
    const streamOf = (m, st) => { const E = new Float64Array(D * D); let n = 0; quiz(m, { keep: (kind, l, v) => { if (kind === "end") { n++; for (let a = 0; a < D; a++) for (let b = 0; b < D; b++) E[a * D + b] += v[a] * v[b]; } return v; } }); for (let i = 0; i < E.length; i++) E[i] /= n; const all = E.map((v, i) => (v + st.S[0].H[i] + st.S[4].H[i] + st.S[6].H[i] + st.S[10].H[i]) / 5); return { end: E, all }; };
    // Main directions of a symmetric table: Jacobi's turns. Returns rows sorted by energy
    const mainDirections = (H, n) => { const A = Float64Array.from(H), Q = mat(n, n, new Float64Array(n * n)); for (let i = 0; i < n; i++) Q.a[i * n + i] = 1;
      for (let pass = 0; pass < 12; pass++) { let off = 0; for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) { const x = A[p * n + q]; off += x * x; if (Math.abs(x) < 1e-12) continue; const g = (A[q * n + q] - A[p * n + p]) / (2 * x), t = (g < 0 ? -1 : 1) / (Math.abs(g) + Math.sqrt(g * g + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c; for (let k = 0; k < n; k++) { const a = A[k * n + p], b = A[k * n + q]; A[k * n + p] = c * a - s * b; A[k * n + q] = s * a + c * b; } for (let k = 0; k < n; k++) { const a = A[p * n + k], b = A[q * n + k]; A[p * n + k] = c * a - s * b; A[q * n + k] = s * a + c * b; const u = Q.a[p * n + k], v = Q.a[q * n + k]; Q.a[p * n + k] = c * u - s * v; Q.a[q * n + k] = s * u + c * v; } } if (off < 1e-18) break; }
      const ix = Array.from({ length: n }, (_, i) => i).sort((a, b) => A[b * n + b] - A[a * n + a]), R = mat(n, n); ix.forEach((i, r) => { for (let k = 0; k < n; k++) R.a[r * n + k] = Q.a[i * n + k]; }); return { Q: R, energy: ix.map(i => A[i * n + i]) }; };
    const turned = (m, Q) => { const back = flip(Q), read = W => mul(W, back); return { ...m, e: read(m.e), p: read(m.p), o: read(m.o), W: m.W.map((W, i) => readers(i) ? read(W) : PARTS[i % 6] === "out" || PARTS[i % 6] === "down" ? mul(Q, W) : W) }; };
    // gone[j] = 1: channel j leaves. With `mend`, the tables that read the stream are refitted
    const narrow = (m, gone, st, end, mend) => { const cols = W => mat(W.r, D, W.a.map((v, i) => gone[i % D] ? 0 : v)), rows = W => mat(W.r, W.c, W.a.map((v, i) => gone[Math.floor(i / W.c)] ? 0 : v)); return { ...m, e: cols(m.e), p: cols(m.p), o: mend ? slim(m.o, gone, { H: end }, true) : cols(m.o), W: m.W.map((W, i) => readers(i) ? mend ? slim(W, gone, st.S[i], true) : cols(W) : rows(W)) }; };
    // ---- shared by all pictures of the page: the model, and what it hears
    const CODE = Object.fromEntries([...DATA.chars].map((c, i) => [c, i])), SHOP = globalThis.__tinyCapitals ??= {};
    const lazy = (name, f) => SHOP[name] ??= f();
    const plain = () => lazy("plain", () => load(unpack(DATA.w), DATA.chars.length, DATA.T)), heard = () => lazy("heard", () => overhear(plain()));
    const loudModel = () => lazy("loud", () => { const g = new Float32Array(D).fill(1), k = new Float32Array(D).fill(1); g[7] = 25; g[30] = 12; k[5] = 10; k[17] = 6; k[40] = 8; return plant(plain(), g, k); }), loudHeard = () => lazy("loudHeard", () => overhear(loudModel()));
    const MEMO = SHOP.memo ??= {}, ask = (loud, o) => MEMO[JSON.stringify([loud, o])] ??= (() => { const m = loud ? loudModel() : plain(); return quiz(m, shrink(m, loud ? loudHeard() : heard(), o)); })();
    // Show a note, let the page breathe, then work
    const soon = (say, work) => { let id = 0; return () => { const me = ++id; say.textContent = "Asking the model for 100 capitals …"; setTimeout(() => { if (me === id) work(); }, 30); }; };
    const name = s => s.replace(/(^|[ -])[a-z]/g, c => c.toUpperCase());
    // A board of 100 answers; click one to read it
    const answers = (svg, list, x0, y0, w, hgt, cols, tell) => list.forEach((q, i) => { const ok = q.said === q.right, G = make("g", { "aria-label": `${q.land}: ${q.said || "nothing"}, ${ok ? "right" : "wrong"}` }), x = x0 + (i % cols) * w, y = y0 + Math.floor(i / cols) * hgt; G.append(rect(x, y, w - 2, hgt - 2, ok ? T.good : T.bad, { "fill-opacity": ok ? .25 : .45, rx: 3 })); if (w > 30) G.append(words(x + 3, y + hgt / 2 + 3, (q.said || "–").slice(0, w < 50 ? 4 : 10), { style: "font-size:10px" })); press(G, () => tell(`${name(q.land)}? The model says “${name(q.said) || "nothing"}”. ${ok ? "Right." : `Right would be ${name(q.right)}.`}`)); svg.append(G); });
    const slips = list => list.filter(q => q.said !== q.right).slice(0, 3).map(q => `${name(q.land)} → “${name(q.said) || "nothing"}”`).join(", ");
    const shade = (v, top) => [v > 0 ? T.ask : T.alone, clamp(Math.abs(v) / top, .03, 1)];
    // 1. A ruler with few marks
    const RULERS = { "even": b => { const m = top(b); return Array.from({ length: 2 * m + 1 }, (_, i) => (i - m) / m); }, "bell (NF4)": bellMarks, "tiny floats (FP4)": () => { const p = [0, .5, 1, 1.5, 2, 3, 4, 6].map(v => v / 6); return [...p.slice(1).map(v => -v).reverse(), ...p]; }, "chosen by the weights": null };
    views.ruler = ({ el }) => {
      let kind = "even", bits = 3, edge = 1, odd = false; const w = Array.from(plain().W[1].a).filter((_, i) => i % 16 === 0), most = Math.max(...w.map(Math.abs)), R = 1.35 * most;
      const [bar, set] = pick(Object.keys(RULERS), v => { kind = v; if (v[0] === "t") bits = 4; draw(); }); bar.prepend(h("span", "", "marks:")); const [r1, s1] = knob("bits per weight", 2, 6, 1, () => bits, v => { bits = v; if (v !== 4 && kind[0] === "t") kind = "even"; draw(); }), b1 = button("make one weight 3 times larger", () => { odd = !odd; edge = 1; draw(); }), [svg, say] = board(el, 236, bar, box(r1, b1));
      const back = make("g"), grip = make("rect", { width: 12, height: 40, rx: 4, fill: T.law, class: "handle", tabindex: 0, role: "slider", "aria-label": "outermost mark", "aria-valuemin": .1, "aria-valuemax": 1 }); svg.append(back, grip); svg.style.userSelect = "none"; const X = v => 350 + 330 * v / (odd ? 3.1 * most : R), put = v => { edge = clamp(v, .1, 1); draw(); }; follow(svg, grip, x => put((x - 350) / 330 * (odd ? 3.1 * most : R) / (odd ? 3 * most : most))); arrows(grip, (a, b) => put(edge + .025 * (a + b)));
      function draw() {
        set(kind); s1(); b1.setAttribute("aria-pressed", odd); back.replaceChildren(); const v = odd ? [...w, 3 * most] : w, M = Math.max(...v.map(Math.abs)), E = edge * M, own = kind[0] === "c", marks = own ? learnMarks(v, 2 ** bits).sort((a, b) => a - b) : RULERS[kind](bits).map(t => t * E); let round = 0, cut = 0; const used = new Set();
        v.forEach((x, i) => { const q = closest(marks, x), out = !own && Math.abs(x) > E, e = (x - q) ** 2; out ? cut += e : round += e; used.add(q); back.append(line([[X(x), 92], [X(q), 142]], out ? T.bad : T.alone, 1, { "stroke-opacity": .45 }), bead(X(x), 88 - (i * 7 % 40), T.ask, 2.6, { "fill-opacity": .75 })); });
        marks.forEach(m => back.append(make("line", { x1: X(m), x2: X(m), y1: 142, y2: 168, stroke: T.law, "stroke-width": marks.length > 32 ? 1 : 2.5, "stroke-opacity": used.has(m) ? 1 : .35 }))); back.append(words(10, 16, `${v.length} weights of the model (blue) move to the nearest mark (purple)`, big), axis(15, 685, 168)); const S = v.reduce((a, x) => a + x * x, 0), tot = (round + cut) / S, full = 620 * Math.min(1, Math.sqrt(tot)) / Math.max(tot, 1e-12);
        back.append(words(15, 200, "error"), rect(60, 190, full * round / S, 13, T.alone, { "fill-opacity": .8 }), rect(60 + full * round / S, 190, full * cut / S, 13, T.bad)); back.append(words(60, 222, "orange: rounding, red: cut off at the last mark")); grip.style.display = own ? "none" : ""; grip.setAttribute("x", X(E) - 6); grip.setAttribute("y", 135); grip.setAttribute("aria-valuenow", edge.toFixed(2));
        say.textContent = `${marks.length} marks, ${used.size} in use. Error: ${(100 * tot).toFixed(tot < .01 ? 2 : 1)}% of the weights' energy. ` + (own ? "These marks sit where the weights are crowded (k-means). The price: a list of numbers to look up." : odd && edge > .9 ? "One large weight stretches the ruler, and almost all others share a few marks." : cut > round ? "Cut off too much: the large weights lose more than the small ones gain." : edge > .97 ? "Drag the purple handle inwards: a shorter ruler has finer steps." : "Shorter steps, but the largest weights are cut.");
      }
      draw();
    };
    // 2. Ask the real model
    views.quiz = ({ el }) => {
      let bits = 4, per = "table"; const [bar, set] = pick(["table", "row", "16 weights"], v => { per = v; draw(); }); bar.prepend(h("span", "", "one scale per")); const [r1, s1] = steps([2, 3, 4, 5, 6, 8, 16], "bits per weight", () => bits, v => { bits = v; draw(); }), [svg, say] = board(el, 246, bar, box(r1)), note = h("div", "say"); note.textContent = "Click an answer to read it."; svg.after(note);
      const work = soon(say, () => { const q = ask(false, { w: bits, per: per[0] === "1" ? "16" : per }), k = known(q), kb = sizeKB(plain(), bits, per[0] === "1" ? "16" : per); svg.replaceChildren(words(6, 14, `${k} of 100 capitals right, weights: ${kb.toFixed(1)} KB instead of 84`, big)); answers(svg, q, 6, 24, 69, 22, 10, t => { note.textContent = t; }); say.textContent = (k < 100 ? `It now says ${slips(q)}. ` : "Nothing is lost. ") + (bits === 16 ? "This is the original." : k === 100 ? "Use fewer bits." : k > 80 ? "The mistakes look like real words. Nothing warns you." : k > 0 ? "Many small errors add up." : "All knowledge is gone."); });
      function draw() { set(per); s1(); work(); } draw();
    };
    // 3. Two weights whose errors can cancel
    views.cancel = ({ el }) => {
      let w = [.4, .42], rho = .75; const [r1, s1] = knob("how alike both inputs are", -.9, .9, .05, () => rho, v => { rho = v; draw(); }, v => v.toFixed(2)), [svg, say] = board(el, 300, box(r1)), back = make("g"), grip = bead(0, 0, T.ask, 10, { class: "handle", tabindex: 0, role: "slider", "aria-label": "the two weights" }); svg.append(back, grip); svg.style.userSelect = "none"; const S = 130, X = v => 75 + S * v, Y = v => 225 - S * v, put = (a, b) => { w = [clamp(a, -.3, 1.45), clamp(b, -.3, 1.45)]; draw(); }; follow(svg, grip, (x, y) => put((x - 75) / S, (225 - y) / S)); arrows(grip, (a, b) => put(w[0] + .05 * a, w[1] + .05 * b));
      const E = (a, b) => a * a + b * b + 2 * rho * a * b;
      function draw() {
        s1(); back.replaceChildren(); const L = Math.cos(Math.PI / 4), g = [0, 1]; back.append(words(10, 14, "weight 1 →, weight 2 ↑", big)); [.1, .3, .6].forEach(e => { const P = []; for (let i = 0; i <= 80; i++) { const t = 2 * Math.PI * i / 80, u = Math.sqrt(e / (1 + rho)) * Math.cos(t), v = Math.sqrt(e / (1 - rho)) * Math.sin(t), a = w[0] + L * (u - v), b = w[1] + L * (u + v); P.push([clamp(X(a), 2, 330), clamp(Y(b), 20, 296)]); } back.append(line(P, T.grey, 1.3, { "stroke-dasharray": "4 4" })); });
        const near = w.map(v => clamp(Math.round(v), 0, 1)), all = g.flatMap(a => g.map(b => [a, b, E(a - w[0], b - w[1])])), best = all.reduce((a, b) => a[2] < b[2] ? a : b), e1 = near[0] - w[0], moved = w[1] - rho * e1, next = clamp(Math.round(moved), 0, 1), eN = E(near[0] - w[0], near[1] - w[1]), eG = E(e1, next - w[1]);
        all.forEach(([a, b]) => back.append(rect(X(a) - 7, Y(b) - 7, 14, 14, T.law, { "fill-opacity": .85, rx: 2 }))); back.append(line([[X(w[0]), Y(w[1])], [X(near[0]), Y(near[1])]], T.alone, 3), line([[X(w[0]), Y(w[1])], [X(near[0]), Y(moved)], [X(near[0]), Y(next)]], T.good, 3, { "stroke-dasharray": "7 4" }), bead(X(near[0]), Y(moved), T.good, 5)); grip.setAttribute("cx", X(w[0])); grip.setAttribute("cy", Y(w[1]));
        back.append(words(385, 14, "average squared error of the output", big)); const tall = Math.max(eN, eG, best[2], .05); [["each to its nearest mark", eN, T.alone, near], ["round 1, correct 2, round 2", eG, T.good, [near[0], next]], ["best of all corners", best[2], T.law, best]].forEach(([t, v, c, p], i) => back.append(words(385, 50 + 62 * i, `${t}: (${p[0]}, ${p[1]})`), rect(385, 57 + 62 * i, 230 * v / tall, 18, c, { "fill-opacity": .8 }), words(392 + 230 * v / tall, 71 + 62 * i, v.toFixed(2), big))); back.append(words(385, 240, "Dashed rings: equal error."), words(385, 258, "Long direction: errors that cancel."));
        say.textContent = `The model only notices error 1 × input 1 + error 2 × input 2. ` + (eG < eN - 1e-6 ? "Rounding one up and one down lets the errors cancel, although one weight moves farther." : eG > best[2] + 1e-6 ? "Here the quick way misses the best corner. It usually helps, but not always." : Math.abs(rho) < .1 ? "Unrelated inputs: nothing can cancel, so nearest is best." : "Here the nearest marks are also the best ones. Drag the blue dot.");
      }
      draw();
    };
    // 3b. Every method for weights, on the real model
    const KNOWN_AS = { "nearest": "Plain rounding.", "trimmed": "Search the best last mark for every scale: fewer large weights, finer steps.", "bell marks": "NF4's idea: marks are dense near 0, where a bell curve has most weights.", "own marks": "One list of marks for each matrix, found by k-means.", "up or down": "AdaRound's goal: choose up or down for each weight so that the output changes least. Here with a simple search.", "loud first": "AWQ: weights of loud inputs are enlarged before rounding, so their error shrinks.", "absorb": "GPTQ: round one column, let the free columns correct its error, go on." };
    views.methods = ({ el }) => {
      let how = "nearest", bits = 3, per = "16 weights", loud = false; const past = []; const [bar, set] = pick(Object.keys(KNOWN_AS), v => { how = v; draw(); }), [bar2b, set2] = pick(["ordinary inputs", "two loud inputs"], v => { loud = v[0] === "t"; past.length = 0; draw(); }), [bar3, set3] = pick(["table", "row", "16 weights"], v => { per = v; draw(); }); bar3.prepend(h("span", "", "one scale per")); const [r1, s1] = knob("bits", 2, 5, 1, () => bits, v => { bits = v; draw(); }), [svg, say] = board(el, 250, bar, bar2b, bar3, box(r1)), P = () => per[0] === "1" ? "16" : per;
      const work = soon(say, () => {
        const o = { w: bits, per: P(), how }, q = ask(loud, o), k = known(q), m = loud ? loudModel() : plain(), kb = how === "own marks" ? sizeKB(m, bits, "table") + m.W.length * 2 ** bits * 2 / 1024 : sizeKB(m, bits, P()), i = past.findIndex(p => p.id === JSON.stringify(o)); if (i >= 0) past.splice(i, 1); past.push({ id: JSON.stringify(o), how, k, kb });
        svg.replaceChildren(words(6, 14, `${k} of 100 right`, big)); answers(svg, q, 6, 24, 21, 21, 10, t => { say.textContent = t; }); const X = v => 300 + 370 * (v - 10) / 24, Y = v => 222 - 185 * v / 100; svg.append(words(262, 14, "your tries so far: size and capitals known", big), axis(300, 670, 222)); [0, 50, 100].forEach(v => svg.append(make("line", { x1: 300, x2: 670, y1: Y(v), y2: Y(v), class: "grid" }), words(294, Y(v) + 4, v, end))); ticks(svg, X, 240, [10, 15, 20, 25, 30], v => v + " KB");
        past.forEach((p, j) => { const now = j === past.length - 1, x = X(p.kb), right = x < 560; svg.append(bead(x, Y(p.k), now ? T.law : T.ask, now ? 7 : 4, { "fill-opacity": now ? 1 : .55 })); if (now) svg.append(words(x + (right ? 11 : -11), Y(p.k) + (p.k > 90 ? 16 : -6), p.how, right ? {} : end)); });
        say.textContent = `${KNOWN_AS[how]} ${how === "own marks" ? "It ignores the choice of scales. " : ""}` + (k < 100 ? `Mistakes: ${slips(q)}.` : "All capitals are right.");
      });
      function draw() { set(how); set2(loud ? "two loud inputs" : "ordinary inputs"); set3(per); s1(); work(); } draw();
    };
    // 3c. Rounding pairs instead of single numbers
    const nearestPair = (c, x, y) => { let b = 0, low = Infinity; c.forEach(([u, v], i) => { const e = (x - u) ** 2 + (y - v) ** 2; if (e < low) { low = e; b = i; } }); return [b, low]; };
    views.pairs = ({ el }) => {
      const A = plain().W[4].a, pts = []; for (let i = 0; i + 1 < A.length; i += 6) pts.push([A[i], A[i + 1]]); const big0 = Math.max(...pts.flat().map(Math.abs)); let turns = 0, c; const all = pts.reduce((s, [x, y]) => s + x * x + y * y, 0), err = c => pts.reduce((s, [x, y]) => s + nearestPair(c, x, y)[1], 0) / all;
      const grid = s => [-1.5, -.5, .5, 1.5].flatMap(a => [-1.5, -.5, .5, 1.5].map(b => [a * s, b * s])); let gs = .1, low = 9; for (let s = .1; s < .8; s += .02) { const e = err(grid(s * big0)); if (e < low) { low = e; gs = s * big0; } } const even = low; const reset = () => { turns = 0; c = grid(gs); };
      const go = () => { const S = c.map(() => [0, 0, 0]); pts.forEach(([x, y]) => { const s = S[nearestPair(c, x, y)[0]]; s[0] += x; s[1] += y; s[2]++; }); c = c.map((v, i) => S[i][2] ? [S[i][0] / S[i][2], S[i][1] / S[i][2]] : v); turns++; }, [svg, say] = board(el, 268, box(button("move the marks once", () => { go(); draw(); }), button("20 times", () => { for (let i = 0; i < 20; i++) go(); draw(); }), button("start again", () => { reset(); draw(); })));
      function draw() {
        svg.replaceChildren(words(10, 14, "pairs of weights, 16 marks", big)); const X = v => 140 + 118 * v / big0, Y = v => 145 - 118 * v / big0; pts.forEach(([x, y]) => svg.append(bead(X(x), Y(y), T.ask, 1.7, { "fill-opacity": .5 }))); c.forEach(([x, y]) => svg.append(rect(X(x) - 4.5, Y(y) - 4.5, 9, 9, T.law, { rx: 2 }))); const e = err(c); svg.append(words(330, 14, "error, share of the weights' energy", big)); [["4 × 4 even marks, best spacing", even, T.alone], [`after ${turns} moves`, e, T.law]].forEach(([t, v, k], i) => svg.append(words(330, 58 + 70 * i, t), rect(330, 66 + 70 * i, 250 * v / even, 22, k, { "fill-opacity": .8 }), words(338 + 250 * v / even, 82 + 70 * i, pct(v), big))); svg.append(words(330, 220, "Both use 4 bits per pair: 2 bits per weight."));
        say.textContent = turns === 0 ? "A grid of even marks puts marks in empty corners. Let them move to where pairs really are." : `Same size, ${pct(1 - e / even)} less error. Groups of 8 weights gain more, but then there are too many marks to list. QuIP# uses a regular pattern instead, and AQLM adds up marks from several short lists.`;
      }
      reset(); draw();
    };
    // 4. Loud input channels
    const CALM = { "plain": "One loud channel sets the scale, and the quiet ones all round to 0 or close to it.", "split": "LLM.int8(): the loud channels stay at 16 bits, all others share a fine scale.", "smooth": "SmoothQuant: divide loud channels, multiply their weights. The product stays the same.", "turn": "QuaRot's idea: turn the input, turn the weights back. Loudness is spread over all channels." };
    views.loud = ({ el }) => {
      let calm = "plain", a = 6; const [bar, set] = pick(Object.keys(CALM), v => { calm = v; draw(); }), [r1, s1] = steps([4, 5, 6, 8], "bits per input number", () => a, v => { a = v; draw(); }), [svg, say] = board(el, 262, bar, box(r1)), some = loudHeard().S[0].some.slice(0, 16);
      const work = soon(say, () => {
        const st = loudHeard(), job = shrink(loudModel(), st, { a, calm }).jobs[0], before = some.map(x => job.pre ? job.pre(x) : x), after = before.map(x => x.map((v, j) => job.loud && job.loud[j] ? v : snap(v, job.scale, top(a)))), q = ask(true, { a, calm }), k = known(q); svg.replaceChildren(); const c = 6.6, show = (rows, x0, title) => { const t = Math.max(...rows.flatMap(r => [...r].map(Math.abs))), lim = Math.max(1e-6, t); svg.append(words(x0, 14, title, big)); rows.forEach((r, i) => r.forEach((v, j) => { const [f, o] = shade(Math.sign(v) * Math.sqrt(Math.abs(v) / lim), 1); svg.append(rect(x0 + j * c, 24 + i * 10, c - .6, 9.4, f, { "fill-opacity": v ? o : .0 })); })); svg.append(rect(x0, 24, 48 * c, 160, "none", { stroke: T.grey })); };
        show(before, 10, calm === "plain" || calm === "split" ? "16 letters × 48 input channels" : calm === "smooth" ? "after dividing" : "after the turn"); show(after, 365, `rounded to ${a} bits`); const zero = after.flatMap((r, i) => [...r].map((v, j) => v === 0 && before[i][j] !== 0)).filter(Boolean).length / (16 * 48);
        svg.append(words(10, 212, `capitals right with these inputs`), rect(215, 200, 370, 16, T.grey, { "fill-opacity": .15 }), rect(215, 200, 3.7 * k, 16, k > 94 ? T.good : T.bad, { "fill-opacity": .8 }), words(594, 214, `${k} of 100`, big), words(10, 240, "blue: positive, orange: negative, empty: rounded to 0 (colours stretched so that quiet channels are visible)")); say.textContent = `${CALM[calm]} ${pct(zero)} of these inputs became 0. ` + (calm === "turn" && k < 95 ? "With only 48 channels, the loudness still covers the quiet ones. Real models have thousands of channels to spread it over." : k > 94 ? "The model works again." : "");
      });
      function draw() { set(calm); s1(); work(); } draw();
    };
    // 5. The memory of the conversation
    views.cache = ({ el }) => {
      let way = "token", kv = 3; const [bar, set] = pick(["one scale per token", "one scale per channel"], v => { way = v.slice(14); draw(); }), [r1, s1] = steps([2, 3, 4, 8], "bits per number", () => kv, v => { kv = v; draw(); }), [svg, say] = board(el, 250, bar, box(r1));
      const work = soon(say, () => {
        const st = loudHeard(), rows = st.keys[0].some.slice(0, 16), keep = shrink(loudModel(), st, { kv, kvWay: way }).keep, out = rows.map(v => keep("k", 0, v)), c = 6.6, lim = Math.max(...rows.flatMap(r => [...r].map(Math.abs))), k = known(ask(true, { kv, kvWay: way })); svg.replaceChildren(); [[rows, 10, "keys: 16 tokens × 48 channels"], [out, 365, `rounded to ${kv} bits`]].forEach(([R, x0, t]) => { svg.append(words(x0, 14, t, big)); R.forEach((r, i) => r.forEach((v, j) => { const [f, o] = shade(Math.sign(v) * Math.sqrt(Math.abs(v) / lim), 1); svg.append(rect(x0 + j * c, 24 + i * 10, c - .6, 9.4, f, { "fill-opacity": o })); })); });
        svg.append(rect(365, way === "token" ? 24 : 24, way === "token" ? 48 * c : c, way === "token" ? 10 : 160, "none", { stroke: T.law, "stroke-width": 2.5 }), words(365, 200, "purple: numbers that share one scale"), words(10, 226, "capitals right with this cache"), rect(215, 214, 370, 16, T.grey, { "fill-opacity": .15 }), rect(215, 214, 3.7 * k, 16, k > 94 ? T.good : T.bad, { "fill-opacity": .8 }), words(594, 228, `${k} of 100`, big)); say.textContent = way === "token" ? "Some key channels are always loud. One scale per token mixes them with the quiet ones, and the quiet ones are crushed." : "A loud channel now only shares its scale with itself. KIVI does this for keys, and uses one scale per token for values, which have no loud channels.";
      });
      function draw() { set("one scale per " + way); s1(); work(); } draw();
    };
    // 6. Learning through a staircase
    views.stairs = ({ el }) => {
      let w = -.85, trail = [w], fake = false; const goal = .62, st = .5, q = v => clamp(Math.round(v / st), -2, 2) * st, loss = v => (q(v) - goal) ** 2, [bar, set] = pick(["true slope", "pretend slope"], v => { fake = v[0] === "p"; draw(); }), go = n => { for (let i = 0; i < n; i++) { if (fake) w = clamp(w - .12 * 2 * (q(w) - goal), -1.2, 1.2); trail.push(w); } trail = trail.slice(-40); draw(); }, [svg, say] = board(el, 250, bar, box(button("one step", () => go(1)), button("10 steps", () => go(10)), button("start again", () => { w = -.85; trail = [w]; draw(); })));
      function draw() {
        set(fake ? "pretend slope" : "true slope"); svg.replaceChildren(); const X = v => 350 + 260 * v, Y = v => 205 - 62 * v, P = []; for (let i = 0; i <= 600; i++) { const v = -1.2 + 2.4 * i / 600; P.push([X(v), Y(loss(v))]); } const smooth = []; for (let i = 0; i <= 100; i++) { const v = -1.1 + 2.2 * i / 100; smooth.push([X(v), Y((v - goal) ** 2)]); }
        svg.append(words(10, 16, "how wrong the model is, for each hidden weight", big), line(smooth, T.grey, 1.5, { "stroke-dasharray": "4 4" }), line(P, T.alone, 3), axis(30, 670, 205)); [-1, -.5, 0, .5, 1].forEach(v => svg.append(make("line", { x1: X(v), x2: X(v), y1: 205, y2: 216, stroke: T.law, "stroke-width": 3 }), words(X(v), 232, String(v).replace("-", "−"), mid))); trail.forEach((v, i) => svg.append(bead(X(v), Y(loss(v)), T.ask, 3, { "fill-opacity": .25 }))); svg.append(line([[X(w), Y(loss(w))], [X(q(w)), 205]], T.law, 1.5, { "stroke-dasharray": "3 3" }), bead(X(w), Y(loss(w)), T.ask, 9)); const done = Math.abs(q(w) - .5) < .01;
        say.textContent = `Hidden weight ${w.toFixed(2).replace("-", "−")}, used as ${String(q(w)).replace("-", "−")}. ` + (!fake ? "The staircase is flat, so its slope is 0 and the weight never moves." : done ? "It reached the best mark, 0.5. Near an edge it may hop between two marks." : "The slope is taken as if there were no stairs (dashed curve, at the mark in use). Small pushes add up until the weight jumps to the next mark.");
      }
      draw();
    };
    // 6b. Rounded afterwards, or trained with three values
    views.trained = ({ el }) => {
      let mode = "rounded afterwards"; const [bar, set] = pick(["original", "rounded afterwards", "trained this way"], v => { mode = v; draw(); }), [svg, say] = board(el, 268, bar);
      const three = W => { const B = mat(W.r, W.c); for (let i = 0; i < W.r; i++) { let s = 0; for (let j = 0; j < W.c; j++) s += Math.abs(W.a[i * W.c + j]) / W.c; for (let j = 0; j < W.c; j++) B.a[i * W.c + j] = clamp(Math.round(W.a[i * W.c + j] / s), -1, 1) * s; } return B; };
      const work = soon(say, () => {
        const m = lazy("three" + mode, () => mode[0] === "o" ? plain() : mode[0] === "r" ? { ...plain(), W: plain().W.map(three) } : ternary()), q = lazy("threeQ" + mode, () => quiz(m)), k = known(q), W = m.W[0], t = Math.max(...W.a.slice(0, 48 * 20).map(Math.abs)); svg.replaceChildren(words(6, 14, "first matrix, 20 rows", big), words(350, 14, `${k} of 100 capitals right`, big)); for (let i = 0; i < 20; i++) { let s = 0; for (let j = 0; j < 48; j++) s = Math.max(s, Math.abs(W.a[i * 48 + j])); for (let j = 0; j < 48; j++) { const v = W.a[i * 48 + j], [f, o] = shade(v, mode[0] === "o" ? t : s); if (v) svg.append(rect(6 + j * 6.6, 24 + i * 10, 6, 9.4, f, { "fill-opacity": o })); } } svg.append(rect(6, 24, 48 * 6.6, 200, "none", { stroke: T.grey })); answers(svg, q, 350, 24, 34, 20, 10, t => { say.textContent = t; }); svg.append(words(6, 246, mode[0] === "o" ? "16 bits per weight: 84 KB" : "blue: +1, empty: 0, orange: −1. About 9 KB instead of 84"));
        say.textContent = mode[0] === "o" ? "The original weights, in many shades." : mode[0] === "r" ? "Three values are far too few for weights that were trained with thousands." : "The same three values, but the model was trained further while using them. The other weights learned to make up for it.";
      });
      function draw() { set(mode); work(); } draw();
    };
    // 6. Small updates on a coarse ruler
    const LANES = [["precise copy, rounded for use", "good"], ["stored rounded, to the nearest mark", "bad"], ["stored rounded, up or down by dice", "ask"]];
    views.tiny = ({ el }) => {
      let u = .12, seed = 1; const N = 120, [r1, s1] = knob("one update, in steps of the ruler", .02, .7, .02, () => u, v => { u = v; draw(); }, v => v.toFixed(2)), [svg, say] = board(el, 268, box(r1, button("throw the dice again", () => { seed++; draw(); })));
      function draw() {
        s1(); svg.replaceChildren(words(10, 14, "where the weight is after each update (purple lines: marks)", big)); const z = dice(seed * 101), A = [0], B = [0], R = [0]; for (let i = 0; i < N; i++) { A.push(A[i] + u); B.push(Math.round(B[i] + u)); const t = R[i] + u; R.push(Math.floor(t) + (z() < t - Math.floor(t) ? 1 : 0)); }
        const tall = Math.max(4, u * N * 1.25, ...R, ...B), X = i => 50 + 420 * i / N, Y = v => 235 - 205 * v / tall, skip = Math.ceil(tall / 24); for (let v = 0; v <= tall; v += skip) svg.append(make("line", { x1: 50, x2: 470, y1: Y(v), y2: Y(v), stroke: T.law, "stroke-opacity": .28 })); svg.append(axis(50, 470, 235), words(50, 254, "0"), words(470, 254, `${N} updates`, end));
        const stairs = P => P.flatMap((v, i) => i ? [[X(i), Y(P[i - 1])], [X(i), Y(v)]] : [[X(0), Y(v)]]); svg.append(line(stairs(B), T.bad, 3), line(stairs(R), T.ask, 2), line(A.map((v, i) => [X(i), Y(v)]), T.good, 2.5)); [A, B, R].forEach((P, k) => svg.append(rect(490, 60 + 46 * k, 12, 12, T[LANES[k][1]]), words(508, 70 + 46 * k, ["precise copy", "stored, nearest mark", "stored, by dice"][k]), words(508, 88 + 46 * k, `ends at ${num(P[N], k ? 0 : 1)}`, big)));
        say.textContent = u < .5 ? `Every update is less than half a step, so “nearest” rounds it away each time. The dice go up with a chance of ${pct(u)}, and keep the pace on average.` : "Updates above half a step are rounded up to a whole one. Now “nearest” runs too fast.";
      }
      draw();
    };
    // 6b. Learning curves recorded in PyTorch
    const RUNS = { "16 bits": ["full"], "use 4 bits": ["copy_4"], "use −1, 0, +1": ["copy_1"], "store 4 bits, nearest": ["store_4_near"], "store 4 bits, dice": ["store_4_rand"], "signals 2 bits, nearest": ["grad_4_2_near"], "signals 2 bits, dice": ["grad_4_2_rand"] };
    views.runs = ({ el }) => {
      const on = new Set(["16 bits", "use −1, 0, +1", "store 4 bits, nearest", "store 4 bits, dice"]), keys = Object.keys(RUNS), colour = [T.grey, T.good, T.law, T.bad, T.ask, T.alone, "#0aa2c0"], bar = h("div", "bar"), all = keys.map(k => { const b = button(k, () => { on.has(k) ? on.delete(k) : on.add(k); draw(); }); bar.append(b); return b; }), [svg, say] = board(el, 262, bar);
      function draw() {
        svg.replaceChildren(words(10, 14, "capitals known while training from random weights", big)); const X = i => 45 + 430 * i / 24, Y = v => 225 - 190 * v / 100; [0, 50, 100].forEach(v => svg.append(make("line", { x1: 45, x2: 475, y1: Y(v), y2: Y(v), class: "grid" }), words(38, Y(v) + 4, v, end))); ticks(svg, X, 244, [0, 8, 16, 24], i => 50 * i + (i === 24 ? " steps" : "")); let row = 0;
        keys.forEach((k, j) => { all[j].setAttribute("aria-pressed", on.has(k)); if (!on.has(k)) return; const P = CURVES[RUNS[k][0]], dash = j === 5 ? { "stroke-dasharray": "6 4" } : {}; svg.append(line(P.map((v, i) => [X(i), Y(v)]), colour[j], 2.5, dash), line([[490, 52 + 26 * row], [508, 52 + 26 * row]], colour[j], 4, dash), words(514, 56 + 26 * row, `${k}: ${P.at(-1)}`)); row++; });
        const has = k => on.has(keys[k]); say.textContent = has(5) ? "Backward signals at 2 bits are only −1, 0 or +1 times a scale. Nearest turns most of them into 0, and learning fails" + (has(6) ? ". With dice, small signals still count on average." : ". Switch on the dice.") : has(3) ? "Stored at 4 bits with nearest rounding, most updates vanish and learning crawls." + (has(4) ? " The dice keep the pace of the original." : "") : has(2) ? "Three values per weight are enough from the very start, if a precise copy collects the updates." : "Switch more runs on.";
      }
      draw();
    };
    // 7. Inside a GGUF file
    views.file = ({ el }) => {
      const F = lazy("file", () => buildFile(plain())), parts = ["header", "settings", "tables", "padding", "weights"], tint = { header: T.ask, settings: T.good, tables: T.law, padding: T.grey, weights: T.alone }; let now = 0; const [bar, set] = pick(parts, p => { now = F.marks.findIndex(m => m.part === p); draw(); }), step = d => { now = (now + d + F.marks.length) % F.marks.length; draw(); };
      const save = button("save capitals.gguf", () => { const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([F.file])); a.download = "capitals.gguf"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1e3); }), [svg, say] = board(el, 290, bar, box(button("‹ field", () => step(-1)), button("field ›", () => step(1)), save));
      function draw() {
        const m = F.marks[now], from = Math.max(0, Math.floor(m.a / 16) * 16 - 16), start = F.marks.find(q => q.part === "weights").a; set(m.part); svg.replaceChildren(words(10, 14, `the whole file: ${F.file.length.toLocaleString("en")} bytes (front part enlarged)`, big)); const X = b => b < start ? 10 + 330 * b / start : 340 + 350 * (b - start) / (F.file.length - start);
        F.marks.forEach((q, i) => { const r = rect(X(q.a), 24, Math.max(1, X(q.b) - X(q.a) - .6), 24, tint[q.part], { "fill-opacity": i === now ? 1 : .35 }); r.addEventListener("click", () => { now = i; draw(); }); r.style.cursor = "pointer"; svg.append(r); });
        const mono = { style: "font-family:ui-monospace,monospace;font-size:13px" }; for (let r = 0; r < 12; r++) { const a = from + 16 * r; if (a >= F.file.length) break; svg.append(words(58, 78 + 17 * r, a, { ...mono, ...end })); for (let c = 0; c < 16 && a + c < F.file.length; c++) { const at = a + c, v = F.file[at], inside = at >= m.a && at < m.b, x = 72 + 26 * c, y = 78 + 17 * r; if (inside) svg.append(rect(x - 3, y - 13, 26, 17, tint[m.part], { "fill-opacity": .25 })); svg.append(words(x, y, v.toString(16).padStart(2, "0"), { ...mono, "fill-opacity": inside ? 1 : .45 }), words(505 + 11 * c, y, v > 32 && v < 127 ? String.fromCharCode(v) : "·", { ...mono, "fill-opacity": inside ? 1 : .4 })); } }
        say.textContent = `${m.tell} (${(m.b - m.a).toLocaleString("en")} bytes)`;
      }
      draw();
    };
    // 7b. 256 weights in a block
    views.block = ({ el }) => {
      let kind = "Q4_K", im = false, loud = true, sel = 37; const [bar, set] = pick(Object.keys(FORMATS), v => { kind = v; draw(); }), [bar2b, set2] = pick(["ordinary inputs", "two loud inputs"], v => { loud = v[0] === "t"; draw(); }), b1 = button("importance matrix", () => { im = !im; draw(); }); bar2b.append(b1); const [svg, say] = board(el, 330, bar, bar2b);
      const work = soon(say, () => {
        const M = loud ? loudModel() : plain(), st = loud ? loudHeard() : heard(), F = FORMATS[kind], use = im && "Q6_K Q4_K Q2_K".includes(kind), ims = M.W.map((W, i) => use ? Array.from({ length: W.c }, (_, j) => st.S[i].H[j * W.c + j]) : null), W = M.W[4], x = Array.from(W.a.slice(0, 256)), v = use ? x.map((_, i) => ims[4][i % W.c] + 1e-9) : null, b = F.pack(x, v), y = F.open(b), k = known(lazy(`gg${kind}${use}${loud}`, () => quiz({ ...M, W: M.W.map((W, i) => asBlocks(W, kind, ims[i])) })));
        svg.replaceChildren(words(10, 14, "256 weights", big), words(365, 14, `read back from ${kind}`, big)); const t = Math.max(...x.map(Math.abs)), g = F.size; [[x, 10], [y, 365]].forEach(([a, x0]) => a.forEach((q, i) => { const [f, o] = shade(Math.sign(q) * Math.sqrt(Math.abs(q) / t), 1), r = rect(x0 + (i & 31) * 10, 24 + (i >> 5) * 15, 9.4, 14.2, f, { "fill-opacity": o }); r.addEventListener("click", () => { sel = i; draw(); }); r.style.cursor = "pointer"; svg.append(r); })); const s = Math.floor(sel / g) * g; svg.append(rect(365 + (s & 31) * 10 - 1, 23 + (s >> 5) * 15, 10 * g, 16, "none", { stroke: T.law, "stroke-width": 2.5 }), rect(365 + (sel & 31) * 10 - 1, 23 + (sel >> 5) * 15, 11, 16, "none", { stroke: T.good, "stroke-width": 3 }), rect(10 + (sel & 31) * 10 - 1, 23 + (sel >> 5) * 15, 11, 16, "none", { stroke: T.good, "stroke-width": 3 }));
        svg.append(words(10, 168, `weight ${sel + 1}: ${num(x[sel], 4)} → ${num(y[sel], 4)} = ${F.tell(b, sel)}`, { style: "font-size:14px;font-weight:600" }), words(10, 185, F.why)); let at = 10; const all = F.bytes, tone = [T.law, T.ask, T.grey]; F.parts.forEach(([name, n], i) => { const isW = name.startsWith("256"), wide = 660 * n / 272; svg.append(rect(at, 202, wide - 1, 20, isW ? T.ask : T.law, { "fill-opacity": isW ? .5 : i % 2 ? .6 : .9 })); at += wide; }); svg.append(words(10, 240, F.parts.map(([n, c]) => `${n}: ${c} bytes`).join("  ·  ")), words(10, 264, `${all} bytes for 256 weights = ${(all / 32).toFixed(4).replace(/0+$/, "").replace(/\.$/, "")} bits per weight`, big));
        svg.append(words(10, 300, "capitals right, all tables in this format"), rect(265, 287, 320, 16, T.grey, { "fill-opacity": .15 }), rect(265, 287, 3.2 * k, 16, k > 94 ? T.good : T.bad, { "fill-opacity": .8 }), words(594, 301, `${k} of 100`, big)); say.textContent = (im && !use ? `${kind} takes its scale from the largest weight, so importance changes nothing here. ` : use ? "Weights of loud inputs now count more when the scales are chosen. " : loud ? "The weights of loud inputs are tiny, and the search for scales doesn't know that they matter. " : "") + "Purple: weights that share a small scale. Click a weight to see its number.";
      });
      function draw() { set(kind); set2(loud ? "two loud inputs" : "ordinary inputs"); b1.setAttribute("aria-pressed", im); work(); } draw();
    };
    // 6c. Loss scaling: slide the recorded signals into the range of a small format
    const SHORT = { "FP16": { low: -24, high: 16, tell: "2⁻²⁴", top: "65,504" }, "FP8": { low: -16, high: 15.81, tell: "2⁻¹⁶", top: "57,344" } };
    const WHEN = { "first step": "h0", "step 300": "h300", "step 1100": "h1100" };
    views.scale = ({ el }) => {
      let f = "FP8", when = "first step", S = 0; const [b1, set1] = pick(Object.keys(SHORT), v => { f = v; draw(); }), [b2, set2] = pick(Object.keys(WHEN), v => { when = v; draw(); }), [r1, s1] = knob("double the loss this many times", 0, 40, 1, () => S, v => { S = v; draw(); }), [svg, say] = board(el, 250, b1, b2, box(r1)), X = e => 20 + 640 * (e + 56) / 76;
      function draw() {
        set1(f); set2(when); s1(); const H = SCALER[WHEN[when]], all = sum(H), F = SHORT[f], most = Math.max(...H); let lost = 0, over = 0; svg.replaceChildren(words(10, 14, `backward signals times 2^${S}, and the range of ${f}`, big), rect(X(F.low), 30, X(F.high) - X(F.low), 170, T.good, { "fill-opacity": .12 }), axis(20, 660, 200));
        H.forEach((n, i) => { const e = -52 + i + S; if (!n || e > 21) { if (n) over += n; return; } const c = e + 1 <= F.low - 1 ? (lost += n, T.grey) : e >= Math.round(F.high) ? (over += n, T.bad) : T.ask; svg.append(rect(X(e), 200 - 150 * n / most, 640 / 76 - 1, 150 * n / most, c)); });
        [-48, -32, -16, 0, 16].forEach(e => svg.append(words(X(e), 218, e ? `2^${e}` : "1", mid))); svg.append(words(X(F.low) + 4, 44, `smallest ${F.tell}`), words(X(F.high) - 4, 44, `largest ${F.top}`, end), words(20, 242, `become 0: ${pct(lost / all)}`, big), words(250, 242, `too large: ${pct(over / all)}`, big));
        say.textContent = over ? "Signals beyond the largest number become infinite, and this step is ruined. Scale less." : lost > .5 * all ? "Most signals round to 0, so most weights hear nothing. Scale the loss up." : lost > .02 * all ? "Better, but the quietest signals are still lost." : "Nearly all signals survive. After the backward pass, divide the sums by the same factor.";
      }
      draw();
    };
    // 6d. Recorded runs: with and without an automatic loss scale
    views.auto = ({ el }) => {
      let f = "FP8"; const [b1, set1] = pick(Object.keys(SHORT), v => { f = v; draw(); }), [svg, say] = board(el, 250, b1), chart = (x0, title, top, lab, rows) => { const X = t => x0 + 255 * t, Y = v => 200 - 155 * v / top; svg.append(words(x0 - 30, 14, title, big)); lab.forEach(v => svg.append(make("line", { x1: x0, x2: x0 + 255, y1: Y(v), y2: Y(v), class: "grid" }), words(x0 - 6, Y(v) + 4, v, end))); ticks(svg, X, 218, [0, .5, 1], t => 1200 * t); rows.forEach(([P, c, o]) => svg.append(line(P.map((v, i) => [X(i / (P.length - 1)), Y(v)]), c, 2.5, o))); };
      function draw() {
        set1(f); svg.replaceChildren(); const k = f.toLowerCase(), A = SCALER[k + "_none"], B = SCALER[k + "_auto"]; chart(45, "capitals known, by training step", 100, [0, 50, 100], [[SCALER.full, T.grey], [A.know, T.bad, { "stroke-dasharray": "6 4" }], [B.know, T.good]]); chart(400, "doublings of the loss, automatic", 40, [0, 20, 40], [[B.scale, T.law]]);
        [["16 bits", T.grey, SCALER.full], [`${f}, no scaling`, T.bad, A.know], [`${f}, scaled`, T.good, B.know]].forEach(([n, c, P], i) => svg.append(rect(20 + 175 * i, 232, 12, 12, c), words(37 + 175 * i, 243, `${n}: ${P.at(-1)}`)));
        say.textContent = (f === "FP8" ? "Without scaling, FP8 learns nothing. " : `All three know the capitals, but without scaling the remaining loss is ${num(A.loss / B.loss, 1)} times as high. `) + `The scale starts far too high. ${B.skip} steps gave infinities: they were skipped, and the scale was halved each time. After 200 good steps in a row, it doubles.`;
      }
      draw();
    };
    // 8. Pruning
    views.prune = ({ el }) => {
      let how = "small weights", shape = "anywhere", part = .3, loud = true, four = false; const [b1, set1] = pick(Object.keys(CUTS), v => { how = v; draw(); }), [b2, set2] = pick(Object.keys(PATTERNS), v => { shape = v; draw(); }), [b3, set3] = pick(["ordinary inputs", "two loud inputs"], v => { loud = v[0] === "t"; draw(); }), b4 = button("survivors at 4 bits", () => { four = !four; draw(); }), [r1, s1] = knob("remove", 0, .9, .05, () => part, v => { part = v; draw(); }, v => pct(v)); b3.append(b4); const [svg, say] = board(el, 262, b1, b2, b3, box(r1));
      const work = soon(say, () => {
        const M = loud ? loudModel() : plain(), st = loud ? loudHeard() : heard(), p = shape[0] === "2" ? .5 : part, W = lazy(`cut${how}${shape}${p}${loud}`, () => M.W.map((A, i) => p ? CUTS[how](A, p, shape, st.S[i]) : A)), Q = lazy(`cutq${how}${shape}${p}${loud}${four}`, () => quiz({ ...M, W: four ? W.map(A => nearest(A, 4, "16")) : W })), k = known(Q), A = W[4], B = M.W[4], t = .5 * Math.max(...B.a.slice(0, 24 * 48).map(Math.abs));
        svg.replaceChildren(words(6, 14, "part of one table (white: removed)", big)); for (let i = 0; i < 24; i++) for (let j = 0; j < 48; j++) { const v = A.a[i * 48 + j], [c, o] = shade(Math.sign(v) * Math.sqrt(Math.abs(v) / t), 1); svg.append(rect(6 + 7.6 * j, 24 + 8.2 * i, 7.1, 7.7, v === 0 ? T.grey : c, { "fill-opacity": v === 0 ? .07 : Math.max(.25, o) })); }
        if (loud) [7, 30].forEach(j => svg.append(words(6 + 7.6 * j + 4, 234, "▲", { ...mid, style: `fill:${T.bad};font-size:11px` }))); if (loud) svg.append(words(6, 252, "▲ weights of the two loud inputs")); svg.append(words(395, 14, `${k} of 100 capitals right`, big)); answers(svg, Q, 395, 24, 21, 15, 12, s => { say.textContent = s; }); const c = p ? cutCost(p, shape, four ? 4 : 16) : four ? 4 : 16, kb = c * 43008 / 8 / 1024; svg.append(words(395, 190, `${num(c, 2)} bits per weight, ${num(kb, 1)} KB`, big), words(395, 210, shape[0] === "w" || !p ? "no map needed" : "including a map of what survived"));
        say.textContent = (shape[0] === "2" ? "Here the share is fixed at half. " : "") + (k > 94 ? "Nearly everything survives." : how === "small weights" ? loud ? "The weights of loud inputs are small, so they go first. The model needed them." : "Each removed weight leaves a hole in the output." : how === "quiet weights" ? "Size times loudness protects the loud inputs, but the holes stay." : "The remaining weights make up for what left, as far as they can.") + (k < 100 ? ` Mistakes: ${slips(Q)}.` : "");
      });
      function draw() { set1(how); set2(shape); set3(loud ? "two loud inputs" : "ordinary inputs"); b4.setAttribute("aria-pressed", four); s1(); work(); } draw();
    };
    // 8b. Recorded: prune by size, then train the survivors
    views.again = ({ el }) => {
      const keys = Object.keys(AGAIN); let p = "0.7"; const [b1, set1] = pick(keys.map(k => pct(+k)), v => { p = keys.find(k => pct(+k) === v); draw(); }); b1.prepend(h("span", "", "removed:")); const [svg, say] = board(el, 232, b1);
      function draw() {
        set1(pct(+p)); svg.replaceChildren(words(10, 14, "capitals known while the survivors train on", big)); const X = i => 45 + 420 * i / 6, Y = v => 200 - 165 * v / 100; [0, 50, 100].forEach(v => svg.append(make("line", { x1: 45, x2: 465, y1: Y(v), y2: Y(v), class: "grid" }), words(38, Y(v) + 4, v, end))); ticks(svg, X, 220, [0, 2, 4, 6], i => 50 * i + (i === 6 ? " steps" : "")); keys.forEach(k => { const on = k === p; svg.append(line(AGAIN[k].map((v, i) => [X(i), Y(v)]), on ? T.good : T.grey, on ? 3.5 : 1.5, { "stroke-opacity": on ? 1 : .5 })); });
        const R = AGAIN[p]; svg.append(words(490, 60, "right after the cut"), words(490, 80, `${R[0]} of 100`, big), words(490, 116, "after 300 steps"), words(490, 136, `${R.at(-1)} of 100`, big)); say.textContent = R.at(-1) > 98 ? `Only ${pct(1 - p)} of the weights are left, and training brings everything back.` : R.at(-1) > 50 ? "Nearly, but this model has few weights to spare." : "Too few weights are left, or 300 steps are too short.";
      }
      draw();
    };
    // 8c. Whole heads and hidden units
    views.heads = ({ el }) => {
      const off = [new Set(), new Set()]; let share = .2, mend = false; const b1 = button("mend the tables that read them", () => { mend = !mend; draw(); }), b2 = button("put all heads back", () => { off.forEach(s => s.clear()); draw(); }), [r1, s1] = knob("hidden units removed", 0, .9, .1, () => share, v => { share = v; draw(); }, v => pct(v)), [svg, say] = board(el, 250, box(r1), box(b1, b2));
      const work = soon(say, () => {
        const key = off.map(s => [...s].sort().join("")).join("|"), m = plain(), st = heard(), Q = lazy(`trim${key}${share}${mend}`, () => quiz(trim(m, st, off, share, mend))), k = known(Q), size = trimSize(off, share), all = trimSize([new Set(), new Set()], 0); svg.replaceChildren(words(6, 14, "click a head to remove it", big));
        [1, 0].forEach((l, row) => { const y = 26 + 108 * row; svg.append(words(6, y + 14, `layer ${l + 1}`)); for (let g = 0; g < HEADS; g++) { const gone = off[l].has(g), G = make("g", { role: "button", tabindex: 0, "aria-label": `layer ${l + 1}, head ${g + 1}, ${gone ? "removed" : "in use"}` }); G.style.cursor = "pointer"; G.append(rect(66 + 74 * g, y, 66, 30, gone ? T.grey : T.law, { "fill-opacity": gone ? .1 : .3, stroke: gone ? T.grey : T.law, "stroke-dasharray": gone ? "4 3" : "none" }), words(99 + 74 * g, y + 19, gone ? "gone" : `head ${g + 1}`, mid)); const flipIt = () => { gone ? off[l].delete(g) : off[l].add(g); draw(); }; G.addEventListener("click", flipIt); G.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flipIt(); } }); svg.append(G); }
          const gone = lowest(weightOf(m.W[6 * l + 5], st.S[6 * l + 5]), Math.round(share * HID)); gone.forEach((v, j) => svg.append(rect(66 + 9.1 * (j & 31), y + 40 + 11 * (j >> 5), 8, 9.5, v ? T.grey : T.ask, { "fill-opacity": v ? .12 : .7 }))); svg.append(words(6, y + 60, "hidden"), words(6, y + 74, "units")); });
        svg.append(words(395, 14, `${k} of 100 capitals right`, big)); answers(svg, Q, 395, 24, 21, 15, 12, s => { say.textContent = s; }); svg.append(words(395, 190, `${num(100 * size / all, 0)}% of the weights are left`, big), words(395, 210, "no map: the tables themselves are smaller"));
        say.textContent = k === 100 ? "Nothing is lost, and every multiplication that is gone saves time." : (mend ? "The parts that stay have taken over what they can. " : "The next table still expects the missing numbers. Try mending. ") + `Mistakes: ${slips(Q)}.`;
      });
      function draw() { s1(); b1.setAttribute("aria-pressed", mend); work(); } draw();
    };
    // 8d. Whole layers: every choice was tried in advance
    const BRED = { "trained normally": "plain", "trained with layers skipped": "drop" };
    views.layers = ({ el }) => {
      let who = "trained normally", on = 63; const [b1, set1] = pick(Object.keys(BRED), v => { who = v; draw(); }), [svg, say] = board(el, 232, b1, box(button("put all layers back", () => { on = 63; draw(); })));
      function draw() {
        set1(who); const R = DEEP[BRED[who]], top = Math.max(...R.influence), k = R.sub[on], left = [0, 1, 2, 3, 4, 5].filter(i => on >> i & 1).length; svg.replaceChildren(words(6, 14, "click a layer to skip it", big), words(300, 14, "how much it turns the signal", big));
        for (let i = 0; i < 6; i++) { const y = 176 - 30 * i, here = on >> i & 1, G = make("g", { role: "button", tabindex: 0, "aria-label": `layer ${i + 1}, ${here ? "in use" : "skipped"}` }); G.style.cursor = "pointer"; G.append(rect(60, y, 190, 24, here ? T.law : T.grey, { "fill-opacity": here ? .3 : .08, stroke: here ? T.law : T.grey, "stroke-dasharray": here ? "none" : "4 3" }), words(155, y + 17, here ? `layer ${i + 1}` : `layer ${i + 1} skipped`, mid)); const flipIt = () => { on ^= 1 << i; draw(); }; G.addEventListener("click", flipIt); G.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flipIt(); } }); svg.append(G, rect(300, y + 5, 130 * R.influence[i] / top, 14, T.ask, { "fill-opacity": .7 }), words(306 + 130 * R.influence[i] / top, y + 17, num(R.influence[i], 2))); }
        svg.append(line([[30, 204], [30, 20]], T.grey, 2), words(30, 222, "signal flows up", { style: "font-size:12px" }), words(500, 60, `${k} of 100`, { style: "font-size:24px;font-weight:700" }), words(500, 82, "capitals right"), words(500, 120, `${left} of 6 layers`, big)); let best = 0; for (let s = 0; s < 64; s++) if ([0, 1, 2, 3, 4, 5].filter(i => s >> i & 1).length === left) best = Math.max(best, R.sub[s]); svg.append(words(500, 142, `best choice of ${left}: ${best}`));
        say.textContent = on === 63 ? "All layers run. Each one only adds to the signal, so the signal still gets through without it. But does the answer survive?" : k > 94 ? "The model hardly notices." : BRED[who] === "drop" ? "This model practised without some layers, so it copes better. There is still a limit." : "This model never learned to do without a layer.";
      }
      draw();
    };
    // 8e. Healing after the cut, against a fresh start
    views.heal = ({ el }) => {
      let gone = 3; const [b1, set1] = pick(["1", "2", "3", "4", "5"], v => { gone = +v; draw(); }); b1.prepend(h("span", "", "layers removed, of 6:")); const [svg, say] = board(el, 232, b1);
      function draw() {
        set1(String(gone)); const R = DEEP.plain, H = R.heal[gone], N = R.new[gone], X = i => 45 + 420 * i / 6, Y = v => 200 - 165 * v / 100; svg.replaceChildren(words(10, 14, "capitals known while training on", big)); [0, 50, 100].forEach(v => svg.append(make("line", { x1: 45, x2: 465, y1: Y(v), y2: Y(v), class: "grid" }), words(38, Y(v) + 4, v, end))); ticks(svg, X, 220, [0, 2, 4, 6], i => 50 * i + (i === 6 ? " steps" : "")); svg.append(line(N.map((v, i) => [X(i), Y(v)]), T.grey, 3, { "stroke-dasharray": "6 4" }), line(H.map((v, i) => [X(i), Y(v)]), T.good, 3.5));
        [[H, T.good, "cut model"], [N, T.grey, "fresh model, same size"]].forEach(([P, c, n], i) => { const at = P.findIndex(v => v > 94); svg.append(rect(490, 60 + 56 * i, 12, 12, c), words(508, 70 + 56 * i, n), words(508, 90 + 56 * i, at < 0 ? `ends at ${P.at(-1)}` : `95 or more after ${50 * at}`, big)); });
        const fast = P => { const at = P.findIndex(v => v > 94); return at < 0 ? 99 : at; }, lead = 50 * (fast(N) - fast(H)); say.textContent = lead > 0 ? `The cut model ${H[0] > 94 ? "needs no repair" : "is repaired quickly"}, about ${lead} steps ahead of a fresh start. Its remaining layers already know most of the work.` : "So much is gone that the head start is lost, or too small to see every 50 steps.";
      }
      draw();
    };
    // 8f. Narrow the signal itself
    const THIN = ["drop quiet channels", "drop, then mend", "turn first, then drop"];
    const spine = () => lazy("spine", () => { const s = streamOf(plain(), heard()), d = mainDirections(s.all, D); return { ...s, ...d, loud: Float64Array.from({ length: D }, (_, j) => s.all[j * D + j]), turned: turned(plain(), d.Q) }; });
    views.thin = ({ el }) => {
      let how = THIN[0], width = 44; const [b1, set1] = pick(THIN, v => { how = v; draw(); }), [r1, s1] = knob("channels kept", 8, 48, 1, () => width, v => { width = v; draw(); }), [svg, say] = board(el, 268, b1, box(r1));
      const work = soon(say, () => {
        const S = spine(), t = how === THIN[2], power = t ? S.energy : Array.from(S.loud), gone = t ? Uint8Array.from({ length: D }, (_, j) => j >= width ? 1 : 0) : lowest(S.loud, D - width), Q = lazy(`thin${how}${width}`, () => quiz(width === D ? (t ? S.turned : plain()) : narrow(t ? S.turned : plain(), gone, heard(), S.end, how === THIN[1]))), k = known(Q), all = sum(power), kept = sum(power.filter((_, j) => !gone[j])), most = Math.max(...S.energy);
        svg.replaceChildren(words(6, 14, t ? "energy per channel, after the turn" : "energy per channel of the signal", big), axis(6, 366, 122)); power.forEach((v, j) => { const hh = 92 * v / most; svg.append(rect(6 + 7.5 * j, 122 - hh, 6.5, hh, gone[j] ? T.bad : T.ask, { "fill-opacity": gone[j] ? .45 : .8 })); }); svg.append(words(6, 142, `energy kept: ${num(100 * kept / all, 1)}%`, big), words(190, 142, "red: these channels go"));
        const names = ["letters", "q k v", "out", "up", "down", "answer"], reads = [1, 1, 0, 1, 0, 1]; names.forEach((n, i) => { const x = 8 + 61 * i, f = width / D, r = reads[i]; svg.append(rect(x, 162, 44, 60, "none", { stroke: T.grey, "stroke-dasharray": "3 3" }), rect(x, 162, r ? 44 * f : 44, r ? 60 : 60 * f, T.law, { "fill-opacity": .35 }), words(x + 22, 238, n, mid)); }); svg.append(words(6, 258, "every table loses a strip, in each layer"));
        svg.append(words(395, 14, `${k} of 100 capitals right`, big)); answers(svg, Q, 395, 24, 21, 15, 12, s => { say.textContent = s; }); svg.append(words(395, 190, `${num(100 * width / D, 0)}% of all weights are left`, big));
        say.textContent = width === D ? t ? "Turned, but nothing dropped: every answer is the same as before." : "The full signal. Now narrow it." : (t ? kept > .95 * all ? "The turn collected the signal in the first channels, so the last ones carry little. " : "Even after the turn, channels that carry real signal now go too. " : how === THIN[1] ? "The tables guess the missing channels from the others, but what is unique to a channel is lost. " : "All channels are about equally loud, so each one hurts. ") + (k < 100 ? `Mistakes: ${slips(Q)}.` : "All capitals survive.");
      });
      function draw() { set1(how); s1(); work(); } draw();
    };
    // 8g. Recorded: train on after narrowing
    views.regrow = ({ el }) => {
      let w = 32; const [b1, set1] = pick(["40", "32", "24", "16", "8"], v => { w = +v; draw(); }); b1.prepend(h("span", "", "channels kept, of 48:")); const [svg, say] = board(el, 232, b1), when = [0, 25, 50, 75, 100, 150, 200, 250, 300];
      function draw() {
        set1(String(w)); const X = t => 45 + 420 * t / 300, Y = v => 200 - 165 * v / 100; svg.replaceChildren(words(10, 14, "capitals known while training on", big)); [0, 50, 100].forEach(v => svg.append(make("line", { x1: 45, x2: 465, y1: Y(v), y2: Y(v), class: "grid" }), words(38, Y(v) + 4, v, end))); ticks(svg, X, 220, [0, 100, 200, 300], t => t + (t === 300 ? " steps" : ""));
        [["fresh", T.grey, "fresh narrow model", { "stroke-dasharray": "6 4" }], ["quiet", T.bad, "quiet channels dropped", {}], ["turn", T.good, "turned, then dropped", {}]].forEach(([k, c, n, o], i) => { const P = NARROW[k][w], at = P.findIndex(v => v > 94); svg.append(line(P.map((v, j) => [X(when[j]), Y(v)]), c, 3, o), rect(490, 44 + 54 * (2 - i), 12, 12, c), words(508, 54 + 54 * (2 - i), n), words(508, 74 + 54 * (2 - i), at < 0 ? `ends at ${P.at(-1)}` : `95 or more after ${when[at]}`, big)); });
        const first = k => { const at = NARROW[k][w].findIndex(v => v > 94); return at < 0 ? 999 : when[at]; }, [a, b, c] = ["turn", "quiet", "fresh"].map(first); say.textContent = a < b && a < c ? "The turned model keeps the most, so it recovers first." : a < c ? "Either way of cutting recovers before a fresh model is ready." : a === 999 && c === 999 ? "This width is too narrow to learn all capitals in 300 steps." : "So little is left that a fresh start does as well or better.";
      }
      draw();
    };
    // Finale: a whole recipe
    views.recipe = ({ el }) => {
      const o = { w: 4, per: "row", how: "nearest", a: 6, calm: "plain", kv: 4, kvWay: "token" }, rows = [["weights", "how", ["nearest", "trimmed", "up or down", "loud first", "absorb"]], ["one scale per", "per", ["table", "row", "16"]], ["inputs", "calm", ["plain", "split", "smooth", "turn"]], ["cache: one scale per", "kvWay", ["token", "channel"]]].map(([t, k, list]) => { const [b, set] = pick(list, v => { o[k] = v; draw(); }); b.prepend(h("span", "", t + ":")); return [b, () => set(o[k])]; });
      const ks = [["weight bits", "w", [3, 4, 5, 8]], ["input bits", "a", [4, 5, 6, 8]], ["cache bits", "kv", [2, 3, 4, 8]]].map(([t, k, l]) => steps(l, t, () => o[k], v => { o[k] = v; draw(); })), [svg, say] = board(el, 176, ...rows.map(r => r[0]), box(...ks.map(k => k[0])));
      const work = soon(say, () => { const q = ask(true, { ...o }), k = known(q), kb = sizeKB(loudModel(), o.w, o.per), okSize = kb <= 23, okA = o.a <= 6, okC = o.kv <= 4; svg.replaceChildren(); answers(svg, q, 6, 24, 21, 21, 15, t => { say.textContent = t; }); svg.append(words(6, 14, `${k} of 100 capitals right`, big), words(360, 14, "the goal", big)); [[`at least 95 right: ${k}`, k >= 95], [`weights at most 23 KB: ${kb.toFixed(1)} KB`, okSize], [`inputs at most 6 bits: ${o.a}`, okA], [`cache at most 4 bits: ${o.kv}`, okC]].forEach(([t, ok], i) => svg.append(words(360, 44 + 26 * i, ok ? "✓" : "✗", { style: `fill:${ok ? T.good : T.bad};font-size:16px;font-weight:700` }), words(384, 44 + 26 * i, t, { style: "font-size:14px" })));
        say.textContent = k >= 95 && okSize && okA && okC ? `✓ Solved: about a quarter of the size, and ${k} capitals survive.` : k < 20 ? "Almost everything is lost. Which part is to blame? Set the other two to 8 bits to find out." : k < 95 ? `Mistakes: ${slips(q)}.` : "The model works, but a limit is broken."; });
      function draw() { rows.forEach(r => r[1]()); ks.forEach(k => k[1]()); work(); } draw();
    };
    export default { render({ model, el }) { views[model.get("mode")]({ el }); } };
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
    .bd .face { fill: light-dark(#f5f6f8, #1d2125); stroke: #8a8f98; stroke-width: 1.3; }
    .bd .slot { fill: #8a8f98; fill-opacity: .14; }
    .bd .eq { font-size: 17px; font-weight: 600; }
    .bd .bar span { opacity: .75; } .bd .bar button { padding: 3px 8px; }
    .bd [role=button]:focus-visible { outline: 2px solid #8b5cf6; }
    """


@app.class_definition(hide_code=True)
class Lab(anywidget.AnyWidget):
    """The live pictures; `mode` says which one."""

    _esm = BASE + CORE
    _css = CSS
    mode = traitlets.Unicode("ruler").tag(sync=True)


@app.function(hide_code=True)
def lab(mode):
    return mo.ui.anywidget(Lab(mode=mode))


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def judge(source):
    """Round a few tables with the reader's function."""
    try:
        scope = {}
        exec(source, scope)  # noqa: S102
        shrink = scope["shrink"]
        loud = shrink([[0.1, -0.07, 0.03], [10.0, 4.0, -7.0]], 4)
        zero = shrink([[0.0, 0.0], [1.0, -1.0]], 4)
        fine = shrink([[1.0, 0.5, -0.25, 0.1]], 8)
        tests = {
            "a row of small weights survives next to a row of large ones": max(
                abs(a - b) for a, b in zip(loud[0], [0.1, -0.07, 0.03], strict=True)
            )
            <= 0.1 / 14 + 1e-9,
            "the large row is still right": max(
                abs(a - b) for a, b in zip(loud[1], [10, 4, -7], strict=True)
            )
            <= 10 / 14 + 1e-9,
            "a row of zeros stays zero": list(zero[0]) == [0, 0],
            "8 bits are almost exact": max(
                abs(a - b) for a, b in zip(fine[0], [1, 0.5, -0.25, 0.1], strict=True)
            )
            <= 1 / 254 + 1e-9,
            "4 bits give at most 15 different marks": len(
                {round(v, 9) for v in shrink([[i / 50 for i in range(-50, 51)]], 4)[0]}
            )
            <= 15,
        }
    except Exception as problem:  # noqa: BLE001
        return f"✗ `{type(problem).__name__}: {problem}`"
    rows = "\n".join(f"- {'✓' if ok else '✗'} {name}" for name, ok in tests.items())
    if all(tests.values()):
        return rows + "\n\n**All right.** Every row has its own ruler now."
    return rows + "\n\n**Not yet.** Hint: who decides how long the ruler is, and what if that is 0?"


@app.cell(hide_code=True)
def _():
    _a = mo.md("""
    # Shrinking language models: quantization, its problems and every main fix

    **Quantization** stores the numbers of a model with fewer bits. A model with 70 billion weights needs 140 GB at 16 bits and 35 GB at 4. Done carelessly, it forgets everything. Here you shrink a **real, tiny language model** that knows 100 capitals, break it, and repair it with the methods used for the big ones.
    """)
    _b = mo.mermaid("""
    graph LR
        A["1. A ruler with<br/>few marks"] -->|"small errors<br/>add up"| B["2. What<br/>goes wrong"]
        B -->|"errors can<br/>be steered"| C["3. Round for<br/>the output"]
    """)
    _c = mo.mermaid("""
    graph LR
        C["3. Round for<br/>the output"] -->|"unless loud numbers<br/>spoil the ruler"| D["4. Tame<br/>loud numbers"]
        D -->|"still too<br/>few marks?"| E["5. Train<br/>for it"]
    """)
    _d = mo.mermaid("""
    graph LR
        E["5. Train<br/>for it"] -->|"why not from<br/>the start?"| G["6. Round while<br/>training"]
        G -->|"ship<br/>the result"| H["7. GGUF:<br/>the file"]
    """)
    _e = mo.mermaid("""
    graph LR
        H["7. GGUF:<br/>the file"] -->|"why store<br/>some at all?"| I["8. Remove<br/>weights"]
        I -->|"combine<br/>all"| F["Finale:<br/>your recipe"]
    """)
    mo.vstack([_a, _b, _c, _d, _e])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: bits": mo.md(r"""
    One **bit** is a 0 or a 1. With $b$ bits you can tell $2^b$ things apart: 2 bits give 4, 4 bits give 16, 8 bits give 256. Eight bits are one **byte**.

    Model weights are usually trained with 16 bits each. Fewer bits mean less memory, and often more speed, because a chip spends much of its time fetching weights.
    """),
            "Optional refresher: weights, inputs and layers": mo.md(r"""
    A language model is a chain of **layers**. The heart of a layer is a table of numbers, the **weights** $W$. It turns a list of inputs $x$ into outputs: each output is $w_1 x_1 + w_2 x_2 + \dots$ with the weights of one row.

    Example: the row $(2, -1)$ and the input $(3, 4)$ give $2 \cdot 3 - 1 \cdot 4 = 2$. One position in the input list is called a **channel**.

    The weights are fixed after training. The inputs are new for every word.
    """),
            "Optional refresher: averages of squares": mo.md(r"""
    $E[X]$ is the **average** of $X$ over many cases. To measure errors we use the average of their squares, so that plus and minus don't hide each other.

    If two errors are unrelated and 0 on average, the average of their product is 0, so their squared errors simply add up. If they are related, they can add up faster, or cancel.
    """),
            "Optional refresher: the lowest point of a parabola": mo.md(r"""
    $a t^2 + 2 b t + c$ with $a > 0$ is a parabola that opens upwards. Write it as $a\left(t + \frac ba\right)^2 + c - \frac{b^2}a$. The square can't be negative, so the lowest point is at $t = -\frac ba$, with the value $c - \frac{b^2}a$.
    """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. A ruler with few marks

    With 3 bits, a weight must sit on one of a few **marks**. All marks are multiples of one number, the **scale**, so we store small whole numbers plus that scale. **Drag the purple handle, then make one weight larger.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("ruler")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: one more bit, a quarter of the error**"),
            proof(
                [
                    (
                        r"w=q+e,\quad |e|\le\tfrac S2",
                        "Marks are S apart. Rounding to the nearest one q is off by at most half a step.",
                    ),
                    (
                        r"E[e^2]=\frac1S\int_{-S/2}^{S/2}e^2\,de",
                        "Assume: e is spread evenly over the step. That is nearly true when steps are small.",
                    ),
                    (r"=\frac{S^2}{12}", "The average squared error depends only on the step."),
                    (r"S\approx\frac{2R}{2^b}", "b bits give about 2ᵇ marks between −R and R."),
                    (
                        r"E[e^2]\approx\frac{R^2}{3\cdot4^b}",
                        "One more bit: a quarter of the error. But twice the range R: four times the error.",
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
    That last line explains most of this page. Bits are expensive, so nearly every method tries to **shrink the range** or to **make errors harmless**.

    | Marks | Where they sit | Used for |
    | --- | --- | --- |
    | even (INT4, INT8) | equal steps | simplest and fastest; weights and inputs |
    | tiny floats (FP4, FP8) | dense near 0 | recent chips, with one scale per small block ([MXFP4](https://arxiv.org/abs/2310.10537)) |
    | bell ([NF4](https://arxiv.org/abs/2305.14314)) | equally many bell-curve weights per mark | fine-tuning on top of a 4-bit model |
    | chosen by the weights | where k-means puts them | smallest error, but every weight must be looked up |

    ## 2. What goes wrong

    Now round **all** weights inside the model. It answers letter by letter. **Lower the bits, and read the wrong answers.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("quiz")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    One scale for a whole table fails first: its largest weight stretches the ruler for everybody. With one scale per row, or per 16 weights, each ruler is as short as it can be.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: many scales cost almost nothing**"),
            proof(
                [
                    (r"y=\sum_j w_jx_j", "One output of a layer."),
                    (
                        r"w_j\approx s_g\,q_j",
                        "Weight j sits in group g. Store a small whole number q and the scale s of its group.",
                    ),
                    (
                        r"y\approx\sum_g s_g\sum_{j\in g}q_jx_j",
                        "The scale is the same within a group, so it moves in front.",
                    ),
                    (
                        r"\text{bits per weight}=b+\frac{16}{g}",
                        "One 16-bit scale is shared by g weights. For g = 128, that is only 0.125 bits more.",
                    ),
                ],
                200,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    What can go wrong, in big models too:

    | Problem | Why | Fix |
    | --- | --- | --- |
    | Sudden collapse | errors of many layers add up; OPT-175B went from a perplexity (lower is better) of 8.34 to 10.54 at 4 bits and about 7,300 at 3 | better rounding (section 3) |
    | One large weight or row ruins the rest | it sets a shared scale | small groups, trimming |
    | Loud input channels | [about 0.1% of the inputs](https://arxiv.org/abs/2208.07339) are far larger, and the model needs them | split, smooth, turn (section 4) |
    | A single vital weight | removing [one "super weight"](https://arxiv.org/abs/2411.07191) can destroy a model | keep it at 16 bits |
    | Long texts | the memory for past words grows too | round the cache (section 4) |
    | Highly trained models suffer more | [more training data packs more into each weight](https://arxiv.org/abs/2411.04330) | more bits, or train for it (section 5) |
    | Good scores, changed behaviour | in [one audit](https://arxiv.org/abs/2606.10154), some models kept their quality but refused harmful requests 12–68 points less often | test behaviour again after rounding |
    | Hidden traps | a model can be built to [misbehave only once it is rounded](https://arxiv.org/abs/2505.23786) | trust the source, test the rounded file |

    ## 3. Round for the output, not for the weight

    Plain rounding moves every weight as little as possible. But nobody sees the weights, only the **output**. **Drag the blue dot and change how alike both inputs are.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("cancel")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: let the next weight absorb the error**"),
            proof(
                [
                    (
                        r"E[(e_1x_1+e_2x_2)^2]",
                        "The output's squared error, if weight 1 is off by e₁ and weight 2 by e₂.",
                    ),
                    (
                        r"=H_{11}e_1^2+2H_{12}e_1e_2+H_{22}e_2^2",
                        "Multiply out. H₁₂ is the average of x₁x₂: how strongly the two inputs agree.",
                    ),
                    (
                        r"e_2=-\frac{H_{12}}{H_{22}}\,e_1",
                        "Weight 1 is rounded, so e₁ is fixed. In e₂ this is a parabola: take its lowest point.",
                    ),
                    (
                        r"\text{error}=\left(H_{11}-\frac{H_{12}^2}{H_{22}}\right)e_1^2",
                        "Never more than the H₁₁e₁² without a correction. Related inputs save the most.",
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
    [GPTQ](https://arxiv.org/abs/2210.17323) does this for whole tables: round one column, correct all columns that are still free, continue. At the end the last weights have nobody left to absorb their error, so it is not perfect, but it took OPT-175B at 3 bits from 7,300 back to 8.68.

    [AdaRound](https://arxiv.org/abs/2004.10568) asks the same question differently: for each weight, **up or down**? [AWQ](https://arxiv.org/abs/2306.00978) looks at the inputs first:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: protect the weights of loud inputs**"),
            proof(
                [
                    (
                        r"wx=(ws)\cdot\frac xs",
                        "Multiply a weight by s and divide its input by s. Nothing changes.",
                    ),
                    (
                        r"(ws+e)\cdot\frac xs=wx+\frac{e\,x}{s}",
                        "Now round the larger weight. Its rounding error e reaches the output divided by s.",
                    ),
                    (
                        r"E\left[\left(\tfrac{ex}{s}\right)^2\right]=\frac{S^2}{12}\cdot\frac{E[x^2]}{s^2}",
                        "If the group's largest weight stays the same, so does the step S: the error falls by s².",
                    ),
                    (
                        r"s_j=(\text{loudness of }x_j)^{p},\ \ 0\le p\le1",
                        "Too large an s stretches the ruler for the others. So try several p and keep the best.",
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
    **Try every method on the model.** Start at 3 bits, then switch to loud inputs. Each try leaves a dot.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("methods")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    No method wins everywhere. "Absorb" and "up or down" profit from related inputs, "loud first" from loud ones, and "trimmed" needs no sample inputs at all.

    ### Rounding in pairs

    Below 3 bits, single marks run out. So round **several weights together**, to the nearest of a few points. **Move the marks.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("pairs")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    [AQLM](https://arxiv.org/abs/2401.06118) learns such lists for small groups of weights and adds up entries of several lists. [QuIP#](https://arxiv.org/abs/2402.04396) first turns the weights at random so that they look like a round cloud, and then uses the densest packing of balls in 8 dimensions as its marks.

    ## 4. Tame loud numbers

    To calculate quickly, the **inputs** must be rounded too. Big models have a few channels that are far louder than the rest. To copy this, I made 2 of our model's 48 channels up to 25 times louder and their weights smaller by the same factor, so its answers stay exactly the same. **Compare four ways.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("loud")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: smoothing keeps the output and shares the burden**"),
            proof(
                [
                    (
                        r"\sum_jw_jx_j=\sum_j(w_jf_j)\cdot\frac{x_j}{f_j}",
                        "Any factors f leave the output exactly as it was.",
                    ),
                    (
                        r"\text{ranges: }\ \frac{X_j}{f_j}\ \text{ and }\ W_jf_j",
                        "X is the loudest input of channel j, W its largest weight. One shrinks, the other grows.",
                    ),
                    (
                        r"\frac{X_j}{f_j}\cdot W_jf_j=X_jW_j",
                        "Their product can't be changed. So the larger of the two is smallest when both are equal.",
                    ),
                    (
                        r"f_j=\sqrt{X_j/W_j}",
                        "Both ranges become √(XW). This is SmoothQuant with equal shares.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a turn keeps the output and spreads the loudness**"),
            proof(
                [
                    (
                        r"(WQ^{T})(Qx)=W(Q^{T}Q)x=Wx",
                        "Q is a turn (rotation): turning back with its transpose undoes it. The output is exact.",
                    ),
                    (
                        r"|Qx|=|x|",
                        "A turn keeps the length. But before, one channel could hold all of it.",
                    ),
                    (
                        r"P(|(Qx)_j|>t|x|)\lesssim2e^{-nt^2/2}",
                        "After a random turn, every channel is one coordinate of a random direction among n.",
                    ),
                    (
                        r"\max_j|(Qx)_j|\approx|x|\sqrt{\tfrac{2\ln(2n)}{n}}",
                        "At this t, all n chances together are about 1. In most cases no channel is louder.",
                    ),
                    (
                        r"n=48:\ \approx0.44\,|x|",
                        "Our tiny model gains little, as the picture shows.",
                    ),
                    (
                        r"n=4096:\ \approx0.066\,|x|",
                        "A big model gains a lot: no channel is much louder than the others.",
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
    | Method | Loud channels are … | Price |
    | --- | --- | --- |
    | [LLM.int8()](https://arxiv.org/abs/2208.07339) | kept at 16 bits | a second, slower calculation |
    | [SmoothQuant](https://arxiv.org/abs/2211.10438) | divided, their weights multiplied | weights get a wider range |
    | [QuaRot](https://arxiv.org/abs/2404.00456) | spread by a fast random turn | some extra turning while it runs |
    | [SpinQuant](https://arxiv.org/abs/2405.16406) | spread by a **learned** turn | a short training; some turns are much better than others |

    ### The cache

    A model keeps a **key** and a **value** for every past word. For long texts this cache can outgrow the weights. Its keys have loud channels too, so the question is who shares a scale. **Switch between the two ways at 3 bits.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("cache")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    [KIVI](https://arxiv.org/abs/2402.02750) reaches 2 bits in big models this way. [TurboQuant](https://arxiv.org/abs/2504.19874) instead turns each vector at random, after which one fixed set of marks is nearly the best possible for any input.

    ## 5. Train for it

    So far the model was finished before we rounded it. **Quantization-aware training** lets it practise with rounded weights. But there is a catch: rounding is a staircase, and learning needs a slope. **Press "10 steps" with each slope.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("stairs")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: why the pretend slope arrives**"),
            proof(
                [
                    (
                        r"L(w)=(q(w)-g)^2",
                        "One weight with hidden value w, used as its nearest mark q(w). The goal is g.",
                    ),
                    (
                        r"\frac{dL}{dw}=2(q-g)\cdot\frac{dq}{dw}=0",
                        "A stair is flat, so dq/dw = 0. Honest learning stands still.",
                    ),
                    (
                        r"w\leftarrow w-\eta\cdot2(q-g)",
                        "Pretend that dq/dw = 1. This is the straight-through estimator.",
                    ),
                    (
                        r"q<g:\ \ w\text{ grows by }2\eta\,(g-q)>0",
                        "On one stair, every push is the same and never 0. So w must reach the next stair.",
                    ),
                    (
                        r"q^-\!\le g\le q^+",
                        "It climbs until the goal lies between the last two marks. There it stops or hops between them.",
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
    With many weights, the others learn to make up for one that hops. Compare the extreme case: only **−1, 0 and +1** per weight, times one scale per row.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("trained")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Three values carry $\log_2 3 \approx 1.58$ bits, hence "[1.58-bit models](https://arxiv.org/abs/2402.17764)", and multiplying by −1, 0 or +1 needs no multiplication. [LSQ](https://arxiv.org/abs/1902.08153) also learns the scales, [LLM-QAT](https://arxiv.org/abs/2305.17888) practises on texts the model wrote itself, and [ParetoQ](https://arxiv.org/abs/2502.02631) found that at 2 bits and below a model must really relearn, while at 3 or more it only adjusts.

    Many open models now come trained for few bits:

    | Model | Format |
    | --- | --- |
    | [gpt-oss](https://huggingface.co/openai/gpt-oss-20b) | post-trained with MXFP4 expert weights |
    | [Kimi K2 Thinking](https://huggingface.co/moonshotai/Kimi-K2-Thinking) | INT4, trained for it after pre-training |
    | [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3) | MXFP4 expert weights, MXFP8 inputs, trained for it |
    | [Gemma 3](https://arxiv.org/abs/2503.19786) | extra versions, typically 5,000 steps of practice |
    | [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | FP4 cache, one scale per 16 channels |

    ## 6. Round while training, from the very start

    Section 5 rounded for the last stretch. Could a model use few bits from its first step? Training makes thousands of **tiny updates**, and that is where rounding bites. **Compare three ways to store a weight.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("tiny")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: dice are right on average, nearest is not**"),
            proof(
                [
                    (
                        r"|u|<\tfrac S2:\ \ \text{nearest}(w+u)=w",
                        "A weight on a mark gets an update smaller than half a step. Nearest puts it back, every time.",
                    ),
                    (
                        r"w+u=m+pS,\quad 0\le p<1",
                        "Dice instead: m is the mark below, and p says how far we are towards the next one.",
                    ),
                    (r"P(\text{up})=p,\quad P(\text{down})=1-p", "The nearer mark is likelier."),
                    (
                        r"E=p(m+S)+(1-p)m=m+pS",
                        "The average is exactly w + u. No update is lost on average.",
                    ),
                    (
                        r"\text{variance}=p(1-p)S^2\le\tfrac{S^2}4",
                        "The price is noise. With equal p, N rounds drift by at most about √N · S/2 …",
                    ),
                    (
                        r"\frac{\sqrt N\,S/2}{N\,|u|}\to0",
                        "… while the real progress grows like N. So the noise matters less and less.",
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
    Two remedies follow. **Keep a precise copy** of every weight for the updates, and round only for use: that is section 5's hidden weight. Or **roll dice** ([stochastic rounding](https://arxiv.org/abs/1502.02551)) where no copy exists.

    The signals that flow backwards to compute the updates can be rounded too, and there dice help for the same reason. These curves were recorded while training our model from random weights, with a small learning rate. **Switch runs on and off.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("runs")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Signals too small for the format

    FP8 and FP16 have a second limit: a **smallest number**. Backward signals are tiny, because the loss averages over many words, and below that limit they become 0. The fix is **loss scaling**: multiply the loss by a big number S first. **Slide the signals into the green range.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("scale")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the scale changes nothing but the rounding**"),
            proof(
                [
                    (
                        r"\text{signal}=\frac{\partial L}{\partial x}",
                        "Every backward signal says how the loss L reacts to one number x.",
                    ),
                    (
                        r"\frac{\partial(S\,L)}{\partial x}=S\,\frac{\partial L}{\partial x}",
                        "S is a constant, so it multiplies every signal, in every layer.",
                    ),
                    (
                        r"S=2^k:\ \ \text{round}(S\,g)=S\,\text{round}(g)",
                        "Inside the normal range, a power of two changes only the exponent. No digit is lost.",
                    ),
                    (
                        r"|g|<\tfrac12m\ \Rightarrow\ \text{round}(g)=0",
                        "m is the smallest number. Without S, a signal under half of it is gone.",
                    ),
                    (
                        r"|S\,g|\ge m\ \Rightarrow\ \text{it survives}",
                        "With S it is kept. Divide by S in more bits, and the true update comes out.",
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
    Signals shrink as the model learns, so no fixed S is right for long. **Dynamic loss scaling** finds it: after an infinity, skip the step and halve S; after many good steps, double it. **Compare the recorded runs.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("auto")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    [FP16 training](https://arxiv.org/abs/1710.03740) needs this trick. BF16 doesn't, because its range is that of 32-bit numbers; [FP8](https://arxiv.org/abs/2209.05433) needs it too, and some networks even need a separate scale for each table. More in the [mixed precision lesson](https://armandli.github.io/curriculums/training-neural-networks/mixed_precision_training.html).

    ### How large models do it

    | Recipe | Weights used as | What keeps it stable |
    | --- | --- | --- |
    | [BitNet b1.58](https://arxiv.org/abs/2402.17764) | −1, 0, +1 from the first step, inputs at 8 bits | a precise copy and the pretend slope |
    | [DeepSeek-V3](https://arxiv.org/abs/2412.19437) | FP8 in most multiplications | small blocks with their own scale; sums kept in more bits |
    | [NVFP4 pre-training](https://arxiv.org/abs/2509.25149) | FP4, blocks of 16 | dice for the backward signals only, small random turns, about 15% of the layers in more bits |

    NVIDIA's 12-billion-weight model, trained this way on 10 trillion tokens, scored 62.58% on a hard test, against 62.62% with FP8. In their tests, dice for weights or inputs made training fail: there, the extra noise costs more than the average helps.

    ## 7. GGUF: the file on your laptop

    Programs such as llama.cpp and Ollama load models from a **GGUF** file. One file holds everything: settings, vocabulary and weights. This is a real one, built from our model. **Step through its fields, or save it.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("file")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The weights start at a multiple of 32 bytes, so a program can use them straight from the disk without copying them first. The settings of a real chat model also hold its chat template.

    ### How 256 weights are packed

    GGUF's names tell the format. **Q4** means 4 bits per weight, **_0** the old simple kind, **_K** the newer kind with **blocks inside blocks**: even the small scales are rounded, against one master scale. **Click weights, and switch the importance matrix on and off.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("block")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: the best scale and offset for a group**"),
            proof(
                [
                    (
                        r"x_i\approx s\,q_i+m",
                        "The q are whole numbers from 0 to 15. For fixed q, this is a straight line through points (q, x).",
                    ),
                    (
                        r"F=\sum_i w_i(s\,q_i+m-x_i)^2",
                        "The weighted error. The importance wᵢ says how much an error at weight i hurts.",
                    ),
                    (
                        r"m=\bar x-s\,\bar q",
                        "Bars are weighted averages. In m this is a parabola, and here is its lowest point.",
                    ),
                    (
                        r"s=\frac{\sum_iw_i(q_i-\bar q)(x_i-\bar x)}{\sum_iw_i(q_i-\bar q)^2}",
                        "Put m in: a parabola in s, and its lowest point.",
                    ),
                    (
                        r"q\ \to\ (s,m)\ \to\ q\ \to\dots",
                        "But q depends on s too. So llama.cpp tries about 20 to 40 rulers, fits each, and keeps the best.",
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
    Which importance is right? Section 3 gave the output's error as a sum over pairs, $\sum_{i,j} H_{ij} e_i e_j$. If we ignore pairs of different weights, $\sum_i H_{ii} e_i^2$ remains, and $H_{ii}$ is the **average squared input** of weight $i$. That is what the **importance matrix** (imatrix) records while the model reads sample texts.

    | Format | Inside | Bits per weight |
    | --- | --- | --- |
    | Q8_0 | 32 weights, one scale | 8.5 |
    | Q6_K | 16 groups of 16, scales at 8 bits | 6.5625 |
    | Q5_K | 8 groups of 32, scales and offsets at 6 bits | 5.5 |
    | Q4_K | the same, weights at 4 bits | 4.5 |
    | Q4_0 | 32 weights, one scale | 4.5 |
    | Q3_K | 16 groups of 16, scales at 6 bits | 3.4375 |
    | Q2_K | 16 groups of 16, scales and offsets at 4 bits | 2.625 |
    | IQ1 to IQ4 | newer kinds; the smallest ones look up groups of weights in a list, as in "rounding in pairs" | about 2 to 4.7 |

    The last letter of a file name such as **Q4_K_M** is a **mix**: S, M or L for small, medium or large. In Q4_K_M, sensitive tables in some layers get Q6_K and most others Q4_K, which makes [4.89 bits per weight](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) for Llama 3.1 8B: 4.58 GiB instead of 14.96.

    ## 8. Remove weights altogether

    Every format above still stores each weight. **Pruning** sets some to exactly 0, so they needn't be stored or multiplied. Which ones can go? **Remove more and more, and change the rule.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("prune")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | Rule | Idea | Known as |
    | --- | --- | --- |
    | small weights | size alone | magnitude pruning |
    | quiet weights | size × loudness of the input, section 7's importance | [Wanda](https://arxiv.org/abs/2306.11695) |
    | remove and mend | the weights that stay correct the output, as in GPTQ | [SparseGPT](https://arxiv.org/abs/2301.00774) |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: what one removed weight costs**"),
            proof(
                [
                    (
                        r"\min_e\ e^{T}He\quad\text{with}\ e_j=-w_j",
                        "e holds the changes of one row. Weight j must become 0; the others may move to help.",
                    ),
                    (
                        r"2He=\lambda u_j\ \Rightarrow\ e=\tfrac{\lambda}2R\,u_j",
                        "At the best point only direction j still pulls. uⱼ is 1 at place j, and R is the inverse of H.",
                    ),
                    (
                        r"e_j=-w_j\ \Rightarrow\ \tfrac{\lambda}2=-\frac{w_j}{R_{jj}}",
                        "Place j fixes the pull.",
                    ),
                    (
                        r"e=-\frac{w_j}{R_{jj}}R\,u_j",
                        "So this is how the other weights should move.",
                    ),
                    (
                        r"e^{T}He=\frac{w_j^2}{R_{jj}}",
                        "The cost that remains. SparseGPT removes the weights where it is smallest.",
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
    Without mending, the cost is $w_j^2 H_{jj}$: that is Wanda's rule. Mending is never worse, because $1/R_{jj} \le H_{jj}$ (Cauchy–Schwarz).

    ### Is it worth it?

    Zeros save space only if you know where they are. A map costs **1 bit per weight**, so at b bits, removing a share p pays off only if **p × b > 1**: more than 1/4 at 4 bits, more than 1/2 at 2 bits.

    In our model, **rounding wins clearly**: at a quarter of the size, 4-bit weights with "absorb" keep all 100 capitals, and pruning alone keeps none. A [wider comparison](https://arxiv.org/abs/2307.02973) also favours rounding in most cases. So round first, and prune to go further or to gain speed.

    Speed is harder still. Graphics cards multiply whole blocks, and scattered zeros don't help them. Hence the patterns:

    | Pattern | Speed | Price |
    | --- | --- | --- |
    | anywhere | needs special software | the smallest |
    | 2 of every 4 | some graphics cards use it | half must go, everywhere |
    | whole heads, hidden units or layers | always faster: the tables shrink | the largest per weight removed |

    ### Remove whole heads and hidden units

    A transformer is built from parts that work side by side: **heads** look back at earlier letters, **hidden units** each react to one pattern. Removing a part deletes its rows in one table and its columns in the next, so nothing is left to store. **Remove some, then mend.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("heads")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: how the other parts take over**"),
            proof(
                [
                    (
                        r"\text{output}=W_Kx_K+W_Gx_G",
                        "Split the numbers a table reads: K is kept, G is gone.",
                    ),
                    (
                        r"\text{mean}\,\|W_Kx_K+W_Gx_G-Vx_K\|^2\to\min",
                        "Look for a new table V that reads only what is kept and comes closest.",
                    ),
                    (
                        r"(W_K-V)H_{KK}+W_GH_{GK}=0",
                        "At the lowest point the slope is 0. H holds the average products of inputs, as in section 3.",
                    ),
                    (r"V=W_K+W_G\,H_{GK}\,(H_{KK})^{-1}", "Solve for V."),
                    (
                        r"x_G\approx H_{GK}\,(H_{KK})^{-1}\,x_K",
                        "Read it backwards: this is the best straight-line guess of the missing numbers from the kept ones.",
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
    So a part can go if the **others can predict it**. Parts that do something unique can't be replaced.

    That matches what was found in large models: [many heads can go, and some layers do with a single one](https://arxiv.org/abs/1905.10650), and the [specialised heads](https://arxiv.org/abs/1905.09418) are the ones to keep. [LLM-Pruner](https://arxiv.org/abs/2305.11627) removes linked rows and columns together in this way, then repairs the model with a short training.

    ### Remove whole layers

    A layer only **adds** to the signal that passes through: out = in + change. Skip it, and the signal still arrives. These are two deeper models with six layers. **Skip layers, and compare how the models were trained.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("layers")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The blue bar measures how far a layer turns the signal: 1 minus the cosine between what enters and what leaves. [ShortGPT](https://arxiv.org/abs/2403.03853) removes the layers with the smallest value. In our normal model it finds the last layer, the only one that can go; the others all turn the signal about equally, and each is needed.

    | Finding | Source |
    | --- | --- |
    | In some open models, up to half of the layers can go with little loss on question tests, mostly deep ones, after a short repair | [Gromov and others](https://arxiv.org/abs/2403.17887) |
    | Skipping random layers while training lets you choose the depth later | [LayerDrop](https://arxiv.org/abs/1909.11556) |

    ### Narrow the signal itself

    One number runs through every table: the **width of the signal**, here 48 channels. Remove a channel, and every table that reads or writes it loses a strip, from the letters to the answer. **Compare three ways to choose.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("thin")
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: a turn changes no answer**"),
            proof(
                [
                    (
                        r"Q^{T}Q=I",
                        "Q is a turn of the signal, as in section 4: it keeps lengths and angles.",
                    ),
                    (
                        r"W\,h=(W\,Q^{T})(Q\,h)",
                        "A table that reads the turned signal Qh can undo the turn in its own weights.",
                    ),
                    (
                        r"Q\,(h+W'a)=Q\,h+(Q\,W')\,a",
                        "A table that writes, W', is turned itself. Sums stay sums.",
                    ),
                    (
                        r"|Q\,h|=|h|",
                        "So the loudness step between layers, which divides by the length, gives the same too.",
                    ),
                    (
                        r"\text{answer}(Q)=\text{answer}",
                        "Every table is matched, so nothing changes, for any turn Q. We may pick the handiest.",
                    ),
                ],
                205,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.md("**Proof: which turn is the handiest**"),
            proof(
                [
                    (
                        r"\text{lost}=\text{mean}\,(q^{T}x)^2=q^{T}Hq",
                        "Dropping direction q (length 1) loses this much energy. H holds the average products.",
                    ),
                    (
                        r"H=\sum_i\lambda_i\,q_iq_i^{T}",
                        "The main directions of H, with energies λ sorted from large to small.",
                    ),
                    (
                        r"q^{T}Hq=\sum_i\lambda_i\,(q^{T}q_i)^2",
                        "Put it in. The squares add up to 1, so this is an average of the λ …",
                    ),
                    (
                        r"q^{T}Hq\ge\lambda_{\text{last}}",
                        "… and no average is below the smallest. So drop the last main direction first, then the next.",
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
    These are the **main directions** (principal components). After the turn, the kept channels say nothing about the dropped ones on average, so there is nothing left to mend.

    [SliceGPT](https://arxiv.org/abs/2401.15024) does this to large models, with a fresh turn for each layer. It removed up to 25% of the weights of Llama-2 70B and kept 99% of its scores. Why does it work at all? The signal of a trained model is **not equally wide in all directions**. Ours is so small that it uses nearly all 48.

    ### Cut, then train again

    The survivors can learn to fill the holes. These runs removed the smallest single weights and trained the rest on. **Choose how much was removed.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("again")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The same works for whole layers. Here the normal six-layer model loses the layers that turn the signal least, and races a fresh model of the same size. **Choose how many go.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("heal")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    And for a narrower signal:
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("regrow")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Large models do this too: [Minitron](https://arxiv.org/abs/2407.14679) cut a model of 15 billion weights to 8 and 4 billion and retrained it with the original as teacher, on up to 40 times fewer words than a fresh start. The [lottery ticket](https://arxiv.org/abs/1803.03635) paper found small subnetworks that learn alone, if they keep their starting values.

    Minitron also compared the directions of cutting. Right after the cut, removing heads and hidden units hurts less than narrowing the signal as well; after some training the order flips. Narrower models also beat shallower ones, again only after training.

    ## Finale: your recipe

    The model with loud channels must fit on a small device: weights at most 23 KB (from 84), inputs at most 6 bits, cache at most 4 bits. **Keep at least 95 capitals.**
    """)
    return


@app.cell(hide_code=True)
def _():
    lab("recipe")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Which method when?**

    | You have | Start with |
    | --- | --- |
    | a laptop and a finished model | a Q4_K_M GGUF file made with an importance matrix, or AWQ / GPTQ on a graphics card |
    | a server with many users | 8-bit weights and inputs (SmoothQuant, or FP8), then a rounded cache |
    | only 2–3 bits per weight | turned weights and grouped marks (QuIP#, AQLM) |
    | the means to train | quantization-aware training, for 4 bits and below; from scratch, FP8 first |
    | a need to fine-tune | NF4 weights, frozen, with small trainable additions (QLoRA) |

    Always compare the rounded model with the original on **your own** tasks.
    """)
    return


@app.cell(hide_code=True)
def _():
    def _cut(start, stop):
        return mo.md(
            "```python\n" + QUANT[QUANT.index(start) : QUANT.index(stop)].strip() + "\n```"
        )

    mo.vstack(
        [
            mo.md("### Use it yourself"),
            mo.md("**Rounding**"),
            mo.ui.tabs(
                {
                    "Nearest": _cut("def top_mark(", "def trimmed("),
                    "Trimmed": _cut("def trimmed(", "def output_error("),
                    "Loud first": _cut("def output_error(", "def absorb("),
                    "Absorb": _cut("def absorb(", "def smooth("),
                    "Smooth": _cut("def smooth(", "def turn("),
                    "Turn": _cut("def turn(", "def round_randomly("),
                }
            ),
            mo.md("**Training, files and removing**"),
            mo.ui.tabs(
                {
                    "Dice": _cut("def round_randomly(", "def pack_q4_0("),
                    "GGUF block": _cut("def pack_q4_0(", "def read_gguf("),
                    "Read a GGUF": _cut("def read_gguf(", "class LossScaler"),
                    "Loss scaler": _cut("class LossScaler", "def prune("),
                    "Prune": _cut("def prune(", "def drop_inputs("),
                    "Drop units": _cut("def drop_inputs(", "def main_turn("),
                    "Narrow": _cut("def main_turn(", "if __name__"),
                    "Try it": mo.md(
                        "```python\n" + QUANT[QUANT.index("if __name__") :].strip() + "\n```"
                    ),
                }
            ),
            mo.download(
                QUANT.encode(),
                filename="quant.py",
                label="Download quant.py",
                mimetype="text/x-python",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Your turn: one ruler is not enough

    This function rounds a table with one scale for all rows. A row of small weights is wiped out. **Repair it**, and mind a row of zeros.
    """)
    return


@app.cell(hide_code=True)
def _():
    attempt = mo.ui.code_editor(
        value=dedent("""
        def shrink(rows, bits):
            top = 2 ** (bits - 1) - 1
            scale = max(abs(v) for row in rows for v in row) / top
            return [[round(v / scale) * scale for v in row] for row in rows]
        """).strip(),
        language="python",
        min_height=110,
    )
    return (attempt,)


@app.cell(hide_code=True)
def _(attempt):
    mo.vstack([attempt, mo.md(judge(attempt.value))])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Check yourself

    Drag each answer to its case.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="Why does it work?",
            left=[
                "One more bit",
                "One scale per 128 weights",
                "GPTQ",
                "AWQ",
                "SmoothQuant",
                "A random turn",
                "KIVI",
                "The pretend slope",
                "Marks for pairs of weights",
                "Rounding by dice",
                "Q4_K's master scale",
                "An importance matrix",
                "Loss scaling",
                "Mending after pruning",
                "Skipping layers in training",
                "Turning before narrowing",
            ],
            right=[
                "no channel stays loud when the length is spread over all",
                "small equal pushes add up until a stair is crossed",
                "half the step, a quarter of the error",
                "weights that are still free correct the output",
                "no mark is wasted in an empty corner",
                "a loud key channel shares its scale only with itself",
                "the scale moves in front of the sum and costs 0.125 bits",
                "an enlarged weight brings its error to the output divided",
                "input and weight meet at equal ranges",
                "the survivors take over a removed weight's work",
                "errors at weights of loud inputs count more",
                "tiny updates survive on average",
                "the small scales are rounded too, so they need only 6 bits",
                "tiny signals move into the range of the format",
                "no layer becomes one that the model can't do without",
                "the last channels carry the least energy",
            ],
            correct_matches={
                0: 2,
                1: 6,
                2: 3,
                3: 7,
                4: 8,
                5: 0,
                6: 5,
                7: 1,
                8: 4,
                9: 11,
                10: 12,
                11: 10,
                12: 13,
                13: 9,
                14: 14,
                15: 15,
            },
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    <small>The model is a transformer with 47,088 weights and 2 layers, trained for this page; its 43,008 layer weights are the ones rounded here. It is scored on the 100 capitals it was trained on, and those also serve as sample inputs, so it shows what rounding destroys, not how well a model generalises. The methods are short versions written for this page: "up or down" uses a simple search instead of AdaRound's training, and the turn is a plain random rotation. The loud channels were added by rescaling, which is the case SmoothQuant undoes best. Steps marked ≈ and ≲ leave out small corrections. Figures for big models are their authors' own. Also used: [OBQ](https://arxiv.org/abs/2208.11580), [QuIP](https://arxiv.org/abs/2307.13304), [4 bits as a sweet spot](https://arxiv.org/abs/2212.09720), [massive activations](https://arxiv.org/abs/2402.17762), [straight-through estimator](https://arxiv.org/abs/1308.3432). The curves were recorded in PyTorch from one random start; a second start for the dice and nearest runs gave the same picture. Only the 12 layer tables are rounded there, and the runs with rounded signals also use 4-bit weights. The GGUF file follows the [specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) and standard readers open it, but llama.cpp can't run it, because it doesn't know this little architecture. Our rows are too short for the K formats, so the block picture treats each table as one long row, and its search for scales is a shorter form of [llama.cpp's](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c). The histograms leave out signals that are exactly 0 from the start. The loss scaling runs and histograms divide every signal by 256, as in a batch 256 times larger, and round only the signals; their scale starts high and doubles after 200 good steps, where PyTorch waits 2,000. Sizes after pruning count a map of 1 bit per weight (0.75 for 2 of every 4). SparseGPT is shortened to one pass with blocks of 16. Not covered: how the IQ formats build their lists, and how special chips use zeros. The narrowing uses one turn for the whole model, chosen from the average over all five places where the signal is read, and keeps the original loudness constant. The two six-layer models have 133,000 weights and were also trained for this page; all 64 choices of layers were tried in advance. A second random start gave the same picture.</small>
    """)
    return


if __name__ == "__main__":
    app.run()
