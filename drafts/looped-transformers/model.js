    // The trained looped models: one transformer block, about 37,000 numbers each, stored in 8 bits.
    const NAME = "ABCDEFGHIJKLMNOP";
    const PARTS = [["pos", 16, 64], ["note", 16, 64], ["n1", 1, 64], ["n2", 1, 64], ["qkv", 192, 64], ["o", 64, 64], ["up", 128, 64], ["upb", 1, 128], ["dn", 64, 128], ["dnb", 1, 64], ["n", 1, 64], ["head", 16, 64], ["sn", 1, 64]];
    const unpack = text => { const raw = atob(text.replace(/\s/g, "")), v = new DataView(Uint8Array.from(raw, c => c.charCodeAt(0)).buffer), W = {}; let at = 0;
      for (const [name, r, c] of PARTS) { const s = Array.from({ length: r }, (_, i) => v.getFloat32(at + 4 * i, true)); at += 4 * r; W[name] = Float64Array.from({ length: r * c }, (_, i) => v.getInt8(at + i) * s[Math.floor(i / c)]); at += r * c; } return W; };
    const erf = x => { const t = 1 / (1 + .3275911 * Math.abs(x)), y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-x * x); return x < 0 ? -y : y; };
    const gelu = x => .5 * x * (1 + erf(x / Math.SQRT2));
    const norm = (x, g) => { const y = new Float64Array(x.length); for (let i = 0; i < 16; i++) { let s = 0; for (let j = 0; j < 64; j++) s += x[i * 64 + j] ** 2; s = Math.sqrt(s / 64 + 1e-7); for (let j = 0; j < 64; j++) y[i * 64 + j] = x[i * 64 + j] / s * g[j]; } return y; };
    const apply = (W, x, r, c, bias) => { const y = new Float64Array(16 * r); for (let i = 0; i < 16; i++) for (let a = 0; a < r; a++) { let s = bias ? bias[a] : 0; for (let b = 0; b < c; b++) s += W[a * c + b] * x[i * c + b]; y[i * r + a] = s; } return y; };
    const block = (W, x) => { const z = apply(W.qkv, norm(x, W.n1), 192, 64), m = new Float64Array(1024);
      for (let h = 0; h < 2; h++) for (let i = 0; i < 16; i++) { const e = []; for (let j = 0; j < 16; j++) { let s = 0; for (let k = 0; k < 32; k++) s += z[i * 192 + h * 32 + k] * z[j * 192 + 64 + h * 32 + k]; e.push(s / Math.sqrt(32)); } const top = Math.max(...e); let sum = 0; for (let j = 0; j < 16; j++) sum += e[j] = Math.exp(e[j] - top); for (let j = 0; j < 16; j++) for (let k = 0; k < 32; k++) m[i * 64 + h * 32 + k] += e[j] / sum * z[j * 192 + 128 + h * 32 + k]; }
      const a = apply(W.o, m, 64, 64), y = x.map((v, i) => v + a[i]), f = apply(W.dn, apply(W.up, norm(y, W.n2), 128, 64, W.upb).map(gelu), 64, 128, W.dnb); return y.map((v, i) => v + f[i]); };
    const LOOPS = {}, seen = new Map();
    // The answer for every box after each of T passes.
    const answers = (notes, T, kind) => { const key = kind + notes.join(), old = seen.get(key); if (old && old.length >= T) return old.slice(0, T); const W = LOOPS[kind] ??= unpack(WEIGHTS[kind]), e = new Float64Array(1024); notes.forEach((n, i) => { for (let j = 0; j < 64; j++) e[i * 64 + j] = W.pos[i * 64 + j] + W.note[n * 64 + j]; });
      let h = kind === "reread" ? new Float64Array(1024) : e; const out = []; for (let t = 0; t < T; t++) { h = norm(h, W.sn); if (kind === "reread") h = h.map((v, i) => v + e[i]); h = block(W, h); const s = apply(W.head, norm(h, W.n), 16, 64); out.push(Array.from({ length: 16 }, (_, i) => { let b = 0; for (let j = 1; j < 16; j++) if (s[i * 16 + j] > s[i * 16 + b]) b = j; return b; })); }
      if (seen.size > 60) seen.clear(); seen.set(key, out); return out; };
    // [end, hops] for each box; the end is -1 if the trail runs in a circle.
    const walk = notes => notes.map((_, i) => { let at = i, h = 0; while (notes[at] !== at && h < 17) { at = notes[at]; h++; } return h > 16 ? [-1, 0] : [at, h]; });
    // 3 to 5 trails, one usually much longer than the others, with a few side branches.
    const puzzle = seed => { const r = rng(seed + 1), order = [...Array(16).keys()].map(i => [r.u(), i]).sort((a, b) => a[0] - b[0]).map(p => p[1]), K = 3 + Math.floor(3 * r.u()), w = Array.from({ length: K }, () => r.u() ** 3 + .02), sum = w.reduce((a, b) => a + b), notes = Array(16).fill(0), last = [];
      order.forEach((me, k) => { if (k < K) { notes[me] = me; last[k] = me; return; } let u = r.u() * sum, t = 0; while (t < K - 1 && (u -= w[t]) > 0) t++; notes[me] = r.u() < .12 ? notes[last[t]] : last[t]; last[t] = me; }); return notes; };
