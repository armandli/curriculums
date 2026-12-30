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
# title = "From image to video: the papers that taught diffusion models to move"
# summary = "Line up flickering frames, find why video needs stronger noise, stream frames before the clip is done, then steer the result with tokens, text and a camera, paper by paper from 2021 to 2026."
# runtime = "wasm"
# ///

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="From image to video diffusion")

with app.setup:
    import sys
    from textwrap import dedent

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from marimo_learn import MatchingWidget
    from wigglystuff import FormulaAnimation

    # One meaning per colour, everywhere: blue = the video, orange = noise, green = good,
    # purple = what you choose, red = broken, grey = neutral.
    BASE = r"""
    const NS = "http://www.w3.org/2000/svg";
    const C = { plain: "#8a8f98", data: "#2f7fe0", noise: "#e8650a", guess: "#15a88a", now: "#a44bb3", bad: "#e0442e" };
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
    const path = pts => pts.map(p => p.map(v => v.toFixed(1)).join(",")).join(" ");
    const arrow = (g, x1, y1, x2, y2, color, w = 2) => {
      g.append(make("line", { x1, y1, x2, y2, stroke: color, "stroke-width": w }));
      const a = Math.atan2(y2 - y1, x2 - x1), h = 3 + 2 * w; if (Math.hypot(x2 - x1, y2 - y1) < 2) return;
      g.append(make("polygon", { fill: color, points: path([[x2, y2], [x2 - h * Math.cos(a - .5), y2 - h * Math.sin(a - .5)], [x2 - h * Math.cos(a + .5), y2 - h * Math.sin(a + .5)]]) }));
    };
    const rng = seed => { let s = (seed * 2654435761) >>> 0; const u = () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
      return { u, n: () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(6.283185307 * u()) }; };
    // Run `tick` on a timer until it returns false. Returns a stop function.
    const loop = (tick, ms) => { let id = setInterval(() => { if (tick() === false) stop(); }, ms); const stop = () => { clearInterval(id); id = 0; }; return stop; };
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
    .pg .handle:focus { outline: 2px solid #a44bb3; outline-offset: 2px; }
    .pg .knobs { display: flex; flex-wrap: wrap; gap: 6px 22px; margin: 4px 0 8px; }
    .pg .knobs label { display: flex; align-items: center; gap: 7px; }
    .pg .knobs input { width: 120px; accent-color: #a44bb3; }
    .pg .knobs b { min-width: 44px; font-variant-numeric: tabular-nums; }
    .pg button { font: inherit; color: inherit; background: none; cursor: pointer; border: 1px solid #8a8f9888; border-radius: 6px; padding: 3px 10px; }
    .pg button[aria-pressed=true] { background: #a44bb333; border-color: #a44bb3; }
    .pg button:disabled { opacity: .35; cursor: default; }
    .pg .bar { display: flex; flex-wrap: wrap; gap: 7px; margin: 4px 0 8px; align-items: center; }
    .pg .say { min-height: 2.9em; line-height: 1.45; margin: 6px 0; }
    """

    # The toy world: a screen of one row with 32 pixels, videos of 16 frames, and the exact best
    # denoiser. It weighs every possible clean video by how well it explains the noisy one.
    WORLD = r"""
    const N = 32, T = 16, wrap = v => ((Math.round(v) % N) + N) % N;
    const SPRITES = { ball: [.5, 1, 1, .5], pair: [1, .3, 0, 0, .3, 1], block: [1, 1, 1, 1, 1, 1, 1] };
    const ROWS = Object.fromEntries(Object.entries(SPRITES).map(([k, s]) => [k, Array.from({ length: N }, (_, p) => { const r = new Float64Array(N); s.forEach((v, i) => { r[wrap(p + i - (s.length >> 1))] = v; }); return r; })]));
    const range = (n, f) => Array.from({ length: n }, (_, i) => f(i));
    const PATHS = { slide: range(N, a => [-2, -1, 1, 2].map(v => range(T, t => wrap(a + v * t)))).flat(), swing: range(N, a => [0, 4, 8, 12].map(h => range(T, t => wrap(a + 5 * Math.sin((t + h) * Math.PI / 8))))).flat() };
    const soft = l => { const m = Math.max(...l), e = l.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
    // x: noisy frames, lv: noise level of each frame (0 clean, 1 pure noise).
    const guess = (x, lv, { sprite, motion, blend, causal }) => { const rows = ROWS[sprite], s = SPRITES[sprite], h = s.length >> 1, G = s.reduce((a, v) => a + v * v, 0), paths = PATHS[motion];
      const E = x.map((f, t) => { const n = Math.max(lv[t], 1e-3), k = 1 - lv[t]; return range(N, p => { let d = 0; s.forEach((v, i) => { d += v * f[wrap(p + i - h)]; }); return (k * d - k * k * G / 2) / (n * n); }); });
      const paint = P => { const r = new Float64Array(N); P.forEach((w, p) => { if (w > 1e-6) s.forEach((v, i) => { r[wrap(p + i - h)] += w * v; }); }); return r; };
      const place = (w, t) => { const P = new Float64Array(N); paths.forEach((q, k) => { P[q[t]] += w[k]; }); return paint(P); };
      const alone = blend < 1 ? E.map(e => paint(soft(e))) : null; let video = null;
      if (blend > 0) { const sum = new Array(paths.length).fill(0), add = t => paths.forEach((q, k) => { sum[k] += E[t][q[t]]; });
        if (causal) video = x.map((_, t) => { add(t); return place(soft(sum), t); }); else { x.forEach((_, t) => add(t)); const w = soft(sum); video = x.map((_, t) => place(w, t)); } }
      return x.map((_, t) => Float64Array.from({ length: N }, (_, i) => blend * (video ? video[t][i] : 0) + (1 - blend) * (alone ? alone[t][i] : 0))); };
    const noise = (r, share) => { const c = range(N, () => r.n()); return range(T, () => Float64Array.from({ length: N }, (_, i) => Math.sqrt(share) * c[i] + Math.sqrt(1 - share) * r.n())); };
    // One straight step from noise levels a to levels b.
    const move = (x, a, b, D) => x.map((f, t) => a[t] <= 0 ? f : f.map((v, i) => b[t] / a[t] * v + (1 - b[t] / a[t]) * D[t][i]));
    const where = (f, sprite) => { let best = 1e9, at = 0; ROWS[sprite].forEach((r, p) => { let d = 0; for (let i = 0; i < N; i++) d += (r[i] - f[i]) ** 2; if (d < best) { best = d; at = p; } }); return at; };
    const jump = (x, sprite) => { const p = x.map(f => where(f, sprite)); let s = 0; for (let i = 1; i < p.length; i++) { const d = Math.abs(p[i] - p[i - 1]); s += Math.min(d, N - d); } return s / (p.length - 1); };
    // Rows of pixels as a picture: blue above 0, orange below 0.
    const film = (rows, w, h) => { const c = document.createElement("canvas"), n = rows[0].length; c.width = n; c.height = rows.length; c.style.cssText = `width:${w}px;height:${h}px;max-width:100%;image-rendering:pixelated;border-radius:4px;display:block;background:#8a8f9822`;
      const g = c.getContext("2d"); rows.forEach((r, y) => { for (let i = 0; i < n; i++) { const v = r[i], a = Math.min(1, Math.abs(v)); g.fillStyle = v > 0 ? `rgba(47,127,224,${a})` : `rgba(232,101,10,${a})`; g.fillRect(i, y, 1, 1); } }); return c; };
    const panel = (title, ...nodes) => { const d = div(""), b = document.createElement("b"); b.textContent = title; b.style.cssText = "display:block;margin-bottom:4px"; d.append(b, ...nodes); return d; };
    const choose = (model, key, list) => list.map(([v, t]) => [v, button(t, () => { model.set(key, v); model.save_changes(); })]);
    const press = (list, now) => list.forEach(([v, b]) => b.setAttribute("aria-pressed", v === now));
    const flat = () => { const r = div("bar"); r.style.alignItems = "flex-start"; r.style.gap = "26px"; return r; };
    """

    # Chance that the best denoiser knows where the ball is, for 1 to 16 frames, against
    # ln(noise / signal). Measured on 3,000 noisy videos per point.
    CURVES = '{"lo": [-2.0, -1.85, -1.7, -1.55, -1.4, -1.25, -1.1, -0.95, -0.8, -0.65, -0.5, -0.35, -0.2, -0.05, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.45, 1.6], "c": {"1": [1.0, 0.997, 0.991, 0.974, 0.934, 0.876, 0.793, 0.703, 0.592, 0.494, 0.372, 0.283, 0.209, 0.156, 0.116, 0.091, 0.07, 0.061, 0.052, 0.046, 0.041, 0.039, 0.037, 0.035, 0.034], "2": [1.0, 0.998, 0.997, 0.988, 0.964, 0.928, 0.871, 0.796, 0.695, 0.607, 0.5, 0.385, 0.303, 0.229, 0.176, 0.127, 0.095, 0.077, 0.064, 0.055, 0.047, 0.042, 0.04, 0.037, 0.036], "4": [1.0, 1.0, 1.0, 1.0, 1.0, 0.999, 0.995, 0.98, 0.944, 0.883, 0.788, 0.674, 0.537, 0.404, 0.286, 0.215, 0.147, 0.11, 0.083, 0.066, 0.053, 0.048, 0.043, 0.04, 0.037], "8": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.997, 0.991, 0.967, 0.928, 0.864, 0.755, 0.633, 0.49, 0.342, 0.233, 0.166, 0.108, 0.079, 0.061, 0.051, 0.045, 0.04], "16": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.998, 0.994, 0.978, 0.948, 0.888, 0.804, 0.675, 0.547, 0.396, 0.269, 0.182, 0.122, 0.089, 0.066, 0.053]}}'

    # name, year, month, lane, was missing, idea, evidence, link. Numbers are from the papers.
    PAPERS = [
        ["Video Diffusion Models", 2022, 4, 1, "Image diffusion worked, but nobody had shown good diffusion videos.", "Keep the image network and add attention over time after each attention over space. Switch it off, and the same network trains on images.", "Adding 8 single images to each training video cut FVD from 202 to 58.", "2204.03458"],
        ["Make-A-Video", 2022, 9, 1, "Videos with good captions are scarce.", "Learn looks and words from captioned images, and motion from videos without captions. New time layers start as 'do nothing'.", "Zero-shot FVD on UCF-101: 367, against 702 for CogVideo.", "2209.14792"],
        ["Imagen Video", 2022, 10, 1, "Long, sharp videos don't fit in one network.", "A relay of 7 models: a small video first, then more frames and more pixels in turns. Predicting v (a mix of noise and picture) avoids colours that drift between frames.", "1280 × 768 at 24 frames per second, 11.6 billion weights in total.", "2210.02303"],
        ["Video LDM", 2023, 4, 1, "Working on pixels is expensive.", "Insert time layers into a frozen latent image model (Stable Diffusion), and train only those. The picture decoder must learn time too, or it flickers.", "Training the decoder on video cut its FVD from 391 to 33.", "2304.08818"],
        ["PYoCo", 2023, 5, 1, "Frames of one video are alike, but their noise was unrelated.", "Share part of the noise between frames. The best amount was about half.", "In a test on UCF-101, FVD fell from 567 to 337.", "2305.10474"],
        ["AnimateDiff", 2023, 7, 1, "Every custom image model needed its own video training.", "Train one motion module and plug it into any image model with the same base.", "One module animates cartoon, painting and photo models, without retraining them.", "2307.04725"],
        ["Stable Video Diffusion", 2023, 11, 3, "Raw video data is full of cuts, still scenes and text.", "Clean the data first, train in three stages (images, many videos, a few excellent ones), and shift training towards more noise.", "Zero-shot FVD on UCF-101: 242, against 551 for Video LDM.", "2311.15127"],
        ["W.A.L.T", 2023, 12, 2, "Video models were U-Nets that saw time through narrow layers.", "A transformer on codes from a causal compressor, which treats an image as a one-frame video. Attention stays inside small space-time windows.", "Leading results on video (UCF-101, Kinetics-600) and image (ImageNet) tests.", "2312.06662"],
        ["Sora", 2024, 2, 2, "Models were tied to one length and one shape.", "Cut compressed videos into spacetime patches, treat them like words, and scale up a diffusion transformer. Any length or shape becomes a list of patches.", "Report without architecture details or test scores; it says quality improves markedly with computing power.", "https://openai.com/index/video-generation-models-as-world-simulators/"],
        ["Diffusion Forcing", 2024, 7, 4, "A model either makes all frames together, or one by one and unstably.", "Give every frame its own noise level in training. Then past frames can be clean while future ones are still noise.", "Stable game videos of 1,000 frames, where the usual next-frame training broke down.", "2407.01392"],
        ["CogVideoX", 2024, 8, 2, "Split attention loses objects that move far.", "Every patch looks at every other, in space and time at once. A causal compressor (4 × 8 × 8) makes that affordable.", "10-second clips; split attention had a much higher FVD early in training and tended to collapse.", "2408.06072"],
        ["Movie Gen", 2024, 10, 3, "Old noise schedules never reached pure noise.", "Flow matching, 30 billion weights and an 8 × 8 × 8 compressor. Half of the 50 steps go to the very noisy start.", "People preferred flow matching over diffusion by 16.5 points on quality, all else being equal.", "2410.13720"],
        ["HunyuanVideo", 2024, 12, 3, "Nobody knew how large an open video model should be.", "Measure how quality grows with size and data, then train 13 billion weights with flow matching. Shift the steps towards noise.", "Shift 7 for 50 steps, and 17 for fewer than 20 steps.", "2412.03603"],
        ["CausVid", 2024, 12, 4, "You wait minutes before you see the first frame.", "A slow teacher that sees the whole clip trains a fast student that sees only the past, in 4 steps instead of 50.", "First frames after 1.3 seconds instead of 219, then 9.4 frames per second.", "2412.07772"],
        ["Wan", 2025, 3, 3, "Good open models needed very large computers.", "Flow matching with full attention, and a causal compressor that handles long videos piece by piece. Released in two sizes.", "The small model (1.3 billion weights) runs in 8.2 GB of graphics memory.", "2503.20314"],
        ["Self Forcing", 2025, 6, 5, "Streaming models train on perfect pasts, but run on their own.", "Let the model generate the whole video during training, and judge that video.", "17 frames per second. Frame by frame, it scores 84.3 on VBench, against 80.6 with noisy real pasts.", "2506.08009"],
        ["LTX-2", 2026, 1, 9, "Videos were silent.", "Two linked transformers, a large one for pictures and a small one for sound, clean up both together and look at each other.", "14 billion weights for video, 5 billion for sound, released openly.", "2601.03233"],
        ["Causal Forcing", 2026, 2, 5, "The teacher sees the future, but the student can't.", "First copy a teacher that sees only the past too, then continue as in Self Forcing.", "Moves 19% more than Self Forcing on VBench's motion score.", "2602.02214"],
        ["VideoGPT", 2021, 4, 6, "Language models only handle lists of symbols.", "Turn a video into a grid of tokens from a fixed list, then let a GPT write them one by one.", "As good as the best adversarial networks (GANs) of its day on a robot test, with simple training.", "2104.10157"],
        ["CogVideo", 2022, 5, 6, "Text-to-video from scratch was unaffordable.", "Start from a finished text-to-image token model, and tell it the frame rate in words.", "9.4 billion weights; probably the first large open text-to-video model.", "2205.15868"],
        ["Classifier-free guidance", 2022, 7, 7, "Models listened to text only halfheartedly.", "Guess once with the text and once without, then exaggerate the difference. Made for images; most video models adopted it.", "On its image test, more guidance gave clearer pictures but less variety.", "2207.12598"],
        ["Phenaki", 2022, 10, 6, "Clips had one length and one prompt.", "A causal token compressor for any length, and a new prompt for every part of the story.", "Videos of minutes, from training clips of 1.4 seconds.", "2210.02399"],
        ["MAGVIT", 2022, 12, 6, "Writing tokens one by one is slow.", "Hide tokens and learn to fill them in; then generate many at once, the surest first.", "12 rounds per clip, 60 times faster than one by one.", "2212.05199"],
        ["MAGVIT-v2", 2023, 10, 6, "Tokens lost detail, so diffusion looked better.", "A list of 262,144 tokens, made from simple yes/no numbers, and a causal compressor for images and video.", "Frame prediction on Kinetics-600: FVD fell from 9.9 to 4.3, against 16.2 for a diffusion model.", "2310.05737"],
        ["VideoPoet", 2023, 12, 6, "Every video task had its own model.", "One language model for text, picture, video and sound tokens, trained on many tasks together.", "Text to video, picture to video, editing and sound from the same model.", "2312.14125"],
        ["MotionCtrl", 2023, 12.2, 8, "Camera and objects were steered with one mixed signal.", "Two add-on modules: one takes the camera's position per frame, the other the paths of objects.", "Each can be trained separately, on data that has only one of the two.", "2312.03641"],
        ["CameraCtrl", 2024, 4, 8, "A few numbers per frame tell a pixel little about its view.", "Give every pixel its own ray (6 numbers) and add a plug-in module to a frozen video model.", "Turning error 1.18 against 1.41 for MotionCtrl, with Stable Video Diffusion as the base.", "2404.02101"],
        ["Emu3", 2024, 9, 6, "Understanding and generating needed different models.", "Only 'predict the next token', for text, pictures and video alike, trained from scratch.", "Competes with diffusion models of similar age on VBench.", "2409.18869"],
        ["AC3D", 2024, 11, 8, "Camera control made videos worse and scenes stiff.", "Find out when and where a model settles the camera: in the first 10% of the steps and the early layers. Steer only there.", "About 30% better camera following and 15% better pictures from the timing alone.", "2411.18673"],
        ["NOVA", 2024, 12, 6, "A fixed list of tokens throws detail away.", "Keep the order of a language model but drop the list: a small diffusion model draws each piece.", "VBench 80.1 with 0.6 billion weights.", "2412.14169"],
        ["GEN3C", 2025, 3.1, 8, "Models forget what they showed a moment ago.", "Estimate depth, keep a cloud of 3D points, and show the model that cloud from the new camera. It only fills the gaps.", "More precise camera control than earlier work, also in driving scenes.", "2503.03751"],
        ["ReCamMaster", 2025, 3.5, 8, "You can't film a scene again from elsewhere.", "Give the model the original video and a new camera path. Trained on 136,000 rendered videos with synchronized cameras.", "Re-shoots a given video along a new path.", "2503.11647"],
        ["CFG-Zero*", 2025, 3.8, 7, "Guidance exaggerates the model's early mistakes, too.", "Rescale the guess without text, and skip the very first steps, where flow matching models are least reliable.", "Better results than plain guidance on several models, including Wan 2.1.", "2503.18886"],
        ["UCPE", 2025, 12, 8, "Rays depend on where you put the origin, and lenses differ.", "Describe rays relative to each other inside attention, with lens bending included.", "Adds under 1% new weights to a finished model.", "2512.07237"],
    ]
    PAPERS.sort(key=lambda p: (p[1], p[2]))

    CODE = r'''
    """Turn an image diffusion transformer block into a video block. Needs PyTorch."""

    import torch
    import torch.nn.functional as F
    from torch import nn


    class MotionLayer(nn.Module):
        """Every patch looks at its own place in all frames. Starts by doing nothing."""

        def __init__(self, width, heads=4):
            super().__init__()
            self.norm = nn.LayerNorm(width)
            self.qkv = nn.Linear(width, 3 * width)
            self.out = nn.Linear(width, width)
            self.heads = heads
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, x):  # x: (videos, frames, patches, width)
            v, f, p, w = x.shape
            h = self.norm(x).transpose(1, 2).reshape(v * p, f, w)  # frames become the sequence
            q, k, val = self.qkv(h).view(v * p, f, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
            h = F.scaled_dot_product_attention(q, k, val)
            h = self.out(h.transpose(1, 2).reshape(v * p, f, w))
            return x + h.view(v, p, f, w).transpose(1, 2)


    class VideoBlock(nn.Module):
        """A frozen image block, followed by a new motion layer."""

        def __init__(self, image_block, width, heads=4):
            super().__init__()
            self.image_block = image_block.requires_grad_(False)
            self.motion = MotionLayer(width, heads)

        def forward(self, x):
            v, f, p, w = x.shape
            x = self.image_block(x.reshape(v * f, p, w)).view(v, f, p, w)  # frames are a batch of images
            return self.motion(x)


    def shift(t, s):
        """Move noise levels in [0, 1] towards 1 (pure noise). s = 1 changes nothing."""
        return s * t / (1 + (s - 1) * t)


    def shared_noise(shape, share=0.5, **where):
        """Noise for (videos, frames, ...): `share` is the correlation between frames."""
        common = torch.randn(shape[0], 1, *shape[2:], **where)
        return share**0.5 * common + (1 - share) ** 0.5 * torch.randn(shape, **where)


    def flow_matching_loss(model, video, s=5.0, per_frame=False):
        """per_frame=True gives every frame its own noise level, as in Diffusion Forcing."""
        v, f = video.shape[:2]
        t = torch.rand(v, f if per_frame else 1, device=video.device).expand(v, f)
        t = shift(t, s)
        level = t.view(v, f, *[1] * (video.ndim - 2))
        noise = torch.randn_like(video)
        noisy = (1 - level) * video + level * noise
        return F.mse_loss(model(noisy, t), noise - video)


    @torch.no_grad()
    def sample(model, noise, steps=20, s=5.0):
        """Walk from noise (t = 1) to a video (t = 0) in straight Euler steps."""
        x, times = noise, shift(torch.linspace(1, 0, steps + 1, device=noise.device), s)
        for now, after in zip(times[:-1], times[1:]):
            t = now.expand(x.shape[:2])
            x = x + (after - now) * model(x, t)
        return x


    def guided(model, text, no_text, w=5.0):
        """Classifier-free guidance: go w times as far as the text asks. Costs two calls per step."""

        def velocity(x, t):
            free = model(x, t, no_text)
            return free + w * (model(x, t, text) - free)

        return velocity


    def camera_rays(zoom, turn, place, height, width):
        """Six numbers per pixel (moment, direction) for every frame, as in CameraCtrl.

        zoom: focal length in pixels. turn: (frames, 3, 3), camera to world. place: (frames, 3).
        """
        v, u = torch.meshgrid(torch.arange(height) + 0.5, torch.arange(width) + 0.5, indexing="ij")
        ahead = torch.ones_like(u)
        look = torch.stack([(u - width / 2) / zoom, (v - height / 2) / zoom, ahead], dim=-1)
        d = torch.einsum("fij,hwj->fhwi", turn, look)
        d = d / d.norm(dim=-1, keepdim=True)
        o = place[:, None, None].expand_as(d)
        return torch.cat([torch.linalg.cross(o, d), d], dim=-1)  # (frames, height, width, 6)
    '''
    CODE = dedent(CODE).strip() + "\n"


@app.function(hide_code=True)
def proof(steps, height=205):
    """A derivation to step through."""
    return mo.ui.anywidget(
        FormulaAnimation(steps=[{"tex": tex, "note": note} for tex, note in steps], height=height)
    )


@app.function(hide_code=True)
def run_reader_code(source, name, calls, limit=20000):
    """Run the reader's function on each set of arguments; stops endless loops."""
    scope, steps = {"np": np}, 0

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
    """The lines of video_tools.py from one definition to another."""
    return CODE[CODE.index(start) : CODE.index(end) if end else None].strip()


@app.function(hide_code=True)
def picture(centre):
    """A frame of 32 pixels with a soft ball, for one centre or many."""
    gap = (np.arange(32) - np.asarray(centre, dtype=float)[..., None] + 16) % 32 - 16
    return np.exp(-(gap**2) / (2 * 1.6**2))


@app.function(hide_code=True)
def nearest_real(x):
    """For each frame: centre of the closest real frame, and the distance to it."""
    centres = np.arange(0, 32, 0.25)
    gap = ((x[:, None] - picture(centres)[None]) ** 2).sum(-1)
    return centres[gap.argmin(1)], np.sqrt(gap.min(1))


@app.function(hide_code=True)
def roll_out(model, x, frames, wobble, rng, level=0.0):
    """Let the model build each frame on its own last one, with a small slip per frame."""
    film = [x]
    for _ in range(frames - 1):
        x = np.clip(model(x, level) + wobble * rng.normal(size=x.shape), -1.5, 2.5)
        film.append(x)
    return np.stack(film)


@app.function(hide_code=True)
def train_next_frame(seed, wobble, kinds=("clean", "noisy", "own")):
    """Train a small network to draw the next frame, from three kinds of past."""
    rng = np.random.default_rng(seed)
    a, b, c = 0.6 * rng.normal(size=(100, 32)), rng.uniform(-1, 1, 100), 2 * rng.normal(size=100)

    def hidden(x, level):
        h = np.maximum(0, x @ a.T + b + np.reshape(level, (-1, 1)) * c)
        return np.concatenate([h, np.ones((len(x), 1))], axis=1)

    def fit(x, y, level=0.0):
        h = hidden(x, level)
        w = np.linalg.solve(h.T @ h + 1e-6 * len(x) * np.eye(h.shape[1]), h.T @ y)
        return lambda x, level=0.0: hidden(x, level) @ w

    centre = rng.uniform(0, 32, 800)
    past, following = picture(centre), picture(centre + 1)
    models = {"clean": fit(past, following)}
    if "noisy" in kinds:
        level = rng.uniform(0, 0.1, (800, 1))
        models["noisy"] = fit(past + level * rng.normal(size=past.shape), following, level)
    if "own" in kinds:
        model, xs, ys = models["clean"], [past], [following]
        for _ in range(4):
            own = roll_out(model, past[:40], 21, wobble, rng)[1:].reshape(-1, 32)
            xs.append(own)
            ys.append(picture(nearest_real(own)[0] + 1))
            model = fit(np.concatenate(xs), np.concatenate(ys))
        models["own"] = model
    return models


@app.class_definition(hide_code=True)
class Papers(anywidget.AnyWidget):
    """Key papers on a time line, one lane per idea. Click one for its contribution."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 312" }), say = div("say"); say.style.minHeight = "9.5em"; box.append(svg, say); el.append(box);
      const P = model.get("papers"), lanes = ["1 Add motion", "2 See everything", "3 More noise", "4 Stream", "5 Own mistakes", "6 Tokens", "7 Text", "8 Camera", "9 Sound"], X = (y, m) => 124 + (y - 2021 + (m - 1) / 12) * 115, Y = l => 26 + (l - 1) * 31;
      lanes.forEach((t, i) => svg.append(make("line", { x1: 120, x2: 735, y1: Y(i + 1), y2: Y(i + 1), class: "grid" }), make("text", { x: 4, y: Y(i + 1) + 4 }, t)));
      [2021, 2022, 2023, 2024, 2025, 2026].forEach(y => svg.append(make("line", { x1: X(y, 1), x2: X(y, 1), y1: 8, y2: 286, class: "grid" }), make("text", { x: X(y, 1) + 4, y: 304 }, y)));
      const go = i => { model.set("pick", clamp(i, 0, P.length - 1)); model.save_changes(); };
      const dots = P.map((p, i) => { const c = make("circle", { cx: X(p[1], p[2]), cy: Y(p[3]), r: 9, tabindex: 0, role: "button", "aria-label": p[0], style: "cursor:pointer" }); c.append(make("title", {}, p[0])); c.addEventListener("click", () => go(i)); c.addEventListener("keydown", e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); go(i + d); dots[clamp(i + d, 0, P.length - 1)].focus(); } if (e.key === "Enter") go(i); }); svg.append(c); return c; }), tag = make("text", { class: "big halo" }); svg.append(tag);
      const bar = div("bar"); bar.append(button("◀ Earlier", () => go(model.get("pick") - 1)), button("Later ▶", () => go(model.get("pick") + 1))); box.insertBefore(bar, say);
      const draw = () => { const k = model.get("pick"), p = P[k]; dots.forEach((c, i) => { c.setAttribute("fill", i === k ? C.now : i < k ? C.data : "#8a8f98"); c.setAttribute("r", i === k ? 9 : 6.5); });
        const right = X(p[1], p[2]) > 560; tag.textContent = p[0]; tag.setAttribute("x", X(p[1], p[2]) + (right ? -16 : 16)); tag.setAttribute("text-anchor", right ? "end" : "start"); tag.setAttribute("y", Y(p[3]) - 11);
        say.replaceChildren(); const line = (h, t) => { const d = div(""), b = document.createElement("b"); d.style.margin = "3px 0"; b.textContent = h + " "; d.append(b, t); say.append(d); };
        const a = document.createElement("a"); a.href = p[7].startsWith("http") ? p[7] : "https://arxiv.org/abs/" + p[7]; a.target = "_blank"; a.rel = "noopener"; a.textContent = `${p[0]} (${p[1]})`; a.style.cssText = "font-weight:700;color:inherit;text-decoration:underline"; say.append(a); line("Missing:", p[4]); line("Added:", p[5]); line("Evidence:", p[6]); };
      return listen(model, ["pick"], draw);
    } };
    """
    )
    _css = BASE_CSS
    papers = traitlets.List(PAPERS).tag(sync=True)
    pick = traitlets.Int(1).tag(sync=True)


@app.class_definition(hide_code=True)
class Screen(anywidget.AnyWidget):
    """A one-row screen plays a video; all its rows stacked make one picture."""

    _esm = (
        BASE
        + WORLD
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), row = flat(), left = div(""), right = div(""), say = div("say"); let at = 5, stop = null;
      const play = button("▶ Play", () => { if (stop) { stop(); stop = null; draw(); } else { stop = loop(() => { at = (at + 1) % T; draw(); }, 170); draw(); } }), mode = choose(model, "alone", [[false, "A real video"], [true, "Each frame drawn alone"]]); bar.append(play, ...mode.map(m => m[1]));
      const [kn, show] = knobs(model, [["speed", "Speed of the ball", -3, 3, 1, v => v + " px"], ["begin", "Start", 0, 31, 1, v => v]]); row.append(left, right); box.append(bar, kn, row, say); el.append(box);
      const draw = () => { show(); const alone = model.get("alone"), r = rng(12), rows = range(T, t => ROWS.ball[alone ? Math.floor(r.u() * N) : wrap(model.get("begin") + model.get("speed") * t)]); press(mode, alone); play.textContent = stop ? "❚❚ Pause" : "▶ Play";
        left.replaceChildren(panel(`The screen now (frame ${at + 1} of ${T})`, film([rows[at]], 320, 40)));
        const pic = film(rows, 320, 208), wrapBox = div(""); wrapBox.style.cssText = "position:relative;width:320px;max-width:100%"; const mark = div(""); mark.style.cssText = `position:absolute;left:0;right:0;top:${at * 13}px;height:13px;outline:2px solid ${C.now};border-radius:3px`; wrapBox.append(pic, mark); right.replaceChildren(panel("The whole video (time runs down)", wrapBox));
        say.innerHTML = alone ? "<b>Every single frame is perfect,</b> yet the video flickers: nothing connects one row to the next." : "<b>Motion is a line.</b> A slanted line is a moving ball, an upright one a ball at rest."; };
      const end = listen(model, ["alone", "speed", "begin"], draw); return () => { if (stop) stop(); end(); };
    } };
    """
    )
    _css = BASE_CSS
    alone = traitlets.Bool(False).tag(sync=True)
    speed = traitlets.Int(1).tag(sync=True)
    begin = traitlets.Int(6).tag(sync=True)


@app.class_definition(hide_code=True)
class Motion(anywidget.AnyWidget):
    """Generate a video with an image model, a motion layer blended in, and shared noise."""

    _esm = (
        BASE
        + WORLD
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), b1 = div("bar"), b2 = div("bar"), row = flat(), say = div("say"), K = 20, word = t => { const s = document.createElement("span"); s.textContent = t; return s; };
      const S = choose(model, "sprite", [["ball", "Balls"], ["pair", "Pairs of dots"], ["block", "Blocks"]]), M = choose(model, "motion", [["slide", "Sliding"], ["swing", "Swinging"]]);
      b1.append(word("Image model:"), ...S.map(s => s[1])); b2.append(word("Motion layer:"), ...M.map(s => s[1]), button("New noise", () => { model.set("seed", model.get("seed") + 1); model.save_changes(); }));
      const pc = v => Math.round(100 * v) + "%", [kn, show] = knobs(model, [["blend", "Motion layer blended in", 0, 1, .05, pc], ["share", "Noise shared by frames", 0, 1, .05, pc], ["step", "Cleaning step", 0, K, 1, v => `${v} of ${K}`]]); box.append(b1, b2, kn, row, say); el.append(box); let key = "", X = [];
      const draw = () => { show(); const o = { sprite: model.get("sprite"), motion: model.get("motion"), blend: model.get("blend") }, share = model.get("share"), k = JSON.stringify([o, share, model.get("seed")]); press(S, o.sprite); press(M, o.motion);
        if (k !== key) { key = k; let x = noise(rng(model.get("seed")), share); X = [x]; for (let i = 0; i < K; i++) { const a = Array(T).fill(1 - i / K), b = Array(T).fill(1 - (i + 1) / K); x = move(x, a, b, guess(x, a, o)); X.push(x); } }
        const at = model.get("step"), end = X[K], j = jump(end, o.sprite); row.replaceChildren(panel("Starting noise", film(X[0], 200, 208)), panel(at === K ? "Finished video" : `After ${at} steps`, film(X[at], 200, 208)), panel("Real videos look like this", film(range(T, t => ROWS[o.sprite][PATHS[o.motion][o.motion === "slide" ? 26 : 40][t]]), 200, 208)));
        say.innerHTML = `<b>The picture jumps ${j.toFixed(1)} pixels per frame${o.blend === 0 && share < 1 ? "; real ones move at most 2" : ""}.</b> ` + (share === 1 && o.blend === 0 ? "Same noise, same picture: the video is frozen. Shared noise makes frames agree, but it can't make them move." : o.blend === 0 ? "This is a pure image model: good pictures, no video. Blend in the motion layer." : j > 2 ? "The motion layer pulls, but not hard enough yet." : "Tracks appear, and the pictures stay as sharp as the image model makes them. Now swap the image model or the motion."); };
      return listen(model, ["sprite", "motion", "blend", "share", "step", "seed"], draw);
    } };
    """
    )
    _css = BASE_CSS
    sprite = traitlets.Unicode("ball").tag(sync=True)
    motion = traitlets.Unicode("slide").tag(sync=True)
    blend = traitlets.Float(0.0).tag(sync=True)
    share = traitlets.Float(0.0).tag(sync=True)
    step = traitlets.Int(20).tag(sync=True)
    seed = traitlets.Int(3).tag(sync=True)


@app.class_definition(hide_code=True)
class Reach(anywidget.AnyWidget):
    """Which patches can one patch look at? Click a patch, change the ball's speed."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 268" }), say = div("say"), P = 24, F = 9, w = 25, h = 25, x0 = 92, y0 = 22;
      const M = choose2("mode", [["split", "Split: own frame, then own place"], ["full", "Full: everything"]]); bar.append(...M.map(m => m[1]));
      function choose2(key, list) { return list.map(([v, t]) => [v, button(t, () => { model.set(key, v); model.save_changes(); })]); }
      const [kn, show] = knobs(model, [["speed", "Speed of the ball", 0, 4, 1, v => v ? `${v} patch${v > 1 ? "es" : ""}` : "still"]]); box.append(bar, kn, svg, say); el.append(box);
      const cells = []; for (let f = 0; f < F; f++) for (let p = 0; p < P; p++) { const r = make("rect", { x: x0 + p * w, y: y0 + f * h, width: w - 3, height: h - 3, rx: 4, style: "cursor:pointer" }); r.addEventListener("click", () => { model.set("query", [f, p]); model.save_changes(); }); cells.push([f, p, r]); svg.append(r); }
      svg.append(make("text", { x: x0, y: 13 }, "patches of one frame →"), make("text", { x: 4, y: y0 + 16 }, "first frame"), make("text", { x: 4, y: y0 + (F - 1) * h + 16 }, "last frame")); const over = make("g", { "pointer-events": "none" }); svg.append(over);
      svg.setAttribute("tabindex", 0); arrows(svg, (dx, dy) => { const [f, p] = model.get("query"); model.set("query", [clamp(f - dy, 0, F - 1), clamp(p + dx, 0, P - 1)]); model.save_changes(); });
      const draw = () => { show(); const mode = model.get("mode"), v = model.get("speed"), [qf, qp] = model.get("query"), ball = f => clamp(11 + v * (f - 4), -9, 99); M.forEach(([k, b]) => b.setAttribute("aria-pressed", k === mode)); let seen = 0, all = 0;
        cells.forEach(([f, p, r]) => { const b = p === ball(f), q = f === qf && p === qp, s = mode === "full" || f === qf || p === qp; if (b && f !== qf) { all++; if (s) seen++; } r.setAttribute("fill", q ? C.now : b ? C.data : s ? C.guess : "#8a8f98"); r.setAttribute("fill-opacity", q || b ? 1 : s ? .38 : .13); r.setAttribute("stroke", b && s && !q ? C.guess : "none"); r.setAttribute("stroke-width", 3); });
        over.replaceChildren(); const at = (f, p) => [x0 + p * w + 11, y0 + f * h + 11], onBall = qp === ball(qf), pf = qf > 0 ? qf - 1 : qf + 1, pb = ball(pf);
        if (mode === "split" && onBall && v && pb >= 0 && pb < P) { const a = at(pf, pb), m = at(pf, qp), q = at(qf, qp); arrow(over, ...a, ...m, C.bad, 2.5); arrow(over, ...m, ...q, C.bad, 2.5); }
        say.innerHTML = `<b>The purple patch directly sees ${seen} of the ${all} other balls.</b> ` + (!onBall ? "Click the ball (blue) to see what it can find out about its own past." : mode === "full" ? "Every patch reaches every other in one hop, however fast things move." : v === 0 ? "A still ball stays in the same place, so looking back in time finds it. Now let it move." : "It moved, so its old place is not in view. News must take the red detour through a background patch, which has to know what to pass on."); };
      return listen(model, ["mode", "speed", "query"], draw);
    } };
    """
    )
    _css = BASE_CSS
    mode = traitlets.Unicode("split").tag(sync=True)
    speed = traitlets.Int(1).tag(sync=True)
    query = traitlets.List([4, 11]).tag(sync=True)


@app.class_definition(hide_code=True)
class Squeeze(anywidget.AnyWidget):
    """A compressor in time: click a frame and see which codes notice."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), svg = make("svg", { viewBox: "0 0 740 190" }), say = div("say"), F = 17, L = 5, w = 42;
      const M = [[true, "Causal: look back only"], [false, "Look both ways"]].map(([v, t]) => [v, button(t, () => { model.set("causal", v); model.save_changes(); })]); bar.append(...M.map(m => m[1])); box.append(bar, svg, say); el.append(box);
      const fx = i => 14 + i * w, own = j => j === 0 ? [0, 0] : [4 * j - 3, 4 * j], lx = j => { const [a, b] = own(j); return (fx(a) + fx(b)) / 2; }, live = make("g"); svg.append(live); svg.setAttribute("tabindex", 0);
      const pick = i => { model.set("frame", clamp(i, 0, F - 1)); model.save_changes(); }; arrows(svg, dx => pick(model.get("frame") + dx));
      const draw = () => { const causal = model.get("causal"), k = model.get("frame"); M.forEach(([v, b]) => b.setAttribute("aria-pressed", v === causal)); live.replaceChildren(); const reads = j => { const [a, b] = own(j); return causal ? [Math.max(0, a - 4), b] : [Math.max(0, a - 2), Math.min(F - 1, b + 2)]; };
        const hit = []; let early = false; for (let j = 0; j < L; j++) { const [a, b] = reads(j), on = k >= a && k <= b, e = on && own(j)[1] < k; if (on) hit.push(j + 1); if (e) early = true;
          live.append(make("polygon", { points: path([[fx(a), 62], [fx(b) + 36, 62], [lx(j) + 36, 122], [lx(j), 122]]), fill: e ? C.bad : on ? C.now : "#8a8f98", "fill-opacity": on ? .28 : .1 }), make("rect", { x: lx(j), y: 122, width: 36, height: 36, rx: 7, fill: e ? C.bad : on ? C.now : "#8a8f98", "fill-opacity": on ? .9 : .35 }), make("text", { x: lx(j) + 18, y: 176, "text-anchor": "middle" }, `code ${j + 1}`)); }
        for (let i = 0; i < F; i++) { const r = make("rect", { x: fx(i), y: 26, width: 36, height: 36, rx: 5, fill: i === k ? C.now : C.data, "fill-opacity": i === k ? 1 : .35, style: "cursor:pointer" }); r.addEventListener("click", () => pick(i)); live.append(r, make("text", { x: fx(i) + 18, y: 17, "text-anchor": "middle" }, i + 1)); }
        say.innerHTML = `<b>Changing frame ${k + 1} changes ${hit.length === 1 ? "code" : "codes"} ${hit.join(" and ")}.</b> ` + (causal ? "No code ever depends on a later frame. Code 1 reads frame 1 alone, so a single image is simply a one-frame video, and both can train the same model." : early ? "The red code covers earlier frames, yet it changed: it must wait for the future. Streaming is impossible, and frame 1 can't be coded alone." : "Try frame 2 or 3: code 1 will notice, though it stands for frame 1 only."); };
      return listen(model, ["causal", "frame"], draw);
    } };
    """
    )
    _css = BASE_CSS
    causal = traitlets.Bool(True).tag(sync=True)
    frame = traitlets.Int(6).tag(sync=True)


@app.class_definition(hide_code=True)
class Cost(anywidget.AnyWidget):
    """Patches and pairs of patches for a clip of 480 x 832 pixels."""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 190" }), say = div("say"), [kn, show] = knobs(model, [["blocks", "Length of the clip", 0, 60, 4, v => `${4 * v + 1} frames`]]); box.append(kn, svg, say); el.append(box);
      const nice = v => v >= 1e12 ? (v / 1e12).toPrecision(3) + " trillion" : v >= 1e9 ? (v / 1e9).toPrecision(3) + " billion" : v >= 1e6 ? (v / 1e6).toPrecision(3) + " million" : Math.round(v).toLocaleString("en");
      const draw = () => { show(); const b = model.get("blocks"), F = 4 * b + 1, L = b + 1, P = 30 * 52, B = [["Full, no squeezing in time", (F * P) ** 2, C.bad, F * P], ["Full, time squeezed 4 times", (L * P) ** 2, C.guess, L * P], ["Split, time squeezed 4 times", L * P * (L + P), C.plain, L * P]]; svg.replaceChildren(make("text", { x: 4, y: 16, class: "big" }, "Pairs of patches that look at each other, per layer")); const top = (241 * P) ** 2;
        B.forEach(([t, v, c, n], i) => { const y = 34 + i * 50, wd = Math.max(2, 440 * Math.sqrt(v / top)); svg.append(make("text", { x: 4, y: y + 12 }, `${t} (${n.toLocaleString("en")} patches)`), make("rect", { x: 4, y: y + 18, width: wd, height: 16, rx: 4, fill: c }), make("text", { x: wd + 12, y: y + 31 }, nice(v))); });
        say.innerHTML = b === 0 ? "<b>One frame is an image,</b> and all three cost nearly the same. Make it longer." : `<b>Squeezing time saves ${(B[0][1] / B[1][1]).toFixed(1)} times the work of full attention;</b> splitting would save another ${(B[1][1] / B[2][1]).toFixed(1)} times. Bar lengths show square roots, or the small ones would vanish.`; };
      return listen(model, ["blocks"], draw);
    } };
    """
    )
    _css = BASE_CSS
    blocks = traitlets.Int(20).tag(sync=True)


@app.class_definition(hide_code=True)
class Average(anywidget.AnyWidget):
    """A still scene under noise, seen in one frame and in the average of many."""

    _esm = (
        BASE
        + WORLD
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), row = div(""), say = div("say"), set = v => { model.set("level", v); model.save_changes(); }; bar.append(button("Where Stable Diffusion's schedule stopped: 94%", () => set(.936)), button("Pure noise: 100%", () => set(1)));
      const [kn, show] = knobs(model, [["level", "Noise level", 0, 1, .01, v => (100 * v).toFixed(0) + "%"], ["count", "Copies to average", 0, 12, 1, v => (2 ** v).toLocaleString("en")]]); box.append(bar, kn, row, say); el.append(box); row.style.cssText = "display:grid;gap:10px";
      const scene = range(N, i => [3, 4, 5, 6, 10, 11, 15, 16, 17, 18, 19, 23, 26, 27, 28, 29].includes(i) ? 1 : 0), draw = () => { show(); const t = model.get("level"), n = 2 ** model.get("count"), r = rng(8), one = range(N, () => r.n()), g = Math.max(1 - t, .02), rest = range(N, () => r.n()), avg = one.map((e, i) => n === 1 ? e : (e + Math.sqrt(n - 1) * rest[i]) / n), view = z => scene.map((s, i) => ((1 - t) * s + t * z[i]) / g);
        row.replaceChildren(panel("The scene: 32 patches that never change", film([scene], 660, 34)), panel("One noisy frame", film([view(one)], 660, 34)), panel(n === 1 ? "Average of 1 noisy frame" : `Average of ${n.toLocaleString("en")} noisy frames`, film([view(avg)], 660, 34)));
        const s = (1 - t) / Math.max(t, 1e-9) * Math.sqrt(n), std = Math.sqrt(scene.reduce((a, v) => a + (v - .5) ** 2, 0) / N); say.innerHTML = t === 1 ? "<b>Nothing left to find.</b> At 100% there is no picture under the noise, however many copies you average." : `<b>In the average, the scene is ${(s * std).toFixed(s * std < .1 ? 2 : 1)} times as strong as the noise.</b> ` + (s * std > 1 ? n > 1 ? "The copies give the scene away. A network notices this too, so for a video this noise level is too easy." : "Little noise, so one frame is enough." : "Mostly noise. Average more copies.") + (t > 0 && t < 1 ? " (Rows are brightened to undo the fading.)" : ""); };
      return listen(model, ["level", "count"], draw);
    } };
    """
    )
    _css = BASE_CSS
    level = traitlets.Float(0.75).tag(sync=True)
    count = traitlets.Int(6).tag(sync=True)


@app.class_definition(hide_code=True)
class Window(anywidget.AnyWidget):
    """At which noise level is the video decided, and how many steps are spent there?"""

    _esm = (
        BASE
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), svg = make("svg", { viewBox: "0 0 740 260" }), say = div("say"), D = JSON.parse(model.get("curves")), K = 20; const [kn, show] = knobs(model, [["frames", "Frames", 0, 4, 1, v => 2 ** v], ["pixels", "Pixels per patch", 0, 5, 1, v => 4 ** v], ["s", "Shift s", 1, 25, 1, v => v]]); box.append(kn, svg, say); el.append(box);
      const X = t => 60 + (1 - t) * 640, Y = p => 180 - p * 150, live = make("g"); [0, .5, 1].forEach(p => svg.append(make("line", { x1: 60, x2: 700, y1: Y(p), y2: Y(p), class: "grid" }), make("text", { x: 52, y: Y(p) + 4, "text-anchor": "end" }, 100 * p + "%"))); [1, .8, .6, .4, .2, 0].forEach(t => svg.append(make("text", { x: X(t), y: 238, "text-anchor": "middle" }, (100 * t).toFixed(0) + "%"))); svg.append(make("text", { x: 60, y: 14 }, "how sure the denoiser is of the ball's place"), make("text", { x: 380, y: 256, "text-anchor": "middle" }, "noise level (generation starts on the left)"), live);
      const know = (F, m, t) => { if (t >= 1) return 1 / 32; if (t <= 0) return 1; const l = Math.log(t / (1 - t)) - Math.log(m) / 2, c = D.c[F], u = (l - D.lo[0]) / .15; if (u <= 0) return 1; if (u >= c.length - 1) return Math.max(1 / 32, c[c.length - 1] - (u - c.length + 1) * .001); const i = Math.floor(u); return c[i] + (u - i) * (c[i + 1] - c[i]); };
      const draw = () => { show(); live.replaceChildren(); const F = 2 ** model.get("frames"), m = 4 ** model.get("pixels"), s = model.get("s"), pts = []; let hi = 0, lo = 1; for (let i = 0; i <= 1280; i++) { const t = 1 - i / 1280, p = know(F, m, t); pts.push([X(t), Y(p)]); if (p >= .1 && !hi) hi = t; if (p <= .9) lo = t; }
        live.append(make("rect", { x: X(hi), y: Y(1), width: X(lo) - X(hi), height: 150, fill: C.data, "fill-opacity": .16 }), make("polyline", { points: path(pts), fill: "none", stroke: C.data, "stroke-width": 3 })); let n = 0; for (let k = 0; k < K; k++) { const u = 1 - k / K, t = s * u / (1 + (s - 1) * u), on = t <= hi && t >= lo; if (on) n++; live.append(make("line", { x1: X(t), x2: X(t), y1: 188, y2: 216, stroke: on ? C.guess : C.now, "stroke-width": 3 })); }
        model.get("inside") !== n && (model.set("inside", n), model.save_changes());
        say.innerHTML = `<b>${n} of ${K} steps fall in the deciding window</b> (shaded: from 10% sure to 90% sure). ` + (hi > .93 ? "In a large video, everything important happens in the first moments, close to pure noise." : hi > .8 ? "The window is moving towards pure noise." : "A small video is decided halfway, so even steps are fine."); };
      return listen(model, ["frames", "pixels", "s"], draw);
    } };
    """
    )
    _css = BASE_CSS
    curves = traitlets.Unicode(CURVES).tag(sync=True)
    frames = traitlets.Int(0).tag(sync=True)
    pixels = traitlets.Int(0).tag(sync=True)
    s = traitlets.Int(1).tag(sync=True)
    inside = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Stream(anywidget.AnyWidget):
    """Tilt the noise schedule: all frames together, a staircase, or one by one."""

    _esm = (
        BASE
        + WORLD
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), row = flat(), say = div("say"); let at = 7, stop = null, key = "", X = [], LV = [];
      const halt = () => { if (stop) stop(); stop = null; }, play = button("▶ Generate", () => { if (stop) { halt(); draw(); return; } if (at >= X.length - 1) at = 0; stop = loop(() => { at++; draw(); if (at >= X.length - 1) { halt(); draw(); return false; } }, 110); draw(); });
      const put = (l, k) => { model.set("lag", l); if (k) model.set("steps", k); model.save_changes(); }; bar.append(play, button("All together", () => put(0)), button("Staircase", () => put(2)), button("One by one", () => put(model.get("steps"))));
      const [kn, show] = knobs(model, [["steps", "Steps per frame", 4, 16, 4, v => v], ["lag", "Head start per frame", 0, 16, 1, v => v ? `${Math.min(v, model.get("steps"))} steps` : "none"]]); box.append(bar, kn, row, say); el.append(box);
      const scrub = document.createElement("input"); Object.assign(scrub, { type: "range", min: 0, step: 1 }); scrub.setAttribute("aria-label", "network calls so far"); scrub.style.cssText = `width:100%;accent-color:${C.now}`; scrub.addEventListener("input", () => { halt(); at = +scrub.value; draw(); });
      const draw = () => { show(); const S = model.get("steps"), L = Math.min(model.get("lag"), S), k = `${S},${L}`; if (k !== key) { const share = key ? at / Math.max(1, X.length - 1) : .45; key = k; const R = S + (T - 1) * L, lv = c => range(T, i => 1 - clamp((c - i * L) / S, 0, 1)); let x = noise(rng(5), 0); X = [x]; LV = [lv(0)]; for (let c = 0; c < R; c++) { x = move(x, lv(c), lv(c + 1), guess(x, lv(c), { sprite: "ball", motion: "slide", blend: 1, causal: L > 0 })); X.push(x); LV.push(lv(c + 1)); } at = Math.round(share * R); }
        const R = X.length - 1; at = Math.min(at, R); play.textContent = stop ? "❚❚ Pause" : at >= R ? "▶ Generate again" : "▶ Generate"; scrub.max = R; scrub.value = at; const n = LV[at].filter(v => v <= 0).length;
        const map = film(range(T, i => range(R + 1, c => c > at ? 0 : -LV[c][i])), 330, 208), cover = panel("Noise left in each frame (row), call by call →", map, scrub); cover.style.width = "330px";
        let first = 0; for (let c = 0; c < S; c++) first += L ? Math.min(T, Math.floor(c / L) + 1) : T;
        row.replaceChildren(cover, panel(`The video after ${at} of ${R} calls`, film(X[at], 200, 208))); if (stop === null && document.activeElement !== scrub) scrub.blur();
        say.innerHTML = `<b>${n} of ${T} frames are ready. Frame 1 is ready after cleaning ${first} noisy frames, the whole video after ${S * T}.</b> ` + (L === 0 ? "All frames share one noise level, so nobody sees anything before the end." : L >= S ? "Each frame waits until the last one is finished, so the past is always clean." : "Early frames are clean while later ones are still noise. A model trained with a single noise level has never seen such a mix."); };
      const end = listen(model, ["steps", "lag"], draw); return () => { halt(); end(); };
    } };
    """
    )
    _css = BASE_CSS
    steps = traitlets.Int(8).tag(sync=True)
    lag = traitlets.Int(0).tag(sync=True)


@app.class_definition(hide_code=True)
class Films(anywidget.AnyWidget):
    """Long videos computed in Python, side by side."""

    _esm = (
        BASE
        + WORLD
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), row = flat(); box.append(row); el.append(box);
      const draw = () => row.replaceChildren(...model.get("films").map(([t, rows, note]) => { const p = panel(t, film(rows, 215, 270)), d = div(""); d.textContent = note; d.style.cssText = "margin-top:4px;max-width:215px"; p.append(d); return p; }));
      return listen(model, ["films"], draw);
    } };
    """
    )
    _css = BASE_CSS
    films = traitlets.List([]).tag(sync=True)


@app.class_definition(hide_code=True)
class Tokens(anywidget.AnyWidget):
    """Fill a grid of tokens in few or many rounds, with an exact model of the toy videos."""

    _esm = (
        BASE
        + WORLD
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), row = flat(), say = div("say"), C8 = 8, M = T * C8;
      const BOOK = [[0, 0, 0, 0], [.5, 1, 1, .5], [0, .5, 1, 1], [1, 1, .5, 0], [0, 0, .5, 1], [1, .5, 0, 0], [0, 0, 0, .5], [.5, 0, 0, 0]], id = t => BOOK.findIndex(b => b.every((v, i) => v === t[i]));
      const REAL = PATHS.slide.map(q => q.flatMap(p => range(C8, c => id(Array.from(ROWS.ball[p].slice(4 * c, 4 * c + 4)))))), STATS = { 0: 0, 1: 0, 2: 23, 3: 51, 4: 71, 5: 88, 6: 96, 7: 100 };
      const [kn, show] = knobs(model, [["rounds", "Rounds", 0, 7, 1, v => 2 ** v], ["at", "Show after", 0, 100, 5, v => v + "%"], ["book", "Tokens in the list", 2, 8, 1, v => v]]), again = button("Try again", () => { model.set("seed", model.get("seed") + 1); model.save_changes(); }), bar = div("bar"); bar.append(again); box.append(bar, kn, row, say); el.append(box); let key = "", steps = [];
      const fill = (seed, R) => { const r = rng(seed), z = Array(M).fill(-1), out = [z.slice()]; for (let k = 1; k <= R; k++) { const left = range(M, i => i).filter(i => z[i] < 0), goal = R === M ? k : k === R ? M : Math.round(M * (1 - Math.cos(Math.PI / 2 * k / R))), keep = goal - (M - left.length);
          if (keep > 0) { const w = soft(REAL.map(t => { let e = 0; for (let i = 0; i < M; i++) if (z[i] >= 0 && z[i] !== t[i]) e++; return -12 * e; }));
            left.map(i => { const P = Array(8).fill(0); REAL.forEach((t, j) => { P[t[i]] += w[j]; }); let u = r.u(), a = 0; while (a < 7 && (u -= P[a]) > 0) a++; return [i, a, R === M ? -i : Math.log(P[a] + 1e-9) - Math.log(-Math.log(r.u())) * (1 - k / R)]; }).sort((a, b) => b[2] - a[2]).slice(0, keep).forEach(([i, a]) => { z[i] = a; }); }
          out.push(z.slice()); } return out; };
      const draw = () => { show(); const R = 2 ** model.get("rounds"), k = `${R},${model.get("seed")}`; if (k !== key) { key = k; steps = fill(model.get("seed"), R); } const n = Math.round(model.get("at") / 100 * R), z = steps[n], end = steps[R], K = model.get("book"); let best = REAL[0], miss = 1e9; REAL.forEach(t => { let d = 0; for (let i = 0; i < M; i++) if (t[i] !== end[i]) d++; if (d < miss) { miss = d; best = t; } });
        const g = make("svg", { viewBox: "0 0 256 256" }); g.style.width = "256px"; z.forEach((v, i) => { const x = i % C8 * 32, y = Math.floor(i / C8) * 16, bad = v >= 0 && v !== best[i]; g.append(make("rect", { x, y, width: 30, height: 14, rx: 3, fill: v < 0 ? "#8a8f98" : bad ? C.bad : v ? C.data : "#8a8f98", "fill-opacity": v < 0 ? .1 : bad ? .75 : v ? .55 : .3 })); if (v >= 0) g.append(make("text", { x: x + 15, y: y + 11, "text-anchor": "middle" }, v)); });
        const near = v => { let d = 1e9, a = 0; for (let b = 0; b < K; b++) { const e = BOOK[b].reduce((s, q, i) => s + (q - BOOK[v][i]) ** 2, 0); if (e < d) { d = e; a = b; } } return BOOK[a]; }, rows = range(T, t => range(C8, c => { const v = z[t * C8 + c]; return v < 0 ? [0, 0, 0, 0] : near(v); }).flat());
        const list = make("svg", { viewBox: "0 0 150 256" }); list.style.width = "150px"; BOOK.forEach((b, i) => { list.append(make("text", { x: 0, y: i * 31 + 15 }, i)); b.forEach((v, j) => list.append(make("rect", { x: 16 + j * 24, y: i * 31, width: 23, height: 22, fill: v ? C.data : "#8a8f98", "fill-opacity": i < K ? v || .15 : .05 }))); });
        row.replaceChildren(panel("Tokens (one row per frame)", g), panel("The video they draw", film(rows, 240, 256)), panel("The list", list));
        say.innerHTML = `<b>${R} network ${R === 1 ? "call" : "calls"}, ${miss ? `${miss} of ${M} tokens don't fit (red)` : "and every token fits"}.</b> Over 2,000 tries, ${STATS[model.get("rounds")]}% came out perfect. ` + (K < 8 ? "With a short list, each missing piece becomes its closest neighbour, so the ball jerks and changes shape." : R === 1 ? "All tokens were chosen at once, without knowing about each other." : R < 16 ? "Later rounds see earlier ones, but tokens within one round still don't." : R === 128 ? "One token per call: the way a language model writes." : "Mostly right, with far fewer calls than tokens."); };
      return listen(model, ["rounds", "at", "book", "seed"], draw);
    } };
    """
    )
    _css = BASE_CSS
    rounds = traitlets.Int(2).tag(sync=True)
    at = traitlets.Int(100).tag(sync=True)
    book = traitlets.Int(8).tag(sync=True)
    seed = traitlets.Int(3).tag(sync=True)


@app.class_definition(hide_code=True)
class Guide(anywidget.AnyWidget):
    """Generate 60 videos for one prompt, with adjustable guidance and caption quality."""

    _esm = (
        BASE
        + WORLD
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), row = flat(), say = div("say"), S = 60, K = 12, P = PATHS.slide, V = ["fast left", "slow left", "slow right", "fast right"]; let timer = 0;
      const [kn, show] = knobs(model, [["w", "Guidance w", 0, 12, 1, v => v], ["quality", "Quality of the captions", 0, 1, .1, v => Math.round(100 * v) + "%"]]); box.append(kn, row, say); el.append(box);
      const make1 = (seed, w, says) => { let x = noise(rng(seed), 0), top = 0; for (let k = 0; k < K; k++) { const t = 1 - k / K, g = 1 - t, E = x.map(f => range(N, p => { let d = 0; for (let i = 0; i < 4; i++) d += SPRITES.ball[i] * f[wrap(p + i - 2)]; return (g * d - g * g * 1.25) / (t * t); })), L = P.map(q => { let s = 0; for (let j = 0; j < T; j++) s += E[j][q[j]]; return s; });
          const free = soft(L), told = soft(L.map((l, i) => l + Math.log(says[i % 4]))), mix = free.map((a, i) => a + w * (told[i] - a)), r = (t - 1 / K) / t; x = x.map((f, j) => { const o = new Float64Array(N); P.forEach((q, i) => { if (Math.abs(mix[i]) > 1e-6) for (let z = 0; z < 4; z++) o[wrap(q[j] + z - 2)] += mix[i] * SPRITES.ball[z]; }); return f.map((v, i) => r * v + (1 - r) * o[i]); });
          top = mix.indexOf(Math.max(...mix)) % 4; } return [x, top]; };
      const run = () => { const w = model.get("w"), q = model.get("quality"), says = [.5 - .45 * q, .5 - .2 * q, .5 + .2 * q, .5 + .45 * q], n = [0, 0, 0, 0], films = []; for (let s = 1; s <= S; s++) { const [x, v] = make1(s, w, says); n[v]++; if (s <= 6) films.push(film(x, 92, 92)); }
        const grid = div(""); grid.style.cssText = "display:grid;grid-template-columns:repeat(3,92px);gap:8px"; grid.append(...films); const svg = make("svg", { viewBox: "0 0 400 200" }); svg.style.width = "400px"; V.forEach((t, i) => { const y = 8 + i * 46, wd = 250 * n[i] / S; svg.append(make("text", { x: 72, y: y + 20, "text-anchor": "end" }, t), make("rect", { x: 82, y, width: Math.max(1, wd), height: 30, rx: 4, fill: i > 1 ? C.guess : "#8a8f98" }), make("text", { x: 90 + wd, y: y + 20 }, n[i])); });
        row.replaceChildren(panel("Six of them", grid), panel(`What all ${S} videos show`, svg)); const right = n[2] + n[3], slow = n[2] / Math.max(1, right);
        say.innerHTML = `<b>Prompt: “a ball moves right”. ${Math.round(100 * right / S)}% obey.</b> ` + (w === 0 ? "At 0, the text is ignored." : w === 1 ? "At 1, the model follows the text as faithfully as its training captions did." : w > 3 && slow < .4 ? "But the slow ones fall behind the fast ones. Guidance prefers the clearest examples of the text, and variety is the price." : "Exaggerating what the text changes makes the model obey more often."); };
      const soon = () => { show(); clearTimeout(timer); timer = setTimeout(run, 60); }; show(); run(); ["w", "quality"].forEach(n => model.on(`change:${n}`, soon)); return () => { clearTimeout(timer); ["w", "quality"].forEach(n => model.off(`change:${n}`, soon)); };
    } };
    """
    )
    _css = BASE_CSS
    w = traitlets.Int(1).tag(sync=True)
    quality = traitlets.Float(0.3).tag(sync=True)


@app.class_definition(hide_code=True)
class Camera(anywidget.AnyWidget):
    """Slide and turn a camera over a flat world; the one-row screen shows what it films."""

    _esm = (
        BASE
        + WORLD
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), row = flat(), say = div("say"), put = o => { Object.entries(o).forEach(([k, v]) => model.set(k, v)); model.save_changes(); }, W = 64, F = 32 / Math.tan(35 * Math.PI / 180);
      bar.append(button("Slide", () => put({ slide: 2, turn: 0, ahead: 0 })), button("Turn", () => put({ slide: 0, turn: -35, ahead: 0 })), button("Drive forward", () => put({ slide: 0, turn: 0, ahead: 2 })), button("Circle the middle ball", () => put({ slide: 2, turn: -23, ahead: 0 })));
      const [kn, show] = knobs(model, [["slide", "Slide", -3, 3, .5, v => v + " m"], ["turn", "Turn", -40, 40, 1, v => v + "°"], ["ahead", "Forward", 0, 2, .5, v => v + " m"], ["frame", "Frame", 1, 16, 1, v => v], ["pixel", "Pixel", 1, W, 1, v => v]]); box.append(bar, kn, row, say); el.append(box);
      const B = [["far", -1.5, 9, .4], ["middle", 0, 5, .7], ["near", .9, 3, 1]], cam = i => { const u = i / (T - 1); return { x: model.get("slide") * (u - .5), z: model.get("ahead") * u, a: model.get("turn") * (u - .5) * Math.PI / 180 }; };
      const see = (c, X, Z) => { const dx = X - c.x, dz = Z - c.z, r = dx * Math.cos(c.a) - dz * Math.sin(c.a), d = dx * Math.sin(c.a) + dz * Math.cos(c.a); return [W / 2 + F * r / d, d]; };
      const draw = () => { show(); const at = model.get("frame") - 1, c = cam(at), rows = range(T, i => { const k = cam(i), r = new Float64Array(W); B.forEach(([, X, Z, o]) => { const [x, d] = see(k, X, Z), h = F * .3 / d; for (let p = 0; p < W; p++) { const cover = clamp(h + .5 - Math.abs(p + .5 - x), 0, 1); r[p] = r[p] * (1 - cover) + o * cover; } }); return r; });
        const svg = make("svg", { viewBox: "0 0 330 290" }), X = x => 165 + x * 34, Z = z => 258 - z * 25; svg.style.width = "330px"; svg.append(make("polyline", { points: path(range(T, i => [X(cam(i).x), Z(cam(i).z)])), fill: "none", stroke: "#8a8f98", "stroke-width": 3 }));
        const dir = p => { const r = (p - W / 2) / F, x = r * Math.cos(c.a) + Math.sin(c.a), z = -r * Math.sin(c.a) + Math.cos(c.a), n = Math.hypot(x, z); return [x / n, z / n]; }, line = (p, col, w, dash) => { const [x, z] = dir(p); svg.append(make("line", { x1: X(c.x), y1: Z(c.z), x2: X(c.x + 10.2 * x), y2: Z(c.z + 10.2 * z), stroke: col, "stroke-width": w, "stroke-dasharray": dash })); };
        line(0, "#8a8f98", 1.5, "4 4"); line(W, "#8a8f98", 1.5, "4 4"); line(model.get("pixel") - .5, C.now, 2.5, "none"); B.forEach(([n, x, z, o]) => svg.append(make("circle", { cx: X(x), cy: Z(z), r: 10, fill: C.data, "fill-opacity": o }), make("text", { x: X(x) + 15, y: Z(z) + 4, class: "halo" }, n))); svg.append(make("circle", { cx: X(c.x), cy: Z(c.z), r: 7, fill: C.now }), make("text", { x: X(c.x), y: Z(c.z) + 24, "text-anchor": "middle" }, "camera"));
        const wrapBox = div(""), mark = div(""), dot = div(""); wrapBox.style.cssText = "position:relative;width:340px;max-width:100%"; mark.style.cssText = `position:absolute;left:0;right:0;top:${at * 16}px;height:16px;outline:2px solid ${C.now};border-radius:3px`; dot.style.cssText = `position:absolute;left:${(model.get("pixel") - 1) / W * 100}%;top:${at * 16}px;width:${100 / W}%;height:16px;background:${C.now}`; wrapBox.append(film(rows, 340, 256), dot, mark); row.replaceChildren(panel("The world from above", svg), panel("What the camera films (time runs down)", wrapBox));
        const go = B.map(([, x, z]) => Math.abs(see(cam(T - 1), x, z)[0] - see(cam(0), x, z)[0])), d = dir(model.get("pixel") - .5), m = c.x * d[1] - c.z * d[0], s = model.get("slide"), t = model.get("turn"), a = model.get("ahead");
        say.innerHTML = `<b>On screen, the near ball travels ${go[2].toFixed(0)} pixels, the middle one ${go[1].toFixed(0)}, the far one ${go[0].toFixed(0)}.</b> ` + (!s && !t && !a ? "The camera stands still." : !s && !a ? "A turn moves everything almost alike, near or far." : !t && !a ? "A slide moves near things most. Your eyes know this from a train window." : !s && !t ? "Driving forward makes things grow and drift outwards." : go[1] < 3 ? "The middle ball stays put while the others swap sides: a circling shot." : "A mix of both.") + `<br>Purple pixel: direction (${d.map(v => v.toFixed(2)).join(", ")}), moment ${m.toFixed(2)}.`; };
      return listen(model, ["slide", "turn", "ahead", "frame", "pixel"], draw);
    } };
    """
    )
    _css = BASE_CSS
    slide = traitlets.Float(2.0).tag(sync=True)
    turn = traitlets.Int(0).tag(sync=True)
    ahead = traitlets.Float(0.0).tag(sync=True)
    frame = traitlets.Int(4).tag(sync=True)
    pixel = traitlets.Int(40).tag(sync=True)


@app.class_definition(hide_code=True)
class Build(anywidget.AnyWidget):
    """Switch each idea on and see the video and the bill change."""

    _esm = (
        BASE
        + WORLD
        + r"""
    export default { render({ model, el }) {
      const box = div("pg"), bar = div("bar"), row = flat(), svg = make("svg", { viewBox: "0 0 440 262" }), say = div("say"); svg.style.width = "440px"; box.append(bar, row, say); el.append(box);
      const I = [["motion", "1 Motion layers"], ["squeeze", "2 Squeeze time"], ["few", "4 Few steps"], ["stream", "4 Stream"], ["own", "5 Learn from own videos"]].map(([k, t]) => { const b = button(t, () => { model.set(k, !model.get(k)); model.save_changes(); }); bar.append(b); return [k, b]; });
      const nice = v => v >= 1e12 ? (v / 1e12).toPrecision(3) + " trillion" : v >= 1e9 ? (v / 1e9).toPrecision(3) + " billion" : (v / 1e6).toPrecision(3) + " million", log = v => clamp((Math.log10(v) - 7) / 5.2 * 270, 3, 290);
      const draw = () => { const o = Object.fromEntries(I.map(([k]) => [k, model.get(k)])); I.forEach(([k, b]) => b.setAttribute("aria-pressed", o[k])); const P = 1560, F = o.squeeze ? 21 : 81, calls = o.few ? 4 : 50, q = 3, n = F / q; let first, total;
        if (!o.motion) { total = calls * F * P * P; first = o.stream ? calls * P * P : total; } else if (o.stream) { first = calls * (q * P) ** 2; total = calls * (q * P) ** 2 * n * (n + 1) / 2; } else first = total = calls * (F * P) ** 2;
        const r = rng(4), blank = new Float64Array(N), long = o.stream ? 64 : 16, rows = range(64, t => t >= long ? blank : !o.motion ? ROWS.ball[Math.floor(r.u() * N)] : !o.stream ? ROWS.ball[wrap(6 + t)] : model.get(o.own ? "steady" : "drift")[t]);
        svg.replaceChildren(); [["Work until the first picture appears", first, C.now], ["Work for the whole clip", total, C.plain]].forEach(([t, v, c], i) => { const y = 24 + i * 74; svg.append(make("text", { x: 0, y, class: "big" }, t), make("rect", { x: 0, y: y + 10, width: log(v), height: 18, rx: 4, fill: c }), make("text", { x: log(v) + 8, y: y + 24 }, nice(v))); }); svg.append(make("text", { x: 0, y: 166 }, "Pairs of patches per layer, for 81 frames of 480 × 832 pixels."), make("text", { x: 0, y: 184 }, "The scale is logarithmic: small gaps are large savings."));
        row.replaceChildren(panel(o.stream ? "A long video (64 frames)" : "The clip ends after 16 frames", film(rows, 215, 270)), svg);
        say.innerHTML = !o.motion ? "<b>An image model:</b> every frame is fine, together they are noise. Nothing else matters until frames share information." : o.stream && !o.own ? "<b>It streams, but falls apart.</b> The model never saw its own slips in training." : o.stream ? "<b>It streams, and it lasts.</b> " + (o.squeeze && o.few ? "This is the recipe of the real-time models of 2025." : "Can you make the first picture appear sooner?") : o.squeeze ? "<b>A good short clip,</b> as from the large models of 2024. You see it only when everything is finished." : "<b>A moving ball at last,</b> but every patch looks at every other, and that is expensive."; };
      return listen(model, ["motion", "squeeze", "few", "stream", "own", "drift", "steady"], draw);
    } };
    """
    )
    _css = BASE_CSS
    motion = traitlets.Bool(False).tag(sync=True)
    squeeze = traitlets.Bool(False).tag(sync=True)
    few = traitlets.Bool(False).tag(sync=True)
    stream = traitlets.Bool(False).tag(sync=True)
    own = traitlets.Bool(False).tag(sync=True)
    drift = traitlets.List([]).tag(sync=True)
    steady = traitlets.List([]).tag(sync=True)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # From image to video: the papers that taught diffusion models to move

    By 2022, diffusion models drew superb pictures. A video is only a stack of pictures, so what was missing? Five things, and each has its own papers. Three more sections then compare a rival recipe and take control: by words and by camera.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        A["1. Add motion<br/>to an image model"] -->|"motion layers see<br/>through a keyhole"| B["2. Look across<br/>space and time"]
        B -->|"more patches reveal<br/>more through noise"| C["3. Use<br/>stronger noise"]
        C -->|"noise may differ<br/>from frame to frame"| D["4. Stream<br/>the frames"]
        D -->|"each frame builds<br/>on the last"| E["5. Survive your<br/>own mistakes"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.mermaid("""
    graph LR
        E["5. Survive your<br/>own mistakes"] -->|"language models build<br/>on their last word, too"| F["6. Video<br/>as tokens"]
        F -->|"tokens mix with words;<br/>how does diffusion listen?"| G["7. Follow<br/>the text"]
        G -->|"words can't<br/>draw a path"| H["8. Move<br/>the camera"]
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Optional refresher: diffusion and flow matching": mo.md(r"""
            Mix a picture with random noise: $x_t = (1-t)\cdot\text{picture} + t\cdot\text{noise}$. The **noise level** $t$ runs from 0 (clean) to 1 (pure noise). A network, the **denoiser**, learns to guess what is under the noise.

            To make a new picture, start with pure noise, ask for a guess, move a small step towards it, and repeat. **Flow matching** uses exactly this straight mix; older **diffusion** models mix in slightly other proportions. More in [Diffusion models](diffusion_ddpm_ddim.html) and [Flow matching](flow_matching_reflow.html).
            """),
            "Optional refresher: latent codes": mo.md("""
            Pictures are large, so most models work on a smaller version. A **compressor** (a VAE) turns a picture into a small grid of codes, and its **decoder** turns codes back into a picture. The denoiser only sees codes. More in [Autoencoders and VAEs](autoencoders_and_vaes.html).
            """),
            "Optional refresher: patches and attention": mo.md("""
            A picture or its code is cut into small **patches**. In **attention**, each patch looks at other patches and collects what it needs from them. With $n$ patches that all look at each other, there are $n \\times n$ pairs, so twice the patches cost four times the work.
            """),
            "Optional refresher: averaging random numbers": mo.md(r"""
            Random noise has a typical size, its **standard deviation** $\sigma$; $\sigma^2$ is the **variance**. For independent noises, variances add up. So the sum of $n$ of them has variance $n\sigma^2$, and their average has standard deviation $\sigma/\sqrt{n}$: averaging 100 copies makes noise 10 times smaller.
            """),
            "Optional refresher: chances that depend on something": mo.md(r"""
            $P(A \mid B)$ is the chance of $A$ when you already know $B$. The chance of both is $P(A)\,P(B \mid A)$. Written the other way round it is $P(B)\,P(A \mid B)$, and since both are equal, $P(A \mid B) = P(A)\,P(B \mid A) / P(B)$: **Bayes' rule**.
            """),
            "Optional refresher: logarithms and slopes": mo.md(r"""
            A logarithm turns products into sums: $\log(ab) = \log a + \log b$, and $\log(a^w) = w \log a$. A **slope** says how fast something grows when you move a little. The slope of a sum is the sum of the slopes, and the slope of anything that doesn't change is 0.
            """),
            "Optional refresher: FVD and VBench": mo.md("""
            **FVD** measures how far a set of generated videos is from real ones; lower is better. **VBench** combines many automatic tests of quality; higher is better. Scores from different papers often use different settings, so compare only numbers from one table.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### The whole story on one line

    Lanes are the sections below. Walk through the papers, or come back after reading.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Papers())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Our tiny cinema

    The running example is a screen with a single row of 32 pixels, showing a ball. Stack its frames, and a whole video fits in one picture.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Screen())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. Add motion to an image model

    An image model makes each row alone. The first video models kept it and inserted **motion layers** that let frames talk. Start with 0%, then blend one in.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Motion())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This world is small enough to compute the best possible denoiser exactly, so no network was trained here. Three findings carry over:

    - **Keep the image model.** [Video Diffusion Models](https://arxiv.org/abs/2204.03458) added attention over time and trained on images too. [Make-A-Video](https://arxiv.org/abs/2209.14792) and [Video LDM](https://arxiv.org/abs/2304.08818) began with a finished image model: looks come from huge image collections, only motion from video.
    - **Motion is a plug-in.** You swapped the image model and the tracks survived. [AnimateDiff](https://arxiv.org/abs/2307.04725) does this with real models.
    - **Share some noise.** Around 50% worked best in [PYoCo](https://arxiv.org/abs/2305.10474); at 100%, its videos froze like yours.

    Why doesn't a new, untrained layer ruin a good image model? Because it starts at zero.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"y = z + W\,h",
                "z: what the image layers say. h: what the motion layer found. W: its last table of weights.",
            ),
            (
                r"W = 0 \;\Rightarrow\; y = z",
                "Start with W = 0. On day one, the video model is exactly the image model.",
            ),
            (
                r"\frac{\partial\,\text{loss}}{\partial W_{ij}} = \frac{\partial\,\text{loss}}{\partial y_i}\; h_j",
                "But can it learn? A weight's gradient is the error at its output times its input (chain rule).",
            ),
            (
                r"|h_j| > 0 \;\Rightarrow\; W \text{ can move}",
                "If h isn't zero, neither is the gradient. W doesn't appear in it, so W = 0 is no obstacle.",
            ),
        ],
        height=190,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    AnimateDiff and Make-A-Video start their layers this way. Video LDM learns a blend instead, $\alpha z + (1-\alpha) z'$, and $\alpha = 1$ gives back the image model. And why may we share noise at all?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\varepsilon_i = \sqrt{\rho}\;c + \sqrt{1-\rho}\;e_i",
                "Noise of frame i: a part c that all frames share, and a part of its own. Both have mean 0 and variance 1.",
            ),
            (
                r"\text{variance of } \varepsilon_i = \rho + (1 - \rho) = 1",
                "Independent variances add. So each frame alone gets the usual noise.",
            ),
            (
                r"\text{average of } \varepsilon_i\,\varepsilon_j = \rho \quad (\text{two frames})",
                "Only the shared part survives the average. ρ is how alike two frames' noises are.",
            ),
            (
                r"\rho = 1 \;\Rightarrow\; \varepsilon_i = \varepsilon_j",
                "Equal noise gives equal frames from an image model: the frozen video.",
            ),
        ],
        height=190,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. Look across space and time

    To save work, section 1's layers are **split**: a patch looks around its own frame, then at its own place in other frames. That is a keyhole. Raise the speed.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Reach())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [CogVideoX](https://arxiv.org/abs/2408.06072) made this argument and switched to **full attention**. Sora had cut video into **spacetime patches** for a transformer half a year earlier. But full attention has a price.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Cost())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"n = L \cdot P",
                "L frames (after squeezing) of P patches each.",
            ),
            (
                r"\text{split: } n\,(P + L) \qquad \text{full: } n \cdot n = n \cdot L P",
                "Each patch looks at P in its frame and L in time, or at all n.",
            ),
            (
                r"\frac{\text{full}}{\text{split}} = \frac{L P}{L + P} \approx L \quad (P \gg L)",
                "Seeing everything costs about L times more.",
            ),
            (
                r"L \to \frac{L}{4} \;\Rightarrow\; \text{full} \to \frac{\text{full}}{16}",
                "But full attention grows with the square, so squeezing time 4 times wins back 16.",
            ),
        ],
        height=190,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    So the compressor made full attention affordable. Neighbouring frames are nearly equal, which makes squeezing time cheap, if it is done in the right direction. Click a frame.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Squeeze())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [W.A.L.T](https://arxiv.org/abs/2312.06662), CogVideoX, HunyuanVideo and Wan all use such a **causal** compressor (real ones look back further than this sketch). It has a second benefit: a compressor made for single images flickers. In CogVideoX's test, going from 2D to 3D cut its flicker score from 93 to 86.

    ## 3. Use stronger noise

    Section 2 gave the model many more patches. That has a side effect: they give away what the noise should hide.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Average())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    At 94%, one frame shows nothing, but 4,096 copies show the scene. A clip holds far more numbers than that. A model trained there learns to read overall brightness from the leak. Generation begins at 100%, where there is no leak, and the model is lost.

    Flow matching's straight mix ends at exactly 100%. That is one reason [Movie Gen](https://arxiv.org/abs/2410.13720) chose it. But how much stronger must noise be in between?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"x = (1-t)\,c + t\,\varepsilon",
                "One noisy copy of a value c. The noise ε has standard deviation 1.",
            ),
            (
                r"\text{average of } n \text{ copies: } (1-t)\,c + \frac{t}{\sqrt{n}}\,\bar\varepsilon",
                "The value stays, independent noise shrinks by √n. The new noise again has standard deviation 1.",
            ),
            (
                r"\text{noise-to-signal: } \frac{t}{1-t} \;\to\; \frac{1}{\sqrt n}\,\frac{t}{1-t}",
                "So n copies are √n times easier to read than one.",
            ),
            (
                r"\frac{1}{\sqrt n}\,\frac{t'}{1-t'} = \frac{t}{1-t}",
                "Choose a stronger level t' that makes n copies as hard as one copy was at t.",
            ),
            (
                r"t' = \frac{s\,t}{1 + (s-1)\,t}, \quad s = \sqrt n",
                "Solve for t'. This is the shift formula, with shift s.",
            ),
            (
                r"t = 0 \to 0, \quad t = 1 \to 1",
                "The ends stay put, everything between moves towards noise.",
            ),
        ],
        height=190,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [Stable Diffusion 3](https://arxiv.org/abs/2403.03206) derived this for large images. Real pixels and frames are not exact copies, so the best $s$ is found by trial. The shift also says **where to spend the steps**. Below, the purple ticks are 20 steps of a generation. Raise the frames and pixels, then repair the damage with $s$.
    """)
    return


@app.cell(hide_code=True)
def _():
    window = mo.ui.anywidget(Window())
    window  # noqa: B018
    return (window,)


@app.cell(hide_code=True)
def _(window):
    _v = window.value
    _big = _v["frames"] >= 4 and _v["pixels"] >= 4
    _solved = _big and _v["inside"] >= 5
    mo.callout(
        mo.md(
            f"**Solved.** With s = {_v['s']}, {_v['inside']} of 20 steps work where a large video is decided."
            if _solved
            else "**Challenge.** Take 16 frames and 256 pixels per patch or more. Without a shift, at most 1 of the 20 steps lands in the window. Get 5 in."
        ),
        kind="success" if _solved else "info",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The large models all lean this way. [Stable Video Diffusion](https://arxiv.org/abs/2311.15127) shifts its training towards noise. Movie Gen copies the first 25 steps of a 250-step walk, then hurries through the rest in 25. [HunyuanVideo](https://arxiv.org/abs/2412.03603) uses $s = 7$ for 50 steps and 17 for fewer than 20.

    *A limit of this toy:* its denoiser is perfect, so it makes good videos even with badly placed steps. Trained networks don't: with 10 steps, HunyuanVideo's authors saw clear differences between ways of placing them.

    ### Did it add up?

    One test was reported for many early models: UCF-101, without training on it.
    """)
    return


@app.cell(hide_code=True)
def _():
    _data = pd.DataFrame(
        [
            ("CogVideo (2022, not diffusion)", 701.59, "other"),
            ("Video LDM (2023)", 550.61, "diffusion"),
            ("Make-A-Video (2022)", 367.23, "diffusion"),
            ("PYoCo (2023)", 355.20, "diffusion"),
            ("Stable Video Diffusion (2023)", 242.02, "diffusion"),
        ],
        columns=["model", "fvd", "kind"],
    )
    _base = alt.Chart(_data).encode(
        y=alt.Y("model:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelFontSize=12)),
        x=alt.X("fvd:Q", title="FVD (lower is better)", axis=alt.Axis(grid=False)),
    )
    mo.ui.altair_chart(
        (
            _base.mark_bar(cornerRadiusEnd=4, height=20).encode(
                color=alt.Color(
                    "kind:N",
                    scale=alt.Scale(domain=["other", "diffusion"], range=["#8a8f98", "#2f7fe0"]),
                    legend=None,
                ),
                tooltip=[alt.Tooltip("model:N"), alt.Tooltip("fvd:Q", title="FVD")],
            )
            + _base.mark_text(align="left", dx=6, fontSize=12, color="#8a8f98").encode(
                text=alt.Text("fvd:Q", format=".0f")
            )
        ).properties(width=400, height=170),
        chart_selection=False,
        legend_selection=False,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Numbers as listed in the Stable Video Diffusion paper. Its authors credit careful data most: they removed cuts, still scenes and clips full of text, and a model trained on the cleaned set beat one trained on the larger raw set.

    ## 4. Stream the frames

    So far, all frames had the same noise level, so all finish at the same moment. But why should they? Generate, then try the other buttons.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Stream())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [Diffusion Forcing](https://arxiv.org/abs/2407.01392) trains with a random noise level **per frame**. One model can then handle every schedule above. Tilting costs no extra cleaning; it only brings the first frame forward.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"\text{total} = F \cdot S",
                "F frames, S steps each. This holds for every schedule: each frame needs its S steps.",
            ),
            (
                r"\text{all together: first frame after } F \cdot S",
                "Each of the S network calls cleans all F frames.",
            ),
            (
                r"\text{one by one: first frame after } S",
                "Each call cleans only one frame, and the first is done after S calls. The wait is F times shorter.",
            ),
            (
                r"S = 50 \to 4",
                "Fewer steps shorten the rest: CausVid needs 4 instead of 50, so 12.5 times less work.",
            ),
        ],
        height=175,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    To stream, a frame must not look at later ones, since they don't exist yet. [CausVid](https://arxiv.org/abs/2412.07772) turns a finished model, which looks both ways, into such a **causal** one: the slow model is the teacher and judges what the fast student makes (*distribution matching distillation*).

    ## 5. Survive your own mistakes

    In a stream, each frame builds on the model's own last frames. Below, three small networks learned to draw the next frame of a ball that moves 1 pixel per frame. They differ only in the past they were trained on.
    """)
    return


@app.cell(hide_code=True)
def _():
    slip = mo.ui.slider(0, 0.06, 0.01, value=0.03, label="Slip per frame", show_value=True)
    run = mo.ui.slider(1, 12, 1, value=1, label="Training run", show_value=True)
    mo.hstack([slip, run], justify="start", gap=2)
    return run, slip


@app.cell(hide_code=True)
def _(run, slip):
    _names = {
        "clean": "Trained on real pasts",
        "noisy": "Trained on noisy real pasts",
        "own": "Trained on its own videos",
    }
    _films = []
    for _kind, _model in train_next_frame(run.value - 1, slip.value).items():
        _x = roll_out(
            _model,
            picture(np.arange(4, 36, 4.0)),
            90,
            slip.value,
            np.random.default_rng(5),
            0.05 if _kind == "noisy" else 0.0,
        )
        _gap = nearest_real(_x[-1])[1].mean()
        _state = "still a ball" if _gap < 0.45 else "damaged" if _gap < 1 else "lost"
        _films.append(
            [
                _names[_kind],
                np.round(_x[:, 0], 2).tolist(),
                f"Distance to a real frame at the end, average of 8 videos: {_gap:.2f} ({_state})",
            ]
        )
    mo.ui.anywidget(Films(films=_films))
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Time runs down for 90 frames. *Slip* is a small random error added to each new frame, as an imperfect model makes. All three networks have the same size.

    Averaged over 12 training runs with slip 0.03, the distance after 150 frames was 2.8 for real pasts, 0.9 for noisy pasts and 0.2 for own videos. (A blank screen would be at 1.7.) Why do small slips become large?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"e_{k+1} = g\,e_k + \delta",
                "A simple model of the error e: each frame multiplies the old error by g and adds a new slip δ.",
            ),
            (
                r"e_n = \delta\,(1 + g + g^2 + \dots + g^{n-1})",
                "Start without error and apply the rule n times.",
            ),
            (
                r"g < 1: \quad e_n < \frac{\delta}{1 - g}",
                "If the model shrinks old errors, the sum stays bounded, however long the video.",
            ),
            (
                r"g > 1: \quad e_n = \delta\,\frac{g^n - 1}{g - 1}",
                "If it enlarges them, they explode. With g = 1.1, 90 frames multiply a slip by about 53,000.",
            ),
            (
                r"\text{perfect pasts say nothing about } g",
                "There e = 0 always, so training never sees or punishes a bad g. Its own videos show it.",
            ),
        ],
        height=190,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [Self Forcing](https://arxiv.org/abs/2506.08009) does this with real models: it generates the whole video in training, then compares it as a whole with real ones. (Our toy uses a simpler correction: aim at the frame after the closest real frame.) In its frame-by-frame test, it scored 84.3 on VBench, against 80.6 with noisy pasts and 78.1 with real ones.

    [Causal Forcing](https://arxiv.org/abs/2602.02214) then found a flaw in how such students begin: their first lessons came from a teacher that sees the future, which they can't copy. A causal teacher fixed it.

    ## 6. The rival recipe: video as tokens

    A model that builds on its own last output? Language models have always done that. So why not write a video like a sentence? Cut each frame into tiles, and replace each tile by the number of the closest one in a fixed list: a **token**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Tokens())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    Again, this toy uses the best possible guesser, so the red tokens come only from choosing too many at once. Why does that go wrong?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"P(z_1, z_2, z_3) = P(z_1)\,P(z_2 \mid z_1)\,P(z_3 \mid z_1, z_2)",
                "Always true, for any tokens. So writing one by one can be exact, but needs one call per token.",
            ),
            (
                r"\text{one round: } P(z_1)\,P(z_2)\,P(z_3)",
                "All at once: each token is chosen without seeing the others.",
            ),
            (
                r"\text{ball left or right, } \tfrac12 \text{ each}",
                "Say k tokens must agree on where the ball is. Each one alone is guessed perfectly.",
            ),
            (
                r"P(\text{all agree}) = 2 \cdot \left(\tfrac12\right)^k = \left(\tfrac12\right)^{k-1}",
                "All left, or all right. For k = 10, that is 1 in 512.",
            ),
            (
                r"\text{first 1, then the rest: } P = 1",
                "Once one token has decided, the others can follow. A few rounds in a good order do most of the work.",
            ),
        ],
        height=190,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    This is the history of the field in one slider:

    - **One by one.** [VideoGPT](https://arxiv.org/abs/2104.10157) and [CogVideo](https://arxiv.org/abs/2205.15868) wrote tokens in order, like text.
    - **Many at once, surest first.** [MAGVIT](https://arxiv.org/abs/2212.05199) needs 12 rounds, and is 60 times faster than one by one. [Phenaki](https://arxiv.org/abs/2210.02399) fills tokens too, with a new prompt for each part of a long video.
    - **A longer list.** [MAGVIT-v2](https://arxiv.org/abs/2310.05737) raised it to 262,144 tokens. In a frame prediction test, FVD fell from 9.9 to 4.3, below the 16.2 of a diffusion model.
    - **One model for everything.** [VideoPoet](https://arxiv.org/abs/2312.14125) and [Emu3](https://arxiv.org/abs/2409.18869) put words, pictures and video into one list.

    | | Diffusion | Tokens |
    | :--- | :--- | :--- |
    | A video is | numbers, cleaned step by step | symbols, filled in |
    | Detail is lost | in the compressor | in the compressor and in the fixed list |
    | Naturally good at | parallel work, fine detail | streaming, mixing with text |

    The two are growing together. [NOVA](https://arxiv.org/abs/2412.14169) keeps the order but drops the list: a small diffusion model draws each piece. And the streaming models of section 5 are diffusion models that write frames in order.

    ## 7. Follow the text

    For a token model, a prompt is just more tokens in front. A diffusion model reads text through attention, yet often follows it only loosely. The main cure is **guidance**: guess with the text and without it, then exaggerate the difference.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Guide())
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    In this toy, captions describe fast balls more reliably than slow ones. That is why strong guidance prefers fast balls. But why should exaggerating work at all?
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"p(x \mid y) = \frac{p(x)\;p(y \mid x)}{p(y)}",
                "Bayes' rule. x: the noisy video, y: the text.",
            ),
            (
                r"S(x \mid y) = S(x) + S(y \mid x)",
                "Take logarithms, then slopes in x, written S. The text's own chance p(y) has no x, so its slope is 0.",
            ),
            (
                r"S(y \mid x) = S(x \mid y) - S(x)",
                "So 'does this look like the text?' is the difference of two guesses. No extra judge is needed.",
            ),
            (
                r"S_w = S(x) + w\,\big(S(x \mid y) - S(x)\big)",
                "Guidance: follow that difference w times as far.",
            ),
            (
                r"S_w = \text{slope of } \log\big[\,p(x)\;p(y \mid x)^w\,\big]",
                "At this noise level, the text counts to the power w. Videos that show it clearly win; borderline ones vanish.",
            ),
            (
                r"D_w = D + w\,(D_y - D)",
                "Best guesses obey D = (x + t²S)/(1 − t), Tweedie's formula. So mixing S means mixing D.",
            ),
        ],
        height=190,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [Classifier-free guidance](https://arxiv.org/abs/2207.12598) comes from images. Video needed three additions:

    - **Not too much.** In Video Diffusion Models, raising the weight from 1 to 5 made single frames clearer (a score rose from 10.8 to 14.8) but the videos less real (FVD rose from 42 to 164). Imagen Video therefore switches between strong and weak guidance, and Stable Video Diffusion raises it from the first frame to the last.
    - **Better captions.** Move the second slider: it raises obedience without extra guidance. Most online videos have poor captions or none, so CogVideoX, Movie Gen and Wan let another model describe every clip in detail. Movie Gen also rewrites your short prompt into the same style.
    - **Careful first steps.** [CFG-Zero*](https://arxiv.org/abs/2503.18886) found that guided flow matching goes wrong at the very start, where the network is least accurate, and skips those steps.

    Guidance asks the model twice per step, so it doubles the work. HunyuanVideo and others train a student that needs only one call.

    ## 8. Move the camera

    "The camera moves right" is still vague. How far? Does it slide or turn? Movie Gen sorts its captions into 16 kinds of camera motion, but a film-maker wants an exact path. See what a path does to our screen.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(Camera())
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"x = f\,\frac{X}{Z}",
                "A thing X to the right and Z ahead appears at x on the screen. f is the zoom. (Similar triangles.)",
            ),
            (
                r"\text{slide by } s: \quad x' = f\,\frac{X - s}{Z} = x - \frac{f s}{Z}",
                "It moves by fs/Z on the screen. Near things (small Z) move most: this is parallax.",
            ),
            (
                r"\text{turn by } \theta: \quad x' = f \tan(\varphi - \theta)",
                "It was seen under the angle φ, where x = f tan φ. The distance Z doesn't appear at all.",
            ),
            (
                r"\text{only a slide needs } Z",
                "So to slide a camera correctly, a video model must know how far away things are.",
            ),
        ],
        height=190,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    [MotionCtrl](https://arxiv.org/abs/2312.03641) gave the model the camera's position and direction for each frame. [CameraCtrl](https://arxiv.org/abs/2404.02101) went further and tells **every pixel** which line it looks along: the purple ray. A direction $d$ alone isn't enough, because a slid camera has the same directions. So it adds the **moment** $m$.
    """)
    return


@app.cell(hide_code=True)
def _():
    proof(
        [
            (
                r"m = o \times d = o_x d_z - o_z d_x",
                "o: where the camera is, d: where the pixel looks. In our flat world m is one number, in 3D it is three.",
            ),
            (
                r"d \times d = d_x d_z - d_z d_x = 0",
                "A direction has no moment with itself.",
            ),
            (
                r"(o + \lambda d) \times d = o \times d + \lambda\,(d \times d) = m",
                "Any other point on the same line gives the same m. So (m, d) describes the line itself.",
            ),
            (
                r"|m| = \text{distance to the line}",
                "Measured from the origin, as d has length 1. Slide sideways: m changes, d doesn't.",
            ),
        ],
        height=190,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    These six numbers per pixel (*Plücker coordinates*) make a picture-shaped signal, so a small plug-in can add them to a finished model, like the motion layer of section 1. What improved since:

    - **Right moment.** [AC3D](https://arxiv.org/abs/2411.18673) found that a model settles the camera in about the first 10% of its steps, the noisy window of section 3. Steering only early steps gave about 30% better camera following and 15% better pictures.
    - **Real memory.** [GEN3C](https://arxiv.org/abs/2503.03751) estimates depth, stores what it has shown as 3D points, and lets the model fill in only what is new. That answers the proof: sliding needs depth.
    - **Filming again.** [ReCamMaster](https://arxiv.org/abs/2503.11647) takes an existing video and a new path. Such pairs barely exist, so it learned from 136,000 rendered videos.
    - **Any lens.** [UCPE](https://arxiv.org/abs/2512.07237) describes rays relative to each other, so the result doesn't depend on where the origin is, and includes the lens.

    ## Putting it together

    Back to the generator itself: switch its ideas on, one at a time. The bill is for a 5-second clip of a real model's size.
    """)
    return


@app.cell(hide_code=True)
def _():
    _models = train_next_frame(0, 0.03, kinds=("own",))
    _start = picture(np.array([4.0]))
    _drift, _steady = (
        np.round(roll_out(_models[_k], _start, 64, 0.03, np.random.default_rng(5))[:, 0], 2).tolist()
        for _k in ("clean", "own")
    )
    build = mo.ui.anywidget(Build(drift=_drift, steady=_steady))
    build  # noqa: B018
    return (build,)


@app.cell(hide_code=True)
def _(build):
    _v = build.value
    _lasts = _v["motion"] and _v["stream"] and _v["own"]
    _solved = _lasts and _v["squeeze"] and _v["few"]
    _good = _lasts and _v["few"]
    mo.callout(
        mo.md(
            "**Solved.** All five together: the first picture needs about 9,000 times less work than with motion layers alone."
            if _solved
            else "**Nearly.** The first picture is fast, but the whole clip still costs too much."
            if _good
            else "**Challenge.** Make a long video that holds together, with less than 100 million pairs until the first picture and less than 3 billion for the clip."
        ),
        kind="success" if _solved else "info",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    The picture comes from the toys above, and the bill counts only pairs of patches in attention. Stronger noise is missing here because it changes quality, not cost; guidance would double both bars. Streaming works in chunks of 3 squeezed frames, each looking at itself and the past.

    **What came next?** Sound. The open model [LTX-2](https://arxiv.org/abs/2601.03233) cleans up picture and sound together, and [OmniForcing](https://arxiv.org/abs/2603.11647) (2026) streams both at about 25 frames per second, with the ideas of sections 4 and 5.

    ## Try the shift yourself

    Write the formula of section 3. Click outside the box to test it.
    """)
    return


@app.cell(hide_code=True)
def _():
    editor = mo.ui.code_editor(
        dedent("""
        def shift(t, copies):
            # t: noise level for one copy, from 0 to 1
            # copies: how many copies of each value the video holds
            s = copies
            return s * t
        """).strip(),
        language="python",
        min_height=130,
    )
    editor  # noqa: B018
    return (editor,)


@app.cell(hide_code=True)
def _(editor):
    _cases = [
        ("one copy changes nothing", (0.3, 1), 0.3),
        ("no noise stays no noise", (0.0, 16), 0.0),
        ("pure noise stays pure noise", (1.0, 16), 1.0),
        ("16 copies at level 0.5", (0.5, 16), 0.8),
        ("100 copies at level 0.2", (0.2, 100), 2 / 2.8),
    ]
    try:
        _out = [float(o) for o in run_reader_code(editor.value, "shift", [c[1] for c in _cases])]
        _ok = [abs(o - c[2]) < 1e-6 for o, c in zip(_out, _cases)]
        _lines = [
            f"- {'✓' if ok else '✗'} {c[0]}: {o:.3f}" + ("" if ok else f", should be {c[2]:.3f}")
            for ok, o, c in zip(_ok, _out, _cases)
        ]
        _text = ("**All right.**\n\n" if all(_ok) else "") + "\n".join(_lines)
        _kind = "success" if all(_ok) else "warn"
    except Exception as _error:  # noqa: BLE001, the reader's code can fail in any way
        _text, _kind = f"`{type(_error).__name__}: {_error}`", "danger"
    mo.callout(mo.md(_text), kind=_kind)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion(
        {
            "Solution": mo.md(
                "`s = copies ** 0.5`, then `return s * t / (1 + (s - 1) * t)`. The root is there because averaging shrinks noise by √n, not by n."
            )
        }
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## Take it with you

    `video_tools.py` turns an image transformer block into a video block, trains it with flow matching, and adds guidance and camera rays. It was tested on random inputs, not on a full training run.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Motion layer (1)": mo.md(
                        f"```python\n{part('class MotionLayer', 'def shift')}\n```"
                    ),
                    "Noise (1 and 3)": mo.md(
                        f"```python\n{part('def shift', 'def flow_matching_loss')}\n```"
                    ),
                    "Train and sample (3 and 4)": mo.md(
                        f"```python\n{part('def flow_matching_loss', 'def guided')}\n```"
                    ),
                    "Text and camera (7 and 8)": mo.md(
                        f"```python\n{part('def guided', None)}\n```"
                    ),
                }
            ),
            mo.download(CODE.encode(), filename="video_tools.py", label="Download video_tools.py"),
        ]
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ### Check yourself

    Drag each cure to its problem.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.ui.anywidget(
        MatchingWidget(
            question="What repairs it?",
            left=[
                "Each frame is fine, but the video flickers",
                "A fast object can't find its own past",
                "Full attention is too expensive",
                "Averaging frames reveals the hidden picture",
                "Nothing to see until the last step",
                "Long videos fall apart",
                "Tokens chosen at once contradict each other",
                "The video ignores half of the prompt",
                "“Move right” could mean slide or turn",
            ],
            right=[
                "Squeeze time with a causal compressor",
                "Train on the model's own videos",
                "Motion layers in a frozen image model",
                "Give each frame its own noise level",
                "Full attention over space and time",
                "Shift towards stronger noise",
                "Exaggerate what the text changes",
                "Give every pixel its ray",
                "Fill them in rounds, surest first",
            ],
            correct_matches={0: 2, 1: 4, 2: 0, 3: 5, 4: 3, 5: 1, 6: 8, 7: 6, 8: 7},
        )
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    **Left out:** steering single objects, editing videos, training on human preferences, and [Lumiere](https://arxiv.org/abs/2401.12945), which makes all frames at once with a U-Net that also shrinks time. Results are the authors' own.
    """)
    return


if __name__ == "__main__":
    app.run()
