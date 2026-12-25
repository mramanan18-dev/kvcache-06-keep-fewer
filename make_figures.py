"""EdgeLayer K6 · Keep fewer pages: draws every figure and table in the post.

Run:  python make_figures.py        (writes PNGs and one GIF to ./figures)
Needs: numpy, matplotlib, pillow. Uses block_memory.py from this folder.
Numbers are cited from the papers named in the post, or are arithmetic. No model is run.
"""
import io
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image

import block_memory as bm

OUT = "figures"
os.makedirs(OUT, exist_ok=True)

# ---------- shared style (same as the K5 post) ----------
NAVY, TEAL, ORANGE, GREY, LIGHT, INK = "#1f4e79", "#2a9d8f", "#e76f51", "#8d99ae", "#eef2f6", "#222222"
TEAL_L, ORANGE_L, MUTED, GONE = "#e3f4f1", "#fde8e2", "#555555", "#e4e8ed"
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": "#555555",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 12.5, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fc=LIGHT, ec=NAVY, fs=10.5, bold=False, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, color=NAVY, lw=1.6, ls="-", rad=0.0, scale=14):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=scale, color=color,
                                 lw=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


# ---------- F1: which pages each rule keeps ----------
Q1_PAGE, Q2_PAGE = 13, 27          # pages holding the two answers (illustrative)
KEEPS = [                          # 12 of 40 pages each
    ("StreamingLLM", "the start and the end", [1, 2] + list(range(31, 41))),
    ("H2O", "pages read most so far", [1, 2, 5, 9, 10, 18, 19, 23, 34, 38, 39, 40]),
    ("SnapKV", "pages question 1 points to", [1, 7, 8, 12, 13, 14, 15, 21, 22, 33, 39, 40]),
    ("KVzip", "pages needed to rebuild the text", [1, 4, 8, 11, 13, 17, 20, 24, 27, 31, 35, 39]),
]


def f1():
    fig, ax = canvas(12.6, 4.9)
    x0, cw = 3.05, 0.2
    px = lambda p: x0 + (p - 1) * cw
    assert all(len(set(k)) == 12 for *_, k in KEEPS)
    for page, lab in ((Q1_PAGE, "answer to\nquestion 1"), (Q2_PAGE, "answer to\nquestion 2")):
        ax.add_patch(Rectangle((px(page) - 0.045, 0.74), cw + 0.06, 3.3, fc="none", ec=ORANGE, lw=1.5, zorder=5))
        ax.text(px(page) + cw / 2, 4.13, lab, ha="center", va="bottom", fontsize=9.5, color=INK, linespacing=1.2)
    y = 3.42
    for name, rule, keep in KEEPS:
        ax.text(0.05, y + 0.36, name, fontsize=11.5, fontweight="bold", color=NAVY, va="center")
        ax.text(0.05, y + 0.09, rule, fontsize=9.3, color=MUTED, va="center")
        for p in range(1, 41):
            ax.add_patch(Rectangle((px(p), y), cw - 0.03, 0.5, fc=TEAL if p in keep else GONE, ec="none"))
        a, b = Q1_PAGE in keep, Q2_PAGE in keep
        txt = {(True, True): "both answers kept", (True, False): "only answer 1 kept",
               (False, False): "both answers gone"}[(a, b)]
        ax.text(px(41) + 0.1, y + 0.25, txt, fontsize=10, va="center", color=INK)
        y -= 0.85
    for x, fc, lab in ((x0, TEAL, "page kept (12 of 40)"), (x0 + 2.5, GONE, "page torn out")):
        ax.add_patch(Rectangle((x, 0.2), 0.3, 0.22, fc=fc, ec="none"))
        ax.text(x + 0.4, 0.31, lab, fontsize=9.5, va="center")
    ax.text(x0 + 4.6, 0.31, "Illustration, not measured data.", fontsize=9, color=MUTED, va="center")
    save(fig, "f1_what_each_keeps.png")


# ---------- F2: SnapKV, step by step (GIF) ----------
REPORT = "Travel was discussed . Pune revenue rose 2.4 million last year . Office moved .".split()
ASK = "How much did Pune revenue rise ?".split()
RAW = dict(zip(range(len(REPORT)), [.40, .10, .08, .05, .80, .70, .35, .95, .15, .06, .12, .05, .10, .20, .05]))
KEEP_K = 6


def f2_scores():
    raw = np.array([RAW[i] for i in range(len(REPORT))])
    pad = np.pad(raw, 1)
    pooled = np.max([pad[:-2], pad[1:-1], pad[2:]], axis=0)      # highest score among close neighbours
    keep = set(np.argsort(-pooled, kind="stable")[:KEEP_K])
    return raw, pooled, keep


def f2_frame(step, t):
    """step 0 prompt · 1 vote · 2 smooth · 3 keep · 4 answer; t runs 0 to 1 inside a step."""
    raw, pooled, keep = f2_scores()
    fig, ax = canvas(12.4, 5.2)
    titles = ["The prompt: report first, question last",
              "Step 1. The last tokens vote",
              "Step 2. Smooth the scores",
              "Step 3. Keep the winners, delete the rest",
              "Now the answer starts, with a much smaller cache"]
    subs = ["Every token has a page of notes in the cache.",
            "How much attention does the question pay to each earlier token?",
            "Each token takes the highest score among its close neighbours, so whole phrases survive.",
            "Each head keeps its top-scoring tokens, plus the final window.",
            "“million” had a low score of its own. Smoothing saved it."]
    ax.text(0.1, 4.95, titles[step], fontsize=14.5, fontweight="bold", color=NAVY, va="center")
    ax.text(0.1, 4.58, subs[step], fontsize=11, color=MUTED, va="center")
    for i in range(5):
        ax.add_patch(Rectangle((10.9 + i * 0.28, 4.88), 0.2, 0.12, fc=NAVY if i <= step else GONE, ec="none"))

    toks = REPORT + ASK
    widths = [0.2 + 0.088 * len(w) for w in toks]
    gap = 0.045
    scale = (12.15 - gap * (len(toks) - 1) - 0.2) / sum(widths)
    widths = [w * scale for w in widths]
    xs, x = [], 0.1
    for i, w in enumerate(widths):
        if i == len(REPORT):
            x += 0.2
        xs.append(x); x += w + gap
    base, ty, th = 1.95, 1.3, 0.5
    n = len(REPORT)

    if step == 0:
        for i in range(len(toks)):                      # one page of notes per token
            cx = xs[i] + widths[i] / 2
            ax.add_patch(Rectangle((cx - 0.13, base + 0.1), 0.26, 0.36, fc="white", ec=ORANGE if i >= n else NAVY, lw=1.2))
            for k in range(3):
                ax.plot([cx - 0.08, cx + 0.08], [base + 0.2 + k * 0.08] * 2, color=GREY, lw=1)
        ax.text(0.1, base + 0.75, "one page of notes per token", fontsize=10, color=MUTED, va="center")
    if step >= 1:
        bars = {1: raw * t, 2: raw + (pooled - raw) * t}.get(step, pooled)
        for i in range(n):
            h = bars[i] * 1.75
            col = NAVY
            if step >= 3:
                col = TEAL if i in keep else GREY
            a = (1 - t * 0.8) if (step == 3 and i not in keep) else (0.2 if step > 3 and i not in keep else 1)
            ax.add_patch(Rectangle((xs[i] + widths[i] * 0.18, base), widths[i] * 0.64, max(h, 0.015), fc=col, ec="none", alpha=a))
            if step == 2 and pooled[i] > raw[i]:
                ax.add_patch(Rectangle((xs[i] + widths[i] * 0.18, base + raw[i] * 1.75), widths[i] * 0.64,
                                       max(h - raw[i] * 1.75, 0), fc=ORANGE, ec="none"))
        if step == 1:
            src = xs[n] + sum(widths[n:]) / 2 + 0.1
            for i in (0, 4, 5, 6, 7):
                ax.add_patch(FancyArrowPatch((src, ty - 0.04), (xs[i] + widths[i] / 2, ty - 0.04), arrowstyle="-|>",
                             mutation_scale=9, color=ORANGE, lw=0.5 + 2.6 * raw[i], alpha=0.75 * t,
                             connectionstyle="arc3,rad=-0.16"))

    for i, (w, xx, ww) in enumerate(zip(toks, xs, widths)):
        q = i >= n
        fc, ec, tc, alpha = (ORANGE_L, ORANGE, INK, 1) if q else (LIGHT, NAVY, INK, 1)
        if step >= 3 and not q:
            if i in keep:
                fc, ec = TEAL_L, TEAL
            else:
                fc, ec, tc = "white", "#c9d0d8", "#a9b2bd"
                alpha = 1 - 0.55 * t if step == 3 else 0.45
        ax.add_patch(FancyBboxPatch((xx + 0.02, ty), ww - 0.04, th, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=fc, ec=ec, lw=1.2, alpha=alpha))
        ax.text(xx + ww / 2, ty + th / 2, w, ha="center", va="center", fontsize=8.7, color=tc, alpha=alpha)
    if step != 1:
        ax.text(xs[0], ty - 0.2, "report", fontsize=10, color=NAVY, va="center")
        ax.text(xs[n], ty - 0.2, "question = final window", fontsize=10, color=INK, va="center")
    if step == 2:
        for xl, c, lab in ((0.1, NAVY, "the token's own score"), (2.5, ORANGE, "raised by a neighbour")):
            ax.add_patch(Rectangle((xl, 0.47), 0.25, 0.18, fc=c, ec="none"))
            ax.text(xl + 0.33, 0.56, lab, fontsize=10, va="center")
    if step >= 3:
        for xl, c, lab in ((0.1, TEAL, "kept"), (1.1, ORANGE, "kept: final window"), (3.2, "#c9d0d8", "deleted")):
            ax.add_patch(Rectangle((xl, 0.47), 0.25, 0.18, fc=c, ec="none"))
            ax.text(xl + 0.33, 0.56, lab, fontsize=10, va="center")
        if step == 4:
            box(ax, 6.2, 0.38, 1.75, 0.38, f"{KEEP_K + len(ASK)} of {len(toks)} tokens left", fc=TEAL_L, ec=TEAL, fs=10)
            arrow(ax, 8.02, 0.57, 8.55, 0.57)
            box(ax, 8.62, 0.38, 3.0, 0.38, "Pune revenue rose 2.4 million.", fs=10.5, bold=True)
    ax.text(0.1, 0.08, "Scores are made up to show the steps. One attention head shown; a real prompt has thousands of tokens.",
            fontsize=9, color=MUTED, va="center")
    return fig


def f2():
    frames, times = [], []
    def add(step, t, ms):
        fig = f2_frame(step, t)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches=None)
        plt.close(fig); buf.seek(0)
        frames.append(Image.open(buf).convert("RGB")); times.append(ms)
    add(0, 1, 2400)
    for step, hold in ((1, 2800), (2, 3400), (3, 3000)):
        for t in np.linspace(0.15, 0.9, 6):
            add(step, t, 90)
        add(step, 1, hold)
    add(4, 1, 4200)
    strip = Image.new("RGB", (frames[0].width, frames[0].height * 4))      # one palette for all frames
    for k, idx in enumerate((7, 14, 21, len(frames) - 1)):
        strip.paste(frames[idx], (0, k * frames[0].height))
    pal = strip.quantize(128, method=Image.Quantize.MEDIANCUT)
    table = np.array(pal.getpalette()[:128 * 3]).reshape(-1, 3)
    table[table.min(axis=1) >= 250] = 255                                   # keep the background pure white
    pal.putpalette(table.flatten().tolist())
    gif = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    gif[0].save(os.path.join(OUT, "f2_snapkv_steps.gif"), save_all=True, append_images=gif[1:], duration=times, loop=0,
                optimize=False)
    print("wrote f2_snapkv_steps.gif")
    f2_still()


def f2_still():
    """All three steps in one picture, for email."""
    raw, pooled, keep = f2_scores()
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.6), gridspec_kw={"hspace": 0.62})
    x = np.arange(len(REPORT))
    own = "the token's own score"
    axes[0].bar(x, raw, color=NAVY, width=0.62)
    axes[0].set_title("Step 1. The last tokens vote: attention from the question to each report token", loc="left")
    axes[1].bar(x, raw, color=NAVY, width=0.62, label=own)
    axes[1].bar(x, pooled - raw, bottom=raw, color=ORANGE, width=0.62, label="raised by a neighbour")
    axes[1].set_title("Step 2. Smooth: each token takes the highest score among its neighbours", loc="left")
    axes[1].legend(frameon=False, fontsize=9.5, loc="upper right")
    for i in x:
        axes[2].bar(i, pooled[i], color=TEAL if i in keep else GONE, width=0.62)
    axes[2].set_title(f"Step 3. Keep the top {KEEP_K} (and the question itself), delete the rest", loc="left")
    for k, ax in enumerate(axes):
        ax.set_xticks(x, REPORT, fontsize=10); ax.set_yticks([]); ax.set_ylim(0, 1.08); ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", length=0)
        if k == 2:
            for i, lab in enumerate(ax.get_xticklabels()):
                lab.set_color(INK if i in keep else "#a9b2bd"); lab.set_fontweight("bold" if i in keep else "normal")
    fig.text(0.125, 0.045, "Question: “How much did Pune revenue rise?”  Scores are made up to show the steps; one head shown.",
             fontsize=9, color=MUTED)
    save(fig, "f2_snapkv_steps_still.png")


# ---------- F3: KVzip steps ----------
def f3():
    fig, ax = canvas(12.6, 4.15)
    keep = [0, 3, 7, 10, 12, 16, 19]
    def strip(x, y, n=20, cw=0.13, kept=None, heights=None):
        for i in range(n):
            if heights is not None:
                on = i in keep
                ax.add_patch(Rectangle((x + i * cw, y), cw - 0.03, heights[i], fc=TEAL if on else GREY, ec="none"))
            else:
                on = kept is None or i in kept
                ax.add_patch(Rectangle((x + i * cw, y), cw - 0.03, 0.42, fc=(NAVY if kept is None else TEAL) if on else GONE, ec="none"))
    heads = ["1. Read the document", "2. Ask the model to repeat it", "3. Keep the pages it used"]
    subs = ["the full notebook", "“Repeat the previous context:” + the text.\nWhich pages does it look back at?",
            "one trimmed notebook,\ngood for any question"]
    xs = [0.1, 4.0, 9.0]; ws = [2.9, 4.0, 3.4]
    for x, w, h, s in zip(xs, ws, heads, subs):
        ax.add_patch(FancyBboxPatch((x, 1.0), w, 2.95, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=NAVY, lw=1.4))
        ax.text(x + 0.15, 3.68, h, fontsize=11.5, fontweight="bold", color=NAVY, va="center")
        ax.text(x + 0.15, 1.38, s, fontsize=9.8, color=INK, va="center", linespacing=1.3)
    strip(0.25, 2.2)
    rng = np.random.default_rng(3)
    hts = [0.75 + 0.35 * rng.random() if i in keep else 0.05 + 0.16 * rng.random() for i in range(20)]
    strip(4.65, 1.95, heights=hts)
    ax.text(4.65, 3.25, "most attention each page received", fontsize=9.5, color=MUTED, va="center")
    strip(9.35, 2.2, kept=keep)
    arrow(ax, 3.1, 2.4, 3.92, 2.4); arrow(ax, 8.1, 2.4, 8.92, 2.4)
    box(ax, 4.75, 0.2, 2.5, 0.42, "Your question isn't used", fc=ORANGE_L, ec=ORANGE, fs=10.3)
    ax.text(7.5, 0.41, "Cost: about 2× the first read, paid once per document. Illustration.", fontsize=9, color=MUTED, va="center")
    save(fig, "f3_kvzip_steps.png")


# ---------- F4: the second question ----------
# Points read off the vector chart in KVzip (arXiv 2505.23416), Figure 2: SQuAD, Llama 3.1 8B.
SHARE = np.arange(10, 101, 10)
_y = lambda v: 40 + (np.array(v) - 1.44) / (65.09 - 1.44) * 60       # chart units -> accuracy %
FRESH = _y([50.28, 52.43, 55.66, 57.80, 57.58, 57.80, 57.68, 57.58, 57.80, 57.80])
REUSE = _y([0.00, 15.49, 28.29, 39.35, 47.24, 52.26, 54.53, 56.67, 57.21, 57.80])
KVZIP = _y([46.32, 56.22, 57.30, 57.84, 58.26, 58.54, 58.31, 58.01, 57.80, 57.80])


def f4():
    fig, ax = plt.subplots(figsize=(10, 4.9))
    for ys, c, lab, mk in ((KVZIP, TEAL, "KVzip, one trimmed cache for all questions", "o"),
                           (FRESH, NAVY, "SnapKV, fresh read for each question", "s"),
                           (REUSE, ORANGE, "SnapKV, reusing question 1's pages", "D")):
        ax.plot(SHARE, ys, color=c, lw=2.2, marker=mk, ms=7, mec="white", mew=1.3, label=lab, zorder=3)
    ax.set_xlim(104, 6); ax.set_ylim(30, 100)
    ax.set_xticks(SHARE[::-1], [f"{s}%" for s in SHARE[::-1]])
    ax.set_yticks(range(40, 101, 20), [f"{v}%" for v in range(40, 101, 20)])
    ax.grid(axis="y", color="#e4e8ed", lw=0.9); ax.set_axisbelow(True)
    ax.annotate("", xy=(30, REUSE[2] + 1.6), xytext=(30, FRESH[2] - 1.6), arrowprops=dict(arrowstyle="<|-|>", color=MUTED, lw=1.2))
    ax.text(28.9, 78, "at 30% kept:\n91% fresh,\n65% reused", ha="left", va="center", fontsize=10.5, color=INK, linespacing=1.35)
    ax.set_xlabel("share of the cache kept (smaller cache →)"); ax.set_ylabel("questions answered correctly")
    ax.set_title("Eviction works, until you ask a second question", loc="left")
    ax.legend(frameon=False, loc="lower left", fontsize=10)
    fig.text(0.07, -0.05, "SQuAD, Llama 3.1 8B. Redrawn from KVzip (2025), Figure 2; values read off the chart, accurate to about a point.",
             fontsize=9, color=MUTED)
    save(fig, "f4_second_question.png")


# ---------- F5: blocks ----------
def f5():
    blocks, B, kept = 10, 16, 16            # 160 tokens, 10% kept
    # Pick the first random pattern with 2 free blocks: the expected number is 10 x 18.5% = 1.9
    for seed in range(200):
        m = np.zeros(blocks * B, bool); m[np.random.default_rng(seed).permutation(blocks * B)[:kept]] = True
        if (~m.reshape(blocks, B).any(axis=1)).sum() == 2:
            break
    packed = np.arange(blocks * B) < kept
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9), gridspec_kw={"wspace": 0.08})
    for ax, mask, title in ((axes[0], m, "Kept tokens left in place"), (axes[1], packed, "Kept tokens packed together")):
        ax.set_xlim(-0.2, 21.5); ax.set_ylim(-1.9, blocks + 1.5); ax.axis("off")
        g = mask.reshape(blocks, B); free = int((~g.any(axis=1)).sum())
        ax.text(0, blocks + 1.0, title, fontsize=12.5, fontweight="bold", color=NAVY, va="center")
        ax.text(0, blocks + 0.35, f"{blocks * B - kept} of {blocks * B} tokens deleted, {free} of {blocks} blocks free",
                fontsize=10.3, color=INK, va="center")
        for r in range(blocks):
            y = blocks - 1 - r; used = g[r].any()
            ax.add_patch(FancyBboxPatch((0, y + 0.1), B, 0.72, boxstyle="round,pad=0.03,rounding_size=0.1",
                                        fc="white", ec=ORANGE if used else TEAL, lw=1.3))
            for c in range(B):
                ax.add_patch(Rectangle((c + 0.12, y + 0.2), 0.76, 0.52, fc=TEAL if g[r, c] else GONE, ec="none"))
            ax.text(B + 0.45, y + 0.46, "still in use" if used else "free", fontsize=9.8, va="center",
                    color=INK if used else MUTED)
    ax = axes[0]
    for x, fc, ec, lab in ((0, TEAL, "none", "kept token"), (4.9, GONE, "none", "deleted token"),
                           (10.8, "white", ORANGE, "block in use"), (16.6, "white", TEAL, "free block")):
        ax.add_patch(Rectangle((x, -0.95), 0.85, 0.5, fc=fc, ec=ec, lw=1.3)); ax.text(x + 1.15, -0.7, lab, fontsize=9.5, va="center")
    axes[1].text(0, -1.05, "Blocks of 16 tokens. Random deletion, 90% of tokens.\nOn average 18.5% of blocks come free in place.",
                 fontsize=9, color=MUTED, va="center", linespacing=1.4)
    save(fig, "f5_blocks.png")


# ---------- tables ----------
def wide_table(name, header, rows, col_w, title, note, fs=10, mark=(), num_from=None):
    hs = [0.38 + 0.2 * max(c.count("\n") for c in r) for r in rows]
    hh = 0.38 + 0.2 * max(h.count("\n") for h in header)
    nh = 0.45 + 0.17 * note.count("\n")
    W = sum(col_w); H = 0.5 + hh + sum(hs) + nh
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.text(0.08, H - 0.28, title, fontsize=12, fontweight="bold", color=NAVY, va="center")
    top = H - 0.5
    ax.add_patch(Rectangle((0, top - hh), W, hh, fc=NAVY, ec="none"))
    x = 0
    for h, w in zip(header, col_w):
        ax.text(x + 0.1, top - hh / 2, h, color="white", fontsize=fs, fontweight="bold", va="center", linespacing=1.2)
        x += w
    y = top - hh
    for r, (row, h) in enumerate(zip(rows, hs)):
        if r % 2 == 1:
            ax.add_patch(Rectangle((0, y - h), W, h, fc="#f6f8fa", ec="none"))
        x = 0
        for c, (cell, w) in enumerate(zip(row, col_w)):
            if (r, c) in mark:
                ax.add_patch(Rectangle((x, y - h), w, h, fc=mark[(r, c)], ec="none"))
            ax.text(x + 0.1, y - h / 2, cell, fontsize=fs, va="center", linespacing=1.2, color=INK,
                    fontweight="bold" if c == 0 or (r, c) in mark else "normal")
            x += w
        y -= h
        ax.plot([0, W], [y, y], color="#d5dbe1", lw=0.8)
    ax.text(0.08, nh / 2, note, fontsize=9, color=MUTED, va="center", linespacing=1.35)
    save(fig, name)


def t1():
    data = [("64", 33.05, 34.76), ("128", 35.50, 37.25), ("2,048", 41.35, 41.49)]
    rows = [[k, f"{s:.2f}", f"{p:.2f}", f"+{p - s:.2f}"] for k, s, p in data] + [["All (full cache)", "41.46", "41.46", "–"]]
    wide_table("t1_layer_budget.png", ["Tokens kept", "SnapKV", "PyramidKV", "Difference"], rows, [2.2, 1.7, 1.7, 1.7],
               "Sharing the budget between layers helps when it's tiny",
               "Average LongBench score, Llama 3 8B Instruct; higher is better.\nCited from PyramidKV 2024, which reports no sizes between 128 and 2,048.")


def t2():
    pick = [100, 50, 30, 20, 10]
    rows = [[f"{p}%"] + [f"{s[p // 10 - 1]:.0f}%" for s in (FRESH, REUSE, KVZIP)] for p in pick]
    wide_table("t2_second_question.png",
               ["Cache kept", "SnapKV, fresh read\nfor each question", "SnapKV, reusing\nquestion 1's pages", "KVzip, one trimmed cache\nfor all questions"],
               rows, [1.4, 2.1, 2.1, 2.4], "What the second question does to accuracy",
               "SQuAD, Llama 3.1 8B. Read off Figure 2 in KVzip 2025, accurate to about a point.",
               mark={(2, 1): LIGHT, (2, 2): ORANGE_L, (2, 3): TEAL_L})


def t3():
    hdr = ["Method", "How it picks pages", "Safe for a second question?", "Extra cost", "Where"]
    rows = [
        ["StreamingLLM", "First few + most recent", "Only if the answer is recent", "None", "Ollama and llama.cpp do\nsomething similar"],
        ["H2O", "Most attention so far", "Risky", "Needs scores at every step", "Research"],
        ["SnapKV", "Attention from the question", "No", "Very small", "kvpress"],
        ["PyramidKV / CAKE", "Same idea, budget set per layer", "No", "Very small", "kvpress (PyramidKV)"],
        ["KVzip", "Pages needed to repeat the text", "Yes, down to about 30% kept", "About 2× the first read, once", "kvpress, KVzip repo"],
        ["TriAttention", "How far back each head tends to\nlook; generated tokens only", "Yes, the prompt is kept", "Measured once per model", "TensorRT-LLM"],
        ["Fetch from CPU\n(ShadowKV, StrideKV)", "Whatever each step needs", "Yes", "Full cache in CPU memory", "Research"],
    ]
    mark = {(r, 2): (TEAL_L if rows[r][2].startswith("Yes") else ORANGE_L) for r in range(len(rows))}
    wide_table("t3_compare.png", hdr, rows, [1.85, 2.6, 2.45, 2.4, 2.1], "How it compares",
               "Status as of December 2026. Sources in the post's references.", mark=mark)


if __name__ == "__main__":
    f1(); f2(); f3(); f4(); f5()
    t1(); t2(); t3()
