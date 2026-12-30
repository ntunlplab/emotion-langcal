#!/usr/bin/env python3
"""RQ1 rerun, step 20: redraw the RQ1 figures whose original scripts were lost, from the
current emotion_vectors.pkl (topic-matched neutral narratives, no denoising), in the style
of the published versions.

  within-pca-en               English within-language PCA of Ministral-3 14B (Fig. 2a)
  rq1-valence-control-raincloud  full and same-valence cross-language RSA over the 91 pairs
                                 of Ministral-3 14B, with the label-permutation null (Fig. 2c)
  rq1-layerwise-rsa           (a) median RSA over the 78 pairs without Yoruba at every layer,
                              (b) median |r(PC1, valence)| at every layer (not in the paper;
                              Table 21 replaces it, scripts/rq1_rerun/21_layerwise_rsa_table.py)
  rq1-rsa-matrix-grid         RSA matrices of all ten models in the Ministral-3 14B order (Fig. 11, App. F.4)
  pca-3-ling                  English, Arabic, Chinese within-language PCA overlay (Fig. 9, App. F.2)
  pca-family-overlay-en       two checkpoints per family, English (earlier layout, not in the paper)
  pca-family-overlay-en-v3    Procrustes-aligned family overlay, English (Fig. 10, App. F.2; --only family3)

Each figure is also written as .png. Use --only to draw a subset.

    python scripts/rq1_rerun/20_rq1_figures.py
    python scripts/rq1_rerun/20_rq1_figures.py --only raincloud layerwise
"""
import argparse
import pickle
import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde, pearsonr, rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.emotion_metadata import EMOTION_METADATA  # noqa: E402

OUT = ROOT / "figures"
LANGS = ["en", "zh", "ko", "ja", "fr", "de", "pt", "es", "ar", "it", "nl", "sw", "yo", "ps"]
MODELS = [("Ministral-3-14B-Instruct-2512-BF16", "Ministral 3 14B", "#c0392b", 2.4),
          ("Ministral-3-8B-Instruct-2512-BF16", "Ministral 3 8B", "#f08a7e", 1.2),
          ("Qwen2.5-7B-Instruct", "Qwen 2.5 7B", "#1f3b73", 1.2),
          ("Qwen2.5-3B-Instruct", "Qwen 2.5 3B", "#6f9fd8", 1.2),
          ("gemma-4-E4B-it", "Gemma 4 E4B", "#1b7837", 1.2),
          ("gemma-4-E2B-it", "Gemma 4 E2B", "#7fbf7b", 1.2),
          ("Qwen3-8B", "Qwen 3 8B", "#5e3c99", 1.2),
          ("Qwen3-4B", "Qwen 3 4B", "#8c6bb1", 1.2),
          ("Qwen3-1.7B", "Qwen 3 1.7B", "#b4a0d0", 1.2),
          ("Qwen3-0.6B", "Qwen 3 0.6B", "#d6cce6", 1.2)]
PRIMARY = MODELS[0][0]
LANG_COLORS = {"nl": "#08306b", "en": "#08519c", "fr": "#2171b5", "de": "#4292c6", "it": "#6baed6",
               "pt": "#9ecae1", "es": "#c6dbef", "zh": "#a50f15", "ja": "#cb181d", "ko": "#fb6a4a",
               "ar": "#006d2c", "sw": "#31a354", "yo": "#a1d99b", "ps": "#6a51a3"}
POS, NEG = "#c0392b", "#2c5f9e"
INK, MUTED = "#22262a", "#6b7076"
N_PERM = 2000


def payload(tag, lang):
    return pickle.load(open(ROOT / "outputs" / lang / "vectors" / tag / "emotion_vectors.pkl", "rb"))


def unit_at(pk, emos, layer=None):
    if layer is None:
        v = np.stack([np.asarray(pk["vectors"][e], dtype=np.float64) for e in emos])
    else:
        v = np.stack([np.asarray(pk["vectors_by_layer"][e], dtype=np.float64)[layer] for e in emos])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def valence(emos):
    return np.array([1.0 if EMOTION_METADATA[e]["valence"] == "positive" else -1.0 for e in emos])


def pca(v):
    m = v - v.mean(0)
    u, s, vt = np.linalg.svd(m, full_matrices=False)
    return u * s, s ** 2 / (s ** 2).sum(), vt


def rdm(v, keep=None):
    iu = np.triu_indices(len(v), 1)
    d = (1 - v @ v.T)[iu]
    return d if keep is None else d[keep]


def rsa_matrix(vs, keep=None, langs=LANGS):
    r = {l: rankdata(rdm(vs[l], keep)) for l in langs}
    M = np.eye(len(langs))
    for i, j in combinations(range(len(langs)), 2):
        M[i, j] = M[j, i] = np.corrcoef(r[langs[i]], r[langs[j]])[0, 1]
    return M


def style(ax):
    ax.grid(color="#e4e5e7", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9cbce")
    ax.tick_params(colors=MUTED, length=2)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(OUT / f"{name}.png", dpi=250, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf", flush=True)


# Figure 2 panels are drawn at their printed size (subfigure widths 0.31 and 0.35 of the
# 455 pt text width), so these sizes are the point sizes on the page.
F2_LABEL, F2_AXIS, F2_TICK, F2_LEGEND = 4.8, 7.0, 5.5, 6.5
# Appendix figures: legends match the 10 pt Times caption in x-height (DejaVu Sans 8.5 pt).
APP_TITLE, APP_AXIS, APP_TICK, APP_LEGEND = 9.0, 8.5, 7.0, 8.5


def fig_within_en():
    pk = payload(PRIMARY, "en")
    emos = sorted(pk["vectors"])
    coords, var, _ = pca(unit_at(pk, emos))
    val = valence(emos)
    aro = np.array([EMOTION_METADATA[e]["arousal"] for e in emos])
    if pearsonr(coords[:, 0], val)[0] < 0:
        coords[:, 0] *= -1
    if pearsonr(coords[:, 1], aro)[0] < 0:
        coords[:, 1] *= -1
    xy = (coords[:, :2] - coords[:, :2].mean(0)) / coords[:, :2].std(0)
    r1, r2 = abs(pearsonr(coords[:, 0], val)[0]), abs(pearsonr(coords[:, 1], aro)[0])
    fig, ax = plt.subplots(figsize=(2.05, 1.95))
    fig.subplots_adjust(left=0.19, right=0.99, top=0.99, bottom=0.33)
    size = lambda a: 6 + 48 * a
    for i, e in enumerate(emos):
        ax.scatter(*xy[i], s=size(aro[i]), color=POS if val[i] > 0 else NEG, edgecolor="white", lw=0.4, zorder=3)
    # labels in a column beside each valence group, spaced apart and joined by thin leader lines
    for sign, side in ((-1, -1), (1, 1)):
        idx = [i for i in range(len(emos)) if val[i] == sign]
        idx.sort(key=lambda i: -xy[i, 1])
        x_lab = (xy[idx, 0].min() - 0.55) if side < 0 else (xy[idx, 0].max() + 0.55)
        ys, gap = [], 0.37
        for i in idx:
            y = xy[i, 1] if not ys else min(xy[i, 1], ys[-1] - gap)
            ys.append(y)
        shift = max(0.0, (min(ys) < -2.6) * (-2.6 - min(ys)))
        for i, y in zip(idx, ys):
            y += shift
            c = POS if sign > 0 else NEG
            ax.plot([xy[i, 0], x_lab - 0.08 * side], [xy[i, 1], y], color=c, lw=0.35, alpha=0.6, zorder=2)
            ax.text(x_lab, y, emos[i], ha="right" if side < 0 else "left", va="center", fontsize=F2_LABEL, color=c)
    ax.axhline(0, color="#d0d2d5", lw=0.6, zorder=1)
    ax.axvline(0, color="#d0d2d5", lw=0.6, zorder=1)
    ax.set_xlim(-4.9, 4.9); ax.set_ylim(-2.8, 2.6)
    ax.set_xticks([-4, -2, 0, 2, 4]); ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_xlabel(f"PC1 ({var[0]*100:.0f}% var, $|r|$ = {r1:.2f})", fontsize=F2_AXIS, color=INK, labelpad=1.5)
    ax.set_ylabel(f"PC2 ({var[1]*100:.0f}% var, $|r|$ = {r2:.2f})", fontsize=F2_AXIS, color=INK, labelpad=1.5)
    style(ax)
    ax.tick_params(labelsize=F2_TICK, pad=1.5)
    h1 = [Line2D([], [], ls="", marker="o", color=POS, ms=4.5), Line2D([], [], ls="", marker="o", color=NEG, ms=4.5)]
    h2 = [Line2D([], [], ls="", marker="o", color="#8a8d91", ms=np.sqrt(size(a))) for a in (0.1, 0.5, 0.9)]
    kw = dict(fontsize=F2_LEGEND, frameon=False, handletextpad=0.15, columnspacing=0.9, borderaxespad=0)
    fig.legend(h1, ["positive", "negative"], loc="lower center", ncol=2, bbox_to_anchor=(0.55, 0.085), **kw)
    fig.legend(h2, ["low arousal", "medium", "high"], loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.0), **kw)
    print(f"within-pca-en: PC1 {var[0]*100:.1f}% |r| {r1:.3f}, PC2 {var[1]*100:.1f}% arousal |r| {r2:.3f}")
    save(fig, "within-pca-en")


def null_95(vs, keep, rng):
    """95th percentile of RSA under permuted emotion labels, pooled over random language pairs."""
    pairs = list(combinations(LANGS, 2))
    n = len(next(iter(vs.values())))
    iu = np.triu_indices(n, 1)
    vals = []
    for k in range(N_PERM):
        a, b = pairs[rng.integers(len(pairs))]
        p = rng.permutation(n)
        D = (1 - vs[b] @ vs[b].T)[np.ix_(p, p)][iu]
        vals.append(np.corrcoef(rankdata(rdm(vs[a], keep)), rankdata(D if keep is None else D[keep]))[0, 1])
    return float(np.percentile(vals, 95))


def fig_raincloud():
    pk0 = payload(PRIMARY, "en"); emos = sorted(pk0["vectors"])
    vs = {l: unit_at(payload(PRIMARY, l), emos) for l in LANGS}
    val = valence(emos); iu = np.triu_indices(len(emos), 1); same = val[iu[0]] == val[iu[1]]
    rng = np.random.default_rng(0)
    pairs = list(combinations(range(len(LANGS)), 2))
    fig, ax = plt.subplots(figsize=(2.3, 1.95))
    fig.subplots_adjust(left=0.02, right=0.97, top=0.99, bottom=0.34)
    rows = [("full RSA", None, 1.0), ("same-valence pairs", same, 0.0)]
    for label, keep, y0 in rows:
        M = rsa_matrix(vs, keep)
        x = np.array([M[i, j] for i, j in pairs])
        kind = ["yo" if "yo" in (LANGS[i], LANGS[j]) else "ps" if "ps" in (LANGS[i], LANGS[j]) else "o" for i, j in pairs]
        grid = np.linspace(-0.35, 1.0, 400)
        dens = gaussian_kde(x, bw_method=0.3)(grid)
        ax.fill_between(grid, y0 + 0.02, y0 + 0.02 + 0.45 * dens / dens.max(), color="#c9d6e8", alpha=0.85, zorder=1)
        ax.plot(grid, y0 + 0.02 + 0.45 * dens / dens.max(), color="#2b5797", lw=0.7, zorder=2)
        jit = rng.uniform(-0.3, -0.06, len(x))
        for k, mk in (("o", dict(facecolor="none", edgecolor="#2b5797", lw=0.5)),
                      ("ps", dict(color="#6a3d9a", edgecolor="none")), ("yo", dict(color="#c0392b", edgecolor="none"))):
            m = np.array(kind) == k
            ax.scatter(x[m], y0 + jit[m], s=6, zorder=3, **mk)
        med = np.median(x)
        ax.plot([med, med], [y0 - 0.32, y0 + 0.02], color=INK, lw=0.9, zorder=4)
        ax.scatter([med], [y0 + 0.02], marker="D", s=10, color=INK, zorder=5)
        ax.text(med, y0 + 0.5, f"{med:.2f}", ha="center", fontsize=F2_LEGEND, color=INK)
        nl = null_95(vs, keep, rng)
        ax.plot([nl, nl], [y0 - 0.34, y0 + 0.45], color="#9a9da1", ls=":", lw=0.8, zorder=1)
        ax.text(-0.34, y0 + 0.30, label, ha="left", va="bottom", fontsize=F2_LEGEND, color=INK)
        print(f"raincloud {label!r}: median {med:.3f}, permutation null 95th pct {nl:.3f}, "
              f"pairs above null {int((x > nl).sum())}/91")
    ax.text(0.165, 1.50, "null (95th pct)", ha="left", va="center", fontsize=F2_TICK, color="#8a8d91")
    ax.set_xlim(-0.35, 1.0); ax.set_ylim(-0.4, 1.62)
    ax.set_yticks([])
    ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"cross-language RSA (Spearman $\rho$)", fontsize=F2_AXIS, color=INK, labelpad=1.5)
    style(ax); ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False)
    ax.tick_params(labelsize=F2_TICK, pad=1.5)
    h = [Line2D([], [], ls="", marker="o", mfc="none", mec="#2b5797", ms=3.5), Line2D([], [], ls="", marker="o", color="#c0392b", ms=3.5),
         Line2D([], [], ls="", marker="o", color="#6a3d9a", ms=3.5), Line2D([], [], ls="", marker="D", color=INK, ms=3)]
    fig.legend(h, ["language pair", "Yoruba pair", "Pashto pair", "median"], loc="lower center", ncol=2,
               fontsize=F2_LEGEND, frameon=False, bbox_to_anchor=(0.5, 0.0), handletextpad=0.15,
               columnspacing=1.0, borderaxespad=0, labelspacing=0.3)
    save(fig, "rq1-valence-control-raincloud")


def fig_layerwise():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 3.4))
    for tag, name, col, lw in MODELS:
        pks = {l: payload(tag, l) for l in LANGS}
        emos = sorted(pks["en"]["vectors"]); val = valence(emos)
        iu = np.triu_indices(len(emos), 1); same = val[iu[0]] == val[iu[1]]
        nl = len(pks["en"]["vectors_by_layer"][emos[0]])
        depth = np.arange(nl) / (nl - 1)
        T = int(pks["en"]["metadata"]["target_layer"])
        noyo = [k for k, (i, j) in enumerate(combinations(range(len(LANGS)), 2)) if "yo" not in (LANGS[i], LANGS[j])]
        yo = [k for k, (i, j) in enumerate(combinations(range(len(LANGS)), 2)) if "yo" in (LANGS[i], LANGS[j])]
        med, q1, q3, med_yo, med_sv, vr = [], [], [], [], [], []
        tri = np.triu_indices(len(LANGS), 1)
        for L in range(nl):
            vs = {l: unit_at(pks[l], emos, L) for l in LANGS}
            x = rsa_matrix(vs)[tri]
            med.append(np.median(x[noyo])); q1.append(np.percentile(x, 25)); q3.append(np.percentile(x, 75))
            vr.append(np.median([abs(pearsonr(pca(vs[l])[0][:, 0], val)[0]) for l in LANGS]))
            if tag == PRIMARY:
                med_yo.append(np.median(x[yo])); med_sv.append(np.median(rsa_matrix(vs, same)[tri][noyo]))
        z = 3 if tag == PRIMARY else 2
        a1.plot(depth, med, color=col, lw=lw, zorder=z, label=name)
        a1.scatter([depth[T]], [med[T]], s=16, facecolor="white", edgecolor=col, lw=1.0, zorder=5)
        a2.plot(depth, vr, color=col, lw=lw, zorder=z)
        if tag == PRIMARY:
            a1.fill_between(depth, q1, q3, color=col, alpha=0.12, lw=0, zorder=1)
            a1.plot(depth, med_yo, color=col, ls="--", lw=1.0, zorder=3)
            a1.plot(depth, med_sv, color=col, ls=":", lw=1.2, zorder=3)
            post = depth >= 0.3
            print(f"layerwise {name}: median RSA (78 pairs, depth >= 0.3) {min(np.array(med)[post]):.3f} to "
                  f"{max(np.array(med)[post]):.3f}; at target layer {med[T]:.3f}")
        else:
            print(f"layerwise {name}: plateau median (depth 0.3-1.0) {np.median(np.array(med)[depth >= 0.3]):.3f}")
    for ax, t, yl in ((a1, "(a) shared relational geometry", "median cross-language RSA"),
                      (a2, "(b) within-language valence axis", "median $|r|$(PC1, valence)")):
        ax.set_title(t, fontsize=APP_TITLE, color=INK, pad=3); ax.set_ylabel(yl, fontsize=APP_AXIS, color=INK)
        ax.set_xlabel(r"relative depth  $l/(L-1)$", fontsize=APP_AXIS, color=INK)
        ax.set_ylim(0, 1); ax.set_xlim(-0.03, 1.03); style(ax); ax.tick_params(labelsize=APP_TICK)
    h, lab = a1.get_legend_handles_labels()
    h += [Line2D([], [], color="#c0392b", ls="--", lw=1.0), Line2D([], [], color="#c0392b", ls=":", lw=1.2),
          Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=4)]
    lab += ["Ministral 3 14B, Yoruba pairs", "Ministral 3 14B, same-valence", "target layer"]
    fig.tight_layout(w_pad=1.5, rect=(0, 0.262, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=APP_LEGEND, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.8, columnspacing=1.2, labelspacing=0.3)
    save(fig, "rq1-layerwise-rsa")


def fig_grid():
    mats = {}
    for tag, name, *_ in MODELS:
        emos = sorted(payload(tag, "en")["vectors"])
        mats[tag] = rsa_matrix({l: unit_at(payload(tag, l), emos) for l in LANGS})
    M0 = mats[PRIMARY]
    order = sorted(range(len(LANGS)), key=lambda i: -np.mean([M0[i, j] for j in range(len(LANGS)) if j != i]))
    langs = [LANGS[i] for i in order]
    print("grid order:", " ".join(langs))
    # 2 x 5 at the printed text width; every panel shares the language order, so only the
    # left column and the bottom row carry language labels
    fig, axes = plt.subplots(2, 5, figsize=(6.3, 3.05))
    fig.subplots_adjust(left=0.035, right=0.88, top=0.935, bottom=0.075, wspace=0.06, hspace=0.18)
    for k, (ax, (tag, name, *_)) in enumerate(zip(axes.ravel(), MODELS)):
        r, c = divmod(k, 5)
        M = mats[tag][np.ix_(order, order)].copy()
        M[np.triu_indices(len(langs), 1)] = np.nan
        im = ax.imshow(M, cmap="YlGnBu", vmin=-0.2, vmax=1.0)
        ax.set_title(name, fontsize=APP_AXIS, pad=2)
        ax.set_xticks(range(len(langs))); ax.set_yticks(range(len(langs)))
        ax.set_xticklabels(langs if r == 1 else [], fontsize=5.5, rotation=90)
        ax.set_yticklabels(langs if c == 0 else [], fontsize=5.5)
        ax.tick_params(length=0, pad=1, colors=INK)
        for sp in ax.spines.values():
            sp.set_visible(False)
    top, bot = axes[0, -1].get_position(), axes[1, -1].get_position()
    cax = fig.add_axes([0.895, bot.y0 + 0.04, 0.013, top.y1 - bot.y0 - 0.08])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Spearman RSA (raw, uncentered)", fontsize=APP_LEGEND); cb.ax.tick_params(labelsize=APP_TICK)
    save(fig, "rq1-rsa-matrix-grid")


def fig_three():
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    for lang, name in (("en", "English (en)"), ("ar", "Arabic (ar)"), ("zh", "Chinese (zh)")):
        pk = payload(PRIMARY, lang); emos = sorted(pk["vectors"]); val = valence(emos)
        c, _, _ = pca(unit_at(pk, emos))
        if pearsonr(c[:, 0], val)[0] < 0:
            c[:, 0] *= -1
        for s, mk in ((1, "o"), (-1, "^")):
            m = val == s
            ax.scatter(c[m, 0], c[m, 1], marker=mk, s=18, color=LANG_COLORS[lang], alpha=0.85, edgecolor="white", lw=0.4,
                       label=name if s == 1 else None)
    L = int(payload(PRIMARY, "en")["metadata"]["target_layer"])
    ax.axhline(0, color="#d0d2d5", lw=0.8); ax.axvline(0, color="#d0d2d5", lw=0.8)
    ax.set_xlabel("PC1", fontsize=APP_AXIS, labelpad=1); ax.set_ylabel("PC2", fontsize=APP_AXIS, labelpad=1); style(ax)
    ax.tick_params(labelsize=APP_TICK)
    ax.set_title(f"Ministral 3 14B, layer {L}: within-language PCA of English, Arabic, Chinese", fontsize=APP_TITLE, pad=3)
    h1, l1 = ax.get_legend_handles_labels()
    h1 += [Line2D([], [], ls="", marker="o", color="#8a8d91", ms=5), Line2D([], [], ls="", marker="^", color="#8a8d91", ms=5)]
    l1 += ["positive", "negative"]
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.legend(h1, l1, loc="lower center", ncol=5, fontsize=APP_LEGEND, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.2, columnspacing=1.2)
    save(fig, "pca-3-ling")


def repel(ax, texts, pad=0.6, steps=400):
    """Nudge annotation labels apart vertically (display space) so none overlap, and join
    a label to its point with a thin line once it has moved away from it."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    k = fig.dpi / 72.0
    for _ in range(steps):
        moved = False
        boxes = [t.get_window_extent(r).expanded(1.0, 1.0) for t in texts]
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                a, b = boxes[i], boxes[j]
                if a.x1 > b.x0 and b.x1 > a.x0 and a.y1 + pad * k > b.y0 and b.y1 + pad * k > a.y0:
                    lo, hi = (i, j) if a.y0 + a.y1 < b.y0 + b.y1 else (j, i)
                    for idx, d in ((lo, -0.6), (hi, 0.6)):
                        x, y = texts[idx].get_position() if texts[idx].get_transform() == ax.transData else texts[idx].xyann
                        texts[idx].xyann = (texts[idx].xyann[0], texts[idx].xyann[1] + d)
                    moved = True
        # keep every label inside the axes so none runs into the panel title
        ab = ax.get_window_extent(r)
        for t, bx in zip(texts, boxes):
            if bx.y1 > ab.y1 - 1:
                t.xyann = (t.xyann[0], t.xyann[1] - 0.6); moved = True
            elif bx.y0 < ab.y0 + 1:
                t.xyann = (t.xyann[0], t.xyann[1] + 0.6); moved = True
        if not moved:
            break
        fig.canvas.draw()
    for t in texts:
        dx, dy = t.xyann
        if abs(dy) > 4:
            t.arrow_patch = None
            ax.annotate("", t.xy, xytext=(dx, dy), textcoords="offset points",
                        arrowprops=dict(arrowstyle="-", lw=0.3, color="#9a9da1", shrinkA=0, shrinkB=1.5))


def fig_family():
    pairs = [("Ministral", "Ministral-3-8B-Instruct-2512-BF16", "Ministral-3-14B-Instruct-2512-BF16", "8B", "14B", ("#9ecae1", "#2171b5")),
             ("Gemma", "gemma-4-E2B-it", "gemma-4-E4B-it", "E2B", "E4B", ("#a1d99b", "#238b45")),
             ("Qwen", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "3B", "7B", ("#fdd0a2", "#e6550d"))]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 3.15))
    for ax, (fam, small, big, ns, nb, cols) in zip(axes, pairs):
        ref = None
        for tag, nm, col, lab in ((small, ns, cols[0], False), (big, nb, cols[1], True)):
            pk = payload(tag, "en"); emos = sorted(pk["vectors"]); val = valence(emos)
            c, var, _ = pca(unit_at(pk, emos))
            c = c[:, :2].copy()
            if ref is None:
                for k in range(2):
                    if pearsonr(c[:, k], val)[0] < 0 and k == 0:
                        c[:, k] *= -1
                ref = c
            else:
                for k in range(2):       # align each axis direction with the smaller model
                    if np.dot(c[:, k], ref[:, k]) < 0:
                        c[:, k] *= -1
            ax.scatter(c[:, 0], c[:, 1], s=10, color=col, edgecolor="white", lw=0.4, zorder=3 if lab else 2,
                       label=f"{fam} {nm} ({var[0]*100:.1f}%/{var[1]*100:.1f}%)")
            if lab:
                texts = [ax.annotate(e, c[i], xytext=(2.5, 0), textcoords="offset points", fontsize=6.5,
                                     color="#333", va="center") for i, e in enumerate(emos)]
        ax.axhline(0, color="#d0d2d5", lw=0.8); ax.axvline(0, color="#d0d2d5", lw=0.8)
        y0, y1 = ax.get_ylim(); ax.set_ylim(y0 - 0.06 * (y1 - y0), y1 + 0.14 * (y1 - y0))   # room for labels
        ax.set_title(f"{fam} PCA overlay", fontsize=APP_TITLE, pad=2); ax.set_xlabel("PC1", fontsize=APP_AXIS, labelpad=1)
        ax.set_ylabel("PC2", fontsize=APP_AXIS, labelpad=1)
        style(ax); ax.tick_params(labelsize=APP_TICK)
        ax.legend(fontsize=APP_LEGEND, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1,
                  handletextpad=0.1, borderaxespad=0, labelspacing=0.25)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.17, 1, 1))
    for ax in axes:
        repel(ax, [t for t in ax.texts if hasattr(t, "xyann") and t.get_text()])
    save(fig, "pca-family-overlay-en")


def fig_family_v2(labels=True, name="pca-family-overlay-en-v2", height=2.55):
    """Small checkpoint Procrustes-aligned onto the large one, each emotion joined small -> large,
    three-letter codes on the large checkpoint only, panel title giving the two checkpoints' RSA."""
    from scipy.spatial import procrustes
    pairs = [("Ministral", "Ministral-3-8B-Instruct-2512-BF16", "Ministral-3-14B-Instruct-2512-BF16", "8B", "14B"),
             ("Gemma", "gemma-4-E2B-it", "gemma-4-E4B-it", "E2B", "E4B"),
             ("Qwen 2.5", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "3B", "7B")]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, height))
    for ax, (fam, small, big, ns, nb) in zip(axes, pairs):
        emos = sorted(payload(big, "en")["vectors"]); val = valence(emos)
        vs, vb = unit_at(payload(small, "en"), emos), unit_at(payload(big, "en"), emos)
        cb = pca(vb)[0][:, :2]
        if pearsonr(cb[:, 0], val)[0] < 0:
            cb[:, 0] *= -1
        mb, ms, _ = procrustes(cb, pca(vs)[0][:, :2])     # both standardized, small rotated onto large
        iu = np.triu_indices(len(emos), 1)
        rsa = np.corrcoef(rankdata((1 - vs @ vs.T)[iu]), rankdata((1 - vb @ vb.T)[iu]))[0, 1]
        for i in range(len(emos)):
            c = POS if val[i] > 0 else NEG
            ax.plot([ms[i, 0], mb[i, 0]], [ms[i, 1], mb[i, 1]], color=c, lw=0.6, alpha=0.45, zorder=1)
            ax.scatter(*ms[i], s=9, facecolor="white", edgecolor=c, lw=0.6, zorder=2)
            ax.scatter(*mb[i], s=11, color=c, edgecolor="white", lw=0.3, zorder=3)
        # codes face away from the centre: negative emotions (left) to the left, positive to the right
        texts = [] if not labels else [ax.annotate(e[:3], mb[i], xytext=(3.5 if val[i] > 0 else -3.5, 0), textcoords="offset points",
                             fontsize=6.5, color=POS if val[i] > 0 else NEG, va="center",
                             ha="left" if val[i] > 0 else "right") for i, e in enumerate(emos)]
        ax.axhline(0, color="#e0e2e5", lw=0.6, zorder=0); ax.axvline(0, color="#e0e2e5", lw=0.6, zorder=0)
        ax.set_xticks([]); ax.set_yticks([])
        lim = np.abs(np.vstack([mb, ms])).max() * 1.12
        ax.set_xlim(-lim * (1.35 if labels else 1.1), lim * (1.35 if labels else 1.1)); ax.set_ylim(-lim, lim * 1.08)
        ax.set_title(f"{fam} {ns} \u2192 {nb}", fontsize=APP_TITLE, pad=3)
        ax.text(0.03, 0.97, f"RSA = {rsa:.2f}", transform=ax.transAxes, ha="left", va="top",
                fontsize=APP_LEGEND, color=INK)
        ax.set_xlabel("PC1", fontsize=APP_AXIS, labelpad=2)
        if ax is axes[0]:
            ax.set_ylabel("PC2", fontsize=APP_AXIS, labelpad=2)
        for sp in ax.spines.values():
            sp.set_color("#c9cbce")
        print(f"family-v2 {fam}: RSA({ns},{nb}) = {rsa:.3f}")
    h = [Line2D([], [], ls="", marker="o", mfc="white", mec="#6b7076", ms=4.5),
         Line2D([], [], ls="", marker="o", color="#6b7076", ms=4.5),
         Line2D([], [], ls="", marker="o", color=POS, ms=4.5), Line2D([], [], ls="", marker="o", color=NEG, ms=4.5)]
    fig.tight_layout(w_pad=0.5, rect=(0, 0.1, 1, 1))
    fig.legend(h, ["smaller checkpoint", "larger checkpoint", "positive", "negative"], loc="lower center", ncol=4,
               fontsize=APP_LEGEND, frameon=False, bbox_to_anchor=(0.5, 0.0), handletextpad=0.2, columnspacing=1.4)
    for ax in axes:
        repel(ax, [t for t in ax.texts if hasattr(t, "xyann") and t.get_text()])
    save(fig, name)


FIGS = {"within_en": fig_within_en, "raincloud": fig_raincloud, "layerwise": fig_layerwise, "grid": fig_grid,
        "three": fig_three, "family": fig_family, "family2": fig_family_v2,
        "family3": lambda: fig_family_v2(labels=False, name="pca-family-overlay-en-v3", height=2.3)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", default=list(FIGS), choices=list(FIGS))
    a = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    for k in a.only:
        FIGS[k]()
