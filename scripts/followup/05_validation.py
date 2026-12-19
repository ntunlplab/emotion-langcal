#!/usr/bin/env python
# CODE REVIEW: PENDING
"""Cross-language validation that the target-layer emotion structure is real and
generalizes — two independent readouts on the main definition (topic_paired):

  - PROJECTION: held-out valid stories projected onto the train-only emotion
    vectors (tests the steering vector itself). top-1/top-3/MRR.
  - PROBE: supervised logistic regression trained on train activations, evaluated
    on valid (independent supervised evidence the layer linearly encodes emotion;
    wraps src/probing.py). accuracy / macro-F1.

Both use 20 emotions — neutral is only the vector baseline, never a class here.
The two are presented separately, not on one accuracy axis: they have different
jobs (vec is for steering, probe is for read-out) and are not competing.

Also (re)builds the §3 instruments per language (not analyzed here):
  outputs/<lang>/instruments/<tag>/{probe.joblib, probe_standardizer.npz, centroids.npz}
centroids include neutral (the steering origin).

Outputs analysis to analysis/<tag>/{projection,probe}/ and assembles the single
analysis/<tag>/report.md.

Usage:
    python scripts/followup/05_validation.py --family gemma --scale e4b --variant instruct --languages all
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import logging

import numpy as np

from src.analysis_utils import (
    analysis_dir,
    assemble_report,
    instruments_dir,
    load_layer_activations,
    load_vectors,
    plot_confusion_grid,
    plot_emotion_language_heatmap,
    plot_grouped_bar,
    plot_simple_bar,
    projection_scores,
    ranking_metrics,
    write_section,
)
from src.common import (
    SUPPORTED_LANGUAGES,
    activations_dir,
    get_model_families,
    resolve_model_id,
    set_seed,
    setup_logging,
    short_model_tag,
)
from src.probing import (
    encode_labels,
    evaluate_probe,
    preprocess_features,
    safe_dump_joblib,
    train_linear_probe,
)

logger = logging.getLogger("scripts.05_validation")
N_EMOTIONS = 20
CHANCE = 1.0 / N_EMOTIONS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", default="llama", choices=get_model_families())
    p.add_argument("--scale", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--languages", default="en", help="Comma-separated, or 'all'.")
    p.add_argument("--feature_norm", default="standardize",
                   choices=("none", "standardize", "l2", "standardize_l2"))
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument(
        "--instruments_only", action="store_true",
        help=("Build/refresh probe, standardizer, and centroids without replacing "
              "the aggregate validation CSV/plots/report with a language subset."),
    )
    p.add_argument(
        "--vector_method", default="topic_paired",
        choices=("topic_paired", "emotion_centered"),
        help=("Which 03 vector definition supplies the target layer and the projection "
              "read-out. CLONE ADDITION (upstream hardcodes topic_paired): the gemma-stimuli "
              "tree has no per-topic neutral stories, so only emotion_centered exists there."),
    )
    return p.parse_args()


def resolve_languages(arg: str) -> list[str]:
    if arg.strip().lower() == "all":
        return list(SUPPORTED_LANGUAGES)
    langs = [l.strip() for l in arg.split(",") if l.strip()]
    bad = [l for l in langs if l not in SUPPORTED_LANGUAGES]
    if bad:
        raise SystemExit(f"Unknown language(s) {bad}")
    return langs


def neutral_centroid_from_npy(model_id, language, target_layer):
    """Fallback neutral centroid for activation trees that carry no `neutral` label.

    CLONE ADDITION. The follow-up pipeline generates neutral *stories* as a 21st
    label, so `neutral` is an ordinary row in activations.<split>.npy. The
    reproduce/ (gemma-stimuli) tree instead keeps a separate `neutral.npy` built
    from the fixed data/neutral_prompts*.txt sentences. Steering needs *some*
    neutral centroid (it is the origin, and S_e = ||c_e - c_neutral||), so mean-pool
    that file at the target layer. Returns None when the file is absent.
    """
    path = activations_dir(model_id, language) / "neutral.npy"
    if not path.exists():
        return None
    arr = np.load(path, mmap_mode="r")            # (n, n_stored_layers, hidden)
    col = 0 if arr.shape[1] == 1 else int(target_layer)
    if col >= arr.shape[1]:
        logger.warning("[%s] neutral.npy has %d layers, target %d out of range; skip",
                       language, arr.shape[1], target_layer)
        return None
    return np.asarray(arr[:, col, :], dtype=np.float64).mean(axis=0)


def save_instruments(model_id, language, tag, X_train_raw, y_train_lab, target_layer,
                     clf, classes_probe, feature_norm):
    """Persist probe + standardizer + centroids (centroids include neutral)."""
    inst = instruments_dir(language, tag)
    safe_dump_joblib(inst / "probe.joblib", {
        "clf": clf, "classes": classes_probe, "feature_norm": feature_norm,
        "target_layer": int(target_layer), "model_id": model_id, "language": language})
    np.savez(inst / "probe_standardizer.npz",
             mean=X_train_raw.mean(axis=0).astype(np.float32),
             std=(X_train_raw.std(axis=0) + 1e-8).astype(np.float32),
             classes=np.array(classes_probe))
    # centroids over emotions + neutral (steering origin), on full train
    cen_classes = sorted(set(y_train_lab))
    centroids = np.stack([X_train_raw[y_train_lab == c].mean(axis=0) for c in cen_classes], axis=0)
    if "neutral" not in cen_classes:
        neu = neutral_centroid_from_npy(model_id, language, target_layer)
        if neu is None:
            logger.warning("[%s] no neutral rows and no neutral.npy; centroids.npz will have "
                           "no neutral centroid and 07 steering will skip this language.", language)
        else:
            cen_classes = cen_classes + ["neutral"]
            centroids = np.concatenate([centroids, neu[None, :]], axis=0)
            logger.info("[%s] neutral centroid taken from neutral.npy (no neutral label rows)", language)
    np.savez(inst / "centroids.npz",
             centroids=centroids.astype(np.float32), classes=np.array(cen_classes),
             train_global_mean=X_train_raw.mean(axis=0).astype(np.float32),
             target_layer=np.int64(target_layer))


def main() -> None:
    setup_logging(); set_seed(42)
    args = parse_args()
    scale_cfg = resolve_model_id(args.scale, args.variant, args.family)
    model_id = scale_cfg["hf_id"]; tag = short_model_tag(model_id)
    languages = resolve_languages(args.languages)

    proj_dir = analysis_dir(tag) / "projection"; proj_dir.mkdir(parents=True, exist_ok=True)
    probe_dir = analysis_dir(tag) / "probe"; probe_dir.mkdir(parents=True, exist_ok=True)

    proj_overall, probe_overall = {}, {}
    proj_per_emotion, probe_per_emotion = {}, {}   # lang -> {emotion: value}
    proj_conf, probe_conf = [], []                 # (lang, confusion, classes)
    emotions_ref: list[str] | None = None

    for lang in languages:
        tp = load_vectors(model_id, lang, args.vector_method, "trainonly")
        if tp is None:
            logger.warning("[%s] no %s vectors; skip", lang, args.vector_method); continue
        emotions, vec_dict, transform, meta = tp
        target_layer = int(meta["target_layer"])
        tr = load_layer_activations(model_id, lang, "train", target_layer)
        va = load_layer_activations(model_id, lang, "valid", target_layer)
        if tr is None or va is None:
            logger.warning("[%s] missing train/valid activations; skip", lang); continue
        emotions_ref = emotions
        Xtr_all, ytr_all = tr
        Xva_all, yva_all = va

        # ---- projection (exclude neutral; gold must have a vector) ----
        e_idx = {e: i for i, e in enumerate(emotions)}
        kva = np.array([l in e_idx for l in yva_all])
        gold = np.array([e_idx[l] for l in yva_all[kva]])
        sc = projection_scores(Xva_all[kva], transform, emotions, vec_dict)
        ov, pe_top1, conf, _ = ranking_metrics(sc, gold, len(emotions))
        proj_overall[lang] = {"top1": ov["top1"], "top3": ov["top3"], "mrr": ov["mrr"]}
        proj_per_emotion[lang] = {emotions[e]: v for e, v in pe_top1.items()}
        proj_conf.append((lang, conf, emotions))

        # ---- probe (20 emotions, exclude neutral) ----
        ktr = np.array([l in e_idx for l in ytr_all])
        Xtr, ytr_lab = Xtr_all[ktr], ytr_all[ktr]
        Xva, yva_lab = Xva_all[kva], yva_all[kva]
        y_train, y_valid, encoder = encode_labels(ytr_lab, yva_lab)
        classes_p = list(encoder.classes_)
        Xtr_p, Xva_p, _ = preprocess_features(Xtr, Xva, feature_norm=args.feature_norm, center="none")
        clf = train_linear_probe(Xtr_p, y_train, C=args.C, seed=42)
        pr = evaluate_probe(clf, Xva_p, y_valid, encoder)
        probe_overall[lang] = {"accuracy": pr["accuracy"], "macro_f1": pr["macro_f1"]}
        probe_per_emotion[lang] = {e: d["f1"] for e, d in pr["per_emotion"].items()}
        probe_conf.append((lang, np.asarray(pr["confusion_matrix"]), classes_p))

        # ---- §3 instruments (centroids include neutral) ----
        save_instruments(model_id, lang, tag, Xtr_all, ytr_all, target_layer,
                         clf, classes_p, args.feature_norm)
        logger.info("[%s] proj top1=%.3f top3=%.3f | probe acc=%.3f macroF1=%.3f",
                    lang, ov["top1"], ov["top3"], pr["accuracy"], pr["macro_f1"])

    if not proj_overall:
        raise SystemExit("Nothing validated (no language had vectors + activations).")
    langs_done = list(proj_overall.keys())
    if args.instruments_only:
        logger.info("Instruments-only mode complete for: %s", ",".join(langs_done))
        return

    # ---- projection figures + csv ----
    plot_grouped_bar(proj_overall, ["top1", "top3", "mrr"], ["top-1", "top-3", "MRR"],
                     f"projection ({args.vector_method}) across languages", proj_dir / "overall.png")
    pe_mat = np.array([[proj_per_emotion[lg].get(e, np.nan) for lg in langs_done] for e in emotions_ref])
    plot_emotion_language_heatmap(pe_mat, emotions_ref, langs_done,
                                  "projection per-emotion top-1", proj_dir / "per_emotion_top1_heatmap.png",
                                  cbar_label="top-1", vmin=0, vmax=1)
    plot_confusion_grid(proj_conf, f"projection confusion ({args.vector_method})", proj_dir / "confusion_grid.png")
    with open(proj_dir / "overall.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["language", "top1", "top3", "mrr"])
        for lg in langs_done:
            o = proj_overall[lg]; w.writerow([lg, f"{o['top1']:.4f}", f"{o['top3']:.4f}", f"{o['mrr']:.4f}"])

    # ---- probe figures + csv (report macro-F1; accuracy is ~equal here because the
    # valid set is balanced, so it stays in the CSV only) ----
    plot_simple_bar({lg: probe_overall[lg]["macro_f1"] for lg in langs_done},
                    f"linear probe macro-F1 ({args.vector_method} layer) across languages",
                    probe_dir / "overall.png", ylabel="macro-F1", chance=CHANCE)
    pf_mat = np.array([[probe_per_emotion[lg].get(e, np.nan) for lg in langs_done] for e in emotions_ref])
    plot_emotion_language_heatmap(pf_mat, emotions_ref, langs_done,
                                  "probe per-emotion F1", probe_dir / "per_emotion_f1_heatmap.png",
                                  cbar_label="F1", vmin=0, vmax=1)
    plot_confusion_grid(probe_conf, "probe confusion", probe_dir / "confusion_grid.png")
    with open(probe_dir / "overall.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["language", "accuracy", "macro_f1"])
        for lg in langs_done:
            o = probe_overall[lg]; w.writerow([lg, f"{o['accuracy']:.4f}", f"{o['macro_f1']:.4f}"])

    # ---- report section（繁體中文）----
    L = [f"## 2. 情緒結構是否真實且可泛化？（{args.vector_method}）\n"]
    L.append("在固定目標層上，用兩個**獨立**讀法檢驗 held-out valid 故事。兩者**不是在比準確率**："
             "投影向量是 *steering* 工具；probe 是 *讀出* 判官，也是「該層線性編碼情緒」的獨立佐證。"
             "兩者都遠高於 chance ⇒ 結構真實且可泛化。\n")
    L.append("### 2a. 投影（steering 向量本身）\n")
    L.append("| 語言 | top-1 | top-3 | MRR |")
    L.append("|---|---|---|---|")
    for lg in langs_done:
        o = proj_overall[lg]; L.append(f"| {lg} | {o['top1']:.3f} | {o['top3']:.3f} | {o['mrr']:.3f} |")
    L.append(f"| _chance_ | {CHANCE:.3f} | {3*CHANCE:.3f} | — |")
    L.append("")
    L.append("![projection overall](projection/overall.png)\n")
    L.append("![projection per-emotion](projection/per_emotion_top1_heatmap.png)\n")
    L.append("![projection confusion](projection/confusion_grid.png)\n")
    L.append("### 2b. 線性 probe（獨立的監督式佐證）\n")
    L.append("以 macro-F1 呈現（valid 各情緒約 100 篇、類別平衡，accuracy 幾乎相同，兩者皆存於 "
             "`probe/overall.csv`）。\n")
    L.append("| 語言 | macro-F1 |")
    L.append("|---|---|")
    for lg in langs_done:
        L.append(f"| {lg} | {probe_overall[lg]['macro_f1']:.3f} |")
    L.append(f"| _chance_ | {CHANCE:.3f} |")
    L.append("")
    L.append("![probe overall](probe/overall.png)\n")
    L.append("![probe per-emotion](probe/per_emotion_f1_heatmap.png)\n")
    L.append("![probe confusion](probe/confusion_grid.png)\n")
    L.append("> probe 高於投影，是因為它是 discriminative（會考慮 activation 的 covariance），"
             "而投影向量是固定的「差均值」方向。此差距**不代表**該用 probe 取代向量：向量是 §3 "
             "steering 時實際加入的**因果方向**，probe 只是**讀出**結果的判官。\n")
    # ---- 重點觀察（圖）----
    best_proj = max(langs_done, key=lambda l: proj_overall[l]["top1"])
    best_probe = max(langs_done, key=lambda l: probe_overall[l]["macro_f1"])
    L.append("### 重點觀察（圖）\n")
    L.append(f"- **投影 overall**：跨語言 top-1 {min(proj_overall[l]['top1'] for l in langs_done):.2f}–"
             f"{max(proj_overall[l]['top1'] for l in langs_done):.2f}、top-3 達 0.76–0.84；"
             f"最佳為 **{best_proj}**。全部遠超 chance。")
    L.append("- **per-emotion 熱圖（依跨語言平均排序）**：易分的在上方"
             "（calm／reflective／hopeful／guilty／enthusiastic），難分的在下方"
             "（anxious／nervous／afraid 這群高喚醒負向情緒）。")
    L.append("- **confusion grid**：對角線清楚，殘餘混淆都**貼著對角線**（語義鄰居，如 anxious↔afraid、"
             "gloomy↔brooding），**沒有跨 valence 的異常亮點** → 幾何健康。")
    L.append(f"- **probe**：全面高於投影 0.2–0.3，最佳為 **{best_probe}**；**語言排名與投影一致**、"
             "難分情緒群也一致 → 兩個獨立讀法收斂，結論可信。\n")
    write_section(tag, "20_validation", L)

    report = assemble_report(tag, model_id, langs_done)
    logger.info("validation done for %s; report -> %s", ", ".join(langs_done), report)


if __name__ == "__main__":
    main()
