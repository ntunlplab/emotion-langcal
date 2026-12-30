#!/usr/bin/env python
# CODE REVIEW: PENDING
"""Unified CAUSAL cross-lingual steering — ONE intervention, TWO read-outs.

Injects `α·Sₑ·unit` (5 same-norm controls; mismatched/random average N dirs) at
the layers just BELOW the target layer, then reads it back either at the
representation level (§3b, forward over a neutral story) or the generation level
(§4, real `model.generate` continuation), or both off one model load. The
intervention is identical, so the two read-outs are directly comparable: §3b says
the representation moved (necessary), §4 says the behaviour changed (sufficient).

  --readout representation : §3b only (probe ΔP(e) + centroid movement)
  --readout generation     : §4 only (probe ΔP(e) + language retention + fluency,
                             optional NIM judge)
  --readout both (default) : both, off one model load, + a cross-read-out figure

Generation is also a two-phase, resumable job: default (GPU, no NVAPI_KEY) and
`--judge`/`--judge_only` (NIM judge over the α-max subset; runs on a network box
off the saved generations.scored.jsonl).

Outputs: analysis/<tag>/{steering_hook,steering_generation}/ + sections 31/40 -> report.md

Usage:
    python scripts/followup/07_steering_causal.py --family gemma --scale e4b --variant instruct \
        --source en --targets zh,es,ar                       # both read-outs
    python scripts/followup/07_steering_causal.py --family gemma --scale e4b --variant instruct \
        --targets zh,es,ar --readout generation --judge_only
"""
from __future__ import annotations

import _bootstrap  # noqa: F401
from src import ANALYSIS_DIR, OUTPUTS_DIR  # noqa: E402

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np

from src.analysis_utils import (
    analysis_dir,
    assemble_report,
    inject_layers_below,
    instruments_dir,
    load_vectors,
    load_vectors_by_layer,
    plot_emotion_language_heatmap,
    write_section,
)
from src.common import (
    SUPPORTED_LANGUAGES,
    get_model_families,
    load_models_config,
    resolve_emotions,
    resolve_model_id,
    set_seed,
    setup_logging,
    short_model_tag,
)
from src.model_loader import ModelLoader, resolve_model_dtype
from src import steering_causal as sc

logger = logging.getLogger("scripts.07_steering_causal")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", default="gemma", choices=get_model_families())
    p.add_argument("--scale", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--model_dtype", default="bfloat16", choices=["bfloat16", "float16"],
                   help="Model execution dtype (default: bfloat16; use float16 on GPUs without BF16).")
    p.add_argument("--chat_tokenization", default="legacy", choices=["legacy", "native"],
                   help="Generation prompt encoding: legacy preserves render-then-tokenize; "
                        "native consumes token IDs from apply_chat_template directly.")
    p.add_argument("--source", default="en")
    p.add_argument("--targets", default="zh,es,ar")
    p.add_argument("--emotions", default=",".join(sc.DEFAULT_EMOTIONS),
                   help="Emotion subset, shared by both read-outs (default: 8-emotion grid).")
    p.add_argument("--readout", default="both", choices=["representation", "generation", "both"])
    p.add_argument("--n_prompts", type=int, default=20, help="Generation: neutral continuation seeds per target.")
    p.add_argument("--max_neutral", type=int, default=0, help="Representation: cap neutral stories (0=all).")
    p.add_argument("--alphas_gen", default=",".join(str(a) for a in sc.ALPHAS_GEN))
    p.add_argument("--alphas_rep", default=",".join(str(a) for a in sc.ALPHAS_REP))
    p.add_argument("--conditions", default=",".join(sc.STEERED_CONDITIONS),
                   help="Comma-separated steering conditions to run. Must include cross for reports "
                        f"(default: {','.join(sc.STEERED_CONDITIONS)}).")
    p.add_argument("--n_control_dirs", type=int, default=sc.N_CONTROL_DIRS)
    p.add_argument("--vector_method", default="topic_paired",
                   choices=["topic_paired", "emotion_centered",
                            # control directions of the specificity experiment, written by
                            # scripts/followup/_build_specificity_vectors.py
                            "common_only", "valence_pc1", "ec_valresid", "pair_contrast"],
                   help="Which 03 vector definition to inject (applies to source AND target).")
    p.add_argument("--align", default="none", choices=["none", "ridge", "procrustes", "procrustes_span"],
                   help="If set, the cross direction is an en->target alignment of the source "
                        "vector (not the raw en vector). 'procrustes_span' is the probe-parity "
                        "rotation (span-restricted SVD, identity null space) mirroring the paper "
                        "repo's 12_procrustes_transfer_eval.py.")
    p.add_argument("--align_fit", default="loo", choices=["loo", "all"],
                   help="'loo' (default): leave the injected emotion out of the alignment fit "
                        "(tests cross-emotion generalization of the map). 'all': fit on the full "
                        "pool including the injected emotion — mirrors the probe-side rigid "
                        "alignment, which fits on all training-split centroids and evaluates on "
                        "held-out instances.")
    p.add_argument("--align_lambda", type=float, default=1.0, help="Ridge alignment regularization.")
    p.add_argument("--run_tag", default="",
                   help="Suffix for output subdirs + report sections so variants don't clobber "
                        "(e.g. emotion_centered, ridge).")
    p.add_argument("--gen_inject_frac", type=float, default=None,
                   help="Generation only: inject at a band centered at round(frac*n_layers) instead of "
                        "below the target layer (e.g. 0.85 = near the output). Used for the late-layer "
                        "steering experiment; representation read-out is unaffected (still below-target).")
    p.add_argument("--gen_band", type=int, default=3, help="Generation late-layer band width (layers).")
    p.add_argument("--inject_layers", default=None,
                   help="Explicit comma-separated injection layer list (e.g. 17,18,...,39), overriding "
                        "inject_layers_below for BOTH read-outs (still one intervention). Used for the "
                        "below-median-probe-F1 band experiment; mutually exclusive with --gen_inject_frac. "
                        "Layers should stay below the target layer or the representation read-out "
                        "(which reads AT the target) will not see their effect.")
    p.add_argument("--scale_mode", default="addend", choices=["addend", "norm_relative", "setpoint"],
                   help="Injection scaling applied to BOTH read-outs (one intervention): 'addend' = "
                        "alpha*S_e*unit (S_e units, interpretable); 'norm_relative' = alpha*||h||*unit "
                        "(re-normalized per layer; alpha = fraction of residual norm, the stronger lever); "
                        "'setpoint' = closed-loop regulation h+=g*(rho*||h||-h·v)*v toward the emotion's "
                        "natural per-layer projection level rho (alpha field = gain g; needs "
                        "--per_layer_vectors + instruments/setpoints_by_layer.json). "
                        "Keeping representation and generation on the SAME scale avoids comparing two "
                        "different interventions.")
    p.add_argument("--gen_scale", default=None, choices=["addend", "norm_relative", "setpoint"],
                   help="Override the generation scale only (defaults to --scale_mode). Rarely needed.")
    p.add_argument("--target_layer", type=int, default=None,
                   help="Override the read-out layer (default: config target_layer_fraction). Use when "
                        "the single-layer vectors/instruments were built at a different depth than the "
                        "current config points to. The paper runs pass it explicitly: 27 (Ministral-3 14B), "
                        "24 (Qwen-3 8B), 18 (Qwen-2.5 7B), 28 (Gemma-4 E4B). The injected single-layer "
                        "direction and the probe instruments come from the vector files, built at "
                        "round(n_layers * 2/3) by scripts/followup/03_compute_vectors.py; for Qwen-2.5 7B "
                        "that is layer 19, one above the read-out layer 18.")
    p.add_argument("--batch_size", type=int, default=16, help="Representation forward batch size.")
    p.add_argument("--score_batch_size", type=int, default=8,
                   help="Batch size for re-extracting generated text (lower if the scoring forward OOMs).")
    p.add_argument("--max_new_tokens", type=int, default=None)
    p.add_argument("--judge", action="store_true")
    p.add_argument("--judge_only", action="store_true")
    p.add_argument("--judge_model", default=None,
                   help="Override the LLM-judge model (else uses api.model). When set, judged output goes "
                        "to judged_<model-slug>.jsonl so different judges don't clobber each other.")
    p.add_argument("--judge_emotions", default=None,
                   help="Emotion labels offered to the judge (set name or comma list; default: the "
                        "steered --emotions). Must contain every steered emotion. Use it to keep one "
                        "label set, e.g. core20, across runs that steer different subsets. Saved as "
                        "judge_emotions.json in the run directory, which the judge bundle reads.")
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--use_seed_whitelist", action="store_true",
                   help="Generation only: restrict continuation seeds to the low-valence ids in "
                        "<stories>/seed_whitelist.txt (from a seed neutrality screen not included in this release, "
                        "Strategy 1 data cleaning) so the seed's intrinsic emotional pull doesn't "
                        "swamp the injected vector.")
    p.add_argument("--clean_seed_dir", "--continuation_seed_dir", dest="clean_seed_dir", default=None,
                   help="Directory containing neutral_continuation_seeds_<lang>.jsonl. When set, "
                        "generation uses these clean neutral continuation seeds, and representation "
                        "forwards the same clean seed texts instead of legacy valid-split neutral stories.")
    p.add_argument("--per_layer_vectors", action="store_true",
                   help="Per-layer own-vector injection for the 'same' condition: at layer l inject the "
                        "TARGET emotion vector COMPUTED at layer l (from a --store_all_layers 03 pkl, "
                        "suffix --per_layer_suffix), instead of broadcasting one target-layer vector. "
                        "Requires --scale_mode norm_relative and --conditions same (baseline auto). "
                        "Tests whether poor-F1 valley layers are steerable with native per-layer geometry.")
    p.add_argument("--prefill_only", action="store_true",
                   help="Legacy alias for --hook_phase prefill.")
    p.add_argument("--hook_phase", default=None, choices=["both", "prefill", "decode"],
                   help="Generation read-out only: WHICH positions the steering hooks touch — "
                        "'prefill' = prompt tokens only (perception channel), 'decode' = generated "
                        "tokens only, 'both' = everything (default). Non-'both' requires "
                        "--per_layer_vectors --scale_mode setpoint --readout generation.")
    p.add_argument("--per_layer_suffix", default="alllayer",
                   help="Vector-file suffix holding vectors_by_layer (default 'alllayer').")
    return p.parse_args()


def parse_conditions(raw: str, allow_no_cross: bool = False) -> list[str]:
    conditions = [c.strip() for c in raw.split(",") if c.strip()]
    unknown = [c for c in conditions if c not in sc.STEERED_CONDITIONS]
    if not conditions:
        raise SystemExit("--conditions must include at least one condition.")
    if unknown:
        raise SystemExit(f"Unknown --conditions {unknown}; valid: {','.join(sc.STEERED_CONDITIONS)}")
    if "cross" not in conditions and not allow_no_cross:
        raise SystemExit("--conditions must include 'cross' because reports and confusion focus on cross.")
    return conditions


# --------------------------------------------------------------------------- #
# representation report section (§3b)
# --------------------------------------------------------------------------- #
def write_representation_report(res, source, emotions, alphas, inject_layers, target_layer,
                                tag, out_dir, subdir="steering_hook", sec_key="31_steering_hook",
                                variant_note="", scale_mode="addend", conditions=None):
    conditions = conditions or sc.STEERED_CONDITIONS
    focus = "cross" if "cross" in conditions else conditions[0]
    done = res["done"]
    if not done:
        logger.warning("representation: no usable target; skip section"); return {}
    norm_rel = scale_mode == "norm_relative"
    amax = max(alphas)
    if scale_mode == "setpoint":
        alpha_label = "gain g (setpoint)"
        inject_formula = "g·(ρ‖h‖−h·û)·û (closed-loop setpoint: regulate toward the emotion's natural projection level)"
    else:
        alpha_label = "alpha (× residual norm)" if norm_rel else "alpha (units of S_e)"
        inject_formula = "α·‖h‖·û (norm-relative)" if norm_rel else "α·Sₑ·û"
    sc.plot_dose(res["dP_curve"], alphas, done, "Delta P(e)",
                 f"hook probe dose-response ({source} -> target)", out_dir / "dose_response_probe.png",
                 xlabel=alpha_label, conditions=conditions)
    sc.plot_dose(res["ccos_curve"], alphas, done, "cos(h'-G, centroid_e-G)",
                 f"hook centroid movement ({source} -> target)", out_dir / "dose_response_centroid.png",
                 xlabel=alpha_label, conditions=conditions)
    dP_mat = np.array([[res["per_emotion"][T].get(e, np.nan) for T in done] for e in emotions])
    plot_emotion_language_heatmap(dP_mat, emotions, done,
                                  f"hook per-emotion Delta P(e) at alpha={amax} ({source}->target)",
                                  out_dir / "per_emotion_dP_heatmap.png", cbar_label="Delta P(e)",
                                  vmin=0.0, vmax=float(np.nanmax(dP_mat)) if np.isfinite(dP_mat).any() else 1.0)
    sc.plot_control_bar(res["control_bar"], done, f"Delta P(e) at alpha={amax} (mean over emotions)",
                        "hook steering vs controls (source -> target)", out_dir / "control_comparison.png",
                        conditions=conditions)
    sc.plot_emotion_confusion(res["confusion"], done, emotions,
                              f"hook steered-neutral probe prediction (cross {source}->target, alpha={amax})",
                              out_dir / "steered_confusion.png")

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["target", "condition", "alpha", "mean_dP", "mean_centroid_cos"])
        for T in done:
            for c in conditions:
                for ai, a in enumerate(alphas):
                    w.writerow([T, c, a, f"{res['dP_curve'][T][c][ai]:.4f}", f"{res['ccos_curve'][T][c][ai]:.4f}"])

    L = [f"## 3b. Cross-lingual representation-level steering (hooks, real forward pass; {source} -> other languages){variant_note}\n"]
    L.append(f"`{inject_formula}` is injected at `{inject_layers}`, below the target layer (the same layers, "
             f"control directions and scale_mode={scale_mode} as the generation read-out of section 4, so both "
             f"read-outs measure one intervention). The perturbation passes through the real transformer layers "
             f"before the mean-pooled representation of layer {target_layer} is read (`ActivationExtractor`, as in "
             "step 02 and the probe). This is the causal, representation-level counterpart of section 3.\n")
    L.append("| target | " + " | ".join(conditions) + " |")
    L.append("|---|" + "---|" * len(conditions))
    for T in done:
        b = res["control_bar"][T]
        cells = [f"**{b[c]:.3f}**" if c == focus else f"{b[c]:.3f}" for c in conditions]
        L.append(f"| {T} | " + " | ".join(cells) + " |")
    L.append(f"\nDelta P(e) at alpha={amax}, averaged over emotions ({alpha_label}).")
    if {"mismatched", "random"}.issubset(conditions):
        ok = all(res["control_bar"][T]["cross"] > max(res["control_bar"][T]["mismatched"],
                 res["control_bar"][T]["random"], 0) for T in done)
        L.append(f"\n**Reading**: cross clearly above mismatched/random/0 and opposite negative, after real forward "
                 f"propagation, is causal representation-level evidence. "
                 f"{'This batch shows that pattern.' if ok else 'Some languages in this batch do not clearly win; see the figures.'}\n")
    else:
        L.append("\n**Reading**: only the requested conditions were run; compare cross with same. The full control "
                 "set needs mismatched/random/opposite runs.\n")
    L.append(f"![control comparison]({subdir}/control_comparison.png)\n")
    L.append(f"![probe dose-response]({subdir}/dose_response_probe.png)\n")
    L.append(f"![centroid dose-response]({subdir}/dose_response_centroid.png)\n")
    L.append(f"![per-emotion dP]({subdir}/per_emotion_dP_heatmap.png)\n")
    L.append(f"![steered confusion]({subdir}/steered_confusion.png)\n")
    write_section(tag, sec_key, L)
    return {T: res["control_bar"][T][focus] for T in done}


# --------------------------------------------------------------------------- #
# generation aggregation + report section (§4)
# --------------------------------------------------------------------------- #
def aggregate_generation(records, judged, source, targets, emotions, alphas,
                         instruments_by_lang, tag, out_dir, representation_cross=None,
                         subdir="steering_generation", sec_key="40_steering_generation",
                         variant_note="", scale_mode="addend", gen_layers=None, conditions=None):
    conditions = conditions or sc.STEERED_CONDITIONS
    focus = "cross" if "cross" in conditions else conditions[0]
    amax = max(alphas)
    norm_rel = scale_mode == "norm_relative"
    if scale_mode == "setpoint":
        alpha_label = "gain g (setpoint)"
    else:
        alpha_label = "alpha (× residual norm)" if norm_rel else "alpha (units of S_e)"
    base_pe = {}
    for r in records:
        if r["condition"] == "baseline" and r.get("p_vec") is not None:
            base_pe[(r["target"], r["prompt_idx"])] = np.asarray(r["p_vec"])

    dP = {T: {c: {e: {a: [] for a in alphas} for e in emotions} for c in conditions} for T in targets}
    ret = {T: {a: [] for a in alphas} for T in targets}
    rep = {T: {a: [] for a in alphas} for T in targets}
    conf = {T: np.zeros((len(emotions), len(emotions) + 1)) for T in targets}
    eidx = {e: i for i, e in enumerate(emotions)}

    for r in records:
        T, c = r["target"], r["condition"]
        if c not in conditions:
            continue
        a = float(r["alpha"])
        if a not in alphas:
            continue
        e = r["emotion"]
        bp = base_pe.get((T, r["prompt_idx"]))
        if bp is not None and r.get("p_target") is not None:
            dP[T][c][e][a].append(r["p_target"] - float(bp[instruments_by_lang[T]["probe_classes"].index(e)]))
        if c == focus:
            ret[T][a].append(sc.language_retention(r.get("text", ""), T))
            rep[T][a].append(sc.repetition_rate(r.get("text", "")))
            if a == amax and r.get("pred") is not None:
                conf[T][eidx[e], eidx.get(r["pred"], len(emotions))] += 1

    def _m(xs):
        return float(np.mean(xs)) if xs else 0.0

    dP_curve = {T: {c: np.array([_m([np.mean(dP[T][c][e][a]) if dP[T][c][e][a] else 0.0
                                     for e in emotions]) for a in alphas]) for c in conditions}
                for T in targets}
    control_bar = {T: {c: float(dP_curve[T][c][alphas.index(amax)]) for c in conditions} for T in targets}
    per_emo = {T: {e: _m(dP[T][focus][e][amax]) for e in emotions} for T in targets}
    ret_cross = {T: {a: _m(ret[T][a]) for a in alphas} for T in targets}
    rep_cross = {T: {a: _m(rep[T][a]) for a in alphas} for T in targets}

    sc.plot_dose(dP_curve, alphas, targets, "Delta P(e)",
                 f"generation dose-response ({source} -> target)", out_dir / "dose_response_probe.png",
                 xlabel=alpha_label, conditions=conditions)
    sc.plot_control_bar(control_bar, targets, "Delta P(e) at max alpha (mean over emotions)",
                        "generation steering vs controls (source -> target)", out_dir / "control_comparison.png",
                        conditions=conditions)
    pe_mat = np.array([[per_emo[T].get(e, np.nan) for T in targets] for e in emotions])
    plot_emotion_language_heatmap(pe_mat, emotions, targets,
                                  f"per-emotion Delta P(e) at alpha={amax} (cross {source}->target)",
                                  out_dir / "per_emotion_dP_heatmap.png", cbar_label="Delta P(e)", vmin=0.0,
                                  vmax=float(np.nanmax(pe_mat)) if np.isfinite(pe_mat).any() else 1.0)
    _plot_quality(ret_cross, rep_cross, alphas, targets, out_dir / "quality_vs_alpha.png")
    sc.plot_emotion_confusion(conf, targets, emotions,
                              "cross-steered continuation: target-probe prediction (max alpha)",
                              out_dir / "steered_confusion.png")

    if representation_cross is not None:
        gen_cross = {T: control_bar[T][focus] for T in targets}
        sc.plot_three_way(sc.read_pilot_cross(tag), representation_cross, gen_cross, targets,
                          out_dir / "cross_readout.png")

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["target", "condition", "alpha", "mean_dP", "retention_cross", "repetition_cross"])
        for T in targets:
            for c in conditions:
                for ai, a in enumerate(alphas):
                    w.writerow([T, c, a, f"{dP_curve[T][c][ai]:.4f}",
                                f"{ret_cross[T][a]:.3f}" if c == focus else "",
                                f"{rep_cross[T][a]:.3f}" if c == focus else ""])

    judge_tbl = _aggregate_judge(judged, targets, conditions=conditions) if judged else None
    if scale_mode == "setpoint":
        inject_note = (f"closed-loop setpoint control `h+=g·(ρ‖h‖−h·û)·û` at layers `{gen_layers}` "
                       "(ρ = the emotion's natural projection level at that layer, from the model's own "
                       "activations; g = gain, no alpha)")
    elif norm_rel:
        inject_note = (f"`α·‖h‖·û` injected at layers `{gen_layers}` (residual-norm-relative: unit direction, "
                       "magnitude alpha times that layer's residual norm)")
    else:
        inject_note = f"`α·Sₑ·û` injected at `{gen_layers}`"
    _write_generation_report(tag, source, targets, emotions, alphas, amax, control_bar,
                             ret_cross, rep_cross, judge_tbl,
                             rep_cross_present=representation_cross is not None,
                             subdir=subdir, sec_key=sec_key, variant_note=variant_note,
                             alpha_label=alpha_label, inject_note=inject_note,
                             conditions=conditions)


def _plot_quality(retention, repetition, alphas, targets, out_path):
    plt = sc._mpl()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for T in targets:
        axes[0].plot(alphas, [retention[T][a] for a in alphas], marker="o", ms=4, label=T)
        axes[1].plot(alphas, [repetition[T][a] for a in alphas], marker="o", ms=4, label=T)
    axes[0].set_title("language retention (cross)"); axes[0].set_ylim(0, 1.02)
    axes[0].set_xlabel("alpha"); axes[0].set_ylabel("target-language fraction"); axes[0].legend(fontsize=8)
    axes[1].set_title("trigram repetition (cross)"); axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("alpha"); axes[1].set_ylabel("repetition rate"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def _aggregate_judge(judged, targets, conditions=None):
    jconds = ["baseline"] + list(conditions or ["cross", "same", "opposite"])
    tbl = {T: {} for T in targets}
    for T in targets:
        for c in jconds:
            rows = [j for j in judged if j["target"] == T and j["condition"] == c]
            if not rows:
                continue
            match = [1.0 if j.get("j_emotion") == j.get("emotion") else 0.0
                     for j in rows if c != "baseline" and j.get("j_emotion")]
            lang_ok = [1.0 if j.get("j_language_ok") else 0.0 for j in rows if j.get("j_language_ok") is not None]
            flu = [j["j_fluency"] for j in rows if j.get("j_fluency") is not None]
            tbl[T][c] = {"match": float(np.mean(match)) if match else None,
                         "lang_ok": float(np.mean(lang_ok)) if lang_ok else None,
                         "fluency": float(np.mean(flu)) if flu else None}
    return tbl


def _write_generation_report(tag, source, targets, emotions, alphas, amax, control_bar,
                             ret_cross, rep_cross, judge_tbl, rep_cross_present,
                             subdir="steering_generation", sec_key="40_steering_generation",
                             variant_note="", alpha_label="alpha (units of S_e)", inject_note=None,
                             conditions=None):
    conditions = conditions or sc.STEERED_CONDITIONS
    focus = "cross" if "cross" in conditions else conditions[0]
    L = [f"## 4. Cross-lingual generation-level steering ({source} -> other languages, hook injection during generation){variant_note}\n"]
    note = inject_note or "`α·Sₑ·û` injected below the target layer"
    L.append(f"The source-language emotion direction is injected while the model continues a target-language "
             f"neutral story ({note}). The generated text is re-extracted at the target layer and read by the "
             "target-language probe (Delta P(e)); language retention and trigram repetition are measured too. "
             "This is the behavioural counterpart of the representation result of section 3b.\n")
    L.append("| target | " + " | ".join(conditions) + " |")
    L.append("|---|" + "---|" * len(conditions))
    for T in targets:
        b = control_bar[T]
        cells = [f"**{b[c]:.3f}**" if c == focus else f"{b[c]:.3f}" for c in conditions]
        L.append(f"| {T} | " + " | ".join(cells) + " |")
    L.append(f"\nDelta P(e) of the generated text at alpha={amax}, averaged over emotions, relative to the "
             "unsteered baseline of the same prompt.")
    L.append("\n**Generation quality (cross condition)**\n")
    L.append("| target | " + " | ".join(f"α={a}" for a in alphas) + " |")
    L.append("|---|" + "---|" * len(alphas))
    for T in targets:
        L.append(f"| {T} language retention | " + " | ".join(f"{ret_cross[T][a]:.2f}" for a in alphas) + " |")
        L.append(f"| {T} repetition | " + " | ".join(f"{rep_cross[T][a]:.2f}" for a in alphas) + " |")
    if {"mismatched", "random"}.issubset(conditions):
        ok = all(control_bar[T]["cross"] > max(control_bar[T]["mismatched"], control_bar[T]["random"], 0)
                 for T in targets)
        L.append(f"\n**Reading**: cross clearly above mismatched/random/0, opposite negative and language "
                 f"retention intact means the English emotion direction causally changes the emotional tone of "
                 f"target-language generation. "
                 f"{'This batch shows that pattern.' if ok else 'Some languages in this batch do not clearly win; see the figures.'}\n")
    else:
        L.append("\n**Reading**: only the requested conditions were run; compare cross with same. The full control "
                 "set needs mismatched/random/opposite runs.\n")
    if judge_tbl:
        L.append(f"### LLM judge (alpha={amax} subset)\n")
        jcols = ["baseline"] + conditions
        L.append("| target | metric | " + " | ".join(jcols) + " |")
        L.append("|---|---|" + "---|" * len(jcols))
        for T in targets:
            jt = judge_tbl.get(T, {})
            def cell(c, k):
                v = jt.get(c, {}).get(k)
                return f"{v:.2f}" if isinstance(v, float) else "—"
            L.append(f"| {T} | emotion hit rate | " + " | ".join(cell(c, "match") for c in jcols) + " |")
            L.append(f"| {T} | language validity | " + " | ".join(cell(c, "lang_ok") for c in jcols) + " |")
            L.append(f"| {T} | fluency (1-5) | " + " | ".join(cell(c, "fluency") for c in jcols) + " |")
        L.append("\nHit rates here exclude unparsed verdicts; scripts/steering_tables.py counts them as misses.\n")
    if rep_cross_present:
        L.append("### Comparison across read-outs\n")
        L.append("- **cross_readout**: cross Delta P(e) at alpha=1 for the pilot (post hoc), hook (representation) "
                 "and generation (behaviour) read-outs. Magnitudes are not comparable 1:1 (different injection and "
                 "read-out); what matters is whether all three are positive and above the controls.\n")
        L.append(f"![cross read-out]({subdir}/cross_readout.png)\n")
    L.append("### Figures\n")
    L.append(f"![control comparison]({subdir}/control_comparison.png)\n")
    L.append(f"![probe dose-response]({subdir}/dose_response_probe.png)\n")
    L.append(f"![per-emotion dP]({subdir}/per_emotion_dP_heatmap.png)\n")
    L.append(f"![quality vs alpha]({subdir}/quality_vs_alpha.png)\n")
    L.append(f"![steered confusion]({subdir}/steered_confusion.png)\n")
    write_section(tag, sec_key, L)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    setup_logging(); set_seed(42)
    args = parse_args()
    cfg = load_models_config()
    scale_cfg = resolve_model_id(args.scale, args.variant, args.family)
    model_id = scale_cfg["hf_id"]; tag = short_model_tag(model_id)
    source = args.source
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    bad = [t for t in targets + [source] if t not in SUPPORTED_LANGUAGES]
    if bad:
        raise SystemExit(f"Unknown language(s) {bad}")
    emotions = resolve_emotions(args.emotions)
    alphas_gen = [float(a) for a in args.alphas_gen.split(",") if a.strip()]
    alphas_rep = [float(a) for a in args.alphas_rep.split(",") if a.strip()]
    conditions = parse_conditions(args.conditions, allow_no_cross=args.per_layer_vectors)
    do_rep = args.readout in ("representation", "both")
    do_gen = args.readout in ("generation", "both")
    if args.per_layer_vectors:
        if args.scale_mode not in ("norm_relative", "setpoint"):
            raise SystemExit("--per_layer_vectors requires --scale_mode norm_relative or setpoint.")
        if set(conditions) - {"same", "cross"}:
            raise SystemExit("--per_layer_vectors only supports --conditions same[,cross] "
                             f"(got {conditions}); other controls need per-layer alignment (not built).")
        if "cross" in conditions and args.align not in {"none", "procrustes", "procrustes_span"}:
            # 'none' is allowed: raw per-layer cross injects the source's own layer-l
            # vector unrotated, so there is no map to build. ridge stays excluded
            # (never validated per-layer).
            raise SystemExit("per-layer cross needs --align none, procrustes or procrustes_span.")
    if args.scale_mode == "setpoint" and not args.per_layer_vectors:
        raise SystemExit("--scale_mode setpoint requires --per_layer_vectors (per-layer rho targets).")
    if args.prefill_only and args.hook_phase not in (None, "prefill"):
        raise SystemExit("--prefill_only conflicts with --hook_phase " + str(args.hook_phase))
    hook_phase = args.hook_phase or ("prefill" if args.prefill_only else "both")
    if hook_phase != "both" and (args.readout != "generation" or not args.per_layer_vectors
                                 or args.scale_mode != "setpoint"):
        raise SystemExit("--hook_phase prefill/decode requires --readout generation "
                         "--per_layer_vectors --scale_mode setpoint.")

    if args.target_layer is not None:
        target_layer = args.target_layer
    else:
        target_layer = ModelLoader.get_target_layer(scale_cfg)
    n_layers_full = int(scale_cfg["n_layers"])
    steer_cfg = cfg.get("steering", {})
    max_new_tokens = args.max_new_tokens or int(steer_cfg.get("max_new_tokens", 120))
    n_below = int(steer_cfg.get("inject_layers_below", 3))
    inject_layers = inject_layers_below(target_layer, n_below)
    # --inject_layers overrides the below-target band for BOTH read-outs (one
    # intervention, e.g. the below-median-probe-F1 band); incompatible with the
    # generation-only --gen_inject_frac override.
    if args.inject_layers is not None:
        if args.gen_inject_frac is not None:
            raise SystemExit("--inject_layers and --gen_inject_frac are mutually exclusive.")
        inject_layers = sorted({int(l) for l in args.inject_layers.split(",") if l.strip()})
        bad_layers = [l for l in inject_layers if l < 0 or l >= n_layers_full]
        if not inject_layers or bad_layers:
            raise SystemExit(f"--inject_layers invalid layers {bad_layers or '(empty)'} "
                             f"(model has layers 0..{n_layers_full - 1}).")
        above = [l for l in inject_layers if l >= target_layer]
        if above and do_rep:
            logger.warning("--inject_layers %s are >= target_layer %d; the representation "
                           "read-out will not reflect them.", above, target_layer)
    # Generation may inject at a late-layer band (near the output) instead of below
    # the target; representation always stays below-target (it reads AT the target).
    if args.gen_inject_frac is not None:
        center = int(round(args.gen_inject_frac * n_layers_full))
        half = args.gen_band // 2
        lo = max(0, center - half)
        hi = min(n_layers_full - 1, lo + args.gen_band - 1)
        gen_layers = list(range(lo, hi + 1))
    else:
        gen_layers = inject_layers
    # --scale_mode drives BOTH read-outs (one intervention); --gen_scale optionally
    # overrides generation only (defaults to scale_mode).
    rep_scale = args.scale_mode
    gen_scale = args.gen_scale or args.scale_mode
    logger.info("target_layer=%d, inject_layers=%s, gen_layers=%s, scale_mode=%s (rep=%s, gen=%s), "
                "readout=%s, vector_method=%s, align=%s, conditions=%s, clean_seed_dir=%s, "
                "hook_phase=%s, model_dtype=%s, chat_tokenization=%s",
                target_layer, inject_layers, gen_layers, args.scale_mode, rep_scale, gen_scale,
                args.readout, args.vector_method, args.align, conditions, args.clean_seed_dir,
                hook_phase, args.model_dtype, args.chat_tokenization)

    # run_tag isolates variant outputs/sections so A/B ablations don't clobber each other.
    suf = f"_{args.run_tag}" if args.run_tag else ""
    hook_subdir, gen_subdir = "steering_hook" + suf, "steering_generation" + suf
    hook_sec, gen_sec = "31_steering_hook" + suf, "40_steering_generation" + suf
    vnote = (f" | method={args.vector_method}, align={args.align}"
             + (f"(λ={args.align_lambda})" if args.align == "ridge" else "")) if (suf or args.align != "none"
             or args.vector_method != "topic_paired") else ""
    hook_dir = analysis_dir(tag) / hook_subdir; hook_dir.mkdir(parents=True, exist_ok=True)
    gen_dir = analysis_dir(tag) / gen_subdir; gen_dir.mkdir(parents=True, exist_ok=True)
    gen_path, scored_path = gen_dir / "generations.jsonl", gen_dir / "generations.scored.jsonl"
    # Labels the judge chooses from. A run keeps the set it was first judged with: the
    # verdicts of one run must all come from the same question.
    judge_emotions_path = gen_dir / "judge_emotions.json"
    saved_judge = (json.loads(judge_emotions_path.read_text()) if judge_emotions_path.exists() else None)
    judge_emotions = resolve_emotions(args.judge_emotions) if args.judge_emotions else (saved_judge or emotions)
    if saved_judge is not None and saved_judge != judge_emotions:
        raise SystemExit(f"{judge_emotions_path} holds a different judge label set than --judge_emotions; "
                         "use a new --run_tag.")
    if [e for e in emotions if e not in judge_emotions]:
        raise SystemExit("--judge_emotions must contain every steered emotion.")
    if args.judge_emotions or judge_emotions != emotions:
        # written even when it equals --emotions: without the file the judge bundle falls
        # back to the four default emotions
        judge_emotions_path.write_text(json.dumps(judge_emotions))
    # Judge model: default from api.model; --judge_model overrides AND tags the output
    # file (judged_<slug>.jsonl) so two judges' results coexist for comparison.
    judge_api_cfg = dict(cfg.get("api", {}))
    if args.judge_model:
        judge_api_cfg["model"] = args.judge_model
        judged_path = gen_dir / f"judged_{args.judge_model.split('/')[-1]}.jsonl"
    else:
        judged_path = gen_dir / "judged.jsonl"

    # judge-only path: no model, vectors or instruments needed. Reads
    # generations.scored.jsonl, or generations.jsonl when the scored file is absent
    # (the released dataset ships only the latter).
    if args.judge_only:
        rows_path = sc.generation_rows_path(gen_dir)
        if rows_path is None:
            raise SystemExit(f"--judge_only needs {scored_path} or {gen_path}; run the generation phase first.")
        if rows_path != scored_path:
            logger.warning("%s not found; judging %s (no probe scores, so the report has no Delta P).",
                           scored_path.name, rows_path)
        records = sc.read_jsonl(rows_path)
        judged = sc.run_judge(records, judge_emotions, judged_path, judge_alpha=max(alphas_gen),
                              judge_conditions=["baseline"] + conditions,
                              api_cfg=judge_api_cfg, resume=not args.no_resume)
        instruments_by_lang = {}
        for T in targets:
            inst = sc.load_steering_instruments(T, tag)
            if inst is not None:
                instruments_by_lang[T] = inst
        has_scores = any(r.get("p_vec") is not None for r in records)
        missing_inst = [T for T in targets if T not in instruments_by_lang]
        if has_scores and missing_inst:
            logger.warning("no instruments for %s; verdicts written to %s, report section skipped.",
                           missing_inst, judged_path)
            return
        aggregate_generation(records, judged, source, targets, emotions, alphas_gen,
                             instruments_by_lang, tag, gen_dir, subdir=gen_subdir,
                             sec_key=gen_sec, variant_note=vnote,
                             scale_mode=gen_scale, gen_layers=gen_layers,
                             conditions=conditions)
        assemble_report(tag, model_id, [source] + targets)
        return

    src = load_vectors(model_id, source, args.vector_method, "trainonly")
    if src is None:
        raise SystemExit(f"No source ({source}) {args.vector_method} trainonly vectors.")
    _, src_vec, _, _ = src
    missing = [e for e in emotions if e not in src_vec]
    if missing:
        raise SystemExit(f"Source vectors missing emotions {missing}")

    # per-target contexts (instruments + shared control dirs; prompts for gen, neutral for rep)
    instruments_by_lang, contexts, usable = {}, {}, []
    for ti, T in enumerate(targets):
        inst = sc.load_steering_instruments(T, tag)
        tgt = load_vectors(model_id, T, args.vector_method, "trainonly")
        if inst is None or tgt is None or inst["neutral_centroid"] is None:
            logger.warning("[%s] missing instruments/vectors/neutral centroid; skip", T); continue
        _, tgt_vec, _, _ = tgt
        per_layer_dirs = None
        if args.per_layer_vectors:
            loaded = load_vectors_by_layer(model_id, T, args.vector_method, "trainonly",
                                           suffix=args.per_layer_suffix)
            if loaded is None:
                logger.warning("[%s] no per-layer (%s) vectors; skip", T, args.per_layer_suffix); continue
            _layers, vbl = loaded
            missing = [l for l in inject_layers if l not in _layers]
            if missing:
                raise SystemExit(f"[{T}] per-layer vectors missing inject layers {missing}")
            per_layer_dirs = {e: {l: vbl[e][l] for l in inject_layers} for e in emotions if e in vbl}
            miss_e = [e for e in emotions if e not in vbl]
            if miss_e:
                raise SystemExit(f"[{T}] per-layer vectors missing emotions {miss_e}")
        # per-layer CROSS: at each inject layer, leave-emotion-out procrustes of the
        # source's layer-l vectors into the target's layer-l space (fit on all
        # emotions shared at that layer), so the injected cross direction is native
        # to that layer's geometry on BOTH sides.
        per_layer_cross_dirs = None
        if per_layer_dirs is not None and "cross" in conditions:
            # Disk cache: the 47-layer leave-emotion-out procrustes fits are ~1.5h
            # of CPU SVD and depend only on the two vector pkls — reuse across runs.
            # (align=none needs no fit at all, but the same cache path/logic is reused
            # so the two arms stay byte-for-byte comparable; the filename carries the
            # align mode so a raw cache can never be mistaken for a rotated one.)
            cache_p = Path(OUTPUTS_DIR, f"{T}/vectors/{tag}/procrustes_perlayer."
                           f"{source}2{T}.{args.align}.{args.vector_method}.{args.per_layer_suffix}.npz")
            if cache_p.exists():
                cz = np.load(cache_p, allow_pickle=True)
                cached_layers = {int(x): i for i, x in enumerate(cz["layers"])}
                if (set(inject_layers) <= set(cached_layers)
                        and all(f"v_{e}" in cz.files for e in emotions)):
                    per_layer_cross_dirs = {
                        e: {l: cz[f"v_{e}"][cached_layers[l]] for l in inject_layers}
                        for e in emotions}
                    logger.info("[%s] per-layer procrustes loaded from cache %s", T, cache_p)
            if per_layer_cross_dirs is None:
                src_loaded = load_vectors_by_layer(model_id, source, args.vector_method,
                                                   "trainonly", suffix=args.per_layer_suffix)
                if src_loaded is None:
                    raise SystemExit(f"[{T}] per-layer cross needs source ({source}) "
                                     f"{args.per_layer_suffix} vectors; run 03 --store_all_layers.")
                _slayers, svbl = src_loaded
                fit_pool = [e2 for e2 in svbl if e2 in vbl]
                per_layer_cross_dirs = {e: {} for e in emotions}
                if args.align == "none":
                    # Raw per-layer cross: inject the SOURCE's layer-l vector unrotated,
                    # the per-layer counterpart of the broadcast `--align none` arm. This
                    # is what the closed-loop arm uses.
                    missing = [e for e in emotions if e not in svbl]
                    if missing:
                        raise SystemExit(f"[{T}] source ({source}) per-layer vectors missing {missing}")
                    for l in inject_layers:
                        for e in emotions:
                            v = np.asarray(svbl[e][l], dtype=np.float64)
                            per_layer_cross_dirs[e][l] = (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)
                else:
                    for l in inject_layers:
                        aligned = sc.aligned_source_vectors(
                            {e2: svbl[e2][l] for e2 in fit_pool},
                            {e2: vbl[e2][l] for e2 in fit_pool},
                            emotions, method=args.align, lam=args.align_lambda, fit_emotions=fit_pool,
                            loo=(args.align_fit == "loo"))
                        for e in emotions:
                            per_layer_cross_dirs[e][l] = aligned[e]
                np.savez(cache_p, layers=np.asarray(inject_layers),
                         **{f"v_{e}": np.stack([per_layer_cross_dirs[e][l]
                                                for l in inject_layers]) for e in emotions})
                logger.info("[%s] per-layer procrustes cached -> %s", T, cache_p)
        per_layer_rho = per_layer_cross_rho = None
        if args.scale_mode == "setpoint":
            # rho along the ACTUAL injected direction, from the stored per-layer
            # centroids (works for same and aligned-cross directions alike).
            cen_path = instruments_dir(T, tag) / "centroids_by_layer.npz"
            if not cen_path.exists():
                raise SystemExit(f"[{T}] setpoint mode needs {cen_path}; "
                                 "run scripts/followup/_compute_layer_setpoints.py first.")
            cz = np.load(cen_path, allow_pickle=True)
            classes = [str(c) for c in cz["classes"]]
            cen_arr = cz["centroids"]; lpos = {int(l): i for i, l in enumerate(cz["layers"])}
            miss_e = [e for e in emotions if e not in classes]
            if miss_e:
                raise SystemExit(f"[{T}] centroids missing emotions {miss_e}; recompute setpoints.")

            def _rho_along(dirs_by_e):
                out = {}
                for e, dl in dirs_by_e.items():
                    c_l = cen_arr[classes.index(e)]
                    out[e] = {}
                    for l, v in dl.items():
                        c = c_l[lpos[l]].astype(np.float64)
                        vv = np.asarray(v, dtype=np.float64)
                        vv /= (np.linalg.norm(vv) + 1e-8)
                        out[e][l] = float((c @ vv) / (np.linalg.norm(c) + 1e-8))
                return out

            per_layer_rho = _rho_along(per_layer_dirs)
            if per_layer_cross_dirs is not None:
                per_layer_cross_rho = _rho_along(per_layer_cross_dirs)
        prompts = sc.build_continuation_prompts(
            T, args.n_prompts, seed=42, use_whitelist=args.use_seed_whitelist,
            seed_dir=args.clean_seed_dir) if do_gen else None
        neutral = None
        if do_rep:
            try:
                if args.clean_seed_dir:
                    neutral = sc.load_clean_neutral_texts(T, args.clean_seed_dir,
                                                          args.max_neutral, seed=42)
                else:
                    neutral = sc.load_valid_neutral(model_id, T, args.max_neutral)
            except FileNotFoundError:
                logger.warning("[%s] no neutral seed inputs; skip", T); continue
        # When --align is set, the injected cross/mismatched/opposite directions come
        # from a leave-emotion-out en->target alignment of the source vectors (instead
        # of the raw en vectors); same/random are unchanged.
        cross_src = src_vec
        if args.align != "none":
            # fit the map on ALL emotions present in both vector sets (leave the
            # produced one out), so it generalizes even when steering a small subset.
            fit_pool = [e for e in src_vec if e in tgt_vec]
            cross_src = sc.aligned_source_vectors(src_vec, tgt_vec, emotions,
                                                  method=args.align, lam=args.align_lambda,
                                                  fit_emotions=fit_pool,
                                                  loo=(args.align_fit == "loo"))
        instruments_by_lang[T] = inst
        contexts[T] = sc.build_context(T, tgt_vec, cross_src, emotions, inst, args.n_control_dirs,
                                       seed=ti, prompts=prompts, neutral=neutral,
                                       per_layer_dirs=per_layer_dirs, per_layer_rho=per_layer_rho,
                                       per_layer_cross_dirs=per_layer_cross_dirs,
                                       per_layer_cross_rho=per_layer_cross_rho)
        usable.append(T)
    if not usable:
        raise SystemExit("No target had instruments + vectors + neutral centroid.")
    targets = usable

    # load model once for whichever read-outs are selected
    from src.activation_extractor import ActivationExtractor
    from src.steering import EmotionSteerer
    loader = ModelLoader(
        model_id,
        dtype=resolve_model_dtype(args.model_dtype),
        trust_remote_code=bool(scale_cfg.get("trust_remote_code", False)),
    )
    model, tokenizer = loader.load()
    steerer = EmotionSteerer(
        model,
        tokenizer,
        target_layer=target_layer,
        n_layers=n_layers_full,
        chat_tokenization=args.chat_tokenization,
        chat_template_kwargs=scale_cfg.get("chat_template_kwargs") or {},
    )
    extractor = ActivationExtractor(max_seq_length=512)

    rep_cross = None
    if do_rep:
        res = sc.run_representation_readout(steerer, extractor, model, tokenizer, source, contexts,
                                            instruments_by_lang, emotions, alphas_rep, inject_layers,
                                            target_layer, n_layers_full, batch_size=args.batch_size,
                                            scale_mode=rep_scale, conditions=conditions)
        rep_cross = write_representation_report(res, source, emotions, alphas_rep, inject_layers,
                                                target_layer, tag, hook_dir, subdir=hook_subdir,
                                                sec_key=hook_sec, variant_note=vnote,
                                                scale_mode=rep_scale, conditions=conditions)

    if do_gen:
        records = sc.generate_all(steerer, source, contexts, emotions, alphas_gen, gen_layers,
                                  gen_path, max_new_tokens=max_new_tokens, resume=not args.no_resume,
                                  scale_mode=gen_scale, conditions=conditions,
                                  hook_phase=hook_phase)
        sc.score_emotions(records, model, tokenizer, extractor, instruments_by_lang,
                          n_layers_full=n_layers_full, target_layer=target_layer,
                          batch_size=args.score_batch_size)
        with open(scored_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        judged = []
        if args.judge:
            judged = sc.run_judge(records, judge_emotions, judged_path, judge_alpha=max(alphas_gen),
                                  judge_conditions=["baseline"] + conditions,
                                  api_cfg=judge_api_cfg, resume=not args.no_resume)
        aggregate_generation(records, judged, source, targets, emotions, alphas_gen,
                             instruments_by_lang, tag, gen_dir, representation_cross=rep_cross,
                             subdir=gen_subdir, sec_key=gen_sec, variant_note=vnote,
                             scale_mode=gen_scale, gen_layers=gen_layers,
                             conditions=conditions)

    report = assemble_report(tag, model_id, [source] + targets)
    logger.info("causal steering done (readout=%s, %s -> %s); report -> %s",
                args.readout, source, ", ".join(targets), report)


if __name__ == "__main__":
    main()
