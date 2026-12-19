#!/usr/bin/env python
"""Per-layer SETPOINTS for closed-loop (projection-setpoint) steering.

Open-loop steering (`h' = h + α·…·v̂`) needs a hand-tuned α that differs per
model. The closed-loop alternative regulates the emotion axis to its NATURAL
level instead: at layer l the emotion direction v̂_e(l) defines an axis, and
emotion-e activations sit at a characteristic RELATIVE projection on it,

    rho_e(l) = ( c_e(l) · v̂_e(l) ) / ||c_e(l)||        (dimensionless, data-given)

where c_e(l) is the mean (centroid) of emotion-e story activations at layer l
(from the all-layer step-02 activations). At inference the hook then pushes each
position's hidden state h toward that level along v̂:

    h' = h + g · ( rho_e(l)·||h|| − h·v̂ ) · v̂          (g = gain, 1 = full)

so the push size is (natural level − current level): state- and layer-adaptive,
norm-relative (BOS/huge-norm positions scale automatically), and with NO alpha —
the target comes from the model's own activation statistics. rho_neutral (the
neutral centroid's level on the same axis) is stored too, as the headroom
reference.

Pure numpy over the stored all-layer activations (no GPU / no model load).
Writes: outputs/<lang>/instruments/<tag>/setpoints_by_layer.json

  python scripts/followup/_compute_layer_setpoints.py --language zh \
      --emotions happy,loving,sad,angry
"""
import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np

from src.analysis_utils import instruments_dir, load_vectors_by_layer
from src.common import activations_dir, resolve_model_id, short_model_tag


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--language", required=True)
    p.add_argument("--family", default="gemma")
    p.add_argument("--scale", default="12b")
    p.add_argument("--variant", default="instruct")
    p.add_argument("--emotions", default="happy,loving,sad,angry")
    p.add_argument("--split", default="train")
    p.add_argument("--chunk", type=int, default=128)
    return p.parse_args()


def main():
    args = parse_args()
    scale_cfg = resolve_model_id(args.scale, args.variant, args.family)
    model_id = scale_cfg["hf_id"]; tag = short_model_tag(model_id)
    emotions = [e.strip() for e in args.emotions.split(",") if e.strip()]

    loaded = load_vectors_by_layer(model_id, args.language, "emotion_centered", "trainonly")
    if loaded is None:
        raise SystemExit(f"No alllayer vectors for {args.language}; run 03 --store_all_layers first.")
    layers, vbl = loaded

    ad = activations_dir(model_id, args.language)
    acts = np.load(ad / f"activations.{args.split}.npy", mmap_mode="r")   # (N, L, H)
    labels = json.loads((ad / f"labels.{args.split}.json").read_text(encoding="utf-8"))
    if acts.shape[1] != len(layers):
        raise SystemExit(f"activations have {acts.shape[1]} layers but vectors have {len(layers)} "
                         "— need an ALL-layer extraction.")
    lab = np.asarray(labels)
    # CLONE ADDITION: the reproduce/ (gemma-stimuli) tree has no `neutral` label
    # among the activation rows — its neutral baseline is the separate neutral.npy
    # built from data/neutral_prompts*.txt. Fall back to that file so rho_neutral
    # and the centroids_by_layer `neutral` class still exist. rho itself only ever
    # uses c_e, so this fallback does not touch the setpoint levels.
    neutral_in_labels = bool((lab == "neutral").any())
    need = emotions + (["neutral"] if neutral_in_labels else [])

    # one sequential pass, per-label sums -> per-layer centroids (L, H)
    sums = {e: np.zeros(acts.shape[1:], dtype=np.float64) for e in need}
    counts = {e: 0 for e in need}
    for i0 in range(0, acts.shape[0], args.chunk):
        chunk = np.asarray(acts[i0:i0 + args.chunk], dtype=np.float64)
        lchunk = lab[i0:i0 + args.chunk]
        for e in need:
            m = lchunk == e
            if m.any():
                sums[e] += chunk[m].sum(axis=0); counts[e] += int(m.sum())
    missing = [e for e in need if counts[e] == 0]
    if missing:
        raise SystemExit(f"No rows for labels {missing} in {args.split} split.")
    cen = {e: sums[e] / counts[e] for e in need}
    if not neutral_in_labels:
        npy = ad / "neutral.npy"
        if not npy.exists():
            raise SystemExit(f"No 'neutral' rows in {args.split} labels and no {npy}; "
                             "cannot build a neutral centroid.")
        neu = np.load(npy, mmap_mode="r")            # (n, L, H)
        if neu.shape[1] != len(layers):
            raise SystemExit(f"{npy} has {neu.shape[1]} layers but vectors have {len(layers)}.")
        cen["neutral"] = np.asarray(neu, dtype=np.float64).mean(axis=0)
        counts["neutral"] = int(neu.shape[0])
        need = need + ["neutral"]
        print(f"[{args.language}] neutral centroid from {npy.name} ({counts['neutral']} rows)")

    # Also persist the per-layer centroids themselves (tiny: |need|×L×H float32),
    # so rho can later be computed along ANY injected direction (e.g. per-layer
    # procrustes-aligned cross directions), not just the same-language axis.
    cen_path = instruments_dir(args.language, tag) / "centroids_by_layer.npz"
    np.savez_compressed(cen_path,
                        classes=np.array(need),
                        centroids=np.stack([cen[e] for e in need]).astype(np.float32),
                        layers=np.array(layers))
    print(f"[{args.language}] per-layer centroids -> {cen_path}")

    out = {"language": args.language, "model": tag, "split": args.split,
           "definition": "rho_e(l) = (c_e(l)·v_hat_e(l)) / ||c_e(l)||; "
                         "rho_neutral_e(l) = (c_neutral(l)·v_hat_e(l)) / ||c_neutral(l)||",
           "emotions": {}}
    for e in emotions:
        rho, rho_n = {}, {}
        for li, l in enumerate(layers):
            v = vbl[e][l].astype(np.float64); v /= (np.linalg.norm(v) + 1e-8)
            ce, cn = cen[e][li], cen["neutral"][li]
            rho[str(l)] = float((ce @ v) / (np.linalg.norm(ce) + 1e-8))
            rho_n[str(l)] = float((cn @ v) / (np.linalg.norm(cn) + 1e-8))
        out["emotions"][e] = {"rho": rho, "rho_neutral": rho_n, "n_rows": counts[e]}

    outp = instruments_dir(args.language, tag) / "setpoints_by_layer.json"
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{args.language}] setpoints -> {outp}")
    for e in emotions:
        r = out["emotions"][e]
        # summary print over the last ~8 stored layers (model-agnostic; was a
        # hardcoded gemma-12b band 33-40 that crashed on 40-layer models)
        avail = sorted(int(k) for k in r["rho"])
        show = avail[-8:]
        band = [f"{l}:{r['rho'][str(l)]:+.3f}(n{r['rho_neutral'][str(l)]:+.3f})" for l in show]
        print(f"  {e:>7} rho(rho_neutral) @{show[0]}-{show[-1]}: " + " ".join(band))


if __name__ == "__main__":
    main()
