#!/usr/bin/env python
"""Adaptive parallel runner for scripts/10_probe_emotion_crosslingual.py.

Splits one (family, scale, variant) cross-language probing job into
(train_language x center) pieces, runs them concurrently up to the host's CPU
budget, then concatenates the per-piece aggregate CSVs into the standard
probing outputs.

Why this is safe to parallelise:
  * The probe script's per-condition artifacts (probes/, preprocessors/,
    predictions/, confusion_matrices/) are already stamped with train_language
    and center in their filenames, so pieces never collide there.
  * Only the four aggregate files collide. Each piece writes them under a
    distinct --run_tag; this runner concatenates them at the end. No retraining
    and no --reuse_probes merge pass is needed.

Why it scales by CPU, not RAM:
  scripts/10 loads activations with np.load(mmap_mode="r"), so process RSS
  stays small (a few GB) regardless of corpus size. The ~100 GB of activations
  live in the reclaimable OS page cache, never in committed heap, so there is
  no OOM risk and the job is CPU-bound. The runner therefore launches as many
  pieces concurrently as there are cores.

Examples:
  # plan only, no execution
  python scripts/run_probe_parallel.py --scale large --variant instruct --dry_run

  # full run (Ministral 3 14B), all cores
  python scripts/run_probe_parallel.py --family ministral --scale large --variant instruct
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.common import (
    SUPPORTED_LANGUAGES,
    get_model_families,
    resolve_model_id,
    short_model_tag,
)

ROOT = Path(__file__).resolve().parent.parent
PROBE_SCRIPT = "scripts/10_probe_emotion_crosslingual.py"
DEFAULT_LANGS = "en,zh,ko,ja,fr,de,pt,es,ar,it,nl,sw,yo,ps"

# Reference: ~21 min per (train-lang x center) piece for Ministral-3-14B
# (40 layers, 1 feature_norm, 13 test langs at the time) on a 32-core host, measured
# 2026-05. Smaller models / faster CPUs are quicker — pass --minutes-per-piece
# to recalibrate for a different model or host.
REF_MINUTES_PER_PIECE = 21.0

# Aggregate outputs of scripts/10 that carry --run_tag and must be concatenated.
AGG_CSVS = ("results_layerwise", "results_best_by_train_test", "per_emotion_metrics")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", default="ministral", choices=get_model_families())
    p.add_argument("--scale", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--languages", default=DEFAULT_LANGS,
                   help="Comma-separated languages; used as both train and test set.")
    p.add_argument("--feature_norm", default="standardize",
                   help="Passed through to scripts/10 (comma-separated allowed).")
    p.add_argument("--center", default="none,language_mean",
                   help="Comma-separated centers; the runner makes one piece per center.")
    p.add_argument("--emotions", default="core20")
    p.add_argument("--layers", default="all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outputs_dir", default="outputs")
    p.add_argument("--max_procs", type=int, default=None,
                   help="Max concurrent pieces. Default: CPU core count.")
    p.add_argument("--minutes_per_piece", type=float, default=REF_MINUTES_PER_PIECE,
                   help="Per-piece wall-time estimate used only for the printed plan.")
    p.add_argument("--dry_run", action="store_true", help="Print the plan and exit.")
    return p.parse_args(argv)


def host_cpu_count() -> int:
    return os.cpu_count() or 1


def host_mem_available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    except (OSError, ValueError):
        pass
    return float("nan")


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def resolve_outputs_dir(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def check_activations(outputs_dir: Path, langs: list[str], model_tag: str) -> tuple[list[str], float]:
    """Return (missing language-split labels, total activation GB on disk)."""
    missing: list[str] = []
    total_bytes = 0
    for lang in langs:
        base = outputs_dir / lang / "activations" / model_tag
        for split in ("train", "valid"):
            f = base / f"activations.{split}.npy"
            if f.exists():
                total_bytes += f.stat().st_size
            else:
                missing.append(f"{lang}/{split}")
    return missing, total_bytes / (1024 ** 3)


def piece_command(args: argparse.Namespace, lang: str, center: str, tag: str) -> list[str]:
    return [
        sys.executable, PROBE_SCRIPT,
        "--family", args.family, "--scale", args.scale, "--variant", args.variant,
        "--languages", args.languages,
        "--mode", "custom",
        "--train_languages", lang,
        "--test_languages", args.languages,
        "--feature_norm", args.feature_norm,
        "--center", center,
        "--emotions", args.emotions,
        "--layers", args.layers,
        "--seed", str(args.seed),
        "--outputs_dir", args.outputs_dir,
        "--save_probes", "--overwrite",
        "--run_tag", tag,
    ]


def run_pool(pieces: list[dict], args: argparse.Namespace, n_procs: int, log_dir: Path) -> dict[str, int]:
    """Launch pieces, at most n_procs at a time. Return {tag: returncode}."""
    log_dir.mkdir(parents=True, exist_ok=True)
    pending = list(pieces)
    running: dict[subprocess.Popen, tuple[dict, object]] = {}
    returncodes: dict[str, int] = {}
    total = len(pieces)

    while pending or running:
        while pending and len(running) < n_procs:
            piece = pending.pop(0)
            log_fh = open(log_dir / f"{piece['tag']}.log", "w", encoding="utf-8")
            proc = subprocess.Popen(
                piece_command(args, piece["lang"], piece["center"], piece["tag"]),
                stdout=log_fh, stderr=subprocess.STDOUT, cwd=str(ROOT),
            )
            running[proc] = (piece, log_fh)
            print(f"  launched {piece['tag']:24s}  ({len(running)} running, "
                  f"{len(returncodes)}/{total} done)", flush=True)
        time.sleep(3)
        for proc in [p for p in running if p.poll() is not None]:
            piece, log_fh = running.pop(proc)
            log_fh.close()
            rc = proc.returncode
            returncodes[piece["tag"]] = rc
            mark = "OK  " if rc == 0 else f"FAIL rc={rc}"
            print(f"  [{mark}] {piece['tag']:24s}  ({len(returncodes)}/{total} done)", flush=True)
    return returncodes


def merge_outputs(probing_dir: Path, pieces: list[dict]) -> dict[str, int]:
    """Concatenate per-piece tagged CSVs into the standard probing outputs.

    Returns {stem: row_count}. Deletes the per-piece tagged files on success.
    """
    row_counts: dict[str, int] = {}
    for stem in AGG_CSVS:
        parts = [probing_dir / f"{stem}.{p['tag']}.csv" for p in pieces]
        missing = [p for p in parts if not p.exists()]
        if missing:
            raise SystemExit(f"Cannot merge: missing piece outputs: {missing}")
        merged = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        merged.to_csv(probing_dir / f"{stem}.csv", index=False)
        row_counts[stem] = len(merged)
        for p in parts:
            p.unlink()
    return row_counts


def write_run_config(probing_dir: Path, pieces: list[dict], args: argparse.Namespace,
                     n_procs: int, elapsed_s: float) -> None:
    piece_configs = []
    for p in pieces:
        rc_path = probing_dir / f"run_config.{p['tag']}.json"
        if rc_path.exists():
            try:
                piece_configs.append(json.loads(rc_path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                pass
    sample = piece_configs[0] if piece_configs else {}
    combined = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "runner": "scripts/run_probe_parallel.py",
        "family": args.family, "scale": args.scale, "variant": args.variant,
        "model_tag": sample.get("model_tag"),
        "languages": parse_csv(args.languages),
        "centers": parse_csv(args.center),
        "feature_norm": args.feature_norm,
        "emotions": args.emotions,
        "layers": args.layers,
        "n_pieces": len(pieces),
        "max_procs": n_procs,
        "elapsed_seconds": round(elapsed_s, 1),
        "host": {"cpu_count": host_cpu_count(), "mem_available_gb": round(host_mem_available_gb(), 1)},
        "piece_tags": [p["tag"] for p in pieces],
        "sklearn_version": sample.get("sklearn_version"),
        "numpy_version": sample.get("numpy_version"),
        "pandas_version": sample.get("pandas_version"),
    }
    (probing_dir / "run_config.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    for p in pieces:
        rc_path = probing_dir / f"run_config.{p['tag']}.json"
        if rc_path.exists():
            rc_path.unlink()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    langs = parse_csv(args.languages)
    centers = parse_csv(args.center)
    unknown = [l for l in langs if l not in SUPPORTED_LANGUAGES]
    if unknown:
        raise SystemExit(f"Unsupported language(s): {unknown}")
    if not centers:
        raise SystemExit("--center must list at least one center.")

    model_tag = short_model_tag(resolve_model_id(args.scale, args.variant, args.family)["hf_id"])
    outputs_dir = resolve_outputs_dir(args.outputs_dir)
    probing_dir = outputs_dir / "cross_language" / model_tag / "probing"

    missing, total_gb = check_activations(outputs_dir, langs, model_tag)
    if missing:
        raise SystemExit(
            f"Missing activations for {model_tag} ({len(missing)}): {missing[:6]}"
            f"{' ...' if len(missing) > 6 else ''}\nRun scripts/02_extract_activations.py first."
        )

    pieces = [
        {"lang": lang, "center": center, "tag": f"{lang}__{center}"}
        for lang in langs for center in centers
    ]
    cores = host_cpu_count()
    n_procs = max(1, min(args.max_procs or cores, len(pieces)))
    waves = math.ceil(len(pieces) / n_procs)
    est_min = waves * args.minutes_per_piece

    print("=" * 68)
    print(f"Parallel probing runner — {args.family}/{args.scale}/{args.variant}  [{model_tag}]")
    print("=" * 68)
    print(f"  languages      : {len(langs)} ({args.languages})")
    print(f"  centers        : {centers}")
    print(f"  feature_norm   : {args.feature_norm}   layers: {args.layers}")
    print(f"  pieces         : {len(pieces)}  (train_language x center)")
    print(f"  host           : {cores} cores, {host_mem_available_gb():.0f} GB RAM available")
    print(f"  concurrency    : {n_procs} pieces at once  ->  {waves} wave(s)")
    print(f"  activations    : {total_gb:.0f} GB on disk (memory-mapped, reclaimable "
          f"page cache — not committed RAM)")
    print(f"  est. wall time : ~{est_min/60:.1f} h  ({args.minutes_per_piece:.0f} min/piece "
          f"x {waves} wave(s); reference figure, recalibrate per model/host)")
    print(f"  output         : {probing_dir}")
    print("=" * 68)

    if args.dry_run:
        print("dry-run: no pieces launched.")
        return 0

    probing_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    returncodes = run_pool(pieces, args, n_procs, probing_dir / "_runner_logs")
    elapsed = time.time() - t0

    failed = sorted(tag for tag, rc in returncodes.items() if rc != 0)
    if failed:
        print(f"\n{len(failed)} piece(s) FAILED: {failed}")
        print(f"Logs: {probing_dir / '_runner_logs'}/  — fix and re-run; not merging.")
        return 1

    print(f"\nAll {len(pieces)} pieces OK in {elapsed/3600:.2f} h. Merging aggregate CSVs...")
    row_counts = merge_outputs(probing_dir, pieces)
    write_run_config(probing_dir, pieces, args, n_procs, elapsed)

    print("Merged:")
    for stem, n in row_counts.items():
        print(f"  {stem}.csv  ({n} rows)")
    print(f"Done. Probing outputs ready under {probing_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
