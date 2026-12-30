#!/usr/bin/env python
"""Subword fertility on FLORES-200 parallel text, per reader tokenizer.

Replaces the coarser per-story token-count proxy used by
16_source_proxy_analysis.py with a fertility measure computed on
semantically parallel sentences (FLORES-200 devtest, 1012 sentences per
language), so cross-language token-count differences reflect tokenizer
segmentation rather than stimulus length.

Two measures per (reader, language):
  - mean_tokens_per_sentence and its ratio to English (rel_fertility_vs_en);
    parallel content makes this well-defined for zh/ja where "words" are not
    whitespace-delimited.
  - tokens_per_word (classic fertility) for whitespace-segmented languages;
    NaN for zh/ja.

CPU-only: loads tokenizers, never model weights.

Usage:
  python scripts/16b_flores_fertility.py \
    --flores_dir data/flores200_dataset/devtest \
    --out_dir analysis/cross_language/_fertility --overwrite
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

FLORES_CODES = {
    "en": "eng_Latn",
    # Simplified script, as in the paper's Table 22, although the zh stimuli are Traditional
    # Chinese; zho_Hant raises zh fertility (Qwen 1.00 -> 1.15, Ministral 1.40 -> 1.47) and
    # moves Qwen-2.5 7B's Mantel p without Yoruba from 0.04 to 0.06.
    "zh": "zho_Hans",
    "ko": "kor_Hang",
    "ja": "jpn_Jpan",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "pt": "por_Latn",
    "es": "spa_Latn",
    "ar": "arb_Arab",
    "it": "ita_Latn",
    "nl": "nld_Latn",
    "sw": "swh_Latn",
    "yo": "yor_Latn",
    "ps": "pbt_Arab",
}

# Languages where whitespace does not delimit words; tokens_per_word is
# reported as NaN for these.
NON_WHITESPACE_LANGS = {"zh", "ja"}

DEFAULT_READERS = {
    "Ministral-3-8B-Instruct-2512-BF16": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    "Ministral-3-14B-Instruct-2512-BF16": "mistralai/Ministral-3-14B-Instruct-2512-BF16",
    "Qwen2.5-3B-Instruct": "Qwen/Qwen2.5-3B-Instruct",
    "Qwen2.5-7B-Instruct": "Qwen/Qwen2.5-7B-Instruct",
    "Qwen3-0.6B": "Qwen/Qwen3-0.6B",
    "Qwen3-1.7B": "Qwen/Qwen3-1.7B",
    "Qwen3-4B": "Qwen/Qwen3-4B",
    "Qwen3-8B": "Qwen/Qwen3-8B",
    "gemma-4-E2B-it": "google/gemma-4-E2B-it",
    "gemma-4-E4B-it": "google/gemma-4-E4B-it",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flores_dir", default="data/flores200_dataset/devtest")
    p.add_argument("--languages", default=",".join(FLORES_CODES))
    p.add_argument(
        "--readers",
        default=None,
        help="Comma-separated tag=path pairs; defaults to the paper's ten readers.",
    )
    p.add_argument("--out_dir", default="analysis/cross_language/_fertility")
    p.add_argument("--token_batch_size", type=int, default=256)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_tokenizer(path: str):
    try:
        return AutoTokenizer.from_pretrained(path, trust_remote_code=True, fix_mistral_regex=True)
    except TypeError:
        return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def read_flores(flores_dir: Path, lang: str) -> list[str]:
    path = flores_dir / f"{FLORES_CODES[lang]}.devtest"
    if not path.exists():
        raise FileNotFoundError(path)
    sentences = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    sentences = [s for s in sentences if s]
    return sentences


def token_counts(tokenizer, texts: list[str], batch_size: int) -> np.ndarray:
    counts: list[int] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(batch, add_special_tokens=False, padding=False, truncation=False)
        counts.extend(len(ids) for ids in encoded["input_ids"])
    return np.asarray(counts, dtype=np.float64)


def markdown_table(df: pd.DataFrame, float_digits: int = 3) -> str:
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for col in headers:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                vals.append("NA" if math.isnan(float(value)) else f"{float(value):.{float_digits}f}")
            else:
                vals.append(str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    flores_dir = Path(args.flores_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "fertility_by_reader.csv"
    if out_csv.exists() and not args.overwrite:
        raise FileExistsError(f"{out_csv} exists; pass --overwrite.")

    languages = [lang.strip() for lang in args.languages.split(",") if lang.strip()]
    unknown = [lang for lang in languages if lang not in FLORES_CODES]
    if unknown:
        raise ValueError(f"No FLORES-200 code mapping for: {unknown}")
    if "en" not in languages:
        raise ValueError("English must be included as the rel_fertility reference.")

    if args.readers:
        readers = dict(pair.split("=", 1) for pair in args.readers.split(","))
    else:
        readers = DEFAULT_READERS

    sentences = {lang: read_flores(flores_dir, lang) for lang in languages}
    n_ref = len(sentences["en"])
    for lang, sents in sentences.items():
        if len(sents) != n_ref:
            raise ValueError(f"{lang}: {len(sents)} sentences, expected {n_ref} (parallel corpus).")
    words = {
        lang: np.asarray([len(s.split()) for s in sentences[lang]], dtype=np.float64)
        for lang in languages
    }

    rows = []
    for tag, path in readers.items():
        tokenizer = load_tokenizer(path)
        en_mean = None
        per_lang = {}
        for lang in languages:
            counts = token_counts(tokenizer, sentences[lang], args.token_batch_size)
            per_lang[lang] = counts
            if lang == "en":
                en_mean = counts.mean()
        for lang in languages:
            counts = per_lang[lang]
            tokens_per_word = (
                float(counts.sum() / words[lang].sum())
                if lang not in NON_WHITESPACE_LANGS
                else float("nan")
            )
            rows.append(
                {
                    "model_tag": tag,
                    "language": lang,
                    "flores_code": FLORES_CODES[lang],
                    "n_sentences": len(counts),
                    "mean_tokens_per_sentence": float(counts.mean()),
                    "rel_fertility_vs_en": float(counts.mean() / en_mean),
                    "mean_words_per_sentence": float(words[lang].mean()),
                    "tokens_per_word": tokens_per_word,
                }
            )
        print(f"{tag}: done ({len(languages)} languages)")

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    lines = [
        "# FLORES-200 Subword Fertility By Reader",
        "",
        f"Parallel corpus: FLORES-200 devtest ({n_ref} sentences/language).",
        "rel_fertility_vs_en = mean tokens/sentence relative to English on the same parallel content.",
        "tokens_per_word uses whitespace words; NA for zh/ja.",
        "",
    ]
    for tag in readers:
        part = df[df["model_tag"] == tag][
            ["language", "mean_tokens_per_sentence", "rel_fertility_vs_en", "tokens_per_word"]
        ].sort_values("rel_fertility_vs_en")
        lines += [f"## {tag}", "", markdown_table(part), ""]
    (out_dir / "fertility_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {out_csv}")
    print(f"Wrote {out_dir / 'fertility_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
