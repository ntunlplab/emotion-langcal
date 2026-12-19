#!/usr/bin/env python3
"""C1 step 4: summarize analyze_brighter.py outputs into REPORT.md.

    python scripts/c1_brighter/report_brighter.py --suffix skip1      # analysis/brighter_c1/skip1/
    python scripts/c1_brighter/report_brighter.py --suffix ""         # first-token-included run
"""
import argparse
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
M = ["Ministral-3-14B-Instruct-2512-BF16", "Qwen3-8B", "Qwen2.5-7B-Instruct", "gemma-4-E4B-it"]
P = {"Ministral-3-14B-Instruct-2512-BF16": "Ministral-3 14B", "Qwen3-8B": "Qwen-3 8B",
     "Qwen2.5-7B-Instruct": "Qwen-2.5 7B", "gemma-4-E4B-it": "Gemma-4 E4B"}
LANGS = ["en", "zh", "de", "es", "pt", "sw", "yo"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="skip1")
    a = ap.parse_args()
    O = os.path.join(ROOT, "analysis", "brighter_c1", a.suffix) if a.suffix else os.path.join(ROOT, "analysis", "brighter_c1")
    S = pd.concat([pd.read_csv(f"{O}/summary_{m}.csv") for m in M])
    C = pd.concat([pd.read_csv(f"{O}/ceilings_{m}.csv") for m in M])
    S.to_csv(f"{O}/summary.csv", index=False); C.to_csv(f"{O}/ceilings.csv", index=False)
    L = [f"# C1: synthetic-trained read-outs on human-written BRIGHTER ({a.suffix or 'skip0'} pooling)", "",
         "4 steering models x 7 languages. Medians over pairs (within: 7 pairs t = s; cross: 91 pairs t != s), "
         "each pair the median over layers at relative depth 0.2-0.8. Columns: direct / LangCal (mean of the test "
         "language's BRIGHTER texts) / LangCal-synth (mean of its synthetic narratives). Chance: AUROC 0.5, "
         "macro-F1 and balanced accuracy 0.25.", ""]
    for ro in ("probe", "vector"):
        L += [f"## {ro} read-out", "", "| model | pairs | AUROC | macro-F1 | bal. acc | F1 up with LangCal | AUROC up |",
              "|---|---|---|---|---|---|---|"]
        for m in M:
            for _, r in S[S.model == m].iterrows():
                f = lambda met: " / ".join(f"{r[f'{ro}_{v}_{met}']:.3f}" for v in ("direct", "langcal", "langcal_synth"))
                L.append(f"| {P[m]} | {r.pairs} | {f('auroc')} | {f('f1')} | {f('bacc')} | "
                         f"{int(r[f'{ro}_f1_improved'])}/{int(r.n)} | {int(r[f'{ro}_auroc_improved'])}/{int(r.n)} |")
        L.append("")
    L += ["## Ceiling: probe trained on BRIGHTER itself (5-fold CV, single-label rows, middle layer), macro-F1", "",
          "| model | " + " | ".join(LANGS) + " | median |", "|---|" + "---|" * 8]
    for m in M:
        c = C[C.model == m].set_index("lang")
        L.append(f"| {P[m]} | " + " | ".join(f"{c.loc[l, 'ceiling_f1']:.2f}" for l in LANGS) + f" | {c.ceiling_f1.median():.2f} |")
    L += ["", "## Cross-language probe macro-F1 by test language (median over 13 training languages): direct -> LangCal", "",
          "| model | " + " | ".join(LANGS) + " |", "|---|" + "---|" * 7]
    for m in M:
        p = pd.read_csv(f"{O}/{m}_pairs.csv"); x = p[p.train != p.test]
        L.append(f"| {P[m]} | " + " | ".join(
            f"{x[x.test == l].probe_direct_f1.median():.2f}→{x[x.test == l].probe_langcal_f1.median():.2f}" for l in LANGS) + " |")
    no = [f"{O}/norm_outliers_{m}.csv" for m in M if os.path.exists(f"{O}/norm_outliers_{m}.csv")]
    if no:
        N = pd.concat([pd.read_csv(f) for f in no])
        L += ["", "## Rows with pooled norm > 5x the median (middle layer)", "",
              "| model | " + " | ".join(LANGS) + " |", "|---|" + "---|" * 7]
        for m in M:
            n = N[N.model == m].set_index("lang")
            if len(n):
                L.append(f"| {P[m]} | " + " | ".join(f"{int(n.loc[l, 'over_5x_median_norm'])}" for l in LANGS) + " |")
    open(f"{O}/REPORT.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
