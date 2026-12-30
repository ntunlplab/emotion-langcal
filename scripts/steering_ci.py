#!/usr/bin/env python3
"""Paper Table 26 (`tab:steering-ci`, Appendix I): paired differences in steering hit rate over each
model's gated targets, with 95% bootstrap intervals.

A row is a hit when the judge's dominant emotion is the steered one (an unparsed verdict
is a miss). Comparisons are paired by language, prompt, and emotion; the difference is
averaged within each language and then over languages, and the interval is the 2.5 / 97.5
percentile of 2000 bootstrap draws over prompts within each language (the four emotions
steered from one prompt are resampled together), as in
scripts/cpu_followups/a345_steering_analyses.py.

    python scripts/steering_ci.py
Writes analysis/steering_ci.csv and analysis/steering_ci.md.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "cpu_followups"))
import steering_tables as T  # noqa: E402
import a345_steering_analyses as A  # noqa: E402

ALPHA = {"Raw": 0.1, "Rotated": 0.1, "LangCal": 0.1, "AdaCal": 2.0}
NAME = {"Raw": "Raw", "Rotated": "Rotated", "LangCal": "LangCal", "AdaCal": "Closed loop"}
ARM_PAIRS = [("LangCal", "Raw"), ("LangCal", "Rotated"), ("Rotated", "Raw"), ("AdaCal", "LangCal")]
CROSS_SAME = ["Raw", "Rotated", "AdaCal", "LangCal"]


def main():
    rows = []
    for tag in A.MODELS:
        t = T.build(tag, set(), 0.5)
        runs, _ = T.find_runs(os.path.join(ROOT, "analysis", tag))
        H = {}
        for arm, alpha in ALPHA.items():
            for cond in ("cross", "same"):
                H[arm, cond] = {L: A.hit_matrix(A.judged(runs[arm][L]), cond, alpha) for L in t["langs"]}
        n = sum(len(H["LangCal", "cross"][L]) * 4 for L in t["langs"])
        for a, b in ARM_PAIRS:
            obs, lo, hi = A.boot_diff(H[a, "cross"], H[b, "cross"])
            rows.append({"model": T.PRETTY[tag], "n_paired": n, "comparison": f"{NAME[a]} - {NAME[b]} (cross)",
                         "diff": obs, "lo": lo, "hi": hi})
        for arm in CROSS_SAME:
            obs, lo, hi = A.boot_diff(H[arm, "cross"], H[arm, "same"])
            rows.append({"model": T.PRETTY[tag], "n_paired": n, "comparison": f"{NAME[arm]}: cross - same",
                         "diff": obs, "lo": lo, "hi": hi})
    df = pd.DataFrame(rows)
    out = os.path.join(ROOT, "analysis")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "steering_ci.csv"), index=False)
    wide = df.assign(cell=df.apply(lambda r: f"{r['diff']:+.3f} [{r['lo']:.3f}, {r['hi']:.3f}]", axis=1)) \
             .pivot(index="comparison", columns="model", values="cell")
    wide = wide.loc[[c for c in dict.fromkeys(df.comparison)]]
    open(os.path.join(out, "steering_ci.md"), "w").write(wide.to_string() + "\n")
    print(df.groupby("model")["n_paired"].first().to_string())
    print(wide.to_string())


if __name__ == "__main__":
    main()
