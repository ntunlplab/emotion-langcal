#!/usr/bin/env python3
"""Paper-format steering tables (tab-steering-results / tab-steering-appendix) for any model.

Generalises the Ministral-14B aggregation in scripts/ci_report.py section A to every
model with the four follow-up arms under analysis/<model_tag>/:

    Raw      tp_raw_nr_L<TL>_sem200_<lang>             alpha 0.1
    Rotated  tp_proc20_nr_L<TL>_sem200_<lang>          alpha 0.1
    LangCal  ec_raw_nr_L<TL>_sem200_<lang>             alpha 0.1   (centered direction)
    Closed loop  ec_raw_sp_both*gain1_2*_<lang>        gain 2.0    (setpoint controller;
                                                                 internal arm key AdaCal)

Scoring follows ci_report.py so the Ministral numbers reproduce the published table:
a steered generation is a hit when the judge's dominant emotion equals the injected
one (an unparsed verdict counts as a miss); a baseline generation is scored against
each of the four target emotions and averaged; cells are means over the 100 prompts
x 4 emotions. Means and Delta are averaged per language first. The no-intervention
row averages the baseline of the four arms (each arm generated its own baseline).
Fluency and language validity are taken on the cross condition.

Language gate (--gate, default 0.5): a target language enters a model's tables only if
that model's no-intervention generations are judged to be in the requested language at
least that often (pooled over the four arms' baseline rows). Steering is read through
generations, so a language the model does not write at baseline cannot support a causal
comparison. The gate is per model, so different models report different language sets.

    python scripts/steering_tables.py --model Qwen3-8B
    python scripts/steering_tables.py --model all          # every model with steering runs
    python scripts/steering_tables.py --model all --judge gpt-oss-20b   # judged_gpt-oss-20b.jsonl

Writes analysis/<model_tag>/steering_tables[_<judge>]/{tables.md,main_table.tex,appendix_table.tex}
and, for --model all, analysis/_steering_summary[_<judge>].md. Without --judge the
retired gpt-oss-120b verdicts (judged.jsonl) are read.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYSIS = os.path.join(ROOT, "analysis")
LANGS = ["zh", "ko", "ja", "fr", "de", "pt", "es", "ar", "it", "nl", "sw", "ps", "yo"]
EMOTIONS = ["happy", "loving", "angry", "sad"]
# (display name, short name, run-tag regex without the language suffix, alpha)
ARMS = [
    ("Raw", "Raw", r"tp_raw_nr_L\d+_sem200", 0.1),
    ("Rotated", "Rot.", r"tp_proc20_nr_L\d+_sem200", 0.1),
    ("LangCal", "Cent.", r"ec_raw_nr_L\d+_sem200", 0.1),
    ("AdaCal", "Setp.", r"ec_raw_sp_both(_L\d+_\d+_sem200_gain1_2|_gain1_2_L\d+_sem200)", 2.0),
]
# Paper tables list the closed-loop arm (internal name AdaCal) before LangCal, so that
# LangCal, the method the steering section is about, is the last row / column.
TEX_ORDER = ["Raw", "Rotated", "AdaCal", "LangCal"]
TEX_NAME = {"Raw": "Raw", "Rotated": "Rotated", "AdaCal": "Closed loop", "LangCal": r"\textsc{LangCal} (Ours)"}
# Names printed in the markdown output. "AdaCal" is only the internal key of the closed loop.
DISPLAY = {"Raw": "Raw", "Rotated": "Rotated", "LangCal": "LangCal", "AdaCal": "Closed loop"}
PRETTY = {
    "Ministral-3-14B-Instruct-2512-BF16": "Ministral-3 14B",
    "Qwen3-8B": "Qwen-3 8B",
    "Qwen2.5-7B-Instruct": "Qwen-2.5 7B",
    "gemma-4-E4B-it": "Gemma-4 E4B",
    "Qwen2.5-Omni-7B": "Qwen-2.5-Omni 7B",
}


def find_runs(model_dir):
    """-> {arm: {lang: run_dir}}, {arm: run_tag_prefix}"""
    runs, prefixes = defaultdict(dict), {}
    for d in sorted(glob.glob(os.path.join(model_dir, "steering_generation_*"))):
        name = os.path.basename(d)[len("steering_generation_"):]
        for arm, _, pat, _ in ARMS:
            m = re.fullmatch(rf"({pat})_([a-z]{{2}})", name)
            if m and m.group(m.lastindex) in LANGS:
                lang = m.group(m.lastindex)
                if lang in runs[arm]:
                    sys.exit(f"!! two {DISPLAY[arm]} runs for {lang} in {model_dir}:\n"
                             f"   {os.path.basename(runs[arm][lang])}\n   {os.path.basename(d)}\n"
                             f"   Both run-tag spellings are accepted, but only one run per arm and "
                             f"language can enter the tables; move the other directory out of "
                             f"{model_dir}.")
                runs[arm][lang] = d
                prefixes[arm] = m.group(1)
    return runs, prefixes


def read_jsonl(path):
    # split("\n"), not splitlines(): generations can contain U+2028 and friends.
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f.read().split("\n") if l.strip()]


def gen_keys(path):
    return {(r["prompt_idx"], r.get("emotion"), r["condition"], float(r.get("alpha") or 0.0))
            for r in read_jsonl(path)}


JUDGED = "judged.jsonl"


def load_run(run_dir, alpha):
    """Per-language aggregates for one run, or None with a reason if not judged."""
    jp = os.path.join(run_dir, JUDGED)
    # generations.scored.jsonl, or generations.jsonl when only that exists (released dataset)
    gp = os.path.join(run_dir, "generations.scored.jsonl")
    if not os.path.exists(gp):
        gp = os.path.join(run_dir, "generations.jsonl")
    if not os.path.exists(jp):
        return None, f"no {JUDGED}"
    rows = read_jsonl(jp)
    want = len(gen_keys(gp)) if os.path.exists(gp) else None
    # The setpoint arm generates gains 1 and 2 but only gain 2 is reported; the judge
    # covers both, so completeness is checked against all generated keys.
    if want is not None and len(rows) < want:
        return None, f"judged {len(rows)}/{want}"
    steer = defaultdict(lambda: defaultdict(dict))   # cond -> prompt -> emotion -> hit
    base = {}                              # prompt -> [hit per emotion]
    flu, lok, base_lok, base_flu = [], [], [], []
    neg = defaultdict(dict)
    unparsed = 0
    for r in rows:
        je = r.get("j_emotion")
        unparsed += je is None
        if r["condition"] == "baseline":
            base[r["prompt_idx"]] = [1.0 if je == e else 0.0 for e in EMOTIONS]
            if r.get("j_language_ok") is not None:
                base_lok.append(1.0 if r["j_language_ok"] else 0.0)
            if r.get("j_fluency") is not None:
                base_flu.append(float(r["j_fluency"]))
            continue
        if float(r["alpha"]) != alpha:
            continue
        hit = 1.0 if je == r["emotion"] else 0.0
        if r["condition"] == "opposite":
            neg[r["prompt_idx"]][r["emotion"]] = hit
            continue
        steer[r["condition"]][r["prompt_idx"]][r["emotion"]] = hit
        if r["condition"] == "cross":
            if r.get("j_fluency") is not None:
                flu.append(float(r["j_fluency"]))
            if r.get("j_language_ok") is not None:
                lok.append(1.0 if r["j_language_ok"] else 0.0)

    def mat(d):
        ids = sorted(k for k, v in d.items() if len(v) == len(EMOTIONS))
        return np.array([[d[i][e] for e in EMOTIONS] for i in ids], dtype=float)

    out = {c: float(mat(steer[c]).mean()) if steer[c] else None for c in ("same", "cross")}
    out["baseline"] = float(np.mean(list(base.values()))) if base else None
    out["negated"] = float(mat(neg).mean()) if neg else None
    out["fluency"] = float(np.mean(flu)) if flu else None
    out["lang_ok"] = float(np.mean(lok)) if lok else None
    out["base_lang_ok"] = float(np.mean(base_lok)) if base_lok else None
    out["base_fluency"] = float(np.mean(base_flu)) if base_flu else None
    out["unparsed"] = unparsed / len(rows)
    out["n"] = len(rows)
    return out, None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def f2(x, d=2):
    return "--" if x is None else f"{x:.{d}f}"


def pct(x):
    return "--" if x is None else f"{x * 100:.0f}"


def shade(x, vmax):
    """steerhue cell exactly as in the paper: intensity linear in hit rate,
    white text from 52% hue intensity on (steerhue!51 is black, !52 white in the paper)."""
    if x is None:
        return "--"
    k = int(round(100 * x / vmax)) if vmax > 0 else 0
    v = f"{x * 100:.0f}"
    txt = rf"\textcolor{{white}}{{{v}}}" if k >= 52 else v
    return rf"\cellcolor{{steerhue!{k}}}{txt}"


def build(tag, exclude, gate=0.0):
    model_dir = os.path.join(ANALYSIS, tag)
    runs, prefixes = find_runs(model_dir)
    if not runs:
        return None
    data, problems = {}, []
    for arm, _, _, alpha in ARMS:
        for lang in LANGS:
            d = runs.get(arm, {}).get(lang)
            if d is None:
                problems.append(f"{DISPLAY[arm]}/{lang}: no run")
                continue
            res, why = load_run(d, alpha)
            if res is None:
                problems.append(f"{DISPLAY[arm]}/{lang}: {why}")
            else:
                data[(arm, lang)] = res
    # Baseline language validity per language, pooled over whichever arms are judged.
    base_lok = {l: mean([data[(a, l)]["base_lang_ok"] for a, *_ in ARMS if (a, l) in data])
                for l in LANGS}
    gated = {l: v for l, v in base_lok.items() if v is not None and v < gate and l not in exclude}
    langs = [l for l in LANGS if l not in exclude and l not in gated]
    complete = [l for l in langs if all((a, l) in data for a, *_ in ARMS)]
    # Order as the paper does: by the centered (LangCal) cross rate, descending.
    complete.sort(key=lambda l: -(data[("LangCal", l)]["cross"] or 0))
    return dict(tag=tag, data=data, problems=problems, langs=complete, gated=gated, gate=gate,
                base_lok=base_lok, missing=[l for l in langs if l not in complete], prefixes=prefixes)


def gate_sentence(t):
    if not t["gated"]:
        return ""
    items = ", ".join(f"{l} ({v:.2f})" for l, v in sorted(t["gated"].items(), key=lambda x: x[1]))
    return (rf" Languages whose no-intervention generations are in the requested language less than "
            rf"{t['gate']:.0%} of the time are excluded: {items}.").replace("%", r"\%")


def main_table_tex(t):
    langs, data = t["langs"], t["data"]
    vmax = max((data[(a, l)][c] or 0) for a, *_ in ARMS for l in langs for c in ("same", "cross"))
    base = {l: mean([data[(a, l)]["baseline"] for a, *_ in ARMS]) for l in langs}
    base_mean = mean(base.values())
    L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\renewcommand{\arraystretch}{1.15}",
         rf"\begin{{tabular}}{{@{{}}ll *{{{len(langs)}}}{{c}} @{{\hspace{{7pt}}}}cc@{{}}}}",
         r"\toprule",
         "Direction & & " + " & ".join(langs) + r" & Mean & $\Delta$ \\", r"\midrule",
         r"\multicolumn{2}{@{}l}{No intervention} & " + " & ".join(pct(base[l]) for l in langs)
         + f" & {pct(base_mean)} & " + r"\\"]
    best = max(mean([data[(a, l)]["cross"] for l in langs]) for a, *_ in ARMS)
    for arm in TEX_ORDER:
        name = TEX_NAME[arm]
        L.append(r"\midrule")
        for cond in ("same", "cross"):
            vals = [data[(arm, l)][cond] for l in langs]
            m = mean(vals)
            mtxt = pct(m)
            if cond == "cross":
                delta = mean([data[(arm, l)]["cross"] - base[l] for l in langs])
                dtxt = rf"\scriptsize${delta * 100:+.0f}$"
                if abs(m - best) < 1e-12:
                    mtxt, dtxt = rf"\textbf{{{mtxt}}}", rf"\scriptsize$\bm{{{delta * 100:+.0f}}}$"
            else:
                dtxt = ""
            lead = rf"\multirow{{2}}{{*}}{{{name}}}" if cond == "same" else ""
            L.append(f"{lead} & {cond} & " + " & ".join(shade(v, vmax) for v in vals)
                     + f" & {mtxt} & {dtxt} " + r"\\")
    pretty = PRETTY.get(t["tag"], t["tag"])
    L += [r"\bottomrule", r"\end{tabular}",
          rf"\caption{{Generation-level steering results for {pretty}, hit rate in percent (\%), "
          r"with target languages ordered by the centered direction. \emph{Same} injects the target "
          r"language's own direction and \emph{cross} the English one, and the first row is the "
          r"no-intervention rate averaged over the four controllers. $\Delta$ is the mean cross rate "
          r"minus that baseline. Shading is linear in the hit rate on one scale shared by all eight "
          r"steering rows, with the largest cell at full saturation, and carries no significance claim."
          + gate_sentence(t) + "}",
          rf"\label{{tab-steering-results-{t['tag']}}}", r"\end{table*}"]
    return "\n".join(L)


def appendix_tex(t):
    langs, data = t["langs"], t["data"]
    neg_arms = ["Raw", "Rotated", "LangCal"]
    all_arms = TEX_ORDER
    short = {a: s for a, s, *_ in ARMS}
    short["AdaCal"] = "Closed loop"
    L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\renewcommand{\arraystretch}{1.1}", r"\begin{tabular}{@{}l rrrr rrrrr rrrrr@{}}", r"\toprule",
         r" & \multicolumn{4}{c}{Negated direction} & \multicolumn{5}{c}{Fluency (1 to 5)} & "
         r"\multicolumn{5}{c}{Language validity} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-10}\cmidrule(lr){11-15}",
         "Target & " + " & ".join(["None"] + [short[a] for a in neg_arms]
                                  + (["None"] + [short[a] for a in all_arms]) * 2) + r" \\", r"\midrule"]

    # "None" = the no-intervention condition, pooled over the four arms' baseline runs
    # (each arm generated its own). Under "Negated" it is the no-intervention hit rate
    # of the main table, the level a negated direction should push below.
    def none(l, k):
        return mean([data[(a, l)][k] for a in all_arms])

    def row(label, get, get_none):
        cells = [f2(get_none("baseline"))] + [f2(get(a, "negated")) for a in neg_arms]
        cells += [f2(get_none("base_fluency"))] + [f2(get(a, "fluency")) for a in all_arms]
        cells += [f2(get_none("base_lang_ok"))] + [f2(get(a, "lang_ok")) for a in all_arms]
        return f"{label:<4}& " + " & ".join(cells) + r" \\"

    for l in langs:
        L.append(row(l, lambda a, k, l=l: data[(a, l)][k], lambda k, l=l: none(l, k)))
    L.append(r"\midrule")
    L.append(row("Mean", lambda a, k: mean([data[(a, l)][k] for l in langs]),
                 lambda k: mean([none(l, k) for l in langs])))
    pretty = PRETTY.get(t["tag"], t["tag"])
    L += [r"\bottomrule", r"\end{tabular}",
          rf"\caption{{{pretty}: per-language conditions omitted from the main steering table, "
          r"ordered as there. The negated direction injects $-\hat v_e$ estimated in English and is "
          r"not defined for the closed loop. Fluency is the judge rating from one to five and language "
          r"validity is the share of cross-condition generations written in the requested language. "
          r"\emph{None} is the no-intervention condition, pooled over the four controllers' baseline "
          r"runs. Under \emph{Negated direction} it is the no-intervention hit rate of the main table, "
          r"each continuation scored against the four target emotions."
          + gate_sentence(t) + "}",
          rf"\label{{tab-steering-appendix-{t['tag']}}}", r"\end{table*}"]
    return "\n".join(L)


def markdown(t):
    langs, data = t["langs"], t["data"]
    base = {l: mean([data[(a, l)]["baseline"] for a, *_ in ARMS]) for l in langs}
    out = [f"## {PRETTY.get(t['tag'], t['tag'])} (`{t['tag']}`, {JUDGED})", ""]
    out.append("Run tags: " + ", ".join(f"{DISPLAY[a]}=`{t['prefixes'].get(a, '?')}`" for a, *_ in ARMS))
    out.append(f"Languages in means ({len(langs)}): {' '.join(langs)}")
    out.append(f"Baseline language validity (gate {t['gate']:.2f}): "
               + ", ".join(f"{l} {v:.2f}" for l, v in t["base_lok"].items() if v is not None))
    if t["gated"]:
        out.append(f"**Gated out:** " + ", ".join(f"{l} ({v:.2f})" for l, v in t["gated"].items()))
    if t["missing"]:
        out.append(f"**Not complete (left out of every arm):** {' '.join(t['missing'])}")
    if t["problems"]:
        out.append("Problems: " + "; ".join(t["problems"]))
    out += ["", "Hit rate (%) -- same / cross per language, Mean, Delta = cross - no-intervention", "",
            "| Direction | cond | " + " | ".join(langs) + " | Mean | Δ |",
            "|---|---|" + "---|" * (len(langs) + 2),
            "| No intervention | | " + " | ".join(pct(base[l]) for l in langs)
            + f" | {pct(mean(base.values()))} | |"]
    for arm, *_ in ARMS:
        for cond in ("same", "cross"):
            vals = [data[(arm, l)][cond] for l in langs]
            d = ""
            if cond == "cross":
                d = f"{mean([data[(arm, l)]['cross'] - base[l] for l in langs]) * 100:+.1f}"
            out.append(f"| {DISPLAY[arm] if cond == 'same' else ''} | {cond} | "
                       + " | ".join(pct(v) for v in vals) + f" | {mean(vals) * 100:.1f} | {d} |")
    out += ["", "| Arm | negated | fluency (cross) | lang_ok (cross) | judge unparsed |",
            "|---|---|---|---|---|"]
    for arm, *_ in ARMS:
        g = lambda k: mean([data[(arm, l)][k] for l in langs])
        out.append(f"| {DISPLAY[arm]} | {f2(g('negated'), 3)} | {f2(g('fluency'))} | {f2(g('lang_ok'))} | "
                   f"{g('unparsed') * 100:.2f}% |")
    for lg in t["gated"]:
        out += ["", f"{lg} (gated out, baseline language validity {t['gated'][lg]:.2f}):", "",
                "| Arm | base | same | cross | lang_ok (cross) | fluency (cross) |", "|---|---|---|---|---|---|"]
        for arm, *_ in ARMS:
            r = data.get((arm, lg))
            if r:
                out.append(f"| {DISPLAY[arm]} | {pct(r['baseline'])} | {pct(r['same'])} | {pct(r['cross'])} | "
                           f"{f2(r['lang_ok'])} | {f2(r['fluency'])} |")
    return "\n".join(out)


def summary_tex(ts):
    """Cross-model summary: per model, mean same/cross hit and Delta per arm, plus the
    languages that passed the gate."""
    L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\renewcommand{\arraystretch}{1.1}", r"\begin{tabular}{@{}l c l c cccc@{}}", r"\toprule",
         r"Model & Targets & & No int. & Raw & Rotated & \textsc{LangCal} & Closed loop \\", r"\midrule"]
    for i, t in enumerate(ts):
        langs, data = t["langs"], t["data"]
        base = {l: mean([data[(a, l)]["baseline"] for a, *_ in ARMS]) for l in langs}
        bm = mean(base.values())
        pretty = PRETTY.get(t["tag"], t["tag"])
        for cond in ("same", "cross", "delta"):
            if cond == "delta":
                cells = [f"{mean([data[(a, l)]['cross'] - base[l] for l in langs]) * 100:+.0f}" for a, *_ in ARMS]
                lab, b = r"$\Delta$", ""
            else:
                cells = [pct(mean([data[(a, l)][cond] for l in langs])) for a, *_ in ARMS]
                lab, b = cond, (pct(bm) if cond == "same" else "")
            lead = (rf"\multirow{{3}}{{*}}{{{pretty}}} & \multirow{{3}}{{*}}{{{len(langs)}}}"
                    if cond == "same" else " & ")
            L.append(f"{lead} & {lab} & {b} & " + " & ".join(cells) + r" \\")
        if i < len(ts) - 1:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="model tag under analysis/, or 'all'")
    ap.add_argument("--exclude", default="", help="languages always left out (on top of the gate)")
    ap.add_argument("--gate", type=float, default=0.5,
                    help="minimum no-intervention language validity for a target to be reported")
    ap.add_argument("--judge", default=None,
                    help="judge slug: read judged_<slug>.jsonl instead of judged.jsonl (gpt-oss-120b)")
    args = ap.parse_args()
    global JUDGED
    if args.judge:
        JUDGED = f"judged_{args.judge}.jsonl"
    suffix = f"_{args.judge}" if args.judge else ""
    exclude = {x for x in args.exclude.split(",") if x}

    tags = ([os.path.basename(os.path.dirname(p)) for p in
             sorted(glob.glob(os.path.join(ANALYSIS, "*", "steering_generation_*_sem200_zh")))]
            if args.model == "all" else [args.model])
    tags = list(dict.fromkeys(tags))
    # Paper order: models listed in PRETTY first, in that order, then anything else.
    tags.sort(key=lambda t: list(PRETTY).index(t) if t in PRETTY else len(PRETTY))
    summary, built = [], []
    for tag in tags:
        t = build(tag, exclude, args.gate)
        if t is None:
            print(f"!! no steering runs under analysis/{tag}", file=sys.stderr)
            continue
        if not t["langs"]:
            print(f"!! {tag}: no language complete in all four arms; problems: {t['problems']}",
                  file=sys.stderr)
            continue
        md = markdown(t)
        built.append(t)
        outdir = os.path.join(ANALYSIS, tag, "steering_tables" + suffix)
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, "tables.md"), "w") as f:
            f.write(md + "\n")
        with open(os.path.join(outdir, "main_table.tex"), "w") as f:
            f.write(main_table_tex(t) + "\n")
        with open(os.path.join(outdir, "appendix_table.tex"), "w") as f:
            f.write(appendix_tex(t) + "\n")
        print(md + "\n")
        print(f"-> {os.path.relpath(outdir, ROOT)}/{{tables.md,main_table.tex,appendix_table.tex}}\n")
        summary.append(md)
    if args.model == "all" and summary:
        with open(os.path.join(ANALYSIS, f"_steering_summary{suffix}.md"), "w") as f:
            f.write(f"# Steering tables, all models (judge file: {JUDGED})\n\n"
                    "Generated by scripts/steering_tables.py.\n\n"
                    + "\n\n".join(summary) + "\n")
        with open(os.path.join(ANALYSIS, f"_steering_summary_table{suffix}.tex"), "w") as f:
            f.write(summary_tex(built) + "\n")


if __name__ == "__main__":
    main()
