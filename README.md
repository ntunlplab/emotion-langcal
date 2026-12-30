# Emotion-LangCal

**Exploring Shared Emotion Geometry and Cross-Lingual Control through Language Calibration**

[![arXiv](https://img.shields.io/badge/arXiv-2612.43431-b31b1b)](https://arxiv.org/abs/2612.43431)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-ntunlplab%2Femotion--langcal-yellow)](https://huggingface.co/datasets/ntunlplab/emotion-langcal)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Does a multilingual LLM keep **one emotion space, or one per language**? We read the hidden
states of **10 open LLMs** (Qwen-2.5, Qwen-3, Ministral-3, Gemma-4) on **147k model-written
stories in 14 languages and 20 emotions**, and find a simple answer: the emotions are
arranged the same way in every language, but each language shifts the whole arrangement
by its own offset. Subtracting that offset, a one-line step we call **Language Calibration
(LangCal)**, makes emotion probes and steering vectors transfer better across languages,
without any labels in the target language.

<p align="center"><img src="assets/overview.png" width="95%" alt="Overview of the three research questions"></p>

## Key findings

| Question | Finding |
|---|---|
| **RQ1** Do languages share an emotion geometry? | Yes. Languages agree on how the 20 emotions relate to one another, but language identity explains most of the variance among emotion directions. Most of that is a per-language offset: once it is removed, emotion is the largest remaining factor in 9 of 10 models. |
| **RQ2** Do emotion probes transfer across languages? | Partly. A probe trained on one language keeps 30–61% of its within-language macro-F1 on another. LangCal closes 23–37% of that gap in all 10 models, and in Ministral-3 14B improves all 182 cross-language pairs. |
| **RQ3** Can an English emotion vector steer generation in another language? | Better after LangCal: it raises the effect of steering with an English direction in all 4 models we steer, substantially in 2 of them. Rotating the vector into the target language's own space (cosine 0.97) barely changes behavior. |

The lesson: cross-lingual emotional control improves far more by **removing what emotion
directions share** than by **aligning them** to the target language.

## What LangCal does

LangCal is per-language mean-centering. It needs only unlabeled text in each language.

```python
import numpy as np

def langcal(H):
    """H: (n_texts, hidden_dim) activations of one language at one layer."""
    return H - H.mean(axis=0, keepdims=True)

# Probing: fit on calibrated source activations, apply to calibrated target activations.
probe.fit(langcal(H_en), y_en)
pred_zh = probe.predict(langcal(H_zh))      # no Chinese labels needed

# Steering: center a language's 20 emotion directions before injecting one of them.
V = np.stack([v[e] for e in emotions])      # (20, hidden_dim)
V_langcal = V - V.mean(axis=0, keepdims=True)  # then unit-normalized, as the raw directions are
```

In the repository, LangCal is `--center language_mean` in the probing scripts
(`src/probing.py`) and the `emotion_centered` vector method in the steering scripts
(`src/emotion_vectors.py`).

## Quick start

```bash
git clone https://github.com/ntunlplab/emotion-langcal && cd emotion-langcal
conda create -n langcal python=3.11 && conda activate langcal
pip install -r requirements.txt

# released data: stories, probing results, steering generations and judge verdicts
hf download ntunlplab/emotion-langcal --repo-type dataset --local-dir . \
    --include "outputs/*" --include "outputs_gpt/*" --include "analysis/*"
```

Load the stories directly:

```python
from datasets import load_dataset
ds = load_dataset("ntunlplab/emotion-langcal", "gemma-zh")   # Chinese, train / validation
print(ds["train"][0]["emotion"], ds["train"][0]["text"][:80])
```

Reproduce the main results on a CPU from the released data, without loading any model:

```bash
python scripts/probe_summary_table.py               # Table 1: cross-lingual probing, direct vs LangCal
python scripts/steering_tables.py --model all       # Table 2 and the per-model steering tables
```

Rerunning the whole pipeline (story generation, activation extraction, steering) needs a
GPU and is described in [Reproducing the paper](#reproducing-the-paper).

## What is in this repository

| | |
|---|---|
| **Stimuli** | 20 emotions × 100 everyday topics × 5 stories, plus neutral stories, in 14 languages (ar, de, en, es, fr, it, ja, ko, nl, ps, pt, sw, yo, zh), written by Gemma-4-31B-IT; a replication corpus written by GPT-OSS-120B |
| **Readers** | Qwen2.5 3B / 7B, Qwen3 0.6B / 1.7B / 4B / 8B, Ministral-3 8B / 14B, Gemma-4 E2B / E4B |
| **Analyses** | emotion vectors and their cross-language geometry (RQ1), cross-lingual linear probes with and without LangCal (RQ2), activation steering judged by GPT-OSS-120B (RQ3) |
| **Checks** | second story generator, human-written text, four independent decision models, back-translation, a human evaluation, and tokenizer fertility |

```
config/            reader models, per-language prompts and emotion words, emotion sets
data/              topics, neutral sentences, and the neutral story openings used for steering
src/               library code: activation extraction, emotion vectors, probes, steering, judge
scripts/           numbered pipeline steps, analyses and figures
  rq1_rerun/       emotion vectors and every RQ1 number and figure
  followup/        steering engine (07_steering_causal.py) and steering reports
  calibration/     LangCal under skewed emotion distributions
  decision_models/ stimulus and judge checks with decision models, back-translation
  c1_brighter/     human-written text (EmpatheticDialogues, GoEmotions, BRIGHTER)
geometry_analysis/ joint-PCA and confusion figures
tests/             unit tests: python -m unittest discover -s tests
```

## Setup details

* The reader models are pulled from the Hugging Face Hub by the IDs in
  `config/models.yaml` (Table 11). A local checkpoint directory works as well; keep its
  basename, because artifact paths use it as the model tag.
* Story generation and the steering judge call an OpenAI-compatible endpoint (NVIDIA NIM
  in the paper; `config/models.yaml`, block `api`) with the key in `NVAPI_KEY`.
* Run every command from the repository root. `EMOTION_OUTPUTS_DIR` reroots the artifact
  tree (`outputs_gpt` for the second-generator stimuli, `outputs_brighter`, ...).
* Activation extraction and steering need one or two GPUs with 24-48 GB; the dtype of each
  model is set in `config/models.yaml` (`MODEL_DTYPE` overrides it). Probing and all
  analyses run on CPU.
* Gemma-4 and Ministral-3 need a Transformers build recent enough to include them
  (`requirements.txt` installs it from source). If one environment cannot load every
  family, create a second one for Ministral-3 (the paper used Transformers 5.6.2 with
  torch 2.11 there) and point `PYTHON` at it when running `scripts/run_extract.sh` and
  `scripts/run_steer_gen.sh`.

Model tags used in paths: `Qwen2.5-3B-Instruct`, `Qwen2.5-7B-Instruct`, `Qwen3-0.6B`,
`Qwen3-1.7B`, `Qwen3-4B`, `Qwen3-8B`, `Ministral-3-8B-Instruct-2512-BF16`,
`Ministral-3-14B-Instruct-2512-BF16`, `gemma-4-E2B-it`, `gemma-4-E4B-it`.
`--family/--scale` values: `qwen small|medium`, `qwen3 0.6b|1.7b|4b|8b`,
`ministral medium|large`, `gemma e2b|e4b`.

## Reproducing the paper

Each step names the paper sections it covers. Steps marked CPU need no GPU, but most
start from the activations of step 1, which are not released. The commands that run
directly on the released data are the Quick start, the redrawn probing table and figures
of step 4, and the first four result rows of step 5.

### 0. Stimuli (Section 2, Appendix A) — included in the dataset

```bash
# 20 emotions x 100 topics x 5 replicates, then 5 neutral narratives per topic (both go to stories.jsonl)
NVAPI_KEY=... python scripts/01_generate_stories.py --language en --emotions core20  --api_model google/gemma-4-31b-it
NVAPI_KEY=... python scripts/01_generate_stories.py --language en --emotions neutral --api_model google/gemma-4-31b-it
python scripts/01_split_stories.py --language en   # topic-disjoint 80/20 split, seed 42
# -> train/valid_stories.jsonl (20 emotions), train/valid_stories.with_neutral.jsonl, neutral_narratives.jsonl
```

Generation settings are in `config/models.yaml` (`generation`, `api`); prompts, the
emotion vocabulary and the prompt-echo markers in `config/languages.yaml`; the
standalone-word filter in `src/text_utils.py`. The topic list of each language is
`data/topics_<lang>.txt`: twelve languages translate the English list, and Chinese and
Korean share a separate list. The 80/20 split is drawn separately in each language, so
the held-out topics differ across languages.

The second-generator corpus is generated into a separate tree with 10 stories per topic,
subsampled to repeats 0-4, and split. Its zh and ko stories use translations of the
English list (`--topics_file data/topics_<lang>.gptoss.txt`, and `--allow_topic_mismatch`
on import).

```bash
EMOTION_OUTPUTS_DIR=outputs_gptoss_raw NVAPI_KEY=... python scripts/01_generate_stories.py --language en \
    --emotions core20_neutral --api_model openai/gpt-oss-120b --stories_per_topic 10
python scripts/import_gpt_stories.py --source_tree outputs_gptoss_raw --languages en
EMOTION_OUTPUTS_DIR=outputs_gpt python scripts/01_split_stories.py --language en
```

About 1% of the Pashto narratives of the main corpus are repetition loops, kept as in
the paper, and texts longer than 512 tokens are truncated at extraction
(`extraction.max_seq_length`).

### 1. Activations (Section 2, Appendix B) — GPU

```bash
bash scripts/run_extract.sh ministral large --tp      # --tp only for the four steering models
```

Raw narrative text without a chat template; the first N tokens are dropped
(`skip_first_n_tokens`, Table 10; neutral narratives `neutral_skip_tokens`) and the
remaining token states are mean-pooled at every decoder layer. `--tp` adds the all-layer
pass over the emotional and neutral narratives that the topic-paired (Raw, Rotated)
steering directions are estimated from.

### 2. Emotion vectors (Section 3.1, Appendix B.1) — CPU

```bash
bash scripts/run_vectors.sh ministral large
```

`v_e = mean_t [ mean_k h(e,t,k) - mean_k h(neutral,t,k) ]` at every layer, all 100 topics,
no denoising (`scripts/rq1_rerun/02_topic_matched_vectors.py`). The target layer is
`int(n_layers * target_layer_fraction)`.

### 3. RQ1: geometry (Section 3, Appendix F) — CPU

| Result | Command | Output |
|---|---|---|
| Tables 19, 20, 22, permutation tests (App. B.3), RSA matrices (Fig. 11) | `python scripts/rq1_rerun/10_geometry_tables.py` | `analysis/rq1_rerun/topic_matched/` |
| Table 21 (layerwise RSA) | `python scripts/rq1_rerun/21_layerwise_rsa_table.py` | `analysis/rq1_rerun/layerwise_rsa_table.{csv,tex}` |
| Figs. 2a, 2c, 9, 10, 11 | `python scripts/rq1_rerun/20_rq1_figures.py --only within_en raincloud three family3 grid` | `figures/` |
| Fig. 2b (joint PCA) | `python geometry_analysis/scripts/plot_joint_pca_family.py --compact --models Ministral-3-14B-Instruct-2512-BF16:ministral,large --output-dir figures` | `figures/` |
| Figs. 13-14 (within-language PCA, all models) | `python scripts/plot_pca_language_panels.py --compact-pages --page-model-counts 5 5 --row-height 0.8` | `figures/` |

These commands read the vectors of step 2. `10_geometry_tables.py` also needs the
fertility table of step 6 (included in the dataset).

### 4. RQ2: probing and LangCal (Section 4, Appendices C and G) — CPU

```bash
bash scripts/run_probing.sh ministral large           # -> outputs/cross_language/<tag>/probing/
python scripts/probe_summary_table.py                 # Table 1, gap closure, improved pairs
python scripts/plot_layerwise_transfer_enzhsw.py      # Fig. 3
python geometry_analysis/scripts/plot_rq2_confusion.py   # Fig. 5 (needs the confusion matrices of run_probing.sh)
python scripts/plot_full_probe_combined.py            # Figs. 15-16
python scripts/plot_rq2_family_scale.py               # Fig. 12
```

The probe is `src/probing.py` (L2 multinomial logistic regression, lbfgs, C = 1, 2000
iterations, seed 42); `--center language_mean` is LangCal and `--center none` direct
transfer. The layerwise results of all ten models are in the dataset, so the table
and Figs. 3, 12, 15 and 16 can be redrawn without rerunning the probes.

### 5. RQ3: causal steering (Section 5, Section 6.3, Appendices H-I)

```bash
bash scripts/run_steer_prep.sh ministral large 40                     # CPU: steering vectors, setpoints
bash scripts/run_steer_gen.sh ministral large 27                      # GPU: four arms x 13 targets
NVAPI_KEY=... bash scripts/run_steer_judge.sh ministral large 27      # judge (gpt-oss-120b, T = 0)
bash scripts/followup/run_alpha_ablation.sh                           # Table 3 (Ministral-3 14B)
# judge every alpha of the ablation with a judge bundle, then import the verdicts
python scripts/pack_judge_bundle.py \
    --run_glob "Ministral-3-14B-Instruct-2512-BF16/steering_generation_*_alphaabl_*" \
    --run_glob "Ministral-3-14B-Instruct-2512-BF16/steering_generation_*_a010fp16_*"
python scripts/import_judge_bundle.py --results <bundle results dir>
```

Rerunning `run_steer_judge.sh` judges again the rows without a verdict. GPT-OSS-120B is
no longer served on NIM, so set `api.base_url` in `config/models.yaml` to any
OpenAI-compatible server of the model, or use a judge bundle as above.

Paper settings for the other models: `qwen3 8b 36` / target layer 24, `qwen medium 28` /
18 with `MODEL_DTYPE=float16`, `gemma e4b 42` / 28 (injection at the three layers below
the target layer). The engine is `scripts/followup/07_steering_causal.py` with
`src/steering_causal.py` (prompts, Procrustes map, judge prompt and parser) and
`src/steering.py` (greedy decoding, repetition penalty 1.3, no repeated trigrams,
fixed-addition and setpoint hooks). Arm names: `tp_raw_nr` = Raw, `tp_proc20_nr` =
Rotated, `ec_raw_nr` = LangCal, `ec_raw_sp_both` = closed loop;
the `opposite` condition is the negated direction. `scripts/pack_judge_bundle.py` and
`scripts/import_judge_bundle.py` judge with a self-hosted copy of the same model (vLLM)
and run the 312-row calibration against hosted verdicts (Appendix H.5).
The second judge (Nemotron-3 Ultra, Appendix H.5) re-scored the 12 LangCal runs of
Qwen-3 8B: `NVAPI_KEY=... python scripts/rejudge_steering.py --judge_model
<provider>/nemotron-3-ultra-550b-a55b --models Qwen3-8B --arms LangCal --langs
ar,de,es,fr,it,ja,ko,nl,ps,pt,sw,yo`.
For Qwen-2.5 7B the steering directions are taken at layer 19, `round(28 x 2/3)` in
`scripts/followup/03_compute_vectors.py`, while the run tags, the read-out layer and the
injection layers 15-17 follow `--target_layer 18`; the other three models give the same
layer under either rounding.

| Result | Command (CPU) |
|---|---|
| Tables 2, 27-29, language gate | `python scripts/steering_tables.py --model all` |
| Table 26 (paired differences, bootstrap intervals) | `python scripts/steering_ci.py` |
| Tables 4 and 25 (closed loop, gains 1 and 2, cross-language columns), second-judge agreement | `python scripts/cpu_followups/a345_steering_analyses.py`; the same-language columns of Table 4 come from `steering_tables.py` (Table 29a) |
| Table 3 (injection strength) | `python scripts/followup/alpha_ablation_report.py` |
| Table 24 (collinearity) | `python scripts/collinearity_table.py` |
| Fig. 4a-b | `python scripts/followup/plot_steering_dissociation.py --out figures/steering-dissociation-wide --figsize 3.37 1.5 --font_scale 1.5 --legend --lift_percent`, then `python scripts/plot_steering_fertility_panels.py`; the default leave-one-out map gives the paper's 0.97, and `--rotation_fit all` plots the injected rotated direction (0.99) |

The first four rows run on the verdicts in the dataset. Table 24 and Fig. 4a need the
train-only steering vectors of `run_steer_prep.sh`. Bootstrap intervals can differ from
the printed ones in the third decimal.

### 6. Tokenization (Section 6.1, Appendix F.5) — CPU

```bash
# FLORES-200 devtest (https://github.com/facebookresearch/flores) unpacked to data/flores200_dataset/
python scripts/16b_flores_fertility.py --out_dir analysis/cross_language/_fertility --overwrite
```

Loads tokenizers only. The Mantel test and Table 22 are computed by
`scripts/rq1_rerun/10_geometry_tables.py`; Fig. 4c by `plot_steering_fertility_panels.py`.

### 7. Stimulus validation (Section 6.4, Appendix D)

Second generator (Table 13 top, Fig. 8): extract and build vectors for the GPT-OSS tree,
then compare.

```bash
EMOTION_OUTPUTS_DIR=outputs_gpt bash scripts/run_extract.sh ministral large
EMOTION_OUTPUTS_DIR=outputs_gpt bash scripts/run_vectors.sh ministral large
python scripts/cross_generator_14lang.py          # per-language agreement, RSA matrices, rho
python scripts/plot_cross_generator_langs.py fit  # Fig. 8
python scripts/rq1_rerun/30_stimulus_validation_en.py   # Table 13, GPT-OSS rows
```

The Gemma-4 E4B and E2B rows of Table 13 need English only: run `run_extract.sh` and
`run_vectors.sh` for `gemma e4b` and `gemma e2b` with `LANGS=en`, once for each tree.

Human-written text (Table 13 bottom, Table 14): EmpatheticDialogues and GoEmotions, read
by Ministral-3 14B. Put the original files under `data/human_raw/{ed,goemotions}`.

```bash
python scripts/import_human_stories.py
bash scripts/c1_brighter/run_human_extract_skip1.sh          # GPU
python scripts/15b_human_probe_scan.py --tree_suffix _skip1  # Table 14
python scripts/c1_brighter/compare_human_skip.py             # Table 13 bottom
```

BRIGHTER (Table 15), for the four steering models. The test split is downloaded from the
Hugging Face Hub, and the analysis reuses the probes saved by `run_probing.sh`.

```bash
python scripts/c1_brighter/prepare_brighter.py
bash scripts/c1_brighter/run_brighter_extract.sh             # GPU
python scripts/c1_brighter/analyze_brighter.py --models all --act_suffix skip1
python scripts/c1_brighter/report_brighter.py --suffix skip1
```

### 8. Steering: English to English and all 20 emotions (Appendix I.4)

English to English uses the arms of step 5 with English as the target:
`TARGETS=en bash scripts/run_steer_gen.sh ministral large 27`, then the same with
`run_steer_judge.sh` (run tags ending in `_en2en`; their verdicts are in the dataset). The 20-emotion experiment and the
alternative directions (common component, valence axis, valence-removed LangCal,
near-synonym contrasts, random) run on Ministral-3 14B:

```bash
python scripts/followup/_build_specificity_vectors.py --languages en,zh,fr,ar   # CPU, once
bash scripts/followup/run_specificity.sh <gpu> [e1|e2|all]                        # GPU, generation
python scripts/followup/_build_judge_ceiling_inputs.py                            # judge ceiling inputs
python scripts/pack_judge_bundle.py --run_glob "Ministral-3-14B-Instruct-2512-BF16/steering_generation_spec_*"
# run the bundle (see its README.md), then
python scripts/import_judge_bundle.py --results <bundle results dir>
python scripts/followup/specificity_emo20_report.py                               # Table 30
```

Every run of this experiment is judged with the same 20-emotion question
(`--judge_emotions core20`, stored as `judge_emotions.json` in the run directory).

### 9. Calibration under skewed emotion distributions (Appendix C.1) — CPU

```bash
python scripts/calibration/calibration_shift_sweep.py     # Table 12
```

As in Table 12, probes trained in the 13 languages other than Pashto are applied to all
14 languages; `--train_languages all` adds the Pashto probes, which shifts the values by
up to 0.03.

It reuses the probes saved by `run_probing.sh`; nothing is retrained. Results go to
`analysis/robustness/`.

### 10. Stimulus and judge checks with decision models (Appendix E)

Four decision models from other developers re-label the stimuli and the steering
continuations: they score a fixed option set and return a probability per option.
`scripts/decision_models/glide_validate.py` builds the requests, runs one decision model
(GPU, or an HTTP server), and summarizes; each model needs its own package, imported
only in the `run` stage.

```bash
# The sample draws from one random stream across languages, so keep these orders:
# they reproduce the paper's requests exactly.
LS=en,zh,ko,ja,fr,de,pt,es,ar,it,nl,sw,yo,ps
LT=zh,ko,ja,fr,de,pt,es,ar,it,nl,sw,ps,yo
V=scripts/decision_models/glide_validate.py
# 1. requests: 50 narratives per language and emotion, 25 steering continuations per
#    model, arm, target, condition, and emotion (CPU)
python $V prepare-stories --langs $LS --per_cell 50 --out glide_runs/stories_full/requests.jsonl
python $V prepare-stories --langs $LS --per_cell 50 --outputs_dir outputs_gpt --generator gptoss \
    --allow_missing --out glide_runs/stories_gpt/requests.jsonl
python $V prepare-steering --arms LangCal,Raw --langs $LT --per_cell 25 \
    --out glide_runs/steering_full/requests.jsonl
# 2. each decision model, for each request file (GPU)
python $V run --requests glide_runs/stories_full/requests.jsonl \
    --out glide_runs/stories_full/results_glide.jsonl --backend python --model <GLiDE-27B dir> --annotator glide
# 3. tables (CPU)
python scripts/decision_models/compare_annotators.py    # Tables 16 and 17 -> glide_runs/compare/report.md
# full-corpus AUROC: label the rest of each corpus, one folder per generator and language
# (ids shared with the sample are merged)
python $V prepare-stories --langs <lang> --per_cell 0 --out glide_runs/all_shards/sa_<lang>/requests.jsonl
python $V prepare-stories --langs <lang> --per_cell 0 --outputs_dir outputs_gpt --generator gptoss \
    --allow_missing --out glide_runs/all_shards/sg_<lang>/requests.jsonl
python scripts/decision_models/full_corpus_auroc.py    # -> analysis/robustness/full_corpus_auroc.md
# back-translation with NLLB-200 3.3B: prompt chrF, and 1,050 Gemma-4 narratives per
# language (sw, ps, yo, zh) re-labelled in English
python scripts/decision_models/nllb_prep.py prepare
python scripts/decision_models/nllb_translate.py --model <NLLB-200 3.3B dir> \
    --units glide_runs/nllb/units.jsonl --out glide_runs/nllb/translations.jsonl   # GPU
python scripts/decision_models/nllb_prep.py assemble   # -> analysis/robustness/nllb_backtranslation.md
python $V run --requests glide_runs/stories_nllb/requests.jsonl \
    --out glide_runs/stories_nllb/results_glide.jsonl --backend python --model <GLiDE-27B dir> --annotator glide
python scripts/decision_models/nllb_prep.py compare    # before/after AUROC -> analysis/robustness/nllb_stories.md
```

Each `run` is repeated for every annotator.

The annotator names are `glide`, `metaencoder`, `standardone`, and `karpo` (GLiDE-27B,
Meta-Encoder, StandardOne-8B, Karpo-Decision-31B); `--backend` selects the client for
each, and the docstring of `glide_validate.py` lists the options.

The per-item labels of the decision models are not released, so these commands need the
decision models to be run first. The human evaluation (Table 18) is released as a
summary only, `analysis/robustness/human_eval_summary.md` in the dataset.

## Notes

* Steering directions are estimated on the 80 training topics; the RQ1 vectors on all
  100. The Ministral-3 14B topic-paired steering activations used a 50-token offset in
  every language (`TP_SKIP=50 bash scripts/run_extract.sh ministral large --tp`); the
  other models used the per-language offsets.
* For Qwen-2.5 7B the RQ1 vectors use layer 23 in English, Chinese, and Korean and layer
  18 in the other eleven languages, as stored in each vector file's metadata;
  `config/models.yaml` gives layer 18.
* `scripts/rq1_rerun/10_geometry_tables.py` correlates the language variance share with
  the retention values of Table 1, which are entered as constants there.

## Citation

```bibtex
@misc{liao2026emotionlangcal,
  title         = {Exploring Shared Emotion Geometry and Cross-Lingual Control through Language Calibration},
  author        = {Liao, Yu-Ling and Wei, Sheng-Lun and Huang, Hen-Hsen and Chen, Hsin-Hsi},
  year          = {2026},
  eprint        = {2612.43431},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.43431}
}
```

## License

Code: MIT (`LICENSE`). Data: CC BY 4.0, see the
[dataset card](https://huggingface.co/datasets/ntunlplab/emotion-langcal).

Questions and problems: please open a GitHub issue.
