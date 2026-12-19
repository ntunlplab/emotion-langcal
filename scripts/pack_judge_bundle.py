#!/usr/bin/env python3
"""Pack the steering runs that still need a gpt-oss-120b verdict into a portable bundle.

openai/gpt-oss-120b left NVIDIA NIM on 2026-09-03, so missing verdicts are produced by
the same open-weights model self-hosted with vLLM on another machine (an H100 box that
does not share this filesystem). This writes a self-contained directory + tar.gz:

    judge_bundle_<n>/
      README.md            how to run it (for the person / agent on the other machine)
      judge_prompt.py      prompt + parser, extracted verbatim from src/steering_causal.py
      judge_gptoss.py      vLLM client reproducing the original NIM request
      calib_check.py       agreement gate against NIM-era verdicts
      inputs/<run_id>.jsonl          generations to judge (one file per run)
      calibration/<run_id>.jsonl     NIM-judged rows with reference verdicts (bundle 1 only)
      manifest.json        run_id -> run directory here, row counts

A run is included when its generation is complete and its judged.jsonl is missing or
shorter than its generations. Runs already packed are recorded in
outputs/_judge_bundles/sent.json and skipped next time, so packing again after more
generations finish yields only the new runs. Bring results back with
scripts/import_judge_bundle.py.

    python scripts/pack_judge_bundle.py --dry_run
    python scripts/pack_judge_bundle.py
    # runs outside the steering tables (e.g. the alpha ablation), selected by glob
    python scripts/pack_judge_bundle.py --run_glob "Ministral-3-14B-Instruct-2512-BF16/steering_generation_*_alphaabl_*"

With --run_glob a run counts as complete once its generations.scored.jsonl exists (07
writes it only after generation and re-scoring finish), whatever its row count.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import shutil
import sys
import tarfile
from collections import defaultdict
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from rejudge_steering import generation_complete, read_jsonl, table_runs, unique_records  # noqa: E402
from src.steering_causal import _gen_key  # noqa: E402

BUNDLES = os.path.join(ROOT, "outputs", "_judge_bundles")
TEMPLATES = os.path.join(ROOT, "scripts", "judge_bundle")
MODELS = ["Qwen3-8B", "gemma-4-E4B-it", "Qwen2.5-7B-Instruct", "Ministral-3-14B-Instruct-2512-BF16"]
CALIB_MODELS = ["Ministral-3-14B-Instruct-2512-BF16", "Qwen3-8B", "gemma-4-E4B-it"]
FIELDS = ("target", "source", "prompt_idx", "emotion", "condition", "alpha", "dir_idx", "text")


def run_id(d):
    return f"{os.path.basename(os.path.dirname(d))}__{os.path.basename(d)}"


def needs_judge(d):
    jp = os.path.join(d, "judged.jsonl")
    n_gen = len(unique_records(os.path.join(d, "generations.scored.jsonl")))
    n_j = len(read_jsonl(jp)) if os.path.exists(jp) else 0
    return n_j < n_gen, n_gen, n_j


def extract_prompt_module():
    """_LANG_NAME, _judge_messages and _parse_judge, verbatim from src/steering_causal.py."""
    path = os.path.join(ROOT, "src", "steering_causal.py")
    src = open(path, encoding="utf-8").read()
    want = {"_LANG_NAME", "_judge_messages", "_parse_judge"}
    parts = []
    for node in ast.parse(src).body:
        name = getattr(node, "name", None) or (
            node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
        if name in want:
            parts.append(ast.get_source_segment(src, node))
            want.discard(name)
    assert not want, f"not found in steering_causal.py: {want}"
    head = ('"""Judge prompt and parser, copied verbatim from the project\'s src/steering_causal.py\n'
            f'by scripts/pack_judge_bundle.py on {datetime.now():%F}. Do not edit: the verdicts must\n'
            'be comparable with the ones the original pipeline collected through NVIDIA NIM."""\n'
            "import json\nimport re\nfrom typing import List, Optional\n\n\n")
    return head + "\n\n\n".join(parts) + "\n"


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def calibration_sample(n_per_lang, seed):
    """NIM-judged rows from complete runs, stratified by target language, every arm/model."""
    rng = random.Random(seed)
    by_lang = defaultdict(list)
    for d in table_runs(CALIB_MODELS):
        if d.endswith("_en2en") or needs_judge(d)[0]:
            continue
        texts = {_gen_key(r): r for r in unique_records(os.path.join(d, "generations.scored.jsonl"))}
        for j in read_jsonl(os.path.join(d, "judged.jsonl")):
            g = texts.get(_gen_key(j))
            if g is None or j.get("j_emotion") is None:
                continue
            row = {k: g.get(k) for k in FIELDS}
            row.update(ref_emotion=j["j_emotion"], ref_language_ok=j["j_language_ok"],
                       ref_fluency=j["j_fluency"])
            by_lang[g["target"]].append((run_id(d), row))
    out = defaultdict(list)
    for lang, rows in sorted(by_lang.items()):
        rng.shuffle(rows)
        for rid, row in rows[:n_per_lang]:
            out[rid].append(row)
    return out


README = """# gpt-oss-120b steering judge — bundle {n}

打包時間：{date}（來源：emotion_llama repo，`scripts/pack_judge_bundle.py`）

## 這是什麼

一批 LLM steering 實驗的生成文字，需要用 **openai/gpt-oss-120b** 當 judge 評分：判斷每段文字的
主導情緒、是否以指定語言寫成、流暢度 1–5。原本的 judge 是 NVIDIA NIM 上的 gpt-oss-120b，
該模型已於 2026-09-03 從 NIM 下架，所以改在這台機器用 vLLM 自架**同一個開源權重模型**來補判。
已經判過的資料不會重判，這裡只有缺的部分；為了和舊結果可比，**請求參數必須和原本完全相同**，
`judge_gptoss.py` 已經寫死，不要改。

- 要判的 run：**{n_runs} 個，共 {n_rows} 列**（明細見 `manifest.json`）
{calib_line}
- 預估：單張 H100、`--concurrency 64`，每列約 300–600 tokens 輸出，約 {eta}。

## 不可以改的東西（會讓結果和舊資料不可比）

- 模型：`openai/gpt-oss-120b` 原版權重（MXFP4），不要換量化版或 20b。
- 請求：`temperature=0.0, top_p=1.0, max_tokens=4096`，不送 `reasoning_effort`（用預設值），
  system + user 兩則訊息（`judge_prompt.py`，從原始碼逐字抽出）。
- 不要修改 `judge_prompt.py`、`judge_gptoss.py` 的請求內容。

## 步驟

### 1. 環境（Python ≥ 3.10，CUDA 可用的 H100）

```bash
python -m venv vllm-env && source vllm-env/bin/activate    # 或 conda
pip install -U vllm requests          # vLLM >= 0.10.2 才有 gpt-oss 支援；裝最新版即可
```

### 2. 下載權重（約 65 GB）

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download openai/gpt-oss-120b --exclude "original/*" "metal/*" \\
    --local-dir ./gpt-oss-120b
```

如果這台機器不能連 HuggingFace，請從能連網的機器下載同一個資料夾再搬過來。

### 3. 啟動 vLLM server

```bash
vllm serve ./gpt-oss-120b --served-model-name openai/gpt-oss-120b \\
    --max-model-len 8192 --gpu-memory-utilization 0.92 --max-num-seqs 128 --port 8000
```

- 有多張 H100：每張卡各開一個 server（`CUDA_VISIBLE_DEVICES=i`，port 8000、8001…），
  再把所有網址用逗號傳給 `--base_url`；這比 tensor parallel 吞吐更高。
- 等 log 出現 `Application startup complete` 再進行下一步。

### 4. Smoke test（確認答案在 `content` 欄位）

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{{
  "model": "openai/gpt-oss-120b", "temperature": 0, "top_p": 1, "max_tokens": 512,
  "messages": [{{"role": "user", "content": "Reply with the JSON {{\\"ok\\": true}} only."}}]}}' \\
  | python -c "import sys,json; m=json.load(sys.stdin)['choices'][0]['message']; print(repr(m.get('content')))"
```

應該印出含 `{{"ok": true}}` 的字串。若 `content` 是空的、JSON 跑到 `reasoning`/`reasoning_content`，
`judge_gptoss.py` 會自動 fallback，可以繼續；若整段 harmony 原始標記（`<|channel|>` 等）出現在
`content`，代表 vLLM 版本太舊，請升級。

### 5. 校準（必做，通過才跑第 6 步）{calib_step}

### 6. 正式評分

```bash
python judge_gptoss.py --inputs inputs --out results --concurrency 64 \\
    --base_url http://localhost:8000/v1        # 多個 server 用逗號分隔
```

- 可中斷續跑：再執行同一行指令會跳過已完成的列。
- 結束時印出 `ALL DONE: ... unparsed (x%)`；`results/SUMMARY.json` 有每個 run 的統計。
  unparsed 正常應 < 1%。若某個 run 的 unparsed 偏高，再跑一次同一行指令（會自動重試失敗列）。
- 吞吐參考：`--concurrency` 可以拉到 128–256（server 的 `--max-num-seqs` 要跟著調高）。

### 7. 要傳回的檔案

把以下打包傳回（WinSCP）：

```bash
tar czf judge_results_bundle{n}.tar.gz results/ results_calibration/ manifest.json
```

並回報：第 5 步的 calib_check 輸出全文、第 6 步最後的 `ALL DONE` 那一行、使用的 vLLM 版本
（`python -c "import vllm; print(vllm.__version__)"`）與 GPU 數量。

## 檔案格式

- `inputs/<run_id>.jsonl`：一列一段生成，欄位 `target, source, prompt_idx, emotion, condition,
  alpha, dir_idx, text`。`run_id` = `<受測模型>__<run 目錄名>`。
  有些 run 的列會多一個 `judge_options`（情緒選項清單，例如 20 個情緒）；`judge_gptoss.py`
  會自動用它取代預設的四個情緒，不需要另外設定。
- `results/<run_id>.judged.jsonl`：前 7 個欄位原樣保留，加上 `j_emotion, j_language_ok, j_fluency`
  （失敗的列為 null，另有 `_error`）。這與原 pipeline 的 `judged.jsonl` 相同格式。
- `calibration/<run_id>.jsonl`：多了 `ref_emotion, ref_language_ok, ref_fluency`，
  是 NIM 版 gpt-oss-120b 當時給的判定。
"""

CALIB_STEP = """

```bash
python judge_gptoss.py --inputs calibration --out results_calibration --concurrency 64
python calib_check.py --calib calibration --results results_calibration
```

這批 {n} 列是 NIM 版 gpt-oss-120b 已經判過的資料（13 種語言、各種條件）。
`calib_check.py` 印出 `PASS` 才繼續；`FAIL`（hit agreement < 0.92 或解析率 < 97%）請**停下來**，
把輸出全文回報，不要調參數硬跑。"""

NO_CALIB_STEP = """

這一包沒有附校準集（第一包已做過）。如果換了機器、vLLM 版本或模型檔，請用第一包的
`calibration/` 重做一次再跑。"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--calibration", choices=["auto", "yes", "no"], default="auto",
                    help="include the agreement set (auto: only in the first bundle)")
    ap.add_argument("--n_calib_per_lang", type=int, default=24)
    ap.add_argument("--resend", action="store_true", help="include runs already packed before")
    ap.add_argument("--run_glob", action="append", default=[],
                    help="pack run directories matching this glob under analysis/ instead of the table runs "
                         "(repeatable)")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    os.makedirs(BUNDLES, exist_ok=True)
    sent_path = os.path.join(BUNDLES, "sent.json")
    sent = json.load(open(sent_path)) if os.path.exists(sent_path) else {}
    runs, skipped = [], []
    if args.run_glob:
        import glob
        cand = sorted({d for g in args.run_glob for d in glob.glob(os.path.join(ROOT, "analysis", g)) if os.path.isdir(d)})
    else:
        cand = table_runs([m for m in args.models.split(",") if m])
    for d in cand:
        rid = run_id(d)
        need, n_gen, n_j = needs_judge(d)
        if not need:
            continue
        ok = (os.path.exists(os.path.join(d, "generations.scored.jsonl")) if args.run_glob
              else generation_complete(d)[0])
        if not ok:
            skipped.append(f"{rid} (still generating: {n_gen} rows)")
        elif rid in sent and not args.resend:
            skipped.append(f"{rid} (already in bundle {sent[rid]})")
        else:
            runs.append((d, rid, n_gen, n_j))
    for d, rid, n_gen, n_j in runs:
        print(f"  pack {rid}: {n_gen} rows (judged so far: {n_j})")
    for s in skipped:
        print(f"  skip {s}")
    n_rows = sum(r[2] for r in runs)
    print(f"{len(runs)} runs, {n_rows} rows to judge")
    if args.dry_run or not runs:
        return

    n = 1 + max([int(v) for v in sent.values()] or [0])
    with_calib = args.calibration == "yes" or (args.calibration == "auto" and n == 1)
    bdir = os.path.join(BUNDLES, f"judge_bundle_{n}")
    os.makedirs(os.path.join(bdir, "inputs"))
    manifest = {"bundle": n, "created": datetime.now().isoformat(timespec="seconds"),
                "judge": "openai/gpt-oss-120b", "runs": []}
    for d, rid, n_gen, n_j in runs:
        rows = [{k: r.get(k) for k in FIELDS}
                for r in unique_records(os.path.join(d, "generations.scored.jsonl"))]
        # 07 --judge_emotions: the run is judged against its own label set
        jo = os.path.join(d, "judge_emotions.json")
        if os.path.exists(jo):
            with open(jo) as f:
                options = json.load(f)
            for r in rows:
                r["judge_options"] = options
        write_jsonl(os.path.join(bdir, "inputs", rid + ".jsonl"), rows)
        manifest["runs"].append({"run_id": rid, "run_dir": os.path.relpath(d, ROOT), "rows": len(rows),
                                 "previously_judged_rows": n_j})
    n_calib = 0
    if with_calib:
        os.makedirs(os.path.join(bdir, "calibration"))
        for rid, rows in calibration_sample(args.n_calib_per_lang, seed=20261004).items():
            write_jsonl(os.path.join(bdir, "calibration", rid + ".jsonl"), rows)
            n_calib += len(rows)
        manifest["calibration_rows"] = n_calib
    with open(os.path.join(bdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    with open(os.path.join(bdir, "judge_prompt.py"), "w", encoding="utf-8") as f:
        f.write(extract_prompt_module())
    for name in ("judge_gptoss.py", "calib_check.py"):
        shutil.copy2(os.path.join(TEMPLATES, name), os.path.join(bdir, name))
    hours = n_rows / (3 * 3600)        # ~3 rows/s on one H100 at concurrency 64 (conservative)
    with open(os.path.join(bdir, "README.md"), "w", encoding="utf-8") as f:
        f.write(README.format(
            n=n, date=f"{datetime.now():%F %H:%M}", n_runs=len(runs), n_rows=n_rows,
            calib_line=(f"- 校準集：{n_calib} 列（NIM 版 gpt-oss-120b 已判過，用來確認自架版判斷一致）"
                        if with_calib else "- 校準集：無（見第 5 步）"),
            eta=f"{max(hours, 0.5):.1f} 小時（保守估計；多張 H100 可線性縮短）",
            calib_step=CALIB_STEP.format(n=n_calib) if with_calib else NO_CALIB_STEP))
    tar_path = os.path.join(BUNDLES, f"judge_bundle_{n}.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(bdir, arcname=f"judge_bundle_{n}")
    for _, rid, _, _ in runs:
        sent[rid] = n
    with open(sent_path, "w") as f:
        json.dump(sent, f, indent=1, sort_keys=True)
    print(f"-> {os.path.relpath(tar_path, ROOT)} ({os.path.getsize(tar_path) / 1e6:.1f} MB), "
          f"{len(runs)} runs, {n_rows} rows, calibration {n_calib}")


if __name__ == "__main__":
    main()
