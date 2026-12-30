"""Pick a steering target layer from probing results, not from models.yaml.

`target_layer_fraction` in models.yaml is an initial guess for new families. The
Ministral protocol picked a layer and then verified probe macro-F1 there; this does
that selection directly.

Criterion: take the protocol depth and VERIFY the probe is still near-peak there --
do not take the argmax. The printed layer follows the steering convention of
scripts/followup/03_compute_vectors.py, round(n_layers * 2/3): 27 for Ministral-3 14B,
24 for Qwen-3 8B, 28 for Gemma-4 E4B, 19 for Qwen-2.5 7B. This is the layer of the
single-layer steering vectors and probe instruments. It is not the RQ1 target layer of
config/models.yaml (int(n_layers * target_layer_fraction), 26 for Ministral-3 14B), and
for Qwen-2.5 7B the paper's runs read out at layer 18 (the argument of
run_steer_gen.sh) rather than at 19. Checked against the validated Ministral-14B run: mean self-probe
macro-F1 peaks at L15 (0.9062), but the study steered at L27, which retains
98.8% of that peak. Picking the argmax would have moved injection 12 layers
earlier, where an added direction is far more likely to be washed out by the
remaining layers. gemma-4-E4B at its protocol L28 retains 94.3% of peak.

So the layer choice is "late enough to survive to the output, while the read-out
is still essentially as good as anywhere" -- the argmax alone captures only the
second half of that.

Usage:
    python scripts/_pick_target_layer.py <model_tag> --n-layers N [--outputs-root outputs]
Prints: "<target_layer> <inject_layers_csv> <f1_at_target> <fraction_of_peak>", where
target_layer = round(n_layers * fraction) and the injection layers are the --band layers
below it.
Exit code 2 if the probe at the protocol depth falls below --min-retention.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("model_tag")
p.add_argument("--outputs-root", default="outputs")
p.add_argument("--center", default="none")
p.add_argument("--n-layers", type=int, required=True)
p.add_argument("--fraction", type=float, default=2.0 / 3.0,
               help="Protocol relative depth; target = round(n_layers * fraction), as in "
                    "scripts/followup/03_compute_vectors.py.")
p.add_argument("--min-retention", type=float, default=0.90,
               help="Fail if the probe at the protocol depth is below this fraction of peak.")
p.add_argument("--band", type=int, default=3, help="How many layers to inject below target.")
a = p.parse_args()

csv = Path(a.outputs_root) / "cross_language" / a.model_tag / "probing" / "results_layerwise.csv"
if not csv.exists():
    sys.exit(f"no probing results at {csv}")

df = pd.read_csv(csv)
df = df[df["train_language"] == df["test_language"]]
if "center" in df.columns:
    sub = df[df["center"] == a.center]
    if len(sub):
        df = sub
if not len(df):
    sys.exit("no self-probe rows")

g = df.groupby("layer")["macro_f1"].mean()
target = max(0, min(int(round(a.n_layers * a.fraction)), a.n_layers - 1))
if target not in g.index:
    target = int(min(g.index, key=lambda x: abs(x - target)))
peak = float(g.max())
here = float(g.loc[target])
retention = here / peak if peak else 0.0
inject = ",".join(str(x) for x in range(max(0, target - a.band), target))
print(f"{target} {inject} {here:.4f} {retention:.3f}")
if retention < a.min_retention:
    sys.stderr.write(
        f"probe at L{target} is only {retention:.1%} of the L{int(g.idxmax())} peak "
        f"({here:.4f} vs {peak:.4f}); steering read-out may be weak\n")
    sys.exit(2)
