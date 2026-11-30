#!/usr/bin/env bash
# Prepare, retrain and compare both V7-G models on the same untouched 102 images.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
phase="${1:-run}"
case "$phase" in
  run|prepare|train|test) ;;
  *) echo 'Usage: bash scripts/run_locany_v7_g_811.sh [run|prepare|train|test]' >&2; exit 2 ;;
esac
source "$repo/.venv-vlm/bin/activate"
base_run="$repo/runs/vlm/locany_v7_g_p04_xy"
new_run="$repo/runs/vlm/locany_v7_g_811_p04_xy"
data="$repo/datasets/derived/locany_v7_g_811"
out="$repo/runs/vlm/v7_g_811_test"
old_cache="$repo/runs/vlm/v7_nine_test/v7-g_gt/predictions.jsonl"
old_refs="$repo/datasets/derived/locany_v7"
manifest="$data/manifest.json"
locked_manifest="$repo/scripts/locany_v7_g_811_split.json"
new_predictions="$out/retrained/predictions.jsonl"
baseline_predictions="$out/original/predictions.jsonl"

if [[ "$phase" != test ]]; then
  [[ -s "$old_refs/v7-g/train.jsonl" && -s "$old_refs/gt_references/train_0652.jpg" ]] || {
    echo "Missing original V7-G GT reference bank: $old_refs" >&2; exit 1;
  }
  python scripts/prepare_locany_v7_g_811.py --locked-manifest "$locked_manifest"
fi
if [[ "$phase" == run || "$phase" == train ]]; then
  if [[ ! -f "$new_run/done.txt" ]]; then
    bash scripts/train_locany_v7_family.sh v7-g-811
  fi
  # A previous invocation may have finished training before exporting its summary.
  if [[ ! -f "$new_run/loss_summary.json" ]]; then
    python scripts/summarize_locany_v7_loss.py --run "$new_run"
  fi
fi
if [[ "$phase" == prepare || "$phase" == train ]]; then
  exit 0
fi

python - "$new_run" "$manifest" "$locked_manifest" <<'PY'
import json
import sys
from pathlib import Path

run, manifest, locked_manifest = map(Path, sys.argv[1:])
state = json.loads((run / "trainer_state.json").read_text(encoding="utf-8"))
loss = json.loads((run / "loss_summary.json").read_text(encoding="utf-8"))
if not (run / "done.txt").is_file() or state["global_step"] != 818 or loss["best_metric_eval_loss"] is None:
    raise SystemExit(f"Incomplete 818-step training or validation: {run}")
if (run / "data_manifest.json").read_bytes() != manifest.read_bytes():
    raise SystemExit(f"Checkpoint was trained using a different data manifest: {run}")
if json.loads(manifest.read_text(encoding="utf-8")) != json.loads(locked_manifest.read_text(encoding="utf-8")):
    raise SystemExit(f"Test split does not match the manifest in Git: {locked_manifest}")
PY

inference() {
  python scripts/preview_locany_v7_nine_test.py \
    --variant "$1" --mode gt --prompt-version P04 --split test \
    --resplit-manifest "$manifest" --output "$2" \
    --generation-mode slow --temperature 0.7 --top-p 0.9 \
    --repetition-penalty 1.1 --max-new-tokens 512 --max-input-tokens 2048 --seed 42
}

mkdir -p "$out/original"
if [[ -s "$old_cache" ]]; then
  python - "$old_cache" "$manifest" "$out/original_cached.jsonl" <<'PY'
import json
import sys
from pathlib import Path

source, manifest, output = map(Path, sys.argv[1:])
if output.exists():
    output.unlink()
mapping = json.loads(manifest.read_text(encoding="utf-8"))["test_references"]
matching = {}
for line in source.read_text(encoding="utf-8").splitlines():
    record = json.loads(line)
    name = f"test/images/{Path(record['image']).name}"
    if name not in mapping:
        continue
    if name in matching or record["model"] != "V7-G / gt / P04" or record["references"]["gt"] != mapping[name]:
        raise SystemExit(f"Unexpected original V7-G record: {name}")
    matching[name] = line
if matching.keys() == mapping.keys():
    output.write_text("\n".join(matching[name] for name in sorted(mapping)) + "\n", encoding="utf-8")
    print(f"Reusing {len(matching)} original P04 predictions: {source}")
else:
    print(f"Original results incomplete for this subset ({len(matching)}/{len(mapping)}); rerunning the same settings.")
PY
fi
if [[ -s "$out/original_cached.jsonl" ]]; then
  baseline_predictions="$out/original_cached.jsonl"
else
  [[ -f "$base_run/done.txt" ]] || { echo "Missing original V7-G checkpoint: $base_run" >&2; exit 1; }
  inference v7-g "$out/original"
fi
inference v7-g-811 "$out/retrained"

python - "$baseline_predictions" "$new_predictions" "$manifest" <<'PY'
import json
import sys
from pathlib import Path

old, new, manifest = map(Path, sys.argv[1:])
expected = json.loads(manifest.read_text(encoding="utf-8"))["test_references"]

def by_image(path):
    data = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        image = f"test/images/{Path(record['image']).name}"
        if image in data:
            raise SystemExit(f"Duplicate test image: {image}")
        data[image] = {"prompt": record["prompt"], "references": record["references"],
                       "generation": record["generation"]}
    return data

before, after = by_image(old), by_image(new)
if before.keys() != expected.keys() or before != after:
    raise SystemExit("A/B settings, prompts, references or test image membership differ")
if any(row["references"]["gt"] != expected[name] for name, row in after.items()):
    raise SystemExit("Unexpected test reference")
PY

python scripts/evaluate_locany_predictions.py "$baseline_predictions" "$new_predictions" \
  --iou 0.2 --precision-recall-only --output "$out/scores.csv" | tee "$out/scores.txt"

python - "$out/scores.csv" <<'PY'
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
with path.open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
old = {row["class"]: row for row in rows if row["model"] == "V7-G / gt / P04"}
new = {row["class"]: row for row in rows if row["model"] == "V7-G-811 / gt / P04"}
if not old or old.keys() != new.keys():
    raise SystemExit("Missing A/B result rows")
with path.with_name("delta.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("class", "old_precision", "new_precision", "precision_delta_pp",
                     "old_recall", "new_recall", "recall_delta_pp"))
    for category, baseline in old.items():
        p, r = float(baseline["precision"]), float(baseline["recall"])
        next_p, next_r = float(new[category]["precision"]), float(new[category]["recall"])
        writer.writerow((category, f"{p:.6f}", f"{next_p:.6f}", f"{100 * (next_p - p):+.3f}",
                         f"{r:.6f}", f"{next_r:.6f}", f"{100 * (next_r - r):+.3f}"))
        print(f"{category:15} P {p:.3f} -> {next_p:.3f} ({100 * (next_p - p):+.2f} pp) "
              f"R {r:.3f} -> {next_r:.3f} ({100 * (next_r - r):+.2f} pp)")
PY
