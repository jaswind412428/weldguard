#!/usr/bin/env bash
# Continue the three existing V7 weights, then score them on fold0/val.
set -euo pipefail

phase="${1:-run}"
selection="${2:-all}"
case "$phase" in
  check|run|val) ;;
  *) echo 'Usage: train_locany_v7_pore_balance.sh [check|run|val] [all|v7|v7-g|v7-n]' >&2; exit 2 ;;
esac
case "$selection" in
  all) variants=(v7-g v7 v7-n) ;;
  v7|v7-g|v7-n) variants=("$selection") ;;
  *) echo "Unknown V7 variant: $selection" >&2; exit 2 ;;
esac

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
python="$repo/.venv-vlm/bin/python"
[[ -x "$python" ]] || { echo "Missing VLM environment: $python" >&2; exit 1; }
source "$repo/.venv-vlm/bin/activate"
embodied="$repo/eagle-vlm/Embodied"
data="$repo/datasets/derived"
run="$repo/runs/vlm/v7_pore_balance"
mkdir -p "$run"
exec 9>"$run/.lock"
flock -n 9 || { echo "A V7 pore experiment is already running" >&2; exit 1; }

for script in prepare_locany_v7_family.py preflight_locany_v7.py make_locany_v7_eval_trainer.py \
    preview_locany_v7_nine_test.py evaluate_locany_predictions.py summarize_locany_v7_loss.py; do
  [[ -f "$repo/scripts/$script" ]] || { echo "Missing WeldGuard script: $script" >&2; exit 1; }
done
[[ -f "$embodied/eaglevl/train/locany_finetune_magi_stream.py" ]] || {
  echo "Missing Eagle trainer under $embodied" >&2; exit 1;
}
"$python" - "$run" "${variants[@]}" <<'PY'
import json
import shutil
import sys
from pathlib import Path

import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in .venv-vlm")
print(f"PyTorch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}")
print(f"Available disk space: {shutil.disk_usage(sys.argv[1]).free / 2**30:.1f} GiB")
for variant in sys.argv[2:]:
    base = Path("runs/vlm") / f"locany_{variant.replace('-', '_')}_p04_xy"
    for name in ("config.json", "done.txt", "loss_summary.json"):
        if not (base / name).is_file():
            raise SystemExit(f"Missing original checkpoint file: {base / name}")
    index = base / "model.safetensors.index.json"
    if index.is_file():
        weights = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    else:
        weights = {"model.safetensors"}
    if not weights or any(not (base / name).is_file() for name in weights):
        raise SystemExit(f"Missing safetensor shards: {base}")
    print(f"{variant}: original checkpoint files present")
PY

prepare_recipe() {
  if [[ ! -f "$data/locany_v7/$1/train_recipe.json" || ! -f "$data/locany_v7/$1/val_recipe.json" ]]; then
    if [[ ! -f "$data/locany_v6_xy_p04/train_full.jsonl" ]]; then
      if [[ ! -f "$data/locany_v5_p04/train_full.jsonl" ]]; then
        "$python" scripts/prepare_locany_v5_p04.py
      fi
      "$python" scripts/prepare_locany_v6_xy.py
    fi
    "$python" scripts/prepare_locany_v7_family.py --variant "$1"
  fi
}

if [[ "$phase" == run ]]; then
  cd "$embodied"
  export PYTHONPATH="$embodied:$repo/scripts${PYTHONPATH:+:$PYTHONPATH}"
  "$python" "$repo/scripts/make_locany_v7_eval_trainer.py" --show-hash
  "$python" - <<'PY'
from inspect import signature

from make_locany_v7_eval_trainer import TARGET, use_existing_llm_adapter

source = TARGET.read_text(encoding="utf-8")
if "model_version" in signature(use_existing_llm_adapter).parameters:
    source = use_existing_llm_adapter(source, "V7 family")
else:
    source = use_existing_llm_adapter(source).replace("V8-N2", "V7 family")
target = TARGET.with_name("locany_v7_pore_balance_eval_stream.py")
compile(source, str(target), "exec")
if target.exists() and target.read_text(encoding="utf-8") != source:
    raise SystemExit(f"A different continuation trainer is already present: {target}")
target.write_text(source, encoding="utf-8")
print(f"Continuation trainer: {target}")
PY
  cd "$repo"
fi

inputs=()
for variant in "${variants[@]}"; do
  case "$variant" in
    v7) mode=none; steps=653; interval=100 ;;
    v7-g) mode=gt; steps=653; interval=100 ;;
    v7-n) mode=visual; steps=2612; interval=400 ;;
  esac
  data_dir="$data/locany_v7_pore_balance/$variant"
  variant_run="$run/$variant"
  starting_model="$repo/runs/vlm/locany_${variant//-/_}_p04_xy"
  mkdir -p "$variant_run"
  prepare_recipe "$variant"
  "$python" scripts/prepare_locany_v7_pore_balance.py "$variant"
  if [[ "$phase" != val ]]; then
    export WELDGUARD_V7_VAL_RECIPE="$data/locany_v7/$variant/val_recipe.json"
    cd "$embodied"
    # The weighted recipe only repeats rows already checked in the control.
    for recipe in "$WELDGUARD_V7_VAL_RECIPE" "$data_dir/control/train_recipe.json"; do
      PYTHONPATH="$embodied${PYTHONPATH:+:$PYTHONPATH}" "$python" "$repo/scripts/preflight_locany_v7.py" \
        --variant "$variant" --model "$starting_model" --recipe "$recipe" --max-tokens 2048 \
        2>&1 | tee -a "$variant_run/preflight.log"
    done
    cd "$repo"
  fi
  if [[ "$phase" == check ]]; then
    continue
  fi

  for arm in control 2x; do
    output="$variant_run/$arm"
    recipe="$data_dir/$arm/train_recipe.json"
    manifest="$data_dir/$arm/manifest.json"
    if [[ "$phase" == run ]]; then
      if [[ -d "$output" ]] && ! cmp -s "$manifest" "$output/data_manifest.json"; then
        echo "Existing run uses different data or is missing a manifest: $output" >&2; exit 1
      fi
      if [[ ! -f "$output/done.txt" ]]; then
        mkdir -p "$output"
        cp "$manifest" "$output/data_manifest.json"
        cd "$embodied"
        LAUNCHER=pytorch "$python" -m torch.distributed.run --nproc_per_node=1 \
          eaglevl/train/locany_v7_pore_balance_eval_stream.py \
          --model_name_or_path "$starting_model" --meta_path "$recipe" \
          --output_dir "$output" --overwrite_output_dir False \
          --max_steps "$steps" --num_train_epochs 1 \
          --block_size 4 --causal_attn False --attn_implementation sdpa \
          --freeze_llm True --freeze_backbone True --freeze_mlp False \
          --use_llm_lora 8 --use_backbone_lora 0 --vision_select_layer -1 \
          --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --gradient_accumulation_steps 1 \
          --learning_rate 2e-5 --lr_scheduler_type linear --warmup_steps 0 --warmup_ratio 0 \
          --weight_decay 0 --max_grad_norm 1 --optim adamw_torch_fused \
          --adam_beta1 0.9 --adam_beta2 0.999 --adam_epsilon 1e-8 \
          --save_strategy steps --save_steps "$interval" --save_total_limit 1 \
          --eval_strategy steps --eval_steps "$interval" --do_eval True \
          --load_best_model_at_end True --metric_for_best_model eval_loss --greater_is_better False \
          --prediction_loss_only True --eval_accumulation_steps 1 --logging_steps 10 \
          --remove_unused_columns False --bf16 True --fp16 False --seed 42 \
          --dataloader_num_workers 0 --group_by_length False --gradient_checkpointing False \
          --grad_checkpoint False --max_seq_length 2048 --max_num_tokens_per_sample 2048 \
          --max_num_tokens 2048 --packing_buffer_size 4 --do_train True \
          --deepspeed deepspeed_configs/zero_stage2_config.json --report_to none \
          --run_name "${variant}_pore_${arm}" 2>&1 | tee -a "$output/train.log"
        cd "$repo"
      fi
    fi
    [[ -f "$output/done.txt" ]] || { echo "Training incomplete: $output" >&2; exit 1; }
    cmp -s "$manifest" "$output/data_manifest.json" || {
      echo "Training data manifest differs: $output" >&2; exit 1;
    }
    "$python" scripts/summarize_locany_v7_loss.py --run "$output"
    "$python" - "$output/loss_summary.json" "$steps" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if summary["global_step"] != int(sys.argv[2]) or summary["best_metric_eval_loss"] is None:
    raise SystemExit(f"Training or checkpoint selection incomplete: {sys.argv[1]}")
PY
  done

  if [[ "$mode" == gt ]]; then
    prepare_recipe v7
  fi
  if [[ "$mode" == visual && ! -f "$data/locany_v5_visual/manifest.json" ]]; then
    "$python" scripts/prepare_locany_v5_visual.py
  fi
  scores="$variant_run/val164"
  variant_inputs=()
  for arm in original control 2x; do
    model="$variant_run/$arm"
    [[ "$arm" != original ]] || model="$starting_model"
    PYTHONPATH="$repo/scripts${PYTHONPATH:+:$PYTHONPATH}" "$python" - \
      "$variant" "$arm" "$model" "$mode" "$scores/$arm" <<'PY'
import sys
from pathlib import Path

import preview_locany_v7_nine_test as preview

variant, arm, model, mode, output = sys.argv[1:]
name = variant if arm == "original" else f"{variant}-pore-{arm}"
preview.MODELS[name] = Path(model)
sys.argv[1:] = ["--variant", name, "--mode", mode, "--split", "val",
                "--prompt-version", "P04", "--generation-mode", "slow",
                "--temperature", "0.7", "--top-p", "0.9",
                "--repetition-penalty", "1.1", "--max-new-tokens", "512",
                "--max-input-tokens", "2048", "--seed", "42", "--output", output]
preview.main()
PY
    predictions="$scores/$arm/predictions.jsonl"
    [[ "$(wc -l < "$predictions")" -eq 164 ]] || { echo "Incomplete predictions: $predictions" >&2; exit 1; }
    variant_inputs+=("$predictions")
  done
  "$python" scripts/evaluate_locany_predictions.py "${variant_inputs[@]}" \
    --iou 0.5 --output "$scores/scores.csv" | tee "$scores/scores.txt"
  inputs+=("${variant_inputs[@]}")
done

if [[ "$phase" == check ]]; then
  echo "Preflight passed for: ${variants[*]}"
else
  "$python" scripts/evaluate_locany_predictions.py "${inputs[@]}" --iou 0.5 \
    --output "$run/val164_${selection}_scores.csv" | tee "$run/val164_${selection}_scores.txt"
fi
