#!/usr/bin/env bash
# Prepare HWD on the GPU host and train the three V9 variants sequentially.
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
pilot=0
surface=0
surface_mine=mine
case "${1:-all}" in
  all) variants=(v9 v9-g v9-n) ;;
  v9|v9-g|v9-n) variants=("$1") ;;
  loc-pilot) pilot=1; variants=(v9-loc-control v9-loc-crop) ;;
  surface-mine) surface=1; variants=() ;;
  surface-mine-more) surface=1; surface_mine=mine-more; variants=() ;;
  surface-pilot) pilot=1; surface=1; variants=(v9-surface-control v9-surface-2x) ;;
  --prepare-only) variants=() ;;
  *) echo 'Usage: bash scripts/run_locany_v9_hwd.sh [all|v9|v9-g|v9-n|loc-pilot|surface-mine|surface-mine-more|surface-pilot|--prepare-only]' >&2; exit 2 ;;
esac
python="${V9_PYTHON:-$repo/.venv-vlm/bin/python}"
data="$repo/datasets/v9/hwd_811"
eagle="$repo/eagle-vlm/Embodied"
model="${V9_MODEL_PATH:-nvidia/LocateAnything-3B}"
limit="${V9_MAX_TOKENS:-4096}"

[[ -x "$python" ]] || { echo "VLM Python not found: $python" >&2; exit 1; }
python_bin="$(cd "$(dirname "$python")" && pwd)"
python="$python_bin/$(basename "$python")"
# DeepSpeed's JIT launches Ninja by name, even when Python is invoked by path.
export PATH="$python_bin:$PATH"
mkdir -p "$repo/datasets/v9"
exec 9>"$repo/datasets/v9/single_run.lock"
flock -n 9 || { echo 'A V9 job is already running in this clone.' >&2; exit 1; }
export PYTHONUNBUFFERED=1
if (( ${#variants[@]} )); then
  [[ "$limit" =~ ^[1-9][0-9]*$ ]] || { echo 'V9_MAX_TOKENS must be a positive integer.' >&2; exit 2; }
  # Reduce activations when combining rows without rejecting longer single samples.
  pack_limit=$(( limit < 2048 ? limit : 2048 ))
  [[ -f "$eagle/deepspeed_configs/zero_stage2_config.json" ]] || {
    echo "Existing LocateAnything checkout not found: $eagle" >&2; exit 1;
  }
  "$python" - <<'PY'
import sys
from importlib.util import find_spec

import torch

if not torch.cuda.is_available():
    sys.exit("CUDA unavailable")
print(torch.cuda.get_device_name(0))

from deepspeed.accelerator import get_accelerator
from deepspeed.git_version_info import accelerator_name, installed_ops
from torch.utils.cpp_extension import is_ninja_available

prebuilt = installed_ops.get("fused_adam", False) and accelerator_name == get_accelerator()._name
if not prebuilt and (find_spec("ninja") is None or not is_ninja_available()):
    sys.exit(f"DeepSpeed needs an accessible Ninja for FusedAdam. Run: {sys.executable} -m pip install ninja")
PY
fi
"$python" scripts/prepare_locany_v9_hwd.py
if (( ! ${#variants[@]} )); then
  if (( surface )); then
    "$python" scripts/prepare_locany_v9_surface_pilot.py "$surface_mine"
    "$python" scripts/prepare_locany_v9_surface_pilot.py render
  fi
  exit 0
fi

trainer_args=(--show-hash)
learning_rate=5e-5
buffer=4
fixed_validation=""
layout="pack target $pack_limit"
export WELDGUARD_V9_LOC_PILOT="$pilot"
if (( pilot )); then
  model="$repo/runs/vlm/locany_hwd_v9"
  fixed_validation="$data/v9/val_recipe.json"
  if (( surface )); then
    "$python" scripts/prepare_locany_v9_surface_pilot.py prepare
    data="$repo/datasets/v9/hwd_surface_pilot"
  else
    "$python" scripts/prepare_locany_v9_loc_pilot.py
    data="$repo/datasets/v9/hwd_loc_pilot"
  fi
  trainer_args+=(--continue-llm-lora v9-loc)
  learning_rate=2e-5
  buffer=1
  pack_limit="$limit"
  layout="one image per step"
fi
cd "$eagle"
export PYTHONPATH="$eagle${PYTHONPATH:+:$PYTHONPATH}"
"$python" "$repo/scripts/make_locany_v7_eval_trainer.py" "${trainer_args[@]}"

for variant in "${variants[@]}"; do
  recipes="$data/$variant"
  output="$repo/runs/vlm/locany_hwd_$variant"
  if [[ -f "$output/data_summary.json" ]] && ! cmp -s "$output/data_summary.json" "$data/summary.json"; then
    echo "Existing run uses different training data: $output" >&2
    exit 1
  fi
  if [[ -f "$output/done.txt" && -f "$output/loss_summary.json" ]]; then
    echo "Already completed: $output"
    continue
  fi
  if [[ ! -f "$output/done.txt" ]]; then
    mkdir -p "$output"
    steps="$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["recipes"][sys.argv[2]]["train"]["rows"])' "$data/summary.json" "$variant")"
    interval=$(( (steps + 2) / 3 ))
    check_variant="$variant"
    if (( pilot )); then
      interval=$(( steps / 2 ))
      check_variant=v9
    fi
    export WELDGUARD_V7_VAL_RECIPE="${fixed_validation:-$recipes/val_recipe.json}"
    "$python" "$repo/scripts/preflight_locany_v7.py" --variant "$check_variant" \
      --recipe "$recipes/train_recipe.json" --max-tokens "$limit" --model "$model" 2>&1 | tee -a "$output/preflight.log"
    "$python" "$repo/scripts/preflight_locany_v7.py" --variant "$check_variant" \
      --recipe "$WELDGUARD_V7_VAL_RECIPE" --max-tokens "$limit" --model "$model" 2>&1 | tee -a "$output/preflight.log"
    cp "$data/summary.json" "$output/data_summary.json"
    echo "Training ${variant^^}: $steps scheduled updates, validation every $interval steps, $layout, gradient checkpointing enabled" | tee -a "$output/train.log"
    LAUNCHER=pytorch "$python" -m torch.distributed.run --standalone --nproc_per_node=1 \
      "$repo/scripts/train_locany_v9_worker.py" \
      --model_name_or_path "$model" --meta_path "$recipes/train_recipe.json" \
      --output_dir "$output" --overwrite_output_dir False \
      --max_steps "$steps" --num_train_epochs 1 --block_size 4 --causal_attn False --attn_implementation sdpa \
      --freeze_llm True --freeze_backbone True --freeze_mlp False --use_llm_lora 8 --use_backbone_lora 0 \
      --vision_select_layer -1 --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
      --gradient_accumulation_steps 1 --learning_rate "$learning_rate" --lr_scheduler_type linear \
      --warmup_steps 0 --warmup_ratio 0 --weight_decay 0 --max_grad_norm 1 \
      --optim adamw_torch_fused --adam_beta1 0.9 --adam_beta2 0.999 --adam_epsilon 1e-8 \
      --save_strategy steps --save_steps "$interval" --save_total_limit 3 \
      --eval_strategy steps --eval_steps "$interval" --do_eval True \
      --load_best_model_at_end True --metric_for_best_model eval_loss --greater_is_better False \
      --prediction_loss_only True --eval_accumulation_steps 1 --logging_steps 10 --remove_unused_columns False \
      --bf16 True --fp16 False --seed 42 --dataloader_num_workers 0 --group_by_length False \
      --gradient_checkpointing False --grad_checkpoint True --max_seq_length "$limit" \
      --max_num_tokens_per_sample "$limit" --max_num_tokens "$pack_limit" --packing_buffer_size "$buffer" --do_train True \
      --deepspeed deepspeed_configs/zero_stage2_config.json --report_to none --run_name "${variant^^}" \
      2>&1 | tee -a "$output/train.log"
  fi
  "$python" "$repo/scripts/summarize_locany_v7_loss.py" --run "$output"
done

if (( pilot )); then
  cd "$repo"
  if (( surface )); then
    "$python" scripts/evaluate_locany_v9_hwd.py --compare-surface-pilot
  else
    "$python" scripts/evaluate_locany_v9_hwd.py --compare-loc-pilot
  fi
fi
