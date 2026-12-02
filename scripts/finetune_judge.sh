#!/bin/bash
# Train decoder LoRA and protocol-token rows from prepared judge manifests.
set -euo pipefail
: "${BASE_MODEL_PATH:?Set BASE_MODEL_PATH}"
: "${PRODUCTION_CHECKPOINT:?Set PRODUCTION_CHECKPOINT}"
: "${TRAIN_JSONL:?Set TRAIN_JSONL to a prepared judge manifest}"
: "${VAL_JSONL:?Set VAL_JSONL to a prepared judge manifest}"
: "${OUT_DIR:?Set a new judge output directory}"
# Resolve paths from the caller's directory before changing to src/MegaASR.
abs_path() { case "$1" in /*) printf '%s' "$1" ;; *) printf '%s/%s' "$PWD" "$1" ;; esac; }
existing_abs_path() { if [[ -e "$1" ]]; then abs_path "$1"; else printf '%s' "$1"; fi; }  # keeps hub IDs
abs_data_spec() {  # "a.jsonl:0.8,b.jsonl" -> absolute paths, weights kept
  local item out='' sep=''
  local -a items
  IFS=',' read -ra items <<< "$1"
  for item in "${items[@]}"; do
    if [[ "$item" =~ ^(.+):([0-9.eE+-]+)$ ]]; then
      item="$(abs_path "${BASH_REMATCH[1]}"):${BASH_REMATCH[2]}"
    else
      item=$(abs_path "$item")
    fi
    out+="$sep$item"; sep=','
  done
  printf '%s' "$out"
}
BASE_MODEL_PATH=$(existing_abs_path "$BASE_MODEL_PATH")
PRODUCTION_CHECKPOINT=$(existing_abs_path "$PRODUCTION_CHECKPOINT")
TRAIN_JSONL=$(abs_data_spec "$TRAIN_JSONL")
VAL_JSONL=$(abs_data_spec "$VAL_JSONL")
OUT_DIR=$(abs_path "$OUT_DIR")
cd "$(dirname "${BASH_SOURCE[0]}")/../src/MegaASR"
mkdir -p "$OUT_DIR"
args=()
if [[ -n "${RESUME_FROM:-}" ]]; then args+=(--resume_from "$(existing_abs_path "$RESUME_FROM")"); fi
torchrun --nproc_per_node="${NPROC_PER_NODE:-1}" --master_port="${MASTER_PORT:-29521}" A2S-SFT/finetune.py \
  --model_path "$BASE_MODEL_PATH" --merge_lora_into_base_from "$PRODUCTION_CHECKPOINT" \
  --train_file "$TRAIN_JSONL" --eval_file "$VAL_JSONL" --output_dir "$OUT_DIR" \
  --use_fusion 1 --fusion_type early_conv --collator action_mix \
  --action_training 1 --action_format action_judge_v1 \
  --action_label_checkpoint "$PRODUCTION_CHECKPOINT" --action_wer_threshold "${WER_THRESHOLD:-0.75}" \
  --action_token_lr "${ACTION_TOKEN_LR:-1e-5}" --action_reject_weight "${ACTION_REJECT_WEIGHT:-0}" \
  --quality_feature_mode none --padding_side left --language English \
  --ft_params '{"encoder":{"ft_mode":"freeze","lr":0},"fusion":{"ft_mode":"freeze","lr":0},"aligner":{"ft_mode":"freeze","lr":0},"llm":{"ft_mode":"lora","lr":1e-5,"lora_r":8,"lora_alpha":16}}' \
  --batch_size "${BATCH_SIZE:-2}" --grad_acc "${GRAD_ACC:-1}" --epochs "${EPOCHS:-20}" \
  --save_steps "${SAVE_STEPS:-40}" --save_total_limit 5 --warmup_ratio 0.03 --weight_decay 0.01 \
  --report_to none ${args[@]+"${args[@]}"} 2>&1 | tee -a "$OUT_DIR/train.log"  # bash 3.2 safe
