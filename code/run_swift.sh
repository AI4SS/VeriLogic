#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?merged structured initialization}" "${TRAIN:?prepared JSONL}" "${OUT:?new checkpoint root}"
ROOT=$(cd "$(dirname "$0")" && pwd)
[[ ! -e "$OUT" ]] || { echo "Refusing existing checkpoint directory: $OUT" >&2; exit 2; }
export HF_HUB_OFFLINE=1 WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false
launch=("${PYTHON:-python}")
case "${PROFILE:-smoke}" in
 smoke) schedule=(--num_generations 4 --gradient_accumulation_steps 4 --temperature 0.8
          --max_length 2048 --max_completion_length 320 --max_steps 1 --save_steps 1);;
 paper|paper-single) gas=16
          if [[ "$PROFILE" == paper ]]; then
            gas=8
            launch+=(-m torch.distributed.run --standalone --nproc-per-node=2)
          fi
          schedule=(--num_generations 8 --gradient_accumulation_steps "$gas" --temperature 0.7
          --max_length 8192 --max_completion_length 4096 --num_train_epochs 3 --save_strategy epoch);;
 *) echo "PROFILE must be smoke, paper or paper-single" >&2; exit 2;;
esac
exec "${launch[@]}" "$ROOT/run_swift.py" --rlhf_type grpo --model "$MODEL" \
 --dataset "$TRAIN" --model_type "${MODEL_TYPE:-qwen3}" --template "${TEMPLATE:-qwen3}" --tuner_type lora \
 --lora_rank 16 --lora_alpha 32 --target_modules all-linear --torch_dtype bfloat16 \
 --use_vllm false --padding_free false --attn_impl sdpa --gradient_checkpointing true \
 --reward_funcs psar_global --per_device_train_batch_size 2 --top_k 0 "${schedule[@]}" \
 --learning_rate 1e-5 --beta 0.04 --warmup_ratio 0 --loss_type grpo \
 --remove_unused_columns false --logging_steps 1 \
 --split_dataset_ratio 0 --eval_strategy no --report_to none --dataloader_num_workers 0 \
 --output_dir "$OUT" --seed 42 --data_seed 42 "$@"
