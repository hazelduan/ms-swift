#!/usr/bin/env bash
# Use four idle devices. For RL, install a compatible Ray sampler and set a separate teacher or reward.
set -euo pipefail
export USE_SWIFT_V5=1
: "${MODEL:?local Qwen3.5 MoE checkpoint}" "${DATASET:?local dataset with completed responses}"
mode=${1:-sft}
ep=${EP_SIZE:-2}
out=${OUTPUT_DIR:-output/v5-ep}/${mode}-ep${ep}-${EXPERT_COMPUTE:-fsdpturbo}-${TOKEN_DISPATCHER:-native}
config=$(printf '{"expert_parallel":{"enabled":true,"ep_size":%d,"expert_compute":"%s","token_dispatcher":"%s"}}' \
    "$ep" "${EXPERT_COMPUTE:-fsdpturbo}" "${TOKEN_DISPATCHER:-native}")
common=(--backend hf --model "$MODEL" --dataset "$DATASET" --fsdp fsdp2 --fsdp_config "$config"
    --parallel_spec dp4 --torch_dtype bfloat16 --attn_impl eager --tuner full
    --per_device_train_batch_size 4 --gradient_accumulation_steps 1 --max_length 512
    --max_steps 4 --logging_steps 1 --save_steps 2 --output_dir "$out")
case "$mode" in
    sft)
        NPROC_PER_NODE=4 swift sft --mode local "${common[@]}"
        ;;
    gkd)
        : "${TEACHER:?independent teacher with the same tokenizer}"
        swift rl --mode ray --rlhf_type gkd --teacher_backend model --teacher_model "$TEACHER" \
            --lmbda "${LMBDA:-0}" --sampler_mode colocate --num_generations 1 "${common[@]}"
        ;;
    ppo)
        : "${REWARD:?trained scalar reward checkpoint with the same tokenizer}"
        swift rl --mode ray --rlhf_type ppo --orm "$REWARD" --ref_model "$MODEL" \
            --sampler_mode colocate --num_generations 2 "${common[@]}"
        ;;
    *) echo 'Expected sft, gkd or ppo' >&2; exit 2 ;;
esac
