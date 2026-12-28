#!/usr/bin/env bash
# SFT uses four devices. RL needs Ray, a sampler and additional devices for independent roles.
# TUNER=lora bash fsdpturbo.sh grpo   # set MODEL and DATASET, include solutions for accuracy
set -euo pipefail
export USE_SWIFT_V5=1
: "${MODEL:?local compatible HF MoE checkpoint}" "${DATASET:?local dataset for the selected task}"
mode=${1:-sft}
ep=${EP_SIZE:-2}
tuner=${TUNER:-full}
tuning=(--tuner "$tuner")
case "$tuner" in
    full) ;;
    lora) tuning+=(--target_modules q_proj v_proj --lora_rank 4 --lora_alpha 8) ;;
    *) echo 'Expected TUNER=full or TUNER=lora' >&2; exit 2 ;;
esac
out=${OUTPUT_DIR:-output/v5-ep}/${mode}-${tuner}-ep${ep}-${EXPERT_COMPUTE:-fsdpturbo}-${TOKEN_DISPATCHER:-native}
config=$(printf '{"expert_parallel":{"enabled":true,"ep_size":%d,"expert_compute":"%s","token_dispatcher":"%s"}}' \
    "$ep" "${EXPERT_COMPUTE:-fsdpturbo}" "${TOKEN_DISPATCHER:-native}")
common=(--backend hf --model "$MODEL" --dataset "$DATASET" --fsdp fsdp2 --fsdp_config "$config"
    --parallel_spec dp4 --torch_dtype bfloat16 --attn_impl eager "${tuning[@]}"
    --per_device_train_batch_size 4 --gradient_accumulation_steps 1 --max_length 512
    --max_steps 4 --logging_steps 1 --save_steps 2 --output_dir "$out")
case "$mode" in
    sft)
        NPROC_PER_NODE=4 swift sft --mode local "${common[@]}"
        ;;
    grpo)
        swift rl --mode ray --rlhf_type grpo --orm "${REWARD:-accuracy}" --beta 0 \
            --sampler_mode colocate --num_generations 2 "${common[@]}"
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
    *) echo 'Expected sft, grpo, gkd or ppo' >&2; exit 2 ;;
esac
