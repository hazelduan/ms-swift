#!/usr/bin/env bash
# Qwen3-VL VisualWebInstruct LoRA. Run once per host in an initialized Ascend environment.
set -eo pipefail
HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
SWIFT_ROOT="$(cd -- "$HERE/../../../.." && pwd)"
FSDPTURBO_ROOT=${FSDPTURBO_ROOT:-"$SWIFT_ROOT/../FSDPTurbo"}
MODEL_DIR=${MODEL_DIR:-/models/Qwen3-VL-8B-Instruct}
DATASET=${DATASET:-/data/VisualWebInstruct/visual-32768.jsonl}
OUTPUT_DIR=${OUTPUT_DIR:-"$PWD/runs/8b-dual"}
CACHE_DIR=${CACHE_DIR:-"$PWD/cache/8b-dual"}
MAX_STEPS=${MAX_STEPS:-20}
MASTER_PORT=${MASTER_PORT:-29520}
NODE_RANK=${NODE_RANK:?Set NODE_RANK to 0 or 1}
MASTER_ADDR=${MASTER_ADDR:?Set MASTER_ADDR to the first host address}
export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:?Set the local HCCL interface}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}
[[ "$NODE_RANK" == 0 || "$NODE_RANK" == 1 ]] || { echo "Invalid NODE_RANK" >&2; exit 2; }
[[ -d "$FSDPTURBO_ROOT/fsdp_turbo" ]] || { echo "Set FSDPTURBO_ROOT to the qwen3_vl checkout" >&2; exit 2; }
export PYTHONPATH="$SWIFT_ROOT:$FSDPTURBO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TORCH_GLOO_LAZY_INIT=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 MAX_PIXELS=1048576
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MAX_JOBS=2
export HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=900
export HCCL_HOST_SOCKET_PORT_RANGE=auto HCCL_NPU_SOCKET_PORT_RANGE=auto
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False,garbage_collection_threshold:0.9
export ASCEND_PROCESS_LOG_PATH="$OUTPUT_DIR/ascend/node${NODE_RANK}"
mkdir -p "$OUTPUT_DIR" "$CACHE_DIR" "$ASCEND_PROCESS_LOG_PATH"
LENGTH_FILE="$CACHE_DIR/lengths.node${NODE_RANK}.json"
LOG="$OUTPUT_DIR/train.node${NODE_RANK}.log"
[[ ! -e "$LOG" ]] || { echo "Choose a fresh OUTPUT_DIR to avoid mixing training logs" >&2; exit 2; }

# Preprocessing and training use the same tokenization and LoRA arguments.
ARGS=(
  --model "$MODEL_DIR"
  --dataset "$DATASET"
  --model_type qwen3_vl
  --template qwen3_vl
  --lazy_tokenize true
  --truncation_strategy delete
  --torch_dtype bfloat16
  --attn_impl eager
  --enable_npu_model_patch false
  --tp_size 1
  --ep_size 1
  --efsdp_size 1
  --cp_size 1
  --fsdp_implementation native
  --ep_dispatcher eager
  --offload_params false
  --forward_prefetch 1
  --backward_prefetch 1
  --gradient_checkpointing false
  --vit_gradient_checkpointing false
  --freeze_llm false
  --freeze_vit true
  --freeze_aligner true
  --tuner_type lora
  --lora_rank 16
  --lora_alpha 32
  --lora_dropout 0
  --target_regex '(?:.*\.)?language_model\.layers\.(?:12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31|32|33|34|35)\.(?:self_attn|mlp)\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'
  --per_device_train_batch_size 72
  --max_length 32768
  --gradient_accumulation_steps 1
  --learning_rate 1e-5
  --logging_steps 1
  --save_strategy no
  --eval_strategy no
  --split_dataset_ratio 0
  --dataloader_num_workers 2
  --dataset_num_proc 1
  --add_version false
  --report_to none
)
if [[ ! -f "$LENGTH_FILE" ]]; then
  env -u NPROC_PER_NODE -u NNODES -u NODE_RANK -u RANK -u LOCAL_RANK -u WORLD_SIZE \
    python "$HERE/measure_dataset_lengths.py" "$LENGTH_FILE" "${ARGS[@]}" \
    --output_dir "$CACHE_DIR/prepare.node${NODE_RANK}" --use_cpu true --fsdp_size 1 --max_steps 1
fi

NPROC_PER_NODE=8 NNODES=2 NODE_RANK="$NODE_RANK" MASTER_ADDR="$MASTER_ADDR" MASTER_PORT="$MASTER_PORT" \
  swift fsdpturbo sft "${ARGS[@]}" \
    --output_dir "$OUTPUT_DIR" --max_steps "$MAX_STEPS" --fsdp_size 2 \
    --qwen3_vl_mfu_profile 8b-dual --qwen3_vl_length_file "$LENGTH_FILE" 2>&1 | tee "$LOG"
