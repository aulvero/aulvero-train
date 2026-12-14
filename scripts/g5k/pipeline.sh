#!/usr/bin/env bash
# One model, end to end, on a group of Grid'5000 nodes (4 GPUs each):
#   pre-training -> SFT -> DPO -> GRPO -> Hugging Face export -> evaluation.
#
#   scripts/g5k/pipeline.sh <model> <master_port> <job_end_unix> <node1> [node2 ...]
#
# Called by scripts/g5k/run_v1.oar.sh. Every stage gets a hard deadline derived from the end
# of the reservation, so a slow or failed stage never eats the next one's time; a failed stage
# is retried (pre-training resumes from its last checkpoint) or skipped, and the next stage
# starts from the newest checkpoint that exists. Environment knobs (all optional):
#   RUN_DIR      logs + status (default ~/aulvero-logs/<run>/<model>)
#   DATA_DIR     node-local copy of the pre-training token files
#   SCALE        multiply every stage budget (rehearsals use small values)
#   PRE_SETS / SFT_SETS / RL_SETS   extra "--set KEY=VALUE" overrides, one per line (rehearsals)
set -uo pipefail
as_set_args() {  # "a=1\nb=2" -> --set a=1 --set b=2 (one array element per word)
  local line
  while IFS= read -r line; do [[ -n "$line" ]] && printf '%s\0%s\0' --set "$line"; done <<< "${1:-}"
}
mapfile -d '' -t PRE_SETS < <(as_set_args "${PRE_SETS:-}")
mapfile -d '' -t SFT_SETS < <(as_set_args "${SFT_SETS:-}")
mapfile -d '' -t RL_SETS < <(as_set_args "${RL_SETS:-}")

MODEL="$1"; PORT="$2"; JOB_END="$3"; shift 3
NODES=("$@")
N=${#NODES[@]}
MASTER="${NODES[0]}"
REPO="${REPO:-$HOME/aulvero-train}"
VENV="${VENV:-$HOME/aulvero-venv-u24}"
# Deploy jobs (ubuntu2404-rocm image) reach nodes with ssh; standard-environment jobs use oarsh.
RSH="${RSH:-oarsh}"
RUN_DIR="${RUN_DIR:-$HOME/aulvero-logs/manual/$MODEL}"
DATA_DIR="${DATA_DIR:-$REPO/data/packed/aulvero-v1}"
CKPT="${CKPT_ROOT:-$REPO/checkpoints}/$MODEL"
# Another config for the same model (e.g. configs/heron-500m-1node.yaml: same batches on fewer GPUs).
CONFIG="${CONFIG:-configs/$MODEL.yaml}"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
SCALE="${SCALE:-1}"
mkdir -p "$RUN_DIR"
cd "$REPO"

# Minutes kept free at the end of the reservation for each later stage (x SCALE).
budget() { python3 -c "print(int($1 * 60 * $SCALE))"; }
# Each can be overridden in minutes (T_EVAL_MIN, T_RL_MIN, T_DPO_MIN, T_SFT_MIN) for longer jobs.
T_EVAL=$(budget "${T_EVAL_MIN:-22}")   # export + evaluation
T_RL=$(budget "${T_RL_MIN:-55}")       # GRPO
T_DPO=$(budget "${T_DPO_MIN:-30}")     # DPO
T_SFT=$(budget "${T_SFT_MIN:-50}")     # SFT
END_EVAL=$((JOB_END - $(budget 4)))
END_RL=$((JOB_END - T_EVAL))
END_DPO=$((END_RL - T_RL))
END_SFT=$((END_DPO - T_DPO))
END_PRE=$((END_SFT - T_SFT))

log() { echo "[$(date '+%F %T')] [$MODEL] $*" | tee -a "$RUN_DIR/pipeline.log"; }
log "nodes=${NODES[*]} master=$MASTER port=$PORT"
log "deadlines: pretrain $(date -d @$END_PRE +%T) sft $(date -d @$END_SFT +%T) dpo $(date -d @$END_DPO +%T) rl $(date -d @$END_RL +%T) eval $(date -d @$END_EVAL +%T)"

# Inter-node traffic: RoCE (NCCL_IB_DISABLE=0, irdma on the E810 NICs) measured +9% training
# throughput over TCP sockets on 2 nodes. A failed pre-training attempt falls back to TCP.
IB_DISABLE="${NCCL_IB_DISABLE:-0}"
ENVSETUP="source $VENV/bin/activate; cd $REPO; \
export NCCL_SOCKET_IFNAME=^lo,docker0 NCCL_IB_DISABLE=__IBD__ \
TORCH_NCCL_ASYNC_ERROR_HANDLING=1 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false \
HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=/tmp/aulvero-inductor-$MODEL"

kill_group() {  # every node of this group runs only this pipeline's processes
  for node in "${NODES[@]}"; do
    $RSH "$node" "pkill -u $USER -f 'torchrun.*--master_port=$PORT'; sleep 3; \
      pkill -9 -u $USER -f '(pretrain/train|finetune/sft|posttrain/dpo|posttrain/grpo)\.py'" >/dev/null 2>&1 || true
  done
}

# run_stage <name> <deadline> <script> [args...]: torchrun on every node of the group.
run_stage() {
  local name="$1" deadline="$2" script="$3"; shift 3
  local timeout_s=$((deadline - $(date +%s) + 60))
  if (( timeout_s < 120 )); then log "$name: no time left, skipped"; return 3; fi
  log "$name: start ($((timeout_s / 60)) min budget) $script $*"
  local args
  args=$(printf '%q ' "$@")
  local pids=()
  for i in "${!NODES[@]}"; do
    $RSH "${NODES[$i]}" "${ENVSETUP/__IBD__/$IB_DISABLE}; \
      timeout --signal=TERM --kill-after=60 $timeout_s torchrun --nnodes=$N --node_rank=$i --nproc_per_node=$GPUS_PER_NODE \
      --master_addr=$MASTER --master_port=$PORT $script $args --deadline $deadline" \
      > "$RUN_DIR/$name.node$i.log" 2>&1 &
    pids+=($!)
  done
  local rc=0 failed=0
  while :; do
    local alive=0
    for idx in "${!pids[@]}"; do
      local pid=${pids[$idx]}
      if kill -0 "$pid" 2>/dev/null; then alive=1; continue; fi
      wait "$pid"; local r=$?
      unset 'pids[idx]'
      if (( r != 0 )); then rc=$r; failed=1; fi
    done
    if (( failed )) && (( alive )); then
      log "$name: a node failed (rc=$rc), stopping the others"
      kill_group; sleep 5
      for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null; done
      break
    fi
    (( alive )) || break
    sleep 10
  done
  kill_group
  log "$name: end rc=$rc"
  return $rc
}

latest() { for f in "$@"; do [[ -f "$f" ]] && { echo "$f"; return 0; }; done; return 1; }

# ---------------------------------------------------------------- pre-training (resumable)
attempt=0
while [[ ! -f "$CKPT/pretrain/final.pt" ]]; do
  attempt=$((attempt + 1))
  if (( $(date +%s) > END_PRE - 600 )) || (( attempt > 6 )); then
    log "pretrain: giving up after $attempt attempts"; break
  fi
  if (( attempt > 1 )) && [[ "$IB_DISABLE" != 1 ]]; then
    IB_DISABLE=1; log "pretrain: falling back to TCP sockets for inter-node traffic"
  fi
  # shellcheck disable=SC2086
  # Global batch = 16 sequences x 2048 tokens x GPUs x 2 accumulation steps, whatever the
  # number of nodes (3 nodes: 786,432 tokens; 4 nodes: 1,048,576). PRE_SETS can override.
  run_stage "pretrain-$attempt" "$END_PRE" pretrain/train.py --config "$CONFIG" \
    --resume auto --data-dir "$DATA_DIR" --out-dir "$CKPT/pretrain" \
    --set "global_batch_tokens=$((16 * 2048 * 4 * N * 2))" "${PRE_SETS[@]}" || sleep 20
done
BASE=$(latest "$CKPT/pretrain/final.pt" "$(ls -1 "$CKPT"/pretrain/step-*.pt 2>/dev/null | tail -n 1)") || {
  log "no pre-trained checkpoint: stopping"; exit 1; }
log "base checkpoint: $BASE"

# ---------------------------------------------------------------- post-training
run_stage sft "$END_SFT" finetune/sft.py --config "$CONFIG" --init "$BASE" \
  --out-dir "$CKPT/sft" "${SFT_SETS[@]}"
SFT=$(latest "$CKPT/sft/final.pt") || SFT=""
if [[ -n "$SFT" ]]; then
  run_stage dpo "$END_DPO" posttrain/dpo.py --config "$CONFIG" --init "$SFT" --out-dir "$CKPT/dpo"
  POL=$(latest "$CKPT/dpo/final.pt" "$SFT")
  run_stage rl "$END_RL" posttrain/grpo.py --config "$CONFIG" --init "$POL" \
    --out-dir "$CKPT/rl" "${RL_SETS[@]}"
fi
FINAL=$(latest "$CKPT/rl/final.pt" "$CKPT/dpo/final.pt" "$CKPT/sft/final.pt") || FINAL=""
log "instruct checkpoint: ${FINAL:-none}"

# ---------------------------------------------------------------- export + evaluation (master node)
EXPORT_ROOT="${EXPORT_ROOT:-$REPO/exports}"
$RSH "$MASTER" "${ENVSETUP/__IBD__/1}; \
  python scripts/export_hf.py --checkpoint $BASE --output $EXPORT_ROOT/$MODEL-base; \
  if [ -n '$FINAL' ]; then python scripts/export_hf.py --checkpoint $FINAL --output $EXPORT_ROOT/$MODEL-instruct; fi" \
  > "$RUN_DIR/export.log" 2>&1 && log "exported to $EXPORT_ROOT" || log "export failed (see export.log)"

EVAL_REPO="${EVAL_REPO:-$HOME/aulvero-eval}"
if [[ -x "$EVAL_REPO/run_eval.sh" ]]; then
  t=$((END_EVAL - $(date +%s)))
  if (( t > 120 )); then
    $RSH "$MASTER" "source $VENV/bin/activate; export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1; \
      timeout $t $EVAL_REPO/run_eval.sh $EXPORT_ROOT/$MODEL-instruct $EXPORT_ROOT/$MODEL-base $RUN_DIR/eval" \
      > "$RUN_DIR/eval.log" 2>&1 && log "evaluation done" || log "evaluation incomplete (see eval.log)"
  fi
fi
log "pipeline finished"
