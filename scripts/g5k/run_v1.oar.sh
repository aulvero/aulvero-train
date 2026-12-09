#!/usr/bin/env bash
# Aulvero v1: train the small and the medium model in one Grid'5000 reservation.
#
# Started by scripts/g5k/job_v1.sh (the OAR deploy job) on the first deployed node, with
# RSH=ssh, JOB_END and OAR_NODEFILE set. In a standard-environment job it can run directly
# (RSH defaults to oarsh), but there RCCL only works with one process per node.
#
# larochette = 7 nodes x 4 AMD Instinct MI210 (64 GB), 25 GbE between nodes. The first
# SMALL_NODES nodes train Kestrel-250M, the others Heron-500M, at the same time and
# independently (no traffic between the two groups). Each group runs
# scripts/g5k/pipeline.sh: pre-training (until ~3 h before the end), SFT, DPO, GRPO,
# export, evaluation. Logs: ~/aulvero-logs/<run>/{small,medium}/.
set -uo pipefail
REPO="${REPO:-$HOME/aulvero-train}"
cd "$REPO"
START=$(date +%s)
JOB_END="${JOB_END:-$((START + ${OAR_JOB_WALLTIME_SECONDS:-50400} - ${END_MARGIN_S:-120}))}"
export RSH="${RSH:-oarsh}"
RUN="${RUN:-v1-$(date +%Y%m%d-%H%M)}"
RUN_ROOT="$HOME/aulvero-logs/$RUN"
# Checkpoints and exports are per run: a rehearsal never looks like a finished stage.
export CKPT_ROOT="${CKPT_ROOT:-$HOME/aulvero-runs/$RUN/checkpoints}"
export EXPORT_ROOT="${EXPORT_ROOT:-$HOME/aulvero-runs/$RUN/exports}"
mkdir -p "$RUN_ROOT" "$CKPT_ROOT" "$EXPORT_ROOT"
exec > >(tee -a "$RUN_ROOT/job.log") 2>&1

mapfile -t NODES < <(sort -u "$OAR_NODEFILE")
# Pre-training needs global_batch_tokens divisible by micro_batch*seq_len*GPUs (4 GPUs a node):
# Heron-500M works on 1, 2, 4 or 8 nodes, Kestrel-250M on 1, 2, 3 or 6. The medium group gets
# the largest power of two below the node count, the small group the rest:
# 7 -> 3+4, 6 -> 2+4, 5 -> 1+4, 4 -> 2+2, 3 -> 1+2, 2 -> 1+1, 1 -> small only.
if [[ -z "${SMALL_NODES:-}" ]]; then
  medium_n=1
  while (( medium_n * 2 <= ${#NODES[@]} - 1 )); do medium_n=$((medium_n * 2)); done
  SMALL_NODES=$(( ${#NODES[@]} >= 2 ? ${#NODES[@]} - medium_n : 1 ))
fi
SMALL_MODEL="${SMALL_MODEL:-kestrel-250m}"
MEDIUM_MODEL="${MEDIUM_MODEL:-heron-500m}"
SMALL=("${NODES[@]:0:$SMALL_NODES}")
MEDIUM=("${NODES[@]:$SMALL_NODES}")
echo "[$(date '+%F %T')] job $OAR_JOB_ID run=$RUN end=$(date -d @"$JOB_END" '+%F %T')"
echo "small  ($SMALL_MODEL): ${SMALL[*]}"
echo "medium ($MEDIUM_MODEL): ${MEDIUM[*]}"
git -C "$REPO" rev-parse HEAD 2>/dev/null | sed 's/^/commit /'

# ---- stage the pre-training data on every node's local SSD (random reads stay local)
SRC_DATA="${SRC_DATA:-$REPO/data/packed/aulvero-v1}"
LOCAL_DATA=/tmp/aulvero-data
[[ -f "$SRC_DATA/manifest.json" ]] || { echo "missing $SRC_DATA/manifest.json"; exit 1; }
pids=()
for n in "${NODES[@]}"; do
  $RSH "$n" "mkdir -p $LOCAL_DATA && rsync -aL $SRC_DATA/ $LOCAL_DATA/ && echo \$(hostname) staged \$(du -sh $LOCAL_DATA | cut -f1)" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || echo "staging failed on one node (pid $p)"; done
echo "[$(date '+%F %T')] data staged"

# ---- both pipelines in parallel
RUN_DIR="$RUN_ROOT/small" DATA_DIR="$LOCAL_DATA" \
  "$REPO/scripts/g5k/pipeline.sh" "$SMALL_MODEL" 29500 "$JOB_END" "${SMALL[@]}" &
P1=$!
if (( ${#MEDIUM[@]} > 0 )); then
  RUN_DIR="$RUN_ROOT/medium" DATA_DIR="$LOCAL_DATA" \
    "$REPO/scripts/g5k/pipeline.sh" "$MEDIUM_MODEL" 29600 "$JOB_END" "${MEDIUM[@]}" &
  P2=$!
  wait "$P2"; echo "medium pipeline exit $?"
fi
wait "$P1"; echo "small pipeline exit $?"

echo "[$(date '+%F %T')] done. Summaries:"
touch "$RUN_ROOT/DONE"
cat "$RUN_ROOT"/*/eval/summary.md 2>/dev/null
grep -h "Greedy eval after RL" "$RUN_ROOT"/*/rl.node0.log 2>/dev/null
