#!/usr/bin/env bash
# OAR *deploy* job for Aulvero v1 (runs on the Luxembourg frontend).
#
#   oarsub -t deploy -q default -p "cluster='larochette'" -l host=7,walltime=14:00:00 \
#          -r '2026-12-10 19:00:00' -n aulvero-v1 \
#          -O ~/aulvero-logs/aulvero-v1.%jobid%.out -E ~/aulvero-logs/aulvero-v1.%jobid%.err \
#          ~/aulvero-train/scripts/g5k/job_v1.sh
#
# Why deploy: in the standard larochette environment (Debian 13, in-kernel amdgpu) HIP IPC
# fails (hipIpcGetMemHandle: invalid argument), so RCCL cannot run more than one process per
# node. The ubuntu2404-rocm image ships AMD's amdgpu driver + ROCm 7.0, where IPC works
# (4-GPU all-reduce ~21 GB/s). Steps: deploy the image on every node (~6 min, failed nodes are
# retried once and otherwise dropped), start scripts/g5k/run_v1.oar.sh on the first node
# (detached; it reaches the others with ssh), and wait for it, keeping the OAR job alive.
set -uo pipefail
REPO="${REPO:-$HOME/aulvero-train}"
START=$(date +%s)
JOB_END=$((START + ${OAR_JOB_WALLTIME_SECONDS:-50400} - ${END_MARGIN_S:-180}))
RUN="${RUN:-v1-$(date +%Y%m%d-%H%M)}"
LOG_ROOT="$HOME/aulvero-logs/$RUN"
mkdir -p "$LOG_ROOT"
exec > >(tee -a "$LOG_ROOT/deploy.log") 2>&1
echo "[$(date '+%F %T')] job ${OAR_JOB_ID:-?} run=$RUN end=$(date -d @"$JOB_END" '+%F %T')"

ENV_NAME="${ENV_NAME:-ubuntu2404-rocm}"
sort -u "$OAR_NODEFILE" > "$LOG_ROOT/nodes.all"
cp "$LOG_ROOT/nodes.all" "$LOG_ROOT/nodes.todo"
: > "$LOG_ROOT/nodes.ok"
for attempt in 1 2; do
  [[ -s "$LOG_ROOT/nodes.todo" ]] || break
  kadeploy3 -e "$ENV_NAME" -f "$LOG_ROOT/nodes.todo" -k \
    --output-ok-nodes "$LOG_ROOT/ok.$attempt" --output-ko-nodes "$LOG_ROOT/ko.$attempt" | tail -n 5
  cat "$LOG_ROOT/ok.$attempt" >> "$LOG_ROOT/nodes.ok" 2>/dev/null
  cp "$LOG_ROOT/ko.$attempt" "$LOG_ROOT/nodes.todo" 2>/dev/null || : > "$LOG_ROOT/nodes.todo"
done
sort -u -o "$LOG_ROOT/nodes.ok" "$LOG_ROOT/nodes.ok"
mapfile -t OK < "$LOG_ROOT/nodes.ok"
echo "[$(date '+%F %T')] deployed: ${#OK[@]}/$(wc -l < "$LOG_ROOT/nodes.all") nodes: ${OK[*]}"
(( ${#OK[@]} > 0 )) || { echo "no node deployed"; exit 1; }

SSH=(ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR)
for n in "${OK[@]}"; do  # sshd ready + GPUs visible
  "${SSH[@]}" "$USER@$n" "rocm-smi --showproductname | grep -c 'Card Series'" || echo "warning: $n not ready"
done

DRIVER="${OK[0]}"
# "cd ... ; ... &" and not "cd ... && ... &": the latter backgrounds the whole list in a subshell
# that keeps ssh's output open, so ssh would block until the pipeline ends.
"${SSH[@]}" -n "$USER@$DRIVER" "cd $REPO || exit 1; \
  RUN='$RUN' JOB_END=$JOB_END OAR_NODEFILE='$LOG_ROOT/nodes.ok' OAR_JOB_ID='${OAR_JOB_ID:-}' \
  RSH='ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR' \
  SRC_DATA='${SRC_DATA:-}' SMALL_NODES='${SMALL_NODES:-}' SMALL_MODEL='${SMALL_MODEL:-}' MEDIUM_MODEL='${MEDIUM_MODEL:-}' \
  SCALE='${SCALE:-1}' PRE_SETS='${PRE_SETS:-}' RL_SETS='${RL_SETS:-}' \
  setsid nohup scripts/g5k/run_v1.oar.sh > $LOG_ROOT/driver.out 2>&1 < /dev/null &"
echo "[$(date '+%F %T')] pipeline started on $DRIVER; waiting (logs: $LOG_ROOT)"
while (( $(date +%s) < JOB_END + 120 )); do
  [[ -f "$LOG_ROOT/DONE" ]] && { echo "[$(date '+%F %T')] pipeline finished"; break; }
  sleep 60
done
cat "$LOG_ROOT"/*/eval/summary.md 2>/dev/null
