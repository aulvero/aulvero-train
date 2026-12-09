#!/usr/bin/env bash
# Rehearse run_v1.oar.sh end to end with small time budgets (inside an OAR job).
#
#   OAR_JOB_ID=<job> scripts/g5k/rehearsal.sh <minutes> <small_nodes> <node> [node ...]
#
# Uses ~/aulvero-testdata (a few shards per source) and writes to a separate run directory
# (~/aulvero-runs/rehearsal-*), so nothing it produces can be mistaken for the real run.
set -euo pipefail
MINUTES="$1"; SMALL_NODES="$2"; shift 2
NODEFILE=$(mktemp)
printf '%s\n' "$@" > "$NODEFILE"
export OAR_NODEFILE="$NODEFILE" OAR_JOB_WALLTIME_SECONDS=$((MINUTES * 60)) SMALL_NODES
export RUN="rehearsal-$(date +%m%d-%H%M)" SCALE="${SCALE:-0.15}" END_MARGIN_S=60
if [[ -z "${SRC_DATA:-}" ]]; then  # a few shards per source, with a matching small mixture
  export SRC_DATA="$HOME/aulvero-testdata"
  MIX="mixture={stable: {dclm: 0.4, fr_web: 0.3, python_edu: 0.1, finemath4: 0.1, wiki_en: 0.1}, anneal: {dclm: 0.3, fr_web: 0.3, chat: 0.4}}"
else
  MIX="seed=1337"  # real data: keep the configured mixture
fi
export PRE_SETS="$MIX
global_batch_tokens=$((16 * 2048 * 4 * SMALL_NODES))
warmup_steps=50
eval_interval=100
save_minutes=3"
export RL_SETS="eval_prompts=96
prompts_per_rank=8"
exec "$(dirname "$0")/run_v1.oar.sh"
