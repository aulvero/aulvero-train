#!/usr/bin/env bash
# Grid'5000 batch job (Luxembourg CPU node, e.g. clervaux): build the grounded-answer SFT / DPO /
# test data (scripts/build_grounded_data.py) and check every answer with the aulvero agent's own
# checker (scripts/check_grounded.mjs, needs ~/opt/node and the agent's dist/ in ~/aulvero-agent).
#
#   oarsub -q default -p "cluster='clervaux'" -l host=1,walltime=2:00:00 -n grounded \
#          -O ~/aulvero-logs/grounded.%jobid%.out -E ~/aulvero-logs/grounded.%jobid%.err \
#          "~/aulvero-train/scripts/g5k/build_grounded.oar.sh data/grounded/v1"
#   (extra arguments go to the candidates stage, e.g. --limit 200)
set -euo pipefail
OUT="$1"; shift
cd "$HOME/aulvero-train"
source "$HOME/aulvero-venv/bin/activate"
export HF_HUB_DISABLE_PROGRESS_BARS=1
echo "[$(date '+%F %T')] $(hostname) -> $OUT $*"
python scripts/build_grounded_data.py --stage candidates --output "$OUT" "$@"
"$HOME/opt/node/bin/node" scripts/check_grounded.mjs --agent "$HOME/aulvero-agent" "$OUT"
python scripts/build_grounded_data.py --stage finalize --output "$OUT"
echo "[$(date '+%F %T')] done"
