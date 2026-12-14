#!/usr/bin/env bash
# Grid'5000 batch job (Luxembourg CPU nodes, e.g. clervaux): build part of the v2 NEW
# pre-training data (data/mixes/aulvero-v2-new.yaml) into data/packed/aulvero-v2-new/<group>/.
#
#   oarsub -q default -p "cluster='clervaux'" -l host=1,walltime=6:00:00 -n v2data-a \
#          -O ~/aulvero-logs/v2data.%jobid%.out -E ~/aulvero-logs/v2data.%jobid%.err \
#          "~/aulvero-train/scripts/g5k/build_data_v2.oar.sh a fwedu_b"
#
# Several groups run on several nodes at once (each its own output folder, so their
# manifests never race). Downloads and per-shard token files stay on the node's local disk
# when it has room (the shared home also holds other projects' results); only the final
# token files are written to the home. scripts/assemble_v2_data.py then links the groups
# and the v1 files into data/packed/aulvero-v2.
set -euo pipefail
GROUP="$1"; ONLY="$2"
cd "$HOME/aulvero-train"
source "$HOME/aulvero-venv/bin/activate"
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=true
WORKERS="${WORKERS:-$(( $(nproc) / 3 ))}"
echo "[$(date '+%F %T')] $(hostname) group=$GROUP only=$ONLY workers=$WORKERS"
df -h /tmp | tail -1
if (( $(df --output=avail -k /tmp | tail -1) > 60 * 1024 * 1024 )); then
  TOKENS_DIR=/tmp/aulvero-build-v2/tokens
else
  TOKENS_DIR="$HOME/aulvero-build/tokens-v2-$GROUP"   # restartable, but uses home quota
fi
echo "tokens dir: $TOKENS_DIR"
python scripts/build_data.py --config data/mixes/aulvero-v2-new.yaml --stage tokenize \
  --only "$ONLY" --workdir /tmp/aulvero-build-v2 --tokens-dir "$TOKENS_DIR" \
  --output-dir "data/packed/aulvero-v2-new/$GROUP" --workers "$WORKERS"
echo "[$(date '+%F %T')] done"
