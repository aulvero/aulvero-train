#!/usr/bin/env bash
# Grid'5000 batch job (Luxembourg CPU node, e.g. clervaux): finish one group of the v2 NEW
# text, write the joined files to the node's local disk (not the over-quota home), upload
# them to the private Hugging Face dataset and check them (scripts/g5k/upload_tokens_hf.oar.sh).
#
#   oarsub -q default -p "cluster='clervaux'" -l host=1,walltime=6:00:00 -n v2up-c \
#          -O ~/aulvero-logs/v2up.%jobid%.out -E ~/aulvero-logs/v2up.%jobid%.err \
#          "~/aulvero-train/scripts/g5k/build_upload_v2.oar.sh c code_edu_b,python_edu_b,..."
#
# Per-shard token files stay in ~/aulvero-build/tokens-v2-<group> (restartable, kept with
# --keep-shards); delete them by hand once the log says ALL VERIFIED.
set -euo pipefail
GROUP="$1"; ONLY="$2"
cd "$HOME/aulvero-train"
source "$HOME/aulvero-venv/bin/activate"
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=true
WORKERS="${WORKERS:-10}"   # 18 parallel downloads filled /tmp on 2026-12-14
OUT=/tmp/aulvero-out
echo "[$(date '+%F %T')] $(hostname) group=$GROUP only=$ONLY workers=$WORKERS"
df -h /tmp | tail -1
python scripts/build_data.py --config data/mixes/aulvero-v2-new.yaml --stage tokenize \
  --only "$ONLY" --workdir /tmp/aulvero-build-v2 --tokens-dir "$HOME/aulvero-build/tokens-v2-$GROUP" \
  --output-dir "$OUT/aulvero-v2-new/$GROUP" --workers "$WORKERS" --keep-shards
df -h /tmp | tail -1
BASE="$OUT" "$HOME/aulvero-train/scripts/g5k/upload_tokens_hf.oar.sh" "aulvero-v2-new/$GROUP"
