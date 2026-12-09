#!/usr/bin/env bash
# Grid'5000 batch job: build the pre-training token files (restartable).
#
#   oarsub -p "cluster='larochette'" -l host=1,walltime=6:00:00 -n aulvero-data \
#          -O ~/aulvero-logs/data.%jobid%.out -E ~/aulvero-logs/data.%jobid%.err \
#          ~/aulvero-train/scripts/g5k/build_data.oar.sh
#
# Downloads go to the node's local disk, per-shard token files to ~/aulvero-build/tokens
# (NFS) so a killed job resumes where it stopped, final files to data/packed/aulvero-v1.
set -euo pipefail
cd "$HOME/aulvero-train"
source "$HOME/aulvero-venv/bin/activate"
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=true
WORKERS="${WORKERS:-$(( $(nproc) / 3 ))}"
python scripts/build_data.py --stage tokenize \
  --workdir /tmp/aulvero-build --tokens-dir "$HOME/aulvero-build/tokens" --workers "$WORKERS" "$@"
