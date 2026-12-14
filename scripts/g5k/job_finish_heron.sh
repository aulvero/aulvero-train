#!/usr/bin/env bash
# Finish Aulvero v1 Heron-500M on ONE NVIDIA node (Lille chicoree, 4 x H200), standard
# environment (no deploy: NCCL works with several processes per node on NVIDIA).
#
#   oarsub -q default -t exotic -p "cluster='chicoree'" -l host=1,walltime=13:55:00 -r '<day> 19:00:00' \
#          -n aulvero-finish -O ~/aulvero-logs/finish.%jobid%.out -E ~/aulvero-logs/finish.%jobid%.err \
#          ~/aulvero-train/scripts/g5k/job_finish_heron.sh
#
# v1 on larochette stopped Heron's pre-training at step 48560 of 49382 (deadline), before the
# end of the WSD decay. This job resumes that checkpoint (schedule frozen in it, so the decay
# ends exactly at step 49382), then redoes SFT -> DPO -> GRPO -> export -> evaluation with
# configs/heron-500m-1node.yaml (same batch sizes as on 16 GPUs), with a night's worth of time
# so that post-training is not cut: SFT 2 full epochs, DPO 2 epochs, GRPO up to 200 steps.
# A stage that ends early hands its time to the next one. Needs, in the Lille home:
#   ~/aulvero-train, ~/aulvero-eval, ~/aulvero-venv-cuda, ~/aulvero-data/aulvero-v1,
#   ~/aulvero-v1-heron/final.pt (copied from Luxembourg).
set -uo pipefail
REPO="${REPO:-$HOME/aulvero-train}"
START=$(date +%s)
JOB_END=$((START + ${OAR_JOB_WALLTIME_SECONDS:-21600} - ${END_MARGIN_S:-180}))
RUN="${RUN:-v1-finish-$(date +%Y%m%d-%H%M)}"
LOG_ROOT="$HOME/aulvero-logs/$RUN"
mkdir -p "$LOG_ROOT"
exec > >(tee -a "$LOG_ROOT/job.log") 2>&1
echo "[$(date '+%F %T')] job ${OAR_JOB_ID:-?} run=$RUN host=$(hostname) end=$(date -d @"$JOB_END" '+%F %T')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

export VENV="${VENV:-$HOME/aulvero-venv-cuda}"
"$VENV/bin/python" -c "import torch; assert torch.cuda.device_count() == 4, torch.cuda.device_count(); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count())" \
  || { echo "GPU check failed"; exit 1; }

# torch.compile needs Triton to build its launcher (C compiler + Python headers). If that
# fails on this image, train without compile rather than lose the reservation.
PRE_SETS="global_batch_tokens=1048576"
SFT_SETS=""
if ! "$VENV/bin/python" -c "import torch; f = torch.compile(lambda x: (x * 2).sin()); print('compile ok', float(f(torch.randn(64, device='cuda')).sum()))"; then
  echo "torch.compile does not work here: compile=false"
  PRE_SETS+=$'\ncompile=false'
  SFT_SETS="compile=false"
fi

# ---- data on the local SSD
df -h /tmp | tail -1
LOCAL_DATA=/tmp/aulvero-data
if (( $(df --output=avail -k /tmp | tail -1) > 40 * 1024 * 1024 )) \
   && mkdir -p "$LOCAL_DATA" && rsync -aL "$HOME/aulvero-data/aulvero-v1/" "$LOCAL_DATA/"; then
  echo "[$(date '+%F %T')] data staged: $(du -sh "$LOCAL_DATA" | cut -f1)"
else
  echo "[$(date '+%F %T')] /tmp too small or staging failed: reading the data from the home NFS"
  rm -rf "$LOCAL_DATA"
  LOCAL_DATA="$HOME/aulvero-data/aulvero-v1"
fi
# For later runs: can this node pull data straight from the Luxembourg home?
ssh -o BatchMode=yes -o ConnectTimeout=15 luxembourg.grid5000.fr true \
  && echo "inter-site ssh to Luxembourg: ok" || echo "inter-site ssh to Luxembourg: FAILED"

# ---- the v1 checkpoint becomes the newest step-*.pt, so --resume auto continues from it
export CKPT_ROOT="$HOME/aulvero-runs/$RUN/checkpoints"
export EXPORT_ROOT="$HOME/aulvero-runs/$RUN/exports"
mkdir -p "$CKPT_ROOT/heron-500m/pretrain" "$EXPORT_ROOT"
ln "$HOME/aulvero-v1-heron/final.pt" "$CKPT_ROOT/heron-500m/pretrain/step-0048560.pt" \
  || cp "$HOME/aulvero-v1-heron/final.pt" "$CKPT_ROOT/heron-500m/pretrain/step-0048560.pt"

# ---- one node: run stage commands locally instead of through ssh/oarsh
LOCALSH="$LOG_ROOT/localsh"
printf '#!/usr/bin/env bash\nshift\nexec bash -c "$1"\n' > "$LOCALSH"
chmod +x "$LOCALSH"

cd "$REPO"
RSH="$LOCALSH" RUN_DIR="$LOG_ROOT/medium" DATA_DIR="$LOCAL_DATA" \
  CONFIG=configs/heron-500m-1node.yaml PRE_SETS="$PRE_SETS" SFT_SETS="$SFT_SETS" \
  SCALE=1 T_SFT_MIN="${T_SFT_MIN:-300}" T_DPO_MIN="${T_DPO_MIN:-100}" T_RL_MIN="${T_RL_MIN:-200}" \
  T_EVAL_MIN="${T_EVAL_MIN:-30}" NCCL_IB_DISABLE=1 \
  scripts/g5k/pipeline.sh heron-500m 29600 "$JOB_END" "$(hostname)"
echo "[$(date '+%F %T')] pipeline exit $?"

# ---- GSM8K check with the generations saved, to see why lm-eval scored v1 at 0.4%
INSTRUCT="$EXPORT_ROOT/heron-500m-instruct"
if [[ -d "$INSTRUCT" ]] && (( $(date +%s) < JOB_END - 600 )); then
  source "$VENV/bin/activate"
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 USE_HUB_KERNELS=0 CUDA_VISIBLE_DEVICES=0 \
    timeout $((JOB_END - $(date +%s) - 120)) lm_eval --model hf \
    --model_args "pretrained=$INSTRUCT,dtype=bfloat16" --tasks gsm8k --num_fewshot 5 \
    --apply_chat_template --fewshot_as_multiturn --limit 50 --batch_size auto:4 --log_samples \
    --output_path "$LOG_ROOT/medium/gsm8k-samples" > "$LOG_ROOT/medium/gsm8k-samples.log" 2>&1
  echo "[$(date '+%F %T')] gsm8k samples: exit $?"
fi

echo "[$(date '+%F %T')] done"
cat "$LOG_ROOT/medium/eval/summary.md" 2>/dev/null
grep -h "Greedy eval after RL" "$LOG_ROOT/medium/rl.node0.log" 2>/dev/null
touch "$LOG_ROOT/DONE"
