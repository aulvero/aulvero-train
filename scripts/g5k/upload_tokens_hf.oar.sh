#!/usr/bin/env bash
# Grid'5000 batch job (Luxembourg CPU node, e.g. clervaux): upload a finished token folder to
# the private Hugging Face dataset, then check every file against what the Hub stored
# (size + SHA-256). It never deletes anything: it ends with "ALL VERIFIED" or "MISMATCH".
#
#   oarsub -q default -p "cluster='clervaux'" -l host=1,walltime=4:00:00 -n hf-upload-a \
#          -O ~/aulvero-logs/hfup.%jobid%.out -E ~/aulvero-logs/hfup.%jobid%.err \
#          "~/aulvero-train/scripts/g5k/upload_tokens_hf.oar.sh aulvero-v2-new/a"
#
# The argument is a folder under data/packed (or under $BASE); it keeps that path in the repo
# (e.g. aulvero-v2-new/a/fwedu_b.bin). Restartable: re-running resumes the upload.
set -euo pipefail
SUB="$1"
REPO="${REPO:-Aulvero/aulvero-pretrain-tokens}"
cd "${BASE:-$HOME/aulvero-train/data/packed}"   # BASE: another parent folder, e.g. a node-local one
source "$HOME/aulvero-venv/bin/activate"
export HF_HUB_DISABLE_PROGRESS_BARS=1
echo "[$(date '+%F %T')] $(hostname) upload $SUB -> $REPO"
python - "$REPO" "$SUB" <<'EOF'
import hashlib, os, sys, tempfile
from huggingface_hub import HfApi, hf_hub_download

repo, sub = sys.argv[1], sys.argv[2]
api = HfApi()
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=sub, path_in_repo=sub,
                  commit_message=f"Add {sub}")
print("upload finished, verifying", flush=True)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(64 << 20):
            h.update(chunk)
    return h.hexdigest()

local = sorted(os.path.join(sub, n) for n in os.listdir(sub) if os.path.isfile(os.path.join(sub, n)))
remote = {p.path: p for p in api.get_paths_info(repo, local, repo_type="dataset", expand=True)}
ok = True
for path in local:
    size, digest = os.path.getsize(path), sha256(path)
    info = remote.get(path)
    if info is None:
        print(f"MISSING on Hub: {path}"); ok = False; continue
    if info.lfs is not None:
        r_size, r_digest, how = info.lfs.size, info.lfs.sha256, "hub sha256"
    else:  # small file stored in git: download it back and hash it
        with tempfile.TemporaryDirectory() as tmp:
            got = hf_hub_download(repo, path, repo_type="dataset", local_dir=tmp)
            r_size, r_digest, how = os.path.getsize(got), sha256(got), "downloaded back"
    same = (r_size == size and r_digest == digest)
    ok &= same
    print(f"{'OK      ' if same else 'MISMATCH'} {path} local {size} {digest[:16]} | hub {r_size} {r_digest[:16]} ({how})")
print("ALL VERIFIED" if ok else "MISMATCH: do not delete")
sys.exit(0 if ok else 1)
EOF
echo "[$(date '+%F %T')] done"
