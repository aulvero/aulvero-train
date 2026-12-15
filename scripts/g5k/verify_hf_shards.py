"""Usage: python scripts/g5k/verify_hf_shards.py <group> <shards dir>

Independent check of one uploaded group: rebuild every <source>.bin / .val.bin from the
per-shard files kept in the home (same order and cut as build_data.py) and compare SHA-256
with a fresh download from the Hub. Prints ALL IDENTICAL or DIFFERENT."""
import glob, hashlib, json, os, shutil, sys
from huggingface_hub import hf_hub_download

repo, group, shards_root = "Aulvero/aulvero-pretrain-tokens", sys.argv[1], sys.argv[2]
tmp = "/tmp/verify-shards"; shutil.rmtree(tmp, ignore_errors=True)
def dl(name):
    return hf_hub_download(repo, f"aulvero-v2-new/{group}/{name}", repo_type="dataset", local_dir=tmp)
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(64 << 20): h.update(c)
    return h.hexdigest()
man = json.load(open(dl("manifest.json")))
ok = True
for name, info in man["sources"].items():
    # train file: shards in index order, truncated to tokens * 2 bytes (uint16)
    want, h, n = info["tokens"] * 2, hashlib.sha256(), 0
    for shard in sorted(glob.glob(f"{shards_root}/{name}/[0-9]*.bin")):
        with open(shard, "rb") as f:
            while n < want and (c := f.read(min(64 << 20, want - n))):
                h.update(c); n += len(c)
        if n >= want: break
    rebuilt = h.hexdigest()
    p = dl(f"{name}.bin"); hub = sha_file(p); os.remove(p)
    v_hub = sha_file(dl(f"{name}.val.bin")); v_loc = sha_file(f"{shards_root}/{name}/val.bin")
    same = rebuilt == hub and n == want and v_hub == v_loc
    ok &= same
    print(f"{'IDENTICAL' if same else 'DIFFERENT'} {name}: rebuilt {rebuilt[:16]} hub {hub[:16]} ({n} bytes), val {v_loc[:12]}/{v_hub[:12]}", flush=True)
shutil.rmtree(tmp, ignore_errors=True)
print("ALL IDENTICAL" if ok else "DIFFERENT: keep the shards")
