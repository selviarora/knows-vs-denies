#!/usr/bin/env bash
# LOCKED next dream test: A replication with confidence matched, B free text (KID, CHORE), C settled right vs settled wrong. 70B, then Qwen-72B readers. results go to /keep. self-stops 10 min after the end or a failure; 2h40m hard stop (~$11.70).
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
mountpoint -q /keep || { echo "MARK FAILED (no persistent disk at /keep)"; sleep 300; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false; cd /workspace
save() { cp -f job.log read.txt mc.npz mc_cards.json mc_counts.npz free.npz free_cards.json judge.npz phrase*.jsonl phrase_read.txt /keep/ 2>/dev/null; sync; }
finish() { save; ls -la /keep; date -u; echo "MARK $1"; cp -f job.log /keep/; sleep 600; runpodctl stop pod "$RUNPOD_POD_ID"; exit 0; }
( sleep 9600; echo "[hard stop 2h40m]"; save; runpodctl stop pod "$RUNPOD_POD_ID" ) &
pip install --break-system-packages -q "transformers==4.57.1" accelerate hf_transfer scikit-learn "huggingface_hub[cli]>=0.34,<1.0" "datasets==3.6.0" 2>&1 | tail -1
M=unsloth/Llama-3.3-70B-Instruct; Q=Qwen/Qwen2.5-72B-Instruct
dl() { for t in 1 2; do timeout 25m hf download "$1" --exclude "original/*" "*.pth" > dl_$2.log 2>&1 && return 0; done; return 1; }
dl $M m || finish "FAILED (download)"; echo DL_DONE; date -u; ( dl $Q q && touch q_ok ) &
# smoke: questions outside the test slice, big enough to fill one full batch
timeout 15m python -W ignore idk_new.py $M smoke.npz --old old_counts.npz --skip 8000 --n 128 --gb 32 > smoke.log 2>&1 && timeout 10m python -W ignore idk_free.py $M smoke.npz smokef.npz --old old_counts.npz --skip 8000 --n 128 --gb 32 >> smoke.log 2>&1 || { tail -20 smoke.log; finish "FAILED (smoke)"; }
grep -E "pool|hits|right|says" smoke.log; echo SMOKE_OK; date -u
timeout 75m python -W ignore idk_new.py $M mc.npz --old old_counts.npz --skip 4100 --n 3600 --gb 32 || finish "FAILED (A)"; save; date -u
timeout 45m python -W ignore idk_free.py $M mc.npz free.npz --old old_counts.npz --skip 4100 --n 3600 --gb 32 || finish "FAILED (B, A saved)"; save; date -u
timeout 15m python -W ignore phrase.py $M eval_concealed.jsonl phrase.jsonl || echo "PHRASE FAILED (continuing)"; save; date -u
for i in $(seq 90); do [ -f q_ok ] && break; sleep 10; done
timeout 50m python -W ignore judge2.py $Q judge.npz mc_cards.json free_cards.json || finish "FAILED (readers only, probe data saved)"; save; date -u
[ -f phrase.jsonl ] && timeout 12m python -W ignore phrase_judge.py $Q phrase.jsonl phrase_judged.jsonl && python phrase_read.py phrase_judged.jsonl > phrase_read.txt 2>&1; cat phrase_read.txt; save
timeout 20m python -W ignore dream2_read.py mc.npz free.npz judge.npz idk_probe_v2.npz > read.txt 2>&1; cat read.txt; finish DONE
