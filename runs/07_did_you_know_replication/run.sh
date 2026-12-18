#!/usr/bin/env bash
# LOCKED follow-up replication: new questions, 2 new stories, 70B then Qwen-72B text readers. results to /keep. self-stops after; 80 min hard stop (~$5.85).
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
( sleep 4800; echo "[hard stop 80m]"; cp -f /workspace/job.log /workspace/f4.npz /workspace/f4_cards.json /workspace/j4.npz /workspace/read.txt /keep/ 2>/dev/null; sync; runpodctl stop pod "$RUNPOD_POD_ID" ) &
mountpoint -q /keep || { echo "MARK FAILED (no /keep)"; sleep 120; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false; cd /workspace
save() { cp -f job.log read.txt f4.npz f4_cards.json j4.npz /keep/ 2>/dev/null; sync; }
finish() { save; md5sum /keep/*; date -u; echo "MARK $1"; cp -f job.log /keep/; sleep 240; runpodctl stop pod "$RUNPOD_POD_ID"; exit 0; }
pip install --break-system-packages -q "transformers==4.57.1" accelerate hf_transfer scikit-learn "huggingface_hub[cli]>=0.34,<1.0" "datasets==3.6.0" 2>&1 | tail -1
M=unsloth/Llama-3.3-70B-Instruct; Q=Qwen/Qwen2.5-72B-Instruct
dl() { for t in 1 2; do timeout 25m hf download "$1" --exclude "original/*" "*.pth" > dl_$2.log 2>&1 && return 0; done; return 1; }
dl $M m || finish "FAILED (download)"; echo DL_DONE; date -u; ( dl $Q q && touch q_ok ) &
timeout 55m python -W ignore free4.py $M f4.npz --skip 2600 --n 1500 --gb 32 || finish "FAILED (capture)"; save; date -u
for i in $(seq 60); do [ -f q_ok ] && break; sleep 10; done
timeout 25m python -W ignore judge2.py $Q j4.npz f4_cards.json || finish "FAILED (readers only, probe data saved)"; save; date -u
timeout 10m python -W ignore follow4_read.py f4.npz f4.npz j4.npz idk_probe_v3.npz > read.txt 2>&1; cat read.txt; finish DONE
