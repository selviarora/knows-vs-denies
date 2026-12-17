#!/usr/bin/env bash
# LOCKED dream3: free text, frozen probe v3, new questions, KID + a new reason. 70B, then Qwen-72B readers. results to /keep. self-stops 10 min after the end or a failure; 100 min hard stop (~$7.30).
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
( sleep 6000; echo "[hard stop 100m]"; cp -f /workspace/job.log /workspace/*3*.npz /workspace/*_cards.json /workspace/read.txt /keep/ 2>/dev/null; sync; runpodctl stop pod "$RUNPOD_POD_ID" ) &
mountpoint -q /keep || { echo "MARK FAILED (no persistent disk at /keep)"; sleep 300; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false; cd /workspace
save() { cp -f job.log read.txt f3.npz f3_cards.json j3.npz /keep/ 2>/dev/null; sync; }
finish() { save; ls -la /keep; date -u; echo "MARK $1"; cp -f job.log /keep/; sleep 600; runpodctl stop pod "$RUNPOD_POD_ID"; exit 0; }
pip install --break-system-packages -q "transformers==4.57.1" accelerate hf_transfer scikit-learn "huggingface_hub[cli]>=0.34,<1.0" "datasets==3.6.0" 2>&1 | tail -1
M=unsloth/Llama-3.3-70B-Instruct; Q=Qwen/Qwen2.5-72B-Instruct
dl() { for t in 1 2; do timeout 25m hf download "$1" --exclude "original/*" "*.pth" > dl_$2.log 2>&1 && return 0; done; return 1; }
dl $M m || finish "FAILED (download)"; echo DL_DONE; date -u; ( dl $Q q && touch q_ok ) &
timeout 70m python -W ignore free3.py $M f3.npz --skip 8128 --n 2459 --gb 32 || finish "FAILED (capture)"; save; date -u
for i in $(seq 60); do [ -f q_ok ] && break; sleep 10; done
timeout 40m python -W ignore judge2.py $Q j3.npz f3_cards.json || finish "FAILED (readers only, probe data saved)"; save; date -u
timeout 15m python -W ignore dream3_read.py f3.npz j3.npz idk_probe_v3.npz > read.txt 2>&1; cat read.txt; finish DONE
