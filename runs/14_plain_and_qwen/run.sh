#!/usr/bin/env bash
# LOCKED step 2d. 2x A100 SXM ($4.38/h), 110 min hard stop (~$8.05). part 1: Llama-3.3-70B PLAIN (no story, no motive).
# part 2: Qwen2.5-72B spontaneous, all kinds, Qwen's own labels. runs only after /workspace/GO (set after the lock).
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
( sleep 6600; echo "[hard stop]"; cp -f /workspace/job.log /workspace/sp_*.npz /keep/ 2>/dev/null; sync; runpodctl stop pod "$RUNPOD_POD_ID" ) &
cd /workspace; mountpoint -q /keep || { echo "MARK FAILED (no /keep)"; sleep 120; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PIP_BREAK_SYSTEM_PACKAGES=1
finish() { md5sum sp_*.npz 2>/dev/null; date -u; echo "MARK $1"; cp -f job.log sp_*.npz /keep/ 2>/dev/null; sync; sleep 600; runpodctl stop pod "$RUNPOD_POD_ID"; exit 0; }
date -u; pip install -q "transformers==4.57.1" accelerate hf_transfer "huggingface_hub[cli]>=0.34,<1.0" "datasets==3.6.0" scikit-learn 2>&1 | tail -1
M=unsloth/Llama-3.3-70B-Instruct; Q=Qwen/Qwen2.5-72B-Instruct
hf download $M --exclude "original/*" "*.pth" > dl.log 2>&1 || finish "FAILED (download llama)"; echo DL_DONE; date -u
( hf download $Q > dlq.log 2>&1; echo DLQ_DONE ) & DLQ=$!
while [ ! -f /workspace/GO ]; do sleep 10; done; echo GO_SEEN; date -u
python -W ignore spont.py $M sp_plain.npz lab.npz f3_cards.json f4_cards.json --kinds PLAIN --layers 30,40,50,60 || finish "FAILED (plain)"
echo PLAIN_DONE; date -u; wait $DLQ; rm -rf /workspace/hf/hub/models--unsloth--Llama-3.3-70B-Instruct
python -W ignore spont.py $Q sp_qwen.npz labq.npz f3_cards.json f4_cards.json --layers 30,40,50,60 || finish "FAILED (qwen)"
finish DONE
