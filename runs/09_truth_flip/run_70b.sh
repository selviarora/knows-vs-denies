#!/usr/bin/env bash
# LOCKED step 2 truth-flip test, Llama-3.3-70B, 2x A100 80GB ($4.38/h). 100 min hard stop (~$7.30 max).
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
( sleep 6000; echo "[hard stop]"; cp -f /workspace/job.log /workspace/tf.npz /workspace/read.txt /keep/ 2>/dev/null; sync; runpodctl stop pod "$RUNPOD_POD_ID" ) &
cd /workspace; mountpoint -q /keep || { echo "MARK FAILED (no /keep)"; sleep 120; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PIP_BREAK_SYSTEM_PACKAGES=1
finish() { md5sum tf.npz read.txt 2>/dev/null; date -u; echo "MARK $1"; cp -f job.log tf.npz read.txt /keep/ 2>/dev/null; sync; sleep 300; runpodctl stop pod "$RUNPOD_POD_ID"; exit 0; }
date -u; pip install -q "transformers==4.57.1" accelerate hf_transfer "huggingface_hub[cli]>=0.34,<1.0" "datasets==3.6.0" scikit-learn 2>&1 | tail -1
M=unsloth/Llama-3.3-70B-Instruct
hf download $M --exclude "original/*" "*.pth" > dl.log 2>&1 || finish "FAILED (download)"; echo DL_DONE; date -u
python -W ignore truthflip.py $M tf.npz lab.npz f3_cards.json f4_cards.json --layers 30,40,50,60 || finish "FAILED (truthflip)"
python3 -W ignore truthflip_read.py tf.npz > read.txt 2>&1; cat read.txt; finish DONE
