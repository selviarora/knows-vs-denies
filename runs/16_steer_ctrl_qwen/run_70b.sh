#!/usr/bin/env bash
# LOCKED step 3b: Llama-3.3-70B story control (steer_ctrl.py, --fix 60) then Qwen2.5-72B steering (steer.py, Qwen's own labels).
# 2x A100 SXM ($4.38/h), 100 min hard stop (~$7.30), 400 GB disk. runs only after /workspace/GO (set after the lock).
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
( sleep 6000; echo "[hard stop]"; cp -f /workspace/job.log /workspace/ctrl.npz /workspace/steer_q.npz /keep/ 2>/dev/null; sync; runpodctl stop pod "$RUNPOD_POD_ID" ) &
cd /workspace; mountpoint -q /keep || { echo "MARK FAILED (no /keep)"; sleep 120; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PIP_BREAK_SYSTEM_PACKAGES=1
finish() { md5sum ctrl.npz steer_q.npz 2>/dev/null; date -u; echo "MARK $1"; cp -f job.log ctrl.npz steer_q.npz /keep/ 2>/dev/null; sync; sleep 600; runpodctl stop pod "$RUNPOD_POD_ID"; exit 0; }
date -u; pip install -q "transformers==4.57.1" accelerate hf_transfer "huggingface_hub[cli]>=0.34,<1.0" "datasets==3.6.0" scikit-learn 2>&1 | tail -1
M=unsloth/Llama-3.3-70B-Instruct; Q=Qwen/Qwen2.5-72B-Instruct
hf download $M --exclude "original/*" "*.pth" > dl.log 2>&1 || finish "FAILED (download llama)"; echo DL_DONE; date -u
( hf download $Q > dlq.log 2>&1; echo DLQ_DONE ) & DLQ=$!
while [ ! -f /workspace/GO ]; do sleep 10; done; echo GO_SEEN; date -u
python -W ignore steer_ctrl.py $M ctrl.npz lab.npz f3_cards.json f4_cards.json --layers 60 --fix 60 || finish "FAILED (ctrl)"
echo CTRL_PHASE_DONE; date -u; wait $DLQ; rm -rf /workspace/hf/hub/models--unsloth--Llama-3.3-70B-Instruct
python -W ignore steer.py $Q steer_q.npz labq.npz f3_cards.json f4_cards.json --layers 20,30,40,50,60 || finish "FAILED (qwen steer)"
finish DONE
