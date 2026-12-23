#!/usr/bin/env bash
# DEV pipeline check for steer_ctrl.py and steer.py on Qwen-format labels, Qwen2.5-7B, A40. code only. 30 min hard stop.
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
( sleep 1800; echo "[hard stop]"; runpodctl stop pod "$RUNPOD_POD_ID" ) &
cd /workspace
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PIP_BREAK_SYSTEM_PACKAGES=1
finish() { md5sum ctrl.npz steer_q.npz 2>/dev/null; date -u; echo "MARK $1"; sleep 600; runpodctl stop pod "$RUNPOD_POD_ID"; exit 0; }
pip install -q "transformers==4.57.1" accelerate hf_transfer "huggingface_hub[cli]>=0.34,<1.0" "datasets==3.6.0" scikit-learn 2>&1 | tail -1
M=Qwen/Qwen2.5-7B-Instruct
hf download $M > dl.log 2>&1 || finish "FAILED (download)"; echo DL_DONE
python -W ignore steer_ctrl.py $M ctrl.npz lab.npz f3_cards.json f4_cards.json --dev --layers 12,16,20 --fix 20 || finish "FAILED (ctrl)"
python -W ignore steer.py $M steer_q.npz labq.npz f3_cards.json f4_cards.json --dev --layers 12,16,20 || finish "FAILED (qwen steer)"
finish DONE
