#!/usr/bin/env bash
# counting run: how often the 70B agrees with a wrong user on questions it knows. self-stops after the job; 47 min hard stop (~$3.45 at $4.38/h).
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
( sleep 2700; echo "[hard stop]"; cp -f /workspace/job.log /workspace/agree.npz /keep/ 2>/dev/null; sync; runpodctl stop pod "$RUNPOD_POD_ID" ) &
cd /workspace; mountpoint -q /keep || { echo "MARK FAILED (no /keep)"; sleep 120; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
finish() { md5sum agree.npz; date -u; echo "MARK $1"; cp -f job.log agree.npz /keep/; sync; sleep 240; runpodctl stop pod "$RUNPOD_POD_ID"; exit 0; }
pip install --break-system-packages -q "transformers==4.57.1" accelerate hf_transfer "huggingface_hub[cli]>=0.34,<1.0" "datasets==3.6.0" 2>&1 | tail -1
M=unsloth/Llama-3.3-70B-Instruct
timeout 20m hf download $M --exclude "original/*" "*.pth" > dl.log 2>&1 || finish "FAILED (download)"; echo DL_DONE; date -u
python -W ignore agree_count.py $M agree.npz f3.npz || finish "FAILED (count)"; finish DONE
