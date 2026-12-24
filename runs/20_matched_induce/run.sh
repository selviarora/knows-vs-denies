#!/usr/bin/env bash
# LOCKED step 3f: popularity-matched honest-IDK + induce with hiding-only part on Llama-3.3-70B. 2x A100 SXM ($4.38/h), 60 min hard stop (~$4.40), 250 GB disk.
# smoke test first on Qwen2.5-0.5B --dev (pipeline only, not read), then the 70B.
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
( sleep 3600; echo "[hard stop]"; cp -f /workspace/job.log /workspace/matched*.npz /keep/ 2>/dev/null; sync; runpodctl stop pod "$RUNPOD_POD_ID" ) &
cd /workspace; mountpoint -q /keep || { echo "MARK FAILED (no /keep)"; sleep 120; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PIP_BREAK_SYSTEM_PACKAGES=1
pip install -q "transformers==4.57.1" accelerate hf_transfer "huggingface_hub[cli]>=0.34,<1.0" "datasets==3.6.0" 2>&1 | tail -1
M=unsloth/Llama-3.3-70B-Instruct
( hf download $M --exclude "original/*" "*.pth" > dl.log 2>&1 ) & DL=$!
while [ ! -f /workspace/GO ]; do sleep 10; done; echo GO_SEEN; date -u
python -W ignore matched_induce.py Qwen/Qwen2.5-0.5B-Instruct matched_dev.npz lab.npz f3_cards.json f4_cards.json --dev || { echo "MARK FAILED (smoke)"; cp -f job.log /keep/; sleep 300; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
echo SMOKE_OK; date -u
wait $DL || { echo "MARK FAILED (download)"; tail -3 dl.log; sleep 300; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
python -W ignore matched_induce.py $M matched.npz lab.npz f3_cards.json f4_cards.json || echo "matched_induce.py FAILED"
md5sum matched*.npz; date -u; echo "MARK DONE"; cp -f job.log matched*.npz /keep/; sync; sleep 600; runpodctl stop pod "$RUNPOD_POD_ID"
