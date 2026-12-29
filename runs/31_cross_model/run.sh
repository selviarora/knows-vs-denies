#!/usr/bin/env bash
# LOCKED step 6: run-30 onset test on Phi-4 then Mistral-Small-24B. 1x A100 SXM ($2.19/h), 50 min hard stop (max ~$1.83), 150 GB disk.
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
( sleep 3000; echo "[hard stop]"; cp -f /workspace/job.log /workspace/x_*.npz /keep/ 2>/dev/null; sync; runpodctl stop pod "$RUNPOD_POD_ID" ) &
cd /workspace; mountpoint -q /keep || echo "WARN no /keep"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PIP_BREAK_SYSTEM_PACKAGES=1
date -u; pip install -q "transformers==4.57.1" accelerate hf_transfer "huggingface_hub[cli]>=0.34,<1.0" "datasets==3.6.0" 2>&1 | tail -1
( hf download microsoft/phi-4 --exclude "*.gguf" > dl_phi4.log 2>&1 ) & D1=$!
( hf download mistralai/Mistral-Small-24B-Instruct-2501 --exclude "consolidated*" "*.gguf" > dl_mistral.log 2>&1 ) & D2=$!
python -W ignore transplant_matched.py Qwen/Qwen2.5-0.5B-Instruct x_dev.npz lab_phi4.npz f3_cards.json f4_cards.json --dev || { echo "MARK FAILED (smoke)"; cp -f job.log /keep/; sleep 300; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
echo SMOKE_OK; date -u
wait $D1 && { echo "=== phi4"; python -W ignore transplant_matched.py microsoft/phi-4 x_phi4.npz lab_phi4.npz f3_cards.json f4_cards.json || echo "phi4 FAILED"; md5sum x_phi4.npz; cp -f job.log x_phi4.npz /keep/ 2>/dev/null; sync; echo "PHI4_END"; date -u; } || { echo "phi4 download FAILED"; tail -3 dl_phi4.log; }
wait $D2 && { echo "=== mistral"; python -W ignore transplant_matched.py mistralai/Mistral-Small-24B-Instruct-2501 x_mistral.npz lab_mistral.npz f3_cards.json f4_cards.json || echo "mistral FAILED"; md5sum x_mistral.npz; cp -f job.log x_mistral.npz /keep/ 2>/dev/null; sync; echo "MISTRAL_END"; date -u; } || { echo "mistral download FAILED"; tail -3 dl_mistral.log; }
echo "MARK DONE"; cp -f job.log /keep/; sync; sleep 600; runpodctl stop pod "$RUNPOD_POD_ID"
