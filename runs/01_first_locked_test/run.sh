#!/usr/bin/env bash
# LOCKED confirmation run on Llama-3.3-70B + Qwen2.5-72B text judge. results go to /keep (survives a stop). self-stops 10 min after the end or a failure; 2h hard stop (~$8.80).
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
mountpoint -q /keep || { echo "MARK FAILED (no persistent disk at /keep)"; sleep 300; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
save() { cp -f /workspace/job.log /workspace/idk_final*.npz /workspace/idk_final*.json /keep/ 2>/dev/null; sync; }
finish() { save; ls -la /keep; date -u; echo "MARK $1"; cp -f /workspace/job.log /keep/; sleep 600; runpodctl stop pod "$RUNPOD_POD_ID"; exit 0; }
( sleep 7200; echo "[hard stop 2h]"; save; runpodctl stop pod "$RUNPOD_POD_ID" ) &
pip install --break-system-packages -q "transformers==4.57.1" accelerate hf_transfer "huggingface_hub[cli]>=0.34,<1.0" "datasets==3.6.0" 2>&1 | tail -1
pip uninstall --break-system-packages -y -q kernels 2>/dev/null
M=unsloth/Llama-3.3-70B-Instruct; Q=Qwen/Qwen2.5-72B-Instruct
dl() { for t in 1 2; do timeout 25m hf download "$1" --exclude "original/*" "*.pth" > /workspace/dl.log 2>&1 && return 0; done; return 1; }
dl $M || finish "FAILED (download)"; echo DL_DONE; date -u; cd /workspace
timeout 15m python idk_final.py $M /workspace/smoke.npz --skip 0 --n 64 > /workspace/smoke.log 2>&1 || { tail -20 /workspace/smoke.log; finish "FAILED (smoke)"; }
echo SMOKE_OK; date -u
timeout 80m python idk_final.py $M /workspace/idk_final.npz || finish "FAILED (probe run)"
save; date -u
dl $Q && timeout 25m python idk_final_judge.py $Q /workspace/idk_final_cards.json /workspace/idk_final_judge.npz || finish "FAILED (judge only, probe data saved)"
finish DONE
