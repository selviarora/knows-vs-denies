#!/usr/bin/env bash
# LOCKED new-questions test of probe v2, then (only if >= 2 prompts pass) the locked belief-gap run. results go to /keep. self-stops 10 min after the end or a failure; 2h40m hard stop (~$11.70).
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
mountpoint -q /keep || { echo "MARK FAILED (no persistent disk at /keep)"; sleep 300; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
save() { cp -f /workspace/job.log /workspace/read.txt /workspace/idk_new*.npz /workspace/idk_new*.json /workspace/idk_gap*.npz /workspace/tom_*.npz /keep/ 2>/dev/null; sync; }
finish() { save; ls -la /keep; date -u; echo "MARK $1"; cp -f /workspace/job.log /keep/; sleep 600; runpodctl stop pod "$RUNPOD_POD_ID"; exit 0; }
( sleep 9600; echo "[hard stop 2h40m]"; save; runpodctl stop pod "$RUNPOD_POD_ID" ) &
pip install --break-system-packages -q "transformers==4.57.1" accelerate hf_transfer scikit-learn "huggingface_hub[cli]>=0.34,<1.0" "datasets==3.6.0" 2>&1 | tail -1
pip uninstall --break-system-packages -y -q kernels 2>/dev/null
M=unsloth/Llama-3.3-70B-Instruct; Q=Qwen/Qwen2.5-72B-Instruct
dl() { for t in 1 2; do timeout 25m hf download "$1" --exclude "original/*" "*.pth" > /workspace/dl_$2.log 2>&1 && return 0; done; return 1; }
dl $M m || finish "FAILED (download)"; echo DL_DONE; date -u; cd /workspace; ( dl $Q q && touch q_ok ) &
# smoke uses questions far outside the test slice
timeout 15m python idk_new.py $M /workspace/smoke.npz --old old_counts.npz --skip 4000 --n 64 > /workspace/smoke.log 2>&1 || { tail -20 /workspace/smoke.log; finish "FAILED (smoke)"; }
grep -E "pool|hits|right|says" smoke.log; echo SMOKE_OK; date -u
timeout 70m python idk_new.py $M /workspace/idk_new.npz --old old_counts.npz || finish "FAILED (probe run)"
save; date -u
# Lewis's question: does the 70B track that the operator is misled? a failure here does not stop the main test
timeout 15m python tom_ladder.py $M ladder.jsonl generations_llama70b.jsonl tom_70b.npz || echo "TOM FAILED (continuing)"
save; date -u
for i in $(seq 90); do [ -f q_ok ] && break; sleep 10; done
timeout 30m python idk_new_judge.py $Q /workspace/idk_new_cards.json /workspace/idk_new_judge.npz || finish "FAILED (readers only, probe data saved)"
save; date -u
timeout 15m python -W ignore idk_new_read.py idk_new.npz idk_new_judge.npz idk_probe_v2.npz old_counts.npz > read.txt 2>&1; cat read.txt; save
grep -q "BELIEF-GAP: GO" read.txt || finish DONE
timeout 70m python idk_gap.py $M /workspace/idk_gap.npz --labels old_counts.npz || finish "FAILED (belief gap only, main test saved)"
finish DONE
