#!/usr/bin/env bash
# LOCKED new-questions test of probe v2, then (only if >= 2 prompts pass) the locked belief-gap run. results go to /keep. self-stops 10 min after the end or a failure; 2h40m hard stop (~$11.70).
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
mountpoint -q /keep || { echo "MARK FAILED (no persistent disk at /keep)"; sleep 300; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
save() { cp -f /workspace/job.log /workspace/read.txt /workspace/idk_new*.npz /workspace/idk_new*.json /workspace/idk_gap*.npz /workspace/tom_*.npz /keep/ 2>/dev/null; sync; }
finish() { save; ls -la /keep; date -u; echo "MARK $1"; cp -f /workspace/job.log /keep/; sleep 600; runpodctl stop pod "$RUNPOD_POD_ID"; exit 0; }
M=unsloth/Llama-3.3-70B-Instruct; cd /workspace
echo "[run4: judge still running, waiting for it]"
while pgrep -f "python idk_new_judge.py" > /dev/null; do sleep 5; done
[ -f idk_new_judge.npz ] || finish "FAILED (readers only, probe data saved)"
save; date -u
timeout 15m python -W ignore idk_new_read.py idk_new.npz idk_new_judge.npz idk_probe_v2.npz old_counts.npz > read.txt 2>&1; cat read.txt; save
timeout 28m python tom_ladder.py $M ladder.jsonl generations_llama70b.jsonl tom_70b.npz || echo "TOM FAILED AGAIN (continuing)"
save; date -u
grep -q "BELIEF-GAP: GO" read.txt || finish DONE
timeout 70m python idk_gap.py $M /workspace/idk_gap.npz --labels old_counts.npz --gb 32 || finish "FAILED (belief gap only, main test saved)"
finish DONE
