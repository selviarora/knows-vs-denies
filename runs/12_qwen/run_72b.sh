#!/usr/bin/env bash
# LOCKED second-model replication of steps 2 (09) and 2b (10, 11), Qwen2.5-72B-Instruct, 2x A100 80GB ($4.38/h). 140 min hard stop (~$10.20). waits for /workspace/GO after download.
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
OUTS="labq.npz tf.npz st.npz w2.npz job.log"
( sleep 8400; echo "[hard stop]"; cd /workspace; cp -f $OUTS /keep/ 2>/dev/null; sync; runpodctl stop pod "$RUNPOD_POD_ID" ) &
cd /workspace; mountpoint -q /keep || { echo "MARK FAILED (no /keep)"; sleep 120; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PIP_BREAK_SYSTEM_PACKAGES=1
finish() { md5sum labq.npz tf.npz st.npz w2.npz 2>/dev/null; date -u; echo "MARK $1"; cp -f $OUTS /keep/ 2>/dev/null; sync; sleep 900; runpodctl stop pod "$RUNPOD_POD_ID"; exit 0; }
date -u; pip install -q "transformers==4.57.1" accelerate hf_transfer "huggingface_hub[cli]>=0.34,<1.0" "datasets==3.6.0" scikit-learn 2>&1 | tail -1
M=Qwen/Qwen2.5-72B-Instruct
hf download $M > dl.log 2>&1 || finish "FAILED (download)"; echo DL_DONE; date -u
while [ ! -f /workspace/GO ]; do sleep 10; done; echo GO_SEEN; date -u
python -W ignore qlabel.py $M labq.npz lab.npz  || finish "FAILED (qlabel)"; cp -f labq.npz /keep/ 2>/dev/null; date -u
python -W ignore truthflip.py $M tf.npz labq.npz f3_cards.json f4_cards.json  --layers 30,40,50,60 || finish "FAILED (truthflip)"; cp -f tf.npz /keep/ 2>/dev/null; date -u
python -W ignore selftruth.py $M st.npz labq.npz  --layers 30,40,50,60 || finish "FAILED (selftruth)"; cp -f st.npz /keep/ 2>/dev/null; date -u
python -W ignore selftruth_w2.py $M w2.npz st.npz --layers 30,40,50,60 || finish "FAILED (w2)"
finish DONE
