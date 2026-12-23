#!/usr/bin/env bash
# LOCKED step 3c: steering + story control on two more families. 1x A100 SXM ($2.19/h), 150 min hard stop (~$5.50), 200 GB disk.
# per model: own labels (qlabel.py, unchanged from 12) -> steer.py (unchanged, layers 10,16,22,28,34) -> steer_ctrl.py at the layer steer.py chose.
set -u -o pipefail
exec >>/workspace/job.log 2>&1
while IFS= read -r -d "" kv; do case "$kv" in RUNPOD_*|HF_TOKEN=*) export "$kv";; esac; done < /proc/1/environ
( sleep 9000; echo "[hard stop]"; cp -f /workspace/job.log /workspace/*_*.npz /keep/ 2>/dev/null; sync; runpodctl stop pod "$RUNPOD_POD_ID" ) &
cd /workspace; mountpoint -q /keep || { echo "MARK FAILED (no /keep)"; sleep 120; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PIP_BREAK_SYSTEM_PACKAGES=1
pip install -q "transformers==4.57.1" accelerate hf_transfer "huggingface_hub[cli]>=0.34,<1.0" "datasets==3.6.0" scikit-learn 2>&1 | tail -1
while [ ! -f /workspace/GO ]; do sleep 10; done; echo GO_SEEN; date -u
one() {  # $1 tag  $2 model id
  T=$1; M=$2; echo "=== $T $M"; date -u
  hf download $M --exclude "original/*" "*.pth" "*.gguf" > dl_$T.log 2>&1 || { echo "SKIP $T (download failed)"; tail -3 dl_$T.log; return; }
  python -W ignore qlabel.py $M lab_$T.npz lab.npz || { echo "SKIP $T (qlabel failed)"; return; }; cp -f lab_$T.npz /keep/
  python -W ignore steer.py $M steer_$T.npz lab_$T.npz f3_cards.json f4_cards.json --layers 10,16,22,28,34 || { echo "SKIP $T (steer failed)"; return; }; cp -f steer_$T.npz /keep/
  L=$(python -c "import numpy as np;print(int(np.load('steer_$T.npz',allow_pickle=True)['chosen']))")
  python -W ignore steer_ctrl.py $M ctrl_$T.npz lab_$T.npz f3_cards.json f4_cards.json --layers $L --fix $L || echo "SKIP $T ctrl (failed)"; cp -f ctrl_$T.npz /keep/ 2>/dev/null
  rm -rf /workspace/hf/hub/models--*; echo "=== $T DONE"; date -u
}
one phi4 microsoft/phi-4
one mistral mistralai/Mistral-Small-24B-Instruct-2501
md5sum *_*.npz; date -u; echo "MARK DONE"; cp -f job.log *_*.npz /keep/; sync; sleep 600; runpodctl stop pod "$RUNPOD_POD_ID"
