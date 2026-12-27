#!/usr/bin/env bash
# Train, evaluate and export Qwen3-1.7B. Run setup_linux.sh once before this.
# If it stops part-way, run:  python train_lora.py --resume   and then the remaining lines.
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
export HF_HOME="$PWD/hf-cache" PYTHONUNBUFFERED=1 USE_HUB_KERNELS=0
python check_gpu.py
python train_lora.py
python evaluate.py
python evaluate.py --base-only --limit 200
python export_model.py
bash convert_gguf_linux.sh
python collect_results.py
echo "All done. Upload the folder results-to-upload to Google Drive."
