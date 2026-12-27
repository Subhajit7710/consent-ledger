#!/usr/bin/env bash
# One-time setup on the college computer (Linux). Run from this folder:  bash setup_linux.sh
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# PyTorch with CUDA 12.6. If this fails, get the right command from https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python check_gpu.py
echo "Setup finished. Next: bash run_all_linux.sh"
