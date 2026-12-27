#!/usr/bin/env bash
# Convert the merged model to one GGUF file for Ollama on the laptop.
# Usage: bash convert_gguf_linux.sh            (Qwen3-1.7B)
#        bash convert_gguf_linux.sh Qwen3-4B
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
RUN="${1:-Qwen3-1.7B}"
[ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp
pip install gguf sentencepiece protobuf
python llama.cpp/convert_hf_to_gguf.py "outputs/$RUN/merged" --outtype q8_0 --outfile "outputs/$RUN/ollama/consent-checker.gguf"
echo "GGUF written to outputs/$RUN/ollama/consent-checker.gguf"
