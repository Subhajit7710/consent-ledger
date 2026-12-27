# The fine-tuned LLM on the laptop (Ollama, CPU)

This folder holds the model trained on Kaggle: Qwen3-1.7B with a LoRA adapter, 8-bit GGUF,
about 1.8 GB. The AI service asks it to judge every requested field (necessary / optional /
not required). If it is not running, the service falls back to the TF-IDF model automatically.

## Install once

1. Install Ollama: https://ollama.com/download (Windows installer). It starts in the background.
2. From Kaggle's `results.zip`, copy everything inside `Qwen3-1.7B/ollama/` into this folder:
   `consent-checker.gguf`, `Modelfile` and `model_info.json`.
3. Open Command Prompt in this folder and run:
   ```
   ollama create consent-checker -f Modelfile
   ```
4. Quick test. The first answer takes longer, because the model has to load:
   ```
   ollama run consent-checker "Requester role: Insurance company / TPA
   Purpose category: Cashless insurance claim
   Purpose: Cashless claim for hospitalisation due to appendicitis
   Patient category: Adult
   Access period requested: 30 days
   Requested fields: full_name, current_diagnosis, hiv_status"
   ```
   It should answer with JSON that marks `hiv_status` as `excessive`.

## Use it

Start the AI service as usual (`uvicorn app:app --port 8000` in `ai-service`) and open
http://127.0.0.1:8000/health. It should show `"llm": {"available": true, ...}`. Each report
then says *Checked by: fine-tuned LLM (consent-checker via Ollama) in N s*.

On an 8 GB laptop's CPU, one check takes roughly 20–90 seconds. The same request is cached,
so the patient's view is instant after the organisation's preview.

| Setting (environment variable) | Default | Meaning |
|---|---|---|
| `USE_LLM` | `auto` | `0` = always use the TF-IDF model (e.g. for fast tests) |
| `LLM_MODEL` | `consent-checker` | Ollama model name |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | where Ollama listens |
| `LLM_TIMEOUT` | `240` | seconds before giving up and using TF-IDF |

`*.gguf` files are not committed to git (see `.gitignore`).
