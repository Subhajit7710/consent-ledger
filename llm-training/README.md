# Fine-tuning the small LLM (any NVIDIA GPU: RTX 3050 laptop, RTX A4000, ...)

This folder trains a small language model to check a hospital data request **field by field**.
For each requested field it answers:

| Decision | Meaning |
|---|---|
| `necessary` | needed for this purpose (part of the minimum set) |
| `optional` | sometimes justified; the patient may ask why |
| `excessive` | **not required** for this purpose: recommended to leave out |

It also lists the not-required fields, the minimum necessary set and the optional set, and
says whether the access period is too long. The patient still decides and may share a field
that is not required.

Example input (what the model receives):

```
Requester role: Insurance company / TPA
Purpose category: Cashless insurance claim
Purpose: Cashless claim for hospitalisation due to appendicitis
Patient category: Adult
Access period requested: 30 days
Requested fields: full_name, insurance_policy_details, current_diagnosis, hiv_status
```

Expected output (shortened):

```json
{"fields": [
  {"field": "current_diagnosis", "decision": "necessary", "reason": "..."},
  {"field": "hiv_status", "decision": "excessive", "reason": "Sensitive health data unrelated to appendicitis ..."}],
 "not_required": ["hiv_status"], "minimum_necessary": ["full_name", "insurance_policy_details", "current_diagnosis"],
 "optional": [], "period": {"requested_days": 30, "suggested_max_days": 60, "too_long": false}}
```

Models:
- **Qwen3-1.7B**: the one that runs on the 8 GB laptop.
- **Qwen3-4B**: an optional comparison run. It needs a 16 GB GPU.

Both are Apache-2.0 licensed and need no Hugging Face login.

## Settings are picked for the GPU automatically

| GPU | How the model is loaded | Batch | Epochs |
|---|---|---|---|
| Kaggle T4 (16 GB, no bf16) | fp32 weights, fp16 mixed precision | 2 x 8 | 2 |
| 12 GB or more (e.g. RTX A4000) | bf16, LoRA | 4 x 4 | 2 |
| under 12 GB (e.g. **RTX 3050 laptop, 4–6 GB**) | **4-bit (QLoRA)**, LoRA | 1 x 16 | 1 |

The effective batch is 16 in both cases. The first line of the training log shows what was
chosen. You can override any setting by hand: `--quant 4bit|none`, `--batch-size`,
`--grad-accum`, `--epochs`.

## On Kaggle (recommended): free T4 GPU, runs unattended

1. Sign in at kaggle.com. **Verify your phone number** (Settings → Phone verification);
   it is needed for GPUs and internet.
2. **Upload the data:** Datasets → **New Dataset** → drop `consent-llm-training.zip` → title
   `consent-llm-training` → keep it **Private** → Create. Kaggle unzips it.
3. **Create the notebook:** Code → **New Notebook** → File → **Import Notebook** → choose
   `kaggle_train.ipynb` (it is also inside the zip).
4. In the right-hand panel:
   - **Add Input** → Your Datasets → `consent-llm-training`;
   - Session options → **Accelerator: GPU T4 x2**;
   - Session options → **Internet: On**.
5. Click **Save Version** → **Save & Run All (Commit)** → Save. It runs in the background for
   about 5–7 hours. You can close the browser and come back later.
6. Open the notebook → **Output** tab → download **`results.zip`** (about 2 GB). It holds the
   laptop model (`ollama/`), the scores (`eval/`, `eval-base/`) and the training log.

On the T4 the scripts choose fp32 weights with fp16 mixed precision and loss scaling (the
T4 has no hardware bf16), batch 2 x 8, 2 epochs. Evaluation runs in fp32. Training uses the
first T4. The zero-shot score and half of the evaluation use the second.

To check progress while it runs, open the version that is running and look at the log. It
prints `step N/750 ... ETA` every 10 steps.

## What is in this folder

| File | Purpose |
|---|---|
| `data/sft_train.jsonl` | 6,000 training requests (chat format) |
| `data/sft_val.jsonl` | 500 validation requests (picks the best checkpoint) |
| `data/sft_test.jsonl` | 800 test requests (new purpose wordings) |
| `data/sft_challenge.jsonl` | 500 requests with medical conditions and field names never seen in training |
| `data/baseline_metrics.json` | scores of the current TF-IDF model, to compare against |
| `data/README.md` | how the dataset was made |
| `setup_windows.bat` / `setup_linux.sh` | one-time install (virtual environment, PyTorch with CUDA, libraries) |
| `check_gpu.py` | checks that PyTorch can use the A4000 |
| `train_lora.py` | LoRA fine-tuning |
| `evaluate.py` | scores the model on the test and challenge splits |
| `export_model.py` | merges the adapter into the model and writes the Ollama `Modelfile` |
| `convert_gguf_windows.bat` / `convert_gguf_linux.sh` | converts the model to one GGUF file for the laptop |
| `collect_results.py` | gathers what you bring back into `results-to-upload/` |
| `kaggle_train.ipynb` | the Kaggle notebook: does everything, writes `results.zip` |
| `run_all_windows.bat` / `run_all_linux.sh` | does steps 3 to 7 in one go (own computer) |
| `cublas_run.py` | only if training hangs at step 1 on an old NVIDIA driver (see the last table) |

## On your own computer (instead of Kaggle)

You need:
- an NVIDIA GPU with at least 4 GB of memory;
- internet access, to download the model and the libraries;
- about **20 GB** of free disk for the 1.7B run;
- Python **3.10 to 3.13**;
- `git`, for the GGUF step.

On a **laptop**, keep it plugged in and turn sleep off for the whole run. On Windows:
Settings → System → Power → Screen and sleep → *Never* (when plugged in).

Use a folder whose path has no spaces, e.g. `D:\consent-llm-training`.

1. **Download from Google Drive and unzip** the `consent-llm-training` folder.
2. **Check the GPU.** Open a terminal (Windows: Command Prompt) and run `nvidia-smi`. It
   should list the GPU, e.g. `NVIDIA GeForce RTX 3050 Laptop GPU`.
3. **Set up, once:** double-click `setup_windows.bat` (on Linux: `bash setup_linux.sh`).
   It ends by running `check_gpu.py`, which must print the GPU name and
   `bf16 supported: True`.
4. **Train, evaluate and export:** run `run_all_windows.bat` (on Linux: `bash run_all_linux.sh`).
   Leave it running. The ETA is printed every 10 steps.

   You can also run each step yourself (activate first: `.venv\Scripts\activate`, or on
   Linux `source .venv/bin/activate`):
   ```
   set HF_HOME=%CD%\hf-cache        (Linux: export HF_HOME=$PWD/hf-cache)
   python train_lora.py
   python evaluate.py
   python evaluate.py --base-only --limit 200
   python export_model.py
   convert_gguf_windows.bat         (Linux: bash convert_gguf_linux.sh)
   python collect_results.py
   ```
   `--base-only` scores the same model *without* fine-tuning. That gives the
   "before vs after fine-tuning" row for the report.

   To check that the GPU is working, run this in a second terminal. It prints a line every
   2 seconds; Ctrl+C stops it:
   ```
   nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv -l 2
   ```
   While training, utilisation should mostly be above 30%.
5. **If the session ends during training,** run `python train_lora.py --resume`. It
   continues from the last saved checkpoint (saved every 100 steps). Then run the remaining
   commands.
6. **GGUF conversion** (`convert_gguf_*`) downloads `llama.cpp` and writes
   `outputs/Qwen3-1.7B/ollama/consent-checker.gguf` (about 1.8 GB, 8-bit). If it fails, the
   trained model is still safe in `outputs/`. Send me the error, or bring back
   `outputs/Qwen3-1.7B/merged/` and convert it later.
7. **Upload `results-to-upload/` to Google Drive.** It holds:
   - `ollama/`: GGUF file + `Modelfile`. This is what runs on the laptop.
   - `adapter-best/`: the LoRA adapter (small backup).
   - `eval/results.json`, `eval-base/results.json`: scores for the report.
   - `train_log.jsonl`, `run_config.json`: training curve and settings.

   Do not upload `outputs/*/merged/`, `checkpoint/`, `.venv/` or `hf-cache/`. They are large and
   not needed.

### Optional: the 4B comparison run (16 GB GPU only, not on an RTX 3050)

```
python train_lora.py --model Qwen/Qwen3-4B --quant none --batch-size 2 --grad-accum 8
python evaluate.py --model Qwen/Qwen3-4B --batch-size 8
python collect_results.py --model Qwen/Qwen3-4B
```

For the report you only need its `eval/results.json`. The laptop runs the 1.7B model.

### How long it takes (rough estimates, not measured)

| Step | RTX 3050 laptop, 1.7B, 4-bit, 1 epoch | RTX A4000, 1.7B, 2 epochs |
|---|---|---|
| Setup + model download | 15–30 min | 15–30 min |
| Training | about 2–4 h (375 steps) | about 1–2 h (750 steps) |
| Evaluation, 1,300 requests | about 1.5–3 h | about 20–40 min |
| Export + GGUF | about 15 min | about 10 min |

The training log prints the real ETA every 10 steps. To shorten evaluation, add
`--limit 300` to the evaluation command (the report should then say it used the first 300
requests of each split).

## On the laptop (8 GB, CPU only)

1. Install Ollama from https://ollama.com/download.
2. Copy `results-to-upload/Qwen3-1.7B/ollama/` from Drive into the project, e.g.
   `consent-ledger\llm-model\`.
3. In that folder run:
   ```
   ollama create consent-checker -f Modelfile
   ollama run consent-checker "Requester role: Insurance company / TPA
   Purpose category: Cashless insurance claim
   Purpose: Cashless claim for hospitalisation due to appendicitis
   Patient category: Adult
   Access period requested: 30 days
   Requested fields: full_name, current_diagnosis, hiv_status"
   ```
   It should answer with the JSON above. Next, the AI service will call this model, and fall
   back to the TF-IDF model if Ollama is not running.

## Settings (for the report)

| Setting | Value | Why |
|---|---|---|
| Method | LoRA on all linear layers, rank 16, alpha 32, dropout 0.05 | trains about 1% of the weights |
| Precision | GPU of 12 GB or more: bf16 weights. Smaller GPU (RTX 3050): 4-bit NF4 weights with double quantisation, bf16 compute (QLoRA) | QLoRA fits the 1.7B model in about 3 GB of GPU memory with little loss in quality |
| Loss | only on the answer tokens | the model learns to answer, not to repeat the prompt |
| Optimiser | AdamW, learning rate 2e-4, cosine schedule, 3% warm-up | standard for LoRA |
| Batch | effective 16: 4 x 4 (A4000), 1 x 16 (RTX 3050), 2 x 8 (4B) | same effective batch on every GPU |
| Epochs | 2 on the A4000, 1 on the RTX 3050; best checkpoint by validation loss | the validation split is never used for testing |
| Max length | 1,536 tokens | the longest example is about 1,000 tokens |
| Decoding | greedy (temperature 0) | the same request always gets the same answer |
| Seed | 42 | reproducible |

Scoring (`evaluate.py`): every requested field counts once. Accuracy and macro-F1 cover the
three decisions; *excessive recall* is the share of not-required fields that the model
catches. A field the model leaves out, or an answer that is not valid JSON, counts as wrong.
The results table should look like this:

| Split | TF-IDF baseline | Qwen3-1.7B zero-shot | Qwen3-1.7B + LoRA | Qwen3-4B + LoRA |
|---|---|---|---|---|
| Test (macro-F1) | 0.981 | ... | ... | ... |
| Challenge (macro-F1) | 0.884 | ... | ... | ... |

The challenge split is the one that matters. It contains conditions (e.g. bipolar disorder,
sickle cell) and field names (e.g. `psychiatric_notes`, `salary_slip`) that never appear in
training. The TF-IDF baseline drops to 0.884 there. The fine-tuned LLM is expected to do
better because it knows what these words mean.

## If something goes wrong

| Problem | Fix |
|---|---|
| `CUDA is NOT available` | PyTorch was installed without CUDA. Run `pip uninstall torch`, then install it with the command for your CUDA version from https://pytorch.org/get-started/locally/ (`nvidia-smi` shows the version, top right). |
| `pip install torch` finds no version | Your Python is too new or too old. Install Python 3.11 and run the setup again. |
| `CUDA out of memory` | Training: add `--quant 4bit --batch-size 1 --grad-accum 16 --max-len 1024`. Evaluation: add `--batch-size 2`. Close other programs that use the GPU (games, browsers with many tabs). |
| `bitsandbytes` error on Windows | `pip install -U bitsandbytes`, then try again. If it still fails, use `--quant none` (only works on GPUs with 8 GB or more). |
| Training hangs at step 1, GPU at 0% (seen on an old driver 535) | Start it through the launcher: `python cublas_run.py train_lora.py`. If it still hangs, reinstall PyTorch for CUDA 11.8: `pip uninstall -y torch` then `pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118`. |
| Download is slow or blocked | The college network may need a proxy. Set `HTTPS_PROXY`, or download on another network. The files are cached in `hf-cache/`. |
| Training stopped | Run `python train_lora.py --resume`. |
| GGUF step: `ModuleNotFoundError: X` | Run `pip install X` and repeat step 6. |
| Answers are not valid JSON | Check `eval/predictions_test.jsonl`. Train longer (`--epochs 3`) or raise `--lr 3e-4`. |
