"""Builds kaggle_train.ipynb (run once by the developer; the notebook is shipped in the zip)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("""# Consent ledger: fine-tune Qwen3-1.7B on Kaggle (GPU T4 x2)

The model learns to judge every requested hospital data field as **necessary / optional /
excessive (not required)**, with a reason, the not-required list and the access-period check.

**Before running**, in the right-hand panel:
1. **Input**: add your dataset `consent-llm-training` (the uploaded zip).
2. **Session options → Accelerator**: `GPU T4 x2`.
3. **Session options → Internet**: on (it needs a phone-verified account).

Then click **Save Version → Save & Run All (Commit)**. It runs in the background for about
5–7 hours; you can close the browser. When it has finished, open the notebook's **Output**
tab and download **`results.zip`**.

What runs: setup → zero-shot score of the untrained model (on the second T4, while training
runs on the first) → LoRA training, 2 epochs → scores on the test and challenge splits →
export for the laptop (GGUF + Ollama Modelfile) → `results.zip`."""),
    code("""# Settings (leave as they are for the real run)
MODEL = "Qwen/Qwen3-1.7B"
TRAIN_ARGS = ""       # extra training options, e.g. "--epochs 1" for a quicker run
EVAL_LIMIT = ""       # e.g. "--limit 300" to score only the first 300 requests of each split
EXTRA = ""            # options for every training and evaluation run (testing only)
BASE_LIMIT = "--limit 200"   # zero-shot run of the untrained model: first 200 requests per split"""),
    code("""import glob, json, os, shutil, subprocess, sys, time

found = glob.glob("/kaggle/input/**/train_lora.py", recursive=True)
assert found, "Dataset not found: in the right panel click 'Add Input' and add your consent-llm-training dataset."
SRC = os.path.dirname(found[0])
WORK = "/kaggle/working/consent-llm-training"
shutil.copytree(SRC, WORK, dirs_exist_ok=True)
os.chdir(WORK)
os.environ.update(USE_HUB_KERNELS="0", PYTHONUNBUFFERED="1", HF_HOME="/tmp/hf-cache",
                  TOKENIZERS_PARALLELISM="false", TORCH_BLAS="default")
RUN = "outputs/" + MODEL.split("/")[-1]


def sh(cmd, check=True):
    \"\"\"Run a shell command, streaming its output into this notebook.\"\"\"
    print(f"$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True)
    if check and p.returncode:
        raise SystemExit(f"Command failed ({p.returncode}): {cmd}")
    return p.returncode


print("Files from", SRC)
print(sorted(os.listdir("data")))"""),
    code("""# Libraries: Kaggle already has PyTorch with CUDA; this only adds what is missing.
sh('pip install -q "transformers>=4.51" "peft>=0.13" "accelerate>=0.34" sentencepiece protobuf')
# Kaggle ships torchao 0.10, which the current peft refuses to load ("only versions above 0.16").
# It is not needed here, so remove it.
sh("pip uninstall -y -q torchao", check=False)
sh("nvidia-smi", check=False)
sh("python check_gpu.py", check=False)
gpus = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("GPU ")
print("GPUs:", gpus)"""),
    code("""# Download the model once, so the two jobs below do not download it at the same time.
from huggingface_hub import snapshot_download
if not os.path.isdir(MODEL):
    snapshot_download(MODEL)
print("model ready")"""),
    code("""# Zero-shot score of the UNTRAINED model ("before fine-tuning" row of the report).
# With two T4s it runs on the second one while training uses the first.
base_cmd = f"python evaluate.py --model {MODEL} --base-only {BASE_LIMIT} {EXTRA} > base_eval.log 2>&1"
base_proc = None
if gpus > 1:
    base_proc = subprocess.Popen("CUDA_VISIBLE_DEVICES=1 " + base_cmd, shell=True)
    print("Zero-shot evaluation started on GPU 1 (log: base_eval.log)")
else:
    print("Only one GPU: the zero-shot evaluation runs after training.")"""),
    code("""# LoRA fine-tuning on GPU 0. Prints loss and ETA every 10 steps; validation every 100.
t0 = time.time()
sh(f"CUDA_VISIBLE_DEVICES=0 python train_lora.py --model {MODEL} {TRAIN_ARGS} {EXTRA}")
print(f"Training took {(time.time() - t0) / 3600:.2f} h")"""),
    code("""# Scores of the fine-tuned model: test split on GPU 0, challenge split on GPU 1 (in parallel).
if base_proc is not None:
    base_proc.wait()
else:
    sh(base_cmd, check=False)
print(open("base_eval.log").read()[-1500:])

t0 = time.time()
cmds = {s: f"python evaluate.py --model {MODEL} --splits {s} --out {RUN}/eval/{s} {EVAL_LIMIT} {EXTRA} > eval_{s}.log 2>&1"
        for s in ("test", "challenge")}
if gpus > 1:
    procs = [subprocess.Popen(f"CUDA_VISIBLE_DEVICES={i} {c}", shell=True) for i, c in enumerate(cmds.values())]
    codes = [p.wait() for p in procs]
else:
    codes = [sh("CUDA_VISIBLE_DEVICES=0 " + c, check=False) for c in cmds.values()]
for s in cmds:
    print(open(f"eval_{s}.log").read()[-900:])
assert not any(codes), "An evaluation failed: see the logs above."

# One results.json with both splits, next to the zero-shot one.
merged = None
for s in cmds:
    r = json.load(open(f"{RUN}/eval/{s}/results.json"))
    merged = merged or {k: v for k, v in r.items() if k not in ("splits", "baseline_tfidf_full_split")}
    merged.setdefault("splits", {}).update(r["splits"])
    merged.setdefault("baseline_tfidf_full_split", {}).update(r.get("baseline_tfidf_full_split", {}))
json.dump(merged, open(f"{RUN}/eval/results.json", "w"), indent=2)
print(f"Evaluation took {(time.time() - t0) / 60:.0f} min")"""),
    code("""# Export for the laptop: merge the adapter, write the Ollama Modelfile, convert to GGUF (8-bit).
sh(f"python export_model.py --model {MODEL}")
gguf = f"{RUN}/ollama/consent-checker.gguf"
ok = sh("test -d /tmp/llama.cpp || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp", check=False) == 0
ok = ok and sh("pip install -q gguf sentencepiece protobuf", check=False) == 0
ok = ok and sh(f"python /tmp/llama.cpp/convert_hf_to_gguf.py {RUN}/merged --outtype q8_0 --outfile {gguf}", check=False) == 0
print("GGUF:", f"{os.path.getsize(gguf) / 2**30:.2f} GB" if ok and os.path.exists(gguf) else
      "conversion FAILED - the merged model is kept in the output so it can be converted later")"""),
    code("""# Pack everything you need into results.zip (Output tab) and remove large leftovers.
sh(f"python collect_results.py --model {MODEL}")
if not os.path.exists(gguf):
    shutil.copytree(f"{RUN}/merged", f"results-to-upload/{os.path.basename(RUN)}/merged", dirs_exist_ok=True)
shutil.make_archive("/kaggle/working/results", "zip", "results-to-upload")
for leftover in (f"{RUN}/merged", f"{RUN}/checkpoint", "results-to-upload"):
    shutil.rmtree(leftover, ignore_errors=True)
if os.path.exists(gguf):
    os.remove(gguf)  # it is inside results.zip
print(f"results.zip: {os.path.getsize('/kaggle/working/results.zip') / 2**30:.2f} GB")

# Final table for the report
r, b = json.load(open(f"{RUN}/eval/results.json")), json.load(open(f"{RUN}/eval-base/results.json"))
print(f"\\n{'split':<11}{'model':<26}{'accuracy':>10}{'macro-F1':>10}{'excess. recall':>16}")
for s in ("test", "challenge"):
    rows = [("TF-IDF baseline", r["baseline_tfidf_full_split"].get(s)),
            ("zero-shot (no training)", b["splits"].get(s)), ("fine-tuned (LoRA)", r["splits"].get(s))]
    for name, m in rows:
        if m:
            print(f"{s:<11}{name:<26}{m['accuracy']:>10.3f}{m['macro_f1']:>10.3f}{m['excessive_recall']:>16.3f}")
print("\\nDone. Download results.zip from the Output tab.")"""),
]
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
}
nbf.write(nb, "kaggle_train.ipynb")
print("wrote kaggle_train.ipynb")
