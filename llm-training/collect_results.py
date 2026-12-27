"""Copy what you need to bring back to the laptop into results-to-upload/ (upload that folder to Drive).

    python collect_results.py                   # Qwen3-1.7B run
    python collect_results.py --model Qwen/Qwen3-4B

Leaves out the large merged/ model and the checkpoint/ folder, which you do not need.
"""
import argparse
import shutil

from common import HERE, short_name

a = argparse.ArgumentParser()
a.add_argument("--model", default="Qwen/Qwen3-1.7B")
args = a.parse_args()

run = HERE / "outputs" / short_name(args.model)
dest = HERE / "results-to-upload" / short_name(args.model)
dest.mkdir(parents=True, exist_ok=True)
copied = []
for name in ("ollama", "adapter-best", "eval", "eval-base"):
    if (run / name).exists():
        shutil.copytree(run / name, dest / name, dirs_exist_ok=True)
        copied.append(name + "/")
for name in ("train_log.jsonl", "run_config.json"):
    if (run / name).exists():
        shutil.copy2(run / name, dest / name)
        copied.append(name)
size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()) / 2**20
print(f"Copied {', '.join(copied) or 'nothing'} to {dest} ({size:.0f} MB)")
if not (dest / "ollama" / "consent-checker.gguf").exists():
    print("Note: no GGUF file yet. Run convert_gguf (README step 6) and collect again.")
