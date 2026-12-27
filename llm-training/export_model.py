"""Merge the LoRA adapter into the base model and prepare it for the laptop (Ollama, CPU).

    python export_model.py                         # Qwen3-1.7B run
    python export_model.py --model Qwen/Qwen3-4B

Writes outputs/<model>/merged/ (full model, safetensors) and outputs/<model>/ollama/Modelfile.
Then convert to GGUF with llama.cpp (README step 6 or the run_all script):
    python llama.cpp/convert_hf_to_gguf.py outputs/<model>/merged --outtype q8_0 \
        --outfile outputs/<model>/ollama/consent-checker.gguf
Copy the ollama/ folder to the laptop and run there:  ollama create consent-checker -f Modelfile
"""
import argparse
import json
from pathlib import Path

import torch

from common import HERE, default_data_dir, load_model, load_split, short_name, stop_token_ids

SYSTEM_MARK, USER_MARK = "@@SYSTEM@@", "@@PROMPT@@"


def parse_args():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", default="Qwen/Qwen3-1.7B")
    a.add_argument("--adapter", default=None, help="default: outputs/<model>/adapter-best")
    a.add_argument("--name", default="consent-checker", help="Ollama model name")
    a.add_argument("--data", default=None)
    return a.parse_args()


def main():
    args = parse_args()
    from peft import PeftModel
    from transformers import AutoTokenizer

    run_dir = HERE / "outputs" / short_name(args.model)
    adapter = Path(args.adapter) if args.adapter else run_dir / "adapter-best"
    if not adapter.exists():
        raise SystemExit(f"Adapter not found: {adapter}. Train first.")
    merged, ollama = run_dir / "merged", run_dir / "ollama"
    ollama.mkdir(parents=True, exist_ok=True)

    # Merge on the CPU in bf16 (about 4 GB of RAM for 1.7B): works on any GPU size, also after 4-bit training.
    print(f"Merging {adapter} into {args.model} on the CPU ...")
    model = load_model(args.model, "cpu", torch.bfloat16)
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model.save_pretrained(merged, safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(adapter if (adapter / "tokenizer_config.json").exists() else args.model)
    tokenizer.save_pretrained(merged)
    print(f"Saved merged model to {merged}")

    # Ollama prompt template = the model's own chat template, rendered exactly as in training.
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_MARK}, {"role": "user", "content": USER_MARK}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    if tokenizer.bos_token and rendered.startswith(tokenizer.bos_token):
        rendered = rendered[len(tokenizer.bos_token):]  # llama.cpp adds BOS itself
    template = rendered.replace(SYSTEM_MARK, "{{ .System }}").replace(USER_MARK, "{{ .Prompt }}")
    system = load_split(Path(args.data) if args.data else default_data_dir(), "test", 1)[0][0]["content"]
    stops = sorted({tokenizer.convert_ids_to_tokens(i) for i in stop_token_ids(tokenizer, model)})
    lines = [
        f"# Ollama model for the consent ledger: one decision per requested field.",
        f"# Base: {args.model}, LoRA: {adapter.name}. Create with:  ollama create {args.name} -f Modelfile",
        f"FROM ./{args.name}.gguf",
        f'TEMPLATE """{template}"""',
        f'SYSTEM """{system}"""',
        "PARAMETER temperature 0",
        "PARAMETER num_ctx 3072",
        "PARAMETER num_predict 1024",
    ] + [f'PARAMETER stop "{s}"' for s in stops]
    (ollama / "Modelfile").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ollama / "model_info.json").write_text(json.dumps(
        {"base_model": args.model, "adapter": str(adapter), "ollama_name": args.name, "system_prompt": system},
        indent=2))
    print(f"Wrote {ollama / 'Modelfile'}")
    print("\nNext: convert to GGUF (README step 6):")
    print(f"  python llama.cpp/convert_hf_to_gguf.py {merged} --outtype q8_0 --outfile {ollama / (args.name + '.gguf')}")


if __name__ == "__main__":
    main()
