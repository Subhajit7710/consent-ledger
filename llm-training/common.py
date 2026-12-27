"""Shared helpers for training, evaluation and export.

The model sees exactly the same prompt in training, evaluation and on the laptop:
    system prompt + user message (requester, purpose, patient category, period, fields)
and must answer with the JSON the dataset gives, one decision per field:
    necessary | optional | excessive (= not required).
"""
import json
import os
import re
from pathlib import Path

# transformers 5.x downloads replacement GPU kernels from the Hugging Face Hub by default. On the
# college machine (driver 535 / CUDA 12.2) they hung at 100% CPU before training started, so use
# plain PyTorch layers instead. Set USE_HUB_KERNELS=1 to try them again.
os.environ.setdefault("USE_HUB_KERNELS", "0")

HERE = Path(__file__).resolve().parent
DECISIONS = ("necessary", "optional", "excessive")


def default_data_dir() -> Path:
    """data/ next to this script (Google Drive copy) or the project's ai-service/data/hospital."""
    for d in (HERE / "data", HERE.parent / "ai-service" / "data" / "hospital"):
        if (d / "sft_train.jsonl").exists():
            return d
    raise SystemExit("Dataset not found: put sft_train.jsonl etc. in a folder called 'data' next to this script.")


def short_name(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model_id.rstrip("/").split("/")[-1])


def load_split(data_dir: Path, split: str, limit: int = None):
    rows = []
    with open(Path(data_dir) / f"sft_{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line)["messages"])
            if limit and len(rows) >= limit:
                break
    return rows


def _template(tokenizer, messages, **kw):
    # enable_thinking=False switches off Qwen3's reasoning block; other templates ignore it.
    return tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False, **kw)


def render(tokenizer, messages):
    """(prompt text, answer text). The answer includes the end-of-turn token(s)."""
    prompt = _template(tokenizer, messages[:-1], add_generation_prompt=True)
    full = _template(tokenizer, messages)
    if full.startswith(prompt) and len(full) > len(prompt):
        answer = full[len(prompt):]
    else:
        answer = messages[-1]["content"] + (tokenizer.eos_token or "")
    return prompt, answer


def prompt_only(tokenizer, messages):
    msgs = messages[:-1] if messages and messages[-1]["role"] == "assistant" else messages
    return _template(tokenizer, msgs, add_generation_prompt=True)


def stop_token_ids(tokenizer, model=None):
    ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    for tok in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            ids.add(tid)
    gen = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen, int):
        ids.add(gen)
    elif isinstance(gen, (list, tuple)):
        ids.update(gen)
    return sorted(ids)


def parse_answer(text: str):
    """Model output -> dict, or None if it is not valid JSON."""
    if text is None:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        out = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


def field_decisions(answer: dict) -> dict:
    out = {}
    for item in (answer or {}).get("fields", []) or []:
        if isinstance(item, dict) and "field" in item:
            out[str(item["field"])] = str(item.get("decision", "")).strip().lower()
    return out


def gpu_memory_gb() -> float:
    import torch

    return torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0.0


SMALL_GPU_GB = 12  # below this (e.g. RTX 3050 4-8 GB) the model is loaded in 4 bits (QLoRA)


def want_4bit(choice: str) -> bool:
    """--quant auto | 4bit | none.  auto = 4-bit on GPUs with less than 12 GB."""
    if choice == "4bit":
        return True
    if choice == "none":
        return False
    mem = gpu_memory_gb()
    return 0 < mem < SMALL_GPU_GB


def load_model(model_id, device, dtype, four_bit=False):
    """AutoModelForCausalLM across transformers versions ('dtype' is the new name of 'torch_dtype').

    four_bit=True loads the weights as 4-bit NF4 (bitsandbytes), computing in `dtype`: QLoRA.
    """
    from transformers import AutoModelForCausalLM

    kw = {"low_cpu_mem_usage": True}
    if four_bit:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        kw["device_map"] = {"": 0} if device == "cuda" else {"": device}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **kw)
    return model if four_bit else model.to(device)


def has_real_bf16() -> bool:
    """bf16 in hardware (Ampere or newer: RTX 30xx, A4000, ...). A T4 only emulates it, very slowly,
    although torch.cuda.is_bf16_supported() still answers True there."""
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8


def pick_device(allow_cpu=False, precision="auto"):
    """Returns (device, compute dtype, weight dtype).

    auto: Ampere or newer GPU -> bf16 weights and compute
          older GPU (Kaggle T4)  -> fp32 weights, fp16 compute with loss scaling (mixed precision)
          CPU                    -> fp32
    """
    import torch

    if torch.cuda.is_available():
        # On the college A4000 (driver 535) float32 matrix multiplies hung with PyTorch's default BLAS
        # choice; plain cuBLAS works for every dtype there. TORCH_BLAS=default keeps PyTorch's choice.
        if os.environ.get("TORCH_BLAS", "cublas") != "default":
            torch.backends.cuda.preferred_blas_library(os.environ.get("TORCH_BLAS", "cublas"))
        if precision == "auto":
            precision = "bf16" if has_real_bf16() else "fp16"
        if precision == "bf16":
            return "cuda", torch.bfloat16, torch.bfloat16
        if precision == "fp16":
            return "cuda", torch.float16, torch.float32
        return "cuda", torch.float32, torch.float32
    if not allow_cpu:
        raise SystemExit(
            "No CUDA GPU found. Check that the NVIDIA driver works (nvidia-smi) and that PyTorch "
            "was installed with CUDA (python check_gpu.py). Use --cpu only for a tiny test run."
        )
    if precision == "fp16":  # only for testing the mixed-precision code path
        return "cpu", torch.float16, torch.float32
    return "cpu", torch.float32, torch.float32
