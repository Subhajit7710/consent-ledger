"""LoRA fine-tuning of a small LLM on the hospital over-collection dataset.

For every requested data field the model learns to answer necessary / optional / excessive
(not required) with a reason, plus the not-required list and the access-period check.

    python train_lora.py                                  # Qwen3-1.7B, settings chosen for your GPU
    python train_lora.py --model Qwen/Qwen3-4B            # comparison run (needs a 16 GB GPU)

Settings follow the GPU automatically:
    Kaggle T4 (16 GB, no bf16):            fp32 weights + fp16 mixed precision, batch 2 x 8, 2 epochs
    GPU with 12 GB or more (RTX A4000):    bf16 model, batch 4 x 4, 2 epochs
    smaller GPU (RTX 3050 laptop, 4-8 GB): 4-bit model (QLoRA), batch 1 x 16, 1 epoch
Any of them can be set by hand (--precision, --quant, --batch-size, --grad-accum, --epochs).

If the session is interrupted, run the same command again with --resume.
Outputs go to outputs/<model name>/:
    adapter-best/     LoRA adapter with the lowest validation loss  (what you keep)
    checkpoint/       latest adapter + optimizer state, for --resume
    train_log.jsonl   loss, validation loss, learning rate per step
    run_config.json   every setting used
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from common import (HERE, default_data_dir, gpu_memory_gb, load_model, load_split, pick_device, render, short_name,
                    want_4bit)


def parse_args():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", default="Qwen/Qwen3-1.7B", help="Hugging Face model id or local folder")
    a.add_argument("--data", default=None, help="folder with sft_*.jsonl (default: ./data)")
    a.add_argument("--out", default=None, help="output folder (default: outputs/<model name>)")
    a.add_argument("--epochs", type=float, default=None, help="default: 2, or 1 on a small GPU")
    a.add_argument("--lr", type=float, default=2e-4)
    a.add_argument("--batch-size", type=int, default=None, help="default: 4, or 1 on a small GPU")
    a.add_argument("--grad-accum", type=int, default=None, help="default: 16 / batch-size (effective batch 16)")
    a.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                   help="auto: bf16 on RTX 30xx/A4000 and newer, fp16 mixed precision on a T4")
    a.add_argument("--quant", choices=["auto", "4bit", "none"], default="auto",
                   help="load the model in 4 bits (QLoRA); auto = only on GPUs under 12 GB")
    a.add_argument("--max-len", type=int, default=1536, help="longer examples are skipped")
    a.add_argument("--lora-r", type=int, default=16)
    a.add_argument("--lora-alpha", type=int, default=32)
    a.add_argument("--lora-dropout", type=float, default=0.05)
    a.add_argument("--warmup", type=float, default=0.03, help="share of steps used for warm-up")
    a.add_argument("--eval-every", type=int, default=100, help="optimizer steps between validations")
    a.add_argument("--eval-samples", type=int, default=200, help="validation examples per check")
    a.add_argument("--limit-train", type=int, default=None, help="use only N training examples")
    a.add_argument("--max-steps", type=int, default=None, help="stop after N optimizer steps (testing)")
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--resume", action="store_true", help="continue from outputs/<model>/checkpoint")
    a.add_argument("--no-grad-checkpointing", action="store_true", help="faster, uses more GPU memory")
    a.add_argument("--cpu", action="store_true", help="allow CPU (only for a tiny test model)")
    return a.parse_args()


def encode(tokenizer, messages, max_len):
    prompt, answer = render(tokenizer, messages)
    p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    r = tokenizer(answer, add_special_tokens=False)["input_ids"]
    ids = p + r
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [-100] * len(p) + r}  # loss only on the answer


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        labels[i, :k] = torch.tensor(b["labels"])
        mask[i, :k] = 1
    return ids, mask, labels


@torch.no_grad()
def validation_loss(model, data, batch_size, pad_id, device, dtype):
    use_amp = dtype != torch.float32
    model.eval()
    total, tokens = 0.0, 0
    for i in range(0, len(data), batch_size):
        ids, mask, labels = (t.to(device) for t in collate(data[i:i + batch_size], pad_id))
        with torch.autocast(device_type=device, dtype=dtype, enabled=use_amp):
            logits = model(input_ids=ids, attention_mask=mask).logits
        shift_logits = logits[:, :-1].float()
        shift_labels = labels[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1),
            ignore_index=-100, reduction="sum",
        )
        total += float(loss)
        tokens += int((shift_labels != -100).sum())
    model.train()
    return total / max(1, tokens)


def main():
    args = parse_args()
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device, dtype, weight_dtype = pick_device(args.cpu, args.precision)
    four_bit = want_4bit(args.quant)
    small = four_bit or 0 < gpu_memory_gb() < 12
    if args.batch_size is None:
        args.batch_size = 1 if small else 2 if weight_dtype == torch.float32 and device == "cuda" else 4
    if args.grad_accum is None:
        args.grad_accum = max(1, 16 // args.batch_size)
    if args.epochs is None:
        args.epochs = 1 if small else 2
    data_dir = Path(args.data) if args.data else default_data_dir()
    out = Path(args.out) if args.out else HERE / "outputs" / short_name(args.model)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoint"

    print(f"Model {args.model} on {device} (weights {weight_dtype}, compute {dtype}{', 4-bit QLoRA' if four_bit else ''}, "
          f"GPU memory {gpu_memory_gb():.1f} GB); batch {args.batch_size} x {args.grad_accum}, "
          f"{args.epochs:g} epoch(s); data {data_dir}; output {out}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    def prepare(split, limit=None):
        rows = [encode(tokenizer, m, args.max_len) for m in load_split(data_dir, split, limit)]
        kept = [r for r in rows if r is not None]
        if len(kept) < len(rows):
            print(f"  {split}: skipped {len(rows) - len(kept)} examples longer than {args.max_len} tokens")
        return kept

    train = prepare("train", args.limit_train)
    val = prepare("val", args.eval_samples)
    lengths = sorted(len(r["input_ids"]) for r in train)
    print(f"Train {len(train)} examples (tokens: median {lengths[len(lengths) // 2]}, max {lengths[-1]}); "
          f"validation {len(val)}")

    model = load_model(args.model, device, dtype if four_bit else weight_dtype, four_bit=four_bit)
    model.config.use_cache = False
    if not args.no_grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora = LoraConfig(
        task_type="CAUSAL_LM", r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules="all-linear", bias="none",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    micro_per_epoch = math.ceil(len(train) / args.batch_size)
    steps_per_epoch = math.ceil(micro_per_epoch / args.grad_accum)
    total_steps = math.ceil(steps_per_epoch * args.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(args.warmup * total_steps)), total_steps)
    # fp16 needs loss scaling so that small gradients do not round to zero (bf16 and fp32 do not).
    scaler = torch.amp.GradScaler(device, enabled=dtype == torch.float16)
    use_amp = dtype != torch.float32
    skipped = 0

    step, best = 0, float("inf")
    if args.resume:
        if not (ckpt / "trainer_state.pt").exists():
            raise SystemExit(f"Nothing to resume: {ckpt} not found.")
        weights = ckpt / "adapter_model.safetensors"
        set_peft_model_state_dict(model, load_file(str(weights)))
        state = torch.load(ckpt / "trainer_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        step, best = state["step"], state["best_val"]
        print(f"Resumed at step {step} of {total_steps} (best validation loss so far {best:.4f})")

    (out / "run_config.json").write_text(json.dumps(
        {**vars(args), "data": str(data_dir), "device": device, "dtype": str(dtype), "four_bit": four_bit,
         "gpu_memory_gb": round(gpu_memory_gb(), 1), "train_examples": len(train),
         "total_steps": total_steps, "effective_batch": args.batch_size * args.grad_accum}, indent=2))
    log = open(out / "train_log.jsonl", "a", encoding="utf-8")

    def save_checkpoint():
        model.save_pretrained(ckpt)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "step": step, "best_val": best}, ckpt / "trainer_state.pt")

    def validate():
        nonlocal best
        v = validation_loss(model, val, args.batch_size, pad_id, device, dtype)
        improved = v < best
        if improved:
            best = v
            model.save_pretrained(out / "adapter-best")
            tokenizer.save_pretrained(out / "adapter-best")
        print(f"  step {step}: validation loss {v:.4f}{'  (best, saved)' if improved else ''}")
        log.write(json.dumps({"step": step, "val_loss": round(v, 5), "best": improved}) + "\n")
        log.flush()
        save_checkpoint()

    model.train()
    start, running, micro = time.time(), 0.0, 0
    done_at_start = step
    epoch = 0
    while step < total_steps:
        order = list(range(len(train)))
        random.Random(args.seed + epoch).shuffle(order)
        for b in range(micro_per_epoch):
            global_micro = epoch * micro_per_epoch + b
            if global_micro < step * args.grad_accum:
                continue  # already trained before --resume
            batch = [train[i] for i in order[b * args.batch_size:(b + 1) * args.batch_size]]
            ids, mask, labels = (t.to(device) for t in collate(batch, pad_id))
            with torch.autocast(device_type=device, dtype=dtype, enabled=use_amp):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            scaler.scale(loss / args.grad_accum).backward()
            running += loss.detach().item()
            micro += 1
            if micro % args.grad_accum:
                continue
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(grad_norm):
                skipped += 1  # fp16 overflow: GradScaler skips this update and lowers the scale
                if skipped in (10, 50):
                    print(f"  warning: {skipped} updates skipped because of fp16 overflow. If the loss "
                          f"stays nan, restart with --precision fp32 (slower).")
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            avg = running / args.grad_accum
            running = 0.0
            elapsed = time.time() - start
            eta = elapsed / (step - done_at_start) * (total_steps - step)
            if step % 10 == 0 or step == 1:
                print(f"step {step}/{total_steps}  loss {avg:.4f}  lr {scheduler.get_last_lr()[0]:.2e}  "
                      f"elapsed {elapsed / 60:.1f} min  ETA {eta / 60:.1f} min")
            log.write(json.dumps({"step": step, "loss": round(avg, 5), "lr": scheduler.get_last_lr()[0]}) + "\n")
            if step % args.eval_every == 0:
                validate()
            if step >= total_steps:
                break
        epoch += 1

    if step % args.eval_every:
        validate()
    log.close()
    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Best validation loss {best:.4f}.")
    print(f"Adapter: {out / 'adapter-best'}")
    print(f"Next: python evaluate.py --model {args.model}{' --quant 4bit' if four_bit else ''}")


if __name__ == "__main__":
    main()
