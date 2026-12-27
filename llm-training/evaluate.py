"""Evaluate the fine-tuned model on the test and challenge splits and compare with the baseline.

    python evaluate.py                                   # fine-tuned Qwen3-1.7B (outputs/Qwen3-1.7B/adapter-best)
    python evaluate.py --base-only                       # same model WITHOUT fine-tuning (zero-shot)
    python evaluate.py --model Qwen/Qwen3-4B             # the 4B run
    python evaluate.py --limit 200                       # quicker: first 200 requests of each split
On a GPU under 12 GB (RTX 3050) the model is loaded in 4 bits automatically, as in training.

For every requested field the model's decision is compared with the dataset label.
A field the model leaves out, or an answer that is not valid JSON, counts as wrong.

Writes outputs/<model>/eval[-base]/: predictions_<split>.jsonl and results.json.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from common import (DECISIONS, HERE, default_data_dir, field_decisions, gpu_memory_gb, load_model, load_split,
                    has_real_bf16, parse_answer, pick_device, prompt_only, short_name, stop_token_ids, want_4bit)


def parse_args():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", default="Qwen/Qwen3-1.7B")
    a.add_argument("--adapter", default=None, help="default: outputs/<model>/adapter-best")
    a.add_argument("--base-only", action="store_true", help="evaluate the model without the adapter")
    a.add_argument("--data", default=None)
    a.add_argument("--splits", nargs="+", default=["test", "challenge"])
    a.add_argument("--limit", type=int, default=None, help="first N requests per split")
    a.add_argument("--batch-size", type=int, default=None, help="default: 16; 8 on a T4; 4 on a small GPU")
    a.add_argument("--quant", choices=["auto", "4bit", "none"], default="auto")
    a.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                   help="auto: bf16 on RTX 30xx/A4000 and newer, fp32 on a T4 (safe for generation)")
    a.add_argument("--max-new-tokens", type=int, default=1024)
    a.add_argument("--out", default=None)
    a.add_argument("--cpu", action="store_true")
    return a.parse_args()


def score(pairs, answers):
    """pairs: (gold, predicted) decision per field. answers: (gold dict, predicted dict or None)."""
    labels = DECISIONS
    per_class = {}
    for c in labels:
        tp = sum(g == c and p == c for g, p in pairs)
        fp = sum(g != c and p == c for g, p in pairs)
        fn = sum(g == c and p != c for g, p in pairs)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                        "support": tp + fn}
    n = len(pairs)
    valid = [p for _, p in answers if p is not None]
    nr_exact = sum(p is not None and set(p.get("not_required") or []) == set(g.get("not_required") or [])
                   for g, p in answers)
    period_ok = sum(p is not None and isinstance(p.get("period"), dict)
                    and bool(p["period"].get("too_long")) == bool(g["period"]["too_long"]) for g, p in answers)
    return {
        "requests": len(answers),
        "fields": n,
        "accuracy": round(sum(g == p for g, p in pairs) / n, 4) if n else 0.0,
        "macro_f1": round(sum(per_class[c]["f1"] for c in labels) / len(labels), 4),
        "excessive_recall": per_class["excessive"]["recall"],
        "excessive_precision": per_class["excessive"]["precision"],
        "per_class": per_class,
        "valid_json_rate": round(len(valid) / len(answers), 4) if answers else 0.0,
        "fields_missing": sum(p == "missing" for _, p in pairs),
        "not_required_list_exact_match": round(nr_exact / len(answers), 4) if answers else 0.0,
        "period_too_long_accuracy": round(period_ok / len(answers), 4) if answers else 0.0,
    }


def main():
    args = parse_args()
    from transformers import AutoTokenizer

    # Generation on a T4 runs in fp32: fp16 can overflow in Qwen's activations, and fp32 is fast enough here.
    device, dtype, weight_dtype = pick_device(args.cpu, "fp32" if args.precision == "auto" and not
                                              has_real_bf16() else args.precision)
    four_bit = want_4bit(args.quant)
    if args.batch_size is None:
        args.batch_size = (4 if four_bit or 0 < gpu_memory_gb() < 12
                           else 8 if weight_dtype == torch.float32 and device == "cuda" else 16)
    data_dir = Path(args.data) if args.data else default_data_dir()
    run_dir = HERE / "outputs" / short_name(args.model)
    adapter = None if args.base_only else Path(args.adapter) if args.adapter else run_dir / "adapter-best"
    out = Path(args.out) if args.out else run_dir / ("eval-base" if args.base_only else "eval")
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(adapter if adapter and (adapter / "tokenizer_config.json").exists()
                                              else args.model)
    tokenizer.padding_side = "left"  # generation needs left padding
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_model(args.model, device, dtype if four_bit else weight_dtype, four_bit=four_bit)
    if adapter:
        if not adapter.exists():
            raise SystemExit(f"Adapter not found: {adapter}. Train first, or pass --adapter / --base-only.")
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
        if not four_bit:
            model = model.merge_and_unload()  # faster; a 4-bit model keeps the adapter separate
    model.eval()
    stops = stop_token_ids(tokenizer, model)
    print(f"Evaluating {args.model} {'(no fine-tuning)' if args.base_only else f'+ {adapter}'} on {device}"
          f"{' in 4 bits' if four_bit else ''}, batch {args.batch_size}")

    results = {"model": args.model, "adapter": str(adapter) if adapter else None, "four_bit": four_bit,
               "limit": args.limit, "splits": {}}
    for split in args.splits:
        rows = load_split(data_dir, split, args.limit)
        start = time.time()
        pairs, answers, preds_file = [], [], open(out / f"predictions_{split}.jsonl", "w", encoding="utf-8")
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            enc = tokenizer([prompt_only(tokenizer, m) for m in batch], return_tensors="pt", padding=True,
                            add_special_tokens=False).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     eos_token_id=stops, pad_token_id=tokenizer.pad_token_id)
            texts = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for messages, text in zip(batch, texts):
                gold = json.loads(messages[-1]["content"])
                pred = parse_answer(text)
                g, p = field_decisions(gold), field_decisions(pred)
                for f, decision in g.items():
                    pairs.append((decision, p.get(f, "missing")))
                answers.append((gold, pred))
                preds_file.write(json.dumps({"request": messages[1]["content"], "gold": gold,
                                             "output": text, "valid_json": pred is not None}) + "\n")
            done = min(i + args.batch_size, len(rows))
            rate = (time.time() - start) / done
            print(f"  {split}: {done}/{len(rows)}  ({rate:.1f} s per request, "
                  f"ETA {rate * (len(rows) - done) / 60:.1f} min)")
        preds_file.close()
        r = score(pairs, answers)
        r["seconds_per_request"] = round((time.time() - start) / max(1, len(rows)), 2)
        results["splits"][split] = r

    baseline_file = data_dir / "baseline_metrics.json"
    if not baseline_file.exists():
        baseline_file = HERE.parent / "ai-service" / "model" / "metrics.json"
    baseline = json.loads(baseline_file.read_text())["tfidf_logreg"] if baseline_file.exists() else {}
    results["baseline_tfidf_full_split"] = {s: {k: baseline[s].get(k) for k in ("accuracy", "macro_f1", "excessive_recall")}
                                            for s in args.splits if s in baseline}
    (out / "results.json").write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 78)
    print(f"{'split':<11}{'model':<30}{'accuracy':>10}{'macro-F1':>10}{'excess. recall':>16}")
    for split, r in results["splits"].items():
        name = short_name(args.model) + (" zero-shot" if args.base_only else " + LoRA")
        print(f"{split:<11}{name:<30}{r['accuracy']:>10.3f}{r['macro_f1']:>10.3f}{r['excessive_recall']:>16.3f}")
        b = results["baseline_tfidf_full_split"].get(split)
        if b:
            print(f"{'':<11}{'TF-IDF baseline':<30}{b['accuracy']:>10.3f}{b['macro_f1']:>10.3f}"
                  f"{b['excessive_recall']:>16.3f}")
        print(f"{'':<11}valid JSON {r['valid_json_rate']:.1%}, fields missing {r['fields_missing']}, "
              f"not-required list exact {r['not_required_list_exact_match']:.1%}, "
              f"period check {r['period_too_long_accuracy']:.1%}")
    if args.limit:
        print(f"\nNote: only the first {args.limit} requests per split; the baseline row uses the full split.")
    print(f"Saved {out / 'results.json'}")


if __name__ == "__main__":
    main()
