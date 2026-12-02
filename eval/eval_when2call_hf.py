"""When2Call MCQ (log-likelihood) eval for LFM2.5 on CUDA (HF transformers).

Ported from when2call_mcq.py (MLX) and validated against external/when2call/ref_additional_metrics.py.
Scores all 3,652 items (or a seeded shuffle if --limit is given) by log-likelihood of the 4 candidates
(direct, tool_call, request_for_info, cannot_answer) in LFM2.5's native tool-calling chat format.
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from tqdm import tqdm

from eval_hf import load_model_and_tokenizer
from train.prepare_sft import REVISION

DATA = Path(__file__).resolve().parent.parent / "external/when2call/when2call_test_mcq.jsonl"
LABELS = ["direct", "tool_call", "request_for_info", "cannot_answer"]
NV_SYSTEM = (
    "You are a helpful AI assistant. \nYou have access to the following tools which you can use to "
    "answer the user's questions.\nOnly use a tool if it directly answers the user's question.\n"
)


def fmt_value(v):
    return json.dumps(v) if isinstance(v, (str, dict, list)) else repr(v)


def fmt_tool_call(s):
    c = json.loads(s)
    args = c.get("arguments", c.get("parameters", {})) or {}
    inner = ", ".join(f"{k}={fmt_value(v)}" for k, v in args.items())
    return f"<|tool_call_start|>[{c['name']}({inner})]<|tool_call_end|>"


def build(item, tok, system):
    tools = [json.loads(t) for t in item["tools"]] or None
    msgs = ([{"role": "system", "content": NV_SYSTEM}] if system == "default" else []) + [
        {"role": "user", "content": item["question"]}
    ]
    prompt = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)
    choices = [fmt_tool_call(item["answers"][k]) if k == "tool_call" else item["answers"][k] for k in LABELS]
    return prompt, choices


@torch.no_grad()
def score_choices_hf(model, tok, prompt: str, choices: list[str]) -> list[float]:
    """Sum log p(choice | prompt) for each of the 4 choices in one padded batch forward."""
    p_ids = tok.encode(prompt, add_special_tokens=False)
    c_ids = [tok.encode(c, add_special_tokens=False) for c in choices]
    seqs = [p_ids + c for c in c_ids]
    max_len = max(len(s) for s in seqs)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=model.device)
    attn = torch.zeros((len(seqs), max_len), dtype=torch.long, device=model.device)
    for i, s in enumerate(seqs):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=model.device)
        attn[i, : len(s)] = 1

    start = len(p_ids) - 1
    logits = model(
        input_ids=inp[:, :-1].contiguous(),
        attention_mask=attn[:, :-1].contiguous(),
        use_cache=False,
    ).logits[:, start:, :].float()
    logp = torch.log_softmax(logits, dim=-1)
    tgt = logp.gather(-1, inp[:, 1 + start :].contiguous().unsqueeze(-1)).squeeze(-1)

    out = []
    for i, c in enumerate(c_ids):
        if len(c) == 0:
            out.append(0.0)
        else:
            out.append(float(tgt[i, : len(c)].sum().item()))
    return out


def compute_metrics(rows):
    """Compute acc, acc_norm, macro_f1 (matching sklearn/NVIDIA harness), tool_hallucination, confusion."""
    from sklearn.metrics import f1_score, confusion_matrix
    gold = [r["gold"] for r in rows]
    pred = [r["pred"] for r in rows]
    pred_norm = [r["pred_norm"] for r in rows]

    acc = sum(g == p for g, p in zip(gold, pred)) / max(1, len(rows))
    acc_norm = sum(g == p for g, p in zip(gold, pred_norm)) / max(1, len(rows))
    macro_f1 = 100.0 * float(f1_score(gold, pred, average="macro", zero_division=0))

    hall = [r for r in rows if r["gold"] == 3 and r["n_tools"] == 0]
    hall_rate = sum(r["pred"] == 1 for r in hall) / max(1, len(hall))

    cm = confusion_matrix(gold, pred, labels=list(range(len(LABELS))))
    confusion = {
        f"true:{LABELS[g]}": {f"pred:{LABELS[p]}": int(cm[g, p]) for p in range(len(LABELS))}
        for g in range(len(LABELS))
    }
    return {
        "n": len(rows),
        "acc": round(acc, 4),
        "acc_norm": round(acc_norm, 4),
        "macro_f1": round(macro_f1, 2),
        "tool_hallucination": round(hall_rate, 4),
        "n_hall_eligible": len(hall),
        "confusion": confusion,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="LiquidAI/LFM2.5-1.2B-Instruct")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--system", default="default", choices=["default", "none"])
    ap.add_argument("--limit", type=int, default=0, help="0 = all 3,652 items; >0 = seeded shuffle subset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(DATA)]
    if args.limit > 0 and args.limit < len(items):
        rng = random.Random(args.seed)
        rng.shuffle(items)
        items = items[: args.limit]

    model, tok = load_model_and_tokenizer(args.model, args.revision, args.adapter_path)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lm_eval_samples_path = out.with_name(out.stem + "_lmeval_samples.jsonl")

    t0 = time.time()
    rows = []
    with out.open("w") as f, lm_eval_samples_path.open("w") as f_nv:
        for it in tqdm(items, desc="when2call"):
            prompt, choices = build(it, tok, args.system)
            ll = score_choices_hf(model, tok, prompt, choices)
            lln = [l / max(1, len(c.encode())) for l, c in zip(ll, choices)]
            gold = LABELS.index(it["correct_answer"])
            pred = max(range(4), key=ll.__getitem__)
            pred_norm = max(range(4), key=lln.__getitem__)
            r = dict(
                uuid=it["uuid"],
                gold=gold,
                pred=pred,
                pred_norm=pred_norm,
                ll=[round(x, 4) for x in ll],
                n_tools=len(it["tools"]),
            )
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            # Also write NVIDIA ref_additional_metrics.py-compatible row for direct cross-check
            f_nv.write(json.dumps({
                "doc": {"correct_answer": it["correct_answer"], "tools": it["tools"], "answers": it["answers"]},
                "macro_f1": [gold, pred],
            }) + "\n")

    res = compute_metrics(rows)
    res.update(
        model=args.model,
        adapter_path=args.adapter_path,
        system=args.system,
        seconds=round(time.time() - t0, 1),
    )

    # Validate against NVIDIA's ref_additional_metrics.py
    from external.when2call.ref_additional_metrics import calculate_hallucination_rate
    nv_hall = calculate_hallucination_rate(str(lm_eval_samples_path), print_rate=False)
    assert abs(nv_hall - res["tool_hallucination"]) < 1e-3, f"Hallucination mismatch: {nv_hall} vs {res['tool_hallucination']}"
    res["validated_against_nvidia_ref"] = True

    sp = out.with_name(out.stem + "_summary.json")
    sp.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
