"""When2Call MCQ (log-likelihood) eval for LFM2.5 with MLX.

Mirrors NVIDIA's lm-eval-harness task: for each item score the 4 candidate responses
(direct / tool_call / request_for_info / cannot_answer) by log-likelihood given the prompt,
in the model's native tool-calling chat format. Reports acc, acc_norm, macro-F1,
tool-hallucination rate (no tools + gold=cannot_answer, predicted tool_call) and confusion matrix.

Usage: python when2call_mcq.py [--model REPO] [--limit N] [--system default|none]
"""
import argparse, json, time
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

DATA = Path(__file__).resolve().parent.parent / "external/when2call/when2call_test_mcq.jsonl"
LABELS = ["direct", "tool_call", "request_for_info", "cannot_answer"]
# NVIDIA's generic system prompt (evaluation/mcq/lm_eval_harness/when2call/utils.py)
NV_SYSTEM = ("You are a helpful AI assistant. \nYou have access to the following tools which you can use to "
             "answer the user's questions.\nOnly use a tool if it directly answers the user's question.\n")


def fmt_value(v):
    return json.dumps(v) if isinstance(v, (str, dict, list)) else repr(v)


def fmt_tool_call(s):
    c = json.loads(s)
    args = c.get("arguments", c.get("parameters", {})) or {}
    inner = ", ".join(f"{k}={fmt_value(v)}" for k, v in args.items())
    return f"<|tool_call_start|>[{c['name']}({inner})]<|tool_call_end|>"


def build(item, tok, system):
    tools = [json.loads(t) for t in item["tools"]] or None
    msgs = ([{"role": "system", "content": NV_SYSTEM}] if system == "default" else []) + \
           [{"role": "user", "content": item["question"]}]
    prompt = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False)
    choices = [fmt_tool_call(item["answers"][k]) if k == "tool_call" else item["answers"][k] for k in LABELS]
    return prompt, choices


def score(model, tok, prompt, choices):
    """Sum log p(choice | prompt) for each choice, one padded batch forward."""
    p_ids = tok.encode(prompt, add_special_tokens=False)
    c_ids = [tok.encode(c, add_special_tokens=False) for c in choices]
    seqs = [p_ids + c for c in c_ids]
    L = max(map(len, seqs))
    pad = tok.pad_token_id or 0
    x = mx.array([s + [pad] * (L - len(s)) for s in seqs])
    logits = model(x[:, :-1]).astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    tgt = mx.take_along_axis(logp, x[:, 1:, None], axis=-1)[..., 0]
    out = []
    for i, c in enumerate(c_ids):
        start = len(p_ids) - 1
        out.append(tgt[i, start:start + len(c)].sum())
    return [v.item() for v in out]


def macro_f1(pairs, k=4):
    f1s = []
    for c in range(k):
        tp = sum(g == c and p == c for g, p in pairs)
        fp = sum(g != c and p == c for g, p in pairs)
        fn = sum(g == c and p != c for g, p in pairs)
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / k  # sklearn macro over labels present; 'direct' is never gold -> see note in report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="LiquidAI/LFM2.5-1.2B-Instruct-MLX-bf16")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--system", default="default", choices=["default", "none"])
    args = ap.parse_args()
    items = [json.loads(l) for l in open(DATA)][: args.limit]
    model, tok = load(args.model)
    out = Path(f"results/when2call_mcq_{args.model.split('/')[-1]}_{args.system}.jsonl")
    out.parent.mkdir(exist_ok=True)

    t0 = time.time()
    rows = []
    with out.open("w") as f:
        for i, it in enumerate(items):
            prompt, choices = build(it, tok, args.system)
            ll = score(model, tok, prompt, choices)
            lln = [l / len(c.encode()) for l, c in zip(ll, choices)]
            gold = LABELS.index(it["correct_answer"])
            r = dict(uuid=it["uuid"], gold=gold, pred=max(range(4), key=ll.__getitem__),
                     pred_norm=max(range(4), key=lln.__getitem__), ll=ll, n_tools=len(it["tools"]))
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(items)}  {time.time() - t0:.0f}s", flush=True)

    pairs = [(r["gold"], r["pred"]) for r in rows]
    present = sorted({g for g, _ in pairs} | {p for _, p in pairs})
    # sklearn f1_score(average='macro') averages over labels present in gold OR pred
    f1s = []
    for c in present:
        tp = sum(g == c and p == c for g, p in pairs); fp = sum(g != c and p == c for g, p in pairs)
        fn = sum(g == c and p != c for g, p in pairs)
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    hall = [r for r in rows if r["gold"] == 3 and r["n_tools"] == 0]
    res = dict(
        model=args.model, system=args.system, n=len(rows),
        acc=sum(g == p for g, p in pairs) / len(rows),
        acc_norm=sum(r["gold"] == r["pred_norm"] for r in rows) / len(rows),
        macro_f1=100 * sum(f1s) / len(f1s),
        tool_hallucination=sum(r["pred"] == 1 for r in hall) / max(1, len(hall)),
        confusion={f"true:{LABELS[g]}": {f"pred:{LABELS[p]}": c for (gg, p), c in Counter(pairs).items() if gg == g}
                   for g in sorted({g for g, _ in pairs})},
        seconds=round(time.time() - t0),
    )
    print(json.dumps(res, indent=1))
    Path(str(out).replace(".jsonl", "_summary.json")).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
