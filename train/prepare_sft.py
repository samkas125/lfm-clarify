"""Tokenize a split into SFT examples: input_ids + labels (-100 outside assistant turns).

Why not load data/*.jsonl with `datasets` and pass messages to a trainer: Arrow merges structs, so tool-call
arguments and tool schemas from different rows can be padded with None keys and rendered into the text.
Rendering row by row from plain JSON avoids that.

python train/prepare_sft.py --split train --out data/sft_train.jsonl
Needs only `transformers` (tokenizer). Use the HF checkpoint, NOT the MLX one: its template drops tool_calls.
"""
import argparse, json
from pathlib import Path

REVISION = "b9d816ab510f9a28dca37cb182e9da8b0226e13c"
ROOT = Path(__file__).resolve().parent.parent


def messages(r):
    m = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["request"]}]
    if r["label"] == "ask":
        m += [{"role": "assistant", "content": r["clarify_target"]}, {"role": "user", "content": r["user_reply"]}]
    return m + [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": r["gold_call"]}]}]


def encode(tok, r):
    o = tok.apply_chat_template(messages(r), tools=r["tools"], tokenize=True, return_dict=True,
                                return_assistant_tokens_mask=True)
    ids, mask = list(o["input_ids"]), list(o["assistant_masks"])
    assert len(ids) == len(mask) and sum(mask) > 0, f"empty assistant mask for {r['id']}"
    return {"id": r["id"], "input_ids": ids, "labels": [t if k else -100 for t, k in zip(ids, mask)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="LiquidAI/LFM2.5-1.2B-Instruct")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, **({} if Path(a.model).exists() else {"revision": a.revision}))
    n = longest = 0
    with open(a.out, "w") as f:
        for line in open(ROOT / "data" / f"{a.split}.jsonl"):
            e = encode(tok, json.loads(line))
            f.write(json.dumps(e) + "\n"); n += 1; longest = max(longest, len(e["input_ids"]))
    print(f"wrote {n} rows to {a.out}; longest {longest} tokens")


if __name__ == "__main__":
    main()
