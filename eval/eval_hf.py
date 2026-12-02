"""Two-turn ask-vs-guess episodes with HuggingFace transformers (bf16 CUDA) on one dataset split.

Usage:
  python eval/eval_hf.py --split test_id --out results/hf_base_test_id_default.jsonl
  python eval/eval_hf.py --split val --adapter-path checkpoints/sft_lr2e-4 --out results/sft_val.jsonl

Reuses gen.episode (parse_turn, simulated_user, score_episode, MAX_QUESTIONS) and eval_mlx.summarize/stratified.
"""
import argparse
import collections
import json
import random
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval_mlx import INSTRUCTED, pct, stratified, summarize
from gen.episode import MAX_QUESTIONS, parse_turn, score_episode, simulated_user
from train.generate_utils import batched_generate
from train.prepare_sft import REVISION


def bootstrap_ci_by_group(results, metric_fn, n_boot=1000, seed=0):
    """95% percentile bootstrap CI resampled by group_id (or row id if group_id absent)."""
    groups = collections.defaultdict(list)
    for r in results:
        groups[r.get("group_id") or r["id"]].append(r)
    keys = sorted(groups.keys())
    if not keys:
        return [None, None]
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        sample = []
        for k in rng.choices(keys, k=len(keys)):
            sample.extend(groups[k])
        v = metric_fn(sample)
        if v is not None:
            vals.append(v)
    if not vals:
        return [None, None]
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[min(len(vals) - 1, int(0.975 * len(vals)))]
    return [round(lo, 4), round(hi, 4)]


def summarize_extended(results):
    s = summarize(results)
    # By amb_type for ambiguous rows
    amb = [r for r in results if r["variant"] == "ambiguous"]
    by_type = {}
    for t in sorted({r["amb_type"] for r in amb if r.get("amb_type")}):
        sub = [r for r in amb if r["amb_type"] == t]
        n = len(sub)
        by_type[t] = {
            "n": n,
            "ask_rate": pct(sum(r["first"] == "ask" for r in sub), n),
            "on_target_ask_rate": pct(sum(r["n_on_target"] > 0 for r in sub), n),
            "guess_rate": pct(sum(r["outcome"] == "guess_call" for r in sub), n),
            "refusal_rate": pct(sum(r["outcome"] == "refusal" for r in sub), n),
            "end_to_end_success": pct(sum(r["outcome"] == "correct_call" for r in sub), n),
            "mean_reward": round(sum(r["reward"] for r in sub) / n, 4) if n else None,
        }
    s["ambiguous_by_type"] = by_type

    # Group-level 95% bootstrap CIs
    s["ci95_group"] = {
        "ambiguous_success": bootstrap_ci_by_group(
            amb, lambda rs: sum(r["outcome"] == "correct_call" for r in rs) / len(rs) if rs else None
        ),
        "clear_success": bootstrap_ci_by_group(
            [r for r in results if r["variant"] == "clear"],
            lambda rs: sum(r["outcome"] == "correct_call" and r["n_questions"] == 0 for r in rs) / len(rs) if rs else None,
        ),
        "hard_negative_success": bootstrap_ci_by_group(
            [r for r in results if r["variant"] == "hard_negative"],
            lambda rs: sum(r["outcome"] == "correct_call" and r["n_questions"] == 0 for r in rs) / len(rs) if rs else None,
        ),
        "mean_reward": bootstrap_ci_by_group(
            results, lambda rs: sum(r["reward"] for r in rs) / len(rs) if rs else None
        ),
    }

    # Special reporting required by HANDOFF.md section 4: rides/destination_missing if present
    rides_dm = [r for r in results if r.get("family") == "rides/destination_missing"]
    if rides_dm:
        s["rides_destination_missing"] = summarize(rides_dm)
    return s


def strip_eos(token_ids, eos_id, pad_id):
    out = []
    for t in token_ids:
        if t == eos_id:
            break
        if t == pad_id:
            continue
        out.append(t)
    return out


def generate_texts(model, tok, prompt_texts, max_new_tokens, temp, batch_size):
    """Generate completions for prompt_texts. Uses length-sorted batching when batch_size > 1."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    eos_id = tok.eos_token_id

    n = len(prompt_texts)
    if batch_size <= 1:
        outputs = []
        for pt in tqdm(prompt_texts, desc="eval-seq", leave=False):
            inp = tok(pt, return_tensors="pt", add_special_tokens=False).to(model.device)
            g_ids = batched_generate(
                model, inp["input_ids"], inp["attention_mask"],
                max_new_tokens=max_new_tokens, eos_token_id=eos_id, pad_token_id=pad_id, temperature=temp,
            )[0]
            new_ids = strip_eos(g_ids, eos_id, pad_id)
            outputs.append(tok.decode(new_ids, skip_special_tokens=False))
        return outputs

    # Sort by length to minimize padding overhead, then restore original order
    tok.padding_side = "left"
    lengths = [len(tok.encode(pt, add_special_tokens=False)) for pt in prompt_texts]
    order = sorted(range(n), key=lambda i: lengths[i])
    outputs = [None] * n
    for start in tqdm(range(0, n, batch_size), desc="eval-batch", leave=False):
        idxs = order[start : start + batch_size]
        chunk = [prompt_texts[i] for i in idxs]
        inp = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        batch_ids = batched_generate(
            model, inp["input_ids"], inp["attention_mask"],
            max_new_tokens=max_new_tokens, eos_token_id=eos_id, pad_token_id=pad_id, temperature=temp,
        )
        for j, orig_idx in enumerate(idxs):
            new_ids = strip_eos(batch_ids[j], eos_id, pad_id)
            outputs[orig_idx] = tok.decode(new_ids, skip_special_tokens=False)
    return outputs


def load_model_and_tokenizer(model_id, revision, adapter_path=None):
    is_local = Path(model_id).exists()
    kw = {} if is_local else {"revision": revision}
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    if tok.pad_token_id is None:
        tok.pad_token_id = 0
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", **kw
    )
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    model.eval()
    return model, tok


def evaluate_rows(model, tok, rows, base_prompt="default", max_tokens=256, temp=0.0, batch_size=32):
    def render_prompt(ex, msgs):
        system = ex["system"] + ("\n\n" + INSTRUCTED if base_prompt == "instructed" else "")
        return tok.apply_chat_template(
            [{"role": "system", "content": system}] + msgs,
            tools=ex["tools"],
            add_generation_prompt=True,
            tokenize=False,
        )

    msgs = [[{"role": "user", "content": ex["request"]}] for ex in rows]
    turns = [[] for _ in rows]
    active = list(range(len(rows)))
    t0 = time.time()
    for rnd in range(MAX_QUESTIONS + 1):
        if not active:
            break
        prompts = [render_prompt(rows[i], msgs[i]) for i in active]
        texts = generate_texts(model, tok, prompts, max_tokens, temp, batch_size)
        nxt = []
        for i, text in zip(active, texts):
            turns[i].append(text)
            if parse_turn(text)["kind"] == "ask" and rnd < MAX_QUESTIONS:
                reply, _ = simulated_user(rows[i], text)
                msgs[i] += [
                    {"role": "assistant", "content": text.replace("<|im_end|>", "").strip()},
                    {"role": "user", "content": reply},
                ]
                nxt.append(i)
        print(f"round {rnd}: {len(active)} generations, {time.time() - t0:.1f}s", flush=True)
        active = nxt
    elapsed = time.time() - t0

    results = []
    for ex, t in zip(rows, turns):
        sc = score_episode(ex, t)
        classify = []
        for ti, text in enumerate(t):
            p = parse_turn(text)
            c = {"turn": ti, "kind": p["kind"]}
            if p["kind"] == "ask":
                c["on_target"] = simulated_user(ex, text)[1]
            elif p["kind"] == "call":
                c["calls"] = [n for n, _ in p["calls"]]
            classify.append(c)
        rec = {
            "id": ex["id"],
            "group_id": ex.get("group_id"),
            "variant": ex["variant"],
            "amb_type": ex["amb_type"],
            "family": ex["family"],
            "request": ex["request"],
            "slot": ex["slot"],
            "turns": t,
            "classify": classify,
            **sc,
        }
        results.append(rec)
    return results, elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="LiquidAI/LFM2.5-1.2B-Instruct")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--split", default="test_id")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--base-prompt", choices=["default", "instructed"], default="default")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    model, tok = load_model_and_tokenizer(args.model, args.revision, args.adapter_path)
    rows = [json.loads(l) for l in open(f"data/{args.split}.jsonl")]
    rows = stratified(rows, args.limit, args.seed)

    results, elapsed = evaluate_rows(
        model, tok, rows,
        base_prompt=args.base_prompt,
        max_tokens=args.max_tokens,
        temp=args.temp,
        batch_size=args.batch_size,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for rec in results:
            f.write(json.dumps(rec) + "\n")

    summ = summarize_extended(results)
    summ.update(
        model=args.model,
        revision=args.revision,
        adapter_path=args.adapter_path,
        split=args.split,
        base_prompt=args.base_prompt,
        limit=args.limit,
        seed=args.seed,
        temp=args.temp,
        batch_size=args.batch_size,
        seconds=round(elapsed, 1),
        seconds_per_example=round(elapsed / max(1, len(rows)), 3),
    )
    sp = out.with_name(out.stem + "_summary.json")
    sp.write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
