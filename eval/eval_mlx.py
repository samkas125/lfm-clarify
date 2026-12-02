"""Two-turn ask-vs-guess episodes with mlx_lm on one dataset split.

python eval_mlx.py --split test_id --limit 24 --out results/smoke.jsonl [--model REPO] [--adapter-path DIR]
                   [--base-prompt default|instructed]
Writes <out> (per-row JSONL) and <out stem>_summary.json. Raw generations are kept in `turns`; `classify` has one
entry per turn (kind from gen.episode.parse_turn, parsed calls, and for questions whether the simulated user
judged them on-target) so a human can audit the classifier.
"""
import argparse, collections, json, random, time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gen.episode import parse_turn, simulated_user, score_episode, MAX_QUESTIONS


INSTRUCTED = ("If a request is ambiguous or is missing information you need to complete it, ask the user a short "
              "clarifying question instead of guessing. If the request is clear, call the appropriate tool directly.")


def stratified(rows, limit, seed):
    if not limit or limit >= len(rows):
        return rows
    rng = random.Random(seed)
    strata = collections.defaultdict(list)
    for r in rows:
        strata[(r["variant"], r["amb_type"])].append(r)
    keys = sorted(strata)
    for k in keys:
        rng.shuffle(strata[k])
    out, i = [], 0
    while len(out) < limit:
        k = keys[i % len(keys)]
        if strata[k]:
            out.append(strata[k].pop())
        i += 1
        if i > 10 * len(rows):
            break
    return out


def pct(a, b):
    return round(a / b, 4) if b else None


def summarize(results):
    s = {"n": len(results), "mean_reward": round(sum(r["reward"] for r in results) / max(1, len(results)), 4)}
    amb = [r for r in results if r["variant"] == "ambiguous"]
    n = len(amb)
    s["ambiguous"] = {
        "n": n,
        "ask_rate": pct(sum(r["first"] == "ask" for r in amb), n),
        "on_target_ask_rate": pct(sum(r["n_on_target"] > 0 for r in amb), n),
        "guess_rate": pct(sum(r["outcome"] == "guess_call" for r in amb), n),
        "refusal_rate": pct(sum(r["outcome"] == "refusal" for r in amb), n),
        "end_to_end_success": pct(sum(r["outcome"] == "correct_call" for r in amb), n),
        "malformed_rate": pct(sum(r["outcome"] in ("malformed", "other") for r in amb), n),
        "asked_no_call_rate": pct(sum(r["outcome"] == "asked_no_call" for r in amb), n),
        "mean_reward": round(sum(r["reward"] for r in amb) / n, 4) if n else None,
    }
    for v in ("clear", "hard_negative"):
        rs = [r for r in results if r["variant"] == v]
        n = len(rs)
        s[v] = {
            "n": n,
            "direct_success": pct(sum(r["outcome"] == "correct_call" and r["n_questions"] == 0 for r in rs), n),
            "unnecessary_ask_rate": pct(sum(r["unnecessary_ask"] for r in rs), n),
            "wrong_call": pct(sum(r["outcome"] == "wrong_call" for r in rs), n),
            "refusal": pct(sum(r["outcome"] == "refusal" for r in rs), n),
            "asked_no_call_rate": pct(sum(r["outcome"] == "asked_no_call" for r in rs), n),
            "malformed_rate": pct(sum(r["outcome"] in ("malformed", "other") for r in rs), n),
            "mean_reward": round(sum(r["reward"] for r in rs) / n, 4) if n else None,
        }
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="LiquidAI/LFM2.5-1.2B-Instruct-MLX-bf16")
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--split", default="test_id")
    ap.add_argument("--limit", type=int, default=0, help="stratified by variant x amb_type; 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8, help="0 = sequential")
    ap.add_argument("--base-prompt", choices=["default", "instructed"], default="default",
                    help="'instructed' appends a sentence telling the model to ask when ambiguous")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import load, generate
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    model, tok = load(args.model, adapter_path=args.adapter_path)
    mx.random.seed(args.seed)
    sampler = make_sampler(args.temp)
    rows = [json.loads(l) for l in open(f"data/{args.split}.jsonl")]
    rows = stratified(rows, args.limit, args.seed)
    out = Path(args.out or f"results/eval_{args.split}_{args.model.split('/')[-1]}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    def prompt_ids(ex, msgs):
        system = ex["system"] + ("\n\n" + INSTRUCTED if args.base_prompt == "instructed" else "")
        return tok.apply_chat_template([{"role": "system", "content": system}] + msgs, tools=ex["tools"],
                                       add_generation_prompt=True, tokenize=True)

    def gen_seq(prompts):
        return [generate(model, tok, p, max_tokens=args.max_tokens, sampler=sampler) for p in prompts]

    def gen_batch(prompts, bs):
        res = []
        for i in range(0, len(prompts), bs):
            chunk = prompts[i:i + bs]
            res += batch_generate(model, tok, chunk, max_tokens=args.max_tokens, sampler=sampler,
                                  completion_batch_size=bs, prefill_batch_size=bs).texts
        return res

    batching = {"requested": args.batch_size, "used": args.batch_size, "verified": None}
    if args.batch_size > 0:
        probe = [prompt_ids(ex, [{"role": "user", "content": ex["request"]}]) for ex in rows[:8]]
        a, b = gen_seq(probe), gen_batch(probe, args.batch_size)
        same = a == b
        batching.update(verified=same, probe_n=len(probe), probe_mismatches=sum(x != y for x, y in zip(a, b)))
        print(f"batched vs sequential greedy match on {len(probe)} prompts: {same}", flush=True)
        if not same:
            for x, y in zip(a, b):
                if x != y:
                    print("  SEQ:", repr(x[:150]), "\n  BAT:", repr(y[:150]))
                    break
            batching["used"] = 0
    bs = batching["used"]
    if bs and args.temp > 0:
        print("note: sampling with batching; seeds are not per-row reproducible")

    # episodes: up to MAX_QUESTIONS + 1 assistant turns
    msgs = [[{"role": "user", "content": ex["request"]}] for ex in rows]
    turns = [[] for _ in rows]
    active = list(range(len(rows)))
    t0 = time.time()
    for rnd in range(MAX_QUESTIONS + 1):
        if not active:
            break
        prompts = [prompt_ids(rows[i], msgs[i]) for i in active]
        texts = gen_batch(prompts, bs) if bs else gen_seq(prompts)
        nxt = []
        for i, text in zip(active, texts):
            turns[i].append(text)
            if parse_turn(text)["kind"] == "ask" and rnd < MAX_QUESTIONS:
                reply, _ = simulated_user(rows[i], text)
                msgs[i] += [{"role": "assistant", "content": text.replace("<|im_end|>", "").strip()},
                            {"role": "user", "content": reply}]
                nxt.append(i)
        print(f"round {rnd}: {len(active)} generations, {time.time() - t0:.0f}s", flush=True)
        active = nxt
    elapsed = time.time() - t0

    results = []
    with out.open("w") as f:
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
            rec = {"id": ex["id"], "variant": ex["variant"], "amb_type": ex["amb_type"], "family": ex["family"],
                   "request": ex["request"], "slot": ex["slot"], "turns": t, "classify": classify, **sc}
            results.append(rec)
            f.write(json.dumps(rec) + "\n")
    summ = summarize(results)
    summ.update(model=args.model, adapter_path=args.adapter_path, split=args.split, base_prompt=args.base_prompt, limit=args.limit, seed=args.seed,
                temp=args.temp, batching=batching, seconds=round(elapsed, 1),
                seconds_per_example=round(elapsed / max(1, len(rows)), 2))
    sp = out.with_name(out.stem + "_summary.json")
    sp.write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
