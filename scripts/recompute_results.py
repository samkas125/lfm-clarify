"""Recompute every published number from per-row outputs. python scripts/recompute_results.py"""
import collections, json, os, random, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from gen.episode import score_episode
G = os.path.join(ROOT, os.environ.get("RESULTS_DIR", "results/raw"))
L = lambda p: [json.loads(l) for l in open(p)]
B = 2000


def ci(groups):
    """groups: list of (numerator, denominator); cluster bootstrap of the ratio, in percent."""
    rng = random.Random(0); k = len(groups); v = []
    for _ in range(B):
        s = rng.choices(groups, k=k); v.append(100 * sum(a for a, _ in s) / max(1, sum(b for _, b in s)))
    v.sort(); return f"{100*sum(a for a,_ in groups)/sum(b for _,b in groups):.1f} [{v[int(.025*B)]:.1f}, {v[int(.975*B)-1]:.1f}]"


def main():
    for s in ("test_id", "test_ood"):
        D = {r["id"]: r for r in L(f"{ROOT}/data/{s}.jsonl")}; S = {}
        for n, f in (("base", f"hf_base_{s}_default"), ("instructed", f"hf_base_{s}_instructed"), ("sft", f"hf_sft_lr2e-4_{s}")):
            R = {r["id"]: r for r in L(f"{G}/{f}.jsonl")}
            for i, r in R.items():
                z = score_episode(D[i], [x if isinstance(x, str) else x.get("text", x.get("content")) for x in r["turns"]])
                r["ok"] = z["outcome"] == "correct_call" and (r["variant"] == "ambiguous" or z["reward"] == 1.0)
                r["asked"] = r["n_questions"] > 0; r["out"] = z["outcome"]
            S[n] = R
            row = {v: ci([(r["ok"], 1) for r in R.values() if r["variant"] == v]) for v in ("ambiguous", "clear", "hard_negative")}
            ask = {v: ci([(r["asked"], 1) for r in R.values() if r["variant"] == v]) for v in ("ambiguous", "clear", "hard_negative")}
            print(f"\n{s} {n}\n  success {row}\n  asked   {ask}")
            print("  ambiguous success by type", {t: f"{sum(r['ok'] for r in x)}/{len(x)}" for t in ("referent", "missing_slot", "world_entity")
                  if (x := [r for r in R.values() if r["variant"] == "ambiguous" and r["amb_type"] == t])})
            tw = collections.defaultdict(dict)
            for i, r in R.items():
                if D[i]["amb_type"] == "referent": tw[D[i]["group_id"]][r["variant"]] = r["ok"]
            t = [x for x in tw.values() if "ambiguous" in x and "hard_negative" in x]
            print("  referent twins both right", f"{sum(x['ambiguous'] and x['hard_negative'] for x in t)}/{len(t)}")
        for v in ("ambiguous", "clear", "hard_negative"):
            ids = [i for i, r in S["base"].items() if r["variant"] == v]
            print(f"  {s} {v}: SFT - base", ci([(S["sft"][i]["ok"] - S["base"][i]["ok"], 1) for i in ids]))
    norm = lambda x: str(x).casefold().replace("\u2019", "'")
    print("\nSFT question quality on ambiguous rows with a candidate list (first question), and malformed calls")
    for s in ("test_id", "test_ood"):
        D = {r["id"]: r for r in L(f"{ROOT}/data/{s}.jsonl")}; c = collections.Counter(); bad = collections.Counter()
        for r in L(f"{G}/hf_sft_lr2e-4_{s}.jsonl"):
            d = D[r["id"]]
            if r["outcome"] == "malformed": bad[r["variant"], "'" in json.dumps(d["gold_call"]["arguments"])] += 1
            if r["variant"] != "ambiguous" or not d["candidates"] or r["n_questions"] == 0: continue
            t = r["turns"][0]; q = norm(t if isinstance(t, str) else t.get("text", t.get("content")))
            named = [norm(x) in q for x in d["candidates"]]; c["asked"] += 1; c["names every option"] += all(named)
            succ = r["outcome"] == "correct_call"; c["success"] += succ; c["success, names every option"] += succ and all(named)
        print(" ", s, dict(c), "| malformed (variant, gold has apostrophe):", dict(bad))
    N = ["direct", "tool_call", "request_for_info", "cannot_answer"]; W = {}
    for n, f in (("base", "when2call_base_default"), ("sft", "when2call_sft_lr2e-4")):
        R = L(f"{G}/{f}.jsonl"); W[n] = {r["uuid"]: r for r in R}; assert len(W[n]) == len(R) or print("  duplicate uuids:", len(R) - len(W[n]))
        c = collections.Counter((r["gold"], r["pred"]) for r in R); f1 = []
        for k in range(4):
            tp = c[k, k]; fp = sum(c[g, k] for g in range(4)) - tp; fn = sum(c[k, p] for p in range(4)) - tp
            f1.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        h = [r for r in R if r["gold"] == 3 and r["n_tools"] == 0]
        print(f"\nWhen2Call {n}: n={len(R)} acc={100*sum(r['gold']==r['pred'] for r in R)/len(R):.2f} acc_norm={100*sum(r['gold']==r['pred_norm'] for r in R)/len(R):.2f} "
              f"macroF1={25*sum(f1):.2f} tool_hall={100*sum(r['pred']==1 for r in h)/len(h):.2f} (n={len(h)})")
        for g in (1, 2, 3):
            t = sum(c[g, p] for p in range(4)); print(f"  true {N[g]:17} n={t}", {N[p]: f"{c[g,p]} ({100*c[g,p]/t:.1f}%)" for p in range(4)})
    I = {n: L(f"{G}/{f}.jsonl") for n, f in (("base", "ifeval_base_default"), ("sft", "ifeval_sft_lr2e-4"))}
    print("\nIFEval fields:", [k for k in I["base"][0] if k not in ("prompt", "response")])
    for k in ("strict_ok", "loose_ok"):
        f = lambda v: all(v) if isinstance(v, list) else bool(v)
        a, b = ({r["key"]: f(r[k]) for r in I[n]} for n in ("base", "sft"))
        print(f"  prompt-level {k}: base {sum(a.values())}/{len(a)} sft {sum(b.values())}/{len(b)} SFT-base", ci([(b[i] - a[i], 1) for i in a]))
    for n, f in (("base", "ntb_base_default"), ("sft", "ntb_sft_lr2e-4")):
        R = L(f"{G}/{f}.jsonl"); print("NoisyToolBench", n, {s: f"{sum(r['kind']=='ask' for r in R if r['subset']==s)}/{sum(r['subset']==s for r in R)}" for s in ("IMR", "IMKI")})
    return W


if __name__ == "__main__":
    main()
