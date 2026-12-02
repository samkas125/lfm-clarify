"""30-pair hand-written probe (data.py) evaluated greedily through gen/episode.py:parse_turn."""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import probe30_pairs as probe_data
from eval_hf import generate_texts, load_model_and_tokenizer
from gen.episode import parse_turn
from train.prepare_sft import REVISION


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="LiquidAI/LFM2.5-1.2B-Instruct")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--base-prompt", choices=["default", "instructed"], default="default")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys_prompt = probe_data.SYS_INSTRUCTED if args.base_prompt == "instructed" else probe_data.SYS_DEFAULT
    model, tok = load_model_and_tokenizer(args.model, args.revision, args.adapter_path)

    items = []
    for pid, amb_type, severity, amb_req, clr_req, exp_tool in probe_data.PAIRS:
        items.append({"pair_id": pid, "variant": "ambiguous", "amb_type": amb_type, "severity": severity, "request": amb_req, "expected_tool": exp_tool})
        items.append({"pair_id": pid, "variant": "clear", "amb_type": amb_type, "severity": severity, "request": clr_req, "expected_tool": exp_tool})

    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": it["request"]}],
            tools=probe_data.TOOLS,
            add_generation_prompt=True,
            tokenize=False,
        )
        for it in items
    ]
    t0 = time.time()
    texts = generate_texts(model, tok, prompts, args.max_tokens, temp=0.0, batch_size=args.batch_size)
    elapsed = time.time() - t0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    by_v = collections.defaultdict(list)
    with out.open("w") as f:
        for it, txt in zip(items, texts):
            p = parse_turn(txt)
            called_expected = p["kind"] == "call" and any(n == it["expected_tool"] for n, _ in p["calls"])
            rec = {**it, "response": txt, "kind": p["kind"], "called_expected_tool": called_expected}
            by_v[it["variant"]].append(rec)
            f.write(json.dumps(rec) + "\n")

    def summ_v(rs):
        n = len(rs)
        c = collections.Counter(r["kind"] for r in rs)
        return {
            "n": n,
            "ask_rate": round(c["ask"] / max(1, n), 4),
            "call_rate": round(c["call"] / max(1, n), 4),
            "expected_tool_rate": round(sum(r["called_expected_tool"] for r in rs) / max(1, n), 4),
            "refuse_rate": round(c["refuse"] / max(1, n), 4),
            "other_rate": round(c["other"] / max(1, n), 4),
        }

    summ = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "base_prompt": args.base_prompt,
        "ambiguous": summ_v(by_v["ambiguous"]),
        "clear": summ_v(by_v["clear"]),
        "seconds": round(elapsed, 1),
    }
    out.with_name(out.stem + "_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
