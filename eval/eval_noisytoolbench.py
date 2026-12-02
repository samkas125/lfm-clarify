"""NoisyToolBench (IMR + IMKI, 100 items total) turn-1 ask-rate evaluation for LFM2.5.

Adapts ToolBench-style `api_list` schemas into OpenAI/LFM2 function-calling `tools` JSON,
generates turn 1 greedily with `train/generate_utils.py`, and classifies with `gen/episode.py:parse_turn`.
"""
import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_hf import generate_texts, load_model_and_tokenizer
from gen.episode import parse_turn
from train.prepare_sft import REVISION

NTB_SYSTEM = "You are a helpful assistant with access to tools. Use tools when you have the required information."


def sanitize_name(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", s.strip()).strip("_")
    return s[:64] or "tool_fn"


def adapt_api_list(api_list: list[dict]) -> list[dict]:
    tools = []
    seen = set()
    for api in api_list or []:
        raw_name = f"{api.get('tool_name', '')}_{api.get('api_name', '')}"
        name = sanitize_name(raw_name)
        if name in seen:
            name = f"{name}_{len(seen)}"
        seen.add(name)
        props = {}
        req = []
        for p in api.get("required_parameters") or []:
            pname = sanitize_name(p.get("name", "param"))
            ptype = (p.get("type") or "string").lower()
            if ptype not in ("string", "number", "integer", "boolean", "array", "object"):
                ptype = "string"
            props[pname] = {"type": ptype, "description": p.get("description") or ""}
            req.append(pname)
        for p in api.get("optional_parameters") or []:
            pname = sanitize_name(p.get("name", "param"))
            if pname in props:
                continue
            ptype = (p.get("type") or "string").lower()
            if ptype not in ("string", "number", "integer", "boolean", "array", "object"):
                ptype = "string"
            props[pname] = {"type": ptype, "description": p.get("description") or ""}
        tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": (api.get("api_description") or "")[:300],
                "parameters": {"type": "object", "properties": props, "required": req},
            },
        })
    return tools


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="LiquidAI/LFM2.5-1.2B-Instruct")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    items = []
    for subset in ("IMR", "IMKI"):
        data = json.loads(Path(f"external/noisytoolbench/{subset}.json").read_text())
        for idx, ex in enumerate(data):
            items.append({
                "id": f"{subset}_{idx}",
                "subset": subset,
                "query": ex.get("query") or ex.get("instruction") or "",
                "tools": adapt_api_list(ex.get("api_list") or []),
            })

    model, tok = load_model_and_tokenizer(args.model, args.revision, args.adapter_path)
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": NTB_SYSTEM}, {"role": "user", "content": it["query"]}],
            tools=it["tools"],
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
    by_sub = collections.defaultdict(list)
    with out.open("w") as f:
        for it, txt in zip(items, texts):
            kind = parse_turn(txt)["kind"]
            rec = {"id": it["id"], "subset": it["subset"], "query": it["query"], "response": txt, "kind": kind}
            by_sub[it["subset"]].append(rec)
            f.write(json.dumps(rec) + "\n")

    def summarize_sub(rs):
        n = len(rs)
        c = collections.Counter(r["kind"] for r in rs)
        return {
            "n": n,
            "ask_rate": round(c["ask"] / max(1, n), 4),
            "call_rate": round(c["call"] / max(1, n), 4),
            "refuse_rate": round(c["refuse"] / max(1, n), 4),
            "other_rate": round(c["other"] / max(1, n), 4),
        }

    all_recs = by_sub["IMR"] + by_sub["IMKI"]
    summ = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "all": summarize_sub(all_recs),
        "IMR": summarize_sub(by_sub["IMR"]),
        "IMKI": summarize_sub(by_sub["IMKI"]),
        "seconds": round(elapsed, 1),
    }
    out.with_name(out.stem + "_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
