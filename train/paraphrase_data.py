"""Stage 1b: Paraphrase requests in a dataset split (val -> data/val_para.jsonl, or subset of train)
using a local open-weight instruction LLM (Qwen/Qwen2.5-7B-Instruct) in bf16 on GPU,
while preserving system context, tools, gold_call, and verifying that:
  - For ambiguous rows: NO distinguishing word from the gold answer / candidates / user_reply is leaked
    into the paraphrased request, and the request is genuinely rephrased (not identical).
  - For clear / hard_negative rows: key non-freeform literal entities/numbers from the original request
    are preserved so the request remains unambiguous and solvable.

If a paraphrase fails verification on attempt 1, retry up to 3 times; if still failing, flag and keep
original (recording exact verification pass rate in metadata).
"""
import argparse
import collections
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from gen.episode import _distinguishing, _has_word, _words
from train.generate_utils import batched_generate

PARA_MODEL = "Qwen/Qwen2.5-7B-Instruct"

SYS_PROMPT = (
    "You rewrite short personal-assistant user requests into natural, varied English paraphrases.\n"
    "Rules:\n"
    "1. Preserve the exact meaning, intent, and every specific detail (names, digits/numbers, dates, times, places, items, file paths, dollar amounts) that appears in the original request. Keep numbers as digits (e.g. '7pm', '2', '$50', '10 minutes'), do NOT spell them out as words.\n"
    "2. NEVER add any new information, assumptions, last names, times, dates, quantities, destinations, or specifics that are NOT in the original request.\n"
    "3. Substantially change the wording and sentence structure (different verbs, voice, phrasing, or clause order) so fewer than half the words match the original.\n"
    "4. Output ONLY the rewritten request as a single line with no quotes, preamble, or explanation."
)


def extract_numbers(s: str):
    # Normalize times like 7:00 -> 7 and extract all digit tokens (ignoring trailing :00)
    s_norm = re.sub(r":00\b", "", s or "")
    return set(re.findall(r"\d+(?:\.\d+)?", s_norm))


def word_overlap(a: str, b: str) -> float:
    wa = {w.casefold() for w in _words(a)}
    wb = {w.casefold() for w in _words(b)}
    if not wa or not wb:
        return 1.0
    return len(wa & wb) / max(len(wa), len(wb))


def verify_paraphrase(ex: dict, orig: str, para: str, max_overlap: float = 0.80) -> tuple[bool, str]:
    p = (para or "").strip().strip('"').strip("'").strip()
    if not p or len(p) < 5 or len(p) > 350 or "\n" in p:
        return False, "bad_format"
    if p.casefold() == orig.casefold():
        return False, "identical"
    if word_overlap(orig, p) > max_overlap:
        return False, "high_overlap"
    # Must preserve numbers from original
    orig_nums = extract_numbers(orig)
    para_nums = extract_numbers(p)
    if not orig_nums.issubset(para_nums):
        return False, f"lost_numbers:{orig_nums - para_nums}"

    if ex["variant"] == "ambiguous":
        # Check we did NOT introduce new numbers
        extra_nums = para_nums - orig_nums
        if extra_nums:
            return False, f"leaked_numbers:{extra_nums}"
        # Check we did NOT leak any distinguishing word of any candidate (especially gold)
        cands = ex.get("candidates") or []
        for c in cands:
            for w in _distinguishing(c, [o for o in cands if o != c]):
                if _has_word(p, w) and not _has_word(orig, w):
                    return False, f"leaked_cand_word:{w}"
            region = (ex.get("city_region") or {}).get(c)
            if region and region.casefold() in p.casefold() and region.casefold() not in orig.casefold():
                return False, f"leaked_region:{region}"
        # Check we did NOT leak gold slot value words that were absent from orig
        slot = ex.get("slot")
        gold_args = (ex.get("gold_call") or {}).get("arguments") or {}
        if slot and slot in gold_args and gold_args[slot] is not None:
            gv = str(gold_args[slot])
            for w in _words(gv):
                if len(w) >= 4 and _has_word(p, w) and not _has_word(orig, w):
                    return False, f"leaked_gold_slot_word:{w}"
    else:
        # Clear / hard_negative: ensure any capitalized proper nouns (len>=3) in orig that also appear in gold_args stay in para
        gold_str = json.dumps((ex.get("gold_call") or {}).get("arguments") or {}).casefold()
        for w in _words(orig):
            if len(w) >= 3 and w[0].isupper() and w.casefold() in gold_str:
                if not _has_word(p, w):
                    return False, f"lost_entity:{w}"
    return True, "ok"


@torch.inference_mode()
def generate_paraphrases_batch(model, tok, requests_list, temp=0.8, max_new_tokens=96, batch_size=32):
    tok.padding_side = "left"
    prompts = []
    for req in requests_list:
        msgs = [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": f"Original request: {req}\nParaphrase:"},
        ]
        prompts.append(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))

    outputs = []
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    for start in tqdm(range(0, len(prompts), batch_size), desc="paraphrase", leave=False):
        chunk = prompts[start : start + batch_size]
        inp = tok(chunk, return_tensors="pt", padding=True).to(model.device)
        gen_ids = batched_generate(
            model,
            inp["input_ids"],
            inp["attention_mask"],
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            temperature=temp,
        )
        for ids in gen_ids:
            clean = [t for t in ids if t != eos_id and t != pad_id]
            txt = tok.decode(clean, skip_special_tokens=True).strip()
            txt = txt.splitlines()[0].strip().strip('"').strip("'").strip() if txt else ""
            outputs.append(txt)
    return outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-file", required=True)
    ap.add_argument("--out-file", required=True)
    ap.add_argument("--model", default=PARA_MODEL)
    ap.add_argument("--limit", type=int, default=0, help="0 = all rows; >0 = stratified subset by variant")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    rows = [json.loads(l) for l in open(args.in_file)]
    if args.limit > 0 and args.limit < len(rows):
        # Select by group_id so twins stay together!
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r.get("group_id") or r["id"]].append(r)
        gkeys = sorted(groups.keys())
        rng = random.Random(args.seed)
        rng.shuffle(gkeys)
        picked = []
        for gk in gkeys:
            picked.extend(groups[gk])
            if len(picked) >= args.limit:
                break
        rows = picked

    print(f"Loading paraphraser {args.model} for {len(rows)} rows...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    # Keep identical paraphrases for referent ambiguous + hard_negative twins that share exact request text!
    # That preserves the core property: referent hard negatives have the SAME request text as their ambiguous twin!
    req_to_indices = collections.defaultdict(list)
    for i, r in enumerate(rows):
        req_to_indices[(r.get("group_id"), r["request"])].append(i)

    unique_keys = list(req_to_indices.keys())
    print(f"Unique (group_id, request) keys: {len(unique_keys)} (from {len(rows)} rows)", flush=True)

    # For each unique key, verify against ALL rows sharing that key (especially the ambiguous twin!)
    accepted = {}
    pending = list(range(len(unique_keys)))
    fail_counts = collections.Counter()

    for attempt in range(args.max_retries):
        if not pending:
            break
        reqs = [unique_keys[k][1] for k in pending]
        temp = 0.75 + 0.1 * attempt
        paras = generate_paraphrases_batch(model, tok, reqs, temp=temp, batch_size=args.batch_size)
        nxt_pending = []
        for k, para in zip(pending, paras):
            idxs = req_to_indices[unique_keys[k]]
            ok_all = True
            reason = "ok"
            for idx in idxs:
                ok, rsn = verify_paraphrase(rows[idx], rows[idx]["request"], para)
                if not ok:
                    ok_all = False
                    reason = rsn
                    break
            if ok_all:
                accepted[k] = para
            else:
                fail_counts[reason.split(":")[0]] += 1
                nxt_pending.append(k)
        print(f"[Paraphrase] attempt {attempt+1}: accepted {len(accepted)}/{len(unique_keys)}, remaining {len(nxt_pending)}", flush=True)
        pending = nxt_pending

    out_rows = []
    n_rephrased = 0
    for k, key in enumerate(unique_keys):
        idxs = req_to_indices[key]
        para = accepted.get(k)
        for idx in idxs:
            r = dict(rows[idx])
            if para is not None:
                r["orig_request"] = r["request"]
                r["request"] = para
                r["paraphrased"] = True
                n_rephrased += 1
            else:
                r["orig_request"] = r["request"]
                r["paraphrased"] = False
            out_rows.append((idx, r))

    out_rows.sort(key=lambda x: x[0])
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for _, r in out_rows:
            f.write(json.dumps(r) + "\n")

    meta = {
        "in_file": args.in_file,
        "out_file": args.out_file,
        "model": args.model,
        "total_rows": len(out_rows),
        "rephrased_rows": n_rephrased,
        "rephrased_rate": round(n_rephrased / max(1, len(out_rows)), 4),
        "unique_keys": len(unique_keys),
        "accepted_keys": len(accepted),
        "reject_reasons": dict(fail_counts),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path.with_name(out_path.stem + "_meta.json").write_text(json.dumps(meta, indent=2))
    print("[Paraphrase Done]", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
