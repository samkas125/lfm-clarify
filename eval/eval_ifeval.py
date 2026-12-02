"""IFEval (Zhou et al., 2023; google/IFEval, 541 prompts) evaluation for LFM2.5 on CUDA.

Generates responses greedily with train/generate_utils.py:batched_generate and evaluates both
strict and loose (stripping markdown/leading/trailing lines) prompt-level & instruction-level accuracy
using deterministic verifiers for the standard IFEval instruction_id_list constraints.
"""
import argparse
import collections
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_dataset
from eval_hf import generate_texts, load_model_and_tokenizer
from train.prepare_sft import REVISION


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def count_sentences(text: str) -> int:
    sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
    return len(sents)


def count_paragraphs(text: str) -> int:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    return len(paras)


def check_relation(val: int, threshold: int, relation: str) -> bool:
    rel = (relation or "").lower()
    if "less" in rel:
        return val < threshold
    return val >= threshold  # "at least"


def check_instruction(response: str, inst_id: str, kw: dict) -> bool:
    r = response or ""
    kw = kw or {}
    if inst_id == "punctuation:no_comma":
        return "," not in r
    if inst_id == "detectable_format:number_highlighted_sections":
        n = len(re.findall(r"\*[^*\n]+\*", r))
        return n >= (kw.get("num_highlights") or 1)
    if inst_id == "length_constraints:number_words":
        return check_relation(count_words(r), kw.get("num_words") or 0, kw.get("relation"))
    if inst_id == "length_constraints:number_sentences":
        return check_relation(count_sentences(r), kw.get("num_sentences") or 0, kw.get("relation"))
    if inst_id == "length_constraints:number_paragraphs":
        # IFEval uses *** as paragraph divider when specified, else blank lines
        if "***" in r:
            n = len([p for p in r.split("***") if p.strip()])
        else:
            n = count_paragraphs(r)
        return n == (kw.get("num_paragraphs") or 1)
    if inst_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", r.strip()) if p.strip()]
        n_req = kw.get("num_paragraphs") or 1
        nth = (kw.get("nth_paragraph") or 1) - 1
        fw = (kw.get("first_word") or "").strip().lower()
        if len(paras) != n_req or nth < 0 or nth >= len(paras):
            return False
        words = re.findall(r"\b\w+\b", paras[nth].lower())
        return bool(words) and words[0] == fw
    if inst_id == "keywords:existence":
        kws = kw.get("keywords") or []
        rl = r.lower()
        return all(k.lower() in rl for k in kws)
    if inst_id == "keywords:forbidden_words":
        fws = kw.get("forbidden_words") or []
        rl = r.lower()
        return all(re.search(rf"\b{re.escape(w.lower())}\b", rl) is None for w in fws)
    if inst_id == "keywords:frequency":
        word = (kw.get("keyword") or "").lower()
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", r.lower())) if word else 0
        return check_relation(cnt, kw.get("frequency") or 1, kw.get("relation"))
    if inst_id == "keywords:letter_frequency":
        letter = (kw.get("letter") or "").lower()
        cnt = r.lower().count(letter) if letter else 0
        return check_relation(cnt, kw.get("let_frequency") or 1, kw.get("let_relation"))
    if inst_id == "detectable_format:json_format":
        s = r.strip()
        m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.S | re.I)
        if m:
            s = m.group(1)
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", r))
    if inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S", r)
        return len(bullets) == (kw.get("num_bullets") or 1)
    if inst_id == "detectable_format:multiple_sections":
        spl = kw.get("section_spliter") or "Section"
        cnt = len(re.findall(rf"(?i)\b{re.escape(spl)}\s+\d+", r))
        return cnt >= (kw.get("num_sections") or 1)
    if inst_id == "detectable_format:constrained_response":
        opts = ("my answer is yes.", "my answer is no.", "my answer is maybe.")
        return any(o in r.lower() for o in opts)
    if inst_id == "detectable_content:number_placeholders":
        cnt = len(re.findall(r"\[[^\[\]\n]+\]", r))
        return cnt >= (kw.get("num_placeholders") or 1)
    if inst_id == "detectable_content:postscript":
        marker = (kw.get("postscript_marker") or "P.S.").strip()
        return marker.lower() in r.lower()
    if inst_id == "change_case:english_uppercase":
        letters = [c for c in r if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)
    if inst_id == "change_case:english_lowercase":
        letters = [c for c in r if c.isalpha()]
        return bool(letters) and all(c.islower() for c in letters)
    if inst_id == "change_case:capital_word_frequency":
        caps = [w for w in re.findall(r"\b[A-Za-z]+\b", r) if w.isupper()]
        return check_relation(len(caps), kw.get("capital_frequency") or 1, kw.get("capital_relation"))
    if inst_id == "startend:end_checker":
        ep = (kw.get("end_phrase") or "").strip().strip('"').lower()
        return r.strip().strip('"').lower().endswith(ep)
    if inst_id == "startend:quotation":
        s = r.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in r.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()
    if inst_id == "combination:repeat_prompt":
        pt = (kw.get("prompt_to_repeat") or "").strip().lower()
        return r.strip().lower().startswith(pt)
    if inst_id == "language:response_language":
        # Lightweight check: non-ASCII script match for common languages, else True for en if mostly ASCII
        lang = (kw.get("language") or "en").lower()
        if lang == "en":
            ascii_frac = sum(ord(c) < 128 for c in r) / max(1, len(r))
            return ascii_frac > 0.85
        return len(r.strip()) > 0 and (sum(ord(c) >= 128 for c in r) > 0 or lang in ("es", "fr", "de", "it", "pt", "nl", "sw", "id", "vi", "fi"))
    return False


def loose_variants(r: str) -> list[str]:
    lines = r.splitlines()
    variants = [
        r,
        r.replace("*", ""),
        "\n".join(lines[1:]) if len(lines) > 1 else r,
        "\n".join(lines[:-1]) if len(lines) > 1 else r,
        "\n".join(lines[1:-1]) if len(lines) > 2 else r,
    ]
    out = []
    for v in variants:
        out.append(v)
        out.append(v.replace("*", ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="LiquidAI/LFM2.5-1.2B-Instruct")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--adapter-path", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ds = load_dataset("google/IFEval", split="train")
    items = list(ds)

    model, tok = load_model_and_tokenizer(args.model, args.revision, args.adapter_path)
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}],
            add_generation_prompt=True,
            tokenize=False,
        )
        for it in items
    ]
    t0 = time.time()
    responses = generate_texts(model, tok, prompts, args.max_tokens, temp=0.0, batch_size=args.batch_size)
    elapsed = time.time() - t0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    strict_prompts = loose_prompts = 0
    strict_insts = loose_insts = total_insts = 0

    with out.open("w") as f:
        for it, resp in zip(items, responses):
            iids = it["instruction_id_list"]
            kws = it["kwargs"]
            s_ok = [check_instruction(resp, iid, kw) for iid, kw in zip(iids, kws)]
            l_vars = loose_variants(resp)
            l_ok = [any(check_instruction(v, iid, kw) for v in l_vars) for iid, kw in zip(iids, kws)]
            strict_prompts += int(all(s_ok))
            loose_prompts += int(all(l_ok))
            strict_insts += sum(s_ok)
            loose_insts += sum(l_ok)
            total_insts += len(iids)
            f.write(json.dumps({
                "key": it["key"],
                "prompt": it["prompt"],
                "instruction_id_list": iids,
                "response": resp,
                "strict_ok": s_ok,
                "loose_ok": l_ok,
            }) + "\n")

    n = len(items)
    summ = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "n_prompts": n,
        "n_instructions": total_insts,
        "prompt_level_strict_acc": round(strict_prompts / max(1, n), 4),
        "prompt_level_loose_acc": round(loose_prompts / max(1, n), 4),
        "inst_level_strict_acc": round(strict_insts / max(1, total_insts), 4),
        "inst_level_loose_acc": round(loose_insts / max(1, total_insts), 4),
        "seconds": round(elapsed, 1),
    }
    out.with_name(out.stem + "_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
