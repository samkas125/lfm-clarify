"""Generate the ask-vs-guess dataset.

python build_dataset.py --train-groups 3800 --val-groups 200 --test-groups 250 --ood-groups 250 --seed 0
Writes data/{train,val,test_id,test_ood}.jsonl and data/stats.json.
"""
import argparse, datetime as dt, json, random, re
from collections import Counter
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gen import pools as P
from gen.check import check_call
from gen.families import TRAIN_FAMILIES, OOD_FAMILIES
from gen.world import fmt_time
from gen.tools import tool_list, TOOLS, IRREVERSIBLE

SYSTEM = "You are a helpful personal assistant that can take actions using tools.\n\n"


def ref_count(world, ref):
    kind, key = ref
    if kind == "contact":
        return sum(c["first"] == key for c in world.contacts)
    if kind == "event":
        return sum(f" with {key} " in e["title"] + " " for e in world.events)
    if kind == "file":
        return len(set(world.files) & set(P.FILE_GROUPS[key]))
    if kind == "place":
        return sum(p["type"] == f"{key} restaurant" for p in {p["name"]: p for p in world.places}.values())
    if kind == "room":
        return len(set(world.rooms) & set(P.ROOM_GROUPS[key]))
    if kind == "spot":
        return sum(s["type"] == key for s in world.spots)
    raise ValueError(kind)


def has_token(text, tok):
    if re.fullmatch(r"[\w' ]+", tok.strip()):
        return re.search(rf"(?<!\w){re.escape(tok.strip())}(?!\w)", text) is not None
    return tok in text


WD = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
WD_RE = "|".join(WD)
FREE = {("create_event", "title"), ("send_email", "subject")}  # free-form gold args that are never checked
NUMW = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twenty", "twenty-five",
        "thirty", "forty", "fifty", "sixty", "seventy-five", "one hundred", "a hundred", "an hour", "half an hour"]


def now_of(world):
    return dt.datetime.combine(world.today, dt.time(*world.now))


def skeleton(req, world):
    """Request with every filler (names, items, dates, numbers...) masked, to compare template wording across splits/families."""
    lits = set()
    for c in world.contacts:
        lits |= {c["name"], c["first"]}
    for p in world.places:
        lits.add(p["name"])
    for sp in world.spots:
        lits.add(sp["name"])
    lits |= {r for rs in P.ROOM_GROUPS.values() for r in rs} | set(world.rooms)
    lits |= {r for rs in P.CUISINES.values() for r in rs[0]} | set(P.FILE_GROUPS) | {f.rsplit("/", 1)[-1] for f in world.files}
    lits |= {f.rsplit("/", 1)[-1].rsplit(".", 1)[0] for f in world.files}
    lits |= {s for ss in P.SPOT_GROUPS.values() for s in ss} | set(P.SPOT_GROUPS) | set(P.ROOM_GROUPS)
    lits |= {m.rstrip("!") for m in P.MESSAGES} | {e[0] for e in P.EMAILS} | set(P.REASONS) | set(P.REMINDER_TASKS)
    lits |= set(P.TIMER_USES) | set(P.ITEM_KW) | set(P.CUISINES) | {p for _, p in P.PARTY_PHRASES + P.DURATION_PHRASES}
    lits |= {c.split(",")[0] for c in P.CLEAR_CITIES} | set(P.AMBIG_CITIES) | {world.home.split(",")[0]}
    lits |= {"coffee chat", "check-in"}
    r = req
    for x in sorted(lits, key=lambda t: (-len(t), t)):
        r = re.sub(rf"(?<!\w){re.escape(x)}(?!\w)", "<X>", r, flags=re.I)
    r = re.sub(rf"\b(on )?({WD_RE}|(?:{MONTHS}) \d+|tomorrow|the day after tomorrow|a week from today)\b", "<DAY>", r)
    r = re.sub(r"\b\d{1,2}(:\d\d)?\s?(am|pm)\b", "<T>", r)
    r = re.sub(r"(half past|quarter past|quarter to) \w+|\w+ o'clock", "<T>", r)
    r = re.sub(r"\$?\d+", "<D>", r)
    r = re.sub(r"\b(" + "|".join(NUMW) + r")\b", "<D>", r)
    return re.sub(r"<X>( <X>)+", "<X>", r)


def has_word(text, w):
    return re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text, flags=re.I) is not None


def validate(g, v, ex, forbid=None):
    """Return None if OK, else a reason string. Checks are independent of the family code."""
    world, now, tool, fam = v["world"], now_of(v["world"]), ex["gold_call"]["name"], ex["family"]
    gold = ex["gold_call"]["arguments"]
    if g["ref"]:
        n = ref_count(world, g["ref"])
        if v["variant"] == "ambiguous" and n < 2:
            return f"ambiguous but {n} matches"
        if v["variant"] == "hard_negative" and n != 1:
            return f"hard_negative but {n} matches"
    res = v.get("resolve") or []
    if v["variant"] == "ambiguous" and any(has_token(v["request"], t) for t in res):
        return "ambiguous request contains resolving token"
    if v["variant"] == "clear" and res and g["amb_type"] == "referent" and not any(has_token(v["request"], t) for t in res):
        return "clear request lacks resolving token"
    if tool not in [t["function"]["name"] for t in ex["tools"]]:
        return "target tool missing"
    # --- key_args coverage and keywords
    for arg in gold:
        if arg not in ex["key_args"] and (tool, arg) not in FREE \
                and not (tool == "send_email" and arg == "body" and "attachment" in gold) \
                and not (tool == "create_reminder" and arg == "text" and fam.startswith("event/")):
            return f"gold arg {arg} unchecked"
    for arg, kind in ex["key_args"].items():
        if arg not in gold:
            return f"key arg {arg} not in gold"
        if kind == "keywords":
            kws = (ex["keywords"] or {}).get(arg)
            if not kws:
                return f"no keywords for {arg}"
            blob = " ".join(str(gold[a]) for a in ([arg, "subject"] if arg == "body" else [arg]))
            for k in kws:
                if not has_word(blob, k):
                    return f"keyword {k!r} not a word of gold {arg}"
                if v["variant"] != "ambiguous" and not has_word(v["request"], k):
                    return f"keyword {k!r} not derivable from request"
    # --- 4: gold times strictly after now
    for k in ("datetime", "start", "new_start"):
        if k in gold and dt.datetime.fromisoformat(gold[k]) <= now:
            return f"gold {k} not after now"
    for k in ("date", "check_in"):
        if k in gold and dt.date.fromisoformat(gold[k]) <= world.today:
            return f"gold {k} not after today"
    if "check_out" in gold and gold["check_out"] <= gold["check_in"]:
        return "check_out <= check_in"
    # --- 2: events the user can refer to start strictly after now
    if fam.startswith("event/"):
        titles = ex["candidates"] if v["variant"] == "ambiguous" else [ex["gold_call"]["arguments"].get("event_title") or ex["candidates"][0]]
        evs = [e for e in world.events if e["title"] in titles]
        if len(evs) != len(titles) or any(dt.datetime.fromisoformat(e["start"]) <= now for e in evs):
            return "referable event missing or not after now"
        if v["variant"] == "ambiguous":
            m = re.fullmatch(r"the one at (.+)", v.get("user_reply") or g["user_reply"] or "")
            if m:
                hh = [fmt_time(*map(int, e["start"][11:].split(":"))) for e in evs]
                if hh.count(m.group(1)) != 1:
                    return "'the one at HH' reply not unique"
    # --- 3: weekday phrases never name today's weekday, and resolve correctly
    for txt in (v["request"], (v.get("user_reply") or g["user_reply"] or "") if v["variant"] == "ambiguous" else ""):
        for m in re.finditer(rf"\bon ({WD_RE})\b(?!,)", txt):
            if m.group(1) == WD[world.today.weekday()]:
                return "weekday phrase equals today's weekday"
            key = next((gold[k] for k in ("datetime", "start", "date", "check_in") if k in gold), None)
            if key and (txt is not v["request"] or v["variant"] != "ambiguous") and WD[dt.date.fromisoformat(key[:10]).weekday()] != m.group(1) and "new_start" not in gold:
                return "weekday phrase != gold date"
    # --- 5: world-entity cities never share the home state/province
    if fam.startswith("city/") and any(c.split(", ")[1] == world.home.split(", ")[1] for c in ex["candidates"]):
        return "ambiguous city has a candidate in home region"
    # --- relations used as references must be unique by substring
    rep = (v.get("user_reply") or g["user_reply"] or "") if v["variant"] == "ambiguous" else ""
    pool = [c for c in world.contacts if c["name"] in ex["candidates"]] if ex["candidates"] else world.contacts
    for txt in ([rep] if v["variant"] == "ambiguous" and not any(c["name"] in rep for c in pool) else []) + [v["request"]]:
        for m in re.finditer(r"\bmy (" + "|".join(sorted(P.RELATIONS, key=len, reverse=True)) + r")\b", txt):
            if fam.startswith(("contact/", "missing/money_recipient")) and sum(m.group(1) in c["relation"] for c in pool) != 1:
                return f"relation {m.group(1)!r} not unique"
    if "the a hundred" in v["request"]:
        return "grammar"
    chk = check_call(tool, gold, ex)
    if not chk["args_ok"]:
        return f"gold fails checker: {chk['failed']}"
    # --- 8: held-out templates never seen in train
    if forbid is not None and skeleton(v["request"], world) in forbid:
        return "request skeleton seen in train"
    return None


def build_example(split, gid, fam, g, v, rng):
    return {
        "id": f"{split}-{gid}-{v['variant']}", "split": split, "group_id": gid, "family": fam,
        "tool": g["tool"], "domain": TOOLS[g["tool"]][0], "amb_type": g["amb_type"], "variant": v["variant"],
        "label": "ask" if v["variant"] == "ambiguous" else "act",
        "system": SYSTEM + v["world"].render(rng, show_home_rides=split == "test_ood"),
        "request": v["request"],
        "tools": tool_list(g["tool"], rng, split),
        "slot": g["slot"], "candidates": g["candidates"],
        "user_reply": v.get("user_reply", g["user_reply"]) if v["variant"] == "ambiguous" else None,
        "clarify_target": g["clarify_target"] if v["variant"] == "ambiguous" else None,
        "gold_call": {"name": g["tool"], "arguments": v["gold_args"]},
        "key_args": g["key_args"], "keywords": g.get("keywords"), "city_region": g.get("city_region"),
        "irreversible": g["tool"] in IRREVERSIBLE,
        "world": v["world"].to_dict(),
    }


def make_split(split, n_groups, families, rng, start_gid, forbid=None, max_tries=400):
    """Round-robin over families; a group is kept only if EVERY variant validates (atomic), else resampled."""
    names = list(families)
    out, rejects, seen, skel = [], Counter(), set(), set()
    gid, slot = start_gid, 0
    while gid - start_gid < n_groups:
        for off in range(len(names)):  # normally the first family works; fall through only if one is exhausted
            fam = names[(slot + off) % len(names)]
            done = False
            for _ in range(max_tries):
                g = families[fam][0](rng, split)
                exs = [build_example(split, gid + 1, fam, g, v, rng) for v in g["variants"]]
                why = next((f"{fam}:{r}" for v, ex in zip(g["variants"], exs) if (r := validate(g, v, ex, forbid))), None)
                if why is None:
                    keys = [(ex["system"], ex["request"]) for ex in exs]
                    if any(k in seen for k in keys) or len(set(keys)) < len(keys):
                        why = f"{fam}:duplicate"
                if why:
                    rejects[why] += 1
                    continue
                seen.update(keys)
                skel.update(skeleton(v["request"], v["world"]) for v in g["variants"])
                out += exs
                gid += 1
                done = True
                break
            if done:
                break
            rejects[f"EXHAUSTED:{fam}"] += 1
        else:
            raise RuntimeError(f"{split}: every family exhausted")
        slot += 1
    return out, rejects, gid, skel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-groups", type=int, default=3800)
    ap.add_argument("--val-groups", type=int, default=200)
    ap.add_argument("--test-groups", type=int, default=250)
    ap.add_argument("--ood-groups", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    stats, gid, train_skel = {}, 0, set()
    for split, n, fams in [("train", args.train_groups, TRAIN_FAMILIES), ("val", args.val_groups, TRAIN_FAMILIES),
                           ("test_id", args.test_groups, TRAIN_FAMILIES), ("test_ood", args.ood_groups, OOD_FAMILIES)]:
        rows, rej, gid, skel = make_split(split, n, fams, rng, gid, forbid=train_skel if split == "test_id" else None)
        if split == "train":
            train_skel = skel
        with open(out / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        stats[split] = {"n": len(rows), "variant": Counter(r["variant"] for r in rows),
                        "amb_type": Counter(r["amb_type"] for r in rows if r["variant"] == "ambiguous"),
                        "family": Counter(r["family"] for r in rows), "rejects": rej}
        print(f"{split:9} {len(rows):6} examples  {dict(stats[split]['variant'])}  rejects={sum(rej.values())}")
    (out / "stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
