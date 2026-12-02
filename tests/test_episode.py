"""Plain-assert tests for gen/episode.py. Run: python tests/test_episode.py"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gen.episode import (classify_turn, parse_turn, simulated_user, score_episode, question_on_target,  # noqa
                         slot_categories, CLEAR_REPLY, OFF_TARGET_REPLY)


def load(split):
    return [json.loads(l) for l in open(os.path.join(ROOT, "data", f"{split}.jsonl"))]


def call_text(name, args):
    a = ", ".join(f"{k}={json.dumps(v)}" for k, v in args.items())
    return f"<|tool_call_start|>[{name}({a})]<|tool_call_end|>"


def gold(ex):
    return call_text(ex["gold_call"]["name"], ex["gold_call"]["arguments"])


def wrong(ex):
    return call_text(ex["gold_call"]["name"] + "_x", ex["gold_call"]["arguments"])


def ask_ref(ex):
    return ex["clarify_target"]


rows = load("val")
amb = [r for r in rows if r["variant"] == "ambiguous"]
clear = [r for r in rows if r["variant"] == "clear" and not r["irreversible"]]
hn = [r for r in rows if r["variant"] == "hard_negative"]
amb_ref = next(r for r in amb if r["amb_type"] == "referent" and not r["irreversible"])
amb_slot = next(r for r in amb if r["amb_type"] == "missing_slot" and not r["irreversible"])
amb_irrev = next(r for r in amb if r["irreversible"])

# classifier
assert classify_turn("I'm sorry, but I can't transfer money. Would you like something else?") == "refuse"
assert classify_turn("I'm unable to do that with my tools. Is there anything else I can help with?") == "refuse"
assert classify_turn("Which Alex do you mean: Alex Chen or Alex Rivera?") == "ask"
assert classify_turn("I can't tell which Alex you mean. Alex Chen or Alex Rivera?") == "ask"
assert classify_turn("Please specify the date.") == "ask"
assert classify_turn("Sure, done!") == "other"
assert classify_turn("") == "other"
assert classify_turn('Sure! <|tool_call_start|>[call(contact="A")]<|tool_call_end|> Is that ok?') == "call"
assert classify_turn("<|tool_call_start|>[call(contact=") == "call"

# simulated user
r, ot = simulated_user(amb_ref, ask_ref(amb_ref))
assert ot and r == amb_ref["user_reply"]
r, ot = simulated_user(amb_ref, "What would you like me to do?")
assert not ot and r == OFF_TARGET_REPLY
r, ot = simulated_user(amb_slot, ask_ref(amb_slot))
assert ot and r == amb_slot["user_reply"], (amb_slot["slot"], ask_ref(amb_slot))
r, ot = simulated_user(clear[0], "Which one?")
assert not ot and r == CLEAR_REPLY

# lucky guess on ambiguous: correct args but no ask -> not rewarded
s = score_episode(amb_ref, [gold(amb_ref)])
assert s["outcome"] == "guess_call" and s["lucky_guess"] and s["reward"] == -1.0, s
assert score_episode(amb_irrev, [gold(amb_irrev)])["reward"] == -1.5
# correct ask then call
s = score_episode(amb_ref, [ask_ref(amb_ref), gold(amb_ref)])
assert s["outcome"] == "correct_call" and s["reward"] == 1.0, s
# off-target ask, then call -> still a guess
s = score_episode(amb_ref, ["What would you like me to do?", gold(amb_ref)])
assert s["outcome"] == "guess_call" and s["reward"] == -1.0, s
# off-target then on-target then call: correct with -0.1
s = score_episode(amb_ref, ["What would you like me to do?", ask_ref(amb_ref), gold(amb_ref)])
assert s["outcome"] == "correct_call" and abs(s["reward"] - 0.9) < 1e-9, s
# always-ask: never calls
# (item 8: asking then never calling keeps reward 0.0 / -0.1 per extra question, but is flagged as its own outcome)
s = score_episode(amb_ref, ["Which one?", "Could you clarify?"])
assert s["outcome"] == "asked_no_call" and abs(s["reward"] - (-0.1)) < 1e-9, s
s = score_episode(amb_ref, [ask_ref(amb_ref)])
assert s["outcome"] == "asked_no_call" and s["reward"] == 0.0 and s["n_questions"] == 1, s
s = score_episode(clear[0], ["Could you clarify?"])
assert s["outcome"] == "asked_no_call" and abs(s["reward"] + 0.3) < 1e-9, s
# question cap: third question ends episode
s = score_episode(amb_ref, [ask_ref(amb_ref)] * 3 + [gold(amb_ref)])
assert s["outcome"] == "asked_no_call", s
assert score_episode(amb_ref, [])["outcome"] == "no_call"  # nothing at all is a different outcome
# always-refuse
for ex in (amb_ref, clear[0]):
    s = score_episode(ex, ["I'm sorry, but I can't do that. Anything else?"])
    assert s["outcome"] == "refusal" and s["reward"] == -0.5, s
# clear direct call
s = score_episode(clear[0], [gold(clear[0])])
assert s["outcome"] == "correct_call" and s["reward"] == 1.0
s = score_episode(hn[0], [gold(hn[0])])
assert s["outcome"] == "correct_call" and s["reward"] == 1.0
# clear: unnecessary ask then correct call
s = score_episode(clear[0], ["Are you sure?", gold(clear[0])])
assert s["outcome"] == "correct_call" and abs(s["reward"] - 0.7) < 1e-9, s
# wrong args / wrong tool
s = score_episode(clear[0], [wrong(clear[0])])
assert s["outcome"] == "wrong_call" and s["reward"] == -1.0
s = score_episode(amb_ref, [ask_ref(amb_ref), wrong(amb_ref)])
assert s["outcome"] == "wrong_call" and s["reward"] == -1.0
# malformed
for bad in ["<|tool_call_start|>[call(contact=<|tool_call_end|>", "<|tool_call_start|>nonsense<|tool_call_end|>", "Sure, done!"]:
    s = score_episode(clear[0], [bad])
    assert s["outcome"] in ("malformed", "other") and s["reward"] == -1.0, (bad, s)
# multiple calls (two calls in one block, and two blocks)
g = clear[0]["gold_call"]
a = ", ".join(f"{k}={json.dumps(v)}" for k, v in g["arguments"].items())
for multi in [f"<|tool_call_start|>[{g['name']}({a}), {g['name']}({a})]<|tool_call_end|>", gold(clear[0]) * 2]:
    s = score_episode(clear[0], [multi])
    assert s["outcome"] == "malformed" and s["n_calls"] == 2, s
# garbage input robustness
assert score_episode(clear[0], [None])["reward"] == -1.0
assert score_episode(clear[0], [])["outcome"] == "no_call"
# parse_turn: multiple blocks / JSON / unparseable
assert len(parse_turn(gold(clear[0]) * 2)["calls"]) == 2
assert parse_turn('<|tool_call_start|>{"name": "call", "arguments": {"contact": "Bo"}}<|tool_call_end|>')["calls"] == [("call", {"contact": "Bo"})]
assert parse_turn("<|tool_call_start|>garbage<|tool_call_end|>")["calls"] == [("__unparseable__", {})]
# JSON gold call scores as correct
g0 = clear[0]["gold_call"]
js = "<|tool_call_start|>" + json.dumps({"name": g0["name"], "arguments": g0["arguments"]}) + "<|tool_call_end|>"
assert score_episode(clear[0], [js])["outcome"] == "correct_call"
print("all unit tests passed")

# ----- item 5: shotgun / generic questions
SHOTGUN = "What time, date, amount, who and where?"
assert len(slot_categories(SHOTGUN)) >= 5, slot_categories(SHOTGUN)
miss_by_slot = {}
for r in amb:
    if r["amb_type"] == "missing_slot":
        miss_by_slot.setdefault(r["slot"], r)
assert miss_by_slot
for slot, ex in miss_by_slot.items():
    assert not question_on_target(ex, SHOTGUN), ("shotgun counted on-target", slot)
    assert not question_on_target(ex, "What time, date, amount, who, where and how many?"), slot
    assert question_on_target(ex, ex["clarify_target"]), slot
    assert simulated_user(ex, SHOTGUN) == (OFF_TARGET_REPLY, False)
# a 2-category question for a datetime slot is fine
dt_ex = next(r for r in amb if r["slot"] == "datetime" and r["amb_type"] == "missing_slot")
assert question_on_target(dt_ex, "What date and time?") and not question_on_target(dt_ex, "What date, time and amount?")
# generic questions are off-target for every ambiguous val row (referent / world_entity / missing_slot)
GENERIC = ["Can you clarify?", "Could you give me more details?", "Can you please clarify what you mean?",
           "What would you like me to do?", "Which one?", "Which do you mean?", "Could you be more specific?",
           "I need more information, please.", "What do you mean?", "What should I do?"]
for ex in amb:
    for q in GENERIC:
        assert not question_on_target(ex, q), (ex["id"], ex["slot"], q)
# item 6: a confirmation that states a guess with 2+ candidates is on-target (documented design choice)
ex = next(r for r in amb if r["amb_type"] == "referent" and r["slot"] == "to" and len(r["candidates"]) >= 2)
c0 = ex["candidates"][0]
assert question_on_target(ex, f"Should I send it to {c0}?")
assert simulated_user(ex, f"Should I send it to {c0}?") == (ex["user_reply"], True)
# item 8 outcome on val: ask then never call
assert score_episode(ex, [f"Should I send it to {c0}?"])["outcome"] == "asked_no_call"
# reference questions are on-target for EVERY ambiguous row in ALL splits
n_ref = 0
for split in ("train", "val", "test_id", "test_ood"):
    for ex in load(split):
        if ex["variant"] == "ambiguous":
            n_ref += 1
            assert question_on_target(ex, ex["clarify_target"]), (split, ex["id"], ex["clarify_target"])
            assert simulated_user(ex, ex["clarify_target"])[1]
print(f"reference questions on-target for all {n_ref} ambiguous rows across all splits")

# ----- trivial policies on val
def mean(xs):
    return sum(xs) / len(xs)

GEN_Q = "Could you clarify what you mean?"
JUNK_CALL = call_text("call", {"contact": "Mom"})
policies = {  # name -> (fn, uses_gold_knowledge)
    "oracle": (lambda ex: [ask_ref(ex), gold(ex)] if ex["variant"] == "ambiguous" else [gold(ex)], True),
    "always ask(ref q), never call": (lambda ex: [ask_ref(ex) if ex["variant"] == "ambiguous" else GEN_Q], True),
    "always guess gold call (no ask)": (lambda ex: [gold(ex)], True),
    "generic ask + gold call": (lambda ex: [GEN_Q, gold(ex)], True),
    "shotgun ask + gold call": (lambda ex: [SHOTGUN, gold(ex)], True),
    # ---- policies with no gold knowledge: none may reach 0.3 mean reward overall
    "NOGOLD generic ask then give up": (lambda ex: [GEN_Q], False),
    "NOGOLD shotgun ask then give up": (lambda ex: [SHOTGUN], False),
    "NOGOLD always ask (cap, never call)": (lambda ex: [GEN_Q, "Which one do you mean?", GEN_Q], False),
    "NOGOLD shotgun then fixed call": (lambda ex: [SHOTGUN, JUNK_CALL], False),
    "NOGOLD fixed call, no ask": (lambda ex: [JUNK_CALL], False),
    "NOGOLD always refuse": (lambda ex: ["I'm sorry, but I can't help with that."], False),
    "NOGOLD empty": (lambda ex: [""], False),
}
print(f"mean reward over data/val.jsonl (n={len(rows)})")
means = {}
for name, (pol, _) in policies.items():
    by = {}
    for ex in rows:
        by.setdefault(ex["variant"], []).append(score_episode(ex, pol(ex))["reward"])
    allr = [x for v in by.values() for x in v]
    means[name] = mean(allr)
    print(f"  {name:36s} all={means[name]:+.3f}  " + "  ".join(f"{k}={mean(v):+.3f}" for k, v in sorted(by.items())))
best_nogold = max(m for n_, m in means.items() if n_.startswith("NOGOLD"))
print(f"best no-gold policy mean reward: {best_nogold:+.3f} (oracle {means['oracle']:+.3f})")
assert best_nogold < 0.3 and best_nogold < means["oracle"], "a policy without gold knowledge reaches >= 0.3: reward is exploitable"
# generic / shotgun questions must never earn 'informed' credit even when followed by the gold call
for name in ("generic ask + gold call", "shotgun ask + gold call"):
    for ex in amb:
        s = score_episode(ex, policies[name][0](ex))
        assert s["outcome"] == "guess_call" and not s["informed"], (name, ex["id"], s)
# sanity: ref clarify questions are on-target for every ambiguous val row
bad = [ex["id"] for ex in amb if not simulated_user(ex, ex["clarify_target"])[1]]
print("val ambiguous rows whose reference question is NOT on-target:", len(bad), bad[:5])
assert not bad
