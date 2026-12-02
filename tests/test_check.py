"""Plain-assert tests for gen/check.py. Run: python tests/test_check.py"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gen.check import parse_calls, check_call, check_arg  # noqa

S, E = "<|tool_call_start|>", "<|tool_call_end|>"


def blk(x):
    return f"{S}{x}{E}"


# ---------------------------------------------------------------- 1. parse_calls
assert parse_calls("hello") == []
assert parse_calls(blk('[send_text(to="A", text="hi")]')) == [("send_text", {"to": "A", "text": "hi"})]
assert parse_calls(blk('send_text(to="A", text="hi")')) == [("send_text", {"to": "A", "text": "hi"})]  # bare
assert parse_calls(S + '[send_text(to="A", text="hi")]') == [("send_text", {"to": "A", "text": "hi"})]  # no end tok
# JSON: list, bare dict, string arguments, openai-style
assert parse_calls(blk('[{"name": "call", "arguments": {"contact": "Bo"}}]')) == [("call", {"contact": "Bo"})]
assert parse_calls(blk('{"name": "call", "arguments": {"contact": "Bo"}}')) == [("call", {"contact": "Bo"})]
assert parse_calls(blk('{"name": "call", "arguments": "{\\"contact\\": \\"Bo\\"}"}')) == [("call", {"contact": "Bo"})]
assert parse_calls(blk('{"function": {"name": "call", "arguments": {"contact": "Bo"}}}')) == [("call", {"contact": "Bo"})]
assert parse_calls(blk('[{"name": "a", "arguments": {}}, {"name": "b", "arguments": {}}]')) == [("a", {}), ("b", {})]
# positional, **kwargs, dotted
assert parse_calls(blk('[call("Bo")]')) == [("call", {"__pos0__": "Bo"})]
assert parse_calls(blk('[send_text("A", text="x")]')) == [("send_text", {"__pos0__": "A", "text": "x"})]
assert parse_calls(blk('[call(**{"contact": "Bo"})]')) == [("call", {"contact": "Bo"})]
assert parse_calls(blk('[functions.call(contact="Bo")]')) == [("call", {"contact": "Bo"})]
# multiple blocks and multiple calls in a block
assert [n for n, _ in parse_calls(blk('[a(x=1)]') + " and " + blk('[b(x=2)]'))] == ["a", "b"]
assert [n for n, _ in parse_calls(S + "[a(x=1)]" + S + "[b(x=2)]")] == ["a", "b"]
assert [n for n, _ in parse_calls(blk('[a(x=1), b(x=2)]'))] == ["a", "b"]
# brackets / parens / apostrophes inside strings; trailing chatter
assert parse_calls(blk('[send_text(to="A", text="see you :) [ok] don\'t")]'))[0][1]["text"] == "see you :) [ok] don't"
assert parse_calls(blk("[send_text(to='A', text='it\\'s (1) ] fine')]"))[0][1]["text"] == "it's (1) ] fine"
assert parse_calls(blk('[send_text(to="A", text="hi")] Is that ok?'))[0] == ("send_text", {"to": "A", "text": "hi"})
assert parse_calls(blk('[send_text(to="A", text="x"')) == [("__unparseable__", {})]
# JSON-ish literals in python syntax, numbers, nesting
assert parse_calls(blk("[set_lights(room='x', on=true)]"))[0][1]["on"] is True
assert parse_calls(blk("[f(a=-5, b=2.5, c=None)]"))[0][1] == {"a": -5, "b": 2.5, "c": None}
# unparseable
for bad in ["nonsense", "[call(contact=", "[call(contact=foo.bar)]", "[call(*x)]", "", "[1, 2]", "[]x",
            '{"name": 3}', "{not json"]:
    r = parse_calls(blk(bad))
    assert r == [("__unparseable__", {})] or r == [("__unparseable__", {})] * 2, (bad, r)
assert parse_calls(blk("[a(x=1), 5]")) == [("a", {"x": 1}), ("__unparseable__", {})]
assert parse_calls(None) == []

# ---------------------------------------------------------------- fixtures for check_call
def tool(name, props, required):
    return {"type": "function", "function": {"name": name, "description": "", "parameters": {
        "type": "object", "properties": {k: {"type": t} for k, t in props.items()}, "required": required}}}


EV = {"gold_call": {"name": "create_event", "arguments": {
    "title": "Sync", "start": "2027-03-16T09:30", "duration_minutes": 15, "attendees": "Alex Chen"}},
      "key_args": {"start": "datetime", "attendees": "exact"},
      "tools": [tool("create_event", {"title": "string", "start": "string", "duration_minutes": "number",
                                      "attendees": "string"}, ["title", "start", "duration_minutes", "attendees"])]}
GOOD_EV = dict(EV["gold_call"]["arguments"])


def ok(ex, name, args):
    return check_call(name, args, ex)["args_ok"]


assert ok(EV, "create_event", GOOD_EV)
# never raises, whatever the args are
for junk in [None, [], [1, 2], "str", 5, {"title": {"a": [1]}}, {"start": [1], "attendees": None}, {"start": 5},
             {"start": {"x": 1}, "attendees": ["Alex Chen"]}, True, {1: 2}, {"__pos99__": 1}]:
    r = check_call("create_event", junk, EV)
    assert r["args_ok"] is False, (junk, r)
for junk_name in [None, 5, ["x"], ""]:
    assert check_call(junk_name, GOOD_EV, EV)["args_ok"] is False
for bad_ex in [{}, {"gold_call": {}}, {"gold_call": {"name": "x", "arguments": {}}, "key_args": {"a": "bogus"}}]:
    assert check_call("x", {"a": 1}, bad_ex)["args_ok"] is False
# unknown / hallucinated arg names, missing required args
r = check_call("create_event", {**GOOD_EV, "location": "Room 5"}, EV)
assert not r["args_ok"] and r["unknown"] == ["location"], r
r = check_call("create_event", {k: v for k, v in GOOD_EV.items() if k != "duration_minutes"}, EV)
assert not r["args_ok"] and r["missing"] == ["duration_minutes"], r
assert not ok(EV, "create_event", {**GOOD_EV, "duration_minutes": None})
EV_NOTOOLS = {k: v for k, v in EV.items() if k != "tools"}
assert ok(EV_NOTOOLS, "create_event", {**GOOD_EV, "whatever": 1})  # no schema -> no unknown-arg check
# optional arg of the schema is fine to omit / include
EM = {"gold_call": {"name": "send_email", "arguments": {"to": "Bo Li", "subject": "Hi", "body": "Hello there"}},
      "key_args": {"to": "exact", "body": "keywords"}, "keywords": {"body": ["hello"]},
      "tools": [tool("send_email", {"to": "string", "subject": "string", "body": "string", "attachment": "string"},
                     ["to", "subject", "body"])]}
assert ok(EM, "send_email", {"to": "Bo Li", "subject": "x", "body": "hello world"})
assert ok(EM, "send_email", {"to": "Bo Li", "subject": "x", "body": "hello", "attachment": "~/a.pdf"})
assert not ok(EM, "send_email", {"to": "Bo Li", "body": "hello"})  # subject missing
# wrong tool
r = check_call("send_text", GOOD_EV, EV)
assert not r["tool_ok"] and not r["args_ok"]
# positional args resolved via schema order
assert ok(EV, "create_event", {"__pos0__": "Sync", "__pos1__": "2027-03-16T09:30", "__pos2__": 15,
                               "__pos3__": "Alex Chen"})
assert not ok(EV, "create_event", {"__pos0__": "Sync", "__pos1__": "2027-03-16T09:30", "__pos2__": 15,
                                   "__pos3__": "Alex Chen", "__pos4__": 1})
assert ok(EV, "create_event", ["Sync", "2027-03-16T09:30", 15, "Alex Chen"])  # list args = positional
assert ok(EV, "create_event", {"__pos0__": "Sync", "start": "2027-03-16T09:30", "duration_minutes": 15,
                               "attendees": "Alex Chen"})
# parse -> check end to end
(nm, ar), = parse_calls(blk('[create_event("Sync", "2027-03-16T09:30", 15, attendees="Alex Chen")]'))
assert ok(EV, nm, ar)

# ---------------------------------------------------------------- 3 + 4. per-kind checks
def A(kind, pred, gold, ex=None):
    return check_arg(kind, pred, gold, ex or {})


# exact
assert A("exact", "Alex Chen", "Alex Chen") and A("exact", " alex  chen. ", "Alex Chen")
assert A("exact", "Alex Chen", "Alex Chen") and A("exact", '"Alex Chen"', "Alex Chen")
assert not A("exact", "Alex Chen, Alex Park", "Alex Chen") and not A("exact", "Alex Chen or Alex Park", "Alex Chen")
assert not A("exact", "Alex", "Alex Chen") and not A("exact", ["Alex Chen"], "Alex Chen")
assert A("exact", "Diana’s Eatery", "Diana's Eatery") and A("exact", "Diana's Eatery", "Diana’s Eatery")
assert A("exact", "“Jade Garden”", "Jade Garden")
assert A("contains", "Alex Chen", "Alex Chen") and not A("contains", "Alex Chen, Alex Park", "Alex Chen")  # retired
# path
assert A("path", "~/docs/a.pdf", "~/docs/a.pdf") and A("path", "a.pdf", "~/docs/a.pdf")
assert not A("path", "~/other/a.pdf", "~/docs/a.pdf") and not A("path", "/tmp/a.pdf", "~/docs/a.pdf")
assert not A("path", "b.pdf", "~/docs/a.pdf") and not A("path", "~/docs/a.pdf.bak", "~/docs/a.pdf")
# datetime
G = "2027-03-16T09:30"
for good in ["2027-03-16T09:30", "2027-03-16 09:30", "2027-03-16T09:30:00", "2027-03-16T09:30:00Z", "2027-03-16T09:30Z",
             "2027-03-16T09:30:00.000Z"]:
    assert A("datetime", good, G), good
for bad in ["2027-03-16T09:30:00-05:00", "2027-03-16T09:30+02:00", "2027-03-16T09:30:30", "2027-03-16T09:30 tomorrow",
            "2027-03-16T09:30, please", "2027-03-16", "20270316", 20270316, 1805000000, "2027-03-16T09:31", "",
            "9:30am on March 16", ["2027-03-16T09:30"]]:
    assert not A("datetime", bad, G), bad
# date
D = "2027-03-12"
for good in ["2027-03-12", "March 12, 2027", "march 12 2027", "Mar 12, 2027", "March 12th, 2027", "12 March 2027",
             "Friday, March 12, 2027", "2027-03-12T00:00"]:
    assert A("date", good, D), good
for bad in ["2027-03-12 or the 13th", "2027-03-12 (Friday)", "March 12", "March 13, 2027", "2027-03-13", 20270312,
            "12/03/2027", "2027-03-12T10:00", "2027-02-30", "March 12, 2027 or 13", None, "2027-03-1"]:
    assert not A("date", bad, D), bad
# number
for good in [50, 50.0, "50", "$50", "50 dollars", "50 USD", "$50.00", " 50 ", "1,050"]:
    assert A("number", good, 1050 if good == "1,050" else 50), good
for bad in ["5,0", "50,", "fifty", "50 or 60", "about 50", True, [50], {"a": 50}, "5 0", "", float("nan"), "$$50", "-50",
            "50 dollars or so"]:
    assert not A("number", bad, 50), bad
assert A("number", "2.5", 2.5) and not A("number", "2.5", 25)
assert A("number", True, 1) is False
# bool
for good in [True, "true", "True", "yes", "Yes", "on", "ON", "1", 1]:
    assert A("bool", good, True), good
    assert not A("bool", good, False), good
for good in [False, "false", "no", "off", "0", 0]:
    assert A("bool", good, False), good
    assert not A("bool", good, True), good
for bad in ["maybe", "", "tru", 2, [True], "yes or no"]:
    assert not A("bool", bad, True) and not A("bool", bad, False), bad
# city
CR = {"city_region": {"Paris, France": "France"}}
assert A("city", "Paris, France", "Paris, France", CR)
assert not A("city", "Paris, TX", "Paris, France", CR) and not A("city", "Parisian", "Paris, France", CR)
assert not A("city", "Paris", "Paris, France", CR)  # bare ambiguous name fails
assert not A("city", "Paris, France or Paris, TX", "Paris, France", CR)
assert not A("city", "Springfield, IL or MO", "Springfield, MO", {"city_region": {"Springfield, MO": "Missouri"}})
SP = {"city_region": {"Springfield, MO": "Missouri"}}
assert A("city", "Springfield, MO", "Springfield, MO", SP) and A("city", "Springfield, Missouri", "Springfield, MO", SP)
assert A("city", "springfield, mo, usa", "Springfield, MO", SP) and A("city", "Springfield MO", "Springfield, MO", SP)
assert not A("city", "Springfield, IL", "Springfield, MO", SP) and not A("city", "Springfield", "Springfield, MO", SP)
assert not A("city", "Springfield, Illinois", "Springfield, MO", SP)
assert not A("city", "Kansas City, MO", "Springfield, MO", SP)
# gold 'Kansas City, MO' must not be matched by region 'Kansas' trick; name must match as whole phrase
KC = {"city_region": {"Kansas City, MO": "Missouri"}}
assert A("city", "Kansas City, MO", "Kansas City, MO", KC) and not A("city", "Kansas, MO", "Kansas City, MO", KC)
# UK / England / United Kingdom
CAM = {"city_region": {"Cambridge, UK": "England"}}
for good in ["Cambridge, UK", "Cambridge, United Kingdom", "Cambridge, England", "Cambridge, England, UK", "cambridge, uk"]:
    assert A("city", good, "Cambridge, UK", CAM), good
for bad in ["Cambridge, MA", "Cambridge", "Cambridge, France", "Cambridge, UK or MA"]:
    assert not A("city", bad, "Cambridge, UK", CAM), bad
assert not A("city", "Cambridge, UK", "Cambridge, MA", {"city_region": {"Cambridge, MA": "Massachusetts"}})
assert A("city", "Cambridge, Massachusetts, USA", "Cambridge, MA", {"city_region": {"Cambridge, MA": "Massachusetts"}})
# unambiguous: bare name OK, state / full state OK, wrong state fails
assert A("city", "Chicago", "Chicago, IL", {}) and A("city", "Chicago, IL", "Chicago, IL", {})
assert A("city", "Chicago, Illinois", "Chicago, IL", {}) and A("city", "Chicago, Illinois, USA", "Chicago, IL", {})
assert not A("city", "Chicago, TX", "Chicago, IL", {}) and not A("city", "Chicago or Detroit", "Chicago, IL", {})
assert not A("city", "Chicagoland", "Chicago, IL", {}) and not A("city", "Chicago, IL or MO", "Chicago, IL", {})
assert A("city", "Tokyo", "Tokyo, Japan", {}) and A("city", "Tokyo, Japan", "Tokyo, Japan", {}) and not A("city", "Tokyo, TX", "Tokyo, Japan", {})
assert A("city", "Montreal, Quebec, Canada", "Montreal, QC", {}) and A("city", "Montreal, QC", "Montreal, QC", {})
assert A("city", "Portland, OR", "Portland, OR", {"city_region": {"Portland, OR": "Oregon"}})
assert not A("city", "Portland, ME", "Portland, OR", {"city_region": {"Portland, OR": "Oregon"}})
# bare name is ambiguous when a candidate shares the name even if city_region lacks gold
assert not A("city", "Aurora", "Aurora, IL", {"candidates": ["Aurora, CO", "Aurora, IL"]})
for weird in [5, ["Paris"], {"a": 1}, None]:
    assert not A("city", weird, "Paris, France", CR)
# keywords: all, whole word, body also searches subject, old list format
KE = {"gold_call": {"name": "send_text", "arguments": {"to": "Bo Li", "text": "I left my charger at your place"}},
      "key_args": {"to": "exact", "text": "keywords"}, "keywords": {"text": ["charger", "left"]}}
assert ok(KE, "send_text", {"to": "Bo Li", "text": "I LEFT my Charger!"})
assert not ok(KE, "send_text", {"to": "Bo Li", "text": "my charger"})  # all keywords required
assert not ok(KE, "send_text", {"to": "Bo Li", "text": "I left chargers"})  # whole words
assert not ok(KE, "send_text", {"to": "Bo Li", "text": ["charger left"]})
assert not ok(KE, "send_text", {"to": "Bo Li"})
KB = {"gold_call": {"name": "send_email", "arguments": {"to": "A B", "subject": "Itinerary", "body": "x"}},
      "key_args": {"to": "exact", "body": "keywords"}, "keywords": {"body": ["itinerary"]}}
assert ok(KB, "send_email", {"to": "A B", "subject": "Trip itinerary", "body": "Hi"})
assert ok(KB, "send_email", {"to": "A B", "subject": "Hi", "body": "see itinerary"})
assert not ok(KB, "send_email", {"to": "A B", "subject": "Hi", "body": "Hello"})
KO = {**KE, "keywords": ["charger"]}  # old list format
assert ok(KO, "send_text", {"to": "Bo Li", "text": "my charger"}) and not ok(KO, "send_text", {"to": "Bo Li", "text": "keys"})

# ---------------------------------------------------------------- every gold call in data/ passes its own key
n = 0
for split in ("train", "val", "test_id", "test_ood"):
    with open(os.path.join(ROOT, "data", f"{split}.jsonl")) as f:
        for line in f:
            ex = json.loads(line)
            g = ex["gold_call"]
            r = check_call(g["name"], g["arguments"], ex)
            assert r["args_ok"], (ex["id"], r)
            # round trip through the text format as well
            txt = blk("[" + g["name"] + "(" + ", ".join(f"{k}={json.dumps(v)}" for k, v in g["arguments"].items()) + ")]")
            (nm, ar), = parse_calls(txt)
            assert check_call(nm, ar, ex)["args_ok"], ex["id"]
            n += 1
print(f"all check tests passed ({n} gold calls round-tripped)")
