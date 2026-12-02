"""Is the When2Call drop after SFT caused by quoting style in the scored tool-call option?
Scores the tool-call option in double quotes (as in the original eval) and in single quotes (as the SFT model writes),
then also generates freely. python scripts/when2call_quote_check.py MODEL OUT.jsonl [N_PER_CLASS]"""
import collections, json, os, random, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "eval")]
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
import when2call_mcq as w
from gen.episode import parse_turn


def single(s):
    c = json.loads(s); a = c.get("arguments", c.get("parameters", {})) or {}
    q = lambda v: "'" + v.replace("\\", "\\\\").replace("'", "\\'") + "'" if isinstance(v, str) else repr(v)
    return f"<|tool_call_start|>[{c['name']}({', '.join(f'{k}={q(v)}' for k, v in a.items())})]<|tool_call_end|>"


model_id, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 300
items = [json.loads(l) for l in open(w.DATA)]; rng = random.Random(0); pick = []
for g in ("tool_call", "request_for_info", "cannot_answer"): pick += rng.sample([i for i in items if i["correct_answer"] == g], n)
model, tok = load(model_id); greedy = make_sampler(0.0)
with open(out, "w") as f:
    for k, it in enumerate(pick):
        p, c = w.build(it, tok, "default"); ll = w.score(model, tok, p, c + [single(it["answers"]["tool_call"])])
        t = generate(model, tok, p, max_tokens=160, sampler=greedy)
        f.write(json.dumps(dict(uuid=it["uuid"], gold=w.LABELS.index(it["correct_answer"]), ll_double=ll[:4], ll_single=[ll[0], ll[4], ll[2], ll[3]], gen=t, kind=parse_turn(t)["kind"])) + "\n")
        f.flush()
        if (k + 1) % 100 == 0: print(k + 1, flush=True)
