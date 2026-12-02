"""Draw figures/*.svg from results/raw (standard library only). python scripts/make_figures.py"""
import collections, json, os, random, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from gen.episode import score_episode
RAW, OUT = f"{ROOT}/results/raw", f"{ROOT}/figures"
BG, INK, INK2, GRID, SFT, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
L = lambda p: [json.loads(l) for l in open(p)]


def load(split, f):
    D = {r["id"]: r for r in L(f"{ROOT}/data/{split}.jsonl")}; R = L(f"{RAW}/{f}.jsonl")
    for r in R:
        z = score_episode(D[r["id"]], [x if isinstance(x, str) else x.get("text", x.get("content")) for x in r["turns"]])
        r["ok"] = z["outcome"] == "correct_call" and (r["variant"] == "ambiguous" or z["reward"] == 1.0); r["g"] = D[r["id"]]["group_id"]
    return R


def mean_ci(x):
    rng = random.Random(0); b = sorted(100 * sum(rng.choices(x, k=len(x))) / len(x) for _ in range(2000)); return 100 * sum(x) / len(x), b[50], b[1949]


def T(x, y, s, size=13, fill=INK2, anchor="start", w=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{w}">{s}</text>'


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{title}" '
            f'font-family="system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif"><rect width="{w}" height="{h}" fill="{BG}"/>{"".join(body)}</svg>')


def results():
    b = [T(40, 36, "Success before and after fine-tuning", 19, INK, w=600), T(40, 58, "% of requests handled correctly, with 95% bootstrap intervals"),
         f'<rect x="40" y="76" width="12" height="12" rx="3" fill="{BASE}"/>', T(58, 87, "Base LFM2.5-1.2B"), f'<rect x="200" y="76" width="12" height="12" rx="3" fill="{SFT}"/>', T(218, 87, "Fine-tuned")]
    y0, H = 400, 230
    for p, (s, name, sub) in enumerate((("test_id", "Held-out wording and names", "test_id, n=689"), ("test_ood", "Unseen tool domains", "test_ood, n=688"))):
        x0 = 75 + p * 435; b += [T(x0, 128, name, 14, INK, w=600), T(x0 + 345, 128, sub, 12, INK2, "end")]
        for v in (0, 25, 50, 75, 100):
            y = y0 - H * v / 100; b.append(f'<line x1="{x0}" x2="{x0+345}" y1="{y}" y2="{y}" stroke="{GRID}"/>'); b.append(T(x0 - 8, y + 4, v, 11, INK2, "end"))
        R = [load(s, f"hf_base_{s}_default"), load(s, f"hf_sft_lr2e-4_{s}")]
        for k, (v, lab, l2) in enumerate((("ambiguous", "Ambiguous", "should ask"), ("clear", "Clear", "should act"), ("hard_negative", "Hard negative", "should act"))):
            cx = x0 + 58 + k * 115
            for j, col in enumerate((BASE, SFT)):
                m, lo, hi = mean_ci([r["ok"] for r in R[j] if r["variant"] == v]); h = H * m / 100; x = cx - 25 + j * 26; yy = y0 - h; r = min(4, h)
                b.append(f'<path d="M{x} {y0}V{yy+r:.1f}q0 -{r} {r} -{r}h{24-2*r}q{r} 0 {r} {r}V{y0}Z" fill="{col}"/>')
                b.append(f'<line x1="{x+12}" x2="{x+12}" y1="{y0-H*lo/100:.1f}" y2="{y0-H*hi/100:.1f}" stroke="{INK}" stroke-width="1.5"/>')
                b.append(T(x + (2 if j == 0 else 22), y0 - H * hi / 100 - 7, f"{m:.0f}", 13, INK, "middle", 600))
            b += [T(cx, y0 + 20, lab, 13, INK, "middle"), T(cx, y0 + 37, l2, 11, INK2, "middle")]
    open(f"{OUT}/results.svg", "w").write(svg(900, 455, b, "Success rates before and after fine-tuning"))


def learning():
    S = [(50, "hf_sft_lr1e-4_step50_val"), (150, "hf_sft_lr1e-4_step150_val"), (300, "hf_sft_lr1e-4_step300_val"), (653, "hf_sft_lr1e-4_val")]; A, B = [], []
    for st, f in S:
        R = load("val", f); h = [r for r in R if r["variant"] == "hard_negative"]; A.append((st, 100 * sum(r["n_questions"] > 0 for r in h) / len(h)))
        g = collections.defaultdict(dict)
        for r in R:
            if r["amb_type"] == "referent": g[r["g"]][r["variant"]] = r["ok"]
        t = [x for x in g.values() if "ambiguous" in x and "hard_negative" in x]; B.append((st, 100 * sum(x["ambiguous"] and x["hard_negative"] for x in t) / len(t)))
    print("learning curve: needless asks", [(s, round(v, 1)) for s, v in A], "twins", [(s, round(v, 1)) for s, v in B])
    X, Y = lambda s: 75 + 560 * s / 653, lambda v: 340 - 235 * v / 100
    b = [T(40, 36, "It learned to ask first, then learned when not to", 19, INK, w=600), T(40, 58, "Validation set, learning rate 1e-4, one run. % of rows or pairs")]
    for v in (0, 25, 50, 75, 100): b += [f'<line x1="75" x2="635" y1="{Y(v)}" y2="{Y(v)}" stroke="{GRID}"/>', T(67, Y(v) + 4, v, 11, INK2, "end")]
    for s, _ in S: b.append(T(X(s), 360, s, 11, INK2, "middle"))
    b.append(T(355, 380, "Training step", 12, INK2, "middle"))
    for P, col, lab, l2 in ((A, BASE, "Needless questions", "on hard negatives"), (B, SFT, "Twin pairs where", "both are right")):
        b.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" points="{" ".join(f"{X(s):.1f},{Y(v):.1f}" for s, v in P)}"/>')
        for i, (s, v) in enumerate(P):
            b.append(f'<circle cx="{X(s):.1f}" cy="{Y(v):.1f}" r="5" fill="{col}" stroke="{BG}" stroke-width="2"/>')
            if i in (0, 3): b.append(T(X(s) + (12 if i == 0 else -4), Y(v) + (14 if (i == 0 and P is B) else -11), f"{v:.0f}", 13, INK, "start" if i == 0 else "end", 600))
        b += [f'<circle cx="656" cy="{Y(P[-1][1])-4:.1f}" r="5" fill="{col}"/>', T(668, Y(P[-1][1]), lab, 13, INK), T(668, Y(P[-1][1]) + 16, l2, 12)]
    open(f"{OUT}/learning_curve.svg", "w").write(svg(820, 400, b, "Needless questions fall and twin accuracy rises during training"))


os.makedirs(OUT, exist_ok=True); results(); learning()
