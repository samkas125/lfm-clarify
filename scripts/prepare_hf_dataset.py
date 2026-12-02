"""Export data/*.jsonl for the Hugging Face Hub with nested fields JSON-encoded as strings.

Arrow merges structs across rows, so raw nested tool schemas and arguments can come back padded with None.
python scripts/prepare_hf_dataset.py    ->  build/hf_dataset/data/*.jsonl
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NESTED = ["tools", "gold_call", "key_args", "keywords", "city_region", "world"]


def encode(r):
    return {k: (json.dumps(v) if k in NESTED else v) for k, v in r.items()}


def decode(r):
    """Inverse of encode: gives the row format expected by gen/check.py and gen/episode.py."""
    return {k: (json.loads(v) if k in NESTED else v) for k, v in r.items()}


if __name__ == "__main__":
    out = ROOT / "build/hf_dataset/data"
    out.mkdir(parents=True, exist_ok=True)
    for s in ("train", "val", "test_id", "test_ood"):
        rows = [json.loads(l) for l in open(ROOT / f"data/{s}.jsonl")]
        with open(out / f"{s}.jsonl", "w") as f:
            for r in rows:
                e = encode(r)
                assert decode(json.loads(json.dumps(e))) == r
                f.write(json.dumps(e) + "\n")
        print(s, len(rows), "rows, round trip OK")
