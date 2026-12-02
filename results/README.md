# Results files

- `summary.txt`: every headline number, written by `scripts/recompute_results.py`
- `raw/hf_*.jsonl`: one line per request with the full conversation (`base` or `sft`, then the split)
- `raw/when2call_*.jsonl`: scores as first computed. See ../docs/results.md before using them
- `raw/ifeval_*.jsonl`, `raw/ntb_*.jsonl`: scores only, without third-party prompts or responses
- `training/`: loss history and run settings
