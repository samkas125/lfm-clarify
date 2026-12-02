# Ask-vs-guess dataset (v1, template-based)

Regenerate from the repo root: `python scripts/build_dataset.py --seed 0`, then compare with `SHA256SUMS`.
v1 replaces v0, which had unchecked arguments, past-dated events and checker holes. Do not use v0 numbers.

| split | rows | ambiguous (ask) | clear (act) | hard_negative (act) | held out |
|---|---|---|---|---|---|
| train | 10,455 | 3,800 | 3,800 | 2,855 | - |
| val | 551 | 200 | 200 | 151 | nothing: shares templates and names with train |
| test_id | 689 | 250 | 250 | 189 | request templates and contact names |
| test_ood | 688 | 250 | 250 | 188 | tool domains (smart home, rides) and contact names |

## Fields
- `system`, `request`, `tools` (target + 7 distractors): the model input.
- `label`: ask | act. `variant`: ambiguous | clear | hard_negative. `group_id` links twins.
- `gold_call`, `key_args` (arg -> check kind), `keywords` ({arg: [words]}), `city_region`: the answer key, used by `gen/check.py`.
- `clarify_target`, `user_reply`: reference question and simulated-user answer (ambiguous rows only).
- `slot`, `candidates`, `amb_type`, `irreversible`, `world`: metadata.

`val_para.jsonl` is val with requests lightly paraphrased by Qwen2.5-7B-Instruct (54 of 551 unchanged, a few changed in meaning).
`samples.jsonl` holds three linked groups to look at.

Limitations: see ../docs/limitations.md.
