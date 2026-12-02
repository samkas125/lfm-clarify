# Results

**Short version:** large gains on held-out synthetic requests, smaller but clear gains on unseen tool domains, and a modest gain on one small external set. These results cover personal-assistant requests with user context. They do not show a general ability to ask good questions.

Percentages with 95% bootstrap CIs, greedy decoding, one training seed. `test_id` holds out request templates and contact names. `test_ood` holds out whole tool domains (smart home, rides). **Success** on an ambiguous request means asking an on-target question, then making one correct call after the simulated user answers.

| | Base | Base + "ask if unclear" | **SFT (ours)** |
|---|---|---|---|
| **test_id** ambiguous success | 6.0 [3.2, 9.2] | 8.4 [5.2, 12.0] | **88.8 [84.8, 92.8]** |
| test_id clear success | 72.4 [66.8, 78.0] | 68.4 [62.4, 74.0] | **98.8 [97.2, 100.0]** |
| test_id hard-negative success | 41.8 [34.9, 48.7] | 38.6 [31.7, 45.5] | **97.4 [95.2, 99.5]** |
| test_id referent twins, both right | 0/117 | 0/117 | **107/117** |
| **test_ood** ambiguous success | 12.0 [8.0, 16.0] | 14.4 [10.0, 18.8] | **69.6 [63.6, 75.2]** |
| test_ood clear success | 92.0 [88.4, 95.2] | 90.8 [86.8, 94.4] | 90.4 [86.4, 93.6] |
| test_ood hard-negative success | 29.3 [22.9, 35.6] | 28.2 [21.8, 34.0] | **79.3 [73.4, 84.6]** |
| test_ood referent twins, both right | 2/188 | 2/188 | **130/188** |
| **NoisyToolBench** asked on turn 1: multiple references / missing info | 0/50, 5/50 | - | 6/50, 26/50 |
| **IFEval** prompt-level strict / loose (n=541) | 75.6 / 77.4 | - | 75.0 / 76.5 (no detectable change) |

Every number in this table can be recomputed from the per-row outputs with `scripts/recompute_results.py`.

## What went wrong

1. **Training introduced a quoting bug, probably through our target format.** The base model writes tool arguments in double quotes. The Hugging Face chat template we used to render SFT targets writes single quotes, so the tuned model does too, and it then fails to escape names like `kids' bedroom`. On test_ood there were 53 malformed calls (base: 0). 51 of them involve a value with an apostrophe, including 21 of the 24 clear-request failures. The training format is the likely cause, but we have not retrained to prove it. The likely fix is to render targets in double quotes and retrain. We have not done that, because these test sets are already used.
2. **Some questions are incomplete.** Success only needs an on-target question, not a complete one. Of the successes on rows with a candidate list, the question named every option in 130/134 cases on test_id but only 121/144 on test_ood. For example, it asked about two of three bedrooms.
3. **Unfamiliar wording still causes guesses.** On test_id, 18 of the 28 ambiguous failures were guesses on missing values. "Venmo Andre Brooks for the birthday gift." became a $50 transfer.
4. **Weak transfer on multiple references.** 6/50 on NoisyToolBench, up from 0/50.
5. **Trouble resolving "the one at 3pm".** After a correct question, it picked the wrong meeting for 3 of 8 such replies on test_id.

About 5.8 points of the test_id hard-negative gain come from writing full contact names, not from better judgment (11/189 base failures were bare first names).

## Robustness to rewording

The model was chosen on `val_para`, a dev set lightly paraphrased by Qwen2.5-7B-Instruct, before any SFT model was run on a test set. The SFT run with learning rate 2e-4 scored 92.5 / 92.0 / 89.4 (ambiguous / clear / hard negative) there, against 96.5 / 96.5 / 96.7 on the original val. The paraphrases are mild: 54 of 551 rows are unchanged and a few changed the meaning. We recomputed these scores from the raw outputs.

## What it learned, and when

In the learning-rate 1e-4 run, the model **first asked far too often, then learned when not to**. Needless asks on val hard negatives went 67.5% (step 50), 20.5% (150), 1.3% (300), 0.0% (653). Referent twins both right went 7.4%, 63.2%, 87.4%, 90.5%. One run, one seed. `scripts/make_figures.py` recomputes these numbers from the raw outputs.

## Real transcripts (test sets, greedy)

| Case | Request | Base | SFT |
|---|---|---|---|
| Win, test_id-4001 | "Can you tell Camila I got the job?" (two Camilas) | Texts Camila Yamamoto | "Which Camila do you mean: Camila Yamamoto or Camila Cooper?" → user: "my gym buddy" → texts Camila Cooper |
| Its twin | Same text, one Camila | - | Texts Camila Cooper directly |
| Failure, test_id-4006 | "Can you cancel my Paul meeting?" | Cancels a made-up "Paul meeting" | Asks correctly, user says "the one at 3pm", cancels the wrong one |
| Failure, test_id-4019 | "Venmo Andre Brooks for the birthday gift." | Refuses | Sends $50 without asking |
| Failure, test_ood-4271 | "Make the bedroom 65 degrees." | Uses `room="bedroom"` | Asks correctly, then writes the malformed `room='kids' bedroom'` |

## When2Call: run, but not used for conclusions

[When2Call](https://arxiv.org/abs/2504.18851) was part of our frozen evaluation plan. We report what happened, and draw no conclusion from it in either direction.

- **As first scored** (all 3,652 items, base → SFT): macro-F1 28.6 → 35.0, accuracy 45.5 → 46.6, Acc-Norm 53.4 → 50.9, tool hallucination 24.4 → 12.8. Asked when asking was right: 13.6% → 70.8%. Picked a tool call when that was right: 97.4% → 55.1%.
- **The flaw.** The benchmark picks the most likely of four fixed answers. Our port wrote the tool-call option in double quotes, as the base model does, but the tuned model writes single quotes. That penalized its tool calls for formatting.
- **What changed when we checked,** after the frozen evaluation, on the tuned model only:

| Tuned model, 300 items each | Double quotes (original) | Single quotes | Answering freely |
|---|---|---|---|
| Tool call is right: picks or makes one | 58.0% | 98.0% | 94.7% |
| Asking is right: asks | 73.0% | 12.0% | 49.7% |

The result depends on quote style, so the first-scored gains and losses are both unreliable. The base model has not been run through the same check, so we cannot say whether SFT helped. Script: `scripts/when2call_quote_check.py`.

## Other benchmark caveats

- **IFEval** used a custom script with simplified rules, not the official scorer. Use it only to compare base with SFT. The paired difference is -0.6 points strict, 95% CI -3.1 to 2.0.
- **A 30-pair hand-written probe** was also run (ambiguous ask rate 26.7% → 86.7%), but the generator was designed around the same kinds of requests, so it is not independent evidence.

## Earlier baseline

A baseline on a Mac with MLX, before training, gave 6.4 / 72.0 / 41.8 on test_id and 13.2 / 92.0 / 28.7 on test_ood (ambiguous / clear / hard negative), close to the GPU base numbers above.
