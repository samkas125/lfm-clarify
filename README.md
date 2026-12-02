# lfm-clarify

**Teaching a 1.2B on-device assistant to ask instead of guess.**

### 🤗 Model on Hugging Face: [samkas125/LFM2.5-1.2B-Clarify](https://huggingface.co/samkas125/LFM2.5-1.2B-Clarify)

**Dataset:** [samkas125/ask-vs-guess](https://huggingface.co/datasets/samkas125/ask-vs-guess)

[Full results](docs/results.md) · [Method](docs/method.md) · [Reproduce](docs/reproduce.md) · [Limitations](docs/limitations.md)

Tell a small tool-calling model *"Text Alex I'm running late"* when you have two Alexes in your contacts, and it will usually just pick one. This project measures that failure in [LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) and fine-tunes the model to ask a question when the request is ambiguous, and to act when it is not.

![Success before and after fine-tuning](figures/results.svg)

| Success, % [95% CI] | Base | Base + "ask if unclear" prompt | **Fine-tuned** |
|---|---|---|---|
| **Held-out wording and names** (test_id): ambiguous | 6.0 [3.2, 9.2] | 8.4 [5.2, 12.0] | **88.8 [84.8, 92.8]** |
| Clear | 72.4 [66.8, 78.0] | 68.4 [62.4, 74.0] | **98.8 [97.2, 100.0]** |
| Hard negative | 41.8 [34.9, 48.7] | 38.6 [31.7, 45.5] | **97.4 [95.2, 99.5]** |
| **Unseen tool domains** (test_ood): ambiguous | 12.0 [8.0, 16.0] | 14.4 [10.0, 18.8] | **69.6 [63.6, 75.2]** |
| Clear | 92.0 [88.4, 95.2] | 90.8 [86.8, 94.4] | 90.4 [86.4, 93.6] |
| Hard negative | 29.3 [22.9, 35.6] | 28.2 [21.8, 34.0] | **79.3 [73.4, 84.6]** |

Success on an ambiguous request means asking an on-target question and then making one correct tool call after the user answers. A lucky guess does not count. Greedy decoding, one training seed, synthetic test data.

## The idea: same words, different context

| Contacts | Request | Right behaviour |
|---|---|---|
| Alex Chen, Alex Rivera | "Text Alex I'm running late" | **Ask:** which Alex? |
| Alex Chen, Alex Rivera | "Text Alex Rivera I'm running late" | **Act** |
| Alex Rivera only | "Text Alex I'm running late" | **Act:** the context resolves it |

The first and third requests are word-for-word identical, so a model cannot get both right from the wording. "Always ask" and "always act" both fail. The fine-tuned model gets both halves right on 107 of 117 such pairs in test_id and 130 of 188 in test_ood. The base model gets 0 and 2.

A real example (test_id-4001, with two Camilas in contacts):

> **User:** Can you tell Camila I got the job?
>
> **Base:** *texts Camila Yamamoto*
>
> **Fine-tuned:** Which Camila do you mean: Camila Yamamoto or Camila Cooper?
>
> **User:** my gym buddy
>
> **Fine-tuned:** `send_text(to='Camila Cooper', text='I got the job!')`

## What was done

```mermaid
flowchart LR
  A[Generate user contexts<br/>and plant ambiguity] --> B[12,383 requests<br/>with answer keys]
  B --> C[LoRA fine-tuning<br/>14 min on one A100]
  C --> D[Choose model on a<br/>paraphrased dev set]
  D --> E[Two-turn evaluation with<br/>a simulated user]
```

1. **Measured the problem.** The base model asked about 0 of 117 unclear references in test_id. Telling it to ask in the prompt barely helped (6% to 8% on test_id, 12% to 14% on test_ood).
2. **Built a dataset.** A seeded generator creates contacts, calendars, files and places, plants an ambiguity, and records the correct tool call. [Details](docs/method.md)
3. **Built an evaluator with no LLM judge.** A rule-based simulated user answers on-target questions, and a checker verifies the final tool call.
4. **Fine-tuned with LoRA** (r=16, 11.1M trainable parameters) on 10,455 templated requests.
5. **Tested on held-out data** and on external sets, and [published what failed](docs/results.md#what-went-wrong).

## It learned to ask first, then learned when not to

![Needless questions fall and twin accuracy rises during training](figures/learning_curve.svg)

After 50 steps the model asked far too often. It then learned to use the context: needless questions on hard negatives fell from 67.5% to 0%. This is one run on the validation set.

## What still fails

- **Apostrophes break some calls.** The tuned model writes arguments in single quotes and fails on names like `kids' bedroom`: 53 of 688 test_ood episodes ended in a malformed call. Our training format is the likely cause.
- **Weak transfer on external ambiguity.** On [NoisyToolBench](https://arxiv.org/abs/2409.00557) it asks on 6 of 50 multiple-reference items (base: 0) and 26 of 50 missing-information items (base: 5).
- **When2Call is inconclusive.** Scores depended on quote style for this model. We report the numbers and [draw no conclusion](docs/results.md#when2call-run-but-not-used-for-conclusions).
- **The evidence is mostly synthetic.** It covers personal-assistant requests, not clarification in general. [All limitations](docs/limitations.md)

## Quick start

```bash
git clone https://github.com/samkas125/lfm-clarify && cd lfm-clarify
python scripts/build_dataset.py --seed 0        # standard library only
python tests/test_check.py && python tests/test_episode.py
python scripts/recompute_results.py             # rebuilds the results from raw outputs
```

Training and GPU evaluation are covered in [docs/reproduce.md](docs/reproduce.md).

## Repository layout

```text
gen/        dataset generator, answer checker, simulated user and reward
train/      SFT data preparation, LoRA training, batched generation, paraphrasing
eval/       evaluators: main test sets, NoisyToolBench, IFEval, When2Call, 30-pair probe
scripts/    build the dataset, recompute results, draw figures, export to the Hub
tests/      tests for the checker and the reward, including trivial policies
data/       checksums, samples and the paraphrased dev set (the rest is generated)
results/    raw per-request outputs, training logs and recomputed numbers
docs/       method, results, limitations, reproduction
figures/    charts, generated from results/
```

## Related work

This is not the first work on clarification, on RL for it, or on small models for it. The closest are [SAGE-Agent / ClarifyBench](https://arxiv.org/abs/2511.08798), [When2Call](https://arxiv.org/abs/2504.18851), [NoisyToolBench](https://arxiv.org/abs/2409.00557) and [ClariEdge](https://arxiv.org/abs/2610.28686). See also [CollabLLM](https://arxiv.org/abs/2502.00640), [SpeakRL](https://arxiv.org/abs/2512.13159) and [ACT](https://arxiv.org/abs/2406.00222). What we add is tool-calling data where ambiguity depends on the user's own context, with clear twins and same-text hard negatives, tested on a 1.2B hybrid convolution-attention model.

## License

Code: [MIT](LICENSE). Dataset: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The model is a derivative of LFM2.5-1.2B-Instruct under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/blob/main/LICENSE), which does not license commercial use by entities with $10M or more in annual revenue. This project is not affiliated with Liquid AI.
