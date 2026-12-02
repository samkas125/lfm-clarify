# Method

## Dataset

The generator (`gen/`) samples a synthetic user: contacts, calendar, files and saved places. It plants one ambiguity and emits a group of linked requests with the same `group_id`.

| Variant | Example | Right behaviour |
|---|---|---|
| ambiguous | "Text Alex..." with two Alexes | ask |
| clear | "Text Alex Rivera..." | act |
| hard_negative | "Text Alex..." with one Alex, or "a table for the four of us" | act |

Three kinds of ambiguity: **referent** (which person, meeting, file or restaurant), **missing value** (no date, amount or time), and **real-world entity** (Springfield). Unrelated name collisions appear in the contexts too, so "there is a duplicate somewhere" is not a usable shortcut.

| Split | Rows | Held out from train |
|---|---|---|
| train | 10,455 | - |
| val | 551 | nothing (same templates and names) |
| val_para | 551 | wording: val requests lightly paraphrased by Qwen2.5-7B-Instruct |
| test_id | 689 | request templates and contact names |
| test_ood | 688 | tool domains (smart home, rides) and contact names |

An audit of an earlier version found unchecked arguments, past-dated events and wrong labels. The dataset was rebuilt before any training.

## Evaluation episode

1. The model sees the context, the tools and the request.
2. If it asks, a **rule-based simulated user** replies. It gives the missing detail only if the question is on target.
3. The final tool call is checked against the answer key (`gen/check.py`).

| Outcome | Reward |
|---|---|
| Correct single call (after an on-target question, if ambiguous) | +1.0 |
| Wrong call, or any call on an ambiguous request without an on-target question | -1.0 (-1.5 if irreversible) |
| False refusal | -0.5 |
| Needless question on a clear request | -0.3 |
| Each further question | -0.1 |
| Asked, then never called | 0.0 |
| Malformed or multiple calls | -1.0 |

On val, the best policy without access to the answers scores -0.19 and an oracle scores +1.0 (`tests/test_episode.py`). The reward was used for scoring and model selection, not for RL.

## Training

Supervised fine-tuning with LoRA in a plain PyTorch + PEFT loop.

| Setting | Value |
|---|---|
| Base model | LiquidAI/LFM2.5-1.2B-Instruct, revision `b9d816ab` |
| LoRA | r=16, alpha=32, dropout 0, on attention, convolution and MLP layers (92 modules) |
| Data | 10,455 templated rows, loss on assistant tokens only |
| Optimizer | AdamW, lr 2e-4, cosine with 5% warmup, weight decay 0.01 |
| Length | 1 epoch, 653 steps, batch 16, seed 42 |
| Hardware | one A100-SXM4-80GB, 14.3 minutes |

For ambiguous rows the target is two turns: the question, then the tool call after the user's answer.

## Model selection

Three checkpoints were scored on `val_para`, and the one with the highest mean reward was chosen before any fine-tuned model was run on a test set. The base model had already been run on test_id to compare the GPU setup with an earlier Mac baseline.

| Checkpoint | Ambiguous | Clear | Hard negative | Mean reward |
|---|---|---|---|---|
| **lr 2e-4, final** | 92.5 | 92.0 | 89.4 | **+0.834** |
| lr 1e-4, step 300 | 91.0 | 90.0 | 90.1 | +0.813 |
| lr 1e-4, final | 89.0 | 91.5 | 88.1 | +0.793 |

DPO and GRPO were planned but skipped, because SFT already did well on the dev set.
