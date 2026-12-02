# Reproduce

Run everything from the repository root.

## Without a GPU (standard library only)

```bash
python scripts/build_dataset.py --seed 0
(cd data && shasum -a 256 -c SHA256SUMS)
python tests/test_check.py
python tests/test_episode.py
python scripts/recompute_results.py
python scripts/make_figures.py
```

The dataset rebuilt byte-for-byte on Python 3.12 and 3.13.

## Training (one CUDA GPU)

Install the packages in `requirements.txt`, the full lock file from the GPU machine.

```bash
python train/prepare_sft.py --split train --out data/sft_train.jsonl
python train/prepare_sft.py --split val --out data/sft_val.jsonl
python train/train_sft.py --lr 2e-4 --epochs 1 --batch-size 16 --grad-accum 1 --out checkpoints/sft_lr2e-4
```

## Evaluation

```bash
# main test sets; leave out --adapter-path for the base model
python eval/eval_hf.py --split test_id  --adapter-path checkpoints/sft_lr2e-4 --out results/new/sft_test_id.jsonl
python eval/eval_hf.py --split test_ood --adapter-path checkpoints/sft_lr2e-4 --out results/new/sft_test_ood.jsonl
python eval/eval_hf.py --split test_id --base-prompt instructed --out results/new/instructed_test_id.jsonl
python eval/eval_ifeval.py --adapter-path checkpoints/sft_lr2e-4 --out results/new/ifeval_sft.jsonl
```

NoisyToolBench and When2Call need their own data first:

| File | Source |
|---|---|
| `external/noisytoolbench/{IMR,IMKI}.json` | [learning_to_ask](https://github.com/Mysterchan/learning_to_ask), `data/test instruction/` |
| `external/when2call/when2call_test_mcq.jsonl` | [nvidia/When2Call](https://huggingface.co/datasets/nvidia/When2Call), `test/` |
| `external/when2call/ref_additional_metrics.py` | [NVIDIA/When2Call](https://github.com/NVIDIA/When2Call), `evaluation/mcq/lm_eval_harness/when2call/additional_metrics.py` |

`eval/eval_mlx.py` and `eval/when2call_mcq.py` run on Apple silicon with `mlx-lm`.

## Notes

- `eval_hf.py` merges the adapter into the weights before generating.
- With transformers 5.23.0, batched `generate()` with the cache on crashed for this model on our GPU machine. `train/generate_utils.py` is the decode loop used instead.
- These scripts were moved into folders after the GPU runs. Import paths changed and the logic did not. The GPU scripts have not been rerun since the move.
- Do not load the raw JSONL into Hugging Face `datasets`: nested tool schemas can be padded with `None`. Use the Hub version.
