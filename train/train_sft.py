"""LoRA SFT training script for LFM2.5-1.2B-Instruct on pre-tokenized JSONL (input_ids + labels).

Usage:
  python train/train_sft.py --lr 2e-4 --epochs 1 --out checkpoints/sft_lr2e-4
  python train/train_sft.py --lr 2e-4 --max-steps 20 --out checkpoints/sft_timing_probe
"""
import argparse
import asyncio
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
try:
    import qualia  # optional experiment tracker used on the original platform
except ImportError:
    qualia = None

from train.prepare_sft import REVISION

MODEL_ID = "LiquidAI/LFM2.5-1.2B-Instruct"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]


class JsonlSFTDataset(Dataset):
    def __init__(self, path: str, max_length: int = 2048):
        self.rows = []
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                ids = r["input_ids"][:max_length]
                lbl = r["labels"][:max_length]
                self.rows.append((ids, lbl))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def make_collate_fn(pad_id: int = 0):
    def collate(batch):
        max_len = max(len(ids) for ids, _ in batch)
        # Pad to multiple of 8 for tensor core efficiency
        max_len = ((max_len + 7) // 8) * 8
        input_ids = []
        attention_mask = []
        labels = []
        for ids, lbl in batch:
            pad_n = max_len - len(ids)
            input_ids.append(ids + [pad_id] * pad_n)
            attention_mask.append([1] * len(ids) + [0] * pad_n)
            labels.append(lbl + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate


@torch.no_grad()
def evaluate_loss(model, loader, device, tool_start_id=None):
    """Return (overall_loss, clarify_loss, toolcall_loss) per unmasked token on val_loader."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    clar_loss = 0.0
    clar_tokens = 0
    call_loss = 0.0
    call_tokens = 0
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        shift_logits = out.logits[:, :-1, :]
        shift_labels = batch["labels"][:, 1:]
        valid = shift_labels != -100
        if not valid.any():
            continue
        v_losses = torch.nn.functional.cross_entropy(
            shift_logits[valid].float(),
            shift_labels[valid],
            reduction="none",
        )
        total_loss += float(v_losses.sum().item())
        total_tokens += int(v_losses.numel())
        if tool_start_id is not None:
            is_tc_start = (batch["input_ids"][:, 1:] == tool_start_id) & valid
            in_toolcall = (is_tc_start.cumsum(dim=1) > 0)[valid]
            if in_toolcall.any():
                call_loss += float(v_losses[in_toolcall].sum().item())
                call_tokens += int(in_toolcall.sum().item())
            if (~in_toolcall).any():
                clar_loss += float(v_losses[~in_toolcall].sum().item())
                clar_tokens += int((~in_toolcall).sum().item())
    model.train()
    overall = total_loss / max(1, total_tokens)
    c_loss = (clar_loss / clar_tokens) if clar_tokens > 0 else None
    t_loss = (call_loss / call_tokens) if call_tokens > 0 else None
    return overall, c_loss, t_loss


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-file", default="data/sft_train.jsonl")
    ap.add_argument("--val-file", default="data/sft_val.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="If >0, stop after this many optimizer steps")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--save-steps", default="", help="Comma-separated steps to save intermediate adapters, e.g. 50,150,300")
    ap.add_argument("--log-table", default="sft-training-metrics")
    args = ap.parse_args()

    save_steps = {int(s) for s in args.save_steps.split(",") if s.strip()}

    run_name = args.run_name or Path(args.out).name
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    train_ds = JsonlSFTDataset(args.train_file, args.max_length)
    val_ds = JsonlSFTDataset(args.val_file, args.max_length)

    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(pad_id),
        generator=gen,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(pad_id),
        num_workers=2,
        pin_memory=True,
    )

    # Verify supplied labels before training
    sample_batch = next(iter(train_loader))
    first_lbls = [t for t in sample_batch["labels"][0].tolist() if t != -100]
    decoded_lbls = tok.decode(first_lbls, skip_special_tokens=False)
    print(f"[Label check] Batch shape={tuple(sample_batch['input_ids'].shape)}, "
          f"unmasked_tokens[0]={len(first_lbls)}/{sample_batch['input_ids'].shape[1]}")
    print(f"[Label check] Decoded unmasked labels[0]: {decoded_lbls[:250]!r}", flush=True)
    assert "<|im_start|>user" not in decoded_lbls and "<|im_start|>system" not in decoded_lbls

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.bfloat16, device_map="cuda"
    )
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        target_modules=LORA_TARGETS,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    steps_per_epoch = len(train_loader) // args.grad_accum
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    print(f"[SFT] run={run_name}, train_rows={len(train_ds)}, eff_bs={args.batch_size*args.grad_accum}, "
          f"steps_per_epoch={steps_per_epoch}, total_steps={total_steps}, warmup={warmup_steps}", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    tool_start_id = tok.convert_tokens_to_ids("<|tool_call_start|>")
    tbl = qualia.table(args.log_table) if (qualia and args.log_table) else None
    init_val_loss, init_clar_loss, init_call_loss = evaluate_loss(model, val_loader, "cuda", tool_start_id)
    print(f"[SFT] step=0 val_loss={init_val_loss:.4f} (clarify={init_clar_loss:.4f}, toolcall={init_call_loss:.4f})", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    accum_loss = 0.0
    t_start = time.time()
    pbar = tqdm(total=total_steps, desc=f"sft-{run_name}")
    all_history = [
        {
            "run": run_name,
            "step": 0,
            "epoch": 0.0,
            "train_loss": None,
            "val_loss": round(init_val_loss, 5),
            "val_loss_clarify": round(init_clar_loss, 5) if init_clar_loss is not None else None,
            "val_loss_toolcall": round(init_call_loss, 5) if init_call_loss is not None else None,
            "lr": 0.0,
            "grad_norm": 0.0,
            "elapsed_sec": 0.0,
        }
    ]
    log_records = [
        {k: v for k, v in all_history[0].items() if k not in ("val_loss_clarify", "val_loss_toolcall")}
    ]

    stop = False
    for epoch in range(args.epochs):
        if stop:
            break
        for micro_idx, batch in enumerate(train_loader):
            batch = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {global_step}: {loss.item()}")
            loss.backward()
            accum_loss += float(loss.item())

            if (micro_idx + 1) % args.grad_accum == 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                lr_now = float(scheduler.get_last_lr()[0])
                elapsed = time.time() - t_start
                pbar.update(1)
                pbar.set_postfix(loss=f"{accum_loss:.4f}", lr=f"{lr_now:.1e}")

                if global_step % 10 == 0 or global_step == 1 or global_step in save_steps or global_step == total_steps:
                    rec = {
                        "run": run_name,
                        "step": global_step,
                        "epoch": round(global_step / max(1, steps_per_epoch), 3),
                        "train_loss": round(accum_loss, 5),
                        "val_loss": None,
                        "val_loss_clarify": None,
                        "val_loss_toolcall": None,
                        "lr": lr_now,
                        "grad_norm": round(grad_norm, 4),
                        "elapsed_sec": round(elapsed, 2),
                    }
                    need_eval = (
                        (args.eval_every > 0 and global_step % args.eval_every == 0)
                        or global_step in save_steps
                        or global_step == total_steps
                    )
                    if need_eval:
                        vl, vcl, vtc = evaluate_loss(model, val_loader, "cuda", tool_start_id)
                        rec["val_loss"] = round(vl, 5)
                        rec["val_loss_clarify"] = round(vcl, 5) if vcl is not None else None
                        rec["val_loss_toolcall"] = round(vtc, 5) if vtc is not None else None
                        print(
                            f"\n[SFT] step={global_step}/{total_steps} train_loss={accum_loss:.4f} "
                            f"val_loss={vl:.4f} (clarify={vcl:.4f}, toolcall={vtc:.4f}) elapsed={elapsed:.1f}s",
                            flush=True,
                        )
                    all_history.append(rec)
                    tbl_rec = {k: v for k, v in rec.items() if k not in ("val_loss_clarify", "val_loss_toolcall")}
                    log_records.append(tbl_rec)
                    if tbl is not None and (len(log_records) >= 6 or global_step == total_steps):
                        try:
                            await tbl.write(
                                log_records,
                                row_ids=[f"{run_name}_step{r['step']}" for r in log_records],
                            )
                        except Exception as e:
                            print(f"\n[WARN] qualia.table write failed at step {global_step}: {e}", flush=True)
                        log_records = []

                if global_step in save_steps and global_step < total_steps:
                    ckpt_dir = out_dir / f"step_{global_step}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(ckpt_dir)
                    tok.save_pretrained(ckpt_dir)
                    (out_dir / "loss_history.json").write_text(json.dumps(all_history, indent=2))
                    print(f"[SFT] Saved intermediate checkpoint to {ckpt_dir}", flush=True)

                accum_loss = 0.0
                if global_step >= total_steps:
                    stop = True
                    break

    pbar.close()
    total_elapsed = time.time() - t_start
    sec_per_step = total_elapsed / max(1, global_step)

    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    meta = {
        "run_name": run_name,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "git_commit": git_commit(),
        "args": vars(args),
        "init_val_loss": round(init_val_loss, 5),
        "total_steps": global_step,
        "steps_per_epoch": steps_per_epoch,
        "elapsed_sec": round(total_elapsed, 2),
        "sec_per_step": round(sec_per_step, 3),
        "est_1epoch_sec": round(sec_per_step * steps_per_epoch, 1),
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "loss_history.json").write_text(json.dumps(all_history, indent=2))
    print("\n[SFT Done]", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
