"""Train an attention-based CNN steganalyser on ALASKA2.

Example:
    python train.py --data-root data/alaska2 --model srm_cbam --epochs 30 --crop 256
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from steganalysis.data import ALGORITHMS, AlaskaDataset, AlaskaIndex, save_split, split_ids
from steganalysis.metrics import best_threshold, classification_report
from steganalysis.model import build_model, count_parameters
from steganalysis.utils import pick_device


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True, help="folder containing Cover/ JMiPOD/ JUNIWARD/ UERD/")
    p.add_argument("--algorithms", nargs="+", default=list(ALGORITHMS))
    p.add_argument("--model", default="srm_cbam", choices=["srm_cbam", "effnet_cbam"])
    p.add_argument("--width", type=int, default=32, help="base channel width for srm_cbam")
    p.add_argument("--no-pretrained", action="store_true", help="effnet_cbam: start from random weights")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16, help="images per batch (cover+stego counted separately)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--crop", type=int, default=None, help="random training crop size (multiple of 8); full image if unset")
    p.add_argument("--limit", type=int, default=None, help="use only the first N image ids (quick experiments)")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="runs/exp")
    p.add_argument("--resume", default=None, help="checkpoint to resume from")
    p.add_argument("--time-limit-hours", type=float, default=None,
                   help="stop and save before this wall-clock budget runs out (Kaggle sessions end at 12 h)")
    p.add_argument("--log-every", type=int, default=200, help="steps between log lines when there is no progress bar")
    return p.parse_args(argv)


@torch.no_grad()
def predict_loader(model, loader, device, desc="eval"):
    model.eval()
    probs, labels, kinds = [], [], []
    for x, y, k in tqdm(loader, desc=desc, leave=False, disable=not sys.stderr.isatty()):
        logits = model(x.to(device, non_blocking=True))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(y.numpy())
        kinds.extend(k)
    return np.concatenate(probs), np.concatenate(labels), kinds


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * t))


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)

    index = AlaskaIndex.build(args.data_root, tuple(args.algorithms), limit=args.limit)
    split = split_ids(index.ids, args.val_frac, args.test_frac, args.seed)
    save_split(split, out / "split.json")
    print(f"ids: train={len(split['train'])} val={len(split['val'])} test={len(split['test'])} | device={device}")

    train_ds = AlaskaDataset(index, split["train"], mode="train", crop=args.crop, augment=True, seed=args.seed)
    val_ds = AlaskaDataset(index, split["val"], mode="balanced")
    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                          pin_memory=pin, drop_last=True, persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)

    kwargs = {"pretrained": not args.no_pretrained} if args.model == "effnet_cbam" else {"width": args.width}
    net = build_model(args.model, **kwargs).to(device)
    print(f"model={args.model} params={count_parameters(net):,}")
    # Use every GPU (e.g. Kaggle's T4 x2). `net` stays the unwrapped model for saving.
    model = nn.DataParallel(net) if device.type == "cuda" and torch.cuda.device_count() > 1 else net
    if model is not net:
        print(f"DataParallel over {torch.cuda.device_count()} GPUs")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = vars(args) | {"width": args.width}
    start_epoch, best, history = 0, -1.0, []
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start_epoch, best, history = ckpt["epoch"] + 1, ckpt.get("best", -1.0), ckpt.get("history", [])
        print(f"resumed after epoch {ckpt['epoch'] + 1} (best wAUC {best:.4f})")

    steps_per_epoch = len(train_dl)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    run_start = time.time()
    deadline = run_start + args.time_limit_hours * 3600 if args.time_limit_hours else None
    tty = sys.stderr.isatty()

    threshold = 0.5

    def save(path: Path, epoch_done: int, best_score: float) -> None:
        torch.save({"model": net.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch_done,
                    "best": best_score, "history": history, "config": config,
                    "threshold": threshold}, path)

    last_epoch_s = 0.0
    for epoch in range(start_epoch, args.epochs):
        if deadline and time.time() + last_epoch_s > deadline:
            print(f"time limit: not enough time left for epoch {epoch + 1}; stopping. Resume with --resume {out / 'last.pt'}")
            break
        train_ds.set_epoch(epoch)
        model.train()
        t0, running, seen = time.time(), 0.0, 0
        stopped = False
        bar = tqdm(train_dl, desc=f"epoch {epoch + 1}/{args.epochs}", disable=not tty)
        for i, (x, y, _) in enumerate(bar):
            if deadline and time.time() > deadline:
                stopped = True
                break
            step = epoch * steps_per_epoch + i
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, warmup_steps, args.lr)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            running += loss.item() * len(y)
            seen += len(y)
            if tty:
                bar.set_postfix(loss=f"{running / seen:.4f}", lr=f"{opt.param_groups[0]['lr']:.2e}")
            elif (i + 1) % args.log_every == 0 or i + 1 == steps_per_epoch:
                rate = (i + 1) / (time.time() - t0)
                print(f"epoch {epoch + 1} step {i + 1}/{steps_per_epoch} loss={running / seen:.4f} "
                      f"lr={opt.param_groups[0]['lr']:.2e} {rate:.2f} it/s "
                      f"eta {(steps_per_epoch - i - 1) / rate / 60:.0f} min", flush=True)

        if stopped:
            # Partial epoch: save weights but mark the epoch as not done, so --resume repeats it.
            save(out / "last.pt", epoch - 1, best)
            print(f"time limit reached mid-epoch {epoch + 1}; saved {out / 'last.pt'}. Resume with --resume.")
            break

        probs, labels, _ = predict_loader(model, val_dl, device, "val")
        threshold = best_threshold(labels, probs) if len(set(labels.tolist())) == 2 else 0.5
        val = classification_report(labels, probs, threshold)
        rec = {"epoch": epoch + 1, "train_loss": running / max(seen, 1), "time_s": round(time.time() - t0, 1),
               "threshold": threshold, **{f"val_{k}": v for k, v in val.items()}}
        history.append(rec)
        last_epoch_s = time.time() - t0
        print(f"epoch {epoch + 1} done in {last_epoch_s / 60:.1f} min: loss={rec['train_loss']:.4f} val_acc={val['accuracy']:.4f} "
              f"val_auc={val.get('auc', float('nan')):.4f} val_wauc={val.get('weighted_auc', float('nan')):.4f} "
              f"threshold={threshold:.3f}")

        score = val.get("weighted_auc", val["accuracy"])
        save(out / "last.pt", epoch, max(best, score))
        if score > best:
            best = score
            save(out / "best.pt", epoch, best)
            print(f"  new best wAUC {best:.4f} -> {out / 'best.pt'}")
        (out / "history.json").write_text(json.dumps(history, indent=2))

    if best < 0:
        print("no epoch finished, so there is no best.pt yet.")
    else:
        print(f"done. best val wAUC {best:.4f}. Evaluate with: python evaluate.py --checkpoint {out / 'best.pt'}")


if __name__ == "__main__":
    main()
