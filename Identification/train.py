"""
Training script: ResNet-50 + ArcFace for cattle identification.

Usage:
    python train.py
    python train.py --epochs 30 --batch_size 32 --embed_dim 512 --lr 0.01
    python train.py --wandb --wandb_project cows2021 --run_name resnet50-arcface

The best model checkpoint is saved to checkpoints/best_model.pth
"""

import os
import sys
import argparse
import json
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from dataset import CowDataset
from model import CowIDModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root",   default=os.path.join(os.path.dirname(__file__), "..", "data"))
    p.add_argument("--save_dir",    default=os.path.join(os.path.dirname(__file__), "..", "checkpoints"))
    p.add_argument("--epochs",      type=int,   default=30)
    p.add_argument("--batch_size",  type=int,   default=32)
    p.add_argument("--embed_dim",   type=int,   default=512)
    p.add_argument("--lr",          type=float, default=0.01)
    p.add_argument("--weight_decay",type=float, default=5e-4)
    p.add_argument("--s",           type=float, default=64.0,  help="ArcFace scale")
    p.add_argument("--m",           type=float, default=0.5,   help="ArcFace margin (radians)")
    p.add_argument("--img_size",    type=int,   default=224)
    p.add_argument("--workers",     type=int,   default=0,     help="DataLoader workers (0=main process)")
    p.add_argument("--no_pretrain", action="store_true",       help="Disable ImageNet pretrained weights")
    p.add_argument("--holdout_ids", nargs="+", default=[],
                   help="Cow IDs to exclude from training (reserved as unknowns for FAR evaluation). "
                        "E.g. --holdout_ids 314 315 316")
    p.add_argument("--wandb",         action="store_true", help="Enable Weights & Biases logging")
    p.add_argument("--wandb_project", default="cows2021",  help="W&B project name")
    p.add_argument("--run_name",      default=None,        help="W&B run name")
    return p.parse_args()


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits, _ = model(imgs, labels)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits, _ = model(imgs, labels)
        loss = criterion(logits, labels)

        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)

    return total_loss / total, correct / total


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Weights & Biases ──────────────────────────────────────────────────────
    if args.wandb:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            config={
                "epochs":       args.epochs,
                "batch_size":   args.batch_size,
                "embed_dim":    args.embed_dim,
                "lr":           args.lr,
                "weight_decay": args.weight_decay,
                "arcface_s":    args.s,
                "arcface_m":    args.m,
                "img_size":     args.img_size,
                "holdout_ids":  args.holdout_ids,
            },
        )
        print(f"W&B run: {wandb.run.url}")

    # ── Datasets ──────────────────────────────────────────────────────────────
    print("Loading datasets...")

    # Determine known cow IDs (exclude holdout set)
    import json
    with open(os.path.join(args.data_root, "single_train_valid_test_splits.json")) as f:
        all_cow_ids = sorted(json.load(f).keys())
    holdout_set = set(args.holdout_ids)
    known_ids = [c for c in all_cow_ids if c not in holdout_set]
    if holdout_set:
        print(f"  Holding out {len(holdout_set)} cows as unknowns: {sorted(holdout_set)}")

    train_ds = CowDataset(args.data_root, split="train", img_size=args.img_size,
                          cow_ids=known_ids if known_ids else None)
    valid_ds = CowDataset(args.data_root, split="valid", img_size=args.img_size,
                          cow_ids=known_ids if known_ids else None)
    print(f"  Train: {len(train_ds)} images, {train_ds.num_classes} classes")
    print(f"  Valid: {len(valid_ds)} images, {valid_ds.num_classes} classes")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=device.type == "cuda")
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=device.type == "cuda")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = CowIDModel(
        num_classes=train_ds.num_classes,
        embed_dim=args.embed_dim,
        pretrained=not args.no_pretrain,
        s=args.s,
        m=args.m,
    ).to(device)

    # ── Optimiser & scheduler ─────────────────────────────────────────────────
    # Use different LR for backbone (fine-tune) vs head (train from scratch)
    backbone_params = list(model.backbone.parameters())
    head_params = list(model.head.parameters())
    optimizer = optim.SGD([
        {"params": backbone_params, "lr": args.lr * 0.1},
        {"params": head_params,     "lr": args.lr},
    ], momentum=0.9, weight_decay=args.weight_decay)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_acc = 0.0
    history = []

    print(f"\nStarting training for {args.epochs} epochs...\n")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, valid_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"Val loss {val_loss:.4f} acc {val_acc:.4f} | "
              f"{elapsed:.1f}s")

        if args.wandb:
            import wandb
            wandb.log({
                "epoch":      epoch,
                "train/loss": train_loss,
                "train/acc":  train_acc,
                "val/loss":   val_loss,
                "val/acc":    val_acc,
                "lr_backbone": optimizer.param_groups[0]["lr"],
                "lr_head":     optimizer.param_groups[1]["lr"],
            })

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss,     "val_acc": val_acc,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "num_classes": train_ds.num_classes,
                "embed_dim": args.embed_dim,
                "class_to_idx": train_ds.class_to_idx,
                "idx_to_class": train_ds.idx_to_class,
                "holdout_ids": sorted(holdout_set),
            }, os.path.join(args.save_dir, "best_model.pth"))
            print(f"  *** New best: val_acc={val_acc:.4f} — checkpoint saved ***")
            if args.wandb:
                import wandb
                wandb.run.summary["best_val_acc"] = val_acc
                wandb.run.summary["best_epoch"]   = epoch

    # Save training history
    with open(os.path.join(args.save_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")
    print(f"Checkpoint saved to: {args.save_dir}/best_model.pth")

    if args.wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
