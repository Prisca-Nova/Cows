"""
Evaluation script: Rank-1 accuracy + Rejection logic (Step 2 & 3).

What this does:
  1. Builds a gallery of embeddings from known cows (train split)
  2. Evaluates Rank-1 accuracy on test queries (known cows)
  3. Sweeps Euclidean distance threshold τ to find optimal rejection boundary
  4. Measures False Acceptance Rate (FAR) against "unknown" cow queries

Usage:
    python evaluate.py
    python evaluate.py --checkpoint ../checkpoints/best_model.pth --threshold 1.0
    python evaluate.py --unknown_cow_ids 050 051 052  # treat these as unknown
"""

import os
import sys
import argparse
import json

import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))
from dataset import CowDataset, build_transforms
from model import CowIDModel, EmbeddingNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",  default=os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_model.pth"))
    p.add_argument("--data_root",   default=os.path.join(os.path.dirname(__file__), "..", "data"))
    p.add_argument("--embed_dim",   type=int, default=512)
    p.add_argument("--img_size",    type=int, default=224)
    p.add_argument("--batch_size",  type=int, default=64)
    p.add_argument("--workers",     type=int, default=0)
    p.add_argument("--threshold",   type=float, default=None,
                   help="Fixed Euclidean distance threshold for rejection. "
                        "If None, sweeps thresholds and reports best.")
    p.add_argument("--unknown_cow_ids", nargs="+", default=None,
                   help="Cow IDs to treat as 'unknown' for FAR measurement. "
                        "E.g. --unknown_cow_ids 050 051. If None, uses held-out test cows.")
    return p.parse_args()


# ── Embedding extraction ───────────────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(model, loader, device):
    """Returns (embeddings, labels) as numpy arrays."""
    model.eval()
    all_emb, all_lbl = [], []
    for imgs, labels in tqdm(loader, desc="Extracting embeddings", leave=False):
        imgs = imgs.to(device)
        emb = model.backbone(imgs)
        all_emb.append(emb.cpu().numpy())
        all_lbl.append(labels.numpy())
    return np.concatenate(all_emb), np.concatenate(all_lbl)


# ── Gallery building ───────────────────────────────────────────────────────────

def build_gallery(embeddings, labels):
    """
    Average-pool all training embeddings per class to form one gallery
    centroid per cow, then re-normalise.

    Returns:
        gallery_emb: (num_classes, embed_dim) L2-normalised centroids
        gallery_labels: (num_classes,) class indices
    """
    unique_labels = np.unique(labels)
    centroids, centroid_labels = [], []
    for lbl in unique_labels:
        mask = labels == lbl
        centroid = embeddings[mask].mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-8  # re-normalise
        centroids.append(centroid)
        centroid_labels.append(lbl)
    return np.stack(centroids), np.array(centroid_labels)


# ── Rank-1 accuracy ────────────────────────────────────────────────────────────

def rank1_accuracy(query_emb, query_labels, gallery_emb, gallery_labels):
    """
    For each query, find nearest gallery centroid by Euclidean distance.
    Returns Rank-1 accuracy and per-query distances to nearest match.
    """
    # Euclidean distances: (num_queries, num_gallery)
    diff = query_emb[:, None, :] - gallery_emb[None, :, :]   # (Q, G, D)
    dists = np.linalg.norm(diff, axis=2)                      # (Q, G)

    nearest_idx = dists.argmin(axis=1)                        # (Q,)
    predicted_labels = gallery_labels[nearest_idx]
    nearest_dists = dists[np.arange(len(query_emb)), nearest_idx]

    correct = (predicted_labels == query_labels)
    rank1 = correct.mean()
    return rank1, nearest_dists, correct


# ── Threshold sweep ────────────────────────────────────────────────────────────

def sweep_threshold(known_dists, known_correct, unknown_dists, thresholds):
    """
    For each threshold τ:
      - A query is ACCEPTED if dist < τ, else REJECTED
      - True Acceptance: known query accepted AND correct
      - False Rejection: known query rejected
      - False Acceptance: unknown query accepted

    Returns list of result dicts.
    """
    results = []
    for tau in thresholds:
        # Known queries
        known_accepted = known_dists < tau
        true_accept = (known_accepted & known_correct).sum()
        false_reject = (~known_accepted).sum()
        known_total = len(known_dists)

        # Unknown queries (all acceptances are false)
        if unknown_dists is not None and len(unknown_dists) > 0:
            unknown_accepted = unknown_dists < tau
            false_accept = unknown_accepted.sum()
            far = false_accept / len(unknown_dists)
        else:
            false_accept = 0
            far = float("nan")

        recall = true_accept / known_total  # proportion of known cows correctly accepted
        results.append({
            "threshold": tau,
            "rank1_accepted": float(true_accept / max(known_accepted.sum(), 1)),
            "recall": float(recall),
            "false_reject_rate": float(false_reject / known_total),
            "false_accept_rate": float(far),
            "false_accept_count": int(false_accept),
        })
    return results


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load checkpoint ────────────────────────────────────────────────────────
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    num_classes = ckpt["num_classes"]
    embed_dim   = ckpt.get("embed_dim", args.embed_dim)
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {int(k): v for k, v in ckpt["idx_to_class"].items()}

    model = CowIDModel(num_classes=num_classes, embed_dim=embed_dim,
                       pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"  Loaded epoch {ckpt['epoch']} | val_acc={ckpt['val_acc']:.4f}")

    known_cow_ids = list(class_to_idx.keys())

    # ── Gallery: embed training split ─────────────────────────────────────────
    print("\nBuilding gallery from train split...")
    train_ds = CowDataset(args.data_root, split="train",
                          img_size=args.img_size, cow_ids=known_cow_ids)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=False, num_workers=args.workers)
    train_emb, train_lbl = extract_embeddings(model, train_loader, device)
    gallery_emb, gallery_labels = build_gallery(train_emb, train_lbl)
    print(f"  Gallery: {len(gallery_labels)} centroids")

    # ── Query: test split (known cows) ────────────────────────────────────────
    print("\nEvaluating on test split (known cows)...")
    test_ds = CowDataset(args.data_root, split="test",
                         img_size=args.img_size, cow_ids=known_cow_ids)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.workers)
    test_emb, test_lbl = extract_embeddings(model, test_loader, device)

    rank1, known_dists, known_correct = rank1_accuracy(
        test_emb, test_lbl, gallery_emb, gallery_labels)
    print(f"\n  Rank-1 Accuracy (no threshold): {rank1:.4f}  ({rank1*100:.2f}%)")
    print(f"  Nearest-match distance — mean: {known_dists.mean():.4f}, "
          f"std: {known_dists.std():.4f}, "
          f"max: {known_dists.max():.4f}")

    # ── Unknown queries (FAR measurement) ─────────────────────────────────────
    unknown_dists = None
    if args.unknown_cow_ids:
        print(f"\nBuilding unknown queries from cow IDs: {args.unknown_cow_ids}")
        try:
            unk_ds = CowDataset(args.data_root, split="test",
                                img_size=args.img_size, cow_ids=args.unknown_cow_ids)
            unk_loader = DataLoader(unk_ds, batch_size=args.batch_size,
                                    shuffle=False, num_workers=args.workers)
            unk_emb, _ = extract_embeddings(model, unk_loader, device)
            # Distances to nearest gallery centroid (all are false if accepted)
            diff = unk_emb[:, None, :] - gallery_emb[None, :, :]
            unknown_dists = np.linalg.norm(diff, axis=2).min(axis=1)
            print(f"  Unknown queries: {len(unknown_dists)}")
            print(f"  Distance to nearest known — mean: {unknown_dists.mean():.4f}, "
                  f"min: {unknown_dists.min():.4f}")
        except RuntimeError as e:
            print(f"  Could not load unknown cows: {e}")
    else:
        print("\nNo --unknown_cow_ids provided. FAR cannot be measured.")
        print("Tip: re-run with --unknown_cow_ids <cow_id> ... to test rejection.")

    # ── Threshold sweep ────────────────────────────────────────────────────────
    thresholds = np.arange(0.2, 2.5, 0.05)
    results = sweep_threshold(known_dists, known_correct, unknown_dists, thresholds)

    print("\n── Threshold sweep ──────────────────────────────────────────────────")
    print(f"{'τ':>6}  {'Rank-1(acc)':>11}  {'Recall':>8}  {'FRR':>8}  {'FAR':>8}")
    for r in results:
        far_str = f"{r['false_accept_rate']:.4f}" if not np.isnan(r['false_accept_rate']) else "  N/A  "
        print(f"{r['threshold']:6.2f}  {r['rank1_accepted']:11.4f}  "
              f"{r['recall']:8.4f}  {r['false_reject_rate']:8.4f}  {far_str:>8}")

    # Recommend threshold: maximise recall while keeping FAR < 5%
    if unknown_dists is not None:
        good = [r for r in results if r['false_accept_rate'] < 0.05]
        if good:
            best = max(good, key=lambda r: r['recall'])
            print(f"\nRecommended τ (FAR < 5%): {best['threshold']:.2f} "
                  f"| Recall={best['recall']:.4f} "
                  f"| FAR={best['false_accept_rate']:.4f}")

    # Fixed threshold evaluation
    if args.threshold is not None:
        tau = args.threshold
        mask_accept = known_dists < tau
        acc_if_accepted = known_correct[mask_accept].mean() if mask_accept.any() else 0.0
        recall = (known_dists[known_correct] < tau).mean()
        print(f"\nFixed threshold τ={tau:.2f}:")
        print(f"  Rank-1 accuracy (accepted queries): {acc_if_accepted:.4f}")
        print(f"  Recall (known cows accepted+correct): {recall:.4f}")
        if unknown_dists is not None:
            far = (unknown_dists < tau).mean()
            print(f"  False Acceptance Rate: {far:.4f}  ({far*100:.2f}%)")

    # Save results
    out_path = os.path.join(os.path.dirname(args.checkpoint), "evaluation_results.json")
    with open(out_path, "w") as f:
        json.dump({
            "rank1_no_threshold": float(rank1),
            "known_dist_mean": float(known_dists.mean()),
            "known_dist_std": float(known_dists.std()),
            "threshold_sweep": results,
        }, f, indent=2)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
