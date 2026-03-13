"""
PyTorch Dataset for OpenCows2021 identification.

Data layout on disk:
    data/RGB/{cow_id}/{session_id}/{image}.jpg

Split JSON:
    data/single_train_valid_test_splits.json
    The JSON only populates the 'train' key; valid/test are empty.
    We therefore do our own deterministic 70/15/15 split per cow.
"""

import os
import json
import random
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T


def build_transforms(split: str, img_size: int = 224):
    if split == "train":
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.3, contrast=0.2, saturation=0.2),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    else:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])


def _split_filenames(filenames, train_frac=0.70, valid_frac=0.15, seed=42):
    """Deterministically split a list of filenames into train/valid/test."""
    rng = random.Random(seed)
    files = sorted(filenames)   # sort first so result is stable regardless of OS ordering
    rng.shuffle(files)
    n = len(files)
    n_train = max(1, int(n * train_frac))
    n_valid = max(1, int(n * valid_frac))
    return {
        "train": files[:n_train],
        "valid": files[n_train:n_train + n_valid],
        "test":  files[n_train + n_valid:],
    }


class CowDataset(Dataset):
    """
    Loads cow identity images for a given split.

    Args:
        data_root: path to the `data/` folder (contains RGB/ and split JSON)
        split:     'train', 'valid', or 'test'
        img_size:  resize images to (img_size, img_size)
        cow_ids:   optional list of cow IDs to use; if None, uses all with data
    """

    def __init__(self, data_root: str, split: str = "train",
                 img_size: int = 224, cow_ids=None):
        assert split in ("train", "valid", "test")
        self.rgb_root = os.path.join(data_root, "RGB")
        self.split = split
        self.transform = build_transforms(split, img_size)

        split_json = os.path.join(data_root, "single_train_valid_test_splits.json")
        with open(split_json) as f:
            raw_splits = json.load(f)

        # Build sorted list of cow IDs so class indices are deterministic
        all_ids = sorted(raw_splits.keys())
        if cow_ids is not None:
            all_ids = [c for c in all_ids if c in set(cow_ids)]

        self.class_to_idx = {cid: idx for idx, cid in enumerate(all_ids)}
        self.idx_to_class = {idx: cid for cid, idx in self.class_to_idx.items()}
        self.num_classes = len(all_ids)

        # Collect (image_path, label) pairs
        # The JSON valid/test keys are empty — we split the 'train' files ourselves.
        self.samples = []
        for cow_id in all_ids:
            label = self.class_to_idx[cow_id]
            if cow_id not in raw_splits:
                continue
            for sess_id, sess_data in raw_splits[cow_id].items():
                all_files = sess_data.get("train", [])
                if not all_files:
                    continue
                per_split = _split_filenames(all_files)
                for fname in per_split[split]:
                    path = os.path.join(self.rgb_root, cow_id, sess_id, fname)
                    if os.path.exists(path):
                        self.samples.append((path, label))

        if not self.samples:
            raise RuntimeError(
                f"No images found for split='{split}' under {self.rgb_root}. "
                "Make sure the dataset is downloaded first (run download_dataset.py)."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, label

    def class_distribution(self):
        """Return dict of {label: count} for inspection."""
        from collections import Counter
        return Counter(label for _, label in self.samples)


if __name__ == "__main__":
    data_root = os.path.join(os.path.dirname(__file__), "..", "data")
    for split in ("train", "valid", "test"):
        try:
            ds = CowDataset(data_root, split=split)
            dist = ds.class_distribution()
            print(f"{split:5s}: {len(ds):6d} images, {ds.num_classes} classes, "
                  f"avg {len(ds)/ds.num_classes:.1f} imgs/class")
        except RuntimeError as e:
            print(f"{split:5s}: {e}")
