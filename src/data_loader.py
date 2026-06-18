"""
Moving MNIST Dataset for FM Forcing
====================================
Notation (consistent with FM Forcing formulation):
  n  ∈ {1, ..., N}   — frame index (sequence axis)
  τ  ∈ [0, 1]        — FM integration time (diffusion axis), per-frame independent
  m  ∈ {0, ..., M}   — denoising step counter (inference axis)

Download:
  wget http://www.cs.toronto.edu/~nitish/unsupervised_video/mnist_test_seq.npy

Shape of raw file: (20, 10000, 64, 64)  — (seq_len, num_sequences, H, W)
We return: (C=1, N, H, W) per sample, values in [0, 1].
"""

import os
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms.functional as TF


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MMNIST_URL = (
    "http://www.cs.toronto.edu/~nitish/unsupervised_video/mnist_test_seq.npy"
)
MMNIST_FILENAME = "mnist_test_seq.npy"


# ---------------------------------------------------------------------------
# Download helper
# ---------------------------------------------------------------------------
def download_moving_mnist(data_dir: str = "./data") -> str:
    """Download Moving MNIST if not already present. Returns path to .npy file."""
    os.makedirs(data_dir, exist_ok=True)
    dest = os.path.join(data_dir, MMNIST_FILENAME)
    if not os.path.exists(dest):
        print(f"Downloading Moving MNIST to {dest} ...")
        urllib.request.urlretrieve(MMNIST_URL, dest)
        print("Done.")
    else:
        print(f"Found cached Moving MNIST at {dest}")
    return dest


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class MovingMNISTDataset(Dataset):
    """
    Moving MNIST dataset.

    Each item is a single video clip of shape (C=1, N, H, W) in [0, 1].

    Args:
        path        : path to mnist_test_seq.npy
        num_frames  : N — number of frames to return per clip (≤ 20)
        frame_skip  : stride when sampling frames (1 = consecutive)
        image_size  : spatial size to resize to (default 64, native size)
        augment     : whether to apply random horizontal flip + colour jitter
        split       : 'train' | 'val' | 'all'
        train_frac  : fraction of sequences used for training
        seed        : RNG seed for split
    """

    def __init__(
        self,
        path: str,
        num_frames: int = 8,
        frame_skip: int = 1,
        image_size: int = 32,
        augment: bool = True,
        split: str = "train",
        train_frac: float = 0.9,
        seed: int = 42,
    ):
        assert num_frames <= 20, "Moving MNIST only has 20 frames per sequence."
        assert split in ("train", "val", "all")

        self.num_frames = num_frames
        self.frame_skip = frame_skip
        self.image_size = image_size
        self.augment = augment

        # Load raw array — shape: (T=20, S=10000, H=64, W=64), uint8
        raw = np.load(path)                        # (20, 10000, 64, 64)
        raw = raw.transpose(1, 0, 2, 3)            # (10000, 20, 64, 64)

        # Train / val split (deterministic)
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(raw))
        n_train = int(len(raw) * train_frac)

        if split == "train":
            raw = raw[idx[:n_train]]
        elif split == "val":
            raw = raw[idx[n_train:]]
        # else: all

        # Convert to float32 in [0, 1] and store
        # Shape after: (S, 20, 64, 64)
        self.data = torch.from_numpy(raw).float() / 255.0

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.data)

    # ------------------------------------------------------------------
    def __getitem__(self, idx: int) -> dict:
        """
        Returns dict with:
            "frames"  : (C=1, N, H, W)  float32 in [0, 1]
            "seq_idx" : int              original sequence index
        """
        # --- Frame sampling ---
        seq = self.data[idx]                           # (20, 64, 64)
        max_start = 20 - (self.num_frames * self.frame_skip)
        start = torch.randint(0, max(1, max_start + 1), ()).item()
        frame_indices = [
            start + i * self.frame_skip for i in range(self.num_frames)
        ]
        frames = seq[frame_indices]                    # (N, 64, 64)

        # Add channel dim: (N, 1, 64, 64)
        frames = frames.unsqueeze(1)

        # --- Spatial resize (if needed) ---
        if self.image_size != 64:
            frames = torch.stack([
                TF.resize(f, [self.image_size, self.image_size], antialias=True)
                for f in frames
            ])                                         # (N, 1, H, W)

        # --- Augmentation (applied IDENTICALLY across all frames) ---
        if self.augment:
            frames = self._augment(frames)

        # Rearrange to (C, N, H, W) — our canonical video format
        #   C=1 (grayscale), N=num_frames, H, W
        frames = frames.permute(1, 0, 2, 3)           # (1, N, H, W)

        return {
            "frames": frames,          # (C=1, N, H, W), float32 in [0, 1]
            "seq_idx": idx,
        }

    # ------------------------------------------------------------------
    def _augment(self, frames: torch.Tensor) -> torch.Tensor:
        """
        frames: (N, C, H, W)
        Augmentations are applied IDENTICALLY across all N frames.
        """
        # Random horizontal flip (same decision for every frame)
        if torch.rand(1).item() > 0.5:
            frames = torch.flip(frames, dims=[-1])

        # Random vertical flip (less common but valid for MNIST digits)
        if torch.rand(1).item() > 0.8:
            frames = torch.flip(frames, dims=[-2])

        return frames


# ---------------------------------------------------------------------------
# Collate: returns (B, C, N, H, W)
# ---------------------------------------------------------------------------
def collate_fn(batch):
    """Stack list of dicts into batched tensors."""
    frames = torch.stack([b["frames"] for b in batch])   # (B, C, N, H, W)
    seq_idx = torch.tensor([b["seq_idx"] for b in batch])
    return {"frames": frames, "seq_idx": seq_idx}


# ---------------------------------------------------------------------------
# Factory: get train/val loaders
# ---------------------------------------------------------------------------
def get_moving_mnist_loaders(
    data_dir: str = "./data",
    num_frames: int = 8,
    frame_skip: int = 1,
    image_size: int = 64,
    batch_size: int = 16,
    num_workers: int = 2,
    pin_memory: bool = True,
    train_frac: float = 0.9,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader).

    Each batch from the loader is a dict:
        "frames"  : (B, C=1, N, H, W)  float32 in [0, 1]
        "seq_idx" : (B,)

    Usage example
    -------------
    >>> train_loader, val_loader = get_moving_mnist_loaders(
    ...     data_dir="./data", num_frames=8, batch_size=16
    ... )
    >>> batch = next(iter(train_loader))
    >>> batch["frames"].shape   # (16, 1, 8, 64, 64)
    """
    path = download_moving_mnist(data_dir)

    train_ds = MovingMNISTDataset(
        path, num_frames=num_frames, frame_skip=frame_skip,
        image_size=image_size, augment=True,
        split="train", train_frac=train_frac, seed=seed,
    )
    val_ds = MovingMNISTDataset(
        path, num_frames=num_frames, frame_skip=frame_skip,
        image_size=image_size, augment=False,
        split="val", train_frac=train_frac, seed=seed,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        collate_fn=collate_fn, drop_last=True,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        collate_fn=collate_fn, drop_last=False,
        persistent_workers=(num_workers > 0),
    )

    print(
        f"MovingMNIST | train={len(train_ds)} | val={len(val_ds)} | "
        f"N={num_frames} frames | size={image_size}px"
    )
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    train_loader, val_loader = get_moving_mnist_loaders(
        data_dir="./data", num_frames=8, batch_size=4
    )
    batch = next(iter(train_loader))
    frames = batch["frames"]
    print(f"Batch shape : {frames.shape}")    # (4, 1, 8, 64, 64)
    print(f"Value range : [{frames.min():.3f}, {frames.max():.3f}]")
    print(f"dtype       : {frames.dtype}")