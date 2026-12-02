from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

import config


def get_transforms(is_train: bool, image_size: int = config.IMAGE_SIZE) -> transforms.Compose:
    """Return torchvision augmentation pipeline simulating Central Highlands field lighting."""
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.65, 1.0), ratio=(0.85, 1.15)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=30),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
                transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ]
    )


def parse_label_ids(label_str: str) -> List[str]:
    """Support both single label ('S_healthy') and multi-label ('S_orange_powder_spots;S_eyespot_lesion')."""
    return [lbl.strip() for lbl in str(label_str).split(";") if lbl.strip()]


class CoffeeSymptomDataset(Dataset):
    """PyTorch Dataset supporting both single-label and multi-label symptom classification."""

    def __init__(
        self,
        df: pd.DataFrame,
        label_to_idx: Dict[str, int],
        task_mode: str = config.TASK_MODE,
        transform=None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.label_to_idx = label_to_idx
        self.num_classes = len(label_to_idx)
        self.task_mode = task_mode
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img_path = Path(row["image_path"])
        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        labels = parse_label_ids(row["label_id"])

        if self.task_mode == "multilabel":
            target = torch.zeros(self.num_classes, dtype=torch.float32)
            for lbl in labels:
                if lbl in self.label_to_idx:
                    target[self.label_to_idx[lbl]] = 1.0
            return image, target

        if self.task_mode == "singlelabel":
            target = torch.tensor(self.label_to_idx[labels[0]], dtype=torch.long)
            return image, target

        raise ValueError(f"Unsupported task_mode: {self.task_mode}")


def compute_loss_weights(
    train_df: pd.DataFrame,
    label_to_idx: Dict[str, int],
    task_mode: str = config.TASK_MODE,
) -> torch.Tensor:
    """Compute class_weights (singlelabel) or pos_weight (multilabel) from the training split."""
    num_classes = len(label_to_idx)
    counts = np.zeros(num_classes, dtype=np.float64)

    for label_str in train_df["label_id"]:
        for lbl in parse_label_ids(label_str):
            if lbl in label_to_idx:
                counts[label_to_idx[lbl]] += 1.0

    counts = np.maximum(counts, 1.0)
    total_samples = float(len(train_df))

    if task_mode == "multilabel":
        neg_counts = np.maximum(total_samples - counts, 1.0)
        # Dampened & clamped pos_weight balances Precision/Recall on imbalanced symptom classes
        pos_weight = np.clip(np.sqrt(neg_counts / counts), 1.0, 3.0)
        return torch.tensor(pos_weight, dtype=torch.float32)

    if task_mode == "singlelabel":
        class_weights = total_samples / (num_classes * counts)
        return torch.tensor(class_weights, dtype=torch.float32)

    raise ValueError(f"Unsupported task_mode: {task_mode}")
