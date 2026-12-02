import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import CoffeeSymptomDataset, compute_loss_weights, get_transforms, parse_label_ids
from model import build_model


def seed_everything(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_label_map(df: pd.DataFrame) -> Tuple[Dict[str, int], Dict[int, str]]:
    unique_labels = sorted({lbl for s in df["label_id"] for lbl in parse_label_ids(s)})
    label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}
    idx_to_label = {idx: lbl for lbl, idx in label_to_idx.items()}
    return label_to_idx, idx_to_label


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    task_mode: str,
    optimizer: torch.optim.Optimizer = None,
    scaler: torch.amp.GradScaler = None,
    threshold: float = config.DEFAULT_THRESHOLD,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_samples = 0
    all_targets: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []

    use_amp = device.type == "cuda"
    context = torch.enable_grad() if is_train else torch.no_grad()

    with context:
        for images, targets in tqdm(loader, leave=False, desc="Train" if is_train else "Val  "):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if use_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            if task_mode == "multilabel":
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                preds = (probs >= threshold).astype(np.int32)
                targs = targets.detach().cpu().numpy().astype(np.int32)
            else:
                preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
                targs = targets.detach().cpu().numpy()

            all_preds.append(preds)
            all_targets.append(targs)

    avg_loss = total_loss / max(total_samples, 1)
    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return avg_loss, macro_f1


def train(
    splits_csv: Path = config.SPLITS_CSV,
    task_mode: str = config.TASK_MODE,
    model_name: str = config.MODEL_NAME,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LEARNING_RATE,
    weight_decay: float = config.WEIGHT_DECAY,
    num_workers: int = config.NUM_WORKERS,
    pretrained: bool = True,
    seed: int = config.SEED,
) -> None:
    seed_everything(seed)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    if not splits_csv.exists():
        raise FileNotFoundError(f"{splits_csv} not found. Run `python prepare_data.py` first.")

    df = pd.read_csv(splits_csv, encoding="utf-8-sig")
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    label_to_idx, idx_to_label = build_label_map(df)
    num_classes = len(label_to_idx)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device      : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"[INFO] Model       : {model_name} | pretrained={pretrained}")
    print(f"[INFO] Task mode   : {task_mode} | num_classes={num_classes}")
    print(f"[INFO] Classes     : {label_to_idx}")
    print(f"[INFO] Train / Val : {len(train_df)} / {len(val_df)}")

    train_dataset = CoffeeSymptomDataset(
        train_df, label_to_idx, task_mode=task_mode, transform=get_transforms(is_train=True)
    )
    val_dataset = CoffeeSymptomDataset(
        val_df, label_to_idx, task_mode=task_mode, transform=get_transforms(is_train=False)
    )

    pin_memory = config.PIN_MEMORY and device.type == "cuda"
    persistent_workers = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    model = build_model(num_classes=num_classes, model_name=model_name, pretrained=pretrained).to(device)

    weights = compute_loss_weights(train_df, label_to_idx, task_mode=task_mode).to(device)
    print(f"[INFO] Loss weights: {weights.cpu().numpy().round(4).tolist()}")

    if task_mode == "multilabel":
        criterion = nn.BCEWithLogitsLoss(pos_weight=weights)
    else:
        criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # Save label_map.json upfront
    label_map_payload = {
        "label_to_idx": label_to_idx,
        "idx_to_label": {str(k): v for k, v in idx_to_label.items()},
        "task_mode": task_mode,
        "model_name": model_name,
        "image_size": config.IMAGE_SIZE,
    }
    with open(config.LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(label_map_payload, f, indent=2, ensure_ascii=False)

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_f1_macro": [],
        "val_f1_macro": [],
        "lr": [],
    }
    best_val_f1 = -1.0

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_f1 = run_epoch(
            model, train_loader, criterion, device, task_mode, optimizer=optimizer, scaler=scaler
        )
        val_loss, val_f1 = run_epoch(model, val_loader, criterion, device, task_mode)
        scheduler.step()

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_f1_macro"].append(train_f1)
        history["val_f1_macro"].append(val_f1)
        history["lr"].append(current_lr)

        marker = ""
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(
                {
                    "epoch": epoch,
                    "best_val_f1": best_val_f1,
                    "model_state_dict": model.state_dict(),
                    "label_to_idx": label_to_idx,
                    "idx_to_label": idx_to_label,
                    "task_mode": task_mode,
                    "model_name": model_name,
                    "image_size": config.IMAGE_SIZE,
                },
                config.BEST_MODEL_PATH,
            )
            marker = "  <-- saved best"

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | lr={current_lr:.2e} | "
            f"train_loss={train_loss:.4f} train_f1={train_f1:.4f} | "
            f"val_loss={val_loss:.4f} val_f1={val_f1:.4f}{marker}"
        )

    with open(config.HISTORY_JSON, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"\n[DONE] Best val_f1_macro = {best_val_f1:.4f}")
    print(f"[DONE] Best checkpoint   = {config.BEST_MODEL_PATH}")
    print(f"[DONE] Label map         = {config.LABEL_MAP_PATH}")
    print(f"[DONE] Training history  = {config.HISTORY_JSON}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 coffee symptom classifier.")
    parser.add_argument("--splits-csv", type=Path, default=config.SPLITS_CSV, help="Path to dataset_splits.csv or visual_dataset_splits.csv.")
    parser.add_argument("--task-mode", choices=["singlelabel", "multilabel"], default=config.TASK_MODE)
    parser.add_argument("--model-name", type=str, default=config.MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained weights.")
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        splits_csv=args.splits_csv,
        task_mode=args.task_mode,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        pretrained=not args.no_pretrained,
        seed=args.seed,
    )
