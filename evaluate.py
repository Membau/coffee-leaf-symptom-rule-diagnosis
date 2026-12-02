import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix, multilabel_confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import CoffeeSymptomDataset, get_transforms
from model import build_model


def plot_training_curves(history_path: Path, out_path: Path) -> None:
    if not history_path.exists():
        print(f"[WARN] History file not found ({history_path}); skipping training_curves.png.")
        return

    with open(history_path, "r", encoding="utf-8") as f:
        hist = json.load(f)

    epochs = hist["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, hist["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, hist["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, hist["train_f1_macro"], label="Train F1 (Macro)", marker="o", markersize=3)
    axes[1].plot(epochs, hist["val_f1_macro"], label="Val F1 (Macro)", marker="s", markersize=3)
    axes[1].set_title("Training & Validation Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Saved training curves  : {out_path}")


def plot_confusion_matrix_chart(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list,
    task_mode: str,
    out_path: Path,
) -> None:
    # For single-label, or multi-label where each test sample has 1 active ground-truth label
    if task_mode == "singlelabel":
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
        fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 2.2), max(5, len(class_names) * 1.8)))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title("Test Set Confusion Matrix")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
    else:
        mcm = multilabel_confusion_matrix(y_true, y_pred)
        n = len(class_names)
        fig, axes = plt.subplots(1, n, figsize=(max(5, 4.5 * n), 4))
        if n == 1:
            axes = [axes]
        for idx, (ax, name) in enumerate(zip(axes, class_names)):
            sns.heatmap(
                mcm[idx],
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["True 0", "True 1"],
                ax=ax,
                cbar=False,
            )
            ax.set_title(name)
        fig.suptitle("Test Set Per-Class Confusion Matrices (Multi-label)")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close(fig)

    print(f"[INFO] Saved confusion matrix : {out_path}")


def evaluate(
    checkpoint_path: Path = config.BEST_MODEL_PATH,
    splits_csv: Path = config.SPLITS_CSV,
    history_path: Path = config.HISTORY_JSON,
    threshold: float = config.DEFAULT_THRESHOLD,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Run `python train.py` first.")

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    label_to_idx = ckpt["label_to_idx"]
    idx_to_label = {int(k): v for k, v in ckpt["idx_to_label"].items()}
    task_mode = ckpt["task_mode"]
    model_name = ckpt["model_name"]
    image_size = ckpt.get("image_size", config.IMAGE_SIZE)
    class_names = [idx_to_label[i] for i in range(len(idx_to_label))]

    df = pd.read_csv(splits_csv, encoding="utf-8-sig")
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    test_dataset = CoffeeSymptomDataset(
        test_df, label_to_idx, task_mode=task_mode, transform=get_transforms(is_train=False, image_size=image_size)
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(config.PIN_MEMORY and device.type == "cuda"),
    )

    model = build_model(num_classes=len(class_names), model_name=model_name, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_targets = []
    all_preds = []

    with torch.no_grad():
        for images, targets in tqdm(test_loader, desc="Evaluate"):
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)

            if task_mode == "multilabel":
                probs = torch.sigmoid(logits).cpu().numpy()
                preds = (probs >= threshold).astype(np.int32)
                targs = targets.numpy().astype(np.int32)
            else:
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                targs = targets.numpy()

            all_preds.append(preds)
            all_targets.append(targs)

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    print("\n=== TEST SET CLASSIFICATION REPORT ===")
    print(report)

    report_path = config.OUTPUTS_DIR / "classification_report.txt"
    report_path.write_text(report, encoding="utf-8")
    print(f"[INFO] Saved report           : {report_path}")

    plot_confusion_matrix_chart(
        y_true, y_pred, class_names, task_mode, config.OUTPUTS_DIR / "confusion_matrix.png"
    )
    plot_training_curves(history_path, config.OUTPUTS_DIR / "training_curves.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained EfficientNet-B0 on coffee leaf test set.")
    parser.add_argument("--splits-csv", type=Path, default=config.SPLITS_CSV)
    parser.add_argument("--checkpoint", type=Path, default=config.BEST_MODEL_PATH)
    parser.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        checkpoint_path=args.checkpoint,
        splits_csv=args.splits_csv,
        threshold=args.threshold,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
