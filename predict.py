import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
from PIL import Image

import config
from dataset import get_transforms
from model import build_model

_MODEL_CACHE: Dict[str, Any] = {}


def _load_label_metadata(labels_csv: Path) -> Dict[str, Dict[str, Any]]:
    """Load Vietnamese names, related_rules, and disambiguation_question from labels.csv."""
    if not labels_csv.exists():
        return {}
    df = pd.read_csv(labels_csv, encoding="utf-8-sig").fillna("")
    meta: Dict[str, Dict[str, Any]] = {}
    for _, row in df.iterrows():
        lbl_id = str(row["label_id"]).strip()
        rules_raw = str(row.get("related_rules", "")).strip()
        meta[lbl_id] = {
            "name_vi": str(row.get("name_vi", "")).strip(),
            "group": str(row.get("group", "")).strip(),
            "related_rules": [r.strip() for r in rules_raw.split(";") if r.strip()],
            "disambiguation_question": str(row.get("disambiguation_question", "")).strip(),
        }
    return meta


def _get_cached_bundle(checkpoint_path: Path, labels_csv: Path) -> Dict[str, Any]:
    key = f"{checkpoint_path.resolve()}::{labels_csv.resolve()}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Run `python train.py` first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    idx_to_label = {int(k): v for k, v in ckpt["idx_to_label"].items()}
    task_mode = ckpt["task_mode"]
    model_name = ckpt["model_name"]
    image_size = ckpt.get("image_size", config.IMAGE_SIZE)

    model = build_model(num_classes=len(idx_to_label), model_name=model_name, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    bundle = {
        "model": model,
        "device": device,
        "idx_to_label": idx_to_label,
        "task_mode": task_mode,
        "transform": get_transforms(is_train=False, image_size=image_size),
        "label_meta": _load_label_metadata(labels_csv),
    }
    _MODEL_CACHE[key] = bundle
    return bundle


def predict_symptoms(
    image_path: str,
    threshold: float = config.DEFAULT_THRESHOLD,
    checkpoint_path: Path = config.BEST_MODEL_PATH,
    labels_csv: Path = config.LABELS_CSV,
) -> Dict[str, Any]:
    """Predict coffee leaf symptom labels and enrich with metadata from labels.csv for LLM/RAG."""
    img_file = Path(image_path)
    if not img_file.is_file():
        raise FileNotFoundError(f"Image not found: {img_file}")

    bundle = _get_cached_bundle(checkpoint_path, labels_csv)
    model = bundle["model"]
    device = bundle["device"]
    idx_to_label = bundle["idx_to_label"]
    task_mode = bundle["task_mode"]
    transform = bundle["transform"]
    label_meta = bundle["label_meta"]

    with Image.open(img_file) as img:
        tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(tensor).squeeze(0)

        if task_mode == "multilabel":
            probs = torch.sigmoid(logits).cpu().numpy()
        else:
            probs = torch.softmax(logits, dim=0).cpu().numpy()

    all_scores: Dict[str, float] = {}
    detected: List[Dict[str, Any]] = []

    for idx, prob in enumerate(probs):
        lbl_id = idx_to_label[idx]
        conf = round(float(prob), 4)
        all_scores[lbl_id] = conf

        is_hit = (conf >= threshold) if task_mode == "multilabel" else (idx == int(probs.argmax()))
        if is_hit:
            meta = label_meta.get(lbl_id, {})
            entry = {
                "label_id": lbl_id,
                "confidence": conf,
                "name_vi": meta.get("name_vi", ""),
                "group": meta.get("group", ""),
                "related_rules": meta.get("related_rules", []),
            }
            if meta.get("disambiguation_question"):
                entry["disambiguation_question"] = meta["disambiguation_question"]
            detected.append(entry)

    detected.sort(key=lambda x: x["confidence"], reverse=True)

    return {
        "image_path": str(img_file),
        "task_mode": task_mode,
        "threshold": threshold,
        "detected_symptoms": detected,
        "all_scores": all_scores,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict coffee leaf symptoms from an image.")
    parser.add_argument("--image", type=str, required=True, help="Path to input coffee leaf image.")
    parser.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    parser.add_argument("--checkpoint", type=Path, default=config.BEST_MODEL_PATH)
    parser.add_argument("--labels-csv", type=Path, default=config.LABELS_CSV)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = predict_symptoms(
        image_path=args.image,
        threshold=args.threshold,
        checkpoint_path=args.checkpoint,
        labels_csv=args.labels_csv,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
