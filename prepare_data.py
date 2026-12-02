import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

import config

BRACOL_COL_TO_SYMPTOM = {
    "rust": "S_orange_powder_spots",
    "cercospora": "S_eyespot_lesion",
    "miner": "S_leaf_miner_tunnels",
    "phoma": "S_dark_sunken_lesion",
}


def _extract_filename(value: str) -> str:
    """Normalize a filename or URL/path string to its base filename."""
    cleaned = str(value).strip().split("?")[0]
    return Path(cleaned).name


def _parse_labelbox_json(json_path: Path) -> List[Tuple[str, str]]:
    """Parse RoCoLE-json.json (Labelbox export format)."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        return []

    records: List[Tuple[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        ext_id = item.get("External ID") or item.get("filename") or item.get("image")
        label_field = item.get("Label", {})
        if isinstance(label_field, str):
            try:
                label_field = json.loads(label_field)
            except json.JSONDecodeError:
                label_field = {}

        raw_label = None
        if isinstance(label_field, dict):
            raw_label = label_field.get("classification")
            if not raw_label and isinstance(label_field.get("Leaf"), list) and label_field["Leaf"]:
                raw_label = label_field["Leaf"][0].get("state")

        if ext_id and raw_label:
            records.append((_extract_filename(ext_id), str(raw_label).strip().lower()))
    return records


def _parse_coco_json(json_path: Path) -> List[Tuple[str, str]]:
    """Parse RoCoLE-coco.json (COCO format)."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict) or "images" not in data or "annotations" not in data:
        return []

    id_to_file = {img["id"]: _extract_filename(img["file_name"]) for img in data["images"]}
    cat_to_name = {cat["id"]: str(cat["name"]).strip().lower() for cat in data.get("categories", [])}

    records: List[Tuple[str, str]] = []
    seen = set()
    for ann in data["annotations"]:
        img_id = ann.get("image_id")
        cat_id = ann.get("category_id")
        if img_id in id_to_file and cat_id in cat_to_name and img_id not in seen:
            seen.add(img_id)
            records.append((id_to_file[img_id], cat_to_name[cat_id]))
    return records


def _parse_csv_annotations(csv_path: Path) -> List[Tuple[str, str]]:
    """Parse RoCoLE-csv.csv (Labelbox CSV or generic filename/label CSV)."""
    records: List[Tuple[str, str]] = []
    with open(csv_path, "r", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ext_id = row.get("External ID") or row.get("filename") or row.get("File") or row.get("image")
            raw_label = row.get("classification") or row.get("label") or row.get("Binary.Label")

            if not raw_label and row.get("Label"):
                try:
                    label_obj = json.loads(row["Label"])
                    if isinstance(label_obj, dict):
                        raw_label = label_obj.get("classification")
                except json.JSONDecodeError:
                    raw_label = row["Label"]

            if ext_id and raw_label:
                records.append((_extract_filename(ext_id), str(raw_label).strip().lower()))
    return records


def _parse_voc_xml_dir(annotations_dir: Path) -> List[Tuple[str, str]]:
    """Parse Pascal VOC XML files under Annotations/ (e.g., RoCoLe-voc/)."""
    xml_files = sorted(annotations_dir.rglob("*.xml"))
    records: List[Tuple[str, str]] = []
    for xml_path in xml_files:
        try:
            root = ET.parse(xml_path).getroot()
            fname = root.findtext("filename")
            obj_name = root.findtext("./object/name")
            if fname and obj_name:
                records.append((_extract_filename(fname), obj_name.strip().lower()))
        except ET.ParseError:
            continue
    return records


def load_raw_annotations(annotations_dir: Path) -> Tuple[List[Tuple[str, str]], str]:
    """Auto-detect and parse RoCoLe annotations from JSON, CSV, COCO, or VOC XML."""
    if not annotations_dir.exists():
        raise FileNotFoundError(f"Annotations directory not found: {annotations_dir}")

    for json_path in sorted(annotations_dir.glob("*.json")):
        if "coco" in json_path.name.lower():
            continue
        records = _parse_labelbox_json(json_path)
        if records:
            return records, str(json_path.name)

    for csv_path in sorted(annotations_dir.glob("*.csv")):
        records = _parse_csv_annotations(csv_path)
        if records:
            return records, str(csv_path.name)

    for json_path in sorted(annotations_dir.glob("*coco*.json")):
        records = _parse_coco_json(json_path)
        if records:
            return records, str(json_path.name)

    voc_records = _parse_voc_xml_dir(annotations_dir)
    if voc_records:
        return voc_records, "VOC XML files"

    raise RuntimeError(f"No supported annotation files (JSON/CSV/XML) found in {annotations_dir}")


def build_label_mapping(
    split_rust_level_1: bool = config.SPLIT_RUST_LEVEL_1,
    include_mite: bool = config.INCLUDE_MITE,
) -> Dict[str, Optional[str]]:
    """Return mapping from RoCoLe raw classes to project symptom label_id."""
    return {
        "healthy": "S_healthy",
        "rust_level_1": "S_pale_yellow_spots" if split_rust_level_1 else "S_orange_powder_spots",
        "rust_level_2": "S_orange_powder_spots",
        "rust_level_3": "S_orange_powder_spots",
        "rust_level_4": "S_orange_powder_spots",
        "red_spider_mite": "S_red_spider_mite" if include_mite else None,
    }


def verify_and_optionally_cache(
    image_path: Path,
    source: str,
    cache_resized: bool,
    cache_size: int = config.CACHE_IMAGE_SIZE,
) -> Optional[Path]:
    """Verify image integrity; optionally save a 256x256 JPEG (quality=95) cache for fast training."""
    if not image_path.is_file():
        return None
    try:
        if cache_resized:
            config.RESIZED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cached_path = config.RESIZED_CACHE_DIR / f"{source}_{image_path.name}"
            if not cached_path.is_file():
                with Image.open(image_path) as img:
                    img = img.convert("RGB").resize((cache_size, cache_size), Image.Resampling.BILINEAR)
                    img.save(cached_path, format="JPEG", quality=95)
            return cached_path

        with Image.open(image_path) as img:
            img.verify()
        return image_path
    except Exception:
        return None


def load_bracol_rows(
    bracol_dir: Path,
    valid_label_ids: set,
    cache_resized: bool,
) -> Tuple[List[Dict[str, str]], int]:
    """Load multi-label BRACOL leaf dataset and map columns to symptom label_ids."""
    csv_path = bracol_dir / "dataset.csv"
    images_dir = bracol_dir / "images"
    if not csv_path.is_file() or not images_dir.is_dir():
        return [], 0

    bracol_df = pd.read_csv(csv_path)
    rows: List[Dict[str, str]] = []
    skipped_missing = 0

    for _, row in tqdm(bracol_df.iterrows(), total=len(bracol_df), desc="BRACOL", leave=False):
        img_id = int(row["id"])
        filename = f"{img_id}.jpg"
        img_path = images_dir / filename
        if not img_path.is_file():
            skipped_missing += 1
            continue

        active_raw = []
        active_symptoms = []
        for col, sym_id in BRACOL_COL_TO_SYMPTOM.items():
            if col in row and int(row[col]) == 1:
                active_raw.append(col)
                active_symptoms.append(sym_id)

        if not active_symptoms:
            active_raw = ["healthy"]
            active_symptoms = ["S_healthy"]

        active_symptoms = sorted(set(active_symptoms))
        for sym in active_symptoms:
            if sym not in valid_label_ids:
                raise ValueError(f"BRACOL mapped label '{sym}' not found in labels.csv")

        resolved_path = verify_and_optionally_cache(img_path, source="bracol", cache_resized=cache_resized)
        if resolved_path is None:
            skipped_missing += 1
            continue

        rows.append(
            {
                "source": "bracol",
                "filename": f"bracol_{filename}",
                "image_path": str(resolved_path),
                "raw_label": ";".join(active_raw),
                "label_id": ";".join(active_symptoms),
            }
        )

    return rows, skipped_missing


def _build_stratification_key(df: pd.DataFrame) -> pd.Series:
    """Create a safe stratification key that handles rare multi-label combinations."""
    counts = df["label_id"].value_counts()
    rare_combos = set(counts[counts < 4].index)
    keys = df["label_id"].copy()
    mask_rare = keys.isin(rare_combos)
    if mask_rare.any():
        keys.loc[mask_rare] = df.loc[mask_rare, "label_id"].apply(lambda s: s.split(";")[0])
    # Final guard if any single class still < 2
    final_counts = keys.value_counts()
    still_rare = set(final_counts[final_counts < 2].index)
    if still_rare:
        keys.loc[keys.isin(still_rare)] = "RARE_GROUP"
    return keys


def prepare_dataset(
    photos_dir: Path = config.PHOTOS_DIR,
    annotations_dir: Path = config.ANNOTATIONS_DIR,
    bracol_dir: Path = config.BRACOL_DIR,
    labels_csv: Path = config.LABELS_CSV,
    output_csv: Path = config.SPLITS_CSV,
    use_bracol: bool = config.USE_BRACOL,
    cache_resized: bool = config.CACHE_RESIZED_IMAGES,
    split_rust_level_1: bool = config.SPLIT_RUST_LEVEL_1,
    include_mite: bool = config.INCLUDE_MITE,
    seed: int = config.SEED,
) -> pd.DataFrame:
    labels_df = pd.read_csv(labels_csv, encoding="utf-8-sig")
    valid_label_ids = set(labels_df["label_id"].astype(str).str.strip())

    # --- 1. Load RoCoLe ---
    raw_records, source_name = load_raw_annotations(annotations_dir)
    print(f"[INFO] RoCoLe annotations: {len(raw_records)} records from {source_name}")

    label_mapping = build_label_mapping(
        split_rust_level_1=split_rust_level_1,
        include_mite=include_mite,
    )

    cleaned_rows: List[Dict[str, str]] = []
    seen_files = set()
    skipped_unmapped = 0
    skipped_rocole_missing = 0

    for filename, raw_label in tqdm(raw_records, desc="RoCoLe", leave=False):
        if filename in seen_files:
            continue
        seen_files.add(filename)

        mapped_label = label_mapping.get(raw_label)
        if not mapped_label:
            skipped_unmapped += 1
            continue

        if mapped_label not in valid_label_ids and mapped_label != "S_red_spider_mite":
            raise ValueError(f"Mapped label '{mapped_label}' not found in {labels_csv}")

        resolved_path = verify_and_optionally_cache(
            photos_dir / filename, source="rocole", cache_resized=cache_resized
        )
        if resolved_path is None:
            skipped_rocole_missing += 1
            continue

        cleaned_rows.append(
            {
                "source": "rocole",
                "filename": filename,
                "image_path": str(resolved_path),
                "raw_label": raw_label,
                "label_id": mapped_label,
            }
        )

    # --- 2. Load BRACOL (Multi-label) ---
    skipped_bracol_missing = 0
    if use_bracol and (bracol_dir / "dataset.csv").is_file():
        bracol_rows, skipped_bracol_missing = load_bracol_rows(
            bracol_dir, valid_label_ids=valid_label_ids, cache_resized=cache_resized
        )
        cleaned_rows.extend(bracol_rows)
        print(f"[INFO] BRACOL dataset    : {len(bracol_rows)} valid multi-label images merged")
    elif use_bracol:
        print(f"[INFO] BRACOL directory not found at {bracol_dir}; using RoCoLe only.")

    df = pd.DataFrame(cleaned_rows)
    if df.empty:
        raise RuntimeError("No valid image-label pairs found after filtering and verification.")

    # --- 3. Stratified 70% Train / 15% Val / 15% Test split ---
    strat_key = _build_stratification_key(df)
    val_test_ratio = config.VAL_RATIO + config.TEST_RATIO
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=val_test_ratio, random_state=seed)
    train_idx, temp_idx = next(sss1.split(df, strat_key))

    temp_df = df.iloc[temp_idx].reset_index(drop=True)
    temp_strat_key = _build_stratification_key(temp_df)
    test_share_of_temp = config.TEST_RATIO / val_test_ratio
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=test_share_of_temp, random_state=seed)
    val_rel_idx, test_rel_idx = next(sss2.split(temp_df, temp_strat_key))

    train_df = df.iloc[train_idx].copy()
    val_df = temp_df.iloc[val_rel_idx].copy()
    test_df = temp_df.iloc[test_rel_idx].copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    final_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    final_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    # --- 4. Summary report ---
    multi_count = int(final_df["label_id"].str.contains(";").sum())
    print("\n=== DATASET INTEGRITY SUMMARY ===")
    print(f"Total valid samples kept : {len(final_df)} (multi-label images: {multi_count})")
    print(f"By source                : {final_df['source'].value_counts().to_dict()}")
    print(f"RoCoLe filtered labels   : {skipped_unmapped} (INCLUDE_MITE={include_mite})")
    print(f"Missing/corrupt images   : RoCoLe={skipped_rocole_missing}, BRACOL={skipped_bracol_missing}")
    print(f"Resized 256x256 cache    : {cache_resized}")
    print(f"Saved splits CSV         : {output_csv}")

    # Per-symptom presence counts across splits
    all_symptoms = sorted({lbl for s in final_df["label_id"] for lbl in s.split(";")})
    rows_summary = []
    for sym in all_symptoms:
        has_sym = final_df["label_id"].apply(lambda s: sym in s.split(";"))
        rows_summary.append(
            {
                "symptom_label_id": sym,
                "train": int((has_sym & (final_df["split"] == "train")).sum()),
                "val": int((has_sym & (final_df["split"] == "val")).sum()),
                "test": int((has_sym & (final_df["split"] == "test")).sum()),
                "total": int(has_sym.sum()),
            }
        )
    print("\n=== PER-SYMPTOM DISTRIBUTION BY SPLIT (MULTI-LABEL PRESENCE) ===")
    print(pd.DataFrame(rows_summary).to_string(index=False))

    return final_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and split RoCoLe + BRACOL dataset into symptom labels.")
    parser.add_argument("--no-bracol", action="store_true", help="Disable merging BRACOL dataset.")
    parser.add_argument("--no-cache-resize", action="store_true", help="Use original full-resolution images instead of 256x256 cache.")
    parser.add_argument("--include-mite", action="store_true", default=config.INCLUDE_MITE, help="Include red_spider_mite class.")
    parser.add_argument("--split-rust-1", action="store_true", default=config.SPLIT_RUST_LEVEL_1, help="Map rust_level_1 to S_pale_yellow_spots.")
    parser.add_argument("--seed", type=int, default=config.SEED, help="Random seed for stratified splits.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_dataset(
        use_bracol=not args.no_bracol,
        cache_resized=not args.no_cache_resize,
        split_rust_level_1=args.split_rust_1,
        include_mite=args.include_mite,
        seed=args.seed,
    )
