import argparse
import base64
import csv
import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

import config

VISUAL_SYMPTOMS_CSV = config.BASE_DIR / "visual_symptoms.csv"
DEFAULT_DRAFT_CSV = config.BASE_DIR / "visual_symptoms_draft.csv"
DEFAULT_SPLITS_CSV = config.BASE_DIR / "visual_dataset_splits.csv"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "gemma4:12b"
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def load_visual_symptoms(csv_path: Path) -> List[Dict[str, str]]:
    df = pd.read_csv(csv_path, encoding="utf-8-sig").fillna("")
    return df.to_dict(orient="records")


def build_system_prompt(symptom_rows: List[Dict[str, str]]) -> str:
    bullet_lines = [
        f'- "{row["label_id"]}": {row["name_vi"]} — {row["visual_description"]}'
        for row in symptom_rows
    ]
    catalog = "\n".join(bullet_lines)
    return (
        "You are an agricultural computer-vision annotator. "
        "Inspect the coffee leaf image and identify ALL clearly visible visual symptoms from the allowed list below.\n"
        "Allowed symptom IDs:\n"
        f"{catalog}\n\n"
        "Rules:\n"
        "1. ONLY use IDs from the allowed list above.\n"
        "2. Select ALL symptoms that are clearly visible on the leaf (multi-label is encouraged when multiple symptoms appear).\n"
        "3. Only output [\"V_healthy_green\"] if the leaf has NO visible defects or symptoms. Never combine \"V_healthy_green\" with other symptoms.\n"
        "4. Respond strictly as valid JSON with exactly two keys:\n"
        '   {"symptoms": ["V_..."], "explanation": "brief Vietnamese visual description"}'
    )


def encode_image_base64(image_path: Path, max_side: int = 512) -> str:
    """Resize image to max_side px JPEG in memory to keep VLM inference fast and lightweight."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def query_ollama_vlm(
    image_path: Path,
    system_prompt: str,
    valid_ids: set,
    model: str = DEFAULT_MODEL,
    ollama_url: str = OLLAMA_URL,
    timeout: int = 120,
) -> Tuple[List[str], str]:
    img_b64 = encode_image_base64(image_path)
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "Liệt kê tất cả các triệu chứng thị giác thấy rõ trên lá cà phê trong ảnh này theo định dạng JSON.",
                "images": [img_b64],
            },
        ],
    }

    req = urllib.request.Request(
        ollama_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Ollama HTTP {e.code} at {ollama_url}: {err_body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Cannot reach Ollama at {ollama_url}. Is Ollama running? Error: {e}") from e

    content = body.get("message", {}).get("content", "").strip()
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return [], f"JSON_PARSE_ERROR: {content[:120]}"

    raw_symptoms = parsed.get("symptoms", [])
    if isinstance(raw_symptoms, str):
        raw_symptoms = [raw_symptoms]

    cleaned = sorted({s.strip() for s in raw_symptoms if isinstance(s, str) and s.strip() in valid_ids})
    # Never mix V_healthy_green with defect symptoms
    if len(cleaned) > 1 and "V_healthy_green" in cleaned:
        cleaned.remove("V_healthy_green")

    explanation = str(parsed.get("explanation", "")).strip().replace("\n", " ")
    return cleaned, explanation


def collect_input_images(
    input_csv: Optional[Path],
    image_dir: Optional[Path],
    source_filter: Optional[str],
    limit: Optional[int],
    seed: int,
) -> List[Dict[str, str]]:
    if image_dir is not None:
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        files = sorted([p for p in image_dir.rglob("*") if p.suffix.lower() in exts])
        items = [
            {"source": image_dir.name, "filename": p.name, "image_path": str(p), "orig_label": ""}
            for p in files
        ]
    else:
        csv_file = input_csv or config.SPLITS_CSV
        df = pd.read_csv(csv_file, encoding="utf-8-sig")
        if source_filter and "source" in df.columns:
            df = df[df["source"] == source_filter].copy()
        if limit and limit < len(df):
            # Stratified-like balanced sample across existing labels when limiting
            df = df.sample(n=limit, random_state=seed).reset_index(drop=True)
        items = [
            {
                "source": str(row.get("source", "dataset")),
                "filename": str(row["filename"]),
                "image_path": str(row["image_path"]),
                "orig_label": str(row.get("raw_label", row.get("label_id", ""))),
            }
            for _, row in df.iterrows()
        ]

    if image_dir is not None and limit and limit < len(items):
        items = items[:limit]
    return items


def export_splits_from_draft(
    draft_csv: Path,
    output_splits_csv: Path,
    seed: int = config.SEED,
) -> None:
    df = pd.read_csv(draft_csv, encoding="utf-8-sig")
    df = df[df["label_id"].notna() & (df["label_id"].astype(str).str.strip() != "")].reset_index(drop=True)
    if len(df) < 10:
        print(f"[WARN] Too few labeled samples ({len(df)}) to create 70/15/15 splits.")
        return

    counts = df["label_id"].value_counts()
    rare = set(counts[counts < 4].index)
    strat_key = df["label_id"].copy()
    strat_key.loc[strat_key.isin(rare)] = df.loc[strat_key.isin(rare), "label_id"].apply(lambda s: s.split(";")[0])
    still_rare = set(strat_key.value_counts()[strat_key.value_counts() < 2].index)
    if still_rare:
        strat_key.loc[strat_key.isin(still_rare)] = "RARE"

    val_test = config.VAL_RATIO + config.TEST_RATIO
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=val_test, random_state=seed)
    train_idx, temp_idx = next(sss1.split(df, strat_key))

    temp_df = df.iloc[temp_idx].reset_index(drop=True)
    temp_key = strat_key.iloc[temp_idx].reset_index(drop=True)
    still_rare2 = set(temp_key.value_counts()[temp_key.value_counts() < 2].index)
    if still_rare2:
        temp_key.loc[temp_key.isin(still_rare2)] = "RARE"

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=config.TEST_RATIO / val_test, random_state=seed)
    val_rel, test_rel = next(sss2.split(temp_df, temp_key))

    train_df = df.iloc[train_idx].copy()
    val_df = temp_df.iloc[val_rel].copy()
    test_df = temp_df.iloc[test_rel].copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    out_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    out_df.to_csv(output_splits_csv, index=False, encoding="utf-8-sig")
    print(f"[DONE] Saved 70/15/15 visual symptom splits ({len(out_df)} samples) -> {output_splits_csv}")


def run_auto_labeling(
    model: str = DEFAULT_MODEL,
    input_csv: Optional[Path] = None,
    image_dir: Optional[Path] = None,
    source_filter: Optional[str] = None,
    output_csv: Path = DEFAULT_DRAFT_CSV,
    symptoms_csv: Path = VISUAL_SYMPTOMS_CSV,
    limit: Optional[int] = None,
    resume: bool = True,
    prepare_splits: bool = False,
    splits_out: Path = DEFAULT_SPLITS_CSV,
    seed: int = config.SEED,
) -> None:
    symptom_rows = load_visual_symptoms(symptoms_csv)
    valid_ids = {r["label_id"] for r in symptom_rows}
    system_prompt = build_system_prompt(symptom_rows)

    items = collect_input_images(input_csv, image_dir, source_filter, limit, seed)
    print(f"[INFO] Model: {model} | Target images: {len(items)} | Output: {output_csv}")

    done_files = set()
    file_exists = output_csv.is_file()
    if resume and file_exists:
        existing_df = pd.read_csv(output_csv, encoding="utf-8-sig")
        done_files = set(existing_df["filename"].astype(str))
        print(f"[INFO] Resuming: {len(done_files)} images already labeled, skipping them.")

    fieldnames = ["source", "filename", "image_path", "raw_label", "label_id", "ai_explanation"]
    mode = "a" if (resume and file_exists) else "w"
    encoding = "utf-8" if mode == "a" else "utf-8-sig"

    with open(output_csv, mode, newline="", encoding=encoding) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()

        for item in tqdm(items, desc="VLM Auto-Label"):
            if item["filename"] in done_files:
                continue
            img_path = Path(item["image_path"])
            if not img_path.is_file():
                continue

            symptoms, explanation = query_ollama_vlm(
                image_path=img_path,
                system_prompt=system_prompt,
                valid_ids=valid_ids,
                model=model,
            )
            writer.writerow(
                {
                    "source": item["source"],
                    "filename": item["filename"],
                    "image_path": str(img_path),
                    "raw_label": item["orig_label"],
                    "label_id": ";".join(symptoms),
                    "ai_explanation": explanation,
                }
            )
            f.flush()

    print(f"\n[DONE] Draft visual symptom labels saved to: {output_csv}")

    if prepare_splits:
        export_splits_from_draft(output_csv, splits_out, seed=seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-label coffee leaf images with pure visual symptoms via Ollama VLM.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Ollama vision model name (e.g. gemma4:12b).")
    parser.add_argument("--input-csv", type=Path, default=None, help="CSV with filename & image_path (defaults to dataset_splits.csv).")
    parser.add_argument("--image-dir", type=Path, default=None, help="Optional folder of raw images (e.g. 100 real-world field photos).")
    parser.add_argument("--source", type=str, default=None, help="Filter source column in input-csv (e.g. rocole or bracol).")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_DRAFT_CSV, help="Output draft CSV path.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of images to label (great for quick tests or 500-image subset).")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing output CSV instead of resuming.")
    parser.add_argument("--prepare-splits", action="store_true", help="Also generate 70/15/15 visual_dataset_splits.csv after labeling.")
    parser.add_argument("--splits-out", type=Path, default=DEFAULT_SPLITS_CSV, help="Output path for visual_dataset_splits.csv.")
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_auto_labeling(
        model=args.model,
        input_csv=args.input_csv,
        image_dir=args.image_dir,
        source_filter=args.source,
        output_csv=args.output_csv,
        limit=args.limit,
        resume=not args.no_resume,
        prepare_splits=args.prepare_splits,
        splits_out=args.splits_out,
        seed=args.seed,
    )
