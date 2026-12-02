import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from django.conf import settings
from django.http import HttpRequest, HttpResponse
from django.shortcuts import redirect, render

import config
from diagnose import EXPERT_FALLBACK_RULES, diagnose_from_symptoms
from mine_rules import MINED_RULES_CSV
from predict import predict_symptoms

LOG_FILE = settings.OUTPUTS_ROOT / "inference_logs.jsonl"
VISUAL_SYMPTOMS_CSV = settings.PROJECT_ROOT / "visual_symptoms.csv"

# Quick interactive choices for expert disambiguation rules (E01-E08, aligned with benh&dinhduong.docx)
DISAMBIGUATION_CHOICES: Dict[str, List[Dict[str, str]]] = {
    "E01": [
        {"label": "Lá già vàng đều, rễ khỏe", "conclusion": "Thiếu Đạm (N) — Đa lượng (AR08)"},
        {"label": "Lá già vàng từ mép vào gân + rễ thối đen/u sưng", "conclusion": "Bệnh vàng lá thối rễ — Nấm & Tuyến trùng (AR06)"},
        {"label": "Lá non vàng chanh đồng đều", "conclusion": "Thiếu Lưu huỳnh (S) — Trung lượng (AR12)"},
        {"label": "Lá non trắng bệch, chỉ còn gân chính xanh", "conclusion": "Thiếu Sắt (Fe) — Vi lượng (AR16)"},
    ],
    "E02": [
        {"label": "Lá già (không có bột vàng cam mặt dưới)", "conclusion": "Thiếu Magie (Mg) — Trung lượng (AR11)"},
        {"label": "Lá non nhỏ hẹp mũi mác, mọc chụm hoa thị", "conclusion": "Thiếu Kẽm (Zn) — Vi lượng (AR14)"},
        {"label": "Mặt dưới lá có bột mịn vàng cam", "conclusion": "Bệnh gỉ sắt — Hemileia vastatrix (AR01)"},
    ],
    "E03": [
        {"label": "Lá già cháy khô mép nâu sẫm như táp lửa", "conclusion": "Thiếu Kali (K) — Đa lượng (AR10)"},
        {"label": "Lá già xanh đậm xỉn, mép/chóp tím đỏ nâu đồng", "conclusion": "Thiếu Lân (P) — Đa lượng (AR09)"},
        {"label": "Lá non quăn biến dạng, cháy nâu chóp", "conclusion": "Thiếu Canxi (Ca) — Trung lượng (AR13)"},
    ],
    "E04": [
        {"label": "Lá non quăn mép kèm cháy nâu chóp", "conclusion": "Thiếu Canxi (Ca) — Trung lượng (AR13)"},
        {"label": "Lá non dày giòn xoăn chóp + rụng hoa/nứt vỏ quả", "conclusion": "Thiếu Bo (B) — Vi lượng (AR15)"},
        {"label": "Lá non nhỏ hẹp mũi mác, mọc chụm bó chổi", "conclusion": "Thiếu Kẽm (Zn) — Vi lượng (AR14)"},
    ],
    "E05": [
        {"label": "Mặt lá/quả hướng nắng gắt", "conclusion": "Cháy nắng / Táp nắng (Tổn thương sinh lý)"},
        {"label": "Cành khô từ ngọn + vết lõm nâu đen cành/quả", "conclusion": "Bệnh khô cành, khô quả / Thán thư (AR02)"},
        {"label": "Cây con thối nâu thắt cổ rễ sát mặt đất", "conclusion": "Bệnh lở cổ rễ — Rhizoctonia solani (AR07)"},
    ],
    "E06": [
        {"label": "Phấn hồng bao quanh vỏ cành / chỗ phân cành", "conclusion": "Bệnh nấm hồng — Corticium salmonicolor (AR03)"},
        {"label": "Đốm nhung mịn đỏ gạch mặt trên lá", "conclusion": "Bệnh tảo đỏ — Cephaleuros virescens (AR05)"},
        {"label": "Muội đen như nhọ nồi", "conclusion": "Bệnh nấm bồ hóng (kiểm tra thêm Rệp sáp/Rầy mềm)"},
        {"label": "Bông trắng như sáp ở chùm quả/nách lá", "conclusion": "Rệp sáp hại cà phê"},
    ],
    "E07": [
        {"label": "Mặt dưới lá có lớp bột mịn vàng cam", "conclusion": "Bệnh gỉ sắt — Hemileia vastatrix (AR01)"},
        {"label": "Mặt trên có đốm tròn nâu tâm xám trắng viền vàng", "conclusion": "Bệnh đốm mắt cua — Cercospora coffeicola (AR04)"},
    ],
    "E08": [
        {"label": "Có mảng cháy nâu đen lớn / khô cành từ ngọn / đen quả", "conclusion": "Bệnh khô cành, khô quả / Thán thư — Colletotrichum gloeosporioides (AR02)"},
        {"label": "Chỉ cháy khô rìa mép lá già, không đen quả/khô cành", "conclusion": "Thiếu Kali (K) — Đa lượng (AR10)"},
    ],
}


def _load_symptom_names() -> Dict[str, str]:
    if not VISUAL_SYMPTOMS_CSV.is_file():
        return {}
    df = pd.read_csv(VISUAL_SYMPTOMS_CSV, encoding="utf-8-sig").fillna("")
    return dict(zip(df["label_id"], df["name_vi"]))


def _append_log(entry: Dict[str, Any]) -> None:
    settings.OUTPUTS_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _list_sample_images() -> List[str]:
    if not settings.TEST_IMG_ROOT.is_dir():
        return []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    return sorted([p.name for p in settings.TEST_IMG_ROOT.iterdir() if p.suffix.lower() in exts])


def diagnose_view(request: HttpRequest) -> HttpResponse:
    sample_images = _list_sample_images()
    symptom_names = _load_symptom_names()

    context: Dict[str, Any] = {
        "active_tab": "diagnose",
        "sample_images": sample_images,
        "vision_threshold": 0.50,
        "rule_conf": 0.50,
        "result": None,
        "error": None,
    }

    if request.method == "POST":
        try:
            vision_threshold = float(request.POST.get("vision_threshold", 0.50))
            rule_conf = float(request.POST.get("rule_conf", 0.50))
            context["vision_threshold"] = vision_threshold
            context["rule_conf"] = rule_conf

            uploaded = request.FILES.get("image")
            sample_name = request.POST.get("sample_image", "").strip()

            if uploaded:
                settings.MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                safe_name = f"{ts}_{Path(uploaded.name).name}"
                saved_path = settings.MEDIA_ROOT / safe_name
                with open(saved_path, "wb+") as dest:
                    for chunk in uploaded.chunks():
                        dest.write(chunk)
                image_path = saved_path
                image_url = f"/media/{safe_name}"
                source_label = f"upload:{safe_name}"
            elif sample_name:
                candidate = settings.TEST_IMG_ROOT / Path(sample_name).name
                if not candidate.is_file():
                    raise FileNotFoundError(f"Không tìm thấy ảnh mẫu: {sample_name}")
                image_path = candidate
                image_url = f"/test_img/{candidate.name}"
                source_label = f"sample:{candidate.name}"
            else:
                raise ValueError("Vui lòng chọn tải lên 1 ảnh hoặc bấm chọn ảnh mẫu.")

            t0 = time.perf_counter()
            vision_out = predict_symptoms(
                image_path=str(image_path),
                threshold=vision_threshold,
                labels_csv=VISUAL_SYMPTOMS_CSV,
            )
            t1 = time.perf_counter()

            detected_ids = [d["label_id"] for d in vision_out["detected_symptoms"]]
            diag_out = diagnose_from_symptoms(
                detected_ids,
                conf_threshold=rule_conf,
                symptom_scores=vision_out["all_scores"],
            )
            t2 = time.perf_counter()

            vision_ms = round((t1 - t0) * 1000, 1)
            rule_ms = round((t2 - t1) * 1000, 1)

            # Build full sorted symptom bar list for debugging thresholds
            score_bars = []
            for lbl_id, score in sorted(vision_out["all_scores"].items(), key=lambda kv: kv[1], reverse=True):
                score_bars.append(
                    {
                        "label_id": lbl_id,
                        "name_vi": symptom_names.get(lbl_id, lbl_id),
                        "score": score,
                        "pct": round(score * 100, 1),
                        "active": score >= vision_threshold,
                    }
                )

            # Attach interactive choices to each expert advisory
            advisories = []
            for adv in diag_out["expert_advisories_and_questions"]:
                adv_copy = dict(adv)
                adv_copy["choices"] = DISAMBIGUATION_CHOICES.get(adv["rule_id"], [])
                advisories.append(adv_copy)

            full_payload = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "source": source_label,
                "vision_threshold": vision_threshold,
                "rule_conf": rule_conf,
                "timing_ms": {"vision": vision_ms, "rules": rule_ms, "total": round(vision_ms + rule_ms, 1)},
                "input_symptoms": diag_out["input_symptoms"],
                "data_mined_diagnoses": diag_out["data_mined_diagnoses"],
                "expert_advisories_and_questions": diag_out["expert_advisories_and_questions"],
                "all_scores": vision_out["all_scores"],
            }
            _append_log(full_payload)

            context["result"] = {
                "image_url": image_url,
                "source_label": source_label,
                "score_bars": score_bars,
                "detected_count": len(detected_ids),
                "diagnoses": diag_out["data_mined_diagnoses"],
                "advisories": advisories,
                "timing": full_payload["timing_ms"],
                "raw_json": json.dumps(full_payload, indent=2, ensure_ascii=False),
            }
        except Exception as exc:
            err_msg = str(exc)
            context["error"] = err_msg
            _append_log(
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "source": "error",
                    "error": err_msg,
                    "traceback": traceback.format_exc(limit=4),
                }
            )

    return render(request, "diagnosis/diagnose.html", context)


def rules_view(request: HttpRequest) -> HttpResponse:
    disease_filter = request.GET.get("disease", "").strip()
    min_conf = float(request.GET.get("min_conf", 0.0) or 0.0)

    mined_rules = []
    diseases = []
    if MINED_RULES_CSV.is_file():
        df = pd.read_csv(MINED_RULES_CSV, encoding="utf-8-sig")
        diseases = sorted(df["consequent_vi"].dropna().unique().tolist())
        if disease_filter:
            df = df[df["consequent_vi"] == disease_filter]
        if min_conf > 0:
            df = df[df["confidence"] >= min_conf]
        for _, r in df.iterrows():
            row = r.to_dict()
            row["antecedent_list"] = [s.strip() for s in str(row["antecedents"]).split(";") if s.strip()]
            mined_rules.append(row)

    expert_rules = [
        {
            "rule_id": r["rule_id"],
            "required": sorted(r["required"]),
            "exclude": sorted(r.get("exclude", set())),
            "diagnosis_vi": r["diagnosis_vi"],
            "question": r["disambiguation_question"],
        }
        for r in EXPERT_FALLBACK_RULES
    ]

    return render(
        request,
        "diagnosis/rules.html",
        {
            "active_tab": "rules",
            "mined_rules": mined_rules,
            "total_mined": len(mined_rules),
            "diseases": diseases,
            "disease_filter": disease_filter,
            "min_conf": min_conf,
            "expert_rules": expert_rules,
        },
    )


def metrics_view(request: HttpRequest) -> HttpResponse:
    charts = []
    chart_specs = [
        ("training_curves.png", "Biểu đồ huấn luyện (Train/Val Loss & Macro F1)"),
        ("confusion_matrix.png", "Ma trận nhầm lẫn từng triệu chứng (Tập Test)"),
        ("symptom_disease_heatmap.png", "Bản đồ nhiệt xác suất P(Bệnh lý | Triệu chứng)"),
    ]
    for fname, title in chart_specs:
        fpath = settings.OUTPUTS_ROOT / fname
        if fpath.is_file():
            charts.append({"url": f"/outputs/{fname}", "title": title, "filename": fname})

    cls_report_path = settings.OUTPUTS_ROOT / "classification_report.txt"
    cls_report = cls_report_path.read_text(encoding="utf-8") if cls_report_path.is_file() else ""

    rule_report_path = settings.OUTPUTS_ROOT / "rule_mining_report.md"
    rule_report = rule_report_path.read_text(encoding="utf-8") if rule_report_path.is_file() else ""

    label_map_text = ""
    if config.LABEL_MAP_PATH.is_file():
        label_map_text = config.LABEL_MAP_PATH.read_text(encoding="utf-8")

    return render(
        request,
        "diagnosis/metrics.html",
        {
            "active_tab": "metrics",
            "charts": charts,
            "cls_report": cls_report,
            "rule_report": rule_report,
            "label_map_text": label_map_text,
        },
    )


def logs_view(request: HttpRequest) -> HttpResponse:
    entries: List[Dict[str, Any]] = []
    if LOG_FILE.is_file():
        lines = LOG_FILE.read_text(encoding="utf-8").splitlines()
        for line in reversed(lines[-100:]):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                obj["pretty_json"] = json.dumps(obj, indent=2, ensure_ascii=False)
                entries.append(obj)
            except json.JSONDecodeError:
                continue

    return render(
        request,
        "diagnosis/logs.html",
        {
            "active_tab": "logs",
            "entries": entries,
            "log_file_path": str(LOG_FILE),
        },
    )


def clear_logs_view(request: HttpRequest) -> HttpResponse:
    if request.method == "POST" and LOG_FILE.is_file():
        LOG_FILE.unlink()
    return redirect("logs")
