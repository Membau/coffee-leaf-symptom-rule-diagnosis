import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from django.conf import settings
from django.http import FileResponse, HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import redirect, render

import config
from diagnose import EXPERT_FALLBACK_RULES, diagnose_from_symptoms
from llm_chat import (
    call_gemini_chat,
    create_session,
    delete_session,
    export_finetune_jsonl,
    get_tier_config,
    list_sessions,
    load_session,
    load_system_prompt,
    rate_message,
    save_session,
)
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


# Short Yes/No or A/B quick-reply questions for the User /chat/ UI (max 2 per image)
CHAT_QUICK_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "E08": {
        "priority": 1,
        "question": "Cành có bị khô từ ngọn hoặc quả bị đen/rụng sớm không?",
        "options": ["Có, có khô cành / đen quả", "Không, chỉ bị trên lá", "Tôi không biết"],
    },
    "E05": {
        "priority": 2,
        "question": "Vết cháy nâu đen có kèm khô cành từ ngọn hay chỉ nằm ở mặt lá hướng nắng gắt?",
        "options": ["Có kèm khô cành / vết lõm trên quả", "Chỉ cháy ở mặt lá hướng nắng gắt", "Tôi không biết"],
    },
    "E07": {
        "priority": 3,
        "question": "Lật mặt dưới lá có thấy lớp bột mịn màu vàng cam không?",
        "options": ["Có lớp bột mịn màu vàng cam", "Không có bột cam, chỉ thấy đốm trên mặt lá", "Tôi không biết"],
    },
    "E03": {
        "priority": 4,
        "question": "Lá bị cháy mép chủ yếu là lá già hay lá non?",
        "options": ["Lá già (cháy khô nâu sẫm)", "Lá già (mép ngả tím đỏ)", "Lá non (quăn biến dạng)", "Tôi không biết"],
    },
    "E01": {
        "priority": 5,
        "question": "Lá vàng xuất hiện chủ yếu ở lá già hay lá non?",
        "options": ["Lá già vàng đều", "Lá già vàng từ mép vào gân + rễ thối", "Lá non vàng chanh / trắng bệch", "Tôi không biết"],
    },
    "E02": {
        "priority": 6,
        "question": "Lá vàng giữa gân xanh nằm ở lá già hay lá non nhỏ hẹp?",
        "options": ["Lá già kích thước bình thường", "Lá non nhỏ hẹp hình mũi mác", "Tôi không biết"],
    },
    "E04": {
        "priority": 7,
        "question": "Lá non xoăn biến dạng có kèm rụng hoa / nứt vỏ quả non không?",
        "options": ["Có rụng hoa / nứt vỏ quả non", "Không, chỉ cháy nâu chóp lá non", "Tôi không biết"],
    },
    "E06": {
        "priority": 8,
        "question": "Lớp phủ lạ trên cây có màu gì?",
        "options": ["Phấn hồng trên vỏ cành", "Nhung đỏ gạch mặt trên lá", "Muội đen như nhọ nồi / bông trắng", "Tôi không biết"],
    },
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


def chat_view(request: HttpRequest, session_id: str = "") -> HttpResponse:
    sessions = list_sessions()
    active_session = load_session(session_id) if session_id else None
    if session_id and active_session is None:
        return redirect("chat")

    return render(
        request,
        "diagnosis/chat.html",
        {
            "active_tab": "chat",
            "sessions": sessions,
            "active_session": active_session,
            "llm_model": get_tier_config("judge")["primary_model"],
        },
    )


def chat_send_api(request: HttpRequest) -> JsonResponse:
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed"}, status=405)

    try:
        user_text = request.POST.get("message", "").strip()
        session_id = request.POST.get("session_id", "").strip()
        uploaded = request.FILES.get("image")

        if not user_text and not uploaded:
            return JsonResponse({"error": "Vui lòng nhập câu hỏi hoặc đính kèm ảnh lá cà phê."}, status=400)

        session = load_session(session_id) if session_id else None
        if session is None:
            title_seed = user_text[:45] if user_text else f"Phân tích ảnh {Path(uploaded.name).name}"
            session = create_session(title=title_seed, tier="judge")

        image_url = ""
        diagnosis_summary = None
        quick_questions: List[Dict[str, Any]] = []
        context_block = ""

        if uploaded:
            settings.MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_name = f"chat_{ts}_{Path(uploaded.name).name}"
            saved_path = settings.MEDIA_ROOT / safe_name
            with open(saved_path, "wb+") as dest:
                for chunk in uploaded.chunks():
                    dest.write(chunk)
            image_url = f"/media/{safe_name}"

            vision_out = predict_symptoms(
                image_path=str(saved_path),
                threshold=0.50,
                labels_csv=VISUAL_SYMPTOMS_CSV,
            )
            detected_ids = [d["label_id"] for d in vision_out["detected_symptoms"]]
            diag_out = diagnose_from_symptoms(
                detected_ids,
                conf_threshold=0.50,
                symptom_scores=vision_out["all_scores"],
            )
            diagnosis_summary = {
                "detected_symptoms": [
                    f"{d['label_id']} ({d['name_vi']}: {round(d['confidence']*100, 1)}%)"
                    for d in vision_out["detected_symptoms"]
                ],
                "diagnoses": [
                    f"[{d['rule_id']}] {d['diagnosis_vi']} (eff_conf={d['effective_confidence']}, lift={d['lift']})"
                    for d in diag_out["data_mined_diagnoses"]
                ],
                "advisories": [
                    f"[{a['rule_id']}] {a['diagnosis_vi']} — Câu hỏi: {a['disambiguation_question']}"
                    for a in diag_out["expert_advisories_and_questions"]
                ],
            }
            clean_sym_names = [d["name_vi"] or d["label_id"] for d in vision_out["detected_symptoms"]]
            clean_diag_names = [d["diagnosis_vi"] for d in diag_out["data_mined_diagnoses"]]
            is_healthy_only = detected_ids == ["V_healthy_green"]

            # Pick at most 2 non-overlapping highest-priority short Yes/No or A/B quick-reply questions
            if not is_healthy_only:
                adv_ids = {adv["rule_id"] for adv in diag_out["expert_advisories_and_questions"]}
                matched_q = []
                for adv in diag_out["expert_advisories_and_questions"]:
                    rid = adv["rule_id"]
                    if rid == "E05" and "E08" in adv_ids:
                        continue  # Avoid duplicate dieback question when E08 is already present
                    q_spec = CHAT_QUICK_QUESTIONS.get(rid)
                    if q_spec:
                        matched_q.append((q_spec["priority"], {"question": q_spec["question"], "options": q_spec["options"]}))
                matched_q.sort(key=lambda x: x[0])
                quick_questions = [item[1] for item in matched_q[:2]]

            q_prompts = [q["question"] for q in quick_questions]
            context_block = (
                "\n\n[THÔNG TIN NỘI BỘ TỪ ẢNH — KHÔNG ĐƯỢC NÊU % HAY MÃ KỸ THUẬT CHO NGƯỜI DÙNG]\n"
                f"- Dấu hiệu quan sát thấy trên ảnh: {', '.join(clean_sym_names) or 'chưa rõ'}\n"
                f"- Nhận định sơ bộ: {'; '.join(clean_diag_names) or ('Lá khỏe mạnh' if is_healthy_only else 'chưa xác định rõ')}\n"
                f"- 1–2 câu hỏi xác minh cần hỏi bà con: {'; '.join(q_prompts) or 'không cần hỏi thêm nếu lá khỏe mạnh'}\n"
            )

        display_user_text = user_text or "Hãy phân tích triệu chứng và chẩn đoán giúp tôi bức ảnh lá cà phê này."
        llm_user_content = display_user_text + context_block

        # Dynamic stage instruction: 3 distinct cases (1: image uploaded, 2: follow-up answer, 3: normal greeting/text)
        has_prior_context = any(m.get("image_url") for m in session["messages"]) or len(session["messages"]) >= 2
        if uploaded:
            stage_directive = (
                "\n[CHỈ THỊ LƯỢT NÀY: Bà con vừa gửi ảnh lá cà phê. "
                "1) BẮT ĐẦU ngay câu đầu tiên bằng nhận định sơ bộ rõ ràng: lá đang khỏe mạnh hay đang nghi ngờ mắc bệnh gì (dựa trên 'Nhận định sơ bộ' ở trên, KHÔNG nêu số %). "
                "2) Nếu lá có dấu hiệu bệnh, chỉ hỏi ngắn gọn 1–2 câu dạng Có/Không hoặc chọn nhanh (theo gợi ý ở trên) để bà con bấm chọn xác nhận bên dưới. "
                "CHƯA viết hướng dẫn xử lý dài dòng ở lượt này.]"
            )
        elif has_prior_context:
            stage_directive = (
                "\n[CHỈ THỊ LƯỢT NÀY: Bà con đã xác nhận thêm thông tin. "
                "Nếu bà con chọn 'Tôi không biết', hãy giải thích 1–2 khả năng dễ gặp nhất dựa trên ảnh lá đã gửi, "
                "hướng dẫn bà con cách tự kiểm tra nhanh ngoài vườn và vẫn đưa ra lời khuyên chăm sóc an toàn. "
                "Hãy trả lời thật tự nhiên, ấm áp và dễ hiểu (xưng 'mình', gọi 'bà con'), giải thích rõ ràng 3 nội dung: "
                "(1) Cây có bị bệnh hại không và là bệnh gì, "
                "(2) Có dấu hiệu thiếu dinh dưỡng kèm theo không, "
                "(3) 3–4 gợi ý chăm sóc & xử lý cụ thể tại vườn, rồi hỏi thăm nhẹ nhàng ở cuối. KHÔNG viết cộc lốc, KHÔNG dùng số %. ]"
            )
        else:
            stage_directive = (
                "\n[CHỈ THỊ LƯỢT NÀY: Bà con CHƯA gửi ảnh nào. "
                "Nếu bà con chỉ chào hỏi thì chào lại thân thiện, ngắn gọn và mời bà con gửi ảnh lá cà phê hoặc mô tả triệu chứng đang gặp. "
                "Nếu bà con đã mô tả triệu chứng bằng chữ, hãy hỏi thêm 1–2 câu làm rõ trước khi kết luận. "
                "TUYỆT ĐỐI KHÔNG tự bịa triệu chứng lá khi bà con chưa nhắc tới!]"
            )

        # Build message list for Gemini (Dev console uses judge tier)
        llm_msgs = [{"role": "system", "content": load_system_prompt()}]
        for m in session["messages"][-12:]:
            llm_msgs.append({"role": m["role"], "content": m.get("llm_content") or m["content"]})
        llm_msgs.append({"role": "user", "content": llm_user_content + stage_directive})

        t0 = time.perf_counter()
        reply_text, used_model = call_gemini_chat(llm_msgs, tier="judge")
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        now_str = datetime.now().strftime("%H:%M:%S")
        user_entry = {
            "role": "user",
            "content": display_user_text,
            "llm_content": llm_user_content,
            "image_url": image_url,
            "diagnosis_summary": diagnosis_summary,
            "timestamp": now_str,
        }
        assistant_entry = {
            "role": "assistant",
            "content": reply_text,
            "quick_questions": quick_questions,
            "timing_ms": elapsed_ms,
            "rating": "",
            "timestamp": now_str,
        }
        session["messages"].append(user_entry)
        session["messages"].append(assistant_entry)
        save_session(session)
        export_finetune_jsonl()

        return JsonResponse(
            {
                "session_id": session["session_id"],
                "session_title": session["title"],
                "user_message": user_entry,
                "assistant_message": assistant_entry,
                "assistant_index": len(session["messages"]) - 1,
            }
        )
    except Exception as exc:
        return JsonResponse({"error": str(exc)}, status=500)


def chat_rate_api(request: HttpRequest) -> JsonResponse:
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed"}, status=405)
    try:
        payload = json.loads(request.body.decode("utf-8"))
        ok = rate_message(payload.get("session_id", ""), int(payload.get("msg_index", -1)), payload.get("rating", ""))
        return JsonResponse({"ok": ok})
    except Exception as exc:
        return JsonResponse({"error": str(exc)}, status=400)


def chat_delete_api(request: HttpRequest, session_id: str) -> HttpResponse:
    if request.method == "POST":
        delete_session(session_id)
    return redirect("chat")


def chat_export_view(request: HttpRequest) -> HttpResponse:
    only_good = request.GET.get("only_good") == "1"
    path = export_finetune_jsonl(only_good=only_good)
    return FileResponse(open(path, "rb"), as_attachment=True, filename=path.name)
