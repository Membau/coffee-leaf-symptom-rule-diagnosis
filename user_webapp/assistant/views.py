import json
import logging
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

from django.conf import settings
from django.http import FileResponse, Http404, HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from PIL import Image, ImageOps

from diagnose import diagnose_from_symptoms
from llm_chat import (
    JUDGE_COOKIE_NAME,
    JUDGE_COOKIE_SALT,
    OWNER_COOKIE_NAME,
    OWNER_COOKIE_SALT,
    call_gemini_chat,
    check_ip_limit,
    check_referral_attempts,
    clear_referral_failures,
    consume_ip_limit,
    create_session,
    delete_session,
    export_finetune_jsonl,
    get_client_ip,
    get_fertilizer_quick_questions,
    get_ip_quota_status,
    get_realtime_fertilizer_context,
    get_tier_config,
    is_fertilizer_query,
    list_sessions,
    load_session,
    load_system_prompt,
    rate_message,
    record_referral_failure,
    save_session,
    verify_referral_code,
)
from predict import predict_symptoms

logger = logging.getLogger(__name__)

VISUAL_SYMPTOMS_CSV = settings.PROJECT_ROOT / "visual_symptoms.csv"
LOGO_FILE = Path(__file__).resolve().parent / "static" / "assistant" / "logo.png"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_MESSAGE_CHARS = 2000
MAX_IMAGE_EDGE = 1600
SAFE_MEDIA_RE = re.compile(r"^[a-zA-Z0-9_-]+\.(jpg|jpeg|png|webp)$")
OWNER_ID_RE = re.compile(r"^[0-9a-f]{32}$")
ALLOWED_PIL_FORMATS: Dict[str, Tuple[str, str]] = {
    "JPEG": (".jpg", "JPEG"),
    "PNG": (".png", "PNG"),
    "WEBP": (".webp", "WEBP"),
}
MEDIA_CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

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

HIGH_CONFIDENCE_THRESHOLD = 0.85

FALLBACK_QUICK_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "D_rust": {
        "question": "Lật mặt dưới lá có thấy lớp bột mịn màu vàng cam không?",
        "options": ["Có lớp bột mịn màu vàng cam", "Không có bột cam, chỉ thấy đốm vàng/nâu", "Tôi không biết"],
    },
    "D_cercospora": {
        "question": "Các đốm tròn trên mặt lá có tâm xám trắng và viền vàng rõ không?",
        "options": ["Có đốm tròn tâm xám viền vàng", "Không rõ viền vàng, đốm nâu đen lan rộng", "Tôi không biết"],
    },
    "D_miner": {
        "question": "Trên phiến lá có thấy đường đục ngoằn ngoèo màu trắng/nâu nhạt không?",
        "options": ["Có đường đục ngoằn ngoèo rõ", "Không thấy đường đục, chỉ thấy mảng cháy", "Tôi không biết"],
    },
    "D_phoma": {
        "question": "Mảng cháy nâu đen trên lá có kèm khô cành từ ngọn hoặc đen quả không?",
        "options": ["Có kèm khô cành / đen quả", "Không, chỉ bị cháy trên lá", "Tôi không biết"],
    },
    "_DEFAULT": {
        "question": "Triệu chứng này xuất hiện chủ yếu ở lá già hay lá non trên cây?",
        "options": ["Chủ yếu ở lá già tầng dưới", "Chủ yếu ở lá non / đọt non", "Bị rải rác cả lá già và lá non", "Tôi không biết"],
    },
}


def _cookie_secure(request: HttpRequest) -> bool:
    return bool(getattr(settings, "SECURE_COOKIES", False) or request.is_secure())


def _get_or_create_owner_id(request: HttpRequest) -> Tuple[str, bool]:
    val = request.get_signed_cookie(OWNER_COOKIE_NAME, default="", salt=OWNER_COOKIE_SALT)
    if isinstance(val, str) and OWNER_ID_RE.fullmatch(val):
        return val, False
    return uuid.uuid4().hex, True


def _attach_owner_cookie(request: HttpRequest, response: HttpResponse, owner_id: str) -> None:
    response.set_signed_cookie(
        OWNER_COOKIE_NAME,
        owner_id,
        salt=OWNER_COOKIE_SALT,
        max_age=180 * 24 * 3600,
        httponly=True,
        samesite="Lax",
        secure=_cookie_secure(request),
    )


def _save_validated_image(uploaded, media_root: Path) -> Tuple[Path, str]:
    if uploaded.size > MAX_UPLOAD_BYTES:
        raise ValueError("Ảnh tải lên vượt quá giới hạn tối đa 5 MB.")

    try:
        with Image.open(uploaded) as probe_img:
            probe_img.verify()
    except Exception as exc:
        raise ValueError("Tệp tải lên không phải ảnh hợp lệ (chỉ hỗ trợ JPG, PNG, WEBP).") from exc

    uploaded.seek(0)
    try:
        with Image.open(uploaded) as raw_img:
            fmt = (raw_img.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                raise ValueError("Định dạng ảnh chưa được hỗ trợ (chỉ chấp nhận JPG, PNG, WEBP).")
            if max(raw_img.size) > 8000:
                raise ValueError("Kích thước ảnh quá lớn (tối đa 8000 px mỗi cạnh).")

            img = ImageOps.exif_transpose(raw_img)
            ext, pil_fmt = ALLOWED_PIL_FORMATS[fmt]
            if pil_fmt == "JPEG" and img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            elif pil_fmt in ("PNG", "WEBP") and img.mode not in ("RGB", "RGBA", "L"):
                img = img.convert("RGB")
            img.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE))

            media_root.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_name = f"user_{ts}_{uuid.uuid4().hex[:8]}{ext}"
            saved_path = media_root / safe_name
            save_kwargs = {"quality": 90} if pil_fmt in ("JPEG", "WEBP") else {}
            img.save(saved_path, format=pil_fmt, **save_kwargs)
            return saved_path, safe_name
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Không thể xử lý tệp ảnh tải lên.") from exc


def serve_uploaded_image(request: HttpRequest, filename: str) -> HttpResponse:
    if not SAFE_MEDIA_RE.match(filename):
        raise Http404("File not found")

    media_root = settings.MEDIA_ROOT.resolve()
    target = (media_root / filename).resolve()
    if target.parent != media_root or not target.is_file():
        raise Http404("File not found")

    ctype = MEDIA_CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
    resp = FileResponse(target.open("rb"), content_type=ctype)
    resp["X-Content-Type-Options"] = "nosniff"
    resp["Content-Security-Policy"] = "default-src 'none'"
    resp["Cache-Control"] = "private, max-age=86400"
    return resp


def serve_logo(request: HttpRequest) -> HttpResponse:
    if not LOGO_FILE.is_file():
        raise Http404("Logo not found")
    resp = FileResponse(LOGO_FILE.open("rb"), content_type="image/png")
    resp["X-Content-Type-Options"] = "nosniff"
    resp["Cache-Control"] = "public, max-age=604800"
    return resp


def _get_request_tier(request: HttpRequest) -> str:
    val = request.get_signed_cookie(JUDGE_COOKIE_NAME, default="", salt=JUDGE_COOKIE_SALT)
    return "judge" if val == "active" else "user"


def chat_home_view(request: HttpRequest, session_id: str = "") -> HttpResponse:
    owner_id, is_new_owner = _get_or_create_owner_id(request)
    sessions = list_sessions(owner_id=owner_id)
    active_session = load_session(session_id, owner_id=owner_id) if session_id else None
    if session_id and active_session is None:
        resp = redirect("chat_home")
        if is_new_owner:
            _attach_owner_cookie(request, resp, owner_id)
        return resp

    tier = _get_request_tier(request)
    tier_cfg = get_tier_config(tier)
    quota = get_ip_quota_status(get_client_ip(request), tier)

    resp = render(
        request,
        "assistant/chat.html",
        {
            "sessions": sessions,
            "active_session": active_session,
            "tier": tier,
            "is_judge": tier == "judge",
            "llm_model": tier_cfg["primary_model"],
            "quota": quota,
        },
    )
    if is_new_owner:
        _attach_owner_cookie(request, resp, owner_id)
    return resp


def referral_api(request: HttpRequest) -> JsonResponse:
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed"}, status=405)

    try:
        payload = json.loads(request.body.decode("utf-8"))
    except Exception:
        return JsonResponse({"error": "Dữ liệu không hợp lệ."}, status=400)

    action = str(payload.get("action", "activate")).strip().lower()
    client_ip = get_client_ip(request)

    if action == "deactivate":
        user_cfg = get_tier_config("user")
        resp = JsonResponse(
            {
                "ok": True,
                "tier": "user",
                "model": user_cfg["primary_model"],
                "quota": get_ip_quota_status(client_ip, "user"),
            }
        )
        resp.delete_cookie(JUDGE_COOKIE_NAME)
        return resp

    allowed_ref, wait_sec = check_referral_attempts(client_ip)
    if not allowed_ref:
        wait_min = max(1, (wait_sec + 59) // 60)
        return JsonResponse(
            {"error": f"Bạn đã nhập sai mã giới thiệu quá nhiều lần. Vui lòng thử lại sau khoảng {wait_min} phút."},
            status=429,
        )

    code = str(payload.get("code", "")).strip()
    if not verify_referral_code(code):
        record_referral_failure(client_ip)
        return JsonResponse({"error": "Mã giới thiệu không hợp lệ. Vui lòng kiểm tra lại."}, status=400)

    clear_referral_failures(client_ip)
    judge_cfg = get_tier_config("judge")
    resp = JsonResponse(
        {
            "ok": True,
            "tier": "judge",
            "model": judge_cfg["primary_model"],
            "quota": get_ip_quota_status(client_ip, "judge"),
        }
    )
    resp.set_signed_cookie(
        JUDGE_COOKIE_NAME,
        "active",
        salt=JUDGE_COOKIE_SALT,
        max_age=7 * 24 * 3600,
        httponly=True,
        samesite="Lax",
        secure=_cookie_secure(request),
    )
    return resp


def chat_send_api(request: HttpRequest) -> JsonResponse:
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed"}, status=405)

    owner_id, is_new_owner = _get_or_create_owner_id(request)
    try:
        tier = _get_request_tier(request)
        client_ip = get_client_ip(request)
        allowed, limit_err, quota = check_ip_limit(client_ip, tier)
        if not allowed:
            return JsonResponse({"error": limit_err, "quota": quota, "rate_limited": True}, status=429)

        user_text = request.POST.get("message", "").strip()
        session_id = request.POST.get("session_id", "").strip()
        uploaded = request.FILES.get("image")

        if not user_text and not uploaded:
            return JsonResponse({"error": "Vui lòng nhập câu hỏi hoặc đính kèm ảnh lá cà phê."}, status=400)
        if len(user_text) > MAX_MESSAGE_CHARS:
            return JsonResponse({"error": f"Tin nhắn quá dài (tối đa {MAX_MESSAGE_CHARS} ký tự)."}, status=400)

        image_url = ""
        saved_path = None
        if uploaded:
            try:
                saved_path, safe_name = _save_validated_image(uploaded, settings.MEDIA_ROOT)
            except ValueError as img_err:
                return JsonResponse({"error": str(img_err)}, status=400)
            image_url = f"/media/{safe_name}"

        session = load_session(session_id, owner_id=owner_id) if session_id else None
        if session is None:
            title_seed = user_text[:45] if user_text else "Phân tích ảnh lá cà phê"
            session = create_session(title=title_seed, tier=tier, owner_id=owner_id)

        diagnosis_summary = None
        quick_questions: List[Dict[str, Any]] = []
        context_block = ""
        is_high_confidence = False
        is_healthy_only = False
        is_co_infection = False

        if saved_path is not None:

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
            }

            clean_sym_names = [d["name_vi"] or d["label_id"] for d in vision_out["detected_symptoms"]]
            diags = diag_out["data_mined_diagnoses"]
            non_healthy_diags = [d for d in diags if d["diagnosis_id"] != "D_healthy"]
            advisories = diag_out["expert_advisories_and_questions"]
            secondary_candidates = diag_out.get("secondary_candidates", [])
            clean_diag_names = [d["diagnosis_vi"] for d in diags]
            is_healthy_only = detected_ids == ["V_healthy_green"] and not secondary_candidates

            high_conf_diags = [
                d for d in non_healthy_diags if float(d["effective_confidence"]) >= HIGH_CONFIDENCE_THRESHOLD
            ]
            is_co_infection = len(high_conf_diags) >= 2

            if is_healthy_only:
                is_high_confidence = float(vision_out["all_scores"].get("V_healthy_green", 0.0)) >= HIGH_CONFIDENCE_THRESHOLD
            elif is_co_infection:
                is_high_confidence = len(advisories) == 0 and not secondary_candidates
            else:
                top_conf = float(non_healthy_diags[0]["effective_confidence"]) if non_healthy_diags else 0.0
                second_conf = float(non_healthy_diags[1]["effective_confidence"]) if len(non_healthy_diags) > 1 else 0.0
                is_high_confidence = (
                    bool(non_healthy_diags)
                    and top_conf >= HIGH_CONFIDENCE_THRESHOLD
                    and len(advisories) == 0
                    and not secondary_candidates
                    and (top_conf - second_conf >= 0.15)
                )

            if not is_high_confidence:
                adv_ids = {adv["rule_id"] for adv in advisories}
                matched_q = []
                for adv in advisories:
                    rid = adv["rule_id"]
                    if rid == "E05" and "E08" in adv_ids:
                        continue
                    q_spec = CHAT_QUICK_QUESTIONS.get(rid)
                    if q_spec:
                        matched_q.append((q_spec["priority"], {"question": q_spec["question"], "options": q_spec["options"]}))
                matched_q.sort(key=lambda x: x[0])
                quick_questions = [item[1] for item in matched_q[:2]]

                # If borderline secondary co-infection is suspected, add its quick-confirm question
                existing_q_texts = {q["question"] for q in quick_questions}
                for sec in secondary_candidates:
                    if len(quick_questions) >= 2:
                        break
                    fb_sec = FALLBACK_QUICK_QUESTIONS.get(sec["diagnosis_id"])
                    if fb_sec and fb_sec["question"] not in existing_q_texts:
                        quick_questions.append({"question": fb_sec["question"], "options": fb_sec["options"]})
                        existing_q_texts.add(fb_sec["question"])

                if not quick_questions:
                    top_diag_id = non_healthy_diags[0]["diagnosis_id"] if non_healthy_diags else "_DEFAULT"
                    fb = FALLBACK_QUICK_QUESTIONS.get(top_diag_id, FALLBACK_QUICK_QUESTIONS["_DEFAULT"])
                    quick_questions = [{"question": fb["question"], "options": fb["options"]}]

            q_prompts = [q["question"] for q in quick_questions]
            sec_names = [s["diagnosis_vi"] for s in secondary_candidates]
            context_block = (
                "\n\n[THÔNG TIN NỘI BỘ TỪ ẢNH — KHÔNG ĐƯỢC NÊU % HAY MÃ KỸ THUẬT CHO NGƯỜI DÙNG]\n"
                f"- Dấu hiệu quan sát thấy trên ảnh: {', '.join(clean_sym_names) or 'chưa rõ'}\n"
                f"- Nhận định sơ bộ: {'; '.join(clean_diag_names) or ('Lá khỏe mạnh' if is_healthy_only else 'chưa xác định rõ')}\n"
                + ("- Trạng thái: PHÁT HIỆN BỆNH KÉP (ĐỒNG NHIỄM NHIỀU BỆNH CÙNG LÚC)\n" if len(non_healthy_diags) >= 2 else "")
                + (f"- Nghi ngờ bệnh phụ đi kèm (cần xác minh): {', '.join(sec_names)}\n" if sec_names else "")
                + f"- Mức độ rõ ràng của chẩn đoán: {'ĐỦ RÕ — KHÔNG CẦN HỎI XÁC MINH' if is_high_confidence else 'CẦN XÁC MINH THÊM'}\n"
                + (f"- 1–2 câu hỏi xác minh cần hỏi bà con: {'; '.join(q_prompts)}\n" if q_prompts else "")
            )

        display_user_text = user_text or "Hãy phân tích triệu chứng và chẩn đoán giúp tôi bức ảnh lá cà phê này."
        has_prior_context = any(m.get("image_url") for m in session["messages"]) or len(session["messages"]) >= 2
        is_fert_turn = (not uploaded) and is_fertilizer_query(display_user_text)

        if is_fert_turn:
            context_block += f"\n\n[{get_realtime_fertilizer_context()}]"
            if not has_prior_context:
                quick_questions = get_fertilizer_quick_questions(display_user_text)

        llm_user_content = display_user_text + context_block

        if uploaded and is_high_confidence:
            if is_healthy_only:
                stage_directive = (
                    "\n[LƯỢT 1 — LÁ KHỎE MẠNH RÕ RÀNG: Kết luận lá đang khỏe mạnh ngay câu đầu, "
                    "không cần hỏi xác minh lại. Gợi ý ngắn 2–3 lưu ý chăm sóc phòng ngừa tại vườn + hỏi thăm nhẹ ở cuối. Không số %.]"
                )
            elif is_co_infection:
                stage_directive = (
                    "\n[LƯỢT 1 — BỆNH KÉP (ĐỒNG NHIỄM) ĐỦ RÕ: Không cần hỏi xác minh lại. Nêu rõ cả các bệnh đang đồng nhiễm ngay câu đầu, "
                    "rồi trả lời ấm áp 3 ý: (1) Phân tích từng bệnh hại đang xuất hiện cùng lúc, (2) Thiếu dinh dưỡng kèm theo (nếu có), "
                    "(3) 3–4 cách chăm sóc và xử lý phối hợp an toàn tại vườn (nhắc không tự ý pha trộn thuốc bừa bãi) + hỏi thăm nhẹ ở cuối. Không số %.]"
                )
            else:
                stage_directive = (
                    "\n[LƯỢT 1 — CHẨN ĐOÁN ĐỦ RÕ: Không cần hỏi xác minh lại. Nêu kết luận bệnh rõ ràng ngay câu đầu, "
                    "rồi trả lời ấm áp 3 ý: (1) Bệnh hại, (2) Thiếu dinh dưỡng kèm theo (nếu có), (3) 3–4 cách chăm sóc an toàn tại vườn + hỏi thăm nhẹ ở cuối. Không số %.]"
                )
        elif uploaded:
            stage_directive = (
                "\n[LƯỢT 1 — CẦN XÁC MINH: Nêu nhận định sơ bộ ngắn gọn ngay câu đầu (nhắc rõ nếu nghi ngờ bệnh kép/bệnh phụ đi kèm, không số %); "
                "chỉ hỏi đúng 1–2 câu xác minh liệt kê bên trên để khớp nút chọn trên giao diện, chưa hướng dẫn dài.]"
            )
        elif is_fert_turn:
            if quick_questions:
                q_fert = "; ".join(q["question"] for q in quick_questions)
                stage_directive = (
                    f"\n[TƯ VẤN PHÂN BÓN THEO MÙA VỤ THỰC TẾ: Dựa đúng vào thời gian thực tế (hoặc tháng bà con hỏi) và CHỈ gợi ý trong 3 nhóm NPK cho phép; "
                    f"nêu gợi ý sơ bộ ngắn gọn theo mùa, sau đó mời bà con chọn nhanh thông tin bổ sung ({q_fert}) ở các nút bên dưới để tư vấn sát đất và tình trạng cây hơn.]"
                )
            else:
                stage_directive = (
                    "\n[TƯ VẤN PHÂN BÓN CHI TIẾT: Dựa đúng vào thời gian thực tế (hoặc tháng bà con hỏi), loại đất và tình trạng cây; "
                    "CHỈ gợi ý công thức trong 3 nhóm NPK cho phép (Nhóm I/II/III), kèm lưu ý cách bón theo đất/thời tiết và nguyên tắc chữa bệnh trước nếu cây đang bệnh.]"
                )
        elif has_prior_context:
            stage_directive = (
                "\n[LƯỢT 2 — ĐÃ XÁC NHẬN: Nếu bà con chọn 'Tôi không biết', giải thích 1–2 khả năng dễ gặp nhất và chỉ cách kiểm tra nhanh ngoài vườn. "
                "Nếu đang tư vấn phân bón thì chốt nhóm NPK phù hợp (CHỈ trong 3 nhóm cho phép) kèm lưu ý theo đất/tình trạng cây; "
                "nếu đang chẩn đoán bệnh lá thì trả lời ấm áp 3 ý: (1) Bệnh hại, (2) Thiếu dinh dưỡng kèm theo, (3) 3–4 cách chăm sóc tại vườn + hỏi thăm ở cuối. Không số %.]"
            )
        else:
            stage_directive = (
                "\n[CHƯA GỬI ẢNH: Nếu chào hỏi thì chào lại ngắn gọn và mời gửi ảnh/mô tả; "
                "nếu đã mô tả chữ thì hỏi thêm 1–2 câu làm rõ. Không tự bịa triệu chứng.]"
            )

        recent_msgs = session["messages"][-6:]
        ctx_probe = "\n".join(
            [llm_user_content] + [str(m.get("llm_content") or m.get("content", "")) for m in recent_msgs[-4:]]
        )
        llm_msgs = [{"role": "system", "content": load_system_prompt(context_text=ctx_probe)}]
        for m in recent_msgs:
            raw_c = str(m.get("llm_content") or m.get("content", "")).strip()
            if len(raw_c) > 480:
                raw_c = raw_c[:480] + "..."
            llm_msgs.append({"role": m["role"], "content": raw_c})
        llm_msgs.append({"role": "user", "content": llm_user_content + stage_directive})

        t0 = time.perf_counter()
        reply_text, used_model = call_gemini_chat(llm_msgs, tier=tier)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        quota = consume_ip_limit(client_ip, tier)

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
            "model": used_model,
            "tier": tier,
            "timing_ms": elapsed_ms,
            "rating": "",
            "timestamp": now_str,
        }
        session["tier"] = tier
        session["model"] = used_model
        session["client_ip"] = client_ip
        session["messages"].append(user_entry)
        session["messages"].append(assistant_entry)
        save_session(session)
        export_finetune_jsonl()

        resp = JsonResponse(
            {
                "session_id": session["session_id"],
                "session_title": session["title"],
                "assistant_message": assistant_entry,
                "assistant_index": len(session["messages"]) - 1,
                "tier": tier,
                "model_used": used_model,
                "quota": quota,
            }
        )
        if is_new_owner:
            _attach_owner_cookie(request, resp, owner_id)
        return resp
    except Exception:
        logger.exception("chat_send_api failed")
        return JsonResponse(
            {"error": "Hệ thống AI đang bận hoặc gặp sự cố tạm thời. Vui lòng thử lại sau giây lát."},
            status=500,
        )


def chat_rate_api(request: HttpRequest) -> JsonResponse:
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed"}, status=405)
    try:
        owner_id, _ = _get_or_create_owner_id(request)
        payload = json.loads(request.body.decode("utf-8"))
        ok = rate_message(
            payload.get("session_id", ""),
            int(payload.get("msg_index", -1)),
            payload.get("rating", ""),
            owner_id=owner_id,
        )
        if not ok:
            return JsonResponse({"ok": False, "error": "Không tìm thấy hoặc không có quyền thao tác phiên chat này."}, status=403)
        return JsonResponse({"ok": True})
    except Exception:
        return JsonResponse({"error": "Yêu cầu đánh giá không hợp lệ."}, status=400)


def chat_delete_api(request: HttpRequest, session_id: str) -> HttpResponse:
    if request.method == "POST":
        owner_id, _ = _get_or_create_owner_id(request)
        delete_session(session_id, owner_id=owner_id, soft_delete=True)
    return redirect("chat_home")
