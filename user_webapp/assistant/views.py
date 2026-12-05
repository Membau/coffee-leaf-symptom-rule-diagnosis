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
    get_ip_quota_status,
    get_tier_config,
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
            clean_diag_names = [d["diagnosis_vi"] for d in diag_out["data_mined_diagnoses"]]
            is_healthy_only = detected_ids == ["V_healthy_green"]

            if not is_healthy_only:
                adv_ids = {adv["rule_id"] for adv in diag_out["expert_advisories_and_questions"]}
                matched_q = []
                for adv in diag_out["expert_advisories_and_questions"]:
                    rid = adv["rule_id"]
                    if rid == "E05" and "E08" in adv_ids:
                        continue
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

        has_prior_context = any(m.get("image_url") for m in session["messages"]) or len(session["messages"]) >= 2
        if uploaded:
            stage_directive = (
                "\n[CHỈ THỊ LƯỢT NÀY: Bà con vừa gửi ảnh lá cà phê. "
                "1) BẮT ĐẦU ngay câu đầu tiên bằng nhận định sơ bộ rõ ràng: lá đang khỏe mạnh hay đang nghi ngờ mắc bệnh gì (KHÔNG nêu số %). "
                "2) Nếu lá có dấu hiệu bệnh, chỉ hỏi ngắn gọn 1–2 câu dạng Có/Không hoặc chọn nhanh để bà con bấm chọn xác nhận bên dưới. "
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

        llm_msgs = [{"role": "system", "content": load_system_prompt()}]
        for m in session["messages"][-12:]:
            llm_msgs.append({"role": m["role"], "content": m.get("llm_content") or m["content"]})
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
