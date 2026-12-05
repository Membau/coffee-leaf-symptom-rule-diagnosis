import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from django.conf import settings
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import redirect, render

from diagnose import diagnose_from_symptoms
from llm_chat import (
    DEFAULT_LLM_MODEL,
    call_ollama_chat,
    create_session,
    delete_session,
    export_finetune_jsonl,
    list_sessions,
    load_session,
    load_system_prompt,
    rate_message,
    save_session,
)
from predict import predict_symptoms

VISUAL_SYMPTOMS_CSV = settings.PROJECT_ROOT / "visual_symptoms.csv"

CHAT_QUICK_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "E08": {
        "priority": 1,
        "question": "Cành có bị khô từ ngọn hoặc quả bị đen/rụng sớm không?",
        "options": ["Có, có khô cành / đen quả", "Không, chỉ bị trên lá"],
    },
    "E05": {
        "priority": 2,
        "question": "Vết cháy nâu đen có kèm khô cành từ ngọn hay chỉ nằm ở mặt lá hướng nắng gắt?",
        "options": ["Có kèm khô cành / vết lõm trên quả", "Chỉ cháy ở mặt lá hướng nắng gắt"],
    },
    "E07": {
        "priority": 3,
        "question": "Lật mặt dưới lá có thấy lớp bột mịn màu vàng cam không?",
        "options": ["Có lớp bột mịn màu vàng cam", "Không có bột cam, chỉ thấy đốm trên mặt lá"],
    },
    "E03": {
        "priority": 4,
        "question": "Lá bị cháy mép chủ yếu là lá già hay lá non?",
        "options": ["Lá già (cháy khô nâu sẫm)", "Lá già (mép ngả tím đỏ)", "Lá non (quăn biến dạng)"],
    },
    "E01": {
        "priority": 5,
        "question": "Lá vàng xuất hiện chủ yếu ở lá già hay lá non?",
        "options": ["Lá già vàng đều", "Lá già vàng từ mép vào gân + rễ thối", "Lá non vàng chanh / trắng bệch"],
    },
    "E02": {
        "priority": 6,
        "question": "Lá vàng giữa gân xanh nằm ở lá già hay lá non nhỏ hẹp?",
        "options": ["Lá già kích thước bình thường", "Lá non nhỏ hẹp hình mũi mác"],
    },
    "E04": {
        "priority": 7,
        "question": "Lá non xoăn biến dạng có kèm rụng hoa / nứt vỏ quả non không?",
        "options": ["Có rụng hoa / nứt vỏ quả non", "Không, chỉ cháy nâu chóp lá non"],
    },
    "E06": {
        "priority": 8,
        "question": "Lớp phủ lạ trên cây có màu gì?",
        "options": ["Phấn hồng trên vỏ cành", "Nhung đỏ gạch mặt trên lá", "Muội đen như nhọ nồi / bông trắng"],
    },
}


def chat_home_view(request: HttpRequest, session_id: str = "") -> HttpResponse:
    sessions = list_sessions()
    active_session = load_session(session_id) if session_id else None
    if session_id and active_session is None:
        return redirect("chat_home")

    return render(
        request,
        "assistant/chat.html",
        {
            "sessions": sessions,
            "active_session": active_session,
            "llm_model": DEFAULT_LLM_MODEL,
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
            session = create_session(title=title_seed)

        image_url = ""
        diagnosis_summary = None
        quick_questions: List[Dict[str, Any]] = []
        context_block = ""

        if uploaded:
            settings.MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_name = f"user_{ts}_{Path(uploaded.name).name}"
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

        ollama_msgs = [{"role": "system", "content": load_system_prompt()}]
        for m in session["messages"][-12:]:
            ollama_msgs.append({"role": m["role"], "content": m.get("llm_content") or m["content"]})
        ollama_msgs.append({"role": "user", "content": llm_user_content + stage_directive})

        t0 = time.perf_counter()
        reply_text = call_ollama_chat(ollama_msgs, model=DEFAULT_LLM_MODEL)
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
    return redirect("chat_home")
