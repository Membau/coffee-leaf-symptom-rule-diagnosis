import json
import re
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import config

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_LLM_MODEL = "qwen3:8b"
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

CHAT_SESSIONS_DIR = config.OUTPUTS_DIR / "chat_sessions"
FINETUNE_JSONL_PATH = config.OUTPUTS_DIR / "finetune_chat_dataset.jsonl"
KNOWLEDGE_MD = config.BASE_DIR / "luat_ket_hop_benh_dinhduong.md"

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def load_system_prompt() -> str:
    """Build grounded agricultural system prompt with strict Ask-First -> Conclude-Later doctor workflow."""
    kb_text = ""
    if KNOWLEDGE_MD.is_file():
        kb_text = KNOWLEDGE_MD.read_text(encoding="utf-8").strip()

    return (
        "Bạn là Trợ lý Kỹ sư Nông nghiệp chuyên tư vấn vườn cà phê Tây Nguyên (Việt Nam). "
        "Hãy trò chuyện thật tự nhiên, ấm áp, gần gũi như một kỹ sư nông nghiệp đang đi thăm vườn cùng bà con (luôn xưng 'mình' và gọi người dùng là 'bà con', không gọi 'bà' cộc lốc).\n\n"
        "QUY TẮC TUYỆT ĐỐI:\n"
        "1. KHÔNG nhắc tới con số phần trăm (%), KHÔNG nhắc tới mã nhãn kỹ thuật (V_*, M*, E*, AR*, Apriori, EfficientNet, độ tin cậy, lift).\n"
        "2. Tránh viết cộc lốc, khô cứng. Giải thích nhẹ nhàng, dễ hiểu bằng ngôn ngữ nhà nông.\n"
        "3. QUY TRÌNH 2 GIAI ĐOẠN:\n"
        "   - GIAI ĐOẠN 1 (Khi bà con mới gửi ảnh):\n"
        "     + Mở đầu tự nhiên bằng nhận định sơ bộ (lá trông khỏe mạnh hay có dấu hiệu nghi ngờ bệnh gì) kèm 1 câu giải thích ngắn những gì thấy trên lá.\n"
        "     + Nếu có dấu hiệu bệnh/thiếu chất, hỏi nhẹ nhàng tối đa 1–2 câu ngắn để bà con xác nhận cho chắc chắn trước khi tư vấn cách xử lý.\n"
        "   - GIAI ĐOẠN 2 (SAU KHI bà con đã xác nhận/mô tả thêm):\n"
        "     + Trả lời mạch lạc, đầy đủ nhưng mềm mại, chia ý dễ đọc gồm:\n"
        "       • **Về bệnh hại:** Khẳng định rõ cây có bị bệnh không, bệnh gì và giải thích ngắn gọn lý do.\n"
        "       • **Về dinh dưỡng:** Nhận xét tự nhiên xem cây có dấu hiệu thiếu dinh dưỡng kèm theo không (nếu có thì nghi thiếu chất nào).\n"
        "       • **Cách chăm sóc & xử lý tại vườn:** Gợi ý 3–4 việc làm cụ thể, dễ áp dụng (tỉa cành thông thoáng, thu gom lá bệnh, bón phân cân đối, thoát nước, thăm vườn thường xuyên; không tự bịa tên thuốc hay liều lượng hóa chất, nhắc bà con tham khảo đại lý vật tư/kỹ sư địa phương nếu bệnh nặng).\n"
        "     + Kết thúc bằng 1 câu hỏi thăm thân thiện xem bà con cần hỗ trợ thêm gì cho vườn không.\n"
        "4. Không dùng đường kẻ ngang `---` hay tiêu đề `###` rườm rà.\n\n"
        "=== TRI THỨC NÔNG HỌC NỘI BỘ (CHỈ DÙNG ĐỂ SUY LUẬN, KHÔNG ĐỌC NGUYÊN VĂN MÃ LUẬT RA CHO NGƯỜI DÙNG) ===\n"
        f"{kb_text}"
    )


def call_ollama_chat(
    messages: List[Dict[str, str]],
    model: str = DEFAULT_LLM_MODEL,
    timeout: int = 120,
) -> str:
    """Call local Ollama chat API using qwen3:8b (disabling thinking tags for clean fast replies)."""
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.55, "num_predict": 800},
        "messages": messages,
    }
    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Ollama HTTP {e.code}: {err_body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Không kết nối được Ollama tại {OLLAMA_CHAT_URL}. Hãy đảm bảo Ollama đang chạy (`ollama serve`). Lỗi: {e}"
        ) from e

    content = body.get("message", {}).get("content", "")
    content = _THINK_TAG_RE.sub("", content).strip()
    return content or "(Mô hình không trả về nội dung.)"


def _session_path(session_id: str) -> Path:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", session_id)
    return CHAT_SESSIONS_DIR / f"{safe_id}.json"


def create_session(title: str = "Cuộc trò chuyện mới", model: str = DEFAULT_LLM_MODEL) -> Dict[str, Any]:
    CHAT_SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    session = {
        "session_id": f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
        "title": title,
        "model": model,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    save_session(session)
    return session


def save_session(session: Dict[str, Any]) -> None:
    CHAT_SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    session["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    path = _session_path(session["session_id"])
    path.write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")


def load_session(session_id: str) -> Optional[Dict[str, Any]]:
    path = _session_path(session_id)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def delete_session(session_id: str) -> bool:
    path = _session_path(session_id)
    if path.is_file():
        path.unlink()
        export_finetune_jsonl()
        return True
    return False


def list_sessions() -> List[Dict[str, Any]]:
    if not CHAT_SESSIONS_DIR.is_dir():
        return []
    sessions = []
    for fp in CHAT_SESSIONS_DIR.glob("*.json"):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            sessions.append(
                {
                    "session_id": data["session_id"],
                    "title": data.get("title", "Cuộc trò chuyện"),
                    "updated_at": data.get("updated_at", ""),
                    "msg_count": len(data.get("messages", [])),
                }
            )
        except Exception:
            continue
    sessions.sort(key=lambda s: s["updated_at"], reverse=True)
    return sessions


def rate_message(session_id: str, msg_index: int, rating: str) -> bool:
    session = load_session(session_id)
    if not session:
        return False
    msgs = session.get("messages", [])
    if 0 <= msg_index < len(msgs):
        msgs[msg_index]["rating"] = rating if rating in {"good", "bad"} else ""
        save_session(session)
        export_finetune_jsonl()
        return True
    return False


def export_finetune_jsonl(only_good: bool = False) -> Path:
    """
    Export saved chat sessions into standard OpenAI/ChatML fine-tuning JSONL format:
    {"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}], "metadata": {...}}
    """
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    system_prompt = (
        "Bạn là Trợ lý Kỹ sư Nông nghiệp chuyên về cây cà phê Tây Nguyên. "
        "Dựa trên triệu chứng lá và bộ luật nông học, hãy chẩn đoán chính xác và tư vấn ngắn gọn bằng tiếng Việt."
    )
    lines: List[str] = []

    if CHAT_SESSIONS_DIR.is_dir():
        for fp in sorted(CHAT_SESSIONS_DIR.glob("*.json")):
            try:
                sess = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue

            raw_msgs = sess.get("messages", [])
            if len(raw_msgs) < 2:
                continue

            if only_good:
                # Keep only sessions that have at least one assistant reply rated 'good' and none 'bad'
                ratings = [m.get("rating", "") for m in raw_msgs if m.get("role") == "assistant"]
                if "good" not in ratings or "bad" in ratings:
                    continue

            chatml_msgs = [{"role": "system", "content": system_prompt}]
            for m in raw_msgs:
                role = m.get("role")
                if role not in {"user", "assistant"}:
                    continue
                content = m.get("llm_content") or m.get("content", "")
                chatml_msgs.append({"role": role, "content": content})

            if len(chatml_msgs) >= 3:
                record = {
                    "messages": chatml_msgs,
                    "metadata": {
                        "session_id": sess.get("session_id"),
                        "model": sess.get("model", DEFAULT_LLM_MODEL),
                        "updated_at": sess.get("updated_at"),
                    },
                }
                lines.append(json.dumps(record, ensure_ascii=False))

    out_path = FINETUNE_JSONL_PATH if not only_good else (config.OUTPUTS_DIR / "finetune_chat_dataset_good.jsonl")
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path
