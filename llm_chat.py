import hmac
import ipaddress
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import config

ENV_FILE = config.BASE_DIR / ".env"
CHAT_SESSIONS_DIR = config.OUTPUTS_DIR / "chat_sessions"
FINETUNE_JSONL_PATH = config.OUTPUTS_DIR / "finetune_chat_dataset.jsonl"
IP_LIMIT_FILE = config.OUTPUTS_DIR / "ip_rate_limits.json"
KNOWLEDGE_MD = config.BASE_DIR / "luat_ket_hop_benh_dinhduong.md"

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
JUDGE_COOKIE_NAME = "coffeegpt_judge"
JUDGE_COOKIE_SALT = "coffeegpt-judge-referral-v1"
OWNER_COOKIE_NAME = "coffeegpt_owner"
OWNER_COOKIE_SALT = "coffeegpt-owner-v1"
REFERRAL_MAX_FAILS = 5
REFERRAL_LOCKOUT_SECONDS = 900
_RATE_LOCK = threading.Lock()


def load_env_file(env_path: Path = ENV_FILE) -> Dict[str, str]:
    """Load key=value pairs from .env without external dependencies."""
    parsed: Dict[str, str] = {}
    if not env_path.is_file():
        return parsed
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        parsed[key] = val
    return parsed


def get_env(key: str, default: str = "") -> str:
    """Read setting from .env dynamically (or os.environ) so editing .env works immediately."""
    env_vals = load_env_file()
    if key in env_vals and env_vals[key] != "":
        return env_vals[key]
    return os.environ.get(key, default)


def get_tier_config(tier: str = "user") -> Dict[str, Any]:
    """Return Gemini API key, primary model, fallback models, and rate limits for 'user' or 'judge'."""
    is_judge = (tier == "judge")
    user_key = get_env("GEMINI_USER_API_KEY", "")
    judge_key = get_env("GEMINI_JUDGE_API_KEY", "")

    if is_judge:
        api_key = judge_key if (judge_key and not judge_key.startswith("your_")) else user_key
        primary_model = get_env("GEMINI_JUDGE_MODEL", "gemini-4-hydrogen")
        fallbacks_raw = get_env("GEMINI_JUDGE_FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemma-4-26b-a4b-it")
        daily_limit = int(get_env("JUDGE_DAILY_IP_LIMIT", "500"))
        rpm_limit = int(get_env("JUDGE_RPM_IP_LIMIT", "60"))
        display_tier = "Giám khảo"
    else:
        api_key = user_key
        primary_model = get_env("GEMINI_USER_MODEL", "gemini-3.5-flash-lite")
        fallbacks_raw = get_env("GEMINI_USER_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemma-4-26b-a4b-it")
        daily_limit = int(get_env("USER_DAILY_IP_LIMIT", "15"))
        rpm_limit = int(get_env("USER_RPM_IP_LIMIT", "10"))
        display_tier = "Người dùng"

    if api_key.startswith("your_"):
        api_key = ""

    fallbacks = [m.strip() for m in fallbacks_raw.split(",") if m.strip() and m.strip() != primary_model]
    return {
        "tier": "judge" if is_judge else "user",
        "display_tier": display_tier,
        "api_key": api_key,
        "primary_model": primary_model,
        "models_chain": [primary_model] + fallbacks,
        "daily_limit": daily_limit,
        "rpm_limit": rpm_limit,
    }


def verify_referral_code(code: str) -> bool:
    """Validate a judge referral code against JUDGE_REFERRAL_CODES in .env (constant-time, case-insensitive)."""
    cleaned = code.strip().upper()
    if not cleaned:
        return False
    raw_codes = get_env("JUDGE_REFERRAL_CODES", "HUIT2026,GIAMKHAO2026")
    valid_codes = [c.strip().upper() for c in raw_codes.split(",") if c.strip()]
    return any(hmac.compare_digest(cleaned, c) for c in valid_codes)


def _valid_ip(ip_str: str) -> Optional[str]:
    try:
        return str(ipaddress.ip_address(ip_str.strip()))
    except ValueError:
        return None


def _is_trusted_proxy_addr(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str.strip())
        return addr.is_loopback or addr.is_private
    except ValueError:
        return False


def get_client_ip(request) -> str:
    """Extract client IP safely, ignoring spoofed proxy headers unless behind a trusted local/private proxy."""
    remote_addr = _valid_ip(request.META.get("REMOTE_ADDR", "").strip()) or "127.0.0.1"
    if _is_trusted_proxy_addr(remote_addr):
        trust_cf = get_env("TRUST_CLOUDFLARE_IP", "true").lower() in {"1", "true", "yes"}
        trust_xff = get_env("TRUST_X_FORWARDED_FOR", "false").lower() in {"1", "true", "yes"}
        if trust_cf:
            cf_ip = _valid_ip(request.META.get("HTTP_CF_CONNECTING_IP", ""))
            if cf_ip:
                return cf_ip
        if trust_xff:
            xff = request.META.get("HTTP_X_FORWARDED_FOR", "")
            for part in xff.split(","):
                parsed = _valid_ip(part)
                if parsed:
                    return parsed
    return remote_addr


def _load_rate_store() -> Dict[str, Any]:
    if not IP_LIMIT_FILE.is_file():
        return {}
    try:
        return json.loads(IP_LIMIT_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_rate_store(store: Dict[str, Any]) -> None:
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = IP_LIMIT_FILE.with_suffix(f".{threading.get_ident()}.tmp")
    tmp_path.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, IP_LIMIT_FILE)


def check_referral_attempts(ip_address: str) -> Tuple[bool, int]:
    """Check whether an IP is temporarily locked out after too many bad referral code attempts."""
    now_ts = time.time()
    bucket_key = f"ref_fail::{ip_address}"
    with _RATE_LOCK:
        store = _load_rate_store()
        rec = store.get(bucket_key, {"ts": []})
        recent = [float(t) for t in rec.get("ts", []) if now_ts - float(t) < REFERRAL_LOCKOUT_SECONDS]
        if len(recent) >= REFERRAL_MAX_FAILS:
            wait_sec = max(1, int(REFERRAL_LOCKOUT_SECONDS - (now_ts - recent[0])))
            return False, wait_sec
    return True, 0


def record_referral_failure(ip_address: str) -> None:
    """Record a failed referral code attempt for brute-force protection."""
    now_ts = time.time()
    bucket_key = f"ref_fail::{ip_address}"
    with _RATE_LOCK:
        store = _load_rate_store()
        rec = store.get(bucket_key, {"ts": []})
        recent = [float(t) for t in rec.get("ts", []) if now_ts - float(t) < REFERRAL_LOCKOUT_SECONDS]
        recent.append(now_ts)
        store[bucket_key] = {"ts": recent}
        _save_rate_store(store)


def clear_referral_failures(ip_address: str) -> None:
    """Clear failed referral attempt counter after successful verification."""
    bucket_key = f"ref_fail::{ip_address}"
    with _RATE_LOCK:
        store = _load_rate_store()
        if bucket_key in store:
            del store[bucket_key]
            _save_rate_store(store)


def _build_quota_status(cfg: Dict[str, Any], daily_used: int, rpm_used: int) -> Dict[str, Any]:
    return {
        "tier": cfg["tier"],
        "daily_used": daily_used,
        "daily_limit": cfg["daily_limit"],
        "daily_remaining": max(0, cfg["daily_limit"] - daily_used),
        "rpm_used": rpm_used,
        "rpm_limit": cfg["rpm_limit"],
    }


def get_ip_quota_status(ip_address: str, tier: str = "user") -> Dict[str, Any]:
    """Inspect current remaining quota for an IP without consuming a turn."""
    cfg = get_tier_config(tier)
    today = datetime.now().strftime("%Y-%m-%d")
    now_ts = time.time()
    bucket_key = f"{cfg['tier']}::{ip_address}"

    with _RATE_LOCK:
        store = _load_rate_store()
        rec = store.get(bucket_key, {"date": today, "daily_count": 0, "minute_ts": []})
        if rec.get("date") != today:
            rec = {"date": today, "daily_count": 0, "minute_ts": []}
        recent_ts = [t for t in rec.get("minute_ts", []) if now_ts - t < 60.0]
        daily_used = int(rec.get("daily_count", 0))

    return _build_quota_status(cfg, daily_used, len(recent_ts))


def check_ip_limit(ip_address: str, tier: str = "user") -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """Pre-check per-IP daily and per-minute rate limits without consuming a turn."""
    cfg = get_tier_config(tier)
    today = datetime.now().strftime("%Y-%m-%d")
    now_ts = time.time()
    bucket_key = f"{cfg['tier']}::{ip_address}"

    with _RATE_LOCK:
        store = _load_rate_store()
        rec = store.get(bucket_key, {"date": today, "daily_count": 0, "minute_ts": []})
        if rec.get("date") != today:
            rec = {"date": today, "daily_count": 0, "minute_ts": []}

        recent_ts = [t for t in rec.get("minute_ts", []) if now_ts - t < 60.0]
        daily_used = int(rec.get("daily_count", 0))
        status = _build_quota_status(cfg, daily_used, len(recent_ts))

        if daily_used >= cfg["daily_limit"]:
            if cfg["tier"] == "user":
                msg = (
                    f"IP của bạn đã dùng hết hạn mức {cfg['daily_limit']} lượt/ngày hôm nay. "
                    "Vui lòng quay lại vào ngày mai (hoặc nhập Mã giới thiệu nếu bạn là Giám khảo)."
                )
            else:
                msg = f"Đã đạt giới hạn bảo vệ {cfg['daily_limit']} lượt/ngày."
            return False, msg, status

        if len(recent_ts) >= cfg["rpm_limit"]:
            wait_sec = max(1, int(60 - (now_ts - recent_ts[0])))
            msg = f"Bạn đang gửi quá nhanh (tối đa {cfg['rpm_limit']} lượt/phút). Vui lòng chờ khoảng {wait_sec} giây rồi thử lại."
            return False, msg, status

    return True, None, status


def consume_ip_limit(ip_address: str, tier: str = "user") -> Dict[str, Any]:
    """Increment per-IP daily and per-minute usage counters after a successful Gemini response."""
    cfg = get_tier_config(tier)
    today = datetime.now().strftime("%Y-%m-%d")
    now_ts = time.time()
    bucket_key = f"{cfg['tier']}::{ip_address}"

    with _RATE_LOCK:
        store = _load_rate_store()
        rec = store.get(bucket_key, {"date": today, "daily_count": 0, "minute_ts": []})
        if rec.get("date") != today:
            rec = {"date": today, "daily_count": 0, "minute_ts": []}

        recent_ts = [t for t in rec.get("minute_ts", []) if now_ts - t < 60.0]
        recent_ts.append(now_ts)
        daily_used = int(rec.get("daily_count", 0)) + 1
        store[bucket_key] = {"date": today, "daily_count": daily_used, "minute_ts": recent_ts}
        _save_rate_store(store)

    return _build_quota_status(cfg, daily_used, len(recent_ts))


def check_and_consume_ip_limit(ip_address: str, tier: str = "user") -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """Atomic check-and-consume helper."""
    allowed, msg, status = check_ip_limit(ip_address, tier)
    if not allowed:
        return False, msg, status
    return True, None, consume_ip_limit(ip_address, tier)


def load_system_prompt() -> str:
    """Build grounded agricultural system prompt with Ask-First -> Conclude-Later workflow."""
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


def _post_gemini_generate(api_key: str, model: str, payload: Dict[str, Any], timeout: int = 90) -> str:
    """Send a generateContent request to the Google Gemini REST API."""
    safe_model = urllib.parse.quote(model, safe="-._")
    url = f"{GEMINI_API_BASE}/{safe_model}:generateContent?key={urllib.parse.quote(api_key)}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    candidates = body.get("candidates") or []
    if not candidates:
        block_reason = body.get("promptFeedback", {}).get("blockReason", "")
        raise RuntimeError(f"Gemini không trả về phản hồi ({block_reason or 'empty candidates'}).")

    parts = candidates[0].get("content", {}).get("parts") or []
    texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text") and not p.get("thought")]
    result_text = "\n".join(texts).strip()
    if not result_text:
        raise ValueError(f"Gemini ({model}) trả về nội dung rỗng.")
    return result_text


def call_gemini_chat(
    messages: List[Dict[str, str]],
    tier: str = "user",
    timeout: int = 12,
) -> Tuple[str, str]:
    """
    Call Google Gemini API using the tier's API key & model chain (with automatic fallback).
    Returns (reply_text, used_model_name).
    """
    cfg = get_tier_config(tier)
    api_key = cfg["api_key"]
    if not api_key:
        key_name = "GEMINI_JUDGE_API_KEY" if tier == "judge" else "GEMINI_USER_API_KEY"
        raise RuntimeError(
            f"Chưa cấu hình {key_name} trong file .env. Vui lòng mở file .env và điền Google Gemini API Key của bạn."
        )

    system_parts: List[str] = []
    contents: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        text = str(m.get("content", "")).strip()
        if not text:
            continue
        if role == "system":
            system_parts.append(text)
        else:
            gemini_role = "model" if role == "assistant" else "user"
            if contents and contents[-1]["role"] == gemini_role:
                contents[-1]["parts"].append({"text": text})
            else:
                contents.append({"role": gemini_role, "parts": [{"text": text}]})

    last_err: Optional[Exception] = None
    for model_id in cfg["models_chain"]:
        is_thinking_model = model_id.startswith(("gemini-4", "gemini-3.8", "gemini-3.7", "gemini-3.6"))
        gen_cfg: Dict[str, Any] = {
            "temperature": 0.55,
            "maxOutputTokens": 2048 if is_thinking_model else 1024,
        }
        if is_thinking_model:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW"}

        model_payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if system_parts:
            model_payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        try:
            reply = _post_gemini_generate(api_key, model_id, model_payload, timeout=timeout)
            return reply, model_id
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")[:350]
            last_err = RuntimeError(f"Gemini HTTP {e.code} ({model_id}): {err_body}")
            if e.code in {404, 429, 500, 503}:
                continue
            raise last_err from e
        except urllib.error.URLError as e:
            last_err = RuntimeError(f"Lỗi kết nối tới Google Gemini API ({model_id}): {e}")
            continue
        except (TimeoutError, OSError, ValueError) as e:
            last_err = RuntimeError(f"Gemini timeout/connection error ({model_id}): {e}")
            continue

    raise last_err or RuntimeError("Không thể gọi bất kỳ mô hình Gemini nào trong danh sách cấu hình.")


def _session_path(session_id: str) -> Path:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", session_id)
    return CHAT_SESSIONS_DIR / f"{safe_id}.json"


def create_session(
    title: str = "Cuộc trò chuyện mới",
    model: str = "",
    tier: str = "user",
    owner_id: str = "",
) -> Dict[str, Any]:
    CHAT_SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if not model:
        model = get_tier_config(tier)["primary_model"]
    session = {
        "session_id": f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
        "title": title,
        "tier": tier,
        "model": model,
        "owner_id": owner_id,
        "deleted_by_user": False,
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
    tmp_path = path.with_suffix(f".{threading.get_ident()}.tmp")
    tmp_path.write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def load_session(session_id: str, owner_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    path = _session_path(session_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if owner_id is not None:
        if data.get("deleted_by_user") or data.get("owner_id") != owner_id:
            return None
    return data


def delete_session(session_id: str, owner_id: Optional[str] = None, soft_delete: bool = False) -> bool:
    path = _session_path(session_id)
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if owner_id is not None and data.get("owner_id") != owner_id:
        return False
    if soft_delete:
        data["deleted_by_user"] = True
        save_session(data)
        return True
    path.unlink()
    export_finetune_jsonl()
    return True


def list_sessions(owner_id: Optional[str] = None) -> List[Dict[str, Any]]:
    if not CHAT_SESSIONS_DIR.is_dir():
        return []
    sessions = []
    for fp in CHAT_SESSIONS_DIR.glob("*.json"):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            if data.get("deleted_by_user"):
                continue
            if owner_id is not None and data.get("owner_id") != owner_id:
                continue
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


def rate_message(session_id: str, msg_index: int, rating: str, owner_id: Optional[str] = None) -> bool:
    session = load_session(session_id, owner_id=owner_id)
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
    """Export saved chat sessions into standard OpenAI/ChatML fine-tuning JSONL format."""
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
                        "tier": sess.get("tier", "user"),
                        "model": sess.get("model", ""),
                        "updated_at": sess.get("updated_at"),
                    },
                }
                lines.append(json.dumps(record, ensure_ascii=False))

    out_path = FINETUNE_JSONL_PATH if not only_good else (config.OUTPUTS_DIR / "finetune_chat_dataset_good.jsonl")
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path
