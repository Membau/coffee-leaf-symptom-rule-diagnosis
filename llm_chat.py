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
from collections import deque
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple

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


_COMPACT_RULES: List[Tuple[Tuple[str, ...], str]] = [
    (
        ("gỉ sắt", "rỉ sắt", "bột mịn màu vàng cam", "bột cam", "d_rust", "v_rust_powder", "đốm vàng"),
        "AR01 Gỉ sắt: đốm tròn bột mịn vàng cam mặt dưới lá (T9–12); CR02: chỉ kết luận Gỉ sắt nếu có bột vàng cam mặt dưới, không có bột cam thì ưu tiên Đốm mắt cua.",
    ),
    (
        ("thán thư", "khô cành", "khô quả", "phoma", "hoại tử", "cháy nâu đen", "d_phoma", "v_large_necrotic_blight", "v_brown_black_spots", "v_margin_yellow_scorch"),
        "AR02 Khô cành/Thán thư: mảng cháy nâu đen lớn trên lá hoặc vết lõm nâu đen trên cành/quả (mùa mưa T7–10), cành khô từ ngọn, quả đen rụng sớm; phân biệt với Cháy nắng chỉ cháy trắng bạc mặt lá hướng nắng gắt.",
    ),
    (
        ("nấm hồng", "phấn hồng", "lớp phủ", "v_surface_coating"),
        "AR03 Nấm hồng: lớp phấn hồng nhạt/trắng hồng phủ quanh vỏ cành/chỗ phân cành, cành phía trên héo khô (T7–11). CR05: phân biệt với ổ bào tử hồng trên vết lõm đen của Thán thư.",
    ),
    (
        ("mắt cua", "cercospora", "tâm xám", "quầng vàng", "d_cercospora", "v_eyespot_halo", "v_brown_black_spots"),
        "AR04 Đốm mắt cua: đốm tròn nâu đỏ/tím, tâm xám trắng, viền quầng vàng mặt trên lá (hoặc quả thối khô dính nhân khi vườn ươm thiếu nước/che bóng).",
    ),
    (
        ("tảo đỏ", "nhung đỏ", "v_surface_coating"),
        "AR05 Tảo đỏ: đốm tròn nhô lên như nhung mịn màu xanh xám chuyển đỏ gạch ở mặt trên lá vào mùa mưa.",
    ),
    (
        ("sâu vẽ bùa", "đường đục", "d_miner", "v_white_tunnels"),
        "Sâu vẽ bùa: đường đục ngoằn ngoèo màu trắng bạc dưới biểu bì mặt trên lá.",
    ),
    (
        ("thối rễ", "lở cổ rễ", "vàng lá", "rễ", "chết cây", "v_yellow_chlorosis", "v_margin_yellow_scorch"),
        "AR06 Vàng lá thối rễ: lá già vàng từ mép vào gân, rụng từ dưới lên, rễ tơ thối đen/tuột vỏ/u sưng; yêu cầu đào kiểm tra rễ. AR07 Lở cổ rễ: cây con vườn ươm thối teo sát mặt đất.",
    ),
    (
        ("đạm", "vàng đều", "lá già", "lân", "tím đỏ", "kali", "cháy mép", "táp lửa", "dinh dưỡng", "phân bón", "v_yellow_chlorosis", "v_margin_yellow_scorch"),
        "AR08 Thiếu Đạm(N): lá già vàng đều toàn phiến, rễ khỏe. AR09 Thiếu Lân(P): lá xanh đậm xỉn, mép/chóp tím đỏ/nâu đồng. AR10 Thiếu Kali(K): lá già cháy khô mép/chóp nâu sẫm như táp lửa (CR01, CR04).",
    ),
    (
        ("magie", "kẽm", "lưu huỳnh", "canxi", "bo", "sắt", "gân xanh", "xoăn", "biến dạng", "trắng bệch", "vàng chanh", "lá non", "v_yellow_interveinal", "v_curled_deformed", "v_yellow_chlorosis"),
        "AR11 Thiếu Mg: lá già vàng giữa gân xanh (không có bột cam). AR12 Thiếu S: lá non vàng chanh đều. AR13 Thiếu Ca: lá non quăn mép cháy chóp. AR14 Thiếu Zn: lá non nhỏ hẹp mũi mác mọc chụm bó chổi. AR15 Thiếu Bo: lá non dày giòn xoăn chóp, rụng hoa/nứt quả non. AR16 Thiếu Fe: lá non trắng bệch còn gân xanh (CR03, CR04).",
    ),
    (
        ("phân", "bón", "npk", "20-5-5", "22-5-6", "20-7-7", "16-16-8", "17-15-9", "16-8-16", "17-7-17", "mùa", "tháng", "chắc nhân", "nuôi trái", "sau thu hoạch", "mầm hoa", "mới trồng"),
        "CÔNG THỨC NPK CÀ PHÊ (CHỈ ĐƯỢC GỢI Ý TRONG 3 NHÓM NÀY, KHÔNG TỰ BỊA CÔNG THỨC KHÁC NẾU PHẢI ĐƯA RA CÔNG THỨC, NẾU KHÔNG CẦN ĐƯA RA CÔNG THỨC CÓ THỂ SỬ DỤNG CÁC TỪ NGỮ NHƯ LÂN CAO, ĐẠM CAO, KALI CAO): "
        "Nhóm I (Đạm cao: 20-5-5, 22-5-6, 20-7-7; bón T1–T7): phát triển bộ lá, phục hồi sau thu hoạch, bón lúc trái còn nhỏ, cây mới trồng. "
        "Nhóm II (Đạm cao Lân cao: 16-16-8, 17-15-9; bón T1–T9): phát triển rễ, cứng thân, dày lá, tăng chống chịu hạn hán, phân hóa mầm hoa. "
        "Nhóm III (Đạm cao Kali cao: 16-8-16, 17-7-17; bón T9–T11): chắc nhân, tăng chất lượng quả, phân hóa màu hoa.",
    ),
    (
        ("phân", "bón", "npk", "đất", "bazan", "đất xám", "đất dốc", "chua", "ph", "vôi", "mùa khô", "mùa mưa", "tưới", "rửa trôi"),
        "LƯU Ý ĐẤT, THỜI TIẾT & TÌNH TRẠNG CÂY KHI BÓN PHÂN: "
        "(a) Đất đỏ bazan giữ ẩm tốt nhưng hay chua (pH < 4.5) & nghèo Lân/Kali dễ tiêu: nên cải tạo pH bằng vôi/Dolomite riêng, KHÔNG trộn vôi chung với NPK chứa Đạm. "
        "(b) Đất xám/cát pha/đất dốc giữ phân kém, dễ rửa trôi: KHÔNG bón dồn 1 lần, chia nhỏ nhiều đợt theo hình chiếu tán, lấp đất nhẹ và kết hợp phân hữu cơ hoai mục. "
        "(c) Mùa khô (T1–T4): tuyệt đối không rải NPK lên đất khô hạn, chỉ bón kết hợp lúc tưới đủ ẩm; Mùa mưa (T5–T10): tránh bón trước mưa to kéo dài. "
        "(d) Cây đang bị bệnh nấm lá (gỉ sắt, nấm hồng, khô cành) hoặc thối rễ: CHỮA BỆNH TRƯỚC, tạm ngưng/giảm Nhóm I (Đạm cao) vì đạm kích đọt non làm bệnh lây mạnh hơn.",
    ),
]

_FERTILIZER_TRIGGER_WORDS = (
    "phân", "bón", "npk", "20-5-5", "22-5-6", "20-7-7", "16-16-8", "17-15-9", "16-8-16", "17-7-17",
    "đất đỏ", "bazan", "đất xám", "đất dốc", "độ ph", "chắc nhân", "nuôi trái", "sau thu hoạch",
    "phân hóa mầm hoa", "mùa khô", "mùa mưa", "tháng này", "hôm nay nên bón",
)

_SOIL_MENTION_WORDS = ("bazan", "đất đỏ", "đất xám", "cát pha", "đất dốc", "đất thịt", "đất chua", "ph ")
_TREE_STATE_MENTION_WORDS = (
    "mới trồng", "sau thu hoạch", "phục hồi", "nuôi trái", "trái nhỏ", "chắc nhân", "ra hoa",
    "mầm hoa", "bị bệnh", "gỉ sắt", "mắt cua", "thán thư", "khô cành", "thối rễ", "yếu rễ",
    "vàng lá", "rụng lá", "cây khỏe", "đang bệnh", "kinh doanh",
)

_AGRI_TRIGGER_WORDS = (
    "rỉ sắt", "gỉ sắt", "mắt cua", "thán thư", "khô cành", "khô quả", "nấm", "tảo đỏ",
    "sâu", "vẽ bùa", "vàng", "cháy", "đốm", "xoăn", "biến dạng", "rễ", "đạm", "lân",
    "kali", "magie", "kẽm", "canxi", "lưu huỳnh", "bo", "sắt", "dinh dưỡng", "phân",
    "lá", "cành", "quả", "bệnh", "ảnh", "vườn", "rụng", "héo", "bột", "triệu chứng",
    "bón", "npk", "bazan", "đất xám", "đất dốc", "mùa khô", "mùa mưa", "thu hoạch",
)


def is_fertilizer_query(text: str) -> bool:
    low = (text or "").lower()
    return any(kw in low for kw in _FERTILIZER_TRIGGER_WORDS)


def get_realtime_fertilizer_context(now: Optional[datetime] = None) -> str:
    """Return real-time month/season context mapped strictly to the 3 official coffee NPK groups."""
    dt = now or datetime.now()
    m = dt.month
    if 1 <= m <= 4:
        season_desc = "Mùa khô Tây Nguyên (sau thu hoạch, phục hồi & phân hóa mầm hoa — chỉ bón kèm đợt tưới đủ ẩm)"
        recommended = "Nhóm I (20-5-5, 22-5-6, 20-7-7; T1–T7) để phục hồi bộ lá/cây mới trồng, hoặc Nhóm II (16-16-8, 17-15-9; T1–T9) để phát triển rễ, cứng thân, chống hạn & phân hóa mầm hoa"
    elif 5 <= m <= 7:
        season_desc = "Đầu–giữa mùa mưa Tây Nguyên (giai đoạn trái còn nhỏ, nuôi cành lá)"
        recommended = "Nhóm I (20-5-5, 22-5-6, 20-7-7; T1–T7) cho trái còn nhỏ/cây mới trồng, hoặc Nhóm II (16-16-8, 17-15-9; T1–T9) để chắc rễ, dày lá, cứng thân"
    elif m == 8:
        season_desc = "Giữa mùa mưa Tây Nguyên (giai đoạn nuôi trái phát triển trước khi vào nhân)"
        recommended = "Nhóm II (16-16-8, 17-15-9; T1–T9) giúp cứng thân, dày lá, phát triển rễ; chuẩn bị chuyển sang Nhóm III từ tháng 9"
    elif m == 9:
        season_desc = "Chuyển giao giữa–cuối mùa mưa Tây Nguyên (bắt đầu vào nhân)"
        recommended = "Cuối chu kỳ Nhóm II (16-16-8, 17-15-9; T1–T9) hoặc chuyển sang Nhóm III (16-8-16, 17-7-17; T9–T11) để chắc nhân, tăng chất lượng quả"
    elif 10 <= m <= 11:
        season_desc = "Cuối mùa mưa Tây Nguyên (nuôi nhân, chắc hạt, chuẩn bị thu hoạch)"
        recommended = "Nhóm III (16-8-16, 17-7-17; T9–T11) giúp chắc nhân, tăng chất lượng quả và phân hóa màu hoa"
    else:
        season_desc = "Tháng 12 — Giai đoạn thu hoạch chính vụ / vừa thu xong ở Tây Nguyên"
        recommended = "Hạn chế bón NPK hóa học khi đang thu hái; nếu vườn đã thu xong sớm thì dọn vườn, tỉa cành và chuẩn bị bón Nhóm I (20-5-5, 22-5-6, 20-7-7) hoặc Nhóm II (16-16-8, 17-15-9) từ tháng 1 kèm tưới nước"

    return (
        f"THỜI GIAN THỰC TẾ HIỆN TẠI: Tháng {m}/{dt.year} ({season_desc}). "
        f"Gợi ý nhóm NPK phù hợp thời điểm này: {recommended}."
    )


def get_fertilizer_quick_questions(text: str) -> List[Dict[str, Any]]:
    """Return quick-reply chips for missing soil type / tree condition in fertilizer queries."""
    low = (text or "").lower()
    qs: List[Dict[str, Any]] = []
    if not any(w in low for w in _SOIL_MENTION_WORDS):
        qs.append(
            {
                "question": "Vườn cà phê nhà mình thuộc loại đất nào?",
                "options": ["Đất đỏ bazan", "Đất xám / đất cát pha / đất dốc", "Tôi không biết"],
            }
        )
    if not any(w in low for w in _TREE_STATE_MENTION_WORDS):
        qs.append(
            {
                "question": "Tình trạng cây cà phê hiện tại ra sao?",
                "options": [
                    "Cây khỏe, đang nuôi trái / kinh doanh",
                    "Cây mới trồng / vừa thu hoạch cần phục hồi",
                    "Cây đang bị bệnh lá hoặc yếu rễ",
                    "Tôi không biết",
                ],
            }
        )
    return qs[:2]


def load_system_prompt(context_text: str = "") -> str:
    """Build compact, targeted agricultural system prompt to minimize input tokens while keeping accuracy."""
    base_rules = (
        "Bạn là Trợ lý Kỹ sư Nông nghiệp cây cà phê Tây Nguyên. "
        "Xưng 'mình', gọi 'bà con' (không gọi 'bà' cộc lốc), giọng ấm áp dễ hiểu.\n"
        "QUY TẮC: (1) Không nêu số %, không nêu mã kỹ thuật (V_*, M*, E*, AR*, CR*, Apriori, EfficientNet, lift); "
        "(2) Không tự bịa triệu chứng, tên thuốc hay công thức NPK ngoài danh sách cho phép; "
        "(3) Không dùng `---` hay `###`; "
        "(4) Giai đoạn 1 (mới gửi ảnh): nếu kết luận đã đủ rõ (kể cả bệnh kép / đồng nhiễm 2 bệnh), trả lời đầy đủ ngay 3 ý mà không cần hỏi lại; "
        "nếu có bệnh kép, nêu rõ từng bệnh và nhắc nguyên tắc xử lý phối hợp an toàn (không tự ý pha trộn thuốc bừa bãi); "
        "nếu còn cần xác minh, nêu nhận định sơ bộ ngắn + chỉ hỏi đúng 1–2 câu xác minh được cung cấp; "
        "Giai đoạn 2 (đã xác nhận): trả lời 3 ý (Bệnh hại, Dinh dưỡng, 3–4 cách chăm sóc an toàn tại vườn) + hỏi thăm nhẹ ở cuối."
    )

    ctx_lower = context_text.lower()
    if context_text and not any(kw in ctx_lower for kw in _AGRI_TRIGGER_WORDS):
        return base_rules

    matched_rules: List[str] = []
    if context_text:
        for keywords, rule_text in _COMPACT_RULES:
            if any(kw in ctx_lower for kw in keywords):
                matched_rules.append(f"- {rule_text}")

    if not matched_rules:
        matched_rules = [f"- {rule_text}" for _, rule_text in _COMPACT_RULES[:5]]

    if is_fertilizer_query(context_text):
        matched_rules.append(f"- {get_realtime_fertilizer_context()}")

    return base_rules + "\n\nTRI THỨC LIÊN QUAN:\n" + "\n".join(matched_rules)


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


def _get_ollama_fallback_config() -> Dict[str, Any]:
    enabled_raw = os.getenv("OLLAMA_FALLBACK_ENABLED", "true").strip().lower()
    enabled = enabled_raw in {"1", "true", "yes", "on"}
    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/")
    model = os.getenv("OLLAMA_FALLBACK_MODEL", "qwen3:8b").strip() or "qwen3:8b"
    try:
        timeout = max(5, int(os.getenv("OLLAMA_TIMEOUT", "45").strip()))
    except ValueError:
        timeout = 45
    return {
        "enabled": enabled and bool(base_url) and bool(model),
        "base_url": base_url,
        "model": model,
        "timeout": timeout,
    }


def _post_ollama_chat(
    messages: List[Dict[str, str]],
    base_url: str,
    model: str,
    timeout: int = 45,
) -> str:
    """Send a chat request to Ollama (/api/chat) as final fallback when Gemini fails."""
    ollama_msgs: List[Dict[str, str]] = []
    for m in messages:
        role = m.get("role", "user")
        text = str(m.get("content", "")).strip()
        if not text:
            continue
        if role not in {"system", "user", "assistant"}:
            role = "user"
        ollama_msgs.append({"role": role, "content": text})

    payload: Dict[str, Any] = {
        "model": model,
        "messages": ollama_msgs,
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.55,
            "num_predict": 768,
        },
    }
    url = f"{base_url}/api/chat"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    parsed_host = (urllib.parse.urlparse(url).hostname or "").lower()
    if parsed_host in {"127.0.0.1", "localhost", "::1"}:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        open_fn = opener.open
    else:
        open_fn = urllib.request.urlopen

    with open_fn(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    raw_text = str((body.get("message") or {}).get("content", "")).strip()
    clean_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    if not clean_text:
        raise ValueError(f"Ollama ({model}) trả về nội dung rỗng.")
    return clean_text


class _GeminiTrafficController:
    """Lightweight in-process priority queue + concurrency limiter + RPM throttler (zero Redis/Celery overhead)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._active = 0
        self._waiting: List[Tuple[int, int]] = []  # (priority: 0=judge, 1=user; ticket_id)
        self._next_ticket = 0
        self._tier_hits: Dict[str, Deque[float]] = {"user": deque(), "judge": deque()}

    @staticmethod
    def _cfg_int(name: str, default: int, lo: int = 1) -> int:
        try:
            return max(lo, int(os.getenv(name, str(default)).strip()))
        except ValueError:
            return default

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"active": self._active, "queued": len(self._waiting)}

    @contextmanager
    def acquire(self, tier: str = "user") -> Iterator[None]:
        max_concurrent = self._cfg_int("GEMINI_MAX_CONCURRENT", 4)
        max_queue = self._cfg_int("GEMINI_MAX_QUEUE_SIZE", 24)
        wait_timeout = self._cfg_int("GEMINI_QUEUE_WAIT_TIMEOUT", 20)
        rpm_key = "GEMINI_JUDGE_GLOBAL_RPM" if tier == "judge" else "GEMINI_USER_GLOBAL_RPM"
        global_rpm = self._cfg_int(rpm_key, 60 if tier == "judge" else 14)

        prio = 0 if tier == "judge" else 1
        deadline = time.monotonic() + wait_timeout
        acquired = False
        entry: Optional[Tuple[int, int]] = None

        with self._cond:
            if len(self._waiting) >= max_queue:
                raise RuntimeError(
                    "Hệ thống đang tiếp nhận nhiều yêu cầu cùng lúc. Bà con vui lòng chờ vài giây rồi gửi lại nhé!"
                )
            self._next_ticket += 1
            entry = (prio, self._next_ticket)
            self._waiting.append(entry)
            self._waiting.sort()

            try:
                while True:
                    now = time.monotonic()
                    hits = self._tier_hits.setdefault(tier, deque())
                    while hits and (now - hits[0]) >= 60.0:
                        hits.popleft()

                    is_my_turn = bool(self._waiting) and self._waiting[0] == entry
                    has_concurrency = self._active < max_concurrent
                    has_rpm = len(hits) < global_rpm

                    if is_my_turn and has_concurrency and has_rpm:
                        self._waiting.pop(0)
                        self._active += 1
                        hits.append(now)
                        acquired = True
                        break

                    remaining = deadline - now
                    if remaining <= 0:
                        raise TimeoutError(
                            "Hàng đợi xử lý AI đang bận, bà con vui lòng thử lại sau ít giây nhé!"
                        )

                    wait_for = remaining
                    if is_my_turn and has_concurrency and not has_rpm and hits:
                        wait_for = min(remaining, max(0.05, 60.0 - (now - hits[0]) + 0.02))
                    self._cond.wait(timeout=wait_for)
            finally:
                if not acquired and entry in self._waiting:
                    self._waiting.remove(entry)
                    self._cond.notify_all()

        try:
            yield
        finally:
            with self._cond:
                self._active = max(0, self._active - 1)
                self._cond.notify_all()


_GEMINI_CONTROLLER = _GeminiTrafficController()


def get_gemini_queue_stats() -> Dict[str, int]:
    """Return current active & queued request counts for diagnostics."""
    return _GEMINI_CONTROLLER.stats()


def call_gemini_chat(
    messages: List[Dict[str, str]],
    tier: str = "user",
    timeout: int = 12,
) -> Tuple[str, str]:
    """
    Call Google Gemini API using the tier's API key & model chain (with in-process queue/throttling
    and automatic fallback), falling back to local/remote Ollama (default qwen3:8b) if all Gemini models fail.
    Returns (reply_text, used_model_name).
    """
    cfg = get_tier_config(tier)
    api_key = cfg["api_key"]
    last_err: Optional[Exception] = None

    if not api_key:
        key_name = "GEMINI_JUDGE_API_KEY" if tier == "judge" else "GEMINI_USER_API_KEY"
        last_err = RuntimeError(
            f"Chưa cấu hình {key_name} trong file .env. Vui lòng mở file .env và điền Google Gemini API Key của bạn."
        )
    else:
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

        try:
            with _GEMINI_CONTROLLER.acquire(tier=tier):
                for model_id in cfg["models_chain"]:
                    is_thinking_model = model_id.startswith(("gemini-4", "gemini-3.8", "gemini-3.7", "gemini-3.6"))
                    gen_cfg: Dict[str, Any] = {
                        "temperature": 0.55,
                        "maxOutputTokens": 2048 if is_thinking_model else 768,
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
                        break
                    except urllib.error.URLError as e:
                        last_err = RuntimeError(f"Lỗi kết nối tới Google Gemini API ({model_id}): {e}")
                        continue
                    except (TimeoutError, OSError, ValueError) as e:
                        last_err = RuntimeError(f"Gemini timeout/connection error ({model_id}): {e}")
                        continue
        except (TimeoutError, RuntimeError) as queue_err:
            last_err = queue_err

    # Final fallback: Ollama (default qwen3:8b)
    ollama_cfg = _get_ollama_fallback_config()
    if ollama_cfg["enabled"]:
        try:
            reply = _post_ollama_chat(
                messages,
                base_url=ollama_cfg["base_url"],
                model=ollama_cfg["model"],
                timeout=ollama_cfg["timeout"],
            )
            return reply, f"ollama/{ollama_cfg['model']}"
        except Exception as ollama_err:
            if last_err is None:
                last_err = RuntimeError(f"Ollama fallback ({ollama_cfg['model']}) lỗi: {ollama_err}")

    raise last_err or RuntimeError("Không thể gọi bất kỳ mô hình Gemini hay Ollama fallback nào.")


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
