import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm_chat import get_env

DEBUG = get_env("DJANGO_DEBUG", "false").lower() in {"1", "true", "yes"}

_raw_secret = get_env("DJANGO_SECRET_KEY", "")
if not _raw_secret or _raw_secret.startswith("django-insecure-"):
    if DEBUG:
        SECRET_KEY = "django-insecure-local-dev-only"
    else:
        raise RuntimeError(
            "Thiếu DJANGO_SECRET_KEY bảo mật trong file .env khi chạy DJANGO_DEBUG=False."
        )
else:
    SECRET_KEY = _raw_secret

ALLOWED_HOSTS = [
    h.strip()
    for h in get_env("DJANGO_ALLOWED_HOSTS", "agri.membau.site,127.0.0.1,localhost").split(",")
    if h.strip() and h.strip() != "*"
]
CSRF_TRUSTED_ORIGINS = [
    o.strip()
    for o in get_env(
        "CSRF_TRUSTED_ORIGINS",
        "https://agri.membau.site,http://127.0.0.1:8036,http://localhost:8036",
    ).split(",")
    if o.strip()
]

# Cloudflare Tunnel & reverse proxy security headers
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
USE_X_FORWARDED_HOST = True
SECURE_COOKIES = get_env("SECURE_COOKIES", "false").lower() in {"1", "true", "yes"}
CSRF_COOKIE_SECURE = SECURE_COOKIES
CSRF_COOKIE_SAMESITE = "Lax"
SECURE_CONTENT_TYPE_NOSNIFF = True
X_FRAME_OPTIONS = "DENY"
SECURE_REFERRER_POLICY = "same-origin"
DATA_UPLOAD_MAX_MEMORY_SIZE = 6 * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 6 * 1024 * 1024

INSTALLED_APPS = [
    "django.contrib.staticfiles",
    "assistant",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
]

ROOT_URLCONF = "coffeegpt.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
            ],
        },
    },
]

WSGI_APPLICATION = "coffeegpt.wsgi.application"
DATABASES = {}

LANGUAGE_CODE = "vi"
TIME_ZONE = "Asia/Ho_Chi_Minh"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
MEDIA_URL = "/media/"
MEDIA_ROOT = PROJECT_ROOT / "outputs" / "uploads"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
