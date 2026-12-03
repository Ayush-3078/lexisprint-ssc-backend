"""Django settings for LexiSprint SSC (local development)."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=True)


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _env_list(name: str, default: str = "") -> list[str]:
    raw = os.getenv(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "unsafe-dev-fallback-key")
DEBUG = _env_bool("DJANGO_DEBUG", default=True)
ALLOWED_HOSTS = _env_list("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1")

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "django.contrib.postgres",
    "corsheaders",
    "rest_framework",
    "api",
    "accounts",
    "vocab",
    "study",
    "quizzes",
    "analytics",
    "practice",
    "llm_gateway",
    "llm_pipeline",
]

AUTH_USER_MODEL = "accounts.User"

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "corsheaders.middleware.CorsMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.getenv("DB_NAME", "lexisprint_ssc"),
        "USER": os.getenv("DB_USER", "lexi_user"),
        "PASSWORD": os.getenv("DB_PASSWORD", ""),
        "HOST": os.getenv("DB_HOST", "localhost"),
        "PORT": os.getenv("DB_PORT", "5432"),
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {
        "NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.MinimumLengthValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.CommonPasswordValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.NumericPasswordValidator",
    },
]

REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": [
        "api.authentication.CookieSessionAuthentication",
    ],
    "DEFAULT_PERMISSION_CLASSES": [
        "rest_framework.permissions.IsAuthenticated",
    ],
    "DEFAULT_RENDERER_CLASSES": [
        "rest_framework.renderers.JSONRenderer",
    ],
    "DEFAULT_THROTTLE_RATES": {
        "auth_rate": "10/minute",
        "otp_rate": "30/minute",
    },
    "EXCEPTION_HANDLER": "api.exceptions.custom_exception_handler",
}

CORS_ALLOWED_ORIGINS = [
    "http://localhost:5174",
    "http://127.0.0.1:5174",
]
CORS_ALLOW_CREDENTIALS = True

CSRF_TRUSTED_ORIGINS = [
    "http://localhost:5174",
    "http://127.0.0.1:5174",
]
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_AGE = 90 * 24 * 60 * 60
SESSION_SAVE_EVERY_REQUEST = True
SESSION_COOKIE_SAMESITE = "Lax"
CSRF_COOKIE_SAMESITE = "Lax"

LANGUAGE_CODE = "en-us"
TIME_ZONE = "Asia/Kolkata"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# Transactional email configuration (Brevo v3 HTTP API when configured; console fallback in local dev)
BREVO_API_KEY = os.getenv("BREVO_API_KEY", "").strip()
BREVO_SENDER_EMAIL = os.getenv("BREVO_SENDER_EMAIL", "").strip()
BREVO_SENDER_NAME = os.getenv("BREVO_SENDER_NAME", "LexiSprint").strip() or "LexiSprint"
BREVO_API_URL = os.getenv("BREVO_API_URL", "https://api.brevo.com/v3/smtp/email").strip()
BREVO_CONFIGURED = bool(BREVO_API_KEY and BREVO_SENDER_EMAIL)
DEFAULT_FROM_EMAIL = (
    f"{BREVO_SENDER_NAME} <{BREVO_SENDER_EMAIL}>"
    if BREVO_SENDER_EMAIL
    else f"{BREVO_SENDER_NAME} <no-reply@lexisprint.local>"
)
EMAIL_BACKEND = "django.core.mail.backends.console.EmailBackend"


def _parse_model_specs(env_name: str, default_family: str) -> list[dict[str, str]]:
    """Parse comma-separated `model_id|family` specs from env without hardcoding model IDs."""
    specs: list[dict[str, str]] = []
    for raw in _env_list(env_name, ""):
        if "|" in raw:
            model_id, family = raw.split("|", 1)
        else:
            model_id = raw
            if "/" in model_id:
                family = model_id.split("/", 1)[0]
            elif model_id.lower().startswith("gemini"):
                family = "gemini"
            else:
                family = default_family
        clean_id = model_id.strip()
        clean_family = family.strip().lower() or default_family
        if clean_id:
            specs.append({"id": clean_id, "family": clean_family})
    return specs


LLM_ENABLED = _env_bool("LLM_ENABLED", default=False)
LLM_AUTO_APPROVE_ENRICHMENT = _env_bool("LLM_AUTO_APPROVE_ENRICHMENT", default=False)
LLM_HIDE_UNVERIFIED_FROM_LEARNERS = _env_bool("LLM_HIDE_UNVERIFIED_FROM_LEARNERS", default=False)
LLM_PING_REASONING_MODELS = _env_list("LLM_PING_REASONING_MODELS", "gpt-oss,qwen")
LLM_PING_REASONING_MAX_TOKENS = int(os.getenv("LLM_PING_REASONING_MAX_TOKENS", "1024"))
LLM_REASONING_MAX_TOKENS_CAP = int(os.getenv("LLM_REASONING_MAX_TOKENS_CAP", "4096"))
LLM_DAILY_REQUEST_CAP = int(os.getenv("LLM_DAILY_REQUEST_CAP", "200"))
LLM_DAILY_TOKEN_CAP = int(os.getenv("LLM_DAILY_TOKEN_CAP", "500000"))
LLM_REQUEST_TIMEOUT_S = float(os.getenv("LLM_REQUEST_TIMEOUT_S", "30"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
LLM_MODEL_UNAVAILABLE_COOLDOWN_S = int(os.getenv("LLM_MODEL_UNAVAILABLE_COOLDOWN_S", "300"))
LLM_CIRCUIT_FAILURE_THRESHOLD = int(os.getenv("LLM_CIRCUIT_FAILURE_THRESHOLD", "5"))
LLM_CIRCUIT_OPEN_SECONDS = int(os.getenv("LLM_CIRCUIT_OPEN_SECONDS", "60"))

LLM_ROLE_PROVIDER_ORDER = {
    "generator": _env_list("LLM_GENERATOR_PROVIDERS", "gemini,groq,nvidia"),
    "verifier": _env_list("LLM_VERIFIER_PROVIDERS", "nvidia,groq,gemini"),
    "fast": _env_list("LLM_FAST_PROVIDERS", "groq,gemini,nvidia"),
}

LLM_PROVIDERS = {
    "gemini": {
        "key_env": "GEMINI_API_KEY",
        "base_url": os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").strip(),
        "rpm": int(os.getenv("GEMINI_RPM", "10")),
        "roles": {
            "generator": _parse_model_specs("LLM_GEMINI_GENERATOR_MODELS", "gemini"),
            "verifier": _parse_model_specs("LLM_GEMINI_VERIFIER_MODELS", "gemini"),
            "fast": _parse_model_specs("LLM_GEMINI_FAST_MODELS", "gemini"),
        },
    },
    "groq": {
        "key_env": "GROQ_API_KEY",
        "base_url": os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip(),
        "rpm": int(os.getenv("GROQ_RPM", "25")),
        "roles": {
            "generator": _parse_model_specs("LLM_GROQ_GENERATOR_MODELS", "groq"),
            "verifier": _parse_model_specs("LLM_GROQ_VERIFIER_MODELS", "groq"),
            "fast": _parse_model_specs("LLM_GROQ_FAST_MODELS", "groq"),
        },
    },
    "nvidia": {
        "key_env": "NVIDIA_API_KEY",
        "base_url": os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").strip(),
        "rpm": int(os.getenv("NVIDIA_RPM", "30")),
        "roles": {
            "generator": _parse_model_specs("LLM_NVIDIA_GENERATOR_MODELS", "nvidia"),
            "verifier": _parse_model_specs("LLM_NVIDIA_VERIFIER_MODELS", "nvidia"),
            "fast": _parse_model_specs("LLM_NVIDIA_FAST_MODELS", "nvidia"),
        },
    },
}

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "filters": {
        "redact_llm_secrets": {
            "()": "llm_gateway.security.SecretRedactingFilter",
        },
    },
    "formatters": {
        "simple": {
            "format": "[{asctime}] {levelname} {name}: {message}",
            "style": "{",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "simple",
        },
    },
    "root": {
        "handlers": ["console"],
        "level": "INFO",
    },
    "loggers": {
        "django.request": {
            "handlers": ["console"],
            "level": "WARNING",
            "propagate": False,
        },
        "llm_gateway": {
            "handlers": ["console"],
            "filters": ["redact_llm_secrets"],
            "level": "INFO",
            "propagate": False,
        },
    },
}
