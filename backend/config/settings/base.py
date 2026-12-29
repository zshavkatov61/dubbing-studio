import os
import sys
from pathlib import Path

from django.core.exceptions import ImproperlyConfigured
from django.utils.translation import gettext_lazy as _

from corsheaders.defaults import default_headers, default_methods
from decouple import config

# =============================================================================
# Paths
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(os.path.join(BASE_DIR, "apps"))

# =============================================================================
# Core
# =============================================================================

ENVIRONMENT = config("ENVIRONMENT", default="prod")
_ALLOWED_ENVIRONMENTS = ("dev", "test", "stage", "prod")
if ENVIRONMENT not in _ALLOWED_ENVIRONMENTS:
    raise ImproperlyConfigured(
        f"ENVIRONMENT must be one of {_ALLOWED_ENVIRONMENTS}, got {ENVIRONMENT!r}. "
        "DEBUG and all security flags are derived from this single value, so an "
        "unrecognized value (e.g. 'production') would silently run insecurely."
    )

# Single source of truth: derive DEBUG and every security flag from the validated value.
DEBUG = ENVIRONMENT == "dev"
IS_SECURE_ENV = ENVIRONMENT in ("stage", "prod")

APP_NAME = config("DJANGO_APP_NAME", default="AppName")

# A dev-friendly default keeps management commands and tests runnable without a full
# environment; stage/prod must provide a strong, explicit key (validated just below).
SECRET_KEY = config("DJANGO_SECRET_KEY", default="django-insecure-dev-only-change-me")
if IS_SECURE_ENV and (SECRET_KEY.startswith("django-insecure") or len(SECRET_KEY) < 50):
    raise ImproperlyConfigured(
        "DJANGO_SECRET_KEY must be a strong, explicit value of at least 50 chars in "
        "stage/prod. Generate one with: openssl rand -hex 64"
    )

ALLOWED_HOSTS = config(
    "DJANGO_ALLOWED_HOSTS",
    default="",
    cast=lambda v: [x for s in v.split(",") if (x := s.strip())],
)
# The container healthcheck (docker-compose*.yml) curls http://localhost:8000/healthcheck/
# from INSIDE the container, and Django validates that Host header too. A prod .env that
# lists only the public domain would therefore report every backend container unhealthy
# — and nginx (depends_on: service_healthy) would never start. Always accept "localhost"
# once hosts are configured; it is unreachable from outside the compose network. (An
# empty list is left alone so DEBUG keeps Django's localhost/127.0.0.1 convenience.)
if ALLOWED_HOSTS and "localhost" not in ALLOWED_HOSTS:
    ALLOWED_HOSTS.append("localhost")

ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# =============================================================================
# Security
# =============================================================================

# This app ALWAYS runs behind a reverse proxy that terminates TLS, holds the
# certificates and sets `X-Forwarded-Proto`. Django trusts that header here, so it
# correctly treats proxied HTTPS requests as secure and SECURE_SSL_REDIRECT does not
# loop. The in-stack nginx must NOT re-set X-Forwarded-Proto — doing so would overwrite
# the edge proxy's value (the line is intentionally left commented in nginx/nginx.conf).
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")

# DJANGO_BEHIND_TLS=False: stage/prod reached over plain HTTP on a private network or through an SSH tunnel (the
# dubbing GPU server sits behind a bastion, no edge proxy / certificate). Turns off the HTTPS redirect, secure-only
# cookies and HSTS; everything else stays prod. Never set it on a host that is reachable from the internet.
BEHIND_TLS = config("DJANGO_BEHIND_TLS", default=True, cast=bool)
HTTPS_ONLY = IS_SECURE_ENV and BEHIND_TLS

SECURE_SSL_REDIRECT = HTTPS_ONLY
SECURE_REDIRECT_EXEMPT = [r"^healthcheck/"]

SESSION_COOKIE_SECURE = HTTPS_ONLY
CSRF_COOKIE_SECURE = HTTPS_ONLY

SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "strict-origin-when-cross-origin"

# HSTS is only meaningful once TLS terminates correctly at the reverse proxy.
SECURE_HSTS_SECONDS = 31536000 if HTTPS_ONLY else 0
SECURE_HSTS_INCLUDE_SUBDOMAINS = HTTPS_ONLY
SECURE_HSTS_PRELOAD = HTTPS_ONLY

# Cap request body size (Django default is 2.5 MB); large media goes to S3 directly.
DATA_UPLOAD_MAX_MEMORY_SIZE = 10 * 1024 * 1024  # 10 MB
FILE_UPLOAD_MAX_MEMORY_SIZE = 10 * 1024 * 1024  # 10 MB

CSRF_TRUSTED_ORIGINS = config(
    "DJANGO_CSRF_TRUSTED_ORIGINS",
    default="",
    cast=lambda v: [x for s in v.split(",") if (x := s.strip())],
)

CORS_ALLOWED_ORIGINS = config(
    "DJANGO_CORS_ALLOWED_ORIGINS",
    default="",
    cast=lambda v: [x for s in v.split(",") if (x := s.strip())],
)
CORS_ALLOW_HEADERS = (*default_headers,)
CORS_ALLOW_METHODS = (*default_methods,)
CORS_ALLOW_CREDENTIALS = True

# =============================================================================
# Apps & Middleware
# =============================================================================

INSTALLED_APPS = [
    # Django (modeltranslation must be before admin)
    "modeltranslation",
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    # Third-party
    "django_cleanup.apps.CleanupConfig",
    "rosetta",
    "drf_spectacular",
    "rest_framework",
    "django_filters",
    "corsheaders",
    "django_structlog",
    "stdimage",
    "channels",
    # Local
    "common",
    "users",
    "dubbing",
]

MIDDLEWARE = [
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.locale.LocaleMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
    # Binds request_id + user_id to every structlog log line.
    "django_structlog.middlewares.RequestMiddleware",
]

# =============================================================================
# Database
# =============================================================================

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": config("POSTGRES_DB", default="app"),
        "USER": config("POSTGRES_USER", default="app"),
        "PASSWORD": config("POSTGRES_PASSWORD", default="app"),
        "HOST": config("POSTGRES_HOST", default="db"),
        "PORT": config("POSTGRES_PORT", default="5432"),
        # Persistent connections: Postgres forks a backend process per connection, so
        # reconnecting on every request costs CPU + latency under load. The value is a
        # TTL (recycle age), not a check interval. Set to 0 when running behind an
        # external pooler (pgbouncer in transaction mode) — the two pools conflict.
        "CONN_MAX_AGE": config("POSTGRES_CONN_MAX_AGE", default=600, cast=int),
        # Ping a reused connection at the start of each request, so a connection that
        # died while idle (db restart, network blip) reconnects silently instead of
        # serving a one-off 500. Only meaningful with CONN_MAX_AGE > 0.
        "CONN_HEALTH_CHECKS": True,
    }
}

# =============================================================================
# Cache (Redis)
# =============================================================================

REDIS_HOST = config("REDIS_HOST", default="redis")
REDIS_PORT = config("REDIS_PORT", default=6379, cast=int)

# WebSockets (Django Channels): live job updates in the dubbing studio. Redis db 2 (db 0 = Celery, db 1 = cache).
# The GPU worker on the host publishes to the same layer through the 127.0.0.1-published Redis.
CHANNEL_LAYERS = {
    "default": {
        "BACKEND": "channels_redis.core.RedisChannelLayer",
        "CONFIG": {"hosts": [f"redis://{REDIS_HOST}:{REDIS_PORT}/2"]},
    }
}

CACHES = {
    "default": {
        "BACKEND": "django.core.cache.backends.redis.RedisCache",
        # db 1: Celery's broker + results live in db 0 (config/celery.py). Separate dbs
        # let `make flush-cache` wipe the cache without touching queued tasks.
        "LOCATION": f"redis://{REDIS_HOST}:{REDIS_PORT}/1",
        "TIMEOUT": 600,
    }
}

# =============================================================================
# Auth
# =============================================================================

AUTH_USER_MODEL = "users.User"

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

# =============================================================================
# Templates
# =============================================================================

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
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

# =============================================================================
# Static & Media
# =============================================================================

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "static"
STATICFILES_DIRS = [BASE_DIR / "static_src"]

MEDIA_URL = "media/"
MEDIA_ROOT = BASE_DIR / "media"

# =============================================================================
# Internationalization
# =============================================================================

LANGUAGE_CODE = "en"
TIME_ZONE = "Asia/Tashkent"
USE_I18N = True
USE_TZ = True

LANGUAGES = (
    ("en", _("English")),
    ("ru", _("Русский")),
)

LOCALE_PATHS = [BASE_DIR / "locale/"]

MODELTRANSLATION_DEFAULT_LANGUAGE = "en"
MODELTRANSLATION_LANGUAGES = ("en", "ru")

# =============================================================================
# Dubbing (the GPU pipeline; see docs/dubbing.md)
# =============================================================================

# Model environments, caches and work folders on the GPU host (~/stt_bench/envs/<name>, models/hf, runs/studio_*).
DUBBING_BENCH_DIR = config("DUBBING_BENCH_DIR", default="~/stt_bench")
# The step scripts (repo: gpu/scripts). The GPU worker runs from a checkout of this repo on the host.
DUBBING_SCRIPTS_DIR = config("DUBBING_SCRIPTS_DIR", default=str(BASE_DIR.parent / "gpu" / "scripts"))
# Celery queue served by the GPU host worker (concurrency 1: one job at a time on the one GPU).
DUBBING_GPU_QUEUE = config("DUBBING_GPU_QUEUE", default="gpu")
# Celery queue of the editor's requests (voice a line again, build the video), served by a second worker on the GPU
# host, one request at a time (scripts/gpu_worker.sh edit): a line voiced again must not wait behind a whole episode.
DUBBING_EDIT_QUEUE = config("DUBBING_EDIT_QUEUE", default="edit")
# Client timeout per LLM request (seconds). The shared GLM rule is 300 s; 2026-12-04 the administrator allowed this
# key answers of any length, so it is only a safety net against a dead connection (an answer this long would be
# ~140k tokens). Set 300 for a key under the shared rule.
DUBBING_GLM_TIMEOUT_S = config("DUBBING_GLM_TIMEOUT_S", default=3600, cast=int)
# LLM requests at once over all keys, 8 per key (the shared rule; glm_client.py); 0: GLM_KEYS is not set here.
DUBBING_LLM_SLOTS = 8 * len([k for k in config("GLM_KEYS", default="").split(",") if k.strip()])
DUBBING_MAX_HOURS = config("DUBBING_MAX_HOURS", default=3.0, cast=float)
DUBBING_MIN_FREE_GB = config("DUBBING_MIN_FREE_GB", default=15, cast=int)
# Uploads go straight from the browser to the bucket (presigned PUT, single request: S3 limit 5 GB).
DUBBING_MAX_UPLOAD_GB = config("DUBBING_MAX_UPLOAD_GB", default=5, cast=float)
# Parallel work (runner.py, resources.py): steps of a job run side by side when they do not depend on each other,
# and the GPU worker takes DUBBING_PARALLEL_JOBS jobs at once (scripts/gpu_worker.sh); what they use together is
# limited by a ledger shared on the host: GPU memory budget (GB) and CPU slots. The LLM key's 8 request slots are
# shared between all runs by glm_client.py (oldest job first).
DUBBING_PARALLEL_JOBS = config("DUBBING_PARALLEL_JOBS", default=2, cast=int)
# The GPU host's disk numbers for the studio pages (host.py): measured every DUBBING_HOST_REPORT_S by the GPU worker;
# every job's work folder re-measured every DUBBING_HOST_JOBS_EVERY reports.
DUBBING_HOST_REPORT_S = config("DUBBING_HOST_REPORT_S", default=60, cast=int)
DUBBING_HOST_JOBS_EVERY = config("DUBBING_HOST_JOBS_EVERY", default=10, cast=int)
# A deleted job's work folder on the GPU host is removed by the GPU worker (host.cleanup_orphans) once it has not
# changed for DUBBING_ORPHAN_GRACE_MIN minutes; 0 / False keeps them for `make gpu-cleanup`.
DUBBING_DELETE_WORK_DIRS = config("DUBBING_DELETE_WORK_DIRS", default=True, cast=bool)
DUBBING_ORPHAN_GRACE_MIN = config("DUBBING_ORPHAN_GRACE_MIN", default=10, cast=float)
DUBBING_PARALLEL_STEPS = config("DUBBING_PARALLEL_STEPS", default=True, cast=bool)
DUBBING_GPU_BUDGET_GB = config("DUBBING_GPU_BUDGET_GB", default=40, cast=float)
# The editor keeps the voice model in the GPU's memory between its requests (gpu/scripts/dub_voice_server.py: a line
# voiced again does not wait for the model to load). It leaves when the workers restart, when a job needs the memory,
# or after DUBBING_KEEP_VOICE_IDLE_MIN idle minutes (0: it stays). False: the voicing script runs by itself each time.
DUBBING_KEEP_VOICE = config("DUBBING_KEEP_VOICE", default=True, cast=bool)
DUBBING_KEEP_VOICE_IDLE_MIN = config("DUBBING_KEEP_VOICE_IDLE_MIN", default=0.0, cast=float)
DUBBING_CPU_SLOTS = config("DUBBING_CPU_SLOTS", default=2, cast=int)
# Self-healing (runner.py, tasks.watchdog): what a job does instead of failing.
# LLM unreachable: wait, checking every DUBBING_LLM_CHECK_S, up to DUBBING_LLM_MAX_WAIT_H, then retry the step.
DUBBING_LLM_URL_FILE = config("DUBBING_LLM_URL_FILE", default="~/stt_bench/.secrets/llm_url")
DUBBING_LLM_CHECK_S = config("DUBBING_LLM_CHECK_S", default=120, cast=int)
DUBBING_LLM_MAX_WAIT_H = config("DUBBING_LLM_MAX_WAIT_H", default=12.0, cast=float)
# The LLM server stops answering while a step's script runs: after this long the script is stopped and the step
# waits for the server as above (instead of its requests hanging on with no answer).
DUBBING_LLM_STOP_MIN = config("DUBBING_LLM_STOP_MIN", default=10.0, cast=float)
# GPU memory taken by another process: wait up to this long.
DUBBING_GPU_MAX_WAIT_MIN = config("DUBBING_GPU_MAX_WAIT_MIN", default=120, cast=int)
# Any other step failure: retry this many times (pause 2, 4 min) unless it is bad input.
DUBBING_STEP_RETRIES = config("DUBBING_STEP_RETRIES", default=2, cast=int)
# A running job with no heartbeat for this long (worker died / host rebooted) is put back in the queue,
# at most DUBBING_AUTO_RESUMES times.
DUBBING_STALE_MIN = config("DUBBING_STALE_MIN", default=10, cast=int)
DUBBING_AUTO_RESUMES = config("DUBBING_AUTO_RESUMES", default=3, cast=int)
# LLM cost shown in the studio (price per 1M tokens; both 0 = no cost column). Reasoning is billed as completion.
DUBBING_LLM_PRICE_PROMPT_PER_M = config("DUBBING_LLM_PRICE_PROMPT_PER_M", default=0.0, cast=float)
DUBBING_LLM_PRICE_COMPLETION_PER_M = config("DUBBING_LLM_PRICE_COMPLETION_PER_M", default=0.0, cast=float)
DUBBING_LLM_CURRENCY = config("DUBBING_LLM_CURRENCY", default="USD")
DUBBING_UPLOAD_EXTENSIONS = (
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
    ".avi",
    ".ts",
    ".m4v",
    ".m4a",
    ".mp3",
    ".wav",
    ".aac",
    ".flac",
    ".ogg",
    ".opus",
)

LOGIN_URL = "admin:login"
