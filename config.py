"""Every setting in one place. Change one by setting an environment variable; see .env.example."""

import os
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent


def setting(name: str, default: str) -> str:
    """Read EVIDENCEOPS_<name>. An empty value counts as not set."""
    return os.environ.get("EVIDENCEOPS_" + name, "").strip() or default


def loopback(url: str) -> str:
    """Accept only a model server on this computer, so evidence can never leave it."""
    parts = urlsplit(url)
    if parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"Model servers must run on this computer, not at {parts.hostname}")
    return url.rstrip("/")


# Folders. V2 writes only inside LOCAL_DIR and never changes the evidence folder.
LOCAL_DIR = Path(setting("LOCAL_DIR", str(ROOT / "var")))
STARTER_DIR = ROOT / "EvidenceOps_Data_Starter" / "data"
DEMO_DIR = LOCAL_DIR / "demo-data"
DATA_DIR = Path(setting("DATA_DIR", str(STARTER_DIR if STARTER_DIR.is_dir() else DEMO_DIR)))
STEEL_DIR = Path(setting("STEEL_DIR", str(LOCAL_DIR / "steel")))

# Optional PostgreSQL with pgvector. Empty means: keep the vectors in SQLite.
DATABASE_URL = setting("DATABASE_URL", "")

# Models. The defaults were chosen in December 2026 to fit together in 8 GB of GPU memory.
AI_ENABLED = setting("AI_ENABLED", "0") == "1"
OLLAMA_URL = loopback(setting("OLLAMA_URL", "http://127.0.0.1:11434"))
CHAT_MODEL = setting("CHAT_MODEL", "qwen3.5:4b")
JUDGE_MODEL = setting("JUDGE_MODEL", CHAT_MODEL)  # a different model here removes self-checking
EMBED_MODEL = setting("EMBED_MODEL", "qwen3-embedding:0.6b")
RERANK_URL = loopback(setting("RERANK_URL", "http://127.0.0.1:8012"))
RERANK_MODEL = setting("RERANK_MODEL", "")  # empty means: no reranking
MODEL_TIMEOUT = float(setting("MODEL_TIMEOUT", "120"))
CONTEXT_TOKENS = int(setting("CONTEXT_TOKENS", "8192"))

# Search. Each method hands over CANDIDATES results; the answer may use the best TOP_K.
CANDIDATES = 20
TOP_K = 5

# API.
DEV_MODE = setting("ENV", "dev") == "dev"  # shows /docs
SESSION_HOURS = 8
REQUESTS_PER_MINUTE = int(setting("REQUESTS_PER_MINUTE", "120"))
ALLOWED_HOSTS = setting("ALLOWED_HOSTS", "127.0.0.1,localhost").split(",")
BEHIND_PROXY = setting("BEHIND_PROXY", "0") == "1"  # only then trust X-Forwarded-For
