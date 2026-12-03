import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import auth, chat, data_management, documents, settings, sources
from app.config import settings as app_settings

app = FastAPI(title="Document Processing & Chat API")


# .env names from the retired Anthropic / Voyage AI setup -- ignored now
_RETIRED_SETTINGS = (
    "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "VOYAGE_API_KEY", "VOYAGE_MAX_RETRIES",
    "VOYAGE_TIMEOUT_SECONDS", "CHAT_PROVIDER", "OCR_PROVIDER", "OCR_MODEL",
    "OCR_PAGES_PER_CALL", "OCR_MAX_RETRIES",
)


def _log_ai_services() -> None:
    """
    One start-up line saying what each part uses (from .env), so a wrong or
    missing setting shows in the console without opening .env, plus a
    reminder for retired .env lines. Only names are logged -- never values
    of keys or passwords.
    """
    s = app_settings
    log = logging.getLogger("uvicorn.error")
    log.info(
        "AI server %s -- chat: %s, embeddings: %s (%s), OCR: %s, reranker: %s",
        s.QWEN_BASE_URL, s.QWEN_MODEL,
        (s.EMBEDDING_PROVIDER or "qwen").strip().lower(), s.EMBEDDING_MODEL,
        "on" if s.OCR_ENABLED else "off",
        (s.RERANK_MODEL or "").strip() or "off",
    )
    retired = [name for name in _RETIRED_SETTINGS if name in os.environ]
    if retired:
        log.warning("No longer used, can be removed from .env: %s", ", ".join(retired))


_log_ai_services()

# Sites allowed to call the API from the browser: the Angular dev server and
# the test site. Origins are matched exactly -- no trailing "/" or path.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200", "https://dardocaitest.daralriyadh.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router, prefix="/api/auth", tags=["auth"])
app.include_router(chat.router, prefix="/api/chat", tags=["chat"])
app.include_router(documents.router, prefix="/api/documents", tags=["documents"])
app.include_router(sources.router, prefix="/api/sources", tags=["sources"])
app.include_router(
    data_management.router, prefix="/api/data-management", tags=["data-management"]
)
app.include_router(settings.router, prefix="/api/settings", tags=["settings"])


@app.get("/api/health")
def health_check():
    return {"status": "ok"}
