"""
Calls to the company's own AI server (NVIDIA DGX Spark, QWEN_BASE_URL) --
its OpenAI-style API (/embeddings, /chat/completions) and its reranker
(/rerank, which Docker Model Runner serves one level up: .../engines/rerank,
not .../engines/v1/rerank). Used by app/services/embeddings.py,
app/api/routes/chat.py and app/services/ocr.py. Nothing sent here leaves
the company network.

post() retries QWEN_MAX_RETRIES times when the server is busy (HTTP 429 /
5xx) or can't be reached, and raises QwenServerError -- whose message is
shown to people -- when it still fails.
"""

import logging
import time

logger = logging.getLogger("darai.qwen")


class QwenServerError(RuntimeError):
    """The Document AI Assist server couldn't be used -- the message is shown to people."""


def post(
    path: str, body: dict, model_setting: str, timeout: float | None = None, outside_v1: bool = False
) -> dict:
    """
    POSTs `body` to QWEN_BASE_URL + `path` and returns the JSON answer.
    `model_setting` is the .env name holding body["model"] (named in the
    "model not found" message). `timeout` (seconds) defaults to
    QWEN_TIMEOUT_SECONDS. `outside_v1=True` drops a trailing "/v1" from
    QWEN_BASE_URL first (for /rerank).
    """
    import requests

    from app.config import settings

    base = (settings.QWEN_BASE_URL or "").strip().rstrip("/")
    if not base:
        raise QwenServerError("QWEN_BASE_URL isn't set in the API's .env.")
    models_list = base + "/models"
    if outside_v1 and base.endswith("/v1"):
        base = base[: -len("/v1")]
    url = base + path
    attempts = max(0, settings.QWEN_MAX_RETRIES) + 1
    retry_reason = ""
    for attempt in range(1, attempts + 1):
        try:
            response = requests.post(url, json=body, timeout=timeout or settings.QWEN_TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            retry_reason = f"{exc.__class__.__name__}: {str(exc)[:200]}"
        else:
            if response.status_code == 200:
                try:
                    return response.json()
                except ValueError as exc:
                    raise QwenServerError(
                        f"The Document AI Assist server sent back something unexpected for {path}."
                    ) from exc
            detail = response.text.strip()[:300]
            if response.status_code == 404:
                raise QwenServerError(
                    f"The Document AI Assist server has no model '{body.get('model')}' -- set {model_setting} "
                    f"in .env to a name it lists ({models_list}). ({detail})"
                )
            if response.status_code != 429 and response.status_code < 500:
                raise QwenServerError(
                    f"The Document AI Assist server didn't accept the request (HTTP {response.status_code}): {detail}"
                )
            retry_reason = f"HTTP {response.status_code}: {detail}"
        logger.warning("Document AI Assist server call %s failed (try %d of %d): %s", path, attempt, attempts, retry_reason)
        if attempt < attempts:
            time.sleep(2 * attempt)
    raise QwenServerError(
        f"The Document AI Assist server (QWEN_BASE_URL) couldn't be reached ({retry_reason}) -- "
        "please try again shortly."
    )
