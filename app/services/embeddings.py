"""
Creates the embeddings (vectors) for document chunks and chat questions.

Two providers, chosen by EMBEDDING_PROVIDER in .env (app/config.py):

  * "qwen" (default): the Qwen embedding model on the company's own AI
    server (NVIDIA DGX Spark, QWEN_BASE_URL; EMBEDDING_MODEL = the name the
    server lists, e.g. ai/qwen3-embedding), through its OpenAI-style
    /embeddings endpoint. Nothing leaves the company network. The server
    returns 4096 numbers per text; the first EMBEDDING_DIMENSIONS are kept
    (Qwen3 embeddings are trained to allow this) and scaled back to length 1.
    Questions get "Instruct: QWEN_EMBEDDING_INSTRUCTION\\nQuery:" in front
    (Qwen's documented format), document text gets nothing. Each call is
    logged ("Qwen embeddings: ... tokens").
  * "local": a sentence-transformers model on this machine
    (EMBEDDING_MODEL, e.g. BAAI/bge-large-en-v1.5) -- described below.

Every caller goes through embed_texts() (documents) or embed_query()
(questions); nothing else in the app knows which provider is used. Each
stored chunk is stamped with EMBEDDING_MODEL, and search only compares
chunks of the current model -- switching provider or model therefore
needs Clear Knowledge Base + re-adding the documents.

Storage format: SQL Server 2025's native VECTOR(EMBEDDING_DIMENSIONS)
type (see sql/sqlserver2025/001_create_schema.sql), not a serialized byte
buffer -- the old VARBINARY(MAX) approach (spec §3.3's "Embeddings stored
as VARBINARY(MAX) (serialized float array)") is retired along with the
old SQL Server 2019 database. SQLAlchemy has no built-in VECTOR column
type, and its ORM/Core query builder can't express VECTOR_DISTANCE()
either, so every read or write of DarAI_DocumentChunks.Embedding goes
through raw parameterized SQL (see app/services/ingestion.py and
app/services/retrieval.py) rather than the ORM. A vector crosses that raw
-SQL boundary as a JSON-array string -- SQL Server's own documented text
representation for VECTOR, e.g. '[0.1, 0.2, ...]' -- produced by
to_vector_literal() below, bound as a plain string parameter and
explicitly CAST(... AS VECTOR(n)) in the SQL text. There's no confirmed
native pyodbc wire-level VECTOR type as of this writing (checked pyodbc's
own issue tracker and Microsoft's docs, found nothing) -- this uses the
JSON-array fallback SQL Server documents for non-vector-aware clients,
and it's worth a quick empirical smoke test against your real pyodbc
connection before trusting it under load.

The "local" model runs entirely on this machine: no API key, and document
text never leaves your network. The tradeoff is a one-time ~1.3GB model
download (from Hugging Face, on first run) and CPU time per chunk.
"""

import json
import logging
import threading
import time
from typing import Optional

import numpy as np

from app.config import settings

logger = logging.getLogger("darai.embeddings")

_model = None  # local sentence-transformers model, loaded on first use
_model_lock = threading.Lock()


class EmbeddingServiceError(RuntimeError):
    """The embedding provider couldn't create vectors -- the message is shown to people."""


_PROVIDERS = ("qwen", "local")


def provider() -> str:
    """ "qwen" or "local"; anything else (e.g. the retired "voyage") is refused, never sent anywhere."""
    chosen = (settings.EMBEDDING_PROVIDER or "qwen").strip().lower()
    if chosen not in _PROVIDERS:
        raise EmbeddingServiceError(
            f"EMBEDDING_PROVIDER={chosen} isn't supported -- set EMBEDDING_PROVIDER=qwen "
            "(the Document AI Assist server) in .env, or remove the line."
        )
    return chosen


def uses_local_model() -> bool:
    return provider() == "local"


# ---------------------------------------------------------------------------
# Local model (sentence-transformers)
# ---------------------------------------------------------------------------


def _get_model():
    # Loaded lazily, once, on first use -- not at import time -- so
    # importing this module (e.g. for tests, or with EMBEDDING_PROVIDER=qwen)
    # doesn't load torch or download a model.
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                _model = SentenceTransformer(settings.EMBEDDING_MODEL)
    return _model


def _validate_dimension(vector: np.ndarray) -> None:
    # Catches a mismatch as early and as loudly as possible -- at
    # embedding time, not as a silent bad INSERT/CAST failure later.
    if vector.shape[0] != settings.EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"{settings.EMBEDDING_MODEL} produced a {vector.shape[0]}-dim "
            f"vector, but app/config.py's EMBEDDING_DIMENSIONS is set to "
            f"{settings.EMBEDDING_DIMENSIONS}. That constant must also "
            f"match the VECTOR(n) size in "
            f"sql/sqlserver2025/001_create_schema.sql -- update "
            f"EMBEDDING_DIMENSIONS (and the schema, if already applied) "
            f"before ingesting anything with this model."
        )


def _local_embed(texts: list[str]) -> list[np.ndarray]:
    vectors = _get_model().encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return [np.asarray(vector, dtype=np.float32) for vector in vectors]


# ---------------------------------------------------------------------------
# Qwen on the Document AI Assist server (NVIDIA DGX Spark)
# ---------------------------------------------------------------------------

# Texts per request; the server read 32 chunks of 1,000 characters in about
# 2 s, and the character cap keeps one request from getting very large.
_QWEN_MAX_TEXTS = 32
_QWEN_MAX_CHARS = 100_000


def _qwen_post(batch: list[str]) -> dict:
    """One /embeddings call (retries and messages: app/services/qwen_server.py)."""
    from app.services import qwen_server

    try:
        return qwen_server.post(
            "/embeddings",
            {"model": (settings.EMBEDDING_MODEL or "").strip(), "input": batch},
            model_setting="EMBEDDING_MODEL",
        )
    except qwen_server.QwenServerError as exc:
        raise EmbeddingServiceError(str(exc)) from exc


def _qwen_embed(texts: list[str]) -> list[np.ndarray]:
    dims = settings.EMBEDDING_DIMENSIONS
    vectors: list[np.ndarray] = []
    tokens = 0
    started = time.perf_counter()
    for batch in _batches([t if t.strip() else " " for t in texts], _QWEN_MAX_TEXTS, _QWEN_MAX_CHARS):
        result = _qwen_post(batch)
        try:
            data = sorted(result["data"], key=lambda item: item.get("index", 0))
            raw = [item["embedding"] for item in data]
        except (KeyError, TypeError) as exc:
            raise EmbeddingServiceError(
                "The Document AI Assist server sent back something that isn't an embeddings answer."
            ) from exc
        if len(raw) != len(batch):
            raise EmbeddingServiceError(
                f"The Document AI Assist server returned {len(raw)} vectors for {len(batch)} texts."
            )
        for values in raw:
            # Keep the first `dims` numbers (the VECTOR(1024) column) and
            # scale back to length 1; a shorter vector is left for
            # _validate_dimension to report.
            vector = np.asarray(values, dtype=np.float32)[:dims]
            norm = float(np.linalg.norm(vector))
            vectors.append(vector / norm if norm > 0 else vector)
        tokens += int((result.get("usage") or {}).get("total_tokens", 0) or 0)
    logger.info(
        "Qwen embeddings: %d text(s), %d tokens, %.1f s (model %s)",
        len(texts), tokens, time.perf_counter() - started, settings.EMBEDDING_MODEL,
    )
    return vectors


def _qwen_query_text(query: str) -> str:
    # Qwen3-Embedding's documented query format; passages get no instruction.
    return f"Instruct: {settings.QWEN_EMBEDDING_INSTRUCTION.strip()}\nQuery:{query}"


def _batches(texts: list[str], max_texts: int, max_chars: int):
    batch, chars = [], 0
    for text in texts:
        if batch and (len(batch) >= max_texts or chars + len(text) > max_chars):
            yield batch
            batch, chars = [], 0
        batch.append(text)
        chars += len(text)
    if batch:
        yield batch


# ---------------------------------------------------------------------------
# What the rest of the app calls
# ---------------------------------------------------------------------------


def embed_texts(texts: list[str]) -> list[np.ndarray]:
    """
    Embeds a batch of document/passage chunks, order-preserving. Qwen and
    the local model: plain text, no instruction or prefix. Called for every
    chunk of a document being indexed. For a live search question, use
    embed_query() instead.
    """
    if not texts:
        return []
    result = _qwen_embed(texts) if provider() == "qwen" else _local_embed(texts)
    for vector in result:
        _validate_dimension(vector)
    return result


def embed_query(query: str) -> np.ndarray:
    """
    Embeds a single live search question -- NOT for document chunks (use
    embed_texts() for those). Qwen: its "Instruct: ...\\nQuery:" line
    (QWEN_EMBEDDING_INSTRUCTION). Local model: prepends
    EMBEDDING_QUERY_INSTRUCTION_PREFIX (required by BGE-*-en-v1.5 models).
    Called from app/services/retrieval.py's search().
    """
    if provider() == "qwen":
        vector = _qwen_embed([_qwen_query_text(query)])[0]
    else:
        vector = _local_embed([settings.EMBEDDING_QUERY_INSTRUCTION_PREFIX + query])[0]
    _validate_dimension(vector)
    return vector


def rerank_enabled() -> bool:
    """True when RERANK_MODEL is set in .env (the reranker on the Document AI Assist server; off by default)."""
    return bool((settings.RERANK_MODEL or "").strip())


def rerank(query: str, documents: list[str], top_k: int) -> list[tuple[int, float]]:
    """
    Asks the reranker model (RERANK_MODEL) on the Document AI Assist server how well
    each of `documents` answers `query`, through its /rerank endpoint
    (QWEN_BASE_URL without "/v1" + /rerank; llama.cpp / Jina style: {model, query, documents, top_n} ->
    results[{index, relevance_score}]). Returns up to `top_k` (index into
    `documents`, relevance score) pairs, most relevant first. Raises
    EmbeddingServiceError on failure -- app/services/retrieval.py then falls
    back to the plain distance order, so chat keeps working.

    Tested with Qwen3-Reranker-4B on the DGX Spark (Dec 2026): scores are
    0-1, close to 1 for a passage that answers the question and close to 0
    for one that doesn't; Arabic works. Check real questions with
    GET /api/chat/debug-retrieval before setting RERANK_MIN_SCORE.
    """
    if not documents or top_k <= 0:
        return []
    from app.services import qwen_server

    model = settings.RERANK_MODEL.strip()
    started = time.perf_counter()
    try:
        answer = qwen_server.post(
            "/rerank",
            {
                "model": model,
                "query": query,
                "documents": [d if d.strip() else " " for d in documents],
                "top_n": min(top_k, len(documents)),
            },
            model_setting="RERANK_MODEL",
            outside_v1=True,
        )
        ranked = [(int(item["index"]), float(item["relevance_score"])) for item in answer["results"]]
    except qwen_server.QwenServerError as exc:
        raise EmbeddingServiceError(str(exc)) from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise EmbeddingServiceError("The reranker on the Document AI Assist server sent back an unexpected answer.") from exc
    if any(not 0 <= index < len(documents) for index, _ in ranked):
        raise EmbeddingServiceError("The reranker returned an unknown position.")
    ranked.sort(key=lambda pair: pair[1], reverse=True)
    logger.info(
        "Rerank: %d candidates, %.0f ms (model %s)",
        len(documents), (time.perf_counter() - started) * 1000, model,
    )
    return ranked[:top_k]


def warm_up() -> None:
    """
    Loads the model at start-up so the first upload doesn't wait: the model
    on the Document AI Assist server (which loads models on first use), or the
    local model on this machine.
    """
    embed_texts(["warm-up"])


def to_vector_literal(vector: np.ndarray) -> str:
    """
    Renders a vector as the JSON-array text SQL Server's VECTOR type
    accepts (e.g. '[0.1, 0.2, ...]'), for binding as a plain string
    parameter into a CAST(:param AS VECTOR(n)) in raw SQL -- see
    app/services/ingestion.py and app/services/retrieval.py. The
    float(x) conversion on each element matters: json.dumps on a bare
    numpy float32 either raises or (depending on numpy version) emits an
    overly long repr, neither of which is the plain decimal text SQL
    Server expects.
    """
    return json.dumps([float(x) for x in vector])
