"""
Chat + retrieval-based query routing (spec §3.4, §8 build order item 3).

Each message is embedded and checked against the shared knowledge base via
app/services/retrieval.py's SQL Server VECTOR_DISTANCE search. Clearing
MAX_COSINE_DISTANCE *is* the routing decision -- there's no separate
classifier call:
  - At or below the cutoff -> the chat model gets the matched chunks and answers
    from them when they contain the answer, with a deterministic "Source:
    filename" citation appended to what gets persisted (never left to the
    model to cite reliably on its own), UsedDocuments=True. When the chunks
    are only loosely related and don't answer a general question (e.g. a
    National Day newsletter for "who is the King of Saudi Arabia?"), the model
    answers from general knowledge instead and says so with a marker line
    at the end of its reply, which turns the answer into a GENERAL
    KNOWLEDGE one (no sources). A
    question about the company itself that the documents don't cover is
    still answered "not in the documents", never guessed.
  - Above the cutoff, or an empty knowledge base -> general knowledge,
    same behavior as Phase 1, UsedDocuments=False.

Every prompt also carries the current date and time (APP_TIMEZONE, Saudi
time by default), since the model has no clock of its own.

The chat model is Qwen (QWEN_MODEL) on the company's own AI server (NVIDIA
DGX Spark, QWEN_BASE_URL) -- questions, passages and conversations never
leave the company network.

Every message logs which path was taken and the best (lowest) distance --
spec §3.4: "useful for debugging the classifier/threshold over time."
Note this is a DISTANCE, not the old similarity score -- lower is better.
"""

import logging
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import asc, desc, func
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.config import settings
from app.db.models import ChatMessage, Conversation, User
from app.db.session import get_db
from app.schemas import (
    ChatHistoryItem,
    ChatMessageRequest,
    ChatMessageResponse,
    ClearMyConversationsResponse,
    ConversationDeleteResponse,
    ConversationListItem,
    ConversationRenameRequest,
    DebugRetrievalChunk,
    DebugRetrievalResponse,
)
from app.services import retrieval
from app.services.embeddings import EmbeddingServiceError, rerank, rerank_enabled

router = APIRouter()
logger = logging.getLogger("darai.chat")

# Sidebar conversation titles: same truncation rule the frontend used to
# apply client-side (ChatStateService.registerConversation, now retired in
# favor of this server-side title) -- kept here so the title is generated
# once, consistently, no matter which client sends the first message.
_TITLE_MAX_LEN = 40


def _make_title(first_message: str) -> str:
    text = first_message.strip()
    if len(text) > _TITLE_MAX_LEN:
        return f"{text[:_TITLE_MAX_LEN]}…"
    return text or "Untitled conversation"


_GENERAL_SYSTEM_PROMPT_TEMPLATE = (
    "You are Document AI Assist, a helpful assistant in Dar Al Riyadh's "
    "internal document processing and chat application. Answer from your "
    "general knowledge.\n\n{now}"
)

# The marker line the model ends a knowledge-base reply with; removed before
# the reply is shown or stored. [[GENERAL]] = the passages didn't answer it.
# It comes at the END so the model labels what it actually wrote: with the
# marker first, Qwen sometimes picked [[DOCUMENTS]] and then answered from
# general knowledge (a KNOWLEDGE BASE label with document sources on a
# general answer), or wrote only the marker. A marker at the start is still
# accepted.
_MARKER_DOCUMENTS = "[[DOCUMENTS]]"
_MARKER_GENERAL = "[[GENERAL]]"
# Lenient: Qwen now and then bolds it or makes up a variant such as
# **[[DOCUMENTS_NOT_COVERED]]** -- still a marker, and never shown.
_MARKER_END_RE = re.compile(
    r"\s*[*_`]*\s*\[\[\s*(DOCUMENTS|GENERAL)[A-Z_ -]*\]\]\s*[*_`]*\s*$", re.IGNORECASE
)
_MARKER_START_RE = re.compile(
    r"^\s*[*_`]*\s*\[\[\s*(DOCUMENTS|GENERAL)[A-Z_ -]*\]\]\s*[*_`]*\s*", re.IGNORECASE
)
# How many times a reply that was only the marker is asked again
_EMPTY_REPLY_RETRIES = 2

_KB_SYSTEM_PROMPT_TEMPLATE = (
    "You are Document AI Assist, a helpful assistant in Dar Al Riyadh's "
    "internal document processing and chat application. Below are passages "
    "from the company's shared document knowledge base, found by a search "
    "for the user's question. They may be on a related topic without "
    "actually answering it -- for example, history when the question is "
    "about today.\n\n"
    "- If the passages answer the question, answer using them.\n"
    "- If they don't, and the question is about Dar Al Riyadh itself (its "
    "policies, procedures, people, projects or other internal matters), say "
    "plainly that the documents don't cover it. Don't guess.\n"
    "- If they don't, and it's a general question (facts about the world, "
    "countries and their relations, current affairs, dates and times, "
    "definitions, how-to), answer it fully from your general knowledge, "
    "without saying the documents don't cover it.\n\n"
    "After your answer, end your reply with one last line holding only a "
    f"marker for what the answer is based on: {_MARKER_DOCUMENTS} if it's "
    "based on the passages or says the documents don't cover it, "
    f"{_MARKER_GENERAL} if it's general knowledge. The marker is removed "
    "before the user sees the reply.\n\n"
    "{now}\n\n"
    "--- CONTEXT ---\n{context}\n--- END CONTEXT ---"
)


def _now_line() -> str:
    """'Current date and time: ...' in APP_TIMEZONE -- the model has no clock of its own."""
    try:
        tz = ZoneInfo(settings.APP_TIMEZONE)
        tz_name = settings.APP_TIMEZONE
    except (ZoneInfoNotFoundError, ValueError):
        # e.g. Windows without the tzdata package: Saudi time has no DST, so
        # a fixed +03:00 is exact for the default
        logger.warning("Time zone %r not available -- using UTC+03:00", settings.APP_TIMEZONE)
        tz, tz_name = timezone(timedelta(hours=3)), "UTC+03:00"
    now = datetime.now(tz)
    offset = now.strftime("%z")
    return (
        f"Current date and time: {now:%A}, {now.day} {now:%B %Y}, {now:%H:%M} "
        f"({tz_name}, UTC{offset[:3]}:{offset[3:]}). Use it for questions about "
        "today's date or the current time."
    )


# A [[DOCUMENTS]] answer whose best reranker score against the passages is
# below this is treated as general knowledge (see _answer_uses_passages).
# Measured with Qwen3-Reranker-4B (Dec 2026): answers taken from the
# passages, and "the documents don't cover it" answers, score 0.95-1.0;
# general-knowledge answers 0.000-0.005.
_ANSWER_SUPPORT_MIN_SCORE = 0.1


def _answer_uses_passages(reply: str, matches: list[retrieval.RetrievedChunk]) -> bool:
    """
    Whether a reply the model labelled [[DOCUMENTS]] is really based on the
    passages: the reranker scores the reply against each passage. Qwen now
    and then labels a general-knowledge answer [[DOCUMENTS]] (seen in longer
    Arabic conversations), which would show it as KNOWLEDGE BASE with
    document sources. Only with the reranker on (RERANK_MODEL); when it's
    off or fails, the model's label is kept (True).
    """
    if not rerank_enabled() or not matches or not reply.strip():
        return True
    try:
        ranked = rerank(reply[:2000], [m.chunk_text for m in matches], 1)
    except EmbeddingServiceError as exc:
        logger.warning("Answer check with the reranker failed -- keeping the model's label: %s", exc)
        return True
    best = ranked[0][1] if ranked else 0.0
    if best < _ANSWER_SUPPORT_MIN_SCORE:
        logger.info("Answer labelled DOCUMENTS scores %.3f against the passages -- shown as general knowledge", best)
        return False
    return True


def _split_marker(reply: str) -> tuple[str, Optional[str]]:
    """
    Removes the marker line -- at the end of the reply, or at the start;
    returns (reply, 'DOCUMENTS' | 'GENERAL' | None).
    """
    match = _MARKER_END_RE.search(reply)
    if match:
        return reply[:match.start()], match.group(1).upper()
    match = _MARKER_START_RE.match(reply)
    if match:
        return reply[match.end():], match.group(1).upper()
    return reply, None


def _build_context_block(chunks: list[retrieval.RetrievedChunk]) -> str:
    return "\n\n".join(f"[Source: {c.filename}]\n{c.chunk_text}" for c in chunks)


# ---------------------------------------------------------------------------
# The chat model: Qwen on the Document AI Assist server
# ---------------------------------------------------------------------------

# Some Qwen setups put the model's thinking in the answer text itself
_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.IGNORECASE | re.DOTALL)


def _ask_model(system_prompt: str, messages: list[dict]) -> str:
    """
    The reply text for `messages` (the conversation so far, ending with the
    new question), from QWEN_MODEL on the Document AI Assist server (its OpenAI-style
    /chat/completions). The same system prompt goes first as a "system"
    message. Thinking is off unless QWEN_CHAT_THINKING=true; when on, the
    server returns it separately (reasoning_content), and it's never shown.
    Raises HTTPException 503 -- before anything is saved -- when the server
    can't answer.
    """
    from app.services import qwen_server

    model = (settings.QWEN_MODEL or "").strip()
    if not model:
        raise HTTPException(
            status_code=503,
            detail="The assistant can't answer right now -- QWEN_MODEL is empty in .env.",
        )
    body = {
        "model": model,
        "max_tokens": settings.QWEN_CHAT_MAX_TOKENS,
        "messages": [{"role": "system", "content": system_prompt}, *messages],
        "chat_template_kwargs": {"enable_thinking": bool(settings.QWEN_CHAT_THINKING)},
    }
    started = time.perf_counter()
    try:
        answer = qwen_server.post("/chat/completions", body, model_setting="QWEN_MODEL")
        choice = answer["choices"][0]
        text = choice["message"].get("content") or ""
    except qwen_server.QwenServerError as exc:
        logger.warning("Qwen chat failed: %s", exc)
        raise HTTPException(status_code=503, detail=f"The assistant can't answer right now -- {exc}")
    except (KeyError, IndexError, TypeError, AttributeError):
        logger.warning("Qwen chat: unexpected answer %r", str(answer)[:300])
        raise HTTPException(
            status_code=503,
            detail="The assistant can't answer right now -- the Document AI Assist server sent back an unexpected answer.",
        )
    text = _THINK_RE.sub("", text).strip()
    finish = choice.get("finish_reason")
    usage = answer.get("usage") or {}
    logger.info(
        "Qwen chat: %s prompt / %s answer tokens, %.1f s, finish=%s (model %s)",
        usage.get("prompt_tokens", "?"), usage.get("completion_tokens", "?"),
        time.perf_counter() - started, finish, model,
    )
    if finish == "length":
        logger.warning("Qwen chat answer was cut off at QWEN_CHAT_MAX_TOKENS=%d", settings.QWEN_CHAT_MAX_TOKENS)
    if not text:
        raise HTTPException(
            status_code=503,
            detail="The assistant's answer came back empty -- please try again"
            + (" (it ran out of room: raise QWEN_CHAT_MAX_TOKENS in .env)." if finish == "length" else "."),
        )
    return text


# Each person sees and uses only their own conversations. A conversation
# belongs to whoever started it (DarAI_Conversations.UserId); for a very old
# one with no DarAI_Conversations row, to whoever sent its first message.
# Someone else's conversation is answered with 404 "not found" -- not 403 --
# so the API doesn't even confirm it exists. (Role-based access, e.g. an
# admin who can see everyone's chats, is planned separately.)
_NOT_FOUND = "Conversation not found."


def _conversation_owner(db: Session, conversation_id: uuid.UUID) -> Optional[int]:
    """UserId of the conversation's owner, or None if the conversation doesn't exist."""
    row = db.query(Conversation.UserId).filter(Conversation.ConversationId == conversation_id).first()
    if row is not None:
        return row[0]
    first = (
        db.query(ChatMessage.UserId)
        .filter(ChatMessage.ConversationId == conversation_id)
        .order_by(asc(ChatMessage.CreatedAt), asc(ChatMessage.Id))
        .first()
    )
    return first[0] if first is not None else None


def _require_own_conversation(db: Session, conversation_id: uuid.UUID, user: User) -> None:
    """404 unless the conversation exists and belongs to `user`."""
    if _conversation_owner(db, conversation_id) != user.Id:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)


@router.post("/message", response_model=ChatMessageResponse)
def send_message(
    payload: ChatMessageRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conversation_id = payload.conversation_id or uuid.uuid4()
    if payload.conversation_id is not None:
        # Continuing a chat: only your own. An ID that hasn't been used yet
        # simply starts a new conversation.
        owner = _conversation_owner(db, conversation_id)
        if owner is not None and owner != user.Id:
            raise HTTPException(status_code=404, detail=_NOT_FOUND)

    try:
        matches = retrieval.search(db, payload.message)
    except EmbeddingServiceError as exc:
        # The document search itself failed (e.g. the Document AI Assist server unreachable):
        # say so, rather than quietly answering from general knowledge.
        logger.warning("conversation=%s document search unavailable: %s", conversation_id, exc)
        raise HTTPException(
            status_code=503,
            detail=f"Document search is temporarily unavailable -- {exc}",
        )
    used_documents = len(matches) > 0
    sources = sorted({m.filename for m in matches}) if used_documents else []

    # min(), not matches[0]: with the reranker on, matches are in reranker order.
    best_distance = min((m.distance for m in matches), default=None)
    best_rerank = matches[0].rerank_score if matches else None
    logger.info(
        "conversation=%s route=%s best_distance=%s max_distance=%.2f matched_chunks=%d rerank_score=%s",
        conversation_id,
        "knowledge_base" if used_documents else "general",
        f"{best_distance:.3f}" if best_distance is not None else "n/a",
        settings.MAX_COSINE_DISTANCE,
        len(matches),
        f"{best_rerank:.3f}" if best_rerank is not None else "n/a",
    )

    now = _now_line()
    system_prompt = (
        _KB_SYSTEM_PROMPT_TEMPLATE.format(context=_build_context_block(matches), now=now)
        if used_documents
        else _GENERAL_SYSTEM_PROMPT_TEMPLATE.format(now=now)
    )

    # Recent history for this conversation gives the model continuity
    # (spec §3.5). The conversation was checked above to be the caller's own.
    history = (
        db.query(ChatMessage)
        .filter(ChatMessage.ConversationId == conversation_id)
        .order_by(asc(ChatMessage.CreatedAt))
        .all()
    )

    messages = [{"role": m.Role, "content": m.Message} for m in history]
    messages.append({"role": "user", "content": payload.message})

    reply_text = _ask_model(system_prompt, messages)
    if used_documents:
        reply_text, marker = _split_marker(reply_text)
        # A reply that is only the marker line is asked again rather than an
        # empty answer being saved.
        for _ in range(_EMPTY_REPLY_RETRIES):
            if reply_text.strip():
                break
            logger.warning("conversation=%s reply was only the marker %s -- asking again", conversation_id, marker)
            reply_text, marker = _split_marker(_ask_model(system_prompt, messages))
        if marker is None:
            logger.info("conversation=%s reply had no marker -- kept as a documents answer", conversation_id)
        if not reply_text.strip():
            raise HTTPException(
                status_code=503,
                detail="The assistant's answer came back empty -- please try again.",
            )
        if marker != "GENERAL" and not _answer_uses_passages(reply_text, matches):
            marker = "GENERAL"
        if marker == "GENERAL":
            # The passages didn't answer it: shown and stored as a general-
            # knowledge answer, without document sources
            used_documents = False
            sources = []
            logger.info("conversation=%s route=general_fallback (passages didn't answer it)", conversation_id)

    # The citation is appended deterministically from the chunks actually
    # retrieved -- never left to the model to cite correctly on its own --
    # and only into what's *persisted*, so the raw DB record stays
    # self-describing (spec §3.4: "with a 'Source: filename' citation")
    # even read outside the app. The live response keeps `reply` clean and
    # returns `sources` separately so the frontend can badge it instead.
    stored_text = reply_text
    if used_documents:
        stored_text = f"{reply_text}\n\nSource: {', '.join(sources)}"

    db.add(
        ChatMessage(
            UserId=user.Id,
            ConversationId=conversation_id,
            Role="user",
            Message=payload.message,
            UsedDocuments=False,
        )
    )
    db.add(
        ChatMessage(
            UserId=user.Id,
            ConversationId=conversation_id,
            Role="assistant",
            Message=stored_text,
            UsedDocuments=used_documents,
        )
    )

    # Sidebar conversation-list bookkeeping only -- doesn't touch anything
    # above this point (retrieval, routing, the chat model call, or what gets
    # persisted as chat history). Get-or-create rather than branching on
    # "payload.conversation_id was None", so a conversation started before
    # DarAI_Conversations existed (see 002_add_conversations_table.sql's
    # backfill) still gets picked up correctly on its next message instead
    # of erroring or silently staying untitled.
    conversation_row = (
        db.query(Conversation).filter(Conversation.ConversationId == conversation_id).one_or_none()
    )
    if conversation_row is None:
        db.add(
            Conversation(
                ConversationId=conversation_id,
                UserId=user.Id,
                Title=_make_title(payload.message),
                LastMessageAt=func.sysutcdatetime(),
            )
        )
    else:
        conversation_row.LastMessageAt = func.sysutcdatetime()

    db.commit()

    return ChatMessageResponse(
        conversation_id=conversation_id,
        reply=reply_text,
        used_documents=used_documents,
        sources=sources,
    )


@router.get("/history/{conversation_id}", response_model=list[ChatHistoryItem])
def get_history(
    conversation_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Only the signed-in user's own conversations can be opened.
    _require_own_conversation(db, conversation_id, user)
    rows = (
        db.query(ChatMessage)
        .filter(ChatMessage.ConversationId == conversation_id)
        .order_by(asc(ChatMessage.CreatedAt))
        .all()
    )
    return [
        ChatHistoryItem(
            role=r.Role,
            message=r.Message,
            used_documents=r.UsedDocuments,
            created_at=r.CreatedAt,
        )
        for r in rows
    ]


@router.get("/conversations", response_model=list[ConversationListItem])
def list_conversations(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Backs the Angular sidebar's conversation list: only the signed-in
    user's own conversations, most recent first.
    """
    rows = (
        db.query(Conversation)
        .filter(Conversation.UserId == user.Id)
        .order_by(desc(Conversation.LastMessageAt))
        .all()
    )
    return [
        ConversationListItem(id=r.ConversationId, title=r.Title, last_message_at=r.LastMessageAt)
        for r in rows
    ]


@router.patch("/conversations/{conversation_id}", response_model=ConversationListItem)
def rename_conversation(
    conversation_id: uuid.UUID,
    payload: ConversationRenameRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Own conversations only -- someone else's is "not found"
    row = (
        db.query(Conversation)
        .filter(Conversation.ConversationId == conversation_id, Conversation.UserId == user.Id)
        .one_or_none()
    )
    if row is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)

    title = payload.title.strip()
    if not title:
        raise HTTPException(status_code=422, detail="Title cannot be empty.")

    row.Title = title[:200]
    db.commit()
    db.refresh(row)
    return ConversationListItem(id=row.ConversationId, title=row.Title, last_message_at=row.LastMessageAt)


@router.delete("/conversations/{conversation_id}", response_model=ConversationDeleteResponse)
def delete_conversation(
    conversation_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Permanently removes the conversation and every message in it (matches
    the sidebar's "will be permanently removed" delete-confirmation copy).
    Only the signed-in user's own conversation -- someone else's is "not
    found" and nothing is deleted.
    """
    row = (
        db.query(Conversation)
        .filter(Conversation.ConversationId == conversation_id, Conversation.UserId == user.Id)
        .one_or_none()
    )
    if row is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)

    messages_deleted = (
        db.query(ChatMessage)
        .filter(ChatMessage.ConversationId == conversation_id)
        .delete(synchronize_session=False)
    )
    db.delete(row)
    db.commit()
    return ConversationDeleteResponse(conversation_id=conversation_id, messages_deleted=messages_deleted)


@router.delete("/conversations", response_model=ClearMyConversationsResponse)
def clear_my_conversations(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Backs the sidebar's "Clear All" -- deliberately scoped to the caller's
    OWN conversations only (Conversation.UserId, i.e. whoever's first
    message created each one), like every endpoint above. Clearing other
    accounts' history is Data Management's typed-confirmation "clear chat
    history" flow.
    """
    conversation_ids = [
        row.ConversationId
        for row in db.query(Conversation.ConversationId).filter(Conversation.UserId == user.Id).all()
    ]

    messages_deleted = 0
    if conversation_ids:
        messages_deleted = (
            db.query(ChatMessage)
            .filter(ChatMessage.ConversationId.in_(conversation_ids))
            .delete(synchronize_session=False)
        )
        db.query(Conversation).filter(Conversation.UserId == user.Id).delete(synchronize_session=False)

    db.commit()
    return ClearMyConversationsResponse(
        conversations_deleted=len(conversation_ids),
        messages_deleted=messages_deleted,
    )


@router.get("/debug-retrieval", response_model=DebugRetrievalResponse)
def debug_retrieval(
    q: str = Query(..., description="Test query to run through the retrieval search"),
    max_distance: Optional[float] = Query(
        None,
        description=(
            "Override MAX_COSINE_DISTANCE for this call only -- doesn't touch the "
            "configured value or live chat routing. This is a DISTANCE (lower is "
            "better: 0 = identical, 2 = completely opposite), the inverse of the old "
            "similarity score this param used to be named `threshold` for. "
            "retrieval.search() sorts matches ascending and stops after the first one "
            "above the cutoff, so the *real* configured value can never show you what "
            "an above-cutoff distance actually is. Pass 2 here (the maximum possible "
            "cosine distance) to see every chunk's true raw distance -- this is the "
            "only way to see the actual gap between a genuine match and background "
            "noise when recalibrating MAX_COSINE_DISTANCE after an embedding model "
            "change."
        ),
    ),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Runs the same embed + vector-distance search used to route live chat
    messages, without asking the chat model -- for tuning MAX_COSINE_DISTANCE /
    TOP_K_CHUNKS against your real documents.
    With RERANK_MODEL set, the reranker on the Document AI Assist server runs too
    and each match shows its rerank_score, in reranker order.
    """
    effective_max_distance = (
        settings.MAX_COSINE_DISTANCE if max_distance is None else max_distance
    )
    try:
        matches = retrieval.search(db, q, max_distance=effective_max_distance)
    except EmbeddingServiceError as exc:
        raise HTTPException(status_code=503, detail=f"Document search is unavailable -- {exc}")
    return DebugRetrievalResponse(
        query=q,
        max_distance=effective_max_distance,
        rerank_model=settings.RERANK_MODEL.strip() or None,
        matches=[
            DebugRetrievalChunk(
                filename=m.filename,
                distance=m.distance,
                chunk_text=m.chunk_text,
                rerank_score=m.rerank_score,
            )
            for m in matches
        ],
    )
