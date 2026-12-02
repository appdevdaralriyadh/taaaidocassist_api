"""
Reads scanned / image-only PDF pages ("OCR") with Qwen on the company's own
AI server (NVIDIA DGX Spark, QWEN_BASE_URL, QWEN_MODEL). Nothing leaves the
company network.

pypdf (app/services/parsing.py) can only read text that is stored in a PDF.
A scanned document or an exported newsletter that is one picture per page
has none, so those files used to be skipped. With OCR_ENABLED=true in .env,
parsing.py sends just the pages that have (almost) no text here; Qwen reads
the page images and types out what is on them -- Arabic and English by
default (OCR_ENGLISH_ONLY=true = English only), tables as Markdown tables,
a one-line [description] for photos and charts.
Pages that already have text are used as they are and never sent.

  * Qwen can't read PDFs, so each page is turned into an image here
    (pypdfium2, OCR_RENDER_DPI, longest side at most 2000 px) and read on
    its own, OCR_QWEN_PARALLEL pages at the same time (about 20 s per page
    with 3 at once).
  * Files with more than OCR_MAX_PAGES pages to read are not sent (time cap).
  * If the AI server can't be reached, OcrUnavailableError is raised: the
    file is shown as Failed (not Skipped), so the next sync tries it again.
    One page that can't be read fails the whole file.
  * Each page is logged ("Qwen OCR: ... page N ...").
"""

import base64
import io
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from fastapi import HTTPException, status

from app.config import settings

logger = logging.getLogger("darai.ocr")

# Who reads the pages, for messages shown to people
READER = "the Document AI Assist server"

# Longest side of a page image (a large drawing at OCR_RENDER_DPI would
# otherwise be huge)
_MAX_IMAGE_SIDE = 2000

_PAGE_MARKER = re.compile(r"^[ \t]*=+[ \t]*PAGE[ \t]+(\d+)[ \t]*=+[ \t]*$", re.IGNORECASE | re.MULTILINE)
# Some Qwen setups put the model's thinking in the answer text itself
_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.IGNORECASE | re.DOTALL)

_PROMPT = """The attached image is {n} scanned or image-only page from a company document. Your transcription will be indexed so people can search the document.

{scope} Do not translate, summarise, correct or add anything.
- Keep the reading order, headings and paragraphs.
- Write tables as Markdown tables.
- For a photo, chart, logo or diagram, write one short line in square brackets describing it, including any names, numbers or labels it shows, e.g. [Photo: employees at the 2024 safety award ceremony].
- Start each page with a line "=== PAGE k ===" (k = 1 to {n}, in order), also for a blank page.

Output only the transcription."""

_SCOPE_ALL = (
    "Transcribe ALL visible text on every page exactly as written, in its original language "
    "(Arabic stays Arabic, English stays English)."
)
_SCOPE_ENGLISH = (
    "Transcribe all visible ENGLISH text on every page exactly as written. Skip Arabic text "
    "entirely -- do not copy or translate it; if a page has no English text, leave it empty "
    "after its page line."
)


class OcrUnavailableError(RuntimeError):
    """The AI server couldn't be used right now -- the message is shown to people."""


def enabled() -> bool:
    return bool(settings.OCR_ENABLED)


def skip_marker() -> str:
    """
    Part of the "remember this file was unreadable" record kept per cloud
    file (app/services/cloud_sync.py unreadable_map). It changes when OCR is
    switched on or OCR_MAX_PAGES changes, so files skipped under the old
    setting are downloaded and tried again on the next sync.
    """
    if not enabled():
        return ""
    return f"ocr{settings.OCR_MAX_PAGES}{'en' if settings.OCR_ENGLISH_ONLY else ''}:"


# ---------------------------------------------------------------------------
# Called from app/services/parsing.py
# ---------------------------------------------------------------------------


def fill_image_pages(filename: str, content: bytes, pages: list[str]) -> list[str]:
    """
    `pages` is the text pypdf found on each page. Pages with fewer than
    OCR_MIN_CHARS_PER_PAGE characters are read with Qwen and replaced by
    what it found (when that's longer). Returns the new list of page
    texts. Raises HTTPException 503 when the AI server can't be reached,
    and 422 ("No extractable text found ...") when a file with no text at
    all has more pages to read than OCR_MAX_PAGES.
    """
    threshold = max(0, settings.OCR_MIN_CHARS_PER_PAGE)
    to_read = [i for i, text in enumerate(pages) if len(text.strip()) < max(threshold, 1)]
    if not to_read:
        return pages

    limit = settings.OCR_MAX_PAGES
    if len(to_read) > limit:
        if not any(text.strip() for text in pages):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"No extractable text found in '{filename}' -- it has {len(to_read)} scanned "
                    f"pages, more than the {limit} that are read with {READER} (OCR_MAX_PAGES)."
                ),
            )
        logger.warning(
            "%s: %d pages without text, more than OCR_MAX_PAGES=%d -- only its typed text is used",
            filename, len(to_read), limit,
        )
        return pages

    started = time.perf_counter()
    try:
        found = read_pages(content, to_read, filename)
    except OcrUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"Couldn't read the scanned pages of '{filename}' with {READER} right now -- {exc} "
                "A sync tries it again next time; an upload can simply be repeated."
            ),
        ) from exc

    result = list(pages)
    replaced = 0
    for index, text in found.items():
        if len(text.strip()) > len(result[index].strip()):
            result[index] = text
            replaced += 1
    logger.info(
        "%s: read %d of %d page(s) with Qwen, text found on %d, %.1f s",
        filename, len(to_read), len(pages), replaced, time.perf_counter() - started,
    )
    return result


def read_pages(content: bytes, page_indexes: list[int], filename: str = "") -> dict[int, str]:
    """{page index: text read on it} for the given 0-based pages of the PDF."""
    images = _render_pages(content, page_indexes, filename)
    found: dict[int, str] = {}
    if not images:
        return found
    workers = max(1, min(settings.OCR_QWEN_PARALLEL, len(images)))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="qwen-ocr") as pool:
        futures = {pool.submit(_ask_qwen, image, index, filename): index for index, image in images}
        try:
            for future in as_completed(futures):
                found[futures[future]] = future.result()
        except BaseException:
            for future in futures:
                future.cancel()  # pages not started yet aren't sent
            raise
    return found


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _render_pages(content: bytes, page_indexes: list[int], filename: str) -> list[tuple[int, bytes]]:
    """[(page index, JPEG image)] -- pages that can't be rendered are logged and left out."""
    import pypdfium2 as pdfium

    images: list[tuple[int, bytes]] = []
    document = pdfium.PdfDocument(content)
    try:
        for index in page_indexes:
            try:
                page = document[index]
                width, height = page.get_size()  # points (1/72 inch)
                scale = min(max(72, settings.OCR_RENDER_DPI) / 72, _MAX_IMAGE_SIDE / max(width, height, 1))
                image = page.render(scale=scale).to_pil().convert("RGB")
                page.close()
                buffer = io.BytesIO()
                image.save(buffer, "JPEG", quality=90)
                images.append((index, buffer.getvalue()))
            except Exception as exc:  # noqa: BLE001 -- a damaged page shouldn't stop the others
                logger.warning("%s: page %d couldn't be turned into an image -- left without text (%s)",
                               filename, index + 1, exc)
    finally:
        document.close()
    return images


def _ask_qwen(image: bytes, index: int, filename: str) -> str:
    """The text Qwen read on one page image (0-based `index`, for the log)."""
    from app.services import qwen_server

    model = (settings.QWEN_MODEL or "").strip()
    if not model:
        raise OcrUnavailableError("QWEN_MODEL is empty in .env.")
    body = {
        "model": model,
        "max_tokens": settings.OCR_MAX_OUTPUT_TOKENS,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")},
                    },
                    {"type": "text", "text": _prompt(1)},
                ],
            }
        ],
    }
    started = time.perf_counter()
    try:
        answer = qwen_server.post(
            "/chat/completions", body, model_setting="QWEN_MODEL", timeout=settings.OCR_TIMEOUT_SECONDS
        )
        choice = answer["choices"][0]
        text = choice["message"].get("content") or ""
    except qwen_server.QwenServerError as exc:
        logger.warning("Qwen OCR failed for %s page %d: %s", filename, index + 1, exc)
        raise OcrUnavailableError(str(exc)) from exc
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise OcrUnavailableError("the Document AI Assist server sent back an unexpected answer.") from exc
    usage = answer.get("usage") or {}
    logger.info(
        "Qwen OCR: %s page %d, %s input / %s output tokens, %.1f s (model %s)",
        filename, index + 1, usage.get("prompt_tokens", "?"), usage.get("completion_tokens", "?"),
        time.perf_counter() - started, model,
    )
    if choice.get("finish_reason") == "length":
        logger.warning("%s: page %d has more text than OCR_MAX_OUTPUT_TOKENS -- kept what was read",
                       filename, index + 1)
    return _split_pages(_THINK_RE.sub("", text), 1)[0]


def _prompt(count: int) -> str:
    scope = _SCOPE_ENGLISH if settings.OCR_ENGLISH_ONLY else _SCOPE_ALL
    return _PROMPT.format(n=count, scope=scope)


def _split_pages(text: str, count: int) -> list[str]:
    """Splits the answer on the "=== PAGE k ===" lines into `count` page texts."""
    parts = _PAGE_MARKER.split(text)
    if len(parts) < 3:
        # no page markers: keep the whole text (on the first page)
        return [text.strip()] + [""] * (count - 1)
    pages = [""] * count
    leading = parts[0].strip()
    for number, body in zip(parts[1::2], parts[2::2]):
        k = int(number) - 1
        if 0 <= k < count:
            pages[k] = (pages[k] + "\n\n" + body.strip()).strip()
        elif body.strip():
            pages[-1] = (pages[-1] + "\n\n" + body.strip()).strip()
    if leading:
        pages[0] = (leading + "\n\n" + pages[0]).strip()
    return pages
