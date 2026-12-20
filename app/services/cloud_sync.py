"""
OneDrive / Google Drive sync, on the same version rules as local uploads
(app/services/ingestion.py's ingest_local_upload) and with the same
history (app/services/doc_history.py).

Every cloud file is tracked by its own ID in the cloud (Document.ExternalId,
per Document.ConnectionId -- unique, see 003_document_versioning.sql), which
doesn't change when the file is renamed or moved. On each sync, for every
supported file in the folder:

  * Already synced, unchanged in the cloud (same change marker:
    OneDrive cTag / Google md5Checksum or version) -> "unchanged", without
    downloading it. Renamed or moved -> "renamed" (name/path updated; the
    Library name only follows if nobody renamed it in the Library).
  * Already synced, changed in the cloud -> "updated": a new version of the
    SAME document; the old content becomes a 'Previous version' in History.
  * Excluded in the Library -> "excluded": left alone (not updated) until
    it's included again.
  * New to this connection -> the upload rules:
      identical content already in the knowledge base -> not added again
        ("linked" when it was a local upload: that document now follows
        the cloud file -- the cloud copy takes over);
      a new version (same name / 80%+ same wording) of a local upload ->
        "updated": that document takes the new content and follows the
        cloud file from now on;
      an older edition of a stored document -> "older_version", not added;
      otherwise -> "added" ("review" when it looked like a version but
        didn't meet the rules -- both kept).
  * Files synced the old way (before cloud IDs were stored -- every sync
    added another copy) are linked to the document with the same path on
    the first sync; extra copies are set aside in the Deleted tab.

Then every document of this connection whose file is no longer in the
folder is removed ("removed"): permanently deleted on a manual Sync Now,
moved to the Library's Deleted tab on an automatic (scheduled) sync, so
nothing disappears for good without a person seeing it. Safety: if the
folder lists no files at all, nothing is removed (an empty listing is more
likely an access problem than a deliberate wipe).

Each file is committed on its own, so one bad file never undoes the rest,
and every sync is recorded as an IngestionJob (JobType 'sync') with one
IngestionJobItem per file.
"""

import hashlib
import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from fastapi import HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.models import Document, IngestionJob, IngestionJobItem, SourceConnection, User
from app.services import app_settings, doc_history, googledrive_source, ocr, onedrive_auth, onedrive_source
from app.services.doc_matching import doc_year, text_shingles
from app.services.embeddings import embed_texts
from app.services.ingestion import (
    _extract_chunks,
    _find_version_matches,
    _insert_chunks,
    _near_miss_note,
    _pct_range,
)

logger = logging.getLogger(__name__)

# Automatic sync choices (hours; 0 = off) -- stored per connection in
# ConfigJson "schedule_hours", so no database change is needed.
SCHEDULE_OPTIONS = (0, 1, 6, 12, 24)
AUTOMATIC_PREFIX = "Automatic sync -- "

SOURCE_LABELS = {"onedrive": "OneDrive", "googledrive": "Google Drive", "upload": "an upload"}

# FileResult.status -> IngestionJobItem.Outcome (kept in line with the
# upload outcomes, which the version matching reads back as known names)
_OUTCOMES = {
    "added": "new",
    "review": "possible_version",
    "updated": "updated",
    "linked": "linked",
    "renamed": "renamed",
    "unchanged": "unchanged",
    "duplicate": "unchanged",
    "excluded": "excluded",
    "older_version": "older_version",
    "removed": "permanently_deleted",
    "skipped": "skipped",
    "failed": "failed",
    "cancelled": "cancelled",
}


@dataclass
class FileResult:
    path: str
    # 'added' | 'updated' | 'renamed' | 'unchanged' | 'linked' | 'review' |
    # 'excluded' | 'duplicate' | 'older_version' | 'removed' | 'skipped' | 'failed'
    status: str
    detail: Optional[str] = None
    document_id: Optional[int] = None
    external_id: Optional[str] = None
    previous_version: Optional[int] = None
    new_version: Optional[int] = None
    chunk_count: Optional[int] = None
    outcome: Optional[str] = None  # overrides _OUTCOMES[status] for the job item
    # no text to read (scanned / image-only) -- skipped, and not downloaded
    # again until the file changes (see unreadable_map)
    unreadable: bool = False
    # Google has flagged the file as possibly harmful and won't let the app
    # download it -- skipped like `unreadable` (which is also set), with its
    # own message
    flagged: bool = False


def _parse_time(value: Optional[str]) -> Optional[datetime]:
    """'2026-10-05T10:00:00.123Z' -> naive UTC datetime (None if unparseable)."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def _file_name(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def _link(doc: Document, *, connection: SourceConnection, source_type: str, entry: dict) -> None:
    doc.SourceType = source_type
    doc.ConnectionId = connection.Id
    doc.ExternalId = entry["external_id"]
    doc.SourcePath = entry["path"]
    doc.SourceVersionTag = entry.get("version_tag")
    doc.SourceModifiedAt = _parse_time(entry.get("modified_at"))


@dataclass
class Prepared:
    """
    Work done ahead, outside the save lock, by a background worker
    (app/services/jobs.py): the downloaded file and -- when it will be
    stored -- its chunks and embeddings. Used only if the content still
    matches when the file is saved.
    """
    content: bytes
    content_hash: bytes
    chunks: Optional[list] = None
    vectors: Optional[list] = None


def _fetch(fetch_fn: Callable[[dict], bytes], entry: dict, prepared: Optional[Prepared] = None) -> bytes:
    if prepared is not None:
        return prepared.content
    content = fetch_fn(entry)
    if not content:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="empty file")
    return content


# ---------------------------------------------------------------------------
# Files already known to this connection
# ---------------------------------------------------------------------------


def _adopt_legacy(
    db: Session, *, connection: SourceConnection, source_type: str, entry: dict, user: User
) -> tuple[Optional[Document], int]:
    """
    A file synced before cloud IDs were stored: find its document(s) by
    path, link the most recent one, and set any extra copies aside in the
    Deleted tab. Returns (linked document or None, copies set aside).
    """
    candidates = (
        db.query(Document)
        .filter(
            Document.SourceType == source_type,
            Document.ExternalId.is_(None),
            Document.SourcePath == entry["path"],
            Document.Status.in_((doc_history.DOC_ACTIVE, doc_history.DOC_EXCLUDED)),
        )
        .order_by(Document.UpdatedAt.desc(), Document.UploadedAt.desc(), Document.Id.desc())
        .all()
    )
    if not candidates:
        return None, 0
    keep = candidates[0]
    _link(keep, connection=connection, source_type=source_type, entry=entry)
    # Unknown until compared once: forces a download + content check.
    keep.SourceVersionTag = None
    set_aside = 0
    for extra in candidates[1:]:
        if extra.Status == doc_history.DOC_ACTIVE:
            doc_history.soft_delete(
                db,
                extra,
                by_user_id=user.Id,
                reason="Duplicate copy of the same cloud file, added by an earlier sync.",
                merged_into_document_id=keep.Id,
            )
            set_aside += 1
    db.flush()
    return keep, set_aside


def _chunks_vectors(name: str, content: bytes, content_hash: bytes, prepared: Optional[Prepared]):
    if prepared is not None and prepared.chunks is not None and prepared.content_hash == content_hash:
        return prepared.chunks, prepared.vectors
    chunks = _extract_chunks(name, content)
    return chunks, embed_texts(chunks)


def _sync_known(
    db: Session,
    doc: Document,
    *,
    entry: dict,
    user: User,
    label: str,
    fetch_fn: Callable[[dict], bytes],
    set_aside: int,
    prepared: Optional[Prepared] = None,
) -> FileResult:
    path = entry["path"]
    name = _file_name(path)
    tag = entry.get("version_tag")
    modified = _parse_time(entry.get("modified_at"))
    notes = []
    if set_aside:
        notes.append(
            f"{set_aside} duplicate {'copy' if set_aside == 1 else 'copies'} from earlier syncs "
            "set aside in Deleted"
        )

    if doc.Status == doc_history.DOC_DELETED:
        return FileResult(
            path, "skipped", "Set aside in the Library's Deleted tab -- restore it to sync it again.",
            document_id=doc.Id,
        )

    renamed_from = None
    moved = False
    if doc.SourcePath != path:
        moved = True
        old_cloud_name = _file_name(doc.SourcePath) if doc.SourcePath else None
        # Follow the cloud name only if nobody renamed it in the Library.
        if old_cloud_name is None or doc.FileName == old_cloud_name:
            if doc.FileName != name:
                renamed_from = doc.FileName
                doc.FileName = name
        doc.SourcePath = path
        if renamed_from is None:
            notes.append("moved or renamed in the cloud")
    if renamed_from:
        notes.insert(0, f"renamed from '{renamed_from}'")

    def _detail() -> Optional[str]:
        return "; ".join(notes) if notes else None

    if doc.Status == doc_history.DOC_EXCLUDED:
        notes.append("excluded from the chat -- not updated")
        return FileResult(path, "excluded", _detail(), document_id=doc.Id)

    if tag and doc.SourceVersionTag == tag:
        if modified:
            doc.SourceModifiedAt = modified
        return FileResult(path, "renamed" if moved else "unchanged", _detail(), document_id=doc.Id)

    content = _fetch(fetch_fn, entry, prepared)
    content_hash = hashlib.sha256(content).digest()
    if content_hash == doc.ContentHash:
        doc.SourceVersionTag = tag
        doc.SourceModifiedAt = modified
        doc.FileSizeBytes = len(content)
        return FileResult(path, "renamed" if moved else "unchanged", _detail(), document_id=doc.Id)

    # Changed in the cloud: a new version of this same document.
    chunks, vectors = _chunks_vectors(name, content, content_hash, prepared)
    previous = doc.Version
    new = previous + 1
    doc_history.archive_current(
        db,
        doc,
        new_status=doc_history.PREVIOUS,
        by_user_id=user.Id,
        note=f"Replaced when the file changed in {label} (v{new}).",
    )
    doc.ContentHash = content_hash
    doc.FileSizeBytes = len(content)
    doc.Version = new
    doc.UpdatedAt = func.sysutcdatetime()
    doc.UpdatedBy = user.Id
    doc.SourceVersionTag = tag
    doc.SourceModifiedAt = modified
    db.flush()
    _insert_chunks(db, doc.Id, chunks, vectors)
    doc_history.record_new_latest(
        db, doc, chunk_count=len(chunks), how_added=f"Changed in {label}", by_user_id=user.Id
    )
    notes.insert(0, f"changed in {label}: v{previous} -> v{new}")
    return FileResult(
        path, "updated", _detail(), document_id=doc.Id,
        previous_version=previous, new_version=new, chunk_count=len(chunks),
    )


# ---------------------------------------------------------------------------
# Files new to this connection: the upload rules
# ---------------------------------------------------------------------------


def _sync_new(
    db: Session,
    *,
    entry: dict,
    connection: SourceConnection,
    source_type: str,
    user: User,
    label: str,
    cfg: dict,
    fetch_fn: Callable[[dict], bytes],
    prepared: Optional[Prepared] = None,
) -> FileResult:
    path = entry["path"]
    name = _file_name(path)
    content = _fetch(fetch_fn, entry, prepared)
    content_hash = hashlib.sha256(content).digest()

    identical = (
        db.query(Document)
        .filter(
            Document.ContentHash == content_hash,
            Document.Status.in_((doc_history.DOC_ACTIVE, doc_history.DOC_EXCLUDED)),
        )
        .order_by(Document.Id)
        .first()
    )
    if identical is not None:
        if (
            identical.SourceType == "upload"
            and identical.ExternalId is None
            and identical.Status == doc_history.DOC_ACTIVE
        ):
            old_name = identical.FileName
            _link(identical, connection=connection, source_type=source_type, entry=entry)
            identical.FileName = name
            identical.UpdatedAt = func.sysutcdatetime()
            identical.UpdatedBy = user.Id
            db.flush()
            return FileResult(
                path, "linked",
                f"Same content as the uploaded '{old_name}' -- that document now follows {label}.",
                document_id=identical.Id,
            )
        where = (
            "an excluded document"
            if identical.Status == doc_history.DOC_EXCLUDED
            else f"'{identical.FileName}' (from {SOURCE_LABELS.get(identical.SourceType, identical.SourceType)})"
        )
        return FileResult(
            path, "duplicate", f"Same content as {where} -- not added again.", document_id=identical.Id
        )

    chunks, vectors = _chunks_vectors(name, content, content_hash, prepared)
    new_text = " ".join(chunks)
    matches, near_miss = _find_version_matches(
        db,
        filename=name,
        new_shingles=text_shingles(new_text),
        new_word_count=len(new_text.split()),
        vectors=vectors,
        cfg=cfg,
    )

    if matches and cfg["BLOCK_OLDER_EDITIONS"]:
        file_year = doc_year(name, new_text)
        newest = None
        for m in matches:
            year = doc_year(m.document.FileName, m.text)
            if year is not None and (newest is None or year > newest[1]):
                newest = (m, year)
        if file_year is not None and newest is not None and newest[1] > file_year:
            return FileResult(
                path, "older_version",
                f"Older version of '{newest[0].document.FileName}' ({file_year} vs {newest[1]}) -- "
                "the newer one is already in the knowledge base, so this file wasn't added.",
                document_id=newest[0].document.Id,
            )

    if matches:
        # A new version of a local upload: the cloud copy takes over.
        target_match = matches[0]
        target = target_match.document
        never_merge = doc_history.excluded_ids(db, target.Id)
        extras = [m.document for m in matches[1:] if m.document.Id not in never_merge]
        previous = target.Version
        new = previous + 1
        old_name = target.FileName
        doc_history.archive_current(
            db,
            target,
            new_status=doc_history.PREVIOUS,
            by_user_id=user.Id,
            note=f"Replaced by '{name}' from {label} (v{new}).",
        )
        for extra in extras:
            doc_history.soft_delete(
                db,
                extra,
                by_user_id=user.Id,
                reason=f"Older copy of the same document -- merged into '{name}' from {label}.",
                merged_into_document_id=target.Id,
            )
        _link(target, connection=connection, source_type=source_type, entry=entry)
        target.FileName = name
        target.ContentHash = content_hash
        target.FileSizeBytes = len(content)
        target.Version = new
        target.UpdatedAt = func.sysutcdatetime()
        target.UpdatedBy = user.Id
        db.flush()
        _insert_chunks(db, target.Id, chunks, vectors)
        how = doc_history.HOW_ADDED[target_match.matched_by]
        doc_history.record_new_latest(
            db, target, chunk_count=len(chunks), how_added=f"{how} ({label})"[:50],
            by_user_id=user.Id, score=target_match.similarity,
        )
        if target_match.matched_by == "filename":
            why = "same file name"
        elif target_match.matched_by == "name_and_content":
            why = f"name matched, wording {round(target_match.similarity * 100)}% the same"
        else:
            why = (
                f"same content, {_pct_range(target_match.similarity, target_match.similarity_max)} "
                "match"
            )
        detail = (
            f"New version of the uploaded '{old_name}' ({why}): v{previous} -> v{new}; it now "
            f"follows {label}."
        )
        if extras:
            detail += " Older copies moved to Deleted: " + ", ".join(f"'{d.FileName}'" for d in extras) + "."
        return FileResult(
            path, "updated", detail, document_id=target.Id,
            previous_version=previous, new_version=new, chunk_count=len(chunks),
        )

    note = _near_miss_note(near_miss, cfg) if near_miss is not None else None
    document = Document(
        SourceType=source_type,
        FileName=name,
        UploadedBy=user.Id,
        ContentHash=content_hash,
        FileSizeBytes=len(content),
        Version=1,
        UpdatedBy=user.Id,
        Status=doc_history.DOC_ACTIVE,
    )
    _link(document, connection=connection, source_type=source_type, entry=entry)
    db.add(document)
    db.flush()
    _insert_chunks(db, document.Id, chunks, vectors)
    doc_history.record_new_latest(
        db, document, chunk_count=len(chunks), how_added=f"Added from {label}", by_user_id=user.Id
    )
    return FileResult(
        path, "review" if note else "added", note, document_id=document.Id,
        new_version=1, chunk_count=len(chunks),
    )


# ---------------------------------------------------------------------------
# One sync run
# ---------------------------------------------------------------------------


def result_json(res: FileResult) -> dict:
    """What the sync pages show for one file (IngestionJobItem.ResultJson)."""
    return {"status": res.status, "path": res.path, "detail": res.detail, "document_id": res.document_id}


def fill_item(item: IngestionJobItem, res: FileResult) -> None:
    """Records a file's result on its (existing) job item."""
    item.FileName = _file_name(res.path)[:255]
    item.SourcePath = res.path[:500]
    if res.external_id:
        item.ExternalId = res.external_id
    item.Step = "done"
    item.Outcome = res.outcome or _OUTCOMES[res.status]
    related = res.status in ("duplicate", "older_version")
    item.DocumentId = None if related else res.document_id
    item.RelatedDocumentId = res.document_id if related else None
    item.PreviousVersion = res.previous_version
    item.NewVersion = res.new_version
    item.ChunkCount = res.chunk_count
    item.Message = res.detail[:1000] if res.detail else None
    item.ResultJson = json.dumps(result_json(res))
    item.ProgressCurrent = None
    item.ProgressTotal = None
    item.UpdatedAt = func.sysutcdatetime()


def _add_item(db: Session, job_id: int, res: FileResult) -> None:
    item = IngestionJobItem(JobId=job_id, FileName=_file_name(res.path)[:255])
    fill_item(item, res)
    db.add(item)


def find_linked(db: Session, connection: SourceConnection, entry: dict) -> Optional[Document]:
    return (
        db.query(Document)
        .filter(
            Document.ConnectionId == connection.Id,
            Document.ExternalId == entry["external_id"],
            Document.Status != doc_history.DOC_PERMANENTLY_DELETED,
        )
        .first()
    )


def prepare_entry(
    db: Session,
    *,
    connection: SourceConnection,
    source_type: str,
    entry: dict,
    fetch_fn: Callable[[dict], bytes],
    on_step: Callable[..., None] = lambda *a, **k: None,
    embed_batch: Callable[[list, Callable[[int, int], None]], list] = None,
) -> Optional[Prepared]:
    """
    Read-only look-ahead, done outside the save lock: downloads the file
    and extracts + embeds it when it will (probably) be stored. Returns
    None when nothing needs downloading (unchanged / excluded / set aside).
    process_entry() re-checks everything under the lock.
    """
    name = _file_name(entry["path"])
    tag = entry.get("version_tag")
    doc = find_linked(db, connection, entry)
    if doc is None:
        doc = (
            db.query(Document)
            .filter(
                Document.SourceType == source_type,
                Document.ExternalId.is_(None),
                Document.SourcePath == entry["path"],
                Document.Status.in_((doc_history.DOC_ACTIVE, doc_history.DOC_EXCLUDED)),
            )
            .order_by(Document.UpdatedAt.desc(), Document.Id.desc())
            .first()
        )
        legacy = doc is not None
    else:
        legacy = False
    if doc is not None:
        if doc.Status != doc_history.DOC_ACTIVE:
            return None
        if tag and not legacy and doc.SourceVersionTag == tag:
            return None
    on_step("downloading")
    content = _fetch(fetch_fn, entry)
    content_hash = hashlib.sha256(content).digest()
    prepared = Prepared(content=content, content_hash=content_hash)
    if doc is not None and content_hash == doc.ContentHash:
        return prepared
    if doc is None:
        identical = (
            db.query(Document.Id)
            .filter(
                Document.ContentHash == content_hash,
                Document.Status.in_((doc_history.DOC_ACTIVE, doc_history.DOC_EXCLUDED)),
            )
            .first()
        )
        if identical is not None:
            return prepared
    on_step("extracting")
    chunks = _extract_chunks(name, content)
    prepared.chunks = chunks
    if embed_batch is not None:
        prepared.vectors = embed_batch(chunks, lambda done, total: on_step("embedding", done, total))
    else:
        on_step("embedding", 0, len(chunks))
        prepared.vectors = embed_texts(chunks)
    return prepared


def process_entry(
    db: Session,
    *,
    connection: SourceConnection,
    user: User,
    source_type: str,
    entry: dict,
    cfg: dict,
    fetch_fn: Callable[[dict], bytes],
    prepared: Optional[Prepared] = None,
) -> FileResult:
    """One cloud file (see module docstring). Does not commit."""
    label = SOURCE_LABELS.get(source_type, source_type)
    doc = find_linked(db, connection, entry)
    set_aside = 0
    if doc is None:
        doc, set_aside = _adopt_legacy(
            db, connection=connection, source_type=source_type, entry=entry, user=user
        )
    if doc is not None:
        res = _sync_known(
            db, doc, entry=entry, user=user, label=label, fetch_fn=fetch_fn,
            set_aside=set_aside, prepared=prepared,
        )
    else:
        res = _sync_new(
            db, entry=entry, connection=connection, source_type=source_type,
            user=user, label=label, cfg=cfg, fetch_fn=fetch_fn, prepared=prepared,
        )
    res.external_id = entry["external_id"]
    return res


UNREADABLE_DETAIL = (
    "No text to read -- it's a scanned or image-only file, so it can't be used in the chat. "
    "To include it, save it as a text PDF (e.g. Adobe Acrobat: Scan & OCR > Recognize text); "
    "the next sync picks up the new version."
)


UNREADABLE_DETAIL_OCR = (
    "No text found, even after reading its pages with {reader} -- it may be blank or contain "
    "only pictures, so it can't be used in the chat."
)


def unreadable_result(entry: dict, detail: Optional[str] = None) -> FileResult:
    if detail is None:
        detail = (
            UNREADABLE_DETAIL_OCR.format(reader=ocr.READER) if ocr.enabled() else UNREADABLE_DETAIL
        )
    return FileResult(
        entry["path"], "skipped", detail,
        external_id=entry.get("external_id"), outcome="unreadable", unreadable=True,
    )


def flagged_result(entry: dict) -> FileResult:
    return FileResult(
        entry["path"], "skipped", googledrive_source.FLAGGED_FILE_DETAIL,
        external_id=entry.get("external_id"), outcome="flagged", unreadable=True, flagged=True,
    )


def flagged_key(version_tag: str) -> str:
    """unreadable_map value for a file Google has flagged (tried again once it changes)."""
    return f"flagged:{version_tag}"


def _is_no_text(exc: Exception) -> bool:
    return isinstance(exc, HTTPException) and "No extractable text found" in str(exc.detail)


def unreadable_key(version_tag: str) -> str:
    """
    What unreadable_map stores per file: its version tag, plus a marker for
    the OCR setting (see ocr.skip_marker) -- so switching OCR on, or raising
    OCR_MAX_PAGES, makes the next sync try those files again.
    """
    return f"{ocr.skip_marker()}{version_tag}"


def unreadable_map(connection: SourceConnection) -> dict:
    """{cloud file ID: version tag} of files skipped as unreadable on earlier syncs."""
    try:
        return dict(json.loads(connection.ConfigJson or "{}").get("unreadable") or {})
    except (ValueError, TypeError):
        return {}


def set_unreadable_map(connection: SourceConnection, mapping: dict) -> None:
    """Saves it in ConfigJson (no database change needed). Does not commit."""
    config = json.loads(connection.ConfigJson or "{}")
    if mapping:
        config["unreadable"] = mapping
    else:
        config.pop("unreadable", None)
    connection.ConfigJson = json.dumps(config)


def failure_result(entry: dict, exc: Exception) -> FileResult:
    if isinstance(exc, googledrive_source.GoogleDriveFlaggedFile):
        # Not something the app or a re-share can fix: Skipped, so the
        # folder doesn't stay "partial" because of it.
        return flagged_result(entry)
    if _is_no_text(exc):
        # Not an error with the sync: the file has no text (scanned / image
        # only). Shown as Skipped, so the folder doesn't turn "partial".
        # Too many scanned pages for OCR_MAX_PAGES: say so instead.
        detail = str(exc.detail)
        return unreadable_result(entry, detail if "OCR_MAX_PAGES" in detail else None)
    detail = exc.detail if isinstance(exc, HTTPException) else (str(exc)[:300] or exc.__class__.__name__)
    if not isinstance(exc, HTTPException):
        logger.exception("Sync of %s failed", entry.get("path"))
    return FileResult(entry["path"], "failed", str(detail), external_id=entry.get("external_id"))


def remove_missing(
    db: Session,
    *,
    connection: SourceConnection,
    user: User,
    source_type: str,
    listed: set,
    on_result: Callable[[FileResult], None],
    soft: bool = False,
) -> list[FileResult]:
    """
    Removes this connection's documents whose file is no longer in the
    folder (committing each): permanently, or -- soft=True, automatic
    syncs -- by moving them to the Deleted tab (restorable until the
    retention period ends). Safety: nothing is removed when the folder
    listed no files at all.
    """
    label = SOURCE_LABELS.get(source_type, source_type)
    gone = (
        db.query(Document)
        .filter(
            Document.ConnectionId == connection.Id,
            Document.ExternalId.isnot(None),
            Document.Status.in_((doc_history.DOC_ACTIVE, doc_history.DOC_EXCLUDED)),
        )
        .all()
    )
    gone = [d for d in gone if d.ExternalId not in listed]
    results = []
    if gone and not listed:
        results.append(
            FileResult(
                "(whole folder)", "skipped",
                f"The {label} folder listed no files, so nothing was removed -- check that the "
                "folder still exists and is shared with you.",
            )
        )
        return results
    for doc in gone:
        path = doc.SourcePath or doc.FileName
        try:
            if soft:
                was_excluded = doc.Status == doc_history.DOC_EXCLUDED
                version = doc_history.soft_delete(
                    db, doc, by_user_id=user.Id, allow_excluded=True,
                    reason=f"Removed from the {label} folder (automatic sync).",
                )
                res = FileResult(
                    path, "removed",
                    f"No longer in the {label} folder -- moved to the Library's Deleted tab "
                    "(restore it there if this was a mistake).",
                    document_id=doc.Id,
                    chunk_count=None if was_excluded else version.ChunkCount,
                    outcome="moved_to_deleted",
                )
            else:
                chunks = doc_history.purge_document(
                    db, doc, by_user_id=user.Id, reason=f"Removed from the {label} folder."
                )
                res = FileResult(
                    path, "removed", f"No longer in the {label} folder -- permanently deleted.",
                    document_id=doc.Id, chunk_count=chunks,
                )
            on_result(res)
            db.commit()
        except Exception as exc:  # noqa: BLE001
            db.rollback()
            res = FileResult(path, "failed", f"Couldn't remove: {str(exc)[:200]}")
        results.append(res)
    return results


def finish_sync_job(
    db: Session,
    *,
    job: IngestionJob,
    connection: SourceConnection,
    results: list[FileResult],
    cancelled: bool = False,
    automatic: bool = False,
) -> None:
    """Totals, final status and the connection's last-sync fields. Commits."""
    label = SOURCE_LABELS.get(connection.SourceType, connection.SourceType)
    counts = summarize(results)
    job.ProcessedItems = len(results)
    job.AddedCount = counts["added"] + counts["review"]
    job.UpdatedCount = counts["updated"] + counts["linked"] + counts["renamed"]
    job.UnchangedCount = counts["unchanged"] + counts["duplicate"] + counts["excluded"]
    job.RemovedCount = counts["removed"]
    job.SkippedCount = counts["skipped"] + counts["older_version"] + counts["cancelled"]
    job.FailedCount = counts["failed"]
    ok = len(results) - counts["failed"]
    if cancelled:
        job.Status = "cancelled"
    else:
        job.Status = "failed" if counts["failed"] and not ok else ("partial" if counts["failed"] else "completed")
    job.Message = (
        (AUTOMATIC_PREFIX if automatic else "")
        + ("Cancelled. " if cancelled else "")
        + f"Synced {label} '{connection.DisplayLabel}': "
        + ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in counts.items() if n)
    )[:1000]
    job.FinishedAt = func.sysutcdatetime()

    connection.LastSyncedAt = datetime.utcnow()
    if counts["failed"] and not ok:
        connection.LastSyncStatus = "error"
        connection.LastSyncError = f"All {counts['failed']} file(s) failed -- see sync details."
    elif counts["failed"]:
        connection.LastSyncStatus = "partial"
        connection.LastSyncError = f"{counts['failed']} file(s) failed -- see sync details."
    elif cancelled:
        connection.LastSyncStatus = "partial"
        connection.LastSyncError = "The last sync was cancelled before it finished."
    else:
        connection.LastSyncStatus = "success"
        connection.LastSyncError = None
    db.commit()


def run_sync(
    db: Session,
    *,
    connection: SourceConnection,
    user: User,
    source_type: str,
    target_files: list[dict],
    skipped: list[tuple],
    fetch_fn: Callable[[dict], bytes],
) -> list[FileResult]:
    """
    Syncs one connection in the calling thread (see module docstring);
    commits as it goes. The background version (app/services/jobs.py)
    uses the same pieces with live progress.
    """
    cfg = app_settings.get_effective(db)
    job = IngestionJob(
        JobType="sync",
        ConnectionId=connection.Id,
        Status="running",
        TotalItems=len(target_files) + len(skipped),
        StartedBy=user.Id,
        StartedAt=func.sysutcdatetime(),
    )
    db.add(job)
    db.flush()
    job_id = job.Id
    db.commit()

    results: list[FileResult] = []
    for path, reason, external_id in skipped:
        res = FileResult(path, "skipped", reason, external_id=external_id)
        results.append(res)
        _add_item(db, job_id, res)
    db.commit()

    for entry in target_files:
        try:
            res = process_entry(
                db, connection=connection, user=user, source_type=source_type,
                entry=entry, cfg=cfg, fetch_fn=fetch_fn,
            )
            _add_item(db, job_id, res)
            db.commit()
        except Exception as exc:  # noqa: BLE001 -- one bad file must never abort the batch
            db.rollback()
            res = failure_result(entry, exc)
            try:
                _add_item(db, job_id, res)
                db.commit()
            except Exception:  # noqa: BLE001
                db.rollback()
        results.append(res)

    listed = {e["external_id"] for e in target_files} | {s[2] for s in skipped if s[2]}
    results.extend(
        remove_missing(
            db, connection=connection, user=user, source_type=source_type, listed=listed,
            on_result=lambda r: _add_item(db, job_id, r),
        )
    )
    finish_sync_job(db, job=db.get(IngestionJob, job_id), connection=connection, results=results)
    return results


# ---------------------------------------------------------------------------
# Reaching the cloud folder, and automatic syncs
# ---------------------------------------------------------------------------


class SourceAccessError(ValueError):
    """The connection can't be reached the way it was asked (e.g. no sign-in token)."""


def google_auth_mode() -> str:
    return "service_account" if googledrive_source.service_account_configured() else "browser"


def auth_mode(connection: SourceConnection) -> str:
    return google_auth_mode() if connection.SourceType == "googledrive" else "microsoft"


def schedule_allowed(connection: SourceConnection) -> bool:
    """
    Whether this folder can have an automatic-sync setting at all: Google
    Drive with the service account, or OneDrive with a stored permission
    (onedrive_auth) -- even while that one is waiting for Reconnect.
    """
    if connection.SourceType == "googledrive":
        return google_auth_mode() == "service_account"
    if connection.SourceType == "onedrive":
        return onedrive_auth.available() and onedrive_auth.has_permission(connection)
    return False


def can_run_unattended(connection: SourceConnection) -> bool:
    """True when the app can sync this folder right now with nobody signed in."""
    if connection.SourceType == "onedrive":
        return schedule_allowed(connection) and not onedrive_auth.needs_reconnect(connection)
    return schedule_allowed(connection)


def source_functions(connection: SourceConnection, access_token: Optional[str] = None):
    """
    (list_fn, fetch_fn) for one connection. Google Drive with a service
    account needs no token (a fresh one is fetched for every request);
    otherwise `access_token` -- the person's browser sign-in -- is required.
    """
    config = json.loads(connection.ConfigJson)
    if connection.SourceType == "googledrive":
        if can_run_unattended(connection):
            token = googledrive_source.service_account_token
        elif access_token:
            token = access_token
        else:
            raise SourceAccessError(
                "Your Google sign-in for this folder is missing -- click Sync Now again and "
                "sign in when asked."
            )

        def list_fn(on_progress=None):
            return googledrive_source.list_target_files(
                token, config["folder_id"], config["path"], on_progress=on_progress
            )

        def fetch_fn(entry: dict) -> bytes:
            return googledrive_source.fetch_file_content(token, entry)

        return list_fn, fetch_fn
    if connection.SourceType == "onedrive":
        if access_token:
            token = access_token  # the person's browser sign-in (Sync Now)
        elif can_run_unattended(connection):
            token = onedrive_auth.token_provider(connection.Id)  # automatic sync
        elif onedrive_auth.needs_reconnect(connection):
            raise SourceAccessError(
                onedrive_auth.reconnect_reason(connection)
                or "This folder's automatic sync needs Reconnect on the OneDrive page."
            )
        else:
            raise SourceAccessError(
                "Your sign-in for this folder is missing -- click Sync Now again and sign in "
                "when asked."
            )

        def list_fn(on_progress=None):
            return onedrive_source.list_target_files(
                token, config["drive_id"], config["item_id"], config["path"],
                on_progress=on_progress,
            )

        def fetch_fn(entry: dict) -> bytes:
            return onedrive_source.fetch_file_content(
                token, config["drive_id"], entry["item_id"]
            )

        return list_fn, fetch_fn
    raise SourceAccessError(f"Unknown source type '{connection.SourceType}'.")


# Held while checking that a folder isn't connected yet and saving the new
# connection, so two Connect clicks at the same moment can't both get in.
CONNECT_LOCK = threading.Lock()


def folder_key(source_type: str, config: dict) -> Optional[tuple]:
    """
    What identifies the cloud folder itself, whatever link was used to
    connect it: OneDrive / SharePoint drive ID + folder ID (compared in
    lower case -- Microsoft doesn't always return them in the same case),
    Google Drive folder ID (case-sensitive).
    """
    if source_type == "onedrive":
        drive_id, item_id = config.get("drive_id"), config.get("item_id")
        if drive_id and item_id:
            return ("onedrive", str(drive_id).strip().lower(), str(item_id).strip().lower())
    elif source_type == "googledrive":
        folder_id = config.get("folder_id")
        if folder_id:
            return ("googledrive", str(folder_id).strip())
    return None


def connections_of_folder(
    db: Session, source_type: str, config: dict, exclude_id: Optional[int] = None
) -> list:
    """Every connection (anyone's) to the same cloud folder, oldest first."""
    key = folder_key(source_type, config)
    if key is None:
        return []
    found = []
    rows = (
        db.query(SourceConnection)
        .filter(SourceConnection.SourceType == source_type)
        .order_by(SourceConnection.Id)
        .all()
    )
    for other in rows:
        if other.Id == exclude_id:
            continue
        try:
            other_config = json.loads(other.ConfigJson)
        except (ValueError, TypeError):
            continue
        if folder_key(other.SourceType, other_config) == key:
            found.append(other)
    return found


def ensure_folder_not_connected(db: Session, source_type: str, config: dict) -> None:
    """409 when this cloud folder is already connected (by anyone)."""
    same = connections_of_folder(db, source_type, config)
    if not same:
        return
    existing = same[0]
    creator = db.get(User, existing.CreatedBy)
    by = f" by {creator.DisplayName}" if creator and creator.DisplayName else ""
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=(
            f"This folder is already connected as \"{existing.DisplayLabel}\" (added{by}). "
            "Use Sync Now on it instead of connecting it again."
        ),
    )


def schedule_hours(connection: SourceConnection) -> int:
    """The connection's automatic-sync interval in hours (0 = off, or not possible)."""
    if not schedule_allowed(connection):
        return 0
    try:
        hours = int(json.loads(connection.ConfigJson).get("schedule_hours") or 0)
    except (ValueError, TypeError):
        return 0
    return hours if hours in SCHEDULE_OPTIONS else 0


def set_schedule_hours(connection: SourceConnection, hours: int) -> None:
    """Saves the interval in ConfigJson. Does not commit."""
    config = json.loads(connection.ConfigJson)
    if hours:
        config["schedule_hours"] = hours
    else:
        config.pop("schedule_hours", None)
    connection.ConfigJson = json.dumps(config)


# Sync runs that count as "the folder's first sync has finished": it ran to
# the end, even if some files failed ('partial'). Cancelled, interrupted
# (API restart) and failed runs don't count.
FINISHED_SYNC_STATUSES = ("completed", "partial")


def first_sync_done(db: Session, connection: SourceConnection) -> bool:
    """Whether this folder has had at least one sync that ran to the end."""
    if connection.LastSyncStatus == "success":
        return True
    return (
        db.query(IngestionJob.Id)
        .filter(
            IngestionJob.JobType == "sync",
            IngestionJob.ConnectionId == connection.Id,
            IngestionJob.Status.in_(FINISHED_SYNC_STATUSES),
        )
        .first()
        is not None
    )


def waiting_for_first_sync(db: Session, connection: SourceConnection) -> bool:
    """Automatic sync is on (and possible) but held until the first sync finishes."""
    return (
        bool(schedule_hours(connection))
        and can_run_unattended(connection)
        and not first_sync_done(db, connection)
    )


def next_sync_at(db: Session, connection: SourceConnection) -> Optional[datetime]:
    """
    When the next automatic sync is due (UTC), or None when it's off, paused,
    or still waiting for the folder's first sync to finish (a big first sync
    can run longer than the interval; automatic syncs start after it).
    Counted from the later of the last finished sync and the last sync
    started (manual or automatic), so a sync that keeps failing waits a
    full interval before the next try instead of retrying every minute.
    """
    hours = schedule_hours(connection)
    if not hours or not can_run_unattended(connection):
        return None  # off, or paused (OneDrive waiting for Reconnect)
    if not first_sync_done(db, connection):
        return None  # automatic sync starts only after the first sync has finished
    last_started = (
        db.query(func.max(IngestionJob.CreatedAt))
        .filter(IngestionJob.JobType == "sync", IngestionJob.ConnectionId == connection.Id)
        .scalar()
    )
    marks = [t for t in (connection.LastSyncedAt, last_started) if t is not None]
    if not marks:
        return datetime.utcnow()
    return max(marks) + timedelta(hours=hours)


def connection_document_count(db: Session, connection: SourceConnection) -> int:
    """Documents in the Library (active or excluded) that came from this folder."""
    return (
        db.query(func.count(Document.Id))
        .filter(
            Document.ConnectionId == connection.Id,
            Document.Status.in_((doc_history.DOC_ACTIVE, doc_history.DOC_EXCLUDED)),
        )
        .scalar()
        or 0
    )


def remove_connection(db: Session, *, connection: SourceConnection, user: User, documents: str) -> dict:
    """
    Stops syncing a folder and deletes the connection. documents='keep':
    its documents stay in the Library as ordinary documents (still used by
    the chat); documents='delete': its active/excluded documents move to
    the Deleted tab (restorable until the retention period ends). Either
    way they're unlinked from the folder -- if the same folder is connected
    again later, kept documents are matched up by path instead of being
    added twice. Past sync jobs stay in the history. Commits.
    """
    if documents not in ("keep", "delete"):
        raise HTTPException(status_code=400, detail="Choose whether to keep or delete the folder's documents.")
    active = (
        db.query(IngestionJob.Id)
        .filter(
            IngestionJob.JobType == "sync",
            IngestionJob.ConnectionId == connection.Id,
            IngestionJob.Status.in_(("queued", "running", "cancel_requested")),
        )
        .first()
    )
    if active is not None:
        raise HTTPException(
            status_code=409,
            detail="This folder is syncing right now -- cancel the sync (or wait for it to finish), then remove it.",
        )
    label = connection.DisplayLabel
    source = SOURCE_LABELS.get(connection.SourceType, connection.SourceType)
    docs = db.query(Document).filter(Document.ConnectionId == connection.Id).all()
    kept = moved = 0
    for doc in docs:
        if doc.Status in (doc_history.DOC_ACTIVE, doc_history.DOC_EXCLUDED):
            if documents == "delete":
                doc_history.soft_delete(
                    db, doc, by_user_id=user.Id, allow_excluded=True,
                    reason=f"The {source} folder '{label}' was removed from sync.",
                )
                moved += 1
            else:
                kept += 1
        doc.ConnectionId = None
        doc.ExternalId = None
        doc.SourceVersionTag = None
    db.query(IngestionJob).filter(IngestionJob.ConnectionId == connection.Id).update(
        {IngestionJob.ConnectionId: None}, synchronize_session=False
    )
    db.flush()
    db.delete(connection)
    db.commit()
    logger.info(
        "Connection '%s' removed by user %s: %s document(s) kept, %s moved to Deleted",
        label, user.Id, kept, moved,
    )
    return {"label": label, "documents_kept": kept, "documents_moved_to_deleted": moved}


def summarize(results: list[FileResult]) -> dict:
    counts = {k: 0 for k in _OUTCOMES}
    for r in results:
        counts[r.status] += 1
    return counts
