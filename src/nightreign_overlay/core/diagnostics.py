"""Build a local diagnostic archive without depending on the UI."""

from __future__ import annotations

import json
import logging
import os
import platform
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import yaml
from PIL import Image

from nightreign_overlay.core.crash_diagnostics import FATAL_LOG_PATTERN, read_windows_application_errors
from nightreign_overlay.core.log import ROOT_LOGGER_NAME, get_logger
from nightreign_overlay.core.native_dumps import list_native_dumps
from nightreign_overlay.meta import APP_ID, APP_VERSION

log = get_logger(__name__)

_DIAGNOSTIC_GROUPS = ("logs", "debug", "capture-tests", "commendations", "map_issue_reports")
_PRECOMPRESSED_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif"})


@dataclass(frozen=True)
class DiagnosticArchive:
    """Summary of an exported diagnostic archive."""

    path: Path
    file_count: int
    skipped: tuple[str, ...]


@dataclass(frozen=True)
class _ArchiveEntry:
    """Single source file queued for inclusion in the diagnostic archive."""

    source: Path
    archive_name: str
    required: bool = False


def create_diagnostic_archive(
    data_directory: Path,
    destination: Path,
    description: str,
    attachments: tuple[Path, ...] = (),
    helper_directory: Path | None = None,
    *,
    settings: dict[str, Any] | None = None,
    include_native_dumps: bool = False,
) -> DiagnosticArchive:
    """Export a settings snapshot, diagnostic evidence and explicitly selected images.

    Diagnostic retention may remove a file during export. Such files are listed in
    manifest.json and the result, while missing or invalid explicit attachments fail
    the export so the user can correct their selection. Original files are untouched.
    """
    _flush_root_logs()
    root = data_directory.resolve()
    resolved_destination = destination.resolve()
    _ensure_not_destination(root / "settings.yaml", resolved_destination, "the application settings")

    entries: list[_ArchiveEntry] = []
    entries.extend(_collect_group_entries(root, resolved_destination))
    entries.extend(
        _collect_crash_entries(root, resolved_destination, include_native_dumps=include_native_dumps)
    )
    entries.extend(_collect_helper_entries(root, helper_directory, resolved_destination))
    entries.extend(_collect_attachment_entries(attachments, resolved_destination))

    application_errors = read_windows_application_errors()
    return _write_archive(
        resolved_destination,
        description,
        entries,
        settings=settings,
        application_errors=application_errors,
    )


def _flush_root_logs() -> None:
    """Flush active application log handlers before copying log files."""
    for handler in logging.getLogger(ROOT_LOGGER_NAME).handlers:
        handler.flush()


def _ensure_not_destination(source: Path, destination: Path, label: str) -> None:
    """Refuse to let the output archive overwrite a source or settings file."""
    if source.resolve() == destination:
        raise ValueError(f"The archive destination would overwrite {label}")


def _is_within_boundary(path: Path, boundary: Path) -> bool:
    """Return True when ``path`` is not a symlink and resolves inside ``boundary``."""
    return not path.is_symlink() and path.resolve().is_relative_to(boundary)


def _walk_safe_files(directory: Path, boundary: Path) -> Iterator[Path]:
    """Yield regular files beneath ``directory`` without crossing symlinks or ``boundary``."""
    if not directory.is_dir() or not _is_within_boundary(directory, boundary):
        return
    for current, directories, files in os.walk(directory, followlinks=False, onerror=_raise_walk_error):
        current_path = Path(current)
        directories[:] = sorted(
            name for name in directories if _is_within_boundary(current_path / name, boundary)
        )
        for name in sorted(files):
            source = current_path / name
            if _is_within_boundary(source, boundary):
                yield source


def _should_include_group_file(group: str, source: Path) -> bool:
    """Apply per-directory file-type filters (exclude temporary and lock files)."""
    suffix = source.suffix.lower()
    if group == "capture-tests" and suffix == ".tmp":
        return False
    return not (group == "commendations" and suffix != ".json")


def _collect_group_entries(root: Path, destination: Path) -> list[_ArchiveEntry]:
    """Collect diagnostic files from the standard application data subdirectories."""
    entries: list[_ArchiveEntry] = []
    for group in _DIAGNOSTIC_GROUPS:
        for source in _walk_safe_files(root / group, root):
            if not _should_include_group_file(group, source):
                continue
            _ensure_not_destination(source, destination, "a diagnostic source file")
            entries.append(_ArchiveEntry(source, source.relative_to(root).as_posix()))
    return entries


def _has_nonempty_file(source: Path) -> bool:
    """Return True when ``source`` is a non-empty regular non-symlink file."""
    if source.is_symlink() or not source.is_file():
        return False
    try:
        return source.stat().st_size > 0
    except FileNotFoundError:
        log.debug("Skipped vanished crash log during collection: %s", source.name)
        return False


def _collect_crash_entries(
    root: Path, destination: Path, *, include_native_dumps: bool
) -> list[_ArchiveEntry]:
    """Collect non-empty fatal logs, companion metadata JSON, and opt-in native dumps."""
    crashes = root / "crashes"
    if not _is_within_boundary(crashes, root):
        return []
    entries: list[_ArchiveEntry] = []
    for source in sorted(crashes.glob(FATAL_LOG_PATTERN)):
        if not _has_nonempty_file(source):
            continue
        _ensure_not_destination(source, destination, "a diagnostic source file")
        entries.append(_ArchiveEntry(source, source.relative_to(root).as_posix()))
        metadata = source.with_suffix(".json")
        if metadata.is_file() and not metadata.is_symlink():
            _ensure_not_destination(metadata, destination, "crash metadata")
            entries.append(_ArchiveEntry(metadata, metadata.relative_to(root).as_posix()))
    if include_native_dumps:
        for source in list_native_dumps(crashes / "native"):
            _ensure_not_destination(source, destination, "a native dump")
            entries.append(_ArchiveEntry(source, source.relative_to(root).as_posix()))
    return entries


def _collect_helper_entries(
    root: Path, helper_directory: Path | None, destination: Path
) -> list[_ArchiveEntry]:
    """Collect JSON evidence from the native P2P/identity helper directory."""
    # Native IPC lives in LocalAppData, separate from the roaming application logs.
    # Include JSON evidence only; live lock files and temporary writes are excluded.
    helper_source = helper_directory if helper_directory is not None else root / "identity"
    if helper_source.is_symlink():
        return []
    helper_root = helper_source.resolve()
    entries: list[_ArchiveEntry] = []
    for source in _walk_safe_files(helper_root, helper_root):
        if source.suffix.lower() != ".json":
            continue
        _ensure_not_destination(source, destination, "a diagnostic source file")
        archive_name = "p2p_helper/identity/" + source.relative_to(helper_root).as_posix()
        entries.append(_ArchiveEntry(source, archive_name))
    return entries


def _collect_attachment_entries(attachments: tuple[Path, ...], destination: Path) -> list[_ArchiveEntry]:
    """Validate and queue user-selected image attachments."""
    entries: list[_ArchiveEntry] = []
    for index, source in enumerate(attachments, start=1):
        _ensure_not_destination(source, destination, "an attachment")
        with Image.open(source) as image:
            image.verify()
        entries.append(_ArchiveEntry(source, f"attachments/{index:03d}_{source.name}", required=True))
    return entries


def _build_manifest(included: list[str], skipped: list[str]) -> str:
    """Serialize archive metadata and included/skipped member lists to JSON."""
    payload = {
        "schema_version": 1,
        "app_id": APP_ID,
        "app_version": APP_VERSION,
        "created_at": datetime.now().astimezone().isoformat(),
        "system": platform.system(),
        "system_release": platform.release(),
        "system_version": platform.version(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "files": included,
        "skipped_files": skipped,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _write_archive(
    destination: Path,
    description: str,
    entries: list[_ArchiveEntry],
    *,
    settings: dict[str, Any] | None,
    application_errors: dict[str, Any] | None,
) -> DiagnosticArchive:
    """Stream all collected entries into a temporary ZIP and atomically replace ``destination``."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".diagnostics-", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    included: list[str] = []
    skipped: list[str] = []
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            archive.writestr("problem.txt", description)
            _write_optional_metadata(archive, included, settings, application_errors)
            _stream_entries(archive, entries, included, skipped)
            archive.writestr("manifest.json", _build_manifest(included, skipped))
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return DiagnosticArchive(destination, len(included), tuple(skipped))


def _write_optional_metadata(
    archive: ZipFile,
    included: list[str],
    settings: dict[str, Any] | None,
    application_errors: dict[str, Any] | None,
) -> None:
    """Write optional settings snapshot and Windows Application error report."""
    if settings is not None:
        archive.writestr("settings.yaml", yaml.safe_dump(settings, allow_unicode=True, sort_keys=False))
        included.append("settings.yaml")
    if application_errors is not None:
        name = "crashes/windows-application-errors.json"
        archive.writestr(name, json.dumps(application_errors, ensure_ascii=False, indent=2))
        included.append(name)


def _stream_entries(
    archive: ZipFile,
    entries: list[_ArchiveEntry],
    included: list[str],
    skipped: list[str],
) -> None:
    """Stream files into ``archive`` without buffering large logs in RAM."""
    for entry in entries:
        compression = ZIP_STORED if entry.source.suffix.lower() in _PRECOMPRESSED_SUFFIXES else ZIP_DEFLATED
        try:
            # ZipFile.write opens the source before creating its archive member.
            archive.write(entry.source, entry.archive_name, compress_type=compression)
        except FileNotFoundError:
            if entry.required:
                raise
            log.debug("Skipped vanished diagnostic file during write: %s", entry.archive_name)
            skipped.append(entry.archive_name)
            continue
        included.append(entry.archive_name)


def _raise_walk_error(error: OSError) -> None:
    """Propagate filesystem errors encountered during ``os.walk``."""
    raise error
