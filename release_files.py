"""Small on-disk copies of published data files, fetched again only when they change."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import tempfile
import urllib.error
import urllib.request

import polars as pl

log = logging.getLogger(__name__)

TIMEOUT_SECONDS = 20


def _remote_file(url: str) -> tuple[str, dict[str, str | None]] | None:
    """Return the file's direct address and version, or None if not published."""
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.geturl(), {
                "etag": response.headers.get("ETag"),
                "last_modified": response.headers.get("Last-Modified"),
            }
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def _fetch(address: str, wanted: tuple[str, ...] | None) -> pl.DataFrame:
    frame = pl.scan_parquet(address)
    if wanted is not None:
        available = set(frame.collect_schema().names())
        frame = frame.select([name for name in wanted if name in available])
    return frame.collect()


def _replace(path: Path, write) -> None:
    """Write beside the target and swap it in, so readers never see half a file."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.stem, suffix=".tmp")
    os.close(handle)
    try:
        write(temporary)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def _read_meta(path: Path) -> dict:
    try:
        meta = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def refresh(
    data_path: Path, url: str, wanted: tuple[str, ...] | None, finished: bool
) -> Path | None:
    """Make sure one published file is on disk and current. None if it isn't published.

    Only the ``wanted`` columns are kept. ``finished`` says the file will not change
    any more, so the copy fetched now is never checked again. If the check or the
    download fails, an existing copy is used and a warning is logged.
    """
    meta_path = data_path.with_suffix(".json")
    columns = list(wanted) if wanted is not None else None

    meta = _read_meta(meta_path)
    cached = data_path.exists() and bool(meta) and meta.get("columns") == columns
    if cached and meta.get("finished"):
        return data_path

    try:
        remote = _remote_file(url)
        if remote is None:
            if not cached:
                return None
            log.warning(
                "%s is no longer published; using the copy already on disk.", data_path.stem
            )
            return data_path

        address, version = remote
        has_version = any(version.values())
        unchanged = cached and has_version and all(
            meta.get(key) == value for key, value in version.items()
        )
        if unchanged and not finished:
            return data_path

        data_path.parent.mkdir(parents=True, exist_ok=True)
        if not unchanged:
            frame = _fetch(address, wanted)
            _replace(data_path, frame.write_parquet)
        text = json.dumps({**version, "columns": columns, "finished": finished})
        _replace(meta_path, lambda target: Path(target).write_text(text))
    except Exception as error:
        if not cached:
            raise
        log.warning(
            "Could not refresh %s (%s); using the copy already on disk.", data_path.stem, error
        )
    return data_path


def published(data_path: Path) -> str | None:
    """When the copy on disk was published, as the server put it."""
    return _read_meta(data_path.with_suffix(".json")).get("last_modified")
