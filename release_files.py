"""Small on-disk copies of published data files, fetched again only when they change."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
from email.utils import parsedate_to_datetime
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request

try:
    import fcntl
except ImportError:  # Windows: threads still take turns, separate programs don't
    fcntl = None

import polars as pl

log = logging.getLogger(__name__)

TIMEOUT_SECONDS = 20
# The least time between two checks of the same file.
CHECK_SECONDS = 5 * 60
# After repeated refusals the wait doubles up to this.
LONGEST_WAIT = 6 * 3600

_now = time.time
_lock_of: dict[str, threading.Lock] = defaultdict(threading.Lock)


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


def _check_path(data_path: Path) -> Path:
    return data_path.with_suffix(".check")


@contextmanager
def _one_at_a_time(data_path: Path):
    """Only one thread, page or program looks at a file's server at a time."""
    data_path.parent.mkdir(parents=True, exist_ok=True)
    with _lock_of[str(data_path)], open(data_path.with_suffix(".lock"), "w") as handle:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _wait_after(error: Exception, failures: int, usual: float = CHECK_SECONDS) -> float:
    """Seconds to leave the server alone after a failed check."""
    asked = 0.0
    if isinstance(error, urllib.error.HTTPError):
        refused = error.code in (403, 429) or error.code >= 500
        asked = _retry_after(error.headers.get("Retry-After") if error.headers else None)
    else:
        # Polars does the download and only names the status in its message. Anything
        # else, such as being offline, isn't the server refusing.
        refused = re.search(r"\b(403|429|5\d\d)\b", str(error)) is not None
    wait = min(usual * 2 ** min(failures, 10), max(LONGEST_WAIT, usual)) if refused else usual
    return max(wait, min(asked, 24 * 3600))


def _retry_after(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        return max(float(value), 0.0)
    except ValueError:
        pass
    try:
        return max(parsedate_to_datetime(value).timestamp() - _now(), 0.0)
    except (TypeError, ValueError):
        return 0.0


def refresh(
    data_path: Path, url: str, wanted: tuple[str, ...] | None, finished: bool, check: bool = True
) -> Path | None:
    """Make sure one published file is on disk and current. None if it isn't published.

    The server is asked at most once every CHECK_SECONDS, however many pages or programs
    call this, and less often after it refuses. In between, and if a check or download
    fails, the copy on disk is used. ``check=False`` never asks when there is a copy.

    Only the ``wanted`` columns are kept. ``finished`` says the file will not change
    any more, so the copy fetched now is never checked again.
    """
    columns = list(wanted) if wanted is not None else None

    def on_disk() -> tuple[dict, bool]:
        meta = _read_meta(data_path.with_suffix(".json"))
        return meta, data_path.exists() and bool(meta) and meta.get("columns") == columns

    meta, cached = on_disk()
    if cached and (meta.get("finished") or not check):
        return data_path
    with _one_at_a_time(data_path):
        # Another page may have just done it.
        meta, cached = on_disk()
        if cached and meta.get("finished"):
            return data_path
        last = _read_meta(_check_path(data_path))
        wait = float(last.get("next", 0)) - _now()
        # A wait longer than any this code sets means the clock was changed.
        if 0 < wait <= 24 * 3600:
            if cached:
                return data_path
            if last.get("missing"):
                return None
            if last.get("failures"):
                raise ConnectionError(
                    f"{data_path.stem} couldn't be downloaded ({last.get('error')}). "
                    f"Trying again after {datetime.fromtimestamp(last['next']):%H:%M}."
                )
        failures = int(last.get("failures", 0))
        try:
            found = _refresh_now(data_path, url, wanted, finished, meta, cached, columns)
            _note(data_path, checked=_now(), next=_now() + CHECK_SECONDS, failures=0, missing=found is None)
            return found
        except Exception as error:
            _note(
                data_path, checked=last.get("checked"), next=_now() + _wait_after(error, failures),
                failures=failures + 1, error=str(error),
            )
            if not cached:
                raise
            log.warning(
                "Could not refresh %s (%s); using the copy already on disk.", data_path.stem, error
            )
            return data_path


def _note(data_path: Path, **facts) -> None:
    _replace(_check_path(data_path), lambda target: Path(target).write_text(json.dumps(facts)))


def _refresh_now(data_path, url, wanted, finished, meta, cached, columns) -> Path | None:
    remote = _remote_file(url)
    if remote is None:
        if not cached:
            return None
        log.warning("%s is no longer published; using the copy already on disk.", data_path.stem)
        return data_path

    address, version = remote
    has_version = any(version.values())
    unchanged = cached and has_version and all(meta.get(key) == value for key, value in version.items())
    if unchanged and not finished:
        return data_path
    if not unchanged:
        frame = _fetch(address, wanted)
        _replace(data_path, frame.write_parquet)
    text = json.dumps({**version, "columns": columns, "finished": finished})
    _replace(data_path.with_suffix(".json"), lambda target: Path(target).write_text(text))
    return data_path


def version(paths: list[Path]) -> tuple[int, ...]:
    """Changes when any of these files is replaced."""
    return tuple(path.stat().st_mtime_ns if path.exists() else 0 for path in paths)


def last_checked(paths: list[Path]) -> datetime | None:
    """When the server last answered about any of these files."""
    times = [_read_meta(_check_path(path)).get("checked") for path in paths]
    return max((datetime.fromtimestamp(t).astimezone() for t in times if t), default=None)


def failed_until(paths: list[Path]) -> datetime | None:
    """When the next try is due, if the last check of any of these files failed."""
    notes = [_read_meta(_check_path(path)) for path in paths]
    return max((datetime.fromtimestamp(n["next"]).astimezone() for n in notes if n.get("failures")), default=None)


def last_published(paths: list[Path]) -> datetime | None:
    """When the newest of these files was published."""
    times = [published(path) for path in paths]
    return max((parsedate_to_datetime(t).astimezone() for t in times if t), default=None)


def published(data_path: Path) -> str | None:
    """When the copy on disk was published, as the server put it."""
    return _read_meta(data_path.with_suffix(".json")).get("last_modified")
