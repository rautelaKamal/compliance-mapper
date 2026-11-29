"""Polite, cached HTTP access to the OpenCRE REST API (standard library only).

Every raw response is saved under data/raw/ before anything parses it, so the crawl can
be resumed after a failure and normalization can be re-run offline. Only endpoints that
were verified by calling them are used here (see docs/opencre-data.md).
"""

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BASE_URL = "https://opencre.org/rest/v1"
USER_AGENT = "compliance-mapper/0.1"
MIN_INTERVAL_SECONDS = 1.0
MAX_ATTEMPTS = 5
REQUEST_TIMEOUT_SECONDS = 90.0
# all_cres silently caps per_page at 100 (asking for 1000 returned 100 per page).
ALL_CRES_PER_PAGE = 100
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
FETCH_LOG_NAME = "fetch-log.jsonl"

# A function that takes a full URL and returns the response body, or raises.
FetchFn = Callable[[str], bytes]
SleepFn = Callable[[float], None]
ClockFn = Callable[[], float]
NoteFn = Callable[[str], None]


def http_get(url: str) -> bytes:
    """Do one GET request with a generic User-Agent and return the body bytes.

    Raises urllib's HTTPError for non-2xx answers so callers can decide whether to retry.
    The User-Agent names only the project, never a person.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        body: bytes = response.read()
        return body


def is_retryable(error: BaseException) -> bool:
    """Say whether a failed request is worth trying again.

    Rate limiting (429), server errors (5xx) and network timeouts are temporary; a 404
    or other 4xx answer will not change on a retry, so it is not retried.
    """
    if isinstance(error, urllib.error.HTTPError):
        return error.code in RETRYABLE_STATUSES
    return isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError))


def backoff_seconds(attempt: int) -> float:
    """Return how long to wait before retry number `attempt` (1, 2, 3, ...).

    Doubles each time (2 s, 4 s, 8 s, ...) and is capped at 60 s, so a struggling server
    gets more breathing room on every failure.
    """
    return float(min(60, 2**attempt))


def ignore_note(message: str) -> None:
    """Default for the `note` callback: say nothing."""


def fetch_with_retry(
    url: str,
    fetch: FetchFn,
    sleep: SleepFn,
    max_attempts: int,
    note: NoteFn = ignore_note,
) -> bytes:
    """Call fetch(url), retrying temporary failures with exponential backoff.

    Non-retryable errors and the last failure are re-raised unchanged, so the caller sees
    the real reason the request failed. note() is told about every retry, so a slow
    crawl shows why it is slow.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return fetch(url)
        except Exception as error:
            if attempt == max_attempts or not is_retryable(error):
                raise
            wait = backoff_seconds(attempt)
            note(f"retry {attempt}/{max_attempts - 1} in {wait:.0f}s after {error!r}: {url}")
            sleep(wait)
    raise AssertionError("unreachable: the loop either returns or raises")


class PoliteFetcher:
    """Fetches URLs with at least MIN_INTERVAL_SECONDS between requests, plus retries.

    The only state is the time of the last request; everything else is passed in so tests
    can swap in a fake fetch, sleep and clock and never touch the network.
    """

    def __init__(
        self,
        fetch: FetchFn = http_get,
        sleep: SleepFn = time.sleep,
        clock: ClockFn = time.monotonic,
        min_interval: float = MIN_INTERVAL_SECONDS,
        max_attempts: int = MAX_ATTEMPTS,
        note: NoteFn = ignore_note,
    ) -> None:
        """Store the injected functions and limits; no request is made here."""
        self.fetch = fetch
        self.sleep = sleep
        self.clock = clock
        self.min_interval = min_interval
        self.max_attempts = max_attempts
        self.note = note
        self.last_request_at: float | None = None
        self.request_count = 0

    def wait_turn(self) -> None:
        """Sleep just long enough that requests are at least min_interval apart."""
        if self.last_request_at is None:
            return
        remaining = self.min_interval - (self.clock() - self.last_request_at)
        if remaining > 0:
            self.sleep(remaining)

    def get(self, url: str) -> bytes:
        """Fetch one URL politely: wait our turn, then fetch with retries."""
        self.wait_turn()
        try:
            return fetch_with_retry(url, self.fetch, self.sleep, self.max_attempts, self.note)
        finally:
            self.last_request_at = self.clock()
            self.request_count += 1


# ---------------------------------------------------------------- URLs (all verified)


def standards_url() -> str:
    """URL of the list of standard names."""
    return f"{BASE_URL}/standards"


def standard_page_url(standard_name: str, page: int) -> str:
    """URL of one page (20 docs) of a standard's sections; the name is URL-encoded."""
    return f"{BASE_URL}/standard/{urllib.parse.quote(standard_name, safe='')}?page={page}"


def all_cres_page_url(page: int, per_page: int = ALL_CRES_PER_PAGE) -> str:
    """URL of one page of all CRE topics."""
    return f"{BASE_URL}/all_cres?page={page}&per_page={per_page}"


def cre_url(cre_id: str) -> str:
    """URL of a single CRE topic by id."""
    return f"{BASE_URL}/id/{urllib.parse.quote(cre_id, safe='')}"


def cre_csv_url() -> str:
    """URL of the CRE hierarchy CSV export."""
    return f"{BASE_URL}/cre_csv"


# ---------------------------------------------------------------- cache paths


def slugify(name: str) -> str:
    """Turn a standard name into a safe folder name, e.g. 'NIST 800-53 v5' -> 'nist-800-53-v5'."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def page_file_name(page: int) -> str:
    """File name for a cached page, zero-padded so files sort in page order."""
    return f"page-{page:04d}.json"


def standards_path(raw_dir: Path) -> Path:
    """Cache path of the standards list."""
    return raw_dir / "standards.json"


def standard_page_path(raw_dir: Path, standard_name: str, page: int) -> Path:
    """Cache path of one standard page: data/raw/standard/<slug>/page-NNNN.json."""
    return raw_dir / "standard" / slugify(standard_name) / page_file_name(page)


def all_cres_page_path(raw_dir: Path, page: int) -> Path:
    """Cache path of one all_cres page: data/raw/all_cres/page-NNNN.json."""
    return raw_dir / "all_cres" / page_file_name(page)


def cre_path(raw_dir: Path, cre_id: str) -> Path:
    """Cache path of one single-CRE response: data/raw/id/<cre_id>.json."""
    return raw_dir / "id" / f"{cre_id}.json"


def cre_csv_path(raw_dir: Path) -> Path:
    """Cache path of the CRE hierarchy CSV."""
    return raw_dir / "cre_csv.csv"


# ---------------------------------------------------------------- cache I/O


def write_atomically(path: Path, body: bytes) -> None:
    """Write bytes via a temp file + rename, so an interrupted crawl never leaves half a file.

    A half-written file would otherwise look like a valid cache hit on resume.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(body)
    tmp.replace(path)


def log_fetch(raw_dir: Path, url: str, path: Path, size: int) -> None:
    """Append one line to data/raw/fetch-log.jsonl recording when a URL was fetched.

    This is where the 'fetched on' date in docs/data-summary.md comes from.
    """
    entry = {
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "url": url,
        "path": str(path.relative_to(raw_dir)),
        "bytes": size,
    }
    with (raw_dir / FETCH_LOG_NAME).open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def cached_get(raw_dir: Path, path: Path, url: str, get: FetchFn, refresh: bool) -> bytes:
    """Return the cached body at `path`, or fetch `url`, save it there and return it.

    With refresh=True the cache is ignored and overwritten. This is what makes the crawl
    resumable: re-running only fetches what is not on disk yet.
    """
    if path.exists() and not refresh:
        return path.read_bytes()
    body = get(url)
    write_atomically(path, body)
    log_fetch(raw_dir, url, path, len(body))
    return body


def cached_json(raw_dir: Path, path: Path, url: str, get: FetchFn, refresh: bool) -> Any:
    """Like cached_get, but parse the body as JSON."""
    return json.loads(cached_get(raw_dir, path, url, get, refresh))


def total_pages_of(page_json: dict[str, Any]) -> int:
    """Read total_pages from a paged response (the API returns numbers, page may be a str)."""
    return int(page_json["total_pages"])


def fetch_standard_pages(
    raw_dir: Path, standard_name: str, get: FetchFn, refresh: bool
) -> list[dict[str, Any]]:
    """Fetch (or read from cache) every page of one standard, in page order.

    Page 1 tells us total_pages; pages 2..total_pages are then fetched one by one.
    """
    first = cached_json(
        raw_dir,
        standard_page_path(raw_dir, standard_name, 1),
        standard_page_url(standard_name, 1),
        get,
        refresh,
    )
    pages: list[dict[str, Any]] = [first]
    for page in range(2, total_pages_of(first) + 1):
        pages.append(
            cached_json(
                raw_dir,
                standard_page_path(raw_dir, standard_name, page),
                standard_page_url(standard_name, page),
                get,
                refresh,
            )
        )
    return pages


def fetch_all_cre_pages(raw_dir: Path, get: FetchFn, refresh: bool) -> list[dict[str, Any]]:
    """Fetch (or read from cache) every page of /all_cres, in page order."""
    first = cached_json(raw_dir, all_cres_page_path(raw_dir, 1), all_cres_page_url(1), get, refresh)
    pages: list[dict[str, Any]] = [first]
    for page in range(2, total_pages_of(first) + 1):
        pages.append(
            cached_json(
                raw_dir, all_cres_page_path(raw_dir, page), all_cres_page_url(page), get, refresh
            )
        )
    return pages
