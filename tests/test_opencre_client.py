"""Tests for the OpenCRE client: retries, politeness, caching. No network: fetch is faked."""

import email.message
import json
import urllib.error
from pathlib import Path

import pytest

from compliance_mapper import opencre_client as oc


def http_error(code: int) -> urllib.error.HTTPError:
    """Build an HTTPError like urllib raises, without a network call."""
    return urllib.error.HTTPError("https://x", code, "err", email.message.Message(), None)


class FakeClock:
    """A clock that only moves when the fake sleep is called."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_urls_encode_standard_names() -> None:
    assert oc.standard_page_url("NIST 800-53 v5", 2) == (
        "https://opencre.org/rest/v1/standard/NIST%20800-53%20v5?page=2"
    )
    assert oc.standard_page_url("OWASP Web Security Testing Guide (WSTG)", 1).endswith(
        "/standard/OWASP%20Web%20Security%20Testing%20Guide%20%28WSTG%29?page=1"
    )
    assert oc.all_cres_page_url(3) == "https://opencre.org/rest/v1/all_cres?page=3&per_page=100"


def test_slugify_and_paths() -> None:
    assert oc.slugify("NIST 800-53 v5") == "nist-800-53-v5"
    assert oc.slugify("DevSecOps Maturity Model (DSOMM)") == "devsecops-maturity-model-dsomm"
    raw = Path("/r")
    assert oc.standard_page_path(raw, "ASVS", 7) == Path("/r/standard/asvs/page-0007.json")
    assert oc.all_cres_page_path(raw, 1) == Path("/r/all_cres/page-0001.json")


def test_retryable_errors() -> None:
    assert oc.is_retryable(http_error(429))
    assert oc.is_retryable(http_error(503))
    assert not oc.is_retryable(http_error(404))
    assert oc.is_retryable(TimeoutError())
    assert oc.is_retryable(urllib.error.URLError("down"))
    assert not oc.is_retryable(ValueError())


def test_backoff_doubles_and_is_capped() -> None:
    assert [oc.backoff_seconds(a) for a in (1, 2, 3)] == [2.0, 4.0, 8.0]
    assert oc.backoff_seconds(10) == 60.0


def test_fetch_with_retry_retries_then_succeeds() -> None:
    answers: list[Exception | bytes] = [http_error(503), TimeoutError(), b"ok"]
    sleeps: list[float] = []

    def fetch(url: str) -> bytes:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    notes: list[str] = []
    assert oc.fetch_with_retry("u", fetch, sleeps.append, 5, notes.append) == b"ok"
    assert sleeps == [2.0, 4.0]
    assert len(notes) == 2
    assert notes[0].startswith("retry 1/4 in 2s")


def test_fetch_with_retry_does_not_retry_404() -> None:
    calls: list[str] = []

    def fetch(url: str) -> bytes:
        calls.append(url)
        raise http_error(404)

    with pytest.raises(urllib.error.HTTPError):
        oc.fetch_with_retry("u", fetch, lambda s: None, max_attempts=5)
    assert calls == ["u"]


def test_fetch_with_retry_gives_up_after_max_attempts() -> None:
    calls: list[str] = []

    def fetch(url: str) -> bytes:
        calls.append(url)
        raise http_error(429)

    with pytest.raises(urllib.error.HTTPError):
        oc.fetch_with_retry("u", fetch, lambda s: None, max_attempts=3)
    assert len(calls) == 3


def test_polite_fetcher_keeps_one_second_between_requests() -> None:
    clock = FakeClock()
    fetcher = oc.PoliteFetcher(fetch=lambda url: b"x", sleep=clock.sleep, clock=clock.time)
    fetcher.get("a")
    clock.now += 0.25  # caller did 0.25 s of work between requests
    fetcher.get("b")
    fetcher.get("c")
    assert clock.sleeps == [0.75, 1.0]
    assert fetcher.request_count == 3


def test_cached_get_fetches_once_then_reads_cache(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetch(url: str) -> bytes:
        calls.append(url)
        return b'{"a": 1}'

    path = tmp_path / "x" / "page-0001.json"
    assert oc.cached_get(tmp_path, path, "u", fetch, refresh=False) == b'{"a": 1}'
    assert oc.cached_get(tmp_path, path, "u", fetch, refresh=False) == b'{"a": 1}'
    assert calls == ["u"]
    oc.cached_get(tmp_path, path, "u", fetch, refresh=True)
    assert calls == ["u", "u"]
    log = (tmp_path / oc.FETCH_LOG_NAME).read_text().splitlines()
    assert len(log) == 2
    assert json.loads(log[0])["path"] == "x/page-0001.json"
    assert not path.with_name("page-0001.json.tmp").exists()


def test_failed_fetch_leaves_no_cache_file(tmp_path: Path) -> None:
    def fetch(url: str) -> bytes:
        raise http_error(404)

    path = tmp_path / "p.json"
    with pytest.raises(urllib.error.HTTPError):
        oc.cached_get(tmp_path, path, "u", fetch, refresh=False)
    assert not path.exists()


def test_fetch_standard_pages_follows_total_pages(tmp_path: Path) -> None:
    served: dict[str, bytes] = {
        oc.standard_page_url("ASVS", p): json.dumps(
            {"page": str(p), "total_pages": 3, "standards": [{"id": f"d{p}"}]}
        ).encode()
        for p in (1, 2, 3)
    }
    calls: list[str] = []

    def fetch(url: str) -> bytes:
        calls.append(url)
        return served[url]

    pages = oc.fetch_standard_pages(tmp_path, "ASVS", fetch, refresh=False)
    assert [p["standards"][0]["id"] for p in pages] == ["d1", "d2", "d3"]
    assert (tmp_path / "standard" / "asvs" / "page-0003.json").exists()
    # Resume: everything is cached, so nothing is fetched again.
    oc.fetch_standard_pages(tmp_path, "ASVS", fetch, refresh=False)
    assert len(calls) == 3
