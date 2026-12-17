"""PubMed E-utilities client: search, fetch, parse, cache, rate-limit, retry.

Only public PubMed metadata/abstracts are retrieved. No fabricated citations
are created here; every record comes from an NCBI response.
"""
from __future__ import annotations

import json
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

import requests
from dotenv import load_dotenv

from .cache import FileCache
from .models import PubMedArticle, SearchResult

load_dotenv()

EUTILS_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "pubmed"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class PubMedError(RuntimeError):
    """Raised when an NCBI request cannot be completed."""


class _RateLimiter:
    def __init__(self, min_interval: float) -> None:
        self.min_interval = max(0.0, float(min_interval))
        self._last = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        now = time.monotonic()
        delay = self.min_interval - (now - self._last)
        if delay > 0:
            time.sleep(delay)
        self._last = time.monotonic()


def _element_text(element: ET.Element | None) -> str | None:
    if element is None:
        return None
    text = "".join(element.itertext()).strip()
    return text or None


def _year_from_pubdate(pubdate: ET.Element | None) -> int | None:
    if pubdate is None:
        return None
    year = pubdate.findtext("Year")
    if year:
        try:
            return int(year)
        except ValueError:
            pass
    medline_date = pubdate.findtext("MedlineDate") or ""
    match = re.search(r"(?:19|20)\d{2}", medline_date)
    return int(match.group(0)) if match else None


def parse_pubmed_xml(xml_text: str) -> list[PubMedArticle]:
    """Parse PubMed efetch XML into normalized records."""
    if not xml_text or not xml_text.strip():
        return []
    root = ET.fromstring(xml_text)
    articles: list[PubMedArticle] = []

    for element in root.findall("PubmedArticle"):
        medline = element.find("MedlineCitation")
        if medline is None:
            continue
        pmid = _element_text(medline.find("PMID"))
        article = medline.find("Article")
        if not pmid or article is None:
            continue

        title = _element_text(article.find("ArticleTitle")) or ""
        abstract_parts: list[str] = []
        abstract_element = article.find("Abstract")
        if abstract_element is not None:
            for part in abstract_element.findall("AbstractText"):
                part_text = _element_text(part) or ""
                label = part.get("Label")
                if label and part_text:
                    abstract_parts.append(f"{label}: {part_text}")
                elif part_text:
                    abstract_parts.append(part_text)
        abstract = "\n".join(abstract_parts).strip()

        journal = _element_text(article.find("Journal/Title")) or _element_text(
            article.find("Journal/ISOAbbreviation")
        )
        year = _year_from_pubdate(
            article.find("Journal/JournalIssue/PubDate")
        )

        authors: list[str] = []
        author_list = article.find("AuthorList")
        if author_list is not None:
            for author in author_list.findall("Author"):
                collective = _element_text(author.find("CollectiveName"))
                if collective:
                    authors.append(collective)
                    continue
                last = _element_text(author.find("LastName")) or ""
                fore = _element_text(author.find("ForeName")) or ""
                initials = _element_text(author.find("Initials")) or ""
                name = " ".join(part for part in (last, fore or initials) if part)
                if name:
                    authors.append(name)

        doi = None
        for location in article.findall("ELocationID"):
            if (location.get("EIdType") or "").lower() == "doi":
                doi = _element_text(location) or doi
        if not doi:
            for article_id in element.findall(
                "PubmedData/ArticleIdList/ArticleId"
            ):
                if (article_id.get("IdType") or "").lower() == "doi":
                    doi = _element_text(article_id) or doi

        publication_types = [
            text
            for item in article.findall("PublicationTypeList/PublicationType")
            if (text := _element_text(item))
        ]

        articles.append(
            PubMedArticle(
                pmid=pmid,
                doi=doi,
                title=title,
                abstract=abstract,
                journal=journal,
                year=year,
                authors=authors,
                publication_types=publication_types,
                source_type="abstract" if abstract else "metadata",
            )
        )
    return articles


class PubMedClient:
    """Thin E-utilities client with caching, rate limiting, and retries."""

    def __init__(
        self,
        *,
        email: str | None = None,
        api_key: str | None = None,
        cache_dir: str | Path | None = None,
        session: requests.Session | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
        min_interval: float | None = None,
        ttl_seconds: int = 7 * 24 * 3600,
        tool: str = "SC-MAS",
        base_url: str = EUTILS_BASE_URL,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        self.email = email if email is not None else os.getenv("NCBI_EMAIL")
        self.api_key = (
            api_key if api_key is not None else os.getenv("NCBI_API_KEY")
        )
        self.tool = tool
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        effective_interval = (
            min_interval
            if min_interval is not None
            else (0.11 if self.api_key else 0.34)
        )
        self._limiter = _RateLimiter(effective_interval)
        self.cache = FileCache(
            cache_dir or os.getenv("SCMAS_CACHE_DIR") or DEFAULT_CACHE_DIR,
            ttl_seconds=ttl_seconds,
        )

    def _credentials(self) -> dict[str, str]:
        credentials = {"tool": self.tool}
        if self.email:
            credentials["email"] = self.email
        if self.api_key:
            credentials["api_key"] = self.api_key
        return credentials

    @staticmethod
    def _cache_key(endpoint: str, params: dict[str, Any]) -> str:
        return json.dumps(
            {"endpoint": endpoint, "params": params},
            sort_keys=True,
            ensure_ascii=False,
        )

    def _sleep_before_retry(self, attempt: int) -> None:
        delay = self.retry_backoff * (2**attempt)
        if delay > 0:
            time.sleep(delay)

    def _request_with_retry(
        self, endpoint: str, params: dict[str, Any]
    ) -> str:
        url = f"{self.base_url}/{endpoint}"
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            self._limiter.wait()
            try:
                response = self.session.get(
                    url, params=params, timeout=self.timeout
                )
            except requests.RequestException as exc:
                last_error = exc
                if attempt == self.max_retries - 1:
                    raise PubMedError(
                        f"NCBI request failed after {self.max_retries} "
                        f"attempts: {exc}"
                    ) from exc
                self._sleep_before_retry(attempt)
                continue

            if response.status_code in RETRYABLE_STATUS:
                last_error = PubMedError(
                    f"NCBI returned HTTP {response.status_code}"
                )
                if attempt == self.max_retries - 1:
                    raise PubMedError(
                        f"NCBI request failed after {self.max_retries} "
                        f"attempts: HTTP {response.status_code}"
                    ) from last_error
                delay = self.retry_backoff * (2**attempt)
                retry_after = response.headers.get("Retry-After")
                if retry_after:
                    try:
                        delay = max(delay, float(retry_after))
                    except ValueError:
                        pass
                if delay > 0:
                    time.sleep(delay)
                continue

            if response.status_code >= 400:
                raise PubMedError(
                    f"NCBI request failed with HTTP {response.status_code}: "
                    f"{response.text[:200]}"
                )
            return response.text

        raise PubMedError(f"NCBI request failed: {last_error}")

    def _cached_request(
        self, endpoint: str, params: dict[str, Any]
    ) -> str:
        cache_key = self._cache_key(endpoint, params)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached
        request_params = {**params, **self._credentials()}
        text = self._request_with_retry(endpoint, request_params)
        self.cache.set(cache_key, text)
        return text

    def esearch(
        self,
        term: str,
        *,
        retmax: int = 10,
        sort: str = "relevance",
        mindate: str | None = None,
        maxdate: str | None = None,
        datetype: str = "pdat",
    ) -> SearchResult:
        if not term or not term.strip():
            raise ValueError("search term must not be empty")
        params: dict[str, Any] = {
            "db": "pubmed",
            "term": term,
            "retmode": "json",
            "retmax": int(retmax),
            "sort": sort,
        }
        if mindate:
            params["mindate"] = mindate
            params["maxdate"] = maxdate
            params["datetype"] = datetype
        text = self._cached_request("esearch.fcgi", params)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PubMedError("NCBI esearch returned invalid JSON") from exc
        result = data.get("esearchresult", {})
        pmids = [str(x) for x in result.get("idlist", []) or []]
        count = int(result.get("count", 0) or 0)
        query_translation = (
            result.get("querytranslation")
            or result.get("QueryTranslation")
            or None
        )
        return SearchResult(
            term=term,
            pmids=pmids,
            count=count,
            query_translation=query_translation,
        )

    def efetch(
        self,
        pmids: Sequence[str],
        *,
        rettype: str = "abstract",
    ) -> str:
        ids = [str(pmid) for pmid in pmids if str(pmid).strip()]
        if not ids:
            return "<PubmedArticleSet/>"
        params = {
            "db": "pubmed",
            "id": ",".join(ids),
            "retmode": "xml",
            "rettype": rettype,
        }
        return self._cached_request("efetch.fcgi", params)

    def search(
        self,
        term: str,
        *,
        retmax: int = 10,
        sort: str = "relevance",
    ) -> SearchResult:
        found = self.esearch(term, retmax=retmax, sort=sort)
        if not found.pmids:
            return found
        xml_text = self.efetch(found.pmids)
        articles = parse_pubmed_xml(xml_text)
        by_pmid = {article.pmid: article for article in articles}
        ordered = [by_pmid[pmid] for pmid in found.pmids if pmid in by_pmid]
        return found.model_copy(update={"articles": ordered})
