"""Filesystem CSV tool for saving and reading qualified job rows.

Implements the 9-column schema, duplicate prevention, and threshold enforcement
specified in Project Spec Section 5.3 & 5.4.
"""

from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

from langchain_core.tools import tool

CSV_COLUMNS = [
    "url",
    "title",
    "company",
    "location",
    "posted_date",
    "match_score",
    "matched_skills",
    "missing_skills",
    "reason",
    "saved_at",
]

DEFAULT_CSV_PATH = Path("jobs.csv")
SAVE_THRESHOLD = 60

_EMPTY_SKILL_TOKENS = {"", "none", "n/a", "na", "none listed", "none explicitly listed", "-", "not specified", "unknown"}
_EMPTY_SKILL_PREFIXES = (
    "none (",
    "none -",
    "no required",
    "not specified",
    "n/a",
    "unknown",
    "unavailable",
)


def _is_empty_skill_placeholder(item: str) -> bool:
    low = item.strip().lower()
    return low in _EMPTY_SKILL_TOKENS or low.startswith(_EMPTY_SKILL_PREFIXES)


# Canonical equivalence groups: if candidate holds any trigger token (from skills or target_roles),
# all covered tokens are considered satisfied for deterministic skill matching.
_SKILL_COVERAGE_RULES: list[tuple[set[str], set[str]]] = [
    (
        {"rag", "ragas", "graphrag", "retrievalaugmentedgeneration", "ragengineer"},
        {"rag", "retrievalaugmentedgeneration"},
    ),
    ({"cicd", "githubactions", "gitlabci", "jenkins"}, {"cicd"}),
    ({"restapi", "restapis"}, {"restapi", "restapis"}),
    ({"huggingface", "huggingfacetransformers"}, {"huggingface", "huggingfacetransformers"}),
    (
        {"llm", "llms", "llmengineer", "litellm", "langchain", "langgraph", "openaiapi", "ollama"},
        {"llm", "llms"},
    ),
    ({"ai", "aiengineer", "genai", "generativeai"}, {"ai"}),
    ({"lora", "qlora"}, {"lora"}),
]


def _normalize_skill_token(raw: str) -> str:
    """Normalize a skill label by stripping parenthetical notes and punctuation."""
    base = re.sub(r"\s*\([^)]*\)\s*", " ", str(raw or "")).strip().lower()
    return re.sub(r"[^a-z0-9]+", "", base)


def _split_skill_items(skills: List[str] | str | None) -> List[str]:
    """Convert a list or comma-separated skill string into clean individual items."""
    if not skills:
        return []
    if isinstance(skills, str):
        raw_items = [part.strip() for part in skills.split(",")]
    else:
        raw_items = [str(part).strip() for part in skills]
    return [item for item in raw_items if item and not _is_empty_skill_placeholder(item)]


def _build_covered_skill_tokens(
    candidate_skills: Iterable[str] = (),
    target_roles: Iterable[str] = (),
    matched_skills: List[str] | str | None = None,
) -> set[str]:
    """Build normalized set of skills satisfied by candidate profile, target roles, and matched skills."""
    known_tokens = {_normalize_skill_token(s) for s in candidate_skills if str(s).strip()}
    known_tokens.update(_normalize_skill_token(r) for r in target_roles if str(r).strip())
    known_tokens.update(_normalize_skill_token(m) for m in _split_skill_items(matched_skills))
    known_tokens.discard("")

    covered = set(known_tokens)
    for triggers, implied in _SKILL_COVERAGE_RULES:
        if known_tokens & triggers:
            covered.update(implied)
    return covered


def compute_skill_match(
    job_skills: List[str] | str | None,
    candidate_skills: Iterable[str] = (),
    target_roles: Iterable[str] = (),
) -> Tuple[List[str], List[str]]:
    """Deterministically partition job-required skills into (matched, missing) against candidate profile."""
    items = _split_skill_items(job_skills)
    if not items:
        return [], []

    covered = _build_covered_skill_tokens(
        candidate_skills=candidate_skills,
        target_roles=target_roles,
    )

    matched: List[str] = []
    missing: List[str] = []
    seen_matched: set[str] = set()
    seen_missing: set[str] = set()

    for item in items:
        norm = _normalize_skill_token(item)
        if not norm:
            continue
        if norm in covered:
            if norm not in seen_matched:
                seen_matched.add(norm)
                matched.append(item)
        elif norm not in seen_missing:
            seen_missing.add(norm)
            missing.append(item)

    return matched, missing


def filter_missing_skills(
    missing_skills: List[str] | str | None,
    candidate_skills: Iterable[str] = (),
    target_roles: Iterable[str] = (),
    matched_skills: List[str] | str | None = None,
) -> List[str]:
    """Remove any skill from missing_skills that the candidate already possesses or matched."""
    items = _split_skill_items(missing_skills)
    if not items:
        return []

    covered = _build_covered_skill_tokens(
        candidate_skills=candidate_skills,
        target_roles=target_roles,
        matched_skills=matched_skills,
    )

    filtered: List[str] = []
    seen: set[str] = set()
    for item in items:
        norm = _normalize_skill_token(item)
        if not norm or norm in covered or norm in seen:
            continue
        seen.add(norm)
        filtered.append(item)
    return filtered


_CORE_ROLE_RE = re.compile(
    r"\b(?:ai|llm|rag|agent|agentic|genai|generative\s+ai|artificial\s+intelligence)\b",
    re.IGNORECASE,
)
_PARTIAL_ROLE_RE = re.compile(
    r"\b(?:ml|machine\s+learning|nlp|deep\s+learning|data\s+scien\w*|python|backend|software\s+engineer)\b",
    re.IGNORECASE,
)
_SENIOR_LEVEL_RE = re.compile(
    r"\b(?:senior|sr\.?|staff|lead|principal|director|manager|architect|head\s+of)\b",
    re.IGNORECASE,
)
_JUNIOR_LEVEL_RE = re.compile(
    r"\b(?:junior|jr\.?|entry[\s-]*level|intern|fresher|new\s+grad|associate)\b",
    re.IGNORECASE,
)


def compute_deterministic_job_score(
    *,
    title: str,
    location: Optional[str] = None,
    experience_years: Optional[float] = None,
    experience_max_years: Optional[float] = None,
    experience_level: Optional[str] = None,
    required_skills: List[str] | str | None = None,
    profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute a deterministic 0-100 match score (Role 15 + Exp 15 + Loc 10 + Skills 60)."""
    profile_data = profile or {}
    target_roles = profile_data.get("target_roles", []) or []
    candidate_skills = profile_data.get("skills", []) or []
    preferred_locations = profile_data.get("locations") or ["Remote"]
    candidate_exp = float(profile_data.get("years_experience", 0.0) or 0.0)
    max_exp = float(profile_data.get("max_experience_years", 2.5) or 2.5)

    # 1. Role match (0..15)
    title_str = (title or "").strip()
    title_low = title_str.lower()
    if any(r.strip().lower() in title_low for r in target_roles if str(r).strip()) or _CORE_ROLE_RE.search(title_str):
        role_score = 15
    elif _PARTIAL_ROLE_RE.search(title_str):
        role_score = 7
    else:
        role_score = 0

    # 2. Experience match (0..15, neutral 8 when unstated)
    level_context = f"{title_str} {experience_level or ''}"
    if _SENIOR_LEVEL_RE.search(level_context) and candidate_exp < 3.0:
        exp_score = 0
    elif experience_years is None:
        exp_score = 15 if _JUNIOR_LEVEL_RE.search(level_context) else 8
    else:
        min_req = float(experience_years)
        if min_req >= 3.0 and candidate_exp < min_req:
            exp_score = 0
        elif experience_max_years is not None and min_req <= candidate_exp <= float(experience_max_years):
            exp_score = 15
        elif min_req <= 2.0 or min_req <= max_exp:
            exp_score = 15
        else:
            exp_score = 0

    # 3. Location match (0..10)
    loc_low = (location or "").strip().lower()
    loc_score = (
        10
        if loc_low and any(str(pref).strip().lower() in loc_low for pref in preferred_locations if str(pref).strip())
        else 0
    )

    # 4. Skills match (0..60 with minimum denominator 4 to prevent 1-skill 100/100 inflation)
    jd_items = _split_skill_items(required_skills)
    matched, missing = compute_skill_match(
        jd_items,
        candidate_skills=candidate_skills,
        target_roles=target_roles,
    )
    if not jd_items:
        skills_score = 0
    else:
        skills_score = min(60, round((len(matched) / max(len(jd_items), 4)) * 60))

    total = min(100, role_score + exp_score + loc_score + skills_score)
    return {
        "match_score": total,
        "breakdown": {
            "role": role_score,
            "experience": exp_score,
            "location": loc_score,
            "skills": skills_score,
        },
        "matched_skills": matched,
        "missing_skills": missing,
    }


def is_aggregator_search_url(url: str) -> bool:
    """Return True if URL points to a job-board search/category index rather than a single posting."""
    raw = (url or "").strip()
    if not raw:
        return False
    parsed = urlparse(raw)
    host = (parsed.netloc or "").lower()
    path_lower = (parsed.path or "").lower()
    query_lower = (parsed.query or "").lower()

    if "indeed." in host and (path_lower.startswith("/q-") or path_lower.startswith("/jobs")):
        return True
    if "ziprecruiter." in host and path_lower.startswith("/jobs/") and "jid=" not in query_lower and "lk=" not in query_lower:
        return True
    if "linkedin." in host and (
        path_lower.startswith("/jobs/search")
        or (path_lower.startswith("/jobs/") and "/jobs/view/" not in path_lower)
    ):
        return True
    if "glassdoor." in host and "-jobs-srch" in path_lower:
        return True
    if "naukri." in host and path_lower.endswith("-jobs") and "job-listings" not in path_lower:
        return True
    return False


class CSVJobStore:
    """Manages reading and writing to jobs.csv with duplicate prevention."""

    def __init__(self, csv_path: Path | str = DEFAULT_CSV_PATH, threshold: int = SAVE_THRESHOLD):
        self.csv_path = Path(csv_path)
        self.threshold = threshold
        self._ensure_file_initialized()

    def _ensure_file_initialized(self) -> None:
        """Create CSV file with headers if it doesn't exist."""
        if not self.csv_path.exists():
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.csv_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(CSV_COLUMNS)

    def read_saved_urls(self) -> set[str]:
        """Return the set of URLs already saved in the CSV."""
        if not self.csv_path.exists():
            return set()

        urls: set[str] = set()
        with open(self.csv_path, mode="r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                url = row.get("url", "").strip()
                if url:
                    urls.add(url)
        return urls

    def read_saved_jobs(self) -> List[Dict[str, str]]:
        """Return all rows currently saved in the CSV."""
        if not self.csv_path.exists():
            return []

        rows: List[Dict[str, str]] = []
        with open(self.csv_path, mode="r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(dict(row))
        return rows

    def save_job(
        self,
        url: str,
        title: str,
        company: str,
        location: str,
        match_score: int,
        matched_skills: List[str] | str,
        missing_skills: List[str] | str,
        reason: str,
        posted_date: str = "",
        profile: Optional[Dict[str, Any]] = None,
        reject_aggregator_urls: bool = False,
    ) -> Dict[str, Any]:
        """Save a job posting if score >= threshold and URL is not a duplicate."""
        clean_url = url.strip()

        if reject_aggregator_urls and is_aggregator_search_url(clean_url):
            return {
                "status": "rejected",
                "message": (
                    f"URL '{clean_url}' is an aggregate search/listing index page, not an individual job posting. "
                    "Scrape and save a direct job posting URL instead."
                ),
            }

        # 1. Enforce threshold rule (Spec Section 5.2 & 5.4)
        if match_score < self.threshold:
            return {
                "status": "rejected",
                "message": (
                    f"Match score {match_score} is below the save threshold "
                    f"({self.threshold}). Job not saved."
                ),
            }

        # 2. Enforce duplicate rule (Spec Section 5.2)
        existing_urls = self.read_saved_urls()
        if clean_url in existing_urls:
            return {
                "status": "skipped",
                "message": f"URL '{clean_url}' already exists in {self.csv_path.name} (duplicate skipped).",
            }

        sanitized_missing: List[str] | str = missing_skills
        if profile is not None:
            sanitized_missing = filter_missing_skills(
                missing_skills,
                candidate_skills=profile.get("skills", []) or [],
                target_roles=profile.get("target_roles", []) or [],
                matched_skills=matched_skills,
            )

        # Normalize skills into strings
        matched_str = (
            ", ".join(matched_skills) if isinstance(matched_skills, list) else str(matched_skills)
        )
        missing_str = (
            ", ".join(sanitized_missing)
            if isinstance(sanitized_missing, list)
            else str(sanitized_missing)
        )
        saved_at = datetime.now().isoformat()

        row = [
            clean_url,
            title.strip(),
            company.strip(),
            location.strip(),
            posted_date.strip(),
            match_score,
            matched_str,
            missing_str,
            reason.strip(),
            saved_at,
        ]

        with open(self.csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(row)

        return {
            "status": "saved",
            "message": f"Successfully saved '{title}' at '{company}' (Score: {match_score}) to {self.csv_path.name}.",
            "saved_row": dict(zip(CSV_COLUMNS, row)),
        }

    def delete_job(self, url: str) -> Dict[str, Any]:
        """Remove a saved job row matching the given URL from the CSV."""
        clean_url = (url or "").strip()
        if not clean_url or not self.csv_path.exists():
            return {"status": "not_found", "message": f"URL '{clean_url}' not found."}

        rows = self.read_saved_jobs()
        kept_rows = [r for r in rows if (r.get("url") or "").strip() != clean_url]
        if len(kept_rows) == len(rows):
            return {"status": "not_found", "message": f"URL '{clean_url}' not found."}

        with open(self.csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_COLUMNS)
            for row_dict in kept_rows:
                writer.writerow([row_dict.get(col, "") for col in CSV_COLUMNS])

        return {
            "status": "deleted",
            "deleted_url": clean_url,
            "remaining": len(kept_rows),
        }


# Global store instance (can be swapped during tests to test_jobs.csv)
_ACTIVE_STORE = CSVJobStore()


def set_active_csv_path(path: Path | str, threshold: int = SAVE_THRESHOLD) -> CSVJobStore:
    """Set the active CSV path (e.g. test_jobs.csv during evals)."""
    global _ACTIVE_STORE
    _ACTIVE_STORE = CSVJobStore(csv_path=path, threshold=threshold)
    return _ACTIVE_STORE


def get_active_csv_store() -> CSVJobStore:
    """Get the active CSV store."""
    return _ACTIVE_STORE


@tool
def save_job_to_csv(
    url: str,
    title: str,
    company: str,
    location: str,
    match_score: int,
    matched_skills: List[str],
    missing_skills: List[str],
    reason: str,
    posted_date: str = "",
) -> str:
    """Save a qualified job posting to the CSV file.

    CRITICAL RULES:
    1. ONLY call this tool if match_score >= 60.
    2. Rejects scores below 60 and prevents duplicate URLs automatically.
    3. Args:
       - url: Direct URL of the job posting (used as unique key).
       - title: Job title.
       - company: Company name.
       - location: Job location or 'Remote'.
       - match_score: Integer score from 0 to 100 based on fit with candidate profile.
       - matched_skills: List of skills present in both candidate profile and job requirements.
       - missing_skills: List of skills explicitly required by the job posting that the candidate lacks (NEVER include skills from the candidate's own profile).
       - reason: 1-2 sentence explanation of the match score.
       - posted_date: Date posted if mentioned, else empty string.
    """
    result = _ACTIVE_STORE.save_job(
        url=url,
        title=title,
        company=company,
        location=location,
        match_score=match_score,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        reason=reason,
        posted_date=posted_date,
    )
    return json.dumps(result)


@tool
def read_saved_jobs() -> str:
    """Read all jobs currently saved in the CSV file to check for duplicates."""
    jobs = _ACTIVE_STORE.read_saved_jobs()
    if not jobs:
        return "No jobs currently saved in CSV."
    summary = [f"Currently saved ({len(jobs)} jobs):"]
    for j in jobs:
        summary.append(f"- {j.get('title')} at {j.get('company')} (Score: {j.get('match_score')}) | URL: {j.get('url')}")
    return "\n".join(summary)


def get_filesystem_csv_tools(csv_path: Optional[Path | str] = None) -> List[Any]:
    """Return the filesystem CSV tools configured for the target CSV."""
    if csv_path is not None:
        set_active_csv_path(csv_path)
    return [save_job_to_csv, read_saved_jobs]
