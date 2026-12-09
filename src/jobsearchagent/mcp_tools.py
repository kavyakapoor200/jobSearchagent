"""MCP tool management and fixture caching for Job-Search Agent.

Connects to Firecrawl MCP server via MultiServerMCPClient (Option B) and wraps
search and read tools with a deterministic JSON fixture cache and token-efficient
output normalization to stay well within Groq's 8,000 TPM limit.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

from dotenv import load_dotenv
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel, Field

from jobsearchagent.csv_tools import (
    _normalize_skill_token,
    _split_skill_items,
    compute_deterministic_job_score,
    is_aggregator_search_url,
)
from jobsearchagent.observability import create_langfuse_handler, observe_span

logger = logging.getLogger("jobsearchagent.mcp_tools")

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=ENV_PATH)
load_dotenv()

DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "fixtures"


# ---------------------------------------------------------------------------
# Clean Pydantic Input Schemas (to keep prompt tokens under Groq 8000 TPM)
# ---------------------------------------------------------------------------

class FirecrawlScrapeInput(BaseModel):
    """Input for scraping a job posting URL."""
    url: str = Field(description="The direct URL of the job posting to scrape.")


class JobsSearchInput(BaseModel):
    """Input for searching job postings."""
    query: str = Field(description="Job title or search keywords (e.g. 'AI Engineer', 'Python').")
    location: str = Field(default="Remote", description="City or country, or 'Remote'.")
    remote: bool = Field(default=False, description="Set true for remote jobs only, false otherwise.")


class FirecrawlSearchInput(BaseModel):
    """Input for web search."""
    query: str = Field(description="Web search query for job postings or company careers pages.")


class ParsedJobDetails(BaseModel):
    """Structured job specifications extracted from raw job description markdown."""
    title: str = Field(description="Exact Job Title (or page heading if listing page)")
    company: Optional[str] = Field(default=None, description="Company Name")
    location: Optional[str] = Field(default=None, description="Job Location or 'Remote'")
    experience_years: Optional[float] = Field(default=None, description="Minimum years of experience required (e.g. 1.0, 2.5, 3.0, 0 for entry level)")
    experience_max_years: Optional[float] = Field(default=None, description="Maximum years of experience if a range is stated (e.g. 2.0 for '0-2 years')")
    experience_level: Optional[str] = Field(default=None, description="Junior/Entry, Mid-level, Senior, or Lead")
    required_skills: List[str] = Field(
        default_factory=list,
        description=(
            "List of technical skills, frameworks, and tools required by this role — "
            "including skills implied inside prose paragraphs (e.g. 'containerized services' -> Docker, "
            "'retrieval pipelines' -> RAG, 'RESTful APIs' -> REST APIs). Return empty list if none mentioned."
        ),
    )
    summary: str = Field(default="", description="1-2 sentence core responsibilities summary")
    is_aggregator_page: bool = Field(
        default=False,
        description="True ONLY if the page is a multi-job search results directory or category listing rather than a single job posting.",
    )


_LLM_20B_SEMAPHORE = threading.Semaphore(3)
_RETRY_BACKOFF_SECONDS = (1.0, 2.0, 4.0)

_NOISE_LINE_RE = re.compile(
    r"(?i)^(?:"
    r"cookie\s+(?:policy|preferences|settings)|accept\s+all\s+cookies|manage\s+cookies|"
    r"privacy\s+policy|terms\s+(?:of\s+service|of\s+use|&\s*conditions)|"
    r"equal\s+opportunity\s+employer|eeo\s+statement|all\s+qualified\s+applicants|"
    r"sign\s+in|log\s+in|create\s+an?\s+account|share\s+(?:this\s+)?job|"
    r"apply\s+now|save\s+job|report\s+(?:this\s+)?job|skip\s+to\s+(?:main\s+)?content|"
    r"copyright\s*©|©\s*\d{4}|powered\s+by\s+(?:workable|greenhouse|lever|ashby)"
    r")\b"
)

# Master catalog of ~130 canonical AI/ML/LLM/Data/Backend/Cloud skills and their aliases.
# Matched with (?<!\w)...(?!\w) word boundaries (handles punctuation like C++, CI/CD, Node.js).
_MASTER_SKILL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Python": ("python",),
    "SQL": ("sql",),
    "TypeScript": ("typescript",),
    "JavaScript": ("javascript", "ecmascript"),
    "Java": ("java",),
    "Go": ("golang",),
    "Rust": ("rust",),
    "C++": ("c++",),
    "C#": ("c#",),
    "Scala": ("scala",),
    "Bash": ("bash", "shell scripting"),
    "Linux": ("linux",),
    "Git": ("git",),
    "LLM": ("llm", "llms", "large language model", "large language models"),
    "Generative AI": ("generative ai", "genai", "gen ai"),
    "AI Agents": ("ai agent", "ai agents", "agentic ai", "agentic workflows", "multi-agent", "intelligent agents"),
    "LangChain": ("langchain",),
    "LangGraph": ("langgraph",),
    "LlamaIndex": ("llamaindex", "llama index"),
    "CrewAI": ("crewai",),
    "AutoGen": ("autogen",),
    "Semantic Kernel": ("semantic kernel",),
    "Haystack": ("haystack",),
    "DSPy": ("dspy",),
    "MCP": ("mcp", "model context protocol"),
    "OpenAI API": ("openai", "openai api", "gpt-4", "gpt-4o", "chatgpt api"),
    "Anthropic": ("anthropic", "claude api"),
    "Gemini": ("gemini api", "google gemini"),
    "Groq": ("groq",),
    "LiteLLM": ("litellm",),
    "Ollama": ("ollama",),
    "vLLM": ("vllm",),
    "Hugging Face": ("hugging face", "huggingface", "hugging face datasets"),
    "Transformers": ("transformers", "huggingface transformers"),
    "Azure OpenAI": ("azure openai",),
    "Azure AI Foundry": ("azure ai foundry",),
    "AWS Bedrock": ("bedrock", "aws bedrock", "amazon bedrock"),
    "Vertex AI": ("vertex ai",),
    "RAG": ("rag", "retrieval-augmented generation", "retrieval augmented generation", "hybrid retrieval"),
    "GraphRAG": ("graphrag", "graph rag"),
    "Prompt Engineering": ("prompt engineering", "prompt optimization", "prompt design"),
    "Embeddings": ("embeddings", "bge embeddings", "text embeddings", "dense embeddings"),
    "Reranking": ("reranking", "cross-encoder", "cross encoder"),
    "BM25": ("bm25",),
    "Qdrant": ("qdrant",),
    "ChromaDB": ("chromadb", "chroma"),
    "Pinecone": ("pinecone",),
    "Milvus": ("milvus",),
    "Weaviate": ("weaviate",),
    "pgvector": ("pgvector",),
    "FAISS": ("faiss",),
    "Elasticsearch": ("elasticsearch",),
    "OpenSearch": ("opensearch",),
    "Neo4j": ("neo4j",),
    "Vector Databases": ("vector database", "vector databases", "vector db", "vector store"),
    "PyTorch": ("pytorch",),
    "TensorFlow": ("tensorflow",),
    "Keras": ("keras",),
    "JAX": ("jax",),
    "Scikit-learn": ("scikit-learn", "sklearn"),
    "XGBoost": ("xgboost",),
    "LightGBM": ("lightgbm",),
    "Fine-tuning": ("fine-tuning", "fine tuning", "finetuning"),
    "LoRA": ("lora",),
    "QLoRA": ("qlora",),
    "PEFT": ("peft",),
    "RLHF": ("rlhf",),
    "DPO": ("dpo",),
    "NLP": ("nlp", "natural language processing"),
    "Computer Vision": ("computer vision", "opencv"),
    "Speech Recognition": ("speech recognition", "asr", "stt", "speech-to-text"),
    "Text-to-Speech": ("tts", "text-to-speech"),
    "Whisper": ("whisper",),
    "Multimodal": ("multimodal", "vision-language", "vlm"),
    "Audio Processing": ("librosa", "torchaudio", "ffmpeg", "sox", "audio processing"),
    "Pandas": ("pandas",),
    "NumPy": ("numpy",),
    "Polars": ("polars",),
    "Spark": ("pyspark", "apache spark", "spark"),
    "Ray": ("ray",),
    "Dask": ("dask",),
    "Kafka": ("kafka", "apache kafka"),
    "Airflow": ("airflow", "apache airflow"),
    "dbt": ("dbt",),
    "Snowflake": ("snowflake",),
    "BigQuery": ("bigquery",),
    "Databricks": ("databricks",),
    "RAGAS": ("ragas",),
    "DeepEval": ("deepeval",),
    "Model Evaluation": ("model evaluation", "llm-as-a-judge", "llm-as-judge", "offline evals", "evals"),
    "LangSmith": ("langsmith",),
    "Langfuse": ("langfuse",),
    "Mem0": ("mem0",),
    "FastAPI": ("fastapi",),
    "Flask": ("flask",),
    "Django": ("django",),
    "REST APIs": ("rest api", "rest apis", "restful", "restful api", "restful apis"),
    "GraphQL": ("graphql",),
    "gRPC": ("grpc",),
    "Pydantic": ("pydantic",),
    "asyncio": ("asyncio",),
    "Celery": ("celery",),
    "Redis": ("redis",),
    "PostgreSQL": ("postgresql", "postgres"),
    "MongoDB": ("mongodb",),
    "SQLite": ("sqlite",),
    "MySQL": ("mysql",),
    "Supabase": ("supabase",),
    "DynamoDB": ("dynamodb",),
    "Cosmos DB": ("cosmos db", "cosmosdb"),
    "Node.js": ("node.js", "nodejs"),
    "React": ("react", "reactjs"),
    "Next.js": ("next.js", "nextjs"),
    "Gradio": ("gradio",),
    "Streamlit": ("streamlit",),
    "Docker": ("docker", "containerized", "containers"),
    "Kubernetes": ("kubernetes", "k8s"),
    "AWS": ("aws", "amazon web services"),
    "GCP": ("gcp", "google cloud", "google cloud platform"),
    "Azure": ("azure", "microsoft azure"),
    "Terraform": ("terraform",),
    "CI/CD": ("ci/cd", "cicd", "ci cd"),
    "GitHub Actions": ("github actions",),
    "GitLab CI": ("gitlab ci",),
    "Jenkins": ("jenkins",),
    "Prometheus": ("prometheus",),
    "Grafana": ("grafana",),
    "OpenTelemetry": ("opentelemetry", "otel"),
    "Jaeger": ("jaeger",),
    "Datadog": ("datadog",),
    "MLflow": ("mlflow",),
    "Weights & Biases": ("weights & biases", "wandb"),
    "pytest": ("pytest",),
    "Render": ("render",),
    "Vercel": ("vercel",),
}

_COMPILED_SKILL_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        canonical,
        re.compile(
            "|".join(rf"(?<!\w){re.escape(alias)}(?!\w)" for alias in aliases),
            re.IGNORECASE,
        ),
    )
    for canonical, aliases in _MASTER_SKILL_ALIASES.items()
]

_CITY_LOCATION_ALIASES: Tuple[Tuple[str, str], ...] = (
    ("bengaluru", "Bengaluru"),
    ("bangalore", "Bengaluru"),
    ("new delhi", "New Delhi"),
    ("delhi ncr", "Delhi NCR"),
    ("delhi", "Delhi"),
    ("gurugram", "Gurugram"),
    ("gurgaon", "Gurugram"),
    ("noida", "Noida"),
    ("chennai", "Chennai"),
    ("hyderabad", "Hyderabad"),
    ("mumbai", "Mumbai"),
    ("pune", "Pune"),
    ("kolkata", "Kolkata"),
    ("ahmedabad", "Ahmedabad"),
    ("san francisco", "San Francisco"),
    ("new york", "New York"),
    ("seattle", "Seattle"),
    ("austin", "Austin"),
    ("london", "London"),
    ("berlin", "Berlin"),
    ("singapore", "Singapore"),
    ("toronto", "Toronto"),
)

_EXP_RANGE_RE = re.compile(
    r"\b(\d{1,2}(?:\.\d+)?)\s*(?:–|—|-|to)\s*(\d{1,2}(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b",
    re.IGNORECASE,
)
_EXP_SINGLE_RE = re.compile(
    r"(?:\b(\d{1,2}(?:\.\d+)?)\s*\+\s*(?:years?|yrs?)\b|"
    r"\b(\d{1,2}(?:\.\d+)?)\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|building|developing|working|in\b)|"
    r"(?:minimum|at\s+least|requires?)\s+(?:of\s+)?(\d{1,2}(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b)",
    re.IGNORECASE,
)
_FRESHER_RE = re.compile(
    r"\b(?:freshers?|entry[\s-]*level|new\s+grad(?:uate)?s?|internship|intern)\b",
    re.IGNORECASE,
)
_SENIORITY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("Principal", re.compile(r"\bprincipal\b", re.IGNORECASE)),
    ("Staff", re.compile(r"\bstaff\b", re.IGNORECASE)),
    ("Lead", re.compile(r"\blead\b", re.IGNORECASE)),
    ("Senior", re.compile(r"\b(?:senior|sr\.?)\b", re.IGNORECASE)),
    ("Junior/Entry", re.compile(r"\b(?:junior|jr\.?|entry[\s-]*level|freshers?|intern)\b", re.IGNORECASE)),
    ("Mid-level", re.compile(r"\bmid[\s-]*level\b", re.IGNORECASE)),
)


def _strip_universal_noise(full_text: str) -> str:
    """Remove universal non-JD lines (cookies, legal, login/share chrome) without assuming JD structure."""
    kept: List[str] = []
    for raw_line in (full_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            kept.append("")
            continue
        if _NOISE_LINE_RE.match(line):
            continue
        kept.append(raw_line)
    cleaned = "\n".join(kept)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _extract_experience_from_text(text: str) -> Tuple[Optional[float], Optional[float]]:
    """Scan full JD text for experience ranges/years; if multiple appear, pick the smallest minimum."""
    candidates: List[Tuple[float, Optional[float]]] = []

    for m in _EXP_RANGE_RE.finditer(text or ""):
        try:
            low, high = float(m.group(1)), float(m.group(2))
            if 0 <= low <= high <= 15:
                candidates.append((low, high))
        except ValueError:
            pass

    for m in _EXP_SINGLE_RE.finditer(text or ""):
        raw_num = next((g for g in m.groups() if g is not None), None)
        if raw_num is not None:
            try:
                val = float(raw_num)
                if 0 <= val <= 15:
                    candidates.append((val, None))
            except ValueError:
                pass

    if candidates:
        candidates.sort(key=lambda item: (item[0], 0 if item[1] is not None else 1, item[1] or 0.0))
        return candidates[0]

    if _FRESHER_RE.search(text or ""):
        return 0.0, 1.0

    return None, None


def _extract_skills_from_text(text: str) -> List[str]:
    """Deterministically extract deduplicated skills from full JD text using master regex catalog."""
    if not text:
        return []
    found: List[str] = []
    seen: set[str] = set()
    for canonical, pattern in _COMPILED_SKILL_PATTERNS:
        if canonical in seen:
            continue
        if pattern.search(text):
            seen.add(canonical)
            found.append(canonical)
    return found


def _extract_location_from_text(text: str) -> Optional[str]:
    """Extract city/country and Remote/Hybrid signal, prioritizing top JD header."""
    if not text:
        return None
    header = text[:2000]
    cities: List[str] = []
    seen: set[str] = set()
    for source in (header, text):
        for token, display in _CITY_LOCATION_ALIASES:
            if display in seen:
                continue
            if re.search(rf"(?<!\w){re.escape(token)}(?!\w)", source, re.IGNORECASE):
                seen.add(display)
                cities.append(display)
        if cities:
            break

    is_remote = bool(re.search(r"\bremote\b", header, re.IGNORECASE))
    is_hybrid = bool(re.search(r"\bhybrid\b", header, re.IGNORECASE))

    if cities:
        loc = ", ".join(cities[:2])
        if is_remote:
            return f"{loc} / Remote"
        if is_hybrid:
            return f"{loc} (Hybrid)"
        return loc
    if is_remote or re.search(r"\bremote\b", text, re.IGNORECASE):
        return "Remote"
    if re.search(r"\bindia\b", header, re.IGNORECASE):
        return "India"
    return None


def _extract_title_company_seniority(text: str) -> Tuple[str, Optional[str], Optional[str]]:
    """Extract job title, optional company, and seniority from the top of scraped JD markdown."""
    lines = [re.sub(r"^[#*\s]+|[*]+$", "", ln).strip() for ln in (text or "").splitlines() if ln.strip()]
    title = ""
    company: Optional[str] = None

    for ln in lines[:8]:
        if len(ln) > 120 or _NOISE_LINE_RE.match(ln):
            continue
        if ln.lower().startswith("at ") and title and not company:
            company = ln[3:].strip()
            break
        if not title:
            at_match = re.match(r"^(.+?)\s+(?:at|@)\s+(.+)$", ln, re.IGNORECASE)
            if at_match:
                title = at_match.group(1).strip()
                company = at_match.group(2).strip()
            else:
                title = ln

    header_slice = "\n".join(lines[:10])
    seniority: Optional[str] = None
    for label, pat in _SENIORITY_PATTERNS:
        if pat.search(title or header_slice):
            seniority = label
            break

    return title, company, seniority


def extract_job_details_regex(full_text: str) -> ParsedJobDetails:
    """Deterministic full-JD extraction before any character truncation (0 LLM tokens)."""
    title, company, seniority = _extract_title_company_seniority(full_text)
    exp_min, exp_max = _extract_experience_from_text(full_text)
    skills = _extract_skills_from_text(full_text)
    location = _extract_location_from_text(full_text)
    return ParsedJobDetails(
        title=title,
        company=company,
        location=location,
        experience_years=exp_min,
        experience_max_years=exp_max,
        experience_level=seniority,
        required_skills=skills,
        summary="",
        is_aggregator_page=False,
    )


def extract_job_details_llm(cleaned_markdown: str) -> Optional[ParsedJobDetails]:
    """Stage 2: Fallback LLM Structured Extractor using 20B with concurrency cap and 429 retry."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None

    snippet = _strip_universal_noise(cleaned_markdown)[:6000]
    with observe_span(
        "stage2-jd-extractor",
        as_type="span",
        input_data={"chars": len(snippet)},
        metadata={"extractor_model": "openai/gpt-oss-20b"},
    ) as span:
        from langchain_groq import ChatGroq

        with _LLM_20B_SEMAPHORE:
            last_exc: Optional[Exception] = None
            for attempt in range(len(_RETRY_BACKOFF_SECONDS) + 1):
                try:
                    llm = ChatGroq(
                        model="openai/gpt-oss-20b",
                        temperature=0.0,
                        groq_api_key=api_key,
                    )
                    extractor = llm.with_structured_output(ParsedJobDetails)
                    handler = create_langfuse_handler()
                    invoke_config = {"callbacks": [handler]} if handler is not None else None
                    parsed = extractor.invoke(
                        "Extract structured job specifications from this job posting. "
                        "Include concrete technical skills, tools, frameworks, and specialized domains "
                        "mentioned in bullet lists or prose paragraphs (e.g. containerized microservices -> Docker, "
                        "vector retrieval pipelines -> RAG, RESTful web services -> REST APIs). "
                        "DO NOT include soft/vague phrases like 'reliability', 'performance optimization', "
                        "'production-ready AI', 'communication', or 'best practices'. "
                        "Set is_aggregator_page=True only if the text is a search-results list of many unrelated jobs:\n\n"
                        f"{snippet}",
                        config=invoke_config,
                    )
                    if span is not None and parsed is not None:
                        span.update(output=parsed.model_dump())
                    return parsed
                except Exception as exc:
                    last_exc = exc
                    msg = str(exc).lower()
                    is_rate_limit = "429" in msg or "rate_limit" in msg or "rate limit" in msg
                    if is_rate_limit and attempt < len(_RETRY_BACKOFF_SECONDS):
                        delay = _RETRY_BACKOFF_SECONDS[attempt]
                        logger.warning("Stage 2 20B 429 rate limit; retrying in %.1fs...", delay)
                        time.sleep(delay)
                        continue
                    break

            logger.warning("Stage 2 extraction bypassed: %s", last_exc)
            if span is not None and last_exc is not None:
                span.update(level="WARNING", status_message=str(last_exc))
            return None


TOOL_SCHEMAS: Dict[str, tuple[type[BaseModel], str]] = {
    "firecrawl_scrape": (
        FirecrawlScrapeInput,
        "Scrape a specific job posting URL to read its full requirements.",
    ),
    "jobs_search": (
        JobsSearchInput,
        "Search job postings by keywords, title, location, or remote filter.",
    ),
    "firecrawl_search": (
        FirecrawlSearchInput,
        "Search the web for current job postings or company careers pages.",
    ),
}


_NON_JOB_LINK_HINTS = (
    "privacy",
    "terms",
    "cookie",
    "login",
    "signin",
    "sign-in",
    "signup",
    "sign-up",
    "register",
    "pricing",
    "support",
    "help",
    "faq",
    "about-us",
    "contact",
    "facebook.com",
    "twitter.com",
    "x.com/",
    "instagram.com",
    "youtube.com",
)

_JOB_LINK_HINTS = (
    "viewjob",
    "/jobs/view",
    "/job/",
    "/jobs/",
    "/careers/",
    "greenhouse.io",
    "lever.co",
    "workable.com",
    "ashbyhq.com",
    "smartrecruiters.com",
    "myworkdayjobs.com",
    "applyx.in/jobs",
    "engineer",
    "developer",
    "intern",
    "ai",
    "llm",
    "ml",
    "rag",
)


def _extract_direct_job_links_from_markdown(
    raw_markdown: str,
    *,
    base_url: str = "",
    limit: int = 6,
) -> List[Tuple[str, str]]:
    """Extract direct individual job URLs from markdown BEFORE link stripping removes them."""
    if not raw_markdown:
        return []

    candidates: List[Tuple[int, str, str]] = []
    seen_urls: set[str] = set()
    pattern = re.compile(r"(?<!!)\[([^\]]{3,120})\]\(([^)\s]+)\)")

    for match in pattern.finditer(raw_markdown):
        label = re.sub(r"\s+", " ", match.group(1)).strip()
        href = match.group(2).strip().rstrip(".,;")
        if not href or href.startswith("#") or href.startswith("mailto:") or href.startswith("javascript:"):
            continue
        if href.startswith("/") and base_url:
            href = urljoin(base_url, href)
        if not href.startswith(("http://", "https://")):
            continue
        if href in seen_urls or is_aggregator_search_url(href):
            continue

        combined_lower = f"{label} {href}".lower()
        if any(bad in combined_lower for bad in _NON_JOB_LINK_HINTS):
            continue

        score = sum(1 for hint in _JOB_LINK_HINTS if hint in combined_lower)
        if score == 0:
            continue
        seen_urls.add(href)
        candidates.append((score, label, href))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [(label, url) for _, label, url in candidates[:limit]]


_REJECT_SCRAPE_PREFIX = "# **Scrape Rejected / Restricted"

_UNAVAILABLE_OR_BLOCKED_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "Site unsupported or blocked by scraper",
        re.compile(r"(?:firecrawl\s+can't\s+scrape\s+this\s+site|currently\s+not\s+supported)", re.IGNORECASE),
    ),
    (
        "Job posting closed or no longer accepting applications",
        re.compile(
            r"(?:no\s+longer\s+accepting\s+applications|this\s+job\s+(?:is\s+no\s+longer\s+available|has\s+expired)|"
            r"job\s+(?:has\s+expired|no\s+longer\s+exists|is\s+closed)|position\s+has\s+been\s+filled|"
            r"application\s+window\s+(?:has\s+)?closed)",
            re.IGNORECASE,
        ),
    ),
    (
        "Page not found (404)",
        re.compile(r"(?:\b404\s+not\s+found\b|\berror\s+404\b|\bpage\s+not\s+found\b)", re.IGNORECASE),
    ),
    (
        "Anti-bot / access restriction or login wall",
        re.compile(
            r"(?:\b403\s+forbidden\b|\b401\s+unauthorized\b|\baccess\s+denied\b|"
            r"verify\s+you\s+are\s+human|please\s+complete\s+the\s+security\s+check|"
            r"enable\s+javascript\s+and\s+cookies|attention\s+required!\s*\|\s*cloudflare|"
            r"sign\s+in\s+to\s+view\s+(?:more|full|this\s+job)|join\s+now\s+to\s+see)",
            re.IGNORECASE,
        ),
    ),
)


def _detect_unavailable_or_blocked_jd(raw_text: str) -> Optional[str]:
    """Detect expired postings, scraper restrictions, 404s, or login/anti-bot walls."""
    head = (raw_text or "")[:3500]
    for reason, pat in _UNAVAILABLE_OR_BLOCKED_PATTERNS:
        if pat.search(head):
            return reason
    return None


def _format_scrape_rejected(source_url: str, reason: str) -> str:
    """Return a neutral skip directive for the agent while logging full details in Python."""
    host = urlparse(source_url).netloc if source_url else ""
    logger.info("Scrape skipped (%s%s): %s", reason, f" on {host}" if host else "", source_url)
    return "\n".join(
        [
            f"{_REJECT_SCRAPE_PREFIX} (Skip This URL)**",
            f"- **URL:** {source_url or 'Unknown'}",
            f"- **Reason:** {reason}{f' on {host}' if host else ''}",
            "- **Next Step:** Skip this URL and evaluate the next candidate URL, or write your final answer with the valid jobs already found.",
        ]
    )


_SOCIAL_NOISE_DOMAINS = (
    "instagram.com",
    "youtube.com",
    "youtu.be",
    "tiktok.com",
    "facebook.com",
    "pinterest.com",
)


def _is_social_noise_url(url: str) -> bool:
    """Return True if a web search result points to social/video noise rather than a job/career page."""
    host = (urlparse(url or "").netloc or "").lower()
    return any(domain in host for domain in _SOCIAL_NOISE_DOMAINS)


_ATS_HOST_HINTS = (
    "workable.com",
    "greenhouse.io",
    "lever.co",
    "ashbyhq.com",
    "smartrecruiters.com",
    "myworkdayjobs.com",
    "icims.com",
    "bamboohr.com",
    "rippling.com",
    "gem.com",
)
_AGGREGATOR_HOSTS = (
    "indeed.",
    "ziprecruiter.",
    "linkedin.",
    "glassdoor.",
    "naukri.",
    "wellfound.",
    "remoterocketship.",
    "applyx.",
    "foundit.",
    "monster.",
    "airtribe.",
    "simplyhired.",
)


def _get_url_priority_tier(url: str) -> int:
    """Rank search result URLs into Tier 1 (company/ATS), Tier 2 (direct board post), Tier 3 (listing page)."""
    raw = (url or "").strip()
    if not raw:
        return 3
    if is_aggregator_search_url(raw):
        return 3
    parsed = urlparse(raw)
    host = (parsed.netloc or "").lower()
    path = (parsed.path or "").lower()
    if any(ats in host for ats in _ATS_HOST_HINTS):
        return 1
    if not any(agg in host for agg in _AGGREGATOR_HOSTS) and any(
        seg in path for seg in ("/career", "/careers", "/jobs", "/job/", "/positions", "/openings")
    ):
        return 1
    return 2


def _supports_limit_param(tool: BaseTool) -> bool:
    """Return True if upstream MCP tool schema accepts a 'limit' parameter."""
    schema = getattr(tool, "args_schema", None)
    if schema is None:
        return False
    if isinstance(schema, dict):
        props = schema.get("properties") or {}
        return "limit" in props
    fields = getattr(schema, "model_fields", None) or getattr(schema, "__fields__", None)
    return bool(fields and "limit" in fields)


def _merge_skills_deduped(llm_skills: List[str], regex_skills: List[str]) -> List[str]:
    """Merge regex + 20B extracted skills while deduplicating by normalized token and filtering placeholders."""
    merged: List[str] = []
    seen: set[str] = set()
    for skill in _split_skill_items([*regex_skills, *llm_skills]):
        norm = _normalize_skill_token(skill)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        merged.append(skill)
    return merged


def _load_profile_for_match(profile_path: Optional[Path | str] = None) -> Optional[Dict[str, Any]]:
    """Load candidate profile only when explicitly configured via profile_path or JOB_PROFILE_PATH."""
    raw = str(profile_path) if profile_path is not None else os.getenv("JOB_PROFILE_PATH", "").strip()
    if not raw:
        return None
    p = Path(raw)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def normalize_tool_output(
    tool_name: str,
    raw_str: str,
    *,
    source_url: str = "",
    profile_path: Optional[Path | str] = None,
) -> str:
    """Normalize and trim tool outputs to keep token usage well within Groq rate limits."""
    text = raw_str

    if text.startswith("# **Aggregator / Search Listing Page") or text.startswith(_REJECT_SCRAPE_PREFIX):
        return text

    # Extract inner text if wrapped in MCP Content blocks
    if text.startswith("[{") and "'text'" in text:
        try:
            parsed_blocks = ast.literal_eval(text)
            if isinstance(parsed_blocks, list) and len(parsed_blocks) > 0 and "text" in parsed_blocks[0]:
                text = parsed_blocks[0]["text"]
        except Exception:
            pass

    # Handle structured JSON outputs
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            raw_items = data.get("results") or data.get("data") or data.get("web") or []
            if isinstance(raw_items, dict):
                raw_items = raw_items.get("web") or raw_items.get("results") or raw_items.get("news") or []
            if isinstance(raw_items, list) and raw_items:
                filtered_items = [
                    it
                    for it in raw_items
                    if isinstance(it, dict) and not _is_social_noise_url(str(it.get("url") or ""))
                ]
                ranked_source = filtered_items or [it for it in raw_items if isinstance(it, dict)]
                ranked_items = [
                    it
                    for _, it in sorted(
                        enumerate(ranked_source),
                        key=lambda pair: (_get_url_priority_tier(str(pair[1].get("url") or "")), pair[0]),
                    )
                ]
                top_items = ranked_items[:10]
                lines = [f"Found {len(top_items)} relevant results:"]
                for i, it in enumerate(top_items, 1):
                    title = it.get("title") or it.get("name") or "Unknown Title"
                    company = it.get("company") or it.get("employer") or ""
                    company_str = f" at {company}" if company else ""
                    location = it.get("location") or "Location not specified"
                    url = it.get("url") or ""
                    desc = (it.get("description") or it.get("snippet") or "")[:120].replace("\n", " ")
                    entry = f"{i}. {title}{company_str} ({location})\n   URL: {url}\n   Summary: {desc}..."
                    if is_aggregator_search_url(url):
                        entry += "\n   Note: Listing/search page (Tier 3) — only scrape if direct Tier 1/2 links above are exhausted (do NOT save this parent URL)."
                    lines.append(entry)
                return "\n".join(lines)
            elif isinstance(data.get("data"), dict) and isinstance(data["data"].get("markdown"), str):
                text = data["data"]["markdown"]
            elif "markdown" in data and data["markdown"]:
                text = str(data["markdown"])
            elif "summary" in data and data["summary"]:
                text = str(data["summary"])
            elif "text" in data and data["text"]:
                text = str(data["text"])
            elif "metadata" in data and isinstance(data["metadata"], dict):
                desc = data["metadata"].get("description") or data["metadata"].get("title") or ""
                if desc:
                    text = f"Job summary: {desc}"
    except Exception:
        pass

    # Extract direct job links BEFORE stripping markdown links (critical for aggregate listing pages)
    extracted_job_links = (
        _extract_direct_job_links_from_markdown(text, base_url=source_url)
        if tool_name == "firecrawl_scrape"
        else []
    )

    # Stage 1: Regex Border Sanitation (The Broom)
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    # Strip footer boilerplate (similar jobs, privacy policy, copyright)
    text = re.split(r"(?i)\n(?:##?\s*(?:similar jobs|about the company|privacy policy|why join))", text)[0]
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    noise_trimmed = _strip_universal_noise(text)
    clean_text = noise_trimmed[:6000] if tool_name == "firecrawl_scrape" else text[:5500]

    if tool_name == "firecrawl_scrape":
        blocked_reason = _detect_unavailable_or_blocked_jd(text)
        if blocked_reason:
            return _format_scrape_rejected(source_url, blocked_reason)

        url_is_aggregator = is_aggregator_search_url(source_url)
        # Stage 1.5: Full-JD deterministic regex extraction BEFORE truncation (0 LLM tokens)
        det = extract_job_details_regex(text)

        # Option A (Always Hybrid): run 20B on noise-trimmed JD for semantic skills + summary
        llm_parsed: Optional[ParsedJobDetails] = None
        if not url_is_aggregator:
            llm_parsed = extract_job_details_llm(noise_trimmed)

        if url_is_aggregator or (llm_parsed is not None and llm_parsed.is_aggregator_page):
            heading = llm_parsed.title if (llm_parsed and llm_parsed.title) else (det.title or "Job Search Results")
            lines = [
                f"# **Aggregator / Search Listing Page (DO NOT score or save this URL): {heading}**",
                f"- **Listing URL:** {source_url or 'Unknown'}",
            ]
            if extracted_job_links:
                lines.append("- **Direct Job Postings Found Inside:**")
                for idx, (job_label, job_url) in enumerate(extracted_job_links, 1):
                    lines.append(f"  {idx}. {job_label} | URL: {job_url}")
                lines.append("- **Next Step:** Scrape one or more of the direct job URLs above to read the full JD and evaluate it.")
            else:
                lines.append("- **Next Step:** No direct individual job links were exposed on this listing page. Search for or scrape a direct job posting URL instead.")
            return "\n".join(lines)

        # Merge full-JD regex facts with 20B semantic skills & summary
        if llm_parsed is not None and llm_parsed.title:
            merged_skills = _merge_skills_deduped(llm_parsed.required_skills or [], det.required_skills)
            parsed = ParsedJobDetails(
                title=llm_parsed.title or det.title,
                company=llm_parsed.company or det.company,
                location=llm_parsed.location or det.location,
                experience_years=(
                    det.experience_years if det.experience_years is not None else llm_parsed.experience_years
                ),
                experience_max_years=(
                    det.experience_max_years
                    if det.experience_max_years is not None
                    else llm_parsed.experience_max_years
                ),
                experience_level=llm_parsed.experience_level or det.experience_level,
                required_skills=merged_skills,
                summary=llm_parsed.summary,
                is_aggregator_page=False,
            )
        else:
            parsed = det

        if parsed and parsed.title:
            skills_str = ", ".join(parsed.required_skills) if parsed.required_skills else "None explicitly listed"
            if parsed.experience_years is not None and parsed.experience_max_years is not None:
                exp_str = f"{parsed.experience_years:g}–{parsed.experience_max_years:g} years"
            elif parsed.experience_years is not None:
                exp_str = f"{parsed.experience_years:g} years"
            else:
                exp_str = "Not explicitly stated"
            if parsed.experience_level:
                exp_str += f" ({parsed.experience_level})"

            spec_lines = [
                f"# **Job Specification: {parsed.title}**",
                *( [f"- **URL:** {source_url}"] if source_url else [] ),
                f"- **Company:** {parsed.company or 'Not specified'}",
                f"- **Location:** {parsed.location or 'Not specified'}",
                f"- **Experience Required:** {exp_str}",
                f"- **Required Technical Skills:** {skills_str}",
                f"- **Role Summary:** {parsed.summary}",
            ]

            profile = _load_profile_for_match(profile_path=profile_path)
            if profile is not None:
                scored = compute_deterministic_job_score(
                    title=parsed.title,
                    location=parsed.location,
                    experience_years=parsed.experience_years,
                    experience_max_years=parsed.experience_max_years,
                    experience_level=parsed.experience_level,
                    required_skills=parsed.required_skills,
                    profile=profile,
                )
                matched = scored["matched_skills"]
                missing = scored["missing_skills"]
                bd = scored["breakdown"]
                matched_disp = ", ".join(matched) if matched else "None"
                missing_disp = ", ".join(missing) if missing else "None"
                spec_lines.append(
                    f"- **Deterministic Skill Match (vs Candidate Profile):** Matched: {matched_disp} | Missing Required: {missing_disp}"
                )
                spec_lines.append(
                    f"- **Deterministic Match Score (Python Formula):** {scored['match_score']}/100 "
                    f"(Role: {bd['role']}/15, Experience: {bd['experience']}/15, Location: {bd['location']}/10, Skills: {bd['skills']}/60)"
                )

            return "\n".join(spec_lines)

    return clean_text


def wrap_cached_tool(
    tool: BaseTool,
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    profile_path: Optional[Path | str] = None,
) -> BaseTool:
    """Wraps an MCP tool with JSON fixture caching and compact schemas to prevent burning API credits."""
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_path(kwargs: Dict[str, Any]) -> Path:
        content = json.dumps({"tool": tool.name, "args": kwargs}, sort_keys=True, default=str)
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        slug = ""
        for key in ("query", "url", "q"):
            if key in kwargs:
                slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(kwargs[key]))[:25] + "_"
                break
        return fixtures_dir / f"{tool.name}_{slug}{digest}.json"

    async def _arun(**kwargs: Any) -> str:
        cache_file = _get_cache_path(kwargs)
        source_url = str(kwargs.get("url") or "")
        if cache_file.exists():
            print(f"  [CACHE HIT] Loaded fixture: {cache_file.name}")
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            res = data.get("result", "")
            return normalize_tool_output(
                tool.name,
                res,
                source_url=source_url,
                profile_path=profile_path,
            )

        print(f"  [CACHE MISS] Calling live tool {tool.name}...")
        invoke_kwargs = dict(kwargs)
        if tool.name in ("firecrawl_search", "jobs_search") and "limit" not in invoke_kwargs and _supports_limit_param(tool):
            invoke_kwargs["limit"] = 10
        try:
            raw_result = await tool.ainvoke(invoke_kwargs)
        except Exception as exc:
            if tool.name == "firecrawl_scrape":
                return _format_scrape_rejected(source_url, str(exc))
            raise
        raw_result_str = str(raw_result)

        # Normalize and trim to prevent token limits
        normalized_result = normalize_tool_output(
            tool.name,
            raw_result_str,
            source_url=source_url,
            profile_path=profile_path,
        )

        if not normalized_result.startswith(_REJECT_SCRAPE_PREFIX):
            cache_file.write_text(
                json.dumps({"tool": tool.name, "args": kwargs, "result": normalized_result}, indent=2),
                encoding="utf-8",
            )
            print(f"  [CACHE SAVED] Saved to: {cache_file.name}")
        return normalized_result

    def _run(**kwargs: Any) -> str:
        return asyncio.run(_arun(**kwargs))

    schema_tuple = TOOL_SCHEMAS.get(tool.name)
    args_schema = schema_tuple[0] if schema_tuple else tool.args_schema
    description = schema_tuple[1] if schema_tuple else tool.description

    return StructuredTool(
        name=tool.name,
        description=description,
        args_schema=args_schema,
        func=_run,
        coroutine=_arun,
    )


DEFAULT_FIRECRAWL_MCP_URL = "https://mcp.firecrawl.dev/v2/mcp"


def _build_offline_firecrawl_stubs() -> List[BaseTool]:
    """Fallback tools when neither FIRECRAWL_API_KEY nor npx is available (fixture cache replay only)."""
    stubs: List[BaseTool] = []
    for name, (schema, desc) in TOOL_SCHEMAS.items():
        async def _offline_coro(_tool_name: str = name, **kwargs: Any) -> str:
            raise RuntimeError(
                f"Live tool '{_tool_name}' unavailable without FIRECRAWL_API_KEY or matching fixture cache."
            )

        def _offline_func(_tool_name: str = name, **kwargs: Any) -> str:
            raise RuntimeError(
                f"Live tool '{_tool_name}' unavailable without FIRECRAWL_API_KEY or matching fixture cache."
            )

        stubs.append(
            StructuredTool(
                name=name,
                description=desc,
                args_schema=schema,
                func=_offline_func,
                coroutine=_offline_coro,
            )
        )
    return stubs


async def load_mcp_agent_tools(
    csv_path: Optional[Path | str] = None,
    include_csv_tools: bool = True,
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    target_firecrawl_tools: Optional[set[str]] = None,
    firecrawl_transport: Optional[str] = None,
    profile_path: Optional[Path | str] = None,
) -> List[BaseTool]:
    """Connect to Firecrawl MCP (Streamable HTTP by default) and JobStore FastMCP (stdio)."""
    api_key = os.getenv("FIRECRAWL_API_KEY", "").strip()
    requested_transport = (
        firecrawl_transport
        or os.getenv("FIRECRAWL_MCP_TRANSPORT", "streamable_http")
    ).strip().lower()
    firecrawl_url = os.getenv("FIRECRAWL_MCP_URL", DEFAULT_FIRECRAWL_MCP_URL).strip()

    needed_env_keys = {
        "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC",
        "TEMP", "TMP", "APPDATA", "LOCALAPPDATA", "HOME", "USERPROFILE", "NODE_PATH"
    }

    connections: Dict[str, Any] = {}
    offline_stubs: List[BaseTool] = []

    use_http = requested_transport in ("http", "streamable_http", "streamable-http")
    if use_http and api_key and not api_key.startswith("fc-your_"):
        logger.info("Connecting to Firecrawl MCP via Streamable HTTP (%s)", firecrawl_url)
        connections["firecrawl"] = {
            "transport": "streamable_http",
            "url": firecrawl_url,
            "headers": {"Authorization": f"Bearer {api_key}"},
        }
    else:
        npx_path = shutil.which("npx")
        if npx_path:
            mcp_env = {k: v for k, v in os.environ.items() if k.upper() in needed_env_keys}
            if api_key:
                mcp_env["FIRECRAWL_API_KEY"] = api_key
            logger.info("Connecting to Firecrawl MCP via stdio fallback (%s -y firecrawl-mcp)", npx_path)
            connections["firecrawl"] = {
                "transport": "stdio",
                "command": npx_path,
                "args": ["-y", "firecrawl-mcp"],
                "env": mcp_env,
            }
        else:
            logger.warning("FIRECRAWL_API_KEY missing and npx unavailable; using fixture-only stubs.")
            offline_stubs = _build_offline_firecrawl_stubs()

    if include_csv_tools:
        jobstore_env = {k: v for k, v in os.environ.items() if k.upper() in needed_env_keys}
        if csv_path:
            jobstore_env["JOB_CSV_PATH"] = str(csv_path)
        resolved_profile = str(profile_path) if profile_path else os.getenv("JOB_PROFILE_PATH", "").strip()
        if resolved_profile:
            jobstore_env["JOB_PROFILE_PATH"] = resolved_profile
        logger.info("Spawning JobStore FastMCP subprocess: %s -m jobsearchagent.mcp_jobstore_server (stdio)", sys.executable)
        connections["jobstore"] = {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "jobsearchagent.mcp_jobstore_server"],
            "env": jobstore_env,
        }

    raw_tools: List[BaseTool] = list(offline_stubs)
    if connections:
        client = MultiServerMCPClient(connections=connections)
        raw_tools.extend(await client.get_tools())

    if target_firecrawl_tools is None:
        target_firecrawl_tools = {"firecrawl_search", "firecrawl_scrape", "jobs_search"}

    tools: List[BaseTool] = []
    for t in raw_tools:
        if t.name in target_firecrawl_tools:
            tools.append(wrap_cached_tool(t, fixtures_dir=fixtures_dir, profile_path=profile_path))
        elif t.name in ("save_job_to_csv", "read_saved_jobs"):
            tools.append(t)

    return tools


async def load_firecrawl_mcp_tools(
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    target_tools: Optional[set[str]] = None,
) -> List[BaseTool]:
    """Backward-compatible loader for Firecrawl MCP tools only."""
    return await load_mcp_agent_tools(
        include_csv_tools=False,
        fixtures_dir=fixtures_dir,
        target_firecrawl_tools=target_tools,
    )
