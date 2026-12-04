"""Tests for Profile Builder and Skill Verification."""

from jobsearchagent.profile_builder import (
    UserProfile,
    extract_text_from_file,
    validate_resume_text,
    verify_skills_in_resume,
)


def _sample_resume_text() -> str:
    return "\n".join(
        [
            "Alex Verma",
            "alex.verma@example.com | +91-9876543210 | linkedin.com/in/alexverma",
            "",
            "Objective",
            "AI Engineer building reliable LLM applications, RAG pipelines, and backend microservices in Python.",
            "",
            "S K I L L S",
            "Python, FastAPI, LangGraph, Docker, Qdrant, PostgreSQL, Git, pytest",
            "",
            "Internships",
            "AI Engineering Intern - Acme Labs (May 2025 - Dec 2025)",
            "- Designed multi-step LangGraph agents with tool deduplication, token rate limiting, and FastAPI endpoints.",
            "- Built semantic retrieval pipelines with Qdrant and BGE embeddings, reducing query latency across internal docs.",
            "- Added automated pytest test suites and Docker container packaging for production deployments.",
            "- Collaborated with product engineers to instrument latency and token telemetry across workflows.",
            "",
            "Projects",
            "Autonomous Job Agent | Python, FastAPI, MCP",
            "- Implemented dual MCP integrations for web search and deterministic CSV storage with threshold guardrails.",
            "- Evaluated extraction accuracy across benchmark resumes and added strict skill grounding validation.",
            "- Deployed containerized REST backend with health checks, CORS middleware, and structured error handling.",
            "",
            "Qualifications",
            "B.Tech in Computer Science and Engineering (2022 - 2026) - CGPA 8.4",
            "Relevant coursework in machine learning, distributed systems, databases, and natural language processing.",
        ]
    )


def test_verify_skills_exact_and_normalized() -> None:
    resume_text = """
    Software Engineer with experience in Python, PyTorch, LangChain, and Docker.
    Built high-throughput microservices using Node.js and FastAPI.
    Familiar with AWS (EC2, S3) and PostgreSQL.
    """

    skills_to_test = [
        "Python",
        "PyTorch",
        "LangChain",
        "Docker",
        "Node.js",
        "FastAPI",
        "AWS",
        "PostgreSQL",
        "Rust",  # Hallucinated / Not in resume
        "Kubernetes",  # Hallucinated / Not in resume
    ]

    verified, rejected = verify_skills_in_resume(skills_to_test, resume_text)

    # Check verified skills
    assert "Python" in verified
    assert "PyTorch" in verified
    assert "LangChain" in verified
    assert "Docker" in verified
    assert "Node.js" in verified
    assert "FastAPI" in verified
    assert "AWS" in verified
    assert "PostgreSQL" in verified

    # Check that hallucinated skills were rejected
    assert "Rust" in rejected
    assert "Kubernetes" in rejected


def test_user_profile_schema_defaults() -> None:
    profile = UserProfile(
        target_roles=["AI Engineer"],
        skills=["Python", "LangGraph"],
        years_experience=2.0,
        max_experience_years=4.0,
        locations=["Remote"],
    )

    data = profile.model_dump()
    assert data["target_roles"] == ["AI Engineer"]
    assert data["skills"] == ["Python", "LangGraph"]
    assert data["years_experience"] == 2.0
    assert data["max_experience_years"] == 4.0
    assert data["locations"] == ["Remote"]
    assert data["include_keywords"] == []
    assert data["exclude_keywords"] == []


def test_validate_resume_text_accepts_synonyms_and_spaced_headings() -> None:
    result = validate_resume_text(_sample_resume_text())
    assert result.is_valid is True
    assert result.status == "valid"
    assert set(result.matched_sections) >= {"summary", "skills", "experience", "projects", "education"}
    assert result.has_contact is True
    assert result.has_profile_link is True


def test_validate_resume_text_rejects_short_or_gibberish() -> None:
    res = validate_resume_text("atrangi kuch bhi text without resume sections", is_pdf=False)
    assert res.is_valid is False
    assert res.status == "not_a_resume"


def test_validate_resume_text_distinguishes_scanned_pdf() -> None:
    res = validate_resume_text("", is_pdf=True, has_pdf_images=True)
    assert res.is_valid is False
    assert res.status == "unreadable_scanned"
    assert "scanned" in res.reason.lower()


def test_validate_resume_text_rejects_missing_contact() -> None:
    no_contact = "\n".join(
        line for line in _sample_resume_text().splitlines() if "@" not in line and "+91" not in line
    )
    res = validate_resume_text(no_contact)
    assert res.is_valid is False
    assert res.status == "not_a_resume"
    assert "contact" in res.reason.lower()


def test_validate_resume_text_rejects_job_description() -> None:
    jd_text = "\n".join(
        [
            "Senior AI Engineer - Acme Corp",
            "Contact: careers@acme.com | +1-415-555-0199",
            "About the Role",
            "We are hiring an engineer. Apply now to join our platform team in building scalable APIs.",
            "Responsibilities",
            "- Design distributed LLM services and monitor production inference pipelines across regions.",
            "- Build tooling for evaluation, retrieval benchmarks, observability, and API integrations.",
            "- Partner with product managers and platform engineers on reliability, security, and deployment.",
            "Requirements",
            "- Experience with Python, FastAPI, Docker, Kubernetes, and distributed cloud infrastructure.",
            "Skills",
            "Python, FastAPI, Docker, Kubernetes, AWS, Terraform, OpenTelemetry, SQL, CI/CD, Linux",
            "Experience",
            "Three plus years building backend APIs and cloud-native services in production environments.",
            "Education",
            "Bachelor degree in Computer Science or equivalent practical industry engineering background.",
        ]
        + ["Additional job posting details about compensation and equal opportunity employer guidelines."] * 6
    )
    res = validate_resume_text(jd_text)
    assert res.is_valid is False
    assert res.status == "not_a_resume"
    assert "job description" in res.reason.lower()


def test_extract_text_from_tex_preserves_headings_and_email(tmp_path) -> None:
    tex_path = tmp_path / "resume.tex"
    tex_body = (
        r"""
\documentclass{article}
\begin{document}
\textbf{Kavya Test} \\
\href{mailto:kavya@example.com}{kavya@example.com} | +91-9876543210 | \href{https://github.com/kavyatest}{GitHub}
\section{SUMMARY}
AI Engineer building agent systems, retrieval pipelines, and REST APIs in Python and FastAPI.
\section{SKILLS}
Python, FastAPI, LangGraph, Docker, Qdrant, PostgreSQL, Git, pytest
\section{EXPERIENCE}
\begin{itemize}
\item Built autonomous multi-step agents and MCP servers in Python with automated test coverage and structured telemetry.
\item Implemented deterministic validation, structured parsing, retry-safe HTTP connectors, and container deployments in Docker.
\item Measured evaluation metrics and benchmarked retrieval latency across production workflows using Qdrant and BGE embeddings.
\item Instrumented API latency, token consumption, and cache hit counters across multi-turn human-in-the-loop agent runs.
\end{itemize}
\section{PROJECTS}
\begin{itemize}
\item Created an end-to-end resume extraction and matching pipeline with FastAPI and React UI deployed on AWS EC2.
\item Added human-in-the-loop checkpoints and SQLite persistence across container restarts with GitHub Actions CI/CD verification.
\item Engineered CSV export guardrails enforcing score thresholds, URL deduplication, and atomic file writes on disk.
\end{itemize}
\section{EDUCATION}
B.Tech in Computer Science and Engineering (2022 - 2026) with coursework in machine learning, databases, algorithms, and distributed systems.
\end{document}
"""
    )
    tex_path.write_text(tex_body, encoding="utf-8")
    extracted = extract_text_from_file(tex_path)
    assert "SKILLS" in extracted
    assert "EXPERIENCE" in extracted
    assert "kavya@example.com" in extracted
    result = validate_resume_text(extracted)
    assert result.is_valid is True
    assert set(result.matched_sections) >= {"summary", "skills", "experience", "projects", "education"}
