"""End-to-end tests for Auth, PyMuPDF parsing, FAISS metadata filtering, and FastAPI endpoints."""

import fitz
import pytest
from fastapi.testclient import TestClient

from app.main import app, matcher_service
from app.services.auth_service import auth_service
from app.services.pdf_parser import parse_resume_pdf


def _make_sample_pdf(sections: dict) -> bytes:
    """Create an in-memory PDF resume using PyMuPDF for deterministic testing."""
    doc = fitz.open()
    page = doc.new_page()
    y = 50
    page.insert_text((50, y), "Alex Rivera - Senior Backend & AI Engineer", fontsize=15)
    y += 28

    for heading, lines in sections.items():
        page.insert_text((50, y), heading.upper(), fontsize=13)
        y += 20
        for line in lines:
            page.insert_text((60, y), line, fontsize=10)
            y += 16
        y += 10

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path):
    """Isolate FAISS index and SQLite user DB per test."""
    matcher_service.store.index_dir = tmp_path / "faiss"
    matcher_service.store.index_dir.mkdir(parents=True, exist_ok=True)
    matcher_service.store.clear()

    auth_service.db_path = tmp_path / "users.db"
    auth_service._init_db()
    yield
    matcher_service.store.clear()


def test_pdf_parser_detects_sections_and_metadata():
    pdf_bytes = _make_sample_pdf(
        {
            "Skills": [
                "Python, FastAPI, FAISS, PyMuPDF, PostgreSQL, Docker, REST API",
            ],
            "Work Experience": [
                "- Built multi-document RAG microservices with FastAPI and FAISS vector search.",
                "- Reduced P95 retrieval latency by 42% using metadata pre-filtering.",
            ],
            "Projects": [
                "- Career Copilot: PDF resume parser using PyMuPDF and Gemini embeddings.",
            ],
            "Education": [
                "B.S. in Computer Science, State University",
            ],
        }
    )

    summary, chunks = parse_resume_pdf(pdf_bytes, filename="alex_resume.pdf", user_id="user1")
    assert summary.filename == "alex_resume.pdf"
    assert summary.user_id == "user1"
    assert summary.pages == 1
    assert summary.total_chunks >= 4
    assert {"skills", "experience", "projects", "education"}.issubset(
        {c.metadata.section for c in chunks}
    )


def test_auth_user_isolation_and_matching_pipeline():
    client = TestClient(app)

    # Unauthenticated requests must be rejected
    assert client.get("/api/resumes").status_code == 401

    # Register user A
    reg_a = client.post(
        "/api/auth/register",
        json={
            "full_name": "Alex Rivera",
            "email": "alex@example.com",
            "password": "password123",
        },
    )
    assert reg_a.status_code == 200
    token_a = reg_a.json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    # Duplicate email fails with 409
    dup = client.post(
        "/api/auth/register",
        json={
            "full_name": "Alex Duplicate",
            "email": "alex@example.com",
            "password": "password123",
        },
    )
    assert dup.status_code == 409

    # Login succeeds and /api/auth/me returns user profile
    login_a = client.post(
        "/api/auth/login",
        json={"email": "alex@example.com", "password": "password123"},
    )
    assert login_a.status_code == 200
    assert client.get("/api/auth/me", headers=headers_a).json()["email"] == "alex@example.com"

    # Upload 2 PDFs as user A
    resume_pdf = _make_sample_pdf(
        {
            "Skills": ["Python, FastAPI, FAISS, PyMuPDF, Docker, pytest, PostgreSQL"],
            "Work Experience": [
                "- Engineered a production RAG backend using FastAPI and FAISS cosine search.",
                "- Implemented PDF ingestion pipelines with PyMuPDF and automated pytest coverage.",
            ],
            "Projects": [
                "- Built a Resume Matcher comparing job descriptions against resume sections.",
            ],
        }
    )
    portfolio_pdf = _make_sample_pdf(
        {
            "Projects": [
                "- Open-source vector search benchmark comparing ChromaDB and FAISS latency.",
            ],
        }
    )

    upload_resp = client.post(
        "/api/resumes/upload",
        headers=headers_a,
        files=[
            ("files", ("resume_main.pdf", resume_pdf, "application/pdf")),
            ("files", ("portfolio_extra.pdf", portfolio_pdf, "application/pdf")),
        ],
    )
    assert upload_resp.status_code == 200
    up_data = upload_resp.json()
    assert len(up_data["documents"]) == 2

    # Register user B and verify user B cannot see user A's resumes
    reg_b = client.post(
        "/api/auth/register",
        json={
            "full_name": "Jordan Lee",
            "email": "jordan@example.com",
            "password": "password456",
        },
    )
    assert reg_b.status_code == 200
    headers_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}"}
    assert len(client.get("/api/resumes", headers=headers_b).json()["documents"]) == 0

    # Metadata-filtered retrieval for user A: ONLY "projects" section
    ret_resp = client.post(
        "/api/retrieve",
        headers=headers_a,
        json={
            "query": "vector search benchmark ChromaDB FAISS",
            "sections": ["projects"],
            "top_k": 5,
        },
    )
    assert ret_resp.status_code == 200
    ret_data = ret_resp.json()
    assert len(ret_data["results"]) >= 1
    assert all(r["section"] == "projects" for r in ret_data["results"])

    # Full Job Description Match for user A
    jd = """
    Senior Backend & RAG Engineer
    Responsibilities:
    - Build RAG pipelines with Python, FastAPI, FAISS, and PyMuPDF.
    - Implement metadata filtering and vector search evaluation with pytest.
    - Deploy containerized APIs using Docker and Kubernetes on AWS.
    Required Skills:
    Python, FastAPI, FAISS, PyMuPDF, Docker, Kubernetes, AWS, pytest
    """
    match_resp = client.post("/api/match", headers=headers_a, json={"job_description": jd})
    assert match_resp.status_code == 200
    match_data = match_resp.json()

    assert 0 <= match_data["overall_match_score"] <= 100
    assert "Python" in match_data["skill_gap"]["matched_skills"]
    assert "Kubernetes" in match_data["skill_gap"]["missing_skills"]
    assert len(match_data["interview_questions"]) == 6
    assert len(match_data["bullet_rewrites"]) >= 1

    # User B cannot delete User A's document
    doc_id = up_data["documents"][0]["doc_id"]
    assert client.delete(f"/api/resumes/{doc_id}", headers=headers_b).status_code == 404

    # User A deletes their own document
    assert client.delete(f"/api/resumes/{doc_id}", headers=headers_a).status_code == 200
    assert len(client.get("/api/resumes", headers=headers_a).json()["documents"]) == 1
