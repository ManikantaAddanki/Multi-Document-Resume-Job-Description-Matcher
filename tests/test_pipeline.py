"""End-to-end tests for Auth, Role Modules (Candidate/Recruiter/Admin), PyMuPDF, and FAISS."""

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


def test_auth_registration_redirect_and_three_role_modules():
    client = TestClient(app)

    # Unauthenticated requests must be rejected
    assert client.get("/api/resumes").status_code == 401

    # Invalid role rejected
    bad_role = client.post(
        "/api/auth/register",
        json={
            "full_name": "Bad Role",
            "email": "bad@example.com",
            "password": "password123",
            "role": "superuser",
        },
    )
    assert bad_role.status_code == 400

    # Register Candidate — must NOT auto-issue access_token (user must sign in next)
    reg_cand = client.post(
        "/api/auth/register",
        json={
            "full_name": "Alex Rivera",
            "email": "alex@example.com",
            "password": "password123",
            "role": "candidate",
        },
    )
    assert reg_cand.status_code == 200
    reg_body = reg_cand.json()
    assert "access_token" not in reg_body
    assert reg_body["user"]["role"] == "candidate"
    assert "sign in" in reg_body["message"].lower()

    # Duplicate email fails with 409
    dup = client.post(
        "/api/auth/register",
        json={
            "full_name": "Alex Duplicate",
            "email": "alex@example.com",
            "password": "password123",
            "role": "candidate",
        },
    )
    assert dup.status_code == 409

    # Login Candidate
    login_cand = client.post(
        "/api/auth/login",
        json={"email": "alex@example.com", "password": "password123"},
    )
    assert login_cand.status_code == 200
    cand_headers = {"Authorization": f"Bearer {login_cand.json()['access_token']}"}
    assert client.get("/api/auth/me", headers=cand_headers).json()["role"] == "candidate"

    # Candidate is blocked from Recruiter and Admin modules
    jd = """
    Senior Backend & RAG Engineer
    Responsibilities:
    - Build RAG pipelines with Python, FastAPI, FAISS, and PyMuPDF.
    - Implement metadata filtering and vector search evaluation with pytest.
    - Deploy containerized APIs using Docker and Kubernetes on AWS.
    Required Skills:
    Python, FastAPI, FAISS, PyMuPDF, Docker, Kubernetes, AWS, pytest
    """
    assert client.post("/api/recruiter/compare", headers=cand_headers, json={"job_description": jd}).status_code == 403
    assert client.get("/api/admin/overview", headers=cand_headers).status_code == 403

    # Upload 2 PDFs as Candidate and run standard match + metadata-filtered search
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

    upload_cand = client.post(
        "/api/resumes/upload",
        headers=cand_headers,
        files=[
            ("files", ("resume_main.pdf", resume_pdf, "application/pdf")),
            ("files", ("portfolio_extra.pdf", portfolio_pdf, "application/pdf")),
        ],
    )
    assert upload_cand.status_code == 200
    assert len(upload_cand.json()["documents"]) == 2

    ret_resp = client.post(
        "/api/retrieve",
        headers=cand_headers,
        json={"query": "vector search benchmark ChromaDB FAISS", "sections": ["projects"], "top_k": 5},
    )
    assert ret_resp.status_code == 200
    assert all(r["section"] == "projects" for r in ret_resp.json()["results"])

    match_resp = client.post("/api/match", headers=cand_headers, json={"job_description": jd})
    assert match_resp.status_code == 200
    assert "Python" in match_resp.json()["skill_gap"]["matched_skills"]
    assert "Kubernetes" in match_resp.json()["skill_gap"]["missing_skills"]

    # Register & Login Recruiter
    assert client.post(
        "/api/auth/register",
        json={
            "full_name": "Jordan Recruiter",
            "email": "recruiter@example.com",
            "password": "password456",
            "role": "recruiter",
        },
    ).status_code == 200
    rec_token = client.post(
        "/api/auth/login",
        json={"email": "recruiter@example.com", "password": "password456"},
    ).json()["access_token"]
    rec_headers = {"Authorization": f"Bearer {rec_token}"}

    # Recruiter sees 0 docs initially (isolated from Candidate)
    assert len(client.get("/api/resumes", headers=rec_headers).json()["documents"]) == 0

    # Recruiter uploads 2 candidate PDFs and ranks them
    strong_pdf = resume_pdf
    weak_pdf = _make_sample_pdf({"Skills": ["Excel, Word, PowerPoint"]})
    assert client.post(
        "/api/resumes/upload",
        headers=rec_headers,
        files=[
            ("files", ("strong_candidate.pdf", strong_pdf, "application/pdf")),
            ("files", ("junior_candidate.pdf", weak_pdf, "application/pdf")),
        ],
    ).status_code == 200

    cmp_resp = client.post(
        "/api/recruiter/compare",
        headers=rec_headers,
        json={"job_description": jd},
    )
    assert cmp_resp.status_code == 200
    ranked = cmp_resp.json()["ranked_candidates"]
    assert len(ranked) == 2
    assert ranked[0]["filename"] == "strong_candidate.pdf"
    assert ranked[0]["overall_match_score"] > ranked[1]["overall_match_score"]
    assert client.get("/api/admin/overview", headers=rec_headers).status_code == 403

    # Register & Login Admin
    assert client.post(
        "/api/auth/register",
        json={
            "full_name": "Site Admin",
            "email": "admin@example.com",
            "password": "adminpassword",
            "role": "admin",
        },
    ).status_code == 200
    admin_login = client.post(
        "/api/auth/login",
        json={"email": "admin@example.com", "password": "adminpassword"},
    ).json()
    admin_headers = {"Authorization": f"Bearer {admin_login['access_token']}"}
    admin_id = admin_login["user"]["user_id"]

    overview = client.get("/api/admin/overview", headers=admin_headers)
    assert overview.status_code == 200
    ov_data = overview.json()
    assert ov_data["total_users"] == 3
    assert ov_data["total_documents"] == 4

    # Admin promotes candidate to recruiter
    cand_id = reg_body["user"]["user_id"]
    promote = client.patch(
        f"/api/admin/users/{cand_id}/role",
        headers=admin_headers,
        json={"role": "recruiter"},
    )
    assert promote.status_code == 200
    assert promote.json()["role"] == "recruiter"

    # Admin cannot self-delete
    assert client.delete(f"/api/admin/users/{admin_id}", headers=admin_headers).status_code == 400

    # Admin deletes candidate user and cleans up their 2 docs
    del_user = client.delete(f"/api/admin/users/{cand_id}", headers=admin_headers)
    assert del_user.status_code == 200
    assert del_user.json()["removed_documents"] == 2
