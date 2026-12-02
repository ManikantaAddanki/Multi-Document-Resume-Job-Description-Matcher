"""FastAPI entrypoint for the Multi-Document Resume & Job Description Matcher."""

from collections import Counter
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.models import (
    AdminOverviewResponse,
    AdminUserSummary,
    AuthResponse,
    DocumentListResponse,
    DocumentSummary,
    LoginRequest,
    MatchRequest,
    MatchResponse,
    RecruiterCompareRequest,
    RecruiterCompareResponse,
    RegisterRequest,
    RegisterResponse,
    RetrievalRequest,
    RetrievalResponse,
    ResumeChunk,
    RoleUpdateRequest,
    UploadResponse,
    UserPublic,
)
from app.services.auth_service import auth_service, get_current_user, require_roles
from app.services.matcher import CareerMatcherService
from app.services.pdf_parser import parse_resume_pdf

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title=settings.APP_TITLE, version=settings.APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

matcher_service = CareerMatcherService()

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_file))


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "embedding_backend": matcher_service.embedder.active_backend,
        "llm_backend": matcher_service.llm.active_backend,
        "indexed_documents": len(matcher_service.store.documents),
        "indexed_chunks": len(matcher_service.store.chunks),
    }


@app.post("/api/auth/register", response_model=RegisterResponse)
def register(req: RegisterRequest):
    """Create a new user account and prompt the user to sign in on the login page."""
    try:
        user = auth_service.register_user(
            full_name=req.full_name,
            email=req.email,
            password=req.password,
            role=req.role,
        )
    except ValueError as exc:
        status_code = 409 if "already exists" in str(exc).lower() else 400
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc

    return RegisterResponse(
        message="Account created successfully. Please sign in to continue.",
        user=user,
    )


@app.post("/api/auth/login", response_model=AuthResponse)
def login(req: LoginRequest):
    """Authenticate an existing user and return an access token."""
    try:
        user = auth_service.authenticate_user(email=req.email, password=req.password)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    token = auth_service.create_access_token(user)
    return AuthResponse(access_token=token, user=user)


@app.get("/api/auth/me", response_model=UserPublic)
def get_me(current_user: UserPublic = Depends(get_current_user)):
    """Return the currently authenticated user profile."""
    return current_user


@app.post("/api/resumes/upload", response_model=UploadResponse)
async def upload_resumes(
    files: List[UploadFile] = File(...),
    x_gemini_api_key: Optional[str] = Header(default=None),
    current_user: UserPublic = Depends(get_current_user),
):
    """Upload one or more PDF resumes, parse sections with PyMuPDF, and index into FAISS."""
    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one PDF file.")

    matcher_service.set_runtime_api_key(x_gemini_api_key)
    uploaded_summaries: List[DocumentSummary] = []

    for upload in files:
        filename = upload.filename or "resume.pdf"
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file '{filename}'. Only PDF files are accepted.",
            )

        pdf_bytes = await upload.read()
        if not pdf_bytes:
            raise HTTPException(status_code=400, detail=f"Uploaded file '{filename}' is empty.")

        try:
            summary, chunks = parse_resume_pdf(
                pdf_bytes=pdf_bytes,
                filename=filename,
                user_id=current_user.user_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse '{filename}': {exc}") from exc

        texts = [c.text for c in chunks]
        vectors = matcher_service.embedder.embed_texts(texts, task_type="retrieval_document")
        matcher_service.store.add_document(
            summary=summary,
            chunks=chunks,
            embeddings=vectors,
            embedding_backend=matcher_service.embedder.active_backend,
        )
        uploaded_summaries.append(summary)

    user_chunks = matcher_service.store.get_chunks(user_id=current_user.user_id)
    return UploadResponse(
        documents=uploaded_summaries,
        total_indexed_chunks=len(user_chunks),
        embedding_backend=matcher_service.embedder.active_backend,
    )


@app.get("/api/resumes", response_model=DocumentListResponse)
def list_resumes(current_user: UserPublic = Depends(get_current_user)):
    """Return all resume documents indexed by the authenticated user."""
    user_docs = matcher_service.store.list_documents(user_id=current_user.user_id)
    user_chunks = matcher_service.store.get_chunks(user_id=current_user.user_id)
    return DocumentListResponse(
        documents=user_docs,
        total_indexed_chunks=len(user_chunks),
        embedding_backend=matcher_service.embedder.active_backend,
    )


@app.get("/api/resumes/{doc_id}/chunks", response_model=List[ResumeChunk])
def get_document_chunks(
    doc_id: str,
    section: Optional[str] = None,
    current_user: UserPublic = Depends(get_current_user),
):
    """Inspect section-tagged chunks for a specific document owned by the user (or any doc for admin)."""
    doc = matcher_service.store.documents.get(doc_id)
    if not doc or (doc.user_id != current_user.user_id and current_user.role != "admin"):
        raise HTTPException(status_code=404, detail="Document not found.")
    sections = [section] if section else None
    return matcher_service.store.get_chunks(
        sections=sections,
        doc_ids=[doc_id],
        user_id=doc.user_id,
    )


@app.delete("/api/resumes/{doc_id}")
def delete_resume(
    doc_id: str,
    current_user: UserPublic = Depends(get_current_user),
):
    """Delete a single resume document belonging to the authenticated user."""
    removed = matcher_service.store.delete_document(doc_id, user_id=current_user.user_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found.")
    user_chunks = matcher_service.store.get_chunks(user_id=current_user.user_id)
    return {
        "deleted": doc_id,
        "total_indexed_chunks": len(user_chunks),
    }


@app.delete("/api/resumes")
def clear_resumes(current_user: UserPublic = Depends(get_current_user)):
    """Clear all indexed documents belonging to the authenticated user."""
    cleared = matcher_service.store.clear_user_documents(current_user.user_id)
    return {"status": "cleared", "deleted_documents": cleared, "total_indexed_chunks": 0}


@app.post("/api/retrieve", response_model=RetrievalResponse)
def retrieve_chunks(
    req: RetrievalRequest,
    x_gemini_api_key: Optional[str] = Header(default=None),
    current_user: UserPublic = Depends(get_current_user),
):
    """Run metadata-filtered semantic search across the user's indexed resume chunks."""
    matcher_service.set_runtime_api_key(x_gemini_api_key)
    return matcher_service.retrieve(req, user_id=current_user.user_id)


@app.post("/api/match", response_model=MatchResponse)
def match_job_description(
    req: MatchRequest,
    x_gemini_api_key: Optional[str] = Header(default=None),
    current_user: UserPublic = Depends(get_current_user),
):
    """Match the user's uploaded resumes against a target job description."""
    matcher_service.set_runtime_api_key(x_gemini_api_key)
    try:
        return matcher_service.match_job_description(req, user_id=current_user.user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- Recruiter / Hiring Manager Module ---

@app.post("/api/recruiter/compare", response_model=RecruiterCompareResponse)
def compare_candidates(
    req: RecruiterCompareRequest,
    x_gemini_api_key: Optional[str] = Header(default=None),
    current_user: UserPublic = Depends(require_roles("recruiter", "admin")),
):
    """Rank multiple uploaded candidate resumes side-by-side against a job description."""
    matcher_service.set_runtime_api_key(x_gemini_api_key)
    try:
        return matcher_service.compare_candidates(req, user_id=current_user.user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- Admin Module ---

@app.get("/api/admin/overview", response_model=AdminOverviewResponse)
def admin_overview(
    current_user: UserPublic = Depends(require_roles("admin")),
):
    """Return system-wide user, role, and indexed document metrics for administrators."""
    users = auth_service.list_users()
    all_docs = matcher_service.store.list_documents()
    doc_counts = Counter(d.user_id for d in all_docs)
    role_counts = Counter(u.role for u in users)

    user_summaries = [
        AdminUserSummary(
            user_id=u.user_id,
            full_name=u.full_name,
            email=u.email,
            role=u.role,
            created_at=u.created_at,
            document_count=doc_counts.get(u.user_id, 0),
        )
        for u in users
    ]

    return AdminOverviewResponse(
        total_users=len(users),
        role_counts=dict(role_counts),
        total_documents=len(all_docs),
        total_chunks=len(matcher_service.store.chunks),
        embedding_backend=matcher_service.embedder.active_backend,
        llm_backend=matcher_service.llm.active_backend,
        users=user_summaries,
        documents=all_docs,
    )


@app.patch("/api/admin/users/{user_id}/role", response_model=UserPublic)
def admin_update_user_role(
    user_id: str,
    req: RoleUpdateRequest,
    current_user: UserPublic = Depends(require_roles("admin")),
):
    """Update a user's role (candidate | recruiter | admin)."""
    if user_id == current_user.user_id and req.role.strip().lower() != "admin":
        raise HTTPException(status_code=400, detail="You cannot remove your own admin role.")
    try:
        return auth_service.update_user_role(user_id=user_id, new_role=req.role)
    except ValueError as exc:
        status_code = 404 if "not found" in str(exc).lower() else 400
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc


@app.delete("/api/admin/users/{user_id}")
def admin_delete_user(
    user_id: str,
    current_user: UserPublic = Depends(require_roles("admin")),
):
    """Delete a user account and remove their indexed resume documents."""
    if user_id == current_user.user_id:
        raise HTTPException(status_code=400, detail="You cannot delete your own active admin account.")
    deleted = auth_service.delete_user(user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="User not found.")
    removed_docs = matcher_service.store.clear_user_documents(user_id)
    return {"deleted_user_id": user_id, "removed_documents": removed_docs}


@app.delete("/api/admin/resumes/{doc_id}")
def admin_delete_resume(
    doc_id: str,
    current_user: UserPublic = Depends(require_roles("admin")),
):
    """Allow an administrator to remove any indexed document."""
    removed = matcher_service.store.delete_document(doc_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted_doc_id": doc_id, "total_chunks": len(matcher_service.store.chunks)}
