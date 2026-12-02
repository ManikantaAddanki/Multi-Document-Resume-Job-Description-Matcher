"""Pydantic schemas for authentication, resume ingestion, retrieval, and JD matching."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


VALID_ROLES = {"candidate", "recruiter", "admin"}


class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)
    role: str = Field(default="candidate")


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=1, max_length=128)


class UserPublic(BaseModel):
    user_id: str
    full_name: str
    email: str
    role: str = "candidate"
    created_at: str


class RegisterResponse(BaseModel):
    message: str
    user: UserPublic


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserPublic


class RoleUpdateRequest(BaseModel):
    role: str


class AdminUserSummary(BaseModel):
    user_id: str
    full_name: str
    email: str
    role: str
    created_at: str
    document_count: int


class CandidateScoreItem(BaseModel):
    doc_id: str
    filename: str
    overall_match_score: float
    skill_coverage_pct: float
    matched_skills: List[str]
    missing_skills: List[str]
    section_scores: Dict[str, float]
    summary_recommendation: str


class RecruiterCompareRequest(BaseModel):
    job_description: str = Field(..., min_length=20)
    doc_ids: Optional[List[str]] = None
    sections: Optional[List[str]] = None


class RecruiterCompareResponse(BaseModel):
    total_candidates: int
    ranked_candidates: List[CandidateScoreItem]


class ChunkMetadata(BaseModel):
    chunk_id: str
    doc_id: str
    user_id: str = "default"
    filename: str
    section: str  # skills | experience | projects | education | summary | certifications | other
    page: int
    chunk_index: int
    char_count: int


class ResumeChunk(BaseModel):
    metadata: ChunkMetadata
    text: str


class DocumentSummary(BaseModel):
    doc_id: str
    user_id: str = "default"
    filename: str
    pages: int
    total_chunks: int
    section_counts: Dict[str, int]
    preview_text: str


class AdminOverviewResponse(BaseModel):
    total_users: int
    role_counts: Dict[str, int]
    total_documents: int
    total_chunks: int
    embedding_backend: str
    llm_backend: str
    users: List[AdminUserSummary]
    documents: List[DocumentSummary]


class UploadResponse(BaseModel):
    documents: List[DocumentSummary]
    total_indexed_chunks: int
    embedding_backend: str


class DocumentListResponse(BaseModel):
    documents: List[DocumentSummary]
    total_indexed_chunks: int
    embedding_backend: str


class RetrievalRequest(BaseModel):
    query: str = Field(..., min_length=2)
    sections: Optional[List[str]] = None
    doc_ids: Optional[List[str]] = None
    top_k: int = Field(default=6, ge=1, le=30)


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    section: str
    page: int
    similarity: float
    text: str


class RetrievalResponse(BaseModel):
    query: str
    applied_sections: List[str]
    applied_doc_ids: List[str]
    results: List[RetrievedChunk]


class MatchRequest(BaseModel):
    job_description: str = Field(..., min_length=20)
    doc_ids: Optional[List[str]] = None
    sections: Optional[List[str]] = None
    top_k_per_requirement: int = Field(default=3, ge=1, le=10)
    num_interview_questions: int = Field(default=6, ge=2, le=15)
    num_bullet_rewrites: int = Field(default=4, ge=1, le=10)


class RequirementMatch(BaseModel):
    requirement: str
    category: str  # skills | experience | projects | general
    best_similarity: float
    matched_chunks: List[RetrievedChunk]


class SkillGapAnalysis(BaseModel):
    matched_skills: List[str]
    partial_skills: List[str]
    missing_skills: List[str]
    skill_coverage_pct: float


class InterviewQuestion(BaseModel):
    question: str
    category: str  # technical | behavioral | gap_probe
    rationale: str
    grounded_section: str


class BulletRewrite(BaseModel):
    doc_id: str
    filename: str
    section: str
    original_bullet: str
    rewritten_bullet: str
    target_keywords_added: List[str]


class MatchResponse(BaseModel):
    overall_match_score: float
    section_scores: Dict[str, float]
    embedding_backend: str
    llm_backend: str
    requirement_matches: List[RequirementMatch]
    skill_gap: SkillGapAnalysis
    interview_questions: List[InterviewQuestion]
    bullet_rewrites: List[BulletRewrite]
    summary_recommendation: str
