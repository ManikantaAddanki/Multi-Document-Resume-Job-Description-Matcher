"""RAG pipeline orchestrator combining metadata-filtered FAISS search and LLM synthesis."""

from typing import Dict, List, Optional

from app.models import (
    CandidateScoreItem,
    MatchRequest,
    MatchResponse,
    RecruiterCompareRequest,
    RecruiterCompareResponse,
    RequirementMatch,
    RetrievalRequest,
    RetrievalResponse,
)
from app.services.embeddings import EmbeddingService
from app.services.llm_service import LLMService
from app.services.vector_store import FaissMetadataStore


class CareerMatcherService:
    """Coordinates document indexing, metadata-filtered retrieval, and JD match analysis."""

    def __init__(
        self,
        store: Optional[FaissMetadataStore] = None,
        embedder: Optional[EmbeddingService] = None,
        llm: Optional[LLMService] = None,
    ) -> None:
        self.store = store or FaissMetadataStore()
        self.embedder = embedder or EmbeddingService()
        self.llm = llm or LLMService()

    def set_runtime_api_key(self, api_key: Optional[str]) -> None:
        if api_key is not None:
            self.embedder.configure_api_key(api_key)
            self.llm.configure_api_key(api_key)

    def retrieve(self, req: RetrievalRequest, user_id: Optional[str] = None) -> RetrievalResponse:
        """Run standalone metadata-filtered semantic retrieval against indexed resume chunks."""
        query_vec = self.embedder.embed_texts([req.query], task_type="retrieval_query")[0]
        results = self.store.search(
            query_vector=query_vec,
            top_k=req.top_k,
            sections=req.sections,
            doc_ids=req.doc_ids,
            user_id=user_id,
        )
        user_docs = [d.doc_id for d in self.store.list_documents(user_id=user_id)]
        return RetrievalResponse(
            query=req.query,
            applied_sections=req.sections or ["all"],
            applied_doc_ids=req.doc_ids or user_docs,
            results=results,
        )

    def match_job_description(self, req: MatchRequest, user_id: Optional[str] = None) -> MatchResponse:
        """Execute full RAG pipeline: JD parsing -> metadata-filtered retrieval -> scoring -> generation."""
        user_chunks = self.store.get_chunks(user_id=user_id)
        if not user_chunks:
            raise ValueError("No resume documents are indexed yet. Upload at least one PDF resume first.")

        candidate_chunks = self.store.get_chunks(
            sections=req.sections, doc_ids=req.doc_ids, user_id=user_id
        )
        if not candidate_chunks:
            raise ValueError("No resume chunks match the selected document/section filters.")

        # 1. Parse Job Description into atomic requirements and skills
        requirements, jd_skills = self.llm.extract_jd_structure(req.job_description)
        req_texts = [r["text"] for r in requirements]
        req_vectors = self.embedder.embed_texts(req_texts, task_type="retrieval_query")

        # 2. Metadata-filtered semantic retrieval for each JD requirement
        requirement_matches: List[RequirementMatch] = []
        for idx, req_item in enumerate(requirements):
            category = req_item["category"]
            if req.sections:
                target_sections = req.sections
            elif category == "skills":
                target_sections = ["skills", "experience", "projects"]
            elif category == "projects":
                target_sections = ["projects", "experience"]
            else:
                target_sections = ["experience", "projects", "summary"]

            hits = self.store.search(
                query_vector=req_vectors[idx],
                top_k=req.top_k_per_requirement,
                sections=target_sections,
                doc_ids=req.doc_ids,
                user_id=user_id,
            )
            # Fallback to unfiltered (within user's doc_ids) if the candidate's PDF lacked that specific section
            if not hits:
                hits = self.store.search(
                    query_vector=req_vectors[idx],
                    top_k=req.top_k_per_requirement,
                    sections=req.sections,
                    doc_ids=req.doc_ids,
                    user_id=user_id,
                )

            best_sim = hits[0].similarity if hits else 0.0
            requirement_matches.append(
                RequirementMatch(
                    requirement=req_item["text"],
                    category=category,
                    best_similarity=best_sim,
                    matched_chunks=hits,
                )
            )

        # 3. Compute section-level semantic similarity scores via metadata filtering
        jd_vec = self.embedder.embed_texts([req.job_description[:2000]], task_type="retrieval_query")[0]
        section_scores: Dict[str, float] = {}
        for sec in ("skills", "experience", "projects", "education"):
            if req.sections and sec not in {s.lower() for s in req.sections}:
                continue
            sec_hits = self.store.search(
                query_vector=jd_vec,
                top_k=3,
                sections=[sec],
                doc_ids=req.doc_ids,
                user_id=user_id,
            )
            if sec_hits:
                avg_sim = sum(h.similarity for h in sec_hits) / len(sec_hits)
                section_scores[sec] = round(avg_sim * 100.0, 1)

        # 4. Generate Skill Gaps, Interview Questions, and Bullet Rewrites
        skill_gap, questions, rewrites, summary_rec = self.llm.generate_career_insights(
            job_description=req.job_description,
            jd_skills=jd_skills,
            requirement_matches=requirement_matches,
            candidate_chunks=candidate_chunks,
            num_questions=req.num_interview_questions,
            num_rewrites=req.num_bullet_rewrites,
        )

        # 5. Compute calibrated overall match score (60% semantic requirement similarity + 40% skill coverage)
        avg_req_sim = (
            sum(rm.best_similarity for rm in requirement_matches) / len(requirement_matches)
            if requirement_matches
            else 0.0
        )
        overall_score = round((avg_req_sim * 100.0 * 0.6) + (skill_gap.skill_coverage_pct * 0.4), 1)

        return MatchResponse(
            overall_match_score=min(100.0, max(0.0, overall_score)),
            section_scores=section_scores,
            embedding_backend=self.embedder.active_backend,
            llm_backend=self.llm.active_backend,
            requirement_matches=requirement_matches,
            skill_gap=skill_gap,
            interview_questions=questions,
            bullet_rewrites=rewrites,
            summary_recommendation=summary_rec,
        )

    def compare_candidates(
        self,
        req: RecruiterCompareRequest,
        user_id: Optional[str] = None,
    ) -> RecruiterCompareResponse:
        """Score and rank each candidate resume individually against the job description."""
        docs = self.store.list_documents(user_id=user_id)
        if req.doc_ids:
            doc_set = set(req.doc_ids)
            docs = [d for d in docs if d.doc_id in doc_set]
        if not docs:
            raise ValueError("No candidate resumes available to compare. Upload at least one PDF first.")

        requirements, jd_skills = self.llm.extract_jd_structure(req.job_description)
        req_vectors = self.embedder.embed_texts(
            [r["text"] for r in requirements], task_type="retrieval_query"
        )
        jd_vec = self.embedder.embed_texts([req.job_description[:2000]], task_type="retrieval_query")[0]

        ranked: List[CandidateScoreItem] = []
        for doc in docs:
            doc_chunks = self.store.get_chunks(
                sections=req.sections, doc_ids=[doc.doc_id], user_id=user_id
            )
            if not doc_chunks:
                continue

            best_sims: List[float] = []
            for idx, req_item in enumerate(requirements):
                target_sections = req.sections or (
                    ["skills", "experience", "projects"]
                    if req_item["category"] == "skills"
                    else ["experience", "projects", "summary"]
                )
                hits = self.store.search(
                    query_vector=req_vectors[idx],
                    top_k=1,
                    sections=target_sections,
                    doc_ids=[doc.doc_id],
                    user_id=user_id,
                )
                if not hits:
                    hits = self.store.search(
                        query_vector=req_vectors[idx],
                        top_k=1,
                        sections=req.sections,
                        doc_ids=[doc.doc_id],
                        user_id=user_id,
                    )
                best_sims.append(hits[0].similarity if hits else 0.0)

            section_scores: Dict[str, float] = {}
            for sec in ("skills", "experience", "projects", "education"):
                if req.sections and sec not in {s.lower() for s in req.sections}:
                    continue
                sec_hits = self.store.search(
                    query_vector=jd_vec,
                    top_k=3,
                    sections=[sec],
                    doc_ids=[doc.doc_id],
                    user_id=user_id,
                )
                if sec_hits:
                    section_scores[sec] = round(
                        (sum(h.similarity for h in sec_hits) / len(sec_hits)) * 100.0, 1
                    )

            gap = self.llm._compute_skill_gap(jd_skills, doc_chunks)
            avg_req_sim = sum(best_sims) / len(best_sims) if best_sims else 0.0
            overall = round((avg_req_sim * 100.0 * 0.6) + (gap.skill_coverage_pct * 0.4), 1)
            rec_note = (
                f"{gap.skill_coverage_pct}% skill coverage "
                f"({len(gap.matched_skills)} matched, {len(gap.missing_skills)} missing)."
            )

            ranked.append(
                CandidateScoreItem(
                    doc_id=doc.doc_id,
                    filename=doc.filename,
                    overall_match_score=min(100.0, max(0.0, overall)),
                    skill_coverage_pct=gap.skill_coverage_pct,
                    matched_skills=gap.matched_skills,
                    missing_skills=gap.missing_skills,
                    section_scores=section_scores,
                    summary_recommendation=rec_note,
                )
            )

        ranked.sort(key=lambda item: item.overall_match_score, reverse=True)
        return RecruiterCompareResponse(
            total_candidates=len(ranked),
            ranked_candidates=ranked,
        )
