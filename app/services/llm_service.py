"""LLM synthesis service using Gemini API with structured deterministic offline fallback."""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings
from app.models import (
    BulletRewrite,
    InterviewQuestion,
    RequirementMatch,
    ResumeChunk,
    RetrievedChunk,
    SkillGapAnalysis,
)

try:
    import google.generativeai as genai
except ImportError:  # pragma: no cover
    genai = None

# Common technical & role skill vocabulary for reliable local skill extraction
KNOWN_SKILLS = [
    "python", "java", "javascript", "typescript", "go", "rust", "c++", "c#", "sql", "nosql",
    "fastapi", "django", "flask", "react", "next.js", "node.js", "express", "spring boot",
    "pytorch", "tensorflow", "scikit-learn", "pandas", "numpy", "langchain", "llamaindex",
    "rag", "llm", "llms", "generative ai", "nlp", "machine learning", "deep learning",
    "chromadb", "faiss", "pinecone", "weaviate", "qdrant", "pgvector",
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "kafka",
    "docker", "kubernetes", "terraform", "aws", "gcp", "azure", "ci/cd", "github actions",
    "git", "linux", "rest api", "graphql", "microservices", "distributed systems",
    "pymupdf", "pdf", "ocr", "prompt engineering", "fine-tuning", "evaluation",
    "unit testing", "pytest", "observability", "mlops", "agile", "system design",
    "gemini", "openai", "anthropic", "hugging face", "transformers",
]

ACTION_VERBS = [
    "Architected",
    "Engineered",
    "Spearheaded",
    "Delivered",
    "Optimized",
    "Designed",
    "Implemented",
]


def _extract_json_block(raw_text: str) -> Any:
    """Parse JSON from LLM output, stripping optional markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


class LLMService:
    """Handles JD parsing, skill gap analysis, interview questions, and bullet rewriting."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = (api_key or settings.GEMINI_API_KEY or "").strip()
        self._model_name = settings.GEMINI_CHAT_MODEL
        self._gemini_failed = False

    def configure_api_key(self, api_key: Optional[str]) -> None:
        cleaned = (api_key or "").strip()
        if cleaned and cleaned != self._api_key:
            self._api_key = cleaned
            self._gemini_failed = False

    @property
    def active_backend(self) -> str:
        if self._api_key and genai is not None and not self._gemini_failed:
            return f"gemini ({self._model_name})"
        return "local-heuristic-analyzer"

    def _generate_json(self, prompt: str) -> Optional[Dict[str, Any]]:
        if not (self._api_key and genai is not None and not self._gemini_failed):
            return None
        try:
            genai.configure(api_key=self._api_key)
            model = genai.GenerativeModel(
                model_name=self._model_name,
                generation_config={"response_mime_type": "application/json", "temperature": 0.25},
            )
            response = model.generate_content(prompt)
            return _extract_json_block(response.text)
        except Exception:
            self._gemini_failed = True
            return None

    def extract_jd_structure(self, job_description: str) -> Tuple[List[Dict[str, str]], List[str]]:
        """Extract categorized requirements and explicit skills from a job description."""
        prompt = f"""
You are a technical recruiter parsing a job description.
Extract:
1. "requirements": 5 to 10 concise atomic job requirements, each with:
   - "text": the requirement statement
   - "category": one of "skills", "experience", "projects"
2. "skills": list of 6 to 18 specific technical tools, languages, frameworks, or domain skills explicitly requested.

Return strict JSON:
{{"requirements": [{{"text": "...", "category": "skills|experience|projects"}}], "skills": ["..."]}}

Job Description:
{job_description}
"""
        parsed = self._generate_json(prompt)
        if parsed and isinstance(parsed.get("requirements"), list) and isinstance(parsed.get("skills"), list):
            reqs = [
                {
                    "text": str(item.get("text", "")).strip(),
                    "category": item.get("category", "experience")
                    if item.get("category") in {"skills", "experience", "projects"}
                    else "experience",
                }
                for item in parsed["requirements"]
                if str(item.get("text", "")).strip()
            ]
            skills = [str(s).strip() for s in parsed["skills"] if str(s).strip()]
            if reqs:
                return reqs[:10], list(dict.fromkeys(skills))[:20]

        return self._local_extract_jd_structure(job_description)

    def _local_extract_jd_structure(self, job_description: str) -> Tuple[List[Dict[str, str]], List[str]]:
        lines = [
            re.sub(r"^[\s•\-\*\d\.\)]+", "", ln).strip()
            for ln in job_description.splitlines()
        ]
        lines = [ln for ln in lines if len(ln) >= 18]

        if len(lines) < 3:
            sentences = re.split(r"(?<=[.!?])\s+", job_description.strip())
            lines = [s.strip() for s in sentences if len(s.strip()) >= 18]

        requirements: List[Dict[str, str]] = []
        for ln in lines[:10]:
            lower = ln.lower()
            if any(k in lower for k in ("skill", "proficient", "knowledge of", "stack", "familiarity", "python", "sql", "api", "framework")):
                cat = "skills"
            elif any(k in lower for k in ("project", "portfolio", "built", "prototype", "open source", "system")):
                cat = "projects"
            else:
                cat = "experience"
            requirements.append({"text": ln[:240], "category": cat})

        if not requirements:
            requirements = [{"text": job_description.strip()[:240], "category": "experience"}]

        jd_lower = job_description.lower()
        found_skills: List[str] = []
        for skill in KNOWN_SKILLS:
            pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
            if re.search(pattern, jd_lower):
                found_skills.append(skill.title() if len(skill) > 3 else skill.upper())

        # Also pull capitalized tech tokens (e.g. FastAPI, ChromaDB, PyMuPDF)
        for token in re.findall(r"\b[A-Z][A-Za-z0-9\+\.#\-]{1,18}\b", job_description):
            if token.lower() not in {"the", "and", "for", "with", "you", "will", "our", "are", "this", "that", "experience", "required", "preferred", "responsibilities", "requirements", "skills", "qualifications"}:
                if token.lower() not in {s.lower() for s in found_skills}:
                    found_skills.append(token)

        return requirements, found_skills[:18]

    def generate_career_insights(
        self,
        job_description: str,
        jd_skills: List[str],
        requirement_matches: List[RequirementMatch],
        candidate_chunks: List[ResumeChunk],
        num_questions: int,
        num_rewrites: int,
    ) -> Tuple[SkillGapAnalysis, List[InterviewQuestion], List[BulletRewrite], str]:
        """Produce skill gap analysis, tailored interview questions, and rewritten resume bullets."""
        local_gap = self._compute_skill_gap(jd_skills, candidate_chunks)

        # Gather highest-relevance chunks + candidate experience/project bullets for grounding
        seen_ids = set()
        top_evidence: List[RetrievedChunk] = []
        for rm in requirement_matches:
            for ch in rm.matched_chunks:
                if ch.chunk_id not in seen_ids:
                    seen_ids.add(ch.chunk_id)
                    top_evidence.append(ch)

        evidence_text = "\n\n".join(
            f"[{ch.filename} | section={ch.section} | doc_id={ch.doc_id} | sim={ch.similarity}]\n{ch.text}"
            for ch in top_evidence[:12]
        )
        exp_proj_chunks = [
            c for c in candidate_chunks if c.metadata.section in {"experience", "projects"}
        ][:8]
        rewrite_source_text = "\n\n".join(
            f"[doc_id={c.metadata.doc_id} | filename={c.metadata.filename} | section={c.metadata.section}]\n{c.text}"
            for c in exp_proj_chunks
        )

        prompt = f"""
You are an expert AI Career Assistant and technical hiring manager.
Analyze the candidate's retrieved resume evidence against the Job Description.

Rules:
- NEVER fabricate experience, metrics, or tools the candidate did not use when rewriting bullets.
- Ground every interview question in specific resume claims or identified skill gaps.
- Return valid JSON matching this exact schema:
{{
  "matched_skills": ["..."],
  "partial_skills": ["..."],
  "missing_skills": ["..."],
  "interview_questions": [
    {{
      "question": "...",
      "category": "technical|behavioral|gap_probe",
      "rationale": "...",
      "grounded_section": "skills|experience|projects|general"
    }}
  ],
  "bullet_rewrites": [
    {{
      "doc_id": "...",
      "filename": "...",
      "section": "experience|projects",
      "original_bullet": "...",
      "rewritten_bullet": "...",
      "target_keywords_added": ["..."]
    }}
  ],
  "summary_recommendation": "2-3 sentence actionable fit assessment and next steps."
}}

Generate exactly {num_questions} interview_questions and up to {num_rewrites} bullet_rewrites.

Job Description:
{job_description}

Extracted JD Skills: {jd_skills}
Preliminary Skill Gap: matched={local_gap.matched_skills}, partial={local_gap.partial_skills}, missing={local_gap.missing_skills}

Retrieved Resume Evidence (Metadata-Filtered):
{evidence_text}

Candidate Experience & Project Chunks for Rewriting:
{rewrite_source_text}
"""
        parsed = self._generate_json(prompt)
        if parsed:
            try:
                matched = [str(x) for x in parsed.get("matched_skills", local_gap.matched_skills)]
                partial = [str(x) for x in parsed.get("partial_skills", local_gap.partial_skills)]
                missing = [str(x) for x in parsed.get("missing_skills", local_gap.missing_skills)]
                total = max(1, len(matched) + len(partial) + len(missing))
                coverage = round(((len(matched) + 0.5 * len(partial)) / total) * 100.0, 1)

                skill_gap = SkillGapAnalysis(
                    matched_skills=matched,
                    partial_skills=partial,
                    missing_skills=missing,
                    skill_coverage_pct=coverage,
                )

                questions = [
                    InterviewQuestion(
                        question=str(q.get("question", "")).strip(),
                        category=q.get("category", "technical")
                        if q.get("category") in {"technical", "behavioral", "gap_probe"}
                        else "technical",
                        rationale=str(q.get("rationale", "")).strip(),
                        grounded_section=str(q.get("grounded_section", "experience")).strip(),
                    )
                    for q in parsed.get("interview_questions", [])[:num_questions]
                    if str(q.get("question", "")).strip()
                ]

                rewrites = [
                    BulletRewrite(
                        doc_id=str(b.get("doc_id", "unknown")),
                        filename=str(b.get("filename", "resume.pdf")),
                        section=str(b.get("section", "experience")),
                        original_bullet=str(b.get("original_bullet", "")).strip(),
                        rewritten_bullet=str(b.get("rewritten_bullet", "")).strip(),
                        target_keywords_added=[str(k) for k in b.get("target_keywords_added", [])],
                    )
                    for b in parsed.get("bullet_rewrites", [])[:num_rewrites]
                    if str(b.get("original_bullet", "")).strip() and str(b.get("rewritten_bullet", "")).strip()
                ]

                summary_rec = str(parsed.get("summary_recommendation", "")).strip()
                if questions and summary_rec:
                    return skill_gap, questions, rewrites, summary_rec
            except Exception:
                pass

        return self._local_generate_insights(
            jd_skills=jd_skills,
            skill_gap=local_gap,
            requirement_matches=requirement_matches,
            candidate_chunks=candidate_chunks,
            num_questions=num_questions,
            num_rewrites=num_rewrites,
        )

    def _compute_skill_gap(
        self, jd_skills: List[str], candidate_chunks: List[ResumeChunk]
    ) -> SkillGapAnalysis:
        full_resume_text = " \n ".join(c.text.lower() for c in candidate_chunks)
        skills_section_text = " \n ".join(
            c.text.lower() for c in candidate_chunks if c.metadata.section == "skills"
        )

        matched: List[str] = []
        partial: List[str] = []
        missing: List[str] = []

        for skill in jd_skills:
            sk_lower = skill.lower().strip()
            pattern = r"(?<![a-z0-9])" + re.escape(sk_lower) + r"(?![a-z0-9])"
            if re.search(pattern, skills_section_text) or re.search(pattern, full_resume_text):
                matched.append(skill)
            else:
                # Check partial overlap on multi-word skills
                parts = [p for p in re.split(r"[\s/\-]+", sk_lower) if len(p) >= 3]
                if parts and any(p in full_resume_text for p in parts):
                    partial.append(skill)
                else:
                    missing.append(skill)

        total = max(1, len(matched) + len(partial) + len(missing))
        coverage = round(((len(matched) + 0.5 * len(partial)) / total) * 100.0, 1)
        return SkillGapAnalysis(
            matched_skills=matched,
            partial_skills=partial,
            missing_skills=missing,
            skill_coverage_pct=coverage,
        )

    def _local_generate_insights(
        self,
        jd_skills: List[str],
        skill_gap: SkillGapAnalysis,
        requirement_matches: List[RequirementMatch],
        candidate_chunks: List[ResumeChunk],
        num_questions: int,
        num_rewrites: int,
    ) -> Tuple[SkillGapAnalysis, List[InterviewQuestion], List[BulletRewrite], str]:
        questions: List[InterviewQuestion] = []

        # 1. Technical questions grounded in matched skills & top retrieved chunks
        for rm in requirement_matches[:2]:
            top_ch = rm.matched_chunks[0] if rm.matched_chunks else None
            section = top_ch.section if top_ch else rm.category
            snippet = (top_ch.text[:110].replace("\n", " ") + "...") if top_ch else "your listed background"
            questions.append(
                InterviewQuestion(
                    question=(
                        f"Regarding '{rm.requirement[:95]}', walk me through the architecture, "
                        f"trade-offs, and measurable impact behind '{snippet}'."
                    ),
                    category="technical",
                    rationale=f"Verifies depth on high-relevance JD requirement (similarity {rm.best_similarity:.2f}).",
                    grounded_section=section,
                )
            )

        # 2. Gap-probing questions for missing/partial skills
        for gap_skill in (skill_gap.missing_skills + skill_gap.partial_skills)[:2]:
            questions.append(
                InterviewQuestion(
                    question=(
                        f"The target role emphasizes {gap_skill}, which is limited or missing in your resume. "
                        f"What transferable experience do you have, and how would you ramp up on {gap_skill} in your first 30 days?"
                    ),
                    category="gap_probe",
                    rationale=f"Probes identified skill gap: {gap_skill}.",
                    grounded_section="skills",
                )
            )

        # 3. Behavioral questions grounded in projects/experience
        proj_or_exp = [c for c in candidate_chunks if c.metadata.section in {"experience", "projects"}]
        if proj_or_exp:
            first = proj_or_exp[0]
            questions.append(
                InterviewQuestion(
                    question=(
                        f"In {first.metadata.filename} ({first.metadata.section} section), describe a critical bottleneck "
                        f"or failure mode you encountered and how you resolved it under delivery constraints."
                    ),
                    category="behavioral",
                    rationale="Evaluates debugging, ownership, and production engineering judgment.",
                    grounded_section=first.metadata.section,
                )
            )

        while len(questions) < num_questions:
            idx = len(questions)
            focus_skill = jd_skills[idx % len(jd_skills)] if jd_skills else "system reliability"
            questions.append(
                InterviewQuestion(
                    question=f"How do you design automated evaluation, testing, and monitoring when working with {focus_skill}?",
                    category="technical",
                    rationale="Tests production readiness and engineering rigor.",
                    grounded_section="experience",
                )
            )

        # Rewrite bullets from experience & projects chunks
        rewrites: List[BulletRewrite] = []
        target_kws = skill_gap.matched_skills[:4] or jd_skills[:4]
        for chunk in proj_or_exp:
            if len(rewrites) >= num_rewrites:
                break
            candidate_lines = [
                re.sub(r"^[\s•\-\*]+", "", ln).strip()
                for ln in chunk.text.splitlines()
                if len(ln.strip()) >= 28
            ]
            for line in candidate_lines:
                if len(rewrites) >= num_rewrites:
                    break
                # Avoid picking plain header lines like "Company | 2023 - 2025"
                if "|" in line and len(line.split()) <= 7:
                    continue
                verb = ACTION_VERBS[len(rewrites) % len(ACTION_VERBS)]
                matched_in_line = [kw for kw in target_kws if kw.lower() in line.lower()]
                suggested_kw = [kw for kw in target_kws if kw.lower() not in line.lower()][:2]
                core = line[0].lower() + line[1:] if len(line) > 1 else line
                if line.split()[0].lower().rstrip("ed") in {v.lower().rstrip("ed") for v in ACTION_VERBS}:
                    rewritten = line.rstrip(".")
                else:
                    rewritten = f"{verb} {core.rstrip('.')}"
                if suggested_kw:
                    rewritten += f", aligning delivery with {', '.join(suggested_kw)} best practices and measurable reliability outcomes."
                else:
                    rewritten += ", delivering measurable improvements in performance, maintainability, and latency."

                rewrites.append(
                    BulletRewrite(
                        doc_id=chunk.metadata.doc_id,
                        filename=chunk.metadata.filename,
                        section=chunk.metadata.section,
                        original_bullet=line,
                        rewritten_bullet=rewritten,
                        target_keywords_added=suggested_kw or matched_in_line,
                    )
                )

        summary = (
            f"Candidate matches {skill_gap.skill_coverage_pct}% of extracted JD skills "
            f"({len(skill_gap.matched_skills)} matched, {len(skill_gap.partial_skills)} partial, "
            f"{len(skill_gap.missing_skills)} missing). "
            + (
                f"Prioritize highlighting {', '.join(skill_gap.matched_skills[:3])} and preparing ramp-up examples for {', '.join(skill_gap.missing_skills[:3])}."
                if skill_gap.missing_skills
                else "Strong alignment across core requirements; focus interview prep on quantifiable system impact."
            )
        )

        return skill_gap, questions[:num_questions], rewrites[:num_rewrites], summary
