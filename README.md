# Multi-Document Resume & Job Description Matcher (AI Career Assistant)

An end-to-end **RAG-powered AI Career Assistant** built with **FastAPI**, **PyMuPDF**, **FAISS**, **Gemini API** (with automatic local deterministic fallback), and a clean **HTML/CSS/JS** dashboard.

## Features
- **Multi-Document PDF Ingestion (PyMuPDF)**: Upload one or multiple resume/portfolio PDFs. Uses font/layout heuristics and header matching to tag chunks by section (`skills`, `experience`, `projects`, `education`, `summary`, `certifications`).
- **Metadata-Filtered Vector Search (FAISS)**: Stores L2-normalized chunk embeddings in `faiss.IndexFlatIP` (exact cosine similarity) and applies native `faiss.IDSelectorArray` pre-filtering by `section` and `doc_id`.
- **Job Description Matching & Skill Gap Analysis**: Breaks a pasted JD into atomic requirements, retrieves matching resume evidence per section, computes section-level and overall fit scores, and categorizes skills into *Matched*, *Partial*, and *Missing*.
- **Tailored Interview Questions & Bullet Rewrites**: Generates grounded technical, behavioral, and gap-probing interview questions and rewrites resume bullets to align with the target role without fabricating experience.

## Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Configure Gemini API key**:
   Copy `.env.example` to `.env` and add your `GEMINI_API_KEY` (or paste it in the UI header). Without a key, the app runs seamlessly using its built-in 384-d local semantic embedder and heuristic analyzer.

3. **Start the server**:
   ```bash
   python -m uvicorn app.main:app --reload --port 8000
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

4. **Run tests**:
   ```bash
   python -m pytest -v
   ```
