"""PyMuPDF-based resume parser with layout-aware section detection and chunking."""

import re
import uuid
from collections import Counter
from typing import Dict, List, Tuple

import fitz  # PyMuPDF

from app.config import settings
from app.models import ChunkMetadata, DocumentSummary, ResumeChunk

# Canonical section header patterns ordered from most specific to general
SECTION_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (
        "skills",
        re.compile(
            r"^(?:technical\s+)?(?:skills|core\s+competencies|technologies|tech\s+stack|tools\s*(?:&|and)\s*technologies|proficiencies)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "experience",
        re.compile(
            r"^(?:work\s+experience|professional\s+experience|experience|employment(?:\s+history)?|career\s+history|internships?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "projects",
        re.compile(
            r"^(?:key\s+projects|personal\s+projects|academic\s+projects|selected\s+projects|projects|open\s+source)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "education",
        re.compile(
            r"^(?:education|academic\s+background|qualifications|degrees?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "certifications",
        re.compile(
            r"^(?:certifications?|licenses?|awards?|honors?|publications?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "summary",
        re.compile(
            r"^(?:summary|professional\s+summary|profile|about\s+me|objective|career\s+objective)\b",
            re.IGNORECASE,
        ),
    ),
]


def _classify_heading(line_text: str, is_prominent: bool) -> str | None:
    """Return canonical section name if line looks like a resume section header."""
    cleaned = re.sub(r"[:\-_|•]+$", "", line_text.strip()).strip()
    if not cleaned or len(cleaned) > 55 or len(cleaned.split()) > 6:
        return None

    for section_name, pattern in SECTION_PATTERNS:
        if pattern.match(cleaned):
            # Avoid misclassifying long narrative sentences unless prominent or short header
            if is_prominent or len(cleaned.split()) <= 4 or cleaned.isupper():
                return section_name
    return None


def _extract_lines_with_layout(pdf_bytes: bytes) -> Tuple[List[Tuple[int, str, bool]], int]:
    """Extract (page_num, line_text, is_prominent) tuples using PyMuPDF span font metadata."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page_count = len(doc)
    raw_lines: List[Tuple[int, str, float, bool]] = []
    font_sizes: List[float] = []

    try:
        for page_idx, page in enumerate(doc, start=1):
            page_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    text = "".join(span.get("text", "") for span in spans).strip()
                    if not text:
                        continue
                    max_size = max((span.get("size", 10.0) for span in spans), default=10.0)
                    is_bold = any(bool(span.get("flags", 0) & 16) for span in spans)
                    font_sizes.append(max_size)
                    raw_lines.append((page_idx, text, max_size, is_bold))
    finally:
        doc.close()

    if not font_sizes:
        return [], page_count

    sorted_sizes = sorted(font_sizes)
    median_size = sorted_sizes[len(sorted_sizes) // 2]

    lines_with_prominence: List[Tuple[int, str, bool]] = []
    for page_idx, text, size, is_bold in raw_lines:
        is_prominent = is_bold or size >= median_size * 1.12 or text.isupper()
        lines_with_prominence.append((page_idx, text, is_prominent))

    return lines_with_prominence, page_count


def _split_section_into_chunks(
    lines: List[Tuple[int, str]],
    max_chars: int,
    overlap_chars: int,
) -> List[Tuple[int, str]]:
    """Group lines into overlapping chunks, respecting bullet/line boundaries."""
    if not lines:
        return []

    chunks: List[Tuple[int, str]] = []
    current_lines: List[Tuple[int, str]] = []
    current_len = 0

    for page_num, line_text in lines:
        addition = len(line_text) + (1 if current_lines else 0)
        if current_lines and current_len + addition > max_chars:
            chunk_text = "\n".join(txt for _, txt in current_lines).strip()
            if chunk_text:
                chunks.append((current_lines[0][0], chunk_text))

            # Build small overlap tail from the end of current_lines
            overlap_lines: List[Tuple[int, str]] = []
            overlap_len = 0
            for prev_page, prev_txt in reversed(current_lines):
                if overlap_len + len(prev_txt) > overlap_chars:
                    break
                overlap_lines.insert(0, (prev_page, prev_txt))
                overlap_len += len(prev_txt) + 1

            current_lines = overlap_lines
            current_len = sum(len(t) + 1 for _, t in current_lines)

        current_lines.append((page_num, line_text))
        current_len += addition

    if current_lines:
        chunk_text = "\n".join(txt for _, txt in current_lines).strip()
        if chunk_text:
            chunks.append((current_lines[0][0], chunk_text))

    return chunks


def parse_resume_pdf(
    pdf_bytes: bytes,
    filename: str,
    doc_id: str | None = None,
    user_id: str = "default",
) -> Tuple[DocumentSummary, List[ResumeChunk]]:
    """Parse a PDF resume into section-tagged ResumeChunk objects and a DocumentSummary."""
    doc_id = doc_id or uuid.uuid4().hex[:12]
    lines, page_count = _extract_lines_with_layout(pdf_bytes)

    if not lines:
        raise ValueError(f"No extractable text found in '{filename}'. Ensure the PDF is not image-only.")

    # Segment lines into ordered section buckets while preserving contiguous sections
    section_segments: List[Tuple[str, List[Tuple[int, str]]]] = []
    current_section = "summary"
    current_bucket: List[Tuple[int, str]] = []

    for page_idx, text, is_prominent in lines:
        detected = _classify_heading(text, is_prominent)
        if detected:
            if current_bucket:
                section_segments.append((current_section, current_bucket))
            current_section = detected
            current_bucket = []
        else:
            current_bucket.append((page_idx, text))

    if current_bucket:
        section_segments.append((current_section, current_bucket))

    chunks: List[ResumeChunk] = []
    section_counts: Counter = Counter()
    chunk_counter = 0

    for section_name, section_lines in section_segments:
        split_items = _split_section_into_chunks(
            section_lines,
            max_chars=settings.CHUNK_MAX_CHARS,
            overlap_chars=settings.CHUNK_OVERLAP_CHARS,
        )
        for page_num, chunk_text in split_items:
            chunk_id = f"{doc_id}_{section_name}_{chunk_counter}"
            chunk_counter += 1
            section_counts[section_name] += 1
            chunks.append(
                ResumeChunk(
                    metadata=ChunkMetadata(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        user_id=user_id,
                        filename=filename,
                        section=section_name,
                        page=page_num,
                        chunk_index=chunk_counter - 1,
                        char_count=len(chunk_text),
                    ),
                    text=chunk_text,
                )
            )

    full_preview = " ".join(txt for _, txt, _ in lines[:12])[:260]
    summary = DocumentSummary(
        doc_id=doc_id,
        user_id=user_id,
        filename=filename,
        pages=page_count,
        total_chunks=len(chunks),
        section_counts=dict(section_counts),
        preview_text=full_preview,
    )
    return summary, chunks
