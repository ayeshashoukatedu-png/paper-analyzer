import re
import warnings
from pathlib import Path
from dataclasses import dataclass

warnings.filterwarnings("ignore", message=".*`fitz` API is deprecated.*")

import fitz  # PyMuPDF
from src.config import SECTION_HEADINGS


@dataclass
class Paper:
    paper_id: str
    filename: str
    title: str
    abstract: str
    methodology: str
    conclusion: str
    full_text: str


_ARXIV_RE = re.compile(r"^arxiv:\d{4}\.\d{4,5}v\d+", re.IGNORECASE)


def _clean_text(text: str) -> str:
    text = re.sub(r"-\s*\n\s*", "", text)          # de-hyphenate line breaks
    text = re.sub(r"\s+", " ", text)               # collapse whitespace
    return text.strip()


def _extract_text_blocks(pdf_path: Path) -> list[dict]:
    """Return list of {text, size, bold} text-line blocks across all pages."""
    doc = fitz.open(pdf_path)
    blocks = []
    try:
        for page in doc:
            d = page.get_text("dict")
            for block in d.get("blocks", []):
                if block.get("type") != 0:         # skip images
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    if not spans:
                        continue
                    text = " ".join(s.get("text", "") for s in spans).strip()
                    if not text:
                        continue
                    size = max(s.get("size", 0) for s in spans)
                    bold = any("Bold" in s.get("font", "") for s in spans)
                    blocks.append({"text": text, "size": size, "bold": bold})
    finally:
        doc.close()
    return blocks


def _find_section(blocks: list[dict], heading_aliases: list[str]) -> str:
    """Find a heading block matching an alias, return text until next heading."""
    start_idx = None
    for i, b in enumerate(blocks):
        low = b["text"].lower().strip(" .:0123456789")
        if not low or len(low) > 40:
            continue
        if any(low == alias or low.startswith(alias) for alias in heading_aliases):
            start_idx = i
            break
    if start_idx is None:
        return ""

    # Estimate body font size = most common size in the document
    sizes = [b["size"] for b in blocks if b["size"] > 0]
    body_size = max(set(sizes), key=sizes.count) if sizes else 10.0

    # All known heading aliases (any section), for stop detection
    all_headings = {a for v in SECTION_HEADINGS.values() for a in v}

    collected: list[str] = []
    for b in blocks[start_idx + 1:]:
        low = b["text"].lower().strip(" .:0123456789")
        is_heading = (
            b["size"] > body_size * 1.05
            or (b["bold"] and len(b["text"].split()) <= 8)
        )
        if is_heading and low in all_headings:
            break
        collected.append(b["text"])
        if sum(len(x) for x in collected) > 3000:   # safety cap
            break
    return _clean_text(" ".join(collected))


def _guess_title(blocks: list[dict]) -> str:
    if not blocks:
        return ""

    def is_title_candidate(b: dict) -> bool:
        t = b["text"].strip()
        if not t or len(t.split()) < 3:
            return False
        if _ARXIV_RE.match(t):
            return False
        if "@" in t:
            return False
        if t.isdigit():
            return False
        return True

    head = [b for b in blocks[:40] if is_title_candidate(b)]
    if not head:
        return ""

    idx = max(range(len(head)), key=lambda i: (head[i]["size"], len(head[i]["text"].split())))
    candidate = head[idx]
    title_parts = [candidate["text"]]

    # Extend with following lines that share (nearly) the same font size
    # to recover titles split across multiple PDF text lines.
    for nxt in head[idx + 1: idx + 4]:
        if abs(nxt["size"] - candidate["size"]) <= 0.5:
            title_parts.append(nxt["text"])
        else:
            break

    title = re.sub(r"\s+", " ", " ".join(title_parts)).strip(" :.-")
    return title


def extract_paper(pdf_path: Path) -> Paper:
    blocks = _extract_text_blocks(pdf_path)
    full_text = _clean_text(" ".join(b["text"] for b in blocks))

    title = _guess_title(blocks) or pdf_path.stem
    abstract = _find_section(blocks, SECTION_HEADINGS["abstract"])
    methodology = _find_section(blocks, SECTION_HEADINGS["methodology"])
    conclusion = _find_section(blocks, SECTION_HEADINGS["conclusion"])

    if not abstract:
        abstract = full_text[:1500]

    return Paper(
        paper_id=pdf_path.stem,
        filename=pdf_path.name,
        title=title,
        abstract=abstract,
        methodology=methodology,
        conclusion=conclusion,
        full_text=full_text,
    )