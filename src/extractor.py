import re
import unicodedata
import warnings
from dataclasses import dataclass
from pathlib import Path

warnings.filterwarnings("ignore", message=".*`fitz` API is deprecated.*")

import fitz  # PyMuPDF
from src.config import (
    ABSTRACT_END_EXACT, ABSTRACT_END_PREFIX, METHOD_END_EXTRA,
    SECTION_END_ALWAYS, SECTION_HEADINGS,
)


@dataclass
class Paper:
    paper_id: str
    filename: str
    title: str
    abstract: str
    methodology: str
    conclusion: str
    full_text: str
    # Default keeps pickles built before this field existed loadable.
    abstract_is_fallback: bool = False


_ARXIV_RE = re.compile(r"^arxiv:\d{4}\.\d{4,5}v\d+", re.IGNORECASE)

# ---------------------------------------------------------------- text cleaning
_ACCENTS = {"¨": "̈", "´": "́", "ˆ": "̂", "˜": "̃"}
_ACCENT_RE = re.compile("([¨´ˆ˜])\\s?([aeiouAEIOUnNcCyY])")


def normalize_text(s: str) -> str:
    """Repair broken diacritics ('Nathana¨el'), then NFKC (ligatures 'ﬁ' -> 'fi')."""
    s = _ACCENT_RE.sub(
        lambda m: unicodedata.normalize("NFC", m.group(2) + _ACCENTS[m.group(1)]), s)
    return unicodedata.normalize("NFKC", s)


def fix_spaced_small_caps(t: str) -> str:
    """'T RAIN S HORT , T EST' -> 'TRAIN SHORT, TEST'. Only when the pattern is clear."""
    toks = t.split()
    if len(toks) < 4:
        return t
    singles = [x for x in toks if len(x) == 1 and x.isupper() and x not in "AI"]
    if len(singles) < 3 or len(singles) / len(toks) < 0.15:
        return t
    t = re.sub(r"\b([A-Z]) (?=[A-Z]{2,}\b)", r"\1", t)
    t = re.sub(r"\s+([,:;.])", r"\1", t)
    t = re.sub(r"\s*-\s*", "-", t)
    return t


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
                    text = normalize_text(
                        " ".join(s.get("text", "") for s in spans)).strip()
                    if not text:
                        continue
                    size = max(s.get("size", 0) for s in spans)
                    bold = any("Bold" in s.get("font", "") for s in spans)
                    blocks.append({"text": text, "size": size, "bold": bold})
    finally:
        doc.close()
    return blocks


# ---------------------------------------------------------------- headings
_NUMBERING_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*|[ivxlcIVXLC]+)\s*[.):]?\s+")


def _normalize_heading(text: str) -> str:
    """Lowercase a line and strip leading section numbering ('1', '1.', 'II.')."""
    t = text.strip()
    t = _NUMBERING_RE.sub("", t, count=1) if len(t.split()) > 1 else t
    return t.lower().strip(" .:0123456789")


def _matches_end(text: str, exact, prefix=()) -> bool:
    norm = _normalize_heading(text)
    if not norm or len(norm) > 60:
        return False
    if norm in exact:
        return True
    return any(norm.startswith(p) for p in prefix)


def _is_abstract_end(text: str) -> bool:
    return _matches_end(text, ABSTRACT_END_EXACT, ABSTRACT_END_PREFIX)


def _heading_style(b: dict, body_size: float) -> bool:
    return b["size"] > body_size * 1.05 or (b["bold"] and len(b["text"].split()) <= 8)


def _body_size(blocks: list[dict]) -> float:
    sizes = [b["size"] for b in blocks if b["size"] > 0]
    return max(set(sizes), key=sizes.count) if sizes else 10.0


def _references_index(blocks: list[dict]) -> int:
    """Index of the 'References' heading (searched in the last 70% of the document)."""
    n = len(blocks)
    for i in range(int(n * 0.3), n):
        if _normalize_heading(blocks[i]["text"]) in ("references", "bibliography"):
            return i
    return n


def _find_section(blocks: list[dict], heading_aliases: list[str],
                  stop_at_abstract_end: bool = False,
                  end_exact=(), end_prefix=(), strict_start: bool = False) -> str:
    """Find a heading block matching an alias, return text until the next heading.

    stop_at_abstract_end: also stop at Introduction / Keywords / Index Terms.
    end_exact / end_prefix: extra heading texts that end the section.
    strict_start: only accept a start line that is an exact heading or is styled
        like one (avoids matching body or bibliography lines).
    """
    if not blocks:
        return ""
    body_size = _body_size(blocks)
    limit = _references_index(blocks)
    alts = "|".join(re.escape(a) for a in heading_aliases)
    inline_re = re.compile(rf"^\s*(?:\d+\.?\s*)?(?:{alts})\s*[-—–:.]\s*(\S.*)$", re.IGNORECASE)

    start_idx = None
    collected: list[str] = []
    for i, b in enumerate(blocks[:limit]):
        text = b["text"]
        low = text.lower().strip(" .:0123456789")
        norm = _normalize_heading(text)
        styled = _heading_style(b, body_size)
        if low and len(low) <= 40:
            exact = low in heading_aliases or norm in heading_aliases
            prefix = any(low.startswith(a) or norm.startswith(a) for a in heading_aliases)
            if exact or (prefix and (not strict_start or styled)):
                start_idx = i
                m = inline_re.match(text)
                if m and not exact:
                    collected.append(m.group(1))   # 'Abstract: We study ...' keeps the sentence
                break
        elif not strict_start or styled:
            m = inline_re.match(text)               # 'Abstract—We study ...' on one long line
            if m:
                start_idx = i
                collected.append(m.group(1))
                break
    if start_idx is None:
        return ""

    all_headings = {a for v in SECTION_HEADINGS.values() for a in v}
    for b in blocks[start_idx + 1:]:
        if stop_at_abstract_end and _is_abstract_end(b["text"]):
            break
        if (end_exact or end_prefix) and _matches_end(b["text"], end_exact, end_prefix):
            break
        low = b["text"].lower().strip(" .:0123456789")
        if _heading_style(b, body_size) and low in all_headings:
            break
        collected.append(b["text"])
        if sum(len(x) for x in collected) > 3000:   # safety cap
            break
    return _clean_text(" ".join(collected))


# ---------------------------------------------------------------- title
_AFFIL_RE = re.compile(
    r"\b(universit\w*|institute|department|laborator\w*|school of|college|inc\.?|ltd\.?|corporation)\b",
    re.IGNORECASE)
_BANNER_RE = re.compile(
    r"^(published|accepted|submitted|preprint|under review|proceedings|conference|arxiv|copyright)\b",
    re.IGNORECASE)


def _looks_like_authors(t: str) -> bool:
    if "@" in t or _AFFIL_RE.search(t) or re.search(r"[∗†‡]", t):
        return True
    if len(re.findall(r"\s\d(?:\s*,\s*\d)*\s*(?:,|$)", t)) >= 2:   # 'Name 1 , Name 2 ,'
        return True
    words = t.replace(",", " ").split()
    if t.count(",") >= 3 and words and sum(w[:1].isupper() for w in words) / len(words) >= 0.8:
        return True
    return False


def _guess_title(blocks: list[dict]) -> str:
    if not blocks:
        return ""

    def is_title_candidate(b: dict) -> bool:
        t = b["text"].strip()
        if not t or len(t.split()) < 3 or len(t) > 200:
            return False
        if _ARXIV_RE.match(t) or _BANNER_RE.match(t):
            return False
        if "@" in t or t.isdigit():
            return False
        return not _looks_like_authors(t)

    head = [b for b in blocks[:40] if is_title_candidate(b)]
    if not head:
        return ""

    idx = max(range(len(head)), key=lambda i: (head[i]["size"], len(head[i]["text"].split())))
    candidate = head[idx]
    parts = [candidate["text"]]

    # Extend over neighbouring lines of (nearly) the same size: titles wrap across lines.
    for nxt in head[idx + 1: idx + 4]:
        if abs(nxt["size"] - candidate["size"]) <= 0.5:
            parts.append(nxt["text"])
        else:
            break
    before = []
    for prv in reversed(head[max(0, idx - 3): idx]):
        if abs(prv["size"] - candidate["size"]) <= 0.5:
            before.insert(0, prv["text"])
        else:
            break

    title = re.sub(r"\s+", " ", " ".join(before + parts)).strip(" :.-")
    return fix_spaced_small_caps(title)


def extract_paper(pdf_path: Path) -> Paper:
    blocks = _extract_text_blocks(pdf_path)
    full_text = _clean_text(" ".join(b["text"] for b in blocks))

    title = _guess_title(blocks) or pdf_path.stem
    abstract = _find_section(blocks, SECTION_HEADINGS["abstract"], stop_at_abstract_end=True)
    methodology = _find_section(
        blocks, SECTION_HEADINGS["methodology"],
        end_exact=SECTION_END_ALWAYS + METHOD_END_EXTRA, strict_start=True)
    conclusion = _find_section(
        blocks, SECTION_HEADINGS["conclusion"],
        end_exact=SECTION_END_ALWAYS, strict_start=True)

    fallback = not abstract
    if fallback:
        abstract = full_text[:1500]

    return Paper(
        paper_id=pdf_path.stem,
        filename=pdf_path.name,
        title=title,
        abstract=abstract,
        methodology=methodology,
        conclusion=conclusion,
        full_text=full_text,
        abstract_is_fallback=fallback,
    )
