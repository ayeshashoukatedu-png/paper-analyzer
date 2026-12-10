"""Unit tests for abstract-boundary detection (issue C2).

These tests use synthetic text blocks and do not need PyMuPDF; if `fitz` is not
installed a stub module is injected so the pure-Python logic can be imported.
They do NOT replace validation on real PDFs.
"""
import sys
import types

try:
    import fitz  # noqa: F401
except ImportError:
    sys.modules["fitz"] = types.ModuleType("fitz")

from src.config import SECTION_HEADINGS
from src.extractor import _find_section, _is_abstract_end, _normalize_heading


def blk(text, size=10.0, bold=False):
    return {"text": text, "size": size, "bold": bold}


def abstract_of(blocks):
    return _find_section(blocks, SECTION_HEADINGS["abstract"], stop_at_abstract_end=True)


def test_stops_at_numbered_introduction():
    blocks = [
        blk("Abstract", 11, True),
        blk("We propose a faster attention layer."),
        blk("It scales linearly with length."),
        blk("1 Introduction", 11, True),
        blk("Transformers are widely used [1]."),
    ]
    out = abstract_of(blocks)
    assert "linearly" in out
    assert "Transformers are widely used" not in out
    assert "Introduction" not in out


def test_stops_at_plain_and_dotted_and_roman_introduction():
    for heading in ["Introduction", "1. Introduction", "I. INTRODUCTION", "1. INTRODUCTION", "2 Introduction"]:
        blocks = [blk("Abstract", 11, True), blk("Short abstract text."), blk(heading), blk("Body text here.")]
        out = abstract_of(blocks)
        assert out == "Short abstract text.", heading


def test_stops_at_keywords_and_index_terms():
    for line in ["Keywords: attention, transformers", "Index Terms—deep learning", "Key words: nlp", "CCS Concepts: Computing"]:
        blocks = [blk("Abstract", 11, True), blk("Abstract body."), blk(line), blk("More stuff.")]
        assert abstract_of(blocks) == "Abstract body.", line


def test_no_stop_marker_falls_back_to_existing_behavior():
    blocks = [blk("Abstract", 11, True), blk("Only abstract text."), blk("Method", 11, True), blk("Method body.")]
    assert abstract_of(blocks) == "Only abstract text."


def test_introduction_word_inside_sentence_does_not_stop():
    blocks = [
        blk("Abstract", 11, True),
        blk("We give an introduction to the problem and then solve it."),
        blk("Introduction of new losses helps."),
        blk("1 Introduction", 11, True),
    ]
    out = abstract_of(blocks)
    assert "give an introduction" in out and "Introduction of new losses" in out


def test_methodology_extraction_unchanged_by_abstract_markers():
    # methodology must still ignore the abstract-only stop list (C5 is a separate issue)
    blocks = [
        blk("3 Method", 11, True),
        blk("We define the model."),
        blk("Keywords: should not stop methodology"),
        blk("Still method text."),
        blk("Conclusion", 11, True),
    ]
    out = _find_section(blocks, SECTION_HEADINGS["methodology"])
    assert "Still method text." in out


def test_normalize_heading():
    assert _normalize_heading("1. Introduction") == "introduction"
    assert _normalize_heading("II. RELATED WORK") == "related work"
    assert _normalize_heading("Introduction") == "introduction"
    assert _normalize_heading("") == ""


def test_is_abstract_end_rejects_long_lines():
    assert not _is_abstract_end("Introduction " + "word " * 30)
    assert not _is_abstract_end("")
