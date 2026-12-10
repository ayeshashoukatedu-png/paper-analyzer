"""Measure extraction accuracy against arXiv ground truth.

bulk_download.py now writes data/metadata.jsonl (arXiv title + abstract per PDF).
This script runs the extractor on those PDFs and reports title match rate, abstract
word-overlap F1, and how often the extracted abstract still leaks into the
Introduction, each with a 95% interval.

Usage:  python -m eval.extraction_eval [--metadata data/metadata.jsonl]
"""
import argparse
import json
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from eval.metrics import bootstrap_ci, wilson_ci


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[^a-z0-9]", "", s)


def title_similarity(pred: str, gold: str) -> float:
    return SequenceMatcher(None, _norm(pred), _norm(gold)).ratio()


def abstract_f1(pred: str, gold: str) -> float:
    p = Counter(re.findall(r"[a-z0-9]+", pred.lower()))
    g = Counter(re.findall(r"[a-z0-9]+", gold.lower()))
    overlap = sum((p & g).values())
    if not overlap:
        return 0.0
    prec, rec = overlap / sum(p.values()), overlap / sum(g.values())
    return 2 * prec * rec / (prec + rec)


def run(metadata_path: Path, papers_dir: Path, title_threshold: float = 0.9) -> dict:
    from src.extractor import extract_paper
    rows = [json.loads(line) for line in metadata_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    title_ok, f1s, leaks, n = 0, [], 0, 0
    for r in rows:
        pdf = papers_dir / r["filename"]
        if not pdf.exists():
            continue
        paper = extract_paper(pdf)
        n += 1
        title_ok += title_similarity(paper.title, r["title"]) >= title_threshold
        f1s.append(abstract_f1(paper.abstract, r["abstract"]))
        leaks += bool(re.search(r"\bIntroduction\b", paper.abstract))
    t = wilson_ci(title_ok, n)
    a = bootstrap_ci(f1s)
    l = wilson_ci(leaks, n)
    out = {"n_papers": n,
           "title_match_rate": dict(zip(("value", "ci_low", "ci_high"), t)),
           "abstract_f1_mean": dict(zip(("value", "ci_low", "ci_high"), a)),
           "abstract_contains_introduction_rate": dict(zip(("value", "ci_low", "ci_high"), l))}
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="data/metadata.jsonl")
    ap.add_argument("--papers", default="data/papers")
    a = ap.parse_args()
    run(Path(a.metadata), Path(a.papers))
