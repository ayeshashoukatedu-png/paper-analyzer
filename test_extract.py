from pathlib import Path
from src.extractor import extract_paper
from src.config import PAPERS_DIR

pdfs = sorted(Path(PAPERS_DIR).glob("*.pdf"))
print(f"Found {len(pdfs)} PDFs")

if pdfs:
    paper = extract_paper(pdfs[0])
    print("\nTitle:", paper.title)
    print("Abstract (first 300 chars):", paper.abstract[:300])
    print("Method (first 300 chars):", paper.methodology[:300] or "[none]")