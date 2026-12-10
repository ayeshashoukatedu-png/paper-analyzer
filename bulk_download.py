import json
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

SAVE_DIR = Path("data/papers")
SAVE_DIR.mkdir(parents=True, exist_ok=True)
METADATA_PATH = Path("data/metadata.jsonl")   # arXiv title/abstract = ground truth for eval

QUERY = 'cat:cs.AI OR cat:cs.CL OR cat:cs.LG'
MAX_RESULTS = 150
DELAY_SECONDS = 3            # arXiv API terms of use ask for >= 3 s between requests
MAX_PDF_BYTES = 50_000_000

safe_query = urllib.parse.quote(QUERY)
url = (f"https://export.arxiv.org/api/query?search_query={safe_query}"
       f"&start=0&max_results={MAX_RESULTS}")

print(f"Fetching metadata for {MAX_RESULTS} papers...")

headers = {'User-Agent': 'Mozilla/5.0 (PaperAnalyzer/1.0)'}

try:
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    root = ET.fromstring(response.content.decode('utf-8'))
except Exception as e:
    print(f"Failed to fetch metadata: {e}")
    raise SystemExit(1)

ns = {'atom': 'http://www.w3.org/2005/Atom'}
count = 0
records = []

for entry in root.findall('atom:entry', ns):
    title_el = entry.find('atom:title', ns)
    if title_el is None or not (title_el.text or "").strip():
        continue
    title = " ".join(title_el.text.split())
    summary_el = entry.find('atom:summary', ns)
    abstract = " ".join((summary_el.text or "").split()) if summary_el is not None else ""
    id_el = entry.find('atom:id', ns)
    arxiv_id = (id_el.text or "").rsplit("/abs/", 1)[-1] if id_el is not None else ""

    pdf_url = None
    for link in entry.findall('atom:link', ns):
        if link.attrib.get('title') == 'pdf':
            pdf_url = link.attrib.get('href')
            break
    if not pdf_url:
        continue
    pdf_url = pdf_url.replace("http://", "https://", 1)

    safe_title = "".join(c for c in title if c.isalnum() or c in " -_")[:60]
    filename = SAVE_DIR / f"{safe_title}.pdf"

    if not filename.exists():
        try:
            print(f"Downloading ({count+1}): {title[:50]}...")
            pdf_response = requests.get(pdf_url, headers=headers, timeout=30)
            pdf_response.raise_for_status()
            body = pdf_response.content
            # Validate: real PDF header, plausible size
            if body[:5] == b"%PDF-" and 10_000 < len(body) <= MAX_PDF_BYTES:
                filename.write_bytes(body)
                count += 1
            else:
                print("  -> Skipped (not a valid/plausible PDF)")
            time.sleep(DELAY_SECONDS)
        except Exception as e:
            print(f"  -> Failed: {e}")

    if filename.exists():
        records.append({"filename": filename.name, "arxiv_id": arxiv_id,
                        "title": title, "abstract": abstract})

if records:
    METADATA_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                             encoding="utf-8")
    print(f"Wrote ground-truth metadata for {len(records)} papers to {METADATA_PATH}")

print(f"✅ Finished! Downloaded {count} new papers.")
