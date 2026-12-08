import requests
import urllib.parse
import xml.etree.ElementTree as ET
import time
from pathlib import Path
import os

SAVE_DIR = Path("data/papers")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Let's target 150 papers to be safe on memory
QUERY = 'cat:cs.AI OR cat:cs.CL OR cat:cs.LG' 
MAX_RESULTS = 150 

safe_query = urllib.parse.quote(QUERY)
url = f'http://export.arxiv.org/api/query?search_query={safe_query}&start=0&max_results={MAX_RESULTS}'

print(f"Fetching metadata for {MAX_RESULTS} papers...")

headers = {'User-Agent': 'Mozilla/5.0 (PaperAnalyzer/1.0)'}

try:
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    root = ET.fromstring(response.content.decode('utf-8'))
except Exception as e:
    print(f"Failed to fetch metadata: {e}")
    exit(1)

ns = {'atom': 'http://www.w3.org/2005/Atom'}
count = 0

for entry in root.findall('atom:entry', ns):
    title = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
    pdf_url = None
    for link in entry.findall('atom:link', ns):
        if link.attrib.get('title') == 'pdf':
            pdf_url = link.attrib.get('href')
            break
    if not pdf_url:
        continue

    safe_title = "".join(c for c in title if c.isalnum() or c in " -_")[:60]
    filename = SAVE_DIR / f"{safe_title}.pdf"
    
    if filename.exists():
        continue

    try:
        print(f"Downloading ({count+1}): {title[:50]}...")
        # Use requests with a timeout so it doesn't hang forever
        pdf_response = requests.get(pdf_url, headers=headers, timeout=30)
        pdf_response.raise_for_status()
        
        # Verify it's actually a PDF before saving
        if len(pdf_response.content) > 10000: 
            with open(filename, 'wb') as f:
                f.write(pdf_response.content)
            count += 1
        else:
            print("  -> Skipped (file too small/corrupt)")
            
        time.sleep(1) # 1 second delay
        
    except Exception as e:
        print(f"  -> Failed: {e}")

print(f"✅ Finished! Downloaded {count} new papers.")