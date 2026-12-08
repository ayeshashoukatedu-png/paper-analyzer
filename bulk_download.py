import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import time
from pathlib import Path

SAVE_DIR = Path("data/papers")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Broad query to get diverse AI/CS papers
QUERY = 'cat:cs.AI OR cat:cs.CL OR cat:cs.LG' 
MAX_RESULTS = 500 

# URL-encode the query to handle spaces and colons safely
safe_query = urllib.parse.quote(QUERY)
url = f'http://export.arxiv.org/api/query?search_query={safe_query}&start=0&max_results={MAX_RESULTS}'

print(f"Fetching metadata for {MAX_RESULTS} papers...")

try:
    # Add a user-agent to be polite to arXiv
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (PaperAnalyzer/1.0)'})
    response = urllib.request.urlopen(req)
    xml_data = response.read().decode('utf-8')
    root = ET.fromstring(xml_data)
except Exception as e:
    print(f"Failed to fetch metadata from arXiv: {e}")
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
        print(f"Downloading ({count+1}/{MAX_RESULTS}): {title[:50]}...")
        # Add user-agent for PDF downloads too
        pdf_req = urllib.request.Request(pdf_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(pdf_req) as response, open(filename, 'wb') as out_file:
            out_file.write(response.read())
        
        count += 1
        time.sleep(3) # Respect arXiv rate limits
    except Exception as e:
        print(f"Failed to download {title[:30]}: {e}")

print(f"✅ Finished! Downloaded {count} new papers to {SAVE_DIR}")