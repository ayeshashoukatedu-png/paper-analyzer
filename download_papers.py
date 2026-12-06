import urllib.request
import xml.etree.ElementTree as ET
import time
import os
from pathlib import Path

# Put them in your data/papers folder
SAVE_DIR = Path("data/papers")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Search query: "machine learning" and "retrieval augmented generation"
QUERY = 'all:"retrieval augmented generation" OR all:"large language models"'
MAX_RESULTS = 200  # Change this to 500 if you want a massive DB

url = f'http://export.arxiv.org/api/query?search_query={QUERY}&start=0&max_results={MAX_RESULTS}'
print(f"Fetching metadata from arXiv for {MAX_RESULTS} papers...")

response = urllib.request.urlopen(url)
xml_data = response.read().decode('utf-8')
root = ET.fromstring(xml_data)

# Parse the XML namespace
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

    # Clean filename
    safe_title = "".join(c for c in title if c.isalnum() or c in " -_")[:50]
    filename = SAVE_DIR / f"{safe_title}.pdf"
    
    if filename.exists():
        print(f"Skipping (already exists): {filename.name}")
        continue

    try:
        print(f"Downloading ({count+1}/{MAX_RESULTS}): {title[:50]}...")
        urllib.request.urlretrieve(pdf_url, filename)
        count += 1
        time.sleep(3) # arXiv requires a 3-second delay between requests
    except Exception as e:
        print(f"Failed to download {title}: {e}")

print(f"✅ Finished! Downloaded {count} new papers to {SAVE_DIR}")