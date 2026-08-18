#!/usr/bin/env python3
"""
List all categories with complete text content (no truncation).
Shows full first paragraph from each source.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.vectordb.chroma_client import get_collection
from src.ingestion.ingestion import ensure_ingested
from src.config import settings
from collections import defaultdict

collection = get_collection()
ensure_ingested(collection, settings.data_dir)

all_docs = collection.get()

# Group by category
by_category = defaultdict(list)
for i, meta in enumerate(all_docs['metadatas']):
    cat = meta.get('category', 'unknown')
    by_category[cat].append({
        'url': meta.get('url', meta.get('source', 'unknown')),
        'source': meta.get('source', 'unknown'),
        'full_text': all_docs['documents'][i]
    })

# Print detailed info
for category in sorted(by_category.keys()):
    items = by_category[category]
    unique_urls = set(item['url'] for item in items)
    
    print(f"\n{'='*100}")
    print(f"📂 CATEGORY: {category.upper()}")
    print(f"{'='*100}")
    print(f"Total chunks: {len(items)} | Unique sources: {len(unique_urls)}\n")
    
    for url in sorted(unique_urls):
        chunks_from_url = [i for i, item in enumerate(items) if item['url'] == url]
        first_chunk = items[chunks_from_url[0]]
        
        print(f"\n🔗 SOURCE: {url}")
        print(f"   Chunks from this source: {len(chunks_from_url)}")
        print(f"\n   FULL FIRST PARAGRAPH:")
        print(f"   {'-'*96}")
        
        # Extract first paragraph (up to double newline)
        full_text = first_chunk['full_text']
        if '\n\n' in full_text:
            first_para = full_text.split('\n\n')[0]
        else:
            first_para = full_text
        
        # Print with proper formatting
        for line in first_para.split('\n'):
            if line.strip():
                print(f"   {line}")
        
        print(f"   {'-'*96}")
        if len(full_text) > len(first_para):
            print(f"   [... additional content: {len(full_text) - len(first_para)} more characters]")
        print()

print(f"\n{'='*100}")
print("CATEGORY SUMMARY")
print(f"{'='*100}")

summary = []
for category in sorted(by_category.keys()):
    items = by_category[category]
    unique_urls = len(set(item['url'] for item in items))
    summary.append((category, len(items), unique_urls))
    
for cat, chunks, sources in summary:
    print(f"  {cat.upper():20} | {chunks:4} chunks | {sources:2} unique sources")
