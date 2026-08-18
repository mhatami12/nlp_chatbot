#!/usr/bin/env python3
"""
Inspect ChromaDB categories with full text previews (extended length).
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

print("=" * 100)
print(f"Total chunks in database: {len(all_docs['ids'])}")
print("=" * 100)

# Group by category
categories = {}
for i, meta in enumerate(all_docs['metadatas']):
    cat = meta.get('category', 'unknown')
    if cat not in categories:
        categories[cat] = []
    categories[cat].append({
        'id': all_docs['ids'][i],
        'source': meta.get('source', 'unknown'),
        'url': meta.get('url', 'unknown'),
        'text': all_docs['documents'][i]  # Full text, not truncated
    })

# Print by category
for category in sorted(categories.keys()):
    docs = categories[category]
    print(f"\n{'='*100}")
    print(f"📁 CATEGORY: {category.upper()}")
    print(f"{'='*100}")
    print(f"Total chunks: {len(docs)}")
    print(f"Unique sources: {len(set(d['source'] for d in docs))}")
    print(f"\n📍 Sources in this category:")
    
    unique_sources = {}
    for doc in docs:
        source = doc['source']
        if source not in unique_sources:
            unique_sources[source] = []
        unique_sources[source].append(doc)
    
    for source, source_docs in sorted(unique_sources.items()):
        print(f"\n   🔗 {source}")
        print(f"      Chunks from this source: {len(source_docs)}")
        print(f"\n      Sample content (full first paragraph):")
        # Show full first chunk from this source
        full_text = source_docs[0]['text']
        # Get first paragraph (up to first double newline or 800 chars)
        first_para = full_text.split('\n\n')[0] if '\n\n' in full_text else full_text[:800]
        for line in first_para.split('\n'):
            if line.strip():
                print(f"         {line}")
        if len(full_text) > 800:
            print(f"         ... [content continues for {len(full_text)} total characters]")

print(f"\n\n{'='*100}")
print("Summary by Category:")
print(f"{'='*100}")

for category in sorted(categories.keys()):
    unique_sources = len(set(d['source'] for d in categories[category]))
    total_chunks = len(categories[category])
    print(f"  {category.upper():20} - {total_chunks:4} chunks from {unique_sources:2} sources")
