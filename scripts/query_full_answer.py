#!/usr/bin/env python3
"""
Query the API for a question and display full answer (not truncated).
Shows complete first paragraph of all retrieved sources.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.vectordb.chroma_client import get_collection
from src.ingestion.ingestion import ensure_ingested
from src.config import settings
from src.embeddings.embeddings import configure_llamaindex_embed_model
from src.llm.model_provider import _resolve_device, configure_llamaindex_llm
from src.retrieval.retrieval import answer_question

# Get question from command line or use default
question = sys.argv[1] if len(sys.argv) > 1 else "What are the English proficiency requirements?"
k = int(sys.argv[2]) if len(sys.argv) > 2 else 3

print(f"\n{'='*100}")
print(f"QUESTION: {question}")
print(f"{'='*100}")
print(f"Retrieving {k} sources\n")

collection = get_collection()
ensure_ingested(collection, settings.data_dir)

device = _resolve_device(settings.device)
configure_llamaindex_embed_model(device)
configure_llamaindex_llm(device)

# Get answer
result = answer_question(collection, question, k)

print(f"✅ ANSWER:")
print(f"{'-'*100}")
print(result.answer)
print(f"{'-'*100}\n")

print(f"📚 SOURCES USED (Categories: {result.categories_used}):\n")

for i, source in enumerate(result.sources, 1):
    print(f"\n{i}. 🔗 {source.source}")
    print(f"   Category: {source.category} | Relevance: {1 - source.distance:.2%}")
    print(f"\n   FULL FIRST PARAGRAPH:")
    print(f"   {'-'*96}")
    
    # Show first paragraph of retrieved chunk
    full_text = source.text
    if '\n\n' in full_text:
        first_para = full_text.split('\n\n')[0]
    else:
        first_para = full_text
    
    for line in first_para.split('\n'):
        if line.strip():
            print(f"   {line}")
    
    print(f"   {'-'*96}")
    if len(full_text) > len(first_para):
        print(f"   [... {len(full_text) - len(first_para)} more characters in chunk]")

print(f"\n{'='*100}")
print("PROMPT SENT TO MODEL:")
print(f"{'='*100}")
print(result.prompt)
print()
