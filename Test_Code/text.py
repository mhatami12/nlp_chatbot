from pathlib import Path
import chromadb

DATA_DIR = Path("./data")       # folder containing your .txt files
DB_DIR = "./chroma_db"          # where Chroma persists the vector DB

def load_documents(data_dir: Path) -> list[dict]:
    #Reads every .txt file in the data folder into a document dictionary
    documents = []
    for path in sorted(data_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:  # skip empty files
            documents.append({
                "id": path.stem,          
                "text": text,
                "source": path.name,
            })
    if not documents:
        raise FileNotFoundError(
            f"No .txt files found in {data_dir.resolve()}. "
            "Add your documents there first."
        )
    print(f"Loaded {len(documents)} documents from {data_dir}/")
    return documents

#Chunking function to split long text into overlapping chunks
def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += chunk_size - overlap
    return chunks

#Embed and store: Chroma automatically embeds documents using a built-in local model (all-MiniLM-L6-v2)
def build_collection(documents: list[dict]) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection(
        name="chroma_db",
        metadata={"hnsw:space": "cosine"},
    )

    ids, texts, metadatas = [], [], []
    for doc in documents:
        for i, chunk in enumerate(chunk_text(doc["text"])):
            ids.append(f"{doc['id']}_chunk{i}")
            texts.append(chunk)
            metadatas.append({"source": doc["source"]})

    collection.upsert(ids=ids, documents=texts, metadatas=metadatas)
    print(f"Stored {len(ids)} chunks in collection '{collection.name}'\n")
    return collection

# Retrieval: Embed the question and return the k most similar chunks.
def retrieve(collection: chromadb.Collection, question: str, k: int = 2):
    results = collection.query(query_texts=[question], n_results=k)
    return list(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ))

# Generation: requires an LLM to generate an answer based on the retrieved context and the question. It currently just formats the prompt.
def answer_question(collection: chromadb.Collection, question: str):
    hits = retrieve(collection, question)

    context = "\n".join(f"- {doc}" for doc, _, _ in hits)
    prompt = (
        "Answer the user's question using ONLY the context below.\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\nAnswer:"
    )

    print(f"\n\n QUESTION: {question}\n")
    for doc, meta, dist in hits:
        print(f"  [retrieved from {meta['source']}, distance={dist:.3f}]")
        print(f"    {doc}\n")
    #print("  --> This context + question would now be sent to an LLM.\n")
    return prompt


if __name__ == "__main__":
    docs = load_documents(DATA_DIR)
    collection = build_collection(docs)

    # Sample Questions to test retrieval and prompt generation
    answer_question(collection, "Can I get my money back if I don't like the product?")
    answer_question(collection, "How long does delivery take?")
    answer_question(collection, "Are you open on the weekend?")
    answer_question(collection, "Is that a cat?")