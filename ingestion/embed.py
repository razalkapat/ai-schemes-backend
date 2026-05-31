import chromadb
from sentence_transformers import SentenceTransformer
import sys
sys.path.append(".")
from ingestion.chunk import chunk_schemes
from ingestion.extract import extract_all_pdfs

# Load free local embedding model
print("⏳ Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("✅ Embedding model loaded!")

# Setup ChromaDB (stores locally in db/chroma/)
client = chromadb.PersistentClient(path="db/chroma")
collection = client.get_or_create_collection(name="schemes")

def embed_and_store(chunks: list[dict]):
    print(f"\n⏳ Embedding {len(chunks)} chunks...")

    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = [{"source": c["source"]} for c in chunks]

    # Embed in batches of 100
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch_texts = texts[i:i+batch_size]
        batch_ids = ids[i:i+batch_size]
        batch_meta = metadatas[i:i+batch_size]

        embeddings = model.encode(batch_texts).tolist()

        collection.add(
            ids=batch_ids,
            documents=batch_texts,
            embeddings=embeddings,
            metadatas=batch_meta
        )
        print(f"  ✅ Stored batch {i//batch_size + 1} ({len(batch_texts)} chunks)")

    print(f"\n🎉 All chunks embedded and stored in ChromaDB!")
    print(f"📦 Total in DB: {collection.count()}")

if __name__ == "__main__":
    schemes = extract_all_pdfs("data/pdfs")
    chunks = chunk_schemes(schemes)
    embed_and_store(chunks)

    # Test a quick search
    print("\n🔍 Test Search: 'loan for small business'")
    query_embedding = model.encode("loan for small business").tolist()
    results = collection.query(query_embeddings=[query_embedding], n_results=3)
    for doc in results["documents"][0]:
        print(f"\n→ {doc[:200]}")