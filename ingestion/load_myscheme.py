from datasets import load_dataset
import chromadb
from sentence_transformers import SentenceTransformer

print("⏳ Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path="db/chroma")
collection = chroma_client.get_or_create_collection("schemes")

print(f"📦 Existing chunks in DB: {collection.count()}")

print("⏳ Downloading BharatSchemes dataset...")
dataset = load_dataset("satyajitdas/bharatschemes-v1", split="train")
print(f"✅ Downloaded {len(dataset)} examples!")

# Extract Q&A pairs as chunks
chunks = []
for i, row in enumerate(dataset):
    messages = row["messages"]
    user_msg = next((m["content"] for m in messages if m["role"] == "user"), None)
    assistant_msg = next((m["content"] for m in messages if m["role"] == "assistant"), None)
    if user_msg and assistant_msg:
        # Combine question + answer as one chunk
        text = f"Q: {user_msg}\nA: {assistant_msg[:1000]}"  # cap at 1000 chars
        chunks.append({
            "id": f"bharatschemes_{i}",
            "text": text,
            "source": "bharatschemes-v1"
        })

print(f"✅ Prepared {len(chunks)} chunks")

# Embed and store in batches of 100
print("⏳ Embedding and storing...")
batch_size = 100
for i in range(0, len(chunks), batch_size):
    batch = chunks[i:i+batch_size]
    texts = [c["text"] for c in batch]
    ids = [c["id"] for c in batch]
    metas = [{"source": c["source"]} for c in batch]
    embeddings = embedder.encode(texts).tolist()
    collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metas)
    print(f"  ✅ Batch {i//batch_size + 1} stored ({len(batch)} chunks)")

print(f"\n🎉 Done! Total chunks in DB: {collection.count()}")