from langchain_text_splitters import RecursiveCharacterTextSplitter
import sys
sys.path.append(".")
from ingestion.extract import extract_all_pdfs

def chunk_schemes(schemes: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,        # ~500 characters per chunk
        chunk_overlap=50,      # overlap so context isn't lost
        separators=["\n\n", "\n", ".", " "]
    )

    all_chunks = []
    for scheme in schemes:
        chunks = splitter.split_text(scheme["text"])
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "id": f"{scheme['filename']}_chunk_{i}",
                "text": chunk,
                "source": scheme["filename"]
            })
        print(f"✅ {scheme['filename']} → {len(chunks)} chunks")

    return all_chunks

if __name__ == "__main__":
    schemes = extract_all_pdfs("data/pdfs")
    chunks = chunk_schemes(schemes)
    print(f"\n📦 Total chunks created: {len(chunks)}")
    print(f"\n--- Sample Chunk ---")
    print(chunks[10]["text"])