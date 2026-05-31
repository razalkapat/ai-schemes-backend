import fitz  # PyMuPDF
import os

def extract_text_from_pdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    return full_text

def extract_all_pdfs(pdf_folder: str) -> list[dict]:
    schemes = []
    for filename in os.listdir(pdf_folder):
        if filename.endswith(".pdf"):
            path = os.path.join(pdf_folder, filename)
            text = extract_text_from_pdf(path)
            schemes.append({
                "filename": filename,
                "text": text
            })
            print(f"✅ Extracted: {filename} ({len(text)} characters)")
    return schemes

if __name__ == "__main__":
    results = extract_all_pdfs("data/pdfs")
    print(f"\n📄 Total PDFs extracted: {len(results)}")
    # Preview first 500 chars of first PDF
    if results:
        print(f"\n--- Preview of '{results[0]['filename']}' ---")
        print(results[0]['text'][:500])