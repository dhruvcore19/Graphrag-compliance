from pathlib import Path
import pymupdf

DATA_DIR = Path("data")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    clean = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(clean):
        end = start + size
        chunks.append(clean[start:end])
        if end >= len(clean):
            break
        start += size - overlap
    return chunks


def load_chunks() -> list[dict]:
    all_chunks = []
    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDFs found in data/ — copy 3 to 5 PDFs into the data folder first.")
        return []

    for pdf_path in pdf_files:
        doc = pymupdf.open(pdf_path)
        doc_count = 0
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if not text.strip():
                continue
            for piece in chunk_text(text):
                all_chunks.append({
                    "doc_name": pdf_path.name,
                    "page_number": page_num,
                    "text": piece,
                })
                doc_count += 1
        doc.close()
        print(f"Loaded {pdf_path.name}: {doc_count} chunks")

    return all_chunks


if __name__ == "__main__":
    chunks = load_chunks()
    print(f"\nTotal chunks created: {len(chunks)}")
    if chunks:
        print("\nSample chunk #1:")
        print(chunks[0])
