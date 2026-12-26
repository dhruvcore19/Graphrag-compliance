from pathlib import Path
import re
import pymupdf

DATA_DIR = Path("data")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def split_into_sentences(text: str) -> list[str]:
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    parts = re.split(r"\n{2,}|(?<=[.!?])\s+(?=[A-Z0-9(\"'])", text)
    return [" ".join(part.split()).strip() for part in parts if part.strip()]


def chunk_text(
    text: str,
    max_size: int = CHUNK_SIZE,
    overlap_size: int = CHUNK_OVERLAP,
) -> list[str]:
    sentences = split_into_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        if len(sent) > max_size:
            if current:
                chunks.append(" ".join(current))
                current = []
                current_len = 0
            start = 0
            while start < len(sent):
                end = min(start + max_size, len(sent))
                if end < len(sent):
                    space = sent.rfind(" ", start + max_size // 2, end)
                    if space != -1:
                        end = space
                piece = sent[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(sent):
                    break
                start = max(end - overlap_size, start + 1)
            continue

        added_len = len(sent) + (1 if current else 0)
        if current and current_len + added_len > max_size:
            chunks.append(" ".join(current))

            overlap_sents: list[str] = []
            overlap_len = 0
            for prev in reversed(current):
                extra = len(prev) + (1 if overlap_sents else 0)
                if overlap_len + extra > overlap_size:
                    break
                overlap_sents.insert(0, prev)
                overlap_len += extra
            current = overlap_sents
            current_len = overlap_len

        current.append(sent)
        current_len += len(sent) + (1 if len(current) > 1 else 0)

    if current:
        chunks.append(" ".join(current))

    return chunks


def load_chunks_v2() -> list[dict]:
    all_chunks = []
    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDFs found in data/.")
        return []

    for pdf_path in pdf_files:
        doc = pymupdf.open(pdf_path)
        doc_count = 0
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            if not text.strip():
                continue
            for piece in chunk_text(text):
                all_chunks.append({
                    "doc_name": pdf_path.name,
                    "page_number": page_num,
                    "chunk_id": doc_count,
                    "text": piece,
                })
                doc_count += 1
        doc.close()
        print(f"Loaded {pdf_path.name}: {doc_count} chunks")

    return all_chunks


if __name__ == "__main__":
    chunks = load_chunks_v2()
    print(f"\nTotal v2 chunks created: {len(chunks)} (vs. 499 in v1)")

    matches = [c for c in chunks if "Section 8.2" in c["text"]]
    if matches:
        print("\n=== Preview: Section 8.2 chunk ===")
        print(f"{matches[0]['doc_name']} (Page {matches[0]['page_number']})")
        print(matches[0]["text"])
