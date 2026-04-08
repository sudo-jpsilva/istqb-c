"""
ingest.py — Run once to process the ISTQB syllabus PDF into ChromaDB.
Usage: python ingest.py
"""

import pypdf
import chromadb
from chromadb.utils import embedding_functions
import os
import sys

PDF_PATH = r"C:\Users\joaop\Desktop\istqb-rag-companion\data\syllabus.pdf"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "istqb_syllabus"

CHUNK_SIZE = 1500   # characters
CHUNK_OVERLAP = 200


def extract_text(path):
    if not os.path.exists(path):
        print(f"ERROR: PDF not found at {path}")
        sys.exit(1)

    reader = pypdf.PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages.append({"text": text.strip(), "page": i + 1})
    return pages


def make_chunks(pages):
    full_text = ""
    page_map = []  # (char_offset, page_number)

    for p in pages:
        page_map.append((len(full_text), p["page"]))
        full_text += p["text"] + "\n\n"

    chunks = []
    start = 0
    idx = 0

    while start < len(full_text):
        end = start + CHUNK_SIZE
        text = full_text[start:end].strip()
        if text:
            page_num = 1
            for offset, pg in page_map:
                if offset <= start:
                    page_num = pg
            chunks.append({
                "id": f"chunk_{idx}",
                "text": text,
                "page": page_num,
            })
            idx += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


def main():
    print("Reading PDF...")
    pages = extract_text(PDF_PATH)
    print(f"  {len(pages)} pages extracted")

    print("Chunking...")
    chunks = make_chunks(pages)
    print(f"  {len(chunks)} chunks created")

    print("Setting up ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    try:
        client.delete_collection(COLLECTION_NAME)
        print("  Existing collection cleared")
    except Exception:
        pass

    ef = embedding_functions.DefaultEmbeddingFunction()
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
    )

    print("Embedding and storing chunks (this may take a minute)...")
    batch = 50
    for i in range(0, len(chunks), batch):
        b = chunks[i : i + batch]
        collection.add(
            ids=[c["id"] for c in b],
            documents=[c["text"] for c in b],
            metadatas=[{"page": c["page"]} for c in b],
        )
        done = min(i + batch, len(chunks))
        print(f"  {done}/{len(chunks)}", end="\r")

    print(f"\nDone. {len(chunks)} chunks stored in {CHROMA_PATH}")
    print("You can now run: python exam.py")


if __name__ == "__main__":
    main()
