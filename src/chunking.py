"""Étape 3 : Chunking & Metadata."""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from loader import load_documents

CHUNK_SIZE = 800       # en caractères
CHUNK_OVERLAP = 120    # en caractères
MIN_CHUNK_CHARS = 80   # chunks plus courts : ignorés (titres isolés, résidus)


def build_chunks(pages: list[dict]) -> list[dict]:
    """Découpe chaque page en chunks. Chaque chunk :
    {"id": "source_pN_cK", "text": ..., "source": fichier, "page": n}."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
    )
    chunks = []
    for p in pages:
        k = 0
        for piece in splitter.split_text(p["text"]):
            piece = piece.strip()
            if len(piece) < MIN_CHUNK_CHARS:
                continue
            k += 1
            chunks.append({
                "id": f"{p['source']}_p{p['page']}_c{k}",
                "text": piece,
                "source": p["source"],
                "page": p["page"],
            })
    return chunks


if __name__ == "__main__":
    pages, _ = load_documents()
    chunks = build_chunks(pages)
    lengths = [len(c["text"]) for c in chunks]
    print(f"chunk_size={CHUNK_SIZE} | chunk_overlap={CHUNK_OVERLAP} | unité=caractères")
    print(f"Nombre total de chunks : {len(chunks)}")
    print(f"Longueur moyenne : {sum(lengths) // len(lengths)} | min : {min(lengths)} | max : {max(lengths)}")
    for c in (chunks[0], chunks[len(chunks) // 2]):
        print("\n--- Chunk ---")
        print("id      :", c["id"])
        print("source  :", c["source"], "| page :", c["page"])
        print("contenu :", c["text"][:300])