"""Étapes 4 et 5 : Embeddings + Indexing & Storage."""
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from chunking import build_chunks
from loader import load_documents

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
CHROMA_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
COLLECTION_NAME = "maintenance_industrielle"

_model = None


def get_embedding_model() -> SentenceTransformer:
    """Charge le modèle d'embedding une seule fois."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Calcule les embeddings (vecteurs normalisés)."""
    model = get_embedding_model()
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def build_index() -> int:
    """Charge, découpe, vectorise et indexe le corpus. Retourne le nombre de vecteurs."""
    pages, _ = load_documents()
    chunks = build_chunks(pages)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)  # reconstruction propre
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    embeddings = embed_texts([c["text"] for c in chunks])
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks],
    )
    return collection.count()


if __name__ == "__main__":
    n = build_index()
    dim = len(embed_texts(["test"])[0])
    print(f"Modèle d'embedding : {EMBEDDING_MODEL}")
    print(f"Dimension des vecteurs : {dim}")
    print("Vector store : ChromaDB (index HNSW, distance cosinus)")
    print(f"Nombre de vecteurs indexés : {n}")