"""Étape 6 : Retrieval (vectorisation de la question + Top-k)."""
import sys

from indexing import embed_texts, get_collection

TOP_K = 5


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    """Retourne les k chunks les plus proches de la question :
    [{"text", "source", "page", "score"}], triés par pertinence décroissante."""
    collection = get_collection()
    query_embedding = embed_texts([question])
    res = collection.query(
        query_embeddings=query_embedding,
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    results = []
    for text, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        results.append({
            "text": text,
            "source": meta["source"],
            "page": meta["page"],
            "score": round(1 - dist, 3),  # similarité cosinus
        })
    return results


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Quels sont les cinq niveaux de maintenance ?"
    print(f"Question : {question}\nTop-k = {TOP_K}\n")
    for i, r in enumerate(retrieve(question), start=1):
        print(f"[{i}] score={r['score']} | {r['source']} | page {r['page']}")
        print(f"    {r['text'][:250]}...\n")