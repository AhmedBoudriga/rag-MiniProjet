"""Affiche les sorties intermédiaires demandées par la fiche-réponse (une section à la fois)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from chunking import CHUNK_OVERLAP, CHUNK_SIZE, build_chunks
from generation import LLM_MODEL, generate
from indexing import EMBEDDING_MODEL, build_index, embed_texts
from loader import load_documents
from retrieval import TOP_K, retrieve

QUESTION = "Quels sont les cinq niveaux de maintenance ?"
SECTIONS = {
    "1": "Documents chargés",
    "2": "Texte après extraction et prétraitement",
    "3": "Chunks et métadonnées",
    "4": "Résultat d'indexation",
    "5": "Top-k chunks récupérés",
    "6": "Question, réponse et sources",
}


def main(choice: str) -> None:
    pages, skipped = load_documents()
    print(f"##### {SECTIONS[choice]} #####\n")
    if choice == "1":
        print(f"{'Document':<16}{'Format':<8}{'Pages utilisées':<17}{'Caractères'}")
        for name in sorted({p['source'] for p in pages}):
            dp = [p for p in pages if p["source"] == name]
            print(f"{name:<16}{'PDF':<8}{len(dp):<17}{sum(len(p['text']) for p in dp)}")
        print(f"\nTotal : {len(pages)} pages utilisées | exclues (peu de texte) : {skipped}")
    elif choice == "2":
        p = next(p for p in pages if p["source"] == "ed123.pdf" and p["page"] == 2)
        print(f"Source : {p['source']} | page {p['page']}\n")
        print(p["text"][:900])
    elif choice == "3":
        chunks = build_chunks(pages)
        print(f"chunk_size={CHUNK_SIZE} | chunk_overlap={CHUNK_OVERLAP} | unité=caractères | total={len(chunks)} chunks\n")
        for c in (chunks[0], chunks[60]):
            print(f"id={c['id']} | source={c['source']} | page={c['page']}")
            print(c["text"][:400], "\n")
    elif choice == "4":
        n = build_index()
        print(f"Modèle d'embedding : {EMBEDDING_MODEL}")
        print(f"Dimension des vecteurs : {len(embed_texts(['test'])[0])}")
        print("Vector store : ChromaDB (index HNSW, distance cosinus)")
        print(f"Nombre de vecteurs indexés : {n}")
    elif choice == "5":
        print(f"Question : {QUESTION} | Top-k = {TOP_K}\n")
        for i, r in enumerate(retrieve(QUESTION), start=1):
            print(f"[{i}] score={r['score']} | {r['source']} | page {r['page']}")
            print(f"    {r['text'][:200]}...\n")
    elif choice == "6":
        res = generate(QUESTION)
        print(f"LLM : Ollama / {LLM_MODEL}\nQuestion : {QUESTION}\n\nRéponse : {res['answer']}\n")
        print("Sources :", ", ".join(f"{s} p.{p}" for s, p in res["sources"]) or "aucune")


if __name__ == "__main__":
    choice = sys.argv[1] if len(sys.argv) > 1 else ""
    if choice not in SECTIONS:
        print("Usage : python3 tests/captures.py <1-6>\n" + "\n".join(f"  {k} : {v}" for k, v in SECTIONS.items()))
    else:
        main(choice)