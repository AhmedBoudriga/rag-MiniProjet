"""Étape 7 : exécution des tests T1 à T5 et export des résultats dans tests_resultats.md."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from generation import LLM_MODEL, generate
from loader import load_documents

TESTS = [
    ("T1 : explicite", "Quels sont les cinq niveaux de maintenance ?", None),
    ("T2 : explicite", "Quels sont les trois grands types de maintenance ?", None),
    ("T3 : multi-passages",
     "Quelles mesures de prévention contre les risques de chute de hauteur et de chute de plain-pied ?", None),
    ("T4 : reformulation",
     "Que doit-on faire pour remettre une machine en marche après une réparation en toute sécurité ?", None),
    ("T5 : absente", "Quel est le prix d'un robot de maintenance prédictive ?", ["prix", "tarif", "coût", "robot"]),
]


def check_absence(keywords: list[str]) -> list[str]:
    """Cherche les mots-clés dans le corpus nettoyé : retourne les occurrences (source, page, mot)."""
    pages, _ = load_documents()
    found = []
    for p in pages:
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}\b", p["text"], flags=re.IGNORECASE):
                found.append(f"{p['source']} p.{p['page']} : « {kw} »")
    return found


def main() -> None:
    lines = [f"# Résultats des tests (LLM : {LLM_MODEL})\n"]
    for name, question, keywords in TESTS:
        print(f"\n===== {name} =====\nQuestion : {question}")
        result = generate(question)
        sources = ", ".join(f"{s} p.{p}" for s, p in result["sources"]) or "aucune"
        print("Réponse :", result["answer"])
        print("Sources :", sources)
        lines += [f"## {name}", f"**Question** : {question}\n", f"**Réponse générée** : {result['answer']}\n",
                  f"**Sources affichées** : {sources}\n", "**Top-k récupérés** :"]
        for i, c in enumerate(result["chunks"], start=1):
            print(f"  [{i}] score={c['score']} | {c['source']} p.{c['page']}")
            lines.append(f"- [{i}] score={c['score']} | {c['source']} p.{c['page']} : {c['text'][:150]}...")
        if keywords:
            found = check_absence(keywords)
            print("Vérification d'absence (mots-clés trouvés dans le corpus) :", found or "aucun")
            lines.append(f"\n**Vérification d'absence** (mots-clés {keywords}) : {found or 'aucune occurrence'}")
        lines.append("")
    (ROOT / "tests_resultats.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nRésultats enregistrés dans tests_resultats.md")


if __name__ == "__main__":
    main()