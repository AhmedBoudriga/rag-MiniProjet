"""Étapes 7 et 8 : Context Augmentation + Answer Generation (LLM via API compatible OpenAI)."""
import os
import re
import sys

from openai import OpenAI

from retrieval import TOP_K, retrieve

# Fournisseur configurable par variables d'environnement (aucune clé dans le code)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")

SCORE_THRESHOLD = 0.35  # en dessous : le corpus ne permet pas de répondre
NO_ANSWER = (
    "Je ne peux pas répondre : les documents du corpus ne contiennent "
    "pas d'information suffisante sur cette question."
)

PROMPT_TEMPLATE = """Tu es un assistant documentaire spécialisé dans la maintenance industrielle et la prévention des risques.
Réponds à la question en français, en t'appuyant UNIQUEMENT sur les extraits ci-dessous.
Règles :
- N'utilise aucune connaissance extérieure aux extraits.
- Cite les extraits utilisés sous la forme [1], [2]... à la fin des phrases concernées.
- Si les extraits ne permettent pas de répondre, réponds exactement : "{no_answer}"

EXTRAITS :
{context}

QUESTION : {question}

RÉPONSE :"""


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Étape 7 : construit le prompt à partir de la question et des chunks récupérés."""
    context = "\n\n".join(
        f"[{i}] (source : {c['source']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )
    return PROMPT_TEMPLATE.format(no_answer=NO_ANSWER, context=context, question=question)


def _call_llm(prompt: str) -> str:
    missing = [n for n, v in [("LLM_BASE_URL", LLM_BASE_URL), ("LLM_API_KEY", LLM_API_KEY), ("LLM_MODEL", LLM_MODEL)] if not v]
    if missing:
        raise RuntimeError(f"Variables d'environnement manquantes : {', '.join(missing)}")
    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def _cited_indexes(answer: str) -> set[int]:
    """Extrait les numéros cités, y compris les formes [1, 2] et [1][2]."""
    cited = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        cited.update(int(n) for n in re.findall(r"\d+", group))
    return cited


def generate(question: str, k: int = TOP_K) -> dict:
    """Étape 8 : retrieval + génération.
    Retourne {"answer": str, "sources": [(fichier, page)], "chunks": [chunks récupérés]}."""
    chunks = retrieve(question, k)
    kept = [c for c in chunks if c["score"] >= SCORE_THRESHOLD]
    if not kept:  # question absente du corpus : refus sans appel au LLM
        return {"answer": NO_ANSWER, "sources": [], "chunks": chunks}

    answer = _call_llm(build_prompt(question, kept))

    if NO_ANSWER in answer:  # le LLM a jugé le contexte insuffisant
        return {"answer": NO_ANSWER, "sources": [], "chunks": chunks}

    cited = _cited_indexes(answer)
    used = [c for i, c in enumerate(kept, start=1) if i in cited] or kept
    sources = sorted({(c["source"], c["page"]) for c in used})
    return {"answer": answer, "sources": sources, "chunks": chunks}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Quels sont les cinq niveaux de maintenance ?"
    result = generate(question)
    print(f"Question : {question}\n")
    print("Réponse :", result["answer"])
    print("\nSources :", ", ".join(f"{s} p.{p}" for s, p in result["sources"]) or "aucune")