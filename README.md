# Assistant documentaire RAG : maintenance industrielle et prévention des risques

Mini-projet RAG du module *Prompt Engineering & Agentic IA* (5ème année Génie Informatique DS, AU 2026/2027).
Application de question-réponse en Python : elle répond uniquement à partir d'un corpus de documents INRS, cite ses sources (fichier et page) et refuse de répondre quand le corpus ne contient pas l'information.

## Corpus

| Document | Format | Pages | Source |
|---|---|---|---|
| `TI-ED-4337.pdf` (TutoPrév' Accueil, Maintenance industrielle) | PDF | 24 | https://www.inrs.fr/dam/inrs/CataloguePapier/ED/TI-ED-4337.pdf |
| `ed123.pdf` (fiche pratique de sécurité ED 123) | PDF | 5 | https://www.inrs.fr/dam/inrs/CataloguePapier/ED/TI-ED-123.pdf |
| `ed129.pdf` (fiche pratique de sécurité ED 129) | PDF | 5 | https://www.inrs.fr/dam/inrs/CataloguePapier/ED/TI-ED-129.pdf |

Les PDF sont dans `data/`. Sur 34 pages, 28 sont utilisées : la couverture, trois planches illustrées et deux formulaires vierges sont exclus (peu ou pas de texte extractible).

## Pipeline RAG et traçabilité

| Étape | Fichier | Fonction |
|---|---|---|
| 1. Loading | `src/loader.py` | `load_documents` |
| 2. Parsing & Preprocessing | `src/loader.py` | `clean_text`, `_repeated_lines` |
| 3. Chunking & Metadata | `src/chunking.py` | `build_chunks` |
| 4. Embeddings | `src/indexing.py` | `embed_texts`, `get_embedding_model` |
| 5. Indexing & Storage | `src/indexing.py` | `build_index`, `get_collection` |
| 6. Retrieval | `src/retrieval.py` | `retrieve` |
| 7. Context Augmentation | `src/generation.py` | `build_prompt` |
| 8. Answer Generation | `src/generation.py` | `generate`, `_call_llm` |
| Interface | `app.py` | Streamlit |

Choix techniques : PyMuPDF (parsing), LangChain Text Splitters (chunks de 800 caractères, chevauchement de 120), Sentence Transformers `paraphrase-multilingual-MiniLM-L12-v2` (vecteurs de dimension 384), ChromaDB (index HNSW, similarité cosinus), Top-k = 5, LLM local via Ollama (`gemma3:4b`).
Le corpus donne 146 chunks, donc 146 vecteurs indexés.

## Installation

```bash
git clone https://github.com/<ton-utilisateur>/rag-maintenance-industrielle.git
cd rag-maintenance-industrielle
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration du LLM

Le LLM est appelé via une API compatible OpenAI, configurée par variables d'environnement (aucune clé n'est stockée dans le code).

Option recommandée : Ollama en local, sans clé ni quota.

```bash
ollama pull gemma3:4b
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_API_KEY="ollama"
export LLM_MODEL="gemma3:4b"
```

Tout autre fournisseur compatible OpenAI fonctionne en changeant ces trois variables.

## Lancement

```bash
streamlit run app.py                                            # interface (l'index est créé au premier lancement)
python3 src/generation.py "Quels sont les cinq niveaux de maintenance ?"   # en ligne de commande
python3 tests/run_tests.py                                      # tests T1 à T5 (résultats dans tests_resultats.md)
```

L'interface permet de poser une question, d'afficher la réponse et ses sources (fichier et page), d'activer un mode diagnostic (chunks récupérés avec leurs scores) et de consulter l'historique de la session.

## Gestion des questions hors corpus

Deux garde-fous : un seuil de similarité (0.35) en dessous duquel l'application refuse sans appeler le LLM, et une consigne du prompt qui impose au LLM de refuser quand les extraits ne suffisent pas.

## Résultats des tests

| Test | Question | Retrieval pertinent ? | Sources correctes ? |
|---|---|---|---|
| T1 | Quels sont les cinq niveaux de maintenance ? | Oui | Oui |
| T2 | Quels sont les trois grands types de maintenance ? | Oui | Oui |
| T3 | Mesures de prévention contre les chutes de hauteur et de plain-pied | Oui | Oui |
| T4 | Remettre une machine en marche après une réparation en sécurité | Non | Non |
| T5 | Prix d'un robot de maintenance prédictive (absent du corpus) | Sans objet | Aucune source inventée |

Détails et réponses complètes : `tests_resultats.md`.

## Limites

- Le retrieval est purement sémantique : sur T4, le passage utile arrive au 10ᵉ rang. Une recherche hybride (BM25 + embeddings) ou un reranking améliorerait ce cas.
- Un LLM local de petite taille cite parfois imparfaitement ses sources, et répond en 25 à 40 s sur CPU.