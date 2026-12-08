"""Interface Streamlit : question, réponse, sources, mode diagnostic, historique."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st

from generation import LLM_MODEL, SCORE_THRESHOLD, generate
from indexing import build_index, get_collection

st.set_page_config(page_title="Assistant maintenance industrielle", page_icon="🛠️")


@st.cache_resource
def ensure_index() -> int:
    """Construit l'index au premier lancement s'il est vide."""
    count = get_collection().count()
    return count if count > 0 else build_index()


st.title("🛠️ Assistant documentaire : maintenance industrielle")
st.caption("RAG sur 3 documents INRS (maintenance industrielle et prévention des risques)")

n_vectors = ensure_index()

with st.sidebar:
    st.header("Paramètres")
    top_k = st.slider("Top-k (chunks récupérés)", 1, 10, 5)
    diagnostic = st.toggle("Mode diagnostic (afficher les chunks)", value=False)
    st.markdown(f"**LLM** : `{LLM_MODEL or 'non configuré'}`")
    st.markdown(f"**Vecteurs indexés** : {n_vectors}")
    st.markdown(f"**Seuil de pertinence** : {SCORE_THRESHOLD}")
    if st.button("Effacer l'historique"):
        st.session_state.history = []

if "history" not in st.session_state:
    st.session_state.history = []


def render_result(item: dict, show_chunks: bool) -> None:
    st.markdown(item["answer"])
    if item["sources"]:
        st.markdown("**Sources :** " + ", ".join(f"`{s}` p.{p}" for s, p in item["sources"]))
    else:
        st.markdown("**Sources :** aucune")
    st.caption(f"Temps de réponse : {item['elapsed']:.1f} s")
    if show_chunks:
        with st.expander("Chunks récupérés (diagnostic)", expanded=True):
            for i, c in enumerate(item["chunks"], start=1):
                kept = "retenu" if c["score"] >= SCORE_THRESHOLD else "sous le seuil"
                st.markdown(f"**[{i}]** score = {c['score']} ({kept}) | `{c['source']}` p.{c['page']}")
                st.text(c["text"])


question = st.text_input("Posez votre question :", placeholder="Quels sont les cinq niveaux de maintenance ?")
if st.button("Envoyer", type="primary") and question.strip():
    with st.spinner("Recherche et génération en cours..."):
        start = time.perf_counter()
        try:
            result = generate(question.strip(), k=top_k)
            result["elapsed"] = time.perf_counter() - start
            result["question"] = question.strip()
            st.session_state.history.append(result)
        except Exception as e:
            st.error(f"Erreur : {e}")

if st.session_state.history:
    st.subheader("Réponse")
    render_result(st.session_state.history[-1], diagnostic)

if len(st.session_state.history) > 1:
    st.subheader("Historique de la session")
    for item in reversed(st.session_state.history[:-1]):
        with st.expander(f"❓ {item['question']}"):
            render_result(item, False)