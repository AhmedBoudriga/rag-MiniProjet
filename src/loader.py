"""Étapes 1 et 2 : Loading + Parsing & Preprocessing."""
import re
from collections import Counter
from pathlib import Path

import pymupdf

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MIN_CHARS = 100  # pages avec moins de texte (couverture, planches illustrées, formulaires) : exclues


def clean_text(text: str) -> str:
    """Prétraitement : corrige les artefacts d'extraction PDF."""
    text = text.replace("\u00ad", "")  # trait d'union conditionnel
    text = re.sub(r"(?:\.\s*){4,}", " ", text)  # pointillés des formulaires vierges
    text = re.sub(  # gabarit des formulaires vierges (Nom, Entreprise, Date, Titre de la planche...)
        r"Nom\s+et\s+prénom\s*:.*?Que\s+faire\s+pour\s+améliorer\s+la\s+situation\s*\?",
        " ", text, flags=re.DOTALL,
    )
    text = re.sub(r"([a-zà-ÿ])-\s*\n\s*([a-zà-ÿ])", r"\1\2", text)  # mot coupé en fin de ligne
    text = re.sub(r"([a-zà-ÿ])- ([a-zà-ÿ])", r"\1\2", text)  # "main- tenance" -> "maintenance"
    text = re.sub(r"\n{2,}", "\n\n", text)  # on garde les paragraphes
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)  # retours à la ligne simples -> espace
    text = re.sub(r"[ \t\u2009]+", " ", text)
    return text.strip()


def _normalize(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip())


def _repeated_lines(pages_raw: list[str]) -> set[str]:
    """Détecte les en-têtes/pieds de page (lignes courtes présentes sur >= 50 % des pages)."""
    if len(pages_raw) < 4:
        return set()
    counts = Counter()
    for raw in pages_raw:
        counts.update({_normalize(l) for l in raw.splitlines() if 0 < len(l.strip()) < 80})
    return {l for l, c in counts.items() if c >= 0.5 * len(pages_raw)}


def load_documents(data_dir: Path = DATA_DIR):
    """Charge tous les PDF de data_dir.
    Retourne (pages, skipped) :
      pages   : [{"source": fichier, "page": n (à partir de 1), "text": texte nettoyé}]
      skipped : [(fichier, n)] des pages exclues car quasi vides."""
    pages_out, skipped = [], []
    for pdf_path in sorted(data_dir.glob("*.pdf")):
        doc = pymupdf.open(pdf_path)
        raw_pages = [page.get_text("text") for page in doc]
        repeated = _repeated_lines(raw_pages)
        for i, raw in enumerate(raw_pages, start=1):
            kept = [l for l in raw.splitlines() if _normalize(l) not in repeated]
            text = clean_text("\n".join(kept))
            if len(text) < MIN_CHARS:
                skipped.append((pdf_path.name, i))
                continue
            pages_out.append({"source": pdf_path.name, "page": i, "text": text})
    return pages_out, skipped


if __name__ == "__main__":
    pages, skipped = load_documents()
    print(f"{'Document':<18}{'Format':<8}{'Pages utilisées':<17}{'Caractères'}")
    for name in sorted({p["source"] for p in pages}):
        dp = [p for p in pages if p["source"] == name]
        print(f"{name:<18}{'PDF':<8}{len(dp):<17}{sum(len(p['text']) for p in dp)}")
    print(f"\nTOTAL : {len(pages)} pages utilisées, {len(skipped)} exclues : {skipped}")
    sample = next(p for p in pages if p["source"] == "ed123.pdf" and p["page"] == 1)
    print("\n--- Extrait nettoyé (ed123.pdf, page 1) ---")
    print(sample["text"][:600])