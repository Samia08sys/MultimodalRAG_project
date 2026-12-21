"""MaintiDoc — étape 1a : constitution du corpus de 25 documents (astronomie et astrophysique, FR + EN).

Source unique : corpus/manifeste.csv (versionné dans Git) : identifiant, groupe d'accès, langue, titre, organisme,
lien, version, type, droits d'utilisation, contenu visuel.

Les PDF eux-mêmes ne vont PAS dans Git : ils sont téléchargés sur Google Drive (MaintiDoc/donnees/<groupe>/<id>.pdf),
puis contrôlés (vrai PDF, nombre de pages, images, texte extractible, empreinte SHA-256).
"""
from __future__ import annotations

import csv
import hashlib
import os
import time
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent / "corpus" / "manifeste.csv"
DATA_DIR = Path(os.getenv("MAINTIDOC_DATA_DIR", Path(__file__).resolve().parent / "donnees"))
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) MaintiDoc-projet-etudiant/1.0",
           "Accept": "application/pdf,*/*"}

GROUPS = {
    "cours": "Notions d'astronomie : guides, cartes du ciel, fiches élèves (FR)",
    "exercices": "Exercices ESA/ESO sur données Hubble (FR)",
    "enseignants": "Corrigés et documents professeur (FR) — réservés aux enseignants",
    "missions": "Télescopes spatiaux Hubble et Webb (NASA, EN)",
}
LANGUAGES = {"fr", "en"}


def load_manifest(path: Path = MANIFEST) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("identifiants en double dans le manifeste")
    unknown = {r["groupe"] for r in rows} - set(GROUPS)
    if unknown:
        raise ValueError(f"groupes inconnus : {unknown}")
    bad_lang = {r["langue"] for r in rows} - LANGUAGES
    if bad_lang:
        raise ValueError(f"langues inconnues : {bad_lang}")
    return rows


def pdf_path(row: dict, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / row["groupe"] / f"{row['id']}.pdf"


def download(row: dict, data_dir: Path = DATA_DIR, force: bool = False, timeout: int = 90) -> dict:
    """Télécharge un document (sauf s'il est déjà là). Refuse ce qui n'est pas un PDF (page d'erreur HTML, etc.)."""
    import requests
    dest = pdf_path(row, data_dir)
    if dest.exists() and not force and dest.read_bytes()[:5] == b"%PDF-":
        return {"id": row["id"], "statut": "déjà présent", "octets": dest.stat().st_size}
    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data, err = None, None
    for attempt in range(3):              # 3 essais : un serveur surchargé (502/503/504) répond souvent au 2e
        try:
            r = requests.get(row["url"], headers=HEADERS, timeout=timeout * (attempt + 1), allow_redirects=True)
            if r.status_code in (502, 503, 504) and attempt < 2:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.content
            break
        except Exception as e:
            err = e
            if attempt < 2 and not (getattr(getattr(e, "response", None), "status_code", 0) in (403, 404)):
                time.sleep(5 * (attempt + 1))
                continue
            break
    if data is None:
        return {"id": row["id"], "statut": f"ÉCHEC : {type(err).__name__} {str(err)[:120]}", "octets": 0}
    if not data.startswith(b"%PDF-"):
        return {"id": row["id"], "statut": f"ÉCHEC : pas un PDF ({r.headers.get('content-type', '?')})", "octets": len(data)}
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return {"id": row["id"], "statut": "téléchargé", "octets": len(data), "durée_s": round(time.time() - t0, 1)}


def inspect(row: dict, data_dir: Path = DATA_DIR) -> dict:
    """Contrôle d'un PDF : pages, images, texte extractible (sinon : document scanné -> OCR), empreinte."""
    import pymupdf as fitz                     # PyMuPDF
    dest = pdf_path(row, data_dir)
    if not dest.exists():
        return {"id": row["id"], "groupe": row["groupe"], "présent": False}
    data = dest.read_bytes()
    doc = fitz.open(stream=data, filetype="pdf")
    images = sum(len(p.get_images(full=True)) for p in doc)
    chars = sum(len(p.get_text("text").strip()) for p in doc)
    drawings = sum(len(p.get_drawings()) for p in doc[: min(len(doc), 30)])   # dessins vectoriels (panneaux, schémas)
    pages = len(doc)
    return {"id": row["id"], "groupe": row["groupe"], "langue": row.get("langue", ""), "présent": True, "pages": pages,
            "Mo": round(len(data) / 1e6, 2), "images": images, "dessins_30p": drawings,
            "caractères_par_page": round(chars / max(pages, 1)),
            "scanné": chars / max(pages, 1) < 100, "sha256": hashlib.sha256(data).hexdigest()[:16]}


def build_corpus(data_dir: Path = DATA_DIR, force: bool = False) -> tuple[list[dict], list[dict]]:
    rows = load_manifest()
    dl = [download(r, data_dir, force) for r in rows]
    checks = [inspect(r, data_dir) for r in rows]
    return dl, checks
