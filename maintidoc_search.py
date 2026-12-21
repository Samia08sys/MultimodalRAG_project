"""MaintiDoc — ticket « Améliorer la recherche » (s'appuie sur maintidoc_rag.py et les collections Qdrant).

Ajouts par rapport au ticket « stockage vectoriel » :
  * éléments plus fins : passages (paragraphes regroupés par section), LIGNES de tableaux, descriptions de
    figures enrichies par OCR local (RapidOCR), OCR des pages scannées ;
  * recherche HYBRIDE dans Qdrant : dense BGE-M3 + lexical BM25 (vecteurs creux, IDF calculé par Qdrant),
    fusionnés par RRF côté serveur -> retrouve les codes exacts (AL-04, INC-117, B03…) ;
  * recherche visuelle avec un encodeur texte CLIP MULTILINGUE (question en français, sans traduction) ;
  * RERANKER multilingue (cross-encoder) sur les candidats textuels et les descriptions OCR (CDC §4.2, étape 4) ;
  * sélection des preuves : seuil, budget, dédoublonnage par parent, abstention sans appel au VLM ;
  * vérification des citations : structure + SOUTIEN des phrases + codes absents des sources (CDC §4.2) ;
  * métriques Recall@5, nDCG@5, MRR@10 (CDC §10).
"""
from __future__ import annotations

import io
import math
import os
import re
import unicodedata
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import maintidoc_rag as M

HYBRID_COLLECTION = "maintidoc_text_v2"
INDEX_VERSION = "v2"
PROMPT_VERSION = "answer_v2"
RERANKER_MODEL = os.getenv("MAINTIDOC_RERANKER", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
CLIP_TEXT_MULTI = "sentence-transformers/clip-ViT-B-32-multilingual-v1"  # compatible avec les vecteurs image CLIP B/32
MIN_RERANK_SCORE = float(os.getenv("MAINTIDOC_MIN_SCORE", "0.05"))       # à calibrer (section 9 du notebook 03)
EVIDENCE_CHARS = int(os.getenv("MAINTIDOC_EVIDENCE_CHARS", "3500"))      # texte de preuves envoyé au modèle (vitesse)

STOPWORDS = set("""a au aux avec ce ces dans de des du elle en et eux il ils je la le les leur lui ma mais me meme
mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre
vous c d j l m n s t y est sont etre ete fait faire peut doit quel quelle quels quelles comment quoi
the of and to in is for on""".split())


# ====================================================================== 1. ÉLÉMENTS PLUS FINS ====
def get_ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def ocr_image(engine, image, min_score=0.6) -> str:
    """OCR local : renvoie les lignes lues (haut -> bas, gauche -> droite), corrige « FIG-o4 » en « FIG-04 »."""
    res, _ = engine(image)
    lines = sorted([(round(b[0][1] / 20), b[0][0], t) for b, t, s in (res or []) if float(s) >= min_score
                    and not re.match(r"^SAN-MAN-0+1\s*[|I]", t)])          # même ligne si |Δy| < 20 px ; pied de page exclu
    text = " ; ".join(t for *_, t in lines)
    return re.sub(r"F[Il1i]G-[oO0](\d)", r"FIG-0\1", text)


def _base(r: dict) -> dict:
    keys = ("document_id", "document_version", "document_sha256", "equipment_type", "access_groups", "page")
    return {k: r[k] for k in keys}


def build_elements(ex: dict, pdf_data: bytes | None = None, ocr_engine=None) -> list[dict]:
    """Passages, tableaux + lignes, descriptions de figures (légende + annexe + OCR), pages scannées (OCR)."""
    elements = []
    # -- passages : paragraphes regroupés sous leur titre de section (≈ 300-700 caractères)
    for t in ex["texts"]:
        section, buf, n = "", [], 0

        def flush():
            nonlocal buf, n
            if buf:
                n += 1
                body = " ".join(buf)
                elements.append({**_base(t), "element_id": f"p{t['page']:02d}_passage_{n:02d}", "modality": "passage",
                                 "parent_id": t["element_id"], "text": f"{section}\n{body}".strip() if section else body})
                buf = []

        for para in t["text"].split("\n"):
            if M.FIG_RE.match(para):
                continue                                   # les légendes vont dans les descriptions de figures
            is_title = len(para) < 70 and not para.rstrip().endswith(".")
            if is_title:
                flush()
                section = para if re.match(r"^\d+\.", para) or not section else f"{section.splitlines()[0]} > {para}"
                continue
            buf.append(para)
            if sum(len(b) for b in buf) > 450:
                flush()
        flush()
    # -- tableaux : tableau complet (contexte) + une entrée par ligne (précision)
    for tab in ex["tables"]:
        first = tab["text"].split("\n", 1)[0]
        title = "" if first.startswith("|") else first
        elements.append({**_base(tab), "element_id": tab["element_id"], "modality": "table", "parent_id": None,
                         "text": tab["text"]})
        for i, row in enumerate(tab["rows"], 1):
            cells = " ; ".join(f"{h}: {v}" for h, v in zip(tab["header"], row) if v)
            elements.append({**_base(tab), "element_id": f"{tab['element_id']}_r{i:02d}", "modality": "table_row",
                             "parent_id": tab["element_id"], "text": f"[{title}] {cells}" if title else cells})
    # -- figures : légende + description de l'annexe + texte lu par OCR
    annex = {}
    for tab in ex["tables"]:
        if [h.lower() for h in tab["header"][:3]] == ["reference", "type", "contenu"]:
            annex.update({r[0]: r[2] for r in tab["rows"]})
    for img in ex["images"]:
        if img["modality"] != "schema":
            continue
        ocr = ocr_image(ocr_engine, img["image_path"]) if ocr_engine else ""
        text = f"{img['figure_id']} (page {img['page']}) — {img['caption']}"
        if annex.get(img["figure_id"]):
            text += f"\nDescription (annexe) : {annex[img['figure_id']]}"
        if ocr:
            text += f"\nTexte lu dans la figure (OCR) : {ocr}"
        elements.append({**_base(img), "element_id": f"{img['element_id']}_desc", "modality": "figure",
                         "parent_id": img["element_id"], "figure_id": img["figure_id"], "caption": img["caption"],
                         "image_path": img["image_path"], "ocr": ocr, "text": text})
    # -- pages sans couche texte (scannées) : rendu + OCR
    if pdf_data is not None and ocr_engine is not None:
        import pymupdf
        with_text = {t["page"] for t in ex["texts"]}
        doc = pymupdf.open(stream=pdf_data, filetype="pdf")
        ref = ex["texts"][0] if ex["texts"] else None
        for page in doc:
            p = page.number + 1
            if p in with_text or ref is None or not page.get_images():
                continue                     # page scannée = sans texte exploitable mais avec une image
            png = page.get_pixmap(dpi=150).tobytes("png")
            txt = ocr_image(ocr_engine, png)
            if len(txt) > 20:
                elements.append({**_base(ref), "page": p, "element_id": f"p{p:02d}_ocr", "modality": "ocr_page",
                                 "parent_id": None, "text": f"Texte OCR de la page {p} : {txt}"})
        doc.close()
    return elements


# ============================================================================ 2. BM25 (creux) ====
def terms(text: str) -> list[str]:
    """Normalisation : minuscules, sans accents ; garde les codes entiers (al-04) ET leurs parties (al, 04)."""
    t = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    out = []
    for tok in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", t):
        if tok in STOPWORDS or len(tok) == 1:
            continue
        out.append(tok)
        if "-" in tok:
            out += [p for p in tok.split("-") if p not in STOPWORDS and len(p) > 1]
    return out


def bm25_doc(text: str, k1=1.2, b=0.75, avgdl=60.0):
    """Saturation BM25 de la fréquence des termes ; l'IDF est appliqué par Qdrant (Modifier.IDF)."""
    from qdrant_client import models as qm
    tf = {}
    toks = terms(text)
    for tok in toks:
        idx = zlib.crc32(tok.encode())
        tf[idx] = tf.get(idx, 0) + 1
    dl = len(toks) or 1
    vals = {i: f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl)) for i, f in tf.items()}
    return qm.SparseVector(indices=list(vals), values=list(vals.values()))


def bm25_query(text: str):
    from qdrant_client import models as qm
    idx = sorted({zlib.crc32(tok.encode()) for tok in terms(text)})
    return qm.SparseVector(indices=idx, values=[1.0] * len(idx))


# ===================================================================== 3. INDEX HYBRIDE QDRANT ==
class HybridIndex:
    """Collection maintidoc_text_v2 : vecteur dense « dense » (BGE-M3) + vecteur creux « bm25 ».
    Utilise le client du MaintiDocStore (en mode local, un seul client peut ouvrir qdrant_storage/)."""

    def __init__(self, store: M.MaintiDocStore):
        self.store, self.client = store, store.client

    def ensure(self, dim: int = 1024) -> None:
        from qdrant_client import models as qm
        if not self.client.collection_exists(HYBRID_COLLECTION):
            self.client.create_collection(
                HYBRID_COLLECTION,
                vectors_config={"dense": qm.VectorParams(size=dim, distance=qm.Distance.COSINE)},
                sparse_vectors_config={"bm25": qm.SparseVectorParams(modifier=qm.Modifier.IDF)})

    def _existing(self, document_id: str) -> dict:
        return self.store._existing(HYBRID_COLLECTION, document_id)

    def _v1_vectors(self, document_id: str) -> dict:
        """Vecteurs denses déjà présents dans maintidoc_text (ticket précédent) : réutilisés si texte identique."""
        from qdrant_client import models as qm
        if not self.client.collection_exists(M.TEXT_COLLECTION):
            return {}
        flt = qm.Filter(must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=document_id))])
        out, offset = {}, None
        while True:
            pts, offset = self.client.scroll(M.TEXT_COLLECTION, scroll_filter=flt, limit=256, offset=offset,
                                             with_payload=True, with_vectors=True)
            out.update({p.payload["text"]: p.vector for p in pts})
            if offset is None:
                return out

    def sync(self, elements: list[dict], embed_model, progress=print) -> dict:
        from qdrant_client import models as qm
        if not elements:
            return {}
        doc_id = elements[0]["document_id"]
        existing, reuse = self._existing(doc_id), self._v1_vectors(doc_id)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        todo, unchanged = [], 0
        for e in elements:
            h = M.sha256_text(f"{INDEX_VERSION}|{M.BGE_MODEL}|{e['text']}")
            old = existing.get(e["element_id"])
            if old and old.get("content_hash") == h and old.get("access_groups") == e["access_groups"] \
                    and old.get("document_version") == e["document_version"]:
                unchanged += 1
            else:
                todo.append((e, h, "modifié" if old else "ajouté"))
        missing = [e for e, _, _ in todo if e["text"] not in reuse]
        if missing:
            progress(f"Encodage BGE-M3 de {len(missing)} élément(s) (≈3 s chacun sur CPU)…")
        computed = dict(zip([e["element_id"] for e in missing],
                            embed_model.get_text_embedding_batch([e["text"] for e in missing]) if missing else []))
        points = []
        for e, h, _ in todo:
            dense = computed[e["element_id"]] if e["element_id"] in computed else reuse[e["text"]]
            payload = {**e, "content_hash": h, "embed_model": M.BGE_MODEL, "index_version": INDEX_VERSION,
                       "indexed_at": now}
            points.append(qm.PointStruct(id=M.MaintiDocStore.point_id(doc_id, e["element_id"]),
                                         vector={"dense": [float(x) for x in dense], "bm25": bm25_doc(e["text"])},
                                         payload=payload))
        for i in range(0, len(points), 64):
            self.client.upsert(HYBRID_COLLECTION, points=points[i:i + 64])
        current = {e["element_id"] for e in elements}
        stale = [v["id"] for eid, v in existing.items() if eid not in current]
        if stale:
            self.client.delete(HYBRID_COLLECTION, points_selector=qm.PointIdsList(points=stale))
        return {"ajoutés": sum(s == "ajouté" for *_, s in todo), "modifiés": sum(s == "modifié" for *_, s in todo),
                "inchangés": unchanged, "supprimés": len(stale), "vecteurs réutilisés": len(todo) - len(missing)}

    # --- recherche -------------------------------------------------------------------------------
    def search(self, question: str, embed_model, top_k=12, groups=M.DEFAULT_GROUPS, document_id=None,
               mode: str = "hybride", equipment_type: str | None = None) -> list[dict]:
        """mode = « hybride » (dense + BM25, RRF dans Qdrant), « dense » ou « bm25 »."""
        from qdrant_client import models as qm
        flt = self.store._filter(groups, document_id, equipment_type)
        if mode == "bm25":
            res = self.client.query_points(HYBRID_COLLECTION, query=bm25_query(question), using="bm25",
                                           limit=top_k, query_filter=flt, with_payload=True)
        else:
            dense = [float(x) for x in embed_model.get_query_embedding(question)]
            if mode == "dense":
                res = self.client.query_points(HYBRID_COLLECTION, query=dense, using="dense", limit=top_k,
                                               query_filter=flt, with_payload=True)
            else:
                res = self.client.query_points(
                    HYBRID_COLLECTION, limit=top_k, with_payload=True, query=qm.FusionQuery(fusion=qm.Fusion.RRF),
                    prefetch=[qm.Prefetch(query=dense, using="dense", limit=top_k * 2, filter=flt),
                              qm.Prefetch(query=bm25_query(question), using="bm25", limit=top_k * 2, filter=flt)])
        return [{**p.payload, "kind": "text", "rank": r, "score": float(p.score), "branch": mode}
                for r, p in enumerate(res.points, 1)]

    def get(self, document_id: str, element_ids: list[str]) -> dict[str, dict]:
        ids = [M.MaintiDocStore.point_id(document_id, e) for e in element_ids]
        return {p.payload["element_id"]: p.payload for p in self.client.retrieve(HYBRID_COLLECTION, ids=ids)}


# ============================================================== 4. RECHERCHE VISUELLE MULTILINGUE ==
def load_clip_text_multi():
    from sentence_transformers import SentenceTransformer
    try:
        return SentenceTransformer(CLIP_TEXT_MULTI, device="cpu", local_files_only=True)
    except OSError:
        return SentenceTransformer(CLIP_TEXT_MULTI, device="cpu")


def visual_search(store: M.MaintiDocStore, text_encoder, query: str, top_k=5, groups=M.DEFAULT_GROUPS,
                  document_id=None, equipment_type: str | None = None) -> list[dict]:
    """Question (français possible) -> vecteur texte CLIP multilingue -> collection maintidoc_visual."""
    qv = np.asarray(text_encoder.encode([query], normalize_embeddings=True), dtype="float32")[0]
    return [{**p.payload, "kind": "image", "rank": r, "score": float(p.score), "branch": "clip"}
            for r, p in enumerate(store.search(M.VISUAL_COLLECTION, qv, top_k, groups, document_id, equipment_type), 1)]


# ======================================================================= 5. FUSION + RERANKER ====
def fuse_candidates(text_hits: list[dict], visual_hits: list[dict], k=60, limit=15) -> list[dict]:
    """RRF au niveau des ÉLÉMENTS : une image trouvée par CLIP est représentée par sa description de figure
    (légende + OCR), ce qui permet au reranker de la comparer aux passages textuels."""
    scores, items = {}, {}
    for h in text_hits:
        key = (h["document_id"], h["element_id"])
        scores[key] = scores.get(key, 0) + 1 / (k + h["rank"])
        items.setdefault(key, {**h, "rank_text": h["rank"]})
    for h in visual_hits:
        key = (h["document_id"], f"{h['element_id']}_desc")
        scores[key] = scores.get(key, 0) + 1 / (k + h["rank"])
        items.setdefault(key, {"document_id": h["document_id"], "element_id": key[1], "page": h["page"],
                               "modality": "figure", "parent_id": h["element_id"], "figure_id": h.get("figure_id"),
                               "caption": h.get("caption"), "image_path": h.get("image_path"), "text": None})
        items[key]["rank_clip"] = h["rank"]
    order = sorted(scores, key=lambda key: -scores[key])[:limit]
    return [{**items[key], "rrf": round(scores[key], 5), "fused_rank": i} for i, key in enumerate(order, 1)]


def get_reranker():
    from sentence_transformers import CrossEncoder
    try:
        return CrossEncoder(RERANKER_MODEL, device="cpu", local_files_only=True, max_length=512)
    except (OSError, TypeError):
        return CrossEncoder(RERANKER_MODEL, device="cpu", max_length=512)


def _sigmoid(x):
    return 1 / (1 + math.exp(-x)) if -50 < x < 50 else (1.0 if x > 0 else 0.0)


def rerank(reranker, question: str, candidates: list[dict], index: HybridIndex | None = None) -> list[dict]:
    """Score de pertinence (0-1) question / texte de chaque candidat ; trie par score décroissant."""
    if index is not None:
        for doc in {c["document_id"] for c in candidates if not c.get("text")}:
            missing = [c["element_id"] for c in candidates if c["document_id"] == doc and not c.get("text")]
            found = index.get(doc, missing)
            for c in candidates:
                if c["document_id"] == doc and not c.get("text") and c["element_id"] in found:
                    c["text"] = found[c["element_id"]]["text"]
    pool = [c for c in candidates if c.get("text")]
    if not pool:
        return []
    raw = reranker.predict([(question, c["text"][:1500]) for c in pool], show_progress_bar=False)
    raw = np.asarray(raw, dtype="float64").ravel()
    probs = raw if (raw.min() >= 0 and raw.max() <= 1) else np.array([_sigmoid(x) for x in raw])
    for c, s in zip(pool, probs):
        c["rerank_score"] = round(float(s), 4)
    return sorted(pool, key=lambda c: -c["rerank_score"])


# ====================================================================== 6. SÉLECTION DES PREUVES ==
def select_evidence(ranked: list[dict], index: HybridIndex, max_items=4, max_chars=None, max_images=1,
                    min_score=None, table_full_limit=1800) -> dict:
    """Prend les meilleurs candidats au-dessus du seuil, remonte chaque ligne de tableau à son tableau (si court),
    dédoublonne par élément, respecte un budget de caractères et joint l'image des figures retenues."""
    min_score = MIN_RERANK_SCORE if min_score is None else min_score
    max_chars = EVIDENCE_CHARS if max_chars is None else max_chars
    texts, images, used, seen = [], [], 0, set()
    best = ranked[0].get("rerank_score", 1.0) if ranked else 0.0
    for c in ranked:
        if len(texts) >= max_items or used >= max_chars or c.get("rerank_score", 1.0) < min_score:
            break
        item = dict(c)
        if c["modality"] == "table_row":
            parent = index.get(c["document_id"], [c["parent_id"]]).get(c["parent_id"])
            if parent and len(parent["text"]) <= table_full_limit:
                item = {**parent, "rerank_score": c.get("rerank_score"), "matched_row": c["element_id"]}
        key = (item["document_id"], item["element_id"])
        if key in seen:
            continue
        seen.add(key)
        excerpt = item["text"][:min(2200, max_chars - used)]
        used += len(excerpt)
        texts.append({**item, "kind": "text", "excerpt": excerpt})
        if item["modality"] == "figure" and len(images) < max_images:
            images.append({"kind": "image", "document_id": item["document_id"], "page": item["page"],
                           "element_id": item["parent_id"], "figure_id": item["figure_id"],
                           "caption": item["caption"], "image_path": item["image_path"]})
    return {"texts": texts, "images": images, "best_score": float(best),
            "weak": bool(best < min_score), "min_score": float(min_score)}


def abstain_answer(question: str, best: float) -> dict:
    """Réponse d'abstention produite SANS appel au VLM (CDC §8 : aucune source pertinente accessible)."""
    return {"status": "insufficient_evidence",
            "answer": "Je ne trouve pas de passage suffisamment pertinent dans les documents autorisés pour répondre.",
            "citations": [], "uncertainties": [f"Meilleur score de pertinence : {best:.3f} (seuil {MIN_RERANK_SCORE})."],
            "clarification_question": "Pouvez-vous préciser l'équipement, le code d'alarme ou la procédure concernés ?"}


def run_search(question: str, store: M.MaintiDocStore, index: HybridIndex, embed_model, clip_text=None,
               reranker=None, groups=M.DEFAULT_GROUPS, document_id=None, visual_query: str | None = None,
               max_images=1, top_text=12, top_images=5, equipment_type: str | None = None) -> dict:
    """Pipeline de recherche du ticket : hybride (dense+BM25) + CLIP multilingue -> RRF par élément ->
    reranker -> sélection des preuves. Sans reranker : ordre de la fusion RRF (seuil désactivé)."""
    import time
    t0 = time.perf_counter()
    text_hits = index.search(question, embed_model, top_text, groups, document_id, equipment_type=equipment_type)
    visual_hits = visual_search(store, clip_text, visual_query or question, top_images, groups, document_id,
                                equipment_type) \
        if clip_text is not None else []
    fused = fuse_candidates(text_hits, visual_hits)
    if reranker is not None:
        ranked = rerank(reranker, question, fused, index)
        selection = select_evidence(ranked, index, max_images=max_images)
    else:
        ranked = [c for c in fused if c.get("text")] + [c for c in fused if not c.get("text")]
        for c in ranked:
            if not c.get("text"):
                c["text"] = index.get(c["document_id"], [c["element_id"]]).get(c["element_id"], {}).get("text", "")
        selection = select_evidence(ranked, index, max_images=max_images, min_score=-1.0)
    return {"question": question, "text_hits": text_hits, "visual_hits": visual_hits, "fused": fused,
            "ranked": ranked, **selection, "latency_s": round(time.perf_counter() - t0, 2),
            "versions": {"index": INDEX_VERSION, "embed": M.BGE_MODEL, "clip_text": CLIP_TEXT_MULTI,
                         "reranker": RERANKER_MODEL if reranker is not None else None, "prompt": PROMPT_VERSION}}


# ===================================================================== 7. VÉRIFICATION CITATIONS ==
CODE_RE = re.compile(r"\b(?:[A-Z]{1,5}-[A-Z]{2,4}-\d{1,3}|[A-Z]{2,5}-[A-Z]{0,3}-?\d{1,3}|[A-Z]\d{2})\b")


def verify_citations(answer: dict, allowed: dict, n_pages: int, reranker=None, support_threshold=0.3) -> dict:
    """1) contrôle structurel ; 2) pour chaque phrase de la réponse, score de SOUTIEN = meilleur score du
    cross-encoder entre la phrase et les sources citées ; 3) codes (AL-04, INC-117, B03…) absents des sources citées.
    Le score de soutien est un indicateur automatique, pas une preuve : la revue humaine reste nécessaire."""
    structural = M.check_answer(answer, allowed, n_pages)
    cited = [allowed[r] for r in answer.get("citations", []) if r in allowed]
    sources = cited or list(allowed.values())
    src_text = " ".join((s.get("excerpt") or s.get("text") or "") + " " + (s.get("caption") or "") for s in sources)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?;])\s+", answer.get("answer", "")) if len(s.strip()) > 15]
    rows = []
    if sentences and sources:
        pairs = [(s, (src.get("excerpt") or src.get("text") or src.get("caption") or "")[:1500])
                 for s in sentences for src in sources]
        if reranker is not None:
            raw = np.asarray(reranker.predict(pairs, show_progress_bar=False), dtype="float64").ravel()
            probs = raw if (raw.min() >= 0 and raw.max() <= 1) else np.array([_sigmoid(x) for x in raw])
            probs = probs.reshape(len(sentences), len(sources)).max(axis=1)
        else:
            probs = [None] * len(sentences)
        for s, p in zip(sentences, probs):
            p = None if p is None else float(p)
            codes = [c for c in CODE_RE.findall(s) if c not in src_text]
            ok = bool((p is None or p >= support_threshold) and not codes)
            rows.append({"phrase": s, "soutien": None if p is None else round(float(p), 3),
                         "codes_absents": codes, "soutenue": ok})
    rate = float(sum(r["soutenue"] for r in rows) / len(rows)) if rows else None
    return {"structural_issues": structural, "sentences": rows, "support_rate": rate,
            "citations_used": [r for r in answer.get("citations", []) if r in allowed]}


# ============================================================================ 8. MÉTRIQUES =======
def page_list(hits: list[dict]) -> list[int]:
    out = []
    for h in hits:
        if h["page"] not in out:
            out.append(h["page"])
    return out


def recall_at(pages, gold, k=5):
    return len(gold & set(pages[:k])) / len(gold) if gold else 0.0


def ndcg_at(pages, gold, k=5):
    dcg = sum(1 / math.log2(i + 2) for i, p in enumerate(pages[:k]) if p in gold)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / idcg if idcg else 0.0


def mrr_at(pages, gold, k=10):
    return next((1 / (i + 1) for i, p in enumerate(pages[:k]) if p in gold), 0.0)


def expected_pages(ex: dict, expected: str) -> set[int]:
    records = sorted(ex["texts"] + ex["tables"], key=lambda r: r["page"])
    schemas = [i for i in ex["images"] if i["modality"] == "schema"]
    pages = set()
    for src in [s.strip() for s in expected.split(",")]:
        if src.startswith("FIG-"):
            pages |= {r["page"] for r in schemas if r["figure_id"] == src}
        elif m := re.match(r"Section (\d+)", src):
            pages |= {r["page"] for r in ex["texts"] if r["text"].startswith(f"{m.group(1)}. ")}
        else:
            hit = next((r["page"] for r in records if src in r["text"] and r["page"] != 9), None)
            if hit:
                pages.add(hit)
    return pages


# ================================================================ PHOTO = FIGURE DU MANUEL ? (ticket 6 +) ====
_THUMB_CACHE: dict[str, list] = {}


def _open_rgb(image):
    from PIL import Image as _Image
    im = image if isinstance(image, _Image.Image) else _Image.open(io.BytesIO(image) if isinstance(image, bytes) else image)
    return im.convert("RGB")


def _trim(im):
    """Retire les marges unies (capture d'écran avec bordure blanche ou sombre)."""
    from PIL import ImageChops, Image as _Image
    bg = _Image.new("RGB", im.size, im.getpixel((0, 0)))
    box = ImageChops.difference(im, bg).convert("L").point(lambda v: 255 if v > 24 else 0).getbbox()
    return im.crop(box) if box and (box[2] - box[0]) * (box[3] - box[1]) > 0.2 * im.size[0] * im.size[1] else im


def _thumb(im, size=(48, 32)) -> np.ndarray:
    """Vignette floutée, centrée-réduite : comparaison par corrélation (robuste à la compression et à l'échelle)."""
    from PIL import ImageFilter, Image as _Image
    g = np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(radius=max(im.size) / 160))
                   .resize(size, _Image.BILINEAR), dtype="float32").flatten()
    g -= g.mean()
    n = np.linalg.norm(g)
    return g / n if n > 0 else g


def _figure_thumbs(path: str) -> list[np.ndarray]:
    """Vignettes de la figure entière et de recadrages (photo / capture d'une partie de la figure)."""
    im = _trim(_open_rgb(path))
    w, h = im.size
    out = []
    for f in (1.0, 0.92, 0.85, 0.78, 0.7):
        cw, ch = int(w * f), int(h * f)
        for fx, fy in ((0.5, 0.5), (0, 0), (1, 0), (0, 1), (1, 1)) if f < 1 else ((0.5, 0.5),):
            x0, y0 = int((w - cw) * fx), int((h - ch) * fy)
            out.append(_thumb(im.crop((x0, y0, x0 + cw, y0 + ch))))
    return out


def match_figure(index: "HybridIndex", photo: bytes, groups=M.DEFAULT_GROUPS, min_corr: float = 0.75) -> dict | None:
    """La photo est-elle une figure (ou une capture / un recadrage d'une figure) d'un manuel AUTORISÉ ? Renvoie
    l'élément « figure » le plus corrélé si la corrélation >= min_corr ET nettement meilleure que la 2e figure.
    Aucun modèle (~50 ms) ; une vraie photo d'un panneau physique ne correspondra pas : le modèle l'interprète."""
    from qdrant_client import models as qm
    flt = qm.Filter(must=[qm.FieldCondition(key="access_groups", match=qm.MatchAny(any=list(groups))),
                          qm.FieldCondition(key="modality", match=qm.MatchValue(value="figure"))])
    figures, offset = [], None
    while True:
        pts, offset = index.client.scroll(HYBRID_COLLECTION, scroll_filter=flt, limit=256, offset=offset, with_payload=True)
        figures += [p.payload for p in pts]
        if offset is None:
            break
    try:
        t = _thumb(_trim(_open_rgb(photo)))
    except Exception:
        return None
    scored = []
    for f in figures:
        path = f.get("image_path")
        if not path or not Path(path).is_file():
            continue
        if path not in _THUMB_CACHE:
            _THUMB_CACHE[path] = _figure_thumbs(path)
        scored.append((max(float(t @ x) for x in _THUMB_CACHE[path]), f))
    scored.sort(key=lambda x: -x[0])
    if not scored or scored[0][0] < min_corr or (len(scored) > 1 and scored[0][0] - scored[1][0] < 0.10):
        return None
    return {**scored[0][1], "similarity": round(scored[0][0], 3)}

