"""MaintiDoc Astro — recherche multimodale (ticket 2, repris) exposée comme Retriever LangChain.

Chaîne : hybride Qdrant (BGE-M3 dense + BM25, RRF)  ->  reranker cross-encoder multilingue (mmarco)  ->
sélection des preuves (seuil, budget, ligne de tableau -> tableau entier)  ->  images associées.
Recherche d'images : par texte (CLIP multilingue) ou par photo (CLIP image -> image).
Le filtre d'accès (groupes du rôle) est appliqué DANS Qdrant : un document interdit n'est jamais lu.
"""
from __future__ import annotations

import math
import os
import re
import time

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langsmith import traceable
from pydantic import ConfigDict

import maintidoc_index as X

RERANKER_MODEL = os.getenv("MAINTIDOC_RERANKER", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
MIN_SCORE = float(os.getenv("MAINTIDOC_MIN_SCORE", "0.08"))       # calibré à l'évaluation (notebook 03, §6)
EVIDENCE_CHARS = int(os.getenv("MAINTIDOC_EVIDENCE_CHARS", "3600"))
MAX_EVIDENCE = 5

FR_WORDS = set("le la les des un une est sont du de que qui quoi quelle quel quels quelles comment pourquoi où dans "
               "pour avec sur par mais donc car ce cette ces mon ma mes je tu il nous vous ils au aux étoile galaxie "
               "distance taille télescope miroir".split())
EN_WORDS = set("the a an is are of and what which who how why where in on for with by but this that these those "
               "my i you he we they does do did star galaxy size telescope mirror show".split())


def detect_lang(text: str) -> str:
    """'fr' ou 'en' : mots-outils + accents (robuste sur des questions courtes)."""
    toks = re.findall(r"[a-zà-ÿ']+", (text or "").lower())
    fr = sum(t in FR_WORDS for t in toks) + 2 * len(re.findall(r"[éèêàùçôîû]", text or ""))
    en = sum(t in EN_WORDS for t in toks)
    return "en" if en > fr else "fr"


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


STRONG_SCORE = float(os.getenv("MAINTIDOC_STRONG_SCORE", "0.6"))   # reranker très sûr : pas de contrôle de couverture
MIN_COVERAGE = float(os.getenv("MAINTIDOC_MIN_COVERAGE", "0.34"))  # part des mots de la question présents dans les sources
QUESTION_WORDS = set("comment pourquoi quelle quelles quel quels quoi explique expliquer expliquez donne donner decris "
                     "decrire peux pouvez permet permettent what which how does explain describe tell give about "
                     "est-ce qu'est-ce cela".split())
_IMPERATIFS = (r"calculez|mesurez|d[ée]terminez|tracez|utilisez|estimez|reportez|notez|lisez|regardez|comparez|"
               r"trouvez|consid[ée]rez|faites|v[ée]rifiez|[ée]crivez|r[ée]pondez|expliquez|d[ée]duisez|placez|"
               r"rep[ée]rez|choisissez|essayez")
_CONSIGNE = re.compile(
    rf"\b({_IMPERATIFS})\b"                                     # impératif n'importe où dans la phrase
    r"|^(use|compute|calculate|measure|plot|determine|estimate|write|find|now)\b|\bvous (avez|pouvez|devez|allez|devriez|obtenez|trouverez)\b|\bvotre (travail|calculatrice|"
    r"r[ée]ponse|r[ée]sultat|tableur)\b|\bnotre objectif\b|\bobjectif \d|\bse trouvent? (aux? )?pages?\b"
    r"|\byou (can|should|will|have to|must)\b|\byour (task|calculator|answer)\b", re.I)


def consigne_ratio(text: str) -> float:
    """Part de phrases qui sont des consignes d'exercice (impératif, « vous avez maintenant… », renvois de pages)."""
    sents = [x for x in re.split(r"(?<=[.!?])\s+", text or "") if len(x) > 15]
    if not sents:
        return 0.0
    return sum(bool(_CONSIGNE.search(x.strip())) for x in sents) / len(sents)


def coverage(question: str, evidence: list[dict]) -> float:
    """Part des mots porteurs de la question retrouvés dans les meilleurs passages (texte, titre, section)."""
    qt = {t for t in X.terms(question) if len(t) > 3 and t not in QUESTION_WORDS} or set(X.terms(question))
    if not qt:
        return 1.0
    src = set()
    for e in evidence:
        src |= set(X.terms(f"{e.get('text', '')} {e.get('titre', '')} {e.get('section', '')}"))
    # correspondance souple sur le début du mot (céphéide/céphéides, mesurer/mesure)
    hit = sum(any(w == t or (len(t) > 5 and w.startswith(t[:6])) for w in src) for t in qt)
    return hit / len(qt)


def load_reranker(device: str | None = None):
    import torch
    from sentence_transformers import CrossEncoder
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return CrossEncoder(RERANKER_MODEL, device=device, max_length=512)


class AstroSearch:
    """Regroupe index, encodeurs et reranker (chargés une fois)."""

    def __init__(self, index: X.AstroIndex, embedder, clip_text=None, clip_image=None, reranker=None):
        self.index, self.embedder, self.clip_text, self.clip_image, self.reranker = \
            index, embedder, clip_text, clip_image, reranker

    @classmethod
    def load(cls, path=X.QDRANT_PATH, with_clip=True, with_reranker=True):
        emb = X.Embedder()
        clip_image, clip_text = X.load_clip_models() if with_clip else (None, None)
        return cls(X.AstroIndex(path), emb, clip_text, clip_image, load_reranker() if with_reranker else None)

    # ---------------------------------------------------------------------------------------------
    def fetch(self, document_id: str, element_ids: list[str]) -> dict[str, dict]:
        from qdrant_client import models as qm
        flt = qm.Filter(must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=document_id)),
                              qm.FieldCondition(key="element_id", match=qm.MatchAny(any=list(element_ids)))])
        pts, _ = self.index.client.scroll(X.TEXT_COLLECTION, scroll_filter=flt, limit=len(element_ids) + 5,
                                          with_payload=True, with_vectors=False)
        return {p.payload["element_id"]: p.payload for p in pts}

    def rerank(self, question: str, hits: list[dict]) -> list[dict]:
        if not hits:
            return []
        if self.reranker is None:                                # sans reranker : ordre RRF, score décroissant
            for i, h in enumerate(hits):
                h["rerank_score"] = round(1 / (1 + i), 4)
            return hits
        raw = self.reranker.predict([(question, h["text"][:1500]) for h in hits], show_progress_bar=False)
        for h, s in zip(hits, raw):
            s = float(s)
            h["rerank_score"] = round(s if 0 <= s <= 1 else _sigmoid(s), 4)
        return sorted(hits, key=lambda h: -h["rerank_score"])

    @staticmethod
    def fuse(ranked: list[dict], w_rerank: float = 0.7) -> list[dict]:
        """Score final = 0,7 × reranker (normalisé sur la liste) + 0,3 × rang de la recherche hybride.
        Quand le reranker hésite (scores faibles et serrés), le rang hybride départage ; le seuil d'abstention
        reste appliqué sur le score BRUT du reranker (`rerank_score`)."""
        if not ranked:
            return ranked
        hi, lo = max(h["rerank_score"] for h in ranked), min(h["rerank_score"] for h in ranked)
        n = len(ranked)
        for h in ranked:
            r_norm = (h["rerank_score"] - lo) / (hi - lo) if hi > lo else 1.0
            h_norm = 1 - (h.get("hybrid_rank", n) - 1) / max(1, n - 1)
            h["fusion_score"] = round(w_rerank * r_norm + (1 - w_rerank) * h_norm, 4)
        return sorted(ranked, key=lambda h: -h["fusion_score"])

    @traceable(name="recherche_hybride_rerank", run_type="retriever")
    def search(self, question: str, groups: list[str], top_k: int = 16, modalities: set[str] | None = None) -> dict:
        t0 = time.perf_counter()
        hits = self.index.search_text(question, self.embedder, groups, top_k=top_k)
        if modalities:
            hits = [h for h in hits if h["modality"] in modalities]
        for i, h in enumerate(hits):
            h["hybrid_rank"] = i + 1
        ranked = self.fuse(self.rerank(question, hits))
        qt = {t for t in X.terms(question) if len(t) > 3}
        if qt:                                   # la question nomme le document (« exercice sur la supernova »…)
            for h in ranked:
                h["fusion_score"] = round(h["fusion_score"] + 0.15 * len(qt & set(X.terms(h.get("titre", "")))) / len(qt), 4)
            ranked.sort(key=lambda h: -h["fusion_score"])
        if re.search(r"corrig|solution|guide|professeur|enseignant|teacher|r[ée]ponses? attendues?|expected answers?",
                     question, re.I):
            # question sur un corrigé (rôle formateur) : les passages du guide de l'enseignant passent devant
            for h in ranked:
                if "enseignants" in (h.get("access_groups") or []):
                    h["fusion_score"] = round(h["fusion_score"] + 0.15, 4)
            ranked.sort(key=lambda h: -h["fusion_score"])
        if not re.search(r"exercice|exercise|consigne|calcul|corrig|[ée]tape|step", question, re.I):
            # question de compréhension (« comment… », « pourquoi… ») : un passage qui n'est qu'une consigne
            # d'exercice (« Calculez… », « Vous avez maintenant… ») explique moins bien qu'un passage de cours
            for h in ranked:
                h["fusion_score"] = round(h["fusion_score"] - 0.25 * consigne_ratio(h.get("text", "")), 4)
            ranked.sort(key=lambda h: -h["fusion_score"])
        sel = self.select(ranked)
        cov = coverage(question, sel["evidence"][:3])
        same_lang = not sel["evidence"] or detect_lang(question) == (sel["evidence"][0].get("langue") or detect_lang(question))
        if sel["evidence"] and same_lang and sel["best_score"] < STRONG_SCORE and cov < MIN_COVERAGE:
            # hors corpus : les passages trouvés ne parlent pas de ce que demande la question -> « je ne sais pas »
            sel["weak"] = True
        sel["couverture"] = round(cov, 2)
        return {**sel, "ranked": ranked, "latency_s": round(time.perf_counter() - t0, 2)}

    def select(self, ranked: list[dict], max_items=MAX_EVIDENCE, max_chars=EVIDENCE_CHARS, min_score=MIN_SCORE) -> dict:
        texts, images, used, seen = [], [], 0, set()
        best = max((h["rerank_score"] for h in ranked), default=0.0)
        for h in ranked:
            if len(texts) >= max_items or used >= max_chars or h["rerank_score"] < min_score:
                break
            item = dict(h)
            if h["modality"] == "table_row" and h.get("parent_id"):
                parent = self.fetch(h["document_id"], [h["parent_id"]]).get(h["parent_id"])
                if parent and len(parent["text"]) <= 1800:
                    item = {**parent, "rerank_score": h["rerank_score"], "matched_row": h["element_id"]}
            key = (item["document_id"], item["element_id"])
            if key in seen:
                continue
            seen.add(key)
            item["excerpt"] = item["text"][:min(1400, max_chars - used)]
            used += len(item["excerpt"])
            item["ref"] = f"S{len(texts) + 1}"
            texts.append(item)
            # une image n'accompagne la réponse que si elle a une légende ou du texte lu dedans (pas de portrait
            # ou de photo décorative sans rapport, même venant de la bonne page)
            if item["modality"] == "figure" and item.get("image_path") and len(images) < 2 \
                    and (item.get("caption") or item.get("ocr")):
                images.append({k: item.get(k) for k in ("document_id", "page", "image_path", "caption", "ref")})
        return {"evidence": texts, "images": images, "best_score": float(best), "weak": best < min_score}

    @staticmethod
    def visual_query(q: str) -> str:
        """« Montre-moi une image de la nébuleuse de l'Œil de Chat » -> « nébuleuse de l'Œil de Chat »."""
        q = re.sub(r"\b(montre[- ]?moi|affiche[- ]?moi|montrez[- ]?moi|show me|find|trouve[- ]?moi|je veux voir|"
                   r"peux[- ]tu (me )?montrer|can you show( me)?)\b", " ", q, flags=re.I)
        q = re.sub(r"\b(une|des|les|la|le|an?|the|some)?\s*(images?|photos?|pictures?|illustrations?|figures?)\s*"
                   r"(de la|de l['’]|du|des|de|d['’]|of( the)?)?\s*", " ", q, flags=re.I)
        return re.sub(r"\s+", " ", q).strip(" ?.!") or q

    @traceable(name="recherche_images", run_type="retriever")
    def search_images(self, query: str, groups: list[str], top_k: int = 4) -> list[dict]:
        """Texte -> images (CLIP multilingue), recoupé avec les descriptions de figures (BGE-M3 + reranker)
        et un bonus lexical sur les noms propres de la demande (« Œil de Chat », « Sombrero », « M100 »)."""
        query = self.visual_query(query)
        found = {}
        if self.clip_text is not None:
            for h in self.index.search_images(query, self.clip_text, groups, top_k=top_k * 2):
                found[(h["document_id"], h["element_id"])] = {**h, "clip": h["score"]}
        for h in self.index.search_text(query, self.embedder, groups, top_k=40):
            if h["modality"] == "figure" and h.get("parent_id"):
                key = (h["document_id"], h["parent_id"])
                found.setdefault(key, {**h, "element_id": h["parent_id"], "clip": 0.0})["desc"] = h["text"]
        cands = list(found.values())
        for c in cands:
            c["text"] = c.get("desc") or f"{c.get('caption', '')} {c.get('context', '')}".strip() or c.get("titre", "")
        ranked = self.rerank(query, cands)
        key_terms = {t for t in X.terms(query) if len(t) > 3 or any(ch.isdigit() for ch in t)}
        def lex(text: str) -> float:
            return len(key_terms & set(X.terms(text or ""))) / len(key_terms) if key_terms else 0.0
        for c in ranked:
            # noms retrouvés DANS la légende ou le texte de l'image (fort) ; dans le texte voisin seulement (faible) ;
            # une image sans légende ni texte lu n'est appuyée que par sa page -> pénalité
            own = f"{c.get('caption', '')} {c.get('ocr', '')}"
            lex_own, lex_ctx, lex_title = lex(own), lex(c.get("context", "")), lex(c.get("titre", ""))
            no_label = 0.0 if own.strip() else 0.12
            c["lex_own"], c["lex_title"] = round(lex_own, 3), round(lex_title, 3)
            c["score_final"] = round(0.45 * c["rerank_score"] + 0.25 * max(0.0, (c["clip"] - 0.15) * 4)
                                     + 0.25 * lex_own + 0.05 * lex_ctx + 0.25 * lex_title - no_label, 4)
        return sorted(ranked, key=lambda c: -c["score_final"])[:top_k]

    @traceable(name="recherche_par_photo", run_type="retriever")
    def search_by_photo(self, image, groups: list[str], top_k: int = 4) -> list[dict]:
        """Photo -> images du corpus (CLIP image -> image)."""
        from PIL import Image
        if self.clip_image is None:
            return []
        im = image if isinstance(image, Image.Image) else Image.open(image)
        vec = self.clip_image.encode([im.convert("RGB")], normalize_embeddings=True)[0].tolist()
        res = self.index.client.query_points(X.VISUAL_COLLECTION, query=vec, limit=top_k,
                                             query_filter=self.index.access_filter(groups), with_payload=True)
        return [{**p.payload, "score": float(p.score)} for p in res.points]


class AstroRetriever(BaseRetriever):
    """Retriever LangChain : `retriever.invoke(question)` -> Documents (preuves), visible comme tel dans LangSmith."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    engine: AstroSearch
    groups: list[str]
    top_k: int = 16

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        res = self.engine.search(query, self.groups, self.top_k)
        return [Document(page_content=e["excerpt"],
                         metadata={k: e.get(k) for k in ("ref", "document_id", "titre", "page", "modality", "langue",
                                                         "access_groups", "rerank_score", "image_path", "caption",
                                                         "source_url", "droits", "element_id")})
                for e in res["evidence"]] or []
