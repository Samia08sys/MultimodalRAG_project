"""MaintiDoc Astro — étape 1b : extraction des 25 PDF et index Qdrant multilingue (texte + images).

Chaîne (même principe que MaintiDoc SAN, généralisée à N documents FR/EN) :
  1. extraction PyMuPDF : passages (rattachés à leur titre), tableaux (+ une entrée par ligne), images utiles
     (sans logos, doublons ni pages de crédits) avec leur légende et le texte voisin, rendus de pages dessinées
     en vectoriel (diagrammes, cartes du ciel) ;
  2. métadonnées : document, page, groupe d'accès, langue, objets du ciel cités (M100, NGC 1300, SN 1987A…) ;
  3. pages « guide de l'enseignant » des exercices ESO -> groupe `enseignants` (jamais visibles d'un apprenant) ;
  4. index Qdrant : collection texte hybride (BGE-M3 dense + BM25 creux, fusion RRF) et collection visuelle (CLIP).

Identifiant de point = uuid5(document:élément) : ré-indexer ne crée pas de doublon.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import unicodedata
import uuid
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import maintidoc_corpus as C

WORK_DIR = Path(os.getenv("MAINTIDOC_WORK_DIR", Path(__file__).resolve().parent / "travail"))
INDEX_DIR = WORK_DIR / "index"
QDRANT_PATH = Path(os.getenv("MAINTIDOC_QDRANT_PATH", INDEX_DIR / "qdrant_storage"))
IMAGES_DIR = INDEX_DIR / "images"

TEXT_COLLECTION = "astro_text"          # dense « dense » (BGE-M3, 1024) + creux « bm25 »
VISUAL_COLLECTION = "astro_visual"      # CLIP image (512)
INDEX_VERSION = "astro-v1"
EXTRACT_VERSION = 4                     # à augmenter quand l'extraction change : les JSON en cache sont refaits
BGE_MODEL = "BAAI/bge-m3"
CLIP_IMAGE_MODEL = "sentence-transformers/clip-ViT-B-32"
CLIP_TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"

CHUNK_CHARS = 900                       # taille cible d'un passage
MIN_IMAGE_SIDE = 150                    # px : en dessous = icône, puce, logo
MAX_IMAGE_REPEAT = 3                    # une même image sur > 3 pages = logo / bandeau
TABLE_MIN_DRAWINGS = 4                  # un tableau a au moins quelques traits
TABLE_MAX_DRAWINGS = 3000               # au-delà : illustration vectorielle, pas un tableau
MAX_IMAGE_PIXELS = 80_000_000           # image géante (affiche) : réduite avant décodage complet si possible
VECTOR_PAGE_DRAWINGS = 60               # page « dessinée » (diagramme, carte) sans grande image -> rendu de page

# pages de crédits, colophons, mentions légales : jamais indexées
SKIP_PAGE_RE = re.compile(r"^\s*(colophon|cr[ée]dits?|mentions l[ée]gales|imprint)\b", re.I | re.M)
# début du guide de l'enseignant dans les livrets d'exercices ESA/ESO
TEACHER_RE = re.compile(r"guide\s+(?:de\s+l['’]\s*|du\s+|des\s+|pour\s+l['’]\s*|pour\s+les?\s+)?(?:enseignants?|professeurs?)"
                        r"|teacher['’]?s?\s+guide|\bcorrig[ée]s?\b|\bsolutions?\s+(?:des|aux|de\s+l)"
                        r"|[àa]\s+l['’]\s*attention\s+(?:du|des)\s+(?:professeurs?|enseignants?)"
                        r"|\bpour\s+l['’]\s*enseignant|\br[ée]ponses?\s+aux\s+(?:questions|t[âa]ches)", re.I)
TEACHER_DOCS = {"ESO-EX1-SUPERNOVA", "ESO-EX2-CEPHEIDES", "ESO-EX3-OEIL-DE-CHAT", "ESO-EX4-AMAS"}

# objets du ciel et repères cités -> recherche exacte « sans modèle » (rôle des anciens codes d'alarme)
ENTITY_PATTERNS = [
    (re.compile(r"\bM\s?(\d{1,3})\b"), lambda m: f"M{int(m.group(1))}" if 1 <= int(m.group(1)) <= 110 else None),
    (re.compile(r"\b(NGC|IC)\s?(\d{1,4})\b"), lambda m: f"{m.group(1)} {int(m.group(2))}"),
    (re.compile(r"\bSN\s?(\d{4}[A-Za-z]{0,2})\b"), lambda m: f"SN {m.group(1).upper()}"),
    (re.compile(r"\b(?:Figure|Fig\.)\s?(\d+(?:\.\d+)?)", re.I), lambda m: f"FIG {m.group(1)}"),
    (re.compile(r"\b(?:Tableau|Table)\s?(\d+(?:\.\d+)?)", re.I), lambda m: f"TAB {m.group(1)}"),
]

STOPWORDS = set("""le la les un une des du de d l et ou en au aux a à ce cet cette ces qui que quoi dont où
est sont être été par pour sur dans avec sans plus moins ne pas se sa son ses leur leurs il elle ils elles on
nous vous je tu y the a an of and or in on at to for is are was were be been by with from as that this these
those it its which what who how""".split())


def _clean(t: str) -> str:
    t = t.replace("\u00ad", "").replace("ﬁ", "fi").replace("ﬂ", "fl")
    return re.sub(r"[ \t]+", " ", re.sub(r"-\n(?=[a-zà-ÿ])", "", t)).strip()


def entities(text: str) -> list[str]:
    out = []
    for rx, fmt in ENTITY_PATTERNS:
        for m in rx.finditer(text):
            v = fmt(m)
            if v and v not in out:
                out.append(v)
    return out[:20]


# ========================================================================= 1. EXTRACTION ======
def _page_blocks(page):
    """Blocs de texte avec taille de police dominante (pour reconnaître les titres)."""
    out = []
    for b in page.get_text("dict", sort=True)["blocks"]:
        if b.get("type") != 0:
            continue
        spans = [s for line in b["lines"] for s in line["spans"] if s["text"].strip()]
        if not spans:
            continue
        text = _clean("\n".join("".join(s["text"] for s in line["spans"]) for line in b["lines"]))
        size = Counter(round(s["size"]) for s in spans).most_common(1)[0][0]
        bold = sum(len(s["text"]) for s in spans if s["flags"] & 16) > 0.6 * sum(len(s["text"]) for s in spans)
        out.append({"rect": tuple(b["bbox"]), "text": text, "size": size, "bold": bold})
    return out


def extract_document(row: dict, data_dir: Path = C.DATA_DIR, images_dir: Path = IMAGES_DIR,
                     teacher_from: int | None = None, safe: int = 0) -> dict:
    """Un document du manifeste -> pages, passages, tableaux, images. Ne lit que le PDF déjà sur Drive.
    `teacher_from` : première page du guide de l'enseignant, si la détection automatique se trompe (contrôle humain)."""
    import pymupdf
    path = C.pdf_path(row, data_dir)
    data = path.read_bytes()
    doc = pymupdf.open(stream=data, filetype="pdf")
    doc_id, lang = row["id"], row["langue"]
    base = {"document_id": doc_id, "titre": row["titre"], "organisme": row["organisme"], "langue": lang,
            "source_url": row["url"], "droits": row["droits"], "document_sha256": hashlib.sha256(data).hexdigest()}
    (images_dir / doc_id).mkdir(parents=True, exist_ok=True)

    # repérages globaux : taille de police du corps de texte, images répétées (logos)
    sizes, xref_pages = Counter(), Counter()
    for page in doc:
        for b in _page_blocks(page):
            sizes[b["size"]] += len(b["text"])
        for info in page.get_images(full=True):
            xref_pages[info[0]] += 1
    body = sizes.most_common(1)[0][0] if sizes else 10

    pages, passages, tables, images, skipped = [], [], [], [], []
    forced = teacher_from is not None
    for page in doc:
        p = page.number + 1
        blocks = _page_blocks(page)
        full = "\n".join(b["text"] for b in blocks)
        if SKIP_PAGE_RE.search(full[:400]):
            skipped.append(p)
            continue
        # livrets ESO : tout ce qui suit le colophon est le guide de l'enseignant (règle de structure, en secours)
        if doc_id in TEACHER_DOCS and not forced and teacher_from is None and skipped and p > skipped[-1] > 3:
            teacher_from = p
        if doc_id in TEACHER_DOCS and not forced and teacher_from is None and p >= 3:
            # seul le PREMIER titre de la page compte (en-tête de section) ; la table des matières, qui
            # mentionne « A l'attention du professeur », ne doit pas déclencher le découpage
            titles = [b["text"] for b in blocks if b["size"] >= body + 2 or (b["bold"] and len(b["text"]) < 90)]
            if titles and TEACHER_RE.search(titles[0]) and not re.search(r"table\s+des\s+mati[èe]res|sommaire|contents",
                                                                        full[:300], re.I):
                teacher_from = p
        group = "enseignants" if teacher_from and p >= teacher_from else row["groupe"]
        pinfo = {**base, "page": p, "access_groups": [group]}
        pages.append({"page": p, "groupe": group, "chars": len(full)})

        # nombre de tracés vectoriels (compté une fois : sert aux tableaux et aux rendus de page)
        n_draw = 0
        if safe < 1:
            try:
                n_draw = len(page.get_cdrawings())
            except Exception:
                n_draw = 0

        # --- tableaux : seulement si la page a des traits, et pas une illustration de milliers de tracés
        #     (find_tables sur ces pages est très lent et peut saturer la mémoire)
        found = []
        if TABLE_MIN_DRAWINGS <= n_draw <= TABLE_MAX_DRAWINGS:
            try:
                found = page.find_tables().tables
            except Exception:
                found = []
        boxes = [pymupdf.Rect(t.bbox) for t in found]
        for k, t in enumerate(found, 1):
            rows = [[_clean(page.get_textbox(pymupdf.Rect(c))) if c else "" for c in r.cells] for r in t.rows]
            rows = [r for r in rows if any(r)]
            if len(rows) < 2 or len(rows[0]) < 2:
                continue
            header = [h or f"col{i + 1}" for i, h in enumerate(rows[0])]
            md = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + \
                 "\n".join("| " + " | ".join(r) + " |" for r in rows[1:])
            tables.append({**pinfo, "element_id": f"p{p:03d}_table_{k:02d}", "modality": "table",
                           "header": header, "rows": rows[1:], "text": md})

        # --- passages : blocs regroupés sous leur titre, ≈ CHUNK_CHARS caractères
        section, buf = "", []

        def flush():
            if buf:
                body_txt = " ".join(buf)
                n = sum(1 for x in passages if x["page"] == p) + 1
                passages.append({**pinfo, "element_id": f"p{p:03d}_passage_{n:02d}", "modality": "passage",
                                 "section": section, "text": f"{section}\n{body_txt}".strip() if section else body_txt})
                buf.clear()

        for b in blocks:
            if any(pymupdf.Rect(b["rect"]).intersects(bx) for bx in boxes):
                continue                                         # déjà dans un tableau
            is_title = len(b["text"]) < 90 and (b["size"] >= body + 2 or (b["bold"] and b["size"] >= body)) \
                and not b["text"].rstrip().endswith((".", ","))
            if is_title:
                flush()
                section = b["text"].replace("\n", " ")
                continue
            buf.append(b["text"].replace("\n", " "))
            if sum(len(x) for x in buf) >= CHUNK_CHARS:
                flush()
        flush()

        # --- images utiles + légende + texte voisin
        seen = set()
        for k, info in enumerate(page.get_images(full=True) if safe < 2 else [], 1):
            xref = info[0]
            if xref in seen or xref_pages[xref] > MAX_IMAGE_REPEAT:
                continue
            seen.add(xref)
            try:
                payload = doc.extract_image(xref)
            except Exception:
                continue
            w, h = payload.get("width", 0), payload.get("height", 0)
            if w * h > MAX_IMAGE_PIXELS and payload.get("ext") not in ("jpeg", "jpg", "jpx"):
                continue                                          # image non JPEG géante : trop coûteuse
            if min(w, h) < MIN_IMAGE_SIDE or max(w, h) / max(min(w, h), 1) > 6:
                continue
            rects = page.get_image_rects(xref)
            r = rects[0] if rects else page.rect
            caption = _caption_for(blocks, r)
            eid = f"p{p:03d}_image_{k:02d}"
            img_path = images_dir / doc_id / f"{eid}.jpg"
            _save_image(payload["image"], img_path)
            images.append({**pinfo, "element_id": eid, "modality": "image", "image_path": str(img_path),
                           "caption": caption, "context": _context(blocks, r), "width": w, "height": h,
                           "image_sha256": hashlib.sha256(payload["image"]).hexdigest()})

        # --- pages dessinées en vectoriel (diagrammes HR, cartes du ciel) : rendu de la page entière
        if n_draw >= VECTOR_PAGE_DRAWINGS and not any(i["page"] == p for i in images):
            eid = f"p{p:03d}_render"
            img_path = images_dir / doc_id / f"{eid}.jpg"
            page.get_pixmap(dpi=110).save(str(img_path), jpg_quality=85)
            images.append({**pinfo, "element_id": eid, "modality": "page_render", "image_path": str(img_path),
                           "caption": (section or full[:120]).replace("\n", " "), "context": full[:500],
                           "width": None, "height": None, "image_sha256": None})
    doc.close()
    del data
    try:
        pymupdf.TOOLS.store_shrink(100)
    except Exception:
        pass

    # doublons d'images entre pages (même contenu) : on garde la première
    first, uniq = set(), []
    for im in images:
        key = im["image_sha256"]
        if key and key in first:
            continue
        first.add(key)
        uniq.append(im)
    return {"row": row, "pages": pages, "passages": passages, "tables": tables, "images": uniq,
            "skipped_pages": skipped, "teacher_from": teacher_from, "teacher_forced": forced, "safe_mode": safe}


def _save_image(raw: bytes, path: Path, max_side: int = 1024) -> None:
    """JPEG 85, 1024 px max : ~150 Ko par image, l'index tient sur Drive (≈ 150 Mo pour ~900 images)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(io.BytesIO(raw))
    if im.format == "JPEG":
        im.draft("RGB", (max_side, max_side))                     # décodage directement à taille réduite
    im = im.convert("RGB")
    im.thumbnail((max_side, max_side))
    im.save(path, format="JPEG", quality=85)


def _caption_for(blocks, r) -> str:
    """Légende = bloc court juste sous l'image (sinon juste au-dessus), ou bloc qui commence par Figure/Fig."""
    x0, y0, x1, y1 = r
    best, dist = "", 1e9
    for b in blocks:
        bx0, by0, bx1, by1 = b["rect"]
        if len(b["text"]) > 400 or bx1 < x0 - 20 or bx0 > x1 + 20:
            continue
        d = by0 - y1 if by0 >= y1 - 2 else (y0 - by1 if by1 <= y0 + 2 else None)
        if d is None or d > 45:
            continue
        bonus = -30 if re.match(r"^(figure|fig\.|image|photo|illustration|cr[ée]dit)", b["text"], re.I) else 0
        if d + bonus < dist:
            best, dist = b["text"].replace("\n", " "), d + bonus
    return best


def _context(blocks, r, limit: int = 450) -> str:
    """Texte le plus proche de l'image sur la page (pour décrire une image sans légende)."""
    cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
    ranked = sorted(blocks, key=lambda b: abs((b["rect"][1] + b["rect"][3]) / 2 - cy) + 0.3 * abs((b["rect"][0] + b["rect"][2]) / 2 - cx))
    out = ""
    for b in ranked:
        if len(out) >= limit:
            break
        out += b["text"].replace("\n", " ") + " "
    return out.strip()[:limit]


# =============================================================== 2. ÉLÉMENTS À INDEXER ======
def build_elements(ex: dict) -> tuple[list[dict], list[dict]]:
    """-> (éléments texte pour la collection hybride, images pour la collection visuelle)."""
    texts = []
    for e in ex["passages"]:
        texts.append({**e, "entities": entities(e["text"])})
    for t in ex["tables"]:
        texts.append({**{k: v for k, v in t.items() if k not in ("rows", "header")}, "entities": entities(t["text"])})
        for i, r in enumerate(t["rows"], 1):
            cells = " ; ".join(f"{h}: {v}" for h, v in zip(t["header"], r) if v)
            texts.append({**{k: v for k, v in t.items() if k not in ("rows", "header", "text")},
                          "element_id": f"{t['element_id']}_r{i:02d}", "modality": "table_row",
                          "parent_id": t["element_id"], "text": cells, "entities": entities(cells)})
    visuals = []
    for im in ex["images"]:
        desc = "\n".join(x for x in (f"Image (page {im['page']}) : {im['caption']}" if im["caption"] else
                                     f"Image (page {im['page']})",
                                     f"Texte dans l'image : {im['ocr']}" if im.get("ocr") else "",
                                     f"Contexte : {im['context']}" if im["context"] else "")
                         if x)
        # chaque image a aussi une DESCRIPTION textuelle indexée : retrouvable par une question en mots
        texts.append({**{k: v for k, v in im.items() if k not in ("context",)}, "element_id": f"{im['element_id']}_desc",
                      "modality": "figure", "parent_id": im["element_id"], "text": desc, "entities": entities(desc)})
        visuals.append(im)
    return texts, visuals


# ============================================================================ 3. MODÈLES ======
class Embedder:
    """BGE-M3 sur GPU (sentence-transformers), même interface que l'embedder LlamaIndex utilisé par l'agent :
    get_text_embedding_batch / get_query_embedding. Un seul format de poids est téléchargé (safetensors)."""

    def __init__(self, device: str | None = None, batch_size: int = 32):
        import torch
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        from huggingface_hub import list_repo_files
        files = set(list_repo_files(BGE_MODEL))
        ignore = ["onnx/*", "*.onnx", "colbert_linear.pt", "sparse_linear.pt", "imgs/*"]
        ignore.append("pytorch_model.bin" if "model.safetensors" in files else "*.safetensors")
        local = snapshot_download(BGE_MODEL, ignore_patterns=ignore)
        self.model = SentenceTransformer(local, device=self.device)
        if self.device == "cuda":
            self.model.half()
        self.batch_size = batch_size

    def get_text_embedding_batch(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 200).tolist()

    def get_query_embedding(self, text: str) -> list[float]:
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()


def load_clip_models(device: str | None = None):
    """(encodeur d'images CLIP, encodeur de texte CLIP multilingue) : une question FR/EN retrouve une image."""
    import torch
    from sentence_transformers import SentenceTransformer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return SentenceTransformer(CLIP_IMAGE_MODEL, device=device), SentenceTransformer(CLIP_TEXT_MODEL, device=device)


# ============================================================================== 4. BM25 =====
def terms(text: str) -> list[str]:
    t = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    t = re.sub(r"\b(m|ngc|ic|sn)\s+(?=\d)", r"\1", t)     # « M 100 » = « M100 », « SN 1987A » = « sn1987a »
    out = []
    for tok in re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", t):
        if tok in STOPWORDS or len(tok) == 1 and not tok.isdigit():
            continue
        out.append(tok)
    return out


def bm25_doc(text: str, k1=1.2, b=0.75, avgdl=120.0):
    from qdrant_client import models as qm
    tf, toks = Counter(zlib.crc32(t.encode()) for t in terms(text)), terms(text)
    dl = len(toks) or 1
    vals = {i: f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl)) for i, f in tf.items()}
    return qm.SparseVector(indices=list(vals), values=list(vals.values()))


def bm25_query(text: str):
    from qdrant_client import models as qm
    idx = sorted({zlib.crc32(t.encode()) for t in terms(text)})
    return qm.SparseVector(indices=idx, values=[1.0] * len(idx))


# =========================================================================== 5. QDRANT =====
def point_id(document_id: str, element_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"maintidoc-astro:{document_id}:{element_id}"))


class AstroIndex:
    _clients: dict = {}

    def __init__(self, path: Path | str = QDRANT_PATH):
        from qdrant_client import QdrantClient
        self.path = str(Path(path).resolve())
        Path(self.path).mkdir(parents=True, exist_ok=True)
        client = AstroIndex._clients.get(self.path)
        if client is None:
            client = QdrantClient(path=self.path)
            AstroIndex._clients[self.path] = client
        self.client = client

    def ensure(self, dense_dim: int = 1024, clip_dim: int = 512) -> None:
        from qdrant_client import models as qm
        if not self.client.collection_exists(TEXT_COLLECTION):
            self.client.create_collection(
                TEXT_COLLECTION, vectors_config={"dense": qm.VectorParams(size=dense_dim, distance=qm.Distance.COSINE)},
                sparse_vectors_config={"bm25": qm.SparseVectorParams(modifier=qm.Modifier.IDF)})
        if not self.client.collection_exists(VISUAL_COLLECTION):
            self.client.create_collection(VISUAL_COLLECTION,
                                          vectors_config=qm.VectorParams(size=clip_dim, distance=qm.Distance.COSINE))

    def reset(self) -> None:
        for name in (TEXT_COLLECTION, VISUAL_COLLECTION):
            if self.client.collection_exists(name):
                self.client.delete_collection(name)

    def _hashes(self, collection: str, document_id: str) -> dict[str, str]:
        from qdrant_client import models as qm
        flt = qm.Filter(must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=document_id))])
        out, offset = {}, None
        while True:
            pts, offset = self.client.scroll(collection, scroll_filter=flt, limit=512, offset=offset,
                                             with_payload=["element_id", "content_hash"], with_vectors=False)
            out.update({p.payload["element_id"]: (p.id, p.payload.get("content_hash")) for p in pts})
            if offset is None:
                return out

    def sync_document(self, texts: list[dict], visuals: list[dict], embedder, clip_image=None) -> dict:
        """Indexe un document : n'encode que les éléments nouveaux ou modifiés, supprime les disparus."""
        from PIL import Image
        from qdrant_client import models as qm
        if not texts and not visuals:
            return {}
        doc_id = (texts or visuals)[0]["document_id"]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        report = {}
        for collection, items in ((TEXT_COLLECTION, texts), (VISUAL_COLLECTION, visuals)):
            if collection == VISUAL_COLLECTION and clip_image is None:
                continue
            old = self._hashes(collection, doc_id)
            todo = []
            for e in items:
                key = e["text"] if collection == TEXT_COLLECTION else (e.get("image_sha256") or e["image_path"])
                h = hashlib.sha256(f"{INDEX_VERSION}|{key}|{e['access_groups']}".encode()).hexdigest()
                if old.get(e["element_id"], (None, None))[1] != h:
                    todo.append((e, h))
            if collection == TEXT_COLLECTION:
                vecs = embedder.get_text_embedding_batch([e["text"] for e, _ in todo]) if todo else []
                points = [qm.PointStruct(id=point_id(doc_id, e["element_id"]),
                                         vector={"dense": v, "bm25": bm25_doc(e["text"])},
                                         payload={**e, "content_hash": h, "embed_model": BGE_MODEL,
                                                  "index_version": INDEX_VERSION, "indexed_at": now})
                          for (e, h), v in zip(todo, vecs)]
            else:
                ims = [Image.open(e["image_path"]).convert("RGB") for e, _ in todo]
                vecs = clip_image.encode(ims, batch_size=32, normalize_embeddings=True).tolist() if ims else []
                points = [qm.PointStruct(id=point_id(doc_id, e["element_id"]), vector=v,
                                         payload={**e, "content_hash": h, "embed_model": CLIP_IMAGE_MODEL,
                                                  "index_version": INDEX_VERSION, "indexed_at": now})
                          for (e, h), v in zip(todo, vecs)]
            for i in range(0, len(points), 128):
                self.client.upsert(collection, points=points[i:i + 128])
            current = {e["element_id"] for e in items}
            stale = [pid for eid, (pid, _) in old.items() if eid not in current]
            if stale:
                self.client.delete(collection, points_selector=qm.PointIdsList(points=stale))
            report[collection] = {"encodés": len(points), "inchangés": len(items) - len(todo), "supprimés": len(stale)}
        return report

    # --- recherche (filtre d'accès appliqué DANS Qdrant) ------------------------------------
    @staticmethod
    def access_filter(groups, langue=None, document_id=None):
        from qdrant_client import models as qm
        must = [qm.FieldCondition(key="access_groups", match=qm.MatchAny(any=list(groups)))]
        if langue:
            must.append(qm.FieldCondition(key="langue", match=qm.MatchValue(value=langue)))
        if document_id:
            must.append(qm.FieldCondition(key="document_id", match=qm.MatchValue(value=document_id)))
        return qm.Filter(must=must)

    def search_text(self, question: str, embedder, groups, top_k=10, mode="hybride", langue=None) -> list[dict]:
        from qdrant_client import models as qm
        flt = self.access_filter(groups, langue)
        if mode == "bm25":
            res = self.client.query_points(TEXT_COLLECTION, query=bm25_query(question), using="bm25", limit=top_k,
                                           query_filter=flt, with_payload=True)
        else:
            dense = embedder.get_query_embedding(question)
            if mode == "dense":
                res = self.client.query_points(TEXT_COLLECTION, query=dense, using="dense", limit=top_k,
                                               query_filter=flt, with_payload=True)
            else:
                res = self.client.query_points(
                    TEXT_COLLECTION, limit=top_k, with_payload=True, query=qm.FusionQuery(fusion=qm.Fusion.RRF),
                    prefetch=[qm.Prefetch(query=dense, using="dense", limit=top_k * 3, filter=flt),
                              qm.Prefetch(query=bm25_query(question), using="bm25", limit=top_k * 3, filter=flt)])
        return [{**p.payload, "score": float(p.score), "rank": r} for r, p in enumerate(res.points, 1)]

    def search_images(self, query: str, clip_text, groups, top_k=5) -> list[dict]:
        vec = clip_text.encode([query], normalize_embeddings=True)[0].tolist()
        res = self.client.query_points(VISUAL_COLLECTION, query=vec, limit=top_k,
                                       query_filter=self.access_filter(groups), with_payload=True)
        return [{**p.payload, "score": float(p.score), "rank": r} for r, p in enumerate(res.points, 1)]

    def count(self, collection: str, groups=None) -> int:
        flt = self.access_filter(groups) if groups else None
        return self.client.count(collection, count_filter=flt, exact=True).count

    def stats(self) -> list[dict]:
        rows = {}
        for name in (TEXT_COLLECTION, VISUAL_COLLECTION):
            if not self.client.collection_exists(name):
                continue
            offset = None
            while True:
                pts, offset = self.client.scroll(name, limit=1024, offset=offset,
                                                 with_payload=["document_id", "access_groups", "modality", "langue"])
                for p in pts:
                    key = (p.payload["document_id"], p.payload["access_groups"][0], p.payload.get("langue"))
                    r = rows.setdefault(key, Counter())
                    r[p.payload["modality"]] += 1
                if offset is None:
                    break
        return [{"document_id": d, "groupe": g, "langue": l, **c} for (d, g, l), c in sorted(rows.items())]


# ============================================== 6. EXTRACTION ISOLÉE ET REPRISE ==========
EXTRACT_DIR = INDEX_DIR / "extraction"


def extract_all(rows, teacher_overrides: dict | None = None, timeout: int = 900, force: bool = False):
    """Extrait chaque document dans un PROCESSUS SÉPARÉ : sa mémoire est rendue au système à la fin,
    un document problématique ne fait pas tomber la session. Le résultat est écrit en JSON :
    si la session redémarre, les documents déjà faits ne sont pas refaits."""
    import json
    import subprocess
    import sys
    import time
    teacher_overrides = teacher_overrides or {}
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    out, t0 = {}, time.time()
    for i, r in enumerate(rows, 1):
        doc_id, t1 = r["id"], time.time()
        target = EXTRACT_DIR / f"{doc_id}.json"
        tf = teacher_overrides.get(doc_id)
        if target.exists() and not force:
            ex = json.loads(target.read_text(encoding="utf-8"))
            if ex.get("teacher_forced_value") == tf and ex.get("extract_version") == EXTRACT_VERSION:
                out[doc_id] = ex
                print(f"[{i:02d}/{len(rows)}] {doc_id:<28} déjà extrait", flush=True)
                continue
        target.unlink(missing_ok=True)
        status = "?"
        for safe in (0, 1, 2):            # 0 normal ; 1 sans tableaux/tracés ; 2 texte seulement
            cmd = [sys.executable, str(Path(__file__).resolve()), "extract", doc_id, "--safe", str(safe)]
            if tf is not None:
                cmd += ["--teacher-from", str(tf)]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
                status = "ok" if res.returncode == 0 and target.exists() else f"ÉCHEC (code {res.returncode})"
                if status != "ok" and res.stderr.strip():
                    print(res.stderr[-500:])
            except subprocess.TimeoutExpired:
                status = f"ÉCHEC (plus de {timeout} s)"
            if status == "ok":
                break
            print(f"        {doc_id} : {status} -> nouvel essai en mode sûr {safe + 1}", flush=True)
        if status == "ok":
            out[doc_id] = json.loads(target.read_text(encoding="utf-8"))
            n_img = len(out[doc_id]["images"])
            mode = f"  [mode sûr {out[doc_id].get('safe_mode')}]" if out[doc_id].get("safe_mode") else ""
            print(f"[{i:02d}/{len(rows)}] {doc_id:<28} {len(out[doc_id]['pages']):>4} p {n_img:>4} img "
                  f"{time.time() - t1:6.1f} s  (total {time.time() - t0:5.0f} s){mode}", flush=True)
        else:
            print(f"[{i:02d}/{len(rows)}] {doc_id:<28} {status}", flush=True)
    return out


def _cli():
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["extract"])
    ap.add_argument("doc_id")
    ap.add_argument("--teacher-from", type=int, default=None)
    ap.add_argument("--safe", type=int, default=0)
    a = ap.parse_args()
    row = next(r for r in C.load_manifest() if r["id"] == a.doc_id)
    ex = extract_document(row, teacher_from=a.teacher_from, safe=a.safe)
    ex["teacher_forced_value"] = a.teacher_from
    ex["extract_version"] = EXTRACT_VERSION
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = EXTRACT_DIR / f"{a.doc_id}.json.tmp"
    tmp.write_text(json.dumps(ex, ensure_ascii=False), encoding="utf-8")
    tmp.replace(EXTRACT_DIR / f"{a.doc_id}.json")


if __name__ == "__main__":
    _cli()


def teacher_diagnostic(row: dict, data_dir: Path = C.DATA_DIR) -> list[dict]:
    """Pour chaque page : titres (grande police / gras) et mots-clés « enseignant, solution, corrigé… »."""
    import pymupdf
    doc = pymupdf.open(C.pdf_path(row, data_dir))
    sizes = Counter()
    for page in doc:
        for b in _page_blocks(page):
            sizes[b["size"]] += len(b["text"])
    body = sizes.most_common(1)[0][0] if sizes else 10
    kw = re.compile(r"enseignant|professeur|teacher|solution|corrig|r[ée]ponse|correction|bar[èe]me", re.I)
    out = []
    for page in doc:
        blocks = _page_blocks(page)
        titles = [b["text"].replace("\n", " ")[:60] for b in blocks if b["size"] >= body + 2 or (b["bold"] and len(b["text"]) < 90)]
        full = "\n".join(b["text"] for b in blocks)
        out.append({"page": page.number + 1, "titres": " | ".join(titles[:3]),
                    "mots_clés": ", ".join(sorted({m.group(0).lower() for m in kw.finditer(full)}))})
    doc.close()
    return out


# ============================================================ 7. OCR DES IMAGES (RapidOCR) ==========
OCR_CACHE = EXTRACT_DIR / "ocr_cache.json"
OCR_MIN_SCORE = 0.6
OCR_MAX_CHARS = 500
OCR_MAX_BOXES = 60          # au-delà : photo de champ d'étoiles ou texture (des centaines de « boîtes » sans texte)
_ocr_engine = None


def _ocr_text(path: str) -> str:
    """Texte lu dans une image (noms d'étoiles d'une carte, axes d'un diagramme, annotations d'une figure)."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_engine = RapidOCR()
    img = _ocr_engine.load_img(path)
    boxes, _ = _ocr_engine.text_detector(img)               # 1) détection seule (rapide)
    if boxes is None or len(boxes) == 0 or len(boxes) > OCR_MAX_BOXES:
        return ""                                           # pas de texte, ou champ d'étoiles / bruit : on saute
    result, _ = _ocr_engine(path)                           # 2) reconnaissance seulement si l'image a du texte
    words = [r[1].strip() for r in (result or []) if len(r) >= 3 and float(r[2]) >= OCR_MIN_SCORE and len(r[1].strip()) >= 2]
    return _clean(" ".join(words))[:OCR_MAX_CHARS]


def ocr_images(extracted: dict, progress: bool = True) -> dict:
    """Ajoute `ocr` à chaque image extraite. Cache par empreinte du fichier : une image déjà lue ne l'est plus,
    même si l'extraction est refaite. Les JSON d'extraction sont mis à jour (reprise après coupure)."""
    import json
    import time
    cache = json.loads(OCR_CACHE.read_text(encoding="utf-8")) if OCR_CACHE.is_file() else {}
    stats, t0 = {"images": 0, "lues": 0, "avec_texte": 0}, time.time()
    for n, (doc_id, ex) in enumerate(extracted.items(), 1):
        changed = False
        for im in ex["images"]:
            stats["images"] += 1
            p = im.get("image_path")
            if not p or not Path(p).is_file():
                continue
            key = hashlib.sha256(Path(p).read_bytes()).hexdigest()[:24]
            if key not in cache:
                try:
                    cache[key] = _ocr_text(p)
                except Exception:
                    cache[key] = ""
                stats["lues"] += 1
            if im.get("ocr") != cache[key]:
                im["ocr"], changed = cache[key], True
            stats["avec_texte"] += bool(cache[key])
        if changed:
            (EXTRACT_DIR / f"{doc_id}.json").write_text(json.dumps(ex, ensure_ascii=False), encoding="utf-8")
            OCR_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        if progress:
            print(f"[{n:02d}/{len(extracted)}] {doc_id:<28} {len(ex['images']):>4} images  (total {time.time() - t0:5.0f} s)", flush=True)
    OCR_CACHE.parent.mkdir(parents=True, exist_ok=True)
    OCR_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return stats
