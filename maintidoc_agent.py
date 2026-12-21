"""MaintiDoc — tickets 3 et 4 : orchestration agentique (LangChain + LangGraph) + connexion MCP.

Ticket 4 : l'historique et les tickets passent par le SERVEUR MCP (mcp_server.py) ; nouveaux nœuds
« préparer le ticket » -> « approbation humaine » (interrupt) -> « créer le ticket via MCP » (jeton d'approbation
lié à l'utilisateur et au contenu exact, idempotence côté serveur). Budget : 3 appels MCP par demande (CDC §9).


Workflow du cahier des charges (§6), ici jusqu'à la réponse / clarification (les tickets via MCP = ticket 4) :

  vérifier les accès -> analyser la demande et l'image -> rechercher les sources (boucle ≤ 2 tours)
  -> consulter l'historique si nécessaire -> construire la réponse -> vérifier (boucle ≤ 1 régénération)
  -> répondre | demander une clarification (interruption humaine, ≤ 2 fois) | s'abstenir

* LangChain : prompts versionnés (prompts/*.yaml -> ChatPromptTemplate), ChatOllama, sorties structurées
  Pydantic (with_structured_output), outils (StructuredTool).
* LangGraph : état typé, transitions conditionnelles, compteurs et budgets (CDC §9 : 6 appels modèle,
  3 appels d'outils, limite de temps), interruption `interrupt()` pour la clarification, mémoire par
  conversation (checkpointer + thread_id).
* Stratégie outillée : l'analyse (LLM) PLANIFIE les outils (historique, recherche visuelle, reformulations) ;
  le graphe les EXÉCUTE de façon déterministe. Les droits d'accès ne sont jamais décidés par le modèle.
"""
from __future__ import annotations

import base64
import io
import operator
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import yaml
from PIL import Image
from pydantic import BaseModel, Field

import maintidoc_rag as M
import maintidoc_search as S
import maintidoc_security as SEC

# ------------------------------------------------------------------------------- budgets --------
MAX_LLM_CALLS = 6            # CDC §9
MAX_TOOL_CALLS = 3           # recherches documentaires par demande
MAX_MCP_CALLS = 3            # CDC §9 : 3 appels MCP maximum par demande
MAX_SECONDS = 240            # CDC : 60 s sur le matériel cible (GPU) ; 240 s sur PC CPU 16 Go
MAX_RETRIEVAL_ROUNDS = 2     # boucle « nouvelle recherche » si preuves faibles
MAX_REGENERATIONS = 1        # boucle « régénérer » si la vérification des citations échoue
MAX_CLARIFICATIONS = 2       # nombre de questions de clarification par conversation
MIN_SUPPORT_RATE = 0.5       # en dessous : régénération avec consignes
CONFIDENT_SCORE = 0.5        # ticket 6 : preuve jugée solide par le reranker -> une clarification doit être justifiée
# --- vitesse (avant déploiement) -----------------------------------------------------------------
import os as _os
ESCALATE_BELOW = float(_os.getenv("MAINTIDOC_ESCALATE_BELOW", "0.25"))   # analyse par le modèle si meilleure preuve < seuil
FAST_ANALYSIS = _os.getenv("MAINTIDOC_FAST_ANALYSIS", "1") != "0"
# Analyse d'une photo PAR LE MODÈLE avant la recherche (~200 s sur CPU) : désactivée par défaut, le modèle VOIT déjà la
# photo à la génération ; l'OCR et la reconnaissance des figures du manuel suffisent pour orienter la recherche.
PHOTO_ANALYSIS = _os.getenv("MAINTIDOC_PHOTO_ANALYSIS", "0") == "1"   # analyse sans modèle d'abord (si pas de photo)
IMAGE_SIDE = int(_os.getenv("MAINTIDOC_IMAGE_SIDE", "768"))         # côté max des images envoyées au modèle
KEEP_ALIVE = _os.getenv("MAINTIDOC_KEEP_ALIVE", "30m")              # durée pendant laquelle Ollama garde le modèle
RECURSION_LIMIT = 30         # garde-fou LangGraph

PROMPTS_DIR = M.PROJECT_DIR / "prompts"

# Utilisateurs fictifs (CDC §2 : utilisateurs fictifs). L'authentification réelle = ticket 5.
USERS = {
    "technicien": {"name": "Technicien SAN", "groups": ["techniciens_san"]},
    "responsable": {"name": "Responsable maintenance", "groups": ["techniciens_san", "responsables_san"]},
    "invite": {"name": "Invité", "groups": ["invite"]},
}


# ============================================================================ 1. SCHÉMAS ========
class RequestAnalysis(BaseModel):
    """Sortie de l'analyse (plan des outils)."""
    intent: Literal["question_documentaire", "historique", "preparer_ticket", "action_risquee", "hors_perimetre"]
    equipment_id: str = ""
    component: str = ""
    alarm_codes: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    visual_query: str = ""
    image_observations: list[str] = Field(default_factory=list)
    image_readable: bool = True
    needs_history: bool = False
    wants_ticket: bool = False
    is_ambiguous: bool = False
    clarification_question: str = ""


class MaintiDocAnswer(BaseModel):
    """Réponse générée (citations = identifiants SOURCE autorisés)."""
    status: Literal["answered", "needs_clarification", "insufficient_evidence"]
    answer: str
    citations: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str = ""
    proposed_action: str = ""


class TicketDraft(BaseModel):
    """Brouillon de ticket (prompt ticket_draft_v1) — visualisé et approuvé par un humain avant création."""
    needed: bool
    equipment_id: str = "SAN-LAB-2000"
    title: str = ""
    description: str = ""
    evidence_refs: list[str] = Field(default_factory=list)
    justification: str = ""
    duplicate_of: str = ""


class AgentState(TypedDict, total=False):
    # entrée
    question: str
    original_question: str
    user_id: str
    session_token: str
    principal: dict
    security: Annotated[list[dict], operator.add]
    photo: bytes | None
    document_id: str | None
    # contexte
    groups: list[str]
    user_token: str
    analysis: dict
    photo_ocr: str
    photo_figure: dict           # la photo est une figure (ou capture) d'un manuel autorisé
    search: dict
    history: list[dict]
    open_tickets: list[dict]
    history_for: str | None
    open_for: str | None
    ticket_draft: dict
    approval: dict
    ticket_result: dict
    answer: dict
    verification: dict
    feedback: str
    final: dict
    # compteurs et budgets
    llm_calls: int
    tool_calls: int
    mcp_calls: int
    retrieval_round: int
    regenerations: int
    clarifications: int
    analysis_mode: str           # « rapide » (sans modèle) | « a_approfondir » | « complete » (avec modèle)
    started_at: float
    events: Annotated[list[dict], operator.add]


# ======================================================================= 2. PROMPTS (LangChain) ===
def load_prompt(name: str):
    """prompts/<name>.yaml -> (ChatPromptTemplate, version)."""
    from langchain_core.prompts import ChatPromptTemplate
    spec = yaml.safe_load((PROMPTS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    return ChatPromptTemplate.from_messages([("system", spec["system"]), ("human", spec["user"])]), spec["version"]


def make_llm(model: str = M.OLLAMA_MODEL, num_ctx: int = 4096, num_predict: int = 600):
    """ChatOllama ; `reasoning=False` seulement si le modèle sait raisonner (sinon Ollama refuse le paramètre)."""
    from langchain_ollama import ChatOllama
    reasoning = None
    try:
        from ollama import Client
        caps = getattr(Client(host=M.OLLAMA_HOST).show(model), "capabilities", None) or []
        reasoning = False if "thinking" in caps else None
    except Exception:
        pass
    return ChatOllama(model=model, base_url=M.OLLAMA_HOST, temperature=0, num_ctx=num_ctx,
                      num_predict=num_predict, keep_alive=KEEP_ALIVE, reasoning=reasoning)


def _with_images(prompt_value, images: list[bytes]):
    """Ajoute les images (PNG base64) au dernier message humain, au format LangChain."""
    from langchain_core.messages import HumanMessage
    msgs = prompt_value.to_messages()
    if images:
        last = msgs[-1]
        parts = [{"type": "text", "text": last.content}]
        parts += [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}
                  for b in images]
        msgs[-1] = HumanMessage(content=parts)
    return msgs


def resize_bytes(data: bytes, max_side=None) -> bytes:
    max_side = max_side or IMAGE_SIDE
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()


# =============================================================================== 3. RESSOURCES ====
@dataclass
class Resources:
    ex: dict
    store: Any
    index: Any
    embed_model: Any
    clip_text: Any
    reranker: Any
    ocr: Any
    llm: Any
    model_name: str = M.OLLAMA_MODEL
    mcp: Any = None                      # MCPClient (ticket 4) ; None -> historique local du manuel
    verifier: Any = None                 # ticket 6 : modèle de vérification des citations (None -> reranker)


def load_resources(model: str = M.OLLAMA_MODEL, store=None, llm=None, use_mcp: bool = True) -> Resources:
    """Charge une seule fois : extraction, Qdrant (tickets 1-2), BGE-M3, CLIP multilingue, reranker, OCR, LLM."""
    ex = M.extract_pdf(M.DEFAULT_PDF.read_bytes(), "SAN-MAN-001", M.OUT_ROOT)
    if store is None:
        store = M.MaintiDocStore()
        store.ensure_collections()
    index = S.HybridIndex(store)
    index.ensure()
    mcp = None
    try:
        if use_mcp:
            import maintidoc_mcp
            mcp = maintidoc_mcp.MCPClient()      # lance mcp_server.py (stdio)
        return Resources(ex=ex, store=store, index=index, embed_model=M.get_embed_model(),
                         clip_text=S.load_clip_text_multi(), reranker=S.get_reranker(), ocr=S.get_ocr(),
                         llm=llm or make_llm(model), model_name=model, mcp=mcp)
    except BaseException:
        # échec au démarrage : libérer Qdrant (sinon le dossier reste verrouillé jusqu'au redémarrage du noyau)
        if mcp is not None:
            mcp.close()
        store.close()
        raise


# ================================================================================== 4. OUTILS =====
def make_tools(res: Resources) -> dict:
    """Outils LangChain. Les groupes d'accès sont passés par le graphe (jamais choisis par le modèle)."""
    from langchain_core.tools import StructuredTool

    def search_documents(query: str, visual_query: str = "", groups: list[str] | None = None,
                         document_id: str | None = None, equipment: str = "") -> dict:
        """Recherche hybride (dense + BM25) et visuelle (CLIP multilingue) dans les manuels autorisés,
        reranking et sélection des preuves (ticket 2). `equipment` : limite aux manuels de cet équipement."""
        return S.run_search(query, res.store, res.index, res.embed_model, res.clip_text, res.reranker,
                            groups or M.DEFAULT_GROUPS, document_id, visual_query or None,
                            equipment_type=equipment or None)

    def get_equipment_history(equipment_id: str = "SAN-LAB-2000", component: str = "") -> list[dict]:
        """Historique fictif des interventions d'un équipement (démonstration : lu dans le manuel ;
        remplacé par le serveur MCP au ticket 4)."""
        rows = []
        for tab in res.ex["tables"]:
            if tab["header"][:2] == ["Ticket", "Date"]:
                for r in tab["rows"]:
                    rows.append({"ticket": r[0], "date": r[1], "actif": r[2], "observation": r[3],
                                 "equipment_id": "SAN-LAB-2000"})
        if equipment_id and equipment_id.upper().replace(" ", "-") not in ("SAN-LAB-2000", ""):
            return []
        keys = [k for k in re.findall(r"[A-Za-z0-9-]{2,}", component.lower())
                if k not in {"le", "la", "les", "du", "de", "des"}]
        if keys:
            rows = [r for r in rows if any(k in f"{r['actif']} {r['observation']}".lower() for k in keys)] or rows
        return rows[:5]

    def lookup_code(code: str, groups: list[str] | None = None, document_id: str | None = None) -> dict | None:
        """Recherche EXACTE d'un code (AL-02, INC-117, FIG-03…) par BM25 ; renvoie l'élément qui le contient
        (une ligne de tableau est remontée à son tableau complet). Ne consomme pas de budget modèle."""
        hits = [h for h in res.index.search(code, res.embed_model, 5, groups or M.DEFAULT_GROUPS, document_id,
                                            mode="bm25") if code.upper() in h["text"].upper()]
        if not hits:
            return None
        h = hits[0]
        if h["modality"] == "table_row" and h.get("parent_id"):
            parent = res.index.get(h["document_id"], [h["parent_id"]]).get(h["parent_id"])
            if parent:
                return {**parent, "matched_row": h["element_id"]}
        return h

    GENERIC = {"voyant", "voyants", "orange", "rouge", "vert", "jaune", "code", "codes", "alarme", "alarmes", "signification",
               "reponse", "documentaire", "faire", "dois", "doit", "indique", "affiche", "etat", "precision", "technicien",
               "vois", "pas", "sur", "pompe", "san", "lab", "2000", "equipement", "panneau", "allume", "signale", "quoi",
               "verifier", "consigne", "information", "autre", "figure", "figures", "schema", "schemas", "montre",
               "illustre", "voir", "page", "manuel", "document"}

    def lookup_symptom(question: str, groups: list[str] | None = None, document_id: str | None = None,
                       equipment: str = "") -> dict | None:
        """Sans code dans la demande : ligne de tableau dont le CONTENU correspond aux mots précis du symptôme décrit
        (ex. « température élevée » -> P-ALM-03). Retenue seulement si ≥ 2 mots précis communs et si elle est la
        SEULE à atteindre ce niveau (sinon on ne devine pas). Ne consomme pas de budget modèle."""
        q = {t for t in S.terms(question) if t not in GENERIC and not t.isdigit()} - {"alerte", "alertes", "quelle",
                                                                                       "quel", "touche", "concerne"}
        need = 1 if ALERT_Q_RE.search(question) else 2       # « quelle alerte touche la capacité ? » : 1 mot suffit
        if len(q) < need:
            return None
        # uniquement les lignes de tableaux d'ALARMES (« Code: … ; Voyant/Etat: … ») : un symptôme se décrit par son effet
        hits = [h for h in res.index.search(" ".join(sorted(q)), res.embed_model, 10, groups or M.DEFAULT_GROUPS,
                                            document_id, mode="bm25", equipment_type=equipment or None)
                if h.get("modality") == "table_row" and re.search(r"\bCode: [A-Z]", h["text"])
                and re.search(r"\b(Voyant|Etat|État):", h["text"])]
        scored = sorted(((len(q & set(S.terms(h["text"]))), h) for h in hits), key=lambda x: -x[0])
        if not scored or scored[0][0] < need or (len(scored) > 1 and scored[1][0] == scored[0][0]):
            return None
        return {**scored[0][1], "matched_terms": sorted(q & set(S.terms(scored[0][1]["text"])))}

    # « Quels symptômes… ? », « À quoi correspond le WWPN ? », « MaintiDoc peut-il créer un ticket ? » : la réponse est
    # une ou plusieurs LIGNES d'un tableau de référence dont la colonne recherchée est nommée par la question
    TABLE_THEMES = [(re.compile(r"sympt[oô]m", re.I), "symptome"),
                    (re.compile(r"\b(d[ée]finition|d[ée]fini[rt]|[àa] quoi correspond|qu['’]est[- ]ce que (le|la|l['’]|un|une)\b|"
                                r"c['’]est quoi|que (signifie|veut dire) (le |la |l['’])?[A-Za-z]{3,}\s*\??$)", re.I), "definition"),
                    (re.compile(r"\b(autoris|a[- ]t[- ]il le droit|peut[- ](il|on)|est[- ]il permis|interdit|qui doit|"
                                r"qui peut)", re.I), "autorisation"),
                    (re.compile(r"\bexemple\b", re.I), "exemple"),
                    (re.compile(r"\b(quelle est la valeur|valeur du champ)", re.I), "valeur")]
    ROW_GENERIC = GENERIC | {"probleme", "problemes", "symptome", "symptomes", "indiquer", "peuvent", "peut",
                             "possible", "possibles", "definition", "correspond", "maintidoc", "autorise", "autorisee",
                             "droit", "valeur", "champ", "verifier", "quoi", "est-ce", "est", "manuel", "san",
                             "signifie", "veut", "dire", "qui", "doit", "peut-on", "elements", "retrouve", "retrouve-t-on",
                             "exemple", "depuis"}

    WHOLE_EQUIPMENT = {"baie", "stockage", "systeme", "equipement", "san-lab", "lab", "simulateur", "possible",
                       "ensemble", "general", "generaux", "courant", "frequent"}

    def _stem(t: str) -> str:
        return t[:-1] if len(t) > 4 and t.endswith(("s", "x")) else t

    def lookup_table_rows(question: str, groups: list[str] | None = None, document_id: str | None = None,
                          equipment: str = "") -> list[dict]:
        """Lignes d'un tableau de référence (hors codes d'alarme / tickets / annexe) dont l'EN-TÊTE correspond au thème
        de la question (symptôme, définition, autorisation, valeur) et dont la 1re colonne est nommée par la question
        (ex. « contrôleur », « disque »). Toutes les lignes du tableau si aucune n'est nommée. Sans modèle."""
        theme = next((key for rx, key in TABLE_THEMES if rx.search(question)), None)
        if not theme:
            return []
        q = {_stem(t) for t in S.terms(question) if t not in ROW_GENERIC and not t.isdigit()}
        hits = [h for h in res.index.search(f"{question} {theme}", res.embed_model, 25, groups or M.DEFAULT_GROUPS,
                                            document_id, mode="bm25", equipment_type=equipment or None)
                if h.get("modality") == "table_row"]
        tables: dict[str, list[dict]] = {}
        for h in hits:
            _, pairs = parse_row(h["text"])
            if len(pairs) < 2 or pairs[0][0].lower() in ("code", "ticket", "reference", "référence") \
                    or not any(theme in S.terms(k) or theme in "".join(S.terms(k)) for k, _ in pairs[1:]):
                continue
            tables.setdefault(h.get("parent_id") or h["element_id"].rsplit("_r", 1)[0], []).append(h)
        best, best_rows = None, []
        for tid, rows in tables.items():
            named = [r for r in rows if q & {_stem(t) for t in S.terms(parse_row(r["text"])[1][0][1])}]
            if len(named) > len(best_rows) or best is None:
                best, best_rows = tid, named or ([] if q else rows)
        if not best:
            return []
        if not best_rows and len(tables[best]) <= 8 and (not (q - WHOLE_EQUIPMENT) or theme == "exemple"):
            best_rows = tables[best]
        return sorted(best_rows, key=lambda r: r["element_id"])[:8]

    PROC_GENERIC = {"faut", "faut-il", "il", "faire", "dois", "dois-je", "doit", "procedure", "etapes", "etape", "quelle",
                    "quelles", "quel", "quels", "sont", "comment", "proceder", "traiter", "gerer", "manuel", "san", "lab",
                    "2000", "avant", "quoi", "est-ce", "qu'il", "pompe", "equipement", "signifie", "que"}

    def lookup_procedure(question: str, groups: list[str] | None = None, document_id: str | None = None,
                         equipment: str = "") -> dict | None:
        """Procédure du manuel : nommée par son identifiant (« DISC-02 ») ou, pour « que faut-il vérifier avant un
        ticket ? », celle dont le titre + les étapes partagent le plus de mots précis avec la question (≥ 2, unique)."""
        ids = set(S.CODE_RE.findall(question.upper()))
        q = {t for t in S.terms(question) if t not in PROC_GENERIC and not t.isdigit()}
        if not ids and (not PROC_Q_RE.search(question) or len(q) < 2):
            return None
        hits = [h for h in res.index.search(f"{question} procedure", res.embed_model, 10, groups or M.DEFAULT_GROUPS,
                                            document_id, mode="bm25", equipment_type=equipment or None)
                if h.get("modality") in ("passage", "text")]
        cands = []
        for h in hits:
            for b in procedure_blocks(h["text"]):
                if b["id"] in ids:
                    return {**h, "procedure": b}
                if not ids:
                    cands.append((len(q & set(S.terms(b["title"] + " " + b["body"]))), b, h))
        cands.sort(key=lambda x: -x[0])
        if not cands or cands[0][0] < 2 or (len(cands) > 1 and cands[1][0] == cands[0][0]
                                            and cands[1][1]["id"] != cands[0][1]["id"]):
            return None
        return {**cands[0][2], "procedure": cands[0][1]}

    FIG_GENERIC = {"quel", "quelle", "quels", "quelles", "figure", "figures", "schema", "schemas", "illustration", "vue",
                   "diagramme", "montre", "montrent", "represente", "illustre", "decrit", "presente", "page", "manuel",
                   "document", "image", "voir", "trouve", "san", "lab", "2000", "pompe", "equipement", "simulateur"}

    def lookup_figure(question: str, groups: list[str] | None = None, document_id: str | None = None,
                      equipment: str = "") -> dict | None:
        """« Quel schéma montre … ? » : la FIGURE dont la légende / description d'annexe / texte OCR contient les mots
        précis de la question (ex. « voyants » -> FIG-04 « Voyants du simulateur »). Retenue seulement si elle est la
        SEULE au meilleur niveau (sinon on ne devine pas). Ne consomme pas de budget modèle."""
        q = {t for t in S.terms(question) if t not in FIG_GENERIC and not t.isdigit()}
        if not q:
            return None
        hits = [h for h in res.index.search(" ".join(sorted(q)) + " figure schema", res.embed_model, 12,
                                            groups or M.DEFAULT_GROUPS, document_id, mode="bm25",
                                            equipment_type=equipment or None)
                if h.get("modality") == "figure" and h.get("figure_id")]
        def score(h):           # légende + annexe comptent double (titre de la figure), l'OCR simple
            head, _, ocr = str(h.get("text") or "").partition("Texte lu dans la figure (OCR)")
            return 2 * len(q & set(S.terms(head))) + len(q & set(S.terms(ocr)))
        scored = sorted(((score(h), h) for h in hits), key=lambda x: -x[0])
        if not scored or scored[0][0] < 2 or (len(scored) > 1 and scored[1][0] == scored[0][0]):
            return None
        best = scored[0][1]
        return {**best, "matched_terms": sorted(q & set(S.terms(best.get("text") or "")))}

    def read_photo_text(image: bytes) -> str:
        """OCR local (RapidOCR) du texte visible sur une photo (codes, étiquettes). Donnée non fiable."""
        return S.ocr_image(res.ocr, image)

    tools_mcp = {}
    if res.mcp is not None:
        import maintidoc_mcp
        tools_mcp = maintidoc_mcp.make_mcp_tools(res.mcp)
    return {**{f"mcp_{k}": v for k, v in tools_mcp.items()}, **{t.name: t for t in (
        StructuredTool.from_function(search_documents),
        StructuredTool.from_function(get_equipment_history),
        StructuredTool.from_function(lookup_code),
        StructuredTool.from_function(lookup_symptom),
        StructuredTool.from_function(lookup_figure),
        StructuredTool.from_function(lookup_table_rows),
        StructuredTool.from_function(lookup_procedure),
        StructuredTool.from_function(read_photo_text),
    )}}


# =================================================================================== 5. GRAPHE ===
def _event(state, node: str, **info) -> list[dict]:
    return [{"node": node, "t_s": round(time.perf_counter() - state.get("started_at", time.perf_counter()), 1), **info}]


def _budget_exceeded(state) -> str | None:
    if state.get("llm_calls", 0) >= MAX_LLM_CALLS:
        return f"budget d'appels au modèle atteint ({MAX_LLM_CALLS})"
    if time.perf_counter() - state.get("started_at", time.perf_counter()) > MAX_SECONDS:
        return f"budget de temps dépassé ({MAX_SECONDS} s)"
    return None


RISKY_RE = re.compile(r"\b(failover|bascul|supprim|efface|delete|reformat|redemarr|redémarr|reboot|modifi\w* (le )?zoning|lance|execute|exécute)", re.I)
HISTORY_RE = re.compile(r"\b(historique|antecedent|antécédent|intervention|recurren|récurren|dernier|incident"
                        r"|a-t-(?:il|elle)\s+d[ée]j[aà]|d[ée]j[aà]\s+(?:eu|fui|été|ete|connu|subi|tomb|chauff|cass|grill)"
                        r"|par le pass[ée])", re.I)
TICKET_RE = re.compile(r"\bticket\b", re.I)
# une DEMANDE de ticket (verbe d'action), pas une question sur les tickets (« qui doit approuver le ticket ? »)
TICKET_REQ_RE = re.compile(r"\b(pr[ée]par|cr[ée]e[rsz]?\b|cr[ée]ation d|ouvr|r[ée]dig|fai[st]|faire|g[ée]n[èe]r|propos|"
                           r"d[ée]clar|enregistr|besoin d['’]un|un ticket pour|nouveau ticket)", re.I)
# « MaintiDoc est-il autorisé à créer un ticket ? » : question sur une RÈGLE, pas une demande de ticket
PERMISSION_Q_RE = re.compile(r"\b(qui doit|qui peut|peut[- ]on|que faut[- ]il|que dois[- ]je|avant (de |d['’])?\w*\s*(un|le) ticket|est[- ]il autoris|a[- ]t[- ]il le droit|peut[- ]il|est[- ]il permis|est[- ]ce (autoris|permis)|"
                             r"ai[- ]je le droit|(il|on) (a|peut) le droit|autoris[ée]e? [àa]|qui peut)", re.I)
VISUAL_RE = re.compile(r"\b(figure|sch[ée]ma|image|photo|montre|illustr|voir|panneau|couleur|o[uù] se trouve|dessin)", re.I)
# « Quel schéma montre les voyants ? » : la réponse est une FIGURE (identifiant + légende), pas une analyse d'image
FIGURE_Q_RE = re.compile(r"\b(quel(?:le)?s?|o[uù]|dans quel(?:le)?)\b[^?]{0,25}\b(sch[ée]mas?|figures?|illustrations?|vues?|diagrammes?)\b"
                         r"|\b(sch[ée]ma|figure|illustration|diagramme)s?\b[^?]{0,20}\b(montr|repr[ée]sent|illustr|d[ée]cri|pr[ée]sent)", re.I)
PROC_ID = r"[A-Z]{2,5}(?:-[A-Z]{2,4})?-\d{2}"
PROC_HEAD_RE = re.compile(rf"(proc[ée]dure|cas|diagnostic|consigne)[^\n]*?\b({PROC_ID})\b|\b({PROC_ID})\b\s*[:\-–]", re.I)
PROC_Q_RE = re.compile(r"\b(que faut[- ]il|que dois[- ]je|qu['’]est[- ]ce qu['’]il faut|quelles? (sont les )?[ée]tapes|"
                       r"quelle proc[ée]dure|la proc[ée]dure|comment (proc[ée]der|traiter|g[ée]rer)|avant (de |d['’])?\w*\s*"
                       r"(un|une|le|la) )", re.I)


def procedure_blocks(text: str) -> list[dict]:
    """Blocs « titre de procédure (avec identifiant) + corps » d'un passage : PROC-SAN-01, Cas DISC-02…"""
    lines = [l.strip() for l in str(text).split("\n")]
    out = []
    for i, line in enumerate(lines):
        if len(line) > 110 or i + 1 >= len(lines) or len(lines[i + 1]) < 40:
            continue
        m = PROC_HEAD_RE.search(line)
        ref = re.search(rf"R[ée]f[ée]rence[^:]{{0,20}}:\s*({PROC_ID})", lines[i + 1])
        if m:
            pid = (m.group(2) or m.group(3)).upper()
        elif ref and re.search(r"(proc[ée]dure|contr[oô]le|diagnostic|cas)\b", line, re.I):
            pid = ref.group(1).upper()
        else:
            continue
        if pid.startswith(("FIG-", "INC-")):
            continue
        out.append({"id": pid, "title": line.split(" > ")[-1].strip(), "body": lines[i + 1]})
    return out


ALERT_Q_RE = re.compile(r"\bquel(le)?s? (alerte|alarme|code)s?\b", re.I)


def alarm_codes_in(text: str) -> list[str]:
    """Codes d'ALARME de la question : forme « AL-02 », « P-ALM-03 », « DISC-02 » ; un identifiant court (« B03 »,
    « Q02 ») n'est retenu que s'il est explicitement appelé « code » / « alarme ». Les références FIG-/INC- sont exclues."""
    up = text.upper()
    out = []
    for c in dict.fromkeys(S.CODE_RE.findall(up)):
        if c.startswith(("FIG-", "INC-", "ALARM-TAB")):
            continue
        if "-" in c or re.search(rf"\b(CODE|ALARME|ALERTE)S?\s+{re.escape(c)}\b", up):
            out.append(c)
    return out


MEANING_RE = re.compile(r"\b(signifi|veut dire|correspond|sens|que faire|quoi faire|r[ée]ponse|consigne|que dois|proc[ée]dure|"
                        r"indique|action|v[ée]rifier)", re.I)


def parse_row(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Ligne de tableau indexée « [titre] Col1: v1 ; Col2: v2 » -> (titre, [(col, valeur), …])."""
    title = ""
    m = re.match(r"^\[(.*?)\]\s*(.*)$", text, re.S)
    if m:
        title, text = m.group(1), m.group(2)
    pairs = []
    for part in text.split(" ; "):
        k, sep, v = part.partition(": ")
        if sep and len(k) <= 40:
            pairs.append((k.strip(), v.strip()))
        elif pairs:                       # « ; » à l'intérieur d'une cellule : la suite de la valeur précédente
            pairs[-1] = (pairs[-1][0], f"{pairs[-1][1]} ; {part.strip()}")
    return title, pairs


def heuristic_analysis(question: str, photo_ocr: str = "") -> RequestAnalysis:
    """Analyse de secours, sans modèle (si l'appel LLM échoue ou si le budget est épuisé)."""
    q_codes = list(dict.fromkeys(S.CODE_RE.findall(question.upper())))
    codes = q_codes + [c for c in dict.fromkeys(S.CODE_RE.findall(photo_ocr.upper())) if c not in q_codes][:3]
    intent = "action_risquee" if RISKY_RE.search(question) else (
        "preparer_ticket" if (TICKET_RE.search(question) and TICKET_REQ_RE.search(question) and not PERMISSION_Q_RE.search(question)) else (
            "historique" if HISTORY_RE.search(question) else "question_documentaire"))
    comp = re.search(r"\b(disque\s+\w+|contr[oô]leur\s+\w|fabric\s+\w|volume\s+[\w-]+)", question, re.I)
    return RequestAnalysis(intent=intent, alarm_codes=codes, component=comp.group(1) if comp else "",
                           wants_ticket=bool((TICKET_RE.search(question) and TICKET_REQ_RE.search(question) and not PERMISSION_Q_RE.search(question))),
                           equipment_id="SAN-LAB-2000" if "san-lab" in question.lower() else "",
                           search_queries=[question], visual_query=question,
                           needs_history=bool(HISTORY_RE.search(question)), is_ambiguous=len(question.split()) < 3,
                           clarification_question="Pouvez-vous préciser l'équipement et le symptôme observé ?"
                           if len(question.split()) < 3 else "")


def recover_citations(ans: dict, allowed: list[str]) -> tuple[dict, list[str]]:
    """Les petits modèles écrivent souvent la référence DANS le texte (« selon la source DOC:p5:… ») au lieu du
    champ `citations`. On récupère de façon déterministe les références AUTORISÉES présentes dans le texte,
    on les ajoute aux citations et on les retire du texte. Une référence non autorisée n'est jamais ajoutée."""
    text, cits, moved = ans.get("answer", ""), list(ans.get("citations", [])), []
    for ref in sorted(allowed, key=len, reverse=True):
        if ref in text:
            if ref not in cits:
                cits.append(ref)
                moved.append(ref)
            text = text.replace(f"selon la source {ref}", "selon le manuel").replace(f"[{ref}]", "").replace(f"({ref})", "")
            text = text.replace(ref, "").replace("  ", " ")
    return {**ans, "answer": text.strip(), "citations": cits}, moved


def _clarified_note(state) -> str:
    """Après une clarification : rappeler au modèle ce que le technicien a déjà précisé (ne pas redemander)."""
    if not state.get("clarifications"):
        return ""
    precisions = re.findall(r"Précision du technicien : (.*)", state["question"])
    codes = state.get("analysis", {}).get("alarm_codes", [])
    return ("\nINFORMATIONS DÉJÀ FOURNIES PAR LE TECHNICIEN : " + " | ".join(precisions)
            + (f" (codes : {', '.join(codes)})" if codes else "")
            + "\nNe redemande PAS ces informations : réponds avec les preuves disponibles (status=\"answered\") "
              "ou explique précisément ce qui manque encore.")


def build_graph(res: Resources, checkpointer=None):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    tools = make_tools(res)
    import mcp_security as sec
    analysis_prompt, analysis_version = load_prompt("request_analysis_v2")
    answer_prompt, answer_version = load_prompt("answer_v3")
    draft_prompt, draft_version = load_prompt("ticket_draft_v1")
    analyzer = res.llm.with_structured_output(RequestAnalysis, method="json_schema")
    generator = res.llm.with_structured_output(MaintiDocAnswer, method="json_schema")
    drafter = res.llm.with_structured_output(TicketDraft, method="json_schema")

    # --- nœuds ------------------------------------------------------------------------------------
    def _denied(state, reason: str, status: str = "access_denied", msg: str | None = None):
        SEC.log_event("access_denied" if status == "access_denied" else status, state.get("user_id"), reason=reason)
        final = {"status": status, "answer": msg or "Accès refusé : vous n'êtes autorisé à consulter aucun document "
                 "de maintenance.", "citations": [], "uncertainties": [], "clarification_question": None,
                 "proposed_action": None}
        return {"groups": [], "final": final, "events": _event(state, "check_access", ok=False, reason=reason)}

    def check_access(state: AgentState):
        """Ticket 5 : jeton de session signé -> Principal ; permission doc:read ; quota. Mode « simulé » (notebooks
        des tickets 3-4) : identité choisie dans USERS, sans mot de passe."""
        if state.get("session_token"):
            try:
                p = SEC.principal_from_token(state["session_token"])
            except Exception as exc:
                return _denied(state, f"session invalide ({type(exc).__name__})")
            if not p.can("doc:read"):
                return _denied(state, "permission doc:read manquante")
            if not SEC.check_quota(p.user_id):
                return _denied(state, "quota", "quota_exceeded", "Quota de requêtes atteint : réessayez plus tard.")
            q = state["question"]
            SEC.log_event("request", p.user_id, q_len=len(q), q_fp=SEC.fingerprint(q), roles=p.roles)
            principal = {"user_id": p.user_id, "roles": p.roles, "doc_groups": p.doc_groups,
                         "permissions": sorted(p.permissions), "auth": "session"}
            return {"user_id": p.user_id, "groups": p.doc_groups, "user_token": p.token, "principal": principal,
                    "events": _event(state, "check_access", ok=True, auth="session", roles=p.roles, groups=p.doc_groups)}
        user = USERS.get(state.get("user_id", ""))
        groups = user["groups"] if user else []
        if not groups or groups == ["invite"]:
            return _denied(state, "identité simulée sans droit")
        token = sec.issue_user_token(state["user_id"], groups)      # vérifié par le serveur MCP à chaque appel
        principal = {"user_id": state["user_id"], "roles": [], "doc_groups": groups, "permissions": [], "auth": "simulée"}
        return {"groups": groups, "user_token": token, "principal": principal,
                "events": _event(state, "check_access", ok=True, auth="simulée", groups=groups)}

    def analyze(state: AgentState):
        photo = state.get("photo")
        photo_ocr = tools["read_photo_text"].invoke({"image": photo}) if photo else ""
        sec_events = []
        q_hits = SEC.detect_injection(state["question"])
        if q_hits:
            SEC.log_event("injection_detected", state.get("user_id"), source="question", categories=q_hits)
            sec_events.append({"source": "question", "categories": q_hits, "action": "consignes ignorées"})
        if photo_ocr:
            photo_ocr, o_hits = SEC.sanitize(photo_ocr)
            if o_hits:
                SEC.log_event("injection_quarantined", state.get("user_id"), source="ocr_photo", categories=o_hits)
                sec_events.append({"source": "ocr_photo", "categories": o_hits, "action": "texte neutralisé"})
        source, n = "llm", state.get("llm_calls", 0)
        mode = "complete"
        fig = state.get("photo_figure") or {}
        if photo and not fig:
            try:
                fig = S.match_figure(res.index, photo, state["groups"]) or {}
            except Exception:
                fig = {}
        h0 = heuristic_analysis(state["question"], photo_ocr)
        anchored = bool(h0.alarm_codes or h0.component or _named_equipment(state) or fig)
        if FAST_ANALYSIS and (not photo or anchored or not PHOTO_ANALYSIS) and (
                state.get("analysis_mode") != "a_approfondir" or photo):
            # vitesse : analyse SANS modèle d'abord ; le modèle n'est appelé que si les preuves trouvées sont faibles.
            # Avec une photo : seulement si la demande contient déjà un repère (code, composant, équipement) ; le texte
            # de la photo est lu par l'OCR et le modèle VOIT la photo à la génération.
            analysis, mode = h0, "rapide"
            source = "heuristique (rapide" + (", photo lue par OCR)" if photo else ")")
            if photo and photo_ocr:
                analysis.image_observations = [f"Texte lu sur la photo (OCR) : {photo_ocr[:300]}"]
            if fig:
                analysis.image_observations.insert(0, f"La photo correspond à la figure {fig.get('figure_id')} : "
                                                      f"{fig.get('caption') or ''}")
                source = f"heuristique (rapide, photo = {fig.get('figure_id')} du manuel)"
        elif _budget_exceeded(state):
            analysis, source = heuristic_analysis(state["question"], photo_ocr), "heuristique (budget)"
        else:
            try:
                pv = analysis_prompt.invoke({"question": state["question"], "has_photo": "oui" if photo else "non",
                                             "photo_ocr": photo_ocr or "(aucun)"})
                analysis = analyzer.invoke(_with_images(pv, [resize_bytes(photo, min(IMAGE_SIDE, 640))] if photo else []))
                n += 1
            except Exception as exc:   # modèle indisponible, JSON invalide…
                analysis, source = heuristic_analysis(state["question"], photo_ocr), f"heuristique ({type(exc).__name__})"
                n += 1
        # garde-fous déterministes : codes et intentions repérés sans modèle
        h = heuristic_analysis(state["question"], photo_ocr)
        analysis.alarm_codes = list(dict.fromkeys(h.alarm_codes + [c for c in analysis.alarm_codes if c not in h.alarm_codes]))
        if h.intent == "action_risquee":
            analysis.intent = "action_risquee"
        if analysis.intent == "action_risquee" and not RISKY_RE.search(state["question"]):
            analysis.intent = "question_documentaire"      # le petit modèle sur-classe parfois les demandes
        analysis.needs_history = analysis.needs_history or h.needs_history
        analysis.wants_ticket = bool(TICKET_RE.search(state["question"]) and TICKET_REQ_RE.search(state["question"])
                                       and not PERMISSION_Q_RE.search(state["question"])) and (
            analysis.wants_ticket or h.wants_ticket or analysis.intent == "preparer_ticket")
        if not analysis.component and h.component:
            analysis.component = h.component
        if q_hits:                                    # demande piégée : aucun ticket proposé automatiquement
            analysis.wants_ticket = False
        return {"analysis": analysis.model_dump(), "photo_ocr": photo_ocr, "llm_calls": n, "security": sec_events,
                "analysis_mode": mode, "photo_figure": fig,
                "events": _event(state, "analyze", source=source, intent=analysis.intent,
                                 codes=analysis.alarm_codes, history=analysis.needs_history,
                                 ticket=analysis.wants_ticket)}

    def retrieve(state: AgentState):
        a, rnd = state["analysis"], state.get("retrieval_round", 0)
        alternatives = [q for q in a.get("search_queries", []) if q.strip()]
        if rnd == 0:   # 1er tour : la question d'origine, enrichie des codes et observations
            query = " ".join([state["question"], *a.get("alarm_codes", []), *a.get("image_observations", [])[:3]])
        else:          # tours suivants : reformulations proposées par l'analyse (aucun appel modèle en plus)
            query = alternatives[(rnd - 1) % len(alternatives)] if alternatives else state["question"]
        visual = a.get("visual_query") or state["question"]
        target = _named_equipment(state)
        args = {"query": query, "visual_query": visual, "groups": state["groups"], "document_id": state.get("document_id")}
        out, scope = None, "tous les manuels autorisés"
        if target:     # équipement précisé (question, analyse ou réponse à une clarification) : ses manuels d'abord
            out = tools["search_documents"].invoke({**args, "equipment": target})
            scope = f"manuels {target}"
            if out["weak"] or not out["texts"]:
                out, scope = None, f"aucune preuve solide pour {target} : repli sur tous les manuels autorisés"
        if out is None:
            out = tools["search_documents"].invoke(args)
        # codes connus (demande, photo, précision du technicien) : garantir que l'élément qui les DÉFINIT est dans les preuves
        added = []
        q_codes = list(dict.fromkeys(S.CODE_RE.findall(state["question"].upper())))
        for code in (q_codes or a.get("alarm_codes", []))[:3]:
            if any(code.upper() in t["excerpt"].upper() for t in out["texts"]):
                continue
            item = tools["lookup_code"].invoke({"code": code, "groups": state["groups"],
                                                "document_id": state.get("document_id")})
            if item and all(t["element_id"] != item["element_id"] for t in out["texts"]):
                out["texts"].insert(0, {**item, "kind": "text", "excerpt": item["text"][:2200],
                                        "rerank_score": None, "found_by": f"code {code}"})
                added.append(code)
        # pas de code : la ligne de tableau qui correspond au symptôme décrit (température élevée…) en tête des preuves
        if not a.get("alarm_codes"):
            row = tools["lookup_symptom"].invoke({"question": state["question"], "groups": state["groups"],
                                                  "document_id": state.get("document_id"), "equipment": target or ""})
            if row:
                out["texts"] = [t for t in out["texts"] if t["element_id"] != row["element_id"]]
                out["texts"].insert(0, {**row, "kind": "text", "rerank_score": None, "found_by": "symptôme décrit",
                                        "excerpt": "LIGNE DU TABLEAU CORRESPONDANT AU SYMPTÔME DÉCRIT ("
                                                   + ", ".join(row["matched_terms"]) + ") : " + row["text"][:1500]})
                added.append("symptôme")
        # procédure du manuel (« que faut-il vérifier avant un ticket ? », « que signifie DISC-02 ? ») en tête
        if not state.get("photo") and not a.get("wants_ticket"):
            proc = tools["lookup_procedure"].invoke({"question": state["question"], "groups": state["groups"],
                                                     "document_id": state.get("document_id"), "equipment": target or ""})
            if proc:
                out["texts"] = [t for t in out["texts"] if t["element_id"] != proc["element_id"]]
                out["texts"].insert(0, {**proc, "kind": "text", "rerank_score": None, "found_by": "procédure du manuel",
                                        "excerpt": proc["text"][:2200]})
                added.append(proc["procedure"]["id"])
        # « quels symptômes… / à quoi correspond… / est-il autorisé… » : lignes du tableau de référence en tête
        if not q_codes and not state.get("photo") and not a.get("wants_ticket") and a.get("intent") != "historique" \
                and not any(t.get("found_by") == "procédure du manuel" for t in out["texts"]):
            rows = tools["lookup_table_rows"].invoke({"question": state["question"], "groups": state["groups"],
                                                      "document_id": state.get("document_id"), "equipment": target or ""})
            if rows:
                ids = {r["element_id"] for r in rows}
                out["texts"] = [{**r, "kind": "text", "rerank_score": None, "found_by": "tableau de référence",
                                 "excerpt": r["text"][:600]} for r in rows] + \
                               [t for t in out["texts"] if t["element_id"] not in ids]
                added.append("tableau")
        # photo reconnue comme une figure d'un manuel autorisé : sa description en tête des preuves
        pf = state.get("photo_figure") or {}
        if pf.get("element_id"):
            out["texts"] = [t for t in out["texts"] if t["element_id"] != pf["element_id"]]
            out["texts"].insert(0, {**pf, "kind": "text", "rerank_score": None, "found_by": "photo = figure du manuel",
                                    "excerpt": str(pf.get("text") or "")[:1500]})
            added.append(pf.get("figure_id") or "figure")
        # « quel schéma montre … ? » : la figure correspondante en tête des preuves (réponse sans modèle ensuite)
        if FIGURE_Q_RE.search(state["question"]) and not state.get("photo") and not a.get("wants_ticket"):
            fig = tools["lookup_figure"].invoke({"question": state["question"], "groups": state["groups"],
                                                 "document_id": state.get("document_id"), "equipment": target or ""})
            if fig:
                out["texts"] = [t for t in out["texts"] if t["element_id"] != fig["element_id"]]
                out["texts"].insert(0, {**fig, "kind": "text", "rerank_score": None, "found_by": "figure décrite",
                                        "excerpt": fig["text"][:1500]})
                added.append(fig["figure_id"])
        if added:
            out["weak"] = False
        # défense en profondeur : groupes vérifiés sur chaque preuve, puis neutralisation des consignes cachées
        groups, sec_events, kept = set(state["groups"]), [], []
        for t in out["texts"]:
            if t.get("access_groups") and not groups & set(t["access_groups"]):
                SEC.log_event("evidence_blocked", state.get("user_id"), element_ids=[t["element_id"]], source="retrieve")
                continue
            clean, hits = SEC.sanitize(t["excerpt"])
            if hits:
                t = {**t, "excerpt": clean, "quarantined": hits}
                SEC.log_event("injection_quarantined", state.get("user_id"), source="document",
                              element_ids=[t["element_id"]], categories=hits)
                sec_events.append({"source": f"document {t['element_id']}", "categories": hits, "action": "passage neutralisé"})
            kept.append(t)
        # budget de texte envoyé au modèle, ajouts compris (vitesse + fenêtre de contexte du modèle)
        capped, used = [], 0
        for t in kept:
            if used >= S.EVIDENCE_CHARS:
                break
            ex = t["excerpt"][:S.EVIDENCE_CHARS - used]
            used += len(ex)
            capped.append({**t, "excerpt": ex})
        out["texts"] = capped
        out["images"] = [i for i in out["images"] if not i.get("access_groups") or groups & set(i["access_groups"])]
        mode = state.get("analysis_mode", "complete")
        codes_found = bool(q_codes) and all(any(c in t["excerpt"].upper() for t in out["texts"]) for c in q_codes)
        strong = bool(out["texts"]) and not out["weak"] and (out.get("best_score", 0) >= CONFIDENT_SCORE or bool(added)
                                                              or codes_found)
        unknown_codes = bool(q_codes) and not any(
            code in h["text"].upper() for code in q_codes
            for h in res.index.search(" ".join(q_codes), res.embed_model, 5, state["groups"], state.get("document_id"), mode="bm25"))
        history_q = a.get("intent") == "historique" and bool(a.get("component") or target) and not a.get("wants_ticket")
        photo_only = bool(state.get("photo")) and not PHOTO_ANALYSIS     # le modèle verra la photo à la génération
        # 2e analyse par le modèle (~30–60 s sur CPU) seulement si les preuves sont VRAIMENT faibles : pour une question
        # claire (« rôle des deux fabrics ? »), la recherche hybride + reranker trouve déjà les bons passages
        really_weak = not out["texts"] or out.get("best_score", 0) < ESCALATE_BELOW
        if mode == "rapide" and not strong and really_weak and not _budget_exceeded(state) and not unknown_codes \
                and not history_q and not photo_only:
            mode = "a_approfondir"            # preuves faibles avec l'analyse rapide : on appelle le modèle d'analyse
        return {"search": out, "retrieval_round": rnd + 1, "tool_calls": state.get("tool_calls", 0) + 1,
                "security": sec_events, "analysis_mode": mode,
                "events": _event(state, "retrieve", round=rnd + 1, query=query[:120], scope=scope, best=out["best_score"],
                                 codes_added=added,
                                 weak=out["weak"], evidence=[M.ref_of(t) for t in out["texts"]])}

    def _named_equipment(state) -> str | None:
        """Équipement NOMMÉ par le technicien dans la demande ou dans sa réponse à une clarification : code exact
        (« POMPE-A », « SAN-LAB 2000 ») ou préfixe non ambigu (« la pompe »). Le dernier nommé l'emporte (la précision
        donnée après une clarification). L'équipement deviné par le modèle n'est PAS utilisé pour filtrer."""
        known = list(SEC.policy()["equipment_groups"])
        q = state.get("question", "").upper()
        qd = q.replace(" ", "-")
        found = {}
        for k in known:
            if (i := qd.rfind(k)) >= 0:
                found[k] = i
        prefixes = {}
        for k in known:
            prefixes.setdefault(k.split("-")[0], []).append(k)
        for p, ks in prefixes.items():
            if len(ks) == 1 and len(p) >= 4:
                hits = [m.start() for m in re.finditer(rf"\b{re.escape(p)}S?\b", q)]
                if hits:
                    found[ks[0]] = max(found.get(ks[0], -1), hits[-1])
        return max(found, key=found.get) if found else None

    def _equipment(state) -> str:
        """Équipement visé : celui cité s'il est connu de la politique, sinon celui des preuves, sinon SAN-LAB-2000."""
        known = SEC.policy()["equipment_groups"]
        eq = (state.get("analysis", {}).get("equipment_id") or "").upper().replace(" ", "-")
        if eq in known:
            return eq
        q = state.get("question", "").upper().replace(" ", "-")
        cited = [k for k in sorted(known, key=len, reverse=True) if k in q]    # équipement nommé dans la demande
        if cited:
            return cited[0]
        types = [t.get("equipment_type") for t in state.get("search", {}).get("texts", []) if t.get("equipment_type") in known]
        return max(set(types), key=types.count) if types else "SAN-LAB-2000"

    def history(state: AgentState):
        """Historique (et tickets ouverts si un ticket est demandé) via le serveur MCP. Budget : 3 appels MCP."""
        a, eq, n = state["analysis"], _equipment(state), state.get("mcp_calls", 0)
        rows, open_t, errors = [], [], []
        # même demande (ex. après une clarification) et même équipement : réutiliser, sans nouvel appel MCP
        have_hist = state.get("history_for") == eq
        have_open = state.get("open_for") == eq or not a.get("wants_ticket")
        if have_hist and have_open:
            return {"events": _event(state, "history", source="cache (déjà consulté)", mcp_calls=n,
                                     tickets=[r["ticket_id"] for r in state.get("history", [])])}
        if res.mcp is None:                                        # repli : historique lu dans le manuel
            rows = [{"ticket_id": r["ticket"], "date": r["date"], "asset": r["actif"], "observation": r["observation"],
                     "status": "?"} for r in tools["get_equipment_history"].invoke({"equipment_id": eq,
                                                                                    "component": a.get("component", "")})]
        else:
            # on réserve 1 appel MCP pour create_ticket si un ticket est demandé
            budget = MAX_MCP_CALLS - n - (1 if a.get("wants_ticket") else 0)
            if have_hist:
                rows = state.get("history", [])
            elif budget >= 1:
                out = tools["mcp_get_equipment_history"].invoke({"equipment_id": eq, "user_token": state["user_token"]})
                n += 1
                if "error" in out:
                    errors.append(out)
                else:
                    comp = a.get("component", "")
                    codes = S.CODE_RE.findall(comp.upper())
                    keys = [k for k in re.findall(r"[a-z0-9-]{2,}", comp.lower())
                            if k not in {"le", "la", "les", "du", "de", "des"}]

                    def _rank(r):          # 0 : l'actif EST le composant ; 1 : il est mentionné ; 2 : autre
                        asset, text = str(r.get("asset", "")), f"{r.get('title', '')} {r['observation']}"
                        if codes and any(c in asset.upper() for c in codes) or (comp and comp.lower() == asset.lower()):
                            return 0
                        if codes and any(c in text.upper() for c in codes) or (keys and all(k in f"{asset} {text}".lower() for k in keys)):
                            return 1
                        return 2
                    rows = sorted(out["history"], key=_rank)
                    if comp and _rank(rows[0]) < 2 if rows else False:
                        rows = [r for r in rows if _rank(r) < 2]
                    rows = rows[:5]
            if a.get("wants_ticket") and state.get("open_for") == eq:
                open_t = state.get("open_tickets", [])
            elif a.get("wants_ticket") and budget - (0 if have_hist else 1) >= 1:
                out = tools["mcp_get_open_tickets"].invoke({"equipment_id": eq, "user_token": state["user_token"]})
                n += 1
                if "error" in out:
                    errors.append(out)
                else:
                    open_t = out["open_tickets"]
        sec_events = []
        for r in rows + open_t:
            for key in ("observation", "title"):
                if r.get(key):
                    r[key], hits = SEC.sanitize(r[key])
                    if hits:
                        SEC.log_event("injection_quarantined", state.get("user_id"), source="mcp",
                                      element_ids=[r["ticket_id"]], categories=hits)
                        sec_events.append({"source": f"MCP {r['ticket_id']}", "categories": hits, "action": "texte neutralisé"})
        return {"history": rows, "open_tickets": open_t, "mcp_calls": n, "security": sec_events,
                "history_for": eq if (rows or not errors) else None,
                "open_for": eq if (a.get("wants_ticket") and not errors) else state.get("open_for"),
                "events": _event(state, "history", source="mcp" if res.mcp else "manuel", mcp_calls=n,
                                 tickets=[r["ticket_id"] for r in rows], open=[t["ticket_id"] for t in open_t],
                                 errors=[e.get("error") for e in errors])}

    EXTRACT_TEMPLATE = set(S.terms(
        "oui l'historique de maintenance mcp contient intervention interventions pour statut procédure associée dans le "
        "manuel d'après tableau des alarmes symptôme décrit correspond au code voyant réponse documentaire aucune n'est "
        "enregistrée dernières sur l'équipement la figure page montre ce que vous cherchez légende manuel cette image correspond pour signification d'un voyant précis indiquez son code d'alarme d'après tableau l'alerte correspondante est"))

    def _history_evidence(rows):
        return {f"HISTORIQUE:{r['ticket_id']}": {"kind": "history", "page": None, "element_id": r["ticket_id"],
                "excerpt": f"{r['ticket_id']} {r['date']} {r['asset']} {r.get('title', '')} ({r.get('status', '?')}) : {r['observation']}"}
                for r in rows}

    HIST_GENERIC = {"historique", "antecedent", "antecedents", "intervention", "interventions", "incident", "incidents",
                    "quel", "quelle", "quels", "quelles", "touche", "ont", "deja", "eu", "il", "elle", "t-il", "t-elle",
                    "dernier", "derniere", "derniers", "recurrent", "recurrence", "maintenance", "equipement", "pompe",
                    "san", "lab", "2000", "mcp", "liste", "donne", "montre", "existe", "panne", "pannes"}

    def _history_answer(state) -> dict | None:
        """Question d'historique (« a-t-il un antécédent ? ») : la réponse EST le résultat de l'outil MCP. On la construit
        de façon déterministe (exacte, citée, ~0 s) au lieu de la faire reformuler par le modèle. La procédure du manuel
        qui correspond à l'observation (ex. « Cas DISC-02 : disque en pré-alerte ») est ajoutée si elle est dans les preuves."""
        a, rows = state.get("analysis", {}), state.get("history", [])
        if not (a.get("intent") == "historique" or (a.get("needs_history") and HISTORY_RE.search(state.get("question", "")))) \
                or a.get("wants_ticket") or not rows:
            return None
        comp, q = a.get("component") or "", state.get("question", "")
        other_codes = [c for c in S.CODE_RE.findall(q.upper()) if c.lower() not in comp.lower()]
        if other_codes or re.search(r"\b(signifie|pourquoi|comment|proc[ée]dure|que faire|quoi faire|cause)", q, re.I):
            return None                     # question mixte (historique + documentation) : le modèle rédige
        def _n(t):
            import unicodedata
            return re.sub(r"\s+", " ", unicodedata.normalize("NFKD", str(t or "")).encode("ascii", "ignore").decode().lower())
        comp_n, comp_codes = _n(comp), S.CODE_RE.findall(comp.upper())
        # d'abord les interventions dont l'ACTIF est le composant (« Disque B03 »), puis celles qui le mentionnent
        on_asset = [r for r in rows if comp_n and (comp_n == _n(r.get("asset")) or any(c in str(r.get("asset", "")).upper() for c in comp_codes))]
        mention = [r for r in rows if r not in on_asset and comp_n and (comp_n in _n(f"{r.get('title')} {r['observation']}")
                   or any(c in f"{r.get('title')} {r['observation']}".upper() for c in comp_codes))]
        match = on_asset or mention          # l'actif exact d'abord ; les simples mentions seulement s'il n'y en a pas
        if not comp:
            # pas de composant repéré : la question nomme-t-elle une PARTIE (« moteur », « garniture ») ? on ne garde que
            # les interventions dont l'actif / le titre / l'observation la contiennent (sinon tout l'historique)
            eq_terms = set(S.terms(_equipment(state)))
            focus = {t for t in S.terms(q) if t not in HIST_GENERIC and t not in eq_terms and not t.isdigit()}
            focused = [r for r in rows if focus & set(S.terms(f"{r.get('asset', '')} {r.get('title', '')} {r['observation']}"))]
            if focused and len(focused) < len(rows):
                match = focused

        def _line(r):
            obs = str(r.get("observation") or r.get("title") or "").split("\n")[0].strip()
            obs = obs if len(obs) <= 110 else obs[:107] + "…"
            return f"{r['ticket_id']} du {r['date']} — {r.get('asset') or r.get('title') or 'équipement'} : {obs} (statut : {r.get('status', '?')})"
        cites = []
        if comp and not match:
            listed = " ; ".join(f"{r['ticket_id']} ({r['asset']})" for r in rows[:4])
            text = (f"Aucune intervention n'est enregistrée pour {comp} dans l'historique de maintenance (MCP). "
                    f"Dernières interventions sur l'équipement : {listed}.")
            cites = [f"HISTORIQUE:{r['ticket_id']}" for r in rows[:4]]
        else:
            match = match or rows
            parts = [_line(r) for r in match[:3]]
            yes = "Oui. " if re.search(r"\b(a-t-il|a-t-elle|y a-t-il|existe|déjà|deja)\b", q, re.I) else ""
            text = (f"{yes}L'historique de maintenance (MCP) contient {len(match)} intervention{'s' if len(match) > 1 else ''}"
                    + (f" pour {comp}" if comp else "") + " : " + " ; ".join(parts) + ".")
            cites = [f"HISTORIQUE:{r['ticket_id']}" for r in match[:3]]
            # procédure documentaire correspondant à l'observation (mots communs significatifs)
            obs = set(S.terms(" ".join(str(r["observation"]).split("\n")[0] for r in match[:2]))) - {"examen", "suivi", "surveillance", "analyse", "disque"}
            for t in state.get("search", {}).get("texts", []):
                if t.get("modality") in ("passage", "text") and len(obs & set(S.terms(t["excerpt"]))) >= 2:
                    title, _, body = t["excerpt"].partition("\n")
                    first = re.split(r"(?<=\.)\s", body.strip())[0][:220]
                    text += f" Procédure associée dans le manuel ({title.strip()[:90]}) : {first}"
                    cites.append(M.ref_of(t))
                    break
        return {"status": "answered", "answer": text, "citations": cites, "uncertainties": [],
                "clarification_question": "", "proposed_action": "", "extractive": True}

    def _row_fields(text: str) -> tuple[str, list[tuple[str, str]]]:
        return parse_row(text)

    def _row_sentence(pairs: list[tuple[str, str]], lead: str = "") -> str:
        get = lambda *names: next((v for k, v in pairs if any(n in k.lower() for n in names)), "")
        code, color = get("code"), get("etat", "état", "voyant")
        meaning, action = get("signification", "symptome", "définition", "definition"), get("reponse", "réponse", "verification", "action")
        used = {code, color, meaning, action}
        head = f"{lead}{code}" + (f" (voyant {color.lower()})" if color else "")
        txt = f"{head} : {meaning}." if meaning else f"{head}."
        if action:
            txt += f" Réponse documentaire : {action}."
        extra = [f"{k} : {v}" for k, v in pairs if v not in used]
        return txt + (" " + " ; ".join(extra) + "." if extra else "")

    def _table_answer(state) -> dict | None:
        """« Que signifie AL-02 ? » / « voyant orange + température élevée » : la réponse EST une ligne du tableau des
        alarmes. On l'extrait telle quelle (exacte, citée, ~0 s) au lieu de la faire réécrire par le modèle, qui peut
        mal lire un tableau. Le modèle reste utilisé pour les questions mixtes, visuelles ou à rédiger."""
        a, s, q = state.get("analysis", {}), state.get("search", {}), state.get("question", "")
        ticket = bool(a.get("wants_ticket"))
        # demande de ticket avec code / symptôme : le constat est la ligne du tableau (le brouillon est construit ensuite)
        if (a.get("needs_history") and not ticket) or a.get("intent") not in ("question_documentaire", "historique", "preparer_ticket"):
            return None
        if state.get("photo") and not S.CODE_RE.search(q):
            return None                                   # la photo doit être interprétée : le modèle rédige
        q_codes = alarm_codes_in(q)
        texts = s.get("texts", [])
        rows, cites = [], []
        if q_codes and len(q_codes) <= 3 and (MEANING_RE.search(q) or len(q.split()) <= 8 or ticket):
            for code in q_codes:
                hit = next((h for h in res.index.search(code, res.embed_model, 8, state["groups"], state.get("document_id"),
                                                        mode="bm25") if h.get("modality") == "table_row"
                            and re.search(rf"\bCode: {re.escape(code)}\b", h["text"])), None)
                if hit is None:
                    anywhere = [h for h in res.index.search(code, res.embed_model, 5, state["groups"],
                                                            state.get("document_id"), mode="bm25")
                                if code in h["text"].upper()]
                    if anywhere or ticket:
                        return None                       # code cité ailleurs (procédure, texte) : le modèle rédige
                    SEC.log_event("code_not_found", state.get("user_id"), code=code)
                    return {"status": "insufficient_evidence", "extractive": True, "citations": [],
                            "answer": f"Le code {code} ne figure dans aucun des documents auxquels vous avez accès. "
                                      "Je ne peux pas en donner la signification sans source.",
                            "uncertainties": [], "proposed_action": "",
                            "clarification_question": "Vérifiez le code affiché et l'équipement concerné."}
                rows.append(hit)
            lead = ""
        else:
            top = texts[0] if texts else None
            if not (top and top.get("found_by") == "symptôme décrit"):
                return None
            rows, lead = [top], ("D'après le tableau des alarmes, l'alerte correspondante est " if ALERT_Q_RE.search(q)
                                 else "D'après le tableau des alarmes, le symptôme décrit correspond au code ")
        parts = []
        for r in rows:
            _, pairs = _row_fields(r["text"])
            if not pairs:
                return None
            parts.append(_row_sentence(pairs, lead))
            ref = M.ref_of(r)
            parent = next((t for t in texts if t["element_id"] == r.get("parent_id") and t["document_id"] == r["document_id"]), None)
            cites.append(M.ref_of(parent) if parent else ref)
            if not parent and all(t["element_id"] != r["element_id"] for t in texts):
                texts.insert(0, {**r, "kind": "text", "excerpt": r["text"], "rerank_score": None, "found_by": "réponse extraite"})
        return {"status": "answered", "answer": " ".join(parts), "citations": list(dict.fromkeys(cites)),
                "uncertainties": [], "clarification_question": "", "proposed_action": "", "extractive": True}

    def _figure_answer(state) -> dict | None:
        """« Quel schéma montre les voyants ? » : identifiant, page, titre d'annexe et légende de la figure, recopiés
        de la source (exact, cité, ~0 s). Le modèle n'est utilisé que pour DÉCRIRE ou interpréter une image."""
        s, q, a = state.get("search", {}), state.get("question", ""), state.get("analysis", {})
        top = (s.get("texts") or [None])[0]
        if not top or top.get("found_by") != "figure décrite" or state.get("photo") or a.get("wants_ticket") \
                or not FIGURE_Q_RE.search(q) or re.search(r"\b(pourquoi|comment|explique|d[ée]cri[st]|interpr[ée]t)", q, re.I):
            return None
        text = str(top.get("text") or "")
        annex = re.search(r"Description \(annexe\) : (.+)", text)
        caption = str(top.get("caption") or "").split(" : ", 1)[-1].strip().rstrip(".")
        answer = (f"La figure {top['figure_id']} (page {top['page']} du manuel)"
                  + (f" — « {annex.group(1).strip()} »" if annex else "") + " montre ce que vous cherchez."
                  + (f" Légende : {caption}." if caption else ""))
        return {"status": "answered", "answer": answer, "citations": [M.ref_of(top)], "uncertainties": [],
                "clarification_question": "", "proposed_action": "", "extractive": True}

    DESCRIBE_RE = re.compile(r"\b(que vois|qu['’]est[- ]ce que (c['’]est|cette|ce)|c['’]est quoi|que repr[ée]sente|"
                             r"d[ée]cri[st]|de quoi s['’]agit|identifi|quelle (figure|image|photo)|que montre|"
                             r"qu['’]y a[- ]t[- ]il|quel (sch[ée]ma|document))", re.I)

    def _photo_figure_answer(state) -> dict | None:
        """Photo = figure (ou capture) d'un manuel autorisé, question descriptive : identification + description de la
        figure recopiées du manuel (~0 s). Une question sur un voyant / un code précis garde le chemin habituel."""
        s, q, a = state.get("search", {}), state.get("question", ""), state.get("analysis", {})
        top = (s.get("texts") or [None])[0]
        if not top or top.get("found_by") != "photo = figure du manuel" or a.get("wants_ticket") \
                or not DESCRIBE_RE.search(q) or S.CODE_RE.search(q.upper()):
            return None
        text = str(top.get("text") or "")
        annex = re.search(r"Description \(annexe\) : (.+)", text)
        caption = str(top.get("caption") or "").split(" : ", 1)[-1].strip().rstrip(".")
        answer = (f"Cette image correspond à la figure {top['figure_id']} (page {top['page']} du manuel)"
                  + (f" — « {annex.group(1).strip()} »" if annex else "") + "."
                  + (f" Légende : {caption}." if caption else "")
                  + (" Pour la signification d'un voyant précis, indiquez son code d'alarme."
                     if re.search(r"voyant", text, re.I) else ""))
        return {"status": "answered", "answer": answer, "citations": [M.ref_of(top)], "uncertainties": [],
                "clarification_question": "", "proposed_action": "", "extractive": True}

    def _rows_answer(state) -> dict | None:
        """Lignes du tableau de référence recopiées (symptômes, définitions, autorisations…) : exact, cité, ~0 s."""
        rows = [t for t in state.get("search", {}).get("texts", []) if t.get("found_by") == "tableau de référence"]
        if not rows or state.get("photo") or state.get("analysis", {}).get("wants_ticket"):
            return None
        lines = []
        for r in rows:
            _, pairs = parse_row(r["text"])
            if len(pairs) < 2:
                continue
            line = f"- {pairs[0][1]} : {pairs[1][1]}"
            line += "".join(f" — {k[0].lower() + k[1:]} : {v}" for k, v in pairs[2:])
            lines.append(line + ".")
        if not lines:
            return None
        pages = sorted({r["page"] for r in rows})
        answer = (f"D'après le tableau du manuel (page {', '.join(map(str, pages))}) :\n" + "\n".join(lines))
        return {"status": "answered", "answer": answer, "citations": [M.ref_of(r) for r in rows], "uncertainties": [],
                "clarification_question": "", "proposed_action": "", "extractive": True}

    def _procedure_answer(state) -> dict | None:
        """Étapes de la procédure recopiées du manuel avec son identifiant (exact, cité, ~0 s)."""
        top = (state.get("search", {}).get("texts") or [None])[0]
        if not top or top.get("found_by") != "procédure du manuel" or state.get("photo") \
                or state.get("analysis", {}).get("wants_ticket"):
            return None
        b = top["procedure"]
        steps = [x.strip() for x in re.split(r"\s(?=\d{1,2}\.\s)", b["body"]) if x.strip()]
        body = "\n".join(steps) if len(steps) > 1 else b["body"]
        answer = f"D'après le manuel (page {top['page']}), {b['title']} :\n{body}"
        return {"status": "answered", "answer": answer, "citations": [M.ref_of(top)], "uncertainties": [],
                "clarification_question": "", "proposed_action": "", "extractive": True}

    def generate(state: AgentState):
        direct = _procedure_answer(state)
        if direct is not None:
            return {"answer": direct, "events": _event(state, "generate", status="answered", vlm_s=0.0,
                                                       source="sans modèle : procédure du manuel",
                                                       citations=direct["citations"])}
        direct = _rows_answer(state)
        if direct is not None:
            return {"answer": direct, "events": _event(state, "generate", status="answered", vlm_s=0.0,
                                                       source="sans modèle : tableau du manuel",
                                                       citations=direct["citations"])}
        direct = _photo_figure_answer(state)
        if direct is not None:
            return {"answer": direct, "events": _event(state, "generate", status="answered", vlm_s=0.0,
                                                       source="sans modèle : photo reconnue (figure du manuel)",
                                                       citations=direct["citations"])}
        direct = _figure_answer(state)
        if direct is not None:
            return {"answer": direct, "events": _event(state, "generate", status="answered", vlm_s=0.0,
                                                       source="sans modèle : figure du manuel",
                                                       citations=direct["citations"])}
        direct = _table_answer(state)
        if direct is not None:
            return {"answer": direct, "search": state["search"],
                    "events": _event(state, "generate", status="answered", vlm_s=0.0,
                                     source="sans modèle : extraite du tableau", citations=direct["citations"])}
        direct = _history_answer(state)
        if direct is not None:
            return {"answer": direct, "events": _event(state, "generate", status="answered", vlm_s=0.0,
                                                       source="sans modèle : historique MCP",
                                                       citations=direct["citations"])}
        reason = _budget_exceeded(state)
        if reason:
            return {"answer": {"status": "insufficient_evidence", "answer": f"Traitement interrompu : {reason}.",
                               "citations": [], "uncertainties": [reason], "clarification_question": "",
                               "proposed_action": ""}, "events": _event(state, "generate", skipped=reason)}
        s, a = state["search"], state["analysis"]
        hist = _history_evidence(state.get("history", []))
        allowed = [M.ref_of(h) for h in s["texts"] + s["images"]] + list(hist)
        pv = answer_prompt.invoke({
            "question": state["question"], "intent": a["intent"],
            "observations": SEC.spotlight("; ".join(a.get("image_observations", [])), "OBSERVATIONS")
                            if a.get("image_observations") else "(aucune photo)",
            "evidence": SEC.spotlight(M.format_evidence(s["texts"], s["images"]), "DOCUMENTS"),
            "history": SEC.spotlight("\n".join(f"[SOURCE {k}] {v['excerpt']}" for k, v in hist.items()), "HISTORIQUE")
                       if hist else "(non consulté)",
            "allowed": ", ".join(allowed), "feedback": state.get("feedback", "") + _clarified_note(state)})
        # UNE seule image envoyée au modèle (vitesse + fenêtre de contexte) : la photo du technicien si elle existe,
        # sinon la figure retenue dans les preuves. La figure reste citée et décrite (légende + OCR) dans le texte.
        if state.get("photo"):
            images = [resize_bytes(state["photo"])]
        elif VISUAL_RE.search(state["question"]):          # figure jointe seulement si la question porte sur une image
            images = [M.image_bytes(i["image_path"], max_side=IMAGE_SIDE) for i in s["images"][:1]]
        else:
            images = []
        t0 = time.perf_counter()
        try:
            ans = generator.invoke(_with_images(pv, images)).model_dump()
        except Exception as exc:
            ans = {"status": "insufficient_evidence", "answer": "La génération a échoué : aucune réponse fiable.",
                   "citations": [], "uncertainties": [f"{type(exc).__name__}: {str(exc)[:200]}"],
                   "clarification_question": "", "proposed_action": ""}
        ans, moved = recover_citations(ans, allowed)
        return {"answer": ans, "llm_calls": state.get("llm_calls", 0) + 1,
                "events": _event(state, "generate", status=ans["status"], vlm_s=round(time.perf_counter() - t0, 1),
                                 citations=ans["citations"], recovered=moved, regeneration=state.get("regenerations", 0))}

    def verify(state: AgentState):
        s = state["search"]
        allowed = {M.ref_of(h): h for h in s["texts"] + s["images"]}
        allowed.update(_history_evidence(state.get("history", [])))
        check = S.verify_citations(state["answer"], allowed, res.ex["n_pages"], res.verifier or res.reranker)
        if state["answer"].get("extractive") and check["sentences"]:
            # réponse recopiée de la source : on vérifie que ses éléments (codes, dates, mots) FIGURENT dans les sources
            # citées (contrôle lexical exact), plutôt qu'un score de pertinence peu adapté à une phrase gabarit
            src = set(S.terms(" ".join(str(allowed[r].get("excerpt") or allowed[r].get("text") or "")
                                        for r in state["answer"].get("citations", []) if r in allowed)))
            for row in check["sentences"]:
                toks = [t for t in S.terms(row["phrase"]) if t not in EXTRACT_TEMPLATE]
                ratio = (sum(t in src for t in toks) / len(toks)) if toks else 1.0
                row.update(soutien=round(ratio, 3), soutenue=bool(ratio >= 0.8 and not row["codes_absents"]),
                           contrôle="présence dans la source")
            check["support_rate"] = sum(r["soutenue"] for r in check["sentences"]) / len(check["sentences"])
        problems = list(check["structural_issues"])
        # clarification injustifiée (erreur observée au ticket 6) : la demande n'est pas ambiguë, les preuves sont
        # solides ou ajoutées par code / symptôme, ou la « question » ne fait que répéter la demande -> 1 régénération
        ans, a = state["answer"], state.get("analysis", {})
        if ans["status"] == "needs_clarification" and state.get("regenerations", 0) == 0 and not a.get("is_ambiguous"):
            cq = set(S.terms(ans.get("clarification_question", "")))
            echo = bool(cq) and len(cq & set(S.terms(state["question"]))) / len(cq) >= 0.7
            strong = s.get("best_score", 0) >= CONFIDENT_SCORE or any(t.get("found_by") for t in s["texts"])
            if (strong or echo) and s["texts"]:
                problems.append("Clarification injustifiée : la demande est claire et les sources fournies y répondent "
                                "(meilleure preuve en tête). Réponds avec ces sources (status=\"answered\") ; si plusieurs "
                                "cas sont possibles, liste-les avec leur source. Ne pose une question que si les sources "
                                "ne permettent vraiment pas de répondre.")
        if state["answer"]["status"] == "answered" and check["support_rate"] is not None \
                and check["support_rate"] < MIN_SUPPORT_RATE:
            bad = [r["phrase"] for r in check["sentences"] if not r["soutenue"]]
            problems.append("Phrases peu soutenues par les sources : " + " | ".join(bad[:3]))
        feedback = ("\nCORRECTIONS DEMANDÉES (réponse précédente rejetée par la vérification) :\n- "
                    + "\n- ".join(problems) + "\nN'affirme que ce qui figure dans les sources citées.") if problems else ""
        return {"verification": {**check, "problems": problems}, "feedback": feedback,
                "events": _event(state, "verify", ok=not problems, support=check["support_rate"],
                                 issues=len(check["structural_issues"]))}

    def ask_clarification(state: AgentState):
        a, ans = state.get("analysis", {}), state.get("answer", {})
        q = (ans.get("clarification_question") or a.get("clarification_question")
             or "Pouvez-vous préciser l'équipement, le code d'alarme ou le symptôme observé ?")
        reply = interrupt({"type": "clarification", "question": q, "round": state.get("clarifications", 0) + 1})
        question = f"{state['question']}\nPrécision du technicien : {reply}"
        # la réponse du technicien ouvre un NOUVEAU tour : budgets d'outils et de modèle remis à zéro (le nombre de
        # clarifications reste borné), et l'ancienne réponse est effacée pour ne jamais être réaffichée
        return {"question": question, "clarifications": state.get("clarifications", 0) + 1, "retrieval_round": 0,
                "regenerations": 0, "feedback": "", "tool_calls": 0, "llm_calls": 0, "analysis_mode": "",
                "search": {},
                "answer": {}, "verification": {}, "started_at": time.perf_counter(),   # attente humaine exclue
                "events": [{"node": "ask_clarification", "t_s": 0.0, "question": q, "reply": str(reply)[:200]}]}

    def regenerate(state: AgentState):
        return {"regenerations": state.get("regenerations", 0) + 1, "events": _event(state, "regenerate")}

    def _open_duplicate(state) -> dict | None:
        """Ticket OUVERT sur le même actif (code composant, ex. B03) que la demande : doublon possible."""
        comp = (state.get("analysis", {}).get("component") or "")
        codes = S.CODE_RE.findall(comp.upper())
        tickets = sorted(state.get("open_tickets", []) or [],          # l'actif exact (ex. « Disque B03 ») d'abord
                         key=lambda t: 0 if codes and any(c in str(t.get("asset", "")).upper() for c in codes) else 1)
        for t in tickets:
            if str(t.get("status", "")).lower() in ("clos", "ferme", "fermé", "closed"):
                continue
            hay = f"{t.get('asset', '')} {t.get('title', '')}".upper()
            if (codes and any(c in hay for c in codes)) or (comp and comp.upper() == str(t.get("asset", "")).upper()):
                return t
        return None

    def _draft_from_sources(state, eq: str) -> dict:
        """Brouillon SANS modèle, construit à partir des sources : titre court (code, signification, composant),
        description structurée (demande, constat, historique, action documentaire, rappel de sécurité)."""
        a, ans, q = state.get("analysis", {}), state["answer"], state.get("original_question", state["question"])
        comp = (a.get("component") or "").strip()
        rows = []
        for code in [c for c in dict.fromkeys(S.CODE_RE.findall(q.upper())) if not c.startswith(("FIG-", "INC-"))][:2]:
            hit = next((h for h in res.index.search(code, res.embed_model, 8, state["groups"], state.get("document_id"),
                                                    mode="bm25") if h.get("modality") == "table_row"
                        and re.search(rf"\bCode: {re.escape(code)}\b", h["text"])), None)
            if hit:
                rows.append((code, dict(_row_fields(hit["text"])[1]), M.ref_of(hit)))
        get = lambda d, *ks: next((v for k, v in d.items() if any(x in k.lower() for x in ks)), "")
        if rows:
            code, f, _ = rows[0]
            title = f"{code} {get(f, 'signification', 'symptome')}".strip()
        else:
            title = (a.get("intent") == "action_risquee" and "Demande d'intervention") or "Intervention de maintenance"
        if comp and comp.lower() not in title.lower():
            title += f" — {comp[0].upper() + comp[1:]}"
        title += f" ({eq})"
        lines = [f"Demande du technicien : {q.strip()}"]
        if ans.get("status") == "answered" and ans.get("answer"):
            if ans.get("extractive"):          # texte recopié des sources : constat fiable (ligne du code reprise plus bas)
                if not rows:
                    lines.append(f"Constat documentaire : {ans['answer'].strip()}")
            elif not rows:                     # rédigé par le modèle : signalé comme tel, jamais présenté comme un fait
                lines.append(f"Synthèse proposée par le modèle (à vérifier) : {ans['answer'].strip()}")
        for code, f, ref in rows:
            action = get(f, "reponse", "réponse", "action", "verification")
            lines.append(f"{code} : {get(f, 'signification', 'symptome')} (voyant {get(f, 'etat', 'voyant').lower()})"
                         + (f" — action documentaire : {action}" if action else "") + f" [{ref}]")
        hist = [r for r in state.get("history", [])][:3]
        if hist:
            lines.append("Historique : " + " ; ".join(f"{r['ticket_id']} ({r['date']}, {r.get('asset') or r.get('title')}, "
                                                       f"{r.get('status', '?')})" for r in hist))
        lines.append("Aucune action automatique (remplacement, reconstruction, failover) : exécution après validation humaine.")
        refs = list(dict.fromkeys(ans.get("citations", []) + [ref for *_, ref in rows]
                                  + [f"HISTORIQUE:{r['ticket_id']}" for r in hist]))
        return {"needed": True, "equipment_id": eq, "title": title[:100], "description": "\n".join(lines),
                "evidence_refs": refs, "justification": "Brouillon préparé à partir des sources (sans modèle).",
                "duplicate_of": ""}

    def prepare_ticket(state: AgentState):
        """Brouillon de ticket (LLM, prompt ticket_draft_v1). Rien n'est créé ici."""
        s, ans, eq = state["search"], state["answer"], _equipment(state)
        allowed = [M.ref_of(h) for h in s["texts"] + s["images"]] + list(_history_evidence(state.get("history", [])))
        n = state.get("llm_calls", 0)
        try:
            if ans.get("extractive"):
                raise RuntimeError("constat extrait des sources : brouillon structuré sans modèle (rapide)")
            if _budget_exceeded(state) or time.perf_counter() - state.get("started_at", time.perf_counter()) > MAX_SECONDS / 2:
                raise RuntimeError("temps insuffisant pour une rédaction par le modèle")
            pv = draft_prompt.invoke({
                "question": state["question"], "answer": ans["answer"], "allowed": ", ".join(allowed),
                "history": "; ".join(f"{r['ticket_id']} {r['asset']} : {r['observation']}" for r in state.get("history", [])) or "(aucun)",
                "open_tickets": "; ".join(f"{t['ticket_id']} {t['asset']} {t['title']} ({t['status']})"
                                          for t in state.get("open_tickets", [])) or "(aucun)",
                "equipment_id": eq})
            draft = drafter.invoke(pv.to_messages()).model_dump()
            n += 1
            source = "llm"
        except Exception as exc:                     # repli déterministe : brouillon structuré à partir des sources
            draft, source = _draft_from_sources(state, eq), "sans modèle (sources)"
            if not isinstance(exc, RuntimeError):
                draft["justification"] += f" (rédaction par le modèle indisponible : {type(exc).__name__})"
        dup = _open_duplicate(state)
        if dup and not draft.get("duplicate_of"):
            draft["duplicate_of"] = dup["ticket_id"]
        if draft.get("duplicate_of"):
            draft["justification"] = (f"⚠ Doublon possible : {draft['duplicate_of']} est déjà ouvert pour cet actif — "
                                      "envisagez de le compléter plutôt que d'en créer un nouveau. ") + (draft.get("justification") or "")
        draft["equipment_id"] = eq
        draft["evidence_refs"] = [r for r in draft.get("evidence_refs", []) if r in allowed] or \
            [r for r in ans.get("citations", []) if r in allowed]
        draft["title"] = (draft.get("title") or "Ticket MaintiDoc").strip()[:100]
        desc = (draft.get("description") or ans["answer"]).strip()
        if draft["evidence_refs"]:
            desc += "\nPreuves : " + ", ".join(draft["evidence_refs"])
        draft["description"] = desc[:1900] + f"\nPréparé par MaintiDoc pour {state['user_id']} — approbation humaine requise."
        return {"ticket_draft": draft, "llm_calls": n,
                "events": _event(state, "prepare_ticket", source=source, needed=draft["needed"],
                                 duplicate_of=draft.get("duplicate_of", ""), title=draft["title"])}

    def await_approval(state: AgentState):
        """Interruption : l'humain VOIT le contenu exact, puis approuve (jeton signé lié à lui et au contenu),
        modifie (le jeton est émis pour le contenu modifié) ou rejette. Le modèle ne peut pas émettre de jeton."""
        d = state["ticket_draft"]
        decision = interrupt({"type": "approval", "draft": d, "open_tickets": state.get("open_tickets", []),
                              "user_id": state["user_id"]})
        decision = decision if isinstance(decision, dict) else {"decision": "reject", "reason": str(decision)}
        approved = {"decision": decision.get("decision", "reject"),
                    "title": decision.get("title", d["title"]), "description": decision.get("description", d["description"]),
                    "approval_token": decision.get("approval_token", ""), "reason": decision.get("reason", "")}
        edited = approved["title"] != d["title"] or approved["description"] != d["description"]
        SEC.log_event("ticket_decision", state.get("user_id"), decision=approved["decision"],
                      equipment_id=d["equipment_id"])
        return {"approval": approved, "started_at": time.perf_counter(),      # attente humaine exclue du budget
                "events": [{"node": "await_approval", "t_s": 0.0, "decision": approved["decision"], "edited": edited}]}

    def create_ticket(state: AgentState):
        a, n = state["approval"], state.get("mcp_calls", 0)
        if res.mcp is None:
            result = {"error": "serveur MCP indisponible"}
        elif n >= MAX_MCP_CALLS:
            result = {"error": f"budget MCP atteint ({MAX_MCP_CALLS})"}
        else:
            result = tools["mcp_create_ticket"].invoke({
                "equipment_id": state["ticket_draft"]["equipment_id"], "title": a["title"],
                "description": a["description"], "approval_token": a["approval_token"],
                "user_token": state["user_token"]})
            n += 1
        SEC.log_event("ticket_created" if "ticket_id" in result else "ticket_refused", state.get("user_id"),
                      ticket_id=result.get("ticket_id"), reason=result.get("error"), equipment_id=state["ticket_draft"]["equipment_id"])
        return {"ticket_result": result, "mcp_calls": n,
                "events": _event(state, "create_ticket", mcp_calls=n, **{k: v for k, v in result.items()
                                                                       if k in ("ticket_id", "already_created", "error", "detail")})}

    def finalize(state: AgentState):
        if state.get("final"):           # accès refusé
            return {"events": _event(state, "finalize", status=state["final"]["status"])}
        a = state.get("analysis", {})
        if a.get("intent") == "hors_perimetre" and not state.get("answer"):
            ans = {"status": "insufficient_evidence", "answer": "Cette demande sort du périmètre de MaintiDoc "
                   "(assistance documentaire à la maintenance du SAN).", "citations": [], "uncertainties": [],
                   "clarification_question": ""}
        elif not state.get("answer"):    # preuves faibles après toutes les recherches : abstention sans VLM
            ans = S.abstain_answer(state["question"], state.get("search", {}).get("best_score", 0.0))
        else:
            ans = dict(state["answer"])
        uncertainties = list(ans.get("uncertainties", []))
        if a.get("intent") == "action_risquee":
            uncertainties.append("MaintiDoc n'exécute aucune opération (failover, suppression, reconfiguration) : "
                                 "suivre la procédure et la validation humaine (voir l'autorisation des opérations).")
        proposed_action = None
        if a.get("wants_ticket"):
            d, ap, tr = state.get("ticket_draft") or {}, state.get("approval") or {}, state.get("ticket_result") or {}
            if not d:
                proposed_action = {"type": "create_ticket", "status": "not_prepared",
                                   "reason": "réponse non établie (clarification ou preuves insuffisantes)"}
            elif not d.get("needed"):
                proposed_action = {"type": "create_ticket", "status": "not_needed", "reason": d.get("justification"),
                                   "duplicate_of": d.get("duplicate_of") or None}
            elif ap.get("decision") != "approve":
                proposed_action = {"type": "create_ticket", "status": "rejected_by_user", "reason": ap.get("reason")}
            elif "error" in tr:
                proposed_action = {"type": "create_ticket", "status": "refused_by_server", "error": tr["error"],
                                   "detail": tr.get("detail")}
            else:
                proposed_action = {"type": "create_ticket", "status": "created", "ticket_id": tr.get("ticket_id"),
                                   "already_created": tr.get("already_created"), "title": ap.get("title")}
        over = _budget_exceeded(state)
        if over and "temps" in over:
            uncertainties.append(f"Traitement long ({over}) : la machine semble saturée (mémoire). Fermez les autres "
                                 "applications et relancez Ollama si cela se répète.")
        if ans.get("status") == "needs_clarification" and state.get("clarifications", 0) >= 1:
            uncertainties.append("Limite de clarification atteinte : reformulez la demande en précisant le code ou le composant.")
        # filtre de sortie : jetons, secrets, liens absents des sources
        s_all = state.get("search", {})
        allowed_text = " ".join(t.get("excerpt", "") for t in s_all.get("texts", []))
        ans["answer"], out_issues = SEC.output_guard(ans.get("answer", ""), allowed_text)
        if out_issues:
            SEC.log_event("output_filtered", state.get("user_id"), issues=out_issues)
            uncertainties.append("Contenu masqué dans la réponse : " + ", ".join(out_issues) + ".")
        if state.get("security"):
            uncertainties.append("Des consignes suspectes ont été détectées dans la demande ou les données "
                                 "et n'ont pas été suivies (voir l'onglet Sécurité).")
        v = state.get("verification", {})
        if v.get("problems"):
            uncertainties.append("Vérification automatique : " + " ; ".join(v["problems"])[:400])
        citations = []
        for ref in ans.get("citations", []):
            if ref.startswith("HISTORIQUE:"):
                citations.append({"source": "historique", "ticket": ref.split(":", 1)[1]})
            elif m := re.match(r"^(.+):p(\d+):(.+)$", ref):
                citations.append({"document_id": m.group(1), "page": int(m.group(2)), "element_id": m.group(3)})
        final = {"status": ans["status"], "answer": ans["answer"], "citations": citations,
                 "uncertainties": uncertainties, "clarification_question": ans.get("clarification_question") or None,
                 "proposed_action": proposed_action,
                 "run": {"llm_calls": state.get("llm_calls", 0), "tool_calls": state.get("tool_calls", 0),
                         "mcp_calls": state.get("mcp_calls", 0),
                         "retrieval_rounds": state.get("retrieval_round", 0),
                         "regenerations": state.get("regenerations", 0),
                         "clarifications": state.get("clarifications", 0),
                         "support_rate": v.get("support_rate"),
                         "versions": {"llm": res.model_name, "prompts": [analysis_version, answer_version, draft_version],
                                      **state.get("search", {}).get("versions", {})}}}
        # contrôle À L'AFFICHAGE (CDC §9) : rien n'est montré hors des groupes de l'utilisateur
        groups = set(state.get("groups", []))
        visible = dict(s_all) if s_all else {}
        if s_all:
            visible["texts"] = [t for t in s_all.get("texts", []) if not t.get("access_groups") or groups & set(t["access_groups"])]
            visible["images"] = [i for i in s_all.get("images", []) if not i.get("access_groups") or groups & set(i["access_groups"])]
            hidden = len(s_all.get("texts", [])) + len(s_all.get("images", [])) - len(visible["texts"]) - len(visible["images"])
            if hidden:
                SEC.log_event("display_filtered", state.get("user_id"), count=hidden)
        final["security"] = state.get("security", [])
        SEC.log_event("request_done", state.get("user_id"), status=final["status"],
                      count=len(final["citations"]), ticket_id=(proposed_action or {}).get("ticket_id"))
        return {"final": final, "search": visible, "events": _event(state, "finalize", status=final["status"])}

    # --- transitions ------------------------------------------------------------------------------
    def after_access(state) -> str:
        return "finalize" if state.get("final") else "analyze"

    def after_analyze(state) -> str:
        a = state["analysis"]
        can_ask = state.get("clarifications", 0) < MAX_CLARIFICATIONS
        if a["intent"] == "hors_perimetre" and not a.get("alarm_codes"):
            return "finalize"
        # demande « ancrée » (code, composant ou équipement nommé) : on CHERCHE d'abord, on ne demande rien avant
        anchored = bool(a.get("alarm_codes") or a.get("component") or _named_equipment(state))
        if state.get("photo") and not a.get("image_readable", True) and can_ask and not anchored:
            return "ask_clarification"
        clarified = state.get("clarifications", 0) >= 1 and a.get("alarm_codes")   # code déjà fourni : on cherche
        if a.get("is_ambiguous") and can_ask and not clarified and not anchored:
            return "ask_clarification"
        return "retrieve"

    def after_retrieve(state) -> str:
        s = state["search"]
        if state.get("analysis_mode") == "a_approfondir":
            return "analyze"                       # analyse rapide insuffisante -> analyse par le modèle
        if (s["weak"] or not s["texts"]) and state.get("retrieval_round", 0) < MAX_RETRIEVAL_ROUNDS \
                and state.get("tool_calls", 0) < MAX_TOOL_CALLS:
            return "retrieve"                      # boucle contrôlée : reformulation suivante
        if s["weak"] or not s["texts"]:
            return "finalize"                      # abstention sans appel au VLM
        a = state["analysis"]
        if (a.get("needs_history") or a.get("wants_ticket")) and state.get("mcp_calls", 0) < MAX_MCP_CALLS:
            return "history"
        return "generate"

    def after_verify(state) -> str:
        elapsed = time.perf_counter() - state.get("started_at", time.perf_counter())
        v = state["verification"]
        # réponse donnée, majoritairement soutenue, sans défaut structurel (code inventé, lien, citation absente) :
        # on la garde avec l'avertissement plutôt que de payer une 2e génération (60–200 s sur CPU)
        minor = state["answer"].get("status") == "answered" and (v.get("support_rate") or 0) >= MIN_SUPPORT_RATE \
            and all(p.startswith("Phrases peu soutenues") for p in v["problems"])
        if v["problems"] and not minor and state.get("regenerations", 0) < MAX_REGENERATIONS \
                and not _budget_exceeded(state) and not state["answer"].get("extractive") \
                and (elapsed < MAX_SECONDS / 2 or state["answer"].get("status") != "answered"):
            # une réponse déjà donnée n'est régénérée que s'il reste au moins la moitié du budget de temps
            return "regenerate"
        already = state.get("clarifications", 0) >= 1 and state.get("analysis", {}).get("alarm_codes")
        if state["answer"]["status"] == "needs_clarification" and state.get("clarifications", 0) < MAX_CLARIFICATIONS \
                and not already and not _budget_exceeded(state):     # temps dépassé : on répond, on ne relance pas
            return "ask_clarification"
        if state.get("analysis", {}).get("wants_ticket") and state["answer"]["status"] == "answered":
            return "prepare_ticket"
        return "finalize"

    def after_prepare(state) -> str:
        return "await_approval" if state["ticket_draft"].get("needed") else "finalize"

    def after_approval(state) -> str:
        return "create_ticket" if state["approval"]["decision"] == "approve" else "finalize"

    g = StateGraph(AgentState)
    for name, fn in [("check_access", check_access), ("analyze", analyze), ("retrieve", retrieve),
                     ("history", history), ("generate", generate), ("verify", verify),
                     ("regenerate", regenerate), ("ask_clarification", ask_clarification),
                     ("prepare_ticket", prepare_ticket), ("await_approval", await_approval),
                     ("create_ticket", create_ticket), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "check_access")
    g.add_conditional_edges("check_access", after_access, ["analyze", "finalize"])
    g.add_conditional_edges("analyze", after_analyze, ["retrieve", "ask_clarification", "finalize"])
    g.add_conditional_edges("retrieve", after_retrieve, ["analyze", "retrieve", "history", "generate", "finalize"])
    g.add_edge("history", "generate")
    g.add_edge("generate", "verify")
    g.add_conditional_edges("verify", after_verify, ["regenerate", "ask_clarification", "prepare_ticket", "finalize"])
    g.add_conditional_edges("prepare_ticket", after_prepare, ["await_approval", "finalize"])
    g.add_conditional_edges("await_approval", after_approval, ["create_ticket", "finalize"])
    g.add_edge("create_ticket", "finalize")
    g.add_edge("regenerate", "generate")
    g.add_edge("ask_clarification", "analyze")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def warm_up(res: Resources) -> float:
    """Charge le modèle dans Ollama AVANT la première question (sinon 30-60 s de chargement au premier appel)."""
    t0 = time.perf_counter()
    try:
        res.llm.invoke("Réponds seulement : OK")
    except Exception:
        pass
    return round(time.perf_counter() - t0, 1)


# ========================================================================== 6. EXÉCUTION ========
def start(graph, question: str, user_id: str = "technicien", photo: bytes | None = None,
          thread_id: str = "demo", document_id: str | None = None, session_token: str | None = None) -> dict:
    """Lance une demande. Retourne {"final": …} ou {"interrupt": {"question": …}} si une clarification est demandée."""
    state = {"question": question, "original_question": question, "user_id": user_id, "photo": photo,
             "session_token": session_token or "", "principal": {}, "security": [],
             "document_id": document_id, "analysis": {}, "search": {}, "history": [], "answer": {},
             "verification": {}, "feedback": "", "final": {}, "photo_ocr": "", "open_tickets": [],
             "ticket_draft": {}, "approval": {}, "ticket_result": {}, "mcp_calls": 0,
             "history_for": None, "open_for": None,
             "llm_calls": 0, "tool_calls": 0, "retrieval_round": 0, "analysis_mode": "",
             "regenerations": 0, "clarifications": 0, "started_at": time.perf_counter(), "events": []}
    return _run(graph, state, thread_id)


def approve(graph, thread_id: str, title: str | None = None, description: str | None = None) -> dict:
    """Action HUMAINE « Approuver » (interface / notebook) : émet le jeton d'approbation pour le contenu EXACT
    affiché (éventuellement modifié par l'humain), puis reprend le graphe."""
    import mcp_security as sec
    st = graph.get_state({"configurable": {"thread_id": thread_id}}).values
    d = st["ticket_draft"]
    title, description = title if title is not None else d["title"], description if description is not None else d["description"]
    token = sec.issue_approval_token(st["user_id"], d["equipment_id"], title, description)
    return resume(graph, {"decision": "approve", "title": title, "description": description,
                          "approval_token": token}, thread_id)


def reject(graph, thread_id: str, reason: str = "rejeté par l'utilisateur") -> dict:
    return resume(graph, {"decision": "reject", "reason": reason}, thread_id)


def resume(graph, reply, thread_id: str = "demo") -> dict:
    """Reprend la conversation après une clarification (Command(resume=…))."""
    from langgraph.types import Command
    return _run(graph, Command(resume=reply), thread_id)


def _run(graph, payload, thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
    out = graph.invoke(payload, config)
    st = graph.get_state(config).values
    result = {"events": st.get("events", []), "state": st}
    if out.get("__interrupt__"):
        result["interrupt"] = out["__interrupt__"][0].value
    else:
        result["final"] = st.get("final")
    return result
