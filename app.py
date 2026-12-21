"""MaintiDoc — application Streamlit (tickets 3-6 : agent LangGraph, serveur MCP, sécurité, évaluation).

Lancer depuis ce dossier :   uv run streamlit run app.py
Interface « agentique » (ui_theme.py) : pipeline de l'agent animé EN DIRECT pendant le traitement, réponses en cartes,
preuves, vérification et trace dans des onglets. Les modèles se chargent en arrière-plan dès l'ouverture de la page.
⚠ Qdrant local : un seul programme à la fois -> fermer le notebook avant.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from functools import partial
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

import maintidoc_agent as A
import maintidoc_rag as M
import maintidoc_search as S
import maintidoc_security as SEC
import ui_theme as UI

st.set_page_config(page_title="MaintiDoc · Assistant SAN", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="expanded")
UI.inject_css()


# ------------------------------------------------------- chargement des modèles EN ARRIÈRE-PLAN ----
@st.cache_resource
def agent_loader() -> dict:
    """Démarre le chargement (BGE-M3, CLIP, reranker, OCR, Qdrant, serveur MCP) DÈS l'ouverture de la page, dans un
    thread : il se fait pendant la saisie du login. Puis préchauffe le modèle Ollama pour la première question."""
    box = {"res": None, "graph": None, "error": None, "ready": threading.Event(), "warm_s": None}

    def run():
        try:
            res = A.load_resources()
            box["graph"], box["res"] = A.build_graph(res), res
        except BaseException as exc:          # ex. Qdrant déjà ouvert par le notebook
            box["error"] = exc
        finally:
            box["ready"].set()
        if box["res"] is not None:
            box["warm_s"] = A.warm_up(box["res"])

    threading.Thread(target=run, daemon=True, name="maintidoc-loader").start()
    return box


loader = agent_loader()

# ------------------------------------------------------------------------------ connexion ----
if not SEC.list_users():
    st.error("Aucun compte. Dans PowerShell : `uv run python maintidoc_admin.py init`")
    st.stop()


def current_principal():
    tok = st.session_state.get("session_token")
    if not tok:
        return None
    try:
        return SEC.principal_from_token(tok)
    except Exception:
        st.session_state.pop("session_token", None)
        return None


principal = current_principal()
if principal is None:
    st.markdown("<style>[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl']{display:none}</style>",
                unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.25, 1])
    with mid:
        UI.login_brand(loading=not loader["ready"].is_set())
        with st.form("login"):
            uid = st.text_input("Identifiant", placeholder="ex. technicien")
            pw = st.text_input("Mot de passe", type="password")
            ok = st.form_submit_button("Se connecter", type="primary", width="stretch")
        if ok:
            try:
                st.session_state.session_token = SEC.login(uid.strip(), pw).token
                st.session_state.turns, st.session_state.pending = [], None
                st.rerun()
            except SEC.AuthError as exc:
                st.error(str(exc))
        st.markdown('<div class="small" style="text-align:center;margin-top:.8rem">Comptes de démonstration : '
                    'technicien · technicien.pompes · responsable · invite · qa.securite</div>', unsafe_allow_html=True)
    st.stop()

if not loader["ready"].is_set():
    with st.spinner("Fin du chargement des modèles (lancé à l'ouverture de la page)…"):
        loader["ready"].wait()
if loader["error"] is not None:
    exc = loader["error"]
    st.error("Chargement impossible. Si Qdrant est déjà ouvert par un autre programme (le notebook ?), fermez son "
             f"noyau puis cliquez sur Réessayer.\n\nDétail : {type(exc).__name__}: {exc}")
    if st.button("Réessayer"):
        agent_loader.clear()
        st.rerun()
    st.stop()
res, graph = loader["res"], loader["graph"]
_rr = S.RERANKER_MODEL
reranker_label = f"adapté ({Path(_rr).name})" if Path(_rr).exists() else _rr.split("/")[-1].replace("mmarco-", "")

# ------------------------------------------------------------------------------- sidebar ------
with st.sidebar:
    UI.user_card(principal)
    if st.button("Se déconnecter", width="stretch"):
        SEC.log_event("logout", principal.user_id)
        for k in ("session_token", "turns", "pending"):
            st.session_state.pop(k, None)
        st.rerun()
    st.markdown("")
    with st.expander("⚙️ Réglages de l'agent", expanded=False):
        S.MIN_RERANK_SCORE = st.number_input("Seuil d'abstention (reranker)", 0.0, 1.0, S.MIN_RERANK_SCORE, 0.01)
        scope_all = st.toggle("Chercher dans tous les documents autorisés", value=True)
        UI.sys_rows([("Analyse rapide", "activée" if A.FAST_ANALYSIS else "désactivée"),
                     ("Images envoyées", f"{A.IMAGE_SIDE} px"), ("Preuves", f"≤ {S.EVIDENCE_CHARS} car."),
                     ("Modèle gardé", A.KEEP_ALIVE), ("Budget modèle", f"{A.MAX_LLM_CALLS} appels"),
                     ("Budget outils", f"{A.MAX_TOOL_CALLS} appels"), ("Durée max", f"{A.MAX_SECONDS} s"),
                     ("Clarifications", f"≤ {A.MAX_CLARIFICATIONS}")])
    with st.expander("🗂️ Service de maintenance (MCP)"):
        if res.mcp is None:
            st.warning("Serveur MCP non démarré : historique lu dans le manuel.")
        else:
            st.caption(f"Outils : {', '.join(res.mcp.tools)}")
            tok = principal.token
            if st.button("Tickets ouverts SAN-LAB-2000", width="stretch"):
                out = res.mcp.call("get_open_tickets", equipment_id="SAN-LAB-2000", user_token=tok)
                if "error" in out:
                    st.error(f"{out['error']} — {out.get('detail', '')}")
                else:
                    st.dataframe(pd.DataFrame(out["open_tickets"]), hide_index=True)
            if principal.can("audit:read") and st.button("Journal d'audit MCP", width="stretch"):
                out = res.mcp.call("get_audit_log", user_token=tok, limit=15)
                if "error" in out:
                    st.error(f"{out['error']} — {out.get('detail', '')}")
                else:
                    st.dataframe(pd.DataFrame(out["audit"]), hide_index=True)
    if principal.can("security_log:read"):
        with st.expander("🛡️ Événements de sécurité"):
            ev = SEC.read_events(100)
            if ev:
                st.dataframe(pd.DataFrame(ev[::-1]).astype(object).where(lambda d: d.notna(), "").astype(str), hide_index=True)
            st.caption("Utilisateurs pseudonymisés, aucun contenu brut (CDC §9).")
            st.dataframe(pd.DataFrame(SEC.security_check()), hide_index=True)
    if principal.can("audit:read"):
        with st.expander("📊 Évaluation (ticket 6)"):
            eval_dir = M.PROJECT_DIR / "eval"
            for title, fname in [("Recherche (Recall@5, nDCG@5, MRR@10)", "synthese_recherche.csv"),
                                 ("Agent complet (CDC §10)", "synthese_agent.csv"),
                                 ("Analyse des erreurs", "synthese_erreurs.csv")]:
                f = eval_dir / fname
                if f.exists():
                    st.markdown(f"**{title}**")
                    st.dataframe(pd.read_csv(f).astype(object).where(lambda d: d.notna(), "").astype(str), hide_index=True)
            if not (eval_dir / "synthese_recherche.csv").exists():
                st.caption("Exécutez le notebook 07_evaluation_finetuning.ipynb pour produire les résultats.")
    with st.expander("📄 Ajouter / mettre à jour un manuel PDF"):
        if not principal.can("corpus:ingest"):
            st.caption("Réservé aux responsables (permission corpus:ingest).")
        else:
            ingest_groups = st.multiselect("Groupes autorisés à lire ce document", sorted(set(principal.doc_groups)),
                                           default=principal.doc_groups[:1])
            up = st.file_uploader("PDF", type=["pdf"], label_visibility="collapsed")
            if up is not None and st.button("Indexer ce PDF", width="stretch"):
                with st.spinner("Extraction, OCR et synchronisation Qdrant…"):
                    data, doc_id = up.getvalue(), Path(up.name).stem[:40]
                    out = M.PROJECT_DIR / f"maintidoc_{hashlib.sha256(data).hexdigest()[:12]}"
                    ex_new = M.extract_pdf(data, doc_id, out, access_groups=ingest_groups or principal.doc_groups[:1])
                    try:
                        res.store.sync_document(ex_new, res.embed_model, None, progress=lambda m: None)
                    except ValueError:
                        res.store.sync_document(ex_new, res.embed_model, M.load_clip(), progress=lambda m: None)
                    rep = res.index.sync(S.build_elements(ex_new, data, res.ocr), res.embed_model, progress=lambda m: None)
                SEC.log_event("document_ingested", principal.user_id, groups=ingest_groups, count=rep.get("ajoutés"))
                st.success(f"{doc_id} indexé : {rep}")
    st.markdown('<div class="small" style="margin-top:1rem">Prototype didactique · comptes locaux (scrypt) · RBAC · '
                'MCP de démonstration · tickets après approbation humaine.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------ en-tête ------
UI.hero(res.model_name, res.store.mode, res.mcp is not None, reranker_label, loader["warm_s"])

# --------------------------------------------------------------------------- conversation ------
st.session_state.setdefault("turns", [])        # historique affiché
st.session_state.setdefault("pending", None)    # conversation interrompue (clarification / approbation)


def run_live(tid: str, call, resume: bool = False) -> dict:
    """Exécute l'agent dans un fil séparé et anime le pipeline EN DIRECT en lisant l'état LangGraph (checkpoint)
    après chaque nœud terminé. Le fil n'appelle jamais Streamlit."""
    box, base = {}, 0
    if resume:                                # reprise : n'animer que les nouvelles étapes
        base = len(graph.get_state({"configurable": {"thread_id": tid}}).values.get("events", []) or [])

    def target():
        try:
            box["result"] = call()
        except BaseException as exc:
            box["error"] = exc

    worker = threading.Thread(target=target, daemon=True, name="maintidoc-agent")
    worker.start()
    ph, t0 = st.empty(), time.perf_counter()
    while worker.is_alive():
        try:
            values = graph.get_state({"configurable": {"thread_id": tid}}).values
        except Exception:
            values = {}
        events, a = values.get("events", []) or [], values.get("analysis") or {}
        hist = (bool(a.get("needs_history") or a.get("wants_ticket")) and res.mcp is not None) if a else None
        UI.pipeline(events[base:] if base else events, live=True, elapsed=time.perf_counter() - t0, target=ph,
                    needs_history=hist)
        worker.join(0.45)
    ph.empty()
    if "error" in box:
        raise box["error"]
    return box["result"]


def run_and_store(result: dict, thread_id: str, question: str):
    if "interrupt" in result:
        it = result["interrupt"]
        st.session_state.pending = {"thread_id": thread_id, "question": question, "type": it["type"],
                                    "ask": it.get("question"), "draft": it.get("draft"),
                                    "open_tickets": it.get("open_tickets", []), "events": result["events"]}
    else:
        st.session_state.pending = None
        st.session_state.turns.append({"question": question, "result": result, "at": datetime.now().strftime("%H:%M")})


pending = st.session_state.pending
if pending and pending.get("type") == "approval":
    d = pending["draft"]
    with st.container(border=True):
        UI.panel_title("Approbation requise — rien n'est créé sans votre accord", "ticket", "var(--amber)")
        st.markdown(f"MaintiDoc propose un ticket pour **{d['equipment_id']}** (demande : « {pending['question']} »).")
        if d.get("duplicate_of"):
            st.warning(f"Doublon possible : **{d['duplicate_of']}** est déjà ouvert pour cet actif. "
                       "Vérifiez s'il faut plutôt le compléter avant d'approuver.")
        st.caption(f"Justification : {d.get('justification') or '—'}")
        if pending["open_tickets"]:
            st.markdown("**Tickets déjà ouverts (MCP)** — vérifiez qu'il ne s'agit pas d'un doublon :")
            st.dataframe(pd.DataFrame(pending["open_tickets"]), hide_index=True)
        k = st.session_state.setdefault("approval_n", 0)
        title = st.text_input("Titre (modifiable)", d["title"], key=f"t_{k}")
        description = st.text_area("Description (modifiable)", d["description"], height=180, key=f"d_{k}")
        if title != d["title"] or description != d["description"]:
            st.info("Contenu modifié : votre approbation portera sur cette nouvelle version exacte.")
        c1, c2, _ = st.columns([2, 1, 3])
        if c1.button("✅ Approuver et créer le ticket", type="primary", width="stretch"):
            st.session_state.approval_n += 1
            run_and_store(run_live(pending["thread_id"], partial(A.approve, graph, pending["thread_id"], title=title,
                                                                 description=description), resume=True),
                          pending["thread_id"], pending["question"])
            st.rerun()
        if c2.button("❌ Rejeter", width="stretch"):
            st.session_state.approval_n += 1
            run_and_store(A.reject(graph, pending["thread_id"], "rejeté dans l'interface"), pending["thread_id"],
                          pending["question"])
            st.rerun()
elif pending:
    n = sum(e["node"] == "ask_clarification" for e in pending["events"]) + 1
    UI.pipeline(pending["events"])
    with st.container(border=True):
        UI.panel_title(f"MaintiDoc demande une précision — tour {n}/{A.MAX_CLARIFICATIONS}", "alert", "var(--amber)")
        st.caption(f"Demande : « {pending['question']} »")
        st.markdown(f"**{pending['ask']}**")
        st.session_state.setdefault("reply_n", 0)
        reply = st.text_input("Votre réponse", key=f"clarif_reply_{st.session_state.reply_n}",
                              placeholder="ex. c'est sur la POMPE-A, code P-ALM-03…")
        c1, c2, _ = st.columns([1, 1.4, 3])
        if c1.button("Répondre", type="primary", width="stretch") and reply.strip():
            st.session_state.reply_n += 1
            run_and_store(run_live(pending["thread_id"], partial(A.resume, graph, reply, thread_id=pending["thread_id"]),
                                   resume=True), pending["thread_id"], pending["question"])
            st.rerun()
        if c2.button("Abandonner la demande", width="stretch"):
            st.session_state.pending = None
            st.rerun()
else:
    with st.form("ask", clear_on_submit=True):
        question = st.text_area("Votre question", placeholder="Ex. : Que signifie le code AL-01 ? · Le disque B03 a-t-il "
                                "un antécédent ? · Quelle figure montre le zoning ?", height=96)
        c1, c2 = st.columns([3, 1])
        photo = c1.file_uploader("Photo du panneau (facultative)", type=["png", "jpg", "jpeg"])
        c2.markdown("<div style='height:1.9rem'></div>", unsafe_allow_html=True)
        sent = c2.form_submit_button("Lancer l'agent  ➜", type="primary", width="stretch")
    if sent and question.strip():
        thread_id = str(uuid.uuid4())
        UI.user_message(question, datetime.now().strftime("%H:%M"), principal.name)
        result = run_live(thread_id, partial(A.start, graph, question, user_id=principal.user_id,
                                             photo=photo.getvalue() if photo else None, thread_id=thread_id,
                                             document_id=None if scope_all else "SAN-MAN-001",
                                             session_token=principal.token))
        run_and_store(result, thread_id, question)
        st.rerun()

if not st.session_state.turns and not pending:
    UI.empty_state()

for i, turn in enumerate(reversed(st.session_state.turns)):
    r, f = turn["result"], turn["result"]["final"]
    stt = r["state"]
    UI.user_message(turn["question"], turn["at"], principal.name)
    UI.answer_card(f)
    total = max([float(e.get("t_s") or 0) for e in r["events"]] or [0])
    tabs = st.tabs(["⚡ Parcours", "📚 Preuves", "✅ Vérification", "🧾 Trace"])
    with tabs[0]:
        UI.pipeline(r["events"])
        if f.get("run"):
            UI.kpis(f["run"], total)
    with tabs[1]:
        texts = stt.get("search", {}).get("texts", [])
        if not texts and not stt.get("history"):
            st.caption("Aucune preuve retenue.")
        for t in texts:
            UI.evidence(t)
        for im in stt.get("search", {}).get("images", []):
            st.image(im["image_path"], caption=f"{M.ref_of(im)} · {im['figure_id']}", width=420)
        if stt.get("history"):
            st.markdown("**Historique (MCP)**")
            st.dataframe(pd.DataFrame(stt["history"]), hide_index=True)
    with tabs[2]:
        v = stt.get("verification") or {}
        if v.get("sentences"):
            st.dataframe(pd.DataFrame(v["sentences"]), hide_index=True, width="stretch")
        if v.get("problems"):
            for p in v["problems"]:
                st.warning(p)
        else:
            st.success("Aucun problème détecté par la vérification automatique.")
    with tabs[3]:
        trace = {"created_at": datetime.now(timezone.utc).isoformat(), "question": turn["question"],
                 "user_id": stt.get("user_id"), "groups": stt.get("groups"), "analysis": stt.get("analysis"),
                 "events": r["events"], "final": f, "semantic_grounding_validated": False}
        st.dataframe(pd.DataFrame(r["events"]).astype(str), hide_index=True, width="stretch")
        st.download_button("Télécharger la trace JSON", json.dumps(trace, ensure_ascii=False, indent=2, default=str),
                           f"trace_{turn['at'].replace(':', '')}.json", key=f"dl_{i}_{turn['at']}")

if st.session_state.turns:
    st.markdown("")
    if st.button("Effacer la conversation"):
        st.session_state.turns = []
        st.rerun()
