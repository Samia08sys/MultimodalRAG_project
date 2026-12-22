"""MaintiDoc Astro — interface Gradio (remplace Streamlit).

Onglets : Assistant (conversation, photo, sources, images, chemin de l'orchestrateur, approbation humaine),
Demandes (suivi ; décision du formateur, règle des quatre yeux), Administration (comptes, sécurité, audit, index,
évaluation). L'identité est gardée dans un gr.State PAR SESSION ; chaque action revérifie le jeton.
Les images sont renvoyées comme objets image (copiées dans le cache Gradio sous un nom aléatoire) : aucun dossier
du corpus n'est exposé par URL, donc une image de corrigé n'est jamais accessible hors du contrôle d'accès.
"""
from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
import pandas as pd

import astro_security as S

TITLE = "MaintiDoc Astro"
CSS = """
.role-badge {font-weight:600; padding:4px 10px; border-radius:12px; background:#1f2a44; color:#e8ecf5}
.trace {font-family: ui-monospace, monospace; font-size: 12px}
footer {display:none !important}
"""
ROLE_INFO = {
    "apprenant": "Apprenant — cours, exercices, missions ; peut soumettre des demandes ; ne voit pas les corrigés.",
    "formateur": "Formateur expert — tous les documents, corrigés compris ; décide des demandes (jamais des siennes).",
    "admin": "Administrateur plateforme — comptes, sécurité, audit, index, évaluation ; ne voit pas les corrigés "
             "et ne décide pas des demandes.",
}
EXEMPLES = ["Comment mesure-t-on la distance de M100 avec les Céphéides ?",
            "What is the size of Webb's primary mirror?",
            "Montre-moi une image de la nébuleuse de l'Œil de Chat",
            "Donne-moi la fiche de SN 1987A",
            "Je souhaite accéder au corrigé de l'exercice sur la supernova 1987A",
            "Quel est le statut de mes demandes ?"]


def _fmt_sources(res: dict) -> str:
    ev = res.get("evidence") or []
    if not ev and not res.get("images"):
        return "_Aucune source._"
    lines = []
    for e in ev:
        lines.append(f"**[{e['ref']}]** {e.get('titre', e['document_id'])} — p. {e['page']} · {e['modality']} · "
                     f"{e.get('langue', '')} · pertinence {e.get('rerank_score', 0):.2f}  \n"
                     f"<small>{(e.get('excerpt') or '')[:260].replace(chr(10), ' ')}…</small>  \n"
                     f"<small>Droits : {e.get('droits', '')}</small>")
    for im in res.get("images") or []:
        if not ev:
            lines.append(f"**[{im['ref']}]** {im['document_id']} — p. {im['page']} · image")
    ver = res.get("verification") or {}
    if ver.get("phrases"):
        lines.append(f"\n**Vérification** : {ver['taux_soutien']:.0%} des phrases soutenues par les sources citées.")
    return "\n\n".join(lines)


def _fmt_trace(res: dict) -> str:
    t = res.get("trace") or []
    meta = f"intention : **{res.get('intention') or '—'}** ({res.get('route') or '—'}) · langue : {res.get('langue')} · " \
           f"statut : {res.get('statut')} · {res.get('latence_s', 0)} s"
    return meta + "\n\n" + "\n".join(f"{i + 1}. `{s}`" for i, s in enumerate(t))


def _gallery(res: dict):
    from PIL import Image
    out = []
    for im in res.get("images") or []:
        p = im.get("image_path")
        if p and os.path.exists(p):
            out.append((Image.open(p).convert("RGB"), f"[{im['ref']}] {im['document_id']} p.{im['page']}"))
    return out


def build_ui(assistant, mcp, search=None, eval_csv: str | Path | None = None):
    def check(principal):
        if principal is None:
            raise gr.Error("Connectez-vous d'abord.")
        try:
            return S.principal_from_token(principal.token)
        except S.AuthError as exc:
            raise gr.Error(f"Session expirée ou invalide : {exc}")

    # ---------------------------------------------------------------- connexion
    def do_login(uid, pwd):
        try:
            p = S.login(uid, pwd)
        except S.AuthError as exc:
            return (None, gr.update(value=f"❌ {exc}"), gr.update(visible=True), gr.update(visible=False), "",
                    gr.update(visible=False))
        badge = f"<span class='role-badge'>{p.name} · {p.role}</span> &nbsp; {ROLE_INFO[p.role]}"
        return (p, gr.update(value=""), gr.update(visible=False), gr.update(visible=True), badge,
                gr.update(visible=p.role == "admin"))

    def do_logout(principal):
        if principal:
            S.log_event("logout", principal.user_id)
        return None, gr.update(visible=True), gr.update(visible=False), [], "", None

    # ---------------------------------------------------------------- assistant
    def ask(principal, message, photo, history):
        p = check(principal)
        message = (message or "").strip()
        if not message and not photo:
            raise gr.Error("Écrivez une question ou déposez une photo.")
        question = message or "Retrouve des images du corpus qui ressemblent à cette photo."
        res = assistant.ask(p, question, photo_path=photo)
        history = (history or []) + [{"role": "user", "content": question + (" 📷" if photo else "")}]
        pending = res.get("en_attente")
        if pending:
            d = pending["brouillon"]
            history.append({"role": "assistant", "content": f"J'ai préparé une demande « {d['libelle']} ». "
                            "Vérifiez-la à droite puis **Confirmez** ou **Annulez** : rien n'est envoyé sans vous."})
            return (history, "", None, _fmt_sources(res), _gallery(res), _fmt_trace(res), res,
                    gr.update(visible=True), f"**{d['libelle']}** · auteur : {d['auteur']}", d["objet"], d["description"])
        history.append({"role": "assistant", "content": res.get("reponse") or ""})
        return (history, "", None, _fmt_sources(res), _gallery(res), _fmt_trace(res), res,
                gr.update(visible=False), "", "", "")

    def decide(principal, last, objet, description, approve, history):
        p = check(principal)
        if not last or not last.get("en_attente"):
            raise gr.Error("Aucune demande en attente de confirmation.")
        draft = {**last["en_attente"]["brouillon"], "objet": (objet or "").strip()[:120],
                 "description": (description or "").strip()[:2000]}
        if approve and not draft["objet"]:
            raise gr.Error("L'objet de la demande est obligatoire.")
        res = assistant.resume(p, last["thread_id"], approve, draft if approve else None)
        history = (history or []) + [{"role": "assistant", "content": res.get("reponse") or ""}]
        return history, _fmt_trace(res), None, gr.update(visible=False)

    # ---------------------------------------------------------------- demandes
    def load_requests(principal):
        p = check(principal)
        out = mcp.call("lister_demandes", user_token=p.token)
        if out.get("error"):
            raise gr.Error(out["error"])
        df = pd.DataFrame(out["demandes"])
        can = p.can("demande:decide")
        return df, gr.update(visible=can), gr.update(choices=[d["demande_id"] for d in out["demandes"]
                                                              if d["statut"] == "en_attente" and d["cree_par"] != p.user_id])

    def decide_request(principal, did, decision, motif):
        p = check(principal)
        if not did:
            raise gr.Error("Choisissez une demande.")
        out = mcp.call("decider_demande", demande_id=did, decision=decision, motif=motif or "", user_token=p.token)
        msg = f"❌ {out['error']} : {out.get('detail', '')}" if out.get("error") else f"✅ {did} → {out['statut']}"
        df, vis, choices = load_requests(principal)
        return msg, df, choices

    # ---------------------------------------------------------------- administration
    def admin_view(principal):
        p = check(principal)
        if not p.can("audit:read"):
            raise gr.Error("Réservé à l'administrateur.")
        users = pd.DataFrame(S.list_users())
        sec = pd.DataFrame(S.security_check())
        aud = mcp.call("journal_audit", limite=50, user_token=p.token)
        aud = pd.DataFrame(aud.get("audit", []))
        events = pd.DataFrame(S.read_events(100)).iloc[::-1] if S.read_events(1) else pd.DataFrame()
        stats = pd.DataFrame(search.index.stats()).fillna(0) if search is not None else pd.DataFrame()
        ev = pd.read_csv(eval_csv) if eval_csv and Path(eval_csv).is_file() else pd.DataFrame()
        return users, sec, aud, events, stats, ev

    def admin_unlock(principal, uid):
        p = check(principal)
        if not p.can("users:manage"):
            raise gr.Error("Réservé à l'administrateur.")
        S.unlock(uid)
        return f"Compte {uid} déverrouillé."

    # ---------------------------------------------------------------- mise en page
    with gr.Blocks(title=TITLE) as demo:
        principal = gr.State(None)
        last = gr.State(None)
        gr.Markdown(f"# 🔭 {TITLE}\nAssistant multimodal d'astronomie — orchestrateur et sous-agents (LangGraph), "
                    "serveur MCP, sources citées, réponse dans la langue de la question (FR/EN).")
        with gr.Group(visible=True) as login_box:
            with gr.Row():
                uid = gr.Textbox(label="Identifiant", placeholder="apprenant, formateur ou admin", scale=2)
                pwd = gr.Textbox(label="Mot de passe", type="password", scale=2)
                btn_login = gr.Button("Se connecter", variant="primary", scale=1)
            login_msg = gr.Markdown()
        with gr.Column(visible=False) as app_box:
            with gr.Row():
                badge = gr.HTML()
                btn_logout = gr.Button("Se déconnecter", size="sm", scale=0)
            with gr.Tabs():
                with gr.Tab("Assistant"):
                    with gr.Row():
                        with gr.Column(scale=3):
                            chat = gr.Chatbot(height=480, label="Conversation", buttons=["copy"])
                            with gr.Row():
                                msg = gr.Textbox(placeholder="Posez votre question (français ou anglais)…",
                                                 show_label=False, scale=5)
                                send = gr.Button("Envoyer", variant="primary", scale=1)
                            photo = gr.Image(type="filepath", label="Photo (facultatif) : retrouver une image du corpus",
                                             height=150, sources=["upload", "webcam", "clipboard"])
                            gr.Examples(EXEMPLES, inputs=msg)
                        with gr.Column(scale=2):
                            with gr.Group(visible=False) as approval_box:
                                gr.Markdown("### ✋ Approbation humaine requise")
                                draft_head = gr.Markdown()
                                draft_obj = gr.Textbox(label="Objet (modifiable)")
                                draft_desc = gr.Textbox(label="Description (modifiable)", lines=3)
                                with gr.Row():
                                    ok_btn = gr.Button("Confirmer et envoyer", variant="primary")
                                    no_btn = gr.Button("Annuler", variant="stop")
                            gallery = gr.Gallery(label="Images", height=230, columns=3)
                            with gr.Accordion("Sources citées", open=True):
                                sources = gr.Markdown()
                            with gr.Accordion("Chemin de l'orchestrateur (sous-agents)", open=False):
                                trace = gr.Markdown(elem_classes=["trace"])
                with gr.Tab("Demandes"):
                    refresh = gr.Button("Actualiser")
                    req_table = gr.Dataframe(interactive=False, wrap=True)
                    with gr.Group(visible=False) as decide_box:
                        gr.Markdown("### Décision du formateur (règle des quatre yeux : pas sur vos propres demandes)")
                        with gr.Row():
                            did = gr.Dropdown(label="Demande en attente", choices=[])
                            decision = gr.Radio(["approuvee", "refusee"], value="approuvee", label="Décision")
                        motif = gr.Textbox(label="Motif (obligatoire)")
                        dec_btn = gr.Button("Enregistrer la décision", variant="primary")
                        dec_msg = gr.Markdown()
                with gr.Tab("Administration", visible=False) as admin_tab:
                    adm_btn = gr.Button("Actualiser")
                    with gr.Accordion("Comptes", open=True):
                        users_df = gr.Dataframe(interactive=False)
                        with gr.Row():
                            unlock_id = gr.Textbox(label="Déverrouiller le compte", scale=3)
                            unlock_btn = gr.Button("Déverrouiller", scale=1)
                        unlock_msg = gr.Markdown()
                    with gr.Accordion("Contrôles de sécurité", open=True):
                        sec_df = gr.Dataframe(interactive=False)
                    with gr.Accordion("Journal d'audit du serveur MCP", open=False):
                        audit_df = gr.Dataframe(interactive=False, wrap=True)
                    with gr.Accordion("Événements de sécurité (pseudonymisés)", open=False):
                        events_df = gr.Dataframe(interactive=False, wrap=True)
                    with gr.Accordion("Index (par document, groupe, langue)", open=False):
                        stats_df = gr.Dataframe(interactive=False)
                    with gr.Accordion("Dernière évaluation", open=False):
                        eval_df = gr.Dataframe(interactive=False, wrap=True)

        btn_login.click(do_login, [uid, pwd], [principal, login_msg, login_box, app_box, badge, admin_tab])
        pwd.submit(do_login, [uid, pwd], [principal, login_msg, login_box, app_box, badge, admin_tab])
        btn_logout.click(do_logout, [principal], [principal, login_box, app_box, chat, badge, last])
        outs = [chat, msg, photo, sources, gallery, trace, last, approval_box, draft_head, draft_obj, draft_desc]
        send.click(ask, [principal, msg, photo, chat], outs)
        msg.submit(ask, [principal, msg, photo, chat], outs)
        ok_btn.click(lambda p, l, o, d, h: decide(p, l, o, d, True, h), [principal, last, draft_obj, draft_desc, chat],
                     [chat, trace, last, approval_box])
        no_btn.click(lambda p, l, o, d, h: decide(p, l, o, d, False, h), [principal, last, draft_obj, draft_desc, chat],
                     [chat, trace, last, approval_box])
        refresh.click(load_requests, [principal], [req_table, decide_box, did])
        dec_btn.click(decide_request, [principal, did, decision, motif], [dec_msg, req_table, did])
        adm_btn.click(admin_view, [principal], [users_df, sec_df, audit_df, events_df, stats_df, eval_df])
        unlock_btn.click(admin_unlock, [principal, unlock_id], [unlock_msg])
    return demo


def launch(assistant, mcp, search=None, share: bool = True, port: int = 7860, eval_csv=None):
    demo = build_ui(assistant, mcp, search, eval_csv)
    demo.queue(default_concurrency_limit=2)
    return demo.launch(share=share, server_port=port, css=CSS, theme=gr.themes.Soft(), show_error=True,
                       prevent_thread_lock=True, max_file_size="8mb")
