"""MaintiDoc — thème et composants visuels de l'interface Streamlit (thème « agentique »).

* CSS global : fond sombre animé (aurore + grille), cartes en verre dépoli, typographie Inter / JetBrains Mono,
  boutons, champs, onglets, alertes ; animations désactivées si l'utilisateur préfère moins de mouvement.
* Composants HTML : page de connexion, en-tête, carte utilisateur, PIPELINE DE L'AGENT (animé en direct pendant le
  traitement), carte de réponse, indicateurs, cartes de preuves, panneaux de clarification et d'approbation.
* SÉCURITÉ : tout texte dynamique (question, réponse, extraits, noms…) est échappé avec html.escape avant affichage
  (aucune injection HTML possible depuis un document, une réponse du modèle ou une saisie).
"""
from __future__ import annotations

import html
import re

import streamlit as st

# ------------------------------------------------------------------------------------ icônes ----
_ICONS = {
    "lock": '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
    "spark": '<path d="M12 3l1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2z"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
    "db": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/>'
          '<path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    "pen": '<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "send": '<path d="m22 2-7 20-4-9-9-4z"/><path d="M22 2 11 13"/>',
    "ticket": '<path d="M3 7a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v3a2 2 0 0 0 0 4v3a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-3a2 2 0 0 0 0-4z"/>'
              '<path d="M13 5v2M13 17v2M13 11v2"/>',
    "doc": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
    "bot": '<rect x="4" y="8" width="16" height="12" rx="3"/><path d="M12 4v4M9 14h.01M15 14h.01"/>',
    "alert": '<path d="M12 9v4M12 17h.01"/><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-5-5L5 21"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
}


def icon(name: str, size: int = 18, cls: str = "") -> str:
    return (f'<svg class="ic {cls}" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{_ICONS[name]}</svg>')


def esc(x) -> str:
    """Échappe un texte dynamique et conserve les retours à la ligne (en <br>)."""
    return html.escape(str(x if x is not None else "")).replace("\n", "<br>")


def _render(markup: str, target=None) -> None:
    """Rend du HTML compact (une seule ligne : pas de bloc de code Markdown, pas de ligne vide qui couperait le bloc)."""
    one_line = re.sub(r"\n\s*", " ", markup).strip()
    (target or st).markdown(one_line, unsafe_allow_html=True)


# --------------------------------------------------------------------------------------- CSS ----
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
:root{
  --bg:#060A13; --bg2:#0B1220; --surface:rgba(15,23,42,.62); --surface2:rgba(30,41,59,.55);
  --border:rgba(148,163,184,.14); --border2:rgba(148,163,184,.26);
  --text:#E2E8F0; --muted:#94A3B8; --dim:#64748B;
  --cyan:#22D3EE; --violet:#8B5CF6; --blue:#3B82F6; --green:#34D399; --amber:#FBBF24; --red:#F87171;
  --grad:linear-gradient(135deg,#22D3EE 0%,#3B82F6 45%,#8B5CF6 100%);
  --radius:16px; --shadow:0 10px 40px -12px rgba(0,0,0,.6);
}
html,body,[class*="css"],.stApp{font-family:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;}
.stApp{background:var(--bg);color:var(--text);}
[data-testid="stAppViewContainer"]{background:
  radial-gradient(1200px 600px at 10% -10%,rgba(34,211,238,.10),transparent 60%),
  radial-gradient(900px 500px at 100% 0%,rgba(139,92,246,.12),transparent 55%),
  radial-gradient(800px 600px at 50% 120%,rgba(59,130,246,.08),transparent 60%),var(--bg);}
[data-testid="stAppViewContainer"]::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
  background-image:linear-gradient(rgba(148,163,184,.05) 1px,transparent 1px),linear-gradient(90deg,rgba(148,163,184,.05) 1px,transparent 1px);
  background-size:44px 44px;mask-image:radial-gradient(ellipse at 50% 0%,#000 30%,transparent 75%);
  -webkit-mask-image:radial-gradient(ellipse at 50% 0%,#000 30%,transparent 75%);}
[data-testid="stAppViewContainer"]::after{content:"";position:fixed;width:620px;height:620px;left:55%;top:-260px;
  pointer-events:none;z-index:0;border-radius:50%;filter:blur(90px);opacity:.22;
  background:conic-gradient(from 0deg,#22D3EE,#3B82F6,#8B5CF6,#22D3EE);animation:aurora 22s ease-in-out infinite alternate;}
@keyframes aurora{0%{transform:translate(0,0) rotate(0deg) scale(1)}50%{transform:translate(-220px,120px) rotate(140deg) scale(1.15)}
  100%{transform:translate(-460px,40px) rotate(280deg) scale(.95)}}
[data-testid="stHeader"]{background:transparent;}
.stAppDeployButton,[data-testid="stAppDeployButton"],#MainMenu,footer{display:none!important;visibility:hidden;}
.block-container{padding-top:1.6rem;max-width:1180px;position:relative;z-index:1;}
h1,h2,h3,h4{font-family:'Inter',sans-serif;letter-spacing:-.02em;color:var(--text);}
code,pre,.mono{font-family:'JetBrains Mono',ui-monospace,monospace!important;}

/* ---------- barre latérale ---------- */
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(11,18,32,.96),rgba(6,10,19,.98));
  border-right:1px solid var(--border);}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:var(--muted);}

/* ---------- boutons ---------- */
.stButton>button,[data-testid="stFormSubmitButton"]>button,[data-testid="stDownloadButton"]>button{
  border-radius:12px;border:1px solid var(--border2);background:var(--surface2);color:var(--text);
  font-weight:600;padding:.55rem 1.1rem;transition:all .2s ease;backdrop-filter:blur(8px);}
.stButton>button:hover,[data-testid="stFormSubmitButton"]>button:hover,[data-testid="stDownloadButton"]>button:hover{
  border-color:var(--cyan);color:#fff;transform:translateY(-1px);box-shadow:0 8px 24px -10px rgba(34,211,238,.55);}
button[kind="primary"],button[kind="primaryFormSubmit"],button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"]{background:var(--grad)!important;border:0!important;color:#04121A!important;
  font-weight:700!important;background-size:200% 200%!important;animation:shift 6s ease infinite;
  box-shadow:0 8px 28px -10px rgba(59,130,246,.75);}
button[kind="primary"] p,button[kind="primaryFormSubmit"] p,button[data-testid="stBaseButton-primary"] p,
button[data-testid="stBaseButton-primaryFormSubmit"] p{color:#04121A!important;font-weight:700;}
@keyframes shift{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}

/* ---------- champs, formulaires ---------- */
[data-testid="stForm"]{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);
  padding:1.3rem 1.4rem;backdrop-filter:blur(14px);box-shadow:var(--shadow);}
[data-baseweb="input"],[data-baseweb="textarea"],[data-baseweb="select"]>div,[data-testid="stNumberInputContainer"]{
  background:rgba(2,6,23,.55)!important;border-radius:12px!important;border-color:var(--border2)!important;}
[data-baseweb="input"]:focus-within,[data-baseweb="textarea"]:focus-within{border-color:var(--cyan)!important;
  box-shadow:0 0 0 3px rgba(34,211,238,.18)!important;}
textarea,input{color:var(--text)!important;}
[data-testid="stFileUploaderDropzone"]{background:rgba(2,6,23,.45);border:1px dashed var(--border2);border-radius:12px;}
[data-testid="stWidgetLabel"] p{color:var(--muted)!important;font-weight:500;font-size:.86rem;}

/* ---------- expanders, onglets, alertes ---------- */
[data-testid="stExpander"] details{background:var(--surface);border:1px solid var(--border);border-radius:14px;}
[data-testid="stExpander"] summary:hover{color:var(--cyan);}
[data-baseweb="tab-list"]{gap:.35rem;border-bottom:1px solid var(--border);}
[data-baseweb="tab"]{background:transparent!important;border-radius:10px 10px 0 0;color:var(--muted)!important;font-weight:600;}
[data-baseweb="tab"][aria-selected="true"]{color:var(--cyan)!important;}
[data-baseweb="tab-highlight"]{background:var(--grad)!important;height:2px!important;}
[data-testid="stAlert"]{border-radius:14px;border:1px solid var(--border);backdrop-filter:blur(10px);}
[data-testid="stDataFrame"]{border-radius:12px;overflow:hidden;border:1px solid var(--border);}
hr{border-color:var(--border)!important;}

/* ---------- composants MaintiDoc ---------- */
.md-card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:1.1rem 1.25rem;
  backdrop-filter:blur(14px);box-shadow:var(--shadow);animation:rise .45s cubic-bezier(.2,.8,.2,1) both;}
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
.ic{vertical-align:-3px;flex:none;}
.grad-text{background:var(--grad);-webkit-background-clip:text;background-clip:text;color:transparent;background-size:200% 200%;
  animation:shift 8s ease infinite;}

/* orbe (logo animé) */
.orb{position:relative;width:46px;height:46px;flex:none;}
.orb::before{content:"";position:absolute;inset:0;border-radius:50%;background:conic-gradient(from 0deg,#22D3EE,#3B82F6,#8B5CF6,#22D3EE);
  animation:spin 6s linear infinite;filter:blur(.3px);}
.orb::after{content:"";position:absolute;inset:5px;border-radius:50%;background:radial-gradient(circle at 35% 30%,#1E293B,#020617 70%);}
.orb .core{position:absolute;inset:15px;border-radius:50%;background:var(--grad);z-index:1;animation:breathe 2.8s ease-in-out infinite;
  box-shadow:0 0 18px rgba(34,211,238,.8);}
.orb.lg{width:84px;height:84px;}.orb.lg::after{inset:8px}.orb.lg .core{inset:27px}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes breathe{0%,100%{transform:scale(.85);opacity:.85}50%{transform:scale(1.08);opacity:1}}

/* en-tête */
.md-hero{display:flex;align-items:center;gap:1rem;margin:.2rem 0 1.1rem;}
.md-hero h1{font-size:1.9rem;font-weight:800;margin:0;line-height:1.1;}
.md-hero .sub{color:var(--muted);font-size:.92rem;margin-top:.25rem;}
.chips{display:flex;flex-wrap:wrap;gap:.45rem;margin-top:.55rem;}
.chip{display:inline-flex;align-items:center;gap:.4rem;padding:.28rem .65rem;border-radius:999px;font-size:.76rem;font-weight:600;
  color:var(--muted);background:rgba(15,23,42,.7);border:1px solid var(--border);}
.chip b{color:var(--text);font-weight:600}
.dot{width:7px;height:7px;border-radius:50%;background:var(--green);box-shadow:0 0 0 0 rgba(52,211,153,.7);animation:ping 1.8s infinite;}
.dot.amber{background:var(--amber);box-shadow:0 0 0 0 rgba(251,191,36,.7)}
@keyframes ping{0%{box-shadow:0 0 0 0 rgba(52,211,153,.55)}70%{box-shadow:0 0 0 8px rgba(52,211,153,0)}100%{box-shadow:0 0 0 0 rgba(52,211,153,0)}}

/* connexion */
.login-brand{text-align:center;margin:3.2rem 0 1.4rem;animation:rise .6s ease both;}
.login-brand .orb{margin:0 auto 1rem;}
.login-brand h1{font-size:2.6rem;font-weight:800;margin:.2rem 0 .3rem;}
.login-brand p{color:var(--muted);margin:0 auto;max-width:520px;}
.feat{display:flex;justify-content:center;flex-wrap:wrap;gap:.5rem;margin-top:1rem;}
.loader-line{height:3px;border-radius:3px;background:rgba(148,163,184,.12);overflow:hidden;margin:.9rem 0 .3rem;}
.loader-line i{display:block;height:100%;width:40%;background:var(--grad);animation:slide 1.4s ease-in-out infinite;}
@keyframes slide{0%{transform:translateX(-100%)}100%{transform:translateX(260%)}}
.small{font-size:.8rem;color:var(--dim);}

/* carte utilisateur (barre latérale) */
.ucard{display:flex;gap:.8rem;align-items:center;padding:.9rem;border-radius:14px;background:var(--surface);border:1px solid var(--border);}
.avatar{width:42px;height:42px;border-radius:12px;display:grid;place-items:center;font-weight:800;color:#04121A;background:var(--grad);flex:none;}
.ucard .n{font-weight:700;color:var(--text);line-height:1.2}.ucard .i{font-size:.78rem;color:var(--dim)}
.pills{display:flex;flex-wrap:wrap;gap:.3rem;margin:.6rem 0 .2rem;}
.pill{font-size:.7rem;font-weight:600;padding:.15rem .5rem;border-radius:999px;border:1px solid var(--border2);color:var(--muted);}
.pill.role{color:var(--cyan);border-color:rgba(34,211,238,.35);background:rgba(34,211,238,.08);}
.sysrow{display:flex;justify-content:space-between;gap:.5rem;font-size:.78rem;padding:.32rem 0;border-bottom:1px dashed var(--border);}
.sysrow span:first-child{color:var(--dim)}.sysrow span:last-child{color:var(--text);text-align:right}

/* pipeline de l'agent */
.pipe{position:relative;overflow:hidden;}
.pipe-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:.9rem;}
.pipe-head .t{font-weight:700;display:flex;gap:.5rem;align-items:center}
.pipe-head .clock{font-family:'JetBrains Mono',monospace;font-size:.82rem;color:var(--muted);}
.steps{display:flex;align-items:flex-start;gap:0;}
.step{flex:1;display:flex;flex-direction:column;align-items:center;text-align:center;position:relative;min-width:0;}
.step .node{width:44px;height:44px;border-radius:14px;display:grid;place-items:center;position:relative;z-index:2;
  background:rgba(15,23,42,.9);border:1px solid var(--border2);color:var(--dim);transition:all .3s ease;}
.step .lbl{margin-top:.45rem;font-size:.74rem;font-weight:600;color:var(--dim);white-space:nowrap;}
.step .meta{font-size:.68rem;color:var(--dim);margin-top:.12rem;font-family:'JetBrains Mono',monospace;min-height:1em;
  max-width:108px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.step .cnt{position:absolute;top:-6px;right:calc(50% - 30px);z-index:3;font-size:.62rem;font-weight:800;padding:.05rem .32rem;
  border-radius:999px;background:var(--violet);color:#fff;}
.step::after{content:"";position:absolute;top:22px;left:calc(50% + 24px);right:calc(-50% + 24px);height:2px;
  background:rgba(148,163,184,.16);z-index:1;}
.step:last-child::after{display:none;}
.step.done .node{color:var(--green);border-color:rgba(52,211,153,.45);background:rgba(6,40,32,.6);}
.step.done .lbl{color:var(--text);}
.step.done::after{background:linear-gradient(90deg,rgba(52,211,153,.7),rgba(34,211,238,.7));}
.step.flow::after{background:linear-gradient(90deg,rgba(52,211,153,.2),#22D3EE,rgba(139,92,246,.2));background-size:200% 100%;
  animation:flow 1.1s linear infinite;}
@keyframes flow{0%{background-position:200% 0}100%{background-position:0 0}}
.step.active .node{color:#fff;border-color:transparent;background:#0B1220;}
.step.active .node::before{content:"";position:absolute;inset:-2px;border-radius:15px;padding:2px;background:conic-gradient(from 0deg,#22D3EE,#8B5CF6,#3B82F6,#22D3EE);
  -webkit-mask:linear-gradient(#000 0 0) content-box,linear-gradient(#000 0 0);-webkit-mask-composite:xor;mask-composite:exclude;
  animation:spin 1.6s linear infinite;}
.step.active .node::after{content:"";position:absolute;inset:-8px;border-radius:20px;box-shadow:0 0 24px rgba(34,211,238,.45);
  animation:breathe 1.6s ease-in-out infinite;}
.step.active .lbl{color:var(--cyan);}
.step.skipped .node{opacity:.35;border-style:dashed}.step.skipped .lbl{opacity:.5;text-decoration:line-through;}
.step.warn .node{color:var(--amber);border-color:rgba(251,191,36,.5);background:rgba(45,32,6,.5);}
.scan{position:absolute;left:0;right:0;top:0;height:2px;background:var(--grad);opacity:.9;animation:scan 2.4s ease-in-out infinite;}
@keyframes scan{0%{transform:translateX(-100%)}100%{transform:translateX(100%)}}
.thinking{display:inline-flex;gap:3px}.thinking i{width:5px;height:5px;border-radius:50%;background:var(--cyan);animation:bounce 1.2s infinite}
.thinking i:nth-child(2){animation-delay:.15s}.thinking i:nth-child(3){animation-delay:.3s}
@keyframes bounce{0%,80%,100%{transform:translateY(0);opacity:.4}40%{transform:translateY(-5px);opacity:1}}

/* messages */
.msg-user{display:flex;justify-content:flex-end;margin:1.4rem 0 .6rem;animation:rise .4s ease both;}
.msg-user .bubble{max-width:78%;background:linear-gradient(135deg,rgba(59,130,246,.22),rgba(139,92,246,.22));
  border:1px solid rgba(139,92,246,.35);padding:.75rem 1rem;border-radius:16px 16px 4px 16px;}
.msg-user .who{font-size:.72rem;color:var(--muted);margin-bottom:.25rem;display:flex;gap:.4rem;align-items:center;justify-content:flex-end}
.ans-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:.6rem;gap:.6rem;flex-wrap:wrap}
.ans-who{display:flex;gap:.55rem;align-items:center;font-weight:700}
.badge{display:inline-flex;align-items:center;gap:.35rem;font-size:.74rem;font-weight:700;padding:.25rem .65rem;border-radius:999px;}
.b-ok{color:var(--green);background:rgba(52,211,153,.1);border:1px solid rgba(52,211,153,.35)}
.b-ask{color:var(--amber);background:rgba(251,191,36,.1);border:1px solid rgba(251,191,36,.35)}
.b-no{color:var(--red);background:rgba(248,113,113,.1);border:1px solid rgba(248,113,113,.35)}
.b-lock{color:var(--muted);background:rgba(148,163,184,.1);border:1px solid var(--border2)}
.ans-body{font-size:1rem;line-height:1.65;color:var(--text);}
.cites{display:flex;flex-wrap:wrap;gap:.45rem;margin-top:.85rem}
.cite{display:inline-flex;align-items:center;gap:.4rem;font-size:.76rem;font-family:'JetBrains Mono',monospace;padding:.3rem .6rem;
  border-radius:10px;background:rgba(34,211,238,.07);border:1px solid rgba(34,211,238,.28);color:#A5F3FC;}
.note{margin-top:.7rem;padding:.6rem .8rem;border-radius:12px;font-size:.86rem;display:flex;gap:.5rem;align-items:flex-start}
.n-amber{background:rgba(251,191,36,.07);border:1px solid rgba(251,191,36,.25);color:#FDE68A}
.n-red{background:rgba(248,113,113,.08);border:1px solid rgba(248,113,113,.3);color:#FECACA}
.n-green{background:rgba(52,211,153,.08);border:1px solid rgba(52,211,153,.3);color:#A7F3D0}
.n-blue{background:rgba(59,130,246,.08);border:1px solid rgba(59,130,246,.3);color:#BFDBFE}
.kpis{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.55rem;margin:.9rem 0 .2rem}
.kpi{background:rgba(2,6,23,.45);border:1px solid var(--border);border-radius:12px;padding:.55rem .7rem}
.kpi .v{font-size:1.15rem;font-weight:800;color:var(--text)}.kpi .k{font-size:.7rem;color:var(--dim);text-transform:uppercase;letter-spacing:.04em}
.ev{background:rgba(2,6,23,.45);border:1px solid var(--border);border-radius:12px;padding:.75rem .9rem;margin-bottom:.6rem}
.ev-h{display:flex;justify-content:space-between;align-items:center;gap:.6rem;margin-bottom:.45rem;flex-wrap:wrap}
.ev-ref{font-family:'JetBrains Mono',monospace;font-size:.78rem;color:#A5F3FC}
.bar{width:110px;height:6px;border-radius:6px;background:rgba(148,163,184,.15);overflow:hidden;display:inline-block;vertical-align:middle}
.bar i{display:block;height:100%;background:var(--grad);border-radius:6px}
.ev-x{font-family:'JetBrains Mono',monospace;font-size:.76rem;color:var(--muted);line-height:1.55;max-height:170px;overflow:auto;}
.panel-title{display:flex;align-items:center;gap:.55rem;font-weight:700;font-size:1.05rem;margin-bottom:.35rem}
.empty{text-align:center;color:var(--dim);padding:2.2rem 1rem;border:1px dashed var(--border2);border-radius:16px;margin-top:1rem}
.empty .orb{margin:0 auto .8rem}
.ex-q{display:flex;flex-wrap:wrap;gap:.45rem;justify-content:center;margin-top:.8rem}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
@media (max-width:900px){.kpis{grid-template-columns:repeat(2,1fr)}.step .meta{display:none}.step .lbl{font-size:.64rem}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------------------- composants ----
def login_brand(loading: bool) -> None:
    feats = ["Recherche hybride + reranker", "Vision (schémas, photos)", "Citations vérifiées",
             "Historique MCP", "Validation humaine", "RBAC & journal"]
    _render(f"""
    <div class="login-brand">
      <div class="orb lg"><div class="core"></div></div>
      <h1><span class="grad-text">MaintiDoc</span></h1>
      <p>Assistant agentique de maintenance : il analyse, cherche, vérifie et cite ses sources —
         et ne crée rien sans votre approbation.</p>
      <div class="feat">{''.join(f'<span class="chip">{esc(f)}</span>' for f in feats)}</div>
    </div>""")
    if loading:
        _render('<div class="loader-line"><i></i></div><div class="small" style="text-align:center">'
                'Chargement des modèles en arrière-plan pendant la connexion…</div>')
    else:
        _render('<div class="small" style="text-align:center;margin-top:.6rem"><span class="dot" '
                'style="display:inline-block;margin-right:.4rem"></span>Modèles prêts</div>')


def hero(model: str, qdrant: str, mcp_ok: bool, reranker: str, warm_s) -> None:
    warm = (f'<span class="chip"><span class="dot"></span><b>Agent prêt</b>&nbsp;· préchauffé en {esc(warm_s)} s</span>'
            if warm_s is not None else '<span class="chip"><span class="dot amber"></span><b>Préchauffage du modèle…</b></span>')
    _render(f"""
    <div class="md-hero">
      <div class="orb"><div class="core"></div></div>
      <div>
        <h1><span class="grad-text">MaintiDoc</span>&nbsp;<span style="color:var(--muted);font-weight:600">· Assistant SAN</span></h1>
        <div class="sub">Agent LangGraph · recherche hybride Qdrant + reranker · vision · historique MCP ·
          réponses sourcées et vérifiées · tickets créés uniquement après votre approbation.</div>
        <div class="chips">{warm}
          <span class="chip">{icon('spark', 13)} Modèle <b>{esc(model)}</b></span>
          <span class="chip">{icon('db', 13)} Qdrant <b>{esc(qdrant)}</b></span>
          <span class="chip">{icon('search', 13)} Reranker <b>{esc(reranker)}</b></span>
          <span class="chip">{icon('ticket', 13)} MCP <b>{'connecté' if mcp_ok else 'hors ligne'}</b></span>
        </div>
      </div>
    </div>""")


def user_card(principal) -> None:
    initials = "".join(w[0] for w in (principal.name or principal.user_id).split()[:2]).upper()
    roles = "".join(f'<span class="pill role">{esc(r)}</span>' for r in principal.roles)
    groups = "".join(f'<span class="pill">{esc(g)}</span>' for g in principal.doc_groups) or '<span class="pill">aucun groupe</span>'
    _render(f"""
    <div class="ucard"><div class="avatar">{esc(initials)}</div>
      <div><div class="n">{esc(principal.name)}</div><div class="i">{esc(principal.user_id)}</div></div></div>
    <div class="pills">{roles}{groups}</div>""")


def sys_rows(rows: list[tuple[str, str]]) -> None:
    _render("".join(f'<div class="sysrow"><span>{esc(k)}</span><span>{esc(v)}</span></div>' for k, v in rows))


# --------------------------------------------------------------------- pipeline de l'agent ----
STEPS = [("check_access", "Accès", "lock"), ("analyze", "Analyse", "spark"), ("retrieve", "Recherche", "search"),
         ("history", "Historique", "db"), ("generate", "Génération", "pen"), ("verify", "Vérification", "shield"),
         ("finalize", "Réponse", "send")]
TICKET_NODES = ("prepare_ticket", "await_approval", "create_ticket")


def _step_meta(node: str, evs: list[dict]) -> str:
    if not evs:
        return ""
    e = evs[-1]
    if node == "analyze":
        src = str(e.get("source", ""))
        return "rapide" if "rapide" in src else ("modèle" if src == "llm" else src.split(" ")[0])
    if node == "retrieve" and e.get("best") is not None:
        try:
            return f"score {float(e['best']):.2f}"
        except (TypeError, ValueError):
            return ""
    if node == "history":
        return f"{len(e.get('tickets') or [])} ticket(s)"
    if node == "generate" and "sans modèle" in str(e.get("source", "")):
        return "sans modèle"
    if node == "generate" and e.get("vlm_s") is not None:
        return f"{e['vlm_s']} s"
    if node == "verify" and e.get("support") is not None:
        return f"soutien {float(e['support']):.0%}"
    if node == "finalize":
        return {"answered": "répondu", "needs_clarification": "précision", "insufficient_evidence": "abstention",
                "access_denied": "refusé", "quota_exceeded": "quota"}.get(e.get("status"), str(e.get("status", "")))[:14]
    return ""


def pipeline(events: list[dict], live: bool = False, elapsed: float | None = None, target=None,
             needs_history: bool | None = None) -> None:
    """Pipeline de l'agent. En direct : l'étape en cours tourne (anneau animé) et la liaison montre le flux de données."""
    by = {}
    for e in events:
        by.setdefault(e.get("node"), []).append(e)
    steps = list(STEPS)
    if any(n in by for n in TICKET_NODES):
        steps.insert(6, ("prepare_ticket", "Ticket", "ticket"))
        by.setdefault("prepare_ticket", []).extend(by.get("await_approval", []) + by.get("create_ticket", []))
    order = [s[0] for s in steps]
    done_idx = [order.index(n) for n in by if n in order]
    last = max(done_idx) if done_idx else -1
    finished = "finalize" in by
    active = None if (finished or not live) else min(last + 1, len(order) - 1)
    if active is not None and order[active] == "history" and needs_history is False:
        active += 1                       # l'analyse dit que l'historique n'est pas nécessaire : prochaine étape = génération
    # durées : différence entre événements successifs
    durations, prev = {}, 0.0
    for e in events:
        t = float(e.get("t_s") or 0)
        if e.get("node") == "ask_clarification":
            prev = 0.0
            continue
        durations[e.get("node")] = durations.get(e.get("node"), 0) + max(0.0, t - prev)
        prev = t
    cells = []
    for i, (node, label, ic) in enumerate(steps):
        evs = by.get(node, [])
        cls = "step"
        if evs:
            cls += " done"
            if node == "verify" and evs[-1].get("ok") is False and len(evs) == 1:
                cls += " warn"
        elif i == active:
            cls += " active"
        elif finished or (i < last):
            cls += " skipped"
        if live and evs and i == last:
            cls += " flow"
        cnt = f'<span class="cnt">×{len(evs)}</span>' if len(evs) > 1 and node != "prepare_ticket" else ""
        meta = _step_meta(node, evs) if evs else ("en cours" if i == active else "")
        dur = durations.get(node)
        if evs and dur and dur >= 1 and node not in ("check_access", "finalize") and not meta.endswith(" s") \
                and meta != "sans modèle":
            meta = f"{meta} · {dur:.0f} s" if meta else f"{dur:.0f} s"
        cells.append(f'<div class="{cls}"><div class="node">{icon(ic, 19)}</div>{cnt}'
                     f'<div class="lbl">{esc(label)}</div><div class="meta">{esc(meta)}</div></div>')
    extra = ""
    if "ask_clarification" in by:
        extra += f'<span class="chip">{icon("alert", 12)} clarification ×{len(by["ask_clarification"])}</span>'
    if "regenerate" in by:
        extra += f'<span class="chip">{icon("pen", 12)} régénération ×{len(by["regenerate"])}</span>'
    if live:
        head = (f'<div class="t">{icon("bot", 18)} L\'agent travaille <span class="thinking"><i></i><i></i><i></i></span></div>'
                f'<div class="clock">{icon("clock", 13)} {elapsed or 0:05.1f} s</div>')
    else:
        total = max([float(e.get("t_s") or 0) for e in events] or [0])
        head = (f'<div class="t">{icon("bot", 18)} Parcours de l\'agent {extra}</div>'
                f'<div class="clock">{icon("clock", 13)} {total:.1f} s</div>')
    _render(f'<div class="md-card pipe">{"<div class=scan></div>" if live else ""}<div class="pipe-head">{head}</div>'
            f'<div class="steps">{"".join(cells)}</div></div>', target)


# -------------------------------------------------------------------------------- messages ----
STATUS = {"answered": ("Réponse vérifiée", "b-ok", "shield"),
          "needs_clarification": ("Précision nécessaire", "b-ask", "alert"),
          "insufficient_evidence": ("Abstention", "b-no", "alert"),
          "access_denied": ("Accès refusé", "b-lock", "lock"),
          "quota_exceeded": ("Quota atteint", "b-lock", "clock")}


def user_message(question: str, at: str, name: str) -> None:
    _render(f'<div class="msg-user"><div class="bubble"><div class="who">{esc(name)} · {esc(at)} {icon("user", 12)}</div>'
            f'{esc(question)}</div></div>')


def answer_card(f: dict) -> None:
    label, cls, ic = STATUS.get(f.get("status"), (f.get("status"), "b-lock", "alert"))
    sup = (f.get("run") or {}).get("support_rate")
    if f.get("status") == "answered" and sup is not None and sup < 0.9:
        label, cls, ic = f"Réponse · soutien {sup:.0%}", "b-ask", "alert"     # vérification partielle : à relire
    if f.get("status") == "insufficient_evidence" and f.get("citations") and len(str(f.get("answer") or "")) > 80:
        # le modèle a décrit ce que montrent les sources mais ne peut pas conclure (ex. aucun code d'alarme identifié)
        label, cls, ic = "Réponse partielle", "b-ask", "alert"
    cites = "".join(
        f'<span class="cite">{icon("doc", 13)}{esc(c["document_id"])} · p{esc(c["page"])} · {esc(c["element_id"])}</span>'
        if c.get("document_id") else f'<span class="cite">{icon("db", 13)}historique · {esc(c.get("ticket"))}</span>'
        for c in f.get("citations", []))
    notes = ""
    if f.get("clarification_question"):
        notes += f'<div class="note n-blue">{icon("alert", 15)}<div><b>Question :</b> {esc(f["clarification_question"])}</div></div>'
    pa = f.get("proposed_action")
    if pa:
        if pa["status"] == "created":
            rep = " (requête rejouée)" if pa.get("already_created") else ""
            notes += (f'<div class="note n-green">{icon("ticket", 15)}<div>Ticket <b>{esc(pa.get("ticket_id"))}</b> créé via MCP'
                      f'{esc(rep)} — {esc(pa.get("title"))}</div></div>')
        elif pa["status"] == "refused_by_server":
            notes += (f'<div class="note n-red">{icon("ticket", 15)}<div>Ticket refusé par le serveur MCP : '
                      f'{esc(pa.get("error"))} — {esc(pa.get("detail"))}</div></div>')
        else:
            dup = f" (doublon de {pa['duplicate_of']})" if pa.get("duplicate_of") else ""
            notes += (f'<div class="note n-blue">{icon("ticket", 15)}<div>Ticket : {esc(pa["status"])} — '
                      f'{esc(pa.get("reason") or "")}{esc(dup)}</div></div>')
    for u in f.get("uncertainties", []):
        notes += f'<div class="note n-amber">{icon("alert", 15)}<div>{esc(u)}</div></div>'
    if f.get("security"):
        txt = " ; ".join(f"{x['source']} ({', '.join(x['categories'])})" for x in f["security"])
        notes += f'<div class="note n-red">{icon("shield", 15)}<div><b>Consignes suspectes neutralisées :</b> {esc(txt)}</div></div>'
    _render(f"""
    <div class="md-card">
      <div class="ans-head"><div class="ans-who"><div class="orb" style="width:26px;height:26px"><div class="core" style="inset:8px"></div></div>
        MaintiDoc</div><span class="badge {cls}">{icon(ic, 13)} {esc(label)}</span></div>
      <div class="ans-body">{esc(f.get("answer", ""))}</div>
      {f'<div class="cites">{cites}</div>' if cites else ''}{notes}
    </div>""")


def kpis(run: dict, total_s: float) -> None:
    sup = run.get("support_rate")
    items = [(f"{total_s:.0f} s", "durée"), (run.get("llm_calls", 0), "appels modèle"), (run.get("tool_calls", 0), "outils"),
             (run.get("mcp_calls", 0), "appels MCP"), ("—" if sup is None else f"{sup:.0%}", "soutien")]
    _render('<div class="kpis">' + "".join(f'<div class="kpi"><div class="v">{esc(v)}</div><div class="k">{esc(k)}</div></div>'
                                           for v, k in items) + "</div>")


def evidence(t: dict) -> None:
    score = t.get("rerank_score")
    if score is None:
        right = f'<span class="pill role">{esc(t.get("found_by") or "outil")}</span>'
    else:
        right = (f'<span class="small mono">{float(score):.3f}</span> '
                 f'<span class="bar"><i style="width:{max(3, min(100, float(score) * 100)):.0f}%"></i></span>')
    excerpt = (t.get("excerpt") or "")[:900]
    _render(f'<div class="ev"><div class="ev-h"><span class="ev-ref">{icon("doc", 13)} {esc(t["document_id"])}:p{esc(t["page"])}:'
            f'{esc(t["element_id"])}</span><span><span class="pill">{esc(t.get("modality", ""))}</span> {right}</span></div>'
            f'<div class="ev-x">{esc(excerpt)}</div></div>')


def panel_title(text: str, ic: str = "bot", color: str = "var(--cyan)") -> None:
    _render(f'<div class="panel-title" style="color:{color}">{icon(ic, 18)} {esc(text)}</div>')


def empty_state() -> None:
    examples = ["Que signifie le code AL-02 ?", "Quelle figure montre le zoning des fabrics A et B ?",
                "Le disque B03 a-t-il un antécédent ?", "Le voyant orange indique une température élevée"]
    _render(f'<div class="empty"><div class="orb"><div class="core"></div></div><div style="color:var(--text);font-weight:700">'
            f'Posez votre première question</div><div>Code d\'alarme, symptôme, schéma, historique ou photo du panneau.</div>'
            f'<div class="ex-q">{"".join(f"<span class=chip>{esc(q)}</span>" for q in examples)}</div></div>')
