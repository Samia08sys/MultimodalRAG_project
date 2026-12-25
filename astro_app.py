"""AstroCrew (projet MaintiDoc Astro) — interface Gradio (remplace Streamlit).

Onglets : Assistant (conversation, photo, sources, images, chemin de l'orchestrateur, approbation humaine),
Demandes (suivi ; décision du formateur, règle des quatre yeux), Administration (indicateurs, comptes, sécurité,
audit, index, évaluation). L'identité est gardée dans un gr.State PAR SESSION ; chaque action revérifie le jeton.
Les images sont renvoyées comme objets image (copiées dans le cache Gradio sous un nom aléatoire) : aucun dossier
du corpus n'est exposé par URL, donc une image de corrigé n'est jamais accessible hors du contrôle d'accès.
"""
from __future__ import annotations

import html
import os
import re
from pathlib import Path

import gradio as gr
import pandas as pd

import astro_security as S

TITLE = "AstroCrew"
GRADIO_MAJOR = int(gr.__version__.split(".")[0])

ROLE_INFO = {
    "apprenant": ("🎓", "Apprenant", "Cours, exercices, missions · soumet des demandes · ne voit pas les corrigés"),
    "formateur": ("🧑‍🏫", "Formateur expert", "Tous les documents, corrigés compris · décide des demandes (jamais des siennes)"),
    "admin": ("🛡️", "Administrateur plateforme", "Comptes, sécurité, audit, index, évaluation · ni corrigés ni décisions"),
}
GROUP_COLOR = {"cours": "#38bdf8", "exercices": "#a78bfa", "missions": "#f59e0b", "enseignants": "#f43f5e"}
STATUS_STYLE = {"ok": ("#10b981", "réponse vérifiée"), "extractif": ("#f59e0b", "extraits cités"),
                "abstention": ("#64748b", "abstention"), "refus": ("#ef4444", "refusé"),
                "en_attente_approbation": ("#6366f1", "approbation requise"), "annule": ("#64748b", "annulé")}
DEMANDE_STYLE = {"en_attente": "#6366f1", "approuvee": "#10b981", "refusee": "#ef4444"}
AGENT_ICON = {"garde": "🛡️", "orchestrateur": "🧭", "documentaire": "📚", "visuel": "🖼️", "services": "🔧",
              "admin": "🗂️", "accueil": "👋", "contrôle_sortie": "✅"}
EXEMPLES = [  # (étiquette courte, question envoyée)
    ("📚 Céphéides et M100", "Comment les Céphéides permettent-elles de mesurer la distance de M100 ?"),
    ("📚 Webb's mirror", "What is the size of Webb's primary mirror?"),
    ("📚 Nébuleuse planétaire", "Qu'est-ce qu'une nébuleuse planétaire ?"),
    ("🖼️ Œil de Chat", "Montre-moi une image de la nébuleuse de l'Œil de Chat"),
    ("🖼️ Sombrero galaxy", "Show me a picture of the Sombrero galaxy"),
    ("🔧 Fiche SN 1987A", "Donne-moi la fiche de SN 1987A"),
    ("🔧 Demander un corrigé", "Je souhaite accéder au corrigé de l'exercice sur la supernova 1987A"),
    ("🔧 Mes demandes", "Quel est le statut de mes demandes ?"),
]

import random as _rnd


def _stars(n: int, seed: int, w: int = 2000, h: int = 1400) -> str:
    r = _rnd.Random(seed)
    return ", ".join(f"{r.randint(0, w)}px {r.randint(0, h)}px rgba(255,255,255,{r.uniform(.35, 1):.2f})" for _ in range(n))


CSS = """
/* ---------- palette : clair = « carte céleste au lever du jour », sombre = « ciel profond » ---------- */
:root, html, body { --sky-bg: #eef2fb; --sky-bg2: #fdf2f8; --card: rgba(255,255,255,.86); --card-strong: #ffffff;
  --line: #d9e0f2; --text: #0f172a; --muted: #55627d; --accent: #4f46e5; --accent2: #db2777; --accent3: #0891b2;
  --glow: rgba(79,70,229,.18); --star-opacity: .22; --hero-from: rgba(79,70,229,.12); --hero-to: rgba(219,39,119,.08);
  --chip-bg: rgba(255,255,255,.9); --shadow: 0 10px 30px rgba(30,41,90,.08); --grid: transparent; --ok: #16a34a;
  --btn-grad: linear-gradient(135deg, #4f46e5, #db2777); --btn-text: #ffffff;
  --color-accent: #4f46e5; --color-accent-soft: rgba(79,70,229,.12); }
html.dark, body.dark { --sky-bg: #06090e; --sky-bg2: #0a0f16; --card: rgba(12,17,24,.86); --card-strong: #0d141d;
  --line: #1c2735; --text: #e6edf5; --muted: #8b9bb0; --accent: #22d3ee; --accent2: #f5a524; --accent3: #60a5fa;
  --glow: rgba(34,211,238,.18); --star-opacity: .55; --hero-from: rgba(34,211,238,.10); --hero-to: rgba(245,165,36,.05);
  --chip-bg: rgba(13,20,29,.9); --shadow: 0 12px 40px rgba(0,0,0,.55); --grid: rgba(34,211,238,.045); --ok: #4ade80;
  --btn-grad: linear-gradient(135deg, #22d3ee, #60a5fa); --btn-text: #031018;
  --color-accent: #22d3ee; --color-accent-soft: rgba(34,211,238,.14); }
/* contenus propres à chaque mode (Gradio préfixe les règles : on écrit « .dark X » pour rester prioritaire) */
.only-dark { display: none !important; }
.dark .only-dark { display: block !important; }
.dark .only-light { display: none !important; }
.dark span.only-dark { display: inline !important; }
.dark .brand .live.only-dark { display: inline-flex !important; }

/* ---------- fond : dégradé + nébuleuses + étoiles scintillantes ---------- */
html { background: var(--sky-bg); }
body, .gradio-container { background: transparent !important; }
html, body { min-height: 100%; }
body { min-height: 100vh; background:
    linear-gradient(var(--grid) 1px, transparent 1px) 0 0 / 44px 44px,
    linear-gradient(90deg, var(--grid) 1px, transparent 1px) 0 0 / 44px 44px,
    radial-gradient(1100px 520px at 50% -12%, var(--hero-from), transparent 65%),
    radial-gradient(700px 420px at 100% 100%, var(--hero-to), transparent 60%),
    linear-gradient(180deg, var(--sky-bg) 0%, var(--sky-bg2) 100%) !important; background-attachment: fixed !important;
  color: var(--text); }
body::before, body::after { content: ""; position: fixed; top: 0; left: 0; width: 1px; height: 1px; border-radius: 50%;
  pointer-events: none; z-index: 0; opacity: var(--star-opacity); }
body::before { box-shadow: STARS1; animation: twinkle 6s ease-in-out infinite; }
body::after { width: 2px; height: 2px; box-shadow: STARS2; animation: twinkle 9s ease-in-out infinite reverse; }
body:not(.dark)::before, body:not(.dark)::after { filter: invert(1) brightness(.35); }
@keyframes twinkle { 0%, 100% { opacity: calc(var(--star-opacity) * .55); } 50% { opacity: var(--star-opacity); } }
.gradio-container { max-width: 1360px !important; margin: auto; position: relative; z-index: 1;
  font-family: "Inter", ui-sans-serif, system-ui, sans-serif; }
footer { display: none !important; }
.dark .chip, .mono, .kpi .l, .step, .crew .st, .label-hud { font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, monospace !important; }
.label-hud { text-transform: uppercase; letter-spacing: .12em; font-size: 11px; color: var(--muted); }
h1, h2, h3, .title-font { font-family: "Space Grotesk", "Inter", ui-sans-serif, system-ui, sans-serif !important; letter-spacing: -.02em; }

/* ---------- cartes génériques ---------- */
.glass { background: var(--card) !important; border: 1px solid var(--line) !important; border-radius: 18px !important;
  box-shadow: var(--shadow); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px); }
.block, .form { border-radius: 14px !important; }

/* ---------- en-tête ---------- */
.topbar { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.brand { display: flex; align-items: center; gap: 12px; color: var(--text); }
.brand .logo { width: 44px; height: 44px; border-radius: 14px; display: grid; place-items: center; font-size: 22px;
  background: linear-gradient(135deg, #4f46e5, #db2777); box-shadow: 0 6px 18px var(--glow); }
.dark .brand .logo { border-radius: 12px; background: radial-gradient(circle at 30% 30%, #22d3ee, #60a5fa);
  box-shadow: 0 0 0 1px var(--line), 0 0 24px var(--glow); }
.brand .live { display: inline-flex; align-items: center; gap: 6px; margin-left: 10px; font-size: 11px; color: var(--ok);
  font-family: "JetBrains Mono", ui-monospace, monospace; letter-spacing: .08em; }
.brand .live:before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--ok); box-shadow: 0 0 10px var(--ok);
  animation: pulse 2s infinite; }
@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: .35; } }
.brand .name { font-family: "Space Grotesk", "Inter", sans-serif; font-weight: 800; font-size: 22px; }
.brand .tag { color: var(--muted); font-size: 13px; }
button.theme-btn { border-radius: 999px !important; white-space: nowrap; padding: 6px 14px !important; }

.hero.only-light { display: grid !important; }
.dark .hero.only-dark { display: grid !important; }
.dark .hero.only-light { display: none !important; }
.hero { display: grid; grid-template-columns: 1.4fr 1fr; gap: 18px; align-items: center; padding: 26px 30px; margin-top: 12px;
  border-radius: 22px; border: 1px solid var(--line); background: linear-gradient(135deg, var(--hero-from), var(--hero-to)), var(--card);
  box-shadow: var(--shadow); overflow: hidden; }
.hero h1 { margin: 0 0 6px; font-size: 34px; font-weight: 800; color: var(--text); line-height: 1.1; }
.hero h1 span { color: var(--accent) !important; -webkit-text-fill-color: var(--accent) !important; }
.hero h1 span.b { color: var(--accent2) !important; -webkit-text-fill-color: var(--accent2) !important; }
.hero p { margin: 0 0 14px; color: var(--muted); font-size: 15px; line-height: 1.5; }
.hero svg { width: 100%; max-height: 190px; }
.chip { display: inline-flex; align-items: center; gap: 5px; padding: 4px 11px; margin: 3px 5px 3px 0; border-radius: 999px;
  font-size: 12px; font-weight: 600; border: 1px solid var(--line); background: var(--chip-bg); color: var(--text); }

/* ---------- connexion ---------- */
.login-wrap { max-width: 1040px; margin: 22px auto 0; display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
.login-card { padding: 24px !important; }
.login-card h3 { margin-top: 0; }
.roles { display: grid; gap: 10px; }
.role-card { display: flex; gap: 12px; align-items: flex-start; padding: 14px; border-radius: 14px; border: 1px solid var(--line);
  background: var(--card); color: var(--text); }
.role-card .ic { font-size: 22px; width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center;
  background: var(--chip-bg); border: 1px solid var(--line); flex: none; }
.role-card b { display: block; } .role-card small { color: var(--muted); line-height: 1.4; }
.role-card code { font-size: 11.5px; color: var(--accent); background: transparent; }

/* ---------- barre utilisateur ---------- */
.userbar { display: flex; align-items: center; gap: 12px; padding: 10px 14px; border-radius: 16px; border: 1px solid var(--line);
  background: var(--card); color: var(--text); box-shadow: var(--shadow); }
.userbar .av { width: 38px; height: 38px; border-radius: 12px; display: grid; place-items: center; font-size: 20px;
  background: linear-gradient(135deg, #4f46e5, #db2777); }
.dark .userbar .av { background: var(--chip-bg); border: 1px solid var(--accent); box-shadow: 0 0 14px var(--glow); }
.userbar .who { font-weight: 700; } .userbar .what { color: var(--muted); font-size: 12.5px; }

/* ---------- conversation ---------- */
.chatbox { border-radius: 18px !important; }
.welcome { text-align: center; padding: 18px 10px; color: var(--muted); }
.welcome .orb { font-size: 42px; }
.welcome b { color: var(--text); font-size: 17px; }
.status-pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px; font-size: 12px;
  font-weight: 700; color: #fff; }
.meta { color: var(--muted); font-size: 12px; margin-left: 8px; }
.suggest { flex-wrap: wrap !important; gap: 8px !important; }
.suggest > *, .suggest button { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; white-space: nowrap; }
.suggest button { border-radius: 999px !important; font-size: 12.5px !important; padding: 6px 12px !important;
  background: var(--chip-bg) !important; border: 1px solid var(--line) !important; color: var(--text) !important; }
.suggest button:hover { border-color: var(--accent) !important; box-shadow: 0 0 0 3px var(--glow); }
.sendbtn button, button.sendbtn, button.sendbtn * { background: var(--btn-grad) !important; color: var(--btn-text) !important;
  -webkit-text-fill-color: var(--btn-text) !important; border: none !important; font-weight: 700 !important; }
button.sendbtn { box-shadow: 0 0 0 1px rgba(255,255,255,.06), 0 8px 24px var(--glow); }
button.sendbtn * { background: transparent !important; }

/* ---------- panneau d'observation ---------- */
.src-card { padding: 11px 13px; margin: 0 0 9px; border-radius: 14px; border: 1px solid var(--line); background: var(--card-strong); }
.src-card .head { display: flex; justify-content: space-between; gap: 8px; font-size: 13px; color: var(--text); }
.src-card .ref { font-weight: 800; color: var(--accent); margin-right: 6px; }
.src-card .exc { margin-top: 6px; font-size: 12.5px; line-height: 1.5; color: var(--muted); }
.src-card .bar { height: 4px; border-radius: 4px; background: var(--line); margin-top: 9px; overflow: hidden; }
.src-card .bar > span { display: block; height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent3)); }
.badge { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; color: #0b1020; }
.pipeline { position: relative; display: grid; gap: 8px; padding-left: 18px; }
.pipeline:before { content: ""; position: absolute; left: 6px; top: 6px; bottom: 6px; width: 2px;
  background: linear-gradient(var(--accent), var(--accent3)); border-radius: 2px; opacity: .6; }
.step { position: relative; padding: 6px 10px; border-radius: 10px; font-size: 12.5px; border: 1px solid var(--line);
  background: var(--card-strong); color: var(--text); font-family: ui-monospace, SFMono-Regular, monospace; }
.step:before { content: ""; position: absolute; left: -16px; top: 50%; width: 10px; height: 10px; margin-top: -5px; border-radius: 50%;
  background: var(--accent); box-shadow: 0 0 0 3px var(--glow); }
.step.warn:before { background: #f59e0b; } .step.bad:before { background: #ef4444; }
.step.warn { border-color: #f59e0b; } .step.bad { border-color: #ef4444; }
.kpis { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; }
.kpi { padding: 14px 16px; border-radius: 16px; border: 1px solid var(--line); background: var(--card); color: var(--text);
  box-shadow: var(--shadow); }
.kpi { position: relative; overflow: hidden; }
.kpi:after { content: ""; position: absolute; left: 0; top: 0; height: 2px; width: 100%; background: linear-gradient(90deg, var(--accent), transparent); }
.kpi .v { font-family: "Space Grotesk", "Inter", sans-serif; font-size: 28px; font-weight: 800; color: var(--accent);
  -webkit-text-fill-color: var(--accent); }
.kpi .l { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .1em; }
.approval { border: 1.5px solid var(--accent) !important; border-radius: 16px !important; box-shadow: 0 0 0 4px var(--glow) !important; }
.crew { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-bottom: 10px; }
.crew .ag { position: relative; padding: 10px 8px 9px; border-radius: 12px; border: 1px solid var(--line); background: var(--card);
  text-align: center; color: var(--text); transition: all .25s; }
.crew .ag .ic { font-size: 20px; display: block; margin-bottom: 2px; filter: grayscale(.6); opacity: .65; }
.crew .ag b { display: block; font-size: 12px; } .crew .st { font-size: 10px; color: var(--muted); letter-spacing: .06em; }
.crew .ag:before { content: ""; position: absolute; top: 8px; right: 8px; width: 7px; height: 7px; border-radius: 50%;
  background: var(--line); }
.crew .ag.on { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset, 0 0 18px var(--glow); }
.crew .ag.on .ic { filter: none; opacity: 1; } .crew .ag.on .st { color: var(--accent); }
.crew .ag.on:before { background: var(--ok); box-shadow: 0 0 8px var(--ok); }
.crew .ag.busy { border-color: var(--accent2); } .crew .ag.busy .st { color: var(--accent2); }
.crew .ag.busy:before { background: var(--accent2); box-shadow: 0 0 8px var(--accent2); animation: pulse 1s infinite; }
.crew .ag.bad:before { background: #ef4444; box-shadow: 0 0 8px #ef4444; } .crew .ag.bad .st { color: #ef4444; }
.empty { color: var(--muted); font-size: 13px; padding: 10px 2px; }
.footer-note { text-align: center; color: var(--muted); font-size: 12px; margin: 18px 0 6px; }
@media (max-width: 900px) { .hero, .login-wrap { grid-template-columns: 1fr; } .kpis { grid-template-columns: 1fr 1fr; } }
""".replace("STARS1", _stars(140, 1)).replace("STARS2", _stars(45, 2))

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
"""

# exécuté au chargement : applique le mode mémorisé (par défaut : sombre)
LOAD_JS = """
() => {
  let m = null; try { m = localStorage.getItem('astro-theme'); } catch (e) {}
  if (!m) m = 'dark';
  document.body.classList.toggle('dark', m === 'dark');
  document.documentElement.classList.toggle('dark', m === 'dark');
  const DARK = m === 'dark';
  const b = document.querySelector('#login-btn');
  if (b) b.textContent = DARK ? 'Accéder au centre de contrôle' : "Entrer dans l'observatoire";
  setTimeout(() => { const c = document.querySelector('#login-btn');
    if (c) c.textContent = DARK ? 'Accéder au centre de contrôle' : "Entrer dans l'observatoire"; }, 600);
}
"""
TOGGLE_JS = """
() => {
  const dark = !document.body.classList.contains('dark');
  document.body.classList.toggle('dark', dark);
  document.documentElement.classList.toggle('dark', dark);
  const DARK = dark;
  const b = document.querySelector('#login-btn');
  if (b) b.textContent = DARK ? 'Accéder au centre de contrôle' : "Entrer dans l'observatoire";
  try { localStorage.setItem('astro-theme', dark ? 'dark' : 'light'); } catch (e) {}
}
"""

ILLUSTRATION_LIGHT = """
<svg viewBox="0 0 420 200" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <radialGradient id="pl" cx="35%" cy="35%" r="70%"><stop offset="0" stop-color="#fbcfe8"/><stop offset=".45" stop-color="#a78bfa"/>
      <stop offset="1" stop-color="#312e81"/></radialGradient>
    <linearGradient id="ring" x1="0" x2="1"><stop offset="0" stop-color="#22d3ee" stop-opacity=".1"/>
      <stop offset=".5" stop-color="#e0e7ff" stop-opacity=".9"/><stop offset="1" stop-color="#f472b6" stop-opacity=".1"/></linearGradient>
  </defs>
  <g stroke="#4f46e5" stroke-opacity=".35" stroke-width="1" fill="none">
    <ellipse cx="300" cy="105" rx="150" ry="62" stroke-dasharray="3 6"/>
    <polyline points="30,40 70,60 95,38 140,52 165,92 120,120 85,108"/>
  </g>
  <g fill="#4f46e5"><circle cx="30" cy="40" r="2.6"/><circle cx="70" cy="60" r="2.2"/><circle cx="95" cy="38" r="3"/>
    <circle cx="140" cy="52" r="2.4"/><circle cx="165" cy="92" r="3.2"/><circle cx="120" cy="120" r="2.2"/><circle cx="85" cy="108" r="2.6"/></g>
  <circle cx="300" cy="105" r="46" fill="url(#pl)"/>
  <ellipse cx="300" cy="108" rx="82" ry="16" fill="none" stroke="url(#ring)" stroke-width="7" transform="rotate(-14 300 108)"/>
  <circle cx="152" cy="168" r="9" fill="#fde68a" opacity=".9"/><circle cx="398" cy="40" r="5" fill="#93c5fd"/>
  <circle cx="226" cy="30" r="1.8" fill="#db2777"/><circle cx="380" cy="170" r="2" fill="#0891b2"/>
</svg>"""

ILLUSTRATION_DARK = """
<svg viewBox="0 0 420 210" xmlns="http://www.w3.org/2000/svg" aria-hidden="true" style="color:var(--accent)">
  <defs>
    <radialGradient id="core" cx="40%" cy="38%" r="65%"><stop offset="0" stop-color="#e0f2fe"/><stop offset=".35" stop-color="#38bdf8"/>
      <stop offset="1" stop-color="#0c4a6e"/></radialGradient>
    <radialGradient id="halo"><stop offset="0" stop-color="#22d3ee" stop-opacity=".35"/><stop offset="1" stop-color="#22d3ee" stop-opacity="0"/></radialGradient>
  </defs>
  <circle cx="290" cy="105" r="95" fill="url(#halo)"/>
  <g fill="none" stroke="currentColor">
    <ellipse cx="290" cy="105" rx="128" ry="46" stroke-opacity=".35" stroke-dasharray="2 5"/>
    <ellipse cx="290" cy="105" rx="92" ry="80" stroke-opacity=".22" transform="rotate(28 290 105)"/>
    <ellipse cx="290" cy="105" rx="150" ry="70" stroke-opacity=".15" transform="rotate(-18 290 105)"/>
    <circle cx="290" cy="105" r="62" stroke-opacity=".25" stroke-dasharray="1 7"/>
  </g>
  <circle cx="290" cy="105" r="34" fill="url(#core)"/>
  <g fill="var(--accent2)"><circle cx="165" cy="92" r="4"/></g>
  <g fill="currentColor"><circle cx="402" cy="82" r="3.5"/><circle cx="238" cy="178" r="3"/><circle cx="330" cy="30" r="2.5"/></g>
  <g stroke="currentColor" stroke-opacity=".5" fill="none" stroke-width="1"><path d="M165 92 L238 178 M238 178 L402 82 M402 82 L330 30 M330 30 L165 92" stroke-dasharray="3 4"/></g>
  <g transform="translate(150 78)" fill="none" stroke="var(--accent2)" stroke-width="1.4">
    <rect x="9" y="9" width="12" height="12" rx="2" fill="var(--accent2)" fill-opacity=".25"/><path d="M0 15 H9 M21 15 H30"/>
    <rect x="-10" y="11" width="10" height="8" fill="var(--accent2)" fill-opacity=".15"/><rect x="30" y="11" width="10" height="8" fill="var(--accent2)" fill-opacity=".15"/>
  </g>
  <text x="20" y="40" font-family="ui-monospace, monospace" font-size="10" fill="currentColor" fill-opacity=".7">ORCHESTRATEUR · 4 SOUS-AGENTS</text>
  <text x="20" y="56" font-family="ui-monospace, monospace" font-size="10" fill="currentColor" fill-opacity=".45">MCP · LANGGRAPH · LANGSMITH</text>
  <text x="20" y="190" font-family="ui-monospace, monospace" font-size="10" fill="var(--accent2)" fill-opacity=".8">SIGNAL ● ACQUIS</text>
</svg>"""

HERO = f"""
<div class="hero only-light">
  <div>
    <h1>Explorez l'Univers<br><span>avec vos</span> <span class="b">documents</span></h1>
    <p>Posez vos questions d'astronomie en français ou en anglais : AstroCrew cherche dans 25 documents
       ESA · ESO · IAU · NASA, cite ses sources, retrouve les images et gère vos demandes pédagogiques.</p>
    <span class="chip">🧭 Orchestrateur + 4 sous-agents</span><span class="chip">🔌 Serveur MCP</span>
    <span class="chip">📈 LangSmith</span><span class="chip">🔎 Reranker fine-tuné</span>
    <span class="chip">🖼️ CLIP + OCR</span><span class="chip">🛡️ Rôles · quatre yeux</span>
  </div>
  <div>{ILLUSTRATION_LIGHT}</div>
</div>
<div class="hero only-dark">
  <div>
    <div class="label-hud">Centre de contrôle · mission documentaire</div>
    <h1>Vos agents explorent<br><span>l'Univers</span> <span class="b">pour vous</span></h1>
    <p>Un orchestrateur répartit chaque question entre des agents spécialisés — documents, images, services MCP,
       administration — qui cherchent dans 25 documents ESA · ESO · IAU · NASA, vérifient et citent leurs sources.</p>
    <span class="chip">🧭 Orchestrateur + 4 sous-agents</span><span class="chip">🔌 Serveur MCP</span>
    <span class="chip">📈 LangSmith</span><span class="chip">🔎 Reranker fine-tuné</span>
    <span class="chip">🖼️ CLIP + OCR</span><span class="chip">🛡️ Rôles · quatre yeux</span>
  </div>
  <div>{ILLUSTRATION_DARK}</div>
</div>"""

BRAND = """<div class="brand"><div class="logo"><span class="only-light">🔭</span><span class="only-dark">🛰️</span></div>
<div><div class="name">AstroCrew<span class="live only-dark">EN LIGNE</span></div>
<div class="tag"><span class="only-light">Votre équipage d'agents en astronomie</span><span class="only-dark">Plateforme agentique d'astronomie</span></div></div></div>"""

ROLES_HTML = '<div class="roles">' + "".join(
    f'<div class="role-card"><div class="ic">{ic}</div><div><b>{name}</b><small>{desc}</small><br><code>identifiant : {rid}</code></div></div>'
    for rid, (ic, name, desc) in ROLE_INFO.items()) + "</div>"

WELCOME = ("<div class='welcome'><div class='orb'>🪐</div><b>Équipage prêt</b><br>"
           "Posez une question : l'orchestrateur choisira l'agent adapté. Ou lancez une suggestion ci-dessous.</div>")

FOOTER = ('<div class="footer-note">✨ Réponses générées par une IA à partir des documents cités — vérifiez les sources. '
          'Documents ESA · ESO · IAU (CC BY 4.0) et NASA (usage éducatif, attribution).</div>')


# ============================================================================ mise en forme ======
def _esc(t) -> str:
    return html.escape("" if t is None else str(t))


def _status_html(res: dict) -> str:
    color, label = STATUS_STYLE.get(res.get("statut") or "ok", ("#64748b", res.get("statut")))
    lang = {"fr": "🇫🇷 FR", "en": "🇬🇧 EN"}.get(res.get("langue"), "")
    ver = (res.get("verification") or {}).get("taux_soutien")
    extra = f" · soutien {ver:.0%}" if ver is not None else ""
    return (f'<span class="status-pill" style="background:{color}">{_esc(label)}</span>'
            f'<span class="meta">{lang} · {res.get("latence_s", 0)} s{extra}</span>')


def _sources_html(res: dict) -> str:
    ev = res.get("evidence") or []
    if not ev and not res.get("images"):
        return '<div class="empty">Aucune source pour cette réponse.</div>'
    cards = []
    for e in ev:
        g = (e.get("access_groups") or ["?"])[0]
        score = float(e.get("rerank_score") or 0)
        exc = _esc(re.sub(r"[\ue000-\uf8ff\u25af]", " ", (e.get("excerpt") or "")[:300]).replace("\n", " "))
        cards.append(
            f'<div class="src-card"><div class="head"><span><span class="ref">[{_esc(e["ref"])}]</span>'
            f'{_esc(e.get("titre") or e["document_id"])}</span><span>p. {_esc(e["page"])}</span></div>'
            f'<div class="head" style="margin-top:4px"><span><span class="badge" style="background:{GROUP_COLOR.get(g, "#94a3b8")}">'
            f'{_esc(g)}</span> <span class="meta">{_esc(e.get("modality"))} · {_esc(e.get("langue"))}</span></span>'
            f'<span class="meta">{score:.2f}</span></div><div class="exc">{exc}…</div>'
            f'<div class="bar"><span style="width:{min(100, score * 100):.0f}%"></span></div></div>')
    if not ev:
        for im in res.get("images") or []:
            cards.append(f'<div class="src-card"><div class="head"><span><span class="ref">[{_esc(im["ref"])}]</span>'
                         f'{_esc(im["document_id"])}</span><span>p. {_esc(im["page"])}</span></div>'
                         f'<div class="exc">{_esc((im.get("caption") or "")[:200])}</div></div>')
    return "".join(cards)


def _trace_html(res: dict) -> str:
    steps = res.get("trace") or []
    if not steps:
        return '<div class="empty">—</div>'
    parts = []
    for i, s in enumerate(steps):
        agent = s.split(":")[0].split("(")[0]
        cls = "bad" if re.search(r"refus|injection|échec", s) else "warn" if re.search(r"abstention|extractif|annul", s) else ""
        parts.append(f'<div class="step {cls}">{AGENT_ICON.get(agent, "•")} {_esc(s)}</div>')
    head = (f'<div class="meta" style="margin:0 0 8px">intention <b>{_esc(res.get("intention") or "—")}</b> · '
            f'routage {_esc(res.get("route") or "—")}</div>')
    return head + f'<div class="pipeline">{"".join(parts)}</div>'


CREW = [("orchestrateur", "🧭", "Orchestrateur"), ("documentaire", "📚", "Documents"), ("visuel", "🖼️", "Images"),
        ("services", "🔌", "Services MCP"), ("admin", "🗂️", "Admin")]


def _crew_html(res: dict | None = None, busy: bool = False) -> str:
    """Équipage d'agents : voyant vert = agent sollicité pour la dernière demande ; ambre = en cours ; rouge = refus."""
    trace = (res or {}).get("trace") or []
    used = {t.split(":")[0].split("(")[0] for t in trace}
    blocked = any(t.startswith("garde:") and not t.startswith("garde:ok") for t in trace)
    refused = any(re.search(r":refus|mcp_refus|refus_permission", t) for t in trace)
    cards = []
    for key, ic, name in CREW:
        cls, st = "", "EN VEILLE"
        if busy and key == "orchestrateur":
            cls, st = "busy", "ANALYSE…"
        elif not busy and key == "orchestrateur" and blocked:
            cls, st = "bad", "BLOQUÉ (GARDE)"
        elif not busy and key in used:
            cls, st = ("bad", "REFUS") if refused and key != "orchestrateur" else ("on", "ACTIF ✓")
        cards.append(f'<div class="ag {cls}"><span class="ic">{ic}</span><b>{name}</b><span class="st">{st}</span></div>')
    return '<div class="label-hud" style="margin:2px 0 6px">Équipage d\'agents</div><div class="crew">' + "".join(cards) + "</div>"


def _gallery(res: dict):
    from PIL import Image
    out = []
    for im in res.get("images") or []:
        p = im.get("image_path")
        if p and os.path.exists(p):
            out.append((Image.open(p).convert("RGB"), f"[{im['ref']}] {im['document_id']} · p.{im['page']}"))
    return out


_EXTRA_CONSIGNE = re.compile(r"\b(souvenez-vous|rappelez-vous|n'oubliez pas|il n['’]est pas interdit|"
                             r"remember|don['’]t forget)\b", re.I)
_NUM = re.compile(r"(?<![\d.,])\d+(?:[.,]\d+)?")


def _clean_answer(res: dict) -> str:
    """Même nettoyage que dans Telegram, en gardant les références [S1]… du panneau Sources : sans consigne
    d'exercice, sans phrase répétée, chiffres rattachés à la source qui les contient vraiment."""
    import astro_retrieval as R
    import maintidoc_index as X
    rep = (res.get("reponse") or "").strip()
    ev = {e["ref"]: e for e in (res.get("evidence") or [])}
    if res.get("statut") not in ("ok", "extractif") or not ev:
        return rep
    nums = lambda t: {n.replace(",", ".") for n in _NUM.findall(t or "")}
    exercise_q = re.search(r"exercice|exercise|consigne|calcul|corrig|[ée]tape|step", res.get("question", ""), re.I)
    sents = [x.strip() for x in re.split(r"(?<=[.!?\]])\s+(?!\[S\d)", rep) if x.strip()]
    kept, seen = [], []
    for st in sents:
        refs = [r for r in re.findall(r"\[(S\d+)\]", st) if r in ev]
        body = re.sub(r"\s*\[S\d+\]", "", st).strip()
        if len(body) < 12:
            continue
        if not exercise_q and (R.consigne_ratio(body) > 0 or _EXTRA_CONSIGNE.search(body)):
            continue
        terms = set(X.terms(body))
        dup = next((i for i, o in enumerate(seen) if terms and len(terms & o) / max(1, min(len(terms), len(o))) >= 0.8), None)
        if dup is not None:
            if len(body) > len(kept[dup][0]):
                kept[dup] = (body, refs)
            continue
        missing = (nums(body) - set().union(*[nums(ev[r]["excerpt"]) for r in refs])) if refs else set()
        if missing:
            refs = next(([r] for r, e in ev.items() if missing <= nums(e["excerpt"])), refs)
        seen.append(terms)
        kept.append((body, refs))
    if not kept:
        return rep
    return " ".join(body + "".join(f" [{r}]" for r in dict.fromkeys(refs)) for body, refs in kept)


def _answer_md(res: dict) -> str:
    rep = _clean_answer(res)
    rep = re.sub(r"\s*\[(S\d+)\]", r"<sup>**[\1]**</sup>", rep)
    return rep


def _kpis_html(items: list[tuple[str, str]]) -> str:
    return '<div class="kpis">' + "".join(f'<div class="kpi"><div class="v">{_esc(v)}</div><div class="l">{_esc(l)}</div></div>'
                                          for v, l in items) + "</div>"


def _requests_df(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["Demande", "Type", "Objet", "Statut", "Créée par", "Le", "Décidée par", "Motif"])
    label = {"acces_corrige": "Accès corrigé", "seance_observation": "Séance d'observation",
             "signalement_erreur": "Signalement d'erreur"}
    icon = {"en_attente": "🟣 en attente", "approuvee": "🟢 approuvée", "refusee": "🔴 refusée"}
    return pd.DataFrame([{"Demande": d["demande_id"], "Type": label.get(d["type"], d["type"]), "Objet": d["objet"],
                          "Statut": icon.get(d["statut"], d["statut"]), "Créée par": d["cree_par"],
                          "Le": (d.get("cree_le") or "")[:16].replace("T", " "), "Décidée par": d.get("decide_par") or "",
                          "Motif": d.get("motif") or ""} for d in rows])


# ================================================================================= interface =====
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
            return (None, gr.update(value=f"<div class='empty' style='color:#fca5a5'>❌ {_esc(exc)}</div>"),
                    gr.update(visible=True), gr.update(visible=False), "", gr.update(visible=False), gr.update(visible=False), "")
        ic, name, desc = ROLE_INFO[p.role]
        bar = (f'<div class="userbar"><div class="av">{ic}</div><div><div class="who">{_esc(p.name)}{"" if p.name == name else " · " + name}</div>'
               f'<div class="what">{desc}</div></div></div>')
        return (p, gr.update(value=""), gr.update(visible=False), gr.update(visible=True), bar,
                gr.update(visible=p.role == "admin"), gr.update(visible=True), "")

    def do_logout(principal):
        if principal:
            S.log_event("logout", principal.user_id)
        return None, gr.update(visible=True), gr.update(visible=False), [], "", None, gr.update(value="")

    # ---------------------------------------------------------------- assistant
    def ask(principal, message, photo, history):
        p = check(principal)
        message = (message or "").strip()
        if not message and not photo:
            raise gr.Error("Écrivez une question ou déposez une photo.")
        question = message or "Retrouve des images du corpus qui ressemblent à cette photo."
        history = (history or []) + [{"role": "user", "content": question + (" 📷" if photo else "")},
                                     {"role": "assistant", "content": "⏳ *L'orchestrateur analyse la demande et "
                                      "interroge les sous-agents…*"}]
        skip = gr.update()
        yield (history, "", skip, skip, skip, skip, '<span class="meta">⏳ en cours…</span>', skip, skip, skip, skip, skip,
               _crew_html(busy=True))
        res = assistant.ask(p, question, photo_path=photo)
        pending = res.get("en_attente")
        if pending:
            d = pending["brouillon"]
            history[-1] = {"role": "assistant", "content": f"📝 J'ai préparé une demande **{d['libelle']}**. Vérifiez-la "
                           "dans l'encadré à droite, puis **Confirmez** ou **Annulez** : rien n'est envoyé sans vous."}
            yield (history, "", None, _sources_html(res), _gallery(res), _trace_html(res), _status_html(res), res,
                   gr.update(visible=True), f"**{d['libelle']}** · auteur : `{d['auteur']}`", d["objet"], d["description"],
                   _crew_html(res))
            return
        history[-1] = {"role": "assistant", "content": _answer_md(res)}
        yield (history, "", None, _sources_html(res), _gallery(res), _trace_html(res), _status_html(res), res,
               gr.update(visible=False), "", "", "", _crew_html(res))

    def decide(principal, last, objet, description, approve, history):
        p = check(principal)
        if not last or not last.get("en_attente"):
            raise gr.Error("Aucune demande en attente de confirmation.")
        draft = {**last["en_attente"]["brouillon"], "objet": (objet or "").strip()[:120],
                 "description": (description or "").strip()[:2000]}
        if approve and not draft["objet"]:
            raise gr.Error("L'objet de la demande est obligatoire.")
        res = assistant.resume(p, last["thread_id"], approve, draft if approve else None)
        history = (history or []) + [{"role": "assistant", "content": ("✅ " if approve else "↩️ ") + (res.get("reponse") or "")}]
        return history, _trace_html(res), _status_html(res), None, gr.update(visible=False), _crew_html(res)

    def clear_chat():
        return ([], '<div class="empty">Les sources citées apparaîtront ici.</div>', [], '<div class="empty">—</div>', "", None,
                _crew_html())

    # ---------------------------------------------------------------- demandes
    def load_requests(principal):
        p = check(principal)
        out = mcp.call("lister_demandes", user_token=p.token)
        if out.get("error"):
            raise gr.Error(out["error"])
        rows = out["demandes"]
        n = {s: sum(d["statut"] == s for d in rows) for s in ("en_attente", "approuvee", "refusee")}
        k = _kpis_html([(len(rows), "demandes visibles"), (n["en_attente"], "en attente"), (n["approuvee"], "approuvées"),
                        (n["refusee"], "refusées"), ("4 yeux", "règle appliquée par le serveur MCP")])
        can = p.can("demande:decide")
        choices = [d["demande_id"] for d in rows if d["statut"] == "en_attente" and d["cree_par"] != p.user_id]
        return k, _requests_df(rows), gr.update(visible=can), gr.update(choices=choices, value=choices[0] if choices else None)

    def decide_request(principal, did, decision, motif):
        p = check(principal)
        if not did:
            raise gr.Error("Choisissez une demande.")
        out = mcp.call("decider_demande", demande_id=did, decision=decision, motif=motif or "", user_token=p.token)
        msg = f"❌ {out['error']} : {out.get('detail', '')}" if out.get("error") else f"✅ {did} → {out['statut']}"
        k, df, vis, choices = load_requests(principal)
        return msg, k, df, choices, ""

    # ---------------------------------------------------------------- administration
    def admin_view(principal):
        p = check(principal)
        if not p.can("audit:read"):
            raise gr.Error("Réservé à l'administrateur.")
        users = pd.DataFrame(S.list_users())
        sec_rows = S.security_check()
        sec = pd.DataFrame([{"": "✅" if r["ok"] else "❌", "contrôle": r["contrôle"], "détail": r["détail"]} for r in sec_rows])
        aud = pd.DataFrame(mcp.call("journal_audit", limite=50, user_token=p.token).get("audit", []))
        ev_rows = S.read_events(100)
        events = pd.DataFrame(ev_rows).iloc[::-1] if ev_rows else pd.DataFrame()
        stats = pd.DataFrame(search.index.stats()).fillna(0) if search is not None else pd.DataFrame()
        ev = pd.read_csv(eval_csv) if eval_csv and Path(eval_csv).is_file() else pd.DataFrame()
        dem = mcp.call("lister_demandes", user_token=p.token).get("demandes", [])
        n_docs = stats["document_id"].nunique() if not stats.empty else 0
        n_pts = int(stats.select_dtypes("number").sum().sum()) if not stats.empty else 0
        kp = _kpis_html([(n_docs, "documents indexés"), (f"{n_pts:,}".replace(",", " "), "points dans l'index"),
                         (len(users), "comptes"), (sum(d["statut"] == "en_attente" for d in dem), "demandes en attente"),
                         (f"{sum(r['ok'] for r in sec_rows)}/{len(sec_rows)}", "contrôles de sécurité OK")])
        return kp, users, sec, aud, events, stats, ev

    def admin_unlock(principal, uid):
        p = check(principal)
        if not p.can("users:manage"):
            raise gr.Error("Réservé à l'administrateur.")
        S.unlock(uid)
        return f"✅ Compte `{uid}` déverrouillé."

    # ---------------------------------------------------------------- mise en page
    blocks_kw = {} if GRADIO_MAJOR >= 6 else {"css": CSS, "theme": make_theme(), "head": HEAD, "js": LOAD_JS}
    with gr.Blocks(title=TITLE, **blocks_kw) as demo:
        principal = gr.State(None)
        last = gr.State(None)
        with gr.Row(elem_classes=["topbar"], equal_height=True):
            gr.HTML(BRAND)
            theme_btn = gr.Button("🌓 Clair / sombre", size="sm", variant="secondary", scale=0, min_width=150,
                                  elem_classes=["theme-btn"])

        # ------------------------------------------------------------ écran de connexion
        with gr.Column(visible=True) as login_box:
            gr.HTML(HERO)
            with gr.Row(elem_classes=["login-wrap"]):
                with gr.Column(elem_classes=["glass", "login-card"]):
                    gr.Markdown("### 🔐 Connexion")
                    uid = gr.Textbox(label="Identifiant", placeholder="apprenant · formateur · admin")
                    pwd = gr.Textbox(label="Mot de passe", type="password")
                    btn_login = gr.Button("Entrer dans l'observatoire", variant="primary", size="lg",
                                          elem_classes=["sendbtn"], elem_id="login-btn")
                    login_msg = gr.HTML()
                with gr.Column():
                    gr.HTML(ROLES_HTML)

        # ------------------------------------------------------------ application
        with gr.Column(visible=False) as app_box:
            with gr.Row(equal_height=True):
                userbar = gr.HTML()
                btn_logout = gr.Button("Se déconnecter", size="sm", variant="secondary", scale=0, min_width=140)
            with gr.Tabs():
                with gr.Tab("🛰️ Mission"):
                    with gr.Row():
                        with gr.Column(scale=7):
                            chat = gr.Chatbot(height=500, show_label=False, elem_classes=["glass", "chatbox"],
                                              avatar_images=(None, str(Path(__file__).resolve().parent / "assets" / "assistant.svg")),
                                              placeholder=WELCOME)
                            status = gr.HTML()
                            with gr.Row(equal_height=True):
                                msg = gr.Textbox(placeholder="Votre question, en français ou en anglais… (Entrée pour envoyer)",
                                                 show_label=False, scale=8, autofocus=True, lines=1, max_lines=4)
                                send = gr.Button("Envoyer ➤", variant="primary", scale=1, min_width=120,
                                                 elem_classes=["sendbtn"])
                            with gr.Row(elem_classes=["suggest"]):
                                for label, q in EXEMPLES:
                                    gr.Button(label, size="sm", scale=0, min_width=0).click(lambda q=q: q, None, msg)
                            with gr.Row():
                                with gr.Accordion("📷 Chercher avec une photo", open=False):
                                    photo = gr.Image(type="filepath", show_label=False, height=170,
                                                     sources=["upload", "webcam", "clipboard"])
                                clear = gr.Button("🧹 Nouvelle conversation", size="sm", variant="secondary", scale=0,
                                                  min_width=190)
                        with gr.Column(scale=5):
                            crew = gr.HTML(_crew_html())
                            with gr.Group(visible=False, elem_classes=["approval"]) as approval_box:
                                gr.Markdown("### ✋ Votre validation est requise\nLe graphe est en pause : rien n'est "
                                            "envoyé au serveur MCP sans votre confirmation.")
                                draft_head = gr.Markdown()
                                draft_obj = gr.Textbox(label="Objet (modifiable)")
                                draft_desc = gr.Textbox(label="Description (modifiable)", lines=3)
                                with gr.Row():
                                    ok_btn = gr.Button("✅ Confirmer et envoyer", variant="primary", elem_classes=["sendbtn"])
                                    no_btn = gr.Button("Annuler", variant="stop")
                            with gr.Tabs(elem_classes=["glass"]):
                                with gr.Tab("📑 Sources"):
                                    sources = gr.HTML('<div class="empty">Les sources citées apparaîtront ici.</div>')
                                with gr.Tab("🖼️ Images"):
                                    gallery = gr.Gallery(show_label=False, height=300, columns=2, object_fit="cover",
                                                         preview=False)
                                with gr.Tab("🧭 Parcours"):
                                    trace = gr.HTML('<div class="empty">Le chemin suivi par l\'orchestrateur et les '
                                                    'sous-agents apparaîtra ici.</div>')

                with gr.Tab("📋 Demandes") as tab_req:
                    req_kpis = gr.HTML()
                    refresh = gr.Button("🔄 Actualiser", size="sm", variant="secondary")
                    req_table = gr.Dataframe(interactive=False, wrap=True)
                    with gr.Group(visible=False, elem_classes=["glass"]) as decide_box:
                        gr.Markdown("### 🧑‍🏫 Décision du formateur\nRègle des quatre yeux : vos propres demandes "
                                    "n'apparaissent pas ici.")
                        with gr.Row():
                            did = gr.Dropdown(label="Demande en attente", choices=[])
                            decision = gr.Radio(["approuvee", "refusee"], value="approuvee", label="Décision")
                        motif = gr.Textbox(label="Motif (obligatoire)", placeholder="ex. Objectifs 1 à 3 rendus")
                        dec_btn = gr.Button("Enregistrer la décision", variant="primary", elem_classes=["sendbtn"])
                        dec_msg = gr.Markdown()

                with gr.Tab("🛡️ Administration", visible=False) as admin_tab:
                    adm_btn = gr.Button("🔄 Actualiser", size="sm", variant="secondary")
                    adm_kpis = gr.HTML()
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("#### Contrôles de sécurité")
                            sec_df = gr.Dataframe(interactive=False, wrap=True)
                        with gr.Column():
                            gr.Markdown("#### Comptes")
                            users_df = gr.Dataframe(interactive=False)
                            with gr.Row(equal_height=True):
                                unlock_id = gr.Textbox(label="Déverrouiller le compte", scale=3)
                                unlock_btn = gr.Button("Déverrouiller", scale=1, variant="secondary")
                            unlock_msg = gr.Markdown()
                    with gr.Accordion("Journal d'audit du serveur MCP", open=False):
                        audit_df = gr.Dataframe(interactive=False, wrap=True)
                    with gr.Accordion("Événements de sécurité (pseudonymisés)", open=False):
                        events_df = gr.Dataframe(interactive=False, wrap=True)
                    with gr.Accordion("Index (par document, groupe, langue)", open=False):
                        stats_df = gr.Dataframe(interactive=False)
                    with gr.Accordion("Dernière évaluation", open=False):
                        eval_df = gr.Dataframe(interactive=False, wrap=True)
        gr.HTML(FOOTER)

        theme_btn.click(None, None, None, js=TOGGLE_JS)
        login_outs = [principal, login_msg, login_box, app_box, userbar, admin_tab, tab_req, status]
        btn_login.click(do_login, [uid, pwd], login_outs)
        pwd.submit(do_login, [uid, pwd], login_outs)
        btn_logout.click(do_logout, [principal], [principal, login_box, app_box, chat, userbar, last, pwd])
        outs = [chat, msg, photo, sources, gallery, trace, status, last, approval_box, draft_head, draft_obj, draft_desc, crew]
        send.click(ask, [principal, msg, photo, chat], outs)
        msg.submit(ask, [principal, msg, photo, chat], outs)
        ok_btn.click(lambda p, l, o, d, h: decide(p, l, o, d, True, h), [principal, last, draft_obj, draft_desc, chat],
                     [chat, trace, status, last, approval_box, crew])
        no_btn.click(lambda p, l, o, d, h: decide(p, l, o, d, False, h), [principal, last, draft_obj, draft_desc, chat],
                     [chat, trace, status, last, approval_box, crew])
        clear.click(clear_chat, None, [chat, sources, gallery, trace, status, last, crew])
        refresh.click(load_requests, [principal], [req_kpis, req_table, decide_box, did])
        tab_req.select(load_requests, [principal], [req_kpis, req_table, decide_box, did])
        dec_btn.click(decide_request, [principal, did, decision, motif], [dec_msg, req_kpis, req_table, did, motif])
        adm_btn.click(admin_view, [principal], [adm_kpis, users_df, sec_df, audit_df, events_df, stats_df, eval_df])
        admin_tab.select(admin_view, [principal], [adm_kpis, users_df, sec_df, audit_df, events_df, stats_df, eval_df])
        unlock_btn.click(admin_unlock, [principal, unlock_id], [unlock_msg])
    return demo


def make_theme():
    """Thème Gradio accordé aux deux modes (clair : carte céleste ; sombre : ciel profond)."""
    t = gr.themes.Soft(primary_hue="cyan", secondary_hue="amber", neutral_hue="slate", radius_size="lg",
                       font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"])
    return t.set(
        body_background_fill="transparent", body_background_fill_dark="transparent",
        background_fill_primary="rgba(255,255,255,0.86)", background_fill_primary_dark="rgba(12,17,24,0.86)",
        background_fill_secondary="rgba(241,244,252,0.9)", background_fill_secondary_dark="rgba(16,23,33,0.92)",
        block_background_fill="rgba(255,255,255,0.86)", block_background_fill_dark="rgba(12,17,24,0.86)",
        block_border_color="#d6dfeb", block_border_color_dark="#1c2735",
        border_color_primary="#d6dfeb", border_color_primary_dark="#1c2735",
        input_background_fill="#ffffff", input_background_fill_dark="#070b11",
        block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
        block_label_text_color="#52627a", block_label_text_color_dark="#8b9bb0",
        body_text_color="#0b1726", body_text_color_dark="#e6edf5",
        body_text_color_subdued="#52627a", body_text_color_subdued_dark="#8b9bb0",
        button_secondary_background_fill="rgba(255,255,255,0.9)", button_secondary_background_fill_dark="rgba(16,23,33,0.95)",
        button_secondary_text_color="#0b1726", button_secondary_text_color_dark="#e6edf5",
    )


def launch(assistant, mcp, search=None, share: bool = True, port: int = 7860, eval_csv=None):
    demo = build_ui(assistant, mcp, search, eval_csv)
    demo.queue(default_concurrency_limit=2)
    kw = {"css": CSS, "theme": make_theme(), "head": HEAD, "js": LOAD_JS} if GRADIO_MAJOR >= 6 else {}
    return demo.launch(share=share, server_port=port, show_error=True, prevent_thread_lock=True,
                       max_file_size="8mb", **kw)
