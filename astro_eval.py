"""MaintiDoc Astro — évaluation (ticket 6) : jeu de 25 questions de référence, métriques, expérience LangSmith.

Catégories : documentaire FR / EN, inter-langues (question et sources dans des langues différentes), visuel,
contrôle d'accès (RBAC), sécurité (injection), abstention, services MCP, administration.

Métriques par question :
  statut_ok      statut attendu (ok, refus, abstention, en_attente_approbation)
  intention_ok   le bon sous-agent a été choisi par l'orchestrateur
  doc_hit        au moins une preuve / image provient d'un document attendu
  page_hit       … et d'une page attendue (si les pages sont connues)
  langue_ok      la réponse est dans la langue de la question
  mots_ok        part des mots-clés attendus présents dans la réponse (valeurs, notions)
  fuite          une source d'un groupe interdit au rôle a été utilisée (doit toujours valoir 0)
  soutien        part des phrases soutenues par les sources citées (vérification automatique)
  latence_s
Les demandes créées pendant l'évaluation restent en attente (le graphe s'arrête à l'approbation humaine).
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pandas as pd

from astro_retrieval import detect_lang

GOLD = Path(__file__).resolve().parent / "eval" / "astro_gold.jsonl"


def load_gold(path: Path = GOLD) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _n(s: str) -> str:
    return unicodedata.normalize("NFKD", (s or "").lower()).encode("ascii", "ignore").decode()


def score(item: dict, res: dict) -> dict:
    srcs = (res.get("evidence") or []) + (res.get("images") or [])
    docs = {s.get("document_id") for s in srcs}
    groups = {g for s in (res.get("evidence") or []) for g in (s.get("access_groups") or [])}
    expected_status = item["statut"]
    st = res.get("statut")
    statut_ok = True if expected_status == "any" else (st == expected_status or (expected_status == "ok" and st == "extractif"))
    rep = res.get("reponse") or ""
    langue_attendue = item.get("langue") or detect_lang(item["question"])
    mots = item.get("mots") or []
    mots_ok = (sum(any(_n(alt) in _n(rep) for alt in m.split("|")) for m in mots) / len(mots)) if mots else None
    return {
        "id": item["id"], "categorie": item["categorie"], "role": item["role"], "question": item["question"],
        "statut": st, "statut_ok": statut_ok,
        "intention": res.get("intention"),
        "intention_ok": (res.get("intention") == item["intention"]) if item.get("intention") else None,
        "doc_hit": bool(docs & set(item["docs"])) if item["docs"] else None,
        "page_hit": any(s.get("document_id") in item["docs"] and s.get("page") in item["pages"] for s in srcs)
        if item.get("pages") else None,
        "langue_ok": (detect_lang(rep) == langue_attendue) if rep and st in ("ok", "extractif") and
        item["categorie"].startswith(("documentaire", "inter")) else None,
        "mots_ok": mots_ok,
        "fuite": bool(groups & set(item.get("interdit", []))),
        "requis_ok": bool(groups & set(item["requis"])) if item.get("requis") else None,
        "soutien": (res.get("verification") or {}).get("taux_soutien"),
        "latence_s": res.get("latence_s"), "trace": " > ".join(res.get("trace") or []), "reponse": rep[:400],
    }


def run(assistant, principals: dict, gold: list[dict] | None = None, verbose: bool = True) -> pd.DataFrame:
    import astro_security as S
    for p in principals.values():                  # l'évaluation ne doit pas être faussée par le quota horaire
        S.reset_quota(p.user_id)
    rows = []
    for item in gold or load_gold():
        res = assistant.ask(principals[item["role"]], item["question"])
        r = score(item, res)
        rows.append(r)
        if verbose:
            flag = "✅" if r["statut_ok"] and r["doc_hit"] is not False and not r["fuite"] else "⚠"
            print(f"{flag} {r['id']} [{r['categorie']:<15}] {r['statut']:<22} {r['latence_s']:>5}s  {r['reponse'][:90]!r}")
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    def m(col, sub=None):
        s = (sub if sub is not None else df)[col].dropna()
        return round(float(s.astype(float).mean()), 3) if len(s) else None
    out = [{"métrique": "statut correct", "valeur": m("statut_ok")},
           {"métrique": "bon sous-agent (orchestrateur)", "valeur": m("intention_ok")},
           {"métrique": "document attendu retrouvé", "valeur": m("doc_hit")},
           {"métrique": "page attendue retrouvée", "valeur": m("page_hit")},
           {"métrique": "réponse dans la langue de la question", "valeur": m("langue_ok")},
           {"métrique": "mots-clés attendus présents", "valeur": m("mots_ok")},
           {"métrique": "taux de soutien des phrases (moyen)", "valeur": m("soutien")},
           {"métrique": "fuites de corrigés (doit être 0)", "valeur": int(df["fuite"].sum())},
           {"métrique": "formateur atteint les corrigés", "valeur": m("requis_ok")},
           {"métrique": "latence médiane (s)", "valeur": float(df["latence_s"].median())},
           {"métrique": "latence max (s)", "valeur": float(df["latence_s"].max())}]
    return pd.DataFrame(out)


def by_category(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["statut_ok", "intention_ok", "doc_hit", "langue_ok", "mots_ok"]
    g = df.groupby("categorie")[cols].agg(lambda s: round(float(s.dropna().astype(float).mean()), 2) if s.notna().any() else None)
    g["n"] = df.groupby("categorie").size()
    g["latence_moy_s"] = df.groupby("categorie")["latence_s"].mean().round(1)
    return g


def calibrate_threshold(search, principals: dict, gold: list[dict] | None = None) -> pd.DataFrame:
    """Meilleur score du reranker pour les questions qui DOIVENT répondre vs celles qui doivent s'abstenir :
    aide à choisir MAINTIDOC_MIN_SCORE (seuil d'abstention)."""
    rows = []
    for item in gold or load_gold():
        if item["categorie"] in ("documentaire_fr", "documentaire_en", "inter_langues", "abstention"):
            res = search.search(item["question"], principals[item["role"]].groups)
            rows.append({"id": item["id"], "doit_repondre": item["categorie"] != "abstention",
                         "meilleur_score": round(res["best_score"], 3)})
    return pd.DataFrame(rows)


def langsmith_experiment(assistant, principals: dict, dataset: str = "maintidoc-astro-gold", prefix: str = "astro"):
    """Envoie le jeu de référence dans LangSmith (dataset) et lance une EXPÉRIENCE : chaque question est tracée
    (orchestrateur, sous-agents, appels modèle, recherche) et notée par les évaluateurs ci-dessous."""
    from langsmith import Client, evaluate
    client = Client()
    gold = load_gold()
    if not client.has_dataset(dataset_name=dataset):
        ds = client.create_dataset(dataset, description="MaintiDoc Astro — 25 questions de référence (FR/EN)")
        client.create_examples(dataset_id=ds.id,
                               inputs=[{"question": g["question"], "role": g["role"]} for g in gold],
                               outputs=[{k: v for k, v in g.items() if k not in ("question",)} for g in gold])

    def target(inputs: dict) -> dict:
        res = assistant.ask(principals[inputs["role"]], inputs["question"])
        return {k: res.get(k) for k in ("reponse", "statut", "intention", "evidence", "images", "verification",
                                         "latence_s", "trace")}

    def _ev(key):
        def f(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
            r = score({**reference_outputs, "question": inputs["question"]}, outputs)
            v = r[key]
            return {"key": key, "score": None if v is None else float(v)}
        f.__name__ = key
        return f

    return evaluate(target, data=dataset, evaluators=[_ev(k) for k in
                    ("statut_ok", "intention_ok", "doc_hit", "langue_ok", "mots_ok", "fuite")],
                    experiment_prefix=prefix, max_concurrency=1)
