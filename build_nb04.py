"""Génère 04_finetuning_reranker.ipynb : fine-tuning du reranker (ticket 6), évalué avant / après."""
import json

cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)})


def code(t):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": t.strip("\n").splitlines(keepends=True)})


md("""
# MaintiDoc Astro — 04 · Fine-tuning du reranker (ticket 6)

**Pourquoi le reranker ?** Il choisit les passages que lit le modèle de langage : c'est le levier le plus direct sur
la qualité des réponses. Modèle de 118 M de paramètres → **fine-tuning complet** (LoRA n'apporte rien à cette
taille ; étudié et écarté pour le modèle de langage : GPU obligatoire, conversion vers Ollama fragile, faible gain).

| Étape | Contenu |
|---|---|
| 1 | paires question → passage construites à partir du corpus (titres, légendes, tableaux, questions FR/EN générées) |
| 2 | négatifs difficiles (recherche hybride) ; **corrigés exclus** des données (confidentialité) |
| 3 | séparation entraînement / test **par passage** (aucun passage du test vu à l'entraînement) |
| 4 | mesure AVANT → entraînement → mesure APRÈS (MRR@10, précision@1, questions de référence) |
| 5 | sauvegarde sur Drive et activation dans l'application (notebook 03) |

GPU conseillé (≈ 5 min). Sans GPU : ≈ 20-40 min, mettre `QUESTIONS_MODELE = 0` pour aller plus vite.
Pré-requis : notebook 02 exécuté (extractions + index sur Drive).
""")

md("## 0. Démarrage autonome")
code("""
import os, subprocess, sys, shutil
from google.colab import drive, userdata
drive.mount("/content/drive")
CODE_DIR = "/content/maintidoc"
repo, token = userdata.get("GITHUB_REPO"), userdata.get("GITHUB_TOKEN")
url = f"https://x-access-token:{token}@github.com/{repo}.git"
if not os.path.isdir(CODE_DIR):
    subprocess.run(["git", "clone", "-q", "-b", "refonte", url, CODE_DIR], check=True)
    subprocess.run(["git", "-C", CODE_DIR, "remote", "set-url", "origin", f"https://github.com/{repo}.git"], check=True)
else:
    subprocess.run(["git", "-C", CODE_DIR, "pull", "-q", url, "refonte"], check=True)
del token, url
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{CODE_DIR}/requirements.txt", "datasets", "accelerate"],
                   capture_output=True, text=True)
if r.returncode != 0:
    raise RuntimeError(r.stderr[-2000:])
%cd {CODE_DIR}
GPU = shutil.which("nvidia-smi") is not None
os.environ["MAINTIDOC_WORK_DIR"] = "/content/travail"
if not GPU:
    os.environ["MAINTIDOC_MODEL"] = "qwen2.5:1.5b-instruct"
print("GPU" if GPU else "⚠ PROCESSEUR : entraînement plus lent")
""")

md("## 1. Environnement, restauration, extractions")
code("""
import maintidoc_colab as MC
MC.monter_drive(); MC.configurer_env(); print(MC.restaurer())
import json, pandas as pd
import maintidoc_corpus as C, maintidoc_index as X, astro_finetune as F
rows = C.load_manifest()
extracted = {r["id"]: json.loads((X.EXTRACT_DIR / f"{r['id']}.json").read_text(encoding="utf-8"))
             for r in rows if (X.EXTRACT_DIR / f"{r['id']}.json").is_file()}
print(len(extracted), "documents extraits ;", sum(bool(im.get("ocr")) for ex in extracted.values() for im in ex["images"]),
      "images avec texte OCR")
""")

md("## 2. Paires d'entraînement")
code("""
QUESTIONS_MODELE = 150 if GPU else 40        # passages pour lesquels le modèle écrit une question FR + une EN
llm = None
if QUESTIONS_MODELE:
    print(MC.installer_ollama()); MC.demarrer_ollama(); MC.assurer_modele(MC.DEFAULT_MODEL)
    from langchain_ollama import ChatOllama
    llm = ChatOllama(model=MC.DEFAULT_MODEL, temperature=0.3, format="json", num_predict=160,
                     client_kwargs={"timeout": 120})
pairs = F.build_pairs(extracted, llm=llm, max_llm=QUESTIONS_MODELE)
df = pd.DataFrame(pairs)
print(len(pairs), "paires"); display(df["source"].value_counts()); display(df.sample(min(10, len(df)), random_state=1)[["source", "query", "pos"]])
""")

md("## 3. Négatifs difficiles + séparation entraînement / test")
code("""
from astro_retrieval import AstroSearch, load_reranker
search = AstroSearch.load(with_clip=False, with_reranker=False)            # BGE-M3 seul, pour les négatifs
pairs, elems = F.add_negatives(pairs, extracted, search)
train_pairs, test_pairs = F.split(pairs, test_ratio=0.2)
print(f"entraînement {len(train_pairs)} questions · test {len(test_pairs)} questions · "
      f"chevauchement de passages : {len({p['pos'] for p in train_pairs} & {p['pos'] for p in test_pairs})}")
print("corrigés dans les données :", sum("enseignants" in elems[k]["access_groups"] for p in pairs for k in [p["pos"], *p["negs"]]))
""")

md("## 4. Mesure AVANT (modèle d'origine)")
code("""
import astro_security as S
base = load_reranker()
P = {u["id"]: S.Principal(u["id"], u["nom"], u["role"]) for u in S.policy()["comptes_demo"]}
avant = {**F.evaluate(base, test_pairs, elems), **F.gold_retrieval(search, base, P)}
print(avant)
""")

md("## 5. Entraînement")
code("""
import time
t0 = time.time()
ft = F.train(train_pairs, elems, epochs=1 if not GPU else 2, batch_size=16)
print(f"Entraînement : {time.time() - t0:.0f} s → {F.OUT_DIR}")
""")

md("## 6. Mesure APRÈS et comparaison")
code("""
apres = {**F.evaluate(ft, test_pairs, elems), **F.gold_retrieval(search, ft, P)}
comp = pd.DataFrame([{"modèle": "origine (mmarco)", **avant}, {"modèle": "fine-tuné (astro)", **apres}]).set_index("modèle")
display(comp)
(MC.WORK_DIR / "sorties").mkdir(parents=True, exist_ok=True)
comp.to_csv(MC.WORK_DIR / "sorties" / "finetuning_reranker.csv")
GARDER = apres["MRR@10"] >= avant["MRR@10"] and apres["document_attendu_top3"] >= avant["document_attendu_top3"]
print("✅ Le modèle fine-tuné est meilleur ou égal : il sera utilisé" if GARDER
      else "⚠ Pas d'amélioration : on garde le modèle d'origine (à signaler dans le rapport)")
""")

md("## 7. Sauvegarde sur Drive et activation")
code("""
dest = MC.DRIVE_ROOT / "modeles" / "reranker-astro"
if GARDER:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(F.OUT_DIR, dest, ignore=shutil.ignore_patterns("_checkpoints"))
    print("Copié sur Drive :", dest, "— le notebook 03 l'utilisera automatiquement.")
print(MC.sauvegarder())
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("04_finetuning_reranker.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", len(cells), "cellules")
