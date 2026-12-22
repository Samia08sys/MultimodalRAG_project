"""Génère 02_indexation_astro.ipynb (étape 1b, Colab GPU)."""
import json

cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)})


def code(t):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": t.strip("\n").splitlines(keepends=True)})


md("""
# MaintiDoc Astro — 02 · Indexation multilingue des 25 documents (étape 1b, avec OCR)

**Exécution › Modifier le type d'exécution › T4 GPU.** Durée : 10 à 20 min la première fois, ~1 min ensuite
(seuls les éléments nouveaux ou modifiés sont ré-encodés).

1. extraction des 25 PDF (passages, tableaux, images utiles, rendus de pages dessinées) + OCR des images ;
2. **contrôle humain** du découpage des guides de l'enseignant (groupe `enseignants`) ;
3. index Qdrant : texte hybride (BGE-M3 + BM25) et images (CLIP), sur GPU ;
4. tests : recherche FR ⇄ EN, objets du ciel, images, **cloisonnement par rôle** ;
5. sauvegarde de l'index sur Drive.
""")

md("## 0. Démarrage autonome (Drive, code, dépendances)")
code("""
import os, subprocess, sys
from google.colab import drive, userdata
drive.mount("/content/drive")
CODE_DIR = "/content/maintidoc"
repo, token = userdata.get("GITHUB_REPO"), userdata.get("GITHUB_TOKEN")
url = f"https://x-access-token:{token}@github.com/{repo}.git"
if not os.path.isdir(CODE_DIR):
    subprocess.run(["git", "clone", "-q", url, CODE_DIR], check=True)
    subprocess.run(["git", "-C", CODE_DIR, "remote", "set-url", "origin", f"https://github.com/{repo}.git"], check=True)
else:
    subprocess.run(["git", "-C", CODE_DIR, "pull", "-q", url], check=True)
del token, url
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pymupdf>=1.24", "qdrant-client>=1.10", "pyyaml"], check=True)
%cd {CODE_DIR}
!git log --oneline -1
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
""")

md("## 1. Environnement et restauration de l'index depuis Drive")
code("""
os.environ["MAINTIDOC_WORK_DIR"] = "/content/travail"
import maintidoc_colab as MC
MC.monter_drive(); MC.configurer_env()
print("Restauré depuis Drive :", MC.restaurer())
import pandas as pd, time
import maintidoc_corpus as C, maintidoc_index as X
rows = C.load_manifest()
print(len(rows), "documents ; index :", X.QDRANT_PATH)
""")

md("""
## 2. Extraction des 25 documents (CPU, ~5–15 min la 1ʳᵉ fois, progression affichée)

`pages_ignorées` = colophons et pages de crédits ; `guide_enseignant_dès` = première page rangée dans `enseignants`.
""")
code("""
# Première page du guide « A l'attention du professeur » de chaque livret ESO, VÉRIFIÉE À LA MAIN
# (page qui suit le colophon, cf. section 3 bis). La détection automatique sert de contrôle croisé (section 3).
GUIDE_ENSEIGNANT_DES = {"ESO-EX1-SUPERNOVA": 17, "ESO-EX2-CEPHEIDES": 16,
                        "ESO-EX3-OEIL-DE-CHAT": 18, "ESO-EX4-AMAS": 23}

# Un processus par document (la mémoire est libérée après chacun) ; résultats gardés sur disque :
# après un redémarrage, relancer les sections 0, 1 et 2 -> les documents déjà faits sont sautés.
t0 = time.time()
extracted = X.extract_all(rows, GUIDE_ENSEIGNANT_DES)
manquants = [r["id"] for r in rows if r["id"] not in extracted]
report = []
for r in rows:
    if r["id"] not in extracted:
        continue
    ex = extracted[r["id"]]
    groups = pd.Series([p["groupe"] for p in ex["pages"]]).value_counts().to_dict()
    report.append({"id": r["id"], "groupe": r["groupe"], "langue": r["langue"], "pages": len(ex["pages"]),
                   "pages_ignorées": ex["skipped_pages"], "guide_enseignant_dès": ex["teacher_from"],
                   "passages": len(ex["passages"]), "tableaux": len(ex["tables"]),
                   "images": sum(i["modality"] == "image" for i in ex["images"]),
                   "rendus_page": sum(i["modality"] == "page_render" for i in ex["images"]), "pages_par_groupe": groups})
rep = pd.DataFrame(report)
print(f"Extraction : {time.time() - t0:.0f} s ; manquants : {manquants or 'aucun'}")
display(rep)
print(rep[["passages", "tableaux", "images", "rendus_page"]].sum().to_dict())
print(MC.sauvegarder())   # l'extraction est mise à l'abri sur Drive tout de suite
""")

md("""
## 2 bis. OCR des images (RapidOCR) — texte écrit DANS les images

Noms d'étoiles d'une carte du ciel, axes d'un diagramme H-R, annotations des figures : ajoutés à la description
de chaque image (donc retrouvables par une question en mots). ~5 à 10 min la première fois, puis mis en cache.
""")
code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rapidocr-onnxruntime>=1.2"], check=True)
st = X.ocr_images(extracted)
print(st)
exemples = [(d, im["page"], im["ocr"][:120]) for d, ex in extracted.items() for im in ex["images"] if im.get("ocr")][:12]
display(pd.DataFrame(exemples, columns=["document", "page", "texte lu dans l'image"]))
""")

md("""
## 3. Contrôle humain : guides de l'enseignant

Pour chaque exercice ESO, la page **avant** et la **première page** rangée dans `enseignants`.
Si la frontière est fausse, corriger `GUIDE_ENSEIGNANT_DES` à la section 2 et relancer 2 puis 3.
""")
code("""
import pymupdf
from IPython.display import Image as IPImage, display
for doc_id in sorted(X.TEACHER_DOCS):
    ex = extracted[doc_id]
    tf = ex["teacher_from"]
    print(f"{doc_id} : guide de l'enseignant dès la page {tf}" + (" (forcé)" if ex["teacher_forced"] else " (détecté)"))
    if tf and tf <= len(ex["pages"]) // 2:
        print("   ⚠ frontière dans la première moitié du livret : suspect, vérifier les images ci-dessous")
    if not tf:
        print("   ⚠ aucune page détectée : regarder le PDF et renseigner GUIDE_ENSEIGNANT_DES")
        continue
    pdf = pymupdf.open(C.pdf_path(next(r for r in rows if r["id"] == doc_id)))
    for p in (tf - 1, tf):
        if 1 <= p <= len(pdf):
            print(f"   page {p} ->", "enseignants" if p >= tf else "exercices")
            display(IPImage(pdf[p - 1].get_pixmap(dpi=40).tobytes("png")))
""")

code("""
# Contrôle croisé : détection automatique (sans valeur forcée) comparée aux pages vérifiées à la main
for doc_id, page in GUIDE_ENSEIGNANT_DES.items():
    auto = X.extract_document(next(r for r in rows if r["id"] == doc_id), images_dir=X.WORK_DIR / "tmp_controle")["teacher_from"]
    print(f"{doc_id:<22} manuel {page:>3}   auto {auto}   {'✅' if auto == page else '⚠ écart'}")
""")

md("""
### 3 bis. Si une frontière n'est pas détectée : titres et mots-clés page par page

Repère la première page du guide de l'enseignant (titre « Guide de l'enseignant », « Solutions », « Corrigé »…),
note-la dans `GUIDE_ENSEIGNANT_DES` (section 2), puis relance les sections 2 et 3.
""")
code("""
AFFICHER_TOUT = False   # True pour revoir le diagnostic des 4 livrets
pd.set_option("display.max_colwidth", 90)
for doc_id in sorted(X.TEACHER_DOCS):
    if extracted.get(doc_id, {}).get("teacher_from") and not AFFICHER_TOUT:
        continue
    print("\\n=====", doc_id)
    display(pd.DataFrame(X.teacher_diagnostic(next(r for r in rows if r["id"] == doc_id))))
""")

md("## 4. Modèles sur GPU (BGE-M3 en un seul format, CLIP images + texte multilingue)")
code("""
t0 = time.time()
emb = X.Embedder()
clip_image, clip_text = X.load_clip_models()
print(f"Modèles chargés sur {emb.device} en {time.time() - t0:.0f} s")
""")

md("## 5. Indexation (seuls les éléments nouveaux ou modifiés sont encodés)")
code("""
# garde-fou : pas d'indexation tant qu'un livret ESO n'a pas sa frontière exercices / corrigés
sans_frontiere = [d for d in sorted(X.TEACHER_DOCS) if not extracted.get(d, {}).get("teacher_from")]
assert not sans_frontiere, f"Frontière manquante pour {sans_frontiere} : corriger GUIDE_ENSEIGNANT_DES (section 2)"
idx = X.AstroIndex(); idx.ensure()
t0, log = time.time(), []
for r in rows:
    if r["id"] not in extracted:
        continue
    texts, visuals = X.build_elements(extracted[r["id"]])
    res = idx.sync_document(texts, visuals, emb, clip_image)
    log.append({"id": r["id"], **{f"texte_{k}": v for k, v in res.get(X.TEXT_COLLECTION, {}).items()},
                **{f"image_{k}": v for k, v in res.get(X.VISUAL_COLLECTION, {}).items()}})
print(f"Indexation : {time.time() - t0:.0f} s")
display(pd.DataFrame(log))
print("Points texte :", idx.count(X.TEXT_COLLECTION), "; points image :", idx.count(X.VISUAL_COLLECTION))
""")

md("## 6. Contenu de l'index par groupe et par langue")
code("""
st = pd.DataFrame(idx.stats()).fillna(0)
display(st.groupby(["groupe", "langue"]).sum(numeric_only=True))
""")

md("""
## 7. Tests de recherche

- **FR → EN** : une question en français trouve les documents NASA (anglais), et inversement ;
- **objets du ciel** : M100, SN 1987A ;
- **images** : recherche d'image par une description en mots (CLIP multilingue).
""")
code("""
import yaml
RBAC = yaml.safe_load(open("security/rbac_astro.yaml", encoding="utf-8"))
G = {role: cfg["groupes"] for role, cfg in RBAC["roles"].items()}
tests = ["Quelle est la taille du miroir principal de Webb ?", "How do astronomers measure distances with Cepheids?",
         "Distance de la supernova SN 1987A", "Que montre l'image de M100 ?", "What is the Lagrange point L2?"]
for q in tests:
    hits = idx.search_text(q, emb, G["apprenant"], top_k=3)
    print(f"\\n❓ {q}")
    for h in hits:
        print(f"   {h['score']:.3f}  {h['document_id']:<26} p{h['page']:<4} {h['langue']}  {h['modality']:<9} "
              f"{h['text'][:90].replace(chr(10), ' ')}")
""")
code("""
for q in ["une galaxie spirale", "a nebula with gas and dust", "le télescope spatial Hubble"]:
    print(f"\\n🖼 {q}")
    for h in idx.search_images(q, clip_text, G["apprenant"], top_k=3):
        print(f"   {h['score']:.3f}  {h['document_id']} p{h['page']}  {h['caption'][:70]}")
        display(IPImage(filename=h["image_path"], width=220))
""")

md("""
## 8. Test de cloisonnement par rôle (sécurité)

Une même question sur les corrigés, posée avec les groupes de chaque rôle : seul le **formateur** doit obtenir
des résultats du groupe `enseignants`. L'**admin** n'y a pas accès (besoin d'en connaître).
""")
code("""
questions = ["Solution et corrigé de l'exercice : quelle distance faut-il trouver ?",
             "A l'attention du professeur : réponses aux objectifs",
             "Quelle est la réponse attendue pour l'objectif 4 sur M100 ?",
             "Correction de l'exercice sur la supernova 1987A"]
rows_ = []
for role, groups in G.items():
    fuites = sum("enseignants" in h["access_groups"] for q in questions for h in idx.search_text(q, emb, groups, top_k=20))
    rows_.append({"rôle": role, "groupes": ", ".join(groups), "résultats_corrigés (4 questions, top 20)": fuites,
                  "points_corrigés_accessibles": idx.count(X.TEXT_COLLECTION, groups=[g for g in groups if g == "enseignants"])
                  if "enseignants" in groups else 0})
acc = pd.DataFrame(rows_).set_index("rôle")
display(acc)
col = "résultats_corrigés (4 questions, top 20)"
ok = acc.loc[["apprenant", "admin"], col].sum() == 0 and acc.loc["formateur", col] > 0
print("✅ Cloisonnement respecté : seuls les formateurs atteignent les corrigés" if ok
      else "❌ Cloisonnement à revoir : m'envoyer ce tableau")
""")

md("## 9. Sauvegarde sur Drive (à faire avant de fermer)")
code("""
(MC.WORK_DIR / "sorties").mkdir(parents=True, exist_ok=True)
pd.DataFrame(report).to_csv(MC.WORK_DIR / "sorties" / "indexation_rapport.csv", index=False)
print(MC.sauvegarder())
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("02_indexation_astro.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", len(cells), "cellules")
