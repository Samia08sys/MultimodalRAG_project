# AstroCrew — MaintiDoc Astro (v2)

Assistant multimodal d'astronomie : 25 documents (FR/EN, texte, tableaux, images), un orchestrateur et des
sous-agents LangGraph, un serveur MCP officiel, des traces LangSmith, une interface Gradio et un avatar vidéo
sur Telegram. La v1 (maintenance SAN) reste disponible : tag `v1-san` sur la branche `main`.

## 1. Architecture

```
 Gradio (web)      Telegram (texte / voix / bulle vidéo)
      │                    │  faster-whisper (voix -> texte)
      └────────┬───────────┘
               ▼
        ┌──────────────┐   jeton de session signé, quota, injection
        │    garde     │
        └──────┬───────┘
               ▼
        ┌──────────────┐   règles explicites, puis le modèle si c'est ambigu (JSON)
        │ orchestrateur│
        └──┬──┬──┬──┬──┘
           │  │  │  └──────────────► agent_admin        (audit MCP, contrôles sécurité, stats index)
           │  │  └─────────────────► agent_services     (MCP : catalogue, suivi, demande + APPROBATION HUMAINE)
           │  └────────────────────► agent_visuel       (CLIP texte->image, photo->image, description VLM)
           └───────────────────────► agent_documentaire (hybride BGE-M3+BM25 -> reranker -> rédaction
                                                         -> vérification -> traduction -> repli extractif)
               ▼
        ┌──────────────┐   filtre de sortie (secrets, jetons, URL), journal pseudonymisé
        │contrôle_sortie│
        └──────────────┘
                         ┌───────────────────────────────────────────┐
  agent_services ──HTTP─►│ astro_mcp_server.py (SDK MCP bas niveau)  │──► SQLite : objets, demandes, audit
  agent_admin   ──HTTP─► │ Streamable HTTP :8765/mcp · contrôle      │
                         │ d'accès à CHAQUE appel                    │
                         └───────────────────────────────────────────┘
  Modèle : qwen3-vl:4b-instruct (Ollama, GPU T4), appelé via LangChain (ChatOllama) · traces : LangSmith
  Index : Qdrant local — astro_text (dense BGE-M3 1024 + BM25 creux, RRF) et astro_visual (CLIP 512)
```

Le schéma exact du graphe (sous-graphes dépliés) est produit par le notebook 03, §5 : `draw_mermaid_png()`.

## 2. Correspondance avec les 7 tickets et les nouvelles exigences

| Ticket / exigence | Réalisation v2 | Fichiers |
|---|---|---|
| 1 · Stockage vectoriel | Qdrant hybride, 2 collections, identifiants stables (uuid5), ré-indexation incrémentale par empreinte, **filtre d'accès dans Qdrant**, **OCR des images (RapidOCR)** ajouté aux descriptions de figures | `maintidoc_index.py`, notebook 02 |
| 2 · Recherche | Hybride RRF + reranker multilingue + sélection des preuves + seuil d'abstention calibré ; images par texte ou par photo | `astro_retrieval.py` |
| 3 · Orchestration LangGraph | **Orchestrateur + 4 sous-agents** (2 en sous-graphes), interruption pour l'approbation humaine, checkpoint | `astro_agents.py` |
| 4 · MCP | **Serveur MCP officiel (API bas niveau, pas FastMCP)**, transport Streamable HTTP, service séparé ; client HTTP | `astro_mcp_server.py`, `astro_mcp_client.py` |
| 5 · Sécurité | scrypt + verrouillage, jeton HMAC à durée limitée, RBAC à 3 rôles (groupes déduits du rôle), **4 yeux**, injection (question, documents, sorties d'outils), filtre de sortie, journal pseudonymisé, quotas | `astro_security.py`, `security/rbac_astro.yaml` |
| 6 · Évaluation et fine-tuning | 25 questions de référence (9 catégories), 10 métriques, calibrage du seuil, **expérience LangSmith** ; **fine-tuning complet du reranker** (paires générées du corpus FR/EN, négatifs difficiles, corrigés exclus), mesuré avant/après | `astro_eval.py`, `eval/astro_gold.jsonl`, `astro_finetune.py`, notebook 04 |
| 7 · Déploiement | Colab GPU (notebook 03, lien Gradio) ; serveur : `deploy/docker-compose.yml` (ollama + mcp + app) | `serve.py`, `deploy/` |
| Dataset de 25 documents | ESO, IAU, ESA, NASA (licences vérifiées, OpenStax exclu) | `corpus/manifeste.csv` |
| LangChain + LangGraph + LangSmith | ChatOllama, Retriever LangChain, StateGraph, `@traceable`, dataset et expérience | `astro_retrieval.py`, `astro_agents.py`, `astro_eval.py` |
| Gradio au lieu de Streamlit | 3 onglets : Assistant, Demandes, Administration | `astro_app.py` |
| Avatar (Telegram) | voix -> texte -> agents -> voix (edge-tts) -> vidéo de l'avatar en bulle vidéo | `astro_telegram.py`, `astro_avatar.py` |

## 3. Rôles

| Rôle | Documents | Peut | Ne peut pas |
|---|---|---|---|
| apprenant | cours, exercices, missions | questions, images, catalogue, créer une demande, suivre ses demandes | voir les corrigés, décider |
| formateur | les 4 groupes (corrigés compris) | tout ce que fait l'apprenant + décider des demandes | décider de **sa propre** demande (4 yeux) |
| admin | cours, exercices, missions | audit, sécurité, comptes, statistiques, évaluation | voir les corrigés, décider (séparation des tâches) |

## 4. Lancer le projet (Colab T4)

1. Notebook `02_indexation_astro.ipynb` une fois (extraction, OCR, index sur Drive).
   Puis (option, recommandé) `04_finetuning_reranker.ipynb` : reranker fine-tuné copié sur Drive.
2. Notebook `03_maintidoc_astro_complet.ipynb` : sections 0 à 10. Le lien Gradio s'affiche au §8.
3. (Option) LangSmith : secret `LANGSMITH_API_KEY` (smith.langchain.com › Settings › API keys), projet `maintidoc-astro`.
4. (Option) Telegram : secrets `TELEGRAM_BOT_TOKEN` et `TELEGRAM_ALLOWED_IDS`, photo `MaintiDoc/avatar/avatar.jpg` sur Drive.

## 5. Sécurité : ce qui est garanti et comment le montrer

* **Corrigés** : le filtre de groupes est dans la requête Qdrant. Notebook 02 §8 et évaluation Q15 à Q17 : 0 fuite.
* **Actions** : aucune demande créée sans le clic humain « Confirmer ». Le jeton d'approbation est lié à l'utilisateur
  et au contenu exact ; une modification exige une nouvelle validation ; un rejeu est idempotent.
* **Serveur MCP** : il revérifie le jeton et les permissions à chaque appel. Un jeton falsifié est refusé, un admin
  ne peut pas décider, un formateur ne décide pas de sa propre demande.
* **LangSmith** : l'identité passe par un objet, jamais par une chaîne, donc aucun jeton ni identifiant en clair dans
  les traces (utilisateur pseudonymisé). Les questions et les extraits sont tracés : on désactive LangSmith pour des
  données sensibles.

## 6. Limites assumées

* Un bot Telegram ne peut pas décrocher un **appel** vidéo en direct. La démonstration se fait par messages : texte,
  voix ou bulle vidéo, avec une réponse en bulle vidéo de l'avatar (20 à 60 s).
* L'avatar par défaut est la photo animée avec la voix de synthèse. La synchronisation des lèvres (Wav2Lip ou
  SadTalker) se branche via `MAINTIDOC_AVATAR_CMD`, mais elle n'est pas installée par défaut.
* Le modèle de 4 milliards de paramètres peut mal rédiger. Dans ce cas, la vérification bascule vers une réponse
  extractive citée plutôt que de laisser passer une affirmation non soutenue.
* Fine-tuning : le reranker (118 M) est entraîné entièrement ; LoRA sur le modèle de langage a été étudié et écarté
  (GPU obligatoire, conversion vers Ollama fragile, faible gain : le format des réponses est déjà garanti par la
  vérification). Après fine-tuning, refaire le calibrage du seuil d'abstention (notebook 03, §7).
* OCR : les photos de champs d'étoiles (plus de 60 zones détectées) sont ignorées volontairement (bruit, lenteur).
* Le catalogue MCP contient des ordres de grandeur de démonstration. Les valeurs précises viennent des documents cités.
