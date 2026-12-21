# Journal des décisions — MaintiDoc

Une ligne par décision : ce qui a été décidé, par qui, l'alternative écartée et pourquoi.
« Proposé par » = qui a eu l'idée ; « Décidé par » = qui a tranché.

| Date | Étape | Décision | Proposé par | Décidé par | Alternative écartée | Raison |
|---|---|---|---|---|---|---|
| 2026-11-?? | Vitesse | Garder le modèle qwen3-vl:4b-instruct | IA (proposait 2b) | Moi | qwen3-vl:2b (plus rapide) | |
| 2026-11-?? | Ticket 6 | Garder le reranker d'origine en production | IA | Moi | Reranker fine-tuné | Gain non significatif, soutien plus faible |
| 2026-11-28 | Gouvernance | Comptes nommés par rôle (technicien, responsable) | Moi | Moi | Comptes nominatifs (tech.martin, resp.sara) | |
| 2026-12-21 | Plan | Découpage des demandes du professeur en 8 étapes, validées une par une | Moi + IA | Moi | Tout faire d'un bloc | |
| 2026-12-21 | Étape 0 | Architecture hybride : code sur le PC, calcul sur Colab GPU, données sur Drive, GitHub privé comme pont | IA | Moi | Tout sur le PC (10 Go libres sur C, pas de GPU) | |
| 2026-12-21 | Étape 0 | Modèles retéléchargés à chaque session Colab, pas stockés sur Drive | IA | | Modèles sur Drive (plus rapide au démarrage) | Drive gratuit limité à 15 Go |
| 2026-12-21 | Étape 0 | Version PC actuelle conservée comme solution de secours | IA | | Colab seul | GPU Colab non garanti le jour de la soutenance |

À compléter : remplacer les « ?? » par les vraies dates, remplir la colonne « Raison » avec tes propres mots,
et la colonne « Décidé par » pour les lignes encore vides.
