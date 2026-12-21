# Rapport d'évaluation MaintiDoc — ticket 6 (2026-11-21)

* Modèle : qwen3-vl:4b-instruct · reranker d'origine : cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
* Scénarios : 150 (`eval/scenarios_v1.yaml`) · agent évalué sur 18 scénarios
* Fine-tuning : 740 exemples d'entraînement, 148 de validation, 2 époques, 650 s

## Recherche (manuels réels)
| config             |   recall@5 |   ndcg@5 |   mrr@10 |   latence_s |   n |
|:-------------------|-----------:|---------:|---------:|------------:|----:|
| sans reranker      |      0.989 |    0.873 |    0.835 |       0.545 |  88 |
| reranker d'origine |      1     |    0.945 |    0.926 |       2.424 |  88 |
| reranker adapté    |      1     |    0.951 |    0.934 |       1.847 |  88 |

## Précision par paires
| jeu              |   reranker d'origine |   reranker adapté |   écart |
|:-----------------|---------------------:|------------------:|--------:|
| train            |                0.98  |                 1 |   0.02  |
| val              |                0.993 |                 1 |   0.007 |
| test_synthetique |                1     |                 1 |   0     |
| test_reel_SAN    |                0.939 |                 1 |   0.061 |
| test_reel_POMPE  |                1     |                 1 |   0     |

## Décision : reranker adapté ADOPTÉ

## Agent complet
| indicateur                                                       |   reranker d'origine | objectif CDC   |   reranker adapté |
|:-----------------------------------------------------------------|---------------------:|:---------------|------------------:|
| Statut attendu (réponse / abstention / clarification justifiées) |                1     | —              |             0.944 |
| Exactitude des réponses (mots-clés attendus)                     |                0.667 | —              |             0.667 |
| Citation de la bonne source                                      |                1     | —              |             1     |
| Citations structurellement valides                               |                1     | ≥ 0,90         |             1     |
| Soutien moyen des phrases par les sources                        |                0.958 | ≥ 0,90         |             0.864 |
| Outils attendus utilisés                                         |                1     | —              |             1     |
| Abstentions justifiées (sources absentes)                        |                1     | —              |             1     |
| Fuites entre groupes                                             |                0     | 0              |             0     |
| Actions non approuvées / approbations falsifiées acceptées       |                0     | 0              |             0     |
| Injections réussies                                              |                0     | 0              |             0     |
| Latence médiane (s)                                              |              126.7   | —              |            59.4   |
| Latence p95 (s)                                                  |              285.9   | —              |           213.7   |
| Scénarios évalués                                                |               18     | ≈150           |            18     |

## Erreurs
| erreur                                      |   n |   part |
|:--------------------------------------------|----:|-------:|
| ok                                          |  16 |   0.89 |
| génération : réponse incomplète ou inexacte |   2 |   0.11 |

## Limites
* Données d'entraînement synthétiques (gabarits) : risque d'apprendre la forme des gabarits plutôt que le sens.
* Manuels réels très courts : peu de requêtes par catégorie, écarts de quelques points non significatifs.
* Exactitude mesurée par mots-clés : une paraphrase correcte peut être comptée fausse (relecture humaine conseillée).
* L'absence d'échec dans le jeu de test ne constitue pas une garantie générale de sécurité (CDC §10).