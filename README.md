# Telco Churn — classification supervisée

> Exercice 1 de 3 (supervisé · non supervisé · deep learning).
> Couvre **ML510 Session 5** (classification) et **Session 7** (évaluation), puis le déploiement vu en **ML520**.

## Le client

**Mme Gagnon, directrice de la rétention chez un opérateur télécom.**

> « Chaque mois, des clients résilient leur contrat et on l'apprend trop tard.
> Mon équipe peut appeler **200 clients par mois** pour leur faire une offre.
> Je veux savoir **qui appeler en priorité**, et je veux une preuve que votre
> liste fait mieux que ce qu'on fait aujourd'hui. »

Aujourd'hui, son équipe appelle d'abord les clients au contrat **mois par mois**.
Mais un analyste sans modèle ferait mieux : trier ces clients par ancienneté.
**La référence à battre est donc la meilleure règle simple**, pas la plus faible.

## L'objectif

Construire un modèle qui donne à chaque client une **probabilité de départ**.
Puis le transformer en **décision** : la liste des clients à appeler, sous la contrainte de capacité de l'équipe.
Enfin, le servir par une API déployée sur le homelab.

**Ce qu'on veut apprendre :**
- une probabilité n'est pas une décision : c'est le **seuil** qui décide ;
- avec 26,5 % de départs, l'**exactitude ment** : on raisonne en précision, rappel, PR-AUC ;
- un modèle ne vaut que s'il **bat une référence simple** ;
- un score de 0,7 doit vouloir dire environ 70 % de chances : c'est la **calibration**.

## Les données

`data/raw/Telco-Customer-Churn.csv` : 7 043 clients et 21 colonnes. Voir `data/raw/SOURCE.md`.

- **Cible :** `Churn` (Yes 1 869 / No 5 174).
- **Variables :** contrat, ancienneté (`tenure`), services internet et téléphone, mode de paiement, `MonthlyCharges`, `TotalCharges`…
- ⚠️ Une colonne cache un piège de type. À toi de le trouver pendant l'exploration.

## Ce que nous allons faire

| Étape | Contenu | Concept ML510 |
|---|---|---|
| 0. Cadrage | `docs/CADRAGE.md` : la décision, le coût d'une erreur, la contrainte de 200 appels, la référence | S5 phase 01 |
| 1. Exploration | types, valeurs manquantes, taux de départ par contrat et par ancienneté | S3 qualité des données |
| 2. Découpage | train / calibration / test **stratifiés**, test mis de côté jusqu'à la fin | S7 phase 02 |
| 3. Référence | trois règles sans ML (mensuels ; + ancienneté ; + fibre), ex aequo départagés par une moyenne exacte | S7 phase 01 |
| 4. Modèles | régression logistique (pipeline + encodage), puis un modèle à arbres (gradient boosting) | S5 phase 02 |
| 5. Évaluation | matrice de confusion, précision/rappel, ROC-AUC **et** PR-AUC, intervalle de confiance (bootstrap) | S5 phase 03, S7 |
| 6. Politique | seuil choisi pour **200 appels/mois** : combien de vrais départs dans la liste, comparé à la référence ? | S5 phase 04 |
| 7. Calibration | courbe de fiabilité, calibration de Platt ou isotonique si besoin | S5 lab bis |
| 8. Erreurs | qui le modèle rate-t-il ? par tranche (contrat, ancienneté) | S7 phase 03 |
| 9. Code propre | package Python (uv), `train.py`, modèle sauvegardé, tests pytest | ML520 ch. 1-2, 7 |
| 10. API | FastAPI : `POST /score` (un client → probabilité + « à appeler ? »), `GET /health` | ML520 ch. 12 |
| 11. Déploiement | Dockerfile, GitLab CI (lint, tests, entraînement, **barrière qualité**, puis version et image), Deployment k8s, traces OTel | ML520 ch. 4, 6, 8, 5 |
| 12. Preuve honnête | bootstrap apparié et 30 découpages contre chaque règle (`notebooks/09_preuve_honnete.ipynb`) | S7 |

## Critères de réussite

- [x] `docs/CADRAGE.md` répond à : *quelle décision ? quelle contrainte ? quelle référence ? quelle erreur coûte le plus ?*
- [x] Sur le test, la liste des 200 clients du modèle contient **plus de vrais départs** que la meilleure règle sans ML (145 contre 134), avec un intervalle de confiance : lift 1,08, IC 95 % [1,00 ; 1,16].
- [x] Les métriques présentées incluent la **PR-AUC**, pas seulement l'exactitude.
- [x] La CI **échoue** si le modèle ne bat pas la meilleure règle (`configs/gate.toml`), et aucune version n'est alors créée.
- [x] `curl -X POST /score` sur le cluster renvoie une probabilité et une décision.
- [x] Une trace `POST /score` apparaît dans Tempo.

## Résultats (test, k = 200)

| Méthode | Partants trouvés | Lift du modèle | IC 95 % | Lift moyen (30 découpages) |
|---|---|---|---|---|
| Mensuels au hasard | 85,1 | 1,70 | [1,55 ; 1,83] | 1,67 |
| Mensuels, ancienneté croissante | 125,0 | 1,16 | [1,03 ; 1,29] | 1,23 |
| Mensuels + fibre, ancienneté croissante | 134,4 | 1,08 | [1,00 ; 1,16] | 1,03 |
| **Régression logistique** | **145** | — | — | — |

Le modèle bat la meilleure règle, mais de peu : environ 4 partants par campagne. Voir `docs/article.md`.

## Lancer

```bash
uv sync
uv run pytest -q
uv run telco-train --output artifacts   # entraîne et mesure
uv run telco-gate                       # accepte (code 0) ou refuse (code 1)
```
