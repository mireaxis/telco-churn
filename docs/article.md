# 200 appels par mois : prédire qui va partir, du CSV jusqu'au pod Kubernetes

*Un projet de bout en bout sur la rétention client, avec ce qui a marché, ce qui n'a rien apporté, et les erreurs qui m'ont le plus appris.*

---

## Le vrai problème n'est pas « prédire le churn »

Imaginez une responsable de la rétention dans une entreprise de télécommunications. Appelons-la Mme Gagnon : c'est un personnage fictif, mais son problème est très réel. Chaque mois, des clients résilient leur abonnement. Son équipe peut appeler **200 clients par mois** pour leur proposer une offre de fidélisation. Pas un de plus.

Sa question n'est donc pas « quelle est la probabilité que chaque client parte ? ». C'est :

> **« Quels 200 clients dois-je appeler ? »**

Cette nuance change tout le projet. Un modèle peut avoir une excellente AUC et rester inutile si ses 200 premiers clients ne sont pas les bons. J'ai donc choisi dès le départ une métrique qui colle à la décision : **combien de vrais partants se trouvent dans la liste des 200** (VP@200), et surtout le **Lift@200**, c'est-à-dire combien de fois mieux on fait que la méthode actuelle.

Les données sont le jeu public *Telco Customer Churn* d'IBM (licence Apache-2.0) : **7 043 clients**, 21 colonnes (contrat, ancienneté, services, mode de paiement, montants facturés) et une cible `Churn`. **26,5 %** des clients sont partis.

Le code complet est sur GitHub : [mirecloud/telco-churn](https://github.com/mirecloud/telco-churn).

## Étape 0 : écrire le cadrage avant la première ligne de code

Avant d'ouvrir un notebook, j'ai rédigé un court document de cadrage. Il répond à cinq questions :

- **La décision** : une liste mensuelle d'au plus 200 clients à appeler.
- **Le coût des erreurs** : appeler quelqu'un qui serait resté coûte un appel ; rater un partant coûte un client. Le second est plus cher.
- **La référence** : ce que l'équipe ferait sans modèle.
- **Le critère de succès** : un **Lift@200 ≥ 1,2** sur un jeu de test jamais vu, avec un intervalle de confiance.
- **Le suivi après déploiement** : un groupe témoin, pour mesurer si les appels retiennent vraiment les clients.

Ce document m'a évité plusieurs fausses pistes. Chaque fois que j'hésitais, je revenais à une question simple : est-ce que ça améliore la liste des 200 ?

## Le piège caché dans le CSV

Première surprise : la colonne `TotalCharges` est lue comme du texte. En cherchant pourquoi, je trouve **11 lignes avec une valeur vide**. Toutes ont une ancienneté de 0 mois : ce sont des clients qui viennent de s'abonner et qui n'ont encore jamais été facturés.

Supprimer ces lignes aurait été la solution rapide. Mais leur total facturé n'est pas *inconnu* : il vaut **zéro**. Je les ai donc remplacées par 0, uniquement quand l'ancienneté est nulle. C'est un détail, mais c'est le genre de détail qui distingue un nettoyage réfléchi d'un `dropna()` automatique.

L'exploration confirme ensuite une intuition forte : le type de contrat compte énormément.

| Contrat | Part des clients | Taux de départ |
|---|---|---|
| Mensuel (Month-to-month) | 55 % | **42,7 %** |
| 1 an | 21 % | 11,3 % |
| 2 ans | 24 % | 2,8 % |

## Battre une règle simple, pas le hasard

Beaucoup de projets comparent leur modèle au hasard. C'est trop facile. Mme Gagnon n'appelle pas des clients au hasard : sans modèle, elle appellerait des clients **au contrat mensuel**, puisqu'ils partent quinze fois plus que ceux sous contrat de 2 ans.

Ma première référence est donc : **200 clients tirés au hasard parmi les contrats mensuels.** (Spoiler : elle était encore trop facile. J'y reviens plus bas.)

J'ai découpé les données en trois jeux stratifiés : entraînement (60 %), validation (20 %) et test (20 %, soit 1 409 clients, dont 374 partants). Le test est resté **fermé** jusqu'à la toute fin.

Sur le jeu de test, la référence trouve en moyenne **85 partants sur 200**. J'ai répété le tirage 2 000 fois : dans 95 % des cas, le résultat se situe entre 73 et 97, selon la chance. Un seul tirage aurait pu flatter ou pénaliser le modèle ; c'est donc la **moyenne** qui sert de point de comparaison. Pour mémoire, 200 clients pris au hasard dans toute la base n'en trouvent que 53.

## Le modèle simple bat le modèle complexe

J'ai comparé deux modèles, entraînés sur le jeu d'entraînement et mesurés sur la validation :

- une **régression logistique** (variables numériques standardisées, catégories en one-hot) ;
- un **gradient boosting** (`HistGradientBoostingClassifier`).

Pour construire la liste, une seule ligne suffit :

```python
selection = probabilites.nlargest(200).index
```

| Sur la validation | VP@200 | Précision@200 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Référence (contrats mensuels) | 83 | 42 % | — | — |
| **Régression logistique** | **142** | **71 %** | **0,836** | **0,642** |
| Gradient boosting | 137 | 68,5 % | 0,831 | 0,632 |

Le modèle le plus simple gagne. Ce n'est pas si surprenant : avec 20 colonnes surtout catégorielles et une relation assez régulière (plus d'ancienneté, moins de départs), il n'y a pas grand-chose de non linéaire à capturer. Et une régression logistique est plus facile à expliquer, à maintenir et à surveiller. Je l'ai retenue.

## Le verdict sur le test, avec un intervalle de confiance

Une fois le modèle choisi, je l'ai réentraîné sur entraînement + validation, puis évalué **une seule fois** sur le test :

| Sur le test | Valeur |
|---|---|
| VP@200 | **145** (précision 72,5 %, rappel 38,8 %) |
| ROC-AUC / PR-AUC | 0,842 / 0,634 |
| Référence | 85,1 |
| **Lift@200** | **1,70** |

Un chiffre seul ne suffit pas : avec 1 409 clients, une partie du résultat peut être due à la chance. J'ai donc fait un **bootstrap** : 1 000 fois, retirer 1 409 clients avec remise, refaire la liste des 200, recalculer la référence sur le même tirage, et noter le lift.

Le piège ici : avec remise, un même client peut apparaître deux fois, avec le même index. Sans `reset_index(drop=True)`, la sélection des 200 compte des lignes en trop.

Résultat : l'intervalle de confiance à 95 % du lift est **[1,55 ; 1,83]**. Même la borne basse dépasse largement l'objectif de 1,2. Pour le même effort de 200 appels, le modèle trouve **environ 60 partants de plus** que des appels au hasard parmi les contrats mensuels.

## Ma référence était trop facile

C'est ici que j'aurais pu m'arrêter, fier de mon 1,70. Une relecture m'a posé la bonne question : **est-ce que quelqu'un, dans l'équipe de Mme Gagnon, appellerait vraiment des contrats mensuels au hasard ?** Non. Un analyste sans modèle trierait les contrats mensuels par ancienneté et appellerait les plus récents, car ce sont eux qui partent le plus. C'est un simple `ORDER BY tenure`.

J'ai donc mesuré des règles sans ML sur le même test, avec un bootstrap **apparié** (le modèle et la règle mesurés sur les mêmes clients à chaque tirage), puis sur 30 découpages différents du jeu de données, avec un modèle réentraîné à chaque fois :

| Référence sans ML | Partants sur 200 (test) | Lift du modèle (test) | IC 95 % | Lift moyen (30 découpages) | Le modèle gagne |
|---|---|---|---|---|---|
| Mensuels, au hasard | 85 | 1,70 | [1,55 ; 1,83] | 1,67 | 30 / 30 |
| Mensuels, ancienneté croissante | 125 | **1,16** | [1,03 ; 1,29] | 1,23 | 30 / 30 |
| Mensuels + fibre, ancienneté croissante | 134 | 1,08 | **[1,00 ; 1,16]** | 1,03 | 25 / 30 |
| Le modèle | 145 | — | — | — | — |

Un détail technique a compté : une règle comme « contrats mensuels » donne le même score à environ 1 000 clients. Lesquels entrent dans les 200 ? `nlargest` les départage selon l'ordre des lignes, donc le résultat change si on trie le fichier autrement. J'ai remplacé ce tirage par une **moyenne exacte** : les clients au-dessus du seuil entrent tous, et les places restantes sont partagées entre les ex aequo au prorata de leur taux de départ.

Ce tableau change la conclusion :

- face à la règle d'ancienneté, le modèle gagne **sur les 30 découpages**, mais avec environ 20 partants de plus, et non 60. Sur mon test, le lift est de **1,16 : sous mon propre critère de 1,2** ;
- face à la règle « mensuels + fibre + ancienneté », l'écart est minime : **4 partants de plus en moyenne**, le modèle perd 5 découpages sur 30, et l'intervalle de confiance touche 1,0. Avec mes hypothèses (150 $ par partant trouvé, voir plus bas), cela vaut environ **600 $ par campagne**. Je l'ai construite en connaissant déjà les résultats, ce qui la favorise un peu, mais trois colonnes et un tri font presque aussi bien que le modèle.

La leçon est la plus importante du projet : **le chiffre d'un modèle ne vaut que ce que vaut sa référence**. Une référence trop faible ne trompe pas seulement le lecteur : elle m'avait trompé moi aussi. Le cadrage disait « ce que l'équipe ferait sans modèle » ; j'aurais dû demander à l'équipe ce qu'elle fait vraiment, au lieu de le supposer.

Le modèle garde des avantages réels : une probabilité par client (utile pour décider du nombre d'appels, plus bas), un score à la demande quand un agent ouvre une fiche, et un réentraînement automatique si les comportements changent. Mais pour la liste des 200, honnêtement, **une règle métier bien choisie capture l'essentiel du gain**. Ma recommandation à Mme Gagnon serait donc : déployer la règle tout de suite, puisqu'elle ne coûte rien à maintenir, et ne garder le modèle que si ces quelque 600 $ par campagne paient son entretien, ou pour ce qu'une règle ne sait pas faire.

## Combien d'appels valent vraiment la peine ?

La limite de 200 appels vient de la taille de l'équipe. Mais faudrait-il en faire plus ? J'ai posé des hypothèses de travail : un appel coûte 25 $, il retient un vrai partant 30 % du temps, et un client retenu vaut 500 $. Un vrai partant trouvé vaut donc 150 $ en moyenne, et un appel est rentable dès que la probabilité de tomber sur un partant dépasse **25 / 150 = 16,7 %**.

En regardant la précision par tranche de 100 clients, du plus risqué au moins risqué (sur la validation) :

| Rang | 1–100 | 101–200 | 201–300 | 301–400 | 501–600 | 701–800 |
|---|---|---|---|---|---|---|
| Part de vrais partants | 76 % | 66 % | 56 % | 39 % | 28 % | 18 % |

La tranche 101–200 contient encore **66 %** de partants, quatre fois le seuil de rentabilité. La capacité actuelle est donc nettement **insuffisante**. Le profit est maximal vers 800 appels sur la validation (environ 30 900 $, contre 16 300 $ à 200 appels et 7 500 $ avec la référence).

Mais la courbe est très **plate** autour de l'optimum : 600 appels donnent déjà 30 150 $. Annoncer « 809 appels » serait une fausse précision. La bonne recommandation est une fourchette, et surtout un avertissement : **ces gains reposent sur deux hypothèses fragiles** (30 % de rétention, 500 $ par client). Avant d'embaucher, il faut les mesurer avec un groupe témoin.

## La calibration : quand ne rien faire est la bonne réponse

Si on veut calculer un profit client par client, il faut que « 70 % de risque » veuille vraiment dire « 7 sur 10 partent ». J'ai comparé le modèle brut à deux méthodes de calibration :

| | Brier | PR-AUC |
|---|---|---|
| Modèle brut | 0,1381 | 0,642 |
| Platt (sigmoïde) | 0,1381 | 0,642 |
| Isotonique | 0,1386 | 0,629 |

Aucune amélioration, et c'est logique :

- la régression logistique minimise la *log loss* à l'entraînement, ce qui la rend **déjà bien calibrée** : elle prévoit 26,1 % de départs, pour 26,5 % observés ;
- Platt applique une fonction croissante : il change les probabilités, **pas l'ordre** des clients ;
- l'isotonique est une fonction en escalier : des clients différents tombent sur la même marche, deviennent **ex aequo**, et la liste se dégrade.

Le modèle brut est resté. Savoir qu'une étape n'apporte rien, et pourquoi, fait aussi partie du travail.

## Ce que le modèle ne voit pas

Sur les 200 clients appelés, 58 ne seraient pas partis. Qui sont-ils ? En comparant les groupes :

| | Vrais partants appelés | Appelés « pour rien » |
|---|---|---|
| Contrat mensuel | 100 % | 100 % |
| Fibre optique | 95 % | 95 % |
| Paiement par chèque électronique | 85 % | 78 % |
| Ancienneté médiane | 7 mois | 8,5 mois |

Ils sont **indiscernables**. Ce n'est pas une faiblesse du modèle : c'est la limite des données. Ces clients ont le profil exact d'un partant, et un appel de fidélisation ne leur fait sans doute pas de mal.

Côté partants ratés, la majorité (139 sur 232) avait une probabilité supérieure à 0,30 : ils étaient simplement classés juste après la liste. Mais **61 départs** étaient de vraies surprises : des clients fidèles depuis 4 ans en médiane, souvent sous contrat et en prélèvement automatique. Rien dans les colonnes disponibles ne laissait prévoir leur départ. Pour les détecter, il faudrait d'**autres données** : appels au service client, plaintes, date de fin de contrat.

La conclusion est importante pour la suite : **le prochain gain viendra de meilleures données, pas d'un modèle plus complexe**.

## Du notebook à la production

Un notebook sert à explorer. Pour réentraîner le modèle chaque mois sans l'ouvrir, il faut du vrai code :

- un paquet Python (`src/telco_churn/`) géré avec **uv**, et une commande `uv run telco-train` qui entraîne le modèle, l'évalue et écrit le modèle (`model.joblib`) et ses métriques (`metrics.json`) ;
- **37 tests pytest**, dont des tests d'invariance : changer l'identifiant d'un client ne doit pas changer sa prédiction, et une catégorie jamais vue ne doit pas faire planter le modèle ;
- une **API FastAPI** avec deux routes : `/score` pour un client (quand l'agent ouvre sa fiche) et `/liste?k=200` pour la liste mensuelle.

L'API valide les entrées avec Pydantic avant qu'elles n'atteignent le modèle :

```python
class Client(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenure: int = Field(ge=0)
    Contract: Literal["Month-to-month", "One year", "Two year"]
    ...
```

Une ancienneté négative ou un contrat « Five year » reçoivent une erreur 422. À l'intérieur du pipeline, `OneHotEncoder(handle_unknown="ignore")` protège en plus contre une catégorie inconnue si le modèle est appelé sans passer par l'API. Ce sont deux couches de défense, pas une contradiction : la première protège le **contrat de l'API**, la seconde protège le **pipeline**.

Le reste de la chaîne tourne dans un homelab Kubernetes :

- **GitLab CI** : formatage et lint (ruff), tests, entraînement, puis une **barrière qualité** : si le modèle ne bat pas la meilleure règle sans ML (lift ≥ 1,0 sur le test et victoire sur au moins 60 % des 30 découpages), le pipeline s'arrête. Seulement ensuite viennent la version et l'image, construite avec Kaniko et publiée sur Docker Hub ;
- **semantic-release** : le numéro de version découle des messages de commit (`fix:` donne un patch, `feat:` une version mineure), et il n'est créé qu'**après** la barrière : un modèle refusé ne reçoit jamais de version ;
- **Kubernetes** : un Deployment avec sondes de santé et limites de ressources, exposé par un Service ;
- **OpenTelemetry** : chaque appel à `/score` produit une trace visible dans Grafana.

## Les erreurs qui m'ont le plus appris

Cette partie n'apparaît jamais dans les tutoriels, et c'est pourtant là que j'ai le plus progressé.

- **Le noyau Jupyter qui ment.** J'avais corrigé une liste de colonnes dans `model.py`, relancé toutes les cellules… et le notebook affichait toujours l'ancienne version. Python garde un module importé en mémoire : sans redémarrer le noyau, il ne relit pas le fichier. Depuis, chaque notebook livré passe par *Restart → Run All*.
- **Le jeton « Guest ».** semantic-release échouait avec un 403 au moment de pousser le commit de version. Deux causes : sans configuration, l'outil se croyait sur GitHub et ignorait mon jeton GitLab ; et le jeton avait le rôle *Guest*, qui ne peut pas pousser sur une branche protégée.
- **Huit espaces au lieu de quatre.** Dans le YAML de la CI, une ligne trop indentée a été fusionnée avec la précédente. Résultat : `apt-get` a reçu une option de `pip`. L'éditeur de pipeline de GitLab, qui montre les commandes interprétées, l'aurait révélé tout de suite.
- **Le lockfile désynchronisé.** semantic-release modifiait la version dans `pyproject.toml`, mais pas dans `uv.lock`. La construction de l'image, en mode `--locked`, refusait alors de continuer.
- **Le port 80 contre 8000.** Le pod écoute sur 8000, mais le Service l'expose sur 80. Mon `curl` sur `:8000` attendait indéfiniment, en silence à cause de l'option `-s`. Depuis, je teste toujours avec `-m 5 -v`.

## Et maintenant ?

Le projet fonctionne de bout en bout, mais il reste des étapes pour qu'il soit vraiment exploitable :

- une **référence validée avec l'équipe** : lui demander comment elle choisit ses appels aujourd'hui ;
- un **déploiement GitOps** avec ArgoCD, et un registre de modèles (MLflow) pour comparer chaque candidat au modèle en production avant de le promouvoir ;
- des **métriques applicatives** dans Prometheus et un **test de charge** ;
- une **surveillance de la dérive** des données d'entrée.

Si je ne devais retenir que deux leçons : **partir de la décision, pas du modèle**, et **se mesurer à la meilleure règle simple, pas à la plus faible**. La question « quels 200 clients appeler ? » a guidé chaque choix, du nettoyage d'une colonne jusqu'à l'endpoint `/liste`. Le modèle final est une simple régression logistique. Ce qui fait la valeur du projet, c'est tout ce qu'il y a autour.

---

*Données : IBM Telco Customer Churn (Apache-2.0). Mme Gagnon est un personnage fictif. Code : [github.com/mirecloud/telco-churn](https://github.com/mirecloud/telco-churn).*
