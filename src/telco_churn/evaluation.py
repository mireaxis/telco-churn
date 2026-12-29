import numpy as np
import pandas as pd

from telco_churn.data import split_data
from telco_churn.model import construire_logistique
from telco_churn.reference import REGLES


def metriques_top_k(y_true, selection):
    k = len(selection)

    vp = (y_true.loc[selection] == "Yes").sum()
    total_positifs = (y_true == "Yes").sum()

    return {
        "VP": int(vp),
        "precision@k": float(vp / k) if k > 0 else 0.0,
        "recall@k": float(vp / total_positifs) if total_positifs > 0 else 0.0,
    }


def vp_attendu(y, score, k):
    """Nombre moyen de vrais partants parmi les k meilleurs scores.

    y : 0/1. Les clients strictement au-dessus du seuil entrent tous ; les
    places restantes sont partagées entre les ex aequo au seuil, au prorata
    de leur taux de partants. C'est la moyenne exacte de tous les tirages
    possibles, sans simulation, et elle ne dépend pas de l'ordre des lignes.
    """
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    if k >= len(y):
        return float(y.sum())

    seuil = np.partition(score, len(score) - k)[len(score) - k]
    surs = score > seuil
    frontiere = score == seuil
    places = k - surs.sum()

    return float(y[surs].sum() + places * y[frontiere].mean())


def lifts_bootstrap(y, proba, scores_regles, k=200, n=1000, seed=42):
    """Intervalle de confiance à 95 % du lift du modèle contre chaque règle.

    Mesure le hasard de l'échantillon de test (le modèle ne change pas).
    Tirages appariés : modèle et règle sont mesurés sur les mêmes clients,
    sinon on ajouterait le bruit de deux échantillons différents.
    """
    y = np.asarray(y, dtype=float)
    proba = np.asarray(proba, dtype=float)
    regles = {nom: np.asarray(s, dtype=float) for nom, s in scores_regles.items()}
    rng = np.random.default_rng(seed)
    tirages = {nom: [] for nom in regles}

    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vp_modele = vp_attendu(y[i], proba[i], k)
        for nom, score in regles.items():
            tirages[nom].append(vp_modele / vp_attendu(y[i], score[i], k))

    return {
        nom: [float(b) for b in np.quantile(valeurs, [0.025, 0.975])]
        for nom, valeurs in tirages.items()
    }


def evaluation_repetee(df, k=200, n=30):
    """Rejoue découpage + entraînement n fois : un seul découpage peut flatter.

    Mesure le hasard du découpage (un modèle différent à chaque fois).
    Une ligne par seed, une colonne pour le modèle et une par règle (VP attendus).
    """
    lignes = []
    for seed in range(n):
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, seed=seed)
        X = pd.concat([X_train, X_val])
        y = pd.concat([y_train, y_val]).eq("Yes").astype(int)
        cible = y_test.eq("Yes").astype(int)

        proba = construire_logistique().fit(X, y).predict_proba(X_test)[:, 1]

        ligne = {"modele": vp_attendu(cible, proba, k)}
        for nom, regle in REGLES.items():
            ligne[nom] = vp_attendu(cible, regle(X_test), k)
        lignes.append(ligne)

    return pd.DataFrame(lignes)
