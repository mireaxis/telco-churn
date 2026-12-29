import numpy as np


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
