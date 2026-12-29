"""Règles métier sans apprentissage automatique : les vraies rivales du modèle.

Chaque règle renvoie un score par client : plus il est haut, plus on appelle tôt.
Les ex aequo sont départagés par evaluation.vp_attendu (moyenne exacte).
"""

import pandas as pd

MENSUEL = "Month-to-month"
FIBRE = "Fiber optic"
BONUS = 1000.0  # plus grand que toute ancienneté (max 72 mois)


def regle_mensuel(X: pd.DataFrame) -> pd.Series:
    """Pratique actuelle : contrats mensuels, sans autre ordre."""
    return X["Contract"].eq(MENSUEL).astype(float)


def regle_mensuel_anciennete(X: pd.DataFrame) -> pd.Series:
    """Contrats mensuels, les plus récents d'abord (un simple ORDER BY tenure)."""
    return X["Contract"].eq(MENSUEL) * BONUS - X["tenure"]


def regle_mensuel_fibre_anciennete(X: pd.DataFrame) -> pd.Series:
    """Contrats mensuels avec fibre optique, les plus récents d'abord."""
    cible = X["Contract"].eq(MENSUEL) & X["InternetService"].eq(FIBRE)
    return cible * BONUS - X["tenure"]


REGLES = {
    "mensuel": regle_mensuel,
    "mensuel_anciennete": regle_mensuel_anciennete,
    "mensuel_fibre_anciennete": regle_mensuel_fibre_anciennete,
}


def liste_reference(X, k=200, seed=42):
    """Conservée pour les notebooks : un tirage au hasard parmi les mensuels."""
    candidats = X[X["Contract"] == MENSUEL]

    selection = candidats.sample(n=min(k, len(candidats)), random_state=seed)

    return selection.index
