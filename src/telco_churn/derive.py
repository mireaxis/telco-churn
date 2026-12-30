"""Dérive des données d'entrée : PSI entre l'entraînement et les requêtes récentes."""

import threading
from collections import deque

import numpy as np
import pandas as pd

from telco_churn.model import CATEGORIELLES, NUMERIQUES

EPSILON = 1e-4


def profil_reference(X: pd.DataFrame, n_classes: int = 10) -> dict:
    """Résumé des données d'entraînement, sauvegardé à côté du modèle (meta.json)."""
    profil = {}
    for nom in NUMERIQUES:
        q = np.quantile(X[nom], np.linspace(0, 1, n_classes + 1)[1:-1])
        bornes = [float(b) for b in np.unique(q)]
        profil[nom] = {"bornes": bornes, "parts": _parts_num(X[nom], bornes)}
    for nom in CATEGORIELLES:
        parts = X[nom].astype(str).value_counts(normalize=True)
        profil[nom] = {"parts": {c: float(p) for c, p in parts.items()}}
    return profil


def _parts_num(valeurs, bornes) -> list[float]:
    classes = np.searchsorted(bornes, np.asarray(valeurs, dtype=float), side="right")
    comptes = np.bincount(classes, minlength=len(bornes) + 1)
    return [float(c) for c in comptes / comptes.sum()]


def _psi(attendu, observe) -> float:
    a = np.clip(np.asarray(attendu, dtype=float), EPSILON, None)
    o = np.clip(np.asarray(observe, dtype=float), EPSILON, None)
    return float(np.sum((o - a) * np.log(o / a)))


def calculer_psi(profil: dict, X: pd.DataFrame) -> dict[str, float]:
    """PSI par variable. Repère courant : < 0,1 stable, > 0,25 dérive forte."""
    resultat = {}
    for nom, ref in profil.items():
        if "bornes" in ref:
            resultat[nom] = _psi(ref["parts"], _parts_num(X[nom], ref["bornes"]))
        else:
            observe = X[nom].astype(str).value_counts(normalize=True).to_dict()
            classes = sorted(set(ref["parts"]) | set(observe))
            resultat[nom] = _psi(
                [ref["parts"].get(c, 0.0) for c in classes],
                [observe.get(c, 0.0) for c in classes],
            )
    return resultat


class FenetreDerive:
    """Garde les derniers clients reçus, en mémoire, sans leur identifiant."""

    def __init__(self, profil: dict, taille: int = 5000, minimum: int = 500):
        self.profil = profil
        self.minimum = minimum
        self._lignes: deque = deque(maxlen=taille)
        self._verrou = threading.Lock()

    def ajouter(self, clients: list[dict]) -> None:
        colonnes = NUMERIQUES + CATEGORIELLES
        with self._verrou:
            self._lignes.extend({c: client[c] for c in colonnes} for client in clients)

    def __len__(self) -> int:
        return len(self._lignes)

    def psi(self) -> dict[str, float]:
        """Vide tant que l'échantillon est trop petit pour être fiable."""
        with self._verrou:
            lignes = list(self._lignes)
        if len(lignes) < self.minimum:
            return {}
        return calculer_psi(self.profil, pd.DataFrame(lignes))
