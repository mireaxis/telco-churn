"""Entraîne le modèle et le mesure. Ne décide rien : c'est le rôle de gate.py."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

from telco_churn.data import load_data, split_data
from telco_churn.derive import profil_reference
from telco_churn.evaluation import (
    evaluation_repetee,
    lifts_bootstrap,
    metriques_top_k,
    vp_attendu,
)
from telco_churn.model import construire_logistique
from telco_churn.reference import REGLES

DONNEES = Path("data/raw/Telco-Customer-Churn.csv")


def empreinte(chemin: Path) -> str:
    """SHA256 d'un fichier : relie le modèle aux données et au binaire exacts."""
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def ecrire_json(chemin: Path, contenu: dict) -> None:
    texte = json.dumps(contenu, indent=4, allow_nan=False, ensure_ascii=False)
    chemin.write_text(texte + "\n", encoding="utf-8")


def ecrire_modele(modele, X: pd.DataFrame, donnees: Path, sortie: Path) -> dict:
    """model.joblib + meta.json : l'API refuse un modèle qui ne correspond pas à sa fiche."""
    sortie.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, sortie / "model.joblib")
    meta = {
        "modele_sha256": empreinte(sortie / "model.joblib"),
        "donnees_sha256": empreinte(donnees),
        "commit": os.getenv("CI_COMMIT_SHA", "local"),
        "scikit_learn": sklearn.__version__,
        # Profil des données d'entraînement : la référence pour mesurer la dérive
        "profil": profil_reference(X),
    }
    ecrire_json(sortie / "meta.json", meta)
    return meta


def entrainer(
    donnees: Path, sortie: Path, k: int = 200, seed: int = 42, n_decoupages: int = 30
) -> dict:
    # 1. Chargement et découpage
    df = load_data(donnees)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, seed=seed)

    # 2. Entraînement final sur train + validation
    X_final = pd.concat([X_train, X_val])
    y_final = pd.concat([y_train, y_val]).eq("Yes").astype(int)
    modele = construire_logistique().fit(X_final, y_final)

    # 3. Évaluation sur le test, une seule fois
    proba = pd.Series(modele.predict_proba(X_test)[:, 1], index=X_test.index)
    y = y_test.eq("Yes").astype(int)

    metriques = metriques_top_k(y_test, proba.nlargest(k).index)
    metriques["ROC-AUC"] = float(roc_auc_score(y, proba))
    metriques["PR-AUC"] = float(average_precision_score(y, proba))

    # 4. Les rivales sans ML, sur le même test
    vp_modele = vp_attendu(y, proba, k)
    scores = {nom: regle(X_test) for nom, regle in REGLES.items()}
    ic = lifts_bootstrap(y, proba, scores, k=k, seed=seed)
    repetee = evaluation_repetee(df, k=k, n=n_decoupages)

    regles = {}
    for nom, score in scores.items():
        vp_regle = vp_attendu(y, score, k)
        regles[nom] = {
            "VP": vp_regle,
            "lift": vp_modele / vp_regle,
            "ic95": ic[nom],
            "lift_moyen_decoupages": float((repetee.modele / repetee[nom]).mean()),
            "taux_victoire": float((repetee.modele > repetee[nom]).mean()),
        }
    meilleure = max(regles, key=lambda nom: regles[nom]["VP"])

    metriques["regles"] = regles
    metriques["meilleure_regle"] = meilleure
    # Compatibilité : l'ancienne référence (mensuels au hasard)
    metriques["reference"] = regles["mensuel"]["VP"]
    metriques["Lift@200"] = regles["mensuel"]["lift"]

    # 5. Fiche : de quoi retrouver exactement ce modèle
    metriques["k"] = k
    metriques["seed"] = seed
    metriques["n_decoupages"] = n_decoupages
    metriques["donnees_sha256"] = empreinte(donnees)
    metriques["sklearn"] = sklearn.__version__

    ecrire_modele(modele, X_final, donnees, sortie)
    ecrire_json(sortie / "metrics.json", metriques)

    return metriques


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entraîne et mesure le modèle de départ client."
    )
    parser.add_argument("--donnees", type=Path, default=DONNEES, help="CSV d'entrée")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts"), help="dossier de sortie"
    )
    parser.add_argument("--k", type=int, default=200, help="nombre d'appels")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    metriques = entrainer(args.donnees, args.output, k=args.k, seed=args.seed)

    print(json.dumps(metriques, indent=4, ensure_ascii=False))
    print(f"model.joblib, meta.json et metrics.json écrits dans {args.output}/")


if __name__ == "__main__":
    main()
