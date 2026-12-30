"""Barrière qualité : lit metrics.json et configs/gate.toml, puis accepte ou refuse.

Code de sortie 0 = accepté, 1 = refusé. La CI s'arrête au premier refus.
Si un modèle de production est fourni (dossier --production), le candidat
doit aussi ne pas perdre plus de partants que lui, sur le même jeu de test.
"""

import argparse
import json
import sys
import tomllib
from pathlib import Path

import joblib

from telco_churn.data import load_data, split_data
from telco_churn.evaluation import vp_attendu
from telco_churn.train import DONNEES


def verifier(
    metriques: dict, seuils: dict, vp_production: float | None = None
) -> list[str]:
    """Renvoie la liste des critères échoués (vide = modèle accepté)."""
    meilleure = metriques["meilleure_regle"]
    regle = metriques["regles"][meilleure]
    echecs = []

    if regle["lift"] < seuils["lift_min_meilleure_regle"]:
        echecs.append(
            f"lift contre {meilleure} = {regle['lift']:.3f} < {seuils['lift_min_meilleure_regle']}"
        )
    if regle["taux_victoire"] < seuils["taux_victoire_min"]:
        echecs.append(
            f"victoires contre {meilleure} = {regle['taux_victoire']:.0%} < {seuils['taux_victoire_min']:.0%}"
        )
    if metriques["ROC-AUC"] < seuils["roc_auc_min"]:
        echecs.append(f"ROC-AUC = {metriques['ROC-AUC']:.3f} < {seuils['roc_auc_min']}")
    if vp_production is not None:
        minimum = vp_production - seuils["perte_max_vs_production"]
        if metriques["VP"] < minimum:
            echecs.append(
                f"production : {metriques['VP']} partants < {minimum:.1f} "
                f"(production {vp_production:.1f} - {seuils['perte_max_vs_production']})"
            )

    return echecs


def vp_du_modele(chemin: Path, donnees: Path, k: int, seed: int) -> float:
    """Rejoue le modèle en production sur le jeu de test du candidat."""
    _, _, X_test, _, _, y_test = split_data(load_data(donnees), seed=seed)
    proba = joblib.load(chemin).predict_proba(X_test)[:, 1]
    return vp_attendu(y_test.eq("Yes").astype(int), proba, k)


def main() -> None:
    parser = argparse.ArgumentParser(description="Barrière qualité du modèle.")
    parser.add_argument(
        "--metriques", type=Path, default=Path("artifacts/metrics.json")
    )
    parser.add_argument("--config", type=Path, default=Path("configs/gate.toml"))
    parser.add_argument(
        "--production",
        type=Path,
        default=Path("production"),
        help="dossier du modèle en production (absent = comparaison sautée)",
    )
    parser.add_argument("--donnees", type=Path, default=DONNEES)
    args = parser.parse_args()

    metriques = json.loads(args.metriques.read_text(encoding="utf-8"))
    seuils = tomllib.loads(args.config.read_text(encoding="utf-8"))

    meilleure = metriques["meilleure_regle"]
    regle = metriques["regles"][meilleure]
    print(
        f"Meilleure règle sans ML : {meilleure} ({regle['VP']:.1f} partants sur {metriques['k']})"
    )
    print(
        f"Modèle : {metriques['VP']} partants, lift {regle['lift']:.3f}, IC 95 % {regle['ic95']}"
    )

    vp_production = None
    modele_production = args.production / "model.joblib"
    if modele_production.exists():
        vp_production = vp_du_modele(
            modele_production, args.donnees, metriques["k"], metriques["seed"]
        )
        print(f"Production : {vp_production:.1f} partants sur le même test")
    else:
        print("Aucun modèle en production : comparaison sautée.")

    echecs = verifier(metriques, seuils, vp_production)
    if echecs:
        print("ÉCHEC : modèle refusé")
        for echec in echecs:
            print(f"  - {echec}")
        sys.exit(1)
    print("Modèle accepté")


if __name__ == "__main__":
    main()
