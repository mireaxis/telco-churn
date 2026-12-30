"""Barrière qualité : lit metrics.json et configs/gate.toml, puis accepte ou refuse.

Code de sortie 0 = accepté, 1 = refusé. La CI s'arrête au premier refus.
"""

import argparse
import json
import sys
import tomllib
from pathlib import Path


def verifier(metriques: dict, seuils: dict) -> list[str]:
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

    return echecs


def main() -> None:
    parser = argparse.ArgumentParser(description="Barrière qualité du modèle.")
    parser.add_argument(
        "--metriques", type=Path, default=Path("artifacts/metrics.json")
    )
    parser.add_argument("--config", type=Path, default=Path("configs/gate.toml"))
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

    echecs = verifier(metriques, seuils)
    if echecs:
        print("ÉCHEC : modèle refusé")
        for echec in echecs:
            print(f"  - {echec}")
        sys.exit(1)
    print("Modèle accepté")


if __name__ == "__main__":
    main()
