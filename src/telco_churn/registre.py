"""Registre MLflow : récupérer, enregistrer et promouvoir un modèle.

Alias : « production » (servi aujourd'hui) et « precedent » (retour arrière).
Variables : MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME, MLFLOW_TRACKING_PASSWORD.
Ce module n'est utilisé que par la CI (groupe uv « registre ») : l'image servie
n'embarque pas MLflow.
"""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

NOM = "telco-churn"
EXPERIENCE = "telco-churn"


def version_de(client: MlflowClient, alias: str):
    """None seulement si le modèle ou l'alias n'existe pas ; sinon l'erreur remonte."""
    try:
        modele = client.get_registered_model(NOM)
    except MlflowException as e:
        if e.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise
    numero = modele.aliases.get(alias)
    return client.get_model_version(NOM, str(numero)) if numero else None


def recuperer(client: MlflowClient, alias: str, dest: Path) -> None:
    version = version_de(client, alias)
    if version is None:
        print(f"Aucun modèle avec l'alias « {alias} » (normal la première fois).")
        return
    with tempfile.TemporaryDirectory() as tmp:
        source = mlflow.artifacts.download_artifacts(
            run_id=version.run_id, artifact_path="modele", dst_path=tmp
        )
        shutil.copytree(source, dest, dirs_exist_ok=True)
    print(f"Version {version.version} récupérée dans {dest}/")


def metriques_simples(metriques: dict) -> dict[str, float]:
    """Les nombres de metrics.json, avec des noms acceptés par MLflow."""
    simples = {
        nom.replace("@", "_at_"): float(valeur)
        for nom, valeur in metriques.items()
        if isinstance(valeur, int | float) and nom not in ("k", "seed")
    }
    for nom, regle in metriques["regles"].items():
        simples[f"lift_{nom}"] = float(regle["lift"])
        simples[f"lift_moyen_{nom}"] = float(regle["lift_moyen_decoupages"])
        simples[f"victoires_{nom}"] = float(regle["taux_victoire"])
    return simples


def creer_si_absent(client: MlflowClient) -> None:
    try:
        client.get_registered_model(NOM)
    except MlflowException as e:
        if e.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        client.create_registered_model(NOM)


def enregistrer(client: MlflowClient, artifacts: Path, image: str) -> str:
    metriques = json.loads((artifacts / "metrics.json").read_text("utf-8"))
    meta = json.loads((artifacts / "meta.json").read_text("utf-8"))

    mlflow.set_experiment(EXPERIENCE)
    with mlflow.start_run(run_name=image.rsplit(":", 1)[-1]) as run:
        mlflow.log_params(
            {
                "k": metriques["k"],
                "seed": metriques["seed"],
                "meilleure_regle": metriques["meilleure_regle"],
            }
        )
        mlflow.log_metrics(metriques_simples(metriques))
        mlflow.set_tags(
            {
                "commit": meta["commit"],
                "donnees_sha256": meta["donnees_sha256"],
                "modele_sha256": meta["modele_sha256"],
                "image": image,
            }
        )
        mlflow.log_artifacts(str(artifacts), artifact_path="modele")
        run_id = run.info.run_id
        source = mlflow.get_artifact_uri("modele")

    creer_si_absent(client)
    tags = {"image": image, "modele_sha256": meta["modele_sha256"]}
    version = client.create_model_version(NOM, source, run_id, tags=tags)
    return str(version.version)


def promouvoir(client: MlflowClient, numero: str) -> None:
    actuelle = version_de(client, "production")
    if actuelle is not None and str(actuelle.version) != numero:
        client.set_registered_model_alias(NOM, "precedent", str(actuelle.version))
    client.set_registered_model_alias(NOM, "production", numero)
    print(f"Version {numero} : alias « production ».")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)

    r = actions.add_parser("recuperer")
    r.add_argument("--alias", default="production")
    r.add_argument("--dest", type=Path, default=Path("production"))

    e = actions.add_parser("enregistrer")
    e.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    e.add_argument("--image", required=True)
    e.add_argument("--sortie", type=Path, default=Path("MODEL_VERSION.txt"))

    q = actions.add_parser("promouvoir")
    q.add_argument("--version", required=True)

    args = p.parse_args()
    if not os.getenv("MLFLOW_TRACKING_URI"):
        p.error("MLFLOW_TRACKING_URI est vide : refus d'écrire dans un registre local.")

    client = MlflowClient()
    if args.action == "recuperer":
        recuperer(client, args.alias, args.dest)
    elif args.action == "enregistrer":
        numero = enregistrer(client, args.artifacts, args.image)
        args.sortie.write_text(numero, encoding="utf-8")
        print(f"Modèle enregistré : {NOM} version {numero}")
    else:
        promouvoir(client, args.version)


if __name__ == "__main__":
    main()
