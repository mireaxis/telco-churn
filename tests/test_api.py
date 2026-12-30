import json
import os
from pathlib import Path

os.environ["OTEL_SDK_DISABLED"] = "true"

import pytest
from fastapi.testclient import TestClient

from telco_churn.api import app, charger
from telco_churn.data import split_data
from telco_churn.model import construire_logistique
from telco_churn.train import ecrire_modele

CSV = Path(__file__).resolve().parents[1] / "data/raw/Telco-Customer-Churn.csv"


@pytest.fixture(scope="module")
def artefacts(df, tmp_path_factory):
    """Un vrai modèle et sa fiche, écrits comme le fait train.py (la CI n'a pas d'artifacts/)."""
    X_train, _, _, y_train, _, _ = split_data(df, seed=42)
    modele = construire_logistique().fit(X_train, y_train.eq("Yes").astype(int))
    dossier = tmp_path_factory.mktemp("artifacts")
    ecrire_modele(modele, X_train, CSV, dossier)
    return dossier


@pytest.fixture
def client(artefacts, monkeypatch):
    monkeypatch.setenv("TELCO_ARTIFACTS", str(artefacts))
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_KEY_REQUISE", raising=False)
    # « with » lance le cycle de vie : le modèle est chargé comme en production
    with TestClient(app) as c:
        yield c


@pytest.fixture
def exemples(df):
    return df.drop(columns=["Churn"]).head(3).to_dict(orient="records")


def test_sondes(client):
    assert client.get("/health/live").status_code == 200
    pret = client.get("/health/ready")
    assert pret.status_code == 200
    assert len(pret.json()["modele"]) == 12


def test_version_donne_l_empreinte(client, artefacts):
    meta = json.loads((artefacts / "meta.json").read_text("utf-8"))
    assert client.get("/version").json()["modele_sha256"] == meta["modele_sha256"]


def test_score_valide(client, exemples):
    response = client.post("/score", json=exemples[0])
    assert response.status_code == 200
    resultat = response.json()
    assert resultat["customerID"] == exemples[0]["customerID"]
    assert 0 <= resultat["proba"] <= 1


@pytest.mark.parametrize(
    ("champ", "valeur"),
    [("tenure", -1), ("Contract", "Five year"), ("Partner", "Peut-être")],
)
def test_valeur_invalide_refusee(client, exemples, champ, valeur):
    invalide = {**exemples[0], champ: valeur}
    assert client.post("/score", json=invalide).status_code == 422


def test_liste_top_k(client, exemples):
    response = client.post("/liste?k=2", json=exemples)
    assert response.status_code == 200
    probabilites = [p["probabilite_depart"] for p in response.json()["predictions"]]
    assert len(probabilites) == 2
    assert probabilites == sorted(probabilites, reverse=True)


def test_liste_vide(client):
    response = client.post("/liste?k=2", json=[])
    assert response.status_code == 200
    assert response.json()["predictions"] == []


def test_k_invalide(client, exemples):
    assert client.post("/liste?k=0", json=exemples).status_code == 422


def test_metrics_compte_les_requetes(client, exemples):
    client.post("/score", json=exemples[0])
    texte = client.get("/metrics").text
    assert (
        'churn_http_duree_seconds_count{code="200",methode="POST",route="/score"}'
        in texte
    )
    assert "churn_derive_echantillon" in texte


def test_cle_api_exigee(client, exemples, monkeypatch):
    monkeypatch.setenv("API_KEY", "cle-de-test")
    assert client.post("/score", json=exemples[0]).status_code == 401
    mauvaise = {"X-API-Key": "autre"}
    assert client.post("/score", json=exemples[0], headers=mauvaise).status_code == 401
    bonne = {"X-API-Key": "cle-de-test"}
    assert client.post("/score", json=exemples[0], headers=bonne).status_code == 200


def test_cle_requise_mais_absente(client, exemples, monkeypatch):
    monkeypatch.setenv("API_KEY_REQUISE", "true")
    assert client.post("/score", json=exemples[0]).status_code == 503


def test_modele_modifie_refuse(artefacts, tmp_path):
    for nom in ("model.joblib", "meta.json"):
        (tmp_path / nom).write_bytes((artefacts / nom).read_bytes())
    with (tmp_path / "model.joblib").open("ab") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError, match="ne correspond pas"):
        charger(tmp_path)
