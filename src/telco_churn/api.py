import hashlib
import hmac
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import fastapi
import joblib
import pandas as pd
from fastapi import Depends, Header, HTTPException, Query, Request, Response
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from telco_churn.derive import FenetreDerive

OuiNon = Literal["Yes", "No"]
OptionInternet = Literal["Yes", "No", "No internet service"]


class Client(BaseModel):
    """Contrat de l'API : toute valeur hors liste reçoit une erreur 422."""

    model_config = ConfigDict(extra="forbid")

    customerID: str = Field(max_length=64)
    gender: Literal["Male", "Female"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: OuiNon
    Dependents: OuiNon
    tenure: int = Field(ge=0)
    PhoneService: OuiNon
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: OptionInternet
    OnlineBackup: OptionInternet
    DeviceProtection: OptionInternet
    TechSupport: OptionInternet
    StreamingTV: OptionInternet
    StreamingMovies: OptionInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: OuiNon
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# --- Métriques Prometheus ---

DUREE = Histogram(
    "churn_http_duree_seconds",
    "Durée des requêtes",
    ["route", "methode", "code"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.3, 0.5, 1, 2.5, 5),
)
PROBABILITE = Histogram(
    "churn_probabilite",
    "Probabilités de départ renvoyées",
    buckets=[i / 10 for i in range(1, 11)],
)
PSI = Gauge("churn_psi", "Dérive (PSI) par variable d'entrée", ["variable"])
FENETRE = Gauge("churn_derive_echantillon", "Clients dans la fenêtre de dérive")
MODELE = Gauge("churn_modele_info", "Modèle servi", ["modele_sha256", "commit"])


# --- Chargement du modèle ---


def charger(dossier: Path):
    """Refuse de démarrer si le modèle ne correspond pas à sa fiche."""
    meta = json.loads((dossier / "meta.json").read_text("utf-8"))
    chemin = dossier / "model.joblib"
    empreinte = hashlib.sha256(chemin.read_bytes()).hexdigest()
    if empreinte != meta["modele_sha256"]:
        raise RuntimeError("model.joblib ne correspond pas à meta.json")
    return joblib.load(chemin), meta


@asynccontextmanager
async def cycle_de_vie(app: fastapi.FastAPI):
    dossier = Path(os.getenv("TELCO_ARTIFACTS", "artifacts"))
    app.state.modele, app.state.meta = charger(dossier)
    app.state.fenetre = FenetreDerive(app.state.meta["profil"])
    MODELE.labels(app.state.meta["modele_sha256"], app.state.meta["commit"]).set(1)
    yield


app = fastapi.FastAPI(title="Telco Churn", lifespan=cycle_de_vie)


@app.middleware("http")
async def mesurer(request: Request, call_next):
    debut = time.perf_counter()
    code = 500
    try:
        reponse = await call_next(request)
        code = reponse.status_code
        return reponse
    finally:
        # Le gabarit de route, jamais l'URL brute : sinon la cardinalité explose.
        route = getattr(request.scope.get("route"), "path", "inconnue")
        DUREE.labels(route, request.method, str(code)).observe(
            time.perf_counter() - debut
        )


# --- OpenTelemetry (OTEL_SERVICE_NAME vient du Deployment) ---

if (
    os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    and os.getenv("OTEL_SDK_DISABLED", "false").lower() != "true"
):
    provider = TracerProvider(resource=Resource.create())
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app)


# --- Accès ---


def verifier_cle(x_api_key: str = Header(default="")) -> None:
    attendue = os.getenv("API_KEY", "")
    if not attendue:
        # En production, API_KEY_REQUISE=true : pas de clé = refus, jamais ouvert.
        if os.getenv("API_KEY_REQUISE", "false").lower() == "true":
            raise HTTPException(503, "API_KEY absente de la configuration")
        return
    if not hmac.compare_digest(x_api_key.encode(), attendue.encode()):
        raise HTTPException(401, "Clé d'API invalide")


# --- Routes ---


@app.get("/health/live")
def vivant():
    return {"status": "ok"}


@app.get("/health/ready")
def pret(request: Request):
    # Le serveur n'accepte de trafic qu'après cycle_de_vie : le modèle est chargé.
    return {"status": "ok", "modele": request.app.state.meta["modele_sha256"][:12]}


@app.get("/version")
def version(request: Request):
    meta = request.app.state.meta
    return {c: meta[c] for c in ("modele_sha256", "donnees_sha256", "commit")}


@app.get("/metrics")
def metriques(request: Request):
    fenetre = request.app.state.fenetre
    FENETRE.set(len(fenetre))
    for variable, valeur in fenetre.psi().items():
        PSI.labels(variable).set(valeur)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def predire(request: Request, clients: list[Client]) -> pd.DataFrame:
    lignes = [c.model_dump() for c in clients]
    df = pd.DataFrame(lignes)
    df["probabilite_depart"] = request.app.state.modele.predict_proba(df)[:, 1]
    for p in df["probabilite_depart"]:
        PROBABILITE.observe(p)
    request.app.state.fenetre.ajouter(lignes)
    return df


@app.post("/score", dependencies=[Depends(verifier_cle)])
def score(request: Request, data: Client):
    df = predire(request, [data])
    return {
        "customerID": data.customerID,
        "proba": float(df["probabilite_depart"].iloc[0]),
    }


@app.post("/liste", dependencies=[Depends(verifier_cle)])
def liste(request: Request, data: list[Client], k: int = Query(200, ge=1, le=200)):
    if not data:
        return {"nombre_selectionnes": 0, "predictions": []}
    df = predire(request, data)
    selection = df.nlargest(k, "probabilite_depart")
    colonnes = ["customerID", "probabilite_depart"]
    return {
        "nombre_selectionnes": len(selection),
        "predictions": selection[colonnes].to_dict(orient="records"),
    }
