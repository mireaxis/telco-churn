# --- Étape 1 : construire l'environnement avec uv ---
FROM ghcr.io/astral-sh/uv:0.13.3-python3.12-trixie-slim AS construction
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Dépendances seules : couche en cache tant que uv.lock ne change pas
COPY pyproject.toml uv.lock ./
RUN uv sync --no-dev --locked --no-install-project

# Notre package
COPY README.md ./
COPY src/ ./src/
RUN uv sync --no-dev --locked --no-editable

# --- Étape 2 : image servie, sans uv ni code source ---
FROM python:3.12-slim-trixie
WORKDIR /app
COPY --from=construction /app/.venv /app/.venv
# Le modèle validé par la barrière (model.joblib + meta.json), copié par la CI
COPY artifacts/ ./artifacts/
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
# Même UID que le securityContext du Deployment (namespace « restricted »)
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "telco_churn.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
