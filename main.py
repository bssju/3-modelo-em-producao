"""API local para predição, com validação de entrada e identificação da versão."""
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from model import ROOT, predict_prices, validate_frame

logger = logging.getLogger(__name__)
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(ROOT / "models/model.joblib")))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = None
    try:
        # Carregar apenas artefatos produzidos pelo próprio treinamento.
        app.state.bundle = joblib.load(MODEL_PATH)
        assert {"pipeline", "schema", "metadata"} <= app.state.bundle.keys()
    except Exception:
        logger.exception("Não foi possível carregar o modelo local.")
        app.state.bundle = None
    yield


app = FastAPI(title="House Prices API", lifespan=lifespan)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict[str, Any]


def get_bundle():
    if app.state.bundle is None:
        raise HTTPException(503, "Modelo não carregado. Execute o treinamento.")
    return app.state.bundle


@app.get("/")
def root():
    return {"message": "API House Prices. Consulte /docs e /schema."}


@app.get("/health")
def health():
    bundle = get_bundle()
    return {"model_loaded": True, **bundle["metadata"]}


@app.get("/schema")
def schema():
    bundle = get_bundle()
    return bundle["schema"]


@app.post("/predict")
def predict(request: PredictRequest):
    bundle = get_bundle()
    # Rejeita listas, objetos aninhados e tipos não escalares.
    if any(not isinstance(value, (str, int, float, type(None))) for value in request.features.values()):
        raise HTTPException(422, "Os campos devem conter valores escalares ou null.")
    try:
        frame = validate_frame(pd.DataFrame([request.features]), bundle["schema"])
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    try:
        price = float(predict_prices(bundle["pipeline"], frame)[0])
    except Exception:
        logger.exception("Falha na inferência.")
        raise HTTPException(500, "Falha na inferência.")
    return {
        "predicted_price_usd": round(price, 2),
        "model_version": bundle["metadata"]["model_version"],
        "run_id": bundle["metadata"]["run_id"],
    }
