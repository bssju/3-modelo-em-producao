"""Contrato de entrada e pipeline de predição de preços."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from preprocessing import HousePreprocessor

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "HousePricesLightGBM"
RANDOM_STATE = 42
# Parâmetros encontrados pelo Optuna na etapa 2 (80 tentativas, CV 5-fold).
BEST_PARAMS = {
    "n_estimators": 394,
    "learning_rate": 0.027795125264132945,
    "num_leaves": 132,
    "min_child_samples": 15,
    "subsample": 0.5287259541064454,
    "colsample_bytree": 0.537837883037371,
    "reg_alpha": 0.014114406293292166,
    "reg_lambda": 0.0006315044863810886,
    "random_state": RANDOM_STATE,
    "n_jobs": 2,
    "verbosity": -1,
    "subsample_freq": 1,
}


def create_pipeline():
    from lightgbm import LGBMRegressor

    return Pipeline([
        ("preprocessamento", HousePreprocessor()),
        ("array", FunctionTransformer(np.asarray)),
        ("modelo", LGBMRegressor(**BEST_PARAMS)),
    ])


def input_schema(frame):
    return {
        "columns": list(frame.columns),
        "numeric": list(frame.select_dtypes(include="number").columns),
    }


def validate_frame(frame, schema):
    """Garante o contrato de colunas e tipos do treino; aceita valores nulos."""
    columns = schema["columns"]
    missing = sorted(set(columns) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(columns))
    if missing or extra:
        raise ValueError(f"Campos ausentes: {missing}; campos extras: {extra}")
    result = frame.loc[:, columns].copy()
    for name in columns:
        if name in schema["numeric"]:
            if not result[name].dropna().map(
                lambda value: isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, (bool, np.bool_))
            ).all():
                raise ValueError(f"{name}: esperado número ou null.")
            result[name] = pd.to_numeric(result[name], errors="raise").astype(float)
            if np.isinf(result[name]).any():
                raise ValueError(f"{name}: valores infinitos não são aceitos.")
        else:
            if not result[name].dropna().map(lambda value: isinstance(value, str)).all():
                raise ValueError(f"{name}: esperado texto ou null.")
            result[name] = result[name].astype(object)
    return result


def predict_prices(pipeline, frame):
    """Inverte log1p do alvo e evita predições negativas."""
    values = np.maximum(np.expm1(pipeline.predict(frame)), 0)
    if not np.isfinite(values).all():
        raise ValueError("O modelo retornou uma predição não finita.")
    return values


def rmsle(y_log, prediction_log):
    return math.sqrt(float(np.mean((np.asarray(y_log) - prediction_log) ** 2)))
