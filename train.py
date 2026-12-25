"""Treina o modelo Optuna da etapa 2, registra no MLflow e gera os artefatos locais."""
import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.model_selection import KFold, train_test_split

from model import BEST_PARAMS, MODEL_NAME, RANDOM_STATE, ROOT, create_pipeline, input_schema, predict_prices, rmsle, validate_frame


def load_data():
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    target = train["SalePrice"]
    if target.isna().any() or (target < 0).any() or not np.isfinite(target).all():
        raise ValueError("SalePrice deve ser válido e não negativo.")
    if not train["Id"].is_unique or not test["Id"].is_unique:
        raise ValueError("Id deve ser único em cada conjunto.")
    X = train.drop(columns=["Id", "SalePrice"])
    schema = input_schema(X)
    X = validate_frame(X, schema)
    X_test = validate_frame(test.drop(columns=["Id"]), schema)
    return X, np.log1p(target), X_test, test["Id"], schema


def evaluate(X, y):
    # Mesma divisão de desenvolvimento/holdout da etapa 2.
    X_dev, X_holdout, y_dev, y_holdout = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = []
    for tr, val in cv.split(X_dev):
        pipe = create_pipeline().fit(X_dev.iloc[tr], y_dev.iloc[tr])
        scores.append(rmsle(y_dev.iloc[val], pipe.predict(X_dev.iloc[val])))
    pipe = create_pipeline().fit(X_dev, y_dev)
    return {
        "rmsle_cv": float(np.mean(scores)),
        "rmsle_cv_std": float(np.std(scores)),
        "rmsle_holdout": rmsle(y_holdout, pipe.predict(X_holdout)),
    }


def main():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment("house-prices")

    X, y, X_test, ids, schema = load_data()
    metrics = evaluate(X, y)
    pipeline = create_pipeline().fit(X, y)
    n_encoded = len(pipeline.named_steps["preprocessamento"].get_feature_names_out())
    predictions = predict_prices(pipeline, X_test)

    model_dir = ROOT / "models"
    monitor_dir = ROOT / "monitoring"
    model_dir.mkdir(exist_ok=True)
    monitor_dir.mkdir(exist_ok=True)

    # O registro guarda o pipeline completo, incluindo a transformação das entradas.
    with mlflow.start_run(run_name="lightgbm_optuna_full") as run:
        mlflow.log_params(BEST_PARAMS)
        mlflow.log_params({"cv_folds": 5, "n_train": len(X), "n_raw": X.shape[1], "n_encoded": n_encoded})
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"source": "house-prices-etapa-2", "prediction_scale": "log1p(SalePrice)"})
        signature = infer_signature(X.head(10), pipeline.predict(X.head(10)))
        logged = mlflow.sklearn.log_model(
            pipeline, name="model", signature=signature,
            serialization_format="cloudpickle",
            code_paths=[str(ROOT / "preprocessing.py")],
        )
        version = mlflow.register_model(logged.model_uri, MODEL_NAME)
        metadata = {
            "model_name": MODEL_NAME, "model_version": str(version.version),
            "run_id": run.info.run_id, "model_uri": logged.model_uri,
            "n_train": len(X), "n_encoded": n_encoded, "metrics": metrics,
            "reference_file": f"reference_{run.info.run_id}.csv",
        }
        mlflow.log_dict(schema, "input_schema.json")
        mlflow.log_dict(metadata, "serving_metadata.json")
        # A referência é vinculada à mesma execução, evitando misturar versões.
        X.to_csv(monitor_dir / metadata["reference_file"], index=False)
        # Registro e artefato local usam o mesmo pipeline ajustado.
        bundle = {"pipeline": pipeline, "schema": schema, "metadata": metadata}
        temp = model_dir / "model.tmp"
        joblib.dump(bundle, temp)
        temp.replace(model_dir / "model.joblib")

    pd.DataFrame({"Id": ids, "SalePrice": predictions}).to_csv(model_dir / "submission_optuna.csv", index=False)
    example = json.loads(X_test.head(1).to_json(orient="records"))[0]
    (model_dir / "example_request.json").write_text(
        json.dumps({"features": example}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print("Artefatos gerados: modelo, referência, exemplo de requisição e submissão.")


if __name__ == "__main__":
    main()
