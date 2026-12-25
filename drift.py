"""Relatório de drift em lote: referência de treino versus novos registros."""
import argparse
import json

import joblib
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

from model import ROOT, predict_prices, validate_frame

# Variáveis de entrada selecionadas para demonstração (não todas as features).
MONITORED = [
    "OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF",
    "YearBuilt", "YearRemodAdd", "LotArea", "Fireplaces",
    "Neighborhood", "KitchenQual",
]


def monitoring_frame(data, bundle):
    raw = validate_frame(data, bundle["schema"])
    result = raw[MONITORED].copy()
    result["predicted_price_usd"] = predict_prices(bundle["pipeline"], raw)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default=str(ROOT / "data/test.csv"))
    parser.add_argument("--simulate", action="store_true", help="Introduz deslocamento artificial em áreas e lotes.")
    args = parser.parse_args()

    folder = ROOT / "monitoring"
    bundle = joblib.load(ROOT / "models/model.joblib")
    reference = pd.read_csv(folder / bundle["metadata"]["reference_file"])
    current = pd.read_csv(args.current).drop(columns=["Id", "SalePrice"], errors="ignore")
    if current.empty:
        raise ValueError("O lote atual não contém registros.")
    if args.simulate:
        # Cenário controlado; não representa uma mudança observada no mercado.
        current = current.copy()
        current["GrLivArea"] = current["GrLivArea"] * 1.35
        current["LotArea"] = current["LotArea"] * 1.50

    ref = monitoring_frame(reference, bundle)
    cur = monitoring_frame(current, bundle)
    schema = DataDefinition(
        numerical_columns=[c for c in ref.columns if c not in ["Neighborhood", "KitchenQual"]],
        categorical_columns=["Neighborhood", "KitchenQual"],
    )
    report = Report([DataDriftPreset(), DataSummaryPreset()])
    snapshot = report.run(
        Dataset.from_pandas(cur, data_definition=schema),
        Dataset.from_pandas(ref, data_definition=schema),
    )
    suffix = "_simulated" if args.simulate else "_batch"
    snapshot.save_html(str(folder / f"drift_report{suffix}.html"))
    (folder / f"drift_report{suffix}.json").write_text(snapshot.json(), encoding="utf-8")
    info = {
        "reference_rows": len(ref), "current_rows": len(cur), "simulated": args.simulate,
        "model_version": bundle["metadata"]["model_version"], "run_id": bundle["metadata"]["run_id"],
        "monitored_columns": list(ref.columns),
    }
    (folder / f"drift_context{suffix}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print(f"Relatório: {folder / f'drift_report{suffix}.html'}")


if __name__ == "__main__":
    main()
