"""Compare the historical reference population with the current production-like batch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DEFAULT = ROOT / "data" / "raw" / "customer_churn_historical.csv"
CURRENT_DEFAULT = ROOT / "data" / "production" / "customer_churn_current.csv"
OUTPUT_DIR = ROOT / "reports" / "drift"
ID_COLUMNS = ["customerID"]
TARGET_COLUMNS = ["Churn"]


def load_features(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"No existe {path}. Recuperá el CSV histórico con 'dvc pull' y verificá el lote de producción."
        )
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in ID_COLUMNS + TARGET_COLUMNS if c in df.columns])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=REFERENCE_DEFAULT)
    parser.add_argument("--current", type=Path, default=CURRENT_DEFAULT)
    args = parser.parse_args()

    reference = load_features(args.reference)
    current = load_features(args.current)
    if set(reference.columns) != set(current.columns):
        missing = sorted(set(reference.columns) - set(current.columns))
        extra = sorted(set(current.columns) - set(reference.columns))
        raise ValueError(f"Esquemas diferentes. Faltan en current={missing}; sobran={extra}")
    current = current[reference.columns]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = Report(metrics=[DataDriftPreset()])
    result = report.run(reference_data=reference, current_data=current)
    html_path = OUTPUT_DIR / "data_drift_report.html"
    json_path = OUTPUT_DIR / "data_drift_report.json"
    result.save_html(str(html_path))
    result.save_json(str(json_path))

    summary = {
        "reference_file": str(args.reference.relative_to(ROOT)) if args.reference.is_relative_to(ROOT) else str(args.reference),
        "current_file": str(args.current.relative_to(ROOT)) if args.current.is_relative_to(ROOT) else str(args.current),
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "feature_count": int(len(reference.columns)),
        "html_report": str(html_path.relative_to(ROOT)),
        "json_report": str(json_path.relative_to(ROOT)),
        "interpretation_note": "Revisar el HTML/JSON para identificar columnas con drift. Drift no demuestra por sí solo pérdida de performance ni justifica reentrenamiento automático.",
    }
    (OUTPUT_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nInforme HTML: {html_path}")


if __name__ == "__main__":
    main()
