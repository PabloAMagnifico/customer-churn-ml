"""Create metadata sidecar for the committed candidate model artifact."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "candidate_logistic_c1.joblib"
METRICS = ROOT / "reports" / "metrics" / "selected_model.json"
OUTPUT = ROOT / "models" / "candidate_logistic_c1.metadata.json"

if not MODEL.is_file():
    raise FileNotFoundError(f"No existe {MODEL}. Ejecutá python -m src.training.train")
sha = hashlib.sha256(MODEL.read_bytes()).hexdigest()
metrics = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.is_file() else {}
metadata = {
    "model_name": "customer-churn",
    "model_version": "logistic_c1-candidate",
    "training_run": "logistic_c1",
    "artifact_file": MODEL.name,
    "artifact_sha256": sha,
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "selection_metrics": metrics,
}
OUTPUT.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
print(f"Metadata creada: {OUTPUT}")
print(f"SHA-256: {sha}")
