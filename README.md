# Customer Churn ML — Entrega 1

Proyecto Integrador de Laboratorio de Minería de Datos — Pablo Magnifico.

## Objetivo

Construir un flujo reproducible para estimar la probabilidad de abandono (`Churn`) de clientes de telecomunicaciones.

## Estructura

```text
customer-churn-ml/
├── data/
│   ├── raw/customer_churn_historical.csv        
│   ├── raw/customer_churn_historical.csv.dvc
│   ├── production/                              
│   └── scoring/
├── metadata/
├── src/
│   ├── data/
│   ├── features/
│   ├── training/
│   └── evaluation/
├── scripts/
├── tests/
├── models/
├── reports/
│   ├── figures/
│   └── metrics/
├── dvc.yaml
├── params.yaml
├── requirements.txt
└── README.md
```

## Datos

El histórico contiene 7.043 observaciones, 21 columnas y la variable objetivo `Churn`. Hay 26 faltantes en `TotalCharges`. `customerID` no se utiliza como predictor. El lote `data/production/customer_churn_current.csv` no se usa para entrenar y queda reservado para monitoreo/drift.

## Instalación

Se recomienda Python 3.11–3.12 para minimizar diferencias de entorno con las herramientas MLOps.

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux/macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

## EDA

```bash
python scripts/run_eda.py
```

Genera `reports/eda.md`, `reports/metrics/eda_summary.json` y gráficos en `reports/figures/`.

## Entrenamiento reproducible

```bash
python -m src.training.train
```

La ejecución hace un split 80/20 estratificado con seed 42 y entrena seis alternativas:

1. DummyClassifier — majority
2. DummyClassifier — stratified
3. LogisticRegression — C=0.1
4. LogisticRegression — C=1.0
5. RandomForest — 250 árboles, profundidad 6
6. RandomForest — 250 árboles, profundidad 12

La tabla final queda en `reports/metrics/model_comparison.csv` y la candidata en `models/candidate_logistic_c1.joblib`.



## MLflow + Model Registry

Una vez instalado MLflow:

```bash
python scripts/register_mlflow.py
python scripts/register_candidate.py
```

El primer script registra parámetros, métricas, artefactos y modelos para seis runs bajo el experimento `customer-churn-entrega-1`. El segundo registra el modelo candidato en el Model Registry y agrega `source_run_id` para mantener el lineage.

Para inspeccionar localmente:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Luego abrir el host/puerto indicado por MLflow.



## Entrega 2 - Servicio de inferencia

La API FastAPI carga el pipeline candidato `logistic_c1` desde `models/candidate_logistic_c1.joblib`. Expone `GET /health` y `POST /predict`, con contratos Pydantic, validación de entradas y salida con predicción, probabilidad, nivel de riesgo, versión del modelo e identificador de solicitud.

Instalación y pruebas:

```bash
python -m pip install -r requirements-api.txt
python scripts/pin_api_versions.py
python -m pytest -q tests/test_api.py
```

Ejecución local: `uvicorn app.main:app --host 127.0.0.1 --port 8000` y abrir `http://127.0.0.1:8000/docs`.

Ejecución contenerizada: `docker build -t customer-churn-api:entrega-2 .` y `docker compose up --build -d`. La API queda publicada en el puerto 8000. Más detalle en `docs/ENTREGA_2_PASO_A_PASO.md`.

## Entrega Final — CI/CD, deployment y observabilidad

### CI/CD y GHCR

El workflow `.github/workflows/ci-cd.yml` ejecuta checkout, instalación de dependencias, verificación del artefacto del modelo y `pytest`. La publicación a GitHub Container Registry depende del éxito de los tests. La imagen se publica con tags explícitos de rama, versión y SHA; no se depende de `latest`.

Imagen: `ghcr.io/pabloamagnifico/customer-churn-ml:<tag>`.

### Release

La release académica de referencia es `v1.0.0`. El procedimiento está en `docs/CI_CD_GHCR_RELEASE.md`.

### Deployment Linux

El procedimiento para login en GHCR, pull, configuración de `IMAGE_TAG`, arranque, actualización, logs y parada está en `docs/DEPLOYMENT_LINUX_RUNBOOK.md`. Se requiere un host Linux independiente del equipo de desarrollo con Docker Engine y Docker Compose.

### Logging y health

La API expone `GET /health` y `POST /predict`. Cada solicitud se identifica con `request_id`; los logs registran estado, errores, versión de modelo y latencia. El runbook explica cómo diagnosticar caída, errores HTTP y aumentos de latencia.

### Data Drift

El análisis compara `data/raw/customer_churn_historical.csv` como referencia con `data/production/customer_churn_current.csv` como lote observado, excluyendo identificador y variable objetivo. Ejecutar `python monitoring/run_drift_report.py` después de recuperar el histórico con DVC. Los informes se guardan en `reports/drift/`. Drift no implica automáticamente degradación ni reentrenamiento.

## Entrega Final — CI/CD, deployment y observabilidad

### CI/CD y GHCR

El workflow `.github/workflows/ci-cd.yml` ejecuta checkout, instalación de dependencias, verificación del artefacto del modelo y `pytest`. La publicación a GitHub Container Registry depende del éxito de los tests. La imagen se publica con tags explícitos de rama, versión y SHA; no se depende de `latest`.

Imagen: `ghcr.io/pabloamagnifico/customer-churn-ml:<tag>`.

### Release

La release académica de referencia es `v1.0.0`. El procedimiento está en `docs/CI_CD_GHCR_RELEASE.md`.

### Deployment Linux

El procedimiento para login en GHCR, pull, configuración de `IMAGE_TAG`, arranque, actualización, logs y parada está en `docs/DEPLOYMENT_LINUX_RUNBOOK.md`. Se requiere un host Linux independiente del equipo de desarrollo con Docker Engine y Docker Compose.

### Logging y health

La API expone `GET /health` y `POST /predict`. Cada solicitud se identifica con `request_id`; los logs registran estado, errores, versión de modelo y latencia. El runbook explica cómo diagnosticar caída, errores HTTP y aumentos de latencia.

### Data Drift

El análisis compara `data/raw/customer_churn_historical.csv` como referencia con `data/production/customer_churn_current.csv` como lote observado, excluyendo identificador y variable objetivo. Ejecutar `python monitoring/run_drift_report.py` después de recuperar el histórico con DVC. Los informes se guardan en `reports/drift/`. Drift no implica automáticamente degradación ni reentrenamiento.