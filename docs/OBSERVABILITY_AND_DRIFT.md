# Observabilidad y Data Drift

## Observabilidad del servicio

La API escribe logs en stdout/stderr para que `docker compose logs` pueda inspeccionarlos. Cada request recibe un `request_id`; los logs de inferencia registran versión del modelo, resultado, probabilidad y latencia en milisegundos. `/health` verifica que el modelo esté cargado.

Diagnóstico:
- Servicio caído/no saludable: `docker compose ps`, `docker compose logs` y `GET /health`.
- Errores HTTP: clasificar por código y correlacionar por `request_id`. `422`: contrato de entrada; `500`: error de inferencia; `503`: servicio/modelo no disponible.
- Latencia: observar `latency_ms` en los logs y comparar medianas/percentiles entre ventanas de tiempo.

## Data Drift con Evidently

Datos usados:
- Referencia: `data/raw/customer_churn_historical.csv` (datos históricos usados para el entrenamiento; recuperarlos con DVC).
- Observado: `data/production/customer_churn_current.csv` (lote separado reservado para monitoreo; no usarlo para entrenar).
- Se excluyen `customerID` y `Churn` para comparar solamente las 19 variables predictoras.

Instalar y ejecutar desde la raíz:

```bash
python -m pip install -r monitoring/requirements-monitoring.txt
dvc pull
python monitoring/run_drift_report.py
```

Resultados en `reports/drift/`:
- `data_drift_report.html`: informe navegable.
- `data_drift_report.json`: resultados estructurados.
- `run_summary.json`: tamaño de los lotes y rutas de los informes.

## Cómo interpretar

1. Abrir el HTML y revisar si el dataset completo presenta drift y qué columnas aparecen marcadas.
2. Distinguir significancia estadística de relevancia práctica: con muestras grandes, cambios pequeños también pueden detectarse.
3. Revisar magnitud, distribución y sentido del cambio; priorizar variables de negocio como `tenure`, `Contract`, `MonthlyCharges` y `TotalCharges` si muestran cambios importantes.
4. Drift es un cambio en la distribución de entradas, no una prueba directa de que el modelo empeoró. Sin etiquetas reales del lote observado no puede calcularse performance real.
5. Acción recomendada: investigar origen/calidad del dato; conseguir etiquetas y medir precision/recall/F1; evaluar calibración; recién después decidir recalibrar o reentrenar. No automatizar retraining sólo por detectar drift.

## Limitaciones

- El lote actual simula observaciones de producción y no representa necesariamente tráfico real.
- El informe detecta cambios de distribución, no causalidad ni degradación confirmada de performance.
- La calidad del análisis depende de que el CSV de referencia sea recuperado y coincida con la versión usada para entrenar.
