# Deployment Linux y runbook operativo

## Requisitos del host

- Host Linux independiente de la PC de desarrollo (por ejemplo, una VM Ubuntu).
- Docker Engine y Docker Compose plugin instalados.
- Acceso de red saliente a `ghcr.io`.
- Puerto TCP 8000 permitido en firewall/security group si la API se probará desde fuera.

## 1. Autenticación en GHCR

Crear un GitHub Personal Access Token (classic) con permiso `read:packages` para descargar la imagen privada. Si el paquete es público, el login puede no ser necesario, pero se documenta para reproducibilidad.

```bash
echo "$GHCR_READ_TOKEN" | docker login ghcr.io -u TU_USUARIO_GITHUB --password-stdin
```

No guardar el token en el repositorio ni en `compose.yaml`.

## 2. Seleccionar versión explícita

```bash
export IMAGE_TAG=v1.0.0
```

No usar `latest` como referencia de deployment.

## 3. Obtener y arrancar

```bash
docker compose pull
docker compose up -d
```

## 4. Verificar operación

```bash
docker compose ps
docker compose logs --tail=100
curl -fsS http://localhost:8000/health
```

Swagger: `http://HOST_LINUX:8000/docs` (restringir el acceso si se publica en Internet).

## 5. Actualizar a una versión nueva

```bash
export IMAGE_TAG=v1.0.1
docker compose pull
docker compose up -d
docker compose ps
docker compose logs --tail=100
```

## 6. Detener

```bash
docker compose down
```

## Runbook mínimo

| Tarea | Comando |
|---|---|
| Levantar | `docker compose up -d` |
| Estado | `docker compose ps` |
| Logs | `docker compose logs` |
| Detener | `docker compose down` |
| Actualizar | `docker compose pull && docker compose up -d` |

## Diagnóstico operativo

- Servicio caído: `docker compose ps`; revisar reinicios y `docker compose logs`.
- Errores HTTP: revisar status codes y request IDs en logs; `422` indica validación de entrada, `500` fallo de inferencia, `503` modelo no disponible.
- Latencia: comparar `latency_ms` en logs a lo largo del tiempo; investigar aumentos sostenidos, carga del host y tamaño de solicitudes.
- `/health` debe responder HTTP 200 con `status=ok`; un contenedor no saludable requiere revisar logs y disponibilidad del artefacto.
