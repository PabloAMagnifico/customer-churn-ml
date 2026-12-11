# CI/CD, GHCR y release

## Workflow

`.github/workflows/ci-cd.yml` ejecuta checkout, configuración de Python, instalación, verificación de artefactos y pytest. El job de publicación depende del job de tests: si pytest falla, no se construye ni publica la imagen. En pushes a `main` o tags `v*`, publica en GHCR con tags explícitos de rama, versión y SHA.

Imagen:

`ghcr.io/pabloamagnifico/customer-churn-ml:<tag>`

Ejemplos: `main`, `v1.0.0`, `sha-<commit>`.

## Publicar release v1.0.0

1. Confirmar que el workflow de `main` finalizó correctamente.
2. Crear y subir el tag: `git tag -a v1.0.0 -m "Release v1.0.0"` y `git push origin v1.0.0`.
3. En GitHub abrir **Releases → Draft a new release**.
4. En **Choose a tag**, seleccionar `v1.0.0`.
5. Título: `v1.0.0 - Entrega final`.
6. Describir brevemente CI/CD, API, monitoreo y deployment.
7. Presionar **Publish release**.
8. En **Actions**, verificar el workflow del tag y en **Packages** comprobar que existe la imagen GHCR con tag `v1.0.0`.

El workflow publica solamente después de que las pruebas pasan. Los pull requests ejecutan tests pero no publican paquetes.
