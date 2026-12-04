# syntax=docker/dockerfile:1
# Imagen única del proyecto.
#
# Construye una imagen con el paquete instalado y los datos crudos dentro, de
# modo que un tercero pueda clonar el repositorio y ejecutar el pipeline sin
# tocar código. Los artefactos se montan como volumen para no hornearlos en la
# imagen.
#
#     docker build -t divorcios-sonora:local .
#     docker compose run --rm trainer
#     docker compose up -d api

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DIVORCIOS_CONFIG=/app/config/config.yaml

# El contenedor no tiene el repositorio git, así que el commit se inyecta aquí
# para que `metadata.json` conserve la trazabilidad del modelo entrenado.
ARG GIT_COMMIT=""
ENV DIVORCIOS_GIT_COMMIT=${GIT_COMMIT}

WORKDIR /app

# 1) Dependencias fijadas por el lock: la construcción no depende de qué
#    versiones resuelva PyPI ese día. Sin el lock, una versión transitiva nueva
#    basta para romper la imagen (pasó con opentelemetry-api y la API).
COPY pyproject.toml requirements.lock.txt README.md ./
COPY src ./src
RUN python -m pip install --upgrade pip \
 && python -m pip install -r requirements.lock.txt \
 && python -m pip install --no-deps .

# 2) Configuración y datos crudos.
COPY config ./config
COPY data ./data

# 3) Usuario sin privilegios y carpeta de artefactos escribible.
RUN useradd --create-home --uid 1000 appuser \
 && mkdir -p /app/artifacts \
 && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

# Por defecto construye el dataset; compose sobreescribe el comando.
CMD ["divorcios-build"]
