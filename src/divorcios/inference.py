"""Carga del modelo en producción y predicción sobre un DataFrame.

Se separa de `predict.py` y de `train.py` para que cualquier consumidor
—la CLI, la API o el monitoreo de deriva— use exactamente el mismo camino
de inferencia, sin depender de los módulos de entrenamiento.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from divorcios.config import Config
from divorcios.logs import get_logger
from divorcios.models import ModeloBase, cargar

log = get_logger(__name__)

ARCHIVO_LATEST = "latest.json"
ENV_MODEL_DIR = "DIVORCIOS_MODEL_DIR"


def ruta_modelo_latest(cfg: Config) -> Path:
    """Resuelve el directorio del último modelo entrenado."""
    puntero = cfg.models_dir / ARCHIVO_LATEST
    if not puntero.is_file():
        raise FileNotFoundError(f"No existe {puntero}. Ejecuta primero: divorcios-train")
    info = json.loads(puntero.read_text(encoding="utf-8"))
    directorio = Path(info["directorio"])
    if not directorio.is_absolute():
        directorio = (cfg.root / directorio).resolve()
    if not directorio.is_dir():
        raise FileNotFoundError(f"El modelo apuntado no existe: {directorio}")
    return directorio


def cargar_modelo(cfg: Config, directorio: Path | None = None) -> tuple[ModeloBase, dict]:
    """Carga el modelo indicado, o el de ``DIVORCIOS_MODEL_DIR``, o el de ``latest.json``.

    La variable de entorno permite desplegar una versión concreta sin tocar el
    puntero ni el código (ver ``.env.example``).
    """
    ruta = directorio or _directorio_por_entorno() or ruta_modelo_latest(cfg)
    modelo, meta = cargar(ruta)
    log.info(
        "Modelo cargado: %s (run %s)",
        meta.get("modelo", {}).get("tipo"),
        meta.get("run_id", ruta.name),
    )
    return modelo, meta


def _directorio_por_entorno() -> Path | None:
    valor = os.environ.get(ENV_MODEL_DIR, "").strip()
    if not valor:
        return None
    ruta = Path(valor)
    if not (ruta / "metadata.json").is_file():
        raise FileNotFoundError(
            f"{ENV_MODEL_DIR}={valor} no contiene metadata.json"
        )
    return ruta


def predecir_dataframe(modelo: ModeloBase, meta: dict, df: pd.DataFrame) -> np.ndarray:
    """Aplica el modelo a un DataFrame respetando efectos fijos y offset.

    Concentra aquí esa lógica para que la API, el pronóstico y el monitoreo
    no puedan divergir en cómo se prepara la matriz de entrada.
    """
    features: list[str] = meta["modelo"]["features"]
    faltantes = [f for f in features if f not in df.columns]
    if faltantes:
        raise KeyError(f"Faltan features en el DataFrame: {faltantes}")

    efectos_fijos = bool(meta.get("modelo", {}).get("efectos_fijos", False))
    grupos = df["cve_mun"].to_numpy() if efectos_fijos else None

    col_offset = meta.get("modelo", {}).get("offset")
    offset = None
    if col_offset:
        if col_offset not in df.columns:
            raise KeyError(f"Falta la columna de offset: {col_offset}")
        offset = np.log(np.clip(df[col_offset].to_numpy(dtype=float), 0.5, None))

    return modelo.predict(df[features].to_numpy(dtype=float), grupos, offset)
