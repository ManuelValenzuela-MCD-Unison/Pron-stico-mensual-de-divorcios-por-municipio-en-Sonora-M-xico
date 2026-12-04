"""Registro opcional de corridas en MLflow.

**Por qué es opcional.** El proyecto ya lleva su propio registro en
``artifacts/models/<run_id>/metadata.json``, que funciona sin dependencias
externas y basta para reproducir cualquier corrida. MLflow añade lo que ese
registro no tiene: una base consultable para comparar corridas y un servidor
donde verlas.

**Cómo se activa.** Con ``tracking.mlflow: true`` en la configuración (o
``divorcios-train --mlflow``). El almacén es local —SQLite en
``artifacts/mlflow.db``—, así que no requiere levantar ningún servicio. Para
verlo:

    mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db

Se usa SQLite y no el almacén de archivos (``./mlruns``) porque MLflow 3 lo
declaró en desuso y lanza una excepción al usarlo.

Si MLflow no está instalado o falla el registro, la corrida **no se pierde**:
se avisa y el entrenamiento continúa. Un fallo del registro nunca debe tumbar
el pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from divorcios.config import Config
from divorcios.logs import get_logger

log = get_logger(__name__)


def disponible() -> bool:
    """Indica si MLflow está instalado en el entorno."""
    try:
        import mlflow  # noqa: F401
    except ImportError:
        return False
    return True


def _limpio(valor: Any) -> bool:
    """MLflow solo acepta tipos primitivos comparables."""
    return isinstance(valor, bool | int | float | str)


def _parametros(metadatos: dict) -> dict[str, Any]:
    modelo = metadatos.get("modelo", {})
    hiper = modelo.get("hiperparametros") or {}
    base = {
        "variante": modelo.get("variante"),
        "tipo": modelo.get("tipo"),
        "efectos_fijos": modelo.get("efectos_fijos"),
        "horizonte": (metadatos.get("config", {}).get("features", {}) or {}).get("horizonte"),
        "objetivo": modelo.get("objetivo"),
        "n_features": len(modelo.get("features") or []),
        "n_municipios": (metadatos.get("datos") or {}).get("n_municipios"),
        "n_filas": (metadatos.get("datos") or {}).get("n_filas"),
    }
    base.update({f"hp_{k}": v for k, v in hiper.items()})
    return {k: v for k, v in base.items() if _limpio(v)}


def _metricas(metadatos: dict) -> dict[str, float]:
    metricas_block = metadatos.get("metricas") or {}
    salida: dict[str, float] = {}
    for bloque in ("test", "train"):
        for nombre, valor in (metricas_block.get(bloque) or {}).items():
            if isinstance(valor, int | float) and not isinstance(valor, bool):
                salida[f"{bloque}_{nombre}"] = float(valor)
    mejora = metricas_block.get("mejora_mae_pct")
    if isinstance(mejora, int | float):
        salida["mejora_mae_pct"] = float(mejora)
    return salida


def almacen(cfg: Config) -> str:
    """URI del almacén de MLflow. Por omisión, SQLite dentro de ``artifacts``."""
    if cfg.tracking.uri:
        return cfg.tracking.uri
    return f"sqlite:///{(cfg.artifacts_dir / 'mlflow.db').as_posix()}"


def registrar(cfg: Config, metadatos: dict, directorio_modelo: Path | str | None) -> str | None:
    """Registra la corrida y devuelve su identificador de MLflow.

    Devuelve ``None`` si el registro está desactivado. Lanza ``RuntimeError``
    solo si está activado y MLflow no está instalado, para que el llamador
    decida si eso debe interrumpir el entrenamiento.
    """
    if not cfg.tracking.mlflow:
        return None

    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - depende del entorno
        raise RuntimeError(
            "tracking.mlflow está activado pero MLflow no está instalado. "
            "Instálalo con: pip install -e '.[mlflow]'"
        ) from exc

    mlflow.set_tracking_uri(almacen(cfg))
    mlflow.set_experiment(cfg.tracking.experimento)

    with mlflow.start_run(run_name=metadatos.get("run_id")) as corrida:
        mlflow.log_params(_parametros(metadatos))
        mlflow.log_metrics(_metricas(metadatos))
        mlflow.set_tags(
            {
                "config_huella": metadatos.get("config_huella", ""),
                "commit": (metadatos.get("git") or {}).get("commit") or "sin_git",
                "panel_sha256": (metadatos.get("datos") or {}).get("panel_sha256") or "",
                "paquete_version": metadatos.get("paquete_version", ""),
            }
        )
        if directorio_modelo and Path(directorio_modelo).is_dir():
            mlflow.log_artifacts(str(directorio_modelo), artifact_path="modelo")
        run_id_mlflow = corrida.info.run_id

    log.info(
        "Corrida registrada en MLflow: %s (experimento %s)",
        run_id_mlflow,
        cfg.tracking.experimento,
    )
    return run_id_mlflow


def anotar_metadatos(directorio_modelo: Path | str, run_id_mlflow: str, experimento: str) -> None:
    """Añade el identificador de MLflow al ``metadata.json`` del modelo.

    Se hace después de guardar el modelo porque el identificador solo existe
    una vez creada la corrida en MLflow.
    """
    ruta = Path(directorio_modelo) / "metadata.json"
    if not ruta.is_file():
        return
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    datos["tracking"] = {"mlflow_run_id": run_id_mlflow, "experimento": experimento}
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
