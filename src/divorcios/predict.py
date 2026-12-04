"""Pronóstico del siguiente mes con el modelo registrado.

La API y la CLI comparten este módulo, de modo que el servicio sirve
exactamente el mismo cálculo que se valida por línea de comandos.

Como el panel guarda la historia observada hasta el último mes disponible,
la predicción para el mes siguiente se obtiene tomando la última fila con
features completas de cada municipio.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from divorcios.config import Config, load_config
from divorcios.logs import get_logger, setup_logging
from divorcios.models import ModeloBase, cargar
from divorcios.train import ARCHIVO_LATEST

log = get_logger(__name__)

ARCHIVO_PANEL_COMPLETO = "panel_completo.csv"
ARCHIVO_MUNICIPIOS = "municipios.csv"


def ruta_modelo_latest(cfg: Config) -> Path:
    """Resuelve el directorio del último modelo entrenado."""
    puntero = cfg.models_dir / ARCHIVO_LATEST
    if not puntero.is_file():
        raise FileNotFoundError(
            f"No existe {puntero}. Ejecuta primero: divorcios-train"
        )
    info = json.loads(puntero.read_text(encoding="utf-8"))
    directorio = Path(info["directorio"])
    if not directorio.is_absolute():
        directorio = (cfg.root / directorio).resolve()
    if not directorio.is_dir():
        raise FileNotFoundError(f"El modelo apuntado no existe: {directorio}")
    return directorio


def cargar_modelo(cfg: Config, directorio: Path | None = None) -> tuple[ModeloBase, dict]:
    ruta = directorio or ruta_modelo_latest(cfg)
    modelo, meta = cargar(ruta)
    log.info(
        "Modelo cargado: %s (run %s)", meta.get("modelo", {}).get("tipo"), meta.get("run_id", ruta.name)
    )
    return modelo, meta


def _ultima_fila_por_municipio(panel: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Última observación con todas las features disponibles, por municipio."""
    util = panel.dropna(subset=features)
    if util.empty:
        raise ValueError("El panel no tiene filas con features completas.")
    util = util.sort_values(["cve_mun", "periodo"])
    return util.groupby("cve_mun", sort=False, observed=True).tail(1).copy()


def pronosticar_siguiente_mes(
    cfg: Config, modelo: ModeloBase, meta: dict
) -> pd.DataFrame:
    """Predice el siguiente mes para todos los municipios."""
    ruta = cfg.processed_dir / ARCHIVO_PANEL_COMPLETO
    if not ruta.is_file():
        raise FileNotFoundError(f"No existe {ruta}. Ejecuta primero: divorcios-build")

    panel = pd.read_csv(ruta)
    panel["periodo"] = pd.PeriodIndex(panel["periodo"].astype(str), freq="M")

    features: list[str] = meta["modelo"]["features"]
    faltantes = [f for f in features if f not in panel.columns]
    if faltantes:
        raise KeyError(f"Faltan features en el panel: {faltantes}")

    ultimo = _ultima_fila_por_municipio(panel, features)
    horizonte = int(meta.get("config", {}).get("features", {}).get("horizonte", 1))

    # Con efectos fijos el modelo necesita saber de qué municipio es cada fila.
    efectos_fijos = bool(meta.get("modelo", {}).get("efectos_fijos", False))
    grupos = ultimo["cve_mun"].astype(int).to_numpy() if efectos_fijos else None

    # Si el modelo usa un offset, hay que reproducirlo igual que en el ajuste.
    col_offset = meta.get("modelo", {}).get("offset")
    if col_offset:
        if col_offset not in ultimo.columns:
            raise KeyError(f"Falta la columna de offset en el panel: {col_offset}")
        offset = np.log(np.clip(ultimo[col_offset].to_numpy(dtype=float), 0.5, None))
    else:
        offset = None

    resultado = pd.DataFrame(
        {
            "cve_mun": ultimo["cve_mun"].astype(int).to_numpy(),
            "nombre": ultimo.get("nom_mun", pd.Series(index=ultimo.index, dtype="object")).to_numpy(),
            "mes_base": ultimo["periodo"].astype(str).to_numpy(),
            "periodo_pronostico": (ultimo["periodo"] + horizonte).astype(str).to_numpy(),
            "divorcios_ultimo_mes": ultimo["y"].to_numpy(),
            "pronostico": modelo.predict(
                ultimo[features].to_numpy(dtype=float), grupos, offset
            ),
        }
    )
    resultado["pronostico"] = resultado["pronostico"].clip(lower=0).round(2)
    return resultado.sort_values("pronostico", ascending=False).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pronostica el siguiente mes.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--modelo", type=Path, default=None, help="Directorio del modelo")
    parser.add_argument("--salida", type=Path, default=None)
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config)

    try:
        modelo, meta = cargar_modelo(cfg, args.modelo)
        pronostico = pronosticar_siguiente_mes(cfg, modelo, meta)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        log.error("%s", exc)
        return 1

    destino = args.salida or (cfg.reports_dir / "pronostico_siguiente_mes.csv")
    destino.parent.mkdir(parents=True, exist_ok=True)
    pronostico.to_csv(destino, index=False)

    print()
    print("=" * 78)
    print(f"PRONÓSTICO — {pronostico['periodo_pronostico'].iloc[0]}")
    print("=" * 78)
    print(pronostico.head(args.top).to_string(index=False))
    print("-" * 78)
    print(f"Total estatal pronosticado: {pronostico['pronostico'].sum():.0f} divorcios")
    print(f"Escrito en {destino}")
    print("=" * 78)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
