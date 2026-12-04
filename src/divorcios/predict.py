"""Pronóstico del siguiente mes con el modelo registrado.

La carga del modelo y la preparación de la matriz de entrada viven en
`inference.py`, compartidas con la API y el monitoreo de deriva.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from divorcios.config import Config, load_config
from divorcios.inference import cargar_modelo, predecir_dataframe
from divorcios.logs import get_logger, setup_logging

log = get_logger(__name__)

ARCHIVO_PANEL_COMPLETO = "panel_completo.csv"


def _ultima_fila_por_municipio(panel: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Última observación con todas las features disponibles, por municipio."""
    util = panel.dropna(subset=features)
    if util.empty:
        raise ValueError("El panel no tiene filas con features completas.")
    util = util.sort_values(["cve_mun", "periodo"])
    return util.groupby("cve_mun", sort=False, observed=True).tail(1).copy()


def pronosticar_siguiente_mes(cfg: Config, modelo, meta: dict) -> pd.DataFrame:
    """Predice el siguiente mes para todos los municipios."""
    ruta = cfg.processed_dir / ARCHIVO_PANEL_COMPLETO
    if not ruta.is_file():
        raise FileNotFoundError(f"No existe {ruta}. Ejecuta primero: divorcios-build")

    panel = pd.read_csv(ruta)
    panel["periodo"] = pd.PeriodIndex(panel["periodo"].astype(str), freq="M")

    features: list[str] = meta["modelo"]["features"]
    ultimo = _ultima_fila_por_municipio(panel, features)
    horizonte = int(meta.get("config", {}).get("features", {}).get("horizonte", 1))

    resultado = pd.DataFrame(
        {
            "cve_mun": ultimo["cve_mun"].astype(int).to_numpy(),
            "nombre": ultimo.get(
                "nom_mun", pd.Series(index=ultimo.index, dtype="object")
            ).to_numpy(),
            "mes_base": ultimo["periodo"].astype(str).to_numpy(),
            "periodo_pronostico": (ultimo["periodo"] + horizonte).astype(str).to_numpy(),
            "divorcios_ultimo_mes": ultimo["y"].to_numpy(),
            "pronostico": predecir_dataframe(modelo, meta, ultimo),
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
    pronostico.to_csv(destino, index=False, lineterminator="\n")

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
