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
from divorcios.performance import guardar_pronostico

log = get_logger(__name__)

ARCHIVO_PANEL_COMPLETO = "panel_completo.csv"


def _filas_de_entrada(
    panel: pd.DataFrame,
    features: list[str],
    horizonte: int,
    periodo_objetivo: pd.Period | None = None,
) -> pd.DataFrame:
    """Filas con las que se predice: la última de cada municipio o la de un mes dado."""
    util = panel.dropna(subset=features)
    if util.empty:
        raise ValueError("El panel no tiene filas con features completas.")

    if periodo_objetivo is None:
        util = util.sort_values(["cve_mun", "periodo"])
        return util.groupby("cve_mun", sort=False, observed=True).tail(1).copy()

    base = periodo_objetivo - horizonte
    filas = util.loc[util["periodo"] == base].copy()
    if filas.empty:
        disponibles = util["periodo"]
        raise ValueError(
            f"No hay variables para {base} (se pediría pronosticar {periodo_objetivo}). "
            f"Rango disponible: {disponibles.min()} a {disponibles.max()}."
        )
    return filas


def pronosticar(
    cfg: Config, modelo, meta: dict, periodo: str | None = None
) -> pd.DataFrame:
    """Pronostica todos los municipios.

    Sin ``periodo`` pronostica el mes siguiente al último con datos. Con
    ``periodo`` (``AAAA-MM``) pronostica ese mes a partir del anterior, lo que
    permite reconstruir un pronóstico pasado y contrastarlo con el conteo real.
    """
    ruta = cfg.processed_dir / ARCHIVO_PANEL_COMPLETO
    if not ruta.is_file():
        raise FileNotFoundError(f"No existe {ruta}. Ejecuta primero: divorcios-build")

    panel = pd.read_csv(ruta)
    panel["periodo"] = pd.PeriodIndex(panel["periodo"].astype(str), freq="M")

    features: list[str] = meta["modelo"]["features"]
    horizonte = int(meta.get("config", {}).get("features", {}).get("horizonte", 1))
    objetivo = pd.Period(periodo, freq="M") if periodo else None

    entrada = _filas_de_entrada(panel, features, horizonte, objetivo)

    resultado = pd.DataFrame(
        {
            "cve_mun": entrada["cve_mun"].astype(int).to_numpy(),
            "nombre": entrada.get(
                "nom_mun", pd.Series(index=entrada.index, dtype="object")
            ).to_numpy(),
            "mes_base": entrada["periodo"].astype(str).to_numpy(),
            "periodo_pronostico": (entrada["periodo"] + horizonte).astype(str).to_numpy(),
            "divorcios_ultimo_mes": entrada["y"].to_numpy(),
            "pronostico": predecir_dataframe(modelo, meta, entrada),
        }
    )
    resultado["pronostico"] = resultado["pronostico"].clip(lower=0).round(2)
    return resultado.sort_values("pronostico", ascending=False).reset_index(drop=True)


def pronosticar_siguiente_mes(cfg: Config, modelo, meta: dict) -> pd.DataFrame:
    """Atajo para el mes siguiente al último con datos (lo usa la API)."""
    return pronosticar(cfg, modelo, meta)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pronostica el siguiente mes.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--modelo", type=Path, default=None, help="Directorio del modelo")
    parser.add_argument("--salida", type=Path, default=None)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument(
        "--periodo",
        default=None,
        help=(
            "Mes a pronosticar en formato AAAA-MM. Por omisión, el siguiente al último "
            "con datos. Sirve para reconstruir un pronóstico pasado y auditarlo."
        ),
    )
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config)

    try:
        modelo, meta = cargar_modelo(cfg, args.modelo)
        pronostico = pronosticar(cfg, modelo, meta, args.periodo)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        log.error("%s", exc)
        return 1

    destino = args.salida or (cfg.reports_dir / "pronostico_siguiente_mes.csv")
    destino.parent.mkdir(parents=True, exist_ok=True)
    pronostico.to_csv(destino, index=False, lineterminator="\n")

    # Registro permanente: sin esto el monitoreo del desempeño no puede
    # contrastar una predicción vieja con el conteo real del mes pronosticado.
    ruta_ledger = guardar_pronostico(cfg, pronostico, meta)

    print()
    print("=" * 78)
    print(f"PRONÓSTICO — {pronostico['periodo_pronostico'].iloc[0]}")
    print("=" * 78)
    print(pronostico.head(args.top).to_string(index=False))
    print("-" * 78)
    print(f"Total estatal pronosticado: {pronostico['pronostico'].sum():.0f} divorcios")
    print(f"Escrito en {destino}")
    print(f"Registrado en {ruta_ledger}")
    print("=" * 78)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
