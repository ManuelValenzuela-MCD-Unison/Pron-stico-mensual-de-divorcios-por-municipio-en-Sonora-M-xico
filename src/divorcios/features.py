"""Construcción del panel mensual municipio × mes y de las variables del modelo.

Diseño para evitar fuga de información:

- Todo lo que entra a la matriz ``X`` de la fila ``(municipio, t)`` usa
  información disponible **hasta el mes t** (lags y medias móviles
  desplazadas un mes).
- El objetivo es el conteo de divorcios en ``t + h``.
- Los años truncados (2015-2019) se marcan como ``NaN`` en la serie de
  divorcios, de modo que sus lags se propagan como nulos en lugar de
  contaminar el entrenamiento con conteos incompletos.
- El calentamiento se declara de forma explícita: las primeras
  ``meses_calentamiento`` observaciones de la ventana no entran al modelo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from divorcios.config import Config
from divorcios.logs import get_logger
from divorcios.validate import Ventana

log = get_logger(__name__)

FEATURES_DINAMICAS = ["y", "mat"]
FEATURES_CALENDARIO = ["mes_sin", "mes_cos"]
FEATURES_TENDENCIA = ["t"]
FEATURES_TAMANO = ["log_pob"]
FEATURES_MARGINACION = ["im_2020", "gm_ordinal", "delta_gm", "delta_im_z"]
FEATURES_CONTEXTO = ["covid"]

# Variables que no cambian dentro de un municipio. Son colineales con los
# efectos fijos, así que se excluyen cuando el modelo los usa.
FEATURES_ESTATICAS = FEATURES_TAMANO + FEATURES_MARGINACION


@dataclass
class Panel:
    """Resultado de la ingeniería de variables."""

    completo: pd.DataFrame
    modelo: pd.DataFrame
    features: list[str]
    objetivo: str
    metadatos: dict[str, Any] = field(default_factory=dict)


def _periodo(anio: pd.Series, mes: pd.Series) -> pd.Series:
    """Convierte columnas de año y mes en una serie de periodos mensuales."""
    fechas = pd.to_datetime(
        {
            "year": anio.astype("int64").to_numpy(),
            "month": mes.astype("int64").to_numpy(),
            "day": 1,
        }
    )
    return pd.Series(fechas).dt.to_period("M")


def _conteo_mensual(
    df: pd.DataFrame, col_anio: str, col_mes: str, nombre: str
) -> pd.DataFrame:
    """Cuenta eventos por municipio y mes."""
    valido = df.dropna(subset=["cve_mun", col_anio, col_mes])
    if valido.empty:
        return pd.DataFrame(columns=["cve_mun", "periodo", nombre])
    tmp = pd.DataFrame(
        {
            "cve_mun": valido["cve_mun"].astype("int64"),
            "periodo": _periodo(valido[col_anio], valido[col_mes]),
        }
    )
    return (
        tmp.groupby(["cve_mun", "periodo"], observed=True)
        .size()
        .rename(nombre)
        .reset_index()
    )


def _covariables_estaticas(
    marginacion: pd.DataFrame,
    historica: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    """Población, índice de marginación 2020 y cambio 2015->2020 por municipio.

    Ojo: el índice del xlsx (2015) está estandarizado y el del CSV (2020)
    viene en escala 0-100. No son comparables directamente, así que el
    cambio se calcula sobre puntajes z dentro de Sonora, y además sobre el
    grado de marginación (variable ordinal), que sí es comparable.
    """
    cols = ["cve_mun", "pob_tot", "im_2020", "gm_ordinal"]
    stat = marginacion.loc[:, cols].drop_duplicates("cve_mun").copy()
    if "nom_mun" in marginacion.columns:
        stat["nom_mun"] = (
            marginacion.drop_duplicates("cve_mun").set_index("cve_mun").loc[stat["cve_mun"], "nom_mun"]
        ).to_numpy()
    stat["pob_tot"] = stat["pob_tot"].clip(lower=1)
    stat["log_pob"] = np.log(stat["pob_tot"])

    stat["im_2020_z"] = _z(stat["im_2020"])

    if not historica.empty:
        h15 = historica.loc[historica["anio"] == 2015, ["cve_mun", "im", "gm"]].copy()
        h15["im_2015_z"] = _z(h15["im"])
        h15["gm_2015"] = _grado_ordinal(h15["gm"])
        stat = stat.merge(h15[["cve_mun", "im_2015_z", "gm_2015"]], on="cve_mun", how="left")
        stat["delta_im_z"] = stat["im_2020_z"] - stat["im_2015_z"]
        stat["delta_gm"] = (stat["gm_ordinal"] - stat["gm_2015"]).astype("float")
        sin_delta = stat["delta_gm"].isna()
        if sin_delta.any():
            log.warning(
                "Sin índice de 2015 para %d municipios; delta_gm y delta_im_z se imputan a 0",
                int(sin_delta.sum()),
            )
        stat["delta_gm"] = stat["delta_gm"].fillna(0.0)
        stat["delta_im_z"] = stat["delta_im_z"].fillna(0.0)
    else:
        stat["gm_2015"] = np.nan
        stat["delta_gm"] = 0.0
        stat["delta_im_z"] = 0.0
        log.warning("Sin marginación histórica: delta_gm y delta_im_z quedan en 0")

    columnas_salida = ["cve_mun", "pob_tot", "log_pob", "im_2020", "gm_ordinal", "gm_2015", "delta_gm", "delta_im_z"]
    if "nom_mun" in stat.columns:
        columnas_salida.insert(1, "nom_mun")
    return stat.loc[:, columnas_salida]


def _z(serie: pd.Series) -> pd.Series:
    sd = serie.std(ddof=0)
    if not sd or pd.isna(sd):
        return serie * 0.0
    return (serie - serie.mean()) / sd


def _grado_ordinal(serie: pd.Series) -> pd.Series:
    orden = {"muy bajo": 0, "bajo": 1, "medio": 2, "alto": 3, "muy alto": 4}
    return serie.astype("string").str.strip().str.lower().map(orden).astype("float")


def _lags_y_medias(
    df: pd.DataFrame,
    columna: str,
    lags: list[int],
    ventanas: list[int],
) -> dict[str, pd.Series]:
    """Lags y medias móviles desplazadas un mes (excluyen el mes actual)."""
    grupo = df.groupby("cve_mun", sort=False, observed=True)[columna]
    salida: dict[str, pd.Series] = {}
    for k in lags:
        salida[f"{columna}_lag{k}"] = grupo.shift(k)
    for k in ventanas:
        salida[f"{columna}_roll{k}"] = grupo.transform(
            lambda s, k=k: s.shift(1).rolling(k, min_periods=k).mean()
        )
    return salida


def construir_panel(
    divorcios: pd.DataFrame,
    matrimonios: pd.DataFrame,
    marginacion: pd.DataFrame,
    historica: pd.DataFrame,
    ventana: Ventana,
    cfg: Config,
) -> Panel:
    """Arma el panel completo y la matriz lista para modelar."""
    if marginacion.empty:
        raise ValueError("La marginación es necesaria para construir el panel.")

    municipios = sorted(marginacion["cve_mun"].dropna().astype("int64").unique().tolist())
    periodos = pd.period_range(
        start=f"{cfg.data.anio_min:04d}-01",
        end=f"{cfg.data.anio_max:04d}-12",
        freq="M",
    )
    log.info(
        "Rejilla base: %d municipios × %d meses = %d celdas",
        len(municipios),
        len(periodos),
        len(municipios) * len(periodos),
    )

    indice = pd.MultiIndex.from_product([municipios, periodos], names=["cve_mun", "periodo"])
    base = pd.DataFrame(index=indice).reset_index()

    # --- conteos observados ------------------------------------------------
    div_m = _conteo_mensual(divorcios, "anio_divorcio", "mes_divorcio", "y_raw")
    mat_m = _conteo_mensual(matrimonios, "anio_matrimonio", "mes_matrimonio", "mat")

    base = base.merge(div_m, on=["cve_mun", "periodo"], how="left")
    base = base.merge(mat_m, on=["cve_mun", "periodo"], how="left")

    anios_validos = set(int(a) for a in ventana.anios)
    base["y"] = base["y_raw"].fillna(0.0)
    truncados = ~base["periodo"].dt.year.isin(anios_validos)
    base.loc[truncados, "y"] = np.nan
    base["mat"] = base["mat"].fillna(0.0)

    # --- covariables estáticas --------------------------------------------
    stat = _covariables_estaticas(marginacion, historica, cfg)
    base = base.merge(stat, on="cve_mun", how="left")

    # --- calendario y contexto --------------------------------------------
    mes = base["periodo"].dt.month.astype(int)
    base["mes"] = mes
    base["anio"] = base["periodo"].dt.year.astype(int)
    # `sin`/`cos` no son bit a bit iguales entre implementaciones de la
    # librería matemática (MSVC en Windows, glibc en Linux): difieren en el
    # último bit y eso cambia el SHA-256 del CSV. Redondear a 12 decimales
    # hace el panel byte-idéntico entre plataformas sin perder precisión útil.
    base["mes_sin"] = np.round(np.sin(2 * np.pi * mes / 12.0), 12)
    base["mes_cos"] = np.round(np.cos(2 * np.pi * mes / 12.0), 12)

    # Tendencia lineal en meses desde el inicio del panel. Captura el
    # crecimiento sostenido (2021: 5,548 divorcios -> 2024: 6,786) que los
    # interceptos por municipio, al ser promedios del periodo de
    # entrenamiento, no pueden representar.
    origen = periodos[0]
    base["t"] = (base["periodo"].dt.year - origen.year) * 12 + (
        base["periodo"].dt.month - origen.month
    )

    p_ini = pd.Period(cfg.features.covid_desde, freq="M")
    p_fin = pd.Period(cfg.features.covid_hasta, freq="M")
    base["covid"] = ((base["periodo"] >= p_ini) & (base["periodo"] <= p_fin)).astype(int)

    # --- lags (requieren orden estable) ------------------------------------
    base = base.sort_values(["cve_mun", "periodo"]).reset_index(drop=True)
    for columna in FEATURES_DINAMICAS:
        for nombre, serie in _lags_y_medias(
            base, columna, cfg.features.lags, cfg.features.ventanas_roll
        ).items():
            base[nombre] = serie

    # --- objetivo ----------------------------------------------------------
    h = cfg.features.horizonte
    base["y_objetivo"] = base.groupby("cve_mun", sort=False, observed=True)["y"].shift(-h)
    base["mes_objetivo"] = base["periodo"] + h

    # --- recorte a la ventana de modelado ---------------------------------
    inicio_modelado = pd.Period(ventana.desde, freq="M") + int(cfg.features.meses_calentamiento)
    log.info(
        "Modelado desde %s (ventana inicia %s + %d meses de calentamiento)",
        inicio_modelado,
        ventana.desde,
        cfg.features.meses_calentamiento,
    )

    features = (
        [f"y_lag{k}" for k in cfg.features.lags]
        + [f"y_roll{k}" for k in cfg.features.ventanas_roll]
        + [f"mat_lag{k}" for k in cfg.features.lags]
        + [f"mat_roll{k}" for k in cfg.features.ventanas_roll]
        + FEATURES_CALENDARIO
        + FEATURES_TENDENCIA
        + FEATURES_TAMANO
        + (FEATURES_MARGINACION if cfg.features.incluir_marginacion else [])
        + FEATURES_CONTEXTO
    )
    faltantes = [c for c in features if c not in base.columns]
    if faltantes:  # pragma: no cover - protección ante configuraciones raras
        raise KeyError(f"Faltan columnas de features: {faltantes}")

    candidato = base.loc[base["periodo"] >= inicio_modelado].copy()
    requeridas = features + ["y_objetivo"]
    completo_n = len(candidato)
    modelo = candidato.dropna(subset=requeridas).copy()

    descartadas = completo_n - len(modelo)
    log.info(
        "Filas candidatas=%d, utilizables=%d, descartadas=%d (lags u objetivo nulos)",
        completo_n,
        len(modelo),
        descartadas,
    )
    if modelo.empty:
        raise ValueError("El panel de modelado quedó vacío: revisa la ventana y los lags.")

    metadatos = {
        "ventana": ventana.to_dict(),
        "horizonte": h,
        "inicio_modelado": str(inicio_modelado),
        "n_municipios": int(modelo["cve_mun"].nunique()),
        "n_filas": int(len(modelo)),
        "filas_candidatas": int(completo_n),
        "filas_descartadas": int(descartadas),
        "features": features,
        "objetivo": "y_objetivo",
        "rango_objetivo": [
            str(modelo["mes_objetivo"].min()),
            str(modelo["mes_objetivo"].max()),
        ],
        "media_objetivo": float(modelo["y_objetivo"].mean()),
        "pct_ceros_objetivo": float((modelo["y_objetivo"] == 0).mean()),
        "incluye_marginacion": bool(cfg.features.incluir_marginacion),
    }
    return Panel(
        completo=base,
        modelo=modelo.reset_index(drop=True),
        features=features,
        objetivo="y_objetivo",
        metadatos=metadatos,
    )
