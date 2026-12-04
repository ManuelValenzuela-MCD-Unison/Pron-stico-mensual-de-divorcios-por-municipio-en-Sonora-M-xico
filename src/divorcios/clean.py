"""Limpieza: tipado, llaves, fechas derivadas y validación de rangos.

Decisiones deliberadas:

1. **No se eliminan duplicados exactos.** La tabla de divorcios no tiene
   llave a nivel registro y las edades vienen vacías en muchas filas, así
   que dos renglones idénticos pueden ser dos divorcios distintos. Como el
   objetivo es un *conteo* de eventos, descartarlos subestimaría el total.
   Se reportan, no se borran.
2. **Las edades imposibles se vuelven nulas, no se recortan.** Un divorcio
   a los 2 años de edad es un error de captura; recortarlo a 12 inventaría
   información. Se marca como nulo y se cuenta.
3. **El código de municipio se construye.** Los CSV solo traen el número
   de municipio (1-72); la clave completa se arma como ``26000 + municipio``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from divorcios.config import Config
from divorcios.hallazgos import Hallazgo, Reporte
from divorcios.logs import get_logger

log = get_logger(__name__)

SEXO_VALIDO = {"M", "F", "I", "T"}
GM_ORDEN = {"muy bajo": 0, "bajo": 1, "medio": 2, "alto": 3, "muy alto": 4}


@dataclass
class DatosLimpios:
    divorcios: pd.DataFrame
    matrimonios: pd.DataFrame
    marginacion: pd.DataFrame
    marginacion_historica: pd.DataFrame
    reporte: Reporte = field(default_factory=Reporte)


def _num(serie) -> pd.Series:
    return pd.to_numeric(serie, errors="coerce")


def fecha_desde_partes(df: pd.DataFrame, anio: str, mes: str, dia: str) -> pd.Series:
    """Construye una fecha a partir de columnas de año, mes y día sueltas."""
    return pd.to_datetime(
        {
            "year": _num(df[anio]),
            "month": _num(df[mes]),
            "day": _num(df[dia]),
        },
        errors="coerce",
    )


def cve_municipio(municipio: pd.Series, cve_ent: int) -> pd.Series:
    """``1`` -> ``26001``; los valores fuera de rango quedan como nulos."""
    mun = _num(municipio).round()
    mun = mun.where((mun >= 1) & (mun <= 999))
    return (cve_ent * 1000 + mun).astype("Int64")


def _limpiar_edades(df: pd.DataFrame, cols: list[str], cfg: Config, reporte: Reporte) -> None:
    for col in cols:
        if col not in df.columns:
            continue
        original = _num(df[col])
        fuera = (original < cfg.validation.edad_min) | (original > cfg.validation.edad_max)
        fuera = fuera & original.notna()
        if fuera.any():
            valores = sorted(original[fuera].unique().tolist())
            reporte.add(
                Hallazgo(
                    check="edad_fuera_de_rango",
                    tabla=col,
                    severidad="advertencia",
                    afectados=int(fuera.sum()),
                    total=len(df),
                    detalle=f"rango [{cfg.validation.edad_min},{cfg.validation.edad_max}]; valores={valores[:12]}",
                )
            )
        df[col] = original.where(~fuera)


def _limpiar_sexo(df: pd.DataFrame, cols: list[str], reporte: Reporte) -> None:
    for col in cols:
        if col not in df.columns:
            continue
        normalizado = df[col].astype("string").fillna("").str.strip().str.upper()
        invalidos = normalizado.ne("") & ~normalizado.isin(SEXO_VALIDO)
        if invalidos.any():
            reporte.add(
                Hallazgo(
                    check="sexo_no_valido",
                    tabla=col,
                    severidad="advertencia",
                    afectados=int(invalidos.sum()),
                    total=len(df),
                    detalle=f"valores={sorted(normalizado[invalidos].unique().tolist())}",
                )
            )
        df[col] = normalizado.mask(normalizado == "")


def _reportar_duplicados(df: pd.DataFrame, cols: list[str], tabla: str, reporte: Reporte) -> None:
    """Cuenta filas idénticas en TODAS las columnas de contenido.

    Comparar solo municipio y fecha marcaría como duplicado a cualquier par
    de divorcios del mismo día en la misma ciudad, que es lo normal.
    """
    columnas = [c for c in cols if c in df.columns]
    dup = df.duplicated(subset=columnas, keep="first")
    if dup.any():
        reporte.add(
            Hallazgo(
                check="duplicados_exactos",
                tabla=tabla,
                severidad="info",
                afectados=int(dup.sum()),
                total=len(df),
                detalle="se conservan: el conteo de eventos no tiene llave de registro",
            )
        )


def limpiar_divorcios(crudo: pd.DataFrame, cfg: Config, reporte: Reporte) -> pd.DataFrame:
    if crudo.empty:
        return pd.DataFrame()

    df = crudo.copy()
    reporte.add(
        Hallazgo("registros", "divorcios", "info", len(df), len(df), "filas leídas")
    )

    cols_texto = [c for c in crudo.columns if c not in {"archivo", "anio_archivo"}]
    _reportar_duplicados(df, cols_texto, "divorcios", reporte)

    df["cve_mun"] = cve_municipio(df["municipio"], cfg.data.cve_ent)

    df["fecha_divorcio"] = fecha_desde_partes(df, "anio_registro", "mes_registro", "dia_registro")
    sin_fecha = df["fecha_divorcio"].isna()
    if sin_fecha.any():
        reporte.add(
            Hallazgo(
                "fecha_divorcio_invalida",
                "divorcios",
                "advertencia",
                int(sin_fecha.sum()),
                len(df),
                "año/mes/día fuera de rango o nulos",
            )
        )
    df["anio_divorcio"] = df["fecha_divorcio"].dt.year
    df["mes_divorcio"] = df["fecha_divorcio"].dt.month

    # Fecha de matrimonio: formato mixto d/m/AAAA (día primero) en los 10 archivos.
    df["fecha_matrimonio"] = pd.to_datetime(
        df["fecha_matrimonio"].astype("string").str.strip(),
        format="%d/%m/%Y",
        errors="coerce",
    )
    restantes = df["fecha_matrimonio"].isna() & df["fecha_matrimonio"].notna()
    if restantes.any():  # pragma: no cover - red de seguridad
        df.loc[restantes, "fecha_matrimonio"] = pd.to_datetime(
            crudo.loc[restantes, "fecha_matrimonio"], dayfirst=True, errors="coerce"
        )

    faltante_fmat = df["fecha_matrimonio"].isna()
    if faltante_fmat.any():
        reporte.add(
            Hallazgo(
                "fecha_matrimonio_ausente",
                "divorcios",
                "advertencia",
                int(faltante_fmat.sum()),
                len(df),
                "no se puede calcular la duración del matrimonio",
            )
        )

    duracion = (df["fecha_divorcio"] - df["fecha_matrimonio"]).dt.days / 365.25
    negativas = duracion < 0
    if negativas.any():
        reporte.add(
            Hallazgo(
                "duracion_negativa",
                "divorcios",
                "advertencia",
                int(negativas.sum()),
                int(duracion.notna().sum()),
                "el divorcio es anterior al matrimonio; la duración queda nula",
            )
        )
    df["duracion_anios"] = duracion.where(duracion >= 0)

    fuero_nunca_casados = df["anio_divorcio"].notna() & (df["fecha_matrimonio"].isna())
    if fuero_nunca_casados.any():
        reporte.add(
            Hallazgo(
                "duracion_desconocida",
                "divorcios",
                "info",
                int(fuero_nunca_casados.sum()),
                len(df),
                "divorcios sin fecha de matrimonio registrada",
            )
        )

    _limpiar_edades(df, ["edad_div1", "edad_div2"], cfg, reporte)
    _limpiar_sexo(df, ["sexo_div1", "sexo_div2"], reporte)

    df["edad_al_casar1"] = df["edad_div1"] - df["duracion_anios"]
    df["edad_al_casar2"] = df["edad_div2"] - df["duracion_anios"]

    log.info(
        "divorcios limpios: %d filas, %d con fecha de divorcio válida",
        len(df),
        int(df["fecha_divorcio"].notna().sum()),
    )
    return df


def limpiar_matrimonios(crudo: pd.DataFrame, cfg: Config, reporte: Reporte) -> pd.DataFrame:
    if crudo.empty:
        return pd.DataFrame()

    df = crudo.copy()
    reporte.add(Hallazgo("registros", "matrimonios", "info", len(df), len(df), "filas leídas"))

    cols_texto = [c for c in crudo.columns if c not in {"archivo", "anio_archivo"}]
    _reportar_duplicados(df, cols_texto, "matrimonios", reporte)

    df["cve_mun"] = cve_municipio(df["municipio"], cfg.data.cve_ent)
    df["fecha_matrimonio"] = fecha_desde_partes(
        df, "anio_matrimonio", "mes_matrimonio", "dia_matrimonio"
    )

    sin_fecha = df["fecha_matrimonio"].isna()
    if sin_fecha.any():
        reporte.add(
            Hallazgo(
                "fecha_matrimonio_invalida",
                "matrimonios",
                "error",
                int(sin_fecha.sum()),
                len(df),
                "año/mes/día fuera de rango o nulos",
            )
        )
        df = df.loc[~sin_fecha].copy()

    df["anio_matrimonio"] = df["fecha_matrimonio"].dt.year
    df["mes_matrimonio"] = df["fecha_matrimonio"].dt.month

    _limpiar_edades(df, ["edad_cty1", "edad_cty2"], cfg, reporte)
    _limpiar_sexo(df, ["sexo_cty1", "sexo_cty2"], reporte)

    df["diferencia_edad"] = (df["edad_cty1"] - df["edad_cty2"]).abs()

    log.info("matrimonios limpios: %d filas", len(df))
    return df


def _monto(serie: pd.Series) -> pd.Series:
    """Convierte ' 506 274 ' o '1,234' a número."""
    limpio = (
        serie.astype("string")
        .fillna("")
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(limpio.replace("", None), errors="coerce")


def _grado_ordinal(serie: pd.Series) -> pd.Series:
    limpio = serie.astype("string").fillna("").str.strip().str.lower()
    return limpio.map(GM_ORDEN).astype("Int64")


def limpiar_marginacion(crudo: pd.DataFrame, cfg: Config, reporte: Reporte) -> pd.DataFrame:
    if crudo.empty:
        return pd.DataFrame()

    df = crudo.copy()
    df["cve_mun"] = _num(df["cve_mun"]).astype("Int64")
    df["cve_ent"] = _num(df["cve_ent"]).astype("Int64")
    df["pob_tot"] = _monto(df["pob_tot"])
    df["im_2020"] = _num(df["im_2020"])
    df["gm_2020"] = df["gm_2020"].astype("string").str.strip()
    df["gm_ordinal"] = _grado_ordinal(df["gm_2020"])

    esperado = cfg.data.cve_ent * 1000
    df = df.loc[df["cve_ent"] == cfg.data.cve_ent].copy()
    if df.empty:
        reporte.add(
            Hallazgo(
                "entidad_sin_datos",
                "marginacion",
                "error",
                0,
                len(crudo),
                f"no hay filas con CVE_ENT={cfg.data.cve_ent}",
            )
        )
        return df

    faltantes = expectativa_municipios(df, cfg)
    if faltantes:
        reporte.add(
            Hallazgo(
                "municipios_faltantes",
                "marginacion",
                "advertencia",
                len(faltantes),
                cfg.data.n_municipios,
                f"esperado {cfg.data.n_municipios}, faltan {faltantes[:20]}",
            )
        )

    nulos = df[["im_2020", "pob_tot"]].isna().any(axis=1)
    if nulos.any():
        reporte.add(
            Hallazgo(
                "valores_nulos",
                "marginacion",
                "advertencia",
                int(nulos.sum()),
                len(df),
                "IM_2020 o POB_TOT vacíos",
            )
        )

    assert esperado % 1000 == 0
    log.info("marginación limpia: %d municipios", len(df))
    return df


def expectativa_municipios(df: pd.DataFrame, cfg: Config) -> list[int]:
    """Municipios esperados (1..n) que no aparecen."""
    presentes = set(df["cve_mun"].dropna().astype(int) % 1000)
    return sorted(set(range(1, cfg.data.n_municipios + 1)) - presentes)


def limpiar_marginacion_historica(crudo: pd.DataFrame, cfg: Config, reporte: Reporte) -> pd.DataFrame:
    """Índice de marginación 2015 (y 2010) para la entidad, desde el xlsx de CONAPO."""
    if crudo.empty:
        return pd.DataFrame()

    df = crudo.copy()
    df["cve_mun"] = _num(df["cve_mun"]).astype("Int64")
    df["cve_ent"] = _num(df["cve_ent"]).astype("Int64")
    df["anio"] = _num(df["anio"]).astype("Int64")
    df["pob_tot"] = _monto(df["pob_tot"])
    df["im"] = _num(df["im"])
    df["gm"] = df["gm"].astype("string").str.strip()

    df = df.loc[df["cve_ent"] == cfg.data.cve_ent].copy()
    df = df.loc[df["anio"].isin([2010, 2015])].copy()
    df = df.loc[:, ["cve_mun", "anio", "pob_tot", "im", "gm"]]

    anchos = df.groupby("anio", observed=True).size().to_dict()
    reporte.add(Hallazgo("anios_disponibles", "marginacion_historica", "info", len(df), len(df), f"{anchos}"))
    log.info("marginación histórica: %s", anchos)
    return df


def limpiar_todo(crudo, cfg: Config) -> DatosLimpios:
    """Aplica la limpieza a los cuatro insumos conservando el reporte."""
    reporte = crudo.reporte
    return DatosLimpios(
        divorcios=limpiar_divorcios(crudo.divorcios, cfg, reporte),
        matrimonios=limpiar_matrimonios(crudo.matrimonios, cfg, reporte),
        marginacion=limpiar_marginacion(crudo.marginacion, cfg, reporte),
        marginacion_historica=limpiar_marginacion_historica(
            crudo.marginacion_historica, cfg, reporte
        ),
        reporte=reporte,
    )
