"""Ingesta: localiza, lee y apila los archivos crudos de `data/`.

El resultado es un conjunto de DataFrames en texto, con nombres de columna
canónicos, más un inventario (huellas SHA-256, codificación, filas) que se
guarda como evidencia de reproducibilidad.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from divorcios.config import Config
from divorcios.hallazgos import Hallazgo, Reporte
from divorcios.logs import get_logger
from divorcios.readers import (
    COLUMNAS_DIVORCIOS,
    COLUMNAS_MATRIMONIOS,
    ErrorLectura,
    estandarizar_columnas,
    read_csv_robusto,
    read_xlsx_hoja,
    sha256_archivo,
    sniff_encoding,
)

log = get_logger(__name__)

PATRON_ANIO = re.compile(r"(\d{4})")
HOJA_MARGINACION = "Base_Indice_de_marginacion_muni"

# Columnas que el xlsx histórico necesita para calcular el índice de 2015.
COLUMNAS_MARGINACION_HIST = ["cve_mun", "cve_ent", "mun", "pob_tot", "im", "gm", "anio"]


@dataclass
class DatosCrudos:
    """Los cuatro insumos del proyecto, en texto y sin tipar."""

    divorcios: pd.DataFrame
    matrimonios: pd.DataFrame
    marginacion: pd.DataFrame
    marginacion_historica: pd.DataFrame
    inventario: pd.DataFrame = field(default_factory=pd.DataFrame)
    reporte: Reporte = field(default_factory=Reporte)


def _canonicalizar(
    df: pd.DataFrame,
    canonicas: list[str],
    archivo: str,
    tabla: str,
    reporte: Reporte,
) -> pd.DataFrame:
    """Selecciona las columnas canónicas y reporta faltantes y sobrantes."""
    faltantes = [c for c in canonicas if c not in df.columns]
    if faltantes:
        for col in faltantes:
            df[col] = ""
        reporte.add(
            Hallazgo(
                check="columnas_faltantes",
                tabla=tabla,
                severidad="error",
                afectados=len(faltantes),
                total=len(canonicas),
                detalle=f"{archivo}: {faltantes}",
            )
        )
    sobrantes = [c for c in df.columns if c not in canonicas]
    if sobrantes:
        reporte.add(
            Hallazgo(
                check="columnas_sobrantes",
                tabla=tabla,
                severidad="info",
                afectados=len(sobrantes),
                total=df.shape[1],
                detalle=f"{archivo}: {sobrantes}",
            )
        )
    return df.loc[:, canonicas]


def _anio_de_archivo(nombre: str) -> int | None:
    m = PATRON_ANIO.search(nombre)
    return int(m.group(1)) if m else None


def _listar(raw_dir: Path) -> list[Path]:
    return sorted(p for p in raw_dir.iterdir() if p.is_file())


def _clasificar(path: Path) -> str:
    nombre = path.name.lower()
    if nombre.startswith("divorcio"):
        return "divorcios"
    if nombre.startswith("matrimonio"):
        return "matrimonios"
    if "indice" in nombre and path.suffix.lower() in {".xlsx", ".xls"}:
        return "marginacion_historica"
    if nombre.startswith("marginacion"):
        return "marginacion"
    return "desconocido"


def _cargar_serie(
    cfg: Config,
    tabla: str,
    canonicas: list[str],
    reporte: Reporte,
    inventario: list[dict],
) -> pd.DataFrame:
    """Lee y apila todos los archivos anuales de divorcios o matrimonios."""
    archivos = [p for p in _listar(cfg.raw_dir) if _clasificar(p) == tabla]
    if not archivos:
        reporte.add(
            Hallazgo("sin_archivos", tabla, "error", 0, 0, f"no hay archivos en {cfg.raw_dir}")
        )
        return pd.DataFrame(columns=canonicas + ["archivo", "anio_archivo"])

    anios_presentes: set[int] = set()
    partes: list[pd.DataFrame] = []

    for path in archivos:
        try:
            crudo = read_csv_robusto(path)
        except ErrorLectura as exc:
            reporte.add(Hallazgo("error_lectura", tabla, "error", 0, 0, f"{path.name}: {exc}"))
            continue

        crudo = estandarizar_columnas(crudo)
        crudo = _canonicalizar(crudo, canonicas, path.name, tabla, reporte)

        anio = _anio_de_archivo(path.name)
        if anio is not None:
            anios_presentes.add(anio)
        crudo["archivo"] = path.name
        crudo["anio_archivo"] = anio

        inventario.append(
            {
                "archivo": path.name,
                "tipo": tabla,
                "filas": len(crudo),
                "columnas": len(canonicas),
                "encoding": sniff_encoding(path),
                "sha256": sha256_archivo(path),
            }
        )
        partes.append(crudo)
        log.debug("Leído %s (%d filas, %s)", path.name, len(crudo), inventario[-1]["encoding"])

    esperados = set(range(cfg.data.anio_min, cfg.data.anio_max + 1))
    faltan = sorted(esperados - anios_presentes)
    if faltan:
        reporte.add(
            Hallazgo("anios_faltantes", tabla, "advertencia", len(faltan), len(esperados), f"{faltan}")
        )

    if not partes:
        return pd.DataFrame(columns=canonicas + ["archivo", "anio_archivo"])

    df = pd.concat(partes, ignore_index=True)
    log.info("%s: %d archivos, %d filas", tabla, len(partes), len(df))
    return df


def _cargar_marginacion(cfg: Config, reporte: Reporte, inventario: list[dict]) -> pd.DataFrame:
    archivos = [p for p in _listar(cfg.raw_dir) if _clasificar(p) == "marginacion"]
    if not archivos:
        reporte.add(
            Hallazgo("sin_archivos", "marginacion", "error", 0, 0, "falta el CSV de marginación")
        )
        return pd.DataFrame()

    path = archivos[0]
    df = estandarizar_columnas(read_csv_robusto(path))
    inventario.append(
        {
            "archivo": path.name,
            "tipo": "marginacion",
            "filas": len(df),
            "columnas": df.shape[1],
            "encoding": sniff_encoding(path),
            "sha256": sha256_archivo(path),
        }
    )
    log.info("marginacion: %s (%d filas)", path.name, len(df))
    return df


def _cargar_marginacion_historica(
    cfg: Config, reporte: Reporte, inventario: list[dict]
) -> pd.DataFrame:
    archivos = [p for p in _listar(cfg.raw_dir) if _clasificar(p) == "marginacion_historica"]
    if not archivos:
        reporte.add(
            Hallazgo(
                "sin_archivos",
                "marginacion_historica",
                "advertencia",
                0,
                0,
                "falta el xlsx 1990-2015; no se podrá calcular el delta del índice",
            )
        )
        return pd.DataFrame()

    path = archivos[0]
    df = read_xlsx_hoja(path, HOJA_MARGINACION)
    df = estandarizar_columnas(df)
    inventario.append(
        {
            "archivo": path.name,
            "tipo": "marginacion_historica",
            "filas": len(df),
            "columnas": df.shape[1],
            "encoding": "excel",
            "sha256": sha256_archivo(path),
        }
    )

    faltantes = [c for c in COLUMNAS_MARGINACION_HIST if c not in df.columns]
    if faltantes:
        reporte.add(
            Hallazgo(
                "columnas_faltantes",
                "marginacion_historica",
                "error",
                len(faltantes),
                len(COLUMNAS_MARGINACION_HIST),
                f"{faltantes}",
            )
        )
        return pd.DataFrame()

    df = df.loc[:, COLUMNAS_MARGINACION_HIST]
    log.info("marginacion_historica: %s (%d filas)", path.name, len(df))
    return df


def cargar_crudo(cfg: Config) -> DatosCrudos:
    """Carga los cuatro insumos y deja el inventario con huellas."""
    if not cfg.raw_dir.is_dir():
        raise FileNotFoundError(f"No existe el directorio de datos crudos: {cfg.raw_dir}")

    reporte = Reporte()
    inventario: list[dict] = []

    divorcios = _cargar_serie(cfg, "divorcios", COLUMNAS_DIVORCIOS, reporte, inventario)
    matrimonios = _cargar_serie(cfg, "matrimonios", COLUMNAS_MATRIMONIOS, reporte, inventario)
    marginacion = _cargar_marginacion(cfg, reporte, inventario)
    marginacion_historica = _cargar_marginacion_historica(cfg, reporte, inventario)

    desconocidos = sorted({p.name for p in _listar(cfg.raw_dir) if _clasificar(p) == "desconocido"})
    if desconocidos:
        reporte.add(
            Hallazgo("archivos_ignorados", "raw", "info", len(desconocidos), len(inventario), f"{desconocidos}")
        )

    return DatosCrudos(
        divorcios=divorcios,
        matrimonios=matrimonios,
        marginacion=marginacion,
        marginacion_historica=marginacion_historica,
        inventario=pd.DataFrame(inventario),
        reporte=reporte,
    )
