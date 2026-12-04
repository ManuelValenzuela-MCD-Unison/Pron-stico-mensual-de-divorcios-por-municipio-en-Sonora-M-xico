"""Lectura robusta de los archivos crudos.

Los 21 archivos de `data/` no son homogéneos:

- Tres codificaciones distintas: UTF-8 con BOM (2015-2022),
  UTF-8 sin BOM y cp1252 (2023-2024, por el byte 0xF1 de "año").
- Nombres de columna que cambian entre años: `año_registro` vs
  `anio_registro`, `dia_matrimonio` vs `dia-matrimonio`.
- Los CSV no traen el código de entidad, solo el número de municipio.

Este módulo resuelve la lectura y la normalización de nombres. La
interpretación semántica vive en `ingest.py`.
"""

from __future__ import annotations

import codecs
import re
import unicodedata
from pathlib import Path

import pandas as pd

# Orden de intento: el primero que decodifica el archivo completo gana.
# ``utf-8-sig`` se maneja aparte porque también decodifica archivos sin BOM.
ENCODINGS = ("utf-8", "cp1252", "latin-1")


class ErrorLectura(RuntimeError):
    """Un archivo de datos no se pudo leer."""


def sniff_encoding(path: str | Path) -> str:
    """Devuelve la codificación con la que el archivo decodifica completo.

    Se revisa primero la firma BOM porque ``utf-8-sig`` decodifica *también*
    los archivos sin BOM y, si se probara primero, todo se reportaría como
    ``utf-8-sig``. Después se prefiere utf-8 y se cae a cp1252, que es lo que
    usan los archivos de 2023 y 2024.
    """
    ruta = Path(path)
    datos = ruta.read_bytes()
    if datos.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    for enc in ENCODINGS:
        try:
            datos.decode(enc)
        except UnicodeDecodeError:
            continue
        return enc
    raise ErrorLectura(f"No se pudo decodificar {ruta.name} con {ENCODINGS}")


def _sin_acentos(texto: str) -> str:
    normalizado = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in normalizado if not unicodedata.combining(c))


def normalizar_columnas(columnas) -> list[str]:
    """Deja los nombres en minúsculas, sin acentos y con guion bajo.

    `año_registro` -> `ano_registro`; `DIA-MATRIMONIO` -> `dia_matrimonio`.
    """
    salida: list[str] = []
    for col in columnas:
        s = str(col).replace("\ufeff", "")
        s = _sin_acentos(s).strip().lower()
        s = re.sub(r"[\s\-\.]+", "_", s)
        s = re.sub(r"[^0-9a-z_]", "", s)
        s = re.sub(r"_+", "_", s).strip("_")
        salida.append(s)
    return salida


# Alias que sobreviven a la normalización (año -> ano vs anio).
ALIAS_COLUMNAS: dict[str, str] = {
    "ano_registro": "anio_registro",
    "ano_matrimonio": "anio_matrimonio",
    "ano": "anio",
    "numero": "num",
}

# Columnas canónicas por tipo de tabla.
COLUMNAS_DIVORCIOS = [
    "municipio",
    "fecha_matrimonio",
    "anio_registro",
    "mes_registro",
    "dia_registro",
    "edad_div1",
    "edad_div2",
    "sexo_div1",
    "sexo_div2",
]

COLUMNAS_MATRIMONIOS = [
    "municipio",
    "edad_cty1",
    "edad_cty2",
    "sexo_cty1",
    "sexo_cty2",
    "anio_matrimonio",
    "mes_matrimonio",
    "dia_matrimonio",
]


def estandarizar_columnas(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza y resuelve alias de nombres de columna."""
    nuevos = [ALIAS_COLUMNAS.get(c, c) for c in normalizar_columnas(df.columns)]
    df = df.copy()
    df.columns = nuevos
    return df


def read_csv_robusto(path: str | Path) -> pd.DataFrame:
    """Lee un CSV como texto, tolerando BOM, codificación y comas."""
    ruta = Path(path)
    enc = sniff_encoding(ruta)
    try:
        df = pd.read_csv(
            ruta,
            encoding=enc,
            dtype=str,
            keep_default_na=False,
            skipinitialspace=True,
        )
    except Exception as exc:  # pragma: no cover - depende del archivo
        raise ErrorLectura(f"Error leyendo {ruta.name} ({enc}): {exc}") from exc
    return df


def read_xlsx_hoja(path: str | Path, hoja: str | int = 0) -> pd.DataFrame:
    ruta = Path(path)
    try:
        df = pd.read_excel(ruta, sheet_name=hoja, dtype=str)
    except Exception as exc:  # pragma: no cover
        raise ErrorLectura(f"Error leyendo {ruta.name}!{hoja}: {exc}") from exc
    return df


def sha256_archivo(path: str | Path, chunk: int = 1 << 20) -> str:
    """Huella del archivo crudo, para el manifiesto de reproducibilidad."""
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while bloque := fh.read(chunk):
            h.update(bloque)
    return h.hexdigest()
