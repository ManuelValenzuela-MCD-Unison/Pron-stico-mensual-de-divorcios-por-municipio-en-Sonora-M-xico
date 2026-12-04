"""Utilidades compartidas por las pruebas.

``tempfile.mkdtemp`` crea directorios con permisos 0o700 que, en Windows,
chocan con el control de acceso del entorno de ejecución. Por eso las
pruebas usan un directorio normal dentro del repositorio (que además queda
ignorado por git).
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
BASE = RAIZ / ".tmp" / "tests"


def nuevo_directorio() -> Path:
    """Crea un directorio temporal escribible y único."""
    BASE.mkdir(parents=True, exist_ok=True)
    ruta = BASE / uuid.uuid4().hex[:12]
    ruta.mkdir()
    return ruta


def limpiar(ruta: str | Path) -> None:
    """Borra un directorio temporal sin fallar si ya no existe."""
    shutil.rmtree(ruta, ignore_errors=True)
