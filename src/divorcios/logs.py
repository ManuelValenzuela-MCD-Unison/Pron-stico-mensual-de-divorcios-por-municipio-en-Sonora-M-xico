"""Configuración de logging homogénea para CLI y API."""

from __future__ import annotations

import logging
import os
import sys

FORMATO = "%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s"
FECHA = "%Y-%m-%d %H:%M:%S"
_CONFIGURADO = False


def setup_logging(level: str | int | None = None) -> None:
    """Configura el logger raíz una sola vez."""
    global _CONFIGURADO
    if _CONFIGURADO:
        return
    nivel = level or os.environ.get("DIVORCIOS_LOG_LEVEL", "INFO")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(FORMATO, datefmt=FECHA))
    raiz = logging.getLogger()
    raiz.setLevel(nivel)
    raiz.addHandler(handler)
    # Silenciar ruido de librerías de terceros.
    for ruidoso in ("urllib3", "matplotlib", "asyncio"):
        logging.getLogger(ruidoso).setLevel(logging.WARNING)
    _CONFIGURADO = True


def get_logger(nombre: str) -> logging.Logger:
    return logging.getLogger(nombre)
