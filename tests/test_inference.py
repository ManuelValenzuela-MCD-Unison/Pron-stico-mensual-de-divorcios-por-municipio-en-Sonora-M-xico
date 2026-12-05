"""Pruebas de la carga del modelo en producción."""

from __future__ import annotations

import json
import os
import unittest
from unittest import mock

from _soporte import limpiar, nuevo_directorio
from divorcios.inference import ENV_MODEL_DIR, _directorio_por_entorno


class TestModeloPorEntorno(unittest.TestCase):
    def test_sin_variable_devuelve_none(self):
        with mock.patch.dict(os.environ, {ENV_MODEL_DIR: ""}):
            self.assertIsNone(_directorio_por_entorno())

    def test_toma_el_directorio_indicado(self):
        directorio = nuevo_directorio()
        self.addCleanup(limpiar, directorio)
        (directorio / "metadata.json").write_text(json.dumps({"run_id": "x"}), encoding="utf-8")
        with mock.patch.dict(os.environ, {ENV_MODEL_DIR: str(directorio)}):
            self.assertEqual(_directorio_por_entorno(), directorio)

    def test_falla_claro_si_no_es_un_modelo(self):
        directorio = nuevo_directorio()
        self.addCleanup(limpiar, directorio)
        with mock.patch.dict(os.environ, {ENV_MODEL_DIR: str(directorio)}):
            with self.assertRaises(FileNotFoundError):
                _directorio_por_entorno()


if __name__ == "__main__":
    unittest.main()
