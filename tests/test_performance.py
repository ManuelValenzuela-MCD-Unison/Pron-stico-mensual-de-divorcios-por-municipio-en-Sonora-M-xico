"""Pruebas del monitoreo del desempeño: registro de pronósticos y conciliación."""

from __future__ import annotations

import json
import unittest

import pandas as pd

from _soporte import limpiar, nuevo_directorio
from divorcios.config import load_config
from divorcios.performance import (
    cargar_pronosticos,
    conciliar,
    guardar_pronostico,
    severidad_por_desvio,
)

CONFIG = "config/config.yaml"


def _cfg_en(directorio):
    """Config cuyo directorio de artefactos apunta a un temporal de prueba."""
    cfg = load_config(CONFIG)
    cfg.paths.artifacts_dir = str(directorio)
    return cfg


def _panel(artefactos, filas):
    processed = artefactos / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(filas, columns=["cve_mun", "periodo", "y"])
    df.to_csv(processed / "panel_completo.csv", index=False, lineterminator="\n")


def _metadata(artefactos, run_id, mae):
    modelos = artefactos / "models" / run_id
    modelos.mkdir(parents=True, exist_ok=True)
    (modelos / "metadata.json").write_text(
        json.dumps({"run_id": run_id, "metricas": {"test": {"mae": mae}}}),
        encoding="utf-8",
    )


def _pronostico(periodo, valores, run_id="run-1"):
    return pd.DataFrame(
        {
            "cve_mun": [26001, 26002],
            "periodo_pronostico": [periodo, periodo],
            "pronostico": valores,
            "run_id": run_id,
        }
    )


class TestSeveridad(unittest.TestCase):
    def test_umbrales(self):
        self.assertEqual(severidad_por_desvio(0.0), "en_linea")
        self.assertEqual(severidad_por_desvio(0.20), "en_linea")
        self.assertEqual(severidad_por_desvio(0.21), "atencion")
        self.assertEqual(severidad_por_desvio(0.50), "atencion")
        self.assertEqual(severidad_por_desvio(0.51), "degradado")
        self.assertEqual(severidad_por_desvio(-0.3), "en_linea")
        self.assertEqual(severidad_por_desvio(None), "sin_referencia")


class TestRegistro(unittest.TestCase):
    def test_guarda_un_archivo_por_periodo_y_corrida(self):
        artefactos = nuevo_directorio()
        self.addCleanup(limpiar, artefactos)
        cfg = _cfg_en(artefactos)

        ruta = guardar_pronostico(
            cfg, _pronostico("2024-12", [5.0, 10.0]), {"run_id": "run-1"}
        )
        self.assertTrue(ruta.is_file())
        self.assertIn("2024-12", ruta.name)
        self.assertIn("run-1", ruta.name)

    def test_no_sobrescribe_entre_periodos(self):
        artefactos = nuevo_directorio()
        self.addCleanup(limpiar, artefactos)
        cfg = _cfg_en(artefactos)

        guardar_pronostico(cfg, _pronostico("2024-11", [1.0, 1.0]), {"run_id": "run-1"})
        guardar_pronostico(cfg, _pronostico("2024-12", [2.0, 2.0]), {"run_id": "run-1"})

        self.assertEqual(len(cargar_pronosticos(cfg)), 4)

    def test_sin_registro_devuelve_dataframe_vacio(self):
        artefactos = nuevo_directorio()
        self.addCleanup(limpiar, artefactos)
        cfg = _cfg_en(artefactos)
        self.assertTrue(cargar_pronosticos(cfg).empty)


class TestConciliacion(unittest.TestCase):
    def _escenario(self, valores, mae_referencia=1.0):
        artefactos = nuevo_directorio()
        self.addCleanup(limpiar, artefactos)
        cfg = _cfg_en(artefactos)
        _panel(
            artefactos,
            [
                (26001, "2024-11", 3.0),
                (26002, "2024-11", 4.0),
                (26001, "2024-12", 6.0),
                (26002, "2024-12", 9.0),
            ],
        )
        _metadata(artefactos, "run-1", mae_referencia)
        guardar_pronostico(cfg, _pronostico("2024-12", valores), {"run_id": "run-1"})
        return cfg

    def test_sin_pronosticos(self):
        artefactos = nuevo_directorio()
        self.addCleanup(limpiar, artefactos)
        reporte = conciliar(_cfg_en(artefactos))
        self.assertEqual(reporte["veredicto"], "sin_pronosticos")
        self.assertEqual(reporte["n_conciliados"], 0)

    def test_pronostico_sin_dato_real_queda_pendiente(self):
        artefactos = nuevo_directorio()
        self.addCleanup(limpiar, artefactos)
        cfg = _cfg_en(artefactos)
        _panel(artefactos, [(26001, "2024-11", 3.0)])
        guardar_pronostico(cfg, _pronostico("2025-01", [5.0, 10.0]), {"run_id": "run-1"})

        reporte = conciliar(cfg)
        self.assertEqual(reporte["veredicto"], "sin_actuals")
        self.assertEqual(reporte["n_pendientes"], 2)
        self.assertEqual(reporte["periodos_pendientes"], ["2025-01"])

    def test_desempeno_en_linea(self):
        cfg = self._escenario([6.0, 9.0])  # idéntico al real
        reporte = conciliar(cfg)
        self.assertEqual(reporte["veredicto"], "desempeno_en_linea")
        self.assertEqual(reporte["n_conciliados"], 2)
        corrida = reporte["corridas"][0]
        self.assertAlmostEqual(corrida["mae"], 0.0)
        self.assertEqual(corrida["desvio_pct"], -100.0)
        self.assertEqual(corrida["severidad"], "en_linea")
        self.assertEqual(corrida["periodo"], "2024-12")

    def test_desempeno_degradado(self):
        cfg = self._escenario([1.0, 1.0], mae_referencia=1.0)  # muy lejos del real
        reporte = conciliar(cfg)
        self.assertEqual(reporte["veredicto"], "desempeno_degradado")
        corrida = reporte["corridas"][0]
        self.assertAlmostEqual(corrida["mae"], 6.5)
        self.assertEqual(corrida["severidad"], "degradado")

    def test_sin_metadata_no_hay_referencia(self):
        artefactos = nuevo_directorio()
        self.addCleanup(limpiar, artefactos)
        cfg = _cfg_en(artefactos)
        _panel(artefactos, [(26001, "2024-12", 60.0), (26002, "2024-12", 90.0)])
        guardar_pronostico(cfg, _pronostico("2024-12", [6.0, 9.0]), {"run_id": "run-1"})

        reporte = conciliar(cfg)
        corrida = reporte["corridas"][0]
        self.assertIsNone(corrida["mae_referencia"])
        self.assertEqual(corrida["severidad"], "sin_referencia")
        # Sin referencia no se puede juzgar, y no debe reportarse como "en línea".
        self.assertEqual(reporte["veredicto"], "sin_referencia")


if __name__ == "__main__":
    unittest.main()
