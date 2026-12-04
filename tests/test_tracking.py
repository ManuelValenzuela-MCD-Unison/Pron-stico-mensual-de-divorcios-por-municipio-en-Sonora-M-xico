"""Pruebas del registro opcional en MLflow."""

from __future__ import annotations

import json
import unittest
from unittest import mock

from _soporte import limpiar, nuevo_directorio
from divorcios import tracking
from divorcios.config import load_config

CONFIG = "config/config.yaml"

METADATOS = {
    "run_id": "20261204T000000-abcdef12",
    "paquete_version": "0.1.0",
    "config_huella": "fcfc759ddcff62d8",
    "git": {"commit": "191013a"},
    "modelo": {
        "tipo": "poisson_glm",
        "variante": "poisson_glm_ef",
        "efectos_fijos": True,
        "objetivo": "y_objetivo",
        "features": ["y_lag1", "y_lag2"],
        "hiperparametros": {"ridge": 1.0, "tol": 1e-08, "efectos_fijos": True},
    },
    "datos": {"n_filas": 3384, "n_municipios": 72, "panel_sha256": "c5a9751c"},
    "config": {"features": {"horizonte": 1}},
    "metricas": {
        "test": {"mae": 2.1498, "rmse": 7.5114, "n": 864},
        "train": {"mae": 1.6296},
        "mejora_mae_pct": -6.98,
    },
}


class TestDesactivado(unittest.TestCase):
    def test_no_registra_si_esta_apagado(self):
        cfg = load_config(CONFIG)
        cfg.tracking.mlflow = False
        self.assertIsNone(tracking.registrar(cfg, METADATOS, None))

    def test_activo_sin_mlflow_da_error_claro(self):
        cfg = load_config(CONFIG)
        cfg.tracking.mlflow = True
        # Simula que MLflow no está instalado.
        with mock.patch.dict("sys.modules", {"mlflow": None}):
            with self.assertRaises(RuntimeError):
                tracking.registrar(cfg, METADATOS, None)

    def test_disponible_devuelve_booleano(self):
        self.assertIsInstance(tracking.disponible(), bool)


class TestPreparacionDeDatos(unittest.TestCase):
    def test_los_parametros_descartan_nulos(self):
        metadatos = json.loads(json.dumps(METADATOS))
        metadatos["modelo"]["hiperparametros"]["max_iter"] = None
        parametros = tracking._parametros(metadatos)
        self.assertEqual(parametros["variante"], "poisson_glm_ef")
        self.assertEqual(parametros["n_features"], 2)
        self.assertEqual(parametros["hp_ridge"], 1.0)
        self.assertNotIn("hp_max_iter", parametros)
        self.assertTrue(all(v is not None for v in parametros.values()))

    def test_las_metricas_se_prefijan_por_particion(self):
        metricas = tracking._metricas(METADATOS)
        self.assertAlmostEqual(metricas["test_mae"], 2.1498)
        self.assertAlmostEqual(metricas["train_mae"], 1.6296)
        self.assertAlmostEqual(metricas["mejora_mae_pct"], -6.98)
        self.assertIn("test_n", metricas)

    def test_metricas_ignora_valores_no_numericos(self):
        metadatos = {"metricas": {"test": {"mae": 1.0, "nota": "texto", "flag": True}}}
        metricas = tracking._metricas(metadatos)
        self.assertIn("test_mae", metricas)
        self.assertNotIn("test_nota", metricas)
        self.assertNotIn("test_flag", metricas)

    def test_tolera_metadatos_incompletos(self):
        # No debe lanzar: solo se registran las claves disponibles.
        parametros = tracking._parametros({})
        self.assertIsInstance(parametros, dict)
        self.assertEqual(parametros.get("n_features"), 0)
        self.assertNotIn("variante", parametros)
        self.assertEqual(tracking._metricas({}), {})


class TestAnotacion(unittest.TestCase):
    def test_anota_el_run_id_en_metadata_json(self):
        directorio = nuevo_directorio()
        self.addCleanup(limpiar, directorio)
        (directorio / "metadata.json").write_text(
            json.dumps({"run_id": "x"}), encoding="utf-8"
        )

        tracking.anotar_metadatos(directorio, "mlflow-123", "divorcios-sonora")

        datos = json.loads((directorio / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(datos["tracking"]["mlflow_run_id"], "mlflow-123")
        self.assertEqual(datos["tracking"]["experimento"], "divorcios-sonora")

    def test_no_falla_si_no_hay_metadata(self):
        directorio = nuevo_directorio()
        self.addCleanup(limpiar, directorio)
        tracking.anotar_metadatos(directorio, "mlflow-123", "exp")


class TestConfiguracion(unittest.TestCase):
    def test_el_valor_por_defecto_es_apagado(self):
        cfg = load_config(CONFIG)
        self.assertFalse(cfg.tracking.mlflow)
        self.assertTrue(cfg.tracking.experimento)


if __name__ == "__main__":
    unittest.main()
