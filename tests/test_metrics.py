"""Pruebas de las métricas de evaluación."""

from __future__ import annotations

import unittest

import numpy as np

from divorcios.metrics import evaluar, mae, poisson_deviance, rmse, sesgo, smape


class TestMetricas(unittest.TestCase):
    def test_mae_y_rmse_conocidos(self):
        y = np.array([1.0, 2.0, 3.0])
        yhat = np.array([1.0, 2.0, 5.0])
        self.assertAlmostEqual(mae(y, yhat), 2.0 / 3.0)
        self.assertAlmostEqual(rmse(y, yhat), np.sqrt(4.0 / 3.0))

    def test_sesgo_indica_direccion(self):
        self.assertEqual(sesgo([1.0, 1.0], [2.0, 2.0]), 1.0)
        self.assertEqual(sesgo([2.0, 2.0], [1.0, 1.0]), -1.0)

    def test_devianza_cero_si_el_ajuste_es_perfecto(self):
        y = np.array([0.0, 1.0, 5.0, 20.0])
        self.assertLess(poisson_deviance(y, y), 1e-9)

    def test_devianza_penaliza_mas_las_desviaciones_relativas(self):
        y = np.array([100.0, 100.0])
        cerca = poisson_deviance(y, np.array([101.0, 101.0]))
        lejos = poisson_deviance(y, np.array([50.0, 50.0]))
        self.assertGreater(cerca, 0)
        self.assertLess(cerca, lejos)

    def test_devianza_maneja_ceros_sin_infinitos(self):
        valor = poisson_deviance(np.array([0.0, 0.0]), np.array([0.9, 1.1]))
        self.assertTrue(np.isfinite(valor))

    def test_smape_en_los_extremos(self):
        self.assertEqual(smape([3.0, 4.0], [3.0, 4.0]), 0.0)
        valor = smape([0.0, 10.0], [10.0, 0.0])
        self.assertGreaterEqual(valor, 0)
        self.assertLessEqual(valor, 200)

    def test_evaluar_devuelve_el_paquete_completo(self):
        resultado = evaluar([1.0, 2.0], [1.5, 2.5])
        for clave in ("n", "mae", "rmse", "smape", "sesgo", "dev_poisson", "media_real", "media_pred"):
            self.assertIn(clave, resultado)
        self.assertEqual(resultado["n"], 2)
        self.assertEqual(resultado["media_real"], 1.5)
        self.assertEqual(resultado["media_pred"], 2.0)


if __name__ == "__main__":
    unittest.main()
