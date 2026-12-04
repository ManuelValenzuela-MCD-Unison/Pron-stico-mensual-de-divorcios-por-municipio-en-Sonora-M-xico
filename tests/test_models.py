"""Pruebas del modelo de Poisson: parámetros, offset, efectos fijos y guardado."""

from __future__ import annotations

import unittest

import numpy as np

from _soporte import limpiar, nuevo_directorio
from divorcios.config import load_config
from divorcios.models import PoissonGLM, cargar, crear_modelo, guardar


class TestPoissonGLM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        n = 4000
        cls.X = rng.normal(size=(n, 3))
        cls.beta = np.array([0.30, -0.50, 0.20])
        cls.y = rng.poisson(np.exp(0.10 + cls.X @ cls.beta)).astype(float)

    def test_recupera_los_coeficientes_sin_penalizacion(self):
        modelo = PoissonGLM(ridge=0.0).fit(self.X, self.y, ["a", "b", "c"])
        estimado = modelo.coef_[1:]
        self.assertTrue(np.allclose(estimado, self.beta, atol=0.06))
        self.assertLess(abs(modelo.coef_[0] - 0.10), 0.06)

    def test_predice_no_negativo_y_en_la_escala_correcta(self):
        modelo = PoissonGLM().fit(self.X, self.y, ["a", "b", "c"])
        pred = modelo.predict(self.X)
        self.assertTrue((pred >= 0).all())
        self.assertTrue(0.5 * self.y.mean() < pred.mean() < 2.0 * self.y.mean())

    def test_la_penalizacion_encoge_los_coeficientes(self):
        sin_ridge = np.abs(PoissonGLM(ridge=0.0).fit(self.X, self.y).coef_[1:]).sum()
        con_ridge = np.abs(PoissonGLM(ridge=100.0).fit(self.X, self.y).coef_[1:]).sum()
        self.assertLess(con_ridge, sin_ridge)

    def test_devianza_menor_que_el_modelo_nulo(self):
        modelo = PoissonGLM().fit(self.X, self.y)
        nulo = PoissonGLM().fit(np.zeros((len(self.y), 1)), self.y)
        self.assertLess(modelo.devianza_, nulo.devianza_)

    def test_rechaza_objetivos_negativos(self):
        with self.assertRaises(ValueError):
            PoissonGLM().fit(np.zeros((3, 1)), np.array([1.0, -1.0, 2.0]))

    def test_coeficientes_tiene_una_fila_por_variable(self):
        tabla = PoissonGLM().fit(self.X, self.y, ["a", "b", "c"]).coeficientes()
        self.assertEqual(len(tabla), 3)
        self.assertEqual(set(tabla["variable"]), {"a", "b", "c"})
        self.assertIn("razon_incidencia", tabla.columns)

    def test_la_devianza_no_divergue(self):
        # El retroceso de paso debe mantener el ajuste finito y razonable.
        modelo = PoissonGLM(ridge=1e-6, max_iter=200).fit(self.X, self.y)
        self.assertTrue(np.isfinite(modelo.coef_).all())
        self.assertLess(modelo.devianza_, 1e6)


class TestOffset(unittest.TestCase):
    def test_el_offset_fija_el_nivel(self):
        rng = np.random.default_rng(11)
        n = 5000
        exposicion = rng.uniform(1, 50, size=n)
        X = rng.normal(size=(n, 1))
        y = rng.poisson(exposicion * np.exp(0.5)).astype(float)

        modelo = PoissonGLM(ridge=0.0).fit(X, y, ["x"], offset=np.log(exposicion))
        # Con el nivel absorbido por el offset, el intercepto debe ser ~exp(0.5).
        self.assertLess(abs(np.exp(modelo.coef_[0]) - np.exp(0.5)), 0.08)

    def test_el_offset_debe_tener_una_entrada_por_fila(self):
        X = np.zeros((4, 1))
        with self.assertRaises(ValueError):
            PoissonGLM().fit(X, np.ones(4), offset=np.zeros(3))


class TestEfectosFijos(unittest.TestCase):
    def test_requieren_grupos(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(50, 2))
        with self.assertRaises(ValueError):
            PoissonGLM(efectos_fijos=True).fit(X, np.ones(50))

    def test_reproducen_el_nivel_por_grupo(self):
        rng = np.random.default_rng(3)
        grupos = np.repeat([10, 20, 30], 400)
        niveles = {10: 2.0, 20: 10.0, 30: 50.0}
        y = rng.poisson(np.array([niveles[g] for g in grupos])).astype(float)
        X = rng.normal(size=(len(grupos), 1))

        modelo = PoissonGLM(ridge=0.0, efectos_fijos=True).fit(X, y, ["x"], grupos=grupos)
        pred = modelo.predict(X, grupos=grupos)
        for grupo, nivel in niveles.items():
            self.assertLess(abs(pred[grupos == grupo].mean() - nivel) / nivel, 0.15)

    def test_rechazan_grupos_no_vistos(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(40, 1))
        y = np.ones(40)
        grupos = np.repeat([1, 2], 20)
        modelo = PoissonGLM(efectos_fijos=True).fit(X, y, grupos=grupos)
        with self.assertRaises(ValueError):
            modelo.predict(X[:2], grupos=np.array([99, 99]))


class TestPersistencia(unittest.TestCase):
    def test_guardar_y_cargar_reproduce_las_predicciones(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(500, 3))
        y = rng.poisson(np.exp(0.2 + X @ np.array([0.3, -0.2, 0.1]))).astype(float)
        modelo = PoissonGLM().fit(X, y, ["a", "b", "c"])
        esperado = modelo.predict(X)

        tmp = nuevo_directorio()
        self.addCleanup(limpiar, tmp)
        guardar(modelo, tmp / "run", {"metricas": {"test": {"mae": 1.0}}})
        recuperado, meta = cargar(tmp / "run")

        self.assertEqual(meta["modelo"]["tipo"], "poisson_glm")
        self.assertEqual(meta["metricas"]["test"]["mae"], 1.0)
        self.assertTrue(np.allclose(recuperado.predict(X), esperado))

    def test_conserva_los_efectos_fijos(self):
        rng = np.random.default_rng(5)
        grupos = np.repeat([1, 2, 3], 300)
        X = rng.normal(size=(len(grupos), 2))
        y = rng.poisson(np.exp(0.2 + 0.5 * grupos - 2)).astype(float)

        modelo = PoissonGLM(efectos_fijos=True).fit(X, y, ["a", "b"], grupos=grupos)
        esperado = modelo.predict(X, grupos=grupos)

        tmp = nuevo_directorio()
        self.addCleanup(limpiar, tmp)
        guardar(modelo, tmp / "run", {"modelo": {}})
        recuperado, meta = cargar(tmp / "run")

        self.assertTrue(meta["modelo"]["efectos_fijos"])
        self.assertEqual(meta["modelo"]["n_municipios_modelados"], 3)
        self.assertTrue(np.allclose(recuperado.predict(X, grupos=grupos), esperado))

    def test_crear_modelo_respeta_la_variante(self):
        cfg = load_config()
        cfg.model.tipo = "poisson_glm"
        cfg.model.variante = "poisson_glm_ef"
        self.assertTrue(crear_modelo(cfg).efectos_fijos)
        cfg.model.variante = "poisson_glm"
        self.assertFalse(crear_modelo(cfg).efectos_fijos)


if __name__ == "__main__":
    unittest.main()
