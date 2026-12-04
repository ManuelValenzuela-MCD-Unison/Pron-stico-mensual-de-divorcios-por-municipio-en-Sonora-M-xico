"""Pruebas del monitoreo de deriva: estadísticos, perfil y veredictos."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from _soporte import limpiar, nuevo_directorio
from divorcios.drift import (
    PerfilReferencia,
    _muestra_referencia,
    _proporciones,
    _ventana_actual,
    calcular_perfil,
    cargar_perfil,
    evaluar_deriva,
    guardar_perfil,
    ks_dos_muestras,
    psi,
)


class TestEstadisticos(unittest.TestCase):
    def test_psi_de_distribuciones_identicas_es_cero(self):
        distribucion = [0.2, 0.3, 0.5]
        self.assertAlmostEqual(psi(distribucion, distribucion), 0.0, places=9)

    def test_psi_crece_con_el_cambio(self):
        referencia = [0.2, 0.3, 0.5]
        leve = [0.25, 0.30, 0.45]
        fuerte = [0.8, 0.1, 0.1]
        self.assertLess(psi(referencia, leve), psi(referencia, fuerte))
        self.assertGreater(psi(referencia, fuerte), 0.25)

    def test_psi_sin_intervalos_devuelve_nan(self):
        self.assertTrue(np.isnan(psi([], [0.5, 0.5])))
        self.assertTrue(np.isnan(psi([0.5, 0.5], [1.0])))

    def test_ks_identicas_da_cero(self):
        rng = np.random.default_rng(0)
        muestra = rng.normal(size=500)
        estadistico, p_valor = ks_dos_muestras(muestra, muestra)
        self.assertEqual(estadistico, 0.0)
        self.assertGreater(p_valor, 0.99)

    def test_ks_detecta_desplazamiento(self):
        rng = np.random.default_rng(1)
        a = rng.normal(0, 1, size=500)
        b = rng.normal(3, 1, size=500)
        estadistico, p_valor = ks_dos_muestras(a, b)
        # Para dos normales separadas 3 desviaciones, el máximo teórico de la
        # diferencia de CDF es 2*Phi(1.5) - 1 ≈ 0.866.
        self.assertGreater(estadistico, 0.8)
        self.assertLess(p_valor, 0.01)

    def test_ks_con_muestra_vacia(self):
        estadistico, p_valor = ks_dos_muestras(np.array([]), np.array([1.0, 2.0]))
        self.assertTrue(np.isnan(estadistico))
        self.assertTrue(np.isnan(p_valor))

    def test_proporciones_reparten_la_masa(self):
        valores = np.array([1.0, 1.0, 2.0, 3.0])
        bordes = [1.0, 2.0, 3.0]
        proporciones = _proporciones(valores, bordes)
        self.assertEqual(len(proporciones), 2)
        self.assertAlmostEqual(sum(proporciones), 1.0, places=9)


class TestPerfil(unittest.TestCase):
    def _df(self, n: int = 500, desplazamiento: float = 0.0, semilla: int = 0) -> pd.DataFrame:
        rng = np.random.default_rng(semilla)
        return pd.DataFrame(
            {
                "x": rng.normal(desplazamiento, 1.0, size=n),
                "z": rng.uniform(0, 10, size=n),
            }
        )

    def test_calcular_perfil_resume_cada_feature(self):
        perfil = calcular_perfil(self._df(), ["x", "z"], periodo={"desde": "a", "hasta": "b"})
        self.assertEqual(perfil.features, ["x", "z"])
        self.assertEqual(perfil.n_filas, 500)
        self.assertIn("x", perfil.bordes)
        self.assertLessEqual(len(perfil.bordes["x"]), 7)
        self.assertAlmostEqual(sum(perfil.proporciones["x"]), 1.0, places=6)
        self.assertAlmostEqual(perfil.medias["x"], 0.0, places=1)

    def test_perfil_de_variable_constante_no_rompe(self):
        df = pd.DataFrame({"c": [5.0] * 100})
        perfil = calcular_perfil(df, ["c"])
        self.assertEqual(len(perfil.bordes["c"]), 1)
        # Sin intervalos no hay PSI, pero el reporte debe seguir funcionando.
        reporte = evaluar_deriva(df, perfil)
        self.assertEqual(reporte["features"][0]["psi"], None)

    def test_ida_y_vuelta_del_perfil(self):
        perfil = calcular_perfil(self._df(), ["x", "z"], prediccion=np.array([1.0, 2.0]))
        recuperado = PerfilReferencia.from_dict(perfil.to_dict())
        self.assertEqual(recuperado.features, perfil.features)
        self.assertEqual(recuperado.bordes["x"], perfil.bordes["x"])
        self.assertAlmostEqual(recuperado.prediccion_media, perfil.prediccion_media)

    def test_guardar_y_cargar_en_disco(self):
        perfil = calcular_perfil(self._df(), ["x"])
        directorio = nuevo_directorio()
        self.addCleanup(limpiar, directorio)
        guardar_perfil(perfil, directorio)
        recuperado = cargar_perfil(directorio)
        self.assertEqual(recuperado.n_filas, perfil.n_filas)
        self.assertEqual(recuperado.bordes["x"], perfil.bordes["x"])

    def test_cargar_perfil_inexistente_falla_claro(self):
        directorio = nuevo_directorio()
        self.addCleanup(limpiar, directorio)
        with self.assertRaises(FileNotFoundError):
            cargar_perfil(directorio)

    def test_la_tendencia_no_entra_al_perfil(self):
        df = self._df()
        df["t"] = np.arange(len(df), dtype=float)
        perfil = calcular_perfil(df, ["x", "t"])
        self.assertIn("x", perfil.features)
        self.assertNotIn("t", perfil.features)

    def test_muestra_de_referencia_no_esta_vacia(self):
        perfil = calcular_perfil(self._df(), ["x"])
        muestra = _muestra_referencia(perfil, "x")
        self.assertGreater(muestra.size, 0)


class TestEvaluacion(unittest.TestCase):
    def _perfil(self) -> PerfilReferencia:
        rng = np.random.default_rng(7)
        valores = pd.DataFrame({"x": rng.normal(0, 1, size=1000)})
        return calcular_perfil(valores, ["x"], prediccion=np.array([10.0] * 1000))

    def test_datos_iguales_no_producen_deriva(self):
        perfil = self._perfil()
        rng = np.random.default_rng(8)
        actual = pd.DataFrame({"x": rng.normal(0, 1, size=300)})
        reporte = evaluar_deriva(actual, perfil, prediccion_actual=np.array([10.0] * 300))
        self.assertEqual(reporte["veredicto"], "sin_deriva")
        self.assertEqual(reporte["resumen"]["alerta"], 0)

    def test_desplazamiento_fuerte_produce_deriva_significativa(self):
        perfil = self._perfil()
        actual = pd.DataFrame({"x": np.full(300, 5.0)})
        reporte = evaluar_deriva(actual, perfil, prediccion_actual=np.array([50.0] * 300))
        self.assertEqual(reporte["veredicto"], "deriva_significativa")
        self.assertEqual(reporte["features"][0]["severidad"], "alerta")
        self.assertEqual(reporte["prediccion"]["severidad"], "alerta")

    def test_nulos_excesivos_disparan_alerta(self):
        perfil = self._perfil()
        rng = np.random.default_rng(9)
        valores = rng.normal(0, 1, size=300)
        valores[:100] = np.nan
        reporte = evaluar_deriva(pd.DataFrame({"x": valores}), perfil)
        fila = reporte["features"][0]
        self.assertGreater(fila["pct_nulos"], 5.0)
        self.assertEqual(fila["severidad"], "alerta")

    def test_el_reporte_incluye_umbrales_y_orden(self):
        perfil = self._perfil()
        rng = np.random.default_rng(10)
        reporte = evaluar_deriva(pd.DataFrame({"x": rng.normal(0, 1, size=100)}), perfil)
        self.assertIn("psi_atencion", reporte["umbrales"])
        self.assertIn("veredicto", reporte)
        self.assertIn("features", reporte)

    def test_ventana_actual_toma_los_ultimos_meses(self):
        panel = pd.DataFrame(
            {
                "periodo": ["2024-10", "2024-11", "2024-12", "2025-01"],
                "valor": [1, 2, 3, 4],
            }
        )
        ventana, ultimo = _ventana_actual(panel, meses=2, periodo=None)
        self.assertEqual(sorted(ventana["periodo"].astype(str).unique()), ["2024-12", "2025-01"])
        self.assertEqual(ultimo, "2025-01")

    def test_ventana_actual_respeta_el_periodo_pedido(self):
        panel = pd.DataFrame(
            {"periodo": ["2024-10", "2024-11", "2024-12"], "valor": [1, 2, 3]}
        )
        _, ultimo = _ventana_actual(panel, meses=1, periodo="2024-11")
        self.assertEqual(ultimo, "2024-11")


if __name__ == "__main__":
    unittest.main()
