"""Pruebas de limpieza: llaves, fechas y rangos."""

from __future__ import annotations

import unittest

import pandas as pd

from divorcios.clean import cve_municipio, fecha_desde_partes, limpiar_divorcios
from divorcios.hallazgos import Reporte


class _Cfg:
    """Doble mínimo de configuración para probar la limpieza aislada."""

    class data:  # noqa: N801
        cve_ent = 26

    class validation:  # noqa: N801
        edad_min = 12
        edad_max = 100


def _crudo_divorcios() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "municipio": ["30", "30", "30", "30"],
            "fecha_matrimonio": ["01/01/2000", "15/06/2010", "", "10/10/2024"],
            "anio_registro": ["2024", "2024", "2024", "2024"],
            "mes_registro": ["5", "6", "7", "1"],
            "dia_registro": ["1", "2", "3", "4"],
            "edad_div1": ["40", "2", "45", "124"],
            "edad_div2": ["38", "1", "40", "30"],
            "sexo_div1": ["M", "M", "F", "M"],
            "sexo_div2": ["F", "F", "M", "F"],
            "archivo": ["x.csv"] * 4,
            "anio_archivo": [2024] * 4,
        }
    )


class TestLlaves(unittest.TestCase):
    def test_arma_la_clave_de_la_entidad(self):
        resultado = cve_municipio(pd.Series(["30", "1", "72"]), 26)
        self.assertEqual(resultado.tolist(), [26030, 26001, 26072])

    def test_deja_nulo_lo_fuera_de_rango(self):
        resultado = cve_municipio(pd.Series(["", "0", "9999", "x"]), 26)
        self.assertTrue(resultado.isna().all())


class TestFechas(unittest.TestCase):
    def test_descarta_fechas_imposibles(self):
        df = pd.DataFrame(
            {"a": ["2024", "2024", "2024"], "m": ["2", "13", "0"], "d": ["10", "1", "5"]}
        )
        fechas = fecha_desde_partes(df, "a", "m", "d")
        self.assertEqual(fechas.notna().sum(), 1)
        self.assertEqual(str(fechas.iloc[0].date()), "2024-02-10")


class TestLimpiezaDivorcios(unittest.TestCase):
    def setUp(self):
        self.reporte = Reporte()
        self.limpio = limpiar_divorcios(_crudo_divorcios(), _Cfg(), self.reporte)

    def test_edades_imposibles_quedan_nulas(self):
        # El de 2 años y el de 124 quedan nulos; sobreviven 40 y 45.
        self.assertEqual(int(self.limpio["edad_div1"].isna().sum()), 2)
        self.assertEqual(self.limpio["edad_div1"].dropna().tolist(), [40.0, 45.0])

    def test_reporta_edad_fuera_de_rango(self):
        checks = {h.check for h in self.reporte.hallazgos}
        self.assertIn("edad_fuera_de_rango", checks)

    def test_no_se_pierden_filas_por_edad_invalida(self):
        # El conteo de divorcios no depende de la edad.
        self.assertEqual(len(self.limpio), 4)

    def test_duracion_negativa_queda_nula_y_reportada(self):
        self.assertTrue((self.limpio["duracion_anios"].dropna() >= 0).all())
        self.assertTrue(any(h.check == "duracion_negativa" for h in self.reporte.hallazgos))

    def test_calcula_duracion_en_anios(self):
        # Matrimonio 2000-01-01 y divorcio 2024-05-01 -> ~24.3 años.
        duracion = self.limpio.loc[self.limpio["fecha_matrimonio"] == pd.Timestamp("2000-01-01")]
        self.assertAlmostEqual(float(duracion["duracion_anios"].iloc[0]), 24.33, places=1)

    def test_normaliza_sexo(self):
        self.assertEqual(set(self.limpio["sexo_div1"].dropna()), {"M", "F"})


if __name__ == "__main__":
    unittest.main()
