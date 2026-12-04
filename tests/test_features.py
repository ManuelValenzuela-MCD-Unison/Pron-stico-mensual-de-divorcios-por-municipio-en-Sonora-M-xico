"""Pruebas de la ingeniería de variables: rejilla, lags y ausencia de fuga."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from divorcios.config import load_config
from divorcios.features import _lags_y_medias, construir_panel
from divorcios.validate import Ventana

MUNICIPIOS = [26001, 26002]


def _divorcios() -> pd.DataFrame:
    """Serie mensual determinista: en el mes `m` hay exactamente `m` divorcios."""
    filas = []
    for mun in MUNICIPIOS:
        for anio in range(2015, 2025):
            for mes in range(1, 13):
                filas.extend([{"cve_mun": mun, "anio_divorcio": anio, "mes_divorcio": mes}] * mes)
    return pd.DataFrame(filas)


def _matrimonios() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"cve_mun": mun, "anio_matrimonio": anio, "mes_matrimonio": mes}
            for mun in MUNICIPIOS
            for anio in range(2015, 2025)
            for mes in range(1, 13)
        ]
    )


def _marginacion() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cve_mun": MUNICIPIOS,
            "nom_mun": ["Uno", "Dos"],
            "pob_tot": [10000.0, 20000.0],
            "im_2020": [50.0, 60.0],
            "gm_ordinal": [1.0, 2.0],
        }
    )


def _historica() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cve_mun": MUNICIPIOS * 2,
            "anio": [2015, 2015, 2010, 2010],
            "im": [-0.5, -0.2, -0.4, -0.1],
            "gm": ["Bajo", "Medio", "Bajo", "Medio"],
        }
    )


class TestLags(unittest.TestCase):
    def test_se_desplazan_sin_usar_el_mes_actual(self):
        df = pd.DataFrame({"cve_mun": [1] * 5, "y": [10.0, 20.0, 30.0, 40.0, 50.0]})
        salida = _lags_y_medias(df, "y", [1, 2], [2])
        self.assertEqual(salida["y_lag1"].tolist()[1:], [10.0, 20.0, 30.0, 40.0])
        self.assertEqual(salida["y_lag2"].tolist()[2:], [10.0, 20.0, 30.0])
        # La media móvil de 2 excluye el mes actual: en el cuarto mes promedia 20 y 30.
        self.assertEqual(salida["y_roll2"].iloc[3], 25.0)
        self.assertTrue(np.isnan(salida["y_roll2"].iloc[1]))

    def test_no_cruzan_municipios(self):
        df = pd.DataFrame({"cve_mun": [1, 1, 2, 2], "y": [10.0, 20.0, 30.0, 40.0]})
        salida = _lags_y_medias(df, "y", [1], [])
        self.assertTrue(np.isnan(salida["y_lag1"].iloc[2]))


class TestPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        ventana = Ventana(
            anios=[2021, 2022, 2023], excluidos={2015: "prueba"}, cobertura=pd.DataFrame()
        )
        cls.panel = construir_panel(
            _divorcios(), _matrimonios(), _marginacion(), _historica(), ventana, cls.cfg
        )
        cls.completo = cls.panel.completo.set_index(["cve_mun", "periodo"])

    def test_rejilla_completa(self):
        self.assertEqual(len(self.panel.completo), len(MUNICIPIOS) * 120)
        self.assertEqual(self.panel.completo["periodo"].nunique(), 120)

    def test_anios_fuera_de_ventana_quedan_nulos(self):
        con_dato = set(
            self.panel.completo.loc[self.panel.completo["y"].notna(), "periodo"].dt.year.unique()
        )
        # Solo los años declarados en la ventana tienen conteo.
        self.assertEqual(con_dato, {2021, 2022, 2023})
        fila = self.completo.loc[(26001, pd.Period("2022-06", freq="M"))]
        self.assertFalse(pd.isna(fila["y"]))

    def test_objetivo_es_el_siguiente_mes(self):
        for periodo in ("2022-06", "2023-03"):
            actual = self.completo.loc[(26001, pd.Period(periodo, freq="M"))]
            siguiente = self.completo.loc[(26001, pd.Period(periodo, freq="M") + 1)]
            self.assertEqual(actual["y_objetivo"], siguiente["y"])
            self.assertEqual(actual["mes_objetivo"], pd.Period(periodo, freq="M") + 1)

    def test_lag_uno_es_el_mes_anterior(self):
        actual = self.completo.loc[(26002, pd.Period("2022-06", freq="M"))]
        anterior = self.completo.loc[(26002, pd.Period("2022-05", freq="M"))]
        self.assertEqual(actual["y_lag1"], anterior["y"])

    def test_el_valor_conocido_de_la_serie_sintetica(self):
        # En junio de 2022 hay exactamente 6 divorcios por municipio.
        self.assertEqual(self.completo.loc[(26001, pd.Period("2022-06", freq="M")), "y"], 6.0)

    def test_panel_de_modelado_sin_nulos(self):
        self.assertFalse(self.panel.modelo[self.panel.features].isna().any().any())
        self.assertFalse(self.panel.modelo[self.panel.objetivo].isna().any())
        self.assertGreater(len(self.panel.modelo), 0)

    def test_metadatos_declaran_features(self):
        self.assertIn("y_lag12", self.panel.metadatos["features"])
        self.assertIn("im_2020", self.panel.metadatos["features"])
        self.assertEqual(self.panel.metadatos["horizonte"], 1)

    def test_la_marginacion_se_puede_excluir(self):
        cfg = load_config()
        cfg.features.incluir_marginacion = False
        ventana = Ventana(anios=[2021, 2022, 2023], excluidos={}, cobertura=pd.DataFrame())
        panel = construir_panel(
            _divorcios(), _matrimonios(), _marginacion(), _historica(), ventana, cfg
        )
        self.assertNotIn("im_2020", panel.features)
        self.assertNotIn("gm_ordinal", panel.features)
        self.assertFalse(panel.modelo[panel.features].isna().any().any())


if __name__ == "__main__":
    unittest.main()
