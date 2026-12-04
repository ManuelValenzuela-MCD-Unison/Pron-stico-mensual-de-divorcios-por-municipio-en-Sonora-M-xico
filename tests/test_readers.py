"""Pruebas de la capa de lectura y normalización de nombres."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from _soporte import limpiar, nuevo_directorio
from divorcios.readers import (
    COLUMNAS_DIVORCIOS,
    estandarizar_columnas,
    normalizar_columnas,
    read_csv_robusto,
    sha256_archivo,
    sniff_encoding,
)


class TestNormalizacion(unittest.TestCase):
    def test_quita_acentos_y_guiones(self):
        self.assertEqual(normalizar_columnas(["AÑO_registro"]), ["ano_registro"])
        self.assertEqual(normalizar_columnas(["DIA-MATRIMONIO"]), ["dia_matrimonio"])
        self.assertEqual(normalizar_columnas(["PL<5000"]), ["pl5000"])
        self.assertEqual(normalizar_columnas(["  Mes Registro "]), ["mes_registro"])

    def test_resuelve_alias_ano_anio(self):
        df = pd.DataFrame(columns=["municipio", "año_registro", "dia-matrimonio"])
        salida = estandarizar_columnas(df)
        self.assertIn("anio_registro", salida.columns)
        self.assertIn("dia_matrimonio", salida.columns)

    def test_quita_bom(self):
        self.assertEqual(normalizar_columnas(["\ufeffmunicipio"]), ["municipio"])

    def test_hay_nueve_columnas_canonicas_de_divorcios(self):
        self.assertEqual(len(COLUMNAS_DIVORCIOS), 9)


class TestCodificaciones(unittest.TestCase):
    def _escribir(self, contenido: str, encoding: str) -> Path:
        directorio = nuevo_directorio()
        self.addCleanup(limpiar, directorio)
        ruta = directorio / "datos.csv"
        ruta.write_bytes(contenido.encode(encoding))
        return ruta

    def test_detecta_utf8_con_bom(self):
        ruta = self._escribir("municipio,anio\n1,2015\n", "utf-8-sig")
        self.assertEqual(sniff_encoding(ruta), "utf-8-sig")

    def test_detecta_utf8_sin_bom(self):
        ruta = self._escribir("municipio,anio\n1,2015\n", "utf-8")
        self.assertEqual(sniff_encoding(ruta), "utf-8")

    def test_detecta_cp1252(self):
        ruta = self._escribir("municipio,año\n1,2015\n", "cp1252")
        self.assertEqual(sniff_encoding(ruta), "cp1252")

    def test_lee_cp1252_sin_perder_acentos(self):
        ruta = self._escribir("municipio,año_matrimonio\n1,2024\n", "cp1252")
        df = read_csv_robusto(ruta)
        self.assertEqual(list(df.columns), ["municipio", "año_matrimonio"])
        self.assertEqual(df["año_matrimonio"].iloc[0], "2024")

    def test_no_interpreta_vacios_como_nan(self):
        ruta = self._escribir("municipio,edad_div1\n30,\n", "utf-8")
        df = read_csv_robusto(ruta)
        self.assertEqual(df["edad_div1"].iloc[0], "")


class TestHuella(unittest.TestCase):
    def test_es_estable_y_distingue_contenido(self):
        directorio = nuevo_directorio()
        self.addCleanup(limpiar, directorio)
        a = directorio / "a.csv"
        b = directorio / "b.csv"
        a.write_text("uno", encoding="utf-8")
        b.write_text("dos", encoding="utf-8")
        self.assertEqual(sha256_archivo(a), sha256_archivo(a))
        self.assertNotEqual(sha256_archivo(a), sha256_archivo(b))


if __name__ == "__main__":
    unittest.main()
