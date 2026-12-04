"""Pruebas de la configuración y del lector mínimo de YAML."""

from __future__ import annotations

import unittest
from pathlib import Path

from _soporte import limpiar, nuevo_directorio
from divorcios import yaml_min
from divorcios.config import ConfigError, load_config

CONFIG = Path("config/config.yaml")


class TestYamlMin(unittest.TestCase):
    def test_lee_el_subconjunto_usado(self):
        texto = """
# comentario
project:
  nombre: "prueba"
  semilla: 7
data:
  cve_ent: 26
  ventana:
    modo: auto # comentario al final
    min_cobertura_relativa: 0.5
    anios_excluidos: [2015, 2016]
    vacia: []
model:
  ridge: 1.0
  activo: true
"""
        datos = yaml_min.safe_load(texto)
        self.assertEqual(datos["project"]["nombre"], "prueba")
        self.assertEqual(datos["project"]["semilla"], 7)
        self.assertEqual(datos["data"]["cve_ent"], 26)
        self.assertEqual(datos["data"]["ventana"]["modo"], "auto")
        self.assertEqual(datos["data"]["ventana"]["min_cobertura_relativa"], 0.5)
        self.assertEqual(datos["data"]["ventana"]["anios_excluidos"], [2015, 2016])
        self.assertEqual(datos["data"]["ventana"]["vacia"], [])
        self.assertEqual(datos["model"]["ridge"], 1.0)
        self.assertIs(datos["model"]["activo"], True)

    def test_conserva_las_fechas_entre_comillas_como_texto(self):
        datos = yaml_min.safe_load('desde: "2020-01"\nhasta: "2024-12"')
        self.assertEqual(datos["desde"], "2020-01")
        self.assertIsInstance(datos["hasta"], str)

    def test_rechaza_indentacion_inconsistente(self):
        with self.assertRaises(yaml_min.YamlMinError):
            yaml_min.safe_load("a:\n    b: 1\n  c: 2\n")


class TestConfig(unittest.TestCase):
    def test_carga_y_valida(self):
        cfg = load_config(CONFIG)
        self.assertEqual(cfg.data.cve_ent, 26)
        self.assertEqual(cfg.data.n_municipios, 72)
        self.assertGreaterEqual(cfg.features.horizonte, 1)
        self.assertIn(cfg.model.variante, {"poisson_glm", "poisson_glm_ef"})

    def test_huella_es_estable_y_depende_del_contenido(self):
        cfg = load_config(CONFIG)
        self.assertEqual(cfg.huella(), cfg.huella())
        otra = load_config(CONFIG)
        otra.features.horizonte = 2
        self.assertNotEqual(otra.huella(), cfg.huella())

    def test_rutas_se_resuelven_contra_la_raiz(self):
        cfg = load_config(CONFIG)
        self.assertTrue(cfg.raw_dir.is_dir())
        self.assertEqual(cfg.artifacts_dir, (cfg.root / "artifacts").resolve())

    def _config_alterado(self, viejo: str, nuevo: str) -> Path:
        directorio = nuevo_directorio()
        self.addCleanup(limpiar, directorio)
        ruta = directorio / "config" / "config.yaml"
        ruta.parent.mkdir(parents=True)
        ruta.write_text(CONFIG.read_text(encoding="utf-8").replace(viejo, nuevo), encoding="utf-8")
        return ruta

    def test_rechaza_variante_desconocida(self):
        ruta = self._config_alterado("variante: poisson_glm_ef", "variante: inventada")
        with self.assertRaises(ConfigError):
            load_config(ruta)

    def test_rechaza_ventana_con_formato_invalido(self):
        ruta = self._config_alterado('desde: "2020-01"', 'desde: "2020"')
        with self.assertRaises(ConfigError):
            load_config(ruta)

    def test_rechaza_esquema_de_particion_desconocido(self):
        ruta = self._config_alterado("esquema: rolling", "esquema: aleatorio")
        with self.assertRaises(ConfigError):
            load_config(ruta)


if __name__ == "__main__":
    unittest.main()
