"""Pruebas de utilidades de entrenamiento: trazabilidad del commit."""

from __future__ import annotations

import os
import unittest
from unittest import mock

from _soporte import limpiar, nuevo_directorio
from divorcios.train import info_git


class TestInfoGit(unittest.TestCase):
    def test_sin_repositorio_ni_variable_devuelve_vacio(self):
        directorio = nuevo_directorio()
        self.addCleanup(limpiar, directorio)
        with mock.patch.dict(os.environ, {"DIVORCIOS_GIT_COMMIT": ""}):
            self.assertEqual(info_git(directorio), {})

    def test_toma_el_commit_del_argumento_de_build(self):
        directorio = nuevo_directorio()
        self.addCleanup(limpiar, directorio)
        with mock.patch.dict(os.environ, {"DIVORCIOS_GIT_COMMIT": "191013a6f26a"}):
            info = info_git(directorio)
        self.assertEqual(info["commit"], "191013a6f26a")
        self.assertEqual(info["fuente"], "argumento de build")

    def test_lee_el_commit_desde_el_repositorio(self):
        directorio = nuevo_directorio()
        self.addCleanup(limpiar, directorio)
        git = directorio / ".git"
        refs = git / "refs" / "heads"
        refs.mkdir(parents=True)
        (git / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (refs / "main").write_text("deadbeef\n", encoding="utf-8")

        info = info_git(directorio)
        self.assertEqual(info["commit"], "deadbeef")
        self.assertEqual(info["rama"], "main")
        self.assertNotIn("fuente", info)


if __name__ == "__main__":
    unittest.main()
