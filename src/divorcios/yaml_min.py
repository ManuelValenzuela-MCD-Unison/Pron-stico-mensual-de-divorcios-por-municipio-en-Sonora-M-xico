"""Lector mínimo del subconjunto de YAML que usa este proyecto.

**Por qué existe.** El proyecto declara PyYAML como dependencia y lo usa
cuando está disponible. Este módulo es un respaldo para entornos donde no
se pueden instalar paquetes (por ejemplo, una máquina sin salida a
internet al momento de configurar el entorno), de modo que el pipeline
siga siendo ejecutable con la biblioteca estándar.

**Qué soporta.** Exactamente lo que hay en ``config/config.yaml``:

- mapas anidados por indentación con espacios,
- listas en línea (``[1, 2, 3]`` y ``[]``),
- listas en bloque (``- elemento``),
- escalares: enteros, flotantes, booleanos, ``null`` y cadenas entre comillas,
- comentarios con ``#`` a línea completa o al final de un valor.

**Qué no soporta.** Anclas, alias, bloques multilínea, etiquetas, llaves
complejas ni mapas en línea. Si el archivo de configuración crece fuera de
ese subconjunto, hay que usar PyYAML (que es la ruta normal).
"""

from __future__ import annotations

import re
from typing import Any, TextIO

_RE_ENTERO = re.compile(r"^[+-]?\d+$")
_RE_FLOTANTE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_RE_LISTA = re.compile(r"^\[(.*)\]$", re.DOTALL)


class YamlMinError(ValueError):
    """El texto no cae en el subconjunto soportado."""


def _sin_comentario(linea: str) -> str:
    en_comillas: str | None = None
    for i, ch in enumerate(linea):
        if en_comillas:
            if ch == en_comillas:
                en_comillas = None
        elif ch in {'"', "'"}:
            en_comillas = ch
        elif ch == "#" and (i == 0 or linea[i - 1] in " \t"):
            return linea[:i]
    return linea


def _escalar(texto: str) -> Any:
    t = texto.strip()
    if t == "":
        return None
    if len(t) >= 2 and t[0] == t[-1] and t[0] in {'"', "'"}:
        return t[1:-1]

    lista = _RE_LISTA.match(t)
    if lista:
        interior = lista.group(1).strip()
        if not interior:
            return []
        return [_escalar(parte) for parte in interior.split(",")]

    bajo = t.lower()
    if bajo in {"true", "yes", "on"}:
        return True
    if bajo in {"false", "no", "off"}:
        return False
    if bajo in {"null", "none", "~"}:
        return None
    if _RE_ENTERO.match(t):
        return int(t)
    if _RE_FLOTANTE.match(t):
        return float(t)
    return t


def _lineas_utiles(texto: str) -> list[tuple[int, str]]:
    salida: list[tuple[int, str]] = []
    for numero, bruta in enumerate(texto.splitlines(), start=1):
        if "\t" in bruta[: len(bruta) - len(bruta.lstrip())]:
            raise YamlMinError(f"línea {numero}: usa espacios, no tabulaciones")
        limpia = _sin_comentario(bruta).rstrip()
        if not limpia.strip() or limpia.lstrip().startswith("---"):
            continue
        sangria = len(limpia) - len(limpia.lstrip(" "))
        salida.append((sangria, limpia.strip()))
    return salida


def _bloque(lineas: list[tuple[int, str]], idx: int, sangria: int) -> tuple[Any, int]:
    if idx >= len(lineas):
        return {}, idx
    if lineas[idx][1].startswith("- "):
        return _lista(lineas, idx, sangria)
    return _mapa(lineas, idx, sangria)


def _mapa(lineas: list[tuple[int, str]], idx: int, sangria: int) -> tuple[dict, int]:
    salida: dict[str, Any] = {}
    while idx < len(lineas):
        actual_sangria, contenido = lineas[idx]
        if actual_sangria < sangria:
            break
        if actual_sangria > sangria:
            raise YamlMinError(f"indentación inesperada en: {contenido!r}")
        if contenido.startswith("- "):
            break

        clave, separador, resto = contenido.partition(":")
        if not separador:
            raise YamlMinError(f"se esperaba 'clave: valor' y llegó: {contenido!r}")
        clave = clave.strip().strip("'\"")
        resto = resto.strip()

        if resto:
            salida[clave] = _escalar(resto)
            idx += 1
            continue

        # La clave abre un bloque anidado.
        idx += 1
        if idx < len(lineas) and lineas[idx][0] > sangria:
            hijo, idx = _bloque(lineas, idx, lineas[idx][0])
            salida[clave] = hijo
        else:
            salida[clave] = {}
    return salida, idx


def _lista(lineas: list[tuple[int, str]], idx: int, sangria: int) -> tuple[list, int]:
    salida: list[Any] = []
    while idx < len(lineas):
        actual_sangria, contenido = lineas[idx]
        if actual_sangria < sangria or not contenido.startswith("- "):
            break
        if actual_sangria > sangria:
            raise YamlMinError(f"indentación inesperada en: {contenido!r}")
        salida.append(_escalar(contenido[2:]))
        idx += 1
    return salida, idx


def safe_load(flujo: str | TextIO) -> Any:
    """Parsea el subconjunto de YAML descrito en el docstring del módulo."""
    texto = flujo.read() if hasattr(flujo, "read") else str(flujo)
    lineas = _lineas_utiles(texto)
    if not lineas:
        return None
    valor, idx = _bloque(lineas, 0, lineas[0][0])
    if idx != len(lineas):
        raise YamlMinError(f"contenido sobrante en la línea {idx + 1}: {lineas[idx][1]!r}")
    return valor
