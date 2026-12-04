"""Tipo compartido para reportar hallazgos de calidad de datos.

Se usa tanto en la ingesta como en la validación. Mantenerlo en un módulo
propio evita dependencias circulares entre `ingest` y `validate`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Severidad = Literal["error", "advertencia", "info"]

_ORDEN = {"error": 0, "advertencia": 1, "info": 2}


@dataclass(frozen=True)
class Hallazgo:
    """Un resultado puntual de una regla de calidad."""

    check: str
    tabla: str
    severidad: Severidad
    afectados: int
    total: int
    detalle: str = ""

    @property
    def pct(self) -> float:
        return 100.0 * self.afectados / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "tabla": self.tabla,
            "severidad": self.severidad,
            "afectados": self.afectados,
            "total": self.total,
            "pct": round(self.pct, 2),
            "detalle": self.detalle,
        }

    def __str__(self) -> str:
        return (
            f"[{self.severidad:^11}] {self.tabla:<22} {self.check:<34} "
            f"{self.afectados:>7}/{self.total:<7} ({self.pct:5.1f}%) {self.detalle}"
        )


@dataclass
class Reporte:
    """Conjunto de hallazgos con utilidades de resumen."""

    hallazgos: list[Hallazgo] = field(default_factory=list)

    def add(self, h: Hallazgo) -> None:
        self.hallazgos.append(h)

    def extender(self, otros: list[Hallazgo]) -> None:
        self.hallazgos.extend(otros)

    def por_severidad(self, severidad: Severidad) -> list[Hallazgo]:
        return [h for h in self.hallazgos if h.severidad == severidad]

    @property
    def n_errores(self) -> int:
        return len(self.por_severidad("error"))

    @property
    def n_advertencias(self) -> int:
        return len(self.por_severidad("advertencia"))

    def ordenados(self) -> list[Hallazgo]:
        return sorted(
            self.hallazgos,
            key=lambda h: (_ORDEN.get(h.severidad, 9), -h.pct, h.tabla, h.check),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "resumen": {
                "total": len(self.hallazgos),
                "errores": self.n_errores,
                "advertencias": self.n_advertencias,
                "info": len(self.por_severidad("info")),
            },
            "hallazgos": [h.to_dict() for h in self.ordenados()],
        }
