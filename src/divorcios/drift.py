"""Detección de deriva (data drift) contra la distribución de entrenamiento.

**Qué mide.** Cada vez que se entrena, se guarda un *perfil de referencia*:
los cortes por cuantiles de cada variable y la proporción de filas en cada
intervalo. En producción ese mismo perfil se compara contra los datos del
periodo reciente.

**Dos estadísticos, dos preguntas distintas.**

- **PSI** (*Population Stability Index*) mide **magnitud**: cuánto se movió la
  distribución. Sus umbrales son los de uso común en la industria
  (< 0.10 estable, 0.10-0.25 atención, > 0.25 alerta).
- **KS** (Kolmogorov-Smirnov) mide **significancia** con un p-valor. Con
  suficientes filas, cualquier diferencia trivial sale significativa, así que
  por sí solo no sirve como disparador.

**Decisión de diseño.** El veredicto se basa en el PSI, no en el p-valor de
KS: para decidir si hay que reentrenar interesa cuánto cambió la distribución,
no si el cambio es estadísticamente detectable. El p-valor de KS se reporta
como contexto. Cuando una variable es constante en la referencia no se puede
construir PSI (no hay intervalos) y se cae a KS.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from divorcios.config import Config, load_config
from divorcios.inference import cargar_modelo, predecir_dataframe
from divorcios.logs import get_logger, setup_logging

log = get_logger(__name__)

ARCHIVO_PERFIL = "deriva_referencia.json"
CUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
# Submuestra de la referencia que se guarda para calcular KS contra datos
# reales (no contra una reconstrucción del histograma).
MAX_MUESTRA = 200

UMBRAL_PSI_ATENCION = 0.10
UMBRAL_PSI_ALERTA = 0.25
UMBRAL_KS_ATENCION = 0.05
UMBRAL_KS_ALERTA = 0.01
UMBRAL_NULOS = 0.05

# Variables que no se monitorean porque son deterministas, no observaciones:
#
# - `t` (índice temporal) siempre queda fuera del rango de entrenamiento.
# - `mes_sin` / `mes_cos` dependen de qué meses cubre la ventana. Comparar 3
#   meses contra los 35 del entrenamiento las marca como "deriva" aunque no
#   haya cambiado nada del fenómeno.
# - `covid` es una bandera de calendario, no una medición.
#
# Incluirlas haría que la alerta saltara todos los meses y el monitoreo
# perdería utilidad. Se excluyen del perfil, no solo del reporte.
FEATURES_EXCLUIDAS = frozenset({"t", "mes_sin", "mes_cos", "covid"})
# Por debajo de esta media de referencia el cambio porcentual no es
# interpretable (dividir entre casi cero).
MEDIA_MINIMA_PARA_CAMBIO = 1e-6

_ORDEN_SEVERIDAD = {"estable": 0, "atencion": 1, "alerta": 2}


# --------------------------------------------------------------------------
# Estadísticos
# --------------------------------------------------------------------------
def _bordes(valores: np.ndarray) -> list[float]:
    """Cortes por cuantiles, sin duplicados (una variable constante deja uno)."""
    if valores.size == 0:
        return []
    return [float(v) for v in np.unique(np.quantile(valores, CUANTILES))]


def _proporciones(valores: np.ndarray, bordes: list[float]) -> list[float]:
    """Proporción de observaciones en cada intervalo definido por ``bordes``."""
    if len(bordes) < 2:
        return [1.0] if valores.size else []
    internos = np.asarray(bordes[1:-1], dtype=float)
    indices = np.digitize(valores, internos, right=False)
    conteo = np.bincount(indices, minlength=len(bordes) - 1)
    total = int(conteo.sum())
    if total == 0:  # pragma: no cover - no ocurre si hay valores
        return [0.0] * (len(bordes) - 1)
    return [float(c / total) for c in conteo]


def psi(referencia: list[float], actual: list[float], epsilon: float = 1e-6) -> float:
    """Population Stability Index entre dos distribuciones por intervalos."""
    if not referencia or not actual or len(referencia) != len(actual):
        return float("nan")
    p = np.clip(np.asarray(referencia, dtype=float), epsilon, None)
    q = np.clip(np.asarray(actual, dtype=float), epsilon, None)
    return float(np.sum((q - p) * np.log(q / p)))


def ks_dos_muestras(muestra_a: np.ndarray, muestra_b: np.ndarray) -> tuple[float, float]:
    """Estadístico KS de dos muestras y su p-valor asintótico.

    Se implementa sin SciPy para no añadir una dependencia pesada al núcleo
    del proyecto. La aproximación del p-valor es la de Numerical Recipes,
    válida para tamaños de muestra moderados.
    """
    a = np.sort(np.asarray(muestra_a, dtype=float))
    b = np.sort(np.asarray(muestra_b, dtype=float))
    n, m = a.size, b.size
    if n == 0 or m == 0:
        return float("nan"), float("nan")

    puntos = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, puntos, side="right") / n
    cdf_b = np.searchsorted(b, puntos, side="right") / m
    estadistico = float(np.max(np.abs(cdf_a - cdf_b)))

    en = np.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * estadistico
    if lam <= 0:
        return estadistico, 1.0
    suma = sum((-1.0) ** (k - 1) * np.exp(-2.0 * k * k * lam * lam) for k in range(1, 101))
    p_valor = float(np.clip(2.0 * suma, 0.0, 1.0))
    return estadistico, p_valor


def _severidad_psi(valor: float) -> str:
    if not np.isfinite(valor):
        return "estable"
    if valor >= UMBRAL_PSI_ALERTA:
        return "alerta"
    if valor >= UMBRAL_PSI_ATENCION:
        return "atencion"
    return "estable"


def _severidad_ks(p_valor: float) -> str:
    if not np.isfinite(p_valor):
        return "estable"
    if p_valor < UMBRAL_KS_ALERTA:
        return "alerta"
    if p_valor < UMBRAL_KS_ATENCION:
        return "atencion"
    return "estable"


def _peor(a: str, b: str) -> str:
    return a if _ORDEN_SEVERIDAD.get(a, 0) >= _ORDEN_SEVERIDAD.get(b, 0) else b


# --------------------------------------------------------------------------
# Perfil de referencia
# --------------------------------------------------------------------------
@dataclass
class PerfilReferencia:
    """Distribución de las features tal como las vio el entrenamiento."""

    generado: str
    n_filas: int
    features: list[str]
    bordes: dict[str, list[float]] = field(default_factory=dict)
    proporciones: dict[str, list[float]] = field(default_factory=dict)
    medias: dict[str, float] = field(default_factory=dict)
    desviaciones: dict[str, float] = field(default_factory=dict)
    muestras: dict[str, list[float]] = field(default_factory=dict)
    prediccion_media: float | None = None
    periodo: dict[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "generado": self.generado,
            "n_filas": self.n_filas,
            "features": self.features,
            "bordes": self.bordes,
            "proporciones": self.proporciones,
            "medias": self.medias,
            "desviaciones": self.desviaciones,
            "muestras": self.muestras,
            "prediccion_media": self.prediccion_media,
            "periodo": self.periodo,
        }

    @classmethod
    def from_dict(cls, datos: dict[str, Any]) -> PerfilReferencia:
        return cls(
            generado=datos.get("generado", ""),
            n_filas=int(datos.get("n_filas", 0)),
            features=list(datos.get("features", [])),
            bordes={k: list(v) for k, v in (datos.get("bordes") or {}).items()},
            proporciones={k: list(v) for k, v in (datos.get("proporciones") or {}).items()},
            medias={k: float(v) for k, v in (datos.get("medias") or {}).items()},
            desviaciones={k: float(v) for k, v in (datos.get("desviaciones") or {}).items()},
            muestras={k: list(v) for k, v in (datos.get("muestras") or {}).items()},
            prediccion_media=datos.get("prediccion_media"),
            periodo=datos.get("periodo"),
        )


def _submuestra(valores: np.ndarray, n: int = MAX_MUESTRA) -> list[float]:
    """Submuestra equiespaciada en cuantiles, para conservar la forma real."""
    if valores.size == 0:
        return []
    ordenados = np.sort(valores)
    if ordenados.size <= n:
        return [float(v) for v in ordenados]
    indices = np.linspace(0, ordenados.size - 1, n).round().astype(int)
    return [float(v) for v in ordenados[indices]]


def calcular_perfil(
    df: pd.DataFrame,
    features: list[str],
    prediccion: np.ndarray | None = None,
    periodo: dict[str, str] | None = None,
) -> PerfilReferencia:
    """Resume la distribución de ``features`` para usarla como referencia."""
    monitoreadas = [f for f in features if f not in FEATURES_EXCLUIDAS]
    if len(monitoreadas) != len(features):
        log.info(
            "Deriva: se excluyen del monitoreo %s",
            sorted(set(features) - set(monitoreadas)),
        )

    bordes: dict[str, list[float]] = {}
    proporciones: dict[str, list[float]] = {}
    medias: dict[str, float] = {}
    desviaciones: dict[str, float] = {}
    muestras: dict[str, list[float]] = {}

    for nombre in monitoreadas:
        if nombre not in df.columns:
            continue
        valores = df[nombre].to_numpy(dtype=float)
        valores = valores[np.isfinite(valores)]
        cortes = _bordes(valores)
        bordes[nombre] = cortes
        proporciones[nombre] = _proporciones(valores, cortes)
        medias[nombre] = float(np.mean(valores)) if valores.size else float("nan")
        desviaciones[nombre] = float(np.std(valores)) if valores.size else float("nan")
        muestras[nombre] = _submuestra(valores)

    return PerfilReferencia(
        generado=datetime.now(UTC).isoformat(),
        n_filas=int(len(df)),
        features=monitoreadas,
        bordes=bordes,
        proporciones=proporciones,
        medias=medias,
        desviaciones=desviaciones,
        muestras=muestras,
        prediccion_media=float(np.mean(prediccion)) if prediccion is not None else None,
        periodo=periodo,
    )


def guardar_perfil(perfil: PerfilReferencia, directorio: Path) -> Path:
    directorio = Path(directorio)
    directorio.mkdir(parents=True, exist_ok=True)
    ruta = directorio / ARCHIVO_PERFIL
    ruta.write_text(json.dumps(perfil.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Perfil de referencia guardado en %s", ruta)
    return ruta


def cargar_perfil(directorio: Path) -> PerfilReferencia:
    ruta = Path(directorio) / ARCHIVO_PERFIL
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No existe {ruta}. Reentrena para generar el perfil de referencia."
        )
    return PerfilReferencia.from_dict(json.loads(ruta.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------
# Evaluación
# --------------------------------------------------------------------------
def evaluar_deriva(
    actual: pd.DataFrame,
    perfil: PerfilReferencia,
    prediccion_actual: np.ndarray | None = None,
    periodo_actual: str | None = None,
) -> dict[str, Any]:
    """Compara el lote reciente contra el perfil de referencia."""
    filas: list[dict[str, Any]] = []
    conteo = {"estable": 0, "atencion": 0, "alerta": 0}

    for nombre in perfil.features:
        if nombre not in actual.columns:
            continue
        crudo = actual[nombre].to_numpy(dtype=float)
        valores = crudo[np.isfinite(crudo)]
        if valores.size == 0:
            continue

        cortes = perfil.bordes.get(nombre, [])
        referencia = perfil.proporciones.get(nombre, [])
        valor_psi: float | None = None
        if len(cortes) >= 3 and len(referencia) == len(cortes) - 1:
            valor_psi = psi(referencia, _proporciones(valores, cortes))

        estadistico_ks, p_valor = ks_dos_muestras(valores, _muestra_referencia(perfil, nombre))

        # El veredicto se basa en la magnitud (PSI). KS solo decide cuando no
        # se puede construir PSI, que es el caso de las variables constantes
        # en la referencia. Sobre el p-valor de KS pesa demasiado el tamaño de
        # muestra: con miles de filas cualquier diferencia trivial sale
        # significativa, así que se reporta como contexto.
        if valor_psi is not None:
            severidad = _severidad_psi(valor_psi)
        else:
            severidad = _severidad_ks(p_valor)

        pct_nulos = float(np.mean(~np.isfinite(crudo))) if crudo.size else 0.0
        if pct_nulos > UMBRAL_NULOS:
            severidad = _peor(severidad, "alerta")

        media_ref = perfil.medias.get(nombre, float("nan"))
        media_actual = float(np.mean(valores))
        cambio = (
            (media_actual - media_ref) / abs(media_ref) * 100.0
            if np.isfinite(media_ref) and abs(media_ref) >= MEDIA_MINIMA_PARA_CAMBIO
            else float("nan")
        )

        conteo[severidad] += 1
        filas.append(
            {
                "feature": nombre,
                "psi": None if valor_psi is None else round(valor_psi, 4),
                "ks": round(estadistico_ks, 4),
                "p_valor": round(p_valor, 5),
                "severidad": severidad,
                "media_referencia": round(media_ref, 4),
                "media_actual": round(media_actual, 4),
                "cambio_pct": None if not np.isfinite(cambio) else round(cambio, 2),
                "pct_nulos": round(pct_nulos * 100.0, 2),
            }
        )

    filas.sort(key=lambda f: (f["psi"] is None, -(f["psi"] or 0.0)))

    if conteo["alerta"] > 0:
        veredicto = "deriva_significativa"
    elif conteo["atencion"] > 0:
        veredicto = "deriva_moderada"
    else:
        veredicto = "sin_deriva"

    reporte: dict[str, Any] = {
        "generado": datetime.now(UTC).isoformat(),
        "periodo_actual": periodo_actual,
        "periodo_referencia": perfil.periodo,
        "n_actual": int(len(actual)),
        "n_referencia": perfil.n_filas,
        "veredicto": veredicto,
        "resumen": conteo,
        "umbrales": {
            "psi_atencion": UMBRAL_PSI_ATENCION,
            "psi_alerta": UMBRAL_PSI_ALERTA,
            "ks_atencion": UMBRAL_KS_ATENCION,
            "ks_alerta": UMBRAL_KS_ALERTA,
            "nulls_alerta": UMBRAL_NULOS,
        },
        "features": filas,
    }

    if prediccion_actual is not None and perfil.prediccion_media is not None:
        media_pred = float(np.mean(prediccion_actual))
        referencia_pred = float(perfil.prediccion_media)
        cambio_pred = (
            (media_pred - referencia_pred) / abs(referencia_pred) * 100.0
            if referencia_pred
            else float("nan")
        )
        reporte["prediccion"] = {
            "media_referencia": round(referencia_pred, 3),
            "media_actual": round(media_pred, 3),
            "cambio_pct": round(cambio_pred, 2) if np.isfinite(cambio_pred) else None,
            "severidad": _severidad_psi(abs(cambio_pred) / 100.0)
            if np.isfinite(cambio_pred)
            else "estable",
        }

    return reporte


def _muestra_referencia(perfil: PerfilReferencia, nombre: str) -> np.ndarray:
    """Valores de referencia para el KS.

    Se usa la submuestra guardada al entrenar, para comparar contra datos
    reales. Si el perfil viene de una versión anterior sin submuestra, se
    reconstruye una aproximación a partir de los intervalos.
    """
    guardada = perfil.muestras.get(nombre)
    if guardada:
        return np.asarray(guardada, dtype=float)

    cortes = perfil.bordes.get(nombre, [])
    proporciones = perfil.proporciones.get(nombre, [])
    if len(cortes) < 2 or not proporciones:
        return np.array([], dtype=float)
    puntos = [(cortes[i] + cortes[i + 1]) / 2.0 for i in range(len(cortes) - 1)]
    repeticiones = [max(1, int(round(p * 1000))) for p in proporciones]
    return np.repeat(np.asarray(puntos, dtype=float), repeticiones)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def imprimir_reporte(reporte: dict[str, Any]) -> None:
    print()
    print("=" * 104)
    print(f"MONITOREO DE DERIVA — periodo {reporte['periodo_actual']}")
    print("=" * 104)
    print(f"{'variable':<16}{'PSI':>9}{'KS':>9}{'p-valor':>10}{'cambio %':>11}{'nulos %':>10}  severidad")
    print("-" * 104)
    for fila in reporte["features"]:
        valor_psi = "—" if fila["psi"] is None else f"{fila['psi']:.4f}"
        cambio = "—" if fila["cambio_pct"] is None else f"{fila['cambio_pct']:+.1f}"
        print(
            f"{fila['feature']:<16}{valor_psi:>9}{fila['ks']:>9.4f}{fila['p_valor']:>10.4f}"
            f"{cambio:>11}{fila['pct_nulos']:>10.2f}  {fila['severidad']}"
        )
    print("-" * 104)
    resumen = reporte["resumen"]
    print(
        f"Veredicto: {reporte['veredicto'].upper()}  |  "
        f"estables={resumen['estable']} atencion={resumen['atencion']} alerta={resumen['alerta']}"
    )
    if "prediccion" in reporte:
        pred = reporte["prediccion"]
        print(
            f"Predicción media: referencia={pred['media_referencia']} "
            f"actual={pred['media_actual']} ({pred['cambio_pct']:+.1f}%)"
        )
    print("=" * 104)


def _ventana_actual(panel: pd.DataFrame, meses: int, periodo: str | None) -> tuple[pd.DataFrame, str]:
    panel = panel.copy()
    panel["periodo"] = pd.PeriodIndex(panel["periodo"].astype(str), freq="M")
    fin = pd.Period(periodo, freq="M") if periodo else panel["periodo"].max()
    disponible = panel.loc[panel["periodo"] <= fin]
    if disponible.empty:
        raise ValueError(f"No hay datos hasta el periodo {fin}")
    periodos = sorted(disponible["periodo"].unique())[-meses:]
    ventana = disponible.loc[disponible["periodo"].isin(periodos)]
    return ventana, str(periodos[-1])


def ejecutar(cfg: Config, meses: int, periodo: str | None) -> dict[str, Any]:
    modelo, meta = cargar_modelo(cfg)
    directorio = cfg.models_dir / meta.get("run_id", "")
    if not (directorio / ARCHIVO_PERFIL).is_file():
        directorio = _directorio_del_modelo(cfg, meta)
    perfil = cargar_perfil(directorio)

    ruta = cfg.processed_dir / "panel_completo.csv"
    if not ruta.is_file():
        raise FileNotFoundError(f"No existe {ruta}. Ejecuta primero: divorcios-build")
    panel = pd.read_csv(ruta)

    actual, ultimo = _ventana_actual(panel, meses, periodo)
    actual = actual.dropna(subset=meta["modelo"]["features"])
    if actual.empty:
        raise ValueError("La ventana seleccionada no tiene filas con features completas.")

    prediccion = predecir_dataframe(modelo, meta, actual)
    reporte = evaluar_deriva(actual, perfil, prediccion, periodo_actual=ultimo)
    reporte["modelo"] = {"run_id": meta.get("run_id"), "tipo": meta.get("modelo", {}).get("tipo")}
    return reporte


def _directorio_del_modelo(cfg: Config, meta: dict) -> Path:
    """Fallback cuando los metadatos no traen ``run_id``."""
    for candidato in cfg.models_dir.glob("*/" + ARCHIVO_PERFIL):
        return candidato.parent
    raise FileNotFoundError("Ningún modelo tiene perfil de referencia; reentrena.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compara los datos recientes contra la distribución de entrenamiento."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--meses", type=int, default=3, help="Meses recientes a agregar (por omisión 3)"
    )
    parser.add_argument("--periodo", default=None, help="Último mes a considerar (AAAA-MM)")
    parser.add_argument("--salida", type=Path, default=None)
    parser.add_argument(
        "--no-fallar",
        action="store_true",
        help="Devuelve 0 aunque el veredicto sea deriva significativa",
    )
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config)

    try:
        reporte = ejecutar(cfg, args.meses, args.periodo)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        log.error("%s", exc)
        return 1

    imprimir_reporte(reporte)
    destino = args.salida or (cfg.reports_dir / "drift.json")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Reporte de deriva escrito en %s", destino)

    if reporte["veredicto"] == "deriva_significativa" and not args.no_fallar:
        log.warning("Deriva significativa: conviene reentrenar.")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
