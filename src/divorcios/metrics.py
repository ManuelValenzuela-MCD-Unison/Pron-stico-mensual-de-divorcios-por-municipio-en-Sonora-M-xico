"""Métricas de evaluación para conteos.

Se reportan métricas en escala absoluta (MAE, RMSE) y relativas (sMAPE),
más la desviación de Poisson, que es la función de pérdida natural cuando
el objetivo son conteos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _a_arreglo(x) -> np.ndarray:
    return np.asarray(x, dtype=float).ravel()


def poisson_deviance(y, yhat, eps: float = 1e-9) -> float:
    """Desviación media de Poisson (0 es ajuste perfecto).

    Para ``y = 0`` el término ``y * log(y / mu)`` se define como 0.
    """
    y = _a_arreglo(y)
    mu = np.clip(_a_arreglo(yhat), eps, None)
    if len(y) == 0:
        return float("nan")
    termino = np.where(y > 0, y * np.log(np.clip(y, eps, None) / mu), 0.0)
    return float(2.0 * np.sum(termino - (y - mu)) / len(y))


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(_a_arreglo(y) - _a_arreglo(yhat))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((_a_arreglo(y) - _a_arreglo(yhat)) ** 2)))


def sesgo(y, yhat) -> float:
    """Error medio con signo: >0 subestima, <0 sobreestima."""
    return float(np.mean(_a_arreglo(yhat) - _a_arreglo(y)))


def smape(y, yhat, eps: float = 1e-9) -> float:
    """sMAPE en porcentaje; robusto a ceros."""
    y = _a_arreglo(y)
    yhat = _a_arreglo(yhat)
    denominador = np.abs(y) + np.abs(yhat) + eps
    return float(100.0 * np.mean(2.0 * np.abs(y - yhat) / denominador))


def evaluar(y, yhat) -> dict[str, float]:
    """Paquete de métricas estándar."""
    y = _a_arreglo(y)
    yhat = _a_arreglo(yhat)
    return {
        "n": int(len(y)),
        "mae": round(mae(y, yhat), 4),
        "rmse": round(rmse(y, yhat), 4),
        "smape": round(smape(y, yhat), 2),
        "sesgo": round(sesgo(y, yhat), 4),
        "dev_poisson": round(poisson_deviance(y, yhat), 4),
        "media_real": round(float(np.mean(y)), 3),
        "media_pred": round(float(np.mean(yhat)), 3),
    }


def metricas_por_grupo(
    df: pd.DataFrame, columna: str, y: str, yhat: str
) -> pd.DataFrame:
    """Desagrega el desempeño por municipio o por mes."""
    filas = []
    for valor, grupo in df.groupby(columna, observed=True):
        m = evaluar(grupo[y], grupo[yhat])
        filas.append({columna: valor, **m})
    return pd.DataFrame(filas).sort_values("mae", ascending=False).reset_index(drop=True)
