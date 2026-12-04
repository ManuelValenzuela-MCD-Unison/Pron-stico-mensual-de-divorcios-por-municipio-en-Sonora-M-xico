"""Modelos de pronóstico de conteos.

Se ofrecen dos backends con la misma interfaz mínima:

- ``PoissonGLM``: regresión de Poisson por mínimos cuadrados ponderados
  iterados (IRLS) con penalización ridge, implementada solo con NumPy. Es
  el modelo por defecto porque no añade dependencias, entrena en
  milisegundos y sus coeficientes se leen como razones de incidencia.
- ``HistGBM``: gradient boosting de histogramas de scikit-learn con pérdida
  de Poisson. Requiere el extra ``gbm``.

**Efectos fijos por municipio.** Como el pronóstico es para municipios ya
conocidos (no para municipios nuevos), el GLM puede incluir un intercepto
por municipio. Eso absorbe el nivel histórico de cada uno y deja que las
covariables expliquen la variación mensual. El costo es que las variables
constantes en el tiempo dentro de un municipio —la marginación— quedan
perfectamente colineales con esos interceptos y dejan de ser estimables;
por eso la ablación sin efectos fijos se reporta aparte.

La persistencia es explícita: NumPy ``.npz`` + JSON para el GLM, ``joblib``
para el GBM. Nada de pickles opacos sin metadatos.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from divorcios.config import Config
from divorcios.logs import get_logger
from divorcios.metrics import poisson_deviance

log = get_logger(__name__)

ARCHIVO_NPZ = "modelo.npz"
ARCHIVO_JOBLIB = "modelo.joblib"
ARCHIVO_META = "metadata.json"


class ModeloBase:
    """Interfaz mínima que comparten los backends."""

    nombre = "base"

    def fit(
        self, X, y, nombres: list[str] | None = None, grupos=None, offset=None
    ) -> "ModeloBase":
        raise NotImplementedError

    def predict(self, X, grupos=None, offset=None) -> np.ndarray:
        raise NotImplementedError

    def coeficientes(self) -> pd.DataFrame | None:
        return None

    def hiperparametros(self) -> dict[str, Any]:
        return {}


class PoissonGLM(ModeloBase):
    """Regresión de Poisson con enlace log, ridge y efectos fijos opcionales."""

    nombre = "poisson_glm"

    def __init__(
        self,
        ridge: float = 1.0,
        max_iter: int = 200,
        tol: float = 1e-8,
        efectos_fijos: bool = False,
    ):
        self.ridge = float(ridge)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.efectos_fijos = bool(efectos_fijos)
        self.coef_: np.ndarray | None = None
        self.media_: np.ndarray | None = None
        self.desv_: np.ndarray | None = None
        self.nombres_: list[str] = []
        self.categorias_: np.ndarray | None = None
        self.n_iter_: int = 0
        self.devianza_: float = float("nan")

    # -- diseño ----------------------------------------------------------
    def _matriz(self, X, grupos, ajustando: bool) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve las covariables y la matriz de dummies de municipio."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X debe ser una matriz 2-D")
        if not self.efectos_fijos:
            return X, np.empty((len(X), 0))

        if grupos is None:
            raise ValueError(
                "Este modelo usa efectos fijos por municipio: hay que pasar 'grupos'."
            )
        grupos = np.asarray(grupos)
        if ajustando:
            self.categorias_ = np.unique(grupos)
        elif self.categorias_ is None:
            raise RuntimeError("El modelo no está ajustado: no hay categorías guardadas.")

        desconocidos = np.setdiff1d(np.unique(grupos), self.categorias_)
        if len(desconocidos):
            raise ValueError(f"Municipios no vistos en el ajuste: {desconocidos[:10]}")

        codigos = np.searchsorted(self.categorias_, grupos)
        dummies = (codigos[:, None] == np.arange(1, len(self.categorias_))[None, :]).astype(
            float
        )
        return X, dummies

    # -- ajuste ----------------------------------------------------------
    def fit(
        self, X, y, nombres: list[str] | None = None, grupos=None, offset=None
    ) -> "PoissonGLM":
        y = np.asarray(y, dtype=float).ravel()
        X = np.asarray(X, dtype=float)
        if len(X) != len(y):
            raise ValueError("X y y tienen longitudes distintas")
        if (y < 0).any():
            raise ValueError("La regresión de Poisson requiere y >= 0")

        self.nombres_ = list(nombres) if nombres else [f"x{i}" for i in range(X.shape[1])]
        Xr, dummies = self._matriz(X, grupos, ajustando=True)
        desplazamiento = self._offset(offset, len(Xr))

        self.media_ = Xr.mean(axis=0)
        desv = Xr.std(axis=0, ddof=0)
        desv[desv == 0] = 1.0
        self.desv_ = desv

        # Las covariables se estandarizan; las dummies se dejan en 0/1 para
        # que la penalización actúe sobre el nivel de cada municipio.
        Z = np.column_stack([np.ones(len(Xr)), (Xr - self.media_) / self.desv_, dummies])
        n_vars = Z.shape[1]
        beta = np.zeros(n_vars)
        beta[0] = np.log(max(y.mean(), 1e-3))

        n_reales = len(self.nombres_)
        n_dummies = dummies.shape[1]
        # Solo se penalizan las covariables: el intercepto global y los
        # interceptos por municipio son parámetros de nivel y deben estimarse
        # libres. Penalizarlos los encoge hacia la media global y sesga a la
        # baja los municipios pequeños.
        penalizacion = np.concatenate(
            [np.zeros(1), np.full(n_reales, self.ridge), np.zeros(n_dummies)]
        )

        dev_prev = np.inf
        for iteracion in range(1, self.max_iter + 1):
            # La respuesta de trabajo se construye con el predictor lineal
            # SIN el offset: así el offset se cancela en la ecuación normal y
            # el paso de Newton sigue siendo b + H^-1 Z'(y - mu). Si se
            # incluyera, aparecería un término extra Z'W·offset y el ajuste
            # divergiría.
            eta_sin_offset = Z @ beta
            eta = np.clip(eta_sin_offset + desplazamiento, -30.0, 30.0)
            mu = np.exp(eta)
            w = np.maximum(mu, 1e-9)
            z = eta_sin_offset + (y - mu) / w

            z_pesada = Z * w[:, None]
            hessiana = Z.T @ z_pesada + np.diag(penalizacion)
            gradiente = z_pesada.T @ z
            try:
                beta_nuevo = np.linalg.solve(hessiana, gradiente)
            except np.linalg.LinAlgError:  # pragma: no cover - matriz casi singular
                beta_nuevo = np.linalg.lstsq(hessiana, gradiente, rcond=None)[0]

            dev = poisson_deviance(y, mu)

            # Retroceso de paso: un paso completo de Newton puede disparar la
            # devianza si el problema está mal condicionado (por ejemplo con
            # un offset y predictores muy correlacionados). Se acepta el paso
            # solo si no empeora el ajuste.
            paso = 1.0
            beta_cand = beta_nuevo
            dev_cand = dev
            for _ in range(12):
                mu_cand = np.exp(np.clip(Z @ beta_cand + desplazamiento, -30.0, 30.0))
                dev_cand = poisson_deviance(y, mu_cand)
                if np.isfinite(dev_cand) and dev_cand <= dev + max(1e-9, 1e-10 * abs(dev)):
                    break
                paso *= 0.5
                beta_cand = beta + paso * (beta_nuevo - beta)

            beta = beta_cand
            self.n_iter_ = iteracion
            if np.isfinite(dev_prev) and abs(dev_cand - dev_prev) <= self.tol * max(
                1.0, abs(dev_prev)
            ):
                dev_prev = dev_cand
                break
            dev_prev = dev_cand

        self.coef_ = beta
        self.devianza_ = float(dev_prev)
        return self

    # -- predicción ------------------------------------------------------
    def predict(self, X, grupos=None, offset=None) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("El modelo no está ajustado")
        Xr, dummies = self._matriz(X, grupos, ajustando=False)
        Z = np.column_stack([np.ones(len(Xr)), (Xr - self.media_) / self.desv_, dummies])
        if Z.shape[1] != len(self.coef_):
            raise ValueError("El número de columnas no coincide con el modelo ajustado")
        eta = Z @ self.coef_ + self._offset(offset, len(Xr))
        return np.exp(np.clip(eta, -30.0, 30.0))

    @staticmethod
    def _offset(offset, n: int) -> np.ndarray:
        """Desplazamiento aditivo en la escala del enlace (log).

        Se usa para fijar el nivel esperado (por ejemplo ``log`` de la media
        móvil de 12 meses) con coeficiente 1, dejando que el resto de las
        covariables explique la desviación respecto de ese nivel.
        """
        if offset is None:
            return np.zeros(n)
        valores = np.asarray(offset, dtype=float).ravel()
        if len(valores) != n:
            raise ValueError("El offset debe tener una entrada por fila")
        return valores

    # -- interpretación --------------------------------------------------
    def coeficientes(self) -> pd.DataFrame:
        """Coeficientes de las covariables (sin intercepto ni dummies)."""
        if self.coef_ is None:
            raise RuntimeError("El modelo no está ajustado")
        k = len(self.nombres_)
        beta = self.coef_[1 : 1 + k]
        por_unidad = beta / self.desv_
        return (
            pd.DataFrame(
                {
                    "variable": self.nombres_,
                    "coef_estandarizado": beta,
                    "coef_por_unidad": por_unidad,
                    "razon_incidencia": np.exp(por_unidad),
                }
            )
            .sort_values("coef_estandarizado", key=np.abs, ascending=False)
            .reset_index(drop=True)
        )

    def hiperparametros(self) -> dict[str, Any]:
        return {
            "ridge": self.ridge,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "efectos_fijos": self.efectos_fijos,
        }


class HistGBM(ModeloBase):
    """Gradient boosting de histogramas con pérdida de Poisson (scikit-learn)."""

    nombre = "hist_gbm"

    def __init__(self, semilla: int = 42, efectos_fijos: bool = False, **kwargs):
        self.semilla = int(semilla)
        self.efectos_fijos = bool(efectos_fijos)
        self.kwargs = kwargs
        self._modelo = None
        self.nombres_: list[str] = []

    @staticmethod
    def _clase():
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
        except ImportError as exc:  # pragma: no cover - depende del entorno
            raise RuntimeError(
                "El backend 'hist_gbm' requiere scikit-learn. "
                "Instálalo con: pip install -e '.[gbm]'"
            ) from exc
        return HistGradientBoostingRegressor

    def fit(self, X, y, nombres: list[str] | None = None, grupos=None, offset=None) -> "HistGBM":
        if offset is not None:
            raise ValueError("El backend hist_gbm no admite offset; usa poisson_glm.")
        cls = self._clase()
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.nombres_ = list(nombres) if nombres else [f"x{i}" for i in range(X.shape[1])]
        self._modelo = cls(loss="poisson", random_state=self.semilla, **self.kwargs)
        self._modelo.fit(X, y)
        return self

    def predict(self, X, grupos=None, offset=None) -> np.ndarray:
        if self._modelo is None:
            raise RuntimeError("El modelo no está ajustado")
        return np.clip(self._modelo.predict(np.asarray(X, dtype=float)), 0.0, None)

    def hiperparametros(self) -> dict[str, Any]:
        return {"semilla": self.semilla, "efectos_fijos": False, **self.kwargs}


def crear_modelo(cfg: Config, efectos_fijos: bool | None = None) -> ModeloBase:
    """Instancia el backend configurado.

    ``efectos_fijos`` permite forzar la variante en la ablación sin tocar
    el archivo de configuración.
    """
    if cfg.model.tipo == "poisson_glm":
        ef = (cfg.model.variante == "poisson_glm_ef") if efectos_fijos is None else efectos_fijos
        return PoissonGLM(
            ridge=cfg.model.ridge,
            max_iter=cfg.model.max_iter,
            tol=cfg.model.tol,
            efectos_fijos=ef,
        )
    if cfg.model.tipo == "hist_gbm":
        hg = cfg.model.hist_gbm
        return HistGBM(
            semilla=cfg.project.semilla,
            max_iter=hg.max_iter,
            learning_rate=hg.learning_rate,
            max_depth=hg.max_depth,
            l2_regularization=hg.l2_regularization,
            min_samples_leaf=hg.min_samples_leaf,
        )
    raise ValueError(f"Backend desconocido: {cfg.model.tipo}")


# --------------------------------------------------------------------------
# Persistencia
# --------------------------------------------------------------------------
def guardar(modelo: ModeloBase, directorio: Path, metadatos: dict[str, Any]) -> Path:
    """Guarda el modelo y sus metadatos en ``directorio``."""
    directorio = Path(directorio)
    directorio.mkdir(parents=True, exist_ok=True)
    meta = {**metadatos, "modelo": {**metadatos.get("modelo", {}), "tipo": modelo.nombre}}

    if isinstance(modelo, PoissonGLM):
        categorias = (
            np.asarray(modelo.categorias_) if modelo.categorias_ is not None else np.array([], dtype=int)
        )
        np.savez(
            directorio / ARCHIVO_NPZ,
            coef=modelo.coef_,
            media=modelo.media_,
            desv=modelo.desv_,
            nombres=np.array(modelo.nombres_, dtype=object),
            categorias=categorias,
            hiperparametros=json.dumps(modelo.hiperparametros()),
        )
        meta["modelo"]["archivo"] = ARCHIVO_NPZ
        meta["modelo"]["efectos_fijos"] = modelo.efectos_fijos
        meta["modelo"]["n_municipios_modelados"] = int(len(categorias))
    elif isinstance(modelo, HistGBM):
        import joblib

        joblib.dump(modelo._modelo, directorio / ARCHIVO_JOBLIB)
        meta["modelo"]["archivo"] = ARCHIVO_JOBLIB
        meta["modelo"]["nombres"] = modelo.nombres_
    else:  # pragma: no cover
        raise TypeError(f"Tipo de modelo no soportado: {type(modelo)}")

    (directorio / ARCHIVO_META).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    log.info("Modelo guardado en %s", directorio)
    return directorio


def cargar(directorio: Path) -> tuple[ModeloBase, dict[str, Any]]:
    """Carga un modelo guardado con :func:`guardar`."""
    directorio = Path(directorio)
    ruta_meta = directorio / ARCHIVO_META
    if not ruta_meta.is_file():
        raise FileNotFoundError(f"No hay metadata.json en {directorio}")

    meta = json.loads(ruta_meta.read_text(encoding="utf-8"))
    info = meta.get("modelo", {})
    tipo = info.get("tipo")

    if tipo == "poisson_glm":
        datos = np.load(directorio / ARCHIVO_NPZ, allow_pickle=True)
        hiper = json.loads(str(datos["hiperparametros"]))
        modelo = PoissonGLM(**hiper)
        modelo.coef_ = datos["coef"]
        modelo.media_ = datos["media"]
        modelo.desv_ = datos["desv"]
        modelo.nombres_ = [str(n) for n in datos["nombres"]]
        categorias = datos["categorias"]
        modelo.categorias_ = np.asarray(categorias) if len(categorias) else None
    elif tipo == "hist_gbm":
        import joblib

        modelo = HistGBM(semilla=meta.get("config", {}).get("project", {}).get("semilla", 42))
        modelo._modelo = joblib.load(directorio / ARCHIVO_JOBLIB)
        modelo.nombres_ = info.get("nombres", [])
    else:
        raise ValueError(f"Tipo de modelo desconocido en metadata: {tipo!r}")

    return modelo, meta
