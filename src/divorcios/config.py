"""Configuración tipada del proyecto, cargada desde `config/config.yaml`.

Reglas:
- Todos los caminos son relativos a la raíz del repositorio.
- Se puede sobreescribir con variables de entorno para no tocar el YAML
  dentro de Docker: `DIVORCIOS_CONFIG`, `DIVORCIOS_RAW_DIR`,
  `DIVORCIOS_ARTIFACTS_DIR`.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

try:  # PyYAML es la vía normal.
    import yaml

    MOTOR_YAML = "pyyaml"
except ImportError:  # pragma: no cover - respaldo para entornos sin paquetes
    from divorcios import yaml_min as yaml

    MOTOR_YAML = "yaml_min"

ENV_CONFIG = "DIVORCIOS_CONFIG"
ENV_RAW = "DIVORCIOS_RAW_DIR"
ENV_ARTIFACTS = "DIVORCIOS_ARTIFACTS_DIR"


class ConfigError(RuntimeError):
    """La configuración no se pudo cargar o contiene valores inválidos."""


@dataclass
class ProjectCfg:
    nombre: str = "divorcios-sonora"
    semilla: int = 42


@dataclass
class PathsCfg:
    raw_dir: str = "data"
    artifacts_dir: str = "artifacts"


@dataclass
class VentanaCfg:
    """Reglas para decidir qué años entran al modelado.

    La detección es automática porque cinco archivos de divorcios están
    truncados. Un año truncado se reconoce por su baja cobertura de
    municipios, no por su volumen: 2020 tiene pocos divorcios (cierre de
    juzgados) pero sí cubre el estado, mientras que 2015-2019 no.
    """

    modo: str = "auto"
    desde: str = "2020-01"
    hasta: str = "2024-12"
    min_cobertura_relativa: float = 0.5
    min_municipios_relativa: float = 0.7
    anios_excluidos: list[int] = field(default_factory=list)


@dataclass
class DataCfg:
    entidad: str = "Sonora"
    cve_ent: int = 26
    n_municipios: int = 72
    anio_min: int = 2015
    anio_max: int = 2024
    ventana: VentanaCfg = field(default_factory=VentanaCfg)


@dataclass
class ValidationCfg:
    edad_min: int = 12
    edad_max: int = 100
    fallar_en_error: bool = True


@dataclass
class FeaturesCfg:
    horizonte: int = 1
    lags: list[int] = field(default_factory=lambda: [1, 2, 3, 6, 12])
    ventanas_roll: list[int] = field(default_factory=lambda: [3, 6, 12])
    meses_calentamiento: int = 12
    incluir_marginacion: bool = True
    covid_desde: str = "2021-01"
    covid_hasta: str = "2021-12"


@dataclass
class SplitCfg:
    esquema: str = "holdout"
    test_meses: int = 12


@dataclass
class HistGbmCfg:
    max_iter: int = 400
    learning_rate: float = 0.05
    max_depth: int = 6
    l2_regularization: float = 1.0
    min_samples_leaf: int = 20


@dataclass
class ModelCfg:
    tipo: str = "poisson_glm"
    # Variante que se registra y se sirve: poisson_glm | poisson_glm_ef.
    # Las dos se ajustan siempre; esta decide cuál queda en producción.
    variante: str = "poisson_glm_ef"
    ridge: float = 1.0
    max_iter: int = 200
    tol: float = 1e-8
    hist_gbm: HistGbmCfg = field(default_factory=HistGbmCfg)


@dataclass
class ApiCfg:
    host: str = "0.0.0.0"
    port: int = 8000


@dataclass
class TrackingCfg:
    """Registro opcional de corridas en MLflow."""

    mlflow: bool = False
    experimento: str = "divorcios-sonora"
    # Vacío = SQLite local en artifacts/mlflow.db. Se puede apuntar a un
    # servidor, por ejemplo http://mlflow:5000.
    uri: str = ""


@dataclass
class Config:
    root: Path
    project: ProjectCfg
    paths: PathsCfg
    data: DataCfg
    validation: ValidationCfg
    features: FeaturesCfg
    split: SplitCfg
    model: ModelCfg
    api: ApiCfg
    tracking: TrackingCfg

    # -- rutas resueltas -------------------------------------------------
    @property
    def raw_dir(self) -> Path:
        return (self.root / self.paths.raw_dir).resolve()

    @property
    def artifacts_dir(self) -> Path:
        return (self.root / self.paths.artifacts_dir).resolve()

    @property
    def interim_dir(self) -> Path:
        return self.artifacts_dir / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.artifacts_dir / "processed"

    @property
    def reports_dir(self) -> Path:
        return self.artifacts_dir / "reports"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    def crear_directorios(self) -> None:
        for d in (self.interim_dir, self.processed_dir, self.reports_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)

    # -- serialización ---------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("root", None)
        return d

    def huella(self) -> str:
        """SHA-256 del contenido efectivo de la configuración.

        Se guarda junto al modelo para poder decir con qué configuración
        exacta fue entrenado.
        """
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    # -- validación ------------------------------------------------------
    def validar(self) -> None:
        if self.data.ventana.modo not in {"auto", "fijo"}:
            raise ConfigError(f"data.ventana.modo inválido: {self.data.ventana.modo!r}")
        if self.split.esquema not in {"holdout", "rolling"}:
            raise ConfigError(f"split.esquema inválido: {self.split.esquema!r}")
        if self.model.tipo not in {"poisson_glm", "hist_gbm"}:
            raise ConfigError(f"model.tipo inválido: {self.model.tipo!r}")
        if self.model.tipo == "poisson_glm" and self.model.variante not in {
            "poisson_glm",
            "poisson_glm_ef",
        }:
            raise ConfigError(
                f"model.variante inválido: {self.model.variante!r} "
                "(opciones: 'poisson_glm', 'poisson_glm_ef')"
            )
        if self.features.horizonte < 1:
            raise ConfigError("features.horizonte debe ser >= 1")
        if self.split.test_meses < 1:
            raise ConfigError("split.test_meses debe ser >= 1")
        if self.validation.edad_min >= self.validation.edad_max:
            raise ConfigError("validation.edad_min debe ser menor que edad_max")
        for nombre, valor in (("desde", self.data.ventana.desde), ("hasta", self.data.ventana.hasta)):
            try:
                _parsear_mes(valor)
            except ValueError as exc:
                raise ConfigError(f"data.ventana.{nombre} no es 'AAAA-MM': {valor!r}") from exc


def _parsear_mes(texto: str) -> tuple[int, int]:
    anio, _, mes = str(texto).partition("-")
    a, m = int(anio), int(mes)
    if not (1 <= m <= 12) or not (1900 <= a <= 2200):
        raise ValueError(texto)
    return a, m


def _construir(cls: type, datos: dict[str, Any]) -> Any:
    """Instancia dataclasses anidadas a partir de un dict, ignorando llaves extra."""
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in datos:
            continue
        valor = datos[f.name]
        tipo = hints.get(f.name)
        if isinstance(tipo, type) and is_dataclass(tipo) and isinstance(valor, dict):
            kwargs[f.name] = _construir(tipo, valor)
        else:
            kwargs[f.name] = valor
    return cls(**kwargs)


def _ruta_config_por_defecto() -> Path:
    candidatos = [
        Path.cwd() / "config" / "config.yaml",
        Path(__file__).resolve().parents[2] / "config" / "config.yaml",
    ]
    for c in candidatos:
        if c.is_file():
            return c
    raise ConfigError(
        "No se encontró config/config.yaml. Pásalo con --config o define "
        f"{ENV_CONFIG}."
    )


def load_config(path: str | Path | None = None) -> Config:
    """Carga la configuración desde YAML y aplica las variables de entorno."""
    elegido = path or os.environ.get(ENV_CONFIG)
    ruta = Path(elegido) if elegido else _ruta_config_por_defecto()
    ruta = ruta.resolve()

    if not ruta.is_file():
        raise ConfigError(f"No existe el archivo de configuración: {ruta}")

    with ruta.open("r", encoding="utf-8") as fh:
        crudo = yaml.safe_load(fh) or {}
    if not isinstance(crudo, dict):
        raise ConfigError(f"El YAML raíz debe ser un mapeo: {ruta}")

    root = ruta.parent.parent
    paths_raw = dict(crudo.get("paths") or {})
    paths_raw["raw_dir"] = os.environ.get(ENV_RAW, paths_raw.get("raw_dir", "data"))
    paths_raw["artifacts_dir"] = os.environ.get(
        ENV_ARTIFACTS, paths_raw.get("artifacts_dir", "artifacts")
    )

    cfg = Config(
        root=root,
        project=_construir(ProjectCfg, crudo.get("project") or {}),
        paths=_construir(PathsCfg, paths_raw),
        data=_construir(DataCfg, crudo.get("data") or {}),
        validation=_construir(ValidationCfg, crudo.get("validation") or {}),
        features=_construir(FeaturesCfg, crudo.get("features") or {}),
        split=_construir(SplitCfg, crudo.get("split") or {}),
        model=_construir(ModelCfg, crudo.get("model") or {}),
        api=_construir(ApiCfg, crudo.get("api") or {}),
        tracking=_construir(TrackingCfg, crudo.get("tracking") or {}),
    )
    cfg.validar()
    return cfg
