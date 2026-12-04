"""Entrenamiento, evaluación y registro del modelo.

Además de entrenar, este módulo produce una **ablación**: ajusta el modelo
con y sin efectos fijos por municipio y compara ambos contra baselines
ingenuos. Esa tabla es la evidencia de que el modelo aporta algo, y también
la que documenta que la marginación no es identificable cuando se controla
por municipio.

Genera estas evidencias de MLOps:

1. ``artifacts/models/<run_id>/`` con el modelo y su ``metadata.json``
   (huella de configuración, commit de git, versión de librerías, métricas).
2. ``artifacts/models/latest.json`` apuntando al último modelo entrenado.
3. ``artifacts/reports/metrics.json`` y ``metrics.md`` con la comparación.
4. ``artifacts/reports/predicciones_test.csv`` para auditar caso por caso.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import divorcios
from divorcios.config import Config, load_config
from divorcios.drift import (
    ARCHIVO_PERFIL,
    UMBRAL_PSI_ALERTA,
    UMBRAL_PSI_ATENCION,
    calcular_perfil,
    guardar_perfil,
)
from divorcios.features import FEATURES_ESTATICAS
from divorcios.inference import ARCHIVO_LATEST
from divorcios.logs import get_logger, setup_logging
from divorcios.metrics import evaluar, metricas_por_grupo
from divorcios.models import ModeloBase, crear_modelo, guardar
from divorcios.tracking import anotar_metadatos
from divorcios.tracking import registrar as registrar_en_mlflow

log = get_logger(__name__)

ARCHIVO_PANEL = "panel_modelo.csv"


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------
def cargar_panel(cfg: Config) -> pd.DataFrame:
    ruta = cfg.processed_dir / ARCHIVO_PANEL
    if not ruta.is_file():
        raise FileNotFoundError(f"No existe {ruta}. Ejecuta primero: divorcios-build")
    df = pd.read_csv(ruta)
    for col in ("periodo", "mes_objetivo"):
        if col in df.columns:
            df[col] = pd.PeriodIndex(df[col].astype(str), freq="M")
    df["cve_mun"] = df["cve_mun"].astype(int)
    return df


def sha256_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with Path(ruta).open("rb") as fh:
        while bloque := fh.read(1 << 20):
            h.update(bloque)
    return h.hexdigest()


def info_git(root: Path) -> dict[str, Any]:
    """Lee el commit actual sin invocar a git.

    Dentro del contenedor no hay repositorio, así que el commit llega como
    argumento de build (``GIT_COMMIT``) y se recoge de la variable de entorno.
    """
    git_dir = Path(root) / ".git"
    if not git_dir.exists():
        commit = os.environ.get("DIVORCIOS_GIT_COMMIT", "").strip()
        if commit:
            return {"commit": commit, "rama": "imagen", "fuente": "argumento de build"}
        return {}
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            ref = head[5:]
            ruta = git_dir / ref
            commit = ruta.read_text(encoding="utf-8").strip() if ruta.is_file() else None
            rama = ref.rsplit("/", 1)[-1]
        else:
            commit, rama = head, "detached"
        return {"commit": commit, "rama": rama}
    except OSError:  # pragma: no cover
        return {}


def entorno() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "plataforma": platform.platform(),
    }


# --------------------------------------------------------------------------
# Particiones, variantes y baselines
# --------------------------------------------------------------------------
def partir_holdout(df: pd.DataFrame, test_meses: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Últimos ``test_meses`` meses objetivo como prueba."""
    meses = np.sort(df["mes_objetivo"].unique())
    if len(meses) <= test_meses:
        raise ValueError(
            f"Hay {len(meses)} meses objetivo y se piden {test_meses} de prueba; "
            "no queda conjunto de entrenamiento."
        )
    corte = meses[-test_meses]
    train = df.loc[df["mes_objetivo"] < corte].copy()
    test = df.loc[df["mes_objetivo"] >= corte].copy()
    return train, test


def variantes_modelo(cfg: Config, features: list[str]) -> list[dict[str, Any]]:
    """Variantes a ajustar. La marcada con ``servir`` es la que se registra.

    - ``poisson_glm``: sin offset ni efectos fijos. Es el único escenario en
      que la marginación y la población compiten libremente, y por eso suele
      sobreajustar el nivel de cada municipio.
    - ``poisson_glm_offset``: el nivel reciente entra como *offset* con
      coeficiente fijo 1 (``log`` de la media móvil de 12 meses). Las demás
      covariables explican la desviación respecto de ese nivel; así el modelo
      se adapta al nivel del momento y la marginación sigue siendo estimable.
    - ``poisson_glm_ef``: intercepto por municipio. Quita las variables
      constantes en el tiempo porque son colineales con él.
    """
    sin_estaticas = [f for f in features if f not in FEATURES_ESTATICAS]

    if cfg.model.tipo != "poisson_glm":
        return [
            {
                "etiqueta": cfg.model.tipo,
                "features": features,
                "efectos_fijos": False,
                "offset": None,
                "servir": True,
            }
        ]

    variantes = [
        {
            "etiqueta": "poisson_glm",
            "features": features,
            "efectos_fijos": False,
            "offset": None,
        },
        {
            "etiqueta": "poisson_glm_ef",
            "features": sin_estaticas,
            "efectos_fijos": True,
            "offset": None,
        },
    ]
    for variante in variantes:
        variante["servir"] = variante["etiqueta"] == cfg.model.variante
    if not any(v["servir"] for v in variantes):
        disponibles = [v["etiqueta"] for v in variantes]
        raise ValueError(
            f"model.variante={cfg.model.variante!r} no existe; opciones: {disponibles}"
        )
    return variantes


def predicciones_baseline(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Pronósticos de referencia. Sirven para saber si el modelo aporta algo."""
    salida: dict[str, np.ndarray] = {}
    for nombre, columna in (
        ("ingenuo_estacional", "y_lag12"),
        ("ingenuo_ultimo_mes", "y_lag1"),
        ("media_movil_3", "y_roll3"),
        ("media_movil_6", "y_roll6"),
    ):
        if columna in df.columns:
            serie = df[columna].astype(float)
            salida[nombre] = serie.fillna(serie.mean()).to_numpy()
    return salida


def tabla_metricas(
    df_test: pd.DataFrame, predicciones: dict[str, np.ndarray], objetivo: str
) -> pd.DataFrame:
    filas = []
    for nombre, pred in predicciones.items():
        m = evaluar(df_test[objetivo], pred)
        filas.append({"metodo": nombre, **m})
    tabla = pd.DataFrame(filas)
    return tabla.sort_values("mae").reset_index(drop=True)


def _grupos(df: pd.DataFrame, usar: bool):
    return df["cve_mun"].to_numpy() if usar else None


def _offset(df: pd.DataFrame, columna: str | None) -> np.ndarray | None:
    """Offset en escala log. Se acota en 0.5 para evitar ``log(0)``."""
    if not columna:
        return None
    return np.log(np.clip(df[columna].to_numpy(dtype=float), 0.5, None))


def validacion_rodante(
    df: pd.DataFrame,
    cfg: Config,
    features: list[str],
    objetivo: str,
    efectos_fijos: bool,
    offset_col: str | None = None,
    n_folds: int = 3,
) -> pd.DataFrame:
    """Validación con origen móvil y ventana expansiva.

    Los pliegues se toman del periodo **anterior** al holdout, para que sean
    evidencia independiente y no una repetición del conjunto de prueba.
    """
    meses = np.sort(df["mes_objetivo"].unique())
    meses_disponibles = meses[: len(meses) - cfg.split.test_meses]
    filas = []
    for i in range(n_folds):
        fin = len(meses_disponibles) - i * cfg.split.test_meses
        inicio = fin - cfg.split.test_meses
        if inicio < 0:
            continue
        bloque = meses_disponibles[inicio:fin]
        if len(bloque) == 0:
            continue

        train = df.loc[df["mes_objetivo"] < bloque[0]]
        test = df.loc[df["mes_objetivo"].isin(bloque)]
        if train.empty or test.empty:
            continue

        modelo = crear_modelo(cfg, efectos_fijos=efectos_fijos)
        modelo.fit(
            train[features].to_numpy(dtype=float),
            train[objetivo].to_numpy(dtype=float),
            features,
            _grupos(train, efectos_fijos),
            _offset(train, offset_col),
        )
        pred = modelo.predict(
            test[features].to_numpy(dtype=float),
            _grupos(test, efectos_fijos),
            _offset(test, offset_col),
        )
        m = evaluar(test[objetivo], pred)

        base = predicciones_baseline(test).get("media_movil_6")
        m_base = evaluar(test[objetivo], base) if base is not None else {}

        filas.append(
            {
                "fold": i + 1,
                "desde": str(pd.Period(bloque[0], freq="M")),
                "hasta": str(pd.Period(bloque[-1], freq="M")),
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "mae_modelo": m["mae"],
                "mae_baseline": m_base.get("mae"),
                "smape_modelo": m["smape"],
                "smape_baseline": m_base.get("smape"),
            }
        )
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------
# Entrenamiento
# --------------------------------------------------------------------------
def entrenar(cfg: Config, semilla: int | None = None) -> tuple[ModeloBase, dict[str, Any]]:
    """Entrena, evalúa y registra el modelo configurado."""
    np.random.seed(cfg.project.semilla if semilla is None else semilla)

    panel = cargar_panel(cfg)
    ruta_panel = cfg.processed_dir / ARCHIVO_PANEL
    ruta_manifest = cfg.processed_dir / "manifest.json"
    manifest = (
        json.loads(ruta_manifest.read_text(encoding="utf-8")) if ruta_manifest.is_file() else {}
    )

    features_todas = manifest.get("panel", {}).get("features")
    if not features_todas:
        raise ValueError("El manifiesto no declara features. Corre de nuevo: divorcios-build")
    features_todas = [f for f in features_todas if f in panel.columns]
    objetivo = "y_objetivo"

    log.info("Panel: %d filas, %d features, objetivo=%s", len(panel), len(features_todas), objetivo)

    train, test = partir_holdout(panel, cfg.split.test_meses)
    log.info(
        "Holdout: train=%d filas (%s a %s) | test=%d filas (%s a %s)",
        len(train),
        train["mes_objetivo"].min(),
        train["mes_objetivo"].max(),
        len(test),
        test["mes_objetivo"].min(),
        test["mes_objetivo"].max(),
    )

    y_train = train[objetivo].to_numpy(dtype=float)
    y_test = test[objetivo].to_numpy(dtype=float)

    # -- ajuste de todas las variantes -----------------------------------
    predicciones: dict[str, np.ndarray] = dict(predicciones_baseline(test))
    ajustados: dict[str, dict[str, Any]] = {}

    for variante in variantes_modelo(cfg, features_todas):
        etiqueta = variante["etiqueta"]
        usar_ef = variante["efectos_fijos"]
        col_off = variante["offset"]
        modelo = crear_modelo(cfg, efectos_fijos=usar_ef)
        modelo.fit(
            train[variante["features"]].to_numpy(dtype=float),
            y_train,
            variante["features"],
            _grupos(train, usar_ef),
            _offset(train, col_off),
        )
        pred = modelo.predict(
            test[variante["features"]].to_numpy(dtype=float),
            _grupos(test, usar_ef),
            _offset(test, col_off),
        )
        predicciones[f"modelo_{etiqueta}"] = pred
        ajustados[etiqueta] = {"modelo": modelo, "variante": variante, "pred": pred}
        log.info(
            "Variante %-16s ajustada en %s iteraciones | MAE test = %.4f",
            etiqueta,
            getattr(modelo, "n_iter_", "n/d"),
            evaluar(y_test, pred)["mae"],
        )

    tabla = tabla_metricas(test, predicciones, objetivo)

    servido = next(k for k, v in ajustados.items() if v["variante"]["servir"])
    modelo_servido = ajustados[servido]["modelo"]
    variante_servida = ajustados[servido]["variante"]
    pred_servido = ajustados[servido]["pred"]

    metricas_test = evaluar(y_test, pred_servido)
    pred_train_servido = modelo_servido.predict(
        train[variante_servida["features"]].to_numpy(dtype=float),
        _grupos(train, variante_servida["efectos_fijos"]),
        _offset(train, variante_servida["offset"]),
    )
    metricas_train = evaluar(y_train, pred_train_servido)

    # Perfil de referencia para el monitoreo de deriva: qué distribución vio
    # el modelo al entrenar. Se guarda junto al modelo.
    perfil_deriva = calcular_perfil(
        train,
        variante_servida["features"],
        prediccion=pred_train_servido,
        periodo={
            "desde": str(train["mes_objetivo"].min()),
            "hasta": str(train["mes_objetivo"].max()),
        },
    )

    detalle = test.copy()
    detalle["prediccion"] = pred_servido
    detalle["error"] = detalle["prediccion"] - detalle[objetivo]
    por_municipio = metricas_por_grupo(detalle, "cve_mun", objetivo, "prediccion")
    por_mes = metricas_por_grupo(
        detalle.assign(mes_txt=detalle["mes_objetivo"].astype(str)), "mes_txt", objetivo, "prediccion"
    )

    rodante = (
        validacion_rodante(
            panel,
            cfg,
            variante_servida["features"],
            objetivo,
            variante_servida["efectos_fijos"],
            variante_servida["offset"],
        )
        if cfg.split.esquema == "rolling"
        else pd.DataFrame()
    )

    nombre_metodo = f"modelo_{servido}"
    fila_modelo = tabla.loc[tabla["metodo"] == nombre_metodo].iloc[0]
    baselines = tabla.loc[tabla["metodo"] != nombre_metodo]
    mejor_baseline = baselines.iloc[0]
    mejora = float(mejor_baseline["mae"] - fila_modelo["mae"])
    mejora_pct = 100.0 * mejora / mejor_baseline["mae"] if mejor_baseline["mae"] else 0.0

    metadatos: dict[str, Any] = {
        "creado": datetime.now(UTC).isoformat(),
        "paquete_version": divorcios.__version__,
        "config_huella": cfg.huella(),
        "config": cfg.to_dict(),
        "git": info_git(cfg.root),
        "entorno": entorno(),
        "datos": {
            "panel": str(ruta_panel.relative_to(cfg.root)) if ruta_panel.is_file() else ARCHIVO_PANEL,
            "panel_sha256": sha256_archivo(ruta_panel) if ruta_panel.is_file() else None,
            "n_filas": int(len(panel)),
            "n_municipios": int(panel["cve_mun"].nunique()),
            "ventana": manifest.get("ventana", {}),
        },
        "modelo": {
            "tipo": modelo_servido.nombre,
            "variante": servido,
            "hiperparametros": modelo_servido.hiperparametros(),
            "features": variante_servida["features"],
            "objetivo": objetivo,
            "efectos_fijos": bool(variante_servida["efectos_fijos"]),
            "offset": variante_servida["offset"],
            "n_iter": getattr(modelo_servido, "n_iter_", None),
            "devianza_train": getattr(modelo_servido, "devianza_", None),
        },
        "particion": {
            "esquema": cfg.split.esquema,
            "test_meses": cfg.split.test_meses,
            "train": {
                "desde": str(train["mes_objetivo"].min()),
                "hasta": str(train["mes_objetivo"].max()),
                "n": int(len(train)),
            },
            "test": {
                "desde": str(test["mes_objetivo"].min()),
                "hasta": str(test["mes_objetivo"].max()),
                "n": int(len(test)),
            },
        },
        "deriva": {
            "perfil": ARCHIVO_PERFIL,
            "n_filas_referencia": perfil_deriva.n_filas,
            "n_features": len(perfil_deriva.features),
            "periodo": perfil_deriva.periodo,
            "umbrales": {
                "psi_atencion": UMBRAL_PSI_ATENCION,
                "psi_alerta": UMBRAL_PSI_ALERTA,
            },
        },
        "metricas": {
            "test": metricas_test,
            "train": metricas_train,
            "ablacion": tabla.to_dict(orient="records"),
            "mejor_baseline": mejor_baseline["metodo"],
            "mejora_mae": round(mejora, 4),
            "mejora_mae_pct": round(mejora_pct, 2),
            "validacion_rodante": rodante.to_dict(orient="records"),
        },
    }

    # -- artefactos ------------------------------------------------------
    cfg.crear_directorios()
    huella_datos = (metadatos["datos"]["panel_sha256"] or "sinpanel")[:8]
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{huella_datos}"
    directorio = cfg.models_dir / run_id
    metadatos["run_id"] = run_id
    guardar(modelo_servido, directorio, metadatos)
    guardar_perfil(perfil_deriva, directorio)

    (cfg.models_dir / ARCHIVO_LATEST).write_text(
        json.dumps({"run_id": run_id, "directorio": str(directorio.relative_to(cfg.root))}, indent=2),
        encoding="utf-8",
    )

    # Registro opcional en MLflow. Un fallo del registro no debe tumbar el
    # entrenamiento: el modelo ya está guardado y el registro propio sigue
    # siendo la fuente de verdad.
    if cfg.tracking.mlflow:
        try:
            run_mlflow = registrar_en_mlflow(cfg, metadatos, directorio)
        except Exception as exc:  # noqa: BLE001 - se degrada de forma explícita
            log.warning("No se pudo registrar la corrida en MLflow: %s", exc)
        else:
            if run_mlflow:
                anotar_metadatos(directorio, run_mlflow, cfg.tracking.experimento)

    reporte = {
        "run_id": run_id,
        "config_huella": metadatos["config_huella"],
        "particion": metadatos["particion"],
        "metricas": metadatos["metricas"],
        "por_municipio_top": por_municipio.head(10).to_dict(orient="records"),
        "por_mes": por_mes.to_dict(orient="records"),
    }
    (cfg.reports_dir / "metrics.json").write_text(
        json.dumps(reporte, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    detalle[["cve_mun", "mes_objetivo", objetivo, "prediccion", "error"]].to_csv(
        cfg.reports_dir / "predicciones_test.csv", index=False, lineterminator="\n"
    )

    coef = modelo_servido.coeficientes()
    if coef is not None:
        coef.to_csv(cfg.reports_dir / "coeficientes.csv", index=False, lineterminator="\n")

    (cfg.reports_dir / "metrics.md").write_text(
        _markdown_metricas(tabla, metricas_train, metricas_test, rodante, coef, metadatos, servido),
        encoding="utf-8",
    )

    _imprimir_resumen(tabla, metricas_test, mejora_pct, mejor_baseline["metodo"], coef, run_id, servido,
                      variante_servida["efectos_fijos"])
    metadatos["directorio"] = str(directorio)
    return modelo_servido, metadatos


# --------------------------------------------------------------------------
# Reportes
# --------------------------------------------------------------------------
def _tabla_markdown(df: pd.DataFrame) -> str:
    """Tabla Markdown sin depender de ``tabulate``."""
    columnas = [str(c) for c in df.columns]
    lineas = [
        "| " + " | ".join(columnas) + " |",
        "|" + "|".join(["---"] * len(columnas)) + "|",
    ]
    for fila in df.itertuples(index=False, name=None):
        celdas = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in fila]
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas)


def _tabla_train_test(metricas_train: dict, metricas_test: dict) -> pd.DataFrame:
    """Compara las métricas de train y test conservando el nombre de cada una."""
    return pd.DataFrame(
        {
            "metrica": list(metricas_train.keys()),
            "train": [metricas_train[k] for k in metricas_train],
            "test": [metricas_test.get(k) for k in metricas_train],
        }
    )


def _markdown_metricas(
    tabla: pd.DataFrame,
    metricas_train: dict,
    metricas_test: dict,
    rodante: pd.DataFrame,
    coef: pd.DataFrame | None,
    metadatos: dict,
    servido: str,
) -> str:
    lineas = [
        "# Métricas del modelo",
        "",
        f"- Generado: {metadatos['creado']}",
        f"- Variante servida: `{servido}`",
        f"- Huella de configuración: `{metadatos['config_huella']}`",
        f"- Commit: `{metadatos.get('git', {}).get('commit', 'n/d')}`",
        f"- Ventana: {metadatos['particion']['train']['desde']} a "
        f"{metadatos['particion']['test']['hasta']}",
        "",
        "## Ablación: modelo contra baselines (conjunto de prueba)",
        "",
        _tabla_markdown(tabla),
        "",
        f"Mejor baseline: `{metadatos['metricas']['mejor_baseline']}` — "
        f"mejora de MAE del modelo: {metadatos['metricas']['mejora_mae_pct']:+.2f}%.",
        "",
        "## Entrenamiento vs prueba (variante servida)",
        "",
        _tabla_markdown(_tabla_train_test(metricas_train, metricas_test)),
        "",
    ]
    if not rodante.empty:
        lineas += ["## Validación con origen móvil", "", _tabla_markdown(rodante), ""]
    if coef is not None:
        lineas += [
            "## Coeficientes (razón de incidencia por unidad)",
            "",
            _tabla_markdown(coef.head(15)),
            "",
            "La razón de incidencia es el factor multiplicativo sobre el número esperado de "
            "divorcios por cada unidad adicional de la variable, con el resto constante.",
            "",
        ]
    return "\n".join(lineas)


def _imprimir_resumen(
    tabla: pd.DataFrame,
    metricas_test: dict,
    mejora_pct: float,
    mejor_baseline: str,
    coef: pd.DataFrame | None,
    run_id: str,
    servido: str,
    efectos_fijos: bool,
) -> None:
    print()
    print("=" * 92)
    print(f"RESULTADOS — run {run_id} — variante servida: {servido}")
    print("=" * 92)
    print(tabla.to_string(index=False))
    print("-" * 92)
    if mejora_pct >= 0:
        print(f"El modelo reduce el MAE {mejora_pct:.1f}% frente al mejor baseline ({mejor_baseline}).")
    else:
        print(
            f"ATENCIÓN: el modelo es {abs(mejora_pct):.1f}% peor que el baseline "
            f"'{mejor_baseline}' (MAE {metricas_test['mae']:.3f})."
        )
    if efectos_fijos:
        print(
            "Nota: con efectos fijos por municipio la marginación queda absorbida por el\n"
            "      intercepto de cada municipio; su efecto se estima en la variante sin\n"
            "      efectos fijos, que aparece como fila aparte en la tabla."
        )
    if coef is not None:
        print("\nVariables con mayor efecto (razón de incidencia):")
        print(coef.head(8).to_string(index=False))
    print("=" * 92)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entrena y evalúa el modelo de divorcios.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--semilla", type=int, default=None, help="Sobrescribe la semilla")
    parser.add_argument("--mlflow", action="store_true", help="Registra la corrida en MLflow")
    parser.add_argument(
        "--sin-mlflow", action="store_true", help="Desactiva el registro en MLflow"
    )
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config)
    if args.mlflow:
        cfg.tracking.mlflow = True
    if args.sin_mlflow:
        cfg.tracking.mlflow = False
    try:
        _, meta = entrenar(cfg, semilla=args.semilla)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        log.error("%s", exc)
        return 1
    log.info("Entrenamiento terminado: %s", meta.get("run_id"))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
