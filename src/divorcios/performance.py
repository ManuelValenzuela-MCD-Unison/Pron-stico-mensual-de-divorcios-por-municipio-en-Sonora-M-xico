"""Monitoreo del desempeño: pronósticos guardados contra el conteo real.

**Qué faltaba.** El monitoreo de deriva vigila las **entradas**: si las variables
que alimentan al modelo se movieron. Este módulo vigila las **salidas**: si el
modelo sigue acertando.

Para eso hacía falta algo que el pipeline no tenía: **memoria de sus propios
pronósticos**. `divorcios-predict` escribía un CSV que se sobrescribía en cada
corrida, así que no había forma de comparar una predicción vieja con el conteo
real del mes que pronosticó. Ahora cada pronóstico se guarda en
``artifacts/predictions/pronostico_<periodo>_<run_id>.csv``.

**Cómo se mide.** Cuando el mes pronosticado ya tiene conteo real en el panel,
este módulo cruza ambos y calcula MAE, RMSE, sMAPE y sesgo. El MAE se compara
contra el **MAE de referencia**: el que ese mismo modelo obtuvo en su conjunto
de prueba al entrenar. Un desempeño en producción mucho peor que el de
entrenamiento es la señal de que algo cambió.

**Umbrales.** Hasta +20 % sobre el MAE de referencia es normal (el conjunto de
prueba es un mes distinto); entre +20 % y +50 % pide atención; más de +50 % se
marca como degradado. Son umbrales de operación, no pruebas estadísticas, y
están declarados en el reporte para que se puedan discutir.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from divorcios.config import Config, load_config
from divorcios.logs import get_logger, setup_logging
from divorcios.metrics import evaluar

log = get_logger(__name__)

DIR_PRONOSTICOS = "predictions"
ARCHIVO_PANEL = "panel_completo.csv"
COLUMNAS = ["cve_mun", "periodo_pronostico", "pronostico", "run_id", "generado"]

UMBRAL_EN_LINEA = 0.20
UMBRAL_ATENCION = 0.50


# --------------------------------------------------------------------------
# Registro de pronósticos
# --------------------------------------------------------------------------
def directorio_pronosticos(cfg: Config) -> Path:
    return cfg.artifacts_dir / DIR_PRONOSTICOS


def guardar_pronostico(cfg: Config, pronostico: pd.DataFrame, meta: dict) -> Path:
    """Persiste un pronóstico para poder contrastarlo cuando lleguen los datos.

    Un archivo por (periodo, corrida): nunca se sobrescribe, de modo que el
    historial completo queda disponible para auditar.
    """
    if pronostico.empty:
        raise ValueError("No hay pronóstico que guardar.")

    directorio = directorio_pronosticos(cfg)
    directorio.mkdir(parents=True, exist_ok=True)

    periodo = str(pronostico["periodo_pronostico"].iloc[0])
    run_id = meta.get("run_id") or "sin_run_id"

    salida = pronostico.copy()
    salida["run_id"] = run_id
    salida["generado"] = datetime.now(UTC).isoformat()

    ruta = directorio / f"pronostico_{periodo}_{run_id}.csv"
    salida.loc[:, COLUMNAS].to_csv(ruta, index=False, lineterminator="\n")
    log.info("Pronóstico guardado en %s", ruta)
    return ruta


def cargar_pronosticos(cfg: Config) -> pd.DataFrame:
    """Lee todos los pronósticos guardados."""
    directorio = directorio_pronosticos(cfg)
    if not directorio.is_dir():
        return pd.DataFrame(columns=COLUMNAS)

    partes: list[pd.DataFrame] = []
    for ruta in sorted(directorio.glob("pronostico_*.csv")):
        try:
            partes.append(pd.read_csv(ruta))
        except (OSError, pd.errors.ParserError) as exc:  # pragma: no cover
            log.warning("No se pudo leer %s: %s", ruta.name, exc)
            continue

    if not partes:
        return pd.DataFrame(columns=COLUMNAS)

    df = pd.concat(partes, ignore_index=True)
    df["cve_mun"] = pd.to_numeric(df["cve_mun"], errors="coerce").astype("Int64")
    df["periodo_pronostico"] = df["periodo_pronostico"].astype(str)
    df["pronostico"] = pd.to_numeric(df["pronostico"], errors="coerce")
    return df.drop_duplicates(
        subset=["cve_mun", "periodo_pronostico", "run_id"], keep="last"
    ).reset_index(drop=True)


# --------------------------------------------------------------------------
# Conciliación
# --------------------------------------------------------------------------
def _mae_referencia(cfg: Config, run_id: str) -> float | None:
    """MAE de prueba del modelo, como referencia para juzgar el desempeño."""
    ruta = cfg.models_dir / run_id / "metadata.json"
    if not ruta.is_file():
        return None
    try:
        meta = json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):  # pragma: no cover
        return None
    valor = ((meta.get("metricas") or {}).get("test") or {}).get("mae")
    return float(valor) if isinstance(valor, int | float) else None


def severidad_por_desvio(desvio: float | None) -> str:
    """Clasifica el desvío relativo del MAE contra la referencia."""
    if desvio is None:
        return "sin_referencia"
    if desvio <= UMBRAL_EN_LINEA:
        return "en_linea"
    if desvio <= UMBRAL_ATENCION:
        return "atencion"
    return "degradado"


def _leer_reales(cfg: Config) -> pd.DataFrame:
    ruta = cfg.processed_dir / ARCHIVO_PANEL
    if not ruta.is_file():
        raise FileNotFoundError(f"No existe {ruta}. Ejecuta primero: divorcios-build")
    panel = pd.read_csv(ruta, usecols=["cve_mun", "periodo", "y"])
    panel["periodo"] = panel["periodo"].astype(str)
    panel["cve_mun"] = pd.to_numeric(panel["cve_mun"], errors="coerce").astype("Int64")
    return panel.rename(columns={"periodo": "periodo_pronostico", "y": "real"})


def conciliar(cfg: Config) -> dict[str, Any]:
    """Cruza los pronósticos guardados con el conteo real disponible."""
    pronosticos = cargar_pronosticos(cfg)
    if pronosticos.empty:
        return {
            "generado": datetime.now(UTC).isoformat(),
            "veredicto": "sin_pronosticos",
            "n_pronosticos": 0,
            "n_conciliados": 0,
            "n_pendientes": 0,
            "corridas": [],
            "umbrales": {"en_linea": UMBRAL_EN_LINEA, "atencion": UMBRAL_ATENCION},
        }

    reales = _leer_reales(cfg)
    union = pronosticos.merge(reales, on=["cve_mun", "periodo_pronostico"], how="left")

    conciliados = union[union["real"].notna()]
    pendientes = union[union["real"].isna()]

    corridas: list[dict[str, Any]] = []
    for (run_id, periodo), grupo in conciliados.groupby(
        ["run_id", "periodo_pronostico"], observed=True
    ):
        metricas = evaluar(grupo["real"], grupo["pronostico"])
        referencia = _mae_referencia(cfg, str(run_id))
        desvio = (
            (metricas["mae"] - referencia) / referencia
            if referencia and referencia > 0
            else None
        )
        corridas.append(
            {
                "run_id": str(run_id),
                "periodo": str(periodo),
                "n": int(len(grupo)),
                "mae": metricas["mae"],
                "rmse": metricas["rmse"],
                "smape": metricas["smape"],
                "sesgo": metricas["sesgo"],
                "mae_referencia": round(referencia, 4) if referencia else None,
                "desvio_pct": None if desvio is None else round(desvio * 100.0, 2),
                "severidad": severidad_por_desvio(desvio),
            }
        )

    corridas.sort(key=lambda c: c["desvio_pct"] if c["desvio_pct"] is not None else -1e9, reverse=True)

    severidades = {c["severidad"] for c in corridas}
    if not corridas:
        veredicto = "sin_actuals"
    elif "degradado" in severidades:
        veredicto = "desempeno_degradado"
    elif "atencion" in severidades:
        veredicto = "desempeno_con_atencion"
    elif severidades == {"sin_referencia"}:
        # Sin MAE de referencia no se puede juzgar: no es lo mismo que estar bien.
        veredicto = "sin_referencia"
    else:
        veredicto = "desempeno_en_linea"

    return {
        "generado": datetime.now(UTC).isoformat(),
        "veredicto": veredicto,
        "n_pronosticos": int(len(pronosticos)),
        "n_conciliados": int(len(conciliados)),
        "n_pendientes": int(len(pendientes)),
        "periodos_pendientes": sorted(pendientes["periodo_pronostico"].unique().tolist()),
        "corridas": corridas,
        "umbrales": {"en_linea": UMBRAL_EN_LINEA, "atencion": UMBRAL_ATENCION},
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def imprimir_reporte(reporte: dict[str, Any]) -> None:
    print()
    print("=" * 100)
    print("MONITOREO DEL DESEMPEÑO")
    print("=" * 100)
    print(
        f"Pronósticos guardados: {reporte['n_pronosticos']} | "
        f"conciliados con dato real: {reporte['n_conciliados']} | "
        f"pendientes: {reporte['n_pendientes']}"
    )
    if reporte["periodos_pendientes"]:
        print(f"Periodos sin dato real todavía: {', '.join(reporte['periodos_pendientes'])}")
    print("-" * 100)

    if reporte["corridas"]:
        print(
            f"{'periodo':<10}{'run_id':<26}{'n':>5}{'MAE':>9}{'ref':>9}"
            f"{'desvío %':>11}{'sesgo':>9}  severidad"
        )
        print("-" * 100)
        for c in reporte["corridas"]:
            ref = "—" if c["mae_referencia"] is None else f"{c['mae_referencia']:.3f}"
            desvio = "—" if c["desvio_pct"] is None else f"{c['desvio_pct']:+.1f}"
            print(
                f"{c['periodo']:<10}{c['run_id']:<26}{c['n']:>5}{c['mae']:>9.3f}"
                f"{ref:>9}{desvio:>11}{c['sesgo']:>9.3f}  {c['severidad']}"
            )
    else:
        print("Sin pronósticos conciliados: todavía no hay conteo real del mes pronosticado.")

    print("-" * 100)
    print(f"Veredicto: {reporte['veredicto'].upper()}")
    print("=" * 100)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Contrasta los pronósticos guardados contra el conteo real."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--salida", type=Path, default=None)
    parser.add_argument(
        "--no-fallar",
        action="store_true",
        help="Devuelve 0 aunque el desempeño esté degradado",
    )
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config)

    try:
        reporte = conciliar(cfg)
    except (FileNotFoundError, KeyError) as exc:
        log.error("%s", exc)
        return 1

    imprimir_reporte(reporte)

    destino = args.salida or (cfg.reports_dir / "performance.json")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Reporte de desempeño escrito en %s", destino)

    if reporte["veredicto"] == "desempeno_degradado" and not args.no_fallar:
        log.warning("Desempeño degradado respecto del entrenamiento: conviene reentrenar.")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
