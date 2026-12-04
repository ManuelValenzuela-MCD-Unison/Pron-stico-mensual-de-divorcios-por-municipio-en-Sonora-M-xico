"""Construcción del dataset procesado.

Orquesta el pipeline completo de datos:

    data/ (crudo)  ->  ingesta  ->  validación  ->  limpieza
                   ->  features  ->  artifacts/processed/*.csv

Todo lo que se escribe queda con su huella en ``manifest.json``, de modo
que un entrenamiento posterior puede declarar exactamente con qué datos
se produjo.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

import divorcios
from divorcios.clean import limpiar_todo
from divorcios.config import Config, load_config
from divorcios.features import construir_panel
from divorcios.ingest import cargar_crudo
from divorcios.logs import get_logger, setup_logging
from divorcios.readers import sha256_archivo
from divorcios.train import entorno
from divorcios.validate import checks_calidad, detectar_ventana

log = get_logger(__name__)

COLS_DIVORCIOS = [
    "cve_mun",
    "anio_divorcio",
    "mes_divorcio",
    "fecha_divorcio",
    "fecha_matrimonio",
    "duracion_anios",
    "edad_div1",
    "edad_div2",
    "edad_al_casar1",
    "edad_al_casar2",
    "sexo_div1",
    "sexo_div2",
]
COLS_MATRIMONIOS = [
    "cve_mun",
    "anio_matrimonio",
    "mes_matrimonio",
    "fecha_matrimonio",
    "edad_cty1",
    "edad_cty2",
    "sexo_cty1",
    "sexo_cty2",
    "diferencia_edad",
]


def _escribir(df: pd.DataFrame, ruta: Path, columnas: list[str] | None = None) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if columnas:
        presentes = [c for c in columnas if c in df.columns]
        df = df.loc[:, presentes]
    # `lineterminator` y `float_format` fijos: en Windows pandas escribiría
    # CRLF y, con la representación por omisión, diferencias de un bit en el
    # último decimal harían que el SHA-256 del panel no coincidiera con el del
    # contenedor Linux. Con esto el panel es byte-idéntico en ambas
    # plataformas y el `run_id` resulta comparable.
    df.to_csv(
        ruta,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        float_format="%.12f",
    )
    log.info("Escrito %s (%d filas, %d columnas)", ruta.name, len(df), df.shape[1])
    return ruta


def construir(cfg: Config) -> dict:
    """Ejecuta el pipeline de datos y devuelve el manifiesto generado."""
    cfg.crear_directorios()

    # 1) Ingesta
    crudo = cargar_crudo(cfg)

    # 2) Limpieza (acumula hallazgos)
    datos = limpiar_todo(crudo, cfg)

    # 3) Ventana temporal: excluye los años truncados
    ventana = detectar_ventana(datos.divorcios, cfg)

    # 4) Reglas de calidad sobre lo limpio
    reporte = datos.reporte
    reporte.extender(checks_calidad(datos, ventana, cfg))

    # 5) Features
    panel = construir_panel(
        datos.divorcios,
        datos.matrimonios,
        datos.marginacion,
        datos.marginacion_historica,
        ventana,
        cfg,
    )

    # 6) Persistencia
    rutas: dict[str, str] = {}
    rutas["divorcios"] = str(
        _escribir(datos.divorcios, cfg.processed_dir / "divorcios_limpios.csv", COLS_DIVORCIOS)
    )
    rutas["matrimonios"] = str(
        _escribir(datos.matrimonios, cfg.processed_dir / "matrimonios_limpios.csv", COLS_MATRIMONIOS)
    )
    rutas["marginacion"] = str(
        _escribir(
            datos.marginacion,
            cfg.processed_dir / "marginacion.csv",
            ["cve_mun", "nom_mun", "pob_tot", "im_2020", "gm_2020", "gm_ordinal", "imn_2020", "posicion"],
        )
    )

    municipios = (
        datos.marginacion.loc[:, ["cve_mun", "nom_mun"]]
        .drop_duplicates("cve_mun")
        .sort_values("cve_mun")
    )
    rutas["municipios"] = str(_escribir(municipios, cfg.processed_dir / "municipios.csv"))

    cols_panel = [
        "cve_mun",
        "nom_mun",
        "periodo",
        "mes_objetivo",
        "anio",
        "mes",
        "y",
        "y_raw",
        "mat",
        "y_objetivo",
        "pob_tot",
        "im_2020",
        *panel.features,
    ]
    cols_panel = list(dict.fromkeys(cols_panel))
    rutas["panel_completo"] = str(
        _escribir(panel.completo, cfg.processed_dir / "panel_completo.csv", cols_panel)
    )
    rutas["panel_modelo"] = str(
        _escribir(panel.modelo, cfg.processed_dir / "panel_modelo.csv", cols_panel)
    )

    # 7) Manifiesto y reporte de validación
    manifiesto = {
        "generado": datetime.now(UTC).isoformat(),
        "paquete_version": divorcios.__version__,
        "config_huella": cfg.huella(),
        "entorno": entorno(),
        "ventana": ventana.to_dict(),
        "panel": panel.metadatos,
        "conteos": {
            "divorcios_limpios": int(len(datos.divorcios)),
            "matrimonios_limpios": int(len(datos.matrimonios)),
            "municipios_marginacion": int(len(municipios)),
            "panel_completo": int(len(panel.completo)),
            "panel_modelo": int(len(panel.modelo)),
        },
        "inventario": crudo.inventario.to_dict(orient="records"),
        "archivos_generados": {
            nombre: {
                "ruta": str(Path(r).relative_to(cfg.root)),
                "sha256": sha256_archivo(r),
            }
            for nombre, r in rutas.items()
        },
        "calidad": reporte.to_dict(),
    }
    (cfg.processed_dir / "manifest.json").write_text(
        json.dumps(manifiesto, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (cfg.reports_dir / "validation.json").write_text(
        json.dumps({"ventana": ventana.to_dict(), **reporte.to_dict()}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    _imprimir_resumen(manifiesto, panel.metadatos, ventana)
    return manifiesto


def _imprimir_resumen(manifiesto: dict, meta_panel: dict, ventana) -> None:
    c = manifiesto["conteos"]
    print()
    print("=" * 88)
    print("DATASET CONSTRUIDO")
    print("=" * 88)
    print(f"  Divorcios limpios      : {c['divorcios_limpios']:,}")
    print(f"  Matrimonios limpios    : {c['matrimonios_limpios']:,}")
    print(f"  Municipios (marginación): {c['municipios_marginacion']}")
    print(f"  Panel completo         : {c['panel_completo']:,} filas")
    print(f"  Panel de modelado      : {c['panel_modelo']:,} filas")
    print("-" * 88)
    print(f"  Ventana utilizable     : {ventana.desde} -> {ventana.hasta}")
    if ventana.excluidos:
        print("  Años excluidos:")
        for anio, motivo in ventana.excluidos.items():
            print(f"    {anio}: {motivo}")
    print("-" * 88)
    print(f"  Features ({len(meta_panel['features'])}): {', '.join(meta_panel['features'])}")
    print(f"  Horizonte              : {meta_panel['horizonte']} mes(es)")
    print(f"  Municipios en el panel : {meta_panel['n_municipios']}")
    print(f"  Objetivo (% ceros)     : {meta_panel['pct_ceros_objetivo']:.1%}")
    print("=" * 88)
    print("Siguiente paso: divorcios-train")
    print("=" * 88)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Construye el dataset procesado.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config)
    try:
        construir(cfg)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        log.error("Fallo en la construcción del dataset: %s", exc)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
