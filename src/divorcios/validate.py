"""Reglas de calidad y detección de la ventana temporal utilizable.

Este módulo cumple dos funciones:

1. **Auditoría de datos** (`divorcios-validate`): corre reglas sobre los
   datos crudos y limpios, imprime una tabla y escribe un JSON. Devuelve
   código de salida distinto de cero si hay errores, de modo que sirve como
   compuerta en CI y en el pipeline de Docker.
2. **Detección de años truncados**: decide, con evidencia, qué años de
   divorcios entran al modelo. Es la pieza que evita entrenar con los
   archivos incompletos de 2015-2019.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from divorcios.clean import DatosLimpios, limpiar_todo
from divorcios.config import Config, load_config
from divorcios.hallazgos import Hallazgo, Reporte
from divorcios.ingest import cargar_crudo
from divorcios.logs import get_logger, setup_logging

log = get_logger(__name__)


# --------------------------------------------------------------------------
# Cobertura anual y detección de truncamiento
# --------------------------------------------------------------------------
@dataclass
class Ventana:
    """Años que entran al modelo y el motivo de cada exclusión."""

    anios: list[int]
    excluidos: dict[int, str]
    cobertura: pd.DataFrame

    @property
    def desde(self) -> str:
        return f"{min(self.anios):04d}-01"

    @property
    def hasta(self) -> str:
        return f"{max(self.anios):04d}-12"

    def to_dict(self) -> dict:
        return {
            "anios": self.anios,
            "desde": self.desde,
            "hasta": self.hasta,
            "excluidos": {str(k): v for k, v in self.excluidos.items()},
            "cobertura": self.cobertura.to_dict(orient="records"),
        }


def cobertura_anual(divorcios: pd.DataFrame) -> pd.DataFrame:
    """Registros y municipios distintos por año de divorcio."""
    valido = divorcios.loc[divorcios["anio_divorcio"].notna()]
    tabla = (
        valido.groupby(valido["anio_divorcio"].astype(int), observed=True)
        .agg(registros=("cve_mun", "size"), municipios=("cve_mun", "nunique"))
        .reset_index()
        .rename(columns={"anio_divorcio": "anio"})
    )
    return tabla.sort_values("anio").reset_index(drop=True)


def detectar_ventana(divorcios: pd.DataFrame, cfg: Config) -> Ventana:
    """Marca como truncados los años que fallan volumen y cobertura a la vez."""
    cobertura = cobertura_anual(divorcios)
    if cobertura.empty:
        raise ValueError("No hay divorcios con fecha válida: no se puede definir la ventana.")

    ref_registros = int(cobertura["registros"].max())
    ref_municipios = int(cobertura["municipios"].max())

    anios: list[int] = []
    excluidos: dict[int, str] = {}
    manuales = set(cfg.data.ventana.anios_excluidos)

    for fila in cobertura.itertuples(index=False):
        anio = int(fila.anio)
        ratio_reg = fila.registros / ref_registros if ref_registros else 0.0
        ratio_mun = fila.municipios / ref_municipios if ref_municipios else 0.0

        if anio in manuales:
            excluidos[anio] = "excluido manualmente en config.data.ventana.anios_excluidos"
            continue

        poco_volumen = ratio_reg < cfg.data.ventana.min_cobertura_relativa
        poca_cobertura = ratio_mun < cfg.data.ventana.min_municipios_relativa

        if poco_volumen and poca_cobertura:
            excluidos[anio] = (
                f"posible truncamiento: {fila.registros} registros "
                f"({ratio_reg:.1%} del máximo) y {fila.municipios} municipios "
                f"({ratio_mun:.1%} del máximo)"
            )
            continue

        anios.append(anio)

    if not anios:
        raise ValueError("Todos los años quedaron excluidos; revisa la configuración.")

    ventana = Ventana(anios=anios, excluidos=excluidos, cobertura=cobertura)
    for anio, motivo in excluidos.items():
        log.warning("Año %d EXCLUIDO — %s", anio, motivo)
    log.info("Ventana utilizable: %s a %s (%d años)", ventana.desde, ventana.hasta, len(anios))
    return ventana


# --------------------------------------------------------------------------
# Reglas de calidad
# --------------------------------------------------------------------------
def _regla(
    df: pd.DataFrame, nombre: str, tabla: str, severidad: str, mascara, detalle: str = ""
) -> Hallazgo:
    afectados = int(pd.Series(mascara).fillna(False).sum())
    # Una regla que no encontró nada es información, no una alerta.
    return Hallazgo(
        check=nombre,
        tabla=tabla,
        severidad=severidad if afectados else "info",
        afectados=afectados,
        total=len(df),
        detalle=detalle,
    )


def checks_calidad(datos: DatosLimpios, ventana: Ventana, cfg: Config) -> list[Hallazgo]:
    """Reglas de integridad sobre los datos ya limpios."""
    h: list[Hallazgo] = []
    div, mat = datos.divorcios, datos.matrimonios
    marg = datos.marginacion

    # --- divorcios ---
    if not div.empty:
        h.append(_regla(div, "municipio_ausente", "divorcios", "error", div["cve_mun"].isna(),
                        "municipio vacío o fuera de 1..999"))
        h.append(_regla(div, "duracion_negativa", "divorcios", "error",
                        div["duracion_anios"] < 0, "divorcio antes del matrimonio"))
        h.append(_regla(div, "fecha_divorcio_ausente", "divorcios", "advertencia",
                        div["fecha_divorcio"].isna(), "no se puede ubicar en el panel"))
        h.append(_regla(div, "edad_div1_ausente", "divorcios", "info", div["edad_div1"].isna()))
        fuera_de_ventana = div["anio_divorcio"].notna() & ~div["anio_divorcio"].astype("float").isin(
            ventana.anios
        )
        h.append(_regla(div, "registros_fuera_de_ventana", "divorcios", "info", fuera_de_ventana,
                        f"años excluidos: {sorted(ventana.excluidos)}"))

    # --- matrimonios ---
    if not mat.empty:
        h.append(_regla(mat, "municipio_ausente", "matrimonios", "error", mat["cve_mun"].isna(),
                        "municipio vacío o fuera de 1..999"))
        h.append(_regla(mat, "edad_cty1_ausente", "matrimonios", "info", mat["edad_cty1"].isna()))
        h.append(_regla(mat, "anio_fuera_de_rango", "matrimonios", "advertencia",
                        ~mat["anio_matrimonio"].between(cfg.data.anio_min, cfg.data.anio_max),
                        f"fuera de {cfg.data.anio_min}-{cfg.data.anio_max}"))

    # --- marginación ---
    if marg.empty:
        h.append(Hallazgo("sin_datos", "marginacion", "error", 0, 0, "no se pudo cargar"))
    else:
        h.append(_regla(marg, "im_2020_ausente", "marginacion", "advertencia", marg["im_2020"].isna()))
        h.append(_regla(marg, "pob_tot_ausente", "marginacion", "advertencia", marg["pob_tot"].isna()))
        h.append(_regla(marg, "pob_tot_no_positiva", "marginacion", "error", marg["pob_tot"] <= 0))

    # --- consistencia entre tablas ---
    if not div.empty and not marg.empty:
        sin_marg = ~div["cve_mun"].isin(marg["cve_mun"])
        h.append(_regla(div, "municipio_sin_marginacion", "divorcios", "advertencia", sin_marg,
                        "municipio del divorcio sin fila en el índice de marginación"))

    # --- cobertura del panel ---
    if not div.empty:
        municipios = div.loc[div["anio_divorcio"].isin(ventana.anios), "cve_mun"].nunique()
        h.append(
            Hallazgo(
                "municipios_en_ventana",
                "panel",
                "info" if municipios >= 0.8 * cfg.data.n_municipios else "advertencia",
                int(municipios),
                cfg.data.n_municipios,
                "municipios con al menos un divorcio en la ventana",
            )
        )
    return h


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def imprimir_reporte(reporte: Reporte) -> None:
    print()
    print("=" * 118)
    print("REPORTE DE CALIDAD DE DATOS")
    print("=" * 118)
    for fila in reporte.ordenados():
        print(fila)
    print("-" * 118)
    print(
        f"Total: {len(reporte.hallazgos)} hallazgos | "
        f"errores={reporte.n_errores} | advertencias={reporte.n_advertencias} | "
        f"info={len(reporte.por_severidad('info'))}"
    )
    print("=" * 118)


def ejecutar(cfg: Config) -> tuple[Reporte, Ventana]:
    """Corre ingesta, limpieza, reglas y detección de ventana."""
    crudo = cargar_crudo(cfg)
    datos = limpiar_todo(crudo, cfg)
    ventana = detectar_ventana(datos.divorcios, cfg)
    reporte = datos.reporte
    reporte.extender(checks_calidad(datos, ventana, cfg))
    return reporte, ventana


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Valida la calidad de los datos crudos.")
    parser.add_argument("--config", type=Path, default=None, help="Ruta a config.yaml")
    parser.add_argument("--salida", type=Path, default=None, help="JSON de salida")
    parser.add_argument(
        "--no-fallar",
        action="store_true",
        help="No devolver código de error aunque haya hallazgos graves",
    )
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config)
    cfg.crear_directorios()

    reporte, ventana = ejecutar(cfg)
    imprimir_reporte(reporte)

    destino = args.salida or (cfg.reports_dir / "validation.json")
    destino.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config_huella": cfg.huella(),
        "ventana": ventana.to_dict(),
        **reporte.to_dict(),
    }
    destino.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Reporte escrito en %s", destino)

    if reporte.n_errores and cfg.validation.fallar_en_error and not args.no_fallar:
        log.error("Validación fallida: %d errores", reporte.n_errores)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
