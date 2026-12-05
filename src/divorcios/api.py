"""Servicio de inferencia (FastAPI).

Se construye con una *factory* para que importar este módulo no requiera
FastAPI instalado: solo el servidor lo necesita.

    uvicorn divorcios.api:crear_app --factory --host 0.0.0.0 --port 8000

El modelo y el pronóstico se cargan una vez al arrancar. Cada respuesta
incluye la huella del modelo servido, para poder auditar qué versión
atendió cada petición.
"""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from divorcios.config import load_config
from divorcios.logs import get_logger, setup_logging
from divorcios.predict import cargar_modelo, pronosticar_siguiente_mes

log = get_logger(__name__)


def crear_app():
    """Construye la aplicación FastAPI. Requiere el extra ``api``."""
    try:
        from fastapi import Body, FastAPI, HTTPException, Query
    except ImportError as exc:  # pragma: no cover - depende del entorno
        raise RuntimeError(
            "La API requiere FastAPI. Instálala con: pip install -e '.[api]'"
        ) from exc

    setup_logging()
    cfg = load_config(os.environ.get("DIVORCIOS_CONFIG"))
    estado: dict = {"cargado": None}

    @asynccontextmanager
    async def lifespan(_app):
        log.info("Cargando modelo y pronóstico inicial...")
        estado["modelo"], estado["meta"] = cargar_modelo(cfg)
        estado["pronostico"] = pronosticar_siguiente_mes(cfg, estado["modelo"], estado["meta"])
        # El monitoreo de deriva no debe impedir que el servicio arranque: si
        # falta el perfil de referencia se reporta 503 en /deriva.
        try:
            from divorcios.drift import ejecutar as ejecutar_deriva

            estado["deriva"] = ejecutar_deriva(cfg, meses=3, periodo=None)
        except Exception as exc:  # noqa: BLE001 - se degrada de forma explícita
            log.warning("Sin monitoreo de deriva disponible: %s", exc)
            estado["deriva"] = None
        estado["cargado"] = datetime.now(UTC).isoformat()
        log.info("API lista con %d municipios", len(estado["pronostico"]))
        yield
        estado.clear()

    app = FastAPI(
        title="Divorcios Sonora — API de pronóstico",
        description=(
            "Pronóstico mensual de divorcios por municipio en Sonora. "
            "Proyecto final de Ciencia de Datos y sus Metodologías."
        ),
        version="0.1.0",
        lifespan=lifespan,
        # Telemetría nativa desactivada a propósito. El proyecto no usa
        # OpenTelemetry, y en FastAPI 0.165 la ruta de telemetría llama a
        # `opentelemetry._logs.get_logger` con la firma vieja: con
        # opentelemetry-api >= 1.46 (que hizo `version` y `schema_url` de
        # solo-nombre) toda petición falla con un 500. Se declara apagada
        # en lugar de depender de la versión transitiva que resuelva pip.
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )

    def _cabecera() -> dict:
        meta = estado.get("meta", {})
        return {
            "run_id": meta.get("run_id"),
            "modelo": meta.get("modelo", {}).get("tipo"),
            "config_huella": meta.get("config_huella"),
            "entrenado": meta.get("creado"),
        }

    @app.get("/health", tags=["diagnóstico"])
    def health() -> dict:
        """Estado del servicio y del modelo cargado."""
        if "modelo" not in estado:
            raise HTTPException(status_code=503, detail="Modelo no cargado")
        return {"status": "ok", "cargado": estado["cargado"], **_cabecera()}

    @app.get("/deriva", tags=["monitoreo"])
    def deriva() -> dict:
        """Deriva de los últimos meses contra la distribución de entrenamiento.

        `veredicto` resume la situación: `sin_deriva`, `deriva_moderada` (revisar)
        o `deriva_significativa` (conviene reentrenar).
        """
        reporte = estado.get("deriva")
        if reporte is None:
            raise HTTPException(
                status_code=503,
                detail="Sin perfil de referencia: reentrena para habilitar el monitoreo.",
            )
        return {**reporte, **_cabecera()}

    @app.get("/desempeno", tags=["monitoreo"])
    def desempeno() -> dict:
        """Desempeño observado de los pronósticos ya conciliados con el conteo real.

        A diferencia de `/deriva`, que vigila las entradas, aquí se mide si el
        modelo sigue acertando. Si todavía no hay conteo real del mes
        pronosticado, el veredicto es `sin_actuals` y eso no es un error.
        """
        try:
            from divorcios.performance import conciliar

            reporte = conciliar(cfg)
        except (FileNotFoundError, KeyError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {**reporte, **_cabecera()}

    @app.get("/modelo", tags=["diagnóstico"])
    def modelo_info() -> dict:
        """Métricas y metadatos del modelo en producción."""
        meta = estado.get("meta", {})
        return {
            "run_id": meta.get("run_id"),
            "tipo": meta.get("modelo", {}).get("tipo"),
            "features": meta.get("modelo", {}).get("features"),
            "hiperparametros": meta.get("modelo", {}).get("hiperparametros"),
            "entrenado": meta.get("creado"),
            "config_huella": meta.get("config_huella"),
            "git": meta.get("git"),
            "particion": meta.get("particion"),
            "metricas_test": meta.get("metricas", {}).get("test"),
        }

    @app.get("/pronostico", tags=["pronóstico"])
    def pronostico(
        limite: int = Query(72, ge=1, le=200, description="Número de municipios a devolver"),
    ) -> dict:
        """Pronóstico del siguiente mes, ordenado de mayor a menor."""
        df = estado.get("pronostico")
        if df is None:
            raise HTTPException(status_code=503, detail="Pronóstico no disponible")
        filas = df.head(limite).to_dict(orient="records")
        return {
            "periodo": str(df["periodo_pronostico"].iloc[0]),
            "total_estatal": round(float(df["pronostico"].sum()), 2),
            "municipios": filas,
            **_cabecera(),
        }

    @app.get("/pronostico/{cve_mun}", tags=["pronóstico"])
    def pronostico_municipio(cve_mun: int) -> dict:
        """Pronóstico de un municipio por clave (p. ej. 26030)."""
        df = estado.get("pronostico")
        if df is None:
            raise HTTPException(status_code=503, detail="Pronóstico no disponible")
        fila = df.loc[df["cve_mun"] == cve_mun]
        if fila.empty:
            raise HTTPException(
                status_code=404,
                detail=f"Sin pronóstico para cve_mun={cve_mun}. Rango esperado: 26001-26072.",
            )
        return {**fila.iloc[0].to_dict(), **_cabecera()}

    @app.post("/predecir", tags=["pronóstico"])
    def predecir(caracteristicas: dict = Body(...)) -> dict:
        """Predicción puntual a partir de un vector de features.

        Útil para escenarios *what-if*: se envía exactamente el mismo
        conjunto de variables con el que se entrenó el modelo.
        """
        meta = estado.get("meta")
        modelo = estado.get("modelo")
        if modelo is None or meta is None:
            raise HTTPException(status_code=503, detail="Modelo no cargado")

        features: list[str] = meta["modelo"]["features"]
        faltantes = [f for f in features if f not in caracteristicas]
        if faltantes:
            raise HTTPException(
                status_code=422,
                detail=f"Faltan features: {faltantes}",
            )

        efectos_fijos = bool(meta.get("modelo", {}).get("efectos_fijos", False))
        grupos = None
        if efectos_fijos:
            if "cve_mun" not in caracteristicas:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "Este modelo usa efectos fijos por municipio: incluye 'cve_mun' "
                        "(por ejemplo 26030)."
                    ),
                )
            grupos = [int(caracteristicas["cve_mun"])]

        import numpy as np

        col_offset = meta.get("modelo", {}).get("offset")
        offset = None
        if col_offset:
            if col_offset not in caracteristicas:
                raise HTTPException(
                    status_code=422,
                    detail=f"Este modelo usa '{col_offset}' como offset: inclúyelo en el cuerpo.",
                )
            offset = np.log(np.array([max(float(caracteristicas[col_offset]), 0.5)]))

        vector = np.array([[float(caracteristicas[f]) for f in features]], dtype=float)
        try:
            valor = float(modelo.predict(vector, grupos, offset)[0])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "pronostico": round(max(valor, 0.0), 2),
            "features_usadas": features,
            **_cabecera(),
        }

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Levanta la API de pronóstico.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)

    setup_logging()
    if args.config:
        os.environ["DIVORCIOS_CONFIG"] = str(Path(args.config).resolve())
    cfg = load_config(args.config)

    try:
        import uvicorn
    except ImportError:
        log.error("Falta uvicorn. Instala con: pip install -e '.[api]'")
        return 1

    host = args.host or cfg.api.host
    port = args.port or cfg.api.port
    log.info("Sirviendo en http://%s:%d", host, port)
    uvicorn.run("divorcios.api:crear_app", factory=True, host=host, port=port)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
