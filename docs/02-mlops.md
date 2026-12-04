# Mapa de MLOps: etapa por etapa

Qué está implementado, dónde verificarlo y qué falta. Cada fila apunta a un archivo o comando
concreto del repositorio, no a una intención.

Leyenda: **Hecho** · **Parcial** · **Pendiente**

---

## 1. Definición del problema y criterio de éxito

| Aspecto | Estado | Dónde |
|---|---|---|
| Pregunta de negocio acotada (divorcios del próximo mes por municipio) | Hecho | README §1 |
| Criterio de éxito declarado contra baselines, no contra cero | Hecho | `train.py` (`mejora_mae_pct`) |
| Supuestos y limitaciones documentados | Hecho | `docs/01-datos-y-hallazgos.md` |

El criterio de aceptación es explícito: el modelo se compara contra cuatro baselines ingenuos y
la tabla de ablación se publica completa, incluso cuando el resultado no favorece al modelo.

## 2. Datos: adquisición, versionado y validación

| Aspecto | Estado | Dónde |
|---|---|---|
| Ingesta tolerante a codificaciones y nombres inconsistentes | Hecho | `readers.py`, `ingest.py` |
| Inventario con SHA-256 por archivo crudo | Hecho | `manifest.json` → `inventario` |
| Huella de cada salida intermedia | Hecho | `manifest.json` → `archivos_generados` |
| 25 reglas de calidad con severidad | Hecho | `validate.py` |
| Compuerta: código de salida ≠ 0 ante errores | Hecho | `divorcios-validate`, CI |
| Detección automática de años truncados, auditable | Hecho | `validate.detectar_ventana` |
| Reporte legible en consola y JSON | Hecho | `artifacts/reports/validation.json` |
| Versionado de datos con DVC o similar | Pendiente | Los datos crudos se versionan con git (2.5 MB) |

La validación es una compuerta real: `compose.yaml` ejecuta `divorcios-validate &&` antes de
construir, y el CI la corre como paso independiente.

## 3. Ingeniería de variables

| Aspecto | Estado | Dónde |
|---|---|---|
| Funciones deterministas sin estado global | Hecho | `features.py` |
| Disciplina anti-fuga: lags desplazados, objetivo a `t+1` | Hecho | `tests/test_features.py` |
| Rejilla completa y propagación de `NaN` en años truncados | Hecho | `features.py` |
| Calentamiento declarado en configuración | Hecho | `features.meses_calentamiento` |
| Metadatos del panel versionados con la salida | Hecho | `manifest.json` → `panel` |
| *Feature store* dedicado | Pendiente | Hoy el panel es un CSV en `artifacts/processed/` |

## 4. Experimentación y evaluación

| Aspecto | Estado | Dónde |
|---|---|---|
| Partición temporal (nunca aleatoria) | Hecho | `partir_holdout` |
| Validación con origen móvil y ventana expansiva | Hecho | `validacion_rodante`, `split.esquema: rolling` |
| Ablación de variantes y baselines | Hecho | `variantes_modelo` |
| Métricas múltiples (MAE, RMSE, sMAPE, sesgo, devianza) | Hecho | `metrics.py` |
| Desagregado por municipio y por mes | Hecho | `metrics_por_grupo` |
| Interpretabilidad (razones de incidencia) | Hecho | `coeficientes.csv` |
| Semilla fija y modelo determinista | Hecho | `project.semilla` |
| Seguimiento de experimentos con MLflow | Pendiente | Hoy se usa `metrics.json` por corrida |

## 5. Registro y versionado de modelos

| Aspecto | Estado | Dónde |
|---|---|---|
| Directorio por corrida con `run_id` | Hecho | `artifacts/models/<run_id>/` |
| Metadatos: huella de datos, de configuración y commit | Hecho | `metadata.json` |
| Versiones de Python, pandas y numpy registradas | Hecho | `metadata.json` → `entorno` |
| Persistencia explícita (`.npz` + JSON, sin pickles opacos) | Hecho | `models.guardar` |
| Puntero al modelo en producción | Hecho | `artifacts/models/latest.json` |
| Cada respuesta de la API declara qué `run_id` la atendió | Hecho | `/health`, `/pronostico` |
| Registro consultable con linaje (MLflow Model Registry) | Pendiente | Sustituiría a `latest.json` |

## 6. Empaquetado y despliegue

| Aspecto | Estado | Dónde |
|---|---|---|
| `Dockerfile` con usuario sin privilegios | Hecho | `Dockerfile` |
| Dependencias en capas separadas del código | Hecho | `Dockerfile` |
| `compose.yaml` con servicio de inferencia | Hecho | `compose.yaml` |
| Healthcheck del contenedor | Hecho | `Dockerfile`, `compose.yaml` |
| Perfil de compose para el pipeline de entrenamiento | Hecho | servicio `trainer` |
| Artefactos fuera de la imagen (volumen) | Hecho | `./artifacts:/app/artifacts` |
| API con documentación interactiva | Hecho | `/docs` (FastAPI automático) |
| Prueba de humo de los cuatro endpoints con un cliente real | Hecho | `httpx` contra `/health`, `/modelo`, `/pronostico`, `/predecir` |
| Reproducción por un tercero sin editar código | Hecho | README §5 |
| Despliegue en un proveedor cloud con URL pública | Pendiente | Requiere cuenta y credenciales |

**Pendiente de verificar:** el `docker build` no se pudo ejecutar porque el motor de Docker no
estaba en marcha en el equipo de desarrollo. El `Dockerfile` y el `compose.yaml` están escritos y
revisados, pero la imagen aún no se ha construido. La prueba de humo de la API sí se corrió, con
el entorno virtual del proyecto y el servicio levantado en local.

## 7. Monitoreo

| Aspecto | Estado | Dónde |
|---|---|---|
| Healthcheck de servicio | Hecho | `/health` |
| Exposición de metadatos y métricas del modelo | Hecho | `/modelo` |
| Verificación de consistencia features/modelo al servir | Hecho | `predict.py` valida columnas y offset |
| Detección de deriva en las features | Pendiente | Plan: PSI y KS por variable contra la distribución de entrenamiento, en `/deriva` |
| Monitoreo de desempeño en producción | Pendiente | Requiere el conteo real del mes siguiente y un job de reconciliación |
| Alertas | Pendiente | Se conectaría al cálculo de deriva |

Este es el bloque más incompleto y el de mayor peso en una solución real: hoy el sistema es
*reproducible y desplegable*, pero todavía no *observable*.

## 8. Reentrenamiento

| Aspecto | Estado | Dónde |
|---|---|---|
| Pipeline idempotente que se puede reejecutar completo | Hecho | `docker compose run --rm trainer` |
| Configuración externa sin tocar código | Hecho | `config/config.yaml` |
| Detección automática de datos nuevos truncados o incompletos | Hecho | `detectar_ventana` |
| Disparador automático (por fecha o por deriva) | Pendiente | Plan: cron o GitHub Actions programado ejecutando `trainer` |

## 9. Gobernanza y buenas prácticas

| Aspecto | Estado | Dónde |
|---|---|---|
| Sin datos personales: microdatos agregados y públicos | Hecho | Origen INEGI/CONAPO |
| Sin credenciales en el repositorio | Hecho | `.env.example` en lugar de `.env` |
| Historial de cambios con git | Hecho | `.git` del repositorio |
| Pruebas automatizadas | Hecho | 60 pruebas en `tests/` |
| Integración continua | Hecho | `.github/workflows/ci.yml` |
| Licencia declarada | Hecho | MIT |
| Artículo de Medium con enlace público | Pendiente | Material base en `docs/01-datos-y-hallazgos.md` |

---

## Resumen de cobertura

- **Hecho:** ingesta, validación, features, evaluación, registro, empaquetado, despliegue,
  pruebas, CI y trazabilidad.
- **Parcial:** versionado de datos (git en lugar de DVC), reentrenamiento (manual, no
  programado).
- **Pendiente:** monitoreo de deriva, registro con MLflow, despliegue público y artículo.

Las tres etapas pendientes son las que separan un prototipo reproducible de un sistema operado, y
son también las que la rúbrica pide mostrar con evidencias. Su implementación es el siguiente
hito del proyecto.
