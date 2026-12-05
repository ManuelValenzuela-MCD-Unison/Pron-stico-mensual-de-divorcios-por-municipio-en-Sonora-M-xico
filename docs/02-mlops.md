# Mapa de MLOps: etapa por etapa

Qué está implementado, dónde verificarlo y qué falta. Cada fila apunta a un archivo o comando
concreto del repositorio, no a una intención.

> **Audiencia: interna del repositorio.** Es documentación técnica, no material de publicación. Para
> el texto divulgativo, ver [`03-articulo-medium.md`](03-articulo-medium.md).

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
| Seguimiento de experimentos con MLflow | Hecho (opcional) | `divorcios-train --mlflow`, `tracking.py` |

MLflow es opcional a propósito: el proyecto ya tiene su propio registro en
`artifacts/models/<run_id>/metadata.json`, que no necesita dependencias extra. Quien quiera
comparar corridas en una interfaz activa el extra `[mlflow]`; el almacén es SQLite local
(`artifacts/mlflow.db`), así que no hace falta levantar un servidor. Se registran 13 parámetros,
17 métricas, las etiquetas de trazabilidad (commit, huella de configuración, hash del panel) y los
artefactos del modelo. Si MLflow falla, el entrenamiento continúa: el modelo ya está guardado.

## 5. Registro y versionado de modelos

| Aspecto | Estado | Dónde |
|---|---|---|
| Directorio por corrida con `run_id` | Hecho | `artifacts/models/<run_id>/` |
| Metadatos: huella de datos, de configuración y commit | Hecho | `metadata.json` |
| Versiones de Python, pandas y numpy registradas | Hecho | `metadata.json` → `entorno` |
| Persistencia explícita (`.npz` + JSON, sin pickles opacos) | Hecho | `models.guardar` |
| Puntero al modelo en producción | Hecho | `artifacts/models/latest.json` |
| Cada respuesta de la API declara qué `run_id` la atendió | Hecho | `/health`, `/pronostico` |
| El commit llega al contenedor como argumento de build | Hecho | `ARG GIT_COMMIT` en el `Dockerfile`; `metadata.json` → `git.fuente` |
| Registro consultable con linaje (MLflow) | Hecho (opcional) | `tracking.py`, `artifacts/mlflow.db` |

## 6. Empaquetado y despliegue

| Aspecto | Estado | Dónde |
|---|---|---|
| `Dockerfile` con usuario sin privilegios | Hecho | `Dockerfile` |
| Dependencias en capas separadas del código | Hecho | `Dockerfile` |
| **Dependencias fijadas por lock** (todo el árbol, no solo las directas) | Hecho | `uv.lock`, `requirements.lock.txt` |
| `compose.yaml` con servicio de inferencia | Hecho | `compose.yaml` |
| Healthcheck del contenedor | Hecho | `Dockerfile`, `compose.yaml` |
| Perfil de compose para el pipeline de entrenamiento | Hecho | servicio `trainer` |
| Artefactos fuera de la imagen (volumen) | Hecho | `./artifacts:/app/artifacts` |
| API con documentación interactiva | Hecho | `/docs` (FastAPI automático) |
| Prueba de humo de los cuatro endpoints con un cliente real | Hecho | `httpx` contra `/health`, `/modelo`, `/pronostico`, `/predecir` |
| Reproducción por un tercero sin editar código | Hecho | README §5 |
| Imagen construida y pipeline contenedizado ejecutado | Hecho | `docker compose run --rm trainer` (exit 0) |
| Servicio desplegado respondiendo en el contenedor | Hecho | `docker compose up -d api` → `healthy`, `/health` y `/deriva` OK |
| Despliegue en un proveedor cloud con URL pública | Pendiente | Requiere cuenta y credenciales |

**Verificado el 2026-12-04.** La imagen se construyó (`divorcios-sonora:local`), el pipeline completo
corrió dentro del contenedor con salida 0, y el servicio quedó en estado `healthy` atendiendo
`/health`, `/deriva` y `/pronostico`. El contenedor reportó el mismo modelo (`run_id`
`20261204T185432-c5a9751c`) y las mismas cifras que la ejecución local.

### Dos hallazgos de reproducibilidad que salieron de contenerizar

**1. Los bytes no eran iguales entre Windows y Linux.** El panel generado en el host y el generado
en el contenedor diferían en el SHA-256, aunque el contenido numérico era idéntico salvo una
columna: `mes_sin`, con una diferencia máxima de **1.1e-16** (un bit en el último lugar, porque
`sin` de MSVC y de glibc no coinciden). Eso cambiaba los bytes del CSV y, con ellos, el `run_id`.

Se corrigió de dos formas: las features de calendario se redondean a 12 decimales y la escritura
del panel fija `lineterminator="\n"` y `float_format="%.12f"`. Tras el arreglo, el SHA-256 del panel
es **idéntico en ambas plataformas** (`c5a9751c…`), lo que hace el `run_id` comparable entre
entornos.

**2. Una dependencia transitiva rompió la API solo dentro del contenedor.** Con FastAPI 0.165.1 el
contenedor instaló `opentelemetry-api` 1.46.0, que convirtió en argumentos de solo-nombre los
parámetros de `get_logger`. FastAPI todavía lo llamaba con la firma anterior, así que **toda
petición devolvía 500** — mientras en el entorno local funcionaba, porque allí se había resuelto
`opentelemetry-api` 1.45.3.

La API no usa OpenTelemetry, así que la telemetría nativa se desactiva explícitamente
(`telemetry={"tracing": False, "metrics": False, "logs": False}`) y la versión de FastAPI se acota a
la verificada. La lección es más general: **fijar solo las dependencias directas no basta**; un
`lock` de todo el árbol habría evitado el incidente. Queda como siguiente paso.

## 7. Monitoreo

| Aspecto | Estado | Dónde |
|---|---|---|
| Healthcheck de servicio | Hecho | `/health` |
| Exposición de metadatos y métricas del modelo | Hecho | `/modelo` |
| Verificación de consistencia features/modelo al servir | Hecho | `inference.predecir_dataframe` |
| Perfil de distribución de referencia guardado al entrenar | Hecho | `deriva_referencia.json` en cada `run_id` |
| Detección de deriva en las variables de entrada | Hecho | `divorcios-drift`, `GET /deriva` |
| Detección de deriva en las predicciones | Hecho | bloque `prediccion` del reporte |
| Compuerta automática por código de salida | Hecho | `divorcios-drift` sale con 1 si hay deriva significativa |
| Monitoreo de desempeño en producción | Hecho | `divorcios-performance`, `GET /desempeno`, `artifacts/predictions/` |
| Alertas | Pendiente | Se conectaría al veredicto de los reportes |

### Cómo funciona

Al entrenar, el pipeline guarda junto al modelo un **perfil de referencia**: los cortes por
cuantiles de cada variable, la proporción de filas en cada intervalo y una submuestra de hasta 200
valores. En cada revisión, `divorcios-drift` compara los meses recientes contra ese perfil y
calcula dos estadísticos:

- **PSI** (*Population Stability Index*), que mide **magnitud** del cambio. Umbrales de uso común:
  < 0.10 estable, 0.10-0.25 atención, > 0.25 alerta.
- **KS** de dos muestras, que mide **significancia** y se reporta como contexto.

**El veredicto se basa en el PSI, no en el p-valor de KS.** Con 2,520 filas de referencia, KS
declara significativa cualquier diferencia trivial; para decidir si hay que reentrenar importa
cuánto se movió la distribución, no si el movimiento es detectable. KS solo decide cuando no se
puede construir PSI, que es el caso de las variables constantes en la referencia.

**Se excluyen cuatro variables** del monitoreo porque son deterministas y no observaciones: `t`
(índice temporal), `mes_sin` y `mes_cos` (dependen de qué meses cubre la ventana) y `covid`
(bandera de calendario). Incluirlas haría saltar la alerta todos los meses y volvería inútil el
monitoreo. La decisión está documentada y probada en `tests/test_drift.py`.

### Resultado en este proyecto

Con la ventana octubre-diciembre de 2024 como periodo reciente:

```
variable     PSI      KS   p-valor  cambio %  severidad
y_roll12   0.0283  0.0676   0.7152     +24.2  estable
mat_roll3  0.0363  0.0700   0.6735      -6.2  estable
...        16 variables monitoreadas, todas estables
Veredicto: SIN_DERIVA
```

La lectura es informativa: el nivel de divorcios subió 24 % respecto del entrenamiento, pero sigue
dentro de la variación histórica. No hay evidencia de cambio de régimen, así que no se justifica
reentrenar por deriva.

### Monitoreo del desempeño

La deriva responde "¿cambiaron las entradas?". El desempeño responde "¿el modelo sigue acertando?".
Para poder medirlo hacía falta algo que el pipeline no tenía: **memoria de sus pronósticos**. Antes
`divorcios-predict` escribía un CSV que se sobrescribía, así que no había forma de comparar una
predicción vieja con el conteo real del mes pronosticado.

Ahora cada pronóstico se guarda en `artifacts/predictions/pronostico_<periodo>_<run_id>.csv` —un
archivo por periodo y corrida, nunca se sobrescribe— y `divorcios-performance` los cruza con el
conteo del panel.

El MAE observado se compara contra el **MAE de referencia** del propio modelo: el que obtuvo en su
conjunto de prueba al entrenar. Hasta +20 % se considera normal, porque el mes conciliado no es el
de prueba; entre +20 % y +50 % pide atención; más de +50 % se marca como degradado y la CLI sale
con código 1.

Resultado real con el modelo en producción:

```
periodo   run_id                        n      MAE      ref   desvío %    sesgo  severidad
2024-12   20261204T192018-c5a9751c     72    1.766    2.150      -17.8   -0.182  en_linea
Veredicto: DESEMPENO_EN_LINEA
```

Es un pronóstico de diciembre de 2024 —mes que el modelo no vio al entrenar— conciliado contra el
conteo publicado, con el error **17.8 % por debajo** del de su conjunto de prueba. Enero de 2025
queda como `sin_actuals` porque el conteo aún no existe; ese veredicto no es un fallo, es la
ausencia esperada del dato.

Para reconstruir un pronóstico pasado y auditarlo: `divorcios-predict --periodo 2024-12`. Así se
puede poblar el registro histórico y evaluar el modelo en cualquier mes ya observado.

## 8. Reentrenamiento

| Aspecto | Estado | Dónde |
|---|---|---|
| Pipeline idempotente que se puede reejecutar completo | Hecho | `docker compose run --rm trainer` |
| Configuración externa sin tocar código | Hecho | `config/config.yaml` |
| Detección automática de datos nuevos truncados o incompletos | Hecho | `detectar_ventana` |
| Disparador automático (por fecha o por cambio de datos) | Hecho y **verificado** | `.github/workflows/monitoreo.yml`: cron mensual, `workflow_dispatch` y `push` que toque `data/**`. Ejecutado en GitHub Actions el 2026-12-05 por `workflow_dispatch`: los 10 pasos en verde, incluidas las compuertas de deriva y desempeño |
| Descarga automatizada desde el portal | **No se implementa, a propósito** | El origen de los datos puede cambiar, así que acoplar la automatización a un portal concreto la volvería frágil. El disparo es por **contenido** (`data/**`), no por fuente |

## 9. Gobernanza y buenas prácticas

| Aspecto | Estado | Dónde |
|---|---|---|
| Sin datos personales: registros agregados y públicos | Hecho | Origen: datos abiertos del Estado de Sonora y CONAPO |
| Sin credenciales en el repositorio | Hecho | `.env.example` en lugar de `.env` |
| Historial de cambios con git | Hecho | `.git` del repositorio |
| Pruebas automatizadas | Hecho | 105 pruebas en `tests/` |
| Integración continua | Hecho | `.github/workflows/ci.yml` |
| Licencia declarada | Hecho | MIT |
| Artículo de Medium con enlace público | Pendiente | Material base en `docs/01-datos-y-hallazgos.md` |

---

## Resumen de cobertura

- **Hecho:** ingesta, validación, features, evaluación, registro (propio y opcionalmente MLflow),
  empaquetado con dependencias fijadas, despliegue, monitoreo de deriva, monitoreo del desempeño,
  pruebas, CI y trazabilidad de punta a punta, incluido el contenedor.
- **Parcial:** versionado de datos (git en lugar de DVC) y alertas (los veredictos quedan en los
  reportes, sin notificación).
- **Pendiente:** despliegue público y artículo.

La automatización quedó **verificada en ejecución**, no solo configurada: el flujo `CI` corre en
cada push (job de calidad con el pipeline completo y job de imagen con el contenedor) y el flujo
`Monitoreo` se ejecutó por `workflow_dispatch` con los 10 pasos en verde. Ambos están activos en
GitHub Actions.

Con esto el ciclo de MLOps queda cerrado: el sistema no solo entrena y sirve, también vigila sus
entradas **y** sus salidas, y deja registro de ambas cosas.
