# Pronóstico mensual de divorcios por municipio en Sonora

Pipeline reproducible de ciencia de datos, de la ingesta al servicio de inferencia, con las
etapas de MLOps explícitas: datos versionados por huella, validación como compuerta, registro
de modelos, evaluación contra baselines, API contenerizada y pruebas automatizadas.

**Pregunta del proyecto:** ¿cuántos divorcios habrá el próximo mes en cada uno de los 72
municipios de Sonora?

> **Estado:** proyecto completo. Ciclo verificado de extremo a extremo (`validate → build → train →
> predict → drift → performance`), con registro opcional en MLflow, imagen Docker construida, pipeline
> contenedizado ejecutado, servicio desplegado respondiendo en el contenedor y **artículo publicado en
> Medium**.

---

## 1. El hallazgo que definió el proyecto

La idea inicial era entrenar un modelo que usara los registros de matrimonios y los índices de
marginación para predecir divorcios. Al auditar los 21 archivos aparecieron tres problemas que
obligaron a reformular el planteamiento. Están documentados con cifras en
[`docs/01-datos-y-hallazgos.md`](docs/01-datos-y-hallazgos.md) y resumidos aquí:

| Hallazgo | Evidencia | Consecuencia |
|---|---|---|
| **Cinco archivos de divorcios llegan incompletos** | 2015-2019 suman 498 registros (1.9 % de la década); 2024 tiene 6,786 | El panel real es 2020-2024, no 2015-2024 |
| **El desfase matrimonio → divorcio es de ~16 años** | Duración mediana 15.9 años; solo 1.1 % de los divorcios de 2024 es de matrimonios de 2023 | No se puede predecir un divorcio a partir del matrimonio del mismo año |
| **La marginación no tiene señal en Sonora** | 50 de 72 municipios son de marginación "Muy bajo"; R² marginal de +0.0016 | Se conserva como covariable de control, no como explicación central |
| **El volumen es el que manda** | `divorcios ~ matrimonios`: r = 0.975 | Un modelo sin control por municipio solo aprende su tamaño |

**No sabemos por qué esos cinco archivos llegaron incompletos.** Pudo ser un export parcial del
portal, un filtro aplicado en la consulta o una descarga interrumpida; los archivos no traen
metadatos que lo expliquen. Lo que sí se puede verificar es el patrón, y el pipeline lo detecta y
lo hace explícito en lugar de entrenar con datos que parecen ceros. **Esa es justamente la puerta
que deja abierta el proyecto:** quien tenga o consiga los registros completos puede reproducirlo
sin tocar código, y la comparación que aquí no se pudo hacer queda disponible. Los pasos están en
**§7, "Reproducir con datos más limpios"**.

El proyecto se reformuló como **pronóstico de panel**: se predice la serie mensual de cada
municipio con su propia historia, estacionalidad y covariables estructurales.

## 2. Los datos

| Archivo | Contenido | Registros |
|---|---|---|
| `Matrimonios 2015-2024.csv` | 10 archivos anuales, municipio, edad y sexo de ambos cónyuges, fecha | 141,513 |
| `Divorcios 2015-2024.csv` | 10 archivos anuales, municipio, edades, sexo, fecha de matrimonio y de divorcio | 26,835 |
| `marginacion_2020.csv` | Índice de marginación municipal 2020 (CONAPO), 18 variables | 72 |
| `Indice-de-Marginacion-municipal-1990-2015(Conapo).xlsx` | Serie 1990-2015, 6 cortes | 14,646 (nacional) |

Fuente: registros de matrimonios y divorcios del **portal de datos abiertos del Gobierno del Estado
de Sonora**, e índices de marginación del CONAPO. No contienen datos personales identificables.

Los archivos **no son homogéneos** y el pipeline lo resuelve explícitamente:

- Tres codificaciones distintas: UTF-8 con BOM (2015-2022), UTF-8 sin BOM y cp1252 (2023-2024).
- Nombres de columna que cambian: `año_registro` vs `anio_registro`, `dia_matrimonio` vs
  `dia-matrimonio`.
- Los CSV solo traen el número de municipio (1-72); la clave completa se construye como
  `26000 + municipio`.
- La marginación de 2015 viene en escala estandarizada y la de 2020 en escala 0-100, así que el
  cambio se calcula sobre puntajes z y sobre el grado ordinal.

## 3. Arquitectura del pipeline

```
data/ (crudo, inmutable)
   │
   ├─ ingest.py      clasifica, lee y apila; inventario con SHA-256 por archivo
   ├─ validate.py    reglas de calidad + detección de años truncados  ──► artifacts/reports/validation.json
   ├─ clean.py       tipado, claves, fechas derivadas, rangos
   ├─ features.py    panel municipio × mes, lags, medias móviles, offset temporal
   │                                                                  ──► artifacts/processed/*.csv
   ├─ train.py       ablación de variantes, métricas, registro del modelo
   │                                                                  ──► artifacts/models/<run_id>/
   ├─ predict.py     pronóstico del siguiente mes                     ──► artifacts/reports/pronostico_*.csv
   └─ api.py         servicio FastAPI con /health, /modelo, /pronostico, /predecir
```

### Ingeniería de variables

Rejilla completa de **72 municipios × 120 meses** (2015-01 a 2024-12). Sobre ella:

- **Objetivo:** conteos de divorcios en `t + 1`.
- **Series truncadas:** los años excluidos se marcan como `NaN`, de modo que sus lags se
  propagan como nulos en vez de contaminar el entrenamiento.
- **Lags y medias móviles** de divorcios y matrimonios, desplazados un mes (nunca usan `t`).
- **Calendario** (seno y coseno del mes) y **tendencia** lineal en meses.
- **Estructura:** `log` de la población, índice de marginación 2020, grado ordinal, cambio
  2015→2020 y bandera COVID.
- **Calentamiento declarado:** los primeros 12 meses de la ventana no entran al modelo.

Resultado: 3,384 filas de modelado sobre 8,640 celdas del panel.

## 4. El modelo

`PoissonGLM`: regresión de Poisson con enlace log, ajustada por IRLS con penalización ridge y
retroceso de paso, implementada **solo con NumPy**. Se eligió por tres razones: los conteos
piden una verosimilitud de Poisson, los coeficientes se leen como razones de incidencia y no
añade dependencias frágiles al contenedor.

Se ajustan **dos variantes** en cada corrida (ablación):

| Variante | Especificación | Para qué sirve |
|---|---|---|
| `poisson_glm` | Sin efectos fijos; incluye población y marginación | Es el escenario donde la marginación es estimable |
| `poisson_glm_ef` | Intercepto por municipio; excluye variables constantes en el tiempo | Es la que se sirve: mejor pronóstico |

### Resultados (prueba: enero a diciembre de 2024, 864 observaciones)

| Método | MAE | RMSE | sMAPE | Sesgo | Devianza Poisson |
|---|---|---|---|---|---|
| Media móvil 6 meses | **2.010** | 6.353 | 85.3 | −0.41 | 2.330 |
| Media móvil 3 meses | 2.113 | 6.870 | 72.0 | −0.35 | 4.102 |
| **`poisson_glm_ef` (servido)** | 2.150 | 7.511 | 117.5 | −0.51 | **1.420** |
| Ingenuo (último mes) | 2.580 | 8.751 | 59.9 | −0.23 | 8.448 |
| `poisson_glm` (sin efectos fijos) | 2.726 | 9.059 | 118.0 | −0.93 | 2.234 |
| Ingenuo estacional (mismo mes del año previo) | 2.766 | 7.427 | 63.8 | −0.53 | 7.878 |

**Lectura honesta.** El modelo tiene la **mejor devianza de Poisson por un margen amplio**
(1.42 frente a 2.33 de la mejor media móvil), que es la pérdida correcta para conteos, pero su
MAE es 7 % peor que el de la media móvil de 6 meses. La razón es que el MAE está dominado por
Hermosillo y dos o tres municipios grandes, donde una media móvil sigue el nivel muy bien; el
modelo reparte el error de forma más equilibrada entre municipios. La conclusión no es "el
modelo gana", sino "el modelo es mejor en la métrica apropiada y peor en la que más pesa el
municipio más grande". Decidir cuál importa es una decisión de negocio, y queda documentada.

**La tabla se entrega completa, sin recortes ni elección de la métrica que favorece al modelo.**
Un matiz importante para no confundir dos cosas: la brecha en MAE tiene una explicación
metodológica —el MAE es muy sensible a los municipios grandes— y **no** se explica por la calidad
de los datos. Lo que sí limita la evidencia es la ventana disponible: cinco años, de una década
que llegó incompleta. Con más historia la comparación sería más informativa, y el proyecto está
listo para repetirla en cuanto existan datos más limpios (§7). No se afirma que el resultado vaya
a cambiar; se afirma que la pregunta sigue abierta y que hay un camino reproducible para
responderla.

## 5. Uso

### Con Docker (recomendado)

```bash
docker compose run --rm trainer    # valida, construye, entrena y pronostica
docker compose up -d api           # levanta el servicio en http://localhost:8000
```

El pipeline deja todo en `./artifacts`, que está montado como volumen.

### En local

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[all]"

divorcios-validate    # compuerta de calidad (código de salida ≠ 0 si hay errores)
divorcios-build       # ingesta -> limpieza -> features
divorcios-train       # ablación, métricas y registro
divorcios-predict     # pronóstico del siguiente mes
divorcios-drift       # monitoreo de deriva contra el entrenamiento
divorcios-performance # monitoreo del desempeño contra el conteo real
divorcios-serve       # API en http://localhost:8000/docs
```

**Registro opcional en MLflow.** El proyecto ya guarda su propio registro en
`artifacts/models/<run_id>/metadata.json` y funciona sin dependencias extra. Si quieres comparar
corridas en la interfaz de MLflow:

```bash
pip install -e ".[mlflow]"
divorcios-train --mlflow                 # o tracking.mlflow: true en la configuración
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db
```

Se usa SQLite porque MLflow 3 ya no admite el almacén de archivos. Si MLflow falla, el
entrenamiento continúa y solo se registra un aviso: el modelo ya está guardado.

> Si `pip` se queda sin salida y no termina, `uv` resuelve lo mismo en segundos:
>
> ```bash
> uv venv .venv && uv pip install --python .venv/Scripts/python.exe -e ".[all]"
> ```

Sin instalar el paquete: `PYTHONPATH=src python -m divorcios.dataset` (y análogos).

### API

```bash
curl http://localhost:8000/health
curl "http://localhost:8000/pronostico?limite=5"
curl http://localhost:8000/pronostico/26030
curl http://localhost:8000/deriva
```

`POST /predecir` recibe el vector completo de features, así que conviene construirlo desde el
panel en lugar de escribirlo a mano:

```python
import httpx, pandas as pd

panel = pd.read_csv("artifacts/processed/panel_completo.csv")
info = httpx.get("http://localhost:8000/modelo").json()
fila = panel[panel.cve_mun == 26030].dropna(subset=info["features"]).sort_values("periodo").tail(1)
cuerpo = {f: float(fila[f].iloc[0]) for f in info["features"]}
cuerpo["cve_mun"] = 26030

print(httpx.post("http://localhost:8000/predecir", json=cuerpo).json())
```

La documentación interactiva está en `/docs`.

## 6. Configuración

Todo se controla desde [`config/config.yaml`](config/config.yaml); no hay valores mágicos en el
código. Aspectos relevantes:

- `data.ventana`: reglas de detección de años truncados (`min_cobertura_relativa`,
  `min_municipios_relativa`) y exclusión manual opcional.
- `features`: horizonte, lags, ventanas móviles, meses de calentamiento, bandera COVID.
- `split`: esquema (`holdout` o `rolling`) y meses de prueba.
- `model.variante`: cuál de las dos variantes se registra y se sirve.

Variables de entorno: `DIVORCIOS_CONFIG`, `DIVORCIOS_RAW_DIR`, `DIVORCIOS_ARTIFACTS_DIR`,
`DIVORCIOS_LOG_LEVEL`.

## 7. MLOps: qué se implementó y dónde verlo

| Etapa | Implementación | Evidencia en el repositorio |
|---|---|---|
| **Versionado de datos** | Inventario con SHA-256 de cada archivo crudo y de cada salida | `artifacts/processed/manifest.json` |
| **Validación de datos** | 25 reglas de calidad; el comando devuelve código ≠ 0 si hay errores | `divorcios-validate`, `artifacts/reports/validation.json` |
| **Ingeniería de variables** | Funciones puras y deterministas, sin fuga temporal | `src/divorcios/features.py`, `tests/test_features.py` |
| **Experimentación** | Ablación de variantes + 4 baselines + validación con origen móvil | `artifacts/reports/metrics.json` y `metrics.md` |
| **Registro de modelos** | `run_id` con huella de datos, huella de configuración, commit y versiones | `artifacts/models/<run_id>/metadata.json` |
| **Registro de experimentos** | MLflow opcional con almacén SQLite local: parámetros, métricas y artefactos consultables | `divorcios-train --mlflow`, `artifacts/mlflow.db` |
| **Trazabilidad** | Puntero `latest.json`; cada respuesta de la API declara qué `run_id` atendió; el commit viaja como argumento de build al contenedor | `artifacts/models/latest.json`, `/health` |
| **Empaquetado** | Imagen única, usuario sin privilegios, healthcheck y **dependencias fijadas por `lock`** | `Dockerfile`, `compose.yaml`, `requirements.lock.txt` |
| **Despliegue** | Servicio FastAPI con volumen de artefactos | `docker compose up -d api` |
| **Monitoreo de deriva** | PSI y KS por variable contra el perfil de entrenamiento; gate por código de salida | `divorcios-drift`, `GET /deriva`, `artifacts/reports/drift.json` |
| **Monitoreo del desempeño** | Cada pronóstico se guarda y se contrasta con el conteo real; el MAE observado se compara con el de entrenamiento | `divorcios-performance`, `GET /desempeno`, `artifacts/predictions/` |
| **Pruebas** | 105 pruebas unitarias (stdlib `unittest`, compatibles con pytest) | `tests/` |
| **CI** | Estilo, pruebas, validación, dataset, entrenamiento, pronóstico, deriva, desempeño y build de imagen | `.github/workflows/ci.yml` |
| **Automatización periódica** | Cron mensual, botón manual y disparo al cambiar `data/**`; ejecutado en GitHub Actions | `.github/workflows/monitoreo.yml` |

Detalle etapa por etapa, con lo que falta, en [`docs/02-mlops.md`](docs/02-mlops.md).

**Las evidencias están versionadas.** `artifacts/` es salida del pipeline y está ignorado por git, así
que una instantánea de los reportes de una corrida real vive en
[`docs/evidencias/`](docs/evidencias/): validación de datos, ablación y métricas, deriva, desempeño y
el pronóstico en producción. Se pueden revisar sin ejecutar nada, y `make evidencias` las regenera.

**Textos del proyecto.** [`docs/01-datos-y-hallazgos.md`](docs/01-datos-y-hallazgos.md) y
[`docs/02-mlops.md`](docs/02-mlops.md) son documentación interna y citan módulos y comandos. El texto
divulgativo es [`docs/03-articulo-medium.md`](docs/03-articulo-medium.md): está escrito para un lector
que no tiene el repositorio delante, sin rutas ni comandos. Las notas para publicarlo están en
[`docs/04-notas-de-publicacion.md`](docs/04-notas-de-publicacion.md).

### Monitoreo de deriva

Al entrenar se guarda un **perfil de referencia** junto al modelo: cortes por cuantiles, proporción
de filas por intervalo y una submuestra de hasta 200 valores por variable. `divorcios-drift`
compara los meses recientes contra ese perfil y reporta **PSI** (magnitud del cambio) y **KS**
(significancia), con veredicto `sin_deriva`, `deriva_moderada` o `deriva_significativa`.

```bash
divorcios-drift              # últimos 3 meses; sale 1 si la deriva es significativa
divorcios-drift --meses 6    # ventana más amplia
```

```
variable     PSI      KS   p-valor  cambio %  severidad
y_roll12   0.0283  0.0676   0.7152     +24.2  estable
mat_roll3  0.0363  0.0700   0.6735      -6.2  estable
...        16 variables monitoreadas, todas estables
Veredicto: SIN_DERIVA
```

**El veredicto depende del PSI, no del p-valor de KS.** Con 2,520 filas de referencia, KS declara
significativa cualquier diferencia trivial; para decidir si reentrenar importa cuánto se movió la
distribución. Se excluyen del monitoreo las variables deterministas (`t`, `mes_sin`, `mes_cos`,
`covid`), que siempre marcarían deriva. El razonamiento completo está en
[`docs/02-mlops.md`](docs/02-mlops.md) §7.

### Monitoreo del desempeño

La deriva vigila las **entradas**. Para vigilar las **salidas** hacía falta algo que el pipeline no
tenía: memoria de sus propios pronósticos. Antes el CSV se sobrescribía en cada corrida, así que no
había forma de comparar una predicción vieja con el conteo real del mes que pronosticó.

Ahora cada pronóstico se guarda en `artifacts/predictions/pronostico_<periodo>_<run_id>.csv` y
`divorcios-performance` los cruza con el conteo del panel. El MAE observado se compara contra el
**MAE de referencia** del propio modelo —el que obtuvo en su conjunto de prueba al entrenar—: hasta
+20 % es normal (el mes conciliado no es el de prueba), entre +20 % y +50 % pide atención, y más de
+50 % se marca como degradado y la CLI sale con código 1.

```
periodo   run_id                        n      MAE      ref   desvío %    sesgo  severidad
2024-12   20261204T192018-c5a9751c     72    1.766    2.150      -17.8   -0.182  en_linea
Veredicto: DESEMPENO_EN_LINEA
```

Ese renglón es un pronóstico real del modelo para diciembre de 2024 —un mes que no vio al
entrenar— conciliado contra el conteo publicado: el error quedó **17.8 % por debajo** del de su
conjunto de prueba. Enero de 2025 aparece como pendiente porque el conteo todavía no existe, y eso
se reporta como `sin_actuals`, no como error.

Para reconstruir un pronóstico pasado y auditarlo: `divorcios-predict --periodo 2024-12`.

### Reproducibilidad

1. Semilla fija en `project.semilla`; el modelo es determinista.
2. `manifest.json` guarda la huella de cada insumo y de cada salida.
3. `metadata.json` guarda la huella de la configuración (`config_huella`) y el commit de git, así
   que un modelo puede rastrearse hasta los datos y la configuración exactos.
4. **El panel es byte-idéntico entre Windows y Linux.** Se fijan `lineterminator` y
   `float_format`, y las features de calendario se redondean, porque `sin`/`cos` difieren en el
   último bit entre MSVC y glibc y eso cambiaba el SHA-256 (y con él el `run_id`). Verificado: el
   mismo hash `c5a9751c…` en local y en el contenedor.
5. **Las dependencias están fijadas por `lock`.** `uv.lock` y `requirements.lock.txt` congelan todo
   el árbol; el `Dockerfile` instala desde el lock, no desde rangos. Sin esto, una versión
   transitiva nueva bastó para que la API devolviera 500 solo dentro del contenedor.
6. Sin dependencias exóticas en el camino crítico: `pandas` + `numpy` bastan para entrenar.
7. El lector de configuración funciona incluso sin PyYAML (`src/divorcios/yaml_min.py`), para
   que el pipeline corra en entornos sin salida a internet.

### Reproducir con datos más limpios

Los registros de 2015-2019 llegaron incompletos y no sabemos por qué. Eso no invalida el
proyecto: lo deja como un punto de partida reproducible. El pipeline está construido para que
sustituir los datos no requiera tocar ni una línea de código.

1. **Reemplaza o añade los archivos en `data/`** conservando el nombre (`Divorcios 2015.csv`, …).
   La ingesta tolera cambios de codificación (UTF-8 con o sin BOM, cp1252), de nombre de columna
   (`año`/`anio`, `dia-`/`dia_`) y de orden: los normaliza.
2. **Ejecuta `divorcios-validate`.** El detector de cobertura dirá si los nuevos archivos ya
   cubren el estado. Mientras no lo hagan, seguirán excluidos y el reporte explicará por qué, año
   por año.
3. **Ejecuta `divorcios-build` y `divorcios-train`.** La ventana se recalcula sola y el `run_id`
   cambia, porque cambia la huella de los datos.
4. **Compara en `artifacts/reports/metrics.md`.** Ahí está la tabla completa contra los cuatro
   baselines. Con una década completa, esa es la comparación que este proyecto no pudo hacer.

Ni `config/config.yaml` ni el código necesitan cambios: solo los archivos. Si el resultado con
datos completos contradice lo que se reporta aquí, el repositorio ya tiene todo para mostrar la
evidencia y el nuevo número.

## 8. Estructura del repositorio

```
.
├── config/config.yaml          Configuración única del proyecto
├── data/                       Datos crudos (datos abiertos de Sonora / CONAPO), inmutables
├── src/divorcios/
│   ├── config.py               Carga y validación de configuración
│   ├── readers.py              Lectura robusta (BOM, cp1252, nombres)
│   ├── ingest.py               Ingesta e inventario con huellas
│   ├── clean.py                Tipado, llaves, fechas, rangos
│   ├── validate.py             Reglas de calidad y detección de truncamiento
│   ├── features.py             Panel mensual y variables del modelo
│   ├── dataset.py              Orquesta datos -> artifacts (CLI)
│   ├── models.py               PoissonGLM (NumPy) y HistGBM opcional
│   ├── metrics.py              MAE, RMSE, sMAPE, sesgo, devianza
│   ├── train.py                Ablación, métricas y registro
│   ├── predict.py              Pronóstico del siguiente mes
│   ├── api.py                  Servicio FastAPI
│   └── yaml_min.py             Respaldo del lector de YAML
├── tests/                      105 pruebas unitarias
├── docs/                       Hallazgos de datos, mapa de MLOps, artículo y notas de publicación
│   └── evidencias/             Instantánea versionada de los reportes de una corrida
├── artifacts/                  Salidas del pipeline (ignorado por git)
├── Dockerfile
├── compose.yaml
├── Makefile
└── pyproject.toml
```

## 9. Pruebas

```bash
pytest -q                                  # si tienes pytest instalado
python -m unittest discover -s tests -t tests   # con la biblioteca estándar
```

## 10. Limitaciones y siguientes pasos

1. **Conseguir los divorcios de 2015-2019 completos.** Es la mejora de mayor impacto y la única
   que no depende de este repositorio: duplicaría la ventana de entrenamiento. No sabemos por qué
   esos archivos llegaron incompletos; el detector los excluye automáticamente hasta que cubran el
   estado, y el procedimiento para reemplazarlos está en **§7**. Con datos completos, la
   comparación contra los baselines que aquí quedó en tablas se puede repetir tal cual.
2. **Monitoreo del desempeño.** Hoy se vigilan las **entradas** (deriva). Falta comparar la
   predicción con el conteo real cuando se publique el mes siguiente; requiere un job de
   reconciliación. Es la etapa de MLOps que falta.
3. **Disparador programado de reentrenamiento.** El CI ya ejecuta la compuerta de deriva, pero no
   hay una ejecución por calendario (`schedule:` en el workflow).
4. **Horizonte múltiple.** Hoy el modelo pronostica 1 mes. Pronosticar 3 o 6 requiere
   reentrenar por horizonte o alimentar predicciones recursivamente.
5. **Alternativa de conteos.** Una regresión binomial negativa o un modelo inflado en ceros
   podría mejorar el 45 % de ceros del objetivo, que hoy se maneja con Poisson.
6. **Extensión nacional.** La marginación solo tendría señal si se comparan entidades con
   contraste real; en Sonora casi todos los municipios son de marginación muy baja.
7. **El nivel como offset: se probó y se descartó.** Se implementó una variante con
   `log(media móvil 12)` como *offset* de coeficiente fijo, que es la forma natural de modelar el
   nivel en un GLM de Poisson. Con 45 % de ceros en el objetivo el término multiplicativo
   sobreajusta los municipios pequeños (MAE 52 frente a 2.15). La capacidad quedó implementada y
   probada en `models.py` (`offset=`) y en `tests/test_models.py`, pero fuera de la ablación por
   ese resultado. Una binomial negativa o un modelo inflado en ceros es el camino correcto para
   retomarla.

## 11. Referencias

- **Artículo publicado en Medium:**
  [Pronóstico mensual de divorcios en el estado de Sonora, México](https://medium.com/@a219222937/pronostico-mensual-de-divorcios-en-el-estado-de-sonora-méxico-c29e8ff34fee)
- **Repositorio:**
  [github.com/ManuelValenzuela-MCD-Unison/Pron-stico-mensual-de-divorcios-por-municipio-en-Sonora-M-xico](https://github.com/ManuelValenzuela-MCD-Unison/Pron-stico-mensual-de-divorcios-por-municipio-en-Sonora-M-xico)
- Gobierno del Estado de Sonora, *portal de datos abiertos*: registros de matrimonios y divorcios
  2015-2024.
- CONAPO, *Índice de marginación por municipio 1990-2015* y *2020*.

## Licencia

MIT.
