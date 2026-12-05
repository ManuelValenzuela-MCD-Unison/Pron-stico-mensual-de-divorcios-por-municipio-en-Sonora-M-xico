# Predecir divorcios en Sonora: cuando los datos desmienten la hipótesis (y por qué eso es el proyecto)

*Un recorrido completo por el ciclo de vida de un modelo —auditoría de datos, reformulación,
entrenamiento, despliegue y monitoreo de deriva y de desempeño— con las decisiones equivocadas
incluidas.*

---

## El punto de partida

Tenía 21 archivos: los registros de matrimonios y divorcios de Sonora entre 2015 y 2024,
descargados del **portal de datos abiertos del Gobierno del Estado**, y los índices de marginación
municipal de 2015 y 2020. La idea parecía natural: **entrenar un modelo que usara los matrimonios y
la marginación para predecir divorcios**. Dos variables con sentido sociológico, diez años de
historia, setenta y dos municipios.

Auditar los datos a fondo antes de escribir el primer modelo fue la decisión más rentable del
proyecto. Los datos desmintieron la hipótesis tres veces, por tres razones distintas, y cada una
obligó a reformular el planteamiento.

Este artículo cuenta ese recorrido completo: qué encontré, cómo reformulé el problema, qué modelo
construí, cómo lo desplegué y —lo más importante— cómo sé si sigue funcionando.

## Hallazgo 1: cinco de los diez años estaban incompletos

El primer perfilado mostró algo imposible de ignorar:

| Año | Registros de divorcio | Municipios cubiertos |
|---|---|---|
| 2015 | 68 | 17 |
| 2016 | 77 | 22 |
| 2017 | 79 | 25 |
| 2018 | 127 | 27 |
| 2019 | 147 | 34 |
| 2020 | 1,670 | 58 |
| 2021 | 5,548 | 66 |
| 2022 | 6,064 | 62 |
| 2023 | 6,269 | 65 |
| 2024 | 6,786 | 63 |

Los primeros cinco años suman **498 registros: 1.9 % de la década**. No son años con pocos
divorcios: los archivos solo cubren una fracción del estado. **No sé por qué llegaron así** —pudo
ser un export parcial del portal, un filtro en la consulta o una descarga interrumpida—, porque
los archivos no traen metadatos que lo expliquen. Lo que sí se puede verificar es el patrón, con
tres pruebas independientes:

1. **La cobertura geográfica crece con el tamaño del archivo.** 2015 toca 17 municipios de 72;
   2024 toca 63. El número de municipios distintos aumenta de forma monótona con el número de
   filas, que es exactamente el patrón de un export parcial de un archivo ordenado.
2. **La concentración es anómala.** En 2015, Hermosillo acumula el 51.5 % de las filas, contra
   24-30 % en los años completos.
3. **Los faltantes cambian de régimen.** La fecha de matrimonio falta en 30-42 % de las filas de
   2015-2019, pero solo en 0.3-1.4 % de las de 2020-2024.

**Decisión:** el pipeline detecta el truncamiento automáticamente y excluye esos años. Pero el
detector no podía basarse solo en el volumen, y ahí apareció la primera trampa.

### La trampa de 2020

2020 tiene 1,670 divorcios contra 5,548 en 2021. A primera vista, el mismo problema. No lo es: los
doce meses están presentes y la caída se concentra donde corresponde.

```
ene  feb  mar  abr  may  jun  jul  ago  sep  oct  nov  dic
 15   21   30   11   16   27   39  118  283  429  347  334
```

De marzo a junio el registro cae a 11-30 casos mensuales y se recupera desde agosto, con el pico
en octubre. Ese es el patrón de un **cierre de tribunales con acumulación posterior**, no el de un
archivo cortado.

Por eso la regla de detección exige **dos criterios simultáneos**: bajo volumen *y* baja cobertura
geográfica. Un año con pocos casos pero buena cobertura se conserva. Aplicando solo el criterio de
volumen habría perdido 2020, que resultó ser la única observación de un choque exógeno en toda la
serie.

```python
poco_volumen = ratio_registros < 0.5      # respecto del año más completo
poca_cobertura = ratio_municipios < 0.7   # respecto del año más completo
if poco_volumen and poca_cobertura:
    excluir(anio)   # truncado
```

## Hallazgo 2: el matrimonio y el divorcio están separados por 16 años

Este fue el hallazgo que cambió el proyecto. Calculé la duración del matrimonio al momento del
divorcio:

| Año del divorcio | Duración mediana (años) | Año mediano del matrimonio | % con matrimonio en 2015 o después |
|---|---|---|---|
| 2020 | 15.9 | 2004 | 13.7 % |
| 2021 | 16.0 | 2005 | 17.6 % |
| 2022 | 16.0 | 2006 | 20.6 % |
| 2023 | 16.3 | 2007 | 24.0 % |
| 2024 | 15.9 | 2008 | 29.1 % |

Los divorcios de 2024 provienen, en mediana, de matrimonios de **2008**. Solo el **1.1 %** de los
divorcios de un año corresponde a matrimonios del año anterior, y el **71 %** de los divorcios de
2024 son de parejas casadas antes de 2015, de las que no hay ni un registro.

La premisa "usar los matrimonios de 2015-2024 para predecir los divorcios de 2015-2024" no tiene
sentido temporal: la mayoría de esos divorcios son de matrimonios que no están en los datos.
Además, no existe ninguna llave que ligue un registro de matrimonio con uno de divorcio, así que
un modelo a nivel pareja es imposible: solo quedan agregados por municipio y mes.

## Hallazgo 3: la marginación no tiene señal en Sonora

Se estimó `log(divorcios)` por municipio-año entre 2020 y 2024:

| Modelo | R² |
|---|---|
| solo matrimonios | 0.842 |
| + población | 0.878 |
| + índice de marginación 2020 | 0.880 |

**Aporte marginal de la marginación: +0.0016.** Sobre la tasa normalizada (divorcios entre
matrimonios), el R² con el índice es **0.0007** y la correlación 0.04.

La causa es estructural. Sonora es una de las entidades menos marginadas del país: **50 de sus 72
municipios están en la categoría "Muy bajo"**, 17 en "Bajo", 4 en "Medio", 1 en "Alto" y ninguno en
"Muy alto". A nivel nacional el reparto es mucho más contrastado (1,491 / 2,786 / 3,867 / 4,204 /
2,292). Sin varianza no hay señal que estimar.

Y un detalle que advierte sobre los R² altos: `divorcios ~ matrimonios` da r = 0.975, y
`divorcios ~ log(población)` da r = 0.694. Un modelo así "predice" sobre todo el tamaño del
municipio. Es un R² que se ve bien y no dice nada.

## La reformulación

Con los tres hallazgos sobre la mesa, el problema cambió de forma:

> **¿Cuántos divorcios habrá el próximo mes en cada uno de los 72 municipios de Sonora?**

Es un problema de **pronóstico de panel**: series mensuales con estacionalidad, tendencia, un
choque exógeno (2020) y municipios de tamaños radicalmente distintos. Los matrimonios dejan de ser
"la causa" y pasan a ser una covariable contemporánea del nivel de actividad civil. La marginación
se conserva como control, no como explicación central.

## Ingeniería de variables sin fuga de información

La rejilla es completa: **72 municipios × 120 meses** (2015-01 a 2024-12), porque un conteo ausente
es un cero, no un dato faltante.

Las decisiones que más importan:

- **Los años truncados se marcan como `NaN`, no como `0`.** Así sus lags se propagan como nulos y
  el entrenamiento nunca ve conteos incompletos disfrazados de ceros.
- **Todo predictor usa información hasta el mes `t`.** Los lags y medias móviles van desplazados un
  mes; el objetivo es el conteo en `t+1`. Hay una prueba dedicada a verificar que ningún lag mira
  el mes actual.
- **Calentamiento explícito de 12 meses**: sin historia previa, un lag de 12 meses no existe.
- **Calendario** (seno y coseno del mes) y **tendencia** lineal, porque 2024 está 22 % arriba de
  2021 y los interceptos por municipio no pueden representar crecimiento.

Resultado: **3,384 filas de modelado**, con 45.4 % de ceros en el objetivo.

## El modelo: Poisson con efectos fijos

Elegí una regresión de Poisson con enlace log, ajustada por IRLS con penalización ridge y retroceso
de paso, **implementada solo con NumPy**. Tres razones: los conteos piden verosimilitud de Poisson,
los coeficientes se leen como razones de incidencia, y no añade dependencias frágiles al contenedor.

El punto delicado fue el **efecto fijo por municipio**. Sin él, la población absorbe todo y el
modelo solo aprende qué municipio es grande. Con él, cada municipio tiene su intercepto y las
covariables explican la variación mensual. Pero eso tiene un costo que hay que declarar: la
marginación es constante en el tiempo dentro de cada municipio, así que queda perfectamente
colineal con el intercepto y **deja de ser estimable**.

Por eso el entrenamiento ajusta **dos variantes** y publica ambas:

| Variante | Especificación | Para qué sirve |
|---|---|---|
| `poisson_glm` | Sin efectos fijos, con marginación | Es el escenario donde la marginación es estimable |
| `poisson_glm_ef` | Intercepto por municipio | Es la que se sirve: mejor pronóstico |

También descubrí que **los interceptos no deben penalizarse**. Al principio aplicaba ridge a todo y
el modelo subestimaba sistemáticamente: el intercepto municipal, al encogerse hacia la media
global, sesgaba a la baja los municipios pequeños.

## Los resultados, sin maquillaje

Conjunto de prueba: enero a diciembre de 2024, 864 observaciones.

| Método | MAE | RMSE | sMAPE | Sesgo | Devianza Poisson |
|---|---|---|---|---|---|
| Media móvil 6 meses | **2.010** | 6.353 | 85.3 | −0.41 | 2.330 |
| Media móvil 3 meses | 2.113 | 6.870 | 72.0 | −0.35 | 4.102 |
| **`poisson_glm_ef` (servido)** | 2.150 | 7.511 | 117.5 | −0.51 | **1.420** |
| Ingenuo (último mes) | 2.580 | 8.751 | 59.9 | −0.23 | 8.448 |
| `poisson_glm` (sin efectos fijos) | 2.726 | 9.059 | 118.0 | −0.93 | 2.234 |
| Ingenuo estacional | 2.766 | 7.427 | 63.8 | −0.53 | 7.878 |

**El modelo tiene la mejor devianza de Poisson por un margen amplio** (1.42 contra 2.33), que es la
pérdida correcta para conteos. Pero su MAE es **7 % peor** que el de una media móvil de 6 meses.

La explicación no es un defecto del modelo: el MAE está dominado por Hermosillo y dos o tres
municipios grandes, donde una media móvil sigue el nivel muy bien; el modelo reparte el error de
forma más equilibrada. La conclusión honesta no es "el modelo gana", sino que **el modelo es mejor
en la métrica apropiada y peor en la que más pesa el municipio más grande**. Decidir cuál importa
es una decisión de negocio, y va documentada, no escondida.

Vale la pena separar dos cosas que se confunden con facilidad. La brecha en MAE **tiene una
explicación metodológica**, no una excusa por la calidad de los datos. Lo que sí limita la
evidencia es otra cosa: solo hay cinco años utilizables de una década que llegó incompleta. Con
más historia, la comparación sería más informativa. No afirmo que el resultado vaya a cambiar;
afirmo que la pregunta queda abierta y que cualquiera puede responderla con el repositorio en la
mano. Esa es la parte del proyecto que me interesa defender.

### Lo que probé y no funcionó

Intenté dar el nivel como *offset* (`log` de la media móvil de 12 meses con coeficiente fijo 1),
que es la forma natural de modelar el nivel en un GLM de Poisson. Con 45 % de ceros, la estructura
multiplicativa sobreajusta los municipios pequeños: **MAE 52 frente a 2.15**. La capacidad quedó
implementada y probada, pero fuera de la ablación. Una binomial negativa o un modelo inflado en
ceros es el camino correcto para retomarla.

Publicar esto importa: un artículo que solo muestra lo que funcionó no enseña nada sobre el
proceso.

## MLOps: de cuaderno a sistema

La rúbrica del curso pedía algo más que un notebook. Estas son las etapas y dónde se verifican:

**Datos versionados por huella.** Cada archivo crudo y cada salida intermedia quedan con su SHA-256
en un `manifest.json`. Un modelo puede rastrearse hasta los bytes exactos de los datos.

**Validación como compuerta.** 25 reglas de calidad con severidad. `divorcios-validate` devuelve
código de salida distinto de cero si hay errores, y el pipeline lo ejecuta antes de construir. En
la corrida actual: 0 errores, 6 advertencias reales (edades imposibles, duraciones negativas,
fechas faltantes).

**Evaluación contra baselines, no contra cero.** Cuatro baselines ingenuos, partición temporal
(nunca aleatoria), validación con origen móvil y métricas desagregadas por municipio y por mes.

**Registro de modelos con linaje.** Cada corrida guarda `metadata.json` con la huella de los datos,
la huella de la configuración, el commit de git y las versiones de Python, pandas y numpy.
`latest.json` apunta al modelo en producción, y cada respuesta de la API declara qué `run_id` la
atendió. El commit viaja al contenedor como argumento de build, así que la trazabilidad no se
pierde al entrenar dentro de la imagen. Opcionalmente, la corrida se registra también en MLflow
con almacén SQLite local: parámetros, métricas, etiquetas y artefactos quedan consultables en una
interfaz, sin necesidad de levantar un servidor.

**Empaquetado y despliegue.** Imagen única con usuario sin privilegios y healthcheck; `compose.yaml`
con servicios separados para inferencia, entrenamiento y monitoreo. La imagen se construyó, el
pipeline completo corrió dentro del contenedor con salida 0, y el servicio quedó `healthy`
atendiendo `/health`, `/deriva` y `/pronostico` con las mismas cifras que en local.

**Pruebas y CI.** 105 pruebas unitarias. El flujo de integración corre estilo, pruebas, validación,
construcción del dataset, entrenamiento, pronóstico y los dos monitoreos; hay además un flujo de
monitoreo que se dispara por calendario, a mano o cuando cambian los archivos de `data/`. Ambos
están verdes en GitHub Actions: el de integración en cada push y el de monitoreo tras lanzarlo
manualmente.

**Monitoreo de deriva.** La etapa que suele faltar, y la que separa un prototipo de un sistema
operado. Le dedico una sección más adelante.

**Monitoreo del desempeño.** Vigilar las entradas no es suficiente: hay que saber si el modelo
sigue acertando. También tiene su sección.

### Dos lecciones que solo aparecen al contenerizar

**La primera: los bytes no eran iguales entre sistemas operativos.** El panel generado en Windows y
el generado en el contenedor Linux tenían distinto SHA-256, aunque el contenido era idéntico salvo
una columna: `mes_sin`, con una diferencia máxima de **1.1e-16**. Un bit en el último lugar, porque
`sin` de la biblioteca de Microsoft y la de glibc no coinciden. Eso bastaba para cambiar los bytes
del CSV y, con ellos, el identificador de la corrida.

La corrección fue redondear las features de calendario a 12 decimales y fijar el formato de
escritura (`lineterminator="\n"`, `float_format="%.12f"`). Ahora el mismo hash aparece en ambas
plataformas. Sin contenerizar no lo habría notado nunca.

**La segunda: una dependencia transitiva rompió la API solo dentro del contenedor.** En el
contenedor se resolvió `opentelemetry-api` 1.46.0, que convirtió en argumentos de solo-nombre los
parámetros de `get_logger`. FastAPI 0.165 todavía lo llamaba con la firma anterior, así que **toda
petición devolvía 500** — mientras en mi entorno local funcionaba, porque allí se había instalado
la 1.45.3.

La API no usa OpenTelemetry, así que desactivé la telemetría nativa de forma explícita y acoté la
versión de FastAPI a la verificada. Pero la lección de fondo es que **fijar las dependencias
directas no basta**: hace falta un `lock` de todo el árbol. Ese fue el paso siguiente, y es la
diferencia entre "funciona en mi máquina" y "funciona igual en cualquier máquina".

## Monitoreo de deriva: PSI, no p-valores

Al entrenar se guarda un **perfil de referencia**: cortes por cuantiles de cada variable,
proporción de filas por intervalo y una submuestra de hasta 200 valores. En cada revisión, el
sistema compara los meses recientes contra ese perfil y calcula dos estadísticos:

- **PSI** (*Population Stability Index*), que mide **magnitud** del cambio. Umbrales de uso común:
  < 0.10 estable, 0.10-0.25 atención, > 0.25 alerta.
- **KS** de dos muestras, que mide **significancia** y se reporta como contexto.

**El veredicto se basa en el PSI, no en el p-valor de KS.** Con 2,520 filas de referencia, KS
declara significativa cualquier diferencia trivial; para decidir si hay que reentrenar importa
cuánto se movió la distribución, no si el movimiento es estadísticamente detectable. KS solo decide
cuando no se puede construir PSI, que es el caso de las variables constantes en la referencia.

Resultado con la ventana octubre-diciembre de 2024:

```
variable     PSI      KS   p-valor  cambio %  severidad
y_roll12   0.0283  0.0676   0.7152     +24.2  estable
mat_roll3  0.0363  0.0700   0.6735      -6.2  estable
...        16 variables monitoreadas, todas estables
Veredicto: SIN_DERIVA
```

La lectura es informativa: el nivel de divorcios subió 24 % respecto del entrenamiento, pero sigue
dentro de la variación histórica. No hay evidencia de cambio de régimen.

### Dos trampas que casi arruinan el monitoreo

La primera versión marcaba **deriva significativa todos los meses**. Dos causas:

1. **Variables deterministas.** `t` (índice temporal) siempre queda fuera del rango de
   entrenamiento. `mes_sin` y `mes_cos` dependen de qué meses cubre la ventana: comparar 3 meses
   contra los 35 del entrenamiento las marca como "deriva" aunque nada haya cambiado. `covid` es
   una bandera de calendario. Las cuatro se excluyen del perfil, con la razón documentada y
   probada.
2. **Medias de referencia cercanas a cero.** El cambio porcentual de una variable con media ~0 se
   disparaba a valores absurdos. Se reporta como no interpretable.

La segunda trampa fue más sutil: al principio calculaba KS contra una reconstrucción del histograma
(puntos medios de cada intervalo). Comparar datos reales contra esa aproximación introducía una
diferencia artificial. La solución fue guardar una submuestra real de hasta 200 valores.

## El monitoreo que de verdad importa: ¿sigue acertando?

La deriva responde "¿cambiaron las entradas?". Pero un modelo puede seguir recibiendo entradas
normales y equivocarse más. Para saberlo hay que medir el **desempeño**, y ahí me topé con un
problema que no había visto: **el pipeline no tenía memoria de sus propios pronósticos**.

`divorcios-predict` escribía un CSV que se sobrescribía en cada corrida. Si mañana llegaba el
conteo real de enero, no había nada contra qué compararlo: la predicción de ayer ya no existía. Ese
es un error de diseño que solo se nota cuando intentas cerrar el ciclo de MLOps.

Lo corregí guardando cada pronóstico en un archivo propio, por periodo y por corrida
(`artifacts/predictions/pronostico_<periodo>_<run_id>.csv`), y añadiendo un comando que los cruza
con el conteo del panel cuando el dato ya existe. El MAE observado se compara contra el **MAE de
referencia**: el que ese mismo modelo obtuvo en su conjunto de prueba al entrenar. Hasta +20 % es
normal —el mes conciliado no es el de prueba—, entre +20 % y +50 % pide atención, y más de +50 % se
marca como degradado.

Para probarlo de verdad añadí la posibilidad de pronosticar un mes concreto del pasado y auditarlo:
`divorcios-predict --periodo 2024-12`. Así reconstruí un pronóstico de diciembre de 2024 —mes que el
modelo no vio al entrenar— y lo concilié contra el conteo publicado:

```
periodo   run_id                        n      MAE      ref   desvío %    sesgo  severidad
2024-12   20261204T192018-c5a9751c     72    1.766    2.150      -17.8   -0.182  en_linea
Veredicto: DESEMPENO_EN_LINEA
```

El error quedó **17.8 % por debajo** del de su conjunto de prueba. Enero de 2025 aparece en cambio
como `sin_actuals`: el conteo todavía no se publica, y eso no es un fallo del sistema, es la
ausencia esperada del dato. Distinguir esas dos cosas —"no hay con qué comparar" y "el modelo va
mal"— es justo lo que hace útil un tablero de monitoreo.

## Reproducirlo

```bash
git clone https://github.com/ManuelValenzuela-MCD-Unison/Pron-stico-mensual-de-divorcios-por-municipio-en-Sonora-M-xico.git
cd Pron-stico-mensual-de-divorcios-por-municipio-en-Sonora-M-xico
docker compose run --rm trainer    # valida, construye, entrena y pronostica
docker compose up -d api           # servicio en http://localhost:8000

curl http://localhost:8000/health
curl http://localhost:8000/deriva
curl http://localhost:8000/desempeno
```

Sin Docker: `pip install -e ".[all]"` y luego `divorcios-validate`, `divorcios-build`,
`divorcios-train`, `divorcios-predict`, `divorcios-drift`, `divorcios-performance`,
`divorcios-serve`.

Todo se configura desde `config/config.yaml`; no hay valores mágicos en el código.

## Si tienes los datos completos, este proyecto es tuyo

Aquí está la parte que más me interesa del trabajo, y es la razón de haberlo construido así.

Los cinco años incompletos no invalidan el proyecto: lo convierten en un punto de partida. Si
trabajas en el gobierno estatal, en un juzgado, en una universidad, o simplemente consigues del
portal un export que sí cubra el estado completo, **puedes reemplazar los archivos y volver a
correr todo sin tocar una línea de código**:

1. Sustituye los archivos en `data/` conservando el nombre. La ingesta tolera cambios de
   codificación, de nombre de columna y de orden.
2. Corre `divorcios-validate`. El detector de cobertura te dirá, año por año, si los nuevos
   archivos ya sirven. Mientras no sirvan, quedarán excluidos y el reporte explicará por qué.
3. Corre `divorcios-build` y `divorcios-train`. La ventana temporal **se recalcula sola**; no está
   escrita en el código.
4. Mira `artifacts/reports/metrics.md`. Ahí está la tabla completa contra los cuatro baselines, con
   la misma partición temporal y las mismas métricas que reporto aquí.

El `run_id` del modelo nuevo será distinto, porque incorpora la huella de los datos nuevos: las
corridas viejas y nuevas quedan distinguibles y comparables en el mismo registro. Y si el resultado
contradice lo que reporto en este artículo, el repositorio ya tiene el andamiaje para mostrarlo:
manifiesto con huellas, métricas desagregadas, ablación y predicciones de prueba guardadas.

En unos años, además, el portal publicará periodos que hoy no están. Cuando eso pase, el mismo
comando que hoy entrena con cinco años entrenará con más. Esa es, para mí, la forma más honesta de
cerrar un proyecto sobre datos que llegaron incompletos: dejar el método listo para que alguien
—quizá yo en unos años, quizá otra persona— llegue con mejores datos y lo supere.

## Lecciones

1. **Auditar los datos antes de modelar no es burocracia, es diseño.** Tres hallazgos cambiaron el
   planteamiento del proyecto entero.
2. **Un R² alto puede ser el enemigo.** Sin control por municipio, el modelo "aprendía" el tamaño
   de la ciudad.
3. **Comprobar el resultado contra un baseline trivial evita autoengaños.** Una media móvil de seis
   meses es un rival duro y honesto.
4. **El monitoreo tiene sus propias trampas.** Un sistema de alertas que grita todos los meses no
   sirve; excluir lo determinista es parte del diseño.
5. **Un dato incompleto no es el final del proyecto, si el pipeline sabe decirlo.** Detectar la
   cobertura insuficiente, excluirla con evidencia y dejar el método reproducible vale más que
   forzar un modelo sobre datos que no lo sostienen.
5. **Documentar lo que no funcionó es parte del entregable.** El offset fallido y la ablación
   completa dicen más sobre el proceso que la tabla de resultados.

## Referencias

- Gobierno del Estado de Sonora, *portal de datos abiertos*: registros de matrimonios y divorcios
  2015-2024.
- CONAPO, *Índice de marginación por municipio 1990-2015* y *2020*.
- Código y documentación:
  [github.com/ManuelValenzuela-MCD-Unison/Pron-stico-mensual-de-divorcios-por-municipio-en-Sonora-M-xico](https://github.com/ManuelValenzuela-MCD-Unison/Pron-stico-mensual-de-divorcios-por-municipio-en-Sonora-M-xico)
  (`README.md`, `docs/`).
