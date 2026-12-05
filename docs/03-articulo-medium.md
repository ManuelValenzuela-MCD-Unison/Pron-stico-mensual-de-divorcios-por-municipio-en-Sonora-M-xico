# Predecir divorcios en Sonora: cuando los datos desmienten la hipótesis

*Un recorrido por el ciclo completo de un proyecto de ciencia de datos —auditoría, reformulación,
modelo, despliegue y monitoreo— con las decisiones equivocadas incluidas.*

---

**En corto.** Tenía diez años de registros de matrimonios y divorcios de Sonora y quería predecir
divorcios con ellos. Los datos desmintieron la idea tres veces: cinco de los diez años estaban
incompletos, el matrimonio y el divorcio están separados por unos dieciséis años, y el índice de
marginación no tiene señal en el estado. Reformulé el problema como un pronóstico mensual por
municipio. El modelo resultante **no le gana a una media móvil en el error absoluto medio**, aunque
sí en la métrica apropiada para conteos. Este artículo cuenta por qué ese resultado es honesto y por
qué el proyecto deja el camino abierto para quien tenga mejores datos.

## El punto de partida

Tenía veintiún archivos: los registros de matrimonios y divorcios de Sonora entre 2015 y 2024,
descargados del portal de datos abiertos del Gobierno del Estado, y los índices de marginación
municipal de 2015 y 2020. La idea parecía natural: **entrenar un modelo que usara los matrimonios y
la marginación para predecir divorcios**. Dos variables con sentido sociológico, diez años de
historia, setenta y dos municipios.

Auditar los datos a fondo antes de escribir el primer modelo fue la decisión más rentable del
proyecto. Los datos desmintieron la hipótesis tres veces, por tres razones distintas, y cada una
obligó a reformular el planteamiento.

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
divorcios: los archivos solo cubren una fracción del estado. **No sé por qué llegaron así** —pudo ser
un export parcial del portal, un filtro en la consulta o una descarga interrumpida—, porque los
archivos no traen metadatos que lo expliquen. Lo que sí se puede verificar es el patrón, con tres
pruebas independientes:

1. **La cobertura geográfica crece con el tamaño del archivo.** 2015 toca 17 municipios de 72; 2024
   toca 63. El número de municipios distintos aumenta de forma monótona con el número de filas, que
   es exactamente el patrón de un export parcial de un archivo ordenado.
2. **La concentración es anómala.** En 2015, Hermosillo acumula el 51.5 % de las filas, contra 24-30 %
   en los años completos.
3. **Los faltantes cambian de régimen.** La fecha de matrimonio falta en 30-42 % de las filas de
   2015-2019, pero solo en 0.3-1.4 % de las de 2020-2024.

La decisión fue que el sistema detectara esos años por sí solo y los excluyera, en lugar de fijar la
ventana a mano. Pero el detector no podía basarse solo en el volumen, y ahí apareció la primera
trampa.

### La trampa de 2020

2020 tiene 1,670 divorcios contra 5,548 en 2021. A primera vista, el mismo problema. No lo es: los
doce meses están presentes y la caída se concentra donde corresponde.

```
ene  feb  mar  abr  may  jun  jul  ago  sep  oct  nov  dic
 15   21   30   11   16   27   39  118  283  429  347  334
```

De marzo a junio el registro cae a 11-30 casos mensuales y se recupera desde agosto, con el pico en
octubre. Ese es el patrón de un cierre de tribunales con acumulación posterior, no el de un archivo
cortado.

Por eso la regla de detección exige **dos criterios simultáneos**: bajo volumen y baja cobertura
geográfica. Un año con pocos casos pero buena cobertura se conserva. Aplicando solo el criterio de
volumen habría perdido 2020, que resultó ser la única observación de un choque exógeno en toda la
serie.

## Hallazgo 2: el matrimonio y el divorcio están separados por 16 años

Este fue el hallazgo que cambió el proyecto. Calculé cuánto tiempo había durado el matrimonio de cada
pareja que se divorció:

| Año del divorcio | Duración mediana (años) | Año mediano del matrimonio | % con matrimonio en 2015 o después |
|---|---|---|---|
| 2020 | 15.9 | 2004 | 13.7 % |
| 2021 | 16.0 | 2005 | 17.6 % |
| 2022 | 16.0 | 2006 | 20.6 % |
| 2023 | 16.3 | 2007 | 24.0 % |
| 2024 | 15.9 | 2008 | 29.1 % |

De ahí salen dos cifras que desarman la premisa inicial. Solo el **1.1 %** de los divorcios de un año
corresponde a matrimonios del año anterior, y el **71 %** de los divorcios de 2024 son de parejas
casadas antes de 2015, de las que no hay ni un registro.

La idea de "usar los matrimonios de 2015-2024 para predecir los divorcios de 2015-2024" no tiene
sentido temporal: la mayoría de esos divorcios son de matrimonios que no están en los datos. Además,
no existe ninguna llave que ligue un registro de matrimonio con uno de divorcio, así que un modelo a
nivel pareja es imposible: solo quedan agregados por municipio y mes.

## Hallazgo 3: la marginación no tiene señal en Sonora

Estimé un modelo del logaritmo de los divorcios por municipio y año entre 2020 y 2024:

| Modelo | R² |
|---|---|
| solo matrimonios | 0.842 |
| + población | 0.878 |
| + índice de marginación 2020 | 0.880 |

**El aporte marginal de la marginación es de 0.0016**: prácticamente nada. Sobre la tasa normalizada
—divorcios entre matrimonios— el R² con el índice es de 0.0007 y la correlación de 0.04.

La causa es estructural. Sonora es una de las entidades menos marginadas del país: **50 de sus 72
municipios están en la categoría "Muy bajo"**, 17 en "Bajo", 4 en "Medio", 1 en "Alto" y ninguno en
"Muy alto". A nivel nacional el reparto es mucho más contrastado: casi la mitad de los municipios
están en "Alto" o "Muy alto". Sin varianza no hay señal que estimar.

Y un detalle que advierte sobre los R² altos: los divorcios correlacionan 0.975 con los matrimonios y
0.694 con el logaritmo de la población. Un modelo así "predice" sobre todo el tamaño del municipio.
Es un R² que se ve bien y no dice nada.

## La reformulación

Con los tres hallazgos sobre la mesa, el problema cambió de forma:

> **¿Cuántos divorcios habrá el próximo mes en cada uno de los 72 municipios de Sonora?**

Es un problema de **pronóstico de panel**: series mensuales con estacionalidad, tendencia, un choque
exógeno (2020) y municipios de tamaños radicalmente distintos. Los matrimonios dejan de ser "la
causa" y pasan a ser una covariable contemporánea del nivel de actividad civil. La marginación se
conserva como control, no como explicación central.

## Ingeniería de variables sin fuga de información

La rejilla es completa: **72 municipios por 120 meses**, de enero de 2015 a diciembre de 2024, porque
un conteo ausente es un cero, no un dato faltante.

Las decisiones que más importan:

- **Los años incompletos se marcan como nulos, no como ceros.** Así sus valores pasados se propagan
  como ausentes y el entrenamiento nunca ve conteos incompletos disfrazados de ceros.
- **Todo predictor usa información hasta el mes actual.** Los rezagos y las medias móviles van
  desplazados un mes; el objetivo es el conteo del mes siguiente. Hay una prueba dedicada a verificar
  que ningún rezago mira el mes que se intenta predecir.
- **Calentamiento explícito de doce meses.** Sin historia previa, un rezago de doce meses no existe.
- **Calendario y tendencia.** El calendario entra como seno y coseno del mes; la tendencia, como
  índice lineal, porque 2024 está 22 % arriba de 2021 y los interceptos por municipio no pueden
  representar crecimiento.

Resultado: **3,384 filas de modelado**, con 45.4 % de ceros en el objetivo.

## El modelo: Poisson con efectos fijos

Elegí una regresión de Poisson con enlace logarítmico, ajustada por mínimos cuadrados ponderados
iterados con penalización y retroceso de paso. Tres razones: los conteos piden verosimilitud de
Poisson, los coeficientes se leen como razones de incidencia y no añade dependencias frágiles al
contenedor.

El punto delicado fue el **efecto fijo por municipio**. Sin él, la población absorbe todo y el modelo
solo aprende qué municipio es grande. Con él, cada municipio tiene su propio intercepto y las
covariables explican la variación mensual. Pero eso tiene un costo que hay que declarar: la
marginación es constante en el tiempo dentro de cada municipio, así que queda perfectamente colineal
con el intercepto y **deja de ser estimable**. Por eso el proyecto entrena dos variantes y publica las
dos:

| Variante | Especificación | Para qué sirve |
|---|---|---|
| Sin efectos fijos | Incluye marginación y población | Es el escenario donde la marginación es estimable |
| Con efectos fijos | Un intercepto por municipio | Es la que se sirve: mejor pronóstico |

También descubrí que **los interceptos no deben penalizarse**. Al principio aplicaba la penalización
a todo y el modelo subestimaba sistemáticamente: el intercepto municipal, al encogerse hacia la media
global, sesgaba a la baja los municipios pequeños.

## Los resultados, sin maquillaje

Conjunto de prueba: enero a diciembre de 2024, 864 observaciones que el modelo no vio al entrenar.

| Método | MAE | RMSE | sMAPE | Sesgo | Devianza Poisson |
|---|---|---|---|---|---|
| Media móvil 6 meses | **2.010** | 6.353 | 85.3 | −0.41 | 2.330 |
| Media móvil 3 meses | 2.113 | 6.870 | 72.0 | −0.35 | 4.102 |
| **Modelo con efectos fijos (servido)** | 2.150 | 7.511 | 117.5 | −0.51 | **1.420** |
| Ingenuo (último mes) | 2.580 | 8.751 | 59.9 | −0.23 | 8.448 |
| Modelo sin efectos fijos | 2.726 | 9.059 | 118.0 | −0.93 | 2.234 |
| Ingenuo estacional | 2.766 | 7.427 | 63.8 | −0.53 | 7.878 |

**El modelo tiene la mejor devianza de Poisson por un margen amplio** (1.42 contra 2.33), que es la
pérdida correcta para conteos. Pero su error absoluto medio es **7 % peor** que el de una media móvil
de seis meses.

La explicación no es un defecto del modelo: el error absoluto está dominado por Hermosillo y dos o
tres municipios grandes, donde una media móvil sigue el nivel muy bien; el modelo reparte el error de
forma más equilibrada. La conclusión honesta no es "el modelo gana", sino que **es mejor en la
métrica apropiada y peor en la que más pesa el municipio más grande**. Decidir cuál importa es una
decisión de negocio, y va documentada, no escondida.

Vale la pena separar dos cosas que se confunden con facilidad. La brecha en el error absoluto **tiene
una explicación metodológica**, no es una excusa por la calidad de los datos. Lo que sí limita la
evidencia es otra cosa: solo hay cinco años utilizables de una década que llegó incompleta. Con más
historia, la comparación sería más informativa. No afirmo que el resultado vaya a cambiar; afirmo que
la pregunta queda abierta y que cualquiera puede responderla con mejores datos.

### Lo que probé y no funcionó

Intenté dar el nivel como *offset* —el logaritmo de la media móvil de doce meses con coeficiente
fijo en uno—, que es la forma natural de modelar el nivel en un modelo de Poisson. Con 45 % de ceros,
la estructura multiplicativa sobreajusta los municipios pequeños: **error absoluto de 52 frente a
2.15**. La capacidad quedó implementada y probada, pero fuera de la comparación. Una binomial
negativa o un modelo inflado en ceros es el camino correcto para retomarla.

Publicar esto importa: un artículo que solo muestra lo que funcionó no enseña nada sobre el proceso.

## MLOps: de cuaderno a sistema

El proyecto era para un curso que pedía más que un cuaderno de notas: exigía demostrar el ciclo
completo, desde la definición del problema hasta el despliegue y el monitoreo. Estas son las prácticas
que quedaron implementadas.

**Datos con huella.** Cada archivo de entrada y cada salida intermedia se identifican por su SHA-256.
Un modelo puede rastrearse hasta los bytes exactos con los que se entrenó.

**Validación como compuerta.** Veinticinco reglas de calidad con severidad. El sistema las ejecuta
antes de construir el conjunto de datos y se detiene si hay errores, en lugar de entrenar con datos
rotos. En la corrida actual: cero errores y seis advertencias reales (edades imposibles, duraciones
negativas, fechas faltantes).

**Evaluación contra baselines, no contra cero.** Cuatro pronósticos ingenuos como referencia,
partición temporal —nunca aleatoria—, validación con origen móvil y métricas desagregadas por
municipio y por mes.

**Registro de modelos con linaje.** Cada entrenamiento guarda con qué datos, con qué configuración y
en qué versión del código se produjo, y el servicio declara qué versión atendió cada petición.
Opcionalmente, cada corrida se registra también en MLflow, con los parámetros, las métricas y los
artefactos consultables en una interfaz, sin necesidad de levantar un servidor.

**Empaquetado y despliegue.** Una única imagen de contenedor, con usuario sin privilegios y
verificación de salud. El pipeline completo corre dentro del contenedor con exactamente las mismas
cifras que en local, y el servicio responde a consultas de pronóstico, de deriva y de desempeño.

**Pruebas y automatización.** Ciento cinco pruebas automáticas. Cada cambio ejecuta estilo, pruebas,
validación, construcción del conjunto de datos, entrenamiento y los dos monitoreos; hay además una
ejecución programada que se dispara por calendario, a mano o cuando llegan archivos nuevos. Ambas
están en verde.

### Dos lecciones que solo aparecen al contenerizar

**La primera: los bytes no eran iguales entre sistemas operativos.** El conjunto de datos generado en
Windows y el generado en el contenedor Linux tenían distinto SHA-256, aunque el contenido era idéntico
salvo una columna: la del seno del mes, con una diferencia máxima de **1.1e-16**. Un bit en el último
lugar, porque la función seno de la biblioteca de Microsoft y la de Linux no coinciden. Eso bastaba
para cambiar los bytes del archivo y, con ellos, el identificador de la corrida.

La corrección fue redondear las variables de calendario y fijar el formato de escritura. Ahora el
mismo hash aparece en ambas plataformas. Sin contenerizar no lo habría notado nunca.

**La segunda: una dependencia transitiva rompió la API solo dentro del contenedor.** En el contenedor
se resolvió una versión más nueva de la librería de telemetría de OpenTelemetry, que cambió la firma
de una función. El marco web todavía la llamaba a la manera anterior, así que **toda petición devolvía
error 500** — mientras en mi entorno local funcionaba, porque allí se había instalado la versión
previa.

La API no usa esa telemetría, así que la desactivé de forma explícita. Pero la lección de fondo es que
**fijar las dependencias directas no basta**: hace falta congelar todo el árbol. Ese fue el paso
siguiente, y es la diferencia entre "funciona en mi máquina" y "funciona igual en cualquier máquina".

## Monitoreo de deriva: PSI, no p-valores

Al entrenar se guarda un **perfil de referencia**: cortes por cuantiles de cada variable, proporción
de filas por intervalo y una submuestra de hasta doscientos valores. En cada revisión, el sistema
compara los meses recientes contra ese perfil y calcula dos estadísticos:

- **PSI** (*Population Stability Index*), que mide **magnitud** del cambio. Umbrales de uso común:
  menos de 0.10 es estable, entre 0.10 y 0.25 pide atención, por encima de 0.25 es alerta.
- **KS** de dos muestras, que mide **significancia** y se reporta como contexto.

**El veredicto se basa en el PSI, no en el p-valor de KS.** Con 2,520 filas de referencia, KS declara
significativa cualquier diferencia trivial; para decidir si hay que reentrenar importa cuánto se movió
la distribución, no si el movimiento es estadísticamente detectable. KS solo decide cuando no se puede
construir PSI, que es el caso de las variables constantes en la referencia.

Resultado con la ventana de octubre a diciembre de 2024:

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

1. **Variables deterministas.** El índice temporal siempre queda fuera del rango de entrenamiento. El
   seno y el coseno del mes dependen de qué meses cubre la ventana: comparar tres meses contra los
   treinta y cinco del entrenamiento las marca como "deriva" aunque nada haya cambiado. La bandera de
   covid es un calendario, no una medición. Las cuatro se excluyen del perfil, con la razón
   documentada y probada.
2. **Medias de referencia cercanas a cero.** El cambio porcentual de una variable con media casi nula
   se disparaba a valores absurdos. Ahora se reporta como no interpretable.

La segunda trampa fue más sutil: al principio calculaba KS contra una reconstrucción del histograma,
usando el punto medio de cada intervalo. Comparar datos reales contra esa aproximación introducía una
diferencia artificial. La solución fue guardar una submuestra real de hasta doscientos valores.

## El monitoreo que de verdad importa: ¿sigue acertando?

La deriva responde "¿cambiaron las entradas?". Pero un modelo puede seguir recibiendo entradas
normales y equivocarse más. Para saberlo hay que medir el **desempeño**, y ahí me topé con un problema
que no había visto: **el sistema no tenía memoria de sus propios pronósticos**.

Cada corrida escribía la predicción en un archivo que se sobrescribía. Si mañana llegaba el conteo
real de enero, no había nada contra qué compararlo: la predicción de ayer ya no existía. Ese es un
error de diseño que solo se nota cuando intentas cerrar el ciclo.

Lo corregí guardando cada pronóstico por separado, identificado por periodo y por corrida, y añadiendo
un proceso que los cruza con el conteo del panel cuando el dato ya existe. El error observado se
compara contra el **error de referencia**: el que ese mismo modelo obtuvo en su conjunto de prueba al
entrenar. Hasta un 20 % más es normal —el mes conciliado no es el de prueba—, entre 20 % y 50 % pide
atención, y por encima de 50 % se marca como degradado.

Para probarlo de verdad añadí la posibilidad de pedirle al sistema que reconstruyera el pronóstico de
un mes pasado y auditarlo. Así reconstruí el de diciembre de 2024 —un mes que el modelo no vio al
entrenar— y lo concilié contra el conteo publicado:

```
periodo   n     MAE      ref   desvío %    sesgo  severidad
2024-12   72   1.766    2.150      -17.8   -0.182  en línea
Veredicto: DESEMPEÑO EN LÍNEA
```

El error quedó **17.8 % por debajo** del de su conjunto de prueba. Enero de 2025 aparece en cambio
como "sin datos todavía": el conteo aún no se publica, y eso no es un fallo del sistema, es la
ausencia esperada del dato. Distinguir esas dos cosas —"no hay con qué comparar" y "el modelo va
mal"— es justo lo que hace útil un tablero de monitoreo.

## Si tienes los datos completos, este proyecto es tuyo

Aquí está la parte que más me interesa del trabajo, y es la razón de haberlo construido así.

Los cinco años incompletos no invalidan el proyecto: lo convierten en un punto de partida. Si trabajas
en el gobierno estatal, en un juzgado, en una universidad, o simplemente consigues del portal un
export que sí cubra el estado completo, **puedes reemplazar los datos y volver a correr todo sin tocar
el código**:

1. **Sustituye los archivos de entrada.** El sistema tolera cambios de codificación, de nombre de
   columna y de orden: los normaliza.
2. **Deja que la validación hable.** El detector de cobertura dirá, año por año, si los nuevos
   archivos ya sirven. Mientras no sirvan, quedarán excluidos y el reporte explicará por qué.
3. **Vuelve a construir y entrenar.** La ventana temporal **se recalcula sola**: no está escrita en el
   código.
4. **Mira la comparación.** La tabla contra los cuatro baselines se regenera con la misma partición
   temporal y las mismas métricas que reporto aquí.

El identificador de la corrida nueva será distinto, porque incorpora la huella de los datos nuevos: las
corridas viejas y nuevas quedan distinguibles y comparables. Y si el resultado contradice lo que
reporto en este artículo, el proyecto ya tiene el andamiaje para mostrarlo: manifiesto con huellas,
métricas desagregadas, comparación de variantes y predicciones de prueba guardadas.

En unos años, además, el portal publicará periodos que hoy no están. Cuando eso pase, el mismo
procedimiento que hoy entrena con cinco años entrenará con más. Esa es, para mí, la forma más honesta
de cerrar un proyecto sobre datos que llegaron incompletos: dejar el método listo para que alguien
—quizá yo en unos años, quizá otra persona— llegue con mejores datos y lo supere.

## Lecciones

1. **Auditar los datos antes de modelar no es burocracia, es diseño.** Tres hallazgos cambiaron el
   planteamiento del proyecto entero.
2. **Un R² alto puede ser el enemigo.** Sin control por municipio, el modelo "aprendía" el tamaño de
   la ciudad.
3. **Comprobar el resultado contra un baseline trivial evita autoengaños.** Una media móvil de seis
   meses es un rival duro y honesto.
4. **El monitoreo tiene sus propias trampas.** Un sistema de alertas que grita todos los meses no
   sirve; excluir lo determinista es parte del diseño.
5. **Un dato incompleto no es el final del proyecto, si el sistema sabe decirlo.** Detectar la
   cobertura insuficiente, excluirla con evidencia y dejar el método reproducible vale más que forzar
   un modelo sobre datos que no lo sostienen.
6. **Documentar lo que no funcionó es parte del entregable.** El *offset* fallido y la tabla completa
   de resultados dicen más sobre el proceso que el mejor número.

## Referencias

- Gobierno del Estado de Sonora, *portal de datos abiertos*: registros de matrimonios y divorcios
  2015-2024.
- CONAPO, *Índice de marginación por municipio 1990-2015* y *2020*.
- El código, los datos y la documentación completa del proyecto están en
  [este repositorio público](https://github.com/ManuelValenzuela-MCD-Unison/Pron-stico-mensual-de-divorcios-por-municipio-en-Sonora-M-xico).
  No hace falta abrirlo para seguir el artículo: cada cifra que aparece aquí se explica en el texto.
