# Datos y hallazgos: por qué el proyecto cambió de forma

Este documento reúne la auditoría de los 21 archivos de `data/` y las decisiones que se
derivaron de ella.

> **Audiencia: interna del repositorio.** Asume que quien lee tiene el código a la vista, por eso
> cita módulos y comandos. El texto pensado para publicación es
> [`03-articulo-medium.md`](03-articulo-medium.md), que es autocontenido y no menciona rutas ni
> comandos.

**Origen de los datos.** Los registros de matrimonios y divorcios se obtuvieron del **portal de
datos abiertos del Gobierno del Estado de Sonora**. Los índices de marginación provienen del
CONAPO.

Todas las cifras se obtuvieron con los módulos de `src/divorcios/` y son reproducibles con
`divorcios-validate` y `divorcios-build`.

---

## 1. Inventario y heterogeneidad de los archivos

| Archivo | Filas | Codificación | Nota |
|---|---|---|---|
| `Divorcios 2015-2022.csv` | 68 a 6,064 | UTF-8 con BOM | columna `año_registro` |
| `Divorcios 2023-2024.csv` | 6,269 y 6,786 | cp1252 | columna `anio_registro` |
| `Matrimonios 2015-2022.csv` | 10,678 a 15,390 | UTF-8 con BOM | columna `año_matrimonio` |
| `Matrimonios 2023-2024.csv` | 13,523 y 14,685 | cp1252 | columna `dia-matrimonio` |
| `marginacion_2020.csv` | 72 | UTF-8 con BOM | 18 variables, escala 0-100 |
| `Indice-de-Marginacion-municipal-1990-2015(Conapo).xlsx` | 14,646 | Excel | 6 cortes, índice estandarizado |

Los tres problemas de formato —BOM, cp1252 y nombres de columna inconsistentes— se resuelven en
`readers.py`. El más engañoso es la codificación: `utf-8-sig` decodifica *también* archivos sin
BOM, así que la detección debe revisar la firma BOM antes de probar codificaciones.

La marginación de 2015 y la de 2020 están en **escalas distintas** (estandarizada vs. 0-100), de
modo que restarlas directamente no tiene sentido. El cambio se calcula sobre puntajes z dentro de
Sonora y sobre el grado ordinal, que sí es comparable.

## 2. Hallazgo principal: cinco años de divorcios llegan incompletos

| Año | Registros | Municipios cubiertos | % del total |
|---|---|---|---|
| 2015 | 68 | 17 | 0.25 % |
| 2016 | 77 | 22 | 0.29 % |
| 2017 | 79 | 25 | 0.29 % |
| 2018 | 127 | 27 | 0.47 % |
| 2019 | 147 | 34 | 0.55 % |
| 2020 | 1,670 | 58 | 6.22 % |
| 2021 | 5,548 | 66 | 20.67 % |
| 2022 | 6,064 | 62 | 22.60 % |
| 2023 | 6,269 | 65 | 23.36 % |
| 2024 | 6,786 | 63 | 25.29 % |

Los cinco primeros años suman **498 registros: 1.9 % de la década**. No son años con pocos
divorcios: los archivos solo cubren una fracción del estado. **La causa no está documentada** —
pudo ser un export parcial del portal, un filtro aplicado en la consulta o una descarga
interrumpida—, porque los archivos no traen metadatos que la expliquen. Lo que sí se puede
verificar es el patrón, con tres pruebas independientes:

1. **Cobertura geográfica.** 2015 toca 17 municipios de 72; 2024 toca 63. El número de
   municipios distintos crece de forma monótona con el tamaño del archivo, que es exactamente el
   patrón de un export parcial de un archivo ordenado.
2. **Concentración anómala.** En 2015 Hermosillo (municipio 30) acumula el 51.5 % de las filas,
   contra 24-30 % en los años completos.
3. **Patrón de valores faltantes.** `fecha_matrimonio` falta en 30-42 % de las filas de
   2015-2019, pero solo en 0.3-1.4 % de las de 2020-2024. Los archivos incompletos vienen de una
   extracción distinta y peor.

**Decisión.** El pipeline detecta la cobertura insuficiente con dos criterios simultáneos —volumen
y cobertura de municipios— y excluye los años que fallan ambos (`validate.detectar_ventana`). El
criterio de cobertura es el decisivo; ver el punto 3. La detección es automática y queda auditada
año por año en `artifacts/reports/validation.json`, de modo que si algún día llegan archivos
completos entran solos, sin cambiar configuración ni código.

## 3. 2020 no es truncamiento, es el cierre de juzgados

2020 tiene menos divorcios que 2021 (1,670 contra 5,548), lo que a primera vista parece el mismo
problema. No lo es: los 12 meses están presentes y la caída se concentra donde corresponde.

Divorcios por mes en 2020:

```
ene  feb  mar  abr  may  jun  jul  ago  sep  oct  nov  dic
 15   21   30   11   16   27   39  118  283  429  347  334
```

De marzo a junio el registro cae a 11-30 casos mensuales y se recupera a partir de agosto, con
el pico en octubre. Ese es el patrón de un cierre de tribunales con acumulación posterior, no el
de un archivo cortado. Por eso la regla de detección exige **ambos** criterios: un año con bajo
volumen pero buena cobertura geográfica se conserva.

Si se aplicara solo el criterio de volumen, 2020 se perdería y con él la única observación de un
choque exógeno en toda la serie.

## 4. Hallazgo de fondo: el matrimonio y el divorcio están separados ~16 años

Este fue el hallazgo que obligó a reformular el problema.

| Año del divorcio | Duración mediana (años) | Año mediano del matrimonio | % con matrimonio en 2015 o después | % con matrimonio el año anterior |
|---|---|---|---|---|
| 2020 | 15.9 | 2004 | 13.7 % | 1.4 % |
| 2021 | 16.0 | 2005 | 17.6 % | 0.7 % |
| 2022 | 16.0 | 2006 | 20.6 % | 1.1 % |
| 2023 | 16.3 | 2007 | 24.0 % | 1.1 % |
| 2024 | 15.9 | 2008 | 29.1 % | 1.1 % |

Consecuencias:

- Los divorcios de 2024 provienen, en mediana, de matrimonios de **2008**. El 71 % corresponde a
  parejas casadas antes de 2015, de las que no hay ningún registro.
- Solo el **1.1 %** de los divorcios de un año corresponde a matrimonios del año anterior.
- No existe ninguna llave que ligue un registro de matrimonio con uno de divorcio: no se puede
  construir un problema a nivel pareja, solo agregados por municipio y mes.

Por eso "usar los matrimonios de 2015-2024 para predecir los divorcios de 2015-2024" no tiene
sentido temporal: la mayoría de esos divorcios son de matrimonios invisibles en los datos. El
enfoque viable es un **pronóstico de serie mensual por municipio**, donde los matrimonios entran
como covariable contemporánea del nivel de actividad civil, no como causa.

## 5. Hallazgo sobre la marginación: en Sonora no hay contraste

Se estimó `log(divorcios)` por municipio-año (2020-2024, 331 observaciones con matrimonios
positivos) con mínimos cuadrados:

| Modelo | R² |
|---|---|
| solo matrimonios | 0.842 |
| + población | 0.878 |
| + índice de marginación 2020 | 0.880 |

**Aporte marginal de la marginación: +0.0016.** Sobre la tasa normalizada (divorcios entre
matrimonios) el R² con el índice solo es **0.0007** y la correlación 0.04.

La causa es estructural. Sonora es una de las entidades menos marginadas del país:

| Grado | Sonora (2020) | Nacional (2015) |
|---|---|---|
| Muy bajo | 50 | 1,491 |
| Bajo | 17 | 2,786 |
| Medio | 4 | 3,867 |
| Alto | 1 | 4,204 |
| Muy alto | 0 | 2,292 |

Con 50 de 72 municipios en la categoría más baja, no hay varianza que explique nada. La
marginación se conserva en el modelo como covariable de control y su efecto se reporta —con la
estimación puntual y su falta de identificabilidad— en la ablación.

Además, el R² alto del primer modelo es engañoso: `divorcios ~ matrimonios` da r = 0.975 y
`divorcios ~ log(población)` da r = 0.694. Un modelo así "predice" sobre todo el tamaño del
municipio, que es exactamente lo que un pronóstico de panel debe controlar con un efecto fijo.

## 6. Problemas de captura detectados y su tratamiento

| Problema | Casos | Tratamiento |
|---|---|---|
| Edades imposibles (0, 1, 2, 103, 124 años) | 38 en divorcios, 52 en matrimonios | Se vuelven nulas y se reportan; **no se recortan** |
| Sexo con valores `I`, `T` o vacío | ~1 % en años recientes | Se normalizan a mayúsculas; los inválidos se reportan |
| Duración negativa (divorcio anterior al matrimonio) | 2 | Duración nula y advertencia |
| `fecha_matrimonio` ausente | 275 (1.0 %) | Duración desconocida |
| Duplicados exactos | 32 en divorcios (0.1 %), 2,520 en matrimonios (1.8 %) | **Se conservan**: no hay llave de registro |
| Población con separadores de miles (`" 506 274 "`) | todo el xlsx | Se limpia antes de convertir |

Dos decisiones merecen justificación:

**No se eliminan duplicados exactos.** La tabla de divorcios no tiene identificador y las edades
vienen vacías en muchas filas, así que dos renglones idénticos pueden ser dos divorcios distintos
del mismo día en la misma ciudad. Como el objetivo es un *conteo* de eventos, descartarlos
subestimaría el total. Se reportan, no se borran.

**Las edades imposibles se anulan, no se recortan.** Un divorcio a los 2 años de edad es un error
de captura; recortarlo a 12 inventaría un dato. Se marca como nulo y se cuenta.

## 7. Decisiones de diseño que se derivan

1. **Ventana 2020-2024**, detectada automáticamente y auditable, no fijada a mano.
2. **Panel municipio × mes** con rejilla completa (72 × 120), porque un conteo ausente es un cero
   y no un dato faltante.
3. **Los años incompletos se marcan `NaN`**, no `0`, para que sus lags se propaguen como nulos.
4. **Calentamiento de 12 meses** explícito: sin historia previa los lags de 12 meses no existen.
5. **Efectos fijos por municipio** en la variante servida, porque el tamaño del municipio domina
   cualquier otra señal.
6. **La marginación se reporta como hallazgo negativo**, no se esconde ni se fuerza.

## 8. Qué pasa si llegan datos completos

Este documento describe el estado de los archivos en 2026, no una propiedad del problema. La
documentación de los datos incompletos tiene una consecuencia práctica: **el proyecto queda como
un punto de partida reproducible** para quien tenga o consiga los registros completos, sea porque
los obtuvo del portal con otro criterio de consulta o porque en unos años el portal publique
periodos que hoy no están.

El diseño lo permite sin tocar código:

- La **ventana temporal se recalcula** en cada construcción a partir de la cobertura observada
  (`validate.detectar_ventana`); no está escrita en el código.
- Los **umbrales de detección** son configurables (`data.ventana.*`), por si los nuevos archivos
  requieren otro criterio.
- La **ingesta tolera** cambios de codificación, de nombre de columna y de orden.
- El **`run_id` cambia** porque cambia la huella de los datos, así que las corridas viejas y nuevas
  quedan distinguibles y comparables en el mismo registro.

Con una década completa, la tabla de ablación contra los cuatro baselines —hoy en
`artifacts/reports/metrics.md`— se puede leer con una ventana del doble de tamaño. Si el resultado
contradice lo que se reporta aquí, el repositorio ya tiene el andamiaje para mostrarlo.
