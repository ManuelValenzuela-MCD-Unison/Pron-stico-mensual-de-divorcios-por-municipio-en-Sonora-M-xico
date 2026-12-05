# Notas para publicar en Medium

Este documento **no forma parte del artículo**. Es la lista de comprobación para pasarlo a Medium.

## Qué pegar

Solo el contenido de [`03-articulo-medium.md`](03-articulo-medium.md), desde el título hasta las
referencias. Ese archivo está escrito para un lector que **no tiene el repositorio delante**: no
menciona rutas, comandos ni nombres de archivo internos. El repositorio aparece una sola vez, al
final, como enlace opcional.

## Lo que hay que rehacer a mano

**1. Las cinco tablas.** Medium no reconstruye tablas al pegar Markdown: aparecen como texto corrido.
Hay que rehacerlas con el botón `+` → *Table*:

- *Registros de divorcio por año y municipios cubiertos* (diez filas). Es la evidencia del primer
  hallazgo; conviene que se lea bien.
- *Duración del matrimonio por año de divorcio* (cinco filas, cuatro columnas).
- *Aporte de la marginación al R²* (tres filas, dos columnas). Es la más rápida de rehacer.
- *Las dos variantes del modelo* (dos filas, tres columnas).
- *Comparación de métodos* (seis filas, cinco métricas). Es la tabla central del artículo.

Capturarlas como imagen es tentador para las tres pequeñas, pero se vuelven ilegibles en móvil y no
se pueden copiar. La tabla nativa de Medium admite seis columnas sin problema.

**2. Los bloques de código** (la serie mensual de 2020, la tabla de deriva y la de desempeño) se
pegan con triple backtick y Enter antes del texto. Medium los trata como bloque `pre`; dales el
formato *Code* si quieres monoespaciado.

## Antes de publicar

- **Revisa la primera persona.** El texto está escrito en tu voz («calculé», «me topé», «lo que me
  interesa defender»). Está pensado para que lo firmes tú; si alguna frase no te suena propia,
  cámbiala.
- **Título y subtítulo.** El actual funciona porque promete el giro (*cuando los datos desmienten la
  hipótesis*). Alternativas más directas: «Lo que aprendí auditando diez años de divorcios en
  Sonora» o «Un modelo que no le gana a una media móvil, y por qué lo publico igual».
- **Etiquetas sugeridas:** `Data Science`, `Machine Learning`, `MLOps`, `Mexico`, `Estadística`.
- **Imagen de portada.** El artículo no lleva figuras. Dos que lo reforzarían: la serie anual de
  divorcios sombreando los años incompletos, y la comparación de error medio contra los baselines.
  Puedo generarlas si las quieres; hoy no están en el repositorio.
- **Enlace al repositorio** al final, tal como está. Un lector de Medium no necesita abrirlo para
  seguir el artículo, y eso es deliberado.

## Una advertencia sobre el tono

El artículo dice explícitamente que el modelo **no gana** en la métrica más citada. Es la decisión
editorial correcta para un texto técnico y es lo que lo hace creíble, pero prepárate para el
comentario de «entonces tu modelo no sirve». La respuesta está en el propio texto: gana en la
pérdida apropiada para conteos, pierde en la que más pesa el municipio grande, y la pregunta queda
abierta para quien tenga mejores datos.

## Publicado

El artículo está publicado y es accesible sin cuenta:

**[Pronóstico mensual de divorcios en el estado de Sonora, México](https://medium.com/@a219222937/pronostico-mensual-de-divorcios-en-el-estado-de-sonora-méxico-c29e8ff34fee)**

El enlace está también en las referencias del `README`, junto al del repositorio, que son los dos
entregables que se comparten con el docente.

### Observación sobre el pegado

Las tablas de Markdown **no** se convierten en tablas al pegar en Medium: la primera quedó como una
lista de viñetas con los campos etiquetados. Se lee, pero no es una tabla. Si quieres corregirlo,
edita el artículo y sustituye cada bloque por una tabla nativa (botón `+` → *Table*).
