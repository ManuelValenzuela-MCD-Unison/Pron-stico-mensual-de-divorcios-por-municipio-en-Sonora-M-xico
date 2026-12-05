# Notas para publicar en Medium

Este documento **no forma parte del artículo**. Es la lista de comprobación para pasarlo a Medium.

## Qué pegar

Solo el contenido de [`03-articulo-medium.md`](03-articulo-medium.md), desde el título hasta las
referencias. Ese archivo está escrito para un lector que **no tiene el repositorio delante**: no
menciona rutas, comandos ni nombres de archivo internos. El repositorio aparece una sola vez, al
final, como enlace opcional.

## Lo que hay que rehacer a mano

**1. Las dos tablas.** Medium no reconstruye tablas al pegar Markdown: aparecen como texto corrido.
Son solo dos:

- *Registros de divorcio por año y municipios cubiertos* (diez filas). Es la evidencia del primer
  hallazgo; conviene que se lea bien.
- *Comparación de métodos* (seis filas, cinco métricas). Es la tabla central del artículo.

En el editor de Medium se insertan con el botón `+` → *Table*. Si prefieres, puedes capturarlas como
imagen, pero se vuelven ilegibles en móvil. Mejor la tabla nativa.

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

## Después de publicar

Pásame el enlace y lo añado a la sección de referencias del `README`, que es el último lugar donde
falta.
