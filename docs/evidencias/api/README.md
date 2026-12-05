# Evidencia del modelo desplegado

Respuestas **reales** del servicio en ejecución. No están escritas a mano: las capturó un script que
levantó la API y consultó cada endpoint, y luego se guardó su respuesta tal cual.

- Modelo servido: `20261205T030202-c5a9751c` (variante con efectos fijos por municipio)
- Capturadas el 2026-12-05
- Servicio levantado en local con `divorcios-serve`; la misma imagen se ejecuta en el contenedor

| Archivo | Endpoint | Qué prueba |
|---|---|---|
| `health.json` | `GET /health` | El servicio está vivo y declara qué modelo atiende: `run_id`, tipo y huella de configuración |
| `modelo.json` | `GET /modelo` | Los metadatos del modelo en producción: 20 variables de entrada, hiperparámetros, partición y métricas de prueba |
| `pronostico.json` | `GET /pronostico?limite=5` | El pronóstico del siguiente mes por municipio, con el total estatal y los cinco municipios de mayor volumen |
| `pronostico_hermosillo.json` | `GET /pronostico/26030` | La consulta de un municipio concreto |
| `predecir.json` | `POST /predecir` | Una predicción puntual con el vector real de variables; incluye la solicitud enviada y el estado HTTP 200 |
| `predecir_incompleto.json` | `POST /predecir` | La validación de entrada: si falta una variable, responde 422 con el nombre de la que falta |
| `deriva.json` | `GET /deriva` | El monitoreo de deriva: PSI y KS por variable y el veredicto |
| `desempeno.json` | `GET /desempeno` | El monitoreo del desempeño: pronósticos conciliados contra el conteo real |

## Cómo regenerarlas

Con el servicio levantado (`divorcios-serve`), ejecutar la captura desde la raíz del repositorio. El
script consulta cada endpoint y escribe un archivo por respuesta.

## Por qué así y no capturas de pantalla

Una captura muestra que la pantalla existió; estos archivos muestran **qué respondió** el servicio,
byte por byte, y se pueden comparar con los reportes del pipeline. Además sobreviven al paso del
tiempo y no dependen de la resolución de quien los mire.
