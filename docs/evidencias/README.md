# Evidencias de la ejecución

Esta carpeta guarda una **instantánea** de los reportes que genera el pipeline, para que las
evidencias se puedan revisar sin ejecutar nada. `artifacts/` está en `.gitignore` (es salida del
pipeline), así que sin esta copia los reportes solo existirían en la máquina de quien lo corrió y en
los artefactos de CI, que caducan.

**Estos archivos no se editan a mano.** Se copian de `artifacts/reports/` después de una corrida.

## Qué prueba cada archivo

| Archivo | Etapa de MLOps | Qué muestra |
|---|---|---|
| `validation.json` | Validación de datos | 25 reglas de calidad, con severidad y porcentaje; 0 errores, 6 advertencias y la ventana utilizable detectada (2020-2024) con el motivo de cada año excluido |
| `metrics.md` | Experimentación y evaluación | La ablación completa contra los cuatro baselines, la tabla entrenamiento/prueba, la validación con origen móvil y los coeficientes con su razón de incidencia |
| `metrics.json` | Evaluación | Los mismos resultados en formato legible por máquina, más el desagregado por municipio y por mes |
| `coeficientes.csv` | Interpretabilidad | Efecto estimado de cada variable sobre el número esperado de divorcios |
| `drift.json` | Monitoreo de deriva | PSI y KS por variable contra el perfil de entrenamiento; veredicto `sin_deriva` |
| `performance.json` | Monitoreo del desempeño | Pronósticos conciliados contra el conteo real, con el MAE observado frente al de referencia |
| `pronostico_siguiente_mes.csv` | Despliegue | La salida del modelo en producción: un pronóstico por municipio |

Las respuestas reales del servicio en ejecución están en [`api/`](api/): los ocho endpoints
consultados, con el estado HTTP y el cuerpo que devolvió cada uno.

## De qué corrida vienen

La instantánea corresponde a la corrida cuyo `run_id` aparece en `metrics.json` y en
`performance.json`. La huella del panel está en `metrics.json`; el commit está en el historial de
git inmediatamente anterior al que añadió esta carpeta.

## Cómo regenerarlas

Desde la raíz del repositorio, después de `divorcios-train` y los monitoreos:

```bash
make evidencias
```

O a mano, en cualquier shell:

```bash
cp artifacts/reports/{validation.json,metrics.md,metrics.json,drift.json,performance.json,coeficientes.csv,pronostico_siguiente_mes.csv} docs/evidencias/
```

```powershell
Copy-Item artifacts\reports\validation.json, artifacts\reports\metrics.md, `
  artifacts\reports\metrics.json, artifacts\reports\drift.json, `
  artifacts\reports\performance.json, artifacts\reports\coeficientes.csv, `
  artifacts\reports\pronostico_siguiente_mes.csv docs\evidencias\
```

El `Dockerfile` y el CI producen los mismos archivos dentro del contenedor, con las mismas cifras
(verificado: el panel es byte-idéntico entre Windows y Linux).
