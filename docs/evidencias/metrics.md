# Métricas del modelo

- Generado: 2026-12-05T03:02:02.398637+00:00
- Variante servida: `poisson_glm_ef`
- Huella de configuración: `9a23570ef781cc77`
- Commit: `287d0ad310cc13f44c1edd1817a2931d77625c16`
- Ventana: 2021-02 a 2024-12

## Ablación: modelo contra baselines (conjunto de prueba)

| metodo | n | mae | rmse | smape | sesgo | dev_poisson | media_real | media_pred |
|---|---|---|---|---|---|---|---|---|
| media_movil_6 | 864 | 2.0095 | 6.3530 | 85.3300 | -0.4149 | 2.3296 | 7.8540 | 7.4390 |
| media_movil_3 | 864 | 2.1134 | 6.8699 | 71.9500 | -0.3519 | 4.1019 | 7.8540 | 7.5020 |
| modelo_poisson_glm_ef | 864 | 2.1498 | 7.5114 | 117.4900 | -0.5146 | 1.4201 | 7.8540 | 7.3400 |
| ingenuo_ultimo_mes | 864 | 2.5799 | 8.7513 | 59.9300 | -0.2326 | 8.4482 | 7.8540 | 7.6220 |
| modelo_poisson_glm | 864 | 2.7260 | 9.0589 | 118.0000 | -0.9304 | 2.2344 | 7.8540 | 6.9240 |
| ingenuo_estacional | 864 | 2.7662 | 7.4265 | 63.7500 | -0.5278 | 7.8778 | 7.8540 | 7.3260 |

Mejor baseline: `media_movil_6` — mejora de MAE del modelo: -6.98%.

## Entrenamiento vs prueba (variante servida)

| metrica | train | test |
|---|---|---|
| n | 2520.0000 | 864.0000 |
| mae | 1.6296 | 2.1498 |
| rmse | 3.7678 | 7.5114 |
| smape | 117.2200 | 117.4900 |
| sesgo | 0.0000 | -0.5146 |
| dev_poisson | 1.0972 | 1.4201 |
| media_real | 7.0150 | 7.8540 |
| media_pred | 7.0150 | 7.3400 |

## Validación con origen móvil

| fold | desde | hasta | n_train | n_test | mae_modelo | mae_baseline | smape_modelo | smape_baseline |
|---|---|---|---|---|---|---|---|---|
| 1 | 2023-01 | 2023-12 | 1656 | 864 | 2.2006 | 2.1688 | 119.3900 | 88.9900 |
| 2 | 2022-01 | 2022-12 | 792 | 864 | 5.1216 | 1.7741 | 120.2900 | 87.0300 |

## Coeficientes (razón de incidencia por unidad)

| variable | coef_estandarizado | coef_por_unidad | razon_incidencia |
|---|---|---|---|
| mat_roll6 | 0.0820 | 0.0018 | 1.0018 |
| y_roll12 | 0.0714 | 0.0043 | 1.0043 |
| mat_lag3 | -0.0567 | -0.0012 | 0.9988 |
| y_lag12 | -0.0476 | -0.0030 | 0.9970 |
| mat_lag1 | -0.0452 | -0.0009 | 0.9991 |
| mes_sin | 0.0450 | 0.0627 | 1.0647 |
| y_lag3 | 0.0342 | 0.0019 | 1.0019 |
| y_lag2 | -0.0337 | -0.0018 | 0.9982 |
| mes_cos | -0.0326 | -0.0468 | 0.9542 |
| mat_roll3 | -0.0281 | -0.0006 | 0.9994 |
| mat_roll12 | 0.0264 | 0.0006 | 1.0006 |
| covid | -0.0243 | -0.0512 | 0.9500 |
| mat_lag2 | 0.0212 | 0.0004 | 1.0004 |
| y_roll6 | -0.0142 | -0.0008 | 0.9992 |
| t | 0.0121 | 0.0012 | 1.0012 |

La razón de incidencia es el factor multiplicativo sobre el número esperado de divorcios por cada unidad adicional de la variable, con el resto constante.
