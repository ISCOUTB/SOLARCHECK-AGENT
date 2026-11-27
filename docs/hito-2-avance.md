# Hito 2 - Avance

**Corte del informe:** 26 de noviembre de 2026  
**Estado general:** datos y conocimiento preparados; línea base ejecutada; primer resultado experimental documentado. El Hito 1 de rendimiento todavía no está completo.

## Resumen

La base de datos InfraredSolarModules está cargada y el flujo reproducible de comparación entrena varias líneas base y CNN. La partición actual mantiene juntas las imágenes exactamente duplicadas para reducir fuga de datos. En el experimento más reciente, la CNN residual superó el umbral de F1 macro, pero no alcanzó el recall binario ni el recall mínimo por clase exigidos. El modelo se conserva como experimental y no reemplaza el modelo predeterminado.

## Datos y conocimiento listos

- **Dataset:** InfraredSolarModules, 20 000 de 20 000 imágenes cargadas, 12 clases.
- **Entrada del modelo:** imágenes térmicas de módulo individual preprocesadas a `24 x 40`.
- **Partición agrupada:** 14 000 imágenes de entrenamiento, 3 000 de validación y 3 000 de prueba; semilla `42`.
- **Control de duplicados:** 22 grupos de duplicados exactos; 6 grupos contienen etiquetas distintas. Esos conflictos se conservan y se reportan, no se corrigen automáticamente.
- **Desbalance:** `No-Anomaly` representa 10 000 imágenes; las clases `Soiling` y `Diode-Multi` tienen 204 y 175, respectivamente.
- **Conocimiento operativo:** el sistema clasifica 11 tipos de anomalía y `No-Anomaly`; la alerta binaria usa `1 - P(No-Anomaly)` y requiere revisión técnica.

| Clase | Imágenes |
|---|---:|
| Cell | 1 877 |
| Cell-Multi | 1 288 |
| Cracking | 940 |
| Diode | 1 499 |
| Diode-Multi | 175 |
| Hot-Spot | 249 |
| Hot-Spot-Multi | 246 |
| No-Anomaly | 10 000 |
| Offline-Module | 827 |
| Shadowing | 1 056 |
| Soiling | 204 |
| Vegetation | 1 639 |
| **Total** | **20 000** |

## Línea base ejecutada

Los siguientes valores son F1 macro sobre **validación** en la comparación agrupada v2. La selección del candidato se hizo con esa partición, no con la prueba.

| Candidato | F1 macro de validación |
|---|---:|
| Regresión logística sobre píxeles | 0.2261 |
| HOG + SVM lineal | 0.2162 |
| CNN pequeña | 0.4353 |
| CNN con aumentos y pesos inversos | 0.4277 |
| CNN con aumentos y pesos moderados | 0.4764 |
| CNN con aumentos y ponderación 0.7 | 0.5165 |
| **CNN residual con aumentos** | **0.5618** |

La línea base está operativa y se ejecutó sobre el dataset completo; no hay un proceso de entrenamiento en curso.

## Primer resultado registrado

El candidato elegido por F1 macro de validación fue `cnn_residual_augmented`. Su evaluación registrada en la partición de prueba fue:

| Métrica | Resultado | Umbral del Hito 1 | Estado |
|---|---:|---:|---|
| F1 macro | 0.6053 | ≥ 0.60 | Cumple |
| Precisión binaria O&M | 0.9151 | ≥ 0.85 | Cumple |
| Recall binario O&M | 0.8913 | ≥ 0.90 | No cumple |
| Recall por clase mínimo | 0.1875 (Soiling) | ≥ 0.30 | No cumple |
| Recall de Cell-Multi | 0.2813 | ≥ 0.30 | No cumple |

El umbral binario seleccionado en validación fue aproximadamente `0.6996`. El recall de decisión binaria en prueba queda por debajo de la meta; no se reajustó el umbral usando la prueba. Además, el margen de F1 sobre la mejor línea base **en prueba** no está confirmado, porque solo se evaluó en prueba al candidato seleccionado.

### Artefactos y reproducción

- Modelo experimental: [`solarcheck_model_grouped_augmented_v2.joblib`](../outputs/models/solarcheck_model_grouped_augmented_v2.joblib).
- Reporte de métricas: [`model_comparison_grouped_augmented_v2.json`](../outputs/reports/model_comparison_grouped_augmented_v2.json).
- Código del entrenamiento: [`comparison.py`](../src/solarcheck_agent/training/comparison.py) y [`cnn.py`](../src/solarcheck_agent/training/cnn.py).

Para repetir el experimento sin sobrescribir el modelo predeterminado:

```powershell
python -m solarcheck_agent.training.train --data-dir data\raw\InfraredSolarModules\InfraredSolarModules --model-output outputs\models\solarcheck_model_grouped_augmented_v2.joblib --report-output outputs\reports\model_comparison_grouped_augmented_v2.json
```

Los artefactos generados en `outputs/` se mantienen fuera del control de versiones según la configuración del proyecto; este informe documenta en el repositorio las métricas obtenidas.

## Limitaciones y siguientes pasos

1. Revisar los seis grupos de duplicados con etiquetas contradictorias con conocimiento experto; no cambiar etiquetas automáticamente.
2. Priorizar más ejemplos confirmados de `Soiling` y `Cell-Multi`.
3. Ajustar candidatos y umbrales usando validación, sin seleccionar modelos con los resultados de prueba.
4. Evaluar la versión candidata en una partición nueva o datos de campo independientes y recopilar confirmaciones reales de técnicos.
5. No promover la CNN residual a modelo predeterminado hasta cumplir los criterios y completar esa validación.

La prueba actual es una medición interna, no una validación independiente de campo: este mismo conjunto ya se había consultado en una comparación previa y existen grupos con etiquetas contradictorias.
