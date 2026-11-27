# SOLARCHECK-AGENT

SOLARCHECK-AGENT es un agente de percepción, decisión y recomendación para apoyar la inspección termográfica de plantas solares. A partir de una imagen infrarroja recortada de un módulo fotovoltaico, el agente identifica si presenta una anomalía, la clasifica y recomienda si requiere revisión humana.

## Seguimiento del proyecto

- [Hito 2 - Avance](docs/hito-2-avance.md)
- [Hito 3 - Informe final IEEE](docs/hito-3-informe-ieee.md)
- [Bitácora IA](docs/bitacora-ia.md)
- [Presentación del proyecto en PDF](docs/presentacion-proyecto.pdf)

## Hito 1: propuesta

### Problema y usuario

La inspección termográfica aérea permite encontrar fallas en plantas solares, pero la revisión manual de todas las imágenes exige tiempo experto. El usuario objetivo es el analista o técnico de operación y mantenimiento (O&M) que recibe lotes de imágenes y debe priorizar los módulos que conviene inspeccionar o reparar primero.

El problema a resolver es: dada la imagen infrarroja de un módulo, determinar si presenta una anomalía y clasificar su tipo, de modo que los casos prioritarios sean revisados antes que la totalidad de la planta.

### Ruta elegida

El sistema seguirá el ciclo percepción-decisión-recomendación:

- **Percepción:** imagen infrarroja recortada de un módulo con resolución original de `24 x 40` píxeles.
- **Decisión:** clasificador supervisado de 12 clases: 11 tipos de anomalía y `No-Anomaly`. Como punto inicial se evaluarán aprendizaje por transferencia o una CNN pequeña, junto con pesos por clase o remuestreo.
- **Acción:** clase predicha, confianza asociada y recomendación de revisar o no revisar. Las predicciones de baja confianza se enviarán a revisión humana.

### Datos

Se utilizará el conjunto **InfraredSolarModules** de Raptor Maps, distribuido bajo licencia MIT:

- 20 000 imágenes infrarrojas de `24 x 40` píxeles.
- 12 clases.
- Metadatos en `module_metadata.json`.
- Tamaño aproximado: 81,9 MB.
- Fuente: [https://github.com/RaptorMaps/InfraredSolarModules](https://github.com/RaptorMaps/InfraredSolarModules)

Referencia: Millendorf, Obropta y Vadhavkar, *Infrared Solar Module Dataset for Anomaly Detection*, ICLR 2020 AI for Earth Sciences.

#### Limitaciones conocidas

- Aproximadamente 50 % de las imágenes pertenecen a `No-Anomaly`.
- Las clases minoritarias incluyen `Diode-Multi`, `Soiling`, `Hot-Spot-Multi` y `Hot-Spot`.
- La resolución original varía entre 3 y 15 cm por píxel.
- El conjunto no incluye identificadores de planta o módulo.
- Puede existir similitud entre imágenes y etiquetas inconsistentes en copias idénticas.

Estas características requieren usar particiones estratificadas y métricas robustas ante desbalance.

### Protocolo experimental

- Partición estratificada y agrupada por hash exacto, aproximadamente 70 % entrenamiento, 15 % validación y 15 % prueba. Las copias idénticas permanecen en una sola partición.
- El entrenamiento informa copias idénticas con clases distintas; no corrige esas etiquetas automáticamente.
- Semilla fija para reproducibilidad.
- El conjunto de prueba se utilizará una sola vez, al finalizar la selección y el ajuste de modelos.

#### Líneas base fijadas antes de experimentar

1. Clase mayoritaria: exactitud aproximada de 50 % y F1 macro aproximado de 0,06.
2. Modelo clásico con características HOG o de intensidad y regresión logística o random forest.

#### Métricas

- F1 macro como métrica principal.
- Recall por clase.
- Exactitud balanceada.
- Para la tarea binaria anomalía frente a sano:
  - Recall.
  - Precisión.

### Umbral de éxito

Los siguientes criterios se fijan antes de experimentar y no se modificarán según los resultados:

- F1 macro mayor o igual a 0,60 en prueba y al menos 10 puntos por encima de la mejor línea base.
- Recall binario de anomalía mayor o igual a 0,90 y precisión binaria mayor o igual a 0,85.
- Ninguna clase con recall menor a 0,30.

Si no se cumplen, el resultado se reportará tal cual sin modificar los umbrales.

## Estructura del proyecto

```text
.
├── configs/                    # Configuración de experimentos y umbrales
├── data/
│   ├── raw/                    # Datos originales, sin modificar
│   ├── interim/                # Datos temporales durante el procesamiento
│   └── processed/              # Datos listos para entrenamiento y evaluación
├── notebooks/                  # Exploración y experimentos
├── outputs/
│   ├── models/                 # Modelos entrenados y checkpoints
│   └── reports/                # Métricas, gráficos y resultados
├── scripts/                    # Puntos de entrada para tareas reproducibles
├── src/solarcheck_agent/
│   ├── agent/                  # Orquestación del flujo del agente
│   ├── data/                   # Carga, validación y preparación de datos
│   ├── decision/               # Clasificación final y umbrales de confianza
│   ├── evaluation/             # Particiones y métricas de evaluación
│   ├── models/                 # Modelos y líneas base
│   ├── perception/             # Preprocesamiento e inferencia sobre imágenes
│   ├── recommendation/         # Priorización y recomendaciones de inspección
│   └── training/               # Entrenamiento y selección de modelos
└── tests/
    ├── integration/            # Pruebas del flujo entre componentes
    └── unit/                   # Pruebas aisladas de cada componente
```

El código de producción vive en `src/solarcheck_agent/`; los experimentos exploratorios no deben sustituir las rutinas reproducibles de `scripts/` y `training/`. Los datos y artefactos generados se mantienen fuera del control de versiones.

### Entrenar y comparar modelos

Instala el proyecto y sus dependencias en un entorno virtual:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

Con el dataset completo, ejecuta:

```powershell
solarcheck-train --data-dir data\raw\InfraredSolarModules
```

Si faltan imágenes y quieres generar únicamente un resultado preliminar:

```powershell
solarcheck-train --data-dir data\raw\InfraredSolarModules --allow-missing
```

El comando usa la semilla `42` y una partición estratificada, agrupada por hash exacto y aproximadamente 70/15/15 para comparar regresión logística sobre píxeles, HOG + SVM lineal y CNN con distintas intensidades de ponderación de clases, aumentos térmicos moderados y una arquitectura residual. Selecciona por F1 macro de validación, calibra el umbral de anomalía (`1 - P(No-Anomaly)`) del ganador para maximizar precisión con recall mínimo de `0.90`, y evalúa en prueba únicamente el modelo seleccionado. El clasificador y su umbral se guardan en `outputs/models/solarcheck_model.joblib`; las métricas, tamaños de partición y conteos de duplicados se guardan en `outputs/reports/model_comparison_report.json`. `--allow-missing` omite las imágenes ausentes de forma explícita y marca el reporte como preliminar; sus métricas no se deben comparar con los umbrales finales del Hito 1.

La CNN residual se probó como candidato experimental, sin sustituir el modelo predeterminado. Para reproducir esa comparación y guardar salidas separadas:

```powershell
python -m solarcheck_agent.training.train --data-dir data\raw\InfraredSolarModules\InfraredSolarModules --model-output outputs\models\solarcheck_model_grouped_augmented_v2.joblib --report-output outputs\reports\model_comparison_grouped_augmented_v2.json
```

En esta ejecución, la CNN residual obtuvo F1 macro de `0.605` en prueba; la precisión/recall de la decisión binaria con umbral calibrado en validación fue `0.915`/`0.891`. El recall mínimo por clase fue `0.188` (Soiling; Cell-Multi: `0.281`). Por tanto, aún no cumple el Hito 1 (F1 macro ≥ `0.60`, precisión ≥ `0.85`, recall binario ≥ `0.90` y recall mínimo por clase ≥ `0.30`). Es una evaluación interna: el mismo conjunto de prueba ya se había consultado en una comparación previa y seis grupos de duplicados tienen etiquetas contradictorias. Se necesitan datos independientes de campo antes de considerar el modelo validado o promoverlo.

Si la extracción del archivo comprimido creó una carpeta `InfraredSolarModules` anidada, usa esa ruta como `--data-dir`, por ejemplo `data\raw\InfraredSolarModules\InfraredSolarModules`.

### Inferencia por lotes

La herramienta acepta JPG, JPEG o PNG térmicos con **un solo módulo recortado por archivo**. Orienta según EXIF, convierte a escala de grises y redimensiona a `24 x 40` para el modelo. Lee el clasificador y el umbral calibrado, ordena primero los casos con alerta y escribe un JSON detallado y una cola CSV para O&M:

```powershell
python -m solarcheck_agent.perception.batch --input-dir data\incoming --output outputs\reports\inference_report.json
```

Para una sola imagen también puedes indicar directamente el archivo:

```powershell
python -m solarcheck_agent.perception.batch --input-image data\incoming\prueba1\101.jpg --output outputs\reports\resultado_101.json
```

`--input-dir` procesa recursivamente las imágenes de una carpeta; `--input-image` procesa un solo archivo. Además del JSON, se crea automáticamente un CSV con el mismo nombre base y separador `;`, compatible con hojas de cálculo regionales. Incluye orden de inspección, referencia provisional basada en el nombre del archivo, ubicación vacía para completar en campo, clase sugerida, probabilidades, motivo y recomendación. El CSV también incorpora un ID único de predicción, la versión del modelo y campos editables para registrar el resultado técnico. La prioridad solo determina qué revisar primero según el umbral; no representa severidad técnica. Si la carpeta está vacía o la ruta no existe, el comando indica qué corregir. Cada alerta requiere revisión técnica; los casos sin alerta se recomiendan para la inspección rutinaria. El reporte incluye `real_world_validation: false`: redimensionar hace compatible la entrada, pero no valida el modelo con cámaras reales. Las imágenes térmicas RGB se convierten a luminancia, lo que no recupera temperaturas radiométricas y puede dar resultados poco fiables. Las imágenes aéreas con varios módulos aún requieren detección/recorte. Esta salida no genera una ruta geográfica ni reemplaza la decisión del técnico.

### Registrar y evaluar retroalimentación de campo

Después de que el técnico inspeccione una imagen, completa en el CSV de O&M:

- `Resultado de campo`: `Anomalía`, `Sin anomalía` o `No concluyente`. Déjalo como `Pendiente` mientras no se haya inspeccionado.
- `Clase confirmada`: clase real observada, obligatoria para evaluar clasificación multiclase de anomalías y para agregarlas al entrenamiento. Usa una etiqueta exacta del modelo (`Cell`, `Cell-Multi`, `Cracking`, `Diode`, `Diode-Multi`, `Hot-Spot`, `Hot-Spot-Multi`, `Offline-Module`, `Shadowing`, `Soiling`, `Vegetation`); para un módulo sano se usa `No-Anomaly`. Para métricas binarias basta con completar `Resultado de campo`.
- `Observaciones`, `Revisor` y `Fecha de revisión`: campos opcionales para trazabilidad.

El evaluador excluye pendientes e inconclusos de las métricas, calcula precisión/recall/F1 binarios y, cuando hay clases confirmadas, exactitud/F1 macro multiclase. Los resultados se agrupan por versión del modelo para comparar futuras versiones. Puedes evaluar uno o varios CSV juntos:

```powershell
solarcheck-feedback --input-csv outputs\reports\inference_report.csv outputs\reports\informe_campo_2.csv --output outputs\reports\validacion_campo.json
```

Conserva los CSV completados y el JSON como registro de campo. Para incluir después las imágenes con revisión concluyente en el entrenamiento de una nueva versión, indica también la carpeta raíz que contiene las imágenes:

```powershell
solarcheck-train --data-dir data\raw\InfraredSolarModules\InfraredSolarModules --field-feedback-csv outputs\reports\inference_report.csv --field-images-dir data\incoming
```

Solo se agregan al entrenamiento las filas `Anomalía`/`Sin anomalía`; `Pendiente` y `No concluyente` se excluyen. Para anomalías se exige una `Clase confirmada` válida. Las imágenes de campo se incorporan solo al conjunto de entrenamiento; validación y prueba permanecen en la partición del dataset base. No uses las mismas imágenes de campo de entrenamiento para medir el desempeño de esa versión.

### Asociar ubicaciones de una planta

Para enriquecer la cola de O&M con una cuadrícula, copia [module_locations_template.csv](../configs/module_locations_template.csv), conserva el separador `;` y completa una fila por imagen. `imagen` debe coincidir con la ruta relativa que aparece en el reporte; `fila` y `columna` son obligatorias y `bloque` es opcional. No se infieren ubicaciones faltantes.

```csv
imagen;fila;columna;bloque
prueba1/101.jpg;A;4;Norte
```

Pasa el archivo al comando de inferencia:

```powershell
python -m solarcheck_agent.perception.batch --input-dir data\incoming --locations configs\module_locations.csv --output outputs\reports\cola_om.json
```

El JSON y CSV indicarán cuántas imágenes encontraron ubicación; las demás quedarán sin ubicación. Este paso solo asocia paneles a fila/columna y mantiene el orden de prioridad; no calcula todavía un recorrido ni distancias.

#### Asistente visual para completar la cuadrícula

Abre [grid_mapper.html](../tools/grid_mapper.html) directamente en Edge o Chrome. Si las imágenes están en `data\incoming\prueba1`, selecciona esa carpeta; el CSV conservará referencias como `prueba1/101.jpg`, que coinciden al ejecutar inferencia sobre `data\incoming`. Si las imágenes están directamente en `data\incoming`, selecciónalas como archivos individuales. Define las filas y columnas del plano y el origen de numeración. Genera la cuadrícula; luego selecciona una miniatura y una celda, o arrastra la imagen a su celda. Descarga el CSV y guárdalo como `configs\module_locations.csv` antes de correr la inferencia.

El asistente solo facilita el registro visual: la persona debe conocer la posición física de cada panel en el plano. No puede deducir esa posición de recortes aislados. Las imágenes permanecen en el navegador y no se envían a ningún servicio.
