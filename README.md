# SOLARCHECK-AGENT

SOLARCHECK-AGENT es un agente de percepción, decisión y recomendación para apoyar la inspección termográfica de plantas solares. A partir de una imagen infrarroja recortada de un módulo fotovoltaico, el agente identifica si presenta una anomalía, la clasifica y recomienda si requiere revisión humana.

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
- Puede existir cierta similitud entre imágenes de entrenamiento y prueba.

Estas características requieren usar particiones estratificadas y métricas robustas ante desbalance.

### Protocolo experimental

- Partición estratificada: 70 % entrenamiento, 15 % validación y 15 % prueba.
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

### Entrenar la línea base inicial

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

El comando usa la semilla `42`, una partición estratificada 70/15/15 y una regresión logística con píxeles en escala de grises como características. Calibra en validación el umbral de anomalía (`1 - P(No-Anomaly)`) para maximizar precisión con recall mínimo de `0.90`, y luego evalúa ese umbral en prueba. El umbral calibrado se guarda junto al clasificador en `outputs/models/`; las métricas se guardan en `outputs/reports/`. `--allow-missing` omite las imágenes ausentes de forma explícita y marca el reporte como preliminar; sus métricas no se deben comparar con los umbrales finales del Hito 1.

Si la extracción del archivo comprimido creó una carpeta `InfraredSolarModules` anidada, usa esa ruta como `--data-dir`, por ejemplo `data\raw\InfraredSolarModules\InfraredSolarModules`.

### Inferencia por lotes

La herramienta acepta JPG, JPEG o PNG térmicos con **un solo módulo recortado por archivo**. Orienta según EXIF, convierte a escala de grises y redimensiona a `24 x 40` para el modelo. Lee el clasificador y el umbral calibrado, ordena primero los casos con alerta y escribe probabilidades, recomendaciones y dimensiones originales en JSON:

```powershell
python -m solarcheck_agent.perception.batch --input-dir data\incoming --output outputs\reports\inference_report.json
```

Para una sola imagen también puedes indicar directamente el archivo:

```powershell
python -m solarcheck_agent.perception.batch --input-image data\incoming\prueba1\101.jpg --output outputs\reports\resultado_101.json
```

`--input-dir` procesa recursivamente las imágenes de una carpeta; `--input-image` procesa un solo archivo. Si la carpeta está vacía o la ruta no existe, el comando indica qué corregir. Cada alerta requiere revisión técnica; los casos sin alerta se recomiendan para la inspección rutinaria. El reporte incluye `real_world_validation: false`: redimensionar hace compatible la entrada, pero no valida el modelo con cámaras reales. Las imágenes térmicas RGB se convierten a luminancia, lo que no recupera temperaturas radiométricas y puede dar resultados poco fiables. Las imágenes aéreas con varios módulos aún requieren detección/recorte. Esta salida no genera una ruta geográfica ni reemplaza la decisión del técnico.
