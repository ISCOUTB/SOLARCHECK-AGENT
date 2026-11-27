# Bitácora IA

Registro de aportes de IA, decisiones técnicas, resultados y límites conocidos durante el desarrollo de SOLARCHECK-AGENT. Las primeras entradas se reconstruyeron a partir del historial disponible; no se asignan fechas históricas que no pudieron verificarse.

## Entrada 01 - Definición del problema y estructura

**Fecha:**  2026-11-26  
**Objetivo:** convertir la propuesta en un flujo de agente desarrollable.

- **Aporte de IA:** ayudó a organizar percepción, decisión y recomendación para inspección O&M, e identificó los datos y componentes de software necesarios.
- **Resultado:** se definieron 12 clases, el preprocesamiento de imágenes de módulo y una estructura de proyecto con entrenamiento, inferencia, evaluación y recomendación.
- **Decisión y supervisión humana:** el agente apoya la priorización; la decisión técnica de campo sigue correspondiendo al personal de O&M.

## Entrada 02 - Preparación de datos y primera línea base

**Fecha:** 2026-11-26.  
**Objetivo:** comprobar que el dataset y el flujo de entrenamiento permiten producir un primer clasificador.

- **Aporte de IA:** ayudó a implementar carga y preprocesamiento, comparación de modelos y métricas para clasificación desbalanceada.
- **Resultado:** se ejecutaron regresión logística sobre píxeles, HOG + SVM y CNN; la primera CNN obtuvo F1 macro de validación 0.356 en una iteración inicial. Ese resultado no alcanzó los objetivos y no se compara directamente con la partición agrupada posterior.
- **Decisión y supervisión humana:** se mantuvo el resultado como línea de referencia, sin presentarlo como modelo listo para producción.

## Entrada 03 - Control de duplicados y partición agrupada

**Fecha:** 2026-11-26.  
**Objetivo:** reducir fuga de información entre entrenamiento, validación y prueba.

- **Aporte de IA:** auditó hashes exactos y propuso mantener las copias idénticas en una sola partición.
- **Resultado:** se detectaron 22 grupos de duplicados exactos, incluidos 6 con etiquetas contradictorias. El protocolo actual separa por grupos y advierte sobre los conflictos.
- **Límite:** los hashes detectan copias byte a byte; no detectan imágenes casi idénticas ni corrigen errores de etiqueta.
- **Decisión y supervisión humana:** no se corrigieron ni eliminaron etiquetas conflictivas sin revisión experta.

## Entrada 04 - CNN residual y resultado de Hito 2

**Fecha:** 2026-11-26.  
**Objetivo:** mejorar las métricas con el conjunto agrupado y mantener separado el modelo experimental.

- **Aporte de IA:** incorporó una variante de CNN residual y comparó ponderaciones de clase con selección basada en F1 macro de validación.
- **Resultado:** ganó `cnn_residual_augmented`; F1 macro de prueba `0.6053`, precisión binaria `0.9151`, recall binario `0.8913`. El recall mínimo por clase fue `0.1875` en Soiling y `0.2813` en Cell-Multi.
- **Artefactos:** modelo y reporte v2 guardados en `outputs/models/` y `outputs/reports/`; se ejecutó inferencia de lote sobre 760 imágenes como verificación funcional.
- **Decisión y supervisión humana:** el resultado no cumple todos los criterios del Hito 1; el modelo permanece experimental y no sustituye al predeterminado.
- **Límites:** la prueba ya se había consultado en una comparación previa; no hay confirmaciones reales de técnicos ni validación independiente de campo. No se usó la prueba para ajustar el umbral.

## Entrada 05 - Preparación de la entrega final

**Fecha:** 2026-11-27.
**Objetivo:** organizar los resultados del proyecto en un informe académico y comprobar que la entrega distingue entre rendimiento interno y validación de campo.

- **Aporte de IA:** ayudó a estructurar el informe en formato IEEE, reunir evidencia del repositorio y extraer diez errores reproducibles de la partición de prueba.
- **Resultado:** se documentaron el problema, PEAS, datos, técnica, criterios fijados, métricas, errores, IA responsable, instrucciones del prototipo y referencias.
- **Decisión y supervisión humana:** el usuario eligió IEEE y pidió dejar editables los campos de autor y afiliación, porque la plantilla adjunta era IET. Las hipótesis de causa para cada error se presentan como hipótesis por verificar, no como causas observadas.
- **Límites:** no se realizaron entrevistas, inspecciones de los diez casos por técnicos ni validación de campo; el reporte declara estas limitaciones y no promueve el modelo experimental.

## Principios de registro

- Las métricas se vinculan a su partición (entrenamiento, validación o prueba); no se presentan como comparables si el protocolo cambió.
- La IA puede apoyar el análisis y generar propuestas, pero no confirmar diagnósticos de campo ni resolver etiquetas contradictorias por sí sola.
- Los datos y artefactos generados no se incorporan al control de versiones salvo decisión explícita del responsable del proyecto.
