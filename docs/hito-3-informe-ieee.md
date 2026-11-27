# SOLARCHECK-AGENT: Clasificación y Priorización de Anomalías Termográficas en Módulos Fotovoltaicos

**Daniel Olmedo Méndez** -
**Juan Villa Rhenalss**  
**Ing. De Sistemas y Computación, Universiad tecnologica de Bolivar, Cartagena-Colombia**  
**dolmedo@utb.edu.co**



## Resumen

Se presenta SOLARCHECK-AGENT, un prototipo de apoyo a la inspección de módulos fotovoltaicos que clasifica imágenes termográficas en 12 clases y prioriza casos para revisión de operación y mantenimiento (O&M). Se utilizó InfraredSolarModules, con 20 000 imágenes, y una partición estratificada agrupada por hash exacto (14 000/3 000/3 000 para entrenamiento/validación/prueba). Se compararon una regresión logística sobre intensidad de píxeles, HOG con SVM lineal y varias CNN. La CNN residual fue seleccionada exclusivamente por F1 macro de validación (0,5618). En la prueba interna obtuvo F1 macro 0,6053 y, con el umbral calibrado en validación, precisión binaria 0,9151 y recall 0,8913. El recall mínimo por clase fue 0,1875 (Soiling). Por ello, no se satisfacen todos los criterios fijados antes de experimentar. El prototipo procesa lotes, ordena las alertas y prepara resultados para revisión O&M, ubicación manual y retroalimentación técnica. El resultado demuestra viabilidad funcional, no validación operacional: el conjunto de prueba ya se había consultado en una comparación previa y aún no hay confirmaciones de técnicos ni datos independientes de campo.

**Palabras clave—** energía fotovoltaica, termografía infrarroja, clasificación de imágenes, redes neuronales convolucionales, mantenimiento predictivo, IA responsable.

## I. Introducción

Las plantas solares utilizan inspecciones termográficas para localizar módulos que podrían requerir diagnóstico. La revisión manual de grandes lotes de imágenes demanda atención especializada; el usuario previsto de este proyecto es el técnico o analista de O&M que recibe esas imágenes y debe decidir cuáles revisar primero. Esta necesidad se plantea como el caso de uso del proyecto, no como una conclusión de entrevistas: no se realizaron entrevistas ni un piloto con una planta. El conjunto InfraredSolarModules documenta la escasez de imágenes infrarrojas públicas etiquetadas y propone facilitar investigación aplicable a la industria solar [1], [2].

La solución propuesta procesa imágenes de un módulo por archivo, sugiere una clase y una decisión binaria de anomalía, ordena las alertas para revisión y genera archivos para el flujo de O&M. No sustituye una inspección eléctrica o térmica, ni recomienda reparaciones autónomas. La prioridad es una regla de revisión, no una estimación calibrada de severidad económica o de seguridad.

## II. Formulación del Problema de IA

El sistema resuelve clasificación supervisada multiclase de imágenes: asigna una de 12 etiquetas (No-Anomaly y 11 clases de anomalía). En paralelo, calcula una puntuación binaria \(s(x)=1-P(\text{No-Anomaly}\mid x)\). La alerta se activa si \(s(x)\) supera el umbral seleccionado en validación. En el modelo experimental, dicho umbral es 0,6996. Cuando hay alerta, la imagen se marca para revisión humana.

### A. Descripción PEAS

- **Medida de desempeño:** F1 macro multiclase, recall por clase, exactitud balanceada, y precisión/recall binarios; operativamente, priorizar casos sin ocultar fallas.
- **Entorno:** imágenes estáticas de módulos fotovoltaicos y flujo de inspección O&M. Es parcialmente observable (la imagen no contiene toda la información eléctrica ni el contexto del sitio), estocástico, episódico y discreto; el prototipo no modifica el entorno físico.
- **Actuadores:** asignar clase sugerida, calcular alerta, ordenar la cola, emitir JSON/CSV y adjuntar una ubicación de cuadrícula proporcionada por el usuario.
- **Sensores/entradas:** archivo JPG/JPEG/PNG, intensidades de píxel, dimensiones y modo de color; opcionalmente, ubicación de módulo y confirmación del técnico.

La formulación PEAS sigue el enfoque de agentes descrito por Russell y Norvig [3]. La ubicación no se infiere automáticamente desde las imágenes: el mapa de cuadrícula se asocia mediante CSV. La retroalimentación técnica se conserva en la cola y solo las etiquetas concluyentes pueden incorporarse a futuras ejecuciones de entrenamiento.

## III. Datos y Preparación

Se empleó InfraredSolarModules, distribuido por Raptor Maps bajo licencia MIT [1], [2]. El conjunto contiene 20 000 imágenes de 24 × 40 píxeles y 12 clases. Sus conteos observados en los metadatos locales se resumen en la Tabla I. La clase No-Anomaly representa la mitad del conjunto; Diode-Multi y Soiling tienen 175 y 204 ejemplos, respectivamente.

**TABLA I — DISTRIBUCIÓN DE CLASES**

| Clase | Imágenes | Clase | Imágenes |
|---|---:|---|---:|
| Cell | 1 877 | Cell-Multi | 1 288 |
| Cracking | 940 | Diode | 1 499 |
| Diode-Multi | 175 | Hot-Spot | 249 |
| Hot-Spot-Multi | 246 | No-Anomaly | 10 000 |
| Offline-Module | 827 | Shadowing | 1 056 |
| Soiling | 204 | Vegetation | 1 639 |
| **Total** | **20 000** | | |

El preprocesamiento convierte a escala de grises, conserva la resolución de 24 × 40 para las imágenes originales y normaliza intensidades dividiendo entre 255. En entradas de otras dimensiones, el prototipo de inferencia redimensiona con interpolación bilineal. Este paso no recupera temperaturas radiométricas a partir de imágenes RGB.

La partición utiliza semilla 42 y separación estratificada agrupada por SHA-256 de los bytes de imagen: 14 000 muestras de entrenamiento, 3 000 de validación y 3 000 de prueba. Se detectaron 22 grupos de duplicados exactos; seis contienen más de una etiqueta. Los grupos permanecen juntos entre particiones, pero las etiquetas conflictivas no se corrigieron automáticamente. El hash exacto no detecta duplicados perceptuales o imágenes reescaladas.

## IV. Técnica y Protocolo Experimental

Se fijó antes de comparar modelos el protocolo y los objetivos siguientes: F1 macro de prueba ≥ 0,60 y al menos 0,10 por encima de la mejor línea base; recall binario ≥ 0,90; precisión binaria ≥ 0,85; y recall ≥ 0,30 en cada clase. No se modificaron estos umbrales tras observar los resultados.

Se compararon regresión logística sobre píxeles, HOG con SVM lineal, CNN pequeña y variantes CNN con aumentos moderados, ponderación de clases y arquitectura residual. Las CNN son apropiadas para aprender patrones espaciales locales; la variante residual utiliza conexiones de salto para facilitar el entrenamiento de redes más profundas [4]. El aumento geométrico y fotométrico moderado y los pesos de clase intentan mitigar variaciones y desbalance, sin sustituir la necesidad de ampliar las clases minoritarias.

La selección se hizo exclusivamente por F1 macro de validación. El umbral binario se seleccionó en validación para maximizar precisión sujeto a recall mínimo 0,90. Solo el modelo seleccionado fue evaluado en prueba en la comparación v2; por tanto, no se reporta una comparación de prueba entre todas las líneas base.

## V. Resultados

La Tabla II reporta F1 macro en **validación** para todos los candidatos. La CNN residual fue seleccionada con 0,5618. La diferencia frente a la línea base logística en validación es 0,3357; esto no reemplaza el requisito de confirmar la ventaja de 0,10 en prueba.

**TABLA II — COMPARACIÓN EN VALIDACIÓN**

| Modelo | F1 macro |
|---|---:|
| Regresión logística sobre píxeles | 0,2261 |
| HOG + SVM lineal | 0,2162 |
| CNN pequeña | 0,4353 |
| CNN aumentada, pesos inversos | 0,4277 |
| CNN aumentada, pesos moderados | 0,4764 |
| CNN aumentada, ponderación 0,7 | 0,5165 |
| **CNN residual aumentada** | **0,5618** |

En prueba, la CNN residual obtuvo F1 macro 0,6053. Con el umbral elegido previamente en validación, la precisión binaria fue 0,9151 y el recall 0,8913 (124 falsos positivos y 163 falsos negativos binarios). El recall mínimo por clase fue 0,1875 para Soiling; Cell-Multi alcanzó 0,2813. Así, F1 macro y precisión binaria alcanzan sus metas, pero el recall binario y el recall mínimo por clase no. El estado correcto es **no cumple todos los criterios**.

Estas cifras son una evaluación interna, no una estimación final independiente: el conjunto de prueba ya se había consultado en una comparación anterior. El reporte v2 registra la partición y las métricas, pero no resuelve ese límite experimental.

## VI. Análisis de Errores

La prueba contiene 715 predicciones multiclase incorrectas entre 3 000 imágenes. A continuación se presentan diez casos reproducibles de esa partición, comparando la etiqueta real con la predicción del modelo. \(P_{\text{pred}}\) representa la probabilidad asignada a la clase predicha, y \(s(x)\), la puntuación de anomalía. Las posibles causas se plantean como hipótesis a partir de las clases involucradas, la baja resolución y el desbalance del conjunto; no han sido confirmadas mediante la revisión de las imágenes ni por técnicos. También es posible que alguna etiqueta de referencia sea incorrecta.

**Diez casos representativos de error**

1. **Imagen 8193 — Soiling → No-Anomaly; falso negativo binario.** P_pred=0,3986 y \(s(x)=0,6014\). **Hipótesis:** por ser una clase minoritaria, una imagen de bajo contraste podría no alcanzar el umbral de alerta.
2. **Imagen 8314 — Soiling → Cell; confusión entre clases.** P_pred=0,3054 y \(s(x)=0,9997\). **Hipótesis:** el patrón térmico podría parecerse al de una anomalía celular. La imagen en escala de grises no conserva información radiométrica que ayude a distinguir ambas clases.
3. **Imagen 4681 — Cell-Multi → Cell; confusión entre subtipos.** P_pred=0,4572 y \(s(x)=0,9992\). **Hipótesis:** con una resolución de 24 × 40 píxeles, la distribución de calor en varias celdas podría parecerse a la de una sola celda.
4. **Imagen 3687 — Cell-Multi → No-Anomaly; falso negativo binario.** P_pred=0,5345 y \(s(x)=0,4655\). **Hipótesis:** el desbalance de clases y una señal térmica poco marcada podrían explicar que la puntuación quede bajo el umbral.
5. **Imagen 14559 — No-Anomaly → Cell; falsa alerta.** \(P_{\text{pred}}=0,3506\) y \(s(x)=0,9999\). **Hipótesis:** una variación térmica normal podría parecer un punto caliente celular.
6. **Imagen 16186 — No-Anomaly → Vegetation; falsa alerta.** P_pred=0,5827 y \(s(x)=1,0000\). **Hipótesis:** un patrón espacial del módulo sano podría parecerse al asociado con vegetación. Conviene revisar tanto la imagen como su etiqueta.
7. **Imagen 270 — Offline-Module → No-Anomaly; falso negativo binario.** P_=0,3476 y \(s(x)=0,6524\). **Hipótesis:** la distribución térmica de la anomalía podría no diferenciarse lo suficiente de la clase sana a esta resolución.
8. **Imagen 2681 — Shadowing → Vegetation; confusión entre clases.** P_pred=0,6871 y \(s(x)=0,9995\). **Hipótesis:** el sombreado y la vegetación pueden producir patrones espaciales parecidos en la imagen.
9. **Imagen 6904 — Hot-Spot → Cell; confusión entre clases.** P_pred=0,3754 y \(s(x)=0,8841\). **Hipótesis:** el tamaño y la forma del punto caliente podrían no bastar para distinguirlo de una anomalía celular.
10. **Imagen 835 — Diode-Multi → Diode; confusión entre subtipos.** =0,9660\) y \(s(x)=0,9999\). **Hipótesis:** la baja resolución podría dificultar la distinción entre uno y varios diodos activados.

Estos errores sugieren tres acciones: recopilar más ejemplos confirmados de Soiling y Cell-Multi; revisar las seis agrupaciones de imágenes duplicadas que tienen etiquetas contradictorias; y evaluar si imágenes con mayor resolución o información térmica más completa permiten distinguir mejor las clases. Los casos de prueba se usan aquí para describir errores; no deben emplearse para reajustar el umbral.

## VII. IA Responsable y Limitaciones

- **Sesgo de representación:** el dataset es desbalanceado y no demuestra cobertura de distintas plantas, cámaras, estaciones, condiciones de operación ni protocolos de adquisición. Las métricas por clase pueden no generalizar a otros sitios. Se requiere validación externa estratificada por planta y equipo, y reporte de métricas por dominio.
- **Impacto de errores:** falsos negativos pueden dejar una anomalía sin priorizar; falsos positivos añaden inspecciones y costos. La salida requiere revisión humana, no autoriza desconexión, mantenimiento ni diagnóstico definitivo.
- **Privacidad y seguridad de datos:** las imágenes y sus metadatos pueden revelar activos o ubicación de una planta. Deben almacenarse con acceso limitado, minimizarse los metadatos y acordarse retención y uso con el operador. El prototipo no necesita publicar imágenes para inferencia.
- **Limitaciones técnicas:** se asume un módulo recortado por imagen; la conversión RGB a luminancia y el redimensionamiento no preservan temperaturas radiométricas; la ubicación se asigna manualmente; no se generan rutas geográficas. Hay seis grupos de etiquetas en conflicto y no se dispone de confirmaciones de campo.
- **Mitigaciones:** mantener intervención del técnico; presentar clase, probabilidad, umbral y versión del modelo; registrar feedback concluyente y auditarlo antes de entrenar; monitorear falsos negativos y recall por clase en datos nuevos; detener promoción del modelo si hay deriva o degradación.

El modelo residual se mantiene experimental. No se debe promover como sistema operacional hasta obtener datos independientes de campo, resolver o caracterizar etiquetas conflictivas y cumplir las métricas predefinidas.

## VIII. Funcionamiento Técnico del Agente

El técnico proporciona una o varias imágenes térmicas, con un módulo fotovoltaico recortado en cada imagen. El agente corrige la orientación cuando existe información EXIF, convierte la imagen a escala de grises y la adapta a 24 × 40 píxeles. Las intensidades se normalizan al intervalo de cero a uno. La conversión desde una imagen RGB representa luminancia visible y no recupera temperaturas radiométricas.

La red neuronal convolucional procesa los patrones espaciales y estima una probabilidad para cada una de las 12 clases. La puntuación de anomalía se calcula como uno menos la probabilidad asignada a No-Anomaly. Si la puntuación alcanza el umbral calibrado en validación, el agente selecciona la clase anómala con mayor probabilidad y marca la imagen para revisión prioritaria. Si queda por debajo, clasifica la imagen como No-Anomaly y la deja para inspección rutinaria; esto no constituye prueba de que el módulo esté libre de fallas. Las probabilidades expresan la salida del modelo y no deben interpretarse como confianza clínica o certeza técnica calibrada.

En el procesamiento por lotes, los casos se ordenan para que el equipo de O&M pueda revisar primero las alertas. El informe de resultados conserva la imagen de origen, la clase sugerida, la puntuación de anomalía, el umbral y la versión del modelo. La cola de trabajo permite registrar el resultado de campo, la clase confirmada y observaciones. Una ubicación de bloque, fila y columna puede asociarse manualmente; el agente no deduce coordenadas físicas ni genera rutas geográficas.

La retroalimentación no modifica el modelo en línea. Las confirmaciones concluyentes pueden auditarse e incorporarse en una nueva ejecución de entrenamiento; los casos pendientes o no concluyentes se excluyen. Esta separación permite revisar etiquetas antes de que influyan en una versión futura.

El repositorio entrega el prototipo funcional, documentación y pruebas. El conjunto de datos y los modelos entrenados se mantienen como recursos externos al repositorio y deben obtenerse o regenerarse para reproducir los experimentos. El procesamiento por lotes se verificó con 760 imágenes de ejemplo; esa prueba verifica el flujo técnico, no su rendimiento en campo.

La bitácora IA registra aportes de IA, decisiones humanas, resultados y límites. Las primeras entradas históricas se identifican como reconstruidas cuando la fecha no pudo verificarse. La bitácora no sustituye la revisión del responsable del proyecto.

## IX. Conclusiones

Se completó un repositorio funcional para clasificación y priorización preliminar de imágenes térmicas, con línea base, comparación de siete candidatos, salida para O&M, asignación manual de ubicación y mecanismo de retroalimentación. La CNN residual es el mejor candidato por F1 macro de validación; alcanzó F1 macro 0,6053 y precisión binaria 0,9151 en la prueba interna. Sin embargo, recall binario 0,8913 y recall mínimo por clase 0,1875 incumplen los criterios del proyecto. Debido al uso previo del conjunto de prueba, los conflictos de etiquetas y la falta de datos de campo, no se sostiene una afirmación de validación independiente ni de preparación para producción. El trabajo futuro debe enfocarse en auditoría de etiquetas, ejemplos de clases minoritarias y evaluación independiente con supervisión de técnicos.

## Referencias

[1] L. Millendorf, S. Obropta y A. Vadhavkar, “Infrared Solar Modules Dataset for Anomaly Detection,” *ICLR 2020 Workshop on AI for Earth Sciences*, 2020. [En línea]. Disponible: https://ai4earthscience.github.io/iclr-2020-workshop/papers/ai4earth22.pdf.

[2] Raptor Maps, “InfraredSolarModules,” repositorio de datos, licencia MIT. [En línea]. Disponible: https://github.com/RaptorMaps/InfraredSolarModules. Accedido: 27-nov-2026.

[3] S. Russell y P. Norvig, *Artificial Intelligence: A Modern Approach*, 4.ª ed. Hoboken, NJ, EE. UU.: Pearson, 2020.

[4] K. He, X. Zhang, S. Ren y J. Sun, “Deep Residual Learning for Image Recognition,” en *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.

## Material de Seguimiento

- [Informe de avance Hito 2](hito-2-avance.md).
- [Bitácora IA](bitacora-ia.md).
