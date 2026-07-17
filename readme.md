# Clasificador de razas de perros

Decisiones y resultados — Machine Learning Engineer Challenge

## Problemas encontrados

Dos dificultades principales. Primero, el dataset es muy chico (20 imágenes por clase): descarta entrenar una red desde cero y limita cuánto se puede entrenar sin sobreajustar. Segundo, la clase "other": un clasificador de 4 salidas siempre asigna una de las 4 razas, así que detectar perros de otras razas requiere una estrategia aparte.

## Exploración inicial

Antes de decidir el enfoque se investigaron las técnicas usuales para clasificación con pocos datos: transfer learning, feature extraction + clasificador clásico (SVM / regresión logística sobre embeddings), y modelos visión-lenguaje como CLIP. Se optó por transfer learning porque parecía ser la intención del proyecto y por experiencia previa con la técnica. CLIP queda pendiente como alternativa interesante a explorar.

Como primera prueba se evaluó Xception preentrenado en ImageNet, sin ninguna modificación, en modo zero-shot (predicción directa sobre sus 1000 clases, sin entrenar nada). Top 10 de categorías predichas sobre las 80 imágenes:

```
French_bulldog                  20 imágenes
German_shepherd                 17 imágenes
golden_retriever                16 imágenes
toy_poodle                       7 imágenes
miniature_poodle                 5 imágenes
standard_poodle                  4 imágenes
groenendael                      1 imágenes
Norwegian_elkhound               1 imágenes
kelpie                           1 imágenes
redbone                          1 imágenes
```

El resultado fue muy bueno: sumando las 3 variantes de poodle de ImageNet, 69/80 imágenes bien clasificadas. Conclusión: el modelo ya "conoce" estas razas, y el margen de mejora estaba en ajustar la decisión final a estas 4 clases, no en aprender features nuevas.

## Elección: transfer learning con Xception

Se eligió Xception por ser de los mejores performantes entre los modelos disponibles en Keras Applications, y porque la prueba zero-shot confirmó que sus features ya separan bien estas razas. La base se congela y solo se entrena una cabeza nueva de clasificación: con 60 imágenes de entrenamiento, fine-tunear capas profundas sobreajustaría.

## Arquitectura del modelo

No hubo mucha exploración en este punto: se tomó la estructura de los ejemplos de la documentación de Keras y funcionó bien por sí sola. Las capas finales agregadas en la arquitectura del modelo son GlobalAveragePooling + Dense(4, softmax), con un Dropout(0.2) agregado como precaución. Decisiones del pipeline:

- **Data augmentation** (flip horizontal + rotación leve) dentro del modelo, para compensar las pocas imágenes. Solo actúa durante el entrenamiento.
- **Split estratificado 80/20** con funciones de carga propias: con `image_dataset_from_directory` las clases quedaban desbalanceadas entre train y validación.
- **Padding** al redimensionar a 299×299 (`resize_with_pad`), para no deformar las imágenes.
- **15 epochs**, decididos empíricamente: ahí la validación se estabiliza.

Último epoch:

```
categorical_accuracy: 1.0000 - loss: 0.1226 - val_categorical_accuracy: 1.0000 - val_loss: 0.0830
```

El modelo converge y clasifica perfecto tanto train como validación.

## Resultados sobre las 4 razas

```
                  precision    recall  f1-score   support

  french_bulldog       1.00      1.00      1.00         4
 german_shepherd       1.00      1.00      1.00         4
golden_retriever       1.00      1.00      1.00         4
          poodle       1.00      1.00      1.00         4

        accuracy                           1.00        16
       macro avg       1.00      1.00      1.00        16
    weighted avg       1.00      1.00      1.00        16
```

Todo da 1.00 (lo cual asusta un poco — pero la validación son solo 16 imágenes y las razas son muy distintivas entre sí, así que es creíble; la prueba zero-shot ya anticipaba un techo muy alto).

## Detección de "otros"

Se resuelve con un umbral de confianza: si la probabilidad máxima del softmax queda debajo de 0.7, la predicción pasa a "otros". El valor 0.7 se decidió empíricamente, mirando el gráfico de confianzas: las 4 razas predicen con confianza alta y las razas desconocidas quedan debajo.

![Confianza promedio por clase real](img/confianzas.png)

Para evaluar se armó un dataset propio de razas no incluidas, al que además se le agregó a propósito una foto de cada una de las 4 razas principales. El modelo las clasificó correctamente como su raza — el comportamiento deseado — pero como en el dataset figuran etiquetadas como "otros", el reporte las cuenta como errores y baja las métricas:

```
                  precision    recall  f1-score   support

  french_bulldog       0.80      1.00      0.89         4
 german_shepherd       0.80      1.00      0.89         4
golden_retriever       0.80      1.00      0.89         4
          poodle       0.80      1.00      0.89         4
           otros       1.00      0.69      0.82        13

        accuracy                           0.86        29
       macro avg       0.84      0.94      0.87        29
    weighted avg       0.89      0.86      0.86        29
```

![Errores en otros: las 4 fotos de razas conocidas](img/errores_otros.png)

Los únicos errores del reporte son justamente esas 4 fotos: el recall de "otros" (0.69) y la precision de 0.80 en las 4 razas reflejan solo ese artefacto de etiquetado. Ninguna raza desconocida superó el umbral: todas fueron correctamente asignadas a "otros". En el gráfico de confianzas se ve lo mismo: esas 4 fotos son los puntos que salen por encima del umbral dentro de la barra de "otros".