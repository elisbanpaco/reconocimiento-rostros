## 01: Verificación facial con fotografías reales

```bash
uv run 01_on_shot.py
```

También funciona con `python 01_on_shot.py` si OpenCV ya está instalado.

- `fotos/obama.jpg`: única referencia registrada (one-shot).
- `fotos/obama2.jpg`: otra fotografía de la misma persona.
- `fotos/biden.jpg`: fotografía de una persona diferente.

Las dos imágenes de cada comparación pasan por SFace con los mismos pesos:
es el esquema de comparación siamés en inferencia. El ejemplo usa un modelo
preentrenado; no implementa entrenamiento siamés ni aprende una red desde una foto.
La decisión final es una verificación 1:1 contra la referencia.

Evaluación: un par positivo y uno negativo, con etiquetas conocidas y `assert`.
Resultado al ejecutar: Obama/Obama2 = 0.744 (aceptado), Obama/Biden = 0.099
(rechazado); 2/2 verificaciones correctas con umbral 0.363.
Dos casos comprueban el funcionamiento, pero no estiman la precisión general.
El umbral viene de LFW; habría que calibrarlo con datos separados para otro entorno.

Modelos: [YuNet y SFace, OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models).
Umbral: [documentación de OpenCV](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html).
Fotos: [ejemplos de face_recognition](https://github.com/ageitgey/face_recognition/tree/master/examples).

## 02: DeepFace y FaceNet

```bash
uv run 02_deepface_facenet.py
```

Utiliza las tres fotos públicas anteriores; descarga los pesos preentrenados
en `modelos/.deepface/` durante la primera ejecución.
Cada modelo procesa las tres fotografías con los mismos pesos y verifica
un par de la misma persona y otro de personas diferentes.
Las etiquetas `esperado` se usan exclusivamente para evaluar las predicciones.

Resultados observados (distancia coseno; menor significa más parecido):

| Modelo | Obama / Obama2 | Obama / Biden | Umbral | Aciertos |
| --- | --- | --- | --- | --- |
| DeepFace | 0.229 | 0.292 | 0.230 | 2/2 |
| FaceNet | 0.194 | 0.955 | 0.400 | 2/2 |

FaceNet: distancias euclidianas al cuadrado de los vectores normalizados
`d(A,P)² = 0.388`, `d(A,N)² = 1.910`; con margen `0.2`, la pérdida es `0`.
La tripleta satisface la separación buscada sin actualizar los pesos.
Son solo dos pares por modelo; no permiten estimar su precisión general.
Los pesos de DeepFace usados son una reimplementación entrenada con VGGFace2,
no los pesos privados del artículo original. Su par positivo está cerca del umbral.

DeepFace (el modelo de 2014) estudió explícitamente una variante siamesa con
dos ramas y pesos compartidos (sección 4.2). FaceNet (2015) aprende con
tripletas: una misma red representa ancla, positivo y negativo, buscando
que el positivo quede más cerca del ancla que el negativo, con un margen.
El script muestra esa fórmula sobre embeddings reales, sin entrenar.

La biblioteca Python `deepface` proporciona implementaciones preentrenadas;
ejecutarlas ilustra el principio compartido, pero no reproduce el entrenamiento
ni todo el pipeline original, incluido el alineamiento 3D de DeepFace.

Fuentes originales:
- [DeepFace, sección 4.2](https://www.cv-foundation.org/openaccess/content_cvpr_2014/papers/Taigman_DeepFace_Closing_the_2014_CVPR_paper.pdf).
- [FaceNet, sección 3.1](https://openaccess.thecvf.com/content_cvpr_2015/papers/Schroff_FaceNet_A_Unified_2015_CVPR_paper.pdf).
- [Biblioteca DeepFace](https://github.com/serengil/deepface).

## 03: Verificación frente a reconocimiento

```bash
uv run 03_verificacion_vs_reconocimiento.py
```

Se reutilizan FaceNet y las fotos reales descargadas para el ejercicio 02.

| Etapa | Verificación 1:1 | Reconocimiento o identificación 1:N |
| --- | --- | --- |
| Leer la foto, detectar, alinear, normalizar y representar el rostro | Compartida | Compartida |
| Elegir referencias | Identidad declarada: Obama | Galería: Obama y Biden |
| Comparar | Una distancia | Una distancia por persona en esta búsqueda exhaustiva |
| Decidir | Aceptar o rechazar la identidad declarada | Elegir la menor distancia y aceptar su identidad o devolver desconocido |

Las representaciones de la galería se calculan antes de consultar. La foto Obama2
se representa una sola vez y se usa en ambos casos. El programa mide por separado
el procesamiento común y la comparación; muestra la mediana de cinco tandas
de 1000 consultas para reducir ruido al medir operaciones de microsegundos.
Evalúa aceptación, rechazo, identificación y persona ausente de la galería.

Ejecución observada: procesamiento común de 318.48 ms, comparación 1:1 de
4.45 µs y búsqueda entre dos identidades de 7.09 µs. Las cuatro comprobaciones
pasaron. Los tiempos dependen del equipo y de la ejecución; no se exige que
el reconocimiento sea más lento como condición de éxito.

Con vectores de dimensión `d`, la comparación 1:1 cuesta O(d) y esta búsqueda
exhaustiva cuesta O(N·d), más la selección del mejor candidato. Esa búsqueda
adicional explica el mayor trabajo; no hace falta volver a procesar N fotografías.
El reconocimiento no siempre tarda más en cualquier implementación: índices,
vectorización y hardware cambian los tiempos. Dos identidades ilustran el flujo,
pero no son una prueba de rendimiento a gran escala ni calibran el umbral para 1:N.

Definiciones: [NIST, verificación 1:1](https://pages.nist.gov/frvt/html/frvt11.html)
y [NIST, identificación 1:N](https://pages.nist.gov/frvt/html/frvt1N.html).
