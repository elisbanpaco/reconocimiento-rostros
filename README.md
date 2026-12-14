## Preparación de los modelos locales

Los pesos descargados y los resultados generados no se versionan. DeepFace descarga
sus modelos automáticamente. Para YuNet, SFace y BlazeFace, ejecutar desde la raíz:

```bash
mkdir -p modelos
curl -fL https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx -o modelos/yunet.onnx
curl -fL https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx -o modelos/sface.onnx
curl -fL https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite -o modelos/blazeface.tflite
```

El ejercicio 04 regenera sus imágenes y mediciones dentro de `resultados_04/`.
La captura personal `fotos/fotoCamara.png` permanece exclusivamente en el equipo local.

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

## 04: MTCNN, YOLO facial, RetinaFace y MediaPipe

```bash
uv run 04_detectores_faciales.py
```

Utiliza modelos preentrenados, sin entrenar ni reconocer identidades:

| Detector | Funcionamiento | Implementación usada |
| --- | --- | --- |
| MTCNN | P-Net propone, R-Net filtra y O-Net refina | Cascada de tres redes, ONNX |
| YOLO | Predicción conjunta de cajas y puntuaciones | YOLOv8n-face, ONNX, entrenado para rostros |
| RetinaFace | Predicción conjunta de rostros y puntos faciales | RetinaFace con ResNet50, ONNX |
| MediaPipe Face Detector | Detector ligero BlazeFace | BlazeFace short-range, API Tasks en modo IMAGE |

RetinaFace y BlazeFace son alternativas de una etapa para sustituir a MTCNN.
No convierten las tres redes de MTCNN en una red de una etapa. Una pasada
no significa una sola capa ni ausencia de preprocesamiento, escalas internas
o posprocesamiento. El tiempo observado no demuestra la arquitectura.

Se usan `obama.jpg` (frontal), `obama_girado.jpg` (vista girada, no perfil completo)
y `grupo.jpg` (dos rostros). La vista girada es un recorte real de `obama2.jpg`,
filas 130:700 y columnas 100:560, para excluir un rostro parcial y borroso del fondo.
`grupo.jpg` viene de [two_people.jpg](https://github.com/ageitgey/face_recognition/blob/master/examples/two_people.jpg).
El [modelo oficial BlazeFace](https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite)
está guardado en `modelos/blazeface.tflite`; los otros pesos se descargan automáticamente
en `modelos/.deepface/weights/` durante la primera ejecución.

Cada imagen se entrega a los cuatro detectores con el mismo tamaño, de lado mayor
640 píxeles. Cada implementación mantiene su resolución interna y sus umbrales
predeterminados; MediaPipe usa confianza mínima 0.5. Tras un calentamiento por foto,
se mide la mediana de tres detecciones, incluyendo preprocesamiento y posprocesamiento.
Se excluyen lectura, carga de modelos, descargas y dibujo. No se alinean rostros ni
se calculan embeddings de identidad.

En `resultados_04/` se guardan tres comparaciones visuales y `mediciones.csv`.
Cada cuadrícula coloca MTCNN y YOLO arriba, RetinaFace y MediaPipe abajo.
Las cajas son verdes y los puntos disponibles son rojos. Los adaptadores MTCNN y
YOLO usados exponen solo los ojos, aunque estos modelos predicen cinco puntos;
RetinaFace expone cinco y MediaPipe seis.
Las cantidades esperadas son 1, 1 y 2. Coincidir en cantidad no garantiza que las cajas
sean correctas: deben revisarse visualmente. Esta muestra no estima precisión general
ni permite atribuir las diferencias de velocidad únicamente al número de etapas.

Resultados observados en CPU (mediana de las tres medianas por fotografía):

| Detector | Tiempo | Revisión visual de las tres imágenes |
| --- | --- | --- |
| MTCNN | 272.06 ms | Encuentra los cuatro rostros principales, pero añade una detección en el fondo de la foto frontal |
| YOLOv8n-face | 113.67 ms | Localiza los cuatro rostros principales sin detecciones adicionales |
| RetinaFace ResNet50 | 2123.14 ms | Localiza los cuatro rostros principales sin detecciones adicionales |
| BlazeFace short-range | 5.17 ms | Localiza los cuatro rostros principales sin detecciones adicionales |

Se revisaron visualmente las tres cuadrículas. RetinaFace fue más lento que MTCNN
en esta ejecución pese a ser de una etapa: el backbone, las resoluciones internas
y la implementación también influyen. Estos tiempos son de esta máquina y muestra.

Fuentes: [MTCNN](https://arxiv.org/abs/1604.02878),
[YOLO](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Redmon_You_Only_Look_CVPR_2016_paper.html),
[RetinaFace](https://arxiv.org/abs/1905.00641)
y [MediaPipe Face Detector](https://developers.google.com/edge/mediapipe/solutions/vision/face_detector).

## 05: DeepFace como componente de un control de acceso

```bash
uv run 05_acceso_anti_spoofing.py
```

Se usa la biblioteca `deepface` de Sefik Ilkin Serengil, con FaceNet para identidad
y Fasnet/MiniFASNet para detección de ataques de presentación (PAD). Los modelos
se ejecutan en CPU mediante ONNX, sin instalar TensorFlow ni PyTorch.
No se necesitan predicciones de edad, emoción, género o raza para decidir el acceso;
esos atributos no prueban identidad ni autenticidad.

Flujo del ejemplo: leer captura → detectar rostro y ejecutar PAD → exigir un único
rostro y PAD aceptado → representar el rostro con FaceNet → comparar con la referencia
autorizada. Solo se permite cuando pasan PAD e identidad. Ante ausencia de rostro,
varios rostros, archivo inválido o fallo del modelo, se deniega. El rostro ya detectado
se reutiliza para extraer el embedding. El ejemplo imprime la decisión y no controla GPIO.

Las tres capturas son muestras del [proyecto original Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/tree/master/images/sample):

| Archivo local | Archivo original | Caso | Resultado observado |
| --- | --- | --- | --- |
| `real.jpg` | `image_T1.jpg` | Captura genuina, control positivo | PAD aceptado y acceso permitido, distancia 0.000 |
| `ataque_foto.jpg` | `image_F1.jpg` | Presentación de una fotografía impresa | PAD rechazado y acceso denegado, puntaje 0.586 |
| `ataque_pantalla.jpg` | `image_F2.jpg` | Presentación mediante pantalla | PAD rechazado y acceso denegado, puntaje 0.989 |

Sin PAD, FaceNet acepta el rostro de la pantalla como la identidad registrada:
distancia 0.244, menor que el umbral 0.4. Al exigir también PAD, esa misma captura
se rechaza. El programa muestra ambas decisiones sin usar el resultado sin PAD
para autorizar acceso. Esto ilustra un ataque de presentación, no un deepfake.

Se obtuvieron 3/3 decisiones esperadas y se comprobó mediante `assert` que un archivo
inexistente y una imagen con varios rostros no permiten acceso. El puntaje PAD es el
de la clase elegida por el modelo, no una probabilidad calibrada de que la persona esté viva.
El control positivo usa la misma captura para registro y consulta; comprueba la integración,
pero no mide la precisión con otra captura de la persona.

**Esto no resuelve por sí solo las identidades sintéticas ni los deepfakes.** Una identidad
sintética puede entrar por un registro no validado; hacer matching después no demuestra
que el registro corresponda a una identidad legítima. PAD busca ataques presentados ante
la cámara, como impresiones y pantallas. No equivale a un detector universal de imágenes
generadas, face swaps, vídeos manipulados o inyección digital que evita la cámara.
Estas muestras no contienen deepfakes; no se ha evaluado su detección.

En un sistema embebido se deben validar el registro, el origen de la captura y el dispositivo,
calibrar los umbrales con la cámara real y evaluar ataques y usuarios genuinos por separado.
Según el riesgo pueden añadirse un reto aleatorio, un segundo factor o sensores de profundidad/IR;
ninguno garantiza por sí solo resistencia universal a deepfakes. Hace falta medir latencia,
RAM y consumo en la placa objetivo. El ejemplo solo se ejecutó en este equipo Linux,
sin evaluar una placa embebida, una cerradura ni ataques digitales.

Fuentes: [DeepFace, anti-spoofing](https://github.com/serengil/deepface#face-anti-spoofing)
y [limitaciones de Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/blob/master/README_EN.md).
