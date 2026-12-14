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
