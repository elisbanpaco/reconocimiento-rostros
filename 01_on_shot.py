from pathlib import Path

import cv2

BASE = Path(__file__).resolve().parent
detector = cv2.FaceDetectorYN.create(str(BASE / "modelos/yunet.onnx"), "", (320, 320))
red = cv2.FaceRecognizerSF.create(str(BASE / "modelos/sface.onnx"), "")

UMBRAL = 0.363  # Umbral de similitud coseno publicado por OpenCV para SFace en LFW.

# tomarse una foto usando la Camara1
img_camara = cv2.VideoCapture(0)
ret, frame = img_camara.read()

def representar(nombre):
    imagen = cv2.imread(str(BASE / "fotos" / nombre))

    if imagen is None:
        raise ValueError(f"No se pudo leer {nombre}")
    detector.setInputSize((imagen.shape[1], imagen.shape[0]))
    _, rostros = detector.detect(imagen)

    if rostros is None or len(rostros) != 1:
        raise ValueError(f"{nombre} debe contener exactamente un rostro detectable")
    rostro = red.alignCrop(imagen, rostros[0])  # Alinea ojos y boca antes de comparar.
    return red.feature(rostro)  # Convierte el rostro real en un vector de características.


def verificar(referencia, consulta):
    similitud = red.match(referencia, consulta, cv2.FaceRecognizerSF_FR_COSINE)
    return similitud, similitud >= UMBRAL  # Face verification: decide si son la misma persona.


if __name__ == "__main__":
    # One-shot: registramos a Obama con UNA foto, sin volver a entrenar el modelo.
    referencia = representar("obama.jpg")
    aciertos = 0

    # colocar la foto camara dentro de fotos/
    inwrite = cv2.imwrite(str(BASE / "fotos" / "fotoCamara.png"), frame)

    # for foto, esperado in [("obama2.jpg", True), ("biden.jpg", False)]:
    for foto, esperado in [("obama2.jpg", True), ("fotoCamara.png", False)]:
        # Esquema siamés en inferencia: referencia y consulta pasan por la MISMA red.
        consulta = representar(foto)
        similitud, coincide = verificar(referencia, consulta)
        aciertos += coincide == esperado
        resultado = "misma persona" if coincide else "persona diferente"
        print(f"{foto}: similitud={similitud:.3f} → {resultado}")
        assert coincide == esperado, f"Falló la verificación de {foto}"
    print(f"Evaluación: {aciertos}/2 verificaciones correctas")
