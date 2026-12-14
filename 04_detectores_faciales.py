import csv
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import mediapipe as mp
import numpy as np

BASE = Path(__file__).resolve().parent
os.environ["DEEPFACE_HOME"] = str(BASE / "modelos")
os.environ["DEEPFACE_BACKEND_ENGINE"] = "onnx"  # MTCNN, YOLO y RetinaFace usan el mismo motor.

from deepface import DeepFace
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions


def detectar(nombre, modelo, imagen):
    if nombre == "MediaPipe":
        rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)  # BlazeFace recibe RGB; los otros reciben BGR.
        salida = modelo.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        alto, ancho = imagen.shape[:2]
        rostros = []
        for cara in salida.detections:
            caja = cara.bounding_box
            puntos = [(int(p.x * ancho), int(p.y * alto)) for p in cara.keypoints]
            rostros.append(((caja.origin_x, caja.origin_y, caja.width, caja.height), puntos))
        return rostros

    rostros = []
    for cara in modelo.detect_faces(imagen):
        # MTCNN y YOLO aquí exponen solo los ojos; dibujamos los puntos disponibles.
        puntos = [p for p in (cara.left_eye, cara.right_eye, cara.nose,
                             cara.mouth_left, cara.mouth_right) if p is not None]
        rostros.append(((cara.x, cara.y, cara.w, cara.h), puntos))
    return rostros


if __name__ == "__main__":
    salida = BASE / "resultados_04"
    salida.mkdir(exist_ok=True)
    fotos = {"obama.jpg": 1, "obama_girado.jpg": 1, "grupo.jpg": 2}
    paneles = {foto: [] for foto in fotos}
    filas = []

    for nombre, backend in (("MTCNN", "mtcnn"), ("YOLO-face", "yolov8n"),
                            ("RetinaFace", "retinaface"), ("MediaPipe", None)):
        if nombre == "MediaPipe":
            opciones = FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=str(BASE / "modelos/blazeface.tflite")),
                min_detection_confidence=0.5,
            )  # API actual en modo IMAGE: cada fotografía se detecta de forma independiente.
            modelo = FaceDetector.create_from_options(opciones)
        else:
            modelo = DeepFace.build_model(backend, task="face_detector")
        if nombre == "MTCNN":
            assert all(hasattr(modelo, etapa) for etapa in ("pnet", "rnet", "onet"))

        for foto, esperados in fotos.items():
            imagen = cv2.imread(str(BASE / "fotos" / foto))
            if imagen is None:
                raise ValueError(f"No se pudo leer {foto}")
            escala = 640 / max(imagen.shape[:2])
            imagen = cv2.resize(imagen, None, fx=escala, fy=escala)
            detectar(nombre, modelo, imagen)  # Calentamiento: carga y primera ejecución no se miden.
            tiempos = []
            for _ in range(3):
                inicio = perf_counter()
                rostros = detectar(nombre, modelo, imagen)
                tiempos.append((perf_counter() - inicio) * 1000)
            ms = median(tiempos)
            filas.append((foto, nombre, len(rostros), esperados, round(ms, 2)))
            print(f"{foto:12} {nombre:10} detectados={len(rostros)}/{esperados}, {ms:.2f} ms")

            for (x, y, w, h), puntos in rostros:
                assert w > 0 and h > 0, "El detector devolvió una caja inválida"
                cv2.rectangle(imagen, (x, y), (x + w, y + h), (0, 255, 0), 2)
                for punto in puntos:
                    cv2.circle(imagen, punto, 3, (0, 0, 255), -1)
            panel = cv2.copyMakeBorder(imagen, 35, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(panel, f"{nombre}: {len(rostros)} rostros | {ms:.1f} ms",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            paneles[foto].append(panel)
        if nombre == "MediaPipe":
            modelo.close()

    for foto, panel in paneles.items():
        cuadricula = np.vstack((np.hstack(panel[:2]), np.hstack(panel[2:])))
        if not cv2.imwrite(str(salida / f"{Path(foto).stem}.png"), cuadricula):
            raise OSError(f"No se pudo guardar el resultado de {foto}")
    with (salida / "mediciones.csv").open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(("foto", "detector", "detectados", "esperados", "mediana_ms"))
        escritor.writerows(filas)
    print(f"Resultados guardados en {salida}")
