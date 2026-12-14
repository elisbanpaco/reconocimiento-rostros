import os
from pathlib import Path
from statistics import median
from time import perf_counter
from timeit import repeat

import numpy as np

BASE = Path(__file__).resolve().parent
os.environ["DEEPFACE_HOME"] = str(BASE / "modelos")

from deepface import DeepFace

UMBRAL = 0.4  # Distancia coseno usada por la biblioteca para FaceNet; menor es más parecido.


def representar(foto):
    # Ambos flujos comparten lectura, detección, alineación y extracción de características.
    caras = DeepFace.represent(str(BASE / "fotos" / foto), model_name="Facenet")
    if len(caras) != 1:
        raise ValueError(f"{foto} debe contener exactamente un rostro")
    vector = np.asarray(caras[0]["embedding"])
    return vector / np.linalg.norm(vector)  # Normalización L2 para comparar con producto punto.


def verificar(consulta, referencia):
    return 1 - np.dot(consulta, referencia) <= UMBRAL  # 1:1: una identidad declarada.


def reconocer(consulta, galeria):
    # 1:N: búsqueda exhaustiva; calcula una distancia por cada persona registrada.
    distancias = {nombre: 1 - np.dot(consulta, vector) for nombre, vector in galeria.items()}
    mejor = min(distancias, key=distancias.get)
    return mejor if distancias[mejor] <= UMBRAL else "Desconocido"


if __name__ == "__main__":
    # El registro y la carga del modelo se hacen antes de medir las consultas.
    galeria = {"Obama": representar("obama.jpg"), "Biden": representar("biden.jpg")}
    inicio = perf_counter()
    consulta = representar("obama2.jpg")  # La misma foto consultada se usa en ambos flujos.
    tiempo_comun = perf_counter() - inicio

    print(f"Pasos compartidos de la consulta: {tiempo_comun * 1000:.2f} ms")
    print(f"Verificación: ¿es Obama? {bool(verificar(consulta, galeria['Obama']))}")
    print(f"Reconocimiento: ¿quién es? {reconocer(consulta, galeria)}")

    # Se repite SOLO la comparación; los rostros ya están representados en ambos casos.
    for tarea, operacion, comparaciones in (
        ("Verificación 1:1", lambda: verificar(consulta, galeria["Obama"]), 1),
        ("Reconocimiento 1:N", lambda: reconocer(consulta, galeria), len(galeria)),
    ):
        segundos = median(repeat(operacion, number=1000, repeat=5)) / 1000
        print(f"{tarea}: comparaciones={comparaciones}, {segundos * 1e6:.2f} µs/consulta")

    # Etiquetas conocidas: comprueban las decisiones, no intervienen en su cálculo.
    assert verificar(consulta, galeria["Obama"])
    assert not verificar(consulta, galeria["Biden"])
    assert reconocer(consulta, galeria) == "Obama"
    assert reconocer(consulta, {"Biden": galeria["Biden"]}) == "Desconocido"
    print("Evaluación: 4/4 comprobaciones correctas")
