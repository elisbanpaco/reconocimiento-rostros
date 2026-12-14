import os
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
os.environ["DEEPFACE_HOME"] = str(BASE / "modelos")  # Guarda los pesos dentro del proyecto.

from deepface import DeepFace


if __name__ == "__main__":
    # DeepFace es la biblioteca; "DeepFace" y "Facenet" son dos modelos diferentes.
    for modelo in ("DeepFace", "Facenet"):
        red = DeepFace.build_model(modelo)
        vectores = []
        for foto in ("obama.jpg", "obama2.jpg", "biden.jpg"):
            caras = DeepFace.represent(
                img_path=str(BASE / "fotos" / foto),
                model_name=modelo,  # Las tres fotos pasan por el MISMO modelo y pesos.
                detector_backend="opencv",
            )
            if len(caras) != 1:
                raise ValueError(f"{foto} debe contener exactamente un rostro")
            vectores.append(caras[0]["embedding"])

        assert red is DeepFace.build_model(modelo)  # Comprueba que se reutiliza la misma red.

        referencia, positivo, negativo = vectores
        aciertos = 0
        print(f"\n{modelo}: vectores de {len(referencia)} características")
        for nombre, consulta, esperado in (
            ("Obama / Obama2", positivo, True),
            ("Obama / Biden", negativo, False),
        ):
            resultado = DeepFace.verify(
                referencia, consulta, model_name=modelo, distance_metric="cosine", silent=True
            )  # Compara los vectores; no utiliza la etiqueta esperada para decidir.
            aciertos += resultado["verified"] == esperado
            print(f"{nombre}: distancia={resultado['distance']:.3f}, "
                  f"umbral={resultado['threshold']:.3f}, coincide={resultado['verified']}")
        print(f"Evaluación: {aciertos}/2 verificaciones correctas")

        if modelo == "Facenet":
            # FaceNet usa la misma red para ancla, positivo y negativo: extensión a tres ramas.
            a, p, n = np.asarray(vectores)
            a, p, n = (v / np.linalg.norm(v) for v in (a, p, n))
            d_positivo = np.sum((a - p) ** 2)
            d_negativo = np.sum((a - n) ** 2)
            perdida = max(0.0, d_positivo - d_negativo + 0.2)
            # Solo evaluamos la fórmula; aquí no entrenamos ni modificamos los pesos.
            print(f"Tripleta: d(A,P)²={d_positivo:.3f}, d(A,N)²={d_negativo:.3f}, "
                  f"pérdida={perdida:.3f}")
