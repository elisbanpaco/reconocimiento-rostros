import os
from pathlib import Path
from time import perf_counter

import cv2

BASE = Path(__file__).resolve().parent
os.environ["DEEPFACE_HOME"] = str(BASE / "modelos")
os.environ["DEEPFACE_BACKEND_ENGINE"] = "onnx"

from deepface import DeepFace


def autorizar(foto, referencia):
    try:
        imagen = cv2.imread(str(foto))
        if imagen is None:
            raise ValueError(f"No se pudo leer {foto.name}")
        caras = DeepFace.extract_faces(imagen, detector_backend="opencv", anti_spoofing=True)
        if len(caras) != 1:
            return False, "Se requiere exactamente un rostro"
        cara = caras[0]
        if not cara["is_real"]:
            # PAD detecta presentación sospechosa; no determina si la imagen es un deepfake.
            return False, f"PAD rechazado, puntaje={cara['antispoof_score']:.3f}"

        # Solo calculamos identidad si PAD acepta; reutilizamos el rostro ya detectado.
        consulta = DeepFace.represent(
            cara["face"][:, :, ::-1], model_name="Facenet", detector_backend="skip"
        )[0]["embedding"]  # extract_faces devuelve RGB; represent espera BGR.
        resultado = DeepFace.verify(referencia, consulta, model_name="Facenet", silent=True)
        return bool(resultado["verified"]), f"PAD aceptado, distancia={resultado['distance']:.3f}"
    except Exception as error:
        # Ante una captura inválida o un fallo del modelo, el acceso se deniega.
        return False, f"Error: {type(error).__name__}: {error}"


if __name__ == "__main__":
    carpeta = BASE / "fotos/anti_spoofing"
    # Registro confiable previo; en un sistema real también hay que validar el enrolamiento.
    registro = DeepFace.represent(str(carpeta / "real.jpg"), model_name="Facenet")
    if len(registro) != 1:
        raise ValueError("El registro debe contener exactamente un rostro")
    referencia = registro[0]["embedding"]
    DeepFace.build_model("Fasnet", task="spoofing")  # Descarga/carga fuera de las mediciones.

    sin_pad = DeepFace.verify(
        referencia, str(carpeta / "ataque_pantalla.jpg"), model_name="Facenet", silent=True
    )  # Contraste educativo: esta comprobación sola NO autoriza el acceso.
    print(f"Pantalla sin PAD: coincide={sin_pad['verified']}, distancia={sin_pad['distance']:.3f}")

    # Control positivo con la misma captura: comprueba el flujo, no la precisión de identidad.
    casos = (("real.jpg", True), ("ataque_foto.jpg", False), ("ataque_pantalla.jpg", False))
    aciertos = 0
    for foto, esperado in casos:
        inicio = perf_counter()
        permitido, motivo = autorizar(carpeta / foto, referencia)
        ms = (perf_counter() - inicio) * 1000
        aciertos += permitido == esperado
        print(f"{foto}: {'PERMITIR' if permitido else 'DENEGAR'} | {motivo} | {ms:.1f} ms")

    assert not autorizar(carpeta / "archivo_inexistente.jpg", referencia)[0]
    assert not autorizar(BASE / "fotos/grupo.jpg", referencia)[0]
    print(f"Evaluación: {aciertos}/3 decisiones esperadas; archivo inválido y varios rostros denegados")
    print("Demo offline: no acciona una cerradura ni certifica protección contra deepfakes.")
