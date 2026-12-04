"""
Evaluación final en test de los clasificadores (ViT desde cero, ViT preentrenado y autoencoder + XGBoost).
"""
from pathlib import Path

import pandas as pd

from src import config
from src.datos import crear_cargador, frames_guardados
from src.entrenamiento import cargar_checkpoint, configurar_precision, guardar_json, predecir_multivista
from src.metricas import (graficar_historial, graficar_matriz_confusion, guardar_reporte_clasificacion,
                          metricas_clasificacion)


def evaluar_clasificador_en_test(modelo, args, formato, posiciones_test, indice, nombres_clases,
                                 aumento_eval, dir_salida, registro):
    """
    Carga mejor.pt, predice el test con varias vistas por video (posiciones temporales
    x volteo) y guarda: metricas_test.json, reporte_clasificacion.csv,
    matriz_confusion.png, curvas.png y predicciones_test.csv.
    """
    dir_salida = Path(dir_salida)
    estado = cargar_checkpoint(dir_salida / "mejor.pt", modelo)
    registro(f"Evaluando en test con mejor.pt (época {estado['epoca']})")
    dtype, _ = configurar_precision()
    etiquetas = indice["etiqueta"].to_numpy()

    n_desfases = frames_guardados(formato) // args.frames
    def cargador_desfase(d):
        return crear_cargador(formato, posiciones_test, etiquetas, args.frames, args.batch_size_eval,
                              args.workers, desfase=d)

    probs, y, pos = predecir_multivista(modelo, cargador_desfase, n_desfases, aumento_eval, dtype)
    graficar_historial(estado["historial"], dir_salida / "curvas.png")
    return guardar_resultados_test(probs, y, pos, indice, nombres_clases, dir_salida, registro,
                                   vistas_por_video=2 * n_desfases, epoca_mejor=estado["epoca"])


def guardar_resultados_test(probs, y, pos, indice, nombres_clases, dir_salida, registro, **extra):
    """
    Guarda las salidas comunes a todos los clasificadores a partir de las probabilidades de test:
    metricas_test.json (+ `extra`), reporte_clasificacion.csv, matriz_confusion.png y predicciones_test.csv.
    """
    dir_salida = Path(dir_salida)
    metricas = {**metricas_clasificacion(probs, y), **extra}
    guardar_json(metricas, dir_salida / "metricas_test.json")
    guardar_reporte_clasificacion(probs, y, nombres_clases, dir_salida / "reporte_clasificacion.csv")
    graficar_matriz_confusion(probs, y, nombres_clases, dir_salida / "matriz_confusion.png")

    pd.DataFrame({
        "video": indice["video"].to_numpy()[pos],
        "real": [nombres_clases[i] for i in y],
        "prediccion": [nombres_clases[i] for i in probs.argmax(1)],
        "confianza": probs.max(1),
    }).to_csv(dir_salida / "predicciones_test.csv", index=False)

    registro("TEST | " + " | ".join(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                                    for k, v in metricas.items()))
    return metricas


def dir_experimento(nombre, split):
    return config.DIR_RESULTADOS / f"{nombre}_split{split}"
