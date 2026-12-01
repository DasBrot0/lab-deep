"""
PASO 1 — PREPROCESAMIENTO

Decodifica cada video de UCF-101 UNA sola vez y guarda un número fijo de frames
por video en un archivo .npy (uint8) que luego se lee en modo memmap durante el
entrenamiento. Así no se decodifica .avi en cada época, que era el cuello de botella.

Por cada formato pedido genera:
    datos/clips_<formato>.npy   forma [13320, n_frames, alto, ancho, 3]  (RGB, uint8)
y además:
    datos/indice.csv            una fila por video (video, clase, etiqueta, grupo, split1..3)

Muestreo temporal: n_frames frames equiespaciados en el tiempo sobre TODO el video
(el centro de n_frames segmentos iguales). Si el video tiene menos frames que n_frames
se repiten frames. Esto vuelve la duración irrelevante (videos de 1 s a 71 s)
y también la diferencia 25 fps / 29.97 fps.

Uso:
    python preprocesamiento/extraer_clips.py --formatos scratch
    python preprocesamiento/extraer_clips.py --formatos pretrained
    python preprocesamiento/extraer_clips.py --formatos scratch pretrained --workers 16
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from tqdm import tqdm

from src import config
from src.datos import construir_indice


def parsear_argumentos():
    p = argparse.ArgumentParser(description="Extrae clips de UCF-101 a .npy (memmap)")
    p.add_argument("--formatos", nargs="+", default=["scratch"], choices=list(config.FORMATOS_CLIP),
                   help="Formatos a generar (ver FORMATOS_CLIP en src/config.py)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                   help="Procesos en paralelo para decodificar")
    p.add_argument("--videos_por_tarea", type=int, default=40)
    p.add_argument("--forzar", action="store_true", help="Regenera aunque el .npy ya exista")
    return p.parse_args()


# =========================================================
# Decodificación de un video
# =========================================================
def frames_objetivo(n_total, n_frames):
    """Índices de los n_frames frames a extraer: el centro de n_frames segmentos iguales."""
    return np.minimum(((np.arange(n_frames) + 0.5) * n_total / n_frames).astype(int), n_total - 1)


def leer_frames(ruta_video, formatos):
    """
    Lee el video secuencialmente (grab() sin decodificar a RGB los frames que no se usan)
    y devuelve {formato: array [n_frames, alto, ancho, 3]} y el número de frames leídos.
    """
    cap = cv2.VideoCapture(str(ruta_video))
    n_total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    # Se extrae una vez la unión de los frames que necesitan todos los formatos
    objetivos = {f: frames_objetivo(n_total, config.FORMATOS_CLIP[f]["n_frames"]) for f in formatos}
    necesarios = np.unique(np.concatenate(list(objetivos.values())))

    leidos = {}
    i, ultimo = 0, None
    for indice in necesarios:
        while i <= indice:
            if not cap.grab():
                break
            i += 1
        else:
            ok, frame = cap.retrieve()
            if ok:
                ultimo = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Si CAP_PROP_FRAME_COUNT sobreestimó la duración, se repite el último frame válido
        leidos[indice] = ultimo
    cap.release()

    salida = {}
    for f in formatos:
        alto, ancho = config.FORMATOS_CLIP[f]["alto"], config.FORMATOS_CLIP[f]["ancho"]
        clip = np.zeros((len(objetivos[f]), alto, ancho, 3), dtype=np.uint8)
        for k, indice in enumerate(objetivos[f]):
            frame = leidos[indice]
            if frame is not None:
                clip[k] = cv2.resize(frame, (ancho, alto), interpolation=cv2.INTER_AREA)
        salida[f] = clip
    return salida, i


def procesar_lote(lote, rutas_npy, formatos):
    """Tarea de un worker: decodifica un lote de videos y escribe sus filas en los .npy."""
    destinos = {f: np.load(rutas_npy[f], mmap_mode="r+") for f in formatos}
    problemas = []
    for fila, ruta_video in lote:
        clips, n_leidos = leer_frames(ruta_video, formatos)
        if n_leidos == 0:
            problemas.append(ruta_video)
        for f in formatos:
            destinos[f][fila] = clips[f]
    for d in destinos.values():
        d.flush()
    return len(lote), problemas


# =========================================================
# Principal
# =========================================================
def main():
    args = parsear_argumentos()
    config.DIR_DATOS.mkdir(parents=True, exist_ok=True)

    # --- Índice (mismo orden de filas para todos los formatos) ---
    indice = construir_indice()
    indice.to_csv(config.RUTA_INDICE, index=False)
    print(f"Índice: {len(indice)} videos, {indice.etiqueta.nunique()} clases -> {config.RUTA_INDICE}")

    formatos = [f for f in args.formatos if args.forzar or not config.ruta_clips(f).exists()]
    for f in set(args.formatos) - set(formatos):
        print(f"[{f}] ya existe {config.ruta_clips(f)} (usa --forzar para regenerar)")
    if not formatos:
        return

    # --- Crear los .npy vacíos (se escriben como .tmp y se renombran al terminar) ---
    rutas_tmp = {}
    for f in formatos:
        fmt = config.FORMATOS_CLIP[f]
        forma = (len(indice), fmt["n_frames"], fmt["alto"], fmt["ancho"], 3)
        rutas_tmp[f] = str(config.ruta_clips(f)) + ".tmp.npy"
        np.lib.format.open_memmap(rutas_tmp[f], mode="w+", dtype=np.uint8, shape=forma).flush()
        print(f"[{f}] forma {forma} -> {np.prod(forma) / 2**30:.1f} GB")

    # --- Decodificar en paralelo ---
    trabajos = [(i, str(config.DIR_VIDEOS / v)) for i, v in enumerate(indice.video)]
    lotes = [trabajos[i:i + args.videos_por_tarea] for i in range(0, len(trabajos), args.videos_por_tarea)]
    inicio, problemas = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers) as ejecutor:
        futuros = [ejecutor.submit(procesar_lote, lote, rutas_tmp, formatos) for lote in lotes]
        with tqdm(total=len(trabajos), desc="Extrayendo clips", unit="video") as barra:
            for futuro in as_completed(futuros):
                n, prob = futuro.result()
                problemas.extend(prob)
                barra.update(n)

    for f in formatos:
        os.replace(rutas_tmp[f], config.ruta_clips(f))
        print(f"[{f}] listo: {config.ruta_clips(f)}")
    print(f"Tiempo total: {(time.time() - inicio) / 60:.1f} min")
    if problemas:
        print(f"ATENCIÓN: {len(problemas)} videos sin frames legibles (quedaron en negro): {problemas[:5]}")


if __name__ == "__main__":
    main()
