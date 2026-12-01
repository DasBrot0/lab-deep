"""
PASO 2a — ViT de video DESDE CERO en UCF-101

Requiere: datos/clips_scratch.npy  (python preprocesamiento/extraer_clips.py --formatos scratch)

Modelo: ViTVideoDesdeCero (src/modelos.py), 16 frames de 112x112, tubelets 2x16x16.
Como no hay preentrenamiento y el dataset es chico (~8k videos de train),
se regulariza fuerte: Mixup/CutMix, label smoothing, stochastic depth,
recorte aleatorio, brillo/contraste y borrado aleatorio.

Uso:
    python entrenamiento/train_vit_scratch.py                      # entrenamiento completo (split 1)
    python entrenamiento/train_vit_scratch.py --benchmark 50       # mide velocidad y termina
    python entrenamiento/train_vit_scratch.py --reanudar           # continúa desde ultimo.pt
    python entrenamiento/train_vit_scratch.py --solo_evaluar       # solo evalúa mejor.pt en test
"""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch

from src import config
from src.aumentos import AumentoVideoGPU, MixupCutmix
from src.datos import cargar_indice, crear_cargador, leer_clases, particionar, submuestrear
from src.entrenamiento import (DISPOSITIVO, Registro, configurar_precision, configurar_semilla,
                               crear_optimizador, entrenar_clasificador, guardar_json, medir_velocidad,
                               paso_entrenamiento, programador_coseno)
from src.evaluacion import dir_experimento, evaluar_clasificador_en_test
from src.modelos import ViTVideoDesdeCero, contar_parametros

FORMATO = "scratch"


def parsear_argumentos():
    p = argparse.ArgumentParser(description="ViT de video desde cero en UCF-101")
    # --- Datos ---
    p.add_argument("--split", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--frames", type=int, default=16, help="Frames por clip (32 guardados / 16 = 2 vistas temporales)")
    p.add_argument("--tam", type=int, default=112)
    p.add_argument("--fraccion_train", type=float, default=1.0, help="<1 para búsquedas rápidas de hiperparámetros")
    # --- Modelo ---
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--profundidad", type=int, default=8)
    p.add_argument("--cabezas", type=int, default=6)
    p.add_argument("--tubelet", type=int, nargs=3, default=[2, 16, 16])
    p.add_argument("--drop_path", type=float, default=0.1)
    p.add_argument("--dropout_cabeza", type=float, default=0.3)
    # --- Entrenamiento ---
    p.add_argument("--epocas", type=int, default=150)
    p.add_argument("--epocas_calentamiento", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--batch_size_eval", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--peso_decay", type=float, default=0.05)
    p.add_argument("--suavizado", type=float, default=0.1, help="Label smoothing")
    p.add_argument("--paciencia", type=int, default=30, help="Early stopping sobre val accuracy")
    # --- Aumento de datos ---
    p.add_argument("--sin_mixup", action="store_true")
    p.add_argument("--prob_mixup", type=float, default=1.0, help="Fracción de batches con Mixup/CutMix")
    p.add_argument("--intensidad_color", type=float, default=0.3)
    p.add_argument("--prob_borrado", type=float, default=0.25)
    # --- Ejecución ---
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--nombre", default="vit_scratch")
    p.add_argument("--benchmark", type=int, default=0, help="Si > 0: mide N pasos de entrenamiento y termina")
    p.add_argument("--reanudar", action="store_true")
    p.add_argument("--init_checkpoint", default=None,
                   help="Carga SOLO los pesos de un .pt (optimizador y coseno nuevos): warm restart / SGDR")
    p.add_argument("--solo_evaluar", action="store_true")
    return p.parse_args()


def main():
    args = parsear_argumentos()
    configurar_semilla(config.SEMILLA)
    dir_salida = dir_experimento(args.nombre, args.split)
    dir_salida.mkdir(parents=True, exist_ok=True)
    registro = Registro(dir_salida)
    guardar_json(vars(args), dir_salida / "config.json")

    # --- Datos ---
    indice = cargar_indice()
    nombres_clases = leer_clases()
    etiquetas = indice["etiqueta"].to_numpy()
    particiones, grupos_val = particionar(indice, args.split)
    particiones["train"] = submuestrear(particiones["train"], etiquetas, args.fraccion_train)
    registro(f"Split {args.split} | train {len(particiones['train'])} | val {len(particiones['val'])} "
             f"(grupos {grupos_val}) | test {len(particiones['test'])}")

    cargador_train = crear_cargador(FORMATO, particiones["train"], etiquetas, args.frames, args.batch_size,
                                    args.workers, aleatorio=True, barajar=True, descartar_ultimo=True)
    cargador_val = crear_cargador(FORMATO, particiones["val"], etiquetas, args.frames, args.batch_size_eval,
                                  max(1, args.workers // 2))

    media, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    aumento_train = AumentoVideoGPU(args.tam, media, std, entrenamiento=True, escala=(0.3, 1.0),
                                    intensidad_color=args.intensidad_color, prob_borrado=args.prob_borrado)
    aumento_eval = AumentoVideoGPU(args.tam, media, std, entrenamiento=False)
    mezcla = None if args.sin_mixup else MixupCutmix(len(nombres_clases), suavizado=args.suavizado,
                                                      prob=args.prob_mixup)

    # --- Modelo ---
    modelo = ViTVideoDesdeCero(len(nombres_clases), frames=args.frames, tam=args.tam, tubelet=tuple(args.tubelet),
                               dim=args.dim, profundidad=args.profundidad, cabezas=args.cabezas,
                               drop_path=args.drop_path, dropout_cabeza=args.dropout_cabeza).to(DISPOSITIVO)
    if args.init_checkpoint:
        estado = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        modelo.load_state_dict(estado["modelo"])
        registro(f"Pesos iniciales desde {args.init_checkpoint} (época {estado['epoca']}); optimizador y coseno nuevos")
    total, entrenables = contar_parametros(modelo)
    registro(f"ViTVideoDesdeCero: {total:.1f}M parámetros ({entrenables:.1f}M entrenables)")

    # --- Benchmark ---
    if args.benchmark > 0:
        dtype, scaler = configurar_precision()
        optimizador = crear_optimizador(modelo, args.lr, args.peso_decay)
        programador = programador_coseno(optimizador, 10**6, 0)
        modelo.train()
        medir_velocidad(lambda c, y: paso_entrenamiento(modelo, c, y, aumento_train, mezcla, args.suavizado,
                                                        len(nombres_clases), optimizador, programador, scaler, dtype),
                        cargador_train, args.benchmark, registro)
        return

    # --- Entrenamiento ---
    if not args.solo_evaluar:
        entrenar_clasificador(modelo, cargador_train, cargador_val, aumento_train, aumento_eval,
                              args, dir_salida, len(nombres_clases), mezcla=mezcla)

    # --- Evaluación en test ---
    evaluar_clasificador_en_test(modelo, args, FORMATO, particiones["test"], indice, nombres_clases,
                                 aumento_eval, dir_salida, registro)


if __name__ == "__main__":
    main()
