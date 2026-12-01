"""
PASO 2b — ViT PREENTRENADO (ImageNet, timm) + transformer temporal en UCF-101

Requiere: datos/clips_pretrained.npy  (python preprocesamiento/extraer_clips.py --formatos pretrained)

Modelo: ViTVideoPreentrenado (src/modelos.py). El ViT procesa cada uno de los 8 frames
(224x224) y un transformer temporal de 1 capa los combina. Fine-tuning con lr más bajo
en el backbone (factor_lr_backbone) para no destruir lo aprendido en ImageNet.

Uso:
    python entrenamiento/train_vit_pretrained.py
    python entrenamiento/train_vit_pretrained.py --benchmark 30
    python entrenamiento/train_vit_pretrained.py --batch_size 16 --grad_checkpointing   # GPU con poca memoria
    python entrenamiento/train_vit_pretrained.py --bloques_entrenables 4                # fine-tuning parcial (más rápido)
    python entrenamiento/train_vit_pretrained.py --reanudar
"""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.aumentos import AumentoVideoGPU, MixupCutmix
from src.datos import cargar_indice, crear_cargador, leer_clases, particionar, submuestrear
from src.entrenamiento import (DISPOSITIVO, Registro, configurar_precision, configurar_semilla,
                               crear_optimizador, entrenar_clasificador, guardar_json, medir_velocidad,
                               paso_entrenamiento, programador_coseno)
from src.evaluacion import dir_experimento, evaluar_clasificador_en_test
from src.modelos import ViTVideoPreentrenado, contar_parametros

FORMATO = "pretrained"


def parsear_argumentos():
    p = argparse.ArgumentParser(description="ViT preentrenado + transformer temporal en UCF-101")
    # --- Datos ---
    p.add_argument("--split", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--frames", type=int, default=8, help="Frames por clip (16 guardados / 8 = 2 vistas temporales)")
    p.add_argument("--tam", type=int, default=224)
    p.add_argument("--fraccion_train", type=float, default=1.0)
    # --- Modelo ---
    p.add_argument("--backbone", default="vit_base_patch16_224.augreg2_in21k_ft_in1k", help="Nombre en timm")
    p.add_argument("--capas_temporales", type=int, default=1)
    p.add_argument("--drop_path", type=float, default=0.1)
    p.add_argument("--dropout_cabeza", type=float, default=0.3)
    p.add_argument("--bloques_entrenables", type=int, default=-1,
                   help="-1 = fine-tuning completo, 0 = backbone congelado, N = últimos N bloques")
    p.add_argument("--grad_checkpointing", action="store_true", help="Ahorra memoria GPU (más lento)")
    # --- Entrenamiento ---
    p.add_argument("--epocas", type=int, default=30)
    p.add_argument("--epocas_calentamiento", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--batch_size_eval", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4, help="lr de las capas nuevas (temporal + cabeza)")
    p.add_argument("--factor_lr_backbone", type=float, default=0.1, help="lr backbone = lr * factor")
    p.add_argument("--peso_decay", type=float, default=0.05)
    p.add_argument("--suavizado", type=float, default=0.1)
    p.add_argument("--paciencia", type=int, default=7)
    p.add_argument("--mixup", action="store_true", help="Activa Mixup/CutMix (reduce el sobreajuste)")
    # --- Ejecución ---
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--nombre", default="vit_pretrained")
    p.add_argument("--benchmark", type=int, default=0)
    p.add_argument("--reanudar", action="store_true")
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

    # --- Modelo ---
    modelo = ViTVideoPreentrenado(len(nombres_clases), backbone=args.backbone, frames=args.frames,
                                  capas_temporales=args.capas_temporales, drop_path=args.drop_path,
                                  dropout_cabeza=args.dropout_cabeza)
    modelo.congelar_backbone(args.bloques_entrenables)
    if args.grad_checkpointing:
        modelo.backbone.set_grad_checkpointing(True)
    modelo = modelo.to(DISPOSITIVO)
    total, entrenables = contar_parametros(modelo)
    registro(f"ViTVideoPreentrenado ({args.backbone}): {total:.1f}M parámetros ({entrenables:.1f}M entrenables)")

    # Normalización con la que se preentrenó el backbone (no siempre es la de ImageNet)
    media, std = modelo.normalizacion()
    aumento_train = AumentoVideoGPU(args.tam, media, std, entrenamiento=True, escala=(0.4, 1.0))
    aumento_eval = AumentoVideoGPU(args.tam, media, std, entrenamiento=False)
    mezcla = MixupCutmix(len(nombres_clases), suavizado=args.suavizado) if args.mixup else None

    # --- Benchmark ---
    if args.benchmark > 0:
        dtype, scaler = configurar_precision()
        optimizador = crear_optimizador(modelo, args.lr, args.peso_decay, "backbone.", args.factor_lr_backbone)
        programador = programador_coseno(optimizador, 10**6, 0)
        modelo.train()
        medir_velocidad(lambda c, y: paso_entrenamiento(modelo, c, y, aumento_train, mezcla, args.suavizado,
                                                        len(nombres_clases), optimizador, programador, scaler, dtype),
                        cargador_train, args.benchmark, registro)
        return

    # --- Entrenamiento ---
    if not args.solo_evaluar:
        entrenar_clasificador(modelo, cargador_train, cargador_val, aumento_train, aumento_eval,
                              args, dir_salida, len(nombres_clases), mezcla=mezcla,
                              prefijo_lento="backbone.", factor_lento=args.factor_lr_backbone)

    # --- Evaluación en test ---
    evaluar_clasificador_en_test(modelo, args, FORMATO, particiones["test"], indice, nombres_clases,
                                 aumento_eval, dir_salida, registro)


if __name__ == "__main__":
    main()
