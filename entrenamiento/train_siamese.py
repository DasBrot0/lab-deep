"""
PASO 2c — RED SIAMESA con TRIPLET LOSS para recuperar videos similares

Requiere: datos/clips_pretrained.npy
Recomendado: haber entrenado antes train_vit_pretrained.py; por defecto el codificador
arranca desde ese checkpoint (resultados/vit_pretrained_split1/mejor.pt), lo que
reduce mucho las épocas necesarias. Si no existe, arranca desde los pesos de ImageNet.

Entrenamiento:
  - Batches de P clases x K videos, cada video de un grupo distinto (MuestreadorClaseGrupo)
  - Minado de tripletas semi-hard (TripletMarginMiner) + TripletMarginLoss (pytorch-metric-learning)
  - Selección del mejor modelo por mAP de recuperación en validación

Evaluación (test):
  - Consultas = videos de test; galería = videos de train+val
  - Recall@1/5/10, Precision@k, mAP, accuracy k-NN, t-SNE y ejemplos visuales

Uso:
    python entrenamiento/train_siamese.py
    python entrenamiento/train_siamese.py --benchmark 30
    python entrenamiento/train_siamese.py --init_checkpoint ninguno     # desde ImageNet
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from pytorch_metric_learning.losses import TripletMarginLoss
from pytorch_metric_learning.miners import TripletMarginMiner
from tqdm import tqdm

from src import config
from src.aumentos import AumentoVideoGPU
from src.datos import MuestreadorClaseGrupo, cargar_indice, crear_cargador, leer_clases, particionar
from src.entrenamiento import (DISPOSITIVO, EarlyStopping, Registro, cargar_checkpoint, configurar_precision,
                               configurar_semilla, crear_optimizador, guardar_checkpoint, guardar_json,
                               medir_velocidad, programador_coseno)
from src.evaluacion import dir_experimento
from src.metricas import (graficar_ejemplos_recuperacion, graficar_historial, graficar_tsne,
                          metricas_recuperacion)
from src.modelos import RedSiamesaVideo, ViTVideoPreentrenado, contar_parametros

FORMATO = "pretrained"


def parsear_argumentos():
    p = argparse.ArgumentParser(description="Red siamesa (triplet loss) para recuperación de videos UCF-101")
    # --- Datos ---
    p.add_argument("--split", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--tam", type=int, default=224)
    # --- Modelo ---
    p.add_argument("--backbone", default="vit_base_patch16_224.augreg2_in21k_ft_in1k")
    p.add_argument("--capas_temporales", type=int, default=1)
    p.add_argument("--drop_path", type=float, default=0.1)
    p.add_argument("--dim_embedding", type=int, default=128)
    p.add_argument("--init_checkpoint", default="auto",
                   help="'auto' = resultados/vit_pretrained_split{split}/mejor.pt si existe; "
                        "'ninguno' = pesos de ImageNet; o una ruta a un .pt")
    p.add_argument("--bloques_entrenables", type=int, default=-1)
    p.add_argument("--grad_checkpointing", action="store_true")
    # --- Triplet loss ---
    p.add_argument("--margen", type=float, default=0.2)
    p.add_argument("--tipo_tripletas", default="semihard", choices=["all", "hard", "semihard", "easy"])
    p.add_argument("--clases_por_batch", type=int, default=8, help="P")
    p.add_argument("--videos_por_clase", type=int, default=4, help="K (cada uno de un grupo distinto)")
    # --- Entrenamiento ---
    p.add_argument("--epocas", type=int, default=15)
    p.add_argument("--epocas_calentamiento", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4, help="lr de la cabeza de embedding y capas temporales")
    p.add_argument("--factor_lr_backbone", type=float, default=0.1)
    p.add_argument("--peso_decay", type=float, default=0.05)
    p.add_argument("--paciencia", type=int, default=5)
    p.add_argument("--batch_size_eval", type=int, default=64)
    # --- Ejecución ---
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--nombre", default="siamese")
    p.add_argument("--benchmark", type=int, default=0)
    p.add_argument("--reanudar", action="store_true")
    p.add_argument("--solo_evaluar", action="store_true")
    return p.parse_args()


# =========================================================
# Modelo
# =========================================================
def construir_modelo(args, registro):
    codificador = ViTVideoPreentrenado(0, backbone=args.backbone, frames=args.frames,
                                       capas_temporales=args.capas_temporales, drop_path=args.drop_path)

    ruta_init = args.init_checkpoint
    if ruta_init == "auto":
        ruta_init = dir_experimento("vit_pretrained", args.split) / "mejor.pt"
        if not Path(ruta_init).exists():
            registro(f"AVISO: no existe {ruta_init}; el codificador arranca desde ImageNet")
            ruta_init = "ninguno"
    if ruta_init != "ninguno":
        estado = torch.load(ruta_init, map_location="cpu", weights_only=False)
        if estado["args"]["backbone"] != args.backbone or estado["args"]["frames"] != args.frames:
            raise ValueError(f"{ruta_init} usa otro backbone/frames: {estado['args']['backbone']}, {estado['args']['frames']}")
        pesos = {k: v for k, v in estado["modelo"].items() if not k.startswith("cabeza.")}
        codificador.load_state_dict(pesos)   # todo menos la cabeza de clasificación
        registro(f"Codificador inicializado desde {ruta_init} (época {estado['epoca']})")

    codificador.congelar_backbone(args.bloques_entrenables)
    if args.grad_checkpointing:
        codificador.backbone.set_grad_checkpointing(True)
    return RedSiamesaVideo(codificador, args.dim_embedding).to(DISPOSITIVO)


# =========================================================
# Pasos de entrenamiento / extracción
# =========================================================
def paso_siamesa(modelo, clips, y, aumento, minero, funcion_perdida, optimizador, programador, scaler, dtype):
    clips, y = clips.to(DISPOSITIVO, non_blocking=True), y.to(DISPOSITIVO, non_blocking=True)
    with torch.autocast("cuda", dtype=dtype):
        emb = modelo(aumento(clips))                 # [B, dim] normalizado (float32)
    tripletas = minero(emb, y)
    perdida = funcion_perdida(emb, y, tripletas)

    optimizador.zero_grad(set_to_none=True)
    if scaler is not None:
        scaler.scale(perdida).backward()
        scaler.unscale_(optimizador)
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        scaler.step(optimizador)
        scaler.update()
    else:
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        optimizador.step()
    programador.step()
    return perdida.detach(), len(tripletas[0])


@torch.no_grad()
def extraer_embeddings(modelo, cargador, aumento, dtype, descripcion="Embeddings"):
    """Embeddings (vista central, sin volteo) + etiquetas + posiciones en el índice."""
    modelo.eval()
    embs, ys, posiciones = [], [], []
    for clips, y, pos in tqdm(cargador, desc=descripcion, leave=False):
        with torch.autocast("cuda", dtype=dtype):
            embs.append(modelo(aumento(clips.to(DISPOSITIVO, non_blocking=True))).cpu())
        ys.append(y)
        posiciones.append(pos)
    return torch.cat(embs).numpy(), torch.cat(ys).numpy(), torch.cat(posiciones).numpy()


# =========================================================
# Principal
# =========================================================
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
    etiquetas, grupos = indice["etiqueta"].to_numpy(), indice["grupo"].to_numpy()
    particiones, grupos_val = particionar(indice, args.split)
    pos_train = particiones["train"]
    registro(f"Split {args.split} | train {len(pos_train)} | val {len(particiones['val'])} "
             f"(grupos {grupos_val}) | test {len(particiones['test'])}")

    tam_batch = args.clases_por_batch * args.videos_por_clase
    muestreador = MuestreadorClaseGrupo(etiquetas[pos_train], grupos[pos_train], args.clases_por_batch,
                                        args.videos_por_clase, n_batches=len(pos_train) // tam_batch)
    cargador_train = crear_cargador(FORMATO, pos_train, etiquetas, args.frames, None, args.workers,
                                    aleatorio=True, batch_sampler=muestreador)
    def cargador_eval(posiciones):
        return crear_cargador(FORMATO, posiciones, etiquetas, args.frames, args.batch_size_eval,
                              max(1, args.workers // 2))
    cargador_val = cargador_eval(particiones["val"])

    # --- Modelo, pérdida y optimizador ---
    modelo = construir_modelo(args, registro)
    total, entrenables = contar_parametros(modelo)
    registro(f"RedSiamesaVideo: {total:.1f}M parámetros ({entrenables:.1f}M entrenables) | batch {tam_batch} "
             f"({args.clases_por_batch} clases x {args.videos_por_clase} videos)")

    media, std = modelo.codificador.normalizacion()
    aumento_train = AumentoVideoGPU(args.tam, media, std, entrenamiento=True, escala=(0.4, 1.0))
    aumento_eval = AumentoVideoGPU(args.tam, media, std, entrenamiento=False)

    funcion_perdida = TripletMarginLoss(margin=args.margen)
    minero = TripletMarginMiner(margin=args.margen, type_of_triplets=args.tipo_tripletas)
    dtype, scaler = configurar_precision()
    optimizador = crear_optimizador(modelo, args.lr, args.peso_decay, "codificador.backbone.", args.factor_lr_backbone)
    pasos_por_epoca = len(cargador_train)
    programador = programador_coseno(optimizador, args.epocas * pasos_por_epoca,
                                     args.epocas_calentamiento * pasos_por_epoca)

    def paso(clips, y):
        return paso_siamesa(modelo, clips, y, aumento_train, minero, funcion_perdida,
                            optimizador, programador, scaler, dtype)

    if args.benchmark > 0:
        modelo.train()
        medir_velocidad(paso, cargador_train, args.benchmark, registro)
        return

    # --- Entrenamiento ---
    ruta_mejor, ruta_ultimo = dir_salida / "mejor.pt", dir_salida / "ultimo.pt"
    parada = EarlyStopping(args.paciencia)
    historial, epoca_inicio = [], 1
    if args.reanudar and ruta_ultimo.exists():
        estado = cargar_checkpoint(ruta_ultimo, modelo, optimizador, programador, scaler, parada)
        historial, epoca_inicio = estado["historial"], estado["epoca"] + 1
        registro(f"Reanudando desde la época {epoca_inicio}")

    for epoca in range(epoca_inicio, args.epocas + 1 if not args.solo_evaluar else 0):
        modelo.train()
        inicio = time.time()
        perdidas, n_tripletas = [], []
        for clips, y, _ in tqdm(cargador_train, desc=f"Época {epoca}/{args.epocas}", leave=False):
            perdida, n = paso(clips, y)
            perdidas.append(perdida)
            n_tripletas.append(n)
        perdida_train = torch.stack(perdidas).mean().item()

        # Validación: cada video de val consulta al resto de val (sin contarse a sí mismo)
        emb_val, y_val, _ = extraer_embeddings(modelo, cargador_val, aumento_eval, dtype, "Embeddings val")
        m_val = metricas_recuperacion(emb_val, y_val, emb_val, y_val, misma_coleccion=True)

        fila = {"epoca": epoca, "perdida_train": perdida_train, "tripletas_por_batch": float(np.mean(n_tripletas)),
                "map_val": m_val["mAP"], "recall@1_val": m_val["recall@1"],
                "lr": optimizador.param_groups[0]["lr"], "segundos": time.time() - inicio}
        historial.append(fila)
        pd.DataFrame(historial).to_csv(dir_salida / "historial.csv", index=False)

        es_mejor = m_val["mAP"] > parada.mejor
        detener = parada(m_val["mAP"])
        if es_mejor:
            guardar_checkpoint(ruta_mejor, modelo, optimizador, programador, scaler, parada, epoca, historial, args)
        guardar_checkpoint(ruta_ultimo, modelo, optimizador, programador, scaler, parada, epoca, historial, args)
        registro(f"Época {epoca:3d} | triplet loss {perdida_train:.4f} | tripletas/batch {fila['tripletas_por_batch']:.0f} | "
                 f"val mAP {m_val['mAP']:.4f} R@1 {m_val['recall@1']:.4f}{' *' if es_mejor else ''} | "
                 f"{fila['segundos']:.0f}s")
        if detener:
            registro(f"Early stopping (mejor val mAP = {parada.mejor:.4f})")
            break

    # --- Evaluación en test ---
    estado = cargar_checkpoint(ruta_mejor, modelo)
    registro(f"Evaluando en test con mejor.pt (época {estado['epoca']})")
    pos_galeria = np.concatenate([particiones["train"], particiones["val"]])
    emb_gal, y_gal, p_gal = extraer_embeddings(modelo, cargador_eval(pos_galeria), aumento_eval, dtype, "Embeddings galería")
    emb_test, y_test, p_test = extraer_embeddings(modelo, cargador_eval(particiones["test"]), aumento_eval, dtype, "Embeddings test")

    metricas = {
        "test_vs_galeria_train": metricas_recuperacion(emb_test, y_test, emb_gal, y_gal),
        "test_vs_test": metricas_recuperacion(emb_test, y_test, emb_test, y_test, misma_coleccion=True),
        "epoca_mejor": estado["epoca"],
    }
    guardar_json(metricas, dir_salida / "metricas_recuperacion.json")
    np.savez_compressed(dir_salida / "embeddings.npz", emb_test=emb_test, y_test=y_test, pos_test=p_test,
                        emb_galeria=emb_gal, y_galeria=y_gal, pos_galeria=p_gal)

    graficar_historial(estado["historial"], dir_salida / "curvas.png", metrica="map", nombre_metrica="mAP (val)")
    graficar_tsne(emb_test, y_test, nombres_clases, dir_salida / "tsne_test.png")
    clips = np.load(config.ruta_clips(FORMATO), mmap_mode="r")
    graficar_ejemplos_recuperacion(emb_test, y_test, p_test, emb_gal, y_gal, p_gal, clips, nombres_clases,
                                   dir_salida / "ejemplos_recuperacion.png")

    for nombre, m in metricas.items():
        if isinstance(m, dict):
            registro(f"TEST {nombre} | " + " | ".join(f"{k}: {v:.4f}" for k, v in m.items()))


if __name__ == "__main__":
    main()
