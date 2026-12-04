"""
PASO 2d — AUTOENCODER de video (encoder-decoder) + XGBoost

Requiere: datos/clips_scratch.npy  (python preprocesamiento/extraer_clips.py --formatos scratch)

Dos etapas:
  1. AutoencoderVideo (src/modelos.py) aprende SIN etiquetas a reconstruir clips de
     16 frames de 112x112. Selección del mejor modelo por pérdida de reconstrucción en val.
  2. Cada video se representa con su vector latente y XGBoost lo clasifica en 101 clases
     (early stopping con los videos de validación, separados por grupos).

En test se promedian las probabilidades de 4 vistas por video (2 posiciones temporales x
{original, volteado}), igual que en los ViT, y se guardan los mismos archivos
(metricas_test.json, predicciones_test.csv, ...), así que analisis/resumen_resultados.py y
analisis/agregar_splits.py funcionan sin cambios. historial.csv es el de XGBoost (una fila
por ronda de boosting); el del autoencoder queda en historial_autoencoder.csv.

Uso:
    python entrenamiento/train_autoencoder_xgb.py                    # split 1
    python entrenamiento/train_autoencoder_xgb.py --benchmark 50     # mide velocidad y termina
    python entrenamiento/train_autoencoder_xgb.py --solo_evaluar     # reusa mejor.pt: solo latentes + XGBoost
    python entrenamiento/train_autoencoder_xgb.py --denoising        # autoencoder denoising (ver abajo)

Variante denoising (--denoising): brillo/contraste y borrado aleatorio se aplican SOLO a la
entrada, y la pérdida es el MSE contra el clip limpio (mismo recorte y volteo, sin corrupción).
Así el autoencoder tiene que "deshacer" esas perturbaciones y el latente se vuelve invariante a
ellas. La pérdida de val (selección de mejor.pt) se mide igual que en el normal (clip limpio ->
clip limpio, recorte central) para que las dos variantes sean comparables; los latentes también
se extraen siempre del clip limpio.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from xgboost import XGBClassifier

from src import config
from src.aumentos import AumentoVideoGPU
from src.datos import cargar_indice, crear_cargador, frames_guardados, leer_clases, particionar
from src.entrenamiento import (DISPOSITIVO, EarlyStopping, Registro, cargar_checkpoint, configurar_precision,
                               configurar_semilla, crear_optimizador, guardar_checkpoint, guardar_json,
                               medir_velocidad, programador_coseno)
from src.evaluacion import dir_experimento, guardar_resultados_test
from src.metricas import graficar_historial
from src.modelos import AutoencoderVideo, contar_parametros

FORMATO = "scratch"


def parsear_argumentos():
    p = argparse.ArgumentParser(description="Autoencoder de video + XGBoost en UCF-101")
    # --- Datos ---
    p.add_argument("--split", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--tam", type=int, default=112)
    # --- Autoencoder ---
    p.add_argument("--dim_latente", type=int, default=256)
    p.add_argument("--epocas", type=int, default=25)
    p.add_argument("--epocas_calentamiento", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--batch_size_eval", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--peso_decay", type=float, default=0.05)
    p.add_argument("--paciencia", type=int, default=5, help="Early stopping sobre la pérdida de reconstrucción en val")
    p.add_argument("--denoising", action="store_true", help="Corrompe solo la entrada y reconstruye el clip limpio")
    p.add_argument("--intensidad_color", type=float, default=0.4, help="Brillo/contraste de la entrada (solo con --denoising)")
    p.add_argument("--prob_borrado", type=float, default=0.5, help="Prob. de borrado aleatorio de la entrada (solo con --denoising)")
    # --- XGBoost ---
    p.add_argument("--arboles", type=int, default=1000, help="Rondas máximas de boosting")
    p.add_argument("--profundidad_arbol", type=int, default=6)
    p.add_argument("--lr_xgb", type=float, default=0.1)
    p.add_argument("--paciencia_xgb", type=int, default=30, help="Early stopping sobre mlogloss en val")
    # --- Ejecución ---
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--fraccion_gpu", type=float, default=0.0,
                   help="Si > 0: tope de memoria de GPU para este proceso (p. ej. 0.35 para correr 2 a la vez)")
    p.add_argument("--nombre", default=None, help="Por defecto autoencoder_xgb o autoencoder_denoising_xgb")
    p.add_argument("--benchmark", type=int, default=0, help="Si > 0: mide N pasos del autoencoder y termina")
    p.add_argument("--reanudar", action="store_true")
    p.add_argument("--solo_evaluar", action="store_true", help="No entrena el autoencoder: usa mejor.pt")
    return p.parse_args()


# =========================================================
# Etapa 1: autoencoder
# =========================================================
def paso_autoencoder(modelo, clips, aumento, optimizador, programador, scaler, dtype, denoising=False):
    clips = clips.to(DISPOSITIVO, non_blocking=True)
    if denoising:
        x, objetivo = aumento.par_denoising(clips)   # entrada corrupta, objetivo limpio
    else:
        x = objetivo = aumento(clips)
    with torch.autocast("cuda", dtype=dtype):
        reconstruccion = modelo(x)
    perdida = F.mse_loss(reconstruccion.float(), objetivo)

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
    return perdida.detach()


@torch.no_grad()
def perdida_reconstruccion(modelo, cargador, aumento, dtype):
    """MSE promedio por video (recorte central, sin volteo)."""
    modelo.eval()
    total, n = 0.0, 0
    for clips, _, _ in cargador:
        x = aumento(clips.to(DISPOSITIVO, non_blocking=True))
        with torch.autocast("cuda", dtype=dtype):
            reconstruccion = modelo(x)
        total += F.mse_loss(reconstruccion.float(), x, reduction="sum").item() / x[0].numel()
        n += len(x)
    return total / n


def entrenar_autoencoder(modelo, cargador_train, cargador_val, aumento_train, aumento_eval, args, dir_salida, registro):
    dtype, scaler = configurar_precision()
    optimizador = crear_optimizador(modelo, args.lr, args.peso_decay)
    pasos_por_epoca = len(cargador_train)
    programador = programador_coseno(optimizador, args.epocas * pasos_por_epoca,
                                     args.epocas_calentamiento * pasos_por_epoca)

    def paso(clips, y):
        return paso_autoencoder(modelo, clips, aumento_train, optimizador, programador, scaler, dtype,
                                args.denoising)

    if args.benchmark > 0:
        modelo.train()
        medir_velocidad(paso, cargador_train, args.benchmark, registro)
        return

    ruta_mejor, ruta_ultimo = dir_salida / "mejor.pt", dir_salida / "ultimo.pt"
    parada = EarlyStopping(args.paciencia)   # maximiza: se le pasa -pérdida
    historial, epoca_inicio = [], 1
    if args.reanudar and ruta_ultimo.exists():
        estado = cargar_checkpoint(ruta_ultimo, modelo, optimizador, programador, scaler, parada)
        historial, epoca_inicio = estado["historial"], estado["epoca"] + 1
        registro(f"Reanudando desde la época {epoca_inicio}")

    for epoca in range(epoca_inicio, args.epocas + 1):
        modelo.train()
        inicio = time.time()
        perdidas = [paso(clips, y) for clips, y, _ in tqdm(cargador_train, desc=f"Época {epoca}/{args.epocas}", leave=False)]
        perdida_train = torch.stack(perdidas).mean().item()
        perdida_val = perdida_reconstruccion(modelo, cargador_val, aumento_eval, dtype)

        historial.append({"epoca": epoca, "perdida_train": perdida_train, "perdida_val": perdida_val,
                          "lr": optimizador.param_groups[0]["lr"], "segundos": time.time() - inicio})
        pd.DataFrame(historial).to_csv(dir_salida / "historial_autoencoder.csv", index=False)

        es_mejor = -perdida_val > parada.mejor
        detener = parada(-perdida_val)
        if es_mejor:
            guardar_checkpoint(ruta_mejor, modelo, optimizador, programador, scaler, parada, epoca, historial, args)
        guardar_checkpoint(ruta_ultimo, modelo, optimizador, programador, scaler, parada, epoca, historial, args)
        registro(f"Época {epoca:3d} | MSE train {perdida_train:.4f} | MSE val {perdida_val:.4f}"
                 f"{' *' if es_mejor else ''} | {historial[-1]['segundos']:.0f}s")
        if detener:
            registro(f"Early stopping (mejor MSE val = {-parada.mejor:.4f})")
            break


# =========================================================
# Etapa 2: vectores latentes + XGBoost
# =========================================================
@torch.no_grad()
def extraer_latentes(modelo, cargador, aumento, dtype, voltear=False):
    """Vector latente de cada video (recorte central, opcionalmente volteado) + etiquetas + posiciones."""
    modelo.eval()
    latentes, ys, posiciones = [], [], []
    for clips, y, pos in tqdm(cargador, desc="Latentes", leave=False):
        x = aumento(clips.to(DISPOSITIVO, non_blocking=True))
        with torch.autocast("cuda", dtype=dtype):
            latentes.append(modelo.codificar(x.flip(-1) if voltear else x).float().cpu())
        ys.append(y)
        posiciones.append(pos)
    return torch.cat(latentes).numpy(), torch.cat(ys).numpy(), torch.cat(posiciones).numpy()


def entrenar_xgboost(z_train, y_train, z_val, y_val, args, registro):
    """XGBoost multiclase con early stopping en val. Devuelve (modelo, historial por ronda)."""
    clasificador = XGBClassifier(n_estimators=args.arboles, max_depth=args.profundidad_arbol,
                                 learning_rate=args.lr_xgb, subsample=0.8, colsample_bytree=0.5,
                                 tree_method="hist", device=DISPOSITIVO, random_state=config.SEMILLA,
                                 eval_metric=["merror", "mlogloss"],   # early stopping usa la última
                                 early_stopping_rounds=args.paciencia_xgb)
    clasificador.fit(z_train, y_train, eval_set=[(z_train, y_train), (z_val, y_val)], verbose=50)

    r = clasificador.evals_result()
    historial = pd.DataFrame({
        "epoca": np.arange(1, len(r["validation_0"]["mlogloss"]) + 1),   # = ronda de boosting
        "perdida_train": r["validation_0"]["mlogloss"],
        "acc_train": 1 - np.array(r["validation_0"]["merror"]),
        "perdida_val": r["validation_1"]["mlogloss"],
        "acc_val": 1 - np.array(r["validation_1"]["merror"]),
    })
    registro(f"XGBoost: {clasificador.best_iteration + 1} rondas | "
             f"val acc {historial.acc_val[clasificador.best_iteration]:.4f}")
    return clasificador, historial


# =========================================================
# Principal
# =========================================================
def main():
    args = parsear_argumentos()
    if args.nombre is None:
        args.nombre = "autoencoder_denoising_xgb" if args.denoising else "autoencoder_xgb"
    configurar_semilla(config.SEMILLA)
    if args.fraccion_gpu > 0:
        # sin tope, el caché de PyTorch + el autotuner de cuDNN reservan ~28 GB aunque el modelo use ~5;
        # con 2 procesos se llena la VRAM y Windows (WDDM) pagina a RAM: todo se vuelve lentísimo
        torch.cuda.set_per_process_memory_fraction(args.fraccion_gpu)
    dir_salida = dir_experimento(args.nombre, args.split)
    dir_salida.mkdir(parents=True, exist_ok=True)
    registro = Registro(dir_salida)
    guardar_json(vars(args), dir_salida / "config.json")

    # --- Datos ---
    indice = cargar_indice()
    nombres_clases = leer_clases()
    etiquetas = indice["etiqueta"].to_numpy()
    particiones, grupos_val = particionar(indice, args.split)
    registro(f"Split {args.split} | train {len(particiones['train'])} | val {len(particiones['val'])} "
             f"(grupos {grupos_val}) | test {len(particiones['test'])}")

    cargador_train = crear_cargador(FORMATO, particiones["train"], etiquetas, args.frames, args.batch_size,
                                    args.workers, aleatorio=True, barajar=True, descartar_ultimo=True)
    def cargador_eval(posiciones, desfase=None):
        return crear_cargador(FORMATO, posiciones, etiquetas, args.frames, args.batch_size_eval,
                              max(1, args.workers // 2), desfase=desfase)

    media, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    corrupcion = dict(intensidad_color=args.intensidad_color, prob_borrado=args.prob_borrado) if args.denoising else {}
    aumento_train = AumentoVideoGPU(args.tam, media, std, entrenamiento=True, escala=(0.5, 1.0), **corrupcion)
    aumento_eval = AumentoVideoGPU(args.tam, media, std, entrenamiento=False)

    # --- Etapa 1: autoencoder ---
    modelo = AutoencoderVideo(args.frames, args.tam, args.dim_latente).to(DISPOSITIVO)
    total, _ = contar_parametros(modelo)
    registro(f"AutoencoderVideo: {total:.1f}M parámetros | latente de {args.dim_latente} dimensiones"
             + (f" | denoising (color {args.intensidad_color}, borrado p={args.prob_borrado})" if args.denoising else ""))
    if not args.solo_evaluar:
        entrenar_autoencoder(modelo, cargador_train, cargador_eval(particiones["val"]),
                             aumento_train, aumento_eval, args, dir_salida, registro)
    if args.benchmark > 0:
        return
    estado = cargar_checkpoint(dir_salida / "mejor.pt", modelo)
    graficar_historial(estado["historial"], dir_salida / "curvas_autoencoder.png", nombre_metrica="(sin métrica)")
    registro(f"Autoencoder: mejor.pt de la época {estado['epoca']}")

    # --- Etapa 2: XGBoost sobre los latentes ---
    dtype, _ = configurar_precision()
    z_train, y_train, _ = extraer_latentes(modelo, cargador_eval(particiones["train"]), aumento_eval, dtype)
    z_val, y_val, _ = extraer_latentes(modelo, cargador_eval(particiones["val"]), aumento_eval, dtype)
    clasificador, historial = entrenar_xgboost(z_train, y_train, z_val, y_val, args, registro)
    clasificador.save_model(dir_salida / "xgboost.json")
    historial.to_csv(dir_salida / "historial.csv", index=False)
    graficar_historial(historial, dir_salida / "curvas.png", nombre_metrica="Accuracy (XGBoost por ronda)")

    # --- Evaluación en test: 2 posiciones temporales x {original, volteado} ---
    n_desfases = frames_guardados(FORMATO) // args.frames
    probs = 0
    for d in range(n_desfases):
        cargador_test = cargador_eval(particiones["test"], desfase=d)
        for voltear in (False, True):
            z_test, y_test, pos_test = extraer_latentes(modelo, cargador_test, aumento_eval, dtype, voltear)
            probs = probs + clasificador.predict_proba(z_test)
    probs /= 2 * n_desfases

    np.savez_compressed(dir_salida / "latentes.npz", z_train=z_train, y_train=y_train, z_val=z_val, y_val=y_val)
    guardar_resultados_test(probs, y_test, pos_test, indice, nombres_clases, dir_salida, registro,
                            vistas_por_video=2 * n_desfases, epoca_mejor=estado["epoca"],
                            rondas_xgboost=clasificador.best_iteration + 1)


if __name__ == "__main__":
    main()
