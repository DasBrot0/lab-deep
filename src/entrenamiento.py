"""
Utilidades de entrenamiento compartidas: precisión mixta, optimizador, scheduler,
early stopping, checkpoints, bucle de entrenamiento de clasificadores,
predicción multi-vista y medición de velocidad (benchmark).
"""
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.aumentos import etiquetas_suaves, perdida_etiquetas_suaves

DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# Configuración general
# =========================================================
def configurar_semilla(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def configurar_precision():
    """
    bf16 si la GPU lo soporta (Ampere en adelante); si no, fp16 con GradScaler.
    Devuelve (dtype, scaler o None).
    """
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16, None
    return torch.float16, torch.amp.GradScaler("cuda")


class Registro:
    """Imprime y guarda en log.txt al mismo tiempo."""

    def __init__(self, dir_salida):
        self.ruta = Path(dir_salida) / "log.txt"

    def __call__(self, mensaje):
        linea = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {mensaje}"
        tqdm.write(linea)
        with open(self.ruta, "a", encoding="utf-8") as f:
            f.write(linea + "\n")


def guardar_json(datos, ruta):
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False, default=str)


# =========================================================
# Optimizador, scheduler y early stopping
# =========================================================
def grupos_parametros(modelo, lr, peso_decay, prefijo_lento=None, factor_lento=1.0):
    """
    Separa los parámetros en grupos:
      - sin weight decay: biases, LayerNorm/BatchNorm y embeddings posicionales
      - con lr reducido (lr * factor_lento): los que empiezan con `prefijo_lento`
        (el backbone preentrenado, para no destruir lo que ya sabe)
    """
    grupos = {}
    for nombre, p in modelo.named_parameters():
        if not p.requires_grad:
            continue
        sin_decay = p.ndim <= 1 or "pos_" in nombre
        lento = prefijo_lento is not None and nombre.startswith(prefijo_lento)
        clave = (sin_decay, lento)
        if clave not in grupos:
            grupos[clave] = {"params": [], "weight_decay": 0.0 if sin_decay else peso_decay,
                             "lr": lr * (factor_lento if lento else 1.0)}
        grupos[clave]["params"].append(p)
    return list(grupos.values())


def crear_optimizador(modelo, lr, peso_decay, prefijo_lento=None, factor_lento=1.0):
    grupos = grupos_parametros(modelo, lr, peso_decay, prefijo_lento, factor_lento)
    return torch.optim.AdamW(grupos, betas=(0.9, 0.999), fused=torch.cuda.is_available())


def programador_coseno(optimizador, pasos_totales, pasos_calentamiento):
    """Warmup lineal y luego decaimiento coseno hasta 0 (se actualiza en cada paso, no en cada época)."""
    def factor(paso):
        if paso < pasos_calentamiento:
            return (paso + 1) / max(1, pasos_calentamiento)
        progreso = (paso - pasos_calentamiento) / max(1, pasos_totales - pasos_calentamiento)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progreso)))
    return torch.optim.lr_scheduler.LambdaLR(optimizador, factor)


class EarlyStopping:
    """Detiene el entrenamiento si la métrica (a maximizar) no mejora en `paciencia` épocas."""

    def __init__(self, paciencia=10, delta_min=0.0):
        self.paciencia = paciencia
        self.delta_min = delta_min
        self.mejor = -float("inf")
        self.contador = 0

    def __call__(self, valor):
        """Devuelve True si hay que detenerse."""
        if valor > self.mejor + self.delta_min:
            self.mejor = valor
            self.contador = 0
        else:
            self.contador += 1
        return self.contador >= self.paciencia

    def state_dict(self):
        return {"mejor": self.mejor, "contador": self.contador}

    def load_state_dict(self, estado):
        self.mejor, self.contador = estado["mejor"], estado["contador"]


# =========================================================
# Checkpoints
# =========================================================
def guardar_checkpoint(ruta, modelo, optimizador, programador, scaler, parada, epoca, historial, args):
    torch.save({
        "modelo": modelo.state_dict(),
        "optimizador": optimizador.state_dict(),
        "programador": programador.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "parada": parada.state_dict(),
        "epoca": epoca,
        "historial": historial,
        "args": vars(args),
    }, ruta)


def cargar_checkpoint(ruta, modelo, optimizador=None, programador=None, scaler=None, parada=None):
    estado = torch.load(ruta, map_location="cpu", weights_only=False)
    modelo.load_state_dict(estado["modelo"])
    if optimizador is not None:
        optimizador.load_state_dict(estado["optimizador"])
    if programador is not None:
        programador.load_state_dict(estado["programador"])
    if scaler is not None and estado["scaler"] is not None:
        scaler.load_state_dict(estado["scaler"])
    if parada is not None:
        parada.load_state_dict(estado["parada"])
    return estado


# =========================================================
# Pasos de entrenamiento / evaluación de un clasificador
# =========================================================
def paso_entrenamiento(modelo, clips, y, aumento, mezcla, suavizado, num_clases,
                       optimizador, programador, scaler, dtype, max_norma=1.0):
    """Un paso de optimización. Devuelve (pérdida, aciertos aproximados)."""
    clips = clips.to(DISPOSITIVO, non_blocking=True)
    y = y.to(DISPOSITIVO, non_blocking=True)
    x = aumento(clips)
    if mezcla is not None:
        x, objetivo = mezcla(x, y)
    else:
        objetivo = etiquetas_suaves(y, num_clases, suavizado)

    with torch.autocast("cuda", dtype=dtype):
        logits = modelo(x)
    perdida = perdida_etiquetas_suaves(logits, objetivo)

    optimizador.zero_grad(set_to_none=True)
    if scaler is not None:
        scaler.scale(perdida).backward()
        scaler.unscale_(optimizador)
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norma)
        scaler.step(optimizador)
        scaler.update()
    else:
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norma)
        optimizador.step()
    programador.step()

    aciertos = (logits.argmax(1) == objetivo.argmax(1)).sum()
    return perdida.detach(), aciertos


@torch.no_grad()
def evaluar_perdida(modelo, cargador, aumento, dtype):
    """Pérdida y accuracy en un conjunto (una vista por video: clip central, sin volteo)."""
    modelo.eval()
    perdida_total, aciertos, total = 0.0, 0, 0
    for clips, y, _ in cargador:
        clips, y = clips.to(DISPOSITIVO, non_blocking=True), y.to(DISPOSITIVO, non_blocking=True)
        with torch.autocast("cuda", dtype=dtype):
            logits = modelo(aumento(clips))
        perdida_total += F.cross_entropy(logits.float(), y, reduction="sum").item()
        aciertos += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return perdida_total / total, aciertos / total


@torch.no_grad()
def predecir_multivista(modelo, crear_cargador_desfase, n_desfases, aumento, dtype):
    """
    Predicción en test promediando varias vistas por video:
    `n_desfases` posiciones temporales distintas x {original, volteado}.

    `crear_cargador_desfase(d)` debe devolver un DataLoader (sin barajar) con desfase temporal d.
    Devuelve (probabilidades [N, C], etiquetas [N], posiciones [N]).
    """
    modelo.eval()
    suma_probs, etiquetas, posiciones = None, None, None
    for d in range(n_desfases):
        probs_d, y_d, pos_d = [], [], []
        for clips, y, pos in tqdm(crear_cargador_desfase(d), desc=f"Test vista temporal {d + 1}/{n_desfases}", leave=False):
            x = aumento(clips.to(DISPOSITIVO, non_blocking=True))
            with torch.autocast("cuda", dtype=dtype):
                p = modelo(x).float().softmax(-1) + modelo(x.flip(-1)).float().softmax(-1)
            probs_d.append(p.cpu())
            y_d.append(y)
            pos_d.append(pos)
        probs_d = torch.cat(probs_d)
        suma_probs = probs_d if suma_probs is None else suma_probs + probs_d
        etiquetas, posiciones = torch.cat(y_d), torch.cat(pos_d)
    probs = suma_probs / (2 * n_desfases)
    return probs.numpy(), etiquetas.numpy(), posiciones.numpy()


# =========================================================
# Bucle completo de un clasificador
# =========================================================
def entrenar_clasificador(modelo, cargador_train, cargador_val, aumento_train, aumento_eval,
                          args, dir_salida, num_clases, mezcla=None,
                          prefijo_lento=None, factor_lento=1.0):
    """
    Entrena con AdamW + warmup/coseno + early stopping sobre el accuracy de validación.
    Guarda en `dir_salida`:  mejor.pt, ultimo.pt, historial.csv, log.txt
    Si args.reanudar y existe ultimo.pt, continúa desde ahí.
    """
    dir_salida = Path(dir_salida)
    registro = Registro(dir_salida)
    dtype, scaler = configurar_precision()

    optimizador = crear_optimizador(modelo, args.lr, args.peso_decay, prefijo_lento, factor_lento)
    pasos_por_epoca = len(cargador_train)
    programador = programador_coseno(optimizador, args.epocas * pasos_por_epoca,
                                     args.epocas_calentamiento * pasos_por_epoca)
    parada = EarlyStopping(args.paciencia)
    historial, epoca_inicio = [], 1

    ruta_ultimo, ruta_mejor = dir_salida / "ultimo.pt", dir_salida / "mejor.pt"
    if args.reanudar and ruta_ultimo.exists():
        estado = cargar_checkpoint(ruta_ultimo, modelo, optimizador, programador, scaler, parada)
        historial, epoca_inicio = estado["historial"], estado["epoca"] + 1
        registro(f"Reanudando desde la época {epoca_inicio} (mejor val acc = {parada.mejor:.4f})")

    registro(f"Precisión: {dtype} | pasos por época: {pasos_por_epoca} | épocas: {args.epocas}")
    for epoca in range(epoca_inicio, args.epocas + 1):
        # --- Entrenamiento ---
        modelo.train()
        inicio = time.time()
        perdida_suma, aciertos, vistos = torch.zeros((), device=DISPOSITIVO), torch.zeros((), device=DISPOSITIVO), 0
        barra = tqdm(cargador_train, desc=f"Época {epoca}/{args.epocas}", leave=False)
        for clips, y, _ in barra:
            perdida, ok = paso_entrenamiento(modelo, clips, y, aumento_train, mezcla, args.suavizado,
                                             num_clases, optimizador, programador, scaler, dtype)
            perdida_suma += perdida * len(y)
            aciertos += ok
            vistos += len(y)
        perdida_train, acc_train = (perdida_suma / vistos).item(), (aciertos / vistos).item()
        tiempo_train = time.time() - inicio

        # --- Validación ---
        perdida_val, acc_val = evaluar_perdida(modelo, cargador_val, aumento_eval, dtype)

        fila = {"epoca": epoca, "perdida_train": perdida_train, "acc_train": acc_train,
                "perdida_val": perdida_val, "acc_val": acc_val,
                "lr": optimizador.param_groups[0]["lr"], "segundos": time.time() - inicio,
                "segundos_train": tiempo_train}
        historial.append(fila)
        pd.DataFrame(historial).to_csv(dir_salida / "historial.csv", index=False)

        es_mejor = acc_val > parada.mejor
        detener = parada(acc_val)
        if es_mejor:
            guardar_checkpoint(ruta_mejor, modelo, optimizador, programador, scaler, parada, epoca, historial, args)
        guardar_checkpoint(ruta_ultimo, modelo, optimizador, programador, scaler, parada, epoca, historial, args)

        registro(f"Época {epoca:3d} | train loss {perdida_train:.4f} acc {acc_train:.4f} | "
                 f"val loss {perdida_val:.4f} acc {acc_val:.4f}{' *' if es_mejor else ''} | "
                 f"{fila['segundos']:.0f}s")
        if detener:
            registro(f"Early stopping: {args.paciencia} épocas sin mejorar (mejor val acc = {parada.mejor:.4f})")
            break
    return historial


# =========================================================
# Benchmark
# =========================================================
def medir_velocidad(funcion_paso, cargador, n_pasos, registro, calentamiento=5):
    """
    Ejecuta `calentamiento + n_pasos` pasos de entrenamiento y estima el tiempo por época.
    `funcion_paso(clips, y)` debe ejecutar un paso completo (forward + backward + optimizador).
    """
    iterador = iter(cargador)
    for i in tqdm(range(calentamiento + n_pasos), desc="Benchmark"):
        if i == calentamiento:
            torch.cuda.synchronize()
            inicio = time.time()
        try:
            lote = next(iterador)
        except StopIteration:
            iterador = iter(cargador)
            lote = next(iterador)
        funcion_paso(lote[0], lote[1])
    torch.cuda.synchronize()
    seg_por_paso = (time.time() - inicio) / n_pasos
    memoria = torch.cuda.max_memory_allocated() / 2**30
    registro(f"BENCHMARK: {seg_por_paso:.3f} s/paso | {len(cargador)} pasos/época -> "
             f"~{seg_por_paso * len(cargador) / 60:.1f} min/época (sin validación) | "
             f"memoria GPU máx: {memoria:.1f} GB")
    return seg_por_paso
