"""
Resumen de resultados de un clasificador a partir de predicciones_test.csv (no reentrena).

Escribe en resultados/<experimento>/:
  resumen.txt                        métricas, nivel de azar, mejor época, reporte por clase y top-15 confusiones
  matriz_confusion.csv               normalizada por fila (diagonal = recall por clase)
  matriz_confusion_conteos.csv       en número de videos
  matriz_confusion_anotada.png       con los valores >= 0.05 escritos en cada celda

Uso:
    python analisis/resumen_resultados.py vit_pretrained_v2_split1 vit_scratch_v2_split1
"""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src import config
from src.datos import leer_clases


def resumir(nombre_experimento):
    carpeta = config.DIR_RESULTADOS / nombre_experimento
    clases = leer_clases()
    K = len(clases)
    pred = pd.read_csv(carpeta / "predicciones_test.csv")
    metricas = json.loads((carpeta / "metricas_test.json").read_text(encoding="utf-8"))
    historial = pd.read_csv(carpeta / "historial.csv")
    mejor = historial.loc[historial.acc_val.idxmax()]

    # --- Matriz de confusión ---
    cm = confusion_matrix(pred.real, pred.prediccion, labels=clases)
    cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    pd.DataFrame(cm_norm, clases, clases).round(4).to_csv(carpeta / "matriz_confusion.csv")
    pd.DataFrame(cm, clases, clases).to_csv(carpeta / "matriz_confusion_conteos.csv")

    fig, ax = plt.subplots(figsize=(30, 28))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(K), clases, rotation=90, fontsize=7)
    ax.set_yticks(range(K), clases, fontsize=7)
    for i in range(K):
        for j in range(K):
            if cm_norm[i, j] >= 0.05:
                ax.text(j, i, f"{cm_norm[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=4.5,
                        color="white" if cm_norm[i, j] > 0.6 else "black")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusión normalizada por fila — {nombre_experimento} (test)")
    fig.colorbar(im, fraction=0.03)
    fig.tight_layout()
    fig.savefig(carpeta / "matriz_confusion_anotada.png", dpi=130)
    plt.close(fig)

    # --- Reporte y confusiones más frecuentes ---
    reporte = pd.DataFrame(classification_report(pred.real, pred.prediccion, labels=clases,
                                                 output_dict=True, zero_division=0)).T
    pares = sorted(((cm_norm[i, j], cm[i, j], clases[i], clases[j])
                    for i in range(K) for j in range(K) if i != j and cm[i, j] > 0), reverse=True)

    lineas = [
        f"RESULTADOS EN TEST — {nombre_experimento} — split oficial {nombre_experimento.split('split')[-1]} de UCF-101",
        f"  videos de test: {len(pred)} | vistas por video: {metricas.get('vistas_por_video')} | "
        f"mejor época (por val acc): {int(mejor.epoca)} de {len(historial)} (val acc {mejor.acc_val:.4f})",
        "",
        f"accuracy (top-1)        : {metricas['top1']:.4f}",
        f"top-5                   : {metricas['top5']:.4f}",
        f"macro-F1                : {metricas['f1_macro']:.4f}",
        f"acc promedio por clase  : {metricas['acc_promedio_por_clase']:.4f}",
        f"(azar = 1/{K} = {1 / K:.4f})",
        f"clases con F1 = 1.0: {(reporte.loc[clases, 'f1-score'] >= 0.9999).sum()} | "
        f"clases con F1 = 0: {(reporte.loc[clases, 'f1-score'] == 0).sum()}",
        "",
        "REPORTE DE CLASIFICACIÓN (test)",
        reporte.round(3).to_string(),
        "",
        "MATRIZ DE CONFUSIÓN — confusiones más frecuentes (real -> predicho, fracción de la fila y n videos)",
        *[f"  {a:>22s} -> {b:<22s} {f:.2f}  ({n})" for f, n, a, b in pares[:15]],
    ]
    (carpeta / "resumen.txt").write_text("\n".join(lineas), encoding="utf-8")
    print("\n".join(lineas[:12]))
    print(f"-> {carpeta / 'resumen.txt'}\n")


if __name__ == "__main__":
    for nombre in sys.argv[1:]:
        resumir(nombre)
