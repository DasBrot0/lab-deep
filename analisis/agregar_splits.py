"""
Agrega los resultados de un modelo sobre los splits oficiales disponibles (1, 2, 3):
media ± desviación estándar muestral entre splits (equivalente a los folds de una validación cruzada).

Lee resultados/<modelo>_split<k>/predicciones_test.csv y escribe en resultados/<modelo>_agregado/:
  resumen.txt                          línea por split + media ± std + reporte por clase + top-15 confusiones
  reporte_clasificacion.csv            precision / recall / F1 / soporte por clase (media ± std)
  matriz_confusion_media.csv / _std.csv / _media_std.csv
  matriz_confusion.png                 media y desviación estándar lado a lado

Uso:
    python analisis/agregar_splits.py vit_pretrained_v2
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src import config
from src.datos import leer_clases


def pm(media, std, d=3):
    return f"{media:.{d}f} ± {std:.{d}f}"


def agregar(modelo):
    clases = leer_clases()
    K = len(clases)
    carpetas = [config.DIR_RESULTADOS / f"{modelo}_split{k}" for k in (1, 2, 3)]
    carpetas = [c for c in carpetas if (c / "predicciones_test.csv").exists()]
    if not carpetas:
        raise FileNotFoundError(f"No hay predicciones_test.csv para {modelo}")
    salida = config.DIR_RESULTADOS / f"{modelo}_agregado"
    salida.mkdir(exist_ok=True)
    sd = (lambda x, **kw: x.std(ddof=1, **kw)) if len(carpetas) > 1 else (lambda x, **kw: np.zeros_like(x.mean(**kw)))

    f1s, accs, top5s, cms, prfs, soportes, lineas = [], [], [], [], [], [], []
    for c in carpetas:
        pred = pd.read_csv(c / "predicciones_test.csv")
        metricas = json.loads((c / "metricas_test.json").read_text(encoding="utf-8"))
        hist = pd.read_csv(c / "historial.csv")
        y, yp = pred.real, pred.prediccion
        f1s.append(f1_score(y, yp, labels=clases, average="macro", zero_division=0))
        accs.append(accuracy_score(y, yp))
        top5s.append(metricas["top5"])
        cms.append(confusion_matrix(y, yp, labels=clases, normalize="true"))
        p, r, f, s = precision_recall_fscore_support(y, yp, labels=clases, zero_division=0)
        prfs.append(np.stack([p, r, f], 1))
        soportes.append(s)
        lineas.append(f"  {c.name} (n={len(pred)}): macro-F1 {f1s[-1]:.4f}  acc {accs[-1]:.4f}  top-5 {top5s[-1]:.4f}"
                      f" | mejor val acc {hist.acc_val.max():.4f} (época {int(hist.epoca[hist.acc_val.idxmax()])}"
                      f" de {len(hist)})")
    f1s, accs, top5s, cms, prfs, soportes = map(np.array, (f1s, accs, top5s, cms, prfs, soportes))

    # --- Reporte de clasificación (media ± std entre splits) ---
    m, s = prfs.mean(0), sd(prfs, axis=0)
    reporte = pd.DataFrame({col: [pm(m[i, j], s[i, j]) for i in range(K)]
                            for j, col in enumerate(["precision", "recall", "f1"])}, index=clases)
    reporte["soporte"] = [pm(a, b, 1) for a, b in zip(soportes.mean(0), sd(soportes.astype(float), axis=0))]
    macro = prfs.mean(1)
    reporte.loc["macro avg"] = [pm(macro[:, j].mean(), sd(macro[:, j])) for j in range(3)] + \
                               [pm(soportes.sum(1).mean(), sd(soportes.sum(1).astype(float)), 1)]
    reporte.loc["accuracy"] = ["", "", pm(accs.mean(), sd(accs)), ""]
    reporte.to_csv(salida / "reporte_clasificacion.csv", encoding="utf-8-sig")

    # --- Matriz de confusión (media y std) ---
    cm_m, cm_s = cms.mean(0), sd(cms, axis=0)
    pd.DataFrame(cm_m, clases, clases).round(4).to_csv(salida / "matriz_confusion_media.csv")
    pd.DataFrame(cm_s, clases, clases).round(4).to_csv(salida / "matriz_confusion_std.csv")
    pd.DataFrame([[pm(cm_m[i, j], cm_s[i, j], 2) for j in range(K)] for i in range(K)], clases, clases) \
        .to_csv(salida / "matriz_confusion_media_std.csv", encoding="utf-8-sig")

    fig, axs = plt.subplots(1, 2, figsize=(46, 22))
    for ax, mat, titulo, cmap, vmax in [(axs[0], cm_m, "media", "Blues", 1.0),
                                        (axs[1], cm_s, "desviación estándar", "Oranges", None)]:
        im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=vmax)
        ax.set_xticks(range(K), clases, rotation=90, fontsize=6)
        ax.set_yticks(range(K), clases, fontsize=6)
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
        ax.set_title(f"Matriz de confusión normalizada por fila — {titulo} de {len(carpetas)} splits ({modelo})")
        for i in range(K):
            for j in range(K):
                if mat[i, j] >= 0.05:
                    ax.text(j, i, f"{mat[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=4,
                            color="white" if mat[i, j] > 0.6 * mat.max() else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(salida / "matriz_confusion.png", dpi=110)
    plt.close(fig)

    # --- Resumen ---
    pares = sorted(((cm_m[i, j], cm_s[i, j], clases[i], clases[j])
                    for i in range(K) for j in range(K) if i != j), reverse=True)
    texto = [
        f"SPLITS OFICIALES DE UCF-101 — modelo={modelo} — {len(carpetas)} splits",
        *lineas, "",
        f"macro-F1 : {pm(f1s.mean(), sd(f1s), 4)}",
        f"accuracy : {pm(accs.mean(), sd(accs), 4)}",
        f"top-5    : {pm(top5s.mean(), sd(top5s), 4)}",
        f"(azar = {1 / K:.4f}; ± = desviación estándar muestral entre splits)", "",
        "REPORTE DE CLASIFICACIÓN (media ± std entre splits)", reporte.to_string(), "",
        "MATRIZ DE CONFUSIÓN — confusiones más frecuentes (real -> predicho, media ± std)",
        *[f"  {a:>22s} -> {b:<22s} {pm(m_, s_, 2)}" for m_, s_, a, b in pares[:15]],
    ]
    (salida / "resumen.txt").write_text("\n".join(texto), encoding="utf-8")
    print("\n".join(texto[:len(lineas) + 6]))
    print(f"-> {salida}")


if __name__ == "__main__":
    for nombre in sys.argv[1:]:
        agregar(nombre)
