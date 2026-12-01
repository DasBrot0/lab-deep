"""
Resumen de la red siamesa a partir de embeddings.npz (no reentrena).

Para cada experimento resultados/<nombre>/ (ej. siamese_split1) escribe:
  resumen.txt                         métricas de recuperación + clasificación k-NN + top-15 confusiones
  recuperacion_por_clase.csv          Recall@1, Precision@5 y AP por clase (consultas de test vs galería train+val)
  reporte_clasificacion_knn.csv       precision / recall / F1 por clase del clasificador k-NN (k=5) sobre los embeddings
  matriz_confusion_knn.csv / _anotada.png
Si se pasan varios splits, además escribe resultados/<base>_agregado/resumen.txt con media ± std entre splits.

Uso:
    python analisis/resumen_siamesa.py siamese_split1
    python analisis/resumen_siamesa.py siamese_split1 siamese_split2 siamese_split3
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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src import config
from src.datos import leer_clases


def por_consulta(emb_q, y_q, emb_g, y_g, k_vecinos=5):
    """Recall@1, Precision@5, AP y predicción k-NN para cada consulta."""
    sim = emb_q @ emb_g.T
    orden = np.argsort(-sim, axis=1)
    aciertos = y_g[orden] == y_q[:, None]
    acumulado = np.cumsum(aciertos, axis=1)
    rango = np.arange(1, aciertos.shape[1] + 1)
    ap = (acumulado / rango * aciertos).sum(1) / np.maximum(aciertos.sum(1), 1)
    votos = y_g[orden[:, :k_vecinos]]
    pred_knn = np.array([np.bincount(v).argmax() for v in votos])
    return aciertos[:, 0].astype(float), aciertos[:, :5].mean(1), ap, pred_knn


def resumir(nombre):
    carpeta = config.DIR_RESULTADOS / nombre
    clases = leer_clases()
    K = len(clases)
    d = np.load(carpeta / "embeddings.npz")
    metricas = json.loads((carpeta / "metricas_recuperacion.json").read_text(encoding="utf-8"))
    r1, p5, ap, pred = por_consulta(d["emb_test"], d["y_test"], d["emb_galeria"], d["y_galeria"])
    y = d["y_test"]

    # --- Recuperación por clase ---
    por_clase = pd.DataFrame({"clase": [clases[i] for i in y], "recall@1": r1, "precision@5": p5, "AP": ap}) \
        .groupby("clase").mean().reindex(clases)
    por_clase.round(4).to_csv(carpeta / "recuperacion_por_clase.csv")

    # --- Clasificación k-NN sobre los embeddings ---
    y_nom, p_nom = [clases[i] for i in y], [clases[i] for i in pred]
    reporte = pd.DataFrame(classification_report(y_nom, p_nom, labels=clases, output_dict=True, zero_division=0)).T
    reporte.round(4).to_csv(carpeta / "reporte_clasificacion_knn.csv")
    cm = confusion_matrix(y_nom, p_nom, labels=clases, normalize="true")
    pd.DataFrame(cm, clases, clases).round(4).to_csv(carpeta / "matriz_confusion_knn.csv")
    fig, ax = plt.subplots(figsize=(30, 28))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(K), clases, rotation=90, fontsize=7)
    ax.set_yticks(range(K), clases, fontsize=7)
    for i in range(K):
        for j in range(K):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=4.5,
                        color="white" if cm[i, j] > 0.6 else "black")
    ax.set_xlabel("Predicción k-NN")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusión del k-NN (k=5) sobre embeddings — {nombre} (test)")
    fig.colorbar(im, fraction=0.03)
    fig.tight_layout()
    fig.savefig(carpeta / "matriz_confusion_knn_anotada.png", dpi=130)
    plt.close(fig)

    pares = sorted(((cm[i, j], clases[i], clases[j]) for i in range(K) for j in range(K) if i != j), reverse=True)
    principal = metricas["test_vs_galeria_train"]
    resumen = {
        "recall@1": principal["recall@1"], "recall@5": principal["recall@5"], "recall@10": principal["recall@10"],
        "precision@5": principal["precision@5"], "mAP": principal["mAP"],
        "acc_knn5": accuracy_score(y, pred), "f1_macro_knn5": f1_score(y, pred, average="macro"),
    }
    texto = [
        f"RED SIAMESA — {nombre} — consultas = test ({len(y)} videos), galería = train+val ({len(d['y_galeria'])} videos)",
        f"  mejor época (por val mAP): {metricas.get('epoca_mejor')}", "",
        *[f"{k:15s}: {v:.4f}" for k, v in resumen.items()],
        f"(azar: recall@1 ≈ precision@k ≈ mAP ≈ 1/{K} = {1 / K:.4f})", "",
        "Métricas test contra test (solo referencia; ahí sí hay clips del mismo grupo):",
        *[f"  {k}: {v:.4f}" for k, v in metricas["test_vs_test"].items()], "",
        "PEORES 10 CLASES POR AP", por_clase.sort_values("AP").head(10).round(3).to_string(), "",
        "REPORTE DE CLASIFICACIÓN k-NN (macro / weighted)", reporte.tail(3).round(4).to_string(), "",
        "CONFUSIONES MÁS FRECUENTES DEL k-NN (real -> predicho, fracción de la fila)",
        *[f"  {a:>22s} -> {b:<22s} {f:.2f}" for f, a, b in pares[:15]],
    ]
    (carpeta / "resumen.txt").write_text("\n".join(texto), encoding="utf-8")
    print("\n".join(texto[:12]))
    return resumen


if __name__ == "__main__":
    nombres = sys.argv[1:]
    resultados = {n: resumir(n) for n in nombres}
    if len(nombres) > 1:
        tabla = pd.DataFrame(resultados).T
        base = nombres[0].rsplit("_split", 1)[0]
        salida = config.DIR_RESULTADOS / f"{base}_agregado"
        salida.mkdir(exist_ok=True)
        lineas = [f"RED SIAMESA — media ± std entre {len(nombres)} splits", tabla.round(4).to_string(), ""]
        lineas += [f"{c:15s}: {tabla[c].mean():.4f} ± {tabla[c].std(ddof=1):.4f}" for c in tabla.columns]
        (salida / "resumen.txt").write_text("\n".join(lineas), encoding="utf-8")
        print("\n".join(lineas))
