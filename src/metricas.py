"""
Métricas y gráficos: clasificación (top-1/top-5, macro-F1, accuracy promedio por clase,
matriz de confusión) y recuperación (Recall@k, Precision@k, mAP, t-SNE, ejemplos).
"""
import matplotlib
matplotlib.use("Agg")   # los scripts corren sin ventana; las figuras se guardan en PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import classification_report, confusion_matrix, f1_score


# =========================================================
# Clasificación
# =========================================================
def metricas_clasificacion(probs, y):
    """
    top1, top5, accuracy promedio por clase y macro-F1.
    Como las clases están levemente desbalanceadas (100 a 167 videos), se reportan
    también las métricas promediadas por clase y no solo el top-1 global.
    """
    pred = probs.argmax(1)
    top5 = np.argsort(-probs, axis=1)[:, :5]
    matriz = confusion_matrix(y, pred, labels=np.arange(probs.shape[1]))
    acc_por_clase = matriz.diagonal() / np.maximum(matriz.sum(1), 1)
    return {
        "top1": float((pred == y).mean()),
        "top5": float((top5 == y[:, None]).any(1).mean()),
        "acc_promedio_por_clase": float(acc_por_clase.mean()),
        "f1_macro": float(f1_score(y, pred, average="macro")),
        "n_videos": int(len(y)),
    }


def guardar_reporte_clasificacion(probs, y, nombres_clases, ruta_csv):
    pred = probs.argmax(1)
    reporte = classification_report(y, pred, labels=np.arange(len(nombres_clases)),
                                    target_names=nombres_clases, output_dict=True, zero_division=0)
    pd.DataFrame(reporte).T.to_csv(ruta_csv)


def graficar_matriz_confusion(probs, y, nombres_clases, ruta_png):
    pred = probs.argmax(1)
    matriz = confusion_matrix(y, pred, labels=np.arange(len(nombres_clases)), normalize="true")
    fig, ax = plt.subplots(figsize=(22, 20))
    im = ax.imshow(matriz, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(nombres_clases)))
    ax.set_yticks(range(len(nombres_clases)))
    ax.set_xticklabels(nombres_clases, rotation=90, fontsize=6)
    ax.set_yticklabels(nombres_clases, fontsize=6)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de confusión normalizada por fila (test)")
    fig.colorbar(im, fraction=0.03)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=110)
    plt.close(fig)


def graficar_historial(historial, ruta_png, metrica="acc", nombre_metrica="Accuracy"):
    """Curvas de pérdida y métrica (train vs val) por época."""
    df = pd.DataFrame(historial)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    axs[0].plot(df.epoca, df.perdida_train, label="train")
    if "perdida_val" in df:
        axs[0].plot(df.epoca, df.perdida_val, label="val")
    axs[0].set_title("Pérdida")
    axs[0].set_xlabel("época")
    axs[0].legend()
    for col, etiqueta in ((f"{metrica}_train", "train"), (f"{metrica}_val", "val")):
        if col in df:
            axs[1].plot(df.epoca, df[col], label=etiqueta)
    axs[1].set_title(nombre_metrica)
    axs[1].set_xlabel("época")
    axs[1].legend()
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=110)
    plt.close(fig)


# =========================================================
# Recuperación (red siamesa)
# =========================================================
@torch.no_grad()
def metricas_recuperacion(emb_consulta, y_consulta, emb_galeria, y_galeria,
                          ks=(1, 5, 10), misma_coleccion=False, k_vecinos=5, bloque=1024):
    """
    Para cada video de consulta se ordena la galería por similitud coseno
    (los embeddings ya están normalizados) y se mide:
      - Recall@k:    % de consultas con al menos un video de su clase entre los k primeros
      - Precision@k: % promedio de videos de su clase entre los k primeros
      - mAP:         average precision sobre el ranking completo, promediada
      - acc_knn:     clasificación por voto de los k_vecinos más cercanos
    Si misma_coleccion=True (consulta = galería), se excluye a sí mismo del ranking.
    """
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    q = torch.as_tensor(emb_consulta, device=dispositivo).float()
    g = torch.as_tensor(emb_galeria, device=dispositivo).float()
    yq = torch.as_tensor(y_consulta, device=dispositivo)
    yg = torch.as_tensor(y_galeria, device=dispositivo)

    recall = {k: [] for k in ks}
    precision = {k: [] for k in ks}
    ap, knn = [], []
    for ini in range(0, len(q), bloque):
        sim = q[ini:ini + bloque] @ g.T
        if misma_coleccion:
            filas = torch.arange(sim.shape[0], device=dispositivo)
            sim[filas, filas + ini] = -float("inf")
        orden = sim.argsort(dim=1, descending=True)
        if misma_coleccion:
            orden = orden[:, :-1]                      # el propio video quedó al final
        aciertos = yg[orden] == yq[ini:ini + bloque, None]  # [b, G] bool

        for k in ks:
            recall[k].append(aciertos[:, :k].any(1).float())
            precision[k].append(aciertos[:, :k].float().mean(1))

        acumulado = aciertos.float().cumsum(1)
        rango = torch.arange(1, aciertos.shape[1] + 1, device=dispositivo)
        relevantes = aciertos.sum(1).clamp(min=1)
        ap.append(((acumulado / rango) * aciertos).sum(1) / relevantes)

        votos = yg[orden[:, :k_vecinos]]
        knn.append((votos.mode(dim=1).values == yq[ini:ini + bloque]).float())

    resultado = {f"recall@{k}": torch.cat(recall[k]).mean().item() for k in ks}
    resultado.update({f"precision@{k}": torch.cat(precision[k]).mean().item() for k in ks})
    resultado["mAP"] = torch.cat(ap).mean().item()
    resultado[f"acc_knn{k_vecinos}"] = torch.cat(knn).mean().item()
    return resultado


def graficar_tsne(embeddings, y, nombres_clases, ruta_png, n_clases=10, semilla=42):
    """t-SNE 2D de los embeddings de `n_clases` clases elegidas al azar."""
    rng = np.random.default_rng(semilla)
    clases = rng.choice(np.unique(y), size=min(n_clases, len(np.unique(y))), replace=False)
    mascara = np.isin(y, clases)
    puntos = TSNE(n_components=2, perplexity=30, random_state=semilla, init="pca").fit_transform(embeddings[mascara])

    fig, ax = plt.subplots(figsize=(10, 8))
    for c in clases:
        m = y[mascara] == c
        ax.scatter(puntos[m, 0], puntos[m, 1], s=12, alpha=0.7, label=nombres_clases[c])
    ax.set_title(f"t-SNE de embeddings (test, {len(clases)} clases)")
    ax.legend(markerscale=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=110)
    plt.close(fig)


def graficar_ejemplos_recuperacion(emb_consulta, y_consulta, pos_consulta, emb_galeria, y_galeria, pos_galeria,
                                   clips, nombres_clases, ruta_png, n_consultas=6, top=5, semilla=42):
    """
    Una fila por consulta: frame central del video consultado + los `top` videos más
    parecidos de la galería (borde verde = misma clase, rojo = otra clase).
    `clips` es el memmap [N, S, H, W, 3] para sacar el frame central.
    """
    rng = np.random.default_rng(semilla)
    elegidas = rng.choice(len(emb_consulta), n_consultas, replace=False)
    sim = emb_consulta[elegidas] @ emb_galeria.T
    vecinos = np.argsort(-sim, axis=1)[:, :top]
    centro = clips.shape[1] // 2

    fig, axs = plt.subplots(n_consultas, top + 1, figsize=(2.6 * (top + 1), 2.3 * n_consultas))
    for fila, (i, idx_vecinos) in enumerate(zip(elegidas, vecinos)):
        ax = axs[fila, 0]
        ax.imshow(clips[pos_consulta[i], centro])
        ax.set_title(f"CONSULTA\n{nombres_clases[y_consulta[i]]}", fontsize=8, fontweight="bold")
        ax.axis("off")
        for col, j in enumerate(idx_vecinos, start=1):
            ax = axs[fila, col]
            ax.imshow(clips[pos_galeria[j], centro])
            correcto = y_galeria[j] == y_consulta[i]
            ax.set_title(nombres_clases[y_galeria[j]], fontsize=8, color="green" if correcto else "red")
            for borde in ax.spines.values():
                borde.set_edgecolor("green" if correcto else "red")
                borde.set_linewidth(3)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Recuperación de videos similares (test -> galería train)", fontsize=12)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=100)
    plt.close(fig)
