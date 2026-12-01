"""Análisis exploratorio de UCF-101: balance de clases, splits y metadata de video.

Uso:  python analisis/analisis_ucf101.py
Salidas en analisis/salidas/: CSVs + gráficos PNG + resumen.txt
"""
import os, re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
VID_DIR = ROOT / "lab" / "UCF-101"
SPLIT_DIR = ROOT / "lab" / "ucfTrainTestlist"
OUT = ROOT / "analisis" / "salidas"
OUT.mkdir(parents=True, exist_ok=True)

PAT = re.compile(r"v_(?P<cls>.+)_g(?P<g>\d+)_c(?P<c>\d+)\.avi", re.I)


def meta(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return n, fps, w, h


def main():
    # ---------- índice de videos ----------
    rows = []
    for p in sorted(VID_DIR.glob("*/*.avi")):
        m = PAT.match(p.name)
        rows.append(dict(path=str(p), rel=f"{p.parent.name}/{p.name}", clase=p.parent.name,
                         grupo=int(m["g"]), clip=int(m["c"]), mb=p.stat().st_size / 2**20))
    df = pd.DataFrame(rows)

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        res = list(ex.map(meta, df.path, chunksize=64))
    df[["frames", "fps", "ancho", "alto"]] = pd.DataFrame(res)
    df["duracion_s"] = df.frames / df.fps.replace(0, np.nan)

    # ---------- splits ----------
    classes = pd.read_csv(SPLIT_DIR / "classInd.txt", sep=" ", header=None, names=["idx", "clase"])
    for k in (1, 2, 3):
        tr = set(l.split()[0] for l in open(SPLIT_DIR / f"trainlist0{k}.txt") if l.strip())
        te = set(l.strip() for l in open(SPLIT_DIR / f"testlist0{k}.txt") if l.strip())
        # ojo: el archivo dice HandStandPushups pero la carpeta es HandstandPushups
        norm = lambda s: s.lower()
        tr, te = {norm(x) for x in tr}, {norm(x) for x in te}
        df[f"split{k}"] = df.rel.str.lower().map(lambda r: "train" if r in tr else ("test" if r in te else "NA"))
    df.drop(columns="path").to_csv(OUT / "videos_metadata.csv", index=False)

    # ---------- balance por clase ----------
    por_clase = df.groupby("clase").agg(videos=("rel", "size"), grupos=("grupo", "nunique"),
                                         frames_med=("frames", "median"), dur_med=("duracion_s", "median"))
    for k in (1, 2, 3):
        c = df.groupby(["clase", f"split{k}"]).size().unstack(fill_value=0)
        por_clase[f"train{k}"] = c.get("train", 0)
        por_clase[f"test{k}"] = c.get("test", 0)
    por_clase = por_clase.sort_values("videos")
    por_clase.to_csv(OUT / "balance_por_clase.csv")

    v = por_clase.videos
    t1 = por_clase.train1
    lines = []
    P = lines.append
    P("=== UCF-101: resumen ===")
    P(f"Videos: {len(df)} | Clases: {df.clase.nunique()} | classInd: {len(classes)}")
    P(f"Videos sin asignar a split1 (NA): {(df.split1 == 'NA').sum()}")
    for k in (1, 2, 3):
        P(f"Split {k}: train={(df[f'split{k}']=='train').sum()}  test={(df[f'split{k}']=='test').sum()}")
    P("\n--- Balance (videos por clase, total) ---")
    P(f"min={v.min()} ({v.idxmin()})  max={v.max()} ({v.idxmax()})  media={v.mean():.1f}  std={v.std():.1f}")
    P(f"Ratio desbalance max/min = {v.max()/v.min():.2f}   CV = {v.std()/v.mean():.3f}")
    p = v / v.sum()
    P(f"Entropía normalizada = {-(p*np.log(p)).sum()/np.log(len(p)):.4f}  (1.0 = perfectamente balanceado)")
    P(f"Split1 train: min={t1.min()} max={t1.max()} ratio={t1.max()/t1.min():.2f}")
    P(f"Clases con < 100 videos: {(v<100).sum()}   con >= 150: {(v>=150).sum()}")
    P("\n10 clases con menos videos:\n" + v.head(10).to_string())
    P("\n10 clases con más videos:\n" + v.tail(10).to_string())

    P("\n--- Video ---")
    for col in ["frames", "fps", "duracion_s", "mb"]:
        d = df[col].describe(percentiles=[.05, .5, .95])
        P(f"{col:11s} min={d['min']:.1f} p5={d['5%']:.1f} med={d['50%']:.1f} p95={d['95%']:.1f} max={d['max']:.1f}")
    P("Resoluciones:\n" + df.groupby(["ancho", "alto"]).size().sort_values(ascending=False).to_string())
    P("FPS (redondeado):\n" + df.fps.round(2).value_counts().head(10).to_string())
    P(f"Videos con < 16 frames: {(df.frames<16).sum()}  | < 32: {(df.frames<32).sum()}  | < 64: {(df.frames<64).sum()}")
    P(f"Videos con 0 frames (corruptos/ilegibles): {(df.frames<=0).sum()}")

    P("\n--- Grupos (fuga de datos) ---")
    P(f"Grupos por clase: {sorted(por_clase.grupos.unique())}")
    P(f"Clips por grupo: min={df.groupby(['clase','grupo']).size().min()} max={df.groupby(['clase','grupo']).size().max()}")
    leak = sum(len(set(df[(df.clase==c)&(df.split1=='train')].grupo) & set(df[(df.clase==c)&(df.split1=='test')].grupo))
               for c in df.clase.unique())
    P(f"Grupos compartidos train/test en split1 (debe ser 0): {leak}")
    P(f"Grupos en test split1: {sorted(df[df.split1=='test'].grupo.unique())}")

    # dur por clase (cuánto varía)
    dm = por_clase.dur_med.sort_values()
    P(f"\nDuración mediana por clase: min={dm.iloc[0]:.1f}s ({dm.index[0]})  max={dm.iloc[-1]:.1f}s ({dm.index[-1]})")
    txt = "\n".join(lines)
    (OUT / "resumen.txt").write_text(txt, encoding="utf-8")
    print(txt)

    # ---------- gráficos ----------
    fig, ax = plt.subplots(figsize=(22, 6))
    ax.bar(range(len(v)), v.values, color="#4C72B0")
    ax.axhline(v.mean(), color="crimson", ls="--", label=f"media={v.mean():.0f}")
    ax.set_xticks(range(len(v))); ax.set_xticklabels(v.index, rotation=90, fontsize=7)
    ax.set_ylabel("# videos"); ax.set_title("UCF-101: videos por clase (ordenado)"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "videos_por_clase.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(22, 6))
    x = np.arange(len(por_clase))
    ax.bar(x, por_clase.train1, label="train split1"); ax.bar(x, por_clase.test1, bottom=por_clase.train1, label="test split1")
    ax.set_xticks(x); ax.set_xticklabels(por_clase.index, rotation=90, fontsize=7); ax.legend()
    ax.set_title("Split 1: train/test por clase"); fig.tight_layout(); fig.savefig(OUT / "split1_por_clase.png", dpi=120); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    axs[0].hist(df.frames.clip(upper=df.frames.quantile(.99)), bins=60); axs[0].set_title("Frames por video")
    axs[1].hist(df.duracion_s.clip(upper=df.duracion_s.quantile(.99)), bins=60); axs[1].set_title("Duración (s)")
    df.boxplot(column="duracion_s", by=None, ax=axs[2]); axs[2].set_title("Duración (boxplot)")
    fig.tight_layout(); fig.savefig(OUT / "distribucion_frames_duracion.png", dpi=120); plt.close(fig)

    order = df.groupby("clase").duracion_s.median().sort_values().index
    fig, ax = plt.subplots(figsize=(22, 6))
    ax.boxplot([df[df.clase == c].duracion_s.dropna() for c in order], showfliers=False)
    ax.set_xticks(range(1, len(order)+1)); ax.set_xticklabels(order, rotation=90, fontsize=7)
    ax.set_ylabel("segundos"); ax.set_title("Duración por clase")
    fig.tight_layout(); fig.savefig(OUT / "duracion_por_clase.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
