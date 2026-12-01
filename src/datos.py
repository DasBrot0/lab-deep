"""
Índice del dataset, particiones train/val/test, Dataset de clips y samplers.

El Dataset NO decodifica video: lee frames ya decodificados desde un .npy en
modo memmap (ver preprocesamiento/extraer_clips.py). Devuelve los clips en uint8
y el aumento de datos se hace después en la GPU (ver src/aumentos.py), así los
workers de la CPU casi no trabajan.
"""
import re

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from src import config

PATRON_VIDEO = re.compile(r"v_(?P<clase>.+)_g(?P<grupo>\d+)_c(?P<clip>\d+)\.avi", re.IGNORECASE)


# =========================================================
# Índice y particiones
# =========================================================
def leer_clases():
    """Lee classInd.txt y devuelve la lista de nombres de clase (índice 0..100)."""
    clases = {}
    with open(config.DIR_SPLITS / "classInd.txt") as f:
        for linea in f:
            if linea.strip():
                idx, nombre = linea.split()
                clases[int(idx) - 1] = nombre
    return [clases[i] for i in range(len(clases))]


def _leer_lista(nombre_archivo):
    """Lee un trainlist/testlist y devuelve el conjunto de rutas relativas (en minúsculas)."""
    with open(config.DIR_SPLITS / nombre_archivo) as f:
        return {linea.split()[0].lower() for linea in f if linea.strip()}


def construir_indice():
    """
    Recorre los videos y arma un DataFrame con una fila por video:
    video (ruta relativa), clase, etiqueta (0..100), grupo (1..25) y split1..3 ('train'/'test').

    Ojo: los nombres se comparan en minúsculas porque los archivos dicen
    'HandStandPushups' pero la carpeta es 'HandstandPushups'.
    """
    clases = leer_clases()
    clase_a_id = {c.lower(): i for i, c in enumerate(clases)}

    filas = []
    for ruta in sorted(config.DIR_VIDEOS.glob("*/*.avi")):
        m = PATRON_VIDEO.match(ruta.name)
        filas.append({
            "video": f"{ruta.parent.name}/{ruta.name}",
            "clase": ruta.parent.name,
            "etiqueta": clase_a_id[ruta.parent.name.lower()],
            "grupo": int(m["grupo"]),
        })
    indice = pd.DataFrame(filas)

    llave = indice["video"].str.lower()
    for k in (1, 2, 3):
        es_test = llave.isin(_leer_lista(f"testlist0{k}.txt"))
        indice[f"split{k}"] = np.where(es_test, "test", "train")
    return indice


def cargar_indice():
    """Lee el índice generado por el preprocesamiento."""
    if not config.RUTA_INDICE.exists():
        raise FileNotFoundError(f"No existe {config.RUTA_INDICE}. Corre primero preprocesamiento/extraer_clips.py")
    return pd.read_csv(config.RUTA_INDICE)


def particionar(indice, split=1, n_grupos_val=config.N_GRUPOS_VALIDACION):
    """
    Devuelve las posiciones (filas del índice) de train / val / test para un split oficial.

    - test: la lista oficial testlist0{split}.txt
    - val:  los `n_grupos_val` primeros grupos que pertenecen a train (p. ej. g08-g10 en split 1)
    - train: el resto
    """
    es_test = (indice[f"split{split}"] == "test").to_numpy()
    grupos_train = sorted(indice.loc[~es_test, "grupo"].unique())
    grupos_val = [int(g) for g in grupos_train[:n_grupos_val]]
    es_val = ~es_test & indice["grupo"].isin(grupos_val).to_numpy()

    particiones = {
        "train": np.flatnonzero(~es_test & ~es_val),
        "val": np.flatnonzero(es_val),
        "test": np.flatnonzero(es_test),
    }
    return particiones, grupos_val


def submuestrear(posiciones, etiquetas, fraccion, semilla=config.SEMILLA):
    """
    Toma una fracción estratificada por clase (útil para buscar hiperparámetros rápido).
    `etiquetas` está indexado por posición global del índice.
    """
    if fraccion >= 1.0:
        return posiciones
    rng = np.random.default_rng(semilla)
    elegidas = []
    for c in np.unique(etiquetas[posiciones]):
        de_clase = posiciones[etiquetas[posiciones] == c]
        n = max(1, int(round(len(de_clase) * fraccion)))
        elegidas.append(rng.choice(de_clase, n, replace=False))
    return np.sort(np.concatenate(elegidas))


# =========================================================
# Dataset
# =========================================================
class ClipsUCF101(Dataset):
    """
    Dataset de clips preprocesados.

    Cada video está guardado con S frames (ej. 32). De ahí se toman T frames
    (ej. 16) con sampling por segmentos (estilo TSN): se divide en T segmentos de
    S/T frames y se toma uno por segmento.
      - aleatorio=True  (train): posición aleatoria dentro de cada segmento -> jitter temporal
      - aleatorio=False (eval):  posición fija `desfase` (por defecto el centro del segmento)

    Devuelve: (clip uint8 [T, H, W, 3], etiqueta, posición en el índice)
    """

    def __init__(self, ruta_clips, posiciones, etiquetas, frames_por_clip, aleatorio, desfase=None):
        self.ruta_clips = str(ruta_clips)
        self.posiciones = np.asarray(posiciones)
        self.etiquetas = np.asarray(etiquetas)   # indexado por posición global
        self.frames_por_clip = frames_por_clip
        self.aleatorio = aleatorio
        self.desfase = desfase
        self._clips = None   # el memmap se abre dentro de cada worker

    def __len__(self):
        return len(self.posiciones)

    def __getstate__(self):
        # Evita que el memmap se copie al enviar el Dataset a los workers (Windows usa spawn)
        estado = self.__dict__.copy()
        estado["_clips"] = None
        return estado

    def _indices_frames(self, n_guardados):
        paso = n_guardados // self.frames_por_clip
        base = np.arange(self.frames_por_clip) * paso
        if self.aleatorio:
            return base + torch.randint(0, paso, (self.frames_por_clip,)).numpy()
        return base + (paso // 2 if self.desfase is None else self.desfase)

    def __getitem__(self, i):
        if self._clips is None:
            self._clips = np.load(self.ruta_clips, mmap_mode="r")
        pos = int(self.posiciones[i])
        frames = self._indices_frames(self._clips.shape[1])
        clip = np.ascontiguousarray(self._clips[pos, frames])
        return torch.from_numpy(clip), int(self.etiquetas[pos]), pos


def frames_guardados(formato):
    """Número de frames por video guardados en el .npy de un formato."""
    return config.FORMATOS_CLIP[formato]["n_frames"]


def crear_cargador(formato, posiciones, etiquetas, frames_por_clip, batch_size, num_workers,
                   aleatorio=False, barajar=False, desfase=None, batch_sampler=None, descartar_ultimo=False):
    """Crea un DataLoader sobre los clips preprocesados de `formato`."""
    dataset = ClipsUCF101(config.ruta_clips(formato), posiciones, etiquetas,
                          frames_por_clip, aleatorio=aleatorio, desfase=desfase)
    opciones = dict(num_workers=num_workers, pin_memory=True,
                    persistent_workers=num_workers > 0,
                    prefetch_factor=4 if num_workers > 0 else None)
    if batch_sampler is not None:
        return DataLoader(dataset, batch_sampler=batch_sampler, **opciones)
    return DataLoader(dataset, batch_size=batch_size, shuffle=barajar,
                      drop_last=descartar_ultimo, **opciones)


# =========================================================
# Sampler para la red siamesa
# =========================================================
class MuestreadorClaseGrupo(Sampler):
    """
    Arma batches de P clases x K videos donde los K videos de una clase vienen de
    K GRUPOS DISTINTOS. Así los positivos del triplet loss no son clips del mismo
    video largo (que comparten fondo y cámara) y la red aprende la acción, no la escena.

    Es la misma idea que MPerClassSampler de pytorch-metric-learning, más la
    restricción de grupos.
    """

    def __init__(self, etiquetas, grupos, clases_por_batch, videos_por_clase, n_batches):
        # etiquetas y grupos están alineados con las posiciones LOCALES del Dataset
        self.clases_por_batch = clases_por_batch
        self.videos_por_clase = videos_por_clase
        self.n_batches = n_batches
        self.por_clase = {}
        for pos_local, (c, g) in enumerate(zip(etiquetas, grupos)):
            self.por_clase.setdefault(int(c), {}).setdefault(int(g), []).append(pos_local)
        self.clases = sorted(self.por_clase)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng()
        for _ in range(self.n_batches):
            batch = []
            for c in rng.choice(self.clases, self.clases_por_batch, replace=False):
                grupos = list(self.por_clase[c])
                elegidos = rng.choice(grupos, self.videos_por_clase,
                                      replace=len(grupos) < self.videos_por_clase)
                batch.extend(int(rng.choice(self.por_clase[c][g])) for g in elegidos)
            yield batch
