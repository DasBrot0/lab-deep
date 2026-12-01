"""
Rutas y parámetros globales del proyecto.

Todo lo que depende de la ubicación de los datos está aquí; los hiperparámetros
de cada modelo viven en su script de entrenamiento (argparse) para que se vean
junto al código que los usa.
"""
from pathlib import Path

# --- Rutas ---
RAIZ = Path(__file__).resolve().parents[1]
DIR_VIDEOS = RAIZ / "lab" / "UCF-101"             # videos .avi originales (101 carpetas)
DIR_SPLITS = RAIZ / "lab" / "ucfTrainTestlist"    # splits oficiales + classInd.txt
DIR_DATOS = RAIZ / "datos"                         # salida del preprocesamiento
DIR_RESULTADOS = RAIZ / "resultados"               # checkpoints, métricas y gráficos

RUTA_INDICE = DIR_DATOS / "indice.csv"             # fila i del índice = clip i de cada .npy

# --- Reproducibilidad ---
SEMILLA = 42

# --- Validación ---
# La validación se separa por GRUPOS (no al azar): los clips de un mismo grupo
# vienen del mismo video largo y mezclarlos inflaría el accuracy.
N_GRUPOS_VALIDACION = 3

# --- Formatos de clip preprocesado ---
# Cada video se decodifica UNA vez y se guarda como `n_frames` frames muestreados
# uniformemente en el tiempo, redimensionados a (alto, ancho) manteniendo 4:3.
# Durante el entrenamiento se eligen de ahí `frames_por_clip` frames (sampling por
# segmentos), así que n_frames debe ser múltiplo de frames_por_clip.
FORMATOS_CLIP = {
    "scratch":    {"n_frames": 32, "alto": 128, "ancho": 171},   # ViT desde cero (crop 112)
    "pretrained": {"n_frames": 16, "alto": 224, "ancho": 298},   # ViT preentrenado y siamesa (crop 224)
}


def ruta_clips(formato):
    """Ruta del .npy (memmap uint8, forma N x n_frames x alto x ancho x 3) de un formato."""
    return DIR_DATOS / f"clips_{formato}.npy"
