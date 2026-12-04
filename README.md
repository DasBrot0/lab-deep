# UCF-101: ViT desde cero, ViT preentrenado y red siamesa (triplet loss)

Reconocimiento de acciones en video sobre **UCF-101** (13 320 videos, 101 clases) con tres modelos:

| Modelo | Script | Qué hace |
|---|---|---|
| ViT de video **desde cero** | `entrenamiento/train_vit_scratch.py` | ViViT con tubelets 2×16×16, 16 frames de 112×112, sin preentrenamiento |
| ViT **preentrenado** | `entrenamiento/train_vit_pretrained.py` | ViT-B/16 de ImageNet (timm) aplicado por frame (8 frames de 224×224) + transformer temporal |
| **Red siamesa** | `entrenamiento/train_siamese.py` | Codificador ViT preentrenado + embedding de 128 dimensiones con triplet loss, para **recuperar videos similares** |
| **Autoencoder + XGBoost** | `entrenamiento/train_autoencoder_xgb.py` | Encoder-decoder Conv3D (16 frames de 112×112) entrenado sin etiquetas; su vector latente de 256 dimensiones se clasifica con XGBoost |

El preprocesamiento está separado del entrenamiento: los videos se decodifican **una sola vez** a archivos `.npy`, y todos los entrenamientos leen de ahí.

---

## 1. Estructura del proyecto

```
sixseven/
├── README.md                    <- este archivo
├── GUIA_OTRA_PC.md              <- instrucciones para entrenar en otra PC (pensado para un agente Claude)
├── requirements.txt
│
├── lab/
│   ├── UCF-101/                 <- videos .avi originales (101 carpetas)       [no va en git]
│   └── ucfTrainTestlist/        <- splits oficiales (trainlist0X / testlist0X / classInd)
│
├── analisis/
│   ├── analisis_ucf101.py       <- análisis exploratorio (balance, duración, fps, grupos)
│   └── salidas/                 <- resumen.txt, CSVs y gráficos del análisis
│
├── src/                         <- código reutilizable (lo importan los scripts)
│   ├── config.py                <- rutas, semilla y formatos de clip
│   ├── datos.py                 <- índice, particiones por grupo, Dataset (memmap), sampler de la siamesa
│   ├── aumentos.py              <- aumento de datos en GPU, Mixup/CutMix, pérdida con etiquetas suaves
│   ├── modelos.py               <- ViTVideoDesdeCero, ViTVideoPreentrenado, RedSiamesaVideo
│   ├── entrenamiento.py         <- optimizador, scheduler, early stopping, checkpoints, bucle, benchmark
│   ├── evaluacion.py            <- evaluación final en test de los clasificadores
│   └── metricas.py              <- métricas de clasificación y recuperación + gráficos
│
├── preprocesamiento/
│   └── extraer_clips.py         <- PASO 1: videos -> datos/clips_<formato>.npy + datos/indice.csv
│
├── entrenamiento/               <- PASO 2: un script por modelo
│   ├── train_vit_scratch.py
│   ├── train_vit_pretrained.py
│   └── train_siamese.py
│
├── datos/                       <- generado por el PASO 1                      [no va en git]
│   ├── indice.csv
│   ├── clips_scratch.npy        (13320 x 32 x 128 x 171 x 3, ~28 GB)
│   └── clips_pretrained.npy     (13320 x 16 x 224 x 298 x 3, ~43 GB)
│
└── resultados/                  <- una carpeta por experimento                 [no va en git]
    └── <modelo>_split<k>/
```

---

## 2. Instalación

```bash
# 1) PyTorch con CUDA (elegir la versión según la GPU): https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 2) Resto de dependencias
pip install -r requirements.txt
```

Los datos van en `lab/UCF-101/` (las 101 carpetas con los `.avi`) y `lab/ucfTrainTestlist/`. El dataset se descarga desde https://www.crcv.ucf.edu/data/UCF101.php (`UCF101.rar` + `UCF101TrainTestSplits-RecognitionTask.zip`).

---

## 3. Cómo correrlo

Todos los comandos se corren **desde la raíz del proyecto**.

### Paso 0 (opcional): análisis exploratorio
```bash
python analisis/analisis_ucf101.py
```

### Paso 1: preprocesamiento (una sola vez por PC)
```bash
# Solo lo que necesita cada modelo:
python preprocesamiento/extraer_clips.py --formatos scratch       # ViT desde cero
python preprocesamiento/extraer_clips.py --formatos pretrained    # ViT preentrenado y siamesa
# o los dos de una vez:
python preprocesamiento/extraer_clips.py --formatos scratch pretrained --workers 16
```
Con 20 procesos tarda **~1.5 min** para los dos formatos (RTX 6000 Ada / 24 núcleos). Si el `.npy` ya existe, no lo regenera (usar `--forzar` para regenerarlo).

### Paso 2: entrenamiento
Los tres scripts son independientes y **se pueden correr en paralelo**, en la misma GPU o en PCs distintas.

```bash
python entrenamiento/train_vit_scratch.py
python entrenamiento/train_vit_pretrained.py
python entrenamiento/train_siamese.py        # usa resultados/vit_pretrained_split1/mejor.pt si existe
python entrenamiento/train_autoencoder_xgb.py
```

Opciones comunes a los tres scripts:

| Opción | Para qué |
|---|---|
| `--split {1,2,3}` | Split oficial (por defecto 1) |
| `--benchmark N` | Mide N pasos, estima el tiempo por época y termina (no entrena) |
| `--reanudar` | Continúa desde `ultimo.pt` si el entrenamiento se cortó |
| `--solo_evaluar` | Solo evalúa `mejor.pt` en test |
| `--workers N` | Workers del DataLoader (bajar a 4–6 si corren varios a la vez) |
| `--nombre X` | Nombre de la carpeta en `resultados/` |
| `--batch_size N` | Bajarlo si no hay memoria en la GPU |

Opciones específicas:

| Script | Opción | Para qué |
|---|---|---|
| scratch / pretrained | `--fraccion_train 0.3` | Entrena con el 30% de train (búsqueda rápida de hiperparámetros) |
| pretrained / siamese | `--grad_checkpointing` | Ahorra memoria GPU (≈30% más lento) |
| pretrained / siamese | `--bloques_entrenables N` | -1 = fine-tuning completo, 0 = backbone congelado, N = últimos N bloques |
| siamese | `--init_checkpoint {auto,ninguno,ruta}` | De dónde arranca el codificador |
| siamese | `--clases_por_batch P --videos_por_clase K` | Batch de P×K videos |

### Tiempos medidos (RTX 6000 Ada 48 GB, bf16, split 1)

| Modelo | s/paso | Pasos por época | Min por época | Memoria GPU |
|---|---|---|---|---|
| ViT desde cero (bs 64) | 0.067 | 123 | ~0.15 (≈10–17 s con validación) | 3.3 GB |
| ViT preentrenado (bs 32) | 0.34* | 247 | ~1.4* | 17.8 GB |
| Siamesa (bs 32 = 8×4) | 0.70* | 247 | ~2.9* | 17.8 GB |

\* Medido mientras corría otro entrenamiento en la misma GPU; solo debería ser más rápido.

---

## 4. Decisiones de preprocesamiento (y por qué)

Resultados del análisis (`analisis/salidas/resumen.txt`):

| Hallazgo | Dato | Decisión |
|---|---|---|
| Desbalance **leve** | 100 a 167 videos por clase; ratio 1.67; entropía normalizada 0.998 | No se hace oversampling ni se usan pesos por clase. Se reporta **accuracy promedio por clase y macro-F1** además del top-1 |
| Duración muy variable | 1.1 s a 71 s (29 a 1776 frames) | Se guarda un número fijo de frames equiespaciados en el tiempo por video; en train se elige uno al azar por segmento (sampling tipo TSN) |
| FPS mixtos | 25 fps (81%) y 29.97 fps (19%) | Se muestrea por posición relativa en el video, no por número de frame, así que los fps no importan |
| Resolución | 320×240 (todos menos 4 videos de 400×226) | Se redimensiona a 4:3: 128×171 (desde cero) o 224×298 (preentrenado) |
| **Fuga por grupos** | 25 grupos por clase; los clips de un grupo salen del mismo video largo | Se usan los splits oficiales; la **validación se separa por grupos** (p. ej. g08–g10 en el split 1), nunca al azar |
| Decodificar `.avi` es lento | — | Se decodifica una vez a `.npy` (memmap) y el aumento de datos se hace en GPU |

**Aumento de datos** (el mismo recorte y volteo en todos los frames del clip, para no romper el movimiento):
- **Desde cero:** recorte aleatorio redimensionado (escala 0.3–1), volteo horizontal, brillo/contraste, borrado aleatorio, Mixup/CutMix, label smoothing 0.1, stochastic depth 0.1.
- **Preentrenado / siamesa:** recorte aleatorio redimensionado (escala 0.4–1) y volteo horizontal; normalización con la media/desviación del backbone de timm.

**Evaluación en test:** se promedian varias vistas por video (2 posiciones temporales × {original, volteado} = 4 vistas).

---

## 5. Salidas

Cada experimento queda en `resultados/<nombre>_split<k>/`:

| Archivo | Contenido |
|---|---|
| `config.json` | Hiperparámetros usados |
| `log.txt` | Log completo (una línea por época + métricas de test) |
| `historial.csv` | Pérdida y métricas por época |
| `mejor.pt` / `ultimo.pt` | Checkpoint con el mejor resultado en validación / checkpoint de la última época |
| `curvas.png` | Curvas de entrenamiento |
| **Clasificadores:** `metricas_test.json` | top-1, top-5, accuracy promedio por clase, macro-F1 |
| `reporte_clasificacion.csv`, `matriz_confusion.png`, `predicciones_test.csv` | Detalle por clase y por video |
| **Siamesa:** `metricas_recuperacion.json` | Recall@1/5/10, Precision@k, mAP y accuracy k-NN (test contra galería train+val, y test contra test) |
| `tsne_test.png`, `ejemplos_recuperacion.png`, `embeddings.npz` | Visualización de embeddings y de los videos recuperados |
