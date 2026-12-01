# Guía para entrenar la RED SIAMESA en otra PC

> **Para un agente Claude Code.** Sigue los pasos en orden. Lee primero el `README.md` (explica
> la estructura y las decisiones de diseño). **No modifiques** los splits, la semilla
> (`src/config.py`), `N_GRUPOS_VALIDACION` ni el preprocesamiento: los resultados tienen que ser
> comparables con los de la PC principal.

## Contexto

- El proyecto entrena 3 modelos sobre UCF-101. En la PC principal (RTX 6000 Ada 48 GB) corren el
  **ViT desde cero** y el **ViT preentrenado**. A esta PC le toca la **red siamesa**
  (`entrenamiento/train_siamese.py`).
- **Plazo: todo tiene que estar terminado antes de las 12:50.** Ajusta las épocas para cumplirlo
  (paso 6).
- En la PC principal la siamesa alcanzó a completar 1 época (val mAP 0.83) y se detuvo para liberar
  la GPU. Ese checkpoint queda como respaldo; esta PC hace el entrenamiento completo.
- Sin otros procesos en la GPU: correr varios entrenamientos en la misma GPU la hizo ~10 veces más
  lenta por época.
- Ojo al leer las métricas: el `R@1` de validación sale inflado porque compara videos de val contra
  val, y ahí hay clips del mismo grupo. Las métricas honestas son las de
  `test_vs_galeria_train` (los grupos de test y de la galería son disjuntos).

## Paso 1: Revisar la máquina

```bash
nvidia-smi                                   # GPU, memoria libre y versión de CUDA
python --version                             # 3.10+ (probado con 3.13)
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```
- Si `torch.cuda.is_available()` es `False` o torch no está instalado, instala PyTorch con CUDA
  según https://pytorch.org/get-started/locally/ (por ejemplo `--index-url https://download.pytorch.org/whl/cu118`).
- Si no soporta bf16 (GPUs anteriores a la serie RTX 30), no hay que hacer nada: el código usa fp16
  con GradScaler automáticamente.
- Espacio en disco: hacen falta **~50 GB libres** (6.5 GB de videos + 43 GB de clips).

## Paso 2: Código y dependencias

```bash
git clone https://github.com/DasBrot0/lab-deep.git
cd lab-deep
pip install -r requirements.txt
```

## Paso 3: Datos (NO están en GitHub)

Los videos pesan ~6.5 GB y no van en el repositorio. Tienen que quedar así:
```
lab/UCF-101/ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi   (101 carpetas, 13 320 .avi)
lab/ucfTrainTestlist/classInd.txt, trainlist01.txt, testlist01.txt, ...
```
- Si el usuario los copió en otra ruta (USB o red), cópialos o muévelos a `lab/UCF-101/`.
- Si solo está el `UCF101.rar`, descomprímelo en `lab/` (con 7-Zip o WinRAR).
- Si no los tiene, **pregúntale al usuario** antes de descargar nada (la descarga es lenta).
- Verifica: `find lab/UCF-101 -name "*.avi" | wc -l` tiene que dar **13320**.
- Si `lab/ucfTrainTestlist/` no vino en el repositorio, sale de `UCF101TrainTestSplits-RecognitionTask.zip`.

## Paso 4: Preprocesamiento (solo el formato `pretrained`)

```bash
python preprocesamiento/extraer_clips.py --formatos pretrained --workers <núcleos - 2>
```
Genera `datos/indice.csv` y `datos/clips_pretrained.npy` (~43 GB). En la PC principal tardó ~1.5 min
con 20 procesos; con un disco HDD o pocos núcleos puede tardar 10–20 min.

## Paso 5: Benchmark (elige el batch según la memoria de la GPU)

```bash
python entrenamiento/train_siamese.py --benchmark 20 --nombre bench --init_checkpoint ninguno
```
Imprime `s/paso`, `min/época` y la memoria GPU máxima. Con el batch por defecto (8 clases × 4 = 32
clips × 8 frames) usa ~18 GB.

| VRAM de la GPU | Opciones recomendadas |
|---|---|
| ≥ 24 GB | por defecto |
| 16 GB | `--clases_por_batch 6` (batch 24) o `--grad_checkpointing` |
| 12 GB | `--clases_por_batch 8 --grad_checkpointing` |
| 8 GB | `--clases_por_batch 4 --grad_checkpointing --bloques_entrenables 4` |

Si sale `CUDA out of memory`, aplica la fila siguiente de la tabla. `videos_por_clase` debe quedarse
en 4 (es lo que permite minar tripletas).

Después del benchmark borra `resultados/bench_split1/`.

## Paso 6: Entrenamiento

Calcula cuántas épocas entran en el tiempo disponible:
```
épocas = (minutos hasta las 12:40 − 5 de evaluación final) / (min por época del benchmark × 1.15)
```
(el ×1.15 cubre la validación de cada época). Usa como máximo 15. Si salen menos de 4, usa
`--bloques_entrenables 4`, que es bastante más rápido, y vuelve a medir.

```bash
python entrenamiento/train_siamese.py --init_checkpoint ninguno --epocas <N> --workers 8 > resultados/siamese_consola.log 2>&1
```
- `--init_checkpoint ninguno` porque el checkpoint del ViT preentrenado está en la otra PC. Si el
  usuario te pasa ese `mejor.pt`, ponlo en `resultados/vit_pretrained_split1/mejor.pt` y usa
  `--init_checkpoint auto` (converge en menos épocas).
- Córrelo en segundo plano y sigue el progreso en `resultados/siamese_split1/log.txt`
  (una línea por época con triplet loss, tripletas por batch, mAP y R@1 de validación).
- Si se corta: el mismo comando con `--reanudar` continúa desde `ultimo.pt`.
- Si se acaba el tiempo: corta el proceso y corre
  `python entrenamiento/train_siamese.py --init_checkpoint ninguno --solo_evaluar`.
  Esto evalúa el mejor checkpoint guardado hasta ese momento.

**Señales de que va bien:** el mAP de validación sube en las primeras épocas; las tripletas por batch
(semi-hard) bajan a medida que el modelo aprende. Si el mAP de validación queda < 0.05 después de
3 épocas, algo anda mal: revisa el log y avísale al usuario.

## Paso 7: Qué entregar

Al terminar, en `resultados/siamese_split1/` tienen que estar:
`metricas_recuperacion.json`, `historial.csv`, `log.txt`, `curvas.png`, `tsne_test.png`,
`ejemplos_recuperacion.png`, `embeddings.npz`, `config.json` (y `mejor.pt`, ~350 MB).

Muéstrale al usuario el contenido de `metricas_recuperacion.json` (Recall@1/5/10, mAP, acc k-NN) y
la mejor época. Para llevar los resultados a la PC principal, copia la carpeta
`resultados/siamese_split1/` (USB o red). **No subas `.pt`, `.npy` ni `datos/` a GitHub**
(GitHub rechaza archivos de más de 100 MB).
