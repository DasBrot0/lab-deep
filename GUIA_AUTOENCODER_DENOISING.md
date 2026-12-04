# Guía para entrenar el AUTOENCODER DENOISING + XGBoost en otra PC

> **Para un agente Claude Code.** Sigue los pasos en orden. Lee primero el `README.md`.
> **No modifiques** los splits, la semilla (`src/config.py`), `N_GRUPOS_VALIDACION`, el
> preprocesamiento ni los hiperparámetros por defecto del script: los resultados tienen que ser
> comparables con los de la PC principal.

## Contexto

- `entrenamiento/train_autoencoder_xgb.py` entrena un autoencoder Conv3D sin etiquetas (clips de
  16 frames de 112×112) y después clasifica sus vectores latentes (256 dims) con XGBoost.
- Hay dos variantes. En la PC principal corre la **normal**. A esta PC le toca la **denoising**
  (`--denoising`): el brillo/contraste (0.4) y el borrado aleatorio (p=0.5) se aplican **solo a la
  entrada**. La `mse_loss` se calcula contra el clip limpio (mismo recorte y volteo), así que el
  latente aprende a ser invariante a esas perturbaciones.
- **Plazo: todo tiene que estar terminado antes de las 12:00.** La PC principal usa **20 épocas**.
  Usa las mismas si te alcanza el tiempo (paso 5).
- **Un solo entrenamiento por GPU.** Si corres dos a la vez en Windows se llena la VRAM, el driver
  pagina a RAM y todo se vuelve ~50 veces más lento (la PC entera se traba).

## Paso 1: Revisar la máquina

```bash
nvidia-smi                                   # GPU, memoria libre, que no haya otros entrenamientos
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Si `torch.cuda.is_available()` es `False`, instala PyTorch con CUDA
(https://pytorch.org/get-started/locally/).

## Paso 2: Código y dependencias

```bash
git pull                                     # o git clone https://github.com/DasBrot0/lab-deep.git
pip install -r requirements.txt              # incluye xgboost (en la PC principal no estaba instalado)
python -c "import xgboost; print(xgboost.__version__)"
```

## Paso 3: Datos

Hace falta `datos/clips_scratch.npy` (~28 GB) y `datos/indice.csv`.
- Si ya existen (por ejemplo, porque aquí se entrenó el ViT desde cero), no hagas nada.
- Si no existen, necesitas los videos en `lab/UCF-101/` (ver el paso 3 de `GUIA_OTRA_PC.md`). Luego:
  ```bash
  python preprocesamiento/extraer_clips.py --formatos scratch --workers <núcleos - 2>
  ```

## Paso 4: Benchmark

```bash
python entrenamiento/train_autoencoder_xgb.py --denoising --benchmark 20 --nombre bench
```
En la PC principal (RTX 6000 Ada) dio 0.06 s/paso, con un máximo de 4.5 GB de memoria GPU. En la
práctica la época completa, con validación y carga de datos, tardó ~2 min. Si sale `CUDA out of memory`, agrega
`--batch_size 32 --batch_size_eval 64`.

Después borra `resultados/bench_split1/`.

## Paso 5: Entrenamiento

Calcula las épocas que entran en el plazo. Cada época cuesta como 2 minutos (o lo que diga el
benchmark × ~25, que es cuánto pesa la carga de datos). Deja ~10 min para XGBoost y la evaluación en
test. Usa **20** si te alcanza; si no, el máximo que entre.

```bash
python entrenamiento/train_autoencoder_xgb.py --denoising --epocas 20 > resultados/autoencoder_denoising_xgb_consola.log 2>&1
```
- Córrelo en segundo plano. El progreso queda en `resultados/autoencoder_denoising_xgb_split1/log.txt`,
  con una línea por época (MSE train / MSE val; el `*` marca el mejor).
- El MSE de train es **más alto** que en la variante normal, porque reconstruye el clip limpio a
  partir de uno corrupto. El MSE de val sí es comparable entre las dos: se mide limpio → limpio.
- Si se corta: el mismo comando con `--reanudar`.
- Si se acaba el tiempo: corta el proceso y corre
  `python entrenamiento/train_autoencoder_xgb.py --denoising --solo_evaluar`. Esto usa el mejor
  `mejor.pt` guardado y hace solo los latentes, XGBoost y la evaluación en test.

**Señal de que va bien:** el MSE de val baja de ~0.7 en la época 1. Si sube o sale `nan`, avísale
al usuario.

## Paso 6: Qué entregar

En `resultados/autoencoder_denoising_xgb_split1/` tienen que estar:
`metricas_test.json`, `reporte_clasificacion.csv`, `matriz_confusion.png`, `predicciones_test.csv`,
`historial.csv` (XGBoost), `historial_autoencoder.csv`, `curvas.png`, `curvas_autoencoder.png`,
`log.txt`, `config.json`, `xgboost.json` (y `mejor.pt`, `latentes.npz`).

Muéstrale al usuario el `accuracy` de `metricas_test.json` y la mejor época del autoencoder. Para
llevar los resultados a la PC principal, copia esa carpeta (USB o red). **No subas `.pt`, `.npz`,
`.npy` ni `datos/` a GitHub.**
