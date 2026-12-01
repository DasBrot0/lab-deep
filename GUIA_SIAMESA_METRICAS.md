# Siamesa: métricas a entregar y lecciones de la PC principal

> **Para el agente Claude que entrena la red siamesa en la otra PC.** Complementa a
> `GUIA_OTRA_PC.md` (cómo instalar y entrenar). Esta guía dice **qué scores hay que entregar** para que
> la siamesa quede al mismo nivel de reporte que los clasificadores, y qué aprendimos en la PC
> principal que te sirve. Plazo: **12:50**.

## 0. Actualiza el código primero

```bash
git pull
```
Trae `analisis/resumen_siamesa.py` (nuevo) y un arreglo en `src/aumentos.py`: `resized_crop` daba
"CUDA illegal memory access" con antialias. Si ya estás entrenando con el código viejo **no lo
cortes** por eso: el error es esporádico y el entrenamiento se retoma con `--reanudar`.

## 1. Lo que aprendimos en la PC principal (aplícalo)

| Lección | Qué hacer |
|---|---|
| **Una sola GPU = un solo entrenamiento.** Con 3 a la vez, cada época tardó ~10× más. | No lances nada más en esa GPU mientras entrena la siamesa. |
| **Learning rate alto + coseno largo hace que el fine-tuning memorice en la época 1.** En el ViT preentrenado, v1 (lr 3e-4, coseno a 30 épocas) se estancó en 88.7% val / 89.4% test. v2 (lr 1e-4, coseno a **6 épocas**, Mixup, drop path 0.2) llegó a 90.5% val / **92.3% test**. | Usa pocas épocas con coseno completo: `--epocas 6 --epocas_calentamiento 1`. Si te sobra tiempo, `--lr 5e-5`. |
| **La siamesa local (desde ImageNet, lr por defecto) dio val mAP 0.83 en la época 1.** | Si las épocas 2 y 3 no superan 0.83, baja el lr como arriba. |
| **El `R@1` de validación sale inflado (~0.99)** porque val se compara contra val y ahí hay clips del mismo grupo. | Para el informe usa solo las métricas `test_vs_galeria_train` (grupos disjuntos). El mejor modelo se sigue eligiendo por **val mAP**, que es lo que hace el script. |

## 2. Qué scores entregar (mismo nivel que los clasificadores)

En la PC principal, cada clasificador tiene: macro-F1, accuracy, top-5, accuracy promedio por clase,
reporte de clasificación por clase, matriz de confusión (PNG anotado + CSV), top-15 confusiones,
curvas y un `resumen.txt` con el nivel de azar. Para la siamesa, el equivalente es:

| Score | Dónde sale | ¿Automático? |
|---|---|---|
| Recall@1/5/10, Precision@1/5/10, **mAP**, acc k-NN (test → galería train+val) | `metricas_recuperacion.json` | Sí, al final de `train_siamese.py` |
| t-SNE de embeddings, ejemplos de videos recuperados, curvas (triplet loss, val mAP) | `tsne_test.png`, `ejemplos_recuperacion.png`, `curvas.png` | Sí |
| **Recuperación por clase** (Recall@1, Precision@5, AP) | `recuperacion_por_clase.csv` | Corre el paso 3 |
| **Reporte de clasificación y matriz de confusión del k-NN** (k=5) sobre los embeddings, para comparar con los ViT | `reporte_clasificacion_knn.csv`, `matriz_confusion_knn.csv`, `matriz_confusion_knn_anotada.png` | Corre el paso 3 |
| **`resumen.txt`** con todo lo anterior, nivel de azar y top-15 confusiones | `resumen.txt` | Corre el paso 3 |
| Media ± std entre splits | `resultados/siamese_agregado/resumen.txt` | Solo si entrenas más de un split (paso 4) |

## 3. Cuando termine el entrenamiento

```bash
python analisis/resumen_siamesa.py siamese_split1
```
Tarda segundos (usa `embeddings.npz`, no reentrena). Revisa que `resultados/siamese_split1/` tenga:
`metricas_recuperacion.json`, `resumen.txt`, `recuperacion_por_clase.csv`, `reporte_clasificacion_knn.csv`,
`matriz_confusion_knn.csv`, `matriz_confusion_knn_anotada.png`, `tsne_test.png`, `ejemplos_recuperacion.png`,
`curvas.png`, `historial.csv`, `log.txt`, `config.json`.

Si el tiempo se acaba antes de que termine, corta el proceso y corre:
```bash
python entrenamiento/train_siamese.py --init_checkpoint ninguno --solo_evaluar   # usa el mejor mejor.pt guardado
python analisis/resumen_siamesa.py siamese_split1
```

## 4. Solo si sobra tiempo: splits 2 y 3

La PC principal está corriendo el ViT preentrenado en los splits 2 y 3 para reportar media ± std. Si a
ti te sobra tiempo:
```bash
python entrenamiento/train_siamese.py --split 2 --init_checkpoint ninguno --epocas 6 --epocas_calentamiento 1
python analisis/resumen_siamesa.py siamese_split1 siamese_split2      # agrega media ± std
```
No empieces un split que no alcance a terminar antes de las 12:50: un split sin evaluar no sirve.

## 5. Qué devolver

1. Muéstrale al usuario `resultados/siamese_split1/resumen.txt`, sobre todo la tabla de arriba:
   Recall@1/5/10, mAP y acc/F1 del k-NN, comparados con el azar (0.0099).
2. Copia la carpeta `resultados/siamese_split*/` a la PC principal (USB o red), **sin** los `.pt`
   si no hacen falta. No subas a GitHub `.pt`, `.npz` grandes ni `datos/`.

Referencia de la PC principal (test, split 1), para que el usuario compare: ViT preentrenado v2
**92.3%** top-1 / 92.1% macro-F1; ViT desde cero v2 37.4% top-1 / 35.8% macro-F1. El acc del k-NN de la
siamesa debería quedar cerca del preentrenado.
