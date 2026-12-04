"""
Aumento de datos en la GPU.

Los clips llegan como uint8 [B, T, H, W, 3] y salen normalizados como
float [B, T, C, tam, tam]. Todas las transformaciones espaciales se aplican
IGUAL a todos los frames de un clip (mismo recorte, mismo volteo); si cada frame
tuviera un recorte distinto se rompería el movimiento.
"""
import numpy as np
import torch
from torchvision.transforms import RandomResizedCrop
from torchvision.transforms import functional as TF


class AumentoVideoGPU:
    """
    entrenamiento=True:  recorte aleatorio redimensionado + volteo horizontal
                         (+ brillo/contraste y borrado aleatorio si se activan)
    entrenamiento=False: recorte central tam x tam

    El volteo horizontal es seguro en UCF-101: ninguna clase depende de izquierda/derecha.
    """

    def __init__(self, tam, media, std, entrenamiento, escala=(0.3, 1.0),
                 intensidad_color=0.0, prob_borrado=0.0, dispositivo="cuda"):
        self.tam = tam
        self.entrenamiento = entrenamiento
        self.escala = escala
        self.relacion = (3 / 4, 4 / 3)
        self.intensidad_color = intensidad_color
        self.prob_borrado = prob_borrado
        self.media = torch.tensor(media, device=dispositivo).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(std, device=dispositivo).view(1, 1, 3, 1, 1)

    def __call__(self, clips):
        x = clips.permute(0, 1, 4, 2, 3).float().div_(255)        # [B, T, C, H, W]
        if self.entrenamiento:
            x = torch.stack([self._aumentar_clip(clip) for clip in x])
        else:
            x = self._recorte_central(x)
        return (x - self.media) / self.std

    # --- Evaluación ---
    def _recorte_central(self, x):
        alto, ancho = x.shape[-2:]
        arriba, izq = (alto - self.tam) // 2, (ancho - self.tam) // 2
        return x[..., arriba:arriba + self.tam, izq:izq + self.tam]

    def par_denoising(self, clips):
        """
        Para el autoencoder denoising: devuelve (entrada_corrupta, objetivo_limpio).
        El recorte y el volteo son los MISMOS en ambos (el objetivo está alineado con la
        entrada); brillo/contraste y borrado aleatorio se aplican solo a la entrada.
        """
        x = clips.permute(0, 1, 4, 2, 3).float().div_(255)
        limpio = torch.stack([self._geometrico(clip) for clip in x])
        corrupto = torch.stack([self._fotometrico(clip) for clip in limpio])
        return (corrupto - self.media) / self.std, (limpio - self.media) / self.std

    # --- Entrenamiento (un clip [T, C, H, W]) ---
    def _aumentar_clip(self, clip):
        return self._fotometrico(self._geometrico(clip))

    def _geometrico(self, clip):
        i, j, h, w = RandomResizedCrop.get_params(clip, self.escala, self.relacion)
        # antialias=False: el kernel CUDA con antialias provocó "illegal memory access" en Windows
        clip = TF.resized_crop(clip, i, j, h, w, [self.tam, self.tam], antialias=False)

        if torch.rand(1).item() < 0.5:
            clip = clip.flip(-1)
        return clip

    def _fotometrico(self, clip):
        if self.intensidad_color > 0:
            brillo = 1 + (torch.rand(1, device=clip.device) * 2 - 1) * self.intensidad_color
            contraste = 1 + (torch.rand(1, device=clip.device) * 2 - 1) * self.intensidad_color
            media_clip = clip.mean()
            clip = ((clip - media_clip) * contraste + media_clip) * brillo
            clip = clip.clamp_(0, 1)

        if torch.rand(1).item() < self.prob_borrado:
            clip = self._borrado_aleatorio(clip)
        return clip

    def _borrado_aleatorio(self, clip, area=(0.02, 0.25)):
        """Borra el mismo rectángulo en todos los frames (Random Erasing)."""
        tam = self.tam
        frac = np.random.uniform(*area)
        relacion = np.exp(np.random.uniform(np.log(0.3), np.log(3.3)))
        h = min(tam, int(round((frac * tam * tam * relacion) ** 0.5)))
        w = min(tam, int(round((frac * tam * tam / relacion) ** 0.5)))
        arriba, izq = np.random.randint(0, tam - h + 1), np.random.randint(0, tam - w + 1)
        clip = clip.clone()
        clip[..., arriba:arriba + h, izq:izq + w] = torch.rand(3, 1, 1, device=clip.device)
        return clip


class MixupCutmix:
    """
    Mixup / CutMix para video (el recorte de CutMix es el mismo en todos los frames).
    Devuelve etiquetas "suaves" (one-hot mezclado + label smoothing), que se usan
    con `perdida_etiquetas_suaves`.
    """

    def __init__(self, num_clases, alpha_mixup=0.8, alpha_cutmix=1.0, prob_cutmix=0.5, suavizado=0.1, prob=1.0):
        self.prob = prob   # probabilidad de mezclar un batch (si no, solo label smoothing)
        self.num_clases = num_clases
        self.alpha_mixup = alpha_mixup
        self.alpha_cutmix = alpha_cutmix
        self.prob_cutmix = prob_cutmix
        self.suavizado = suavizado

    def __call__(self, x, y):
        y = etiquetas_suaves(y, self.num_clases, self.suavizado)
        if np.random.rand() >= self.prob:
            return x, y
        x_vuelta, y_vuelta = x.flip(0), y.flip(0)          # se mezcla cada clip con su "espejo" en el batch

        if np.random.rand() < self.prob_cutmix:
            lam = np.random.beta(self.alpha_cutmix, self.alpha_cutmix)
            alto, ancho = x.shape[-2:]
            h, w = int(alto * np.sqrt(1 - lam)), int(ancho * np.sqrt(1 - lam))
            cy, cx = np.random.randint(alto), np.random.randint(ancho)
            y0, y1 = np.clip([cy - h // 2, cy + h // 2], 0, alto)
            x0, x1 = np.clip([cx - w // 2, cx + w // 2], 0, ancho)
            x = x.clone()
            x[..., y0:y1, x0:x1] = x_vuelta[..., y0:y1, x0:x1]
            lam = 1 - (y1 - y0) * (x1 - x0) / (alto * ancho)  # proporción real que quedó
        else:
            lam = np.random.beta(self.alpha_mixup, self.alpha_mixup)
            x = x * lam + x_vuelta * (1 - lam)

        return x, y * lam + y_vuelta * (1 - lam)


def etiquetas_suaves(y, num_clases, suavizado=0.0):
    """One-hot con label smoothing."""
    suaves = torch.full((len(y), num_clases), suavizado / num_clases, device=y.device)
    suaves.scatter_(1, y.unsqueeze(1), 1 - suavizado + suavizado / num_clases)
    return suaves


def perdida_etiquetas_suaves(logits, objetivo):
    """Entropía cruzada contra etiquetas suaves."""
    return torch.sum(-objetivo * torch.log_softmax(logits.float(), dim=-1), dim=-1).mean()
