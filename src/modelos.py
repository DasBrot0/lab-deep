"""
Modelos:
  1. ViTVideoDesdeCero     -> ViT de video entrenado desde cero (estilo ViViT, tubelets + atención espacio-temporal)
  2. ViTVideoPreentrenado  -> ViT de imágenes preentrenado (timm) aplicado por frame + transformer temporal
  3. RedSiamesaVideo       -> codificador (2) + proyección a embeddings L2 para triplet loss / recuperación
  4. AutoencoderVideo      -> encoder-decoder convolucional 3D; su vector latente se clasifica con XGBoost
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath, trunc_normal_


# =========================================================
# 1. ViT de video desde cero
# =========================================================
class EmbeddingTubelet(nn.Module):
    """
    Divide el video en "tubelets" (parches 3D de t x p x p) y los proyecta a `dim`.
    Es el equivalente en video del PatchEmbedding de un ViT: un Conv3d con stride = tamaño del parche.
    """

    def __init__(self, dim, tubelet=(2, 16, 16), canales=3):
        super().__init__()
        self.proyeccion = nn.Conv3d(canales, dim, kernel_size=tubelet, stride=tubelet)

    def forward(self, x):                        # x: [B, T, C, H, W]
        x = self.proyeccion(x.transpose(1, 2))   # [B, dim, T', H', W']
        return x.flatten(3).permute(0, 2, 3, 1)  # [B, T', N, dim]  (N = H' * W')


class AtencionMultiCabeza(nn.Module):
    """Self-attention multi-cabeza usando scaled_dot_product_attention (FlashAttention si está disponible)."""

    def __init__(self, dim, cabezas, dropout=0.0):
        super().__init__()
        self.cabezas = cabezas
        self.qkv = nn.Linear(dim, dim * 3)
        self.proyeccion = nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.cabezas, D // self.cabezas).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.proyeccion(x.transpose(1, 2).reshape(B, N, D))


class BloqueTransformer(nn.Module):
    """Bloque pre-norm: x + Atención(LN(x)),  x + MLP(LN(x)), con stochastic depth (DropPath)."""

    def __init__(self, dim, cabezas, ratio_mlp=4.0, dropout=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.atencion = AtencionMultiCabeza(dim, cabezas, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * ratio_mlp)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * ratio_mlp), dim),
            nn.Dropout(dropout),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        x = x + self.drop_path(self.atencion(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class ViTVideoDesdeCero(nn.Module):
    """
    ViT de video (ViViT "modelo 1": atención conjunta sobre todos los tokens espacio-temporales).

    Con 16 frames de 112x112 y tubelets 2x16x16 salen 8 x 7 x 7 = 392 tokens.
    Embedding posicional factorizado (uno temporal + uno espacial) y clasificación
    con el promedio de los tokens, que es más estable que el token CLS cuando hay pocos datos.
    """

    def __init__(self, num_clases, frames=16, tam=112, tubelet=(2, 16, 16), dim=384,
                 profundidad=8, cabezas=6, ratio_mlp=4.0, dropout=0.0, drop_path=0.1, dropout_cabeza=0.3):
        super().__init__()
        t_tokens = frames // tubelet[0]
        n_tokens = (tam // tubelet[1]) * (tam // tubelet[2])

        self.embedding = EmbeddingTubelet(dim, tubelet)
        self.pos_temporal = nn.Parameter(torch.zeros(1, t_tokens, 1, dim))
        self.pos_espacial = nn.Parameter(torch.zeros(1, 1, n_tokens, dim))

        tasas = torch.linspace(0, drop_path, profundidad).tolist()   # stochastic depth creciente
        self.bloques = nn.ModuleList([
            BloqueTransformer(dim, cabezas, ratio_mlp, dropout, tasa) for tasa in tasas
        ])
        self.norm = nn.LayerNorm(dim)
        self.dropout_cabeza = nn.Dropout(dropout_cabeza)
        self.cabeza = nn.Linear(dim, num_clases)
        self._inicializar_pesos()

    def _inicializar_pesos(self):
        trunc_normal_(self.pos_temporal, std=0.02)
        trunc_normal_(self.pos_espacial, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):                                       # x: [B, T, C, H, W]
        x = self.embedding(x)                                   # [B, T', N, D]
        x = x + self.pos_temporal + self.pos_espacial
        x = x.flatten(1, 2)                                     # [B, T'*N, D]
        for bloque in self.bloques:
            x = bloque(x)
        x = self.norm(x).mean(dim=1)
        return self.cabeza(self.dropout_cabeza(x))


# =========================================================
# 2. ViT preentrenado + agregación temporal
# =========================================================
class ViTVideoPreentrenado(nn.Module):
    """
    Aplica un ViT de imágenes preentrenado (timm) a cada frame y combina los
    frames con un pequeño transformer temporal:

        frames [B, T, C, 224, 224] -> ViT (por frame) -> [B, T, D] -> +pos temporal
        -> TransformerEncoder (capas_temporales) -> promedio -> LayerNorm -> cabeza

    Con num_clases=0 no tiene cabeza y devuelve el vector de características (lo usa la siamesa).
    """

    def __init__(self, num_clases, backbone="vit_base_patch16_224.augreg2_in21k_ft_in1k", frames=8,
                 capas_temporales=1, drop_path=0.1, dropout_cabeza=0.3, preentrenado=True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=preentrenado, num_classes=0,
                                          drop_path_rate=drop_path)
        dim = self.backbone.num_features

        self.pos_temporal = nn.Parameter(torch.zeros(1, frames, dim))
        trunc_normal_(self.pos_temporal, std=0.02)
        capa = nn.TransformerEncoderLayer(dim, nhead=8, dim_feedforward=2 * dim, dropout=0.1,
                                          activation="gelu", batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(capa, capas_temporales, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.dropout_cabeza = nn.Dropout(dropout_cabeza)
        self.cabeza = nn.Linear(dim, num_clases) if num_clases > 0 else nn.Identity()
        self.dim_salida = dim

    def normalizacion(self):
        """Media y desviación con las que se preentrenó el backbone."""
        cfg = timm.data.resolve_model_data_config(self.backbone)
        return cfg["mean"], cfg["std"]

    def congelar_backbone(self, bloques_entrenables):
        """
        bloques_entrenables = -1 -> todo el backbone se entrena (fine-tuning completo)
        bloques_entrenables =  0 -> backbone congelado (solo se entrena lo temporal + cabeza)
        bloques_entrenables =  N -> solo los últimos N bloques del ViT se entrenan
        """
        if bloques_entrenables < 0:
            return
        for p in self.backbone.parameters():
            p.requires_grad = False
        if bloques_entrenables > 0:
            for bloque in self.backbone.blocks[-bloques_entrenables:]:
                for p in bloque.parameters():
                    p.requires_grad = True
            for p in self.backbone.norm.parameters():
                p.requires_grad = True

    def caracteristicas(self, x):                     # x: [B, T, C, H, W]
        B, T = x.shape[:2]
        f = self.backbone(x.flatten(0, 1)).view(B, T, -1)
        f = self.temporal(f + self.pos_temporal[:, :T])
        return self.norm(f.mean(dim=1))

    def forward(self, x):
        return self.cabeza(self.dropout_cabeza(self.caracteristicas(x)))


# =========================================================
# 3. Red siamesa
# =========================================================
class RedSiamesaVideo(nn.Module):
    """
    Codificador compartido (ViTVideoPreentrenado sin cabeza) + proyección a un
    espacio de embeddings de `dim_embedding` dimensiones normalizado (L2).
    "Siamesa" porque el mismo codificador (mismos pesos) procesa ancla, positivo y negativo.
    """

    def __init__(self, codificador, dim_embedding=128):
        super().__init__()
        self.codificador = codificador
        self.embedding = nn.Sequential(
            nn.Linear(codificador.dim_salida, dim_embedding, bias=False),
            nn.BatchNorm1d(dim_embedding),
        )
        nn.init.kaiming_normal_(self.embedding[0].weight, nonlinearity="linear")

    def forward(self, x):
        emb = self.embedding(self.codificador.caracteristicas(x))
        return F.normalize(emb.float(), p=2, dim=1)


# =========================================================
# 4. Autoencoder de video (encoder-decoder)
# =========================================================
def _bloque_conv3d(entrada, salida, transpuesta=False):
    """Conv3d (o ConvTranspose3d) que reduce (o duplica) T, H y W a la mitad, + BatchNorm + GELU."""
    conv = (nn.ConvTranspose3d(entrada, salida, 4, stride=2, padding=1) if transpuesta
            else nn.Conv3d(entrada, salida, 3, stride=2, padding=1))
    return nn.Sequential(conv, nn.BatchNorm3d(salida), nn.GELU())


class AutoencoderVideo(nn.Module):
    """
    Autoencoder convolucional 3D. Se entrena SIN etiquetas (reconstruir el clip) y el
    vector latente se usa después como representación del video (p. ej. para XGBoost).

        clip [B, 16, 3, 112, 112] -> encoder (Conv3d) -> [B, 256, 2, 7, 7] -> Linear -> latente [B, dim_latente]
        latente -> Linear -> [B, 256, 2, 7, 7] -> decoder (ConvTranspose3d) -> clip reconstruido
    """

    def __init__(self, frames=16, tam=112, dim_latente=256, canales=(32, 64, 128, 256)):
        super().__init__()
        c1, c2, c3, c4 = canales
        self.forma = (c4, frames // 8, tam // 16, tam // 16)   # 1 reducción espacial extra en la 1ª capa
        dim_plana = c4 * (frames // 8) * (tam // 16) ** 2

        self.encoder = nn.Sequential(
            nn.Conv3d(3, c1, 3, stride=(1, 2, 2), padding=1), nn.BatchNorm3d(c1), nn.GELU(),
            _bloque_conv3d(c1, c2), _bloque_conv3d(c2, c3), _bloque_conv3d(c3, c4),
            nn.Flatten(), nn.Linear(dim_plana, dim_latente),
        )
        self.decoder = nn.Sequential(
            nn.Linear(dim_latente, dim_plana), nn.Unflatten(1, self.forma),
            _bloque_conv3d(c4, c3, True), _bloque_conv3d(c3, c2, True), _bloque_conv3d(c2, c1, True),
            nn.ConvTranspose3d(c1, 3, (3, 4, 4), stride=(1, 2, 2), padding=1),
        )

    def codificar(self, x):                           # x: [B, T, C, H, W]
        return self.encoder(x.transpose(1, 2))        # [B, dim_latente]

    def forward(self, x):
        return self.decoder(self.codificar(x)).transpose(1, 2)   # [B, T, C, H, W]


def contar_parametros(modelo):
    """(total, entrenables) en millones."""
    total = sum(p.numel() for p in modelo.parameters())
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return total / 1e6, entrenables / 1e6
