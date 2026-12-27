"""CNN de ferrugem: normalização de iluminação + ResNet18 pré-treinada."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class IlluminationNorm(nn.Module):
    """Remove o ganho global de luz preservando a cromaticidade (razão R/G).

    Uma mancha de ferrugem é alaranjada e localizada; um problema de iluminação
    muda o brilho de forma suave em toda a folha. Por isso:
      1) dividimos RGB pela luminância média da imagem (ganho de luz);
      2) acrescentamos um canal de textura local (L - média local 9x9), que
         destaca pústulas pontuais e ignora gradientes suaves de sombra.
    """

    LUM = torch.tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lum = (x * self.LUM.to(x.device)).sum(dim=1, keepdim=True)
        ganho = lum.mean(dim=(2, 3), keepdim=True).clamp(min=0.04)
        rgb = (x / ganho * 0.38).clamp(0, 2.0)
        lum_n = (rgb * self.LUM.to(x.device)).sum(dim=1, keepdim=True)
        suave = F.avg_pool2d(lum_n, kernel_size=9, stride=1, padding=4)
        textura = lum_n - suave
        return torch.cat([rgb, textura], dim=1)


class CNNFerrugem(nn.Module):
    """Entrada RGB [0,1] 160x160 → logit único (ponderado 3× para positivos).

    Usa ResNet18 pré-treinada em ImageNet como extrator de textura/forma, com
    a primeira convolução adaptada para 4 canais (3 RGB normalizados + textura).
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.norm = IlluminationNorm()
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        conv = self.backbone.conv1
        nova = nn.Conv2d(4, conv.out_channels, kernel_size=conv.kernel_size,
                         stride=conv.stride, padding=conv.padding, bias=False)
        with torch.no_grad():
            nova.weight[:, :3] = conv.weight
            nova.weight[:, 3] = conv.weight.mean(dim=1) * 0.5
        self.backbone.conv1 = nova
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)
        self.media = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.desvio = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = self.norm(x)
        rgb = (n[:, :3] - self.media.to(x.device)) / self.desvio.to(x.device)
        textura = n[:, 3:4] / 0.08
        return self.backbone(torch.cat([rgb, textura], dim=1)).squeeze(1)


def probabilidade_contaminacao(logit: torch.Tensor, pos_weight: float = 3.0) -> torch.Tensor:
    """Converte o logit treinado com pos_weight em probabilidade real de ferrugem.

    Com BCEWithLogitsLoss(pos_weight=w), o ótimo satisfaz odds_modelo = w · odds_reais.
    Subtraindo ln(w) recuperamos a chance real de contaminação, sobre a qual
    se aplica o limiar de 40% (e não uma probabilidade inflada pelo peso do erro).
    """
    return torch.sigmoid(logit - math.log(pos_weight))
