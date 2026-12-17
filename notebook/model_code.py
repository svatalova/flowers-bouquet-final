"""Архитектура финального сабмита v14: ResNet-50 + SE-ResNet-50, обученные с нуля.

Требование соревнования: предобученные веса, включая ImageNet, а также
эмбеддинги и дистилляцию из них - запрещены. Здесь модель создается только
из torch.nn и инициализируется случайно; torchvision.models не импортируется.

Модели:
  * `ResNet50`   - базовая R50 для треков ансамбля (stem 7x7/2 + maxpool, блоки 3-4-6-3);
  * `SEResNet50` - R50 с Squeeze-and-Excitation: перекалибровка каналов,
                   дает другую нишу ошибок, согласие с ансамблем около 0.645.

Последовательные слои собраны в nn.Sequential, ветвления и остаточные связи
описаны явно в forward - как требует проверка воспроизводимости.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

n_cls = 30

class SEBlock(nn.Module):
    """Squeeze-and-Excitation: глобальный пул -> два FC -> порог по каналам."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # ветвление: масштабирование карт признаков весами w_c
        return x * self.fc(self.pool(x)).unsqueeze(-1).unsqueeze(-1)

class Bottleneck(nn.Module):
    """Блок ResNet-50: 1x1 сжатие -> 3x3 -> 1x1 расширение плюс shortcut."""

    expansion = 4

    def __init__(self, in_planes: int, planes: int, stride: int = 1, se: bool = False):
        super().__init__()
        out_planes = planes * self.expansion
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, out_planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(out_planes) if se else None
        self.downsample = None
        if stride != 1 or in_planes != out_planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_planes),
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.se is not None:
            out = self.se(out)          # ветвление SE внутри остаточной ветви
        return self.relu(out + identity)  # остаточная связь

def make_stage(in_planes: int, planes: int, blocks: int, stride: int,
               se: bool = False) -> nn.Sequential:
    """Стадия из blocks одинаковых блоков; страйд только у первого."""
    layers = [Bottleneck(in_planes, planes, stride, se=se)]
    for _ in range(1, blocks):
        layers.append(Bottleneck(planes * 4, planes, 1, se=se))
    return nn.Sequential(*layers)

class ResNet(nn.Module):
    """ResNet-50 (se=False) или SE-ResNet-50 (se=True) со случайной инициализацией."""

    def __init__(self, n_classes: int = n_cls, se: bool = True):
        super().__init__()
        # stem: 7x7/2 -> BN -> ReLU -> maxpool/2 (собран в nn.Sequential)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = make_stage(64, 64, 3, 1, se)
        self.layer2 = make_stage(256, 128, 4, 2, se)
        self.layer3 = make_stage(512, 256, 6, 2, se)
        self.layer4 = make_stage(1024, 512, 3, 2, se)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(2048, n_classes),
        )
        self._init_weights()

    def _init_weights(self):
        """Kaiming по сверткам, BN -> (1, 0), последняя BN блока занулена."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, Bottleneck):
                nn.init.zeros_(m.bn3.weight)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.head(x)

def build_model(arch: str = "r50_se", n_classes: int = n_cls) -> ResNet:
    """arch, r50 для треков ансамбля или r50_se для se-варианта"""
    if arch not in ("r50", "r50_se"):
        raise ValueError(f"неизвестная архитектура: {arch}")
    return ResNet(n_classes=n_classes, se=(arch == "r50_se"))

if __name__ == "__main__":
    for arch in ("r50", "r50_se"):
        m = build_model(arch)
        n = sum(p.numel() for p in m.parameters())
        with torch.inference_mode():
            y = m(torch.randn(2, 3, 160, 160))
        print(f"{arch:7s} params {n:,} out {tuple(y.shape)}")
