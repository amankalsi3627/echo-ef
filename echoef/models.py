"""Models. The EF models return a mean and a log-variance for each clip."""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

EF_MEAN, EF_STD = 55.0, 12.0  # rough scale of EF, so the network outputs are near 0-1


class EFHead(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.out = nn.Linear(features, 2)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        mean, logvar = self.out(x).float().unbind(1)
        return EF_MEAN + EF_STD * mean, logvar.clamp(-6, 4)


class VideoEF(nn.Module):
    """R(2+1)D-18: convolutions over space and time, so it can see motion."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.net = r2plus1d_18(weights=R2Plus1D_18_Weights.DEFAULT if pretrained else None)
        self.head = EFHead(self.net.fc.in_features)
        self.net.fc = nn.Identity()

    def forward(self, x):
        return self.head(self.net(x))


class FrameEF(nn.Module):
    """Baseline. Sees the same frames as VideoEF, but reads each one separately and
    averages the predictions, so it can't know their order or compare them."""

    def __init__(self, pretrained=True, backbone=None, features=512):
        super().__init__()
        if backbone is None:
            backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
            backbone.fc = nn.Identity()
        self.net, self.head = backbone, EFHead(features)

    def forward(self, x):
        b, c, t, h, w = x.shape
        mean, logvar = self.head(self.net(x.transpose(1, 2).reshape(b * t, c, h, w)))
        return mean.view(b, t).mean(1), logvar.view(b, t).mean(1)


def _tiny(conv, norm, final, strides):
    layers, prev = [], 3
    for width, stride in zip((16, 32, 64, 96), strides):
        layers += [conv(prev, width, 3, stride=stride, padding=1), norm(width), nn.ReLU(True)]
        prev = width
    return nn.Sequential(*layers, final(1), nn.Flatten())


class TinyVideoEF(nn.Module):
    """Small 3D CNN, for checking the pipeline on a laptop. Not for real results."""

    def __init__(self):
        super().__init__()
        s = [(1, 4, 4), (1, 2, 2), (2, 2, 2), (2, 2, 2)]
        self.net = _tiny(nn.Conv3d, nn.BatchNorm3d, nn.AdaptiveAvgPool3d, s)
        self.head = EFHead(96)

    def forward(self, x):
        return self.head(self.net(x))


def tiny_frame():
    net = _tiny(nn.Conv2d, nn.BatchNorm2d, nn.AdaptiveAvgPool2d, [4, 2, 2, 2])
    return FrameEF(backbone=net, features=96)


def build(name, pretrained=True):
    return {
        "video": lambda: VideoEF(pretrained),
        "frame": lambda: FrameEF(pretrained),
        "tiny-video": TinyVideoEF,
        "tiny-frame": tiny_frame,
    }[name]()


class UNet(nn.Module):
    """Small U-Net that outlines the left ventricle in one frame."""

    def __init__(self, width=16):
        super().__init__()

        def block(a, b):
            return nn.Sequential(
                nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
            )

        w = [width, width * 2, width * 4, width * 8]
        self.down = nn.ModuleList(block(a, b) for a, b in zip([1] + w[:3], w))
        self.up = nn.ModuleList(block(a + b, b) for a, b in zip(w[:0:-1], w[-2::-1]))
        self.pool, self.grow = nn.MaxPool2d(2), nn.Upsample(scale_factor=2)
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(self.pool(x) if i else x)
            skips.append(x)
        for block, skip in zip(self.up, skips[-2::-1]):
            x = block(torch.cat([self.grow(x), skip], 1))
        return self.out(x)


def beta_nll(mean, logvar, target, beta=0.5):
    """Gaussian negative log-likelihood, reweighted (Seitzer et al., 2022) so the model
    can't lower its loss by calling hard cases uncertain instead of learning them."""
    error = ((target - mean) / EF_STD) ** 2
    loss = 0.5 * (logvar + error * torch.exp(-logvar))
    return (loss * torch.exp(beta * logvar).detach()).mean()
