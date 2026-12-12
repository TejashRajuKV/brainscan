"""Small MRI segmentation, reconstruction and augmentation research models."""

import torch
from torch import nn
from torch.nn import functional as F


def conv_block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1), nn.ReLU(),
    )


class UNet(nn.Module):
    def __init__(self, in_channels: int = 1) -> None:
        super().__init__()
        self.low = conv_block(in_channels, 16)
        self.mid = conv_block(16, 32)
        self.bottom = conv_block(32, 64)
        self.up_mid = conv_block(96, 32)
        self.up_low = conv_block(48, 16)
        self.mask = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        low = self.low(x)
        mid = self.mid(F.max_pool2d(low, 2))
        bottom = self.bottom(F.max_pool2d(mid, 2))
        up_mid = self.up_mid(torch.cat((F.interpolate(bottom, scale_factor=2), mid), 1))
        up_low = self.up_low(torch.cat((F.interpolate(up_mid, scale_factor=2), low), 1))
        return self.mask(up_low)


class Autoencoder(nn.Module):
    def __init__(self, classes: int = 0) -> None:
        super().__init__()
        self.classes = classes
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 32, 4, 2, 1), nn.ReLU(), nn.Flatten(),
        )
        self.latent = nn.Linear(512, 32 if classes else 16)
        self.decoder = nn.Sequential(
            nn.Linear(16 + classes, 512), nn.ReLU(), nn.Unflatten(1, (32, 4, 4)),
            nn.ConvTranspose2d(32, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.latent(self.encoder(x)))

    def conditional_loss(self, x, labels):
        mean, log_variance = self.latent(self.encoder(x)).chunk(2, dim=1)
        log_variance = log_variance.clamp(-10, 10)
        z = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
        kl = 0.5 * (mean.square() + log_variance.exp() - 1 - log_variance).mean()
        return F.mse_loss(self.decode(z, labels), x) + 0.01 * kl

    def decode(self, z, labels):
        return self.decoder(torch.cat((z, F.one_hot(labels, self.classes).to(z.dtype)), dim=1))

    def sample(self, labels):
        return self.decode(torch.randn(len(labels), 16, device=labels.device), labels)


class Diffusion(nn.Module):
    def __init__(self, classes: int, steps: int = 32) -> None:
        super().__init__()
        self.classes = classes
        self.network = UNet(2 + classes)
        self.register_buffer("beta", torch.linspace(0.0001, 0.2, steps))
        self.register_buffer("alpha_bar", (1 - self.beta).cumprod(0))

    def forward(self, x, t, labels):
        condition = torch.cat((
            (t[:, None] / (len(self.beta) - 1)).to(x.dtype),
            F.one_hot(labels, self.classes).to(x.dtype),
        ), dim=1)
        return self.network(torch.cat((x, condition[:, :, None, None].expand(-1, -1, *x.shape[2:])), 1))

    def conditional_loss(self, x, labels):
        t = torch.randint(len(self.beta), (len(x),), device=x.device)
        alpha = self.alpha_bar[t, None, None, None]
        noise = torch.randn_like(x)
        noisy = alpha.sqrt() * (2 * x - 1) + (1 - alpha).sqrt() * noise
        return F.mse_loss(self(noisy, t, labels), noise)

    def sample(self, labels):
        x = torch.randn(len(labels), 1, 32, 32, device=labels.device)
        for step in reversed(range(len(self.beta))):
            t = torch.full_like(labels, step)
            beta, bar = self.beta[step], self.alpha_bar[step]
            previous_bar = self.alpha_bar[step - 1] if step else 1
            x = (x - beta * self(x, t, labels) / (1 - bar).sqrt()) / (1 - beta).sqrt()
            if step:
                variance = beta * (1 - previous_bar) / (1 - bar)
                x = x + variance.sqrt() * torch.randn_like(x)
        return ((x + 1) / 2).clamp(0, 1)


class SmallVisionTransformer(nn.Module):
    def __init__(self, classes: int) -> None:
        super().__init__()
        self.patches = nn.Conv2d(1, 64, 4, stride=4)
        self.position = nn.Parameter(torch.zeros(1, 64, 64))
        layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, classes))

    def forward(self, x):
        tokens = self.patches(x).flatten(2).transpose(1, 2)
        return self.head(self.encoder(tokens + self.position).mean(dim=1))
