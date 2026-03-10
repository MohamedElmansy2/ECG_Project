import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, channels: int = 32):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=5, padding=2)
        self.relu  = nn.ReLU()
        self.pool  = nn.MaxPool1d(kernel_size=5, stride=2, padding=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out = self.relu(out + x)   # residual addition
        return self.pool(out)


class ECGResNet(nn.Module):
    def __init__(self,
                 in_channels:  int = 1,
                 num_classes:  int = 5,
                 n_res_blocks: int = 5):
        super().__init__()
        self.first  = nn.Conv1d(in_channels, 32, kernel_size=5, padding=2)
        # Stack of n_res_blocks residual blocks — configurable via n_res_blocks
        self.blocks = nn.Sequential(*[ResidualBlock(32) for _ in range(n_res_blocks)])
        self.gap    = nn.AdaptiveAvgPool1d(1)
        self.fc1    = nn.Linear(32, 32)
        self.fc2    = nn.Linear(32, 32)
        self.relu   = nn.ReLU()
        self.out    = nn.Linear(32, num_classes)

    def conv_representation(self, x: torch.Tensor) -> torch.Tensor:
        x = self.first(x)
        x = self.blocks(x)
        return self.gap(x).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_representation(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.out(x)


class ECGResNetTransfer(nn.Module):
    def __init__(self, pretrained_model: ECGResNet, num_classes: int = 2):
        super().__init__()

        # ── Frozen backbone ──────────────────────────────────────────────
        self.first  = pretrained_model.first
        self.blocks = pretrained_model.blocks
        self.gap    = pretrained_model.gap
        self.fc1    = pretrained_model.fc1   # frozen — part of representation

        for m in [self.first, self.blocks, self.fc1]:
            for param in m.parameters():
                param.requires_grad = False

        self.relu = nn.ReLU()

        # ── Trainable head (paper "last two weight layers") ──────────────
        self.fc2 = nn.Linear(32, 32)
        self.out = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x = self.first(x)
            x = self.blocks(x)
            x = self.gap(x).squeeze(-1)
            x = self.relu(self.fc1(x))

        x = self.relu(self.fc2(x))
        return self.out(x)


def create_model(cfg: dict) -> ECGResNet:
    return ECGResNet(
        in_channels  = 1,
        num_classes  = 5,
        n_res_blocks = cfg.get("n_res_blocks", 5),
    )


def create_transfer_model(pretrained_model: ECGResNet,
                          num_classes: int = 2) -> ECGResNetTransfer:
    return ECGResNetTransfer(pretrained_model, num_classes=num_classes)
