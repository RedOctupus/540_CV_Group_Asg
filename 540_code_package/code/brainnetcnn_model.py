from __future__ import annotations

import torch
import torch.nn as nn


class EdgeToEdgeBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, n_roi: int):
        super().__init__()
        self.n_roi = n_roi
        self.row_conv = nn.Conv2d(in_channels, out_channels, kernel_size=(1, n_roi))
        self.col_conv = nn.Conv2d(in_channels, out_channels, kernel_size=(n_roi, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        row_features = self.row_conv(x).repeat(1, 1, 1, self.n_roi)
        col_features = self.col_conv(x).repeat(1, 1, self.n_roi, 1)
        return row_features + col_features


class BrainNetCNN(nn.Module):
    def __init__(
        self,
        n_roi: int,
        channels: tuple[int, int, int, int] = (32, 64, 128, 256),
        dropout: float = 0.3,
        use_batchnorm: bool = False,
    ):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.e2e1 = EdgeToEdgeBlock(1, c1, n_roi)
        self.bn1 = nn.BatchNorm2d(c1) if use_batchnorm else nn.Identity()
        self.e2e2 = EdgeToEdgeBlock(c1, c2, n_roi)
        self.bn2 = nn.BatchNorm2d(c2) if use_batchnorm else nn.Identity()
        self.e2n = nn.Conv2d(c2, c3, kernel_size=(1, n_roi))
        self.bn3 = nn.BatchNorm2d(c3) if use_batchnorm else nn.Identity()
        self.n2g = nn.Conv2d(c3, c4, kernel_size=(n_roi, 1))
        self.bn4 = nn.BatchNorm2d(c4) if use_batchnorm else nn.Identity()

        self.act = nn.LeakyReLU(0.33, inplace=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c4, 128),
            nn.LeakyReLU(0.33, inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.bn1(self.e2e1(x))))
        x = self.drop(self.act(self.bn2(self.e2e2(x))))
        x = self.drop(self.act(self.bn3(self.e2n(x))))
        x = self.drop(self.act(self.bn4(self.n2g(x))))
        return self.head(x).squeeze(-1)
