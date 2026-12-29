import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()

        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )

        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)

        return x


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()

        # Initial feature extraction
        self.stem = ConvBlock(3, 32, kernel_size=3, stride=2)


        self.stage1 = nn.Sequential(
            ConvBlock(32, 64, kernel_size=3, stride=2), # increse the number of channels and reduces spatial resolution
            ConvBlock(64, 64, kernel_size=3, stride=1)  # keep the number of channels unchanged and extracts more features at that resolution 
        ) 

        self.stage2 = nn.Sequential(
            ConvBlock(64, 128, kernel_size=3, stride=2),
            ConvBlock(128, 128, kernel_size=3, stride=1)
        )

        self.stage3 = nn.Sequential(
            ConvBlock(128, 256, kernel_size=3, stride=2),
            ConvBlock(256, 256, kernel_size=3, stride=1)
        )

        self.stage4 = nn.Sequential(
            ConvBlock(256, 512, kernel_size=3, stride=2),
            ConvBlock(512, 512, kernel_size=3, stride=1)
        )

    def forward(self, x):
        x = self.stem(x)

        x = self.stage1(x)
        feature1 = x

        x = self.stage2(x)
        feature2 = x

        x = self.stage3(x)
        feature3 = x

        x = self.stage4(x)

        return feature1, feature2, feature3, x

