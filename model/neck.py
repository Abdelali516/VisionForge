import torch
import torch.nn as nn
import torch.nn.functional as F


class Neck(nn.Module):
    def __init__(self):
        super().__init__()

        # Project backbone features to 256 channels
        self.proj1 = nn.Conv2d(64, 256, kernel_size=1)
        self.proj2 = nn.Conv2d(128, 256, kernel_size=1)
        self.proj3 = nn.Conv2d(256, 256, kernel_size=1)
        self.proj4 = nn.Conv2d(512, 256, kernel_size=1)

        # Refine fused features
        self.refine3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.refine2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.refine1 = nn.Conv2d(256, 256, kernel_size=3, padding=1)

    def forward(self, features):
        feature1, feature2, feature3, feature4 = features

        # Project all features to 256 channels
        p1 = self.proj1(feature1)
        p2 = self.proj2(feature2)
        p3 = self.proj3(feature3)
        p4 = self.proj4(feature4)

        # Upsample and fuse Feature 4 with Feature 3
        up4 = F.interpolate(
            p4,
            size=p3.shape[-2:], # take the last two element 
            mode="nearest" # upsample using the nearest existing values 
        )
        out3 = self.refine3(p3 + up4)

        # Upsample and fuse with Feature 2
        up3 = F.interpolate(
            out3,
            size=p2.shape[-2:],
            mode="nearest"
        )
        out2 = self.refine2(p2 + up3)

        # Upsample and fuse with Feature 1
        up2 = F.interpolate(
            out2,
            size=p1.shape[-2:],
            mode="nearest"
        )
        out1 = self.refine1(p1 + up2)

        return out1, out2, out3, p4
