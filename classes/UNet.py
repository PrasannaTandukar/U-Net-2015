import torch
import torch.nn as nn
from .DoubleConvolution import DoubleConvolution

class UNet(nn.Module):
    def __init__(self, input_channels, output_channels, base=64):
        super().__init__()
        self.down1 = DoubleConvolution(input_channels, base)
        self.down2 = DoubleConvolution(base, base*2)
        self.down3 = DoubleConvolution(base*2, base*4)
        self.down4 = DoubleConvolution(base*4, base*8)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = DoubleConvolution(base*8, base*16)

        self.up4 = nn.ConvTranspose2d(base*16, base*8, kernel_size=2, stride=2)
        self.conv4 = DoubleConvolution(base*16, base*8)

        self.up3 = nn.ConvTranspose2d(base*8, base*4, kernel_size=2, stride=2)
        self.conv3 = DoubleConvolution(base*8, base*4)

        self.up2 = nn.ConvTranspose2d(base*4, base*2, kernel_size=2, stride=2)
        self.conv2 = DoubleConvolution(base*4, base*2)

        self.up1 = nn.ConvTranspose2d(base*2, base, kernel_size=2, stride=2)
        self.conv1 = DoubleConvolution(base*2, base)

        self.out = nn.Conv2d(base, output_channels, kernel_size=1)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(self.pool(d1))
        d3 = self.down3(self.pool(d2))
        d4 = self.down4(self.pool(d3))

        b = self.bottleneck(self.pool(d4))

        u4 = self.up4(b)
        d4_cropped = self.center_crop(d4, u4.shape[2], u4.shape[3])
        u4 = torch.cat([u4, d4_cropped], dim=1)
        u4 = self.conv4(u4)

        u3 = self.up3(u4)
        d3_cropped = self.center_crop(d3, u3.shape[2], u3.shape[3])
        u3 = torch.cat([u3, d3_cropped], dim=1)
        u3 = self.conv3(u3)

        u2 = self.up2(u3)
        d2_cropped = self.center_crop(d2, u2.shape[2], u2.shape[3])
        u2 = torch.cat([u2, d2_cropped], dim=1)
        u2 = self.conv2(u2)

        u1 = self.up1(u2)
        d1_cropped = self.center_crop(d1, u1.shape[2], u1.shape[3])
        u1 = torch.cat([u1, d1_cropped], dim=1)
        u1 = self.conv1(u1)

        return self.out(u1)
    
    def center_crop(self, x, target_h, target_w):
        _, _, h, w = x.shape
        top = (h - target_h) // 2
        left = (w - target_w) // 2
        return x[:, :, top:top+target_h, left:left+target_w]
