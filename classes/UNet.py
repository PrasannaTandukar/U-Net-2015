import torch.nn as nn
import DoubleConvolution

class UNet(nn.Module):
    def __init__(self, input_channel, output_channel, base=64):
        super().__init__()
        self.down1 = DoubleConvolution(input_channel, base)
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

        self.out = nn.Conv2d(base, output_channel, kernel_size=1)