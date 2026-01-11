import torch.nn as nn

class DoubleConvolution(nn.Module):
    def __init__(self, input_channel, output_channel):
        super().__init__()
        self.double_convolution = nn.Sequential(
            nn.Conv2d(input_channel, output_channel, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.Conv2d(output_channel, output_channel, kernel_size=3, padding=0),
            nn.ReLU()
        )
    
    def forward(self, x):
        return self.double_convolution(x)