import torch
import torch.nn as nn
import torch.nn.functional as F

class ArConv(nn.Module):
    def __init__(self, channels, kernel_size=3, stride=1, padding=1):
        super(ArConv, self).__init__()
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=(1, kernel_size),
                                stride=(1, stride), padding=(0, padding),
                                groups=channels, bias=False)

    def forward(self, x):
        y = self.dw_conv(x)
        y = y.permute(0, 1, 3, 2)
        y = self.dw_conv(y)
        y = y.permute(0, 1, 3, 2)
        return y

class ArConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, expansion, stride=1):
        super(ArConvBlock, self).__init__()
        exp_channels = in_channels * expansion
        self.expand = nn.Conv2d(in_channels, exp_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(exp_channels)

        if stride == 2:
            self.dw = nn.Conv2d(exp_channels, exp_channels, kernel_size=3,
                              stride=2, padding=1, groups=exp_channels, bias=False)
        else:
            self.dw = ArConv(exp_channels, kernel_size=3, stride=stride, padding=1)
        self.bn2 = nn.BatchNorm2d(exp_channels)
        self.project = nn.Conv2d(exp_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.stride = stride
        self.equal_dim = (in_channels == out_channels and stride == 1)

    def forward(self, x):
        identity = x
        out = self.expand(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dw(out)
        out = self.bn2(out)
        out = F.relu(out)
        out = self.project(out)
        out = self.bn3(out)
        if self.equal_dim:
            out = out + identity
        return out

class ArConvNet(nn.Module):
    def __init__(self, num_classes=4):
        super(ArConvNet, self).__init__()
        self.initial = nn.Conv2d(3, 24, kernel_size=4, stride=4, padding=0)
        self.blocks = nn.Sequential(
            ArConvBlock(24, 24, 4, 1),
            ArConvBlock(24, 24, 4, 1),
            ArConvBlock(24, 24, 4, 1),
            ArConvBlock(24, 32, 8, 2),
            ArConvBlock(32, 32, 8, 1),
            ArConvBlock(32, 32, 8, 1),
            ArConvBlock(32, 48, 12, 2),
            ArConvBlock(48, 48, 12, 1),
            ArConvBlock(48, 48, 12, 1),
            ArConvBlock(48, 48, 12, 1),
            ArConvBlock(48, 48, 12, 1),
            ArConvBlock(48, 48, 12, 1),
            ArConvBlock(48, 48, 12, 1),
            ArConvBlock(48, 48, 12, 1),
            ArConvBlock(48, 96, 16, 2),
            ArConvBlock(96, 96, 16, 1),
            ArConvBlock(96, 96, 16, 1),
        )
        self.dense = nn.Conv2d(96, 1536, kernel_size=1)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.output = nn.Linear(1536, num_classes)

    def forward(self, x):
        x = self.initial(x)
        x = self.blocks(x)
        x = self.dense(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.output(x)
        return x
