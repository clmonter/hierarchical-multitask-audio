"""PANNs Cnn14 (16 kHz) with multitask heads.

Adapted from https://github.com/qiuqiangkong/audioset_tagging_cnn (MIT License).
Attribute names of the backbone are kept so that the official
`Cnn14_16k_mAP=0.438.pth` checkpoint loads with `strict=False`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.augmentation import SpecAugmentation
from torchlibrosa.stft import LogmelFilterBank, Spectrogram

from .heads import MultitaskHead


def init_layer(layer):
    nn.init.xavier_uniform_(layer.weight)
    if getattr(layer, "bias", None) is not None:
        layer.bias.data.fill_(0.)


def init_bn(bn):
    bn.bias.data.fill_(0.)
    bn.weight.data.fill_(1.)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        init_layer(self.conv1)
        init_layer(self.conv2)
        init_bn(self.bn1)
        init_bn(self.bn2)

    def forward(self, x, pool_size=(2, 2), pool_type='avg'):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_type == 'max':
            return F.max_pool2d(x, kernel_size=pool_size)
        if pool_type == 'avg':
            return F.avg_pool2d(x, kernel_size=pool_size)
        if pool_type == 'avg+max':
            return F.avg_pool2d(x, kernel_size=pool_size) + F.max_pool2d(x, kernel_size=pool_size)
        raise ValueError(f"Incorrect pool_type: {pool_type}")


class Cnn14_16k_Multitask(nn.Module):
    SAMPLE_RATE = 16000

    def __init__(self, n_events, n_scenes, architecture="sequential",
                 sample_rate=16000, window_size=512, hop_size=160, mel_bins=64, fmin=50, fmax=8000):
        super().__init__()

        self.spectrogram_extractor = Spectrogram(
            n_fft=window_size, hop_length=hop_size, win_length=window_size, window='hann',
            center=True, pad_mode='reflect', freeze_parameters=True)
        self.logmel_extractor = LogmelFilterBank(
            sr=sample_rate, n_fft=window_size, n_mels=mel_bins, fmin=fmin, fmax=fmax,
            ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True)
        self.spec_augmenter = SpecAugmentation(
            time_drop_width=64, time_stripes_num=2, freq_drop_width=8, freq_stripes_num=2)

        self.bn0 = nn.BatchNorm2d(mel_bins)
        self.conv_block1 = ConvBlock(1, 64)
        self.conv_block2 = ConvBlock(64, 128)
        self.conv_block3 = ConvBlock(128, 256)
        self.conv_block4 = ConvBlock(256, 512)
        self.conv_block5 = ConvBlock(512, 1024)
        self.conv_block6 = ConvBlock(1024, 2048)
        self.fc1 = nn.Linear(2048, 2048, bias=True)

        init_bn(self.bn0)
        init_layer(self.fc1)

        self.head = MultitaskHead(2048, n_events, n_scenes, architecture)

    def embed(self, waveform):
        """waveform: [batch, samples] -> embedding [batch, 2048]"""
        x = self.spectrogram_extractor(waveform)   # [B, 1, T, F]
        x = self.logmel_extractor(x)               # [B, 1, T, mel]

        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        if self.training:
            x = self.spec_augmenter(x)

        for block, pool in [(self.conv_block1, (2, 2)), (self.conv_block2, (2, 2)),
                            (self.conv_block3, (2, 2)), (self.conv_block4, (2, 2)),
                            (self.conv_block5, (2, 2)), (self.conv_block6, (1, 1))]:
            x = block(x, pool_size=pool, pool_type='avg')
            x = F.dropout(x, p=0.2, training=self.training)

        x = torch.mean(x, dim=3)
        x = torch.max(x, dim=2)[0] + torch.mean(x, dim=2)
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu_(self.fc1(x))
        return x

    def forward(self, waveform):
        return self.head(self.embed(waveform))
