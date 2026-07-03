"""The CRNN: a CNN backbone, a bidirectional LSTM, and a CTC output head.

Input  : grayscale plate image (B, 1, 32, 160)
Backbone: collapses the height to 1 and produces a width-wise feature sequence
LSTM   : reads that sequence left-to-right and right-to-left
Head   : per-timestep scores over 37 classes (36 characters + CTC blank)
Output : logits (T, B, num_classes) ready for nn.CTCLoss / greedy decoding
"""
import torch
import torch.nn as nn

from . import config


def _conv_block(in_ch, out_ch, batch_norm=False):
    layers = [nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)]
    if batch_norm:
        layers.append(nn.BatchNorm2d(out_ch))
    layers.append(nn.ReLU(inplace=True))
    return layers


class CRNN(nn.Module):
    def __init__(self, num_classes=config.NUM_CLASSES, rnn_hidden=config.RNN_HIDDEN,
                 rnn_layers=config.RNN_LAYERS):
        super().__init__()
        # Height 32 -> 1, width 160 -> 41 time steps. Two (2,1) pools keep the
        # width resolution high so wide plates map to a long enough sequence.
        self.cnn = nn.Sequential(
            *_conv_block(1, 64),
            nn.MaxPool2d(2, 2),                                   # 32x160 -> 16x80
            *_conv_block(64, 128),
            nn.MaxPool2d(2, 2),                                   # -> 8x40
            *_conv_block(128, 256, batch_norm=True),
            *_conv_block(256, 256),
            nn.MaxPool2d((2, 2), (2, 1), (0, 1)),                 # -> 4x41
            *_conv_block(256, 512, batch_norm=True),
            *_conv_block(512, 512),
            nn.MaxPool2d((2, 2), (2, 1), (0, 1)),                 # -> 2x42
            nn.Conv2d(512, config.CNN_OUT, kernel_size=2, stride=1, padding=0),
            nn.BatchNorm2d(config.CNN_OUT),
            nn.ReLU(inplace=True),                                # -> 1x41
        )
        self.rnn = nn.LSTM(config.CNN_OUT, rnn_hidden, num_layers=rnn_layers,
                           bidirectional=True, dropout=0.2 if rnn_layers > 1 else 0.0)
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x):
        feat = self.cnn(x)                    # (B, C, 1, W')
        b, c, h, w = feat.size()
        assert h == 1, f"CNN height must collapse to 1, got {h}"
        feat = feat.squeeze(2)                # (B, C, W')
        feat = feat.permute(2, 0, 1)          # (W', B, C) = (T, B, C)
        seq, _ = self.rnn(feat)               # (T, B, 2*hidden)
        return self.fc(seq)                   # (T, B, num_classes) raw logits

    @torch.no_grad()
    def sequence_length(self, width=config.IMG_WIDTH, height=config.IMG_HEIGHT):
        """Number of CTC time steps produced for a given input width."""
        device = next(self.parameters()).device
        dummy = torch.zeros(1, 1, height, width, device=device)
        return self.cnn(dummy).size(-1)
