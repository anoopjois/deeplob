"""DeepLOB (Zhang, Zohren, Roberts 2019), following the authors' original Keras code
(zcakhaa repo, first release 4adde33, jupyter/run_train_represent.ipynb) for structure:

  conv block x3: [1x2 s(1,2)] / [1x2 s(1,2)] / [1x10], each followed by two 4x1 convs with
  'same' zero padding (Keras pads 1 top / 2 bottom for an even kernel); LeakyReLU(0.01) after
  every conv. Inception: (1x1 -> 3x1), (1x1 -> 5x1), (maxpool 3x1 stride 1 'same' -> 1x1),
  LeakyReLU after every conv, concatenated on channels -> reshape (T, 3*inc) -> LSTM(64) ->
  Dense(3). Softmax lives in the loss (CrossEntropyLoss on logits).

Widths: the paper (and CLAUDE.md) say 16 conv filters and 32 per Inception branch; every
version of the authors' code uses 32 and 64. Both are supported (conv_filters, inc_filters).
Initialisation mimics Keras defaults (glorot_uniform kernels, zero biases, orthogonal LSTM
recurrent weights, forget-gate bias 1).
"""
from __future__ import annotations

import torch
from torch import nn


def _act():
    return nn.LeakyReLU(0.01)


def _conv41(c: int) -> nn.Sequential:
    # Keras padding='same' for kernel 4 along time: 1 row on top, 2 at the bottom
    return nn.Sequential(nn.ZeroPad2d((0, 0, 1, 2)), nn.Conv2d(c, c, (4, 1)), _act())


class DeepLOB(nn.Module):
    def __init__(self, conv_filters: int = 16, inc_filters: int = 32, lstm_units: int = 64,
                 n_features: int = 40, n_classes: int = 3):
        super().__init__()
        c, i = conv_filters, inc_filters
        assert n_features == 40, "the 1x2/1x2/1x10 reduction assumes 40 features"
        self.block1 = nn.Sequential(nn.Conv2d(1, c, (1, 2), stride=(1, 2)), _act(), _conv41(c), _conv41(c))
        self.block2 = nn.Sequential(nn.Conv2d(c, c, (1, 2), stride=(1, 2)), _act(), _conv41(c), _conv41(c))
        self.block3 = nn.Sequential(nn.Conv2d(c, c, (1, 10)), _act(), _conv41(c), _conv41(c))
        self.inc3 = nn.Sequential(nn.Conv2d(c, i, 1), _act(), nn.Conv2d(i, i, (3, 1), padding=(1, 0)), _act())
        self.inc5 = nn.Sequential(nn.Conv2d(c, i, 1), _act(), nn.Conv2d(i, i, (5, 1), padding=(2, 0)), _act())
        self.incp = nn.Sequential(nn.MaxPool2d((3, 1), stride=1, padding=(1, 0)), nn.Conv2d(c, i, 1), _act())
        self.lstm = nn.LSTM(input_size=3 * i, hidden_size=lstm_units, batch_first=True)
        self.fc = nn.Linear(lstm_units, n_classes)
        self.reset_parameters_keras()

    def reset_parameters_keras(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        H = self.lstm.hidden_size
        for name, p in self.lstm.named_parameters():
            if name.startswith("weight_ih"):
                for g in range(4):  # Keras initialises the stacked kernel; per-gate is close enough
                    nn.init.xavier_uniform_(p.data[g * H:(g + 1) * H])
            elif name.startswith("weight_hh"):
                for g in range(4):
                    nn.init.orthogonal_(p.data[g * H:(g + 1) * H])
            elif name.startswith("bias"):
                nn.init.zeros_(p)
        self.lstm.bias_ih_l0.data[H:2 * H] = 1.0  # unit_forget_bias (PyTorch gate order i, f, g, o)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 100, 40] -> logits [B, 3]."""
        x = x.unsqueeze(1)                      # [B, 1, T, 40]
        x = self.block3(self.block2(self.block1(x)))  # [B, c, T, 1]
        x = torch.cat([self.inc3(x), self.inc5(x), self.incp(x)], dim=1)  # [B, 3i, T, 1]
        x = x.squeeze(-1).transpose(1, 2)       # [B, T, 3i]
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])


def param_table(model: nn.Module) -> dict:
    """Parameter counts per top-level layer group and total."""
    groups = {name: sum(p.numel() for p in mod.parameters()) for name, mod in model.named_children()}
    groups["total"] = sum(p.numel() for p in model.parameters())
    return groups
