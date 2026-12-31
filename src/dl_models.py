"""Small sequence / tabular regressors for Oxford SOH under LOCO.

Deliberately tiny: 518 samples across 8 cells. Input is (batch, k, n_feat); the
tabular MLP is the k = 1 case and flattens.
"""

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, n_feat, k, hidden=64, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_feat * k, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class RNN(nn.Module):
    """LSTM / GRU / BiLSTM: last time step of the top layer -> linear head."""

    def __init__(self, n_feat, k, kind="lstm", hidden=32, dropout=0.1):
        super().__init__()
        bidir = kind == "bilstm"
        cell = nn.GRU if kind == "gru" else nn.LSTM
        h = 24 if bidir else hidden
        self.rnn = cell(n_feat, h, num_layers=1, batch_first=True, bidirectional=bidir)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(h * (2 if bidir else 1), 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(self.drop(out[:, -1, :])).squeeze(-1)


class CNN1D(nn.Module):
    def __init__(self, n_feat, k, ch=32, dropout=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_feat, ch, 3, padding=1), nn.ReLU(),
            nn.Conv1d(ch, ch, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(ch, 1)

    def forward(self, x):
        z = self.conv(x.transpose(1, 2)).squeeze(-1)
        return self.head(self.drop(z)).squeeze(-1)


class TCNBlock(nn.Module):
    """Dilated causal conv with a residual connection (kernel 2)."""

    def __init__(self, c_in, c_out, dilation, dropout=0.1):
        super().__init__()
        self.pad = dilation  # (kernel-1) * dilation, kernel = 2
        self.conv = nn.Conv1d(c_in, c_out, 2, dilation=dilation)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        z = self.conv(nn.functional.pad(x, (self.pad, 0)))
        return self.act(self.drop(z) + self.res(x))


class TCN(nn.Module):
    def __init__(self, n_feat, k, ch=32, dropout=0.1):
        super().__init__()
        self.blocks = nn.Sequential(
            TCNBlock(n_feat, ch, 1, dropout),
            TCNBlock(ch, ch, 2, dropout),
        )
        self.head = nn.Linear(ch, 1)

    def forward(self, x):
        z = self.blocks(x.transpose(1, 2))
        return self.head(z[:, :, -1]).squeeze(-1)


class TransformerEnc(nn.Module):
    def __init__(self, n_feat, k, d_model=32, nhead=2, layers=1, ff=64, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(n_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, k, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        z = self.enc(self.proj(x) + self.pos)
        return self.head(z.mean(dim=1)).squeeze(-1)


def build(name, n_feat, k, hidden):
    if name == "MLP":
        return MLP(n_feat, k, hidden=hidden)
    if name in ("LSTM", "GRU", "BiLSTM"):
        return RNN(n_feat, k, kind=name.lower(), hidden=hidden)
    if name == "CNN1D":
        return CNN1D(n_feat, k, ch=hidden)
    if name == "TCN":
        return TCN(n_feat, k, ch=hidden)
    if name == "Transformer":
        return TransformerEnc(n_feat, k, d_model=hidden)
    raise ValueError(name)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
