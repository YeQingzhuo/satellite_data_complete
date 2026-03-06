# model/SAITS.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        # x: (B, L, D)
        return x + self.pe[:, : x.size(1)]


class SAITS(nn.Module):
    """
    Simplified SAITS:
    Input:  (B, K, L)
    Output: (B, K, L)
    """

    def __init__(
        self,
        n_steps,
        n_features,
        d_model=256,
        n_layers=4,
        n_heads=4,
        dropout=0.1,
    ):
        super().__init__()

        self.n_steps = n_steps
        self.n_features = n_features

        self.embedding = nn.Linear(n_features * 2, d_model)
        self.position = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, n_layers)

        self.output = nn.Linear(d_model, n_features)

    def forward(self, x, mask):
        """
        x:    (B, K, L)
        mask: (B, K, L)  1=observed, 0=missing
        """

        B, K, L = x.shape

        x = x.permute(0, 2, 1)        # (B, L, K)
        mask = mask.permute(0, 2, 1)  # (B, L, K)

        # concat data + mask
        inp = torch.cat([x, mask], dim=-1)  # (B, L, 2K)
        h = self.embedding(inp)
        h = self.position(h)

        h = self.encoder(h)                  # (B, L, D)
        out = self.output(h)                 # (B, L, K)

        out = out.permute(0, 2, 1)            # (B, K, L)
        return out
