"""Model classes used by the notebooks and by predict.py. Generated from the notebook cells: do not edit by hand."""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class CharCNN(nn.Module):
    """Character-level CNN: Embedding -> Conv1d (kernel 5) -> ReLU -> global max pooling -> dropout -> Linear."""

    def __init__(self, vocab_size, emb_dim=32, n_filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.conv = nn.Conv1d(emb_dim, n_filters, kernel_size=kernel, padding=kernel // 2)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(n_filters, 1)

    def forward(self, x, lengths=None):
        h = self.emb(x).transpose(1, 2)            # (batch, emb_dim, L): Conv1d wants channels first
        h = torch.relu(self.conv(h))               # (batch, n_filters, L): one feature map per filter
        h = h.max(dim=2).values                    # global max pooling over the positions
        return self.out(self.drop(h)).squeeze(1)   # one logit per URL


class LogRNN(nn.Module):
    """Embedding -> one LSTM or GRU layer (packed sequences) -> last hidden state -> Linear."""

    def __init__(self, n_events, emb_dim=16, hidden=64, cell="LSTM"):
        super().__init__()
        self.cell = cell.upper()
        self.emb = nn.Embedding(n_events, emb_dim, padding_idx=0)
        rnn_class = nn.LSTM if self.cell == "LSTM" else nn.GRU
        self.rnn = rnn_class(emb_dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        e = self.emb(x)                                        # (batch, L, emb_dim)
        packed = pack_padded_sequence(e, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)                                # the padding is skipped
        h_last = h[0][-1] if self.cell == "LSTM" else h[-1]    # LSTM returns (h_n, c_n); take h_n of the layer
        return self.out(h_last).squeeze(1)                     # one logit per block
