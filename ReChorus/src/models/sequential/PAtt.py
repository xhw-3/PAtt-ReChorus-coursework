"""PAtt core-mechanism adaptation to ReChorus.

Reference: Liu et al., KDD 2024, doi:10.1145/3637528.3671733.
Adapted from l-lyl/PAtt/modules.py (GPL-3.0); see references and LICENSE.
Uses squared-query Gram kernel and negative normalized 2x2 minors, as in
the author's active code path. See REPRODUCTION.md for explicit deviations.
"""
import math
import torch
from torch import nn
from models.BaseModel import SequentialModel


def pair_determinants(kernel, jitter=1e-5):
    """Exact det([[Lii+eps,Lij],[Lji,Ljj+eps]]), including repeated indices."""
    diagonal = kernel.diagonal(dim1=-2, dim2=-1) + jitter
    return (diagonal.unsqueeze(-1) * diagonal.unsqueeze(-2)
            - kernel * kernel.transpose(-1, -2)).clamp_min(0)


def probabilistic_logits(kernel, valid, jitter=1e-5):
    """Prefix-local normalization prevents future/padding leakage at each row."""
    b, t, _ = kernel.shape
    det = pair_determinants(kernel, jitter)
    pair_valid = valid.unsqueeze(-1) & valid.unsqueeze(-2)
    lower = torch.ones(t, t, dtype=torch.bool, device=kernel.device).tril(-1)
    # Sum all unique pairs inside each prefix; the last valid row uses the
    # conventional e_2(L) normalizer (with the same diagonal stabilization).
    increments = (det * (pair_valid & lower)).sum(-1)
    normalizer = increments.cumsum(-1).clamp_min(1e-12)
    return -(det / normalizer.unsqueeze(-1)
             + torch.diag_embed(kernel.diagonal(dim1=-2, dim2=-1)))


class PAttBlock(nn.Module):
    def __init__(self, dim, dropout, mode='patt'):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.dense = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim, eps=1e-12)
        self.ffn = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))
        self.norm2 = nn.LayerNorm(dim, eps=1e-12)
        self.drop = nn.Dropout(dropout)
        self.dim, self.mode = dim, mode

    def forward(self, x, valid):
        q = self.query(x)
        if self.mode == 'dot':
            scores = torch.bmm(q, q.transpose(1, 2))
        elif self.mode == 'uniform':
            scores = torch.zeros(x.shape[0], x.shape[1], x.shape[1], device=x.device)
        else:
            features = q.square()
            kernel = torch.bmm(features, features.transpose(1, 2))
            scores = probabilistic_logits(kernel, valid)
        t = x.shape[1]
        allowed = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()[None] & valid[:, None, :]
        # Padded query rows must have a defined softmax, then are zeroed.
        allowed = allowed | (~valid[:, :, None] & torch.eye(t, dtype=torch.bool, device=x.device)[None])
        weights = (scores / math.sqrt(self.dim)).masked_fill(~allowed, -1e9).softmax(-1)
        y = self.norm1(x + self.drop(self.dense(torch.bmm(weights, x))))
        y = self.norm2(y + self.drop(self.ffn(y)))
        return y * valid.unsqueeze(-1)


class PAtt(SequentialModel):
    reader, runner = 'SeqReader', 'BaseRunner'
    extra_log_args = ['emb_size', 'num_layers', 'attention_mode']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64)
        parser.add_argument('--num_layers', type=int, default=1)
        parser.add_argument('--attention_mode', choices=['patt', 'dot', 'uniform'], default='patt')
        return SequentialModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.i_embeddings = nn.Embedding(self.item_num, args.emb_size, padding_idx=0)
        self.p_embeddings = nn.Embedding(self.history_max, args.emb_size)
        self.input_norm = nn.LayerNorm(args.emb_size, eps=1e-12)
        self.input_drop = nn.Dropout(args.dropout)
        self.blocks = nn.ModuleList([PAttBlock(args.emb_size, args.dropout, args.attention_mode) for _ in range(args.num_layers)])
        self.apply(self.init_weights)
        with torch.no_grad():
            self.i_embeddings.weight[0].zero_()

    def forward(self, feed_dict):
        history, lengths = feed_dict['history_items'], feed_dict['lengths']
        valid = history > 0
        position = torch.arange(history.shape[1], device=history.device)
        x = self.input_drop(self.input_norm(self.i_embeddings(history) + self.p_embeddings(position)[None]))
        x = x * valid.unsqueeze(-1)
        for block in self.blocks:
            x = block(x, valid)
        state = x[torch.arange(len(lengths), device=x.device), lengths - 1]
        return {'prediction': (state[:, None] * self.i_embeddings(feed_dict['item_id'])).sum(-1)}
