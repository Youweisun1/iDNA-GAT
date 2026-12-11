import math

import torch
from torch import nn
from torch.nn import functional as F


class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k):
        super().__init__()
        self.d_k = d_k

    def forward(self, query, key, value):
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.d_k)
        weights = F.softmax(scores, dim=-1)
        return torch.matmul(weights, value), weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, d_dim):
        super().__init__()
        self.d_q = d_dim
        self.d_k = d_dim
        self.d_v = d_dim
        self.n_heads = n_heads
        self.d_model = d_model
        self.W_Q = nn.Linear(d_model, d_dim * n_heads)
        self.W_K = nn.Linear(d_model, d_dim * n_heads)
        self.W_V = nn.Linear(d_model, d_dim * n_heads)
        self.dense_l = nn.Linear(n_heads * d_dim, d_model)
        self.layernorm = nn.LayerNorm(d_model)

    def forward(self, query, key, value):
        batch_size = query.size(0)
        q = self.W_Q(query).view(
            batch_size, -1, self.n_heads, self.d_q).transpose(1, 2)
        k = self.W_K(key).view(
            batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_V(value).view(
            batch_size, -1, self.n_heads, self.d_v).transpose(1, 2)
        context, weights = ScaledDotProductAttention(self.d_k)(q, k, v)
        context = context.transpose(1, 2).contiguous().view(
            batch_size, -1, self.n_heads * self.d_v)
        return self.dense_l(context), weights


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_dim):
        super().__init__()
        self.enc_self_attn = MultiHeadAttention(d_model, n_heads, d_dim)

    def forward(self, inputs):
        return self.enc_self_attn(inputs, inputs, inputs)


class Transformer(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_dim):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_dim) for _ in range(n_layers)
        ])

    def forward(self, inputs):
        output = inputs
        self.attn_list = []
        for layer in self.layers:
            output, weights = layer(output)
            self.attn_list.append(weights)
        self.outt = output
        return output + inputs
