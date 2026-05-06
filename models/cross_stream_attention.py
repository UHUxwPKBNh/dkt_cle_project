"""
models/cross_stream_attention.py - Cross-stream information exchange mechanisms.

Implements gated attention for bidirectional information flow between
the Knowledge State and Cognitive Load streams.

Reference: Equations for c^{CL}_t and cross-stream context vectors in the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class CrossStreamAttention(nn.Module):
    """
    Gated attention mechanism for cross-stream information exchange.

    c^{CL}_t = sum_i alpha^t_i * h^{CL}_t[i]
    alpha^t_i = softmax(g^t_i * s(h^K_t, h^{CL}_t[i]))

    where s(.,.) is a scaled dot-product similarity and g^t_i is a learned gate.
    """

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0

        self.query_proj = nn.Linear(dim, dim)
        self.key_proj = nn.Linear(dim, dim)
        self.value_proj = nn.Linear(dim, dim)

        # Gating parameter g^t_i
        self.gate_proj = nn.Linear(dim * 2, dim)

        self.output_proj = nn.Linear(dim, dim)
        self.layer_norm = nn.LayerNorm(dim)

    def forward(
        self,
        query_stream: torch.Tensor,
        source_stream: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Compute cross-stream context vector.

        Args:
            query_stream: (batch, seq_len, dim) - the stream receiving context
            source_stream: (batch, seq_len, dim) - the stream providing context
            mask: (batch, seq_len) padding mask
        Returns:
            context: (batch, seq_len, dim) - cross-stream context vector
        """
        batch, seq_len, _ = query_stream.shape

        # Multi-head projections
        Q = self.query_proj(query_stream).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key_proj(source_stream).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value_proj(source_stream).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product similarity: s(h^K, h^{CL})
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)

        # Gating: g^t_i controls information flow
        gate_input = torch.cat([
            query_stream.unsqueeze(2).expand(-1, -1, seq_len, -1),
            source_stream.unsqueeze(1).expand(-1, seq_len, -1, -1),
        ], dim=-1)
        gates = torch.sigmoid(self.gate_proj(gate_input))  # (batch, seq_len, seq_len, dim)
        gates_scalar = gates.mean(dim=-1)  # (batch, seq_len, seq_len)
        gates_scalar = gates_scalar.unsqueeze(1).expand(-1, self.num_heads, -1, -1)

        # Apply gating to attention scores
        scores = scores * gates_scalar

        if mask is not None:
            mask_2d = mask.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, seq_len)
            scores = scores.masked_fill(mask_2d == 0, -1e9)

        attn = F.softmax(scores, dim=-1)

        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(batch, seq_len, self.dim)
        context = self.output_proj(context)

        # Residual connection with layer norm
        return self.layer_norm(query_stream + context)


class BidirectionalCrossStream(nn.Module):
    """
    Bidirectional cross-stream exchange: both streams inform each other.
    """

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.k_to_cl = CrossStreamAttention(dim, num_heads)  # knowledge -> CL context
        self.cl_to_k = CrossStreamAttention(dim, num_heads)  # CL -> knowledge context

    def forward(
        self,
        knowledge_states: torch.Tensor,
        cl_states: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            k_with_cl_context: knowledge states enriched with CL context
            cl_with_k_context: CL states enriched with knowledge context
        """
        k_with_cl = self.cl_to_k(knowledge_states, cl_states, mask)
        cl_with_k = self.k_to_cl(cl_states, knowledge_states, mask)
        return k_with_cl, cl_with_k
