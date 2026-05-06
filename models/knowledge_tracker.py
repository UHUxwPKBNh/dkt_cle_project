"""
models/knowledge_tracker.py - Knowledge State Representation Stream (KSRS).

Architecture:
  Input Embedding -> Bidirectional Transformer Encoder -> Graph Attention Network
  With cognitive load context gating for knowledge state updates.

Reference: Section "Knowledge state tracking module" of the paper.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from typing import Optional, Tuple


class InteractionEmbedding(nn.Module):
    """
    Embed (question_id, response) pairs into continuous vectors.
    x_t = E_q[q_t] ⊕ E_r[r_t]   (Eq. in paper)
    """

    def __init__(self, num_questions: int, embed_dim: int):
        super().__init__()
        self.question_embed = nn.Embedding(num_questions + 1, embed_dim, padding_idx=0)
        self.response_embed = nn.Embedding(2, embed_dim)  # 0=wrong, 1=correct
        self.output_dim = embed_dim * 2

    def forward(
        self, question_ids: torch.Tensor, responses: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            question_ids: (batch, seq_len) long
            responses: (batch, seq_len) float, binarized to long internally
        Returns:
            (batch, seq_len, embed_dim*2)
        """
        q_emb = self.question_embed(question_ids)
        r_emb = self.response_embed(responses.long())
        return torch.cat([q_emb, r_emb], dim=-1)


class CausalTransformerEncoder(nn.Module):
    """
    Bidirectional Transformer encoder with causal masking option.
    H = TransformerEncoder(X, M_att)
    """

    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        causal: bool = True,
    ):
        super().__init__()
        self.causal = causal
        self.d_model = d_model
        self.pos_encoding = PositionalEncoding(d_model, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
            mask: (batch, seq_len) padding mask, 1=valid, 0=pad
        Returns:
            (batch, seq_len, d_model)
        """
        seq_len = x.size(1)
        x = self.pos_encoding(x)

        # Causal attention mask
        if self.causal:
            attn_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=x.device), diagonal=1
            ).bool()
        else:
            attn_mask = None

        # Key padding mask: True means ignore
        key_padding_mask = None
        if mask is not None:
            key_padding_mask = (mask == 0)

        out = self.transformer(
            x, mask=attn_mask, src_key_padding_mask=key_padding_mask
        )
        return out


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 1000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class KnowledgeGraphAttention(nn.Module):
    """
    Graph Attention Network over the knowledge concept graph.

    alpha_ij = softmax(LeakyReLU(a^T [W h_i || W h_j]))
    h_i' = sigma(sum_{j in N_i} alpha_ij W h_j)
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.gat1 = GATConv(
            in_channels, hidden_channels, heads=heads, dropout=dropout, concat=True
        )
        self.gat2 = GATConv(
            hidden_channels * heads, in_channels, heads=1, dropout=dropout, concat=False
        )

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: (num_concepts, feature_dim) node features
            edge_index: (2, num_edges) COO format
        Returns:
            (num_concepts, feature_dim) updated concept representations
        """
        h = F.elu(self.gat1(x, edge_index))
        h = self.gat2(h, edge_index)
        return h


class CognitiveLoadGate(nn.Module):
    """
    Gating mechanism that modulates knowledge state updates
    based on estimated cognitive load.

    g_t = sigma(W_g [h_t || c_t] + b_g)
    h_new_t = g_t * h_t + (1 - g_t) * h_tilde_t
    """

    def __init__(self, hidden_dim: int, context_dim: int):
        super().__init__()
        self.gate = nn.Linear(hidden_dim + context_dim, hidden_dim)
        self.candidate = nn.Linear(hidden_dim + context_dim, hidden_dim)

    def forward(
        self, h: torch.Tensor, cl_context: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            h: (batch, seq_len, hidden_dim) knowledge states
            cl_context: (batch, seq_len, context_dim) cognitive load context
        Returns:
            (batch, seq_len, hidden_dim) gated knowledge states
        """
        combined = torch.cat([h, cl_context], dim=-1)
        g = torch.sigmoid(self.gate(combined))
        h_tilde = torch.tanh(self.candidate(combined))
        return g * h + (1 - g) * h_tilde


class KnowledgeStateTracker(nn.Module):
    """
    Full Knowledge State Representation Stream (KSRS).

    Pipeline: Embedding -> Projection -> Transformer -> GAT-enhanced -> Gated output
    """

    def __init__(
        self,
        num_questions: int,
        num_concepts: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        gat_heads: int = 4,
        gat_hidden: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_concepts = num_concepts
        self.hidden_dim = hidden_dim

        # Embedding
        self.embedding = InteractionEmbedding(num_questions, embed_dim)

        # Project to hidden_dim
        self.input_proj = nn.Linear(self.embedding.output_dim, hidden_dim)

        # Transformer encoder
        self.transformer = CausalTransformerEncoder(
            d_model=hidden_dim,
            nhead=num_heads,
            num_layers=num_layers,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            causal=True,
        )

        # GAT for concept relationships
        self.gat = KnowledgeGraphAttention(
            in_channels=hidden_dim,
            hidden_channels=gat_hidden,
            heads=gat_heads,
            dropout=dropout,
        )

        # Concept projection: map sequence hidden to concept space
        self.concept_proj = nn.Linear(hidden_dim, num_concepts)

        # Cognitive load gate
        self.cl_gate = CognitiveLoadGate(hidden_dim, hidden_dim)

        # Prediction head: per-concept mastery probability
        # y_{t+1,j} = sigma(w_j^T h_t + b_j)
        self.prediction_head = nn.Linear(hidden_dim, num_concepts)

    def forward(
        self,
        question_ids: torch.Tensor,
        responses: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        edge_index: Optional[torch.Tensor] = None,
        cl_context: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            question_ids: (batch, seq_len)
            responses: (batch, seq_len)
            mask: (batch, seq_len)
            edge_index: (2, num_edges) knowledge graph edges
            cl_context: (batch, seq_len, hidden_dim) from cognitive load stream
        Returns:
            knowledge_states: (batch, seq_len, hidden_dim)
            predictions: (batch, seq_len, num_concepts) mastery probabilities
        """
        # Embed interactions
        x = self.embedding(question_ids, responses)
        x = self.input_proj(x)

        # Transformer encoding
        h = self.transformer(x, mask)

        # Apply GAT if knowledge graph is available
        if edge_index is not None:
            # Use mean hidden state as concept node features
            concept_features = self.concept_proj(h.mean(dim=1))  # (batch, num_concepts)
            # For each sample, run GAT
            batch_size = h.size(0)
            gat_out_list = []
            for b in range(batch_size):
                node_feat = concept_features[b].unsqueeze(-1).expand(
                    -1, self.hidden_dim
                )
                gat_node = self.gat(node_feat, edge_index)
                gat_out_list.append(gat_node.mean(dim=0))
            gat_context = torch.stack(gat_out_list, dim=0)  # (batch, hidden_dim)
            h = h + gat_context.unsqueeze(1)

        # Apply cognitive load gating
        if cl_context is not None:
            h = self.cl_gate(h, cl_context)

        # Predict per-concept mastery probabilities
        predictions = torch.sigmoid(self.prediction_head(h))

        return h, predictions
