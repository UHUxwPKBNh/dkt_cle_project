"""
models/cognitive_load_estimator.py - Cognitive Load Estimation Stream (CLES).

Architecture:
  Behavioral CNN -> GRU with Attention -> Ordinal Regression
  With knowledge state context integration.

Reference: Section "Cognitive load dynamic estimation module" of the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class BehavioralCNN(nn.Module):
    """
    Hierarchical CNN for extracting behavioral features.
    f_b = CNN(X_b; Theta_b)
    """

    def __init__(
        self,
        input_dim: int = 32,
        channels: list = None,
        kernel_size: int = 3,
    ):
        super().__init__()
        if channels is None:
            channels = [32, 64, 128]

        layers = []
        in_ch = input_dim
        for out_ch in channels:
            layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
            ])
            in_ch = out_ch
        self.cnn = nn.Sequential(*layers)
        self.output_dim = channels[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_dim) behavioral features
        Returns:
            (batch, seq_len, output_dim) extracted features
        """
        # Conv1d expects (batch, channels, seq_len)
        out = self.cnn(x.transpose(1, 2))
        return out.transpose(1, 2)


class PerformanceEncoder(nn.Module):
    """Encode performance metrics (response_time, error_rate, etc.)."""

    def __init__(self, input_dim: int = 16, output_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(inplace=True),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class PhysiologicalEncoder(nn.Module):
    """Encode physiological signals (EEG bands, heart rate, etc.)."""

    def __init__(self, input_dim: int = 64, output_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class TemporalAttentionGRU(nn.Module):
    """
    GRU with attention mechanism for temporal cognitive load patterns.

    h_t = GRU(f_t, h_{t-1})
    alpha_t = softmax(w_a^T tanh(W_h h_t + b_h))
    c = sum(alpha_t * h_t)
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden_dim, batch_first=True, bidirectional=False
        )
        self.attn_w = nn.Linear(hidden_dim, hidden_dim)
        self.attn_v = nn.Linear(hidden_dim, 1, bias=False)
        self.hidden_dim = hidden_dim

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, input_dim)
            mask: (batch, seq_len)
        Returns:
            hidden_states: (batch, seq_len, hidden_dim)
            attention_weights: (batch, seq_len)
        """
        h, _ = self.gru(x)  # (batch, seq_len, hidden_dim)

        # Attention scores
        scores = self.attn_v(torch.tanh(self.attn_w(h))).squeeze(-1)  # (batch, seq_len)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)

        return h, attn_weights


class OrdinalCLClassifier(nn.Module):
    """
    Ordinal regression for cognitive load classification.
    P(y > j | c) = sigma(w_j^T c + b_j)

    Levels: 0=underload, 1=optimal, 2=overload
    """

    def __init__(self, input_dim: int, num_levels: int = 3):
        super().__init__()
        self.num_thresholds = num_levels - 1
        self.thresholds = nn.ModuleList([
            nn.Linear(input_dim, 1) for _ in range(self.num_thresholds)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            cl_probs: (batch, seq_len, num_levels) class probabilities
            cumulative_probs: (batch, seq_len, num_thresholds)
        """
        cum_probs = []
        for threshold in self.thresholds:
            p = torch.sigmoid(threshold(x).squeeze(-1))
            cum_probs.append(p)

        cumulative = torch.stack(cum_probs, dim=-1)  # (batch, seq_len, num_thresholds)

        # Convert cumulative to class probabilities
        probs = []
        probs.append(1.0 - cumulative[..., 0])  # P(y=0)
        for j in range(1, self.num_thresholds):
            probs.append(cumulative[..., j - 1] - cumulative[..., j])
        probs.append(cumulative[..., -1])  # P(y=max_level)

        cl_probs = torch.stack(probs, dim=-1)
        cl_probs = cl_probs.clamp(min=1e-7)  # numerical stability

        return cl_probs, cumulative


class CognitiveLoadEstimator(nn.Module):
    """
    Full Cognitive Load Estimation Stream (CLES).

    Multimodal fusion: behavioral CNN + performance encoder + physiological encoder
    -> concatenation -> Transformer/GRU with attention -> ordinal classification
    """

    def __init__(
        self,
        behavioral_dim: int = 32,
        performance_dim: int = 16,
        physiological_dim: int = 64,
        hidden_dim: int = 256,
        cnn_channels: list = None,
        num_cl_levels: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Modality-specific encoders
        self.behavioral_cnn = BehavioralCNN(
            input_dim=behavioral_dim, channels=cnn_channels
        )
        self.performance_enc = PerformanceEncoder(
            input_dim=performance_dim, output_dim=64
        )
        self.physiological_enc = PhysiologicalEncoder(
            input_dim=physiological_dim, output_dim=64
        )

        # Fusion layer
        fused_dim = self.behavioral_cnn.output_dim + 64 + 64
        self.fusion_proj = nn.Linear(fused_dim, hidden_dim)
        self.fusion_norm = nn.LayerNorm(hidden_dim)

        # Knowledge context integration
        self.knowledge_gate = nn.Linear(hidden_dim * 2, hidden_dim)

        # Temporal modeling
        self.temporal_gru = TemporalAttentionGRU(hidden_dim, hidden_dim)

        # Ordinal classification
        self.classifier = OrdinalCLClassifier(hidden_dim, num_cl_levels)

        # Continuous CL estimation (regression head)
        self.cl_regressor = nn.Linear(hidden_dim, 1)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        behavioral: torch.Tensor,
        response_times: torch.Tensor,
        physiological: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        knowledge_context: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            behavioral: (batch, seq_len, behavioral_dim)
            response_times: (batch, seq_len) -> expanded to performance features
            physiological: (batch, seq_len, physiological_dim)
            mask: (batch, seq_len)
            knowledge_context: (batch, seq_len, hidden_dim) from KSRS
        Returns:
            cl_hidden: (batch, seq_len, hidden_dim) CL hidden states
            cl_probs: (batch, seq_len, num_levels) class probabilities
            cl_continuous: (batch, seq_len) continuous CL estimate [0,1]
            attention_weights: (batch, seq_len)
        """
        # Encode each modality
        beh_feat = self.behavioral_cnn(behavioral)

        # Expand response_times to simple performance features
        perf_input = response_times.unsqueeze(-1).expand(
            -1, -1, 16
        )  # simplified; in practice use richer features
        perf_feat = self.performance_enc(perf_input)

        phys_feat = self.physiological_enc(physiological)

        # Fuse modalities: z_t = concat(modality_features)
        fused = torch.cat([beh_feat, perf_feat, phys_feat], dim=-1)
        fused = self.fusion_norm(F.relu(self.fusion_proj(fused)))
        fused = self.dropout(fused)

        # Integrate knowledge context if available
        if knowledge_context is not None:
            gate_input = torch.cat([fused, knowledge_context], dim=-1)
            gate = torch.sigmoid(self.knowledge_gate(gate_input))
            fused = gate * fused + (1 - gate) * knowledge_context

        # Temporal modeling
        h, attn_weights = self.temporal_gru(fused, mask)

        # Classification and regression
        cl_probs, cum_probs = self.classifier(h)
        cl_continuous = torch.sigmoid(self.cl_regressor(h)).squeeze(-1)

        return h, cl_probs, cl_continuous, attn_weights
