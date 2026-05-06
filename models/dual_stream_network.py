"""
models/dual_stream_network.py - Integrated Dual-Stream Architecture (DKT-CLE).

Combines KSRS and CLES with cross-stream attention into a unified model.
Trained with multi-objective loss:
    L = lambda1 * L_knowledge + lambda2 * L_cognitive + lambda3 * L_reg

Reference: Section "Integrated neural network architecture" and Fig. 1.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from models.knowledge_tracker import KnowledgeStateTracker
from models.cognitive_load_estimator import CognitiveLoadEstimator
from models.cross_stream_attention import BidirectionalCrossStream


class DualStreamDKTCLE(nn.Module):
    """
    Dual-Stream Neural Network for Deep Knowledge Tracing
    and Cognitive Load Estimation.
    """

    def __init__(
        self,
        num_questions: int = 500,
        num_concepts: int = 100,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_transformer_heads: int = 8,
        num_transformer_layers: int = 4,
        gat_heads: int = 4,
        gat_hidden: int = 64,
        behavioral_dim: int = 32,
        performance_dim: int = 16,
        physiological_dim: int = 64,
        cnn_channels: list = None,
        num_cl_levels: int = 3,
        cross_attn_heads: int = 4,
        num_cross_stream_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Stream A: Knowledge State Representation
        self.ksrs = KnowledgeStateTracker(
            num_questions=num_questions,
            num_concepts=num_concepts,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_heads=num_transformer_heads,
            num_layers=num_transformer_layers,
            gat_heads=gat_heads,
            gat_hidden=gat_hidden,
            dropout=dropout,
        )

        # Stream B: Cognitive Load Estimation
        self.cles = CognitiveLoadEstimator(
            behavioral_dim=behavioral_dim,
            performance_dim=performance_dim,
            physiological_dim=physiological_dim,
            hidden_dim=hidden_dim,
            cnn_channels=cnn_channels or [32, 64, 128],
            num_cl_levels=num_cl_levels,
            dropout=dropout,
        )

        # Cross-stream exchange layers
        self.cross_stream_layers = nn.ModuleList([
            BidirectionalCrossStream(hidden_dim, cross_attn_heads)
            for _ in range(num_cross_stream_layers)
        ])

        # Final joint output projections
        self.joint_knowledge_proj = nn.Linear(hidden_dim, num_concepts)
        self.joint_cl_proj = nn.Linear(hidden_dim, num_cl_levels)

    def forward(
        self,
        question_ids: torch.Tensor,
        responses: torch.Tensor,
        behavioral: torch.Tensor,
        response_times: torch.Tensor,
        physiological: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        edge_index: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through both streams with cross-stream exchange.

        Returns dict with:
            knowledge_states, knowledge_preds, cl_hidden,
            cl_probs, cl_continuous, cl_attention, joint_k_preds, joint_cl_preds
        """
        # --- Initial pass through each stream (no cross-context yet) ---
        k_states, k_preds = self.ksrs(
            question_ids, responses, mask, edge_index, cl_context=None
        )

        cl_hidden, cl_probs, cl_continuous, cl_attn = self.cles(
            behavioral, response_times, physiological, mask, knowledge_context=None
        )

        # --- Cross-stream information exchange ---
        for cross_layer in self.cross_stream_layers:
            k_states, cl_hidden = cross_layer(k_states, cl_hidden, mask)

        # --- Second pass with cross-stream context ---
        k_states_final, k_preds_final = self.ksrs(
            question_ids, responses, mask, edge_index, cl_context=cl_hidden
        )

        cl_hidden_final, cl_probs_final, cl_cont_final, cl_attn_final = self.cles(
            behavioral, response_times, physiological, mask,
            knowledge_context=k_states,
        )

        # --- Joint output layer ---
        joint_k_preds = torch.sigmoid(self.joint_knowledge_proj(k_states_final))
        joint_cl_preds = F.softmax(self.joint_cl_proj(cl_hidden_final), dim=-1)

        return {
            "knowledge_states": k_states_final,
            "knowledge_preds": k_preds_final,
            "cl_hidden": cl_hidden_final,
            "cl_probs": cl_probs_final,
            "cl_continuous": cl_cont_final,
            "cl_attention": cl_attn_final,
            "joint_k_preds": joint_k_preds,
            "joint_cl_preds": joint_cl_preds,
        }


class DKTCLELoss(nn.Module):
    """
    Multi-objective loss function:
    L = lambda1 * L_knowledge + lambda2 * L_cognitive + lambda3 * L_reg
    """

    def __init__(
        self,
        lambda_knowledge: float = 1.0,
        lambda_cognitive: float = 0.5,
        lambda_regularization: float = 0.01,
    ):
        super().__init__()
        self.lambda_k = lambda_knowledge
        self.lambda_c = lambda_cognitive
        self.lambda_r = lambda_regularization

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        model: nn.Module,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            outputs: model output dict
            targets: dict with 'responses', 'cl_labels', 'question_ids', 'mask'
            model: for L2 regularization
        Returns:
            total_loss, loss_components dict
        """
        mask = targets["mask"]  # (batch, seq_len)

        # --- Knowledge prediction loss (binary cross-entropy) ---
        # Gather predictions for the actual questions asked
        k_preds = outputs["joint_k_preds"]  # (batch, seq_len, num_concepts)
        q_ids = targets["question_ids"]  # (batch, seq_len)

        # Shift: predict next step from current state
        # Use t to predict t+1
        k_preds_shifted = k_preds[:, :-1, :]
        q_ids_next = q_ids[:, 1:]
        responses_next = targets["responses"][:, 1:]
        mask_next = mask[:, :-1] * mask[:, 1:]

        batch_size, seq_len_m1, num_concepts = k_preds_shifted.shape
        q_idx = q_ids_next.clamp(0, num_concepts - 1)
        pred_for_q = k_preds_shifted.gather(
            2, q_idx.unsqueeze(-1)
        ).squeeze(-1)

        loss_k = F.binary_cross_entropy(
            pred_for_q * mask_next,
            responses_next * mask_next,
            reduction="sum",
        ) / mask_next.sum().clamp(min=1)

        # --- Cognitive load loss (cross-entropy for ordinal labels) ---
        cl_labels = targets.get("cl_labels")  # (batch, seq_len)
        if cl_labels is not None and (cl_labels >= 0).any():
            cl_preds = outputs["joint_cl_preds"]  # (batch, seq_len, num_levels)
            valid_cl = (cl_labels >= 0) & (mask > 0)
            if valid_cl.any():
                loss_c = F.cross_entropy(
                    cl_preds[valid_cl],
                    cl_labels[valid_cl],
                    reduction="mean",
                )
            else:
                loss_c = torch.tensor(0.0, device=mask.device)
        else:
            loss_c = torch.tensor(0.0, device=mask.device)

        # --- L2 Regularization ---
        loss_r = sum(p.pow(2).sum() for p in model.parameters())

        total = self.lambda_k * loss_k + self.lambda_c * loss_c + self.lambda_r * loss_r

        return total, {
            "loss_total": total.item(),
            "loss_knowledge": loss_k.item(),
            "loss_cognitive": loss_c.item(),
            "loss_reg": loss_r.item(),
        }
