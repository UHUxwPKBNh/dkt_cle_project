"""
config.py - Hyperparameters and configuration for DKT-CLE system.
"""

import os
import yaml
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ModelConfig:
    """Model architecture hyperparameters."""
    # Embedding
    num_questions: int = 500
    num_concepts: int = 100
    embed_dim: int = 128

    # Knowledge State Tracking (KSRS)
    ksrs_hidden_dim: int = 256
    ksrs_num_layers: int = 2
    ksrs_dropout: float = 0.1
    num_transformer_heads: int = 8
    num_transformer_layers: int = 4

    # Graph Attention Network
    gat_heads: int = 4
    gat_hidden_dim: int = 64
    gat_dropout: float = 0.2

    # Cognitive Load Estimation (CLES)
    cles_hidden_dim: int = 256
    cles_num_layers: int = 2
    cles_dropout: float = 0.1
    behavioral_feature_dim: int = 32
    performance_feature_dim: int = 16
    physiological_feature_dim: int = 64
    cnn_channels: List[int] = field(default_factory=lambda: [32, 64, 128])
    cnn_kernel_size: int = 3

    # Cross-stream attention
    cross_attn_heads: int = 4

    # Cognitive load levels: 0=underload, 1=optimal, 2=overload
    num_cl_levels: int = 3


@dataclass
class TrainConfig:
    """Training hyperparameters."""
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    num_epochs: int = 100
    max_seq_len: int = 200
    patience: int = 10  # early stopping

    # Multi-objective loss weights
    lambda_knowledge: float = 1.0
    lambda_cognitive: float = 0.5
    lambda_regularization: float = 0.01

    # Device
    device: str = "cuda"

    # Paths
    data_dir: str = "data/"
    checkpoint_dir: str = "checkpoints/"
    log_dir: str = "logs/"


@dataclass
class PathOptConfig:
    """Learning path optimization hyperparameters."""
    # Dual-objective weights
    lambda_base: float = 0.6  # minimum knowledge acquisition priority
    beta_cognitive: float = 1.0  # cognitive load penalty scale
    discount_factor: float = 0.99

    # MCTS parameters
    mcts_simulations: int = 500
    mcts_exploration_coeff: float = 1.41
    mcts_max_depth: int = 50

    # Constraints
    cl_min: float = 0.2
    cl_max: float = 0.8
    cl_optimal: float = 0.5
    mastery_threshold: float = 0.8

    # Adaptation
    adaptation_rate: float = 0.01


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    path_opt: PathOptConfig = field(default_factory=PathOptConfig)

    def save(self, path: str):
        import dataclasses
        d = dataclasses.asdict(self)
        with open(path, "w") as f:
            yaml.dump(d, f, default_flow_style=False)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, "r") as f:
            d = yaml.safe_load(f)
        return cls(
            model=ModelConfig(**d["model"]),
            train=TrainConfig(**d["train"]),
            path_opt=PathOptConfig(**d["path_opt"]),
        )


def get_default_config() -> Config:
    return Config()
