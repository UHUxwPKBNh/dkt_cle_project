"""
main.py - Entry point for training and evaluating the DKT-CLE system.

Usage:
    python main.py --mode train --config config.yaml
    python main.py --mode evaluate --checkpoint checkpoints/best_model.pt
    python main.py --mode generate_path --checkpoint checkpoints/best_model.pt
"""

import argparse
import torch
import numpy as np
import os

from config import get_default_config, Config
from data.data_loader import create_dataloaders, build_knowledge_graph
from models.dual_stream_network import DualStreamDKTCLE
from training.trainer import Trainer
from optimization.path_optimizer import (
    LearningPathOptimizer,
    LearnerState,
    LearningActivity,
    PrerequisiteGraph,
)


def build_model(cfg) -> DualStreamDKTCLE:
    m = cfg.model
    return DualStreamDKTCLE(
        num_questions=m.num_questions,
        num_concepts=m.num_concepts,
        embed_dim=m.embed_dim,
        hidden_dim=m.ksrs_hidden_dim,
        num_transformer_heads=m.num_transformer_heads,
        num_transformer_layers=m.num_transformer_layers,
        gat_heads=m.gat_heads,
        gat_hidden=m.gat_hidden_dim,
        behavioral_dim=m.behavioral_feature_dim,
        performance_dim=m.performance_feature_dim,
        physiological_dim=m.physiological_feature_dim,
        cnn_channels=m.cnn_channels,
        num_cl_levels=m.num_cl_levels,
        cross_attn_heads=m.cross_attn_heads,
        dropout=m.ksrs_dropout,
    )


def train(cfg: Config):
    """Full training pipeline."""
    # Load data
    train_loader, val_loader, test_loader = create_dataloaders(
        interaction_file=os.path.join(cfg.train.data_dir, "interactions.csv"),
        behavioral_file=os.path.join(cfg.train.data_dir, "behavioral.csv"),
        physiological_file=os.path.join(cfg.train.data_dir, "physiological.csv"),
        max_seq_len=cfg.train.max_seq_len,
        num_questions=cfg.model.num_questions,
        batch_size=cfg.train.batch_size,
    )

    # Build knowledge graph
    edge_index = None
    kg_file = os.path.join(cfg.train.data_dir, "knowledge_graph.csv")
    if os.path.exists(kg_file):
        edge_index, _ = build_knowledge_graph(kg_file)

    # Build model
    model = build_model(cfg)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        learning_rate=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
        lambda_knowledge=cfg.train.lambda_knowledge,
        lambda_cognitive=cfg.train.lambda_cognitive,
        lambda_regularization=cfg.train.lambda_regularization,
        patience=cfg.train.patience,
        checkpoint_dir=cfg.train.checkpoint_dir,
        log_dir=cfg.train.log_dir,
        device=cfg.train.device,
        edge_index=edge_index,
    )

    test_metrics = trainer.train(cfg.train.num_epochs)
    if test_metrics:
        print("\n=== Final Test Results ===")
        for k, v in test_metrics.items():
            print(f"  {k}: {v:.4f}")


def generate_path_demo(cfg: Config, checkpoint: str):
    """Demonstrate learning path generation."""
    model = build_model(cfg)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()

    num_concepts = cfg.model.num_concepts

    # Create demo activities
    activities = [
        LearningActivity(
            activity_id=i,
            concept_id=i % num_concepts,
            difficulty=np.random.uniform(0.2, 0.9),
            estimated_duration=np.random.uniform(5, 30),
        )
        for i in range(num_concepts * 3)
    ]

    # Simple linear prerequisite chain (demo)
    prereqs = [(i, i + 1) for i in range(num_concepts - 1)]
    prereq_graph = PrerequisiteGraph(num_concepts, prereqs)

    concept_importance = np.ones(num_concepts)

    optimizer = LearningPathOptimizer(
        activities=activities,
        prerequisite_graph=prereq_graph,
        concept_importance=concept_importance,
        model=model,
        cl_optimal=cfg.path_opt.cl_optimal,
        cl_min=cfg.path_opt.cl_min,
        cl_max=cfg.path_opt.cl_max,
        lambda_base=cfg.path_opt.lambda_base,
        beta_cognitive=cfg.path_opt.beta_cognitive,
        mastery_threshold=cfg.path_opt.mastery_threshold,
        mcts_simulations=cfg.path_opt.mcts_simulations,
        exploration_coeff=cfg.path_opt.mcts_exploration_coeff,
        max_depth=cfg.path_opt.mcts_max_depth,
    )

    initial_state = LearnerState(
        knowledge=np.zeros(num_concepts),
        cognitive_load=0.3,
    )

    print("Generating personalized learning path...")
    path = optimizer.generate_path(initial_state, max_steps=30)
    print(f"Generated path ({len(path)} activities):")
    for i, aid in enumerate(path):
        a = activities[aid]
        print(f"  Step {i + 1}: Activity {aid} "
              f"(Concept {a.concept_id}, Difficulty {a.difficulty:.2f})")


def main():
    parser = argparse.ArgumentParser(description="DKT-CLE System")
    parser.add_argument(
        "--mode", choices=["train", "evaluate", "generate_path"],
        default="train",
    )
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    if args.config and os.path.exists(args.config):
        cfg = Config.load(args.config)
    else:
        cfg = get_default_config()

    if args.mode == "train":
        train(cfg)
    elif args.mode == "generate_path":
        if not args.checkpoint:
            print("Please provide --checkpoint for path generation")
            return
        generate_path_demo(cfg, args.checkpoint)


if __name__ == "__main__":
    main()
