"""
evaluation/metrics.py - Evaluation metrics for the DKT-CLE system.

Metrics:
  - AUC-ROC for knowledge prediction
  - RMSE for knowledge prediction
  - Accuracy, Recall, F1 for knowledge prediction
  - Correlation for cognitive load estimation
  - Path quality composite metric
  - Learning efficiency metric
"""

import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    recall_score,
    f1_score,
    mean_squared_error,
)
from typing import Dict, Optional


def compute_all_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute knowledge tracing metrics.

    Args:
        predictions: (N, seq_len) predicted probabilities
        targets: (N, seq_len) ground truth binary labels
    """
    # Flatten and filter out padding (where both are 0)
    preds_flat = predictions.view(-1).numpy()
    targets_flat = targets.view(-1).numpy()

    # Filter valid entries (non-zero mask already applied)
    valid = (preds_flat > 0) | (targets_flat > 0)
    if valid.sum() < 10:
        return {"auc": 0.5, "rmse": 1.0, "accuracy": 0.0, "recall": 0.0, "f1": 0.0}

    p = preds_flat[valid]
    t = targets_flat[valid]

    metrics = {}

    # AUC
    try:
        metrics["auc"] = float(roc_auc_score(t, p))
    except ValueError:
        metrics["auc"] = 0.5

    # RMSE
    metrics["rmse"] = float(np.sqrt(mean_squared_error(t, p)))

    # Binary metrics
    p_binary = (p >= threshold).astype(int)
    t_binary = t.astype(int)
    metrics["accuracy"] = float(accuracy_score(t_binary, p_binary))
    metrics["recall"] = float(recall_score(t_binary, p_binary, zero_division=0))
    metrics["f1"] = float(f1_score(t_binary, p_binary, zero_division=0))

    return metrics


def cognitive_load_correlation(
    estimated: np.ndarray,
    ground_truth: np.ndarray,
) -> float:
    """Pearson correlation between estimated and true cognitive load."""
    if len(estimated) < 2:
        return 0.0
    return float(np.corrcoef(estimated, ground_truth)[0, 1])


def path_quality_score(
    path: list,
    prerequisite_satisfaction: float,
    diversity_index: float,
    smoothness_factor: float,
    alpha: float = 0.4,
    beta: float = 0.3,
    gamma: float = 0.3,
) -> float:
    """
    Composite path quality metric.
    PathQuality = alpha * PrereqScore + beta * DiversityIndex + gamma * SmoothnessFactor
    """
    return alpha * prerequisite_satisfaction + beta * diversity_index + gamma * smoothness_factor


def learning_efficiency(
    knowledge_gain: float,
    time_spent: float,
    avg_cognitive_load: float,
) -> float:
    """
    Learning efficiency metric.
    LearningEfficiency = Delta_Knowledge / (Delta_Time * AverageCognitiveLoad)
    """
    denominator = time_spent * max(avg_cognitive_load, 0.01)
    return knowledge_gain / max(denominator, 1e-6)


def prerequisite_satisfaction_score(
    path: list,
    prerequisites: Dict,
) -> float:
    """Check what fraction of prerequisite constraints are satisfied."""
    if not prerequisites:
        return 1.0

    visited = set()
    violations = 0
    total_checks = 0

    for concept in path:
        if concept in prerequisites:
            for prereq in prerequisites[concept]:
                total_checks += 1
                if prereq not in visited:
                    violations += 1
        visited.add(concept)

    if total_checks == 0:
        return 1.0
    return 1.0 - (violations / total_checks)


def diversity_index(path: list, num_concepts: int) -> float:
    """Measure how diverse the learning path is across concepts."""
    unique = len(set(path))
    return unique / max(num_concepts, 1)


def smoothness_factor(path_difficulties: list) -> float:
    """Measure how smooth the difficulty progression is."""
    if len(path_difficulties) < 2:
        return 1.0
    diffs = [
        abs(path_difficulties[i + 1] - path_difficulties[i])
        for i in range(len(path_difficulties) - 1)
    ]
    avg_jump = np.mean(diffs)
    return max(0, 1.0 - avg_jump)


# Alias for import convenience
from typing import Dict
