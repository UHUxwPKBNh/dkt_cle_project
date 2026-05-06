"""
data/data_loader.py - Data loading and preprocessing for DKT-CLE system.

Handles three data modalities:
  1. Learning interaction sequences (question_id, correctness)
  2. Behavioral features (response_time, mouse_events, keystrokes, etc.)
  3. Physiological signals (EEG, heart_rate) when available
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple


class LearningInteractionDataset(Dataset):
    """
    Dataset for learning interaction sequences with optional
    behavioral and physiological data.

    Each sample contains:
      - question_ids: (seq_len,) int tensor
      - responses: (seq_len,) binary tensor (0/1)
      - behavioral_features: (seq_len, behavioral_dim) float tensor
      - performance_features: (seq_len, performance_dim) float tensor
      - physiological_features: (seq_len, physio_dim) float tensor or None
      - cognitive_load_labels: (seq_len,) int tensor (0,1,2) or None
      - mask: (seq_len,) binary tensor indicating valid positions
    """

    def __init__(
        self,
        interaction_file: str,
        behavioral_file: Optional[str] = None,
        physiological_file: Optional[str] = None,
        max_seq_len: int = 200,
        num_questions: int = 500,
    ):
        self.max_seq_len = max_seq_len
        self.num_questions = num_questions
        self.interactions = self._load_interactions(interaction_file)
        self.behavioral = (
            self._load_features(behavioral_file) if behavioral_file else None
        )
        self.physiological = (
            self._load_features(physiological_file) if physiological_file else None
        )

    def _load_interactions(self, filepath: str) -> List[Dict]:
        """
        Expected CSV columns:
          student_id, question_id, correct, timestamp,
          response_time, [cognitive_load_label]
        """
        df = pd.read_csv(filepath)
        students = []
        for sid, group in df.groupby("student_id"):
            group = group.sort_values("timestamp")
            record = {
                "student_id": sid,
                "question_ids": group["question_id"].values,
                "responses": group["correct"].values.astype(np.float32),
                "response_times": group["response_time"].values.astype(np.float32),
            }
            if "cognitive_load_label" in group.columns:
                record["cl_labels"] = group["cognitive_load_label"].values
            else:
                record["cl_labels"] = None
            students.append(record)
        return students

    def _load_features(self, filepath: str) -> Dict:
        """Load auxiliary feature files (behavioral or physiological)."""
        df = pd.read_csv(filepath)
        features = {}
        for sid, group in df.groupby("student_id"):
            group = group.sort_values("timestamp")
            feat_cols = [c for c in group.columns if c not in
                         ("student_id", "timestamp")]
            features[sid] = group[feat_cols].values.astype(np.float32)
        return features

    def _pad_or_truncate(self, arr: np.ndarray, pad_value=0) -> np.ndarray:
        """Pad or truncate sequence to max_seq_len."""
        if len(arr.shape) == 1:
            result = np.full(self.max_seq_len, pad_value, dtype=arr.dtype)
            length = min(len(arr), self.max_seq_len)
            result[:length] = arr[:length]
        else:
            result = np.full(
                (self.max_seq_len, arr.shape[1]), pad_value, dtype=arr.dtype
            )
            length = min(arr.shape[0], self.max_seq_len)
            result[:length] = arr[:length]
        return result

    def __len__(self):
        return len(self.interactions)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        record = self.interactions[idx]
        seq_len = min(len(record["question_ids"]), self.max_seq_len)

        # Mask: 1 for valid positions, 0 for padding
        mask = np.zeros(self.max_seq_len, dtype=np.float32)
        mask[:seq_len] = 1.0

        sample = {
            "question_ids": torch.tensor(
                self._pad_or_truncate(record["question_ids"]), dtype=torch.long
            ),
            "responses": torch.tensor(
                self._pad_or_truncate(record["responses"]), dtype=torch.float32
            ),
            "response_times": torch.tensor(
                self._pad_or_truncate(record["response_times"]), dtype=torch.float32
            ),
            "mask": torch.tensor(mask, dtype=torch.float32),
        }

        # Cognitive load labels
        if record["cl_labels"] is not None:
            sample["cl_labels"] = torch.tensor(
                self._pad_or_truncate(record["cl_labels"], pad_value=-1),
                dtype=torch.long,
            )
        else:
            sample["cl_labels"] = torch.full(
                (self.max_seq_len,), -1, dtype=torch.long
            )

        # Behavioral features
        sid = record["student_id"]
        if self.behavioral and sid in self.behavioral:
            bf = self.behavioral[sid]
            sample["behavioral"] = torch.tensor(
                self._pad_or_truncate(bf), dtype=torch.float32
            )
        else:
            sample["behavioral"] = torch.zeros(
                self.max_seq_len, 32, dtype=torch.float32
            )

        # Physiological features
        if self.physiological and sid in self.physiological:
            pf = self.physiological[sid]
            sample["physiological"] = torch.tensor(
                self._pad_or_truncate(pf), dtype=torch.float32
            )
        else:
            sample["physiological"] = torch.zeros(
                self.max_seq_len, 64, dtype=torch.float32
            )

        return sample


def build_knowledge_graph(concept_file: str) -> Tuple[torch.Tensor, int]:
    """
    Build adjacency (edge_index) from a concept prerequisite CSV.
    Expected columns: source_concept, target_concept
    Returns COO edge_index tensor and number of concepts.
    """
    df = pd.read_csv(concept_file)
    num_concepts = max(df["source_concept"].max(), df["target_concept"].max()) + 1
    edges = df[["source_concept", "target_concept"]].values.T
    edge_index = torch.tensor(edges, dtype=torch.long)
    return edge_index, num_concepts


def create_dataloaders(
    interaction_file: str,
    behavioral_file: Optional[str] = None,
    physiological_file: Optional[str] = None,
    max_seq_len: int = 200,
    num_questions: int = 500,
    batch_size: int = 64,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test DataLoaders with stratified splitting."""

    dataset = LearningInteractionDataset(
        interaction_file=interaction_file,
        behavioral_file=behavioral_file,
        physiological_file=physiological_file,
        max_seq_len=max_seq_len,
        num_questions=num_questions,
    )

    n = len(dataset)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val

    train_set, val_set, test_set = torch.utils.data.random_split(
        dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
