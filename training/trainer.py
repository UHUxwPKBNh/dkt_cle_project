"""
training/trainer.py - Training pipeline for the DKT-CLE dual-stream model.
"""

import os
import time
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Optional
from tqdm import tqdm

from models.dual_stream_network import DualStreamDKTCLE, DKTCLELoss
from evaluation.metrics import compute_all_metrics


class Trainer:
    """Training loop with early stopping and checkpointing."""

    def __init__(
        self,
        model: DualStreamDKTCLE,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: Optional[DataLoader] = None,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        lambda_knowledge: float = 1.0,
        lambda_cognitive: float = 0.5,
        lambda_regularization: float = 0.01,
        patience: int = 10,
        checkpoint_dir: str = "checkpoints/",
        log_dir: str = "logs/",
        device: str = "cuda",
        edge_index: Optional[torch.Tensor] = None,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        self.optimizer = Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode="min", patience=patience // 2, factor=0.5
        )
        self.criterion = DKTCLELoss(
            lambda_knowledge, lambda_cognitive, lambda_regularization
        )

        self.patience = patience
        self.checkpoint_dir = checkpoint_dir
        self.edge_index = edge_index.to(self.device) if edge_index is not None else None

        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir)

    def _batch_to_device(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.to(self.device) for k, v in batch.items()}

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_losses = {"loss_total": 0, "loss_knowledge": 0, "loss_cognitive": 0}
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")
        for batch in pbar:
            batch = self._batch_to_device(batch)

            outputs = self.model(
                question_ids=batch["question_ids"],
                responses=batch["responses"],
                behavioral=batch["behavioral"],
                response_times=batch["response_times"],
                physiological=batch["physiological"],
                mask=batch["mask"],
                edge_index=self.edge_index,
            )

            targets = {
                "question_ids": batch["question_ids"],
                "responses": batch["responses"],
                "cl_labels": batch["cl_labels"],
                "mask": batch["mask"],
            }

            loss, loss_dict = self.criterion(outputs, targets, self.model)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            for k, v in loss_dict.items():
                if k in total_losses:
                    total_losses[k] += v
            num_batches += 1

            pbar.set_postfix(loss=f"{loss_dict['loss_total']:.4f}")

        return {k: v / max(num_batches, 1) for k, v in total_losses.items()}

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, prefix: str = "Val") -> Dict[str, float]:
        self.model.eval()
        all_preds = []
        all_targets = []
        all_cl_preds = []
        all_cl_targets = []
        total_loss = 0
        num_batches = 0

        for batch in tqdm(loader, desc=f"[{prefix}]"):
            batch = self._batch_to_device(batch)

            outputs = self.model(
                question_ids=batch["question_ids"],
                responses=batch["responses"],
                behavioral=batch["behavioral"],
                response_times=batch["response_times"],
                physiological=batch["physiological"],
                mask=batch["mask"],
                edge_index=self.edge_index,
            )

            targets_dict = {
                "question_ids": batch["question_ids"],
                "responses": batch["responses"],
                "cl_labels": batch["cl_labels"],
                "mask": batch["mask"],
            }

            loss, _ = self.criterion(outputs, targets_dict, self.model)
            total_loss += loss.item()
            num_batches += 1

            # Collect predictions for metrics
            mask = batch["mask"]
            k_preds = outputs["joint_k_preds"]
            q_ids = batch["question_ids"]
            num_c = k_preds.size(-1)
            q_idx = q_ids.clamp(0, num_c - 1)
            pred_for_q = k_preds.gather(2, q_idx.unsqueeze(-1)).squeeze(-1)
            all_preds.append((pred_for_q * mask).cpu())
            all_targets.append((batch["responses"] * mask).cpu())

            cl_labels = batch["cl_labels"]
            valid_cl = (cl_labels >= 0) & (mask > 0)
            if valid_cl.any():
                all_cl_preds.append(outputs["joint_cl_preds"][valid_cl].cpu())
                all_cl_targets.append(cl_labels[valid_cl].cpu())

        preds = torch.cat(all_preds, dim=0)
        targets = torch.cat(all_targets, dim=0)

        metrics = compute_all_metrics(preds, targets)
        metrics["avg_loss"] = total_loss / max(num_batches, 1)

        return metrics

    def train(self, num_epochs: int):
        best_val_loss = float("inf")
        epochs_without_improve = 0

        for epoch in range(1, num_epochs + 1):
            train_losses = self.train_epoch(epoch)
            val_metrics = self.evaluate(self.val_loader, "Val")

            # Log to tensorboard
            for k, v in train_losses.items():
                self.writer.add_scalar(f"train/{k}", v, epoch)
            for k, v in val_metrics.items():
                self.writer.add_scalar(f"val/{k}", v, epoch)

            print(
                f"Epoch {epoch}: train_loss={train_losses['loss_total']:.4f} "
                f"val_loss={val_metrics['avg_loss']:.4f} "
                f"val_auc={val_metrics.get('auc', 0):.4f}"
            )

            self.scheduler.step(val_metrics["avg_loss"])

            # Early stopping & checkpointing
            if val_metrics["avg_loss"] < best_val_loss:
                best_val_loss = val_metrics["avg_loss"]
                epochs_without_improve = 0
                torch.save(
                    self.model.state_dict(),
                    os.path.join(self.checkpoint_dir, "best_model.pt"),
                )
            else:
                epochs_without_improve += 1
                if epochs_without_improve >= self.patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

        # Final test evaluation
        if self.test_loader:
            self.model.load_state_dict(
                torch.load(os.path.join(self.checkpoint_dir, "best_model.pt"))
            )
            test_metrics = self.evaluate(self.test_loader, "Test")
            print(f"Test metrics: {test_metrics}")
            return test_metrics

        self.writer.close()
