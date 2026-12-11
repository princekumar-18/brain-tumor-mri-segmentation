from dataclasses import asdict
import logging
import os
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss, DiceFocalLoss
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete, Compose

from .config import PipelineConfig


class BrainTumorTrainer:
    """Trains 3D segmentation models with AMP and evaluates TC, WT, and ET Dice."""

    def __init__(self, cfg: PipelineConfig, model: nn.Module, device: torch.device, logger: logging.Logger):
        self.cfg = cfg
        self.model = model
        self.device = device
        self.logger = logger

        loss_cls = DiceFocalLoss if cfg.loss_type == "dice_focal" else DiceCELoss
        self.loss_fn = loss_cls(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, to_onehot_y=False, sigmoid=True)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(1, cfg.max_epochs), eta_min=1e-6)
        self.scaler = torch.amp.GradScaler("cuda", enabled=(cfg.use_amp and device.type == "cuda"))

        self.dice_metric = DiceMetric(include_background=True, reduction="mean")
        self.dice_metric_batch = DiceMetric(include_background=True, reduction="mean_batch")
        self.post_trans = Compose([Activations(sigmoid=True), AsDiscrete(threshold=cfg.prob_threshold)])

        self.best_mean_dice = -1.0
        self.best_ckpt_path = os.path.join(cfg.output_dir, "checkpoints", f"best_{cfg.arch}_brats.pt")
        self.history: List[Dict[str, float]] = []

    def train_one_epoch(self, train_loader: DataLoader) -> float:
        self.model.train()
        running_loss = 0.0
        steps = 0

        for batch in train_loader:
            steps += 1
            inputs = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(self.cfg.use_amp and self.device.type == "cuda")):
                loss = self.loss_fn(self.model(inputs), labels)

            self.scaler.scale(loss).backward()
            if self.cfg.grad_clip_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)

            self.scaler.step(self.optimizer)
            self.scaler.update()
            running_loss += float(loss.item())

        self.scheduler.step()
        return running_loss / max(1, steps)

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        self.dice_metric.reset()
        self.dice_metric_batch.reset()

        for val_batch in val_loader:
            val_inputs = val_batch["image"].to(self.device)
            val_labels = val_batch["label"].to(self.device)

            with torch.amp.autocast("cuda", enabled=(self.cfg.use_amp and self.device.type == "cuda")):
                val_outputs = sliding_window_inference(
                    inputs=val_inputs,
                    roi_size=self.cfg.roi_size,
                    sw_batch_size=self.cfg.sw_batch_size,
                    predictor=self.model,
                    overlap=self.cfg.sw_overlap,
                )

            preds = [self.post_trans(i) for i in decollate_batch(val_outputs)]
            targets = decollate_batch(val_labels)
            self.dice_metric(y_pred=preds, y=targets)
            self.dice_metric_batch(y_pred=preds, y=targets)

        region_scores = self.dice_metric_batch.aggregate()
        return {
            "mean_dice": float(self.dice_metric.aggregate().item()),
            "dice_tc": float(region_scores[0].item()),
            "dice_wt": float(region_scores[1].item()),
            "dice_et": float(region_scores[2].item()),
        }

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> pd.DataFrame:
        start_time = time.time()
        for epoch in range(1, self.cfg.max_epochs + 1):
            t0 = time.time()
            train_loss = self.train_one_epoch(train_loader)
            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "lr": self.optimizer.param_groups[0]["lr"],
                "epoch_sec": round(time.time() - t0, 2),
                "mean_dice": np.nan,
                "dice_tc": np.nan,
                "dice_wt": np.nan,
                "dice_et": np.nan,
            }

            if epoch % self.cfg.val_interval == 0 or epoch == self.cfg.max_epochs:
                metrics = self.validate(val_loader)
                row.update({k: round(v, 5) for k, v in metrics.items()})
                self.logger.info(
                    f"Epoch {epoch:03d}/{self.cfg.max_epochs:03d} | Loss: {train_loss:.4f} | "
                    f"Dice: {metrics['mean_dice']:.4f} (TC={metrics['dice_tc']:.4f}, WT={metrics['dice_wt']:.4f}, ET={metrics['dice_et']:.4f})"
                )
                if metrics["mean_dice"] > self.best_mean_dice:
                    self.best_mean_dice = metrics["mean_dice"]
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state_dict": self.model.state_dict(),
                            "best_mean_dice": self.best_mean_dice,
                            "config": asdict(self.cfg),
                        },
                        self.best_ckpt_path,
                    )

            self.history.append(row)

        self.logger.info(f"Finished training in {(time.time() - start_time) / 60:.2f} min. Best Dice: {self.best_mean_dice:.4f}")
        hist_df = pd.DataFrame(self.history)
        hist_df.to_csv(os.path.join(self.cfg.output_dir, "reports", "training_history.csv"), index=False)
        return hist_df
