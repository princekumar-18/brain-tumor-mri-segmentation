from dataclasses import dataclass, asdict
import json
import logging
import os
import sys
from typing import Optional, Tuple


@dataclass
class PipelineConfig:
    """Configuration for training, inference, volumetry, and export."""

    project_root: str = "."
    data_dir: str = "./data/dataset"
    output_dir: str = "./outputs"
    cache_dir: str = "./.monai_cache"

    modalities: Tuple[str, ...] = ("t1", "t1ce", "t2", "flair")
    has_ground_truth: bool = True
    et_label_value: int = 3

    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    roi_size: Tuple[int, int, int] = (128, 128, 128)
    orientation_axcodes: str = "RAS"

    arch: str = "segresnet"
    in_channels: int = 4
    out_channels: int = 3
    init_filters: int = 32
    dropout_prob: float = 0.2
    feature_size: int = 48

    seed: int = 42
    max_epochs: int = 120
    val_interval: int = 5
    batch_size: int = 1
    num_samples_per_vol: int = 2
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    loss_type: str = "dice_ce"
    use_amp: bool = True
    grad_clip_norm: float = 2.0
    cache_rate: float = 0.5
    num_workers: int = 0

    sw_batch_size: int = 2
    sw_overlap: float = 0.5
    use_tta: bool = True
    prob_threshold: float = 0.5
    min_component_voxels: int = 25

    save_qc_pngs: bool = True
    generate_slicer_scene: bool = True

    def prepare_directories(self) -> None:
        for d in [self.project_root, self.data_dir, self.output_dir, self.cache_dir]:
            os.makedirs(d, exist_ok=True)
        for sub in ["checkpoints", "predictions", "qc_overlays", "slicer_scenes", "reports"]:
            os.makedirs(os.path.join(self.output_dir, sub), exist_ok=True)

    def save_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)


def configure_logger(log_file: Optional[str] = None) -> logging.Logger:
    """Configure stdout and optional file logging."""
    logger = logging.getLogger("BrainTumorSuite")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger
