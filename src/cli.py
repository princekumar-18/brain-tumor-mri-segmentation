import argparse
import os
from typing import List, Optional

import pandas as pd
import torch
from torch.utils.data import DataLoader
from monai.data import CacheDataset, list_data_collate
from monai.utils import set_determinism

from .config import PipelineConfig, configure_logger
from .data import MRIDatasetManager, SyntheticBraTSGenerator, build_transforms
from .inference import BrainTumorAnalyzer
from .model import build_segmentation_model, load_pretrained_monai_bundle_weights
from .trainer import BrainTumorTrainer


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3D Brain Tumor Segmentation & Volumetry CLI")
    parser.add_argument("command", choices=["train", "infer", "synthetic"], help="Pipeline action to execute")
    parser.add_argument("--data-dir", type=str, default="./data/dataset", help="Directory containing MRI case folders")
    parser.add_argument("--output-dir", type=str, default="./outputs", help="Output directory for checkpoints & reports")
    parser.add_argument("--arch", type=str, default="segresnet", choices=["segresnet", "swinunetr"])
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--roi-size", type=int, nargs=3, default=[96, 96, 96], help="3D patch ROI size (H W D)")
    parser.add_argument("--checkpoint", type=str, default="", help="Path to model checkpoint for inference")
    parser.add_argument("--synthetic-cases", type=int, default=6, help="Number of synthetic 3D cases to generate")
    parser.add_argument("--use-bundle", action="store_true", help="Attempt loading MONAI pretrained BraTS bundle")
    parser.add_argument("--no-tta", action="store_true", help="Disable flip Test-Time Augmentation during inference")
    return parser.parse_args(argv)


def run_cli(argv: Optional[List[str]] = None) -> pd.DataFrame:
    args = parse_args(argv)
    cfg = PipelineConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        arch=args.arch,
        max_epochs=args.epochs,
        roi_size=tuple(args.roi_size),
        use_tta=not args.no_tta,
    )
    cfg.prepare_directories()
    logger = configure_logger(os.path.join(cfg.output_dir, "reports", "pipeline.log"))
    cfg.save_json(os.path.join(cfg.output_dir, "reports", "run_config.json"))

    set_determinism(seed=cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_manager = MRIDatasetManager(cfg, logger)
    if args.command == "synthetic":
        syn = SyntheticBraTSGenerator(shape=(128, 128, 128), spacing=cfg.target_spacing)
        records = syn.create_dataset(cfg.data_dir, num_cases=args.synthetic_cases)
    else:
        records = ds_manager.discover_cases()
        if not records:
            syn = SyntheticBraTSGenerator(shape=(128, 128, 128), spacing=cfg.target_spacing)
            records = syn.create_dataset(cfg.data_dir, num_cases=args.synthetic_cases)

    ds_manager.audit_spatial_headers(records)
    train_tf, val_tf, infer_tf = build_transforms(cfg)

    model = build_segmentation_model(cfg, device, logger)
    if args.use_bundle:
        model = load_pretrained_monai_bundle_weights(model, os.path.join(cfg.cache_dir, "bundles"), logger)

    trainer = BrainTumorTrainer(cfg, model, device, logger)
    if args.command in ("train", "synthetic"):
        train_files, val_files = ds_manager.split_dataset(records, val_fraction=0.33)
        train_ds = CacheDataset(data=train_files, transform=train_tf, cache_rate=cfg.cache_rate, num_workers=cfg.num_workers)
        val_ds = CacheDataset(data=val_files, transform=val_tf, cache_rate=cfg.cache_rate, num_workers=cfg.num_workers)
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, collate_fn=list_data_collate)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=cfg.num_workers)
        trainer.fit(train_loader, val_loader)
        infer_records = val_files
    else:
        infer_records = records

    analyzer = BrainTumorAnalyzer(cfg, model, device, logger)
    ckpt = args.checkpoint or trainer.best_ckpt_path
    if ckpt and os.path.exists(ckpt):
        analyzer.load_checkpoint(ckpt)

    all_rows = []
    for rec in infer_records:
        all_rows.extend(analyzer.run_case_inference(rec, infer_tf))

    vol_df = pd.DataFrame(all_rows)
    vol_csv = os.path.join(cfg.output_dir, "reports", "tumor_volumetry_report.csv")
    vol_df.to_csv(vol_csv, index=False)
    return vol_df


if __name__ == "__main__":
    run_cli()
