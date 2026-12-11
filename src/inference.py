import logging
import math
import os
from typing import Dict, List, Tuple, Union

import cv2
import nibabel as nib
import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn
from monai.inferers import sliding_window_inference
from monai.transforms import Compose

from .config import PipelineConfig


class BrainTumorAnalyzer:
    """Runs sliding-window inference, computes volumes, renders QC images, and exports 3D Slicer scripts."""

    LABEL_COLORS_BGR = {
        1: (0, 0, 255),
        2: (0, 255, 255),
        3: (0, 255, 0),
    }

    def __init__(self, cfg: PipelineConfig, model: nn.Module, device: torch.device, logger: logging.Logger):
        self.cfg = cfg
        self.model = model
        self.device = device
        self.logger = logger

    def load_checkpoint(self, ckpt_path: str) -> None:
        checkpoint = torch.load(ckpt_path, map_location=self.device)
        state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
        self.model.load_state_dict(state_dict)
        self.model.eval()

    @torch.no_grad()
    def predict_probabilities(self, image_tensor: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        flip_axes_list = [[], [2], [3], [4], [2, 3], [2, 4], [3, 4], [2, 3, 4]] if self.cfg.use_tta else [[]]
        accum = None
        for axes in flip_axes_list:
            inp = torch.flip(image_tensor, dims=axes) if axes else image_tensor
            with torch.amp.autocast("cuda", enabled=(self.cfg.use_amp and self.device.type == "cuda")):
                logits = sliding_window_inference(
                    inputs=inp,
                    roi_size=self.cfg.roi_size,
                    sw_batch_size=self.cfg.sw_batch_size,
                    predictor=self.model,
                    overlap=self.cfg.sw_overlap,
                )
                probs = torch.sigmoid(logits)
            if axes:
                probs = torch.flip(probs, dims=axes)
            accum = probs if accum is None else (accum + probs)
        return accum / float(len(flip_axes_list))

    def _clean_small_components(self, binary_mask: np.ndarray) -> np.ndarray:
        if self.cfg.min_component_voxels <= 0 or np.sum(binary_mask) == 0:
            return binary_mask
        labeled, num_features = ndimage.label(binary_mask)
        if num_features == 0:
            return binary_mask
        sizes = ndimage.sum(binary_mask, labeled, range(1, num_features + 1))
        cleaned = np.zeros_like(binary_mask, dtype=bool)
        for idx, sz in enumerate(sizes, start=1):
            if sz >= self.cfg.min_component_voxels:
                cleaned[labeled == idx] = True
        return cleaned

    def multi_region_probs_to_label_mask(self, probs_3ch: np.ndarray) -> np.ndarray:
        tc = self._clean_small_components(probs_3ch[0] >= self.cfg.prob_threshold)
        wt = self._clean_small_components(probs_3ch[1] >= self.cfg.prob_threshold)
        et = self._clean_small_components(probs_3ch[2] >= self.cfg.prob_threshold)

        seg = np.zeros(wt.shape, dtype=np.uint8)
        seg[wt] = 2
        seg[tc] = 1
        seg[et] = 3
        return seg

    def compute_volumetric_metrics(
        self,
        seg_mask: np.ndarray,
        voxel_spacing: Tuple[float, float, float],
        case_id: str,
    ) -> List[Dict[str, Union[str, int, float]]]:
        dx, dy, dz = [float(v) for v in voxel_spacing[:3]]
        voxel_vol_mm3 = dx * dy * dz

        regions = {
            "Necrotic_Core (1)": (seg_mask == 1),
            "Peritumoral_Edema (2)": (seg_mask == 2),
            "Enhancing_Tumor (3)": (seg_mask == 3),
            "Tumor_Core (TC = 1+3)": np.logical_or(seg_mask == 1, seg_mask == 3),
            "Whole_Tumor (WT = 1+2+3)": (seg_mask > 0),
        }

        rows = []
        for region_name, mask in regions.items():
            vox_count = int(np.sum(mask))
            vol_mm3 = vox_count * voxel_vol_mm3
            vol_cm3 = vol_mm3 / 1000.0
            if vox_count > 0:
                coords = np.argwhere(mask)
                extent_mm = (coords.max(axis=0) - coords.min(axis=0) + 1) * np.array([dx, dy, dz])
                com = ndimage.center_of_mass(mask)
                equiv_diam_mm = float((6.0 * vol_mm3 / math.pi) ** (1.0 / 3.0))
                bbox_str = f"{extent_mm[0]:.1f}x{extent_mm[1]:.1f}x{extent_mm[2]:.1f}"
                com_str = f"({com[0]:.1f}, {com[1]:.1f}, {com[2]:.1f})"
            else:
                equiv_diam_mm = 0.0
                bbox_str = "0.0x0.0x0.0"
                com_str = "N/A"

            rows.append({
                "case_id": case_id,
                "region": region_name,
                "voxel_count": vox_count,
                "volume_mm3": round(vol_mm3, 2),
                "volume_cm3": round(vol_cm3, 3),
                "equiv_sphere_diam_mm": round(equiv_diam_mm, 2),
                "bbox_extent_mm": bbox_str,
                "centroid_voxel": com_str,
            })
        return rows

    def save_opencv_triplanar_qc(self, flair_vol: np.ndarray, t1ce_vol: np.ndarray, seg_vol: np.ndarray, case_id: str) -> str:
        if np.sum(seg_vol > 0) > 0:
            cz, cy, cx = [int(round(c)) for c in ndimage.center_of_mass(seg_vol > 0)]
        else:
            cz, cy, cx = [s // 2 for s in seg_vol.shape]

        cz = int(np.clip(cz, 0, seg_vol.shape[0] - 1))
        cy = int(np.clip(cy, 0, seg_vol.shape[1] - 1))
        cx = int(np.clip(cx, 0, seg_vol.shape[2] - 1))

        def render_panel(img_2d: np.ndarray, mask_2d: np.ndarray, title: str) -> np.ndarray:
            norm = cv2.normalize(img_2d.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            norm = np.rot90(norm)
            m_rot = np.rot90(mask_2d)
            canvas = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)
            overlay = canvas.copy()
            for lbl_id, bgr in self.LABEL_COLORS_BGR.items():
                sub = (m_rot == lbl_id).astype(np.uint8) * 255
                if np.any(sub):
                    overlay[sub > 0] = bgr
                    contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(canvas, contours, -1, bgr, 1)
            blended = cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0)
            blended = cv2.resize(blended, (280, 280), interpolation=cv2.INTER_LINEAR)
            cv2.putText(blended, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            return blended

        row1 = np.hstack([
            render_panel(t1ce_vol[:, :, cx], seg_vol[:, :, cx], f"T1ce Axial (z={cx})"),
            render_panel(t1ce_vol[:, cy, :], seg_vol[:, cy, :], f"T1ce Coronal (y={cy})"),
            render_panel(t1ce_vol[cz, :, :], seg_vol[cz, :, :], f"T1ce Sagittal (x={cz})"),
        ])
        row2 = np.hstack([
            render_panel(flair_vol[:, :, cx], seg_vol[:, :, cx], f"FLAIR Axial (z={cx})"),
            render_panel(flair_vol[:, cy, :], seg_vol[:, cy, :], f"FLAIR Coronal (y={cy})"),
            render_panel(flair_vol[cz, :, :], seg_vol[cz, :, :], f"FLAIR Sagittal (x={cz})"),
        ])
        banner = np.zeros((36, row1.shape[1], 3), dtype=np.uint8)
        cv2.putText(
            banner,
            f"{case_id} | Red: Core | Yellow: Edema | Green: Enhancing",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        out_png = os.path.join(self.cfg.output_dir, "qc_overlays", f"{case_id}_triplanar_qc.png")
        cv2.imwrite(out_png, np.vstack([banner, row1, row2]))
        return out_png

    def export_3d_slicer_python_loader(self, case_id: str, t1ce_path: str, flair_path: str, seg_path: str) -> str:
        script_path = os.path.join(self.cfg.output_dir, "slicer_scenes", f"load_{case_id}_in_slicer.py")
        abs_t1ce = os.path.abspath(t1ce_path).replace("\\", "/")
        abs_flair = os.path.abspath(flair_path).replace("\\", "/")
        abs_seg = os.path.abspath(seg_path).replace("\\", "/")

        slicer_code = f'''import slicer

slicer.mrmlScene.Clear(0)
t1ce_node = slicer.util.loadVolume("{abs_t1ce}")
flair_node = slicer.util.loadVolume("{abs_flair}")
seg_node = slicer.util.loadSegmentation("{abs_seg}")
seg_node.CreateClosedSurfaceRepresentation()
slicer.util.setSliceViewerLayers(background=t1ce_node, foreground=flair_node, foregroundOpacity=0.35)
slicer.util.resetSliceViews()
slicer.util.resetThreeDViews()
'''
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(slicer_code)
        return script_path

    def run_case_inference(self, record: Dict[str, str], infer_transforms: Compose) -> List[Dict]:
        case_id = record["case_id"]
        data_dict = infer_transforms(record)
        image_tensor = data_dict["image"].unsqueeze(0).to(self.device)
        probs = self.predict_probabilities(image_tensor)[0].cpu().numpy()
        seg_mask = self.multi_region_probs_to_label_mask(probs)

        affine = np.diag([*self.cfg.target_spacing, 1.0])
        pred_path = os.path.join(self.cfg.output_dir, "predictions", f"{case_id}_pred_seg.nii.gz")
        nib.save(nib.Nifti1Image(seg_mask, affine), pred_path)

        img_np = data_dict["image"].cpu().numpy()
        t1ce_path = os.path.join(self.cfg.output_dir, "predictions", f"{case_id}_t1ce_ras.nii.gz")
        flair_path = os.path.join(self.cfg.output_dir, "predictions", f"{case_id}_flair_ras.nii.gz")
        nib.save(nib.Nifti1Image(img_np[1].astype(np.float32), affine), t1ce_path)
        nib.save(nib.Nifti1Image(img_np[3].astype(np.float32), affine), flair_path)

        if self.cfg.save_qc_pngs:
            self.save_opencv_triplanar_qc(img_np[3], img_np[1], seg_mask, case_id)
        if self.cfg.generate_slicer_scene:
            self.export_3d_slicer_python_loader(case_id, t1ce_path, flair_path, pred_path)

        return self.compute_volumetric_metrics(seg_mask, self.cfg.target_spacing, case_id)
