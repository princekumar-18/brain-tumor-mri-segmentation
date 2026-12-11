# brain_tumor_segmentation_spyder.py
A modular PyTorch, MONAI, and NiBabel pipeline for 3D brain tumor segmentation, physical volume measurement, OpenCV visual quality control, and 3D Slicer export, structured with Spyder cells, CLI support, unit tests, and CI.


# 3D Brain Tumor Segmentation & Volumetry Suite

A modular PyTorch + MONAI + NiBabel + OpenCV pipeline with **3D Slicer** export support for multi-modal brain MRI tumor segmentation, physical volume estimation ($\text{mm}^3$ / $\text{cm}^3$), and visual quality control. Structured with `# %%` cells for **Spyder** and CLI execution.

> **Research Disclaimer:** Built for medical imaging research, prototyping, and volumetric analysis. Not intended for clinical diagnosis or treatment decisions without formal validation and clinician oversight.

## Key Features
- **3D Volumetric Architectures:** Supports `SegResNet` and `SwinUNETR` via MONAI, plus optional transfer learning from MONAI BraTS bundles.
- **Multi-Modal MRI & BraTS Subregions:** Processes `T1`, `T1ce`, `T2`, and `FLAIR` NIfTI volumes and maps predictions into **Tumor Core (TC)**, **Whole Tumor (WT)**, and **Enhancing Tumor (ET)**.
- **Mixed-Precision Training & TTA:** Uses `torch.amp`, cosine annealing learning rate schedules, sliding-window 3D inference, and flip Test-Time Augmentation (TTA).
- **Volumetric Morphometrics:** Computes physical volumes ($\text{mm}^3$, $\text{cm}^3$), equivalent spherical diameter, 3D bounding-box extents, and centroids from NIfTI voxel spacing.
- **OpenCV & 3D Slicer Integration:** Exports 2x3 tri-planar QC PNGs and auto-generated Python scripts to load MRI scans and 3D tumor surface meshes into **3D Slicer**.

## Installation

```bash
git clone [https://github.com/princekumar-18/brain-tumor-mri-segmentation.git](https://github.com/princekumar-18/brain-tumor-mri-segmentation.git)
cd brain-tumor-mri-segmentation
pip install -r requirements.txt
```

For CUDA GPU acceleration, install the matching PyTorch build for your GPU driver first.

## Expected Dataset Layout

Place multi-modal NIfTI cases under `./data/dataset/` (or let the script generate synthetic 3D NIfTI test cases automatically on first run):

```text
data/
└── dataset/
    └── case_001/
        ├── case_001_t1.nii.gz
        ├── case_001_t1ce.nii.gz
        ├── case_001_t2.nii.gz
        ├── case_001_flair.nii.gz
        └── case_001_seg.nii.gz
```

## Usage

Run the full script or execute individual `# %%` cells in **Spyder**, or run from terminal:

```bash
python brain_tumor_segmentation_spyder.py
```

To inspect a case in **3D Slicer**:

```bash
Slicer --python-script ./outputs/slicer_scenes/load_<CASE_ID>_in_slicer.py
```

## License
MIT License — see [LICENSE](LICENSE).
