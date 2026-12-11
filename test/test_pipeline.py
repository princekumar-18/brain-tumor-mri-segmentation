import os
import shutil
import tempfile
import unittest
import numpy as np
import torch

from src.config import PipelineConfig, configure_logger
from src.data import ConvertToBraTSMultiRegiond, SyntheticBraTSGenerator
from src.inference import BrainTumorAnalyzer
from src.model import build_segmentation_model


class TestBrainTumorPipeline(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="brats_test_")
        self.cfg = PipelineConfig(
            project_root=self.tmpdir,
            data_dir=os.path.join(self.tmpdir, "dataset"),
            output_dir=os.path.join(self.tmpdir, "outputs"),
            cache_dir=os.path.join(self.tmpdir, "cache"),
            roi_size=(64, 64, 64),
            use_tta=False,
        )
        self.cfg.prepare_directories()
        self.logger = configure_logger()

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_synthetic_generation_and_volumetry(self):
        gen = SyntheticBraTSGenerator(shape=(64, 64, 64), spacing=(1.0, 2.0, 1.0))
        rec = gen.generate_case(os.path.join(self.cfg.data_dir, "CASE_01"), "CASE_01", seed=7)
        self.assertTrue(os.path.exists(rec["t1ce"]))
        self.assertTrue(os.path.exists(rec["label"]))

        device = torch.device("cpu")
        model = build_segmentation_model(self.cfg, device, self.logger)
        analyzer = BrainTumorAnalyzer(self.cfg, model, device, self.logger)

        mask = np.zeros((32, 32, 32), dtype=np.uint8)
        mask[10:15, 10:15, 10:15] = 3
        rows = analyzer.compute_volumetric_metrics(mask, (1.0, 2.0, 1.0), "CASE_01")
        et_row = [r for r in rows if r["region"] == "Enhancing_Tumor (3)"][0]
        self.assertEqual(et_row["voxel_count"], 125)
        self.assertAlmostEqual(et_row["volume_mm3"], 250.0)
        self.assertAlmostEqual(et_row["volume_cm3"], 0.25)

    def test_brats_multiregion_transform(self):
        transform = ConvertToBraTSMultiRegiond(keys=["label"], et_value=3)
        raw = torch.zeros((1, 8, 8, 8), dtype=torch.int64)
        raw[0, 2, 2, 2] = 1
        raw[0, 3, 3, 3] = 2
        raw[0, 4, 4, 4] = 3
        out = transform({"label": raw})["label"]
        self.assertEqual(tuple(out.shape), (3, 8, 8, 8))
        self.assertEqual(float(out[0, 2, 2, 2]), 1.0)
        self.assertEqual(float(out[0, 4, 4, 4]), 1.0)
        self.assertEqual(float(out[1, 3, 3, 3]), 1.0)
        self.assertEqual(float(out[2, 4, 4, 4]), 1.0)


if __name__ == "__main__":
    unittest.main()
