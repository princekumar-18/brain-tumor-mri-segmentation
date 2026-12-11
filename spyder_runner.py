# %% [1] WORKSPACE SETUP
import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.cli import run_cli

# %% [2] RUN SYNTHETIC SMOKE TEST & VOLUMETRY REPORT
volumes_df = run_cli(["synthetic", "--epochs", "2", "--roi-size", "64", "64", "64", "--no-tta"])
print(volumes_df.head(10))
