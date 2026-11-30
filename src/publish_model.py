"""Helper for publishing a trained model checkpoint to a GitHub release.

This script uses the GitHub CLI to create a release and attach the specified checkpoint file.
"""

import subprocess
from pathlib import Path

REPO = "lucasvoncorvin/12435611_topology-optimization"

# TODO: set this to the final model for submission
checkpoint = (
    Path(__file__).resolve().parents[1]
    / "trainings"
    / "ViT_V4_e128_b6_h4_p16_c2_o2"
    / "adam_0.001_ReduceLROnPlateau_mse_bmvf_equal_datt0.1_dmlp0.1"
    / "best.pth"
)
tag = "0.1.0"  # ? what does semantic versioning even mean for Deep Learning models?

if not checkpoint.is_file():
    print(f"ALARM: Checkpoint not found: {checkpoint}")
    exit(1)

# Publish the checkpoint to a GitHub release using the GitHub CLI
subprocess.run(
    [
        "gh", "release", "create", tag,
        str(checkpoint.resolve()),
        "--repo", REPO,
        "--title", tag,
        "--notes", "Trained model checkpoint for Assignment 2.",
    ],
    check=True,
)
