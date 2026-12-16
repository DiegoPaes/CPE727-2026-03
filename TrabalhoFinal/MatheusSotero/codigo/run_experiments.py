"""Train the three configured models sequentially and validate their checkpoints."""

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys


PROJECT_DIRECTORY = Path(__file__).resolve().parent
MODELS_DIRECTORY = PROJECT_DIRECTORY / "models"
TRAINING_PROFILES = ("model1", "model2", "model3")


def checkpoint_for_run(run_id):
    """Find the unique best checkpoint produced by one training process."""
    checkpoints = list(
        MODELS_DIRECTORY.glob(f"ppo_eal_mmc_*_{run_id}.pt")
    )
    best_checkpoints = [
        path
        for path in checkpoints
        if not path.name.endswith(f"_ultima_iteracao_{run_id}.pt")
    ]
    if len(best_checkpoints) != 1:
        raise RuntimeError(
            f"Expected one best checkpoint for {run_id}, "
            f"found {len(best_checkpoints)}"
        )
    return best_checkpoints[0]


def main():
    """Run all profiles and then validate the three best checkpoints."""
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    checkpoints = []

    for profile in TRAINING_PROFILES:
        run_id = f"{run_timestamp}_{profile}"
        print(f"Starting training profile {profile}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "main.py",
                "--profile",
                profile,
                "--run-id",
                run_id,
            ],
            cwd=PROJECT_DIRECTORY,
            check=True,
        )
        checkpoint = checkpoint_for_run(run_id)
        checkpoints.append(checkpoint)
        print(f"Best checkpoint for {profile}: {checkpoint}", flush=True)

    print("Validating all three best checkpoints", flush=True)
    subprocess.run(
        [
            sys.executable,
            "src/validate_mmc_models.py",
            *(str(path) for path in checkpoints),
        ],
        cwd=PROJECT_DIRECTORY,
        check=True,
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()