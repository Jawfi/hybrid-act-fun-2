"""Record the environment and protocol, and create (or verify) the stratified MNIST split.

An existing split or protocol file is never overwritten; a mismatch raises an error.

Usage:
    python scripts/prepare_splits.py --data-dir data --out-dir results
"""

import argparse
import json
import platform
import sys as _sys
from datetime import datetime, timezone
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from hybrid_activation.config import CONFIG
from hybrid_activation.data import prepare_datasets


def package_version(name):
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return "NOT INSTALLED"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--datasets", nargs="+", default=["MNIST"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    config_dir = out_dir / "config"
    split_dir = out_dir / "splits"
    config_dir.mkdir(parents=True, exist_ok=True)

    environment = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": _sys.version,
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "torchvision": package_version("torchvision"),
        "numpy": package_version("numpy"),
        "cuda_available": torch.cuda.is_available(),
    }
    env_file = config_dir / "environment_current.json"
    env_file.write_text(json.dumps(environment, indent=2), encoding="utf-8")

    config_file = config_dir / "protocol_config.json"
    if config_file.exists():
        if json.loads(config_file.read_text(encoding="utf-8")) != CONFIG:
            raise RuntimeError("A different configuration already exists; not overwriting.")
    else:
        config_file.write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")

    prepare_datasets(args.data_dir, split_dir, names=args.datasets)
    print("Environment of this machine saved to", env_file)
    print("The original run environment is stored in results/config/environment.json (if present).")


if __name__ == "__main__":
    main()
