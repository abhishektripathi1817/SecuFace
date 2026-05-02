# Dataset preflight checker for adversarial imaging experiments.
# Verifies expected .npy files exist for each dataset and mode.

import argparse
import os
import sys
from typing import Dict, List

import numpy as np

from configs import path


PRESETS: Dict[str, Dict[str, List[str]]] = {
    "brain_mri": {
        "base": [
            "2000_normal_images.npy",
            "2000_normal_labels.npy",
            "2000_tumor_images.npy",
            "2000_tumor_labels.npy",
        ],
        "aug": ["x_train_aug.npy", "y_train_aug.npy", "x_test.npy", "y_test.npy"],
    },
    "mnist": {
        "base": ["x_train.npy", "y_train.npy", "x_test.npy", "y_test.npy"],
        "aug": ["x_train.npy", "y_train.npy", "x_test.npy", "y_test.npy"],
        "base_tf_fallback": True,
    },
    "cifar": {
        "base": ["x_train.npy", "y_train.npy", "x_test.npy", "y_test.npy"],
        "aug": ["x_train.npy", "y_train.npy", "x_test.npy", "y_test.npy"],
        "base_tf_fallback": True,
    },
    "ddsm": {
        "base": ["x_train.npy", "y_train.npy", "x_test.npy", "y_test.npy"],
        "base_raw_fallback": [
            "CBIS_DDSM_x.npy",
            "CBIS_DDSM_y.npy",
            "CBIS_DDSM_Test_x.npy",
            "CBIS_DDSM_Test_y.npy",
        ],
        "aug": ["x_train_aug.npy", "y_train_aug.npy", "x_test.npy", "y_test.npy"],
    },
    "lidc": {
        "base": ["x_train.npy", "y_train.npy", "x_test.npy", "y_test.npy"],
        "base_raw_fallback": ["LIDC_2D_X.npy", "LIDC_2D_Y.npy"],
        "aug": ["x_train_aug.npy", "y_train_aug.npy", "x_test.npy", "y_test.npy"],
    },
}


def _missing(root: str, dataset: str, required: List[str]) -> List[str]:
    ds_dir = os.path.join(root, dataset)
    return [name for name in required if not os.path.exists(os.path.join(ds_dir, name))]


def _check_one(root: str, dataset: str, mode: str) -> bool:
    ds_dir = os.path.join(root, dataset)
    spec = PRESETS[dataset]
    key = "aug" if mode == "aug" else "base"
    required = spec[key]
    missing = _missing(root, dataset, required)

    if not missing:
        print("[OK] {} ({}) -> {}".format(dataset, mode, ds_dir))
        return True

    if mode == "base" and spec.get("base_tf_fallback", False):
        print("[WARN] {} ({}) missing local files in {}".format(dataset, mode, ds_dir))
        print("       Loader can auto-download and prepare this dataset from TensorFlow datasets.")
        return True

    # For base mode, ddsm/lidc can be bootstrapped from raw fallback files.
    if mode == "base" and "base_raw_fallback" in spec:
        fallback_missing = _missing(root, dataset, spec["base_raw_fallback"])
        if not fallback_missing:
            print("[WARN] {} ({}) missing split files, but raw fallback files exist in {}".format(dataset, mode, ds_dir))
            print("       Loader can auto-generate x_train/y_train/x_test/y_test from raw files.")
            return True

    print("[MISSING] {} ({}) -> {}".format(dataset, mode, ds_dir))
    print("          Missing: {}".format(", ".join(missing)))

    if mode == "base" and "base_raw_fallback" in spec:
        print("          Optional raw fallback files: {}".format(", ".join(spec["base_raw_fallback"])))

    return False


def _bootstrap_lidc_synthetic(root: str, n: int) -> None:
    """Create synthetic LIDC split files to enable smoke-test runs without real data."""
    ds_dir = os.path.join(root, "lidc")
    os.makedirs(ds_dir, exist_ok=True)

    x_train = np.random.rand(n, 116, 116, 3).astype(np.float32)
    x_test = np.random.rand(n, 116, 116, 3).astype(np.float32)
    y_train_idx = np.random.randint(0, 2, size=(n,))
    y_test_idx = np.random.randint(0, 2, size=(n,))
    y_train = np.eye(2, dtype=np.float32)[y_train_idx]
    y_test = np.eye(2, dtype=np.float32)[y_test_idx]

    np.save(os.path.join(ds_dir, "x_train.npy"), x_train)
    np.save(os.path.join(ds_dir, "y_train.npy"), y_train)
    np.save(os.path.join(ds_dir, "x_test.npy"), x_test)
    np.save(os.path.join(ds_dir, "y_test.npy"), y_test)

    print("[BOOTSTRAP] Created synthetic LIDC base dataset in {}".format(ds_dir))


def main() -> int:
    parser = argparse.ArgumentParser(description="Check dataset .npy readiness for this project")
    parser.add_argument(
        "--dataset",
        choices=["all"] + sorted(PRESETS.keys()),
        default="all",
        help="Dataset to check (default: all)",
    )
    parser.add_argument(
        "--mode",
        choices=["base", "aug", "both"],
        default="both",
        help="Check base files, augmentation files, or both",
    )
    parser.add_argument(
        "--bootstrap-lidc-synthetic",
        action="store_true",
        help="Create a small synthetic LIDC split dataset for pipeline smoke tests",
    )
    parser.add_argument(
        "--synthetic-samples",
        type=int,
        default=128,
        help="Number of synthetic train/test samples per split file (default: 128)",
    )
    args = parser.parse_args()

    if args.bootstrap_lidc_synthetic:
        _bootstrap_lidc_synthetic(path, max(8, args.synthetic_samples))

    datasets = sorted(PRESETS.keys()) if args.dataset == "all" else [args.dataset]
    modes = ["base", "aug"] if args.mode == "both" else [args.mode]

    print("Data root: {}".format(path))
    print("Checking datasets: {}".format(", ".join(datasets)))
    print("Checking modes: {}".format(", ".join(modes)))

    all_ok = True
    for ds in datasets:
        for mode in modes:
            ok = _check_one(path, ds, mode)
            all_ok = all_ok and ok

    if all_ok:
        print("\nReady: all requested dataset files are available.")
        return 0

    print("\nNot ready: add missing files or set ADV_IMAGING_DATA_PATH to your data root.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
