"""Prepare Jun Cheng's Figshare MRI slices for the classification notebook.

Dataset: https://doi.org/10.6084/m9.figshare.1512427.v8 (CC BY 4.0).
Install h5py, numpy, and Pillow before running this script.
"""

import argparse
import hashlib
import io
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
import zipfile

import h5py
import numpy as np
from PIL import Image


FIGSHARE_DOWNLOAD = "https://ndownloader.figshare.com/files/"
# Checksums from https://api.figshare.com/v2/articles/1512427/versions/8
ARCHIVES = (
    ("1-766", 3381290, "74b949ad33f042e6e103523091cd1428"),
    ("767-1532", 3381296, "7e8a875500d2c8a346f270538e29890e"),
    ("1533-2298", 3381293, "8227bf6080cb71f15a88be8d25c79ae7"),
    ("2299-3064", 3381302, "b378a80d6174e5317d59eb28430c6652"),
)
CLASS_NAMES = ("Meningioma", "Glioma", "Pituitary tumor")
SLICE_COUNTS = (708, 1426, 930)
PATIENT_COUNT = 233
IMAGE_SIZE = 32


def verify_checksum(path, expected):
    """Check the archived bytes against the pinned Figshare version."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}. Use a fresh cache directory.")


def get_archive(cache_dir, slice_range, file_id, checksum):
    path = cache_dir / f"brainTumorDataPublic_{slice_range}.zip"
    if path.exists():
        verify_checksum(path, checksum)
        return path

    print(f"Downloading {path.name}", flush=True)
    with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".part", delete=False) as temporary:
        partial = Path(temporary.name)
    try:
        with urlopen(f"{FIGSHARE_DOWNLOAD}{file_id}", timeout=60) as response:
            with partial.open("wb") as output:
                shutil.copyfileobj(response, output)
        verify_checksum(partial, checksum)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def read_slice(contents):
    with h5py.File(io.BytesIO(contents), "r") as mat:
        record = mat["cjdata"]
        # Transpose the MATLAB-stored array for display orientation.
        pixels = record["image"][()].T.astype(np.float32)
        label = int(record["label"][()].item()) - 1
        pid_codes = record["PID"][()].astype("<u2", copy=False).flatten()
        patient_id = pid_codes.tobytes().decode("utf-16-le").strip("\0 ")

    if pixels.ndim != 2 or not np.isfinite(pixels).all():
        raise ValueError("Expected a finite two-dimensional MRI slice.")
    if not 0 <= label < len(CLASS_NAMES) or not patient_id:
        raise ValueError("Unexpected label or empty patient identifier.")

    low, high = pixels.min(), pixels.max()
    if high <= low:
        raise ValueError("Unexpected constant-intensity MRI slice.")
    scaled = (pixels - low) / (high - low)
    resized = Image.fromarray(scaled).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32), label, patient_id


def prepare_data(cache_dir):
    images = []
    labels = []
    groups = []
    patient_groups = {}

    for slice_range, file_id, checksum in ARCHIVES:
        archive_path = get_archive(cache_dir, slice_range, file_id, checksum)
        first, last = (int(index) for index in slice_range.split("-"))
        print(f"Processing {archive_path.name}", flush=True)
        with zipfile.ZipFile(archive_path) as archive:
            for slice_id in range(first, last + 1):
                # Read the expected member in memory and keep group numbers only.
                image, label, patient_id = read_slice(archive.read(f"{slice_id}.mat"))
                images.append(image)
                labels.append(label)
                groups.append(patient_groups.setdefault(patient_id, len(patient_groups)))

    class_counts = tuple(np.bincount(labels, minlength=len(CLASS_NAMES)).tolist())
    if class_counts != SLICE_COUNTS or len(patient_groups) != PATIENT_COUNT:
        raise ValueError(f"Unexpected dataset counts. Slices by class: {class_counts}.")
    return np.stack(images), np.array(labels, dtype=np.int64), np.array(groups, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache/cheng-mri-figshare-v8")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data/cheng-mri-32.npz")
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    images, labels, groups = prepare_data(args.cache_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, suffix=".npz", delete=False) as handle:
        partial = Path(handle.name)
    try:
        np.savez_compressed(partial, images=images, labels=labels, groups=groups)
        partial.replace(args.output)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Saved {len(images):,} slices from {len(np.unique(groups))} patients to {args.output}")
    for name, count in zip(CLASS_NAMES, np.bincount(labels)):
        print(f"  {name:<16} {count:>4}")


if __name__ == "__main__":
    main()
